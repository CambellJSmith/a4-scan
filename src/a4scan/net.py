"""Getting the phone and the PC to see each other: local Wi-Fi or a public relay."""
from __future__ import annotations

import datetime
import ipaddress
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

VPN = re.compile(r"^(tun|tap|wg|ppp|utun|proton|nordlynx|nordtun|mullvad|surfshark|expressvpn|cscotun|gpd|ipsec|pvpn|"
                 r"windscribe|wireguard|openvpn)", re.I)
MESH = re.compile(r"^(tailscale|zt|zerotier|netbird|wt0)", re.I)
VIRTUAL = re.compile(r"^(lo|docker|br-|veth|virbr|vmnet|vboxnet|waydroid|lxc|lxd|podman|cni|flannel|ipv6leak|vethernet|"
                     r"loopback)", re.I)


def data_dir() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home()))
    elif sys.platform == "darwin":
        base = Path.home() / "Library/Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))
    d = base / "a4scan"
    d.mkdir(parents=True, exist_ok=True)
    return d


def addresses():
    """Addresses a phone could use, best first, and the names of active VPN interfaces."""
    out, vpn = [], []
    stats = psutil.net_if_stats()
    for name, addrs in psutil.net_if_addrs().items():
        if name in stats and not stats[name].isup:
            continue
        for a in addrs:
            if a.family != socket.AF_INET:
                continue
            ip = ipaddress.ip_address(a.address)
            if ip.is_loopback or ip.is_link_local:
                continue
            if VPN.match(name):
                vpn.append(name)
            elif VIRTUAL.match(name):
                continue
            elif MESH.match(name):
                out.append(dict(ip=a.address, name=name, kind="mesh"))
            elif ip.is_private:
                out.append(dict(ip=a.address, name=name, kind="lan"))
    out.sort(key=lambda d: (d["kind"] != "lan", not d["ip"].startswith("192.168."), d["name"]))
    return out, vpn


def _free(port):
    with socket.socket() as s:
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


def firewall():
    """What we can learn about a local firewall without administrator rights.
    Returns (tool or None, set of TCP ports it already lets in)."""
    if sys.platform.startswith("linux") and shutil.which("firewall-cmd"):
        try:
            r = subprocess.run(["firewall-cmd", "--list-ports"], capture_output=True, text=True, timeout=25)
            if r.returncode == 252:                 # installed but not running
                return None, set()
            if r.returncode == 0:
                ports = set()
                for p in r.stdout.split():
                    m = re.fullmatch(r"(\d+)(?:-(\d+))?/tcp", p)
                    if m:
                        ports |= set(range(int(m[1]), min(int(m[2] or m[1]), int(m[1]) + 500) + 1))
                return "firewalld", ports
        except (OSError, subprocess.TimeoutExpired):
            pass
        return "firewalld", set()
    if sys.platform.startswith("linux") and shutil.which("ufw"):
        return "ufw", set()
    return None, set()


def choose_port(want=8443):
    """A port the phone can reach. Prefers one the firewall already allows, so nothing on
    this PC has to be reconfigured. Returns (port, advice or None)."""
    tool, allowed = firewall()
    for p in sorted(allowed):
        if p >= 1024 and _free(p):
            return p, None
    port = next(p for p in [want, *range(8444, 8544)] if _free(p))
    if tool == "firewalld":
        return port, dict(text="This PC's firewall (firewalld) will block the phone until you allow this port. "
                               "This opens it until the next restart:",
                          command=f"sudo firewall-cmd --add-port={port}/tcp")
    if tool == "ufw":
        return port, dict(text="If the phone cannot open the page, this PC's firewall (ufw) may be blocking it. Allow it with:",
                          command=f"sudo ufw allow {port}/tcp")
    return port, None


def certificate(ips):
    """Self-signed certificate for the local address. Phones only allow camera access on
    encrypted pages, and nobody issues trusted certificates for private addresses."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID
    d = data_dir()
    cf, kf, meta = d / "cert.pem", d / "key.pem", d / "cert.json"
    now = datetime.datetime.now(datetime.timezone.utc)
    try:
        m = json.loads(meta.read_text())
        if set(ips) <= set(m["ips"]) and m["until"] > now.timestamp() + 86400 and cf.exists() and kf.exists():
            return cf, kf
    except (OSError, ValueError, KeyError):
        pass
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "A4 Scan (this PC)")])
    until = now + datetime.timedelta(days=397)
    san = [x509.IPAddress(ipaddress.ip_address(i)) for i in ips] + [x509.DNSName("localhost")]
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(until).add_extension(x509.SubjectAlternativeName(san), False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), True)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), False)
            .sign(key, hashes.SHA256()))
    kf.touch(mode=0o600)
    kf.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                     serialization.NoEncryption()))
    cf.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    meta.write_text(json.dumps(dict(ips=list(ips), until=until.timestamp())))
    return cf, kf


def relay_key():
    """A key used only for the relay. Never the user's own: a public key identifies its owner."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ed25519
    f = data_dir() / "relay_key"
    if not f.exists():
        f.touch(mode=0o600)
        f.write_bytes(ed25519.Ed25519PrivateKey.generate().private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.OpenSSH, serialization.NoEncryption()))
    return f


class Relay:
    """One provider's public https address forwarding to a port on this PC."""

    def __init__(self, provider, port):
        self.provider, self.port = provider, port
        self.url = self.error = None
        self.speed = None                   # bytes per second, measured through the relay
        self.proc, self.stopped, self.down_since = None, False, time.time()
        threading.Thread(target=self._run, daemon=True).start()

    @staticmethod
    def available():
        out = ["cloudflared"] if shutil.which("cloudflared") else []
        return out + (["srv.us", "localhost.run"] if shutil.which("ssh") else [])

    def address(self, line):
        """The public address announced on this output line, if any."""
        if self.provider == "cloudflared":
            m = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", line)
            return m and m[0]
        if self.provider == "srv.us":
            m = re.match(r"\s*1: (https://[a-z0-9]+\.srv\.us)/", line)
            return m and m[1]
        # localhost.run mentions other addresses in its greeting, so only trust its event
        try:
            e = json.loads(line)
            a = e["data"]["address"] if e["type"].endswith("tunnel.registered") else ""
            return f"https://{a}" if re.fullmatch(r"[a-z0-9.-]+", a) else None
        except (ValueError, KeyError, TypeError, AttributeError):
            return None

    def _command(self):
        if self.provider == "cloudflared":
            empty = data_dir() / "cloudflared-empty.yml"      # quick tunnels refuse to run with a user config
            empty.write_text("")
            return ["cloudflared", "--config", str(empty), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{self.port}"]
        null = "NUL" if os.name == "nt" else "/dev/null"
        # -F null, no agent, explicit user: none of the user's ssh identity is ever offered
        cmd = ["ssh", "-F", null, "-T", "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none", "-o", "ForwardAgent=no",
               "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
               "-o", f"UserKnownHostsFile={data_dir() / 'known_hosts'}", "-o", "ServerAliveInterval=20",
               "-o", "ServerAliveCountMax=3", "-o", "ConnectTimeout=15", "-o", "ExitOnForwardFailure=yes"]
        if self.provider == "srv.us":
            return cmd + ["-i", str(relay_key()), "-R", f"1:127.0.0.1:{self.port}", "nomatch@srv.us"]
        return cmd + ["-o", "PubkeyAuthentication=no", "-R", f"80:127.0.0.1:{self.port}", "nokey@localhost.run",
                      "--", "--output", "json"]

    def _run(self):
        fails = 0
        while not self.stopped:
            last = ""
            try:
                self.proc = subprocess.Popen(self._command(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, text=True, errors="replace",
                                             start_new_session=os.name != "nt")
                for line in self.proc.stdout:
                    last = line.strip() or last
                    host = self.address(line)
                    if host:
                        self.url, self.error, fails = host, None, 0
                self.proc.wait()
            except OSError as e:
                last = str(e)
            if self.stopped:
                return
            fails += 1
            self.down_since = time.time() if self.url else self.down_since
            self.url, self.error = None, last[:160] or "no answer"
            time.sleep(min(2 ** fails, 20))

    def stop(self):
        self.stopped = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class Tunnel:
    """Opens every relay this PC can use, sends a test upload through each, keeps the fastest.

    Free relays vary from very fast to unusably throttled, so this is measured, not assumed.
    Nothing is installed and no account is used."""

    GOOD = 400_000          # bytes/s that is fast enough to stop looking
    PROBE = 200_000

    def __init__(self, port, token):
        self.port, self.token = port, token
        self.best: Relay | None = None
        self.relays, self.error, self.stopped = [], None, False
        threading.Thread(target=self._manage, daemon=True).start()

    url = property(lambda s: s.best.url if s.best else None)
    provider = property(lambda s: s.best.provider if s.best else None)
    speed = property(lambda s: s.best.speed if s.best else None)

    @property
    def notice(self):
        if self.speed is not None and self.speed < 120_000:
            return (f"This link is slow right now, about {self.speed / 1000:.0f} kB per second. Installing the free program "
                    "cloudflared on this PC usually gives a much faster one; the app then uses it automatically.")
        return None

    def _probe(self, relay):
        import urllib.request
        body = os.urandom(self.PROBE)
        for _ in range(3):
            url = relay.url
            if self.stopped or relay.stopped or not url:
                return
            try:
                t = time.time()
                req = urllib.request.Request(f"{url}/p/{self.token}/speed", body, {"Content-Type": "application/octet-stream",
                                                                                   "User-Agent": "a4scan"})
                with urllib.request.urlopen(req, timeout=25) as r:
                    if r.status == 200 and r.read(64) == str(self.PROBE).encode():
                        relay.speed = self.PROBE / max(time.time() - t, 1e-3)
                        return
            except Exception as e:          # a fresh address can take a moment to start answering
                relay.error = str(e)[:160]
                time.sleep(2)
        relay.speed = 0.0

    def _select(self):
        names = Relay.available()
        if not names:
            self.error = "No tunnel program found. Install cloudflared or an ssh client."
            return
        self.relays = [Relay(n, self.port) for n in names]
        t0, probing = time.time(), set()
        while not self.stopped and time.time() - t0 < 45:
            for r in self.relays:
                if r.url and r.provider not in probing:
                    probing.add(r.provider)
                    threading.Thread(target=self._probe, args=(r,), daemon=True).start()
            tested = [r for r in self.relays if r.speed]
            done = all(r.speed is not None for r in self.relays)
            top = max(tested, key=lambda r: r.speed, default=None)
            waited = time.time() - t0
            if top and (top.speed >= self.GOOD or done or waited > 25 or (waited > 8 and top.speed > 150_000)):
                self.best, self.error = top, None
                break
            if done:
                break
            time.sleep(0.25)
        for r in self.relays:
            if r is not self.best:
                r.stop()
        if not self.best and not self.stopped:
            why = "; ".join(f"{r.provider}: {r.error}" for r in self.relays if r.error)
            self.error = f"No relay could be reached. Check this PC's internet connection. ({why[:240]})"

    def _manage(self):
        while not self.stopped:
            if self.best is None:
                self._select()
                if self.best is None:
                    time.sleep(8)
            elif self.best.url is None and time.time() - self.best.down_since > 25:
                self.best.stop()                # gone for good: look for another one
                self.best = None
                self.error = "The remote link dropped. Looking for another one."
            time.sleep(0.5)

    def stop(self):
        self.stopped = True
        for r in self.relays:
            r.stop()
