import * as THREE from "./three.js";
const $ = id => document.getElementById(id);
const api = async (u, body) => {
  const r = await fetch(u, body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (!r.ok) { const e = new Error(r.status < 500 && await r.text() || "Something went wrong in the program on the PC."); e.status = r.status; throw e; }
  return r.json();
};
const plain = e => e instanceof TypeError ? "The program on the PC did not answer. Check that it is still running." : e.message;
const el = (t, props = {}, ...kids) => { const e = Object.assign(document.createElement(t), props); e.append(...kids); return e; };
const mm = v => v.toFixed(2);

// ---------------------------------------------------------------- pages
let state = null, open = null, mode = "lan", lastQr = "", shown = "";
function page(p) { if (shown === p) return; shown = p; for (const s of ["capture", "work", "result"]) $(s).hidden = s !== p; }

async function tick() {
  try { state = await api("/api/state"); } catch (e) { $("banner").hidden = false; $("dot").classList.remove("on"); setTimeout(tick, 1500); return; }
  $("banner").hidden = true;
  const s = state.scan;
  const j = state.built;
  if (j && j.stage === "processing") tick.job = j.id;
  else if (j && tick.job === j.id) { tick.job = null; if (j.stage === "done") await openScan(j.id); }
  listScans();
  $("new").textContent = open && s && s.stage === "processing" ? "Show progress" : open && waiting() ? `Back to new scan (${s.photos})` : "New scan";
  if (!open) {
    if (s && s.stage === "processing") { page("work"); $("bar").value = s.progress; $("step").textContent = s.message; }
    else { page("capture"); capture(s); }
  }
  setTimeout(tick, 700);
}

// photos taken or added, but no model made from them yet
function waiting() { const s = state && state.scan; return !!s && s.photos > 0 && (s.stage === "capture" || s.stage === "failed"); }

function listScans() {
  if (!state) return;
  const key = state.scans.join() + open + (state.scan && state.scan.stage);
  if (key === listScans.key) return;
  listScans.key = key;
  $("listhead").hidden = !state.scans.length;
  $("list").replaceChildren(...state.scans.map(id => {
    const b = el("button", {textContent: id.replace("_", "  ").replace(/-(\d\d)-(\d\d)$/, ":$1").replace(/(\d\d)-(\d\d):/, "$1:$2:")});
    b.setAttribute("aria-current", id === open); b.onclick = () => openScan(id); return el("li", {}, b);
  }));
}

// ---------------------------------------------------------------- capture page
function capture(s) {
  const L = state.links, rem = L.remote;
  $("lan").setAttribute("aria-pressed", mode === "lan"); $("far").setAttribute("aria-pressed", mode === "far");
  let url = null, wait = "", help = [];
  if (mode === "lan") {
    const sel = $("ip"), key = L.local.map(a => a.ip).join();
    if (sel.dataset.key !== key) { sel.dataset.key = key; sel.replaceChildren(...L.local.map(a => el("option", {value: a.url, textContent: `${a.ip} (${a.name})`}))); }
    $("pick").hidden = L.local.length < 2;
    url = sel.value || null;
    if (!url) wait = "This PC is not on a local network. Use the remote link.";
    if (L.vpn.length) help.push(el("div", {className: "note"}, el("p", {textContent: `A VPN is running on this PC (${L.vpn.join(", ")}). If the page does not open on the phone, allow local network access in the VPN app, or use the remote link.`, style: "margin:0"})));
    if (L.firewall) help.push(el("div", {className: "note"}, el("p", {textContent: L.firewall.text}), el("code", {textContent: L.firewall.command})));
    help.push(el("p", {className: "dim", textContent: "The phone will warn that the connection is not private. That is expected: the page comes straight from your PC, which has no public certificate. Choose Advanced (or Show details), then continue.", style: "margin-top:12px"}));
  } else {
    $("pick").hidden = true;
    url = rem && rem.url;
    wait = !rem ? "Starting" : rem.error || "Opening remote links and testing which is fastest. This can take half a minute.";
    help.push(el("p", {className: "dim", textContent: `Works on any network and through a VPN. Photos travel encrypted to ${rem && rem.provider ? rem.provider.replace("cloudflared", "Cloudflare") : "a relay"}, which passes them to this PC and could in principle see them. Uploads are slower than on Wi-Fi. If the code changes, scan it again.`, style: "margin-top:12px"}));
    if (rem && rem.notice) help.push(el("div", {className: "note", textContent: rem.notice}));
  }
  const q = url || "";
  if (q !== lastQr) { lastQr = q; if (q) $("qr").src = "/api/qr.svg?u=" + encodeURIComponent(q); }
  $("qr").hidden = !url; $("qrwait").hidden = !!url; $("qrwait").textContent = wait;
  $("qrwait").id && ($("qrwait").style.cssText = "background:#fff;border-radius:12px;aspect-ratio:1;max-width:300px");
  $("link").textContent = url || "No link yet"; 
  const hk = mode + (L.firewall ? 1 : 0) + L.vpn.join() + (rem ? rem.provider + rem.notice : "");
  if ($("help").dataset.key !== hk) { $("help").dataset.key = hk; $("help").replaceChildren(...help); }
  $("dot").classList.toggle("on", L.phone.connected);
  $("phone").textContent = L.phone.connected ? `${L.phone.name} connected` : "Waiting for the phone";
  const n = s ? s.photos : 0;
  $("n").textContent = n; $("cov").textContent = n && !s.done.length ? ", added by hand" : `, ${s ? s.done.length : 0} of ${state.bands.reduce((a, b) => a + b[2], 0)} angles covered`;
  $("go").disabled = n < 12; $("need").hidden = n >= 12;
  $("go").textContent = s && s.stage === "failed" ? "Try again" : "Build the model";
  $("fail").hidden = !(s && s.error); $("fail").textContent = s && s.error || "";
  dome(s ? s.done : []);
}
function dome(done) {
  const key = done.join(); if (key === dome.key) return; dome.key = key;
  const R = [[56, 40], [39, 23], [22, 0.01]], set = new Set(done); let i = 0, out = "";
  const p = (r, a) => `${(r * Math.cos(a)).toFixed(2)} ${(-r * Math.sin(a)).toFixed(2)}`;
  state.bands.forEach(([, , n], b) => { for (let k = 0; k < n; k++, i++) {
    const a0 = (360 / n * k - 180 / n) * Math.PI / 180, a1 = a0 + 2 * Math.PI / n, [r1, r0] = R[b];
    out += `<path class="${set.has(i) ? "done" : ""}" d="M${p(r1, a0)}A${r1} ${r1} 0 0 0 ${p(r1, a1)}L${p(r0, a1)}A${r0} ${r0} 0 0 1 ${p(r0, a0)}Z"/>`; } });
  $("dome").innerHTML = out;
}
$("lan").onclick = () => { mode = "lan"; capture(state.scan); };
$("far").onclick = async () => { mode = "far"; capture(state.scan); if (!state.links.remote) await api("/api/remote", {on: true}).catch(e => alert(plain(e))); };
$("new").onclick = async () => {
  const s = state && state.scan;
  if (open && (waiting() || s && s.stage === "processing")) { open = null; return; }
  if (waiting() && !confirm(`Start over? The ${s.photos} photos stay in the folder ${state.folder}/${s.id}.`)) return;
  $("sent").textContent = "";
  try { if (!state.scan || state.scan.stage !== "capture" || state.scan.photos) await api("/api/new", {}); } catch (e) { alert(plain(e)); return; } open = null; };
$("go").onclick = async () => { $("go").disabled = true; try { await api("/api/start", {}); } catch (e) { alert(plain(e)); } };
$("stop").onclick = () => api("/api/cancel", {}).catch(e => alert(plain(e)));
async function send(files) {
  let ok = 0, bad = 0, why = "";
  for (const f of files) {
    try { const m = await (await fetch("/api/upload", {method: "POST", body: f})).json(); m.ok ? ok++ : (bad++, why = m.reason); } catch (e) { bad++; why = "sending failed"; }
    $("sent").textContent = `${ok} of ${files.length} added` + (bad ? `, ${bad} not used: ${why}` : "");
  }
}
$("files").onchange = e => { send([...e.target.files]); e.target.value = ""; };
for (const t of ["dragover", "dragleave", "drop"]) $("drop").addEventListener(t, e => { e.preventDefault(); $("drop").classList.toggle("over", t === "dragover"); if (t === "drop") send([...e.dataTransfer.files]); });

// ---------------------------------------------------------------- viewer
const stage = $("stage"), scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(32, 1, 1, 6000);
cam.up.set(0, 0, 1);
let gl = null, mesh = null, flags = null, photo = null, box = null, tool = null, picked = [], info = null, made = [], marks = new THREE.Group(), tags = [];
const view = {c: new THREE.Vector3(), r: 400, th: -0.9, ph: 1.05};
scene.add(new THREE.HemisphereLight(0xffffff, 0x8a9299, 1.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.7); scene.add(sun, marks);
function start() {
  if (gl) return;
  try { gl = new THREE.WebGLRenderer({antialias: true, alpha: true, preserveDrawingBuffer: true}); } catch (e) { gl = null; return; }
  gl.setPixelRatio(Math.min(devicePixelRatio, 2)); stage.prepend(gl.domElement);
  const c = gl.domElement; let drag = null;
  c.tabIndex = 0; c.setAttribute("role", "application");
  c.setAttribute("aria-label", "3D model. Arrow keys turn it, plus and minus zoom. With a measuring tool on, Enter picks the spot in the middle.");
  c.onkeydown = e => {
    const k = e.key, a = 0.12;
    if (k === "ArrowLeft") view.th -= a; else if (k === "ArrowRight") view.th += a;
    else if (k === "ArrowUp") view.ph = Math.max(0.03, view.ph - a); else if (k === "ArrowDown") view.ph = Math.min(3.1, view.ph + a);
    else if (k === "+" || k === "=") view.r = Math.max(15, view.r * 0.9); else if (k === "-") view.r = Math.min(3000, view.r / 0.9);
    else if (k === "Enter" && tool) { const r = c.getBoundingClientRect(); pick({clientX: r.left + r.width / 2, clientY: r.top + r.height / 2}); }
    else return;
    e.preventDefault(); draw();
  };
  c.oncontextmenu = e => e.preventDefault();
  c.onpointerdown = e => { drag = {x: e.clientX, y: e.clientY, b: e.button || (e.shiftKey ? 2 : 0), moved: 0}; c.setPointerCapture(e.pointerId); };
  c.onpointermove = e => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY; drag.moved += Math.abs(dx) + Math.abs(dy);
    if (drag.b === 2) { const k = view.r * 0.0011, m = cam.matrix.elements; view.c.x -= k * (dx * m[0] - dy * m[4]); view.c.y -= k * (dx * m[1] - dy * m[5]); view.c.z -= k * (dx * m[2] - dy * m[6]); }
    else { view.th -= dx * 0.008; view.ph = Math.min(3.1, Math.max(0.03, view.ph - dy * 0.008)); }
    draw();
  };
  c.onpointerup = e => { const d = drag; drag = null; if (d && d.moved < 5 && d.b === 0 && tool) pick(e); };
  c.addEventListener("wheel", e => { e.preventDefault(); view.r = Math.min(3000, Math.max(15, view.r * Math.exp(e.deltaY * 0.0011))); draw(); }, {passive: false});
  new ResizeObserver(draw).observe(stage);
  matchMedia("(prefers-color-scheme:dark)").addEventListener("change", draw);
}
function draw() {
  if (!gl || $("result").hidden) return;
  const w = stage.clientWidth, h = stage.clientHeight; if (!w || !h) return;
  gl.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
  const s = Math.sin(view.ph);
  cam.position.set(view.c.x + view.r * s * Math.cos(view.th), view.c.y + view.r * s * Math.sin(view.th), view.c.z + view.r * Math.cos(view.ph));
  cam.lookAt(view.c); cam.updateMatrixWorld(); sun.position.copy(cam.position).add(new THREE.Vector3(60, 40, 220));
  gl.render(scene, cam);
  // keep labels apart: a later one slides down until it is clear of the others
  const put = [];
  for (const t of tags) {
    const p = t.p.clone().project(cam); t.e.hidden = p.z > 1; if (p.z > 1) continue;
    const x = (p.x + 1) / 2 * w, W = t.e.offsetWidth / 2 + 3, H = t.e.offsetHeight + 3; let y = (1 - p.y) / 2 * h;
    for (let i = 0; i < put.length;) { const q = put[i]; if (Math.abs(q.x - x) < q.W + W && Math.abs(q.y - y) < H - .5) { y = q.y + H; i = 0; } else i++; }
    put.push({x, y, W}); t.e.style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) translate(-50%,-50%)`;
  }
}
function css(v) { return getComputedStyle(document.documentElement).getPropertyValue(v).trim(); }

function ready(on) { for (const b of [...document.querySelectorAll("[data-tool]"), $("conf"), $("home")]) b.disabled = !on; $("paper").querySelectorAll("button").forEach(b => b.disabled = !info); }
async function openScan(id) {
  open = id; page("result"); listScans(); start();
  if (mesh) { scene.remove(mesh); mesh.geometry.dispose(); mesh.material.dispose(); mesh = null; }
  info = null; made = []; setTool(null); listMade(); marksDraw();
  for (const x of ["dims", "checks", "known", "save"]) $(x).replaceChildren();
  ready(false); $("serr").hidden = true; $("sw").value = $("sh").value = ""; $("ss").value = "0.25";
  $("verdict").className = "verdict"; $("verdict").textContent = "Opening"; $("src").replaceChildren(); $("sheet").hidden = true;
  for (const x of ["own", "std"]) $(x).setAttribute("aria-pressed", "false");
  try {
    info = await api(`/api/scan/${encodeURIComponent(id)}`);
    const b = await (await fetch(`/api/scan/${encodeURIComponent(id)}/geometry`)).arrayBuffer();
    if (open !== id) return;
    const [nv, nf] = new Uint32Array(b, 0, 2), g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(b, 8, nv * 3), 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(b, 8 + nv * 12, nf * 3), 1));
    const raw = new Uint8Array(b, 8 + nv * 12 + nf * 12, nv * 3); flags = new Uint8Array(b, 8 + nv * 15 + nf * 12, nv);
    photo = new Float32Array(nv * 3); const c = new THREE.Color();
    for (let i = 0; i < nv; i++) { c.setRGB(raw[i * 3] / 255, raw[i * 3 + 1] / 255, raw[i * 3 + 2] / 255, THREE.SRGBColorSpace); photo[i * 3] = c.r; photo[i * 3 + 1] = c.g; photo[i * 3 + 2] = c.b; }
    g.setAttribute("color", new THREE.BufferAttribute(photo.slice(), 3)); g.computeVertexNormals(); g.computeBoundingBox();
    mesh = new THREE.Mesh(g, new THREE.MeshStandardMaterial({vertexColors: true, roughness: .85, metalness: 0, side: THREE.DoubleSide})); scene.add(mesh);
    paint(); home(); details(); ready(!!gl);
  } catch (e) { $("verdict").className = "verdict bad"; $("verdict").replaceChildren(el("b", {textContent: "This scan could not be opened"}), el("p", {textContent: e instanceof TypeError ? "The program on the PC did not answer. Open the scan again once it is running."
    : e.status === 404 ? "It is no longer in the scan folder." : `Its files are damaged or incomplete. To rebuild it from its photos, run: uv run a4scan process "${state ? state.folder + "/" : ""}${id}"`})); }
}
function home() { if (!mesh) return; const b = mesh.geometry.boundingBox; b.getCenter(view.c); view.r = b.getSize(new THREE.Vector3()).length() * 2.3; view.th = -0.9; view.ph = 1.05; draw(); }
function paint() {
  const on = $("conf").getAttribute("aria-pressed") === "true", a = mesh.geometry.attributes.color, dark = matchMedia("(prefers-color-scheme:dark)").matches;
  const pal = [new THREE.Color(css("--hole")), new THREE.Color(css("--accent")), new THREE.Color(dark ? "#6b747b" : "#9aa2a8")];
  if (!on) a.array.set(photo); else for (let i = 0; i < flags.length; i++) { const c = pal[flags[i]]; a.array[i * 3] = c.r; a.array[i * 3 + 1] = c.g; a.array[i * 3 + 2] = c.b; }
  a.needsUpdate = true;
  idle(); draw();
}
function say(t, bad) { $("hint").textContent = t; $("hint").classList.toggle("err", !!bad); }
function idle() {
  if (!gl) return say("This browser cannot draw 3D. The sizes and the files to save still work.", true);
  if (tool) say(ASK[tool][picked.length]);
  else say($("conf").getAttribute("aria-pressed") === "true" ? "Green: measured. Orange: filled in, do not use for dimensions. Grey: underside, assumed flat on the paper." : "Drag to turn, scroll to zoom, right-drag to move");
}
$("conf").onclick = e => { e.target.setAttribute("aria-pressed", e.target.getAttribute("aria-pressed") !== "true"); paint(); };
$("home").onclick = home;

// ---------------------------------------------------------------- panel
// a scan that failed its checks makes no promise about accuracy
const within = u => info && info.verdict === "bad" ? "not reliable" : `± ${mm(u)}`;
const VERDICT = {ok: ["Good scan", "All checks passed."], warn: ["Usable, with limits", "Read the checks below before relying on these numbers."], bad: ["Do not use for dimensions", "At least one check failed. Scan again following the advice below."]};
function details() {
  $("dims").replaceChildren(...["length", "width", "height"].map(k => { const d = info.size[k]; return el("tr", {}, el("td", {textContent: k[0].toUpperCase() + k.slice(1)}), el("td", {className: "v", textContent: mm(d.mm)}), el("td", {textContent: within(d.u95)})); }));
  let [t, p] = VERDICT[info.verdict]; const low = info.checks.filter(c => c.level !== "ok");
  if (info.verdict === "warn" && !info.warnings.length && low.length === 1 && low[0].name === "Scale") p = "Only the scale is limited. Every other check passed.";
  $("verdict").className = "verdict " + info.verdict;
  $("verdict").replaceChildren(el("b", {textContent: t}), el("p", {textContent: p}), ...info.warnings.map(w => el("p", {textContent: w})));
  paperSize(!!info.refs.sheet);
  $("checks").replaceChildren(...info.checks.map(c => el("li", {}, el("b", {className: "lv-" + c.level, textContent: `${c.name}: ${{ok: "good", warn: "limited", bad: "failed"}[c.level]}. `}), c.text)));
  $("save").replaceChildren(...["stl", "3mf", "obj", "ply"].map(k => { const b = el("button", {textContent: k.toUpperCase()}); b.onclick = () => save(k); return b; }));
  const r = info.refs.sheet; if (r) { $("sw").value = +r.w.toFixed(2); $("sh").value = +r.h.toFixed(2); }
  $("known").replaceChildren(...(info.refs.known || []).map((k, i) => { const b = el("button", {textContent: "Remove"}); b.onclick = () => refs({...info.refs, known: info.refs.known.filter((_, j) => j !== i)}); return el("li", {}, el("span", {textContent: `Your reading: ${k.true} mm${k.what ? ", " + k.what : ""}`}), b); })); if (r) $("ss").value = r.sd <= 0.1 ? "0.05" : "0.25";
  marksDraw();
}
// measuring the sheet is recommended, never required: without it, say what that costs on this very object
function paperSize(own) {
  $("own").setAttribute("aria-pressed", own); $("std").setAttribute("aria-pressed", !own); $("sheet").hidden = !own;
  if (info.refs.sheet || (info.refs.known || []).length) { $("src").replaceChildren(el("p", {className: "dim", textContent: `Sizes use ${info.source}.`})); return; }
  const long = Math.max(...["length", "width", "height"].map(k => info.size[k].mm)), pc = `±${(info.scale_sd * 200).toFixed(2)} %`;
  $("src").replaceChildren(el("p", {}, el("b", {className: "lv-warn", textContent: info.verdict === "bad" ? `Sheet not measured: this adds ${pc} to every size. `
    : `Sheet not measured: sizes may be off by ±${mm(long * info.scale_sd * 2)} mm on this object (${pc}). `}), "A4 sheets can vary by 2 mm per side. Measuring yours removes most of this."));
}
async function save(kind) {
  say(`Preparing the ${kind.toUpperCase()} file`);
  try {
    const r = await fetch(`/api/scan/${encodeURIComponent(open)}/export.${kind}`); if (!r.ok) throw 0;
    const a = el("a", {href: URL.createObjectURL(await r.blob()), download: `scan_${open}.${kind}`}); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 60000);
    say(`Saved ${a.download}`);
  } catch (e) { say("The file could not be saved.", true); }
}
const V = a => new THREE.Vector3(...a);
function line(pts, color) { return new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints(pts), new THREE.LineBasicMaterial({color, depthTest: false, transparent: true})); }
function marksDraw() {
  marks.traverse(o => { o.geometry && o.geometry.dispose(); o.material && o.material.dispose(); }); marks.clear(); tags.forEach(t => t.e.remove()); tags = [];
  const tag = (p, t) => { if (!gl) return; const e = el("div", {className: "tag", textContent: t}); stage.append(e); tags.push({p, e}); };
  if (info && !made.length) {
    const [p0, m0, p1, m1, z] = info.box, a = V(info.frame[0]), b = V(info.frame[1]);
    const at = (u, v, w) => a.clone().multiplyScalar(u).addScaledVector(b, v).setZ(w);
    const c = [at(-m0, -m1, 0), at(p0, -m1, 0), at(p0, p1, 0), at(-m0, p1, 0)], d = c.map(q => q.clone().setZ(z)), P = [];
    for (let i = 0; i < 4; i++) P.push(c[i], c[(i + 1) % 4], d[i], d[(i + 1) % 4], c[i], d[i]);
    marks.add(line(P, css("--dim")));
    const mid = (x, y) => x.clone().add(y).multiplyScalar(.5);
    tag(mid(c[0], c[1]), "Length " + mm(info.size.length.mm)); tag(mid(c[1], c[2]), "Width " + mm(info.size.width.mm)); tag(mid(c[1], d[1]), "Height " + mm(info.size.height.mm));
  }
  const col = css("--focus");
  for (const m of made) {
    if (m.b) { marks.add(line([V(m.a), V(m.b)], col)); tag(V(m.a).add(V(m.b)).multiplyScalar(.5), mm(m.mm)); }
    else if (m.radius) {
      const x = V(m.axis).normalize(), u = new THREE.Vector3(Math.abs(x.x) < .7 ? 1 : 0, Math.abs(x.x) < .7 ? 0 : 1, 0).cross(x).normalize(), w = x.clone().cross(u), P = [];
      for (let i = 0; i < 72; i++) for (const k of [i, i + 1]) { const t = k * Math.PI / 36; P.push(V(m.a).addScaledVector(u, m.radius * Math.cos(t)).addScaledVector(w, m.radius * Math.sin(t))); }
      marks.add(line(P, col)); tag(V(m.a).addScaledVector(u, m.radius), "⌀ " + mm(m.mm));
    }
  }
  for (const p of picked) { const s = new THREE.Mesh(new THREE.SphereGeometry(view.r * .006), new THREE.MeshBasicMaterial({color: col, depthTest: false, transparent: true})); s.position.copy(p); marks.add(s); }
  draw();
}

// ---------------------------------------------------------------- measuring
const ASK = {distance: ["Click the first face", "Turn the model if needed, then click the opposite face"], diameter: ["Click the curved surface"], height: ["Click a level face"]};
function setTool(t) {
  tool = t; picked = [];
  document.querySelectorAll("[data-tool]").forEach(b => b.setAttribute("aria-pressed", b.dataset.tool === t));
  stage.classList.toggle("pick", !!t); idle();
}
document.querySelectorAll("[data-tool]").forEach(b => b.onclick = () => { setTool(tool === b.dataset.tool ? null : b.dataset.tool); marksDraw(); });
addEventListener("keydown", e => { if (e.key === "Escape") { setTool(null); marksDraw(); } });
let working = false;
async function pick(e) {
  if (!mesh || working) return;
  const r = gl.domElement.getBoundingClientRect(), ray = new THREE.Raycaster();
  const at = (dx, dy) => { ray.setFromCamera(new THREE.Vector2((e.clientX + dx - r.left) / r.width * 2 - 1, 1 - (e.clientY + dy - r.top) / r.height * 2), cam); return ray.intersectObject(mesh)[0]; };
  let hit = at(0, 0), more = [], near = [];
  // a click that just misses counts for the nearest spot around it, and one right through a hole for its rim
  for (let d = 3; !hit && d <= (tool === "diameter" ? Math.max(r.width, r.height) : 24); d = d < 24 ? d + 3 : d * 1.2) {
    let n = 0;
    for (let k = 0; k < 12; k++) { const h = at(d * Math.cos(k * Math.PI / 6), d * Math.sin(k * Math.PI / 6)); if (h) { n++; near.push([h, flags[h.face.a] === 1 ? 0 : 1, k * 5 % 12]); } }
    if (!near.length || tool === "diameter" && n < 11 && d !== 24) continue;      // further out only a rim all around counts
    near.sort((a, b) => a[1] - b[1] || (n < 11 ? 0 : a[2] - b[2]));
    [hit, ...more] = near.slice(0, 9).map(q => q[0]);
  }
  if (!hit) { say("Nothing there. Click on the model itself.", true); return; }
  if (flags[hit.face.a] !== 1) { say("That area was filled in, not measured. Pick a measured area.", true); return; }
  picked.push(hit.point);
  if (picked.length < ASK[tool].length) { idle(); marksDraw(); return; }
  const kind = tool, pts = picked.map(p => p.toArray()); picked = []; say("Measuring"); working = true;
  try {
    let m = await api(`/api/scan/${encodeURIComponent(open)}/measure`, {kind, points: pts});
    while (m.error && more.length) { pts[0] = more.shift().point.toArray(); m = await api(`/api/scan/${encodeURIComponent(open)}/measure`, {kind, points: pts}); }
    if (m.error) say(m.error, true); else { made.push({...m, q: {kind, points: pts}}); idle(); }
  } catch (x) { say("The measurement failed. Try again.", true); }
  working = false;
  listMade(); marksDraw();
}
function listMade() {
  $("mnone").hidden = !!made.length;
  $("made").replaceChildren(...made.map((m, i) => {
    const li = el("li", {}, el("div", {className: "row"}, el("b", {textContent: `${m.kind.includes("diameter") ? "⌀ " : ""}${mm(m.mm)} mm`}), el("span", {textContent: within(m.u95)}), el("span", {className: "dim", textContent: m.kind})));
    if (m.note) li.append(el("p", {className: "dim", textContent: m.note, style: "margin:4px 0"}));
    const rm = el("button", {textContent: "Remove"}); rm.onclick = () => { made.splice(i, 1); idle(); listMade(); marksDraw(); };
    const cal = el("button", {textContent: "Enter the true size"}); 
    cal.onclick = () => {
      const v = el("input", {inputMode: "decimal", placeholder: "mm"}), s = el("select", {}, el("option", {value: "0.03", textContent: "Caliper"}), el("option", {value: "0.25", textContent: "Ruler"})), er = el("p", {className: "err"});
      v.setAttribute("aria-label", "True size in millimetres"); s.setAttribute("aria-label", "Measured with");
      const f = el("form", {}, el("div", {className: "three"}, v, s, el("button", {textContent: "Use"})), el("p", {className: "dim", style: "margin:0", textContent: "The whole model is rescaled to match your reading."}), er);
      f.onsubmit = async e => { e.preventDefault(); er.textContent = ""; const x = parseFloat(v.value.replace(",", ".")); if (!(x > 0)) { er.textContent = "Enter the size in millimetres."; return; }
        const solved = m.mm / info.scale;      // a new reading of the same place replaces the old one
        const k = [...(info.refs.known || []).filter(o => Math.abs(o.solved - solved) > 0.05), {solved, true: x, sd: +s.value, u_fit: m.u_fit / 2 / info.scale, what: m.kind}]; const msg = await refs({...info.refs, known: k}); if (msg) er.textContent = msg; };
      li.append(f); cal.remove(); v.focus();
    };
    li.append(el("div", {className: "row", style: "margin-top:6px"}, ...(m.kind.startsWith("point") ? [rm] : [cal, rm]))); return li;
  }));
}
async function refs(r) {
  const id = open;
  say("Rescaling"); $("serr").hidden = true;
  try {
    const m = await api(`/api/scan/${encodeURIComponent(id)}/refs`, r); if (m.error) return m.error;
    const again = await Promise.all(made.map(m => api(`/api/scan/${encodeURIComponent(id)}/measure`, m.q)));
    if (open !== id) return "";
    info = m; made.forEach((m, i) => Object.assign(m, again[i]));
  } catch (e) { return e instanceof TypeError ? plain(e) : "Those numbers could not be used."; }
  finally { idle(); }
  $("serr").hidden = true; details(); listMade(); return "";
}
$("sheet").onsubmit = async e => {
  e.preventDefault(); const n = id => parseFloat($(id).value.replace(",", "."));
  const er = !(n("sw") > 0 && n("sh") > 0) ? "Enter both sides in millimetres." : await refs({...info.refs, sheet: {w: n("sw"), h: n("sh"), sd: +$("ss").value}});
  $("serr").hidden = !er; $("serr").textContent = er; if (er) $("serr").scrollIntoView({block: "nearest"});
};
$("own").onclick = () => { paperSize(true); $("sw").focus(); $("sheet").scrollIntoView({block: "nearest"}); };
$("std").onclick = async () => { $("serr").hidden = true; if (info.refs.sheet) { const er = await refs({known: info.refs.known}); if (er) say(er, true); } else paperSize(false); };
if (location.hash.length > 1) openScan(decodeURIComponent(location.hash.slice(1)));
tick();
