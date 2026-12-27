"use strict";
const $ = id => document.getElementById(id);
const video = $("video");
const canvas = document.createElement("canvas");
let bands = [[16, 38, 14], [38, 58, 12], [58, 82, 8]];
let running = false, shooting = false, queue = [], sending = 0, sent = 0, stream = null, still = null, lock = null, finishing = false, busy = true, expired = false, camId = "";

function show(id) { for (const s of ["home", "cam", "wait"]) $(s).hidden = s !== id; }
function warn(t) { $("msg").textContent = t; $("msg").hidden = !t; }

// ---------------------------------------------------------------- camera
async function startCamera() {
  warn("");
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    warn("This browser does not allow camera use on this page. Send photos from the gallery instead.");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: false, video: {
      facingMode: {ideal: "environment"}, width: {ideal: 3840}, height: {ideal: 2160}, frameRate: {ideal: 30}}});
  } catch (e) {
    warn(e.name === "NotAllowedError" ? "Camera access was refused. Allow it in the browser's site settings, or send photos from the gallery."
      : "The camera could not be started. Close other camera apps and try again.");
    return;
  }
  video.srcObject = stream;
  await video.play().catch(() => {});
  const track = stream.getVideoTracks()[0];
  // Android browsers can take true full-resolution stills; elsewhere the video frame is used
  still = null;
  if ("ImageCapture" in window) {
    try {
      const ic = new ImageCapture(track), cap = await ic.getPhotoCapabilities();
      if (cap.imageWidth && cap.imageWidth.max > 1.15 * Math.max(video.videoWidth, video.videoHeight)) still = ic;
    } catch (e) { still = null; }
  }
  try { lock = await navigator.wakeLock.request("screen"); } catch (e) { /* optional */ }
  track.addEventListener("ended", () => { if (running) stopCamera("The camera was interrupted. Tap Start camera to carry on; photos so far are kept."); });
  running = true; finishing = false;
  busy = true; $("shutter").disabled = true;       // until the PC has answered once
  camId = Math.random().toString(36).slice(2, 10);  // another camera has another zoom
  advise("Starting camera", false);
  show("cam");
  loop();
}

function stopCamera(message) {
  running = false;
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  if (lock) { lock.release().catch(() => {}); lock = null; }
  if (message) { show("home"); warn(message); }
}

function grab(side, quality) {
  const w = video.videoWidth, h = video.videoHeight, s = side ? Math.min(1, side / Math.max(w, h)) : 1;
  canvas.width = Math.round(w * s); canvas.height = Math.round(h * s);
  canvas.getContext("2d", {alpha: false}).drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise(r => canvas.toBlob(r, "image/jpeg", quality));
}

async function loop() {
  let slow = 300;
  while (running) {
    if (shooting || !video.videoWidth || document.hidden) { await sleep(60); continue; }
    const t0 = performance.now();
    try {
      const b = await grab(slow > 700 ? 640 : 960, slow > 700 ? 0.6 : 0.75);
      if (!b) { await sleep(100); continue; }
      const r = await fetch("frame?cam=" + camId, {method: "POST", body: b});
      if (r.status === 404) return linkExpired();
      if (!r.ok) throw new Error(r.status);
      const m = await r.json();
      if (!running) return;
      slow = 0.7 * slow + 0.3 * (performance.now() - t0);
      busy = !!m.busy; $("shutter").disabled = busy;
      if (busy) { $("outline").setAttribute("points", ""); $("finish").disabled = true; $("finish").textContent = "Finish"; advise("The PC is still working on the last scan", false); await sleep(1500); continue; }
      draw(m);
      if (m.capture) await shoot();
    } catch (e) {
      $("outline").setAttribute("points", "");
      advise("Connection to the PC lost. Trying again", false);
      await sleep(1000);
    }
    await sleep(Math.max(0, 140 - (performance.now() - t0)));
  }
}
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function shoot() {
  if (shooting || busy) return;
  shooting = true;
  try {
    let b = null;
    if (still) {
      try { b = await Promise.race([still.takePhoto(), sleep(4000).then(() => null)]); } catch (e) { b = null; }
      if (!b) still = null;           // unreliable on this phone: use video frames from now on
    }
    if (!b) b = await grab(0, 0.93);
    if (b) { queue.push({blob: b, live: 1, cam: camId, tries: 0}); pump(); flash(); }
  } finally { shooting = false; }
}

function flash() {
  const f = $("flash"); f.classList.remove("on"); void f.offsetWidth; f.classList.add("on");
  if (navigator.vibrate) navigator.vibrate(30);
}

// ---------------------------------------------------------------- sending (never blocks shooting)
async function pump() {
  while (!expired && queue.length && sending < 2) {
    const q = queue.shift();
    sending++;
    (async () => {
      let again = false;
      try {
        const r = await fetch(`photo?live=${q.live}&cam=${q.cam || ""}`, {method: "POST", body: q.blob});
        if (r.status === 404) { sending--; queue.unshift(q); return linkExpired(); }
        if (r.status >= 500) throw new Error(r.status);
        const m = await r.json();
        if (m.busy) { again = true; waiting("The PC is still working on the last scan. Your photos are sent as soon as it is done."); await sleep(2000); }
        else { sent++; waiting("Keep this page open."); if (m.ok) covered(m.scan); else if (q.live && running) advise(m.reason, false, 1200); else q.live || (failed.push(m.reason)); }
      } catch (e) { again = true; waiting("Connection to the PC lost. Trying again. Keep this page open."); await sleep(Math.min(8000, 500 * 2 ** q.tries++)); }
      sending--;
      if (again) queue.unshift(q);
      queued(); pump();
    })();
  }
  queued();
}
function waiting(t) { if (!$("wait").hidden && batch) $("wmsg").textContent = t; }
// the PC program was restarted, so this page's key is no longer valid
function linkExpired() {
  if (expired) return;
  expired = true; stopCamera(); batch = 0;
  const n = pending(); queue = [];
  show("home"); $("start").disabled = $("pick").disabled = true; document.querySelector(".file").hidden = true;
  warn("This link has ended because the program on the PC was restarted. Scan the new code shown on the PC."
    + (n ? ` ${n} ${n === 1 ? "photo was" : "photos were"} not sent.` : ""));
}
let failed = [], batch = 0;
function pending() { return queue.length + sending; }
function queued() {
  const n = pending();
  $("queue").textContent = n ? `sending ${n}` : "angles covered";
  if (!$("wait").hidden && batch) {
    $("wbar").value = (batch - n) / batch;
    if (!n) uploadsDone();
  }
}

// ---------------------------------------------------------------- drawing
let hold = 0;
function advise(t, go, ms) {
  if (!ms && performance.now() < hold) return;
  if (ms) hold = performance.now() + ms;
  $("advice").textContent = t; $("advice").classList.toggle("go", !!go);
}
let last = {done: []};
function draw(m) {
  advise(m.advice || "", m.capture);
  const w = video.videoWidth, h = video.videoHeight;
  $("over").setAttribute("viewBox", `0 0 ${w} ${h}`);
  $("picr").setAttribute("width", w); $("picr").setAttribute("height", h);
  $("outline").setAttribute("points", m.found ? m.corners.map(c => `${c[0] * w},${c[1] * h}`).join(" ") : "");
  last = {done: m.done, total: m.total, az: m.found ? m.az : last.az, cell: m.cell, photos: m.photos};
  dome();
}
function covered(scan) { if (scan) { last.done = scan.done; last.total = scan.total; last.photos = scan.photos; dome(); } }
function dome() {
  const az = last.az || 0, done = new Set(last.done);
  let i = 0, out = "";
  const R = [[56, 40], [39, 23], [22, 0.01]];
  bands.forEach(([, , n], b) => {
    for (let k = 0; k < n; k++, i++) {
      const a = 360 / n * k - az - 90, d = 180 / n;
      out += `<path class="${done.has(i) ? "done" : ""} ${last.cell === i ? "here" : ""}" d="${wedge(R[b][1], R[b][0], a - d, a + d)}"/>`;
    }
  });
  $("dome").innerHTML = out;
  $("count").textContent = `${done.size} / ${last.total || i}`;
  const ready = (last.photos || 0) >= 20;
  $("finish").disabled = !ready;
  $("finish").textContent = ready ? (done.size >= (last.total || i) ? "Finish" : "Finish now") : `Finish (after ${20 - (last.photos || 0)} more)`;
}
function wedge(r0, r1, a0, a1) {
  const p = (r, a) => { a *= Math.PI / 180; return `${(r * Math.cos(a)).toFixed(2)} ${(-r * Math.sin(a)).toFixed(2)}`; };
  return `M${p(r1, a0)}A${r1} ${r1} 0 0 0 ${p(r1, a1)}L${p(r0, a1)}A${r0} ${r0} 0 0 1 ${p(r0, a0)}Z`;
}

// ---------------------------------------------------------------- finishing
async function finish() {
  finishing = true;
  stopCamera();
  show("wait");
  $("wtitle").textContent = "Sending photos"; $("wmsg").textContent = "Keep this page open.";
  $("more").hidden = $("again").hidden = true;
  batch = Math.max(pending(), 1);
  queued();
}
async function uploadsDone() {
  batch = 0;
  if (finishing) return build();
  const s = await status();
  const n = s && s.scan ? s.scan.photos : 0;
  $("wtitle").textContent = `${n} photos on the PC`;
  $("wmsg").textContent = failed.length ? `${failed.length} could not be used: ${failed[0]}.` : n < 30 ? "30 to 60 photos from all round give the best accuracy. You can add more." : "Ready.";
  failed = [];
  $("more").hidden = n < 12; $("again").hidden = false; $("again").textContent = "Add more photos";
}
async function status() { try { const r = await fetch("status"); if (r.status === 404) { linkExpired(); return null; } const m = await r.json(); if (m.bands) bands = m.bands; return m; } catch (e) { return null; } }
async function build() {
  $("more").hidden = $("again").hidden = true;
  $("wtitle").textContent = "Building the model on your PC";
  let id = null;
  try {
    const r = await fetch("finish", {method: "POST"});
    if (r.status === 404) return linkExpired();
    const m = await r.json(); id = m.id;
    if (!m.ok) { $("wtitle").textContent = "More photos needed"; $("wmsg").textContent = m.reason; $("again").hidden = false; $("again").textContent = "Take more photos"; return; }
  } catch (e) { $("wmsg").textContent = "Connection to the PC lost. Trying again"; await sleep(1500); return expired ? null : build(); }
  let more = false;
  for (;;) {
    await sleep(1500);
    const s = await status();
    if (expired) return;
    if (!s) $("wmsg").textContent = "Connection to the PC lost. Trying again";
    if (!s) continue;
    const b = s.built && s.built.id === id ? s.built : s.scan;      // another phone may have started the next scan
    if (!b) continue;
    $("wbar").value = b.progress; $("wmsg").textContent = b.message || "Working";
    if (b.stage === "done") { $("wtitle").textContent = "Done"; $("wmsg").textContent = "The model and its dimensions are on your PC."; break; }
    if (b.stage === "failed") { $("wtitle").textContent = "The scan did not work"; $("wmsg").textContent = b.error; break; }
    if (b.stage === "capture") { $("wtitle").textContent = "Stopped on the PC"; $("wmsg").textContent = "The photos are kept, so you can add more. To scan something else, press New scan on the PC first."; more = true; break; }
  }
  $("again").hidden = false; $("again").textContent = more ? "Take more photos" : "Scan something else"; finishing = false;
}

$("start").onclick = startCamera;
$("shutter").onclick = shoot;
$("finish").onclick = finish;
$("more").onclick = build;
$("again").onclick = () => { last = {done: []}; show("home"); };
$("pick").onchange = e => {
  const files = [...e.target.files]; e.target.value = "";
  if (!files.length) return;
  finishing = false; show("wait");
  $("wtitle").textContent = "Sending photos"; $("wmsg").textContent = "Keep this page open."; $("more").hidden = $("again").hidden = true;
  batch = files.length;
  files.forEach(f => queue.push({blob: f, live: 0, tries: 0}));
  pump();
};
status().then(dome);
