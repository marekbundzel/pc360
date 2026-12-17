// Cave 360 viewer, web version: YouTube 360 player (IFrame API) + map canvas, synced both ways.
// Data: data.json from pc360.viewer_web (positions in metres from the entrance, north up; no earth coordinates).
"use strict";

const $ = (id) => document.getElementById(id);
let DATA = null, clip = null;          // current clip object
const state = { yaw: 0, pitch: 0, fov: 100, layer: 0, follow: true, all: true, ahead: false };
// YouTube spherical yaw grows when the view turns LEFT (API docs); ours grows to the right.
const YT_YAW = new URLSearchParams(location.search).get("yaw") === "flip" ? 1 : -1;   // YouTube yaw grows to the LEFT (measured in Chrome 2026-12-15: +10 deg moves the scene right)

// ---------------------------------------------------------------- clip track interpolation
function idxAt(c, t) {                 // last sample index with c.t[i] <= t
  let lo = 0, hi = c.t.length - 1;
  if (t <= c.t[0]) return 0;
  if (t >= c.t[hi]) return hi;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (c.t[m] <= t) lo = m; else hi = m; }
  return lo;
}
function poseAt(c, t) {
  const i = idxAt(c, t), j = Math.min(i + 1, c.t.length - 1);
  const dt = c.t[j] - c.t[i], w = dt > 0 ? Math.min(Math.max((t - c.t[i]) / dt, 0), 1) : 0;
  const dh = ((c.h[j] - c.h[i] + 540) % 360) - 180;
  return { e: c.e[i] + w * (c.e[j] - c.e[i]), n: c.n[i] + w * (c.n[j] - c.n[i]), z: c.z[i] + w * (c.z[j] - c.z[i]),
           h: (c.h[i] + w * dh + 360) % 360 };
}
function travelBearing(c, t, win = 1.5) {   // compass bearing of the motion around t, null if standing still
  const a = poseAt(c, Math.max(c.t[0], t - win)), b = poseAt(c, Math.min(c.t[c.t.length - 1], t + win));
  const de = b.e - a.e, dn = b.n - a.n;
  return Math.hypot(de, dn) < 0.4 ? null : (Math.atan2(de, dn) * 180 / Math.PI + 360) % 360;
}
function setAhead(v) { state.ahead = v; $("lookahead").checked = v; }

// ---------------------------------------------------------------- YouTube player
let player = null, ready = false, pending = null, lastSet = null, lastSetTime = 0, setHist = [], grabTime = -1e9;
const P = {
  time() { return ready && clip ? (player.getCurrentTime() || 0) + clip.start : 0; },
  paused() { return !ready || player.getPlayerState() !== YT.PlayerState.PLAYING; },
  seek(t) { if (ready) player.seekTo(Math.max(0, t - clip.start), true); },
  sph() { const s = ready && player.getSphericalProperties ? player.getSphericalProperties() : null; return s && "yaw" in s ? s : null; },
  look(yaw, pitch, fov) {                    // our convention: yaw + = right, pitch + = up
    if (!ready || !player.setSphericalProperties) return;
    const s = P.sph(); if (!s) return;
    const y = ((YT_YAW * yaw) % 360 + 360) % 360;
    player.setSphericalProperties({ yaw: y, pitch: Math.max(-89, Math.min(89, pitch)), roll: 0, fov: fov ?? s.fov });
    lastSet = { yaw: y, pitch }; lastSetTime = performance.now();
    setHist.push({ t: lastSetTime, yaw: y, pitch }); while (setHist.length && setHist[0].t < lastSetTime - 1500) setHist.shift();
  },
};
function loadYT() {
  window.onYouTubeIframeAPIReady = () => {
    player = new YT.Player("yt", {
      width: "100%", height: "100%",
      playerVars: { playsinline: 1, rel: 0, modestbranding: 1, iv_load_policy: 3, origin: location.origin },
      events: {
        onReady: () => { ready = true; if (pending) { const p = pending; pending = null; loadClip(p.c, p.t, p.play, true); } },
        onStateChange: () => (mapDirty = true),
      },
    });
  };
  const s = document.createElement("script"); s.src = "https://www.youtube.com/iframe_api"; document.head.appendChild(s);
}

// ---------------------------------------------------------------- map
const mapc = $("map"), ctx = mapc.getContext("2d");
const view = { cx: 0, cy: 0, mpp: 0.5 };       // centre (E,N), metres per CSS pixel
let mapDirty = true;
const COLORS = ["#4fc3f7", "#81c784", "#ba68c8", "#4dd0e1", "#aed581", "#9575cd", "#64b5f6", "#f06292", "#a1887f", "#90a4ae"];

function toScreen(E, N) { return [mapc.clientWidth / 2 + (E - view.cx) / view.mpp, mapc.clientHeight / 2 - (N - view.cy) / view.mpp]; }
function toMap(x, y) { return [view.cx + (x - mapc.clientWidth / 2) * view.mpp, view.cy - (y - mapc.clientHeight / 2) * view.mpp]; }
function hfov() { const s = P.sph(); return s ? s.fov : state.fov; }   // YouTube fov is along the longer (horizontal) edge

function drawMap() {
  const dpr = window.devicePixelRatio || 1, W = mapc.clientWidth, H = mapc.clientHeight;
  if (mapc.width !== Math.round(W * dpr) || mapc.height !== Math.round(H * dpr)) { mapc.width = Math.round(W * dpr); mapc.height = Math.round(H * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const L = layers[state.layer];
  ctx.fillStyle = L.bg; ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingEnabled = view.mpp > 0.05;
  if (L.img && L.img.complete) {
    const [x, y] = toScreen(L.west, L.north), s = L.res / view.mpp;
    ctx.drawImage(L.img, x, y, L.w * s, L.h * s);
  }
  const trail = (c, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    for (let i = 0; i < c.t.length; i++) { const [x, y] = toScreen(c.e[i], c.n[i]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke();
  };
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  if (state.all) DATA.clips.forEach((c) => { if (c !== clip) trail(c, c.color, 1.6); });
  if (clip) {
    trail(clip, "rgba(0,0,0,.55)", 5); trail(clip, "#ff9800", 2.6);
    const p = poseAt(clip, P.time());
    const [x, y] = toScreen(p.e, p.n);
    const hd = (p.h + DATA.yaw_sign * state.yaw) * Math.PI / 180, half = hfov() / 2 * Math.PI / 180;
    const len = Math.max(60, 10 / view.mpp);
    ctx.fillStyle = "rgba(255,235,59,.35)"; ctx.strokeStyle = "rgba(255,235,59,.9)"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, y);
    const a0 = hd - half - Math.PI / 2, a1 = hd + half - Math.PI / 2;
    ctx.arc(x, y, len, a0, a1); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#e53935"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    $("mapinfo").textContent = `${p.e.toFixed(1)} m E, ${p.n.toFixed(1)} m N of the entrance, depth ${(-p.z).toFixed(1)} m\nlooking ${Math.round(((hd * 180 / Math.PI) % 360 + 360) % 360)}°`;
  }
  drawScale(W, H);
}

function drawScale(W, H) {
  const target = 120 * view.mpp, p = 10 ** Math.floor(Math.log10(target));
  const m = [1, 2, 5, 10].map((k) => k * p).filter((v) => v <= target).pop() || p, px = m / view.mpp;
  const x = W - px - 16, y = H - 26;
  ctx.fillStyle = "rgba(0,0,0,.55)"; ctx.fillRect(x - 6, y - 16, px + 12, 26);
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + px, y);
  ctx.moveTo(x, y - 4); ctx.lineTo(x, y + 4); ctx.moveTo(x + px, y - 4); ctx.lineTo(x + px, y + 4); ctx.stroke();
  ctx.fillStyle = "#fff"; ctx.font = "11px system-ui"; ctx.textAlign = "center"; ctx.fillText(`${m} m`, x + px / 2, y - 5);
  const nx = W - 24, ny = 30;
  ctx.fillStyle = "rgba(0,0,0,.55)"; ctx.beginPath(); ctx.arc(nx, ny, 17, 0, 2 * Math.PI); ctx.fill();
  ctx.fillStyle = "#fff"; ctx.beginPath(); ctx.moveTo(nx, ny - 13); ctx.lineTo(nx + 6, ny + 4); ctx.lineTo(nx, ny); ctx.lineTo(nx - 6, ny + 4); ctx.fill();
  ctx.fillText("N", nx, ny + 14);
}

function fitAll() {
  let e0 = 1e12, e1 = -1e12, n0 = 1e12, n1 = -1e12;
  DATA.clips.forEach((c) => { c.e.forEach((v) => { e0 = Math.min(e0, v); e1 = Math.max(e1, v); });
                              c.n.forEach((v) => { n0 = Math.min(n0, v); n1 = Math.max(n1, v); }); });
  view.cx = (e0 + e1) / 2; view.cy = (n0 + n1) / 2;
  view.mpp = Math.max((e1 - e0) / (mapc.clientWidth - 40), (n1 - n0) / (mapc.clientHeight - 40));
  mapDirty = true;
}

function isSwipe(e) {
  if (e.ctrlKey || e.deltaMode !== 0) return false;
  if (e.deltaX !== 0) return true;
  return e.wheelDeltaY !== undefined && e.wheelDeltaY % 120 !== 0;
}

(function mapMouse() {
  let drag = null;
  mapc.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, cx: view.cx, cy: view.cy, moved: false };
    mapc.setPointerCapture(e.pointerId); });
  mapc.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) drag.moved = true;
    if (drag.moved) { view.cx = drag.cx - dx * view.mpp; view.cy = drag.cy + dy * view.mpp; setFollow(false); mapDirty = true; }
  });
  mapc.addEventListener("pointerup", (e) => {
    const d = drag; drag = null;
    if (d && !d.moved) { const r = mapc.getBoundingClientRect(); mapClick(e.clientX - r.left, e.clientY - r.top); }
  });
  mapc.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (isSwipe(e)) { view.cx += e.deltaX * view.mpp; view.cy -= e.deltaY * view.mpp; setFollow(false); mapDirty = true; return; }
    const r = mapc.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const [E, N] = toMap(x, y), k = Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.0015));
    view.mpp = Math.max(0.01, Math.min(5, view.mpp * k));
    if (!state.follow) { view.cx = E - (x - mapc.clientWidth / 2) * view.mpp; view.cy = N + (y - mapc.clientHeight / 2) * view.mpp; }
    mapDirty = true;
  }, { passive: false });
})();

function passesNear(E, N, radius) {
  const out = [];
  for (const c of DATA.clips) {
    let best = null;
    const flush = () => { if (best) out.push(best); best = null; };
    for (let i = 0; i < c.t.length; i++) {
      const j = Math.min(i + 1, c.t.length - 1);
      const ax = c.e[i], ay = c.n[i], bx = c.e[j] - ax, by = c.n[j] - ay, L2 = bx * bx + by * by;
      const w = L2 > 0 ? Math.max(0, Math.min(1, ((E - ax) * bx + (N - ay) * by) / L2)) : 0;
      const d = Math.hypot(E - ax - w * bx, N - ay - w * by), t = c.t[i] + w * (c.t[j] - c.t[i]);
      if (d < radius) { if (!best || d < best.d) best = { c, t, d }; }
      else if (best && Math.hypot(E - ax, N - ay) > radius * 2) flush();
    }
    flush();
  }
  return out.sort((a, b) => a.d - b.d);
}

function mapClick(x, y) {
  hidePopup();
  const [E, N] = toMap(x, y);
  const hits = passesNear(E, N, Math.max(2.5, 14 * view.mpp));
  if (!hits.length) return;
  if (hits.length === 1) { jumpTo(hits[0].c, hits[0].t); return; }
  const pop = $("popup");
  pop.innerHTML = `<div class="title">${hits.length} passes here: choose one</div>` + hits.map((h, k) =>
    `<div class="item" data-k="${k}"><span class="sw" style="background:${h.c === clip ? "#ff9800" : h.c.color}"></span>${esc(h.c.name)} — ${fmt(h.t)} <span style="color:#888">(${h.d.toFixed(1)} m)</span></div>`).join("");
  pop.hidden = false;
  const W = mapc.clientWidth, H = mapc.clientHeight;
  pop.style.left = Math.min(x + 10, W - pop.offsetWidth - 6) + "px";
  pop.style.top = Math.min(y + 10, H - pop.offsetHeight - 6) + "px";
  pop.querySelectorAll(".item").forEach((el) => el.addEventListener("click", () => { const h = hits[+el.dataset.k]; hidePopup(); jumpTo(h.c, h.t); }));
}
function hidePopup() { $("popup").hidden = true; }
function esc(s) { return s.replace(/[&<>]/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[ch])); }

// ---------------------------------------------------------------- clips and playback
function fmt(t) { t = Math.max(0, t || 0); const m = Math.floor(t / 60), s = Math.floor(t % 60); return `${m}:${String(s).padStart(2, "0")}`; }

function loadClip(c, t, play, force) {
  if (!ready) { pending = { c, t, play }; clip = c; $("clip").value = c.vid; return; }
  const was = play ?? !P.paused();
  if (clip === c && !force) { if (t != null) P.seek(t); if (was) player.playVideo(); return; }
  clip = c; $("clip").value = c.vid;
  const opts = { videoId: c.yt, startSeconds: Math.max(0, (t ?? 0) - c.start) };
  was ? player.loadVideoById(opts) : player.cueVideoById(opts);
  $("clipinfo").textContent = `${fmt(c.t[c.t.length - 1] - c.t[0])} · ${trailLength(c).toFixed(0)} m of trail`;
  mapDirty = true;
}
function jumpTo(c, t) { loadClip(c, t, !P.paused()); if (state.follow) centreOnPose(poseAt(c, t)); }
function trailLength(c) { let s = 0; for (let i = 1; i < c.t.length; i++) s += Math.hypot(c.e[i] - c.e[i - 1], c.n[i] - c.n[i - 1]); return s; }
function centreOnPose(p) { view.cx = p.e; view.cy = p.n; mapDirty = true; }
function centreOnCamera() { if (clip) centreOnPose(poseAt(clip, P.time())); }
function setFollow(v) { state.follow = v; $("follow").checked = v; }

$("resetview").onclick = () => { setAhead(false); P.look(0, 0); };
$("follow").onchange = () => { state.follow = $("follow").checked; if (state.follow) centreOnCamera(); };
$("lookahead").onchange = () => setAhead($("lookahead").checked);
$("alltrails").onchange = () => { state.all = $("alltrails").checked; mapDirty = true; };
$("layer").onchange = () => { state.layer = +$("layer").value; mapDirty = true; };
$("clip").onchange = () => loadClip(DATA.clips.find((c) => c.vid === $("clip").value), null, false);
$("helpbtn").onclick = () => ($("help").hidden = !$("help").hidden);
$("helpclose").onclick = () => ($("help").hidden = true);

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT" && e.target.type !== "checkbox") return;
  const k = e.key;
  if (k === " " && ready) { e.preventDefault(); P.paused() ? player.playVideo() : player.pauseVideo(); }
  else if (k === "ArrowRight") { e.preventDefault(); P.seek(P.time() + (e.shiftKey ? 30 : 5)); }
  else if (k === "ArrowLeft") { e.preventDefault(); P.seek(P.time() - (e.shiftKey ? 30 : 5)); }
  else if (k === "r" || k === "R") $("resetview").onclick();
  else if (k === "l" || k === "L") setAhead(!state.ahead);
  else if (k === "f" || k === "F") { setFollow(!state.follow); if (state.follow) centreOnCamera(); }
  else if (k === "Home") { setFollow(false); fitAll(); }
  else if (k === "Escape") { hidePopup(); $("help").hidden = true; }
});

(function divider() {
  const d = $("divider"), vp = $("videopane");
  let on = false;
  d.addEventListener("pointerdown", (e) => { on = true; d.setPointerCapture(e.pointerId); vp.style.pointerEvents = "none"; });
  d.addEventListener("pointermove", (e) => { if (!on) return; const f = Math.max(0.2, Math.min(0.85, e.clientX / window.innerWidth));
    vp.style.flex = `0 0 ${f * 100}%`; mapDirty = true; });
  d.addEventListener("pointerup", () => { on = false; vp.style.pointerEvents = ""; });
})();
(function grab() {                         // drag-to-look over the YouTube player (embeds ignore drags on 360 videos)
  const g = $("grab");
  let d = null, wheelT = 0;
  g.addEventListener("pointerdown", (e) => {
    if (!ready) return;
    const s = P.sph();
    d = { x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: s ? s.pitch : state.pitch, moved: false };
    g.setPointerCapture(e.pointerId);
  });
  g.addEventListener("pointermove", (e) => {
    if (!d) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (!d.moved && Math.hypot(dx, dy) < 5) return;
    if (!d.moved) { d.moved = true; g.classList.add("on"); setAhead(false); }
    const k = (state.fov || 100) / Math.max(g.clientWidth, g.clientHeight + 148);   // degrees per pixel (fov is along the longer side)
    P.look(d.yaw - dx * k, d.pitch + dy * k);
    setHist = [];
  });
  const end = () => {
    if (!d) return;
    if (!d.moved && ready) P.paused() ? player.playVideo() : player.pauseVideo();
    d = null; g.classList.remove("on");
  };
  g.addEventListener("pointerup", end);
  g.addEventListener("pointercancel", () => { d = null; g.classList.remove("on"); });
  g.addEventListener("wheel", (e) => {
    e.preventDefault();
    const now = performance.now(); if (now - wheelT < 30) return; wheelT = now;
    const f = Math.max(30, Math.min(120, (state.fov || 100) * Math.exp(e.deltaY * 0.0015)));
    state.fov = f; P.look(state.yaw, state.pitch, f);
  }, { passive: false });
})();
window.addEventListener("resize", () => (mapDirty = true));
window.addEventListener("blur", () => setTimeout(() => {
  if (document.activeElement && document.activeElement.tagName === "IFRAME") grabTime = performance.now();
}, 0));
// back on the page: take focus out of the video again (keys work, and the next press in the video counts as a grab)
document.addEventListener("pointermove", () => { const f = document.activeElement; if (f && f.tagName === "IFRAME") f.blur(); });

// ---------------------------------------------------------------- main loop + state persistence
let lastT = -1, lastSave = 0, lastFrame = performance.now(), lastYaw = null;
function frame(now) {
  const t = P.time(), s = P.sph();
  if (s) {
    // the user dragged the video while look-ahead was steering it: hand control back to the user
    // (the player reports its view with a delay, so compare with every view we set in the last 1.5 s)
    if (state.ahead && setHist.length) {
      const off = Math.min(...setHist.map((h) => Math.max(Math.abs(((s.yaw - h.yaw + 540) % 360) - 180), Math.abs(s.pitch - h.pitch))));
      if (off > 2.5) { setAhead(false); setHist = []; }
    }
    const y = YT_YAW * s.yaw;
    if (lastYaw === null || Math.abs(y - lastYaw) > 0.05 || Math.abs(s.pitch - state.pitch) > 0.05 || s.fov !== state.fov) {
      state.yaw = y; state.pitch = s.pitch; state.fov = s.fov; lastYaw = y; mapDirty = true;
    }
  }
  if (state.ahead && clip && s && now - lastSetTime > 80 && now - grabTime > 700) {
    const b = travelBearing(clip, t);
    if (b !== null) {
      const want = DATA.yaw_sign * (b - poseAt(clip, t).h);
      const d = ((want - state.yaw + 540) % 360) - 180;
      const k = 1 - Math.exp(-Math.min(0.25, (now - lastFrame) / 1000) / 0.4);
      P.look(state.yaw + d * Math.max(k, 0.15), state.pitch * (1 - Math.max(k, 0.15)));
    }
  }
  if (t !== lastT) {
    lastT = t;
    if (state.follow) centreOnCamera();
    mapDirty = true;
  }
  if (mapDirty) { mapDirty = false; drawMap(); }
  lastFrame = now;
  if (now - lastSave > 2000 && clip && ready) {
    lastSave = now;
    localStorage.setItem("cave360_viewer", JSON.stringify({ vid: clip.vid, t, layer: state.layer, all: state.all, mpp: view.mpp, ahead: state.ahead }));
  }
  requestAnimationFrame(frame);
}

let layers = [];
fetch("data.json?v=" + (window.ASSET_V || "")).then((r) => r.json()).then((d) => {
  DATA = d;
  DATA.clips.forEach((c, i) => (c.color = COLORS[i % COLORS.length]));
  layers = d.layers.map((l) => {
    const img = new Image(); img.onload = () => (mapDirty = true); img.src = l.file;
    return Object.assign({ img, bg: /dense/i.test(l.name) ? "#0d0d0d" : "#ffffff" }, l);
  });
  layers.forEach((l, i) => $("layer").add(new Option(l.name, i)));
  DATA.clips.forEach((c) => $("clip").add(new Option(`${c.name}  (${fmt(c.t[c.t.length - 1] - c.t[0])})`, c.vid)));
  const saved = JSON.parse(localStorage.getItem("cave360_viewer") || "null");
  state.layer = saved && saved.layer < layers.length ? saved.layer : 0;
  $("layer").value = state.layer;
  fitAll();
  let c0 = DATA.clips[0], t0 = c0.t[0];
  if (saved) {
    c0 = DATA.clips.find((c) => c.vid === saved.vid) || c0; t0 = saved.t || c0.t[0];
    state.all = saved.all ?? true; $("alltrails").checked = state.all; if (saved.mpp) view.mpp = saved.mpp; setAhead(!!saved.ahead);
  }
  loadYT();
  loadClip(c0, t0, false);
  centreOnPose(poseAt(c0, t0));
  requestAnimationFrame(frame);
}).catch((e) => { document.body.innerHTML = `<p style="padding:20px">Could not load data.json: ${e}</p>`; });
