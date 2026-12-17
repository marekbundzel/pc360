// Cave 360 viewer: equirectangular video (WebGL) + georeferenced map (canvas), synced both ways.
// Data: /data/data.json from pc360.viewer_build. Map coordinates: UTM (data.utm_zone, north), grid north up.
"use strict";

const $ = (id) => document.getElementById(id);
const video = $("video");
let DATA = null, clip = null;          // current clip object
const state = { yaw: 0, pitch: 0, fov: 75, layer: 0, follow: true, all: true, ahead: false };

// ---------------------------------------------------------------- UTM <-> WGS84 (Snyder series, mm accuracy)
const WGS = (() => {
  const a = 6378137, f = 1 / 298.257223563, e2 = f * (2 - f), ep2 = e2 / (1 - e2), k0 = 0.9996;
  const e4 = e2 * e2, e6 = e4 * e2;
  const M = (p) => a * ((1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * p - (3 * e2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * Math.sin(2 * p)
    + (15 * e4 / 256 + 45 * e6 / 1024) * Math.sin(4 * p) - (35 * e6 / 3072) * Math.sin(6 * p));
  return {
    fwd(lat, lon, zone) {           // degrees -> [E, N]
      const p = lat * Math.PI / 180, l = lon * Math.PI / 180, l0 = ((zone - 1) * 6 - 180 + 3) * Math.PI / 180;
      const N = a / Math.sqrt(1 - e2 * Math.sin(p) ** 2), T = Math.tan(p) ** 2, C = ep2 * Math.cos(p) ** 2, A = Math.cos(p) * (l - l0);
      const E = k0 * N * (A + (1 - T + C) * A ** 3 / 6 + (5 - 18 * T + T * T + 72 * C - 58 * ep2) * A ** 5 / 120) + 500000;
      const Nn = k0 * (M(p) + N * Math.tan(p) * (A * A / 2 + (5 - T + 9 * C + 4 * C * C) * A ** 4 / 24
        + (61 - 58 * T + T * T + 600 * C - 330 * ep2) * A ** 6 / 720));
      return [E, Nn];
    },
    inv(E, Nn, zone) {              // -> [lat, lon] degrees
      const l0 = ((zone - 1) * 6 - 180 + 3) * Math.PI / 180, mu = Nn / k0 / (a * (1 - e2 / 4 - 3 * e4 / 64 - 5 * e6 / 256));
      const e1 = (1 - Math.sqrt(1 - e2)) / (1 + Math.sqrt(1 - e2));
      const p1 = mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * Math.sin(2 * mu) + (21 * e1 * e1 / 16 - 55 * e1 ** 4 / 32) * Math.sin(4 * mu)
        + (151 * e1 ** 3 / 96) * Math.sin(6 * mu) + (1097 * e1 ** 4 / 512) * Math.sin(8 * mu);
      const s = Math.sin(p1), N1 = a / Math.sqrt(1 - e2 * s * s), T1 = Math.tan(p1) ** 2, C1 = ep2 * Math.cos(p1) ** 2;
      const R1 = a * (1 - e2) / (1 - e2 * s * s) ** 1.5, D = (E - 500000) / (N1 * k0);
      const lat = p1 - (N1 * Math.tan(p1) / R1) * (D * D / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 * C1 - 9 * ep2) * D ** 4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1 * T1 - 252 * ep2 - 3 * C1 * C1) * D ** 6 / 720);
      const lon = l0 + (D - (1 + 2 * T1 + C1) * D ** 3 / 6 + (5 - 2 * C1 + 28 * T1 - 3 * C1 * C1 + 8 * ep2 + 24 * T1 * T1) * D ** 5 / 120) / Math.cos(p1);
      return [lat * 180 / Math.PI, lon * 180 / Math.PI];
    },
  };
})();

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
  let dh = ((c.h[j] - c.h[i] + 540) % 360) - 180;
  return { e: c.e[i] + w * (c.e[j] - c.e[i]), n: c.n[i] + w * (c.n[j] - c.n[i]), z: c.z[i] + w * (c.z[j] - c.z[i]),
           h: (c.h[i] + w * dh + 360) % 360 };
}

function travelBearing(c, t, win = 1.5) {   // compass bearing of the motion around t, null if standing still
  const a = poseAt(c, Math.max(c.t[0], t - win)), b = poseAt(c, Math.min(c.t[c.t.length - 1], t + win));
  const de = b.e - a.e, dn = b.n - a.n;
  return Math.hypot(de, dn) < 0.4 ? null : (Math.atan2(de, dn) * 180 / Math.PI + 360) % 360;
}
function setAhead(v) { state.ahead = v; $("lookahead").checked = v; }

// ---------------------------------------------------------------- 360 panorama (WebGL2)
const pano = $("pano");
const gl = pano.getContext("webgl2", { antialias: false, preserveDrawingBuffer: false });
let prog, tex, haveFrame = false, newFrame = false;
(function initGL() {
  const vs = `#version 300 es
    in vec2 p; out vec2 v; void main(){ v = p; gl_Position = vec4(p, 0., 1.); }`;
  const fs = `#version 300 es
    precision highp float; in vec2 v; out vec4 o;
    uniform sampler2D tex; uniform float yaw, pitch, tanv, aspect;
    void main(){
      vec3 d = normalize(vec3(v.x * tanv * aspect, v.y * tanv, 1.0));
      float cp = cos(pitch), sp = sin(pitch);
      d = vec3(d.x, d.y * cp + d.z * sp, -d.y * sp + d.z * cp);        // look up/down
      float cy = cos(yaw), sy = sin(yaw);
      d = vec3(d.x * cy + d.z * sy, d.y, -d.x * sy + d.z * cy);        // turn right = +yaw
      float lon = atan(d.x, d.z), lat = asin(clamp(d.y, -1., 1.));
      o = texture(tex, vec2(fract(0.5 + lon / 6.2831853), 0.5 - lat / 3.1415927));
    }`;
  const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x);
    if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw gl.getShaderInfoLog(x); return x; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs)); gl.linkProgram(prog);
  gl.useProgram(prog);
  const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "p"); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
  tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
})();

function drawPano() {
  const dpr = window.devicePixelRatio || 1, w = Math.round(pano.clientWidth * dpr), h = Math.round(pano.clientHeight * dpr);
  if (pano.width !== w || pano.height !== h) { pano.width = w; pano.height = h; }
  if (newFrame && video.readyState >= 2) {
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, video);
    haveFrame = true; newFrame = false;
  }
  gl.viewport(0, 0, w, h);
  gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  if (!haveFrame) return;
  gl.uniform1f(gl.getUniformLocation(prog, "yaw"), state.yaw * Math.PI / 180);
  gl.uniform1f(gl.getUniformLocation(prog, "pitch"), state.pitch * Math.PI / 180);
  gl.uniform1f(gl.getUniformLocation(prog, "tanv"), Math.tan(state.fov * Math.PI / 360));
  gl.uniform1f(gl.getUniformLocation(prog, "aspect"), w / h);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}
function hfov() { return 2 * Math.atan(Math.tan(state.fov * Math.PI / 360) * pano.clientWidth / pano.clientHeight) * 180 / Math.PI; }

if ("requestVideoFrameCallback" in HTMLVideoElement.prototype) {
  const cb = () => { newFrame = true; video.requestVideoFrameCallback(cb); };
  video.requestVideoFrameCallback(cb);
} else {
  video.addEventListener("timeupdate", () => (newFrame = true));
}
video.addEventListener("seeked", () => (newFrame = true));
video.addEventListener("loadeddata", () => { newFrame = true; $("loading").style.display = "none"; });
video.addEventListener("waiting", () => ($("loading").style.display = "block"));
video.addEventListener("playing", () => ($("loading").style.display = "none"));
video.addEventListener("play", () => ($("play").textContent = "❚❚"));
video.addEventListener("pause", () => ($("play").textContent = "▶"));
video.addEventListener("durationchange", () => { $("seek").max = video.duration; lastT = -1; });

// trackpad (Mac, precision touchpads): two-finger swipe gives pixel deltas that are not multiples of a wheel notch,
// often with deltaX; pinch arrives as a wheel event with ctrlKey. A mouse wheel gives notches (wheelDelta multiple of 120).
function isSwipe(e) {
  if (e.ctrlKey || e.deltaMode !== 0) return false;
  if (e.deltaX !== 0) return true;
  return e.wheelDeltaY !== undefined && e.wheelDeltaY % 120 !== 0;
}

// look around with the mouse
(function panoMouse() {
  let drag = null;
  pano.addEventListener("pointerdown", (e) => { setAhead(false); drag = { x: e.clientX, y: e.clientY, yaw: state.yaw, pitch: state.pitch };
    pano.setPointerCapture(e.pointerId); pano.classList.add("dragging"); });
  pano.addEventListener("pointermove", (e) => {
    if (!drag) return;
    const k = state.fov / pano.clientHeight;
    state.yaw = drag.yaw - (e.clientX - drag.x) * k;
    state.pitch = Math.max(-89, Math.min(89, drag.pitch + (e.clientY - drag.y) * k));
    mapDirty = true;
  });
  const up = () => { drag = null; pano.classList.remove("dragging"); };
  pano.addEventListener("pointerup", up); pano.addEventListener("pointercancel", up);
  pano.addEventListener("wheel", (e) => { e.preventDefault();
    if (isSwipe(e)) {                       // two-finger swipe: look around
      setAhead(false); const k = state.fov / pano.clientHeight;
      state.yaw += e.deltaX * k; state.pitch = Math.max(-89, Math.min(89, state.pitch - e.deltaY * k));
    } else state.fov = Math.max(25, Math.min(120, state.fov * Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.001))));
    mapDirty = true; }, { passive: false });
})();

// ---------------------------------------------------------------- map
const mapc = $("map"), ctx = mapc.getContext("2d");
const view = { cx: 0, cy: 0, mpp: 0.5 };       // centre (E,N), metres per CSS pixel
let mapDirty = true;
const layerImgs = [], tiles = new Map();
const COLORS = ["#4fc3f7", "#81c784", "#ba68c8", "#4dd0e1", "#aed581", "#9575cd", "#64b5f6", "#f06292", "#a1887f", "#90a4ae"];

function toScreen(E, N) { return [mapc.clientWidth / 2 + (E - view.cx) / view.mpp, mapc.clientHeight / 2 - (N - view.cy) / view.mpp]; }
function toMap(x, y) { return [view.cx + (x - mapc.clientWidth / 2) * view.mpp, view.cy - (y - mapc.clientHeight / 2) * view.mpp]; }

function tileImg(z, x, y) {
  const k = `${z}/${x}/${y}`;
  let t = tiles.get(k);
  if (!t) {
    t = new Image(); t.ok = false;
    t.onload = () => { t.ok = true; mapDirty = true; };
    t.onerror = () => { t.bad = true; };
    t.src = `https://mt1.google.com/vt/lyrs=s&x=${x}&y=${y}&z=${z}`;
    tiles.set(k, t);
  }
  return t;
}
function tileLatLon(z, x, y) { const n = 2 ** z; return [Math.atan(Math.sinh(Math.PI * (1 - 2 * y / n))) * 180 / Math.PI, x / n * 360 - 180]; }

function drawGoogle(dpr) {
  const zone = DATA.utm_zone, W = mapc.clientWidth, H = mapc.clientHeight;
  const [lat0] = utmInv(view.cx, view.cy, zone);
  let z = Math.round(Math.log2(156543.03 * Math.cos(lat0 * Math.PI / 180) / (view.mpp / dpr) / 1.0));
  z = Math.max(3, Math.min(20, z));
  const corners = [[0, 0], [W, 0], [0, H], [W, H]].map(([x, y]) => utmInv(...toMap(x, y), zone));
  const n = 2 ** z, tx = (lon) => (lon + 180) / 360 * n,
        ty = (lat) => (1 - Math.log(Math.tan(lat * Math.PI / 180) + 1 / Math.cos(lat * Math.PI / 180)) / Math.PI) / 2 * n;
  const xs = corners.map((c) => tx(c[1])), ys = corners.map((c) => ty(c[0]));
  const x0 = Math.floor(Math.min(...xs)), x1 = Math.floor(Math.max(...xs)), y0 = Math.floor(Math.min(...ys)), y1 = Math.floor(Math.max(...ys));
  if ((x1 - x0 + 1) * (y1 - y0 + 1) > 400) return;
  for (let x = x0; x <= x1; x++) for (let y = y0; y <= y1; y++) {
    // use the tile, or the nearest loaded ancestor while it loads
    let zz = z, xx = x, yy = y, img = tileImg(z, x, y), sub = [0, 0, 256];
    while (!img.ok && zz > z - 4) {
      zz--; const px = xx & 1, py = yy & 1; xx >>= 1; yy >>= 1;
      sub = [(sub[0] + px * 256) / 2, (sub[1] + py * 256) / 2, sub[2] / 2];
      const k = tiles.get(`${zz}/${xx}/${yy}`); img = k || { ok: false };
    }
    if (!img.ok) continue;
    const s = (u, v) => toScreen(...utmFwd(...tileLatLon(z, x + u, y + v), zone));
    const tl = s(0, 0), tr = s(1, 0), bl = s(0, 1);
    const k = 1 / sub[2];
    ctx.setTransform((tr[0] - tl[0]) * k * dpr, (tr[1] - tl[1]) * k * dpr, (bl[0] - tl[0]) * k * dpr, (bl[1] - tl[1]) * k * dpr,
                     tl[0] * dpr, tl[1] * dpr);
    ctx.drawImage(img, sub[0], sub[1], sub[2], sub[2], -0.3, -0.3, sub[2] + 0.6, sub[2] + 0.6);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function drawMap() {
  const dpr = window.devicePixelRatio || 1, W = mapc.clientWidth, H = mapc.clientHeight;
  if (mapc.width !== Math.round(W * dpr) || mapc.height !== Math.round(H * dpr)) { mapc.width = Math.round(W * dpr); mapc.height = Math.round(H * dpr); }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const L = layers[state.layer];
  ctx.fillStyle = L.bg; ctx.fillRect(0, 0, W, H);
  ctx.imageSmoothingEnabled = view.mpp > 0.05;
  if (L.google) drawGoogle(dpr);
  else if (L.img && L.img.complete) {
    const [x, y] = toScreen(L.west, L.north), s = L.res / view.mpp;
    ctx.drawImage(L.img, x, y, L.w * s, L.h * s);
  }
  $("attrib").textContent = L.google ? "Imagery © Google" : "";
  // trails
  const trail = (c, color, width) => {
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
    for (let i = 0; i < c.t.length; i++) { const [x, y] = toScreen(c.e[i], c.n[i]); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }
    ctx.stroke();
  };
  ctx.lineJoin = "round"; ctx.lineCap = "round";
  if (state.all) DATA.clips.forEach((c) => { if (c !== clip) trail(c, c.color, 1.6); });
  if (clip) {
    trail(clip, "rgba(0,0,0,.55)", 5); trail(clip, "#ff9800", 2.6);
    const p = poseAt(clip, video.currentTime || 0);
    const [x, y] = toScreen(p.e, p.n);
    const hd = (p.h + DATA.yaw_sign * state.yaw) * Math.PI / 180, half = hfov() / 2 * Math.PI / 180;
    const len = Math.max(60, 10 / view.mpp);
    ctx.fillStyle = "rgba(255,235,59,.35)"; ctx.strokeStyle = "rgba(255,235,59,.9)"; ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(x, y);
    // screen angle: compass heading h -> direction (sin h, -cos h)
    const a0 = hd - half - Math.PI / 2, a1 = hd + half - Math.PI / 2;
    ctx.arc(x, y, len, a0, a1); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#e53935"; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    $("mapinfo").textContent = `E ${p.e.toFixed(1)}  N ${p.n.toFixed(1)}  depth ${(-p.z).toFixed(1)} m\nlooking ${Math.round(((hd * 180 / Math.PI) % 360 + 360) % 360)}°`;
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
  // north arrow (grid north)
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

// map interaction: pan, zoom, click to jump
(function mapMouse() {
  let drag = null;
  mapc.addEventListener("pointerdown", (e) => { drag = { x: e.clientX, y: e.clientY, cx: view.cx, cy: view.cy, moved: false };
    mapc.setPointerCapture(e.pointerId); });
  mapc.addEventListener("pointermove", (e) => {
    const r = mapc.getBoundingClientRect();
    if (!drag) {
      const [E, N] = toMap(e.clientX - r.left, e.clientY - r.top);
      mapc.title = `E ${E.toFixed(1)}  N ${N.toFixed(1)}`;
      return;
    }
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
    if (isSwipe(e)) {                       // two-finger swipe: pan
      view.cx += e.deltaX * view.mpp; view.cy -= e.deltaY * view.mpp; setFollow(false); mapDirty = true; return;
    }
    const r = mapc.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const [E, N] = toMap(x, y), k = Math.exp(e.deltaY * (e.ctrlKey ? 0.01 : 0.0015));
    view.mpp = Math.max(0.01, Math.min(5, view.mpp * k));
    if (!state.follow) { view.cx = E - (x - mapc.clientWidth / 2) * view.mpp; view.cy = N + (y - mapc.clientHeight / 2) * view.mpp; }
    mapDirty = true;
  }, { passive: false });
})();

function passesNear(E, N, radius) {
  // every pass of every clip within radius: one entry per contiguous run of near samples (loops give several)
  const out = [];
  for (const c of DATA.clips) {
    let best = null;
    const flush = () => { if (best) out.push(best); best = null; };
    for (let i = 0; i < c.t.length; i++) {
      // distance to the segment i..i+1 and the time at the closest point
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

function loadClip(c, t, play) {
  const was = play ?? !video.paused;
  if (clip === c) { video.currentTime = t ?? video.currentTime; if (was) video.play(); return; }
  clip = c; haveFrame = false; $("clip").value = c.vid;
  $("loading").style.display = "block";
  video.src = "data/" + c.video;
  video.playbackRate = +$("speed").value;
  video.addEventListener("loadedmetadata", () => {
    $("seek").max = video.duration;
    video.currentTime = Math.min(t ?? 0, video.duration - 0.05);
    if (was) video.play();
  }, { once: true });
  $("clipinfo").textContent = `${fmt(c.t[c.t.length - 1])} · ${trailLength(c).toFixed(0)} m of trail`;
  mapDirty = true;
}
function jumpTo(c, t) { loadClip(c, t, !video.paused); if (state.follow) centreOnCamera(); }
function trailLength(c) { let s = 0; for (let i = 1; i < c.t.length; i++) s += Math.hypot(c.e[i] - c.e[i - 1], c.n[i] - c.n[i - 1]); return s; }
function centreOnCamera() { if (!clip) return; const p = poseAt(clip, video.currentTime || 0); view.cx = p.e; view.cy = p.n; mapDirty = true; }
function setFollow(v) { state.follow = v; $("follow").checked = v; }

$("play").onclick = () => (video.paused ? video.play() : video.pause());
$("seek").oninput = () => { video.currentTime = +$("seek").value; };
$("speed").onchange = () => (video.playbackRate = +$("speed").value);
$("resetview").onclick = () => { state.yaw = 0; state.pitch = 0; mapDirty = true; };
$("mute").onclick = () => { video.muted = !video.muted; $("mute").textContent = video.muted ? "🔇" : "🔊"; };
$("follow").onchange = () => { state.follow = $("follow").checked; if (state.follow) centreOnCamera(); };
$("lookahead").onchange = () => setAhead($("lookahead").checked);
$("alltrails").onchange = () => { state.all = $("alltrails").checked; mapDirty = true; };
$("layer").onchange = () => { state.layer = +$("layer").value; mapDirty = true; };
$("clip").onchange = () => loadClip(DATA.clips.find((c) => c.vid === $("clip").value), 0, false);
$("helpbtn").onclick = () => ($("help").hidden = !$("help").hidden);
$("helpclose").onclick = () => ($("help").hidden = true);

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT" && e.target.type !== "range" && e.target.type !== "checkbox") return;
  const k = e.key;
  if (k === " ") { e.preventDefault(); video.paused ? video.play() : video.pause(); }
  else if (k === "ArrowRight") { e.preventDefault(); video.currentTime += e.shiftKey ? 30 : 5; }
  else if (k === "ArrowLeft") { e.preventDefault(); video.currentTime -= e.shiftKey ? 30 : 5; }
  else if (k === "." && video.paused) video.currentTime += 1 / 29.97;
  else if (k === "," && video.paused) video.currentTime -= 1 / 29.97;
  else if (k === "r" || k === "R") $("resetview").onclick();
  else if (k === "m" || k === "M") $("mute").onclick();
  else if (k === "l" || k === "L") setAhead(!state.ahead);
  else if (k === "f" || k === "F") { setFollow(!state.follow); if (state.follow) centreOnCamera(); }
  else if (k === "Home") { setFollow(false); fitAll(); }
  else if (k === "Escape") { hidePopup(); $("help").hidden = true; }
});

// resizable split
(function divider() {
  const d = $("divider"), vp = $("videopane");
  let on = false;
  d.addEventListener("pointerdown", (e) => { on = true; d.setPointerCapture(e.pointerId); });
  d.addEventListener("pointermove", (e) => { if (!on) return; const f = Math.max(0.2, Math.min(0.85, e.clientX / window.innerWidth));
    vp.style.flex = `0 0 ${f * 100}%`; mapDirty = true; });
  d.addEventListener("pointerup", () => (on = false));
})();
window.addEventListener("resize", () => (mapDirty = true));

// ---------------------------------------------------------------- main loop + state persistence
let lastT = -1, lastSave = 0, lastFrame = performance.now();
function frame(now) {
  const t = video.currentTime || 0;
  if (state.ahead && clip) {
    const b = travelBearing(clip, t);
    if (b !== null) {
      const want = DATA.yaw_sign * (b - poseAt(clip, t).h);
      const d = ((want - state.yaw + 540) % 360) - 180;
      const k = 1 - Math.exp(-Math.min(0.25, (now - lastFrame) / 1000) / 0.4);  // ~0.4 s time constant
      state.yaw += d * k; state.pitch *= 1 - k; mapDirty = true;
    }
  }
  drawPano();
  if (t !== lastT) {
    lastT = t;
    if (document.activeElement !== $("seek")) $("seek").value = t;
    $("time").textContent = `${fmt(t)} / ${fmt(video.duration)}`;
    if (state.follow) centreOnCamera();
    mapDirty = true;
  }
  if (mapDirty) { mapDirty = false; drawMap(); }
  lastFrame = now;
  if (now - lastSave > 2000 && clip) {
    lastSave = now;
    localStorage.setItem("cave_viewer", JSON.stringify({ vid: clip.vid, t, layer: state.layer, yaw: state.yaw, pitch: state.pitch,
      fov: state.fov, all: state.all, mpp: view.mpp, ahead: state.ahead }));
  }
  requestAnimationFrame(frame);
}

let layers = [];
fetch("data/data.json").then((r) => r.json()).then((d) => {
  DATA = d;
  DATA.clips.forEach((c, i) => (c.color = COLORS[i % COLORS.length]));
  layers = [{ name: "Google satellite", google: true, bg: "#2b2b2b" }].concat(d.layers.map((l) => {
    const img = new Image(); img.onload = () => (mapDirty = true); img.src = "data/" + l.file;
    return Object.assign({ img, bg: /dense/i.test(l.name) ? "#0d0d0d" : "#ffffff" }, l);
  }));
  layers.forEach((l, i) => $("layer").add(new Option(l.name, i)));
  DATA.clips.forEach((c) => $("clip").add(new Option(`${c.name}  (${fmt(c.t[c.t.length - 1])})`, c.vid)));
  const saved = JSON.parse(localStorage.getItem("cave_viewer") || "null");
  state.layer = saved ? saved.layer : Math.max(0, layers.findIndex((l) => /old map/i.test(l.name)));
  $("layer").value = state.layer;
  fitAll();
  let c0 = DATA.clips.find((c) => c.vid === DATA.start) || DATA.clips[0], t0 = 0;
  if (saved) {
    c0 = DATA.clips.find((c) => c.vid === saved.vid) || c0; t0 = saved.t || 0;
    Object.assign(state, { yaw: saved.yaw || 0, pitch: saved.pitch || 0, fov: saved.fov || 75, all: saved.all ?? true });
    $("alltrails").checked = state.all; if (saved.mpp) view.mpp = saved.mpp; setAhead(!!saved.ahead);
  }
  loadClip(c0, t0, false);
  centreOnCamera();
  requestAnimationFrame(frame);
}).catch((e) => { document.body.innerHTML = `<p style="padding:20px">Could not load data/data.json: ${e}</p>`; });

// southern-hemisphere UTM (EPSG 327zz) has a 10,000 km false northing
function utmInv(E, N, zone) { return WGS.inv(E, DATA.north === false ? N - 1e7 : N, zone); }
function utmFwd(lat, lon, zone) { const [e, n] = WGS.fwd(lat, lon, zone); return [e, DATA.north === false ? n + 1e7 : n]; }
