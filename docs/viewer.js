/* Turntable viewer for rebuilt QuickTime VR object movies.
   Each object page sets window.QTVR = {cols, rows, dir, w, h, sets: {original: [...urls], enhanced: [...urls]}}
   before loading this script. Only real frames are ever shown: no blending or interpolation. */
{
const C = window.QTVR;
const COLS = C.cols, ROWS = C.rows, DIR = C.dir || 1, STEP = 360 / COLS;
const BASE_W = C.w, BASE_H = C.h;
const $ = (id) => document.getElementById(id);

const cv = $('cv'), cx = cv.getContext('2d'), stage = $('stage'), bar = $('bar');
let dpr = 1, W = 0, H = 0, dirty = true, lastT = performance.now();
let pos = 0, row = 0, vel = 0, spinning = false, zoom = 1, panX = 0, panY = 0;
let drag = null, pinch = null;
const pts = new Map();
const SPIN_SPEED = 8;                 // views per second when spinning

// --- frames: load the visible set first, the other one only when asked for
const LOADED = {}, DONE = {};
let set = C.sets.enhanced ? 'enhanced' : 'original';
function load(name) {
  if (LOADED[name]) return;
  DONE[name] = 0;
  const order = [...Array(C.sets[name].length).keys()];
  // nearest views first, so turning works while the rest arrives
  order.sort((a, b) => Math.min(Math.abs(a % COLS), COLS - a % COLS) - Math.min(Math.abs(b % COLS), COLS - b % COLS));
  LOADED[name] = new Array(order.length);
  for (const i of order) {
    const im = new Image();
    im.decoding = 'async';
    im.onload = im.onerror = () => { DONE[name]++; progress(); dirty = true; };
    im.src = C.sets[name][i];
    LOADED[name][i] = im;
  }
}
function progress() {
  const n = C.sets[set].length, d = DONE[set] || 0, el = $('loading');
  if (d >= n) { el.classList.add('gone'); return; }
  el.classList.remove('gone');
  el.textContent = `Loading frames… ${d} / ${n}`;
}
function frame(i) {
  const a = LOADED[set] && LOADED[set][i];
  if (a && a.complete && a.naturalWidth) return a;
  for (const k in LOADED) {             // fall back to the other set while loading
    const b = LOADED[k][i];
    if (b && b.complete && b.naturalWidth) return b;
  }
  return null;
}
load(set);

// --- layout and drawing
function resize() {
  dpr = Math.min(window.devicePixelRatio || 1, 3);
  W = innerWidth; H = innerHeight;
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  dirty = true;
}
addEventListener('resize', resize); resize();
const wrap = (p) => ((p % COLS) + COLS) % COLS;
function fit() {
  const TOP = 64, BOTTOM = 76;
  const s = Math.min(W / BASE_W, (H - TOP - BOTTOM) / BASE_H) * 0.98;
  return { s, cy: (TOP - BOTTOM) / 2 };
}
function clampPan() {
  const { s } = fit();
  const mx = Math.max(0, (BASE_W * s * zoom - W) / 2 + 40), my = Math.max(0, (BASE_H * s * zoom - H) / 2 + 40);
  panX = Math.max(-mx, Math.min(mx, panX)); panY = Math.max(-my, Math.min(my, panY));
}
function draw() {
  const { s, cy } = fit();
  cx.setTransform(dpr, 0, 0, dpr, 0, 0);
  cx.fillStyle = '#000'; cx.fillRect(0, 0, W, H);
  cx.imageSmoothingEnabled = true; cx.imageSmoothingQuality = 'high';
  const k = s * zoom, dw = BASE_W * k, dh = BASE_H * k;
  const x = (W - dw) / 2 + panX, y = (H - dh) / 2 + cy + panY;
  const c = wrap(Math.round(pos)), im = frame(row * COLS + c);
  if (im) cx.drawImage(im, x, y, dw, dh);
  $('angle').textContent = Math.round(c * STEP) + '°';
}
function tick(t) {
  const dt = Math.min(0.05, (t - lastT) / 1000); lastT = t;
  if (spinning) { pos += SPIN_SPEED * dt * DIR; dirty = true; }
  else if (!drag && Math.abs(vel) > 0.05) {
    pos += vel * dt; vel *= Math.pow(0.04, dt); dirty = true;
    if (Math.abs(vel) <= 0.05) { vel = 0; snap(); }
  }
  if (dirty) { draw(); dirty = false; }
  requestAnimationFrame(tick);
}
function snap() {
  const target = Math.round(pos), from = pos, t0 = performance.now();
  (function go(t) {
    const u = Math.min(1, (t - t0) / 180);
    pos = from + (target - from) * (1 - Math.pow(1 - u, 3)); dirty = true;
    if (u < 1 && !drag && !spinning && vel === 0) requestAnimationFrame(go); else if (u >= 1) pos = target;
  })(t0);
}

// --- pointer: one finger turns, two fingers pinch and pan, shift/right-drag pans with a mouse
const pxPerView = () => Math.max(8, Math.min(W, 900) / (COLS * 0.9));
let lastTap = 0, downAt = null;
stage.addEventListener('pointerdown', e => {
  stage.setPointerCapture(e.pointerId); pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  downAt = { x: e.clientX, y: e.clientY, n: pts.size };
  spinning = false; setPlay(); vel = 0; hideHint(); wake();
  if (pts.size === 1) {
    drag = { x: e.clientX, y: e.clientY, pos, row, px: panX, py: panY, hist: [[performance.now(), pos]],
             pan: e.shiftKey || e.button === 1 || e.button === 2 };
    stage.classList.add('dragging');
  } else if (pts.size === 2) {
    const [a, b] = [...pts.values()];
    pinch = { d: Math.hypot(a.x - b.x, a.y - b.y), z: zoom, mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2, px: panX, py: panY };
    drag = null;
  }
});
stage.addEventListener('pointermove', e => {
  if (!pts.has(e.pointerId)) return;
  pts.set(e.pointerId, { x: e.clientX, y: e.clientY });
  if (pinch && pts.size === 2) {
    const [a, b] = [...pts.values()];
    const d = Math.hypot(a.x - b.x, a.y - b.y), mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
    zoomAt(Math.max(1, Math.min(4, pinch.z * d / pinch.d)), pinch.mx, pinch.my, pinch);
    if (zoom > 1) { panX += mx - pinch.mx; panY += my - pinch.my; clampPan(); }
    dirty = true;
  } else if (drag) {
    if (drag.pan) {
      panX = drag.px + e.clientX - drag.x; panY = drag.py + e.clientY - drag.y; clampPan();
    } else {
      pos = drag.pos - DIR * (e.clientX - drag.x) / pxPerView();
      if (ROWS > 1) row = Math.max(0, Math.min(ROWS - 1, drag.row + Math.round((e.clientY - drag.y) / 60)));
      const now = performance.now(); drag.hist.push([now, pos]);
      while (drag.hist.length > 2 && now - drag.hist[0][0] > 100) drag.hist.shift();
    }
    dirty = true;
  }
});
function endPointer(e) {
  if (!pts.has(e.pointerId)) return;
  pts.delete(e.pointerId);
  if (drag && !drag.pan) {
    const h = drag.hist, a = h[0], b = h[h.length - 1], dt = (b[0] - a[0]) / 1000;
    vel = dt > 0.01 && performance.now() - b[0] < 80 ? Math.max(-40, Math.min(40, (b[1] - a[1]) / dt)) : 0;
    if (Math.abs(vel) < 0.6) { vel = 0; snap(); }
  }
  drag = null; if (pts.size < 2) pinch = null;
  stage.classList.remove('dragging'); dirty = true;
}
stage.addEventListener('pointerup', endPointer);
stage.addEventListener('pointercancel', endPointer);
stage.addEventListener('contextmenu', e => e.preventDefault());
stage.addEventListener('pointerup', e => {
  const now = performance.now();
  if (!downAt || downAt.n > 1 || Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y) > 8) { lastTap = 0; return; }
  if (now - lastTap < 300) { zoomAt(zoom > 1.5 ? 1 : 2.5, e.clientX, e.clientY); lastTap = 0; } else lastTap = now;
});
function zoomAt(z, sx, sy, base) {
  const b = base || { z: zoom, px: panX, py: panY };
  const cxp = sx - W / 2, cyp = sy - H / 2;
  panX = cxp - (cxp - b.px) * z / b.z; panY = cyp - (cyp - b.py) * z / b.z;
  zoom = z; if (zoom <= 1.001) { zoom = 1; panX = panY = 0; } clampPan(); dirty = true;
}
stage.addEventListener('wheel', e => {
  e.preventDefault(); hideHint(); wake();
  if (e.ctrlKey || Math.abs(e.deltaY) >= Math.abs(e.deltaX)) {
    zoomAt(Math.max(1, Math.min(4, zoom * Math.exp(-e.deltaY * (e.ctrlKey ? 0.01 : 0.0018)))), e.clientX, e.clientY);
  } else {
    pos += DIR * e.deltaX / pxPerView(); vel = 0; dirty = true;
    clearTimeout(stage._t); stage._t = setTimeout(snap, 120);
  }
}, { passive: false });

// --- controls
function setPlay() {
  $('i-play').innerHTML = spinning ? '<path d="M8 5v14M16 5v14"/>' : '<path d="M8 5l11 7-11 7z"/>';
}
function step(n) { spinning = false; setPlay(); vel = 0; pos = Math.round(pos) + n * DIR; dirty = true; wake(); }
$('b-left').onclick = () => step(-1);
$('b-right').onclick = () => step(1);
$('b-play').onclick = () => { spinning = !spinning; if (!spinning) snap(); setPlay(); wake(); };
$('b-zoom').onclick = () => { zoom = 1; panX = panY = 0; dirty = true; };
$('b-full').onclick = () => {
  const d = document, el = d.documentElement;
  try {
    if (d.fullscreenElement || d.webkitFullscreenElement) (d.exitFullscreen || d.webkitExitFullscreen).call(d);
    else { const r = (el.requestFullscreen || el.webkitRequestFullscreen).call(el); if (r && r.catch) r.catch(() => {}); }
  } catch (e) {}
};
const bSet = $('b-set');
function showSet() {
  if (!C.sets.enhanced) { bSet.style.display = 'none'; return; }
  bSet.textContent = set === 'enhanced' ? 'AI-enhanced' : 'Original';
  bSet.classList.toggle('on', set === 'enhanced');
  bSet.title = set === 'enhanced'
    ? 'Enlarged 4x by an AI upscaler (Real-ESRGAN); fine detail may be invented. Tap for the original frames (E)'
    : 'The original frames of the QuickTime VR movie. Tap for the AI-enhanced version (E)';
}
bSet.onclick = () => { set = set === 'enhanced' ? 'original' : 'enhanced'; load(set); progress(); showSet(); dirty = true; wake(); };
showSet();
const panel = $('panel');
$('b-info').onclick = () => { panel.hidden = !panel.hidden; };
addEventListener('keydown', e => {
  if (e.key === 'ArrowLeft') step(-1); else if (e.key === 'ArrowRight') step(1);
  else if (e.key === ' ') { e.preventDefault(); $('b-play').click(); }
  else if (e.key === 'f') $('b-full').click();
  else if (e.key === 'e') bSet.click();
  else if (e.key === 'i') $('b-info').click();
  else if (e.key === 'Escape') panel.hidden = true;
  else if (e.key === '0') $('b-zoom').click();
  else if (e.key === '+' || e.key === '=') zoomAt(Math.min(4, zoom * 1.25), W / 2, H / 2);
  else if (e.key === '-') zoomAt(Math.max(1, zoom / 1.25), W / 2, H / 2);
});
let idleT;
function wake() { bar.classList.remove('idle'); clearTimeout(idleT); idleT = setTimeout(() => bar.classList.add('idle'), 3500); }
function hideHint() { $('hint').classList.add('gone'); }
setTimeout(hideHint, 3500);
progress();
spinning = !matchMedia('(prefers-reduced-motion: reduce)').matches;
setPlay(); wake();
requestAnimationFrame(tick);
}
