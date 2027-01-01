// open_sol page_common.js: the JavaScript viz/mode_player.html, field_viewer.html and film_viewer.html share.
// viz/page_common.py (render_page) splices it into each page at its PAGE_COMMON marker line when it writes the page, so a written page
// stays one self-contained file. A classic script, not a module: its top level only declares functions, constants and
// state with plain start values (video, pixelRatio, the bounds ...), reading nothing of the page; the functions read the
// page's own globals when called. Each page declares, before it first calls them: $, store, canvas, gl, ready, cam, UP /
// E1 / E2, state (mirror, stretch, axes), stretch(), shownSpan(), overlayCentre(), dataBounds(mirrored), LENGTH_SCALE,
// lengthUnit, PLANAR / NORMAL / PLANE_AXES, axesCanvas / actx, MAX_DRAW, themeColors, MOVABLE, boxBuf, the Plot settings
// (fig, FIGURE_*, FILE_KEYS, SETTING_KEYS, LIMITS_STORE, fieldUnitKey(), quantityKey(), syncSettings()).
// Never write a closing script tag here (render_page refuses it).

// ---------- small helpers: base64 data ----------
function b64bytes(text) { const bin = atob(text); const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i); return out.buffer; }
function f32(text) { return new Float32Array(b64bytes(text)); }
function u32(text) { return new Uint32Array(b64bytes(text)); }
function i16(text) { return new Int16Array(b64bytes(text)); }
function hexRgb(h) { return [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255]; }

// 9 stops each; sequential maps colour magnitudes, diverging maps signed values (the middle stop at 0)
const CMAPS = {
  viridis: ['#440154', '#472d7b', '#3b528b', '#2c728e', '#21918c', '#28ae80', '#5ec962', '#addc30', '#fde725'],
  inferno: ['#000004', '#1f0c48', '#550f6d', '#88226a', '#ba3655', '#e35933', '#f98e09', '#f8c931', '#fcffa4'],
  plasma: ['#0d0887', '#4c02a1', '#7e03a8', '#a92395', '#cc4778', '#e56b5d', '#f89441', '#fdc328', '#f0f921'],
  ice: ['#04051a', '#151a4b', '#1d3a7a', '#1f5f9e', '#2a86b5', '#4fabc4', '#86ccd3', '#c2e7e6', '#f4fbfb'],
  coolwarm: ['#3b4cc0', '#6282ea', '#8db0fe', '#b8d0f9', '#dddcdc', '#f5c4ad', '#f49a7b', '#de604d', '#b40426'],
  rdbu: ['#2166ac', '#4393c3', '#92c5de', '#d1e5f0', '#f7f7f7', '#fddbc7', '#f4a582', '#d6604d', '#b2182b'],
  puor: ['#542788', '#8073ac', '#b2abd2', '#d8daeb', '#f7f7f7', '#fee0b6', '#fdb863', '#e08214', '#b35806'],
  icefire: ['#9be4ff', '#3fa9e6', '#2563b8', '#1b2a5e', '#141414', '#5e1b1b', '#b83a25', '#e6823f', '#ffd59b'],
  seismic: ['#00004d', '#0000a6', '#0000ff', '#8080ff', '#ffffff', '#ff8080', '#ff0000', '#bf0000', '#800000'],   // vivid waves
};
const CMAP_CHOICES = {
  sequential: [['viridis', 'Viridis'], ['inferno', 'Inferno'], ['plasma', 'Plasma'], ['ice', 'Ice']],
  diverging: [['coolwarm', 'Cool–warm'], ['rdbu', 'Blue–red'], ['puor', 'Purple–orange'], ['icefire', 'Ice–fire (dark middle)'], ['seismic', 'Seismic (vivid)']],
};

// what is remembered per file goes by the path of the file: inside a page that shows several (viz.run_page) the address
// is 'about:srcdoc', its base that of the file
function pagePath() { return new URL(document.baseURI).pathname; }

// ---------- camera: vector math and the orbit matrices (the orbit frame and the fit are the page's) ----------
function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
function norm(a) { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function eyeDir() { const c = Math.cos(cam.el); return [0, 1, 2].map((i) => c * (Math.cos(cam.az) * E1[i] + Math.sin(cam.az) * E2[i]) + Math.sin(cam.el) * UP[i]); }
function viewMatrix() {
  const d = eyeDir(); const eye = cam.target.map((t, i) => t + cam.dist * d[i]);
  const f = norm(sub(cam.target, eye)); let s = norm(cross(f, UP)); if (!isFinite(s[0])) s = E1; const u = cross(s, f);
  return new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0,
    -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
}
function projMatrix() { const fov = 30 * Math.PI / 180, a = canvas.width / Math.max(canvas.height, 1);
  const n = cam.dist * 0.02, fa = cam.dist * 20, t = 1 / Math.tan(fov / 2);
  return new Float32Array([t / a, 0, 0, 0, 0, t, 0, 0, 0, 0, (fa + n) / (n - fa), -1, 0, 0, 2 * fa * n / (n - fa), 0]); }

function cameraAxes() { const f = norm(eyeDir().map((v) => -v)); let s = norm(cross(f, UP)); if (!isFinite(s[0])) s = E1;
  return { f, s, u: cross(s, f) }; }

// ---------- units and theme colours ----------
function niceUnit(u) { return (u || '').replace(/^u(?=[a-zA-Z])/, 'µ'); }
const PREFIXES = [[1e12, 'T'], [1e9, 'G'], [1e6, 'M'], [1e3, 'k'], [1, ''], [1e-3, 'm'], [1e-6, 'µ'], [1e-9, 'n'], [1e-12, 'p']];
function prefixable(unit) {
  // no SI prefix on units that start with one (kg, mT, mol), whose first factor has a power (m^2) or that take
  // none (a.u., dB, deg, rad, %, °C)
  return !!unit && !/^[TGMkmµunp][A-Za-z]/.test(unit) && !/^[^/]*(\^|²|³)/.test(unit) && !/^(a\.u\.|1|dB|deg|rad|%|°C)$/.test(unit);
}
// absolute temperatures (DATA.quantity.temperature, K) are shown as value - temperatureShift in temperatureUnit, by the
// Plot setting temperature_unit; data, settings and exported numbers stay in K
const ZERO_CELSIUS = 273.15;
let temperatureShift = 0;
function superscript(n) { return String(n).replace(/[-0-9]/g, (ch) => '⁻⁰¹²³⁴⁵⁶⁷⁸⁹'['-0123456789'.indexOf(ch)]); }
function barScale(lo, hi, unit) {
  // one factor for every tick label of the colour bar, named with the unit: an SI prefix on a plain unit (MPa),
  // else a power of 1000 (×10⁻⁶ m^2)
  const a = Math.max(Math.abs(lo), Math.abs(hi));
  if (!(a > 0) || !isFinite(a)) return { factor: 1, unit: unit || '' };
  if (prefixable(unit) && a >= 1e-12 && a < 1e15) for (const [s, p] of PREFIXES) if (a >= s) return { factor: s, unit: p + unit };
  if (a >= 1e-2 && a < 1e4) return { factor: 1, unit: unit || '' };
  const e = 3 * Math.floor(Math.log10(a) / 3);
  return { factor: Math.pow(10, e), unit: '×10' + superscript(e) + (unit ? ' ' + unit : '') };
}
function cssColor(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function cssRgb(name) { const v = cssColor(name); if (v.startsWith('#')) return hexRgb(v);
  const m = v.match(/[\d.]+/g); return m ? [m[0] / 255, m[1] / 255, m[2] / 255] : [0.5, 0.5, 0.5]; }
function contourInk(cmap) {
  // the colour of every contour line and label (Plot settings contour_color): a word, '#rrggbb', or 'auto' (black over
  // a colour map whose middle is light, else white: one colour that reads over most of the map)
  const v = fig.contour_color;
  if (v.startsWith('#')) return hexRgb(v);
  const [r, g, b] = hexRgb(CMAPS[cmap][4]);
  const dark = v === 'black' || (v === 'auto' && 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.5);
  return dark ? [0.06, 0.07, 0.09] : [1, 1, 1];
}

// ---------- mirror images (DATA.mirrors: { face, axis, position, sign }) ----------
// x' = a x + b per image, sign = the product of its planes' signs; both faces of one axis give one image each side (as
// core.mirror.unfold_field), products across axes
const AXIS_NAMES = ['x', 'y', 'z'];
const IDENTITY_IMAGE = { a: [1, 1, 1], b: [0, 0, 0], sign: 1 };
function mirrorImages(mirrors) {
  let images = [IDENTITY_IMAGE];
  for (const c of [0, 1, 2]) {
    const faces = mirrors.filter((M) => M.axis === AXIS_NAMES[c]);
    if (faces.length) images = images.flatMap((I) => [I, ...faces.map((M) => {
      const a = I.a.slice(), b = I.b.slice(); a[c] = -1; b[c] = 2 * M.position; return { a, b, sign: I.sign * M.sign }; })]);
  }
  return images;
}

// ---------- Plot settings: fig (lengths in m, null = automatic) and the panel's inputs 'fs_<key>' ----------
const rememberedLimits = new Set();            // limit keys taken from the browser (dropped when they miss the data)
function validSetting(k, v) {
  if (k in FIGURE_COLORS) return FIGURE_COLORS[k].includes(v) || (typeof v === 'string' && /^#[0-9a-f]{6}$/.test(v));
  if (k in FIGURE_CHOICES) return FIGURE_CHOICES[k].includes(v);
  if (v === null) return FIGURE_DEFAULTS[k] === null;
  if (typeof v !== 'number' || !isFinite(v)) return false;
  if (FIGURE_LENGTHS.includes(k) || FIGURE_VALUES.includes(k)) return v > 0;
  return !(k in FIGURE_RANGES) || (v >= FIGURE_RANGES[k][0] && v <= FIGURE_RANGES[k][1]);
}
function storedJson(key) { try { const v = JSON.parse(store(key) || 'null'); return v && typeof v === 'object' ? v : {}; }
  catch (e) { return {}; } }
function openingFigure() {
  // the settings a page opens with: the defaults, then what this browser tab remembers (the style for every page; the
  // limits for this file, those in the field's unit only for the same quantity), then DATA.figure
  const out = Object.assign({}, FIGURE_DEFAULTS), style = storedJson('style'), kept = storedJson(LIMITS_STORE);
  for (const k of Object.keys(FIGURE_STYLE)) if (k in style && validSetting(k, style[k])) out[k] = style[k];
  for (const k of FILE_KEYS) if (typeof kept[k] === 'number' && validSetting(k, kept[k])
      && (!fieldUnitKey(k) || kept.quantity === quantityKey())) { out[k] = kept[k]; rememberedLimits.add(k); }
  for (const [k, v] of Object.entries(DATA.figure || {})) if (k in FIGURE_DEFAULTS && validSetting(k, v)) {
    out[k] = v; rememberedLimits.delete(k); }
  return out;
}
function saveFigure() {
  // only what differs from the defaults, so a page with new defaults is not held to the old ones
  store('style', JSON.stringify(Object.fromEntries(Object.keys(FIGURE_STYLE).filter((k) => fig[k] !== FIGURE_STYLE[k]).map((k) => [k, fig[k]]))));
  const kept = { quantity: quantityKey() };
  for (const k of FILE_KEYS) if (fig[k] !== null) kept[k] = fig[k];
  store(LIMITS_STORE, JSON.stringify(kept));
}
function shownLess(k) { return /^color_(min|max)$/.test(k) ? temperatureShift : 0; }   // panel value = stored value * shownPer - shownLess
function shownPer(k) { return /^[xyz]_/.test(k) || FIGURE_LENGTHS.includes(k) ? 1 / LENGTH_SCALE : 1; }   // panel value per stored value (lengths: m -> length units)
function bindSettings(changed) {
  // the panel's inputs set fig, then changed(key) applies it
  for (const k of SETTING_KEYS) {
    const el = $('fs_' + k);
    const take = (typing) => {
      // typing: a ranged number (font sizes, bar length) is applied while typed, once it is a valid value; the limits
      // wait for Enter / leaving the field (half-typed numbers would crop and refit the view)
      let value;
      if (k in FIGURE_COLORS) value = el.value === 'custom' ? $('fs_contour_custom').value.toLowerCase() : el.value;
      else if (el.tagName === 'SELECT') value = FIGURE_CHOICES[k].includes(el.value) ? el.value : +el.value;   // 'auto' or 4
      else if (el.value.trim() === '') value = null;
      else value = Number(((+el.value + shownLess(k)) / shownPer(k)).toPrecision(9));
      if (value === null && FIGURE_DEFAULTS[k] !== null) { if (!typing) syncSettings(); return; }   // a size cannot be empty: as before
      if (!validSetting(k, value)) { el.classList.add('bad'); return; }
      if (value === fig[k]) { el.classList.remove('bad'); return; }
      fig[k] = value;
      changed(k);
    };
    el.addEventListener('change', () => take(false));
    if (k in FIGURE_RANGES) el.addEventListener('input', () => take(true));
  }
  $('fs_contour_custom').addEventListener('input', () => {   // picking a colour makes it the custom one
    $('fs_contour_color').value = 'custom'; $('fs_contour_color').dispatchEvent(new Event('change')); });
}
function syncLimitInputs() {
  // the panel's numbers and choices from fig; a min / max pair that leaves nothing is not applied: marked
  for (const k of SETTING_KEYS) {
    const el = $('fs_' + k);
    el.value = fig[k] === null ? '' : el.tagName === 'SELECT' ? String(fig[k]) : String(Number((fig[k] * shownPer(k) - shownLess(k)).toPrecision(7)));
    el.classList.remove('bad');
  }
  const colourBad = fig.color_min !== null && fig.color_max !== null && !(fig.color_max > fig.color_min);
  $('fs_color_min').classList.toggle('bad', colourBad); $('fs_color_max').classList.toggle('bad', colourBad);
  const [lo, hi] = dataBounds(state.mirror);
  for (const c of [0, 1, 2]) {
    const lower = $('fs_' + AXIS_NAMES[c] + '_min'), upper = $('fs_' + AXIS_NAMES[c] + '_max');
    const flat = PLANAR && c === NORMAL;       // one plane: no range along its normal
    const bad = !flat && (lower.value !== '' || upper.value !== '') && !limitedRange(c, lo[c], hi[c]);
    lower.disabled = upper.disabled = flat;
    lower.classList.toggle('bad', bad); upper.classList.toggle('bad', bad);
    lower.placeholder = flat ? '' : String(Number(lo[c].toPrecision(4)));
    upper.placeholder = flat ? '' : String(Number(hi[c].toPrecision(4)));
  }
}
function syncContourColor(ink) {
  // the contour colour: a word in its select, a colour of its own as 'Custom' with the picker showing it (ink: rgb)
  $('fs_contour_color').value = FIGURE_COLORS.contour_color.includes(fig.contour_color) ? fig.contour_color : 'custom';
  $('fs_contour_custom').value = '#' + ink.map((v) => Math.round(255 * v).toString(16).padStart(2, '0')).join('');
}
function copySettings() {
  const area = $('fs_text'); area.select();
  if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(area.value).catch(() => document.execCommand('copy'));
  else document.execCommand('copy');
}
function movablePanel(panel, head) {
  // the panel is moved by its head, inside the view
  let grab = null;
  head.addEventListener('pointerdown', (e) => {
    if (e.target.closest('button')) return;
    const r = panel.getBoundingClientRect(), frame = panel.parentElement.getBoundingClientRect();
    grab = { dx: e.clientX - r.left, dy: e.clientY - r.top, frame, w: r.width, h: r.height };
    head.setPointerCapture(e.pointerId);
  });
  head.addEventListener('pointermove', (e) => {
    if (!grab) return;
    const x = Math.max(0, Math.min(e.clientX - grab.frame.left - grab.dx, grab.frame.width - grab.w));
    const y = Math.max(0, Math.min(e.clientY - grab.frame.top - grab.dy, grab.frame.height - grab.h));
    panel.style.left = x + 'px'; panel.style.top = y + 'px'; panel.style.right = 'auto'; panel.style.bottom = 'auto';
  });
  head.addEventListener('pointerup', () => { grab = null; });
  head.addEventListener('pointercancel', () => { grab = null; });
}

// ---------- bounds of what is shown: the page's dataBounds under the axis limits, and the stretch of thin axes ----------
// thin geometries: the GUI canvas gives them unequal scales (and its side views a Stretch z); here an axis whose span is
// below 1 / MAX_ASPECT of the largest is stretched by a 1-2-5 factor, named on its axis title and in the readout
const MAX_ASPECT = 4;
function niceUp(x) { const p = Math.pow(10, Math.floor(Math.log10(x)));
  for (const m of [1, 2, 5]) if (m * p >= x * (1 - 1e-9)) return m * p; return 10 * p; }
let bmin, bmax, center, SPAN, LARGEST, AUTO_STRETCH, CAN_STRETCH, STRETCH_TEXT;
let clipLo, clipHi;                           // the axis limits the shaders cut at (length units; +-1e30 = none)
const NO_CLIP_LO = [-1e30, -1e30, -1e30], NO_CLIP_HI = [1e30, 1e30, 1e30];
function limitedRange(c, lo, hi) {
  // axis c's range [lo, hi] under its Plot settings limits (which may reach past the data, as plot limits do):
  // { lo, hi, cutLo, cutHi }, null when the limits leave nothing or the axis is a planar view's normal
  if (PLANAR && c === NORMAL) return null;
  const a = fig[AXIS_NAMES[c] + '_min'], b = fig[AXIS_NAMES[c] + '_max'];
  const out = { lo: a === null ? lo : a / LENGTH_SCALE, hi: b === null ? hi : b / LENGTH_SCALE, cutLo: a !== null, cutHi: b !== null };
  return out.hi > out.lo ? out : null;
}
function setBounds(mirrored) {
  [bmin, bmax] = dataBounds(mirrored);
  clipLo = NO_CLIP_LO.slice(); clipHi = NO_CLIP_HI.slice();
  const slack = 1e-5 * (Math.max(...bmax.map((v, c) => v - bmin[c])) || 1);   // a cut exactly on a layer keeps it
  for (const c of [0, 1, 2]) {
    const R = limitedRange(c, bmin[c], bmax[c]);
    if (!R) continue;
    if (R.cutLo) { bmin[c] = R.lo; clipLo[c] = R.lo - slack; }
    if (R.cutHi) { bmax[c] = R.hi; clipHi[c] = R.hi + slack; }
  }
  center = [0, 1, 2].map((c) => 0.5 * (bmin[c] + bmax[c]));
  SPAN = [0, 1, 2].map((c) => bmax[c] - bmin[c]);
  LARGEST = Math.max(...SPAN) || 1;
  AUTO_STRETCH = SPAN.map((s) => (s > 0 && s * MAX_ASPECT < LARGEST) ? niceUp(LARGEST / (MAX_ASPECT * s)) : 1);
  CAN_STRETCH = AUTO_STRETCH.some((f) => f > 1);
  STRETCH_TEXT = AUTO_STRETCH.map((f, c) => f > 1 ? AXIS_NAMES[c] + ' ×' + f : '').filter(Boolean).join(', ');
}
function dropMissedLimits([lo, hi]) {
  // remembered axis limits that miss the data (another geometry under the same file name) would show nothing: dropped
  for (const c of [0, 1, 2]) {
    const keys = [AXIS_NAMES[c] + '_min', AXIS_NAMES[c] + '_max'], R = limitedRange(c, lo[c], hi[c]);
    if (keys.some((k) => rememberedLimits.has(k)) && (!R || R.lo >= hi[c] || R.hi <= lo[c]))
      for (const k of keys) if (rememberedLimits.has(k)) fig[k] = null;
  }
}
function boxLines() {
  const c = [[bmin[0], bmin[1], bmin[2]], [bmax[0], bmin[1], bmin[2]], [bmax[0], bmax[1], bmin[2]], [bmin[0], bmax[1], bmin[2]],
             [bmin[0], bmin[1], bmax[2]], [bmax[0], bmin[1], bmax[2]], [bmax[0], bmax[1], bmax[2]], [bmin[0], bmax[1], bmax[2]]];
  const order = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];
  return new Float32Array(order.flatMap((i) => c[i]));
}
function writeBox() { if (!gl || !ready) return; gl.bindBuffer(gl.ARRAY_BUFFER, boxBuf); gl.bufferSubData(gl.ARRAY_BUFFER, 0, boxLines()); }

// ---------- the canvases: the GL view and the 2D overlay (axes, heading, colour bar) above it ----------
let pixelRatio = 1;                          // device px per CSS px of the canvases
let renderScale = 1;                         // > 1 while a PNG is drawn (Plot settings PNG size): texts and lines scale too
let printSize = null;                        // { width, height, ratio }: CSS px and device px per CSS px of a picture with a layout of its own
function resize() {
  const r = printSize || canvas.getBoundingClientRect();
  const dpr = printSize ? printSize.ratio : Math.min(Math.min(window.devicePixelRatio || 1, 2.5) * renderScale, MAX_DRAW / Math.max(r.width, r.height, 1));
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  pixelRatio = dpr;
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  if (axesCanvas.width !== w || axesCanvas.height !== h) { axesCanvas.width = w; axesCanvas.height = h; }
}
function composite(target) {
  // the GL view with its overlay (axes, heading, colour bar) on a 2D canvas: call right after draw() (the GL buffer
  // is not preserved)
  if (target.width !== canvas.width || target.height !== canvas.height) { target.width = canvas.width; target.height = canvas.height; }
  const c = target.getContext('2d'); c.drawImage(canvas, 0, 0); c.drawImage(axesCanvas, 0, 0);
  return target;
}
function project(point, view, proj) {
  // a point in length units -> [x, y] device px of the canvas (as the vertex shader places it), null behind the eye
  const f = stretch(), p = [0, 1, 2].map((c) => (point[c] - center[c]) * f[c]);
  const v = [0, 1, 2, 3].map((r) => view[r] * p[0] + view[4 + r] * p[1] + view[8 + r] * p[2] + view[12 + r]);
  const c = [0, 1, 3].map((r) => proj[r] * v[0] + proj[4 + r] * v[1] + proj[8 + r] * v[2] + proj[12 + r] * v[3]);
  if (!(c[2] > 1e-12)) return null;
  return [(c[0] / c[2] + 1) * 0.5 * canvas.width, (1 - c[1] / c[2]) * 0.5 * canvas.height];
}
// the parts drawn on the overlay canvas around the view, sized by the Plot settings; device px
const PAD = 16;                                // CSS px between the canvas edge and those parts
const TOP_SPOT = { top_left: 'left', top_center: 'center', top_right: 'right', top: 'center' };
const META_LINES = 3;                          // of the heading's second text; the last one is cut with an ellipsis
let measureContext = null;
function textWidth(font, text) {
  measureContext = measureContext || document.createElement('canvas').getContext('2d');
  measureContext.font = font;
  return measureContext.measureText(text).width;
}
function brokenLines(text, font, width, most) {
  // text in at most `most` lines of that width, broken at spaces
  const lines = [], fits = (t) => textWidth(font, t) <= width;
  let line = '';
  for (const word of text.split(/ +/)) {
    if (!line || fits(line + ' ' + word)) line = line ? line + ' ' + word : word;
    else { lines.push(line); line = word; }
  }
  lines.push(line);
  if (lines.length > most) lines.splice(most - 1, Infinity, lines.slice(most - 1).join(' '));
  return lines.map((t) => {
    if (fits(t)) return t;
    while (t.length > 1 && !fits(t + '…')) t = t.slice(0, -1);
    return t.trimEnd() + '…';
  });
}
function headingLayout() {
  // the heading as drawn: { main, meta (lines), size (of main), mainFont, metaFont, width, height }, device px. Inside
  // the canvas whatever its width: main shrinks to fit, meta goes on over META_LINES lines
  const size = fig.title_size * pixelRatio, room = Math.max(canvas.width - 2 * PAD * pixelRatio, 1);
  if (fig.title === 'off') return { main: '', meta: [], size: 0, mainFont: '', metaFont: '', width: 0, height: 0 };
  const font = (px) => '600 ' + px + 'px ' + themeColors.font, metaFont = 0.5 * size + 'px ' + themeColors.font;
  const shrunk = size * Math.max(0.5, Math.min(1, room / Math.max(textWidth(font(size), heading.main), 1)));
  const meta = brokenLines(heading.meta, metaFont, room, META_LINES), main = brokenLines(heading.main, font(shrunk), room, 1)[0];
  const width = Math.max(textWidth(font(shrunk), main), ...meta.map((line) => textWidth(metaFont, line)));
  return { main, meta, size: shrunk, mainFont: font(shrunk), metaFont, width, height: (1.85 + 0.65 * (meta.length - 1)) * size };
}
function headingHeight() { return headingLayout().height; }
const BAR_FONT_SCALE = 1.3;   // the colour bar's text over the Plot settings font size (the axis ticks')
function barMetrics() {
  // colour bar: F text px, bar thickness, tick length; height of a horizontal bar (name, bar, ticks, labels) and
  // width of an upright one (bar, ticks, labels over `labels` px, turned name)
  const F = (printSize ? 1 : BAR_FONT_SCALE) * fig.font_size * pixelRatio, thick = Math.round(0.9 * F), tick = Math.round(0.4 * F);
  const labels = 4.2 * F;
  return { F, thick, tick, labels, height: 1.4 * F + thick + tick + 1.25 * F, width: thick + tick + 0.3 * F + labels + 1.6 * F };
}
function fitBoxCorners(span = shownSpan(), middle = [0, 0, 0]) {
  // a 3D view: distance and target such that the projected box corners fill the area the heading, the colour bar,
  // the [A] button and the axis labels leave free, centred in it (refined a few times: perspective is not linear)
  const tan = Math.tan(15 * Math.PI / 180), half = span.map((v) => 0.5 * v);
  const px = pixelRatio, F = fig.font_size * px, pad = PAD * px, B = barMetrics(), W = canvas.width, H = canvas.height;
  const bar = fig.colorbar, labels = state.axes ? 4.5 * F : F;
  const top = pad + Math.max(headingHeight(), bar.startsWith('top') ? B.height : 0) + labels;
  const bottom = pad + (bar.startsWith('bottom') ? B.height : 20 * px) + labels;
  const left = pad + (bar === 'left' ? B.width : 0) + labels, right = pad + (bar === 'right' ? B.width : 0) + labels;
  const freeW = Math.max(W - left - right, 0.3 * W), freeH = Math.max(H - top - bottom, 0.3 * H);
  const fx = left + 0.5 * (W - left - right), fy = top + 0.5 * (H - top - bottom);
  for (let iter = 0; iter < 8; iter++) {
    const view = viewMatrix(), proj = projMatrix();
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (let i = 0; i < 8; i++) {
      const p = [0, 1, 2].map((c) => middle[c] + (((i >> c) & 1) ? half[c] : -half[c]));
      const v = [0, 1, 2, 3].map((r) => view[r] * p[0] + view[4 + r] * p[1] + view[8 + r] * p[2] + view[12 + r]);
      const cw = proj[3] * v[0] + proj[7] * v[1] + proj[11] * v[2] + proj[15] * v[3];
      if (!(cw > 1e-9)) return;               // a corner behind the eye: keep the plain fit
      const sx = (proj[0] * v[0] / cw + 1) * 0.5 * W, sy = (1 - proj[5] * v[1] / cw) * 0.5 * H;
      x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
    }
    const { s, u } = cameraAxes(), perPixel = 2 * cam.dist * tan / Math.max(H, 1);
    const dx = 0.5 * (x0 + x1) - fx, dy = 0.5 * (y0 + y1) - fy;
    cam.target = cam.target.map((t, i) => t + (s[i] * dx - u[i] * dy) * perPixel);
    cam.dist *= Math.max((x1 - x0) / freeW, (y1 - y0) / freeH);
  }
}

// ---------- axes: ticks and labels on the overlay canvas (true coordinates; composited into PNG and recordings) ----------
function niceTicks(lo, hi, count) {
  // 1-2-5 ticks inside [lo, hi] and the decimals their labels need
  const raw = (hi - lo) / Math.max(count, 1), p = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw * (1 - 1e-9));
  const first = Math.ceil(lo / step - 1e-9), ticks = [];
  for (let k = first; k * step <= hi + 1e-9 * step; k++) ticks.push(k === 0 ? 0 : k * step);
  return { ticks, decimals: Math.max(0, -Math.floor(Math.log10(step) + 1e-9)) };
}
function axisEdge(a, view, proj, middle) {
  // of the box edges along axis a, the one furthest out from the box centre on screen (ties: bottom for an axis
  // drawn across, left for one drawn upwards); null when every edge is behind the eye or seen end-on
  const [b, c] = [0, 1, 2].filter((k) => k !== a);
  let best = null;
  for (const vb of [bmin[b], bmax[b]]) for (const vc of [bmin[c], bmax[c]]) {
    const p0 = [0, 0, 0]; p0[a] = bmin[a]; p0[b] = vb; p0[c] = vc;
    const p1 = p0.slice(); p1[a] = bmax[a];
    const s0 = project(p0, view, proj), s1 = project(p1, view, proj);
    if (!s0 || !s1) continue;
    const dx = s1[0] - s0[0], dy = s1[1] - s0[1], len = Math.hypot(dx, dy);
    if (len < 8 * pixelRatio) continue;
    let n = [-dy / len, dx / len];
    let out = (0.5 * (s0[0] + s1[0]) - middle[0]) * n[0] + (0.5 * (s0[1] + s1[1]) - middle[1]) * n[1];
    if (out < 0) { n = [-n[0], -n[1]]; out = -out; }
    // one plane has two edges per axis: the Plot settings side decides (below / above, left / right)
    const side = Math.abs(dx) >= Math.abs(dy) ? (fig.horizontal_axis === 'top' ? -n[1] : n[1])
                                              : (fig.vertical_axis === 'right' ? n[0] : -n[0]);
    const score = PLANAR ? out + 1e6 * Math.sign(side) : out + 0.05 * len * (Math.abs(dx) >= Math.abs(dy) ? n[1] : -n[0]);
    if (!best || score > best.score) best = { score, p0, n, len, s0, s1 };
  }
  return best;
}
function drawAxes(view, proj) {
  // clears the overlay canvas first (call before its other parts)
  actx.clearRect(0, 0, axesCanvas.width, axesCanvas.height);
  if (!state.axes) return;
  const middle = project(center, view, proj);
  if (!middle) return;
  const px = pixelRatio, fontPx = fig.font_size * px, font = fontPx + 'px ' + themeColors.font;
  const tick = 5 * px, gap = 3 * px, f = stretch();
  actx.lineWidth = px; actx.strokeStyle = themeColors.axisTick; actx.fillStyle = themeColors.axisText;
  for (const a of (PLANAR ? PLANE_AXES : [0, 1, 2])) {
    if (!(SPAN[a] > 0)) continue;
    const edge = axisEdge(a, view, proj, middle);
    if (!edge) continue;
    const n = edge.n, across = Math.abs(n[1]) >= Math.abs(n[0]);   // labels below / above the edge, else beside it
    const { ticks, decimals } = niceTicks(bmin[a], bmax[a], Math.max(2, Math.min(8, Math.round(edge.len / (8 * fontPx)))));
    actx.font = font;
    actx.textAlign = across ? 'center' : (n[0] > 0 ? 'left' : 'right');
    actx.textBaseline = across ? (n[1] > 0 ? 'top' : 'bottom') : 'middle';
    let widest = 0;
    actx.beginPath();
    for (const t of ticks) {
      const p = edge.p0.slice(); p[a] = t;
      const s = project(p, view, proj);
      if (!s) continue;
      actx.moveTo(s[0], s[1]); actx.lineTo(s[0] + n[0] * tick, s[1] + n[1] * tick);
      const text = t.toFixed(decimals);
      actx.fillText(text, s[0] + n[0] * (tick + gap), s[1] + n[1] * (tick + gap));
      widest = Math.max(widest, actx.measureText(text).width);
    }
    actx.stroke();
    // axis title beyond the tick labels, turned along an axis drawn upwards; a stretched axis names its factor
    const title = AXIS_NAMES[a] + ' (' + lengthUnit + ')' + (f[a] > 1 ? '  ×' + f[a] : '');
    const reach = tick + gap + (across ? 1.3 * fontPx : widest + 0.9 * fontPx);
    const mx = 0.5 * (edge.s0[0] + edge.s1[0]) + n[0] * reach, my = 0.5 * (edge.s0[1] + edge.s1[1]) + n[1] * reach;
    actx.font = '600 ' + font;
    actx.save(); actx.translate(mx, my);
    if (across) { actx.textAlign = 'center'; actx.textBaseline = n[1] > 0 ? 'top' : 'bottom'; }
    else { actx.rotate(n[0] > 0 ? Math.PI / 2 : -Math.PI / 2); actx.textAlign = 'center'; actx.textBaseline = 'middle'; }
    actx.fillText(title, 0, 0);
    actx.restore();
  }
}

// ---------- heading and colour bar: on the overlay canvas too, so pictures hold them as shown ----------
const heading = { main: '', meta: '' };      // the page's updateReadout
function barTicks(lo, hi, logScale, factor, count) {
  // round values along the colour bar [{ t in 0..1, text }], lowest first: 1-2-5 steps, on a log scale the decades
  // (round values when fewer than two decades fit). The limits are labelled only when they are round themselves;
  // the caller drops labels that would run into another
  const l0 = Math.log10(lo), l1 = Math.log10(hi);
  const place = (v) => Math.min(1, Math.max(0, logScale ? (Math.log10(v) - l0) / (l1 - l0) : (v - lo) / (hi - lo)));
  if (logScale) {
    const decades = [];
    for (let k = Math.ceil(l0 - 1e-9); k <= l1 + 1e-9; k++)
      decades.push({ t: place(Math.pow(10, k)), text: factor === 1 && Math.abs(k) >= 3 ? '10' + superscript(k)
                                                  : Number((Math.pow(10, k) / factor).toPrecision(3)).toString() });
    if (decades.length >= 2) return decades;
  }
  let out = [];
  for (let n = count; n <= 8 * count && out.length < 2; n *= 2) {   // a narrow range: finer steps until two fit
    const { ticks, decimals } = niceTicks(lo / factor, hi / factor, n);
    out = ticks.map((v) => ({ t: place(v * factor), text: v.toFixed(decimals) }));
  }
  return out;
}
function drawHeading(c) {
  if (fig.title === 'off') return;
  const px = pixelRatio, size = fig.title_size * px, pad = PAD * px, spot = TOP_SPOT[fig.title], H = headingLayout();
  const centred = Math.max(pad + 0.5 * H.width, Math.min(overlayCentre()[0], canvas.width - pad - 0.5 * H.width));
  const x = spot === 'left' ? pad : spot === 'right' ? canvas.width - pad : centred;
  c.textAlign = spot; c.textBaseline = 'top';
  c.font = H.mainFont; c.fillStyle = themeColors.headText;
  c.fillText(H.main, x, pad - 0.1 * size + 0.5 * (size - H.size));
  c.font = H.metaFont; c.fillStyle = themeColors.axisText;
  H.meta.forEach((line, k) => c.fillText(line, x, pad + (1.2 + 0.65 * k) * size));
}
function drawColorbar(c, { lo, hi, logScale, label, unit, stops, named = false, beyond = [false, false] }) {
  // the bar of the limits [lo, hi], its name (label, unit) and colour stops; home = the Plot settings place; dragged
  // like the other MOVABLE parts (its offset is relative to that home); beyond: [values below lo (true or a colour), above hi], a pointed end
  const where = fig.colorbar;
  MOVABLE.colorbar.box = MOVABLE.colorbar.inked = null;
  if (where === 'off') return;
  const px = pixelRatio, W = canvas.width, H = canvas.height, pad = PAD * px, B = barMetrics(), F = B.F, gap = 0.6 * F;
  const decadeTicks = logScale && Math.floor(Math.log10(hi) + 1e-9) - Math.ceil(Math.log10(lo) - 1e-9) >= 1;
  const S = decadeTicks ? { factor: 1, unit: unit || '' } : barScale(lo, hi, unit);   // decades: labelled 10ⁿ
  const name = named ? label : label + (S.unit ? ' (' + S.unit + ')' : '') + (logScale ? ', log scale' : '');
  const upright = where === 'left' || where === 'right', centred = where === 'top' || where === 'bottom';
  // an upright bar starts below a heading that reaches over it
  const H0 = headingLayout(), spot = TOP_SPOT[fig.title], side = pad + B.width + gap;
  const clear = { left: where === 'left', right: where === 'right', center: 2 * (0.5 * W - side) < H0.width }[spot];
  const top = upright && H0.height && (clear || H0.width > W - pad - side) ? pad + H0.height + gap : pad;
  const length = Math.min(fig.colorbar_length !== null ? fig.colorbar_length * (upright ? H : W)
    : (upright ? 0.7 * H : centred ? 0.5 * W : Math.min(18 * F, 0.45 * W)), upright ? H - pad - top : W - 2 * pad);
  const ticks = barTicks(lo, hi, logScale, S.factor, Math.max(2, Math.min(8, Math.round(length / (5 * F)))));
  const [cx, cy] = overlayCentre(), taken = [];
  const point = (x, y, dx, dy, colour) => { const w = 0.5 * B.thick;       // the pointed end at the middle (x, y) of a side
    c.beginPath(); c.moveTo(x + w * dy, y + w * dx); c.lineTo(x + 2 * w * dx, y + 2 * w * dy); c.lineTo(x - w * dy, y - w * dx); c.closePath(); c.fillStyle = colour; c.fill(); c.stroke(); };
  const free = (a, b, margin) => !taken.some(([p, q]) => a < q + margin && b > p - margin);
  c.font = F + 'px ' + themeColors.font; c.lineWidth = px; c.strokeStyle = themeColors.axisTick;
  if (!upright) {
    // name, bar, ticks and labels from the top down
    const headH = headingHeight();
    const homeX = where.endsWith('left') ? pad : where.endsWith('right') ? W - pad - length
      : Math.max(pad, Math.min(cx - 0.5 * length, W - pad - length));
    const homeY = where.startsWith('bottom') ? H - pad - B.height
      : pad + (headH && TOP_SPOT[fig.title] === TOP_SPOT[where] ? headH + gap : 0);
    const [x0, y0] = placePart(MOVABLE.colorbar, homeX, homeY, Math.max(length, c.measureText(name).width), B.height);
    const barY = y0 + 1.4 * F, labelY = barY + B.thick + B.tick + 0.2 * F;
    const gradient = c.createLinearGradient(x0, 0, x0 + length, 0);
    stops.forEach((s, i) => gradient.addColorStop(i / (stops.length - 1), s));
    c.fillStyle = gradient; c.fillRect(x0, barY, length, B.thick); c.strokeRect(x0, barY, length, B.thick);
    if (beyond[0]) point(x0, barY + 0.5 * B.thick, -1, 0, beyond[0] === true ? stops[0] : beyond[0]);
    if (beyond[1]) point(x0 + length, barY + 0.5 * B.thick, 1, 0, stops[stops.length - 1]);
    c.fillStyle = themeColors.axisText; c.textAlign = 'left'; c.textBaseline = 'top';
    c.fillText(name, x0, y0);
    c.beginPath();
    for (const T of ticks) {
      const x = x0 + T.t * length, w = c.measureText(T.text).width;
      const a = x - 0.5 * w;
      if (!free(a, a + w, 0.5 * F)) continue;
      taken.push([a, a + w]);
      c.moveTo(x, barY + B.thick); c.lineTo(x, barY + B.thick + B.tick);
      c.fillText(T.text, a, labelY);
    }
    c.stroke();
    return;
  }
  // upright: from the canvas edge inwards the turned name, the labels, the ticks, the bar (lowest value at the bottom)
  const right = where === 'right', dir = right ? 1 : -1;
  const homeY = Math.max(top, Math.min(cy - 0.5 * length, H - pad - length));
  const homeLeft = right ? W - pad - B.width : pad;   // the block: bar, ticks, labels and turned name, B.width wide
  const [left, y0] = placePart(MOVABLE.colorbar, homeLeft, homeY, B.width, length), y1 = y0 + length;
  const barX = right ? left : left + B.width - B.thick, tickX = right ? barX + B.thick : barX;
  const gradient = c.createLinearGradient(0, y1, 0, y0);
  stops.forEach((s, i) => gradient.addColorStop(i / (stops.length - 1), s));
  c.fillStyle = gradient; c.fillRect(barX, y0, B.thick, length); c.strokeRect(barX, y0, B.thick, length);
  if (beyond[0]) point(barX + 0.5 * B.thick, y1, 0, 1, beyond[0] === true ? stops[0] : beyond[0]);
  if (beyond[1]) point(barX + 0.5 * B.thick, y0, 0, -1, stops[stops.length - 1]);
  c.fillStyle = themeColors.axisText; c.textAlign = right ? 'left' : 'right'; c.textBaseline = 'top';
  let widest = 0;
  c.beginPath();
  for (const T of ticks) {
    const y = y1 - T.t * length;
    const a = y - 0.5 * F;
    if (!free(a, a + F, 0.25 * F)) continue;
    taken.push([a, a + F]);
    c.moveTo(tickX, y); c.lineTo(tickX + dir * B.tick, y);
    c.fillText(T.text, tickX + dir * (B.tick + 0.3 * F), a);
    widest = Math.max(widest, c.measureText(T.text).width);
  }
  c.stroke();
  const used = B.thick + B.tick + widest + 2 * F;                              // width with words on it, of the box' own
  MOVABLE.colorbar.inked = right ? [left, y0, left + used, y1] : [left + B.width - used, y0, left + B.width, y1];
  c.save();
  c.translate(tickX + dir * (B.tick + 0.3 * F + widest + 0.9 * F), 0.5 * (y0 + y1));   // right after the widest label
  c.rotate(-Math.PI / 2); c.textAlign = 'center'; c.textBaseline = 'middle';
  c.fillText(name, 0, 0);
  c.restore();
}
// overlay parts moved by dragging them (the page's pointer handlers; double-click puts one back), the page's MOVABLE:
// the colour bar, the field page's material legend and scale bar. offset = CSS px from the part's home place, remembered
// per file like the limits; box = where it was last drawn (device px), null while it is not shown
function movablePart(name) {
  const storeKey = name + ':' + pagePath(), v = storedJson(storeKey);
  return { storeKey, box: null,
    offset: Array.isArray(v) && v.length === 2 && v.every((n) => typeof n === 'number' && isFinite(n)) ? v : [0, 0] };
}
function placePart(part, homeLeft, homeTop, width, height) {
  // top left (device px) of a movable part of that size: home plus its offset, kept inside the canvas; the offset
  // follows, so a drag past an edge turns back at once
  const px = pixelRatio;
  const left = Math.max(0, Math.min(homeLeft + part.offset[0] * px, canvas.width - width));
  const top = Math.max(0, Math.min(homeTop + part.offset[1] * px, canvas.height - height));
  if (part.offset[0] !== 0 || part.offset[1] !== 0) part.offset = [(left - homeLeft) / px, (top - homeTop) / px];
  part.box = [left, top, left + width, top + height];
  return [left, top];
}
function homePart(part) { part.offset = [0, 0]; store(part.storeKey, JSON.stringify(part.offset)); }
let partDrag = null;                         // { part, id, x, y (last client px) } while a movable overlay part is dragged
function partUnder(e) {
  // the movable overlay part (MOVABLE) under the pointer, or null: the overlay canvas takes no pointer input itself
  const r = canvas.getBoundingClientRect(), reach = 4 * pixelRatio;
  const x = (e.clientX - r.left) * canvas.width / Math.max(r.width, 1), y = (e.clientY - r.top) * canvas.height / Math.max(r.height, 1);
  return Object.values(MOVABLE).find((P) => P.box && x >= P.box[0] - reach && x <= P.box[2] + reach
                                                  && y >= P.box[1] - reach && y <= P.box[3] + reach) || null;
}
function startPartDrag(e) {
  // true when the pointer went down on a movable part: it is dragged instead of the view
  const part = e.button === 0 && !partDrag ? partUnder(e) : null;
  if (part) partDrag = { part, id: e.pointerId, x: e.clientX, y: e.clientY };
  return !!part;
}
function movePartDrag(e) {
  if (!partDrag || partDrag.id !== e.pointerId) return false;
  const P = partDrag.part;
  P.offset = [P.offset[0] + e.clientX - partDrag.x, P.offset[1] + e.clientY - partDrag.y];
  partDrag.x = e.clientX; partDrag.y = e.clientY;
  return true;
}
function endPartDrag(e) {
  if (!partDrag || partDrag.id !== e.pointerId) return;
  store(partDrag.part.storeKey, JSON.stringify(partDrag.part.offset)); partDrag = null;
}

// ---------- video: H.264 MP4 written by the page (WebCodecs encoder, hand-written muxer) ----------
// Frames are rendered one by one on a fixed clock (VIDEO_FPS), so a slow view still records smoothly, and written as a
// plain MP4 (one H.264 track, constant frame rate, index in front) that PowerPoint takes by drag and drop. A browser
// without WebCodecs H.264 records in real time with MediaRecorder instead (Firefox then gives WebM).
const VIDEO_FPS = 30, VIDEO_BITRATE = 16e6, VIDEO_KEY_SECONDS = 2;
const VIDEO_MAX_PIXELS = 3840 * 2160, VIDEO_MAX_SIDE = 4096;   // 4K: what PowerPoint's decoder (Media Foundation) plays
// level_idc, largest frame and rate in 16 x 16 macroblocks (H.264 table A-1)
const AVC_LEVELS = [[0x1f, 3600, 108000], [0x20, 5120, 216000], [0x28, 8192, 245760], [0x2a, 8704, 522240],
                    [0x32, 22080, 589824], [0x33, 36864, 983040], [0x34, 36864, 2073600]];
let video = null;   // the MP4 recording in progress ({ stop }): it steps and draws the view, the page loop waits
function videoSize(w, h) {
  // the encoded size of a w x h canvas: at most 4K, even sides (4:2:0 chroma)
  const s = Math.min(1, Math.sqrt(VIDEO_MAX_PIXELS / (w * h)), VIDEO_MAX_SIDE / Math.max(w, h));
  return [2 * Math.max(1, Math.floor(0.5 * w * s)), 2 * Math.max(1, Math.floor(0.5 * h * s))];
}
async function videoConfig(w, h) {
  // the first H.264 profile this browser encodes at w x h (High, Main, Constrained Baseline, Baseline), else null
  if (!window.VideoEncoder || !window.VideoFrame) return null;
  const mbw = Math.ceil(w / 16), mbh = Math.ceil(h / 16), mbs = mbw * mbh;
  const level = AVC_LEVELS.find(([, fs, rate]) => mbs <= fs && mbs * VIDEO_FPS <= rate && Math.max(mbw, mbh) <= Math.sqrt(8 * fs));
  if (!level) throw new Error('no H.264 level holds ' + w + ' x ' + h + ' at ' + VIDEO_FPS + ' fps');
  const hex = level[0].toString(16).padStart(2, '0');
  for (const profile of ['6400', '4d00', '42e0', '4200']) {
    const config = { codec: 'avc1.' + profile + hex, width: w, height: h, bitrate: VIDEO_BITRATE, framerate: VIDEO_FPS,
                     avc: { format: 'avc' } };   // 'avc': length-prefixed NAL units and an avcC record, as MP4 stores them
    let support = null;
    try { support = await VideoEncoder.isConfigSupported(config); } catch (err) { support = null; }   // unknown codec string
    if (support && support.supported) return config;
  }
  return null;
}
async function recordVideo(config, seconds, step, grab, button) {
  // round(seconds * VIDEO_FPS) frames spanning exactly `seconds` (a whole number of periods loops without a seam):
  // step(dt) advances the view by dt seconds and draws it, grab() returns the canvas holding that picture right after.
  // step may return a Promise (awaited before the grab: the web GUI canvas draws a frame once its image request
  // lands); the field viewer / mode player steps are synchronous (awaiting a plain value only yields a microtask).
  // Stops early on video.stop (what was encoded is kept); returns the MP4 Blob, or null when no frame was encoded
  const n = Math.max(1, Math.round(seconds * VIDEO_FPS)), dt = seconds / n, us = 1e6 / VIDEO_FPS;
  const staging = document.createElement('canvas'); staging.width = config.width; staging.height = config.height;
  const sc = staging.getContext('2d', { alpha: false });
  const samples = []; let description = null, failure = null, sent = 0;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      const d = meta && meta.decoderConfig && meta.decoderConfig.description;
      if (d && !description) description = ArrayBuffer.isView(d) ? new Uint8Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength))
                                                                  : new Uint8Array(d.slice(0));
      const data = new Uint8Array(chunk.byteLength); chunk.copyTo(data);
      samples.push({ data, key: chunk.type === 'key', t: chunk.timestamp });
    },
    error: (err) => { failure = failure || err; },
  });
  encoder.configure(config);
  for (let i = 0; i < n && !video.stop && !failure; i++) {
    await step(i ? dt : 0);
    sc.drawImage(grab(), 0, 0, config.width, config.height);
    const frame = new VideoFrame(staging, { timestamp: Math.round(i * us), duration: Math.round(us) });
    try { encoder.encode(frame, { keyFrame: i % (VIDEO_KEY_SECONDS * VIDEO_FPS) === 0 }); sent++; } finally { frame.close(); }
    button.textContent = 'Stop ' + Math.round(100 * (i + 1) / n) + ' %';
    do await new Promise((r) => setTimeout(r, 0)); while (encoder.encodeQueueSize > 2 && !failure);   // repaint, let the encoder keep up
  }
  if (!failure) await encoder.flush().catch((err) => { failure = failure || err; });
  if (encoder.state !== 'closed') encoder.close();
  if (failure) throw failure;
  if (!samples.length) return null;
  if (!samples[0].key) throw new Error('the H.264 encoder did not start on a key frame');
  // presentation index of each sample = rank of its timestamp (encoders with B frames emit decode order; Firefox's
  // Media Foundation encoder returns the times shifted by a frame, so their values are not trusted): every frame once
  if (samples.length !== sent) throw new Error('the H.264 encoder returned ' + samples.length + ' of ' + sent + ' frames');
  const order = samples.map((s, k) => k).sort((a, b) => samples[a].t - samples[b].t);
  order.forEach((k, p) => {
    if (p && samples[k].t === samples[order[p - 1]].t) throw new Error('the H.264 encoder returned two frames at ' + samples[k].t + ' us');
    samples[k].p = p;
  });
  return mp4Blob(samples, avcNormalized(description, samples), config.width, config.height);
}
function nalUnits(data, prefix) {
  // the NAL units of an H.264 buffer: `prefix`-byte length-prefixed when that walks the buffer exactly, else Annex B
  // start codes (00 00 01 / 00 00 00 01; a length-prefixed reading of those stops at the first unit)
  const units = []; let o = 0;
  while (o + prefix <= data.length) {
    let len = 0; for (let i = 0; i < prefix; i++) len = len * 256 + data[o + i];
    if (!len || o + prefix + len > data.length) break;
    units.push(data.subarray(o + prefix, o + prefix + len)); o += prefix + len;
  }
  if (o === data.length && units.length) return units;
  units.length = 0;
  let start = -1;
  const end = (i) => { let e = i; while (e > start && data[e - 1] === 0) e--; return e; };   // trailing zero bytes
  for (let i = 0; i + 2 < data.length; i++)
    if (data[i] === 0 && data[i + 1] === 0 && data[i + 2] === 1) {
      if (start >= 0) units.push(data.subarray(start, end(i)));
      start = i + 3; i += 2;
    }
  if (start < 0) throw new Error('an H.264 buffer holds neither length-prefixed nor start-code NAL units');
  units.push(data.subarray(start, end(data.length)));
  return units.filter((u) => u.length);
}
function avcNormalized(description, samples) {
  // MP4 (and Media Foundation: PowerPoint, Windows players, which set the decoder up from avcC alone) wants an avcC
  // record holding the parameter sets and 4-byte length-prefixed NAL units. Firefox's Windows encoder gives an avcC
  // whose parameter sets do not parse (ffmpeg: 'too many reference frames 21'; Firefox and ffmpeg play the file from
  // the valid in-band copies, Windows refuses it), and encoders may give Annex B start codes. Rewrites every sample in
  // place (access unit delimiters dropped, SPS / PPS moved out) and returns an avcC built from the stream's own
  // parameter sets, the description's only when the stream carries none (Chrome)
  const sps = [], pps = [], dsps = [], dpps = [];
  const same = (a, b) => a.length === b.length && a.every((x, i) => x === b[i]);
  const keep = (list, u) => { if (!list.some((x) => same(x, u))) list.push(u.slice()); };
  const sorter = (S, P) => (u) => { const type = u[0] & 31; if (type === 7) keep(S, u); else if (type === 8) keep(P, u); return type; };
  const sort = sorter(sps, pps);
  let prefix = 4;
  if (description && description.length > 6 && description[0] === 1) {   // an avcC record
    const d = description; prefix = (d[4] & 3) + 1;
    let o = 6;
    const take = (list) => { const len = d[o] << 8 | d[o + 1]; if (o + 2 + len > d.length) throw new Error('the encoder\'s avcC record is truncated');
      keep(list, d.subarray(o + 2, o + 2 + len)); o += 2 + len; };
    for (let k = 0, m = d[5] & 31; k < m; k++) take(dsps);
    for (let k = 0, m = d[o++]; k < m; k++) take(dpps);
  } else if (description && description.length) nalUnits(description, 4).forEach(sorter(dsps, dpps));
  for (const s of samples) {
    const units = nalUnits(s.data, prefix).filter((u) => { const type = sort(u); return type !== 7 && type !== 8 && type !== 9; });
    if (!units.length) throw new Error('an H.264 sample holds no picture data');
    const data = new Uint8Array(units.reduce((n, u) => n + 4 + u.length, 0)), v = new DataView(data.buffer);
    let o = 0; for (const u of units) { v.setUint32(o, u.length); data.set(u, o + 4); o += 4 + u.length; }
    s.data = data;
  }
  if (!sps.length || !pps.length) {   // no in-band parameter sets: the description's
    if (sps.length || pps.length) throw new Error('the H.264 stream carries ' + (sps.length ? 'an SPS but no PPS' : 'a PPS but no SPS'));
    sps.push(...dsps); pps.push(...dpps);
  }
  if (!sps.length || !pps.length) throw new Error('the H.264 encoder gave no SPS / PPS parameter sets');
  if (sps.length > 31) throw new Error('the H.264 stream changes its SPS ' + sps.length + ' times');
  const out = [1, sps[0][1], sps[0][2], sps[0][3], 0xff, 0xe0 | sps.length];   // profile, compatibility, level; 4-byte lengths
  const put = (u) => { out.push(u.length >> 8, u.length & 255); for (const x of u) out.push(x); };
  sps.forEach(put); out.push(pps.length); pps.forEach(put);
  if ([100, 110, 122, 144].includes(sps[0][1])) out.push(0xfd, 0xf8, 0xf8, 0);   // High profiles: 4:2:0, 8 bit, no SPS ext
  return new Uint8Array(out);
}
function mp4Blob(samples, avcC, w, h) {
  // ftyp, moov (one video track: every sample in one chunk, constant duration), mdat; moov first, so players and
  // PowerPoint read the index before the data ("fast start"). samples in decode order, p = presentation index: with
  // B frames ctts holds the non-negative display offsets (p - k + shift frames) and an edit list starts the movie
  // `shift` frames into the media, as ffmpeg writes it; without reordering neither box is written
  const T = 90000, delta = T / VIDEO_FPS, n = samples.length, duration = n * delta;
  if (!Number.isInteger(delta)) throw new Error('VIDEO_FPS must divide the MP4 timescale ' + T);
  const u32 = (a) => { const b = new Uint8Array(4 * a.length), v = new DataView(b.buffer); a.forEach((x, i) => v.setUint32(4 * i, x)); return b; };
  const u16 = (a) => { const b = new Uint8Array(2 * a.length), v = new DataView(b.buffer); a.forEach((x, i) => v.setUint16(2 * i, x)); return b; };
  const str = (s) => Uint8Array.from(s, (c) => c.charCodeAt(0));
  const box = (type, ...parts) => {
    const size = 8 + parts.reduce((s, p) => s + p.length, 0), out = new Uint8Array(size);
    new DataView(out.buffer).setUint32(0, size); out.set(str(type), 4);
    let o = 8; for (const p of parts) { out.set(p, o); o += p.length; }
    return out;
  };
  const full = (type, flags, ...parts) => box(type, u32([flags]), ...parts);   // version 0
  const matrix = u32([0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000]);
  const keys = []; samples.forEach((s, i) => { if (s.key) keys.push(i + 1); });
  const shift = samples.reduce((m, s, k) => Math.max(m, k - s.p), 0);   // frames the decode clock runs ahead
  const reordered = samples.some((s, k) => s.p !== k), ctts = [];        // run-length (count, offset) pairs
  if (reordered) for (const [k, s] of samples.entries()) {
    const off = (s.p - k + shift) * delta;
    if (k && ctts[ctts.length - 1] === off) ctts[ctts.length - 2]++; else ctts.push(1, off);
  }
  const optional = (on, make) => (on ? make() : new Uint8Array(0));
  const bytes = samples.reduce((s, x) => s + x.data.length, 0);
  if (8 + bytes > 0xffffffff) throw new Error('the recording is over 4 GB: shorten it');
  const ftyp = box('ftyp', str('isom'), u32([0x200]), str('isomiso2avc1mp41'));
  const moov = (offset) => box('moov',
    full('mvhd', 0, u32([0, 0, T, duration, 0x10000]), u16([0x100, 0]), u32([0, 0]), matrix, u32([0, 0, 0, 0, 0, 0, 2])),
    box('trak',
      full('tkhd', 3, u32([0, 0, 1, 0, duration, 0, 0]), u16([0, 0, 0, 0]), matrix, u32([w * 0x10000, h * 0x10000])),
      optional(reordered, () => box('edts', full('elst', 0, u32([1, duration, shift * delta, 0x10000])))),
      box('mdia',
        full('mdhd', 0, u32([0, 0, T, duration]), u16([0x55c4, 0])),   // language 'und'
        full('hdlr', 0, u32([0]), str('vide'), u32([0, 0, 0]), str('VideoHandler\0')),
        box('minf',
          full('vmhd', 1, u16([0, 0, 0, 0])),
          box('dinf', full('dref', 0, u32([1]), full('url ', 1))),
          box('stbl',
            full('stsd', 0, u32([1]), box('avc1', new Uint8Array(6), u16([1, 0, 0]), u32([0, 0, 0]), u16([w, h]),
              u32([0x480000, 0x480000, 0]), u16([1]), new Uint8Array(32), u16([0x18, 0xffff]), box('avcC', avcC))),
            full('stts', 0, u32([1, n, delta])),
            optional(reordered, () => full('ctts', 0, u32([ctts.length / 2].concat(ctts)))),
            full('stss', 0, u32([keys.length].concat(keys))),
            full('stsc', 0, u32([1, 1, n, 1])),
            full('stsz', 0, u32([0, n].concat(samples.map((s) => s.data.length)))),
            full('stco', 0, u32([1, offset])))))));
  const head = ftyp.length + moov(0).length + 8;   // the samples start after ftyp, moov and the mdat header
  return new Blob([ftyp, moov(head), u32([8 + bytes]), str('mdat')].concat(samples.map((s) => s.data)), { type: 'video/mp4' });
}
