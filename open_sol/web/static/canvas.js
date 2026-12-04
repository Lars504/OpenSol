/* Model canvas panel: the geometry view of gui.canvas.ModelCanvas (top view; 3D models at one layer slab) drawn on a
   2D canvas from GET /api/scene (server: open_sol/web/scene_api.py). Equal aspect, pan (drag) / zoom (wheel), double
   click fits; click selects the object's node (or toggles the entity in the current node's selection, Ctrl+click:
   'all' / the object), Shift+click adds / removes objects like the Qt geometry group. Not ported yet: field image,
   sweep sliders, mesh view, draw tools / ROIs, side views, interface bands, hover highlight from panels. */
(function () {
  'use strict';

  const MARGIN = { left: 62, right: 14, top: 10, bottom: 40 };   // CSS px around the plot area
  const MIN_DRAG_PX = 3;            // shorter drags are clicks (canvas_interaction._MIN_DRAG_PX)
  const FIT_PAD = 0.04;             // fitted view: this fraction of the scene's size around it
  const TICK_PX = 90;               // about one tick label per this many px
  const DTYPES = { float64: Float64Array, float32: Float32Array, int32: Int32Array, uint8: Uint8Array,
                   uint16: Uint16Array, int16: Int16Array };
  const DASHES = { solid: [], dash: [7, 4], dashdot: [9, 3, 2, 3] };
  const ABSORBING_FILL = 'rgba(110,110,110,0.22)';
  const MASK_ALPHA = 80;            // highlight fill (gui.canvas._show_highlight_mask)

  let el = null, wrap = null, canvas = null, ctx = null, info = null, hint = null, readout = null, layerSelect = null;
  let scene = null;                 // decoded /api/scene payload
  let selection = null;             // /api/scene/selection payload
  let materialImage = null, maskImage = null;
  let view = null;                  // {cx, cy [m] at the plot centre, s: CSS px per metre}
  let shownVersion = null, shownSelection = null, layerZ = null, sceneToken = 0, selectionToken = 0;
  let size = { w: 0, h: 0 };
  let pointer = null;               // drag state
  let hover = null;                 // [x, y] [m] under the cursor

  // ---------------------------------------------------------------- data
  async function fetchArray(ref) {
    // bytes at /array/<id> (little-endian C order); an evicted id 404s: the caller refetches the scene
    const response = await fetch('/array/' + encodeURIComponent(ref.$array));
    if (!response.ok) throw new Error(`array ${ref.$array}: HTTP ${response.status}`);
    const Type = DTYPES[ref.dtype];
    if (!Type) throw new Error(`unsupported array dtype ${ref.dtype}`);
    return new Type(await response.arrayBuffer());
  }

  function zQuery(prefix) { return layerZ == null ? '' : `${prefix}z=${encodeURIComponent(layerZ)}`; }

  async function loadScene() {
    const token = ++sceneToken;
    try {
      const data = await OS.api('/api/scene' + zQuery('?'));
      if (data.valid) {
        data.points = await fetchArray(data.lines.points);
        data.starts = await fetchArray(data.lines.starts);
        materialImage = data.preview ? indexImage(await fetchArray(data.preview.index), data.preview) : null;
      } else {
        materialImage = null;
      }
      if (token !== sceneToken) return;
      const refit = !scene || !view || !sameExtent(scene, data);
      scene = data;
      if (refit) fitView();
      syncLayerSelect();
      updateInfo();
      await loadSelection();
    } catch (error) {
      if (token === sceneToken) OS.showError(`Model view: ${error.message || error}`);
    }
  }

  async function loadSelection() {
    const token = ++selectionToken;
    try {
      const data = await OS.api('/api/scene/selection' + zQuery('?'));
      const mask = data.mask ? await fetchArray(data.mask) : null;
      if (token !== selectionToken) return;
      selection = data;
      maskImage = mask ? maskCanvas(mask, data.mask.shape, cssColor('highlight')) : null;
      draw();
    } catch (error) {
      if (token === selectionToken) OS.showError(`Model view selection: ${error.message || error}`);
    }
  }

  function sameExtent(a, b) {
    if (!a.valid || !b.valid) return a.valid === b.valid;
    return JSON.stringify(sceneBox(a)) === JSON.stringify(sceneBox(b));
  }

  function sceneBox(data) {
    // [u0, u1, v0, v1] [m]: the plane extent and the absorbing ring
    const box = data.extent.slice();
    if (data.absorbing) {
      const outer = data.absorbing.outer;
      box[0] = Math.min(box[0], outer[0]); box[1] = Math.max(box[1], outer[1]);
      box[2] = Math.min(box[2], outer[2]); box[3] = Math.max(box[3], outer[3]);
    }
    return box;
  }

  function rgb(hex) {
    const value = parseInt(hex.slice(1), 16);
    return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
  }

  function indexImage(index, preview) {
    // (mx, my) C-order index image ([i, j], i along x; 0 = no material) -> an offscreen canvas, row 0 = top
    const [mx, my] = [preview.extent && index.length ? index.length / (index.length / 1) : 0, 0];
    void mx; void my;
    return imageCanvas(index, scene_shape(preview), (value) => value === 0 ? null : rgb(preview.colors[value - 1]),
                       255);
  }

  function scene_shape(preview) { return preview.shape || previewShape(preview); }

  function previewShape(preview) { return preview.index.shape; }

  function maskCanvas(mask, shape, color) {
    const colour = rgb(color);
    return imageCanvas(mask, shape, (value) => value ? colour : null, MASK_ALPHA);
  }

  function imageCanvas(values, shape, colorOf, alpha) {
    const [nx, ny] = shape;
    const image = document.createElement('canvas');
    image.width = nx; image.height = ny;
    const imageCtx = image.getContext('2d');
    const data = imageCtx.createImageData(nx, ny);
    const cache = new Map();
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const value = values[i * ny + j];
        let color = cache.get(value);
        if (color === undefined) { color = colorOf(value); cache.set(value, color); }
        if (!color) continue;
        const k = 4 * ((ny - 1 - j) * nx + i);
        data.data[k] = color[0]; data.data[k + 1] = color[1]; data.data[k + 2] = color[2]; data.data[k + 3] = alpha;
      }
    }
    imageCtx.putImageData(data, 0, 0);
    return image;
  }

  // ---------------------------------------------------------------- view transform
  function plotRect() {
    return { x: MARGIN.left, y: MARGIN.top, w: Math.max(size.w - MARGIN.left - MARGIN.right, 10),
             h: Math.max(size.h - MARGIN.top - MARGIN.bottom, 10) };
  }

  function fitView() {
    if (!scene || !scene.valid) { view = null; return; }
    const [u0, u1, v0, v1] = sceneBox(scene);
    const rect = plotRect();
    const width = Math.max(u1 - u0, 1e-30), height = Math.max(v1 - v0, 1e-30);
    // 1D models: a line of zero height still gets a visible band
    const s = Math.min(rect.w / (width * (1 + 2 * FIT_PAD)),
                       height > 1e-9 * width ? rect.h / (height * (1 + 2 * FIT_PAD)) : Infinity);
    view = { cx: 0.5 * (u0 + u1), cy: 0.5 * (v0 + v1), s };
  }

  function toScreen(x, y) {
    const rect = plotRect();
    return [rect.x + 0.5 * rect.w + (x - view.cx) * view.s, rect.y + 0.5 * rect.h - (y - view.cy) * view.s];
  }

  function toWorld(px, py) {
    const rect = plotRect();
    return [view.cx + (px - rect.x - 0.5 * rect.w) / view.s, view.cy - (py - rect.y - 0.5 * rect.h) / view.s];
  }

  // ---------------------------------------------------------------- colours
  function cssVar(name, fallback) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
  }

  function cssColor(kind) {
    if (kind === 'highlight') return (scene && scene.highlight_color) || '#ffa000';
    return kind;
  }

  function isDark() {
    const bg = cssVar('--panel', '#ffffff');
    const [r, g, b] = bg.startsWith('#') && bg.length === 7 ? rgb(bg) : [255, 255, 255];
    return 0.299 * r + 0.587 * g + 0.114 * b < 128;
  }

  // ---------------------------------------------------------------- drawing
  function tracePolylines(run, close) {
    const [first, count] = run;
    for (let p = first; p < first + count; p++) {
      const start = scene.starts[p], stop = scene.starts[p + 1];
      if (stop - start < 2) continue;
      for (let k = start; k < stop; k++) {
        const [sx, sy] = toScreen(scene.points[2 * k], scene.points[2 * k + 1]);
        if (k === start) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
      }
      if (close) ctx.closePath();
    }
  }

  function markersOf(run) {
    // single-vertex polylines (points, crossings) -> [[x, y]]
    const [first, count] = run;
    const result = [];
    for (let p = first; p < first + count; p++) {
      const start = scene.starts[p];
      if (scene.starts[p + 1] - start === 1) result.push([scene.points[2 * start], scene.points[2 * start + 1]]);
    }
    return result;
  }

  function strokeRun(run, color, width, dash) {
    ctx.beginPath();
    tracePolylines(run, false);
    ctx.setLineDash(dash || []);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawSymbol(x, y, symbol, radius, fill, stroke, width) {
    const [sx, sy] = toScreen(x, y);
    ctx.beginPath();
    if (symbol === 'circle') {
      ctx.arc(sx, sy, radius, 0, 2 * Math.PI);
    } else if (symbol === 'star') {
      for (let k = 0; k < 10; k++) {
        const r = k % 2 ? 0.45 * radius : radius, a = -Math.PI / 2 + k * Math.PI / 5;
        if (k === 0) ctx.moveTo(sx + r * Math.cos(a), sy + r * Math.sin(a));
        else ctx.lineTo(sx + r * Math.cos(a), sy + r * Math.sin(a));
      }
      ctx.closePath();
    } else if (symbol === 'plus') {
      ctx.moveTo(sx - radius, sy); ctx.lineTo(sx + radius, sy); ctx.moveTo(sx, sy - radius); ctx.lineTo(sx, sy + radius);
    } else {   // diamond
      ctx.moveTo(sx, sy - radius); ctx.lineTo(sx + radius, sy); ctx.lineTo(sx, sy + radius); ctx.lineTo(sx - radius, sy);
      ctx.closePath();
    }
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
  }

  function drawText(text, x, y, color, align, baseline, angle) {
    const [sx, sy] = toScreen(x, y);
    ctx.save();
    ctx.translate(sx, sy);
    if (angle) ctx.rotate(angle);
    ctx.fillStyle = color;
    ctx.textAlign = align;
    ctx.textBaseline = baseline;
    ctx.fillText(text, 0, 0);
    ctx.restore();
  }

  function drawImageAt(image, extent) {
    const [x0, y1] = toScreen(extent[0], extent[3]);
    const [x1, y0] = toScreen(extent[1], extent[2]);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(image, x0, y1, x1 - x0, y0 - y1);
  }

  function draw() {
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    const ink = cssVar('--ink', '#16181d'), ink2 = cssVar('--ink-2', '#4a5160'), rule = cssVar('--rule', '#e2e5eb');
    const dark = isDark();
    const rect = plotRect();
    ctx.fillStyle = dark ? cssVar('--view-top', '#1b1f29') : '#ffffff';
    ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    if (!scene || !scene.valid || !view) {
      ctx.strokeStyle = rule; ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);
      return;
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(rect.x, rect.y, rect.w, rect.h); ctx.clip();
    ctx.font = '12px system-ui, sans-serif';
    if (materialImage) drawImageAt(materialImage, scene.preview.extent);
    drawAbsorbing();
    strokeRun(scene.domain, ink, 1.5);
    drawObjects(dark ? 'rgba(255,255,255,0.82)' : 'rgba(40,40,40,0.86)', ink2);
    drawFeatures();
    drawFaces(dark ? cssVar('--accent', '#6ea0ff') : (scene.face_label_color || '#204a87'));
    drawSelection();
    ctx.restore();
    ctx.strokeStyle = rule; ctx.lineWidth = 1; ctx.strokeRect(rect.x + 0.5, rect.y + 0.5, rect.w - 1, rect.h - 1);
    drawAxes(ink, ink2, rule);
  }

  function drawAbsorbing() {
    const ring = scene.absorbing;
    if (!ring) return;
    const [i0, i1, j0, j1] = ring.inner, [o0, o1, p0, p1] = ring.outer;
    ctx.fillStyle = ABSORBING_FILL;
    const strips = [[o0, i0, p0, p1, o0 < i0], [i1, o1, p0, p1, o1 > i1], [i0, i1, p0, j0, p0 < j0],
                    [i0, i1, j1, p1, p1 > j1]];
    for (const [u0, u1, v0, v1, present] of strips) {
      if (!present) continue;
      const [a, b] = toScreen(u0, v1), [c, d] = toScreen(u1, v0);
      ctx.fillRect(a, b, c - a, d - b);
    }
  }

  function drawObjects(color, labelColor) {
    for (const object of scene.objects) {
      if (object.hidden) continue;
      strokeRun(object.lines, object.consumed ? withAlpha(color, 0.5) : color, object.consumed ? 1 : 1.5,
                object.consumed ? DASHES.dash : null);
      for (const [x, y] of markersOf(object.lines)) drawSymbol(x, y, 'plus', 5.5, null, color, 1.5);
      if (object.composite && object.box) {
        const [x0, y0, x1, y1] = object.box;
        drawText(object.name, 0.5 * (x0 + x1), 0.5 * (y0 + y1), labelColor, 'center', 'middle');
      }
    }
  }

  function withAlpha(color, alpha) {
    const match = /rgba?\((\d+),\s*(\d+),\s*(\d+)/.exec(color);
    return match ? `rgba(${match[1]},${match[2]},${match[3]},${alpha})` : color;
  }

  function drawFeatures() {
    for (const feature of scene.features) {
      for (const glyph of feature.glyphs) {
        strokeRun(glyph.lines, feature.color, glyph.line_width || 2, DASHES[glyph.style]);
        for (const [x, y] of glyph.points) drawSymbol(x, y, glyph.symbol, 7, feature.color, '#ffffff', 1);
        drawText(feature.name, glyph.anchor[0], glyph.anchor[1], feature.color, 'left', 'bottom');
      }
    }
  }

  function drawFaces(color) {
    // side 0..3 = lo x, hi x, lo y, hi y: text just inside the face (x faces rotated); mapped domains: centred
    const placements = [['center', 'top', -Math.PI / 2], ['center', 'bottom', -Math.PI / 2], ['center', 'bottom', 0],
                        ['center', 'top', 0]];
    for (const face of scene.faces) {
      if (!face.texts.length) continue;
      const [align, baseline, angle] = face.side == null ? ['center', 'middle', 0] : placements[face.side];
      drawText(face.texts.join(' | '), face.anchor[0], face.anchor[1], color, align, baseline, angle);
    }
  }

  function drawSelection() {
    if (!selection || selection.revision !== scene.revision) return;
    const color = cssColor('highlight');
    if (maskImage && selection.mask_extent) drawImageAt(maskImage, selection.mask_extent);
    const faces = new Map(scene.faces.map((face) => [face.name, face]));
    const objects = new Map(scene.objects.map((object) => [object.name, object]));
    for (const name of selection.faces) if (faces.has(name)) strokeRun(faces.get(name).lines, color, 4);
    for (const name of selection.objects) {
      const object = objects.get(name);
      if (!object) continue;
      strokeRun(object.lines, color, 4);
      for (const [x, y] of markersOf(object.lines)) drawSymbol(x, y, 'circle', 11, null, color, 3);
    }
    for (const [x, y] of selection.points) drawSymbol(x, y, 'circle', 11, null, color, 3);
  }

  function niceStep(span, count) {
    const raw = span / Math.max(count, 1);
    const power = Math.pow(10, Math.floor(Math.log10(raw)));
    const fraction = raw / power;
    return (fraction < 1.5 ? 1 : fraction < 3.5 ? 2 : fraction < 7.5 ? 5 : 10) * power;
  }

  function tickText(value, step) {
    const decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return (Math.abs(value) < 0.5 * step ? 0 : value).toFixed(Math.min(decimals, 12));
  }

  function drawAxes(ink, ink2, rule) {
    const rect = plotRect();
    const scale = scene.scale, unit = scene.unit;
    const [x0, y0] = toWorld(rect.x, rect.y + rect.h), [x1, y1] = toWorld(rect.x + rect.w, rect.y);
    ctx.font = '11px system-ui, sans-serif';
    ctx.fillStyle = ink2; ctx.strokeStyle = rule; ctx.lineWidth = 1;
    const xs = niceStep((x1 - x0) / scale, rect.w / TICK_PX);
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    for (let t = Math.ceil(x0 / scale / xs) * xs; t <= x1 / scale + 1e-9 * xs; t += xs) {
      const [sx] = toScreen(t * scale, 0);
      ctx.beginPath(); ctx.moveTo(sx, rect.y + rect.h); ctx.lineTo(sx, rect.y + rect.h + 5); ctx.stroke();
      ctx.fillText(tickText(t, xs), sx, rect.y + rect.h + 7);
    }
    const ys = niceStep((y1 - y0) / scale, rect.h / (0.6 * TICK_PX));
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    for (let t = Math.ceil(y0 / scale / ys) * ys; t <= y1 / scale + 1e-9 * ys; t += ys) {
      const [, sy] = toScreen(0, t * scale);
      ctx.beginPath(); ctx.moveTo(rect.x - 5, sy); ctx.lineTo(rect.x, sy); ctx.stroke();
      ctx.fillText(tickText(t, ys), rect.x - 7, sy);
    }
    ctx.fillStyle = ink; ctx.font = '12px system-ui, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    ctx.fillText(`x (${unit})`, rect.x + 0.5 * rect.w, size.h - 2);
    ctx.save();
    ctx.translate(12, rect.y + 0.5 * rect.h); ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'middle';
    ctx.fillText(`y (${unit})`, 0, 0);
    ctx.restore();
  }

  // ---------------------------------------------------------------- texts below the plot
  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;',
                                                     "'": '&#39;' })[c]);
  }

  function updateInfo() {
    if (!info) return;
    const parts = [];
    if (scene && scene.problems.length) {
      parts.push(`<div class="scene-problems" style="color:var(--error)">${scene.problems.map(escapeHtml)
        .join('<br>')}</div>`);
    }
    if (scene && scene.valid) {
      if (scene.preview && scene.preview.names.length) {
        const swatches = scene.preview.names.map((name, k) =>
          `<span style="display:inline-block;width:0.9em;height:0.9em;vertical-align:-0.1em;border:1px solid ` +
          `var(--rule);background:${scene.preview.colors[k]}"></span> ${escapeHtml(name)}`).join(' &nbsp;');
        parts.push(`<div>Materials: ${swatches}${scene.preview.uncovered ? ' · white: no material' : ''}</div>`);
      } else if (scene.preview) {
        parts.push('<div>No materials (empty cells are vacuum-like).</div>');
      }
      if (scene.absorbing && scene.absorbing.text) parts.push(`<div>${escapeHtml(scene.absorbing.text)}</div>`);
      if (scene.layer) {
        const s = scene.scale;
        parts.push(`<div>3D model: top view of the layer z = ${(scene.layer[0] / s).toPrecision(4)} … ` +
                   `${(scene.layer[1] / s).toPrecision(4)} ${escapeHtml(scene.unit)}.</div>`);
      }
    }
    info.innerHTML = parts.join('');
  }

  function setHint(text) { if (hint) hint.textContent = text || ''; }

  function syncLayerSelect() {
    if (!layerSelect) return;
    const layers = scene && scene.valid ? scene.layers : [];
    layerSelect.hidden = layers.length === 0;
    if (!layers.length) return;
    const s = scene.scale;
    layerSelect.innerHTML = layers.map((layer, k) =>
      `<option value="${k}">z ${(layer[0] / s).toPrecision(4)} … ${(layer[1] / s).toPrecision(4)} ` +
      `${escapeHtml(scene.unit)}</option>`).join('');
    const shown = layers.findIndex((layer) => scene.layer && layer[0] === scene.layer[0] && layer[1] === scene.layer[1]);
    layerSelect.value = String(Math.max(shown, 0));
  }

  function updateReadout() {
    if (!readout) return;
    if (!hover || !scene || !scene.valid) { readout.textContent = ''; return; }
    const [x, y] = hover, s = scene.scale;
    let text = `x = ${(x / s).toPrecision(5)} ${scene.unit}, y = ${(y / s).toPrecision(5)} ${scene.unit}`;
    const material = materialAt(x, y);
    if (material) text += ` · ${material}`;
    readout.textContent = text;
  }

  function materialAt(x, y) {
    // material of the preview pixel under (x, y) (the index image is kept only as the drawn canvas: read it back)
    const preview = scene.preview;
    if (!preview || !materialImage) return '';
    const [u0, u1, v0, v1] = preview.extent;
    const [nx, ny] = preview.index.shape;
    const i = Math.floor((x - u0) / (u1 - u0) * nx), j = Math.floor((y - v0) / (v1 - v0) * ny);
    if (i < 0 || j < 0 || i >= nx || j >= ny) return '';
    const pixel = materialImage.getContext('2d').getImageData(i, ny - 1 - j, 1, 1).data;
    if (pixel[3] === 0) return 'no material';
    const k = preview.colors.findIndex((color) => {
      const [r, g, b] = rgb(color);
      return r === pixel[0] && g === pixel[1] && b === pixel[2];
    });
    // the colour list repeats after 12 materials: the first holder is named then
    return k >= 0 ? preview.names[k] : '';
  }

  // ---------------------------------------------------------------- interaction
  function eventPoint(event) {
    const box = canvas.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  }

  function onPointerDown(event) {
    if (event.button !== 0 || !view) return;
    const [px, py] = eventPoint(event);
    pointer = { id: event.pointerId, x: px, y: py, cx: view.cx, cy: view.cy, dragged: false };
    canvas.setPointerCapture(event.pointerId);
  }

  function onPointerMove(event) {
    if (!view) return;
    const [px, py] = eventPoint(event);
    if (pointer && pointer.id === event.pointerId) {
      if (!pointer.dragged && Math.hypot(px - pointer.x, py - pointer.y) >= MIN_DRAG_PX) pointer.dragged = true;
      if (pointer.dragged) {
        view.cx = pointer.cx - (px - pointer.x) / view.s;
        view.cy = pointer.cy + (py - pointer.y) / view.s;
        draw();
      }
    }
    const rect = plotRect();
    hover = px >= rect.x && px <= rect.x + rect.w && py >= rect.y && py <= rect.y + rect.h ? toWorld(px, py) : null;
    updateReadout();
  }

  function onPointerUp(event) {
    if (!pointer || pointer.id !== event.pointerId) return;
    const clicked = !pointer.dragged;
    pointer = null;
    if (clicked) {
      const [px, py] = eventPoint(event);
      const rect = plotRect();
      if (px >= rect.x && px <= rect.x + rect.w && py >= rect.y && py <= rect.y + rect.h) {
        clickAt(toWorld(px, py), event.ctrlKey || event.metaKey, event.shiftKey);
      }
    }
  }

  function onWheel(event) {
    if (!view) return;
    event.preventDefault();
    const [px, py] = eventPoint(event);
    const [x, y] = toWorld(px, py);
    const factor = Math.pow(1.0015, -event.deltaY * (event.deltaMode === 1 ? 16 : 1));
    view.s *= factor;
    const [nx, ny] = toWorld(px, py);   // keep the point under the cursor
    view.cx += x - nx; view.cy += y - ny;
    draw();
  }

  async function clickAt([x, y], control, shift) {
    // canvas_interaction._select_at: with a selecting node current, toggle the eligible entity hit (Ctrl: only
    // 'all'; Ctrl elsewhere selects the object instead); else select the object, Shift: the geometry group
    if (!scene || !scene.valid) return;
    try {
      const hit = await OS.api(`/api/scene/hit?x=${x}&y=${y}&px=${1 / view.s}${zQuery('&')}`);
      if (hit.wanted_kind) {
        if (hit.entity != null && (hit.entity === 'all') === control) {
          await OS.post('/api/scene/toggle', { path: selection.node, entity: hit.entity });
          setHint('');
          return;
        }
        if (!control) {
          setHint(hit.entity === 'all' ? "Ctrl+click on empty space toggles 'all' (the whole domain)."
            : `No eligible ${hit.wanted_kind} here; Ctrl+click selects the object.`);
          return;
        }
      }
      if (hit.object == null) return;
      setHint('');
      if (shift && !hit.wanted_kind) await OS.command('toggle_geometry_group', { name: hit.object });
      else await OS.command('select', { path: ['geometry', hit.object] });
    } catch (error) {
      OS.showError(`Model view: ${error.message || error}`);
    }
  }

  function resize() {
    const box = wrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const fitted = view && size.w > 0;
    const old = plotRect();
    size = { w: Math.max(Math.floor(box.width), 50), h: Math.max(Math.floor(box.height), 50) };
    canvas.width = Math.round(size.w * dpr); canvas.height = Math.round(size.h * dpr);
    canvas.style.width = size.w + 'px'; canvas.style.height = size.h + 'px';
    if (fitted) {   // keep the shown span: scale with the smaller relative change of the plot area
      const rect = plotRect();
      view.s *= Math.min(rect.w / old.w, rect.h / old.h);
    } else {
      fitView();
    }
    draw();
  }

  // ---------------------------------------------------------------- panel
  function mount(element) {
    el = element;
    el.style.display = 'flex';
    el.style.flexDirection = 'column';
    el.style.minHeight = '0';
    el.innerHTML = `
      <div class="scene-bar" style="display:flex;gap:8px;align-items:center;padding:2px 4px">
        <button type="button" data-act="fit" title="Fit the model in view (double-click the plot)">Fit</button>
        <select data-act="layer" title="3D models: the layer slab the top view cuts" hidden></select>
        <span class="num" data-role="readout" style="color:var(--ink-2);margin-left:auto;white-space:nowrap"></span>
      </div>
      <div data-role="wrap" style="flex:1 1 auto;min-height:240px;position:relative">
        <canvas style="position:absolute;inset:0;touch-action:none;cursor:default"></canvas>
      </div>
      <div style="flex:0 0 auto;max-height:7.5em;overflow:auto;padding:4px 6px;font-size:12px;user-select:text">
        <div data-role="hint" style="color:var(--warning)"></div>
        <div data-role="info"></div>
      </div>`;
    wrap = el.querySelector('[data-role="wrap"]');
    canvas = wrap.querySelector('canvas');
    ctx = canvas.getContext('2d');
    info = el.querySelector('[data-role="info"]');
    hint = el.querySelector('[data-role="hint"]');
    readout = el.querySelector('[data-role="readout"]');
    layerSelect = el.querySelector('[data-act="layer"]');
    el.querySelector('[data-act="fit"]').addEventListener('click', () => { fitView(); draw(); });
    layerSelect.addEventListener('change', () => {
      const layer = scene && scene.layers[Number(layerSelect.value)];
      if (!layer) return;
      layerZ = 0.5 * (layer[0] + layer[1]);
      loadScene();
    });
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', () => { pointer = null; });
    canvas.addEventListener('pointerleave', () => { hover = null; updateReadout(); });
    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('dblclick', () => { fitView(); draw(); });
    new ResizeObserver(resize).observe(wrap);
    if (window.matchMedia) window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
    new MutationObserver(draw).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }

  function update(state) {
    if (!state || !el) return;
    const selectionKey = JSON.stringify([state.selected, state.geometry_group]);
    if (state.version !== shownVersion) {
      shownVersion = state.version;
      shownSelection = selectionKey;
      loadScene();
    } else if (selectionKey !== shownSelection) {
      shownSelection = selectionKey;
      loadSelection();
    }
  }

  function start() {
    if (!window.OS) { console.error('canvas.js: window.OS is missing (load app.js first)'); return; }
    OS.registerPanel('model', { title: 'Model', area: 'right', order: 0, mount, update });
    OS.on('state', update);
    OS.on('select', () => { if (el && scene) loadSelection(); });
  }

  if (window.OS) start(); else window.addEventListener('load', start, { once: true });
})();
