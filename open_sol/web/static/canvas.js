/* Model canvas panel: the geometry, mesh and field views of gui.canvas.ModelCanvas on a 2D canvas, drawn from the
   server's scene (open_sol/web/scene_api.py: every rule, text, colour, colour scale and readout is Python). This file
   keeps the view choices (mode, 3D view / layer / cut, sweep slider choice), pans / zooms (equal aspect, drag pans,
   wheel zooms, double click fits), draws and asks the server. Click selects the object's node (or toggles the entity in
   the current node's selection, Ctrl+click: 'all' / the object), Shift+click adds / removes objects like the Qt
   geometry group. A shown field comes from the Results panel (POST /api/scene/field; SSE scene_field). The scale bar
   replaces the axes by default ('Axes' shows them). Not ported yet: draw tools / ROIs, interface bands, hover
   highlight from panels, Show mesh in the field view, line profile, running-sweep slider, double-click layer pick. */
(function () {
  'use strict';

  const MARGIN = { left: 62, right: 14, top: 22, bottom: 40 };   // CSS px around the plot area (axes shown)
  const BARE_MARGIN = { left: 8, right: 8, top: 22, bottom: 8 };  // axes hidden (scale bar)
  const COLORBAR_PX = 76;           // colour bar + its tick labels at the right of the plot (field view)
  const MIN_DRAG_PX = 3;            // shorter drags are clicks (canvas_interaction._MIN_DRAG_PX)
  const FIT_PAD = 0.04;             // fitted view: this fraction of the box around it (pyqtgraph padding)
  const TICK_PX = 90;               // about one tick label per this many px
  const DETAIL_DELAY_MS = 60;       // zoom / pan settle time before the detail image (canvas_field.DETAIL_DELAY_MS)
  const SWEEP_DELAY_MS = 120;       // slider moves settle before the estimates at the sweep value are fetched
  const RELOAD_DELAY_MS = 80;       // coalesced reloads (issues / mesh_store events)
  const DTYPES = { float64: Float64Array, float32: Float32Array, int32: Int32Array, uint8: Uint8Array,
                   uint16: Uint16Array, int16: Int16Array };
  const DASHES = { solid: [], dash: [7, 4], dashdot: [9, 3, 2, 3] };
  const ABSORBING_FILL = 'rgba(110,110,110,0.22)';
  const MASK_ALPHA = 80;            // highlight fill (gui.canvas._show_highlight_mask)
  const CUT_LINE_COLOR = '#7a3db8';
  const LAYER_SHADE = 'rgba(0,80,200,0.12)';
  const MODES = [['geometry', 'Geometry'], ['mesh', 'Mesh'], ['field', 'Field']];

  let el = null, wrap = null, canvas = null, ctx = null, ui = {};
  let scene = null;                 // decoded /api/scene payload
  let selection = null;             // /api/scene/selection payload
  let materialImage = null, maskImage = null, meshDrawing = null;
  let field = null;                 // {key, data (field_image reply), image (canvas), lut}
  let detail = null;                // {window, image}
  let view = null;                  // {cx, cy [m] at the plot centre, s: CSS px per metre}
  let fitted = null;                // {plane, detail, sweep} of the last fit decision (gui.canvas._view_key)
  const choices = { mode: 'geometry', view: 'xy', layer: null, cuts: {}, lastSide: null, sweep: {} };
  let nodeView = null;              // the Mesh / Results node's view while it is the shown one (gui: _node_view)
  let shownVersion = null, shownSelection = null, nodeKey = null;
  let sceneToken = 0, selectionToken = 0, fieldToken = 0, detailToken = 0;
  let showAxes = false;
  let size = { w: 0, h: 0 };
  let pointer = null;               // drag state
  let readoutPoint = null, readoutBusy = false;
  let detailTimer = 0, sweepTimer = 0, reloadTimer = 0;

  // ---------------------------------------------------------------- data
  async function fetchArray(ref) {
    // bytes at /array/<id> (little-endian C order); an evicted id 404s: the caller refetches the scene
    const Type = DTYPES[ref.dtype];
    if (!Type) throw new Error(`unsupported array dtype ${ref.dtype}`);
    return new Type(await OS.apiBinary('/array/' + encodeURIComponent(ref.$array)));
  }

  function viewQuery(extra) {
    const query = { mode: choices.mode, view: choices.view };
    if (choices.layer) query.layer = choices.layer.join(',');
    for (const axis of ['x', 'y']) if (choices.cuts[axis] != null) query[`cut_${axis}`] = choices.cuts[axis];
    if (choices.lastSide) query.last_side = choices.lastSide;
    if (Object.keys(choices.sweep).length) query.sweep = JSON.stringify(choices.sweep);
    Object.assign(query, extra || {});
    return '?' + Object.entries(query).map(([k, v]) => `${k}=${encodeURIComponent(v)}`).join('&');
  }

  function colorQuery() {
    const query = {};
    if (ui.low && ui.low.value.trim() !== '') query.low = ui.low.value.trim();
    if (ui.high && ui.high.value.trim() !== '') query.high = ui.high.value.trim();
    if (ui.log && ui.log.checked) query.log = '1';
    return query;
  }

  async function loadScene() {
    const token = ++sceneToken;
    try {
      const data = await OS.api('/api/scene' + viewQuery());
      if (data.valid) {
        data.points = await fetchArray(data.lines.points);
        data.starts = await fetchArray(data.lines.starts);
        data.materialIndex = data.preview ? await fetchArray(data.preview.index) : null;
        if (data.mesh) {
          for (const set of data.mesh.sets) set.values = await fetchArray(set.segments);
        }
      }
      if (token !== sceneToken) return;
      scene = data;
      adoptChoices(data);
      materialImage = data.valid && data.preview ? indexImage(data.materialIndex, data.preview) : null;
      meshDrawing = data.valid && data.mesh ? meshPaths(data.mesh) : null;
      applyFit(data.fit);
      syncControls();
      updateInfo();
      if (applyNodeView()) return;   // switched view: that load draws
      if (data.mode === 'field' && data.field_key != null && (!field || field.key !== data.field_key)) loadField();
      else if (data.mode !== 'field' || data.field_key == null) { field = null; detail = null; }
      await loadSelection();
    } catch (error) {
      if (token === sceneToken) OS.showError(`Model view: ${error.message || error}`);
    }
  }

  function adoptChoices(data) {
    // the server's normalised choices: gone sweep parameters dropped, the evaluated view / layer kept
    if (data.sweep) choices.sweep = data.sweep.choice;
    if (!data.view) { choices.view = 'xy'; return; }
    if (data.mode !== 'field') {
      choices.view = data.view.view;
      choices.layer = data.view.layer;
    }
  }

  async function loadSelection() {
    const token = ++selectionToken;
    try {
      const data = await OS.api('/api/scene/selection' + viewQuery());
      const mask = data.mask ? await fetchArray(data.mask) : null;
      if (token !== selectionToken) return;
      selection = data;
      maskImage = mask ? maskCanvas(mask, data.mask.shape, highlightColor()) : null;
      draw();
    } catch (error) {
      if (token === selectionToken) OS.showError(`Model view selection: ${error.message || error}`);
    }
  }

  async function loadField() {
    const token = ++fieldToken;
    try {
      const data = await OS.api('/api/scene/field_image?' + new URLSearchParams(colorQuery()));
      if (token !== fieldToken) return;
      if (!data.available) { field = null; draw(); return; }
      const [indices, lut] = await Promise.all([fetchArray(data.image), fetchArray(data.lut)]);
      if (token !== fieldToken) return;
      field = { key: data.key, data, lut, image: lutImage(indices, data.image.shape, lut) };
      detail = null;
      if (ui.limitsNote) {
        ui.limitsNote.textContent = data.limits_invalid ? 'limits ignored: low must be below high' : '';
        ui.low.placeholder = fmt(data.auto_low); ui.high.placeholder = fmt(data.auto_high);
      }
      updateInfo();
      draw();
      scheduleDetail();
    } catch (error) {
      if (token === fieldToken) OS.showError(`Model view field: ${error.message || error}`);
    }
  }

  function scheduleDetail() {
    clearTimeout(detailTimer);
    if (!field || !field.data.native || !view) { detail = null; return; }
    detailTimer = setTimeout(loadDetail, DETAIL_DELAY_MS);
  }

  async function loadDetail() {
    if (!field || !view) return;
    const token = ++detailToken;
    const rect = plotRect(), dpr = window.devicePixelRatio || 1;
    const [u0, v0] = toWorld(rect.x, rect.y + rect.h), [u1, v1] = toWorld(rect.x + rect.w, rect.y);
    const pixel = 1 / (view.s * dpr);
    const query = new URLSearchParams({ u0, u1, v0, v1, px: pixel, py: pixel, ...colorQuery() });
    try {
      const data = await OS.api('/api/scene/field_detail?' + query);
      if (token !== detailToken || !field || data.key !== field.key) return;
      if (!data.window) { detail = null; draw(); return; }
      const indices = await fetchArray(data.image);
      if (token !== detailToken || !field) return;
      detail = { window: data.window, image: lutImage(indices, data.image.shape, field.lut) };
      draw();
    } catch (error) {
      if (token === detailToken) OS.showError(`Model view detail image: ${error.message || error}`);
    }
  }

  function scheduleReload() {
    clearTimeout(reloadTimer);
    reloadTimer = setTimeout(loadScene, RELOAD_DELAY_MS);
  }

  // ---------------------------------------------------------------- images
  function rgb(hex) {
    const value = parseInt(hex.slice(1), 16);
    return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
  }

  function indexImage(index, preview) {
    // (mx, my) C-order index image ([i, j], i along u; 0 = no material) -> an offscreen canvas, row 0 = top
    return imageCanvas(index, preview.index.shape, (value) => value === 0 ? null : rgb(preview.colors[value - 1]), 255);
  }

  function maskCanvas(mask, shape, color) {
    const colour = rgb(color);
    return imageCanvas(mask, shape, (value) => value ? colour : null, MASK_ALPHA);
  }

  function lutImage(indices, shape, lut) {
    // uint8 colour indices (255 = not finite: transparent) through the server's (255, 3) lookup table
    return imageCanvas(indices, shape, (value) => value === 255 ? null
      : [lut[3 * value], lut[3 * value + 1], lut[3 * value + 2]], 255);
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

  function meshPaths(mesh) {
    // segment sets arrive normalised ((p - origin) / length, float32): one Path2D each, stroked in that frame
    const sets = mesh.sets.map((set) => {
      const path = new Path2D(), a = set.values;
      for (let i = 0; i + 3 < a.length; i += 4) { path.moveTo(a[i], a[i + 1]); path.lineTo(a[i + 2], a[i + 3]); }
      return { path, alpha: set.alpha / 255 };
    });
    return { frame: mesh.frame, sets, polylines: mesh.polylines, window: mesh.window };
  }

  // ---------------------------------------------------------------- view transform and fit
  function margins() {
    const base = showAxes ? MARGIN : BARE_MARGIN;
    return Object.assign({}, base, { right: base.right + (fieldShown() ? COLORBAR_PX : 0) });
  }

  function plotRect() {
    const m = margins();
    return { x: m.left, y: m.top, w: Math.max(size.w - m.left - m.right, 10), h: Math.max(size.h - m.top - m.bottom, 10) };
  }

  function fitBox(box) {
    if (!box) return;
    const [u0, u1, v0, v1] = box;
    const rect = plotRect();
    const width = Math.max(u1 - u0, 1e-30), height = Math.max(v1 - v0, 1e-30);
    // 1D models: a line of zero height still gets a visible band
    const s = Math.min(rect.w / (width * (1 + 2 * FIT_PAD)),
                       height > 1e-9 * width ? rect.h / (height * (1 + 2 * FIT_PAD)) : Infinity);
    view = { cx: 0.5 * (u0 + u1), cy: 0.5 * (v0 + v1), s };
  }

  function applyFit(fit) {
    // gui.canvas._reset_view_if_needed on the server's keys (canvas_model.fit_state): another sweep value keeps the
    // zoom; the same plane refits only when the geometry / mesh view's detail (PML cells, element ring) moved
    if (!fit || !fit.box) return;
    if (fitted && view && fit.sweep !== fitted.sweep) {
      fitted = { plane: fit.plane, detail: fit.detail === 'null' ? fitted.detail : fit.detail, sweep: fit.sweep };
      return;
    }
    if (fitted && view && fit.plane === fitted.plane) {
      const before = fitted.detail;
      if (fit.detail !== 'null') fitted.detail = fit.detail;
      if (before === 'null' || fit.detail === 'null' || before === fit.detail) return;
    }
    fitted = { plane: fit.plane, detail: fit.detail, sweep: fit.sweep };
    fitBox(fit.box);
    scheduleDetail();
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

  function highlightColor() { return (scene && scene.highlight_color) || '#ffa000'; }
  function fieldShown() { return !!(scene && scene.mode === 'field' && field); }
  function isDark() { return OS.theme() === 'dark'; }
  function fmt(value) { return Number.isFinite(value) ? String(Number(value.toPrecision(4))) : ''; }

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
    // single-vertex polylines (points, side-view crossings) -> [[x, y]]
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

  function fillBox(u0, u1, v0, v1, color) {
    const [a, b] = toScreen(u0, v1), [c, d] = toScreen(u1, v0);
    ctx.fillStyle = color;
    ctx.fillRect(a, b, c - a, d - b);
  }

  function strokeBox(box, color, width, dash) {
    const [u0, u1, v0, v1] = box;
    const [a, b] = toScreen(u0, v1), [c, d] = toScreen(u1, v0);
    ctx.setLineDash(dash || []);
    ctx.strokeStyle = color; ctx.lineWidth = width;
    ctx.strokeRect(a, b, c - a, d - b);
    ctx.setLineDash([]);
  }

  function draw() {
    if (!ctx) return;
    const dpr = window.devicePixelRatio || 1;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    const ink = cssVar('--ink', '#16181d'), ink2 = cssVar('--ink-2', '#4a5160'), rule = cssVar('--rule', '#e2e5eb');
    const rect = plotRect();
    ctx.fillStyle = isDark() ? cssVar('--view-top', '#1b1f29') : '#ffffff';
    ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    ctx.font = '12px system-ui, sans-serif';
    if (scene && scene.title) {
      ctx.fillStyle = ink; ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
      ctx.fillText(scene.title, rect.x + 0.5 * rect.w, rect.y - 4, rect.w);
    }
    if (!scene || !view) {
      ctx.strokeStyle = rule; ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);
      return;
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(rect.x, rect.y, rect.w, rect.h); ctx.clip();
    if (fieldShown()) {
      drawImageAt(field.image, field.data.extent);
      if (detail) drawImageAt(detail.image, detail.window);
    }
    if (scene.valid) drawModel(ink2);
    ctx.restore();
    ctx.strokeStyle = rule; ctx.lineWidth = 1; ctx.strokeRect(rect.x + 0.5, rect.y + 0.5, rect.w - 1, rect.h - 1);
    if (fieldShown()) drawColorbar(ink, ink2, rule);
    if (showAxes) drawAxes(ink, ink2, rule); else drawScaleBar(ink);
  }

  function drawModel(ink2) {
    const dark = scene.dark || isDark();
    const outline = dark ? 'rgba(255,255,255,0.82)' : 'rgba(40,40,40,0.86)';
    if (scene.mode === 'geometry' && materialImage) drawImageAt(materialImage, scene.preview.extent);
    if (scene.layer_shade) fillBox(0, scene.size[0], scene.layer_shade[0], scene.layer_shade[1], LAYER_SHADE);
    if (scene.absorbing) for (const [u0, u1, v0, v1] of scene.absorbing.rings) fillBox(u0, u1, v0, v1, ABSORBING_FILL);
    if (meshDrawing) drawMesh(dark);
    if (scene.outlines_hidden) return;   // a 3D side cut of an earlier build on a now-2D model
    strokeRun(scene.domain, dark ? '#ffffff' : cssVar('--ink', '#16181d'), 1.5);
    drawObjects(outline, ink2);
    if (scene.mode === 'geometry') {
      drawFeatures();
      drawFaces(isDark() ? cssVar('--accent', '#6ea0ff') : (scene.face_label_color || '#204a87'));
    }
    drawCutLine();
    drawSelection();
  }

  function drawMesh(dark) {
    const { frame, sets } = meshDrawing;
    const [ox, oy] = toScreen(frame.origin[0], frame.origin[1]);
    const k = view.s * frame.length;   // CSS px per normalised unit
    ctx.save();
    ctx.setTransform(...scaledTransform(k, ox, oy));
    ctx.lineWidth = 1 / k;             // one CSS pixel
    const base = dark ? '255,255,255' : '0,0,0';
    for (const set of sets) { ctx.strokeStyle = `rgba(${base},${set.alpha})`; ctx.stroke(set.path); }
    ctx.restore();
    if (meshDrawing.polylines) strokeRun(meshDrawing.polylines, `rgba(${base},0.31)`, 1);
    if (meshDrawing.window) strokeBox(meshDrawing.window, '#606060', 1, DASHES.dash);
  }

  function scaledTransform(k, ox, oy) {
    const dpr = window.devicePixelRatio || 1;
    return [dpr * k, 0, 0, -dpr * k, dpr * ox, dpr * oy];
  }

  function drawObjects(color, labelColor) {
    const consumedColor = color.replace(/[\d.]+\)$/, '0.5)');
    for (const object of scene.objects) {
      if (object.hidden) continue;
      strokeRun(object.lines, object.consumed ? consumedColor : color, object.consumed ? 1 : 1.5,
                object.consumed ? DASHES.dash : null);
      for (const [x, y] of markersOf(object.lines)) drawSymbol(x, y, 'plus', 5.5, null, color, 1.5);
      if (object.box) {
        const [u0, v0, u1, v1] = object.box;
        drawText(object.name, 0.5 * (u0 + u1), 0.5 * (v0 + v1), labelColor, 'center', 'middle');
      }
    }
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
    // side 0..3 = lo u, hi u, lo v, hi v: text just inside the face (u faces rotated); mapped domains: centred
    const placements = [['center', 'top', -Math.PI / 2], ['center', 'bottom', -Math.PI / 2], ['center', 'bottom', 0],
                        ['center', 'top', 0]];
    for (const face of scene.faces) {
      if (!face.texts.length) continue;
      const [align, baseline, angle] = face.side == null ? ['center', 'middle', 0] : placements[face.side];
      drawText(face.texts.join(' | '), face.anchor[0], face.anchor[1], color, align, baseline, angle);
    }
  }

  function drawCutLine() {
    // top view: the dashed line of the last side view's cut (drag it to move the cut)
    const line = scene.cut_line;
    if (!line) return;
    ctx.beginPath();
    const [a, b] = line.axis === 'x' ? toScreen(line.position, 0) : toScreen(0, line.position);
    const [c, d] = line.axis === 'x' ? toScreen(line.position, scene.size[1]) : toScreen(scene.size[0], line.position);
    ctx.moveTo(a, b); ctx.lineTo(c, d);
    ctx.setLineDash(DASHES.dash); ctx.strokeStyle = CUT_LINE_COLOR; ctx.lineWidth = 2; ctx.stroke(); ctx.setLineDash([]);
  }

  function drawSelection() {
    if (!selection || selection.revision !== scene.revision) return;
    const color = highlightColor();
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

  function drawColorbar(ink, ink2, rule) {
    const data = field.data, lut = field.lut;
    const rect = plotRect();
    const x = rect.x + rect.w + 12, w = 14, top = rect.y, h = rect.h;
    for (let k = 0; k < h; k++) {
      const index = Math.min(254, Math.max(0, Math.round((1 - k / Math.max(h - 1, 1)) * 254)));
      ctx.fillStyle = `rgb(${lut[3 * index]},${lut[3 * index + 1]},${lut[3 * index + 2]})`;
      ctx.fillRect(x, top + k, w, 1);
    }
    ctx.strokeStyle = rule; ctx.lineWidth = 1; ctx.strokeRect(x + 0.5, top + 0.5, w - 1, h - 1);
    ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = ink2; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    const span = data.high - data.low;
    for (const [position, text] of data.ticks) {
      const y = top + (span > 0 ? (1 - (position - data.low) / span) : 0.5) * h;
      ctx.strokeStyle = ink2; ctx.beginPath(); ctx.moveTo(x + w, y); ctx.lineTo(x + w + 4, y); ctx.stroke();
      ctx.fillText(text, x + w + 6, y);
    }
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
    const [u, v] = scene.axes || ['x', 'y'];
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
    ctx.fillText(`${u} (${unit})`, rect.x + 0.5 * rect.w, size.h - 2);
    ctx.save();
    ctx.translate(12, rect.y + 0.5 * rect.h); ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'middle';
    ctx.fillText(`${v} (${unit})`, 0, 0);
    ctx.restore();
  }

  function drawScaleBar(ink) {
    // the longest of the server's round lengths (canvas_model.scale_bar_lengths) within its share of the view width
    if (!scene.scale_bar) return;
    const rect = plotRect();
    const longest = (scene.scale_bar_fraction || 0.25) * rect.w / view.s;
    let chosen = null;
    for (const entry of scene.scale_bar) if (entry[0] <= longest) chosen = entry;
    if (!chosen) return;
    const px = chosen[0] * view.s, x = rect.x + 14, y = rect.y + rect.h - 14;
    const back = isDark() || scene.dark ? 'rgba(0,0,0,0.55)' : 'rgba(255,255,255,0.75)';
    ctx.font = '12px system-ui, sans-serif';
    const textWidth = ctx.measureText(chosen[1]).width;
    ctx.fillStyle = back;
    ctx.fillRect(x - 6, y - 24, Math.max(px, textWidth) + 12, 32);
    ctx.fillStyle = isDark() || scene.dark ? '#ffffff' : ink;
    ctx.fillRect(x, y - 3, px, 4);
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    ctx.fillText(chosen[1], x + 0.5 * px, y - 6);
  }

  // ---------------------------------------------------------------- controls and texts
  function escapeHtml(text) {
    return String(text).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;',
                                                     "'": '&#39;' })[c]);
  }

  function updateInfo() {
    // banner (problems), mesh badge, legend: the server's texts (legend and badge lines are escaped rich text)
    if (!ui.info) return;
    const parts = [];
    if (scene && scene.banner.length) {
      parts.push(`<div style="color:var(--error)">${scene.banner.map(escapeHtml).join('<br>')}</div>`);
    }
    if (scene && scene.badge) {
      parts.push(`<div style="margin:2px 0">${scene.badge.html.join('<br>')}</div>`);   // its swatch: the colour
    }
    if (scene) for (const line of scene.legend) if (line) parts.push(`<div>${line}</div>`);
    ui.info.innerHTML = parts.join('');
  }

  function setHint(text) { if (ui.hint) ui.hint.textContent = text || ''; }

  function syncControls() {
    for (const button of ui.modes) button.setAttribute('aria-pressed', String(button.dataset.mode === choices.mode));
    ui.fieldStyle.hidden = choices.mode !== 'field';
    syncViewRow();
    syncSweep();
  }

  function syncViewRow() {
    const row = scene && scene.valid ? scene.view : null;
    ui.viewRow.hidden = !row;
    if (!row) return;
    const fieldMode = scene.mode === 'field';
    ui.viewSelect.innerHTML = row.views.map(([name, label]) =>
      `<option value="${name}">${escapeHtml(label)}</option>`).join('');
    ui.viewSelect.value = row.view;
    ui.viewSelect.disabled = fieldMode;   // the field view shows the field's cut (pick it in the Results panel)
    ui.viewSelect.title = fieldMode ? "The field view shows the shown field's cut plane: pick another in the Results panel."
      : 'Top view of a layer, or a vertical cut (Front: y = const, Side: x = const)';
    const cut = row.cut;
    ui.layerBox.hidden = !!cut;
    ui.cutBox.hidden = !cut;
    if (cut) {
      const s = scene.scale;
      ui.cutLabel.textContent = `at ${cut.axis} =`;
      ui.cutInput.min = '0'; ui.cutInput.max = String(cut.high / s);
      ui.cutInput.step = String(cut.step / s || 'any');
      if (document.activeElement !== ui.cutInput) ui.cutInput.value = fmt(cut.position / s);
      ui.cutInput.disabled = fieldMode;
      ui.cutUnit.textContent = scene.unit;
    } else {
      ui.layerSelect.innerHTML = row.layers.map(([label], k) => `<option value="${k}">${escapeHtml(label)}</option>`)
        .join('');
      const shown = row.layers.findIndex(([, layer]) => JSON.stringify(layer) === JSON.stringify(row.layer));
      ui.layerSelect.value = String(Math.max(shown, 0));
      ui.layerSelect.disabled = fieldMode && row.field_cut;
    }
  }

  function syncSweep() {
    const sweep = scene && scene.sweep;
    ui.sweepBox.hidden = !sweep;
    if (!sweep) return;
    const rows = sweep.rows;
    if (ui.sweepRows.dataset.key !== JSON.stringify(rows.map((row) => [row.parameter, row.count]))) {
      ui.sweepRows.dataset.key = JSON.stringify(rows.map((row) => [row.parameter, row.count]));
      ui.sweepRows.innerHTML = '';
      for (const row of rows) {
        const line = document.createElement('div');
        line.style.cssText = 'display:flex;gap:8px;align-items:center';
        line.innerHTML = `<span style="white-space:nowrap">Sweep ${escapeHtml(row.parameter)}:</span>` +
          `<input type="range" min="0" max="${row.count - 1}" step="1" style="flex:1 1 auto">` +
          '<span class="num" style="min-width:16em;color:var(--ink-2)"></span>';
        const slider = line.querySelector('input');
        slider.title = row.tip;
        slider.addEventListener('input', () => {
          choices.sweep[row.parameter] = Number(slider.value);
          clearTimeout(sweepTimer);
          sweepTimer = setTimeout(loadScene, SWEEP_DELAY_MS);
        });
        line.dataset.parameter = row.parameter;
        ui.sweepRows.append(line);
      }
    }
    for (const row of rows) {
      const line = ui.sweepRows.querySelector(`[data-parameter="${CSS.escape(row.parameter)}"]`);
      const slider = line.querySelector('input');
      if (document.activeElement !== slider) slider.value = String(row.index);
      slider.disabled = !row.enabled;
      line.querySelector('span.num').textContent = row.text;
    }
    ui.modelValues.disabled = !sweep.model_values;
    ui.modelValues.title = sweep.model_values_tip;
    const status = sweep.status;
    ui.buildMesh.hidden = !(status && status.build_mesh);
    ui.buildMesh.disabled = !(status && status.build_mesh_enabled);
    ui.buildMesh.title = sweep.build_mesh_tip;
    ui.sweepStatus.textContent = status ? status.text : '';
    ui.sweepStatus.style.color = status && status.over ? 'var(--error)' : '';
  }

  function setMode(mode) {
    // gui.canvas._set_mode: a switch to another view than the Mesh / Results node chose ends that node's switch
    if (mode !== nodeView) nodeView = null;
    choices.mode = mode;
    loadScene();
  }

  function applyNodeView() {
    // gui.canvas._on_node_selected after a selection change: the Mesh / Results node shows the mesh / field view
    // (Results without a field: later), another node the geometry view unless the view was changed in between
    const key = JSON.stringify((OS.state && OS.state.selected) || null);
    if (key === nodeKey) return false;
    nodeKey = key;
    const wanted = scene.node_view;
    if (wanted) {
      const switching = choices.mode !== wanted && (wanted !== 'field' || scene.has_field);
      nodeView = wanted;
      if (switching) { choices.mode = wanted; loadScene(); return true; }
    } else if (nodeView) {
      nodeView = null;
      choices.mode = 'geometry';
      loadScene();
      return true;
    }
    return false;
  }

  // ---------------------------------------------------------------- readout
  function requestReadout(point) {
    readoutPoint = point;
    if (!point) { ui.readout.textContent = ''; return; }
    if (!readoutBusy) sendReadout();
  }

  async function sendReadout() {
    // one request in flight; the latest point is asked next (hover never queues requests)
    const point = readoutPoint;
    if (!point || !scene) return;
    readoutBusy = true;
    try {
      const reply = await OS.api('/api/scene/readout' + viewQuery({ x: point[0], y: point[1] }));
      if (readoutPoint) ui.readout.textContent = reply.text;
    } catch (error) {
      OS.showError(`Model view readout: ${error.message || error}`);
      readoutPoint = null;
    } finally {
      readoutBusy = false;
      if (readoutPoint && readoutPoint !== point) sendReadout();
    }
  }

  // ---------------------------------------------------------------- interaction
  function eventPoint(event) {
    const box = canvas.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  }

  function inPlot(px, py) {
    const rect = plotRect();
    return px >= rect.x && px <= rect.x + rect.w && py >= rect.y && py <= rect.y + rect.h;
  }

  function nearCutLine(px, py) {
    const line = scene && scene.valid && scene.cut_line;
    if (!line || !view) return false;
    const [sx, sy] = line.axis === 'x' ? toScreen(line.position, 0) : toScreen(0, line.position);
    return line.axis === 'x' ? Math.abs(px - sx) <= 6 : Math.abs(py - sy) <= 6;
  }

  function onPointerDown(event) {
    if (event.button !== 0 || !view) return;
    const [px, py] = eventPoint(event);
    pointer = { id: event.pointerId, x: px, y: py, cx: view.cx, cy: view.cy, dragged: false,
                cut: nearCutLine(px, py) ? scene.cut_line.axis : null };
    canvas.setPointerCapture(event.pointerId);
  }

  function onPointerMove(event) {
    if (!view) return;
    const [px, py] = eventPoint(event);
    if (pointer && pointer.id === event.pointerId) {
      if (!pointer.dragged && Math.hypot(px - pointer.x, py - pointer.y) >= MIN_DRAG_PX) pointer.dragged = true;
      if (pointer.dragged && pointer.cut) {
        const [x, y] = toWorld(px, py);
        const high = pointer.cut === 'x' ? scene.size[0] : scene.size[1];
        scene.cut_line.position = Math.min(Math.max(pointer.cut === 'x' ? x : y, 0), high);
        draw();
      } else if (pointer.dragged) {
        view.cx = pointer.cx - (px - pointer.x) / view.s;
        view.cy = pointer.cy + (py - pointer.y) / view.s;
        draw();
        scheduleDetail();
      }
    }
    canvas.style.cursor = nearCutLine(px, py) ? (scene.cut_line.axis === 'x' ? 'ew-resize' : 'ns-resize') : 'default';
    requestReadout(inPlot(px, py) ? toWorld(px, py) : null);
  }

  function onPointerUp(event) {
    if (!pointer || pointer.id !== event.pointerId) return;
    const { dragged, cut } = pointer;
    pointer = null;
    if (cut && dragged) {   // gui.canvas._on_cut_line_moved: the side view's cut moves
      choices.cuts[cut] = scene.cut_line.position;
      loadScene();
      return;
    }
    if (!dragged) {
      const [px, py] = eventPoint(event);
      if (inPlot(px, py)) clickAt(toWorld(px, py), event.ctrlKey || event.metaKey, event.shiftKey);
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
    scheduleDetail();
  }

  async function clickAt([x, y], control, shift) {
    // canvas_interaction._select_at: with a selecting node current, toggle the eligible entity hit (Ctrl: only
    // 'all'; Ctrl elsewhere selects the object instead); else select the object, Shift: the geometry group
    if (!scene || !scene.valid) return;
    try {
      const hit = await OS.api('/api/scene/hit' + viewQuery({ x, y, px: 1 / view.s }));
      if (hit.wanted_kind) {
        if (hit.entity != null && (hit.entity === 'all') === control) {
          if (!selection) return;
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
      // OS.command shows its own refusal: catch without showing it again
      if (shift && !hit.wanted_kind) await OS.command('toggle_geometry_group', { name: hit.object }).catch(() => {});
      else await OS.command('select', { path: ['geometry', hit.object] }).catch(() => {});
    } catch (error) {
      OS.showError(`Model view: ${error.message || error}`);
    }
  }

  async function buildMesh() {
    // gui.canvas_sweep._build_sweep_mesh: mesh at the shown sweep values, then the mesh view
    try {
      const reply = await OS.post('/api/scene/build_mesh', { sweep: choices.sweep });
      if (reply.refusal) { setHint(reply.refusal); return; }
      setHint('');
      if (choices.mode !== 'mesh') setMode('mesh'); else loadScene();
    } catch (error) {
      OS.showError(`Build mesh: ${error.message || error}`);
    }
  }

  function resize() {
    const box = wrap.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const fittedBefore = view && size.w > 0;
    const old = plotRect();
    size = { w: Math.max(Math.floor(box.width), 50), h: Math.max(Math.floor(box.height), 50) };
    canvas.width = Math.round(size.w * dpr); canvas.height = Math.round(size.h * dpr);
    canvas.style.width = size.w + 'px'; canvas.style.height = size.h + 'px';
    if (fittedBefore) {   // keep the shown span: scale with the smaller relative change of the plot area
      const rect = plotRect();
      view.s *= Math.min(rect.w / old.w, rect.h / old.h);
    } else if (scene && scene.fit) {
      fitBox(scene.fit.box);
    }
    draw();
    scheduleDetail();
  }

  // ---------------------------------------------------------------- panel
  function mount(element) {
    el = element;
    el.style.display = 'flex';
    el.style.flexDirection = 'column';
    el.style.minHeight = '0';
    el.innerHTML = `
      <div class="scene-bar" style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:2px 4px">
        <span role="group" data-role="modes" style="display:inline-flex;gap:2px"></span>
        <button type="button" data-act="fit" title="Fit the model in view (double-click the plot)">Fit</button>
        <label title="Axes with ticks instead of the scale bar"><input type="checkbox" data-act="axes"> Axes</label>
        <span data-role="field-style" hidden style="display:inline-flex;gap:4px;align-items:center">
          <label title="Logarithmic colour scale"><input type="checkbox" data-act="log"> Log</label>
          <input data-act="low" size="7" title="Lowest colour value (empty: the field's)">
          <input data-act="high" size="7" title="Highest colour value (empty: the field's)">
          <span data-role="limits-note" style="color:var(--warning)"></span>
        </span>
        <span class="num" data-role="readout" style="color:var(--ink-2);margin-left:auto;white-space:nowrap"></span>
      </div>
      <div data-role="view-row" hidden style="display:flex;gap:6px;align-items:center;padding:2px 4px">
        <select data-act="view"></select>
        <span data-role="layer-box">Layer <select data-act="layer"></select></span>
        <span data-role="cut-box" hidden><span data-role="cut-label"></span>
          <input type="number" data-act="cut" style="width:8em"> <span data-role="cut-unit"></span></span>
      </div>
      <div data-role="wrap" style="flex:1 1 auto;min-height:240px;position:relative">
        <canvas style="position:absolute;inset:0;touch-action:none;cursor:default"></canvas>
      </div>
      <div data-role="sweep" hidden style="flex:0 0 auto;padding:4px 6px;border-top:1px solid var(--rule)">
        <div data-role="sweep-rows"></div>
        <div style="display:flex;gap:8px;align-items:center;margin-top:2px">
          <button type="button" data-act="model-values">Model values</button>
          <button type="button" data-act="build-mesh">Build mesh</button>
          <span data-role="sweep-status" class="num"></span>
        </div>
      </div>
      <div style="flex:0 0 auto;max-height:9em;overflow:auto;padding:4px 6px;font-size:12px;user-select:text">
        <div data-role="hint" style="color:var(--warning)"></div>
        <div data-role="info"></div>
      </div>`;
    const q = (selector) => el.querySelector(selector);
    wrap = q('[data-role="wrap"]');
    canvas = wrap.querySelector('canvas');
    ctx = canvas.getContext('2d');
    ui = { info: q('[data-role="info"]'), hint: q('[data-role="hint"]'), readout: q('[data-role="readout"]'),
           viewRow: q('[data-role="view-row"]'), viewSelect: q('[data-act="view"]'),
           layerBox: q('[data-role="layer-box"]'), layerSelect: q('[data-act="layer"]'),
           cutBox: q('[data-role="cut-box"]'), cutLabel: q('[data-role="cut-label"]'), cutInput: q('[data-act="cut"]'),
           cutUnit: q('[data-role="cut-unit"]'), sweepBox: q('[data-role="sweep"]'),
           sweepRows: q('[data-role="sweep-rows"]'), modelValues: q('[data-act="model-values"]'),
           buildMesh: q('[data-act="build-mesh"]'), sweepStatus: q('[data-role="sweep-status"]'),
           fieldStyle: q('[data-role="field-style"]'), log: q('[data-act="log"]'), low: q('[data-act="low"]'),
           high: q('[data-act="high"]'), limitsNote: q('[data-role="limits-note"]'), modes: [] };
    for (const [mode, label] of MODES) {
      const button = document.createElement('button');
      button.type = 'button'; button.textContent = label; button.dataset.mode = mode;
      button.addEventListener('click', () => setMode(mode));
      q('[data-role="modes"]').append(button);
      ui.modes.push(button);
    }
    q('[data-act="fit"]').addEventListener('click', () => { if (scene && scene.fit) { fitBox(scene.fit.box); draw(); scheduleDetail(); } });
    q('[data-act="axes"]').addEventListener('change', (event) => { showAxes = event.target.checked; resize(); });
    for (const input of [ui.log, ui.low, ui.high]) input.addEventListener('change', () => { if (field) loadField(); });
    ui.viewSelect.addEventListener('change', () => {
      choices.view = ui.viewSelect.value;
      if (choices.view !== 'xy') choices.lastSide = choices.view;
      loadScene();
    });
    ui.layerSelect.addEventListener('change', () => {
      const entry = scene && scene.view && scene.view.layers[Number(ui.layerSelect.value)];
      if (!entry) return;
      choices.layer = entry[1];
      loadScene();
    });
    ui.cutInput.addEventListener('change', () => {
      const cut = scene && scene.view && scene.view.cut;
      const value = Number(ui.cutInput.value);
      if (!cut || !Number.isFinite(value)) return;
      choices.cuts[cut.axis] = value * scene.scale;
      loadScene();
    });
    ui.modelValues.addEventListener('click', () => { choices.sweep = {}; loadScene(); });
    ui.buildMesh.addEventListener('click', buildMesh);
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', () => { pointer = null; });
    canvas.addEventListener('pointerleave', () => requestReadout(null));
    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('dblclick', () => { if (scene && scene.fit) { fitBox(scene.fit.box); draw(); scheduleDetail(); } });
    new ResizeObserver(resize).observe(wrap);
    syncControls();
    loadScene();   // the first state may have arrived before the mount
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
      // the active mesh and the node's view follow the selection (mesh_of_node, canvas_model.node_view)
      loadScene();
    }
  }

  function start() {
    if (!window.OS) throw new Error('canvas.js: window.OS is missing (app.js must load first)');
    OS.registerPanel('model', { title: 'Model', area: 'right', order: 0, mount, update });
    OS.on('theme', draw);
    // gui.canvas.show_field: a field shown by the Results panel switches to the field view
    OS.on('scene_field', () => { if (!el) return; field = null; choices.mode = 'field'; loadScene(); });
    OS.on('mesh_store', () => { if (el && choices.mode === 'mesh') scheduleReload(); });
    OS.on('issues', () => { if (el) scheduleReload(); });   // element counts / budgets move the estimates
    // the Results panel's shown field (results.js dispatches it): the canvas field view shows the same one
    window.addEventListener('os:field-shown', (event) => {
      OS.post('/api/scene/field', event.detail).then((reply) => {
        if (reply.available === false) OS.notice(reply.message);
        else if (reply.note) OS.notice(reply.note);
      }).catch((error) => OS.showError(`Model view field: ${error.message || error}`));
    });
  }

  start();   // index.html loads app.js (window.OS) first
})();
