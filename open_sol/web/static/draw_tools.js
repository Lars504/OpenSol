/* Shape tools of the model canvas: the CAD-style draw tools (app_state.canvas_draw_shapes over web/scene_draw.py:
   every shape, rounding, typed point and snap candidate is Python). This file keeps their state machine (the points
   clicked so far, arc marks, the typed-value box, the snap toggles), draws the overlay (preview from the server, the
   snap marker, the grid while grid snap is on, the live measurement) and builds the grouped palette buttons.
   canvas.js hands its pointer / key events over while a shape tool is current (OS.drawTools.handles) and attaches
   its drawing helpers (attach); app.js builds the Settings draw palette through paletteButtons / syncButton.
   Mirrored from Python (change both): snapPick = canvas_draw_shapes.snap_pick, gridStep = grid_step.
   Keys while a shape tool is current: Tab or a number key opens the typed-value box (Enter applies, Esc closes),
   Enter / double click finishes an open shape, A (polygon) makes the next edge an arc, Backspace drops the last
   point, Esc drops the shape (then the tool); Ctrl held: no snapping; Shift: free angle (lines) / clockwise (sector).
   OS API (added here): OS.drawTools {attach, handles, down, move, up, hover, leave, doubleClick, key, drawOverlay,
   cancel, paletteButtons, syncButton}. */
(function () {
  'use strict';

  const TYPED_UNITS = { length: null, angle: '°', count: '' };   // null: the canvas unit (scene.unit)
  const MARKER_PX = 5;               // snap marker half size
  const GRID_DOTS_MAX = 20000;       // grid dots drawn at most (else the grid is too fine to show)

  let host = null;                   // canvas.js helpers (attach)
  const D = {
    pts: [], exact: [], via: [],     // the points so far [m], each snapped / typed (exact) or not, arc through points
    arcNext: false,                  // the next click is an arc's through point (polygon 'A')
    cursor: null,                    // {point [m], exact, kind (snap code | null), grid}: the pointer, snapped
    free: false, control: false,     // Shift / Ctrl at the last pointer event
    pressAdded: false,               // the press added the first point (a drag's release adds the second)
    preview: null,                   // {polylines, valid, message, values} of the last preview reply
    previewBusy: false, previewAgain: false, previewToken: 0,
    snap: { key: null, points: null, kinds: null, loading: false },
    snapObjects: true, snapGrid: false,
    options: {},                     // tool name -> {option key: value [m | deg | count]} (this page's memory)
    groupChoice: {},                 // palette group -> the variant its button shows
    box: null,                       // the typed-value box element
    busy: false,                     // a draw request in flight
  };

  // ---------------------------------------------------------------- tool entries
  const entries = () => (host ? host.toolsReply() : null);
  const entryOf = (name) => {
    const reply = entries();
    return reply ? reply.tools.find((t) => t.name === name && t.shape) || null : null;
  };
  const current = () => (host ? entryOf(host.tool()) : null);
  const scene = () => host.scene();
  const scale = () => scene().scale;
  const unitOf = (field) => (field.unit === 'length' ? scene().unit : TYPED_UNITS[field.unit]);

  function reset() {
    D.pts = []; D.exact = []; D.via = []; D.arcNext = false; D.pressAdded = false;
    D.preview = null; D.previewToken += 1;
    closeBox();
  }

  // ---------------------------------------------------------------- snapping (canvas_draw_shapes mirror)
  function metresPerPixel() {
    const { px, py } = host.pixelSize();
    return Math.max(px, py);
  }

  function gridStep(mpp) {
    const wanted = entries().snap.grid_min_px * mpp, exponent = Math.floor(Math.log10(wanted));
    for (const mantissa of [1, 2, 5, 10]) {
      const step = mantissa * Math.pow(10, exponent);
      if (step >= wanted * (1 - 1e-12)) return step;
    }
    throw new Error('gridStep: unreachable');
  }

  function snapPick(world, mpp) {
    // the server's candidates of the view plus the shape's own points so far (vertices: its first one closes it)
    const settings = entries().snap;
    if (D.snapObjects && !D.control) {
      const points = D.snap.points || [], kinds = D.snap.kinds || [], kindCount = settings.kinds.length;
      let best = null, bestScore = Infinity, bestDistance = Infinity;
      const consider = (x, y, kind) => {
        const distance = Math.hypot(x - world[0], y - world[1]) / mpp;
        const score = distance + 0.5 * kind / kindCount;
        if (score < bestScore) { bestScore = score; best = { point: [x, y], kind }; bestDistance = distance; }
      };
      for (let i = 0; i < kinds.length; i++) consider(points[2 * i], points[2 * i + 1], kinds[i]);
      D.pts.forEach(([x, y], k) => { if (!D.via[k]) consider(x, y, 0); });
      if (best && bestDistance <= settings.radius_px) return { ...best, exact: true, grid: false };
    }
    if (D.snapGrid && !D.control) {
      const step = gridStep(mpp);
      return { point: [Math.round(world[0] / step) * step, Math.round(world[1] / step) * step], exact: false,
               kind: null, grid: true };
    }
    return { point: [world[0], world[1]], exact: false, kind: null, grid: false };
  }

  async function loadSnaps() {
    // the shown view's candidates (GET /api/scene/snap_points), again when the model / view / layer changes
    const s = scene();
    if (!s || !s.valid) return;
    const query = host.viewQuery();
    const key = `${s.generation}|${s.revision}|${query}`;
    if (D.snap.key === key || D.snap.loading) return;
    D.snap.loading = true;
    try {
      const reply = await OS.api('/api/scene/snap_points' + query);
      const points = reply.points ? await host.fetchArray(reply.points) : null;
      const kinds = reply.kinds ? await host.fetchArray(reply.kinds) : null;
      D.snap = { key, points, kinds, loading: false, failures: 0 };
    } catch (error) {
      // an array evicted before it was read (a busy store) is read again on the next move; a lasting failure is
      // reported once and this view snaps to nothing
      const failures = (D.snap.failedKey === key ? D.snap.failures : 0) + 1;
      D.snap = { key: failures >= 3 ? key : null, points: null, kinds: null, loading: false, failures, failedKey: key };
      if (failures >= 3) OS.showError(`Snap points: ${error.message || error}`);
      return;
    }
    if (D.snap.key === key && host.scene() && `${host.scene().generation}|${host.scene().revision}|${host.viewQuery()}` !== key) {
      loadSnaps();   // the view moved on meanwhile
    }
  }

  function pointerAt(world, event) {
    D.free = !!event.shiftKey;
    D.control = !!(event.ctrlKey || event.metaKey);
    loadSnaps();
    D.cursor = snapPick(world, metresPerPixel());
    return D.cursor;
  }

  // ---------------------------------------------------------------- points, preview, commit
  function complete(tool) {
    return tool.input !== 'open' && D.pts.length >= tool.points;
  }

  function addPoint(point, exact) {
    const tool = current();
    if (!tool) return;
    if (tool.input === 'open' && D.pts.length >= tool.points && tool.name !== 'polyline' && !D.arcNext
        && point[0] === D.pts[0][0] && point[1] === D.pts[0][1]) {
      commit();   // a click on the first corner (snapped) closes the shape
      return;
    }
    const through = tool.arcs && D.arcNext && D.pts.length > 0;
    D.pts.push([point[0], point[1]]);
    D.exact.push(!!exact);
    D.via.push(through);
    D.arcNext = false;
    showPrompt();
    if (complete(tool)) commit();
    else requestPreview();
    host.draw();
  }

  function shapeBody(withCursor) {
    const tool = current();
    const points = D.pts.slice(), exact = D.exact.slice(), via = D.via.slice();
    if (withCursor && D.cursor && !complete(tool)) {
      points.push(D.cursor.point.slice()); exact.push(D.cursor.exact); via.push(false);
    }
    return { tool: tool.name, points, exact, via, options: { ...(D.options[tool.name] || {}) }, ...host.pixelSize(),
             free: D.free };
  }

  async function requestPreview() {
    // one preview in flight, the latest pointer next (canvas_draw_shapes.drawing on the server)
    const tool = current();
    if (!tool || !D.pts.length) { D.preview = null; return; }
    if (D.previewBusy) { D.previewAgain = true; return; }
    D.previewBusy = true;
    const token = D.previewToken;
    try {
      const reply = await OS.post('/api/scene/shape_preview' + host.viewQuery(), { ...shapeBody(true), closing: false });
      if (token !== D.previewToken) return;
      D.preview = reply;
      if (!reply.valid && reply.message) host.setHint(reply.message); else showPrompt();
      if (D.box) fillPlaceholders();
      host.draw();
    } catch (error) {
      OS.showError(`Draw: ${error.message || error}`);
    } finally {
      D.previewBusy = false;
      if (D.previewAgain) { D.previewAgain = false; requestPreview(); }
    }
  }

  async function commit() {
    // add the shape (the clicks only, no pointer; one undoable edit); back to the Select tool as the Qt canvas does,
    // the new object selected (its settings show: heights, sheet type)
    const tool = current();
    if (!tool || D.busy) return;
    const body = shapeBody(false);
    D.busy = true;
    try {
      const reply = await OS.post('/api/scene/shape_draw' + host.viewQuery(), body);
      if (reply.ok) {
        reset();
        host.setHint('');
        host.setTool('select');
      } else {
        host.setHint(reply.error || '');
        if (tool.input !== 'open') reset();   // a fixed-count shape starts again; an open one keeps its points
      }
    } catch (error) {
      OS.showError(`Draw: ${error.message || error}`);
    } finally {
      D.busy = false;
      host.draw();
    }
  }

  function finish() {
    const tool = current();
    if (!tool || tool.input !== 'open' || !D.pts.length) return false;
    commit();
    return true;
  }

  function showPrompt() {
    const tool = current();
    if (!tool) return;
    const n = D.pts.length;
    let text = '';
    if (D.arcNext) text = `${tool.label}: click a point on the arc, then its end.`;
    else if (tool.input === 'open' && n >= 1) text = `${tool.label}: next corner; Enter or double click finishes`
      + (tool.arcs ? ', A: arc edge' : '') + ', Backspace: undo the last corner.';
    host.setHint(text);
  }

  // ---------------------------------------------------------------- pointer (canvas.js hands them over)
  function down(world, event) {
    const s = scene();
    if (!s || !s.valid) return;
    if (!s.draw_allowed) { host.setHint(s.edit_hint); return; }
    const snapped = pointerAt(world, event);
    D.pressAdded = false;
    if (!D.pts.length) {
      D.pressAdded = true;
      addPoint(snapped.point, snapped.exact);
    }
  }

  function move(world, event) {
    pointerAt(world, event);
    if (D.pts.length) requestPreview();
    host.draw();
  }

  function up(world, event, dragged, clicks) {
    const tool = current();
    if (!tool) return;
    const snapped = pointerAt(world, event);
    if (D.pressAdded) {
      D.pressAdded = false;
      if (dragged && D.pts.length) addPoint(snapped.point, snapped.exact);   // a drag's release: the next point
      return;
    }
    if (clicks >= 2) return;   // the second click of a double click: dblclick finishes
    if (scene() && scene().draw_allowed) addPoint(snapped.point, snapped.exact);
  }

  function hover(world, event) {
    pointerAt(world, event);
    if (D.pts.length) requestPreview();
    host.draw();
  }

  function leave() {
    if (!D.cursor) return;
    D.cursor = null;
    if (host) host.draw();
  }

  function doubleClick() { finish(); }

  function key(event) {
    const tool = current();
    if (!tool) return false;
    if (event.key === 'Escape') {
      if (D.pts.length) { reset(); host.setHint(''); host.draw(); } else host.setTool('select');
      event.preventDefault();
      return true;
    }
    if (event.key === 'Enter') { if (finish()) event.preventDefault(); return true; }
    if (event.key === 'Backspace' && D.pts.length) {
      D.pts.pop(); D.exact.pop(); D.via.pop(); D.arcNext = false;
      showPrompt(); requestPreview(); host.draw();
      event.preventDefault();
      return true;
    }
    if ((event.key === 'a' || event.key === 'A') && tool.arcs && D.pts.length && !event.ctrlKey && !event.metaKey) {
      D.arcNext = !D.arcNext && !D.via[D.via.length - 1];
      showPrompt();
      event.preventDefault();
      return true;
    }
    if (event.key === 'Control' || event.key === 'Meta') { D.control = true; return false; }
    if (event.key === 'Tab' || (/^[0-9.\-]$/.test(event.key) && !event.ctrlKey && !event.metaKey && !event.altKey)) {
      openBox(event.key === 'Tab' ? '' : event.key);
      event.preventDefault();
      return true;
    }
    return false;
  }

  function cancel() {
    reset();
    D.cursor = null;
  }

  // ---------------------------------------------------------------- typed-value box
  function stageFields(tool) {
    // the typed fields of the next point: x / y first, then the tool's stage (open tools repeat their last stage)
    return tool.stages[Math.min(D.pts.length, tool.stages.length - 1)] || [];
  }

  function displayValue(field, metres) {
    if (metres == null || !Number.isFinite(metres)) return '';
    const value = field.unit === 'length' ? metres / scale() : metres;
    return String(Number(value.toPrecision(6)));
  }

  function openBox(firstText) {
    const tool = current();
    if (!tool || !scene() || !scene().valid) return;
    if (complete(tool)) return;
    closeBox();
    const fields = stageFields(tool);
    const options = tool.options || [];
    const box = document.createElement('form');
    box.className = 'typed-box';
    box.setAttribute('aria-label', `${tool.label}: type values`);
    const title = document.createElement('div');
    title.className = 'typed-title';
    title.textContent = D.pts.length ? `${tool.label}: point ${D.pts.length + 1}` : `${tool.label}: first point`;
    box.append(title);
    const inputs = [];
    const row = (field, kind) => {
      const label = document.createElement('label');
      label.title = field.tip || '';
      const input = document.createElement('input');
      input.type = 'text'; input.inputMode = 'decimal'; input.size = 9;
      input.dataset.key = field.key; input.dataset.kind = kind;
      if (kind === 'option') {
        const stored = (D.options[tool.name] || {})[field.key];
        input.value = stored != null ? displayValue(field, stored) : '';
        input.placeholder = field.default != null ? String(field.default) : 'auto';
      }
      const unit = unitOf(field);
      label.append(`${field.label} `, input, unit ? ` ${unit}` : '');
      inputs.push({ input, field, kind });
      return label;
    };
    for (const field of fields) box.append(row(field, 'stage'));
    if (options.length) {
      const note = document.createElement('div');
      note.className = 'typed-note';
      note.textContent = 'Options (kept for this tool):';
      box.append(note);
      for (const field of options) box.append(row(field, 'option'));
    }
    const hint = document.createElement('div');
    hint.className = 'typed-note';
    hint.textContent = 'Empty: follow the pointer. Enter applies, Esc closes.';
    const error = document.createElement('div');
    error.className = 'typed-error';
    box.append(hint, error);
    host.area().append(box);
    D.box = { el: box, inputs, error };
    placeBox();
    fillPlaceholders();
    for (const { input, kind } of inputs) {
      if (kind === 'option') {
        input.addEventListener('change', () => {
          try { readOptions(true); D.box.error.textContent = ''; } catch (error) { D.box.error.textContent = error.message; }
          requestPreview();
        });
      }
    }
    box.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); closeBox(); host.focus(); }
    });
    box.addEventListener('submit', (event) => { event.preventDefault(); applyBox(); });
    const submit = document.createElement('button');   // Enter submits the form
    submit.type = 'submit'; submit.hidden = true;
    box.append(submit);
    const first = inputs[0];
    if (first) {
      first.input.focus();
      if (firstText) first.input.value = firstText;
    }
  }

  function placeBox() {
    if (!D.box) return;
    const area = host.area(), at = D.cursor ? host.toScreen(D.cursor.point[0], D.cursor.point[1]) : [20, 20];
    const width = D.box.el.offsetWidth || 220, height = D.box.el.offsetHeight || 120;
    const left = Math.min(Math.max(4, at[0] + 16), Math.max(4, area.clientWidth - width - 4));
    const top = Math.min(Math.max(4, at[1] + 16), Math.max(4, area.clientHeight - height - 4));
    D.box.el.style.left = `${left}px`; D.box.el.style.top = `${top}px`;
  }

  function fillPlaceholders() {
    // the pointer's values as the placeholders of the stage fields (x / y of the first point, else the preview's)
    if (!D.box) return;
    const values = D.pts.length ? (D.preview && D.preview.values) || {} :
      (D.cursor ? { x: D.cursor.point[0], y: D.cursor.point[1] } : {});
    for (const { input, field, kind } of D.box.inputs) {
      if (kind === 'stage') input.placeholder = displayValue(field, values[field.key]);
    }
  }

  function parseField(field, text) {
    const value = Number(text.trim());
    if (!Number.isFinite(value)) throw new Error(`${field.label}: '${text}' is not a number`);
    if (field.unit === 'count' && !Number.isInteger(value)) throw new Error(`${field.label} must be a whole number`);
    return field.unit === 'length' ? value * scale() : value;
  }

  function readOptions(store) {
    const tool = current();
    const options = { ...(D.options[tool.name] || {}) };
    for (const { input, field, kind } of D.box.inputs) {
      if (kind !== 'option') continue;
      if (input.value.trim() === '') delete options[field.key];
      else options[field.key] = parseField(field, input.value);
    }
    if (store) D.options[tool.name] = options;
    return options;
  }

  async function applyBox() {
    const tool = current();
    if (!tool || !D.box) return;
    const box = D.box;
    const values = {};
    try {
      readOptions(true);
      for (const { input, field, kind } of box.inputs) {
        if (kind === 'stage' && input.value.trim() !== '') values[field.key] = parseField(field, input.value);
      }
    } catch (error) {
      box.error.textContent = error.message;
      return;
    }
    if (!Object.keys(values).length) { closeBox(); host.focus(); requestPreview(); host.draw(); return; }
    try {
      const reply = await OS.post('/api/scene/shape_point', {
        tool: tool.name, points: D.pts, values, cursor: D.cursor ? D.cursor.point : null });
      if (D.box !== box) return;
      closeBox();
      host.focus();
      D.cursor = { point: reply.point, exact: true, kind: null, grid: false };
      addPoint(reply.point, true);
    } catch (error) {
      if (D.box === box) box.error.textContent = error.message || String(error);
    }
  }

  function closeBox() {
    if (D.box) { D.box.el.remove(); D.box = null; }
  }

  // ---------------------------------------------------------------- overlay
  function drawOverlay() {
    const tool = current();
    if (!tool || !host) return;
    const s = scene(), ctx = host.context(), color = s.edit_colors.draw, snapColor = s.edit_colors.roi;
    if (D.snapGrid && D.cursor) drawGrid(ctx);
    if (D.preview && D.pts.length) {
      for (const line of D.preview.polylines || []) {
        host.strokePoints(line, color, 2, D.preview.valid ? [7, 4] : [2, 4]);
      }
    }
    D.pts.forEach(([x, y], k) => host.drawSymbol(x, y, D.via[k] ? 'diamond' : 'circle', 3, color, null, 0));
    const c = D.cursor;
    if (!c) return;
    const [sx, sy] = host.toScreen(c.point[0], c.point[1]);
    ctx.save();
    ctx.strokeStyle = snapColor; ctx.lineWidth = 1.5;
    ctx.beginPath();
    if (c.kind === 0) ctx.rect(sx - MARKER_PX, sy - MARKER_PX, 2 * MARKER_PX, 2 * MARKER_PX);          // vertex
    else if (c.kind === 1) {                                                                            // centre
      ctx.arc(sx, sy, MARKER_PX, 0, 2 * Math.PI);
      ctx.moveTo(sx - MARKER_PX - 3, sy); ctx.lineTo(sx + MARKER_PX + 3, sy);
      ctx.moveTo(sx, sy - MARKER_PX - 3); ctx.lineTo(sx, sy + MARKER_PX + 3);
    } else if (c.kind === 2) {                                                                          // midpoint
      ctx.moveTo(sx, sy - MARKER_PX); ctx.lineTo(sx + MARKER_PX, sy + MARKER_PX); ctx.lineTo(sx - MARKER_PX, sy + MARKER_PX);
      ctx.closePath();
    } else if (c.kind === 3) {                                                                          // domain
      ctx.rect(sx - MARKER_PX, sy - MARKER_PX, 2 * MARKER_PX, 2 * MARKER_PX);
      ctx.moveTo(sx - MARKER_PX, sy - MARKER_PX); ctx.lineTo(sx + MARKER_PX, sy + MARKER_PX);
      ctx.moveTo(sx + MARKER_PX, sy - MARKER_PX); ctx.lineTo(sx - MARKER_PX, sy + MARKER_PX);
    } else if (c.grid) {
      ctx.moveTo(sx - MARKER_PX, sy); ctx.lineTo(sx + MARKER_PX, sy);
      ctx.moveTo(sx, sy - MARKER_PX); ctx.lineTo(sx, sy + MARKER_PX);
    }
    ctx.stroke();
    const text = measurement();
    if (text) {
      ctx.font = '12px system-ui, sans-serif'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      const width = ctx.measureText(text).width;
      ctx.fillStyle = 'rgba(255,255,255,0.85)'; ctx.fillRect(sx + 12, sy + 10, width + 6, 16);
      ctx.fillStyle = '#1a1d24'; ctx.fillText(text, sx + 15, sy + 12);
    }
    ctx.restore();
  }

  function measurement() {
    // the live values of the shape under the pointer (the preview's, in the canvas unit / degrees)
    const tool = current();
    if (!D.pts.length) {
      return D.cursor ? `${fmt(D.cursor.point[0] / scale())}, ${fmt(D.cursor.point[1] / scale())} ${scene().unit}` : '';
    }
    const values = (D.preview && D.preview.values) || {};
    const fields = stageFields(tool);
    return fields.filter((field) => values[field.key] != null)
      .map((field) => `${field.label} ${fmt(field.unit === 'length' ? values[field.key] / scale() : values[field.key])}`
        + (unitOf(field) ? ` ${unitOf(field)}` : '')).join(' · ');
  }

  function fmt(value) { return Number.isFinite(value) ? String(Number(value.toPrecision(4))) : ''; }

  function drawGrid(ctx) {
    const rect = host.plotRect(), mpp = metresPerPixel(), step = gridStep(mpp);
    const [x0, y1] = host.toWorld(rect.x, rect.y), [x1, y0] = host.toWorld(rect.x + rect.w, rect.y + rect.h);
    const i0 = Math.ceil(x0 / step), i1 = Math.floor(x1 / step), j0 = Math.ceil(y0 / step), j1 = Math.floor(y1 / step);
    if ((i1 - i0 + 1) * (j1 - j0 + 1) > GRID_DOTS_MAX) return;
    ctx.save();
    ctx.fillStyle = 'rgba(120,128,140,0.55)';
    for (let i = i0; i <= i1; i++) {
      for (let j = j0; j <= j1; j++) {
        const [sx, sy] = host.toScreen(i * step, j * step);
        ctx.fillRect(sx - 0.75, sy - 0.75, 1.5, 1.5);
      }
    }
    ctx.restore();
  }

  // ---------------------------------------------------------------- palette (app.js renderDrawTools)
  const SNAP_TOGGLES = [
    { toggle: 'objects', icon: 'snap', label: 'Snap to objects',
      tip: 'Snap to objects: drawn points jump to corners, centres and edge midpoints near the pointer (a marker '
           + 'shows which). Hold Ctrl to place one point freely.' },
    { toggle: 'grid', icon: 'grid', label: 'Snap to grid',
      tip: 'Snap to grid: drawn points jump to a grid of round numbers that follows the zoom (dots on the canvas). '
           + 'Object snaps win when both are on.' }];

  function paletteButtons(tools, pick) {
    // one button per palette group (its variants in a menu: right click, or a click on the chosen tool), one per
    // ungrouped tool, then the snap toggles
    const buttons = [], groups = new Map();
    for (const t of tools) {
      if (!t.group) { buttons.push(toolButton(t, pick)); continue; }
      if (!groups.has(t.group)) { groups.set(t.group, []); buttons.push({ group: t.group }); }
      groups.get(t.group).push(t);
    }
    const made = buttons.map((b) => (b.group ? groupButton(groups.get(b.group), pick) : b));
    const rule = document.createElement('div');
    rule.className = 'palette-rule';
    made.push(rule);
    for (const spec of SNAP_TOGGLES) made.push(toggleButton(spec));
    return made;
  }

  function toolButton(t, pick) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'icon-only'; b.textContent = t.label;
    b.setAttribute('aria-label', t.label); b.title = t.tip || t.label;
    b.dataset.tool = t.name; b.dataset.icon = t.name;
    b.addEventListener('click', () => pick(t.name));
    return b;
  }

  function groupButton(variants, pick) {
    // the group's chosen variant; a click on it while it is the current tool, or a right click, lists the variants
    const group = variants[0].group;
    const shown = variants.find((t) => t.name === D.groupChoice[group]) || variants[0];
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'icon-only';
    b.dataset.group = group;
    b._variants = variants;
    setShown(b, shown);
    if (variants.length > 1) b.classList.add('has-variants');
    b.addEventListener('click', () => {
      if (variants.length > 1 && OS.canvasTool() === b.dataset.tool) {
        const box = b.getBoundingClientRect();
        menuFor(b, variants, pick, box.right, box.top);
        return;
      }
      pick(b.dataset.tool);
    });
    b.addEventListener('contextmenu', (event) => {
      event.preventDefault();
      if (variants.length > 1) menuFor(b, variants, pick, event.clientX, event.clientY);
    });
    return b;
  }

  function menuFor(button, variants, pick, x, y) {
    const group = variants[0].group;
    OS.menu(variants.map((t) => ({
      label: t.label, enabled: true, checked: t.name === button.dataset.tool, reason: t.tip,
      run: () => { D.groupChoice[group] = t.name; setShown(button, t); pick(t.name); } })), x, y, button);
  }

  function groupTitle(t, variants) {
    return variants.length > 1 ? `${t.tip || t.label}\n\n${variants[0].group_label}: right-click (or click again) `
      + `for ${variants.filter((v) => v !== t).map((v) => v.label.toLowerCase()).join(', ')}.` : (t.tip || t.label);
  }

  function setShown(button, t) {
    button.dataset.tool = t.name; button.dataset.icon = t.name;
    button.textContent = t.label; button.setAttribute('aria-label', t.label);
    button.title = groupTitle(t, button._variants || [t]);
  }

  function toggleButton(spec) {
    const b = document.createElement('button');
    b.type = 'button'; b.className = 'icon-only toggle'; b.textContent = spec.label;
    b.setAttribute('aria-label', spec.label); b.title = spec.tip;
    b.dataset.icon = spec.icon; b.dataset.toggle = spec.toggle;
    b.addEventListener('click', () => {
      if (spec.toggle === 'objects') D.snapObjects = !D.snapObjects; else D.snapGrid = !D.snapGrid;
      syncButton(b, OS.canvasTool());
      if (host) host.draw();
    });
    return b;
  }

  function syncButton(b, tool) {
    // pressed state of a palette element (tool, group or snap toggle); a group shows the current tool's variant
    if (b.dataset.toggle) {
      b.setAttribute('aria-pressed', String(b.dataset.toggle === 'objects' ? D.snapObjects : D.snapGrid));
      return;
    }
    if (!b.dataset.tool) return;
    if (b._variants) {
      const chosen = b._variants.find((t) => t.name === tool);
      if (chosen && b.dataset.tool !== tool) { D.groupChoice[chosen.group] = tool; setShown(b, chosen); }
    }
    b.setAttribute('aria-pressed', String(b.dataset.tool === tool));
  }

  // ---------------------------------------------------------------- start
  OS.drawTools = {
    attach: (helpers) => { host = helpers; },
    handles: (name) => !!entryOf(name),
    down, move, up, hover, leave, doubleClick, key, drawOverlay, cancel, paletteButtons, syncButton,
  };
})();
