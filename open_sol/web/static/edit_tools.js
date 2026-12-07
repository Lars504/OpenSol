/* Canvas edits of existing geometry (app_state.canvas_transform through web.scene_transform): the Edit palette under
   the draw tools (icon buttons; a group opens a menu), the selection's right-click menu, keyboard shortcuts, typed-value
   dialogs, drags on the canvas (the selection moves; the round handle above it turns it; the frame handles scale it: a
   preview follows the pointer, one undoable edit on release) and the properties readout under the canvas.
   canvas.js hands over while the Select tool is current in the geometry view: presses after the ROI handles and before
   the ROI body (press), the drag and release, keys (key), still right clicks (contextMenu), the overlay and the cursor;
   app.js shows OS.editTools.palette under the draw tools. A refused edit shows the server's reason (canvas hint and a
   notice). The clipboard lives in this page: Ctrl+C / Ctrl+V copy between models opened in this window.
   OS API (added here): OS.editTools {attach, palette, press, drag, release, cancel, key, contextMenu, drawOverlay,
   cursor, refresh} */
(function () {
  'use strict';
  const GRIP_PX = 7, HANDLE_PX = 4, ROTATE_ARM_PX = 26, SNAP_DEG = 15, MIN_FACTOR = 1e-3;
  const ARROWS = { ArrowLeft: 'left', ArrowRight: 'right', ArrowUp: 'up', ArrowDown: 'down' };
  const E = {
    host: null,          // canvas.js functions (attach)
    info: null,          // the last /api/scene/edit_info reply for infoKey
    infoKey: '', loading: '',
    clipboard: null,     // canvas_transform's copy reply
    drag: null,          // {kind: 'move' | 'rotate' | 'scale', start, affine, ...} while a drag is under way
    hover: null,         // the pointer's world point over the plot (Ctrl+V pastes there)
    nudge: { busy: false, queued: null },
    paletteKey: '', readout: null,
  };

  function make(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else if (key === 'dataset') Object.assign(node.dataset, value);
      else node.setAttribute(key, value === true ? '' : value);
    }
    for (const child of children.flat()) if (child != null && child !== false) node.append(child);
    return node;
  }

  const palette = make('div', { class: 'palette edit', role: 'toolbar', 'aria-label': 'Edit the selection',
                                'aria-orientation': 'vertical', hidden: true });

  // ---------------------------------------------------------------- server
  function wantedKey() {
    const host = E.host, scene = host && host.scene();
    if (!scene || !scene.valid || scene.mode !== 'geometry') return '';
    const state = OS.state;
    return `${scene.revision}|${host.viewQuery()}|${JSON.stringify(state && state.selected)}|`
      + `${JSON.stringify(state && state.geometry_group)}`;
  }

  function refresh() {
    const key = wantedKey();
    if (!key) {
      if (E.info) { E.info = null; E.infoKey = ''; render(); }
      return;
    }
    if (key === E.infoKey || key === E.loading) return;
    E.loading = key;
    const pixel = E.host.pixelSize();
    OS.api('/api/scene/edit_info' + E.host.viewQuery({ px: pixel.px, py: pixel.py })).then((info) => {
      if (E.loading !== key) return;
      E.loading = '';
      E.infoKey = key;
      E.info = info.available ? info : null;
      render();
      E.host.draw();
    }).catch((error) => {
      if (E.loading === key) E.loading = '';
      E.infoKey = key;   // not retried until the scene or the selection changes
      E.info = null;
      render();
      OS.showError(`Edit tools: ${error.message || error}`);
    });
  }

  const ops = () => (E.info ? E.info.ops : {});
  const selected = () => (E.info ? E.info.tops : []);

  async function post(op, values, extra) {
    const host = E.host;
    const pixel = host.pixelSize();
    const body = Object.assign({ op, values: values || {}, px: pixel.px, py: pixel.py }, extra || {});
    if (op === 'paste') body.clipboard = E.clipboard;
    let reply;
    try { reply = await OS.post('/api/scene/edit' + host.viewQuery(), body); }
    catch (error) { OS.showError(`Edit: ${error.message || error}`); return null; }
    if (!reply.ok) { host.setHint(reply.error); return reply; }   // the server broadcast it as a notice too
    host.setHint('');
    if (reply.clipboard) E.clipboard = reply.clipboard;
    if (reply.note && op !== 'nudge') OS.notice(reply.note);   // key repeats would flood the messages
    return reply;
  }

  // ---------------------------------------------------------------- running an operation
  function run(name, at) {
    const op = ops()[name];
    if (!op && name !== 'paste') return;
    if (name === 'paste') {
      if (!E.clipboard) { E.host.setHint('The clipboard is empty: copy objects first (Ctrl+C).'); return; }
      const point = at || E.hover;
      post('paste', point ? { x: point[0], y: point[1] } : {});
      return;
    }
    if (op.reason) { E.host.setHint(`${op.label.replace('…', '')}: ${op.reason}`); return; }
    if (op.fields.length) { openDialog(name, op); return; }
    post(name, {});
  }

  function fieldUnit(field) {
    if (field.kind === 'length') return E.info.unit;
    if (field.kind === 'angle') return '°';
    return '';
  }

  function shownValue(field, value) {
    if (value == null) return '';
    const shown = field.kind === 'length' ? value / E.info.scale : value;
    return String(Number(shown.toPrecision(10)));
  }

  function openDialog(name, op) {
    if (!OS.modal) throw new Error('edit_tools.js: app.js exposes no OS.modal');
    const inputs = {};
    const err = make('div', { class: 'err', hidden: true });
    const grid = make('div', { class: 'grid' });
    for (const field of op.fields) {
      const input = make('input', { type: 'text', title: field.tip || null });
      input.value = shownValue(field, field.value);
      input.addEventListener('keydown', (event) => { if (event.key === 'Enter') submit(); });
      inputs[field.key] = input;
      const unit = fieldUnit(field);
      grid.append(make('label', { text: field.label, title: field.tip || null }),
                  make('div', { class: 'field row', title: field.tip || null }, input,
                       unit ? make('span', { text: unit }) : null));
    }
    const ok = make('button', { class: 'primary', text: 'Apply' });
    let busy = false;
    const submit = async () => {
      if (busy) return;
      const values = {};
      for (const field of op.fields) {
        const text = inputs[field.key].value.trim();
        if (text === '') continue;
        const number = Number(text);
        if (!Number.isFinite(number)) { err.textContent = `${field.label}: enter a number`; err.hidden = false; return; }
        values[field.key] = field.kind === 'length' ? number * E.info.scale : number;
      }
      busy = true;
      ok.disabled = true;
      const reply = await post(name, values);
      busy = false;
      ok.disabled = false;
      if (reply && !reply.ok) { err.textContent = reply.error; err.hidden = false; return; }   // fix and retry
      dialog.close();
    };
    ok.addEventListener('click', submit);
    const dialog = OS.modal([
      make('header', {}, make('span', { text: op.label.replace('…', '') })),
      make('div', { class: 'form' }, make('p', { class: 'intro', text: op.tip }), grid), err,
      make('footer', {}, make('span', { class: 'grow' }),
           make('button', { text: 'Cancel', onclick: () => dialog.close() }), ok)], null);
    const first = inputs[op.fields[0].key];
    first.focus();
    first.select();
  }

  // ---------------------------------------------------------------- palette and menus
  const keyText = (op) => (op.key_text ? ` (${op.key_text})` : '');

  function menuEntries(entries, at) {
    const out = [];
    for (const entry of entries) {
      if (entry === null) { out.push({ separator: true }); continue; }
      if (entry.entries) { out.push({ label: entry.label, children: menuEntries(entry.entries, at) }); continue; }
      const op = ops()[entry.op];
      if (!op) continue;
      const enabled = entry.op === 'paste' ? !!E.clipboard : !op.reason;
      const reason = entry.op === 'paste' && !E.clipboard ? 'The clipboard is empty: copy objects first.' : op.reason;
      out.push({ label: op.label, key: op.key_text || '', enabled, reason: reason || op.tip,
                 run: () => run(entry.op, at) });
    }
    return out;
  }

  function render() {
    const info = E.info;
    const shown = !!info && info.tops.length > 0;
    palette.hidden = !shown;
    if (E.readout) {
      E.readout.hidden = !shown;
      E.readout.replaceChildren(...(shown ? info.readout.map((line) => make('div', { text: line })) : []));
    }
    if (!shown) return;
    const key = JSON.stringify(info.palette);
    if (E.paletteKey !== key) {
      E.paletteKey = key;
      palette.replaceChildren(...info.palette.map((entry) => {
        if (entry === null) return make('div', { class: 'palette-rule' });
        if (entry.entries) {
          const button = make('button', { class: 'icon-only has-variants', text: entry.label, 'aria-label': entry.label,
                                          title: entry.label, dataset: { icon: entry.icon, group: entry.label } });
          button.addEventListener('click', () => {
            if (OS.menuShownBy(button)) return;   // a second press closes it (app.js)
            const rect = button.getBoundingClientRect();
            OS.menu(menuEntries(entry.entries, null), rect.left, rect.bottom, button);
          });
          return button;
        }
        return make('button', { class: 'icon-only', text: entry.op, dataset: { icon: '', op: entry.op },
                                onclick: () => run(entry.op, null) });
      }));
    }
    for (const button of palette.querySelectorAll('button[data-op]')) {   // labels / states follow the selection
      const op = ops()[button.dataset.op];
      if (!op) { button.hidden = true; continue; }
      button.hidden = false;
      button.dataset.icon = op.icon;
      button.textContent = op.label;
      button.setAttribute('aria-label', op.label);
      button.title = `${op.label.replace('…', '')}${keyText(op)}${op.reason ? `\n\n${op.reason}` : ''}`;
      button.setAttribute('aria-disabled', op.reason ? 'true' : 'false');
      button.classList.toggle('off', !!op.reason);
    }
  }

  function contextMenu(event, world) {
    if (!usable()) return false;
    const info = E.info;
    if (!info) return false;
    OS.menu(menuEntries(info.menu, world), event.clientX, event.clientY, null);
    return true;
  }

  // ---------------------------------------------------------------- keys
  function key(event) {
    if (!usable() || event.altKey) return false;
    const control = event.ctrlKey || event.metaKey;
    const direction = ARROWS[event.key];
    if (direction && !control) {
      if (!selected().length) return false;
      event.preventDefault();
      nudge(direction, event.shiftKey);
      return true;
    }
    if (event.repeat) return false;
    const letter = event.key.length === 1 ? event.key.toLowerCase() : event.key;
    for (const [name, op] of Object.entries(ops())) {
      for (const shortcut of op.keys) {
        if (shortcut.key === letter && shortcut.ctrl === control && shortcut.shift === event.shiftKey
            && name !== 'delete') {   // Del stays canvas.js' (the tree's Delete node)
          event.preventDefault();
          run(name, null);
          return true;
        }
      }
    }
    if (control && letter === 'v' && E.clipboard) {   // paste works before edit_info arrived
      event.preventDefault();
      run('paste', null);
      return true;
    }
    return false;
  }

  function nudge(direction, large) {
    const state = E.nudge;
    if (state.busy) {   // key repeats while a request is out: one request with their count
      if (state.queued && state.queued.direction === direction && state.queued.large === large) state.queued.steps += 1;
      else state.queued = { direction, large, steps: 1 };
      return;
    }
    sendNudge({ direction, large, steps: 1 });
  }

  function sendNudge({ direction, large, steps }) {
    const state = E.nudge;
    state.busy = true;
    post('nudge', { direction, large, steps }).finally(() => {
      state.busy = false;
      const next = state.queued;
      state.queued = null;
      if (next) sendNudge(next);
    });
  }

  // ---------------------------------------------------------------- canvas geometry
  const usable = () => {
    const host = E.host, scene = host && host.scene();
    return !!(host && scene && scene.valid && scene.mode === 'geometry' && host.tool() === 'select');
  };
  const planeEdits = () => usable() && E.info && E.info.view === 'xy' && E.info.box && E.info.tops.length;

  function frame() {
    // screen corners of the selection box and the handles: 8 scale handles (unless the object's own ROI handles
    // show) and the rotate handle above the top edge
    const [x0, y0, x1, y1] = E.info.box;
    const host = E.host;
    const [sx0, sy1] = host.toScreen(x0, y0), [sx1, sy0] = host.toScreen(x1, y1);   // sy0: top on screen
    const handles = [];
    if (!host.roiActive()) {
      const xs = [[x0, sx0], [0.5 * (x0 + x1), 0.5 * (sx0 + sx1)], [x1, sx1]];
      const ys = [[y0, sy1], [0.5 * (y0 + y1), 0.5 * (sy0 + sy1)], [y1, sy0]];
      for (let i = 0; i < 3; i++) {
        for (let j = 0; j < 3; j++) {
          if (i === 1 && j === 1) continue;
          if ((i === 1 && Math.abs(sx1 - sx0) < 4 * GRIP_PX) || (j === 1 && Math.abs(sy1 - sy0) < 4 * GRIP_PX)) continue;
          handles.push({ ix: i, iy: j, world: [xs[i][0], ys[j][0]], screen: [xs[i][1], ys[j][1]] });
        }
      }
    }
    const top = [0.5 * (sx0 + sx1), Math.min(sy0, sy1)];
    return { handles, rotate: [top[0], top[1] - ROTATE_ARM_PX], top, box: E.info.box };
  }

  function grip(px, py) {
    if (!planeEdits()) return null;
    const f = frame();
    if (Math.hypot(px - f.rotate[0], py - f.rotate[1]) <= GRIP_PX) return { kind: 'rotate' };
    for (const handle of f.handles) {
      if (Math.abs(px - handle.screen[0]) <= GRIP_PX && Math.abs(py - handle.screen[1]) <= GRIP_PX) {
        return { kind: 'scale', handle };
      }
    }
    // an object's own ROI body moves it itself (canvas.js): its press reaches here only outside the ROI
    return !E.host.roiActive() && onSelection(E.host.toWorld(px, py)) ? { kind: 'move' } : null;
  }

  function onSelection([x, y]) {
    // inside an outline of the selection (even-odd over its closed polylines) or within GRIP_PX of one
    const pick = E.info.pick || [];
    const pixel = E.host.pixelSize();
    const reach = GRIP_PX * Math.max(pixel.px, pixel.py);
    let inside = false;
    for (const line of pick) {
      const closed = line.length > 2 && line[0][0] === line[line.length - 1][0] && line[0][1] === line[line.length - 1][1];
      for (let k = 0; k + 1 < line.length; k++) {
        const [ax, ay] = line[k], [bx, by] = line[k + 1];
        if (closed && ((ay > y) !== (by > y)) && x < ax + (y - ay) * (bx - ax) / (by - ay)) inside = !inside;
        const dx = bx - ax, dy = by - ay, length2 = dx * dx + dy * dy;
        const t = length2 > 0 ? Math.min(1, Math.max(0, ((x - ax) * dx + (y - ay) * dy) / length2)) : 0;
        if (Math.hypot(x - ax - t * dx, y - ay - t * dy) <= reach) return true;
      }
      if (line.length === 1 && Math.hypot(x - line[0][0], y - line[0][1]) <= reach) return true;
    }
    return inside;
  }

  // ---------------------------------------------------------------- drags
  function press(world, px, py, event) {
    if (event.button !== 0 || !usable()) return false;
    const hit = grip(px, py);
    if (!hit) return false;
    const [x0, y0, x1, y1] = E.info.box;
    E.drag = { kind: hit.kind, start: world, affine: null, values: null, centre: [0.5 * (x0 + x1), 0.5 * (y0 + y1)] };
    if (hit.kind === 'scale') {
      const h = hit.handle;
      E.drag.moves = [h.ix !== 1, h.iy !== 1];
      E.drag.anchor = [[x1, 0.5 * (x0 + x1), x0][h.ix], [y1, 0.5 * (y0 + y1), y0][h.iy]];   // the opposite handle
      E.drag.handle = h.world;
    }
    return true;
  }

  function drag(world, event) {
    const d = E.drag;
    if (!d) return;
    if (d.kind === 'move') {
      let dx = world[0] - d.start[0], dy = world[1] - d.start[1];
      if (event.shiftKey) { if (Math.abs(dx) >= Math.abs(dy)) dy = 0; else dx = 0; }
      d.values = { dx, dy };
      d.affine = [1, 0, 0, 1, dx, dy];
    } else if (d.kind === 'rotate') {
      const [cx, cy] = d.centre;
      let angle = (Math.atan2(world[1] - cy, world[0] - cx) - Math.atan2(d.start[1] - cy, d.start[0] - cx)) * 180 / Math.PI;
      angle = ((angle + 180) % 360 + 360) % 360 - 180;
      const snap = E.info.free_rotation ? (event.shiftKey ? SNAP_DEG : 0) : 90;
      angle = snap ? Math.round(angle / snap) * snap : Math.round(angle * 10) / 10;
      const c = Math.cos(angle * Math.PI / 180), s = Math.sin(angle * Math.PI / 180);
      d.values = { angle, cx, cy };
      d.affine = [c, -s, s, c, cx - c * cx + s * cy, cy - s * cx - c * cy];
    } else {
      const [ax, ay] = d.anchor, [hx, hy] = d.handle;
      let sx = d.moves[0] && hx !== ax ? (world[0] - ax) / (hx - ax) : 1;
      let sy = d.moves[1] && hy !== ay ? (world[1] - ay) / (hy - ay) : 1;
      if (event.shiftKey) {   // keep the proportions
        const factor = !d.moves[0] ? sy : !d.moves[1] ? sx : Math.abs(sx) >= Math.abs(sy) ? sx : sy;
        sx = sy = factor;
      }
      if (Math.abs(sx) < MIN_FACTOR || Math.abs(sy) < MIN_FACTOR) return;
      d.values = { sx, sy, cx: ax, cy: ay };
      d.affine = [sx, 0, 0, sy, ax - sx * ax, ay - sy * ay];
    }
    E.host.setHint(dragText(d));
    E.host.draw();
  }

  function dragText(d) {
    const scale = E.info.scale, unit = E.info.unit, n = (v) => Number(v.toPrecision(4));
    if (d.kind === 'move') return `Move by (${n(d.values.dx / scale)}, ${n(d.values.dy / scale)}) ${unit}`;
    if (d.kind === 'rotate') return `Rotate by ${d.values.angle}°`;
    return `Scale by ${n(d.values.sx)} × ${n(d.values.sy)}`;
  }

  async function release() {
    const d = E.drag;
    if (!d || !d.values) { E.drag = null; return; }
    const op = d.kind === 'move' ? 'move' : d.kind === 'rotate' ? 'rotate' : 'scale';
    d.done = true;   // the preview stays until the reply (the scene reload follows the edit)
    await post(op, Object.assign({ drag: true }, d.values));
    if (E.drag === d) E.drag = null;
    E.host.draw();
  }

  function cancel() {
    if (!E.drag) return;
    const shown = !!E.drag.values;   // a drag under way showed its text and preview
    E.drag = null;
    if (shown) { E.host.setHint(''); E.host.draw(); }
  }

  function cursor(px, py) {
    if (!usable()) { E.hover = null; return null; }
    E.hover = E.host.toWorld(px, py);
    const hit = grip(px, py);
    if (!hit) return null;
    if (hit.kind === 'rotate') return 'grab';
    if (hit.kind === 'move') return 'move';
    const { ix, iy } = hit.handle;
    if (ix === 1) return 'ns-resize';
    if (iy === 1) return 'ew-resize';
    return (ix === iy) ? 'nesw-resize' : 'nwse-resize';
  }

  // ---------------------------------------------------------------- overlay
  function drawOverlay() {
    refresh();
    if (!planeEdits()) return;
    const host = E.host, ctx = host.context(), colors = host.colors();
    const color = colors.draw || '#d94e1f';
    const d = E.drag;
    if (d && d.affine) {   // the preview: the selection's outlines under the drag's map
      const [a, b, c, dd, tx, ty] = d.affine;
      for (const line of E.info.pick || []) {
        host.strokePoints(line.map(([x, y]) => [a * x + b * y + tx, c * x + dd * y + ty]), color, 1.5, host.dashes.dash);
      }
      return;
    }
    const f = frame();
    const [x0, y0, x1, y1] = f.box;
    host.strokePoints([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], color, 1, host.dashes.dashdot);
    ctx.save();
    ctx.strokeStyle = color; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(f.top[0], f.top[1]); ctx.lineTo(f.rotate[0], f.rotate[1] + HANDLE_PX + 1); ctx.stroke();
    ctx.fillStyle = '#ffffff'; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.arc(f.rotate[0], f.rotate[1], HANDLE_PX + 1, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
    for (const handle of f.handles) {
      const [sx, sy] = handle.screen;
      ctx.fillRect(sx - HANDLE_PX, sy - HANDLE_PX, 2 * HANDLE_PX, 2 * HANDLE_PX);
      ctx.strokeRect(sx - HANDLE_PX, sy - HANDLE_PX, 2 * HANDLE_PX, 2 * HANDLE_PX);
    }
    ctx.restore();
  }

  // ---------------------------------------------------------------- wiring
  function attach(host) {
    E.host = host;
    E.readout = make('div', { class: 'edit-readout num', hidden: true });
    host.infoSlot(E.readout);
    OS.on('state', () => refresh());
  }

  OS.editTools = { attach, palette, press, drag, release, cancel, key, contextMenu, drawOverlay, cursor, refresh,
                   dragging: () => !!E.drag };
})();
