/* open_sol web GUI: tools over the Results Field tab's map (results.js owns the map, its pan / zoom and the plots):
   the cut line (two handles and a body to drag, Horizontal / Vertical through the view's centre; the owner plots the
   field along it, live while dragging) and pinned probes (Pin mode or Shift+click pins a point; the list shows each
   pin's position and value as the server's readout rule words them: POST /api/results/pins, one request in flight,
   the latest pins / frame next). Draws on its own overlay canvas over the map (the map image is not redrawn for a
   hover marker). No number formatting here: every text comes from the server.
   API: const tools = OSFieldTools.create({image, geometry, reply, color, onLine, onLineHover, onShow, message});
     image: the map canvas (its parent must be position: relative; the overlay goes there)
     geometry() -> {view: [u0, u1, v0, v1] m, box: {x, y, w, h} device px, dpr} | null (no field shown)
     reply() -> the shown field reply (array_id, extent, axes) | null;  color() -> the line colour (server's)
     onLine(line | null, final): the line moved ({p0, p1} m; final on release / a button);
     onLineHover(distance | null): the pointer is near the line at this distance from p0 [m] (null: away)
     onShow(shown): the Cut line box toggled;  message(text, bad): the panel's message line
   tools.controls / tools.pins: elements the owner places; tools.setLine(line | null, show), tools.line(),
   tools.shown(), tools.setMarker(distance | null) (a dot on the line: the cut plot's hovered point),
   tools.redraw() (after the map is drawn), tools.pointerDown(event) -> true when the tools took the press,
   tools.hover(event) / tools.leave(), tools.fieldShown() (a new field / frame: pins read again), tools.clearPins()
   (the owner's rule: other field axes), tools.forget() (New / Open: no line, no pins). */
'use strict';

(() => {
  const HANDLE_PX = 5;      // handle half size [CSS px]
  const GRIP_PX = 8;        // handle / line grab distance [CSS px]
  const NEAR_PX = 12;       // hover within this of the line: linked hover on the cut plot
  const CLICK_PX = 4;       // a press moving less than this is a click (pin)
  const PIN_RADIUS_PX = 7;
  const PINS_MAX = 64;      // results_api._PINS_MAX

  function node(tag, attrs, ...children) {
    const element = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'text') element.textContent = value;
      else if (key === 'class') element.className = value;
      else if (key.startsWith('on')) element.addEventListener(key.slice(2), value);
      else element.setAttribute(key, value === true ? '' : value);
    }
    element.append(...children.filter((child) => child !== null && child !== undefined));
    return element;
  }

  function segmentDistance(px, py, a, b) {   // {d: px distance to segment a-b, t: 0..1 along it}
    const dx = b[0] - a[0], dy = b[1] - a[1], length2 = dx * dx + dy * dy;
    const t = length2 > 0 ? Math.max(0, Math.min(1, ((px - a[0]) * dx + (py - a[1]) * dy) / length2)) : 0;
    return { d: Math.hypot(px - a[0] - t * dx, py - a[1] - t * dy), t };
  }

  function create(options) {
    const { image } = options;
    if (!(image instanceof HTMLCanvasElement) || !image.parentElement) throw new Error('OSFieldTools needs the map canvas in its box');
    const overlay = node('canvas', { class: 'res-map-overlay' });
    overlay.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;pointer-events:none';
    image.parentElement.append(overlay);
    const state = { line: null, show: false, marker: null, near: null, pins: [], pinMode: false, drag: null,
                    pinTexts: [], pinBusy: false, pinAgain: false };

    // ---- controls ----
    const showBox = node('input', { type: 'checkbox', onchange: () => {
      state.show = showBox.checked;
      if (state.show && !state.line) horizontal();
      syncControls(); redraw(); options.onShow(state.show);
    } });
    const horizontalButton = node('button', { text: 'Horizontal', title: 'Put the cut line across the field, '
      + 'horizontally through the centre of the view', onclick: () => horizontal() });
    const verticalButton = node('button', { text: 'Vertical', title: 'Put the cut line across the field, '
      + 'vertically through the centre of the view', onclick: () => vertical() });
    const pinButton = node('button', { text: 'Pin points', 'aria-pressed': 'false',
      title: 'While pressed, a click on the map pins that point (Shift+click pins at any time): the list below '
        + 'shows the field value there and follows the shown snapshot, frame or field', onclick: () => {
        state.pinMode = !state.pinMode;
        pinButton.setAttribute('aria-pressed', String(state.pinMode));
        image.style.cursor = state.pinMode ? 'crosshair' : 'grab';
      } });
    const clearButton = node('button', { text: 'Clear pins', onclick: () => clearPins() });
    const controls = node('div', { class: 'res-row' },
      node('label', { title: 'Show a line over the map and plot the field along it below. Drag its ends or the line '
        + 'itself; the plot follows while you drag and when the shown snapshot or frame changes.' }, showBox, ' Cut line'),
      horizontalButton, verticalButton, node('span', { class: 'res-grow' }), pinButton, clearButton);
    const pins = node('div', { class: 'res-pins' });

    function syncControls() {
      showBox.checked = state.show;
      clearButton.disabled = !state.pins.length;
    }

    // ---- geometry ----
    function mapping() {
      const g = options.geometry();
      if (!g) return null;
      const { view, box } = g;
      return {
        ...g,
        X: (u) => box.x + ((u - view[0]) / (view[1] - view[0])) * box.w,
        Y: (v) => box.y + (1 - (v - view[2]) / (view[3] - view[2])) * box.h,
        U: (x) => view[0] + ((x - box.x) / box.w) * (view[1] - view[0]),
        V: (y) => view[3] - ((y - box.y) / box.h) * (view[3] - view[2]),
      };
    }

    function eventPx(event, dpr) {
      const rect = image.getBoundingClientRect();
      return [(event.clientX - rect.left) * dpr, (event.clientY - rect.top) * dpr];
    }

    function across(axis) {   // the field's extent along u (axis 0) or v (1), through the visible view's centre
      const reply = options.reply(), m = mapping();
      if (!reply || !m) { options.message('Show a field first: the cut line lies over it.', true); return; }
      const [u0, u1, v0, v1] = reply.extent, view = m.view;
      const centre = [0.5 * (view[0] + view[1]), 0.5 * (view[2] + view[3])];
      const line = axis === 0 ? { p0: [u0, centre[1]], p1: [u1, centre[1]] } : { p0: [centre[0], v0], p1: [centre[0], v1] };
      setLine(line, true);
      options.onLine(state.line, true);
    }
    const horizontal = () => across(0), vertical = () => across(1);

    function setLine(line, show) {
      state.line = line ? { p0: line.p0.slice(), p1: line.p1.slice() } : null;
      if (show && state.line && !state.show) { state.show = true; options.onShow(true); }
      syncControls();
      redraw();
    }

    // ---- drawing ----
    function redraw() {
      const dpr = window.devicePixelRatio || 1;
      overlay.width = Math.max(1, Math.round(overlay.clientWidth * dpr));
      overlay.height = Math.max(1, Math.round(overlay.clientHeight * dpr));
      const ctx = overlay.getContext('2d');
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      const m = mapping();
      if (!m) return;
      ctx.save();
      ctx.beginPath(); ctx.rect(m.box.x, m.box.y, m.box.w, m.box.h); ctx.clip();
      if (state.show && state.line) drawLine(ctx, m, dpr);
      drawPins(ctx, m, dpr);
      ctx.restore();
    }

    function drawLine(ctx, m, dpr) {
      const { p0, p1 } = state.line, color = options.color();
      const a = [m.X(p0[0]), m.Y(p0[1])], b = [m.X(p1[0]), m.Y(p1[1])];
      ctx.lineCap = 'round';
      ctx.strokeStyle = 'rgba(0,0,0,0.55)'; ctx.lineWidth = 4 * dpr;   // a dark edge: visible on any colormap
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
      ctx.strokeStyle = color; ctx.lineWidth = (state.near !== null || state.drag ? 2.5 : 2) * dpr;
      ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
      const h = HANDLE_PX * dpr;
      for (const [x, y] of [a, b]) {
        ctx.fillStyle = color; ctx.fillRect(x - h, y - h, 2 * h, 2 * h);
        ctx.strokeStyle = '#000'; ctx.lineWidth = dpr; ctx.strokeRect(x - h, y - h, 2 * h, 2 * h);
      }
      ctx.fillStyle = '#000'; ctx.font = `${10 * dpr}px sans-serif`; ctx.textBaseline = 'bottom';
      ctx.fillText('A', a[0] + h + 2 * dpr, a[1] - h); ctx.fillText('B', b[0] + h + 2 * dpr, b[1] - h);
      const at = state.marker !== null ? state.marker : null;
      if (at !== null) {
        const length = Math.hypot(p1[0] - p0[0], p1[1] - p0[1]) || 1, t = Math.max(0, Math.min(1, at / length));
        const x = a[0] + t * (b[0] - a[0]), y = a[1] + t * (b[1] - a[1]);
        ctx.fillStyle = color; ctx.strokeStyle = '#fff'; ctx.lineWidth = 2 * dpr;
        ctx.beginPath(); ctx.arc(x, y, 5 * dpr, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      }
    }

    function drawPins(ctx, m, dpr) {
      const r = PIN_RADIUS_PX * dpr;
      ctx.font = `bold ${10 * dpr}px sans-serif`; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      state.pins.forEach((pin, k) => {
        const x = m.X(pin.u), y = m.Y(pin.v);
        ctx.fillStyle = '#fff'; ctx.strokeStyle = '#000'; ctx.lineWidth = 1.5 * dpr;
        ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
        ctx.fillStyle = '#000'; ctx.fillText(String(k + 1), x, y + 0.5 * dpr);
      });
      ctx.textAlign = 'start';
    }

    // ---- pointer ----
    function grip(px, py, dpr, m) {   // 0 / 1: a handle, 'body': the line, null
      if (!state.show || !state.line) return null;
      const a = [m.X(state.line.p0[0]), m.Y(state.line.p0[1])], b = [m.X(state.line.p1[0]), m.Y(state.line.p1[1])];
      if (Math.hypot(px - a[0], py - a[1]) <= GRIP_PX * dpr) return 0;
      if (Math.hypot(px - b[0], py - b[1]) <= GRIP_PX * dpr) return 1;
      return segmentDistance(px, py, a, b).d <= GRIP_PX * 0.75 * dpr ? 'body' : null;
    }

    function pointerDown(event) {
      const m = mapping();
      if (!m || event.button !== 0) return false;
      const [px, py] = eventPx(event, m.dpr);
      const which = grip(px, py, m.dpr, m);
      const inside = px >= m.box.x && px <= m.box.x + m.box.w && py >= m.box.y && py <= m.box.y + m.box.h;
      if (which === null && (!inside || (!state.pinMode && !event.shiftKey))) return false;
      const [u0, u1, v0, v1] = options.reply().extent;   // the line stays over the field
      const clamp = (value, low, high) => Math.min(high, Math.max(low, value));
      image.setPointerCapture(event.pointerId);
      const start = { x: px, y: py, line: state.line && { p0: state.line.p0.slice(), p1: state.line.p1.slice() } };
      state.drag = which;
      let moved = false;
      const move = (e) => {
        const [x, y] = eventPx(e, m.dpr);
        if (Math.hypot(x - start.x, y - start.y) >= CLICK_PX * m.dpr) moved = true;
        if (which === null) return;
        const { p0, p1 } = start.line;
        let du = m.U(x) - m.U(start.x), dv = m.V(y) - m.V(start.y);
        if (which === 'body') {
          du = clamp(du, u0 - Math.min(p0[0], p1[0]), u1 - Math.max(p0[0], p1[0]));
          dv = clamp(dv, v0 - Math.min(p0[1], p1[1]), v1 - Math.max(p0[1], p1[1]));
        }
        const shift = (point, on) => (on ? [clamp(point[0] + du, u0, u1), clamp(point[1] + dv, v0, v1)] : point.slice());
        const line = { p0: shift(p0, which === 'body' || which === 0), p1: shift(p1, which === 'body' || which === 1) };
        state.line = line;
        redraw();
        options.onLine(state.line, false);
      };
      const end = (e) => {
        image.removeEventListener('pointermove', move);
        image.removeEventListener('pointerup', end);
        image.removeEventListener('pointercancel', end);
        state.drag = null;
        if (which !== null) { redraw(); if (moved) options.onLine(state.line, true); return; }
        if (!moved && e.type === 'pointerup') addPin(m.U(start.x), m.V(start.y));
      };
      image.addEventListener('pointermove', move);
      image.addEventListener('pointerup', end);
      image.addEventListener('pointercancel', end);
      return true;
    }

    function hover(event) {
      const m = mapping();
      if (!m || state.drag !== null) return;
      const [px, py] = eventPx(event, m.dpr);
      const which = grip(px, py, m.dpr, m);
      image.style.cursor = which !== null ? 'move' : state.pinMode || event.shiftKey ? 'crosshair' : 'grab';
      let near = null;
      if (state.show && state.line) {
        const a = [m.X(state.line.p0[0]), m.Y(state.line.p0[1])], b = [m.X(state.line.p1[0]), m.Y(state.line.p1[1])];
        const hit = segmentDistance(px, py, a, b);
        if (hit.d <= NEAR_PX * m.dpr) {
          near = hit.t * Math.hypot(state.line.p1[0] - state.line.p0[0], state.line.p1[1] - state.line.p0[1]);
        }
      }
      if (near !== state.near) {
        const was = state.near;
        state.near = near;
        state.marker = near;
        if ((was === null) !== (near === null) || near !== null) redraw();
        options.onLineHover(near);
      }
    }

    function leave() {
      if (state.near === null) return;
      state.near = null; state.marker = null;
      redraw();
      options.onLineHover(null);
    }

    function setMarker(distance) {
      const next = distance === null || distance === undefined ? null : Number(distance);
      if (next === state.marker) return;
      state.marker = next;
      redraw();
    }

    // ---- pins ----
    function addPin(u, v) {
      const reply = options.reply();
      if (!reply) return;
      if (state.pins.length >= PINS_MAX) { options.message(`At most ${PINS_MAX} pinned points: remove some first.`, true); return; }
      state.pins.push({ u, v });
      state.pinTexts.push(null);
      syncControls(); fillPins(); redraw();
      readPins();
    }

    function removePin(index) {
      state.pins.splice(index, 1);
      state.pinTexts.splice(index, 1);
      syncControls(); fillPins(); redraw();
    }

    function fillPins() {
      if (!state.pins.length) {
        pins.replaceChildren(node('div', { class: 'res-note', text: 'Pinned points: press "Pin points" and click the '
          + 'map (or Shift+click it) to keep reading the field there; the values follow the shown snapshot, frame '
          + 'or field.' }));
        return;
      }
      pins.replaceChildren(node('table', { class: 'res-table res-pin-table' }, node('tbody', {},
        ...state.pins.map((pin, k) => {
          const texts = state.pinTexts[k];
          return node('tr', {},
            node('td', { text: String(k + 1) }),
            node('td', { text: texts ? texts.position : '…' }),
            node('td', { text: texts ? texts.value || 'outside the field' : '…' }),
            node('td', {}, node('button', { class: 'res-pin-remove', text: '×', title: 'Remove this pin',
                                             'aria-label': `Remove pin ${k + 1}`, onclick: () => removePin(k) })));
        }))));
    }

    // one request in flight; a newer frame / pin set asks once more after it
    async function readPins() {
      if (!state.pins.length) return;
      if (state.pinBusy) { state.pinAgain = true; return; }
      const reply = options.reply();
      if (!reply) return;
      const asked = state.pins.slice();
      state.pinBusy = true;
      try {
        const answer = await OS.post('/api/results/pins', { id: reply.array_id, points: asked.map((p) => [p.u, p.v]) });
        if (answer.available === false) options.message(answer.message, true);
        else if (!state.pinAgain && asked.length === state.pins.length && asked.every((p, k) => p === state.pins[k])) {
          state.pinTexts = answer.rows;
          fillPins();
        }
      } catch (e) { options.message(`Pinned points: ${e.message}`, true); }
      finally { state.pinBusy = false; }
      if (state.pinAgain) { state.pinAgain = false; readPins(); }
    }

    function clearPins() {
      state.pins = []; state.pinTexts = [];
      syncControls(); fillPins(); redraw();
    }

    function forget() {
      state.line = null; state.show = false; state.marker = null; state.near = null;
      state.pins = []; state.pinTexts = [];
      syncControls(); fillPins(); redraw();
    }

    syncControls();
    fillPins();
    return { controls, pins, setLine, line: () => state.line, shown: () => state.show, setMarker, redraw,
             pointerDown, hover, leave, fieldShown: () => { readPins(); redraw(); }, clearPins, forget };
  }

  window.OSFieldTools = { create };
})();
