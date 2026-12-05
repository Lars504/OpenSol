/* open_sol web GUI: the Results tab 'Iterations' (a results.js tab plugin: OS.resultsTab), live convergence plots of
   the worker's core.iteration_log. Every text, number and colour comes from GET /api/iterations
   (web/iterations_api.py over app_state.results_iterations); this file only lays out one block per recorded loop
   (title, method note, status, the OSPlot of the latest solve with the previous solve and the tolerance level, the
   reading, the per-solve plot of a repeated loop) and decides when to ask.
   Asking: the SSE 'iterations' {run, version, current} notice (at most ~5 Hz while the log changes) reads the route
   while the tab is on screen (one request in flight, the latest again after it); off screen only while the tab has
   nothing of this run to show (to show the tab), else the next showing reads it. A results reload (edits, run events,
   New / Open) reads it when the document generation changed or nothing was shown. The plots share the curve style
   'curve_plot_style' (OSPlot.styleStore) and follow the theme by themselves (plot.js). */
'use strict';

(() => {
  const OS = window.OS;
  if (!OS || typeof OS.resultsTab !== 'function') throw new Error('iterations.js needs results.js (load it first)');
  const TAB = 'iterations';
  const PLOT_KEYS = ['xlabel', 'ylabel', 'xunit', 'ylog'];   // a change of these recreates the plot (else setSeries)

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'class') node.className = value;
      else if (key === 'text') node.textContent = value;
      else node.setAttribute(key, value === true ? '' : value);
    }
    node.append(...children);
    return node;
  }

  document.head.append(el('style', { text: `
    .it-intro { font-size: 12px; color: var(--ink-2); max-width: 70em; }
    .it-message { font-size: 12px; color: var(--ink-2); padding: 6px 0; }
    .it-group { display: flex; flex-direction: column; gap: 3px; flex: 0 0 auto; padding: 6px 0 8px;
                border-top: 1px solid var(--rule); }
    .it-head { font-size: 13px; }
    .it-method { font-size: 11px; color: var(--ink-2); margin-left: 6px; }
    .it-status, .it-reading, .it-plotted { font-size: 12px; font-variant-numeric: tabular-nums; user-select: text; }
    .it-status > span { white-space: nowrap; }   /* '1e-08' never breaks at its hyphen */
    .it-plotted { color: var(--ink-2); }
    .it-reading { color: var(--ink-2); }
    .it-reading:empty { display: none; }
    .it-plot { height: 240px; position: relative; }
    .it-plot.small { height: 160px; }
    .it-subtitle { font-size: 12px; color: var(--ink-2); margin-top: 4px; }
  ` }));

  const I = {
    page: null, intro: null, message: null, list: null,
    reply: null,             // the last /api/iterations reply (arrays read)
    views: null,             // the last /api/results reply (its generation)
    sticky: false,           // the tab showed content of this generation: it stays during the next run's start
    inflight: false, again: false, dirty: true, token: 0,
    blocks: new Map(),       // group key -> {root, head, method, status, reading, plot, sub, subTitle, subPlot, holders}
  };
  const styleStore = OSPlot.styleStore('curve_plot_style', (text) => OS.showError(text));

  const onScreen = () => !!I.page && I.page.offsetParent !== null;

  function visible() {
    const r = I.reply;
    if (!r || !I.views || r.generation !== I.views.generation) return false;
    return r.available || (r.running && I.sticky);
  }

  class ArrayEvicted extends Error {}
  async function fetchFloat64(ref) {
    if (!ref || typeof ref.$array !== 'string' && typeof ref.$array !== 'number') throw new Error('iterations: data is not an array reference');
    if (ref.dtype !== 'float64') throw new Error(`iterations: data dtype ${ref.dtype}, expected float64`);
    const res = await fetch(`/array/${ref.$array}`, { cache: 'no-store' });
    if (res.status === 404) throw new ArrayEvicted('evicted');
    if (!res.ok) throw new Error(`array ${ref.$array}: HTTP ${res.status} ${res.statusText}: ${await res.text()}`);
    return new Float64Array(await res.arrayBuffer());
  }

  async function refresh() {
    I.dirty = false;
    if (I.inflight) { I.again = true; return; }
    I.inflight = true;
    const token = ++I.token;
    try {
      let reply, data = null;
      for (let attempt = 0; ; attempt++) {   // an array evicted before it was read: ask once more
        reply = await OS.api('/api/iterations');
        if (!reply.available) break;
        try { data = await fetchFloat64(reply.data); break; }
        catch (e) { if (!(e instanceof ArrayEvicted) || attempt > 0) throw e; }
      }
      if (token !== I.token) return;
      if (data) await styleStore.load();
      const was = visible();
      I.reply = reply;
      if (I.views && reply.generation !== I.views.generation) I.sticky = false;
      if (reply.available && I.views && reply.generation === I.views.generation) I.sticky = true;
      if (!reply.running && !reply.available) I.sticky = false;
      fill(reply, data);
      if (visible() !== was) OS.resultsTabsChanged();
    } catch (e) {
      OS.showError(`Iterations: ${e.message || e}`, e.traceback);
    } finally {
      I.inflight = false;
      if (I.again) { I.again = false; refresh(); }
    }
  }

  /* ------------------------------------------------------------------------------------------------- drawing */
  function build(page) {
    I.page = page;
    I.intro = el('div', { class: 'it-intro' });
    I.message = el('div', { class: 'it-message' });
    I.list = el('div', { style: 'display: flex; flex-direction: column;' });
    page.append(I.intro, I.message, I.list);
    // the page coming on screen (its tab, the Results panel, a pane shown again) reads what it missed
    new ResizeObserver(() => { if (I.dirty && onScreen()) refresh(); }).observe(page);
    styleStore.on((style) => {
      for (const block of I.blocks.values()) {
        for (const holder of Object.values(block.holders)) if (holder.plot) holder.plot.setOptions({ style });
      }
    });
  }

  function block(group) {
    let b = I.blocks.get(group.key);
    if (b) return b;
    b = { head: el('b'), method: el('span', { class: 'it-method' }), status: el('div', { class: 'it-status' }),
          plotted: el('div', { class: 'it-plotted' }),
          reading: el('div', { class: 'it-reading' }), plot: el('div', { class: 'it-plot' }),
          subTitle: el('div', { class: 'it-subtitle' }), subPlot: el('div', { class: 'it-plot small' }),
          holders: { main: {}, sub: {} }, version: null };
    b.sub = el('div', {}, b.subTitle, b.subPlot);
    b.root = el('section', { class: 'it-group' }, el('div', { class: 'it-head' }, b.head, b.method), b.status,
                b.plotted, b.plot, b.reading, b.sub);
    I.blocks.set(group.key, b);
    return b;
  }

  function draw(host, holder, options, series) {
    const key = JSON.stringify(PLOT_KEYS.map((name) => options[name]));
    if (!holder.plot || holder.key !== key) {
      if (holder.plot) holder.plot.destroy();
      host.replaceChildren();
      holder.plot = OSPlot.create(host, { ...options, legend: true, style: styleStore.style || {} });
      holder.key = key;
    }
    holder.plot.setSeries(series);
  }

  function fill(reply, data) {
    I.intro.textContent = reply.intro;
    I.message.textContent = reply.message || '';
    I.message.hidden = !reply.message;
    const groups = reply.available ? reply.groups : [];
    const keys = new Set(groups.map((g) => g.key));
    for (const [key, b] of I.blocks) {   // loops of an earlier run no longer reported
      if (keys.has(key)) continue;
      for (const holder of Object.values(b.holders)) if (holder.plot) holder.plot.destroy();
      b.root.remove();
      I.blocks.delete(key);
    }
    const style = reply.series_style;
    const part = ([offset, count]) => data.subarray(offset, offset + count);
    groups.forEach((g, index) => {
      const b = block(g);
      if (I.list.children[index] !== b.root) I.list.insertBefore(b.root, I.list.children[index] || null);
      b.head.textContent = g.title;
      b.method.textContent = g.method;
      // the server's phrases, each kept on one line
      b.status.replaceChildren(...g.status.split(', ').flatMap((part, i) => [i ? ', ' : '', el('span', { text: part })]));
      b.plotted.textContent = g.plotted;
      b.reading.textContent = g.reading;
      if (b.version === `${reply.run}/${g.version}`) return;   // the curves did not change
      b.version = `${reply.run}/${g.version}`;
      const series = [{ name: 'latest', label: g.latest.name, x: part(g.latest.x), y: part(g.latest.y), ...style.latest }];
      if (g.previous) {
        series.push({ name: 'previous', label: g.previous.name, x: part(g.previous.x), y: part(g.previous.y),
                      ...style.previous });
      }
      if (g.tolerance !== null) {   // a level across the shown solves
        let lo = Infinity, hi = -Infinity;
        for (const s of series) for (const x of s.x) { if (x < lo) lo = x; if (x > hi) hi = x; }
        if (!(hi > lo)) { lo = Number.isFinite(lo) ? lo : 0; hi = lo + 1; }
        series.push({ name: 'tolerance', label: g.tolerance_text, x: Float64Array.of(lo, hi),
                      y: Float64Array.of(g.tolerance, g.tolerance), ...style.tolerance });
      }
      draw(b.plot, b.holders.main, { xlabel: g.x_label, xunit: g.x_unit, ylabel: g.y_label, ylog: g.log_y }, series);
      b.sub.hidden = !g.per_solve;
      if (g.per_solve) {
        const p = g.per_solve;
        b.subTitle.textContent = p.title;
        b.sub.title = p.tip;
        draw(b.subPlot, b.holders.sub, { xlabel: p.x_label, xunit: '', ylabel: p.y_label, ylog: false, xinteger: true },
             [{ name: 'per_solve', label: '', x: part(p.x), y: part(p.y), ...style.per_solve }]);
      } else if (b.holders.sub.plot) {
        b.holders.sub.plot.destroy();
        b.holders.sub = {};
        b.subPlot.replaceChildren();
      }
    });
  }

  /* -------------------------------------------------------------------------------------------------- hooks */
  OS.resultsTab(TAB, {
    build,
    update(views) {   // every results reload: a new document or a tab without content reads again
      const stale = !I.views || views.generation !== I.views.generation;
      I.views = views;
      if (stale) I.sticky = false;
      if (stale || !I.reply || !I.reply.available || I.reply.generation !== views.generation) refresh();
    },
    visible,
    shown() { if (I.dirty) refresh(); },
  });

  OS.on('iterations', (event) => {
    const r = I.reply;
    if (onScreen() || !r || !r.available || r.run !== event.run) refresh();
    else I.dirty = true;
  });
})();
