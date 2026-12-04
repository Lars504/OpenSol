/* open_sol web GUI: self-contained canvas-2D curve plot (no CDN), the browser's gui.plot_view.ResultPlotView.
   API (other modules code against it; keep it):
     const plot = OSPlot.create(container, {xlabel, ylabel, y2label, xunit, yunit, y2unit, xlog, ylog, title,
                                            style, legend, polar});
     polar: a fixed square view of +-1.25 with rings / spokes instead of axes; series are (r cos a, r sin a)
     (the far-field pattern, gui.results_spectra._draw_polar). dash: solid | dash | dot | dashdot | dashdotdot | none.
     plot.setSeries([{name, x, y, color?, width?, dash?, marker?, markerSize?, axis?: 'left'|'right'}]);
     plot.setOptions({...same keys as create...});
     plot.viewState() -> {xrange, yrange, y2range, xlog, ylog, series: [{name, color, width, dash, marker,
                          markerSize, axis, visible}], labels: {x, y, y2, title}, scales: {x, y, y2},
                          ticks: {x, y, y2} ({major, major_labels, minor, minor_labels} in data units | null),
                          size: {width, height} (CSS px), legend (drawn location | 'none'), style}
     const off = plot.on('change', fn);  fn(viewState) after a view / visibility / option / data change
     plot.resetView();  plot.destroy();
   Units: widths, marker sizes in CSS px (96 per inch); style sizes in pt (viz.curve_figure.PlotStyle names, so
   viewState().style goes to the export as is). Ranges are data units; log axes keep log10 view coordinates inside.
   A redraw (setSeries) keeps a user zoom per axis (the Qt rule); resetView / double click returns to the data.
   Mouse: wheel zoom (over an axis: that axis only), drag pan, shift+drag box zoom, double click reset, legend click
   toggles a series (kept by name across setSeries), hover shows the nearest point.
   Export: POST /api/plot/export {view_state: plot.viewState(), series: [{name, x, y}], path, format}
   (web/plot_export.py -> viz.curve_figure.save_curve_figure, WYSIWYG). */
(function () {
  'use strict';

  // = gui.plot_view.SERIES_COLORS: series colour = position in the plotted list (a gap keeps the later colours)
  const SERIES_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#17becf',
                         '#7f7f7f', '#bcbd22'];
  const PX_PER_PT = 96 / 72;   // CSS px per pt (the export's size_inches = CSS px / 96)
  const SI_PREFIXES = ['y', 'z', 'a', 'f', 'p', 'n', 'µ', 'm', '', 'k', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y'];
  const SUPERSCRIPTS = {'0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸',
                        '9': '⁹', '-': '⁻'};
  const MARKERS = ['o', 's', 't', 't1', 't2', 't3', 'd', '+', 'x'];   // pyqtgraph symbol names (plot_export maps)
  const DASHES = {solid: [], dash: [4, 2], dot: [1, 2], dashdot: [4, 2, 1, 2], dashdotdot: [4, 2, 1, 2, 1, 2],
                  none: null};   // x line width
  const POLAR_RINGS = [0.25, 0.5, 0.75, 1.0];   // polar mode grid (gui.results_spectra._draw_polar): rings at r,
  const POLAR_SPOKE_DEG = 30;                    // spokes every 30 deg, labels at 80 deg / 1.13, view +-1.25
  const POLAR_RANGE = 1.25;
  const LEGEND_LOCATIONS = ['best', 'upper right', 'upper left', 'lower left', 'lower right', 'outside right',
                            'none'];
  const CORNERS = ['upper right', 'upper left', 'lower left', 'lower right'];
  // = viz.curve_figure.PlotStyle (names, defaults): the stored style passes as is and viewState().style goes to the
  // export. The screen follows the first group; colours come from the theme, the rest only matter in the file.
  const DEFAULT_STYLE = {font_family: '', title: '', x_label: '', y_label: '', label_size: 10.0, tick_label_size: 9.0,
                         title_size: 11.0, si_prefix: true, axis_width: 0.8, tick_width: 0.8, tick_length: 3.5,
                         tick_direction: 'in', minor_ticks: true, boxed: true, grid: false, legend_location: 'best',
                         legend_size: 8.0,
                         grid_alpha: 0.25, foreground: '#000000', background: '#ffffff', legend_frame: false,
                         legend_columns: 1, scale_bar: true, scale_bar_location: 'lower right',
                         scale_bar_length: 25.0, scale_bar_width: 2.0, scale_bar_line_color: '',
                         scale_bar_font_size: 10.0, scale_bar_bold: true, scale_bar_text_color: '#808080',
                         scale_bar_box: false, dpi: 600, transparent: false};
  const OPTION_KEYS = ['xlabel', 'ylabel', 'y2label', 'xunit', 'yunit', 'y2unit', 'xlog', 'ylog', 'title', 'style',
                       'legend', 'polar'];
  const SERIES_KEYS = ['name', 'x', 'y', 'color', 'width', 'dash', 'marker', 'markerSize', 'axis'];
  const PAD = 8;                 // px around the drawing
  const HOVER_RADIUS = 40;       // px: nearest point search radius of the readout
  const MAX_MARKERS = 20000;     // markers drawn per series and frame (strided above)
  const MAX_LOG10 = 300;

  function fail(message) { throw new Error(`OSPlot: ${message}`); }

  function checkKeys(object, allowed, what) {
    if (object === null || typeof object !== 'object') fail(`${what} must be an object`);
    for (const key of Object.keys(object)) if (!allowed.includes(key)) fail(`unknown ${what} key '${key}'`);
  }

  function checkStyle(style) {
    checkKeys(style, Object.keys(DEFAULT_STYLE), 'style');
    for (const [key, value] of Object.entries(style)) {
      if (typeof value !== typeof DEFAULT_STYLE[key]) fail(`style.${key} must be a ${typeof DEFAULT_STYLE[key]}`);
    }
    if ('tick_direction' in style && !['in', 'out'].includes(style.tick_direction)) fail('style.tick_direction');
    if ('legend_location' in style && !LEGEND_LOCATIONS.includes(style.legend_location)) {
      fail(`style.legend_location must be one of ${LEGEND_LOCATIONS.join(', ')}`);
    }
  }

  function toFloat64(values, what) {
    if (values instanceof Float64Array) return values;
    if (!values || typeof values.length !== 'number') fail(`${what} must be an array`);
    const out = new Float64Array(values.length);
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      out[i] = v === null || v === undefined ? NaN : +v;   // JSON NaN arrives as null
    }
    return out;
  }

  function log10Array(values) {
    const out = new Float64Array(values.length);
    for (let i = 0; i < values.length; i++) out[i] = values[i] > 0 ? Math.log10(values[i]) : NaN;
    return out;
  }

  function isMonotone(values) {   // non-decreasing and all finite: binary search and column decimation apply
    for (let i = 0; i < values.length; i++) {
      if (!Number.isFinite(values[i]) || (i && values[i] < values[i - 1])) return false;
    }
    return true;
  }

  function lowerBound(values, target) {
    let lo = 0, hi = values.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (values[mid] < target) lo = mid + 1; else hi = mid; }
    return lo;
  }

  function superscript(n) { return String(n).split('').map(c => SUPERSCRIPTS[c] || c).join(''); }

  function siScale(value) {   // pyqtgraph functions.siScale: (factor data -> shown, prefix)
    if (!(value > 0) || !Number.isFinite(value)) return [1, ''];
    const p = Math.max(-8, Math.min(8, Math.floor(Math.log10(value) / 3)));
    return [Math.pow(10, -3 * p), SI_PREFIXES[p + 8]];
  }

  function trimNumber(text) {   // '1.5000' -> '1.5', '2.000e-7' -> '2e-7'
    if (text.includes('e')) {
      const [mant, exp] = text.split('e');
      return `${trimNumber(mant)}e${exp.replace('+', '')}`;
    }
    return text.includes('.') ? text.replace(/0+$/, '').replace(/\.$/, '') : text;
  }

  function formatValue(value, unit) {   // hover readout: 6 significant digits, SI prefix with a unit
    if (!Number.isFinite(value)) return String(value);
    if (unit) {
      const [scale, prefix] = siScale(Math.abs(value));
      return `${trimNumber((value * scale).toPrecision(6))} ${prefix}${unit}`;
    }
    const abs = Math.abs(value);
    return trimNumber(abs !== 0 && (abs < 1e-3 || abs >= 1e6) ? value.toExponential(5) : value.toPrecision(6));
  }

  function linearLabel(value, step) {   // tick text with the decimals of the step (steps are 1, 2, 5 x 10^k)
    if (Math.abs(value) < step * 1e-6) value = 0;
    const abs = Math.abs(value);
    if (abs >= 1e6 || (abs !== 0 && abs < 1e-4)) return trimNumber(value.toExponential(Math.max(0, Math.min(
      12, Math.ceil(Math.log10(abs) - Math.log10(step) - 1e-9)))));
    return value.toFixed(Math.max(0, Math.min(15, Math.ceil(-Math.log10(step) - 1e-9))));
  }

  function logMinorLabel(value) {   // 2, 0.05, 3×10⁻⁷
    const abs = Math.abs(value);
    if (abs >= 1e-3 && abs < 1e4) return trimNumber(value.toPrecision(3));
    const exponent = Math.floor(Math.log10(abs) + 1e-9);
    return `${trimNumber((value / Math.pow(10, exponent)).toPrecision(3))}×10${superscript(exponent)}`;
  }

  function nextStep(step) {   // 1 -> 2 -> 5 -> 10
    const lead = Math.round(step / Math.pow(10, Math.floor(Math.log10(step) + 1e-9)));
    return step * (lead === 2 ? 2.5 : 2);
  }

  function niceStep(raw) {
    const decade = Math.pow(10, Math.floor(Math.log10(raw)));
    const m = raw / decade;
    return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * decade;
  }

  /* Ticks of a linear axis: view range lo..hi over px pixels, labels in shown units (x scale); need(texts) = pixels
     a label needs along the axis. Major step raised along 1-2-5 until the labels fit (gui _ArticleAxis rule). */
  function linearTicks(lo, hi, px, scale, need, minorTicks) {
    const ticks = {major: [], majorLabels: [], minor: [], minorLabels: []};
    const span = hi - lo;
    if (!(span > 0) || !(px > 0)) return ticks;
    let step = niceStep(span * 30 / px);
    let first = 0, last = -1, labels = [];
    for (let attempt = 0; attempt < 64; attempt++) {
      first = Math.ceil(lo / step); last = Math.floor(hi / step);
      if (last - first > 100) { step = nextStep(step); continue; }
      labels = [];
      for (let k = first; k <= last; k++) labels.push(linearLabel(k * step * scale, step * scale));
      if (last - first < 1 || step * px / span >= need(labels)) break;
      step = nextStep(step);
    }
    for (let k = first; k <= last; k++) ticks.major.push(k * step);
    ticks.majorLabels = labels;
    if (minorTicks) {
      const lead = Math.round(step / Math.pow(10, Math.floor(Math.log10(step) + 1e-9)));
      const parts = lead === 2 ? 4 : 5;
      const minorStep = step / parts;
      if (minorStep * px / span >= 3) {
        for (let k = Math.ceil(lo / minorStep); k <= Math.floor(hi / minorStep); k++) {
          if (k % parts !== 0) { ticks.minor.push(k * minorStep); ticks.minorLabels.push(''); }
        }
      }
    }
    return ticks;
  }

  /* Ticks of a log axis (view range in log10): decades labelled 10ⁿ (every d-th decade where crowded), 2..9 minor;
     under two labelled decades the minor ticks are labelled too where they fit. Values stay log10 here. */
  function logTicks(lo, hi, px, need, minorTicks) {
    const ticks = {major: [], majorLabels: [], minor: [], minorLabels: []};
    const span = hi - lo;
    if (!(span > 0) || !(px > 0)) return ticks;
    let step = 1;
    for (let attempt = 0; attempt < 32; attempt++) {
      const labels = [];
      for (let k = Math.ceil(lo / step); k <= Math.floor(hi / step); k++) labels.push(`10${superscript(k * step)}`);
      if (labels.length < 2 || step * px / span >= need(labels)) break;
      step = nextStep(step);
    }
    for (let k = Math.ceil(lo / step); k <= Math.floor(hi / step); k++) {
      ticks.major.push(k * step); ticks.majorLabels.push(`10${superscript(k * step)}`);
    }
    if (!minorTicks && ticks.major.length >= 2) return ticks;
    if (step > 1) {
      for (let n = Math.ceil(lo); n <= Math.floor(hi); n++) {
        if (n % step !== 0) { ticks.minor.push(n); ticks.minorLabels.push(''); }
      }
      return ticks;
    }
    if (px / span < 25) return ticks;   // too dense for 2..9
    const minor = [];
    for (let n = Math.floor(lo); n <= Math.ceil(hi); n++) {
      for (let k = 2; k <= 9; k++) {
        const v = n + Math.log10(k);
        if (v >= lo && v <= hi) minor.push([v, k * Math.pow(10, n), k]);
      }
    }
    let labelled = [];
    if (ticks.major.length < 2) {   // pyqtgraph labels the minor ticks of a short log axis
      for (const keep of [[2, 3, 4, 5, 6, 7, 8, 9], [2, 3, 5], [2, 5], [5]]) {
        const subset = minor.filter(entry => keep.includes(entry[2]));
        const texts = subset.map(entry => logMinorLabel(entry[1]));
        let fits = true;
        const all = subset.map(entry => entry[0]).concat(ticks.major).sort((a, b) => a - b);
        for (let i = 1; i < all.length; i++) if ((all[i] - all[i - 1]) * px / span < need(texts)) fits = false;
        if (fits) { labelled = keep; break; }
      }
    }
    if (!minorTicks && !labelled.length) return ticks;
    for (const [v, value, k] of minor) {
      ticks.minor.push(v); ticks.minorLabels.push(labelled.includes(k) ? logMinorLabel(value) : '');
    }
    return ticks;
  }

  function padded(bounds, log) {   // auto range: the data plus 2 %, a point gets a unit around it
    if (!bounds) return [0, 1];   // no data: one unit (one decade on a log axis)
    let [lo, hi] = bounds;
    if (hi - lo <= Math.max(Math.abs(lo), Math.abs(hi)) * 1e-12) {
      const half = log ? 0.5 : (lo === 0 ? 1 : Math.abs(lo) * 0.1);
      return [lo - half, hi + half];
    }
    const pad = 0.02 * (hi - lo);
    return [lo - pad, hi + pad];
  }

  function validRange(lo, hi, log) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi) || !(hi > lo)) return false;
    if (log) return lo > -MAX_LOG10 && hi < MAX_LOG10 && hi - lo > 1e-9;
    return hi - lo > Math.max(Math.abs(lo), Math.abs(hi)) * 1e-12 && hi - lo > 1e-300 && hi - lo < 1e300;
  }

  function cssVar(styles, names, fallback) {
    for (const name of names) {
      const value = styles.getPropertyValue(name).trim();
      if (value) return value;
    }
    return fallback;
  }

  function markerPath(ctx, kind, x, y, r) {
    switch (kind) {
      case 'o': ctx.moveTo(x + r, y); ctx.arc(x, y, r, 0, 2 * Math.PI); break;
      case 's': ctx.rect(x - r, y - r, 2 * r, 2 * r); break;
      case 't': ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y - r); ctx.lineTo(x, y + r); ctx.closePath(); break;
      case 't1': ctx.moveTo(x - r, y + r); ctx.lineTo(x + r, y + r); ctx.lineTo(x, y - r); ctx.closePath(); break;
      case 't2': ctx.moveTo(x - r, y - r); ctx.lineTo(x - r, y + r); ctx.lineTo(x + r, y); ctx.closePath(); break;
      case 't3': ctx.moveTo(x + r, y - r); ctx.lineTo(x + r, y + r); ctx.lineTo(x - r, y); ctx.closePath(); break;
      case 'd': ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y);
        ctx.closePath(); break;
      case '+': { const t = r / 3; ctx.rect(x - r, y - t, 2 * r, 2 * t); ctx.rect(x - t, y - r, 2 * t, 2 * r); break; }
      case 'x': { const t = r / 3, c = Math.SQRT1_2;
        for (const [ux, uy] of [[c, c], [c, -c]]) {
          ctx.moveTo(x + ux * r - uy * t, y + uy * r + ux * t); ctx.lineTo(x + ux * r + uy * t, y + uy * r - ux * t);
          ctx.lineTo(x - ux * r + uy * t, y - uy * r - ux * t); ctx.lineTo(x - ux * r - uy * t, y - uy * r + ux * t);
          ctx.closePath();
        }
        break; }
      default: fail(`unknown marker '${kind}'`);
    }
  }

  function create(container, options) {
    if (!(container instanceof HTMLElement)) fail('create needs a container element');
    const opts = {xlabel: '', ylabel: '', y2label: '', xunit: '', yunit: '', y2unit: '', xlog: false, ylog: false,
                  title: '', style: {}, legend: true, polar: false};
    let style = Object.assign({}, DEFAULT_STYLE);
    let series = [];                    // normalised entries (setSeries)
    const hidden = new Set();           // names toggled off in the legend (kept across setSeries)
    const view = {x: null, y: null, y2: null};   // view coordinates (log10 on a log axis)
    const auto = {x: true, y: true};    // false after a user zoom / pan: a redraw keeps the range
    const listeners = {change: []};
    let rect = null;                    // plot area {left, top, w, h} in CSS px (last draw)
    let drawn = {ticks: {x: null, y: null, y2: null}, labels: {x: '', y: '', y2: '', title: ''},
                 scales: {x: 1, y: 1, y2: 1}, legend: 'none', legendHits: []};
    let cssW = 0, cssH = 0, dpr = 1, frame = 0, changed = false, destroyed = false;
    let hover = null, drag = null;
    let theme = null;

    const wrap = document.createElement('div');
    wrap.className = 'os-plot';
    wrap.style.cssText = 'position:relative;width:100%;height:100%;min-height:80px;overflow:hidden;';
    const base = document.createElement('canvas');
    const overlay = document.createElement('canvas');
    for (const canvas of [base, overlay]) {
      canvas.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;';
      wrap.appendChild(canvas);
    }
    overlay.style.touchAction = 'none';
    overlay.style.cursor = 'crosshair';
    container.appendChild(wrap);
    const ctx = base.getContext('2d');
    const octx = overlay.getContext('2d');

    // ---- data ----
    function transformed(entry, axis) {   // view-coordinate array of entry.x / entry.y (cached per log flag)
      const log = axis === 'x' ? opts.xlog : opts.ylog;
      const key = `${axis}${log ? 'log' : 'lin'}`;
      if (!entry.cache[key]) {
        const raw = axis === 'x' ? entry.x : entry.y;
        const values = log ? log10Array(raw) : raw;
        entry.cache[key] = {values, bounds: null, monotone: axis === 'x' ? isMonotone(values) : false};
      }
      return entry.cache[key];
    }

    function pairBounds(entry, axis) {   // bounds of the finite pairs (a NaN partner drops a point)
      const xs = transformed(entry, 'x').values, ys = transformed(entry, 'y').values;
      const cached = transformed(entry, axis);
      if (cached.bounds === undefined || cached.bounds === null) {
        const own = axis === 'x' ? xs : ys, other = axis === 'x' ? ys : xs;
        let lo = Infinity, hi = -Infinity;
        for (let i = 0; i < own.length; i++) {
          const v = own[i];
          if (Number.isFinite(v) && Number.isFinite(other[i])) { if (v < lo) lo = v; if (v > hi) hi = v; }
        }
        cached.bounds = lo <= hi ? [lo, hi] : false;
      }
      return cached.bounds || null;
    }

    function visibleSeries() { return series.filter(entry => !hidden.has(entry.name)); }
    function hasRight() { return series.some(entry => entry.axis === 'right'); }

    function autoRange(axis) {
      const yAxis = axis === 'y' ? 'left' : 'right';
      const bounds = [];
      for (const entry of visibleSeries()) {
        if (axis !== 'x' && entry.axis !== yAxis) continue;
        const b = pairBounds(entry, axis === 'x' ? 'x' : 'y');
        if (b) bounds.push(b);
      }
      const merged = bounds.length ? [Math.min(...bounds.map(b => b[0])), Math.max(...bounds.map(b => b[1]))] : null;
      return padded(merged, axis === 'x' ? opts.xlog : opts.ylog);
    }

    function ensureRanges() {
      if (auto.x || !view.x) view.x = autoRange('x');
      if (auto.y || !view.y) view.y = autoRange('y');
      if (!hasRight()) view.y2 = null;
      else if (auto.y || !view.y2) view.y2 = autoRange('y2');
    }

    // ---- drawing ----
    function readTheme() {
      const styles = getComputedStyle(container);
      return {bg: cssVar(styles, ['--plot-bg', '--panel'], '#ffffff'),
              fg: cssVar(styles, ['--plot-fg', '--ink'], '#16181d'),
              muted: cssVar(styles, ['--plot-muted', '--ink-3'], '#7c8494'),
              grid: cssVar(styles, ['--plot-grid', '--rule'], '#e2e5eb'),
              accent: cssVar(styles, ['--accent'], '#2f6fdf'),
              font: style.font_family || styles.fontFamily || 'sans-serif'};
    }

    function resizeCanvases() {
      const box = wrap.getBoundingClientRect();
      const ratio = window.devicePixelRatio || 1;
      if (box.width === cssW && box.height === cssH && ratio === dpr) return;
      cssW = box.width; cssH = box.height; dpr = ratio;
      for (const canvas of [base, overlay]) {
        canvas.width = Math.max(1, Math.round(cssW * dpr));
        canvas.height = Math.max(1, Math.round(cssH * dpr));
      }
    }

    function axisInfo(axis) {   // shown text and data -> shown factor of an axis (pyqtgraph autoSIPrefix rule)
      const label = (axis === 'x' && style.x_label) || (axis === 'y' && style.y_label) || opts[`${axis}label`];
      const unit = opts[`${axis}unit`];
      const log = axis === 'x' ? opts.xlog : opts.ylog;
      const range = view[axis];
      let scale = 1, prefix = '';
      if (!log && style.si_prefix) {
        [scale, prefix] = siScale(Math.max(Math.abs(range[0]), Math.abs(range[1])));
        if (!unit && (prefix === 'k' || prefix === 'm')) { scale = 1; prefix = ''; }
      }
      let suffix = '';
      if (unit) suffix = `${prefix}${unit}`;
      else if (scale !== 1) suffix = `×1e${Math.round(-Math.log10(scale))}`;
      const text = suffix ? (label ? `${label} (${suffix})` : suffix) : label;
      return {axis, range, log, scale, text, unit};
    }

    function axisTicks(info, px, vertical, tickFontPx) {
      ctx.font = `${tickFontPx}px ${theme.font}`;
      const need = vertical ? () => tickFontPx * 1.6
        : texts => Math.max(0, ...texts.map(t => ctx.measureText(t).width)) + 0.6 * tickFontPx;
      return info.log ? logTicks(info.range[0], info.range[1], px, need, style.minor_ticks)
        : linearTicks(info.range[0], info.range[1], px, info.scale, need, style.minor_ticks);
    }

    function legendEntries() { return series.filter(entry => entry.name); }

    function legendSize(legendPx) {
      const entries = legendEntries();
      if (!opts.legend || style.legend_location === 'none' || !entries.length) return null;
      ctx.font = `${legendPx}px ${theme.font}`;
      const textW = Math.max(...entries.map(entry => ctx.measureText(entry.name).width));
      const row = legendPx * 1.4;
      return {w: 6 + 24 + 6 + textW + 8, h: entries.length * row + 6, row, entries};
    }

    function draw() {
      frame = 0;
      if (destroyed) return;
      resizeCanvases();
      theme = readTheme();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = theme.bg;
      ctx.fillRect(0, 0, cssW, cssH);
      if (opts.polar) { drawPolar(); return; }
      ensureRanges();
      const tickPx = style.tick_label_size * PX_PER_PT, labelPx = style.label_size * PX_PER_PT;
      const titlePx = style.title_size * PX_PER_PT, legendPx = style.legend_size * PX_PER_PT;
      const tickLen = style.tick_length * PX_PER_PT, out = style.tick_direction === 'out' ? tickLen : 0;
      const xa = axisInfo('x'), ya = axisInfo('y'), y2a = view.y2 ? axisInfo('y2') : null;
      const title = style.title || opts.title;
      const legend = legendSize(legendPx);
      const outside = legend && style.legend_location === 'outside right';
      const top = PAD + (title ? titlePx * 1.5 : tickPx * 0.6);
      const bottom = cssH - (PAD + (xa.text ? labelPx * 1.4 : 0) + tickPx * 1.3 + 3 + out);
      const h = bottom - top;
      if (!(h > 10)) { rect = null; finishDraw(); return; }
      const yTicks = axisTicks(ya, h, true, tickPx);
      const y2Ticks = y2a ? axisTicks(y2a, h, true, tickPx) : null;
      ctx.font = `${tickPx}px ${theme.font}`;
      const widest = ticks => Math.max(0, ...ticks.majorLabels.concat(ticks.minorLabels)
        .map(t => ctx.measureText(t).width));
      const left = PAD + (ya.text ? labelPx * 1.4 : 0) + widest(yTicks) + 4 + out;
      const rightMargin = (y2a ? PAD + (y2a.text ? labelPx * 1.4 : 0) + widest(y2Ticks) + 4 + out : PAD + 14)
        + (outside ? legend.w + 8 : 0);
      const w = cssW - left - rightMargin;
      if (!(w > 10)) { rect = null; finishDraw(); return; }
      rect = {left, top, w, h};
      const xTicks = axisTicks(xa, w, false, tickPx);
      const X = v => left + (v - xa.range[0]) / (xa.range[1] - xa.range[0]) * w;
      const Ys = {left: v => top + (1 - (v - ya.range[0]) / (ya.range[1] - ya.range[0])) * h,
                  right: y2a ? (v => top + (1 - (v - y2a.range[0]) / (y2a.range[1] - y2a.range[0])) * h) : null};

      if (style.grid) {
        ctx.strokeStyle = theme.grid; ctx.lineWidth = 1; ctx.setLineDash([]);
        ctx.beginPath();
        for (const v of xTicks.major) { const p = Math.round(X(v)) + 0.5; ctx.moveTo(p, top); ctx.lineTo(p, top + h); }
        for (const v of yTicks.major) { const p = Math.round(Ys.left(v)) + 0.5; ctx.moveTo(left, p); ctx.lineTo(left + w, p); }
        ctx.stroke();
      }

      ctx.save();
      ctx.beginPath(); ctx.rect(left, top, w, h); ctx.clip();
      const visible = visibleSeries();
      for (const entry of visible) drawSeries(entry, xa, X, Ys[entry.axis] || Ys.left);
      ctx.restore();

      drawAxes(xa, ya, y2a, xTicks, yTicks, y2Ticks, X, Ys, tickPx, labelPx, tickLen, out);
      if (title) {
        ctx.fillStyle = theme.fg; ctx.font = `${titlePx}px ${theme.font}`;
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(title, left + w / 2, PAD + titlePx * 0.6);
      }
      drawn.legendHits = [];
      drawn.legend = legend ? drawLegend(legend, legendPx, visible, X, Ys) : 'none';

      const toData = (ticks, log) => {
        const f = log ? (v => Math.pow(10, v)) : (v => v);
        return {major: ticks.major.map(f), major_labels: ticks.majorLabels.slice(), minor: ticks.minor.map(f),
                minor_labels: ticks.minorLabels.slice()};
      };
      drawn.ticks = {x: toData(xTicks, xa.log), y: toData(yTicks, ya.log), y2: y2a ? toData(y2Ticks, y2a.log) : null};
      drawn.labels = {x: xa.text, y: ya.text, y2: y2a ? y2a.text : '', title};
      drawn.scales = {x: xa.scale, y: ya.scale, y2: y2a ? y2a.scale : 1};
      finishDraw();
    }

    // polar mode: series are (r cos a, r sin a) of a pattern normalised to 1; a square view of +-POLAR_RANGE with
    // rings and spokes instead of axes (no zoom: the view stays fixed)
    function drawPolar() {
      const tickPx = style.tick_label_size * PX_PER_PT, titlePx = style.title_size * PX_PER_PT;
      const legendPx = style.legend_size * PX_PER_PT;
      const title = style.title || opts.title;
      const top0 = PAD + (title ? titlePx * 1.5 : 0);
      const side = Math.min(cssW - 2 * PAD, cssH - top0 - PAD);
      if (!(side > 10)) { rect = null; finishDraw(); return; }
      const left = (cssW - side) / 2, top = top0 + (cssH - top0 - PAD - side) / 2;
      rect = {left, top, w: side, h: side};
      view.x = [-POLAR_RANGE, POLAR_RANGE]; view.y = [-POLAR_RANGE, POLAR_RANGE]; view.y2 = null;
      const X = v => left + (v + POLAR_RANGE) / (2 * POLAR_RANGE) * side;
      const Y = v => top + (1 - (v + POLAR_RANGE) / (2 * POLAR_RANGE)) * side;
      const unit = side / (2 * POLAR_RANGE);
      ctx.strokeStyle = theme.grid; ctx.lineWidth = 1; ctx.setLineDash([]);
      ctx.beginPath();
      for (const r of POLAR_RINGS) { ctx.moveTo(X(r), Y(0)); ctx.arc(X(0), Y(0), r * unit, 0, 2 * Math.PI); }
      for (let deg = 0; deg < 360; deg += POLAR_SPOKE_DEG) {
        const a = deg * Math.PI / 180;
        ctx.moveTo(X(0), Y(0)); ctx.lineTo(X(Math.cos(a)), Y(Math.sin(a)));
      }
      ctx.stroke();
      ctx.fillStyle = theme.muted; ctx.font = `${tickPx}px ${theme.font}`;
      ctx.textAlign = 'left'; ctx.textBaseline = 'bottom';
      const ringAngle = 80 * Math.PI / 180;
      for (const r of POLAR_RINGS) ctx.fillText(String(r), X(r * Math.cos(ringAngle)), Y(r * Math.sin(ringAngle)));
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      for (let deg = 0; deg < 360; deg += POLAR_SPOKE_DEG) {
        const a = deg * Math.PI / 180;
        ctx.fillText(`${deg}°`, X(1.13 * Math.cos(a)), Y(1.13 * Math.sin(a)));
      }
      const xa = {range: view.x};
      const visible = visibleSeries();
      ctx.save();
      ctx.beginPath(); ctx.rect(left, top, side, side); ctx.clip();
      for (const entry of visible) drawSeries(entry, xa, X, Y);
      ctx.restore();
      if (title) {
        ctx.fillStyle = theme.fg; ctx.font = `${titlePx}px ${theme.font}`;
        ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(title, cssW / 2, PAD + titlePx * 0.6);
      }
      const legend = legendSize(legendPx);
      drawn.legendHits = [];
      drawn.legend = legend ? drawLegend(legend, legendPx, visible, X, {left: Y}) : 'none';
      drawn.ticks = {x: null, y: null, y2: null};
      drawn.labels = {x: '', y: '', y2: '', title};
      drawn.scales = {x: 1, y: 1, y2: 1};
      finishDraw();
    }

    function finishDraw() {
      drawOverlay();
      if (changed) {
        changed = false;
        const state = viewState();
        for (const fn of listeners.change.slice()) fn(state);
      }
    }

    function drawSeries(entry, xa, X, Y) {
      const xs = transformed(entry, 'x'), ys = transformed(entry, 'y').values;
      const xv = xs.values;
      const n = xv.length;
      let i0 = 0, i1 = n - 1;
      if (xs.monotone && n) {
        i0 = Math.max(0, lowerBound(xv, xa.range[0]) - 1);
        i1 = Math.min(n - 1, lowerBound(xv, xa.range[1]));
      }
      const clamp = v => (v < -1e6 ? -1e6 : v > 1e6 ? 1e6 : v);
      const dash = DASHES[entry.dash];
      ctx.strokeStyle = entry.color; ctx.fillStyle = entry.color;
      ctx.lineWidth = entry.width; ctx.lineJoin = 'round'; ctx.lineCap = 'butt';
      if (dash) {
        ctx.setLineDash(dash.map(d => d * entry.width));
        ctx.beginPath();
        const count = i1 - i0 + 1;
        if (xs.monotone && count > 2 * rect.w * dpr) {   // min / max per device pixel column
          let col = NaN, fx = 0, lx = 0, first = 0, last = 0, mn = 0, mx = 0, pen = false;
          const flush = () => {
            if (Number.isNaN(col)) return;
            if (pen) ctx.lineTo(fx, first); else { ctx.moveTo(fx, first); pen = true; }
            if (mn !== mx) { ctx.lineTo(fx, mn); ctx.lineTo(fx, mx); }
            ctx.lineTo(lx, last);
          };
          for (let i = i0; i <= i1; i++) {
            const yv = ys[i];
            if (!Number.isFinite(yv)) { flush(); col = NaN; pen = false; continue; }
            const px = X(xv[i]), py = clamp(Y(yv));
            const c = Math.floor(px * dpr);
            if (c !== col) { flush(); col = c; fx = lx = px; first = last = mn = mx = py; }
            else { lx = px; last = py; if (py < mn) mn = py; if (py > mx) mx = py; }
          }
          flush();
        } else {
          let pen = false;
          for (let i = i0; i <= i1; i++) {
            const xv_ = xv[i], yv = ys[i];
            if (!Number.isFinite(xv_) || !Number.isFinite(yv)) { pen = false; continue; }
            const px = clamp(X(xv_)), py = clamp(Y(yv));
            if (pen) ctx.lineTo(px, py); else { ctx.moveTo(px, py); pen = true; }
          }
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
      if (entry.marker) {
        const r = entry.markerSize / 2;
        const stride = Math.max(1, Math.ceil((i1 - i0 + 1) / MAX_MARKERS));
        ctx.beginPath();
        for (let i = i0; i <= i1; i += stride) {
          const xv_ = xv[i], yv = ys[i];
          if (!Number.isFinite(xv_) || !Number.isFinite(yv)) continue;
          const px = X(xv_), py = Y(yv);
          if (px < rect.left - r || px > rect.left + rect.w + r || py < rect.top - r || py > rect.top + rect.h + r) continue;
          markerPath(ctx, entry.marker, px, py, r);
        }
        ctx.fill();
      }
    }

    function drawAxes(xa, ya, y2a, xTicks, yTicks, y2Ticks, X, Ys, tickPx, labelPx, tickLen, out) {
      const {left, top, w, h} = rect;
      const right = left + w, bottom = top + h;
      const inward = style.tick_direction === 'in' ? 1 : -1;
      const minorLen = tickLen * 2 / 3;   // viz.curve_figure _MINOR_TICK_LENGTH
      ctx.strokeStyle = theme.fg; ctx.lineWidth = Math.max(1, style.axis_width * PX_PER_PT); ctx.setLineDash([]);
      ctx.beginPath();
      const sides = {bottom: true, left: true, top: style.boxed, right: style.boxed || !!y2a};
      if (sides.bottom) { ctx.moveTo(left, bottom + 0.5); ctx.lineTo(right, bottom + 0.5); }
      if (sides.top) { ctx.moveTo(left, top + 0.5); ctx.lineTo(right, top + 0.5); }
      if (sides.left) { ctx.moveTo(left - 0.5, top); ctx.lineTo(left - 0.5, bottom); }
      if (sides.right) { ctx.moveTo(right + 0.5, top); ctx.lineTo(right + 0.5, bottom); }
      ctx.stroke();
      ctx.lineWidth = Math.max(1, style.tick_width * PX_PER_PT);
      ctx.beginPath();
      const hTicks = (ticks, y, dir) => {   // dir +1: inward is up (bottom edge)
        for (const [values, len] of [[ticks.major, tickLen], [ticks.minor, minorLen]]) {
          for (const v of values) {
            const p = Math.round(X(v)) + 0.5;
            ctx.moveTo(p, y); ctx.lineTo(p, y - dir * inward * len);
          }
        }
      };
      const vTicks = (ticks, Y, x, dir) => {   // dir +1: inward is right (left edge)
        for (const [values, len] of [[ticks.major, tickLen], [ticks.minor, minorLen]]) {
          for (const v of values) {
            const p = Math.round(Y(v)) + 0.5;
            ctx.moveTo(x, p); ctx.lineTo(x + dir * inward * len, p);
          }
        }
      };
      hTicks(xTicks, bottom, 1);
      if (style.boxed) hTicks(xTicks, top, -1);
      vTicks(yTicks, Ys.left, left, 1);
      if (y2a) vTicks(y2Ticks, Ys.right, right, -1);
      else if (style.boxed) vTicks(yTicks, Ys.left, right, -1);
      ctx.stroke();

      ctx.fillStyle = theme.fg; ctx.font = `${tickPx}px ${theme.font}`;
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      const pairs = ticks => ticks.major.map((v, i) => [v, ticks.majorLabels[i]])
        .concat(ticks.minor.map((v, i) => [v, ticks.minorLabels[i]])).filter(pair => pair[1]);
      for (const [v, text] of pairs(xTicks)) ctx.fillText(text, X(v), bottom + out + 3);
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      for (const [v, text] of pairs(yTicks)) ctx.fillText(text, left - out - 4, Ys.left(v));
      let yLabelX = left - out - 4;
      ctx.font = `${tickPx}px ${theme.font}`;
      yLabelX -= Math.max(0, ...pairs(yTicks).map(pair => ctx.measureText(pair[1]).width));
      if (y2a) {
        ctx.textAlign = 'left';
        for (const [v, text] of pairs(y2Ticks)) ctx.fillText(text, right + out + 4, Ys.right(v));
      }
      ctx.font = `${labelPx}px ${theme.font}`;
      if (xa.text) {
        ctx.textAlign = 'center'; ctx.textBaseline = 'top';
        ctx.fillText(xa.text, left + w / 2, bottom + out + 3 + tickPx * 1.3);
      }
      if (ya.text) {
        ctx.save(); ctx.translate(yLabelX - labelPx * 0.3, top + h / 2); ctx.rotate(-Math.PI / 2);
        ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(ya.text, 0, 0); ctx.restore();
      }
      if (y2a && y2a.text) {
        ctx.font = `${tickPx}px ${theme.font}`;
        const widest = Math.max(0, ...pairs(y2Ticks).map(pair => ctx.measureText(pair[1]).width));
        ctx.font = `${labelPx}px ${theme.font}`;
        ctx.save(); ctx.translate(right + out + 4 + widest + labelPx * 0.3, top + h / 2); ctx.rotate(Math.PI / 2);
        ctx.textAlign = 'center'; ctx.textBaseline = 'bottom'; ctx.fillText(y2a.text, 0, 0); ctx.restore();
      }
    }

    function legendOrigin(corner, size) {
      const gap = 10;   // gui plot_controls _LEGEND_GAP
      const x = corner.endsWith('left') ? rect.left + gap : rect.left + rect.w - gap - size.w;
      const y = corner.startsWith('upper') ? rect.top + gap : rect.top + rect.h - gap - size.h;
      return [x, y];
    }

    function bestCorner(size, visible, X, Ys) {   // the corner covering the fewest sampled points
      const samples = [];
      for (const entry of visible) {
        const xv = transformed(entry, 'x').values, yv = transformed(entry, 'y').values;
        const Y = Ys[entry.axis] || Ys.left;
        const stride = Math.max(1, Math.floor(xv.length / 400));
        for (let i = 0; i < xv.length; i += stride) samples.push([X(xv[i]), Y(yv[i])]);
      }
      let best = CORNERS[0], fewest = Infinity;
      for (const corner of CORNERS) {
        const [x0, y0] = legendOrigin(corner, size);
        let count = 0;
        for (const [px, py] of samples) if (px >= x0 && px <= x0 + size.w && py >= y0 && py <= y0 + size.h) count++;
        if (count < fewest) { fewest = count; best = corner; }
      }
      return best;
    }

    function drawLegend(size, legendPx, visible, X, Ys) {
      let location = style.legend_location, x0, y0;
      if (location === 'outside right') {
        x0 = cssW - PAD - size.w; y0 = rect.top;
      } else {
        if (location === 'best') location = bestCorner(size, visible, X, Ys);
        [x0, y0] = legendOrigin(location, size);
      }
      ctx.save();
      ctx.globalAlpha = 0.85; ctx.fillStyle = theme.bg; ctx.fillRect(x0, y0, size.w, size.h);
      ctx.globalAlpha = 1; ctx.strokeStyle = theme.grid; ctx.lineWidth = 1;
      ctx.strokeRect(x0 + 0.5, y0 + 0.5, size.w - 1, size.h - 1);
      ctx.font = `${legendPx}px ${theme.font}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
      size.entries.forEach((entry, index) => {
        const y = y0 + 3 + (index + 0.5) * size.row;
        const off = hidden.has(entry.name);
        ctx.globalAlpha = off ? 0.35 : 1;
        const dash = DASHES[entry.dash];
        ctx.strokeStyle = entry.color; ctx.fillStyle = entry.color;
        if (dash) {
          ctx.lineWidth = entry.width; ctx.setLineDash(dash.map(d => d * entry.width));
          ctx.beginPath(); ctx.moveTo(x0 + 6, y); ctx.lineTo(x0 + 30, y); ctx.stroke(); ctx.setLineDash([]);
        }
        if (entry.marker) { ctx.beginPath(); markerPath(ctx, entry.marker, x0 + 18, y, entry.markerSize / 2); ctx.fill(); }
        ctx.fillStyle = off ? theme.muted : theme.fg;
        ctx.fillText(entry.name, x0 + 36, y);
        drawn.legendHits.push({x: x0, y: y - size.row / 2, w: size.w, h: size.row, name: entry.name});
      });
      ctx.restore();
      return location;
    }

    // ---- overlay: hover readout, box zoom ----
    function nearest(mx, my) {
      if (!rect || !view.x) return null;
      const span = view.x[1] - view.x[0];
      const toX = v => rect.left + (v - view.x[0]) / span * rect.w;
      let best = null, bestD = HOVER_RADIUS * HOVER_RADIUS;
      for (const entry of visibleSeries()) {
        const range = entry.axis === 'right' ? view.y2 : view.y;
        if (!range) continue;
        const toY = v => rect.top + (1 - (v - range[0]) / (range[1] - range[0])) * rect.h;
        const xs = transformed(entry, 'x'), ys = transformed(entry, 'y').values, xv = xs.values;
        let i0 = 0, i1 = xv.length - 1;
        if (xs.monotone) {
          const dx = HOVER_RADIUS / rect.w * span, x = view.x[0] + (mx - rect.left) / rect.w * span;
          i0 = lowerBound(xv, x - dx); i1 = Math.min(xv.length - 1, lowerBound(xv, x + dx));
        }
        for (let i = i0; i <= i1; i++) {
          const px = toX(xv[i]) - mx, py = toY(ys[i]) - my;
          const d = px * px + py * py;
          if (d < bestD) { bestD = d; best = {entry, i, px: px + mx, py: py + my}; }
        }
      }
      return best;
    }

    function drawOverlay() {
      octx.setTransform(1, 0, 0, 1, 0, 0);
      octx.clearRect(0, 0, overlay.width, overlay.height);
      if (!rect || !theme) return;
      octx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (drag && drag.kind === 'box') {
        const x = Math.min(drag.x0, drag.x1), y = Math.min(drag.y0, drag.y1);
        octx.fillStyle = theme.accent; octx.globalAlpha = 0.15;
        octx.fillRect(x, y, Math.abs(drag.x1 - drag.x0), Math.abs(drag.y1 - drag.y0));
        octx.globalAlpha = 1; octx.strokeStyle = theme.accent; octx.lineWidth = 1;
        octx.strokeRect(x + 0.5, y + 0.5, Math.abs(drag.x1 - drag.x0), Math.abs(drag.y1 - drag.y0));
        return;
      }
      if (!hover || drag) return;
      const hit = nearest(hover.x, hover.y);
      if (!hit) return;
      const {entry, i, px, py} = hit;
      octx.strokeStyle = theme.muted; octx.lineWidth = 1; octx.setLineDash([3, 3]);
      octx.beginPath();
      octx.moveTo(Math.round(px) + 0.5, rect.top); octx.lineTo(Math.round(px) + 0.5, rect.top + rect.h);
      octx.moveTo(rect.left, Math.round(py) + 0.5); octx.lineTo(rect.left + rect.w, Math.round(py) + 0.5);
      octx.stroke(); octx.setLineDash([]);
      octx.fillStyle = entry.color; octx.beginPath(); octx.arc(px, py, 4, 0, 2 * Math.PI); octx.fill();
      octx.strokeStyle = theme.bg; octx.stroke();
      const unitY = entry.axis === 'right' ? opts.y2unit : opts.yunit;
      const lines = [entry.name || `series ${series.indexOf(entry) + 1}`,
                     `x = ${formatValue(entry.x[i], opts.xunit)}`, `y = ${formatValue(entry.y[i], unitY)}`];
      const fontPx = style.legend_size * PX_PER_PT + 1;
      octx.font = `${fontPx}px ${theme.font}`;
      const bw = Math.max(...lines.map(t => octx.measureText(t).width)) + 12, bh = lines.length * fontPx * 1.3 + 8;
      let bx = px + 12, by = py - bh - 8;
      if (bx + bw > cssW - 2) bx = px - 12 - bw;
      if (by < 2) by = py + 12;
      octx.globalAlpha = 0.92; octx.fillStyle = theme.bg; octx.fillRect(bx, by, bw, bh);
      octx.globalAlpha = 1; octx.strokeStyle = entry.color; octx.strokeRect(bx + 0.5, by + 0.5, bw - 1, bh - 1);
      octx.fillStyle = theme.fg; octx.textAlign = 'left'; octx.textBaseline = 'top';
      lines.forEach((t, k) => octx.fillText(t, bx + 6, by + 4 + k * fontPx * 1.3));
    }

    // ---- scheduling ----
    function requestDraw(change) {
      if (change) changed = true;
      if (!frame && !destroyed) frame = requestAnimationFrame(draw);
    }
    let overlayFrame = 0;
    function requestOverlay() {
      if (!overlayFrame && !destroyed) overlayFrame = requestAnimationFrame(() => { overlayFrame = 0; drawOverlay(); });
    }

    // ---- interaction ----
    function pointer(event) {
      const box = overlay.getBoundingClientRect();
      return {x: event.clientX - box.left, y: event.clientY - box.top};
    }

    function zoneAt(x, y) {
      if (!rect) return 'none';
      const inX = x >= rect.left && x <= rect.left + rect.w, inY = y >= rect.top && y <= rect.top + rect.h;
      if (inX && inY) return 'plot';
      if (inX && y > rect.top + rect.h) return 'x';
      if (inY && x < rect.left) return 'y';
      if (inY && x > rect.left + rect.w && view.y2) return 'y2';
      return 'none';
    }

    function setFraction(axis, start, f0, f1) {   // view[axis] = the fractions f0..f1 of the range `start`
      const [lo, hi] = start;
      const nlo = lo + f0 * (hi - lo), nhi = lo + f1 * (hi - lo);
      if (!validRange(nlo, nhi, axis === 'x' ? opts.xlog : opts.ylog)) return false;
      view[axis] = [nlo, nhi];
      return true;
    }

    function changeX(start, f0, f1) { if (setFraction('x', start, f0, f1)) auto.x = false; }
    function changeY(start, start2, f0, f1) {   // the right axis follows the left one (same fractions)
      if (!setFraction('y', start, f0, f1)) return;
      if (view.y2 && start2) setFraction('y2', start2, f0, f1);
      auto.y = false;
    }

    function legendHit(p) {
      return drawn.legendHits.find(hit => p.x >= hit.x && p.x <= hit.x + hit.w && p.y >= hit.y && p.y <= hit.y + hit.h);
    }

    function onWheel(event) {
      if (!rect) return;
      event.preventDefault();
      const p = pointer(event), zone = zoneAt(p.x, p.y);
      const delta = event.deltaY * (event.deltaMode === 1 ? 16 : event.deltaMode === 2 ? 400 : 1);
      const k = Math.exp(Math.max(-3, Math.min(3, delta * 0.0015)));
      const fx = (p.x - rect.left) / rect.w, fy = 1 - (p.y - rect.top) / rect.h;
      if (zone !== 'y' && zone !== 'y2') changeX(view.x, fx - fx * k, fx + (1 - fx) * k);
      if (zone !== 'x') changeY(view.y, view.y2, fy - fy * k, fy + (1 - fy) * k);
      requestDraw(true);
    }

    function onPointerDown(event) {
      if (!rect || event.button !== 0) return;
      const p = pointer(event);
      const hit = legendHit(p);
      if (hit) {
        if (hidden.has(hit.name)) hidden.delete(hit.name); else hidden.add(hit.name);
        requestDraw(true);
        return;
      }
      const zone = zoneAt(p.x, p.y);
      if (zone === 'none') return;
      overlay.setPointerCapture(event.pointerId);
      drag = {kind: event.shiftKey && zone === 'plot' ? 'box' : 'pan', zone, x0: p.x, y0: p.y, x1: p.x, y1: p.y,
              x: view.x.slice(), y: view.y.slice(), y2: view.y2 ? view.y2.slice() : null};
      requestOverlay();
    }

    function onPointerMove(event) {
      const p = pointer(event);
      hover = p;
      if (!drag) { requestOverlay(); return; }
      drag.x1 = p.x; drag.y1 = p.y;
      if (drag.kind === 'box') { requestOverlay(); return; }
      const fx = (p.x - drag.x0) / rect.w, fy = (p.y - drag.y0) / rect.h;
      if (drag.zone !== 'y' && drag.zone !== 'y2') changeX(drag.x, -fx, 1 - fx);
      if (drag.zone !== 'x') changeY(drag.y, drag.y2, fy, 1 + fy);
      requestDraw(true);
    }

    function onPointerUp(event) {
      if (!drag) return;
      const box = drag;
      drag = null;
      if (overlay.hasPointerCapture(event.pointerId)) overlay.releasePointerCapture(event.pointerId);
      if (box.kind === 'box' && Math.abs(box.x1 - box.x0) > 3 && Math.abs(box.y1 - box.y0) > 3) {
        const fx0 = (Math.min(box.x0, box.x1) - rect.left) / rect.w, fx1 = (Math.max(box.x0, box.x1) - rect.left) / rect.w;
        const fy0 = 1 - (Math.max(box.y0, box.y1) - rect.top) / rect.h, fy1 = 1 - (Math.min(box.y0, box.y1) - rect.top) / rect.h;
        changeX(box.x, fx0, fx1);
        changeY(box.y, box.y2, fy0, fy1);
        requestDraw(true);
      }
      requestOverlay();
    }

    function onDoubleClick(event) {
      if (legendHit(pointer(event))) return;
      resetView();
    }

    function onLeave() { hover = null; requestOverlay(); }

    overlay.addEventListener('wheel', onWheel, {passive: false});
    overlay.addEventListener('pointerdown', onPointerDown);
    overlay.addEventListener('pointermove', onPointerMove);
    overlay.addEventListener('pointerup', onPointerUp);
    overlay.addEventListener('pointercancel', onPointerUp);
    overlay.addEventListener('pointerleave', onLeave);
    overlay.addEventListener('dblclick', onDoubleClick);
    const resizeObserver = new ResizeObserver(() => requestDraw(false));
    resizeObserver.observe(wrap);
    // theme switches (app.js sets <html data-theme>) and the OS colour scheme
    const themeObserver = new MutationObserver(() => requestDraw(false));
    themeObserver.observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme', 'class', 'style']});
    const schemeQuery = window.matchMedia('(prefers-color-scheme: dark)');
    const onScheme = () => requestDraw(false);
    schemeQuery.addEventListener('change', onScheme);
    window.addEventListener('resize', onScheme);   // devicePixelRatio changes (browser zoom, other screen)

    // ---- API ----
    function setOptions(changes) {
      checkKeys(changes, OPTION_KEYS, 'option');
      for (const [key, value] of Object.entries(changes)) {
        if (key === 'style') { checkStyle(value); continue; }
        if (['xlog', 'ylog', 'legend', 'polar'].includes(key)) {
          if (typeof value !== 'boolean') fail(`option ${key} must be a boolean`);
        } else if (typeof value !== 'string') fail(`option ${key} must be a string`);
      }
      if ('xlog' in changes && changes.xlog !== opts.xlog) { auto.x = true; view.x = null; }
      if ('ylog' in changes && changes.ylog !== opts.ylog) { auto.y = true; view.y = null; view.y2 = null; }
      Object.assign(opts, changes);
      if ('style' in changes) style = Object.assign({}, DEFAULT_STYLE, changes.style);
      requestDraw(true);
    }

    function setSeries(list) {
      if (!Array.isArray(list)) fail('setSeries needs an array');
      series = list.map((item, index) => {
        checkKeys(item, SERIES_KEYS, 'series');
        const name = item.name === undefined || item.name === null ? '' : String(item.name);
        const x = toFloat64(item.x, `series '${name}' x`), y = toFloat64(item.y, `series '${name}' y`);
        if (x.length !== y.length) fail(`series '${name}': x has ${x.length} values, y ${y.length}`);
        const dash = item.dash === undefined || item.dash === '' ? 'solid' : item.dash;
        if (!(dash in DASHES)) fail(`series '${name}': dash must be one of ${Object.keys(DASHES).join(', ')}`);
        const marker = item.marker || '';
        if (marker && !MARKERS.includes(marker)) fail(`series '${name}': marker must be one of ${MARKERS.join(', ')}`);
        if (dash === 'none' && !marker) fail(`series '${name}': no line and no marker`);
        const axis = item.axis || 'left';
        if (axis !== 'left' && axis !== 'right') fail(`series '${name}': axis must be 'left' or 'right'`);
        const width = item.width === undefined ? 2 : +item.width;
        const markerSize = item.markerSize === undefined ? 5 : +item.markerSize;   // gui POINT_OPTIONS symbolSize
        if (!(width > 0) || !(markerSize > 0)) fail(`series '${name}': width and markerSize must be > 0`);
        return {name, x, y, color: item.color || SERIES_COLORS[index % SERIES_COLORS.length], width, dash, marker,
                markerSize, axis, cache: {}};
      });
      requestDraw(true);
    }

    function viewState() {
      ensureRanges();
      const toData = (range, log) => (range ? (log ? range.map(v => Math.pow(10, v)) : range.slice()) : null);
      return {xrange: toData(view.x, opts.xlog), yrange: toData(view.y, opts.ylog), y2range: toData(view.y2, opts.ylog),
              xlog: opts.xlog, ylog: opts.ylog,
              series: series.map(entry => ({name: entry.name, color: entry.color, width: entry.width,
                                            dash: entry.dash, marker: entry.marker, markerSize: entry.markerSize,
                                            axis: entry.axis, visible: !hidden.has(entry.name)})),
              labels: Object.assign({}, drawn.labels), scales: Object.assign({}, drawn.scales),
              ticks: Object.assign({}, drawn.ticks), size: {width: cssW, height: cssH}, legend: drawn.legend,
              style: Object.assign({}, style)};
    }

    function on(name, fn) {
      if (!(name in listeners)) fail(`unknown event '${name}'`);
      if (typeof fn !== 'function') fail('on needs a function');
      listeners[name].push(fn);
      return () => { const i = listeners[name].indexOf(fn); if (i >= 0) listeners[name].splice(i, 1); };
    }

    function resetView() {
      auto.x = true; auto.y = true;
      requestDraw(true);
    }

    function destroy() {
      destroyed = true;
      if (frame) cancelAnimationFrame(frame);
      if (overlayFrame) cancelAnimationFrame(overlayFrame);
      resizeObserver.disconnect();
      themeObserver.disconnect();
      schemeQuery.removeEventListener('change', onScheme);
      window.removeEventListener('resize', onScheme);
      listeners.change.length = 0;
      wrap.remove();
    }

    setOptions(options || {});
    return {setSeries, setOptions, viewState, on, resetView, destroy, redraw: () => requestDraw(false)};
  }

  window.OSPlot = {create, SERIES_COLORS, MARKERS, DASH_STYLES: Object.keys(DASHES), LEGEND_LOCATIONS};
})();
