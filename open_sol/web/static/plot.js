/* open_sol web GUI: self-contained canvas-2D curve plot (no CDN), the browser's gui.plot_view.ResultPlotView.
   API (other modules code against it; keep it):
     await OSPlot.load();   the definitions (GET /api/plot/controls: PlotStyle defaults, settings box tables, series
                            colours) before create / createControls / computeTicks (they fail loudly without)
     OSPlot.load(definitions)   without a server (the curve page, viz/curve_viewer.py, which embeds this file): at
                            once those of a page without a settings box, {defaults, choices, max_fixed_ticks,
                            series_colors}
     const store = OSPlot.styleStore(settingsKey, report)   the ONE shared style of a settings key (load() awaits the
                            definitions too; API at its definition)
     const plot = OSPlot.create(container, {xlabel, ylabel, y2label, xunit, yunit, y2unit, xlog, ylog, title,
                                            style, legend, polar, xinteger, readout, minleft, minright});
     xinteger: whole-number x ticks only (iteration / solve counts).
     readout: false: no value box at the pointer, the owner writes the values ('pointer' event, setCursor).
     minleft, minright: least margins beside the axes in px (stacked plots keep their axes in line: margins()).
     polar: a fixed square view of +-1.25 with rings / spokes instead of axes; series are (r cos a, r sin a)
     (the far-field pattern, gui.results_spectra._draw_polar). dash: solid | dash | dot | dashdot | dashdotdot | none.
     plot.setSeries([{name, label?, x, y, color?, width?, dash?, marker?, markerSize?, axis?: 'left'|'right'}]);
       name identifies a series (legend toggles, setVisible, viewState); label = its legend text (default name)
     plot.setOptions({...same keys as create...});
     plot.setVisible(name, visible)        hide / show a series (as a legend click; kept by name across setSeries)
     plot.setAxes({limits: {x: [lo|null, hi|null], y: [...]}, steps: {x, y}}) -> {x: ok, y: ok}
       fixed limits in data units (a missing side from the data bounds; kept across setSeries until changed, a
       mouse zoom moves them), major tick steps in the shown (prefixed) unit of a linear axis (0 = automatic; more
       than the definitions' max_fixed_ticks = automatic); ok false: lowest >= highest (ignored)
     plot.viewState() -> {xrange, yrange, y2range, xlog, ylog, series: [{name, label, color, width, dash, marker,
                          markerSize, axis, visible}], labels: {x, y, y2, title}, scales: {x, y, y2},
                          ticks: {x, y, y2} ({major, major_labels, minor, minor_labels} in data units, step: the
                          major spacing, minor_steps: the spacing of each minor tick's level (data units; log10 on
                          a log axis, 0 for its 1..9 level) | null),
                          size: {width, height} (CSS px), legend (drawn location | 'none'), style}
     const off = plot.on('change', fn);  fn(viewState) after a view / visibility / option / data change
     plot.on('hover', fn)   fn({name, index, x, y} | null): the nearest point under the pointer (data units) changed
     plot.on('pointer', fn) fn({name, index, px, py} | null): every move of the pointer over the axes (px, py: CSS px
                            in the plot) with the visible point nearest it at any distance (sorted x: at the pointer's x)
     plot.on('xrange', fn)  fn([lo, hi] | null): the USER zoomed / panned / reset x (null: automatic again); never
                            fired by setXRange, so linked plots set each other without echoes
     plot.setXRange([lo, hi] | null)   x view in data units (null: automatic), kept across setSeries as a user zoom
     plot.setCursor(x | null, marks)   a vertical line at x and a dot on each sorted-x series there (linked hover);
                                       marks {name: index}: the dots on those points instead
     plot.margins() -> {left, right}   the margins the texts need, in px (minleft / minright left out)
     plot.picture(ratio) -> canvas     the plot as shown with ratio pixels per CSS px, without the pointer's marks
     plot.resetView();  plot.destroy();
   Units: widths, marker sizes in CSS px (96 per inch); style sizes in pt (viz.curve_figure.PlotStyle names, so
   viewState().style goes to the export as is). Ranges are data units; log axes keep log10 view coordinates inside.
   A redraw (setSeries) keeps a user zoom per axis (the Qt rule); resetView / double click returns to the data.
   Mouse: wheel zoom (over an axis: that axis only), drag pan, shift+drag box zoom, double click reset, legend click
   toggles a series (kept by name across setSeries), hover shows the nearest point.
   Screen colours: the theme's, unless style.foreground / background differ from the PlotStyle defaults
   (OSPlot.ownColors(style), also the canvas').
   Export: POST /api/plot/export {view_state: plot.viewState(), series: [{name, x, y}], path, format}
   (web/plot_export.py -> viz.curve_figure.save_curve_figure, WYSIWYG); x / y as OSPlot.encodeArray (binary).
   Settings box: OSPlot.createControls(container, options) (the Qt PlotPanel tabs Axes / Curves / Labels / Exports;
   mode 'scene': the canvas Figure box; API at its definition). Axis ticks for another drawing (canvas.js):
   OSPlot.computeTicks(lo, hi, px, log, scale, text, minorTicks, fixedStep) and OSPlot.tickJson(ticks, log) (the
   export's / viewState's tick dict). */
(function () {
  'use strict';

  // GET /api/plot/controls (app_state.plot_style_form.controls_definitions): PlotStyle defaults, the settings box
  // tables, series colours (a series colour = its position in the plotted list); OSPlot.load() fetches it once
  let DEFS = null, defsPromise = null;
  const PX_PER_PT = 96 / 72;   // CSS px per pt (the export's size_inches = CSS px / 96)
  const SI_PREFIXES = ['y', 'z', 'a', 'f', 'p', 'n', 'µ', 'm', '', 'k', 'M', 'G', 'T', 'P', 'E', 'Z', 'Y'];
  const SUPERSCRIPTS = {'0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸',
                        '9': '⁹', '-': '⁻'};
  const MARKERS = ['o', 's', 't', 't1', 't2', 't3', 'd', '+', 'x', 'star'];   // pyqtgraph symbol names (plot_export maps)
  const DASHES = {solid: [], dash: [4, 2], dot: [1, 2], dashdot: [4, 2, 1, 2], dashdotdot: [4, 2, 1, 2, 1, 2],
                  opendash: [4, 5], opendot: [1, 4],   // over another curve, which stays seen (the curve page)
                  none: null};   // x line width; dashed lines get square caps (each dash one width longer, as Qt's default pen)
  const POLAR_RINGS = [0.25, 0.5, 0.75, 1.0];   // polar mode grid (gui.results_spectra._draw_polar): rings at r,
  const POLAR_SPOKE_DEG = 30;                    // spokes every 30 deg, labels at 80 deg / 1.13, view +-1.25
  const POLAR_RANGE = 1.25;
  const CORNERS = ['upper right', 'upper left', 'lower left', 'lower right'];
  const BEST_SAMPLES = 400;   // 'best' legend: points sampled along a shorter curve (gui _BEST_SAMPLES)
  const OPTION_KEYS = ['xlabel', 'ylabel', 'y2label', 'xunit', 'yunit', 'y2unit', 'xlog', 'ylog', 'title', 'style',
                       'legend', 'polar', 'xinteger', 'readout', 'minleft', 'minright'];
  const BOOLEAN_OPTIONS = ['xlog', 'ylog', 'legend', 'polar', 'xinteger', 'readout'];
  const NUMBER_OPTIONS = ['minleft', 'minright'];
  const SERIES_KEYS = ['name', 'label', 'x', 'y', 'color', 'width', 'dash', 'marker', 'markerSize', 'axis'];
  const TEXT_FILL_LIMITS = [[0, 0.8], [2, 0.6], [4, 0.4], [6, 0.2]];   // pyqtgraph: [texts drawn, fill]
  const LINE_HEIGHT = 1.17;   // Qt font line height per pixel size (ascent + descent)
  const PAD = 8;                 // px around the drawing
  const HOVER_RADIUS = 40;       // px: nearest point search radius of the readout
  const MAX_MARKERS = 20000;     // markers drawn per series and frame (strided above)
  const MAX_LOG10 = 300;

  function fail(message) { throw new Error(`OSPlot: ${message}`); }

  function load(definitions) {   // the definitions (once): await it before create / createControls / computeTicks
    if (definitions) {
      for (const key of ['defaults', 'choices', 'max_fixed_ticks', 'series_colors']) {
        if (!(key in definitions)) fail(`the definitions miss '${key}'`);
      }
      DEFS = definitions;
      defsPromise = Promise.resolve(DEFS);
    }
    if (!defsPromise) {
      defsPromise = OS.api('/api/plot/controls').then((reply) => {
        for (const key of ['defaults', 'groups', 'choices', 'line_choices', 'marker_choices', 'curve_columns',
                           'curve_defaults', 'size_editors', 'fonts', 'max_fixed_ticks', 'series_colors', 'tips']) {
          if (!(key in reply)) fail(`/api/plot/controls misses '${key}'`);
        }
        DEFS = reply;
        return reply;
      }).catch((error) => { defsPromise = null; throw error; });
    }
    return defsPromise;
  }

  function defs() {
    if (!DEFS) fail('the plot definitions are not loaded: await OSPlot.load() first');
    return DEFS;
  }

  // the stored style of a settings key as the shared editable object of every box / plot using it (the Qt
  // _SharedPlotStyle): {style (null until load), load(), set(changes), reset(names), on(fn) -> off}; an edit is stored
  // first (POST /api/settings merges per field, null = default), then every listener follows. report(text) shows a
  // failed store (the promise rejects too).
  const stores = new Map();
  function styleStore(key, report) {
    if (stores.has(key)) return stores.get(key);
    const store = {
      style: null, promise: null, listeners: [],
      load() {
        if (!this.promise) {
          this.promise = Promise.all([OS.api('/api/settings'), load()]).then(([reply]) => {
            this.accept(reply.settings[key]);
          }).catch((e) => { this.promise = null; throw e; });
        }
        return this.promise;
      },
      accept(stored) {
        if (!stored || typeof stored !== 'object') fail(`settings: ${key} is not an object`);
        this.style = Object.fromEntries(Object.entries(stored).filter(([, v]) => v !== null));
        for (const fn of this.listeners.slice()) fn(this.style);
      },
      async set(changes) {
        let reply;
        try { reply = await OS.post('/api/settings', {key, value: changes}); }
        catch (e) { if (report) report(`Plot settings: ${e.message}`); throw e; }
        this.accept(reply.value);
      },
      reset(names) { return this.set(Object.fromEntries(names.map((name) => [name, null]))); },
      on(fn) {
        this.listeners.push(fn);
        return () => { const i = this.listeners.indexOf(fn); if (i >= 0) this.listeners.splice(i, 1); };
      },
    };
    stores.set(key, store);
    return store;
  }

  function checkKeys(object, allowed, what) {
    if (object === null || typeof object !== 'object') fail(`${what} must be an object`);
    for (const key of Object.keys(object)) if (!allowed.includes(key)) fail(`unknown ${what} key '${key}'`);
  }

  function checkStyle(style) {
    const defaults = defs().defaults;
    checkKeys(style, Object.keys(defaults), 'style');
    for (const [key, value] of Object.entries(style)) {
      if (typeof value !== typeof defaults[key]) fail(`style.${key} must be a ${typeof defaults[key]}`);
      const choices = DEFS.choices[key];
      if (choices && !choices.some(([choice]) => choice === value)) {
        fail(`style.${key} must be one of ${choices.map(([choice]) => choice).join(', ')}`);
      }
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

  function monotoneStart(values) {   // index of the first finite value of a sorted x (binary search and column
    // decimation apply from it), -1 otherwise: finite and non-decreasing after a prefix of NaN / -inf (a log x of a
    // spectrum from 0 Hz: log10(0) is NaN)
    let i = 0;
    while (i < values.length && (Number.isNaN(values[i]) || values[i] === -Infinity)) i++;
    const start = i;
    for (; i < values.length; i++) {
      if (!Number.isFinite(values[i]) || (i > start && values[i] < values[i - 1])) return -1;
    }
    return start;
  }

  function atMostOneFinite(values) {   // stops at the second finite value (no filtered copy of a long curve)
    let n = 0;
    for (let i = 0; i < values.length; i++) if (Number.isFinite(values[i]) && ++n > 1) return false;
    return true;
  }

  function lowerBound(values, target) {   // first index whose value >= target (a NaN prefix counts as below)
    let lo = 0, hi = values.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (!(values[mid] >= target)) lo = mid + 1; else hi = mid; }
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

  // Tick texts: app_state.results_plots.axis_tick_strings (pyqtgraph's rule, the Qt plots'); plot_export writes the
  // Python texts and refuses an export whose drawn labels differ, so change both together
  function gFormat(value) {   // Python '%g' (6 significant digits)
    if (value === 0) return '0';
    const [mant, exp] = value.toExponential(5).split('e');
    const power = Number(exp);
    const trimmed = (text) => (text.includes('.') ? text.replace(/0+$/, '').replace(/\.$/, '') : text);
    if (power < -4 || power >= 6) return `${trimmed(mant)}e${power < 0 ? '-' : '+'}${String(Math.abs(power)).padStart(2, '0')}`;
    return trimmed(value.toFixed(5 - power));
  }

  const TICK_EXTRA_PLACES = 3;   // results_plots.TICK_EXTRA_PLACES

  function tickPlaces(step) {   // results_plots.tick_places: the decimals of the step itself (2.5 -> 1)
    if (!(step > 0)) return 0;
    let places = Math.max(0, Math.ceil(-Math.log10(step) - 1e-9));
    for (let extra = 0; extra < TICK_EXTRA_PLACES; extra++) {
      const scaled = step * Math.pow(10, places);
      if (Math.abs(scaled - Math.round(scaled)) <= 1e-6 * scaled) break;
      places++;
    }
    return places;
  }

  function linearLabel(value, step) {   // value and step in shown units (x scale)
    step = Math.abs(step);
    const places = tickPlaces(step);
    if (Math.abs(value) < 1e-6 * step) value = 0;
    const abs = Math.abs(value);
    return value === 0 || abs < 1e-3 || abs >= 1e4 ? gFormat(value) : value.toFixed(places);
  }

  function logLabel(value) {   // log10 view coordinate -> 10ⁿ / m·10ⁿ (canvas_field.log_tick_strings)
    let power = Math.floor(value), mantissa = Math.round(Math.pow(10, value - power));
    if (mantissa >= 10) { mantissa = 1; power += 1; }
    const decade = `10${power < 0 ? '⁻' : ''}${superscript(Math.abs(power))}`;
    return mantissa === 1 ? decade : `${mantissa}·${decade}`;
  }

  /* pyqtgraph 0.14 AxisItem.tickSpacing (tick density 1, maxTickLevel 2): spacings [major, minor, extra?] of a view
     range `span` drawn over px pixels */
  function pgSpacings(span, px) {
    const majorMax = span / Math.max(2.25, 2.25 * Math.sqrt(px / 300));
    const exp2 = Math.floor(Math.log2(majorMax)) + 1;   // frexp's exponent
    let unit = Math.pow(10, Math.floor((exp2 - 1) / 3.32192809488736) - 1), factor = 10;
    if (100 * unit <= majorMax) unit *= 10;
    else for (factor of [50, 20, 10]) if (factor * unit <= majorMax) break;
    const minorMin = 2 * span / px;   // at most one minor tick per two pixels
    let minor = 0, extra = 0;
    for (const f of (factor === 10 ? [5, 10] : [10, 20, 50])) { minor = f * unit; if (minor >= minorMin) break; }
    for (const f of {10: [1, 2, 5, 10], 20: [2, 5, 10, 20], 50: [5, 10, 50]}[factor]) {
      extra = f * unit;
      if (extra >= minorMin || extra === minor) break;
    }
    return extra < minor ? [factor * unit, minor, extra] : [factor * unit, minor];
  }

  function nextStep(step) {   // 1 -> 2 -> 5 -> 10
    const lead = Math.round(step / Math.pow(10, Math.floor(Math.log10(step) + 1e-9)));
    return step * (lead === 2 ? 2.5 : 2);
  }

  /* gui _ArticleAxis._uncrowded_levels: an automatic linear major step raised along 1-2-5 until its labels sit
     apart (label width, or the line height on a vertical axis, plus 0.6 line heights); raised -> [step, step / 4|5] */
  function uncrowded(spacings, lo, hi, px, scale, text) {
    let step = spacings[0], raised = false;
    for (let attempt = 0; attempt < 64; attempt++) {
      const first = Math.ceil(lo / step), last = Math.floor(hi / step);
      if (last - first < 1) break;
      let labelPx = text.line;
      if (!text.vertical) {
        labelPx = 0;
        for (let k = first; k <= last; k++) {
          labelPx = Math.max(labelPx, text.width(linearLabel(k * step * scale, step * scale)));
        }
      }
      if (step * px / (hi - lo) >= labelPx + 0.6 * text.line) break;
      step = nextStep(step);
      raised = true;
    }
    if (!raised) return spacings;
    const lead = Math.round(step / Math.pow(10, Math.floor(Math.log10(step) + 1e-9)));
    return [step, step / (lead === 2 ? 4 : 5)];
  }

  /* Ticks of an axis as the Qt plots draw them (pyqtgraph AxisItem + gui _ArticleAxis): view range lo..hi (log10 on
     a log axis) over px pixels; text = {width(text) px, line: line height px, vertical}. Levels: the user's step
     and a fifth of it (at most max_fixed_ticks major ticks), else pgSpacings (linear: uncrowded); each level
     without the values of coarser ones; a log axis keeps the levels of whole decades and, under three of them, adds
     1..9 per decade. Without minor ticks only the first level. Labels per level with that level's step while the
     text drawn so far fills less of the axis than TEXT_FILL_LIMITS allow (the first level always). Level 0 is
     major; the finer levels are minor (positions of major ticks dropped; minorSteps / minorLevels per tick). */
  function computeTicks(lo, hi, px, log, scale, text, minorTicks, fixedStep) {
    const ticks = {major: [], majorLabels: [], minor: [], minorLabels: [], minorSteps: [], minorLevels: [], step: 0};
    const span = hi - lo;
    if (!(span > 0) || !(px > 0)) return ticks;
    let spacings;
    if (!log && fixedStep > 0 && span <= defs().max_fixed_ticks * fixedStep) spacings = [fixedStep, fixedStep / 5];
    else {
      spacings = pgSpacings(span, px);
      if (!log) spacings = uncrowded(spacings, lo, hi, px, scale, text);
    }
    let levels = [];
    for (const spacing of spacings) {   // pyqtgraph tickValues: without values within spacing / 100 of coarser ones
      const values = [];
      for (let k = Math.ceil(lo / spacing); k * spacing <= hi; k++) {
        const v = k * spacing;
        if (!levels.some(([coarse]) => Math.abs(v - Math.round(v / coarse) * coarse) <= spacing * 0.01)) values.push(v);
      }
      levels.push([spacing, values]);
    }
    if (log) {   // pyqtgraph logTickValues
      levels = levels.filter(([spacing]) => spacing >= 1);
      if (levels.length < 3) {
        const values = [];
        for (let n = Math.floor(lo); n < Math.ceil(hi); n++) {
          for (let k = 1; k <= 9; k++) { const v = n + Math.log10(k); if (v > lo && v < hi) values.push(v); }
        }
        levels.push([0, values]);
      }
    }
    if (!minorTicks) levels = levels.slice(0, 1);
    if (!levels.length) return ticks;
    const texts = [];
    let fill = 0, drawnCount = 0;
    for (let i = 0; i < Math.min(levels.length, 3); i++) {   // pyqtgraph generateDrawSpecs (maxTextLevel 2)
      const [spacing, values] = levels[i];
      const strings = log ? values.map(logLabel) : values.map(v => linearLabel(v * scale, spacing * scale));
      if (!strings.length) continue;
      for (const string of strings) fill += text.vertical ? 0.8 * text.line : text.width(string);
      if (i > 0 && TEXT_FILL_LIMITS.some(([count, limit]) => drawnCount >= count && fill / px >= limit)) break;
      texts[i] = strings;
      drawnCount += strings.length;
    }
    const [step, major] = levels[0];
    ticks.step = step;
    ticks.major = major;
    ticks.majorLabels = texts[0] || major.map(() => '');
    const tolerance = 1e-4 * span;
    for (let i = 1; i < levels.length; i++) {
      const [spacing, values] = levels[i];
      values.forEach((v, j) => {
        if (major.some(m => Math.abs(m - v) <= tolerance)) return;   // a log 1..9 level repeats the decades
        ticks.minor.push(v); ticks.minorLabels.push(texts[i] ? texts[i][j] : '');
        ticks.minorSteps.push(spacing); ticks.minorLevels.push(i);
      });
    }
    return ticks;
  }

  /* the screen draws in the style's colours only when they differ from the PlotStyle defaults (else the theme's) */
  function ownColors(style) {
    const defaults = defs().defaults;
    return style.background !== defaults.background || style.foreground !== defaults.foreground;
  }

  /* the export's tick dict (plot_export.drawn_axis_ticks) of computeTicks' ticks: data units (10 ** v on a log axis) */
  function tickJson(ticks, log) {
    const f = log ? (v => Math.pow(10, v)) : (v => v);
    return {major: ticks.major.map(f), major_labels: ticks.majorLabels.slice(), minor: ticks.minor.map(f),
            minor_labels: ticks.minorLabels.slice(), step: ticks.step, minor_steps: ticks.minorSteps.slice()};
  }

  /* auto range: the data plus pyqtgraph's ViewBox.suggestPadding per side (1 / sqrt(view px), within 2..10 %) over
     px pixels; a point gets a tenth of its value (a unit at 0, a decade on a log axis) around it */
  function padded(bounds, log, px) {
    if (!bounds) return [0, 1];   // no data: one unit (one decade on a log axis)
    let [lo, hi] = bounds;
    if (hi - lo <= Math.max(Math.abs(lo), Math.abs(hi)) * 1e-12) {
      const half = log ? 0.5 : (lo === 0 ? 1 : Math.abs(lo) * 0.1);
      return [lo - half, hi + half];
    }
    const pad = (px > 0 ? Math.min(0.1, Math.max(0.02, 1 / Math.sqrt(px))) : 0.02) * (hi - lo);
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
      case 'star': {
        for (let k = 0; k < 10; k++) {
          const a = -Math.PI / 2 + k * Math.PI / 5, rr = k % 2 ? r * 0.45 : r;
          if (k) ctx.lineTo(x + rr * Math.cos(a), y + rr * Math.sin(a)); else ctx.moveTo(x + rr * Math.cos(a), y + rr * Math.sin(a));
        }
        ctx.closePath(); break; }
      default: fail(`unknown marker '${kind}'`);
    }
  }

  function create(container, options) {
    if (!(container instanceof HTMLElement)) fail('create needs a container element');
    const opts = {xlabel: '', ylabel: '', y2label: '', xunit: '', yunit: '', y2unit: '', xlog: false, ylog: false,
                  title: '', style: {}, legend: true, polar: false, xinteger: false, readout: true, minleft: 0,
                  minright: 0};
    const DEFAULTS = defs().defaults;
    let style = Object.assign({}, DEFAULTS);
    let series = [];                    // normalised entries (setSeries)
    const hidden = new Set();           // names toggled off in the legend (kept across setSeries)
    const view = {x: null, y: null, y2: null};   // view coordinates (log10 on a log axis)
    const auto = {x: true, y: true};    // false after a user zoom / pan: a redraw keeps the range
    const fixed = {limits: {x: [null, null], y: [null, null]}, steps: {x: 0, y: 0}};   // setAxes
    const listeners = {change: [], hover: [], pointer: [], xrange: []};
    let rect = null;                    // plot area {left, top, w, h} in CSS px (last draw)
    let drawn = {ticks: {x: null, y: null, y2: null}, labels: {x: '', y: '', y2: '', title: ''},
                 scales: {x: 1, y: 1, y2: 1}, legend: 'none', legendHits: []};
    let cssW = 0, cssH = 0, dpr = 1, frame = 0, changed = false, destroyed = false;
    let hover = null, drag = null;
    let cursor = null, marks = null;    // setCursor: an x (data units) marked from outside (linked hover), its points
    let pictureRatio = 0;               // > 0 while picture() draws: device px per CSS px
    let margins = {left: 0, right: 0};  // what the texts beside the axes need (last draw)
    let hovered = null;                 // the last 'hover' sent: {entry, i} | null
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
        const start = axis === 'x' ? monotoneStart(values) : -1;
        entry.cache[key] = {values, bounds: null, monotone: start >= 0, start};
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
      const px = rect ? (axis === 'x' ? rect.w : rect.h) : (axis === 'x' ? 0.85 * cssW : 0.8 * cssH);   // last layout
      return padded(merged, axis === 'x' ? opts.xlog : opts.ylog, px);
    }

    function dataBounds(axis) {   // bounds of the visible data of x / y (left), view coordinates; null without
      const bounds = [];
      for (const entry of visibleSeries()) {
        if (axis === 'y' && entry.axis !== 'left') continue;
        const b = pairBounds(entry, axis);
        if (b) bounds.push(b);
      }
      return bounds.length ? [Math.min(...bounds.map(b => b[0])), Math.max(...bounds.map(b => b[1]))] : null;
    }

    function fixedRange(axis) {   // view range of the axis's fixed limits (a missing side from the data), null if none
      const [lo, hi] = fixed.limits[axis];
      if (lo === null && hi === null) return null;
      const log = axis === 'x' ? opts.xlog : opts.ylog;
      const toView = v => (log ? (v > 0 ? Math.log10(v) : NaN) : v);
      const bounds = dataBounds(axis) || view[axis] || [0, 1];
      const range = [lo === null ? bounds[0] : toView(lo), hi === null ? bounds[1] : toView(hi)];
      return validRange(range[0], range[1], log) ? range : false;
    }

    function applyFixed() {   // the fixed limits after an edit or a data change (a mouse zoom moves them until then)
      for (const axis of ['x', 'y']) {
        const range = fixedRange(axis);
        if (range) { view[axis] = range; auto[axis] = false; }
      }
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
      const own = ownColors(style);
      return {bg: own ? style.background : cssVar(styles, ['--plot-bg', '--panel'], '#ffffff'),
              fg: own ? style.foreground : cssVar(styles, ['--plot-fg', '--ink'], '#16181d'),
              muted: cssVar(styles, ['--plot-muted', '--ink-3'], '#7c8494'),
              grid: cssVar(styles, ['--plot-grid', '--rule'], '#e2e5eb'),
              accent: cssVar(styles, ['--accent'], '#2f6fdf'),
              font: style.font_family || styles.fontFamily || 'sans-serif'};
    }

    function resizeCanvases() {
      const box = wrap.getBoundingClientRect();
      const ratio = pictureRatio || window.devicePixelRatio || 1;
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
        // pyqtgraph getSIPrefixEnableRanges: unitless axes are scaled only at most 1 or from 1e9
        const largest = Math.max(Math.abs(range[0]), Math.abs(range[1]));
        if (unit || largest <= 1 || largest >= 1e9) [scale, prefix] = siScale(largest);
      }
      let suffix = '';   // pyqtgraph AxisItem.labelString: '(µV/m)', unitless '(x0.001)'
      if (unit) suffix = `${prefix}${unit}`;
      else if (scale !== 1) suffix = `x${gFormat(1 / scale)}`;
      const text = suffix ? (label ? `${label} (${suffix})` : suffix) : label;
      return {axis, range, log, scale, text, unit};
    }

    function axisTicks(info, px, vertical, tickFontPx) {
      ctx.font = `${tickFontPx}px ${theme.font}`;
      const text = {width: t => ctx.measureText(t).width, line: LINE_HEIGHT * tickFontPx, vertical};
      const step = fixed.steps[info.axis === 'x' ? 'x' : 'y'];   // shown unit -> data units
      const ticks = computeTicks(info.range[0], info.range[1], px, info.log, info.log ? 1 : info.scale, text,
                                 style.minor_ticks, !info.log && info.axis !== 'y2' && step > 0 ? step / info.scale : 0);
      return info.axis === 'x' && opts.xinteger && !info.log ? integerTicks(ticks, info.scale) : ticks;
    }

    // option xinteger (counts: iteration / solve numbers): whole-number ticks only, each level's step at least 1 and
    // its drawn labels formatted again at that step ('2', not '2.0'), so viewState's steps format to the drawn labels
    function integerTicks(ticks, scale) {
      const whole = v => Math.abs(v - Math.round(v)) < 1e-9 * Math.max(1, Math.abs(v));
      const keep = ticks.major.map(whole), keepMinor = ticks.minor.map(whole);
      const pick = (values, flags) => values.filter((_, i) => flags[i]);
      const relabel = (labels, values, steps) => labels.map((text, i) => (text ? linearLabel(values[i] * scale,
                                                                                               steps[i] * scale) : ''));
      const step = Math.max(ticks.step, 1), major = pick(ticks.major, keep), minor = pick(ticks.minor, keepMinor);
      const minorSteps = pick(ticks.minorSteps, keepMinor).map(s => Math.max(s, 1));
      return {...ticks, major, majorLabels: relabel(pick(ticks.majorLabels, keep), major, major.map(() => step)),
              minor, minorLabels: relabel(pick(ticks.minorLabels, keepMinor), minor, minorSteps),
              minorSteps, minorLevels: pick(ticks.minorLevels, keepMinor), step};
    }

    function legendEntries() { return series.filter(entry => entry.label); }

    function legendSize(legendPx) {   // columns filled top to bottom (matplotlib's ncols order)
      const entries = legendEntries();
      if (!opts.legend || style.legend_location === 'none' || !entries.length) return null;
      ctx.font = `${legendPx}px ${theme.font}`;
      const columns = Math.max(1, Math.min(entries.length, style.legend_columns || 1));
      const rows = Math.ceil(entries.length / columns);
      const textW = Math.max(...entries.map(entry => ctx.measureText(entry.label).width));
      const row = legendPx * 1.4, colW = 6 + 24 + 6 + textW + 8;
      return {w: columns * colW, h: rows * row + 6, row, rows, colW, entries};
    }

    function draw() {
      frame = 0;
      if (destroyed) return;
      resizeCanvases();
      theme = readTheme();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.fillStyle = theme.bg;
      ctx.fillRect(0, 0, cssW + 1, cssH + 1);   // a rounded-up last pixel row too, whatever was there before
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
      margins = {left: PAD + (ya.text ? labelPx * 1.4 : 0) + widest(yTicks) + 4 + out,
                 right: (y2a ? PAD + (y2a.text ? labelPx * 1.4 : 0) + widest(y2Ticks) + 4 + out : PAD + 14)
                   + (outside ? legend.w + 8 : 0)};
      const left = Math.max(margins.left, opts.minleft), rightMargin = Math.max(margins.right, opts.minright);
      const w = cssW - left - rightMargin;
      if (!(w > 10)) { rect = null; finishDraw(); return; }
      rect = {left, top, w, h};
      const xTicks = axisTicks(xa, w, false, tickPx);
      const X = v => left + (v - xa.range[0]) / (xa.range[1] - xa.range[0]) * w;
      const Ys = {left: v => top + (1 - (v - ya.range[0]) / (ya.range[1] - ya.range[0])) * h,
                  right: y2a ? (v => top + (1 - (v - y2a.range[0]) / (y2a.range[1] - y2a.range[0])) * h) : null};

      if (style.grid) {   // the export's grid: foreground at grid_alpha
        ctx.save(); ctx.globalAlpha = Math.max(0.05, style.grid_alpha);
        ctx.strokeStyle = theme.fg; ctx.lineWidth = 1; ctx.setLineDash([]);
        ctx.beginPath();
        for (const v of xTicks.major) { const p = Math.round(X(v)) + 0.5; ctx.moveTo(p, top); ctx.lineTo(p, top + h); }
        for (const v of yTicks.major) { const p = Math.round(Ys.left(v)) + 0.5; ctx.moveTo(left, p); ctx.lineTo(left + w, p); }
        ctx.stroke(); ctx.restore();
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

      drawn.ticks = {x: tickJson(xTicks, xa.log), y: tickJson(yTicks, ya.log), y2: y2a ? tickJson(y2Ticks, y2a.log) : null};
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
      const square = rect;   // the legend goes in a corner of the whole area, off the rings (the Qt plot's)
      rect = {left: PAD, top: top0, w: cssW - 2 * PAD, h: cssH - top0 - PAD};
      drawn.legend = legend ? drawLegend(legend, legendPx, visible, X, {left: Y}) : 'none';
      rect = square;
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
        i0 = Math.max(xs.start, lowerBound(xv, xa.range[0]) - 1);
        i1 = Math.min(n - 1, lowerBound(xv, xa.range[1]));
      }
      const clamp = v => (v < -1e6 ? -1e6 : v > 1e6 ? 1e6 : v);
      const dash = DASHES[entry.dash];
      ctx.strokeStyle = entry.color; ctx.fillStyle = entry.color;
      ctx.lineWidth = entry.width; ctx.lineJoin = 'round'; ctx.lineCap = dash && dash.length ? 'square' : 'butt';
      if (dash) {
        ctx.setLineDash(dash.map(d => d * entry.width));
        ctx.beginPath();
        const count = i1 - i0 + 1;
        if (xs.monotone && count > 2 * rect.w * dpr) {
          // min / max per device pixel column (pyqtgraph clipToView + 'peak' downsampling): the tight loop compares
          // raw values against the column's end x; pixels are computed once per column (first, min, max, last)
          const perPixel = (xa.range[1] - xa.range[0]) / rect.w;   // data units per CSS px
          let open = false, end = -Infinity, firstI = 0, lastI = 0, mn = 0, mx = 0, pen = false;
          const flush = () => {
            if (!open) return;
            open = false;
            const fx = X(xv[firstI]), lx = X(xv[lastI]), first = clamp(Y(ys[firstI])), last = clamp(Y(ys[lastI]));
            if (pen) ctx.lineTo(fx, first); else { ctx.moveTo(fx, first); pen = true; }
            if (mn !== mx) { ctx.lineTo(fx, clamp(Y(mn))); ctx.lineTo(fx, clamp(Y(mx))); }
            ctx.lineTo(lx, last);
          };
          for (let i = i0; i <= i1; i++) {
            const yv = ys[i];
            if (!(yv > -Infinity && yv < Infinity)) { flush(); pen = false; continue; }   // NaN / inf: a gap
            const xv_ = xv[i];
            if (!open || xv_ >= end) {   // a new column: its end in data units
              flush();
              const c = Math.floor(X(xv_) * dpr);
              end = xa.range[0] + ((c + 1) / dpr - rect.left) * perPixel;
              open = true; firstI = lastI = i; mn = mx = yv;
            } else {
              lastI = i;
              if (yv < mn) mn = yv; else if (yv > mx) mx = yv;
            }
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
        ctx.setLineDash([]); ctx.lineCap = 'butt';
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
      const levelLen = level => tickLen / (level * 0.5 + 1);   // pyqtgraph: level 1 2/3 (curve_figure minor), 2 1/2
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
        ticks.major.forEach(v => {
          const p = Math.round(X(v)) + 0.5;
          ctx.moveTo(p, y); ctx.lineTo(p, y - dir * inward * tickLen);
        });
        ticks.minor.forEach((v, i) => {
          const p = Math.round(X(v)) + 0.5;
          ctx.moveTo(p, y); ctx.lineTo(p, y - dir * inward * levelLen(ticks.minorLevels[i]));
        });
      };
      const vTicks = (ticks, Y, x, dir) => {   // dir +1: inward is right (left edge)
        ticks.major.forEach(v => {
          const p = Math.round(Y(v)) + 0.5;
          ctx.moveTo(x, p); ctx.lineTo(x + dir * inward * tickLen, p);
        });
        ticks.minor.forEach((v, i) => {
          const p = Math.round(Y(v)) + 0.5;
          ctx.moveTo(x, p); ctx.lineTo(x + dir * inward * levelLen(ticks.minorLevels[i]), p);
        });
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

    function finiteCount(entry) {   // finite (x, y) view-coordinate pairs, cached with the entry's view arrays
      const key = `finite${opts.xlog ? 'log' : 'lin'}${opts.ylog ? 'log' : 'lin'}`;
      if (entry.cache[key] === undefined) {
        const xv = transformed(entry, 'x').values, yv = transformed(entry, 'y').values;
        let n = 0;
        for (let i = 0; i < xv.length; i++) if (Number.isFinite(xv[i]) && Number.isFinite(yv[i])) n++;
        entry.cache[key] = n;
      }
      return entry.cache[key];
    }

    function bestCorner(size, visible, X, Ys) {
      // the corner whose legend box plus gap, from the plot edge, covers the fewest points sampled along the visible
      // curves (gui plot_controls._best_corner: a long segment through a corner counts too; ties keep CORNERS order)
      // every finite point counts (a curve of fewer than BEST_SAMPLES points: BEST_SAMPLES interpolated along its
      // index), tested in place: no point arrays (a 1e6-point probe)
      const gap = 10, bw = size.w + gap, bh = size.h + gap;
      const leftX = rect.left, rightX = rect.left + rect.w - bw, upperY = rect.top, lowerY = rect.top + rect.h - bh;
      const counts = {'upper right': 0, 'upper left': 0, 'lower left': 0, 'lower right': 0};
      const count = (sx, sy) => {
        const left = sx >= leftX && sx <= leftX + bw, right = sx >= rightX && sx <= rightX + bw;
        const upper = sy >= upperY && sy <= upperY + bh, lower = sy >= lowerY && sy <= lowerY + bh;
        if (upper) { if (right) counts['upper right']++; if (left) counts['upper left']++; }
        if (lower) { if (left) counts['lower left']++; if (right) counts['lower right']++; }
      };
      for (const entry of visible) {
        const xs = transformed(entry, 'x'), xv = xs.values, yv = transformed(entry, 'y').values;
        const Y = Ys[entry.axis] || Ys.left;
        const n = finiteCount(entry);
        if (n >= BEST_SAMPLES || n < 2) {   // sorted x: only the points over the plot can be under a corner box
          const i0 = xs.monotone ? lowerBound(xv, view.x[0]) : 0;
          const i1 = xs.monotone ? Math.min(xv.length, lowerBound(xv, view.x[1]) + 1) : xv.length;
          for (let i = i0; i < i1; i++) if (Number.isFinite(yv[i])) count(X(xv[i]), Y(yv[i]));
          continue;
        }
        const px = [], py = [];
        for (let i = 0; i < xv.length; i++) {
          if (Number.isFinite(xv[i]) && Number.isFinite(yv[i])) { px.push(X(xv[i])); py.push(Y(yv[i])); }
        }
        for (let k = 0; k < BEST_SAMPLES; k++) {   // linspace(0, n - 1, BEST_SAMPLES) along the index (gui)
          const at = k * (n - 1) / (BEST_SAMPLES - 1), i = Math.min(n - 2, Math.floor(at)), f = at - i;
          count(px[i] + f * (px[i + 1] - px[i]), py[i] + f * (py[i + 1] - py[i]));
        }
      }
      let best = CORNERS[0];
      for (const corner of CORNERS) if (counts[corner] < counts[best]) best = corner;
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
      if (style.legend_frame) {
        ctx.fillStyle = theme.bg; ctx.fillRect(x0, y0, size.w, size.h);
        ctx.strokeStyle = theme.fg; ctx.lineWidth = 1;
        ctx.strokeRect(x0 + 0.5, y0 + 0.5, size.w - 1, size.h - 1);
      }
      ctx.font = `${legendPx}px ${theme.font}`; ctx.textBaseline = 'middle'; ctx.textAlign = 'left';
      size.entries.forEach((entry, index) => {
        const ex = x0 + size.colW * Math.floor(index / size.rows);
        const y = y0 + 3 + ((index % size.rows) + 0.5) * size.row;
        const off = hidden.has(entry.name);
        ctx.globalAlpha = off ? 0.35 : 1;
        const dash = DASHES[entry.dash];
        ctx.strokeStyle = entry.color; ctx.fillStyle = entry.color;
        if (dash) {
          ctx.lineWidth = entry.width; ctx.setLineDash(dash.map(d => d * entry.width));
          ctx.lineCap = dash.length ? 'square' : 'butt';
          ctx.beginPath(); ctx.moveTo(ex + 6, y); ctx.lineTo(ex + 30, y); ctx.stroke(); ctx.setLineDash([]);
          ctx.lineCap = 'butt';
        }
        if (entry.marker) { ctx.beginPath(); markerPath(ctx, entry.marker, ex + 18, y, entry.markerSize / 2); ctx.fill(); }
        ctx.fillStyle = off ? theme.muted : theme.fg;
        ctx.fillText(entry.label, ex + 36, y);
        drawn.legendHits.push({x: ex, y: y - size.row / 2, w: size.colW, h: size.row, name: entry.name});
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

    function closest(mx, my) {   // the visible point nearest (mx, my) [px] at any distance; a sorted x is only looked up
      const span = view.x[1] - view.x[0], x = view.x[0] + (mx - rect.left) / rect.w * span;
      let best = null, bestD = Infinity;
      for (const entry of visibleSeries()) {
        const range = entry.axis === 'right' ? view.y2 : view.y;
        const xs = transformed(entry, 'x'), ys = transformed(entry, 'y').values, xv = xs.values;
        let i0 = 0, i1 = xv.length - 1;
        if (xs.monotone) {
          i1 = Math.min(i1, lowerBound(xv, x));
          i0 = Math.max(xs.start, i1 - 1);
        }
        for (let i = i0; i <= i1; i++) {
          const dx = (xv[i] - x) / span * rect.w;
          const dy = rect.top + (1 - (ys[i] - range[0]) / (range[1] - range[0])) * rect.h - my;
          const d = dx * dx + dy * dy;
          if (d < bestD) { bestD = d; best = {entry, i}; }
        }
      }
      return best;
    }

    function emitPointer() {
      if (!listeners.pointer.length) return;
      const over = hover && !drag && rect && view.x && zoneAt(hover.x, hover.y) === 'plot';
      const hit = over ? closest(hover.x, hover.y) : null;
      const data = hit ? {name: hit.entry.name, index: hit.i, px: hover.x, py: hover.y} : null;
      for (const fn of listeners.pointer.slice()) fn(data);
    }

    function drawCursor() {   // setCursor: a vertical line at the x and a dot on each visible (sorted-x) series there
      const v = opts.xlog ? (cursor > 0 ? Math.log10(cursor) : NaN) : cursor;
      if (!view.x || !Number.isFinite(v) || v < view.x[0] || v > view.x[1]) return;
      const px = rect.left + (v - view.x[0]) / (view.x[1] - view.x[0]) * rect.w;
      octx.strokeStyle = theme.muted; octx.lineWidth = 1; octx.setLineDash([3, 3]);
      octx.beginPath(); octx.moveTo(Math.round(px) + 0.5, rect.top); octx.lineTo(Math.round(px) + 0.5, rect.top + rect.h);
      octx.stroke(); octx.setLineDash([]);
      for (const entry of visibleSeries()) {
        const range = entry.axis === 'right' ? view.y2 : view.y, xs = transformed(entry, 'x');
        if (!range || !xs.values.length) continue;
        let i = 0, dot = px;
        if (marks) {
          if (!(entry.name in marks)) continue;
          i = marks[entry.name];
          dot = rect.left + (xs.values[i] - view.x[0]) / (view.x[1] - view.x[0]) * rect.w;
        } else {
          if (!xs.monotone) continue;
          i = Math.min(xs.values.length - 1, lowerBound(xs.values, v));
          if (i > 0 && Math.abs(xs.values[i - 1] - v) < Math.abs(xs.values[i] - v)) i -= 1;
        }
        const y = transformed(entry, 'y').values[i];
        if (!Number.isFinite(y)) continue;
        const py = rect.top + (1 - (y - range[0]) / (range[1] - range[0])) * rect.h;
        octx.fillStyle = entry.color; octx.beginPath(); octx.arc(dot, py, 4, 0, 2 * Math.PI); octx.fill();
        octx.strokeStyle = theme.bg; octx.stroke();
      }
    }

    function emitHover() {   // 'hover' {name, index, x, y} (data units) of the nearest point, null when none
      const hit = hover && !drag ? nearest(hover.x, hover.y) : null;
      const same = hit && hovered ? hit.entry === hovered.entry && hit.i === hovered.i : !hit && !hovered;
      if (same) return;
      hovered = hit ? {entry: hit.entry, i: hit.i} : null;
      const data = hit ? {name: hit.entry.name, index: hit.i, x: hit.entry.x[hit.i], y: hit.entry.y[hit.i]} : null;
      for (const fn of listeners.hover.slice()) fn(data);
    }

    function emitXRange() {   // 'xrange' after a user zoom / pan / reset of x: the range in data units, null = auto
      const range = auto.x || !view.x ? null : (opts.xlog ? view.x.map(v => Math.pow(10, v)) : view.x.slice());
      for (const fn of listeners.xrange.slice()) fn(range);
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
      if ((!hover || !opts.readout) && cursor !== null && !drag) { drawCursor(); return; }
      if (!hover || drag || !opts.readout) return;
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
      const lines = [entry.label || entry.name || `series ${series.indexOf(entry) + 1}`,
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
      if (zone !== 'y' && zone !== 'y2') emitXRange();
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
      if (!drag) { requestOverlay(); emitHover(); emitPointer(); return; }
      drag.x1 = p.x; drag.y1 = p.y;
      if (drag.kind === 'box') { requestOverlay(); return; }
      const fx = (p.x - drag.x0) / rect.w, fy = (p.y - drag.y0) / rect.h;
      if (drag.zone !== 'y' && drag.zone !== 'y2') changeX(drag.x, -fx, 1 - fx);
      if (drag.zone !== 'x') changeY(drag.y, drag.y2, fy, 1 + fy);
      requestDraw(true);
      if (drag.zone !== 'y' && drag.zone !== 'y2') emitXRange();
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
        emitXRange();
      }
      requestOverlay();
    }

    function onDoubleClick(event) {
      if (legendHit(pointer(event))) return;
      resetView();
      emitXRange();
    }

    function onLeave() { hover = null; requestOverlay(); emitHover(); emitPointer(); }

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
        if (BOOLEAN_OPTIONS.includes(key)) {
          if (typeof value !== 'boolean') fail(`option ${key} must be a boolean`);
        } else if (NUMBER_OPTIONS.includes(key)) {
          if (!Number.isFinite(value)) fail(`option ${key} must be a number`);
        } else if (typeof value !== 'string') fail(`option ${key} must be a string`);
      }
      if ('xlog' in changes && changes.xlog !== opts.xlog) { auto.x = true; view.x = null; }
      if ('ylog' in changes && changes.ylog !== opts.ylog) { auto.y = true; view.y = null; view.y2 = null; }
      Object.assign(opts, changes);
      if ('style' in changes) style = Object.assign({}, DEFAULTS, changes.style);
      if ('xlog' in changes || 'ylog' in changes) applyFixed();
      requestDraw(true);
    }

    function setSeries(list) {
      if (!Array.isArray(list)) fail('setSeries needs an array');
      const previous = series;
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
        const label = item.label === undefined || item.label === null ? name : String(item.label);
        // the same arrays again (a redraw, a style edit): their view arrays, bounds and monotone test are kept
        const same = previous.find(entry => entry.x === x && entry.y === y);
        return {name, label, x, y, color: item.color || DEFS.series_colors[index % DEFS.series_colors.length], width, dash,
                marker, markerSize, axis, cache: same ? same.cache : {}};
      });
      applyFixed();
      requestDraw(true);
    }

    function viewState() {
      ensureRanges();
      const toData = (range, log) => (range ? (log ? range.map(v => Math.pow(10, v)) : range.slice()) : null);
      return {xrange: toData(view.x, opts.xlog), yrange: toData(view.y, opts.ylog), y2range: toData(view.y2, opts.ylog),
              xlog: opts.xlog, ylog: opts.ylog,
              series: series.map(entry => ({name: entry.name, label: entry.label, color: entry.color, width: entry.width,
                                            dash: entry.dash, marker: entry.marker, markerSize: entry.markerSize,
                                            axis: entry.axis, visible: !hidden.has(entry.name)})),
              labels: Object.assign({}, drawn.labels), scales: Object.assign({}, drawn.scales),
              ticks: Object.assign({}, drawn.ticks), size: {width: cssW, height: cssH}, legend: drawn.legend,
              style: Object.assign({}, style)};
    }

    function setVisible(name, visible) {
      const before = hidden.has(name);
      if (visible) hidden.delete(name); else hidden.add(name);
      if (before !== !visible) requestDraw(true);
    }

    function setAxes({limits, steps} = {}) {
      const ok = {x: true, y: true};
      for (const axis of ['x', 'y']) {
        if (limits && limits[axis]) {
          const [lo, hi] = limits[axis].map(v => (v === null || v === undefined || v === '' ? null : +v));
          const before = fixed.limits[axis];
          fixed.limits[axis] = [lo, hi];
          const range = fixedRange(axis);
          if (range === false) { ok[axis] = false; fixed.limits[axis] = [null, null]; }
          if (lo === null && hi === null && (before[0] !== null || before[1] !== null)) auto[axis] = true;
        }
        if (steps && axis in steps) fixed.steps[axis] = steps[axis] > 0 ? +steps[axis] : 0;
      }
      applyFixed();
      requestDraw(true);
      return ok;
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

    function setXRange(range) {   // [lo, hi] data units (null: automatic again); never fires 'xrange'
      if (range === null || range === undefined) { if (!auto.x) { auto.x = true; requestDraw(true); } return; }
      const [lo, hi] = opts.xlog ? range.map(v => (v > 0 ? Math.log10(v) : NaN)) : range;
      if (!validRange(lo, hi, opts.xlog)) return;
      if (view.x && !auto.x && view.x[0] === lo && view.x[1] === hi) return;
      view.x = [lo, hi]; auto.x = false;
      requestDraw(true);
    }

    function setCursor(x, points) {   // mark x (data units) with a vertical line and the series' points there; null clears
      const next = x === null || x === undefined || !Number.isFinite(+x) ? null : +x;
      if (next === cursor && !points && !marks) return;
      cursor = next; marks = points || null;
      requestOverlay();
    }

    function picture(ratio) {   // the plot as shown, ratio px per CSS px, on a canvas of its own
      const out = document.createElement('canvas');
      pictureRatio = ratio;
      try {
        draw();
        out.width = base.width; out.height = base.height;
        out.getContext('2d').drawImage(base, 0, 0);
      } finally { pictureRatio = 0; draw(); }
      return out;
    }

    function destroy() {
      destroyed = true;
      if (frame) cancelAnimationFrame(frame);
      if (overlayFrame) cancelAnimationFrame(overlayFrame);
      resizeObserver.disconnect();
      themeObserver.disconnect();
      schemeQuery.removeEventListener('change', onScheme);
      window.removeEventListener('resize', onScheme);
      for (const list of Object.values(listeners)) list.length = 0;
      wrap.remove();
    }

    try { setOptions(options || {}); }
    catch (error) { destroy(); throw error; }   // a bad option: no element or observers left behind
    const plot = {setSeries, setOptions, setVisible, setAxes, viewState, on, resetView, setXRange, setCursor, picture,
                  margins: () => ({...margins}), destroy,
                  redraw: () => requestDraw(false)};
    wrap.osplot = plot;   // the instance on its element (devtools, UI checks: element.osplot.viewState())
    return plot;
  }

  /* ======================================================================================== settings box (controls)
     The Qt PlotPanel's tabs under a plot (gui.plot_controls): Axes (Log x / y, lowest / highest, tick step, Auto;
     axis style), Curves (per curve show, legend text, colour, line, width, marker, size, reset; legend style),
     Labels (texts, sizes, colours) and Exports (Export plot…, export file + Choose…, dpi, transparent). The style
     forms edit ONE shared PlotStyle (options.store, one per settings key); limits, steps and curve settings belong
     to this box and its context (not saved). Every table (groups, labels, ranges, tips, choices, curve defaults) is
     app_state.plot_style_form's: await OSPlot.load() before creating a box.
       const controls = OSPlot.createControls(container, {
         store,              // OSPlot.styleStore(key): {style, set(changes), reset(names), on(fn) -> off}
         mode: 'curves',     // 'scene': the model canvas Figure box (the Qt canvas PlotPanel): Axes = the axis style
                             //   and Scale bar groups (no limits / steps / Log rows), Labels, Exports; no Curves tab
         logAxes: true,      // false hides the Log boxes
         onLog(),            // the user toggled a Log box: redraw with controls.logModes()
         onCurves(),         // a Curves tab edit: send the series again through controls.apply
         onExport(),         // Export plot…
         chooseExport(),     // Choose… -> Promise<path | null>
         onExportPath(path), // the export file was typed or chosen (an owner with several boxes keeps them in step)
       });
       controls.apply(plot, context, series)   // (curves mode) instead of plot.setSeries: curve settings of
                                               // `context` (e.g. the shown plot), the style, limits / steps, visibility
       controls.logModes() -> {x, y};  controls.setLogModes(x, y)   (a model's own log axes; no onLog)
       controls.exportPath() -> '' | path;  controls.setExportPath(path);  controls.destroy()
     Series widths / marker sizes follow the Curves tab (pt; Qt PlotPanel._style_curves): one width for every curve. */
  const BAD = 'osp-bad';
  const CONTROL_MODES = ['curves', 'scene'];
  let controlsCss = false;

  function node(tag, attrs, ...children) {
    const element = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === 'text') element.textContent = value;
      else if (key.startsWith('on')) element.addEventListener(key.slice(2), value);
      else element.setAttribute(key === 'cls' ? 'class' : key, value === true ? '' : value);
    }
    for (const child of children.flat()) if (child !== null && child !== undefined) element.append(child);
    return element;
  }

  function shortNumber(value) { return Number.isFinite(value) ? trimNumber(value.toPrecision(4)) : ''; }

  function createControls(container, options) {
    checkKeys(options, ['store', 'mode', 'logAxes', 'onLog', 'onCurves', 'onExport', 'chooseExport', 'onExportPath'],
              'controls option');
    const D = defs();
    const store = options.store;
    if (!store || typeof store.set !== 'function' || typeof store.on !== 'function') fail('createControls needs a store');
    const mode = options.mode || 'curves';
    if (!CONTROL_MODES.includes(mode)) fail(`controls mode must be one of ${CONTROL_MODES.join(', ')}, not ${mode}`);
    const scene = mode === 'scene';
    if (!controlsCss) {
      controlsCss = true;
      document.head.append(node('style', {text: `
        .osp-controls { font-size: 12px; }
        .osp-controls > summary { cursor: pointer; user-select: none; opacity: .8; }
        .osp-tabbar { display: flex; gap: 2px; border-bottom: 1px solid var(--rule, #ccc); margin: 3px 0; }
        .osp-tabbar button { border: none; background: none; padding: 2px 8px; cursor: pointer; color: inherit; }
        .osp-tabbar button[aria-selected="true"] { border-bottom: 2px solid var(--accent, #2f6fdf); font-weight: 600; }
        .osp-page { max-height: 260px; overflow: auto; }
        .osp-grid { display: grid; grid-template-columns: max-content repeat(3, 7em) max-content; gap: 3px 6px;
                    align-items: center; }
        .osp-groups { display: flex; flex-wrap: wrap; gap: 6px; align-items: flex-start; margin-top: 4px; }
        .osp-groups fieldset { border: 1px solid var(--rule, #ccc); padding: 3px 6px; margin: 0; }
        .osp-form { display: grid; grid-template-columns: max-content minmax(6em, 14em); gap: 3px 6px; align-items: center; }
        .osp-controls input[type=number] { width: 6em; }
        .osp-controls input.${BAD} { outline: 1px solid var(--error, #c62828); }
        .osp-curves { border-collapse: collapse; }
        .osp-curves th, .osp-curves td { border: 1px solid var(--rule, #ccc); padding: 1px 3px; }
        .osp-row { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; margin: 3px 0; }
        .osp-row .grow { flex: 1; min-width: 10em; }` }));
    }
    let plot = null, offChange = null, context = null, curveRows = [], tableKey = null, rawSeries = [];
    const curveSettings = new Map();   // context -> Map(curve key -> curve_defaults keys)
    const forms = [];                  // style forms: {refresh()}
    const logs = {x: false, y: false};

    // ---- Axes tab ----
    const logBoxes = {}, limitEdits = {}, stepEdits = {};
    const axesGrid = node('div', {cls: 'osp-grid'});
    for (const axis of ['x', 'y']) {
      logBoxes[axis] = node('input', {type: 'checkbox', title: `Logarithmic ${axis} axis. Values at or below zero are left out.`,
        onchange: () => { logs[axis] = logBoxes[axis].checked; if (options.onLog) options.onLog(); }});
      limitEdits[axis] = [0, 1].map(side => node('input', {type: 'text', size: 8, placeholder: '',
        title: `${side ? 'Highest' : 'Lowest'} ${axis} value shown, in the plotted unit without prefix (for example Hz `
          + 'rather than MHz; wavelengths in nm). Leave empty for automatic; the grey text is the current view.',
        onchange: () => applyAxes()}));
      stepEdits[axis] = node('input', {type: 'text', size: 8, placeholder: 'tick step', title: D.tips.step,
                                       onchange: () => applyAxes()});
      axesGrid.append(options.logAxes === false ? node('span', {text: axis})
        : node('label', {}, logBoxes[axis], ` Log ${axis}`), ...limitEdits[axis], stepEdits[axis],
      axis === 'x' ? node('button', {text: 'Auto', title: 'Clear the axis limits and tick steps and fit both axes to the data',
                                     onclick: () => clearAxes()}) : node('span'));
    }

    function readNumber(input, positive) {   // null when empty; NaN (marked red) when invalid
      const text = input.value.trim();
      if (!text) { input.classList.remove(BAD); return null; }
      const value = Number(text);
      const valid = Number.isFinite(value) && (!positive || value > 0);
      input.classList.toggle(BAD, !valid);
      return valid ? value : NaN;
    }

    function axesSettings() {
      const limits = {}, steps = {};
      for (const axis of ['x', 'y']) {
        limits[axis] = limitEdits[axis].map(input => {
          const value = readNumber(input, logs[axis]);
          return Number.isNaN(value) ? null : value;
        });
        const step = readNumber(stepEdits[axis], true);
        steps[axis] = step > 0 ? step : 0;
      }
      return {limits, steps};
    }

    function applyAxes() {
      if (!plot) return;
      const ok = plot.setAxes(axesSettings());
      for (const axis of ['x', 'y']) if (!ok[axis]) limitEdits[axis].forEach(input => input.classList.add(BAD));
    }

    function clearAxes() {
      for (const input of [...limitEdits.x, ...limitEdits.y, stepEdits.x, stepEdits.y]) {
        input.value = ''; input.classList.remove(BAD);
      }
      if (plot) { plot.setAxes(axesSettings()); plot.resetView(); }
    }

    function showViewRange(state) {   // placeholders = the current view range
      for (const [axis, range] of [['x', state.xrange], ['y', state.yrange]]) {
        if (range) limitEdits[axis].forEach((input, side) => { input.placeholder = shortNumber(range[side]); });
      }
    }

    // ---- style forms ----
    function styleForm(groups) {
      const setters = {};
      const box = node('div', {cls: 'osp-groups'});
      for (const [title, rows] of groups) {
        const form = node('div', {cls: 'osp-form'});
        for (const [name, label, kind, editor, tip] of rows) {
          const element = styleEditor(name, kind, editor, setters);
          if (tip) element.title = tip;
          form.append(node('span', {text: label, title: tip || null}), element);
        }
        box.append(node('fieldset', {}, node('legend', {text: title}), form));
      }
      const names = groups.flatMap(([, rows]) => rows.map(row => row[0]));
      box.append(node('button', {text: 'Defaults', title: 'Reset the settings above', onclick: () => {
        store.reset(names).catch(() => {});
      }}));
      // store.style is null until the settings load (its listener refreshes the forms then)
      const form = {refresh: () => {
        if (store.style) for (const [name, set] of Object.entries(setters)) set(store.style[name]);
      }};
      forms.push(form);
      form.refresh();
      return box;
    }

    function commit(name, value, editor) {
      if (store.style && store.style[name] === value) return;
      store.set({[name]: value}).catch(() => { if (editor) editor.classList.add(BAD); });
    }

    function styleEditor(name, kind, range, setters) {
      let editor;
      if (kind === 'bool') {
        editor = node('input', {type: 'checkbox', onchange: () => commit(name, editor.checked)});
        setters[name] = value => { editor.checked = !!value; };
      } else if (kind === 'float' || kind === 'int') {
        editor = node('input', {type: 'number', min: range.min, max: range.max, step: range.step,
          onchange: () => {
            const value = Number(editor.value);
            const valid = editor.value !== '' && Number.isFinite(value) && value >= range.min && value <= range.max
              && (kind === 'float' || Number.isInteger(value));
            editor.classList.toggle(BAD, !valid);
            if (valid) commit(name, value, editor);
          }});
        setters[name] = value => { editor.value = String(value); editor.classList.remove(BAD); };
      } else if (kind === 'choice') {
        const choices = D.choices[name];
        if (!choices) fail(`no choices for style field ${name}`);
        editor = node('select', {onchange: () => commit(name, editor.value)},
          ...choices.map(([value, text]) => node('option', {value, text})));
        setters[name] = value => { editor.value = value; };
      } else if (kind === 'color' && range.follows) {   // '' = the followed field's colour (automatic)
        const swatch = node('input', {type: 'color', onchange: () => commit(name, swatch.value)});
        editor = node('span', {}, swatch, node('button', {text: '↺', title: 'Back to automatic',
                                                          onclick: () => commit(name, '')}));
        setters[name] = value => {
          swatch.value = value || (store.style && store.style[range.follows]) || D.defaults[range.follows];
        };
      } else if (kind === 'color') {
        editor = node('input', {type: 'color', onchange: () => commit(name, editor.value)});
        setters[name] = value => { editor.value = value; };
      } else if (kind === 'text' || kind === 'font') {   // committed on change
        const listId = kind === 'font' ? `osp-fonts-${Math.random().toString(36).slice(2)}` : null;
        editor = node('input', {type: 'text', list: listId, placeholder: kind === 'font' ? '(default)'
          : name.endsWith('label') ? 'automatic' : 'none', onchange: () => commit(name, editor.value.trim())});
        setters[name] = value => { if (document.activeElement !== editor) editor.value = value; };
        if (listId) {
          return node('span', {}, editor, node('datalist', {id: listId},
            ...D.fonts.map(family => node('option', {value: family}))));
        }
      } else {
        fail(`unknown style editor kind ${kind} (${name})`);
      }
      return editor;
    }

    // ---- Curves tab ----
    const curveTable = node('table', {cls: 'osp-curves', title: D.tips.curves});
    const curvesPage = scene ? null : node('div', {},
      curveTable,
      node('div', {cls: 'osp-row'}, node('button', {text: 'Show all, original names and looks', title: D.tips.reset_curves,
        onclick: () => { curveSettings.delete(context); tableKey = null; curvesChanged(); }})),
      styleForm(D.groups.legend));

    function settingsOf(key) {
      if (!curveSettings.has(context)) curveSettings.set(context, new Map());
      const map = curveSettings.get(context);
      if (!map.has(key)) map.set(key, Object.assign({}, D.curve_defaults));
      return map.get(key);
    }

    function curvesChanged() {
      if (options.onCurves) options.onCurves();
      else if (plot) reapply();
    }

    function choiceCell(key, option, choices) {
      const select = node('select', {onchange: () => { settingsOf(key)[option] = select.value; curvesChanged(); }},
        ...choices.map(([value, text]) => node('option', {value, text})));
      select.value = settingsOf(key)[option];
      return select;
    }

    function sizeCell(key, option) {
      const {min, max, step} = D.size_editors[option];
      const input = node('input', {type: 'number', min, max, step, value: String(settingsOf(key)[option]),
        onchange: () => {
          const value = Number(input.value);
          const valid = Number.isFinite(value) && value >= min && value <= max;
          input.classList.toggle(BAD, !valid);
          if (valid) { settingsOf(key)[option] = value; curvesChanged(); }
        }});
      return input;
    }

    function fillCurveTable(force) {   // one row per curve of the context (kept while context and keys are the same)
      const key = JSON.stringify([context, curveRows.map(row => [row.key, row.color])]);
      if (!force && key === tableKey) return;
      tableKey = key;
      const head = node('tr', {}, ...D.curve_columns.map(text => node('th', {text})));
      curveTable.replaceChildren(head, ...curveRows.map(row => {
        const settings = settingsOf(row.key);
        const show = node('input', {type: 'checkbox', onchange: () => {
          settings.visible = show.checked;
          if (plot) plot.setVisible(row.key, show.checked);
        }});
        show.checked = settings.visible;
        show.dataset.key = row.key;
        const label = node('input', {type: 'text', value: settings.label || row.key, onchange: () => {
          const text = label.value.trim();
          settings.label = text !== row.key ? text : '';
          if (!text) label.value = row.key;
          curvesChanged();
        }});
        const color = node('input', {type: 'color', value: settings.color || row.color, onchange: () => {
          settings.color = color.value; curvesChanged();
        }});
        const back = node('button', {text: '↺', title: 'Back to the plotted colour', onclick: () => {
          settings.color = ''; color.value = row.color; curvesChanged();
        }});
        return node('tr', {}, node('td', {}, node('label', {}, show, ` ${row.key}`)), node('td', {}, label),
          node('td', {}, color, back), node('td', {}, choiceCell(row.key, 'line', D.line_choices)),
          node('td', {}, sizeCell(row.key, 'line_width')),
          node('td', {}, choiceCell(row.key, 'marker', D.marker_choices)),
          node('td', {}, sizeCell(row.key, 'marker_size')));
      }));
    }

    function syncVisibility(state) {   // a legend click hid / showed a curve: the Curves tab follows
      for (const entry of state.series) {
        if (!entry.name || !curveSettings.has(context) || !curveSettings.get(context).has(entry.name)) continue;
        const settings = curveSettings.get(context).get(entry.name);
        if (settings.visible === entry.visible) continue;
        settings.visible = entry.visible;
        const box = [...curveTable.querySelectorAll('input[type=checkbox]')].find(b => b.dataset.key === entry.name);
        if (box) box.checked = entry.visible;
      }
    }

    function decorated(series) {   // the Curves tab settings over the owner's looks (Qt _style_curves)
      return series.map(entry => {
        if (!entry.name) return Object.assign({}, entry, {width: D.curve_defaults.line_width * PX_PER_PT});
        const settings = settingsOf(entry.name);
        const single = entry.y && atMostOneFinite(entry.y);
        let marker = entry.marker || '';
        if (settings.marker) marker = settings.marker === 'none' ? '' : settings.marker;
        else if (!marker && single) marker = 'o';   // a one-row table: no line to join, keep it visible
        let dash = settings.line || entry.dash || 'solid';
        if (dash === 'none' && !marker) marker = 'o';
        return Object.assign({}, entry, {label: settings.label || entry.label || entry.name,
          color: settings.color || entry.color, dash, marker: marker || undefined,
          width: settings.line_width * PX_PER_PT, markerSize: settings.marker_size * PX_PER_PT});
      });
    }

    // ---- Labels / Exports tabs ----
    const exportPathEdit = node('input', {type: 'text', cls: 'grow', placeholder: 'ask for a file on every export',
      title: D.tips.export_path,
      onchange: () => { if (options.onExportPath) options.onExportPath(exportPathEdit.value.trim()); }});
    const exportsPage = node('div', {},
      node('div', {cls: 'osp-row'}, node('button', {text: 'Export plot…', title: D.tips.export_plot,
                                                    onclick: () => { if (options.onExport) options.onExport(); }})),
      node('div', {cls: 'osp-row'}, node('span', {text: 'Export file'}), exportPathEdit,
        node('button', {text: 'Choose…', title: 'Pick the export file in a dialog', onclick: async () => {
          if (!options.chooseExport) return;
          const path = await options.chooseExport();
          if (!path) return;
          exportPathEdit.value = path;
          if (options.onExportPath) options.onExportPath(path);
        }})),
      styleForm(D.groups.exports));
    const pages = scene
      ? {Axes: styleForm([...D.groups.axes, ...D.groups.scale_bar]), Labels: styleForm(D.groups.labels),
         Exports: exportsPage}
      : {Axes: node('div', {}, axesGrid, styleForm(D.groups.axes)), Curves: curvesPage,
         Labels: styleForm(D.groups.labels), Exports: exportsPage};
    const bar = node('div', {cls: 'osp-tabbar'});
    const body = node('div', {cls: 'osp-page'});
    function selectPage(name) {
      for (const button of bar.children) button.setAttribute('aria-selected', String(button.textContent === name));
      body.replaceChildren(pages[name]);
    }
    for (const name of Object.keys(pages)) bar.append(node('button', {text: name, onclick: () => selectPage(name)}));
    selectPage('Axes');
    const root = node('details', {cls: 'osp-controls'}, node('summary', {text: scene ? 'Figure' : 'Plot settings'}),
                      bar, body);
    container.append(root);

    const offStore = store.on(() => {
      for (const form of forms) form.refresh();
      if (plot) plot.setOptions({style: Object.assign({}, store.style)});
    });

    function reapply() { if (plot) apply(plot, context, rawSeries); }

    function apply(target, newContext, series) {
      if (scene) fail('controls.apply: a scene box styles no OSPlot (its owner draws from the store)');
      if (target !== plot) {
        if (offChange) offChange();
        plot = target;
        offChange = plot.on('change', state => { showViewRange(state); syncVisibility(state); });
        plot.setOptions({style: Object.assign({}, store.style)});
        plot.setAxes(axesSettings());
      }
      context = String(newContext);
      rawSeries = series;
      curveRows = series.filter(entry => entry.name).map(entry => ({key: entry.name, color: entry.color || '#000000'}));
      fillCurveTable(false);
      plot.setSeries(decorated(series));
      for (const row of curveRows) plot.setVisible(row.key, settingsOf(row.key).visible);
    }

    return {
      apply,
      logModes: () => Object.assign({}, logs),
      setLogModes(x, y) { logs.x = !!x; logs.y = !!y; logBoxes.x.checked = logs.x; logBoxes.y.checked = logs.y; },
      exportPath: () => exportPathEdit.value.trim(),
      setExportPath(path) { exportPathEdit.value = path || ''; },
      destroy() { offStore(); if (offChange) offChange(); root.remove(); },
    };
  }

  /* x / y of a binary series for /api/plot/export: {$base64, dtype} of the array's little-endian bytes */
  function encodeArray(values) {
    const array = values instanceof Float64Array ? values : toFloat64(values, 'encodeArray');
    const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
    let text = '';
    for (let i = 0; i < bytes.length; i += 0x8000) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
    return {$base64: btoa(text), dtype: 'float64'};
  }

  // linearLabel: the axis_tick_strings mirror, shared with canvas.js (one JS copy of the Python rule)
  window.OSPlot = {load, styleStore, create, createControls, encodeArray, linearLabel, computeTicks, tickJson,
                   ownColors, MARKERS, DASH_STYLES: Object.keys(DASHES)};
})();
