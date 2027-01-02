/* Model canvas panel: the geometry, mesh and field views on a 2D canvas, drawn from the
   server's scene (open_sol/web/scene_api.py: every rule, text, colour, colour scale and readout is Python). This file
   keeps the view choices (mode, 3D view / layer / cut, sweep slider choice), pans / zooms (drag pans,
   right drag and wheel zoom, over an axis that axis alone; double click fits), draws and asks the server. Tools
   (scene_edit.py, canvas_edit rules): Select (click: /api/scene/click selects / toggles; side views: double click picks
   the Top view's layer), rectangle / circle / ellipse / line rubber bands (preview and shape from the server), polygon
   (clicks, double click / Enter closes, Esc cancels), point; Del deletes the selection (/api/scene/delete); the
   current object's ROI handles are dragged here and committed once on release (/api/scene/roi_commit; polygon: an
   edge click inserts a vertex, a vertex's right click offers Remove handle). Line profile tool: a segment over the
   field, OS event 'profile_line'. A shown field and its colours come from the Results panel (DOM events
   os:field-shown / os:field-style -> POST /api/scene/field / field_style; SSE scene_field / scene_field_style); Show
   in viewer emits 'viewer_requested' (results.js answers: its Viewer panel). Figure box (OSPlot.createControls mode
   'scene' over the shared 'canvas_plot_style'): Axes (axis style, scale bar), Labels,
   Exports (Export plot…, export file, dpi); the drawing follows the style from GET /api/scene/figure_style (fonts,
   sizes, colours, axes or the scale bar: the 'Axes' box is the style's 'Scale bar instead of axes'). Export plot
   redraws into a display list for scene_export.py (to the export file when one is set).
   Mesh view "Colour by" (quality): the server's per-view quality block of GET /api/scene/mesh_view&quality=<measure>
   (app_state.mesh_quality: element polygons per colour level, a worst-per-block image for sub-pixel elements, the
   worst elements outlined, a legend with its colour bar, histogram and explanation); an on-screen overlay, not part
   of Export plot.
   The 3D preview (server PNG, drag to turn, right-drag to zoom) is OS.preview3d {mount(element), update(state),
   dimensions()}: the Viewer panel (results.js) shows it as its '3D model' view, for a 3D model only (the OS event
   'model_dimensions' {dimensions} after a scene load that changes them).
   View: follows the model tree only (the scene's node_view, canvas_model.selection_view: Geometry and its objects,
   a Mesh, Results; other nodes and objects picked on the canvas keep it); the view buttons, Study > Show ...,
   Build mesh and the Results panel's field choices select that view's tree node (selectView, scene.view_nodes).
   Tools work only in their view (draw tools geometry, line profile field: tools[].view / refusal). Tools whose entry
   has `shape` (the draw tools incl. rectangle ... point: snapping, typed values) are draw_tools.js's: this file
   hands it their pointer / key events and overlay (shapeTool, OS.drawTools.attach); its rubber band / polygon code
   serves the others only. With the Select tool, edits of the selected objects are edit_tools.js's (pointer kind
   'edit' after the ROI handles and before the ROI body, keys, still right clicks, overlay: OS.editTools.attach).
   OS API (added here): OS.canvasTool(name?) -> tool, OS.canvasTools(), OS.canvasMode(), OS.canvasAddObjectKinds(),
   OS.canvasAddObject(kind), OS.highlight(entities, fill) | OS.highlight({node: path}) | OS.highlight(null) (hover
   highlight from other panels, also the local event 'highlight' with {entities, fill} | {node} | null),
   OS.canvasShowFieldMesh(flag), OS.canvasProfileLine() -> {p0, p1} | null, OS.canvasFigureBox(container) -> the
   Figure box shown there too (the Results Field tab's; after
   OSPlot.load(); one export file for every box).
   Animation player hooks (animation.js plays and records; the frames are the server's, animation_api.py):
   OS.canvasAnimationFrame(frame) -> Promise<bool>: frame {key, index} shows that frame of the prepared animation in
   the field view (GET /api/animation/frame_image: the field_image reply, so look, title and colour bar follow),
   null the shown field again; true once THAT frame is drawn, false when a later call superseded it, the frame was
   refused or stale, or the canvas has no field view; OS.canvasPrefetchFrames(key, indices) reads those frames ahead
   (one at a time, at most FRAME_PREFETCH_MAX kept; a pan / zoom / resize / colour change drops them);
   OS.canvasRecording(flag): while set, draw() leaves out the overlays and the hover highlight (a clean movie);
   OS.canvasElement() -> the <canvas> (it holds the whole figure: title, colour bar, axes / scale bar);
   OS.canvasAnimationSlot() -> the player's <div data-role="animation-bar"> under the scene bar (shown in the field
   view only); OS.canvasFieldName() -> 'physics.component' of the drawn field ('' without one).
   OS.canvasColorLimits() -> the Figure box's colour limits as typed: {low?, high?, log?: '1'} (texts).
   OS events emitted: 'profile_line' {p0, p1 [m], field, plane, axes, z?, final}, 'field_cut_requested' {axis,
   position [m] | null} (field view View / cut boxes: the Results panel reads that cut), 'canvas_tool' {tool},
   'canvas_mode' {mode} (the shown view changed),
   'canvas_mounted' {} (the model panel's elements exist: the animation slot), 'canvas_animation_ended' {reason:
   'scene_field' | 'document' | 'mode' | 'field' | 'stale' | 'unavailable' | 'error', message} (the field view left
   the animation by itself: a new shown field, New / Open, another view, a refused frame; never after the player's own
   canvasAnimationFrame(null));
   received: 'profile_line_set' {p0, p1} | {p0: null, p1: null} (start the profile tool), 'results_meshes' (redraw
   the field view's Show mesh), 'scene_sweep' (a running sweep's value), 'highlight'. */
(function () {
  'use strict';

  const PX_PER_PT = 96 / 72;         // CSS px per pt (style sizes are pt)
  const NO_FIGURE_MARGIN = { left: 8, right: 8, top: 8, bottom: 8 };   // CSS px around the plot before the style loads
  const COLORBAR_GAP = 12, COLORBAR_W = 14;   // plot -> colour bar, its width [CSS px]
  const TICK_WIDTH_TEMPLATE = '-0000.00';     // fixed left tick label room (zooming never resizes the frame)
  const COLORBAR_TEMPLATE = '-0.000e-00';     // colour bar tick label room: always kept (the plot never moves)
  const INFO_MIN_PX = 40;           // text box below the plot: at least two lines, its
                                    // text's height up to style.info_max_fraction of the area (canvas_model)
  const READOUT_PX = 18;            // the pointer readout's line right under the plot: always reserved (no jumps)
  const MIN_DRAG_PX = 3;            // shorter drags are clicks
  const FIT_PAD = 0.04;             // fitted view: this fraction of the box around it
  const VIEW_DELAY_MS = 60;         // zoom / pan settle time before the view images
  const LITTLE_ENDIAN = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;   // imageCanvas packs RGBA pixels
  const SWEEP_DELAY_MS = 120;      // slider moves settle before the estimates at the sweep value are fetched
  const RELOAD_DELAY_MS = 80;       // coalesced reloads (issues / mesh_store events)
  const DTYPES = { float64: Float64Array, float32: Float32Array, int32: Int32Array, uint8: Uint8Array,
                   uint16: Uint16Array, int16: Int16Array };
  const DASHES = { solid: [], dash: [7, 4], dashdot: [9, 3, 2, 3] };
  const MODES = [['geometry', 'Geometry'], ['mesh', 'Mesh'], ['field', 'Field']];
  const HANDLE_PX = 4.5;            // ROI / profile handle half size
  const GRIP_PX = 8;                // handle / outline grab distance
  const DRAG_ZOOM = 1.02;           // right drag: scale per CSS px
  const WHEEL_ZOOM = 1.02;          // wheel: scale per 1/8 of a 120-unit notch
  const PROFILE_EMIT_MS = 50;       // 'profile_line' events while dragging, at most one per this time
  const DASH_NAMES = Object.keys(DASHES);
  const TEXT_BOX_DARK = 'rgba(20,22,28,0.6)';
  const TEXT_PAD = 3;               // label text to its box edge [px]
  const TEXT_LINE_PX = 15;          // label line height (12 px font)
  const FRAME_PREFETCH_MAX = 6;     // animation frame replies read ahead (each an image of the view's backing pixels)

  let el = null, area = null, wrap = null, canvas = null, ctx = null, ui = {};
  let scene = null;                 // decoded /api/scene payload
  let style = null;                 // the scene's drawing style (app_state.canvas_scene colours, frame fraction)
  let selection = null;             // /api/scene/selection payload
  let materialImage = null, maskImage = null;
  let materialView = null, materialToken = 0;   // {image, extent}: the viewed part at screen pixels, over materialImage
  // the scene's mesh drawing {frame, window, polylines, viewed} + view: the lines and shade of the last
  // /api/scene/mesh_view ({frame, sets [{path, alpha, values}], shade {alpha, shape, extent, canvas, color} | null,
  // quality {fills [{path, color}], image canvas | null, extent, worst Float32Array, worst_color, legend} | null}),
  // drawn until the next view's land
  let meshDrawing = null;
  let meshLoading = false, meshAgain = false;      // a mesh view in flight; a newer view waits for it
  // the shown field: key, data (the last field_image reply), lut, look (key + colours: images of one look stack),
  // images [{window, image}]: the last view image over the one before it (drawn until the next lands; panned edges
  // show the earlier one, never a blank)
  let field = null;
  let view = null;                  // {cx, cy [m] at the plot centre, s / t: CSS px per metre along u / v}
  let fitted = null;                // {plane, detail, sweep} of the last fit decision
  let boxAspect = null;             // plot frame height / width of the last fit (null: fill the area; _box_aspect)
  const choices = { mode: 'geometry', view: 'xy', layer: null, cuts: {}, lastSide: null, sweep: {}, stretch: false,
                    fieldMesh: false, quality: '' };   // quality: 'Colour by' measure of the mesh view ('' = off)
  // the view follows the model tree: only selecting the Geometry / a Mesh / the Results node switches it (the scene's
  // node_view, canvas_model.selection_view); nodeKey: the selection last applied; pendingProfile: Results 'Draw profile
  // line' asked for the field view (the tool starts once the Results node's field view is loaded)
  let shownVersion = null, shownSelection = null, nodeKey = null, pendingProfile = false;
  let sceneToken = 0, selectionToken = 0, fieldToken = 0;
  let figure = null;                // {style (every PlotStyle field), scale_bar, margins}: GET /api/scene/figure_style
  const figureStore = OSPlot.styleStore('canvas_plot_style', (text) => OS.showError(text));   // the boxes edit it
  const figureBoxes = [];           // the Figure boxes (this panel's, the Field tab's)
  let exportFile = '';              // the boxes' export file ('' = ask on every Export plot; not saved)
  let drawnTicks = null;            // {x, y} OSPlot.computeTicks of the last drawn axes (Export plot sends them)
  let size = { w: 0, h: 0 };
  let pointer = null;               // drag state
  let readoutPoint = null, readoutBusy = false;
  let imageTimer = 0, sweepTimer = 0, reloadTimer = 0;
  let sceneLoading = false, reloadAgain = false;   // a scene load in flight; an event reload waits for it
  let fieldLoading = false, fieldAgain = false;    // a view image in flight; a newer frame / view / colours wait
  let tools = null;                 // /api/scene/tools
  let tool = 'select';
  let rubber = null;                // rubber band {kind, start, end, free, points, busy, sent}
  let polygon = [];                 // polygon tool vertices [m]
  let cursorPoint = null;           // polygon tool: the hovered point [m]
  let interfaceSegments = null;     // Float64Array (2k, 2) of the selection's interface outline
  let hoverRequest = null, hover = null, hoverToken = 0;
  let profile = null;               // line profile {p0, p1} [m]
  let profileEmitted = 0;
  let rec = null;                   // Export plot: draw() records its items here while set
  let generation = null;            // the server's document generation of the shown scene (a new one: documentReplaced)
  // the animation player (animation.js through OS.canvasAnimationFrame): the field view reads frame {key, index} of
  // the server's prepared animation instead of the shown field; each call is a new request object, so its waiter
  // knows whether the reply drawn is its own
  let frameRequest = { frame: null };   // the latest call: frame {key, index} | null (the shown field)
  let frameWaiter = null;           // {request, resolve}: that call's Promise, settled once its frame is drawn
  const frameCache = new Map();     // `${key}|${index}` -> Promise [reply, indices, lut] read at frameCacheView
  let frameCacheView = '';          // the view window + colour query of the cached frame replies
  const framePrefetch = { key: null, indices: [], reading: false };   // OS.canvasPrefetchFrames' wanted frames
  let recording = false;            // OS.canvasRecording: no overlays / hover highlight (a movie is being recorded)

  // ---------------------------------------------------------------- data
  // an array id the server's ArrayStore evicted before it was read (404): readReply asks for the reply again (new
  // ids), never an error banner (results.js' rule)
  class ArrayEvicted extends Error {}
  const READ_ATTEMPTS = 3;          // reply + arrays reads before an eviction is reported

  async function fetchBytes(id) {
    const res = await fetch('/array/' + encodeURIComponent(id), { cache: 'no-store' });
    if (res.status === 404) throw new ArrayEvicted(`array ${id} is no longer stored`);
    if (!res.ok) throw new Error(`array ${id}: HTTP ${res.status} ${res.statusText}: ${await res.text()}`);
    return res.arrayBuffer();
  }

  async function fetchArray(ref) {
    // bytes at /array/<id> (little-endian C order); an evicted id throws ArrayEvicted (readReply reads again)
    const Type = DTYPES[ref.dtype];
    if (!Type) throw new Error(`unsupported array dtype ${ref.dtype}`);
    return new Type(await fetchBytes(ref.$array));
  }

  async function readReply(read) {
    // read(): one request and the arrays of its reply; read again while an array was evicted before it was fetched
    for (let attempt = 1; ; attempt++) {
      try { return await read(); }
      catch (error) { if (!(error instanceof ArrayEvicted) || attempt >= READ_ATTEMPTS) throw error; }
    }
  }

  function viewQuery(extra) {
    const query = { mode: choices.mode, view: choices.view };
    if (choices.layer) query.layer = choices.layer.join(',');
    for (const axis of ['x', 'y']) if (choices.cuts[axis] != null) query[`cut_${axis}`] = choices.cuts[axis];
    if (choices.lastSide) query.last_side = choices.lastSide;
    if (Object.keys(choices.sweep).length) query.sweep = JSON.stringify(choices.sweep);
    if (choices.stretch) query.stretch = '1';
    if (choices.fieldMesh) query.field_mesh = '1';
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
    sceneLoading = true;
    let sentSweep = null;   // the sweep choice this reply answers (adoptChoices)
    try {
      const data = await readReply(async () => {
        sentSweep = JSON.stringify(choices.sweep);
        const reply = await OS.api('/api/scene' + viewQuery());
        if (reply.valid) {
          reply.points = await fetchArray(reply.lines.points);
          reply.starts = await fetchArray(reply.lines.starts);
          reply.materialIndex = reply.preview ? await fetchArray(reply.preview.index) : null;
        }
        return reply;
      });
      if (token !== sceneToken) return;
      if (generation !== null && data.generation !== generation) {   // a new / opened model
        generation = data.generation;
        documentReplaced();
        loadScene();   // with the dropped choices (this load's finally sees a newer token)
        return;
      }
      generation = data.generation;
      const dimensionsChanged = !scene || scene.dimensions !== data.dimensions;
      // an edit keeps the last view's material image until the new one lands; another plane drops it
      if (!data.preview || !scene || !scene.fit || scene.fit.plane !== data.fit.plane) materialView = null;
      scene = data;
      style = data.style;
      if (dimensionsChanged) {
        loadTools();   // Add object kinds follow the model's dimension
        OS.emit('model_dimensions', { dimensions: data.dimensions });   // the Viewer offers its 3D model for 3D only
      }
      adoptChoices(data, sentSweep);
      materialImage = data.valid && data.preview ? indexImage(data.materialIndex, data.preview) : null;
      const shownMesh = meshDrawing && meshDrawing.view;
      meshDrawing = data.valid && data.mesh ? { ...data.mesh, view: data.mesh.viewed ? shownMesh : null } : null;
      updateInfo();   // before the fit: the plot leaves the text its room (placePlot)
      applyFit(data.fit);
      syncControls();
      if (applyNodeView()) return;   // switched view: that load draws
      if (pendingProfile && data.mode === 'field') { pendingProfile = false; setTool('profile'); }
      if (meshDrawing && meshDrawing.viewed) loadMeshView();
      if (data.mode === 'field' && data.field_key != null && (!field || field.key !== data.field_key)) loadField();
      else if (data.mode !== 'field' || data.field_key == null) dropField(data.mode !== 'field' ? 'mode' : 'field');
      loadMaterialView();
      if (hoverRequest) loadHover();
      await loadSelection();
    } catch (error) {
      if (error instanceof ArrayEvicted && reloadAgain) return;   // the reload waiting for this load follows
      if (token === sceneToken) OS.showError(`Model view: ${error.message || error}`);
    } finally {
      if (token === sceneToken) {
        sceneLoading = false;
        if (reloadAgain) { reloadAgain = false; loadScene(); }
      }
    }
  }

  function documentReplaced() {
    // drop the old model's field, fit, shape in progress, view choices and node view; the profile tool ends; the field
    // view returns to the geometry view
    dropField('document'); fitted = null; selection = null; hover = null;
    materialView = null; ++materialToken;
    cancelDrawing();
    if (tool === 'profile') setTool('select');
    profile = null;
    pendingProfile = false;
    if (choices.mode === 'field') setChoiceMode('geometry');
    Object.assign(choices, { view: 'xy', lastSide: null, cuts: {}, sweep: {} });
    P3.view = null; P3.zoom = 1;
    schedulePreview(0);
  }

  function adoptChoices(data, sentSweep) {
    // the server's normalised choices: gone sweep parameters dropped, the evaluated view / layer kept; a sweep choice
    // the user moved since this load was sent stays (its slider's load follows and is normalised then)
    if (data.sweep && JSON.stringify(choices.sweep) === sentSweep) choices.sweep = data.sweep.choice;
    if (!data.view) { choices.view = 'xy'; return; }
    if (data.mode !== 'field') {
      choices.view = data.view.view;
      choices.layer = data.view.layer;
    }
  }

  async function loadMaterialView() {
    // the material image of the viewed part at screen pixels (canvas_model.zoomed_preview): the scene's own covers the
    // whole domain with few pixels, too coarse for a narrow waveguide of a large layout
    const token = ++materialToken;
    if (!scene || !scene.valid || !scene.preview || !view) { materialView = null; return; }
    try {
      const [preview, index] = await readReply(async () => {
        const reply = await OS.api('/api/scene/material_view' + viewQuery(viewWindow()));
        return [reply.preview, reply.preview ? await fetchArray(reply.preview.index) : null];
      });
      if (token !== materialToken) return;
      materialView = preview ? { image: indexImage(index, preview), extent: preview.extent } : null;
      draw();
    } catch (error) {
      if (token === materialToken) OS.showError(`Model view materials: ${error.message || error}`);
    }
  }

  function drawMaterials() {
    // the viewed part's image; while a pan / zoom shows more than it covers, the coarse one around it
    if (!materialView) { drawImageAt(materialImage, scene.preview.extent); return; }
    const [u0, u1, v0, v1] = materialView.extent, whole = scene.preview.extent, seen = viewWindow();
    const covered = u0 <= Math.max(seen.u0, whole[0]) && u1 >= Math.min(seen.u1, whole[1])
      && v0 <= Math.max(seen.v0, whole[2]) && v1 >= Math.min(seen.v1, whole[3]);
    if (!covered) {
      const rect = plotRect(), [a, b] = toScreen(u0, v1), [c, d] = toScreen(u1, v0);
      ctx.save();
      ctx.beginPath(); ctx.rect(rect.x, rect.y, rect.w, rect.h); ctx.rect(a, b, c - a, d - b); ctx.clip('evenodd');
      drawImageAt(materialImage, whole);
      ctx.restore();
    }
    drawImageAt(materialView.image, materialView.extent);
  }

  async function loadSelection() {
    const token = ++selectionToken;
    try {
      const [data, mask, segments] = await readReply(async () => {
        const reply = await OS.api('/api/scene/selection' + viewQuery(view ? viewWindow() : {}));
        return [reply, reply.mask ? await fetchArray(reply.mask) : null,
                reply.interface ? await fetchArray(reply.interface.segments) : null];
      });
      if (token !== selectionToken) return;
      if (pointer && pointer.kind === 'roi' && selection) data.roi = selection.roi;   // the drag in progress wins
      selection = data;
      interfaceSegments = segments;
      maskImage = mask ? maskCanvas(mask, data.mask.shape, highlightColor()) : null;
      updateInfo();
      draw();
    } catch (error) {
      if (error instanceof ArrayEvicted && reloadAgain) return;   // the scene reload waiting follows (loadSelection)
      if (token === selectionToken) OS.showError(`Model view selection: ${error.message || error}`);
    }
  }

  function loadField() {
    // the view image of the shown field (one request in flight, coalesced, never cancelled: a live run's frames come
    // faster than an image round trip; cancelling on each new one showed none, or a title without its image); the
    // reply in flight lands, then the server's latest frame / colours at the latest view are fetched once
    if (fieldLoading) { fieldAgain = true; return; }
    fieldLoading = true;
    fetchField().finally(() => {
      fieldLoading = false;
      if (fieldAgain) { fieldAgain = false; loadField(); }
    });
  }

  function dropField(reason = 'field') {
    // the shown field goes (another view, a new model): an image reply in flight is not shown; an animation ends
    endAnimation(reason);
    settleFrame(false);
    ++fieldToken; fieldAgain = false;
    clearTimeout(imageTimer);
    field = null;
    // its automatic colour limits and their invalid mark go with it (a New / Open keeps no old run's numbers)
    for (const input of [ui.low, ui.high]) {
      if (input) { input.placeholder = ''; input.style.borderColor = ''; }
    }
  }

  function viewWindow() {
    // the visible range [m] and the plot's backing-store pixels over it (canvas_field.view_window's inputs)
    const rect = plotRect(), dpr = pixelRatio();
    const [u0, v0] = toWorld(rect.x, rect.y + rect.h), [u1, v1] = toWorld(rect.x + rect.w, rect.y);
    return { u0, u1, v0, v1, nu: Math.max(1, Math.round(rect.w * dpr)), nv: Math.max(1, Math.round(rect.h * dpr)) };
  }

  async function fetchField() {
    const token = fieldToken, request = frameRequest, frame = request.frame;
    if (!view) return;   // the fit (applyFit) asks again
    const viewKey = new URLSearchParams({ ...viewWindow(), ...colorQuery() }).toString();
    try {
      // the server's latest frame: a live frame evicted meanwhile is read again as the newer one; an animation frame:
      // its prefetched reply (dropped once drawn: a frame is asked again only after the player moved on)
      let reply;
      if (frame) {
        const id = `${frame.key}|${frame.index}`, entry = frameReply(frame, viewKey);
        try { reply = await entry; } finally { if (frameCache.get(id) === entry) frameCache.delete(id); }
      } else {
        reply = await readImage('/api/scene/field_image?' + viewKey, token);
      }
      const [data, indices, lut] = reply;
      if (token !== fieldToken) return;
      if (frame && !data.available) {   // stale (another animation, a newer shown field) or refused: the shown field
        endAnimation(data.stale ? 'stale' : 'unavailable', data.message);
        loadField();
        return;
      }
      if (!data.available) { dropField(); draw(); return; }
      const look = [data.key, data.colormap, data.low, data.high, data.log].join('|');
      const kept = field && field.look === look ? field.images.slice(-1) : [];
      const images = data.window ? [...kept, { window: data.window, image: lutImage(indices, data.image.shape, lut) }]
        : kept;
      const newKey = !field || field.key !== data.key;
      field = { key: data.key, data, lut, look, images };
      limitZero = shownZero();
      refreshViewForms();
      // the drawn levels as placeholders, a red outline on both limits while low >= high (they are ignored)
      [ui.low.placeholder, ui.high.placeholder] = data.auto_texts;
      for (const input of [ui.low, ui.high]) input.style.borderColor = data.limits_invalid ? 'var(--error)' : '';
      updateInfo();
      // the profile line reads the new field (or the tool's first line is placed)
      if (newKey && tool === 'profile') { if (profile) emitProfile(true); else ensureProfile(); }
      draw();
      if (frameWaiter && frameWaiter.request === request) settleFrame(true);
    } catch (error) {
      if (error instanceof ArrayEvicted && fieldAgain) return;   // a newer frame's load follows (replay, live run)
      if (token !== fieldToken) return;
      OS.showError(`Model view field: ${error.message || error}`);
      if (frame) { endAnimation('error', ''); loadField(); }
      else if (frameWaiter && frameWaiter.request === request) settleFrame(false);
    }
  }

  function readImage(url, token) {
    // [reply, indices, lut] of a view image reply (the shown field's or an animation frame's) with its arrays; an
    // evicted array id reads the reply again (readReply). token: a dropped field's reply skips its arrays (null: a
    // prefetch, read whole)
    return readReply(async () => {
      const reply = await OS.api(url);
      if ((token !== null && token !== fieldToken) || !reply.available) return [reply, null, null];
      const sameLut = field && field.data.colormap === reply.colormap;   // a colormap's table never changes
      return [reply, reply.image ? await fetchArray(reply.image) : null,
              sameLut ? field.lut : await fetchArray(reply.lut)];
    });
  }

  // ---------------------------------------------------------------- animation frames (animation.js' player)
  // The player steps frames through OS.canvasAnimationFrame and waits for each to be drawn (a slow frame slows the
  // playback, never skips: a movie records every frame); the frames are view images as the shown field's, so pan /
  // zoom / resize / colours re-read the shown frame through the usual loadField path
  function frameReply(frame, viewKey) {
    // Promise [reply, indices, lut] of an animation frame at this view window and colours: the prefetched one, else
    // read now (kept until drawn, so a prefetch of the same frame waits for this read)
    if (frameCacheView !== viewKey) { frameCache.clear(); frameCacheView = viewKey; }
    const id = `${frame.key}|${frame.index}`;
    let entry = frameCache.get(id);
    if (!entry) {
      entry = readImage(`/api/animation/frame_image?key=${encodeURIComponent(frame.key)}&index=${frame.index}&${viewKey}`, null);
      entry.catch(() => {});   // a prefetched frame's failure is reported when it is shown
      frameCache.set(id, entry);
    }
    return entry;
  }

  // an animation key as POST /api/animation answers it (animation_api: an integer; a string is taken too)
  function isAnimationKey(key) { return (typeof key === 'string' && key !== '') || Number.isInteger(key); }

  function settleFrame(drawn) {
    if (!frameWaiter) return;
    const waiter = frameWaiter;
    frameWaiter = null;
    waiter.resolve(drawn);
  }

  function endAnimation(reason, message) {
    // the field view leaves the animation by itself (a new shown field, New / Open, another view, a stale or refused
    // frame): the player resets on 'canvas_animation_ended'; the caller reads the shown field when it stays
    if (!frameRequest.frame) return;
    frameRequest = { frame: null };
    ++fieldToken;   // a frame reply in flight is not drawn
    frameCache.clear();
    framePrefetch.key = null; framePrefetch.indices = [];
    settleFrame(false);
    OS.emit('canvas_animation_ended', { reason, message: message || '' });
  }

  function showAnimationFrame(frame) {
    // OS.canvasAnimationFrame: the field view shows frame {key, index} (null: the shown field); Promise of true once
    // that frame is drawn, false when superseded (a later call), refused / stale, or without a field view
    if (frame !== null && !(frame && isAnimationKey(frame.key) && Number.isInteger(frame.index) && frame.index >= 0)) {
      throw new TypeError(`OS.canvasAnimationFrame: frame must be null or {key, index}, got ${JSON.stringify(frame)}`);
    }
    settleFrame(false);   // the previous call's frame is superseded
    if (frame === null && !frameRequest.frame) return Promise.resolve(true);   // the view shows the shown field
    if (frame !== null && (!el || choices.mode !== 'field')) return Promise.resolve(false);   // no field view
    const request = frameRequest = { frame: frame && { key: frame.key, index: frame.index } };
    const promise = new Promise((resolve) => { frameWaiter = { request, resolve }; });
    if (frame === null) { ++fieldToken; frameCache.clear(); framePrefetch.indices = []; }   // no late frame over it
    loadField();
    return promise;
  }

  function prefetchFrames(key, indices) {
    // OS.canvasPrefetchFrames: read these frames ahead, in order, one at a time (a burst of reads would make the
    // server's ArrayStore evict ids before they are fetched); cached frames neither wanted nor asked for go
    if (!isAnimationKey(key) || !Array.isArray(indices)
        || !indices.every((index) => Number.isInteger(index) && index >= 0)) {
      throw new TypeError(`OS.canvasPrefetchFrames: expected (key, [index, ...]), got ${JSON.stringify([key, indices])}`);
    }
    framePrefetch.key = key;
    framePrefetch.indices = indices.slice(0, FRAME_PREFETCH_MAX);
    const keep = new Set(framePrefetch.indices.map((index) => `${key}|${index}`));
    const asked = frameRequest.frame;
    if (asked) keep.add(`${asked.key}|${asked.index}`);
    for (const id of [...frameCache.keys()]) if (!keep.has(id)) frameCache.delete(id);
    prefetchNext();
  }

  function prefetchNext() {
    if (framePrefetch.reading || !view || !el || choices.mode !== 'field' || framePrefetch.key === null) return;
    const viewKey = new URLSearchParams({ ...viewWindow(), ...colorQuery() }).toString();
    if (frameCacheView !== viewKey) { frameCache.clear(); frameCacheView = viewKey; }
    const key = framePrefetch.key;
    const index = framePrefetch.indices.find((at) => !frameCache.has(`${key}|${at}`));
    if (index === undefined) return;
    framePrefetch.reading = true;
    frameReply({ key, index }, viewKey).catch(() => {}).finally(() => { framePrefetch.reading = false; prefetchNext(); });
  }

  function scheduleImage() {
    // a pan / zoom / resize: the field's view image, the mesh view, the materials and the highlight fills again once
    // the view settles (VIEW_DELAY_MS)
    clearTimeout(imageTimer);
    if (!view) return;
    refreshViewForms();
    imageTimer = setTimeout(() => {
      if (scene && scene.valid) {
        loadMaterialView();
        if (selection && (selection.objects.length || selection.all)) loadSelection();
        if (hoverRequest) loadHover();
      }
      if (field) loadField();
      if (meshDrawing && meshDrawing.viewed) loadMeshView();
    }, VIEW_DELAY_MS);
  }

  function loadMeshView() {
    // the scene mesh's lines and density shade in this view (canvas_model.mesh_view): one request in flight, the
    // latest view next
    if (meshLoading) { meshAgain = true; return; }
    meshLoading = true;
    fetchMeshView().finally(() => {
      meshLoading = false;
      if (meshAgain) { meshAgain = false; loadMeshView(); }
    });
  }

  async function fetchMeshView() {
    const drawing = meshDrawing;
    if (!drawing || !drawing.viewed || !view) return;
    const rect = plotRect();
    const [u0, v0] = toWorld(rect.x, rect.y + rect.h), [u1, v1] = toWorld(rect.x + rect.w, rect.y);
    const measure = shownQualityMeasure();
    const query = viewQuery({ u0, u1, v0, v1, nu: Math.max(1, Math.round(rect.w)), nv: Math.max(1, Math.round(rect.h)),
                              ...(measure ? { quality: measure } : {}) });
    try {
      const [data, segments, shade, quality] = await readReply(async () => {
        const reply = await OS.api('/api/scene/mesh_view' + query);
        return [reply, await Promise.all(reply.sets.map((set) => fetchArray(set.segments))),
                reply.shade ? await fetchArray(reply.shade.image) : null,
                reply.quality ? await qualityArrays(reply.quality) : null];
      });
      if (meshDrawing !== drawing) return;   // another scene meanwhile: its own mesh view follows
      drawing.view = { frame: data.frame, sets: data.sets.map((set, k) => meshSet(segments[k], set.alpha)),
                       shade: data.shade ? { alpha: shade, shape: data.shade.image.shape, extent: data.shade.extent,
                                             canvas: null, color: null } : null,
                       quality: quality ? qualityDrawing(data.quality, quality) : null };
      syncQuality();
      draw();
    } catch (error) {
      if (meshDrawing === drawing) OS.showError(`Model view mesh: ${error.message || error}`);
    }
  }

  // ---------------------------------------------------------------- Colour by quality (app_state.mesh_quality)
  // the mesh view's element fills per view come with the mesh view reply (?quality=<measure>): fills per colour level
  // (one Path2D each, in the normalised mesh frame), the worst-per-block image of the smaller elements, the worst
  // elements' outlines, the legend texts. Drawn under the mesh lines; left out of Export plot (an overlay, as the ROI)
  function shownQualityMeasure() {
    const measures = scene && scene.mode === 'mesh' && meshDrawing ? meshDrawing.quality_measures || [] : [];
    return measures.some((m) => m.name === choices.quality) ? choices.quality : '';
  }

  async function qualityArrays(q) {
    const [polygons, levels, image, worst, lut] = await Promise.all([fetchArray(q.polygons), fetchArray(q.levels),
      q.image ? fetchArray(q.image) : null, fetchArray(q.worst), fetchArray(q.lut)]);
    return { polygons, levels, image, worst, lut };
  }

  function qualityDrawing(q, arrays) {
    const { polygons, levels, lut } = arrays, paths = new Map();
    for (let k = 0; k < levels.length; k++) {
      let path = paths.get(levels[k]);
      if (!path) { path = new Path2D(); paths.set(levels[k], path); }
      const o = 8 * k;
      path.moveTo(polygons[o], polygons[o + 1]); path.lineTo(polygons[o + 2], polygons[o + 3]);
      path.lineTo(polygons[o + 4], polygons[o + 5]); path.lineTo(polygons[o + 6], polygons[o + 7]); path.closePath();
    }
    const color = (level) => `rgb(${lut[3 * level]},${lut[3 * level + 1]},${lut[3 * level + 2]})`;
    return { measure: q.measure, fills: [...paths].map(([level, path]) => ({ path, color: color(level) })),
             image: arrays.image ? lutImage(arrays.image, q.image.shape, lut) : null, extent: q.extent,
             worst: arrays.worst, worstColor: q.worst_color, legend: q.legend, color,
             levelCount: q.lut.shape[0] };   // mesh_quality.QUALITY_LEVELS: the lut's rows
  }

  function drawQuality(quality, matrix, dpr) {
    // fills under the mesh lines (each stroked in its own colour too: no seams between neighbours)
    if (quality.image) drawImageAt(quality.image, quality.extent);
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.lineWidth = 0.75 * dpr;
    ctx.lineJoin = 'round';
    for (const fill of quality.fills) {
      const path = new Path2D();
      path.addPath(fill.path, matrix);
      ctx.fillStyle = ctx.strokeStyle = fill.color;
      ctx.fill(path);
      ctx.stroke(path);
    }
    ctx.restore();
  }

  function drawQualityWorst(quality, matrix, dpr) {
    // the worst elements: outlined, with a ring around each so a tiny one is found at any zoom
    const w = quality.worst;
    if (!w.length) return;
    const outline = new Path2D();
    const rings = [];
    for (let o = 0; o + 7 < w.length; o += 8) {
      outline.moveTo(w[o], w[o + 1]);
      for (let c = 2; c < 8; c += 2) outline.lineTo(w[o + c], w[o + c + 1]);
      outline.closePath();
      const cu = 0.25 * (w[o] + w[o + 2] + w[o + 4] + w[o + 6]), cv = 0.25 * (w[o + 1] + w[o + 3] + w[o + 5] + w[o + 7]);
      rings.push([matrix.a * cu + matrix.e, matrix.d * cv + matrix.f]);
    }
    const path = new Path2D();
    path.addPath(outline, matrix);
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.strokeStyle = quality.worstColor;
    ctx.lineWidth = 2 * dpr;
    ctx.stroke(path);
    ctx.lineWidth = 1.5 * dpr;
    ctx.beginPath();
    for (const [x, y] of rings) { ctx.moveTo(x + 10 * dpr, y); ctx.arc(x, y, 10 * dpr, 0, 2 * Math.PI); }
    ctx.stroke();
    ctx.restore();
  }

  function mountQualityLegend(q) {
    if (!document.getElementById('os-quality-css')) {
      const css = document.createElement('style');
      css.id = 'os-quality-css';
      css.textContent = `
        .quality-legend { float: right; margin: 4px 0 4px 10px; width: 236px; background: var(--panel);
          color: var(--ink); border: 1px solid var(--rule); border-radius: 6px; padding: 4px 8px 6px; font-size: 11px;
          box-shadow: 0 1px 4px rgba(0,0,0,.18); }
        .quality-legend summary { cursor: pointer; font-weight: 600; font-size: 12px; }
        .quality-legend canvas { display: block; width: 220px; margin-top: 4px; }
        .quality-legend .quality-ticks { position: relative; height: 13px; color: var(--ink-2); }
        .quality-legend .quality-ticks span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
        .quality-legend .quality-ticks span:first-child { transform: none; }
        .quality-legend .quality-ticks span:last-child { transform: translateX(-100%); }
        .quality-legend .quality-ends { display: flex; justify-content: space-between; color: var(--ink-2); }
        .quality-legend .quality-explanation { color: var(--ink-2); margin-top: 3px; }`;
      document.head.append(css);
    }
    Object.assign(ui, { qualityTitle: q('[data-role="quality-title"]'), qualityBar: q('[data-role="quality-bar"]'),
                        qualityTicks: q('[data-role="quality-ticks"]'), qualityHistogram: q('[data-role="quality-histogram"]'),
                        qualityLow: q('[data-role="quality-low"]'), qualityHigh: q('[data-role="quality-high"]'),
                        qualitySummary: q('[data-role="quality-summary"]'),
                        qualityExplanation: q('[data-role="quality-explanation"]') });
    // histogram bars: the hovered bar's count and range (server texts)
    ui.qualityHistogram.addEventListener('mousemove', (event) => {
      const legend = ui.qualityLegend.shown;
      if (!legend) return;
      const tips = legend.histogram.tips, rect = ui.qualityHistogram.getBoundingClientRect();
      const bin = Math.min(tips.length - 1, Math.max(0, Math.floor((event.clientX - rect.left) / rect.width * tips.length)));
      ui.qualityHistogram.title = tips[bin];
    });
  }

  function syncQuality() {
    // the Colour by choice (the shown mesh's measures) and the legend of the drawn quality
    if (!ui.qualityBox) return;
    const measures = scene && scene.mode === 'mesh' && meshDrawing ? meshDrawing.quality_measures || [] : [];
    ui.qualityBox.hidden = !measures.length;
    const key = JSON.stringify(measures.map((m) => m.name));
    if (ui.quality.dataset.key !== key) {
      ui.quality.dataset.key = key;
      ui.quality.replaceChildren(new Option('Off', ''), ...measures.map((m) => {
        const option = new Option(m.label, m.name);
        option.title = m.tip;
        return option;
      }));
    }
    ui.quality.value = shownQualityMeasure();
    const shown = meshDrawing && meshDrawing.view && meshDrawing.view.quality;
    const quality = shown && shown.measure === ui.quality.value ? shown : null;
    ui.qualityLegend.hidden = !quality;
    if (!quality || ui.qualityLegend.shown === quality.legend) return;
    const legend = ui.qualityLegend.shown = quality.legend;
    ui.qualityTitle.textContent = legend.title;
    ui.qualitySummary.textContent = legend.summary;
    ui.qualityExplanation.textContent = legend.explanation;
    ui.qualityLow.textContent = legend.histogram.low;
    ui.qualityHigh.textContent = legend.histogram.high;
    ui.qualityTicks.replaceChildren(...legend.ticks.map(([score, text]) => {
      const span = document.createElement('span');
      span.style.left = `${100 * score}%`;
      span.textContent = text;
      return span;
    }));
    const dpr = window.devicePixelRatio || 1;
    const bar = ui.qualityBar, histogram = ui.qualityHistogram;
    for (const c of [bar, histogram]) { c.width = Math.round(220 * dpr); c.height = Math.round(Number(c.getAttribute('height')) * dpr); }
    const bctx = bar.getContext('2d'), levels = quality.levelCount;
    for (let x = 0; x < bar.width; x++) {
      bctx.fillStyle = quality.color(Math.round((x / Math.max(1, bar.width - 1)) * (levels - 1)));
      bctx.fillRect(x, 0, 1, bar.height);
    }
    const hctx = histogram.getContext('2d'), counts = legend.histogram.counts;
    hctx.clearRect(0, 0, histogram.width, histogram.height);
    const top = Math.max(1, ...counts), width = histogram.width / counts.length;
    counts.forEach((count, k) => {   // a non-empty bar keeps at least 2 px: a few poor elements stay visible
      const height = count ? Math.max(2 * dpr, (count / top) * (histogram.height - dpr)) : 0;
      hctx.fillStyle = quality.color(legend.histogram.levels[k]);
      hctx.fillRect(k * width + dpr, histogram.height - height, width - 2 * dpr, height);
    });
    hctx.fillStyle = getComputedStyle(histogram).color;
    hctx.fillRect(0, histogram.height - dpr, histogram.width, dpr);
  }

  function scheduleReload() {
    // server events (a running sweep's steps, mesh store, issues): coalesced, and never cancelling a load in flight
    // (a newer load supersedes the older one: steps faster than a load would never show)
    clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => { if (sceneLoading) reloadAgain = true; else loadScene(); }, RELOAD_DELAY_MS);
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
    return imageCanvas(mask, shape, (value) => value ? colour : null, style.highlight_fill_alpha);
  }

  function alphaImage(alpha, shape, color) {
    // uint8 alpha (0 = transparent) of one [r, g, b] colour (the mesh density shade)
    return imageCanvas(alpha, shape, (value) => value === 0 ? null : [color[0], color[1], color[2], value], 255);
  }

  function lutImage(indices, shape, lut) {
    // uint8 colour indices (255 = not finite: transparent) through the server's (255, 3) lookup table
    return imageCanvas(indices, shape, (value) => value === 255 ? null
      : [lut[3 * value], lut[3 * value + 1], lut[3 * value + 2]], 255);
  }

  function imageCanvas(values, shape, colorOf, alpha) {
    // (nx, ny) C-order unsigned integer image (colour / material indices, a mask) -> an offscreen canvas, row 0 = top;
    // colorOf(value) -> [r, g, b(, a)] | null (transparent; a: alpha of that value, else `alpha`), asked once per
    // value up to the largest: one packed RGBA
    // palette read per pixel (a field image has up to DISPLAY_PIXELS_MAX = 4 M of them)
    if (!(values instanceof Uint8Array || values instanceof Uint16Array)) {
      throw new Error(`imageCanvas: uint8 / uint16 indices expected, got ${values && values.constructor.name}`);
    }
    if (!LITTLE_ENDIAN) throw new Error('imageCanvas: a big-endian platform (packed RGBA pixels assume little-endian)');
    const [nx, ny] = shape;
    if (values.length !== nx * ny) throw new Error(`imageCanvas: ${values.length} values for a ${nx} x ${ny} image`);
    let top = 0;
    for (let k = 0; k < values.length; k++) if (values[k] > top) top = values[k];
    const palette = new Uint32Array(top + 1);   // 0 = transparent
    for (let value = 0; value <= top; value++) {
      const color = colorOf(value);
      if (color) palette[value] = (((color.length > 3 ? color[3] : alpha) << 24) | (color[2] << 16) | (color[1] << 8)
                                   | color[0]) >>> 0;
    }
    const image = document.createElement('canvas');
    image.width = nx; image.height = ny;
    const imageCtx = image.getContext('2d');
    const data = imageCtx.createImageData(nx, ny);
    const pixels = new Uint32Array(data.data.buffer);
    for (let j = 0; j < ny; j++) {
      const row = (ny - 1 - j) * nx;
      for (let i = 0, k = j; i < nx; i++, k += ny) pixels[row + i] = palette[values[k]];
    }
    imageCtx.putImageData(data, 0, 0);
    return image;
  }

  function meshSet(values, alpha) {
    // a set of segments normalised ((p - origin) / length, float32): one Path2D, stroked in that frame
    const path = new Path2D();
    for (let i = 0; i + 3 < values.length; i += 4) { path.moveTo(values[i], values[i + 1]); path.lineTo(values[i + 2], values[i + 3]); }
    return { path, alpha: alpha / 255, values };
  }

  // ---------------------------------------------------------------- view transform and fit
  function margins() { return figure ? figure.margins : NO_FIGURE_MARGIN; }

  function plotRect() {
    const m = margins();
    return { x: m.left, y: m.top, w: Math.max(size.w - m.left - m.right, 10), h: Math.max(size.h - m.top - m.bottom, 10) };
  }

  function fitBox(box) {
    // the frame tight to the box (placePlot), the box over the whole frame (unequal scales where the frame could not
    // follow the box); 1D models: a line of zero height gets the u scale
    if (!box) return;
    const flat = flatBox(box), [axisU, axisV] = scene && scene.axes || [];
    const [u0, u1] = limitedRange(axisU, box[0], box[1]), [v0, v1] = limitedRange(axisV, box[2], box[3]);
    boxAspect = scene && scene.stretched || flat ? null : (v1 - v0) / (u1 - u0);
    placePlot();
    const rect = plotRect();
    const s = rect.w / (u1 - u0);
    view = { cx: 0.5 * (u0 + u1), cy: 0.5 * (v0 + v1), s, t: flat ? s : rect.h / (v1 - v0) };
  }

  function flatBox([u0, u1, v0, v1]) { return !(v1 - v0 > 1e-9 * Math.max(u1 - u0, 1e-30)); }

  function axisEntry(axis) { return (figure && figure.style.axis_view[axis]) || [null, null, null]; }

  function limitsMiss(axis, low, high) {
    // the typed limits of this axis show no part of low..high: typed for another model, not used
    const [first, last] = axisEntry(axis), bottom = first === null ? low : first, top = last === null ? high : last;
    return (first !== null || last !== null) && !(bottom < top && bottom < high && top > low);
  }

  function limitedRange(axis, low, high) {
    // the shown range [m] of an axis: its typed limits (Figure box), a free side FIT_PAD beyond the box
    const pad = FIT_PAD * Math.max(high - low, 1e-30);
    const [first, last] = limitsMiss(axis, low, high) ? [null, null] : axisEntry(axis);
    return [first === null ? low - pad : first, last === null ? high + pad : last];
  }

  function placePlot() {
    // the plot frame at the top of the area, tight to the fitted box's aspect but each view side at least
    // min_frame_fraction of its largest (the whole area without a box); the text box takes the rest
    if (!area) return;
    const areaW = Math.max(Math.floor(area.clientWidth), 60), areaH = Math.max(Math.floor(area.clientHeight), 60);
    // the text box: its text (laid out at the area's width) at a fit / resize; text changes in between scroll
    let textH = INFO_MIN_PX;
    if (style) {
      let needed = 4;   // the box's padding
      for (const child of ui.infoBox.children) needed += child.offsetHeight;   // hidden parts: 0
      textH = Math.max(INFO_MIN_PX, Math.min(needed, Math.floor(style.info_max_fraction * areaH)));
    }
    const maxH = Math.max(areaH - textH - READOUT_PX - 2, 50);
    let width = areaW, height = maxH;
    if (boxAspect != null) {
      const m = margins(), extraW = m.left + m.right, extraH = m.top + m.bottom;
      const largestW = Math.max(areaW - extraW, 1), largestH = Math.max(maxH - extraH, 1);
      let viewW = largestW, viewH = viewW * boxAspect;
      if (viewH > largestH) { viewH = largestH; viewW = viewH / boxAspect; }
      viewW = Math.max(viewW, style.min_frame_fraction * largestW);   // a box comes with a scene: style is set
      viewH = Math.max(viewH, style.min_frame_fraction * largestH);
      width = Math.min(Math.round(viewW + extraW), areaW);
      height = Math.min(Math.round(viewH + extraH), maxH);
    }
    wrap.style.left = Math.floor((areaW - width) / 2) + 'px';
    wrap.style.width = width + 'px';
    wrap.style.height = height + 'px';
    ui.readout.style.top = (height + 2) + 'px';
    ui.infoBox.style.top = (height + 2 + READOUT_PX) + 'px';
    setCanvasSize(width, height);
  }

  function applyFit(fit) {
    // when the view refits is decided by the server's keys (canvas_model.fit_state): another sweep value keeps the
    // zoom (unless another view plane comes with it); the same plane refits only when the geometry / mesh view's detail (PML cells, element ring) moved
    if (!fit || !fit.box) return;
    const viewPlane = (key) => JSON.parse(key)[0];
    if (fitted && view && fit.sweep !== fitted.sweep && viewPlane(fit.plane) === viewPlane(fitted.plane)) {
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
    scheduleImage();
  }

  function toScreen(x, y) {
    const rect = plotRect();
    return [rect.x + 0.5 * rect.w + (x - view.cx) * view.s, rect.y + 0.5 * rect.h - (y - view.cy) * view.t];
  }

  function toWorld(px, py) {
    const rect = plotRect();
    return [view.cx + (px - rect.x - 0.5 * rect.w) / view.s, view.cy - (py - rect.y - 0.5 * rect.h) / view.t];
  }

  // ---------------------------------------------------------------- colours
  function cssVar(name, fallback) {
    const value = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return value || fallback;
  }

  function highlightColor() { return scene.highlight_color; }   // app_state.canvas_scene.HIGHLIGHT_COLOR
  function fieldShown() { return !!(scene && scene.mode === 'field' && field); }
  function isDark() { return OS.theme() === 'dark'; }
  function fmt(value) { return Number.isFinite(value) ? String(Number(value.toPrecision(4))) : ''; }

  // ---------------------------------------------------------------- drawing (with rec set, also recorded [m])
  function dashName(dash) {
    return DASH_NAMES.find((name) => DASHES[name].join() === (dash || []).join()) || 'solid';
  }

  function runPoints(run) {
    // world points of a run's polylines, null between them (Export plot)
    const [first, count] = run;
    const points = [];
    for (let p = first; p < first + count; p++) {
      const start = scene.starts[p], stop = scene.starts[p + 1];
      if (stop - start < 2) continue;
      if (points.length) points.push(null);
      for (let k = start; k < stop; k++) points.push([scene.points[2 * k], scene.points[2 * k + 1]]);
    }
    return points;
  }

  function strokePoints(points, color, width, dash) {
    // world polyline(s) with null breaks
    if (rec) rec.push({ type: 'lines', points, color, width, dash: dashName(dash) });
    ctx.beginPath();
    let pen = false;
    for (const point of points) {
      if (!point) { pen = false; continue; }
      const [sx, sy] = toScreen(point[0], point[1]);
      if (pen) ctx.lineTo(sx, sy); else ctx.moveTo(sx, sy);
      pen = true;
    }
    ctx.setLineDash(dash || []);
    ctx.strokeStyle = color; ctx.lineWidth = width; ctx.stroke();
    ctx.setLineDash([]);
  }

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
    if (rec) rec.push({ type: 'lines', points: runPoints(run), color, width, dash: dashName(dash) });
    ctx.beginPath();
    tracePolylines(run, false);
    ctx.setLineDash(dash || []);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawSymbol(x, y, symbol, radius, fill, stroke, width) {
    if (rec) rec.push({ type: 'marker', x, y, symbol, size: 2 * radius, fill: fill || '', stroke: stroke || '', width: width || 1 });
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
    // a label on a translucent box anchored like a pg.TextItem (canvas._text_item): the box's edge / centre (align,
    // baseline in the text's own frame, turned by angle [rad, canvas sense]) at the point
    text = String(text);
    const back = isDark() ? TEXT_BOX_DARK : style.label_fill;
    const width = ctx.measureText(text).width + 2 * TEXT_PAD, height = TEXT_LINE_PX + 2 * TEXT_PAD;
    const bx = align === 'left' ? 0 : align === 'right' ? -width : -0.5 * width;
    const by = baseline === 'top' ? 0 : baseline === 'bottom' ? -height : -0.5 * height;
    const [sx, sy] = toScreen(x, y);
    if (rec) {   // recorded at the box centre: matplotlib aligns turned text by its turned box
      const cx = bx + 0.5 * width, cy = by + 0.5 * height, c = Math.cos(angle || 0), sn = Math.sin(angle || 0);
      const [wx, wy] = toWorld(sx + cx * c - cy * sn, sy + cx * sn + cy * c);
      rec.push({ type: 'text', x: wx, y: wy, text, color, ha: 'center', va: 'center', size: 12,
                 angle: angle ? -angle * 180 / Math.PI : 0, background: back });
    }
    ctx.save();
    ctx.translate(sx, sy);
    if (angle) ctx.rotate(angle);
    ctx.fillStyle = back;
    ctx.fillRect(bx, by, width, height);
    ctx.fillStyle = color;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(text, bx + 0.5 * width, by + 0.5 * height);
    ctx.restore();
  }

  function drawImageAt(image, extent) {
    if (rec) {
      if (!image.pngUrl) image.pngUrl = image.toDataURL('image/png');
      rec.push({ type: 'image', png: image.pngUrl, extent: Array.from(extent) });
    }
    const [x0, y1] = toScreen(extent[0], extent[3]);
    const [x1, y0] = toScreen(extent[1], extent[2]);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(image, x0, y1, x1 - x0, y0 - y1);
  }

  function fillBox(u0, u1, v0, v1, color) {
    if (rec) rec.push({ type: 'rect', extent: [u0, u1, v0, v1], color });
    const [a, b] = toScreen(u0, v1), [c, d] = toScreen(u1, v0);
    ctx.fillStyle = color;
    ctx.fillRect(a, b, c - a, d - b);
  }

  function strokeBox(box, color, width, dash) {
    const [u0, u1, v0, v1] = box;
    if (rec) rec.push({ type: 'lines', points: [[u0, v0], [u1, v0], [u1, v1], [u0, v1], [u0, v0]], color, width,
                        dash: dashName(dash) });
    const [a, b] = toScreen(u0, v1), [c, d] = toScreen(u1, v0);
    ctx.setLineDash(dash || []);
    ctx.strokeStyle = color; ctx.lineWidth = width;
    ctx.strokeRect(a, b, c - a, d - b);
    ctx.setLineDash([]);
  }

  function pixelRatio() {
    // device px per CSS px of the canvas backing store (not window.devicePixelRatio: it changes on a move to another
    // screen before watchPixelRatio resizes the store)
    return size.w > 0 ? canvas.width / size.w : window.devicePixelRatio || 1;
  }

  function watchPixelRatio() {
    // a move to a screen of another devicePixelRatio changes no CSS size (no ResizeObserver call): resize the store
    const query = matchMedia(`(resolution: ${window.devicePixelRatio || 1}dppx)`);
    query.addEventListener('change', () => { placePlot(); watchPixelRatio(); }, { once: true });
  }

  function draw() {
    if (!ctx) return;
    const dpr = pixelRatio();
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.w, size.h);
    const ink2 = cssVar('--ink-2', '#4a5160'), rule = cssVar('--rule', '#e2e5eb');
    const rect = plotRect();
    if (!figure) {   // the Figure style is loading
      ctx.strokeStyle = rule; ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);
      return;
    }
    // the background (all of it in the style's own colours, else the plot area in the theme's), axes and texts in the
    // foreground
    const colors = figureColors();
    if (recording && !colors.own) {   // a movie has no page behind the canvas (transparent = black): the panel's colour
      ctx.fillStyle = cssVar('--panel', '#ffffff');
      ctx.fillRect(0, 0, size.w, size.h);
    }
    ctx.fillStyle = colors.bg;
    if (colors.own) ctx.fillRect(0, 0, size.w, size.h); else ctx.fillRect(rect.x, rect.y, rect.w, rect.h);
    const title = shownTitle();
    if (title) {
      ctx.font = fontOf(figure.style.title_size);
      ctx.fillStyle = colors.fg; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillText(title, rect.x + 0.5 * rect.w, 0.5 * rect.y, rect.w);
    }
    ctx.font = '12px system-ui, sans-serif';   // labels on the plot (pg.TextItem: the application font)
    drawnTicks = null;
    if (!scene || !view) {
      ctx.strokeStyle = rule; ctx.strokeRect(rect.x, rect.y, rect.w, rect.h);
      return;
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(rect.x, rect.y, rect.w, rect.h); ctx.clip();
    if (fieldShown()) {
      for (const shown of field.images) drawImageAt(shown.image, shown.window);
    }
    const ticks = drawnTicks = axesShown() ? axisTicks() : null;
    if (ticks && figure.style.grid) drawGrid(colors.fg, ticks);
    if (scene.valid) drawModel(ink2);
    if (scene.valid && !rec && !recording) drawOverlays();   // a movie (recording) is clean as an export
    ctx.restore();
    if (fieldShown()) drawColorbar(colors.fg);
    if (ticks) drawAxes(colors.fg, ticks); else drawScaleBar();
  }

  function drawModel(ink2) {
    const dark = scene.dark || isDark();
    const outline = dark ? 'rgba(255,255,255,0.82)' : 'rgba(40,40,40,0.86)';
    if (scene.mode === 'geometry' && materialImage) drawMaterials();
    if (scene.layer_shade) fillBox(0, scene.size[0], scene.layer_shade[0], scene.layer_shade[1], style.layer_shade);
    if (scene.absorbing) for (const [u0, u1, v0, v1] of scene.absorbing.rings) fillBox(u0, u1, v0, v1, style.absorbing_fill);
    // mesh lines and the domain outline stay dark over a dark field (only object outlines turn light); the dark theme
    // draws them light
    if (meshDrawing) drawMesh(isDark());
    if (scene.outlines_hidden) return;   // a 3D side cut of an earlier build on a now-2D model
    strokeRun(scene.domain, isDark() ? '#ffffff' : '#000000', 1.5);
    drawObjects(outline, ink2);
    if (scene.mode === 'geometry') {
      drawFeatures();
      drawFaces(isDark() ? cssVar('--accent', '#6ea0ff') : (scene.face_label_color || '#204a87'));
    }
    drawCutLine();
    drawSelection();
    if (!recording) drawHover();   // a tree / settings hover is no part of a movie
  }

  function drawMesh(dark) {
    const shown = meshDrawing.view;
    const base = dark ? '255,255,255' : style.grid_line_rgb.join(',');
    if (shown && shown.shade) {   // lines closer than MESH_LINE_MIN_PX: their density as a shade of the line colour
      if (shown.shade.color !== base) {
        shown.shade.canvas = alphaImage(shown.shade.alpha, shown.shade.shape, base.split(',').map(Number));
        shown.shade.color = base;
      }
      drawImageAt(shown.shade.canvas, shown.shade.extent);
    }
    const frame = shown ? shown.frame : meshDrawing.frame, sets = shown ? shown.sets : [];
    const [ox, oy] = toScreen(frame.origin[0], frame.origin[1]);
    const dpr = pixelRatio();
    // normalised units -> device px (u and v scale apart with 'Stretch z'); stroked untransformed: 1 CSS px lines
    const matrix = new DOMMatrix([dpr * view.s * frame.length, 0, 0, -dpr * view.t * frame.length, dpr * ox, dpr * oy]);
    const quality = shown && shown.quality && !rec && shown.quality.measure === shownQualityMeasure() ? shown.quality : null;
    if (quality) drawQuality(quality, matrix, dpr);
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.lineWidth = dpr;
    for (const set of sets) {
      const path = new Path2D();
      path.addPath(set.path, matrix);
      ctx.strokeStyle = `rgba(${base},${set.alpha})`;
      ctx.stroke(path);
      if (rec) {
        const points = [], a = set.values;
        for (let i = 0; i + 3 < a.length; i += 4) {
          if (points.length) points.push(null);
          points.push([frame.origin[0] + a[i] * frame.length, frame.origin[1] + a[i + 1] * frame.length],
                      [frame.origin[0] + a[i + 2] * frame.length, frame.origin[1] + a[i + 3] * frame.length]);
        }
        rec.push({ type: 'lines', points, color: `rgba(${base},${set.alpha})`, width: 1, dash: 'solid' });
      }
    }
    ctx.restore();
    if (quality) drawQualityWorst(quality, matrix, dpr);
    if (meshDrawing.polylines) strokeRun(meshDrawing.polylines, `rgba(${base},${style.grid_line_alpha})`, 1);
    if (meshDrawing.window) strokeBox(meshDrawing.window, '#606060', 1, DASHES.dash);
  }

  function drawObjects(color, labelColor) {
    const consumedColor = color.replace(/[\d.]+\)$/, '0.5)');
    for (const object of scene.objects) {
      if (object.hidden) continue;
      strokeRun(object.lines, object.consumed ? consumedColor : color, object.consumed ? 1 : 1.5,
                object.consumed ? DASHES.dash : null);
      for (const [x, y] of markersOf(object.lines)) drawSymbol(x, y, 'plus', 5.5, null, color, 1.5);
      if (object.label) {   // canvas_model.label_point: on the object (a shell's not in its hole)
        drawText(object.name, object.label[0], object.label[1], isDark() ? labelColor : '#404040', 'center', 'middle');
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
    const ends = line.axis === 'x' ? [[line.position, 0], [line.position, scene.size[1]]]
      : [[0, line.position], [scene.size[0], line.position]];
    strokePoints(ends, style.cut_line, 2, DASHES.dash);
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
    if (interfaceSegments) strokePoints(segmentPoints(interfaceSegments), color, 4);
  }

  function segmentPoints(a) {
    // (2k, 2) segment end points -> world points with null between segments
    const points = [];
    for (let i = 0; i + 3 < a.length; i += 4) {
      if (points.length) points.push(null);
      points.push([a[i], a[i + 1]], [a[i + 2], a[i + 3]]);
    }
    return points;
  }

  function drawHover() {
    // hover highlight of a settings / tree entry (OS.highlight): dashed, in the hover colour
    if (!hover || hover.data.revision !== scene.revision) return;
    const color = scene.hover_color, data = hover.data;
    if (hover.mask && data.mask_extent) drawImageAt(hover.mask, data.mask_extent);
    const faces = new Map(scene.faces.map((face) => [face.name, face]));
    const objects = new Map(scene.objects.map((object) => [object.name, object]));
    for (const name of data.faces) if (faces.has(name)) strokeRun(faces.get(name).lines, color, 3, DASHES.dash);
    for (const name of data.objects) if (objects.has(name)) strokeRun(objects.get(name).lines, color, 3, DASHES.dash);
    for (const [x, y] of data.points) drawSymbol(x, y, 'circle', 11, null, color, 3);
  }

  // ---------------------------------------------------------------- ROI, draw tools, line profile (overlays)
  function activeRoi() {
    const roi = selection && selection.roi;
    return roi && scene && scene.valid && scene.mode !== 'field' && selection.revision === scene.revision
      && tool === 'select' ? roi : null;
  }

  function roiOutline(kind, g) {
    if (kind === 'rectangle') return [[g.x0, g.y0], [g.x1, g.y0], [g.x1, g.y1], [g.x0, g.y1], [g.x0, g.y0]];
    if (kind === 'circle' || kind === 'ellipse') {
      const a = kind === 'circle' ? g.r : g.a, b = kind === 'circle' ? g.r : g.b;
      const angle = kind === 'ellipse' ? g.angle * Math.PI / 180 : 0, c = Math.cos(angle), sn = Math.sin(angle);
      const points = [];
      for (let k = 0; k <= 72; k++) {
        const phi = 2 * Math.PI * k / 72, u = a * Math.cos(phi), v = b * Math.sin(phi);
        points.push([g.cx + u * c - v * sn, g.cy + u * sn + v * c]);
      }
      return points;
    }
    if (kind === 'polygon') return g.points.concat([g.points[0]]);
    if (kind === 'line') return [[g.x0, g.y0], [g.x1, g.y1]];
    return [];
  }

  function roiHandles(kind, g) {
    if (kind === 'rectangle') {
      return [['x0', 'y0'], ['x1', 'y0'], ['x1', 'y1'], ['x0', 'y1']].map((corner) =>
        ({ grip: { corner }, x: g[corner[0]], y: g[corner[1]] }));
    }
    if (kind === 'circle') return [{ grip: { radius: true }, x: g.cx + g.r, y: g.cy }];
    if (kind === 'ellipse') {
      const angle = g.angle * Math.PI / 180, c = Math.cos(angle), sn = Math.sin(angle);
      return [{ grip: { axis: 'a' }, x: g.cx + g.a * c, y: g.cy + g.a * sn },
              { grip: { axis: 'b' }, x: g.cx - g.b * sn, y: g.cy + g.b * c }];
    }
    if (kind === 'polygon') return g.points.map(([x, y], vertex) => ({ grip: { vertex }, x, y }));
    if (kind === 'line') return [{ grip: { end: 0 }, x: g.x0, y: g.y0 }, { grip: { end: 1 }, x: g.x1, y: g.y1 }];
    return [{ grip: { body: true }, x: g.x, y: g.y }];
  }

  function segmentDistancePx(px, py, a, b) {
    const [ax, ay] = toScreen(a[0], a[1]), [bx, by] = toScreen(b[0], b[1]);
    const dx = bx - ax, dy = by - ay, length2 = dx * dx + dy * dy;
    const t = length2 > 0 ? Math.min(1, Math.max(0, ((px - ax) * dx + (py - ay) * dy) / length2)) : 0;
    return Math.hypot(px - ax - t * dx, py - ay - t * dy);
  }

  function roiContains(kind, g, x, y, px, py) {
    if (kind === 'rectangle') {
      return x >= Math.min(g.x0, g.x1) && x <= Math.max(g.x0, g.x1) && y >= Math.min(g.y0, g.y1) && y <= Math.max(g.y0, g.y1);
    }
    if (kind === 'circle') return Math.hypot(x - g.cx, y - g.cy) <= g.r;
    if (kind === 'ellipse') {
      const angle = g.angle * Math.PI / 180, dx = x - g.cx, dy = y - g.cy;
      const u = dx * Math.cos(angle) + dy * Math.sin(angle), v = -dx * Math.sin(angle) + dy * Math.cos(angle);
      return (u / g.a) ** 2 + (v / g.b) ** 2 <= 1;
    }
    if (kind === 'polygon') {
      let inside = false;
      const points = g.points;
      for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
        const [xi, yi] = points[i], [xj, yj] = points[j];
        if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
      }
      return inside;
    }
    if (kind === 'line') return segmentDistancePx(px, py, [g.x0, g.y0], [g.x1, g.y1]) <= GRIP_PX;
    return false;
  }

  function roiGrip(px, py) {
    // the handle under the pointer, else {body} inside the shape (drag moves it), else null
    const roi = activeRoi();
    if (!roi) return null;
    for (const handle of roiHandles(roi.kind, roi.geometry)) {
      const [hx, hy] = toScreen(handle.x, handle.y);
      if (Math.abs(px - hx) <= GRIP_PX && Math.abs(py - hy) <= GRIP_PX) return handle.grip;
    }
    if (roi.kind === 'polygon') {   // pg.PolyLineROI segments: a click inserts a vertex after `edge`
      const points = roi.geometry.points;
      for (let edge = 0; edge < points.length; edge++) {
        if (segmentDistancePx(px, py, points[edge], points[(edge + 1) % points.length]) <= GRIP_PX) return { edge };
      }
    }
    const [x, y] = toWorld(px, py);
    return roiContains(roi.kind, roi.geometry, x, y, px, py) ? { body: true } : null;
  }

  function movedRoi(kind, start, grip, dx, dy, world) {
    // handle dragging only (no rules): the server reads the geometry back (canvas_edit.roi_params) on release
    const g = JSON.parse(JSON.stringify(start));
    if (grip.body || grip.edge != null) {
      for (const key of ['x0', 'x1', 'cx', 'x']) if (key in g) g[key] += dx;
      for (const key of ['y0', 'y1', 'cy', 'y']) if (key in g) g[key] += dy;
      if (g.points) g.points = g.points.map(([x, y]) => [x + dx, y + dy]);
    } else if (grip.corner) {
      g[grip.corner[0]] = world[0]; g[grip.corner[1]] = world[1];
    } else if (grip.radius) {
      g.r = Math.hypot(world[0] - g.cx, world[1] - g.cy);
    } else if (grip.axis === 'a') {
      g.a = Math.hypot(world[0] - g.cx, world[1] - g.cy);
      g.angle = Math.atan2(world[1] - g.cy, world[0] - g.cx) * 180 / Math.PI;
    } else if (grip.axis === 'b') {
      g.b = Math.hypot(world[0] - g.cx, world[1] - g.cy);
    } else if (grip.vertex != null) {
      g.points[grip.vertex] = [world[0], world[1]];
    } else if (grip.end != null) {
      if (grip.end === 0) { g.x0 = world[0]; g.y0 = world[1]; } else { g.x1 = world[0]; g.y1 = world[1]; }
    }
    return g;
  }

  function drawHandle(x, y, color) {
    const [sx, sy] = toScreen(x, y);
    ctx.fillStyle = '#ffffff'; ctx.strokeStyle = color; ctx.lineWidth = 1.5;
    ctx.fillRect(sx - HANDLE_PX, sy - HANDLE_PX, 2 * HANDLE_PX, 2 * HANDLE_PX);
    ctx.strokeRect(sx - HANDLE_PX, sy - HANDLE_PX, 2 * HANDLE_PX, 2 * HANDLE_PX);
  }

  function drawOverlays() {
    const colors = scene.edit_colors;
    const roi = activeRoi();
    if (roi) {
      const outline = roiOutline(roi.kind, roi.geometry);
      if (outline.length) strokePoints(outline, colors.roi, 2);
      for (const handle of roiHandles(roi.kind, roi.geometry)) drawHandle(handle.x, handle.y, colors.roi);
    }
    if (rubber && rubber.points && rubber.points.length) strokePoints(rubber.points, colors.draw, 2, DASHES.dash);
    if (polygon.length) {
      strokePoints(polygon.concat(cursorPoint ? [cursorPoint] : []), colors.draw, 2, DASHES.dash);
      for (const [x, y] of polygon) drawSymbol(x, y, 'circle', 3, colors.draw, null, 0);
    }
    if (profile && tool === 'profile' && fieldShown()) {
      strokePoints([profile.p0, profile.p1], colors.profile, 2);
      drawHandle(profile.p0[0], profile.p0[1], colors.profile);
      drawHandle(profile.p1[0], profile.p1[1], colors.profile);
    }
    if (shapeTool()) OS.drawTools.drawOverlay();   // shape preview, snap marker, grid (draw_tools.js)
    else if (OS.editTools) OS.editTools.drawOverlay();   // selection frame, handles, drag preview (edit_tools.js)
  }

  function drawColorbar(fg) {
    // the colour bar in the axes style (pens, tick font / length / direction)
    const S = figure.style, data = field.data, lut = field.lut;
    const rect = plotRect();
    const x = rect.x + rect.w + COLORBAR_GAP, w = COLORBAR_W, top = rect.y, h = rect.h;
    for (let k = 0; k < h; k++) {
      const index = Math.min(254, Math.max(0, Math.round((1 - k / Math.max(h - 1, 1)) * 254)));
      ctx.fillStyle = `rgb(${lut[3 * index]},${lut[3 * index + 1]},${lut[3 * index + 2]})`;
      ctx.fillRect(x, top + k, w, 1);
    }
    ctx.strokeStyle = fg;
    if (S.axis_width > 0) { ctx.lineWidth = S.axis_width * PX_PER_PT; ctx.strokeRect(x, top, w, h); }
    const length = S.tick_length * PX_PER_PT, out = S.tick_direction === 'out';
    ctx.font = fontOf(S.tick_label_size); ctx.fillStyle = fg; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    ctx.lineWidth = S.tick_width * PX_PER_PT;
    const span = data.high - data.low;
    for (const [position, text] of data.ticks) {
      const y = top + (span > 0 ? (1 - (position - data.low) / span) : 0.5) * h;
      if (S.tick_width > 0) {
        ctx.beginPath(); ctx.moveTo(x + w, y); ctx.lineTo(x + w + (out ? length : -length), y); ctx.stroke();
      }
      ctx.fillText(text, x + w + (out ? length : 0) + 4, y);
    }
  }

  // ---------------------------------------------------------------- Figure style (the Figure box: canvas_plot_style)
  function axesShown() { return !!figure && !figure.style.scale_bar; }

  function fontOf(sizePt, bold) {
    const family = figure.style.font_family ? `"${figure.style.font_family}", ` : '';
    return `${bold ? 'bold ' : ''}${sizePt * PX_PER_PT}px ${family}system-ui, sans-serif`;
  }

  function figureColors() {
    // the style's colours where they differ from the PlotStyle defaults (OSPlot.ownColors, as plot.js), else the
    // theme's: the export keeps the style's either way
    const own = OSPlot.ownColors(figure.style);
    return { own, fg: own ? figure.style.foreground : cssVar('--ink', '#16181d'),
             bg: own ? figure.style.background : isDark() ? cssVar('--view-top', '#1b1f29') : '#ffffff' };
  }

  function shownTitle() { return figure.style.title || ownTitle(); }
  // the drawn field image's own title (one frame of a live run with its image), else the scene's
  function ownTitle() { return (fieldShown() ? field.data.title : scene && scene.title) || ''; }

  function frameMargins(style) {
    // CSS px around the plot area from the style's fonts and ticks, fixed per style (zooming never moves the frame):
    // the title row, the tick labels + axis label (axes shown) and the colour bar column (always kept)
    ctx.save();
    ctx.font = fontOf(style.tick_label_size);
    const tickW = ctx.measureText(TICK_WIDTH_TEMPLATE).width, colorbarW = ctx.measureText(COLORBAR_TEMPLATE).width;
    ctx.restore();
    const tickH = 1.2 * style.tick_label_size * PX_PER_PT, labelH = 1.2 * style.label_size * PX_PER_PT;
    const out = style.tick_direction === 'out' ? style.tick_length * PX_PER_PT : 0;
    const top = Math.max(1.6 * style.title_size * PX_PER_PT, 8);
    const colorbar = COLORBAR_GAP + COLORBAR_W + out + 4 + colorbarW;
    if (style.scale_bar) return { left: 8, right: 8 + colorbar, top, bottom: 8 };
    return { left: 4 + labelH + tickW + 4 + out, right: 14 + colorbar, top, bottom: 4 + tickH + labelH + out + 4 };
  }

  async function loadFigure() {
    // the stored Figure style as the export draws it (every field; the scale bar's derived style)
    try {
      const data = await OS.api('/api/scene/figure_style');
      if (!ctx) return;
      const before = figure && figure.style;
      figure = { style: data.style, scale_bar: data.scale_bar, margins: null };
      figure.margins = frameMargins(data.style);
      ui.axes.checked = !data.style.scale_bar;
      const changed = (name) => JSON.stringify(before ? before[name] : null) !== JSON.stringify(data.style[name]);
      if (changed('axis_view') && scene && scene.fit) { fitBox(scene.fit.box); scheduleImage(); } else placePlot();
      if (changed('temperature_unit') || changed('colorbar_step')) {   // the server writes the labels
        convertColorLimits();
        frameCacheView = '';
        if (field) loadField();
      }
      refreshViewForms();
      draw();
    } catch (error) {
      OS.showError(`Model view figure style: ${error.message || error}`);
    }
  }

  function askFigurePath() {
    // the server's file browser (start folder and remembered export folder); 'Export figure', <view>.pdf,
    // results_plots.PLOT_FILE_TYPES
    return OS.fileDialog({ mode: 'save', title: 'Export figure', kind: 'export', initialName: `${choices.mode}.pdf`,
                           filter: tools.plot_export_suffixes });
  }

  // ---- typed view (the Figure box' first group: PlotStyle.axis_view / colorbar_step, app_state.figure_view)
  const ZERO_CELSIUS = 273.15;
  let limitZero = 0;                // K that reads 0 in the typed colour limits (canvas_field.shown_zero)
  const viewForms = [];             // {refresh()} of every Figure box

  function shownZero() {
    return field && field.data.temperature && figure && figure.style.temperature_unit === 'C' && !ui.log.checked
      ? ZERO_CELSIUS : 0;
  }

  function convertColorLimits() {   // the typed colour limits keep their value when the unit of the labels changes
    const zero = shownZero();
    for (const input of zero !== limitZero ? [ui.low, ui.high] : []) {
      const text = input.value.trim(), value = Number(text);
      if (text && Number.isFinite(value)) input.value = String(Number((value + limitZero - zero).toFixed(9)));
    }
    limitZero = zero;
  }

  function refreshViewForms() { for (const form of viewForms) form.refresh(); }

  function viewForm(tips) {
    // limits and tick step of both shown axes, the colour bar's tick step; each typed value is checked and stored by
    // the server (POST /api/scene/figure_view), a refused one stays red with the message under the rows
    const grid = document.createElement('div'), message = document.createElement('div'), box = document.createElement('fieldset');
    const legend = document.createElement('legend');
    legend.textContent = 'View';
    grid.className = 'osp-grid';
    message.style.color = 'var(--error)';
    message.setAttribute('role', 'alert');
    const cell = (text) => { const span = document.createElement('span'); span.textContent = text; return span; };
    const input = (label, title, commit) => {
      const edit = document.createElement('input');
      edit.type = 'text'; edit.size = 8; edit.title = title; edit.setAttribute('aria-label', label);
      edit.addEventListener('change', commit);
      return edit;
    };
    const put = (edit, text) => {
      if (document.activeElement !== edit && !edit.classList.contains('osp-bad')) edit.value = text;
    };
    const mark = (edits, bad) => { for (const edit of edits) edit.classList.toggle('osp-bad', bad); };
    const send = async (body, edits) => {
      try {
        const reply = await OS.post('/api/scene/figure_view', { scale: scene.scale, unit: scene.unit, ...body });
        mark(edits, false);
        message.textContent = '';
        figureStore.accept(reply.style);
      } catch (error) {
        mark(edits, true);
        message.textContent = error.reason || error.message || String(error);
      }
    };
    const rows = [0, 1].map((k) => {
      const row = { name: cell(''), unit: cell('') };
      const commit = () => {
        const axis = scene.axes[k], extent = scene.fit.box.slice(2 * k, 2 * k + 2);
        send({ axes: { [axis]: { texts: row.edits.map((edit) => edit.value), extent } } }, row.edits);
      };
      const where = k ? 'vertical' : 'horizontal';
      row.edits = [input(`Lowest ${where} value`, tips.scene_limit.replace('{axis}', `${where} value`), commit),
                   input(`Highest ${where} value`, tips.scene_limit.replace('{axis}', `${where} value`), commit),
                   input(`Tick step of the ${where} axis`, tips.scene_step.replace('{axis}', where), commit)];
      return row;
    });
    const bar = { name: cell('Colour bar'), unit: cell('') };
    const levels = () => (field ? { low: field.data.low, high: field.data.high, log: field.data.log, unit: field.data.unit } : null);
    bar.edit = input('Tick step of the colour bar', tips.colorbar_step,
                     () => send({ colorbar_step: bar.edit.value, levels: levels() }, [bar.edit]));
    const clear = document.createElement('button');
    clear.type = 'button'; clear.textContent = 'Automatic';
    clear.title = 'Clear the limits and tick steps of every view';
    clear.addEventListener('click', () => {
      mark([...rows[0].edits, ...rows[1].edits, bar.edit], false);
      message.textContent = '';
      figureStore.reset(['axis_view', 'colorbar_step']).catch(() => {});
    });
    const parts = (row) => [row.name, ...row.edits, row.unit];
    grid.append(cell(''), cell('Lowest'), cell('Highest'), cell('Tick step'), cell(''), ...parts(rows[0]), ...parts(rows[1]),
                bar.name, cell(''), cell(''), bar.edit, bar.unit);
    box.append(legend, grid, message, clear);
    const shown = (value, scale) => (value === null ? '' : String(Number((value / scale).toPrecision(9))));
    function refresh() {
      const ready = !!(scene && scene.valid && scene.fit && scene.fit.box && figure && view);
      for (const edit of [...rows[0].edits, ...rows[1].edits, bar.edit]) edit.disabled = !ready;
      if (!ready) return;
      const range = viewWindow(), missed = [];
      rows.forEach((row, k) => {
        const axis = scene.axes[k], entry = axisEntry(axis);
        for (const part of parts(row)) part.hidden = k === 1 && flatBox(scene.fit.box);
        row.name.textContent = axis; row.unit.textContent = scene.unit;
        row.edits.forEach((edit, j) => put(edit, shown(entry[j], scene.scale)));
        [k ? range.v0 : range.u0, k ? range.v1 : range.u1].forEach((value, j) => {
          row.edits[j].placeholder = String(Number((value / scene.scale).toPrecision(4)));
        });
        row.edits[2].placeholder = 'automatic';
        if (limitsMiss(axis, ...scene.fit.box.slice(2 * k, 2 * k + 2))) missed.push(axis);
      });
      put(bar.edit, figure.style.colorbar_step ? String(figure.style.colorbar_step) : '');
      bar.edit.placeholder = 'automatic';
      bar.unit.textContent = field ? field.data.unit : '';
      const bad = [...rows[0].edits, ...rows[1].edits, bar.edit].some((edit) => edit.classList.contains('osp-bad'));
      if (!bad) message.textContent = missed.length ? `The limits of ${missed.join(' and ')} show no part of this model: not used.` : '';
    }
    viewForms.push({ refresh });
    refresh();
    return box;
  }

  function figureBox(container) {
    // one more Figure box over the shared style (the export file is the canvas', kept in step across the boxes)
    const box = OSPlot.createControls(container, {
      store: figureStore, mode: 'scene', onExport: exportPlot, viewForm,
      chooseExport: askFigurePath,
      onExportPath: (path) => { exportFile = path; for (const other of figureBoxes) other.setExportPath(path); },
    });
    box.setExportPath(exportFile);
    figureBoxes.push(box);
    return box;
  }

  function axisTicks() {
    // {x, y} ticks of the shown axes (OSPlot.computeTicks), in metres, labelled in scene units
    // (results_plots.axis_tick_strings' mirror: scene_export checks the texts)
    const S = figure.style, rect = plotRect(), scale = 1 / scene.scale, [u, v] = scene.axes;
    const [u0, v0] = toWorld(rect.x, rect.y + rect.h), [u1, v1] = toWorld(rect.x + rect.w, rect.y);
    ctx.save();
    ctx.font = fontOf(S.tick_label_size);
    const line = 1.2 * S.tick_label_size * PX_PER_PT;
    const text = (vertical) => ({ width: (t) => ctx.measureText(t).width, line, vertical });
    const ticks = { x: OSPlot.computeTicks(u0, u1, rect.w, false, scale, text(false), S.minor_ticks, axisEntry(u)[2] || 0),
                    y: OSPlot.computeTicks(v0, v1, rect.h, false, scale, text(true), S.minor_ticks, axisEntry(v)[2] || 0) };
    ctx.restore();
    return ticks;
  }

  function axisLabels() {
    // 'u (unit)' / 'v (unit[, stretched])'; the style's x / y label replaces the whole text
    const [u, v] = scene.axes || ['x', 'y'];
    const stretched = scene.stretched ? ', stretched' : '';
    return { x: figure.style.x_label || `${u} (${scene.unit})`, y: figure.style.y_label || `${v} (${scene.unit}${stretched})` };
  }

  function drawGrid(fg, ticks) {
    // the export's grid: foreground lines at the major ticks, grid_alpha, half the axis width
    const S = figure.style, rect = plotRect();
    ctx.save();
    ctx.globalAlpha = S.grid_alpha; ctx.strokeStyle = fg; ctx.lineWidth = Math.max(0.5 * S.axis_width * PX_PER_PT, 0.5);
    ctx.beginPath();
    for (const value of ticks.x.major) { const [sx] = toScreen(value, 0); ctx.moveTo(sx, rect.y); ctx.lineTo(sx, rect.y + rect.h); }
    for (const value of ticks.y.major) { const [, sy] = toScreen(0, value); ctx.moveTo(rect.x, sy); ctx.lineTo(rect.x + rect.w, sy); }
    ctx.stroke();
    ctx.restore();
  }

  function drawAxes(fg, ticks) {
    // axis / tick widths, tick length (minor ticks two thirds) and direction, the frame on all sides (boxed: ticks, no
    // labels), tick label and axis label fonts
    const S = figure.style, rect = plotRect(), pt = PX_PER_PT;
    const labels = axisLabels();
    const length = S.tick_length * pt, out = S.tick_direction === 'out' ? 1 : -1;
    const left = rect.x, right = rect.x + rect.w, top = rect.y, bottom = rect.y + rect.h;
    ctx.strokeStyle = fg; ctx.fillStyle = fg; ctx.lineCap = 'butt';
    if (S.axis_width > 0) {
      ctx.lineWidth = S.axis_width * pt;
      ctx.beginPath();
      ctx.moveTo(left, top); ctx.lineTo(left, bottom); ctx.lineTo(right, bottom);
      if (S.boxed) { ctx.lineTo(right, top); ctx.lineTo(left, top); }
      ctx.stroke();
    }
    const levels = (axis) => [[axis.major, length], [axis.minor, length * 2 / 3]];   // minor: 2/3 (curve_figure)
    if (S.tick_width > 0) {
      ctx.lineWidth = S.tick_width * pt;
      ctx.beginPath();
      for (const [values, tick] of levels(ticks.x)) {
        for (const value of values) {
          const [sx] = toScreen(value, 0);
          ctx.moveTo(sx, bottom); ctx.lineTo(sx, bottom + out * tick);
          if (S.boxed) { ctx.moveTo(sx, top); ctx.lineTo(sx, top - out * tick); }
        }
      }
      for (const [values, tick] of levels(ticks.y)) {
        for (const value of values) {
          const [, sy] = toScreen(0, value);
          ctx.moveTo(left, sy); ctx.lineTo(left - out * tick, sy);
          if (S.boxed) { ctx.moveTo(right, sy); ctx.lineTo(right + out * tick, sy); }
        }
      }
      ctx.stroke();
    }
    const gap = Math.max(out * length, 0) + 3;
    ctx.font = fontOf(S.tick_label_size);
    ctx.textAlign = 'center'; ctx.textBaseline = 'top';
    ticks.x.major.forEach((value, k) => { if (ticks.x.majorLabels[k]) ctx.fillText(ticks.x.majorLabels[k], toScreen(value, 0)[0], bottom + gap); });
    ticks.x.minor.forEach((value, k) => { if (ticks.x.minorLabels[k]) ctx.fillText(ticks.x.minorLabels[k], toScreen(value, 0)[0], bottom + gap); });
    ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
    ticks.y.major.forEach((value, k) => { if (ticks.y.majorLabels[k]) ctx.fillText(ticks.y.majorLabels[k], left - gap, toScreen(0, value)[1]); });
    ticks.y.minor.forEach((value, k) => { if (ticks.y.minorLabels[k]) ctx.fillText(ticks.y.minorLabels[k], left - gap, toScreen(0, value)[1]); });
    ctx.font = fontOf(S.label_size);
    ctx.textAlign = 'center'; ctx.textBaseline = 'bottom';
    ctx.fillText(labels.x, rect.x + 0.5 * rect.w, size.h - 3);
    ctx.save();
    ctx.translate(3 + 0.6 * S.label_size * pt, rect.y + 0.5 * rect.h); ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = 'middle';
    ctx.fillText(labels.y, 0, 0);
    ctx.restore();
  }

  function contentBounds() {
    // [u0, u1, v0, v1] [m] of the drawn images (overlays never count), null without one: the scale bar sits in its
    // corner
    const boxes = [];
    if (scene.mode === 'geometry' && materialImage) boxes.push(scene.preview.extent);
    if (fieldShown()) boxes.push(field.data.extent);
    if (maskImage && selection && selection.mask_extent && selection.revision === scene.revision) boxes.push(scene.extent);
    if (hover && hover.mask && hover.data.mask_extent && hover.data.revision === scene.revision) boxes.push(scene.extent);
    if (!boxes.length) return null;
    return [Math.min(...boxes.map((b) => b[0])), Math.max(...boxes.map((b) => b[1])),
            Math.min(...boxes.map((b) => b[2])), Math.max(...boxes.map((b) => b[3]))];
  }

  function scaleBarChoice() {
    // the longest of the server's round lengths (canvas_model.scale_bar_lengths) within the style's share of the view
    // width, and of its height where the scales differ (a vertical bar)
    if (!scene || !scene.scale_bar || !view || !figure) return null;
    const style = figure.scale_bar, rect = plotRect();
    const pick = (longest) => { let chosen = null; for (const entry of scene.scale_bar) if (entry[0] <= longest) chosen = entry; return chosen; };
    const x = pick(style.fraction * rect.w / view.s);
    if (!x) return null;
    const y = Math.abs(view.t / view.s - 1) > style.tolerance ? pick(style.fraction * rect.h / view.t) : null;
    return { x, y, content: contentBounds() };
  }

  function scaleBarLayout(lineWidth, xBar, xText, yBar, yText, style) {
    // mirror of viz.curve_figure.scale_bar_layout (change both): box [w, h], bar lines, text centres in pt from the
    // box's lower left corner, y up
    const half = 0.5 * lineWidth, gap = style.gap, pad = style.pad;
    let bars, centres, left, right, bottom, top;
    if (yBar <= 0) {
      bars = [[0, half, xBar, half]];
      centres = [[0.5 * xBar, lineWidth + gap + 0.5 * xText[1]]];
      left = Math.min(0, 0.5 * (xBar - xText[0])); right = Math.max(xBar, 0.5 * (xBar + xText[0]));
      bottom = 0; top = lineWidth + gap + xText[1];
    } else {
      const cornerX = yText[1] + gap + half, cornerY = xText[1] + gap + half;
      bars = [[cornerX - half, cornerY, cornerX + xBar, cornerY], [cornerX, cornerY, cornerX, cornerY + yBar]];
      const clear = half + gap;   // a text longer than its bar starts past the other bar
      centres = [[Math.max(cornerX + 0.5 * xBar, cornerX + clear + 0.5 * xText[0]), 0.5 * xText[1]],
                 [0.5 * yText[1], Math.max(cornerY + 0.5 * yBar, cornerY + clear + 0.5 * yText[0])]];
      left = Math.min(0, centres[0][0] - 0.5 * xText[0]); right = Math.max(cornerX + xBar, centres[0][0] + 0.5 * xText[0]);
      bottom = Math.min(0, centres[1][1] - 0.5 * yText[0]); top = Math.max(cornerY + yBar, centres[1][1] + 0.5 * yText[0]);
    }
    const dx = pad - left, dy = pad - bottom;
    return { box: [right - left + 2 * pad, top - bottom + 2 * pad],
             bars: bars.map(([a, b, c, d]) => [a + dx, b + dy, c + dx, d + dy]),
             centres: centres.map(([a, b]) => [a + dx, b + dy]) };
  }

  function scaleBarOrigin(location, box, viewSize, content, margin) {
    // mirror of viz.curve_figure.scale_bar_origin (change both): pt from the view's lower left corner
    let x0 = 0, x1 = viewSize[0], y0 = 0;
    if (content) {
      const ix0 = Math.max(content[0], 0), ix1 = Math.min(content[1], viewSize[0]);
      const iy0 = Math.max(content[2], 0), iy1 = Math.min(content[3], viewSize[1]);
      if (ix1 - ix0 >= box[0] + 2 * margin && iy1 - iy0 >= box[1] + 2 * margin) { x0 = ix0; x1 = ix1; y0 = iy0; }
    }
    return [location === 'lower left' ? x0 + margin : x1 - margin - box[0], y0 + margin];
  }

  function drawScaleBar() {
    // in the style of canvas_plot_style, in a bottom corner of the drawn content (as the export)
    const choice = scaleBarChoice();
    if (!choice) return;
    const style = figure.scale_bar, rect = plotRect(), pt = PX_PER_PT;
    const family = style.font_family ? '"' + style.font_family + '", ' : '';
    ctx.save();
    ctx.font = (style.bold ? 'bold ' : '') + (style.font_size * pt) + 'px ' + family + 'system-ui, sans-serif';
    const textSize = (text) => {
      const m = ctx.measureText(text);
      return [m.width / pt, (m.fontBoundingBoxAscent + m.fontBoundingBoxDescent || style.font_size * pt * 1.2) / pt];
    };
    const xText = textSize(choice.x[1]), yText = choice.y ? textSize(choice.y[1]) : [0, 0];
    const layout = scaleBarLayout(style.width, choice.x[0] * view.s / pt, xText,
                                  choice.y ? choice.y[0] * view.t / pt : 0, yText, style);
    const [u0, v0] = toWorld(rect.x, rect.y + rect.h);
    const c = choice.content;
    const content = c && [(c[0] - u0) * view.s / pt, (c[1] - u0) * view.s / pt, (c[2] - v0) * view.t / pt,
                          (c[3] - v0) * view.t / pt];
    const origin = scaleBarOrigin(style.location, layout.box, [rect.w / pt, rect.h / pt], content, style.margin);
    const at = (x, y) => [rect.x + (origin[0] + x) * pt, rect.y + rect.h - (origin[1] + y) * pt];
    if (style.box) {
      const [a, b] = at(0, layout.box[1]);
      ctx.fillStyle = style.background; ctx.fillRect(a, b, layout.box[0] * pt, layout.box[1] * pt);
    }
    ctx.strokeStyle = style.bar_color; ctx.lineWidth = style.width * pt; ctx.lineCap = 'butt';
    for (const [x0, y0, x1, y1] of layout.bars) {
      const [a, b] = at(x0, y0), [c1, d] = at(x1, y1);
      ctx.beginPath(); ctx.moveTo(a, b); ctx.lineTo(c1, d); ctx.stroke();
    }
    ctx.fillStyle = style.text_color; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    const texts = [choice.x[1]].concat(choice.y ? [choice.y[1]] : []);
    texts.forEach((text, k) => {
      const [a, b] = at(layout.centres[k][0], layout.centres[k][1]);
      ctx.save(); ctx.translate(a, b); if (k === 1) ctx.rotate(-Math.PI / 2); ctx.fillText(text, 0, 0); ctx.restore();
    });
    ctx.restore();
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
      // a bar in the mesh's colour beside it
      parts.push(`<div style="margin:2px 0;border-left:4px solid ${scene.badge.color};padding:2px 4px">`
                 + `${scene.badge.html.join('<br>')}</div>`);
    }
    if (scene) for (const line of scene.legend) if (line) parts.push(`<div>${line}</div>`);
    if (selection && selection.roi_hint && scene && scene.mode !== 'field') parts.push(`<div>${escapeHtml(selection.roi_hint)}</div>`);
    ui.info.innerHTML = parts.join('');
  }

  function setHint(text) { if (ui.hint) ui.hint.textContent = text || ''; }

  function syncControls() {
    for (const button of ui.modes) button.setAttribute('aria-pressed', String(button.dataset.mode === choices.mode));
    ui.fieldStyle.hidden = choices.mode !== 'field';
    ui.animationSlot.hidden = choices.mode !== 'field';   // the player (animation.js) animates the field view only
    // Show in viewer: the field view with a field
    ui.browser.hidden = !(scene && scene.mode === 'field' && scene.field_name);
    syncViewRow();
    syncSweep();
    syncTools();
    syncQuality();
  }

  function syncTools() {
    if (!ui.tool) return;
    if (tools && ui.tool.dataset.filled !== choices.mode) {   // the tools of the shown view (and Select)
      ui.tool.innerHTML = tools.tools.filter((entry) => entry.view === null || entry.view === choices.mode)
        .map((entry) => `<option value="${entry.name}">${escapeHtml(entry.label)}</option>`).join('');
      ui.tool.dataset.filled = choices.mode;
    }
    ui.tool.value = tool;
    // a control only where it does something: the geometry draw tools live on the Settings column's palette, the mesh
    // view has Select alone, so the tool menu is the field view's (Select / Line profile); Add object is geometry's
    ui.tool.hidden = choices.mode !== 'field';
    ui.addObject.hidden = choices.mode !== 'geometry';
    if (tools) {
      const key = JSON.stringify(tools.add_object.map((kind) => kind.kind));
      if (ui.addObject.dataset.key !== key) {
        ui.addObject.dataset.key = key;
        ui.addObject.innerHTML = '<option value="">Add object…</option>' + tools.add_object.map((kind) =>
          `<option value="${kind.kind}" title="${escapeHtml(kind.summary)}">${escapeHtml(kind.label)}</option>`).join('');
      }
    }
    canvas.style.cursor = tool === 'select' || tool === 'profile' ? 'default' : 'crosshair';
  }

  function syncViewRow() {
    const row = scene && scene.valid ? scene.view : null;
    ui.viewRow.hidden = !row;
    if (!row) return;
    const fieldMode = scene.mode === 'field';
    ui.viewSelect.innerHTML = row.views.map(([name, label]) =>
      `<option value="${name}">${escapeHtml(label)}</option>`).join('');
    ui.viewSelect.value = row.view;
    // the field view shows the field's cut: another view / cut asks the Results panel for it (field_cut_requested)
    ui.viewSelect.disabled = fieldMode && !scene.field_cuts;
    ui.stretchBox.hidden = row.view === 'xy';
    ui.stretch.checked = choices.stretch;
    const cut = row.cut;
    ui.layerBox.hidden = !!cut;
    ui.cutBox.hidden = !cut;
    if (cut) {
      const s = scene.scale;
      ui.cutLabel.textContent = `at ${cut.axis} =`;
      ui.cutInput.min = '0'; ui.cutInput.max = String(cut.high / s);
      ui.cutInput.step = String(cut.step / s || 'any');
      if (document.activeElement !== ui.cutInput) ui.cutInput.value = fmt(cut.position / s);
      ui.cutInput.disabled = false;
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
        slider.addEventListener('input', () => {
          const index = Number(slider.value);
          const shown = scene && scene.sweep && scene.sweep.rows.find((entry) => entry.parameter === row.parameter);
          clearTimeout(sweepTimer);
          if (shown && shown.results) {   // the field view shows results: the Results panel picks their sweep value
            sweepTimer = setTimeout(() => {
              sweepTimer = 0;
              OS.emit('results_sweep_requested', { parameter: row.parameter, value: shown.values[index] });
            }, SWEEP_DELAY_MS);
            return;
          }
          choices.sweep[row.parameter] = index;
          sweepTimer = setTimeout(() => { sweepTimer = 0; loadScene(); }, SWEEP_DELAY_MS);
        });
        line.dataset.parameter = row.parameter;
        ui.sweepRows.append(line);
      }
    }
    for (const row of rows) {
      const line = ui.sweepRows.querySelector(`[data-parameter="${CSS.escape(row.parameter)}"]`);
      const slider = line.querySelector('input');
      // a results slider stands at the shown results also while focused (a refused value moves back), not mid-drag
      if (document.activeElement !== slider || (row.results && !sweepTimer)) slider.value = String(row.index);
      slider.title = row.tip;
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

  function setChoiceMode(mode) {
    // every view change goes through here: the toolbar / menus offer the tools of the shown view (app.js)
    choices.mode = mode;
    OS.emit('canvas_mode', { mode });
  }

  function setMode(mode) {
    // called only for the view the selected tree node asks for (applyNodeView, a field arriving while the Results node
    // is selected, the same node asked for again: selectView)
    setChoiceMode(mode);
    toolFollowsMode();
    cancelDrawing();
    loadScene();
  }

  function selectView(mode) {
    // the view buttons, Study > Show geometry / mesh / results, Build mesh, the Results panel's field choices: select
    // the tree node of that view (scene.view_nodes, canvas_model.view_node); the selection switches the view
    if (!scene || !scene.view_nodes) { setHint('The model view is still loading: try again.'); return; }
    if (choices.mode === mode) return;   // already shown: the selection (perhaps a canvas pick) stays
    const path = scene.view_nodes[mode];
    if (!path) throw new Error(`canvas: no tree node for the view ${JSON.stringify(mode)}`);
    if (JSON.stringify(OS.selected) === JSON.stringify(path)) {   // already selected: no selection event follows
      if (choices.mode !== mode && (mode !== 'field' || scene.has_field)) setMode(mode);
      return;
    }
    OS.command('select', { path }).catch(() => {});   // OS.command shows a refusal
  }

  // a CAD-style shape tool (draw_tools.js: the tools reply's `shape` entries) takes the pointer and keys over
  const shapeTool = () => !!(OS.drawTools && OS.drawTools.handles(tool));

  const toolView = (name) => {
    const entry = tools && tools.tools.find((t) => t.name === name);
    return entry ? entry.view : null;
  };

  function toolFollowsMode() {
    // a tool works only in its own view (canvas_edit.tool_view: draw tools geometry, the line profile field)
    if (tool !== 'select' && toolView(tool) !== choices.mode) {
      tool = 'select';
      profile = null;
      syncTools();
      OS.emit('canvas_tool', { tool });
    }
  }

  function applyTexts() {
    // the controls' tooltips (app_state.canvas_texts, sent with the tools)
    if (!tools) return;
    const t = tools.texts;
    const titles = [[ui.viewSelect, t.view_tip], [ui.layerSelect, t.layer_tip], [ui.cutInput, t.cut_tip],
                    [ui.stretchBox, t.stretch_tip], [ui.browser, t.viewer_tip], [P3.box, t.preview_tip],
                    [P3.img, t.preview_tip], [P3.stretchLabel, t.preview_stretch_tip],
                    [P3.planesLabel, t.preview_planes_tip], [P3.reset, t.preview_reset_tip],
                    [P3.export, t.preview_export_tip]];
    for (const [element, title] of titles) if (element) element.title = title;
  }

  async function loadTools() {
    try {
      tools = await OS.api('/api/scene/tools');
      applyTexts();
      syncTools();
      OS.emit('canvas_tool', { tool });   // OS.canvasTools() is filled now: app.js draws the Settings draw tools
    } catch (error) {
      OS.showError(`Model view tools: ${error.message || error}`);
    }
  }

  function setTool(name) {
    // a tool works only in its view (canvas_edit.tool_refusal: draw tools the geometry view, the line profile the field
    // view, which needs a field); asked elsewhere it is refused with a hint, never a view switch
    if (!tools) throw new Error('canvas tools are not loaded yet');
    const entry = tools.tools.find((t) => t.name === name);
    if (!entry) {
      throw new Error(`unknown canvas tool '${name}'; valid: ${tools.tools.map((t) => t.name).join(', ')}`);
    }
    cancelDrawing();
    let chosen = name;
    const refusal = entry.refusal[choices.mode];
    if (refusal) { setHint(refusal); chosen = 'select'; }
    else if (name === 'profile' && !(scene && scene.has_field)) { setHint(tools.profile_needs_field); chosen = 'select'; }
    if (chosen !== 'profile') profile = null;
    tool = chosen;
    syncTools();
    if (chosen === 'profile') ensureProfile();
    draw();
    OS.emit('canvas_tool', { tool });
    return tool;
  }

  function cancelDrawing() {
    if (OS.drawTools) OS.drawTools.cancel();
    polygon = [];
    cursorPoint = null;
    rubber = null;
    if (pointer && pointer.kind === 'rubber') pointer.kind = 'none';
  }

  function ensureProfile() {
    // the line profile tool's first line (canvas_edit.default_profile_line, sent with the field image)
    if (profile || !field || choices.mode !== 'field') return;
    const [p0, p1] = field.data.profile_default;
    profile = { p0: p0.slice(), p1: p1.slice() };
    emitProfile(true);
  }

  function emitProfile(final) {
    if (!profile || !field) return;
    const now = performance.now();
    if (!final && now - profileEmitted < PROFILE_EMIT_MS) return;
    profileEmitted = now;
    const data = field.data;
    const payload = { p0: profile.p0.slice(), p1: profile.p1.slice(), field: data.field, plane: data.plane,
                      axes: data.axes, final: !!final };
    if (data.plane && data.plane[0] === 'z') payload.z = data.plane[1];
    OS.emit('profile_line', payload);
  }

  function setProfileLine(data) {
    // OS event 'profile_line_set' {p0, p1} [m]: move the line (the profile tool and its field view); {p0: null, p1:
    // null}: Results 'Draw profile line' (the line kept or the default one), the Model panel brought to the front to
    // draw it; outside the field view it selects the Results node first (the tool starts once its field view is loaded:
    // pendingProfile)
    if (data && data.p0 === null && data.p1 === null) {
      if (OS.showPanel) OS.showPanel('model');
      if (choices.mode === 'field') { setTool('profile'); return; }
      if (scene && scene.node_view === 'field') { setHint(tools ? tools.profile_needs_field : ''); return; }   // no field yet
      pendingProfile = true;
      selectView('field');
      return;
    }
    const valid = (point) => Array.isArray(point) && point.length === 2 && point.every(Number.isFinite);
    if (!data || !valid(data.p0) || !valid(data.p1)) {
      throw new Error('profile_line_set needs {p0: [x, y], p1: [x, y]} or {p0: null, p1: null}');
    }
    profile = { p0: data.p0.slice(), p1: data.p1.slice() };
    if (tool !== 'profile') setTool('profile');
    draw();
  }

  function requestFieldCut(axis, position) {
    // the Results panel reads that cut (OS event; the row shows the shown cut meanwhile)
    OS.emit('field_cut_requested', { axis, position });
  }

  // ---------------------------------------------------------------- hover highlight from other panels
  function highlight(target, fill) {
    // OS.highlight(entities, fill) | OS.highlight({node: path}) | OS.highlight(null)
    if (target == null) hoverRequest = null;
    else if (Array.isArray(target)) hoverRequest = { entities: target.map(String), fill: !!fill };
    else if (typeof target === 'object' && Array.isArray(target.node)) hoverRequest = { node: target.node };
    else if (typeof target === 'object' && Array.isArray(target.entities)) {
      hoverRequest = { entities: target.entities.map(String), fill: !!target.fill };
    } else {
      throw new TypeError('OS.highlight: entities array, {node: path}, {entities, fill} or null');
    }
    loadHover();
  }

  async function loadHover() {
    const token = ++hoverToken;
    if (!hoverRequest || !scene) { hover = null; draw(); return; }
    const query = hoverRequest.node ? { node: JSON.stringify(hoverRequest.node) }
      : { entities: JSON.stringify(hoverRequest.entities), fill: hoverRequest.fill ? '1' : '0' };
    try {
      const [data, mask] = await readReply(async () => {
        const reply = await OS.api('/api/scene/hover' + viewQuery({ ...query, ...(view ? viewWindow() : {}) }));
        return [reply, reply.mask ? await fetchArray(reply.mask) : null];
      });
      if (token !== hoverToken || !scene) return;
      hover = { data, mask: mask ? maskCanvas(mask, data.mask.shape, scene.hover_color) : null };
      draw();
    } catch (error) {
      if (token === hoverToken) OS.showError(`Model view hover: ${error.message || error}`);
    }
  }

  function applyNodeView() {
    // the Geometry / a Mesh / the Results node shows its view (Results without a field: when one is shown, the
    // scene_field handler); every other node, and an object picked on the canvas, keeps the shown view (scene.node_view
    // null)
    const key = JSON.stringify((OS.state && OS.state.selected) || null);
    if (key === nodeKey) return false;
    nodeKey = key;
    const wanted = scene.node_view;
    if (wanted !== 'field') pendingProfile = false;
    if (!wanted || choices.mode === wanted || (wanted === 'field' && !scene.has_field)) return false;
    setChoiceMode(wanted);
    toolFollowsMode();
    cancelDrawing();
    loadScene();
    return true;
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

  function pixelSize() { return { px: 1 / view.s, py: 1 / view.t }; }

  function profileGrip(px, py) {
    if (!profile || tool !== 'profile' || !fieldShown()) return null;
    for (const [end, point] of [[0, profile.p0], [1, profile.p1]]) {
      const [sx, sy] = toScreen(point[0], point[1]);
      if (Math.abs(px - sx) <= GRIP_PX && Math.abs(py - sy) <= GRIP_PX) return { end };
    }
    return segmentDistancePx(px, py, profile.p0, profile.p1) <= GRIP_PX ? { body: true } : null;
  }

  function marginAxis(px, py) {
    // a wheel / drag over the left axis acts on v alone, over the bottom axis on u alone
    if (!axesShown()) return null;
    const rect = plotRect();
    if (px < rect.x && py >= rect.y && py <= rect.y + rect.h) return 'v';
    if (py > rect.y + rect.h && px >= rect.x && px <= rect.x + rect.w) return 'u';
    return null;
  }

  function cancelRoiDrag() {
    // pg.Handle: a right click during a handle drag puts it back, nothing committed
    if (pointer && pointer.kind === 'roi' && selection && selection.roi) {
      selection.roi.geometry = pointer.start;
      draw();
    }
  }

  function onPointerDown(event) {
    if (!view) return;
    if (event.button === 2) {
      if (pointer) return;   // a chorded press (onPointerMove)
      const [px, py] = eventPoint(event);
      // right drag: zoom about the press point (right: u in, up: v in); a still click: the handle menu of a polygon
      // vertex (onPointerUp)
      pointer = { id: event.pointerId, x: px, y: py, s: view.s, t: view.t, dragged: false, kind: 'zoom',
                  world: toWorld(px, py), axis: marginAxis(px, py), grip: roiGrip(px, py) };
      canvas.setPointerCapture(event.pointerId);
      return;
    }
    if (event.button !== 0) return;
    wrap.focus({ preventScroll: true });
    const [px, py] = eventPoint(event);
    // clicks: the press's click count (pointer events carry none: the canvas' mousedown, fired after this, sets it)
    pointer = { id: event.pointerId, x: px, y: py, cx: view.cx, cy: view.cy, dragged: false, kind: 'pan',
                world: toWorld(px, py), axis: marginAxis(px, py), clicks: 1 };
    if (shapeTool() && scene && scene.valid && inPlot(px, py) && !nearCutLine(px, py)) {   // draw_tools.js
      pointer.kind = 'shape';
      canvas.setPointerCapture(event.pointerId);
      OS.drawTools.down(pointer.world, event);
      return;
    }
    const dragTool = tools && tools.drag_tools.includes(tool);
    let grip;
    if (nearCutLine(px, py)) {
      pointer.kind = 'cut'; pointer.cut = scene.cut_line.axis;
    } else if ((grip = profileGrip(px, py))) {
      pointer.kind = 'profile'; pointer.grip = grip; pointer.start = { p0: profile.p0.slice(), p1: profile.p1.slice() };
    } else if ((grip = roiGrip(px, py)) && !grip.body) {
      pointer.kind = 'roi'; pointer.grip = grip; pointer.start = JSON.parse(JSON.stringify(selection.roi.geometry));
    } else if (tool === 'select' && OS.editTools && inPlot(px, py) && OS.editTools.press(pointer.world, px, py, event)) {
      pointer.kind = 'edit';   // edit_tools.js: the selection's rotate / scale handles or its body (move)
    } else if (grip) {
      pointer.kind = 'roi'; pointer.grip = grip; pointer.start = JSON.parse(JSON.stringify(selection.roi.geometry));
    } else if (dragTool && scene && scene.valid && inPlot(px, py)) {
      if (scene.draw_allowed) pointer.kind = 'rubber';
      else { pointer.kind = 'none'; setHint(scene.edit_hint); }   // side views do not draw
    }
    canvas.setPointerCapture(event.pointerId);
  }

  function onPointerMove(event) {
    if (!view) return;
    const [px, py] = eventPoint(event);
    const world = toWorld(px, py);
    if (pointer && pointer.id === event.pointerId && (pointer.kind === 'roi' || pointer.kind === 'edit')
        && event.button === 2) {
      // a chorded right press arrives as a move: it cancels the handle drag (pg.Handle.mouseClickEvent)
      if (pointer.kind === 'edit') OS.editTools.cancel(); else cancelRoiDrag();
      pointer.kind = 'none';
      pointer.dragged = true;   // its release is no click either
      return;
    }
    if (pointer && pointer.id === event.pointerId) {
      if (!pointer.dragged && Math.hypot(px - pointer.x, py - pointer.y) >= MIN_DRAG_PX) pointer.dragged = true;
      const dx = world[0] - pointer.world[0], dy = world[1] - pointer.world[1];
      if (pointer.kind === 'shape') {
        OS.drawTools.move(world, event);
      } else if (!pointer.dragged || pointer.kind === 'none') {
        // a press that has not moved yet
      } else if (pointer.kind === 'cut') {
        const high = pointer.cut === 'x' ? scene.size[0] : scene.size[1];
        scene.cut_line.position = Math.min(Math.max(pointer.cut === 'x' ? world[0] : world[1], 0), high);
        draw();
      } else if (pointer.kind === 'roi') {
        selection.roi.geometry = movedRoi(selection.roi.kind, pointer.start, pointer.grip, dx, dy, world);
        draw();
      } else if (pointer.kind === 'edit') {
        OS.editTools.drag(world, event);
      } else if (pointer.kind === 'profile') {
        const start = pointer.start, grip = pointer.grip;
        profile = grip.body ? { p0: [start.p0[0] + dx, start.p0[1] + dy], p1: [start.p1[0] + dx, start.p1[1] + dy] }
          : grip.end === 0 ? { p0: world, p1: start.p1 } : { p0: start.p0, p1: world };
        draw();
        emitProfile(false);
      } else if (pointer.kind === 'rubber') {
        rubber = Object.assign(rubber || { kind: tool, start: pointer.world, points: null }, { end: world, free: event.shiftKey });
        requestRubber();
      } else if (pointer.kind === 'zoom') {
        if (pointer.axis !== 'v') view.s = pointer.s * Math.pow(DRAG_ZOOM, px - pointer.x);
        if (pointer.axis !== 'u') view.t = pointer.t * Math.pow(DRAG_ZOOM, pointer.y - py);
        keepAt(pointer.world, pointer.x, pointer.y);
        draw();
        scheduleImage();
      } else {
        if (pointer.axis !== 'v') view.cx = pointer.cx - (px - pointer.x) / view.s;
        if (pointer.axis !== 'u') view.cy = pointer.cy + (py - pointer.y) / view.t;
        draw();
        scheduleImage();
      }
    } else if (shapeTool()) {   // the snap marker and the shape's preview follow the pointer
      if (inPlot(px, py)) OS.drawTools.hover(world, event); else OS.drawTools.leave();
    } else if (tool === 'polygon' && polygon.length) {
      cursorPoint = world;
      draw();
    }
    let cursor = tool === 'select' || tool === 'profile' ? 'default' : 'crosshair';
    if (nearCutLine(px, py)) cursor = scene.cut_line.axis === 'x' ? 'ew-resize' : 'ns-resize';
    else if (!pointer && (profileGrip(px, py) || roiGrip(px, py))) cursor = 'move';
    else if (!pointer && OS.editTools && inPlot(px, py)) cursor = OS.editTools.cursor(px, py) || cursor;   // edit_tools.js
    canvas.style.cursor = cursor;
    requestReadout(inPlot(px, py) ? world : null);
  }

  function onPointerUp(event) {
    if (!pointer || pointer.id !== event.pointerId) return;
    const { dragged, kind } = pointer;
    const [px, py] = eventPoint(event);
    const world = toWorld(px, py);
    const start = pointer;
    pointer = null;
    if (kind === 'edit' && !dragged) OS.editTools.cancel();   // a press on the selection that stayed a click
    if (kind === 'zoom') {
      if (!dragged && start.grip && start.grip.vertex != null) openHandleMenu(event, start.grip.vertex);
      else if (!dragged && OS.editTools && inPlot(px, py)) OS.editTools.contextMenu(event, world);   // edit_tools.js
    } else if (kind === 'edit' && dragged) {
      OS.editTools.release();
    } else if (!dragged && kind === 'roi' && start.grip.edge != null) {   // pg.PolyLineROI.segmentClicked
      selection.roi.geometry.points.splice(start.grip.edge + 1, 0, world);
      draw();
      commitRoi(event.shiftKey);
    } else if (dragged && kind === 'cut') {   // the side view's cut moves
      choices.cuts[start.cut] = scene.cut_line.position;
      loadScene();
    } else if (dragged && kind === 'roi') {
      commitRoi(event.shiftKey);
    } else if (dragged && kind === 'profile') {
      emitProfile(true);
    } else if (kind === 'shape') {
      OS.drawTools.up(world, event, dragged, start.clicks);
    } else if (kind === 'rubber') {
      const band = rubber;
      rubber = null;
      draw();
      const moved = Math.max(Math.abs(px - start.x), Math.abs(py - start.y));
      if (band && moved >= tools.min_drag_px) {
        postDraw({ kind: band.kind, start: band.start, end: world, free: event.shiftKey });
      }
    } else if (!dragged && inPlot(px, py) && start.clicks < 2) {   // the second click of a double click: dblclick
      clickAt(world, event.ctrlKey || event.metaKey, event.shiftKey);
    }
  }

  function onDoubleClick(event) {
    if (!view || !scene) return;
    const [px, py] = eventPoint(event);
    if (shapeTool()) { OS.drawTools.doubleClick(); return; }
    if (tool === 'polygon') { finishPolygon(); return; }
    if (tool === 'select' && scene.valid && scene.mode !== 'field' && scene.view && scene.view.view !== 'xy'
        && inPlot(px, py)) {
      postClick(toWorld(px, py), false, false, true);   // side views: the Top view's layer
      return;
    }
    if (scene.fit) { fitBox(scene.fit.box); draw(); scheduleImage(); }
  }

  function onKeyDown(event) {
    if (shapeTool() && OS.drawTools.key(event)) return;   // the shape tools' keys (draw_tools.js header)
    if (!shapeTool() && !polygon.length && !rubber && OS.editTools && OS.editTools.key(event)) return;   // edit_tools.js
    if (event.key === 'Escape') {
      if (OS.menuShownBy(canvas)) { /* the handle menu: app.js closes it on Escape, nothing else */ }
      else if (polygon.length || rubber) { cancelDrawing(); draw(); } else if (tool !== 'select') setTool('select');
      event.preventDefault();
    } else if (event.key === 'Enter' && tool === 'polygon') {
      finishPolygon();
      event.preventDefault();
    } else if (event.key === 'Delete' && !polygon.length && !rubber && !event.repeat) {
      // Edit > Delete node while the canvas has focus; a refusal comes back as the server's notice
      event.preventDefault();
      OS.post('/api/scene/delete', {}).catch((error) => OS.showError(`Delete: ${error.message || error}`));
    }
  }

  function onWheel(event) {
    if (!view) return;
    event.preventDefault();
    const [px, py] = eventPoint(event);
    const world = toWorld(px, py), axis = marginAxis(px, py);
    // a 120-unit notch (3 lines, 100-120 px) zooms by 1.02 ** 15
    const units = event.deltaY * (event.deltaMode === 1 ? 40 : event.deltaMode === 2 ? 800 : 1);
    const factor = Math.pow(WHEEL_ZOOM, -units / 8);
    if (axis !== 'v') view.s *= factor;
    if (axis !== 'u') view.t *= factor;
    keepAt(world, px, py);
    draw();
    scheduleImage();
  }

  function keepAt([x, y], px, py) {
    // the view centre moved so that the world point (x, y) stays at the screen point (px, py)
    const [nx, ny] = toWorld(px, py);
    view.cx += x - nx; view.cy += y - ny;
  }

  // ---- the handle menu of a polygon vertex (pg.Handle.buildMenu: 'Remove handle', a closed polygon keeps 3)
  // the app's popup menu (OS.menu, owner: the canvas); a press anywhere or Escape closes it (app.js). The entry checks
  // that the ROI is still the one it was opened on (a scene reload meanwhile replaces it: nothing happens)
  function openHandleMenu(event, vertex) {
    const roi = activeRoi();
    if (!roi || roi.kind !== 'polygon') return;
    const run = () => {
      if (activeRoi() !== roi || roi.geometry.points.length <= 3) return;
      roi.geometry.points.splice(vertex, 1);   // pg.PolyLineROI.removeHandle: stateChanged(finish=True) commits
      draw();
      commitRoi(false);
    };
    OS.menu([{ label: 'Remove handle', enabled: roi.geometry.points.length > 3, run }], event.clientX, event.clientY,
            canvas);
  }

  function onContextMenu(event) {
    // the right button zooms (and opens the handle menu on its release): never the browser's menu over the plot
    event.preventDefault();
  }

  function clickAt(world, control, shift) {
    if (!scene || !scene.valid) return;
    if (tool === 'point') {
      if (!scene.draw_allowed) { setHint(scene.edit_hint); return; }
      postDraw({ kind: 'point', position: world });
    } else if (tool === 'polygon') {
      if (!scene.draw_allowed) { setHint(scene.edit_hint); return; }
      polygon.push(world);
      draw();
    } else if (tool === 'select' && scene.mode !== 'field') {   // field-view clicks never edit the model
      postClick(world, control, shift, false);
    }
  }

  async function postClick([x, y], control, shift, double) {
    // canvas_edit.select_at on the server; a side-view double click: canvas_model.picked_layer
    try {
      const reply = await OS.post('/api/scene/click' + viewQuery(), { x, y, ...pixelSize(), control, shift, double });
      if ('layer' in reply) {
        if (reply.layer) { choices.layer = reply.layer; loadScene(); }
        return;
      }
      if (reply.hint != null && (reply.hint || ui.hint.textContent)) setHint(reply.hint);
    } catch (error) {
      OS.showError(`Model view: ${error.message || error}`);
    }
  }

  async function requestRubber() {
    // one preview request in flight, the latest drag position next (canvas_edit.drawn_shape)
    const band = rubber;
    if (!band || band.busy) return;
    band.busy = true;
    const sent = band.end;
    try {
      const query = { kind: band.kind, x0: band.start[0], y0: band.start[1], x1: sent[0], y1: sent[1], ...pixelSize() };
      if (band.free) query.free = '1';
      const reply = await OS.api('/api/scene/draw_preview' + viewQuery(query));
      if (rubber !== band) return;
      band.points = reply.points;
      draw();
    } catch (error) {
      OS.showError(`Draw: ${error.message || error}`);
    } finally {
      band.busy = false;
      if (rubber === band && band.end !== sent) requestRubber();
    }
  }

  async function postDraw(body) {
    // add the drawn object (canvas_edit.add_drawn_object); back to the select tool
    try {
      const reply = await OS.post('/api/scene/draw' + viewQuery(), { ...body, ...pixelSize() });
      if (reply.ok) { setHint(''); setTool('select'); } else if (reply.error) setHint(reply.error);
    } catch (error) {
      OS.showError(`Draw: ${error.message || error}`);
    }
  }

  function finishPolygon() {
    if (tool !== 'polygon' || !polygon.length) return;
    const vertices = polygon;
    cancelDrawing();
    draw();
    postDraw({ kind: 'polygon', vertices });
  }

  async function commitRoi(free) {
    // one undoable edit from the dragged handles (canvas_edit.commit_roi: half-pixel keep, to_si rounding, snap)
    const roi = selection && selection.roi;
    if (!roi) return;
    try {
      const reply = await OS.post('/api/scene/roi_commit' + viewQuery(),
                                  { name: roi.name, kind: roi.kind, geometry: roi.geometry, ...pixelSize(), free });
      // the ROI from the model either way: an edit that changed nothing (the handles kept within half a pixel, a line
      // end snapped back) sends no state event, and a refusal goes back to the model's
      setHint(reply.ok ? '' : reply.error);
      loadSelection();
    } catch (error) {
      OS.showError(`Edit ${roi.name}: ${error.message || error}`);
      loadSelection();
    }
  }

  // ---------------------------------------------------------------- Export plot, Build mesh
  async function exportPlot() {
    // the canvas as drawn (WYSIWYG): draw() again into a display list for scene_export.py; to the Figure box's export
    // file when one is set (the server refuses an ending that is no plot format), else to a file asked for
    if (!scene || !scene.valid || !view || !figure) { OS.notice(tools.texts.canvas_nothing_text); return; }
    const path = exportFile || await askFigurePath();
    if (!path) return;
    const items = [];
    rec = items;
    try { draw(); } finally { rec = null; }
    draw();
    const rect = plotRect();
    const [u0, v0] = toWorld(rect.x, rect.y + rect.h), [u1, v1] = toWorld(rect.x + rect.w, rect.y);
    const ticks = axesShown() ? drawnTicks : null;
    const body = { path, size: { width: size.w, height: size.h }, range: { x: [u0, u1], y: [v0, v1] }, scale: scene.scale,
                   labels: { ...axisLabels(), title: ownTitle() },
                   ticks: ticks ? { x: OSPlot.tickJson(ticks.x, false), y: OSPlot.tickJson(ticks.y, false) } : {},
                   equal_aspect: false, scale_bar: axesShown() ? null : scaleBarChoice(), colorbar: fieldShown(), items };
    try {
      const reply = await OS.post('/api/scene/export?' + new URLSearchParams(colorQuery()), body);
      OS.notice(`Saved ${reply.path}`);
    } catch (error) {
      OS.showError(`Export plot: ${error.message || error}`);
    }
  }

  async function buildMesh() {
    // mesh at the shown sweep values, then the mesh view
    try {
      const reply = await OS.post('/api/scene/build_mesh' + viewQuery(), {});   // the view's active mesh
      if (reply.refusal) { setHint(reply.refusal); return; }
      setHint('');
      if (choices.mode !== 'mesh') selectView('mesh'); else loadScene();   // the view follows the tree's mesh node
    } catch (error) {
      OS.showError(`Build mesh: ${error.message || error}`);
    }
  }

  function setCanvasSize(width, height) {
    // a new frame keeps the shown range: each scale follows its side
    const dpr = window.devicePixelRatio || 1;
    if (width === size.w && height === size.h && canvas.width === Math.round(width * dpr)) return;
    const old = size.w > 0 ? plotRect() : null;
    size = { w: width, h: height };
    canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr);
    canvas.style.width = width + 'px'; canvas.style.height = height + 'px';
    if (view && old) {
      const rect = plotRect();
      view.s *= rect.w / old.w; view.t *= rect.h / old.h;
    }
    draw();
    scheduleImage();
  }

  // ---------------------------------------------------------------- panel
  function mount(element) {
    el = element;
    el.style.display = 'flex';
    el.style.flexDirection = 'column';
    el.style.minHeight = '0';
    el.innerHTML = `
      <div class="scene-bar" style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;padding:6px 8px 2px">
        <span role="group" data-role="modes" class="group" aria-label="Canvas view"></span>
        <button type="button" data-act="fit" title="Fit the model in view (double-click the plot)">Fit</button>
        <label title="Axes with ticks instead of the scale bar (the Figure style's 'Scale bar instead of axes')"><input type="checkbox" data-act="axes"> Axes</label>
        <select data-act="tool" title="Canvas tool (Esc: back to Select; polygon: double click or Enter closes)"></select>
        <select data-act="add-object" title="Add a geometry object centred in the domain"></select>
        <button type="button" data-act="export" title="Save the canvas as drawn (PNG, PDF, SVG, EPS)">Export plot…</button>
        <span data-role="field-style" hidden style="display:inline-flex;gap:4px;align-items:center">
          <label title="Logarithmic colour scale"><input type="checkbox" data-act="log"> Log</label>
          <input data-act="low" size="7" title="Lowest colour value (empty: the field's)">
          <input data-act="high" size="7" title="Highest colour value (empty: the field's)">
        </span>
        <label data-role="quality-box" hidden title="Colour the mesh elements by their shape quality (red: poor, blue: good)">Colour by <select data-act="quality"></select></label>
        <button type="button" data-act="browser" hidden>Show in viewer</button>
      </div>
      <div data-role="animation-bar" hidden></div>
      <div data-role="view-row" hidden style="display:flex;gap:6px;align-items:center;padding:2px 4px">
        <select data-act="view"></select>
        <span data-role="layer-box">Layer <select data-act="layer"></select></span>
        <span data-role="cut-box" hidden><span data-role="cut-label"></span>
          <input type="number" data-act="cut" style="width:8em"> <span data-role="cut-unit"></span></span>
        <label data-role="stretch-box" hidden><input
          type="checkbox" data-act="stretch"> Stretch z</label>
      </div>
      <div data-role="area" style="flex:1 1 auto;min-height:280px;position:relative;overflow:hidden">
        <div data-role="wrap" tabindex="0" style="position:absolute;left:0;top:0;width:100%;height:100%;outline:none;user-select:none">
          <canvas style="position:absolute;inset:0;touch-action:none;cursor:default"></canvas>
        </div>
        <div class="num" data-role="readout" style="position:absolute;left:0;right:0;top:100%;height:${READOUT_PX}px;line-height:${READOUT_PX}px;padding:0 6px;font-size:12px;color:var(--ink-2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;user-select:text"></div>
        <div data-role="info-box" style="position:absolute;left:0;right:0;bottom:0;top:100%;overflow:auto;padding:2px 6px;font-size:12px;user-select:text">
          <details data-role="quality-legend" class="quality-legend" open hidden><summary data-role="quality-title"></summary>
          <canvas data-role="quality-bar" width="220" height="12"></canvas>
          <div data-role="quality-ticks" class="quality-ticks"></div>
          <canvas data-role="quality-histogram" width="220" height="56"></canvas>
          <div class="quality-ends"><span data-role="quality-low"></span><span data-role="quality-high"></span></div>
          <div data-role="quality-summary"></div>
          <div data-role="quality-explanation" class="quality-explanation"></div>
        </details>
          <div data-role="hint" style="color:var(--warning)"></div>
          <div data-role="info"></div>
          <div data-role="sweep" hidden style="padding:4px 0">
            <div data-role="sweep-rows"></div>
            <div style="display:flex;gap:8px;align-items:center;margin-top:2px">
              <button type="button" data-act="model-values">Model values</button>
              <button type="button" data-act="build-mesh">Build mesh</button>
              <span data-role="sweep-status" class="num"></span>
            </div>
          </div>
        </div>
      </div>
      <div data-role="figure-box" style="flex:none;padding:0 4px"></div>`;
    const q = (selector) => el.querySelector(selector);
    area = q('[data-role="area"]');
    wrap = q('[data-role="wrap"]');
    canvas = wrap.querySelector('canvas');
    ctx = canvas.getContext('2d');
    ui = { info: q('[data-role="info"]'), infoBox: q('[data-role="info-box"]'), hint: q('[data-role="hint"]'), readout: q('[data-role="readout"]'),
           viewRow: q('[data-role="view-row"]'), viewSelect: q('[data-act="view"]'),
           layerBox: q('[data-role="layer-box"]'), layerSelect: q('[data-act="layer"]'),
           cutBox: q('[data-role="cut-box"]'), cutLabel: q('[data-role="cut-label"]'), cutInput: q('[data-act="cut"]'),
           cutUnit: q('[data-role="cut-unit"]'), sweepBox: q('[data-role="sweep"]'),
           sweepRows: q('[data-role="sweep-rows"]'), modelValues: q('[data-act="model-values"]'),
           buildMesh: q('[data-act="build-mesh"]'), sweepStatus: q('[data-role="sweep-status"]'),
           fieldStyle: q('[data-role="field-style"]'), log: q('[data-act="log"]'), low: q('[data-act="low"]'),
           high: q('[data-act="high"]'), modes: [],
           tool: q('[data-act="tool"]'), addObject: q('[data-act="add-object"]'), browser: q('[data-act="browser"]'),
           stretchBox: q('[data-role="stretch-box"]'),
           stretch: q('[data-act="stretch"]'),
           qualityBox: q('[data-role="quality-box"]'), quality: q('[data-act="quality"]'),
           qualityLegend: q('[data-role="quality-legend"]'), animationSlot: q('[data-role="animation-bar"]') };
    mountQualityLegend(q);
    if (OS.drawTools) {   // the shape tools draw and ask through these (draw_tools.js loads after this file)
      OS.drawTools.attach({
        tool: () => tool, setTool, setHint, draw, viewQuery, pixelSize, toScreen, toWorld, plotRect, fetchArray,
        strokePoints, drawSymbol, scene: () => scene, toolsReply: () => tools, area: () => area,
        context: () => ctx, focus: () => wrap.focus({ preventScroll: true }) });
    }
    if (OS.editTools) {   // edits of the selected objects (edit_tools.js, loaded after this file)
      OS.editTools.attach({
        tool: () => tool, setHint, draw, viewQuery, pixelSize, toScreen, toWorld, strokePoints,
        scene: () => scene, roiActive: () => !!activeRoi(), colors: () => (scene && scene.edit_colors) || {},
        dashes: DASHES, context: () => ctx, infoSlot: (node) => ui.hint.after(node) });
    }
    for (const [mode, label] of MODES) {
      const button = document.createElement('button');
      button.type = 'button'; button.textContent = label; button.dataset.mode = mode;
      // a view button selects that view's tree node (Geometry, the shown mesh, Results): the view follows the tree
      button.addEventListener('click', () => selectView(mode));
      q('[data-role="modes"]').append(button);
      ui.modes.push(button);
    }
    q('[data-act="fit"]').addEventListener('click', () => { if (scene && scene.fit) { fitBox(scene.fit.box); draw(); scheduleImage(); } });
    ui.axes = q('[data-act="axes"]');
    ui.axes.addEventListener('change', (event) => {
      if (!figure) { event.target.checked = false; return; }
      figureStore.set({ scale_bar: !event.target.checked }).catch(() => { event.target.checked = axesShown(); });
    });
    figureStore.on(() => loadFigure());   // a box's edit (stored first): draw in the new style
    figureStore.load().then(() => {
      figureBox(q('[data-role="figure-box"]'));
      loadFigure();
    }).catch((error) => OS.showError(`Model view figure: ${error.message || error}`));
    ui.log.addEventListener('change', convertColorLimits);
    for (const input of [ui.log, ui.low, ui.high]) input.addEventListener('change', () => { if (field) loadField(); });
    ui.viewSelect.addEventListener('change', () => {
      const name = ui.viewSelect.value;
      if (scene && scene.mode === 'field') {   // request that view's cut of the field
        const cut = scene.field_cuts && scene.field_cuts[name];
        ui.viewSelect.value = scene.view.view;   // the shown field's until the new one arrives
        if (name !== 'xy') choices.lastSide = name;
        if (cut) requestFieldCut(cut[0], cut[1]);
        return;
      }
      choices.view = name;
      if (name !== 'xy') {
        choices.lastSide = name;
        if (tool !== 'select' && tool !== 'profile') setTool('select');   // side views do not draw
      }
      cancelDrawing();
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
      if (cut.axis !== 'z') choices.cuts[cut.axis] = value * scene.scale;
      if (scene.mode === 'field') { requestFieldCut(cut.axis, value * scene.scale); return; }
      loadScene();
    });
    ui.modelValues.addEventListener('click', () => { choices.sweep = {}; loadScene(); });
    ui.buildMesh.addEventListener('click', buildMesh);
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', () => {
      cancelRoiDrag();
      if (pointer && pointer.kind === 'edit') OS.editTools.cancel();
      pointer = null;
    });
    canvas.addEventListener('pointerleave', () => { requestReadout(null); if (OS.drawTools) OS.drawTools.leave(); });
    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('dblclick', onDoubleClick);
    // the press's click count for onPointerUp (pointer events carry none: `detail` is 0 there; a touch press has no
    // mousedown before its pointerup and stays a single click); a double click (closing a polygon) selected the page
    // text beside the canvas (legend, tabs)
    canvas.addEventListener('mousedown', (event) => {
      if (pointer && event.button === 0) pointer.clicks = event.detail;
      if (event.detail > 1) event.preventDefault();
    });
    wrap.addEventListener('keydown', onKeyDown);
    ui.tool.addEventListener('change', () => {
      try { setTool(ui.tool.value); } catch (error) { OS.showError(error.message); }
    });
    ui.addObject.addEventListener('change', () => {
      const kind = ui.addObject.value;
      ui.addObject.value = '';
      if (kind) OS.command('add', { what: 'geometry', kind }).catch(() => {});   // the refusal is shown already
    });
    q('[data-act="export"]').addEventListener('click', exportPlot);
    // one handler for both Show in viewer buttons:
    // results.js writes the page of the Field tab's shown field, which is the canvas field, into the Viewer panel
    ui.browser.addEventListener('click', () => OS.emit('viewer_requested', {}));
    ui.stretch.addEventListener('change', () => { choices.stretch = ui.stretch.checked; loadScene(); });
    ui.quality.addEventListener('change', () => {
      choices.quality = ui.quality.value;
      if (meshDrawing && meshDrawing.viewed) loadMeshView(); else syncQuality();
    });
    canvas.addEventListener('contextmenu', onContextMenu);
    new ResizeObserver(placePlot).observe(area);
    watchPixelRatio();
    applyTexts();
    syncControls();
    loadScene();   // the first state may have arrived before the mount
    OS.emit('canvas_mounted', {});   // the animation player fills its slot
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

  // ---------------------------------------------------------------- 3D preview (the Viewer panel's 3D model)
  // the server draws (scene_export.py: model.scene_3d with viz.scene_figure); here: the view direction, drag to turn
  // (small pictures while dragging, a full one on release), redraws only while the picture is on screen
  const PREVIEW_DELAY_MS = 300;
  const PREVIEW_DRAG_SCALE = 0.4;   // picture size while dragging
  const PREVIEW_ZOOM = [0.02, 50];   // scene_export._PREVIEW_ZOOM
  const P3 = { el: null, box: null, img: null, note: null, stretch: null, planes: null, view: null, zoom: 1, key: null,
               busy: false, again: null, dirty: true, timer: 0, drag: null, url: null };

  function mountPreview(element) {
    P3.el = element;
    element.style.display = 'flex'; element.style.flexDirection = 'column'; element.style.minHeight = '0';
    element.innerHTML = `
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:2px 4px">
        <label data-role="p3-stretch-label"><input type="checkbox" data-act="p3-stretch"> Stretch z</label>
        <label data-role="p3-planes-label"><input type="checkbox" data-act="p3-planes"> Field cut planes</label>
        <button type="button" data-act="p3-reset">Reset view</button>
        <button type="button" data-act="p3-export">Export image…</button>
      </div>
      <div data-role="p3-note" style="color:var(--ink-2);padding:2px 4px;font-size:12px;white-space:pre-wrap"></div>
      <div data-role="p3-box" style="flex:1 1 auto;min-height:200px;position:relative;overflow:hidden">
        <img alt="" draggable="false" style="position:absolute;inset:0;width:100%;height:100%;object-fit:contain;touch-action:none;cursor:grab">
      </div>`;
    const q = (selector) => element.querySelector(selector);
    P3.box = q('[data-role="p3-box"]'); P3.img = P3.box.querySelector('img'); P3.note = q('[data-role="p3-note"]');
    P3.stretch = q('[data-act="p3-stretch"]'); P3.planes = q('[data-act="p3-planes"]');
    P3.stretchLabel = q('[data-role="p3-stretch-label"]'); P3.planesLabel = q('[data-role="p3-planes-label"]');
    P3.reset = q('[data-act="p3-reset"]'); P3.export = q('[data-act="p3-export"]');
    applyTexts();
    P3.stretch.addEventListener('change', () => schedulePreview(0));
    P3.planes.addEventListener('change', () => schedulePreview(0));
    q('[data-act="p3-reset"]').addEventListener('click', () => { P3.view = null; P3.zoom = 1; schedulePreview(0); });
    q('[data-act="p3-export"]').addEventListener('click', exportPreview);
    P3.img.addEventListener('contextmenu', (event) => event.preventDefault());   // the right button zooms
    P3.img.addEventListener('pointerdown', (event) => {
      if ((event.button !== 0 && event.button !== 2) || !P3.view) return;
      P3.drag = { id: event.pointerId, x: event.clientX, y: event.clientY, view: P3.view.slice(), zoom: event.button === 2,
                  lastY: event.clientY };
      P3.img.setPointerCapture(event.pointerId);
      P3.img.style.cursor = event.button === 2 ? 'zoom-in' : 'grabbing';
    });
    P3.img.addEventListener('pointermove', (event) => {
      const drag = P3.drag;
      if (!drag || drag.id !== event.pointerId) return;
      const box = P3.box.getBoundingClientRect();
      if (drag.zoom) {   // mplot3d's right-drag zoom: limits x h / (h - dy) per move (down: closer)
        const step = event.clientY - drag.lastY;
        drag.lastY = event.clientY;
        if (!step || box.height + step <= 0) return;
        P3.zoom = Math.min(PREVIEW_ZOOM[1], Math.max(PREVIEW_ZOOM[0], P3.zoom * (box.height + step) / box.height));
      } else {   // mplot3d's mouse rotation: half a turn per view size
        P3.view = [drag.view[0] + 180 * (event.clientY - drag.y) / box.height,
                   drag.view[1] - 180 * (event.clientX - drag.x) / box.width];
      }
      renderPreview(true);
    });
    const release = (event) => {
      if (!P3.drag || P3.drag.id !== event.pointerId) return;
      P3.drag = null;
      P3.img.style.cursor = 'grab';
      renderPreview(false);
    };
    P3.img.addEventListener('pointerup', release);
    P3.img.addEventListener('pointercancel', release);
    new ResizeObserver(() => { if (previewVisible() && P3.dirty) schedulePreview(0); }).observe(P3.box);
  }

  function previewVisible() {
    return !!(P3.box && P3.box.clientWidth > 0 && P3.box.clientHeight > 0);
  }

  function updatePreview(state) {
    // redrawn after an edit or a selection change (the highlight), while visible
    if (!state || !P3.el) return;
    const key = JSON.stringify([state.version, state.selected, state.geometry_group]);
    if (key === P3.key) return;
    P3.key = key;
    schedulePreview(PREVIEW_DELAY_MS);
  }

  function schedulePreview(delay) {
    P3.dirty = true;
    clearTimeout(P3.timer);
    if (previewVisible()) P3.timer = setTimeout(() => renderPreview(false), delay);
  }

  async function renderPreview(small) {
    // one request in flight; the latest wanted picture next
    if (!previewVisible()) { P3.dirty = true; return; }
    if (P3.busy) { P3.again = small ? 'small' : 'full'; return; }
    P3.busy = true; P3.dirty = false;
    const box = P3.box.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
    const factor = small ? PREVIEW_DRAG_SCALE : dpr;
    const query = { width: Math.max(16, Math.round(box.width * factor)), height: Math.max(16, Math.round(box.height * factor)) };
    if (P3.view) { query.elev = P3.view[0]; query.azim = P3.view[1]; }
    if (P3.zoom !== 1) query.zoom = P3.zoom;
    if (P3.stretch.checked) query.stretch = '1';
    if (P3.planes.checked) query.planes = '1';
    try {
      const [reply, bytes] = await readReply(async () => {
        const answer = await OS.api('/api/scene/preview3d?' + new URLSearchParams(query));
        return [answer, answer.available ? await fetchBytes(answer.image.$array) : null];
      });
      P3.note.textContent = reply.note || '';
      if (!reply.available) { P3.img.hidden = true; return; }
      const url = URL.createObjectURL(new Blob([bytes], { type: 'image/png' }));
      if (P3.url) URL.revokeObjectURL(P3.url);
      P3.url = url;
      P3.img.src = url; P3.img.hidden = false;
      if (!P3.view) P3.view = reply.view;
    } catch (error) {
      OS.showError(`3D preview: ${error.message || error}`);
    } finally {
      P3.busy = false;
      const again = P3.again;
      P3.again = null;
      if (again) renderPreview(again === 'small' && !!P3.drag);
    }
  }

  async function exportPreview() {
    if (P3.img.hidden || !P3.img.src) { OS.notice(tools.texts.preview_nothing_text); return; }
    const path = await OS.fileDialog({ mode: 'save', title: 'Export 3D preview', kind: 'export',
                                       initialName: '3d_preview.png', filter: tools.preview_export_suffixes });
    if (!path) return;
    const box = P3.box.getBoundingClientRect();
    try {
      const reply = await OS.post('/api/scene/preview3d_export', {
        path, elev: P3.view ? P3.view[0] : null, azim: P3.view ? P3.view[1] : null, zoom: P3.zoom, width: Math.round(box.width),
        height: Math.round(box.height), stretch: P3.stretch.checked, planes: P3.planes.checked });
      OS.notice(`Saved ${reply.path}`);
    } catch (error) {
      OS.showError(`Export 3D preview: ${error.message || error}`);
    }
  }

  function start() {
    if (!window.OS) throw new Error('canvas.js: window.OS is missing (app.js must load first)');
    OS.registerPanel('model', { title: 'Model', area: 'right', order: 0, mount, update });
    // the 3D preview has no tab of its own: the Viewer panel (results.js) shows it as its '3D model' view
    OS.preview3d = { mount: mountPreview, update: updatePreview, dimensions: () => (scene ? scene.dimensions : null) };
    // the field cut planes follow the shown field and its colours
    for (const type of ['scene_field', 'scene_field_style', 'built', 'study_finished']) {
      OS.on(type, () => { if (P3.planes && P3.planes.checked) schedulePreview(0); });
    }
    OS.on('theme', draw);
    // a field shown by the Results panel switches to the field view only while the Results node is selected (its view
    // waited for a field); else the canvas keeps its view and shows the field there later. A live run's frames: the
    // last frame stays drawn until the new one lands, and a scene load in flight is not cancelled (frames faster than a
    // load showed none and lagged the Results panel); it reloads once it ends
    OS.on('scene_field', () => {
      endAnimation('scene_field');   // the shown field changed: the prepared animation was the old one's
      if (!el) return;
      if (choices.mode !== 'field') {
        if (scene && scene.node_view === 'field') setMode('field');
        return;
      }
      if (sceneLoading) reloadAgain = true; else loadScene();
    });
    // the shown mesh's drawings / preview state moved its sweep status line, and the mesh view or the field view's Show
    // mesh
    OS.on('mesh_store', (data) => {
      if (el && scene && data.mesh === scene.mesh_name && (choices.mode !== 'geometry' || scene.sweep)) scheduleReload();
    });
    // the Results panel's colours of the shown field: the image again and the scene (outlines turn light over a dark
    // colormap)
    OS.on('scene_field_style', () => {
      frameCache.clear();   // prefetched animation frames carry the old colours
      if (el && choices.mode === 'field' && field) { loadField(); scheduleReload(); }
    });
    OS.on('issues', () => { if (el) scheduleReload(); });   // element counts / budgets move the estimates
    // a running sweep's value (scene_api: sweep_step hook; cleared when the study ends)
    for (const type of ['scene_sweep', 'study_finished', 'study_failed']) OS.on(type, () => { if (el) scheduleReload(); });
    // the Results panel could not show the sweep value the slider asked for: the slider back to the shown one
    OS.on('results_sweep_refused', () => { if (el) scheduleReload(); });
    OS.on('profile_line_set', setProfileLine);
    // Study > Show geometry / mesh / results (app.js) and the Results panel's field choices (results.js): the Model
    // panel in front and the view's tree node selected (the view follows the tree: selectView)
    OS.on('canvas_show', ({ mode }) => {
      if (!MODES.some(([name]) => name === mode)) throw new Error(`canvas_show: unknown mode ${JSON.stringify(mode)}`);
      if (OS.showPanel) OS.showPanel('model');
      if (el) selectView(mode);
    });
    // the Convergence tab's level changed: the field view's 'Show mesh' draws that level's meshes (the server reads
    // them from the study summary: scene_api, results_study.adapted_mesh_estimates)
    OS.on('results_meshes', () => { if (el && choices.mode === 'field') scheduleReload(); });
    OS.on('highlight', (data) => highlight(data == null ? null : data));
    Object.assign(OS, {
      canvasTool: (name) => (name === undefined ? tool : setTool(name)),
      canvasTools: () => (tools ? tools.tools.map((entry) => ({ ...entry, toolbar: tools.toolbar.includes(entry.name) })) : []),
      canvasAddObjectKinds: () => (tools ? tools.add_object.slice() : []),
      canvasAddObject: (kind) => OS.command('add', { what: 'geometry', kind }),
      highlight,
      // the Figure box in another panel (the Results Field tab), over the same style and export file
      canvasFigureBox: (container) => {
        figureStore.load().catch((error) => OS.showError(`Figure style: ${error.message || error}`));
        return figureBox(container);
      },
      // the Results Field tab's Show mesh is the one box; the canvas has none
      canvasShowFieldMesh: (flag) => {
        choices.fieldMesh = !!flag;
        if (el) loadScene();
      },
      canvasProfileLine: () => (profile ? { p0: profile.p0.slice(), p1: profile.p1.slice() } : null),
      // the shown view ('geometry' | 'mesh' | 'field'; local event 'canvas_mode' {mode} on a change): the toolbar and
      // menus offer only the tools of that view (canvasTools entries' `view`)
      canvasMode: () => choices.mode,
      // the animation player's hooks (animation.js; header)
      canvasAnimationFrame: showAnimationFrame,
      canvasPrefetchFrames: prefetchFrames,
      canvasRecording: (flag) => { recording = !!flag; draw(); },
      canvasElement: () => canvas,
      canvasAnimationSlot: () => (ui.animationSlot || null),
      canvasFieldName: () => (field && field.data.field) || '',
      canvasColorLimits: colorQuery,
    });
    loadTools();
    // the Results panel's shown field (results.js dispatches it): the canvas field view shows the same one
    // (its field query + colours: POST /api/scene/field reads it as the Field tab did) and follows its colours
    // ('os:field-style': POST /api/scene/field_style, no re-read); one post at a time in dispatch order, the latest
    // of each waiting (replay frames; a style after a waiting field joins it); an evicted live frame is not worth a
    // notice (the next one follows)
    let posting = false, nextField = null, nextStyle = null;
    const pump = () => {
      if (posting || !(nextField || nextStyle)) return;
      const isField = !!nextField, body = isField ? nextField : nextStyle;
      if (isField) nextField = null; else nextStyle = null;
      posting = true;
      OS.post(isField ? '/api/scene/field' : '/api/scene/field_style', body).then((reply) => {
        if (!isField) return;
        if (reply.available === false) { if (body.live == null) OS.notice(reply.message); }
        else if (reply.note) OS.notice(reply.note);
      }).catch((error) => OS.showError(`Model view field: ${error.message || error}`)).finally(() => {
        posting = false;
        pump();
      });
    };
    window.addEventListener('os:field-shown', (event) => { nextField = { ...event.detail }; nextStyle = null; pump(); });
    window.addEventListener('os:field-style', (event) => {
      if (nextField) Object.assign(nextField, event.detail); else nextStyle = { ...event.detail };
      pump();
    });
  }

  start();   // index.html loads app.js (window.OS) first
})();
