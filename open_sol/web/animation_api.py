"""Animation of the model canvas's shown field and its movie export (the Qt "View in browser" field viewer's Play /
Record, on the canvas: the movie is what canvas.js draws, Figure style, colour bar, scale bar or axes and title
included). The field is the canvas field view's (`app.scene_field`, posted by POST /api/scene/field with its results
query); two kinds:
  'replay'  the stored snapshots of that field (the Field tab's Play: app.read_results_frames, session snapshots or
            the query's kept sweep value's) on its cut plane, unfolded when its query unfolds (per frame, never every
            unfolded copy held); one colour range over every (unfolded) frame (frames_range).
  'phase'   a phasor field '<physics>.<base>_re' / '_im' whose partner is a field of the run (model.field_data
            .phasor_partner / phase_animates, the field viewer's rule): frame k of PHASE_FRAMES shows
            field cos(theta_k) + sign * partner sin(theta_k), theta_k = 2 pi k / PHASE_FRAMES (frame 0 = the shown
            field; one whole period loops seamlessly), computed per frame request from the two fields' cells (no
            PHASE_FRAMES copies held); colour range [-M, M], M the largest finite modulus hypot(field, partner).

Routes:
  GET  /api/animation/choices     -> {scene_key, replay: {count, timed} | null, phase: {count} | null,
                                  auto: 'replay' | 'phase' | null, message}: what the shown field can animate, without
                                  reading a frame. timed: the snapshots carry no labels (time frames). auto: the kind a
                                  finished run plays by itself (a timed replay, else the phase; labelled snapshots such
                                  as modes or sweep points never). message: why nothing is offered ('' otherwise);
                                  every kind null while a job runs or no field is shown.
  POST /api/animation {kind}      -> {available: true, key, scene_key, kind, count, labels: [frame text], timed} |
                                  {available: false, message}: prepares kind for the shown field (replay: every frame
                                  read, as the Field tab's Play; phase: the partner read). ONE animation per process
                                  (`app.animation`): a newer prepare or another shown field (scene_field key) makes it
                                  stale.
  GET  /api/animation/frame_image ?key=&index= + GET /api/scene/field_image's view query (u0, u1, v0, v1, nu, nv,
                                  low, high, log) -> that route's reply (scene_api.field_image_reply; `key` the
                                  scene_field key) for frame `index` in the animation's colour range (the shown
                                  field's colormap / symmetric and the Figure limits still apply), titled with the
                                  frame's moment, plus {animation: key, index}; a stale key -> {available: false,
                                  stale: true, message}; an index outside 0..count-1 -> 400.
  POST /api/animation/movie {path, offset, data, final}   chunked write of a recorded movie: data base64 (at most
                                  MOVIE_CHUNK_BYTES per chunk), offset = bytes sent before; offset 0 (re)creates
                                  <path>.partial, any other must equal its size; final checks the file's signature
                                  against the suffix (.mp4 'ftyp' at bytes 4..8, .webm EBML 1A 45 DF A3) and renames it
                                  to path -> {ok: true, path, bytes}. path only from the body (the user's file dialog).
  GET  /static/video.js           viz/page_common.js (the field viewer's MP4 recorder: WebCodecs H.264 + muxer) wrapped
                                  as window.OSVideo = {VIDEO_FPS, videoSize, videoConfig, record(config, seconds, step,
                                  grab, button, control)} (the exact route wins over the '/static' prefix).

Threads: frames are read through results_api (worker calls) without app.doc_lock; `app.animation`'s lock is a leaf
(held only to swap references, never around a read, a worker call or doc_lock); frame images are made per request on
the request thread, the last FRAMES_KEPT frames' cells cached (a playing client prefetches a few ahead)."""
import base64
import binascii
import dataclasses
import math
import os
import threading
from collections import OrderedDict

import numpy as np

from ..app_state import canvas_texts
from ..app_state.canvas_field import field_moment, moment_text
from ..app_state.canvas_scene import field_cells
from ..app_state.results_field import kept_snapshots, stored_snapshot_problem
from ..model.field_data import phase_animates, phasor_partner
from ..viz.page_common import COMMON_FILE, common_script
from . import results_api   # FieldRefused, field_query; registered before this module
from .scene_api import field_image_reply

KINDS = ('replay', 'phase')
PHASE_FRAMES = 36                     # phase frames over one period (10 degrees apart)
FRAMES_KEPT = 4                       # frames whose cells are cached (unfolded replay frames, phase combinations)
MOVIE_CHUNK_BYTES = 16 * 1024 ** 2    # raw bytes of one movie chunk (base64 in a body below server.MAX_BODY_BYTES)
_MOVIE_SIGNATURES = {'.mp4': (4, b'ftyp'), '.webm': (0, b'\x1a\x45\xdf\xa3')}   # suffix -> (offset, magic bytes)
_BUSY_TEXT = 'A job is running: the field can be animated once it has finished.'
_LIVE_TEXT = 'A live frame is shown: the animations are offered once the run has finished.'
_DFT_TEXT = 'A DFT map has no snapshots or phase to animate.'
_FEW_FRAMES_TEXT = 'The run stored a single snapshot of this field: nothing to replay.'
_NOTHING_TEXT = 'This field has no snapshots to replay and no phasor partner to animate.'
_STALE_TEXT = 'The animation no longer belongs to the shown field: prepare it again.'
_SUPERSEDED_TEXT = 'Another animation was prepared meanwhile.'


def register(app):
    for needed in ('scene_field', 'read_results_frames', 'results_replay_count', 'results_session_refusal'):
        if not hasattr(app, needed):   # results_api and scene_api register first (server.EXTENSIONS order)
            raise RuntimeError(f'animation_api needs app.{needed}: register results_api and scene_api before it')
    app.animation = _Animation()   # the one prepared animation of the process (canvas field view)
    app.route('GET', '/api/animation/choices', _get_choices, exact=True)
    app.route('POST', '/api/animation', _post_prepare, exact=True)
    app.route('GET', '/api/animation/frame_image', _get_frame_image, exact=True)
    app.route('POST', '/api/animation/movie', _post_movie, exact=True)
    app.route('GET', '/static/video.js', _get_video_script, exact=True)
    with app.doc_lock:
        app.document.replaced.connect(app.animation.clear)
    # drop the held frames once they belong to nothing shown (memory: a replay holds every frame)
    app.on_event('scene_field', lambda data, job: app.animation.drop_stale(data.get('key')))
    app.on_event('built', lambda data, job: app.animation.clear())
    app.on_event('study_started', lambda data, job: app.animation.clear())


# ---- state ----
@dataclasses.dataclass(frozen=True, eq=False)
class _Prepared:
    """One prepared animation of the shown field (scene_key)."""
    key: int
    scene_key: int
    kind: str
    count: int
    labels: list
    timed: bool
    color_range: tuple | None             # (low, high) of every frame, None: the field's own limits
    replay: object = None                 # results_api.ReplayFrames ('replay')
    field: object = None                  # 'phase': the shown FieldData, its NativeCells, the partner's cell values
    cells: object = None                  # (same cells: checked) and the partner's sign
    partner: np.ndarray | None = None
    sign: float = 1.0


class _Animation:
    """The prepared animation (one per process) and its recent frames; references swapped under `lock`, frames made
    outside it."""

    def __init__(self):
        self.lock = threading.Lock()
        self.movie_lock = threading.Lock()   # one movie chunk written at a time
        self._reserved = 0                   # the last key a prepare took (a slower, older prepare is not stored)
        self._prepared = None
        self._frames = OrderedDict()         # (key, index) -> (FieldData, NativeCells), FRAMES_KEPT of them

    def reserve(self) -> int:
        with self.lock:
            self._reserved += 1
            return self._reserved

    def store(self, prepared) -> bool:
        """Keep prepared unless a newer prepare started meanwhile (False: dropped)."""
        with self.lock:
            if prepared.key != self._reserved:
                return False
            self._prepared, self._frames = prepared, OrderedDict()
            return True

    def current(self, key, scene_key):
        """The prepared animation when it is `key` and still of the shown field scene_key, else None."""
        with self.lock:
            prepared = self._prepared
            if prepared is not None and prepared.scene_key != scene_key:   # stale for good: release its frames
                self._prepared, self._frames = None, OrderedDict()
                prepared = None
            return prepared if prepared is not None and prepared.key == key else None

    def drop_stale(self, scene_key):
        """A newer field shown (SSE scene_field hook): drop an animation of an older one (keys only grow, so a late
        hook of an earlier field never drops a newer animation)."""
        with self.lock:
            if self._prepared is not None and isinstance(scene_key, int) and self._prepared.scene_key < scene_key:
                self._prepared, self._frames = None, OrderedDict()

    def clear(self, *args):
        with self.lock:
            self._prepared, self._frames = None, OrderedDict()

    def frame(self, prepared, index):
        """(FieldData, NativeCells) of frame index of prepared, cached (made outside the lock)."""
        with self.lock:
            cached = self._frames.get((prepared.key, index))
            if cached is not None:
                self._frames.move_to_end((prepared.key, index))
                return cached
        made = _replay_frame(prepared, index) if prepared.kind == 'replay' else _phase_frame(prepared, index)
        with self.lock:
            if self._prepared is prepared:
                self._frames[(prepared.key, index)] = made
                while len(self._frames) > FRAMES_KEPT:
                    self._frames.popitem(last=False)
        return made


# ---- frames ----
def phase_text(index) -> str:
    """'ωt = 90°': the phase of phase frame index (the field viewer's wording)."""
    return f'ωt = {360 * index // PHASE_FRAMES}°'


def _replay_frame(prepared, index):
    field = prepared.replay.unfold(prepared.replay.frames[index])
    return field, field_cells(field)


def _phase_frame(prepared, index):
    """Re / Im[(re + j im) exp(j theta)] of phase frame index: field cos + sign partner sin on the shown field's
    cells, titled with its moment and the phase."""
    field, cells = prepared.field, prepared.cells
    text = phase_text(index)
    moment = field_moment(field) or ''
    label = f'{moment}, {text}' if moment else text
    if moment_text(label, field.time) != label:   # a time moment ('t = ...') is re-made from the time: phase first
        label = f'{text}, {moment}'
    titled = dataclasses.replace(field, time_label=label)
    if index == 0:   # exactly the shown field (0 * a NaN partner cell would blank it)
        return titled, cells
    theta = 2.0 * math.pi * index / PHASE_FRAMES
    values = cells.values * math.cos(theta)   # the cells' dtype (float32, float64 kept)
    values += prepared.partner * (prepared.sign * math.sin(theta))
    return titled, dataclasses.replace(cells, values=values)


def _same_cells(cells, other):
    return (cells.values.shape == other.values.shape and tuple(cells.extent) == tuple(other.extent)
            and np.array_equal(cells.x_edges, other.x_edges) and np.array_equal(cells.y_edges, other.y_edges))


# ---- choices ----
def _shown(app):
    """(scene key, FieldData | None, NativeCells, results query body | None) of the canvas field, read together (a
    field posted between the two reads: no body)."""
    scene_key, field, cells, _style, _value = app.scene_field.snapshot()
    query_key, body = app.scene_field.query()
    return scene_key, field, cells, (body if query_key == scene_key else None)


def _field_names(bridge):
    build = bridge.last_build_summary
    return [] if build is None else [f'{physics}.{info.name}' for physics, info in build.fields]


def _phase_choice(app, bridge, query, info):
    """(partner key | None, sign, why not: '' when there is no phasor partner at all) of the shown field's query."""
    partner, sign = phasor_partner(f'{query.physics}.{query.component}', _field_names(bridge))
    if partner is None:
        return None, sign, ''
    if not phase_animates(info):
        return None, sign, (f'{query.physics}.{query.component} is a phase or an unsigned quantity: its phase is not '
                            'animated.')
    kept = None
    if query.snapshot is not None:   # the partner must be stored in that snapshot too
        study = bridge.last_study_summary
        kept = kept_snapshots(study, query.kept)
        problem = stored_snapshot_problem(study, query.physics, partner.partition('.')[2], query.snapshot,
                                          kept is not None)
        if problem:
            return None, sign, problem
    if kept is None:   # the session's state or snapshots: read on the worker
        refusal = app.results_session_refusal()
        if refusal:
            return None, sign, refusal
    return partner, sign, ''


def _get_choices(app, req):
    scene_key, field, _cells, body = _shown(app)
    reply = {'scene_key': scene_key, 'replay': None, 'phase': None, 'auto': None, 'message': ''}
    if field is None or body is None:
        reply['message'] = canvas_texts.NO_FIELD_TEXT
        return reply
    bridge = app.results_bridge()
    if bridge.busy:
        reply['message'] = _BUSY_TEXT
        return reply
    query = results_api.field_query(body)
    if query.live is not None or query.dft is not None:
        reply['message'] = _LIVE_TEXT if query.live is not None else _DFT_TEXT
        return reply
    reasons = []
    try:
        count, timed = app.results_replay_count(body)
        if count >= 2:
            reply['replay'] = {'count': count, 'timed': timed}
        else:
            reasons.append(_FEW_FRAMES_TEXT)
    except results_api.FieldRefused as refused:
        reasons.append(str(refused))
    partner, _sign, reason = _phase_choice(app, bridge, query, field.info)
    if partner is not None:
        reply['phase'] = {'count': PHASE_FRAMES}
    elif reason:
        reasons.append(reason)
    if reply['replay'] is not None and reply['replay']['timed']:
        reply['auto'] = 'replay'
    elif reply['phase'] is not None:
        reply['auto'] = 'phase'
    if reply['replay'] is None and reply['phase'] is None:
        reply['message'] = ' '.join(reasons) or _NOTHING_TEXT
    return reply


# ---- prepare ----
def _prepare_replay(app, key, scene_key, field, cells, body):
    replay = app.read_results_frames(body)   # FieldRefused: why not
    if len(replay.frames) < 2:
        raise results_api.FieldRefused(_FEW_FRAMES_TEXT)
    color_range = None if replay.color_range is None else tuple(float(value) for value in replay.color_range)
    return _Prepared(key, scene_key, 'replay', len(replay.frames), list(replay.labels), bool(replay.timed),
                     color_range, replay=replay)


def _prepare_phase(app, key, scene_key, field, cells, body):
    query = results_api.field_query(body)
    if query.live is not None or query.dft is not None:
        raise results_api.FieldRefused(_LIVE_TEXT if query.live is not None else _DFT_TEXT)
    partner, sign, reason = _phase_choice(app, app.results_bridge(), query, field.info)
    if partner is None:
        raise results_api.FieldRefused(reason or _NOTHING_TEXT)
    # the partner read by the shown field's query (snapshot, kept value, plane, unfold): the same cells
    partner_field, _note = app.read_results_field({**body, 'component': partner.partition('.')[2]})
    partner_cells = field_cells(partner_field)
    if not _same_cells(cells, partner_cells):
        raise RuntimeError(f'phasor partner {partner} is not on the cells of {query.physics}.{query.component} '
                           f'({partner_cells.values.shape} over {partner_cells.extent} vs {cells.values.shape} over '
                           f'{cells.extent})')
    modulus = np.hypot(cells.values, partner_cells.values)
    modulus = modulus[np.isfinite(modulus)]
    peak = float(modulus.max()) if modulus.size else None
    return _Prepared(key, scene_key, 'phase', PHASE_FRAMES, [phase_text(index) for index in range(PHASE_FRAMES)],
                     False, None if peak is None else (-peak, peak), field=field, cells=cells,
                     partner=partner_cells.values, sign=float(sign))


def _post_prepare(app, req):
    body = req.json if isinstance(req.json, dict) else {}
    kind = body.get('kind')
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
    scene_key, field, cells, query_body = _shown(app)
    if field is None or query_body is None:
        return {'available': False, 'message': canvas_texts.NO_FIELD_TEXT}
    key = app.animation.reserve()
    prepare = _prepare_replay if kind == 'replay' else _prepare_phase
    try:   # worker reads: no doc_lock here
        prepared = prepare(app, key, scene_key, field, cells, query_body)
    except results_api.FieldRefused as refused:
        return {'available': False, 'message': str(refused)}
    if not app.animation.store(prepared):
        return {'available': False, 'message': _SUPERSEDED_TEXT}
    return {'available': True, 'key': prepared.key, 'scene_key': scene_key, 'kind': kind, 'count': prepared.count,
            'labels': prepared.labels, 'timed': prepared.timed}


# ---- frame images ----
def _int_query(req, name):
    text = (req.query or {}).get(name)
    if text is None or text == '':
        raise ValueError(f'missing query parameter {name!r}')
    try:
        return int(text)
    except ValueError:
        raise ValueError(f'{name} must be an integer, got {text!r}') from None


def _get_frame_image(app, req):
    key, index = _int_query(req, 'key'), _int_query(req, 'index')
    scene_key, _field, _cells, style, _value = app.scene_field.snapshot()
    prepared = app.animation.current(key, scene_key)
    if prepared is None:
        return {'available': False, 'stale': True, 'message': _STALE_TEXT}
    if not 0 <= index < prepared.count:
        raise ValueError(f'animation frame index must be 0..{prepared.count - 1}, got {index}')
    field, cells = app.animation.frame(prepared, index)
    reply = field_image_reply(app, req, scene_key, field, cells, style, prepared.color_range)
    reply.update(animation=prepared.key, index=index)
    return reply


# ---- movie ----
def _movie_path(path):
    """(absolute path, suffix) of a movie file: .mp4 or .webm in an existing folder (ValueError otherwise)."""
    if not isinstance(path, str) or not path.strip():
        raise ValueError('a movie needs path: the file chosen in the dialog')
    path = os.path.abspath(os.path.expanduser(path.strip()))
    suffix = os.path.splitext(path)[1].lower()
    if suffix not in _MOVIE_SIGNATURES:
        raise ValueError(f"Movie file {path}: the name must end in {' or '.join(_MOVIE_SIGNATURES)}.")
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        raise ValueError(f'folder {folder} does not exist')
    return path, suffix


def _post_movie(app, req):
    """One chunk of a recorded movie written to <path>.partial; the final one renamed to path once its signature
    matches the suffix (a wrong one deletes the partial file: nothing half-written is left under the name)."""
    body = req.json if isinstance(req.json, dict) else {}
    path, suffix = _movie_path(body.get('path'))
    offset, data, final = body.get('offset'), body.get('data', ''), body.get('final', False)
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError(f'offset must be the bytes already sent (an integer >= 0), got {offset!r}')
    if not isinstance(data, str) or not isinstance(final, bool):
        raise ValueError('a movie chunk needs data: base64 text and final: true | false')
    try:
        chunk = base64.b64decode(data, validate=True)
    except binascii.Error as exc:
        raise ValueError(f'movie chunk data is not base64: {exc}') from None
    if len(chunk) > MOVIE_CHUNK_BYTES:
        raise ValueError(f'movie chunk of {len(chunk)} bytes refused (at most {MOVIE_CHUNK_BYTES})')
    partial = path + '.partial'
    with app.animation.movie_lock:
        if offset:
            try:
                size = os.path.getsize(partial)
            except FileNotFoundError:
                raise ValueError(f'no {partial} to continue at byte {offset}: send the movie again from offset 0') \
                    from None
            if size != offset:
                raise ValueError(f'movie chunk at byte {offset}, but {partial} holds {size} bytes: send the movie '
                                 'again from offset 0')
        with open(partial, 'ab' if offset else 'wb') as handle:
            handle.write(chunk)
        size = offset + len(chunk)
        if not final:
            return {'ok': True, 'path': path, 'bytes': size}
        start, magic = _MOVIE_SIGNATURES[suffix]
        with open(partial, 'rb') as handle:
            head = handle.read(start + len(magic))
        if head[start:] != magic:
            os.remove(partial)
            raise ValueError(f'the recorded movie is no {suffix[1:].upper()} file (it starts with {head.hex()}): '
                             f'{path} was not written')
        os.replace(partial, path)
    return {'ok': True, 'path': path, 'bytes': size}


# ---- /static/video.js ----
def _get_video_script(app, req):
    """page_common.js inside an IIFE exporting the recorder as window.OSVideo; `record` sets the file's recording
    state `video` (its control, {stop}: the Stop button) around recordVideo."""
    common = common_script()
    if '</script' in common.lower():   # the same file is spliced into the pages' script elements (render_page)
        raise RuntimeError(f'{COMMON_FILE} holds a closing script tag')
    text = ('window.OSVideo = (function () {\n' + common
            + '\nreturn { VIDEO_FPS, videoSize, videoConfig, record };\n'
            ' async function record(config, seconds, step, grab, button, control) { video = control; try { return'
            ' await recordVideo(config, seconds, step, grab, button); } finally { video = null; } }\n})();\n')
    return 'application/javascript; charset=utf-8', text.encode('utf-8'), {'Cache-Control': 'no-cache'}
