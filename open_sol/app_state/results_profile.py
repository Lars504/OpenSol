"""Line profile result view both GUIs share (Qt gui.results_profile / canvas profile ROI, browser web.results_api):
the profile choices (the drawn line, the line analytic curves), what a line curve's profile reads (fetch plan), the
worker-side reads, the profile dicts of a fetched field / line of the solution / drawn line, the info text, the plot
and the raw export. Qt-free; numpy only (a `session` argument is a model.session.Session on the worker thread)."""
from ..model.analytic import (field_on_elements, is_segment_3d, line_curve, line_endpoints, line_plane,
                              snapshot_index, split_key)
from ..model.expressions import error_message
from ..model.interface_sampling import interface_line_profile, line_curve_field_keys, projected_info
from ..model.result_views import curve_xy
from ..viz.common import length_unit, line_profile
from .canvas_scene import display_grid
from .result_pages import file_stem
from .results_field import snapshot_moment, snapshot_solution
from .results_plots import CURVE_ERRORS

PROFILE_HINT = 'Draw a line over the field view to plot a profile, or choose the line of an analytic curve.'
DRAWN_PROFILE = '(drawn line)'   # profile choice of the canvas profile tool
PROFILE_CHOICE_TIP = ('The line drawn on the field view, or the line of an analytic curve (its field from the final '
                      'state, with the analytic curve dashed)')
PROFILE_EMPTY = 'draw a profile line on a field first'
NO_PROFILE = 'No line profile yet: use "Draw profile line" on a field.'
NATIVE_PROFILE_SAMPLES = 20_000   # drawn line profiles (exact field cells): at most this many samples
NO_STORED_PROFILE = '{}: the snapshot holds no profile of this line (compute again)'
DISTANCE_AXIS = 'Distance along the line'


class ProfileRefused(Exception):
    """A line curve profile that cannot be shown; error False: an info line (nothing to read yet, a snapshot without
    the field), True: the plot's error line (a failing expression)."""

    def __init__(self, message, error=False):
        super().__init__(message)
        self.error = error


def line_curves(spec) -> list:
    """The analytic curves of spec drawn along a line (target 'line')."""
    return [curve for curve in spec.analytic_curves if curve.target == 'line']


def profile_choices(spec) -> list:
    """[(curve name or None for the drawn line, label)] of the Line profile choice."""
    return [(None, DRAWN_PROFILE)] + [(curve.name, f'{curve.name}: {curve.field}') for curve in line_curves(spec)]


def _snapshot_moment(study, curve):
    """(snapshot index, its text) of a line curve's snapshot in the session's snapshots (ValueError / KeyError)."""
    times = list((study or {}).get('snapshot_times') or [])
    labels = list((study or {}).get('snapshot_labels') or [])
    labels = (labels + [None] * (len(times) - len(labels)))[:len(times)]
    index = snapshot_index(curve.snapshot, labels)
    return index, snapshot_moment(times, labels, index)


def line_curve_fetch(curve, spec, parameters, study, default_plane):
    """What the profile of line curve `curve` reads from the session: a dict with 'kind'
      'segment_snapshot' (index, moment): the 3D-segment profile a snapshot stored, else of its kept solution,
      'segment' (key, start, end, sampling): Session.segment_profile of the current state,
      'state' (keys, plane, native): Session.field of each key (a z cut; default_plane when the curve has none),
      'snapshot' (index, keys, moment, native): the snapshot fields; both with 'line' (start, end), 'side' (the
      interface and projection, with the 'spec' that has it) and 'plane': on element meshes read_line_curve reads the
      solution along it instead;
    and 'fetch_key' (what the read depends on: a repeated plan may reuse it). ProfileRefused when it cannot be read.
    parameters: the curve parameters; study: the study summary; spec: the document's (domain coordinates)."""
    name = curve.name
    keys = line_curve_field_keys(curve)   # a projected interface curve: + the y component
    snapshots = len((study or {}).get('snapshot_times') or [])
    common = (curve.name, curve.field, repr(curve.line), curve.interface, curve.projection, curve.sampling,
              repr(sorted(parameters.items())), snapshots)
    if is_segment_3d(curve.line):   # the 3D-segment form: sampled from the volume, or the snapshot's profile
        start, end = _curve_ends(curve, parameters)
        if curve.snapshot is not None:
            try:
                index, moment = _snapshot_moment(study, curve)
            except CURVE_ERRORS as exc:
                raise ProfileRefused(f'{name}: snapshot: {error_message(exc)}') from None
            return {'kind': 'segment_snapshot', 'index': index, 'moment': moment, 'curve': name, 'key': curve.field,
                    'line': (start, end), 'plane': None, 'sampling': curve.sampling, 'fetch_key': (*common, index)}
        return {'kind': 'segment', 'key': curve.field, 'start': start, 'end': end, 'sampling': curve.sampling,
                'fetch_key': common}
    # polar / spherical interface curves read the (r, angle) cells themselves (exact one-sided planes)
    native = bool(curve.interface) and spec.domain.coordinates != 'cartesian'
    line, side = _curve_ends(curve, parameters), (curve.interface, curve.projection)
    try:
        plane = line_plane(curve, parameters)
    except CURVE_ERRORS as exc:
        raise ProfileRefused(f"Analytic curve '{name}': plane: {error_message(exc)}", error=True) from None
    if curve.snapshot is None:
        plane = default_plane if plane is None else plane   # always a z cut (or mid-height)
        return {'kind': 'state', 'keys': keys, 'plane': plane, 'native': native, 'line': line, 'side': side,
                'spec': spec, 'fetch_key': (*common, repr(plane))}
    stored = (study or {}).get('stored_fields') or []
    try:
        index, moment = _snapshot_moment(study, curve)
        missing = [key for key in keys if key not in stored
                   and not snapshot_solution(study, split_key(key, 'physics.component')[0], index, False)
                   and not field_on_elements(spec, split_key(key, 'physics.component')[0])]   # its profile is stored
        if missing:
            raise ValueError(f"{', '.join(missing)} not stored in snapshots (stored: {', '.join(stored) or 'none'})")
    except CURVE_ERRORS as exc:
        raise ProfileRefused(f'{name}: snapshot: {error_message(exc)}') from None
    return {'kind': 'snapshot', 'index': index, 'keys': keys, 'moment': moment, 'native': native, 'line': line,
            'side': side, 'spec': spec, 'plane': plane, 'curve': name, 'fetch_key': (*common, index, repr(plane))}


def _curve_ends(curve, parameters) -> tuple:
    """line_endpoints of a line curve; ProfileRefused (error) when they do not evaluate."""
    try:
        return line_endpoints(curve.line, parameters)
    except CURVE_ERRORS as exc:
        raise ProfileRefused(f"Analytic curve '{curve.name}': line: {error_message(exc)}", error=True) from None


# ---- worker reads ----
def session_field(session, field_key, plane=None, native=False):
    """Session.field of a 'physics.component' key (native cells with centres; plane: 3D cut (axis, position); native:
    the (r, angle) cells of a polar / spherical window)."""
    physics, component = split_key(field_key, 'physics.component')
    return session.field(component, physics, plane=plane, native=native)


def session_segment_profile(session, field_key, start, end, sampling='nearest'):
    """Session.segment_profile of a 'physics.component' key along a 3D segment."""
    physics, component = split_key(field_key, 'physics.component')
    return session.segment_profile(component, start, end, physics=physics, sampling=sampling)


def read_line_curve(session, plan):
    """Worker read of a line_curve_fetch plan: a LineProfile of the solution ('segment'; 'segment_snapshot'; 'state' /
    'snapshot' of a field on triangles or tetrahedra), [FieldData] per key, or None when a snapshot has
    nothing of this line."""
    from ..model.session import read_snapshot_field, read_snapshot_line
    kind = plan['kind']
    if kind == 'segment_snapshot':
        return read_snapshot_line(session, plan['index'], plan['curve'], plan['key'], *plan['line'],
                                  sampling=plan['sampling'])
    if kind == 'segment':
        return session_segment_profile(session, plan['key'], plan['start'], plan['end'], plan['sampling'])
    if kind == 'state':
        physics, component = split_key(plan['keys'][0], 'physics.component')
        profile = session.cut_line_profile(component, *plan['line'], physics=physics, plane=plan['plane'],
                                           side=plan['side'], spec=plan['spec'])
        if profile is not None:
            return profile
        return [session_field(session, key, plan['plane'], plan['native']) for key in plan['keys']]
    if kind == 'snapshot':
        profile = read_snapshot_line(session, plan['index'], plan['curve'], plan['keys'][0], *plan['line'],
                                     plane=plan['plane'], side=plan['side'], spec=plan['spec'])
        if profile is not None:
            return profile
        snapshot, key = session.snapshots[plan['index']], plan['keys'][0]
        if plan['plane'] is not None or (key not in snapshot.fields
                                         and split_key(key, 'physics.component')[0] not in snapshot.solutions):
            return None
        fields = [read_snapshot_field(session, plan['index'], key) for key in plan['keys']]
        whole = plan['native'] and all(field_data.keeps_cells for field_data in fields)
        return [field_data.native_cells() if whole else field_data for field_data in fields]
    raise ValueError(f'unknown line profile read {kind!r}')


def drawn_line_solution(session, field_key, plane, index, start, end):
    """Worker read of a line drawn over a cut of a session field: the LineProfile of the solution itself (start / end
    [m] in the axes of the plane; index: of its snapshot, None = the current state), None where only the shown cut can
    be read (a tensor mesh: it holds the cells; a snapshot without a kept solution)."""
    physics, component = split_key(field_key, 'physics.component')
    if index is None:
        return session.cut_line_profile(component, start, end, physics=physics, plane=plane)
    if physics not in session.snapshots[index].solutions:
        return None
    with session.restored_snapshot(index, [physics]):
        return session.cut_line_profile(component, start, end, physics=physics, plane=plane)


# ---- profile dicts ----
def curve_profile(spec, curve, parameters, fields, moment=None, mid_run=False, mesh=''):
    """Profile dict of what read_line_curve gave (fields in line_curve_field_keys order, or the LineProfile of a line
    on an element mesh) along line curve `curve` (moment: its snapshot text) with its analytic curve ('analytic'
    (x, y), or 'error'); ProfileRefused (error) when the line or interface fails, (info) for None. spec: the document's
    (interface selections)."""
    name = curve.name
    if fields is None:
        raise ProfileRefused(NO_STORED_PROFILE.format(name))
    start, end = _curve_ends(curve, parameters)
    field_data = fields[0] if isinstance(fields, list) else None
    info = fields.info if field_data is None else field_data.info
    if field_data is None:
        distance, samples = fields.distance, fields.values
        plane = ('z', fields.start[2]) if len(fields.start) == 3 else None
    else:
        plane = getattr(field_data, 'plane', None)
    if field_data is not None and curve.interface:   # one-sided samples of the interface selection (igor 1.8)
        try:
            distance, samples, _ = interface_line_profile(
                spec, parameters, curve.interface, field_data, start, end,
                partner_data=fields[-1] if curve.projection else None, projection=curve.projection)
        except CURVE_ERRORS as exc:
            raise ProfileRefused(f"Analytic curve '{name}': interface: {error_message(exc)}", error=True) from None
        if curve.projection:
            info = projected_info(info, curve.projection)
    elif field_data is not None:
        distance, samples, _, _ = line_profile(field_data.values, field_data.extent, start, end,
                                               field_data.x_centers, field_data.y_centers)
    profile = {'distance': distance, 'values': samples, 'info': info, 'start': start, 'end': end, 'curve': name,
               'plane': plane, 'snapshot': moment, 'mid_run': mid_run, 'mesh': mesh,
               'picture': field_data is not None and field_on_elements(spec, field_data.physics),
               'resampled': field_data is not None and field_data.native_shape is not None}
    try:
        profile['analytic'] = line_curve(curve.expression, parameters, start, end,
                                         z=None if plane is None else float(plane[1]))
    except CURVE_ERRORS as exc:
        profile['error'] = f"Analytic curve '{name}': {error_message(exc)}"
    return profile


def segment_profile(curve, segment, parameters, mid_run=False, moment=None):
    """Profile dict of a session.LineProfile of line curve `curve` (3D segment; moment: its snapshot text) with its
    analytic curve; ProfileRefused (info) when segment is None (a snapshot of a run before the curve existed)."""
    if segment is None:
        raise ProfileRefused(NO_STORED_PROFILE.format(curve.name))
    profile = {'distance': segment.distance, 'values': segment.values, 'info': segment.info,
               'start': segment.start, 'end': segment.end, 'curve': curve.name, 'plane': None, 'snapshot': moment,
               'axes': ('x', 'y', 'z'), 'resampled': False, 'mid_run': mid_run}
    try:
        profile['analytic'] = line_curve(curve.expression, parameters, segment.start, segment.end)
    except CURVE_ERRORS as exc:
        profile['error'] = f"Analytic curve '{curve.name}': {error_message(exc)}"
    return profile


def drawn_line_profile(field_data, start, end, mid_run=False, mesh='', display=None, solution=None):
    """Profile dict along a line drawn over field_data (start / end [m] in its (u, v) axes): the field's own cells
    (never a decimated display grid; viz.common.line_profile over the display extent, as the canvas shows it), or
    solution, the drawn_line_solution of triangles and tetrahedra.
    display: its display_grid (values, extent, native) when the caller holds it (the Qt canvas, per drag move)."""
    if solution is not None:
        distance, samples = solution.distance, solution.values
    else:
        _values, extent, native = display_grid(field_data) if display is None else display
        values, centres = ((native.values, (native.x_centers, native.y_centers)) if native is not None
                           else (field_data.values, (None, None)))
        distance, samples = line_profile(values, extent, start, end, *centres, max_samples=NATIVE_PROFILE_SAMPLES)[:2]
    return {'distance': distance, 'values': samples, 'info': field_data.info,
            'start': tuple(float(value) for value in start), 'end': tuple(float(value) for value in end),
            'picture': solution is None and getattr(field_data, 'elements', None) is not None,
            'resampled': solution is None and getattr(field_data, 'native_shape', None) is not None,
            'plane': getattr(field_data, 'plane', None), 'axes': tuple(getattr(field_data, 'axes', ('x', 'y'))),
            'mid_run': mid_run, 'mesh': mesh}


# ---- texts, plot, export ----
def profile_text(profile) -> str:
    """Info line of a profile: field, line (in a length unit), its axes, cut, snapshot, mesh, mid-run."""
    if profile is None:
        return PROFILE_HINT
    info = profile['info']
    length_scale, unit = length_unit(max(abs(value) for value in (*profile['start'], *profile['end'])) or 1e-6)
    start = ', '.join(f'{value / length_scale:.4g}' for value in profile['start'])
    end = ', '.join(f'{value / length_scale:.4g}' for value in profile['end'])
    axes = tuple(profile.get('axes') or ('x', 'y'))
    axes_text = '' if axes == ('x', 'y') else f" ({', '.join(axes)})"
    text = f'{info.label} from ({start}) to ({end}) {unit}{axes_text}'
    plane = profile.get('plane')
    if plane is not None:
        text += f' in the cut {plane[0]} = {float(plane[1]) / length_scale:.4g} {unit}'
    if profile.get('snapshot'):
        text += f" at snapshot {profile['snapshot']}"
    if profile.get('mesh'):
        text += f" on mesh '{profile['mesh']}'"
    if profile.get('mid_run'):
        text += ' (mid-run state, not the final one)'
    if profile.get('picture'):
        text += ' (read from the picture of the field, not from the solution itself)'
    return text


def profile_extras(profile) -> dict:
    """Line, plane, snapshot and resampling metadata of a profile (exports)."""
    extras = {'start': [float(value) for value in profile['start']],
              'end': [float(value) for value in profile['end']], 'resampled': bool(profile.get('resampled'))}
    if profile.get('plane') is not None:
        extras[f"plane_{profile['plane'][0]}"] = float(profile['plane'][1])
    axes = tuple(profile.get('axes') or ('x', 'y'))
    if axes != ('x', 'y'):   # a side cut: start / end are (u, v) along these axes
        extras['axes'] = list(axes)
    if profile.get('snapshot'):
        extras['snapshot'] = str(profile['snapshot'])
    if profile.get('mesh'):
        extras['mesh'] = str(profile['mesh'])
    return extras


def profile_plots(profile) -> list:
    """[(name, xy)] of the Line profile view ([] without a profile)."""
    if profile is None:
        return []
    info = profile['info']
    return [(profile.get('curve') or 'drawn line',
             curve_xy([(info.label, profile['distance'], profile['values'], info.shown_unit)], DISTANCE_AXIS, 'm',
                      info.label, **profile_extras(profile)))]


def profile_analytic_name(profile) -> str:
    """Legend text of the dashed analytic curve of a line curve profile."""
    return f"{profile['curve']} (analytic)"


def profile_export_stem(profile) -> str:
    return f"profile_{(profile or {}).get('curve') or 'drawn_line'}"


def profile_result(profile):
    """(result dict, default file name) of 'Raw profile…' (export_result) with the line, plane, snapshot and
    resampling flag."""
    info = profile['info']
    return ({'kind': 'line_profile', 'distance': profile['distance'], 'values': profile['values'],
             'component': info.name, 'unit': info.shown_unit, **profile_extras(profile)},
            f'profile_{file_stem(info.name)}.npz')
