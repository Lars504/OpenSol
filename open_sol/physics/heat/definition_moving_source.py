"""Model layer of the heat feature moving_heat_source (moving_source.py): parameters, apply, result, scalar outputs,
validation and estimates. Used by definition.py; imports no definition module of a physics."""
import math

import numpy as np

from ...core.constants import FREE_MESH_KINDS, TENSOR_MESH, TETRAHEDRON_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...core.time_estimate import HostStream, PythonCalls, TimeItem
from ...model.definition_helpers import is_axisymmetric, uses_time
from ...model.expressions import TIME_NAMES, evaluate_scalar, is_identifier
from ...model.geometry import domain_size_z
from ...model.schema import TIME_DEPENDENT_STUDY, Issue, Param, feature_path
from ...model.time_stages import step_duration
from .moving_source import BEAMS, GAUSSIAN, MIRROR_TOLERANCE, PROFILES, REACH, THROUGH, UNIFORM, BeamPath, MovingSource

MOVING_SOURCE_FEATURE = 'moving_heat_source'
MOVING_SOURCE_SCALARS = ('absorbed_power', 'absorbed_energy', 'missed_energy')   # <feature>_<suffix>
LINE, TABLE = 'line', 'table'   # param path
_DEFAULT_BEAM = {2: '-y', 3: '-z'}
_ON_LINE, _ON_TABLE = (('path', (LINE,)),), (('path', (TABLE,)),)
_AXES = 'xyz'


def _start_param(axis):
    return Param(f'start_{axis}', 'float', 0.0, label=f'Start {axis}', unit='m', visible_if=_ON_LINE,
                 follows_parameters=True,
                 help=f'{axis} of the spot centre at start_time' + ('; 0 in 2D models.' if axis == 'z' else '.')
                      + ' The coordinate along the beam does not matter.',
                 tip=f'Position of the centre of the spot along {axis} when it starts to move.')


def _velocity_param(axis):
    return Param(f'speed_{axis}', 'float', 0.0, label=f'Speed along {axis}', unit='m/s', visible_if=_ON_LINE,
                 follows_parameters=True,
                 help=f'{axis} component of the velocity of the spot (its sign is the direction)'
                      + ('; 0 in 2D models.' if axis == 'z' else '.')
                      + ' Laser melting of metal powder 0.1-3 m/s, arc welding 1e-3-0.02 m/s. All 0: a standing spot.',
                 tip=f'How fast the spot moves along {axis}; a negative value moves it the other way.')


MOVING_SOURCE_PARAMS = (
    Param('power', 'float', 100.0, label='Beam power', unit='W/m', min=0.0, time_dependent=True,
          follows_parameters=True, space_units=(('axisymmetric', 'W'), ('3d', 'W')),
          help='Power of the whole beam, before absorptivity. 3D and axisymmetric: W. Planar 2D: W per metre of depth '
               '(beam along z through a sheet: power / sheet thickness; a lengthwise section below a round Gaussian '
               'spot of radius w: power x sqrt(2 / pi) / w gives the intensity in the middle of the track, but the '
               'heat then spreads in the section only, so it gets hotter than in 3D). May use t: every step takes the '
               'mean of 8 moments; sharp switching: off_times. Follows reuse_build (not with t).',
          tip='Power of the beam. In a planar 2D model it is the power per metre of depth.\n\n'
              'It may change in time: write it as an expression of t. To switch the beam off and on, use the table of '
              'times when it is off.'),
    Param('absorptivity', 'float', 1.0, label='Absorbed share', unit='1', min=0.0, max=1.0, follows_parameters=True,
          help='Share of the power that heats the body (1: power is already the absorbed one). It depends strongly on '
               'metal, surface and wavelength: measure it or take it from the literature for your case.',
          tip='Part of the beam power that becomes heat; the rest is reflected. 1 means that you enter the absorbed '
              'power itself.'),
    Param('beam', 'choice', None, label='Direction of the beam', choices=tuple(BEAMS), optional=True,
          choice_labels=((None, 'From above'), ('-x', 'Toward -x'), ('+x', 'Toward +x'), ('-y', 'Toward -y'),
                         ('+y', 'Toward +y'), ('-z', 'Toward -z'), ('+z', 'Toward +z'),
                         (THROUGH, 'Through the drawn plane (2D)')),
          help="The way the beam travels: it heats the surfaces of the body that face it. Unset: '-y' in 2D, '-z' in "
               "3D. 2D planar 'through': the beam runs along z and the spot moves in the drawn plane (a thin sheet "
               'heated through its thickness). Axisymmetric: -y or +y. Slanted beams are not available.',
          tip='The way the light travels. It heats the side of the body that faces it.\n\n'
              'Through the drawn plane: for a thin sheet seen from above in a 2D model.'),
    Param('profile', 'choice', GAUSSIAN, label='Shape of the spot', choices=PROFILES,
          choice_labels=((GAUSSIAN, 'Gaussian'), (UNIFORM, 'Uniform disc')),
          help='gaussian: intensity ~ exp(-2 r^2 / spot_radius^2), cut at 3 radii; uniform: the same intensity inside '
               'the radius. Planar 2D with the beam in the plane: a strip along z with that profile across.',
          tip='Gaussian: brightest in the middle, as most laser beams. Uniform: the same everywhere inside the '
              'radius.'),
    Param('spot_radius', 'float', 1e-4, label='Spot radius', unit='m', min=0.0, min_exclusive=True,
          follows_parameters=True,
          help='gaussian: where the intensity has fallen to 1/e^2 of the peak (half the D4sigma beam diameter); '
               'uniform: of the disc. Use 2 elements per radius or more on the track (a run warns below).',
          tip='Radius of the spot; for a Gaussian beam where the intensity has dropped to 13.5 % of the middle.\n\n'
              'The mesh along the track needs at least two elements per radius.'),
    Param('absorption_depth', 'float', 0.0, label='Absorption depth', unit='m', min=0.0, follows_parameters=True,
          help='0: the heat enters at the surface (metals under a laser: the light stops within ~20 nm). > 0: the '
               'intensity falls as exp(-depth / absorption_depth) below the surface the beam meets (glass, polymers, '
               'effective depth of a powder bed); what is left at the back of the body is not absorbed.',
          tip='How deep the beam reaches. 0 heats the surface only, as on metals.\n\nAbove 0 the beam fades with depth '
              'and heats the inside, as in glass, plastics or loose powder.'),
    Param('path', 'choice', LINE, label='Path', choices=(LINE, TABLE),
          choice_labels=((LINE, 'Straight line at constant speed'), (TABLE, 'Table of times and places')),
          help='line: start_x / _y / _z, speed_x / _y / _z from start_time to end_time. table: path_table.',
          tip='How the spot moves: along one straight line, or through places that you list with their times.'),
    *(_start_param(axis) for axis in _AXES),
    *(_velocity_param(axis) for axis in _AXES),
    Param('start_time', 'float', 0.0, label='Beam on at', unit='s', visible_if=_ON_LINE, follows_parameters=True,
          help='The beam is off before it, and the spot then starts at start_x, ....',
          tip='Time when the beam is switched on and starts to move.'),
    Param('end_time', 'float', None, label='Beam off at', unit='s', optional=True, visible_if=_ON_LINE,
          follows_parameters=True, help='The beam is off after it; unset: it stays on.',
          tip='Time when the beam is switched off. Empty: it stays on to the end of the run.'),
    Param('path_table', 'table', None, label='Path table', optional=True, visible_if=_ON_TABLE,
          columns=(('t', 's'), ('x', 'm'), ('y', 'm'), ('z', 'm')),
          help='Rows [t, x, y, z] with t increasing (z = 0 in 2D), straight and at constant speed between two rows; '
               'two rows at one place: the spot waits. The beam is off before the first and after the last row, and '
               'during off_times (jumps between tracks).',
          tip='One line per corner of the path: time, x, y and z (0 in a 2D model). The spot moves in straight lines '
              'from one to the next. The beam is on from the first to the last time.'),
    Param('off_times', 'table', None, label='Beam off during', optional=True, columns=(('from', 's'), ('to', 's')),
          help='Rows [from, to] of times when the beam is off while the spot moves on, met exactly whatever the time '
               'step.',
          tip='Times when the beam is switched off while the path goes on, for example for the jumps between two '
              'tracks: one line with start and end each.'),
)
_FOLLOWED = tuple(param.name for param in MOVING_SOURCE_PARAMS if param.follows_parameters)

SUMMARY = ('A laser, electron beam, arc or flame that moves over a body and heats it where it hits: welding, laser '
           'scan, metal 3D printing, hardening, cutting.')
DESCRIPTION = (
    'Moving heat source (laser scan, welding, powder bed fusion, electron beam): a Gaussian or uniform spot that moves '
    'along a line or a table of places over the selected body. Surface heat (absorption_depth 0) or heat that fades '
    'below the surface. The beam meets the selected body only: unselected objects in front of it neither shade nor '
    'absorb (select what it heats, not the gas above); inside the selection the nearest surface shades what lies '
    'behind it. Every implicit step takes the heat averaged over the step along the path (closed form), so long steps '
    'leave no separate footprints and no heat is lost; the temperature under the spot still needs steps that move it '
    'by less than about half a radius (check warns above one radius). Where the whole spot lies on the body, the heat '
    'in the mesh is exactly absorptivity x power. Over an edge only the part that hits counts (as sampled by the mesh, '
    'about 1e-3 at 2 elements per radius); it is never squeezed onto the body. With mirror planes the power is that of '
    'the whole beam: on a path in the plane the drawn half takes half of it; beside the plane there is a second beam '
    'on the other side. Heat on cells of a held temperature is lost to the holder. Tensor meshes and every heat below '
    'the surface: part of the field Q_ext; surface heat on triangles / tetrahedra is a boundary load and not in Q_ext. '
    'Needs transient heat unless the spot stands still; the steady state around a moving spot is heat_fluid with the '
    'body moving past a standing spot. A start from the steady state (initial_state) is taken without the beam. '
    "Cartesian 2D and 3D; axisymmetric: a standing spot on the axis. Result 'timeseries': the power absorbed in every "
    'step (its mean, at the end of the step). Scalar outputs <feature>_absorbed_power (last step), _absorbed_energy '
    '(since the start) and _missed_energy (absorptivity x power that passed beside or through the body): W and J, '
    'planar 2D per metre of depth, of the whole model with mirror planes. Melting: phase_change (linear elements on '
    'triangles / tetrahedra).')


# ---- apply (worker thread) ----
def _beam(values, dimensions) -> str:
    return values['beam'] or _DEFAULT_BEAM[dimensions]


def _path(values, dimensions) -> BeamPath:
    off = values['off_times'] or ()
    if values['path'] == TABLE:
        return BeamPath.table([row[:1 + dimensions] for row in values['path_table']], off)
    axes = _AXES[:dimensions]
    end = values['end_time']
    return BeamPath.line([values[f'start_{axis}'] for axis in axes], [values[f'speed_{axis}'] for axis in axes],
                         values['start_time'], math.inf if end is None else end, off)


def _settings(values, dimensions) -> dict:
    return {'path': _path(values, dimensions), 'power': values['power'], 'absorptivity': values['absorptivity'],
            'radius': values['spot_radius'], 'profile': values['profile'], 'depth': values['absorption_depth']}


def apply_moving_source(ctx, solver, feature_spec, values, selection) -> 'MovingHeat':
    mask = ctx.domain_mask(selection.entities)
    if ctx.domain.grid_kind not in FREE_MESH_KINDS:
        mask = mask[solver.system.window]
    dimensions = 3 if ctx.domain.grid_kind == TETRAHEDRON_MESH or ctx.domain.dimensions == 3 else 2
    settings, power_at, power = _settings(values, dimensions), None, values['power']
    label = f"feature '{feature_spec.name}'"
    if uses_time(power):
        namespace = dict(ctx.parameters)

        def power_at(time):
            namespace.update({name: ctx.parameters[name] for name in power.switch_names})
            if not power.names.isdisjoint(TIME_NAMES):
                namespace['t'] = time
            return evaluate_scalar(power, namespace)
        settings['power'] = 0.0
    source = MovingSource(solver, feature_spec.name, mask, _beam(values, dimensions), mirror_faces(ctx.spec), settings,
                          power_at)
    solver.add_moving_source(source)
    ctx.follow_time(power, lambda value: None, solver, f'{label} power')   # switches; the steps read power_at

    def follow(*followed):
        source.set(**_settings({**values, **dict(zip(names, followed))}, dimensions))
    names = tuple(name for name in _FOLLOWED if name != 'power' or power_at is None)
    if power_at is None:
        ctx.follow_parameters(feature_spec.params, values, names, follow, solver, label)
    return MovingHeat(feature_spec.name, source)


class MovingHeat:
    """Runtime object of the feature: its totals and the absorbed power in time."""

    def __init__(self, name, source):
        self.name, self.source = name, source

    def feature_scalars(self, solver) -> dict:
        if not self.source.records or not is_identifier(self.name):
            return {}
        return {f'{self.name}_{suffix}': float(value)
                for suffix, value in zip(MOVING_SOURCE_SCALARS, self.source.records[-1][1:])}


def moving_source_result(session, solver, runtime, feature_spec, options) -> dict:
    records = np.array(runtime.source.records, dtype=np.float64).reshape(-1, 4)
    planar = solver.domain.grid_kind != TETRAHEDRON_MESH and not getattr(solver.domain, 'dimensions', 2) == 3 and (
        not getattr(solver.system, 'axisymmetric', False))
    return {'kind': 'timeseries', 't': records[:, 0], 'values': records[:, 1].astype(np.float32),
            'component': 'absorbed_power', 'unit': 'W/m' if planar else 'W'}


# ---- validation ----
def validate_moving_source(vctx, physics_spec, feature_spec, values, settings_values, azimuthal_order, steady) -> list:
    """settings_values: the resolved ones of the physics ({} when they do not resolve); steady: heat is solved as a
    steady state."""
    spec, path = vctx.spec, feature_path(physics_spec, feature_spec)
    issues = []

    def error(text):
        issues.append(Issue('error', path, text))

    if spec.dimensions == 1:
        error('a spot needs a 2D or 3D model: in 1D take a heat_flux of time t')
        return issues
    if spec.domain.coordinates != 'cartesian':
        error('a moving spot needs Cartesian coordinates (no polar, spherical or cylindrical domain)')
        return issues
    if azimuthal_order:
        error('a moving spot needs azimuthal_order 0')
    dimensions, ring = 3 if spec.is_3d else 2, is_axisymmetric(settings_values)
    beam = _beam(values, dimensions)
    if dimensions == 2 and beam in ('-z', '+z'):
        error(f"beam '{beam}' needs a 3D model; '{THROUGH}' is a beam along z through a 2D sheet")
    elif beam == THROUGH and (dimensions == 3 or ring):
        error(f"beam '{THROUGH}' is for planar 2D models: name the axis the beam runs along")
    elif ring and beam[1] != 'y':
        error('in an axisymmetric model the beam runs along the axis: -y or +y')
    if beam == THROUGH and values['absorption_depth'] > 0.0:
        error('a beam through the drawn plane heats the sheet evenly over its thickness: set absorption_depth to 0')
    entry = None if beam == THROUGH else f"{beam[1]}_{'hi' if beam[0] == '-' else 'lo'}"
    if entry in mirror_faces(spec):
        error(f'the beam enters through {entry}, a mirror plane, where its image comes the other way: turn the beam')
    if values['path'] == TABLE:
        rows = values['path_table']
        if not rows or len(rows) < 2:
            error('path table needs path_table with two rows [t, x, y, z] or more')
            return issues
        if any(not later[0] > earlier[0] for earlier, later in zip(rows, rows[1:])):
            error('the times of path_table must increase from row to row')
            return issues
        if dimensions == 2 and any(row[3] for row in rows):
            error('z in path_table must be 0 in a 2D model')
    else:
        if dimensions == 2 and (values['start_z'] or values['speed_z']):
            error('start_z and speed_z must be 0 in a 2D model')
        if values['end_time'] is not None and not values['end_time'] > values['start_time']:
            error('end_time must be later than start_time')
            return issues
    if any(not stop > start for start, stop in values['off_times'] or ()):
        error("every row of off_times needs 'to' later than 'from'")
    beam_path = _path(values, dimensions)
    lateral = [axis for axis in range(dimensions) if beam == THROUGH or axis != _AXES.index(beam[1])]
    speed = max(float(np.linalg.norm(piece.velocity[lateral])) for piece in beam_path.pieces)
    if ring and (speed or any(place[0] for place in beam_path.points())):
        error('in an axisymmetric model the spot can only stand on the axis (x = 0): a moving one needs 3D')
    if steady:
        if speed:
            error('a moving spot needs transient heat (a time_dependent study, time_mode transient). The steady state '
                  'in the frame of the spot: heat_fluid with the body moving past a standing spot')
        elif vctx.study_type != TIME_DEPENDENT_STUDY and beam_path.place(0.0) is None:
            error('the beam is off at t = 0, the time of a steady solve')
        return issues
    time_step, radius = settings_values.get('time_step'), values['spot_radius']
    if time_step and speed * time_step > radius:
        issues.append(Issue('warning', path, (
            f'the spot moves {speed * time_step / radius:.3g} radii per time step of {time_step:.3g} s: the heat put in '
            'stays right, but it is smeared along the track and the temperature under the spot comes out too low. Take '
            f'time_step <= {0.5 * radius / speed:.2g} s (half a radius per step) for the temperature at the spot')))
    duration = step_duration(spec, vctx.registry, vctx.parameters)
    duration = duration if isinstance(duration, (int, float)) else None
    _check_planes(spec, vctx, beam_path, lateral, duration, error)
    if duration is not None and beam_path.pieces[0].start >= duration:
        issues.append(Issue('warning', path, f'the beam starts at {beam_path.pieces[0].start:.3g} s, after the end of '
                                             f'the run ({duration:.3g} s): it heats nothing'))
    return issues


def _check_planes(spec, vctx, beam_path, lateral, duration, error) -> None:
    """The lit path of the run stays on the drawn side of every mirror plane (a run raises there)."""
    size = (*(vctx.domain_size or (None, None)), domain_size_z(spec, vctx.parameters) if spec.is_3d else None)
    places = [place for segment in beam_path.segments(0.0, duration or 0.0) for place in segment[2:]]
    for face in mirror_faces(spec):
        axis = _AXES.index(face[0])
        if axis not in lateral or size[axis] is None or not places:
            continue
        beyond = max((place[axis] - size[axis] if face.endswith('hi') else -place[axis]) for place in places)
        if beyond > MIRROR_TOLERANCE * max(length for length in size if length is not None):
            error(f'the beam crosses the mirror plane {face} by {beyond:.3g} m, where its image comes the other way: keep '
                  'the path inside the drawn part or on the plane')


# ---- estimates ----
def moving_source_memory(values, n_selected_cells, mesh) -> MemoryEstimate:
    """Host: tensor meshes one bool per window cell, a few planes of the box under the spot; element meshes per body
    element its index, box, measure and the way to each sample (triangles 12, tetrahedra 14), per facet of its surface
    (guessed as that of a compact body) corners, heights, signs and boxes."""
    label = 'moving heat source (host)'
    if mesh.kind == TENSOR_MESH:
        cells = math.prod(mesh.window_axis_cells)
        return MemoryEstimate.from_items(host_items=((label, cells + 8 * _spot_samples(values, mesh)[0]
                                                      * FLOAT64_BYTES),))
    tetrahedra = mesh.kind == TETRAHEDRON_MESH
    elements = min(max(int(n_selected_cells), 1), int(mesh.n_elements))
    facets = 4 * math.ceil(elements ** (2.0 / 3.0 if tetrahedra else 0.5))
    per_element, per_facet = (2 + 4 + 14, 9 + 3 + 1 + 4) if tetrahedra else (2 + 2 + 12, 2 + 2 + 1 + 2)
    return MemoryEstimate.from_items(host_items=((label, FLOAT64_BYTES * (elements * per_element
                                                                          + facets * per_facet)),))


def _spot_samples(values, mesh) -> tuple:
    """(samples of the spot, cells of its box) for one step that moves the spot by little."""
    across = 2.0 * REACH[values['profile']]
    samples = (4.0 * across if values['profile'] == GAUSSIAN else 16.0 * across)
    planes = 2 if mesh.kind == TETRAHEDRON_MESH or len(getattr(mesh, 'window_axis_cells', ())) == 3 or (
        values['beam'] == THROUGH) else 1
    return int(samples ** planes), int((2.0 * across) ** planes)


def moving_source_time(features, resolve, mesh) -> tuple:
    """TimeItems per step: the samples of every spot (erf, exp) and the writes of its box. resolve(feature) -> values
    or None."""
    items = []
    for feature in features:
        values = resolve(feature)
        if values is None:
            continue
        samples, _ = _spot_samples(values, mesh)
        slices = 8 if uses_time(values['power']) else 1
        scan = 0 if mesh.kind == TENSOR_MESH else 8 * int(mesh.n_elements) * FLOAT64_BYTES   # the search for elements
        items.append(TimeItem(f"moving heat source '{feature.name}'", 'step', 1, 'exact',
                              (PythonCalls(60 * slices + 40), HostStream(slices * 40 * samples * FLOAT64_BYTES + scan)),
                              per_step=True))
    return tuple(items)
