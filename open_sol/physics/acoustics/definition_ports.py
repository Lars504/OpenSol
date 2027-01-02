"""Model-layer definition of the pressure_acoustics sound port (feature sound_port) and of its periodic faces (settings
periodic_x / _y / _z, bloch_kx / _ky / _kz): params, validation, apply, result and the sizes the estimates need; joined
to the type by definition_harmonic. Runtime: sound_ports.py, joined_solve.py."""
import cmath
import math

import numpy as np

from ...core.constants import FACES, FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES
from ...core.mirror import mirror_faces
from ...model.definition_helpers import (frequency_response_values, is_axisymmetric, plain_number,
                                         selected_material_data, study_frequencies, study_frequency_band)
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path, refusal_issue

FEATURE = 'sound_port'
AXES = ('x', 'y', 'z')
ROLES = ('incident', 'incident_fixed_k', 'receiving')        # = sound_ports.ROLES (runtime, loaded by the apply)
INCIDENT_ROLES = ('incident', 'incident_fixed_k')
_SENT = (('role', INCIDENT_ROLES),)
_ANGLES = (('role', ('incident',)),)

# ---- settings ----
PERIODIC_PARAMS = (
    *(Param(f'periodic_{axis}', 'bool', False, label=f'Periodic {axis}',
            help=('The lo and hi faces of this axis are one Bloch-periodic pair: p on hi = p on lo times exp(-j k L) '
                  '(k the Bloch wave vector, L the window size along it, exp(+j omega t)), as in solid_mechanics. k '
                  "follows an incident sound_port's angle at every frequency (k = omega / c sin(theta)), else it is "
                  'bloch_k of this axis. Side nodes matched by the mesher; planar 2D and 3D, sweep_method direct or '
                  'adaptive; no boundary feature, port, PML or mirror plane on these faces. A fluid that meets a rigid '
                  'obstacle '
                  'across the pair has a hard wall there. A phase step that is no multiple of pi makes the matrix '
                  'complex nonsymmetric: a general LU, twice the factor of the symmetric case on mumps / pardiso / '
                  'cudss. With a structure_coupling the solid needs the same periodic axes.'),
            tip=f'Makes the {axis} faces periodic: the model is one cell of a structure that repeats forever along '
                f'{axis}, such as a wall with bars at equal distances.\n\n'
                'With a sound port the sound can arrive at any angle.')
      for axis in AXES),
    *(Param(f'bloch_k{axis}', 'float', 0.0, label=f'Bloch wave vector {axis}', unit='rad/m',
            visible_if=((f'periodic_{axis}', (True,)),),
            help=('Bloch wave vector of this axis (its periodic setting on): phase step exp(-j k L) per period L. '
                  'Ignored while a sound_port of role incident sets it from its angles.'),
            tip='Phase step of the sound from one period to the next along this axis, in radians per metre.\n\nNot '
                'used when a sound port sends in a wave at a given angle.') for axis in AXES))


def periodic_axes(settings_values) -> tuple:
    """Axes ('x', 'y', 'z') whose periodic_<axis> setting is on."""
    return tuple(axis for axis in AXES if settings_values and settings_values.get(f'periodic_{axis}'))


def solver_periodic_arguments(settings_values) -> dict:
    """periodic= / bloch_k= of AcousticHarmonicBase."""
    return {'periodic': tuple(bool(settings_values.get(f'periodic_{axis}')) for axis in AXES),
            'bloch_k': tuple(float(settings_values.get(f'bloch_k{axis}') or 0.0) for axis in AXES)}


# ---- feature ----
_PARAMS = (
    Param('role', 'choice', 'incident', label='Role', choices=ROLES,
          choice_labels=(('incident', 'Sends in a wave (angle)'),
                         ('incident_fixed_k', 'Sends in a wave (fixed Bloch wave vector)'),
                         ('receiving', 'Receives only')),
          help='incident: this port sends in the plane wave; with periodic faces beside it the Bloch wave vector '
               'follows its angles at every frequency, k_t = omega / c (sin(theta) cos(phi), sin(theta) sin(phi)) of '
               'the fluid at this port. incident_fixed_k: the same with k_t = bloch_k of the physics settings (the '
               'angle then follows the frequency; where |k_t| > omega / c the wave decays and the ratios are NaN). '
               'receiving: absorbs and measures what arrives. At most one port sends; without one every port listens '
               '(power and amplitudes of a piston, a point source ...).',
          tip='One port sends the sound in; the others only take up what reaches them.\n\nReflection, transmission and '
              'sound insulation are reported against the wave sent in.'),
    Param('quantity', 'choice', 'pressure', label='Given quantity', choices=('pressure', 'intensity'), visible_if=_SENT,
          choice_labels=(('pressure', 'Pressure amplitude'), ('intensity', 'Sound intensity')),
          help='The wave sent in by its peak pressure or by its intensity |p|^2 / (2 rho c) along its direction.',
          tip='Whether the strength of the arriving wave is given as a pressure or as an intensity.'),
    Param('pressure', 'float', 1.0, label='Pressure amplitude', unit='Pa', min=0.0, min_exclusive=True,
          visible_if=(*_SENT, ('quantity', ('pressure',))), help='Peak pressure of the wave sent in.',
          tip='Peak pressure of the arriving wave.'),
    Param('intensity', 'float', 1.0, label='Sound intensity', unit='W/m^2', min=0.0, min_exclusive=True,
          visible_if=(*_SENT, ('quantity', ('intensity',))),
          help='Time-averaged power per area across the direction of travel; the power through the port is this x '
               'cos(theta) x its area.',
          tip='Power the arriving wave carries per square metre.'),
    Param('phase', 'float', 0.0, label='Phase', unit='deg', visible_if=_SENT,
          help='Phase of the wave sent in at the port plane and the model origin of x, y, z along it '
               '(exp(+j omega t)).',
          tip='Phase of the arriving wave in degrees.'),
    Param('theta', 'float', 0.0, label='Angle of incidence', unit='deg', min=-89.9, max=89.9, visible_if=_ANGLES,
          help='Angle between the direction of travel and the normal into the domain, in the fluid at the port; 2D: '
               'positive toward + of the axis along the face (travels to +x on a y face), 3D: polar angle with phi. '
               'Not 0 only with periodic faces beside the port. Kept over a frequency sweep; sweep a parameter for '
               'other angles.',
          tip='0 is sound arriving straight on.\n\nOther angles need the faces next to the port to be periodic.'),
    Param('phi', 'float', 0.0, label='Azimuth', unit='deg', visible_if=_ANGLES,
          help='3D: direction of the wave along the face, from its first axis toward its second in the order x, y, z '
               '(z faces: from +x toward +y).',
          tip='Direction of the arriving wave around the normal of the face, in 3D models.'),
    Param('evanescent_orders', 'int', 3, label='Extra decaying waves', min=0, max=40,
          help='Waves listed beyond the propagating ones: in a periodic cell orders on each side per axis, in a duct '
               'further cosines or section modes. They take the exact port condition, others see a hard wall; the run '
               'warns where the last listed ones still reach 2 % of the largest. Each costs one dense row over the '
               'port face.',
          tip='How many sound patterns that fade away from the port are also treated exactly.\n\nRaise it when the '
              'port sits close to the structure.'),
)

_DESCRIPTION = (
    'Plane-wave port on one outer face (frequency_response study): sends in a plane wave and lets every wave leave '
    'without reflection, at any angle. Waves: rigid sides: duct cosines (x0, x1 ...; a section that is no whole '
    'rectangle, or a rotationally symmetric pipe: its modes m1, m2 ..., m1 the plane wave); periodic sides: '
    'diffraction orders k_n = k_bloch + 2 pi n / L (x0, xn1 = -1; 3D x0_y0, cosines along a rigid axis), each with its '
    'own normal wavenumber, propagating or decaying. The list covers every propagating wave of the sweep plus '
    'evanescent_orders. The fluid on the face must be uniform and lossless; the two ports may have different fluids. '
    "Result 'xy' versus frequency. Port that sends: reflection, transmission (sum of the other ports), "
    'transmission_loss = -10 log10(transmission) [dB], absorption = 1 - reflection - transmission (losses, impedance '
    'walls, PML), incident_power; receiving: transmission and transmission_loss of this port. Every port: power '
    'leaving [W; planar W per metre of depth; doubled per even mirror plane beside the face], and per propagating wave '
    'eff_<wave> (share of the incident power), amp_<wave>_re / _im (power-wave amplitude against the wave sent in, '
    '|amp|^2 = eff: the scattering parameter), p_<wave>_re / _im [Pa] peak pressure at the port plane, theta_<wave> '
    '(phi_<wave>) [deg] direction. Extras: orders, listed_orders, incident_port, decaying_share, warnings. Diffuse '
    'sound: sweep theta by a parameter and integrate transmission sin(2 theta) over it (Paris).')


def _apply(ctx, solver, feature_spec, values, selection):
    from .sound_ports import SoundPort   # lazy: solver code at create only
    sends = values['role'] in INCIDENT_ROLES
    port = SoundPort(
        feature_spec.name, selection.outer_faces[0], values['role'],
        amplitude=(values['pressure'] if values['quantity'] == 'pressure' else 1.0)
        * cmath.exp(1j * math.radians(values['phase'])) if sends else 0.0,
        intensity=values['intensity'] if sends and values['quantity'] == 'intensity' else None,
        theta=values['theta'] if values['role'] == 'incident' else 0.0,
        phi=values['phi'] if values['role'] == 'incident' and ctx.domain.grid_kind == TETRAHEDRON_MESH else 0.0,
        evanescent_orders=values['evanescent_orders'])
    solver.add_sound_port(port)
    return port


def _result(session, solver, port, feature_spec, options):
    return solver.sound_port_result(port)


SOUND_PORT_FEATURES = (
    FeatureType(FEATURE, 'Sound port', 'boundary_condition', 'boundary', params=_PARAMS, min_entities=1, max_entities=1,
                allow_interior=False, result_kind='xy', apply=_apply, result=_result,
                grids=(TRIANGLE_MESH, TETRAHEDRON_MESH),
                summary='Sends a plane sound wave in through an outer edge at any angle, takes up everything that '
                        'comes back, and reports how much is reflected, absorbed and let through, such as the sound '
                        'insulation of a wall in decibels.',
                description=_DESCRIPTION),
)


# ---- validation ----
def _outer_faces(vctx, feature) -> list:
    """Outer faces in a feature's selection (bad selections: none, reported by the selection checks)."""
    try:
        return [name for name in expand_entities(vctx.spec, feature.selection) if name in FACES_3D]
    except (ValueError, KeyError, TypeError):
        return []


def _features(physics_spec, *types) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in types]


def _periodic_issues(vctx, physics_spec, settings_values, path, face_types) -> list:
    """Periodic axes: planar / 3D only, ignored bloch_k, PML and face features on the pair."""
    periodic = periodic_axes(settings_values)
    issues = [Issue('warning', path, f'bloch_k{axis} = {settings_values[f"bloch_k{axis}"]:.4g} rad/m is ignored: '
                                     f'periodic_{axis} is off')
              for axis in AXES if axis not in periodic and settings_values.get(f'bloch_k{axis}')]
    if not periodic:
        return issues
    if 'z' in periodic and not vctx.spec.is_3d:
        issues.append(Issue('error', path, 'periodic_z: z faces exist in 3D models only'))
    if is_axisymmetric(settings_values):
        issues.append(Issue('error', path, f"periodic axes ({', '.join(periodic)}) are not available with geometry "
                                           'axisymmetric'))
    layered = [face for face in FACES_3D if face[0] in periodic and settings_values.get(f'pml_{face}')]
    if layered:
        issues.append(Issue('error', path, f"PML on the periodic face(s) {', '.join(layered)}: a periodic side is the "
                                           'cell boundary, not an outer face; put the PML on another axis'))
    for feature in _features(physics_spec, *face_types):
        held = [face for face in _outer_faces(vctx, feature) if face[0] in periodic]
        if held:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{feature.type} on the periodic face(s) {', '.join(held)}: a periodic side takes no "
                                'condition of its own; select other faces or turn periodic off'))
    own = {face for feature in _features(physics_spec, *face_types) for face in _outer_faces(vctx, feature)}
    mirrored = [face for face in mirror_faces(vctx.spec) if face[0] in periodic and face not in own]
    if mirrored:
        issues.append(Issue('error', path, f"{', '.join(mirrored)}: a mirror plane of the model (of another physics) "
                                           'cannot be a periodic face'))
    return issues


def _port_issues(vctx, physics_spec, feature, values, settings_values, ports, face_types) -> list:
    """One port: its face, the sides beside it, the angles."""
    path = feature_path(physics_spec, feature)
    faces = _outer_faces(vctx, feature)
    if len(faces) != 1 or not values:          # reported by the selection / param checks
        return []
    face, three_d = faces[0], bool(vctx.spec.is_3d)
    axisymmetric = is_axisymmetric(settings_values) and not three_d
    issues = []
    if axisymmetric and face not in ('y_lo', 'y_hi'):
        issues.append(Issue('error', path, f'{face}: in a rotationally symmetric model a sound port closes a pipe '
                                           'along the axis (y_lo or y_hi); around it use a PML or impedance'))
    for other, other_values, other_face in ports:
        if other is not feature and other_face == face and other.name > feature.name:
            issues.append(Issue('error', path,
                                f"sound ports '{feature.name}' and '{other.name}' share the face {face}"))
    clashing = [other for other in _features(physics_spec, *face_types) if face in _outer_faces(vctx, other)]
    if clashing:
        issues.append(Issue('error', path, f"{face} also carries " + ', '.join(
            f"'{other.name}' ({other.type})" for other in clashing) + ': the port is the whole condition of its face '
            '(it absorbs by itself); remove the other feature there'))
    elif face in mirror_faces(vctx.spec):
        issues.append(Issue('error', path, f'{face} is a mirror plane of the model: no sound passes it'))
    if settings_values.get(f'pml_{face}'):
        issues.append(Issue('error', path, f'{face} carries an absorbing layer: turn pml_{face} off (the port absorbs '
                                           'by itself)'))
    if face[0] in periodic_axes(settings_values):
        issues.append(Issue('error', path, f'{face} is a periodic face: put the port on a face of another axis'))
    sides = [side for side in (FACES_3D if three_d else FACES)
             if side[0] != face[0] and not (axisymmetric and side == 'x_lo')]
    layered = [side for side in sides if settings_values.get(f'pml_{side}')]
    if layered:
        issues.append(Issue('error', path, f"PML on {', '.join(layered)} beside the port: its waves are those between "
                                           'rigid or periodic sides'))
    held = [(other, [side for side in sides if side in _outer_faces(vctx, other)])
            for other in _features(physics_spec, 'sound_soft', 'prescribed_pressure', 'antisymmetry')]
    for other, on in held:
        if on:
            issues.append(Issue('error', path, f"'{other.name}' ({other.type}) holds the pressure on {', '.join(on)} "
                                               'beside the port: its waves are those between rigid or periodic sides'))
    for other in _features(physics_spec, 'impedance', 'thermoviscous_boundary_layer'):
        on = [side for side in sides if side in _outer_faces(vctx, other)]
        if on:
            issues.append(refusal_issue(
                vctx.spec, path, f"'{other.name}' ({other.type}) on {', '.join(on)} reaches the port, whose waves are "
                                 'those between rigid sides: put the wall on objects that end before the port',
                'the port reflects a part of what leaves, the more the softer that wall is, and the shares it reports '
                'carry that error'))
    if values['role'] == 'incident' and values['theta']:
        sine = math.sin(math.radians(values['theta']))
        parts = ([sine] if not three_d else [sine * math.cos(math.radians(values['phi'])),
                                             sine * math.sin(math.radians(values['phi']))])
        along = [axis for axis in AXES[:3 if three_d else 2] if axis != face[0]]
        closed = [axis for axis, part in zip(along, parts)
                  if abs(part) > 1e-12 and axis not in periodic_axes(settings_values)]
        if closed:
            needed = ', '.join(f'periodic_{axis}' for axis in closed)
            issues.append(Issue('error', path, f"theta {values['theta']:g} deg sends the wave along "
                                               f"{', '.join(closed)}, so set {needed}; between rigid walls use "
                                               'theta 0'))
    return issues


def port_and_cell_issues(vctx, physics_spec, settings_values, path, face_types) -> list:
    """Rules of the sound ports and periodic faces of a pressure_acoustics physics (face_types: its other features that
    set an outer face); twins of the build refusals."""
    issues = _periodic_issues(vctx, physics_spec, settings_values, path, face_types)
    ports = [(feature, vctx.values(_PARAMS, feature.params), (_outer_faces(vctx, feature) or [None])[0])
             for feature in _features(physics_spec, FEATURE)]
    periodic = periodic_axes(settings_values)
    for feature, values, _ in ports:
        issues += _port_issues(vctx, physics_spec, feature, values, settings_values, ports, face_types)
    sending = [(feature, values) for feature, values, _ in ports if values and values['role'] in INCIDENT_ROLES]
    if len(sending) > 1:
        issues.append(Issue('error', feature_path(physics_spec, sending[-1][0]),
                            'sound ports ' + ', '.join(f"'{feature.name}'" for feature, _ in sending)
                            + ' all send in a wave: one at most (set the others to role receiving)'))
    if not ports and not periodic:
        return issues
    study = frequency_response_values(vctx.spec, vctx.registry, vctx.parameters) or {}
    method = study.get('sweep_method', 'direct')
    if method == 'modal':
        issues.append(Issue('error', path, "sweep_method 'modal' needs the modes of a closed room, which sound ports "
                                           "and periodic faces do not have: use sweep_method 'adaptive' or 'direct'"))
    backgrounds = _features(physics_spec, 'background_pressure_field')
    if backgrounds:
        issues.append(Issue('error', feature_path(physics_spec, backgrounds[-1]),
                            'background_pressure_field with sound ports or periodic faces: the port sends the plane '
                            'wave in by itself (role incident); remove the background'))
    if sending:
        feature, values = sending[0]
        others = _features(physics_spec, 'point_source', 'vibrating_boundary', 'prescribed_pressure')
        if others:
            issues.append(Issue('warning', feature_path(physics_spec, feature),
                                'the model has other sound sources (' + ', '.join(f"'{other.name}'" for other in others)
                                + '): reflection, transmission and absorption then count their sound too'))
        if values['role'] == 'incident' and any(settings_values.get(f'bloch_k{axis}') for axis in periodic):
            issues.append(Issue('warning', path, 'bloch_k is ignored: the sound port that sends sets the Bloch wave '
                                                 'vector from its angles at every frequency'))
    return issues


# ---- sizes of the estimates ----
# JoinedSweep beside the basis, its Galerkin copies and the sketch (definition_helpers.reduced_sweep_memory_items): the
# scaled fixed matrices, and per frequency the waves, their load and their sketches
_SCALED_PART_COPIES = 3
_SWEEP_PARTS_ITEM = 'joined reduced sweep: scaled matrices'
_SWEEP_WAVES_ITEM = 'joined reduced sweep: port waves and loads of every frequency'


def joined_expansions(context):
    """Most expansion frequencies of an adaptive sweep of a joined system (fem.reduced_bordered.train), None without a
    frequency list."""
    from ...fem.reduced_bordered import expansion_limit
    study = frequency_response_values(context.spec, context.registry, context.parameters)
    return expansion_limit(len(set(study_frequencies(study))), study['rom_max_points']) if study else None


def joined_sweep_items(settings_values, mesh, context, unknowns, entries) -> tuple:
    """Host (label, bytes) items of a JoinedSweep (fem.reduced_bordered) on a joined matrix of `unknowns` rows and
    `entries` stored ones; () unless sweep_method is adaptive."""
    from ...fem.reduced_harmonic import SKETCH_ROWS, VARYING_LOAD_CACHE_BYTES
    study = frequency_response_values(context.spec, context.registry, context.parameters) or {}
    if study.get('sweep_method', 'direct') != 'adaptive':
        return ()
    waves, border_entries = border_size(settings_values, mesh, context)
    count = len(study_frequencies(study))
    kept = min(count * COMPLEX128_BYTES * (border_entries + int(unknowns)), VARYING_LOAD_CACHE_BYTES)
    return ((_SWEEP_PARTS_ITEM, int(_SCALED_PART_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries)),
            (_SWEEP_WAVES_ITEM, kept + count * COMPLEX128_BYTES * SKETCH_ROWS * (waves + 1)))


def joined(settings_values, context) -> bool:
    """The model has sound ports or periodic faces: its frequencies are factorised on the joined matrix."""
    physics_spec = getattr(context, 'physics_spec', None)
    return bool(periodic_axes(settings_values)
                or (physics_spec is not None and _features(physics_spec, FEATURE)))


def joined_symmetric(settings_values, context) -> bool:
    """The joined matrix is complex symmetric: no Bloch phase (theta 0 and bloch_k 0; a phase of pi is not told)."""
    periodic = periodic_axes(settings_values)
    if not periodic:
        return True
    for feature in _features(context.physics_spec, FEATURE):
        values = _values(feature, context)
        if values.get('role') == 'incident':
            return not values.get('theta')
    return not any(settings_values.get(f'bloch_k{axis}') for axis in periodic)


def _values(feature, context) -> dict:
    from ...model.schema import resolve_values
    try:
        return resolve_values(_PARAMS, feature.params or {}, context.parameters)
    except (ValueError, KeyError, TypeError):   # reported by validate
        return {}


def border_size(settings_values, mesh, context) -> tuple:
    """(waves of all ports, pressure unknowns on a port face summed over its waves): the border rows and their entries,
    at the highest study frequency in the slowest material."""
    physics_spec = getattr(context, 'physics_spec', None)
    ports = [] if physics_spec is None else _features(physics_spec, FEATURE)
    if not ports:
        return 0, 0
    band = study_frequency_band(context.spec, context.registry, context.parameters)
    top = 0.0 if band is None else band[1]
    speeds = [plain_number(properties.get('sound_speed'), context.parameters)
              for _, properties, _ in selected_material_data(context.spec)]
    speed = min((value for value in speeds if value and value > 0.0), default=343.0)
    three_d = mesh.kind == TETRAHEDRON_MESH
    extent = [float(mesh.extent[2 * axis + 1] - mesh.extent[2 * axis]) for axis in range(3 if three_d else 2)]
    periodic = periodic_axes(settings_values)
    waves = entries = 0
    for feature in ports:
        face = next((name for name in expand_entities(context.spec, feature.selection) if name in FACES_3D), 'y_hi')
        extra = int(_values(feature, context).get('evanescent_orders', 3))
        lengths = [(extent[axis], AXES[axis] in periodic) for axis in range(len(extent)) if AXES[axis] != face[0]]
        count = 1
        for length, wraps in lengths:
            propagating = 2.0 * length * top / speed
            count *= int(propagating) + 2 + 2 * extra if wraps else int(propagating) + 1 + extra
        h = float(mesh.dx_max)
        nodes = int(np.prod([2.0 * length / h + 1.0 for length, _ in lengths]))   # quadratic: two per element side
        waves, entries = waves + count, entries + count * nodes
    return waves, entries


def joined_size(settings_values, mesh, context, unknowns, entries) -> dict:
    """Sizes of the joined matrix of a model with ports or periodic faces over an operator of `unknowns` rows and
    `entries` stored ones: rows, entries (the border and its adjoint; the ties free few), symmetric, periodic (bool per
    mesh axis, for mesh_factor_entries) and border_factor, the entries the border rows add to one factor triangle (the
    last rows, bounded: full)."""
    waves, border_entries = border_size(settings_values, mesh, context)
    periodic = periodic_axes(settings_values)
    return {'rows': int(unknowns) + waves, 'entries': int(entries) + 2 * border_entries + waves,
            'symmetric': joined_symmetric(settings_values, context), 'border_factor': waves * (int(unknowns) + waves),
            'periodic': tuple(axis in periodic for axis in AXES[:3 if mesh.kind == TETRAHEDRON_MESH else 2])}
