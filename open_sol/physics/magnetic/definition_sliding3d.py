"""The 'sliding_interface' feature of magnetic_fields_transient_3d (solver: add_sliding_interface, sliding3d): a rotor
turning at a prescribed speed or by its equation of motion (with end stops and a return spring:
definition_band_travel), tied to the stator per rotor position across a sliding surface (coupling 'matching': meshed in
equal segments; 'interpolated': any mesh of a cylinder). Params
(rotor_motion_params: the 3D rotors' equation of motion, also the dynamic moving_conductor's, with mover_motion_params
those of its translation), apply, 'xy' result, validation and the estimate figures (definition_transient3d adds them),
shared with the 'linear_sliding_interface' (definition_linear_sliding3d) where the kind of motion makes no difference.
Imports no cupy at module level."""
import math

import numpy as np

from ...core.circuit import FieldCircuit
from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...core.model_check import reported_elsewhere
from ...model.braced_text import with_numbers
from ...model.definition_helpers import build_refusal_issues, enabled_feature_entities, study_duration
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, FeatureType, Issue, Param, feature_path
from ..circuit_feature import ADAPTIVE_TIME_STEP_SETTING, EXTERNAL_CIRCUIT_FEATURE
from .band_travel import positions_between
from .definition_band_travel import (TRAVEL_DESCRIPTION, has_travel, travel_issues, travel_keywords, travel_params,
                                     travel_scalar_names)
from .definition_transient import LOAD_FORCE_NAMES, load_torque_function, load_torque_issues
from .periodic import PERIODIC_FEATURE, spec_window

SLIDING_FEATURE = 'sliding_interface'
LINEAR_SLIDING_FEATURE = 'linear_sliding_interface'
SLIDING_FEATURES = (SLIDING_FEATURE, LINEAR_SLIDING_FEATURE)
LINEAR_SLIDING_SCALAR_SUFFIXES = ('position', 'speed', 'force', 'power')
SLIDING_RESULT_COLUMNS = ('angle', 'speed', 'torque', 'power')
SLIDING_SCALAR_SUFFIXES = SLIDING_RESULT_COLUMNS
# a dynamic rotor's mechanical side (sliding_interface and moving_conductor): kinetic, friction and load work and the
# rest of the field's work on it (RigidRotor.rest)
ROTOR_ENERGY_SUFFIXES = ('kinetic_energy', 'friction_energy', 'load_energy', 'motion_dissipation')
MOTION_ITERATIONS_GUESS = 2   # field solves per step of a dynamic rotor's position / speed loop (uncalibrated)
# features the solver refuses beside a sliding interface (their reason in the issue)
_REFUSED = {'external_field': 'its lift holds the outer faces in the lab frame',
            'bem_exterior': 'the rotor (mover) reaches the window faces at both ends of its axis, which can be neither '
                            'exterior faces nor two opposite image planes. Use infinite_elements or more air',
            'thin_layer': 'one dof split per model (not combined)',
            'impedance_boundary': 'one dof split per model (not combined)'}
_LOCK_TOLERANCE = 1e-6   # = sliding3d.STEP_LOCK_TOLERANCE
_CORNER_STEPS = 10_000   # time steps whose circuit corners validation checks (the run checks every step)
_CENTRE_RTOL = 1e-6      # x the polar mesh centre coordinates: a sliding axis this far off it is refused
DYNAMIC_ONLY = (('motion', ('dynamic',)),)


def rotor_motion_params(visible_if, iterations_help) -> tuple:
    """inertia, damping, load_torque, motion_max_iterations of a 3D rotor's equation of motion (the planar
    moving_band's conventions, whole machine), shown with visible_if."""
    return (
        Param('inertia', 'float', 1e-4, label='Rotor inertia', unit='kg m^2', min=0.0, min_exclusive=True,
              visible_if=visible_if,
              help='Moment of inertia J about the axis of everything that turns with the rotor (a solid cylinder: m '
                   'R^2 / 2), of the whole machine (with its mirror / sector copies).',
              tip='Moment of inertia of everything that turns with the rotor.'),
        Param('damping', 'float', 0.0, label='Viscous damping', unit='N m s', min=0.0, visible_if=visible_if,
              help='b of the friction torque b omega (per radian per second), whole machine.',
              tip='Friction torque per unit speed; 0 for none.'),
        Param('load_torque', 'str', '0', parameter_text='expression', label='Load torque', unit='N m',
              visible_if=visible_if,
              help='Expression of the parameters, t [s], omega [rad/s] and theta [rad]; > 0 opposes positive rotation '
                   'about +axis (a brake or driven load), e.g. 0.5 + 1e-3 * omega (fan: c * omega * abs(omega)); whole '
                   'machine.',
              tip='Torque the load takes from the shaft; may depend on time t and speed omega.'),
        Param('motion_max_iterations', 'int', 20, label='Motion iteration limit', unit='1', min=1,
              visible_if=visible_if, help=iterations_help,
              tip='Most field solves per step for the rotor motion before the run stops.'))


def mover_motion_params(visible_if) -> tuple:
    """direction_x / _y / _z, mass, linear_damping, load_force, position_tolerance of a moving_conductor translating by
    its equation of motion (names and conventions of the 2D linear_moving_band; linear_damping: `damping` is the
    rotor's, N m s), shown with visible_if."""
    return (
        *(Param(f'direction_{axis}', 'float', 0.0, label=f'Direction {axis} (translation)', unit='1',
                visible_if=visible_if,
                help="motion 'translation': the line it moves along, positive sense (normalised). All 0: along the "
                     'initial velocity; needed to start from rest. Beside a velocity: parallel to it (either sense).',
                tip=f'{axis} part of the direction a sliding conductor moves along.\n\nLeave all three at 0 to use '
                    'the direction of its starting velocity; give it when the conductor starts from rest.')
          for axis in 'xyz'),
        Param('mass', 'float', 1.0, label='Moving mass (translation)', unit='kg', min=0.0, min_exclusive=True,
              visible_if=visible_if,
              help="motion 'translation': mass m of everything that moves with the conductor, of the whole machine "
                   '(with its mirror images, the cells of a periodic condition it reaches, and the parts of a rail or '
                   'plate beyond them, where no force acts).',
              tip='Mass of everything that slides with the conductor.\n\nWith a periodic condition: of all the cells '
                  'together.'),
        Param('linear_damping', 'float', 0.0, label='Viscous damping (translation)', unit='N s/m', min=0.0,
              visible_if=visible_if, help="motion 'translation': b of the friction force b v, whole machine.",
              tip='Friction force per unit speed of a sliding conductor; 0 for none.'),
        Param('load_force', 'str', '0', parameter_text='expression', label='Load force (translation)', unit='N',
              visible_if=visible_if,
              help="motion 'translation': expression of the parameters, t [s], v [m/s] and x [m] (the way travelled); "
                   '> 0 opposes motion along +direction, e.g. 5 + 2 * v or a spring 1e3 * x; whole machine.',
              tip='Force the load takes from a sliding conductor; may depend on time t, speed v and the way travelled '
                  'x.'),
        Param('position_tolerance', 'float', 1e-12, label='Position tolerance (translation)', unit='m', min=0.0,
              min_exclusive=True, visible_if=visible_if,
              help="motion 'translation': dt x the change of the trial speed ending the per-step speed loop.",
              tip='Accuracy of the way a sliding conductor travels in each step; keep the default.'))

_DESCRIPTION = (
    'Rotor of any shape (the selected objects, with an air layer around them) turning rigidly about the axis through '
    'the centre at a prescribed speed, joined to the stator across the mesh faces between them (the sliding surface). '
    "Coupling 'matching': "
    'both sides of the surface must be meshed with `segments` equal angular segments (its face pattern repeats under '
    "a turn by 360 / segments deg): the physics' mesh is 'tetrahedra' with sweep_axis 'z' and polar_segments a "
    'multiple of segments (validation refuses other meshes), the axis z through the window centre and the rotor a z '
    'cylinder centred there whose radius is a ring of that mesh (the build checks the surface); the rotor is '
    'step-locked: it turns a whole '
    'number of segments per time step (either coupling: speed x time_step a multiple of 60 / segments rpm s, '
    'initial_angle a multiple of 360 / segments deg; every step a whole time_step); otherwise refused, or with the '
    'solver setting model_check '
    "'warning' the field takes the mesh position nearest the angle at each step end (torque and induced voltage then "
    "ripple with that rounding). Coupling 'interpolated' (linear or quadratic elements): any conforming tetrahedra "
    'whose sliding surface is a cylinder about the axis (gmsh, free swept triangles, meshes loaded by a script; free, '
    'graded '
    'or skewed patterns, any slots and magnets inside), running to end planes normal to the axis without end caps; '
    '`segments` is then just the number of rotor positions per turn, independent of the mesh (e.g. the time steps per '
    'turn). The rotor-side edges take the line integrals of the stator-side tangential vector potential along them '
    '(quadratic: also its first moments along them and its means over the rotor-side faces), '
    'evaluated exactly on the unrolled cylinder: gradients stay gradients (no spurious fields), the flux through every '
    'surface face is kept, and where nodes meet nodes it is the matching tie. Tangential H is then continuous only on '
    'average per face (quadratic elements reduce the misfit by one power of the element size): read no local fields in '
    'the two element layers at the surface, whose size sets a torque ripple '
    '(keep them fine and even, two or more layers in the air gap). The torque is the derivative of the discrete energy '
    'with the angle (from the tie reaction), consistent with the energy balance. '
    "Coupling 'matching': at each position the rotor-side surface edges are tied to "
    'the stator edges they lie on (a permutation of the edge dofs with orientation signs; quadratic elements: also the '
    'surface faces, by a 2 x 2 map of their two dofs; in a periodic / antiperiodic sector about the same axis, linear '
    'or quadratic: wrapped with its sign): the rotor stiffness is assembled once, a linear model keeps '
    'one factorisation per distinct position (cache_factors; period / gcd(segments per step, period) positions, the '
    'period N, N_s or 2 N_s for a full model, a periodic or an antiperiodic sector of N_s segments), a saturating one '
    'refactorises per Newton iteration as without. Rotor eddy currents are computed in the rotor frame (Lagrangian: J '
    '= -sigma dA/dt on the turning mesh, no v x B term); its magnets, windings and conductors turn with it; its '
    'element '
    'fields, probes and Lorentz density are shown at the drawn position in rotor axes (Lorentz totals of rotor bodies '
    'are turned to the lab). Every element touching the sliding surface must be air (sigma 0, mu_r 1). Results: angle '
    '[deg], speed [rpm], torque [N m] about +axis (matching: Maxwell stress on the surface faces, the mean of both '
    'sides; interpolated: see above) and '
    'power [W] (the field\'s work rate on the rotor from the tie reaction, about torque x speed; it is the '
    'mechanical_power / _energy share of the energy balance); back-EMF in the coil voltages. Coils: a stator coil '
    'whose hole holds the rotor and rotor coils are supported (their drive field is moved off the other side by a '
    'gradient), a winding on both sides is refused. An external circuit (either motion) steps with the field '
    'over whole time_steps, each ending on a mesh position (a dynamic rotor: every trial position solves field and '
    'circuit together from the state before the step): linear, diode and transistor netlists run as they are; '
    'PULSE / PWM / PWL corners, a SIN delay and time-controlled switches must fall on multiples of time_step and a '
    'voltage-controlled switch may not cross its threshold inside a step (refused; with model_check '
    "'warning' each takes effect at the step end, up to one time_step off); adaptive_time_step is refused, and a step "
    'whose Newton iteration fails stops the run (it is not shortened); at a prescribed 0 rpm none of this applies. A '
    'rotor that turns less than one segment per time_step moves in jumps, its back-EMF comes as pulses of one step: '
    'their time integral is right, diodes and voltage-controlled switches see the pulse. Refused: '
    'a second sliding interface, external fields, a bem_exterior, thin layers / impedance boundaries, a '
    'moving_conductor in the rotor, mirror planes containing the axis (only planes normal to it), infinite elements '
    'touching the rotor. Motion '
    "'dynamic': J d omega/dt = T_em - T_load(t, omega, theta) - b omega (backward Euler, the planar moving_band's "
    'conventions; J, b, T_load and T_em of the whole machine) from initial_angle and speed: the angle and speed are '
    'integrated continuously, the field\'s rotor stands on the mesh position nearest the angle (the field sees the '
    'angle quantised to 360 / segments deg, at most half a segment off; the remainder is carried), the torque is that '
    'of the field there; per step the trial positions are field solves (no step lock needed; one factor per distinct '
    'position with cache_factors). The result series then show the speed and angle; scalars '
    '<feature>_kinetic_energy, _friction_energy, _load_energy and _motion_dissipation (the field\'s work on the '
    'rotor less kinetic change, friction and load work: backward Euler\'s damping and the quantisation). Result '
    "'xy': x = step times [s], series torque [N m] (whole machine), angle [deg], speed [rpm]."
    + TRAVEL_DESCRIPTION +
    ' The field keeps standing on the mesh position nearest the angle: on a stop that is no multiple of 360 / segments '
    'deg it gives the torque of a rotor up to half a segment off the stop (a warning); with both stops only the '
    'positions between them are visited (fewer factors with cache_factors). Limited-angle actuators, rotary solenoids '
    'and relays: the working gap must stay a cylinder around the axis (a pole face that closes onto a fixed one needs '
    'a mesh of that gap that shrinks to zero: not available).')


def rotor_motion_values(ctx, values) -> dict:
    """add_sliding_interface / add_moving_conductor keywords of a dynamic rotor's Params (rotor_motion_params)."""
    return {'inertia': values['inertia'], 'damping': values['damping'],
            'load': load_torque_function(ctx.parameters, values['load_torque']),
            'max_iterations': values['motion_max_iterations']}


def mover_motion_values(ctx, values) -> dict:
    """add_moving_conductor keywords of a translation by its equation of motion (mover_motion_params)."""
    return {'direction': tuple(values[f'direction_{axis}'] for axis in 'xyz'), 'mass': values['mass'],
            'damping': values['linear_damping'],
            'load': load_torque_function(ctx.parameters, values['load_force'], LOAD_FORCE_NAMES),
            'max_iterations': values['motion_max_iterations'], 'position_tolerance': values['position_tolerance']}


def _apply_sliding(ctx, solver, feature_spec, values, selection):
    motion = {'motion': values['motion']}
    if values['motion'] == 'dynamic':
        motion.update(rotor_motion_values(ctx, values), **travel_keywords(feature_spec, values))
    return solver.add_sliding_interface(feature_spec.name, ctx.domain_mask(selection.entities), values['axis'],
                                        tuple(values[f'centre_{axis}'] for axis in 'xyz'), values['segments'],
                                        values['speed'], values['initial_angle'], bool(values['cache_factors']),
                                        coupling=values['coupling'], **motion)


def sliding_result(session, solver, sliding, feature_spec, options):
    """'xy' of either kind: x = step times [s], series torque [N m] / force [N] (whole machine), angle [deg] / position
    [m] and speed [rpm] / [m/s], with stops or a spring the stop's reaction contact_torque [N m] / contact_force [N];
    the latest step's scalars of the interface (sliding_scalar_suffixes)."""
    factor = float(solver.window_mirror_factor)
    scalars = solver.scalars()
    latest = {key: float(scalars.get(f'{sliding.name}_{key}', float('nan')))
              for key in sliding_scalar_suffixes(feature_spec)}
    place, load = sliding.place_name, sliding.load_name
    place_unit, speed_unit, load_unit = sliding.series_units
    result = {'kind': 'xy', 'x': list(sliding.times), 'x_label': 't', 'x_unit': 's', 'y_label': load,
              'series': {load: [factor * value for value in sliding.torques], place: list(sliding.angles),
                         'speed': list(sliding.speeds)},
              'series_units': {load: load_unit, place: place_unit, 'speed': speed_unit}, 'time': solver.time, **latest}
    if sliding.dynamic and sliding.mechanics.travel is not None:
        result['series'][sliding.contact_name] = list(sliding.contacts)
        result['series_units'][sliding.contact_name] = load_unit
    return result


def number_or_none(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def is_whole_step(value) -> bool:
    return abs(value - round(value)) <= _LOCK_TOLERANCE


def _validate_sliding(vctx, physics_spec, feature_spec, values):
    """Errors: a second sliding interface, the refused features, an external circuit that cannot step with the rotor
    (circuit_issues), a prescribed rotor that is not step-locked (literal values) or an initial angle off the mesh
    positions (both overridable), a dynamic rotor's load_torque, end stops and return spring (travel_issues; a warning
    for a stop off the mesh positions), mirror planes containing the axis, a moving_conductor sharing an object with
    the rotor."""
    path = feature_path(physics_spec, feature_spec)
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    issues = []
    issues.extend(partner_issues(physics_spec, feature_spec, path))
    dynamic = values.get('motion') == 'dynamic'
    if dynamic:
        issues.extend(load_torque_issues(vctx, path, values))
        issues.extend(travel_issues(path, feature_spec, values, False))
    segments, speed, angle = (number_or_none(values.get(name)) for name in ('segments', 'speed', 'initial_angle'))
    time_step = number_or_none(settings.get('time_step', 1e-4))
    issues.extend(circuit_issues(vctx, path, physics_spec, settings, dynamic, speed, time_step))
    if segments and segments >= 3:
        if (not dynamic and speed is not None and time_step is not None
                and not is_whole_step(speed * time_step * segments / 60.0)):
            issues.extend(build_refusal_issues(
                vctx.spec, path, f'the rotor turns {speed * time_step * segments / 60.0:.6g} segments per time step: '
                                 f'choose speed x time_step a multiple of {60.0 / segments:.6g} rpm s (step-locked '
                                 'positions)'))
        if angle is not None and not is_whole_step(angle * segments / 360.0):
            issues.extend(build_refusal_issues(vctx.spec, path, f'initial_angle must be a multiple of 360 / '
                                                                f'{int(segments)} = {360.0 / segments:.6g} deg'))
        stops = {name: number_or_none(values.get(name)) for name in ('lower_stop', 'upper_stop')} if dynamic else {}
        off = [name for name, stop in stops.items() if stop is not None and not is_whole_step(stop * segments / 360.0)]
        if off:
            issues.append(Issue('warning', path, f"{' and '.join(off)} between the rotor's mesh positions (multiples "
                                                 f'of 360 / {int(segments)} = {360.0 / segments:.6g} deg): the rotor '
                                                 'rests there with the torque of the nearest position, up to half a '
                                                 'segment off'))
    axis = values.get('axis', 'z')
    issues.extend(_mesh_issues(vctx, path, values, segments, axis))
    tilted = sorted(face for face in mirror_faces(vctx.spec, physics_spec.name) if face[0] != axis)
    if tilted:
        issues.append(Issue('error', path, f"the mirror plane(s) {', '.join(tilted)} contain the rotation axis "
                                           f"'{axis}': only mirror planes normal to the axis are compatible with a "
                                           'turning rotor'))
    issues.extend(shared_conductor_issues(vctx, physics_spec, feature_spec, path, 'rotor', 'turns'))
    return issues


def partner_issues(physics_spec, feature_spec, path) -> list:
    """Errors of either kind: a second sliding interface, the features the solver refuses beside one (_REFUSED)."""
    issues = []
    sliding = [feature for feature in physics_spec.features if feature.enabled and feature.type in SLIDING_FEATURES]
    if len(sliding) > 1 and sliding[0].name != feature_spec.name:
        issues.append(Issue('error', path, f"one sliding interface per physics ('{sliding[0].name}' exists)"))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _REFUSED:
            issues.append(Issue('error', path, f"{feature.type} '{feature.name}' cannot join a sliding interface: "
                                               f'{_REFUSED[feature.type]}'))
    return issues


def shared_conductor_issues(vctx, physics_spec, feature_spec, path, body, moves) -> list:
    """Errors of the moving_conductor features that share an object with the sliding feature's `body`."""
    issues, mine, moving = [], set(), []
    for feature, entities in enabled_feature_entities(vctx, physics_spec):
        selected = set(entities) - set(FACES_3D)
        if feature.name == feature_spec.name:
            mine = selected
        elif feature.type == 'moving_conductor':
            moving.append((feature, selected))
    for feature, selected in moving if mine else ():
        if mine & selected or 'all' in selected or 'all' in mine:
            issues.append(Issue('error', path, f"moving_conductor '{feature.name}' shares objects with the {body} (it "
                                               f'{moves} with the {body} already: drop the moving conductor there)'))
    return issues


def circuit_issues(vctx, path, physics_spec, settings, dynamic, speed, time_step, body='rotor',
                   moving_body='turning rotor') -> list:
    """An enabled external_circuit beside the rotor (or mover: the texts' body, moving_body; whole time_steps, each
    from one mesh position to another; the solver's refusals: SlidingInterface3D.whole_steps_reason): errors for
    adaptive steps, transmission lines too short for whole time_steps (their echoes between step ends only the run
    knows) and (overridable) source / time-controlled switch corners inside a time_step in the study's first
    _CORNER_STEPS steps; a warning for voltage-controlled switches, whose crossings only the run knows. None for a
    prescribed rotor at rest."""
    circuit = next((feature for feature in physics_spec.features
                    if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE), None)
    if circuit is None:
        return []
    if speed == 0.0 and not dynamic:
        return []
    reason = (f'the {body} moves by whole mesh positions, whose flux change in a shorter step is a larger voltage '
              'pulse at the coils' if dynamic else
              f'a shorter step ends between the mesh positions of the {moving_body}')
    issues = []
    if settings.get(ADAPTIVE_TIME_STEP_SETTING):
        issues.append(Issue('error', path, f"adaptive_time_step beside external_circuit '{circuit.name}': "
                                           f'{reason}; switch it off and choose time_step for the circuit'))
    params = circuit.params if isinstance(circuit.params, dict) else {}
    try:   # (without a netlist: the default one, no corners; one that does not parse is its own feature's error)
        coupled = FieldCircuit(with_numbers(params['netlist'], 'netlist', vctx.parameters),
                               f"external_circuit '{circuit.name}'", reported_elsewhere())
    except (KeyError, ValueError):
        return issues
    controlled = [element.name for element in coupled.netlist.elements
                  if element.kind == 'S' and element.source is None]
    if controlled:
        issues.append(Issue('warning', path, f"voltage-controlled switch(es) {', '.join(controlled)} of "
                                             f"'{circuit.name}': a crossing inside a time step stops the run beside "
                                             f"the {moving_body} (with model_check 'warning' the switch flips at the "
                                             'step end); a time-controlled switch or a diode avoids it'))
    limit = coupled.system.step_limit
    if (time_step is not None and time_step > limit * (1.0 + 1e-9)
            and vctx.study_type != PERIODIC_STEADY_STATE_STUDY):
        issues.append(Issue('error', path, f"'{circuit.name}' has a transmission line whose delay needs steps of at "
                                           f'most {limit:.4g} s, but beside the {moving_body} the circuit takes whole '
                                           f'time_steps only ({reason}): refine time_step, or replace the line by its '
                                           'lumped L = Z0 TD and C = TD / Z0'))
    duration = number_or_none(study_duration(vctx))
    if None in (duration, time_step) or not (duration > 0.0 and time_step > 0.0):
        return issues
    try:
        corners = coupled.breakpoints(0.0, min(duration, _CORNER_STEPS * time_step))
    except ValueError:   # more carrier periods than breakpoints takes: far below a time step, the run refuses
        return issues
    steps = corners / time_step
    inside = np.abs(steps - np.round(steps)) > _LOCK_TOLERANCE
    if inside.any():
        issues.extend(build_refusal_issues(
            vctx.spec, path, f"external_circuit '{circuit.name}' has {int(inside.sum())} source or switch corner(s) "
                             f'inside time steps (the first at t = {float(corners[inside][0]):.6g} s), but beside the '
                             f'{moving_body} the circuit takes whole time_steps only ({reason}): put the PULSE / PWM / '
                             'PWL corners and the SIN delay on multiples of time_step, or refine time_step'
                             + ('' if dynamic else ' and segments together')))
    return issues


def _mesh_issues(vctx, path, values, segments, axis) -> list:
    """Errors when the physics' mesh cannot hold a segment-periodic sliding surface: only swept tetrahedra with
    polar_segments N (model.swept_meshing) repeat under a turn (builtin Kuhn cubes flip their diagonals, gmsh and the
    free swept footprint have no equal segments), and then the axis must be its z axis through the window centre and
    the segments divide N. Whether the rotor's boundary lies on a ring stays the build's check (sliding3d). Coupling
    'interpolated' takes every mesh that follows a cylinder: only builtin cubes are refused here."""
    sizing = getattr(vctx.mesh, 'sizing', None)
    if sizing is None:   # no estimate (its own error) or no element mesh
        return []
    if values.get('coupling') == 'interpolated':
        if sizing.mesher == 'builtin' and not sizing.sweep_axis:
            return [Issue('error', path, 'builtin tetrahedra are cut cubes, whose staircase is no cylinder to slide '
                                         "on: use mesher 'gmsh' or sweep_axis 'z' and draw the rotor as a cylinder "
                                         'about the axis, through the window')]
        return []
    mesh_segments = int(getattr(sizing, 'polar_segments', 0) or 0)
    if not mesh_segments:
        return [Issue('error', path, "the sliding surface must repeat under a turn by one segment, which only a "
                                     "'tetrahedra' mesh with sweep_axis 'z' and polar_segments builds (builtin cubes, "
                                     'gmsh and free swept triangles do not): set polar_segments on this physics\' mesh '
                                     '(a multiple of segments) and draw the rotor as a z cylinder centred on the '
                                     "window, or set coupling 'interpolated'")]
    issues = []
    if axis != 'z':
        issues.append(Issue('error', path, f"axis '{axis}': the polar mesh turns about z (polar_segments); use axis "
                                           "'z'"))
    if segments and segments >= 3 and mesh_segments % int(round(segments)):
        issues.append(Issue('error', path, f'segments {int(round(segments))} must divide the mesh\'s polar_segments '
                                           f'{mesh_segments} (the surface repeats every 360 / {mesh_segments} deg)'))
    centre = tuple(float(value) for value in sizing.polar_centre)
    for index, name in enumerate(('centre_x', 'centre_y')):
        value = number_or_none(values.get(name))
        if value is not None and abs(value - centre[index]) > _CENTRE_RTOL * max(centre):
            issues.append(Issue('error', path, f'{name} = {value:.6g} m is off the polar mesh axis: the window '
                                               f'centre ({centre[0]:.6g}, {centre[1]:.6g}) m'))
    return issues


def travel_period(context, params) -> float | None:
    """Period L [m] of a linear_sliding_interface's literal direction: the domain's size there (context: anything with
    .spec and .parameters), None when it does not resolve."""
    window = spec_window(context)
    axis = 'xyz'.find(str(params.get('direction', 'x')))
    if window is None or len(window) != 6 or axis < 0:
        return None
    length = window[3 + axis] - window[axis]
    return length if length > 0.0 else None


def sliding_positions(physics_spec, context) -> tuple:
    """(enabled sliding feature of either kind or None, distinct rotor / mover positions a run visits, cache_factors):
    the positions of the full model's period N (a sector has fewer: an upper figure; a linear one beside an
    antiperiodic condition 2 N) at the literal speed and time_step, all of them when not literal, off the step lock or
    for a dynamic rotor (literal end stops: at most the positions between them). context: travel_period's."""
    feature = next((feature for feature in physics_spec.features
                    if feature.enabled and feature.type in SLIDING_FEATURES), None)
    if feature is None:
        return None, 0, False
    params = feature.params if isinstance(feature.params, dict) else {}
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    segments = number_or_none(params.get('segments', 24)) or 24
    segments = max(int(segments), 3)
    speed, time_step = number_or_none(params.get('speed', 0.0)), number_or_none(settings.get('time_step', 1e-4))
    period, turn, rate = segments, 360.0, 60.0   # positions, the extent of N of them [deg; m], speed x time per N
    if feature.type == LINEAR_SLIDING_FEATURE:
        turn = rate = travel_period(context, params)
        if any(item.enabled and item.type == PERIODIC_FEATURE and isinstance(item.params, dict)
               and item.params.get('periodicity') == 'antiperiodic' for item in physics_spec.features):
            period = 2 * segments
        if turn is None:
            return feature, period, bool(params.get('cache_factors', True))
    distinct = period
    if speed is not None and time_step is not None and params.get('motion', 'prescribed') != 'dynamic':
        per_step = speed * time_step * segments / rate
        if is_whole_step(per_step):   # (off the step lock, overridden: any position)
            distinct = period // math.gcd(abs(int(round(per_step))) % period, period)
    elif params.get('motion') == 'dynamic' and has_travel(feature):
        lower, upper = number_or_none(params.get('lower_stop')), number_or_none(params.get('upper_stop'))
        if lower is not None and upper is not None and lower < upper:
            first, last = positions_between(lower, upper, turn / segments)
            distinct = min(period, last - first + 1)
    return feature, distinct, bool(params.get('cache_factors', True))


def whole_circuit_steps(feature) -> bool:
    """Whether an external circuit beside this sliding feature (None: none) takes whole time_steps only (no
    landing or adaptive sub-steps): a dynamic rotor, or a prescribed one that turns (not a literal 0 rpm)."""
    if feature is None:
        return False
    params = feature.params if isinstance(feature.params, dict) else {}
    return params.get('motion') == 'dynamic' or params.get('speed', 0.0) != 0.0


def sliding_scalar_suffixes(feature) -> tuple:
    """Scalar suffixes of an enabled sliding feature of either kind (+ the rotor energies when dynamic, + those of its
    end stops and return spring)."""
    params = feature.params if isinstance(feature.params, dict) else {}
    linear = feature.type == LINEAR_SLIDING_FEATURE
    suffixes = LINEAR_SLIDING_SCALAR_SUFFIXES if linear else SLIDING_SCALAR_SUFFIXES
    if params.get('motion') != 'dynamic':
        return suffixes
    travel = tuple(name for name in travel_scalar_names(feature, linear) if name not in ROTOR_ENERGY_SUFFIXES)
    return suffixes + ROTOR_ENERGY_SUFFIXES + travel


SLIDING_FEATURE_TYPE = FeatureType(
    SLIDING_FEATURE, 'Sliding interface (rotor)', 'domain_condition', 'domain', result_kind='xy',
    params=(Param('axis', 'choice', 'z', label='Axis', choices=('x', 'y', 'z'),
                  help='Rotation axis (right-handed spin about +axis), parallel to a window axis.',
                  tip='Axis the rotor turns about.'),
            *(Param(f'centre_{axis}', 'float', 0.0, label=f'Axis point {axis}', unit='m',
                    help='A point on the rotation axis.', tip=f'{axis} of a point on the rotation axis.')
              for axis in 'xyz'),
            Param('coupling', 'choice', 'matching', label='Coupling', choices=('matching', 'interpolated'),
                  choice_labels=(('matching', 'Matching mesh (equal segments)'),
                                 ('interpolated', 'Interpolated (any mesh of a cylinder)')),
                  help="'matching': the sliding surface is meshed in `segments` equal angular segments "
                       "(polar_segments), edges are tied one to one; 'interpolated': any "
                       'mesh whose surface is a cylinder about the axis (gmsh, free swept, loaded; graded or skewed), '
                       "the rotor's edges take the line integrals of the stator's tangential A (exact, gradients to "
                       'gradients; quadratic elements: the first moments along edges and the means over faces too). '
                       'Both: linear or quadratic elements.',
                  tip='How the turning part is joined to the fixed one.\n\nMatching needs an air gap meshed in equal '
                      'segments and is the more accurate. Interpolated works with any mesh that follows the round '
                      'surface between them; keep the elements there fine and even.'),
            Param('segments', 'int', 24, label='Segments', unit='1', min=3,
                  help='Equal angular segments per full turn the sliding surface is meshed with (its face pattern '
                       'repeats under a turn by 360 / segments deg); the rotor stands on these positions only. Must '
                       "divide the mesh's polar_segments. Coupling 'interpolated': the rotor positions per turn, free "
                       'of the mesh (prescribed: 60 / (speed x time_step) or a multiple; dynamic: the resolution of '
                       'the angle the field sees). With cache_factors every visited position keeps a factor.',
                  tip='How many equal angular segments the air-gap mesh has around the full circle.\n\nWith the '
                      'interpolated coupling: how many positions the rotor can take per turn; choose it freely, for '
                      'example as the number of time steps per turn.'),
            Param('motion', 'choice', 'prescribed', label='Motion', choices=('prescribed', 'dynamic'),
                  choice_labels=(('prescribed', 'Prescribed speed'), ('dynamic', 'Equation of motion (inertia, load)')),
                  help="'prescribed': theta = initial_angle + speed t (step-locked); 'dynamic': J d omega/dt = T_em - "
                       'T_load - b omega from initial_angle and speed, the field on the mesh position nearest the '
                       'angle each step.',
                  tip='Whether the rotor turns at a set speed or is driven by the magnetic torque against its inertia '
                      'and load.'),
            Param('speed', 'float', 0.0, label='Speed', unit='rpm',
                  help='Prescribed rotation speed (dynamic: the initial speed); prescribed: speed x time_step must be '
                       'a multiple of 60 / segments rpm s; beside an external_circuit the source corners must fall on '
                       'whole time steps (either motion).',
                  tip='Rotor speed in revolutions per minute (its starting speed when it moves by its equation of '
                      'motion).'),
            *rotor_motion_params(DYNAMIC_ONLY, 'Trial mesh positions per step (each one field solve) before the run '
                                           'stops (error).'),
            *travel_params(False, three_d=True),
            Param('initial_angle', 'float', 0.0, label='Initial angle', unit='deg',
                  help='Rotor angle at t = 0 from the drawn position (a multiple of 360 / segments deg).',
                  tip='Starting angle of the rotor.'),
            Param('cache_factors', 'bool', True, label='Keep a factor per position',
                  help='Linear models on a host solver: keep one factorisation per distinct rotor position (no '
                       'refactorisation after the first turn; memory = positions x one factor, see the memory '
                       'estimate). Off: refactorise every step (one factor in memory).',
                  tip='Faster runs over many turns at the cost of memory.')),
    summary='Turns a rotor of any shape at a prescribed speed or by its equation of motion (with end stops and a '
            'return spring) and reports its angle, speed, torque and power.',
    description=_DESCRIPTION, apply=_apply_sliding, result=sliding_result, validate=_validate_sliding,
    grids=(TETRAHEDRON_MESH,))
