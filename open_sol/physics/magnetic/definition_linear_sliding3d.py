"""The 'linear_sliding_interface' feature of magnetic_fields_transient_3d (solver: add_linear_sliding_interface,
linear_sliding3d): a mover of any shape that slides along a window axis at a prescribed speed or by its equation of
motion (names and conventions of the 2D linear_moving_band), tied to the stator per mover position across a sliding
surface that runs through one periodic length of the machine. Shares definition_sliding3d's result, circuit rules and
estimate figures. Imports no cupy at module level."""
import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...model.definition_helpers import build_refusal_issues
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_band_travel import (TRAVEL_DESCRIPTION, travel_issues, travel_keywords, travel_params)
from .definition_sliding3d import (DYNAMIC_ONLY, LINEAR_SLIDING_FEATURE, circuit_issues, is_whole_step, number_or_none,
                                   partner_issues, shared_conductor_issues, sliding_result, travel_period)
from .definition_transient import LOAD_FORCE_NAMES, load_torque_function, load_torque_issues
from .periodic import PERIODIC_FEATURE, validation_conditions

_CELL_RTOL = 1e-6   # x the mean cell: cells along the travel this equal repeat (the build checks to its tolerance)

_DESCRIPTION = (
    'Mover of any shape sliding rigidly along a window axis (linear motors, tubular machines, plungers and armatures '
    'that pass poles) at a prescribed speed or by its equation of motion, joined to the stator across the mesh faces '
    'between them (the sliding surface). The domain is one period of the machine along the travel: one '
    'periodic_condition, a translation (periodic or antiperiodic) between the two faces normal to the travel, is '
    'required; what leaves at one face enters at the other. Select everything that moves with the mover, including its '
    'air: a channel of one cross-section from one of these faces to the other (a slab under a flat air gap, a rod or a '
    'tube around the axis, a box). A mover shorter than the domain has air before and behind it inside the channel; '
    'its images stand one period further, so leave a few gap heights more than its length and travel. '
    "Coupling 'matching' (linear or quadratic elements): the travel is meshed with equal cells, `segments` or a "
    'multiple (builtin tetrahedra with an even size along the travel, or swept tetrahedra along their sweep axis z); '
    "any channel shape the mesh follows. Coupling 'interpolated': any mesh (gmsh, free or graded) whose sliding "
    'surface is one plane or one circular cylinder along the travel (whole, or a part cut by mirror planes); '
    '`segments` is then the number of mover positions per period. The ties, their exactness and the accuracy at a '
    'non-matching surface are those of sliding_interface. '
    'A prescribed mover is position-locked: speed x time_step and initial_position are multiples of period / segments '
    '(refused otherwise; with the solver setting model_check \'warning\' the field takes the nearest position). Motion '
    "'dynamic': m dv/dt = F_em - F_load(t, v, x) - b v (backward Euler; m, b, F_load and F_em of the whole machine: "
    'the domain with its mirror images and the cells of its periodic conditions); the position is integrated '
    'continuously, the field stands on the mesh position nearest it (at most half a segment off). '
    'Eddy currents in the mover are computed in its own frame (J = -sigma dA/dt on the moving mesh, no v x B term); '
    'its magnets, windings, saturating iron and conductors move with it; element fields and probes are shown at the '
    'drawn place. Every element touching the sliding surface must be air (sigma 0, mu_r 1). Results: position [m], '
    'speed [m/s], force [N] along the travel on the mover (matching: Maxwell stress on the surface, the mean of both '
    'sides; interpolated: derivative of the discrete energy) and power [W] (the field\'s work rate on the mover; its '
    'share of the energy balance). Coils: windings on either side, also a solenoid around the channel; an external '
    'circuit steps with the field over whole time_steps, as beside sliding_interface. A linear model keeps one '
    'factorisation per distinct position (cache_factors: at most `segments`, antiperiodic 2 x segments). Refused: a '
    'mover that ends inside the domain at fixed parts or a working gap that closes along the motion (a flat-faced '
    'plunger on its stop, a clapper armature), mirror planes normal to the travel, a second sliding interface, '
    'external fields, a bem_exterior, thin layers / impedance boundaries, a moving_conductor in the mover, infinite '
    'elements touching the mover, the machine outputs. Result \'xy\': x = step times [s], series force [N] (whole '
    'machine), position [m], speed [m/s].'
    + TRAVEL_DESCRIPTION +
    ' The field keeps standing on the mesh position nearest the mover: on a stop between two positions it gives the '
    'force up to half a segment off (a warning).')


def _apply_linear_sliding(ctx, solver, feature_spec, values, selection):
    motion = {'motion': values['motion']}
    if values['motion'] == 'dynamic':
        motion.update(mass=values['mass'], damping=values['damping'],
                      load=load_torque_function(ctx.parameters, values['load_force'], LOAD_FORCE_NAMES),
                      max_iterations=values['motion_max_iterations'], **travel_keywords(feature_spec, values))
    return solver.add_linear_sliding_interface(
        feature_spec.name, ctx.domain_mask(selection.entities), values['direction'], values['segments'],
        values['speed'], values['initial_position'], bool(values['cache_factors']), coupling=values['coupling'],
        **motion)


def _validate_linear_sliding(vctx, physics_spec, feature_spec, values):
    """Errors: a second sliding interface and the refused features (partner_issues), no translational periodic
    condition along the travel, an oblique one or a sector about another axis, mirror planes normal to the travel, a
    prescribed mover that is not position-locked or an initial position off the mesh positions (literal values, both
    overridable), a mesh without equal cells along the travel (_mesh_issues), an external circuit that cannot step with
    the mover (circuit_issues), a dynamic mover's load_force, stops and spring (a stop off the mesh positions warns), a
    moving_conductor sharing an object with the mover."""
    path = feature_path(physics_spec, feature_spec)
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    issues = partner_issues(physics_spec, feature_spec, path)
    direction = values.get('direction', 'x')
    dynamic = values.get('motion') == 'dynamic'
    if dynamic:
        issues.extend(load_torque_issues(vctx, path, values, 'load_force', LOAD_FORCE_NAMES))
        issues.extend(travel_issues(path, feature_spec, values, True))
    segments, speed, initial = (number_or_none(values.get(name)) for name in ('segments', 'speed', 'initial_position'))
    time_step = number_or_none(settings.get('time_step', 1e-4))
    issues.extend(circuit_issues(vctx, path, physics_spec, settings, dynamic, speed, time_step, 'mover',
                                 'sliding mover'))
    issues.extend(_periodic_issues(vctx, physics_spec, path, 'xyz'.find(direction)))
    period = travel_period(vctx, values)
    if segments and segments >= 3 and period is not None:
        pitch = period / segments
        if not dynamic and speed is not None and time_step is not None and not is_whole_step(speed * time_step / pitch):
            issues.extend(build_refusal_issues(
                vctx.spec, path, f'the mover travels {speed * time_step / pitch:.6g} segments per time step: choose '
                                 f'speed x time_step a multiple of period / segments = {pitch:.6g} m (locked '
                                 'positions)'))
        if initial is not None and not is_whole_step(initial / pitch):
            issues.extend(build_refusal_issues(vctx.spec, path, 'initial_position must be a multiple of period / '
                                                                f'segments = {pitch:.6g} m'))
        stops = {name: number_or_none(values.get(name)) for name in ('lower_stop', 'upper_stop')} if dynamic else {}
        off = [name for name, stop in stops.items() if stop is not None and not is_whole_step(stop / pitch)]
        if off:
            issues.append(Issue('warning', path, f"{' and '.join(off)} between the mover's mesh positions (multiples "
                                                 f'of {pitch:.6g} m): the mover rests there with the force of the '
                                                 'nearest position, up to half a segment off'))
    if values.get('coupling') != 'interpolated':
        issues.extend(_mesh_issues(vctx, path, segments, direction))
    across = sorted(face for face in mirror_faces(vctx.spec, physics_spec.name) if face[0] == direction)
    if across:
        issues.append(Issue('error', path, f"the mirror plane(s) {', '.join(across)} are normal to the travel "
                                           f"direction '{direction}': the image of the mover would slide the other "
                                           'way (only planes parallel to the travel are compatible)'))
    issues.extend(shared_conductor_issues(vctx, physics_spec, feature_spec, path, 'mover', 'moves'))
    return issues


def _periodic_issues(vctx, physics_spec, path, axis) -> list:
    """LinearSlidingInterface3D.sector's rules on the enabled periodic conditions that resolve (the others are reported
    by their own feature, and then a missing one is not claimed)."""
    ties = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == PERIODIC_FEATURE]
    conditions = validation_conditions(vctx, physics_spec)
    along, issues = [], []
    for condition in conditions:
        symmetry = condition.symmetry
        if symmetry.kind != 'translation':
            if symmetry.axis != axis:
                issues.append(Issue('error', path, f"periodic condition '{condition.name}' turns about another axis "
                                                   'than the travel direction'))
            continue
        if symmetry.shift[axis] != 0.0:
            along.append(condition.name)
            if any(value != 0.0 for index, value in enumerate(symmetry.shift) if index != axis):
                issues.append(Issue('error', path, f"periodic condition '{condition.name}' translates obliquely to the "
                                                   'travel direction'))
    if not along and len(conditions) == len(ties):
        faces = ' and '.join(f"{'xyz'[axis]}_{side}" for side in ('lo', 'hi'))
        issues.append(Issue('error', path, 'needs one periodic_condition, a translation (periodic or antiperiodic) '
                                           f'between {faces}: the domain is one period of the machine along the '
                                           'travel, what leaves at one face enters at the other (a single mover: air '
                                           'beside it)'))
    return issues


def _mesh_issues(vctx, path, segments, direction) -> list:
    """Errors when the physics' mesh has no equal cells along the travel for coupling 'matching': builtin tetrahedra by
    their node coordinates on that axis, swept ones by their layers (travel along z only), gmsh never. Whether the
    channel keeps its cross-section stays the build's check."""
    sizing = getattr(vctx.mesh, 'sizing', None)
    if sizing is None:   # no estimate (its own error) or no element mesh
        return []
    free = "or set coupling 'interpolated' (a flat or a round sliding surface)"
    if sizing.mesher == 'gmsh' and not sizing.sweep_axis or sizing.sweep_axis and direction != 'z':
        return [Issue('error', path, "coupling 'matching' needs equal cells along the travel, which gmsh and swept "
                                     "tetrahedra across their sweep axis do not have: use mesher 'builtin', a sweep "
                                     f'along the travel (z), {free}')]
    edges = np.asarray(sizing.layer_edges if sizing.sweep_axis else
                       sizing.axis_edges['xyz'.index(direction)] if len(sizing.axis_edges) == 3 else (),
                       dtype=np.float64)
    if edges.size < 2:
        return []
    widths = np.diff(edges)
    if float(np.ptp(widths)) > _CELL_RTOL * float(widths.mean()):
        return [Issue('error', path, f'the {widths.size} mesh cells along {direction} are {float(widths.min()):.4g} .. '
                                     f'{float(widths.max()):.4g} m long: the sliding surface needs equal ones (no '
                                     f'refinement along the travel, and a dx that puts the object faces across it on '
                                     f'equal cells), {free}')]
    if segments and widths.size % int(round(segments)):
        return [Issue('error', path, f'segments {int(round(segments))} must divide the {widths.size} mesh cells along '
                                     f'{direction}')]
    return []


LINEAR_SLIDING_FEATURE_TYPE = FeatureType(
    LINEAR_SLIDING_FEATURE, 'Linear sliding interface (mover)', 'domain_condition', 'domain', result_kind='xy',
    params=(Param('direction', 'choice', 'x', label='Direction of travel', choices=('x', 'y', 'z'),
                  help='Window axis the mover slides along (positive speed and force: +direction). A translational '
                       'periodic_condition between the two faces normal to it is required.',
                  tip='Axis the mover slides along.\n\nThe two sides of the domain at the ends of this axis need a '
                      'periodic condition.'),
            Param('coupling', 'choice', 'matching', label='Coupling', choices=('matching', 'interpolated'),
                  choice_labels=(('matching', 'Matching mesh (equal cells)'),
                                 ('interpolated', 'Interpolated (any mesh, flat or round surface)')),
                  help="'matching': the travel is meshed with equal cells (`segments` or a multiple), edges are tied "
                       "one to one, any channel shape; 'interpolated': any mesh whose sliding surface is one plane or "
                       "one circular cylinder along the travel, the mover's edges take the line integrals of the "
                       "stator's tangential A. Both: linear or quadratic elements.",
                  tip='How the moving part is joined to the fixed one.\n\nMatching needs equal cells along the travel '
                      'and is the more accurate. Interpolated works with any mesh when the surface between them is '
                      'flat or round; keep the elements there fine and even.'),
            Param('segments', 'int', 24, label='Segments', unit='1', min=3,
                  help='Equal lengths the domain is divided into along the travel; the mover stands on multiples of '
                       "period / segments only. Coupling 'matching': must divide the mesh cells along the travel. "
                       "'interpolated': free of the mesh (prescribed: period / (speed x time_step) or a multiple). "
                       'With cache_factors every visited position keeps a factor.',
                  tip='How many positions the mover can take over the length of the domain.\n\nWith the matching '
                      'coupling the mesh needs this many equal cells along the travel, or a multiple.'),
            Param('motion', 'choice', 'prescribed', label='Motion', choices=('prescribed', 'dynamic'),
                  choice_labels=(('prescribed', 'Prescribed speed'), ('dynamic', 'Equation of motion (mass, load)')),
                  help="'prescribed': x = initial_position + speed t (locked to the positions); 'dynamic': m dv/dt = "
                       'F_em - F_load - b v from initial_position and speed, the field on the mesh position nearest '
                       'the mover each step.',
                  tip='Whether the mover slides at a set speed or is driven by the magnetic force against its mass '
                      'and load.'),
            Param('speed', 'float', 0.0, label='Speed', unit='m/s',
                  help='Prescribed mover speed (dynamic: the initial speed), along +direction > 0; prescribed: speed '
                       'x time_step must be a multiple of period / segments.',
                  tip='Speed of the mover (its starting speed when it moves by its equation of motion).'),
            Param('mass', 'float', 1.0, label='Mover mass', unit='kg', min=0.0, min_exclusive=True,
                  visible_if=DYNAMIC_ONLY,
                  help='Mass m of the mover and what moves with it, of the whole machine (with its mirror images and '
                       'the cells of its periodic conditions).',
                  tip='Mass of everything that slides with the mover.'),
            Param('damping', 'float', 0.0, label='Viscous damping', unit='N s/m', min=0.0, visible_if=DYNAMIC_ONLY,
                  help='b of the friction force b v, whole machine.', tip='Friction force per unit speed; 0 for none.'),
            Param('load_force', 'str', '0', parameter_text='expression', label='Load force', unit='N',
                  visible_if=DYNAMIC_ONLY,
                  help='Expression of the parameters, t [s], v [m/s] and x [m] (the position); > 0 opposes motion '
                       'along +direction, e.g. 5 + 2 * v; whole machine.',
                  tip='Force the load takes from the mover; may depend on time t, speed v and position x.'),
            Param('motion_max_iterations', 'int', 20, label='Motion iteration limit', unit='1', min=1,
                  visible_if=DYNAMIC_ONLY,
                  help='Trial mesh positions per step (each one field solve) before the run stops (error).',
                  tip='Most field solves per step for the mover position before the run stops.'),
            *travel_params(True, three_d=True),
            Param('initial_position', 'float', 0.0, label='Initial position', unit='m',
                  help='Displacement of the mover at t = 0 from its drawn place along +direction (a multiple of period '
                       '/ segments).',
                  tip='Starting shift of the mover from where it is drawn.'),
            Param('cache_factors', 'bool', True, label='Keep a factor per position',
                  help='Linear models on a host solver: keep one factorisation per distinct mover position (memory = '
                       'positions x one factor, see the memory estimate). Off: refactorise every step (one factor in '
                       'memory).',
                  tip='Faster runs over many periods at the cost of memory.')),
    summary='Slides a mover of any shape along a straight channel at a set speed, or lets the magnetic force drive it '
            'against its mass and load, and reports its position, speed, force and power.',
    description=_DESCRIPTION, apply=_apply_linear_sliding, result=sliding_result, validate=_validate_linear_sliding,
    grids=(TETRAHEDRON_MESH,))
