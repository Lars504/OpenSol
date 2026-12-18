"""The 'sliding_interface' feature of magnetic_fields_transient_3d (solver: add_sliding_interface, sliding3d): a rotor
turning at a prescribed speed, tied to the stator per step-locked position across a structured sliding surface.
Params, apply, table result, validation and the estimate figures (definition_transient3d adds them). Imports no cupy
at module level."""
import math

from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.mirror import mirror_faces
from ...model.definition_helpers import enabled_feature_entities
from ...model.schema import FeatureType, Issue, Param, feature_path

SLIDING_FEATURE = 'sliding_interface'
SLIDING_RESULT_COLUMNS = ('angle', 'speed', 'torque', 'power')
_SLIDING_UNITS = ('deg', 'rpm', 'N m', 'W')
SLIDING_SCALAR_SUFFIXES = SLIDING_RESULT_COLUMNS
# features the solver refuses beside a sliding interface (their reason in the issue)
_REFUSED = {'external_circuit': 'its sub-steps land between the step-locked rotor positions',
            'external_field': 'its lift holds the outer faces in the lab frame',
            'thin_layer': 'one dof split per model (not combined)',
            'impedance_boundary': 'one dof split per model (not combined)'}
_LOCK_TOLERANCE = 1e-6   # = sliding3d.STEP_LOCK_TOLERANCE

_DESCRIPTION = (
    'Rotor of any shape (the selected objects, with an air layer around them) turning rigidly about the axis through '
    'the centre at a prescribed speed, joined to the stator across the mesh faces between them (the sliding surface). '
    'Both sides of the surface must be meshed with `segments` equal angular segments (its face pattern repeats under '
    'a turn by 360 / segments deg; e.g. a structured ring of prisms) and the rotor is step-locked: it turns a whole '
    'number of segments per time step (speed x time_step a multiple of 60 / segments rpm s, initial_angle a multiple '
    'of 360 / segments deg; every step a whole time_step). At each position the rotor-side surface edges are tied to '
    'the stator edges they lie on (a permutation of the edge dofs with orientation signs; a periodic / antiperiodic '
    'sector about the same axis wraps them with its sign): the rotor stiffness is assembled once, a linear model keeps '
    'one factorisation per distinct position (cache_factors; period / gcd(segments per step, period) positions, the '
    'period N, N_s or 2 N_s for a full model, a periodic or an antiperiodic sector of N_s segments), a saturating one '
    'refactorises per Newton iteration as without. Rotor eddy currents are computed in the rotor frame (Lagrangian: J '
    '= -sigma dA/dt on the turning mesh, no v x B term); its magnets, windings and conductors turn with it; its '
    'element '
    'fields, probes and Lorentz density are shown at the drawn position in rotor axes (Lorentz totals of rotor bodies '
    'are turned to the lab). Every element touching the sliding surface must be air (sigma 0, mu_r 1). Results: angle '
    '[deg], speed [rpm], torque [N m] about +axis (Maxwell stress on the surface faces, the mean of both sides) and '
    'power [W] (the field\'s work rate on the rotor from the tie reaction, about torque x speed; it is the '
    'mechanical_power / _energy share of the energy balance); back-EMF in the coil voltages. Coils: a stator coil '
    'whose hole holds the rotor and rotor coils are supported (their drive field is moved off the other side by a '
    'gradient), a winding on both sides is refused. Refused: discretization quadratic, a second sliding interface, an '
    'external circuit, external fields, thin layers / impedance boundaries, a moving_conductor in the rotor, mirror '
    'planes containing the axis (only planes normal to it), infinite elements touching the rotor. Prescribed speed '
    'only (no equation of motion).')


def _apply_sliding(ctx, solver, feature_spec, values, selection):
    return solver.add_sliding_interface(feature_spec.name, ctx.domain_mask(selection.entities), values['axis'],
                                        tuple(values[f'centre_{axis}'] for axis in 'xyz'), values['segments'],
                                        values['speed'], values['initial_angle'], bool(values['cache_factors']))


def _sliding_result(session, solver, sliding, feature_spec, options):
    """One table row [feature, angle, speed, torque, power] at the latest step (the scalars of the interface)."""
    scalars = solver.scalars()
    row = tuple(float(scalars.get(f'{sliding.name}_{column}', float('nan'))) for column in SLIDING_RESULT_COLUMNS)
    return {'kind': 'table', 'columns': ['feature', *SLIDING_RESULT_COLUMNS], 'units': ['', *_SLIDING_UNITS],
            'rows': [[sliding.name, *row]], 'time': solver.time, **dict(zip(SLIDING_RESULT_COLUMNS, row))}


def _number(value):
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _whole(value) -> bool:
    return abs(value - round(value)) <= _LOCK_TOLERANCE


def _validate_sliding(vctx, physics_spec, feature_spec, values):
    """Errors: quadratic elements, a second sliding interface, the refused features, a rotor that is not step-locked
    (literal values), mirror planes containing the axis, a moving_conductor sharing an object with the rotor."""
    path = feature_path(physics_spec, feature_spec)
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    issues = []
    if settings.get('discretization', 'quadratic') != 'linear':
        issues.append(Issue('error', path, "a sliding interface needs discretization 'linear' (Nedelec degree 1: its "
                                           'ties identify edge dofs by +-1)'))
    sliding = [feature for feature in physics_spec.features if feature.enabled and feature.type == SLIDING_FEATURE]
    if len(sliding) > 1 and sliding[0].name != feature_spec.name:
        issues.append(Issue('error', path, f"one sliding interface per physics ('{sliding[0].name}' exists)"))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _REFUSED:
            issues.append(Issue('error', path, f"{feature.type} '{feature.name}' cannot join a sliding interface: "
                                               f'{_REFUSED[feature.type]}'))
    segments, speed, angle = (_number(values.get(name)) for name in ('segments', 'speed', 'initial_angle'))
    time_step = _number(settings.get('time_step', 1e-4))
    if segments and segments >= 3:
        if speed is not None and time_step is not None and not _whole(speed * time_step * segments / 60.0):
            issues.append(Issue('error', path, f'the rotor turns {speed * time_step * segments / 60.0:.6g} segments '
                                               f'per time step: choose speed x time_step a multiple of '
                                               f'{60.0 / segments:.6g} rpm s (step-locked positions)'))
        if angle is not None and not _whole(angle * segments / 360.0):
            issues.append(Issue('error', path, f'initial_angle must be a multiple of 360 / {int(segments)} = '
                                               f'{360.0 / segments:.6g} deg'))
    axis = values.get('axis', 'z')
    tilted = sorted(face for face in mirror_faces(vctx.spec, physics_spec.name) if face[0] != axis)
    if tilted:
        issues.append(Issue('error', path, f"the mirror plane(s) {', '.join(tilted)} contain the rotation axis "
                                           f"'{axis}': only mirror planes normal to the axis are compatible with a "
                                           'turning rotor'))
    mine, moving = set(), []
    for feature, entities in enabled_feature_entities(vctx, physics_spec):
        selected = set(entities) - set(FACES_3D)
        if feature.name == feature_spec.name:
            mine = selected
        elif feature.type == 'moving_conductor':
            moving.append((feature, selected))
    for feature, selected in moving if mine else ():
        if mine & selected or 'all' in selected or 'all' in mine:
            issues.append(Issue('error', path, f"moving_conductor '{feature.name}' shares objects with the rotor (it "
                                               'turns with the rotor already: drop the moving conductor there)'))
    return issues


def sliding_positions(physics_spec) -> tuple:
    """(enabled sliding feature or None, distinct rotor positions a run visits, cache_factors): the positions of the
    full model's period N (a sector has fewer: an upper figure) at the literal speed and time_step, N when not
    literal."""
    feature = next((feature for feature in physics_spec.features
                    if feature.enabled and feature.type == SLIDING_FEATURE), None)
    if feature is None:
        return None, 0, False
    params = feature.params if isinstance(feature.params, dict) else {}
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    segments = _number(params.get('segments', 24)) or 24
    segments = max(int(segments), 3)
    speed, time_step = _number(params.get('speed', 0.0)), _number(settings.get('time_step', 1e-4))
    distinct = segments
    if speed is not None and time_step is not None:
        per_step = abs(int(round(speed * time_step * segments / 60.0)))
        distinct = segments // math.gcd(per_step % segments, segments)
    return feature, distinct, bool(params.get('cache_factors', True))


SLIDING_FEATURE_TYPE = FeatureType(
    SLIDING_FEATURE, 'Sliding interface (rotor)', 'domain_condition', 'domain', result_kind='table',
    params=(Param('axis', 'choice', 'z', label='Axis', choices=('x', 'y', 'z'),
                  help='Rotation axis (right-handed spin about +axis), parallel to a window axis.',
                  tip='Axis the rotor turns about.'),
            *(Param(f'centre_{axis}', 'float', 0.0, label=f'Axis point {axis}', unit='m',
                    help='A point on the rotation axis.', tip=f'{axis} of a point on the rotation axis.')
              for axis in 'xyz'),
            Param('segments', 'int', 24, label='Segments', unit='1', min=3,
                  help='Equal angular segments per full turn the sliding surface is meshed with (its face pattern '
                       'repeats under a turn by 360 / segments deg); the rotor stands on these positions only.',
                  tip='How many equal angular segments the air-gap mesh has around the full circle.'),
            Param('speed', 'float', 0.0, label='Speed', unit='rpm',
                  help='Prescribed rotation speed; speed x time_step must be a multiple of 60 / segments rpm s.',
                  tip='Rotor speed in revolutions per minute.'),
            Param('initial_angle', 'float', 0.0, label='Initial angle', unit='deg',
                  help='Rotor angle at t = 0 from the drawn position (a multiple of 360 / segments deg).',
                  tip='Starting angle of the rotor.'),
            Param('cache_factors', 'bool', True, label='Keep a factor per position',
                  help='Linear models on a host solver: keep one factorisation per distinct rotor position (no '
                       'refactorisation after the first turn; memory = positions x one factor, see the memory '
                       'estimate). Off: refactorise every step (one factor in memory).',
                  tip='Faster runs over many turns at the cost of memory.')),
    summary='Turns a rotor of any shape at a prescribed speed and reports its angle, torque and power.',
    description=_DESCRIPTION, apply=_apply_sliding, result=_sliding_result, validate=_validate_sliding,
    grids=(TETRAHEDRON_MESH,))
