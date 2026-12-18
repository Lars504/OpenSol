"""Self-test of the force_calculation feature (model.definition_force over physics/potential/forces.py): the
parallel-plate pull F = eps0 W V^2 / (2 d^2) per unit depth on tensor and triangle meshes and under a mirror plane;
specs built fresh, no physics imports. Registered by definition.register."""
from ...core.constants import EPS0, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import with_exact_cg, worst_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

ELECTROSTATICS_TYPE_NAME = 'electrostatics'   # = definition.ELECTROSTATICS_TYPE_NAME (definition imports this module)
# electrostatics_force_plates: plates spanning the window width W (insulated x faces: the field in the gap is uniform,
# no fringing), bottom terminal 0 V on y 0..a, top terminal V on y H - a..H, every edge on a cell edge (the held cell
# faces bound the gap d = H - 2 a exactly); the top plate's force from the stress of the gap cells / elements beside it,
# F_y = -eps0 W V^2 / (2 d^2), torque about (W / 2, 0) zero. 'half': the left half (W / 2) with a symmetry feature on
# x_lo: the body reaches the mirror plane and joins its image (force x 2, torques cancel about the origin).
_CELL = 1e-6                       # m (tensor cells and triangle elements)
_WIDTH = 8e-6                      # W
_PLATE = 2e-6                      # a
_GAP = 6e-6                        # d
_VOLTAGE = 10.0                    # V
_TOLERANCE = 1e-5                  # relative; float32 field storage, float64 CG to 1e-12 (tensor), direct (triangles)
_FORCE = -EPS0 * _WIDTH * _VOLTAGE ** 2 / (2.0 * _GAP ** 2)   # N/m, along y (toward the bottom plate)
_RUNS = ('tensor', 'triangles', 'half')


def _plates_spec(run):
    half = run == 'half'
    width = 0.5 * _WIDTH if half else _WIDTH
    height = 2.0 * _PLATE + _GAP
    features = [FeatureSpec('bottom', 'terminal', ['bottom'], {'voltage': 0.0}),
                FeatureSpec('top', 'terminal', ['top'], {'voltage': _VOLTAGE}),
                FeatureSpec('pull', 'force_calculation', ['top'],
                            {'reference_x': 0.0 if half else 0.5 * _WIDTH, 'reference_y': 0.0})]
    if half:
        features.append(FeatureSpec('mirror', 'symmetry', ['x_lo'], {}))
    mesh = (MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL) if run == 'triangles'
            else MeshSpec(mode='uniform', dx=_CELL))
    spec = ModelSpec(
        title=f'Self-test: parallel-plate force ({run})',
        domain=DomainSpec(size_x=width, size_y=height),
        geometry=[GeometrySpec('bottom', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': width, 'y1': _PLATE}),
                  GeometrySpec('top', 'rectangle', {'x0': 0.0, 'y0': height - _PLATE, 'x1': width, 'y1': height})],
        physics=[PhysicsSpec('electrostatics', ELECTROSTATICS_TYPE_NAME, features=features)],
        meshes=[mesh],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec(name, f'electrostatics_pull_{name}', [], 'expression')
                        for name in ('force_x', 'force_y', 'torque_z')])
    return spec if run == 'triangles' else with_exact_cg(spec)


def _check_plates(results_by_name):
    """force_y against the closed form, force_x and torque_z (about the plate centre line, x the plate width) against
    0; error = the largest relative deviation."""
    errors, details = {}, {}
    for run in _RUNS:
        derived = results_by_name[run].summary()['derived']
        force_x, force_y, torque = (float(derived[name]) for name in ('force_x', 'force_y', 'torque_z'))
        errors[f'{run}_force_y'] = abs(force_y / _FORCE - 1.0)
        errors[f'{run}_force_x'] = abs(force_x / _FORCE)
        errors[f'{run}_torque_z'] = abs(torque / (_FORCE * _WIDTH))
        details[run] = {'force_x': force_x, 'force_y': force_y, 'torque_z': torque, 'expected_force_y': _FORCE}
    return worst_result(errors, _TOLERANCE, **details)


FORCE_SELFTEST_CASES = (
    SelfTestCase(
        name='electrostatics_force_plates', label='Electrostatics: force on a capacitor plate',
        description=('force_calculation on the top plate of a parallel-plate capacitor: terminals 0 V / '
                     f'{_VOLTAGE:g} V spanning the whole {_WIDTH * 1e6:g} um window width (insulated x faces: a '
                     f'uniform gap field, no fringing), plates {_PLATE * 1e6:g} um thick, gap {_GAP * 1e6:g} um, '
                     f'{_CELL * 1e6:g} um tensor cells (float64 CG to 1e-12) and triangles (uniform P2), cpu backend; '
                     'a third run is the left half with a symmetry feature on x_lo (the body joins its image). '
                     'Reference F_y = -eps0 W V^2 / (2 d^2) per unit depth (the stress of the uniform gap field on '
                     'the plate face, exact on both meshes: E is linear in the gap), force_x 0, torque_z 0 about the '
                     'plate centre line (the half: about the mirror plane). error = the largest relative deviation '
                     f'(force_x / F_y, torque_z / (F_y W)), tolerance {_TOLERANCE:g}.'),
        specs=lambda: {run: _plates_spec(run) for run in _RUNS},
        check=_check_plates),
)
