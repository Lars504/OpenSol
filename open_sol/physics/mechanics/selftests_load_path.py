"""Self-tests of the stability check of large deflections and of the load path beyond limit points (definition_shell
registers them): a thin straight strip in compression is accepted below and refused beyond its buckling load."""
import math

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'structure'
_YOUNGS, _RHO = (float32_value(value) for value in (70e9, 2700.0))


def _shell_spec(title, size, cells, thickness, features, study, settings=None, points=None):
    """A drawn sheet `size` (x, y) of a material without lateral contraction (one strip is a beam of the same EI)."""
    points = {'tip': (size[0], 0.5 * size[1])} if points is None else points
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=size[0], size_y=size[1]),
        geometry=[GeometrySpec(name, 'point', {'x': x, 'y': y}) for name, (x, y) in points.items()],
        materials=[MaterialSpec('base', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': 0.0, 'rho': _RHO},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'shell', settings={'thickness': thickness, 'large_deflection': True,
                                                          **(settings or {})}, features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=size[0] / cells)],
        solver_defaults=cpu_defaults(), study=study)


# ---- shell_buckled_refused: a strip of length L and thickness h, clamped at x = 0, free at x = L, under a compressive
# force per width N: it buckles at N_cr = pi^2 E h^3 / (48 L^2) (nu = 0). At h / L = 1e-3 the strain there is 2e-7, below
# the Newton tolerance, so the straight state converges in one iteration: the pivot signs of that iteration's tangent
# are those of the unloaded strip. The strip runs at half the critical force, the check raises the force to twice it.
_STRIP = (1.0, 0.25)
_STRIP_THICKNESS = 1e-3
_CRITICAL_FORCE = math.pi ** 2 * _YOUNGS * _STRIP_THICKNESS ** 3 / (48.0 * _STRIP[0] ** 2)


def _buckled_specs():
    features = [FeatureSpec('root', 'fixed', ['x_lo']),
                FeatureSpec('push', 'edge_load', ['x_hi'], {'f_x': -0.5 * _CRITICAL_FORCE, 'f_z': 0.0})]
    return {'strip': _shell_spec('compressed strip', _STRIP, 4, _STRIP_THICKNESS, features,
                                 StudySpec(type=STATIONARY_STUDY))}


def _check_buckled(results_by_name):
    checks = SubChecks()
    solver = results_by_name['strip'].session.physics[_PHYSICS]
    accepted = solver.work_counters()
    checks.add('converged in one iteration', accepted['newton_iterations'] == 1, accepted['newton_iterations'])
    edges = solver._edge_loads[0]
    pushed = [(edges[0], (lambda t: -1.5 * _CRITICAL_FORCE, lambda t: 0.0, lambda t: 0.0), False)]
    solver._edge_loads.extend(pushed)
    solver._dirty = True
    checks.add_raises('refused at twice the buckling load', lambda: solver._static_solve())
    checks.add('still one iteration', solver.work_counters()['newton_iterations'] == accepted['newton_iterations'] + 1)
    return checks.result()


LOAD_PATH_CASES = (
    SelfTestCase(
        name='shell_buckled_refused',
        label='Shell: a compressed strip beyond its buckling load is refused',
        description=('A clamped-free strip of thickness 1e-3 of its length, 4 cells long, large_deflection: straight at '
                     'half its Euler load pi^2 E h^3 / (48 L^2), refused as unstable at twice it, although Newton '
                     'converges there in one iteration. error = number of failed sub-checks, tolerance 0.'),
        specs=_buckled_specs, check=_check_buckled),
)
