"""Self-test heat_moving_source: the heat of a beam at the surface and over a depth, over an edge, on a mirror plane and
along a table of places, on the three mesh kinds (the example laser_welding_sheet has the temperatures, a beam through a
2D sheet on rectangular cells and melting). Cpu backend, registered by definition.register."""
import math

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

PHYSICS_NAME = 'heat'
MM = 1e-3
HEAT_CAPACITY = 4e6        # J/(m^3 K)
CELL = 0.5 * MM
START = 300.0              # K
DEPTH = 0.5 * MM           # a quarter of the 2D thickness
DURATION = 1.0             # s
RADIUS, SPEED, OUTSIDE = 1.0 * MM, 10.0 * MM, 4.0 * MM   # the 2D spot starts 4 radii beside the body
POWER_2D, POWER_3D = 1e4, 100.0                          # W/m, W
PATH = [[0.0, 3.0 * MM, 0.0, 0.0], [0.4, 5.0 * MM, 0.0, 0.0], [1.0, 5.0 * MM, 2.0 * MM, 0.0]]
OFF = [[0.1, 0.3]]
HEAT_TOLERANCE = 1e-4      # the samples of the spot on rectangular cells while it crosses the edge
STORED_TOLERANCE = 1e-6    # float32 temperatures
PLACE_TOLERANCE = 3e-3     # one sample per element of x


def _spec(kind, beam, steps, depth=0.0):
    """A body that hardly conducts, so the heat stays where the beam put it."""
    flat = kind != TETRAHEDRON_MESH and 'path' not in beam
    energy = f'{HEAT_CAPACITY!r}*({PHYSICS_NAME}_T - {START!r})'
    settings = {'time_mode': 'transient', 'time_step': DURATION / steps, 'T0': START}
    features = [FeatureSpec('beam', 'moving_heat_source', ['all'], {
        'power': POWER_2D if flat else POWER_3D, 'absorption_depth': depth, **beam})]
    if not flat:
        features.append(FeatureSpec('plane', 'symmetry', ['y_lo'], {}))
    return ModelSpec(
        title=f'Self-test: heat of a moving beam ({kind})',
        domain=DomainSpec(size_x=10.0 * MM, size_y=2.0 * MM) if flat else
        DomainSpec(size_x=8.0 * MM, size_y=5.0 * MM, size_z=1.0 * MM),
        materials=[MaterialSpec('body', properties={'k': 1e-3, 'rho': 8000.0, 'cp': HEAT_CAPACITY / 8000.0},
                                selection=['all'])],
        physics=[PhysicsSpec(PHYSICS_NAME, 'heat', settings=settings, features=features)],
        meshes=[MeshSpec(name='mesh', kind=kind, mode='uniform', dx=CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': DURATION}),
        derived_values=[DerivedValueSpec('stored', energy, [], 'integral'),
                        DerivedValueSpec('moment', f'{energy}*x', [], 'integral')]
        + [DerivedValueSpec(name, f'{PHYSICS_NAME}_beam_{name}', [], 'expression')
           for name in ('absorbed_energy', 'missed_energy')])


def _specs():
    crossing = {'spot_radius': RADIUS, 'start_x': -OUTSIDE, 'speed_x': SPEED}
    table = {'spot_radius': 0.8 * MM, 'path': 'table', 'path_table': PATH, 'off_times': OFF}
    return {'one_step': _spec(TENSOR_MESH, crossing, 1), 'depth': _spec(TENSOR_MESH, crossing, 8, DEPTH),
            'triangles': _spec(TRIANGLE_MESH, crossing, 8), 'triangles_depth': _spec(TRIANGLE_MESH, crossing, 8, DEPTH),
            'table': _spec(TENSOR_MESH, table, 8), 'tetrahedra_table': _spec(TETRAHEDRON_MESH, table, 8)}


def _check(results_by_name) -> dict:
    checks = SubChecks()
    way = SPEED * DURATION - OUTSIDE    # the centre on the body; while it enters, half the heat of the spot misses
    flat = POWER_2D * way / SPEED
    flat_moment = POWER_2D / SPEED * (0.5 * way ** 2 + 0.125 * RADIUS ** 2)   # Gaussian: int x over x > 0
    # in the plane 0.1 s + 0.1 s of one beam, then 0.6 s of the beam and its image
    solid, solid_moment = POWER_3D * 1.4, POWER_3D * (0.1 * 3.25 + 0.1 * 4.75 + 1.2 * 5.0) * MM
    for name, results in results_by_name.items():
        derived = results.summary()['derived']
        given, heat, moment = ((POWER_2D * DURATION, flat, flat_moment) if 'table' not in name
                               else (solid, solid, solid_moment))
        kept = 1.0 - math.exp(-2.0 * MM / DEPTH) if 'depth' in name else 1.0
        checks.add_relative(f'{name}_absorbed', derived['absorbed_energy'], kept * heat, HEAT_TOLERANCE)
        checks.add_relative(f'{name}_given', derived['absorbed_energy'] + derived['missed_energy'], given,
                            STORED_TOLERANCE)
        checks.add_relative(f'{name}_stored', derived['stored'], derived['absorbed_energy'], STORED_TOLERANCE)
        checks.add_relative(f'{name}_place', derived['moment'], kept * moment, PLACE_TOLERANCE)
    return checks.result()


MOVING_SOURCE_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_moving_source', label='Heat: a beam that moves over a body',
        description=('Transient heat in a body that hardly conducts (cpu, about 100 cells in 2D, 320 in 3D). A Gaussian '
                     'spot comes from beside a 2D body and crosses its edge, in one step and in 8, at the surface and '
                     f'with an absorption depth of a quarter of the thickness, on rectangular cells and triangles: '
                     f'the heat is power x time on the body x (1 - exp(-4) over the depth) to {HEAT_TOLERANCE:g}, its '
                     f'mean place that of the path to {PLACE_TOLERANCE:g}. In 3D (cells, tetrahedra) a table of places '
                     'runs in a mirror plane, is off in between and then leaves the plane, which makes two beams of '
                     f'it. The heat stored equals the heat absorbed to {STORED_TOLERANCE:g}.'),
        specs=_specs, check=_check),
)
