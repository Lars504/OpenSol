"""Self-test heat_object_surfaces_3d: convection, heat_flux and radiation on the voxel surfaces of 3D tensor-mesh
objects (BuildContext.perimeter_weights: normal-weighted voxel faces) on a conducting object inside non-conducting
(k = 0) cells; registered by definition.register."""
import math

from ...core.constants import STEFAN_BOLTZMANN
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

HEAT_TYPE_NAME = 'heat'        # = definition.PHYSICS_TYPE_NAME (definition imports this module)
PHYSICS_NAME = 'heat'
CELL = 1e-5                    # m, uniform cubic cells
CELLS = 20                     # per axis: a 200 um cube
OBJECT_CONDUCTIVITY = 1e3      # W/(m K): Biot h L / k ~ 1e-3, the object nearly isothermal
TRANSFER = 1e4                 # W/(m^2 K)
AMBIENT_T = 300.0              # K, T_ext of convection, T_amb of radiation, T0
BOX_CELLS = (5, 15)            # box object cell span on every axis (on cell faces: voxel area exact)
SPHERE_RADIUS = 6.18 * CELL    # m, centred: lattice points off the surface
POWER_DENSITY = 5e9            # W/m^3: ~8-10 K rise of the convection runs
FLUX = 2e5                     # W/m^2 into the sphere of the flux run (T - T_ext = q / h = 20 K)
EMISSIVITY = 0.8
RADIATION_POWER_DENSITY = 3.3e8   # W/m^3: the radiating box near 600 K
BOX_TOLERANCE = 2e-3           # convection box: the mean T sits ~Bi / 3 of the rise above the surface cells
SPHERE_TOLERANCE = 0.03        # voxel sphere: the normal-weighted face area to a few %
FLUX_TOLERANCE = 1e-5          # flux + convection on the same faces: T = T_ext + q / h exactly (float32 T)
RADIATION_TOLERANCE = 1e-4     # of the rise T - T_amb (isothermal box, Newton to 1e-7)


def _spec(title, geometry, features, derived):
    """CELLS^3 cube of k = 0 cells (they keep T0) around a conducting object 'body', T0 = AMBIENT_T, cpu."""
    return with_exact_cg(ModelSpec(
        title=title,
        domain=DomainSpec(size_x=CELLS * CELL, size_y=CELLS * CELL, size_z=CELLS * CELL),
        geometry=[geometry],
        materials=[MaterialSpec('void', properties={'k': 0.0}, selection=['all']),
                   MaterialSpec('conductor', properties={'k': OBJECT_CONDUCTIVITY}, selection=['body'])],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_TYPE_NAME, settings={'T0': AMBIENT_T}, features=list(features))],
        mesh=MeshSpec(mode='uniform', dx=CELL),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=list(derived)))


def _box():
    low, high = (cells * CELL for cells in BOX_CELLS)
    return GeometrySpec('body', 'box', {'x0': low, 'y0': low, 'z0': low, 'x1': high, 'y1': high, 'z1': high})


def _sphere():
    centre = 0.5 * CELLS * CELL
    return GeometrySpec('body', 'sphere', {'cx': centre, 'cy': centre, 'cz': centre, 'r': SPHERE_RADIUS})


def _rise_values():
    return [DerivedValueSpec('mean_rise', f'T - {AMBIENT_T!r}', ['body'], 'mean'),
            DerivedValueSpec('power', 'Q_ext', ['body'], 'integral')]


def _runs():
    """'box_convection' / 'sphere_convection': Q in the object, convection on its surface; 'sphere_flux': heat_flux
    and convection on the sphere surface; 'box_radiation': Q in the box, radiation on its surface."""
    convection = FeatureSpec('cooling', 'convection', ['body'], {'h': TRANSFER, 'T_ext': AMBIENT_T})
    heating = FeatureSpec('source', 'heat_source', ['body'], {'Q': POWER_DENSITY})
    return {
        'box_convection': _spec('Self-test: 3D box cooled by convection on its object surface', _box(),
                                [heating, convection], _rise_values()),
        'sphere_convection': _spec('Self-test: 3D sphere cooled by convection on its object surface', _sphere(),
                                   [heating, convection], _rise_values()),
        'sphere_flux': _spec('Self-test: 3D sphere with heat flux and convection on its object surface', _sphere(),
                             [FeatureSpec('inflow', 'heat_flux', ['body'], {'flux': FLUX}), convection],
                             [DerivedValueSpec('largest_gap', f'abs(T - {AMBIENT_T + FLUX / TRANSFER!r})', ['body'],
                                               'max')]),
        'box_radiation': _spec('Self-test: 3D box cooled by radiation from its object surface', _box(),
                               [FeatureSpec('source', 'heat_source', ['body'], {'Q': RADIATION_POWER_DENSITY}),
                                FeatureSpec('glow', 'radiation', ['body'],
                                            {'emissivity': EMISSIVITY, 'T_amb': AMBIENT_T})],
                               [DerivedValueSpec('mean_rise', f'T - {AMBIENT_T!r}', ['body'], 'mean')]),
    }


def _derived(results, name):
    return float(results.summary()['derived'][name])   # float() reads 'nan'


def _check(results_by_name):
    """Per run |measured - expected| / expected rise over its tolerance; error = the largest ratio x the box
    convection tolerance (so the record's tolerance is BOX_TOLERANCE)."""
    side = (BOX_CELLS[1] - BOX_CELLS[0]) * CELL
    box_area = 6.0 * side * side
    sphere_area = 4.0 * math.pi * SPHERE_RADIUS ** 2
    records = {}
    box = results_by_name['box_convection']
    expected = _derived(box, 'power') / (TRANSFER * box_area)
    records['box_convection'] = (_derived(box, 'mean_rise'), expected, BOX_TOLERANCE)
    sphere = results_by_name['sphere_convection']
    expected = _derived(sphere, 'power') / (TRANSFER * sphere_area)   # the voxel volume's power over the true area
    records['sphere_convection'] = (_derived(sphere, 'mean_rise'), expected, SPHERE_TOLERANCE)
    gap = _derived(results_by_name['sphere_flux'], 'largest_gap')
    records['sphere_flux'] = (FLUX / TRANSFER + gap, FLUX / TRANSFER, FLUX_TOLERANCE)
    hot = (AMBIENT_T ** 4 + RADIATION_POWER_DENSITY * side ** 3 / (EMISSIVITY * STEFAN_BOLTZMANN * box_area)) ** 0.25
    records['box_radiation'] = (_derived(results_by_name['box_radiation'], 'mean_rise'), hot - AMBIENT_T,
                                RADIATION_TOLERANCE)
    errors = {name: abs(measured - expected) / abs(expected) for name, (measured, expected, _) in records.items()}
    ratios = [error / records[name][2] if math.isfinite(error) else math.inf for name, error in errors.items()]
    worst = max(ratios)
    return {'measured': records['sphere_convection'][0], 'expected': records['sphere_convection'][1],
            'error': worst * BOX_TOLERANCE, 'tolerance': BOX_TOLERANCE,
            'details': {'relative_errors': errors,
                        'tolerances': {name: record[2] for name, record in records.items()},
                        'measured_rise_K': {name: record[0] for name, record in records.items()},
                        'expected_rise_K': {name: record[1] for name, record in records.items()}}}


SURFACE_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_object_surfaces_3d', label='Heat 3D: convection, heat flux and radiation on object surfaces',
        description=(f'Stationary 3D heat on a {CELLS}^3 cube of {CELL * 1e6:g} um cells (cpu), k = 0 everywhere but '
                     f'the object (k = {OBJECT_CONDUCTIVITY:g} W/(m K), Biot ~1e-3), T0 = T_ext = {AMBIENT_T:g} K; '
                     'object surfaces are the voxel faces of the object, each weighted by |normal component| of a '
                     'smoothed gradient (box faces exact). Runs: box_convection (Q = '
                     f'{POWER_DENSITY:g} W/m^3, h = {TRANSFER:g}: mean rise vs P / (h A), tolerance '
                     f'{BOX_TOLERANCE:g}: the mean T lies ~Bi / 3 above the surface); sphere_convection (r = '
                     f'{SPHERE_RADIUS / CELL:g} cells: P of the voxel volume / (h 4 pi r^2), tolerance '
                     f'{SPHERE_TOLERANCE:g}: the voxel face area); sphere_flux (heat_flux {FLUX:g} W/m^2 and '
                     'convection on the same surface cells: T = T_ext + q / h exactly, tolerance '
                     f'{FLUX_TOLERANCE:g}); box_radiation (Q = {RADIATION_POWER_DENSITY:g}, eps = {EMISSIVITY:g}: '
                     'T = (T_amb^4 + Q V / (eps sigma A))^(1/4), tolerance '
                     f'{RADIATION_TOLERANCE:g} of the rise). error = the largest error / own tolerance x '
                     f'{BOX_TOLERANCE:g}.'),
        specs=_runs, check=_check),
)
