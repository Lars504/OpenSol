"""Self-tests of solid_currents_piezoresistive (coupling/definitions_piezoresistive.py) on the paths the 2D example
(examples/multiphysics/analytic_piezoresistive_silicon_bar.json: cubic pi on triangles, [100] / [110]) leaves out:
a uniformly stressed bar on tetrahedra (3 x 3 conductivity tensors, crystal turned 45 deg: [110] longitudinal and
[001] transverse) and the strain-based gauge factor on plane-stress triangles (longitudinal GF eps_xx, transverse GF
eps_yy). Uniform stress / strain and a diagonal Delta: R / R0 = 1 + Delta along the current exactly. Specs built fresh;
registered by definitions_piezoresistive."""
from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, float32_value
from ..model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, SolverDefaultsSpec, StudySpec)

PIEZORESISTIVE = 'solid_currents_piezoresistive'   # = definitions_piezoresistive type name (not imported)
_CURRENTS_TYPE = 'electric_currents'
_SIZE = (1e-3, 2.5e-4, 2.5e-4)   # m: bar along x
_CELL = 1.25e-4                  # m: 8 x 2 x 2 Kuhn cubes (3D) / 8 x 2 squares (2D)
_SIGMA = 12.5                    # S/m, float32-exact
_STRESS = 1e8                    # Pa traction along x on x_hi, float32-exact
_VOLTAGE = 1.0                   # V
_PI = (6.6e-11, -1.1e-11, 138.1e-11)   # p-type silicon pi_11, pi_12, pi_44 [1/Pa]
_ELASTIC = (1.25e11, 0.25)       # Pa, 1 (gauge-factor bar)
_GAUGE_FACTOR = 2.0
_TOLERANCE = 1e-5                # float32 slot, coefficients and solid outputs; the solves are exact


def _currents(name, faces, discretization='linear'):
    return PhysicsSpec(name, _CURRENTS_TYPE, settings={'discretization': discretization}, features=[
        FeatureSpec('drive', 'voltage', [faces[0]], {'voltage': _VOLTAGE}),
        FeatureSpec('ground', 'voltage', [faces[1]], {'voltage': 0.0})])


def _derived(names):
    return [DerivedValueSpec(f'I_{name}', f'{name}_current_drive', [], GLOBAL_DERIVED_OPERATION) for name in names]


def _crystal_3d_spec():
    """[110] bar on tetrahedra: currents along x (pi_l) and along z ([001], pi_12)."""
    size_x, size_y, size_z = _SIZE
    pi_11, pi_12, pi_44 = _PI
    return ModelSpec(
        title='Self-test: piezoresistive [110] silicon bar on tetrahedra',
        domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=size_z),
        materials=[MaterialSpec('p_silicon', properties={
            'sigma_dc': _SIGMA, 'youngs_modulus': _ELASTIC[0], 'poisson_ratio': _ELASTIC[1], 'pi_11': pi_11,
            'pi_12': pi_12, 'pi_44': pi_44}, selection=['all'])],
        physics=[PhysicsSpec('solid', 'solid_mechanics_3d', settings={'discretization': 'linear'}, features=[
                     FeatureSpec('rollers', 'roller', ['x_lo', 'y_lo', 'z_lo']),
                     FeatureSpec('pull', 'boundary_load', ['x_hi'], {'t_x': _STRESS, 't_y': 0.0, 't_z': 0.0})]),
                 _currents('along_x', ('x_lo', 'x_hi')), _currents('along_z', ('z_lo', 'z_hi'))],
        couplings=[CouplingSpec(f'piezo_{name}', PIEZORESISTIVE, 'solid', name, params={'euler_phi': 45.0})
                   for name in ('along_x', 'along_z')],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY, settings={'max_iterations': 10, 'tolerance': 1e-9}),
        derived_values=_derived(('along_x', 'along_z')))


def _gauge_2d_spec():
    """Plane-stress gauge-factor bar on triangles: currents along x (GF eps_xx) and along y (GF eps_yy)."""
    size_x, size_y, _ = _SIZE
    return ModelSpec(
        title='Self-test: piezoresistive gauge-factor bar on triangles',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        materials=[MaterialSpec('gauge', properties={
            'sigma_dc': _SIGMA, 'youngs_modulus': _ELASTIC[0], 'poisson_ratio': _ELASTIC[1],
            'gauge_factor': _GAUGE_FACTOR}, selection=['all'])],
        physics=[PhysicsSpec('solid', 'solid_mechanics', settings={'out_of_plane': 'plane_stress',
                                                                   'discretization': 'linear'}, features=[
                     FeatureSpec('rollers', 'roller', ['x_lo', 'y_lo']),
                     FeatureSpec('pull', 'boundary_load', ['x_hi'], {'t_x': _STRESS, 't_y': 0.0})]),
                 _currents('along_x', ('x_lo', 'x_hi')), _currents('along_y', ('y_lo', 'y_hi'))],
        couplings=[CouplingSpec(f'piezo_{name}', PIEZORESISTIVE, 'solid', name) for name in ('along_x', 'along_y')],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY, settings={'max_iterations': 10, 'tolerance': 1e-9}),
        derived_values=_derived(('along_x', 'along_y')))


def _change(results, name, unstressed):
    """R / R0 - 1 = I0 / I - 1 at fixed voltage."""
    return unstressed / float(results.summary()['derived'][f'I_{name}']) - 1.0


def _check(results_by_name):
    """3D: [110] longitudinal (pi_11 + pi_12 + pi_44) / 2 S, [001] transverse pi_12 S (whole bar, A); 2D: GF S / E
    along x, -GF nu S / E along y (per metre of depth)."""
    checks = SubChecks()
    size_x, size_y, size_z = _SIZE
    sigma = float32_value(_SIGMA)
    pi_11, pi_12, pi_44 = (float32_value(value) for value in _PI)
    crystal = results_by_name['crystal_3d']
    checks.add_relative('long_110', _change(crystal, 'along_x', _VOLTAGE * sigma * size_y * size_z / size_x),
                        0.5 * (pi_11 + pi_12 + pi_44) * _STRESS, _TOLERANCE)
    checks.add_relative('trans_001', _change(crystal, 'along_z', _VOLTAGE * sigma * size_x * size_y / size_z),
                        pi_12 * _STRESS, _TOLERANCE)
    young, poisson = (float32_value(value) for value in _ELASTIC)
    gauge_factor = float32_value(_GAUGE_FACTOR)
    gauge = results_by_name['gauge_2d']
    checks.add_relative('gauge_long', _change(gauge, 'along_x', _VOLTAGE * sigma * size_y / size_x),
                        gauge_factor * _STRESS / young, _TOLERANCE)
    checks.add_relative('gauge_trans', _change(gauge, 'along_y', _VOLTAGE * sigma * size_x / size_y),
                        -gauge_factor * poisson * _STRESS / young, _TOLERANCE)
    return checks.result()


PIEZORESISTIVE_CASES = (
    SelfTestCase(
        name='solid_currents_piezoresistive_bars', label='Solid mechanics + electric currents: piezoresistive bars',
        description=(f'Bars {_SIZE[0] * 1e3:g} mm long pulled by {_STRESS:g} Pa along x (rollers on the low faces), '
                     f'sigma_dc {_SIGMA:g} S/m, linear elements, one solid_currents_piezoresistive coupling per '
                     'current path. Tetrahedra (8 x 2 x 2 Kuhn cubes): p-type silicon pi_11 / pi_12 / pi_44 = '
                     f'{_PI[0]:g} / {_PI[1]:g} / {_PI[2]:g} 1/Pa turned by euler_phi 45 deg, currents along x '
                     '([110]: (pi_11 + pi_12 + pi_44) / 2 S) and z ([001]: pi_12 S). Plane-stress triangles: '
                     f'gauge_factor {_GAUGE_FACTOR:g}, E {_ELASTIC[0]:g} Pa, nu {_ELASTIC[1]:g}, currents along x (GF '
                     'S / E) and y (-GF nu S / E). R / R0 - 1 = I0 / I - 1 from the drive currents; tolerance '
                     f'{_TOLERANCE:g} (float32 slot, coefficients and solid outputs).'),
        specs=lambda: {'crystal_3d': _crystal_3d_spec(), 'gauge_2d': _gauge_2d_spec()}, check=_check),
)
