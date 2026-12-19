"""Self-tests of the 3D Lorentz force (core.body_totals totals, the LorentzForceSolver hook and the coupling
magnetic_solid_lorentz_force_3d): a square coil in a uniform external field on a uniform tensor mesh (magnetostatics_3d;
torque m x B against I times the flux-linkage change of an axial field, zero net force, and the solid_mechanics_3d
body force it receives integrating to the same torque), and a straight solid-conductor bar in a uniform applied field
on tetrahedra (magnetic_fields_transient_3d: F = I L x B and its moment about the origin). Registered by
coupling/definitions_magnetic3d."""
import numpy as np

from ...core.constants import MU0
from ...model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, with_exact_cg
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, StudySpec)
from .selftests_3d import _box
from .selftests_transient3d import _derived, _scalar_value, _spec

_MAGNETIC, _SOLID = 'magnetic', 'solid'
MAGNETOSTATICS_3D_TYPE_NAME = 'magnetostatics_3d'          # = definition3d.MAGNETOSTATICS_3D_TYPE_NAME
SOLID_3D_TYPE_NAME = 'solid_mechanics_3d'                  # = coupling/definitions_magnetic3d.SOLID_3D_TYPE_NAME
LORENTZ_3D_COUPLING_NAME = 'magnetic_solid_lorentz_force_3d'
_FORCE_NAMES = ('force_x', 'force_y', 'force_z', 'torque_x', 'torque_y', 'torque_z')
_FACES = ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi']

# ---- magnet3d_lorentz_coil_torque: square coil around z, uniform cells, axis on cell edges (mirror symmetric) ----
_COIL_CELL = 2.5e-4                                  # m
_COIL_CELLS = (20, 20, 16)                           # window cells
_COIL_OUTER, _COIL_INNER = (5, 15), (7, 13)          # cells: winding square in x and y
_COIL_Z = (5, 11)                                    # cells: winding extent along z
_COIL_TURNS, _COIL_CURRENT = 50, 0.2                 # -, A
_COIL_FIELD = 0.1                                    # T: the external field (>> the coil's own ~6 mT)
_COIL_TORQUE_TOLERANCE = 1e-5                        # float32 B, exact discrete identity (uniform cells)
_COIL_FORCE_TOLERANCE = 1e-5                         # |F| a / |torque|: the closed loop's sum J dV = 0
_COIL_TRANSFER_TOLERANCE = 1e-5                      # the solid's float32 body force against the coil scalars
_YOUNGS, _POISSON = 1e9, 0.3


def _coil_spec(field, solid):
    """magnetostatics_3d (exact pcg) with the coil and an external field (B along `field` 'x' or 'z'; None: B = 0, the
    same held ring, so the coil's own field is the same in every run); solid: plus solid_mechanics_3d (clamped on every
    face) receiving the coupling."""
    size = tuple(count * _COIL_CELL for count in _COIL_CELLS)
    low = tuple(index * _COIL_CELL for index in (_COIL_OUTER[0], _COIL_OUTER[0], _COIL_Z[0]))
    high = tuple(index * _COIL_CELL for index in (_COIL_OUTER[1], _COIL_OUTER[1], _COIL_Z[1]))
    inner_low = tuple(index * _COIL_CELL for index in (_COIL_INNER[0], _COIL_INNER[0], _COIL_Z[0]))
    inner_high = tuple(index * _COIL_CELL for index in (_COIL_INNER[1], _COIL_INNER[1], _COIL_Z[1]))
    geometry = [_box('coil_outer', low, high), _box('coil_inner', inner_low, inner_high),
                GeometrySpec('winding', 'difference', {'base': 'coil_outer', 'subtract': ['coil_inner']})]
    features = [FeatureSpec('coil', 'coil', ['winding'], {'axis': 'z', 'turns': _COIL_TURNS,
                                                          'current': _COIL_CURRENT})]
    components = {f'B_{axis}': (_COIL_FIELD if axis == field else 0.0) for axis in 'xyz'}
    features.append(FeatureSpec('applied', 'external_field', ['all'], components))
    physics = [PhysicsSpec(_MAGNETIC, MAGNETOSTATICS_3D_TYPE_NAME, features=features)]
    materials, couplings = [], []
    if solid:
        physics.append(PhysicsSpec(_SOLID, SOLID_3D_TYPE_NAME, features=[FeatureSpec('clamp', 'fixed', list(_FACES))]))
        materials.append(MaterialSpec('body', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON},
                                      selection=['all']))
        couplings.append(CouplingSpec('lorentz', LORENTZ_3D_COUPLING_NAME, _MAGNETIC, _SOLID))
    derived = [DerivedValueSpec('Lambda', f'{_MAGNETIC}_coil_flux_linkage', [], GLOBAL_DERIVED_OPERATION),
               *(DerivedValueSpec(name, f'{_MAGNETIC}_coil_{name}', [], GLOBAL_DERIVED_OPERATION)
                 for name in _FORCE_NAMES)]
    return with_exact_cg(ModelSpec(
        title=f'3D Lorentz force: square coil in a uniform field ({field or "none"})',
        domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]), geometry=geometry, materials=materials,
        physics=physics, couplings=couplings, mesh=MeshSpec(mode='uniform', dx=_COIL_CELL),
        study=StudySpec(type=STATIONARY_STUDY), derived_values=derived))


def _coil_runs():
    return {'none': _coil_spec(None, False), 'axial': _coil_spec('z', False), 'transverse': _coil_spec('x', True)}


def _solid_torque(results):
    """(sum f dV, sum r x f dV) of the solid's body_force_x / _y / _z volumes (uniform cells, centres from the
    origin)."""
    volumes = [results.volume(f'{_SOLID}.body_force_{axis}') for axis in 'xyz']
    force_density = np.stack([np.asarray(volume.values, dtype=np.float64) for volume in volumes], axis=-1)
    centres = np.meshgrid(*(np.asarray(centre, dtype=np.float64) for centre in volumes[0].centres), indexing='ij')
    positions = np.stack(centres, axis=-1)
    cell = _COIL_CELL ** 3
    force = force_density.sum(axis=(0, 1, 2)) * cell
    moment = np.cross(positions, force_density).sum(axis=(0, 1, 2)) * cell
    return force, moment


def _check_coil(results_by_name):
    """torque_y (B along x) = I (Lambda(B along z) - Lambda(no field)) = m_z B; |F| a / |torque| (a the winding's
    half width) of the transverse run; the solid's received force and torque against the coil scalars."""
    checks = SubChecks()
    transverse = results_by_name['transverse']
    moment = _COIL_CURRENT * (_derived(results_by_name['axial'], 'Lambda') - _derived(results_by_name['none'],
                                                                                         'Lambda'))
    torque = np.array([_derived(transverse, f'torque_{axis}') for axis in 'xyz'])
    force = np.array([_derived(transverse, f'force_{axis}') for axis in 'xyz'])
    checks.add_relative('torque_y', torque[1], moment, _COIL_TORQUE_TOLERANCE)
    scale = abs(moment)
    checks.add_error('torque_xz', float(max(abs(torque[0]), abs(torque[2]))) / scale, _COIL_TORQUE_TOLERANCE)
    half_width = 0.5 * (_COIL_OUTER[1] - _COIL_OUTER[0]) * _COIL_CELL
    checks.add_error('net_force', float(np.abs(force).max()) * half_width / scale, _COIL_FORCE_TOLERANCE)
    solid_force, solid_moment = _solid_torque(transverse)
    checks.add_error('solid_torque', float(np.abs(solid_moment - torque).max()) / scale, _COIL_TRANSFER_TOLERANCE)
    checks.add_error('solid_force', float(np.abs(solid_force - force).max()) * half_width / scale,
                     _COIL_TRANSFER_TOLERANCE)
    return checks.result(moment_N_m=moment)


# ---- magnetic_transient_3d_lorentz_bar: straight solid conductor in a uniform field (tetrahedra) ----
_BAR_WINDOW = (4e-3, 3e-3, 3e-3)        # m: the bar spans x (terminals x_lo plus / x_hi minus)
_BAR_SECTION = (1e-3, 2e-3)             # m: the bar's y and z range (centred)
_BAR_CELL = 5e-4                        # m: 2 Kuhn cubes across the bar
_BAR_SIGMA = 1e5                        # S/m: magnetic time mu0 sigma a^2 ~ 3e-8 s, far below dt
_BAR_CURRENT, _BAR_FIELD = 1.0, 1e5     # A, A/m (B0 = 0.126 T >> the bar's own ~0.6 mT)
_BAR_STEP, _BAR_STEPS = 1e-6, 5
_BAR_TOLERANCE = 1e-4                   # the bar's own field (mesh asymmetry of the Kuhn split) against B0


def _bar_spec():
    features = [FeatureSpec('sides', 'perfect_magnetic_conductor', ['y_lo', 'y_hi']),
                FeatureSpec('applied', 'magnetic_field', ['z_lo', 'z_hi'],
                            {'H_x': 0.0, 'H_y': _BAR_FIELD, 'H_z': 0.0, 'waveform': 'constant', 'frequency': 0.0,
                             'phase': 0.0}),
                FeatureSpec('bar', 'solid_conductor', ['bar'],
                            {'plus_face': 'x_lo', 'minus_face': 'x_hi', 'drive': 'current', 'current': _BAR_CURRENT,
                             'waveform': 'constant', 'frequency': 0.0, 'phase': 0.0})]
    low, high = _BAR_SECTION
    geometry = [_box('bar', (0.0, low, low), (_BAR_WINDOW[0], high, high))]
    return _spec('3D Lorentz force: straight bar in a uniform field (magnetic_fields_transient_3d)', _BAR_WINDOW,
                 features, _BAR_CELL, [MaterialSpec('bar_metal', properties={'sigma_dc': _BAR_SIGMA},
                                                    selection=['bar'])], geometry,
                 {'time_step': _BAR_STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear'},
                 _BAR_STEP * _BAR_STEPS,
                 derived_values=[_scalar_value(name, f'bar_{name}') for name in _FORCE_NAMES]
                 + [_scalar_value('window_force_z', 'lorentz_force_z')])


def _check_bar(results_by_name):
    """F = I L x B0 (along +z) and its moment about the origin c x F (c the bar centre), relative to |F|; the window
    total equals the bar's (no other current)."""
    results = results_by_name['run']
    expected_force = _BAR_CURRENT * _BAR_WINDOW[0] * MU0 * _BAR_FIELD
    centre = np.array([0.5 * _BAR_WINDOW[0], *(0.5 * (_BAR_SECTION[0] + _BAR_SECTION[1]),) * 2])
    expected_moment = np.cross(centre, np.array([0.0, 0.0, expected_force]))
    checks = SubChecks()
    checks.add_relative('force_z', _derived(results, 'force_z'), expected_force, _BAR_TOLERANCE)
    checks.add_error('force_xy', max(abs(_derived(results, 'force_x')), abs(_derived(results, 'force_y')))
                     / expected_force, _BAR_TOLERANCE)
    moment = np.array([_derived(results, f'torque_{axis}') for axis in 'xyz'])
    checks.add_error('torque', float(np.abs(moment - expected_moment).max()) / (expected_force * _BAR_WINDOW[0]),
                     _BAR_TOLERANCE)
    checks.add_relative('window_force_z', _derived(results, 'window_force_z'), _derived(results, 'force_z'), 1e-12)
    return checks.result(force_N=expected_force)


LORENTZ_3D_CASES = (
    SelfTestCase(
        name='magnet3d_lorentz_coil_torque',
        label='Magnetostatics 3D -> solid 3D: torque on a coil in a uniform field',
        description=(f'A square {_COIL_TURNS}-turn coil around z ({_COIL_CURRENT:g} A, winding cells x, y '
                     f'{_COIL_OUTER} minus {_COIL_INNER}, z {_COIL_Z}) on {_COIL_CELL * 1e3:g} mm uniform cells '
                     f'({_COIL_CELLS} window, axis on cell edges), external_field {_COIL_FIELD:g} T along x, along z, '
                     'and 0 (the same held ring; exact pcg). Discrete identity on uniform cells: the coil torque_y in the x field = I x '
                     '(flux linkage with the z field - without) = m_z B; torque_x / _z and the net force (x a / '
                     f'|torque|) vanish ({_COIL_TORQUE_TOLERANCE:g}); the x-field run hands J x B to solid_mechanics_3d '
                     f'(clamped, exact pcg) through {LORENTZ_3D_COUPLING_NAME}: its body_force volumes integrate to the '
                     f'coil force and torque ({_COIL_TRANSFER_TOLERANCE:g} of |torque|, float32 storage).'),
        specs=_coil_runs, check=_check_coil),
    SelfTestCase(
        name='magnetic_transient_3d_lorentz_bar',
        label='Magnetic fields transient 3D: Lorentz force on a straight bar in a uniform field',
        description=(f'A {_BAR_WINDOW[0] * 1e3:g} mm solid_conductor bar (section {_BAR_SECTION} m, sigma_dc '
                     f'{_BAR_SIGMA:g} S/m) spanning the window along x, current drive {_BAR_CURRENT:g} A (plus x_lo), '
                     f'in H_y = {_BAR_FIELD:g} A/m applied on z_lo / z_hi (PMC y faces, insulation x faces), linear '
                     f'edge elements on {_BAR_CELL * 1e3:g} mm Kuhn tetrahedra, backward Euler {_BAR_STEPS} x '
                     f'{_BAR_STEP:g} s (the eddy transient gone). bar_force_z = I L mu0 H0, force_x / _y = 0, the '
                     f'torque = c x F about the origin (c the bar centre), tolerance {_BAR_TOLERANCE:g}; the window '
                     'total lorentz_force_z equals the bar\'s.'),
        specs=lambda: {'run': _bar_spec()}, check=_check_bar),
)
