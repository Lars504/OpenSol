"""Self-tests of the magneto-elastic law (magnetoelastic_law.py) and its two-way static couplings
(magnetoelastic_writers.py, coupling/definitions_magnetoelastic_law.py): the law on its own (no run) against today's
quadratic law and the linearised Villari formula, its derivatives against central finite differences on random states
(isotropic, linear and a rotated cubic crystal, below, near and past saturation), the plane-stress reduction against
finite differences of the condensed law; and a clamped magnetostrictive bar on P2 triangles (plane stress, flux held
by the applied field: H follows the stress) and on tetrahedra (field held: B follows the stress) against the closed-form
uniaxial solution. Specs built fresh; registered by coupling/definitions_magnetoelastic_law."""
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, no_runs
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec)

_MAGNETIC_2D = 'magnetostatics'           # = the magnetic / mechanics type and coupling names (not imported)
_MAGNETIC_3D = 'magnetostatics_3d'
_SOLID_2D = 'solid_mechanics'
_SOLID_3D = 'solid_mechanics_3d'
_FORWARD = 'magnetic_solid_magnetoelastic'
_BACKWARD = 'solid_magnetic_magnetoelastic'
_MAG = 'mag'
_SOLID = 'solid'

# ---- law-level checks (no run) ----
_FD_TOLERANCE = 1e-6         # first / second derivatives against central differences (scaled by the block's largest)
_THIRD_TOLERANCE = 1e-5      # second_order against differences of the tangent action
_SYMMETRY_TOLERANCE = 1e-11  # bilinearity / symmetry of second_order (round-off)
_REDUCTION_TOLERANCE = 1e-12  # free strain of the linear law against magnetoelastic.magnetostrictive_strain
_VILLARI_TOLERANCE = 1e-5    # first-order permeability shift against the old formula (second order ~ 1e-6 here)
_FLUX_MAGNITUDES = (0.03, 0.5, 1.2, 3.0)   # T: series branch, linear range, knee, past saturation
_STRAIN_SCALE = 2e-4
_STEP_STRAIN = 1e-8
_STEP_FLUX = 1e-5            # T
_STEP_THIRD = 1e-4           # relative step along the second perturbation
_EULER = (30.0, 50.0, 70.0)  # deg, the rotated cubic crystal
_VILLARI_STRESS = 100.0      # Pa uniaxial: 3 chi0 lambda sigma' mu0 / J_s^2 ~ 1e-6


def _laws():
    """{name: MagnetoelasticLaw} of the law-level checks."""
    from .magnetoelastic_law import cubic_stiffness, law_from_params
    return {
        'isotropic': law_from_params(magnetostriction=1e-3, saturation_polarization=1.0, relative_permeability=10.0,
                                     youngs_modulus=30e9, poisson_ratio=0.3),
        'linear': law_from_params(magnetostriction=-3.3e-5, saturation_polarization=0.6, relative_permeability=50.0,
                                  youngs_modulus=200e9, poisson_ratio=0.31, curve='linear'),
        'cubic': law_from_params(lambda_100=2e-4, lambda_111=-2e-5, saturation_polarization=1.6,
                                 relative_permeability=200.0, crystal_stiffness=cubic_stiffness(196e9, 156e9, 123e9),
                                 euler_deg=_EULER)}


def _states(rng):
    """(eps (n, 6), B (n, 3)): random directions at each _FLUX_MAGNITUDES, random strains."""
    count = 3 * len(_FLUX_MAGNITUDES)
    directions = rng.normal(size=(count, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    magnitudes = np.repeat(np.array(_FLUX_MAGNITUDES), 3)
    return _STRAIN_SCALE * rng.normal(size=(count, 6)), directions * magnitudes[:, None]


def _difference(function, x, step):
    """(n, outputs, inputs) central differences of function(x) (n, outputs) in each column of x."""
    columns = []
    for column in range(x.shape[1]):
        shift = np.zeros_like(x)
        shift[:, column] = step
        columns.append((function(x + shift) - function(x - shift)) / (2.0 * step))
    return np.stack(columns, axis=-1)


def _scaled_error(value, reference):
    return float(np.abs(value - reference).max() / max(float(np.abs(reference).max()), 1e-300))


def _derivative_checks(checks, name, law, eps, B, rng):
    C, G, N = law.tangents(eps, B)
    sigma, H = law.stress(eps, B), law.field(eps, B)
    checks.add_error(f'{name}_stress_energy', _scaled_error(
        sigma, _difference(lambda e: law.energy(e, B)[:, None], eps, _STEP_STRAIN)[:, 0, :]), _FD_TOLERANCE)
    checks.add_error(f'{name}_field_energy', _scaled_error(
        H, _difference(lambda b: law.energy(eps, b)[:, None], B, _STEP_FLUX)[:, 0, :]), _FD_TOLERANCE)
    checks.add_error(f'{name}_C', _scaled_error(C, _difference(lambda e: law.stress(e, B), eps, _STEP_STRAIN)),
                     _FD_TOLERANCE)
    checks.add_error(f'{name}_G', _scaled_error(G, _difference(lambda b: law.stress(eps, b), B, _STEP_FLUX)),
                     _FD_TOLERANCE)
    checks.add_error(f'{name}_G_transpose', _scaled_error(
        np.transpose(G, (0, 2, 1)), _difference(lambda e: law.field(e, B), eps, _STEP_STRAIN)), _FD_TOLERANCE)
    checks.add_error(f'{name}_N', _scaled_error(N, _difference(lambda b: law.field(eps, b), B, _STEP_FLUX)),
                     _FD_TOLERANCE)
    # second order: the change of the tangent action on (eps1, B1) along (eps2, B2)
    eps1, eps2 = _STRAIN_SCALE * rng.normal(size=eps.shape), _STRAIN_SCALE * rng.normal(size=eps.shape)
    B1, B2 = 0.1 * rng.normal(size=B.shape), 0.1 * rng.normal(size=B.shape)

    def action(e, b):
        Ct, Gt, Nt = law.tangents(e, b)
        return (np.einsum('nkl,nl->nk', Ct, eps1) + np.einsum('nkj,nj->nk', Gt, B1),
                np.einsum('nkj,nk->nj', Gt, eps1) + np.einsum('njl,nl->nj', Nt, B1))

    plus = action(eps + _STEP_THIRD * eps2, B + _STEP_THIRD * B2)
    minus = action(eps - _STEP_THIRD * eps2, B - _STEP_THIRD * B2)
    sigma2, H2 = law.second_order(eps, B, eps1, B1, eps2, B2)
    checks.add_error(f'{name}_second_order_stress', _scaled_error(sigma2, (plus[0] - minus[0]) / (2 * _STEP_THIRD)),
                     _THIRD_TOLERANCE)
    checks.add_error(f'{name}_second_order_field', _scaled_error(H2, (plus[1] - minus[1]) / (2 * _STEP_THIRD)),
                     _THIRD_TOLERANCE)
    swapped = law.second_order(eps, B, eps2, B2, eps1, B1)
    checks.add_error(f'{name}_second_order_symmetric', max(_scaled_error(swapped[0], sigma2),
                                                           _scaled_error(swapped[1], H2)), _SYMMETRY_TOLERANCE)
    eps3, B3 = _STRAIN_SCALE * rng.normal(size=eps.shape), 0.1 * rng.normal(size=B.shape)
    combined = law.second_order(eps, B, eps1 + 1j * eps3, B1 + 1j * B3, eps2, B2)
    imaginary = law.second_order(eps, B, eps3, B3, eps2, B2)
    checks.add_error(f'{name}_second_order_complex', max(
        _scaled_error(combined[0], sigma2 + 1j * imaginary[0]), _scaled_error(combined[1], H2 + 1j * imaginary[1])),
        _SYMMETRY_TOLERANCE)


def _plane_stress_checks(checks, name, law, eps, B):
    """reduce_2d / expand_2d (plane stress) against differences of the condensed law (sigma_o = 0 re-solved)."""
    from .magnetoelastic_law import IN_PLANE_2D, PLANE_STRESS, expand_2d, pad_2d, reduce_2d
    rows = list(IN_PLANE_2D)
    reduced_strain = eps[:, rows].copy()
    reduced_strain[:, 2] = 0.0
    flux = B[:, :2].copy()

    def full(e_r, b_r):
        padded, padded_flux = pad_2d(e_r, b_r)
        return expand_2d(PLANE_STRESS, e_r, b_r, law.stiffness, law.stress(padded, padded_flux))

    def condensed_stress(e_r, b_r):
        e, b = full(e_r, b_r)
        return law.stress(e, b)[:, rows]

    def condensed_field(e_r, b_r):
        e, b = full(e_r, b_r)
        return law.field(e, b)[:, :2]

    strain, flux3 = full(reduced_strain, flux)
    stress = law.stress(strain, flux3)
    checks.add_error(f'{name}_plane_stress_free', float(np.abs(stress[:, [2, 3, 4]]).max() / np.abs(stress).max()), 1e-12)
    C, G, N = law.tangents(strain, flux3)
    C_r, G_r, N_r, _, _ = reduce_2d(PLANE_STRESS, C, coupling=G, reluctivity=N)
    in_plane = [0, 1, 3]   # xx, yy, xy (zz is condensed: its row / column 0)

    def strain_columns(function):
        def shifted(values):
            e_r = reduced_strain.copy()
            e_r[:, in_plane] = values
            return function(e_r, flux)
        return _difference(shifted, reduced_strain[:, in_plane], _STEP_STRAIN)

    checks.add_error(f'{name}_plane_stress_C', _scaled_error(C_r[:, in_plane][:, :, in_plane],
                                                     strain_columns(condensed_stress)[:, in_plane]), _FD_TOLERANCE)
    checks.add_error(f'{name}_plane_stress_G', _scaled_error(
        G_r[:, in_plane], _difference(lambda b_r: condensed_stress(reduced_strain, b_r), flux, _STEP_FLUX)[:, in_plane]),
        _FD_TOLERANCE)
    checks.add_error(f'{name}_plane_stress_N', _scaled_error(
        N_r, _difference(lambda b_r: condensed_field(reduced_strain, b_r), flux, _STEP_FLUX)), _FD_TOLERANCE)
    checks.add_error(f'{name}_plane_stress_zero_rows', float(np.abs(C_r[:, 2, :]).max() + np.abs(G_r[:, 2, :]).max()), 0.0)


def _quadratic_law_checks(checks, laws):
    """The linear-curve isotropic law against magnetoelastic.magnetostrictive_strain (M = B (1 - 1 / mu_r) / mu0) and
    its B = 0 permeability under uniaxial stress against the first-order Villari formula (isotropic tanh law too)."""
    from .magnetoelastic import magnetostrictive_strain
    law = laws['linear']
    rng = np.random.default_rng(11)
    directions = rng.normal(size=(20, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    flux = directions * (0.9 * rng.uniform(size=20) / law.slope)[:, None]   # |m| < 0.9: no clamp in the old law
    old = magnetostrictive_strain(tuple(flux.T), tuple(flux.T / (MU0 * law.relative_permeability)), law.lambda_100,
                                  law.saturation_polarization)
    old_voigt = np.stack([old[0, 0], old[1, 1], old[2, 2], 2.0 * old[1, 2], 2.0 * old[0, 2], 2.0 * old[0, 1]], axis=1)
    checks.add_error('quadratic_free_strain', _scaled_error(law.free_strain(flux), old_voigt), _REDUCTION_TOLERANCE)
    for name in ('linear', 'isotropic'):
        law = laws[name]
        stress = np.zeros((1, 6))
        stress[0, 0] = _VILLARI_STRESS
        strain = np.linalg.solve(law.stiffness, stress[0])[None, :]
        N = law.tangents(strain, np.zeros((1, 3)))[2][0]
        chi0 = law.relative_permeability - 1.0
        factor = 3.0 * law.lambda_100 * MU0 / law.saturation_polarization ** 2
        for axis, deviatoric in enumerate((2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0)):
            old_mu = 1.0 + chi0 / (1.0 - chi0 * factor * deviatoric * _VILLARI_STRESS)
            new_mu = 1.0 / (MU0 * N[axis, axis])
            checks.add_relative(f'villari_{name}_{"xyz"[axis]}', new_mu - law.relative_permeability,
                                old_mu - law.relative_permeability, _VILLARI_TOLERANCE)
        checks.add_error(f'villari_{name}_off_diagonal', float(np.abs(N - np.diag(np.diag(N))).max() / N[0, 0]), 1e-14)


def _curve_checks(checks, laws):
    """Saturation and the series / closed-form switch of the tanh curve."""
    from .magnetoelastic_law import SERIES_LIMIT
    law = laws['isotropic']
    huge = np.array([[1e4, 0.0, 0.0]])
    checks.add_relative('saturated_magnetization', float(law.magnetization(huge)[0, 0]), 1.0, 1e-12)
    checks.add('finite_energy', bool(np.isfinite(law.energy(np.zeros((1, 6)), huge)).all()))
    edge = math.sqrt(SERIES_LIMIT) / law.slope
    direction = np.array([0.6, 0.0, 0.8])
    below, above = (law.tangents(np.zeros((1, 6)), (edge * scale * direction)[None, :])[2]
                    for scale in (1.0 - 1e-9, 1.0 + 1e-9))
    checks.add_error('series_switch', _scaled_error(below, above), 1e-8)


def _check_law(results_by_name):
    laws = _laws()
    checks = SubChecks()
    rng = np.random.default_rng(5)
    for name, law in laws.items():
        eps, B = _states(rng)
        _derivative_checks(checks, name, law, eps, B, rng)
    eps, B = _states(np.random.default_rng(9))
    for name in ('cubic', 'isotropic'):
        _plane_stress_checks(checks, name, laws[name], eps, B)
    _quadratic_law_checks(checks, laws)
    _curve_checks(checks, laws)
    return checks.result()


# ---- the clamped bar (model runs) ----
_LAMBDA = 1e-3               # Terfenol-like isotropic law
_POLARIZATION = 1.0          # T
_PERMEABILITY = 10.0
_YOUNG = 30e9                # Pa
_POISSON = 0.3
_FLUX_2D = 1.0               # T held along x (triangles: the applied field holds A, so B)
_FIELD_3D = 2e5              # A/m held along x (tetrahedra: the applied field holds the scalar potential, so H)
_SIZE_2D = (2e-3, 1e-3)
_SIZE_3D = (2e-3, 1e-3, 1e-3)
_BAR_TOLERANCE = 1e-4        # float32 fields and materials, loop stop 1e-6 (Newton-like: the error left is far below)
_LAW_VALUES = {'symmetry': 'isotropic', 'magnetostriction': _LAMBDA, 'saturation_polarization': _POLARIZATION,
               'relative_permeability': _PERMEABILITY, 'magnetization_curve': 'tanh'}


def _uniaxial(flux):
    """Closed form of the bar clamped along x, free across, B along x: (H_x, sigma_xx, strain_yy)."""
    a = (_PERMEABILITY - 1.0) / (_PERMEABILITY * _POLARIZATION)
    m = math.tanh(a * flux)
    slope = a * (1.0 - m * m)
    stress = -_YOUNG * _LAMBDA * m * m
    field = flux / MU0 - _POLARIZATION / MU0 * m - 2.0 * _LAMBDA * m * slope * stress
    return field, stress, _LAMBDA * m * m * (_POISSON - 0.5)


def _flux_of_field(field):
    """B along x with _uniaxial(B)[0] = field (bisection: H(B) is increasing)."""
    low, high = 0.0, 10.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if _uniaxial(middle)[0] < field:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def _bar_spec(three_d):
    centre = [0.5 * size for size in (_SIZE_3D if three_d else _SIZE_2D)]
    point = dict(zip(('x', 'y', 'z'), centre))
    material = MaterialSpec('terfenol', properties={'mu_dc': _PERMEABILITY, 'youngs_modulus': _YOUNG,
                                                    'poisson_ratio': _POISSON}, selection=['all'])
    if three_d:
        magnetic = PhysicsSpec(_MAG, _MAGNETIC_3D, settings={'discretization': 'linear'},
                               features=[FeatureSpec('applied', 'external_field', ['all'],
                                                     {'B_x': MU0 * _FIELD_3D, 'B_y': 0.0, 'B_z': 0.0})])
        solid = PhysicsSpec(_SOLID, _SOLID_3D, features=[
            FeatureSpec('ends', 'roller', ['x_lo', 'x_hi']), FeatureSpec('side', 'roller', ['y_lo']),
            FeatureSpec('base', 'roller', ['z_lo'])])
        domain = DomainSpec(size_x=_SIZE_3D[0], size_y=_SIZE_3D[1], size_z=_SIZE_3D[2])
        mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.5e-3, mesher='builtin')
        read = 'B_x'
    else:
        magnetic = PhysicsSpec(_MAG, _MAGNETIC_2D, settings={'discretization': 'quadratic'},
                               features=[FeatureSpec('applied', 'external_field', ['all'],
                                                     {'B_x': _FLUX_2D, 'B_y': 0.0})])
        solid = PhysicsSpec(_SOLID, _SOLID_2D, settings={'out_of_plane': 'plane_stress'}, features=[
            FeatureSpec('ends', 'roller', ['x_lo', 'x_hi']), FeatureSpec('base', 'roller', ['y_lo'])])
        domain = DomainSpec(size_x=_SIZE_2D[0], size_y=_SIZE_2D[1])
        mesh = MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.25e-3)
        read = 'H_x'
    return ModelSpec(
        title=f'Self-test: clamped magnetostrictive bar, magneto-elastic law ({"tetrahedra" if three_d else "triangles"})',
        domain=domain, materials=[material], geometry=[GeometrySpec('centre', 'point', point)],
        physics=[magnetic, solid],
        couplings=[CouplingSpec('magnetostriction', _FORWARD, _MAG, _SOLID, params=dict(_LAW_VALUES)),
                   CouplingSpec('stress_effect', _BACKWARD, _SOLID, _MAG, params=dict(_LAW_VALUES))],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY, settings={'tolerance': 1e-6, 'max_iterations': 60}),
        derived_values=[DerivedValueSpec('magnetic', f'{_MAG}_{read}', [], 'at', point='centre'),
                        DerivedValueSpec('stress_xx', f'{_SOLID}_stress_xx', [], 'at', point='centre'),
                        DerivedValueSpec('strain_yy', f'{_SOLID}_strain_yy', [], 'at', point='centre')])


def _check_bar(three_d):
    def check(results_by_name):
        derived = results_by_name['run'].summary()['derived']
        flux = _flux_of_field(_FIELD_3D) if three_d else _FLUX_2D
        field, stress, strain = _uniaxial(flux)
        checks = SubChecks()
        if three_d:
            checks.add_relative('B_x', float(derived['magnetic']), flux, _BAR_TOLERANCE)
        else:
            checks.add_relative('H_x', float(derived['magnetic']), field, _BAR_TOLERANCE)
        checks.add_relative('stress_xx', float(derived['stress_xx']), stress, _BAR_TOLERANCE)
        checks.add_relative('strain_yy', float(derived['strain_yy']), strain, _BAR_TOLERANCE)
        unstressed = flux / MU0 - _POLARIZATION / MU0 * math.tanh((_PERMEABILITY - 1.0) / (_PERMEABILITY
                                                                                          * _POLARIZATION) * flux)
        return checks.result(flux=flux, field=field, unstressed_field=unstressed, stress=stress, strain=strain)
    return check


_BAR_TEXT = (f'isotropic tanh law lambda_s {_LAMBDA:g}, J_s {_POLARIZATION:g} T, mu_r {_PERMEABILITY:g}, E '
             f'{_YOUNG:g} Pa, nu {_POISSON:g}, both couplings (one energy, stationary loop-back); the bar fills the '
             'window, rollers on x_lo / x_hi (clamped along x) and one lateral face per axis, so sigma_xx = -E '
             'lambda m^2 with m = tanh(a B), a = (mu_r - 1) / (mu_r J_s), strain_yy = lambda m^2 (nu - 1/2) and '
             'H_x = B / mu0 - Ms m + 2 E lambda^2 m^3 dm/dB (the stress term is the Villari shift, ~4 % here)')

MAGNETOELASTIC_LAW_CASES = (
    SelfTestCase(
        name='magnetoelastic_law',
        label='Magneto-elastic law: derivatives, reductions and the quadratic limit',
        description=('magnetoelastic_law module, no model run. Three laws (isotropic tanh lambda_s 1e-3; linear curve '
                     'lambda_s -3.3e-5; cubic Galfenol-like lambda_100 2e-4, lambda_111 -2e-5, c 196 / 156 / 123 GPa '
                     f'rotated by Euler angles {_EULER} deg) at random strains and B of {_FLUX_MAGNITUDES} T in '
                     'random directions: stress and field against central differences of the energy, C, G, G^T, N '
                     'against differences of stress / field, second_order against differences of the tangent action '
                     f'(tolerances {_FD_TOLERANCE:g} / {_THIRD_TOLERANCE:g} of the block maximum), its symmetry and '
                     f'complex bilinearity ({_SYMMETRY_TOLERANCE:g}); reduce_2d / expand_2d plane stress (cubic, '
                     'isotropic) against differences of the condensed law; the linear law\'s free strain against '
                     f'magnetoelastic.magnetostrictive_strain ({_REDUCTION_TOLERANCE:g}) and its B = 0 permeability '
                     f'under {_VILLARI_STRESS:g} Pa uniaxial stress against the first-order Villari formula of '
                     f'solid_magnetic_stress_permeability ({_VILLARI_TOLERANCE:g}); saturation and the tanh '
                     'series / closed-form switch.'),
        specs=no_runs, check=_check_law),
    SelfTestCase(
        name='magnetoelastic_law_bar_2d',
        label='Magneto-elastic law: clamped bar on triangles (flux held, plane stress)',
        description=(f'magnetostatics (P2) and solid_mechanics (plane stress) on one {_SIZE_2D[0] * 1e3:g} x '
                     f'{_SIZE_2D[1] * 1e3:g} mm triangle mesh (0.25 mm), applied B_x = {_FLUX_2D:g} T (A held on '
                     f'the window: B exact): {_BAR_TEXT}. H_x, stress_xx and strain_yy at the centre, tolerance '
                     f'{_BAR_TOLERANCE:g} (float32).'),
        specs=lambda: {'run': _bar_spec(False)}, check=_check_bar(False)),
    SelfTestCase(
        name='magnetoelastic_law_bar_3d',
        label='Magneto-elastic law: clamped bar on tetrahedra (field held)',
        description=(f'magnetostatics_3d (P1) and solid_mechanics_3d on one {_SIZE_3D[0] * 1e3:g} x '
                     f'{_SIZE_3D[1] * 1e3:g} x {_SIZE_3D[2] * 1e3:g} mm Kuhn tetrahedron mesh (0.5 mm), applied '
                     f'field mu0 H0 along x with H0 = {_FIELD_3D:g} A/m held by the scalar potential: {_BAR_TEXT}; '
                     'B_x(H0) by bisection of that closed form. B_x, stress_xx and strain_yy at the centre, tolerance '
                     f'{_BAR_TOLERANCE:g} (float32).'),
        specs=lambda: {'run': _bar_spec(True)}, check=_check_bar(True)),
)
