"""Self-tests of the band_dispersion and kerr_coefficients features of solid_mechanics_3d (band_dispersion.py, kerr.py):
the group velocity and dispersion of a periodic rod cell against beam / rod theory and against finite differences of
its own bands, the Kerr coefficient of a clamped beam against the implicit-condensation Duffing backbone, the
travelling and standing flexural waves of a rod (cross = 2 x self, standing = 3/2 travelling per stored energy) and
the validation refusals. definition3d registers them."""
import math

import numpy as np

from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import float32_value, scaled_worst_result
from ...model.spec import FeatureSpec, MaterialSpec, StudySpec
from .selftests import _elastic

UM = 1e-6
_SOLID = 'solid'
_BAND = 'band'
_KERR = 'kerr'


# ---- solid_fem3d_band_dispersion_rod: a 1 x 0.2 x 0.1 um rod cell of 50 nm Kuhn cubes (P2, model mesher), periodic
# along x only (free lateral faces), bloch_kx a = 0.05 pi, the four lowest bands (bending across h, bending across b,
# torsion, longitudinal; the folded branches lie above). Bending: Euler-Bernoulli omega = c0 r k^2 (c0 = sqrt(E /
# rho), r = h / sqrt 12 or b / sqrt 12) with the Timoshenko / Rayleigh correction omega = C k^2 (1 - tau k^2), tau =
# r^2 (1 + E / (kappa_s G)) / 2 (Cowper kappa_s = 10 (1 + nu) / (12 + 11 nu)): the dispersion-shape ratios
# v_g k / (2 omega) = (1 - 2 tau k^2) / (1 - tau k^2) and omega'' k^2 / (2 omega) = (1 - 6 tau k^2) / (1 - tau k^2)
# are independent of the discrete EI; tau k^2 <= 2e-4 here, the terms beyond Timoshenko (higher order in k r,
# anticlastic nu^2 (k b)^2 ~ 5e-5) and the P2 dispersion stay below a few 1e-4: tolerances 5e-4 (v_g) and 1e-3
# (curvature). Longitudinal: Rayleigh-Love
# v_g = c0 (1 + s)^(-3/2), s = nu^2 k^2 (b^2 + h^2) / 12 (~3e-6 here) within 5e-4 (P2 at k h_mesh = 0.016). gvd_beta2 =
# -omega'' / v_g^3 to round-off, the wavenumber column = bloch_kx, every gap finite.
_BAND_ROD = (1.0 * UM, 0.2 * UM, 0.1 * UM)   # a (x, the period), b (y), h (z)
_BAND_STEP = 0.05 * UM
_BAND_MATERIAL = (160e9, 0.22, 2330.0)
_BAND_MODES = 4
_BAND_K = 0.05 * math.pi / _BAND_ROD[0]
_SHAPE_VELOCITY_TOLERANCE = 5e-4
_SHAPE_CURVATURE_TOLERANCE = 1e-3
_LONGITUDINAL_TOLERANCE = 5e-4
_IDENTITY_TOLERANCE = 1e-12
# solid_fem3d_band_dispersion_exact: the same cell at k0 a = 0.2 pi and k0 +- dk, dk = 1e-2 k0: the centred differences
# (omega+ - omega-) / (2 dk) and (omega+ - 2 omega0 + omega-) / dk^2 of the bending band across h against its v_g and
# curvature at k0, and of the longitudinal band against its v_g (its curvature ~ 3 c0 nu^2 r^2 k is below the
# difference's round-off). Truncation (dk / k)^2 tau k^2 ~ 1e-7, round-off ~ 1e-13 / (dk / k)^2 ~ 1e-9: tolerance 1e-6.
_EXACT_K = 0.2 * math.pi / _BAND_ROD[0]
_EXACT_STEP = 1e-2
_EXACT_RUNS = ('minus', 'centre', 'plus')
_EXACT_TOLERANCE = 1e-6


def _band_spec(wavenumber, title):
    from .selftests_fem3d import _solid_spec
    youngs_modulus, poisson_ratio, density = _BAND_MATERIAL
    material = MaterialSpec('rod', properties=_elastic(youngs_modulus, poisson_ratio, rho=density), selection=['all'])
    return _solid_spec(title, _BAND_ROD, [material], [FeatureSpec(_BAND, 'band_dispersion', [], {'axis': 'x'})],
                       cell=_BAND_STEP,
                       study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _BAND_MODES}),
                       settings={'periodic_x': True, 'bloch_kx': wavenumber})


def _band_rows(results) -> list:
    table = results.result(_SOLID, _BAND)
    return [dict(zip(table['columns'], row)) for row in table['rows']]


def _float32_material():
    """(E, nu, rho) as the float32 MaterialGrid stores them."""
    return tuple(float32_value(value) for value in _BAND_MATERIAL)


def _nearest(rows, frequency) -> dict:
    """The row whose frequency is nearest (in ratio) to `frequency`."""
    return min(rows, key=lambda row: abs(math.log(row['frequency'] / frequency)))


def _bending_expected(radius, wavenumber) -> tuple:
    """(f_EB [Hz], v_g ratio, curvature ratio) of the bending band of gyration radius `radius` (module notes)."""
    youngs_modulus, poisson_ratio, density = _float32_material()
    speed = math.sqrt(youngs_modulus / density)
    shear_factor = 10.0 * (1.0 + poisson_ratio) / (12.0 + 11.0 * poisson_ratio)
    tau = 0.5 * radius ** 2 * (1.0 + 2.0 * (1.0 + poisson_ratio) / shear_factor) * wavenumber ** 2
    return (speed * radius * wavenumber ** 2 / (2.0 * math.pi), (1.0 - 2.0 * tau) / (1.0 - tau),
            (1.0 - 6.0 * tau) / (1.0 - tau))


def _check_band_rod(results_by_name):
    rows = _band_rows(results_by_name['rod'])
    youngs_modulus, poisson_ratio, density = _float32_material()
    speed = math.sqrt(youngs_modulus / density)
    _, width, height = _BAND_ROD
    k = _BAND_K
    errors, tolerances, details = {}, {}, {'rows': rows}
    for name, radius in (('bending across h', height / math.sqrt(12.0)), ('bending across b', width / math.sqrt(12.0))):
        frequency, velocity_ratio, curvature_ratio = _bending_expected(radius, k)
        row = _nearest(rows, frequency)
        omega = 2.0 * math.pi * row['frequency']
        errors[f'{name}: v_g k / (2 omega)'] = abs(row['group_velocity'] * k / (2.0 * omega) / velocity_ratio - 1.0)
        errors[f'{name}: omega\'\' k^2 / (2 omega)'] = abs(row['dispersion_curvature'] * k * k / (2.0 * omega)
                                                          / curvature_ratio - 1.0)
        tolerances[f'{name}: v_g k / (2 omega)'] = _SHAPE_VELOCITY_TOLERANCE
        tolerances[f'{name}: omega\'\' k^2 / (2 omega)'] = _SHAPE_CURVATURE_TOLERANCE
        details[name] = {'row': row, 'f_euler_bernoulli': frequency, 'velocity_ratio': velocity_ratio,
                         'curvature_ratio': curvature_ratio}
        if name == 'bending across h':
            errors['gvd_beta2 = -omega\'\' / v_g^3'] = abs(row['gvd_beta2'] * row['group_velocity'] ** 3
                                                          / -row['dispersion_curvature'] - 1.0)
            tolerances['gvd_beta2 = -omega\'\' / v_g^3'] = _IDENTITY_TOLERANCE
            errors['anomalous (beta2 < 0)'] = 0.0 if row['gvd_beta2'] < 0.0 else math.inf
            tolerances['anomalous (beta2 < 0)'] = 1.0
    stretch = poisson_ratio ** 2 * k * k * (width ** 2 + height ** 2) / 12.0
    longitudinal = _nearest(rows, speed * k / (2.0 * math.pi))
    errors['longitudinal v_g vs Rayleigh-Love'] = abs(longitudinal['group_velocity']
                                                      / (speed * (1.0 + stretch) ** -1.5) - 1.0)
    tolerances['longitudinal v_g vs Rayleigh-Love'] = _LONGITUDINAL_TOLERANCE
    details['longitudinal'] = longitudinal
    errors['wavenumber column'] = max(abs(row['wavenumber'] / k - 1.0) for row in rows)
    tolerances['wavenumber column'] = _IDENTITY_TOLERANCE
    errors['finite rows and gaps'] = 0.0 if all(math.isfinite(row['group_velocity'])
                                                and math.isfinite(row['dispersion_curvature'])
                                                and row['relative_gap'] > 1e-6 for row in rows) else math.inf
    tolerances['finite rows and gaps'] = 1.0
    return scaled_worst_result(errors, tolerances, **details)


def _exact_specs():
    step = _EXACT_STEP * _EXACT_K
    return {run: _band_spec(_EXACT_K + offset * step, f'Self-test: band derivatives of a rod cell ({run})')
            for run, offset in zip(_EXACT_RUNS, (-1.0, 0.0, 1.0))}


def _check_band_exact(results_by_name):
    rows = {run: _band_rows(results_by_name[run]) for run in _EXACT_RUNS}
    youngs_modulus, _, density = _float32_material()
    speed = math.sqrt(youngs_modulus / density)
    k = _EXACT_K
    step = _EXACT_STEP * k
    bending_frequency = _bending_expected(_BAND_ROD[2] / math.sqrt(12.0), k)[0]
    centre = rows['centre']
    bending = centre.index(_nearest(centre, bending_frequency))
    longitudinal = centre.index(_nearest(centre, speed * k / (2.0 * math.pi)))
    errors, tolerances, details = {}, {}, {}
    for name, index in (('bending across h', bending), ('longitudinal', longitudinal)):
        omegas = [2.0 * math.pi * rows[run][index]['frequency'] for run in _EXACT_RUNS]
        velocity = (omegas[2] - omegas[0]) / (2.0 * step)
        errors[f'{name}: v_g vs centred difference'] = abs(centre[index]['group_velocity'] / velocity - 1.0)
        tolerances[f'{name}: v_g vs centred difference'] = _EXACT_TOLERANCE
        details[name] = {'rows': [rows[run][index] for run in _EXACT_RUNS], 'difference_velocity': velocity}
        if name == 'bending across h':
            curvature = (omegas[2] - 2.0 * omegas[1] + omegas[0]) / step ** 2
            errors[f'{name}: curvature vs centred difference'] = abs(centre[index]['dispersion_curvature']
                                                                     / curvature - 1.0)
            tolerances[f'{name}: curvature vs centred difference'] = _EXACT_TOLERANCE
            details[name]['difference_curvature'] = curvature
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_fem3d_kerr_beam: the clamped-clamped beam of solid_fem3d_duffing_beam (L 2 um, 200 x 100 nm, E 250 GPa,
# nu 0.23, rho 3100, builtin P2 tetrahedra of 50 nm, geometric_nonlinearity, no load) with kerr_coefficients of mode 1
# beside its duffing_coefficients: the perturbative kappa (own mode dynamic, the complement statically condensed) is
# the implicit condensation's backbone 3 alpha / (8 k) - 5 beta^2 / (12 k^2) of the same mode and normalisation; the fit
# (q^4, q^5 nuisance terms over samples at nonlinear share 0.1) leaves ~1e-3: tolerance 5e-3. modal_mass equals the
# Duffing table's (the same mode, M and normalisation) and shift_per_energy = 2 kappa / (omega m) to round-off.
_KERR_BEAM_TOLERANCE = 5e-3
_SAME_TOLERANCE = 1e-9


def _kerr_beam_specs():
    from .selftests_duffing import _beam_3d_specs
    specs = _beam_3d_specs()
    spec = specs['beam']
    spec.title = 'Self-test: Kerr coefficient of a clamped-clamped beam on tetrahedra'
    spec.physics[0].features.append(FeatureSpec(_KERR, 'kerr_coefficients', [], {'mode_numbers': [1.0],
                                                                                   'cross_terms': False}))
    return specs


def _check_kerr_beam(results_by_name):
    results = results_by_name['beam']
    duffing_table = results.result(_SOLID, 'duffing')
    duffing = dict(zip(duffing_table['columns'], duffing_table['rows'][0]))
    kerr_table = results.result(_SOLID, _KERR)
    kerr = dict(zip(kerr_table['columns'], kerr_table['rows'][0]))
    omega = 2.0 * math.pi * kerr['frequency']
    errors = {'kappa vs ICE backbone': abs(kerr['kerr_coefficient'] / duffing['backbone_coefficient'] - 1.0),
              'modal mass vs Duffing table': abs(kerr['modal_mass'] / duffing['modal_mass'] - 1.0),
              'shift_per_energy = 2 kappa / (omega m)': abs(kerr['shift_per_energy'] * omega * kerr['modal_mass']
                                                            / (2.0 * kerr['kerr_coefficient']) - 1.0),
              'self row': 0.0 if kerr['resonance_number'] == 1 and kerr['partner'] == 1 else math.inf,
              'units': 0.0 if list(kerr_table['units'][5:10]) == ['1/m^2', 'rad/(s J)', '1/(W m)', 'kg', 'J/m^2']
              else math.inf}
    tolerances = {'kappa vs ICE backbone': _KERR_BEAM_TOLERANCE, 'modal mass vs Duffing table': _SAME_TOLERANCE,
                  'shift_per_energy = 2 kappa / (omega m)': _IDENTITY_TOLERANCE, 'self row': 1.0, 'units': 1.0}
    return scaled_worst_result(errors, tolerances, kerr=kerr, duffing=duffing,
                               warnings=kerr_table.get('warnings'))


# ---- solid_fem3d_kerr_rod (CPU, no model): a uniform rod 0.2 (y) x 0.1 (z) um of 50 nm Kuhn cubes (P2), E 160 GPa, nu
# 0.22, rho 2330. Cell a = 0.5 um periodic along x at k a = pi / 2, mode 1 (bending across h, travelling): its self
# (kappa_T) and counter-propagating (kappa_X) rows. Finite rod L = 2 a = pi / k with roller ends (u_x = 0 on x_lo /
# x_hi: even mirror planes at the antinodes of the standing wave cos(k x)), u_y held on the line x = L / 2, y = b / 2
# and u_z on the line x = L / 2, z = h / 2 (where the bending mode and its quadratic responses, wavenumbers 0 and 2 k,
# vanish by symmetry: they only remove the rigid motions), geometric_nonlinearity on, no load: its mode 1 is the
# standing wave. Items: kappa_X = 2 kappa_T to round-off (static condensation; XPM = 2 SPM); the standing shift per
# stored energy per unit length, shift_per_energy x L, = 3/2 the travelling one (two twins of amplitude B: Delta omega
# / omega = 3 kappa_T B^2 at twice the energy of one; the finite rod's mesh is not mirror symmetric about its ends, so
# its discrete space differs from the cell's standing waves at the discretisation level: tolerance 2e-2), the
# finite rod's perturbative kappa against its implicit-condensation Duffing backbone (5e-3, the fit), the two
# frequencies (2e-3), the phase-sensitive A_1^2 A_-1*^2 coefficient (it survives the averaging at 4 k a = 2 pi but
# vanishes in a translation-invariant rod: a discretisation residue below 5e-2 of kappa_X), gamma_nls = -
# shift_per_energy / v_g^2 to round-off with the sign opposite to kappa, and both modes 1 bending along z.
_KERR_CELL = 0.5 * UM
_KERR_WIDTH = 0.2 * UM
_KERR_HEIGHT = 0.1 * UM
_KERR_STEP = 0.05 * UM
_KERR_MATERIAL = (160e9, 0.22, 2330.0)
_KERR_MODES = 3
_ROUND_OFF_TOLERANCE = 1e-9
_STANDING_TOLERANCE = 2e-2
_FREQUENCY_TOLERANCE = 2e-3
_PHASE_TOLERANCE = 5e-2
_BENDING_SHARE = 0.9   # ||u_z|| / ||u|| of a mode bending along z


def _rod_physics(periods, **settings):
    """SolidMechanicsFEMPhysics3D (P2, cpu) of `periods` rod cells on structured_box_mesh."""
    from .selftests_nonlinear3d import _direct_physics
    length = periods * _KERR_CELL
    edges = tuple(np.linspace(0.0, size, int(round(size / _KERR_STEP)) + 1)
                  for size in (length, _KERR_WIDTH, _KERR_HEIGHT))
    youngs_modulus, poisson_ratio, density = _KERR_MATERIAL
    return _direct_physics(edges, {'youngs_modulus': youngs_modulus, 'poisson_ratio': poisson_ratio, 'rho': density},
                           **settings)


def _hold_standing(physics):
    """Roller ends and the two mid-length lines of the finite rod (module notes)."""
    system = physics.system
    for face in ('x_lo', 'x_hi'):
        system.hold(system.full.face_dofs(system.face_faces(face)), u_x=0.0)
    points = system.full.dof_points()
    tolerance = 1e-3 * _KERR_STEP
    middle = np.abs(points[:, 0] - _KERR_CELL) < tolerance
    on_y = middle & (np.abs(points[:, 1] - 0.5 * _KERR_WIDTH) < tolerance)
    on_z = middle & (np.abs(points[:, 2] - 0.5 * _KERR_HEIGHT) < tolerance)
    if not (on_y.any() and on_z.any()):
        raise RuntimeError('Kerr rod self-test: no dof on the mid-length lines (the mesh needs grid planes there)')
    system.hold(np.flatnonzero(on_y), u_y=0.0)
    system.hold(np.flatnonzero(on_z), u_z=0.0)


def _bends_along_z(physics) -> bool:
    nodal = np.abs(np.asarray(physics.eigen_solve.resonances[0].displacement).reshape(-1, 3))
    return float(np.linalg.norm(nodal[:, 2])) > _BENDING_SHARE * float(np.linalg.norm(nodal))


def _table_rows(table) -> dict:
    return {int(row[1]): dict(zip(table['columns'], row)) for row in table['rows']}


def _check_kerr_rod(_):
    from .duffing import DuffingCoefficients
    from .kerr import KerrCoefficients
    wavenumber = math.pi / (2.0 * _KERR_CELL)
    cell = _rod_physics(1, periodic=(True, False, False), bloch_k=(wavenumber, 0.0, 0.0))
    cell.solve_eigenfrequencies(_KERR_MODES)
    cell_table = KerrCoefficients(_KERR, [1], cross_terms=False, counter_propagating=True).table(cell)
    cell_rows = _table_rows(cell_table)
    travelling, twin = cell_rows[1], cell_rows[-1]
    finite = _rod_physics(2, geometric_nonlinearity=True, nonlinear_tolerance=1e-10, nonlinear_max_iterations=30)
    _hold_standing(finite)
    finite.solve_eigenfrequencies(_KERR_MODES)
    duffing = DuffingCoefficients('duffing', [1], 0.1, 6)
    finite.duffing_features.append(duffing)
    finite.solve_duffing_coefficients()
    duffing_table = duffing.table(finite)
    ice = dict(zip(duffing_table['columns'], duffing_table['rows'][0]))
    finite_table = KerrCoefficients(_KERR, [1], cross_terms=False).table(finite)
    standing = _table_rows(finite_table)[1]
    length = 2.0 * _KERR_CELL
    velocity = travelling['group_velocity']
    errors = {
        'kappa_X / kappa_T - 2': abs(twin['kerr_coefficient'] / travelling['kerr_coefficient'] - 2.0) / 2.0,
        'standing / (3/2 travelling) per energy per length': abs(standing['shift_per_energy'] * length
                                                                 / (1.5 * travelling['shift_per_energy']) - 1.0),
        'perturbative vs ICE (finite rod)': abs(standing['kerr_coefficient'] / ice['backbone_coefficient'] - 1.0),
        'standing vs travelling frequency': abs(standing['frequency'] / travelling['frequency'] - 1.0),
        'phase-sensitive share': twin['phase_coefficient'] / abs(twin['kerr_coefficient']),
        'gamma_nls = -shift / v_g^2': abs(travelling['gamma_nls'] * velocity ** 2 / -travelling['shift_per_energy']
                                          - 1.0),
        'gamma sign opposite to kappa': 0.0 if travelling['gamma_nls'] * travelling['kerr_coefficient'] < 0.0
        else math.inf,
        'mode 1 bends along z (cell, finite)': 0.0 if _bends_along_z(cell) and _bends_along_z(finite) else math.inf}
    tolerances = {'kappa_X / kappa_T - 2': _ROUND_OFF_TOLERANCE,
                  'standing / (3/2 travelling) per energy per length': _STANDING_TOLERANCE,
                  'perturbative vs ICE (finite rod)': _KERR_BEAM_TOLERANCE,
                  'standing vs travelling frequency': _FREQUENCY_TOLERANCE,
                  'phase-sensitive share': _PHASE_TOLERANCE, 'gamma_nls = -shift / v_g^2': _IDENTITY_TOLERANCE,
                  'gamma sign opposite to kappa': 1.0, 'mode 1 bends along z (cell, finite)': 1.0}
    return scaled_worst_result(errors, tolerances, travelling=travelling, twin=twin, standing=standing, ice=ice,
                               warnings=list(cell_table['warnings']) + list(finite_table['warnings']))


# ---- solid_fem3d_band_kerr_refusals (validation only): band_dispersion along a non-periodic axis and with a
# mechanical_loss_factor; kerr_coefficients with stress_stiffening, with geometric_nonlinearity and a boundary load,
# with two periodic axes, counter_propagating without a periodic axis, a mode beyond n_resonances; a stationary study
# warns that the result is missing.
def _refusal_spec(features, study=EIGENFREQUENCY_STUDY, loss=False, **settings):
    from .selftests_fem3d import _solid_spec
    youngs_modulus, poisson_ratio, density = _BAND_MATERIAL
    properties = _elastic(youngs_modulus, poisson_ratio, rho=density)
    if loss:
        properties['mechanical_loss_factor'] = 1e-3
    return _solid_spec('Self-test: band / Kerr refusals', _BAND_ROD, [MaterialSpec('rod', properties=properties,
                                                                                      selection=['all'])],
                       features, cell=_BAND_STEP,
                       study=StudySpec(type=study, settings={'n_resonances': 2} if study == EIGENFREQUENCY_STUDY
                                       else {}), settings=settings)


def _check_refusals(_):
    from ...model.validate import validate
    band = FeatureSpec(_BAND, 'band_dispersion', [], {'axis': 'x'})
    supports = [FeatureSpec('left', 'fixed', ['x_lo'])]

    def kerr(**params):
        return FeatureSpec(_KERR, 'kerr_coefficients', [], {'mode_numbers': [1.0], **params})

    checks = {
        'band off a periodic axis': (_refusal_spec([band]), 'error', 'set periodic_x on'),
        'band with a loss factor': (_refusal_spec([band], loss=True, periodic_x=True, bloch_kx=1e5), 'error',
                                    'needs real modes'),
        'kerr with stress_stiffening': (_refusal_spec(supports + [kerr()], stress_stiffening=True), 'error',
                                        'turn stress_stiffening off'),
        'kerr with a load': (_refusal_spec(supports + [kerr(), FeatureSpec('load', 'boundary_load', ['x_hi'])],
                                           geometric_nonlinearity=True), 'error', 'linearise about the static state'),
        'kerr with two periodic axes': (_refusal_spec([kerr()], periodic_x=True, periodic_y=True, bloch_kx=1e5),
                                        'error', 'at most one periodic axis'),
        'kerr twin without a cell': (_refusal_spec(supports + [kerr(counter_propagating=True)]), 'error',
                                     'counter_propagating needs a Bloch cell'),
        'kerr mode beyond n_resonances': (_refusal_spec(supports + [kerr(mode_numbers=[3.0])]), 'error',
                                          'exceeds the 2 resonance(s)'),
        'stationary study': (_refusal_spec(supports + [kerr()], study=STATIONARY_STUDY), 'warning',
                             'is evaluated only after'),
    }
    errors, tolerances, found = {}, {}, {}
    for name, (spec, level, text) in checks.items():
        issues = validate(spec)
        found[name] = [issue.message for issue in issues if issue.level == level and text in issue.message]
        errors[name], tolerances[name] = (0.0 if found[name] else math.inf), 1.0
    return scaled_worst_result(errors, tolerances, found=found)


BAND_KERR_3D_CASES = (
    SelfTestCase(
        name='solid_fem3d_band_dispersion_rod',
        label='Solid mechanics 3D on tetrahedra: group velocity and dispersion of a periodic rod cell',
        description=('A 1 x 0.2 x 0.1 um rod cell (E 160 GPa, nu 0.22, rho 2330; builtin P2 tetrahedra of 50 nm, CPU) '
                     'periodic along x only (free lateral faces), bloch_kx a = 0.05 pi, band_dispersion of the 4 '
                     'lowest bands: the bending bands across h and across b against omega = C k^2 (1 - tau k^2) '
                     '(Euler-Bernoulli with the Timoshenko / Rayleigh correction tau = r^2 (1 + E / (kappa_s G)) / 2, '
                     'Cowper kappa_s), as the EI-independent ratios v_g k / (2 omega) within '
                     f'{_SHAPE_VELOCITY_TOLERANCE:g} and omega\'\' k^2 / (2 omega) within '
                     f'{_SHAPE_CURVATURE_TOLERANCE:g} (higher-order and anticlastic terms ~1e-4); the longitudinal v_g '
                     f'against Rayleigh-Love c0 (1 + nu^2 k^2 (b^2 + h^2) / 12)^(-3/2) within '
                     f'{_LONGITUDINAL_TOLERANCE:g}; gvd_beta2 = -omega\'\' / v_g^3 (< 0) and the wavenumber column '
                     f'within {_IDENTITY_TOLERANCE:g}; every row finite with a gap. measured = error in tolerance '
                     'units, tolerance 1.'),
        specs=lambda: {'rod': _band_spec(_BAND_K, 'Self-test: group velocity and dispersion of a rod cell')},
        check=_check_band_rod),
    SelfTestCase(
        name='solid_fem3d_band_dispersion_exact',
        label='Solid mechanics 3D on tetrahedra: band derivatives against finite differences of the bands',
        description=('The rod cell of solid_fem3d_band_dispersion_rod at bloch_kx a = 0.2 pi and +- 1 % (three '
                     'eigenfrequency runs on the same mesh): the reported group_velocity of the bending band across h '
                     'and of the longitudinal band against the centred difference of the solved frequencies, and the '
                     'bending dispersion_curvature against the second difference, within '
                     f'{_EXACT_TOLERANCE:g} (exact derivatives of the discrete band: truncation ~1e-7, round-off '
                     '~1e-9). measured = error in tolerance units, tolerance 1.'),
        specs=_exact_specs, check=_check_band_exact, heavy=True),   # 10 s on a 4-core cpu (three runs)
    SelfTestCase(
        name='solid_fem3d_kerr_beam',
        label='Solid mechanics 3D on tetrahedra: Kerr coefficient of a clamped beam against its Duffing backbone',
        description=('The clamped-clamped beam of solid_fem3d_duffing_beam (L 2 um, 200 x 100 nm, '
                     'geometric_nonlinearity, no load) with kerr_coefficients of mode 1 beside duffing_coefficients: '
                     'the perturbative kappa (Green-Lagrange cubic / quartic forms, own mode dynamic, complement '
                     'statically condensed) against the implicit-condensation backbone 3 alpha / (8 k) - 5 beta^2 / '
                     f'(12 k^2) within {_KERR_BEAM_TOLERANCE:g} (the fit\'s truncation), modal_mass against the '
                     'Duffing table within '
                     f'{_SAME_TOLERANCE:g}, shift_per_energy = 2 kappa / (omega m) within {_IDENTITY_TOLERANCE:g}, the '
                     'units. measured = error in tolerance units, tolerance 1.'),
        specs=_kerr_beam_specs, check=_check_kerr_beam, heavy=True),
    SelfTestCase(
        name='solid_fem3d_kerr_rod',
        label='Solid mechanics 3D on tetrahedra: Kerr coefficients of travelling and standing rod waves (no model)',
        description=('CPU, no model: a uniform 0.2 x 0.1 um rod (E 160 GPa, nu 0.22, rho 2330; P2 Kuhn cubes of 50 '
                     'nm). Cell a = 0.5 um periodic along x at k a = pi / 2, the bending wave across h: '
                     f'kappa_X = 2 kappa_T of its counter-propagating twin within {_ROUND_OFF_TOLERANCE:g}; a finite '
                     'rod L = 2 a with roller ends and mid-length line holds (its standing wave cos(k x)): its shift '
                     'per stored energy per unit length = 3/2 the travelling one within '
                     f'{_STANDING_TOLERANCE:g} (mesh not mirror symmetric about the ends), its kappa against the '
                     f'implicit-condensation Duffing backbone within {_KERR_BEAM_TOLERANCE:g}, the two frequencies '
                     f'within {_FREQUENCY_TOLERANCE:g}, the phase-sensitive coefficient of the twin below '
                     f'{_PHASE_TOLERANCE:g} kappa_X (zero in a translation-invariant rod), gamma_nls = '
                     f'-shift_per_energy / v_g^2 within {_IDENTITY_TOLERANCE:g} with the sign opposite to kappa, and '
                     'both modes bending along z. measured = error in tolerance units, tolerance 1.'),
        specs=dict, check=_check_kerr_rod, heavy=True),
    SelfTestCase(
        name='solid_fem3d_band_kerr_refusals',
        label='Solid mechanics 3D: validation of the band_dispersion and kerr_coefficients features',
        description=('Validation only (the rod cell of solid_fem3d_band_dispersion_rod): band_dispersion is an error '
                     'along a non-periodic axis and with a mechanical_loss_factor; kerr_coefficients with '
                     'stress_stiffening, with geometric_nonlinearity and a boundary load, with two periodic axes, '
                     'counter_propagating without a periodic axis and a mode beyond n_resonances; a stationary study '
                     'warns that the result is missing. measured = error in tolerance units, tolerance 1.'),
        specs=dict, check=_check_refusals),
)
