"""CPU self-tests of the library optical data (no model run): the A7 nk_fit (physics/em/material_fit,
materials.effective_material_data: analytic round trip and the library tables) and the library index formulas
(materials.index_formulas, materials.INDEX_FORMULAS) against tabulated reference indices."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import SelfTestCase

# synthetic metal: eps_inf, Drude (omega_p, gamma), Lorentz (delta_eps, omega_0, gamma) [rad/s]; one Lorentz in the
# band (343 nm), one above it (209 nm)
_ROUND_TRIP_EPS_INF = 2.0
_ROUND_TRIP_DRUDE = (1.3e16, 6.0e13)
_ROUND_TRIP_LORENTZ = ((1.5, 5.5e15, 6.0e14), (0.8, 9.0e15, 2.0e15))
_ROUND_TRIP_BAND = (300e-9, 900e-9, 61)   # start, stop [m], samples
_ROUND_TRIP_TOLERANCE = 1e-3
# library material, n_lorentz, fit range [m]; n_bk7 stands for every formula-only (k = 0) library material
_LIBRARY_FITS = (('silver', 2, 400e-9, 900e-9), ('gold', 3, 500e-9, 1000e-9), ('aluminum', 3, 400e-9, 1000e-9),
                 ('silicon', 2, 400e-9, 1000e-9), ('n_bk7', 2, 400e-9, 2000e-9))
_LIBRARY_ERROR_LIMIT = 0.1   # max |eps error| / |eps| a library fit must reach (validation warns above 0.02)
_CONSISTENCY_TOLERANCE = 1e-5   # expanded poles (DrudePole / LorentzPole chi) vs the PoleFit's own error


def _check_nk_fit(results):
    from ...materials import REGISTRY, effective_material_data, fitted_library_poles
    from .definition_common import make_pole
    from .dispersion import complex_permittivity
    from .material_fit import drude_lorentz_permittivity, fit_drude_lorentz, table_samples
    violations = []

    # 1. round trip: model eps -> n, k -> eps -> fit with the same pole count -> eps
    start, stop, count = _ROUND_TRIP_BAND
    wavelengths = np.linspace(start, stop, count)
    omega = 2.0 * math.pi * C0 / wavelengths
    exact = drude_lorentz_permittivity(omega, _ROUND_TRIP_EPS_INF, _ROUND_TRIP_DRUDE, _ROUND_TRIP_LORENTZ)
    root = np.sqrt(exact)   # principal root: Re >= 0, Im <= 0 for lossy eps, i.e. n - j k
    n, k = root.real, -root.imag
    round_trip_eps = (n - 1j * k) ** 2
    conversion_error = float(np.max(np.abs(round_trip_eps - exact) / np.abs(exact)))
    if conversion_error > 1e-12:
        violations.append(f'n, k conversion error {conversion_error:.3g}')
    fit = fit_drude_lorentz(wavelengths, round_trip_eps, len(_ROUND_TRIP_LORENTZ))
    if fit.drude is None:
        violations.append('round trip: the Drude pole was not detected (Re eps < 0 in the band)')
    round_trip_error = fit.relative_error

    # 2. library tables through effective_material_data: passive poles, eps_inf >= 1, the expanded poles reproduce the
    # PoleFit error with the DrudePole / LorentzPole chi of dispersion.complex_permittivity, error below the limit
    library_errors, library_loss_errors, library_poles = {}, {}, {}
    for name, n_lorentz, fit_start, fit_stop in _LIBRARY_FITS:
        entry = {'model': 'nk_fit', 'n_lorentz': n_lorentz, 'wavelength_start': fit_start,
                 'wavelength_stop': fit_stop}
        try:
            properties, poles = effective_material_data(name, {}, [entry])
        except ValueError as exc:
            violations.append(f'{name}: {exc}')
            continue
        library_poles[name] = poles
        if any(value < 0 for pole in poles for key, value in pole.items() if key != 'model'):
            violations.append(f'{name}: a negative pole value (not passive): {poles}')
        drude = [pole for pole in poles if pole['model'] == 'drude']
        eps_inf = drude[0]['eps_inf'] if drude else properties.get('eps_r')
        if eps_inf is None or eps_inf < 1.0:
            violations.append(f'{name}: background eps_inf {eps_inf} missing or below 1')
            continue
        if not drude and name == 'silicon' and properties.get('eps_r') == REGISTRY['silicon'].optical['eps_r']:
            violations.append('silicon: the library eps_r was not replaced by the fitted eps_inf')
        table = REGISTRY[name].nk_table
        samples, target = table_samples(table.wavelengths, table.n, table.k, fit_start, fit_stop)
        built = [(make_pole(pole, float), None) for pole in poles]
        expanded = np.array([complex(complex_permittivity(eps_inf, 0.0, built, 2.0 * math.pi * C0 / wavelength))
                             for wavelength in samples])
        error = float(np.max(np.abs(expanded - target) / np.abs(target)))
        reference = fitted_library_poles(name, n_lorentz, fit_start, fit_stop)   # the cached fit behind the expansion
        library_errors[name] = error
        library_loss_errors[name] = reference.loss_error
        if abs(error - reference.relative_error) > _CONSISTENCY_TOLERANCE:
            violations.append(f'{name}: expanded poles give error {error:.6g}, the fit reports '
                              f'{reference.relative_error:.6g}')
        if error > _LIBRARY_ERROR_LIMIT:
            violations.append(f'{name}: fit error {error:.3g} above {_LIBRARY_ERROR_LIMIT}')
    return {'measured': round_trip_error, 'expected': 0.0, 'error': round_trip_error + len(violations),
            'tolerance': _ROUND_TRIP_TOLERANCE,
            'details': {'round_trip_relative_error': round_trip_error, 'round_trip_loss_error': fit.loss_error,
                        'round_trip_fit': {'eps_inf': fit.eps_inf, 'drude': fit.drude, 'lorentz': fit.lorentz},
                        'library_relative_errors': library_errors, 'library_loss_errors': library_loss_errors,
                        'library_poles': library_poles, 'violations': violations}}


# (library material, optical property, vacuum wavelength [m], reference index, tolerance, reference): tabulated or
# catalogue indices independent of the formula transcription; the tolerance covers the spread between sources (tight
# for glass catalogues, ~0.5 % for semiconductors and films)
_INDEX_REFERENCES = (
    ('n_bk7', 'eps_r', 587.56e-9, 1.51680, 3e-5, 'SCHOTT N-BK7 data sheet n_d'),
    ('n_bk7', 'eps_r', 486.13e-9, 1.52238, 3e-5, 'SCHOTT N-BK7 data sheet n_F'),
    ('n_bk7', 'eps_r', 656.27e-9, 1.51432, 3e-5, 'SCHOTT N-BK7 data sheet n_C'),
    ('silica', 'eps_r', 587.56e-9, 1.4585, 1e-4, 'fused silica n_d (Corning 7980, Heraeus Suprasil)'),
    ('calcium_fluoride', 'eps_r', 587.56e-9, 1.4338, 1e-4, 'CaF2 n_d (crystal suppliers)'),
    ('barium_fluoride', 'eps_r', 589.3e-9, 1.4744, 3e-4, 'BaF2 n_D (crystal suppliers)'),
    ('sapphire_z_cut', 'eps_r', 589.3e-9, 1.7681, 2e-4, 'sapphire n_o at the sodium D line'),
    ('sapphire_z_cut', 'eps_zz', 589.3e-9, 1.7600, 2e-4, 'sapphire n_e at the sodium D line'),
    ('magnesium_fluoride_z_cut', 'eps_r', 589.3e-9, 1.3777, 2e-4, 'MgF2 n_o at the sodium D line'),
    ('magnesium_fluoride_z_cut', 'eps_zz', 589.3e-9, 1.3895, 2e-4, 'MgF2 n_e at the sodium D line'),
    ('rutile_z_cut', 'eps_r', 589.3e-9, 2.613, 5e-3, 'rutile n_omega (mineralogy tables)'),
    ('rutile_z_cut', 'eps_zz', 589.3e-9, 2.909, 5e-3, 'rutile n_epsilon (mineralogy tables)'),
    # Edwards and Lawrence indices as listed by Shoji et al. 1997, Table 5 (congruent)
    ('lithium_niobate_z_cut_cross_section', 'eps_r', 0.852e-6, 2.2491, 1e-3, 'LiNbO3 n_o listed by Shoji et al. 1997'),
    ('lithium_niobate_z_cut_cross_section', 'eps_yy', 0.852e-6, 2.1704, 1e-3, 'LiNbO3 n_e listed by Shoji et al. 1997'),
    ('lithium_niobate_z_cut_cross_section', 'eps_r', 1.313e-6, 2.2200, 1e-3, 'LiNbO3 n_o listed by Shoji et al. 1997'),
    ('lithium_niobate_z_cut_cross_section', 'eps_yy', 1.313e-6, 2.1454, 1e-3,
     'LiNbO3 n_e listed by Shoji et al. 1997'),
    ('lithium_tantalate_z_cut', 'eps_r', 1.558e-6, 2.1186, 1e-3, 'LiTaO3 n_o listed by Casson et al. 2004'),
    ('lithium_tantalate_z_cut', 'eps_zz', 1.558e-6, 2.1224, 1e-3, 'LiTaO3 n_e listed by Casson et al. 2004'),
    ('lithium_tantalate_z_cut', 'eps_r', 632.8e-9, 2.1763, 1e-3, 'LiTaO3 n_o listed by Casson et al. 2004'),
    ('lithium_tantalate_z_cut', 'eps_zz', 632.8e-9, 2.1809, 1e-3, 'LiTaO3 n_e listed by Casson et al. 2004'),
    ('aluminum_nitride_z_cut', 'eps_r', 1.55e-6, 2.12, 1e-2, 'AlN n_o of the AlN photonics literature'),
    ('aluminum_nitride_z_cut', 'eps_zz', 1.55e-6, 2.16, 1e-2, 'AlN n_e of the AlN photonics literature'),
    ('gallium_nitride', 'eps_r', 632.8e-9, 2.38, 1e-2, 'GaN n_o at 633 nm'),
    ('gallium_arsenide', 'eps_r', 1.55e-6, 3.374, 5e-3, 'GaAs at 1.55 um (commonly quoted)'),
    ('indium_phosphide', 'eps_r', 1.55e-6, 3.167, 5e-3, 'InP at 1.55 um (commonly quoted)'),
    ('germanium_4um', 'eps_r', 10.6e-6, 4.0026, 2e-3, 'Ge at 10.6 um (infrared optics suppliers)'),
    ('pmma', 'eps_r', 587.56e-9, 1.4905, 5e-4, 'PMMA n_d (polymer tables)'),
    ('kdp_z_cut_1064nm', 'eps_r', 589.3e-9, 1.5095, 5e-4, 'KDP n_o at the sodium D line (crystal tables)'),
    ('kdp_z_cut_1064nm', 'eps_zz', 589.3e-9, 1.4684, 5e-4, 'KDP n_e at the sodium D line (crystal tables)'),
    ('zinc_germanium_phosphide_z_cut_4um', 'eps_r', 4.0e-6, 3.1223, 5e-3, 'ZnGeP2 n_o at 4 um (crystal suppliers)'),
    ('zinc_germanium_phosphide_z_cut_4um', 'eps_zz', 4.0e-6, 3.1608, 5e-3, 'ZnGeP2 n_e at 4 um (crystal suppliers)'),
    ('gallium_selenide_z_cut', 'eps_r', 10.6e-6, 2.6975, 3e-3, 'GaSe n_o at 10.6 um (crystal suppliers)'),
    ('gallium_selenide_z_cut', 'eps_zz', 10.6e-6, 2.3745, 5e-3, 'GaSe n_e at 10.6 um (crystal suppliers)'),
)
_FORMULA_PROPERTY_TOLERANCE = 1e-4   # |sqrt(library eps) - formula n| at the entry's wavelength (silica: rounded eps_r)
_FORMULA_TABLE_TOLERANCE = 2e-4      # |table n interpolated at the entry's wavelength - formula n|
_AFROMOWITZ_GAAS_TOLERANCE = 5e-3    # relative: Afromowitz x = 0 against the Skauli GaAs formula (independent models)
_AFROMOWITZ_GAAS_WAVELENGTHS = (1.0e-6, 1.3e-6, 1.55e-6)
_DRUDE_DC_TOLERANCE = 1e-3           # relative: indium_tin_oxide sigma_dc against eps0 omega_p^2 / gamma of its pole


def _check_index_formulas(results):
    from ...core.constants import EPS0
    from ...materials import INDEX_FORMULAS, REGISTRY
    from ...materials.index_formulas import afromowitz_algaas
    violations, reference_errors = [], {}

    # 1. formula values against reference indices (the transcription check)
    worst = 0.0
    for name, prop, wavelength, reference, tolerance, source in _INDEX_REFERENCES:
        index = INDEX_FORMULAS[name][1][prop].index(wavelength)
        ratio = abs(index - reference) / tolerance
        reference_errors[f'{name} {prop} {wavelength * 1e9:.2f} nm'] = {
            'formula': index, 'reference': reference, 'tolerance': tolerance, 'source': source}
        worst = max(worst, ratio)

    # 2. library entries against their formulas, formula tables against the formulas, ranges enforced
    for name, (wavelength, formulas) in INDEX_FORMULAS.items():
        material = REGISTRY[name]
        for prop, formula in formulas.items():
            value = (material.optical or {}).get(prop)
            exact = formula.index(wavelength)
            if value is None or abs(math.sqrt(value) - exact) > _FORMULA_PROPERTY_TOLERANCE:
                violations.append(f'{name}: {prop} {value} differs from its formula ({exact ** 2:.6g})')
            for outside in (formula.wavelength_min_um * 0.99e-6, formula.wavelength_max_um * 1.01e-6):
                try:
                    formula.index(outside)
                    violations.append(f'{name}: {prop} formula accepted {outside * 1e6:.4g} um outside its range')
                except ValueError:
                    pass
        table = material.nk_table
        if table is not None and 'eps_r' in formulas:
            formula = formulas['eps_r']
            ends = (table.wavelengths[0] * 1e6, table.wavelengths[-1] * 1e6)
            if (abs(ends[0] / formula.wavelength_min_um - 1.0) > 1e-9
                    or abs(ends[1] / formula.wavelength_max_um - 1.0) > 1e-9):
                violations.append(f'{name}: table range {ends} differs from the formula range')
            if any(k != 0.0 for k in table.k):
                violations.append(f'{name}: a formula table with k != 0')
            interpolated = float(np.interp(wavelength, table.wavelengths, table.n))
            if abs(interpolated - formula.index(wavelength)) > _FORMULA_TABLE_TOLERANCE:
                violations.append(f'{name}: table n {interpolated:.6g} at {wavelength * 1e6:g} um differs from the '
                                  f'formula {formula.index(wavelength):.6g}')

    # 3. every library entry: finite properties, permittivities >= 1
    for name, material in REGISTRY.items():
        for key, value in material.model_properties().items():
            if isinstance(value, list):   # a table property: MaterialTable checked it at import
                continue
            if not math.isfinite(value):
                violations.append(f'{name}: {key} = {value} is not finite')
            elif key in ('eps_r', 'eps_xx', 'eps_yy', 'eps_zz') and value < 1.0:
                violations.append(f'{name}: {key} = {value} below 1')

    # 4. Afromowitz AlGaAs at x = 0 against the Skauli GaAs formula; compositions outside its range refused
    gaas, algaas_zero = INDEX_FORMULAS['gallium_arsenide'][1]['eps_r'], afromowitz_algaas(0.0)
    afromowitz_errors = {f'{wavelength * 1e6:g} um': algaas_zero.index(wavelength) / gaas.index(wavelength) - 1.0
                         for wavelength in _AFROMOWITZ_GAAS_WAVELENGTHS}
    violations += [f'Afromowitz x = 0 vs Skauli GaAs at {key}: {error:.3g}' for key, error in afromowitz_errors.items()
                   if abs(error) > _AFROMOWITZ_GAAS_TOLERANCE]
    for fraction in (-0.1, 0.5):
        try:
            afromowitz_algaas(fraction)
            violations.append(f'afromowitz_algaas accepted x = {fraction}')
        except ValueError:
            pass

    # 5. indium_tin_oxide: its sigma_dc is the DC limit of its (float32-rounded) Drude pole
    pole = REGISTRY['indium_tin_oxide'].dispersion_models()[0]
    drude_dc = EPS0 * pole['omega_p'] ** 2 / pole['gamma']
    sigma_dc = REGISTRY['indium_tin_oxide'].electrical['sigma_dc']
    if abs(sigma_dc / drude_dc - 1.0) > _DRUDE_DC_TOLERANCE:
        violations.append(f'indium_tin_oxide: sigma_dc {sigma_dc:.6g} vs Drude DC limit {drude_dc:.6g}')

    return {'measured': worst, 'expected': 0.0, 'error': worst + len(violations), 'tolerance': 1.0,
            'details': {'reference_errors': reference_errors, 'afromowitz_vs_skauli': afromowitz_errors,
                        'violations': violations}}


MATERIAL_FIT_SELFTEST_CASES = (
    SelfTestCase(
        name='em_nk_fit',
        label='EM tabulated optical data: Drude-Lorentz fit',
        description='CPU check of the nk_fit dispersion model (no model run). Round trip: eps of eps_inf 2 + Drude '
                    '(omega_p 1.3e16, gamma 6e13 rad/s) + Lorentz (1.5, 5.5e15, 6e14) and (0.8, 9e15, 2e15) at 61 '
                    'wavelengths 300-900 nm, converted to n, k ((n - j k)^2, principal root) and back, fitted with '
                    'Drude + 2 Lorentz poles: the exact model is in the search space, so the max |eps error| / |eps| '
                    'must vanish up to the float32 rounding of the pole values and the solver tolerance. Library: '
                    'silver (2 Lorentz, 400-900 nm), gold (3, 500-1000 nm), aluminum (3, 400-1000 nm), silicon (2, '
                    '400-1000 nm) and n_bk7 (2, 400-2000 nm; the table from its dispersion formula, k = 0) '
                    'expanded by materials.effective_material_data must give passive '
                    'poles (all values >= 0), eps_inf >= 1 (silicon: replacing the library eps_r), the PoleFit error '
                    'again through make_pole and dispersion.complex_permittivity (the FDFD / FDTD chi, to 1e-5) and a '
                    'max relative '
                    f'error below {_LIBRARY_ERROR_LIMIT}. error = round-trip error + failed checks; tolerance '
                    f'{_ROUND_TRIP_TOLERANCE}.',
        specs=lambda: {},
        check=_check_nk_fit,
    ),
    SelfTestCase(
        name='em_library_index_formulas',
        label='Library materials: refractive-index formulas',
        description='CPU check of the library dispersion formulas (materials.index_formulas, no model run). The '
                    'formula index of each entry in _INDEX_REFERENCES (glass catalogue n_d / n_F / n_C of N-BK7 to '
                    '3e-5, fused silica and CaF2 n_d to 1e-4, BaF2 n_D 3e-4, sapphire and MgF2 n_o / n_e at 589.3 nm '
                    'to 2e-4, rutile 5e-3, LiNbO3 at 852 and 1313 nm and LiTaO3 at 633 and 1558 nm '
                    '1e-3, AlN at 1.55 um and GaN at 633 nm 1e-2, GaAs and InP at 1.55 um 5e-3, Ge '
                    'at 10.6 um 2e-3, PMMA n_d 5e-4) against the reference: measured = the largest |n - n_ref| / '
                    'tolerance. Checked besides (each failure adds 1 to the error): every INDEX_FORMULAS entry holds '
                    f'its formula values (sqrt of eps_r / eps_zz to {_FORMULA_PROPERTY_TOLERANCE:g}) and refuses '
                    'wavelengths 1 % outside its range; a formula table spans exactly the formula range, has k = 0 '
                    f'and interpolates to the formula at the entry wavelength ({_FORMULA_TABLE_TOLERANCE:g}); every '
                    'library property is finite and every eps_r / eps_xx / eps_yy / eps_zz >= 1; the Afromowitz '
                    'AlGaAs model at x = 0 agrees with the independent Skauli GaAs formula at 1.0, 1.3 and 1.55 um '
                    f'(relative {_AFROMOWITZ_GAAS_TOLERANCE:g}) and refuses x = -0.1 and 0.5; indium_tin_oxide\'s '
                    'sigma_dc is eps0 omega_p^2 / gamma of its Drude pole (relative '
                    f'{_DRUDE_DC_TOLERANCE:g}). tolerance 1.',
        specs=lambda: {},
        check=_check_index_formulas,
    ),
)
