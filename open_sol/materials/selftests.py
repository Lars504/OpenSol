"""Self-test checks of the library entries (CPU, no model run): the poles of the dispersive ones against the published
index formulas and independent reference numbers, the variants with absorption, the elastic, thermal and strength data
of the crystals and entries, and the liquid helium and helium film data. The SelfTestCases that run them live in
model.selftests_analytic, which passes its SubChecks.add (materials imports no model)."""
import math

import numpy as np

from ..core.constants import C0

_TELECOM = tuple(1.2e-6 + 0.05e-6 * step for step in range(11))   # [m]: 1.2-1.7 um
_RELATIVE_STEP = 1e-3   # of the wavelength, central difference of the group index: error (step)^2 x O(0.1)
# (entry, [m], [m], largest |n - formula|): silicon is one oscillator matched at 1.55 um (its deviation is that of the
# two closed forms), silica merges two ultraviolet terms (deviation 1.6e-7 / lambda^6 [um] in eps, higher orders below
# 0.4 um), nitride drops lambda^2 / C of the far-infrared term; float32 pole values add ~1e-7
_FORMULA_BOUNDS = (
    ('silicon_dispersive', 1.2e-6, 1.7e-6, 1.2e-3), ('silicon_dispersive', 1.45e-6, 1.7e-6, 1e-4),
    ('silicon_dispersive', 1.55e-6, 1.55e-6, 1e-6), ('silicon_dispersive', 14.0e-6, 14.0e-6, 2.5e-3),
    ('silica_dispersive', 1.2e-6, 1.7e-6, 1e-6), ('silica_dispersive', 0.4e-6, 0.4e-6, 2e-5),
    ('silica_dispersive', 3.71e-6, 3.71e-6, 1e-6),
    ('silicon_nitride_dispersive', 1.2e-6, 1.7e-6, 1e-6), ('silicon_nitride_dispersive', 0.31e-6, 0.31e-6, 1e-5),
    ('silicon_nitride_dispersive', 5.504e-6, 5.504e-6, 1e-5),
    # uniaxial entries: every axis against its own formula, whose terms the poles are
    *((name, start, stop, 1e-6) for name in (
        'lithium_niobate_x_cut_dispersive', 'lithium_niobate_z_cut_dispersive',
        'lithium_niobate_z_cut_cross_section_dispersive', 'lithium_tantalate_x_cut_dispersive',
        'lithium_tantalate_z_cut_dispersive', 'aluminum_nitride_z_cut_dispersive')
      for start, stop in ((1.2e-6, 1.7e-6), (0.775e-6, 0.775e-6), (3.9e-6, 3.9e-6))),
    ('kdp_z_cut_dispersive', 0.532e-6, 1.5e-6, 1e-6), ('gallium_selenide_z_cut_dispersive', 1.2e-6, 10.6e-6, 1e-6),
    ('zinc_germanium_phosphide_z_cut_dispersive', 2.1e-6, 9.0e-6, 1e-6))
# (entry, [m], n, tolerance[, axis]): Li's formula at 293 K as refractiveindex.info tabulates it (4 decimals; plus the
# oscillator's 1.1e-3 at 1.2 um), fused silica n_d of the glass catalogues; the others are the formulas by hand
_INDEX_REFERENCES = (
    ('silicon_dispersive', 1.20e-6, 3.5167, 1.3e-3), ('silicon_dispersive', 1.55e-6, 3.4757, 1e-4),
    ('silicon_dispersive', 1.70e-6, 3.4653, 2e-4), ('silica_dispersive', 0.58756e-6, 1.4585, 1e-4),
    ('silica_dispersive', 1.55e-6, 1.444023, 5e-6), ('silicon_nitride_dispersive', 1.55e-6, 1.996280, 5e-6),
    # congruent lithium niobate listed by Shoji et al. 1997: which axis holds n_e, and which n_o
    *(row for name, axes in (('lithium_niobate_x_cut_dispersive', 'xyz'), ('lithium_niobate_z_cut_dispersive', 'zxy'),
                             ('lithium_niobate_z_cut_cross_section_dispersive', 'yzx'))
      for row in ((name, 0.852e-6, 2.1704, 1e-3, axes[0]), (name, 0.852e-6, 2.2491, 1e-3, axes[1]),
                  (name, 0.852e-6, 2.2491, 1e-3, axes[2]))))
# (entry, n_g at 1.55 um, tolerance): n - lambda dn/dlambda of the published formulas, evaluated by hand
_GROUP_INDEX_REFERENCES = (('silicon_dispersive', 3.59903, 1e-4), ('silica_dispersive', 1.46260, 2e-5),
                           ('silicon_nitride_dispersive', 2.03957, 2e-5))

# (entry, absorption [1/m] at its absorption_wavelength by hand from the source (dB/m x 0.230259, 4 pi k / lambda,
# 2 pi n / (lambda Q)), relative tolerance); variants that differ from their parent by the absorption, then the others
_VARIANT_ABSORPTION = (
    ('silicon_nitride_annealed', 0.02809, 1e-3), ('silicon_nitride_partially_annealed', 0.3684, 1e-3),
    ('silica_thermal_oxide', 7.368e-4, 1e-3), ('pmma_mitsubishi', 27.48, 1e-3),
    ('lithium_niobate_x_cut_annealed', 0.04605, 1e-3), ('lithium_niobate_x_cut_as_sliced', 0.3454, 1e-3),
    ('indium_phosphide_633nm', 6.102e6, 1e-3))
_PLAIN_ABSORPTION = (
    ('silicon', 4.3e-4, 1e-3), ('silica', 4.605e-5, 1e-3), ('silicon_nitride', 8.09e-3, 2e-3),
    ('lithium_niobate_z_cut', 0.0527, 5e-3), ('lithium_tantalate_z_cut', 0.0921, 1e-3),
    ('lithium_niobate_z_cut_cross_section', 0.0527, 5e-3), ('gallium_arsenide', 6.5, 1e-3),
    ('gallium_nitride', 3.914, 2e-3),
    ('aluminum_nitride_z_cut', 1.059, 2e-3), ('pmma', 29.59, 2e-3), ('calcium_fluoride', 3.21e-3, 5e-3),
    ('barium_fluoride', 9.26e-4, 5e-3), ('magnesium_fluoride_z_cut', 6.58e-4, 5e-3),
    ('sapphire_z_cut', 7.08e-3, 5e-3), ('n_bk7', 0.808, 2e-3), ('water_532nm', 0.0516, 2e-3))


def _merged_poles(name):
    """{axis: (background permittivity, pole dicts, [(pole object, None), ...])} of a library entry as the model
    builder merges it."""
    from ..physics.em.materials import POLE_AXES, DrudePole, LorentzPole
    from . import effective_material_data
    properties, models = effective_material_data(name, {}, None)
    classes = {'drude': DrudePole, 'lorentz': LorentzPole}
    merged = {}
    for axis in POLE_AXES:
        acting = [{key: value for key, value in model.items() if key != 'axis'} for model in models
                  if model.get('axis') in (None, axis)]
        poles = [(classes[model['model']](**{key: value for key, value in model.items() if key != 'model'}), None)
                 for model in acting]
        drude = [model for model in acting if model['model'] == 'drude']
        background = properties.get(f'eps_{axis}{axis}',
                                    properties.get('eps_r', drude[0]['eps_inf'] if drude else 1.0))
        merged[axis] = background, acting, poles
    return merged


def check_dispersive_materials(add):
    """Every DISPERSIVE_FORMULAS entry: passive undamped poles, Im eps = 0, index and group index; then the variants."""
    from ..physics.em.dispersion import complex_permittivity
    from . import DISPERSIVE_FORMULAS
    merged = {name: _merged_poles(name) for name in DISPERSIVE_FORMULAS}

    def permittivity(name, wavelength, axis='x'):
        background, _, poles = merged[name][axis]
        return complex(complex_permittivity(background, 0.0, poles, 2.0 * math.pi * C0 / wavelength))

    def index(name, wavelength, axis='x'):
        return math.sqrt(permittivity(name, wavelength, axis).real)

    for name, axes in merged.items():
        background = min(background for background, _, _ in axes.values())
        models = [model for _, acting, _ in axes.values() for model in acting]
        values = [value for model in models for key, value in model.items() if key != 'model']
        add(f'{name}_passive', background >= 1.0 and min(values) >= 0.0, value=background, poles=models)
        lossless = max(abs(permittivity(name, wavelength, axis).imag) for wavelength in _TELECOM for axis in axes)
        add(f'{name}_lossless', lossless == 0.0, value=lossless)

    for name, start, stop, tolerance in _FORMULA_BOUNDS:
        formulas = DISPERSIVE_FORMULAS[name]
        formulas = formulas if isinstance(formulas, dict) else {'x': formulas}
        inside = [wavelength for wavelength in _TELECOM if start < wavelength < stop]
        error = max(abs(index(name, wavelength, axis) - formula.index(wavelength))
                    for wavelength in (start, *inside, stop) for axis, formula in formulas.items())
        add(f'{name}_formula_{start * 1e6:g}_{stop * 1e6:g}_um', error <= tolerance, error=error, tolerance=tolerance)

    for name, wavelength, expected, tolerance, *axis in _INDEX_REFERENCES:
        value = index(name, wavelength, *axis)
        add('_'.join([name, *axis, f'index_{wavelength * 1e6:g}_um']), abs(value - expected) <= tolerance, value=value,
            expected=expected, tolerance=tolerance)

    for name, expected, tolerance in _GROUP_INDEX_REFERENCES:
        wavelength = 1.55e-6
        slope = ((index(name, wavelength * (1.0 + _RELATIVE_STEP)) - index(name, wavelength * (1.0 - _RELATIVE_STEP)))
                 / (2.0 * _RELATIVE_STEP * wavelength))
        value = index(name, wavelength) - wavelength * slope
        add(f'{name}_group_index', abs(value - expected) <= tolerance, value=value, expected=expected,
            tolerance=tolerance)
    _check_variants(add)


def _check_variants(add):
    """The absorption the entries give a wave against their sources, all other data those of the parent; the families
    of the lists; what variant and an nk_fit refuse."""
    from ..physics.em.dispersion import complex_permittivity
    from . import REGISTRY, base_entry, effective_material_data, library_order, variants_with
    from ._base import variant
    for name, expected, tolerance in (*_VARIANT_ABSORPTION, *_PLAIN_ABSORPTION):
        omega = 2.0 * math.pi * C0 / REGISTRY[name].absorption_wavelength
        properties = effective_material_data(name, {}, None)[0]
        index = np.sqrt(complex(complex_permittivity(properties['eps_r'], properties['sigma_e'], [], omega)))
        absorption = 2.0 * omega / C0 * abs(index.imag)   # of the power
        add(f'{name}_absorption', abs(absorption / expected - 1.0) <= tolerance, value=absorption, expected=expected)
        if (name, expected, tolerance) in _PLAIN_ABSORPTION:
            continue
        parent = effective_material_data(REGISTRY[name].variant_of, {}, None)[0]
        changed = sorted(key for key in {*properties, *parent} if properties.get(key) != parent.get(key))
        add(f'{name}_changes', set(changed) <= {'eps_r', 'sigma_e'}, value=changed)

    order = library_order()
    misplaced = [name for previous, name in zip(order, order[1:]) if REGISTRY[name].variant_of
                 and base_entry(previous) != REGISTRY[name].variant_of]
    add('variants_below_parent', sorted(order) == sorted(REGISTRY) and not misplaced, value=misplaced)
    lossy = variants_with('silicon_nitride_dispersive', 'sigma_e')
    add('variants_with_loss',
        lossy == ['silicon_nitride', 'silicon_nitride_annealed', 'silicon_nitride_partially_annealed'], value=lossy)

    def refused(call, text):
        try:
            call()
        except ValueError as exc:
            return text in str(exc)
        return False
    silica, oxide = REGISTRY['silica'], REGISTRY['silica_thermal_oxide']
    add('second_level_refused', refused(lambda: variant(oxide, 'silica_thermal_oxide_wet', 'x', '', ''), 'variant of'))
    add('same_value_refused', refused(
        lambda: variant(silica, 'silica_x', 'x', '', '', thermal={'k': silica.thermal['k']}), 'equal to that of'))
    add('foreign_name_refused', refused(lambda: variant(silica, 'glass', 'x', '', ''), 'is named'))
    add('table_without_loss_refused', refused(
        lambda: variant(silica, 'silica_x', 'x', '', '', optical={'sigma_e': 1.0}), 'nk_table'))
    add('nk_fit_names_parent', refused(
        lambda: effective_material_data(oxide.name, {}, [{'model': 'nk_fit'}]), "use library 'silica' and set sigma_e"))


# (crystal, model direction, Euler angles [deg], E [GPa]): literature E of silicon along <100>, <110>, <111>
# (Hopcroft, Nix and Kenny 2010); directions of the 'full' axes: x along <110> on both wafers, z the wafer normal
_CRYSTAL_MODULI = (('silicon', 0, (0.0, 0.0, 0.0), 130.0), ('silicon', 0, (45.0, 0.0, 0.0), 169.0),
                   ('silicon', 2, (45.0, 0.0, 0.0), 130.0), ('silicon', 0, (45.0, 54.7356, 0.0), 169.0),
                   ('silicon', 2, (45.0, 54.7356, 0.0), 188.0))
_MODULUS_TOLERANCE = 0.01
_ZENER_RATIOS = (('silicon', 1.56), ('germanium', 1.66), ('gallium_arsenide', 1.83))   # 2 c44 / (c11 - c12), +- 0.02
# entries whose isotropic constants are the Hill average of the crystal of the same name (crystal, entry)
_AVERAGED = (('silicon', 'silicon'), ('germanium', 'germanium'), ('gallium_nitride', 'gallium_nitride'),
             ('aluminum_nitride', 'aluminum_nitride_z_cut'), ('silicon_carbide_4h', 'silicon_carbide_4h'))
_AVERAGE_TOLERANCES = (0.02, 0.01)   # relative E, absolute Poisson ratio
_SYMMETRIC_NAMES = tuple(tuple(f'c{min(i, j) + 1}{max(i, j) + 1}' for j in range(6)) for i in range(6))


def _hill_average(stiffness):
    """(E [Pa], Poisson ratio): mean of the Voigt and Reuss averages of a (6, 6) stiffness."""
    compliance = np.linalg.inv(stiffness)
    bulk, shear = [], []
    for matrix, normal, twist in ((stiffness, 1.0, 1.0), (compliance, 1.0, 0.25)):
        diagonal, coupled = np.trace(matrix[:3, :3]), matrix[0, 1] + matrix[0, 2] + matrix[1, 2]
        bulk.append(normal * (diagonal + 2.0 * coupled))                            # 9 K, 1 / K
        shear.append(diagonal - coupled + 3.0 * twist * np.trace(matrix[3:, 3:]))   # 15 G, 15 / (4 G)
    k, g = 0.5 * (bulk[0] / 9.0 + 1.0 / bulk[1]), 0.5 * (shear[0] / 15.0 + 15.0 / (4.0 * shear[1]))
    return 9.0 * k * g / (3.0 * k + g), (3.0 * k - 2.0 * g) / (2.0 * (3.0 * k + g))


def check_elastic_and_strength_data(add):
    """add(name, passed, value=None, **details) per sub-check of the elastic, thermal and strength data of the crystals
    and library entries: positive definite stiffness, literature moduli along wafer directions, averages, the FR-4
    engineering constants, complete dicts, strengths outside the model properties."""
    from . import REGISTRY
    from .crystal_tensors import CRYSTALS, FULL_AXES, crystal_tensors, model_tensors

    for name in CRYSTALS:
        smallest = float(np.linalg.eigvalsh(crystal_tensors(name)[0]).min())
        add(f'{name}_crystal_stable', smallest > 0.0, value=smallest)
    for crystal, axis, euler, expected in _CRYSTAL_MODULI:
        modulus = 1e-9 / float(np.linalg.inv(model_tensors(crystal, euler, FULL_AXES)[0])[axis, axis])
        add(f"{crystal}_{'xyz'[axis]}_{'_'.join(f'{angle:g}' for angle in euler)}",
            abs(modulus - expected) <= _MODULUS_TOLERANCE * expected, value=modulus, expected=expected)
    for crystal, expected in _ZENER_RATIOS:
        c = CRYSTALS[crystal].stiffness
        ratio = 2.0 * c['c44'] / (c['c11'] - c['c12'])
        add(f'{crystal}_zener_ratio', abs(ratio - expected) <= 0.02, value=ratio, expected=expected)
    for crystal, entry in _AVERAGED:
        youngs, poisson = _hill_average(crystal_tensors(crystal)[0])
        held = REGISTRY[entry].mechanical
        add(f'{entry}_average', abs(held['youngs_modulus'] / youngs - 1.0) <= _AVERAGE_TOLERANCES[0]
            and abs(held['poisson_ratio'] - poisson) <= _AVERAGE_TOLERANCES[1], value=[youngs, poisson])
        add(f'{entry}_density', REGISTRY[entry].model_properties()['rho'] == CRYSTALS[crystal].rho)

    for name, normal in (('fr4_board_z', 2), ('fr4_board_y', 1)):
        held = REGISTRY[name].mechanical
        stiffness = np.array([[held.get(entry, 0.0) for entry in row] for row in _SYMMETRIC_NAMES])
        compliance = np.linalg.inv(stiffness)
        plane = [axis for axis in range(3) if axis != normal]
        first, second = plane
        constants = [1.0 / compliance[first, first], 1.0 / compliance[second, second], 1.0 / compliance[normal, normal],
                     -compliance[first, second] / compliance[first, first],
                     -compliance[first, normal] / compliance[first, first], stiffness[3 + normal, 3 + normal]]
        expected = [16.9e9, 16.9e9, 7.4e9, 0.11, 0.39, 7.6e9]   # E_1, E_2, E_3, nu_12, nu_13, G_12
        error = max(abs(value / reference - 1.0) for value, reference in zip(constants, expected))
        expansion = [held[f'alpha_{axis}{axis}'] for axis in 'xyz']
        add(f'{name}_engineering_constants', error < 1e-12 and np.linalg.eigvalsh(stiffness).min() > 0.0
            and int(np.argmax(expansion)) == normal, value=error)

    for name, material in REGISTRY.items():
        held = material.mechanical or {}
        if ('youngs_modulus' in held) != ('poisson_ratio' in held):
            add(f'{name}_elastic_pair', False)
        elif 'youngs_modulus' in held and not (held['youngs_modulus'] > 0.0 and -1.0 < held['poisson_ratio'] < 0.5):
            add(f'{name}_elastic_range', False, value=[held['youngs_modulus'], held['poisson_ratio']])
        if material.thermal and not {'k', 'rho', 'cp_'} <= set(material.thermal):
            add(f'{name}_thermal_complete', False, value=sorted(material.thermal))
    strengths = [name for name, material in REGISTRY.items() if material.strength is not None]
    leaked = [name for name in strengths if any(key.endswith('_strength') for key in REGISTRY[name].model_properties())]
    add('strength_data', bool(strengths) and not leaked, value=len(strengths), leaked=leaked)


# Rows of the tables of Donnelly and Barenghi, J. Phys. Chem. Ref. Data 27, 1217 (1998); the table module holds splines
# of them, so a wrong digit there shows here
_HELIUM_TABLES = (   # (function of helium_data, factor to the unit of the row, tolerance, relative?, {T [K]: value})
    ('superfluid_fraction', 1.0, 1.5e-3, False, {0.85: 0.998, 0.9: 0.997, 0.95: 0.995, 1.0: 0.993, 1.15: 0.981,
                                                 1.25: 0.966, 1.3: 0.955, 1.35: 0.942, 1.45: 0.909, 1.5: 0.889,
                                                 1.8: 0.687, 1.85: 0.636, 2.14: 0.158, 2.15: 0.128, 2.16: 0.093}),
    # Table 8.3: entropy from fountain pressure, measured apart from the specific heat that helium_data integrates
    # [J/(g K)]
    ('entropy', 1e-3, 3e-2, True, {1.2: 0.05059, 1.3: 0.08397, 1.4: 0.1310, 1.5: 0.1940, 1.6: 0.2815, 1.7: 0.3972,
                                   1.8: 0.5429, 1.95: 0.8319, 2.0: 0.9561, 2.05: 1.099}),
    ('surface_tension', 1.0, 2e-3, True, {0.1: 3.544e-4, 1.1: 3.451e-4, 1.2: 3.426e-4, 1.5: 3.322e-4}),
    ('vapour_pressure', 1.0, 2e-3, True, {0.65: 0.1101, 0.7: 0.2923, 0.75: 0.6893}),
    # Table 16.3 [J/mol]; 0.5 K: end of the ideal-vapour formula
    ('latent_heat', 4.002602e-3, 5e-4, True, {0.5: 70.24, 1.0: 80.33, 1.5: 89.35, 1.8: 92.72, 2.0: 93.07, 2.1: 92.27}))
# ITS-90 temperature of the vapour pressure p [Pa] of helium-4 below the lambda point (1.25-2.1768 K):
# T = sum A_i ((ln p - 5.6) / 2.9)^i, the definition of the scale (A_0 first)
_ITS90 = (1.392408, 0.527153, 0.166756, 0.050988, 0.026514, 0.001975, -0.017976, 0.005409, 0.013259)
_HELIUM_FUNCTIONS = ('density', 'superfluid_fraction', 'excitation_normal_fraction', 'entropy', 'phonon_entropy',
                     'specific_heat', 'latent_heat', 'vapour_pressure', 'surface_tension', 'surface_heat_capacity',
                     'first_sound_speed')


def _refused(function, *arguments):
    try:
        function(*arguments)
    except ValueError:
        return True
    return False


def check_film_data(add):
    """add(name, passed, value=None, **details) per sub-check of the liquid helium functions
    (physics.superfluid.helium_data), the entry helium_4, the van der Waals coefficients alpha_vdw and the
    low-temperature laws of silicon and silica glass."""
    from ..core.constants import K_B
    from ..physics.superfluid import helium_data
    from . import REGISTRY
    from .cryogenic_solids import silica_glass_conductivity, silica_glass_specific_heat, silicon_specific_heat

    for name, factor, tolerance, relative, rows in _HELIUM_TABLES:
        expected = np.array(list(rows.values()))
        values = factor * getattr(helium_data, name)(np.array(list(rows)))
        errors = np.abs(values - expected) / (expected if relative else 1.0)
        add(f'{name}_table', float(errors.max()) <= tolerance, value=float(errors.max()), tolerance=tolerance,
            worst_temperature=list(rows)[int(np.argmax(errors))])

    temperatures = np.array([1.25, 1.4, 1.5, 1.8, 2.0, 2.15])
    scale = np.polynomial.polynomial.polyval((np.log(helium_data.vapour_pressure(temperatures)) - 5.6) / 2.9, _ITS90)
    error = float(np.abs(scale - temperatures).max())
    add('vapour_pressure_its90', error <= 5e-4, value=error)
    # ideal-vapour range: Clausius-Clapeyron, d ln p / dT = L / (R T^2), ties p, L and s together
    cold, step = np.array([0.3, 0.45, 0.6]), 1e-3
    slope = np.log(helium_data.vapour_pressure(cold + step) / helium_data.vapour_pressure(cold - step)) / (2.0 * step)
    clapeyron = slope * helium_data.SPECIFIC_GAS_CONSTANT * cold ** 2 / helium_data.latent_heat(cold)
    add('clausius_clapeyron', float(np.abs(clapeyron - 1.0).max()) <= 1e-3, value=float(np.abs(clapeyron - 1.0).max()))
    for temperature, tolerance in ((0.005, 1e-2), (0.1, 3e-2)):   # measured specific heat against the speed of sound
        ratio = float(helium_data.entropy(temperature) / helium_data.phonon_entropy(temperature))
        add(f'phonon_entropy_{temperature:g}_K', abs(ratio - 1.0) <= tolerance, value=ratio)

    zero = [float(getattr(helium_data, name)(0.0)) for name in
            ('entropy', 'specific_heat', 'vapour_pressure', 'excitation_normal_fraction', 'surface_heat_capacity')]
    add('zero_temperature', zero == [0.0] * 5 and float(helium_data.superfluid_fraction(0.0)) == 1.0, value=zero)
    grid = np.linspace(0.0, helium_data.T_MAX, 2171)
    add('superfluid_fraction_falls', bool(np.all(np.diff(helium_data.superfluid_fraction(grid)) <= 0.0)))
    for name, limits in (('density', (1.344,)), ('superfluid_fraction', (1.2,)), ('vapour_pressure', (0.65, 0.85)),
                         ('specific_heat', (0.01,)), ('entropy', (0.01,)), ('latent_heat', (0.5, 0.7)),
                         ('surface_heat_capacity', (0.3, 0.5))):
        function = getattr(helium_data, name)
        jump = max(abs(float(function(limit + 1e-9) / function(limit - 1e-9)) - 1.0) for limit in limits)
        add(f'{name}_continuous', jump <= 2e-6, value=jump)
    # surface: sigma(0) - sigma(T) = int (T - t) C_s(t) / t dt, across the passage from ripples to the table
    warm = grid[1:1001]
    fall = float(np.trapezoid((1.0 - warm) * helium_data.surface_heat_capacity(warm) / warm, warm))
    ratio = fall / float(helium_data.surface_tension(0.0) - helium_data.surface_tension(1.0))
    add('surface_heat_capacity_tension', abs(ratio - 1.0) <= 0.04, value=ratio)
    for name in _HELIUM_FUNCTIONS:
        function = getattr(helium_data, name)
        add(f'{name}_range', all(_refused(function, value) for value in (-0.1, 2.2, math.nan, [1.0, 3.0]))
            and np.all(np.isfinite(function(grid))) and np.shape(function(grid)) == grid.shape)
    heights = np.array([[2e-9], [2e-8]])
    add('superfluid_fraction_thickness', _refused(helium_data.superfluid_fraction, 1.0, 0.0)
        and np.shape(helium_data.superfluid_fraction(np.array([0.5, 1.0, 1.5]), heights)) == (2, 3))

    helium = REGISTRY['helium_4']
    held = helium.model_properties()
    for key, function in (('rho', helium_data.density), ('sound_speed', helium_data.first_sound_speed),
                          ('surface_tension', helium_data.surface_tension)):
        ratio = held[key] / float(function(1.0))
        add(f'helium_4_{key}', abs(ratio - 1.0) <= 5e-4, value=ratio)
    add('helium_4_no_conduction', helium.thermal is None and not {'k', 'cp', 'alpha_vdw'} & set(held))
    coefficients = {name: material.film['alpha_vdw'] for name, material in REGISTRY.items()
                    if 'alpha_vdw' in (material.film or {})}
    add('alpha_vdw_range', bool(coefficients) and all(1e-24 < value < 1e-23 for value in coefficients.values()),
        value=len(coefficients))
    for plain, others in (('silica', ('silica_dispersive',)),
                          ('silicon', ('silicon_dispersive', 'silicon_p_doped', 'silicon_n_doped'))):
        add(f'{plain}_alpha_vdw_variants', all(coefficients.get(name) == coefficients[plain] for name in others))
    # 26.8 K layers^3 of 0.36 nm, the unit conversion written in silica.py
    converted = 26.8 * K_B * 0.36e-9 ** 3 / helium_data.HELIUM_4_MASS
    add('alpha_vdw_units', abs(converted / coefficients['silica'] - 1.0) <= 5e-3, value=converted)
    heat = float(silicon_specific_heat(2.0))
    add('silicon_specific_heat', abs(heat / (8.0 * 2.690e-4) - 1.0) <= 1e-3 and _refused(silicon_specific_heat, 5.0),
        value=heat)
    glass = [float(law(0.284)) for law in (silica_glass_conductivity, silica_glass_specific_heat)]
    add('silica_glass', all(abs(value / table - 1.0) <= 0.03 for value, table in zip(glass, (1.6e-3, 3.4e-4)))
        and _refused(silica_glass_conductivity, 5.0) and _refused(silica_glass_specific_heat, 0.0), value=glass)
