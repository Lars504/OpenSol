"""Self-test checks of the library entries (CPU, no model run): the poles of the dispersive ones against the published
index formulas and independent reference numbers, and the elastic, thermal and strength data of the crystals and
entries. The SelfTestCases that run them live in model.selftests_analytic, which passes its SubChecks.add (materials
imports no model)."""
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
    ('silicon_nitride_dispersive', 5.504e-6, 5.504e-6, 1e-5))
# (entry, [m], n, tolerance): Li's formula at 293 K as refractiveindex.info tabulates it (4 decimals; plus the
# oscillator's 1.1e-3 at 1.2 um), fused silica n_d of the glass catalogues; the others are the formulas by hand
_INDEX_REFERENCES = (
    ('silicon_dispersive', 1.20e-6, 3.5167, 1.3e-3), ('silicon_dispersive', 1.55e-6, 3.4757, 1e-4),
    ('silicon_dispersive', 1.70e-6, 3.4653, 2e-4), ('silica_dispersive', 0.58756e-6, 1.4585, 1e-4),
    ('silica_dispersive', 1.55e-6, 1.444023, 5e-6), ('silicon_nitride_dispersive', 1.55e-6, 1.996280, 5e-6))
# (entry, n_g at 1.55 um, tolerance): n - lambda dn/dlambda of the published formulas, evaluated by hand
_GROUP_INDEX_REFERENCES = (('silicon_dispersive', 3.59903, 1e-4), ('silica_dispersive', 1.46260, 2e-5),
                           ('silicon_nitride_dispersive', 2.03957, 2e-5))


def _merged_poles(name):
    """(background permittivity, pole dicts, [(pole object, None), ...]) of a library entry as the model builder
    merges it."""
    from ..physics.em.materials import DrudePole, LorentzPole
    from . import effective_material_data
    properties, models = effective_material_data(name, {}, None)
    classes = {'drude': DrudePole, 'lorentz': LorentzPole}
    poles = [(classes[model['model']](**{key: value for key, value in model.items() if key != 'model'}), None)
             for model in models]
    drude = [model for model in models if model['model'] == 'drude']
    background = properties.get('eps_r', drude[0]['eps_inf'] if drude else 1.0)
    return background, models, poles


def check_dispersive_materials(add):
    """Every DISPERSIVE_FORMULAS entry: passive undamped poles, Im eps = 0, index and group index."""
    from ..physics.em.dispersion import complex_permittivity
    from . import DISPERSIVE_FORMULAS
    merged = {name: _merged_poles(name) for name in DISPERSIVE_FORMULAS}

    def permittivity(name, wavelength):
        background, _, poles = merged[name]
        return complex(complex_permittivity(background, 0.0, poles, 2.0 * math.pi * C0 / wavelength))

    def index(name, wavelength):
        return math.sqrt(permittivity(name, wavelength).real)

    for name, (background, models, _) in merged.items():
        values = [value for model in models for key, value in model.items() if key != 'model']
        add(f'{name}_passive', background >= 1.0 and min(values) >= 0.0, value=background, poles=models)
        lossless = max(abs(permittivity(name, wavelength).imag) for wavelength in _TELECOM)
        add(f'{name}_lossless', lossless == 0.0, value=lossless)

    for name, start, stop, tolerance in _FORMULA_BOUNDS:
        formula = DISPERSIVE_FORMULAS[name]
        inside = [wavelength for wavelength in _TELECOM if start < wavelength < stop]
        error = max(abs(index(name, wavelength) - formula.index(wavelength)) for wavelength in (start, *inside, stop))
        add(f'{name}_formula_{start * 1e6:g}_{stop * 1e6:g}_um', error <= tolerance, error=error, tolerance=tolerance)

    for name, wavelength, expected, tolerance in _INDEX_REFERENCES:
        value = index(name, wavelength)
        add(f'{name}_index_{wavelength * 1e6:g}_um', abs(value - expected) <= tolerance, value=value,
            expected=expected, tolerance=tolerance)

    for name, expected, tolerance in _GROUP_INDEX_REFERENCES:
        wavelength = 1.55e-6
        slope = ((index(name, wavelength * (1.0 + _RELATIVE_STEP)) - index(name, wavelength * (1.0 - _RELATIVE_STEP)))
                 / (2.0 * _RELATIVE_STEP * wavelength))
        value = index(name, wavelength) - wavelength * slope
        add(f'{name}_group_index', abs(value - expected) <= tolerance, value=value, expected=expected,
            tolerance=tolerance)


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
