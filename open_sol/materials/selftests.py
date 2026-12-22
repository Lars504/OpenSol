"""Self-test checks of the dispersive library entries (CPU, no model run): their poles against the published index
formulas and independent reference numbers. The SelfTestCase that runs them lives in model.selftests_analytic, which
passes its SubChecks.add (materials imports no model)."""
import math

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
