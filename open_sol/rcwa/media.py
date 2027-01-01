"""Permittivity of the RCWA media per vacuum wavelength: Medium (a constant, a library entry of open_sol.materials or a
callable) in the package exp(+j omega t) convention (lossy: Im eps < 0), and the conversion to the solver's internal
exp(-i omega t) convention.

Library 'model' data follow the builder's rule: background = the optical eps_r, else the first Drude eps_inf, else 1;
minus j sigma_e / (omega eps0); plus every Drude / Lorentz pole chi(omega). Library 'table' data interpolate the
entry's n, k table linearly in wavelength (no pole fit). Anisotropic library entries (eps_xx / eps_yy / eps_zz) are
refused: the RCWA layers are isotropic."""
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from ..core.constants import C0, EPS0
from ..core.model_check import SCRIPT_STRICT

LIBRARY_DATA = ('model', 'table')
_ANISOTROPIC_KEYS = ('eps_xx', 'eps_yy', 'eps_zz', 'eps_xy')
_GAIN_TOLERANCE = 1e-12   # Im eps > this x |eps| (package convention) is gain
LAYER_GAIN = ('the permittivity is used as given: linear gain that neither saturates nor lases. The efficiencies are '
              'those of the steady state, which means nothing above the lasing threshold of the stack; an absorbing '
              'medium typed with Im eps > 0 would amplify here')
SUBSTRATE_GAIN = (LAYER_GAIN + '. Transmitted orders leave the stack (Re k_z > 0) and grow into the substrate, '
                  'evanescent ones decay; near grazing the choice, and so the efficiencies, are ambiguous')


@dataclass(frozen=True, eq=False)
class Medium:
    """A material of an RCWA stack: `function(wavelength [m]) -> complex relative permittivity` (package convention,
    lossy Im < 0) and a name for messages; absorption_gap(wavelengths [m]) -> what its absorption lacks, '' when nothing
    (None: nothing known, no message)."""
    name: str
    function: Callable
    absorption_gap: Callable | None = None

    def permittivity(self, wavelength) -> complex:
        """Relative permittivity at the vacuum wavelength [m]; ValueError when it is not a finite number."""
        try:
            value = complex(self.function(float(wavelength)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"medium '{self.name}': permittivity at {float(wavelength):g} m is not a complex number "
                             f'({exc})') from None
        if not (math.isfinite(value.real) and math.isfinite(value.imag)):
            raise ValueError(f"medium '{self.name}': permittivity at {float(wavelength):g} m is {value!r}")
        return value


def constant(permittivity, name=None) -> Medium:
    """Medium of a wavelength-independent relative permittivity (complex; lossy Im < 0). A real number other
    than that of a gas gives no absorption, which a solve warns of; a complex one says what is meant (2.1 + 0j: no
    loss)."""
    value = complex(permittivity)
    if not (math.isfinite(value.real) and math.isfinite(value.imag)):
        raise ValueError(f'constant permittivity must be finite, got {permittivity!r}')
    given = isinstance(permittivity, (complex, np.complexfloating)) or abs(value - 1.0) <= 0.01
    return Medium(name if name is not None else f'eps={permittivity:g}', lambda wavelength: value,
                  None if given else lambda wavelengths: 'no absorption given (a real permittivity)')


def library(name, data='model', model_check=SCRIPT_STRICT) -> Medium:
    """Medium of library material `name` (open_sol.materials.REGISTRY): data 'model' evaluates its optical dict and
    Drude / Lorentz poles (the values the EM solvers use), 'table' interpolates its tabulated n, k (only entries with
    an nk_table, a formula table with k = 0 completed by the library sigma_e; outside the
    tabulated wavelengths model_check.refuse, overridden: n, k of the nearest table end)."""
    from .. import materials   # inside the function: open_sol.materials imports physics.em
    if data not in LIBRARY_DATA:
        raise ValueError(f"library data must be one of {LIBRARY_DATA}, got {data!r}")
    if name not in materials.REGISTRY:
        raise ValueError(f'unknown library material {name!r}; known: {sorted(materials.REGISTRY)}')
    material = materials.REGISTRY[name]

    def absorption_gap(wavelengths):
        return materials.absorption_gap_text(name, wavelengths, table=data == 'table')
    optical = material.optical or {}
    sigma_e = float(optical.get('sigma_e', 0.0))
    anisotropic = [key for key in _ANISOTROPIC_KEYS if key in optical]
    if anisotropic:
        raise ValueError(f"library material '{name}' is anisotropic ({', '.join(anisotropic)}): RCWA layers are "
                         f'isotropic, give a constant permittivity per layer instead')
    if data == 'table':
        table = material.nk_table
        if table is None:
            tabulated = sorted(key for key, entry in materials.REGISTRY.items() if entry.nk_table is not None)
            raise ValueError(f"library material '{name}' has no n, k table; tabulated: {tabulated}")
        wavelengths = np.asarray(table.wavelengths, dtype=np.float64)
        n_values = np.asarray(table.n, dtype=np.float64)
        k_values = np.asarray(table.k, dtype=np.float64)
        missing_sigma = sigma_e if materials.table_without_absorption(material) else 0.0

        def tabulated_permittivity(wavelength):
            if not wavelengths[0] <= wavelength <= wavelengths[-1]:
                end = 0 if wavelength < wavelengths[0] else -1
                model_check.refuse(
                    f"wavelength {wavelength * 1e9:.6g} nm is outside the n, k table of '{name}' "
                    f'({wavelengths[0] * 1e9:.6g}-{wavelengths[-1] * 1e9:.6g} nm)',
                    f"the table's end value is held (n = {n_values[end]:.4g}, k = {k_values[end]:.4g} of "
                    f'{wavelengths[end] * 1e9:.6g} nm) at every wavelength beyond it, without dispersion; the real '
                    'index can differ strongly, most for metals and near an absorption edge',
                    key=('n, k table', name, end))
            n = np.interp(wavelength, wavelengths, n_values)
            k = np.interp(wavelength, wavelengths, k_values)
            return complex((n - 1j * k) ** 2) - 1j * missing_sigma * wavelength / (2.0 * math.pi * C0 * EPS0)
        return Medium(f'{name} (table)', tabulated_permittivity, absorption_gap)
    poles = material.dispersion_models()
    if any(pole.get('axis') is not None for pole in poles):
        raise ValueError(f"library material '{name}' is anisotropic (its poles act along single axes): RCWA layers are "
                         'isotropic, give a function of the wavelength that returns n^2 along the axis the light sees '
                         "(the IndexFormula of the material's module has .index(wavelength))")
    if 'eps_r' in optical:
        background = float(optical['eps_r'])
    else:
        drude = [pole for pole in poles if pole['model'] == 'drude']
        background = float(drude[0].get('eps_inf', 1.0)) if drude else 1.0

    def model_permittivity(wavelength):
        omega = 2.0 * math.pi * C0 / wavelength
        value = complex(background) - 1j * sigma_e / (omega * EPS0)
        for pole in poles:
            if pole['model'] == 'drude':
                value += -pole['omega_p'] ** 2 / (omega ** 2 - 1j * pole['gamma'] * omega)
            elif pole['model'] == 'lorentz':
                omega_0 = pole['omega_0']
                value += pole['delta_eps'] * omega_0 ** 2 / (omega_0 ** 2 - omega ** 2 + 1j * pole['gamma'] * omega)
            else:
                raise ValueError(f"library material '{name}': unsupported dispersion model {pole['model']!r}")
        return value
    return Medium(name, model_permittivity, absorption_gap)


def as_medium(spec) -> Medium:
    """Medium of a spec: a Medium, a library name (model data), a number (constant permittivity) or a callable
    wavelength [m] -> permittivity."""
    if isinstance(spec, Medium):
        return spec
    if isinstance(spec, str):
        return library(spec)
    if isinstance(spec, bool):
        raise TypeError(f'a medium is a Medium, library name, number or callable, got {spec!r}')
    if isinstance(spec, (int, float, complex, np.number)):
        return constant(spec)
    if callable(spec):
        return Medium(getattr(spec, '__name__', 'function'), spec)
    raise TypeError(f'a medium is a Medium, library name, number or callable, got {type(spec).__name__}')


def internal_permittivity(value, what, model_check=SCRIPT_STRICT, consequence=LAYER_GAIN, key=None) -> np.ndarray:
    """The solver's exp(-i omega t) permittivity (complex conjugate; lossy Im > 0) of package-convention values;
    model_check.refuse (consequence, key) for gain (Im eps > 0 in the package convention)."""
    value = np.asarray(value, dtype=np.complex128)
    gain = value.imag > _GAIN_TOLERANCE * np.maximum(np.abs(value), 1.0)
    if np.any(gain):
        worst = value[gain].flat[np.argmax(value[gain].imag)]
        model_check.refuse(f'{what}: gain medium (Im eps > 0, e.g. {worst:g}; the convention is exp(+j omega t): an '
                           'absorbing medium has Im eps < 0)', consequence, key)
    return np.conj(value)
