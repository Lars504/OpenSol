"""Planar thin-film stacks for the transfer-matrix solver (host numpy): Layer and Stack records, the complex refractive
index of every medium per vacuum wavelength (numbers, callables or library materials through open_sol.materials) and
the quarter-wave design helpers (antireflection layer, Bragg mirror).

Index convention: the package's exp(+j omega t) time dependence, so an absorbing medium has N = n - j k with k >= 0
(Im N <= 0, Im eps <= 0); `nk(n, k)` builds it. A positive imaginary part (gain, or an index typed in the exp(-i omega
t) convention n + i k) is refused unless model_check overrides it. Lengths and vacuum wavelengths are in metres, angles
in radians."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import C0, EPS0
from ..core.model_check import SCRIPT_STRICT, reported_elsewhere

INDEX_SOURCES = ('auto', 'table', 'model')   # library_index sources (library_index docstring)
_POLE_MODELS = ('drude', 'lorentz')
SMALL_AMBIENT_LOSS = 1e-3   # k / n of the ambient up to which its real index is used with a warning; above: refused
TRANSPARENT_AMBIENT = 5e-7  # k / n up to which there is no warning (a loss tangent of 1e-6, transparent glasses)
_GAIN = ('the index is used as given: linear gain that neither saturates nor lases. An absorbing medium typed as n + '
         'j k instead of n - j k would amplify here')
LAYER_GAIN = (_GAIN + '. R, T and the negative absorption are those of the steady state, which means nothing above the '
              'lasing threshold of the stack (or once a round trip through an incoherent layer gains power)')
SUBSTRATE_GAIN = (_GAIN + '. The transmitted wave is the one that leaves the stack (Re k_z > 0) and grows into the '
                  'substrate; beyond the critical angle the decaying one. Near that angle the choice, and so R, is '
                  'ambiguous')
AMBIENT_GAIN = ('the real index of the ambient is used, so R, T and the layer absorption are those of a lossless '
                'ambient. An absorbing medium typed as n + j k instead of n - j k has the same result here')


# consequence of a medium without an absorption that holds, and the ways out
_NO_ABSORPTION = ('the absorbed share and R + T are not those of the material. Pass its index with a measured '
                  'extinction, nk(n, k), or nk(n, 0) where no loss is meant')


def nk(n, k=0.0, model_check=SCRIPT_STRICT):
    """Complex refractive index n - j k [1] of index n and extinction coefficient k >= 0 (the package convention:
    exp(+j omega t), absorbing Im < 0; model_check decides on k < 0, gain); numpy arrays broadcast."""
    n = np.asarray(n, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    if not (np.all(np.isfinite(n)) and np.all(np.isfinite(k))):
        raise ValueError(f'nk needs finite n and k, got n={n!r}, k={k!r}')
    if np.any(k < 0.0):
        model_check.refuse(f'nk needs k >= 0 (k is the extinction coefficient), got k={k!r}',
                           'the index n - j k has Im > 0: a medium with gain, which the solver judges once more')
    value = n - 1j * k
    return complex(value) if value.ndim == 0 else value


def _wavelength_array(wavelengths):
    """1D float64 copy of vacuum wavelengths [m] (finite, > 0); a scalar becomes one entry."""
    values = np.atleast_1d(np.asarray(wavelengths, dtype=np.float64))
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f'wavelengths must be a number or a non-empty 1D array [m], got shape {values.shape}')
    if not np.all(np.isfinite(values) & (values > 0.0)):
        raise ValueError('wavelengths must be finite and > 0 (vacuum wavelengths in metres)')
    return values


def library_index(name, wavelengths, source='auto', model_check=SCRIPT_STRICT, absorption=True):
    """Complex index n - j k (complex128, one per vacuum wavelength [m]) of library material `name`.

    source 'table': linear interpolation of the material's tabulated n, k (Material.nk_table, a formula table with k = 0
    completed by the library sigma_e; ValueError without a table; outside its range model_check.refuse, overridden: n,
    k of the nearest table end). 'model': the
    permittivity an EM model of that material gets, eps_r (else the first Drude eps_inf, else 1) - j sigma_e / (omega
    eps0) + the library dispersion poles at omega = 2 pi c / wavelength; without poles this is the library's 1.55 um
    constant at every wavelength. 'auto': 'table' when the material has a table covering every requested wavelength,
    'model' when it has none or the table covers none of them; a table covering only part of them is refused (choose the
    source explicitly: a silent switch inside one sweep would make a step), overridden: 'table'. Anisotropic (eps_xx /
    eps_yy / eps_zz differing from eps_r), magnetic (mu_r != 1) and gyrotropic materials raise in 'model': this solver
    is isotropic and non-magnetic. Absorption data that lack or belong to another wavelength warn; absorption False:
    only the real part counts, no such warning."""
    if source not in INDEX_SOURCES:
        raise ValueError(f"library_index source must be one of {', '.join(INDEX_SOURCES)}, got {source!r}")
    from ..materials import REGISTRY, absorption_gap_text, effective_material_data
    if not isinstance(name, str) or name not in REGISTRY:
        raise ValueError(f'unknown library material {name!r}; known: {sorted(REGISTRY)}')
    wavelengths = _wavelength_array(wavelengths)
    # the merged data also validates the entry and runs materials code (selftest dependency on the library folder)
    properties, poles = effective_material_data(name, {}, None)
    table = REGISTRY[name].nk_table
    if source == 'auto':
        if table is None:
            source = 'model'
        else:
            low, high = float(table.wavelengths[0]), float(table.wavelengths[-1])
            inside = (wavelengths >= low * (1.0 - 1e-12)) & (wavelengths <= high * (1.0 + 1e-12))
            if np.all(inside):
                source = 'table'
            elif not np.any(inside):
                source = 'model'
            else:
                model_check.refuse(f"library material '{name}': its n, k table covers {low * 1e9:.6g}-"
                                   f'{high * 1e9:.6g} nm, only part of the requested {wavelengths.min() * 1e9:.6g}-'
                                   f"{wavelengths.max() * 1e9:.6g} nm; pass source 'table' (inside the table only) or "
                                   f"'model' (the EM model data) explicitly", _held_text(table, wavelengths))
                source, model_check = 'table', reported_elsewhere()
    gap = absorption_gap_text(name, wavelengths, table=source == 'table')
    if gap and absorption:
        model_check.warn(f"library material '{name}': {gap}", _NO_ABSORPTION, key=('absorption', name))
    if source == 'table':
        return _table_index(name, table, wavelengths, model_check)
    return _model_index(name, properties, poles, wavelengths)


def _held_text(table, wavelengths):
    """Consequence of using an NkTable outside its range: the end values np.interp holds for the wavelengths [m]."""
    held = [f'n = {table.n[end]:.4g}, k = {table.k[end]:.4g} of {table.wavelengths[end] * 1e9:.6g} nm {side} it'
            for end, side, outside in ((0, 'below', wavelengths.min() < table.wavelengths[0]),
                                       (-1, 'above', wavelengths.max() > table.wavelengths[-1])) if outside]
    return (f"the table's end value is held ({'; '.join(held)}), without dispersion there; the real index can differ "
            'strongly, most for metals and near an absorption edge')


def _table_index(name, table, wavelengths, model_check):
    """Linearly interpolated n - j k of an NkTable; ValueError without one, model_check.refuse outside its range
    (overridden: the nearest end value)."""
    if table is None:
        raise ValueError(f"library material '{name}' has no n, k table; use source 'model'")
    table_wavelengths = np.asarray(table.wavelengths, dtype=np.float64)
    low, high = float(table_wavelengths[0]), float(table_wavelengths[-1])
    if wavelengths.min() < low * (1.0 - 1e-12) or wavelengths.max() > high * (1.0 + 1e-12):
        model_check.refuse(f"library material '{name}': wavelengths {wavelengths.min() * 1e9:.6g}-"
                           f'{wavelengths.max() * 1e9:.6g} nm leave its n, k table ({low * 1e9:.6g}-'
                           f'{high * 1e9:.6g} nm, {table.reference})', _held_text(table, wavelengths))
    from ..materials import REGISTRY, table_without_absorption
    n = np.interp(wavelengths, table_wavelengths, np.asarray(table.n, dtype=np.float64))
    k = np.interp(wavelengths, table_wavelengths, np.asarray(table.k, dtype=np.float64))
    if table_without_absorption(REGISTRY[name]):   # the measured sigma_e beside an index formula: k = sigma / (2 n ..)
        k = REGISTRY[name].optical['sigma_e'] * wavelengths / (4.0 * math.pi * C0 * EPS0 * n)
    return n - 1j * k


def _model_index(name, properties, poles, wavelengths):
    """n - j k of the EM model data (properties and pole dicts of effective_material_data) per wavelength."""
    for key in ('eps_xx', 'eps_yy', 'eps_zz'):
        if key in properties and properties[key] != properties.get('eps_r', properties[key]):
            raise ValueError(f"library material '{name}' is anisotropic ({key} = {properties[key]:g}, eps_r = "
                             f"{properties.get('eps_r')}): the thin-film solver is isotropic; pass the index of "
                             f'the polarisation you need as a number')
    if properties.get('mu_r', 1.0) != 1.0:
        raise ValueError(f"library material '{name}' is magnetic (mu_r = {properties['mu_r']:g}): the thin-film "
                         f'solver is non-magnetic')
    if any(properties.get(key, 0.0) != 0.0 for key in ('gyration_x', 'gyration_y', 'gyration_z')):
        raise ValueError(f"library material '{name}' is gyrotropic: the thin-film solver is isotropic")
    omega = 2.0 * math.pi * C0 / wavelengths
    if 'eps_r' in properties:
        background = float(properties['eps_r'])
    else:
        drude = [pole for pole in poles if isinstance(pole, dict) and pole.get('model') == 'drude']
        background = float(drude[0].get('eps_inf', 1.0)) if drude else 1.0
    permittivity = np.full(wavelengths.shape, background, dtype=np.complex128)
    permittivity -= 1j * float(properties.get('sigma_e', 0.0)) / (omega * EPS0)
    for pole in poles:
        model = pole.get('model') if isinstance(pole, dict) else None
        if isinstance(pole, dict) and pole.get('axis') is not None:
            raise ValueError(f"library material '{name}' is anisotropic (a pole acts along {pole['axis']} only): the "
                             'thin-film solver is isotropic; pass the index of the polarisation you need as a number '
                             "or a function of the wavelength (the IndexFormula of the material's module: .index)")
        if model == 'drude':
            omega_p, gamma = float(pole['omega_p']), float(pole['gamma'])
            permittivity -= omega_p ** 2 / (omega ** 2 - 1j * gamma * omega)
        elif model == 'lorentz':
            delta_eps, omega_0, gamma = float(pole['delta_eps']), float(pole['omega_0']), float(pole['gamma'])
            permittivity += delta_eps * omega_0 ** 2 / (omega_0 ** 2 - omega ** 2 + 1j * gamma * omega)
        else:
            raise ValueError(f"library material '{name}': dispersion model {model!r} is not supported by the "
                             f"thin-film solver (only {', '.join(_POLE_MODELS)})")
    index = np.sqrt(permittivity)
    return np.where(index.imag > 0.0, -index, index)   # principal root; Im eps <= 0 keeps it there already


@dataclass(frozen=True)
class LibraryIndex:
    """Callable index of a library material (`library_index(name, wavelengths, source)`): a Layer / Stack medium given
    as a plain name string uses source 'auto'; wrap the name in this to choose 'table' or 'model'."""
    name: str
    source: str = 'auto'

    def __post_init__(self):
        if self.source not in INDEX_SOURCES:
            raise ValueError(f"LibraryIndex source must be one of {', '.join(INDEX_SOURCES)}, got {self.source!r}")

    def __call__(self, wavelengths):
        return library_index(self.name, wavelengths, self.source)


def medium_index(material, wavelengths, model_check=SCRIPT_STRICT, gain_consequence=_GAIN, absorption=True):
    """Complex index n - j k (complex128, one per vacuum wavelength [m]) of a medium given as a number (real or
    complex), a library material name (LibraryIndex 'auto'), a LibraryIndex or a callable index(wavelengths [m]) ->
    array. ValueError on non-finite values and an index with Re <= 0 and Im = 0; model_check decides on gain (Im > 0:
    the package convention is n - j k for absorbing media; gain_consequence: what an overridden run does with it) and
    on wavelengths outside a library table. A real number other than that of a gas, and a library material without an
    absorption that holds, warn (absorption False: not, only the real part counts); a complex number, as nk(n, 0) gives,
    says what is meant."""
    wavelengths = _wavelength_array(wavelengths)
    if isinstance(material, str):
        values = library_index(material, wavelengths, model_check=model_check, absorption=absorption)
    elif isinstance(material, LibraryIndex):
        values = library_index(material.name, wavelengths, material.source, model_check, absorption)
    elif callable(material):
        values = np.asarray(material(wavelengths), dtype=np.complex128)
        if values.shape not in ((), wavelengths.shape):
            raise ValueError(f'an index callable must return one value per wavelength ({wavelengths.shape}), got '
                             f'shape {values.shape}')
    elif isinstance(material, (int, float, complex, np.number)) and not isinstance(material, bool):
        values = np.asarray(material, dtype=np.complex128)
        if absorption and not isinstance(material, (complex, np.complexfloating)) and abs(material - 1.0) > 0.005:
            model_check.warn(f'medium of index {material:g}: no absorption given (a real number)', _NO_ABSORPTION)
    else:
        raise TypeError(f'a medium is a number, a library material name, a LibraryIndex or a callable of the '
                        f'wavelengths [m], got {type(material).__name__}')
    values = np.broadcast_to(values, wavelengths.shape).astype(np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError(f'medium {material!r}: non-finite refractive index')
    if np.any(values.imag > 0.0):
        model_check.refuse(f'medium {material!r}: refractive index with Im > 0 (gain). The package convention is '
                           'exp(+j omega t): an absorbing medium is n - j k (nk(n, k)), not n + j k', gain_consequence)
    if np.any((values.imag == 0.0) & (values.real <= 0.0)):
        raise ValueError(f'medium {material!r}: a lossless index must be > 0')
    return values


def _check_medium(material, what):
    """Type check of a medium at construction time (values are checked per wavelength by medium_index)."""
    if isinstance(material, bool) or not (isinstance(material, (str, int, float, complex, np.number))
                                          or callable(material)):
        raise TypeError(f'{what} must be a number, a library material name, a LibraryIndex or a callable of the '
                        f'wavelengths [m], got {type(material).__name__}')


@dataclass(frozen=True)
class Layer:
    """One planar layer: thickness [m] (>= 0; > 0 when incoherent), its medium (`medium_index` forms) and whether
    light interferes across it. coherent=False treats the layer as thick compared with the coherence length (a
    substrate with a polished back side): only intensities cross it, attenuated by exp(-2 Im(k_z) d) per pass."""
    thickness: float
    material: object
    coherent: bool = True
    name: str = ''

    def __post_init__(self):
        thickness = float(self.thickness)
        if not (math.isfinite(thickness) and thickness >= 0.0):
            raise ValueError(f'layer {self.name!r}: thickness must be finite and >= 0 [m], got {self.thickness!r}')
        if not self.coherent and thickness <= 0.0:
            raise ValueError(f'layer {self.name!r}: an incoherent layer needs a thickness > 0 [m]')
        if not isinstance(self.coherent, bool):
            raise TypeError(f'layer {self.name!r}: coherent must be a bool, got {self.coherent!r}')
        _check_medium(self.material, f'layer {self.name!r} material')
        object.__setattr__(self, 'thickness', thickness)


@dataclass(frozen=True)
class Stack:
    """Planar stack: light arrives from the semi-infinite `ambient` (lossless: a real index), crosses `layers` in order
    and leaves into the semi-infinite `substrate` (may absorb). z = 0 is the ambient / first-layer interface, z grows
    into the stack; no layers = one interface."""
    layers: tuple = ()
    ambient: object = 1.0
    substrate: object = 1.0

    def __post_init__(self):
        layers = tuple(self.layers)
        for number, layer in enumerate(layers, start=1):
            if not isinstance(layer, Layer):
                raise TypeError(f'stack layer {number} must be a Layer, got {type(layer).__name__}')
        _check_medium(self.ambient, 'stack ambient')
        _check_medium(self.substrate, 'stack substrate')
        object.__setattr__(self, 'layers', layers)

    @property
    def media(self):
        """(ambient, layer materials..., substrate)."""
        return (self.ambient, *(layer.material for layer in self.layers), self.substrate)

    @property
    def thicknesses(self):
        """float64 thickness per medium [m] (0 for the semi-infinite ambient and substrate)."""
        return np.array([0.0, *(layer.thickness for layer in self.layers), 0.0], dtype=np.float64)

    @property
    def coherent_flags(self):
        """bool per medium; the ambient and substrate are group boundaries (False) like incoherent layers."""
        return np.array([False, *(layer.coherent for layer in self.layers), False], dtype=bool)

    @property
    def interfaces(self):
        """z of the len(layers) + 1 interfaces [m] (0 first)."""
        return np.concatenate(([0.0], np.cumsum([layer.thickness for layer in self.layers], dtype=np.float64)))

    @property
    def total_thickness(self):
        return float(self.interfaces[-1])

    def indices(self, wavelengths, model_check=SCRIPT_STRICT):
        """complex128 (n_media, n_wavelengths) index n - j k of every medium (medium_index). An absorbing ambient (the
        incident power is undefined there): its real index, with a warning for k / n <= SMALL_AMBIENT_LOSS,
        model_check.refuse above. ValueError for gain in an incoherent layer (the intensity recursion drops waves whose
        k_z points against their decay, so it would lose the light crossing that layer)."""
        consequences = (AMBIENT_GAIN, *(LAYER_GAIN for _ in self.layers), SUBSTRATE_GAIN)
        values = np.stack([medium_index(material, wavelengths, model_check, consequence, absorption=number > 0)
                           for number, (material, consequence) in enumerate(zip(self.media, consequences))])
        for number, layer in enumerate(self.layers, start=1):
            if not layer.coherent and np.any(values[number].imag > 0.0):
                raise ValueError(f'stack layer {number} ({layer.name!r}) is incoherent and has gain (Im index > 0): '
                                 'the intensity recursion needs passive incoherent layers')
        ambient = values[0]
        if np.any(ambient.imag != 0.0):
            if np.any(ambient.real <= 0.0):
                raise ValueError('the ambient (incidence medium) needs an index with a real part > 0: no incident wave '
                                 'propagates in it')
            loss = float(np.max(-ambient.imag / ambient.real))
            lossless = ('its real index is used, so R, T and the layer absorption are those of a lossless ambient '
                        '(amplitude errors of the order of k / n), without the absorption along the way to the stack')
            if loss > SMALL_AMBIENT_LOSS:
                model_check.refuse('the ambient (incidence medium) must be lossless (real index; k / n up to '
                                   f'{SMALL_AMBIENT_LOSS:g} runs with a warning), got k / n up to {loss:.3g}: the '
                                   'incident power is undefined in an absorbing medium; pass its real part or add a '
                                   'thin absorbing layer', lossless)
            elif loss > TRANSPARENT_AMBIENT:
                model_check.warn(f'the ambient absorbs slightly (k / n up to {loss:.3g})', lossless)
            values[0] = ambient.real
        return values


def quarter_wave_thickness(index, wavelength, angle=0.0, ambient_index=1.0):
    """Thickness [m] of a quarter-wave layer of real index `index` at vacuum wavelength [m] for a wave incident at
    `angle` [rad] from a medium of real index `ambient_index`: wavelength / (4 sqrt(n^2 - (n_a sin angle)^2))."""
    index, ambient_index = float(index), float(ambient_index)
    normal = index ** 2 - (ambient_index * math.sin(angle)) ** 2
    if not (index > 0.0 and normal > 0.0 and wavelength > 0.0):
        raise ValueError(f'quarter_wave_thickness needs a propagating layer (index {index:g} > ambient_index sin '
                         f'angle) and wavelength > 0')
    return float(wavelength) / (4.0 * math.sqrt(normal))


def antireflection_layer(ambient_index, substrate_index, wavelength):
    """Single-layer quarter-wave antireflection coating at normal incidence: Layer of index sqrt(n_a n_s) and
    thickness wavelength / (4 n) [m] (R = 0 at the design wavelength between lossless media)."""
    index = math.sqrt(float(ambient_index) * float(substrate_index))
    return Layer(quarter_wave_thickness(index, wavelength), index, name='antireflection')


def bragg_mirror(high_index, low_index, pairs, wavelength, angle=0.0, ambient_index=1.0):
    """Quarter-wave Bragg mirror as 2 pairs Layers (high, low, high, low, ...; the high index faces the ambient) for
    the design vacuum wavelength [m] and incidence angle [rad] from `ambient_index`."""
    if int(pairs) != pairs or pairs < 1:
        raise ValueError(f'bragg_mirror needs an integer number of pairs >= 1, got {pairs!r}')
    high = Layer(quarter_wave_thickness(high_index, wavelength, angle, ambient_index), float(high_index), name='high')
    low = Layer(quarter_wave_thickness(low_index, wavelength, angle, ambient_index), float(low_index), name='low')
    return (high, low) * int(pairs)
