"""Lattice-temperature laws of drift_diffusion (host numpy float64, no state): the material values given at 300 K scaled
to a lattice temperature (Varshni band gap, N_c, N_v ~ T^1.5, n_i(T), power-law mobility) and the reciprocal logarithmic
mean temperature of a Scharfetter-Gummel face (setting temperature_laws; the non-isothermal terms: carrier_models)."""
# Laws (T0 = 300 K, the reference of every given material value; r = T / T0):
#   E_g(T) = E_g(T0) - a (T^2 / (T + b) - T0^2 / (T0 + b))      Varshni 1967, as a shift from the given 300 K gap
#   N_c,v(T) = N_c,v(T0) r^1.5                                   parabolic bands, constant density-of-states masses
#   n_i(T) = n_i(T0) r^1.5 exp(E_g(T0) / 2 k T0 - E_g(T) / 2 k T)   = sqrt(N_c N_v) exp(-E_g / 2 k T) relative to T0,
#                                                                so the given n_i is kept at 300 K
#   mu(T) = mu(T0) r^-alpha                                      lattice scattering (low doping), per carrier
# Where the gap shift goes: band_model intrinsic_density keeps -q psi at the intrinsic level (n_i alone enters the
# densities); band_edges gives each band edge half of it, chi(T) = chi(T0) + (E_g(T0) - E_g(T)) / 2 (the split of the
# Varshni shift between the bands is not in the coefficients: a convention).
import numpy as np

REFERENCE_TEMPERATURE = 300.0          # K
BOLTZMANN_EV = 8.617333262e-5          # k_B [eV/K]
VARSHNI_ARRAYS = ('varshni_a', 'varshni_b')                              # [eV/K], [K]
MOBILITY_EXPONENT_ARRAYS = ('mobility_n_exponent', 'mobility_p_exponent')
TEMPERATURE_LAW_ARRAYS = VARSHNI_ARRAYS + MOBILITY_EXPONENT_ARRAYS
TEMPERATURE_LAW_REQUIRED = ('band_gap',) + TEMPERATURE_LAW_ARRAYS        # material properties the laws read
# value of a cell whose material leaves the property unset (a, alpha >= 0 and b > 0 when given)
TEMPERATURE_LAW_UNSET = {'varshni_a': -1.0, 'varshni_b': 0.0, 'mobility_n_exponent': -1.0, 'mobility_p_exponent': -1.0}
_SMALL_RATIO = 1e-4   # |r| below which atanh(r) / r takes its series


def check_law_values(values, semiconductor, label) -> None:
    """ValueError (label() prefix) unless every semiconductor cell / element sets the TEMPERATURE_LAW_REQUIRED values
    (band_gap, varshni_b > 0; varshni_a and the exponents >= 0)."""
    for name in TEMPERATURE_LAW_REQUIRED:
        array = values.get(name)
        positive = name in ('band_gap', 'varshni_b')
        if array is not None:
            selected = np.asarray(array, dtype=np.float64)[semiconductor]
            if np.all(np.isfinite(selected) & ((selected > 0.0) if positive else (selected >= 0.0))):
                continue
        raise ValueError(f"{label()}: temperature_laws needs the material property '{name}' "
                         f"({'> 0' if positive else '>= 0'}) in every semiconductor material; set "
                         f"{', '.join(TEMPERATURE_LAW_REQUIRED)} (300 K band gap, Varshni coefficients, mobility "
                         'exponents), no default is assumed')


def varshni_shift(temperature, a, b):
    """E_g(T) - E_g(300 K) [eV] of the Varshni coefficients a [eV/K], b [K]."""
    reference = REFERENCE_TEMPERATURE
    return -a * (temperature ** 2 / (temperature + b) - reference ** 2 / (reference + b))


def intrinsic_density_ratio(temperature, band_gap, a, b):
    """n_i(T) / n_i(300 K) of the 300 K gap [eV] and its Varshni coefficients."""
    gap = band_gap + varshni_shift(temperature, a, b)
    exponent = (band_gap / REFERENCE_TEMPERATURE - gap / temperature) / (2.0 * BOLTZMANN_EV)
    return (temperature / REFERENCE_TEMPERATURE) ** 1.5 * np.exp(exponent)


def scaled_band_values(values, semiconductor, temperature) -> dict:
    """The site values {material array} at the lattice temperature [K] (array or scalar): n_intrinsic, dos_conduction /
    dos_valence, band_gap and electron_affinity scaled where present, the others as given (check_law_values first)."""
    scaled = dict(values)
    inside = np.asarray(semiconductor, dtype=bool)
    gap, a, b = (np.where(inside, values[name], 1.0) for name in ('band_gap', *VARSHNI_ARRAYS))
    temperature = np.where(inside, temperature, REFERENCE_TEMPERATURE)
    shift = varshni_shift(temperature, a, b)
    scaled['n_intrinsic'] = values['n_intrinsic'] * intrinsic_density_ratio(temperature, gap, a, b)
    scaled['band_gap'] = np.where(inside, gap + shift, 0.0)
    for name in ('dos_conduction', 'dos_valence'):
        if values.get(name) is not None:
            scaled[name] = values[name] * (temperature / REFERENCE_TEMPERATURE) ** 1.5
    if values.get('electron_affinity') is not None:
        scaled['electron_affinity'] = values['electron_affinity'] - 0.5 * np.where(inside, shift, 0.0)
    return scaled


def mobility_ratio(temperature, exponent, semiconductor):
    """mu(T) / mu(300 K) = (T / 300 K)^-alpha (1 off the semiconductor)."""
    inside = np.asarray(semiconductor, dtype=bool)
    return (np.where(inside, temperature, REFERENCE_TEMPERATURE) / REFERENCE_TEMPERATURE) ** -np.where(inside, exponent,
                                                                                                       0.0)


def reciprocal_log_mean(lower, upper):
    """1 / (the logarithmic mean of two positive temperatures) = ln(hi / lo) / (hi - lo): the exact average of 1 / T
    along a face of linear T."""
    mean = 0.5 * (lower + upper)
    ratio = 0.5 * (upper - lower) / mean
    small = np.abs(ratio) < _SMALL_RATIO
    safe = np.where(small, 1.0, ratio)
    growth = np.arctanh(np.where(small, 0.5, safe)) / safe
    return np.where(small, 1.0 + ratio * ratio / 3.0, growth) / mean
