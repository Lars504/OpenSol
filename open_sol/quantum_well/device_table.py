"""Quantum wells for a drift-diffusion device whose layers are bulk materials (the light_emission feature of
physics.semiconductor): gain and spontaneous rate at one wavelength as plain rows (gain_table), and the band parameters
of a bulk material that stands for the well (well_material).

A drift-diffusion layer fills n = N_c F_1/2((E_Fn - E_c) / k T) and p alike, a well its subbands. With the edges put at
the lowest electron and hole levels at k = 0, E_g = E_e1 + E_h1 + gap shift, and
    N_c = n / F_1/2((F_e - E_e1) / k T),   N_v = p / F_1/2((F_h - E_h1) / k T)
the bulk layer has the quasi-Fermi levels of the well, each one, at the matched density n (p = n + doping); at others
approximately, as the density of states of a well is a staircase and that of the bulk a square root. Matched at the
transparency density, the device is transparent at a quasi-Fermi separation equal to the photon energy."""
import math
from dataclasses import dataclass

import numpy as np

from .gain import _polarisation, _wavelength

_FERMI_STEP = 1.0 / 32.0         # trapezoid step in t = sqrt(x): error exp(-pi^2 / (sqrt(eta) step)), eta < 100
_FERMI_TAIL = 45.0
_LOWEST_DENSITY, _HIGHEST_DENSITY = 1e20, 1e27   # [1/m^3] search range of the transparency density
_BISECTIONS = 40                 # of a factor 2 in the density: relative 1e-12
_TAIL_WIDTHS = 3.0               # line widths below the lowest transition where a photon is still said to be absorbed


@dataclass(frozen=True)
class WellMaterial:
    """Bulk parameters of a well at its temperature (material properties of drift_diffusion of the same names, energies
    in eV, densities in 1/m^3). conduction_step, valence_step: depth of the lowest electron and hole level below the
    band edges of the first layer of the stack (None when that is a well; without the gap shift): electron_affinity =
    that of the barrier + conduction_step. density: where the quasi-Fermi levels were matched; fermi_separation there
    [eV]."""
    band_gap: float
    dos_conduction: float
    dos_valence: float
    n_intrinsic: float
    conduction_step: float | None
    valence_step: float | None
    density: float
    fermi_separation: float


def gain_table(gain_map, wavelength, polarisation='te', doping=0.0):
    """(gain rows, spontaneous rows) of a GainMap at the vacuum wavelength [m]: [(density [1/m^3], gain [1/m]), ...] and
    [(density, R_sp [1/(m^3 s)]), ...] for gain_table and spontaneous_table of light_emission. Linear in the wavelength
    between the map's samples (use a grid finer than the line width). doping: net acceptor density of the GainModel
    [1/m^3]: the rows then hold sqrt(n p) = sqrt(N (N + doping)), the density the feature reads."""
    spectra = getattr(gain_map, f'gain_{_polarisation(polarisation)}')
    order, columns = np.argsort(gain_map.wavelengths), np.argsort(gain_map.densities)
    wavelengths, densities = gain_map.wavelengths[order], gain_map.densities[columns]
    if not wavelengths[0] <= wavelength <= wavelengths[-1]:
        raise ValueError(f'the wavelength {wavelength!r} m lies outside the gain map ({wavelengths[0]:.4g} to '
                         f'{wavelengths[-1]:.4g} m)')
    if densities.size < 2:
        raise ValueError('a gain table needs a gain map of at least two densities')
    spectra = spectra[order][:, columns]
    gains = [float(np.interp(wavelength, wavelengths, column)) for column in spectra.T]
    product = densities * (densities + doping)
    if not np.all(product > 0.0):
        raise ValueError(f'doping {doping:.4g} 1/m^3 leaves no holes at the lowest density')
    means = np.sqrt(product).tolist()
    return list(zip(means, gains)), list(zip(means, gain_map.spontaneous_rate[columns].tolist()))


def well_material(model, wavelength=None, density=None):
    """WellMaterial of a GainModel, matched at the transparency density of a photon of the vacuum wavelength [m], or at
    `density` (electrons per volume of the wells [1/m^3], above the donors of a model with doping < 0); give one of
    them."""
    if (wavelength is None) == (density is None):
        raise ValueError('give the wavelength or the density at which the quasi-Fermi levels are matched')

    def levels(value):
        value = np.array([float(value)])
        electron, hole = model.fermi_levels(value)
        return float(electron[0]), float(hole[0]), float(model._shifts(value)[0])

    bands = model.bands
    electron_edge, hole_edge = float(np.min(bands.electron[:, 0])), float(np.min(bands.hole[:, :, 0]))
    if density is None:
        photon, thin = float(_wavelength(wavelength)), np.array([_LOWEST_DENSITY])
        edge = electron_edge + hole_edge + float(model._shifts(thin)[0])
        if photon < edge - _TAIL_WIDTHS * model.width:
            raise ValueError(f'a photon of {photon:.4g} eV lies below the lowest transition of the wells ({edge:.4g} '
                             'eV): '
                             'they do not absorb it, so they have no transparency density')
        # searched in the density of the minority carrier: donors hold more electrons than any small density
        donors = max(-model.doping, 0.0)
        density = donors + _transparency_density(lambda value: sum(levels(donors + value)), photon)
    electron_fermi, hole_fermi, shift = levels(density)
    thermal = model.thermal
    dos_conduction = density / _fermi_half((electron_fermi - electron_edge) / thermal)
    dos_valence = (density + model.doping) / _fermi_half((hole_fermi - hole_edge) / thermal)
    band_gap = electron_edge + hole_edge + shift
    steps = (None, None)
    first = bands.stack.layers[0]
    if not first.well:
        conduction, heavy, light = first.material.edges(bands.stack.substrate_lattice)
        steps = (float(conduction) - electron_edge, -float(max(heavy, light)) - hole_edge)
    return WellMaterial(
        band_gap=band_gap, dos_conduction=dos_conduction, dos_valence=dos_valence,
        n_intrinsic=math.sqrt(dos_conduction * dos_valence) * math.exp(-0.5 * band_gap / thermal),
        conduction_step=steps[0], valence_step=steps[1], density=float(density),
        fermi_separation=electron_fermi + hole_fermi + shift)


def _transparency_density(separation, photon_energy) -> float:
    """Density with separation(density) = photon_energy: a bracket by factors of 2 from 1e24 1/m^3, then bisection of
    its logarithm (the separation grows with the density)."""
    low = high = 1e24
    if separation(high) < photon_energy:
        while separation(high) < photon_energy:
            low, high = high, 2.0 * high
            if high > _HIGHEST_DENSITY:
                raise ValueError(f'no density up to {_HIGHEST_DENSITY:.0e} 1/m^3 is transparent at {photon_energy:.4g} '
                                 'eV')
    else:
        while separation(low) >= photon_energy:
            low, high = 0.5 * low, low
            if low < _LOWEST_DENSITY:
                raise ValueError(f'the wells are transparent at {photon_energy:.4g} eV down to {_LOWEST_DENSITY:.0e} '
                                 '1/m^3')
    for _ in range(_BISECTIONS):
        middle = math.sqrt(low * high)
        low, high = (middle, high) if separation(middle) < photon_energy else (low, middle)
    return math.sqrt(low * high)


def _fermi_half(eta) -> float:
    """Normalised Fermi-Dirac integral F_1/2(eta) = (4 / sqrt(pi)) int_0^inf t^2 / (1 + exp(t^2 - eta)) dt (exp(eta) for
    eta << 0): trapezoid rule, the integrand is even and analytic."""
    end = math.sqrt(max(eta, 0.0) + _FERMI_TAIL)
    squares = np.square(_FERMI_STEP * np.arange(1, int(end / _FERMI_STEP) + 2))
    exponent = np.minimum(squares - eta, 700.0)
    return float(4.0 / math.sqrt(math.pi) * _FERMI_STEP * np.sum(squares / (1.0 + np.exp(exponent))))
