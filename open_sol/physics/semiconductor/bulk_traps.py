"""Bulk traps of drift_diffusion (host numpy float64, no state): the energy levels of a trap distribution, the photon
flux that empties traps and the field-assisted (Poole-Frenkel) release. The rate equations, the charge and the Jacobian
terms are those of every trap: surface_states.Traps."""
# Levels: E_t from the intrinsic level (towards the conduction band), or the depth below E_c / the height above E_v
# (level_reference; those need N_c, N_v: n_1 = N_c exp(-depth / kT), p_1 = n_i^2 / n_1). A distribution is summed over bins
# at most 1.5 kT wide, each with the exact number of traps of its bin at their mean energy.
# Light: photons of wavelength lambda above the threshold of the trap lift electrons from it to the conduction band at
# sigma_n Phi per filled trap and from the valence band into it at sigma_p Phi per empty trap, Phi = I lambda / (h c).
# Poole-Frenkel: the field F lowers the barrier of a carrier that leaves an oppositely charged trap (an electron leaving
# a donor, a hole leaving an acceptor) by beta sqrt(F), beta = sqrt(q / (pi eps)) (eps: optical permittivity): thermal
# emission x exp(beta sqrt(F) / kT), at most down to the band edge. The capture stays as it is: in a field the release
# wins, which is the Poole-Frenkel conduction ln(J / F) ~ sqrt(F); the occupation of a trap in a built-in field then
# differs a little from equilibrium. sqrt(F) has an infinite slope at F = 0: below a lowering of ~0.05 kT it is
# smoothed.
import math

import numpy as np

from ...core.constants import C0, ELEMENTARY_CHARGE, EPS0, HBAR

BULK_TRAPS = 'bulk_traps'
SINGLE_LEVEL, UNIFORM, EXPONENTIAL, GAUSSIAN = 'single_level', 'uniform', 'exponential', 'gaussian'
BULK_DISTRIBUTIONS = (SINGLE_LEVEL, UNIFORM, EXPONENTIAL, GAUSSIAN)
INTRINSIC_LEVEL, CONDUCTION_BAND, VALENCE_BAND = 'intrinsic_level', 'conduction_band', 'valence_band'
LEVEL_REFERENCES = (INTRINSIC_LEVEL, CONDUCTION_BAND, VALENCE_BAND)
EQUILIBRIUM_FILLING, GIVEN_FILLING = 'equilibrium', 'given'
INITIAL_FILLINGS = (EQUILIBRIUM_FILLING, GIVEN_FILLING)
SHOWN_FEATURES = 4         # bulk_traps features with fields of their own (every one counts in trapped_charge)
LEVEL_SPACING = 1.5        # largest energy step [kT] of a distribution: the sum over f(E) is then exact to ~1e-4
TAIL_WIDTHS = 12.0         # an exponential tail is cut at this x its width (6e-6 of the traps lie deeper)
GAUSSIAN_WIDTHS = 4.0      # a Gaussian is cut at this x its width on both sides (6e-5 of the traps)
_SMOOTH_LOWERING = 0.05    # barrier lowering [kT] below which sqrt(F) is smoothed


def trap_field_names(count) -> tuple:
    """Result fields of `count` bulk_traps features ((): none)."""
    return () if not count else ('trapped_charge',) + tuple(
        f'{name}_{number}' for number in range(1, min(count, SHOWN_FEATURES) + 1)
        for name in ('trapped_charge', 'trap_filling'))


def level_count(distribution, span, width, thermal) -> int:
    """Levels of a distribution: span = upper - lower [eV] (uniform), width [eV] (exponential, Gaussian), thermal = kT
    [eV]."""
    extent = {SINGLE_LEVEL: 0.0, UNIFORM: span, EXPONENTIAL: TAIL_WIDTHS * width,
              GAUSSIAN: 2.0 * GAUSSIAN_WIDTHS * width}[distribution]
    return max(1, math.ceil(extent / (LEVEL_SPACING * thermal)))


def distribution_levels(values, thermal) -> tuple:
    """(level [eV], share of the traps) arrays of a bulk_traps feature (the shares add up to 1)."""
    kind, level, width = values['distribution'], values['level'], values['width']
    if kind == SINGLE_LEVEL:
        return np.array([float(level)]), np.ones(1)
    if kind == UNIFORM:
        lower, upper = float(values['lower']), float(values['upper'])
        if not lower < upper:
            raise ValueError(f'bulk traps need lower < upper [eV], got {lower}, {upper}')
        count = level_count(kind, upper - lower, 0.0, thermal)
        return lower + (upper - lower) * (np.arange(count) + 0.5) / count, np.full(count, 1.0 / count)
    level, width = float(level), float(width)
    if not width > 0.0:
        raise ValueError(f'bulk traps with a {kind} distribution need width > 0 [eV], got {width}')
    count = level_count(kind, 0.0, width, thermal)
    if kind == EXPONENTIAL:
        edges = np.linspace(0.0, TAIL_WIDTHS, count + 1)
        beyond = np.exp(-edges)
        shares, moments = -np.diff(beyond), -np.diff((1.0 + edges) * beyond)
    else:
        edges = np.linspace(-GAUSSIAN_WIDTHS, GAUSSIAN_WIDTHS, count + 1)
        shares = 0.5 * np.diff([math.erf(edge / math.sqrt(2.0)) for edge in edges])
        moments = -np.diff(np.exp(-0.5 * edges * edges)) / math.sqrt(2.0 * math.pi)
    return level + width * moments / shares, shares / np.sum(shares)


def photon_flux(intensity, wavelength):
    """Photons per area and time [1/(m^2 s)] of light of `intensity` [W/m^2] at the vacuum `wavelength` [m]."""
    return intensity * wavelength / (2.0 * math.pi * HBAR * C0)


def release_slope(permittivity) -> float:
    """beta = sqrt(q / (pi eps)) [V (V/m)^-1/2] of the Poole-Frenkel barrier lowering beta sqrt(F)."""
    return math.sqrt(ELEMENTARY_CHARGE / (math.pi * EPS0 * permittivity))


def lowering_exponent(field, slope, smooth=_SMOOTH_LOWERING):
    """(x, dx / dF) of a barrier lowering x = slope sqrt(F) [kT] in the field F >= 0, slope [(V/m)^-1/2] >= 0: sqrt(F)
    smoothed to F^1.5 below x ~ `smooth` (a finite slope at F = 0 for Newton)."""
    ratio = field * (slope / smooth) ** 2   # F / F_0, x(F_0) = smooth
    root = np.sqrt(1.0 + ratio * ratio)
    plain = slope * np.sqrt(field)
    value = plain * ratio / root
    # d/dF of slope F^1.5 / (F_0 sqrt(1 + r^2)): x (1.5 - r^2 / (1 + r^2)) / F, finite as sqrt(F) at 0
    per_field = plain * (slope / smooth) ** 2 / root
    return value, per_field * (1.5 - ratio * ratio / (root * root))
