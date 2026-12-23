"""Self-test checks of the superconducting film formulas (CPU, no model run): the Mattis-Bardeen integrals against
their low-frequency and low-temperature closed forms, the film impedance against its thin, thick and two-face forms and
an energy integral, the quasiparticle response against a temperature change of the integrals. The SelfTestCase lives in
model.selftests_analytic, which passes its SubChecks.add (core imports no model)."""
import math

import numpy as np

from .constants import HBAR, K_B, MU0, PLANCK

_TC = 1.2                       # K, an aluminium-like film (illustrative)
_DENSITY_OF_STATES = 1.07e47    # 1/(J m^3) per spin
_EXACT = 1e-12                  # identities of closed forms
_QUADRATURE = 1e-6              # midpoint rule on 4e4 points
_LOW_FREQUENCY = 1e-3           # sigma_2 against its h f << Delta form at h f = 0.001 Delta: the occupation at Delta + h f
#                                 / 2 instead of Delta changes tanh(Delta / 2kT) by 2e-4 at 0.6 T_c
_LOW_TEMPERATURE = 0.05         # first order in kT / Delta = 0.07 of the quasiparticle response


def check_superconducting_film(add):
    from . import superconducting_film as film

    def close(name, value, expected, tolerance):
        error = abs(value - expected) / abs(expected)
        add(name, bool(error <= tolerance), float(abs(value)), expected=float(abs(expected)), error=float(error),
            tolerance=tolerance)

    gap = film.gap_energy(0.0, _TC)
    sigma_n = 1e7
    # conductivity: T = 0 and warm, h f = 0.001 Delta
    frequency = 0.001 * gap / PLANCK
    omega = 2.0 * math.pi * frequency
    for temperature in (0.0, 0.6 * _TC):
        delta = film.gap_energy(temperature, _TC)
        sigma = film.mattis_bardeen_conductivity(frequency, temperature, sigma_n, delta)
        depth = film.dirty_limit_depth(sigma_n, delta, temperature)
        close(f'sigma_2 low frequency, T = {temperature:g} K', -sigma.imag, film.london_stiffness(depth) / omega,
              _LOW_FREQUENCY)
        thickness = 1e-3 * depth
        close(f'thin dirty film, T = {temperature:g} K', film.sheet_inductance(depth, thickness),
              film.dirty_limit_sheet_inductance(1.0 / (sigma_n * thickness), delta, temperature), 1e-6)
    # quasiparticle response: the thermal density at T against the integrals (gap shift - n / (2 N_0) included)
    temperature = 0.07 * gap / K_B
    density = film.thermal_quasiparticle_density(temperature, gap, _DENSITY_OF_STATES)
    shifted = gap - density / (2.0 * _DENSITY_OF_STATES)
    for name, ratio in (('h f = 0.2 kT', 0.2), ('h f = 2 kT', 2.0)):
        frequency = ratio * K_B * temperature / PLANCK
        change = film.quasiparticle_conductivity_change(density, frequency, temperature, gap, _DENSITY_OF_STATES)
        warm = film.mattis_bardeen_conductivity(frequency, temperature, 1.0, shifted)
        cold = film.mattis_bardeen_conductivity(frequency, 0.0, 1.0, gap)
        close(f'quasiparticle loss, {name}', change.real, warm.real, _LOW_TEMPERATURE)
        close(f'quasiparticle reactance, {name}', change.imag, (warm - cold).imag, _LOW_TEMPERATURE)
    small = film.quasiparticle_inductance_change(density, frequency, temperature, gap, _DENSITY_OF_STATES)
    close('thin film dL / L = -d sigma_2 / sigma_2', small,
          change.imag / (math.pi * gap / (HBAR * 2.0 * math.pi * frequency)), 1e-9)
    # films: limits, the two faces, parts by the energy integral of J ~ cosh, sensitivity by differences
    depth, thickness = 100e-9, 130e-9
    close('bulk', film.sheet_inductance(depth), MU0 * depth, _EXACT)
    close('two half films in parallel', film.sheet_inductance(depth, thickness, 'both_sides'),
          0.5 * film.sheet_inductance(depth, 0.5 * thickness), _EXACT)
    points = 40000
    z = (np.arange(points) + 0.5) * thickness / points
    current = np.cosh(z / depth) / math.sinh(thickness / depth) / depth   # A/m^2 per A/m
    field = np.sinh(z / depth) / math.sinh(thickness / depth)
    kinetic, magnetic = film.sheet_inductance_parts(depth, thickness)
    close('kinetic part', kinetic, MU0 * depth ** 2 * np.sum(current ** 2) * thickness / points, _QUADRATURE)
    close('magnetic part', magnetic, MU0 * np.sum(field ** 2) * thickness / points, _QUADRATURE)
    step = 1e-5
    slope = math.log(film.sheet_inductance(depth * (1.0 + step), thickness)
                     / film.sheet_inductance(depth * (1.0 - step), thickness)) / (2.0 * step)
    close('depth sensitivity', film.depth_sensitivity(depth, thickness), slope, 1e-6)
    lossy = film.film_surface_impedance(omega, depth, thickness, 1e6)
    thin = film.film_surface_impedance(omega, depth, 1e-3 * depth, 1e6, 'both_sides')
    add('normal fluid dissipates', lossy.real > 0.0 and lossy.imag > 0.0, lossy.real)
    close('thin film Z = 1 / (sigma d)', thin,
          1.0 / (film.london_conductivity(omega, depth, 1e6) * 1e-3 * depth), 1e-6)
    close('resonator shift', float(film.resonator_shift(0.3, 0.02)), -0.003, _EXACT)
