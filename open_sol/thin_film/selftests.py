"""Self-test checks of the thin-film package (CPU, no model run) against closed forms: coherent stacks (Fresnel
coefficients of one interface at any angle, Brewster zero, total internal reflection, the Airy formula of one film incl.
frustrated total reflection and an absorbing film, thick absorbing / evanescent layers without overflow, a quarter-wave
antireflection coating, a Bragg mirror's peak reflectance, energy conservation and the absorbed-power profile of lossy
stacks, ellipsometric psi / Delta, group delay and GDD) and incoherent stacks (thick slabs vs the multiple-reflection
sum and vs phase-averaged coherent solves, coated slabs, mixed energy balance and profiles), plus library indices and
the refusals. The SelfTestCases that run them live in model.selftests_analytic, which passes its SubChecks.add
(thin_film imports no model)."""
import math
import warnings

import numpy as np

from ..core.constants import C0

_TINY = 1e-300
_WAVELENGTH = 1.0e-6   # m, design wavelength of the checks
# Tolerances and why:
_ROUND_OFF = 1e-12     # closed forms evaluated on the same O(1) numbers: a few ulps through a dozen layers
_QUADRATURE = 1e-9     # 40-point Gauss-Legendre per layer of smooth exponentials x cosines (< 30 rad per layer)
_ZERO = 1e-24          # an exact zero of R (|r| ~ 1e-16 from round-off)
_DIFFERENCE = 1e-6     # central differences at h = 1e-5: (h omega tau)^2 ~ 1e-8, round-off 1e-16 / h^2 / (omega^2 GDD)
_WEAK_LOSS = 1e-6      # incoherent_slab neglects the interface terms of order (k / n)^2 ~ 1e-8 and Im r ~ k / n
_GOLD_DRUDE = 1e-2     # the description's rounded eps = -116 - 10.6j of the library Drude pole at 1.55 um
_GL_POINTS = 40


# ---- helpers ----
def _max_relative(value, expected, floor=_TINY):
    value = np.asarray(value, dtype=np.complex128)
    expected = np.asarray(expected, dtype=np.complex128)
    return float(np.max(np.abs(value - expected) / np.maximum(np.abs(expected), floor)))


def _close(add, name, value, expected, tolerance, floor=_TINY, **details):
    """Pass when max |value - expected| / max(|expected|, floor) is finite and <= tolerance (complex allowed)."""
    error = _max_relative(value, expected, floor)
    scalar = np.ndim(value) == 0 and np.isrealobj(value)
    add(name, math.isfinite(error) and error <= tolerance, value=float(value) if scalar else None, error=error,
        tolerance=tolerance, **details)


def _small(add, name, error, tolerance, **details):
    """Pass when a (normalised) error is finite and <= tolerance."""
    error = float(error)
    add(name, math.isfinite(error) and error <= tolerance, error=error, tolerance=tolerance, **details)


def _raises(add, name, function, exceptions=ValueError):
    """Pass when function() raises one of `exceptions` (anything else propagates: a loud case error)."""
    try:
        function()
    except exceptions as exc:
        add(name, True, message=str(exc))
        return
    add(name, False, message='nothing raised')


def _balance(result):
    """max |R + T + sum(A) - 1| over both polarisations, and the most negative layer absorption."""
    error = max(float(np.max(np.abs(result.R_s + result.T_s + result.A_s.sum(axis=0) - 1.0))),
                float(np.max(np.abs(result.R_p + result.T_p + result.A_p.sum(axis=0) - 1.0))))
    lowest = min(float(np.min(result.A_s, initial=0.0)), float(np.min(result.A_p, initial=0.0)))
    return error, lowest


def _layer_quadrature(stack):
    """(z nodes [m], weights [m], layer number per node) of _GL_POINTS Gauss-Legendre points in every layer."""
    nodes, weights = np.polynomial.legendre.leggauss(_GL_POINTS)
    edges = stack.interfaces
    z, w, owner = [], [], []
    for number, (top, bottom) in enumerate(zip(edges[:-1], edges[1:])):
        half = 0.5 * (bottom - top)
        z.append(top + half * (nodes + 1.0))
        w.append(half * weights)
        owner.append(np.full(_GL_POINTS, number))
    return np.concatenate(z), np.concatenate(w), np.concatenate(owner)


def _profile_absorption_error(stack, wavelengths, angles):
    """max |integral of the absorbed density over a layer - A of that layer| over layers, wavelengths, angles, s / p."""
    from .tmm import field_profile, solve
    z, weights, owner = _layer_quadrature(stack)
    profile = field_profile(stack, wavelengths, angles, z)
    result = solve(stack, wavelengths, angles)
    error = 0.0
    for polarisation in ('s', 'p'):
        density = getattr(profile, f'absorbed_{polarisation}') * weights
        absorbed = getattr(result, f'A_{polarisation}')
        for number in range(len(stack.layers)):
            integral = density[..., owner == number].sum(axis=-1)
            error = max(error, float(np.max(np.abs(integral - absorbed[number]))))
    return error


def _film_phase_references(film_index, thickness, substrate_index, wavelength):
    """Exact tau [s] and GDD [s^2] of r and t of one non-dispersive lossless film between air and a substrate at normal
    incidence (Airy r(delta), t(delta), delta = omega n d / c): d ln r / d delta = -2 j r12 (1 - r01^2) e / ((1 + a e)^2
    r), d^2 r / d delta^2 = -4 r12 (1 - r01^2) e (1 - a e) / (1 + a e)^3, d ln t / d delta = -j + 2 j a e / (1 + a e),
    d^2 ln t / d delta^2 = 4 a e / (1 + a e)^2, e = exp(-2 j delta), a = r01 r12."""
    r01 = (1.0 - film_index) / (1.0 + film_index)
    r12 = (film_index - substrate_index) / (film_index + substrate_index)
    delta = 2.0 * math.pi * film_index * thickness / wavelength
    rate = film_index * thickness / C0       # d delta / d omega
    e = complex(np.exp(-2j * delta))
    a = r01 * r12
    r = (r01 + r12 * e) / (1.0 + a * e)
    first = -2j * r12 * (1.0 - r01 ** 2) * e / (1.0 + a * e) ** 2 / r
    second = -4.0 * r12 * (1.0 - r01 ** 2) * e * (1.0 - a * e) / (1.0 + a * e) ** 3 / r
    log_t_first = -1j + 2j * a * e / (1.0 + a * e)
    log_t_second = 4.0 * a * e / (1.0 + a * e) ** 2
    return {'r': (-first.imag * rate, -(second - first ** 2).imag * rate ** 2),
            't': (-log_t_first.imag * rate, -log_t_second.imag * rate ** 2)}


# ---- coherent stacks ----
def check_thin_film_coherent(add):
    """Fresnel, Brewster, total internal reflection, Airy films (FTIR, absorbing), thick absorbing / evanescent
    layers, antireflection, Bragg peak, energy balance and profiles of lossy stacks, ellipsometry, group delay."""
    from .analytic import (bragg_peak_reflectance, brewster_angle, critical_angle, fresnel, single_film,
                           transmittance)
    from .stack import Layer, Stack, antireflection_layer, bragg_mirror, nk
    from .tmm import field_profile, group_delay, solve
    angles = np.radians(np.linspace(0.0, 85.0, 18))
    keys = ('r_s', 'r_p', 't_s', 't_p')

    # one interface: Fresnel coefficients at every angle, R + T = 1
    result = solve(Stack((), 1.0, 1.5), _WAVELENGTH, angles)
    expected = fresnel(1.0, 1.5, angles)
    for key in keys:
        _close(add, f'fresnel_{key}', getattr(result, key)[0], expected[key], _ROUND_OFF, floor=1.0)
    _small(add, 'fresnel_energy', _balance(result)[0], _ROUND_OFF)
    brewster = solve(Stack((), 1.0, 1.5), _WAVELENGTH, brewster_angle(1.0, 1.5))
    _small(add, 'brewster_r_p_zero', abs(brewster.r_p[0, 0]), _ROUND_OFF, angle=brewster_angle(1.0, 1.5))
    _close(add, 'brewster_r_s', brewster.r_s[0, 0], fresnel(1.0, 1.5, brewster_angle(1.0, 1.5))['r_s'], _ROUND_OFF)

    # total internal reflection (complex refraction angles): |r| = 1, T = 0, Fresnel phases
    beyond = np.linspace(critical_angle(1.5, 1.0) + 0.01, np.radians(85.0), 12)
    result = solve(Stack((), 1.5, 1.0), _WAVELENGTH, beyond)
    _small(add, 'tir_unit_reflection', max(np.max(np.abs(np.abs(result.r_s) - 1.0)),
                                            np.max(np.abs(np.abs(result.r_p) - 1.0))), _ROUND_OFF)
    _small(add, 'tir_no_transmission', max(np.max(result.T_s), np.max(result.T_p)), _ROUND_OFF)
    expected = fresnel(1.5, 1.0, beyond)
    for key in ('r_s', 'r_p'):
        _close(add, f'tir_{key}_phase', getattr(result, key)[0], expected[key], _ROUND_OFF, floor=1.0)

    # absorbing substrate (a metal) at oblique incidence: amplitudes and transmitted power
    metal = nk(0.15, 3.5)
    result = solve(Stack((), 1.0, metal), _WAVELENGTH, angles)
    expected = fresnel(1.0, metal, angles)
    for key in keys:
        _close(add, f'metal_{key}', getattr(result, key)[0], expected[key], _ROUND_OFF, floor=1.0)
    t_powers = transmittance(1.0, metal, angles, expected['t_s'], expected['t_p'])
    _close(add, 'metal_T', np.concatenate((result.T_s[0], result.T_p[0])), np.concatenate(t_powers), _ROUND_OFF,
           floor=1.0)

    # one film (Airy): frustrated total reflection across an air gap, an absorbing film, a metal film in water
    films = (('ftir', 1.5, 1.0, 1.5, 0.4e-6, np.radians([50.0, 60.0, 75.0])),
             ('absorbing_film', 1.0, nk(2.2, 0.3), 1.45, 0.13e-6, angles),
             ('metal_film', 1.33, nk(0.2, 6.0), nk(1.5, 0.01), 45e-9, angles))
    for name, ambient, film, substrate, thickness, film_angles in films:
        result = solve(Stack((Layer(thickness, film),), ambient, substrate), _WAVELENGTH, film_angles)
        expected = single_film(ambient, film, substrate, thickness, _WAVELENGTH, film_angles)
        for key in keys:
            _close(add, f'{name}_{key}', getattr(result, key)[0], expected[key], _ROUND_OFF, floor=1.0)
        t_powers = transmittance(ambient, substrate, film_angles, expected['t_s'], expected['t_p'])
        _close(add, f'{name}_T', np.concatenate((result.T_s[0], result.T_p[0])), np.concatenate(t_powers),
               _ROUND_OFF, floor=1.0)
        _small(add, f'{name}_energy', _balance(result)[0], _ROUND_OFF)

    # thick absorbing and evanescent layers: finite, no transmission, the first interface's reflection
    result = solve(Stack((Layer(1e-3, metal),), 1.0, 1.5), _WAVELENGTH, angles)
    expected = fresnel(1.0, metal, angles)
    _close(add, 'thick_metal_r', np.concatenate((result.r_s[0], result.r_p[0])),
           np.concatenate((expected['r_s'], expected['r_p'])), _ROUND_OFF, floor=1.0)
    _small(add, 'thick_metal_no_transmission', max(np.max(result.T_s), np.max(result.T_p)), _TINY)
    result = solve(Stack((Layer(100e-6, 1.0),), 1.5, 1.5), _WAVELENGTH, np.radians([50.0, 60.0, 75.0]))
    expected = fresnel(1.5, 1.0, np.radians([50.0, 60.0, 75.0]))
    _close(add, 'thick_gap_r', np.concatenate((result.r_s[0], result.r_p[0])),
           np.concatenate((expected['r_s'], expected['r_p'])), _ROUND_OFF, floor=1.0)
    _small(add, 'thick_gap_no_transmission', max(np.max(result.T_s), np.max(result.T_p)), _TINY)

    # quarter-wave antireflection coating: R = 0 at the design wavelength
    result = solve(Stack((antireflection_layer(1.0, 2.25, _WAVELENGTH),), 1.0, 2.25), _WAVELENGTH)
    _small(add, 'antireflection_zero', max(result.R_s[0, 0], result.R_p[0, 0]), _ZERO)
    _small(add, 'antireflection_transmission', abs(result.T_s[0, 0] - 1.0), _ROUND_OFF)

    # Bragg mirror: peak reflectance vs the closed form
    result = solve(Stack(bragg_mirror(2.3, 1.45, 8, _WAVELENGTH), 1.0, 1.52), _WAVELENGTH)
    expected = bragg_peak_reflectance(1.0, 1.52, 2.3, 1.45, 8)
    _close(add, 'bragg_peak', result.R_s[0, 0], expected, _ROUND_OFF)
    _close(add, 'bragg_peak_1_minus_R', 1.0 - result.R_s[0, 0], 1.0 - expected, 1e-9)

    # lossy stacks: energy balance over wavelengths x angles (also from a prism beyond its critical angles), profiles
    lossy = Stack((Layer(80e-9, 1.9), Layer(25e-9, metal), Layer(150e-9, nk(3.0, 0.05)), Layer(60e-9, 1.38),
                   Layer(500e-9, nk(2.0, 1e-3))), 1.0, nk(1.45, 1e-4))
    wavelengths = np.linspace(400e-9, 1600e-9, 25)
    error, lowest = _balance(solve(lossy, wavelengths, angles))
    _small(add, 'lossy_energy', error, _ROUND_OFF)
    add('lossy_absorption_positive', lowest >= -_ROUND_OFF, value=lowest)
    prism = Stack(lossy.layers, 1.7, nk(1.45, 1e-4))
    error, lowest = _balance(solve(prism, wavelengths, angles))
    _small(add, 'prism_energy', error, _ROUND_OFF)
    add('prism_absorption_positive', lowest >= -_ROUND_OFF, value=lowest)
    full = solve(lossy, wavelengths, angles)
    point = solve(lossy, wavelengths[7], angles[11])
    _close(add, 'vectorised_matches_point', np.array([point.R_p[0, 0], point.T_s[0, 0], point.A_p[1, 0, 0]]),
           np.array([full.R_p[7, 11], full.T_s[7, 11], full.A_p[1, 7, 11]]), _ROUND_OFF, floor=1.0)
    _small(add, 'profile_absorption', _profile_absorption_error(lossy, np.array([500e-9, 1100e-9]),
                                                                np.radians([0.0, 50.0])), _QUADRATURE)
    edges = lossy.interfaces
    offset = 1e-18   # m: |E|^2 changes by 2 k0 |Im k_z| offset ~ 1e-10 across it
    profile = field_profile(lossy, 700e-9, np.radians(30.0), np.concatenate((edges - offset, edges + offset)))
    count = edges.size
    _close(add, 'profile_s_continuity', profile.e2_s[0, 0, :count], profile.e2_s[0, 0, count:], 1e-9)
    result = solve(lossy, 700e-9, np.radians(30.0))
    _close(add, 'profile_ambient_s', profile.e2_s[0, 0, 0], abs(1.0 + result.r_s[0, 0]) ** 2, 1e-9)

    # ellipsometry: bare substrate psi = 45 deg at normal incidence, Delta = 180 deg below Brewster, 0 above
    result = solve(Stack((), 1.0, 1.5), _WAVELENGTH, np.radians([0.0, 30.0, 70.0]))
    _close(add, 'psi_normal', result.psi[0, 0], math.pi / 4.0, _ROUND_OFF)
    _small(add, 'delta_below_brewster', max(abs(abs(result.delta[0, 0]) - math.pi),
                                            abs(abs(result.delta[0, 1]) - math.pi)), _ROUND_OFF)
    _small(add, 'delta_above_brewster', abs(result.delta[0, 2]), _ROUND_OFF)
    result = solve(Stack((), 1.0, metal), _WAVELENGTH, np.radians(70.0))
    expected = fresnel(1.0, metal, np.radians(70.0))
    rho = complex(expected['r_p'] / expected['r_s'])
    _close(add, 'psi_metal', result.psi[0, 0], math.atan(abs(rho)), _ROUND_OFF)
    _close(add, 'delta_metal', result.delta[0, 0], math.atan2(rho.imag, rho.real), _ROUND_OFF)

    # group delay / GDD of reflection and transmission of one lossless film (central differences vs exact)
    film = Stack((Layer(1.3e-6, 2.0),), 1.0, 1.5)
    wavelength = 1.07e-6
    references = _film_phase_references(2.0, 1.3e-6, 1.5, wavelength)
    for coefficient in ('r', 't'):
        delay = group_delay(film, wavelength, 0.0, coefficient)
        tau, gdd = references[coefficient]
        rate = 2.0 * 1.3e-6 / C0   # d delta / d omega: the scale of tau (floors where tau or GDD passes zero)
        for polarisation in ('s', 'p'):
            _close(add, f'group_delay_{coefficient}_{polarisation}', getattr(delay, f'tau_{polarisation}')[0, 0], tau,
                   _DIFFERENCE, floor=0.01 * rate)
            _close(add, f'gdd_{coefficient}_{polarisation}', getattr(delay, f'gdd_{polarisation}')[0, 0], gdd,
                   _DIFFERENCE, floor=0.01 * rate ** 2)


# ---- incoherent stacks, library indices, refusals ----
def check_thin_film_incoherent(add):
    """Thick slabs vs the multiple-reflection sum and phase-averaged coherent solves, coated slabs, mixed energy
    balance and profiles, library indices and refusals."""
    from ..core.model_check import reported_elsewhere
    from ..materials import GOLD
    from .analytic import fresnel, incoherent_slab
    from .stack import Layer, LibraryIndex, Stack, antireflection_layer, library_index, nk
    from .tmm import group_delay, solve
    angles = np.radians([0.0, 30.0, 50.0, 70.0])

    # lossless thick slab: R = 2 R1 / (1 + R1), T = (1 - R1) / (1 + R1) per polarisation
    slab = Stack((Layer(1e-3, 1.5, coherent=False),), 1.0, 1.0)
    result = solve(slab, _WAVELENGTH, angles)
    expected = fresnel(1.0, 1.5, angles)
    for polarisation in ('s', 'p'):
        first = np.abs(expected[f'r_{polarisation}']) ** 2
        _close(add, f'slab_R_{polarisation}', getattr(result, f'R_{polarisation}')[0], 2.0 * first / (1.0 + first),
               _ROUND_OFF, floor=1.0)
        _close(add, f'slab_T_{polarisation}', getattr(result, f'T_{polarisation}')[0], (1.0 - first) / (1.0 + first),
               _ROUND_OFF, floor=1.0)
    add('slab_no_amplitudes', result.r_s is None and not result.coherent)

    # the same slab coherent, averaged over one interference period of its thickness (64 steps: aliasing ~ R1^64)
    steps = 64
    for angle in (0.0, np.radians(50.0)):
        period = _WAVELENGTH / (2.0 * math.sqrt(1.5 ** 2 - math.sin(angle) ** 2))
        coherent = [solve(Stack((Layer(1e-3 + period * step / steps, 1.5),), 1.0, 1.0), _WAVELENGTH, angle)
                    for step in range(steps)]
        incoherent = solve(slab, _WAVELENGTH, angle)
        label = f'{math.degrees(angle):.0f}deg'
        for polarisation in ('s', 'p'):
            for power in ('R', 'T'):
                average = np.mean([getattr(item, f'{power}_{polarisation}')[0, 0] for item in coherent])
                _close(add, f'phase_average_{power}_{polarisation}_{label}', average,
                       getattr(incoherent, f'{power}_{polarisation}')[0, 0], 1e-10, floor=1.0)

    # weakly absorbing slab vs the closed multiple-reflection sum
    index = nk(1.5, 1e-4)
    result = solve(Stack((Layer(1e-3, index, coherent=False),), 1.0, 1.0), _WAVELENGTH)
    expected_r, expected_t = incoherent_slab(1.0, index, 1e-3, _WAVELENGTH)
    _close(add, 'absorbing_slab_R', result.R_s[0, 0], expected_r, _WEAK_LOSS)
    _close(add, 'absorbing_slab_T', result.T_s[0, 0], expected_t, _WEAK_LOSS)
    _small(add, 'absorbing_slab_energy', _balance(result)[0], _ROUND_OFF)

    # antireflection-coated glass slab: front coated -> R = back-face R1, T = 1 - R1; both faces coated -> R = 0
    glass = Layer(1e-3, 1.5, coherent=False)
    coating = antireflection_layer(1.0, 1.5, _WAVELENGTH)
    result = solve(Stack((coating, glass), 1.0, 1.0), _WAVELENGTH)
    _close(add, 'coated_front_R', result.R_s[0, 0], 0.04, _ROUND_OFF)
    _close(add, 'coated_front_T', result.T_s[0, 0], 0.96, _ROUND_OFF)
    result = solve(Stack((coating, glass, coating), 1.0, 1.0), _WAVELENGTH)
    _small(add, 'coated_both_R', result.R_s[0, 0], _ZERO)
    _small(add, 'coated_both_T', abs(result.T_s[0, 0] - 1.0), _ROUND_OFF)

    # mixed coherent / incoherent lossy stack: energy balance (also from a prism past the critical angles) and the
    # absorbed-power profile against the absorption per layer
    mixed = Stack((Layer(100e-9, 2.0), Layer(30e-9, nk(0.2, 3.0)), Layer(0.5e-3, nk(1.5, 2e-5), coherent=False),
                   Layer(200e-9, nk(2.5, 0.02)), Layer(1e-6, 1.46), Layer(2e-3, nk(1.6, 1e-5), coherent=False),
                   Layer(50e-9, nk(1.2, 0.1))), 1.0, nk(1.45, 1e-3))
    wavelengths = np.linspace(450e-9, 1500e-9, 15)
    sweep = np.radians(np.linspace(0.0, 80.0, 9))
    error, lowest = _balance(solve(mixed, wavelengths, sweep))
    _small(add, 'mixed_energy', error, _ROUND_OFF)
    add('mixed_absorption_positive', lowest >= -_ROUND_OFF, value=lowest)
    error, lowest = _balance(solve(Stack(mixed.layers, 1.8, nk(1.45, 1e-3)), wavelengths, sweep))
    _small(add, 'mixed_prism_energy', error, _ROUND_OFF)
    _small(add, 'mixed_profile_absorption', _profile_absorption_error(mixed, np.array([600e-9, 1200e-9]),
                                                                      np.radians([0.0, 40.0])), _QUADRATURE)

    # library indices
    # n - j alpha lambda / (4 pi), absorptions 4.6052e-5 and 4.3e-4 1/m
    _close(add, 'silica_model', library_index('silica', 1.55e-6, 'model'),
           math.sqrt(2.085) - 1j * 4.6052e-5 * 1.55e-6 / (4.0 * math.pi), _ROUND_OFF)
    _close(add, 'silicon_model', library_index('silicon', 1.55e-6, 'model'),
           math.sqrt(12.08) - 1j * 4.3e-4 * 1.55e-6 / (4.0 * math.pi), _ROUND_OFF)
    table = GOLD.nk_table
    samples = np.array([600e-9, 750e-9])
    expected = (np.interp(samples, table.wavelengths, table.n) - 1j * np.interp(samples, table.wavelengths, table.k))
    _close(add, 'gold_table', library_index('gold', samples, 'table'), expected, _ROUND_OFF)
    _close(add, 'gold_auto_inside_table', library_index('gold', samples), expected, _ROUND_OFF)
    _close(add, 'gold_model_drude', library_index('gold', 1.55e-6, 'model') ** 2, -116.0 - 10.6j, _GOLD_DRUDE)
    _raises(add, 'gold_auto_partly_in_table', lambda: library_index('gold', [500e-9, 50e-6]))
    _raises(add, 'table_outside_range', lambda: library_index('gold', 50e-6, 'table'))
    held = library_index('gold', 50e-6, 'table', reported_elsewhere())   # overridden: the table's last n, k
    _close(add, 'table_end_held', held, table.n[-1] - 1j * table.k[-1], _ROUND_OFF)
    _raises(add, 'anisotropic_library', lambda: library_index('lithium_niobate_z_cut', 1.55e-6))
    _raises(add, 'unknown_library', lambda: library_index('unobtainium', 1.55e-6))
    result = solve(Stack((Layer(40e-9, 'gold'), Layer(100e-9, LibraryIndex('silica', 'model'))), 1.0, 'silica'),
                   samples, angles)
    _small(add, 'library_stack_energy', _balance(result)[0], _ROUND_OFF)

    # refusals
    _raises(add, 'refuse_negative_k', lambda: nk(1.5, -0.1))
    _raises(add, 'refuse_gain', lambda: solve(Stack((Layer(1e-7, 1.5 + 0.01j),)), _WAVELENGTH))
    amplifying = 1.5 + 0.01j   # overridden gain substrate: the outgoing wave, r_s = (1 - n) / (1 + n)
    _close(add, 'gain_substrate', solve(Stack((), 1.0, amplifying), _WAVELENGTH, model_check=reported_elsewhere()).r_s,
           (1.0 - amplifying) / (1.0 + amplifying), _ROUND_OFF)
    _raises(add, 'refuse_absorbing_ambient', lambda: solve(Stack((), nk(1.5, 0.01), 1.0), _WAVELENGTH))
    # a slightly absorbing ambient (k / n <= 1e-3) runs with one warning and the result of its real index
    slightly_lossy = Stack((Layer(120e-9, 2.0),), nk(1.5, 1e-4), 1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        lossy = solve(slightly_lossy, _WAVELENGTH, 0.5)
    lossless = solve(Stack((Layer(120e-9, 2.0),), 1.5, 1.0), _WAVELENGTH, 0.5)
    _close(add, 'small_ambient_loss_real_index', [lossy.r_s, lossy.t_p], [lossless.r_s, lossless.t_p], _ROUND_OFF)
    add('small_ambient_loss_warns_once', sum('ambient absorbs' in str(entry.message) for entry in caught) == 1)
    # media without an absorption that holds: a real number, off the library's wavelength; not a complex number, not air
    media = (1.5, nk(1.5, 0.0), 1.0003, LibraryIndex('silica', 'model'))
    counts = []
    for wavelength in (1.55e-6, 0.8e-6):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            solve(Stack(tuple(Layer(1e-7, medium) for medium in media)), wavelength)
        counts.append(sum('absorption' in str(entry.message) for entry in caught))
    add('missing_absorption_warns', counts == [1, 2], value=counts)
    _raises(add, 'refuse_grazing', lambda: solve(slab, _WAVELENGTH, math.pi / 2.0))
    _raises(add, 'refuse_negative_thickness', lambda: Layer(-1e-9, 1.5))
    _raises(add, 'refuse_thin_incoherent', lambda: Layer(0.0, 1.5, coherent=False))
    _raises(add, 'refuse_psi_incoherent', lambda: solve(slab, _WAVELENGTH).psi)
    _raises(add, 'refuse_group_delay_incoherent', lambda: group_delay(slab, _WAVELENGTH))
    _raises(add, 'refuse_index_shape', lambda: solve(Stack((Layer(1e-7, lambda wavelengths: [1.5, 1.6]),)),
                                                     [0.8e-6, 1.0e-6, 1.2e-6]))
