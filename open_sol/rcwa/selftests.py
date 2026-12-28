"""Self-test checks of the RCWA package (CPU, no model run): thin-film stacks against the Airy recursion (both
polarisations, oblique incidence, 1D and 2D lattices, a lossy film; library media and refusals), gratings (energy
balance of lossless 1D conical and 2D gratings, grating-equation order directions, the +-1 symmetry at normal
incidence, the R_0(theta) = R_0(-theta) reciprocity of an asymmetric lossy grating, the x <-> y mirror of a square
lattice), factorisation (Li vs Laurent convergence on a metallic lamellar grating, a y-uniform 2D grating equal to the
1D one, the quasi-static effective-medium limit), the normal-vector rule (its 1D form is Li's, no walls, diagonal
stripes against the 1D grating turned by 45 degrees, energy balance and symmetry of circular pillars, the common limit
with Li's rule) and fields (tangential continuity at every interface, plane waves of a film). The SelfTestCases that
run them live in model.selftests_rcwa, which passes its SubChecks.add."""
import math
import warnings

import numpy as np

from ..core.constants import ETA0
from ..model.selftest_helpers import max_relative_error, raises

# Tolerances (absolute on efficiencies / unit-amplitude fields unless named otherwise) and why:
_EXACT = 1e-10          # analytic uniform layers vs the Airy recursion: both closed forms, round-off of O(1) numbers
_ZERO_POWER = 1e-12     # power of orders a uniform / y-uniform structure cannot excite (round-off of exact zeros)
_ENERGY = 1e-9          # R + T = 1 of a lossless grating: the truncated system is Hermitian, eig / solves ~1e-12
_SYMMETRY = 1e-9        # mirror / reciprocal pairs: exact for the symmetric truncation, eig round-off
_EQUIVALENT = 1e-9      # 2D y-uniform vs 1D: the same block system up to FFT round-off couplings ~1e-16
_EMT = 5e-4             # period / wavelength = 0.01: second-order effective-medium terms ~ (pi^2/3)(P/lambda)^2 ~ 1e-4
_CONTINUITY = 1e-9      # tangential harmonics across interfaces (relative to their largest): the S-matrix solves
_LI_GAIN = 0.2          # Li's error at M = 20 below this fraction of Laurent's (metallic TM: Laurent stalls ~1e-2)
_LI_CONVERGED = 2e-3    # |R_0(M = 40) - R_0(M = 100)| of Li's rule on that grating
# diagonal stripes, 'normal' against Laurent: on paper (first order in the error of the product rule, quasi-static
# layer, eps 4 : 1, orders up to 5) its error in the effective permittivity is below 0.2 of Laurent's; a wrong sign of
# eps_xy gives Laurent's error or more, a wrong sign of Delta twice as much
_NORMAL_GAIN = 0.5
# 'li' against 'normal' at 121 orders, eps 2.25 in 1.44: the rules differ by the share of (d eps / eps)^2 = 0.24 in the
# orders cut off, ~1.5 %: up to 3e-3 in the effective permittivity of the layer, 2e-3 in the phase of t
_RULES_AGREE = 3e-3
_NO_WALLS = 1e-12       # convolution matrices of a uniform raster against eps I: round-off of the inverses
_GOLD = 5e-3            # library gold at 1550 nm vs the description's -116 - 10.6j (rounded to 3 digits)

_FILM_WAVELENGTH = 633e-9
_FILM_EPS = (1.0, 2.1, 3.45 - 1.52j, 4.0, 2.25)     # superstrate, three layers (the middle one lossy), substrate
_FILM_THICKNESS = (150e-9, 40e-9, 90e-9)


# ---- helpers ----
def _within(add, name, error, tolerance, **details):
    error = float(error)
    add(name, math.isfinite(error) and error <= tolerance, error=error, tolerance=tolerance, **details)


def _airy(eps_package, thicknesses, wavelength, theta_deg):
    """{'s' / 'p': (r, t, R, T)} of a uniform stack (package convention r, t; lossless outer media) by the Airy
    recursion with the Fresnel coefficients r_s = (kz1 - kz2) / (kz1 + kz2), r_p = (eps2 kz1 - eps1 kz2) / (eps2 kz1 +
    eps1 kz2), t_p = 2 n1 n2 kz1 / (eps2 kz1 + eps1 kz2) in exp(-i omega t), then conjugated."""
    eps = np.conj(np.asarray(eps_package, dtype=np.complex128))
    k0 = 2.0 * math.pi / wavelength
    k_par = math.sqrt(eps[0].real) * math.sin(math.radians(theta_deg))
    kz = np.sqrt(eps - k_par ** 2)
    n = np.sqrt(eps)
    out = {}
    for polarization in ('s', 'p'):
        def fresnel(i, j):
            if polarization == 's':
                return (kz[i] - kz[j]) / (kz[i] + kz[j]), 2.0 * kz[i] / (kz[i] + kz[j])
            denominator = eps[j] * kz[i] + eps[i] * kz[j]
            return (eps[j] * kz[i] - eps[i] * kz[j]) / denominator, 2.0 * n[i] * n[j] * kz[i] / denominator
        last = len(thicknesses)
        rho, tau = fresnel(last, last + 1)
        for j in range(last - 1, -1, -1):
            r, t = fresnel(j, j + 1)
            phase = np.exp(1j * kz[j + 1] * k0 * thicknesses[j])
            denominator = 1.0 + r * rho * phase ** 2
            tau = t * tau * phase / denominator
            rho = (r + rho * phase ** 2) / denominator
        out[polarization] = (np.conj(rho), np.conj(tau), abs(rho) ** 2, kz[-1].real / kz[0].real * abs(tau) ** 2)
    return out


def _film_stack(period, raster_middle=False):
    from .stack import Stack
    stack = Stack(period, superstrate=_FILM_EPS[0], substrate=_FILM_EPS[-1])
    for index, (eps, thickness) in enumerate(zip(_FILM_EPS[1:-1], _FILM_THICKNESS)):
        if raster_middle and index == 1:
            stack.add_raster(thickness, np.full((64,) if np.ndim(period) == 0 else (16, 16), eps))
        else:
            stack.add_layer(thickness, eps)
    return stack


def _compare_film(add, label, result, reference):
    zero = result.index(0, 0)
    others = np.ones(len(result.orders), dtype=bool)
    others[zero] = False
    for k, polarization in enumerate(('s', 'p')):
        r, t, reflectance, transmittance = reference[polarization]
        _within(add, f'{label}_R_{polarization}', abs(result.R[0, 0, k, zero] - reflectance), _EXACT)
        _within(add, f'{label}_T_{polarization}', abs(result.T[0, 0, k, zero] - transmittance), _EXACT)
        _within(add, f'{label}_r_{polarization}', abs(result.amplitudes_r[0, 0, k, k, zero] - r), _EXACT)
        _within(add, f'{label}_t_{polarization}', abs(result.amplitudes_t[0, 0, k, k, zero] - t), _EXACT)
        _within(add, f'{label}_cross_{polarization}',
                max(abs(result.amplitudes_r[0, 0, k, 1 - k, zero]), abs(result.amplitudes_t[0, 0, k, 1 - k, zero])),
                _ZERO_POWER)
        _within(add, f'{label}_absorption_{polarization}',
                abs(result.absorption[0, 0, k] - (1.0 - reflectance - transmittance)), _EXACT)
        _within(add, f'{label}_other_orders_{polarization}',
                max(np.max(np.abs(result.R[0, 0, k, others])), np.max(np.abs(result.T[0, 0, k, others]))),
                _ZERO_POWER)


def _zero_order(result):
    """(2 (r, t), 2 in, 2 out) s / p amplitudes of the zero order at the first wavelength and angle."""
    zero = result.index(0, 0)
    return np.stack((result.amplitudes_r[0, 0, :, :, zero], result.amplitudes_t[0, 0, :, :, zero]))


# ---- cases ----
def check_rcwa_thin_film(add):
    """Uniform stacks vs Airy (1D and 2D lattices, analytic and raster-detected uniform layers), media, refusals."""
    from .media import library
    from .stack import Stack
    theta, phi = 37.0, 25.0
    reference = _airy(_FILM_EPS, _FILM_THICKNESS, _FILM_WAVELENGTH, theta)
    _compare_film(add, 'film_1d', _film_stack(400e-9).solve(_FILM_WAVELENGTH, theta, phi, harmonics=11), reference)
    _compare_film(add, 'film_2d', _film_stack((400e-9, 300e-9)).solve(_FILM_WAVELENGTH, theta, phi, harmonics=25),
                  reference)
    _compare_film(add, 'film_raster', _film_stack(400e-9, raster_middle=True).solve(
        _FILM_WAVELENGTH, theta, phi, harmonics=11), reference)
    bare = Stack(400e-9, 1.0, 2.25).solve(_FILM_WAVELENGTH, theta, phi, harmonics=5)
    bare_reference = _airy((1.0, 2.25), (), _FILM_WAVELENGTH, theta)
    for k, polarization in enumerate(('s', 'p')):
        _within(add, f'bare_interface_r_{polarization}',
                abs(bare.amplitudes_r[0, 0, k, k, bare.index(0)] - bare_reference[polarization][0]), _EXACT)
    jones = bare.jones('r')[0, 0]
    _within(add, 'bare_interface_jones', max_relative_error(
        jones, np.diag([bare_reference['s'][0], bare_reference['p'][0]]), 1.0), _EXACT)
    # media
    silicon = library('silicon').permittivity(1.55e-6)
    lossy = 12.08 - 1j * math.sqrt(12.08) * 4.3e-4 * 1.55e-6 / (2.0 * math.pi)   # absorption 4.3e-4 1/m
    _within(add, 'library_silicon', abs(silicon - lossy), 1e-12)
    gold = library('gold').permittivity(1.55e-6)
    _within(add, 'library_gold', abs(gold - (-116.0 - 10.6j)) / abs(-116.0 - 10.6j), _GOLD, value=str(gold))
    gold_table = library('gold', data='table').permittivity(1.55e-6)
    add('library_gold_table_lossy', gold_table.imag < 0.0 and gold_table.real < 0.0, value=str(gold_table))
    # refusals
    add('refuses_anisotropic_library', raises(lambda: library('lithium_niobate_z_cut')))
    add('refuses_lossy_superstrate',
        raises(lambda: Stack(400e-9, superstrate=2.0 - 0.1j).solve(_FILM_WAVELENGTH, harmonics=5)))
    # a slightly absorbing superstrate (loss tangent <= 1e-3) runs with one warning and the result of its real eps
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        lossy = Stack(400e-9, superstrate=2.0 - 1e-3j, substrate=1.0).solve(_FILM_WAVELENGTH, theta_deg=20.0,
                                                                            harmonics=5)
    lossless = Stack(400e-9, superstrate=2.0, substrate=1.0).solve(_FILM_WAVELENGTH, theta_deg=20.0, harmonics=5)
    _within(add, 'small_superstrate_loss_real_eps',
            np.max(np.abs(lossy.amplitudes_r - lossless.amplitudes_r)), _EXACT)
    add('small_superstrate_loss_warns_once',
        sum('superstrate' in str(entry.message) for entry in caught) == 1)
    counts = []   # warnings about a missing absorption: a real number, a complex one, air
    for value in (2.0, 2.0 + 0.0j, 1.0006):
        layered = Stack(400e-9)
        layered.add_layer(100e-9, value)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            layered.solve([600e-9, 700e-9], harmonics=5)
        counts.append(sum('no absorption given' in str(entry.message) for entry in caught))
    add('missing_absorption_warns_once', counts == [1, 0, 0], value=counts)
    gain = Stack(400e-9)
    gain.add_layer(100e-9, 2.0 + 0.1j)
    add('refuses_gain', raises(lambda: gain.solve(_FILM_WAVELENGTH, harmonics=5)))
    add('refuses_grazing_theta', raises(lambda: Stack(400e-9).solve(_FILM_WAVELENGTH, theta_deg=90.0)))
    add('refuses_wood_anomaly', raises(lambda: Stack(1e-6).solve(1e-6, harmonics=3)))


def _lamellar(period, bar_eps, width, depth, substrate, center=0.0, resolution=1024):
    from .shapes import Bar
    from .stack import Stack
    stack = Stack(period, superstrate=1.0, substrate=substrate)
    stack.add_pattern(depth, 1.0, [Bar(center, width, bar_eps)], resolution=resolution)
    return stack


def check_rcwa_gratings(add):
    """Energy balance, order directions, symmetry and reciprocity of 1D and 2D gratings."""
    from .shapes import Bar, Circle
    from .stack import Stack
    # lossless 1D grating, conical incidence
    period, wavelength, theta, phi = 1e-6, 0.8e-6, 20.0, 30.0
    eps_sub = 1.45 ** 2
    result = _lamellar(period, 4.0, 0.4e-6, 0.35e-6, eps_sub).solve(wavelength, theta, phi, harmonics=31)
    for k, polarization in enumerate(('s', 'p')):
        _within(add, f'energy_1d_{polarization}', abs(result.R_total[0, 0, k] + result.T_total[0, 0, k] - 1.0),
                _ENERGY)
    mixed = result.efficiency('r', (1.0, 1j)).sum(axis=-1) + result.efficiency('t', (1.0, 1j)).sum(axis=-1)
    _within(add, 'energy_1d_circular_input', abs(mixed[0, 0] - 1.0), _ENERGY)
    m = result.orders[:, 0]
    kx = math.sin(math.radians(theta)) * math.cos(math.radians(phi)) + m * wavelength / period
    ky = math.sin(math.radians(theta)) * math.sin(math.radians(phi)) * np.ones_like(kx)
    k_par = np.hypot(kx, ky)
    for side, index in (('r', 1.0), ('t', math.sqrt(eps_sub))):
        expected = k_par < index
        propagating = result.propagating(side)[0, 0]
        add(f'orders_propagating_{side}', np.array_equal(propagating, expected),
            value=[int(value) for value in m[propagating]], expected=[int(value) for value in m[expected]])
        theta_out, phi_out = result.directions(side)
        theta_expected = np.degrees(np.arcsin(k_par[expected] / index))
        phi_expected = np.degrees(np.arctan2(ky[expected], kx[expected]))
        _within(add, f'orders_theta_{side}', np.max(np.abs(theta_out[0, 0, expected] - theta_expected)), 1e-9)
        _within(add, f'orders_phi_{side}', np.max(np.abs(phi_out[0, 0, expected] - phi_expected)), 1e-9)
        efficiency = result.R if side == 'r' else result.T
        _within(add, f'evanescent_power_{side}', np.max(np.abs(efficiency[0, 0][:, ~expected])), _ZERO_POWER)
    # symmetric lossy bar at normal incidence: orders +1 and -1 equal
    result = _lamellar(period, 4.0 - 0.2j, 0.4e-6, 0.35e-6, eps_sub).solve(wavelength, 0.0, 0.0,
                                                                                      harmonics=31)
    plus, minus = result.index(1), result.index(-1)
    for k, polarization in enumerate(('s', 'p')):
        _within(add, f'symmetric_pm1_{polarization}',
                max(abs(result.R[0, 0, k, plus] - result.R[0, 0, k, minus]),
                    abs(result.T[0, 0, k, plus] - result.T[0, 0, k, minus])), _SYMMETRY)
    # asymmetric lossy grating: specular reflection reciprocal under theta -> -theta (phi = 0 vs 180)
    stack = Stack(1e-6, 1.0, eps_sub)
    stack.add_pattern(0.3e-6, 1.0, [Bar(-0.2e-6, 0.25e-6, 5.0 - 0.3j), Bar(0.25e-6, 0.15e-6, 2.5)], resolution=1000)
    result = stack.solve(0.7e-6, theta_deg=23.0, phi_deg=[0.0, 180.0], harmonics=25)
    zero = result.index(0)
    for k, polarization in enumerate(('s', 'p')):
        _within(add, f'reciprocity_{polarization}', abs(result.R[0, 0, k, zero] - result.R[0, 1, k, zero]),
                _SYMMETRY, value=float(result.R[0, 0, k, zero]))
    # 2D lossless photonic-crystal slab (square lattice of holes), conical incidence
    slab = Stack((0.9e-6, 0.9e-6), 1.0, eps_sub)
    slab.add_pattern(0.22e-6, 6.25, [Circle((0.0, 0.0), 0.25e-6, 1.0)], resolution=(128, 128))
    result = slab.solve(1.3e-6, 15.0, 40.0, harmonics=61)
    for k, polarization in enumerate(('s', 'p')):
        _within(add, f'energy_2d_{polarization}', abs(result.R_total[0, 0, k] + result.T_total[0, 0, k] - 1.0),
                _ENERGY)
    # lossy slab at normal incidence: the x <-> y mirror maps p (x) on order (m, n) to s (y) on (n, m)
    lossy = Stack((0.9e-6, 0.9e-6), 1.0, eps_sub)
    lossy.add_pattern(0.22e-6, 6.25 - 0.3j, [Circle((0.0, 0.0), 0.25e-6, 1.0)], resolution=(128, 128))
    result = lossy.solve(1.1e-6, 0.0, 0.0, harmonics=61)
    swapped = np.array([result.index(n, m) for m, n in result.orders])
    for name, efficiency in (('R', result.R), ('T', result.T)):
        _within(add, f'mirror_2d_{name}', np.max(np.abs(efficiency[0, 0, 1] - efficiency[0, 0, 0, swapped])),
                _SYMMETRY)
    _within(add, 'mirror_2d_pm1', abs(result.T[0, 0, 1, result.index(1, 0)] - result.T[0, 0, 1, result.index(-1, 0)]),
            _SYMMETRY)


def check_rcwa_factorization(add):
    """Li vs Laurent on a metallic lamellar grating, 2D y-uniform = 1D, the effective-medium limit."""
    from .shapes import Bar, Rectangle
    from .stack import Stack
    # metallic lamellar grating (Li 1996): eps = (0.22 + 6.71 i)^2 in exp(-i omega t), period = wavelength = depth
    metal = complex(np.conj((0.22 + 6.71j) ** 2))
    stack = _lamellar(1e-6, metal, 0.5e-6, 1e-6, metal)

    def r0(maximum, factorization):
        result = stack.solve(1e-6, 30.0, 0.0, harmonics=(maximum,), factorization=factorization)
        return result.R[0, 0, :, result.index(0)]
    reference = r0(100, 'li')
    li_20, laurent_20, li_40 = r0(20, 'li'), r0(20, 'laurent'), r0(40, 'li')
    error_li, error_laurent = abs(li_20[1] - reference[1]), abs(laurent_20[1] - reference[1])
    add('li_beats_laurent_tm', error_li <= _LI_GAIN * error_laurent, value=float(error_li),
        expected=float(error_laurent), tolerance=_LI_GAIN)
    _within(add, 'li_converged_tm', abs(li_40[1] - reference[1]), _LI_CONVERGED, value=float(reference[1]))
    _within(add, 'te_rules_equal', abs(li_20[0] - laurent_20[0]), 1e-12)
    # a 2D grating uniform along y equals the 1D grating (conical incidence, lossy bars)
    period, py, wavelength, width, eps = 0.8e-6, 0.6e-6, 0.56e-6, 0.35e-6, 6.0 - 0.5j
    one = Stack(period, 1.0, 2.25)
    one.add_pattern(0.25e-6, 1.0, [Bar(0.0, width, eps)], resolution=512)
    two = Stack((period, py), 1.0, 2.25)
    two.add_pattern(0.25e-6, 1.0, [Rectangle((0.0, 0.0), (width, py), eps)], resolution=(512, 4))
    result_1d = one.solve(wavelength, 25.0, 30.0, harmonics=(7,))
    result_2d = two.solve(wavelength, 25.0, 30.0, harmonics=(7, 3))
    matching = np.array([result_2d.index(m, 0) for m in result_1d.orders[:, 0]])
    others = np.ones(len(result_2d.orders), dtype=bool)
    others[matching] = False
    for name, first, second in (('R', result_1d.R, result_2d.R), ('T', result_1d.T, result_2d.T)):
        _within(add, f'y_uniform_2d_{name}', np.max(np.abs(first[0, 0] - second[0, 0][..., matching])), _EQUIVALENT)
        _within(add, f'y_uniform_2d_{name}_other_orders', np.max(np.abs(second[0, 0][..., others])), _ZERO_POWER)
    _within(add, 'y_uniform_2d_amplitudes',
            np.max(np.abs(result_1d.amplitudes_t[0, 0] - result_2d.amplitudes_t[0, 0][..., matching])), _EQUIVALENT)
    # quasi-static limit: period / wavelength = 0.01, fill 0.5 of eps 4 in air: eps_TE = 2.5 (s, E along the bars),
    # eps_TM = 1 / <1 / eps> = 1.6 (p, E across them) at normal incidence
    wavelength, depth = 1e-6, 200e-9
    references = {'s': _airy((1.0, 2.5, 2.25), (depth,), wavelength, 0.0)['s'],
                  'p': _airy((1.0, 1.6, 2.25), (depth,), wavelength, 0.0)['p']}
    fine_1d = Stack(10e-9, 1.0, 2.25)
    fine_1d.add_pattern(depth, 1.0, [Bar(0.0, 5e-9, 4.0)], resolution=512)
    fine_2d = Stack((10e-9, 10e-9), 1.0, 2.25)
    fine_2d.add_pattern(depth, 1.0, [Rectangle((0.0, 0.0), (5e-9, 10e-9), 4.0)], resolution=(512, 2))
    for label, stack, harmonics in (('1d', fine_1d, 21), ('2d', fine_2d, (10, 2))):
        result = stack.solve(wavelength, 0.0, 0.0, harmonics=harmonics)
        zero = result.index(0, 0)
        for k, polarization in enumerate(('s', 'p')):
            _, _, reflectance, transmittance = references[polarization]
            _within(add, f'effective_medium_{label}_{polarization}',
                    max(abs(result.R[0, 0, k, zero] - reflectance), abs(result.T[0, 0, k, zero] - transmittance)),
                    _EMT)


def check_rcwa_normal_vector(add):
    """The normal-vector rule: 1D, no walls, oblique walls, energy balance, symmetry, common limit with Li's rule."""
    from . import fourier
    from .shapes import Bar, Circle
    from .stack import Stack
    # 1D: x is the normal, the same code path as 'li': identical to the last bit (lossy metal, conical incidence)
    metal = complex(np.conj((0.22 + 6.71j) ** 2))
    grating = _lamellar(1e-6, metal, 0.5e-6, 0.2e-6, 2.25, resolution=256)
    first, second = (grating.solve(0.9e-6, 20.0, 30.0, harmonics=(8,), factorization=rule) for rule in ('li', 'normal'))
    _within(add, 'normal_1d_is_li', max(np.max(np.abs(first.amplitudes_r - second.amplitudes_r)),
                                        np.max(np.abs(first.amplitudes_t - second.amplitudes_t))), 0.0)
    # no walls: eps I and no coupling (Stack would take the uniform modes, so the matrices are compared)
    harmonics = fourier.make_harmonics(2, (1.0, 1.0), 13)
    eps = 3.0 + 0.4j
    uniform = fourier.convolution(np.full((8, 8), eps), harmonics, 'normal', (1.0, 1.0))
    eye = np.eye(harmonics.count)
    _within(add, 'normal_uniform_raster', max(
        np.max(np.abs(matrix - expected)) for matrix, expected in
        ((uniform.eps_xx, eps * eye), (uniform.eps_yy, eps * eye), (uniform.eps_zz_inverse, eye / eps),
         (uniform.eps_xy, 0.0), (uniform.eps_yx, 0.0))), _NO_WALLS)
    # refusals: no periods; a checkerboard of single cells, too fine for the blur of the normal field
    checkerboard = 1.0 + np.indices((64, 64)).sum(axis=0) % 2
    add('normal_refuses_no_periods', raises(lambda: fourier.convolution(checkerboard, harmonics, 'normal')))
    add('normal_refuses_fine_pattern',
        raises(lambda: fourier.convolution(checkerboard, harmonics, 'normal', (1.0, 1.0))))
    # Oblique walls: stripes along x + y = const on a square lattice P are the 1D grating of period P / sqrt(2) turned
    # by 45 deg. The binary raster f((i + j) mod N) has only the coefficients m = n (up to N), those of the 1D bar x
    # sinc(m / N) x a shift of the origin. phi = 45 deg: p across the stripes, s along them.
    period, wavelength, depth, cells = 0.5e-6, 1e-6, 0.3e-6, 128
    stripes = Stack((period, period), 1.0, 2.25)
    index = np.add.outer(np.arange(cells), np.arange(cells)) % cells
    stripes.add_raster(depth, (index < cells // 2).astype(np.int64), materials=(1.0, 4.0))
    turned_period = period / math.sqrt(2.0)
    turned = Stack(turned_period, 1.0, 2.25)
    turned.add_pattern(depth, 1.0, [Bar(0.0, 0.5 * turned_period, 4.0)], resolution=1024)
    reference = _zero_order(turned.solve(wavelength, 0.0, 0.0, harmonics=(40,)))
    normal, laurent = (_zero_order(stripes.solve(wavelength, 0.0, 45.0, harmonics=(5, 5), factorization=rule))
                       for rule in ('normal', 'laurent'))
    error_normal, error_laurent = (np.max(np.abs(values[:, 1, 1] - reference[:, 1, 1])) for values in (normal, laurent))
    add('normal_diagonal_stripes_p', error_normal <= _NORMAL_GAIN * error_laurent, value=float(error_normal),
        expected=float(error_laurent), tolerance=_NORMAL_GAIN)
    _within(add, 'normal_diagonal_stripes_s_is_laurent', np.max(np.abs(normal[:, 0, 0] - laurent[:, 0, 0])), _SYMMETRY)
    _within(add, 'normal_diagonal_stripes_cross', max(np.max(np.abs(normal[:, 0, 1])), np.max(np.abs(normal[:, 1, 0]))),
            _SYMMETRY)

    def pillars(eps, period=0.9e-6, radius=0.25e-6, depth=0.22e-6, background=1.0):
        stack = Stack((period, period), 1.0, 1.45 ** 2)
        stack.add_pattern(depth, background, [Circle((0.0, 0.0), radius, eps)], resolution=(48, 48))
        return stack
    # lossless circular pillars, conical incidence
    result = pillars(6.25).solve(1.3e-6, 15.0, 40.0, harmonics=37, factorization='normal')
    for k, polarization in enumerate(('s', 'p')):
        _within(add, f'normal_energy_{polarization}', abs(result.R_total[0, 0, k] + result.T_total[0, 0, k] - 1.0),
                _ENERGY)
    # lossy pillars at normal incidence: s and p reflect alike (r_p = -r_s: H-continuity sign), nothing crosses over,
    # and the x <-> y mirror maps p on order (m, n) to s on (n, m)
    result = pillars(6.25 - 0.3j).solve(1.1e-6, 0.0, 0.0, harmonics=37, factorization='normal')
    r, t = _zero_order(result)
    _within(add, 'normal_symmetry_r', abs(r[0, 0] + r[1, 1]), _SYMMETRY)
    _within(add, 'normal_symmetry_t', abs(t[0, 0] - t[1, 1]), _SYMMETRY)
    _within(add, 'normal_symmetry_cross', max(abs(r[0, 1]), abs(r[1, 0]), abs(t[0, 1]), abs(t[1, 0])), _SYMMETRY)
    swapped = np.array([result.index(n, m) for m, n in result.orders])
    for name, efficiency in (('R', result.R), ('T', result.T)):
        _within(add, f'normal_mirror_{name}', np.max(np.abs(efficiency[0, 0, 1] - efficiency[0, 0, 0, swapped])),
                _SYMMETRY)
    # mild contrast, only the zero order propagates and no order can be guided: the limit that both rules share
    mild = pillars(2.25, period=0.5e-6, radius=0.15e-6, depth=0.3e-6, background=1.44)
    li, normal = (_zero_order(mild.solve(1e-6, 0.0, 0.0, harmonics=121, factorization=rule))
                  for rule in ('li', 'normal'))
    _within(add, 'normal_and_li_agree', np.max(np.abs(normal - li)), _RULES_AGREE)


def check_rcwa_fields(add):
    """Tangential continuity of the reconstructed harmonics at every interface; plane-wave fields of a film."""
    from .shapes import Bar
    from .stack import Stack
    stack = Stack(0.8e-6, 1.0, 2.25)
    stack.add_pattern(0.2e-6, 1.0, [Bar(0.0, 0.3e-6, 5.0 - 0.4j)], resolution=800)
    stack.add_layer(0.1e-6, 2.0)
    stack.add_pattern(0.15e-6, 1.5, [Bar(0.1e-6, 0.4e-6, 3.0)], resolution=800)
    solution = stack.point_solution(0.6e-6, 20.0, 35.0, harmonics=15)
    thicknesses = [layer.thickness for layer in stack.layers]
    tangential = [0, 1, 3, 4]
    for region in range(len(thicknesses) + 1):
        above = solution.harmonic_fields(region, 0.0 if region == 0 else thicknesses[region - 1])[tangential]
        below = solution.harmonic_fields(region + 1, 0.0)[tangential]
        _within(add, f'continuity_interface_{region}', max_relative_error(above, below), _CONTINUITY)
    # fields of the uniform film stack against its plane-wave amplitudes (phi = 0: s = y)
    film = _film_stack(400e-9)
    theta = 37.0
    result = film.solve(_FILM_WAVELENGTH, theta, 0.0, harmonics=11)
    zero = result.index(0)
    k0 = 2.0 * math.pi / _FILM_WAVELENGTH
    kx, kz = k0 * math.sin(math.radians(theta)), k0 * math.cos(math.radians(theta))
    x = np.linspace(-0.3e-6, 0.5e-6, 7)
    z_above = -0.3 * _FILM_WAVELENGTH
    fields = film.fields(_FILM_WAVELENGTH, x, 0.0, z_above, polarization='s', theta_deg=theta, harmonics=11)
    r_s = result.amplitudes_r[0, 0, 0, 0, zero]
    expected = np.exp(-1j * (kx * x + kz * z_above)) + r_s * np.exp(-1j * (kx * x - kz * z_above))
    _within(add, 'superstrate_field_s', np.max(np.abs(fields['Ey'] - expected)), _EXACT)
    depth = film.thickness + 0.2 * _FILM_WAVELENGTH
    n_sub = math.sqrt(_FILM_EPS[-1].real)
    for k, polarization in enumerate(('s', 'p')):
        fields = film.fields(_FILM_WAVELENGTH, x, 0.0, depth, polarization=polarization, theta_deg=theta, harmonics=11)
        t = abs(result.amplitudes_t[0, 0, k, k, zero])
        e_norm = np.sqrt(sum(np.abs(fields[name]) ** 2 for name in ('Ex', 'Ey', 'Ez')))
        h_norm = np.sqrt(sum(np.abs(fields[name]) ** 2 for name in ('Hx', 'Hy', 'Hz')))
        _within(add, f'substrate_e_{polarization}', np.max(np.abs(e_norm - t)), _EXACT)
        _within(add, f'substrate_h_{polarization}', np.max(np.abs(h_norm * ETA0 / n_sub - t)), _EXACT)
