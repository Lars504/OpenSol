"""Self-test checks of the RCWA package (CPU, no model run): thin-film stacks against the Airy recursion (both
polarisations, oblique incidence, 1D and 2D lattices, a lossy film; library media and refusals), gratings (energy
balance of lossless 1D conical and 2D gratings, grating-equation order directions, the +-1 symmetry at normal
incidence, the R_0(theta) = R_0(-theta) reciprocity of an asymmetric lossy grating, the x <-> y mirror of a square
lattice), factorisation (Li vs Laurent convergence on a metallic lamellar grating, a y-uniform 2D grating equal to the
1D one, the quasi-static effective-medium limit), fields (tangential continuity at every interface, plane waves of
a film) and worker threads (parallel = serial, the error of the first failing wavelength, the worker count). The
SelfTestCases that run them live in model.selftests_rcwa, which passes its SubChecks.add."""
import math
import threading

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
_GOLD = 5e-3            # library gold at 1550 nm vs the description's -116 - 10.6j (rounded to 3 digits)
_PARALLEL = 1e-10       # one BLAS thread per worker vs the threaded BLAS (relative to the largest): eig, solves ~1e-12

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
    _within(add, 'library_silicon', abs(silicon - 12.08), 1e-12)
    gold = library('gold').permittivity(1.55e-6)
    _within(add, 'library_gold', abs(gold - (-116.0 - 10.6j)) / abs(-116.0 - 10.6j), _GOLD, value=str(gold))
    gold_table = library('gold', data='table').permittivity(1.55e-6)
    add('library_gold_table_lossy', gold_table.imag < 0.0 and gold_table.real < 0.0, value=str(gold_table))
    # refusals
    add('refuses_anisotropic_library', raises(lambda: library('lithium_niobate_z_cut')))
    add('refuses_lossy_superstrate',
        raises(lambda: Stack(400e-9, superstrate=2.0 - 0.1j).solve(_FILM_WAVELENGTH, harmonics=5)))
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


def _raised(call):
    """(type name, text) of the exception call() raises, None without one."""
    try:
        call()
    except Exception as error:
        return type(error).__name__, str(error)
    return None


def check_rcwa_workers(add):
    """The parallel wavelength loop against the serial one, its errors, its shared state and the worker count rule."""
    from ..solvers import host_direct
    from . import stack as stack_module
    from .shapes import Bar, Rectangle
    from .stack import Stack
    from .workers import MIN_TASK_FLOPS, PARALLEL_BYTES, run_in_order, worker_count
    wavelengths = np.linspace(0.62e-6, 0.86e-6, 7)
    calls = []

    def dispersive(wavelength):
        calls.append((threading.get_ident(), wavelength))
        return 2.0 + (0.3e-6 / wavelength) ** 2 - 0.05j
    # a constant grating (transformed once), a dispersive one and a film, planar and conical incidence; a 2D lattice
    one = Stack(0.8e-6, 1.0, 2.25)
    one.add_pattern(0.2e-6, 1.0, [Bar(0.0, 0.3e-6, 5.0 - 0.4j)], resolution=256)
    one.add_pattern(0.15e-6, dispersive, [Bar(0.1e-6, 0.4e-6, 3.0)], resolution=256)
    one.add_layer(0.1e-6, dispersive)
    two = Stack((0.7e-6, 0.6e-6), 1.0, 2.25)
    two.add_pattern(0.2e-6, 1.0, [Rectangle((0.0, 0.0), (0.3e-6, 0.25e-6), 6.0 - 0.1j)], resolution=(32, 32))
    exact = ('wavelengths', 'orders', 'kx', 'ky', 'kz_r', 'kz_t', 'eps_superstrate', 'eps_substrate')
    computed = ('e_r', 'h_r', 'e_t', 'h_t', 'amplitudes_r', 'amplitudes_t', 'incident_flux')

    def compare(name, result, reference):
        add(f'{name}_exact_arrays', all(np.array_equal(getattr(result, key), getattr(reference, key))
                                        for key in exact))
        _within(add, name, max(max_relative_error(getattr(result, key), getattr(reference, key))
                               for key in computed), _PARALLEL)
    for name, stack, angles, harmonics in (('planar_1d', one, {'theta_deg': [0.0, 20.0]}, 15),
                                           ('conical_1d', one, {'theta_deg': [10.0, 20.0], 'phi_deg': 35.0}, 15),
                                           ('conical_2d', two, {'theta_deg': 12.0, 'phi_deg': 25.0}, 13)):
        serial = stack.solve(wavelengths, harmonics=harmonics, workers=1, **angles)
        calls.clear()
        compare(name, stack.solve(wavelengths, harmonics=harmonics, workers=3, **angles), serial)
        if stack is one:   # a user's callable: once per Medium and wavelength, never on a worker thread
            add(f'{name}_media_calls', len(calls) == 2 * wavelengths.size
                and {thread for thread, _ in calls} == {threading.get_ident()}, value=len(calls))
    stack_module._REUSE_CONSTANT_LAYERS = False
    try:
        compare('constant_layers_reused', serial, two.solve(wavelengths, harmonics=13, workers=1, theta_deg=12.0,
                                                            phi_deg=25.0))
    finally:
        stack_module._REUSE_CONSTANT_LAYERS = True

    # errors: order +-1 grazes the superstrate at 1 um, the medium raises below 0.75 um; the first one in order wins
    def bounded(wavelength):
        if wavelength < 0.75e-6:
            raise ValueError('below its table')
        return 2.25
    grazing = Stack(1e-6, 1.0, bounded)
    for name, values, text in (('wood_first', (1.2e-6, 1.1e-6, 1e-6, 0.9e-6, 0.7e-6), 'superstrate: a diffraction '),
                               ('medium_first', (1.2e-6, 0.7e-6, 1.1e-6, 1e-6, 0.9e-6), "medium 'bounded': ")):
        serial_error = _raised(lambda: grazing.solve(values, harmonics=5, workers=1))
        parallel_error = _raised(lambda: grazing.solve(values, harmonics=5, workers=3))
        add(f'{name}_error', serial_error == parallel_error and serial_error is not None
            and serial_error[0] == 'ValueError' and serial_error[1].startswith(text), value=str(parallel_error),
            expected=str(serial_error))

    # the loop itself: three tasks at a time, one BLAS thread meanwhile and the earlier count after
    def blas_threads():
        pools = host_direct._BLAS_POOLS.get('pools')   # looked up by the parallel solves above
        return [] if pools is None else [pool.num_threads for pool in pools.lib_controllers]
    meeting, seen, held = threading.Barrier(3), [], []

    def meet(index, abandoned):
        meeting.wait(timeout=20.0)   # broken unless three workers are inside at once
        seen.append(index)
        held.extend(blas_threads())
    before = blas_threads()
    run_in_order(meet, 6, 3)
    add('loop_concurrent', sorted(seen) == list(range(6)), value=sorted(seen))
    add('loop_one_blas_thread', all(count == 1 for count in held) and blas_threads() == before, value=before)
    # index 1 fails while index 0 still runs, then index 0 fails: its error is raised and index 2 never starts
    later_failed, started = threading.Event(), []

    def fail(index, abandoned):
        started.append(index)
        if index == 0:
            later_failed.wait(timeout=20.0)
        later_failed.set()
        raise ValueError(f'index {index}')
    error = _raised(lambda: run_in_order(fail, 8, 2))
    add('loop_first_error', error == ('ValueError', 'index 0') and sorted(started) == [0, 1], value=str(error),
        started=sorted(started))
    # worker count
    add('one_worker_small_tasks', worker_count(None, 64, 1, 0.1 * MIN_TASK_FLOPS, 10) == 1)
    add('one_worker_memory_bound', worker_count(8, 8, PARALLEL_BYTES, 1e12, 1000) == 1)
    add('at_most_one_worker_per_task', worker_count(8, 2, 1, 1e12, 10) == 2)
    for value in (0, 1.5, True):
        add(f'refuses_workers_{value}', raises(lambda: two.solve(wavelengths, harmonics=5, workers=value)))
