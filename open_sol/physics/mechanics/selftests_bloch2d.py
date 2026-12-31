"""Bloch / Floquet unit cells of the 2D solid_mechanics (periodic_x / periodic_y, bloch_kx / bloch_ky; both mesh kinds):
bulk bands of an all-periodic homogeneous cell against the folded sound lines (plane strain, a k = 0 cell with its
rigid modes dropped, guided 2.5D with axial_wavenumber), the Rayleigh wave of a periodic half-space slab
(fixed or elastic-PML bottom), Lamb waves of a free plate cell against the Rayleigh-Lamb equations, the YZ lithium
niobate SAW (free and metallised surface), the validation rules and the 'solid_bloch_band_diagram' and
'solid_bloch_hexagonal_bands' templates; definition registers them."""
import cmath
import copy
import math

import numpy as np

from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, lithium_niobate_entry, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, ParameterSpec,
                           PhysicsSpec, StudySpec, SweepSpec)
from .selftests import _elastic, _lame

# definition imports this module for its template: the sibling selftests modules load inside the checks only
UM = 1e-6
_SOLID = 'solid'
_SOLID_TYPE = 'solid_mechanics'   # = selftests.SOLID_TYPE_NAME
_TABLE = 'bands'
_FREQUENCY_COLUMN = 1
_ISOTROPIC = (100e9, 0.25, 2000.0)   # E [Pa], nu, rho [kg/m^3]


def _speeds():
    """(c_L, c_T) [m/s] of _ISOTROPIC in plane strain."""
    youngs_modulus, poisson_ratio, density = _ISOTROPIC
    lame_lambda, mu = _lame(youngs_modulus, poisson_ratio)
    return math.sqrt((lame_lambda + 2.0 * mu) / density), math.sqrt(mu / density)


def _medium(selection=('all',)):
    youngs_modulus, poisson_ratio, density = _ISOTROPIC
    return MaterialSpec('medium', properties=_elastic(youngs_modulus, poisson_ratio, rho=density),
                        selection=list(selection))


def _mesh(kind, step):
    if kind == TRIANGLE_MESH:
        return MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=step)
    return MeshSpec(mode='uniform', dx=step)


def _cell_spec(title, size, kind, step, settings, features=(), count=4, materials=None, geometry=()):
    return ModelSpec(title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
                     materials=list(materials or [_medium()]),
                     physics=[PhysicsSpec(_SOLID, _SOLID_TYPE, settings=dict(settings),
                                          features=[*features, FeatureSpec(_TABLE, 'resonance_table')])],
                     meshes=[_mesh(kind, step)], solver_defaults=cpu_defaults(),   # host modal solves either way
                     study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': count}))


def _table_frequencies(results):
    return sorted(float(row[_FREQUENCY_COLUMN]) for row in results.result(_SOLID, _TABLE)['rows'])


def _band_error(measured, expected):
    if len(measured) < len(expected):
        return math.inf
    return float(np.max(np.abs(np.asarray(measured[:len(expected)]) / np.asarray(expected) - 1.0)))


# ---- solid_bloch_bulk_bands_2d: an all-periodic homogeneous square cell ----
# a = 1 um, periodic x and y, k = (0.3, 0.17) pi / a: the bands are the folded sound lines c_L |k + G| and c_T |k + G|
# (G on the 2 pi / a lattice; plane strain c_L = sqrt((lambda + 2 mu) / rho), c_T = sqrt(mu / rho)); the 6 lowest.
# Runs: tensor (Q1, a / 32), triangles (P2, h a / 8), guided (tensor,
# axial_wavenumber k_z = 0.4 pi / a: c |(k + G, k_z)| with the transverse line twice), gamma_tensor /
# gamma_triangles (k = 0, target 0.5 c_T / a: the two free translations counted and dropped, the 4-fold c_T 2 pi / a
# band, 6 modes asked: with 4 ARPACK may return only 3 copies of the exactly degenerate Q1 band). Runs strained
# (triangles, plane strain) and strained_plane_stress: stress_stiffening with initial_stress_xx S = 20 GPa and a cooling
# whose thermal stress T = -E alpha dT / (1 - 2 nu) (plane stress 1 - nu) stays too, as the cell keeps its size (static
# state u = 0 at phase 1, no supports): rho omega^2 = rho c^2 |q|^2 + (S + T) q_x^2 + T q_y^2 of q = k + G, plane stress
# c_L^2 = E / ((1 - nu^2) rho); strained is the last value of a reused sweep of k from Gamma (0, k / 2, k): one build, the
# static state of the first value. Tolerances from the measured errors (Q1 ~2.5e-3 at the 6th band, P2 ~1e-4).
_BULK_SIZE = 1.0 * UM
_BULK_K = (0.3 * math.pi / _BULK_SIZE, 0.17 * math.pi / _BULK_SIZE)
_BULK_KZ = 0.4 * math.pi / _BULK_SIZE
_BULK_BANDS = 6
_GAMMA_BANDS = 4
_BULK_RUNS = {   # run: (mesh kind, step, tolerance)
    'tensor': (TENSOR_MESH, _BULK_SIZE / 32.0, 4e-3), 'triangles': (TRIANGLE_MESH, _BULK_SIZE / 8.0, 3e-4),
    'guided': (TENSOR_MESH, _BULK_SIZE / 32.0, 4e-3),
    'gamma_tensor': (TENSOR_MESH, _BULK_SIZE / 32.0, 4e-3), 'gamma_triangles': (TRIANGLE_MESH, _BULK_SIZE / 8.0, 3e-4),
    'strained': (TRIANGLE_MESH, _BULK_SIZE / 8.0, 3e-4),
    'strained_plane_stress': (TRIANGLE_MESH, _BULK_SIZE / 8.0, 3e-4)}
_BULK_STRESS, _BULK_ALPHA, _BULK_COOLING = 20e9, 1e-5, -5000.0   # S [Pa]; linear material: exaggerated, to be seen


def _bulk_spec(run):
    kind, step, _ = _BULK_RUNS[run]
    k_x, k_y = _BULK_K
    settings = {'periodic_x': True, 'periodic_y': True, 'bloch_kx': k_x, 'bloch_ky': k_y}
    count = _BULK_BANDS
    if run.startswith('gamma'):
        settings.update(bloch_kx=0.0, bloch_ky=0.0, target_frequency=0.5 * _speeds()[1] / _BULK_SIZE)
        count = _GAMMA_BANDS + 2   # Lanczos may miss a copy of an exactly 4-fold band (Q1 square cells) at n = 4
    if run == 'guided':
        settings['axial_wavenumber'] = _BULK_KZ
    features, materials = (), None
    if run.startswith('strained'):
        settings.update(stress_stiffening=True,
                        out_of_plane='plane_stress' if run == 'strained_plane_stress' else 'plane_strain')
        youngs_modulus, poisson_ratio, density = _ISOTROPIC
        features = (FeatureSpec('cooling', 'temperature_change', ['all'], {'delta_T': _BULK_COOLING}),)
        materials = [MaterialSpec('medium', selection=['all'], properties=_elastic(
            youngs_modulus, poisson_ratio, rho=density, alpha=_BULK_ALPHA, initial_stress_xx=_BULK_STRESS))]
    if run == 'strained':   # target: between the rigid translations of Gamma and the first band
        settings.update(bloch_kx=f'k_scale * {k_x!r}', bloch_ky=f'k_scale * {k_y!r}', target_frequency=1e6)
    spec = _cell_spec(f'Self-test: 2D Bloch bulk bands ({run})', (_BULK_SIZE, _BULK_SIZE), kind, step, settings,
                      features, count=count, materials=materials)
    if run == 'strained':
        spec.parameters = [ParameterSpec('k_scale', 1.0, 'k over the k of the other runs')]
        spec.study.sweep = SweepSpec('k_scale', [0.0, 0.5, 1.0], reuse_build=True)
    return spec


def _strained_lines(plane_stress):
    """The _BULK_BANDS lowest folded bands [Hz] of the medium under the stress of the strained runs."""
    youngs_modulus, poisson_ratio, density = _ISOTROPIC
    c_l, c_t = _speeds()
    if plane_stress:
        c_l = math.sqrt(youngs_modulus / ((1.0 - poisson_ratio ** 2) * density))
    thermal = (-youngs_modulus * _BULK_ALPHA * _BULK_COOLING / (1.0 - (1.0 if plane_stress else 2.0) * poisson_ratio))
    step = 2.0 * math.pi / _BULK_SIZE
    waves = [(_BULK_K[0] + step * i, _BULK_K[1] + step * j) for i in range(-3, 4) for j in range(-3, 4)]
    return sorted(math.sqrt((speed ** 2 + thermal / density) * (q_x ** 2 + q_y ** 2)
                            + _BULK_STRESS / density * q_x ** 2) / (2.0 * math.pi)
                  for q_x, q_y in waves for speed in (c_l, c_t))[:_BULK_BANDS]


def _sound_lines(k_x, k_y, k_z=None, count=_BULK_BANDS):
    """The `count` lowest folded sound-line frequencies [Hz] (k_z: guided, transverse twice)."""
    c_l, c_t = _speeds()
    speeds = (c_l, c_t) if k_z is None else (c_l, c_t, c_t)
    step = 2.0 * math.pi / _BULK_SIZE
    values = [speed * math.sqrt((k_x + step * i) ** 2 + (k_y + step * j) ** 2 + (k_z or 0.0) ** 2) / (2.0 * math.pi)
              for i in range(-3, 4) for j in range(-3, 4) for speed in speeds]
    return sorted(values)[:count]


def _check_bulk(results_by_name):
    errors, tolerances, details = {}, {}, {}
    measured = {run: _table_frequencies(results) for run, results in results_by_name.items()}
    for run in results_by_name:
        if run.startswith('gamma'):
            expected = [_speeds()[1] / _BULK_SIZE] * _GAMMA_BANDS
        elif run.startswith('strained'):
            expected = _strained_lines(run == 'strained_plane_stress')
        else:
            expected = _sound_lines(*_BULK_K, k_z=_BULK_KZ if run == 'guided' else None)
        errors[run] = _band_error(measured[run], expected)
        tolerances[run] = _BULK_RUNS[run][2]
        details[run] = {'measured_Hz': measured[run], 'expected_Hz': list(expected)}
    builds = results_by_name['strained'].summary()['sweep']['builds']
    # column band: counted from zero frequency, the two free translations of the zone centre included
    errors['band numbers'], tolerances['band numbers'] = float(sum(
        int(row[-1] != number) for run, results in results_by_name.items()
        for number, row in enumerate(sorted(results.result(_SOLID, _TABLE)['rows'],
                                            key=lambda row: row[_FREQUENCY_COLUMN]),
                                     3 if run.startswith('gamma') else 1))), 0.5
    errors['builds of the reused sweep'], tolerances['builds of the reused sweep'] = float(builds - 1), 0.5
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_bloch_rayleigh_2d: the Rayleigh wave of a periodic half-space slab ----
# Period L = 1 um along x at k = pi / (2 L) (the folded branch |k - 2 pi / L| lies 3 x higher), free top, 8 um deep with
# a Fixed bottom (tensor Q1 L / 16), or 3 um above an 8-layer elastic PML on y_lo (triangles P2 h L / 4, target at the
# Rayleigh frequency). The lowest mode is the Rayleigh wave, c = 2 pi f / k against the root c_R of (2 - xi^2)^2 = 4
# sqrt(1 - xi^2) sqrt(1 - xi^2 c_T^2 / c_L^2), xi = c / c_T (nu 0.25: c_R = 0.9194 c_T). Tolerance 1e-2 (measured:
# tensor 8e-4, PML 2e-3). The Fixed-bottom slab on P2 triangles is examples/mechanics/rayleigh_wave_bloch_dispersion
# (c_R within 1e-3 over k = 0.2 .. 0.5 x 2 pi / L).
_SLAB_PERIOD = 1.0 * UM
_SLAB_K = 0.5 * math.pi / _SLAB_PERIOD
_SLAB_RUNS = {'tensor': (TENSOR_MESH, _SLAB_PERIOD / 16.0, 8.0 * UM, False),
              'pml': (TRIANGLE_MESH, _SLAB_PERIOD / 4.0, 3.0 * UM, True)}
_RAYLEIGH_TOLERANCE = 1e-2


def rayleigh_speed(c_l, c_t) -> float:
    """[m/s] root c_R of the Rayleigh equation (2 - xi^2)^2 = 4 sqrt(1 - xi^2) sqrt(1 - xi^2 c_T^2 / c_L^2)."""
    from scipy.optimize import brentq
    ratio = (c_t / c_l) ** 2
    root = brentq(lambda xi: (2.0 - xi * xi) ** 2 - 4.0 * math.sqrt(1.0 - xi * xi) * math.sqrt(1.0 - xi * xi * ratio),
                  0.5, 0.999999)
    return root * c_t


def _slab_spec(run):
    kind, step, depth, pml = _SLAB_RUNS[run]
    settings = {'periodic_x': True, 'bloch_kx': _SLAB_K}
    features = []
    if pml:
        settings.update(pml_y_lo=True, pml_cells=8,
                        target_frequency=rayleigh_speed(*_speeds()) * _SLAB_K / (2.0 * math.pi))
    else:
        features.append(FeatureSpec('bottom', 'fixed', ['y_lo']))
    return _cell_spec(f'Self-test: 2D Bloch Rayleigh slab ({run})', (_SLAB_PERIOD, depth), kind, step, settings,
                      features, count=2)


def _check_rayleigh(results_by_name):
    expected = rayleigh_speed(*_speeds())
    errors, tolerances, details = {}, {}, {'c_R_expected': expected}
    for run, results in results_by_name.items():
        frequencies = _table_frequencies(results)
        speed = 2.0 * math.pi * frequencies[0] / _SLAB_K if frequencies else math.nan
        errors[run] = abs(speed / expected - 1.0) if frequencies else math.inf
        tolerances[run] = _RAYLEIGH_TOLERANCE
        details[run] = {'c_measured': speed, 'frequencies_Hz': frequencies}
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_bloch_lamb_2d: Lamb waves of a free plate cell ----
# Plate 0.5 um thick, period L = 1 um along x, no supports, k = pi / (2 L): the 3 lowest modes against the roots of the
# Rayleigh-Lamb equations (symmetric (q^2 - k^2)^2 cos(p h/2) sin(q h/2) / q + 4 k^2 p sin(p h/2) cos(q h/2) = 0,
# antisymmetric (q^2 - k^2)^2 sin(p h/2) / p cos(q h/2) + 4 k^2 q sin(q h/2) cos(p h/2) = 0, p^2 = omega^2 / c_L^2 - k^2,
# q^2 = omega^2 / c_T^2 - k^2, real for imaginary p, q) at k and k +- 2 pi / L: A0, S0 and the folded A0. Tolerances:
# triangles P2 h / 4 3e-4 (measured 1.8e-4), tensor Q1 h / 16 5e-3 (3e-3).
_PLATE_THICKNESS = 0.5 * UM
_PLATE_RUNS = {'triangles': (TRIANGLE_MESH, _PLATE_THICKNESS / 4.0, 3e-4),
               'tensor': (TENSOR_MESH, _PLATE_THICKNESS / 16.0, 5e-3)}
_PLATE_MODES = 3
_LAMB_SCAN = 4000


def _lamb_residual(omega, k, symmetric):
    c_l, c_t = _speeds()
    half = 0.5 * _PLATE_THICKNESS
    p = cmath.sqrt(omega * omega / c_l ** 2 - k * k)
    q = cmath.sqrt(omega * omega / c_t ** 2 - k * k)

    def sine_over(z):   # sin(z h / 2) / z, real for real or imaginary z
        return half if abs(z) == 0.0 else cmath.sin(z * half) / z
    if symmetric:
        value = (q * q - k * k) ** 2 * cmath.cos(p * half) * sine_over(q) + 4.0 * k * k * p * cmath.sin(p * half) * \
            cmath.cos(q * half)
    else:
        value = (q * q - k * k) ** 2 * sine_over(p) * cmath.cos(q * half) + 4.0 * k * k * q * cmath.sin(q * half) * \
            cmath.cos(p * half)
    return value.real


def lamb_frequencies(k_values, f_max, count) -> list:
    """The `count` lowest Rayleigh-Lamb frequencies [Hz] below f_max over the wavenumbers k_values [rad/m] (sign
    changes on a uniform omega scan, brentq)."""
    from scipy.optimize import brentq
    omegas = np.linspace(1e-3, 1.0, _LAMB_SCAN) * 2.0 * math.pi * f_max   # omega -> 0 is a trivial root
    roots = []
    for k in k_values:
        for symmetric in (True, False):
            values = np.array([_lamb_residual(omega, k, symmetric) for omega in omegas])
            for index in np.flatnonzero(values[:-1] * values[1:] < 0.0):
                roots.append(brentq(_lamb_residual, omegas[index], omegas[index + 1], args=(k, symmetric)))
    return sorted(root / (2.0 * math.pi) for root in roots)[:count]


def _plate_spec(run):
    kind, step, _ = _PLATE_RUNS[run]
    return _cell_spec(f'Self-test: 2D Bloch Lamb plate ({run})', (_SLAB_PERIOD, _PLATE_THICKNESS), kind, step,
                      {'periodic_x': True, 'bloch_kx': _SLAB_K}, count=_PLATE_MODES)


def _check_lamb(results_by_name):
    period = 2.0 * math.pi / _SLAB_PERIOD
    expected = lamb_frequencies((_SLAB_K, _SLAB_K - period, _SLAB_K + period), 4e9, _PLATE_MODES)
    errors, tolerances, details = {}, {}, {'expected_Hz': expected}
    for run, results in results_by_name.items():
        measured = _table_frequencies(results)
        errors[run] = _band_error(measured, expected) if len(expected) == _PLATE_MODES else math.inf
        tolerances[run] = _PLATE_RUNS[run][2]
        details[run] = {'measured_Hz': measured}
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_bloch_ln_saw_2d: the YZ lithium niobate SAW on a periodic piezoelectric slab ----
# Crystal entry euler (0, 90, 90), plane sagittal (model x = crystal Z, the propagation; y = -crystal Y, the surface
# normal): period L = 1 um at k = pi / (2 L), substrate 8 um deep with a Fixed bottom (D_n = 0 there), Q1 cells of L /
# 16, piezoelectric, no electrode (k != 0 excludes a constant potential). Runs free (3 um of void dielectric eps0 above
# the surface: the open surface) and metallised (an electrode at 0 V on the surface y_hi). Reference: the literature
# YZ LN SAW speeds v_free = 3488 m/s, v_metal = 3404 m/s (the crystal set is Warner 1967 with the measured density, not
# the set behind those speeds: a sanity check, tolerance 2e-2; measured +0.5 % / +0.3 % with the former density 4700
# kg/m^3, the density 4642.8 adds ~0.6 % to every speed); details also K^2 = 2 (v_free - v_metal) / v_free (literature
# ~4.8 %). Run grating:
# one IDT-like period p = L of a shorted strip (electrode_domain at 0 V on the top cell row, metallisation 0.5, no mass),
# 6 um deep, at the zone edge k = pi / p (real phase -1): the two lowest modes are the stopband edges v = 2 p f; no
# closed form here, so the check is a band: both edges within [0.98 v_metal, 1.02 v_free] of the references and a
# relative gap in (0.1 %, 5 %) (measured 3404.5 / 3441.8 m/s, gap 1.1 %, with the former density 4700 kg/m^3).
_SAW_DEPTH = 8.0 * UM
_SAW_VACUUM = 3.0 * UM
_SAW_STEP = _SLAB_PERIOD / 16.0
_SAW_REFERENCE = {'free': 3488.0, 'metallised': 3404.0}
_SAW_TOLERANCE = 2e-2
_SAW_RUNS = ('free', 'metallised', 'grating')
_GRATING_DEPTH = 6.0 * UM
_GRATING_GAP = (1e-3, 5e-2)
YZ_EULER = [0.0, 90.0, 90.0]


def _saw_spec(run):
    features = [FeatureSpec('bottom', 'fixed', ['y_lo'])]
    depth = _GRATING_DEPTH if run == 'grating' else _SAW_DEPTH
    height = depth + (_SAW_VACUUM if run == 'free' else 0.0)
    geometry = [GeometrySpec('substrate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _SLAB_PERIOD, 'y1': depth})]
    if run == 'metallised':
        features.append(FeatureSpec('metal', 'electrode', ['y_hi'], {'connection': 'voltage', 'voltage': 0.0}))
    if run == 'grating':
        geometry.append(GeometrySpec('strip', 'rectangle', {'x0': 0.25 * _SLAB_PERIOD, 'y0': depth - _SAW_STEP,
                                                            'x1': 0.75 * _SLAB_PERIOD, 'y1': depth}))
        features.append(FeatureSpec('finger', 'electrode_domain', ['strip'], {'connection': 'voltage',
                                                                               'voltage': 0.0}))
    material = MaterialSpec('yz_ln', dispersion=[lithium_niobate_entry(YZ_EULER, plane='sagittal')],
                            selection=['substrate'])
    wavenumber = math.pi / _SLAB_PERIOD if run == 'grating' else _SLAB_K
    return _cell_spec(f'Self-test: 2D Bloch YZ lithium niobate SAW ({run})', (_SLAB_PERIOD, height), TENSOR_MESH,
                      _SAW_STEP, {'periodic_x': True, 'bloch_kx': wavenumber, 'piezoelectric': True}, features,
                      count=2, materials=[material], geometry=geometry)


def _check_saw(results_by_name):
    errors, tolerances, details = {}, {}, {}
    speeds = {}
    for run, results in results_by_name.items():
        frequencies = _table_frequencies(results)
        if run == 'grating':   # stopband edges at the zone edge: a band check (module comment)
            edges = [2.0 * _SLAB_PERIOD * value for value in frequencies[:2]]
            gap = edges[1] / edges[0] - 1.0 if len(edges) == 2 else math.nan
            inside = (len(edges) == 2 and 0.98 * _SAW_REFERENCE['metallised'] <= edges[0]
                      and edges[1] <= 1.02 * _SAW_REFERENCE['free'] and _GRATING_GAP[0] < gap < _GRATING_GAP[1])
            errors[run], tolerances[run] = (0.0 if inside else math.inf), 1.0
            details[run] = {'edge_speeds': edges, 'relative_gap': gap}
            continue
        speeds[run] = 2.0 * math.pi * frequencies[0] / _SLAB_K if frequencies else math.nan
        errors[run] = abs(speeds[run] / _SAW_REFERENCE[run] - 1.0) if frequencies else math.inf
        tolerances[run] = _SAW_TOLERANCE
        details[run] = {'v_measured': speeds[run], 'v_reference': _SAW_REFERENCE[run]}
    if 'free' in speeds and 'metallised' in speeds:
        details['K2'] = 2.0 * (speeds['free'] - speeds['metallised']) / speeds['free']
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_bloch_loose_piece_2d: a block with a void beside it in the period ----
# Cell 1 x 0.5 um, periodic along x at k = pi / (2 L), a 0.5 x 0.25 um block in a void: free inside the cell, touching
# x_lo opposite the void, or cut in two by the periodic sides: one free body, so the same frequencies. Runs tensor
# (cells L / 8: equal grids, round-off), piezo (tensor, YZ lithium niobate; the potential is periodic through the void)
# and triangles (another mesh each: P2 h L / 16, discretisation error, 9e-6).
_PIECES = {'inside': ((0.25, 0.75),), 'opposite': ((0.0, 0.5),), 'cut': ((0.0, 0.25), (0.75, 1.0))}
_PIECE_RUNS = {   # run: (mesh kind, cells per period, tolerance)
    'tensor': (TENSOR_MESH, 8, 1e-6), 'piezo': (TENSOR_MESH, 8, 1e-6), 'triangles': (TRIANGLE_MESH, 16, 1e-4)}
_PIECE_MODES = 3


def _piece_specs():
    """{run place: ModelSpec}; the target lies below the first elastic mode, the rigid ones are dropped."""
    specs = {}
    for run, (kind, cells, _) in _PIECE_RUNS.items():
        for place, parts in _PIECES.items():
            names = [f'part_{index}' for index in range(len(parts))]
            geometry = [GeometrySpec(name, 'rectangle', {'x0': low * _SLAB_PERIOD, 'x1': high * _SLAB_PERIOD,
                                                         'y0': 0.125 * UM, 'y1': 0.375 * UM})
                        for name, (low, high) in zip(names, parts)]
            material = (MaterialSpec('yz_ln', dispersion=[lithium_niobate_entry(YZ_EULER, plane='sagittal')],
                                     selection=names) if run == 'piezo' else _medium(names))
            specs[f'{run} {place}'] = _cell_spec(
                f'Self-test: 2D Bloch cell with a void ({run}, {place})', (_SLAB_PERIOD, 0.5 * UM), kind,
                _SLAB_PERIOD / cells, {'periodic_x': True, 'bloch_kx': _SLAB_K, 'piezoelectric': run == 'piezo',
                                     'target_frequency': 2e9},
                count=_PIECE_MODES, materials=[material], geometry=geometry)
    return specs


def _check_piece(results_by_name):
    errors, tolerances = {}, {}
    bands = {name: _table_frequencies(results) for name, results in results_by_name.items()}
    for run, (_, _, tolerance) in _PIECE_RUNS.items():
        for place in ('opposite', 'cut'):
            name = f'{run} {place}'
            full = len(bands[f'{run} inside']) == _PIECE_MODES
            errors[name] = _band_error(bands[name], bands[f'{run} inside']) if full else math.inf
            tolerances[name] = tolerance
    return scaled_worst_result(errors, tolerances, bands_Hz=bands)


# ---- solid_bloch_static_2d: a plain periodic cell (every bloch_k 0) in the stationary study, triangles ----
# 1 x 2 um cell, periodic along x, Fixed bottom, free or loaded top; an off-centre disc and a point only shape the
# mesh (P2, h 0.25 um, unstructured). Periodicity forces the mean eps_xx = 0, so the homogeneous cell is in uniaxial
# strain: run load (t_y = -1 MPa on y_hi) u_y = t y / (lambda + 2 mu), F_y of the bottom = t L; run thermal (alpha 1e-5
# /K, temperature_change 100 K, top free) u_y = alpha dT (3 lambda + 2 mu) / (lambda + 2 mu) y = (5 / 3) alpha dT y at
# nu 0.25, no reaction. Both linear in y: exact in P2 (probe float32: tolerance 1e-6 relative; reaction 1e-9). Run free:
# the thermal run without the Fixed bottom, stress_xx = -E alpha dT / (1 - nu) (the blocked eps_xx = eps_zz = 0, sigma_yy
# = 0) everywhere, whatever the gauge pins.
_STATIC_SIZE = (1.0 * UM, 2.0 * UM)
_STATIC_PROBE = (0.9 * UM, 1.7 * UM)
_STATIC_TRACTION = 1e6
_STATIC_ALPHA, _STATIC_RISE = 1e-5, 100.0
_STATIC_TOLERANCE = {'probe': 1e-6, 'reaction': 1e-9}


def _static_spec(run):
    youngs_modulus, poisson_ratio, density = _ISOTROPIC
    properties = _elastic(youngs_modulus, poisson_ratio, rho=density, alpha=_STATIC_ALPHA)
    features = [FeatureSpec('probe', 'solid_probe', ['probe_point'],
                            {'component': 'stress_xx' if run == 'free' else 'u_y'})]
    if run != 'free':
        features.append(FeatureSpec('bottom', 'fixed', ['y_lo']))
    if run == 'load':
        features.append(FeatureSpec('press', 'boundary_load', ['y_hi'], {'t_x': 0.0, 't_y': -_STATIC_TRACTION}))
    else:
        features.append(FeatureSpec('heat', 'temperature_change', ['all'], {'delta_T': _STATIC_RISE}))
    spec = _cell_spec(f'Self-test: 2D plain periodic cell, stationary ({run})', _STATIC_SIZE, TRIANGLE_MESH, 0.25 * UM,
                      {'periodic_x': True}, features,
                      materials=[MaterialSpec('medium', properties=properties, selection=['all'])],
                      geometry=[GeometrySpec('disc', 'circle', {'cx': 0.3 * UM, 'cy': 1.0 * UM, 'r': 0.2 * UM}),
                                GeometrySpec('probe_point', 'point', {'x': _STATIC_PROBE[0], 'y': _STATIC_PROBE[1]})])
    spec.physics[0].features = [feature for feature in spec.physics[0].features if feature.type != 'resonance_table']
    spec.study = StudySpec(type=STATIONARY_STUDY)
    return spec


def _check_static(results_by_name):
    youngs_modulus, poisson_ratio, _ = _ISOTROPIC
    lame_lambda, mu = _lame(youngs_modulus, poisson_ratio)
    modulus = lame_lambda + 2.0 * mu
    expected = {'load': -_STATIC_TRACTION * _STATIC_PROBE[1] / modulus,
                'thermal': _STATIC_ALPHA * _STATIC_RISE * (3.0 * lame_lambda + 2.0 * mu) / modulus * _STATIC_PROBE[1],
                'free': -youngs_modulus * _STATIC_ALPHA * _STATIC_RISE / (1.0 - poisson_ratio)}
    errors, tolerances, details = {}, {}, {}
    for run, results in results_by_name.items():
        value = float(results.result(_SOLID, 'probe')['values'][-1])
        errors[f'{run} probe'] = abs(value / expected[run] - 1.0)
        tolerances[f'{run} probe'] = _STATIC_TOLERANCE['probe']
        if run == 'free':
            details[run] = {'stress_xx': value, 'stress_xx_expected': expected[run]}
            continue
        force_y = float(results.result(_SOLID, 'bottom')['F_y'])
        reference = _STATIC_TRACTION * _STATIC_SIZE[0] if run == 'load' else 0.0
        errors[f'{run} reaction'] = abs(force_y - reference) / (_STATIC_TRACTION * _STATIC_SIZE[0])
        tolerances[f'{run} reaction'] = _STATIC_TOLERANCE['reaction']
        details[run] = {'u_y': value, 'u_y_expected': expected[run], 'F_y': force_y, 'F_y_expected': reference}
    return scaled_worst_result(errors, tolerances, **details)


# ---- solid_bloch_rules_2d: the validation of periodic settings (no run) ----
# A valid cell (triangles, periodic x, k != 0, fixed bottom) and the same cell at k = 0 in a stationary study have no
# error; errors for: the stationary study at k != 0 or on the tensor mesh, the frequency_response study, a support on
# a periodic face, a PML on a periodic face, geometry axisymmetric, geometric_nonlinearity, a free trivial-phase cell
# at target 0; none for stress_stiffening or a free stationary cell, which gets an info; a warning for bloch_ky with periodic_y
# off.
def _rules_base(kind=TRIANGLE_MESH, **settings):
    values = {'periodic_x': True, 'bloch_kx': _SLAB_K, **settings}
    return _cell_spec('Self-test: 2D Bloch validation', (_SLAB_PERIOD, 2.0 * UM), kind, _SLAB_PERIOD / 4.0, values,
                      [FeatureSpec('bottom', 'fixed', ['y_lo'])])


def _check_rules(_):
    from ...model.validate import validate
    cases = {}
    cases['valid'] = (_rules_base(), None, None)
    stationary = _rules_base()
    stationary.study = StudySpec(type=STATIONARY_STUDY)
    cases['stationary_bloch_k'] = (stationary, 'error', 'is not available: turn periodic_* off')
    plain = _rules_base(bloch_kx=0.0)
    plain.study = StudySpec(type=STATIONARY_STUDY)
    cases['stationary_plain_triangles'] = (plain, None, None)
    plain_tensor = _rules_base(TENSOR_MESH, bloch_kx=0.0)
    plain_tensor.study = StudySpec(type=STATIONARY_STUDY)
    cases['stationary_plain_tensor'] = (plain_tensor, 'error', 'is not available: turn periodic_* off')
    response = _rules_base(bloch_kx=0.0)
    response.study = StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': [1e9]})
    cases['frequency_response'] = (response, 'error', 'is not available: turn periodic_* off')
    on_face = _rules_base()
    on_face.physics[0].features.append(FeatureSpec('side', 'roller', ['x_lo']))
    cases['support_on_periodic_face'] = (on_face, 'error', 'periodic face')
    cases['pml_on_periodic_face'] = (_rules_base(pml_x_hi=True, target_frequency=1e9), 'error', 'pml on the periodic')
    cases['axisymmetric'] = (_rules_base(geometry='axisymmetric'), 'error', 'geometry axisymmetric')
    cases['stress_stiffening'] = (_rules_base(stress_stiffening=True), None, None)
    cases['geometric_nonlinearity'] = (_rules_base(geometric_nonlinearity=True), 'error', 'geometric_nonlinearity')
    unheld = _rules_base(bloch_kx=0.0)
    unheld.study = StudySpec(type=STATIONARY_STUDY)
    unheld.physics[0].features = []
    cases['stationary_free'] = (unheld, None, None)
    cases['stationary_free_info'] = (unheld, 'info', 'fixed only up to a shift')
    free = _rules_base(TENSOR_MESH, bloch_kx=0.0)
    free.physics[0].features = [feature for feature in free.physics[0].features if feature.type != 'fixed']
    cases['free_trivial_phase'] = (free, 'error', 'can slide')
    swept = _rules_base(TRIANGLE_MESH, bloch_kx='k_scale * 1e6')
    swept.physics[0].features, swept.parameters = [], [ParameterSpec('k_scale', 1.0, '')]
    swept.study.sweep = SweepSpec('k_scale', [1.0, 0.0], reuse_build=True)
    cases['reused_sweep_to_gamma'] = (swept, 'error', 'sweep value 2 (k_scale = 0): physics solid: with every')
    single = copy.deepcopy(swept)
    single.study.sweep = SweepSpec('k_scale', [1.0, 0.5])
    cases['reuse_suggested'] = (single, 'info', 'with reuse_build the model is built')
    cases['ignored_bloch_ky'] = (_rules_base(bloch_ky=1e6), 'warning', 'bloch_ky')
    errors, details = {}, {}
    for name, (spec, level, text) in cases.items():
        issues = validate(spec)
        found = [issue.message for issue in issues if issue.level == 'error']
        if level is None:
            passed = not found
        else:
            found = [issue.message for issue in issues if issue.level == level and text in issue.message]
            passed = bool(found)
        errors[name] = 0.0 if passed else math.inf
        details[name] = found[:2]
    return scaled_worst_result(errors, {name: 1.0 for name in errors}, **details)


# ---- template 'solid_bloch_band_diagram': a square phononic crystal of holes, bands over k_x ----
BAND_DIAGRAM_LABEL = 'Phononic crystal band diagram (2D)'
BAND_DIAGRAM_DESCRIPTION = (
    'Solid mechanics (2D, plane strain) on a quadratic triangle mesh: one unit cell (a = 1 um) of a square lattice of '
    'circular holes (radius 0.35 a) in silicon, periodic along x and y with bloch_kx = k_fraction pi / a swept over '
    '0-1 (Gamma-X) and bloch_ky 0; an eigenfrequency study per k lists the 8 bands nearest 1 GHz (resonance_table; '
    'the target > 0 drops the two rigid translations at Gamma). The bands per k form the in-plane band diagram; gaps '
    'between them are the phononic band gaps of the lattice.')
_TEMPLATE_PERIOD = 1e-6
_TEMPLATE_RADIUS = 0.35e-6
_TEMPLATE_K_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
_TEMPLATE_TARGET = 1e9
_TEMPLATE_BANDS = 8


def solid_bloch_band_diagram_spec():
    """Template 'solid_bloch_band_diagram': square lattice of holes in silicon, k sweep along x, eigenfrequency study."""
    centre = 0.5 * _TEMPLATE_PERIOD
    settings = {'discretization': 'quadratic', 'periodic_x': True, 'periodic_y': True,
                'bloch_kx': 'k_fraction * pi / a', 'target_frequency': _TEMPLATE_TARGET}
    return ModelSpec(
        title=BAND_DIAGRAM_LABEL,
        parameters=[ParameterSpec('a', _TEMPLATE_PERIOD, 'lattice constant [m]'),
                    ParameterSpec('k_fraction', _TEMPLATE_K_FRACTIONS[-1],
                                  'Bloch kx in units of pi / a (Gamma-X: 0-1)')],
        domain=DomainSpec(size_x=_TEMPLATE_PERIOD, size_y=_TEMPLATE_PERIOD),
        geometry=[GeometrySpec('hole', 'circle', {'cx': centre, 'cy': centre, 'r': _TEMPLATE_RADIUS})],
        materials=[MaterialSpec('silicon', properties={**_elastic(169e9, 0.28, rho=2329.0),
                                                       'mechanical_loss_factor': 0.0}, selection=['all']),
                   MaterialSpec('hole_void', properties={'youngs_modulus': 0.0}, selection=['hole'])],
        physics=[PhysicsSpec(_SOLID, _SOLID_TYPE, settings=settings,
                             features=[FeatureSpec(_TABLE, 'resonance_table')])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.1e-6)],
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': _TEMPLATE_BANDS},
                        sweep=SweepSpec('k_fraction', list(_TEMPLATE_K_FRACTIONS), reuse_build=True)))


# ---- template 'solid_bloch_hexagonal_bands': one primitive cell of a hexagonal crystal, Gamma-M-K-Gamma ----
HEXAGONAL_BANDS_LABEL = 'Hexagonal phononic crystal band diagram (2D)'
HEXAGONAL_BANDS_DESCRIPTION = (
    'Solid mechanics (2D, plane strain) on a quadratic triangle mesh: one primitive cell of a hexagonal lattice '
    '(a = 1 um) of circular holes (radius 0.4 a) in silicon, drawn on the rectangle a x sqrt(3) / 2 a with '
    'periodic_shift = a / 2: no doubled cell, no folded bands. The swept parameter k_path runs along Gamma (0) - M (1) '
    '- K (2) - Gamma (3), with M = (0, 2 pi / (sqrt(3) a)) and K = (2 pi / (3 a), 2 pi / (sqrt(3) a)); an '
    'eigenfrequency study per k lists the 6 bands nearest 1 GHz (resonance_table; the target > 0 drops the two rigid '
    'translations at Gamma). At K the symmetry of the lattice joins bands in pairs (Dirac points).')
_HEXAGONAL_K_PATH = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def solid_bloch_hexagonal_bands_spec():
    """Template 'solid_bloch_hexagonal_bands': hexagonal lattice of holes in silicon, k along Gamma-M-K-Gamma."""
    settings = {'discretization': 'quadratic', 'periodic_x': True, 'periodic_y': True, 'periodic_shift': '0.5 * a',
                'bloch_kx': '2 * pi / (3 * a) * max(0, min(k_path - 1, 3 - k_path))',
                'bloch_ky': '2 * pi / (sqrt(3) * a) * min(k_path, 1, 3 - k_path)',
                'target_frequency': _TEMPLATE_TARGET}
    return ModelSpec(
        title=HEXAGONAL_BANDS_LABEL,
        parameters=[ParameterSpec('a', _TEMPLATE_PERIOD, 'lattice constant [m]'),
                    ParameterSpec('k_path', 2.0, 'Bloch vector: 0 Gamma, 1 M, 2 K, 3 Gamma, straight in between')],
        domain=DomainSpec(size_x='a', size_y='0.5 * sqrt(3) * a'),
        geometry=[GeometrySpec('hole', 'circle', {'cx': '0.5 * a', 'cy': '0.25 * sqrt(3) * a', 'r': '0.4 * a'})],
        materials=[MaterialSpec('silicon', properties={**_elastic(169e9, 0.28, rho=2329.0),
                                                       'mechanical_loss_factor': 0.0}, selection=['all']),
                   MaterialSpec('hole_void', properties={'youngs_modulus': 0.0}, selection=['hole'])],
        physics=[PhysicsSpec(_SOLID, _SOLID_TYPE, settings=settings,
                             features=[FeatureSpec(_TABLE, 'resonance_table')])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.1e-6)],
        study=StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 6},
                        sweep=SweepSpec('k_path', list(_HEXAGONAL_K_PATH), reuse_build=True)))


BLOCH_2D_CASES = (
    SelfTestCase(
        name='solid_bloch_bulk_bands_2d', label='Solid mechanics 2D: Bloch bulk bands (folded sound lines)',
        description=('eigenfrequency study of solid_mechanics on a 1 um square cell, periodic along x and y, bloch_k = '
                     '(0.3, 0.17) pi / a, isotropic (E 100 GPa, nu 0.25, rho 2000), no supports: the 6 lowest bands '
                     'against the folded plane-strain sound lines c_L |k + G| and c_T |k + G|. Runs tensor (Q1, a / '
                     f"32; {_BULK_RUNS['tensor'][2]:g}), triangles (P2, h a / 8; {_BULK_RUNS['triangles'][2]:g}), "
                     'guided (tensor, '
                     'axial_wavenumber 0.4 pi / a: c |(k + G, k_z)|, the transverse line twice), gamma_tensor / '
                     'gamma_triangles (k = 0, target 0.5 c_T / a: the two free translations counted and dropped, the '
                     '4-fold c_T 2 pi / a band), strained / strained_plane_stress (triangles, stress_stiffening: an '
                     'initial stress along x and a cooling, both kept by the cell of fixed size, against rho omega^2 = '
                     'rho c^2 |q|^2 + q . sigma q, q = k + G; strained as the last value of a sweep 0, k / 2, k with '
                     'reuse_build: one build). Pins both periodic identifications (sides, corners), the complex '
                     'Hermitian pencil, the periodic rigid-mode counts and the guided Bloch pencil; the '
                     'column band counts from zero frequency, the free translations included. measured = error = '
                     'the worst deviation in tolerance units, tolerance 1.'),
        specs=lambda: {run: _bulk_spec(run) for run in _BULK_RUNS}, check=_check_bulk),
    SelfTestCase(
        name='solid_bloch_rayleigh_2d', label='Solid mechanics 2D: Rayleigh wave of a periodic slab',
        description=('eigenfrequency study of a periodic half-space slab (period 1 um along x, k = pi / (2 L), free '
                     'top; isotropic E 100 GPa, nu 0.25): tensor (Q1 L / 16, 8 um deep, Fixed bottom) and pml (P2 '
                     'triangles h L / 4, 3 um above an 8-layer elastic PML on y_lo, target at the Rayleigh frequency: '
                     'periodic sides beside a PML ring, the general LU of the complex Bloch reduction of the stretched '
                     'pencil). The lowest mode speed 2 pi f / k against the Rayleigh root c_R = 0.9194 c_T within '
                     f'{_RAYLEIGH_TOLERANCE:g}. The Fixed-bottom slab on P2 triangles is the example '
                     'mechanics/rayleigh_wave_bloch_dispersion (1e-3). measured = error = the worst deviation in '
                     'tolerance units, tolerance 1.'),
        specs=lambda: {run: _slab_spec(run) for run in _SLAB_RUNS}, check=_check_rayleigh),
    SelfTestCase(
        name='solid_bloch_lamb_2d', label='Solid mechanics 2D: Lamb waves of a free plate cell',
        description=('eigenfrequency study of a free 0.5 um plate (isotropic E 100 GPa, nu 0.25), periodic along x '
                     '(period 1 um, k = pi / (2 L)), no supports: the 3 lowest modes (A0, S0, the folded A0) against '
                     'the Rayleigh-Lamb roots at k and k +- 2 pi / L (brentq on an omega scan). Runs triangles (P2 h / '
                     f"4; {_PLATE_RUNS['triangles'][2]:g}) and tensor (Q1 h / 16; {_PLATE_RUNS['tensor'][2]:g}). "
                     'measured = error = the worst deviation in tolerance units, tolerance 1.'),
        specs=lambda: {run: _plate_spec(run) for run in _PLATE_RUNS}, check=_check_lamb),
    SelfTestCase(
        name='solid_bloch_ln_saw_2d', label='Solid mechanics 2D: YZ lithium niobate SAW on a periodic cell',
        description=('eigenfrequency study, piezoelectric, rectangular cells (Q1, L / 16): YZ lithium niobate (crystal '
                     'entry euler 0, 90, 90, plane sagittal), period L = 1 um along x at k = pi / (2 L), 8 um deep '
                     'with a Fixed bottom, no ground electrode (k != 0). free: 3 um of void (vacuum dielectric) above '
                     'the surface; metallised: an Electrode at 0 V on y_hi. The lowest mode speed against the '
                     'literature YZ LN SAW speeds 3488 / 3404 m/s within '
                     f'{_SAW_TOLERANCE:g} (sanity check of the transcribed crystal data and the coupled Bloch pencil: '
                     'u and phi share the phase; K^2 in the details); grating: a shorted strip electrode_domain '
                     '(metallisation 0.5) at the zone edge k = pi / p, its two stopband edges inside [0.98 v_metal, '
                     '1.02 v_free] with a relative gap in (0.1 %, 5 %). measured = error = the worst deviation in '
                     'tolerance units, tolerance 1.'),
        specs=lambda: {run: _saw_spec(run) for run in _SAW_RUNS}, check=_check_saw),
    SelfTestCase(
        name='solid_bloch_loose_piece_2d', label='Solid mechanics 2D: a Bloch cell with voids',
        description=('eigenfrequency study of a 1 x 0.5 um cell, periodic along x at k = pi / (2 a), with a 0.5 x 0.25 '
                     'um block in a void: free inside, touching x_lo opposite the void, or cut in two by the periodic '
                     f'sides, it has the same {_PIECE_MODES} frequencies: rectangular cells elastic and piezoelectric '
                     f"(relative {_PIECE_RUNS['tensor'][2]:g}), triangles ({_PIECE_RUNS['triangles'][2]:g}, other "
                     'meshes). measured = error = the worst deviation in tolerance units, tolerance 1.'),
        specs=_piece_specs, check=_check_piece),
    SelfTestCase(
        name='solid_bloch_static_2d', label='Solid mechanics 2D: plain periodic cell, stationary (triangles)',
        description=('stationary study of solid_mechanics on P2 triangles (h 0.25 um, an off-centre disc and a point '
                     'shape the mesh), a 1 x 2 um cell periodic along x with every bloch_k 0 (the reduced K_r = P^T K '
                     'P), Fixed bottom; isotropic E 100 GPa, nu 0.25. Run load (t_y = -1 MPa on top): u_y = t y / '
                     '(lambda + 2 mu) at the probe and the bottom reaction F_y = t L; run thermal (alpha 1e-5 /K, '
                     'temperature_change 100 K, free top): u_y = alpha dT (3 lambda + 2 mu) / (lambda + 2 mu) y, no '
                     'reaction; run free (thermal without any support): stress_xx = -E alpha dT / (1 - nu). '
                     'Periodicity forces the mean eps_xx = 0 (free x sides would bulge), and both fields are '
                     f"linear: exact in P2 (probe {_STATIC_TOLERANCE['probe']:g} relative, float32 sample; reaction "
                     f"{_STATIC_TOLERANCE['reaction']:g} of t L). measured = error = the worst deviation in tolerance "
                     'units, tolerance 1.'),
        specs=lambda: {run: _static_spec(run) for run in ('load', 'thermal', 'free')}, check=_check_static),
    SelfTestCase(
        name='solid_bloch_rules_2d', label='Solid mechanics 2D: validation of periodic cells',
        description=('model.validate only (no run): a valid periodic cell (triangles, periodic x, k != 0, Fixed bottom) '
                     'and the k = 0 cell in a stationary study have no error; errors for the stationary study at k != 0 '
                     'or on the rectangular-cell mesh, the frequency_response study, a support on a periodic face, a '
                     'PML on a periodic face, geometry axisymmetric, geometric_nonlinearity and a free cell at '
                     'bloch_k 0 with target 0; no error for stress_stiffening or a stationary cell without supports (an '
                     'info); an error for a reused sweep that reaches k = 0 with target 0, an info that suggests '
                     'reuse_build; a warning for bloch_ky with periodic_y off. error = failed items, tolerance 1.'),
        specs=dict, check=_check_rules),
)
