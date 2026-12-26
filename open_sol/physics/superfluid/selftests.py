"""Self-tests of the superfluid film types against closed forms: standing waves of a strip with surface tension, Bessel
modes of a disk (plane and outline), waves around a sphere, a damped driven strip, films above a bath and of shared or
separate volume, refusals; plus the two templates."""
# Closed forms (eta_n = no flux: waves of wavenumber k with lap eta = -k^2 eta): omega^2 = r d k^2 (f + sigma k^2 / rho),
# f = 3 alpha / d^4, r = rho_s / rho; m_eff = rho int |eta|^2 dA / (r d k^2) for a largest |eta| of 1. The liquid is typed
# (helium_properties 'typed') and the coefficient given in the film feature, so no table and no float32 enters.
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import HBAR, TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

_PHYSICS, _TABLE = 'film', 'modes'
_FLAT, _OUTLINE = 'superfluid_film', 'superfluid_film_axisymmetric'
_RHO, _SIGMA, _FRACTION, _ALPHA, _THICKNESS, _GRAVITY = 145.0, 3.5e-4, 0.9, 2.6e-24, 10e-9, 9.80665
_TYPED = {'helium_properties': 'typed', 'helium_density': _RHO, 'helium_surface_tension': _SIGMA,
          'superfluid_fraction': _FRACTION, 'temperature': 0.5, 'gravity': 0.0, 'mean_thickness': _THICKNESS}


def _omega(wavenumber, thickness=_THICKNESS):
    """Closed form of the header [rad/s]."""
    k_squared = np.asarray(wavenumber, dtype=np.float64) ** 2
    return np.sqrt(_FRACTION * thickness * k_squared * (3.0 * _ALPHA / thickness ** 4 + _SIGMA * k_squared / _RHO))


def _sphere_omega(degree, radius, thickness=_THICKNESS):
    """[rad/s] of the waves P_l on a coated sphere: the closed form with k^2 = l (l + 1) / R^2 and the curvature energy of the
    liquid, sigma k^2 -> sigma (k^2 - 2 / (R + h)^2), i.e. sigma (l - 1) (l + 2) / R^2 for a thin film."""
    k_squared = np.asarray(degree) * (np.asarray(degree) + 1.0) / radius ** 2
    bend = 2.0 * _SIGMA / (_RHO * (radius + thickness) ** 2)
    return np.sqrt(_omega(np.sqrt(k_squared), thickness) ** 2 - _FRACTION * thickness * k_squared * bend)


def _mass(wavenumber, square_integral):
    """m_eff of the header; square_integral = int |eta|^2 dA [m^2]."""
    return _RHO * square_integral / (_FRACTION * _THICKNESS * wavenumber ** 2)


def _triangles(dx):
    return MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=dx)


def _film(*selection, **params):
    return FeatureSpec('coating', 'film', list(selection), {'alpha_vdw': _ALPHA, **params})


def _column(results, name, feature=_TABLE):
    """Values of one column of a table result."""
    table = results.result(_PHYSICS, feature)
    return np.array([float(row[table['columns'].index(name)]) for row in table['rows']])


def _spec(title, domain, mesh, physics_type, settings, features, study, geometry=(), materials=()):
    return ModelSpec(
        title=f'Self-test: {title}', domain=domain, geometry=list(geometry), materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, physics_type, settings={**_TYPED, **settings}, features=list(features))],
        meshes=[mesh], solver_defaults=cpu_defaults(), study=study)


def _modes_study(count):
    return StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': count})


def _add_equipartition(checks, name, results, tolerance=1e-7):
    checks.add_error(f'{name}_equipartition', float(_column(results, 'equipartition_error').max()), tolerance)


# ---- superfluid_film_strip: a 1D strip of length L, both ends free: k_n = n pi / L, int cos^2 = L / 2. 40 P2 cells:
# relative eigenvalue error (k h)^4 / 720 = 1.4e-5 at n = 4 (twice that where surface tension rules)
_STRIP_CELLS, _STRIP_MODES = 40, 4
_STRIP_LENGTHS = {'long': 10e-6, 'capillary': 1e-6}      # sigma k^2 / rho against f: 5e-3 and 0.5 at n = 4 / n = 4
_STRIP_TOLERANCE = 5e-5
_UNEVEN = f"{_ALPHA:g}*(1 + x/{_STRIP_LENGTHS['long']:g})"       # a coefficient that doubles along the strip


def _strip_wavenumbers(length):
    return np.arange(1, _STRIP_MODES + 1) * math.pi / length


def _strip_spec(length, count, target=0.0, coating=None, materials=()):
    return _spec('waves of a strip (1D)', DomainSpec(size_x=length, size_y=None),
                 MeshSpec(mode='uniform', dx=length / _STRIP_CELLS), _FLAT, {'target_frequency': target},
                 [coating or _film('all'), FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('rest', 'film_table')],
                 _modes_study(count), materials=materials)


def _strip_specs():
    second = float(_omega(_strip_wavenumbers(_STRIP_LENGTHS['long']))[1]) / (2.0 * math.pi)
    return {**{name: _strip_spec(length, _STRIP_MODES) for name, length in _STRIP_LENGTHS.items()},
            'target': _strip_spec(_STRIP_LENGTHS['long'], 1, second),
            'uneven_typed': _strip_spec(_STRIP_LENGTHS['long'], 1, coating=_film('all', alpha_vdw=_UNEVEN)),
            'uneven_material': _strip_spec(
                _STRIP_LENGTHS['long'], 1, coating=_film('all', alpha_vdw=None),
                materials=[MaterialSpec('wall', properties={'alpha_vdw': _UNEVEN}, selection=['all'])])}


def _check_strip(results_by_name):
    checks = SubChecks()
    for name, length in _STRIP_LENGTHS.items():
        results, k = results_by_name[name], _strip_wavenumbers(length)
        expected = _omega(k) / (2.0 * math.pi)
        found = np.sort(_column(results, 'frequency'))
        checks.add(f'{name}_count', len(found) == _STRIP_MODES, len(found))
        if len(found) == _STRIP_MODES:
            order = np.argsort(_column(results, 'frequency'))
            masses, moved = _mass(k, 0.5 * length), _column(results, 'zero_point_thickness')[order]
            checks.add_error(f'{name}_frequency', float(np.abs(found / expected - 1.0).max()), _STRIP_TOLERANCE,
                             found=found.tolist(), expected=expected.tolist())
            checks.add_error(f'{name}_effective_mass',
                             float(np.abs(_column(results, 'effective_mass')[order] / masses - 1.0).max()), 1e-3)
            zero_point = np.sqrt(HBAR / (2.0 * masses * _omega(k)))
            checks.add_error(f'{name}_zero_point_thickness', float(np.abs(moved / zero_point - 1.0).max()), 1e-3)
        _add_equipartition(checks, name, results)
        checks.add_relative(f'{name}_volume', _column(results, 'volume', 'rest')[0], _THICKNESS * length, 1e-6)
    second = float(_omega(_strip_wavenumbers(_STRIP_LENGTHS['long']))[1]) / (2.0 * math.pi)
    checks.add_relative('target_mode_2', _column(results_by_name['target'], 'frequency')[0], second, _STRIP_TOLERANCE)
    typed, material = (np.concatenate([_column(results_by_name[f'uneven_{given}'], 'frequency'), *(
        _column(results_by_name[f'uneven_{given}'], name, 'rest') for name in ('thickness_min', 'thickness_max'))])
        for given in ('typed', 'material'))
    checks.add('coefficient_typed_as_expression', np.array_equal(typed, material) and typed[2] > 1.1 * typed[1],
               {'film feature': typed.tolist(), 'material': material.tolist()})
    return checks.result()


# ---- superfluid_film_disk: disk of radius R with a free rim, eta = J_m(x r / R) cos(m phi), J_m'(x) = 0; lap eta = -k^2
# eta also holds the surface tension term exactly. int_0^R J_m^2 r dr = R^2 / 2 (1 - m^2 / x^2) J_m(x)^2; the largest
# value lies on the rim (m >= 1) or at the centre (m = 0; the centre point puts a mesh node there). The largest dof of a
# rim wave misses the crest by up to a quarter of an element: below 1e-3 in the mass.
_RADIUS = 20e-6
_ZEROS = ((1, 1.8411837813), (1, 1.8411837813), (2, 3.0542369282), (2, 3.0542369282), (0, 3.8317059702),
          (3, 4.2011889412), (3, 4.2011889412))    # zeros of J_m', the lowest seven
_J0_AT_ZERO = -0.4027593957                              # J_0(3.8317...)
_DISK_TOLERANCE = 2e-4


def _disk_square_integral(order, zero, travelling=False):
    """int |eta|^2 dA of a largest value 1."""
    if order == 0:
        return math.pi * _RADIUS ** 2 * _J0_AT_ZERO ** 2
    return math.pi * _RADIUS ** 2 * (1.0 if travelling else 0.5) * (1.0 - (order / zero) ** 2)


def _disk_spec(count, centres=(1.1,), side=(2.2, 2.2)):
    """Disks at x = centre x R; side in R."""
    middle = 0.5 * side[1] * _RADIUS
    geometry = [entry for number, centre in enumerate(centres, 1) for entry in (
        GeometrySpec(f'disk_{number}', 'circle', {'cx': centre * _RADIUS, 'cy': middle, 'r': _RADIUS}),
        GeometrySpec(f'centre_{number}', 'point', {'x': centre * _RADIUS, 'y': middle}))]
    names = [f'disk_{number}' for number in range(1, len(centres) + 1)]
    return _spec('waves of a film on a disk', DomainSpec(size_x=side[0] * _RADIUS, size_y=side[1] * _RADIUS),
                 _triangles(_RADIUS / 12.0), _FLAT, {},
                 [_film(*names), FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('rest', 'film_table')],
                 _modes_study(count), geometry)


def _disk_specs():
    return {'one': _disk_spec(len(_ZEROS)), 'two': _disk_spec(4, centres=(1.1, 3.3), side=(4.4, 2.2))}


def _check_disk(results_by_name):
    checks, one, two = SubChecks(), results_by_name['one'], results_by_name['two']
    orders, zeros = np.array([order for order, _ in _ZEROS]), np.array([zero for _, zero in _ZEROS])
    expected = _omega(zeros / _RADIUS) / (2.0 * math.pi)
    order = np.argsort(_column(one, 'frequency'))
    found = _column(one, 'frequency')[order]
    checks.add('count', len(found) == len(_ZEROS), len(found))
    if len(found) == len(_ZEROS):
        checks.add_error('frequency', float(np.abs(found / expected - 1.0).max()), _DISK_TOLERANCE,
                         found=found.tolist(), expected=expected.tolist())
        masses = _column(one, 'effective_mass')[order]
        for index in (0, 1, 2, 3, 4):
            wanted = _mass(zeros[index] / _RADIUS, _disk_square_integral(int(orders[index]), zeros[index]))
            checks.add_relative(f'effective_mass_{index + 1}', masses[index], wanted, 5e-3)
    _add_equipartition(checks, 'one', one)
    pair = np.sort(_column(two, 'frequency'))
    checks.add('two_count', len(pair) == 4, len(pair))
    checks.add_error('two_disks', float(np.abs(pair / expected[0] - 1.0).max()), _DISK_TOLERANCE, found=pair.tolist())
    checks.add('two_parts', len(_column(two, 'part', 'rest')) == 2)
    return checks.result()


# ---- superfluid_film_outline_disk: the same film on the top face of a drawn disk (r, z), order m = 0, 1, 2: the lowest
# wave of each order, whose travelling-wave mass is twice that of the standing wave cos(m phi)
_OUTLINE_ZEROS = {0: 3.8317059702, 1: 1.8411837813, 2: 3.0542369282}


def _outline_disk_spec(order):
    return _spec('waves of a film on the top of a disk (r, z)', DomainSpec(size_x=1.4 * _RADIUS, size_y=0.6 * _RADIUS),
                 _triangles(_RADIUS / 20.0), _OUTLINE, {'azimuthal_order': order},
                 [_film('disk', coat_top=True, coat_side=False, coat_underside=False),
                  FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('along', 'film_profile')],
                 _modes_study(1),
                 [GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': 0.2 * _RADIUS, 'x1': _RADIUS,
                                                     'y1': 0.3 * _RADIUS})])


def _outline_disk_specs():
    return {f'm{order}': _outline_disk_spec(order) for order in _OUTLINE_ZEROS}


def _check_outline_disk(results_by_name):
    checks = SubChecks()
    for order, zero in _OUTLINE_ZEROS.items():
        results, k = results_by_name[f'm{order}'], zero / _RADIUS
        checks.add_relative(f'm{order}_frequency', _column(results, 'frequency')[0],
                            float(_omega(k)) / (2.0 * math.pi), 2e-5)
        checks.add_relative(f'm{order}_effective_mass', _column(results, 'effective_mass')[0],
                            _mass(k, _disk_square_integral(order, zero, travelling=True)), 1e-3)
        _add_equipartition(checks, f'm{order}', results)
        profile = results.result(_PHYSICS, 'along')
        checks.add_relative(f'm{order}_arc_length', np.ptp(profile['x']), _RADIUS, 1e-6)
    return checks.result()


# ---- superfluid_film_sphere: a sphere coated all over (half circle about the axis, curved edges, both poles): eta =
# P_l^m, k^2 = l (l + 1) / R^2, l >= max(m, 1), surface tension term sigma (l - 1) (l + 2) / R^2 (_sphere_omega)
# A ring hole painted as air inside it: its wall is a film part of its own with faster waves (m = 1: k > 1 / r_outer = 5 / R)
_SPHERE_RADIUS, _SPHERE_DEGREES = 5e-6, (1, 2, 3)
_HOLE_INNER, _HOLE_OUTER, _HOLE_HEIGHT = 0.05 * _SPHERE_RADIUS, 0.2 * _SPHERE_RADIUS, 0.15 * _SPHERE_RADIUS


def _sphere_spec(order):
    side = 1.4 * _SPHERE_RADIUS
    return _spec('waves around a sphere (r, z)', DomainSpec(size_x=side, size_y=2.0 * side),
                 _triangles(_SPHERE_RADIUS / 10.0), _OUTLINE, {'azimuthal_order': order},
                 [_film('sphere'), FeatureSpec(_TABLE, 'resonance_table'), FeatureSpec('rest', 'film_table')],
                 _modes_study(len(_SPHERE_DEGREES)),
                 [GeometrySpec('sphere', 'circle', {'cx': 0.0, 'cy': side, 'r': _SPHERE_RADIUS}),
                  GeometrySpec('hole', 'rectangle', {'x0': _HOLE_INNER, 'y0': side, 'x1': _HOLE_OUTER,
                                                     'y1': side + _HOLE_HEIGHT})],
                 [MaterialSpec('air', library='air', selection=['hole'])])


def _sphere_specs():
    return {'m0': _sphere_spec(0), 'm1': _sphere_spec(1)}


def _check_sphere(results_by_name):
    checks = SubChecks()
    expected = _sphere_omega(np.array(_SPHERE_DEGREES), _SPHERE_RADIUS) / (2.0 * math.pi)
    for name, results in results_by_name.items():
        found = np.sort(_column(results, 'frequency'))
        checks.add(f'{name}_count', len(found) == len(expected), len(found))
        if len(found) == len(expected):
            checks.add_error(f'{name}_frequency', float(np.abs(found / expected - 1.0).max()), 2e-4,
                             found=found.tolist(), expected=expected.tolist())
        areas = np.sort(_column(results, 'area', 'rest'))
        checks.add(f'{name}_parts', len(areas) == 2, len(areas))
        checks.add_relative(f'{name}_area', areas[-1], 4.0 * math.pi * _SPHERE_RADIUS ** 2, 1e-4)
        checks.add_relative(f'{name}_hole_wall', areas[0], 2.0 * math.pi * (_HOLE_INNER + _HOLE_OUTER)
                            * (_HOLE_OUTER - _HOLE_INNER + _HOLE_HEIGHT), 1e-9)
        _add_equipartition(checks, name, results)
    return checks.result()


# ---- superfluid_film_driven: the strip under a pressure p cos(k_1 x) with damping Gamma: only wave 1 answers,
#   eta = -(p / (rho f + sigma k^2)) omega_1^2 / (omega_1^2 - omega^2 + j omega Gamma) cos(k_1 x),
# and its resonance is omega = sqrt(omega_1^2 - Gamma^2 / 4) + j Gamma / 2
_DRIVEN_LENGTH, _DRIVEN_PRESSURE, _DRIVEN_Q = _STRIP_LENGTHS['long'], 1e-3, 50.0
_DRIVEN_SHIFTS = (0.5, 0.97, 0.99, 1.0, 1.01, 1.03, 1.5)


def _driven_numbers():
    k = math.pi / _DRIVEN_LENGTH
    omega = float(_omega(k))
    return k, omega, omega / _DRIVEN_Q


def _driven_specs():
    k, omega, rate = _driven_numbers()
    first = omega / (2.0 * math.pi)
    domain, mesh = DomainSpec(size_x=_DRIVEN_LENGTH, size_y=None), MeshSpec(mode='uniform',
                                                                            dx=_DRIVEN_LENGTH / _STRIP_CELLS)
    common = [_film('all'), FeatureSpec('friction', 'linear_damping', [], {'rate': rate})]
    drive = FeatureSpec('push', 'pressure_drive', ['all'], {'pressure': f'{_DRIVEN_PRESSURE!r} * cos({k!r} * x)'})
    return {'response': _spec('damped driven strip', domain, mesh, _FLAT, {},
                              [*common, drive, FeatureSpec('probe', 'film_probe', ['quarter'])],
                              StudySpec(type=FREQUENCY_RESPONSE_STUDY,
                                        settings={'frequencies': [first * shift for shift in _DRIVEN_SHIFTS]}),
                              [GeometrySpec('quarter', 'point', {'x': 0.25 * _DRIVEN_LENGTH, 'y': 0.0})]),
            'modes': _spec('damped strip', domain, mesh, _FLAT, {'target_frequency': first},
                           [*common, FeatureSpec(_TABLE, 'resonance_table')], _modes_study(1))}


def _check_driven(results_by_name):
    checks, (k, omega_1, rate) = SubChecks(), _driven_numbers()
    result = results_by_name['response'].result(_PHYSICS, 'probe')
    found = np.asarray(result['series']['eta_re']) + 1j * np.asarray(result['series']['eta_im'])
    omega = 2.0 * math.pi * np.asarray(result['x'], dtype=np.float64)
    stiffness = _RHO * 3.0 * _ALPHA / _THICKNESS ** 4 + _SIGMA * k ** 2
    expected = (-_DRIVEN_PRESSURE / stiffness * omega_1 ** 2 / (omega_1 ** 2 - omega ** 2 + 1j * omega * rate)
                * math.cos(0.25 * math.pi))
    checks.add('points', len(found) == len(_DRIVEN_SHIFTS), len(found))
    checks.add_error('response', float(np.abs(found - expected).max() / np.abs(expected).max()), 1e-4)
    real = math.sqrt(omega_1 ** 2 - 0.25 * rate ** 2)
    modes = results_by_name['modes']
    checks.add_relative('frequency', _column(modes, 'frequency')[0], real / (2.0 * math.pi), 1e-6)
    checks.add_relative('q_factor', _column(modes, 'q_factor')[0], real / rate, 1e-5)
    return checks.result()


# ---- superfluid_film_bath: a film on a wall above a bath without surface tension, h = (alpha / (g (H + x)))^(1/3) at
# every height
_WALL, _WALL_HEIGHT = 10e-3, 10e-3


def _bath_specs():
    settings = {'filling': 'reservoir_height', 'reservoir_height': _WALL_HEIGHT, 'gravity': _GRAVITY,
                'up_direction': 'x', 'surface_tension': False}
    return {'wall': _spec('film on a wall above a bath', DomainSpec(size_x=_WALL, size_y=None),
                          MeshSpec(mode='uniform', dx=_WALL / 50), _FLAT, settings,
                          [_film('all'), FeatureSpec('along', 'film_profile')], StudySpec(type=STATIONARY_STUDY))}


def _check_bath(results_by_name):
    checks = SubChecks()
    series = results_by_name['wall'].result(_PHYSICS, 'along')['series']
    expected = np.cbrt(_ALPHA / (_GRAVITY * (_WALL_HEIGHT + np.asarray(series['x']))))
    checks.add_error('thickness', float(np.abs(np.asarray(series['thickness']) / expected - 1.0).max()), 1e-5)
    return checks.result()


def _add_step_waves(checks):
    """Waves of a uniform film on two halves of 1 um with coefficients alpha and alpha / 10, searched from 0 Hz and from
    a frequency > 0. Closed form, x from the free end of a half: phi^ = a cos(k x) + b cosh(q x), k^2 and -q^2 the roots
    K of sigma K^2 + rho f K = (rho omega)^2 / (rho_s d); phi^ and its first three derivatives (flux, eta ~ phi^'', eta')
    continuous."""
    from scipy.optimize import brentq
    from .laws import VanDerWaals
    from .linear import film_about
    from .modes import solve_film_modes
    from .space_curve import line_film_space
    half, cells, count = 1e-6, 40, 3
    space = line_film_space(np.linspace(0.0, 2.0 * half, cells + 1))
    law = VanDerWaals(np.where(space.points[..., 0] < half, _ALPHA, 0.1 * _ALPHA))
    film = film_about(space, _THICKNESS, law, density=_RHO, superfluid_density=_FRACTION * _RHO, surface_tension=_SIGMA)
    stiffness = 3.0 * _RHO / _THICKNESS ** 4 * _ALPHA * np.array([1.0, 0.1])

    def mismatch(omega):
        columns = []
        for force, side in zip(stiffness, (1.0, -1.0)):
            root = math.sqrt(force ** 2 + 4.0 * _SIGMA * _RHO * omega ** 2 / (_FRACTION * _THICKNESS))
            k = math.sqrt(2.0 * _RHO * omega ** 2 / (_FRACTION * _THICKNESS) / (force + root))
            q = math.sqrt((force + root) / (2.0 * _SIGMA))
            c, s, t = math.cos(k * half), math.sin(k * half), math.tanh(q * half)
            columns += [[c, -side * k * half * s, -(k * half) ** 2 * c, side * (k * half) ** 3 * s],
                        [1.0, side * q * half * t, (q * half) ** 2, side * (q * half) ** 3 * t]]
        return float(np.linalg.det(np.array(columns)))
    low, high = _omega(np.array([0.1, count + 1.0]) * math.pi / (2.0 * half))
    grid = np.linspace(low * math.sqrt(0.1), high, 400)
    signs = np.sign([mismatch(omega) for omega in grid])
    expected = [brentq(mismatch, grid[i], grid[i + 1], rtol=1e-12)
                for i in np.flatnonzero(signs[1:] != signs[:-1])[:count]]
    found = solve_film_modes(film, 0.0, count).modes
    omegas = np.array([mode.omega.real for mode in found])
    above = np.array([mode.omega.real for mode in solve_film_modes(film, 0.25 * omegas[0] / math.pi, count).modes])
    # quadratic elements: relative error (q h)^4 / 720 of omega^2 for the shortest length 1 / q of the solution
    tolerance = (2.0 * half / cells) ** 4 * (stiffness[0] / _SIGMA) ** 2 / 1440.0
    checks.add_error('step_waves', float(np.abs(omegas / expected - 1.0).max()), tolerance)
    checks.add_error('step_waves_target', float(np.abs(omegas / above - 1.0).max()), 1e-10)
    checks.add_error('step_waves_residual', max(mode.residual for mode in found), 1e-10)


# ---- superfluid_film_static_parts (no runs): two separate line films of lengths 2 and 1 um with coefficients alpha and
# alpha / 2. A shared volume V settles at one chemical potential, h_i ~ alpha_i^(1/3); separate volumes stay put. A step
# of the coefficient inside one film keeps the volume and approaches the same ratio far from it.
# Waves across a step: _add_step_waves.
def _check_static_parts(results_by_name):
    from .laws import VanDerWaals
    from .linear import film_about
    from .modes import solve_film_modes
    from .solver import SuperfluidFilmBase
    from .space_curve import line_film_space
    from .static_profile import solve_static_profile
    checks = SubChecks()
    edges = np.linspace(0.0, 4e-6, 41)
    middles = 0.5 * (edges[1:] + edges[:-1])
    space = line_film_space(edges, (middles < 2e-6) | (middles > 3e-6))
    alpha = np.where(middles[space.element_entities] < 2e-6, _ALPHA, 0.5 * _ALPHA)
    law, lengths = VanDerWaals(alpha[:, None]), np.array([2e-6, 1e-6])
    parts = np.array([space.component_of_element[0], space.component_of_element[-1]])
    volume = _THICKNESS * lengths.sum()
    roots = np.cbrt([_ALPHA, 0.5 * _ALPHA])
    shared = solve_static_profile(space, law, _RHO, _SIGMA, volume=volume)
    checks.add_error('shared_thickness', float(np.abs(shared.volume[parts] / lengths
                                                      / (volume * roots / (roots * lengths).sum()) - 1.0).max()), 1e-9)
    checks.add_relative('shared_volume', shared.volume.sum(), volume, 1e-9)
    checks.add_error('shared_chemical_potential', abs(shared.chemical_potential[0] / shared.chemical_potential[1] - 1.0),
                     1e-9)
    own = np.empty(2)
    own[parts] = lengths * np.array([8e-9, 12e-9])
    separate = solve_static_profile(space, law, _RHO, _SIGMA, volume=own)
    checks.add_error('separate_volume', float(np.abs(separate.volume / own - 1.0).max()), 1e-9)
    checks.add_error('separate_chemical_potential',
                     float(np.abs(separate.chemical_potential[parts] / (-np.array([_ALPHA, 0.5 * _ALPHA])
                                                                        / np.array([8e-9, 12e-9]) ** 3) - 1.0).max()),
                     1e-9)

    joined = line_film_space(edges)
    law = VanDerWaals(np.where(middles < 2e-6, _ALPHA, 0.5 * _ALPHA)[:, None])
    step = solve_static_profile(joined, law, _RHO, _SIGMA, volume=_THICKNESS * 4e-6)
    ends = step.thickness[np.array([0, 40])]             # the nodes come first in dof_entities
    checks.add_relative('step_volume', step.volume.sum(), _THICKNESS * 4e-6, 1e-9)
    checks.add_relative('step_ratio', ends[0] / ends[1], 2.0 ** (1.0 / 3.0), 1e-6)
    beside = SuperfluidFilmBase._at_steps(SimpleNamespace(static_space=joined), law.alpha[:, 0])     # for its warning
    checks.add('elements_at_step', np.flatnonzero(beside).tolist() == [19, 20], np.flatnonzero(beside).tolist())

    def film_on(cells):
        small = line_film_space(np.linspace(0.0, 1e-6, cells + 1))
        return film_about(small, _THICKNESS, VanDerWaals(_ALPHA), density=_RHO, superfluid_density=_FRACTION * _RHO,
                          surface_tension=_SIGMA)
    _add_step_waves(checks)
    checks.add('few_modes', len(solve_film_modes(film_on(2), 0.0, 6).modes) < 6)
    film = film_on(20)
    modes = solve_film_modes(film, 0.0, 3).modes
    weights = film.space.load(1.0)
    checks.add_error('wave_volume', max(abs(weights @ mode.eta) / (np.abs(weights) @ np.abs(mode.eta))
                                        for mode in modes), 1e-7)

    def damped_from_zero():
        damped = film_on(20)
        damped.add_rate_term('phi', 'phi', -1.0 * damped.inertia)
        solve_film_modes(damped, 0.0, 1)
    checks.add_raises('damped_target_zero', damped_from_zero)
    checks.add_raises('complex_potential', lambda: solve_static_profile(
        joined, law, _RHO, _SIGMA, 1j, volume=_THICKNESS * 4e-6))
    return checks.result()


SUPERFLUID_FILM_CASES = (
    SelfTestCase(
        'superfluid_film_strip', 'Superfluid film: waves of a strip (1D)',
        f'Free strips of 10 and 1 um under 10 nm of helium, {_STRIP_CELLS} quadratic cells: the {_STRIP_MODES} lowest '
        'waves against omega^2 = r d k^2 (3 alpha / d^4 + sigma k^2 / rho), k = n pi / L (at 1 um surface tension counts), '
        f'to {_STRIP_TOLERANCE:g}; effective mass, zero-point thickness, equal kinetic and surface energy, held volume, '
        'no wave at 0 Hz; a search at the second wave; and a van der Waals coefficient that grows along the strip gives '
        'the same film typed in the film feature as in the material.',
        _strip_specs, _check_strip),
    SelfTestCase(
        'superfluid_film_disk', 'Superfluid film: Bessel waves of a disk (plane)',
        f"A free disk of 20 um radius on quadratic triangles: the {len(_ZEROS)} lowest waves J_m(x r / R) cos(m phi), "
        f"J_m'(x) = 0, to {_DISK_TOLERANCE:g} with both waves of every m >= 1 found, effective masses to 0.5 % (the "
        'largest mesh point misses the crest); two equal separate disks: the lowest frequency four times.',
        _disk_specs, _check_disk),
    SelfTestCase(
        'superfluid_film_outline_disk', 'Superfluid film: the disk as an outline (r, z)',
        'The film on the top face of a drawn disk at azimuthal order 0, 1, 2: lowest frequency against the Bessel zeros to '
        '2e-5 and the effective mass of the travelling wave (twice the standing one) to 1e-3.',
        _outline_disk_specs, _check_outline_disk),
    SelfTestCase(
        'superfluid_film_sphere', 'Superfluid film: waves around a sphere (r, z)',
        'A sphere of 5 um radius coated all over, orders 0 and 1: k^2 = l (l + 1) / R^2 for l = 1, 2, 3 to 2e-4 (curved '
        'edges, both poles, curvature energy of the liquid), the coated area 4 pi R^2 to 1e-4, and the coated wall of a hole '
        'inside it.',
        _sphere_specs, _check_sphere),
    SelfTestCase(
        'superfluid_film_driven', 'Superfluid film: damped strip driven by a pressure (1D)',
        f'A pressure p cos(pi x / L) with a damping rate omega_1 / {_DRIVEN_Q:g} at {len(_DRIVEN_SHIFTS)} frequencies from '
        '0.5 to 1.5 f_1: complex thickness change at a point against the closed form to 1e-4 of the peak; the damped '
        'resonance sqrt(omega_1^2 - Gamma^2 / 4) and its Q.',
        _driven_specs, _check_driven),
    SelfTestCase(
        'superfluid_film_bath', 'Superfluid film: film on a wall above a bath (1D)',
        'h = (alpha / (g (H + x)))^(1/3) on 10 mm of wall that starts 10 mm above the liquid, without surface tension, to '
        '1e-5 at every node.',
        _bath_specs, _check_bath),
    SelfTestCase(
        'superfluid_film_static_parts', 'Superfluid film: volumes of separate parts, steps and refusals',
        'Two unequal parts with different coefficients: one shared volume gives one chemical potential and h ~ '
        'alpha^(1/3), separate volumes stay separate (1e-9); a step of the coefficient keeps the volume and reaches '
        '2^(1/3) at the ends; waves across a tenfold step of the coefficient against the matched closed form, the same '
        '(1e-10) searched from 0 Hz as from above; waves keep the volume; fewer waves than asked for on a tiny mesh; a '
        'damped search at 0 Hz and a complex potential are refused.',
        no_runs, _check_static_parts),
)


# ---- templates ----
_PLANE_LABEL = 'Third sound on a silica disk'
_PLANE_DESCRIPTION = (
    'A 10 nm film of superfluid helium at 0.5 K on the top of a silica disk of 20 um radius, seen from above, with a free '
    'rim: the seven lowest third-sound waves on quadratic triangles (Bessel functions, the lowest with one crest around '
    'the disk), with their effective masses and zero-point thickness.')
_OUTLINE_LABEL = 'Helium film around a silica disk resonator'
_OUTLINE_DESCRIPTION = (
    'A silica disk (20 um radius, 2 um thick) on a silicon post, drawn as its (r, z) cross-section and coated all around '
    'with 10 nm of superfluid helium at 0.5 K: the four lowest ring waves (azimuthal order 0) that run over the top, the '
    'rim and the underside down to the post. Set azimuthal_order for waves with crests around the axis.')


def silica_disk_spec(backend='auto'):
    """Template 'superfluid_silica_disk'."""
    side = 2.2 * _RADIUS
    middle = 0.5 * side
    return ModelSpec(
        title='Superfluid film: third sound on a silica disk', description=_PLANE_DESCRIPTION,
        domain=DomainSpec(size_x=side, size_y=side),
        geometry=[GeometrySpec('disk', 'circle', {'cx': middle, 'cy': middle, 'r': _RADIUS})],
        materials=[MaterialSpec('silica', library='silica', selection=['disk'])],
        physics=[PhysicsSpec(_PHYSICS, _FLAT, features=[
            FeatureSpec('coating', 'film', ['disk']), FeatureSpec(_TABLE, 'resonance_table'),
            FeatureSpec('film_at_rest', 'film_table')])],
        meshes=[_triangles(_RADIUS / 16.0)], solver_defaults=SolverDefaultsSpec(backend=backend),
        study=_modes_study(7))


def coated_resonator_spec(backend='auto'):
    """Template 'superfluid_disk_resonator'."""
    base, top = 8e-6, 10e-6
    mesh = _triangles(0.8e-6)
    mesh.mode, mesh.h_min = 'nonuniform', 40e-9                                # the film thins at the sharp edges
    mesh.size_points = [[_RADIUS, z, mesh.h_min] for z in (base, top)]
    return ModelSpec(
        title='Superfluid film: coated disk resonator (r, z)', description=_OUTLINE_DESCRIPTION,
        domain=DomainSpec(size_x=26e-6, size_y=16e-6),
        geometry=[GeometrySpec('disk', 'rectangle', {'x0': 0.0, 'y0': base, 'x1': _RADIUS, 'y1': top}),
                  GeometrySpec('post', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 5e-6, 'y1': base})],
        materials=[MaterialSpec('silicon', library='silicon', selection=['post']),
                   MaterialSpec('silica', library='silica', selection=['disk'])],
        physics=[PhysicsSpec(_PHYSICS, _OUTLINE, features=[
            FeatureSpec('coating', 'film', ['disk']), FeatureSpec(_TABLE, 'resonance_table'),
            FeatureSpec('film_at_rest', 'film_table'), FeatureSpec('along_the_film', 'film_profile')])],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend=backend), study=_modes_study(4))


TEMPLATES = (
    ('superfluid_silica_disk', _PLANE_LABEL, _PLANE_DESCRIPTION, silica_disk_spec,
     'A 10 nm superfluid helium film on a round silica disk: its lowest third-sound waves, seen from above.'),
    ('superfluid_disk_resonator', _OUTLINE_LABEL, _OUTLINE_DESCRIPTION, coated_resonator_spec,
     'Superfluid helium around the whole surface of a silica disk on a post: its lowest ring waves.'),
)
