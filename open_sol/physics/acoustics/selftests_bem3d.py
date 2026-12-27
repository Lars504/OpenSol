"""Self-tests of pressure_acoustics_bem_3d against the sphere closed forms (exp(+j omega t), outgoing h_n^(2)): a
pulsating sphere p = rho c v (a / r) j k a / (1 + j k a) exp(-j k (r - a)), and a plane wave exp(-j k z) scattered by a
sound-hard and a sound-soft sphere (the Mie series and its far field), also at the first interior Dirichlet
eigenfrequency k a = pi, where the conventional equation alone fails and Burton-Miller must not: the bem3d kernels on
a curved ball mesh without gmsh (CPU, specs() empty, check({})) and the model path on gmsh tetrahedra (skipped without
gmsh); scipy and physics modules inside the checks."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import (NUMBA_MISSING_DETAILS, SubChecks, max_relative_error, normalized_result,
                                       numba_twin_result)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, RefinementSpec,
                           SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'pressure_acoustics_bem_3d'   # = definition_bem3d.TYPE_NAME (selftests never import definitions)
PHYSICS = 'pressure_acoustics_bem_3d'
_RHO, _C = 1.2, 343.0
_RADIUS = 0.1                 # m
_VELOCITY = 1e-3              # m/s, pulsating runs
_SERIES_TERMS = 40
_PROBE_RADII = (2.0, 3.0)     # x the radius
_PROBE_POLAR = (0.0, 60.0, 120.0, 180.0)   # deg from +z (azimuth _PROBE_AZIMUTH)
_PROBE_AZIMUTH = 30.0         # deg
_FAR_ANGLES = 12              # far-field directions in the xz plane (polar angle from +z)
_TOLERANCE = 3e-2             # of max |p| (|F|) of the closed form
_MIXED_TOLERANCE = 1e-9       # of the peak: mixed- against double-precision boundary solution (residual 1e-12)

# ---- kernels on the curved ball (no gmsh) ----
_BALL_CELLS = 6               # octant-split Kuhn cells per cube side (432 surface faces)
_BALL_LEVEL = 1               # panel refinement: 1728 panels
_KERNEL_RUNS = {              # name: (body kind, k a)
    'pulsating ka=1': ('velocity', 1.0),
    'hard ka=1': ('hard', 1.0),
    'hard ka=pi': ('hard', math.pi),
    'soft ka=pi': ('soft', math.pi),
}


def _probe_offsets():
    """(m, 3) probe offsets from the sphere centre [m] and their polar angles [rad]."""
    offsets, polar = [], []
    azimuth = math.radians(_PROBE_AZIMUTH)
    for factor in _PROBE_RADII:
        for angle in _PROBE_POLAR:
            theta = math.radians(angle)
            r = factor * _RADIUS
            offsets.append((r * math.sin(theta) * math.cos(azimuth), r * math.sin(theta) * math.sin(azimuth),
                            r * math.cos(theta)))
            polar.append(theta)
    return np.array(offsets), np.array(polar)


def _far_directions():
    """(polar angles [rad] (m,), unit directions (m, 3)) of the far-field checks in the xz plane."""
    polar = 2.0 * math.pi * np.arange(_FAR_ANGLES) / _FAR_ANGLES
    return polar, np.column_stack([np.sin(polar), np.zeros_like(polar), np.cos(polar)])


def _coefficients(kind, ka, n):
    from scipy.special import spherical_jn, spherical_yn
    if kind == 'hard':
        return (spherical_jn(n, ka, derivative=True)
                / (spherical_jn(n, ka, derivative=True) - 1j * spherical_yn(n, ka, derivative=True)))
    return spherical_jn(n, ka) / (spherical_jn(n, ka) - 1j * spherical_yn(n, ka))


def expected_pressure(kind, k, radii, polar):
    """Closed-form total pressure about the sphere centre (incident exp(-j k z) referenced there; pulsating:
    _VELOCITY)."""
    from scipy.special import eval_legendre, spherical_jn, spherical_yn
    radii = np.asarray(radii, dtype=np.float64)
    ka = k * _RADIUS
    if kind == 'velocity':
        return (_RHO * _C * _VELOCITY * (_RADIUS / radii) * 1j * ka / (1.0 + 1j * ka)
                * np.exp(-1j * k * (radii - _RADIUS)))
    total = np.zeros(radii.size, dtype=np.complex128)
    for n in range(_SERIES_TERMS):
        hankel = spherical_jn(n, k * radii) - 1j * spherical_yn(n, k * radii)
        total += ((2 * n + 1) * (-1j) ** n * (spherical_jn(n, k * radii) - _coefficients(kind, ka, n) * hankel)
                  * eval_legendre(n, np.cos(polar)))
    return total


def expected_far_field(kind, k, polar):
    """Closed-form far-field amplitude F about the sphere centre [Pa m]."""
    from scipy.special import eval_legendre
    ka = k * _RADIUS
    if kind == 'velocity':
        value = 1j * k * _RHO * _C * _RADIUS ** 2 * _VELOCITY * np.exp(1j * ka) / (1.0 + 1j * ka)
        return np.full(np.size(polar), value, dtype=np.complex128)
    total = np.zeros(np.size(polar), dtype=np.complex128)
    for n in range(_SERIES_TERMS):
        total += (2 * n + 1) * _coefficients(kind, ka, n) * eval_legendre(n, np.cos(polar))
    return -1j / k * total


def _ball_surface(cells=_BALL_CELLS, level=_BALL_LEVEL):
    """(mesh, outer-face elements, surface3d.SurfaceTriangles) of the curved ball: 12 cells^2 4^level panels."""
    from ...fem.curved3d import curved_mesh
    from ...fem.selftests_curved3d import ball_mesh, sphere_surface
    from .surface3d import surface_triangles
    mesh = curved_mesh(ball_mesh(cells, _RADIUS), [sphere_surface(_RADIUS)])
    faces = np.flatnonzero(mesh.face_elements[:, 1] < 0)
    element = mesh.face_elements[faces, 0].astype(np.int64)
    return mesh, element, surface_triangles(mesh, faces, element, level)


def _ball_panels(ball, kind):
    from .bem2d import KINDS
    from .bem3d import panels_from_surface
    mesh, element, surface = ball
    kinds = np.full(mesh.n_elements, KINDS.index(kind), dtype=np.int64)
    values = np.full(mesh.n_elements, _VELOCITY if kind == 'velocity' else 0.0, dtype=np.complex128)
    return panels_from_surface(surface, element, kinds, values)


def _kernel_solve(ball, kind, ka):
    """(probe pressures, far field, panel count, largest relative difference of the mixed-precision boundary solution
    from the double one, its counters) of one Burton-Miller bem3d solve on the ball."""
    from ...solvers.dense_lu import DenseLUSolver
    from .bem3d import boundary_solution, boundary_system, far_field, field_values
    panels = _ball_panels(ball, kind)
    k = ka / _RADIUS
    omega = k * _C
    if kind == 'velocity':
        incident = np.zeros(panels.count, dtype=np.complex128)
        flux = np.zeros(panels.count, dtype=np.complex128)
    else:
        incident = np.exp(-1j * k * panels.centroid[:, 2])
        flux = -1j * k * panels.normal[:, 2] * incident
    matrix, rhs, coefficients = boundary_system(np, panels, k, omega, _RHO, incident, flux, -1j / k)
    mixed_solver = DenseLUSolver('mixed', backend='cpu')
    mixed = mixed_solver.solve(matrix, rhs)   # leaves the matrix, which the double route overwrites
    unknown = DenseLUSolver('double', backend='cpu').solve(matrix, rhs)
    pressure, boundary_flux = boundary_solution(coefficients, unknown)
    offsets, _ = _probe_offsets()
    values = field_values(np, panels, k, offsets, pressure, boundary_flux)
    if kind != 'velocity':
        values = values + np.exp(-1j * k * offsets[:, 2])
    _, directions = _far_directions()
    return (values, far_field(np, panels, k, directions, pressure, boundary_flux), panels.count,
            max_relative_error(mixed, unknown), mixed_solver.work_counters())


def _check_kernels(_):
    """Probe pressures and far fields of the kernel runs against the closed forms (module header)."""
    checks = SubChecks()
    offsets, polar = _probe_offsets()
    radii = np.linalg.norm(offsets, axis=1)
    far_polar, _ = _far_directions()
    details = {}
    ball = _ball_surface()
    for name, (kind, ka) in _KERNEL_RUNS.items():
        k = ka / _RADIUS
        values, far, count, mixed_difference, counters = _kernel_solve(ball, kind, ka)
        checks.add_error(f'{name} probes', max_relative_error(values, expected_pressure(kind, k, radii, polar)),
                         _TOLERANCE)
        if ka == 1.0:
            checks.add_error(f'{name} far field', max_relative_error(far, expected_far_field(kind, k, far_polar)),
                             _TOLERANCE)
        checks.add_error(f'{name} mixed against double', mixed_difference, _MIXED_TOLERANCE)
        checks.add(f'{name} mixed without fallback',
                   counters['double_fallbacks'] == counters['no_room_double_solves'] == 0,
                   {'iterations': counters['refinement_iterations'],
                    'backward_error': counters['worst_backward_error']})
        details['panels'] = count
    return checks.result(**details)


# ---- float32 element field against float64 on the curved ball ----
_FIELD_KA = (1.0, 5.0)
_FIELD_SHELLS = {'near': (1.02, 3.0), 'far': (1500.0, 2000.0)}   # x the radius: the far shell reaches k r = 1e4 rad
_FIELD_POINTS = 150           # random points per shell
_FIELD_ERROR = 1e-5           # of the peak in the shell (solver_bem3d._FIELD_TOLERANCE)


def _check_element_field(_):
    """bem3d_field.element_field (numpy twin, and the gpu kernel when usable) against bem3d.field_values, also with a
    near list that must grow and several launches."""
    from unittest import mock

    from ...core.backend import cp, gpu_available, to_host
    from . import bem3d_field
    from .bem3d import field_values
    checks = SubChecks()
    panels = _ball_panels(_ball_surface(), 'hard')
    rng = np.random.default_rng(20261227)
    small = {'NEAR_CAPACITY_PER_PANEL': 0, 'LAUNCH_PAIRS': 40 * panels.count}
    backends = {'cpu': np, **({'gpu': cp} if gpu_available() else {})}
    for shell, (inner, outer) in _FIELD_SHELLS.items():
        direction = rng.standard_normal((_FIELD_POINTS, 3))
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        points = _RADIUS * rng.uniform(inner, outer, _FIELD_POINTS)[:, None] * direction
        for ka in _FIELD_KA:
            k = ka / _RADIUS
            pressure = np.exp(-1j * k * panels.centroid[:, 2])
            flux = -0.5j * k * panels.normal[:, 2] * pressure
            expected = field_values(np, panels, k, points, pressure, flux)
            for backend, xp in backends.items():
                arguments = xp, panels, k, points, xp.asarray(pressure), xp.asarray(flux)
                item = f'{backend} {shell} k a = {ka:g}'
                checks.add_error(item, max_relative_error(to_host(bem3d_field.element_field(*arguments)), expected),
                                 _FIELD_ERROR)
                if shell == 'near':
                    with mock.patch.multiple(bem3d_field, **small):
                        values = to_host(bem3d_field.element_field(*arguments))
                    checks.add_error(f'{item}, grown list', max_relative_error(values, expected), _FIELD_ERROR)
    return checks.result(panels=panels.count, backends=list(backends))


# ---- model path on gmsh tetrahedra ----
_BOX = 0.6                    # m, cube window (display only)
_CENTRE = (0.3, 0.3, 0.3)
_SIZES = (0.08, 0.025)        # m: element size, on the sphere (~470 faces, 1880 panels; curved det J >= 0.75 of
#                               the straight one: at 0.06 gmsh left a sliver with four nodes on the sphere, which
#                               folds under the P2 snap)
_MODEL_FREQUENCIES = {'pulsating': (_C / (2.0 * math.pi * _RADIUS),),
                      'hard': (_C / (2.0 * math.pi * _RADIUS), _C / (2.0 * _RADIUS))}   # k a = 1, pi
_MODEL_POLAR = (0.0, 60.0, 90.0, 180.0)   # deg in the xz plane, r = 2 a
_FAR_PLANE_ANGLES = 36
_GPU_VARIANTS = (SelfTestVariant('gpu', tolerance=1.0, backend='gpu', runs=('hard',)),
                 SelfTestVariant('gpu_mixed', tolerance=1.0, backend='gpu', precision='mixed', runs=('hard',)))


def _model_points():
    r = 2.0 * _RADIUS
    return [(_CENTRE[0] + r * math.sin(math.radians(angle)), _CENTRE[1], _CENTRE[2] + r * math.cos(math.radians(angle)))
            for angle in _MODEL_POLAR]


def _model_spec(run):
    geometry = [GeometrySpec('sphere', 'sphere', {'cx': _CENTRE[0], 'cy': _CENTRE[1], 'cz': _CENTRE[2], 'r': _RADIUS})]
    if run == 'pulsating':
        features = [FeatureSpec('body', 'vibrating_body', ['sphere'], {'normal_velocity': _VELOCITY})]
    else:
        features = [FeatureSpec('body', 'sound_hard_body', ['sphere']),
                    FeatureSpec('wave', 'incident_plane_wave', [], {'amplitude': 1.0, 'theta': 0.0, 'phi': 0.0})]
    features.append(FeatureSpec('far', 'far_field', [], {'plane': 'xz', 'n_angles': _FAR_PLANE_ANGLES}))
    for index, (x, y, z) in enumerate(_model_points()):
        geometry.append(GeometrySpec(f'p{index}', 'point', {'x': x, 'y': y, 'z': z}))
        features.append(FeatureSpec(f'probe{index}', 'frequency_probe', [f'p{index}']))
    settings = {'density': _RHO, 'sound_speed': _C, 'panel_refinement': 1, 'field_output': run == 'hard'}
    mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='nonuniform', dx=_SIZES[0], max_ratio=1.3,
                    mesher='gmsh', geometry_order=2, refinements=[RefinementSpec('sphere', _SIZES[1])])
    return ModelSpec(
        title=f'Self-test: 3D boundary elements, {run} sphere',
        domain=DomainSpec(size_x=_BOX, size_y=_BOX, size_z=_BOX), geometry=geometry,
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=settings, features=features)], meshes=[mesh],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={'frequencies': list(_MODEL_FREQUENCIES[run])}))


def _model_specs():
    """The model runs on gmsh tetrahedra; {} without gmsh (the check then passes as skipped)."""
    from ...fem.gmsh_io import find_gmsh
    if find_gmsh() is None:
        return {}
    return {run: _model_spec(run) for run in _MODEL_FREQUENCIES}


def _check_model(results_by_name):
    """Probes at r = 2 a and the xz far field (phase about the result's reference point) against the closed forms."""
    if not results_by_name:
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': 1.0,
                'details': {'skipped': 'gmsh not found (set OPEN_SOL_GMSH or put gmsh on PATH)'}}
    errors, fallbacks, details = {}, {}, {}
    polar = np.radians(_MODEL_POLAR)
    radii = np.full(polar.size, 2.0 * _RADIUS)
    for run, results in results_by_name.items():
        kind = 'velocity' if run == 'pulsating' else 'hard'
        for index, frequency in enumerate(_MODEL_FREQUENCIES[run]):
            k = 2.0 * math.pi * frequency / _C
            centre_phase = 1.0 if kind == 'velocity' else np.exp(-1j * k * _CENTRE[2])
            measured = []
            for probe in range(len(_MODEL_POLAR)):
                series = results.result(PHYSICS, f'probe{probe}')['series']
                measured.append(complex(series['p_re'][index], series['p_im'][index]))
            item = f'{run} k a = {k * _RADIUS:.4g}'
            errors[f'{item} probes'] = max_relative_error(np.array(measured),
                                                          centre_phase * expected_pressure(kind, k, radii, polar))
            far = results.result(PHYSICS, 'far', frequency_index=index)
            angles = np.radians(np.asarray(far['x'], dtype=np.float64))
            directions = np.column_stack([np.sin(angles), np.zeros_like(angles), np.cos(angles)])
            shift = np.asarray(_CENTRE) - np.asarray(far['reference_point'])
            expected = (centre_phase * expected_far_field(kind, k, angles) * np.exp(1j * k * directions @ shift))
            measured_far = np.asarray(far['series']['p_far_re']) + 1j * np.asarray(far['series']['p_far_im'])
            errors[f'{item} far field'] = max_relative_error(measured_far, expected)
            details[item] = {'probe_abs': np.abs(measured).tolist()}
        record = results.summary()['solvers'][PHYSICS]
        counters = {**record['counters'], **record['roles']['linear']['counters']}
        fallbacks[f'{run} double fallbacks'] = sum(
            counters.get(name, 0) for name in ('field_double_fallbacks', 'double_fallbacks', 'no_room_double_solves'))
        details[f'{run} field sample error'] = counters.get('field_sample_error')
    tolerances = {**dict.fromkeys(errors, _TOLERANCE), **dict.fromkeys(fallbacks, 0.5)}
    errors.update(fallbacks)
    return normalized_result({item: error / tolerances[item] for item, error in errors.items()}, details, errors=errors,
                             tolerances=tolerances)


# ---- numba vs numpy pair sums on random panels ----
_PAIR_PANELS, _PAIR_TARGETS, _PAIR_SPEED_PANELS = 40, 30, 400
_PAIR_WAVENUMBER = 7.0        # 1/m, panels of ~0.1 m in a unit cube
_PAIR_TOLERANCE = 1e-9        # relative to the largest output
_PAIR_RUNS = {                # name: (alpha, double_sign, near pairs by list on the composite rule)
    'assembly': (0.02 - 0.14j, -1.0, False), 'field': (0.0, 1.0, False),
    'near assembly': (0.02 - 0.14j, -1.0, True), 'near field': (0.0, 1.0, True)}


def _pair_arguments(rng, n_targets, n_panels, run):
    """pair_sums_kernel arguments on random panels; the two complex outputs as float64 pairs (the twin comparison reads
    float arrays)."""
    from .bem3d import _rules
    alpha, double_sign, listed = _PAIR_RUNS[run]
    alpha = complex(alpha)
    corners = rng.uniform(0.0, 1.0, (n_panels, 1, 3)) + rng.uniform(-0.1, 0.1, (n_panels, 3, 3))
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    double_area = np.linalg.norm(normal, axis=1)
    target_normal = rng.standard_normal((n_targets, 3))
    target_normal /= np.linalg.norm(target_normal, axis=1)[:, None]
    far_bary, far_weights, near_bary, near_weights = _rules(np)[:4]
    bary, weights = (near_bary, near_weights) if listed else (far_bary, far_weights)
    count = n_targets * n_panels // 2 if listed else n_targets * n_panels
    flag = np.int32(listed)
    return (rng.uniform(0.0, 1.0, (n_targets, 3)), target_normal, corners, normal / double_area[:, None],
            0.5 * double_area, bary, weights, rng.integers(0, n_targets, count), rng.integers(0, n_panels, count),
            np.zeros(2 * count), np.zeros(2 * count), np.float64(_PAIR_WAVENUMBER), np.float64(alpha.real),
            np.float64(alpha.imag), np.float64(double_sign), flag, flag, np.int32(n_panels), np.int32(weights.size),
            np.int32(count))


def _real_pair_sums(twin):
    """The pair-sum twin writing its complex outputs through views of the float64 outputs."""
    def run(*arguments):
        twin(*arguments[:9], arguments[9].view(np.complex128), arguments[10].view(np.complex128), *arguments[11:])
    return run


def _check_pair_sums_numba(_):
    """numba vs numpy pair sums of every _PAIR_RUNS variant."""
    from ...core.kernels import numba_available
    from . import bem3d
    if not numba_available():
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': _PAIR_TOLERANCE,
                'details': dict(NUMBA_MISSING_DETAILS)}
    import numba
    rng = np.random.default_rng(20261214)
    twins = (_real_pair_sums(bem3d._pair_sums_host), _real_pair_sums(bem3d._pair_sums_numba(numba)))
    comparisons = {run: (*twins, _pair_arguments(rng, _PAIR_TARGETS, _PAIR_PANELS, run)) for run in _PAIR_RUNS}
    timings = {run: (*twins, _pair_arguments(rng, _PAIR_SPEED_PANELS, _PAIR_SPEED_PANELS, run), 1, 5)
               for run in ('assembly', 'field')}
    result = numba_twin_result(comparisons, timings, _PAIR_TOLERANCE, numba)
    result['details']['speed_pairs'] = _PAIR_SPEED_PANELS ** 2
    return result


BEM3D_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_bem_3d_sphere_kernels',
        label='Pressure acoustics BEM 3D: sphere kernels vs closed forms and Mie series (Burton-Miller at k a = pi)',
        description=(f'CPU, no gmsh: the bem3d solve on a curved ball (fem.selftests_curved3d.ball_mesh of '
                     f'{_BALL_CELLS} cells, radius {_RADIUS:g} m, P2 surface; panel refinement {_BALL_LEVEL}: 1728 '
                     f'panels) in air (rho {_RHO:g}, c {_C:g}): pulsating (v = {_VELOCITY:g} m/s) at k a = 1 against p '
                     '= rho c v (a / r) j k a / (1 + j k a) exp(-j k (r - a)) and its far field; a unit plane wave '
                     'exp(-j k z) on a sound-hard sphere at k a = 1 (probes and far field) and at k a = pi (the first '
                     'interior Dirichlet eigenvalue, Burton-Miller), a sound-soft sphere at k a = pi, against the Mie '
                     f'series ({_SERIES_TERMS} terms); probes at r = 2 a, 3 a, theta = 0, 60, 120, 180 deg, far field '
                     f'at {_FAR_ANGLES} xz directions; each within {_TOLERANCE:g} of max |p| (|F|). The '
                     f'mixed-precision dense solve of every run lies within {_MIXED_TOLERANCE:g} of the double one, '
                     'without a fallback. error = number of '
                     'failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_kernels, max_wall_time=600.0),
    SelfTestCase(
        name='pressure_acoustics_bem_3d_element_field',
        label='Pressure acoustics BEM 3D: float32 element field against float64',
        description=('bem3d_field.element_field (numpy twin on the cpu, the kernel on the gpu when usable) against '
                     f'bem3d.field_values for a given boundary solution on the curved ball (radius {_RADIUS:g} m, 1728 '
                     f'panels) at k a = {_FIELD_KA[0]:g} and {_FIELD_KA[1]:g}: {_FIELD_POINTS} random points at '
                     f'{_FIELD_SHELLS["near"][0]:g} to {_FIELD_SHELLS["near"][1]:g} radii (near and far panels, also '
                     'with a near list that has to grow and in several launches) and at '
                     f'{_FIELD_SHELLS["far"][0]:g} to {_FIELD_SHELLS["far"][1]:g} radii (k r up to 1e4 rad: the phase '
                     f'must not lose digits), each within {_FIELD_ERROR:g} of the peak. error = number of failed '
                     'sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_element_field, max_wall_time=300.0),
    SelfTestCase(
        name='pressure_acoustics_bem_3d_sphere',
        label='Pressure acoustics BEM 3D: pulsating and rigid sphere on gmsh tetrahedra vs closed forms',
        description=(f'Needs gmsh (else skipped and noted): frequency_response of pressure_acoustics_bem_3d '
                     f'around a sphere of radius {_RADIUS:g} m at the centre of a {_BOX:g} m cube (gmsh tetrahedra '
                     f'{_SIZES[0]:g} m, {_SIZES[1]:g} m on the sphere, geometry_order 2, panel_refinement 1): '
                     'pulsating at k a = 1 and a sound-hard sphere under exp(-j k z) at k a = 1 and pi; probes at r '
                     '= 2 a (theta 0, 60, 90, 180 deg in the xz plane) and the xz far_field against the closed forms '
                     f'(phase of F about its reference point), within {_TOLERANCE:g} of max |p| (|F|); the rigid '
                     'sphere also shows its element field, and no float32 step (field, mixed solve) may fall back. '
                     'measured = error = the worst item in tolerance units, tolerance 1.'),
        specs=_model_specs, check=_check_model, variants=_GPU_VARIANTS),
    SelfTestCase(
        name='pressure_acoustics_bem_3d_pair_sums_numba',
        label='Pressure acoustics BEM 3D: numba vs numpy kernel pair sums (CPU)',
        description=(f'The numba twin of bem3d.pair_sums_kernel against its numpy twin on {_PAIR_TARGETS} random '
                     f'targets x {_PAIR_PANELS} random panels: the Burton-Miller blocks and the field kernels '
                     '(alpha 0), the dense block on the far rule and listed pairs on the composite rule minus the '
                     'Laplace parts; measured = error = the worst difference relative to the peak, tolerance '
                     f'{_PAIR_TOLERANCE:g}. Details: ms per call of both at {_PAIR_SPEED_PANELS ** 2:,} pairs. '
                     'Without numba nothing is compared (error 0).'),
        specs=lambda: {}, check=_check_pair_sums_numba, max_wall_time=600.0, backends=('cpu',)),
)
