"""Self-tests of ray_acoustics_3d: a shoebox room with specular walls against its image sources (Allen-Berkley), every
cluster of overlapping arrivals at three spherical receivers carrying sum E0 prod_w (1 - alpha_w)^(hits_w) / (4 pi c)
x the ball mean of exp(-m r) / r^2; and the room energy decay of a diffuse (Lambert) room against the Eyring rate
c S (-ln(1 - alpha)) / (4 V) + m c; no physics imports."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import NUMBA_MISSING_DETAILS, normalized_result, numba_twin_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'ray_acoustics_3d'   # = definition_rays3d.TYPE_NAME (selftests never import definitions)
PHYSICS = 'ray_acoustics_3d'
_SPEED = 343.0
_ENERGY = 1.0                           # J

# ---- image sources ----
_ROOM = (6.0, 4.0, 3.0)                 # m, the room = the window
_SOURCE = (1.7, 1.3, 1.1)
_RECEIVERS = ((2.7, 1.3, 0.8), (2.6, 0.8, 1.9), (1.0, 2.1, 0.9))   # 4 + 4 + 3 separate clusters, 1.0 - 3.8 m
_RADIUS = 0.25                          # m
_DURATION = 0.0125                      # s: paths up to 4.3 m (later arrivals merge into one cluster per receiver)
_TIME_BIN = 1e-4                        # s
_RAYS = 100_000                         # ~110 rays cross a receiver at 3.8 m: the chord-weighted Fibonacci quadrature
#                                         of the ball is then within ~1 % (measured over random directions)
_IMAGE_RANGE = 2                        # lattice images +-2 periods per axis (covers 6.9 m)
_IMAGE_RUNS = {
    'uniform': {'walls': {face: 0.2 for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')},
                'attenuation': 0.0},
    'mixed': {'walls': {'x_lo': 0.1, 'x_hi': 0.6, 'y_lo': 0.1, 'y_hi': 0.1, 'z_lo': 0.1, 'z_hi': 0.1},
              'attenuation': 0.02},
}
_MIN_CLUSTERS = 6                       # per run: fewer is a design error of the case
_IMAGE_TOLERANCE = 3e-2                 # relative, per cluster (Fibonacci quadrature of the ball integral)
_GPU_VARIANTS = (SelfTestVariant('gpu', tolerance=1.0, backend='gpu'),)

# ---- diffuse decay ----
_DECAY_ROOM = (6.0, 5.0, 4.0)
_DECAY_SOURCE = (2.3, 1.9, 1.6)
_DECAY_ALPHA = 0.1
_DECAY_RUNS = {'no air': 0.0, 'air': 0.01}   # air attenuation [1/m]
_DECAY_DURATION = 0.3                   # s: ~32 diffuse bounces per ray (mean free path 4 V / S = 3.2 m)
_DECAY_BIN = 5e-3                       # s
_DECAY_FIT = (0.1, 0.3)                 # s: fit window of ln(room energy) (10 dB; the field is diffuse after 0.05 s)
# The fitted rate sits 2.3 % below Eyring at 5k rays over 0.3 s and 2.1 % at 10k over 0.6 s (sub-windows from 0.05 s
# on agree to 0.4 %): that offset is the path-length variance, not ray noise, so 5k rays keep the check
_DECAY_RAYS = 5_000
_DECAY_TOLERANCE = 5e-2                 # relative decay rate vs Eyring (path-length variance ~2 % at alpha 0.1)


def _mesh():
    return MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=1.0, mesher='builtin')


def _image_spec(run):
    walls = _IMAGE_RUNS[run]['walls']
    geometry = [GeometrySpec('src', 'point', {'x': _SOURCE[0], 'y': _SOURCE[1], 'z': _SOURCE[2]})]
    features = [FeatureSpec('source', 'impulse_source', ['src'], {'energy': _ENERGY}),
                FeatureSpec('hi_wall', 'wall', ['x_hi'], {'absorption': walls['x_hi'], 'scattering': 0.0})]
    for index, (x, y, z) in enumerate(_RECEIVERS):
        geometry.append(GeometrySpec(f'r{index}', 'point', {'x': x, 'y': y, 'z': z}))
        features.append(FeatureSpec(f'receiver{index}', 'receiver', [f'r{index}'], {'radius': _RADIUS}))
    settings = {'sound_speed': _SPEED, 'air_attenuation': _IMAGE_RUNS[run]['attenuation'],
                'wall_absorption': walls['x_lo'], 'wall_scattering': 0.0, 'duration': _DURATION,
                'time_bin': _TIME_BIN, 'rays_per_source': _RAYS, 'max_reflections': 50, 'energy_cutoff': 0.0,
                'field_rays': 0}
    return ModelSpec(
        title=f'Self-test: 3D ray acoustics, shoebox room ({run})',
        domain=DomainSpec(size_x=_ROOM[0], size_y=_ROOM[1], size_z=_ROOM[2]), geometry=geometry,
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=settings, features=features)], meshes=[_mesh()],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _crossings(image, receiver, length):
    """(lo-wall hits, hi-wall hits) of the unfolded straight path: walls at k L strictly between, even k = lo."""
    low, high = sorted((image, receiver))
    ks = range(math.floor(low / length) + 1, math.ceil(high / length))
    even = sum(1 for k in ks if k % 2 == 0)
    return even, len(ks) - even


def _images(receiver):
    """[(image (x, y, z), {face: hits})] of the source in the box (lattice of +-_IMAGE_RANGE periods per axis)."""
    per_axis = []
    for axis, faces in enumerate((('x_lo', 'x_hi'), ('y_lo', 'y_hi'), ('z_lo', 'z_hi'))):
        entries = []
        for m in range(-_IMAGE_RANGE, _IMAGE_RANGE + 1):
            for sign in (1.0, -1.0):
                coordinate = 2.0 * m * _ROOM[axis] + sign * _SOURCE[axis]
                lo, hi = _crossings(coordinate, receiver[axis], _ROOM[axis])
                entries.append((coordinate, {faces[0]: lo, faces[1]: hi}))
        per_axis.append(entries)
    return [((x, y, z), {**hits_x, **hits_y, **hits_z})
            for x, hits_x in per_axis[0] for y, hits_y in per_axis[1] for z, hits_z in per_axis[2]]


def _ball_mean(image, receiver, attenuation):
    """Mean of exp(-m r) / r^2 over the receiver ball (r from the image; Gauss-Legendre in radius, Fibonacci
    directions)."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    radius = 0.5 * _RADIUS * (nodes + 1.0)
    weight = 0.5 * _RADIUS * weights * radius * radius
    count = 400
    index = np.arange(count) + 0.5
    z = 1.0 - 2.0 * index / count
    ring = np.sqrt(1.0 - z * z)
    azimuth = math.pi * (3.0 - math.sqrt(5.0)) * index
    directions = np.column_stack([ring * np.cos(azimuth), ring * np.sin(azimuth), z])
    points = np.asarray(receiver)[None, None, :] + radius[:, None, None] * directions[None, :, :]
    r = np.linalg.norm(points - np.asarray(image)[None, None, :], axis=2)
    integrand = np.exp(-attenuation * r) / (r * r)
    total = float(np.sum(weight[:, None] * integrand) * 4.0 * math.pi / count)
    return total / (4.0 / 3.0 * math.pi * _RADIUS ** 3)


def _clusters(windows):
    """[(first bin, last bin, [arrival indices])] of the union of overlapping (touching) bin windows."""
    order = sorted(range(len(windows)), key=lambda index: windows[index][0])
    clusters = []
    for index in order:
        first, last = windows[index]
        if clusters and first <= clusters[-1][1] + 1:
            clusters[-1][1] = max(clusters[-1][1], last)
            clusters[-1][2].append(index)
        else:
            clusters.append([first, last, [index]])
    return clusters


def _check_images(results_by_name):
    errors, details = {}, {}
    n_bins = math.ceil(_DURATION / _TIME_BIN - 1e-9)
    for run, results in results_by_name.items():
        walls, attenuation = _IMAGE_RUNS[run]['walls'], _IMAGE_RUNS[run]['attenuation']
        tested = 0
        for index, receiver in enumerate(_RECEIVERS):
            histogram = np.asarray(results.result(PHYSICS, f'receiver{index}')['histogram'], dtype=np.float64)
            if histogram.size != n_bins:
                raise ValueError(f'receiver{index}: {histogram.size} bins, expected {n_bins}')
            arrivals, windows = [], []
            for image, hits in _images(receiver):
                distance = math.dist(image, receiver)
                first = math.floor((distance - _RADIUS) / _SPEED / _TIME_BIN)
                if first >= n_bins:
                    continue
                arrivals.append((image, hits))
                windows.append((first, math.floor((distance + _RADIUS) / _SPEED / _TIME_BIN)))
            for first, last, members in _clusters(windows):
                if last >= n_bins - 1:
                    continue   # the duration cuts the cluster
                expected = 0.0
                for member in members:
                    image, hits = arrivals[member]
                    factor = math.prod((1.0 - walls[face]) ** count for face, count in hits.items())
                    expected += _ENERGY * factor / (4.0 * math.pi * _SPEED) * _ball_mean(image, receiver, attenuation)
                measured = float(np.sum(histogram[first:last + 1]))
                item = f'{run} receiver{index} bins {first}-{last} ({len(members)} images)'
                errors[item] = abs(measured - expected) / expected
                details[item] = {'measured': measured, 'expected': expected}
                tested += 1
        if tested < _MIN_CLUSTERS:
            raise ValueError(f'ray self-test {run}: only {tested} arrival clusters (case design: move the points)')
    return normalized_result({item: error / _IMAGE_TOLERANCE for item, error in errors.items()}, details,
                             errors=errors, tolerances={item: _IMAGE_TOLERANCE for item in errors})


def _decay_spec(run):
    geometry = [GeometrySpec('src', 'point', {'x': _DECAY_SOURCE[0], 'y': _DECAY_SOURCE[1], 'z': _DECAY_SOURCE[2]})]
    features = [FeatureSpec('source', 'impulse_source', ['src'], {'energy': _ENERGY}),
                FeatureSpec('decay', 'energy_decay', [], {})]
    settings = {'sound_speed': _SPEED, 'air_attenuation': _DECAY_RUNS[run], 'wall_absorption': _DECAY_ALPHA,
                'wall_scattering': 1.0, 'duration': _DECAY_DURATION, 'time_bin': _DECAY_BIN,
                'rays_per_source': _DECAY_RAYS, 'max_reflections': 1000, 'energy_cutoff': 0.0, 'field_rays': 0}
    return ModelSpec(
        title=f'Self-test: 3D ray acoustics, diffuse room decay ({run})',
        domain=DomainSpec(size_x=_DECAY_ROOM[0], size_y=_DECAY_ROOM[1], size_z=_DECAY_ROOM[2]), geometry=geometry,
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=settings, features=features)], meshes=[_mesh()],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _check_decay(results_by_name):
    length, width, height = _DECAY_ROOM
    volume = length * width * height
    surface = 2.0 * (length * width + width * height + height * length)
    errors, details = {}, {}
    for run, results in results_by_name.items():
        result = results.result(PHYSICS, 'decay')
        times = np.asarray(result['x'], dtype=np.float64)
        energy = np.asarray(result['series']['room_energy'], dtype=np.float64)
        window = (times >= _DECAY_FIT[0]) & (times <= _DECAY_FIT[1]) & (energy > 0.0)
        slope = np.polyfit(times[window], np.log(energy[window]), 1)[0]
        attenuation = _DECAY_RUNS[run] * _SPEED
        eyring = _SPEED * surface * (-math.log1p(-_DECAY_ALPHA)) / (4.0 * volume) + attenuation
        sabine = _SPEED * surface * _DECAY_ALPHA / (4.0 * volume) + attenuation
        errors[run] = abs(-slope / eyring - 1.0)
        details[run] = {'fitted_rate': -slope, 'eyring_rate': eyring, 'sabine_rate': sabine,
                        'reported_eyring_t60': result['eyring_t60'], 'reported_volume': result['volume'],
                        'reported_surface': result['surface_area']}
    return normalized_result({run: error / _DECAY_TOLERANCE for run, error in errors.items()}, details,
                             errors=errors, tolerances={run: _DECAY_TOLERANCE for run in errors})


# ---- numba vs numpy traversal twins on a random triangle soup ----
_SOUP_WALLS = 300
_SOUP_EDGE = 0.3                        # of the unit cube: several cells per ray, hits and misses
_SOUP_RAYS, _SOUP_SPEED_RAYS = 4_000, 100_000
_SOUP_TOLERANCE = 1e-9                  # hit distance and wall index, relative to the largest


def _soup_arguments(rng, n_rays):
    """traverse_kernel arguments of random rays in a random triangle soup (a sixth of the rays along an axis, half
    skipping a random wall); the wall index output as float64 (the twin comparison reads float arrays)."""
    from .ray_trace3d import Walls3D, build_grid, traverse_arguments, wall_planes
    corners = rng.uniform(0.0, 1.0, (_SOUP_WALLS, 1, 3)) + rng.uniform(-_SOUP_EDGE, _SOUP_EDGE, (_SOUP_WALLS, 3, 3))
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    zeros = np.zeros(_SOUP_WALLS)
    walls = Walls3D(corners=corners, normal=normal / np.linalg.norm(normal, axis=1)[:, None], absorption=zeros,
                    scattering=zeros, open=zeros > 0.0, face=np.arange(_SOUP_WALLS))
    direction = rng.standard_normal((n_rays, 3))
    axial = np.arange(0, n_rays, 6)
    direction[axial] = np.eye(3)[rng.integers(0, 3, axial.size)] * rng.choice([-1.0, 1.0], axial.size)[:, None]
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    last = np.where(rng.random(n_rays) < 0.5, rng.integers(0, _SOUP_WALLS, n_rays), -1).astype(np.int64)
    return traverse_arguments(np, wall_planes(walls), build_grid(np, walls), rng.uniform(0.0, 1.0, (n_rays, 3)),
                              direction, last, np.zeros(n_rays), np.zeros(n_rays))


def _finite_traversal(twin):
    """The traversal twin writing its wall index to the float64 output and -1 for an infinite distance."""
    def run(*arguments):
        distance, wall = arguments[6], arguments[7]
        index = np.empty(wall.size, dtype=np.int64)
        twin(*arguments[:7], index, *arguments[8:])
        wall[:] = index
        distance[~np.isfinite(distance)] = -1.0
    return run


def _check_traversal_numba(_):
    """numba vs numpy traversal twins on the soup; raises when the rays do not both hit and miss."""
    from ...core.kernels import numba_available
    from . import ray_trace3d
    if not numba_available():
        return {'measured': 0.0, 'expected': 0.0, 'error': 0.0, 'tolerance': _SOUP_TOLERANCE,
                'details': dict(NUMBA_MISSING_DETAILS)}
    import numba
    rng = np.random.default_rng(20261214)
    twins = (_finite_traversal(ray_trace3d._traverse_host), _finite_traversal(ray_trace3d._traverse_numba(numba)))
    arguments = _soup_arguments(rng, _SOUP_RAYS)
    result = numba_twin_result({'soup': (*twins, arguments)},
                               {'soup': (*twins, _soup_arguments(rng, _SOUP_SPEED_RAYS), 1, 5)}, _SOUP_TOLERANCE, numba)
    twins[0](*arguments)
    hits, misses = int(np.count_nonzero(arguments[7] >= 0.0)), int(np.count_nonzero(arguments[7] == -1.0))
    if hits + misses != _SOUP_RAYS or not (hits and misses):
        raise ValueError(f'traversal self-test: {hits} hits and {misses} misses of {_SOUP_RAYS} rays (need both, and '
                         'no ray left in the grid)')
    result['details'].update(hits=hits, misses=misses, speed_rays=_SOUP_SPEED_RAYS)
    return result


_IMAGE_DESCRIPTION = (
    f'stationary ray_acoustics_3d in a {_ROOM[0]:g} x {_ROOM[1]:g} x {_ROOM[2]:g} m room (the window, builtin 1 m '
    f'tetrahedra; specular walls), an impulse source of {_ENERGY:g} J at {_SOURCE} with {_RAYS:,} rays, receiver '
    f'spheres of radius {_RADIUS:g} m at {_RECEIVERS}, {_TIME_BIN:g} s bins over {_DURATION:g} s. Reference: the image '
    'sources of the box (Allen-Berkley); every cluster of arrivals with overlapping bin windows (d +- R) that ends '
    'before the duration carries sum E0 prod_w (1 - alpha_w)^(hits_w) / (4 pi c) x the ball mean of exp(-m r) / r^2. '
    'Runs: uniform alpha 0.2 without air attenuation; alpha 0.1 with x_hi 0.6 (a wall feature) and m = 0.02 1/m. '
    f'Within {_IMAGE_TOLERANCE:g} relative per cluster (the Fibonacci ray sphere is a quadrature of the ball '
    'integral). measured = error = the worst cluster in tolerance units, tolerance 1.')
_DECAY_DESCRIPTION = (
    f'stationary ray_acoustics_3d in a {_DECAY_ROOM[0]:g} x {_DECAY_ROOM[1]:g} x {_DECAY_ROOM[2]:g} m room with fully '
    f'diffuse (Lambert) walls of alpha {_DECAY_ALPHA:g}, {_DECAY_RAYS:,} rays over {_DECAY_DURATION:g} s: the slope '
    f'of ln(room energy) (energy_decay) fitted over {_DECAY_FIT[0]:g} - {_DECAY_FIT[1]:g} s against the Eyring rate c '
    'S (-ln(1 - alpha)) / (4 V) + m c (diffuse mean free path 4 V / S), without and with air attenuation m = 0.01 '
    f'1/m; within {_DECAY_TOLERANCE:g} relative (Sabine is 5 % lower here; the free-path variance correction ~2 %). '
    'measured = error = the worst run in tolerance units, tolerance 1.')

RAY3D_SELFTEST_CASES = (
    SelfTestCase(name='ray_acoustics_3d_image_sources',
                 label='Ray acoustics 3D: shoebox room impulse response vs image sources',
                 description=_IMAGE_DESCRIPTION, specs=lambda: {run: _image_spec(run) for run in _IMAGE_RUNS},
                 check=_check_images, variants=_GPU_VARIANTS,
                 heavy=True),
    SelfTestCase(name='ray_acoustics_3d_diffuse_decay',
                 label='Ray acoustics 3D: diffuse room energy decay vs Eyring',
                 description=_DECAY_DESCRIPTION, specs=lambda: {run: _decay_spec(run) for run in _DECAY_RUNS},
                 check=_check_decay),   # 2 x 5k rays, ~32 diffuse bounces each
    SelfTestCase(name='ray_acoustics_3d_traversal_numba',
                 label='Ray acoustics 3D: numba vs numpy grid traversal (CPU)',
                 description=(f'The numba twin of the ray_trace3d traversal against its numpy twin: {_SOUP_RAYS:,} '
                              f'random rays (a sixth along an axis, half skipping a random wall) through '
                              f'{_SOUP_WALLS} random triangles; hit distance (-1 for none) and wall index; measured = '
                              f'error = the worst difference relative to the peak, tolerance {_SOUP_TOLERANCE:g}. '
                              f'Details: ms per call of both at {_SOUP_SPEED_RAYS:,} rays. Without numba nothing is '
                              'compared (error 0).'),
                 specs=lambda: {}, check=_check_traversal_numba, max_wall_time=600.0, backends=('cpu',)),
)
