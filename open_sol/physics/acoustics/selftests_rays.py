"""Self-test of ray_acoustics against the image-source solution of a rectangular room (specular walls): every isolated
arrival of image order <= 3 at three receivers carries E0 prod_w (1 - alpha_w)^(hits_w) / (2 pi c) x the receiver
disc mean of exp(-m r) / r (r from the image source), uniform walls without air attenuation and per-wall absorption
with air attenuation; no physics imports."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase, SelfTestVariant
from ...model.selftest_helpers import normalized_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

TYPE_NAME = 'ray_acoustics'   # = definition_rays.TYPE_NAME (selftests never import definitions)
PHYSICS = 'ray_acoustics'
_LENGTH, _WIDTH = 8.0, 5.0              # m, the room = the window
_SPEED = 343.0
_ENERGY = 1.0                           # J/m
_SOURCE = (2.1, 1.7)
_RECEIVERS = ((5.3, 3.1), (6.6, 1.2), (1.2, 4.1))
_RADIUS = 0.2                           # m
_DURATION = 0.05                        # s: paths up to ~17 m
_TIME_BIN = 1e-4                        # s
_RAYS = 400_000                         # >= ~1500 rays cross a receiver at 17 m
_MAX_ORDER = 3                          # image orders compared
_IMAGE_RANGE = 4                        # lattice images +-4 periods per axis (covers 17 m)
_RUNS = {
    'uniform': {'walls': {'x_lo': 0.2, 'x_hi': 0.2, 'y_lo': 0.2, 'y_hi': 0.2}, 'attenuation': 0.0},
    'mixed': {'walls': {'x_lo': 0.1, 'x_hi': 0.6, 'y_lo': 0.1, 'y_hi': 0.1}, 'attenuation': 0.02},
}
_MIN_ARRIVALS = 8                       # per run: fewer isolated arrivals is a design error of the case
_TOLERANCE = 1.5e-2                     # relative, per arrival (deterministic fan: quadrature error ~1e-3)
_GPU_VARIANTS = (SelfTestVariant('gpu', tolerance=1.0, backend='gpu'),)


def _spec(run):
    walls = _RUNS[run]['walls']
    geometry = [GeometrySpec('src', 'point', {'x': _SOURCE[0], 'y': _SOURCE[1]})]
    features = [FeatureSpec('source', 'impulse_source', ['src'], {'energy': _ENERGY}),
                FeatureSpec('hi_wall', 'wall', ['x_hi'], {'absorption': walls['x_hi'], 'scattering': 0.0})]
    for index, (x, y) in enumerate(_RECEIVERS):
        geometry.append(GeometrySpec(f'r{index}', 'point', {'x': x, 'y': y}))
        features.append(FeatureSpec(f'receiver{index}', 'receiver', [f'r{index}'], {'radius': _RADIUS}))
    settings = {'sound_speed': _SPEED, 'air_attenuation': _RUNS[run]['attenuation'], 'wall_absorption': walls['x_lo'],
                'wall_scattering': 0.0, 'duration': _DURATION, 'time_bin': _TIME_BIN, 'rays_per_source': _RAYS,
                'max_reflections': 200, 'energy_cutoff': 0.0, 'field_rays': 0}
    return ModelSpec(
        title=f'Self-test: ray acoustics, rectangular room ({run})', domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH),
        geometry=geometry, physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings=settings, features=features)],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.5)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _specs():
    return {run: _spec(run) for run in _RUNS}


def _crossings(image, receiver, length):
    """(lo-wall hits, hi-wall hits) of the unfolded straight path: walls at k L strictly between, even k = lo."""
    low, high = sorted((image, receiver))
    ks = range(math.floor(low / length) + 1, math.ceil(high / length))
    even = sum(1 for k in ks if k % 2 == 0)
    return even, len(ks) - even


def _images(receiver):
    """[(image (x, y), order, {face: hits})] of the source in the rectangle (lattice of +-_IMAGE_RANGE periods)."""
    images = []
    for m in range(-_IMAGE_RANGE, _IMAGE_RANGE + 1):
        for sign_x in (1.0, -1.0):
            x = 2.0 * m * _LENGTH + sign_x * _SOURCE[0]
            x_lo, x_hi = _crossings(x, receiver[0], _LENGTH)
            for n in range(-_IMAGE_RANGE, _IMAGE_RANGE + 1):
                for sign_y in (1.0, -1.0):
                    y = 2.0 * n * _WIDTH + sign_y * _SOURCE[1]
                    y_lo, y_hi = _crossings(y, receiver[1], _WIDTH)
                    hits = {'x_lo': x_lo, 'x_hi': x_hi, 'y_lo': y_lo, 'y_hi': y_hi}
                    images.append(((x, y), sum(hits.values()), hits))
    return images


def _disc_mean(image, receiver, attenuation):
    """Mean of exp(-m r) / r over the receiver disc (r from the image; Gauss-Legendre in radius, uniform angle)."""
    nodes, weights = np.polynomial.legendre.leggauss(24)
    radius = 0.5 * _RADIUS * (nodes + 1.0)
    weight = 0.5 * _RADIUS * weights * radius
    angle = 2.0 * math.pi * (np.arange(96) + 0.5) / 96
    x = receiver[0] + radius[:, None] * np.cos(angle)[None, :] - image[0]
    y = receiver[1] + radius[:, None] * np.sin(angle)[None, :] - image[1]
    r = np.hypot(x, y)
    integrand = np.exp(-attenuation * r) / r
    return float(np.sum(weight[:, None] * integrand) * (2.0 * math.pi / angle.size) / (math.pi * _RADIUS ** 2))


def _window(distance):
    """Bin range [first, last] holding the arrival of an image at distance (chord midpoints within d +- R)."""
    return (math.floor((distance - _RADIUS) / _SPEED / _TIME_BIN),
            math.floor((distance + _RADIUS) / _SPEED / _TIME_BIN))


def _check(results_by_name):
    errors, details = {}, {}
    n_bins = math.ceil(_DURATION / _TIME_BIN - 1e-9)
    for run, results in results_by_name.items():
        walls, attenuation = _RUNS[run]['walls'], _RUNS[run]['attenuation']
        tested = 0
        for index, receiver in enumerate(_RECEIVERS):
            result = results.result(PHYSICS, f'receiver{index}')
            histogram = np.asarray(result['histogram'], dtype=np.float64)
            if histogram.size != n_bins:
                raise ValueError(f'receiver{index}: {histogram.size} bins, expected {n_bins}')
            images = _images(receiver)
            windows = [_window(math.hypot(image[0] - receiver[0], image[1] - receiver[1])) for image, _, _ in images]
            for position, ((image, order, hits), (first, last)) in enumerate(zip(images, windows)):
                if order > _MAX_ORDER or last >= n_bins - 1:
                    continue
                if any(other <= last + 1 and first <= other_last + 1 for slot, (other, other_last) in
                       enumerate(windows) if slot != position and other < n_bins):
                    continue   # another arrival shares these bins
                factor = math.prod((1.0 - walls[face]) ** count for face, count in hits.items())
                expected = _ENERGY * factor / (2.0 * math.pi * _SPEED) * _disc_mean(image, receiver, attenuation)
                measured = float(np.sum(histogram[first:last + 1]))
                item = f'{run} receiver{index} image ({image[0]:.4g}, {image[1]:.4g}) order {order}'
                errors[item] = abs(measured - expected) / expected
                details[item] = {'measured': measured, 'expected': expected, 'bins': [first, last]}
                tested += 1
        if tested < _MIN_ARRIVALS:
            raise ValueError(f'ray self-test {run}: only {tested} isolated arrivals (case design: move the points)')
    return normalized_result({item: error / _TOLERANCE for item, error in errors.items()}, details, errors=errors,
                             tolerances={item: _TOLERANCE for item in errors})


_DESCRIPTION = (
    f'stationary ray_acoustics in a {_LENGTH:g} x {_WIDTH:g} m room (the window; specular walls), an impulse source '
    f'of {_ENERGY:g} J/m at {_SOURCE} with {_RAYS:,} rays, receivers of radius {_RADIUS:g} m at {_RECEIVERS}, '
    f'{_TIME_BIN:g} s bins over {_DURATION:g} s. Reference: the image sources of the rectangle; every arrival of '
    f'order <= {_MAX_ORDER} whose bins no other arrival shares carries E0 prod_w (1 - alpha_w)^(hits_w) / (2 pi c) '
    'x the disc mean of exp(-m r) / r. Runs: uniform alpha 0.2 without air attenuation; alpha 0.1 with x_hi 0.6 (a '
    f'wall feature) and m = 0.02 1/m. Within {_TOLERANCE:g} relative per arrival (the evenly spaced ray fan is a '
    'quadrature of the disc integral). measured = error = the worst arrival in tolerance units, tolerance 1.')

RAY_SELFTEST_CASES = (
    SelfTestCase(name='ray_acoustics_image_sources',
                 label='Ray acoustics: rectangular room impulse response vs image sources',
                 description=_DESCRIPTION, specs=_specs, check=_check, variants=_GPU_VARIANTS,
                 heavy=True),   # 2 x 400k rays over ~17 m paths (estimated >= 5 s on a CPU; not timed)
)
