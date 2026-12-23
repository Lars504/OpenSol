"""Doping profiles of an implant or a diffusion through a mask window (host numpy, closed forms; evaluated at the cell
centres or element centroids, so every mesh kind takes them).

s >= 0: depth below the surface, G_w: normalised 1D Gaussian of standard deviation w, L = sqrt(2 D t): the diffusion
length of all heat treatment after the implant (of the diffusion itself), S^2 = straggle^2 + L^2.
- implant: N = Q {(1 - f) [G_S(s - R) + G_S(s + R)] + f [h(s - R) + h(-s - R)]} W, Q the dose that stays in the
  semiconductor, R the projected range, W the lateral share. The second terms are the mirror image that keeps the
  surface tight (dN/ds = 0), so the integral over s is Q for every L; without anneal they fold back the part of the
  Gaussian that lies above the surface, which a real implant loses. h: exponential tail of the length l that starts at
  the range (channelling), exp(-u / l) / l for u > 0 convolved with G_S:
      h(u) = exp(S^2 / 2 l^2 - u / l) erfc((S / l - u / S) / sqrt 2) / 2 l.
- limited source (a deposited dose driven in): the implant with R = straggle = 0, N = 2 Q G_L(s) W.
- constant source (surface held at N_s in the window, tight beside it): N = N_s erfc(r / (sqrt 2 L)), r^2 = s^2 + (e /
  k)^2, e the distance beside the window, k the ratio of lateral to vertical spread. Beneath a wide window the dose per
  area is N_s L sqrt(2 / pi).

W is the window (1 inside, 0 outside) convolved with a lateral Gaussian, w^2 = lateral straggle^2 + L^2: normal
distribution differences in 2D, the exact image of the polygons in 3D (core.blurred_mask), a disc or rings when
axisymmetric. The faces of the simulated region are mirrors (its neighbour is its mirror image, as for the carriers):
the window is cut to the region and mirrored there, so the dose inside is Q times the window area. Axisymmetric: the
axis needs nothing, a window that reaches the outer face goes on beyond it. Not included: stopping tables (ranges are
inputs), damage, concentration-dependent diffusivity, layers above the semiconductor and moving (oxidising) surfaces."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.blurred_mask import blurred_image, outside_distance
from ...model.polygon_booleans import reflected, rings_area

IMPLANT, LIMITED_SOURCE, CONSTANT_SOURCE = PROCESSES = ('implant', 'limited_source', 'constant_source')
_REACH = 8.5          # lateral standard deviations: farther windows contribute less than 1e-16
_UNIFORM = 2.5        # region widths: a lateral spread above it is uniform to 1e-13
_MAX_IMAGES = 20_000  # mirrored window outlines
_DISC_NODES = 64      # Gauss-Legendre nodes over 2 _REACH standard deviations
_CHUNK = 100_000


@dataclass(frozen=True)
class Placement:
    """Where the dopant enters: the surface at `position` [m] along `axis` (0 x, 1 y, 2 z), the semiconductor below it
    (side +1: at smaller coordinates), and the window on it. lateral: the other axes; bounds: ((lo, hi) [m] of the
    region per lateral axis); window: None (everywhere), (n, 2) sorted intervals (one lateral axis) or rings (two)."""
    axis: int
    side: int
    position: float
    lateral: tuple
    bounds: tuple
    window: object = None
    axisymmetric: bool = False


# ---- the profile ----
def required_problems(values) -> list:
    """What the process still needs or what does not fit, as texts (validation; density raises the first)."""
    process, missing = values['process'], []
    needed = {IMPLANT: ('dose', 'projected_range', 'straggle'), LIMITED_SOURCE: ('dose', 'diffusion_length'),
              CONSTANT_SOURCE: ('surface_concentration', 'diffusion_length')}[process]
    missing = [name for name in needed if values[name] is None]
    problems = [f"process '{process}' needs {', '.join(missing)}"] if missing else []
    if process != IMPLANT and values['diffusion_length'] == 0.0:
        problems.append(f"process '{process}' needs diffusion_length > 0 (sqrt(2 D t))")
    if process == IMPLANT:
        if values['straggle'] == 0.0 and values['diffusion_length'] == 0.0:
            problems.append('an implant needs a straggle > 0 (or a diffusion_length > 0)')
        if values['tail_fraction'] > 0.0 and values['tail_length'] is None:
            problems.append('tail_fraction > 0 needs tail_length')
    return problems


def density(placement, values, coordinates) -> np.ndarray:
    """Dopant density [1/m^3] at coordinates (x, y[, z]) [m], arrays that broadcast against each other."""
    problems = required_problems(values)
    if problems:
        raise ValueError('; '.join(problems))
    numbers = {name: value for name, value in values.items()
               if isinstance(value, (int, float)) and name != 'surface_position'}
    if not all(math.isfinite(value) and value >= 0.0 for value in numbers.values()):
        raise ValueError(f'the values must be finite and >= 0, got {numbers}')
    depth = placement.side * (placement.position - coordinates[placement.axis])
    beside = [coordinates[axis] for axis in placement.lateral]
    length, process = float(values['diffusion_length']), values['process']
    if process == CONSTANT_SOURCE:
        from scipy.special import erfc

        away = _distance(placement, beside) / float(values['lateral_ratio'])
        result = float(values['surface_concentration']) * erfc(np.hypot(depth, away) / (math.sqrt(2.0) * length))
    else:
        lateral = 0.0
        if process == IMPLANT:
            lateral = values['straggle'] if values['lateral_straggle'] is None else values['lateral_straggle']
        share = window_share(placement, beside, math.hypot(float(lateral), length))
        return np.where(depth < 0.0, 0.0, depth_profile(depth, values)) * share
    return np.where(depth < 0.0, 0.0, result)


def depth_profile(depth, values) -> np.ndarray:
    """N(s) [1/m^3] of an implant or limited source under an unbounded window; its integral over s >= 0 is the dose."""
    implant = values['process'] == IMPLANT
    depth = np.asarray(depth, dtype=np.float64)
    centre = float(values['projected_range']) if implant else 0.0
    width = math.hypot(float(values['straggle']) if implant else 0.0, float(values['diffusion_length']))
    shape = _gaussian(depth - centre, width) + _gaussian(depth + centre, width)
    fraction = float(values['tail_fraction']) if implant else 0.0
    if fraction > 0.0:
        decay = float(values['tail_length'])
        shape = (1.0 - fraction) * shape + fraction * (_tail(depth - centre, width, decay)
                                                       + _tail(-depth - centre, width, decay))
    return float(values['dose']) * shape


def profile_width(values) -> float:
    """Length [m] over which the profile changes along the depth: the cells there should be thinner."""
    straggle = float(values['straggle']) if values['process'] == IMPLANT else 0.0
    return math.hypot(straggle, float(values['diffusion_length']))


def _gaussian(u, width):
    return np.exp(-0.5 * (u / width) ** 2) / (math.sqrt(2.0 * math.pi) * width)


def _tail(u, width, decay):
    """exp(-u / decay) / decay (u > 0) convolved with a Gaussian; each branch free of overflow."""
    from scipy.special import erfc, erfcx

    z = (width / decay - u / width) / math.sqrt(2.0)
    with np.errstate(over='ignore', under='ignore'):
        near = np.exp(-0.5 * (u / width) ** 2) * erfcx(np.maximum(z, 0.0))
        far = np.exp(np.minimum(0.5 * (width / decay) ** 2 - u / decay, 0.0)) * erfc(np.minimum(z, 0.0))
    return np.where(z >= 0.0, near, far) / (2.0 * decay)


# ---- the window ----
def window_share(placement, beside, spread) -> np.ndarray:
    """W (0 .. 1) at the lateral coordinates `beside` for the lateral standard deviation spread [m]."""
    if placement.window is None:
        return np.float64(1.0)
    if spread == 0.0:
        return (_distance(placement, beside) == 0.0).astype(np.float64)
    if placement.axisymmetric:
        return _ring_share(placement, beside[0], spread)
    if len(beside) == 1:
        return _strip_share(placement, beside[0], spread)
    widths = [hi - lo for lo, hi in placement.bounds]
    if spread > _UNIFORM * max(widths):
        return np.float64(rings_area(placement.window) / (widths[0] * widths[1]))
    return blurred_image(_mirrored_rings(placement, spread), spread, *beside)


def _strip_share(placement, u, spread):
    from scipy.special import ndtr

    (low, high), = placement.bounds
    width = high - low
    if spread > _UNIFORM * width:
        return np.float64(np.sum(np.diff(placement.window)) / width)
    u = np.asarray(u, dtype=np.float64)
    share = np.zeros(u.shape)
    for start, stop in _image_intervals(placement.window - low, width, spread):
        share += ndtr((u - low - start) / spread) - ndtr((u - low - stop) / spread)
    return share


def _image_intervals(intervals, width, spread) -> list:
    """The intervals in [0, width] and their mirror images that reach within _REACH spreads of it; images that touch are
    one."""
    turns = int(math.ceil((_REACH * spread + width) / (2.0 * width)))
    images = np.concatenate([part + 2.0 * turn * width for turn in range(-turns, turns + 1)
                             for part in (intervals, -intervals[::-1, ::-1])])
    near = (images[:, 1] >= -_REACH * spread) & (images[:, 0] <= width + _REACH * spread)
    return merged_intervals(images[near], 1e-12 * width)


def merged_intervals(intervals, gap=0.0) -> list:
    """Sorted disjoint [start, stop] lists; intervals no farther apart than gap are one."""
    merged = []
    for start, stop in sorted(map(tuple, np.asarray(intervals, dtype=np.float64).tolist())):
        if merged and start <= merged[-1][1] + gap:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return merged


def _mirrored_rings(placement, spread) -> list:
    """The window's rings and their mirror images in the four faces of the region that come within _REACH spreads."""
    rings = [np.asarray(ring, dtype=np.float64) for ring in placement.window]
    for axis, (low, high) in enumerate(placement.bounds):
        width, reach = high - low, _REACH * spread
        turns = int(math.ceil((reach + width) / (2.0 * width)))
        if (4 * turns + 2) * len(rings) > _MAX_IMAGES:
            raise ValueError(f'the dopant spreads sideways by {spread:g} m, far beyond the simulated region with its '
                             f'{len(placement.window)} window outlines: leave the window out and lower the dose '
                             'instead')
        shift = np.zeros(2)
        images = []
        for source in (rings, reflected(rings, axis, low)):
            for turn in range(-turns, turns + 1):
                shift[axis] = 2.0 * turn * width
                images += [ring + shift for ring in source
                           if ring[:, axis].max() + shift[axis] >= low - reach
                           and ring[:, axis].min() + shift[axis] <= high + reach]
        rings = images
    return rings


def _ring_share(placement, radius, spread):
    """W of rings start <= r <= stop: differences of blurred discs."""
    (_, outer), = placement.bounds
    radius = np.asarray(radius, dtype=np.float64)
    share = np.zeros(radius.shape)
    for start, stop in placement.window:
        share += _disc_share(radius, math.inf if stop >= outer * (1.0 - 1e-12) else stop, spread)
        if start > 0.0:
            share -= _disc_share(radius, start, spread)
    return share


def _disc_share(radius, edge, spread):
    """2D Gaussian blur of the disc r < edge: integral over r' < edge of r' / w^2 exp(-(r - r')^2 / 2 w^2) e^-q I0(q),
    q = r r' / w^2."""
    from scipy.special import ive

    if math.isinf(edge):
        return np.ones(radius.shape)
    nodes, weights = np.polynomial.legendre.leggauss(_DISC_NODES)
    flat, result = radius.ravel() / spread, np.zeros(radius.size)
    for start in range(0, flat.size, _CHUNK):
        r = flat[start:start + _CHUNK, None]
        low, high = np.maximum(r - _REACH, 0.0), np.minimum(r + _REACH, edge / spread)
        half = np.maximum(0.5 * (high - low), 0.0)
        at = low + half * (nodes + 1.0)
        integrand = at * np.exp(-0.5 * (r - at) ** 2) * ive(0, r * at)
        result[start:start + _CHUNK] = np.sum(half * weights * integrand, axis=1)
    return result.reshape(radius.shape)


def _distance(placement, beside):
    """Lateral distance [m] to the window, 0 inside."""
    if placement.window is None:
        return np.float64(0.0)
    if len(beside) == 2:
        return outside_distance(placement.window, *beside)
    u = np.asarray(beside[0], dtype=np.float64)
    distance = np.full(u.shape, np.inf)
    for start, stop in placement.window:
        distance = np.minimum(distance, np.maximum(np.maximum(start - u, u - stop), 0.0))
    return distance
