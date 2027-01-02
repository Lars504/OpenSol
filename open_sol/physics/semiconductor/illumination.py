"""Illumination: electron-hole pairs of light with a spectrum (sunlight, black body, table, one wavelength) that enters
a flat face of the device straight on and is absorbed with the depth; the spectra, the absorption curves and the exact
averages of the absorbed light over cells and elements. Host numpy float64."""
# Beer-Lambert without interference: per wavelength the light that enters, (1 - R) Phi, falls as exp(-tau), tau the sum
# of alpha x length along the light from the front of the absorbing region. A reflecting back returns the share R_b, the
# front sends the share R_i of what comes back inside again: the passes add up to
#     down D exp(-tau),  up D R_b exp(-(2 T - tau)),  D = (1 - R) / (1 - R_b R_i exp(-2 T)),  T the tau of the back.
# Pairs of a cell: the integral of alpha (down + up) over the cell, exact (absorbed in all cells + transmitted + out of
# the front + reflected = incident to round-off).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, ELEMENTARY_CHARGE, K_B, PLANCK, STEFAN_BOLTZMANN

AM15G, BLACK_BODY, TABLE, SINGLE_WAVELENGTH = SPECTRA = ('am15g', 'black_body', 'table', 'single_wavelength')
SUN_TEMPERATURE = 5772.0                                        # K, nominal effective temperature (IAU 2015 B3)
SUN_SOLID_ANGLE = math.pi * (6.957e8 / 1.495978707e11) ** 2     # sr, nominal radius / astronomical unit: 6.794e-5
TRANSPARENT = -1
# sampling: every row of the spectrum and of the absorption tables is a node; between them at most this step
_LARGEST_STEP = 2e-9          # m
_LARGEST_RELATIVE_STEP = 2e-3   # of the wavelength, where that is longer (infrared)
_BLACK_BODY_START = 40.0      # h c / (lambda k T) of the first wavelength: e^-40 of the light is left out
_BLOCK_VALUES = 2_000_000     # float64 (cell, wavelength) values per block


@dataclass(frozen=True)
class AbsorptionCurve:
    """Absorption coefficient against wavelength [m], linear between the rows: extinction coefficients k (alpha = 4 pi k
    / lambda) or alpha [1/m] itself. Below the first wavelength its value, beyond the last one 0."""
    label: str
    wavelengths: np.ndarray
    values: np.ndarray
    extinction: bool

    def alpha(self, wavelength):
        """alpha [1/m] at wavelengths [m]."""
        value = np.interp(wavelength, self.wavelengths, self.values, right=0.0)
        return 4.0 * math.pi * value / wavelength if self.extinction else value

    @property
    def last_alpha(self) -> float:
        """alpha [1/m] of the last row."""
        return float(self.alpha(self.wavelengths[-1]))


def library_curve(name):
    """AbsorptionCurve of the library material `name` (its table of k); ValueError without one."""
    from ... import materials
    material = materials.REGISTRY.get(name)
    table = None if material is None else material.nk_table
    if table is None or not max(table.k) > 0.0:
        known = ', '.join(key for key, entry in materials.REGISTRY.items()
                          if entry.nk_table is not None and max(entry.nk_table.k) > 0.0)
        reason = ('is not in the library' if material is None else 'has no table of k' if table is None
                  else 'has a formula of the index without absorption')
        raise ValueError(f"material '{name}' {reason}: with absorption are {known}; or give absorption_table")
    return AbsorptionCurve(f"library '{name}'", np.array(table.wavelengths), np.array(table.k), True)


def table_curve(rows):
    """AbsorptionCurve of (wavelength [m], alpha [1/m]) rows."""
    wavelengths, values = sorted_columns(rows, 'absorption_table')
    return AbsorptionCurve('absorption_table', wavelengths, values, False)


def sorted_columns(rows, name):
    """(first column, second column) float64 of table rows; ValueError unless >= 2 rows, the first > 0 and increasing,
    the second >= 0."""
    columns = np.array(rows, dtype=np.float64).reshape(-1, 2).T
    if columns.shape[1] < 2 or not np.all(np.isfinite(columns)):
        raise ValueError(f'{name} needs at least 2 rows of finite numbers')
    if not (columns[0, 0] > 0.0 and np.all(np.diff(columns[0]) > 0.0)):
        raise ValueError(f'{name}: the wavelengths must be > 0 m and increase down the rows')
    if np.any(columns[1] < 0.0):
        raise ValueError(f'{name}: the second column must be >= 0')
    return columns[0], columns[1]


@dataclass(frozen=True)
class Spectrum:
    """Light on the lit face: per wavelength interval its middle [m], photons [1/(s m^2)] and power [W/m^2] (the
    intervals that can be absorbed), and the power of the whole spectrum [W/m^2]."""
    wavelength: np.ndarray
    photons: np.ndarray
    power: np.ndarray
    incident_power: float


def spectrum(kind, curves, *, incident_power=None, temperature=SUN_TEMPERATURE, solid_angle=SUN_SOLID_ANGLE, rows=None,
             wavelength=None, longest_wavelength=None) -> Spectrum:
    """Spectrum `kind` (SPECTRA) sampled for the AbsorptionCurves `curves`; incident_power [W/m^2]: the whole spectrum is
    scaled to it (None: as it is; needed for a single wavelength); rows: the table (wavelength [m], irradiance [W/m^3]);
    wavelength [m] of the single one; longest_wavelength [m]: an interval ends there. ValueError without light in the
    range of the curves."""
    longest = max(float(curve.wavelengths[-1]) for curve in curves)
    if kind == SINGLE_WAVELENGTH:
        if wavelength is None or incident_power is None:
            raise ValueError("spectrum 'single_wavelength' needs wavelength and incident_power")
        outside = [curve for curve in curves if not curve.wavelengths[0] <= wavelength <= curve.wavelengths[-1]]
        if outside:
            raise ValueError(f'the wavelength {wavelength:.6g} m is outside the absorption data of {outside[0].label}, '
                             f'{outside[0].wavelengths[0]:.6g} to {outside[0].wavelengths[-1]:.6g} m')
        power = np.array([float(incident_power)])
        return Spectrum(np.array([float(wavelength)]), power * wavelength / (PLANCK * C0), power, float(incident_power))
    if kind == BLACK_BODY:
        scale = PLANCK * C0 / (K_B * temperature)   # m
        start, total = scale / _BLACK_BODY_START, solid_angle / math.pi * STEFAN_BOLTZMANN * temperature ** 4
        nodes = np.array([start, max(start, longest)])

        def irradiance(at):
            return solid_angle * 2.0 * PLANCK * C0 ** 2 / (at ** 5 * np.expm1(scale / at))
    else:
        if kind == AM15G:
            from .solar_spectrum import am15_global
            nodes, density = am15_global()
        else:
            nodes, density = sorted_columns(rows, 'spectrum_table')
        total = float(np.sum(0.5 * (density[1:] + density[:-1]) * np.diff(nodes)))

        def irradiance(at):
            return np.interp(at, nodes, density)
    if not total > 0.0:
        raise ValueError('the spectrum has no light')
    extra = [curve.wavelengths for curve in curves] + ([] if longest_wavelength is None else [[longest_wavelength]])
    edges = np.unique(np.concatenate([nodes, *extra]))
    edges = edges[(edges >= nodes[0]) & (edges <= min(float(nodes[-1]), longest))]
    if edges.size < 2:
        raise ValueError(f'the spectrum ({nodes[0]:.4g} to {nodes[-1]:.4g} m) has no light in the range of the '
                         f'absorption data (up to {longest:.4g} m)')
    gaps = np.diff(edges)
    pieces = np.ceil(gaps / np.maximum(_LARGEST_STEP, _LARGEST_RELATIVE_STEP * edges[:-1]) - 1e-9).astype(np.int64)
    pieces = np.maximum(pieces, 1)
    first = np.repeat(np.cumsum(pieces) - pieces, pieces)
    step = np.repeat(gaps / pieces, pieces)
    lower = np.repeat(edges[:-1], pieces) + step * (np.arange(int(np.sum(pieces))) - first)
    middle, upper = lower + 0.5 * step, lower + step
    below, at, above = irradiance(lower), irradiance(middle), irradiance(upper)
    factor = 1.0 if incident_power is None else incident_power / total
    # Simpson: exact for a tabulated irradiance (linear between its rows) and its photons, E lambda / (h c)
    power = factor * step / 6.0 * (below + 4.0 * at + above)
    photons = factor * step / 6.0 * (below * lower + 4.0 * at * middle + above * upper) / (PLANCK * C0)
    return Spectrum(middle, photons, power, factor * total)


@dataclass(frozen=True)
class Optics:
    """Surfaces of the lit region per wavelength interval of a Spectrum: entering share 1 - R, R_b of the back, R_i of
    the front from inside, and whether a photon makes a pair (1 or 0)."""
    light: Spectrum
    entering: np.ndarray
    back: float
    front_inside: float
    pair_yield: np.ndarray


@dataclass
class Absorbed:
    """What became of the light, per lit area and as incident on it: absorbed photons of the wavelengths that make pairs
    [1/(s m^2)], in every absorbing material, and the power reflected (with what comes back out of the front) and
    transmitted [W/m^2]."""
    pairs: float
    reflected: float
    transmitted: float

    def add(self, share, pairs, reflected, transmitted):
        """Add a part of the lit area (its share) or of the spectrum."""
        self.pairs += share * pairs
        self.reflected += share * reflected
        self.transmitted += share * transmitted


def _passes(optics, block, depth):
    """(down amplitude D, up amplitude at the back D R_b exp(-T)) per incident photon of the wavelengths `block` behind
    the optical depth T."""
    down = optics.entering[block] / (1.0 - optics.back * optics.front_inside * np.exp(-2.0 * depth))
    return down, down * optics.back * np.exp(-depth)


def _balance(optics, block, depth, absorbed, share):
    """Book reflected and transmitted light of the wavelengths `block` behind the optical depth T and the pairs."""
    down, up = _passes(optics, block, depth)
    light = optics.light
    arriving = down * np.exp(-depth)
    leaving = up * np.exp(-depth) * (1.0 - optics.front_inside)
    taken = (down + up) * -np.expm1(-depth)
    absorbed.add(share, float(np.sum(taken * optics.pair_yield[block] * light.photons[block])),
                 float(np.sum((1.0 - optics.entering[block] + leaving) * light.power[block])),
                 float(np.sum(arriving * (1.0 - optics.back) * light.power[block])))


def _beyond(optics, absorbed):
    """Book the light beyond the absorption data: nothing is absorbed (reflection of the last interval)."""
    light = optics.light
    rest = max(light.incident_power - float(np.sum(light.power)), 0.0)
    if rest > 1e-12 * light.incident_power:
        down, up = _passes(optics, slice(-1, None), np.zeros(1))
        absorbed.add(1.0, 0.0, rest * float(1.0 - optics.entering[-1] + up[0] * (1.0 - optics.front_inside)),
                     rest * float(down[0] * (1.0 - optics.back)))


def column_generation(media, widths, areas, curves, optics):
    """Pairs per volume [1/(s m^3)] of every cell of a tensor mesh and the Absorbed light. media: (cells along the light
    from the lit side, columns) index into curves, TRANSPARENT elsewhere; widths [m] along the light; areas: lit area of
    each column (any unit). Columns without an absorbing cell are not lit."""
    patterns, column = np.unique(media, axis=1, return_inverse=True)
    column = column.ravel()
    lit = np.any(patterns != TRANSPARENT, axis=0)
    weights = np.bincount(column, areas, patterns.shape[1]) * lit
    weights = weights / np.sum(weights)
    light, rates, absorbed = optics.light, np.zeros(patterns.shape), Absorbed(0.0, 0.0, 0.0)
    _beyond(optics, absorbed)
    size = max(_BLOCK_VALUES // widths.size, 1)
    for start in range(0, light.wavelength.size, size):
        block = slice(start, start + size)
        alphas = np.stack([curve.alpha(light.wavelength[block]) for curve in curves]
                          + [np.zeros(light.wavelength[block].size)])   # the last row: TRANSPARENT (-1)
        pairs = light.photons[block] * optics.pair_yield[block]
        for index in np.flatnonzero(lit):
            thickness = alphas[patterns[:, index]] * widths[:, None]
            behind = np.cumsum(thickness, axis=0)
            depth = behind[-1]
            down, up = _passes(optics, block, depth)
            inside = np.exp(thickness - behind) * down
            if optics.back:
                inside += np.exp(behind - depth) * up
            inside *= -np.expm1(-thickness)
            rates[:, index] += inside @ pairs / widths
            _balance(optics, block, depth, absorbed, weights[index])
    return rates[:, column], absorbed


def mean_exponential(nodes):
    """Mean of exp(-t) over a simplex (line, triangle, tetrahedron) on which t is linear with the values nodes (...,
    corners) at its corners: (corners - 1)! times the divided difference of exp(-t). Accurate for equal, close and far
    apart corners."""
    nodes = np.sort(np.asarray(nodes, dtype=np.float64), axis=-1)
    return np.exp(-nodes[..., 0]) * _mean_from_corner(nodes - nodes[..., :1])


def _mean_from_corner(nodes):
    """mean_exponential of sorted nodes whose first is 0."""
    order = nodes.shape[-1] - 1
    if order == 0:
        return np.ones(nodes.shape[:-1])
    spread = nodes[..., -1]
    result = np.empty(spread.shape)
    close = spread <= 1.0
    if np.any(close):
        values = nodes[close][:, 1:]
        largest = float(np.max(values[:, -1]))
        # sum_k (-1)^k h_k(nodes) order! / (k + order)!, h_k the complete homogeneous symmetric polynomial
        rows = np.zeros((values.shape[0], order))   # h_k of the first 1, 2, ... nodes
        rows[:] = 1.0
        total, weight, bound, k = np.ones(values.shape[0]), 1.0, 1.0, 0
        while bound > 1e-17:
            k += 1
            weight /= -(k + order)
            bound *= largest / k
            running = 0.0
            for corner in range(order):
                running = running + values[:, corner] * rows[:, corner]
                rows[:, corner] = running
            total += weight * running
        result[close] = total
    far = ~close
    if np.any(far):
        values = nodes[far]
        if order == 1:
            result[far] = -np.expm1(-values[:, 1]) / values[:, 1]
        else:
            # [0 .. d] = ([0 .. d-1] - [1 .. d]) / (t_d - t_0) of the alternating-sign divided differences
            result[far] = order * (_mean_from_corner(values[:, :-1])
                                   - np.exp(-values[:, 1]) * _mean_from_corner(values[:, 1:] - values[:, 1:2])
                                   ) / values[:, -1]
    return result


def element_generation(depths, thickness, curve, optics):
    """Pairs per volume [1/(s m^3)] of elements from the depths [m] of their corners (elements, corners) in a region of
    `thickness` [m] of one material, the mean over each element, and the Absorbed light."""
    light, absorbed = optics.light, Absorbed(0.0, 0.0, 0.0)
    _beyond(optics, absorbed)
    corners = np.sort(np.clip(depths, 0.0, thickness), axis=1)
    _, first, element = np.unique(np.round(corners / thickness, 12), axis=0, return_index=True, return_inverse=True)
    corners, rates = corners[first], np.zeros(first.size)
    alpha = curve.alpha(light.wavelength)
    order = np.argsort(alpha)   # blocks of similar alpha: few series terms for the weak ones
    size = max(_BLOCK_VALUES // (corners.shape[1] * corners.shape[0]), 1)
    for start in range(0, alpha.size, size):
        block = order[start:start + size]
        depth = alpha[block] * thickness
        down, up = _passes(optics, block, depth)
        pairs = light.photons[block] * optics.pair_yield[block] * alpha[block]
        scaled = corners[:, None, :] * alpha[block][None, :, None]
        rates += mean_exponential(scaled) @ (down * pairs)
        if optics.back:
            rates += mean_exponential(depth[None, :, None] - scaled) @ (up * pairs)
        _balance(optics, block, depth, absorbed, 1.0)
    return rates[element.ravel()], absorbed


def light_warnings(kind, light, curves, longest_wavelength=None) -> list:
    """Texts about light the absorption data do not cover (kind: of SPECTRA)."""
    texts = []
    if kind == SINGLE_WAVELENGTH:
        return texts
    photons = float(np.sum(light.photons))
    for curve in curves:
        share = float(np.sum(light.photons[light.wavelength < curve.wavelengths[0]])) / photons
        if share > 0.01:
            texts.append(f'{100.0 * share:.2g} % of the photons are shorter than the absorption data of {curve.label} '
                         f'({curve.wavelengths[0]:.4g} m): they take its first value')
        end = float(curve.wavelengths[-1])
        if curve.last_alpha > 1e3 and (longest_wavelength is None or longest_wavelength > end):
            texts.append(f'the absorption data of {curve.label} end at {end:.4g} m with alpha = {curve.last_alpha:.3g} '
                         '1/m: longer waves count as not absorbed, the photocurrent is too low')
    return texts


@dataclass
class IlluminatedRegion:
    """An illumination feature on a DriftDiffusionCore: pairs per volume [1/(s m^3)] of every window cell / mesh element
    (at time factor 1; 0 in insulators and metals), lit area in the units of the core's volumes per length [m; m^2], the
    Absorbed light and the power of the spectrum [W/m^2]."""
    name: str
    rate: np.ndarray
    lit_area: float
    absorbed: Absorbed
    incident_power: float

    def report(self, core) -> dict:
        """ILLUMINATION_SCALARS values; the current of the pairs made in the free semiconductor of the core's inputs."""
        made = float(np.sum(core.site_generation(self.rate) * core.cell_area)) / self.lit_area
        if hasattr(core, 'element_sites'):
            pairs = np.sum(self.rate[core.elements] * np.sum(core.lumped, axis=1))
        else:
            pairs = np.sum(self.rate * core.cell_area)
        power = self.incident_power
        return {'absorbed_current_density': ELEMENTARY_CHARGE * float(pairs) / self.lit_area,
                'generated_current_density': ELEMENTARY_CHARGE * made, 'incident_power_density': power,
                'reflected_share': self.absorbed.reflected / power,
                'transmitted_share': self.absorbed.transmitted / power}


# scalars <prefix><illumination feature>: prefix -> key of IlluminatedRegion.report
ILLUMINATION_SCALARS = {f'{key}_': key for key in ('absorbed_current_density', 'generated_current_density',
                                                   'incident_power_density', 'reflected_share', 'transmitted_share')}


def illuminate(name, core, media, shade, makes_pairs, face, curves, optics) -> IlluminatedRegion:
    """Light entering the window of `core` through `face` ('x_lo' .. 'z_hi'). media: per window cell / mesh element the
    index into curves of the selected absorbing ones, TRANSPARENT elsewhere; shade: cells left out of the selection whose
    material absorbs; makes_pairs: the semiconductor cells (bool both). ValueError when the front of the absorbing region
    is not flat or lies in shade, and on element meshes unless the region is one material that fills a box."""
    axis, low = 'xyz'.index(face[0]), face.endswith('_lo')
    label = f"{core.label()}: illumination '{name}'"
    if not np.any(makes_pairs & (media != TRANSPARENT)):
        raise ValueError(f'{label}: no selected semiconductor cell absorbs')
    if optics.back * optics.front_inside >= 1.0:
        raise ValueError(f'{label}: back_reflectance and front_internal_reflectance are both 1: light that is not '
                         'absorbed would never leave')
    if hasattr(core, 'element_sites'):
        return _illuminate_elements(name, label, core, media, shade, axis, low, curves, optics)
    shape = core.shape
    along = (core.dx, core.dy, getattr(core, 'dz', None))[axis]
    step = 1 if low else -1

    def columns(values):
        """(cells along the light, columns) of a flat window array."""
        return np.moveaxis(np.asarray(values).reshape(shape), axis, 0)[::step].reshape(along.size, -1)

    media, shade, widths = columns(media), columns(shade), along[::step]
    absorbing = media != TRANSPARENT
    lit = np.any(absorbing, axis=0)
    front = np.argmax(absorbing, axis=0)[lit]
    if np.any(front != front[0]):
        raise ValueError(f'{label}: the front of the absorbing region is not flat as seen from {face}: '
                         f'{np.sum(widths[:front.min()]):.4g} to {np.sum(widths[:front.max()]):.4g} m behind it. Select '
                         'the part behind one flat front (light enters straight, so the rest stays dark)')
    last = along.size - 1 - np.argmax(absorbing[::-1], axis=0)
    shaded = np.any(shade & (np.arange(along.size)[:, None] <= last), axis=0) & lit
    if np.any(shaded):
        raise ValueError(f'{label}: in {100.0 * np.mean(shaded[lit]):.3g} % of the lit columns an absorbing material '
                         f'outside the selection lies between {face} and the end of the absorbing region: select it too '
                         '(its share of the light is then lost or used there), or leave the cells behind it out (they '
                         'are in its shadow)')
    volumes = columns(core.cell_area)
    areas = np.sum(volumes, axis=0) / np.sum(widths)
    rates, absorbed = column_generation(media, widths, areas, curves, optics)
    target = np.zeros(shape)
    np.moveaxis(target, axis, 0)[::step] = rates.reshape(np.moveaxis(target, axis, 0).shape)
    return IlluminatedRegion(name, np.where(makes_pairs, target.ravel(), 0.0), float(np.sum(areas[lit])), absorbed,
                             optics.light.incident_power)


def _illuminate_elements(name, label, core, media, shade, axis, low, curves, optics):
    """illuminate on a triangle or tetrahedron mesh."""
    mesh, window = core.mesh, core.elements
    nodes = (mesh.tets if hasattr(mesh, 'tets') else mesh.triangles)[window]
    points, chosen = mesh.points[nodes], media[window]
    absorbing = chosen != TRANSPARENT
    used = np.unique(chosen[absorbing])
    if used.size > 1:
        raise ValueError(f'{label}: {", ".join(curves[index].label for index in used)} in one selection on a mesh of '
                         'triangles or tetrahedra: one absorbing material there, or a tensor mesh for a stack')
    corner_low, corner_high = points[absorbing].min(axis=(0, 1)), points[absorbing].max(axis=(0, 1))
    size = corner_high - corner_low
    edges = points[absorbing][:, 1:] - points[absorbing][:, :1]
    volumes = np.abs(np.linalg.det(edges)) / math.factorial(edges.shape[1])
    if abs(float(np.sum(volumes)) / float(np.prod(size)) - 1.0) > 1e-6:
        raise ValueError(f'{label}: on a mesh of triangles or tetrahedra the absorbing region must be one box with sides '
                         f'along the axes; it fills {100.0 * np.sum(volumes) / np.prod(size):.4g} % of its box. Select '
                         'the lit box (draw it as an object), or use a tensor mesh')
    centres = points.mean(axis=1)
    beside = np.all([(centres[:, other] > corner_low[other]) & (centres[:, other] < corner_high[other])
                     for other in range(size.size) if other != axis], axis=0)
    ahead = centres[:, axis] < corner_low[axis] if low else centres[:, axis] > corner_high[axis]
    if np.any(shade[window] & beside & ahead):
        raise ValueError(f'{label}: an absorbing material outside the selection lies in front of the absorbing region: '
                         'the light does not reach it unchanged')
    along = points[absorbing][:, :, axis]
    depths = along - corner_low[axis] if low else corner_high[axis] - along
    rates, absorbed = element_generation(depths, float(size[axis]), curves[used[0]], optics)
    target = np.zeros(mesh.n_elements)
    target[window[absorbing]] = rates
    lit_area = float(np.sum(core.lumped[absorbing])) / float(size[axis])
    return IlluminatedRegion(name, target, lit_area, absorbed, optics.light.incident_power)
