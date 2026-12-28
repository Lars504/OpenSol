"""What the mesh at sharp edges of the solid misses of the light's pull on a superfluid film: exponent of the field at
an edge, its strength from the solved field, the missing part of the pull. Host numpy, scipy inside functions."""
# Field at an edge. Close to it (r << wavelength / index) the field across the edge is E = -grad(r^nu f(theta)), the
# component along it stays finite. With (a, b) = (f, eps f' / nu): E_r = -nu r^(nu-1) a and D_theta = -nu r^(nu-1) b,
# both continuous from sector to sector, and a sector of angle w maps
#   (a, b) -> (a cos nu w + b sin(nu w) / eps, b cos nu w - a eps sin nu w).
# All sectors around the edge must give (a, b) back: their product (determinant 1) has the trace 2. The smallest such nu
# in (0, 1) counts; for one solid of angle alpha it is the root of
#   sin(pi nu) = |D sin(nu (pi - alpha))|,   D = (eps_s - eps_a) / (eps_s + eps_a)
# (90 deg: 0.722 silicon, 0.887 silica, 2/3 a perfect conductor); a smooth surface has nu = 1. The pull per area of the
# film (optics header) goes as K r^(2 nu - 2): its integral K h^(2 nu - 1) / (2 nu - 1) is finite, but elements of size
# h miss a share of it that falls only as h^(2 nu - 1). Frequencies converge twice as fast and hide it.
#
# Strength. On the film faces at the edge E_r and D_n of the solved field are r^(nu-1) a_k (a, b)_face: the projection
# on that pattern over all faces (between equal faces: their mean, which drops the other parity) gives a_k at each
# distance. In the elements at the edge a_k r^(nu-1) is a polynomial: too small next to the edge, right within a few %
# in the outer half (_OUTER, any size). So K comes from there, and
#   missing = K h^(2 nu - 1) / (2 nu - 1) - what the samples of these elements add up to.
# Silicon disk (R 2 um, 0.22 um thick, light order 13): 40 nm elements 29 % estimated, 28 % true; 80 nm 43 and 41 %;
# solved + missing stays within 3 % from 40 to 1e-2 nm. On a small disk (R 1 um, order 5) the estimate is 20 to 35 % too
# large for elements of 13 to 50 nm. So nothing is corrected with it: on a film of thickness d the values at the wall do
# not hold for r < d either, and there the true round edge decides (`near`).
#
# Tetrahedra: the same per length of a mesh edge, from the faces that share it; a sum over the rule of a triangle with
# weights / (1 - r / h) is an integral over r. Corners where edges meet are left out, and edges on a side of the
# drawing.
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ...core.constants import EPS0
from .filling import place_text
from .optics import THIN_FILM_ERROR, element_permittivity

EDGE_ERROR = 0.05             # estimated error of a pull from which on a warning follows
SHARP = 0.9                   # nu below which an edge counts: silica 90 deg, silicon turning by 21 deg or more
_FLAT = math.cos(math.radians(15.0))   # two faces of one solid that turn by less are not even looked at
_AIM = 0.9                    # x EDGE_ERROR: what the element size a warning names should leave
_SMALLEST = 1e-10             # [m] element size below which a warning does not send anybody
_LISTED = 0.1                 # edges with less than this x the largest missing part are not named
_OUTER = (0.4, 0.8)           # r / h of the samples that give the strength
_SAME = 1e-3                  # relative difference of permittivities that count as one material


@dataclass(frozen=True, eq=False)
class EdgeErrors:
    """The sharp edges of a film under one light resonance, k nodes of an outline or mesh edges in 3D."""
    places: np.ndarray        # (k, d) [m]
    sizes: np.ndarray         # (k,) [m] element size across the edge
    exponents: np.ndarray     # (k,) nu
    missing: np.ndarray       # (k,) [rad/s/m] missing shift of the light per thickness change at the edge (closed form,
    #                           forward; half of it scatters); nan: a metal or a combination without finite pull
    near: np.ndarray          # (k,) [rad/s/m] shift from within one film thickness of a sharp edge, thin film
    dofs: np.ndarray          # (k, n) film dofs and (n,) shares: the mean of a film field over the edge
    shares: np.ndarray

    def __len__(self) -> int:
        return len(self.sizes)

    def on_edges(self, fields) -> np.ndarray:
        """(k, ...) mean over each edge of film fields (n_dofs, ...)."""
        return np.tensordot(self.shares, np.asarray(fields)[self.dofs], axes=(0, 1))

    def relative(self, motion, value) -> np.ndarray:
        """(...) estimated relative error of solved shifts value (...) [rad/s] of a film that moves by motion (k, ...)
        [m] at the edges; 0 for a value without missing part, nan where an edge is not known."""
        lost = np.tensordot(self.missing, motion, axes=(0, 0))
        size = np.maximum(np.abs(value), np.abs(value + lost))
        return np.where(lost == 0.0, 0.0, np.abs(lost) / np.where(size > 0.0, size, 1.0))

    def messages(self, parts, thickness) -> list:
        """[(level, text)] on parts (name of a result, motion (k,) of the film at the edges, solved shift): a warning
        with the remedy from EDGE_ERROR on, a note where the pull stands or falls with the shape of the edge."""
        if not len(self):
            return []
        if np.isnan(self.missing).any():
            unknown = int(np.isnan(self.missing).argmax())
            return [('info', f'the solid has a sharp edge near {place_text(self.places[unknown])} between materials (a '
                             'metal) whose field there is not estimated: what the mesh misses of the light at the '
                             'edges (edge_error) is not known. Refine the mesh there and compare')]
        errors = [float(self.relative(motion, value)) for _, motion, value in parts]
        worst = int(np.argmax(errors))
        name, motion, value = parts[worst]
        lost, refined = np.abs(self.missing * motion), value + (self.missing * motion).sum()
        near = abs((self.near * motion).sum() / refined) if refined else 0.0
        shape = (f'About {min(near, 1.0):.0%} of {name} comes from within one film thickness ({thickness:.3g} m) of '
                 'sharp edges, where the film is no longer thin: only an edge drawn with its real radius gets that '
                 'part right')
        if errors[worst] < EDGE_ERROR:
            return [('info', shape)] if near > THIN_FILM_ERROR else []
        edge = int(lost.argmax())
        listed = np.flatnonzero(lost >= _LISTED * lost[edge])
        shrink = (_AIM * EDGE_ERROR / errors[worst]) ** (1.0 / (2.0 * self.exponents - 1.0))
        wanted = float((self.sizes * shrink)[listed].min())
        digit = 10.0 ** math.floor(math.log10(wanted))
        wanted = float(f'{math.floor(wanted / digit) * digit:.1g}')
        if wanted < _SMALLEST:
            remedy = f'no element size above {_SMALLEST:g} m is enough'
        elif self.places.shape[1] == 2:
            points = ', '.join(f'[{x:.7g}, {y:.7g}, {wanted:g}]' for x, y in self.places[listed])
            remedy = f'mesh size_points [{points}] with h_min {wanted:g}'
        else:
            remedy = f'elements of about {wanted:g} m along them (mesh size_points or refinements, h_min)'
        rated = ' and '.join(f'{part[0]} is off by about {error:.0%}' for part, error in zip(parts, errors)
                             if error >= EDGE_ERROR)
        return [('warning', f'the light peaks at sharp edges of the solid, most near {place_text(self.places[edge])}, '
                            f'and elements of {self.sizes[edge]:.2g} m there miss part of it: {rated}. Remedy: draw '
                            f'the edges with their real radius, or for ideally sharp ones {remedy}'
                            + (f'. {shape}' if near > THIN_FILM_ERROR else ''))]


def _turned(state, exponent, width, eps):
    c, s = math.cos(exponent * width), math.sin(exponent * width)
    return state[0] * c + state[1] * s / eps, state[1] * c - state[0] * eps * s


@lru_cache(maxsize=4096)
def edge_field(widths, permittivities, stops) -> tuple:
    """(nu, ((a, b), ..) at the angles `stops`) of the sectors `widths` [rad] (sum 2 pi) in this order, module header;
    nu = 1 with no patterns: no singular field; nan where a permittivity is not positive."""
    if min(permittivities) <= 0.0:
        return math.nan, ()

    def around(exponent):
        columns = [(1.0, 0.0), (0.0, 1.0)]
        for width, eps in zip(widths, permittivities):
            columns = [_turned(column, exponent, width, eps) for column in columns]
        return columns

    def excess(exponent):
        first, second = around(exponent)
        return first[0] + second[1] - 2.0
    grid = np.linspace(0.01, 0.999, 200)
    above = np.flatnonzero(np.array([excess(value) for value in grid]) > 0.0)
    if not above.size or above[0] == 0:
        return (1.0 if not above.size else math.nan), ()
    from scipy.optimize import brentq
    exponent = float(brentq(excess, grid[above[0] - 1], grid[above[0]]))
    first, second = around(exponent)
    # (M - 1) x = 0 from its larger row
    rows = (first[0] - 1.0, second[0]), (first[1], second[1] - 1.0)
    scale = max(permittivities)
    row = max(rows[0], (rows[1][0] / scale, rows[1][1] / scale), key=lambda pair: abs(pair[0]) + abs(pair[1]) * scale)
    start, found = (-row[1], row[0]), []
    for stop in stops:
        state, angle = start, 0.0
        for width, eps in zip(widths, permittivities):
            part = min(max(stop - angle, 0.0), width)
            state, angle = _turned(state, exponent, part, eps), angle + width
        found.append(state)
    return exponent, tuple(found)


class _Facets:
    """Film facets by the edge (ridge) they end at; every facet has one row per ridge."""

    def __init__(self, space, facets):
        mesh = space.mesh
        if space.kind == 'outline':
            nodes = np.asarray(mesh.edges)[facets].astype(np.int64)
            self.cells, columns = np.asarray(mesh.triangles), ((0,), (1,), (2,))
            self.cell_ridges = self.cells
            ridges, tips, starts = nodes, nodes[:, ::-1], nodes
        else:
            from ...fem.dofs3d import face_entities
            from ...fem.elements3d import LOCAL_EDGES
            nodes = np.asarray(mesh.faces)[facets].astype(np.int64)
            self.cells, columns = np.asarray(mesh.tets), LOCAL_EDGES
            self.cell_ridges = np.asarray(mesh.element_edges)
            ridges = (face_entities(mesh, 2, facets)[:, 3:] - mesh.n_points)[:, ::-1]    # opposite to nodes a, b, c
            tips, starts = nodes, nodes[:, [1, 0, 0]]
        self.columns, self.points, self.count = columns, np.asarray(mesh.points), nodes.shape[1]
        self.facet = np.repeat(np.arange(len(facets)), self.count)
        self.ids, self.ridge = np.unique(ridges.ravel(), return_inverse=True)
        self.start = np.zeros(len(self.ids), dtype=np.int64)
        self.start[self.ridge] = starts.ravel()
        self.along = None
        if space.kind != 'outline':
            ends = self.points[np.asarray(mesh.edges)[self.ids]]
            self.along = ends[:, 1] - ends[:, 0]
            self.lengths = np.linalg.norm(self.along, axis=1)
            self.along = self.along / self.lengths[:, None]
        self.away = self._across(self.points[tips.ravel()], self.ridge)      # from the ridge to the far node, across it
        self.heights = np.linalg.norm(self.away, axis=1)
        self.away /= self.heights[:, None]

    def _across(self, points, ridge) -> np.ndarray:
        away = points - self.points[self.start[ridge]]
        if self.along is None:
            return away
        along = self.along[ridge]
        return away - (away * along).sum(axis=1)[:, None] * along

    def sectors(self) -> tuple:
        """(ridge, element, start angle, width) of every element around every ridge; angles from the ridge's first
        facet, `second` the direction at 90 deg to it."""
        axis = np.zeros((len(self.ids), self.points.shape[1]))
        axis[self.ridge[::-1]] = self.away[::-1]
        self.second = (np.stack([-axis[:, 1], axis[:, 0]], axis=1) if self.along is None
                       else np.cross(self.along, axis))
        self.axis = axis
        element, local = np.nonzero(np.isin(self.cell_ridges, self.ids))
        ridge = np.searchsorted(self.ids, self.cell_ridges[element, local])
        others = np.array([[node for node in range(self.cells.shape[1]) if node not in own] for own in self.columns])
        nodes = self.cells[element[:, None], others[local]]
        first, second = (self.angle(self._across(self.points[nodes[:, side]], ridge), ridge) for side in (0, 1))
        turn = np.mod(second - first, 2.0 * np.pi)
        width = np.minimum(turn, 2.0 * np.pi - turn)
        return ridge, element, np.where(turn <= np.pi, first, second), width

    def angle(self, directions, ridge) -> np.ndarray:
        """[0, 2 pi) of directions across the ridges."""
        value = np.arctan2((directions * self.second[ridge]).sum(axis=1), (directions * self.axis[ridge]).sum(axis=1))
        value = np.mod(value, 2.0 * np.pi)
        return np.where(value > 2.0 * np.pi - 1e-9, 0.0, value)


def _merged(starts, widths, eps) -> tuple:
    """(widths, permittivities) of the sectors in order, neighbours of one material as one."""
    result = []
    for number in np.argsort(starts):
        if result and abs(eps[number] - result[-1][1]) <= _SAME * abs(result[-1][1]):
            result[-1][0] += widths[number]
        else:
            result.append([widths[number], eps[number]])
    return tuple(round(width, 7) for width, _ in result), tuple(float(f'{value:.6g}') for _, value in result)


def edge_errors(solver, optical, samples) -> EdgeErrors:
    """EdgeErrors of the light `samples` (optics.SurfaceOpticalSamples, one per film facet) of a solved light model."""
    space, permittivity = solver.static_space, element_permittivity(samples, optical)
    facets = _Facets(space, samples.facets)
    n_ridges = len(facets.ids)
    ridge, element, start, width = facets.sectors()
    eps = permittivity[element]
    closed = np.abs(np.bincount(ridge, width, minlength=n_ridges) - 2.0 * np.pi) < 1e-6
    low, high = np.full(n_ridges, np.inf), np.full(n_ridges, -np.inf)
    np.minimum.at(low, ridge, eps)
    np.maximum.at(high, ridge, eps)
    several = np.bincount(ridge, (np.abs(eps - low[ridge]) > _SAME * np.abs(low[ridge]))
                          & (np.abs(eps - high[ridge]) > _SAME * np.abs(high[ridge])), minlength=n_ridges) > 0
    count = np.bincount(facets.ridge, minlength=n_ridges)
    normals = samples.normals.mean(axis=1)[facets.facet]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    summed = np.zeros((n_ridges, normals.shape[1]))
    np.add.at(summed, facets.ridge, normals)
    flat = (count == 2) & ((summed ** 2).sum(axis=1) >= 2.0 + 2.0 * _FLAT) & ~several      # |n1 + n2|^2 = 2 + 2 cos
    looked = np.flatnonzero(closed & ~flat & (high > low))
    order, own = np.argsort(ridge, kind='stable'), np.argsort(facets.ridge, kind='stable')
    first, first_own = np.searchsorted(ridge[order], np.arange(n_ridges + 1)), np.concatenate([[0], np.cumsum(count)])
    film, angles = _FilmField(samples, facets), facets.angle(facets.away, facets.ridge)
    thickness = float(solver.profile.maximum)
    found = []
    for number in looked:
        around, faces = order[first[number]:first[number + 1]], own[first_own[number]:first_own[number + 1]]
        exponent, patterns = edge_field(*_merged(start[around], width[around], eps[around]),
                                        tuple(np.round(angles[faces], 7).tolist()))
        if exponent >= SHARP:
            continue
        sizes = facets.heights[faces]
        missing = near = math.nan
        if exponent > 0.5 and patterns:
            theta = angles[faces, None]
            outward = -np.sin(theta) * facets.axis[number] + np.cos(theta) * facets.second[number]     # theta direction
            missing, near = film.pull(faces, np.array(patterns), (outward * normals[faces]).sum(axis=1), sizes,
                                      exponent, thickness)
        found.append((number, float(sizes.max()), exponent, missing, near))
    numbers = np.array([row[0] for row in found], dtype=np.int64)
    sizes, exponents, missing, near = np.array([row[1:] for row in found], dtype=np.float64).reshape(-1, 4).T
    ids = facets.ids[numbers]
    if facets.along is None:
        places = facets.points[ids]
        scale = 2.0 * np.pi * (places[:, 0] - float(space.mesh.window[0]))
        entities, shares = ids[:, None], np.ones(1)
    else:
        ends = np.asarray(space.mesh.edges)[ids].astype(np.int64)
        places, scale = facets.points[ends].mean(axis=1), facets.lengths[numbers]
        entities, shares = ends, np.full(2, 0.5)
        if space.order == 2:
            entities, shares = np.column_stack([ends, facets.points.shape[0] + ids]), np.array([1.0, 1.0, 4.0]) / 6.0
    scale = scale * (-0.5 * samples.omega * EPS0 * (1.0 / complex(samples.energy)).real)
    return EdgeErrors(places=places, sizes=sizes, exponents=exponents, missing=missing * scale, near=near * scale,
                      dofs=np.searchsorted(space.dof_entities, entities), shares=shares)


def no_edges(samples) -> EdgeErrors:
    """EdgeErrors without an edge: of a pull that no solved field gives."""
    none = np.zeros(0)
    return EdgeErrors(places=np.zeros((0, samples.points.shape[-1])), sizes=none, exponents=none, missing=none,
                      near=none, dofs=np.zeros((0, 1), dtype=np.int64), shares=np.ones(1))


class _FilmField:
    """The light's samples on the film facets, seen from the ridges."""

    def __init__(self, samples, facets):
        reference, self.samples, self.facets = samples.reference, samples, facets
        if reference.ndim == 1:                                                  # row 0 of a facet: its lower node
            self.distance = np.stack([reference, 1.0 - reference])
            keys = [np.zeros_like(reference)] * 2
        else:
            self.distance = reference.T
            keys = [reference[:, 1], reference[:, 0], reference[:, 0]]           # share of the lower node of the ridge
        self.order = [np.lexsort((np.round(key, 9), np.round(distance, 9)))
                      for key, distance in zip(keys, self.distance)]
        self.rule = self._rule()
        self.steps = samples.eps_helium - samples.eps_ambient, 1.0 / samples.eps_ambient - 1.0 / samples.eps_helium

    def _rule(self):
        """(q,) weights over r / h, equal for all facets, in the order of row 0."""
        if self.samples.reference.ndim == 1:
            return 0.5 * np.polynomial.legendre.leggauss(len(self.samples.reference))[1]
        from ...fem.quadrature3d import triangle_face_rule
        for degree in range(1, 7):
            points, rule = triangle_face_rule(degree)
            if points.shape == self.samples.reference.shape and np.allclose(points, self.samples.reference):
                share = (rule / (1.0 - points[:, 0]))[self.order[0]]
                return share / share.sum()
        raise RuntimeError('superfluid film: the light was sampled with an unknown rule on the film faces')

    def pull(self, faces, patterns, senses, sizes, exponent, thickness) -> tuple:
        """(missing, within `thickness` of the edge) integral over r of the bracket B [V^2/m^2 m] of the ridge's film
        `faces` (rows of _Facets); patterns (f, 2) of edge_field, senses (f,): sign of n . e_theta."""
        samples, facets = self.samples, self.facets
        rows, local = facets.facet[faces], faces % facets.count
        order = np.array([self.order[side] for side in local])
        distance = np.array([self.distance[side][own] for side, own in zip(local, order)])[0]
        tangential = np.take_along_axis(samples.tangential[rows], order[..., None], axis=1)
        if samples.azimuthal_order is None:
            radial = (tangential * facets.away[faces][:, None]).sum(axis=-1)
        else:
            normal = samples.normals[rows].mean(axis=1)
            radial = tangential[..., 0] * np.sign(normal[:, :1] * facets.away[faces][:, 1:]
                                                  - normal[:, 1:] * facets.away[faces][:, :1])
        across = np.take_along_axis(samples.normal[rows], order, axis=1) * np.sign(senses)[:, None]
        power = (sizes[:, None] * distance) ** (1.0 - exponent)
        weights = np.array(self.steps)[None] * patterns                                                  # (f, 2)
        shares = (weights * patterns).sum(axis=1)                                 # of each face in the bracket
        strength = (power * (weights[:, :1] * radial + weights[:, 1:] * across)).sum(axis=0) / shares.sum()
        squares = np.abs(strength) ** 2
        outer = (distance > _OUTER[0]) & (distance < _OUTER[1])
        steepness = 2.0 * exponent - 1.0
        held = float((self.rule * squares * distance ** (steepness - 1.0)).sum())
        level = float((self.rule * squares)[outer].sum() / self.rule[outer].sum())
        spread = shares * sizes ** steepness
        return (float(spread.sum()) * (level / steepness - held),
                float(shares.sum()) * level * thickness ** steepness / steepness)
