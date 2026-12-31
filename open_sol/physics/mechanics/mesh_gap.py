"""The gap between a tetrahedra solid and samples of light that lie on another mesh of the same drawing: which body a
sample belongs to, the nearest point of the solid for one that fell between the two surfaces, and the share of the
light that found none (host numpy, scipy inside functions)."""
# Two meshes replace a curved surface by different facets, so samples on the facets of one lie beside those of the
# other: a few nm out of the solid, or as far inside it. Point location alone calls the first ones "no solid" (their
# motion counted 0: up to half of the moving-boundary coupling was gone, on every mesh size) and cannot see the others.
# Body of a sample: that of the optical element it was taken from, by the name of its region (both meshes tag every
#   element with the last object that holds it). A region is stiff or void where the solid's elements of it are all one
#   or the other (PURE); a mixed or unknown one is asked at the centroid of the optical element, far from any surface
#   against the gap. A sample of a body the solid leaves out stays without motion, however near the solid is.
# Reach: the facets of a surface of curvature radius R and size h leave it by their sagitta ~ h^2 / (8 R). It is taken
#   from the bend between neighbouring facets, sum over the edges e of a triangle of h_e^2 kappa_e / 8 with h_e the
#   height on e and kappa_e = bend / distance of the two centroids; a bend above CREASE is an edge of the drawing. The
#   gap is at most the sum of both sagittas (their maximum when both surfaces bend the same way): it shrinks as h^2, and
#   flat faces allow round-off only. A node passes the largest sagitta around it on to all its facets (at a face of the
#   window a facet has no neighbour).
# A sample of the solid beyond the reach found nothing: `lost`. The cells of a Yee grid carry no region, but they are
#   painted by the exact shape at their centres: the reach is the sagitta of the solid's facets alone, and the
#   permittivity tells the bodies apart (cell_media). A cell beyond UNSURE x the reach belongs to no solid; one between
#   the two counts as lost where its medium is mostly found in the solid.
# Light from a file (em3d.saved_light): the names of its regions are those of another drawing. A region whose name the
#   solid's mesh has too is matched by it; any other belongs to the solid when at least INSIDE of its light lies in it
#   (label STIFF: the outer surface of the whole solid counts), to none when it is empty space or at most OUTSIDE does,
#   else each element is asked. Empty space of the file inside the solid tells that the two do not draw the same body.
# Everything here runs for samples that point location lost, and only on two meshes: one mesh stays bit-identical.
import math
from dataclasses import dataclass

import numpy as np

CREASE = math.radians(65.0)   # a larger bend between two facets is an edge of the drawing (a hexagon still a circle)
ROUND_OFF = 1e-6              # reach on flat surfaces, share of the element sizes
UNSURE = 2.0                  # cells of a grid farther than this x the reach lie outside the solid
OWN_MEDIUM, SHARED_MEDIUM = 0.5, 0.05  # share of the cells of a permittivity inside the solid: its own / also its own
PURE = 0.99                   # share of a region's elements that makes it stiff (1 - PURE: void)
WARN_SHARE, LIMIT_SHARE = 1e-3, 0.02   # share of the light at the solid's surface or inside it left without motion
VOID, UNKNOWN, STIFF = -2, -3, -4   # labels beside the region numbers (>= -1); STIFF: of the solid, no region known
INSIDE, OUTSIDE = 0.5, 0.05   # share of the light of a region of another model in the solid: of the solid / not
_PAIR_CHUNK = 1 << 13         # samples per block of (sample, facet) pairs


def _heights(points, faces) -> tuple:
    """(heights (m, 3) on the edges (0, 1), (0, 2), (1, 2), unit normals (m, 3)) of triangles."""
    corners = points[faces]
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    normals = np.cross(first, second)
    doubled = np.linalg.norm(normals, axis=1)
    lengths = np.stack([np.linalg.norm(first, axis=1), np.linalg.norm(second, axis=1),
                        np.linalg.norm(second - first, axis=1)], axis=1)
    return doubled[:, None] / lengths, normals / doubled[:, None]


def node_sagittas(points, faces) -> np.ndarray:
    """(n_points,) how far the smooth surface the triangles `faces` (m, 3; ascending nodes, any orientation) stand for
    may leave them around each node [m] (header); 0 at the other nodes and on flat surfaces."""
    result = np.zeros(len(points))
    if not len(faces):
        return result
    faces = np.asarray(faces, dtype=np.int64)
    heights, normals = _heights(points, faces)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [1, 2]]])
    keys = edges[:, 0] * len(points) + edges[:, 1]
    order = np.argsort(keys, kind='stable')
    pairs = np.flatnonzero(np.diff(keys[order]) == 0)           # several facets on one edge: each with the next one
    first, second = order[pairs], order[pairs + 1]
    count = len(faces)
    flat = heights.T.reshape(-1)
    cosine = np.abs(np.einsum('pc,pc->p', normals[first % count], normals[second % count]))
    bend = np.arccos(np.minimum(cosine, 1.0))
    curvature = np.where(bend < CREASE, 3.0 * bend / (flat[first] + flat[second]), 0.0)
    sagittas = np.bincount(np.concatenate([first, second]) % count, minlength=count,
                           weights=np.concatenate([flat[first], flat[second]]) ** 2 * np.tile(curvature, 2) / 8.0)
    np.maximum.at(result, faces.reshape(-1), np.repeat(sagittas, 3))
    return result


def nearest_on_triangles(points, corners) -> tuple:
    """(distances (p,) [m], barycentrics (p, 3)) of the point of each triangle (p, 3, 3) nearest to its point (p, 3)."""
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    away = points - corners[:, 0]
    g11, g12, g22 = (np.einsum('mc,mc->m', a, b) for a, b in ((first, first), (first, second), (second, second)))
    p1, p2 = np.einsum('mc,mc->m', first, away), np.einsum('mc,mc->m', second, away)
    determinant = g11 * g22 - g12 ** 2
    u, v = (g22 * p1 - g12 * p2) / determinant, (g11 * p2 - g12 * p1) / determinant
    barycentric = np.stack([1.0 - u - v, u, v], axis=1)
    distance = np.where((barycentric >= 0.0).all(axis=1),
                        np.linalg.norm(away - u[:, None] * first - v[:, None] * second, axis=1), np.inf)
    for start, end in ((0, 1), (0, 2), (1, 2)):
        side = corners[:, end] - corners[:, start]
        from_start = points - corners[:, start]
        along = np.clip(np.einsum('mc,mc->m', from_start, side) / np.einsum('mc,mc->m', side, side), 0.0, 1.0)
        reach = np.linalg.norm(from_start - along[:, None] * side, axis=1)
        nearer = np.flatnonzero(reach < distance)
        distance[nearer] = reach[nearer]
        barycentric[nearer] = 0.0
        barycentric[nearer, start], barycentric[nearer, end] = 1.0 - along[nearer], along[nearer]
    return distance, barycentric


@dataclass(frozen=True, eq=False)
class Nearest:
    """What SolidSurface.nearest found per sample: the owning stiff element (-1: no facet near), the reference
    coordinates of the surface point there (under the element's own map), its distance [m] (0 up to round-off) and the
    reach [m] (header)."""
    elements: np.ndarray
    reference: np.ndarray
    distance: np.ndarray
    reach: np.ndarray

    @property
    def close(self) -> np.ndarray:
        """Bool: within the reach, so the sample lies in the gap."""
        return (self.elements >= 0) & (self.distance <= self.reach)

    @property
    def unsure(self) -> np.ndarray:
        """Bool: beyond the reach, but too near for a sample of another body."""
        return (self.elements >= 0) & ~self.close & (self.distance <= UNSURE * self.reach)


class SolidSurface:
    """The faces that bound the stiff elements (bool per element) of a TetrahedronMesh, per region of the solid;
    curved: the solid's fields follow the P2 map of curved elements."""

    def __init__(self, mesh, solid, curved=False):
        from ...fem.elements3d import LOCAL_FACES
        self.mesh = mesh
        self.curved = bool(curved) and bool(mesh.curved)
        self.labels = np.where(solid, mesh.region, VOID)                            # region of a stiff element
        pairs = mesh.face_elements.astype(np.int64)
        labels = np.where(pairs >= 0, self.labels[np.maximum(pairs, 0)], VOID)
        rows, sides = np.nonzero((labels != VOID) & (labels != labels[:, ::-1]))
        self.faces = mesh.faces[rows].astype(np.int64)
        self.owners = pairs[rows, sides]
        self.label = labels[rows, sides]
        self.open = labels[rows, 1 - sides] == VOID                                 # not between two stiff regions
        self.sagittas = node_sagittas(mesh.points, np.unique(self.faces, axis=0))[self.faces].max(axis=1)
        corners = mesh.points[self.faces]
        self.centres = corners.mean(axis=1)
        self.radii = np.linalg.norm(corners - self.centres[:, None], axis=2).max(axis=1)
        local = np.argmax(mesh.element_faces[self.owners] == rows[:, None], axis=1)
        self.local_nodes = np.asarray(LOCAL_FACES)[local]                           # of the face in its owner

    def nearest(self, points, sagittas, sizes, labels=None) -> Nearest:
        """Nearest of samples (p, 3) [m] with the sagittas and sizes (p,) [m] of the facets they were taken from;
        labels (p,): the region whose surface counts (UNKNOWN or None: the outer surface of the whole solid)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        count = len(points)
        found = Nearest(np.full(count, -1, dtype=np.int64), np.zeros((count, 3)), np.full(count, np.inf),
                        np.zeros(count))
        labels = np.full(count, UNKNOWN) if labels is None else np.asarray(labels)
        for label in np.unique(labels):
            rows = np.flatnonzero(labels == label)
            facets = np.flatnonzero(self.open if label == UNKNOWN else self.label == label)
            for start in range(0, len(rows) if len(facets) else 0, _PAIR_CHUNK):
                self._search(points, sagittas, sizes, rows[start:start + _PAIR_CHUNK], facets, found)
        return found

    def _search(self, points, sagittas, sizes, rows, facets, found) -> None:
        """Fill `found` at the samples `rows` from the given facets: pairs by k-d trees of samples and facets of like
        extent (octaves), so that a large facet far away costs no pairs among the small ones."""
        from scipy.spatial import cKDTree
        margins = UNSURE * (sagittas[rows] + ROUND_OFF * sizes[rows])
        extents = self.radii[facets] * (1.0 + 2.0 * UNSURE * ROUND_OFF) + UNSURE * self.sagittas[facets]
        smallest = float(extents.min())
        near = [[], []]
        for own, own_reach in _octaves(margins, smallest):
            tree = cKDTree(points[rows[own]])
            for other, reach in _octaves(extents, smallest):
                pairs = tree.sparse_distance_matrix(cKDTree(self.centres[facets[other]]), own_reach + reach,
                                                    output_type='ndarray')
                near[0].append(own[pairs['i']])
                near[1].append(other[pairs['j']])
        sample, facet = rows[np.concatenate(near[0])], facets[np.concatenate(near[1])]
        if not sample.size:
            return
        distance, shares = nearest_on_triangles(points[sample], self.mesh.points[self.faces[facet]])
        weights = np.zeros((len(facet), 4))
        np.put_along_axis(weights, self.local_nodes[facet], shares, axis=1)
        if self.curved:   # the curved facets themselves, those that can be the nearest one by their sagitta
            from ...fem.curved3d import p2_geometry
            least = np.full(len(points), np.inf)
            np.minimum.at(least, sample, distance + self.sagittas[facet])
            kept = np.flatnonzero(distance - self.sagittas[facet] <= least[sample])
            sample, facet, weights = sample[kept], facet[kept], weights[kept]
            place = p2_geometry(self.mesh, self.owners[facet], weights[:, None, 1:])[0][:, 0]
            distance = np.linalg.norm(points[sample] - place, axis=1)
        order = np.lexsort((facet, distance, sample))
        sample, first = np.unique(sample[order], return_index=True)
        chosen = order[first]
        facet, distance = facet[chosen], distance[chosen]
        found.elements[sample], found.reference[sample] = self.owners[facet], weights[chosen, 1:]
        rounding = ROUND_OFF * (sizes[sample] + 2.0 * self.radii[facet])
        found.distance[sample] = np.where(distance > rounding, distance, 0.0)
        found.reach[sample] = sagittas[sample] + self.sagittas[facet] + rounding


def _octaves(values, smallest) -> list:
    """[(rows, largest value)] of values grouped by factors of two above `smallest`."""
    octave = np.ceil(np.log2(np.maximum(values, smallest) / smallest)).astype(np.int64)
    return [(rows, float(values[rows].max())) for rows in (np.flatnonzero(octave == k) for k in np.unique(octave))]


class LightBodies:
    """The bodies the optical elements of another TetrahedronMesh belong to in the solid's mesh (header)."""

    def __init__(self, light_mesh, mesh, solid, find, decided=None):
        """solid: bool per element of mesh; find(points) -> bool: inside a stiff element (mixed regions); decided:
        PlacedBodies.decided of light from the file of another model, in place of the names alone."""
        self._mesh, self._find = light_mesh, find
        self._table = region_table(light_mesh, mesh, solid) if decided is None else decided

    def of(self, elements) -> tuple:
        """(stiff (p,) bool, labels (p,): region number in the solid's mesh, VOID or UNKNOWN) of optical elements."""
        labels = self._table[self._mesh.region[elements] + 1]
        stiff = (labels >= -1) | (labels == STIFF)
        asked = np.flatnonzero(labels == UNKNOWN)
        if asked.size:
            unique, back = np.unique(elements[asked], return_inverse=True)
            stiff[asked] = self._find(self._mesh.inset_centroids()[unique])[back.reshape(-1)]
        return stiff, np.where(labels == STIFF, UNKNOWN, labels)


def region_table(light_mesh, mesh, solid) -> np.ndarray:
    """Label per region of the light (+ 1: the first is that outside every object) by the names of both meshes."""
    numbers = {name: number for number, name in enumerate(mesh.region_names)}
    stiff = np.bincount(mesh.region + 1, weights=solid, minlength=len(numbers) + 1)
    total = np.bincount(mesh.region + 1, minlength=len(numbers) + 1)
    labels = [-1, *(numbers.get(name, UNKNOWN) for name in light_mesh.region_names)]
    table = np.full(len(labels), UNKNOWN)
    for place, label in enumerate(labels):
        if label != UNKNOWN and total[label + 1]:
            share = stiff[label + 1] / total[label + 1]
            table[place] = label if share >= PURE else VOID if share <= 1.0 - PURE else UNKNOWN
    return table


def cell_media(eps, inside, wanted) -> tuple:
    """(may be the solid, is the solid) bool per cell of `wanted` (..., 3; diagonal eps): the share of the cells `eps`
    (n, 3) of its permittivity that lie in the solid (inside (n,) bool), against SHARED_MEDIUM and OWN_MEDIUM."""
    scales = np.array([1.0, 0.7548776662466927, 0.5698402909980532])   # one number per triple of permittivities
    keys, wanted = ((values.real + 0.3247179572447460 * values.imag) @ scales for values in (eps, wanted))
    media, number = np.unique(keys, return_inverse=True)
    if not len(media):
        return np.zeros(wanted.shape, dtype=bool), np.zeros(wanted.shape, dtype=bool)
    shares = np.bincount(number.reshape(-1), weights=inside) / np.bincount(number.reshape(-1))
    place = np.minimum(np.searchsorted(media, wanted), len(media) - 1)
    shares = np.where(media[place] == wanted, shares[place], 0.0)
    return shares >= SHARED_MEDIUM, shares >= OWN_MEDIUM


@dataclass(frozen=True)
class GapShares:
    """Shares of the light at the surface of the solid (interface samples by |boundary weight|) and inside it (volume
    samples by eps^2 |E|^2) that lie in the gap between the two meshes (found) or found no solid (lost), and the widest
    gap bridged [m]."""
    surface_found: float = 0.0
    surface_lost: float = 0.0
    volume_found: float = 0.0
    volume_lost: float = 0.0
    widest: float = 0.0

    def messages(self, label, check, other_model=False) -> list:
        """[(level, text)] for the log; refuses through a ModelCheck where too much was lost. other_model: the light
        comes from the file of another model."""
        remedy = ('Compare the shapes, the sizes and the light_offset of the two models: the solid must be where the '
                  'light has it, or refine both meshes at the curved surfaces') if other_model else (
                      'Give the light and the solid the same mesh, or refine both meshes at the curved surfaces')
        lost = max(self.surface_lost, self.volume_lost)
        place = ('the light and the solid use different meshes, whose facets on curved surfaces leave a gap of up to '
                 f'{self.widest:.2g} m. {_percent(self.surface_found)} of the light at the surface of the solid and '
                 f'{_percent(self.volume_found)} of the light inside it lie in this gap and take the motion of the '
                 'nearest point of the solid')
        if lost < WARN_SHARE:
            return [('info', place)] if self.widest > 0.0 else []
        text = (f'{_percent(self.surface_lost)} of the light at the surface of the solid and '
                f'{_percent(self.volume_lost)} of the light inside it lie where the mesh of the solid has no solid, '
                'farther away than the facets of the two meshes explain, and count without motion')
        if lost >= LIMIT_SHARE:
            check.refuse(f'{label}: {text}, so g0 would be wrong. {remedy}',
                         'g0 leaves this light out, and its moving-boundary part can be wrong by a multiple of the '
                         'share', key=('mesh gap', label))
        return [('warning', f'{text}: the moving-boundary part of g0 can be wrong by a multiple of this share. '
                            + (remedy if other_model else 'Refine both meshes at the curved surfaces, or use one mesh')
                            + (f'. {place[0].upper()}{place[1:]}' if self.widest > 0.0 else ''))]


def _percent(share) -> str:
    return f'{100.0 * share:.2g} %'


# ---- light from the file of another model ----
class PlacedBodies:
    """What each region of the light of another model is in the solid's: `decided` (LightBodies): by its name where that
    is a stiff region; else of the solid where at least INSIDE of its light lies there; else left out where its name is
    a void region or at most OUTSIDE lies there; else element by element."""

    def __init__(self, light_mesh, mesh, solid, regions, inside, whole):
        """regions (e,): of the elements of the light near the solid; inside, whole (e,): their light in the solid and
        in all."""
        self.decided = region_table(light_mesh, mesh, solid)
        self.by_name, self.by_place, self.split = [], [], []
        names = ('', *light_mesh.region_names)
        count = len(names)
        inside, whole = (np.bincount(regions + 1, weights=values, minlength=count) for values in (inside, whole))
        for place in np.flatnonzero(whole > 0.0):
            label, share = self.decided[place], inside[place] / whole[place]
            name = f"'{names[place]}'" if names[place] else 'the space around'
            if label >= -1:
                self.by_name.append(name)
            elif share >= INSIDE:
                self.decided[place] = STIFF
                self.by_place.append(name)
            elif label == UNKNOWN and share <= OUTSIDE:
                self.decided[place] = VOID
            elif label == UNKNOWN:
                self.split.append(f'{name} ({_percent(share)})')


def placed_messages(label, name, bodies, energy_share, covered, images, check) -> list:
    """[(level, text)] on where light from the file `name` lies in the solid (PlacedBodies, _ImagedSolid.light_shares);
    refuses where there is none, or where the file has empty space in the solid."""
    if not energy_share > 0.0:
        raise ValueError(f'{label}: no light of {name} lies in the solid: check light_offset_x / _y / _z (a point of '
                         'the light model moves by it into this one) and which part of the structure each model draws')
    found = [text for text in (
        f"{', '.join(bodies.by_name)} by name" if bodies.by_name else '',
        f"{', '.join(bodies.by_place)} by the place (no such name in this model)" if bodies.by_place else '') if text]
    messages = [('info', f'light of {name}'
                         + (f' with {images} mirror images' if images > 1 else '')
                         + f': {_percent(energy_share)} of its energy lies in the drawn solid. '
                         + f"Parts of the light model that move with it: {' and '.join(found) or 'none as a whole'}")]
    if bodies.split:
        messages.append(('warning', f"{', '.join(bodies.split)} of {name} lies partly in the solid (the share of its "
                                    'light): each mesh element moves or rests by the place of its centre. Give the '
                                    'parts of both models the same names and shapes'))
    if covered >= LIMIT_SHARE:
        check.refuse(f'{label}: {_percent(covered)} of the light in the solid is where {name} has empty space '
                     '(permittivity 1), so the two models do not draw the same body and g0 would be wrong. Compare '
                     'their shapes (holes above all) and light_offset',
                     'g0 misses the effect of the solid on this light', key=('empty light', label))
    if covered >= WARN_SHARE:
        messages.append(('warning', f'{_percent(covered)} of the light in the solid is where {name} has empty space '
                                    '(permittivity 1): the two models do not draw quite the same body'))
    return messages
