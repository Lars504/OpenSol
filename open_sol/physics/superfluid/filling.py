"""Helium that fills holes, slots and gaps: when an open hole fills and a filled one empties (closed forms), the filled
volumes of a model with their free surfaces ("mouths"), and the check that these lie flush in the coated faces."""
# rho = density, s = sigma / rho (sigma = surface tension), alpha = van der Waals coefficient of the wall, mu < 0 the
# chemical potential per mass at the place (mu_0 less the other potentials).
#
# Open hole. The film on the wall of a long hole of radius R is stable while 3 alpha / h^4 > s / (R - h)^2 (laws.py);
# beyond h_c the helium closes over it. A hole shorter than about pi (R - h) holds thicker films, because the film
# outside ties it: the static solve decides, the closed form is the number for messages.
#
# Filled hole. Each mouth of area A and rim length P carries a meniscus of curvature |mu| / s. Force balance: s P sin(a)
# = |mu| A, a = its angle at the rim against the coated face; the model takes the free surface as a graph over the mouth
# with the slope
#   S = |mu| A / (s P)   (circle: R / r_m, r_m = 2 s / |mu|; other shapes: the mean around the rim),
# error of a frequency about S^2. At S = 1 the surface meets the wall edge-on: the menisci retreat into the hole, which
# empties. A film of thickness h_e on the wall makes that a little earlier in a cylinder:
#   h_e^3 = alpha a^2 / (s R), a = R - h_e, mu_e = -2 s / a - alpha / (R h_e^2)
# (grand potentials per length of the filled and of the coated state are equal). Between mu_e and mu_c both states are
# stable: the drawing says which one is meant.
#
# Meniscus over the mouth of a hole of radius R, rim held: volume taken up per chemical potential rho pi R^4 / (8 sigma).
from dataclasses import dataclass
from functools import cached_property

import numpy as np

SMALL_SLOPE = 0.3               # S below which a mouth as a graph over its plane is good to 10 %
LARGEST_SLOPE = 0.9             # S from which on the menisci retreat into the hole
FLUSH_ANGLE = 20.0              # [deg] largest turn between a mouth and the coated face beside it
FACET_TURN = 50.0               # [deg] flat film faces that meet at less belong to one round wall
_LIMIT_STEPS = 60


# ---- closed forms ----
def cole_saam_limit(radius, alpha, surface_tension, density) -> tuple:
    """(h_c [m], mu_c [m^2/s^2]) of the thickest stable film on the wall of a long open hole of radius [m]: h_c^2 = lam (R
    - h_c), lam = sqrt(3 rho alpha / sigma). For mu > mu_c the hole fills."""
    s = surface_tension / density
    length = np.sqrt(3.0 * np.asarray(alpha, dtype=np.float64) / s)
    h = 2.0 * length * radius / (length + np.sqrt(length ** 2 + 4.0 * length * radius))
    return h, -alpha / h ** 3 - s / (radius - h)


def meniscus_limit(area, perimeter, surface_tension, density):
    """|mu| [m^2/s^2] above which a filled straight hole of cross-section [m^2] and rim length [m] empties, wall film
    neglected: sigma P / (rho A)."""
    return surface_tension * perimeter / (density * area)


def cylinder_meniscus_limit(radius, alpha, surface_tension, density) -> tuple:
    """(h_e [m], mu_e [m^2/s^2]) at which a filled round hole empties, with the film h_e it leaves on its wall (module
    header). For mu < mu_e the hole empties."""
    s = surface_tension / density
    share = np.asarray(alpha / (s * radius ** 2), dtype=np.float64)          # x^3 = share (1 - x)^2, x = h / R
    x = np.zeros(np.shape(share)) + np.minimum(np.cbrt(share), 0.5)
    for _ in range(_LIMIT_STEPS):                                            # rising, one root in (0, 1): Newton
        x = np.clip(x - (x ** 3 - share * (1.0 - x) ** 2) / (3.0 * x ** 2 + 2.0 * share * (1.0 - x)), 1e-9, 1.0 - 1e-9)
    h = x * radius
    return h, -2.0 * s / (radius - h) - alpha / (radius * h ** 2)


def meniscus_compliance(radius, surface_tension, density):
    """Volume a round mouth takes up per chemical potential [m s^2]: rho pi R^4 / (8 sigma)."""
    return density * np.pi * radius ** 4 / (8.0 * surface_tension)


def mouth_slope(chemical_potential, area, perimeter, surface_tension, density):
    """S = rho |mu| A / (sigma P), the slope of the free surface at the rim (module header)."""
    return np.abs(chemical_potential) * density * area / (surface_tension * perimeter)


# ---- filled volumes of a model ----
@dataclass(frozen=True, eq=False)
class Mouth:
    """One connected free surface of a filled volume (0-based `volume`)."""
    volume: int
    elements: np.ndarray            # film elements of the free surface
    area: float                     # [m^2], outline: of the whole ring
    perimeter: float                # [m] of the rim shared with the film; 0: it touches none
    centre: np.ndarray              # [m]
    rim: np.ndarray                 # film elements beside the rim
    tilt: float                     # [deg] largest turn between the free surface and the film at the rim (0: no rim)
    tilted_at: np.ndarray           # [m] where
    bend: float                     # [deg] largest turn of a facet from the mean of the patch
    normal: np.ndarray              # mean unit normal

    @property
    def radius(self) -> float:
        """2 A / P: the radius of a round mouth [m]; inf without a rim."""
        return 2.0 * self.area / self.perimeter if self.perimeter > 0.0 else np.inf


class FilledVolumes:
    """The filled volumes of a film space (free_surface elements) and their BulkPotential of the same order: names (one
    per volume), volumes [m^3], extents [m] (longest side of the box around each, with its mirror image), mouths. names:
    [(name, bool per mesh element)] of the features that fill. mirror_axes: axes of the drawing across a mirror plane of
    the model."""

    def __init__(self, space, bulk, names, mirror_axes=()):
        self.bulk = bulk
        body = bulk.body_of_dof[bulk.element_dofs[:, 0]]
        count, points = bulk.n_bodies, bulk.dof_points
        self.volumes = np.bincount(body, weights=bulk.element_volumes, minlength=count)
        low, high = np.full((count, points.shape[1]), np.inf), np.full((count, points.shape[1]), -np.inf)
        np.minimum.at(low, bulk.body_of_dof, points)
        np.maximum.at(high, bulk.body_of_dof, points)
        self.low, self.high = low, high                      # (n, d) [m] corners of the boxes
        self.centres = 0.5 * (low + high)
        first = bulk.elements[np.unique(body, return_index=True)[1]]
        self.names = [next(name for name, mask in names if mask[element]) for element in first]
        self.mouths = _mouths(space, np.searchsorted(bulk.elements, space.parent_elements), body,
                              None if bulk.solid else bulk.axis_x)

        # a volume that a mirror plane cuts goes on behind it: the plane is a side of the drawing
        self.cut = np.zeros(low.shape, dtype=bool)
        axes, points = sorted(set(mirror_axes)), space.mesh.points
        start, end = points.min(axis=0)[axes], points.max(axis=0)[axes]
        near = 1e-9 * (end - start)
        self.cut[:, axes] = (low[:, axes] <= start + near) | (high[:, axes] >= end - near)
        self.extents = ((high - low) * (1 + self.cut)).max(axis=1)

    def goes_through(self, mouth) -> bool:
        """Whether the volume has another mouth, drawn or behind the mirror plane opposite this one."""
        return bool(self.mouths_of[mouth.volume] > 1 or (self.cut[mouth.volume] & (np.abs(mouth.normal) > 0.5)).any())

    @property
    def volume(self) -> float:
        """V_b [m^3] of all together."""
        return float(self.volumes.sum())

    @cached_property
    def mouths_of(self) -> np.ndarray:
        """(n,) number of mouths of each volume."""
        return np.bincount([mouth.volume for mouth in self.mouths], minlength=len(self.volumes))


def place_text(point) -> str:
    """'(r, z) = (.., ..) m' of a drawing plane, '(x, y, z) = ..' in 3D."""
    axes = '(r, z)' if len(point) == 2 else '(x, y, z)'
    return f"{axes} = ({', '.join(f'{float(value):.6g}' for value in point)}) m"


def _ridges(space, axis_x) -> tuple:
    """(ridge (m, k) of every film element, length (n,) [m]): the edges of a face, the end nodes of an outline element
    (length 2 pi r)."""
    mesh = space.mesh
    if space.kind == 'outline':
        nodes = mesh.edges[space.element_entities]
        ids, local = np.unique(nodes, return_inverse=True)
        return local.reshape(nodes.shape), 2.0 * np.pi * (mesh.points[ids, 0] - axis_x)
    from ...fem.dofs3d import face_entities
    edges = face_entities(mesh, 2, space.element_entities)[:, 3:] - mesh.n_points
    ids, local = np.unique(edges, return_inverse=True)
    ends = mesh.points[mesh.edges[ids]]
    chords = ends[:, 1] - ends[:, 0]
    lengths = np.linalg.norm(chords, axis=1)
    if mesh.curved:                         # a shallow arc: chord + (8 / 3) sag^2 / chord, sag across the chord
        sag = np.linalg.norm(np.cross(mesh.edge_midpoints[ids] - ends.mean(axis=1), chords), axis=1) / lengths
        lengths = lengths + 8.0 / 3.0 * sag ** 2 / lengths
    return local.reshape(edges.shape), lengths


def _element_normals(space) -> np.ndarray:
    """(m, d) unit normals, mean over each film element."""
    normals = np.einsum('mq,mqc->mc', space.weights, space.normals)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def _turn(first, second) -> np.ndarray:
    """[deg] between unit vectors (.., d)."""
    return np.degrees(np.arccos(np.clip((first * second).sum(axis=-1), -1.0, 1.0)))


def _neighbours(ridges) -> tuple:
    """(first, second, ridge) of film elements that share a ridge, every pair of an edge with two elements once."""
    flat = ridges.ravel()
    order = np.argsort(flat, kind='stable')
    owner, ridge = order // ridges.shape[1], flat[order]
    same = ridge[1:] == ridge[:-1]
    return owner[:-1][same], owner[1:][same], ridge[1:][same]


def _patches(count, first, second) -> np.ndarray:
    """(count,) label of the connected pieces of the pairs."""
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components
    graph = scipy.sparse.csr_matrix((np.ones(len(first)), (first, second)), shape=(count, count))
    return connected_components(graph, directed=False)[1]


def _mouths(space, position, body, axis_x) -> tuple:
    """The Mouths of a film space; position: index into the filled elements below each film element, body: their volume."""
    free = space.free_surface
    ridges, lengths = _ridges(space, axis_x)
    normals = _element_normals(space)
    first, second, shared = _neighbours(ridges)
    inside = free[first] & free[second]
    labels = _patches(space.n_elements, first[inside], second[inside])
    beside = free[first] != free[second]
    wet = np.where(free[first[beside]], first[beside], second[beside])
    dry = np.where(free[first[beside]], second[beside], first[beside])
    ridge = shared[beside]
    turns = _turn(normals[wet], normals[dry])
    middles = np.einsum('mq,mqc->mc', space.weights, space.points) / space.element_areas[:, None]
    result = []
    for label in np.unique(labels[free]):
        elements = np.flatnonzero(free & (labels == label))
        areas = space.element_areas[elements]
        mean = areas @ normals[elements]
        size = float(np.linalg.norm(mean))
        bend = 180.0 if size < 1e-6 * areas.sum() else float(_turn(normals[elements], mean / size).max())
        own = np.flatnonzero(labels[wet] == label)
        worst = own[np.argmax(turns[own])] if own.size else None
        result.append(Mouth(
            volume=int(body[position[elements[0]]]), elements=elements, area=float(areas.sum()),
            perimeter=float(lengths[np.unique(ridge[own])].sum()), centre=areas @ middles[elements] / areas.sum(),
            rim=np.unique(dry[own]), tilt=0.0 if worst is None else float(turns[worst]),
            tilted_at=middles[elements[0]] if worst is None else middles[wet[worst]], bend=bend,
            normal=mean / max(size, 1e-300)))
    return tuple(result)


def check_mouths(volumes, label) -> None:
    """ValueError unless every filled volume has a free surface, and every free surface is flat, touches film and lies
    flush in the coated face around it."""
    for number, count in enumerate(volumes.mouths_of):
        if not count:
            raise ValueError(f"{label}: the filled volume of '{volumes.names[number]}' around "
                             f'{place_text(volumes.centres[number])} has no free surface: solids or the sides of the drawing '
                             'close it on every side. Draw it so that at least one face of it meets empty space')
    for mouth in volumes.mouths:
        where = f"{label}: the free surface of the filled volume of '{volumes.names[mouth.volume]}'"
        if mouth.tilt > FLUSH_ANGLE:
            raise ValueError(f'{where} near {place_text(mouth.tilted_at)} is turned by {mouth.tilt:.0f} degrees against the '
                             'coated face beside it: the filled object sticks out of its hole or ends inside it. Draw it '
                             'exactly as high as the solid, flush with the faces around')
        if mouth.bend > FLUSH_ANGLE:
            raise ValueError(f'{where} around {place_text(mouth.centre)} is not flat (its faces are turned by up to '
                             f'{mouth.bend:.0f} degrees against each other): the filled object sticks out, or reaches the '
                             'edge of the solid. Draw it flush with one flat face')
        if not mouth.perimeter > 0.0:
            raise ValueError(f'{where} around {place_text(mouth.centre)} touches no film at its rim: nothing sets its '
                             'height. Coat the face around it, or select the solid that holds it in the film feature')


# ---- round walls made of flat faces ----
def faceted_bends(space) -> tuple:
    """(patch (m,) of each film element, mean curvature (n,) [1/m] of each patch) of a film on flat mesh faces: faces that
    meet at less than FACET_TURN form a patch, whose curvature kappa_1 + kappa_2 is sum(turn x edge length) / area, > 0
    where it is concave towards the helium (the wall of a hole of radius R: 1 / R)."""
    ridges, lengths = _ridges(space, None)
    normals = _element_normals(space)
    middles = np.einsum('mq,mqc->mc', space.weights, space.points) / space.element_areas[:, None]
    first, second, shared = _neighbours(ridges)
    turns = _turn(normals[first], normals[second])
    smooth = (turns < FACET_TURN) & ~space.free_surface[first] & ~space.free_surface[second]
    first, second, shared, turns = first[smooth], second[smooth], shared[smooth], turns[smooth]
    labels = _patches(space.n_elements, first, second)
    towards = np.sign(((middles[second] - middles[first]) * normals[first]).sum(axis=1))
    count = int(labels.max()) + 1
    total = np.bincount(labels[first], weights=np.radians(turns) * towards * lengths[shared], minlength=count)
    return labels, total / np.bincount(labels, weights=space.element_areas, minlength=count)
