"""Helium that fills holes, slots and gaps: when an open hole fills and a filled one empties (closed forms), the filled
volumes of a model with their free surfaces ("mouths"), the check that these lie flush in the coated faces, and the walls on
which no film stays."""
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
# empties. A hole with one mouth fills from its closed end at the same mu, without a barrier. A film of thickness h_e on
# the wall makes that a little earlier in a cylinder:
#   h_e^3 = alpha a^2 / (s R), a = R - h_e, mu_e = -2 s / a - alpha / (R h_e^2)
# (grand potentials per length of the filled and of the coated state are equal). Between mu_e and mu_c both states are
# stable: the drawing says which one is meant, or the way there (hole_states.py).
# That needs a wall that goes on around the centre of its bend. Over a rounded junction or a groove of radius R that is
# open at the top a full surface is bent in one direction only and would need |mu| < s / R, where no thin film is left
# (|mu| > s / (R - h) + alpha / h^3): one state (wall_goes_around).
#
# Meniscus over the mouth of a hole of radius R, rim held: volume taken up per chemical potential rho pi R^4 / (8 sigma).
from dataclasses import dataclass
from functools import cached_property

import numpy as np

SMALL_SLOPE = 0.3               # S below which a mouth as a graph over its plane is good to 10 %
LARGEST_SLOPE = 0.9             # S from which on the menisci retreat into the hole
FLUSH_ANGLE = 20.0              # [deg] largest turn between a mouth and the coated face beside it
FACET_TURN = 50.0               # [deg] flat film faces that meet at less belong to one round wall
FACET_BEND = 0.02               # capillary pressure of a round wall drawn flat against alpha / h^3: a warning
_LIMIT_STEPS = 60
_OFF_CENTRE = 0.02              # wall_goes_around: x the diameter, of round walls on a mesh
_WALL_STEPS, _WALL_TOLERANCE = 40, 1e-8         # failing_walls: Newton steps, |delta h / h| of the last one


class VolumeEmpties(ValueError):
    """The free surface of a filled volume is too steep at its rim; slopes: (mouths,) of all of them."""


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


def wall_goes_around(space, elements, bends) -> np.ndarray:
    """(k,) bool: beyond the centre of its bend, at twice the radius 1 / bends (m,) [1/m], a hollow film element (k,)
    meets a wall that is bent like it, and so does most of the hollow it belongs to (a hole; not a rounded junction, a
    dish, an open groove, where only the two rims face each other). Sides of the drawing where the film ends are
    mirrors, the axis of an outline too."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    points = np.asarray(space.points)
    weights = space.weights[elements] / space.element_areas[elements][:, None]
    middles = np.einsum('mq,mqc->mc', weights, points[elements])
    reach = 2.0 / bends[elements]
    across = middles + reach[:, None] * _element_normals(space)[elements]
    low, high = np.reshape(space.mesh.window, (2, -1))
    reached, near = space.dof_points, 1e-6 * float((high - low).max())
    below = np.abs(reached - low).min(axis=0) < near
    if hasattr(space, 'radius'):
        below[0] = True
    across = np.where(below, low + np.abs(across - low), across)
    across = np.where(np.abs(reached - high).min(axis=0) < near, high - np.abs(high - across), across)
    distance, nearest = cKDTree(points.reshape(-1, points.shape[-1])).query(across)
    nearest //= space.n_points
    size = np.ptp(points[nearest], axis=1).max(axis=1)
    around = (distance <= 0.5 * size + _OFF_CENTRE * reach) & (bends[nearest] >= 0.5 * bends[elements])
    dofs = space.element_dofs[elements]
    rows = np.repeat(np.arange(len(elements)), dofs.shape[1])
    on = coo_matrix((np.ones(dofs.size), (rows, dofs.reshape(-1))), shape=(len(elements), space.n_dofs)).tocsr()
    hollow, areas = connected_components(on @ on.T, directed=False)[1], space.element_areas[elements]
    return around & (np.bincount(hollow, areas * around) > 0.5 * np.bincount(hollow, areas))[hollow]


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
    per volume), volumes [m^3], extents [m] (longest side of the box around each, with its mirror image), mouths. name_of:
    f(mesh element) -> name of what fills it. mirror_axes: axes of the drawing across a mirror plane of the model."""

    def __init__(self, space, bulk, name_of, mirror_axes=()):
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
        self.first_elements = first                          # (n,) lowest mesh element of each
        self.names = [name_of(element) for element in first]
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

    def text(self) -> str:
        many = len(self.volumes) > 1
        return (f"{len(self.volumes)} filled volume{'s' if many else ''} hold{'' if many else 's'} {self.volume:.4g} m^3 of "
                f'helium behind {len(self.mouths)} free surface(s)')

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


def mouth_problems(volumes):
    """Yields (volume, text) for every filled volume without a free surface, then for every free surface that is not flat,
    touches no film or does not lie flush in the coated face around it."""
    for number, count in enumerate(volumes.mouths_of):
        if not count:
            yield number, (f"the filled volume of '{volumes.names[number]}' around {place_text(volumes.centres[number])} has "
                           'no free surface: solids or the sides of the drawing close it on every side. Draw it so that at '
                           'least one face of it meets empty space')
    for mouth in volumes.mouths:
        where = f"the free surface of the filled volume of '{volumes.names[mouth.volume]}'"
        if mouth.tilt > FLUSH_ANGLE:
            yield mouth.volume, (f'{where} near {place_text(mouth.tilted_at)} is turned by {mouth.tilt:.0f} degrees against '
                                 'the coated face beside it: the filled object sticks out of its hole or ends inside it. Draw '
                                 'it exactly as high as the solid, flush with the faces around')
        elif mouth.bend > FLUSH_ANGLE:
            yield mouth.volume, (f'{where} around {place_text(mouth.centre)} is not flat (its faces are turned by up to '
                                 f'{mouth.bend:.0f} degrees against each other): the filled object sticks out, or reaches '
                                 'the edge of the solid. Draw it flush with one flat face')
        elif not mouth.perimeter > 0.0:
            yield mouth.volume, (f'{where} around {place_text(mouth.centre)} touches no film at its rim: nothing sets its '
                                 'height. Coat the face around it, or select the solid that holds it in the film feature')


def check_mouths(volumes, label) -> None:
    """ValueError with the first of mouth_problems."""
    for _, text in mouth_problems(volumes):
        raise ValueError(f'{label}: {text}')


def largest_circle(space, mouth) -> float:
    """[m] radius of the largest circle in a Mouth of a film on faces: the largest distance from its rim, by a pattern search
    from the best face centre. A mirror plane is a side of the drawing and no rim."""
    from ...fem.dofs3d import face_entities
    mesh = space.mesh
    edges = [face_entities(mesh, 2, space.element_entities[elements])[:, 3:] - mesh.n_points
             for elements in (mouth.elements, mouth.rim)]
    rim = np.intersect1d(*edges)
    first, last = mesh.points[mesh.edges[rim]].transpose(1, 0, 2)
    if mesh.curved:                                                          # two chords of a round edge
        middle = mesh.edge_midpoints[rim]
        first, last = np.concatenate([first, middle]), np.concatenate([middle, last])
    along = last - first
    lengths = (along ** 2).sum(axis=1)

    def distance(points):
        apart = points[:, None] - first
        share = np.clip((apart * along).sum(axis=-1) / lengths, 0.0, 1.0)
        return np.sqrt(((apart - share[..., None] * along) ** 2).sum(axis=-1).min(axis=1))
    centres = mesh.points[mesh.faces[space.element_entities[mouth.elements]]].mean(axis=1)
    distances = distance(centres)
    best, radius = centres[distances.argmax()], float(distances.max())
    side = np.cross(mouth.normal, np.eye(3)[np.abs(mouth.normal).argmin()])
    side /= np.linalg.norm(side)
    angles = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)[:, None]
    ways = np.cos(angles) * side + np.sin(angles) * np.cross(mouth.normal, side)
    low, high = np.array(mesh.window[:3]), np.array(mesh.window[3:])
    step = 0.5 * radius
    while step > 1e-4 * radius:
        tried = np.clip(best + step * ways, low, high)
        distances = distance(tried)
        if distances.max() > radius:
            best, radius = tried[distances.argmax()], float(distances.max())
        else:
            step *= 0.5
    return radius


# ---- pieces of a mesh ----
def connected_pieces(element_nodes, mask) -> list:
    """[ascending mesh elements] of the parts of `mask` (bool per element) that share no node, by their lowest element (as
    the potential of a filled volume sees them, space.volume_links)."""
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components
    chosen = np.flatnonzero(mask)
    if not chosen.size:
        return []
    cells = np.asarray(element_nodes)[chosen]
    nodes, local = np.unique(cells, return_inverse=True)
    count = len(cells)
    graph = scipy.sparse.csr_matrix((np.ones(cells.size), (np.repeat(np.arange(count), cells.shape[1]),
                                                           count + local.reshape(-1))), shape=(count + len(nodes),) * 2)
    labels = connected_components(graph, directed=False)[1][:count]
    first, labels = np.unique(labels, return_index=True, return_inverse=True)[1:]
    rank = np.argsort(np.argsort(first))[labels]
    order = np.argsort(rank, kind='stable')
    return np.split(chosen[order], np.cumsum(np.bincount(rank))[:-1])


# ---- walls on which no film stays ----
def failing_walls(space, law, density, surface_tension, thickness, walls, potential=None, chemical_potential=None,
                  edges=None):
    """(n,) bool: no film stays on these walls (film elements each, no dof in common) while the film around them is held at
    `thickness` (n_dofs,), an iterate below the solution. With mu_0 and the potential (m, q) given, each wall is solved alone
    from there: mu(h) of a concave wall is concave, so a film on the whole space would lie above the one found and exist only
    if this one does (so is the force at convex edges on it, edges: convex_edges.EdgeForce). Without them (held volume)
    the wall as it stands is judged: thinner than half its bend, stable."""
    from ...solvers.host_direct import limited_blas_threads
    from ...solvers.sparse_direct import SUPERLU_BLAS_THREADS, superlu_inertia, superlu_solve
    from .static_profile import BOUNDARY_FRACTION, MAX_BEND_FRACTION
    import scipy.sparse.linalg
    result = np.zeros(len(walls), dtype=bool)
    if not law.bends or not len(walls):
        return result
    around = np.ones(space.n_elements, dtype=bool)
    around[np.concatenate(walls)] = False
    held = np.zeros(space.n_dofs, dtype=bool)
    held[space.element_dofs[around]] = True
    dofs = [found[~held[found]] for found in (np.unique(space.element_dofs[wall]) for wall in walls)]
    active = [number for number, wall in enumerate(walls) if len(wall) and len(dofs[number])]
    h, tension = np.array(thickness, dtype=np.float64), space.stiffness(surface_tension)
    for _ in range(_WALL_STEPS):
        local = space.values_at_quadrature(h)
        bent, restoring = law.bend_fraction(local), law.restoring(local)
        tangent = space.combine((1.0, space.mass(density * restoring)), (1.0, tension))
        force = None if chemical_potential is None else tension @ h + space.load(
            density * (law.chemical_potential(local) + potential - chemical_potential))
        thick_edge = False
        if edges is not None:
            there = edges.values(h)
            pull = 0.0 if force is None else np.broadcast_to(
                chemical_potential - potential, local.shape).ravel()[edges.sample]
            slopes = edges.slope(there, pull)
            thick_edge = slopes.min() < 0.0
            tangent = space.combine((1.0, tangent), (1.0, edges.matrix(density * slopes)))
            force = None if force is None else force + edges.load(density * edges.force(there, pull))
        step, going = np.zeros(space.n_dofs), []
        for number in active:
            wall, own = walls[number], dofs[number]
            if bent[wall].max() > MAX_BEND_FRACTION:
                result[number] = True
                continue
            try:
                with limited_blas_threads(SUPERLU_BLAS_THREADS):
                    factor = scipy.sparse.linalg.splu(tangent[own][:, own].tocsc(), permc_spec='MMD_AT_PLUS_A',
                                                      diag_pivot_thresh=0.0, options={'SymmetricMode': True})
            except RuntimeError:                         # singular: at the limit
                result[number] = True
                continue
            if thick_edge or not (restoring[wall] > 0.0).all():
                inertia = superlu_inertia(factor)
                if inertia is None or inertia[0] < len(own):
                    result[number] = True
                    continue
            if force is None:
                continue
            step[own] = superlu_solve(factor, -force[own])
            if np.abs(step[own] / h[own]).max() > _WALL_TOLERANCE:
                going.append(number)
        if not going:
            break
        active, local_step = going, space.values_at_quadrature(step)
        deepest = max(float((-step / h).max()), float((-local_step / local).max()), law.closing_fraction(local, local_step))
        h = h + step * (1.0 if deepest <= BOUNDARY_FRACTION else BOUNDARY_FRACTION / deepest)
    return result


# ---- corners and round walls made of flat faces ----
@dataclass(frozen=True, eq=False)
class CornerRidges:
    """Edges at which two film faces on a solid meet inwards (convex: outwards): film elements first and second (first
    again: its image behind a mirror plane, mirrored), their outward normals (k, 3), mesh edge, crowded: more than two
    film faces share it."""
    first: np.ndarray
    second: np.ndarray
    first_normal: np.ndarray
    second_normal: np.ndarray
    edge: np.ndarray
    mirrored: np.ndarray
    crowded: np.ndarray


def corner_ridges(space, mirror_axes=(), smallest_turn=FACET_TURN, convex=False) -> CornerRidges:
    """CornerRidges of a film on faces, where the faces turn by smallest_turn [deg] or more: inner corners, or the
    convex edges."""
    from ...fem.dofs3d import face_entities
    mesh, normals = space.mesh, _element_normals(space)
    corners = mesh.points[mesh.faces[space.element_entities]]
    middles, walls = corners.mean(axis=1), ~space.free_surface
    edges = face_entities(mesh, 2, space.element_entities)[:, 3:] - mesh.n_points                 # ab, ac, bc
    ids, ridges = np.unique(edges, return_inverse=True)
    ridges = np.asarray(ridges).reshape(edges.shape)
    first, second, shared = _neighbours(ridges)
    crowded = np.bincount(ridges.ravel())[shared] > 2
    pairs = [(first, second, normals[second], middles[second], walls[first] & walls[second], ids[shared], crowded)]
    low, high = mesh.points.min(axis=0), mesh.points.max(axis=0)
    for axis in sorted(set(mirror_axes)):
        flip = np.where(np.arange(3) == axis, -1.0, 1.0)
        for plane in (low[axis], high[axis]):
            near = np.abs(corners[:, :, axis] - plane) <= 1e-9 * (high - low)[axis]
            own = np.flatnonzero(near.sum(axis=1) == 2)
            side = np.where(~near[own, 2], 0, np.where(~near[own, 1], 1, 2))
            pairs.append((own, own, normals[own] * flip, middles[own] * flip + 2.0 * plane * (flip < 0.0), walls[own],
                          edges[own, side], np.zeros(len(own), dtype=bool)))
    found = []
    for number, (own, partner, other, place, valid, edge, many) in enumerate(pairs):
        height = ((place - middles[own]) * normals[own]).sum(axis=1)
        inner = height < 0.0 if convex else height > 0.0
        keep = np.flatnonzero(valid & inner & (_turn(normals[own], other) >= smallest_turn))
        found.append((own[keep], partner[keep], normals[own[keep]], other[keep], edge[keep],
                      np.full(len(keep), number > 0), many[keep]))
    return CornerRidges(*(np.concatenate(parts) for parts in zip(*found)))


def inner_corners(space, mirror_axes=()) -> tuple:
    """(film element (k,), unit direction (k, 3)) of every edge at which two faces of a film on a solid meet at an inner
    corner of FACET_TURN or more, a face and its image behind a mirror plane included."""
    found = corner_ridges(space, mirror_axes)
    along = np.cross(found.first_normal, found.second_normal)
    return found.first, along / np.linalg.norm(along, axis=1, keepdims=True)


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
