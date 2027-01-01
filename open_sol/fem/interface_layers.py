"""Interface layers on element meshes: thin resistive / dielectric films and contact resistances as a jump of a
scalar Lagrange unknown across interior facets (edges on triangles, faces on tetrahedra). split_interface groups the
elements around each interface entity into sides and gives every side but the first a copy dof;
split_nedelec_interface does the same for the Nedelec edge (and degree-2 face) dofs of interior tetrahedron faces (a
jump of the tangential trace: magnetic thin sheets); split_dof_map / split_dof_map_3d put the copies into a Lagrange
(3D also Nedelec) map; interface_coupling_matrix assembles the jump term int h (u0 - u1)
(v0 - v1) dS (facet_trace_weights: its row sums, for layer fluxes and mean jumps; interface_trace_mass: its per-facet
blocks, for film fluxes); electrode sides (split_interface electrode_facets, ElectrodeSides) put a film between one
solved element and an electrode on an outer face or an unsolved held body; interface_facets finds the facets between a
member region and the rest; the edge trace helpers are shared with the magnetic thin layers. Host numpy, scipy inside
functions."""
# Conventions:
# - Entities: the Lagrange numbering of fem.dofs / fem.dofs3d (P1 node, P2 node or n_points + edge). A copy of entity e
#   is entity n_entities + i (InterfaceSplit.origin[i] = e): a full-mesh map with copies keeps global id == full index,
#   copies last, and full-mesh ids taken before the split still name the same (original) dofs.
# - Sides: around an interface entity (a node of an interface facet; P2 also its edges) the elements of the split set
#   holding it are joined across every facet holding it that is no interface facet and has both elements in the set;
#   the groups are its sides, ordered by their lowest element: the first keeps the entity, every further one a copy.
#   * an interface reaching the edge of the set (outer face, a region outside the set) separates its sides up to
#     there: split;
#   * an interface ENDING inside the set leaves one group around its rim entities (end nodes; 3D rim edges), which
#     stay shared: the jump is forced to 0 at the end (conforming; the error stays in the end elements);
#   * junctions (three or more films at a node / edge): one dof per side, each facet couples its own two sides
#     (`junctions=False` refuses them: the magnetic sheet two-port holds two sides only).
#   Elements outside the set never join two sides and keep the original entities (a PML ring reads one side), so a
#   facet between the set and the rest takes its trace from the set's element (fem.dofs3d.member_side). A physics
#   passes the elements that carry its unknown (potential: conducting ones), so a film ending on an insulator is split
#   up to its end.
# - Nedelec (split_nedelec_interface, family 'nedelec'): the entities are the mesh edges of the interface faces, grouped
#   as above (a rim edge where the faces end inside the set stays shared: the tangential trace is continuous there,
#   conforming), plus for degree 2 the faces' own two dofs (always two sides: the higher element takes the copy).
#   n_entities, origin and the copies count DOFS (fem.dofs3d Nedelec numbering, copies after it) and incidence_slots
#   are element-local dof slots (degree 2: edge k -> 2 k, 2 k + 1, face f -> 12 + 2 f + s). A copy keeps its
#   original's orientation (ascending nodes: no signs), so a side's traces are the element's own functions.
# - Electrode sides (split_interface electrode_facets / electrode_groups; ElectrodeSides): a film on a facet with ONE
#   element of the split set, an electrode (held or tied: one potential) on its other side. The elements keep the dofs
#   they have (originals, or the copies of interior films); the electrode gets copies of its own, one per (entity,
#   electrode group), used by no element and numbered after the interior copies: the electrode sits on them, so its
#   Dirichlet values, ties and reactions work as on any dofs and the jump term is the Robin condition h (V_e - V). The
#   maps are ElectrodeDofMap / ElectrodeDofMap3D: edge_dofs / face_dofs of a film facet give the electrode's copies, of
#   any other facet the element sides only. Shared entities of the film's rim (no short circuit through a film end that
#   the model does not contain):
#   * two electrodes meeting at a corner have separate copies, each held by its own;
#   * a facet without film beside a solved element holds the element side of its nodes (the neighbouring electrode's
#     value there, or the same electrode's where its film ends: jump 0 at that rim, conforming, as an interior rim);
#   * a facet without film and without a solved element beside it (the electrode over an insulator) holds none of the
#     film's entities: it touches the solved region at the film's end only.
#   A map without electrode sides is a plain DofMap / DofMap3D.
# - Jump term: per facet K_f = int h phi_i phi_j dS over its two traces (side 0 / 1 = the edge_elements /
#   face_elements columns), block [[K, -K], [-K, K]]: zero row sums (anchors nothing), symmetric (complex symmetric for
#   complex h), a pattern fixed by the facets and the map whatever h (explicit zeros kept, also where a shared end dof
#   cancels). Axisymmetric (2D): x r, per radian (fem.assembly convention).
from dataclasses import dataclass, replace

import numpy as np

from .assembly import _to_csr, append_blocks
from .dofs import DofMap, _compress
from .dofs3d import (DofMap3D, _face_edges, element_entities as _element_entities_3d,
                     face_entities as _face_entities_3d, member_side)
from .elements import edge_geometry
from .mesh import one_sided, side_members
from .quadrature import gauss_line


@dataclass(frozen=True, eq=False)
class ElectrodeSides:
    """The electrode sides of a split (module header): film facets with one element of the split set, each with the copy
    dofs its electrode sits on."""
    facets: np.ndarray    # int64 (k,) sorted
    elements: np.ndarray  # int64 (k,) the split set's element beside each facet
    copies: np.ndarray    # int64 (k, n_trace) copy index (InterfaceSplit.origin) of each trace entity, trace order
    first: int            # index of the first electrode copy: the copies below it are sides of interior facets
    solved: np.ndarray    # bool (n_elements,) the split set
    entities: np.ndarray  # int64 sorted entities of the facets

    def find(self, facets) -> tuple:
        """(bool per facet: it has an electrode side, its position in `facets` of this record)."""
        facets = np.asarray(facets, dtype=np.int64)
        position = np.minimum(np.searchsorted(self.facets, facets), self.facets.size - 1)
        return self.facets[position] == facets, position


@dataclass(frozen=True, eq=False)
class InterfaceSplit:
    """Copies of the Lagrange entities (family 'nedelec': of the Nedelec dofs) along interior interface facets (module
    header): incidence (element, local slot) i uses copy incidence_copies[i], i.e. entity n_entities +
    incidence_copies[i]; origin[j] is the entity copy j stands for."""
    facets: np.ndarray               # int64 sorted interface facets (2D mesh edges, 3D faces), electrode sides included
    elements: np.ndarray             # bool (n_elements,) the split set the sides were grouped on
    order: int                       # Lagrange order 1 / 2 (Nedelec degree 1 / 2)
    n_entities: int                  # entities of the unsplit numbering (n_points (+ n_edges for P2); Nedelec dofs)
    incidence_elements: np.ndarray   # int64 (c,) mesh element of each incidence using a copy
    incidence_slots: np.ndarray      # int64 (c,) its local Lagrange slot (fem.elements / elements3d order)
    incidence_copies: np.ndarray     # int64 (c,) copy index j
    origin: np.ndarray               # int64 (n_copies,) the original entity of each copy
    family: str = 'lagrange'         # 'nedelec': entities are the dofs of the unsplit map (module header)
    electrode_sides: ElectrodeSides | None = None   # their copies follow the interior ones; None without any

    @property
    def n_copies(self) -> int:
        return int(self.origin.size)

    @property
    def n_dofs(self) -> int:
        """Full-mesh dofs with the copies (n_entities + n_copies)."""
        return self.n_entities + self.n_copies

    @property
    def interior_origin(self) -> np.ndarray:
        """origin of the copies on interior facets (without the electrode sides)."""
        return self.origin if self.electrode_sides is None else self.origin[:self.electrode_sides.first]


# ---- mesh tables (2D triangles / 3D tetrahedra) ----
def _three_d(mesh) -> bool:
    return mesh.points.shape[1] == 3


def _facet_elements(mesh) -> np.ndarray:
    return mesh.face_elements if _three_d(mesh) else mesh.edge_elements


def _element_entities(mesh, order, elements) -> np.ndarray:
    """(m, n_local) int64 Lagrange entities of mesh elements in local order (nodes, then P2 n_points + local edges)."""
    if _three_d(mesh):
        return _element_entities_3d(mesh, order, elements)
    nodes = mesh.triangles[elements].astype(np.int64)
    if order == 1:
        return nodes
    return np.concatenate([nodes, mesh.n_points + mesh.element_edges[elements].astype(np.int64)], axis=1)


def _facet_entities(mesh, order, facets) -> np.ndarray:
    """(k, n_trace) int64 entities of facets in trace order: 2D lower node, higher node (, P2 n_points + edge); 3D
    DofMap3D.face_local_dofs order."""
    if _three_d(mesh):
        return _face_entities_3d(mesh, order, facets)
    ids = mesh.edges[facets].astype(np.int64)   # lower node first
    if order == 2:
        ids = np.concatenate([ids, (mesh.n_points + np.asarray(facets, dtype=np.int64))[:, None]], axis=1)
    return ids


def interface_facets(mesh, member, elements=None) -> np.ndarray:
    """Sorted int64 facets (2D edges, 3D faces) between an element of `member` and one outside it, both in
    `elements` (bool per element; None = all)."""
    pairs = _facet_elements(mesh).astype(np.int64)
    member = np.asarray(member, dtype=bool)
    within = np.ones(len(member), dtype=bool) if elements is None else np.asarray(elements, dtype=bool)
    both = (pairs >= 0).all(axis=1)
    ids, pairs = np.flatnonzero(both), pairs[both]
    keep = within[pairs].all(axis=1) & (member[pairs[:, 0]] != member[pairs[:, 1]])
    return ids[keep].astype(np.int64)


# ---- the split ----
def _checked_facets(mesh, facets, elements, label):
    """(sorted unique facets, bool split set, facet_elements int64) of an interface, None without facets; ValueError
    for a facet index out of range or a facet without a set element on both sides."""
    facets = np.unique(np.asarray(facets, dtype=np.int64))
    if not facets.size:
        return None
    facet_elements = _facet_elements(mesh).astype(np.int64)
    n_elements = mesh.n_elements
    member = np.ones(n_elements, dtype=bool) if elements is None else np.asarray(elements, dtype=bool)
    if member.shape != (n_elements,):
        raise ValueError(f'{label}: split element mask of shape {member.shape}, expected ({n_elements},)')
    if facets[0] < 0 or facets[-1] >= len(facet_elements):
        raise ValueError(f'{label}: an interface facet index lies outside 0 .. {len(facet_elements) - 1}')
    pairs = facet_elements[facets]
    inside = (pairs >= 0) & member[np.maximum(pairs, 0)]
    if not inside.all():
        count = int((~inside.all(axis=1)).sum())
        raise ValueError(f'{label}: {count} interface facet(s) have no element of the split set on one side (an outer '
                         'face, or beside a region outside it): an interface layer joins two sides; a one-sided '
                         'surface takes a Robin / impedance condition')
    return facets, member, facet_elements


def _linking_facets(facet_elements, facets, member) -> np.ndarray:
    """int64 facets that may join two incidences: no interface facet, both elements in the split set."""
    is_facet = np.zeros(len(facet_elements), dtype=bool)
    is_facet[facets] = True
    linking = ~is_facet & (facet_elements >= 0).all(axis=1)
    linking[linking] = member[facet_elements[linking]].all(axis=1)
    return np.flatnonzero(linking)


def _group_sides(n_entities, is_interface, member_ids, local, link_facets, link_entities, facet_elements, junctions,
                 label, where) -> tuple:
    """Sides of the interface entities on the split set (module header). local: (m, n_local) entities of the set
    elements member_ids in local slot order; link_facets (k,) / link_entities (k, t): the linking facets holding an
    interface entity and their entities; where(entity) -> a point (junction message). Returns (incidence_elements,
    incidence_slots, incidence_copies, origin) of the incidences that use a copy (InterfaceSplit fields)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    # incidences: (set element, local slot) of every interface entity, keyed element x n_entities + entity
    rows, slots = np.nonzero(is_interface[local])
    incidence_elements = member_ids[rows]
    incidence_entities = local[rows, slots]
    keys = incidence_elements * n_entities + incidence_entities
    key_order = np.argsort(keys, kind='stable')
    sorted_keys = keys[key_order]

    def incidence(wanted):
        position = key_order[np.minimum(np.searchsorted(sorted_keys, wanted), max(keys.size - 1, 0))]
        if not np.array_equal(keys[position], wanted):
            raise RuntimeError(f'{label}: an element of a linking facet misses an incidence (mesh tables disagree)')
        return position

    link_rows, link_columns = np.nonzero(is_interface[link_entities])
    linked = link_entities[link_rows, link_columns]
    sides = facet_elements[link_facets[link_rows]]
    first, second = incidence(sides[:, 0] * n_entities + linked), incidence(sides[:, 1] * n_entities + linked)
    count = keys.size
    graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, second)), shape=(count, count))
    n_groups, labels = connected_components(graph, directed=False)   # a group holds one entity (links keep it)
    group_entity = np.empty(n_groups, dtype=np.int64)
    group_entity[labels] = incidence_entities
    ranked = np.lexsort((incidence_elements, labels))                # per group its lowest element first
    ranked_labels = labels[ranked]
    starts = np.flatnonzero(np.r_[True, ranked_labels[1:] != ranked_labels[:-1]])
    group_low = np.empty(n_groups, dtype=np.int64)
    group_low[ranked_labels[starts]] = incidence_elements[ranked[starts]]
    group_order = np.lexsort((group_low, group_entity))              # by entity, then lowest element
    ordered_entities = group_entity[group_order]
    first_side = np.r_[True, ordered_entities[1:] != ordered_entities[:-1]]
    if not junctions:
        entity_starts = np.flatnonzero(first_side)
        sides_per_entity = np.diff(np.append(entity_starts, n_groups))
        crowded = ordered_entities[entity_starts[sides_per_entity > 2]]
        if crowded.size:
            raise ValueError(f'{label}: {int(sides_per_entity.max())} sides meet at '
                             f'{np.asarray(where(int(crowded[0]))).tolist()} (interfaces crossing or branching): '
                             'doubled dofs hold two sides only')
    copy_groups = group_order[~first_side]
    copy_index = np.full(n_groups, -1, dtype=np.int64)
    copy_index[copy_groups] = np.arange(copy_groups.size)
    incidence_copy = copy_index[labels]
    copied = incidence_copy >= 0
    return (incidence_elements[copied], slots[copied].astype(np.int64), incidence_copy[copied],
            group_entity[copy_groups])


def split_interface(mesh, order, facets, elements=None, *, junctions=True, label='interface layer',
                    electrode_facets=(), electrode_groups=None):
    """InterfaceSplit of the Lagrange P1 / P2 entities along interior `facets` (2D mesh edges, 3D mesh faces), sides
    grouped on `elements` (bool per element; None = all; module header); None without facets. ValueError for a facet
    without a set element on both sides (one-sided surfaces are Robin / impedance terms) and, with junctions=False, for
    an entity with more than two sides. electrode_facets: facets with exactly one set element (else ValueError), an
    electrode on their other side; electrode_groups (int >= 0 per facet; None: one electrode) names it: an entity gets
    one electrode copy per group (ElectrodeSides)."""
    if order not in (1, 2):
        raise ValueError(f'{label}: interface dofs split Lagrange P1 / P2 maps, got order {order!r}')
    electrode_facets = np.asarray(electrode_facets, dtype=np.int64).reshape(-1)
    n_entities = mesh.n_points + (mesh.n_edges if order == 2 else 0)
    checked = _checked_facets(mesh, facets, elements, label)
    if checked is None:
        if not electrode_facets.size:
            return None
        member = np.ones(mesh.n_elements, dtype=bool) if elements is None else np.array(elements, dtype=bool)
        if member.shape != (mesh.n_elements,):
            raise ValueError(f'{label}: split element mask of shape {member.shape}, expected ({mesh.n_elements},)')
        empty = np.zeros(0, dtype=np.int64)
        return _with_electrode_sides(mesh, InterfaceSplit(
            facets=empty, elements=member, order=int(order), n_entities=int(n_entities), incidence_elements=empty,
            incidence_slots=empty, incidence_copies=empty, origin=empty), electrode_facets, electrode_groups, label)
    facets, member, facet_elements = checked
    is_interface = np.zeros(n_entities, dtype=bool)
    is_interface[_facet_entities(mesh, order, facets).ravel()] = True
    member_ids = np.flatnonzero(member).astype(np.int64)
    candidates = _linking_facets(facet_elements, facets, member)
    candidates = candidates[is_interface[_facet_entities(mesh, 1, candidates)].any(axis=1)]   # P2 edges: nodes too

    def where(entity):
        return (mesh.points[entity] if entity < mesh.n_points
                else mesh.points[mesh.edges[entity - mesh.n_points]].mean(axis=0))

    elements_used, slots, copies, origin = _group_sides(
        n_entities, is_interface, member_ids, _element_entities(mesh, order, member_ids), candidates,
        _facet_entities(mesh, order, candidates), facet_elements, junctions, label, where)
    split = InterfaceSplit(facets=facets, elements=member.copy(), order=int(order), n_entities=int(n_entities),
                           incidence_elements=elements_used, incidence_slots=slots, incidence_copies=copies,
                           origin=origin)
    if not electrode_facets.size:
        return split
    return _with_electrode_sides(mesh, split, electrode_facets, electrode_groups, label)


def _with_electrode_sides(mesh, split, facets, groups, label):
    """`split` with the electrode sides of `facets` (split_interface electrode_facets / electrode_groups)."""
    groups = (np.zeros(facets.size, dtype=np.int64) if groups is None
              else np.asarray(groups, dtype=np.int64).reshape(-1))
    if groups.shape != facets.shape or (groups < 0).any():
        raise ValueError(f'{label}: the electrode sides need one group >= 0 per facet')
    ranked = np.argsort(facets, kind='stable')
    facets, groups = facets[ranked], groups[ranked]
    if (np.diff(facets) == 0).any():
        raise ValueError(f'{label}: an electrode facet is listed twice (one film per facet)')
    facet_elements = _facet_elements(mesh)
    if facets[0] < 0 or facets[-1] >= len(facet_elements):
        raise ValueError(f'{label}: an electrode facet index lies outside 0 .. {len(facet_elements) - 1}')
    pairs = facet_elements[facets].astype(np.int64)
    first, second = side_members(pairs, split.elements)
    if (first == second).any():
        raise ValueError(f'{label}: {int((first == second).sum())} electrode facet(s) do not have exactly one element '
                         'of the split set beside them: an electrode side closes a film whose other side is solved')
    entities = _facet_entities(mesh, split.order, facets)
    keys, copies = np.unique(groups[:, None] * split.n_entities + entities, return_inverse=True)
    sides = ElectrodeSides(facets=facets, elements=np.where(first, pairs[:, 0], pairs[:, 1]),
                           copies=split.n_copies + np.asarray(copies, dtype=np.int64).reshape(entities.shape),
                           first=split.n_copies, solved=split.elements, entities=np.unique(entities))
    return replace(split, facets=np.union1d(split.facets, facets),
                   origin=np.concatenate([split.origin, keys % split.n_entities]), electrode_sides=sides)


def split_nedelec_interface(mesh, order, faces, elements=None, *, junctions=False, label='interface layer'):
    """InterfaceSplit (family 'nedelec') of the tetrahedron Nedelec degree 1 / 2 dofs (fem.dofs3d numbering) along
    interior mesh `faces`, sides grouped on `elements` (bool per element; None = all) as split_interface groups the
    Lagrange entities (module header): the edges of the faces (a degree-2 edge copy is both its dofs; rim edges where
    the faces end inside the set stay shared), degree 2 also each face's own two dofs. None without faces; ValueError
    for a face without a set element on both sides and, junctions=False (default: a two-port holds two sides), for an
    edge with more than two sides."""
    if order not in (1, 2):
        raise ValueError(f'{label}: Nedelec dofs of degree 1 / 2 split, got degree {order!r}')
    if not _three_d(mesh):
        raise ValueError(f'{label}: split_nedelec_interface needs a tetrahedron mesh')
    checked = _checked_facets(mesh, faces, elements, label)
    if checked is None:
        return None
    faces, member, facet_elements = checked
    n_edges = int(mesh.n_edges)
    is_interface = np.zeros(n_edges, dtype=bool)
    is_interface[_face_edges(mesh, faces).ravel()] = True
    member_ids = np.flatnonzero(member).astype(np.int64)
    candidates = _linking_facets(facet_elements, faces, member)
    candidate_edges = _face_edges(mesh, candidates)
    keep = is_interface[candidate_edges].any(axis=1)
    candidates, candidate_edges = candidates[keep], candidate_edges[keep]

    def where(edge):
        return mesh.points[mesh.edges[edge]].mean(axis=0)

    elements_used, slots, copies, origin = _group_sides(
        n_edges, is_interface, member_ids, mesh.element_edges[member_ids].astype(np.int64), candidates,
        candidate_edges, facet_elements, junctions, label, where)
    if order == 1:
        return InterfaceSplit(facets=faces, elements=member.copy(), order=1, n_entities=n_edges,
                              incidence_elements=elements_used, incidence_slots=slots, incidence_copies=copies,
                              origin=origin, family='nedelec')
    pair = np.arange(2, dtype=np.int64)[None, :]
    edge_copies = int(origin.size)
    copy_elements = facet_elements[faces].max(axis=1)   # the higher element of each face takes its face-dof copies
    local_faces = np.argmax(mesh.element_faces[copy_elements] == faces[:, None], axis=1).astype(np.int64)
    face_rows = np.arange(faces.size, dtype=np.int64)[:, None]
    return InterfaceSplit(
        facets=faces, elements=member.copy(), order=2, n_entities=2 * (n_edges + int(mesh.n_faces)),
        incidence_elements=np.concatenate([np.repeat(elements_used, 2), np.repeat(copy_elements, 2)]),
        incidence_slots=np.concatenate([(2 * slots[:, None] + pair).ravel(), (12 + 2 * local_faces[:, None]
                                                                             + pair).ravel()]),
        incidence_copies=np.concatenate([(2 * copies[:, None] + pair).ravel(),
                                         (2 * edge_copies + 2 * face_rows + pair).ravel()]),
        origin=np.concatenate([(2 * origin[:, None] + pair).ravel(), (2 * n_edges + 2 * faces[:, None]
                                                                       + pair).ravel()]),
        family='nedelec')


# ---- maps with electrode sides ----
def _plain_facets(sides, mesh, facets) -> tuple:
    """(copy indices of the electrode sides on `facets`, the other facets with a solved element beside them, the other
    facets without one) of an edge_dofs / face_dofs query (module header "Electrode sides")."""
    facets = np.asarray(facets, dtype=np.int64).reshape(-1)
    on_film, position = sides.find(facets)
    plain = facets[~on_film]
    first, second = side_members(_facet_elements(mesh)[plain], sides.solved)
    beside = first | second
    return np.unique(sides.copies[position[on_film]]), plain[beside], plain[~beside]


@dataclass(frozen=True, eq=False)
class ElectrodeDofMap(DofMap):
    """Triangle Lagrange DofMap of a split with electrode sides (split_dof_map; module header): their copies are dofs of
    no element, present where the map holds the element beside the film."""
    electrode_sides: ElectrodeSides | None = None

    def edge_dofs(self, edges) -> np.ndarray:
        """DofMap.edge_dofs of the element sides (never an electrode copy), except film edges with an electrode side:
        the copies its electrode sits on; an edge beside no solved element leaves the film's entities out."""
        copies, beside, bare = _plain_facets(self.electrode_sides, self.mesh, edges)
        parts = [super().edge_dofs(beside)]
        if bare.size:
            loose = super().edge_dofs(bare)
            parts.append(loose[~np.isin(self.entity_ids()[loose], self.electrode_sides.entities)])
        ids = self.entity_count + copies
        found = np.minimum(np.searchsorted(self.global_ids, ids), max(self.n_dofs - 1, 0))
        parts.append(found[self.global_ids[found] == ids])
        return np.unique(np.concatenate(parts))

    def _dofs_of(self, ids) -> np.ndarray:
        found = super()._dofs_of(ids)
        return found[self.global_ids[found] < self.entity_count + self.electrode_sides.first]


@dataclass(frozen=True, eq=False)
class ElectrodeDofMap3D(DofMap3D):
    """Full-mesh tetrahedron Lagrange DofMap3D of a split with electrode sides (split_dof_map_3d; module header): their
    copies are the last dofs, used by no element."""
    electrode_sides: ElectrodeSides | None = None

    def face_dofs(self, faces) -> np.ndarray:
        """DofMap3D.face_dofs of the element sides (never an electrode copy), except film faces with an electrode side:
        the copies its electrode sits on; a face beside no solved element leaves the film's entities out."""
        sides = self.electrode_sides
        copies, beside, bare = _plain_facets(sides, self.mesh, faces)
        first_copy = self.entity_count + sides.first
        ids, loose = super().face_dofs(beside), super().face_dofs(bare)
        loose = loose[~np.isin(self.entity_ids()[loose], sides.entities)]
        return np.unique(np.concatenate([ids[ids < first_copy], loose, self.entity_count + copies]))


def electrode_side_dofs(dofs, facets) -> np.ndarray:
    """(k, n) dofs of the electrode sides of film facets in trace order (as facet_trace_dofs gives the element's).
    ValueError for a facet without an electrode side or whose solved element is not in the map."""
    sides = getattr(dofs, 'electrode_sides', None)
    if sides is None:
        raise ValueError('electrode_side_dofs: the map has no electrode sides')
    hit, position = sides.find(facets)
    if not hit.all():
        raise ValueError(f'electrode_side_dofs: {int((~hit).sum())} facet(s) have no electrode side')
    ids = dofs.entity_count + sides.copies[position]
    if _three_d(dofs.mesh):
        return ids
    found = np.minimum(np.searchsorted(dofs.global_ids, ids), max(dofs.n_dofs - 1, 0))
    if not np.array_equal(dofs.global_ids[found], ids):
        raise ValueError('electrode_side_dofs: the element beside a film facet is not in the map')
    return found


def held_region_dofs(dofs, mask) -> np.ndarray:
    """Sorted dofs a held element region (bool per element) holds on a map with electrode sides: those of its solved
    elements' own sides, and of its unsolved elements what their outline facets hold (edge_dofs / face_dofs: the
    electrode copies where a film lies on them), never the element side of a film through the region's inside."""
    sides, mesh = dofs.electrode_sides, dofs.mesh
    mask = np.asarray(mask, dtype=bool)
    own, dead = mask & sides.solved, mask & ~sides.solved
    if _three_d(mesh):
        own_dofs, outline_dofs = np.unique(dofs.element_dofs[own]), dofs.face_dofs
    else:
        positions = dofs.element_position[own]
        own_dofs, outline_dofs = np.unique(dofs.element_dofs[positions[positions >= 0]]), dofs.edge_dofs
    if not dead.any():
        return own_dofs
    outline = np.flatnonzero(one_sided(_facet_elements(mesh), dead))
    return held_side_dofs(dofs, np.union1d(own_dofs, outline_dofs(outline)), own_dofs)


def split_dof_map(dofs, split):
    """Triangle Lagrange DofMap with the copies of `split` (None: `dofs` itself): the map's incidences of copied
    entities take their copy (global id n_entities + j), renumbered compressed, so an original no map element uses any
    more drops out and copies used by no map element are absent; `copy_origin` set (fem.dofs.DofMap). With electrode
    sides an ElectrodeDofMap: the copies of the facets beside map elements follow."""
    if split is None:
        return dofs
    _check_split(dofs, split)
    local = dofs.global_ids[dofs.element_dofs]   # (m, n) entities
    position = dofs.element_position[split.incidence_elements]
    keep = position >= 0
    local[position[keep], split.incidence_slots[keep]] = split.n_entities + split.incidence_copies[keep]
    compressed = _compress(dofs.mesh, dofs.family, dofs.order, dofs.geometry_order, dofs.elements, local,
                           copy_origin=split.origin)
    sides = split.electrode_sides
    if sides is None:
        return compressed
    beside = dofs.element_position[sides.elements] >= 0   # their ids lie past every id an element uses
    global_ids = np.concatenate([compressed.global_ids, split.n_entities + np.unique(sides.copies[beside])])
    return ElectrodeDofMap(mesh=compressed.mesh, family=compressed.family, order=compressed.order,
                           geometry_order=compressed.geometry_order, elements=compressed.elements,
                           element_dofs=compressed.element_dofs, global_ids=global_ids,
                           element_position=compressed.element_position, copy_origin=split.origin,
                           electrode_sides=sides)


def split_dof_map_3d(dofs, split):
    """Full-mesh tetrahedron Lagrange (split_interface) or Nedelec (split_nedelec_interface) DofMap3D with the copies
    of `split` (None: `dofs` itself): n_dofs = n_entities + n_copies, originals keep their numbers, copy_origin set
    (fem.dofs3d.DofMap3D), split_elements the split set; the side-1 elements' element_dofs name the copies. With
    electrode sides an ElectrodeDofMap3D."""
    if split is None:
        return dofs
    _check_split(dofs, split)
    if dofs.n_dofs != split.n_entities:
        raise ValueError('split_dof_map_3d: the map is not the full-mesh map of the split')
    element_dofs = dofs.element_dofs.copy()
    element_dofs[split.incidence_elements, split.incidence_slots] = split.n_entities + split.incidence_copies
    if split.electrode_sides is not None:
        return ElectrodeDofMap3D(mesh=dofs.mesh, family=dofs.family, order=dofs.order, element_dofs=element_dofs,
                                 n_dofs=split.n_dofs, copy_origin=split.origin, split_elements=split.elements,
                                 electrode_sides=split.electrode_sides)
    return replace(dofs, element_dofs=element_dofs, n_dofs=split.n_dofs, copy_origin=split.origin,
                   split_elements=split.elements)


def _check_split(dofs, split) -> None:
    if dofs.family != split.family or dofs.order != split.order:
        raise ValueError(f'interface split of {split.family} order {split.order} on a {dofs.family} order '
                         f'{dofs.order} map')
    if dofs.copy_origin is not None:
        raise ValueError('interface split: the map holds copies already (split the unsplit map)')
    if dofs.entity_count != split.n_entities:
        raise ValueError('interface split: the map belongs to another mesh')


def held_side_dofs(dofs, ids, own_dofs) -> np.ndarray:
    """Sorted dofs of `ids` (every side of their entities, as edge_dofs / face_dofs give them) held by a region on a
    map with interface copies: of a split entity only the sides `own_dofs` (the dofs of the region's own solved
    elements) hold, unless the region's elements use none of its dofs (an unsolved held region beside a film end: every
    side held, as without the film)."""
    ids = np.unique(np.asarray(ids, dtype=np.int64))
    if dofs.copy_origin is None or not ids.size:
        return ids
    entity = dofs.entity_ids()
    counts = np.bincount(entity, minlength=int(entity.max(initial=-1)) + 1)
    split_ids = counts[entity[ids]] > 1
    own = np.isin(ids, np.asarray(own_dofs, dtype=np.int64))
    owned_entities = entity[ids[own]]
    drop = split_ids & ~own & np.isin(entity[ids], owned_entities)
    return ids[~drop]


# ---- traces ----
def edge_positions(dofs, edges, side) -> np.ndarray:
    """(k,) positions in dofs.elements of the element on `side` (0 / 1 of mesh.edge_elements) of each edge; -1 where
    that side is no map element."""
    elements = dofs.mesh.edge_elements[np.asarray(edges, dtype=np.int64), side].astype(np.int64)
    return np.where(elements >= 0, dofs.element_position[np.maximum(elements, 0)], -1)


def edge_local_dofs(dofs, element_dofs, edges, positions) -> np.ndarray:
    """(k, n) dofs (from element_dofs, original or split) of the trace of each edge in the element at map position
    `positions`, in trace order: lower node, higher node, (P2) the edge's mid node."""
    mesh = dofs.mesh
    edges = np.asarray(edges, dtype=np.int64)
    elements = dofs.elements[positions]
    corners = mesh.triangles[elements]
    nodes = mesh.edges[edges]
    columns = [np.argmax(corners == nodes[:, 0:1], axis=1), np.argmax(corners == nodes[:, 1:2], axis=1)]
    if dofs.order == 2:
        columns.append(3 + np.argmax(mesh.element_edges[elements] == edges[:, None], axis=1))
    return element_dofs[positions[:, None], np.stack(columns, axis=1)]


def trace_basis(order, t):
    """(values (q, n), t-derivatives (q, n)) of the Lagrange trace on [0, 1] in trace order."""
    if order == 1:
        return np.stack([1.0 - t, t], axis=1), np.stack([-np.ones_like(t), np.ones_like(t)], axis=1)
    values = np.stack([(1.0 - t) * (1.0 - 2.0 * t), t * (2.0 * t - 1.0), 4.0 * t * (1.0 - t)], axis=1)
    slopes = np.stack([4.0 * t - 3.0, 4.0 * t - 1.0, 4.0 - 8.0 * t], axis=1)
    return values, slopes


def edge_trace_rule(dofs, edges, axisymmetric, extra_degree):
    """(values (q, n), slopes d/ds (k, q, n), weights (k, q) incl. |dx/dt| and r, points (k, q, 2), tangents) of the
    edge traces (Gauss rule exact for degree 2 order + axisymmetric + extra_degree, + 2 on curved geometry)."""
    degree = 2 * dofs.order + int(axisymmetric) + extra_degree + (2 if dofs.geometry_order == 2 else 0)
    t, weights = gauss_line(degree)
    points, lengths, tangents = edge_geometry(dofs.mesh, edges, t, dofs.geometry_order)
    values, derivatives = trace_basis(dofs.order, np.asarray(t))
    slopes = derivatives[None, :, :] / lengths[..., None]
    line_weights = weights[None, :] * lengths
    if axisymmetric:
        line_weights = line_weights * points[..., 0]
    return values, slopes, line_weights, points, tangents


def _coefficient_on(coefficient, points, facets, n_facets, what) -> np.ndarray:
    """(k, q) or broadcastable values of a facet coefficient: a number, one per mesh facet (n_facets,), or a callable
    f(points (k, q, d), facets (k,))."""
    if callable(coefficient):
        return np.asarray(coefficient(points, facets))
    value = np.asarray(coefficient)
    if value.ndim == 0:
        return value
    if value.shape == (n_facets,):
        return value[facets][:, None]
    raise ValueError(f'{what} coefficient of shape {value.shape}: expected a number, ({n_facets},) or a callable')


def edge_trace_mass(dofs, edges, axisymmetric, coefficient=None) -> np.ndarray:
    """(k, n, n) int h phi_i phi_j ds (x r axisymmetric: per radian) of the edge traces in trace order; coefficient None
    (h = 1), a number (real or complex), one per mesh edge or callable f(points (k, q, 2), edges (k,))."""
    edges = np.asarray(edges, dtype=np.int64)
    values, _, weights, points, _ = edge_trace_rule(dofs, edges, axisymmetric, 0)
    if coefficient is not None:
        weights = weights * _coefficient_on(coefficient, points, edges, dofs.mesh.n_edges, 'interface')
    return np.einsum('qi,qj,kq->kij', values, values, weights)


def interface_trace_mass(dofs, facets, coefficient=1.0, axisymmetric=False) -> np.ndarray:
    """(k, n, n) int h phi_i phi_j dS of the facet traces in trace order (facet_trace_dofs): 2D edge_trace_mass (x r
    axisymmetric: per radian), 3D the face rule of fem.assembly3d (degree 2 order); coefficient as
    interface_coupling_matrix (a number real or complex, one per mesh facet, or callable f(points (k, q, d), facets
    (k,))). The film flux of a jump: mass @ (u0 - u1) per facet."""
    facets = np.asarray(facets, dtype=np.int64).reshape(-1)
    if _three_d(dofs.mesh):
        if axisymmetric:
            raise ValueError('interface_trace_mass: axisymmetric is a 2D (r, z) option')
        from .assembly3d import _face_terms
        _, basis, weights = _face_terms(dofs, facets, coefficient, 2 * dofs.order)
        return np.einsum('qi,qj,kq->kij', basis, basis, weights)
    return edge_trace_mass(dofs, facets, axisymmetric, coefficient)


def facet_trace_dofs(dofs, facets, elements) -> np.ndarray:
    """(k, n) dofs of the traces of facets in the given mesh elements (each holding its facet; -1 not allowed), in trace
    order (2D edge_local_dofs, 3D DofMap3D.face_local_dofs): the side of a split entity that element uses."""
    elements = np.asarray(elements, dtype=np.int64)
    if _three_d(dofs.mesh):
        return dofs.face_local_dofs(facets, elements=elements)
    positions = dofs.element_position[elements]
    if (positions < 0).any():
        raise ValueError('facet_trace_dofs: an element is not in the map')
    return edge_local_dofs(dofs, dofs.element_dofs, facets, positions)


def solid_side_dofs(dofs, edges, entities, local) -> np.ndarray:
    """(k, n) triangle Lagrange dofs of `entities` (k, n), each on its mesh edge of `edges`, as the map element beside
    the edge uses them: of a split entity the side of the body the edge belongs to. local (k, n): what the map without
    copies gives, kept there and for an edge beside no map element."""
    if dofs.copy_origin is None:
        return local
    edges = np.asarray(edges, dtype=np.int64)
    pairs = dofs.mesh.edge_elements[edges]
    positions = dofs.element_position[np.maximum(member_side(pairs, dofs.element_position >= 0), 0)]
    beside = np.flatnonzero(positions >= 0)
    element_dofs = dofs.element_dofs[positions[beside]]
    slots = np.argmax(dofs.entity_ids()[element_dofs][:, None, :] == entities[beside][:, :, None], axis=2)
    found = local.copy()
    found[beside] = np.take_along_axis(element_dofs, slots, axis=1)
    return found


def split_side_elements(split, mesh, facets) -> np.ndarray:
    """(k,) int64 element beside each facet (2D edges, 3D faces) whose trace a one-sided term or reading on it takes
    (facet_trace_dofs): member_side in the split set, on facets of no interface layer."""
    return member_side(_facet_elements(mesh)[np.asarray(facets, dtype=np.int64)], split.elements)


def facet_trace_weights(dofs, facets, coefficient=None, *, axisymmetric=False) -> np.ndarray:
    """(k, n) float64 int h phi_i dS of the facet traces in trace order (facet_trace_dofs; 2D edges, 3D faces): the
    row sums of the jump term's facet block, so sum(w * (u0 - u1)) over a layer is its flux and with h None (1) the
    area-weighted jump integral; coefficient as interface_coupling_matrix. Axisymmetric (2D only): x r, per radian."""
    return interface_trace_mass(dofs, facets, 1.0 if coefficient is None else coefficient, axisymmetric).sum(axis=2)


# ---- the jump term ----
def interface_coupling_matrix(dofs, facets, coefficient=1.0, *, elements=None, axisymmetric=False):
    """Host CSR (n_dofs, n_dofs) of int_facets h (u0 - u1)(v0 - v1) dS on a Lagrange P1 / P2 map with interface
    copies (split_dof_map / split_dof_map_3d; a 2D DofMap or a full-mesh DofMap3D): u0 / u1 the traces of the elements
    on the two sides (module header). h [unknown flux per unit jump]: sigma_film / d (resistive film), a contact
    conductance per area, j omega eps_film / d (dielectric film, complex), their sum, ... as a number, one per mesh
    facet or callable f(points (k, q, d), facets (k,)) (complex allowed: complex CSR). `elements` (bool per element,
    default every map element) are the solved ones: facets with no solved side are skipped, one with a single solved
    side raises (a film needs two solved sides), except on an electrode side of the map (ElectrodeSides: u0 the
    electrode's copies, u1 its element, which must be solved). Axisymmetric (2D only): x r, per radian. ValueError when
    a facet keeps one trace on both sides (dofs not split)."""
    mesh = dofs.mesh
    three_d = _three_d(mesh)
    if dofs.family != 'lagrange' or dofs.order not in (1, 2):
        raise ValueError('interface_coupling_matrix needs a Lagrange P1 / P2 map')
    if three_d and axisymmetric:
        raise ValueError('interface_coupling_matrix: axisymmetric is a 2D (r, z) option')
    facets = np.unique(np.asarray(facets, dtype=np.int64))
    solved = np.ones(mesh.n_elements, dtype=bool) if three_d else dofs.element_position >= 0
    if elements is not None:
        solved = solved & np.asarray(elements, dtype=bool)
    sides = getattr(dofs, 'electrode_sides', None)
    electrode = np.zeros(0, dtype=np.int64)
    if sides is not None:
        on_electrode, position = sides.find(facets)
        electrode, beside = facets[on_electrode], sides.elements[position[on_electrode]]
        if not solved[beside].all():
            raise ValueError(f'interface layer: the element beside {int((~solved[beside]).sum())} facet(s) under an '
                             'electrode is outside the solve (no conduction there): a film needs a solved region '
                             'against the electrode')
        facets = facets[~on_electrode]
    pairs = _facet_elements(mesh)[facets].astype(np.int64)
    inside = (pairs >= 0) & solved[np.maximum(pairs, 0)]
    count = inside.sum(axis=1)
    if (count == 1).any():
        raise ValueError(f'interface layer: {int((count == 1).sum())} facet(s) have a solved element on one side only '
                         '(the other is outside the solve: no conduction there); a film or contact layer joins two '
                         'solved regions; a contact on the outline of an unsolved electrode is a Robin condition')
    facets, pairs = facets[count == 2], pairs[count == 2]
    shape = (dofs.n_dofs, dofs.n_dofs)
    if not facets.size + electrode.size:
        return _to_csr([], [], [], shape)
    first = facet_trace_dofs(dofs, facets, pairs[:, 0])
    second = facet_trace_dofs(dofs, facets, pairs[:, 1])
    if electrode.size:
        first = np.concatenate([first, electrode_side_dofs(dofs, electrode)])
        second = np.concatenate([second, facet_trace_dofs(dofs, electrode, beside)])
        facets = np.concatenate([facets, electrode])
    if (first == second).all(axis=1).any():
        raise ValueError('interface layer: a facet keeps one dof per trace point on both sides (its dofs were not split: '
                         'split_interface on these facets first, or a one-element film whose both ends lie inside)')
    mass = interface_trace_mass(dofs, facets, coefficient, axisymmetric)
    block = np.block([[mass, -mass], [-mass, mass]])
    rows, columns, values = [], [], []
    append_blocks(rows, columns, values, np.concatenate([first, second], axis=1), block)
    return _to_csr(rows, columns, values, shape)
