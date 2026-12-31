"""Factor entry counts of a built element mesh from an elimination order made on it: nested dissection of the
elements with every region either cut again or swept front by front, whichever stores less; the a-priori size of a
sparse direct factor of a Lagrange operator on that mesh.

Cut: a region's elements are split by a plane normal to one axis: the elements lying wholly above it against the
rest, so the interface is the mesh surface just above the plane (a mesh line / layer where there is one) and elements
stacked over one footprint stay together (the tetrahedra of a swept prism column share their footprint, not their
centroids: a centroid split tears the column and its separator takes nodes of all three vertex columns). Every
position along every axis is looked at (the separator sizes of all of them are one running sum over the sorted
elements): a perforated slab or a graded mesh has thin places, and a cut through the mean instead of the thin place
counted up to 3 times the entries a graph partitioner needs. The nodes both halves share are the separator (S nodes),
eliminated after both halves: their factor columns hold the separator itself and every node of an earlier separator
the region touches (its border, B nodes): S (S + 1) / 2 + S B entries (George's count), plus the two halves. Sweep:
the region's nodes are eliminated in the order of their coordinate along its longest axis (a band order), the border
last: each node's row reaches back to its first neighbour (the envelope), each border node's row from its first
neighbour to the end; counted in both directions, the smaller kept. A region costs the smaller of the two, bottom up.
Cutting wins on compact 2D / 3D regions, sweeping on strips and thin slabs (a cut pays its two end borders on every
slice: 5 S^2 per element length of a strip against ~3.7 S^2 swept), so the count follows the shape and grading of the
mesh, which no growth law in the unknowns alone can. Both are orders a solver could use: whatever rule picks the cuts,
the count is what that order stores, an upper bound of what the best ordering stores, never a fit."""
import copy
import hashlib
from typing import NamedTuple

import numpy as np

LEAF_ELEMENTS = 48   # a region of at most this many elements is swept, never cut again
MAX_LEVELS = 64      # cut levels at most (a cut leaves both halves smaller: ~log2(elements) levels)
MAX_TIES = 8         # dofs on one row that are one place of a periodic cell (its corner), not an electrode
MAX_TIED_ORDERS = 4  # orders of tied sites (periodic faces, a sliding interface) kept per mesh
_FAR = np.iinfo(np.int64).max // 4


# choice of a cut (never part of the count): the entries of its separator + those expected of the halves, a half of n of
# the region's N nodes storing (n / N)^p of what the region does, p = 4/3 (3D) or ~1 (2D, n log n), the region itself
# HALVES_WEIGHT x (its smallest separator)^2: George's count of a cube / a square lies near 8 squared separators
HALVES_WEIGHT = 8.0
HALVES_EXPONENT = {2: 1.15, 3: 4.0 / 3.0}
SMALLEST_HALF = 0.2   # least share of a region's nodes on either side of a cut, where a cut allows it
_SAME_PLANE = 1e-9    # lowest coordinates closer than this (window = 1) are one mesh plane, never cut apart


def element_dissection_pairs(connectivity, node_points, element_lowest=None) -> int:
    """Factor entries of one triangle (diagonal included) in node pairs for the element -> node connectivity (m, local)
    of a mesh with node coordinates (n_nodes, dim); a vector operator stores (dofs per node)^2 entries per pair.
    element_lowest (m, dim): each element's lowest vertex coordinate, given when the cliques' points are not its
    vertices (Nedelec sites: edge midpoints / face centroids lie inside it); None = the lowest of its clique points."""
    return _dissected(connectivity, node_points, element_lowest)[0]


def _dissected(connectivity, node_points, element_lowest, ordered=False) -> tuple:
    """(node pairs of element_dissection_pairs, with ordered: the int32 place of every node in the elimination order
    that is counted, nodes of no element last: a factor in it stores at most the counted entries)."""
    connectivity = np.asarray(connectivity, dtype=np.int64)
    n_elements = int(connectivity.shape[0])
    if n_elements == 0:
        return 0, np.arange(len(node_points), dtype=np.int32) if ordered else None
    local = int(connectivity.shape[1])
    points = np.asarray(node_points, dtype=np.float64)
    n_nodes, dimensions = int(points.shape[0]), int(points.shape[1])
    in_mesh = np.zeros(n_nodes, dtype=bool)
    in_mesh[connectivity] = True
    shift = points[in_mesh].mean(axis=0)
    points = points - shift
    scale = float(np.abs(points[in_mesh]).max())
    if scale > 0.0:
        points = points / scale
    element_points = points[connectivity]
    centroids = element_points.mean(axis=1)
    if element_lowest is None:
        lowest = element_points.min(axis=1)         # an element's lowest coordinate along every axis
    else:   # the vertices: a cut then follows a mesh layer, never a zigzag through it
        lowest = np.asarray(element_lowest, dtype=np.float64) - shift
        if lowest.shape != (n_elements, dimensions):
            raise ValueError(f'element_lowest must have shape ({n_elements}, {dimensions}), got {lowest.shape}')
        if scale > 0.0:
            lowest = lowest / scale
    del element_points
    # node -> element incidences of the mesh's nodes, in node order (reduceat segments)
    flat = connectivity.ravel()
    by_node = np.argsort(flat, kind='stable')
    incidence_cells = by_node // local
    mesh_nodes = np.flatnonzero(in_mesh)
    incidence_starts = np.searchsorted(flat[by_node], mesh_nodes)
    mesh_index = np.cumsum(in_mesh) - 1
    by_lowest = [np.argsort(lowest[:, axis], kind='stable') for axis in range(dimensions)]   # elements along each axis
    slab = np.empty(n_elements, dtype=np.int64)     # an element's place among those of its region along the cut axis
    exponent = HALVES_EXPONENT.get(dimensions, 1.0)

    marked = np.zeros(n_nodes, dtype=bool)          # nodes of an earlier separator
    position = np.zeros(n_nodes, dtype=np.int64)    # sweep position of a node within its region
    node_region = np.zeros(n_nodes, dtype=np.int64)
    first_cell = np.empty(n_elements, dtype=np.int64)
    last_cell = np.empty(n_elements, dtype=np.int64)
    cell_ids = np.arange(n_elements)                # elements of the regions still being cut
    region = np.zeros(n_elements, dtype=np.int64)   # their region, compact per level
    n_regions = 1
    parents = np.zeros(1, dtype=np.int64)
    levels = []                                     # per level: (parent of each region, sweep cost, cut?, cut cost)
    places = []                                     # ordered: per level what _elimination_places reads
    for _ in range(MAX_LEVELS):
        cells = connectivity[cell_ids]
        interior = np.zeros(n_nodes, dtype=bool)    # nodes of these regions no separator holds
        interior[cells] = True
        interior &= ~marked
        inner = interior[cells]
        keep = inner.any(axis=1)                    # an element of separator nodes only adds nothing
        if not keep.all():
            cell_ids, region, cells, inner = cell_ids[keep], region[keep], cells[keep], inner[keep]
        if cell_ids.size == 0:
            break
        rows = np.arange(cell_ids.size)
        # an interior node lies in one region only (else an earlier separator would hold it)
        node_region[cells] = region[:, None]
        nodes = np.flatnonzero(interior)
        nodes_region = node_region[nodes]
        sizes = np.bincount(nodes_region, minlength=n_regions)
        element_counts = np.bincount(region, minlength=n_regions)
        counts = np.maximum(element_counts, 1).astype(np.float64)
        centres = centroids[cell_ids]
        means = np.stack([np.bincount(region, weights=centres[:, axis], minlength=n_regions) / counts
                          for axis in range(dimensions)], axis=1)
        spreads = np.stack([np.bincount(region, weights=centres[:, axis] ** 2, minlength=n_regions) / counts
                            for axis in range(dimensions)], axis=1) - means ** 2
        axis = np.argmax(spreads, axis=1)           # sweep axis of every region

        # sweep: positions of the interior nodes along their region's axis, each element's first / last position
        order = np.lexsort((points[nodes, axis[nodes_region]], nodes_region))
        starts = np.cumsum(sizes) - sizes
        position[nodes[order]] = np.arange(nodes.size) - starts[nodes_region[order]]
        cell_positions = position[cells]
        first = np.where(inner, cell_positions, _FAR).min(axis=1)
        last = np.where(inner, cell_positions, -1).max(axis=1)
        first_cell[:] = _FAR
        last_cell[:] = -1
        first_cell[cell_ids] = first
        last_cell[cell_ids] = last
        slot = mesh_index[nodes]
        node_first = np.minimum.reduceat(first_cell[incidence_cells], incidence_starts)[slot]
        node_last = np.maximum.reduceat(last_cell[incidence_cells], incidence_starts)[slot]
        node_position = position[nodes]
        ascending = np.bincount(nodes_region, weights=node_position - node_first + 1, minlength=n_regions)
        descending = np.bincount(nodes_region, weights=node_last - node_position + 1, minlength=n_regions)
        # border: the earlier separator nodes each region's elements touch, once per region, with the first / last
        # interior position they are joined to
        borders = np.zeros(n_regions, dtype=np.int64)
        touched = marked[cells]
        keys = (region[:, None] * n_nodes + cells)[touched]
        if keys.size:
            by_key = np.argsort(keys, kind='stable')
            keys = keys[by_key]
            key_rows = np.broadcast_to(rows[:, None], cells.shape)[touched][by_key]
            key_starts = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
            key_region = keys[key_starts] // n_nodes
            borders = np.bincount(key_region, minlength=n_regions)
            ascending += np.bincount(key_region, minlength=n_regions,
                                     weights=sizes[key_region] - np.minimum.reduceat(first[key_rows], key_starts))
            descending += np.bincount(key_region, minlength=n_regions,
                                      weights=np.maximum.reduceat(last[key_rows], key_starts) + 1)
        sweep = np.minimum(ascending, descending)

        # cut: every place between two mesh planes of a region above the leaf size, along every axis. A node lies in the
        # separator of a cut before place t when its first element is below t and its last is not: running sums over
        # the places give every separator (and half) at once. None valid: the region is swept as a leaf
        large = element_counts > LEAF_ELEMENTS
        region_of = np.full(n_elements, -1, dtype=np.int64)
        region_of[cell_ids] = np.where(large[region], region, -1)
        candidates = []
        for candidate in range(dimensions):
            if not large.any():
                break
            along = by_lowest[candidate]
            along = along[region_of[along] >= 0]
            along = along[np.argsort(region_of[along], kind='stable')]
            place_region = region_of[along]
            offsets = np.cumsum(np.bincount(place_region, minlength=n_regions)) - np.bincount(
                place_region, minlength=n_regions)
            slab[:] = _FAR
            slab[along] = np.arange(along.size)
            cut_nodes = large[nodes_region]
            slots = slot[cut_nodes]
            lowest_place = np.minimum.reduceat(slab[incidence_cells], incidence_starts)[slots]
            slab[slab == _FAR] = -1
            highest_place = np.maximum.reduceat(slab[incidence_cells], incidence_starts)[slots]
            ends = np.bincount(highest_place + 1, minlength=along.size + 1)
            open_nodes = np.cumsum(np.bincount(lowest_place + 1, minlength=along.size + 1) - ends)[:along.size]
            ended = np.cumsum(ends)[:along.size]
            total = sizes[place_region].astype(np.float64)
            under = ended - ended[offsets[place_region]]       # nodes wholly below the cut
            over = total - under - open_nodes
            heights = lowest[along, candidate]
            valid = np.zeros(along.size, dtype=bool)
            valid[1:] = (place_region[1:] == place_region[:-1]) & (heights[1:] > heights[:-1] + _SAME_PLANE)
            chosen = np.flatnonzero(valid)
            candidates.append((np.full(chosen.size, candidate), place_region[chosen],
                               open_nodes[chosen].astype(np.float64), under[chosen] / total[chosen],
                               over[chosen] / total[chosen], heights[chosen]))
        upper = np.zeros(cell_ids.size, dtype=bool)
        splits = np.zeros(n_regions, dtype=bool)
        if candidates and any(found[0].size for found in candidates):
            place_axis, place_region, open_nodes, under, over, heights = (np.concatenate(part)
                                                                          for part in zip(*candidates))
            balanced = np.minimum(under, over) >= SMALLEST_HALF
            fair = np.zeros(n_regions, dtype=bool)
            fair[place_region[balanced]] = True
            kept = balanced | ~fair[place_region]              # no balanced place: any place of the region
            place_axis, place_region, open_nodes, under, over, heights = (
                part[kept] for part in (place_axis, place_region, open_nodes, under, over, heights))
            smallest = np.full(n_regions, np.inf)
            np.minimum.at(smallest, place_region, open_nodes)
            cost = (open_nodes * (0.5 * open_nodes + borders[place_region])
                    + HALVES_WEIGHT * smallest[place_region] ** 2 * (under ** exponent + over ** exponent))
            ranked = np.lexsort((cost, place_region))
            best_places = ranked[np.concatenate(([True], np.diff(place_region[ranked]) > 0))]
            split_regions = place_region[best_places]
            splits[split_regions] = True
            cut_axes = np.zeros(n_regions, dtype=np.int64)
            planes = np.zeros(n_regions)
            cut_axes[split_regions] = place_axis[best_places]
            planes[split_regions] = heights[best_places]
            upper = splits[region] & (lowest[cell_ids, cut_axes[region]] >= planes[region])
        active = splits[region]
        below = np.bincount(cells[active & ~upper].ravel(), minlength=n_nodes) > 0
        above = np.bincount(cells[active & upper].ravel(), minlength=n_nodes) > 0
        separator = below & above & ~marked
        # a separator node is unmarked and touched at this level: node_region holds its current region
        separator_sizes = np.bincount(node_region[separator], minlength=n_regions)
        cut = np.zeros(n_regions)
        if active.any():
            cut = separator_sizes * (separator_sizes + 1) / 2.0 + separator_sizes * borders
            marked |= separator
        levels.append((parents, sweep, splits, cut))
        if ordered:   # a descending sweep reads its positions backwards
            swept = np.where((ascending <= descending)[nodes_region], node_position,
                             sizes[nodes_region] - 1 - node_position)
            held = np.flatnonzero(separator)
            places.append((nodes.astype(np.int32), nodes_region.astype(np.int32), swept.astype(np.int32), sizes,
                           held, node_region[held]))
        if not active.any():
            break
        child = 2 * region[active] + upper[active]
        used = np.flatnonzero(np.bincount(child, minlength=2 * n_regions))
        relabel = np.zeros(2 * n_regions, dtype=np.int64)
        relabel[used] = np.arange(used.size)
        cell_ids, region = cell_ids[active], relabel[child]
        parents, n_regions = used // 2, int(used.size)
        if ordered:
            places[-1] += (used % 2 == 1,)

    # bottom up: a region stores the smaller of its sweep and its cut with both halves
    best, child_parents, cuts = None, None, []
    for level_parents, sweep, splits, cut in reversed(levels):
        if best is None:   # the deepest level: no halves counted below it
            total = sweep
        else:
            halves = np.bincount(child_parents, weights=best, minlength=sweep.size)
            total = np.where(splits, np.minimum(sweep, cut + halves), sweep)
        best, child_parents = total, level_parents
        cuts.append(total < sweep)
    pairs = 0 if best is None else int(round(float(best.sum())))
    return pairs, _elimination_places(n_nodes, places, levels, cuts[::-1]) if ordered else None


def _elimination_places(n_nodes, places, levels, cuts) -> np.ndarray:
    """The places of _dissected, top down: a region takes a run of places; cut, the lower half stands first in it, then
    the upper one, the separator last; swept, its nodes in their sweep positions. places per level: (nodes, their
    region, sweep position, nodes per region, separator nodes, their region, next level's regions: the upper half?)"""
    position = np.full(n_nodes, -1, dtype=np.int64)
    start = np.zeros(1, dtype=np.int64)      # first place of every region of the level, -1: inside a swept one
    for level, (nodes, nodes_region, swept, sizes, held, held_region, *upper) in enumerate(places):
        cut = cuts[level] & (start >= 0)
        rest = (start >= 0) & ~cut
        here = rest[nodes_region]
        position[nodes[here]] = start[nodes_region[here]] + swept[here]
        if not cut.any():
            break
        parents, child_sizes, upper = levels[level + 1][0], places[level + 1][3], upper[0]
        lower_sizes = np.bincount(parents[~upper], weights=child_sizes[~upper], minlength=sizes.size).astype(np.int64)
        own = cut[held_region]
        held, held_region = held[own], held_region[own]
        counts = np.bincount(held_region, minlength=sizes.size)
        by_region = np.argsort(held_region, kind='stable')
        firsts = np.cumsum(counts) - counts
        position[held[by_region]] = (start + sizes - counts - firsts)[held_region[by_region]] + np.arange(held.size)
        start = np.where(cut[parents], start[parents] + np.where(upper, lower_sizes[parents], 0), -1)
    outside = position < 0      # nodes of no element
    position[outside] = n_nodes - np.count_nonzero(outside) + np.arange(np.count_nonzero(outside))
    return position.astype(np.int32)


class PartCount(NamedTuple):
    """The elements an operator lives on (all of the mesh or a part of it), counted for one kind of element."""
    pairs: int       # element_dissection_pairs of their dof sites
    sites: int       # dof sites they touch
    vertices: int    # mesh nodes they touch
    extent: tuple    # (lo, hi per axis [m]) of those nodes, () without elements
    tied: bool = False   # counted with the sites of its periodic sides as one (periodic_roots)


class MeshDissection:
    """element_dissection_pairs of a built TriangleMesh / TetrahedronMesh per Lagrange order (1: its nodes, 2: nodes
    and edge midpoints) or Nedelec degree, on all its elements or on a part of them (with_parts), counted on first use
    and kept; holds the mesh's arrays."""

    _part_elements = None

    def __init__(self, mesh):
        self._cells = mesh.tets if hasattr(mesh, 'tets') else mesh.triangles
        self._element_edges = mesh.element_edges
        self._edges = mesh.edges
        self._points = mesh.points
        self._faces = getattr(mesh, 'faces', None)                   # tetrahedra only
        self._element_faces = getattr(mesh, 'element_faces', None)
        self.n_points = int(mesh.n_points)
        self.n_edges = int(mesh.n_edges)
        self.digest = mesh.digest
        self._counts = {}   # (element, order, part) -> PartCount, one dict for every with_parts copy
        self._positions = {}   # (element, order, digests of the elements and of the ties) -> site_positions, likewise
        self._counted_roots = {}   # (element, order, digest of the elements) -> the periodic ties that were counted

    def with_parts(self, part_elements):
        """This count (the same kept numbers) with part_elements(part) -> bool per element, which says what the keys
        that count(part=) gets mean (model.meshing.part_elements)."""
        painted = copy.copy(self)
        painted._part_elements = part_elements
        return painted

    def __eq__(self, other):
        """Equal for the same mesh (its digest): GUI built counts delivered twice compare equal."""
        return isinstance(other, MeshDissection) and other.digest == self.digest

    __hash__ = None

    def element_lowest(self) -> np.ndarray:
        """(m, dim) lowest vertex coordinate of every element (element_dissection_pairs element_lowest)."""
        return np.asarray(self._points, dtype=np.float64)[np.asarray(self._cells, dtype=np.int64)].min(axis=1)

    def node_cliques(self, order) -> tuple:
        """(element -> node connectivity, node points, element_lowest) of Lagrange elements of this order (1 or 2)."""
        cells = np.asarray(self._cells, dtype=np.int64)
        points = np.asarray(self._points, dtype=np.float64)
        if int(order) == 2:
            cells = np.hstack([cells, self.n_points + np.asarray(self._element_edges, dtype=np.int64)])
            points = np.vstack([points, points[np.asarray(self._edges, dtype=np.int64)].mean(axis=1)])
        return cells, points, self.element_lowest()

    def penalty_cliques(self, order, elements=None) -> tuple:
        """node_cliques of a triangle operator whose edge terms couple both elements of an edge (interior penalty
        plates): one clique per edge, of the dofs of the elements it joins (elements: bool per element, those that carry
        the operator). None is without an edge."""
        cells, points, lowest = self.node_cliques(order)
        rows = np.arange(len(cells)) if elements is None else np.flatnonzero(elements)
        sides = np.asarray(self._element_edges, dtype=np.int64)[rows].ravel()
        by_edge = np.argsort(sides, kind='stable')
        sides, members = sides[by_edge], np.repeat(rows, 3)[by_edge]
        first = np.flatnonzero(np.concatenate(([True], sides[1:] != sides[:-1])))
        last = np.append(first[1:], sides.size) - 1      # the same element at an edge of one
        one, other = members[first], members[last]
        return np.hstack([cells[one], cells[other]]), points, np.minimum(lowest[one], lowest[other])

    def _cliques(self, element, order, elements=None) -> tuple:
        """The cliques of one kind of element ('lagrange', 'penalty', 'nedelec', 'lagrange+nedelec': both fields, the
        nedelec sites behind), of the elements chosen."""
        if element == 'penalty':
            return self.penalty_cliques(order, elements)
        if element == 'lagrange+nedelec':
            cells, points, lowest = self.node_cliques(order)
            others, sites, _ = self.nedelec_cliques(order)
            cells, points = np.hstack([cells, len(points) + others]), np.vstack([points, sites])
        else:
            cells, points, lowest = (self.nedelec_cliques if element == 'nedelec' else self.node_cliques)(order)
        return (cells, points, lowest) if elements is None else (cells[elements], points, lowest[elements])

    def count(self, element, order, part=None, periodic=()) -> PartCount:
        """PartCount of Lagrange (element 'lagrange'; 'penalty': penalty_cliques) or 'nedelec' elements of this order,
        counted on first use; part: a hashable name of the elements the operator lives on (with_parts), None = the
        whole mesh; periodic: bool per axis, True where it closes on itself (periodic_roots; PartCount.tied)."""
        key = _count_key(element, order, part, periodic)
        if key not in self._counts:
            self._counts[key] = self._counted(key)
        return self._counts[key]

    def _counted(self, key) -> PartCount:
        element, order, part, periodic = key
        chosen = None
        if part is not None:
            if self._part_elements is None:
                raise ValueError('MeshDissection.count: a part of the mesh needs with_parts')
            chosen = np.asarray(self._part_elements(part), dtype=bool)
            if chosen.all():
                return self.count(element, order, None, periodic)
        cells, points, lowest = self._cliques(element, order, chosen)
        vertices = np.asarray(self._cells) if chosen is None else np.asarray(self._cells)[chosen]
        corners = np.asarray(self._points, dtype=np.float64)[_touched(vertices, self.n_points)]
        extent = (tuple(np.stack([corners.min(axis=0), corners.max(axis=0)], axis=1).ravel().tolist()) if len(corners)
                  else ())
        roots = periodic_roots(cells, points, np.asarray(self._points, dtype=np.float64), periodic)
        if roots is not None:
            cells = roots[cells]
        pairs, positions = _dissected(cells, points, lowest, ordered=True)
        # what a SuperLU of the run eliminates by
        self._positions[element, order, _digest(chosen), _digest(roots)] = positions
        if roots is not None:
            self._counted_roots[element, order, _digest(chosen)] = roots
        return PartCount(pairs, _touched(cells, len(points)).size, len(corners), extent, roots is not None)

    def site_positions(self, element, order, elements=None, roots=None, counted_only=False) -> np.ndarray:
        """(n_sites,) int32 place of every dof site in the elimination order that count() counts, for the operator on
        `elements` (bool per element, None = all); sites of no such element last. roots: (n_sites,) int64 site that
        each site is tied to (itself without a tie: periodic faces), eliminated as one site at its place. Kept from
        the count of the same elements; counted_only: None instead of a new pass."""
        order = 2 if int(order) == 2 else 1
        if elements is not None and np.all(elements):
            elements = None
        key = element, order, _digest(elements), _digest(roots)
        counted = self._counted_roots.get(key[:3])
        if key not in self._positions and roots is not None and counted is not None:
            tied = roots != np.arange(roots.size)
            if tied.any() and np.array_equal(roots[tied], counted[:roots.size][tied]):   # the others are held
                key = (*key[:3], _digest(counted))
        if key not in self._positions:
            if counted_only:
                return None
            cells, points, lowest = self._cliques(element, order, elements)
            if roots is not None:
                cells = np.asarray(roots, dtype=np.int64)[cells]
                tied = [kept for kept in self._positions if kept[3]]      # a turning rotor ties anew every step
                for kept in tied[:len(tied) - MAX_TIED_ORDERS + 1]:
                    del self._positions[kept]
            self._positions[key] = _dissected(cells, points, lowest, ordered=True)[1]
        return self._positions[key]

    def nedelec_cliques(self, order) -> tuple:
        """(element -> dof-site connectivity, site points, element_lowest) of Nedelec elements of this degree (1: edge
        sites, 2: edge and face (triangles: element) sites, at edge midpoints / face / element centroids; dofs couple
        exactly when their sites share an element). The cut takes the vertices' lowest coordinate: the sites' lowest
        lies 1/3 - 1/2 of an element above the layer below it, which split the elements of a layer apart (separators
        zigzagging through it: 1.77x cuDSS's entries on an 87k-element nanobeam mesh while its node graph counted
        0.97x)."""
        points = np.asarray(self._points, dtype=np.float64)
        cells = np.asarray(self._element_edges, dtype=np.int64)
        sites = points[np.asarray(self._edges, dtype=np.int64)].mean(axis=1)
        if int(order) == 2 and self._element_faces is None:   # triangles: one interior site per element
            elements = np.asarray(self._cells, dtype=np.int64)
            cells = np.hstack([cells, self.n_edges + np.arange(len(elements), dtype=np.int64)[:, None]])
            sites = np.vstack([sites, points[elements].mean(axis=1)])
        elif int(order) == 2:
            cells = np.hstack([cells, self.n_edges + np.asarray(self._element_faces, dtype=np.int64)])
            sites = np.vstack([sites, points[np.asarray(self._faces, dtype=np.int64)].mean(axis=1)])
        return cells, sites, self.element_lowest()

    def counted(self) -> dict:
        """{(element, order, part, periodic): PartCount} counted so far."""
        return dict(self._counts)

    def known_only(self) -> 'CountedPairs':
        """This count without new passes: None for what is not counted by now."""
        return CountedPairs(self)


def _touched(cells, n_sites) -> np.ndarray:
    """Sorted ids of the sites that `cells` name (np.unique, 20 times faster)."""
    named = np.zeros(n_sites, dtype=bool)
    named[cells] = True
    return np.flatnonzero(named)


def _digest(values) -> str:
    """Key of an array ('' for None)."""
    if values is None:
        return ''
    values = np.ascontiguousarray(values)
    return hashlib.blake2b(values.view(np.uint8).data, digest_size=16).hexdigest()


def dof_sites(dofs) -> np.ndarray:
    """(n_dofs,) int64 dof site (MeshDissection.site_positions) of every dof of a DofMap / DofMap3D: Lagrange its node
    or edge, Nedelec its edge, face or element; an interface copy: that of its original."""
    return dofs.entity_ids() // (dofs.order if dofs.family == 'nedelec' else 1)


def free_rows(free) -> np.ndarray:
    """row_of_dof (expect_order) of an operator restricted to the dofs of a bool mask."""
    free = np.asarray(free, dtype=bool).reshape(-1)
    return np.where(free, np.cumsum(free) - 1, -1)


def prolongation_rows(prolongation) -> np.ndarray:
    """row_of_dof (expect_order) of P^H A P, x = P x_r (scipy sparse): the one column of a dof; -1 for a dof of none
    (held) or of several (it moves with a rigid connector)."""
    matrix = prolongation.tocsr()
    single = np.diff(matrix.indptr) == 1
    rows = np.full(matrix.shape[0], -1, dtype=np.int64)
    rows[single] = matrix.indices[matrix.indptr[:-1][single]]
    return rows


def solved_rows(n_dofs, free, reduction=None) -> np.ndarray:
    """row_of_dof (expect_order) of an operator on the dofs `free` (ids in the order of its rows, or a bool mask) of
    n_dofs; reduction: the fem.periodic_constraints.MasterSlaveReduction of these dofs, x_free = P x_r."""
    free = np.asarray(free)
    free = np.flatnonzero(free) if free.dtype == bool else free
    rows = np.full(n_dofs, -1, dtype=np.int64)
    rows[free] = np.arange(free.size) if reduction is None else reduction.column
    return rows


def reduced_order(positions_of, site_of_dof, row_of_dof, n_rows):
    """(n_rows,) int64 elimination order of the rows of a reduced finite element operator (None where positions_of
    gives None). site_of_dof: dof site per dof; row_of_dof: the row it solves, -1 for none; several dofs on one row are
    tied (periodic faces). positions_of(roots): site_positions with these ties (roots None: no tie). A row of more than
    MAX_TIES dofs (an electrode, a rigid connector) or of no dof (a multiplier) reaches across the mesh: it comes
    last."""
    site_of_dof, row_of_dof = np.asarray(site_of_dof, dtype=np.int64), np.asarray(row_of_dof, dtype=np.int64)
    dofs = np.flatnonzero(row_of_dof >= 0)
    rows, sites = row_of_dof[dofs], site_of_dof[dofs]
    members = np.bincount(rows, minlength=n_rows)
    local = members[rows] <= MAX_TIES
    rows, sites = rows[local], sites[local]
    nowhere = np.iinfo(np.int64).max
    first = np.full(n_rows, nowhere)
    np.minimum.at(first, rows, sites)
    roots = None
    if (first[rows] != sites).any():
        roots = np.arange(int(site_of_dof.max()) + 1)
        np.minimum.at(roots, sites, first[rows])
        while not np.array_equal(roots[roots], roots):
            roots = roots[roots]
    positions = positions_of(roots)
    if positions is None:
        return None
    place = np.full(n_rows, positions.size, dtype=np.int64)
    known = first < nowhere
    place[known] = positions[first[known] if roots is None else roots[first[known]]]
    return np.argsort(place, kind='stable')


# rows from which triangles are eliminated in the counted order where the estimate has counted it: SuperLU's minimum
# degree fills 0.6 .. 1.2 of the count below, and takes 0.3 .. 0.6 s against 0.2 .. 0.3 s in the given order there
TRIANGLE_ORDER_ROWS = 100_000
# order_pays: rows^2 / elements from which an order that has not been counted is worked out for triangles, and the rows
# from which it always is: there minimum degree comes near direct_estimates.triangle_factor_bound (0.86 of it at 5e5
# rows of linear elements, 1.03 at 7.8e5)
TRIANGLE_ORDER_WORK = 500_000
TRIANGLE_ORDER_MAX_ROWS = 600_000


def expect_order(runtime, dofs, row_of_dof, *, n_rows=None, **operator) -> None:
    """Tell the SuperLU factorisations of a runtime (SparseDirectSolver, ArpackShiftInvertSolver) the
    elimination_order of the operators of n_rows rows to come (None: those of row_of_dof), worked out at the first."""
    if not hasattr(runtime, 'expect_order'):      # an iterative solver
        return
    n_rows = int(np.max(row_of_dof, initial=-1)) + 1 if n_rows is None else int(n_rows)
    runtime.expect_order(n_rows, lambda: elimination_order(dofs, row_of_dof, n_rows, **operator))


def elimination_order(dofs, row_of_dof, n_rows, site_of_dof=None, components=1, elements=None, element=None):
    """(n_rows,) elimination order the memory estimate counts for an operator on a DofMap / DofMap3D, None to leave it
    to SuperLU's minimum degree. row_of_dof (free_rows, solved_rows, prolongation_rows) over its system dofs,
    `components` per dof of the map, or any with their site_of_dof; elements: bool per mesh element, those that carry
    the operator (None: the map's own); n_rows: with the rows of no dof (circuits, conductors, an exterior: eliminated
    last); element: the kind of `_cliques` (None: the map's family). Tetrahedra: always (minimum degree fills up to
    2.5 x more there and takes up to 7 x as long); triangles: an order the estimate has counted from
    TRIANGLE_ORDER_ROWS, a new one where order_pays."""
    mesh = dofs.mesh
    if elements is None and getattr(dofs, 'elements', None) is not None:      # the 2D map of a part of the mesh
        elements = element_mask(mesh, dofs.elements)
    counted_only = getattr(mesh, 'tets', None) is None and not order_pays(mesh, n_rows, elements)
    if counted_only and n_rows < TRIANGLE_ORDER_ROWS:
        return None
    sites = np.repeat(dof_sites(dofs), components) if site_of_dof is None else site_of_dof
    return reduced_order(lambda roots: mesh.dissection.site_positions(element or dofs.family, dofs.order, elements,
                                                                      roots, counted_only), sites, row_of_dof, n_rows)


def order_pays(mesh, n_rows, elements=None) -> bool:
    """Whether a new pass over the triangles of an operator (elements: bool per element, None = all) takes less time
    than it saves in one factorisation of n_rows rows against SuperLU's minimum degree."""
    # The pass takes a time ~ elements, the saving grows as rows^2 on a square, a strip saving that of the squares it is
    # made of. A vertex with four elements round it goes first in minimum degree, with the edges to it, and leaves a
    # mesh of quadrilaterals, for which that order is good: only the other rows count. One real factorisation (one core,
    # builtin and gmsh meshes), minimum degree -> pass + order + factor: quadratic elements 1.2e5 rows 1.0 -> 1.2 s,
    # 2.4e5 rows 2.7 -> 3.0 s, 2.7e5 rows 4.5 -> 3.3 s; in two components 2.1e5 rows 3.9 -> 2.3 s, 5.3e5 rows
    # 25 -> 10 s; linear elements 1.5e5 rows 1.8 -> 3.8 s; a 10:1 strip, 6e5 rows 4.3 -> 7 s
    n_elements = mesh.n_elements if elements is None else int(np.count_nonzero(elements))
    least = min(TRIANGLE_ORDER_WORK * n_elements, TRIANGLE_ORDER_MAX_ROWS ** 2)
    if float(n_rows) ** 2 < least or not n_elements:
        return False
    corners = np.asarray(mesh.points)[_touched(mesh.triangles if elements is None else mesh.triangles[elements],
                                               mesh.n_points)]
    spans = np.ptp(corners, axis=0)
    centres = np.count_nonzero(np.bincount(np.asarray(mesh.edges).ravel()) == 4)
    left = n_rows * (1.0 - 5.0 * centres / (mesh.n_points + mesh.n_edges))
    return left ** 2 * float(spans.min() / spans.max()) >= least


def element_mask(mesh, elements) -> np.ndarray:
    """Bool per mesh element of element ids."""
    mask = np.zeros(mesh.n_elements, dtype=bool)
    mask[elements] = True
    return mask


def periodic_roots(cells, points, mesh_points, periodic):
    """(n_sites,) int64 site that each clique site is one with when the mesh closes on itself along the axes `periodic`:
    the lowest number of a site of the last plane and its image on the first. None without such an axis that the
    cliques reach on both ends, or where the sites of the two planes are no images of each other."""
    sites = _touched(cells, len(points))
    roots = np.arange(len(points), dtype=np.int64)
    tied = False
    for axis in np.flatnonzero(periodic):
        first, last = mesh_points[:, axis].min(), mesh_points[:, axis].max()
        tolerance = 1e-6 * float(np.ptp(mesh_points, axis=0).max())
        low, high = (sites[np.abs(points[sites, axis] - end) <= tolerance] for end in (first, last))
        if not low.size or not high.size:
            continue
        others = [other for other in range(points.shape[1]) if other != axis]
        low, high = (side[np.lexsort(np.round(points[side][:, others] / (10.0 * tolerance)).T)] for side in (low, high))
        if low.size != high.size or np.abs(points[low][:, others] - points[high][:, others]).max() > 10.0 * tolerance:
            return None
        image = np.arange(len(points), dtype=np.int64)
        image[high] = low
        roots, tied = image[roots], True
    if not tied:
        return None
    lowest = np.arange(len(points), dtype=np.int64)
    np.minimum.at(lowest, roots, np.arange(len(points)))
    return lowest[roots]


def _count_key(element, order, part, periodic=()) -> tuple:
    return element, 2 if int(order) == 2 else 1, part, tuple(map(bool, periodic)) if any(periodic) else ()


class CountedPairs:
    """What a MeshDissection has counted by now, for a caller that must not wait for a count (a GUI's thread, a memory
    estimate whose upper bound may do): counts that are not there are None (direct_estimates.mesh_factor_entries: the
    upper bound for the size), noted in `missing` and asked of `ask(element, order, part, periodic)` once."""

    def __init__(self, dissection, ask=None):
        self.digest, self.known = dissection.digest, dissection.counted()
        self.missing = 0        # counts asked for that were not there
        self._ask, self._asked = ask, set()

    def counted(self) -> dict:
        return dict(self.known)

    def known_only(self) -> 'CountedPairs':
        """The same counts, the missing ones asked of nobody."""
        return CountedPairs(self)

    def __eq__(self, other):
        return isinstance(other, CountedPairs) and (other.digest, other.known) == (self.digest, self.known)

    __hash__ = None

    def count(self, element, order, part=None, periodic=()):
        key = _count_key(element, order, part, periodic)
        if key not in self.known:
            self.missing += 1
            if self._ask is not None and key not in self._asked:
                self._asked.add(key)
                self._ask(*key)
        return self.known.get(key)
