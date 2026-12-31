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
from typing import NamedTuple

import numpy as np

LEAF_ELEMENTS = 48   # a region of at most this many elements is swept, never cut again
MAX_LEVELS = 64      # cut levels at most (a cut leaves both halves smaller: ~log2(elements) levels)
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
    connectivity = np.asarray(connectivity, dtype=np.int64)
    n_elements = int(connectivity.shape[0])
    if n_elements == 0:
        return 0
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
            places = np.flatnonzero(valid)
            candidates.append((np.full(places.size, candidate), place_region[places],
                               open_nodes[places].astype(np.float64), under[places] / total[places],
                               over[places] / total[places], heights[places]))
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
        if not active.any():
            break
        child = 2 * region[active] + upper[active]
        used = np.flatnonzero(np.bincount(child, minlength=2 * n_regions))
        relabel = np.zeros(2 * n_regions, dtype=np.int64)
        relabel[used] = np.arange(used.size)
        cell_ids, region = cell_ids[active], relabel[child]
        parents, n_regions = used // 2, int(used.size)

    # bottom up: a region stores the smaller of its sweep and its cut with both halves
    best, child_parents = None, None
    for level_parents, sweep, splits, cut in reversed(levels):
        if best is None:   # the deepest level: no halves counted below it
            total = sweep
        else:
            halves = np.bincount(child_parents, weights=best, minlength=sweep.size)
            total = np.where(splits, np.minimum(sweep, cut + halves), sweep)
        best, child_parents = total, level_parents
    return 0 if best is None else int(round(float(best.sum())))


class PartCount(NamedTuple):
    """The elements an operator lives on (all of the mesh or a part of it), counted for one kind of element."""
    pairs: int       # element_dissection_pairs of their dof sites
    sites: int       # dof sites they touch
    vertices: int    # mesh nodes they touch
    extent: tuple    # (lo, hi per axis [m]) of those nodes, () without elements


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

    def count(self, element, order, part=None) -> PartCount:
        """PartCount of Lagrange (element 'lagrange') or 'nedelec' elements of this order, counted on first use; part:
        a hashable name of the elements the operator lives on (with_parts), None = the whole mesh."""
        key = _count_key(element, order, part)
        if key not in self._counts:
            self._counts[key] = self._counted(key)
        return self._counts[key]

    def _counted(self, key) -> PartCount:
        element, order, part = key
        chosen = None
        if part is not None:
            if self._part_elements is None:
                raise ValueError('MeshDissection.count: a part of the mesh needs with_parts')
            chosen = np.asarray(self._part_elements(part), dtype=bool)
            if chosen.all():
                return self.count(element, order)
        cells, points, lowest = (self.nedelec_cliques if element == 'nedelec' else self.node_cliques)(order)
        vertices = np.asarray(self._cells)
        if chosen is not None:
            cells, lowest, vertices = cells[chosen], lowest[chosen], vertices[chosen]
        corners = np.asarray(self._points, dtype=np.float64)[np.unique(vertices)]
        extent = (tuple(np.stack([corners.min(axis=0), corners.max(axis=0)], axis=1).ravel().tolist()) if len(corners)
                  else ())
        return PartCount(element_dissection_pairs(cells, points, element_lowest=lowest), int(np.unique(cells).size),
                         len(corners), extent)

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
        """{(element, order, part): PartCount} counted so far."""
        return dict(self._counts)


def _count_key(element, order, part) -> tuple:
    return element, 2 if int(order) == 2 else 1, part


class CountedPairs:
    """What a MeshDissection has counted by now, for a thread that must not wait for a count (a GUI's): counts that are
    not there are None (direct_estimates.mesh_factor_entries: the figure from before the build) and asked of
    `ask(element, order, part)` once."""

    def __init__(self, dissection, ask):
        self.digest, self.known = dissection.digest, dissection.counted()
        self._ask, self._asked = ask, set()

    def __eq__(self, other):
        return isinstance(other, CountedPairs) and (other.digest, other.known) == (self.digest, self.known)

    __hash__ = None

    def count(self, element, order, part=None):
        key = _count_key(element, order, part)
        if key not in self.known and key not in self._asked:
            self._asked.add(key)
            self._ask(*key)
        return self.known.get(key)
