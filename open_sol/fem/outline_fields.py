"""Fields that jump at a material outline of a triangle or tetrahedron mesh (E and D, B and H, stress, strain): the
display fields of fem_field / lagrange_field are node means over all elements around a node, which mix both sides there.
OutlineFieldsMixin adds one_sided_field / own_values, the reading behind every number (derived values, samples, probes):
elements that touch an outline keep their own node values, all others the node means. Node fields that end with their
body (a displacement, () in outline_jumps) read 0 in the empty elements beside it."""
# Why the elements' own values and not a mean per side: against closed forms (E of em_fdfd_hz) both agree for quadratic
# elements; for linear ones the own values are closer in the maximum and in most integrals. One reading serves
# integrals, extremes and points, so the parts of a ratio (a mode volume) belong together.
import math

import numpy as np

from .dofs import with_own_nodes

OUTLINE_JUMP = 1e-3   # relative step of a material between two elements from which their facet is an outline: smooth
                      # heating or doping (steps far below) keeps the node means
SMOOTH_JUMP = 0.2     # the same for an array of outline_smooth that varies inside the bodies (more than VARYING of its
VARYING = 0.25        # facets step): the values per element of a smooth temperature step everywhere, and there the
                      # node means are the better reading
SIDE_TOLERANCE = 1e-3    # relative difference of the sides of an outline that is reported for a point on it
WALL_TOLERANCE = 1e-9    # barycentric coordinate below which a point lies on the facet opposite to that corner
_KEPT_MAPS = 4        # dof maps and located point sets per OutlineSides
_NODE_VALUE, _EMPTY = -1, -2   # OutlineSides.places


def _parts(mesh) -> tuple:
    """(facets (n_facets, d), their elements (n_facets, 2), facets per element, corners per element)."""
    if hasattr(mesh, 'tets'):
        return mesh.faces, mesh.face_elements, mesh.element_faces, mesh.tets
    return mesh.edges, mesh.edge_elements, mesh.element_edges, mesh.triangles


def _several(arrays) -> tuple:
    return tuple(arrays) if isinstance(arrays, (tuple, list)) else (arrays,)


def outline_steps(mesh, arrays, smooth=None) -> np.ndarray:
    """Read-only bool (n_facets,) of one or several host per-element arrays (n_elements(, components)): the two elements
    of the facet differ by more than OUTLINE_JUMP of the larger one in one of the arrays. smooth ('element' | 'mesh'):
    an array that varies inside the bodies steps from SMOOTH_JUMP of the larger element / of the largest value on the
    mesh. Outer facets: False."""
    first, second = np.asarray(_parts(mesh)[1]).T   # second -1: an outer facet
    inner = second >= 0
    steps = np.zeros(len(first), dtype=bool)
    for array in _several(arrays):
        values = np.asarray(array).reshape(mesh.n_elements, -1)
        step, size = np.zeros(len(first)), np.zeros(mesh.n_elements)
        for column in values.T:   # one at a time: 36 moduli on millions of faces
            np.maximum(step, np.abs(column[first] - column[second]), out=step)
            np.maximum(size, np.abs(column), out=size)
        larger = np.maximum(size[first], size[second])
        found = (step > OUTLINE_JUMP * larger) & inner
        if smooth and np.count_nonzero(found) > VARYING * np.count_nonzero(inner & (larger > 0.0)):
            found = (step > SMOOTH_JUMP * (larger if smooth == 'element' else size.max())) & inner
        steps |= found
    steps.flags.writeable = False
    return steps


def holding_elements(mesh, elements, reference, members=None) -> tuple:
    """(row, element, reference) of every mesh element (of the bool mask `members`) that holds one of the points located
    in `elements` (p,) at `reference` (p, d): several for a point on a facet, an edge or a node; row: the point."""
    corners = _parts(mesh)[3]
    weights = np.column_stack([1.0 - reference.sum(axis=1), reference])
    nodes, active = corners[elements], weights > WALL_TOLERANCE
    first = nodes[np.arange(len(nodes)), active.argmax(axis=1)]
    wanted = np.zeros(mesh.n_points, dtype=bool)
    wanted[first] = True
    at = wanted[corners]
    if members is not None:
        at &= members[:, None]
    owner, column = np.nonzero(at)
    node = corners[owner, column]
    order = np.argsort(node, kind='stable')
    owner, node = owner[order], node[order]
    start = np.searchsorted(node, first)
    count = np.searchsorted(node, first, side='right') - start
    row = np.repeat(np.arange(len(first)), count)
    element = owner[np.repeat(start - np.cumsum(count) + count, count) + np.arange(len(row))]
    match = (corners[element][:, :, None] == nodes[row][:, None, :]) & active[row][:, None, :]
    holds = (match.any(axis=1) | ~active[row]).all(axis=1)
    moved = np.sum(match * weights[row][:, None, :], axis=2)[:, 1:]
    return row[holds], element[holds], moved[holds]


def beside_walls(mesh, elements, reference, void) -> tuple:
    """(elements, reference) of located points (elements (p,), -1 none; reference (p, d)) with those on the wall of an
    element of `void` (bool) moved into the filled element beside it: on a wall either one may be found, and the empty
    one holds none of the field. The arrays themselves where no point moves."""
    rows = np.flatnonzero((elements >= 0) & void[elements])
    if not rows.size:
        return elements, reference
    rows = rows[np.minimum(reference[rows].min(axis=1), 1.0 - reference[rows].sum(axis=1)) <= WALL_TOLERANCE]
    if not rows.size:
        return elements, reference
    row, element, moved = holding_elements(mesh, elements[rows], reference[rows], ~void)
    row, first = np.unique(row, return_index=True)
    elements, reference = np.array(elements), np.array(reference)
    elements[rows[row]], reference[rows[row]] = element[first], moved[first]
    return elements, reference


def with_own_values(local, elements, own) -> np.ndarray:
    """Element node values `local` (p, n_local; written into) of a node field in mesh `elements` (p,) after `own` =
    OutlineFieldsMixin.own_values (None: unchanged)."""
    if own is not None:
        _, places, rows = own
        places = places[elements]
        local[places == _EMPTY] = 0.0
        kept = np.flatnonzero(places >= 0)
        if kept.size:
            local[kept] = rows[places[kept]]
    return local


def node_place(mesh, node) -> tuple:
    """(an element with the mesh node, its reference coordinates there)."""
    corners = _parts(mesh)[3]
    element, corner = np.argwhere(corners == node)[0]
    return int(element), np.eye(corners.shape[1])[corner, 1:]


def section_sides(corners, stiffnesses, inputs) -> list:
    """The triangles around one node of a plate or shell (as positions, int64 arrays) per side of the lines where the
    section changes. corners (k, 3): their nodes; stiffnesses, inputs (heating, film stress): lists of arrays (k, c)
    that step above OUTLINE_JUMP of the larger element, SMOOTH_JUMP of the largest around the node."""
    k = len(corners)
    edges = np.sort(corners[:, [[0, 1], [1, 2], [2, 0]]], axis=2).reshape(-1, 2)
    edges = np.reshape(np.unique(edges, axis=0, return_inverse=True)[1], (k, 3))
    steps = np.zeros((k, k), dtype=bool)
    for arrays, share in ((stiffnesses, OUTLINE_JUMP), (inputs, SMOOTH_JUMP)):
        for array in arrays:
            difference = np.abs(array[:, None] - array[None]).max(axis=2)
            size = np.abs(array).max(axis=1)
            steps |= difference > share * (np.maximum(size[:, None], size) if share == OUTLINE_JUMP else size.max())
    cut = np.array([[np.any(steps[row] & (edges == edge).any(axis=1)) for edge in edges[row]] for row in range(k)])
    return joined_sides(edges, cut)


def joined_sides(facets, cut) -> list:
    """The elements around one point (as positions, int64 arrays) per side: elements (rows of `facets`, the facets of
    each) joined across facets that are not `cut` (bool, same shape)."""
    side = np.arange(len(facets))
    if not cut.any():
        side[:] = 0
    for first in range(len(facets)):
        for second in range(first + 1, len(facets)):
            if np.isin(facets[first][~cut[first]], facets[second]).any():
                side[side == side[second]] = side[first]
    return [np.flatnonzero(side == label) for label in np.unique(side)]


def side_value(check, means, what, key):
    """The mean of larger magnitude of the sides around a point on an outline, with one warning per `key`; None where
    they agree. check: the core.model_check.ModelCheck; what: names the reading and the point."""
    means = [mean for mean in map(float, means) if math.isfinite(mean)]
    if not means or max(means) - min(means) <= SIDE_TOLERANCE * max(map(abs, means)):
        return None
    largest = max(means, key=abs)
    check.warn(f"{what} lies on an outline where it jumps ({' | '.join(f'{mean:.4g}' for mean in means)}); "
               f'{largest:.4g} is used. Move the point a little to the side you mean', key=('outline side', *key))
    return largest


class OutlineSides:
    """The outlines of one set of materials: cut facets per name, the elements that touch them and the dof maps with
    their own nodes. Shared by the stored states of a run while the outlines stay. voids: {region: bool per element with
    no field or none of this physics}, '' the default; names that hold another region count by its mask."""

    def __init__(self, mesh, steps, voids, own_walls=True):
        self.mesh = mesh
        self.steps = steps
        self.voids = voids
        self.own_walls = own_walls   # OutlineFieldsMixin.outline_own_walls
        self._walls = {}     # region -> (facets between a filled and an empty element, facets between filled ones)
        self._own = {}       # names -> bool (n_elements,)
        self._held = []      # (key, dofs, elements)
        self._places = {}    # names -> (held elements, places)
        self._maps = []      # (dofs, places, map, its elements), newest last
        self._around = {}    # (names, key) -> around()

    def region(self, names) -> str:
        """The region a component with these names lives on."""
        return next((name for name in names if name in self.voids), '')

    def void(self, names) -> np.ndarray:
        return self.voids[self.region(names)]

    def walls(self, region) -> tuple:
        if region not in self._walls:
            first, second = np.asarray(_parts(self.mesh)[1]).T
            void, inner = self.voids[region], second >= 0
            self._walls[region] = (void[first] != void[second]) & inner, ~(void[first] | (inner & void[second]))
        return self._walls[region]

    def cut(self, names) -> np.ndarray:
        """Bool (n_facets,): the outlines of any of `names` (() = the walls of the empty elements)."""
        walls, filled = self.walls(self.region(names))
        cut = np.zeros(len(walls), dtype=bool)
        for name in names:
            if name in self.steps:
                cut |= self.steps[name]
        return walls | (cut & filled)

    def _touching(self, facets) -> np.ndarray:
        """Bool (n_elements,): elements with a node on one of the facets (bool)."""
        nodes, _, _, corners = _parts(self.mesh)
        on_outline = np.zeros(self.mesh.n_points, dtype=bool)
        on_outline[nodes[facets]] = True
        return on_outline[corners].any(axis=1)

    def own(self, names) -> np.ndarray:
        """Bool (n_elements,): elements that do not read the node means of a field that jumps with `names`: those that
        touch an outline; without own_walls, at the walls the empty elements only."""
        names = tuple(names)
        if names not in self._own:
            cut = self.cut(names)
            if self.own_walls:
                self._own[names] = self._touching(cut)
            else:
                walls, void = self.walls(self.region(names))[0], self.void(names)
                self._own[names] = np.where(void, self._touching(walls), self._touching(cut & ~walls))
        return self._own[names]

    def held(self, name_sets, dofs=None) -> np.ndarray:
        """Int64 elements (of the map `dofs`) whose own node values a solution keeps for components that jump with one
        of `name_sets` (tuples of names): the own() ones; without own_walls not the empty ones (they read 0)."""
        key = frozenset(name_sets)
        for held_key, held_dofs, elements in self._held:
            if held_key == key and held_dofs is dofs:
                return elements
        chosen = np.zeros(self.mesh.n_elements, dtype=bool)
        for names in key:
            chosen |= self.own(names) if self.own_walls else self.own(names) & ~self.void(names)
        if dofs is not None:
            chosen &= dofs.element_position >= 0
        self._held = [*self._held[1 - _KEPT_MAPS:], (key, dofs, np.flatnonzero(chosen))]
        return self._held[-1][2]

    def places(self, names, held) -> np.ndarray:
        """Int32 (n_elements,): where an element reads a field that jumps with `names`: its row in the values of the
        elements `held`, _NODE_VALUE: the node means, _EMPTY: 0. Without own_walls an element that is empty for `names`
        reads 0 even where `held` has it for a component of another region (the potential in a gap beside a solid)."""
        kept = self._places.get(names)
        if kept is None or kept[0] is not held:
            own = self.own(names)
            places = np.where(own, _EMPTY, _NODE_VALUE).astype(np.int32)
            rows = np.flatnonzero((own if self.own_walls else own & ~self.void(names))[held])
            places[held[rows]] = rows
            for others, same in self._places.values():   # one array for equal places: one dof map serves them
                if others is held and np.array_equal(places, same):
                    places = same
            kept = self._places[names] = held, places
        return kept[1]

    def own_nodes(self, dofs, places) -> tuple:
        """(triangles: `dofs` with own nodes for the elements that do not read the node means, those elements int64
        (k,)); (dofs, none) without one."""
        for held_dofs, held, own, elements in self._maps:
            if held_dofs is dofs and held is places:
                return own, elements
        elements = np.flatnonzero((places != _NODE_VALUE) & (dofs.element_position >= 0))
        own = with_own_nodes(dofs, elements) if elements.size else dofs
        self._maps = [*self._maps[1 - _KEPT_MAPS:], (dofs, places, own, elements)]
        return own, elements

    def around(self, names, key, element, reference) -> list:
        """[(elements, reference coordinates)] around one located point per side of the outlines of `names`, the empty
        elements left out (unless all are); kept under `key`."""
        if (names, key) not in self._around:
            _, elements, places = holding_elements(self.mesh, np.array([element]), np.reshape(reference, (1, -1)))
            void = self.void(names)[elements]
            if not void.all():
                elements, places = elements[~void], places[~void]
            self._around[names, key] = [(elements[side], places[side]) for side in self.joined(names, elements)]
        return self._around[names, key]

    def joined(self, names, elements) -> list:
        """joined_sides of the elements around one point at the outlines of `names`."""
        facets = _parts(self.mesh)[2][elements]
        return joined_sides(facets, self.cut(names)[facets])

    def arrays(self) -> list:
        """The arrays held, for the byte count of a stored state (one object per run: counted once)."""
        return [*self.steps.values(), *self.voids.values(), *self._own.values(),
                *(wall for walls in self._walls.values() for wall in walls),
                *(elements for _, _, elements in self._held), *(places for _, places in self._places.values()),
                *(array for dofs, _, own, elements in self._maps if own is not dofs
                  for array in (own.element_dofs, own.global_ids, own.copy_origin, elements))]


class OutlineFieldsMixin:
    """one_sided_field (triangles) and own_values (both kinds) for a physics that has fem_field(component) or, on
    tetrahedra, lagrange_field(component). It implements
    - outline_jumps: {component: names}. names: the materials with which the component jumps, () = it ends at the walls
      of empty elements only. A component left out is continuous (or per element and of no interest at a point): it is
      read as fem_field gives it;
    - outline_materials() -> ({name: host per-element array (n_elements(, components)) or a tuple of them}, void mask or
      None), as solved. Give what separates bodies: with a field-dependent property its value at zero field, else every
      element is cut; arrays that can only be had as they are go into outline_smooth, {name: 'element' | 'mesh'}
      (outline_steps). void may be {region: mask}: the names of a component on another region than '' hold that region;
    - outline_edges() -> {name: mesh facets int64}, only for jumps without a material step (a sheet that carries a
      current): further names of outline_jumps, none of outline_materials;
    - outline_shown() -> an object that is replaced whenever the shown solution changes (None: none shown);
    - element_node_values(elements) -> {component: float64 (k, n_local)}: the shown fields at the element nodes (order
      of fem.elements) of mesh elements (k,), each from that element alone, 0 or NaN as fem_field does in void elements.
      Not needed where every jump is () (fields that are continuous in their body): fem_field's own node values, and
      outline_void_values (0 for a component left out) in the void elements.
    outline_own_walls False: the node means leave out the void elements already, so the elements that touch a wall alone
    keep them, and the void ones read 0. A physics with a solution_state adds outline_state() to it and calls
    restore_outline_state after the restore."""

    outline_jumps = {}
    outline_smooth = {}
    outline_void_values = {}
    outline_own_walls = True
    _outline_nodal = None    # the components of outline_jumps that are node means (not per element)
    _outline_inputs = {}     # name -> (arrays, their outline_steps) of the kept OutlineSides
    _outline_sides = None
    _outline_record = None   # (outline_shown(), OutlineSides, {component: values (k, n_local)}, their elements)

    def _outline_mesh(self):
        return self.domain.mesh

    def _node_field(self, component) -> tuple:
        return (self.lagrange_field if hasattr(self._outline_mesh(), 'tets') else self.fem_field)(component)

    def outline_edges(self) -> dict:
        return {}

    def element_node_values(self, elements) -> dict:
        void = self.outline_materials()[1][elements]
        values = {}
        for name in self._outline_nodal:
            dofs, coefficients = self._node_field(name)
            rows = dofs.element_position[elements] if hasattr(dofs, 'element_position') else elements
            values[name] = np.asarray(coefficients)[dofs.element_dofs[rows]]
            values[name][void] = self.outline_void_values.get(name, 0.0)
        return values

    def own_values(self, component):
        """(OutlineSides, places int32 (n_elements,) (OutlineSides.places), rows (k, n_local)) of a component that
        jumps; None where every element reads the node values."""
        names = self.outline_jumps.get(component)
        record = None if names is None else self._shown_outlines()
        if record is None:
            return None
        _, sides, values, held = record
        if not sides.own(names).any():
            return None
        places = sides.places(names, held)
        return sides, places, self._own_rows(component, values) if (places >= 0).any() else np.zeros((0, 1))

    def _own_rows(self, component, values) -> np.ndarray:
        if component not in values:
            raise RuntimeError(f"internal error: {type(self).__name__} lists '{component}' in outline_jumps but the "
                               'shown solution keeps no values of it in the elements at the outlines (kept: '
                               f"{', '.join(values) or 'none'})")
        return values[component]

    def one_sided_field(self, component) -> tuple:
        """(Lagrange DofMap, host float64 coefficients) of fem_field with own nodes in the elements that touch an
        outline the component jumps at; the very fem_field without one."""
        dofs, coefficients = self.fem_field(component)
        own_values = None if dofs.order == 0 else self.own_values(component)
        if own_values is None:
            return dofs, coefficients
        sides, places, values = own_values
        own, elements = sides.own_nodes(dofs, places)
        if own is dofs:
            return dofs, coefficients
        places = places[elements]
        if (places >= 0).all():
            rows = values[places]
        else:
            rows, kept = np.zeros((len(elements), dofs.n_local)), places >= 0
            rows[kept] = values[places[kept]]
        return own, np.concatenate([np.asarray(coefficients, dtype=np.float64), rows.ravel()])

    def outline_cut(self, component):
        """Bool (n_facets,) outlines a component (also a per-element one) jumps at; None: none or no solution shown."""
        names, sides = self._sides_of(component)
        return None if sides is None else sides.cut(names)

    def outline_void(self, component):
        """Bool (n_elements,) void elements of a component of outline_jumps: a point on their wall is read on the other
        side (beside_walls). None: none, or no solution shown."""
        names, sides = self._sides_of(component)
        return None if sides is None or not sides.void(names).any() else sides.void(names)

    def field_elements(self, component):
        """Bool (n_elements,) mesh elements that hold a component of outline_jumps (all but its void ones); None: not
        known (another component, or no solution shown)."""
        names, sides = self._sides_of(component)
        return None if sides is None else ~sides.void(names)

    def _sides_of(self, component) -> tuple:
        """(names, OutlineSides) of a component, (None, None) without."""
        names = self.outline_jumps.get(component)
        record = None if names is None else self._shown_outlines()
        return (None, None) if record is None else (names, record[1])

    def outline_point_value(self, component, key, element, reference, what, read=None):
        """A probe at one located point (its basis and sides are kept under `key`): None where it lies on no outline
        that the component jumps at, else the value of the side of larger magnitude (side_value; `what` names it).
        read: the value of a side from its elements (int64), for a component that is not a node field."""
        names, sides = self._sides_of(component)
        if sides is None:
            return None
        around = sides.around(names, key, element, reference)
        if len(around) < 2:
            return None
        if read is None:
            _, places, rows = self.own_values(component)
            order = self._node_field(component)[0].order
            means = [np.mean(np.sum(_basis(points, order) * rows[places[elements]], axis=1))
                     for elements, points in around]
        else:
            means = [read(elements) for elements, _ in around]
        from ..core.model_check import model_check_of
        return side_value(model_check_of(self.domain), means, what, ('probe', component, key))

    def outline_state(self):
        """What a solution_state needs to read one-sided later: the values in the elements at the outlines (nothing
        where no outline cuts the mesh); None before a solution."""
        record = self._shown_outlines()
        if record is None:
            return None
        _, sides, values, elements = record
        return {'sides': sides, 'held': sides.arrays(), 'values': dict(values), 'elements': elements}

    def restore_outline_state(self, state) -> None:
        """Put an outline_state back beside the restored solution (outline_shown() already gives the restored one)."""
        self._outline_record = (None if state is None else (self.outline_shown(), state['sides'],
                                                            dict(state['values']), state['elements']))

    def _shown_outlines(self):
        """_outline_record of the shown solution (None: none shown)."""
        shown = self.outline_shown()
        if shown is None:
            return None
        if self._outline_record is None or self._outline_record[0] is not shown:
            sides = self._current_sides()
            elements, names = self._outline_elements(sides)
            values = self.element_node_values(elements) if elements.size and names else {}
            self._outline_record = (shown, sides, {name: values[name] for name in names if values}, elements)
        return self._outline_record

    def _outline_elements(self, sides) -> tuple:
        """(elements whose own values the shown solution keeps, the components element_node_values gives for them)."""
        if self._outline_nodal is None:
            self._outline_nodal = [name for name in self.outline_jumps if self._node_field(name)[0].order > 0]
        nodal = self._outline_nodal
        dofs = self._node_field(nodal[0])[0] if nodal else None
        return sides.held({self.outline_jumps[name] for name in nodal},
                          dofs if hasattr(dofs, 'element_position') else None), nodal

    def _current_sides(self) -> OutlineSides:
        """OutlineSides of outline_materials() / outline_edges(), kept while they or at least the outlines stay."""
        mesh = self._outline_mesh()
        materials, voids = self.outline_materials()
        voids = voids if isinstance(voids, dict) else {'': voids}
        inputs = {name: self._outline_steps(name, arrays) for name, arrays in materials.items()}
        steps = {name: found for name, (_, found) in inputs.items()}
        for name, ids in self.outline_edges().items():
            steps[name] = np.zeros(len(_parts(mesh)[0]), dtype=bool)
            steps[name][ids] = True
        self._outline_inputs = inputs
        sides = self._outline_sides
        voids = {region: np.zeros(mesh.n_elements, dtype=bool) if void is None else np.asarray(void, dtype=bool)
                 for region, void in voids.items()}
        if sides is None or not (_equal(sides.steps, steps) and _equal(sides.voids, voids)):
            self._outline_sides = OutlineSides(mesh, steps, {region: void.copy() for region, void in voids.items()},
                                               self.outline_own_walls)
        return self._outline_sides

    def _outline_steps(self, name, arrays) -> tuple:
        """(the arrays, copied where they can change, their outline_steps), those of the last solution while equal."""
        arrays = tuple(np.asarray(array) for array in _several(arrays))
        kept, found = self._outline_inputs.get(name, ((), None))
        if len(kept) == len(arrays) > 0 and all(old is new or np.array_equal(old, new)
                                                for old, new in zip(kept, arrays)):
            return kept, found
        return (tuple(array.copy() if array.flags.writeable else array for array in arrays),
                outline_steps(self._outline_mesh(), arrays, self.outline_smooth.get(name)))


def _basis(reference, order) -> np.ndarray:
    """(p, n_local) Lagrange basis values at reference points (p, d) of a triangle or tetrahedron."""
    if reference.shape[1] == 3:
        from .elements3d import lagrange_basis_3d
        return lagrange_basis_3d(order, reference, gradients=False)[0]
    from .elements import lagrange_values
    return lagrange_values(order, reference[:, None, :])[:, 0, :]


def _equal(arrays, others) -> bool:
    return arrays.keys() == others.keys() and all(np.array_equal(arrays[key], others[key]) for key in arrays)
