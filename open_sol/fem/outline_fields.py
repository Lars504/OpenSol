"""Fields that jump at a material outline of a triangle mesh (E and D, B and H, stress, strain): the display fields of
fem_field are node means over all elements around a node, which mix both sides of an outline. OutlineFieldsMixin adds
one_sided_field, the reading behind every number (derived values, sample rasters): elements that touch an outline keep
their own node values, all others the node means."""
# Why the elements' own values and not a mean per side: against closed forms (E of em_fdfd_hz) both agree for quadratic
# elements; for linear ones the own values are closer in the maximum and in most integrals. One reading serves
# integrals, extremes and points, so the parts of a ratio (a mode volume) belong together.
import numpy as np

from .dofs import with_own_nodes

OUTLINE_JUMP = 1e-3   # relative step of a material between two elements from which their edge is an outline: smooth
                      # heating or doping (steps far below) keeps the node means
_KEPT_MAPS = 4        # dof maps per OutlineSides (one per distinct set of outlines)


def outline_cuts(mesh, materials, void=None, edges=None) -> dict:
    """{name: read-only bool (n_edges,) outline edges} of host per-element arrays {name: (n_elements(, components))}:
    the two elements of the edge differ by more than OUTLINE_JUMP of the larger one, or one of them is void (bool per
    element: no field or none of this physics; its material is not looked at). '' = the void walls alone. edges
    {name: int64 mesh edges}: cuts without a material step (current sheets)."""
    first, second = np.asarray(mesh.edge_elements).T   # second -1: an outer edge
    inner = second >= 0
    void = np.zeros(mesh.n_elements, dtype=bool) if void is None else np.asarray(void, dtype=bool)
    walls = (void[first] != void[second]) & inner
    filled = inner & ~(void[first] | void[second])
    cuts = {'': walls}
    for name, array in materials.items():
        values = np.asarray(array).reshape(mesh.n_elements, -1)
        step = np.abs(values[first] - values[second]).max(axis=1)
        size = np.abs(values).max(axis=1)
        cuts[name] = walls | (filled & (step > OUTLINE_JUMP * np.maximum(size[first], size[second])))
    for name, ids in (edges or {}).items():
        cuts[name] = walls.copy()
        cuts[name][ids] = True
    for cut in cuts.values():
        cut.flags.writeable = False
    return cuts


class OutlineSides:
    """The outlines of one set of materials: cut edges per name, void elements (None: none), the elements that touch an
    outline and the dof maps with their own nodes. Shared by the stored states of a run while the outlines stay."""

    def __init__(self, mesh, cuts, void=None):
        self.mesh = mesh
        self.cuts = cuts
        self.void = void
        self._touched = {}   # names -> bool (n_elements,)
        self._maps = []      # (dofs, touched, map, its elements), newest last

    def cut(self, names) -> np.ndarray:
        """Bool (n_edges,): the outlines of any of `names` (() = the void walls)."""
        cut = self.cuts['']
        for name in names:
            cut = cut | self.cuts[name]
        return cut

    def touched(self, names) -> np.ndarray:
        """Bool (n_elements,): elements with a node on an outline of `names`."""
        names = tuple(names)
        if names not in self._touched:
            on_outline = np.zeros(self.mesh.n_points, dtype=bool)
            on_outline[self.mesh.edges[self.cut(names)]] = True
            self._touched[names] = on_outline[self.mesh.triangles].any(axis=1)
        return self._touched[names]

    def own_nodes(self, dofs, names) -> tuple:
        """(`dofs` with own nodes for the elements that touch an outline of `names`, those elements int64 (k,)); (dofs,
        none) without one."""
        touched = self.touched(names)
        for held_dofs, held, own, elements in self._maps:
            if held_dofs is dofs and (held is touched or np.array_equal(held, touched)):
                return own, elements
        elements = np.flatnonzero(touched & (dofs.element_position >= 0))
        own = with_own_nodes(dofs, elements) if elements.size else dofs
        self._maps = [*self._maps[1 - _KEPT_MAPS:], (dofs, touched, own, elements)]
        return own, elements

    def arrays(self) -> list:
        """The arrays held, for the byte count of a stored state (one object per run: counted once)."""
        return [*self.cuts.values(), *self._touched.values(), *([] if self.void is None else [self.void]),
                *(array for dofs, _, own, elements in self._maps if own is not dofs
                  for array in (own.element_dofs, own.global_ids, own.copy_origin, elements))]


class OutlineFieldsMixin:
    """one_sided_field for a physics on triangles that has fem_field(component). It implements
    - outline_jumps: {component: names}. names: the materials with which the component jumps, () = at void walls only. A
      component left out is continuous (or per element and of no interest at a point): it is read as fem_field gives
      it;
    - outline_materials() -> ({name: host per-element array (n_elements(, components))}, void mask or None), as solved.
      Give what separates bodies: with a field-dependent property its value at zero field, else every element is cut;
    - outline_edges() -> {name: mesh edges int64}, only for jumps without a material step (a sheet that carries a
      current): further names of outline_jumps, none of outline_materials;
    - outline_shown() -> an object that is replaced whenever the shown solution changes (None: none shown);
    - element_node_values(elements) -> {component: float64 (k, n_local)}: the shown fields at the element nodes (order
      of fem.elements) of mesh elements (k,), each from that element alone, 0 or NaN as fem_field does in void elements.
      Not needed where every jump is () (fields that are continuous in their body): fem_field's own node values, and
      outline_void_values (0 for a component left out) in the void elements.
    A physics with a solution_state adds outline_state() to it and calls restore_outline_state after the restore."""

    outline_jumps = {}
    outline_void_values = {}
    _outline_nodal = None    # the components of outline_jumps that are node means (not per element)
    _outline_inputs = None   # (materials, void) copies the kept OutlineSides belong to
    _outline_sides = None
    _outline_record = None   # (outline_shown(), OutlineSides, {component: values (k, n_local)}, their elements)

    def outline_edges(self) -> dict:
        return {}

    def element_node_values(self, elements) -> dict:
        void = self.outline_materials()[1][elements]
        values = {}
        for name in self._outline_nodal:
            dofs, coefficients = self.fem_field(name)
            values[name] = coefficients[dofs.element_dofs[dofs.element_position[elements]]]
            values[name][void] = self.outline_void_values.get(name, 0.0)
        return values

    def one_sided_field(self, component) -> tuple:
        """(Lagrange DofMap, host float64 coefficients) of fem_field with own nodes in the elements that touch an
        outline the component jumps at; the very fem_field without one."""
        dofs, coefficients = self.fem_field(component)
        names = self.outline_jumps.get(component)
        if names is None or dofs.order == 0:
            return dofs, coefficients
        record = self._shown_outlines()
        if record is None:
            return dofs, coefficients
        _, sides, values, held = record
        own, elements = sides.own_nodes(dofs, names)
        if own is dofs:
            return dofs, coefficients
        rows = values[component] if len(elements) == len(held) else values[component][np.searchsorted(held, elements)]
        return own, np.concatenate([np.asarray(coefficients, dtype=np.float64), rows.ravel()])

    def outline_cut(self, component):
        """Bool (n_edges,) outlines a component (also a per-element one) jumps at; None: none or no solution shown."""
        names = self.outline_jumps.get(component)
        record = None if names is None else self._shown_outlines()
        return None if record is None else record[1].cut(names)

    def outline_void(self, component):
        """Bool (n_elements,) void elements of a component of outline_jumps: a point on their wall is read on the other
        side. None: none, or no solution shown."""
        record = self._shown_outlines() if component in self.outline_jumps else None
        return None if record is None else record[1].void

    def outline_state(self):
        """What a solution_state needs to read one-sided later: the values in the elements at the outlines (nothing
        where no outline cuts the mesh); None before a solution."""
        record = self._shown_outlines()
        if record is None:
            return None
        _, sides, values, elements = record
        return {'sides': sides, 'held': sides.arrays(), 'values': values, 'elements': elements}

    def restore_outline_state(self, state) -> None:
        """Put an outline_state back beside the restored solution (outline_shown() already gives the restored one)."""
        self._outline_record = (None if state is None
                                else (self.outline_shown(), state['sides'], state['values'], state['elements']))

    def _shown_outlines(self):
        """_outline_record of the shown solution (None: none shown)."""
        shown = self.outline_shown()
        if shown is None:
            return None
        if self._outline_record is None or self._outline_record[0] is not shown:
            sides = self._current_sides()
            if self._outline_nodal is None:
                self._outline_nodal = [name for name in self.outline_jumps if self.fem_field(name)[0].order > 0]
            nodal = self._outline_nodal
            touched = np.zeros(sides.mesh.n_elements, dtype=bool)
            for names in {self.outline_jumps[name] for name in nodal}:
                touched |= sides.touched(names)
            if nodal:
                touched &= self.fem_field(nodal[0])[0].element_position >= 0
            elements = np.flatnonzero(touched)
            values = self.element_node_values(elements) if elements.size else {}
            self._outline_record = (shown, sides, {name: values[name] for name in nodal if values}, elements)
        return self._outline_record

    def _current_sides(self) -> OutlineSides:
        """OutlineSides of outline_materials() / outline_edges(), kept while they or at least the outlines stay."""
        materials, void = self.outline_materials()
        edges = self.outline_edges()
        inputs = {**{name: np.asarray(array) for name, array in {**materials, **edges}.items()},
                  '': np.zeros(0, dtype=bool) if void is None else np.asarray(void, dtype=bool)}
        kept = self._outline_inputs
        if kept is None or kept.keys() != inputs.keys() or not all(np.array_equal(kept[name], array)
                                                                   for name, array in inputs.items()):
            cuts = outline_cuts(self.mesh, materials, void, edges)
            void = inputs[''].copy() if inputs[''].any() else None
            sides = self._outline_sides
            if sides is None or sides.cuts.keys() != cuts.keys() or not np.array_equal(sides.void, void) or not all(
                    np.array_equal(sides.cuts[name], cut) for name, cut in cuts.items()):
                self._outline_sides = OutlineSides(self.mesh, cuts, void)
            self._outline_inputs = {name: array.copy() for name, array in inputs.items()}
        return self._outline_sides
