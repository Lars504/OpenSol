"""Contact layers of the potential types on element meshes (solver side; the feature is definition_contact_layers.py):
a thin resistive / dielectric film or a contact resistance between two regions as a jump of V across interior facets
(fem.interface_layers: the dofs doubled along the film, the jump term int h (V_in - V_out) (v_in - v_out) dS). h per
area: electric_currents a conductance G = sigma_film / d or 1 / R_c [S/m^2], electrostatics a capacitance C = eps0
eps_film / d [F/m^2], electric_currents_ac G + j omega C, electric_currents_transient G in the conduction and C in
the capacitance (displacement) operator. Here: the runtime ContactLayer, coefficient checks, orientation and side
filters, the per-facet film flux / quadratic form, the DC checks and ContactLayerHost (the shared part of
PotentialACFEMPhysics and PotentialTransientFEMPhysics) and the film heat (film_element_power). Host numpy; imports no
model layer."""
# Conventions:
# - Orientation: every film facet has an inner element (in the first selected object holding it: the film current /
#   charge is counted from the inner to the outer side, > 0 out of the object) and an outer one. Facets on the outer
#   surface (one element) or with no solved element are dropped; facets with exactly one solved side are kept apart
#   (one_sided): harmless beside an insulator, refused beside a held electrode's unsolved elements (DC: a contact on
#   an unsolved electrode is a Robin condition). Neither carries film: a layer losing every facet raises, one losing
#   some reports the counts (ContactLayer.dropped: beside an unsolved element a finalize warning,
#   contact_layer_warnings; on the outer surface, where a selected object meets the window, an info note,
#   contact_layer_notes).
# - Coefficients: a number, one per mesh facet (n_facets,) or a callable f(points (k, q, d), facets (k,)); real,
#   finite, >= 0, checked here (fem.diffusion leaves callables unchecked: checked_coefficient wraps them so every
#   evaluation is checked).
# - AC / transient (ContactLayerHost): the films are split once on the window elements before any ground, terminal,
#   probe, source, infinite-element layer or host build (they renumber the dofs: the copies are appended, ids of the
#   unsplit full map keep their meaning). A ground / terminal on film facets would hold both sides (short the film):
#   refused; periodic ties on split dofs and a film touching an infinite-element layer: refused.
# - Heat: the conductance part of a film's loss (per facet G |V_in - V_out|^2, AC x 1/2) is put into q_joule of the two
#   elements beside the facet, half to each (density = facet power / element measure of the q_joule rule), so every
#   heat coupling reading q_joule (or the transient loss window) carries it and the integral of q_joule stays the
#   joule_loss total (DC: the sum of V I). The capacitive part stores energy and heats nothing. As shells.py.
from dataclasses import dataclass, field

import numpy as np

from ...fem.interface_layers import (facet_trace_dofs, interface_coupling_matrix, interface_trace_mass,
                                     split_dof_map, split_dof_map_3d, split_interface)

# scalar prefixes of the DC types: <prefix><feature> (flux, then the loss / stored energy)
DC_FILM_SCALAR_PREFIXES = {'currents': ('film_current_', 'film_loss_'),
                           'electrostatics': ('film_charge_', 'film_energy_')}
AC_FILM_SCALAR_KEYS = ('current_re', 'current_im', 'loss', 'energy')   # <feature>_<key>
TRANSIENT_FILM_SCALAR_KEYS = ('current', 'loss', 'energy')            # <feature>_<key>
TRANSIENT_FILM_UNITS = ('A', 'W', 'J')


@dataclass(eq=False)
class ContactLayer:
    """Runtime of a contact_layer feature: sorted int64 mesh facets (2D edges, 3D faces) joining two solved elements,
    their inner / outer elements (module header), the one-sided facets [facet, unsolved element] (j, 2), the film's
    conductance G [S/m^2] and capacitance C [F/m^2] per area (checked_coefficient forms; the DC kinds read one: G for
    electric_currents, C for electrostatics), the selected facets carrying no film (outer surface, fewer than two
    solved sides; film_sides) and, DC, the fem.diffusion add_interface_layer handle."""
    name: str
    facets: np.ndarray
    inner: np.ndarray
    outer: np.ndarray
    one_sided: np.ndarray
    conductance: object = 0.0
    capacitance: object = 0.0
    dropped: tuple = (0, 0)   # (on the outer surface, with fewer than two solved sides) of the selected facets
    handle: int | None = None
    cache: dict = field(default_factory=dict, repr=False)   # trace terms per dof map (film_trace_terms)

    @property
    def n_facets(self) -> int:
        return int(self.facets.size)

    def conducts(self) -> bool:
        """False when the conductance is a number 0 or an array with a zero (an insulating cut: no DC path); a
        callable is taken to conduct (its values are checked >= 0 only)."""
        if callable(self.conductance):
            return True
        return bool((np.asarray(self.conductance) > 0.0).all())


# ---- coefficients ----
def _check_values(values, label) -> None:
    values = np.asarray(values)
    if (np.iscomplexobj(values) or not np.issubdtype(values.dtype, np.number)
            or not (np.isfinite(values).all() and (values >= 0.0).all())):
        raise ValueError(f'{label}: a contact layer coefficient must be real, finite and >= 0')


def checked_coefficient(value, label, *, positive=False):
    """A film coefficient per area (module header) checked: a number (float) or (n_facets,) array (float64) real,
    finite, >= 0 (positive: > 0) else ValueError; a callable wrapped so that every evaluation is checked alike (a
    negative, complex or non-finite value raises where it is evaluated)."""
    if callable(value):
        def checked(points, facets):
            result = np.asarray(value(points, facets))
            _check_values(result, label)
            return result
        return checked
    array = np.asarray(value)
    _check_values(array, label)
    if positive and not (array > 0.0).all():
        raise ValueError(f'{label}: a contact layer coefficient must be > 0 here (0 is an insulating cut)')
    return float(array) if array.ndim == 0 else array.astype(np.float64)


def is_zero(coefficient) -> bool:
    """A number / array coefficient that is 0 everywhere (no term to assemble); callables are not."""
    return not callable(coefficient) and not np.asarray(coefficient).any()


# ---- facets and sides ----
def _facet_elements(mesh) -> np.ndarray:
    return mesh.face_elements if mesh.points.shape[1] == 3 else mesh.edge_elements


def oriented_facets(mesh, parts, label) -> tuple:
    """(facets, inner) int64 of the union of per-object parts [(mesh facets, inside: host bool per element of the
    object)]: each facet oriented out of the first object holding it (inner = its element inside that object). A facet
    with the object on both sides or on neither: ValueError."""
    facet_elements = _facet_elements(mesh)
    facets_parts, inner_parts = [], []
    for facets, inside in parts:
        facets = np.unique(np.asarray(facets, dtype=np.int64))
        if not facets.size:
            continue
        inside = np.asarray(inside, dtype=bool).reshape(-1)
        pairs = facet_elements[facets].astype(np.int64)
        member = (pairs >= 0) & inside[np.maximum(pairs, 0)]
        wrong = member.sum(axis=1) != 1
        if wrong.any():
            raise ValueError(f'{label}: {int(wrong.sum())} selected boundary facet(s) have the object on both sides or '
                             'on neither (the outline and the element masks disagree)')
        facets_parts.append(facets)
        inner_parts.append(np.where(member[:, 0], pairs[:, 0], pairs[:, 1]))
    if not facets_parts:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    facets, first = np.unique(np.concatenate(facets_parts), return_index=True)   # the first object's orientation
    return facets, np.concatenate(inner_parts)[first]


def film_sides(mesh, facets, inner, solved, label) -> tuple:
    """(facets, inner, outer, one_sided, dropped) of oriented facets (oriented_facets): the kept facets (sorted, inner
    / outer aligned) join two `solved` elements (host bool per element); one_sided (j, 2) int64 [facet, unsolved
    element] of facets with one solved side; facets on the outer surface (one element) or with no solved side are
    dropped; dropped = (outer-surface facets, facets with fewer than two solved sides: one_sided included), the
    selected facets carrying no film. ValueError for repeated facets, an inner element not holding its facet, or no
    facet kept."""
    facets = np.asarray(facets, dtype=np.int64).reshape(-1)
    inner = np.asarray(inner, dtype=np.int64).reshape(-1)
    if facets.shape != inner.shape:
        raise ValueError(f'{label}: {facets.size} facets but {inner.size} inner elements')
    if np.unique(facets).size != facets.size:
        raise ValueError(f'{label}: a facet is listed twice')
    pairs = _facet_elements(mesh)[facets].astype(np.int64)
    first = pairs[:, 0] == inner
    if not (first | (pairs[:, 1] == inner)).all() or (inner < 0).any():
        raise ValueError(f'{label}: an inner element does not hold its facet')
    outer = np.where(first, pairs[:, 1], pairs[:, 0])
    two = outer >= 0
    n_surface = int(facets.size - two.sum())
    facets, inner, outer = facets[two], inner[two], outer[two]
    solved = np.asarray(solved, dtype=bool)
    inner_solved, outer_solved = solved[inner], solved[outer]
    keep = inner_solved & outer_solved
    lone = inner_solved ^ outer_solved
    one_sided = np.stack([facets[lone], np.where(inner_solved[lone], outer[lone], inner[lone])], axis=1)
    if not keep.any():
        raise ValueError(f'{label}: none of the {facets.size + n_surface} selected boundary facets joins two solved '
                         f'elements ({n_surface} on the outer surface, {facets.size} beside an unsolved element: a '
                         'contact layer lies between two conducting / dielectric regions inside the window; the outer '
                         'surface and the outline of an unsolved region take no film)')
    order = np.argsort(facets[keep])
    dropped = (n_surface, int(keep.size - keep.sum()))
    return facets[keep][order], inner[keep][order], outer[keep][order], one_sided, dropped


def make_contact_layer(mesh, name, facets, inner, solved, conductance, capacitance, label) -> ContactLayer:
    """ContactLayer of oriented facets on the `solved` elements with checked coefficients (film_sides,
    checked_coefficient)."""
    kept, inner, outer, one_sided, dropped = film_sides(mesh, facets, inner, solved, label)
    return ContactLayer(name, kept, inner, outer, one_sided,
                        checked_coefficient(conductance, f'{label} conductance'),
                        checked_coefficient(capacitance, f'{label} capacitance'), dropped=dropped)


def contact_layer_warnings(layers, label) -> list:
    """finalize_warnings of the films that lost selected facets beside an unsolved element (an insulator, a held
    electrode body, outside the window: ContactLayer.dropped[1]), with the counts: such a film is shorter than drawn."""
    warnings = []
    for layer in layers:
        surface, unsolved = layer.dropped
        if unsolved:
            warnings.append(f"{label} contact layer '{layer.name}': {unsolved} of {layer.n_facets + unsolved} "
                            'selected interior facets carry no film (an unsolved element beside them: an insulator, '
                            'a held electrode body or outside the window); the film covers the other facets only')
    return warnings


def contact_layer_notes(layers, label) -> list:
    """finalize_notes (info) of the films whose selected outlines reach the outer surface (ContactLayer.dropped[0]:
    those facets take no film, as the feature documents)."""
    return [f"{label} contact layer '{layer.name}': {layer.dropped[0]} selected facets on the outer surface take no "
            f'film ({layer.n_facets} interior facets carry it)' for layer in layers if layer.dropped[0]]


def facet_nodes(mesh, facets) -> np.ndarray:
    """Int64 corner nodes (k, 2 | 3) of mesh facets."""
    table = mesh.faces if mesh.points.shape[1] == 3 else mesh.edges
    return table[np.asarray(facets, dtype=np.int64)].astype(np.int64)


# ---- film fluxes ----
def film_trace_terms(dofs, layer, coefficients, axisymmetric=False) -> tuple:
    """(inner trace dofs (k, n), outer trace dofs (k, n), [mass (k, n, n) of int h phi_i phi_j dS per coefficient, None
    for a zero one]) of a film on a split map (a 2D active map or the full map), kept in layer.cache while the map
    object repeats. ValueError when the map does not split the film."""
    key = tuple(id(coefficient) for coefficient in coefficients)
    cached = layer.cache.get(key)
    if cached is not None and cached[0] is dofs:
        return cached[1]
    first = facet_trace_dofs(dofs, layer.facets, layer.inner)
    second = facet_trace_dofs(dofs, layer.facets, layer.outer)
    if (first == second).all(axis=1).any():
        raise ValueError(f"contact layer '{layer.name}': a film facet keeps one dof on both sides (the map was not "
                         'split along it)')
    masses = [None if is_zero(coefficient) else interface_trace_mass(dofs, layer.facets, coefficient, axisymmetric)
              for coefficient in coefficients]
    terms = (first, second, masses)
    layer.cache[key] = (dofs, terms)
    return terms


def film_jump(values, first, second) -> np.ndarray:
    """(k, n) V_inner - V_outer at the trace dofs."""
    return values[first] - values[second]


def film_flux(jump, mass):
    """Sum over the facets of mass @ jump (the flux from the inner to the outer side; 0 without a mass)."""
    return 0.0 if mass is None else np.einsum('kij,kj->', mass, jump)


def film_quadratic(jump, mass) -> float:
    """Sum over the facets of conj(jump) . mass @ jump (real part; 0 without a mass)."""
    return 0.0 if mass is None else float(np.einsum('ki,kij,kj->', np.conj(jump), mass, jump).real)


# ---- film heat (module header "Heat") ----
def film_facet_power(jump, mass) -> np.ndarray:
    """(k,) float64 Re(conj(jump) . mass @ jump) per facet (film_quadratic before its sum)."""
    return np.einsum('ki,kij,kj->k', np.conj(jump), mass, jump).real


def film_element_power(layer, facet_power, n_elements) -> np.ndarray:
    """(n_elements,) float64 facet powers of a film (layer facet order) put half into the inner and half into the outer
    element of each facet."""
    half = 0.5 * np.asarray(facet_power, dtype=np.float64)
    count = int(n_elements)
    return (np.bincount(layer.inner, weights=half, minlength=count)
            + np.bincount(layer.outer, weights=half, minlength=count))


def film_heat_density(power, measure, label) -> np.ndarray:
    """(n_elements,) power / measure [W/m^3] where power != 0, else 0, of element powers (film_element_power summed)
    and the element measures of q_joule; RuntimeError when a heated element has no measure > 0 (outside the solved
    map: its heat would be lost)."""
    heated = power != 0.0
    measure = np.asarray(measure, dtype=np.float64)
    if (heated & ~(measure > 0.0)).any():
        raise RuntimeError(f'{label}: a contact layer heats an element outside the solved map (no element measure)')
    return np.where(heated, power / np.where(heated, measure, 1.0), 0.0)


# ---- DC checks (FEMPotentialMixin) ----
def check_dc_contact_layers(solver) -> None:
    """ValueError when an object outline / interface held at a voltage (a Dirichlet outline condition, which holds
    every side of a doubled dof) lies on a film's facets (it would short the film), or a film's one-sided facet borders
    the unsolved elements of a held terminal / tied electrode (a contact on an unsolved electrode: give it a
    conductivity, or the contact is a Robin condition)."""
    label = f"{solver.spec.label} '{solver.name}'"
    for entities, condition, _ in solver._outline_conditions():
        if condition.kind != 'dirichlet' or not len(entities):
            continue
        for layer in solver.contact_layers:
            if np.isin(entities, layer.facets).any():
                raise ValueError(f"{label}: a voltage on an object outline lies on contact layer '{layer.name}': it "
                                 'holds both sides of the film (shorted); hold one side instead (a terminal on the '
                                 'electrode region) or remove the film there')
    held = np.zeros(solver.system.mesh.n_elements, dtype=bool)
    for mask, _, _ in solver.system.held:
        held |= mask
    for region in solver.drive_regions:
        if region.elements is not None:
            held |= region.elements
    for layer in solver.contact_layers:
        if layer.one_sided.size and held[layer.one_sided[:, 1]].any():
            raise ValueError(f"{label}: contact layer '{layer.name}' borders a held electrode whose elements are not "
                             'solved (no conductivity): give the electrode a conductivity so the film joins two solved '
                             'regions')


# ---- AC / transient (ContactLayerHost) ----
class ContactLayerHost:
    """Contact layers of PotentialACFEMPhysics / PotentialTransientFEMPhysics (module header). The host gives domain,
    dimensions, order, axisymmetric, window, dofs, _owner, _boundaries, probes, _periodic_pairs, _constraints,
    _host, _host_dirty, _post_degree, _label() and _dofs_resized() (new values / state arrays on the split map); it
    calls _init_contact_layers in prepare (after the dof map), _refuse_film_entities in its ground / terminal claims,
    _refuse_film_ties in add_periodic_pairs, _film_matrices in its host build and _film_heat where it fills q_joule /
    the loss window."""

    def _init_contact_layers(self) -> None:
        self.contact_layers = []
        self._base_dofs = self.dofs   # the unsplit full map (the split is redone on it per film)
        self._film_matrices_kept = None
        self._film_measure_kept = None   # (dofs, (n_elements,) measure of the elements beside the films)

    def add_contact_layer(self, name, facets, inner, conductance=0.0, capacitance=0.0) -> ContactLayer:
        """A film on mesh facets (2D edges, 3D faces) oriented out of the `inner` elements (one per facet;
        oriented_facets), its conductance G [S/m^2] and capacitance C [F/m^2] per area (numbers, one per mesh facet or
        callables f(points, facets); real >= 0): the jump term G + j omega C (AC) / G and C (transient). Facets on the
        outer surface or beside a non-window element are dropped (counted: finalize_notes / finalize_warnings; all:
        ValueError).
        Before any ground, terminal, probe, current source,
        infinite-element layer or host build (RuntimeError): the dofs are split again over every film (the values
        restart at 0). Periodic ties on split dofs, overlapping films: ValueError. Returns the ContactLayer."""
        label = f"{self._label()} contact layer '{name}'"
        if (self._boundaries or self.probes or getattr(self, 'sources', ()) or getattr(self, '_infinite', None)
                is not None or self._host is not None):
            raise RuntimeError(f'{label}: contact layers are added before grounds, terminals, probes, sources, '
                               'infinite elements and the first solve (they renumber the dofs)')
        if any(layer.name == name for layer in self.contact_layers):
            raise ValueError(f'{label}: a contact layer of that name exists')
        layer = make_contact_layer(self.domain.mesh, name, facets, inner, self.window, conductance, capacitance, label)
        for other in self.contact_layers:
            if np.isin(layer.facets, other.facets).any():
                raise ValueError(f"{label}: shares facets with contact layer '{other.name}' (one film per facet)")
        self.contact_layers.append(layer)
        self._split_contact_layers()
        return layer

    def contact_layer(self, name) -> ContactLayer:
        for layer in self.contact_layers:
            if layer.name == name:
                return layer
        raise KeyError(f"{self._label()} has no contact layer '{name}'")

    def _split_contact_layers(self) -> None:
        """Split the base map along every film (on the window elements), check the periodic ties, reset the dof-sized
        arrays and the tie classes."""
        facets = np.unique(np.concatenate([layer.facets for layer in self.contact_layers]))
        mesh = self.domain.mesh
        split = split_interface(mesh, self.order, facets, self.window, label=f'{self._label()} contact layers')
        if self._periodic_pairs and split is not None:
            ties = np.concatenate([np.concatenate((destination, source))
                                   for destination, source, _ in self._periodic_pairs])
            if np.isin(ties, split.origin).any():
                raise ValueError(f'{self._label()}: a contact layer reaches a periodic face (a doubled dof cannot be '
                                 'tied to one image): keep films off periodic cuts')
        base = self._base_dofs
        self.dofs = split_dof_map_3d(base, split) if self.dimensions == 3 else split_dof_map(base, split)
        self._owner = np.full(self.dofs.n_dofs, -1, dtype=np.int64)
        self._constraints = None
        self._film_matrices_kept = None
        self._film_measure_kept = None
        for layer in self.contact_layers:
            layer.cache.clear()
        self._host_dirty = True
        self._dofs_resized()

    def _refuse_film_entities(self, name, entities) -> None:
        """ValueError when a ground / terminal's boundary entities lie on a film (holding both sides shorts it)."""
        entities = np.asarray(entities, dtype=np.int64)
        for layer in self.contact_layers:
            if np.isin(entities, layer.facets).any():
                raise ValueError(f"{self._label()}: '{name}' lies on contact layer '{layer.name}': a ground / terminal "
                                 'there holds both sides of the film (shorted); put the electrode on a boundary off '
                                 'the film')

    def _refuse_film_ties(self, destination, source) -> None:
        """ValueError for periodic ties on doubled dofs (a film reaching a periodic face)."""
        origin = self.dofs.copy_origin
        if origin is None:
            return
        ties = np.concatenate((np.asarray(destination, dtype=np.int64), np.asarray(source, dtype=np.int64)))
        entity = self.dofs.entity_ids()
        if np.isin(entity[ties], origin).any():
            raise ValueError(f'{self._label()}: a periodic face meets a contact layer (a doubled dof cannot be tied to '
                             'one image): keep films off periodic cuts')

    def _refuse_film_layer(self, mapping) -> None:
        """ValueError when a film touches the infinite-element layer or the elements beyond it (unmapped)."""
        off = mapping.layer | mapping.outside
        for layer in self.contact_layers:
            if off[layer.inner].any() or off[layer.outer].any():
                raise ValueError(f"{self._label()}: contact layer '{layer.name}' touches the infinite-element layer "
                                 '(open space is source-free and its stretch does not map films): keep films inside '
                                 'the modelled region')

    def _refuse_insulating_films(self, what) -> None:
        """ValueError when a film without conductance cuts a DC path (0 Hz, a stationary start)."""
        cut = [layer.name for layer in self.contact_layers if not layer.conducts()]
        if cut:
            raise ValueError(f"{self._label()}: {what} the contact layers {', '.join(cut)} need a conductance > 0 on "
                             'every facet (a purely capacitive film is an insulating cut: its sides float)')

    def _film_matrices(self):
        """(K_G, K_C) real CSRs (n_dofs, n_dofs) of every film's jump term (one pattern: interface_coupling_matrix),
        kept until the films change; None without films."""
        if not self.contact_layers:
            return None
        if self._film_matrices_kept is None:
            from ...fem.assembly import pattern_sum
            parts = [[interface_coupling_matrix(self.dofs, layer.facets, getattr(layer, name), elements=self.window,
                                                axisymmetric=self.axisymmetric) for layer in self.contact_layers]
                     for name in ('conductance', 'capacitance')]
            self._film_matrices_kept = tuple(pattern_sum(matrices) for matrices in parts)
        return self._film_matrices_kept

    def _film_terms(self, layer) -> tuple:
        """film_trace_terms of a film on the current map: (inner dofs, outer dofs, [mass_G, mass_C])."""
        return film_trace_terms(self.dofs, layer, (layer.conductance, layer.capacitance), self.axisymmetric)

    def _film_measure(self) -> np.ndarray:
        """(n_elements,) float64 measures of the elements beside the films (the q_joule rule: element_rule_values at
        _post_degree, x r axisymmetric), 0 elsewhere; kept while the map object repeats."""
        kept = self._film_measure_kept
        if kept is not None and kept[0] is self.dofs:
            return kept[1]
        from .solver_ac_fem import element_rule_values
        elements = np.unique(np.concatenate([np.concatenate((layer.inner, layer.outer))
                                             for layer in self.contact_layers]))
        _, weights = element_rule_values(self.dofs, (np.zeros(self.dofs.n_dofs),), elements, self._post_degree,
                                         self.dimensions, self.axisymmetric)
        measure = np.zeros(self.domain.mesh.n_elements)
        measure[elements] = weights.sum(axis=1)
        self._film_measure_kept = (self.dofs, measure)
        return measure

    def _film_heat(self, values, mean_square=1.0) -> np.ndarray | None:
        """(n_elements,) loss density [W/m^3] of the films' conductance G at the dof values `values` x mean_square (AC:
        1 / 2 of the peak phasors), half of each facet's power in the inner and half in the outer element (module
        header "Heat"); None without a conducting film."""
        n_elements = self.domain.mesh.n_elements
        power = None
        for layer in self.contact_layers:
            first, second, (conductance, _) = self._film_terms(layer)
            if conductance is None:
                continue
            part = film_element_power(layer, film_facet_power(film_jump(values, first, second), conductance),
                                      n_elements)
            power = part if power is None else power + part
        if power is None:
            return None
        return mean_square * film_heat_density(power, self._film_measure(), self._label())


__all__ = ('AC_FILM_SCALAR_KEYS', 'ContactLayer', 'ContactLayerHost', 'DC_FILM_SCALAR_PREFIXES',
           'TRANSIENT_FILM_SCALAR_KEYS', 'TRANSIENT_FILM_UNITS', 'check_dc_contact_layers', 'checked_coefficient',
           'contact_layer_notes', 'contact_layer_warnings', 'facet_nodes', 'film_element_power', 'film_facet_power',
           'film_flux', 'film_heat_density', 'film_jump', 'film_quadratic', 'film_sides', 'film_trace_terms', 'is_zero',
           'make_contact_layer', 'oriented_facets')
