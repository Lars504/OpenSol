"""Prescribed current sources of electric_currents_ac and electric_currents_transient on element meshes (solver side;
the features are definition_boundary_currents.py and definition_transient's current_source): a normal current density
J_n [A/m^2] entering the domain through mesh facets (add_current_density) and a volume source density q [A/m^3]
(add_current_source), both the TOTAL current (conduction + displacement). Weak form: each adds level x int phi_i dS (dV)
to the right-hand side only, so a source never costs an assembly or a factorisation, and the operators, their factors
and the admittance matrix are those of the source-free problem. Here: the runtime SourceRegion and
CurrentSourceHost, the shared part of PotentialACFEMPhysics and PotentialTransientFEMPhysics. Host numpy; imports no
model layer."""
# Conventions:
# - Sign: > 0 injects current into the domain (static current_density; terminal currents). On an outer face J_n = -n . J
#   (n outward); on an object outline / interface a sheet source: V is continuous and the jump of the normal current
#   is J_n, so the current splits over both sides as the field takes it.
# - Per dof the load is drawn (2D planar per depth, axisymmetric per radian, x r); region.total = the unfolded whole-
#   device current per unit density = scale x mirror_factor x sum of the load (= the area [m^2] or volume [m^3]).
# - Reported voltage = the area (volume) mean of V, so power = current x voltage is exactly int V J_n dS. The mirror
#   factor is a terminal's rule: 2 per model mirror plane the region reaches, its image off a plane is another source.
# - Loads on ground / terminal / held outer-surface dofs at a shared edge are part of their reactions: the solvers
#   subtract that share from the reported currents, so every current still sums to 0.
# - An object outline on a model mirror plane or a periodic face is no outline of the unfolded / repeated object (it
#   continues there): those facets carry nothing. Outer faces named explicitly keep theirs (on a mirror plane of
#   another physics: a sheet source in the plane, twice the current).
# - Refused (at the host build, whatever the feature order): facets of a ground / terminal (their load would flow
#   straight into the electrode), of another current density, of a contact layer (one trace of two), on a periodic
#   face, anything in or on the outer surface of an infinite-element layer. Touching along an edge or node is sound.
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...fem.assembly import assemble_edge_load, assemble_load
from ...fem.assembly3d import assemble_face_load_3d, assemble_lagrange_load_3d
from ...fem.surface_stiffness import facet_sides

BOUNDARY_KIND, VOLUME_KIND = 'current density', 'current source'   # SourceRegion.kind, as named in messages


@dataclass(frozen=True, eq=False)
class SourceRegion:
    """Where a prescribed current acts: the unit-density load int phi_i dS (dV) on its dofs (sorted int64 `dofs`,
    `weights` float64; module header), total = the unfolded device's current per unit density, drawn = the drawn
    window's (total / mirror_factor), and its mesh facets (current density) or window elements (volume source: bool
    per element), the other one None."""
    name: str
    kind: str
    dofs: np.ndarray
    weights: np.ndarray
    measure: float          # sum of the weights: the drawn area / volume (per depth / radian)
    drawn: float
    mirror_factor: float
    facets: np.ndarray | None = None
    elements: np.ndarray | None = None

    @property
    def total(self) -> float:
        return self.drawn * self.mirror_factor

    def add_load(self, load, level) -> None:
        """load[dofs] += level x weights (the full-numbering right-hand side, in place)."""
        load[self.dofs] += level * self.weights

    def mean_potential(self, values):
        """Area / volume mean of a full-numbering potential over the region."""
        return (self.weights @ values[self.dofs]) / self.measure


class CurrentSourceHost:
    """Prescribed currents of the AC and transient solvers: the regions and their refusals; the solvers keep `sources`
    (objects with .region) with their own levels. The host gives domain, dimensions, axisymmetric, window, dofs, scale,
    mirror_faces, _periodic, _window_side, _facet_mirror_factor, _element_mirror_factor, contact_layers, _layer_dofs,
    _infinite_dofs, _layer_elements, boundary_dofs and _label(); it calls _init_sources in prepare, _note_electrode per
    ground / terminal and _check_sources per host build. Before OpenBoundaryHost in the bases (it extends its
    _check_layer_boundaries)."""

    def _init_sources(self) -> None:
        self.sources = []
        self._electrode_facets = []   # (name, sorted int64 mesh facets) of the grounds and terminals

    def _note_electrode(self, name, entities) -> None:
        """The mesh facets of a new ground / terminal (_check_sources compares facets: dofs alone cannot tell an
        electrode from a facet between two of its edges)."""
        self._electrode_facets.append((name, np.unique(np.asarray(entities, dtype=np.int64))))

    # --- regions ----------------------------------------------------------------
    def outer_facets(self, faces) -> np.ndarray:
        """Int64 mesh facets (2D edges, 3D faces) of outer faces ('x_lo' ...) on the window side (inside a PML ring)."""
        return np.concatenate([np.zeros(0, dtype=np.int64), *(self._window_side(face) for face in faces)])

    def _continued_facets(self) -> np.ndarray:
        """Mesh facets on the model mirror planes and the periodic faces: an object reaching one continues there."""
        return self.outer_facets([*sorted(self.mirror_faces),
                                  *(face for condition, _, _ in self._periodic for face in condition.faces)])

    def _boundary_region(self, name, facets, outlines) -> SourceRegion:
        """SourceRegion of mesh facets (2D edges, 3D faces): `facets` as given (outer faces; each needs a window
        element beside it) and the object `outlines` without those on mirror planes / periodic faces or beside no
        window element (module header). ValueError when nothing with an area is left."""
        label = f"{self._label()}: {BOUNDARY_KIND} '{name}'"
        mesh = self.domain.mesh

        def modelled(ids):
            sides = facet_sides(mesh, ids)
            return ((sides >= 0) & self.window[np.maximum(sides, 0)]).any(axis=1)

        facets = np.unique(np.asarray(facets, dtype=np.int64))
        if facets.size and not modelled(facets).all():
            raise ValueError(f'{label} has {int((~modelled(facets)).sum())} mesh facet(s) without a window element '
                             'beside them: select boundaries of the modelled region')
        outlines = np.unique(np.asarray(outlines, dtype=np.int64))
        if outlines.size:
            outlines = outlines[modelled(outlines) & ~np.isin(outlines, self._continued_facets())]
            facets = np.union1d(facets, outlines)
        if not facets.size:
            raise ValueError(f'{label} selects no boundary of the mesh (object outlines on a mirror plane or a '
                             'periodic face carry no current: the object continues there)')
        load = (assemble_face_load_3d(self.dofs, facets) if self.dimensions == 3
                else assemble_edge_load(self.dofs, facets, axisymmetric=self.axisymmetric))
        return self._source_region(name, BOUNDARY_KIND, load, self._facet_mirror_factor(facets), facets=facets)

    def _volume_region(self, name, mask) -> SourceRegion:
        """SourceRegion of the window elements in mask ((n_elements,) bool)."""
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not mask.any():
            raise ValueError(f"{self._label()}: {VOLUME_KIND} '{name}' covers no window element")
        density = mask.astype(np.float64)
        if self.dimensions == 3:
            load = assemble_lagrange_load_3d(self.dofs, density, elements=np.flatnonzero(mask))
        else:
            load = assemble_load(self.dofs, density, axisymmetric=self.axisymmetric, elements=mask)
        return self._source_region(name, VOLUME_KIND, load, self._element_mirror_factor(mask), elements=mask)

    def _source_region(self, name, kind, load, mirror_factor, **where) -> SourceRegion:
        load = np.asarray(load, dtype=np.float64)
        measure = float(load.sum())
        if not measure > 0.0:
            raise ValueError(f"{self._label()}: {kind} '{name}' acts on a region of zero area (the axis r = 0 of an "
                             'axisymmetric model has none)')
        dofs = np.flatnonzero(load)
        return SourceRegion(name, kind, dofs, load[dofs], measure, self.scale * measure, mirror_factor, **where)

    # --- refusals ----------------------------------------------------------------
    def _check_sources(self) -> None:
        """ValueError for current densities on facets they cannot act on (module header); per host build, so the order
        in which the features were added does not matter."""
        boundary = [source.region for source in self.sources if source.region.facets is not None]
        if not boundary:
            return
        periodic = [(condition.name, face) for condition, _, _ in self._periodic for face in condition.faces]
        claims = [(f"'{name}'", facets, 'an equipotential takes the prescribed current straight up: drive the terminal '
                                        'by its current instead, or select another boundary')
                  for name, facets in self._electrode_facets]
        claims += [(f"contact layer '{layer.name}'", layer.facets, 'V has two values there and the current would enter '
                                                                   'one side only: put it on a boundary off the film')
                   for layer in self.contact_layers]
        claims += [(f"periodic condition '{name}' ({face})", self._window_side(face), 'the face continues in its image')
                   for name, face in periodic]
        for index, region in enumerate(boundary):
            others = [(f"{BOUNDARY_KIND} '{other.name}'", other.facets, 'one prescribed value per boundary: separate '
                                                                        'the selections')
                      for other in boundary[:index]]
            for owner, facets, reason in claims + others:
                shared = int(np.isin(region.facets, facets).sum())
                if shared:
                    raise ValueError(f"{self._label()}: {BOUNDARY_KIND} '{region.name}' shares {shared} mesh facet(s) "
                                     f'with {owner} ({reason})')

    def _check_layer_boundaries(self) -> None:
        """OpenBoundaryHost's ground / terminal check plus the prescribed currents: none in the infinite-element layer,
        on its outer surface or beyond it (open space is source-free)."""
        super()._check_layer_boundaries()
        off = self._layer_elements()
        inside = np.union1d(self._layer_dofs, self._infinite_dofs)
        for source in self.sources:
            region = source.region
            if (np.isin(self.boundary_dofs(region.facets), inside).any() if region.elements is None
                    else (region.elements & off).any()):
                raise ValueError(f"{self._label()}: {region.kind} '{region.name}' lies in the infinite-element layer "
                                 'or on its outer surface (source-free open space): keep sources inside the '
                                 'modelled region')
