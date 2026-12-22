"""Moving mesh of electric_currents_ac and electric_currents_transient on element meshes (moving_mesh_deformation):
MovingMeshHost, the shared part of PotentialACFEMPhysics and PotentialTransientFEMPhysics, and ElementStretch, how
elements deform between two geometries. The mesh nodes are taken to move with the material. set_mesh_displacement only
stores the nodal displacement (host dirty when it changed); the next host build switches the solver's dof map to one on
the deformed view of the mesh (fem.coefficient_pde.DeformedMesh; same dofs, elements and electrodes), so the operators
and everything cached per dof map object follow, and the published state stays the one of the geometry it was solved on
until then. Fields keep the numbering of the reference mesh. Host numpy; imports no model layer."""
# Conventions:
# - AC: a small signal on the deformed geometry. Transient: the history points keep their charge, not their potential
#   (PotentialTransientFEMPhysics._carry_charge), so d/dt (C(x) V) holds the motional current V dC/dt.
# - Reset on a new geometry although not keyed by the dof map object: the film matrices (_film_matrices_kept) and the
#   loads of the prescribed currents (SourceRegion). A new cache of the solvers must be keyed by the map or join
#   _set_geometry.
# - The current density of a source and the values per area of films and shells hold on the deformed area.
# - Refused for every displacement (ValueError, nothing right could be computed): motion of the infinite-element layer
#   or of what lies beyond it, across a model mirror plane or off the rotation axis, unequal motion of the two sides of
#   a periodic condition (a rotational sector: any motion of the cut).
from dataclasses import replace

import numpy as np

from ...core.backend import to_host
from ...core.model_check import model_check_of
from ...fem.assembly import assemble_edge_load, assemble_load
from ...fem.assembly3d import assemble_face_load_3d, assemble_lagrange_load_3d

DEFORMATION_COUPLING = 'moving_mesh_deformation'   # = coupling.definitions_ale.DEFORMATION_COUPLING (not imported)
RIGID = 1e-9   # relative stretch below which elements count as undeformed (rounding of moved node coordinates)


def moving_mesh_target(context) -> bool:
    """Whether an enabled moving_mesh_deformation moves the mesh of this physics: a new operator and geometry per
    transfer (context: a definition estimate context with spec and physics_spec)."""
    return any(coupling.enabled and coupling.type == DEFORMATION_COUPLING
               and coupling.target == context.physics_spec.name for coupling in context.spec.couplings)


def _cells(mesh) -> np.ndarray:
    return mesh.tets if mesh.points.shape[1] == 3 else mesh.triangles


def _same(first, second) -> bool:
    """Two displacements (arrays or None: the reference geometry) are equal."""
    if first is None or second is None:
        return first is second
    return first is second or np.array_equal(first, second)


class ElementStretch:
    """Deformation of mesh elements `elements` from the geometry `old` to `new` (a mesh and views of it): gradient
    (m, d, d) F = dx_new / dx_old of the corner simplex, measure (m,) = new / old volume (x r axisymmetric, at the
    centroid) and change = the largest entry of |measure F^-1 F^-T - 1|, the relative change of the elements' unit
    stiffness (0 for a rigid motion, up to rounding: RIGID). ValueError for an inverted element."""

    def __init__(self, old, new, elements, axisymmetric=False):
        nodes = _cells(old)[elements]
        before, after = old.points[nodes], new.points[nodes]
        spans = [np.swapaxes(corners[:, 1:] - corners[:, :1], 1, 2) for corners in (before, after)]   # columns
        self.gradient = np.matmul(spans[1], np.linalg.inv(spans[0]))
        self.measure = np.linalg.det(self.gradient)
        if axisymmetric:
            self.measure = self.measure * (after[..., 0].sum(axis=1) / before[..., 0].sum(axis=1))
        if not (self.measure > 0.0).all():
            raise ValueError(f'moving mesh: {int(np.count_nonzero(~(self.measure > 0.0)))} mesh elements are inverted '
                             'by the displacement')
        inverse = np.linalg.inv(self.gradient)
        metric = self.measure[:, None, None] * np.matmul(inverse, np.swapaxes(inverse, 1, 2))
        self.change = float(np.abs(metric - np.eye(metric.shape[1])).max()) if len(metric) else 0.0

    def carried(self, density) -> np.ndarray:
        """A flux density (m, d) carried by the material: F density / measure, the same flux through every facet that
        moves along (what a charge fixed to the nodes keeps)."""
        return np.einsum('mcd,md->mc', self.gradient, density) / self.measure[:, None]


def largest_strain(points, displacement, nodes, axisymmetric=False) -> float:
    """Largest relative length change of the edges from node 0 of the cells / facets `nodes` (m, n) (rotations count
    too), axisymmetric also of their circumference; 0 for a translation (axisymmetric: along z)."""
    if not len(nodes):
        return 0.0
    corners, moved = points[nodes], displacement[nodes]
    lengths = np.linalg.norm(corners[:, 1:] - corners[:, :1], axis=2)
    strain = float((np.linalg.norm(moved[:, 1:] - moved[:, :1], axis=2) / lengths).max())
    if axisymmetric:
        strain = max(strain, float((np.abs(moved[..., 0]).max(axis=1) / corners[..., 0].mean(axis=1)).max()))
    return strain


class MovingMeshHost:
    """set_mesh_displacement and the geometry of the dof map (module docstring). The host gives domain, dimensions,
    axisymmetric, window, dofs, sources, mirror_faces, _periodic, _window_side, _layer_elements, _source_region,
    _film_matrices_kept, _host_dirty and _label(); it calls _init_moving_mesh in prepare, _apply_mesh_displacement first
    thing in every host build, hands reference_dofs (never dofs) to the display, and keeps _geometry_state in its
    solution state."""

    def _init_moving_mesh(self) -> None:
        self._moving_mesh = False       # a coupling has handed a displacement over (zero included)
        self._pending_displacement = None   # the last one handed over, None: the reference geometry
        self._displacement = None       # the one of self.dofs
        self._unmoved_dofs = None       # the dof map on the reference mesh once self.dofs has left it

    @property
    def mesh_displacement(self):
        """Host float64 (n_points, d) [m] of the geometry in use or to come (forces, breakdown: is the mesh moved?),
        None on the reference mesh."""
        return self._displacement if self._pending_displacement is None else self._pending_displacement

    @property
    def reference_dofs(self):
        """The dof map on the reference mesh: same numbering as dofs (display)."""
        return self.dofs if self._unmoved_dofs is None else self._unmoved_dofs

    def set_mesh_displacement(self, displacement) -> None:
        """Nodal displacement (n_points, d) [m] of the moving mesh this physics lives on (None / zeros: the reference
        mesh): the next solve assembles on the deformed elements and boundaries; an unchanged one changes nothing.
        ValueError for a bad array and for the motions of the module header."""
        mesh = self.domain.mesh
        if displacement is not None:
            displacement = np.array(to_host(displacement), dtype=np.float64)
            if displacement.shape != mesh.points.shape:
                raise ValueError(f'{self._label()}: mesh displacement of shape {displacement.shape}, expected '
                                 f'{mesh.points.shape}')
            if not np.isfinite(displacement).all():
                raise ValueError(f'{self._label()}: the mesh displacement is not finite')
            if not displacement.any():
                displacement = None
        self._moving_mesh = True
        if _same(displacement, self._pending_displacement):
            return
        if displacement is not None:
            self._check_displacement(displacement)
        self._pending_displacement = displacement
        if not _same(displacement, self._displacement):
            self._host_dirty = True

    def _check_displacement(self, displacement) -> None:
        """ValueError for the motions of the module header."""
        mesh = self.domain.mesh
        lower, upper = np.split(np.asarray(mesh.window, dtype=np.float64), 2)
        slack = RIGID * float((upper - lower).max())
        facets = mesh.faces if self.dimensions == 3 else mesh.edges
        off = self._layer_elements()
        if off is not None and np.abs(displacement[_cells(mesh)[off]]).max() > slack:
            raise ValueError(f'{self._label()}: the moving mesh moves nodes of the infinite-element layer (its map is '
                             'that of the drawn layer): keep the layer and its inner boundary fixed')
        for face in sorted(self.mirror_faces):
            axis = 'xyz'.index(face[0])
            if np.abs(displacement[facets[self._window_side(face)], axis]).max() > slack:
                raise ValueError(f'{self._label()}: the moving mesh moves nodes of the mirror plane {face} across it: '
                                 'let them slide in the plane only (mesh_slip)')
        if self.axisymmetric:
            nodes = _cells(mesh)[self.window]
            radius = mesh.points[nodes, 0]
            if (np.abs(displacement[nodes, 0])[radius <= slack] > slack).any():
                raise ValueError(f'{self._label()}: the moving mesh moves nodes off the rotation axis r = 0: hold '
                                 'their radial displacement at 0 (mesh_slip on x_lo)')
            if (radius + displacement[nodes, 0] < -slack).any():
                raise ValueError(f'{self._label()}: the moving mesh moves nodes to a radius below 0')
        entities = self.reference_dofs.entity_ids() if self._periodic else None
        for condition, destination, source in self._periodic:
            ends = [entities[np.asarray(side, dtype=np.int64)] for side in (destination, source)]
            node = ends[0] < mesh.n_points   # P2 edge dofs follow their end nodes
            first, second = (displacement[side[node]] for side in ends)
            rotation = condition.symmetry.kind == 'rotation'
            apart = np.abs(first).max(initial=0.0) if rotation else np.abs(first - second).max(initial=0.0)
            if rotation:
                apart = max(apart, np.abs(second).max(initial=0.0))
            if apart > slack:
                raise ValueError(f'{self._label()}: the moving mesh moves the faces of periodic condition '
                                 f'{condition.name!r} ' + ('(a rotational sector: hold them fixed)' if rotation else
                                                           'apart (partner nodes need the same displacement)'))

    # --- the geometry of the dof map ------------------------------------------------------
    def _apply_mesh_displacement(self) -> None:
        """Before a host build: the dof map on the last displacement handed over; nothing while it is the map's."""
        if not _same(self._pending_displacement, self._displacement):
            self._set_geometry(self._pending_displacement)

    def _set_geometry(self, displacement) -> None:
        """self.dofs on the deformed view of the mesh (None: the reference map itself) and the loads on it; the caller
        builds a new host."""
        from ...fem.coefficient_pde import DeformedMesh
        if self._unmoved_dofs is None:
            self._unmoved_dofs = self.dofs
        reference = self._unmoved_dofs
        self.dofs = (reference if displacement is None
                     else replace(reference, mesh=DeformedMesh(self.domain.mesh, displacement)))
        self._displacement = displacement
        self._film_matrices_kept = None
        for source in self.sources:
            source.region = self._region_here(source.region)

    def _region_here(self, region):
        """SourceRegion `region` with its load on the present geometry (its mirror factor stays: the planes do not
        move)."""
        if region.elements is None:
            load = (assemble_face_load_3d(self.dofs, region.facets) if self.dimensions == 3
                    else assemble_edge_load(self.dofs, region.facets, axisymmetric=self.axisymmetric))
        else:
            density = region.elements.astype(np.float64)
            load = (assemble_lagrange_load_3d(self.dofs, density, elements=np.flatnonzero(region.elements))
                    if self.dimensions == 3 else
                    assemble_load(self.dofs, density, axisymmetric=self.axisymmetric, elements=region.elements))
        return self._source_region(region.name, region.kind, load, region.mirror_factor, facets=region.facets,
                                   elements=region.elements)

    def _refuse_strain(self, nodes, what, consequence) -> None:
        """Refuse (overridable: core.model_check) a displacement of self.dofs that deforms or turns the cells / facets
        `nodes` (m, n), which `what` names."""
        if self._displacement is None:
            return
        strain = largest_strain(self.domain.mesh.points, self._displacement, nodes, self.axisymmetric)
        if strain > RIGID:
            model_check_of(self.domain).refuse(
                f'{self._label()}: the moving mesh deforms {what} (relative motion of its nodes up to {strain:.3g}): '
                'let it move as a whole', consequence, key=(self.name, 'moving mesh', what))

    # --- the solution state ----------------------------------------------------------------
    def _geometry_state(self):
        """(displacement of self.dofs, the last one handed over) as host copies; None without a moving mesh."""
        if not self._moving_mesh:
            return None
        return tuple(None if values is None else values.copy()
                     for values in (self._displacement, self._pending_displacement))

    def _restore_geometry(self, saved) -> None:
        """Take over a _geometry_state (None: the reference geometry); the host is dirty when self.dofs changes or has
        a displacement to come."""
        if saved is None and not self._moving_mesh:
            return
        displacement, pending = (None, None) if saved is None else saved
        self._moving_mesh = True
        if not _same(displacement, self._displacement):
            self._set_geometry(displacement)
            self._host_dirty = True
        self._pending_displacement = pending
        if not _same(pending, displacement):
            self._host_dirty = True
