"""FEM scalar diffusion on tetrahedron meshes (the 2D fem.diffusion analogue): -div(C grad u) + a u
(+ c du/dt) = f by Lagrange P1 / P2 on the active window elements (full 3 x 3 tensor C). FEMDiffusionSystem3D: host
assembly (fem.assembly3d), Dirichlet / Neumann / Robin face conditions (outer faces on the window, object interface
faces), held element regions and fixed dofs, P0, point and gradient (extra) loads, implicit-Euler capacity; the linear
solve by a solver of the PCGSolver protocol on the run backend. FEMDiffusionPhysicsBase3D: the shared physics wrapper
(heat 3D, magnetostatics_3d). fem_diffusion_estimate_3d: their memory estimate."""
# Numbering: the full-mesh map throughout (nodes, then n_points + edge for P2); the assembled matrices keep it, the
# solve uses the free dofs of the active elements (window elements with conduction, loss or capacity). Dofs of no
# active element keep their value; PML shell dofs get the field at their position clamped into the window.
import numpy as np

from ..core.backend import to_host
from ..core.constants import FACES_3D, TETRAHEDRON_MESH
from ..core.fv_diffusion import BCSide
from ..core.memory_estimate import MemoryEstimate
from ..core.monitors import FieldProbe
from .assembly3d import (SplitCoefficient, assemble_face_load_3d, assemble_face_mass_3d,
                         assemble_lagrange_gradient_load_3d, assemble_lagrange_load_3d, assemble_lagrange_mass_3d,
                         assemble_lagrange_stiffness_3d, assemble_point_load_3d, element_basis_integrals_3d,
                         element_integrals_3d)
from .diffusion import (EdgeCondition as FaceCondition,   # FaceCondition: the same kinds on faces
                        FEMDiffusionPhysicsCommon, FEMDiffusionSystemCommon, KeptTerms, active_dofs, diagonal_csr,
                        direct_factor_item, fem_system_estimate, host_direct_name, lagrange_entries_per_dof,
                        robin_anchoring, robin_assembled)
from .dofs3d import lagrange_dofs_3d
from .interface_layers import split_dof_map_3d
from .mesh import side_members
from .mesh3d import clamp_into_window_3d, plane_slack, window_faces
from .sampling3d import PointLocator3D, centroid_values_3d, evaluate_lagrange_3d

FEM_FILL_FACTOR_3D = {1: 2.0, 2: 3.0}      # SuperLU fill over the 7-point 3D heuristic at equal unknowns (uncalibrated)


class FEMDiffusionSystem3D(FEMDiffusionSystemCommon):
    """Lagrange system of one scalar unknown on a TetrahedronMesh. The owner sets conditions and sources, calls
    assemble(tensor, capacity_over_dt) while operator_dirty, then solve(source density); `values` = u in the full-mesh
    numbering (module header)."""

    def __init__(self, mesh, order=2, linear_solver=None, *, backend='cpu', label=lambda: 'fem diffusion',
                 unknown_name='unknown', anchor_text='Dirichlet or Robin face, held region or volumetric loss',
                 remedy_text='', require_anchors=True):
        super().__init__(mesh, order, linear_solver, backend, label, unknown_name, anchor_text, remedy_text,
                         require_anchors)
        self.full = lagrange_dofs_3d(mesh, self.order)        # state / display numbering (on the current geometry)
        self.reference_full = self.full                       # the same numbering on the reference mesh
        self.geometry = mesh                                  # mesh view the assembly integrates on (set_geometry)
        self.element_map = lagrange_dofs_3d(mesh, 0)          # P0 fields
        self.values = np.zeros(self.full.n_dofs)
        self.window_elements = mesh.window_elements()
        self.face_conditions = {face: (FaceCondition(), 0) for face in FACES_3D}   # face -> (condition, sequence)
        self.surface_conditions = []   # [faces, FaceCondition, sequence] of object interfaces
        self.fixed_dofs = []           # [dof ids, values (per dof), sequence] of add_fixed_dofs (anchors, potentials)
        self.point_sources = []        # (element, reference (3,), power)
        self.stretch = None            # fem.infinite_elements.InfiniteElementMap of an infinite-element layer, or None
        self.extra_terms = {}          # name -> constant CSR (n_dofs, n_dofs) added to every assembled operator
        self.links = {}                # name -> surface_links.SurfaceLink, None until its first value (set_link)
        self.assembled_links = {}      # the links of the last assembly: those `values` was solved with
        self._periodic_pairs = []      # (destination, source, sign) of add_periodic_pairs
        self.active = None             # bool per element of the last assembly
        self._active_dofs = None       # bool per full dof of the last assembly
        self._window_faces = {}
        self._shell = None

    @property
    def solved_elements(self):
        """Bool per element of the last assembly, None before one (as the 2D system; here no other elements join it)."""
        return self.active

    def _full_ids(self, ids) -> np.ndarray:
        return ids   # the system numbering is the full-mesh one

    def _window_side(self, face) -> np.ndarray:
        return self.face_faces(face)

    def _outer_face_load(self, face, value) -> np.ndarray:
        return assemble_face_load_3d(self.full, self.face_faces(face), value)

    def _apply_split(self, split) -> None:
        self.reference_full = split_dof_map_3d(lagrange_dofs_3d(self.mesh, self.order), split)
        self.full = (self.reference_full if self.geometry is self.mesh
                     else split_dof_map_3d(lagrange_dofs_3d(self.geometry, self.order), split))
        self._shell = None
        self._terms = KeptTerms()

    def set_geometry(self, view) -> None:
        """Mesh view the next assembly integrates on: `mesh` itself or a fem.coefficient_pde.DeformedMesh of it (a
        moving mesh): `full` becomes the (topologically identical) Lagrange map on the view, so every assembly, flux
        and element integral reads the deformed geometry; the kept terms are dropped. Window faces, the PML shell
        locations and `element_map` stay on the reference mesh (fields render there)."""
        if view is self.geometry:
            return
        if view is not self.mesh and getattr(view, 'base', None) is not self.mesh:
            raise ValueError(f'{self.label()}: set_geometry needs this mesh or a DeformedMesh of it')
        self.geometry = view
        self.full = (self.reference_full if view is self.mesh
                     else split_dof_map_3d(lagrange_dofs_3d(view, self.order), self.interface_split))
        self._terms = KeptTerms()
        self.operator_dirty = True

    # ---- conditions and sources ----
    def add_surface_condition(self, faces, condition) -> int:
        """Condition on mesh faces (object interfaces); returns its handle for set_surface_condition."""
        self.surface_conditions.append([np.unique(np.asarray(faces, dtype=np.int64)), condition,
                                        self._next_sequence()])
        if condition.kind != 'neumann':
            self.operator_dirty = True
        return len(self.surface_conditions) - 1

    def set_surface_condition(self, handle, condition) -> None:
        """Replace the condition of an add_surface_condition handle (a value-only change keeps the factor)."""
        entry = self.surface_conditions[handle]
        self._note_change(entry[1], condition)
        entry[1] = condition

    def add_fixed_dofs(self, dof_ids, values) -> int:
        """Fix u = values (a number or one per dof) on explicit full-mesh dofs (an anchor, a boundary potential);
        returns its handle for set_fixed_dofs. Dofs of no active element are skipped at assembly."""
        self.fixed_dofs.append([np.zeros(0, dtype=np.int64), np.zeros(0), 0])
        handle = len(self.fixed_dofs) - 1
        self.set_fixed_dofs(handle, dof_ids, values)
        return handle

    def set_fixed_dofs(self, handle, dof_ids, values) -> None:
        """Replace the dofs / values of an add_fixed_dofs handle (empty ids: none); it takes a new sequence, so it wins
        dofs shared with every earlier condition."""
        ids = np.asarray(dof_ids, dtype=np.int64).reshape(-1)
        if ids.size and (ids.min() < 0 or ids.max() >= self.full.n_dofs):
            raise ValueError(f'{self.label()}: a fixed dof lies outside 0 .. {self.full.n_dofs - 1}')
        values = np.broadcast_to(np.asarray(values, dtype=np.float64), ids.shape).copy()
        self.fixed_dofs[handle] = [ids, values, self._next_sequence()]
        self.values[ids] = values
        self.operator_dirty = True

    def set_element_values(self, element_mask, value) -> None:
        """Write u = value on every dof of the masked elements (initial / held values)."""
        self.values[self.full.element_dofs_of(np.asarray(element_mask, dtype=bool))] = value

    def add_point_source(self, element, reference, power) -> None:
        """Add a point source of total `power` at a located point (element >= 0, reference coordinates (3,)); dropped
        when that element is not active."""
        if not 0 <= int(element) < self.mesh.n_elements:
            raise ValueError(f'{self.label()}: the point source lies outside the mesh')
        self.point_sources.append((int(element), np.asarray(reference, dtype=np.float64).reshape(3), float(power)))

    def set_link(self, name, link) -> None:
        """Add or replace the conductance `name` between facing surfaces (surface_links.SurfaceLink on `full`); None
        announces one whose first value is still to come: assembling before it raises. A link equal to the current one
        keeps the operator."""
        current = self.links.get(name)
        if link is not None and current is not None and link.same_as(current):
            return
        self.links[name] = link
        self.operator_dirty = True

    @property
    def awaits_links(self) -> bool:
        """True while an announced link has no value."""
        return any(link is None for link in self.links.values())

    def link_totals(self) -> tuple:
        """(flow slave -> master [c u m], loss, conductance) of the last solve, summed over the assembled links."""
        totals = [link.totals(self.values) for link in self.assembled_links.values()]
        return tuple(float(sum(column)) for column in zip(*totals)) if totals else (0.0, 0.0, 0.0)

    def restore_links(self, links) -> None:
        """The assembled_links of a restored solution (reports read them); the next solve re-assembles if they are not
        those of the current matrix."""
        if any(links.get(name) is not link for name, link in self.assembled_links.items()):
            self.operator_dirty = True
        self.assembled_links = dict(links)

    def _link_terms(self, kept, active_dofs) -> list:
        """The kept operator terms of the links; zero row sums: no anchor, but two bodies they join count as one
        region."""
        for name, link in self.links.items():
            if not active_dofs[link.dofs].all():
                raise RuntimeError(f"{self.label()}: the surface conductance '{name}' joins an element that is not "
                                   'solved')
            if self.stretch is not None and self.stretch.layer[link.elements].any():
                raise NotImplementedError(f"{self.label()}: the surface conductance '{name}' reaches the "
                                          'infinite-element layer (keep it in the modelled region)')
        return [kept.term(f'link {name}', (self.full, link), lambda link=link: link.matrix(self.full.n_dofs))
                for name, link in self.links.items()]

    def add_periodic_pairs(self, destination, source, sign) -> None:
        """Tie full-mesh dofs u_destination = sign u_source (+1 periodic, -1 antiperiodic; fem.periodic_constraints):
        the free dofs solve on their class roots (P^T K P), fixed values propagate through the classes; every tied dof
        must be active (an inactive member raises at assembly)."""
        destination = np.asarray(destination, dtype=np.int64)
        self._periodic_pairs.append((destination, np.asarray(source, dtype=np.int64),
                                     np.broadcast_to(np.asarray(sign, dtype=np.float64), destination.shape)))
        self._rebuild_periodic()

    def face_faces(self, face) -> np.ndarray:
        """Int64 mesh faces of the window on an outer face (fem.mesh3d.window_faces, cached)."""
        cached = self._window_faces.get(face)
        if cached is None:
            cached = self._window_faces[face] = window_faces(self.mesh, face)
        return cached

    def _conditions(self):
        return self._all_face_conditions()

    def _point_powers(self) -> list:
        return [power for _, _, power in self.point_sources]

    def _all_face_conditions(self):
        """(faces, condition, sequence) of the outer faces, then the interfaces."""
        for face, (condition, sequence) in self.face_conditions.items():
            yield self.face_faces(face), condition, sequence
        for faces, condition, sequence in self.surface_conditions:
            yield faces, condition, sequence

    def _active_faces(self, faces) -> np.ndarray:
        """The faces with an active element on either side (their nodes are active dofs)."""
        first, second = side_members(self.mesh.face_elements[faces], self.active)
        return faces[first | second]

    def _dirichlet_dofs(self, faces) -> np.ndarray:
        """Sorted int64 dofs a Dirichlet condition on mesh faces holds: those of its faces with an active element
        beside them, plus the shell trace dofs on its other faces (a terminal on an insulator under a shell)."""
        full = self.full
        held = full.face_dofs(self._active_faces(faces)) if len(faces) else np.zeros(0, dtype=np.int64)
        if not self.shells or not len(faces):
            return held
        others = full.face_dofs(faces)
        return np.union1d(held, others[np.isin(others, self._shell_dofs())])

    # ---- assembly ----
    def _map_rows(self, dofs, elements):
        return elements   # every mesh element, in order

    def _map_ids(self, dofs):
        return slice(None)

    def row_sum_masses(self, density, elements) -> np.ndarray:
        return assemble_lagrange_load_3d(self.full, np.asarray(density, dtype=np.float64),
                                         elements=np.asarray(elements, dtype=bool))

    def assemble(self, tensor, capacity_over_dt=None, lumped=None) -> None:
        """Assemble on the window elements that conduct (tensor (n_elements, 3, 3) of C), lose or (capacity_over_dt
        per element, transient) store; lumped (bool per element): a diagonal capacity (_capacity_split, linear
        elements); eliminate the fixed dofs, check every free region's anchor, factorise."""
        mesh, full = self.mesh, self.full
        tensor = np.asarray(tensor, dtype=np.float64)
        if tensor.shape != (mesh.n_elements, 3, 3):
            raise ValueError(f'{self.label()}: coefficient tensor has shape {tensor.shape}, expected '
                             f'({mesh.n_elements}, 3, 3)')
        if self.links and self.awaits_links:
            waiting = ', '.join(name for name, link in self.links.items() if link is None)
            raise RuntimeError(f'{self.label()}: no contact state arrived yet through {waiting}: the solid it reads '
                               'must be solved first (list it before this physics)')
        active = (np.einsum('mii->mi', tensor) > 0.0).any(axis=1) | (self.loss_coefficient > 0.0)
        if capacity_over_dt is not None:
            capacity_over_dt = np.broadcast_to(np.asarray(capacity_over_dt, dtype=np.float64), (mesh.n_elements,))
            active |= capacity_over_dt > 0.0
        active &= self.window_elements
        if not active.any():
            raise ValueError(f'{self.label()}: no window element conducts, loses or stores (all coefficients 0)')
        self.active = active
        kept = self._terms
        coefficient, degree = tensor, None
        if self.stretch is not None:   # infinite-element layer: det F F^-1 C F^-T at its rule points
            if self.loss_coefficient.any() or capacity_over_dt is not None:
                raise NotImplementedError(f'{self.label()}: infinite elements carry the stiffness only (no loss or '
                                          'capacity term)')
            coefficient = SplitCoefficient(tensor, self.stretch.stiffness_coefficient(tensor), self.stretch.layer)
            degree = self.stretch.quadrature_degree(2 * self.order)
        # terms whose inputs repeat (k in a radiation / sigma(T) loop) are kept, not re-assembled
        terms = [kept.term('stiffness', (active, tensor, self.stretch),
                           lambda: assemble_lagrange_stiffness_3d(full, coefficient, elements=active, degree=degree))]
        conducting = active & (tensor != 0.0).any(axis=(1, 2))
        self._idle = self._find_idle(full, conducting, active, self.periodic,
                                     lambda elements: element_basis_integrals_3d(full, elements)[:2])
        self._find_step_edges(conducting)
        terms.extend(self._loss_terms(kept, active, full.n_dofs,
                                      lambda loss: assemble_lagrange_mass_3d(full, loss, elements=active)))
        self._capacity_matrix = self._capacity_diagonal = None
        if capacity_over_dt is not None:
            consistent, diagonal = self._capacity_split(capacity_over_dt, lumped, active, full)
            self._capacity_matrix = kept.term('capacity', (active, consistent),
                                              lambda: assemble_lagrange_mass_3d(full, consistent, elements=active))
            terms.append(self._capacity_matrix)
            if diagonal is not None:
                self._capacity_diagonal = diagonal
                terms.append(kept.term('lumped capacity', (active, diagonal), lambda: diagonal_csr(diagonal)))
        active_dofs = np.zeros(full.n_dofs, dtype=bool)
        active_dofs[full.element_dofs[active].ravel()] = True
        self._active_dofs = active_dofs
        storing = active & (self.loss_coefficient > 0.0)
        if capacity_over_dt is not None:
            storing |= active & (capacity_over_dt > 0.0)
        anchored_dofs = self._storing_dofs(full, storing)   # anchors by topology (floating_region_count)
        for index, (faces, condition, _) in enumerate(self._all_face_conditions()):
            faces = self._active_faces(faces) if len(faces) else faces
            if len(faces) and robin_assembled(condition):
                self._refuse_interface_facets(faces, 'a Robin condition')
                terms.append(kept.term(f'robin {index}', (faces, condition.h),
                                       lambda: assemble_face_mass_3d(full, faces, condition.h)))
                anchored_dofs[full.face_dofs(robin_anchoring(faces, condition))] = True
        if self.exterior is not None:   # FEM-BEM exterior: a dense block on its trace dofs (fem.bem_coupling)
            ids = self.exterior.full_ids
            if not active_dofs[ids].all():
                missing = int(np.sum(~active_dofs[ids]))
                raise ValueError(f'{self.label()}: {missing:,} dofs of the BEM exterior boundary lie in no solved '
                                 'element: the elements beside the exterior faces must conduct / hold the field')
            terms.append(self._exterior_term(kept, full, ids, full.n_dofs))
            if self.exterior.anchors:
                anchored_dofs[ids] = True
        if self.extra_operator is not None:   # FEMDiffusionSystemCommon.extra_operator; zero row sums: no anchor
            elements = np.flatnonzero(active)
            terms.append(self.extra_operator(elements, full.element_dofs[elements], full.n_dofs, tensor))
        terms.extend(self._interface_terms(kept, full, active, active, False))   # zero row sums: no anchor
        shells = self._shell_terms(kept, full, active, False)   # zero row sums: no anchor
        if shells:   # a shell over unsolved elements (an insulator's face): its trace dofs join the active dofs
            terms.extend(shells)
            active_dofs[self._shell_dofs()] = True
        sides = None if self.interface_split is None else self.interface_split.electrode_sides
        if sides is not None:   # the electrodes' own dofs under films (no element uses them)
            active_dofs[full.entity_count + sides.copies[active[sides.elements]]] = True
        if self.links:
            terms.extend(self._link_terms(kept, active_dofs))
            self.assembled_links = dict(self.links)
        kept.drop_unused()
        terms.extend(self.extra_terms.values())   # owner terms (magnetic thin sheets): no anchors
        fixed_value, _ = self._fixed_values()
        held = ~np.isnan(fixed_value)
        fixed = np.flatnonzero(active_dofs & held)
        free = np.flatnonzero(active_dofs & ~held)
        matrix = self._sum.sum(terms)   # pattern_sum: one pattern whatever the coefficients (cuDSS plan reuse)
        reduced, coupling = self._split.split(matrix, free, fixed)   # value gathers while pattern and dofs repeat
        anchored_dofs[self._film_anchors(full, held, self.periodic)] = True
        anchored_rows = anchored_dofs[free]
        self.reduction = None if self.periodic is None else self.periodic.reduction(free)
        if self.reduction is not None:   # periodic / sector ties: the class roots, P^T K P (kept slot map)
            reduced = self.reduction.reduce(reduced)
            anchored_rows = self.reduction.any_rows(anchored_rows)
        if self.require_anchors:
            self._check_anchors(reduced, anchored_rows)
        self._matrix, self._reduced = matrix, reduced
        self._free, self._fixed = free, fixed
        self._coupling = coupling
        self._refresh_constant_terms()
        self._factorize()
        self.operator_dirty = False

    def _fixed_values(self) -> tuple:
        """(value per full dof, NaN when free; sequence of the condition holding it, 0 when free) of the Dirichlet faces,
        held regions and fixed dofs on the active dofs of the last assembly; later sequences win shared dofs."""
        full, active_dofs = self.full, self._active_dofs
        constraints = []   # (sequence, dof indices, value)
        for faces, condition, sequence in self._all_face_conditions():
            if len(faces) and condition.kind == 'dirichlet':
                constraints.append((sequence, self._dirichlet_dofs(faces), condition.value))
        split = self.interface_split
        for mask, value, sequence in self.held:
            if split is not None and split.electrode_sides is not None:
                from .interface_layers import held_region_dofs
                ids = held_region_dofs(full, mask)
            else:
                ids = full.element_dofs_of(mask)
            constraints.append((sequence, ids[active_dofs[ids]], value))
        for ids, values, sequence in self.fixed_dofs:
            keep = active_dofs[ids]
            constraints.append((sequence, ids[keep], values[keep]))
        fixed_value = np.full(full.n_dofs, np.nan)
        owner = np.zeros(full.n_dofs, dtype=np.int64)   # sequence of the condition holding each dof (0 free)
        for sequence, indices, value in sorted(constraints, key=lambda entry: entry[0]):
            fixed_value[indices] = value
            owner[indices] = sequence
        if self.periodic is not None:   # a class with a fixed member is fixed as a whole (its images)
            propagated = self.periodic.propagate(fixed_value)
            owner[np.isnan(fixed_value) & ~np.isnan(propagated)] = self._sequence + 1
            fixed_value = propagated
        return fixed_value, owner

    def _refresh_constant_terms(self) -> None:
        """Loss / Robin drives, fixed values, their owners and the lift of the current conditions on the last assembly
        (the fixed dof set and the matrix unchanged)."""
        full, active = self.full, self.active
        static_load = np.zeros(full.n_dofs)
        if self.loss_coefficient.any():
            static_load += assemble_lagrange_load_3d(full, self._conducting_share(self.loss_drive), elements=active)
            if self._idle is not None:
                static_load += self._idle.sums(self.loss_drive, full.n_dofs)
        for faces, condition, _ in self._all_face_conditions():
            faces = self._active_faces(faces) if len(faces) else faces
            if len(faces) and robin_assembled(condition):
                static_load += assemble_face_load_3d(full, faces, condition.h * condition.external)
        fixed_value, self._dof_owner = self._fixed_values()
        fixed = self._fixed
        self._lift = (self._coupling @ fixed_value[fixed]) if fixed.size else np.zeros(self._free.size)
        self.values[fixed] = fixed_value[fixed]
        self._static_load = static_load
        self._constants_stale = False

    # ---- solve ----
    def solve(self, source_density=None, extra_load=None) -> None:
        """Solve the last assembly for assembled_load(source_density, extra_load); writes `values` and extends them
        into the PML shell."""
        self._solve_reduced(self.assembled_load(source_density, extra_load))
        self._level_step()
        self._extend_into_shell()
        self.n_solves += 1

    def assembled_load(self, source_density=None, extra_load=None) -> np.ndarray:
        """Load of the last assembly: the P0 source density f per element (None: none) and an assembled (n_dofs,)
        extra_load (gradient loads of drives; None: none) on top of the face, loss and point terms (transient: + C/dt u
        of the current values)."""
        if self.operator_dirty or self.active is None:
            raise RuntimeError(f'{self.label()}: assemble before solve')
        if self._constants_stale:
            self._refresh_constant_terms()
        full = self.full
        load = self._static_load.copy()
        if extra_load is not None:
            load += np.asarray(extra_load, dtype=np.float64)
        if source_density is not None:
            density = np.asarray(source_density, dtype=np.float64)
            if self.stretch is not None and density[self.stretch.layer].any():
                raise NotImplementedError(f'{self.label()}: a volume source inside the infinite-element layer is not '
                                          'mapped (keep sources in the modelled region)')
            if density.any():
                load += assemble_lagrange_load_3d(full, self._conducting_share(density), elements=self.active)
                if self._idle is not None:
                    load += self._idle.sums(density, full.n_dofs)
        for faces, condition, _ in self._all_face_conditions():
            if condition.kind == 'neumann' and condition.value != 0.0 and len(faces):
                self._refuse_interface_facets(faces, 'a boundary flux')
                load += assemble_face_load_3d(full, self._active_faces(faces), condition.value)
        sources = [entry for entry in self.point_sources if self.active[entry[0]]]
        if self.stretch is not None and any(self.stretch.layer[entry[0]] for entry in sources):
            raise NotImplementedError(f'{self.label()}: a point source inside the infinite-element layer is not mapped')
        if sources:
            elements, references, powers = zip(*sources)
            load += assemble_point_load_3d(full, np.array(elements), np.array(references), np.array(powers))
        if self._capacity_matrix is not None:
            load += self._capacity_matrix @ self.values
        if self._capacity_diagonal is not None:
            load += self._capacity_diagonal * self.values
        return load

    def _extend_into_shell(self) -> None:
        """PML shell dofs = the field at their position clamped just inside the window (the tensor edge extension)."""
        if self._shell is None:
            self._shell = shell_dof_locations(self.reference_full)
        ids, elements, reference = self._shell
        if ids.size:
            values, _ = evaluate_lagrange_3d(self.full, self.values, elements, reference, gradients=False)
            found = elements >= 0
            self.values[ids[found]] = values[found]

    def _extend_padding(self) -> None:
        self._extend_into_shell()

    # ---- reactions, fluxes, post-processing ----
    def reaction(self, dof_indices) -> float:
        """Sum of (A u - b) of the last solve over dofs: the flux leaving those fixed dofs into the domain [c u m];
        sources on them are subtracted."""
        residual = self._matrix @ self.values - self._load
        return float(residual[np.asarray(dof_indices, dtype=np.int64)].sum())

    def face_flux(self, face) -> float:
        """inward_flux of an outer face; a Dirichlet face counts only the dofs its condition holds (a shared dof belongs
        to the later condition), so the reactions of all faces add up without double counting."""
        condition, sequence = self.face_conditions[face]
        faces = self.face_faces(face)
        if condition.kind != 'dirichlet' or not len(faces):
            return self.inward_flux(faces, condition)
        face_dofs = self._dirichlet_dofs(faces)
        return self.reaction(face_dofs[self._dof_owner[face_dofs] == sequence])

    def inward_flux(self, faces, condition) -> float:
        """Flux entering the domain through mesh faces under `condition` (dirichlet: the reaction of their dofs)."""
        faces = np.asarray(faces, dtype=np.int64)
        if condition.kind == 'dirichlet':
            return self.reaction(self._dirichlet_dofs(faces)) if len(faces) else 0.0
        faces = self._active_faces(faces) if len(faces) else faces
        if not len(faces):
            return 0.0
        full = self.full
        if condition.kind == 'neumann':
            return condition.value * float(assemble_face_load_3d(full, faces, 1.0).sum())
        drive = assemble_face_load_3d(full, faces, condition.h * condition.external).sum()
        return float(drive - (assemble_face_mass_3d(full, faces, condition.h) @ self.values).sum())

    def value_at(self, elements, reference) -> np.ndarray:
        """u at located points (NaN where the element is -1)."""
        values, _ = evaluate_lagrange_3d(self.full, self.values, elements, reference, gradients=False)
        return values

    def centroid_values(self) -> np.ndarray:
        """Float64 u at every element's reference centroid (D12: the per-element state)."""
        return centroid_values_3d(self.full, self.values)

    def element_integrals(self, tensor=None) -> dict:
        """fem.assembly3d.element_integrals_3d of the last solution over the active elements (0 elsewhere)."""
        elements = np.zeros(self.mesh.n_elements, dtype=bool) if self.active is None else self.active
        return element_integrals_3d(self.full, self.values, elements=elements, tensor=tensor)

    def _solved_map(self) -> tuple:
        return self.full, self.values, np.flatnonzero(self.active), slice(None)

    def gradient_load(self, vector, density=None) -> np.ndarray:
        """(n_dofs,) load of int grad phi_i . g (+ int phi_i f) over the elements of the last assembly: g
        (n_elements, 3) and f (n_elements,) constant per element; the weak divergence of a P0 flux, as
        solve(extra_load=) takes it (exact on the affine tetrahedra). g (n_elements, 4, 3) (density None): linear
        in each element, its values at the corners (corner_fields.flux_load)."""
        if self.active is None:
            raise RuntimeError(f'{self.label()}: assemble before gradient_load')
        if np.ndim(vector) == 3 and density is None:
            return self._corner_load(vector)
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (self.mesh.n_elements, 3):
            raise ValueError(f'{self.label()}: gradient load of shape {vector.shape}, expected '
                             f'({self.mesh.n_elements}, 3)')
        elements = np.flatnonzero(self.active)
        result = assemble_lagrange_gradient_load_3d(self.full, vector, elements=elements)
        if density is not None:
            result += assemble_lagrange_load_3d(self.full, np.asarray(density, dtype=np.float64),
                                                elements=elements)
        return result


def shell_dof_locations(full) -> tuple:
    """(int64 ids, elements, reference coordinates) of the dofs of a full-mesh Lagrange map outside the window and of
    their positions clamped just inside it (empty without a PML shell)."""
    mesh = full.mesh
    if mesh.window_elements().all():
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    points = full.dof_points()
    clamped = clamp_into_window_3d(points, mesh.window)
    inset = plane_slack(mesh.window)
    ids = np.flatnonzero(np.any(np.abs(clamped - points) > 2.0 * inset, axis=1))
    elements, reference = PointLocator3D(mesh).locate(clamped[ids])
    return ids, elements, reference


def coefficient_tensor_3d(c_xx, c_yy, c_zz) -> np.ndarray:
    """Float64 (n, 3, 3) diagonal tensors of per-element components (host or backend arrays)."""
    diagonal = np.stack([np.asarray(to_host(component), dtype=np.float64) for component in (c_xx, c_yy, c_zz)],
                        axis=1)
    return diagonal[:, :, None] * np.eye(3)


class FEMDiffusionPhysicsBase3D(FEMDiffusionPhysicsCommon):
    """Shared wrapper of a FEMDiffusionSystem3D physics on a 'tetrahedra' mesh (heat 3D, potential 3D,
    magnetostatics_3d): FEMDiffusionPhysicsCommon on FACES_3D plus interface conditions, point sources / probes at
    located points; lagrange_field for fem.renderer3d.LagrangeSampleRenderer."""

    _faces = FACES_3D

    def _init_fem(self, domain, order, linear_solver, label, unknown_name, anchor_text, remedy_text,
                  require_anchors=True) -> None:
        if domain.grid_kind != TETRAHEDRON_MESH:
            raise ValueError(f'{label()}: this finite-element solver needs a tetrahedron mesh '
                             '(fem.domain3d.TetrahedronDomain)')
        self.domain = domain
        self.xp = domain.xp
        self.system = FEMDiffusionSystem3D(domain.mesh, order, linear_solver, backend=domain.backend.name, label=label,
                                           unknown_name=unknown_name, anchor_text=anchor_text,
                                           remedy_text=remedy_text, require_anchors=require_anchors)
        self.bcs = {face: BCSide('neumann') for face in FACES_3D}
        self.probes = []   # (FieldProbe, element, reference)

    @property
    def axisymmetric(self) -> bool:
        return False

    def add_surface_condition(self, faces, bc: BCSide) -> int:
        """Condition on mesh faces (object interfaces: BuildContext.boundary_faces); returns its handle."""
        handle = self.system.add_surface_condition(faces, self._condition(bc))
        self._rhs_changed()
        return handle

    def set_surface_condition(self, handle, bc: BCSide) -> None:
        self.system.set_surface_condition(handle, self._condition(bc))
        self._rhs_changed()

    def _locate_point(self, point, what) -> tuple:
        """(element, reference (3,)) of one point (x, y, z) [m]; ValueError outside the mesh."""
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        if elements[0] < 0:
            raise ValueError(f'{what} at {tuple(float(value) for value in point)} m lies outside the mesh')
        return int(elements[0]), reference[0]

    def add_point_source_at(self, point, power: float) -> None:
        """Point source of total `power` at (x, y, z) [m] (the exact delta load sum P phi_i(x0))."""
        self.system.add_point_source(*self._locate_point(point, 'point source'), power)
        self._rhs_changed()

    def add_probe_at(self, point) -> FieldProbe:
        """Record the field at (x, y, z) [m] (evaluated in its element) whenever the physics records probes."""
        element, reference = self._locate_point(point, 'probe')
        probe = FieldProbe(element, 0, self._probe_field)
        self.probes.append((probe, element, reference))
        return probe

    def _record_probes(self, time, replace_same_time=False) -> None:
        for probe, element, reference in self.probes:
            value = self.system.value_at(np.array([element]), reference[None, :])[0]
            probe.record_value(np.float32(self.reference_value + value), time, replace_same_time)


def fem_diffusion_estimate_3d(mesh, order, element_fields, nodal_fields=1, direct=False, multigrid=False, cudss=None,
                              refactorizes=False, active_fraction=1.0, *, precision,
                              mixed, unsymmetric=False, part=None, periodic=()) -> MemoryEstimate:
    """FEMDiffusionSystem3D + its physics on a TetrahedronMeshEstimate (fem.diffusion.fem_system_estimate,
    uncalibrated; direct: fem.diffusion.direct_factor_item); cudss = the 'linear' cuDSS back end or None;
    unsymmetric: a general LU; part, periodic: as fem_diffusion_estimate."""
    n_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    n_active = active_dofs(n_dofs, active_fraction)
    from ..solvers.host_direct import sized_direct   # numpy only at module level
    direct = sized_direct(direct, n_active, 3)
    direct_factor = direct_factor_item(direct, mesh, order, n_active, unsymmetric, part, periodic)
    return fem_system_estimate(n_dofs, lagrange_entries_per_dof(mesh, order), 10 if order == 2 else 4,
                               int(mesh.n_elements),
                               element_fields, nodal_fields, 3, direct_factor=direct_factor, multigrid=multigrid,
                               cudss=cudss, refactorizes=refactorizes, active_fraction=active_fraction,
                               host_direct=host_direct_name(direct), precision=precision, mixed=mixed,
                               unsymmetric=unsymmetric)
