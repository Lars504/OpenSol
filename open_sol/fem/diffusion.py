"""FEM scalar diffusion on triangle meshes: -div(C grad u) + a u (+ c du/dt) = f by Lagrange
P1 / P2 on the conducting window elements. FEMDiffusionSystem: host assembly (fem.assembly), Dirichlet / Neumann /
Robin edge conditions (outer faces on the window edge, object outlines), held element regions and fixed dofs,
periodic / sector / electrode ties (fem.periodic_constraints), an infinite-element layer (stiffness), interface layers
(thin films / contact resistances on doubled dofs: fem.interface_layers), P0 and point
sources, implicit-Euler capacity, (r, z) ring weights per radian; the linear solve by a solver of the PCGSolver
protocol on the run backend. FEMDiffusionPhysicsBase: the shared physics wrapper of heat and electric_currents /
electrostatics on triangles. fem_diffusion_estimate / fem_system_estimate: their memory estimate;
cudss_diffusion_estimate: a DiffusionDirectSolver's cuDSS factor."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.backend import array_module, sparse_module, to_host
from ..core.constants import DTYPE, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.fv_diffusion import BCSide, restore_solve_record, solve_record
from ..core.memory_estimate import (CAPACITY_REFRESH_PHASE, FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES,
                                    INT32_BYTES, REASSEMBLY_PHASE, MemoryEstimate, combine, solver_item, solver_items)
from ..core.model_check import model_check_of
from ..core.monitors import FieldProbe
from ..core.solver_base import ONE_LONG_STEP, PhysicsSolver
from . import corner_fields
from .assembly import (SplitCoefficient, _element_groups, _lagrange_at, _weights, assemble_edge_load,
                       assemble_edge_mass, assemble_load, assemble_mass, assemble_stiffness, element_basis_integrals,
                       element_gradient_integrals, pattern_sum, scatter_local, stiffness_degree)
from .coefficient_pde import DeformedMesh
from .dissection import expect_order, solved_rows
from .dofs import lagrange_dofs
from .elements import element_geometry, lagrange_basis
from .mesh import one_sided, side_members
from .mesher import clamp_into_window, window_inset
from .sampling import evaluate, locator

FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
RING_ANGLE = 2.0 * math.pi        # whole rings of an axisymmetric (r, z) solve (integrals here are per radian)
ANCHOR_RTOL = 1e-10               # reduced row sum / diagonal above which a row anchors its connected region
FEM_FILL_FACTOR = 2.0             # SuperLU fill of an FEM operator over the 5-point heuristic (uncalibrated)
FEM_REFACTOR_PHASE = 'refactorisation'   # run phase of a re-assembly's operator copy and solver setup (estimates)


@dataclass(frozen=True)
class EdgeCondition:
    """Condition on mesh edges in the unknown's units: 'dirichlet' (u = value), 'neumann' (inward flux value [c u / m])
    or 'robin' (inward flux h (external - u); h and external numbers or arrays per mesh edge / 3D face, e.g. a
    linearised radiation loss: code reading h goes through robin_assembled / robin_anchoring, never h > 0)."""
    kind: str = 'neumann'
    value: float = 0.0
    h: float = 0.0
    external: float = 0.0


# share of a quadratic element's volume per vertex and per edge dof: the diagonal of its mass matrix over its trace
# (straight elements; the row sums of a vertex are zero or negative)
_QUADRATIC_SHARES = {3: (1.0 / 19.0, 16.0 / 57.0), 4: (1.0 / 36.0, 4.0 / 27.0)}   # by the number of vertices


@dataclass(frozen=True, eq=False)
class IdleElements:
    """Solved elements that store or lose but do not conduct (the coefficient tensor is 0): every dof follows its own
    balance there, so their capacity, loss and volume source are diagonal. A dof of a conducting element belongs to
    that element alone: shares 0 (an element mass matrix would cool its neighbours by what heats the conductor)."""
    elements: np.ndarray   # int64 (m,) mesh elements
    mask: np.ndarray       # bool (n_elements,)
    dofs: np.ndarray       # int64 (m, n_local) in the numbering of the assembly
    shares: np.ndarray     # (m, n_local) volume of every dof, > 0 (x r when axisymmetric), 0 on dofs that conduct
    source: tuple          # what it was made for: (dof map, periodic classes, bool conducting (n_elements,))

    def sums(self, density, n_dofs) -> np.ndarray:
        """(n_dofs,) sum of density (per mesh element) x shares."""
        return scatter_local(n_dofs, self.dofs, self.shares * density[self.elements, None])


class FEMDiffusionSystemCommon:
    """Dimension-free part of FEMDiffusionSystem (triangles) and diffusion3d.FEMDiffusionSystem3D (tetrahedra): the
    linear solver, condition sequences and factor reuse, held regions, volumetric losses, the anchor check and the
    factorisation / solve of the reduced operator. Subclasses provide `values`, `face_conditions` and _full_ids."""
    one_session = True   # core.solver_base.drop_attributes: its extra_operator may belong to an object that knows it

    def __init__(self, mesh, order, linear_solver, backend, label, unknown_name, anchor_text, remedy_text,
                 require_anchors):
        from ..solvers.diffusion_direct import DiffusionDirectSolver
        from ..solvers.sparse_direct import SparseDirectSolver
        if order not in (1, 2):
            raise ValueError(f'{label()}: element order must be 1 or 2, got {order!r}')
        if linear_solver is None:   # scripts: the triangle / tetrahedra Automatic (host SuperLU)
            linear_solver = SparseDirectSolver(backend=backend)
        if isinstance(linear_solver, SparseDirectSolver):
            linear_solver = DiffusionDirectSolver(linear_solver)
        if getattr(linear_solver, 'backend', backend) != backend:
            raise ValueError(f'{label()}: the linear solver runs on the {linear_solver.backend} backend, the mesh on '
                             f'the {backend} one')
        linear_solver.label = label
        self.linear_solver = linear_solver
        if isinstance(linear_solver, DiffusionDirectSolver):   # symmetric element / edge terms: no cuDSS symmetry check
            linear_solver.symmetric_known = True
        self.mesh = mesh
        self.order = int(order)
        self.backend = backend
        self.label = label
        self.unknown_name = unknown_name
        self.anchor_text = anchor_text
        self.remedy_text = remedy_text
        self.require_anchors = bool(require_anchors)
        self.held = []              # (element mask, value, sequence): every (active) dof of the elements fixed
        self.loss_coefficient = np.zeros(mesh.n_elements)   # a per element
        self.loss_drive = np.zeros(mesh.n_elements)         # a u_ext per element
        self.n_solves = 0
        self.operator_dirty = True
        self._constants_stale = False   # a Dirichlet value / Robin external changed: new lift and loads, same factor
        self._sequence = 0          # later conditions win shared dofs
        self._matrix = self._reduced = self._capacity_matrix = None
        self._split = ReducedSplit()    # reduced / coupling slot maps and anchor regions across re-assemblies
        self._sum = SlotSum()           # slots of every term in the summed pattern
        self._terms = KeptTerms()       # assembled terms kept while their inputs repeat
        self._dof_map_cache = None      # (active mask, DofMap) of the last assembly: kept while the active set repeats
        self._free = self._fixed = self._dof_owner = None
        self._coupling = None       # reduced rows x fixed columns of the last assembly (the lift)
        self._lift = self._static_load = self._load = self._solution = None
        # periodic / sector / electrode ties (fem.periodic_constraints; add_periodic_pairs): classes on the full-mesh
        # numbering (2D: restricted to the active dof map per assembly); the free dofs solve on their class roots,
        # P^T K P (reduction); None: the free dofs themselves
        self.periodic = None
        self.reduction = None
        self.stretch = None   # fem.infinite_elements.InfiniteElementMap of an infinite-element layer, or None
        self._infinite_conditions = None   # (add_fixed_dofs handle, add_held index or None) holding it at infinity
        self.exterior = None  # fem.bem_coupling.ExteriorBlock of a FEM-BEM exterior (set_exterior_block), or None
        self._factor_diagonal = None     # what solve_change added to the diagonal of the kept factor
        self._solution_stale = False     # ... and left its change in _solution
        self._capacity_diagonal = None   # lumped capacity of the last assembly per system dof (None: none)
        # optional extra operator term: extra_operator(element ids, their dofs (m, n_local) in the assembly numbering,
        # n_dofs, the (n_elements, d, d) tensor) -> host CSR (n_dofs, n_dofs) added to every assembly (heat_fluid's
        # edge-based convection rows; a nonsymmetric term needs a linear solver that does not assume symmetry)
        self.extra_operator = None
        # interface layers (add_interface_layer; fem.interface_layers): [facets, coefficient, version] per layer, the
        # split of their union (None: no layer or no facet) grouped on `interface_elements`
        self.interface_layers = []
        self._interface_electrodes = []   # per layer the electrode group per facet (-1: interior), None: all interior
        self.interface_split = None
        self.interface_elements = None
        # thin conducting shells (add_shell; fem.surface_stiffness): [facets, coefficient, version] per shell; their
        # (ShellTraces, facet blocks) on the last assembly's map; carriers (2D): bool per element of the elements of
        # the last assembly active only for a shell (no term of their own), None without one
        self.shells = []
        self._shell_parts = {}
        self.carriers = None
        self._idle = None      # IdleElements of the last assembly, None without one
        # True: a quadratic field has a meaning outside the conducting elements too (a temperature), so a step across
        # one element there is drawn linear (_level_step): its parabola would leave the range of both sides
        self.defined_outside = False
        self._step_edges = None   # (conducting, full map, (edge dof, its two end dofs)) of the last assembly
        self._orphans = None   # 2D: bool per map dof of the carriers' dofs held at their values

    def _full_ids(self, ids) -> np.ndarray:
        """Full-mesh ids (into `values`) of system dofs (the numbering of _free / _fixed)."""
        raise NotImplementedError

    def _window_side(self, face) -> np.ndarray:
        """Int64 mesh edges (2D) / faces (3D) of the window on an outer face."""
        raise NotImplementedError

    # ---- interface layers (thin resistive films, contact resistances) ----
    def add_interface_layer(self, facets, coefficient, elements=None, electrodes=None) -> int:
        """Thin layer on interior facets (2D mesh edges, 3D mesh faces) across which the unknown jumps: the flux h (u0
        - u1) crosses it, h [c u / m^2 per unit jump] a film's sigma_film / d (k_film / d for heat), a contact
        conductance per area, or their series / parallel combination (real >= 0: a number, one per mesh facet, or
        a callable f(points, facets); fem.interface_layers.interface_coupling_matrix). The dofs are doubled along
        the union of every layer (split_interface: sides grouped on `elements`, default the window elements; pass
        the elements that carry the unknown, so a film ending on an insulator splits to its end; one set per
        system). Before the first assembly only: the full numbering grows by the copies, appended (full ids taken
        before keep their dofs and name the first side; `values` of a copy start at its original's). `electrodes`
        (int per facet, facets then unique; -1 or None: interior): a facet with one of `elements` beside it under the
        electrode of that number >= 0 (an outer face, an unsolved held body), which then holds or ties the facet's
        electrode copies (interface_layers.ElectrodeSides: edge_dofs / face_dofs give them) instead of the element's
        dofs: the Robin condition h (V_electrode - u). Returns the handle of set_interface_coefficient."""
        if self._matrix is not None:
            raise RuntimeError(f'{self.label()}: interface layers are added before the first assembly (they change '
                               'the dof numbering)')
        mask = self.window_elements if elements is None else np.asarray(elements, dtype=bool)
        if mask.shape != (self.mesh.n_elements,):
            raise ValueError(f'{self.label()}: interface elements of shape {mask.shape}, expected '
                             f'({self.mesh.n_elements},)')
        if self.interface_elements is not None and not np.array_equal(mask, self.interface_elements):
            raise ValueError(f'{self.label()}: every interface layer of a system groups its sides on the same '
                             'elements')
        _check_interface_coefficient(coefficient, self.label)
        facets, first = np.unique(np.asarray(facets, dtype=np.int64), return_index=True)
        if electrodes is not None:
            electrodes = np.asarray(electrodes, dtype=np.int64).reshape(-1)
            if electrodes.size != facets.size:
                raise ValueError(f'{self.label()}: {electrodes.size} electrode numbers for {facets.size} distinct '
                                 'interface facets')
            electrodes = electrodes[first]
        self.interface_layers.append([facets, coefficient, 0])
        self._interface_electrodes.append(electrodes)
        self.interface_elements = mask.copy()
        self._split_interfaces()
        self.operator_dirty = True
        return len(self.interface_layers) - 1

    def set_interface_coefficient(self, handle, coefficient) -> None:
        """New coefficient h of an add_interface_layer handle (same facets): re-assembled at the next assembly (a
        callable is re-evaluated: its values may have changed)."""
        _check_interface_coefficient(coefficient, self.label)
        entry = self.interface_layers[handle]
        entry[1], entry[2] = coefficient, entry[2] + 1
        self.operator_dirty = True

    def _split_interfaces(self) -> None:
        """Split the union of the layers' facets, rebuild the full maps with the copies and extend `values` (a copy
        starts at its original's value); periodic / electrode ties are rebuilt on the new numbering."""
        from .interface_layers import split_interface
        groups = np.concatenate([np.full(entry[0].size, -1, dtype=np.int64) if given is None else given
                                 for entry, given in zip(self.interface_layers, self._interface_electrodes)])
        facets = np.concatenate([entry[0] for entry in self.interface_layers])
        covered = groups >= 0
        split = split_interface(self.mesh, self.order, np.unique(facets[~covered]), self.interface_elements,
                                label=self.label(), electrode_facets=facets[covered],
                                electrode_groups=groups[covered])
        n_entities = self.values.size if self.interface_split is None else self.interface_split.n_entities
        self.interface_split = split
        self._apply_split(split)
        values = np.zeros(self.full.n_dofs)
        values[:n_entities] = self.values[:n_entities]
        if split is not None:
            values[n_entities:] = values[split.origin]
        self.values = values
        if self._periodic_pairs:
            if split is not None and split.electrode_sides is not None:   # ties added before the split: a film on them
                ties = np.concatenate([np.concatenate(pairs[:2]) for pairs in self._periodic_pairs])
                if np.isin(ties, split.electrode_sides.entities).any():
                    raise NotImplementedError(f'{self.label()}: an interface layer under an electrode reaches a '
                                              'periodic / sector boundary (keep the layer off tied boundaries)')
            self._rebuild_periodic()

    def _apply_split(self, split) -> None:
        """Rebuild the full Lagrange maps on the split (None: unsplit) and drop the caches that hold the old ones."""
        raise NotImplementedError

    def _rebuild_periodic(self) -> None:
        """PeriodicConstraints of the stored pairs on the current full numbering; ties on an entity an interior
        interface layer split raise (a copy would need its own partner; the entities under an electrode side stay one
        element dof, which a tied electrode holds at its film's rim)."""
        from .periodic_constraints import PeriodicConstraints
        destination, source, sign = (np.concatenate(parts) for parts in zip(*self._periodic_pairs))
        split = self.interface_split
        if split is not None and np.isin(np.concatenate([destination, source]), split.interior_origin).any():
            raise NotImplementedError(f'{self.label()}: periodic / sector / electrode ties on dofs an interface layer '
                                      'splits are not supported (keep the layer off tied boundaries and electrodes)')
        self.periodic = PeriodicConstraints(self.full.n_dofs, destination, source, sign, label=self.label)
        self.operator_dirty = True

    def _interface_terms(self, kept, dofs, key, elements, axisymmetric) -> list:
        """Coupling CSRs of the layers on an assembly map (kept while dofs / key, facets, coefficient and version
        repeat); a complex result raises (the system is real)."""
        from .interface_layers import interface_coupling_matrix
        if self.interface_layers and self.stretch is not None and self.interface_split is not None:
            touched = _facet_elements(self.mesh)[self.interface_split.facets]
            if self.stretch.layer[touched[touched >= 0]].any():
                raise NotImplementedError(f'{self.label()}: an interface layer inside the infinite-element layer is '
                                          'not mapped')
        terms = []
        for index, (facets, coefficient, version) in enumerate(self.interface_layers):
            if not facets.size:
                continue

            def build(facets=facets, coefficient=coefficient):
                matrix = interface_coupling_matrix(dofs, facets, coefficient, elements=elements,
                                                   axisymmetric=axisymmetric)
                if np.iscomplexobj(matrix.data):
                    raise ValueError(f'{self.label()}: an interface coefficient is complex; this system is real')
                return matrix
            terms.append(kept.term(f'interface {index}', (key, facets, coefficient, version), build))
        return terms

    def _film_anchors(self, dofs, held, periodic) -> np.ndarray:
        """Dofs of an assembly map on the element side of the layers under an electrode whose copies are all fixed
        (held: bool per dof), where h > 0: such a film anchors its region like a Robin condition (periodic: the tie
        classes on the map or None). ValueError when the electrode side of a film facet is neither held nor tied: the
        electrode it was declared for holds something else, so the film would end on nothing."""
        found = [np.zeros(0, dtype=np.int64)]
        for (facets, coefficient, _), electrodes in zip(self.interface_layers, self._interface_electrodes):
            covered = facets[:0] if electrodes is None else facets[electrodes >= 0]
            if not covered.size:
                continue
            from .interface_layers import electrode_side_dofs, facet_trace_dofs
            sides = self.interface_split.electrode_sides
            copies = electrode_side_dofs(dofs, covered)
            fixed = held[copies].all(axis=1)
            closed = fixed if periodic is None else fixed | np.isin(copies, periodic.tied).all(axis=1)
            if not closed.all():
                raise ValueError(f'{self.label()}: {int((~closed).sum())} facet(s) of an interface layer lie under an '
                                 'electrode that does not hold them (no voltage, no tied potential there): the film '
                                 'would end on nothing')
            if not callable(coefficient):   # an insulating film facet anchors nothing
                h = np.asarray(coefficient)
                fixed = fixed & ((h if h.ndim == 0 else h[covered]) > 0.0)
            beside = sides.elements[sides.find(covered)[1]]
            found.append(facet_trace_dofs(dofs, covered[fixed], beside[fixed]).ravel())
        return np.concatenate(found)

    def _refuse_interface_facets(self, facets, what) -> None:
        """NotImplementedError when mesh facets of a one-sided term (a Robin / flux condition) lie on an interface
        layer: which side it acts on would be arbitrary."""
        split = self.interface_split
        if split is not None and len(facets) and np.isin(facets, split.facets).any():
            raise NotImplementedError(f'{self.label()}: {what} on an interface layer is not supported (it would act on '
                                      'one side of the doubled dofs only)')

    # ---- thin conducting shells (tangential conduction along facets) ----
    def add_shell(self, facets, coefficient) -> int:
        """Thin conducting shell on mesh facets (2D mesh edges, 3D mesh faces; outer or interior): the tangential
        stiffness int_S h grad_t u . grad_t v dS of the traces beside them (fem.surface_stiffness), h [c u x m] a sheet
        conductance sigma d (real >= 0: a number, one per mesh facet or a callable f(points, facets)). The trace is the
        active elements' beside each facet; a facet with none (an insulator under the shell, its outer face) reads a
        carrier element: 2D adds it to the active map and holds its dofs no active element or shell trace uses at their
        values (untied ones; `carriers`), 3D adds the shell's trace dofs to the active dofs (a Dirichlet face holds the
        shell dofs on it even without an active element beside it). Facets on dofs an interface layer doubles take the
        linear-profile film form. Zero row sums: anchors nothing. Not in an infinite-element layer. Any time (re-
        assembly); returns the handle of set_shell_coefficient."""
        facets = np.unique(np.asarray(facets, dtype=np.int64))
        if not facets.size:
            raise ValueError(f'{self.label()}: a shell needs at least one facet')
        _check_interface_coefficient(coefficient, self.label, 'a shell')
        self.shells.append([facets, coefficient, 0])
        self.operator_dirty = True
        return len(self.shells) - 1

    def set_shell_coefficient(self, handle, coefficient) -> None:
        """New coefficient h of an add_shell handle (same facets): re-assembled at the next assembly."""
        _check_interface_coefficient(coefficient, self.label, 'a shell')
        entry = self.shells[handle]
        entry[1], entry[2] = coefficient, entry[2] + 1
        self.operator_dirty = True

    def shell_parts(self, handle) -> tuple:
        """(fem.surface_stiffness.ShellTraces, facet blocks (k, n, n) with h) of a shell on the last assembly's map
        (2D: `dofs`, 3D: `full`; the map of `values` of the last solve). RuntimeError before an assembly."""
        parts = self._shell_parts.get(int(handle))
        if parts is None:
            raise RuntimeError(f'{self.label()}: shell {handle} needs an assembly of the current operator')
        return parts

    def _shell_carriers(self, active) -> np.ndarray | None:
        """Bool per element of the window elements a shell facet with no `active` element beside it reads (None:
        none)."""
        if not self.shells:
            return None
        from .surface_stiffness import shell_carriers
        facets = np.unique(np.concatenate([entry[0] for entry in self.shells]))
        carrier = shell_carriers(self.mesh, facets, active, self.window_elements)
        mask = np.zeros(self.mesh.n_elements, dtype=bool)
        mask[carrier[carrier >= 0]] = True
        return mask if mask.any() else None

    def _shell_terms(self, kept, dofs, solved, axisymmetric) -> list:
        """Shell CSRs on an assembly map (kept while map, solved set, facets, coefficient and version repeat); their
        parts kept for shell_parts. A complex result or a shell touching the infinite-element layer raises."""
        if not self.shells:
            return []
        from .surface_stiffness import facet_stiffness_blocks, shell_matrix, shell_traces
        if self.stretch is not None:
            off = self.stretch.layer | self.stretch.outside
            for facets, _, _ in self.shells:
                sides = _facet_elements(self.mesh)[facets]
                if off[sides[sides >= 0]].any():
                    raise NotImplementedError(f'{self.label()}: a shell touching the infinite-element layer is not '
                                              'mapped (keep shells in the modelled region)')
        terms = []
        for index, (facets, coefficient, version) in enumerate(self.shells):
            def build(index=index, facets=facets, coefficient=coefficient):
                traces = shell_traces(dofs, facets, solved, self.window_elements)
                blocks = facet_stiffness_blocks(dofs, facets, coefficient, axisymmetric=axisymmetric)
                if np.iscomplexobj(blocks):
                    raise ValueError(f'{self.label()}: a shell coefficient is complex; this system is real')
                self._shell_parts[index] = (traces, blocks)
                return shell_matrix(dofs, traces, blocks)
            terms.append(kept.term(f'shell {index}', (dofs, solved, facets, coefficient, version), build))
        return terms

    def _shell_dofs(self) -> np.ndarray:
        """Sorted int64 trace dofs of every shell on the last assembly's map (empty without shells)."""
        parts = [self._shell_parts[index][0].dofs() for index in range(len(self.shells)) if index in self._shell_parts]
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)

    # ---- conditions and sources ----
    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _note_change(self, previous, condition) -> None:
        """Operator dirty when a condition change alters the matrix, else (a Dirichlet value, a Robin external at the
        same h) only the lift and loads are refreshed at the next solve; Neumann values are read at every solve."""
        if not _same_operator(previous, condition):
            self.operator_dirty = True
        elif condition.kind != 'neumann':
            self._constants_stale = True

    def set_face_condition(self, face, condition, keep_sequence=False) -> None:
        """Condition of an outer face (the window edge / faces on that side); a value-only change keeps the factor;
        keep_sequence (a value of time t): a set face keeps its place in the order, so shared corner / edge dofs stay
        with their build owner (else it becomes the latest condition)."""
        previous, sequence = self.face_conditions[face]
        if not (keep_sequence and sequence):
            sequence = self._next_sequence()   # dof owners are re-read with the constants
        self.face_conditions[face] = (condition, sequence)
        self._note_change(previous, condition)

    def add_held(self, element_mask, value) -> int:
        """Fix u = value on every dof of the masked elements (held cells: a terminal / reservoir); returns its index
        for set_held_value."""
        mask = np.asarray(element_mask, dtype=bool).copy()
        self.held.append((mask, float(value), self._next_sequence()))
        self.set_element_values(mask, value)
        self.operator_dirty = True
        return len(self.held) - 1

    def set_held_value(self, index, value) -> None:
        """New value of an add_held region (same dofs and order): the lift and loads are refreshed at the next solve,
        the factor is kept."""
        mask, _, sequence = self.held[index]
        self.held[index] = (mask, float(value), sequence)
        self.set_element_values(mask, value)
        self._constants_stale = True

    def add_loss(self, element_mask, coefficient, external) -> None:
        """Add a volumetric loss a (u - external) on the masked elements (a, external numbers or per element)."""
        mask = np.asarray(element_mask, dtype=bool)
        count = self.mesh.n_elements
        coefficient = np.broadcast_to(np.asarray(coefficient, dtype=np.float64), (count,))
        external = np.broadcast_to(np.asarray(external, dtype=np.float64), (count,))
        if (coefficient[mask] < 0.0).any():
            raise ValueError(f'{self.label()}: a volumetric loss coefficient must be >= 0')
        self.loss_coefficient += np.where(mask, coefficient, 0.0)
        self.loss_drive += np.where(mask, coefficient * external, 0.0)
        self.operator_dirty = True

    # ---- lumped capacity (heat phase change: per-node enthalpy) ----
    def row_sum_masses(self, density, elements) -> np.ndarray:
        """Full-numbering float64 row sums int density phi_i of the mass matrix of the masked elements (density per
        element; axisymmetric: x r, per radian): the lumped (row-sum) masses, positive per node on linear elements."""
        raise NotImplementedError

    def _map_rows(self, dofs, elements):
        """Rows of dofs.element_dofs of mesh elements (ids or bool mask) in the DofMap of an assembly."""
        return dofs.element_position[elements]

    def _map_ids(self, dofs):
        """Index of the dofs of the DofMap of an assembly in the full numbering."""
        return dofs.global_ids

    def drive_range(self, source_density=None) -> tuple:
        """(low, high) the values the drives can pull the unknown to: held and external ones (inf, -inf without any);
        -inf / inf where a flux or source (per element, None: none) takes away / adds."""
        conditions = [condition for entities, condition, _ in self._conditions() if len(entities)]
        ends = [np.ravel(condition.external if condition.kind == 'robin' else condition.value)
                for condition in conditions if condition.kind != 'neumann']
        ends += [np.ravel(value) for _, value, _ in self.held] + [np.ravel(values) for _, values, _ in self.fixed_dofs]
        losing = self.loss_coefficient > 0.0
        ends.append(self.loss_drive[losing] / self.loss_coefficient[losing])
        flows = [np.ravel(condition.value) for condition in conditions if condition.kind == 'neumann']
        flows.append(np.ravel(self._point_powers()))
        if source_density is not None:
            flows.append(np.ravel(source_density))
        ends, flows = np.concatenate(ends), np.concatenate(flows)
        return (-np.inf if (flows < 0.0).any() else float(ends.min(initial=np.inf)),
                np.inf if (flows > 0.0).any() else float(ends.max(initial=-np.inf)))

    def storage_masses(self, density, elements) -> np.ndarray:
        """row_sum_masses of `elements` (linear ones) as the last assembly stores them: without the share of an element
        that does not conduct at the dofs of its conducting neighbours."""
        idle = self._idle
        if idle is None:
            return self.row_sum_masses(density, elements)
        elements = np.asarray(elements, dtype=bool)
        dofs = idle.source[0]
        own = idle.sums(np.where(elements, density, 0.0), dofs.n_dofs)
        masses = self.row_sum_masses(density, elements & ~idle.mask)
        masses[self._map_ids(dofs)] += own
        return masses

    def _find_idle(self, dofs, conducting, active, periodic, basis_integrals):
        """IdleElements of an assembly on the DofMap dofs, None without one: the active elements that do not conduct.
        basis_integrals(elements) -> (measure (m,), int phi_n (m, n_local))."""
        mask = active & ~conducting
        elements = np.flatnonzero(mask)
        if not elements.size:
            return None
        last = self._idle
        if (last is not None and last.source[0] is dofs and last.source[1] is periodic
                and np.array_equal(last.source[2], conducting) and np.array_equal(last.mask, mask)):
            return last
        conducts = np.full(dofs.n_dofs, np.nan)
        conducts[dofs.element_dofs[self._map_rows(dofs, active & conducting)].ravel()] = 1.0
        if periodic is not None:   # a tied dof conducts with its images
            conducts = periodic.propagate(conducts)
        element_dofs = dofs.element_dofs[self._map_rows(dofs, elements)]
        measure, shares = basis_integrals(elements)
        if self.order == 2:
            vertices = self.mesh.points.shape[1] + 1
            at_vertex, at_edge = _QUADRATIC_SHARES[vertices]
            shares = measure[:, None] * np.where(np.arange(element_dofs.shape[1]) < vertices, at_vertex, at_edge)
        shares = np.where(np.isnan(conducts[element_dofs]), shares, 0.0)
        return IdleElements(elements, mask, element_dofs, shares, (dofs, periodic, conducting))

    def _find_step_edges(self, conducting) -> None:
        """_step_edges of an assembly: the edge dofs of window elements that do not conduct, off the conducting ones,
        with an end dof on a conducting element."""
        if not self.defined_outside or self.order == 1:
            return
        last, full = self._step_edges, self.full
        if last is not None and last[1] is full and np.array_equal(last[0], conducting):
            return
        edges = np.zeros((0, 3), dtype=np.int64)
        outside = self.window_elements & ~conducting
        if outside.any():
            conducts = np.zeros(full.n_dofs, dtype=bool)
            conducts[full.element_dofs[conducting]] = True
            vertices = self.mesh.points.shape[1] + 1
            pairs = corner_fields.edge_ends(vertices)
            rows = full.element_dofs[outside]
            edges = np.stack([rows[:, vertices:], rows[:, pairs[:, 0]], rows[:, pairs[:, 1]]], axis=-1).reshape(-1, 3)
            edges = edges[~conducts[edges[:, 0]] & conducts[edges[:, 1:]].any(axis=1)]
            edges = edges[np.unique(edges[:, 0], return_index=True)[1]]
        self._step_edges = (conducting, full, edges)

    def _level_step(self) -> None:
        """Set the _step_edges that no condition holds to the mean of their ends."""
        if self._step_edges is None or not len(self._step_edges[2]):
            return
        edges = self._step_edges[2]
        edges = edges[~np.isin(edges[:, 0], self.fixed_ids())]
        self.values[edges[:, 0]] = 0.5 * (self.values[edges[:, 1]] + self.values[edges[:, 2]])

    def _conducting_share(self, per_element) -> np.ndarray:
        """per_element with 0 on the IdleElements of this assembly (their part: IdleElements.sums)."""
        return per_element if self._idle is None else np.where(self._idle.mask, 0.0, per_element)

    def _loss_terms(self, kept, key, n_dofs, mass) -> list:
        """The volumetric loss of an assembly: mass(loss per element) -> CSR, and the diagonal of the idle elements."""
        if not self.loss_coefficient.any():
            return []
        loss = self._conducting_share(self.loss_coefficient)
        terms = [kept.term('loss', (key, loss), lambda: mass(loss))]
        if self._idle is not None:
            own = self._idle.sums(self.loss_coefficient, n_dofs)
            terms.append(kept.term('idle loss', (key, own), lambda: diagonal_csr(own)))
        return terms

    def _storing_dofs(self, dofs, storing) -> np.ndarray:
        """Bool (n_dofs,): the dofs the active `storing` elements anchor by their capacity or loss."""
        anchored = np.zeros(dofs.n_dofs, dtype=bool)
        anchored[dofs.element_dofs[self._map_rows(dofs, self._conducting_share(storing) > 0)].ravel()] = True
        if self._idle is not None:
            anchored |= self._idle.sums(storing.astype(np.float64), dofs.n_dofs) > 0.0
        return anchored

    def _capacity_split(self, capacity_over_dt, lumped, active, dofs) -> tuple:
        """(consistent capacity per element, capacity diagonal per dof of the DofMap dofs or None) of an assembly:
        the capacity of the IdleElements and of the active `lumped` elements moves to the diagonal (the latter as its
        row sums). Row-sum lumping needs linear elements (quadratic vertex rows sum to <= 0)."""
        consistent, diagonal = self._lumped_split(capacity_over_dt, lumped, active)
        idle = self._idle
        if idle is None and diagonal is None:
            return consistent, None
        local = np.zeros(dofs.n_dofs) if diagonal is None else diagonal[self._map_ids(dofs)]
        if idle is not None:
            local = local + idle.sums(capacity_over_dt, len(local))
            consistent = self._conducting_share(consistent)
        return consistent, local

    def _lumped_split(self, capacity_over_dt, lumped, active) -> tuple:
        """_capacity_split without the IdleElements, the diagonal in the full numbering."""
        if lumped is None:
            return capacity_over_dt, None
        if capacity_over_dt is None:
            raise ValueError(f'{self.label()}: a lumped capacity needs a transient (capacity) assembly')
        if self.order != 1:
            raise ValueError(f'{self.label()}: a lumped (row-sum) capacity needs linear elements: quadratic vertex '
                             'rows of the mass matrix sum to zero (triangles) or below (tetrahedra)')
        lumped = np.asarray(lumped, dtype=bool) & active
        if self._idle is not None:
            lumped &= ~self._idle.mask
        return np.where(lumped, 0.0, capacity_over_dt), self.row_sum_masses(capacity_over_dt, lumped)

    # ---- drives linear in an element (corner_fields; vector (n_elements, d + 1, d) at its corners) ----
    def _solved_map(self) -> tuple:
        """(dof map of the last assembly, u in its numbering, its mesh elements, the map's full-numbering ids)."""
        raise NotImplementedError

    def _ring_weighted(self) -> bool:
        return bool(getattr(self, 'axisymmetric', False))

    def _drive_degree(self) -> int:
        """Rule degree of g . grad phi_i, g linear (straight elements: exact)."""
        return self.order + int(self._ring_weighted())

    def _driven(self, vector) -> tuple:
        """(corner values (n_elements, d + 1, d) float64 of a drive given per corner or per element (n_elements, d), dof
        map, u, the solved elements it is not 0 in, full-numbering ids)."""
        count, d = self.mesh.n_elements, self.mesh.points.shape[1]
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape not in ((count, d), (count, d + 1, d)):
            raise ValueError(f'{self.label()}: gradient load of shape {vector.shape}, expected ({count}, {d}) or '
                             f'({count}, {d + 1}, {d})')
        if vector.ndim == 2:
            vector = np.broadcast_to(vector[:, None], (count, d + 1, d))
        dofs, u, elements, ids = self._solved_map()
        return vector, dofs, u, elements[vector[elements].any(axis=(1, 2))], ids

    def _full_load(self, load, ids) -> np.ndarray:
        result = np.zeros(self.values.size)
        result[ids] = load
        return result

    def corner_gradients(self) -> np.ndarray:
        """Float64 (n_elements, d + 1, d) grad u of the last solution at the element corners (0 off the solved
        elements)."""
        dofs, u, elements, _ = self._solved_map()
        return corner_fields.corner_gradients(dofs, u, elements)

    def linear_gradients(self) -> np.ndarray:
        """Float64 (n_elements, d) gradient of the linear interpolant of the last solution (corner_fields)."""
        dofs, u, elements, _ = self._solved_map()
        return corner_fields.linear_gradients(dofs, u, elements)

    def _corner_load(self, vector) -> np.ndarray:
        """gradient_load of a drive per corner."""
        vector, dofs, _, elements, ids = self._driven(vector)
        return self._full_load(corner_fields.flux_load(dofs, vector, elements, self._drive_degree(),
                                                       self._ring_weighted()), ids)

    def flux_integrals(self, vector) -> tuple:
        """(int g (n_elements, d), int g . grad u (n_elements,)) of a drive g per corner: the latter is what the load
        gradient_load(g) does on the last solution, per element."""
        vector, dofs, u, elements, _ = self._driven(vector)
        return corner_fields.flux_integrals(dofs, u, vector, elements, self._drive_degree(), self._ring_weighted())

    def carried_load(self, vector, offset, released=False) -> np.ndarray:
        """Full-numbering load of the flux (u + offset) g of the last solution (corner_fields.carried_load): g per
        corner, or per element, then as solved on linear elements."""
        hats = np.ndim(vector) == 2
        vector, dofs, u, elements, ids = self._driven(vector)
        return self._full_load(corner_fields.carried_load(dofs, u, offset, vector, elements, self._drive_degree(),
                                                          self._ring_weighted(), hats, released), ids)

    # ---- infinite elements ----
    def set_infinite_elements(self, mapping) -> np.ndarray:
        """Make `mapping` (fem.infinite_elements.InfiniteElementMap of this mesh) the infinite-element layer: its
        stiffness integrates over the mapped exterior (`stretch`), its outer surface and the elements beyond it
        (`outside`) are held at u = 0 (the far field: ground at infinity; a grounded enclosure for a finite pole).
        Stiffness only: loss, capacity, sources and an extra_operator on the layer raise at assembly / solve; bodies,
        outlines and point sources inside the layer are the caller's to refuse. One layer per system; returns the
        int64 full-mesh ids of the held outer-surface dofs."""
        mesh = self.mesh
        dimensions = mesh.points.shape[1]
        if self.stretch is not None:
            raise ValueError(f'{self.label()}: one infinite-element layer per system (select every part of it in one '
                             'feature)')
        if self.exterior is not None:
            raise ValueError(f'{self.label()}: infinite elements and a BEM exterior are two open boundaries; keep one')
        if mapping.dimensions != dimensions or np.shape(mapping.layer) != (mesh.n_elements,):
            raise ValueError(f'{self.label()}: the infinite-element map is not one of this {dimensions}D mesh')
        entity_dofs = self.full.edge_dofs if dimensions == 2 else self.full.face_dofs
        outer = layer_outer_surface(mesh, mapping, [self._window_side(face) for face in self.face_conditions
                                                    if face not in mapping.layer_faces])
        if not outer.size:
            raise ValueError(f'{self.label()}: the infinite-element layer has no outer surface on the mesh (it must '
                             'end on the window edge or on elements beyond it)')
        ids = entity_dofs(outer)
        self.stretch = mapping
        held = self.add_held(mapping.outside, 0.0) if mapping.outside.any() else None
        self._infinite_conditions = (self.add_fixed_dofs(ids, 0.0), held)
        self.operator_dirty = True
        return ids

    def infinity_reaction(self) -> float:
        """Reaction (A u - b summed) of the last solve over the dofs the infinite-element layer's conditions own (its
        outer surface and the held elements beyond it; a dof a later condition took counts there): the flux entering
        the domain from infinity [c u per m; axisymmetric per radian], minus what the domain sends there. ValueError
        without a layer."""
        if self._infinite_conditions is None:
            raise ValueError(f'{self.label()}: no infinite-element layer')
        if self._load is None or self._dof_owner is None:
            raise RuntimeError(f'{self.label()}: the flux to infinity needs a solve first')
        handle, held = self._infinite_conditions
        sequences = [self.fixed_dofs[handle][2]] + ([] if held is None else [self.held[held][2]])
        return self.reaction(np.flatnonzero(np.isin(self._dof_owner, sequences)))

    # ---- FEM-BEM exterior (fem.bem_coupling) ----
    def set_exterior_block(self, block) -> None:
        """Make `block` (fem.bem_coupling.ExteriorBlock on this mesh's full numbering; None: none) the exterior: its
        coefficient x unit Steklov block joins every assembled operator on its trace dofs (dense: n^2 entries in the
        pattern and the factor; symmetric, so the solvers' symmetry holds), anchoring them when block.anchors. An
        axisymmetric system takes a ring-panel block (per radian, as its own integrals). Not beside an infinite-element
        layer; at assembly every trace dof must be active (a solved element beside the exterior faces) and none split
        by an interface layer (ValueError / NotImplementedError there)."""
        axisymmetric = bool(getattr(self, 'axisymmetric', False))   # 3D systems have no such flag
        if block is not None and block.axisymmetric != axisymmetric:
            raise ValueError(f'{self.label()}: a {"ring-panel" if block.axisymmetric else "flat-panel"} exterior '
                             f'block on {"an axisymmetric" if axisymmetric else "a planar / 3D"} system')
        if block is not None:
            if self.stretch is not None:
                raise ValueError(f'{self.label()}: a BEM exterior and infinite elements are two open boundaries; keep '
                                 'one')
            ids = np.asarray(block.full_ids, dtype=np.int64)
            if ids.size and (ids.min() < 0 or ids.max() >= self.full.n_dofs):
                raise ValueError(f'{self.label()}: the exterior block has trace dofs outside 0 .. '
                                 f'{self.full.n_dofs - 1}')
        self.exterior = block
        self.operator_dirty = True

    def _exterior_term(self, kept, key, positions, n_dofs):
        """Kept CSR (n_dofs, n_dofs) of the exterior block with its trace dofs at `positions` (kept while key, the
        assembly numbering, and the block object repeat; a new coefficient is a new block)."""
        block = self.exterior
        split = self.interface_split
        if split is not None and np.isin(block.full_ids, split.origin).any():
            raise NotImplementedError(f'{self.label()}: an interface layer splits dofs on the BEM exterior boundary '
                                      '(keep films / contact layers off the exterior faces)')
        return kept.term('exterior', (key, block), lambda: block.csr(positions, n_dofs))

    def exterior_incident_load(self, field, offset) -> np.ndarray:
        """Full-numbering float64 load of an incident potential u_inc(x) = offset - field . x (the unknown's units,
        field (d,) the applied uniform field, x the mesh coordinates) on the BEM exterior (fem.bem_coupling header:
        the exterior carries the scattered u - u_inc): coefficient x (unit D u_inc on the trace dofs + the face flux
        int du_inc/dn v of every exterior face). The flux part is this system's own face load, so a medium of the
        exterior's coefficient reproduces u_inc exactly (a P2 trace's flux on split P1 hats would not). The caller
        checks u_inc against the image planes (bem_coupling.incident_plane_problems). ValueError without an exterior
        or for a field of another dimension."""
        block = self.exterior
        if block is None:
            raise ValueError(f'{self.label()}: an incident field needs a BEM exterior (set_exterior_block)')
        dimensions = self.mesh.points.shape[1]
        field = np.asarray(field, dtype=np.float64)
        if field.shape != (dimensions,) or not np.all(np.isfinite(field)) or not math.isfinite(float(offset)):
            raise ValueError(f'{self.label()}: the incident field must be {dimensions} finite components and a '
                             f'finite offset, got {field.tolist()!r}, {offset!r}')
        incident = float(offset) - self.full.dof_points()[block.full_ids] @ field
        load = np.zeros(self.full.n_dofs)
        load[block.full_ids] = block.unit @ incident
        for face in block.faces:
            normal_gradient = -float(field['xyz'.index(face[0])]) * (1.0 if face.endswith('hi') else -1.0)
            if normal_gradient != 0.0:
                load += self._outer_face_load(face, normal_gradient)
        load *= block.coefficient
        return load

    def _outer_face_load(self, face, value) -> np.ndarray:
        """Full-numbering int g phi_i over the window edges (2D) / faces (3D) of an outer face, g = value."""
        raise NotImplementedError

    def free_ids(self) -> np.ndarray:
        """Full-mesh ids of the free dofs of the last assembly (the reduced unknowns, in their order)."""
        if self._free is None:
            raise RuntimeError(f'{self.label()}: assemble first')
        return self._full_ids(self._free)

    def reduced_index(self, full_ids) -> np.ndarray:
        """Int64 row / column of the factorised operator holding each full-mesh dof of the last assembly (its class
        root's with periodic / electrode ties: an electrode's charge load and potential sit there); ValueError for a
        dof that is fixed or in no active element."""
        if self._free is None:
            raise RuntimeError(f'{self.label()}: assemble first')
        full_ids = np.asarray(full_ids, dtype=np.int64)
        free_full = self._full_ids(self._free)   # ascending: both numberings follow the mesh entities
        position = np.minimum(np.searchsorted(free_full, full_ids), max(free_full.size - 1, 0))
        if full_ids.size and (not free_full.size or not np.array_equal(free_full[position], full_ids)):
            raise ValueError(f'{self.label()}: reduced_index needs free dofs of the last assembly (some are fixed or '
                             'in no active element)')
        if self.reduction is None:
            return position.astype(np.int64)
        return self.reduction.column[position]

    def fixed_ids(self) -> np.ndarray:
        """Ascending full-mesh ids of the fixed dofs of the last assembly (Dirichlet, held, fixed or propagated through
        a tie class)."""
        if self._fixed is None:
            raise RuntimeError(f'{self.label()}: assemble first')
        return self._full_ids(self._fixed)

    def class_reaction(self, column) -> float:
        """Signed sum of (A u - b)_i of the last solve over the free dofs of one reduced column (a tie class: an
        electrode with its periodic images, s_i = +-1 relative to the class root; without ties the one free dof at
        that position): its net balance, ~0 at a solve (the linear solver's tolerance). With a load b_m on member m
        (sign s_m), s_m x this + b_m is the flux the class sends into the domain [c u per m; per radian on (r, z)]. Row
        gathers of the class only (no full product)."""
        if self._load is None:
            raise RuntimeError(f'{self.label()}: solve first')
        column = int(column)
        if self.reduction is None:
            picked, signs = np.array([column], dtype=np.int64), np.ones(1)
        else:
            picked = np.flatnonzero(self.reduction.column == column)
            signs = self.reduction.sign[picked]
        if not picked.size or picked.max() >= self._free.size:
            raise ValueError(f'{self.label()}: class_reaction: no free dof in reduced column {column}')
        members = self._free[picked]
        rows = self._matrix[members]
        weights = np.repeat(signs, np.diff(rows.indptr)) * rows.data
        return float(weights @ self.values[self._full_ids(rows.indices)] - signs @ self._load[members])

    # an owner's own iteration on the last assembly (heat with latent heat), in free_ids order, unreduced (no ties)
    def keep_load(self, load) -> None:
        """Take an assembled_load as the one of the last solve (reduced_residual, reactions)."""
        self._load = load

    def free_rows(self, positions) -> np.ndarray:
        """Rows of an assembled_load of free dofs given by their position among them."""
        return self._free[positions]

    def reduced_residual(self, free_values) -> np.ndarray:
        """Residual (reduced A) u + lift - load of the kept load at these free values (the fixed ones are those of the
        lift)."""
        if self._load is None:
            raise RuntimeError(f'{self.label()}: solve or keep a load first')
        return self._reduced @ free_values + self._lift - self._load[self._free]

    def reduced_row_sums(self) -> np.ndarray:
        """sum_j |A_ij| of the reduced operator."""
        rows = np.repeat(np.arange(self._free.size), np.diff(self._reduced.indptr))
        return np.bincount(rows, weights=np.abs(self._reduced.data), minlength=self._free.size)

    def stored_change(self, free_change) -> np.ndarray:
        """C/dt d of a change d of the free values, on the free rows."""
        change = np.zeros(self._matrix.shape[0])
        change[self._free] = free_change
        stored = self._capacity_matrix @ change
        if self._capacity_diagonal is not None:
            stored += self._capacity_diagonal * change
        return stored[self._free]

    def solve_change(self, residual, diagonal) -> np.ndarray:
        """The change d with (reduced A + diag(diagonal)) d = - residual (host float64); factorised only where the
        diagonal differs from that of the kept factor. `values` stay: the owner ends with set_free_values."""
        if self.reduction is not None:
            raise NotImplementedError(f'{self.label()}: solve_change takes no periodic or electrode ties')
        kept = self._factor_diagonal
        if not (np.array_equal(kept, diagonal) if kept is not None else not diagonal.any()):
            self._factorize(diagonal)
        rhs = array_module(self.backend).asarray(-residual, dtype=self._solve_dtype())
        self._solution[...] = 0.0
        self.linear_solver.solve(rhs, self._solution, 'rhs')
        change = np.array(to_host(self._solution), dtype=np.float64)
        self._solution_stale = True
        return change

    def set_free_values(self, free_values) -> None:
        """Write the free dofs (free_ids order; a caller's own iterate in place of the last solution) and extend them
        into the PML ring / shell as a solve does."""
        self.values[self._full_ids(self._free)] = free_values
        self._extend_padding()

    def solve_state(self) -> dict:
        """What solves and value-only condition changes (a Dirichlet / held value, a Robin external: the refresh of
        the constant terms) replace on the last assembly: values (copied), load, lift, static load and dof owners
        (reassigned, kept by reference), the stale mark, the iterative start (copied), n_solves and the linear solver's
        last-solve record. restore_solve_state puts them back exactly, for a caller solving other values on the kept
        factor in between (potential terminal_matrix's difference columns). RuntimeError before a solve or while the
        operator is dirty."""
        if self.operator_dirty or self._load is None:
            raise RuntimeError(f'{self.label()}: solve_state needs a solve on the current assembly')
        return {'values': self.values.copy(), 'load': self._load, 'lift': self._lift,
                'static_load': self._static_load, 'owner': self._dof_owner, 'stale': self._constants_stale,
                'solution': None if self._solution is None else self._solution.copy(), 'n_solves': self.n_solves,
                'record': solve_record(self.linear_solver), 'start': self._solution}

    def restore_solve_state(self, state) -> None:
        """Write a solve_state back (once). RuntimeError (nothing written) when the operator was re-assembled since
        (dirty, or a new factorisation: _factorize allocates a new iterative start): the state belongs to an older
        one."""
        if self.operator_dirty or self._solution is not state['start']:
            raise RuntimeError(f'{self.label()}: the operator was re-assembled since solve_state; the last solve '
                               'cannot be restored on it')
        self.values[...] = state['values']
        self._load, self._lift, self._static_load = state['load'], state['lift'], state['static_load']
        self._dof_owner, self._constants_stale = state['owner'], state['stale']
        if state['solution'] is not None:
            self._solution[...] = state['solution']
        self.n_solves = state['n_solves']
        restore_solve_record(self.linear_solver, state['record'])

    def _extend_padding(self) -> None:
        """PML ring (triangles) / shell (tetrahedra) dofs from the window field."""
        raise NotImplementedError

    # ---- factor and solve ----
    def set_unsymmetric(self, unsymmetric) -> None:
        """Declare the next assemblies' coefficient tensor unsymmetric (a Hall conductivity) or symmetric again:
        general LU factors instead of Cholesky / LDL^T. ValueError with an iterative linear solver (conjugate
        gradients and its multigrid need a symmetric operator)."""
        from ..solvers.diffusion_direct import DiffusionDirectSolver
        if isinstance(self.linear_solver, DiffusionDirectSolver):
            self.linear_solver.unsymmetric = bool(unsymmetric)
        elif unsymmetric:
            raise ValueError(f'{self.label()}: the operator is not symmetric (a Hall conductivity), which '
                             f'{type(self.linear_solver).__name__} cannot solve: use a sparse_direct linear solver '
                             '(the Automatic of triangles and tetrahedra)')

    def _check_anchors(self, reduced, anchored_rows) -> None:
        """ValueError when a connected region of free dofs has no anchor (no anchored_rows row and all its reduced row
        sums ~0: u + const solves it too)."""
        regions = self._split.regions(reduced) if self.reduction is None else None   # P^T K P: its own pattern
        floating = floating_region_count(reduced, anchored_rows, regions=regions)
        if floating:
            raise ValueError(f'{self.label()}: {floating} connected region(s) of the {self.unknown_name} touch no '
                             f'{self.anchor_text}, so the system is singular. {self.remedy_text}')

    def _solve_dtype(self):
        return np.float32 if getattr(self.linear_solver, 'precision', 'double') == 'single' else np.float64

    def expect_order(self, runtime) -> None:
        """The counted elimination order (fem.dissection) of the reduced operator for a runtime's SuperLU."""
        rows = solved_rows(self.full.n_dofs, self._full_ids(self._free), self.reduction)
        expect_order(runtime, self.full, rows, elements=self.solved_elements)

    def _factorize(self, diagonal=None) -> None:
        """Factorise (bind) the reduced operator, with `diagonal` added to its diagonal (solve_change), on the run
        backend; the free values seed the iterative solution."""
        self._solution = None
        self._factor_diagonal = diagonal
        self._solution_stale = False
        if not self._free.size:
            return
        dtype = self._solve_dtype()
        # the previous run-backend operator goes before the new copy (duck-typed: a PCGSolver or a wrapper of one)
        release = getattr(self.linear_solver, 'release_operator', None)
        if release is not None:
            release()
        # gpu: one device copy (no host cast copy of a float64 operator first); cpu: an owned copy for the solver
        reduced = self._reduced
        if diagonal is not None:
            reduced = reduced.copy()
            reduced.setdiag(reduced.diagonal() + diagonal)
        operator = sparse_module(self.backend).csr_matrix(
            reduced.astype(dtype, copy=self.backend != 'gpu' and reduced is self._reduced))
        del reduced
        self.expect_order(self.linear_solver)
        self.linear_solver.factorize(operator)
        start = self.values[self._full_ids(self._free)]
        if self.reduction is not None:
            start = self.reduction.masters(start)
        self._solution = array_module(self.backend).asarray(start, dtype=dtype)

    def _solve_reduced(self, load) -> None:
        """Keep the load (reactions) and solve the reduced operator for the free values of it (minus the lift)."""
        self._load = load
        if self._factor_diagonal is not None or self._solution_stale:   # an owner's solve_change came before
            self._factorize()
        if self._free.size:
            rhs = load[self._free] - self._lift
            if self.reduction is not None:
                rhs = self.reduction.restrict(rhs)
            rhs = array_module(self.backend).asarray(rhs, dtype=self._solve_dtype())
            # pcg stop reference (PHY-1): a transient step's rhs is dominated by C/dt u_old, so stop against the
            # step's initial residual (x0 = the previous step) instead of ||b||
            reference = 'initial_residual' if self._capacity_matrix is not None else 'rhs'
            self.linear_solver.solve(rhs, self._solution, reference)
            solution = np.asarray(to_host(self._solution), dtype=np.float64)
            if self.reduction is not None:
                solution = self.reduction.prolong(solution)
            self.values[self._full_ids(self._free)] = solution


class FEMDiffusionSystem(FEMDiffusionSystemCommon):
    """Lagrange system of one scalar unknown on a TriangleMesh. The owner sets conditions and sources, calls assemble(
    tensor, capacity_over_dt) while operator_dirty, then solve(source density); `values` = u in the full-mesh numbering
    (nodes, then n_points + edge for P2): dofs of no active element keep their last value, the PML layer ring gets the
    window field at the clamped position. Integrals, reactions and fluxes of an axisymmetric solve are per radian."""

    def __init__(self, mesh, order=2, linear_solver=None, *, backend='cpu', axisymmetric=False,
                 label=lambda: 'fem diffusion', unknown_name='unknown',
                 anchor_text='Dirichlet or Robin edge, held region or volumetric loss', remedy_text='',
                 require_anchors=True):
        super().__init__(mesh, order, linear_solver, backend, label, unknown_name, anchor_text, remedy_text,
                         require_anchors)
        self.geometry_order = 1 if self.order == 1 else 2   # D6: isoparametric P2 on curved elements
        self.axisymmetric = bool(axisymmetric)
        self.full = lagrange_dofs(mesh, self.order, geometry_order=self.geometry_order)   # state / display numbering
        self.element_map = lagrange_dofs(mesh, 0, geometry_order=self.geometry_order)     # P0 fields
        self.values = np.zeros(self.full.n_dofs)
        self.geometry = mesh        # mesh view the assembly integrates on (set_geometry: a moving mesh's DeformedMesh)
        self._geometry_full = None  # all-element Lagrange map on a moved view (row_sum_masses), per view
        self.window_elements = mesh.pml_faces == 0
        self.face_conditions = {face: (EdgeCondition(), 0) for face in FACES}   # face -> (condition, sequence)
        self.edge_conditions = []   # [edges, EdgeCondition, sequence] of object outlines
        self.point_sources = {}     # node -> power (whole ring when axisymmetric)
        self.fixed_dofs = []        # [full ids, values (per dof), sequence] of add_fixed_dofs (anchors, potentials)
        self._periodic_pairs = []   # (destination, source, sign) full ids of add_periodic_pairs
        self._active_periodic = None   # (DofMap, full classes, their restriction to it) of the last assembly
        self._layer_nodes = None    # mesh nodes inside an infinite-element layer (no point source there)
        self.dofs = None            # DofMap of the active elements (last assembly)
        self.solved_elements = None   # bool per element of the last assembly: dofs without its shell carriers
        self._face_edges = {}
        self._ring = None

    def _full_ids(self, ids) -> np.ndarray:
        return self.dofs.global_ids[ids]

    def _window_side(self, face) -> np.ndarray:
        return self.face_edges(face)

    def _outer_face_load(self, face, value) -> np.ndarray:
        return assemble_edge_load(self.full, self.face_edges(face), value, axisymmetric=self.axisymmetric)

    def _apply_split(self, split) -> None:
        from .interface_layers import split_dof_map
        self.full = split_dof_map(lagrange_dofs(self.mesh, self.order, geometry_order=self.geometry_order), split)
        self._dof_map_cache = self._geometry_full = self._ring = self._active_periodic = None
        self._terms = KeptTerms()
        if self.point_sources:
            self._refuse_split_nodes(list(self.point_sources))

    def _refuse_split_nodes(self, nodes) -> None:
        """NotImplementedError for a point source on a node an interface layer splits (which side would take it)."""
        split = self.interface_split
        if split is not None and np.isin(np.asarray(nodes, dtype=np.int64), split.origin).any():
            raise NotImplementedError(f'{self.label()}: a point source on an interface layer node is not supported')

    def set_geometry(self, view) -> None:
        """Mesh view the next assembly integrates on: `mesh` itself or a fem.coefficient_pde.DeformedMesh of it (a
        moving mesh). The assembly dof maps (with their cached integrals) and the kept terms are rebuilt on it; `full`
        / `element_map` (state and display numbering), the face edges and the PML ring stay on the reference mesh.
        A new deformation is a new view (a view is never mutated)."""
        if view is self.geometry:
            return
        if view is not self.mesh and getattr(view, 'base', None) is not self.mesh:
            raise ValueError(f'{self.label()}: set_geometry needs this mesh or a DeformedMesh of it')
        self.geometry = view
        self._dof_map_cache = None
        self._geometry_full = None
        self._terms = KeptTerms()
        self.operator_dirty = True

    # ---- conditions and sources ----
    def add_edge_condition(self, edges, condition) -> int:
        """Condition on mesh edges (object outlines); returns its handle for set_edge_condition."""
        self.edge_conditions.append([np.unique(np.asarray(edges, dtype=np.int64)), condition, self._next_sequence()])
        if condition.kind != 'neumann':
            self.operator_dirty = True
        return len(self.edge_conditions) - 1

    def set_edge_condition(self, handle, condition) -> None:
        """Replace the condition of an add_edge_condition handle (a value-only change keeps the factor)."""
        entry = self.edge_conditions[handle]
        self._note_change(entry[1], condition)
        entry[1] = condition

    def set_element_values(self, element_mask, value) -> None:
        """Write u = value on every dof of the masked elements (initial / held values)."""
        ids = np.unique(self.full.element_dofs[np.asarray(element_mask, dtype=bool)])
        self.values[ids] = value

    def add_fixed_dofs(self, dof_ids, values) -> int:
        """Fix u = values (a number or one per dof) on explicit full-mesh dofs (an anchor, a boundary potential, the
        outer surface of an infinite-element layer); returns its handle for set_fixed_dofs. Dofs of no active element
        are skipped at assembly."""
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

    def add_periodic_pairs(self, destination, source, sign) -> None:
        """Tie full-mesh dofs u_destination = sign u_source (+1 periodic or an equipotential electrode:
        periodic_constraints.electrode_pairs, -1 antiperiodic; fem.periodic_constraints). The classes are built on the
        full numbering and restricted to the active dofs per assembly (a member of no active element drops out, the
        class stays tied through it); the free dofs solve on their class roots (P^T K P, pattern-stable), fixed values
        propagate through the classes (a fixed member fixes its class; disagreeing fixed members raise)."""
        destination = np.asarray(destination, dtype=np.int64).reshape(-1)
        self._periodic_pairs.append((destination, np.asarray(source, dtype=np.int64).reshape(-1),
                                     np.broadcast_to(np.asarray(sign, dtype=np.float64), destination.shape)))
        self._active_periodic = None
        self._rebuild_periodic()

    def _periodic_on(self, dofs):
        """The periodic classes restricted to an active dof map (None without ties), kept while map and pairs
        repeat."""
        if self.periodic is None:
            return None
        kept = self._active_periodic
        if kept is None or kept[0] is not dofs or kept[1] is not self.periodic:
            restricted = self.periodic.restricted(dofs.global_ids)
            kept = self._active_periodic = (dofs, self.periodic, restricted if restricted.tied.size else None)
        return kept[2]

    def set_loss(self, element_mask, coefficient, external) -> None:
        """Replace every volumetric loss by a (u - external) on the masked elements (for a physics owning the whole
        loss term: potential's electrolytes)."""
        self.loss_coefficient = np.zeros(self.mesh.n_elements)
        self.loss_drive = np.zeros(self.mesh.n_elements)
        self.add_loss(element_mask, coefficient, external)

    def add_point_source(self, node, power) -> None:
        """Add a point (2D: line; axisymmetric: ring of total) source of `power` at a mesh node."""
        node = int(node)
        if not 0 <= node < self.mesh.n_points:
            raise ValueError(f'{self.label()}: node {node} is not a mesh node')
        self._refuse_split_nodes([node])
        self.point_sources[node] = self.point_sources.get(node, 0.0) + float(power)

    def row_sum_masses(self, density, elements) -> np.ndarray:
        """As the base; integrated on the current geometry (a moving mesh's view: a Lagrange map of all elements on
        it, cached per view, scattered to the reference `full` numbering by mesh entity)."""
        density = np.where(np.asarray(elements, dtype=bool), np.asarray(density, dtype=np.float64), 0.0)
        if self.geometry is self.mesh:
            return assemble_load(self.full, density, axisymmetric=self.axisymmetric)
        if self._geometry_full is None:
            from .interface_layers import split_dof_map
            self._geometry_full = split_dof_map(lagrange_dofs(self.geometry, self.order,
                                                              geometry_order=self.geometry_order),
                                                self.interface_split)
        view_full = self._geometry_full
        result = np.zeros(self.full.n_dofs)
        result[np.searchsorted(self.full.global_ids, view_full.global_ids)] = assemble_load(
            view_full, density, axisymmetric=self.axisymmetric)
        return result

    def face_edges(self, face) -> np.ndarray:
        """Int64 mesh edges on the window edge of an outer face (the inner side of a PML ring when ringed)."""
        cached = self._face_edges.get(face)
        if cached is None:
            cached = self._face_edges[face] = window_face_edges(self.mesh, face)
        return cached

    def _conditions(self):
        return self._all_edge_conditions()

    def _point_powers(self) -> list:
        return list(self.point_sources.values())

    def _all_edge_conditions(self):
        """(edges, condition, sequence) of the outer faces, then the outlines."""
        for face, (condition, sequence) in self.face_conditions.items():
            yield self.face_edges(face), condition, sequence
        for edges, condition, sequence in self.edge_conditions:
            yield edges, condition, sequence

    # ---- assembly ----
    def assemble(self, tensor, capacity_over_dt=None, lumped=None) -> None:
        """Assemble on the window elements that conduct (tensor (n_elements, 2, 2) of C), lose or (capacity_over_dt
        per element, transient) store; lumped (bool per element): a diagonal capacity (_capacity_split, linear
        elements); eliminate the fixed dofs, check every free region's anchor, factorise."""
        mesh = self.mesh
        tensor = np.asarray(tensor, dtype=np.float64)
        if tensor.shape != (mesh.n_elements, 2, 2):
            raise ValueError(f'{self.label()}: coefficient tensor has shape {tensor.shape}, expected '
                             f'({mesh.n_elements}, 2, 2)')
        active = (tensor[:, 0, 0] > 0.0) | (tensor[:, 1, 1] > 0.0) | (self.loss_coefficient > 0.0)
        if capacity_over_dt is not None:
            capacity_over_dt = np.broadcast_to(np.asarray(capacity_over_dt, dtype=np.float64), (mesh.n_elements,))
            active |= capacity_over_dt > 0.0
        active &= self.window_elements
        solved = active
        carriers = self._shell_carriers(solved)   # shells over unsolved elements: their carriers join the map
        if carriers is not None:
            active = solved | carriers
        if not active.any():
            raise ValueError(f'{self.label()}: no window element conducts, loses or stores (all coefficients 0)')
        dofs = self._active_dof_map(active)
        axisymmetric = self.axisymmetric
        kept = self._terms
        stretch = self.stretch
        coefficient = tensor
        if stretch is not None:   # infinite-element layer: det F F^-1 C F^-T (x r' / r) at its rule points
            self._check_layer_terms(capacity_over_dt)
            coefficient = SplitCoefficient(tensor, stretch.stiffness_coefficient(tensor, axisymmetric), stretch.layer,
                                           degree=stretch.quadrature_degree(stiffness_degree(dofs, axisymmetric)))
        # terms whose inputs repeat (k in a radiation / sigma(T) loop) are kept, not re-assembled
        terms = [kept.term('stiffness', (dofs, tensor, stretch),
                           lambda: assemble_stiffness(dofs, coefficient, axisymmetric=axisymmetric))]
        conducting = solved & (tensor != 0.0).any(axis=(1, 2))
        self._idle = self._find_idle(dofs, conducting, solved, self._periodic_on(dofs), lambda elements: tuple(
            values[dofs.element_position[elements]]
            for values in element_basis_integrals(dofs, self.order + 2 + int(axisymmetric), axisymmetric)))
        self._find_step_edges(conducting)
        storing = solved & (self.loss_coefficient > 0.0)
        terms.extend(self._loss_terms(kept, dofs, dofs.n_dofs,
                                      lambda loss: assemble_mass(dofs, loss, axisymmetric=axisymmetric)))
        self._capacity_matrix = self._capacity_diagonal = None
        if capacity_over_dt is not None:
            consistent, local = self._capacity_split(capacity_over_dt, lumped, active, dofs)
            self._capacity_matrix = kept.term('capacity', (dofs, consistent), lambda: assemble_mass(
                dofs, consistent, axisymmetric=axisymmetric))
            terms.append(self._capacity_matrix)
            storing |= solved & (capacity_over_dt > 0.0)
            if local is not None:
                self._capacity_diagonal = local
                terms.append(kept.term('lumped capacity', (dofs, local), lambda: diagonal_csr(local)))
        anchored_dofs = self._storing_dofs(dofs, storing)   # anchors by topology (floating_region_count)
        inside = dofs.element_position >= 0
        for index, (edges, condition, _) in enumerate(self._all_edge_conditions()):
            if len(edges) and robin_assembled(condition):
                self._refuse_interface_facets(edges, 'a Robin condition')
                terms.append(kept.term(f'robin {index}', (dofs, edges, condition.h), lambda: assemble_edge_mass(
                    dofs, edges, condition.h, axisymmetric=axisymmetric)))
                anchoring = robin_anchoring(edges, condition)
                first, second = side_members(mesh.edge_elements[anchoring], inside)
                anchored_dofs[dofs.edge_dofs(anchoring[first | second])] = True
        if self.exterior is not None:   # FEM-BEM exterior: a dense block on its trace dofs (fem.bem_coupling)
            ids = self.exterior.full_ids
            position = np.minimum(np.searchsorted(dofs.global_ids, ids), dofs.n_dofs - 1)
            if not np.array_equal(dofs.global_ids[position], ids):
                raise ValueError(f'{self.label()}: {int(np.sum(dofs.global_ids[position] != ids)):,} dofs of the BEM '
                                 'exterior boundary lie in no solved element: the elements beside the exterior faces '
                                 'must conduct / hold the field')
            terms.append(self._exterior_term(kept, dofs, position, dofs.n_dofs))
            if self.exterior.anchors:
                anchored_dofs[position] = True
        if self.extra_operator is not None:   # zero row sums assumed: it anchors nothing
            terms.append(self.extra_operator(dofs.elements, dofs.element_dofs, dofs.n_dofs, tensor))
        terms.extend(self._interface_terms(kept, dofs, dofs, None, axisymmetric))   # zero row sums: no anchor
        terms.extend(self._shell_terms(kept, dofs, solved, axisymmetric))         # zero row sums: no anchor
        kept.drop_unused()
        self.carriers = carriers
        self._orphans = None
        if carriers is not None:   # carrier dofs no solved element or shell trace uses: no row of their own
            used = np.zeros(dofs.n_dofs, dtype=bool)
            used[dofs.element_dofs[dofs.element_position[solved]].ravel()] = True
            used[self._shell_dofs()] = True
            self._orphans = ~used
        matrix = self._sum.sum(terms)   # pattern_sum: one pattern whatever the coefficients (cuDSS plan reuse)
        fixed_value, _ = self._fixed_values(dofs)   # propagated through the periodic classes
        fixed = np.flatnonzero(~np.isnan(fixed_value))
        free = np.flatnonzero(np.isnan(fixed_value))
        reduced, coupling = self._split.split(matrix, free, fixed)   # value gathers while pattern and dofs repeat
        periodic = self._periodic_on(dofs)
        anchored_dofs[self._film_anchors(dofs, ~np.isnan(fixed_value), periodic)] = True
        anchored_rows = anchored_dofs[free]
        self.reduction = None if periodic is None else periodic.reduction(free)
        if self.reduction is not None:   # periodic / sector / electrode ties: the class roots, P^T K P (kept slot map)
            reduced = self.reduction.reduce(reduced)
            anchored_rows = self.reduction.any_rows(anchored_rows)
        if self.require_anchors:
            self._check_anchors(reduced, anchored_rows)
        self.dofs, self._matrix, self._reduced = dofs, matrix, reduced
        self.solved_elements = solved
        self._free, self._fixed = free, fixed
        self._coupling = coupling
        self._refresh_constant_terms()
        self._factorize()
        self.operator_dirty = False

    def _check_layer_terms(self, capacity_over_dt) -> None:
        """NotImplementedError when a term the infinite-element map does not stretch reaches its layer: a loss or
        capacity there, an extra operator (any), a moved layer node (a moving mesh)."""
        layer = self.stretch.layer
        if (self.loss_coefficient[layer] > 0.0).any() or (capacity_over_dt is not None
                                                          and (capacity_over_dt[layer] > 0.0).any()):
            raise NotImplementedError(f'{self.label()}: infinite elements carry the stiffness only (no volumetric loss '
                                      'or capacity in the layer)')
        if self.extra_operator is not None:
            raise NotImplementedError(f'{self.label()}: an extra operator term (convection) is not mapped onto '
                                      'infinite elements')
        nodes = np.unique(self.mesh.triangles[layer])
        if self.geometry is not self.mesh and not np.array_equal(self.geometry.points[nodes], self.mesh.points[nodes]):
            raise NotImplementedError(f'{self.label()}: the infinite-element layer cannot move (a moving mesh must '
                                      'keep its nodes fixed)')
        self._layer_nodes = np.setdiff1d(nodes, self.mesh.triangles[~layer])   # nodes inside the layer

    def _active_dof_map(self, active):
        """DofMap of the active elements: the last one while the active set repeats (its cached element integrals and
        edge rules stay warm), else a new lagrange_dofs map."""
        cached = self._dof_map_cache
        if cached is not None and np.array_equal(cached[0], active):
            return cached[1]
        dofs = lagrange_dofs(self.geometry, self.order, active, geometry_order=self.geometry_order)
        if self.interface_split is not None:   # the copies of the interface layers (fem.interface_layers)
            from .interface_layers import split_dof_map
            dofs = split_dof_map(dofs, self.interface_split)
        self._dof_map_cache = (active.copy(), dofs)
        return dofs

    def _fixed_values(self, dofs) -> tuple:
        """(value per active dof, NaN when free; sequence of the condition holding it, 0 when free) of the Dirichlet
        edges, held regions and fixed dofs; later sequences win shared dofs; then propagated through the periodic
        classes (a class with a fixed member is fixed as a whole: owner one past the last sequence)."""
        constraints = []   # (sequence, dof indices, value)
        periodic = self._periodic_on(dofs)
        orphans = self._orphans
        if orphans is not None:   # shell carriers' other dofs: held at their values (first: every condition wins)
            if periodic is not None:   # a tied one stays free: its class carries it
                orphans = orphans.copy()
                orphans[periodic.tied] = False
            indices = np.flatnonzero(orphans)
            constraints.append((0, indices, self.values[dofs.global_ids[indices]]))
        for edges, condition, sequence in self._all_edge_conditions():
            if len(edges) and condition.kind == 'dirichlet':
                constraints.append((sequence, dofs.edge_dofs(edges), condition.value))
        for mask, value, sequence in self.held:
            constraints.append((sequence, self._held_dofs(dofs, mask), value))
        if self.fixed_dofs:
            ids = dofs.global_ids
            for full_ids, values, sequence in self.fixed_dofs:   # full ids -> active dofs (others skipped)
                position = np.minimum(np.searchsorted(ids, full_ids), ids.size - 1)
                hit = ids[position] == full_ids
                constraints.append((sequence, position[hit], values[hit]))
        fixed_value = np.full(dofs.n_dofs, np.nan)
        owner = np.zeros(dofs.n_dofs, dtype=np.int64)
        for sequence, indices, value in sorted(constraints, key=lambda entry: entry[0]):
            fixed_value[indices] = value
            owner[indices] = sequence
        if periodic is not None:
            propagated = periodic.propagate(fixed_value)
            owner[np.isnan(fixed_value) & ~np.isnan(propagated)] = self._sequence + 1
            fixed_value = propagated
        return fixed_value, owner

    def _refresh_constant_terms(self) -> None:
        """Loss / Robin drives, fixed values, their owners and the lift of the current conditions on the last
        assembly (the fixed dof set and the matrix unchanged)."""
        dofs, axisymmetric = self.dofs, self.axisymmetric
        static_load = np.zeros(dofs.n_dofs)
        if self.loss_coefficient.any():
            static_load += assemble_load(dofs, self._conducting_share(self.loss_drive), axisymmetric=axisymmetric)
            if self._idle is not None:
                static_load += self._idle.sums(self.loss_drive, dofs.n_dofs)
        for edges, condition, _ in self._all_edge_conditions():
            if len(edges) and robin_assembled(condition):
                static_load += assemble_edge_load(dofs, edges, condition.h * condition.external,
                                                  axisymmetric=axisymmetric)
        fixed_value, self._dof_owner = self._fixed_values(dofs)
        fixed = self._fixed
        self._lift = (self._coupling @ fixed_value[fixed]) if fixed.size else np.zeros(self._free.size)
        self.values[dofs.global_ids[fixed]] = fixed_value[fixed]
        self._static_load = static_load
        self._constants_stale = False

    # ---- solve ----
    def solve(self, source_density=None, extra_load=None) -> None:
        """Solve the last assembly for assembled_load(source_density, extra_load); writes `values` and extends them
        into the PML ring."""
        self._solve_reduced(self.assembled_load(source_density, extra_load))
        self._level_step()
        self._extend_into_ring()
        self.n_solves += 1

    def assembled_load(self, source_density=None, extra_load=None) -> np.ndarray:
        """Load of the last assembly (its dof numbering): the P0 source density f per element (None: none) and an
        assembled full-numbering extra_load (None: none) on top of the edge, loss and point terms (transient: + C/dt u
        of the current values, the lumped diagonal too)."""
        if self.operator_dirty or self.dofs is None:
            raise RuntimeError(f'{self.label()}: assemble before solve')
        if self._constants_stale:
            self._refresh_constant_terms()
        dofs = self.dofs
        axisymmetric = self.axisymmetric
        load = self._static_load.copy()
        if extra_load is not None:
            load += np.asarray(extra_load, dtype=np.float64)[dofs.global_ids]
        if source_density is not None:
            density = np.asarray(source_density, dtype=np.float64)
            if self.stretch is not None and density[self.stretch.layer].any():
                raise NotImplementedError(f'{self.label()}: a volume source inside the infinite-element layer is not '
                                          'mapped (keep sources in the modelled region)')
            if density.any():
                load += assemble_load(dofs, self._conducting_share(density), axisymmetric=axisymmetric)
                if self._idle is not None:
                    load += self._idle.sums(density, dofs.n_dofs)
        for edges, condition, _ in self._all_edge_conditions():
            if condition.kind == 'neumann' and condition.value != 0.0 and len(edges):
                self._refuse_interface_facets(edges, 'a boundary flux')
                load += assemble_edge_load(dofs, edges, condition.value, axisymmetric=axisymmetric)
        if self.stretch is not None and self.point_sources and np.isin(list(self.point_sources),
                                                                       self._layer_nodes).any():
            raise NotImplementedError(f'{self.label()}: a point source inside the infinite-element layer is not mapped')
        for node, power in self.point_sources.items():
            load[dofs.node_dofs([node])] += power / (RING_ANGLE if axisymmetric else 1.0)
        if self._capacity_matrix is not None:
            load += self._capacity_matrix @ self.values[dofs.global_ids]
        if self._capacity_diagonal is not None:
            load += self._capacity_diagonal * self.values[dofs.global_ids]
        return load

    def _extend_into_ring(self) -> None:
        """PML ring dofs = the field at their position clamped into the window (the tensor edge extension)."""
        if self._ring is None:
            self._ring = ring_dof_locations(self.full)
        ids, location = self._ring
        if ids.size:
            self.values[ids] = evaluate(self.full, self.values, location=location)

    def _extend_padding(self) -> None:
        self._extend_into_ring()

    # ---- reactions, fluxes, post-processing ----
    def reaction(self, dof_indices) -> float:
        """Sum of (A u - b) of the last solve over active dofs: the flux leaving those fixed dofs into the domain [c u
        per m; axisymmetric per radian]; sources on them are subtracted."""
        u = self.values[self.dofs.global_ids]
        residual = self._matrix @ u - self._load
        return float(residual[np.asarray(dof_indices, dtype=np.int64)].sum())

    def face_flux(self, face) -> float:
        """inward_flux of an outer face; a Dirichlet face counts only the dofs its condition holds (a corner dof belongs
        to the later condition), so the reactions of all faces add up without double counting."""
        condition, sequence = self.face_conditions[face]
        edges = self.face_edges(face)
        if condition.kind != 'dirichlet' or not len(edges):
            return self.inward_flux(edges, condition)
        face_dofs = self.dofs.edge_dofs(edges)
        return self.reaction(face_dofs[self._dof_owner[face_dofs] == sequence])

    def region_dofs(self, element_mask) -> np.ndarray:
        """Active dofs of the masked elements (of an interface layer's doubled dofs the side they hold:
        _held_dofs)."""
        return self._held_dofs(self.dofs, np.asarray(element_mask, dtype=bool))

    def _held_dofs(self, dofs, mask) -> np.ndarray:
        """Dofs of an assembly map on the edges of the masked elements; of a split entity only the sides the masked
        map elements use (fem.interface_layers.held_side_dofs)."""
        if self.interface_split is not None and self.interface_split.electrode_sides is not None:
            from .interface_layers import held_region_dofs
            return held_region_dofs(dofs, mask)
        ids = dofs.edge_dofs(self.mesh.element_edges[mask].ravel())
        if dofs.copy_origin is None:
            return ids
        from .interface_layers import held_side_dofs
        positions = dofs.element_position[mask]
        return held_side_dofs(dofs, ids, dofs.element_dofs[positions[positions >= 0]].ravel())

    def inward_flux(self, edges, condition) -> float:
        """Flux entering the domain through mesh edges under `condition` (dirichlet: the reaction of their dofs)."""
        if not len(edges):
            return 0.0
        dofs, axisymmetric = self.dofs, self.axisymmetric
        if condition.kind == 'dirichlet':
            return self.reaction(dofs.edge_dofs(edges))
        if condition.kind == 'neumann':
            return condition.value * float(assemble_edge_load(dofs, edges, 1.0, axisymmetric=axisymmetric).sum())
        u = self.values[dofs.global_ids]
        drive = assemble_edge_load(dofs, edges, condition.h * condition.external, axisymmetric=axisymmetric).sum()
        return float(drive - (assemble_edge_mass(dofs, edges, condition.h, axisymmetric=axisymmetric) @ u).sum())

    def centroid_values(self) -> np.ndarray:
        """Float64 u at every element's reference centroid (D12: the per-element state)."""
        basis = lagrange_basis(self.order, np.array([[1.0 / 3.0, 1.0 / 3.0]]))[0][0]
        return self.values[self.full.element_dofs] @ basis

    def element_integrals(self, tensor=None) -> dict:
        """Per mesh element (0 off the active ones) of the last solution: 'measure' (area; x r axisymmetric), 'value'
        (int u), 'gradient' (n, 2) (int grad u) and, with tensor, 'dissipation' (int grad u . C grad u)."""
        mesh, dofs = self.geometry, self.dofs
        count = mesh.n_elements
        result = {'measure': np.zeros(count), 'value': np.zeros(count), 'gradient': np.zeros((count, 2))}
        if tensor is not None:
            result['dissipation'] = np.zeros(count)
        if dofs is None:
            return result
        u = self.values[dofs.global_ids]
        base_degree = 2 * self.order + int(self.axisymmetric)
        if tensor is None:   # linear in u: cached per-element integrals (no geometry per call)
            # of the full map on the reference mesh; of the assembly map (built on the view) on a moved mesh
            source = self.full if self.geometry is self.mesh else dofs
            elements = dofs.elements
            local = u[dofs.element_dofs]
            positions = source.element_position[elements]
            measure, value_integrals = element_basis_integrals(source, base_degree, self.axisymmetric)
            gradient_integrals = element_gradient_integrals(source, base_degree, self.axisymmetric)
            result['measure'][elements] = measure[positions]
            result['value'][elements] = np.einsum('mn,mn->m', value_integrals[positions], local)
            result['gradient'][elements] = np.einsum('mnc,mn->mc', gradient_integrals[positions], local)
            return self._clear_carriers(result)
        for positions, rule in _element_groups(dofs, base_degree):   # straight / curved chunks (CURVED_DEGREE)
            elements = dofs.elements[positions]
            geometry = element_geometry(mesh, elements, rule.points, self.geometry_order)
            basis, gradients = _lagrange_at(dofs, geometry, rule)
            local = u[dofs.element_dofs[positions]]
            weights = _weights(geometry, rule, self.axisymmetric)
            point_gradients = np.einsum('mqnc,mn->mqc', gradients, local)
            result['measure'][elements] = weights.sum(axis=1)
            result['value'][elements] = np.einsum('qn,mn,mq->m', basis, local, weights)
            result['gradient'][elements] = np.einsum('mqc,mq->mc', point_gradients, weights)
            result['dissipation'][elements] = np.einsum('mqc,mcd,mqd,mq->m', point_gradients, tensor[elements],
                                                        point_gradients, weights)
        return self._clear_carriers(result)

    def gradient_load(self, vector, density=None) -> np.ndarray:
        """Full-numbering load (values.size) of int grad phi_i . g (+ int phi_i f) over the elements of the last
        assembly: g (n_elements, 2) and f (n_elements,) constant per element (x r axisymmetric, per radian); the
        weak divergence of a P0 flux, as solve(extra_load=) takes it. Exact for P0 g on straight elements (the
        cached element_gradient_integrals rule). g (n_elements, 3, 2) (density None): linear in each element, its values
        at the corners (corner_fields.flux_load)."""
        if self.dofs is None:
            raise RuntimeError(f'{self.label()}: assemble before gradient_load')
        if np.ndim(vector) == 3 and density is None:
            return self._corner_load(vector)
        dofs = self.dofs
        source = self.full if self.geometry is self.mesh else dofs
        elements = dofs.elements
        positions = source.element_position[elements]
        degree = 2 * self.order + int(self.axisymmetric)
        vector = np.asarray(vector, dtype=np.float64)
        if vector.shape != (self.mesh.n_elements, 2):
            raise ValueError(f'{self.label()}: gradient load of shape {vector.shape}, expected '
                             f'({self.mesh.n_elements}, 2)')
        gradients = element_gradient_integrals(source, degree, self.axisymmetric)[positions]
        local = np.einsum('mnc,mc->mn', gradients, vector[elements])
        if density is not None:
            _, basis = element_basis_integrals(source, degree, self.axisymmetric)
            local += basis[positions] * np.asarray(density, dtype=np.float64)[elements, None]
        result = np.zeros(self.values.size)
        result[dofs.global_ids] = scatter_local(dofs.n_dofs, dofs.element_dofs, local)
        return result

    def _solved_map(self) -> tuple:
        dofs = self.dofs
        elements = dofs.elements
        if self.carriers is not None:   # as _clear_carriers
            elements = elements[~self.carriers[elements]]
        return dofs, self.values[dofs.global_ids], elements, dofs.global_ids

    def _clear_carriers(self, result) -> dict:
        """Shell carriers (no conduction of their own, held dofs off the shell) read value and gradient 0, as unsolved
        elements; their measure stays (a shell's surface loss is put into them)."""
        if self.carriers is not None:
            result['value'][self.carriers] = 0.0
            result['gradient'][self.carriers] = 0.0
        return result


def _check_interface_coefficient(coefficient, label, what='an interface layer') -> None:
    """ValueError for a complex or negative interface / shell coefficient (a callable is checked at assembly)."""
    if callable(coefficient):
        return
    value = np.asarray(coefficient)
    if np.iscomplexobj(value) or not (np.isfinite(value).all() and (value >= 0.0).all()):
        raise ValueError(f'{label()}: {what} coefficient h must be real, finite and >= 0')


def _facet_elements(mesh) -> np.ndarray:
    return mesh.face_elements if mesh.points.shape[1] == 3 else mesh.edge_elements


def no_conduction_axis(tensor) -> np.ndarray:
    """Bool (n_elements,): a symmetric coefficient tensor (n_elements, d, d) that is singular but not 0."""
    diagonal = np.einsum('mii->m', tensor) / tensor.shape[1]
    if tensor.shape[1] == 2:
        determinant = tensor[:, 0, 0] * tensor[:, 1, 1] - tensor[:, 0, 1] * tensor[:, 1, 0]
    else:
        determinant = np.einsum('mc,mc->m', tensor[:, 0], np.cross(tensor[:, 1], tensor[:, 2]))
    return (diagonal > 0.0) & (determinant <= 1e-12 * diagonal ** tensor.shape[1])


def diagonal_csr(values):
    """Canonical scipy CSR diag(values) keeping every entry, explicit zeros too (a fixed pattern for SlotSum)."""
    from scipy.sparse import csr_matrix
    values = np.asarray(values, dtype=np.float64)
    count = values.size
    return csr_matrix((values.copy(), np.arange(count, dtype=np.int32), np.arange(count + 1, dtype=np.int32)),
                      shape=(count, count))


def _same_operator(previous, condition) -> bool:
    """True when replacing EdgeCondition `previous` by `condition` leaves the matrix unchanged (same kind; Robin: same
    h): only right-hand-side terms move."""
    return previous.kind == condition.kind and (condition.kind != 'robin' or previous.h is condition.h
                                                 or np.array_equal(previous.h, condition.h))


def robin_assembled(condition) -> bool:
    """A Robin condition with some h > 0 (h a number or per mesh entity): its mass and drive are assembled (an array
    on all its entities, zeros included, so the pattern stays while h changes)."""
    return condition.kind == 'robin' and bool(np.any(np.asarray(condition.h) > 0.0))


def robin_anchoring(entities, condition) -> np.ndarray:
    """The entities of an assembled Robin condition that anchor (h > 0 there)."""
    h = np.asarray(condition.h)
    return entities if h.ndim == 0 else entities[h[entities] > 0.0]


def layer_outer_surface(mesh, mapping, unstretched_sides) -> np.ndarray:
    """Int64 mesh edges (2D) / faces (3D) on the outer surface of an infinite-element layer (mapping: its
    InfiniteElementMap): boundary edges / faces of the layer towards the outside, the PML ring / shell or no element
    (not the inner region) whose nodes all lie on the outer surface. Window edges / faces count only on the sides a
    cartesian layer stretches: unstretched_sides (int64 window entities of the other outer faces) are left out, since
    one on a mirror plane (or another unstretched side) whose corners each touch some outer face (a frame corner) is
    no part of it (as magnetic nedelec_common3d's layer). Shared by FEMDiffusionSystemCommon.set_infinite_elements
    and potential's AC solver."""
    if mesh.points.shape[1] == 2:
        sides, nodes = mesh.edge_elements, mesh.edges
    else:
        sides, nodes = mesh.face_elements, mesh.faces
    candidates = np.flatnonzero(one_sided(sides, mapping.layer | mapping.inner))
    first, second = side_members(sides[candidates], mapping.layer)
    candidates = candidates[first | second]
    unstretched = [np.asarray(side, dtype=np.int64) for side in unstretched_sides]
    if unstretched:
        candidates = np.setdiff1d(candidates, np.concatenate(unstretched))
    return candidates[mapping.on_outer_surface(mesh.points[nodes[candidates]]).all(axis=1)]


def window_face_edges(mesh, face) -> np.ndarray:
    """Int64 mesh edges of the window edge on an outer face: window-subset boundary edges with both ends on its line
    (the inner side of a PML ring when ringed)."""
    boundary = np.flatnonzero(one_sided(mesh.edge_elements, mesh.pml_faces == 0))
    x0, y0, x1, y1 = mesh.window
    axis = 0 if face[0] == 'x' else 1
    line = {'x_lo': x0, 'x_hi': x1, 'y_lo': y0, 'y_hi': y1}[face]
    tolerance = window_inset(mesh.window)
    ends = mesh.points[mesh.edges[boundary]][:, :, axis]
    return boundary[np.all(np.abs(ends - line) <= tolerance, axis=1)].astype(np.int64)


def ring_dof_locations(full) -> tuple:
    """(int64 ids, sampling Location) of the dofs of a full-mesh Lagrange map outside the window and their positions
    clamped just inside it ((empty, None) without a PML ring): the edge extension of window fields into the ring."""
    mesh = full.mesh
    if (mesh.pml_faces == 0).all():
        return np.zeros(0, dtype=np.int64), None
    points = full.dof_points()
    clamped = clamp_into_window(points, mesh.window)
    ids = np.flatnonzero(np.any(np.abs(clamped - points) > 2.0 * window_inset(mesh.window), axis=1))
    return ids, locator(mesh, full.geometry_order).locate(clamped[ids])


def region_labels(reduced) -> tuple:
    """(count, labels per row) of the connected regions of a reduced CSR's stored nonzero entries."""
    from scipy.sparse.csgraph import connected_components
    pattern = reduced.copy()
    pattern.eliminate_zeros()
    return connected_components(pattern, directed=False)


def floating_region_count(reduced, anchored_rows=None, regions=None) -> int:
    """Connected regions of a reduced (free-dof) CSR whose rows all sum to ~0 (ANCHOR_RTOL of the diagonal): u + const
    solves them too, so the system is singular there. anchored_rows: bool per row the caller knows anchored (loss,
    capacity or Robin terms, which can sit below ANCHOR_RTOL of the stiffness on micrometre elements); regions: its
    region_labels when the caller kept them (ReducedSplit.regions)."""
    if reduced.shape[0] == 0:
        return 0
    diagonal = reduced.diagonal()
    row_sums = np.asarray(reduced.sum(axis=1)).ravel()
    known = np.zeros(reduced.shape[0], dtype=bool) if anchored_rows is None else np.asarray(anchored_rows, dtype=bool)
    anchored_rows = known | (row_sums > ANCHOR_RTOL * np.abs(diagonal))
    count, labels = region_labels(reduced) if regions is None else regions
    anchored = np.zeros(count, dtype=bool)
    anchored[labels[anchored_rows]] = True
    return int(count - anchored.sum())


class ReducedSplit:
    """Free x free (reduced) and free x fixed (coupling) blocks of a canonical CSR with their slot maps kept: while the
    pattern and the free / fixed dofs repeat (a re-assembly with new coefficient values: k(T), radiation, sigma(T)), a
    split gathers values instead of scipy fancy slicing, and the anchor regions are reused while the reduced zero
    entries repeat."""

    def __init__(self):
        self._key = None       # (indptr, indices, free, fixed) the maps were built from
        self._maps = None      # ((indptr, indices, take) of reduced, (indptr, indices, take) of coupling)
        self._regions = None   # (nonzero mask of the reduced values, region_labels)
        self.n_map_builds = 0

    def split(self, matrix, free, fixed) -> tuple:
        """(reduced CSR, coupling CSR) of `matrix` (canonical CSR) on the sorted int64 free / fixed dof indices."""
        from scipy.sparse import csr_matrix
        if not self._matches(matrix, free, fixed):
            self._build(matrix, free, fixed)
        (reduced_indptr, reduced_indices, reduced_take), (coupling_indptr, coupling_indices, coupling_take) = self._maps
        # own index copies (a memcpy): a consumer canonicalising its input in place cannot reorder the kept maps
        reduced = csr_matrix((matrix.data[reduced_take], reduced_indices.copy(), reduced_indptr.copy()),
                             shape=(free.size, free.size))
        coupling = csr_matrix((matrix.data[coupling_take], coupling_indices.copy(), coupling_indptr.copy()),
                              shape=(free.size, fixed.size))
        return reduced, coupling

    def regions(self, reduced) -> tuple:
        """region_labels of a reduced block of the current maps, recomputed only when its zero entries changed."""
        nonzero = reduced.data != 0.0
        if self._regions is None or not np.array_equal(self._regions[0], nonzero):
            self._regions = (nonzero, region_labels(reduced))
        return self._regions[1]

    def _matches(self, matrix, free, fixed) -> bool:
        if self._key is None:
            return False
        return all(np.array_equal(kept, current) for kept, current in
                   zip(self._key, (matrix.indptr, matrix.indices, free, fixed)))

    def _build(self, matrix, free, fixed) -> None:
        """Slot maps by slicing a CSR of 1-based entry positions the way the values would be sliced; the key keeps
        references (the owner never writes into a matrix's index arrays or its free / fixed arrays)."""
        from scipy.sparse import csr_matrix
        positions = csr_matrix((np.arange(1, matrix.nnz + 1, dtype=np.float64), matrix.indices, matrix.indptr),
                               shape=matrix.shape)
        rows = positions[free]
        take_dtype = np.int32 if matrix.nnz < 2 ** 31 else np.int64
        maps = []
        for columns in (free, fixed):
            block = rows[:, columns].tocsr()
            maps.append((block.indptr, block.indices, (block.data - 1.0).astype(take_dtype)))
        self._maps = tuple(maps)
        self._key = (matrix.indptr, matrix.indices, free, fixed)
        self._regions = None
        self.n_map_builds += 1


class SlotSum:
    """assembly.pattern_sum of CSR terms (every stored entry kept, explicit zeros too) with the slot of each term entry
    in the summed pattern kept: while every term keeps its pattern, a sum is one value scatter per term instead of a
    COO concatenation and sort (terms are summed in list order, so values agree with pattern_sum to rounding)."""

    def __init__(self):
        self._patterns = None   # [(indptr, indices)] of the terms the slots were built from
        self._summed = None     # (indptr, indices, shape) of the summed pattern
        self._slots = None      # per term: the summed-pattern slot of each stored entry
        self.n_slot_builds = 0

    def sum(self, terms):
        """CSR sum of same-shape scipy CSR terms (canonicalised in place first: unique entries per term)."""
        from scipy.sparse import csr_matrix
        for term in terms:
            term.sum_duplicates()
        if not self._matches(terms):
            self._build(terms)
        indptr, indices, shape = self._summed
        data = np.zeros(indices.size, dtype=np.result_type(*(term.dtype for term in terms)))
        for term, slots in zip(terms, self._slots):
            data[slots] += term.data   # unique slots within one term: no np.add.at needed
        return csr_matrix((data, indices.copy(), indptr.copy()), shape=shape)

    def _matches(self, terms) -> bool:
        if self._patterns is None or len(self._patterns) != len(terms) or terms[0].shape != self._summed[2]:
            return False
        return all((indptr is term.indptr or np.array_equal(indptr, term.indptr))
                   and (indices is term.indices or np.array_equal(indices, term.indices))
                   for (indptr, indices), term in zip(self._patterns, terms))

    def _build(self, terms) -> None:
        """Summed pattern by pattern_sum, each term's slots by searching its (row, column) keys in the summed ones."""
        summed = pattern_sum(terms)
        n_columns = summed.shape[1]

        def keys(matrix):   # row-major int64 key per stored entry (ascending for a canonical CSR)
            rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), np.diff(matrix.indptr))
            return rows * n_columns + matrix.indices
        summed_keys = keys(summed)
        slot_dtype = np.int32 if summed.nnz < 2 ** 31 else np.int64
        self._slots = [np.searchsorted(summed_keys, keys(term)).astype(slot_dtype) for term in terms]
        self._summed = (summed.indptr, summed.indices, summed.shape)
        self._patterns = [(term.indptr, term.indices) for term in terms]
        self.n_slot_builds += 1


class KeptTerms:
    """Assembled operator terms by name, each kept with copies of its inputs (a DofMap compared by identity, arrays and
    numbers by value) and returned again while they repeat; drop_unused frees the names an assembly no longer used."""

    def __init__(self):
        self._kept = {}     # name -> (inputs, matrix)
        self._used = set()
        self.n_builds = 0
        self.n_reuses = 0

    def term(self, name, inputs, build):
        """The kept matrix of `name` while its inputs repeat, else build() (kept with copies of the inputs)."""
        self._used.add(name)
        kept = self._kept.get(name)
        if kept is not None and all(_same_input(old, new) for old, new in zip(kept[0], inputs)):
            self.n_reuses += 1
            return kept[1]
        matrix = build()
        self._kept[name] = (tuple(np.array(value, copy=True) if isinstance(value, np.ndarray) else value
                                  for value in inputs), matrix)
        self.n_builds += 1
        return matrix

    def drop_unused(self) -> None:
        """Forget the terms not asked for since the last call (end of an assembly)."""
        for name in set(self._kept) - self._used:
            del self._kept[name]
        self._used = set()


def _same_input(old, new) -> bool:
    """A kept term input equals the current one: identical object, equal arrays, or equal numbers."""
    if old is new:
        return True
    if isinstance(old, np.ndarray) or isinstance(new, np.ndarray):
        return (isinstance(old, np.ndarray) and isinstance(new, np.ndarray) and old.shape == new.shape
                and old.dtype == new.dtype and np.array_equal(old, new))
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return old == new
    return False


def coefficient_tensor(c_xx, c_yy, c_xy=None) -> np.ndarray:
    """Float64 (n, 2, 2) symmetric tensors of per-element components (host or backend arrays)."""
    c_xx = np.asarray(to_host(c_xx), dtype=np.float64)
    tensor = np.zeros(c_xx.shape + (2, 2))
    tensor[:, 0, 0] = c_xx
    tensor[:, 1, 1] = np.asarray(to_host(c_yy), dtype=np.float64)
    if c_xy is not None:
        tensor[:, 0, 1] = tensor[:, 1, 0] = np.asarray(to_host(c_xy), dtype=np.float64)
    return tensor


def element_means(integrals) -> tuple:
    """(mean value (n,), mean gradient (n, 2)) per element from element_integrals; 0 where the measure is 0."""
    measure = integrals['measure']
    safe = np.where(measure > 0.0, measure, 1.0)
    inside = measure > 0.0
    return (np.where(inside, integrals['value'] / safe, 0.0),
            np.where(inside[:, None], integrals['gradient'] / safe[:, None], 0.0))


class FEMDiffusionPhysicsCommon(PhysicsSolver):
    """Dimension-free part of the FEM diffusion physics wrappers (FEMDiffusionPhysicsBase on triangles,
    diffusion3d.FEMDiffusionPhysicsBase3D on tetrahedra): settings / records, outer-face BCSides on `_faces`, held /
    initial / loss terms on element masks and the per-element field helpers; field = reference_value + the unknown."""

    coordinate_grids = ('cartesian',)
    conformal_locator = None     # moot on element meshes: the elements follow the drawn outlines / interfaces
    long_step = ONE_LONG_STEP    # transient steps are implicit
    reference_value = 0.0
    slot_names = ()              # inject_source names (per element, like every state field)
    _probe_field = 'u'
    _faces = FACES               # outer faces of set_face_bc (3D: FACES_3D)

    # ---- settings and records ----
    @property
    def azimuthal_order(self) -> int:
        return 0

    @property
    def order(self) -> int:
        """Lagrange order of the unknown (1 linear, 2 quadratic)."""
        return self.system.order

    @property
    def n_solves(self) -> int:
        return self.system.n_solves

    @property
    def last_converged(self) -> bool:
        return self.system.linear_solver.last_converged

    @property
    def last_warning(self):
        return self.system.linear_solver.last_warning

    @property
    def n_unconverged(self) -> int:
        return self.system.linear_solver.n_unconverged

    def set_conformal_boundaries(self, locator) -> None:
        """solver_defaults.conformal_boundaries: nothing to do (the mesh conforms to the drawn outlines)."""

    # ---- boundary conditions ----
    def _condition(self, bc) -> EdgeCondition:
        """EdgeCondition (3D: the same FaceCondition) of a BCSide in the unknown's units (field - reference_value;
        conductance_factor unused)."""
        if not isinstance(bc, BCSide):
            raise TypeError(f'bc must be a BCSide, got {type(bc).__name__}')
        if bc.kind == 'dirichlet':
            return EdgeCondition('dirichlet', value=bc.value - self.reference_value)
        if bc.kind == 'robin':
            return EdgeCondition('robin', h=bc.h, external=bc.external - self.reference_value)
        return EdgeCondition('neumann', value=bc.value)

    def set_face_bc(self, face: str, bc: BCSide, keep_sequence=False) -> None:
        """Condition of one outer face (the window edge / faces on that side)."""
        if face not in self._faces:
            raise ValueError(f'unknown face {face!r}; expected one of {self._faces}')
        if face in self.infinite_faces:
            self._check_layer_face(face, bc)
        self.system.set_face_condition(face, self._condition(bc), keep_sequence=keep_sequence)
        self.bcs[face] = bc
        self._rhs_changed()

    def set_face_value(self, face: str, bc: BCSide) -> None:
        """set_face_bc for a value of time t (a value-only change keeps the factor and the face's place in the
        order)."""
        self.set_face_bc(face, bc, keep_sequence=True)

    # ---- held regions, losses, sources ----
    def element_mask(self, mask) -> np.ndarray:
        """Host bool per element of a run-backend element mask."""
        mask = np.asarray(to_host(mask), dtype=bool)
        if mask.shape != (self.system.mesh.n_elements,):
            raise ValueError(f'element mask has shape {mask.shape}, expected ({self.system.mesh.n_elements},)')
        return mask

    def add_fixed_value(self, mask, value) -> int:
        """Hold the field at `value` (a number) on every dof of the masked elements; returns the hold index for
        set_fixed_value."""
        hold = self.system.add_held(self.element_mask(mask), float(value) - self.reference_value)
        self._values_changed()
        return hold

    def set_fixed_value(self, hold, value) -> None:
        """New value (a number) of an add_fixed_value hold (a reused sweep build); the factor is kept."""
        self.system.set_held_value(hold, float(value) - self.reference_value)
        self._values_changed()
        self._rhs_changed()

    def set_initial_value(self, mask, value) -> None:
        """Write the field `value` (a number) on the dofs of the masked elements."""
        self.system.set_element_values(self.element_mask(mask), float(value) - self.reference_value)
        self._values_changed()

    def add_volumetric_loss(self, mask, coefficient, external) -> None:
        """Add a loss coefficient (field - external) on the masked elements (numbers or per-element arrays)."""
        coefficient = np.asarray(to_host(coefficient), dtype=np.float64)
        external = np.asarray(to_host(external), dtype=np.float64) - self.reference_value
        self.system.add_loss(self.element_mask(mask), coefficient, external)
        self._rhs_changed()

    def _add_masked(self, target, mask, value) -> None:
        """target += value on the masked elements (value a number or per-element run-backend array)."""
        xp = self.xp
        target += xp.where(mask, xp.asarray(value, dtype=DTYPE), DTYPE(0.0)).astype(DTYPE, copy=False)

    # ---- infinite elements ----
    infinite = None   # fem.infinite_elements.InfiniteElementMap of set_infinite_elements (None: no layer)

    @property
    def infinite_faces(self) -> tuple:
        """Window faces the infinite-element layer reaches (held at the far-field value with its outer surface; () with
        no layer): callers refuse other conditions, sources and bodies there."""
        return () if self.infinite is None else self.infinite.layer_faces

    def set_infinite_elements(self, mask, kind: str, center, axis: str = 'z', pole_distance: float = 0.0):
        """Infinite-element layer on the masked window elements (fem.infinite_elements.infinite_element_map: kind
        'cartesian' / 'cylindrical' (3D: about `axis`; 2D ignores it) / 'spherical' (3D, axisymmetric), centre [m],
        pole_distance [m], 0 = the outer surface at infinity): its stiffness integrates over the mapped exterior, its
        outer surface and the elements beyond it hold the field at reference_value (ground at infinity;
        FEMDiffusionSystemCommon.set_infinite_elements). Stiffness only; bodies, sources and outlines inside the layer
        are the caller's to refuse (infinite_faces, infinite.layer). One layer per physics; returns the map."""
        from .infinite_elements import infinite_element_map
        system = self.system
        if self.infinite is not None:
            raise ValueError(f'{system.label()}: one infinite-element layer per physics (select every part of it in '
                             'one feature)')
        mesh = system.mesh
        window = system.window_elements
        element_nodes = mesh.triangles if mesh.points.shape[1] == 2 else mesh.tets
        mapping = infinite_element_map(mesh.points, element_nodes, window, self.element_mask(mask) & window, kind,
                                       center, axis=axis, pole_distance=float(pole_distance),
                                       axisymmetric=self.axisymmetric, label=f'{system.label()} infinite elements',
                                       model_check=model_check_of(self.domain))
        for face in mapping.layer_faces:
            self._check_layer_face(face, self.bcs[face])
        system.set_infinite_elements(mapping)
        self.infinite = mapping
        self._values_changed()
        self._rhs_changed()
        return mapping

    def _check_layer_face(self, face, bc) -> None:
        """ValueError unless a face the infinite-element layer reaches keeps insulation (Neumann 0) or the far-field
        value (Dirichlet reference_value): its window edge / faces are the layer's outer surface, held there."""
        if bc.kind == 'neumann' and not (bc.value or 0.0):
            return
        if bc.kind == 'dirichlet' and float(bc.value) == self.reference_value:
            return
        raise ValueError(f'{self.system.label()}: face {face} is the outer surface of the infinite-element layer '
                         f'(held at {self.reference_value:.6g}, the far field); it takes no {bc.kind} condition: '
                         'remove it or let the layer leave that face')

    # ---- fields ----
    def field_dofs(self, name):
        """fem DofMap of state field or source slot `name` (the transfer contract): every one is per element (P0)."""
        if name not in self.state() and name not in self.slot_names:
            raise ValueError(f"{type(self).__name__} has no state field or source slot '{name}'")
        return self.system.element_map

    def nodal_field(self, offset=0.0) -> tuple:
        """(full-mesh Lagrange DofMap, host float64 coefficients + offset) of the unknown."""
        return self.system.full, self.system.values + offset

    def field_elements(self, component):
        """Bool per element: those the last assembly solved (FieldData.active_triangles); None before one."""
        return self.system.solved_elements

    def element_field(self, array) -> tuple:
        """(P0 DofMap, host float64 per-element values) of a per-element array."""
        return self.system.element_map, np.asarray(to_host(array), dtype=np.float64)

    # ---- moving mesh (physics/ale coupling hook) ----
    mesh_displacement = None   # host (n_points, d) displacement of the last set_mesh_displacement (None: reference)

    def set_mesh_displacement(self, displacement) -> None:
        """Nodal displacement (n_points, d) [m] of the moving mesh this physics lives on (None / zeros: the reference
        mesh): the next solve re-assembles on the deformed elements and boundaries (fields stay on the reference
        mesh); an unchanged displacement changes nothing."""
        mesh = self.system.mesh
        if displacement is not None:
            displacement = np.asarray(to_host(displacement), dtype=np.float64)
            if displacement.shape != mesh.points.shape:
                raise ValueError(f'{type(self).__name__}: mesh displacement of shape {displacement.shape}, expected '
                                 f'{mesh.points.shape}')
            if not np.isfinite(displacement).all():
                raise ValueError(f'{type(self).__name__}: the mesh displacement is not finite')
            if not displacement.any():
                displacement = None
        previous = self.mesh_displacement
        if displacement is None and previous is None:
            return
        if displacement is not None and previous is not None and np.array_equal(displacement, previous):
            return
        self._before_mesh_motion()
        self.mesh_displacement = None if displacement is None else displacement.copy()
        self.system.set_geometry(mesh if displacement is None else DeformedMesh(mesh, self.mesh_displacement))
        self._rhs_changed()

    def _before_mesh_motion(self) -> None:
        """Hook before a new mesh displacement takes effect: a physics that cannot follow it raises."""

    # ---- hooks ----
    def _rhs_changed(self) -> None:
        """Sources or boundary values changed (potential re-solves when it sees it)."""

    def _values_changed(self) -> None:
        """Field values were written directly (held / initial values)."""


class FEMDiffusionPhysicsBase(FEMDiffusionPhysicsCommon):
    """Shared wrapper of a FEMDiffusionSystem physics (heat, electric_currents / electrostatics on a 'triangles' mesh):
    FEMDiffusionPhysicsCommon plus outline edge conditions, point sources at nodes, node probes and the (r, z) ring."""

    def _init_fem(self, domain, order, linear_solver, axisymmetric, label, unknown_name, anchor_text, remedy_text,
                  require_anchors=True) -> None:
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{label()}: the finite-element solver needs a triangle mesh (fem.domain.TriangleDomain)')
        self.domain = domain
        self.xp = domain.xp
        self.system = FEMDiffusionSystem(domain.mesh, order, linear_solver, backend=domain.backend.name,
                                         axisymmetric=axisymmetric, label=label, unknown_name=unknown_name,
                                         anchor_text=anchor_text, remedy_text=remedy_text,
                                         require_anchors=require_anchors)
        self.bcs = {face: BCSide('neumann') for face in FACES}
        self.probes = []   # (FieldProbe, node)

    @property
    def axisymmetric(self) -> bool:
        return self.system.axisymmetric

    @property
    def ring_angle(self) -> float:
        return RING_ANGLE

    def add_edge_condition(self, edges, bc: BCSide) -> int:
        """Condition on mesh edges (object outlines: BuildContext.boundary_edges); returns its handle."""
        handle = self.system.add_edge_condition(edges, self._condition(bc))
        self._rhs_changed()
        return handle

    def set_edge_condition(self, handle, bc: BCSide) -> None:
        self.system.set_edge_condition(handle, self._condition(bc))
        self._rhs_changed()

    def add_point_source_node(self, node: int, power: float) -> None:
        """Point source at a mesh node (2D: line source per m; axisymmetric: whole-ring total)."""
        self.system.add_point_source(node, power)
        self._rhs_changed()

    def add_probe_node(self, node: int) -> FieldProbe:
        """Record the field at a mesh node (a point object's node) whenever the physics records probes."""
        node = int(node)
        if not 0 <= node < self.system.mesh.n_points:
            raise ValueError(f'probe node {node} is not a mesh node')
        probe = FieldProbe(node, 0, self._probe_field)
        self.probes.append((probe, node))
        return probe

    def _record_probes(self, time, replace_same_time=False) -> None:
        for probe, node in self.probes:
            probe.record_value(np.float32(self.reference_value + self.system.values[node]), time, replace_same_time)


def lagrange_entries_per_dof(mesh, order) -> float:
    """Mean stored entries per row of a scalar Lagrange operator from a Triangle- / TetrahedronMeshEstimate's counts:
    each dof + 2 x the dof pairs sharing an element (P1: V + 2E; P2: V + 7E + 12T on triangles, V + 7E + 12F + 6T on
    tetrahedra, over V + E dofs); fixed rows are not taken out (a slight upper bound)."""
    nodes, edges, elements = int(mesh.n_nodes), int(mesh.n_edges), int(mesh.n_elements)
    if int(order) == 1:
        return (nodes + 2 * edges) / max(nodes, 1)
    if mesh.kind == TETRAHEDRON_MESH:   # Euler V - E + F - T = 1 when the estimate has no faces
        faces = int(getattr(mesh, 'n_faces', 0)) or edges + elements - nodes + 1
        return (nodes + 7 * edges + 12 * faces + 6 * elements) / max(nodes + edges, 1)
    return (nodes + 7 * edges + 12 * elements) / max(nodes + edges, 1)


def fem_diffusion_estimate(mesh, order, element_fields, nodal_fields=1, direct=False, multigrid=False, cudss=None,
                           refactorizes=False, active_fraction=1.0, kept_terms=True, *, precision,
                           mixed, symmetric_known=True, unsymmetric=False, part=None,
                           periodic=()) -> MemoryEstimate:
    """FEMDiffusionSystem + its physics on a TriangleMeshEstimate (fem_system_estimate; direct: direct_factor_item);
    cudss = the 'linear' cuDSS back end (cudss_back_end) or None;
    kept_terms False: a system of its own without KeptTerms / SlotSum / ReducedSplit (magnetostatics on triangles);
    symmetric_known False: a system whose cuDSS factor checks symmetry (cudss_diffusion_estimate); unsymmetric: a
    general LU (set_unsymmetric); part: definition_helpers.material_part of the elements active_fraction is the share
    of (None: all); periodic: model.definition_periodic.closed_axes."""
    n_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    n_active = active_dofs(n_dofs, active_fraction)
    from ..solvers.host_direct import sized_direct   # numpy only at module level
    direct = sized_direct(direct, n_active)
    direct_factor = direct_factor_item(direct, mesh, order, n_active, unsymmetric, part, periodic)
    return fem_system_estimate(n_dofs, lagrange_entries_per_dof(mesh, order), 6 if order == 2 else 3,
                               int(mesh.n_elements),
                               element_fields, nodal_fields, 2, direct_factor=direct_factor, multigrid=multigrid,
                               cudss=cudss, refactorizes=refactorizes, active_fraction=active_fraction,
                               host_direct=host_direct_name(direct), kept_terms=kept_terms, precision=precision,
                               mixed=mixed, symmetric_known=symmetric_known, unsymmetric=unsymmetric)


def host_direct_name(direct):
    """`direct` of an estimator (definition_helpers.linear_solver_direct, its cpu 'auto' decided by
    host_direct.sized_direct: the non-cuDSS sparse_direct back end, truthy; True = SuperLU) when it names a MUMPS /
    PARDISO back end (host_direct.HOST_DIRECT_BACK_ENDS), else None."""
    from ..solvers.host_direct import HOST_DIRECT_BACK_ENDS   # numpy only at module level
    return direct if isinstance(direct, str) and direct in HOST_DIRECT_BACK_ENDS else None


def direct_factor_item(direct, mesh, order, n_active, unsymmetric=False, part=None, periodic=()):
    """(label, bytes) host item of a DiffusionDirectSolver's factor of n_active Lagrange dofs, None when `direct` is
    falsy, at the fill direct_estimates.mesh_factor_entries counts on the mesh or its active `part` (periodic: its): the
    float64 L + U of SuperLU (core.memory_estimate.superlu_host_bytes), or
    for a MUMPS / PARDISO back end (host_direct_name) its values (host_direct.superlu_bytes_scale: real Cholesky /
    LDL^T, unsymmetric: LU, float32 values when mixed)."""
    if not direct:
        return None
    from ..core.memory_estimate import COMPLEX128_CSR_ENTRY_BYTES, host_counted_lu_bytes, superlu_host_bytes
    from ..solvers.direct_estimates import mesh_factor_entries
    counted = mesh_factor_entries(mesh, order, n_active, periodic=periodic, part=part)
    detail = ('counted on the built mesh' if getattr(mesh, 'dissection', None) is not None
              else 'counted on a box of the estimated elements' if mesh.kind == TETRAHEDRON_MESH
              else 'counted on a square of the estimated elements')
    back_end = host_direct_name(direct)
    if back_end is None:
        return (f'host SuperLU factor L + U (float64, {detail})', superlu_host_bytes(
            counted, n_active, lagrange_entries_per_dof(mesh, order) * n_active, complex_values=False))
    from ..solvers.host_direct import factor_label, host_direct_precision, superlu_bytes_scale
    superlu_bytes = host_counted_lu_bytes(counted, n_active) * FLOAT64_CSR_ENTRY_BYTES / COMPLEX128_CSR_ENTRY_BYTES
    dtype = 'float32' if host_direct_precision(back_end) == 'mixed' else 'float64'
    return (f'host {factor_label(back_end)} factor ({dtype}, {detail})',
            int(superlu_bytes * superlu_bytes_scale(back_end, symmetric=not unsymmetric, complex_values=False)))


def active_dofs(n_dofs, active_fraction) -> int:
    """Unknowns of a FEM diffusion system: the dofs of the active elements' share (at least 1)."""
    return max(int(round(int(n_dofs) * min(max(float(active_fraction), 0.0), 1.0))), 1)


def painted_fraction(mesh, material_names) -> float:
    """Share of an element-mesh estimate's elements the named spec materials paint (its material_elements; 1 without
    them): the active elements of a FEM diffusion system, an upper bound."""
    painted = getattr(mesh, 'material_elements', None)
    if not painted or not int(mesh.n_elements):
        return 1.0
    return min(sum(painted.get(name, 0.0) for name in material_names) / int(mesh.n_elements), 1.0)


def fem_system_estimate(n_dofs, entries_per_dof, local_dofs, n_elements, element_fields, nodal_fields, dimensions,
                        direct_factor=None, multigrid=False, cudss=None, refactorizes=False,
                        active_fraction=1.0, host_direct=None, kept_terms=True, *, precision,
                        mixed, symmetric_known=True, unsymmetric=False) -> MemoryEstimate:
    """FEMDiffusionSystem[3D] and physics: float32 element state, host nodal arrays, the operator and linear solver on
    the active dofs (pcg keeps its run-backend copy, SuperLU / cuDSS / MUMPS / PARDISO take it as a temporary);
    refactorizes: per change; host_direct: the MUMPS / PARDISO back end of direct_factor (its own arrays beside the
    library factor, host_direct.solver_host_bytes) or None; kept_terms: the system keeps its terms and slot maps across
    re-assemblies (FEMDiffusionSystem[3D]; False for a caller's own system class); precision / mixed: the pcg's dtype
    name and whether it runs 'mixed' (as diffusion_system_estimate; its workspace from solvers.pcg.workspace_bytes);
    symmetric_known: the cuDSS factor skips its symmetry check (FEMDiffusionSystemCommon vouches; a caller's own
    system class whose DiffusionDirectSolver is not vouched passes False); unsymmetric: general LU factors. The
    factor, its solver copies and the multigrid hierarchy are tagged as the 'linear' job's (solver_item)."""
    n_active = active_dofs(n_dofs, active_fraction)
    entries = int(round(float(entries_per_dof) * n_active))
    csr_bytes = FLOAT64_CSR_ENTRY_BYTES * entries + INT32_BYTES * (n_active + 1)
    items = [(f'FEM element fields ({element_fields} x float32)', element_fields * FLOAT32_BYTES * int(n_elements))]
    host_items = [('FEM operator (host CSR, full + reduced)', 2 * csr_bytes),
                  (f'FEM nodal values and loads ({nodal_fields + 4} x float64)', (nodal_fields + 4) * FLOAT64_BYTES
                   * int(n_dofs)),
                  ('FEM assembly COO (transient)', 3 * FLOAT64_BYTES * local_dofs * local_dofs * int(n_elements))]
    if kept_terms:
        # KeptTerms: the stiffness CSR; SlotSum: int32 slots of stiffness and capacity / loss, the summed indices;
        # ReducedSplit: reduced indices, int32 value take, the first assembly's indices its key keeps
        host_items.insert(1, ('FEM kept stiffness and slot maps (term slots, reduced take, kept patterns)',
                              (FLOAT64_CSR_ENTRY_BYTES + 6 * INT32_BYTES) * entries))
    if cudss:   # FEMDiffusionSystem._factorize: the device CSR is factorize_device_csr's input only
        items.append(('FEM solution vector (run backend)', FLOAT64_BYTES * n_active))
        own = MemoryEstimate.from_items(items, host_items=host_items)
        return combine((own, cudss_diffusion_estimate(n_active, entries, dimensions, cudss, input_copy=True,
                                                      refactorizes=refactorizes, symmetric_known=symmetric_known,
                                                      unsymmetric=unsymmetric)))
    build_extra, transient_items = 0, []
    if direct_factor is not None:   # DiffusionDirectSolver: the run-backend copy goes to the host and is dropped
        items.append(('FEM solution vector (run backend)', FLOAT64_BYTES * n_active))
        host_items.append((solver_item('linear', direct_factor[0]), direct_factor[1]))
        if host_direct is not None:
            from ..solvers.host_direct import host_direct_precision, solver_host_bytes
            host_items.append((solver_item('linear', 'host direct solver copies (equilibrated operator, row scale; '
                                                     'mixed: GMRES vectors)'),
                               solver_host_bytes(n_active, entries, complex_values=False, symmetric=not unsymmetric,
                                                 library=host_direct,
                                                 mixed=host_direct_precision(host_direct) == 'mixed')))
        build_extra = refactor_extra = csr_bytes
    else:   # pcg keeps the run-backend operator; a re-assembly releases the old binding before the new copy (_factorize)
        from ..solvers.pcg import DTYPE_PRECISIONS, PRECISION_DTYPES, workspace_bytes   # numpy only
        pcg_precision = 'mixed' if mixed else DTYPE_PRECISIONS[precision]
        value_bytes = np.dtype(PRECISION_DTYPES[pcg_precision]).itemsize   # _solve_dtype: float32 only at 'single'
        device_csr = value_bytes * entries + INT32_BYTES * (n_active + 1)
        jacobi = not multigrid
        # solution + (Jacobi, not mixed: workspace_bytes counts the mixed float32 one) pcg's inverse diagonal
        vectors = (1 + int(jacobi and not mixed)) * value_bytes * n_active
        items.append((f'FEM operator, solution and CG workspace (run backend, pcg {pcg_precision})',
                      device_csr + vectors + workspace_bytes(n_active, pcg_precision, jacobi=jacobi,
                                                             csr_entries=entries)))
        # Jacobi / mixed: the old binding is gone before the new copy, so only the new inverse diagonal's temporaries
        refactor_extra = 2 * value_bytes * n_active
        if multigrid:
            from ..solvers import multigrid as amg
            items.append((solver_item('linear', 'multigrid hierarchy (operators, prolongations, vectors)'),
                          amg.hierarchy_bytes(n_active, value_bytes, entries_per_dof)))
            host_items.append((solver_item('linear', 'multigrid aggregates and tentative prolongators (host, kept)'),
                               amg.kept_host_bytes(n_active)))
            build_extra = amg.setup_extra_bytes(n_active, value_bytes, entries_per_dof)
            # the old fine operator (hierarchy level 0) is dropped when the setup starts: its peak is the new copy
            # (the kept operator item) and the setup transients
            refactor_extra = build_extra
    if refactorizes:
        transient_items.append((FEM_REFACTOR_PHASE, 'FEM operator copy and solver setup (run backend)', refactor_extra))
    return MemoryEstimate.from_items(items, build_extra=build_extra, host_items=host_items,
                                     transient_items=transient_items)


def pcg_linear_solver(solvers) -> bool:
    """Whether the resolved 'linear' solver ({role: ResolvedSolver} of MemoryContext, or None: the systems' own pcg) is
    pcg: diffusion_system_estimate(pcg=) books its CG workspace and the kept Jacobi diagonal only then (a direct or
    banded solver ignores the preconditioner: DiffusionSystem._keeps_inverse_diagonal)."""
    resolved = (solvers or {}).get('linear')
    return resolved is None or resolved.solver_type.name == 'pcg'


def cudss_back_end(solvers):
    """'cudss' / 'cudss_mixed' when the resolved 'linear' solver ({role: ResolvedSolver} of MemoryContext) is
    sparse_direct on a cuDSS back end, else None."""
    from ..solvers.sparse_direct import CUDSS_BACK_ENDS   # numpy only at module level
    resolved = (solvers or {}).get('linear')
    if resolved is None or resolved.solver_type.name != 'sparse_direct':
        return None
    back_end = resolved.values.get('back_end')
    return back_end if back_end in CUDSS_BACK_ENDS else None


def cudss_diffusion_estimate(n_unknowns, entries, dimensions, back_end='cudss', input_copy=True,
                             refactorizes=False, symmetric_known=False, role='linear',
                             unsymmetric=False) -> MemoryEstimate:
    """DiffusionDirectSolver on cuDSS (real Cholesky of a device CSR, factorize_device_csr): pool copies, index maps and
    vectors (kept), the plan's peak (build extra; input_copy: the device CSR is a caller temporary), solve /
    refactorisation peaks (transient), the factor outside the pool (dimensions 2 / 3). symmetric_known: the owner
    vouches for symmetry (DiffusionDirectSolver.symmetric_known: a DiffusionSystem, FEMDiffusionSystem[3D], the 2D
    ElasticSystem), so no transpose map is kept and no int64 key peak taken; False (MagneticFEMSystem): checked;
    unsymmetric: a general LU (full values, no lower take, no check). Every item the solver job `role`'s
    (solver_item)."""
    from ..solvers.direct_estimates import (CUDSS_REFACTOR_PHASE, CUDSS_SOLVE_PHASE, factor_device_bytes,
                                            index_map_bytes, operator_copy_bytes, refresh_peak_bytes, solve_peak_bytes)
    n_unknowns, entries = int(n_unknowns), int(entries)
    mixed = back_end == 'cudss_mixed'
    check = not (symmetric_known or unsymmetric)
    lower = entries if unsymmetric else (entries + n_unknowns) // 2   # the stored values
    maps = index_map_bytes(n_unknowns, entries, symmetry_check=check, symmetric=not unsymmetric)
    # the device plan's CSR copies (double, + the float32 values when mixed: one index set) share the maps' lower
    # indices / indptr
    values = operator_copy_bytes(n_unknowns, entries, FLOAT64_BYTES, symmetric=not unsymmetric,
                                 mixed=mixed) - (
        INT32_BYTES * (lower + n_unknowns + 1))
    rhs_buffer = (FLOAT32_BYTES if mixed else FLOAT64_BYTES) * n_unknowns   # the factor dtype
    items = (('cuDSS index maps (rows, columns, lower take, diagonal slots' + (', transpose map)' if check else ')'),
              maps),
             (f"cuDSS {'values' if unsymmetric else 'lower-triangle values'}, diagonal, rhs buffer and row scale",
              values + rhs_buffer + FLOAT64_BYTES * n_unknowns))
    # refresh_peak_bytes counts the uploaded values: a temporary input CSR adds its index arrays, a kept one (the
    # DiffusionSystem's A_solve) is no new allocation
    input_bytes = INT32_BYTES * (entries + n_unknowns + 1) if input_copy else -FLOAT64_BYTES * entries
    refresh = refresh_peak_bytes(entries, FLOAT64_BYTES, symmetry_check=check) + input_bytes
    # first plan: the peak is the transpose map's int64 keys (checked) or the equilibration's gathers (vouched); the
    # kept transpose map (checked only), lower values (+ their float32 copy), diagonal and rhs buffer come after it
    plan_peak = (refresh - (INT32_BYTES * entries if check else 0) - FLOAT64_BYTES * (lower + n_unknowns) - rhs_buffer
                 - (FLOAT32_BYTES * lower if mixed else 0))
    transient_items = [(CUDSS_SOLVE_PHASE, 'cuDSS solve vectors (mixed: the GMRES basis)',
                        solve_peak_bytes(n_unknowns, FLOAT64_BYTES, mixed))]
    if refactorizes:   # a refresh, or its probe solve on the uploaded / equilibrated values, whichever is larger
        transient_items.append((CUDSS_REFACTOR_PHASE, 'cuDSS refactorisation (input CSR, refresh or probe peak)',
                                refresh_peak_bytes(entries, FLOAT64_BYTES, symmetry_check=check, n_unknowns=n_unknowns,
                                                   mixed=mixed) + input_bytes))
    permanent, extra = factor_device_bytes(n_unknowns, entries, FLOAT64_BYTES, dimensions, mixed,
                                           symmetric=not unsymmetric)
    factor = f"cuDSS {'LU' if unsymmetric else 'Cholesky'} factor ({'mixed' if mixed else 'double'})"
    return MemoryEstimate.from_items(solver_items(role, items), build_extra=plan_peak,
                                     transient_items=solver_items(role, transient_items),
                                     external_items=((solver_item(role, factor), permanent),),
                                     external_extra=extra)


def fem_time_system(mesh, order) -> tuple:
    """(unknowns, CSR entries per row) of the Lagrange system on a TriangleMeshEstimate or TetrahedronMeshEstimate,
    for core.time_estimate.diffusion_time_estimate(entries_per_row=) (the FEM assembly priced as the finite-volume one)."""
    n_dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    return n_dofs, lagrange_entries_per_dof(mesh, order)


_LOCAL_DOFS = {(TRIANGLE_MESH, 1): 3, (TRIANGLE_MESH, 2): 6, (TETRAHEDRON_MESH, 1): 4, (TETRAHEDRON_MESH, 2): 10}
_SOLVE_ELEMENT_BYTES = 32         # per element: source transfers to float64, their sum, T upload and T0 add
_SOLVE_LOCAL_BYTES = 64           # per element dof: P0 load (cached integrals x source, bincount) and centroid gather
_SOLVE_UNKNOWN_BYTES = 48         # per unknown: load copy, rhs gather - lift, solution scatter
_SOLVE_NUMPY_CALLS = 60


def fem_solve_host_ops(mesh, order, transient) -> tuple:
    """Ops of the host work around one FEMDiffusionSystem[3D] solve (heat recipe on triangles / tetrahedra): source
    transfers and the P0 load on cached element integrals, rhs / solution transfers and scatters, the capacity product
    (transient) and T at the centroids. The heat flux is computed on read, so no per-solve item."""
    from ..core.time_estimate import HostStream, PythonCalls, Transfer   # lazy: estimates are CPU work of the model
    unknowns, entries = fem_time_system(mesh, order)
    elements = float(mesh.n_elements)
    kind = mesh.kind
    local = _LOCAL_DOFS[(kind, int(order))]
    stream = elements * (_SOLVE_ELEMENT_BYTES + _SOLVE_LOCAL_BYTES * local) + _SOLVE_UNKNOWN_BYTES * unknowns
    if transient:   # C/dt u_old: one host CSR product (8 B value + 4 B index per entry, vector read and written)
        stream += unknowns * (12.0 * entries + 16.0)
    return (HostStream(stream), Transfer(12.0 * elements + 16.0 * unknowns), PythonCalls(_SOLVE_NUMPY_CALLS))


_DRIVE_POINTS = {TRIANGLE_MESH: 3, TETRAHEDRON_MESH: 4}   # rule points of corner_fields on quadratic elements


def gradient_load_estimates(mesh, order, label, corner_passes=0) -> tuple:
    """(host bytes, ops) of one FEMDiffusionSystem[3D].gradient_load with a density (the thermoelectric loads of
    electric_currents / heat: per solve, coupled): the P0 vector and density, the cached int grad phi (n_local x d) and
    int phi (n_local) rows, the per-element local load and its scatter, the full-numbering result; `label` names the
    host temporaries item. corner_passes: a drive given at the element corners (corner_fields) instead, integrated by
    quadrature that often per solve."""
    from ..core.time_estimate import HostStream, PythonCalls   # lazy: estimates are CPU work of the model
    unknowns, _ = fem_time_system(mesh, order)
    elements = float(mesh.n_elements)
    axes = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    local = _LOCAL_DOFS[(mesh.kind, int(order))]
    temporaries = FLOAT64_BYTES * (elements * (2 * axes + 2 + local) + unknowns)
    stream = FLOAT64_BYTES * (elements * (local * axes + 2 * local + axes + 1) + 2.0 * unknowns)
    if corner_passes:   # host copies of the drive; per rule point: its value, J^-1 on it and on u, the test functions
        drive = (axes + 1) * axes
        temporaries = FLOAT64_BYTES * (elements * 3 * drive + unknowns)
        stream = FLOAT64_BYTES * corner_passes * (
            elements * (3 * drive + _DRIVE_POINTS[mesh.kind] * axes * (3 * axes + 1 + 2 * local)) + 2.0 * unknowns)
    return ((label, int(temporaries)),), (HostStream(stream), PythonCalls(12))


# ---- solve method (core.solve_method) of the diffusion physics: DiffusionSystem (core.fv_diffusion*) and the FEM
# systems here; heat, electric_currents / electrostatics (magnetic may reuse it) ----

@dataclass(frozen=True)
class DiffusionWords:
    """What a diffusion physics' solve method says, in its user's words: field ('the temperature'), equations
    (completes '... links each unknown to its neighbours': 'The heat balance of each cell'), sources_title / sources
    (the right-hand side step), capacity (what a transient step adds to the matrix), solution (what one solve gives the
    model) and fields (the write-back step's text).
    Teaching fields (core.solve_method TeX subset): equation / symbols (the governing equations, SolveMethod.equation);
    unknown / coefficient / source (TeX of one symbol each, subscripts are appended: 'T', 'k', 'Q') and their meanings
    (*_text: 'temperature', ...) build the discrete cell / element equations; capacity_density (TeX, '\\rho c_{p}')
    and capacity_text the transient storage; robin (TeX of a surface transfer coefficient, 'h') and robin_text when the
    physics has a convective (Robin) face; flux_text ('heat') what crosses a face; loss (TeX of a per-volume diagonal
    coefficient a of add_loss / add_diagonal_loss, 'h_{v}'), loss_text and loss_drive (TeX of what it adds to the
    right-hand side per volume, 'h_{v} T_{\\infty}') when a feature adds a volumetric loss a (u - u_ext); depth: the
    words after a 2D cell area / volume ('' the default: per metre of depth or the whole ring); ring_curl: the unknown
    is the vector potential around the axis on elements (fem.magnetostatics: curls in place of gradients, a remanence
    B_r in the right-hand side); fields_equation / fields_symbols the write-back's derived fields."""
    field: str
    equations: str
    sources_title: str
    sources: str
    solution: str
    fields: str
    capacity: str = ''
    equation: str = ''
    symbols: tuple = ()
    unknown: str = 'u'
    unknown_text: str = 'unknown'
    coefficient: str = 'c'
    coefficient_text: str = 'coefficient'
    source: str = 's'
    source_text: str = 'source per volume'
    capacity_density: str = ''
    capacity_text: str = ''
    robin: str = ''
    robin_text: str = ''
    flux_text: str = 'flux'
    loss: str = ''
    loss_text: str = ''
    loss_drive: str = ''
    depth: str = ''
    ring_curl: bool = False
    fields_equation: str = ''
    fields_symbols: tuple = ()


def coupled_repeat_teaching(words, rebuilt) -> dict:
    """Teaching fields of a diffusion solve's coupled 'repeat' step: the sources follow a coupled physics' field
    (same matrix), or rebuilt: a material value does (the matrix is assembled again)."""
    u = words.unknown
    if rebuilt:
        equation = (r'\mathbf{K}\left( \mathbf{v}^{\left( m \right)} \right) \mathbf{' + u
                    + r'}^{\left( m+1 \right)} = \mathbf{b}')
    else:
        equation = (r'\mathbf{K} \mathbf{' + u + r'}^{\left( m+1 \right)} = \mathbf{b}\left( \mathbf{v}^{\left( m '
                    r'\right)} \right)')
    return dict(equation=equation,
                symbols=((r'\mathbf{' + u + r'}^{\left( m \right)}', f'{words.unknown_text or "the solved field"} '
                                                                     'after round m'),
                         (r'\mathbf{v}^{\left( m \right)}', 'the field of the coupled physics, solved with the latest '
                                                           'values')),
                diagram='coupling_exchange')


def diffusion_teaching(words, fem_order, dimensions, transient, axisymmetric=False) -> dict:
    """Teaching fields (equation, symbols, diagram) per step key of a diffusion solve method: the finite-volume cell
    balance with series (harmonic-mean) face conductances of core.fv_diffusion_3d (fem_order 0), or the Galerkin
    stiffness of the Lagrange elements here (fem_order 1 / 2; dimensions 3: tetrahedra; axisymmetric: every integral
    weighted by r, per radian, as fem.assembly._weights)."""
    u, c, s = words.unknown, words.coefficient, words.source
    if axisymmetric and dimensions == 3 or words.ring_curl and not (axisymmetric and fem_order):
        raise ValueError(f'DiffusionWords of {words.field}: no equations for dimensions {dimensions}, fem_order '
                         f'{fem_order}, axisymmetric {axisymmetric}, ring_curl {words.ring_curl}')
    ring = r' \, r' if axisymmetric else ''
    measure = ring + (r' \, dV' if dimensions == 3 else r' \, dA')
    storing = transient and words.capacity_density
    if bool(words.loss) != bool(words.loss_drive):
        raise ValueError(f'DiffusionWords of {words.field}: loss and loss_drive go together, got {words.loss!r} and '
                         f'{words.loss_drive!r}')
    loss = words.loss
    volume = r'\mathcal{V}_{P}' if u == 'V' else 'V_{P}'   # a potential V_P is the unknown of cell P
    if not fem_order:
        storage = (rf'\frac{{C_{{P}}}}{{\Delta t}} \left( {u}_{{P}} - {u}_{{P}}^{{n}} \right) + ' if storing else '')
        lost = rf' + {loss} {volume} {u}_{{P}}' if loss else ''
        assemble = (rf'{storage}\sum_{{f}} g_{{f}} \left( {u}_{{P}} - {u}_{{N}} \right) + \sum_{{b}} g_{{b}} {u}_{{P}}'
                    rf'{lost} &= b_{{P}} \\ g_{{f}} &= \frac{{S_{{f}}}}{{\frac{{w_{{P}}}}{{2 {c}_{{P}}}} + '
                    rf'\frac{{w_{{N}}}}{{2 {c}_{{N}}}}}}')
        depth = words.depth or ('' if dimensions == 3 else ' (in 2D per metre of depth, or the whole ring around an '
                                                           'axis)')
        assemble_symbols = (
            (f'{u}_{{P}}', f'{words.unknown_text} of cell P (the unknown of its row)'),
            (f'{u}_{{N}}', f'{words.unknown_text} of the neighbour N across face f'),
            ('g_{f}', 'conductance of face f: the two half cells in series, so the smaller coefficient governs (a '
                      'harmonic mean)'),
            ('S_{f}', f'area of face f{depth}'),
            ('w_{P}', 'width of cell P across the face'),
            (f'{c}_{{P}}', f'{words.coefficient_text} of cell P'),
            ('g_{b}', f'conductance of a face b of cell P to a held {words.unknown_text}'
                      + (' or to the outside of a convective face' if words.robin else '')
                      + ' (0 on an insulated face): it adds to the diagonal, its other side to the right-hand side'),
            ('b_{P}', 'right-hand side of the row of cell P (next step)'))
        if loss:
            assemble_symbols += ((loss, words.loss_text), (volume, f'volume of cell P{depth}'))
        if storing:
            assemble_symbols += (('C_{P}', words.capacity_text), (f'{u}_{{P}}^{{n}}', f'{words.unknown_text} of cell P '
                                                                                      'at the last time step'),
                                 (r'\Delta t', 'time step'))
        drive = rf' + {words.loss_drive} {volume}' if loss else ''
        sources = rf'b_{{P}} &= {s}_{{P}} {volume}{drive} + \sum_{{b}} g_{{b}} {u}_{{b}}'
        sources_symbols = (
            ('b_{P}', 'right-hand side of the row of cell P'),
            (f'{s}_{{P}}', f'{words.source_text} in cell P'),
            (volume, f'volume of cell P{depth}'),
            (f'{u}_{{b}}', f'the {words.unknown_text} across face b: a held value'
                           + (', a fixed boundary value or the outside value of a convective face' if words.robin
                              else ' or a fixed boundary value')),
            ('g_{b}', 'conductance between the centre of cell P and that value'))
        if loss:
            sources_symbols += ((words.loss_drive, f'the loss {_plain(loss)} times the outside value it pulls '
                                                   'toward'),)
        if words.flux_text:
            sources += r' + \sum_{b} q_{b} S_{b}'
            sources_symbols += (('q_{b}', f'a set inward {words.flux_text} flux density on an outer face'),
                                ('S_{b}', 'area of that face'))
        if words.robin:
            sources += (rf' \\ g_{{b}} &= \frac{{S_{{b}}}}{{\frac{{w_{{P}}}}{{2 {c}_{{P}}}} + '
                        rf'\frac{{1}}{{{words.robin}}}}}')
            sources_symbols += ((words.robin, f'{words.robin_text} (a held value is the limit {_plain(words.robin)} '
                                              '-> infinity)'),)
        return {'assemble': dict(equation=assemble, symbols=assemble_symbols,
                                 diagram=f'balance_cell:u={_plain(u)},c={_plain(c)}'
                                         + (',storage=1' if storing else '')),
                'sources': dict(equation=sources, symbols=sources_symbols,
                                diagram=f'balance_cell:u={_plain(u)},c={_plain(c)},boundary=1')}
    domain = r'\int_{\Omega}'
    slopes = (r'\mathbf{C}_{i} \cdot \mathbf{C}_{j}' if words.ring_curl
              else r'\nabla \varphi_{i} \cdot \nabla \varphi_{j}')
    assemble = rf'\sum_{{j}} K_{{ij}} {u}_{{j}} &= b_{{i}} \\ K_{{ij}} &= {domain} {c} \, {slopes}{measure}'
    if words.robin:
        assemble += rf' + \int_{{\Gamma}} {words.robin} \, \varphi_{{i}} \varphi_{{j}}{ring} \, ds'
    if loss:
        assemble += rf' + {domain} {loss} \, \varphi_{{i}} \varphi_{{j}}{measure}'
    if storing:
        assemble += rf' \\ M_{{ij}} &= {domain} {words.capacity_density} \, \varphi_{{i}} \varphi_{{j}}{measure}'
    if words.ring_curl:
        assemble += (r' \\ \mathbf{C}_{i} &= \left( -\frac{\partial \varphi_{i}}{\partial z}, \, \frac{1}{r} '
                     r'\frac{\partial \left( r \varphi_{i} \right)}{\partial r} \right)')
    shape = {1: 'linear', 2: 'quadratic'}[int(fem_order)]
    cell = 'tetrahedron' if dimensions == 3 else 'triangle'
    assemble_symbols = (
        (f'{u}_{{j}}', f'{words.unknown_text} at node j (the unknowns)'),
        (r'\varphi_{i}', f'the {shape} shape function of node i: 1 at node i, 0 at every other node, {shape} across '
                         f'each {cell}'),
        ('K_{ij}', 'stiffness matrix: nonzero only when nodes i and j share an element'),
        (c, f'{words.coefficient_text} (a tensor for an anisotropic material)'),
        (r'\Omega', 'the elements that take part in the solve'),
        ('b_{i}', 'right-hand side (next step)'))
    if axisymmetric:
        assemble_symbols += (('r', 'distance from the axis: a ring at r has the length r per radian, so every integral '
                                   'over the drawn (r, z) half-plane is weighted by it'),)
    if words.ring_curl:
        assemble_symbols += ((r'\mathbf{C}_{i}', 'flux density (r, z) of the shape function of node i: the curl of a '
                                                 'potential around the axis (on the axis the potential is 0)'),)
    if words.robin:
        assemble_symbols += ((words.robin, f'{words.robin_text} on the boundary edges'),
                             (r'\Gamma', 'the convective boundary'))
    if loss:
        assemble_symbols += ((loss, words.loss_text),)
    if storing:
        assemble_symbols += (('M_{ij}', f'capacity (mass) matrix: {words.capacity_text}, spread over the shape '
                                        'functions'),)
    flux = rf' + \int_{{\Gamma}} q \, \varphi_{{i}}{ring} \, ds' if words.flux_text else ''
    drive = rf' + {domain} {words.loss_drive} \, \varphi_{{i}}{measure}' if loss else ''
    if words.ring_curl:
        drive += rf' + {domain} {c} \, \mathbf{{B}}_{{r}} \cdot \mathbf{{C}}_{{i}}{measure}'
    sources = (rf'b_{{i}} = {domain} {s} \, \varphi_{{i}}{measure}{drive}{flux} - \sum_{{j \text{{ held}}}} K_{{ij}} '
               rf'{u}_{{j}}')
    sources_symbols = ((s, words.source_text),)
    if axisymmetric:
        sources_symbols += (('r', 'distance from the axis: the weight of the rings, as in the matrix'),)
    if words.ring_curl:
        sources_symbols += ((r'\mathbf{B}_{r}', 'remanent flux density of a permanent magnet (0 elsewhere)'),
                            (r'\mathbf{C}_{i}', 'curl of the shape function of node i, as in the matrix'))
    if loss:
        sources_symbols += ((words.loss_drive, f'the loss {_plain(loss)} times the outside value it pulls toward'),)
    if flux:
        sources_symbols += (('q', f'inward {words.flux_text} flux density set on a boundary'
                                  + (f', or {words.robin} times the outside value' if words.robin else '')),)
    sources_symbols += ((f'{u}_{{j}}', f'the held {words.unknown_text} values: their columns move to the right-hand '
                                       'side'),)
    diagram = 'fem_tet' if dimensions == 3 else f'fem_p{int(fem_order)}'
    return {'assemble': dict(equation=assemble, symbols=assemble_symbols, diagram=diagram),
            'sources': dict(equation=sources, symbols=sources_symbols)}


def _plain(tex) -> str:
    """A one-symbol TeX name as plain diagram text ('\\sigma' -> 'sigma')."""
    return str(tex).replace('\\', '').replace('{', '').replace('}', '').replace(' ', '')


def diffusion_item_groups(estimate, role='linear') -> dict:
    """Memory labels of a diffusion physics' estimate by the step that creates them, as HeldObject-ready (label, own)
    pairs (own: freed at the end of that step): 'assembly' (untagged host arrays), 'prepare' (the solver job `role`'s
    items but its solve phase; a FEM re-assembly's copy), 'solve' (the cuDSS solve phase), 'fields' (the other run and
    phase items: flux post-processing, kept shares, driven bases); a DiffusionSystem re-assembly's or capacity
    refresh's temporaries (REASSEMBLY_PHASE, CAPACITY_REFRESH_PHASE) go to 'assembly'. Untagged device arrays kept from the build (fields,
    operators, CG vectors) belong to no step: the solve flow shows them as held from the build."""
    from ..solvers.direct_estimates import CUDSS_SOLVE_PHASE
    tag = solver_item(role, '')
    groups = {'assembly': [], 'prepare': [], 'solve': [], 'fields': []}
    for label, _ in estimate.host_items:
        groups['prepare' if label.startswith(tag) else 'assembly'].append((label, label.endswith('(transient)')))
    for label, _ in estimate.items + estimate.external_items:
        if label.startswith(tag):
            groups['prepare'].append((label, False))
    for label, _ in estimate.run_items:
        groups['prepare' if label.startswith(tag) else 'fields'].append((label, False))
    for phase, label, _ in estimate.transient_items + estimate.external_transient_items:
        if phase == CUDSS_SOLVE_PHASE:
            groups['solve'].append((label, True))
        elif label.startswith(tag) or phase == FEM_REFACTOR_PHASE:
            groups['prepare'].append((label, True))
        elif phase in (REASSEMBLY_PHASE, CAPACITY_REFRESH_PHASE):
            groups['assembly'].append((label, True))
        else:
            groups['fields'].append((label, True))
    return groups


def _held_items(pairs, key) -> tuple:
    """HeldObjects of diffusion_item_groups pairs created at step `key` (an own item freed there)."""
    from ..core.solve_method import HeldObject
    labels = []
    for label, own in pairs:   # a label listed twice (a factor of several phases) is one object
        if label not in (held.label for held in labels):
            labels.append(HeldObject(label, until=key if own else ''))
    return tuple(labels)


def diffusion_solver_steps(linear, backend, *, unknowns, solution, prepare=(), solve=(), refactorizes=False,
                           transient=False, keys=('prepare', 'solve'), unsymmetric=False) -> tuple:
    """(prepare, solve) MethodSteps of the 'linear' job of a diffusion physics (linear: its schema ResolvedSolver; pcg,
    sparse_direct (DiffusionDirectSolver: a real Cholesky on cuDSS / PARDISO double, MUMPS LDL^T, SuperLU LU) or
    banded) on `unknowns`; prepare / solve: HeldObjects of diffusion_item_groups; refactorizes: set up for every new
    matrix, else once; transient: CG stops relative to the step's change; unsymmetric: an LU on every back end."""
    from dataclasses import replace
    from ..solvers.solve_steps import banded_solve_steps, direct_solve_steps, pcg_solve_steps
    from ..solvers.sparse_direct import expected_back_end
    how_often = 'for every new matrix' if refactorizes else 'once'
    name = linear.solver_type.name
    if name == 'pcg':
        return pcg_solve_steps('linear', linear.values, unknowns=unknowns, solution=solution, setup=prepare,
                               iterate=solve, prepared=how_often,
                               reference='initial_residual' if transient else 'rhs', keys=keys)
    if name == 'banded':
        return banded_solve_steps('linear', unknowns=unknowns, solution=solution, factor=prepare, solve=solve,
                                  factorised=how_often, keys=keys)
    if name != 'sparse_direct':
        raise ValueError(f"diffusion solve method: no steps for a '{name}' linear solver")
    back_end = expected_back_end(linear.values, backend, n_unknowns=unknowns)
    factorise, solved = direct_solve_steps('linear', back_end, symmetric=not unsymmetric, solution=solution,
                                           factor=prepare, solve=solve, factorised=how_often, keys=keys)
    # positive_definite: a double Cholesky (mixed: LDL^T, as the runtimes)
    if back_end in ('cudss', 'pardiso') and not unsymmetric:
        factorise = replace(factorise, title=factorise.title.replace('(LDL^T,', '(Cholesky,'),
                            terms=tuple('cholesky' if term == 'ldlt' else term for term in factorise.terms))
    return factorise, solved


def diffusion_solve_method(estimate, *, words, linear, backend, unknowns, unknowns_text, row_entries, transient=False,
                           refactorizes=False, repeat=None, probes=0, face_values=0, sources_work=(), solve_text='',
                           fem_order=0, dimensions=2, axisymmetric=False, unsymmetric=False):
    """SolveMethod of a DiffusionSystem / FEM diffusion physics' solve in a stationary or time_dependent study (None
    without a resolved 'linear' solver), mirroring its step(): the build assembles and prepares the solver (finalize),
    the study adds the sources, solves and writes the fields; estimate = the physics' MemoryEstimate (its items placed
    by diffusion_item_groups); words: DiffusionWords; unknowns_text completes '<field> is ...'; row_entries: matrix
    entries per row; transient: implicit-Euler steps; refactorizes: the matrix follows the solved state; repeat (title,
    text[, teaching]): the step saying what repeats (time steps, fixed point; teaching: its equation / symbols /
    diagram keywords), None without; probes / face_values: the recipe's probe and face-value items; sources_work:
    run-time labels of the physics' own work per solve (FEM host work); solve_text: replaces words.solution in the
    solve step (driven bases); fem_order: 0 = finite-volume cells (DiffusionSystem), 1 / 2 = Lagrange elements;
    dimensions: 2 or 3, axisymmetric: (r, z) half-plane (the teaching equations' measure); unsymmetric: general LU
    factors."""
    from ..core.solve_method import MethodStep, SolveMethod
    from ..core.time_estimate import (DIFFUSION_ASSEMBLY_ITEM, DIFFUSION_FACE_VALUES_ITEM, DIFFUSION_PROBES_ITEM,
                                      DIFFUSION_RHS_ITEM, DIFFUSION_UPDATE_ITEM)
    if linear is None:
        return None
    groups = diffusion_item_groups(estimate)
    entries = round(float(row_entries))
    teaching = diffusion_teaching(words, fem_order, dimensions, transient, axisymmetric)
    if fem_order:
        title = 'Turn the equations into one matrix (finite elements)'
        built = (f'The equations are averaged with the shape function of each node, one equation per node: each of '
                 f'the {int(unknowns):,} unknowns is linked to the nodes of its elements, one large, mostly empty '
                 f'matrix with about {entries} entries per row.')
    else:
        title = 'Balance each cell with its neighbours (finite volumes)'
        built = (f'{words.equations} links each of the {int(unknowns):,} unknowns to its neighbours: what flows '
                 f'through each face is set by the two cell values, one large, mostly empty matrix with about '
                 f'{entries} entries per row.')
    assemble = MethodStep(
        'assemble', title, built + (f' {words.capacity}' if transient and words.capacity else ''),
        terms=('galerkin_elements' if fem_order else 'finite_volume_balance',)
        + (('implicit_euler',) if transient else ()), creates=_held_items(groups['assembly'], 'assemble'),
        work=(DIFFUSION_ASSEMBLY_ITEM,), **teaching['assemble'])
    prepare, solve = diffusion_solver_steps(
        linear, backend, unknowns=unknowns, solution=solve_text or words.solution,
        prepare=_held_items(groups['prepare'], 'prepare'), solve=_held_items(groups['solve'], 'solve'),
        refactorizes=refactorizes, transient=transient, unsymmetric=unsymmetric)
    sources = MethodStep('sources', words.sources_title, words.sources,
                         work=(DIFFUSION_RHS_ITEM,) + tuple(sources_work), **teaching['sources'])
    fields = MethodStep(
        'fields', 'Write the fields back to the mesh', words.fields, creates=_held_items(groups['fields'], 'fields'),
        work=(DIFFUSION_UPDATE_ITEM,) + ((DIFFUSION_PROBES_ITEM.format(probes=int(probes)),) if probes else ()),
        also_work=(DIFFUSION_FACE_VALUES_ITEM.format(updates=int(face_values)),) if face_values else (),
        equation=words.fields_equation, symbols=words.fields_symbols)
    steps = (assemble, prepare, sources, solve, fields)
    if repeat is not None:
        steps += (MethodStep('repeat', repeat[0], repeat[1], **(repeat[2] if len(repeat) > 2 else {})),)
    set_up = (f'{words.field[:1].upper()}{words.field[1:]} is {unknowns_text}: {int(unknowns):,} unknowns. The build '
              f"already does the first two steps ('{assemble.title}', '{prepare.title}'); the study starts with the "
              'sources.')
    return SolveMethod(steps, set_up=set_up, equation=words.equation, symbols=words.symbols)
