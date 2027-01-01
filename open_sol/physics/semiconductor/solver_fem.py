"""drift_diffusion on a triangle mesh: FEMDriftDiffusionPhysics, the DriftDiffusionPhysics API over the box-method
FEMDriftDiffusionSystem (P1 nodes of the window elements). State arrays per element (D12: V, N, P, phi at the element
centroid, E / J element vectors); V, N, P, phi_n, phi_p, E_c, E_v rendered nodal (P1), the rest per element."""
import time

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, TRIANGLE_MESH
from ...core.model_check import model_check_of
from ...fem.diffusion import ring_dof_locations
from ...fem.dissection import element_mask, expect_order
from ...fem.dofs import lagrange_dofs
from ...fem.mesher import MERGE_TOLERANCE
from ...fem.outline_fields import OutlineFieldsMixin
from ...fem.renderer import FEMFieldRenderer
from ...fem.sampling import evaluate
from ...solvers.direct_estimates import SELF_GUARDED_BACK_ENDS, SPLU_LIMIT_UNKNOWNS, SPLU_WARN_UNKNOWNS
from ...solvers.host_direct import host_library_remedy
from .bulk_traps import SHOWN_FEATURES, trap_field_names
from .drift_diffusion import COMPONENTS, TRIGGER_FIELDS
from .drift_diffusion_fem import NODAL_OUTPUTS, FEMDriftDiffusionSystem
from .magnetic_transport import HALL_FEATURE
from .renderer import SEMICONDUCTOR_FIELD_INFOS, TRIGGER_FIELD_INFOS, bulk_trap_field_infos
from .solver import LATTICE_TEMPERATURE_SLOT, DriftDiffusionPhysics
from .stress_effects import BAND_EDGE_SHIFT_SLOT, MOBILITY_CHANGE_SLOT, STRESS_SLOT_ROWS

NODAL_FIELDS = NODAL_OUTPUTS   # P1 nodal in fem_field; their state arrays = centroid means
# 0 in insulator elements
_CARRIER_FIELDS = ('N', 'P', 'phi_n', 'phi_p', 'E_c', 'E_v') + TRIGGER_FIELDS + trap_field_names(SHOWN_FEATURES)
_SMALLER_MODEL = 'coarsen the triangle mesh (larger elements away from junctions) or shrink the domain'
_SAME_STRESS = 1e-6   # a stress effect that moved by less than this x its largest value keeps the solution (float32)
_TENSOR_CAUSE = ' or a mobility tensor turned against the mesh edges (shear stress)'


def fem_linear_size_issue(back_end, n_nodes):
    """(level, text) of the 3-unknown nodal system of n_nodes P1 nodes on the 'linear' back end, or None (always on
    direct_estimates.SELF_GUARDED_BACK_ENDS); cusolver_qr is refused on triangles (no grid index order). CPU only."""
    if back_end in SELF_GUARDED_BACK_ENDS:
        return None
    if back_end == 'cusolver_qr':
        return 'error', ("the sparse_direct back end 'cusolver_qr' needs a tensor mesh (a grid index order); on a "
                         "triangle mesh use Automatic or back_end 'auto' / 'scipy_splu' (host SuperLU)")
    unknowns = COMPONENTS * int(n_nodes)
    text = f'{unknowns:,} unknowns ({int(n_nodes):,} mesh nodes x 3: potential, electrons, holes)'
    if unknowns > SPLU_LIMIT_UNKNOWNS:
        return 'error', (f'{text} exceed the {SPLU_LIMIT_UNKNOWNS:,} limit of the host SuperLU solver: its factors '
                         f'would fill the host memory; {_SMALLER_MODEL}, or take {host_library_remedy()}')
    if unknowns > SPLU_WARN_UNKNOWNS:
        return 'warning', (f'{text} exceed ~{SPLU_WARN_UNKNOWNS:,}, the practical size of host SuperLU; '
                           f'{_SMALLER_MODEL}, or take {host_library_remedy()}')
    return None


class FEMDriftDiffusionPhysics(OutlineFieldsMixin, DriftDiffusionPhysics):
    """2D stationary drift-diffusion on a fem.domain.TriangleDomain (box method on the P1 nodes), planar or
    axisymmetric (r, z); the feature API, results and counters of DriftDiffusionPhysics. The mesh-specific parts are
    class data and hooks (solver_tet.TetDriftDiffusionPhysics: tetrahedra)."""

    _grid_kind = TRIANGLE_MESH
    _field_infos = SEMICONDUCTOR_FIELD_INFOS
    _system_class = FEMDriftDiffusionSystem
    _negative_cause = 'non-Delaunay edges, typically an obtuse triangle at a material interface'

    def prepare(self, domain) -> None:
        """Register the material arrays, allocate the per-element fields and the nodal system (features come later)."""
        if domain.grid_kind != self._grid_kind:
            raise ValueError(f"drift_diffusion '{self.name}': {type(self).__name__} needs a '{self._grid_kind}' mesh")
        self._check_first_prepare()
        self.domain = domain
        self.xp = domain.xp
        mesh = domain.mesh
        domain.materials.add_properties(self.material_schema)
        self.window = slice(None)   # every per-element array is whole (the base class indexes with it)
        self.grid_shape = self.window_shape = (mesh.n_elements,)
        self.fields = {name: self.xp.zeros(mesh.n_elements, dtype=DTYPE) for name in self._field_infos}
        tolerance, max_iterations, max_bias_step = self._newton_settings
        self.system = self._system_class(mesh, label=lambda: f"drift_diffusion '{self.name}'",
                                         tolerance=tolerance, max_newton_iterations=max_iterations,
                                         max_bias_step=max_bias_step, axisymmetric=self.axisymmetric,
                                         linear_solver=self.linear_solver)
        self.system.iteration_physics = lambda: self.name
        self.system.model_check = model_check_of(domain)
        self._expect_order(self._dof_maps(mesh)[0])
        self.full, self.element_map = self._dof_maps(mesh)   # nodal (P1) fields; per-element fields and slots
        self.nodal = {name: np.zeros(mesh.n_points) for name in NODAL_FIELDS}
        self._ring = None
        self._semiconductor_elements = None   # bool per element of the last solve
        self._stress_effects = {}   # slot of STRESS_SLOT_ROWS -> its last accepted host float64 values
        # runtime_warnings (DriftDiffusionPhysics property: the system's list) gets one entry per new count of negative
        # edge coefficients
        self._reported_negative_faces = 0
        self._dirty = True

    def finalize(self) -> None:
        """Size rule of the nodal system on the resolved back end (ValueError for cusolver_qr or over the limit)."""
        self.linear_solver.hint_unknowns(self._unknowns_per_site * self.system.n_cells)
        issue = self._linear_size_issue(self.linear_solver.back_end, self.system.n_cells)
        if issue is not None and issue[0] == 'error':
            raise ValueError(issue[1])
        self._connect_circuit()
        self._finalized = True
        self._dirty = True

    def _expect_order(self, nodes) -> None:
        """The counted elimination order (fem.dissection) of the Poisson and the coupled operator for SuperLU."""
        system, elements = self.system, element_mask(self.domain.mesh, self.system.elements)
        for components in (1, system.components):   # interleaved per site
            rows = np.full((nodes.n_dofs, components), -1, dtype=np.int64)
            rows[system.nodes] = np.arange(system.n_cells * components).reshape(-1, components)
            expect_order(system.linear_solver, nodes, rows.ravel(), components=components, elements=elements)

    def renderer(self):
        return FEMFieldRenderer(self, 'semiconductor', self._shown_fields(), lambda: f'solve {self.n_solves}')

    def _shown_fields(self) -> dict:
        return {**self._field_infos, **(TRIGGER_FIELD_INFOS if self.system.geiger is not None else {}),
                **bulk_trap_field_infos(self.system.bulk_trap_features)}

    def _add_result_fields(self, names) -> None:
        for field in names:
            if field not in self.fields:
                self.fields[field] = self.xp.zeros(self.grid_shape, dtype=DTYPE)
                self.nodal[field] = np.zeros(self.domain.mesh.n_points)

    @staticmethod
    def _dof_maps(mesh) -> tuple:
        """(P1 nodal DofMap, P0 per-element DofMap) of the mesh."""
        return lagrange_dofs(mesh, 1, geometry_order=1), lagrange_dofs(mesh, 0, geometry_order=1)

    @staticmethod
    def _linear_size_issue(back_end, n_nodes):
        return fem_linear_size_issue(back_end, n_nodes)

    def _shell_locations(self) -> tuple:
        """(ids, location) of the nodal dofs outside the window and of their clamped positions (empty: no PML)."""
        return ring_dof_locations(self.full)

    def _evaluate_nodal(self, values, location):
        """Nodal field `values` at a _shell_locations location."""
        return evaluate(self.full, values, location=location)

    def _element_nodes(self):
        """(n_elements, corners) mesh nodes per element."""
        return self.domain.mesh.triangles

    def field_dofs(self, name):
        """fem DofMap of state field or source slot `name`: every one is per element (P0)."""
        if name not in self.fields and name != LATTICE_TEMPERATURE_SLOT:
            raise ValueError(f"drift_diffusion '{self.name}' has no state field or source slot '{name}'")
        return self.element_map

    def _inject_stress_effect(self, name, array) -> None:
        """Band edge shift, mobility change or polarisation per element (stress_effects slots) of the next solves; an
        unchanged one keeps the solution. RuntimeError for a change during a running transient: the charge a moving
        strain displaces is not modelled."""
        if self._grid_kind != TRIANGLE_MESH or self.axisymmetric:
            super()._inject_stress_effect(name, array)
        values = np.array(to_host(array), dtype=np.float64)
        expected = (STRESS_SLOT_ROWS[name], self.domain.mesh.n_elements)
        if values.shape != expected or not np.all(np.isfinite(values)):
            raise ValueError(f"drift_diffusion '{self.name}': source '{name}' must be a finite array of shape "
                             f'{expected}, got shape {values.shape}')
        previous = self._stress_effects.get(name)
        if previous is not None and np.max(np.abs(values - previous)) <= _SAME_STRESS * np.max(np.abs(previous)):
            return
        if self.integrator is not None:
            raise RuntimeError(f"drift_diffusion '{self.name}': the stress changed during the carrier transient. "
                               "time_stepping 'transient' takes a stress that is constant in time; use 'quasi_static' "
                               'for a stress that changes slowly')
        self._stress_effects[name] = values
        system = self.system
        if name == BAND_EDGE_SHIFT_SLOT:
            system.band_edge_shift = values
        elif name == MOBILITY_CHANGE_SLOT:   # xx, yy, xy per carrier -> (2, n, 2, 2)
            system.mobility_change = values.reshape(2, 3, -1)[:, [0, 2, 2, 1]].transpose(0, 2, 1).reshape(2, -1, 2, 2)
        else:
            system.polarization = values
        self._dirty = True

    def set_compensated_polarization(self, compensated) -> None:
        """Whether a surface charge cancels the bound charge P . n where the polar region ends."""
        self.system.compensated_polarization = bool(compensated)
        self._dirty = True

    def add_hall_effect(self, mask, hall_factors, flux_density) -> int:
        """Magnetic field on the semiconductor elements under mask (magnetic_transport; a later one takes shared
        elements): hall_factors (r_n, r_p), flux_density three components [T], each a number or a per-element array;
        returns the handle for set_hall_effect."""
        self.system.hall_features.append([self._host_window_mask(mask, HALL_FEATURE).ravel(), None, None])
        handle = len(self.system.hall_features) - 1
        self.set_hall_effect(handle, hall_factors, flux_density)
        return handle

    def set_hall_effect(self, handle, hall_factors, flux_density) -> None:
        """New factors / flux density of an add_hall_effect handle (a reused sweep build); the next solve starts from
        the last state (the equilibrium does not depend on them)."""
        self.system.hall_features[handle][1:] = [tuple(float(factor) for factor in hall_factors),
                                                 tuple(self._host_window_values(part) for part in flux_density)]
        self._dirty = True

    def fem_field(self, component) -> tuple:
        """(DofMap, host float64 coefficients): NODAL_FIELDS nodal (P1), the rest per element."""
        if component in self.nodal:
            return self.full, self.nodal[component]
        if component in self.fields:
            return self.element_map, np.asarray(to_host(self.fields[component]), dtype=np.float64)
        raise KeyError(f"drift_diffusion '{self.name}' has no field '{component}'")

    @property
    def mesh(self):
        return self.domain.mesh

    @property
    def outline_jumps(self) -> dict:
        """The carrier fields end at an insulator (trigger and trap fields exist with their features only)."""
        return {name: () for name in _CARRIER_FIELDS if name in self.nodal}

    def outline_materials(self) -> tuple:
        return {}, ~self._semiconductor_elements

    def outline_shown(self):
        return None if self._semiconductor_elements is None else self.nodal['N']   # a new array per solve and restore

    def set_conformal_boundaries(self, locator) -> None:
        """Nothing to do: the mesh follows the drawn outlines."""

    def solution_state(self, materials=False) -> dict:
        """DriftDiffusionPhysics.solution_state plus the nodal display fields."""
        nodal = {name: values.copy() for name, values in self.nodal.items()}
        return {**super().solution_state(materials), 'nodal': nodal}

    def restore_solution(self, state) -> None:
        super().restore_solution(state)
        self.nodal = {name: values.copy() for name, values in state['nodal'].items()}   # replaced per solve

    # --- internals ------------------------------------------------------------

    def _solve(self):
        if not self._finalized:
            self.finalize()
        self.release_small_signal()   # linearised about the previous DC state
        start = time.perf_counter()
        system = self.system
        self._set_system_inputs()
        try:
            system.solve()
        except RuntimeError as error:   # a failed Newton names the likely cause the warning below would give
            if not system.negative_faces:
                raise
            raise RuntimeError(f'{error} ({system.negative_faces} mesh edge coefficient(s) are negative: '
                               f'{self._negative_reason()}; refine the mesh)') from error
        self._write_outputs()
        self.n_solves += 1
        self._dirty = False
        self._solve_seconds += time.perf_counter() - start

    def node_site(self, node) -> int:
        """System site of mesh node `node` (transient_probe at a point object); ValueError for a node of no window
        element."""
        sites = np.flatnonzero(self.system.nodes == int(node))
        if sites.size != 1:
            raise ValueError(f"drift_diffusion '{self.name}': mesh node {node} is not a node of the solved window")
        return int(sites[0])

    def _set_system_inputs(self) -> None:
        """system.set_inputs of the per-element materials and generation (the coupled slot + generation_ext)."""
        materials = self.domain.materials
        host_materials = {name: np.asarray(to_host(getattr(materials, name)), dtype=np.float64)
                          for name in self._material_names()}
        generation = (np.asarray(to_host(self.fields['generation']), dtype=np.float64)
                      + np.asarray(to_host(self.fields['generation_ext']), dtype=np.float64))
        self._semiconductor_elements = host_materials['n_intrinsic'] > 0.0
        self._set_inputs_at_temperature(host_materials, generation)
        self._set_circuit_scale()

    def _heat_field(self, site_heat):
        """Site heat [W/m; W] -> W/m^3 per element (system.element_heat)."""
        return self.xp.asarray(self.system.element_heat(site_heat), dtype=DTYPE)

    def _write_outputs(self) -> None:
        """Nodal display fields and per-element state fields of the system's last state (+ the negative-edge
        warning)."""
        xp = self.xp
        system = self.system
        nodal, element = system.outputs()
        if self._ring is None:
            self._ring = self._shell_locations()
        ring_ids, ring_location = self._ring
        for name, values in nodal.items():
            if ring_ids.size:   # PML ring nodes: the window field at the clamped position (edge extension)
                values[ring_ids] = self._evaluate_nodal(values, ring_location)
            self.nodal[name] = values
        # per-element state: centroid means of the nodal fields (carriers 0 in insulator elements, ring elements by
        # their extruded material)
        triangles = self._element_nodes()
        semiconductor = self._semiconductor_elements
        for name in self.nodal:
            centroid = self.nodal[name][triangles].mean(axis=1)
            if name in _CARRIER_FIELDS:
                centroid = np.where(semiconductor, centroid, 0.0)
            self.fields[name][...] = xp.asarray(centroid, dtype=DTYPE)
        for name, values in element.items():
            self.fields[name][...] = xp.asarray(values, dtype=DTYPE)
        if system.negative_faces != self._reported_negative_faces:   # runtime_warnings is append-only (study log)
            self._reported_negative_faces = system.negative_faces
            if system.negative_faces:
                self.runtime_warnings.append(
                    f'{system.negative_faces} mesh edge coefficient(s) are negative ({self._negative_reason()}): '
                    'carrier densities may undershoot there; refine the mesh')

    def _negative_reason(self) -> str:
        return self._negative_cause + ('' if self.system.mobility_change is None else _TENSOR_CAUSE)

    def _touched_faces(self, member) -> set:
        """Mirror faces whose window line holds a `member` node (bool per site; MERGE_TOLERANCE x the longest window
        side)."""
        mesh = self.domain.mesh
        x0, y0, x1, y1 = mesh.window
        tolerance = MERGE_TOLERANCE * max(x1 - x0, y1 - y0)
        points = mesh.points[self.system.nodes[np.asarray(member, dtype=bool)]]
        lines = {'x_lo': (0, x0), 'x_hi': (0, x1), 'y_lo': (1, y0), 'y_hi': (1, y1)}
        return {face for face in self.mirror_faces
                if bool((np.abs(points[:, lines[face][0]] - lines[face][1]) <= tolerance).any())}

    def _device_window_mask(self, mask, label='mask'):
        """bool per-element mask on the run backend; ValueError for another shape."""
        mask = self.xp.asarray(mask)
        count = self.domain.mesh.n_elements
        if mask.shape != (count,):
            raise ValueError(f'{label}: mask must be a per-element ({count},) boolean array, got shape {mask.shape}')
        return mask.astype(np.bool_)
