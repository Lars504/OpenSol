"""magnetic_fields_ac on a triangle mesh (MagneticACFEMPhysics): complex Lagrange P1 / P2 A (planar A_z, axisymmetric
A_phi) of curl(nu curl A) + j omega sigma A = J in B-space on the window elements, on the curl quadrature and the
constraints of system_fem.MagneticFEMSystem; solid conductors as bordered circuit rows (circuit.py), one complex host
factor per operator through the 'linear' sparse_direct role. State per element (D12), display by fem_field."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, MU0, TRIANGLE_MESH
from ...core.solver_base import quasi_static_step
from ...fem.assembly import pattern_sum
from ...fem.elements import lagrange_basis
from ...fem.indicators import lagrange_at
from ...fem.magnetostatics import (assemble_curl_tangent, block_load, block_mass, element_integrals,
                                   quadrature_flux_density, quadrature_integral, quadrature_values)
from ...fem.mesher import window_inset
from ...fem.renderer import FEMFieldRenderer
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .circuit import (COIL_RESULT_KEYS, ConductorRow, RecycledFactor, bordered_system,
                      coil_drive, coil_result_values, stranded_resistance, triangle_size_issue)
from .fields import AC_FIELD_NAMES
from .materials import CONDUCTIVITY_ARRAYS, MAGNETIC_AC_SCHEMA, PERMEABILITY_ARRAYS
from .renderer import MAGNETIC_AC_FIELD_INFOS
from .solver import REMEDY_TEXT
from .solver_fem import DISCRETIZATIONS, ElementFields, TriangleMagneticBase, _host
from .system_fem import CENTROID, MagneticFEMSystem
from .thin_layers import (LAYER_BACKINGS, ImpedanceBoundary, ThinGap, ThinLayer, extended_constraints, gap_matrix,
                          impedance_matrix, interface_edges, layer_matrix, split_blocks, split_sheet_dofs,
                          surface_loss_and_energy, window_edge_sides)

NODAL_FIELDS = ('A_re', 'A_im', 'A_abs', 'B_x_re', 'B_x_im', 'B_y_re', 'B_y_im', 'B_abs')   # fem_field: nodal values


@dataclass(frozen=True, eq=False)
class FEMACCoilRegion:
    """Runtime object of an AC coil on triangles: host bool window elements, 'stranded' / 'solid', drive, complex value
    (current [A]; voltage V/m planar, V axisymmetric), turns, fill factor, cross-section area (r-z area) [m^2] and
    mirror_factor (2 per model mirror plane it reaches: its image joins it, stranded in series, solid in parallel)."""
    name: str
    elements: np.ndarray
    conductor: str
    drive: str
    value: complex
    turns: int
    fill_factor: float
    area: float
    mirror_factor: float = 1.0


@dataclass(frozen=True, eq=False)
class _SurfaceLayout:
    """Thin layers / gaps / impedance boundaries of one build (thin_layers.py): the sheet dof split (None without
    interior sheet edges), the CurlBlocks on its numbering, n_dofs (window dofs + copies), the excluded conductor
    elements of impedance outlines (host bool per element) and the dofs no solved element touches (held at 0; None)."""
    split: object
    blocks: tuple
    n_dofs: int
    excluded: np.ndarray
    inactive: np.ndarray | None


@dataclass(frozen=True, eq=False)
class _FEMHostSystem:
    """Host arrays of one assembly: free / fixed window dofs and fixed values, the eliminated complex matrix and the
    lifting of the fixed values, conductor rows with their full window load g (current evaluation), per-element
    complex reluctivities, conductivities (raw and eddy: 0 in held and stranded elements) and the held mask (held
    regions and impedance-boundary conductors: no field there)."""
    free: np.ndarray
    fixed: np.ndarray
    fixed_values: np.ndarray
    matrix_free: object
    lift: np.ndarray
    conductors: tuple
    conductor_loads: dict
    nu_xx: np.ndarray
    nu_yy: np.ndarray
    sigma: np.ndarray
    sigma_eddy: np.ndarray
    held: np.ndarray


class MagneticACFEMPhysics(TriangleMagneticBase):
    """curl(nu curl A) + j omega sigma A = J at one frequency on a fem.domain.TriangleDomain (window elements; the PML
    layer ring holds the window field at the clamped position): host complex factor of the eliminated, bordered
    system, GMRES on the old factor after an operator change; per unit z length or whole rings (x 2 pi)."""

    type_label = 'magnetic_fields_ac'
    material_schema = dict(MAGNETIC_AC_SCHEMA)
    _probe_component = 'A_abs'
    _element_field_names = AC_FIELD_NAMES
    _rendered_materials = ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx')

    def __init__(self, domain, frequency: float, axisymmetric: bool = False, discretization: str = 'quadratic',
                 host_solver=None):
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self.type_label}: MagneticACFEMPhysics needs a triangle mesh (fem TriangleDomain); a '
                             'tensor grid uses MagneticACPhysics')
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency > 0 Hz, got {frequency}')
        if discretization not in DISCRETIZATIONS:
            raise ValueError(f"discretization must be one of {', '.join(DISCRETIZATIONS)}, got {discretization!r}")
        self.frequency = float(frequency)
        self.omega = 2.0 * math.pi * self.frequency
        self._axisymmetric = bool(axisymmetric)
        self.order = DISCRETIZATIONS[discretization]
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver)
        self.system = None
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the permeability / conductivity arrays, allocate the constraint system and the per-element fields
        (clears faces, held regions, sources, coils and probes); assembly is deferred."""
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        # constraints and curl quadrature only: its real 'linear' wrapper is never factorised
        self.system = MagneticFEMSystem(mesh, self.order, self._axisymmetric, self._label, self.host_solver,
                                        backend=domain.backend.name, remedy_text=REMEDY_TEXT)
        self._measure = self.system.element_measure   # int dV per element (per radian when axisymmetric)
        self._area = self.system.element_area         # plain x-y / r-z area
        self._axis_tolerance = window_inset(mesh.window)
        self.fields = ElementFields(AC_FIELD_NAMES, mesh.n_elements, self.xp)
        self.coils = []
        self.probes = []             # (FieldProbe, node)
        self.values = np.zeros(self.system.full.n_dofs, dtype=np.complex128)   # full-mesh A of the last solve
        self._potential = None       # window dof values of the last solve
        self._host = None
        self._host_dirty = True
        self._source_dirty = True
        self._operator_revision = 0
        self._conductor_drives = {}
        self._nodal_flux = None      # full-mesh (n_dofs, 2) complex nodal B
        self._element_potential_integrals = None   # int A dV per element (linkage)
        self._power = 0.0            # int B* . nu B dV of the active elements (per radian when axisymmetric)
        self._eddy_power = 0.0       # int q_eddy dV (per radian)
        self._n_harmonic_solves = 0
        self._kept_curl = None       # (nu_xx, nu_yy, free dofs, curl CSR) of the last host build
        self._layers = []            # thin_layers ThinLayer / ThinGap / ImpedanceBoundary, in apply order
        self._layer_faces = {}       # outer face -> feature name of a one-sided layer / impedance boundary on it
        self._surface = None         # _SurfaceLayout of the layers (built with the first host system after them)
        self._surface_matrices = {}  # feature name -> CSR of the last host build (the split numbering)
        self._surface_values = {}    # feature name -> (loss, energy) of the last solve (per radian when axisymmetric)

    def finalize(self) -> None:
        """Assemble the host system early: a non-positive permeability, a floating region or an oversized system fails
        before the first solve."""
        self._build_host()

    def materials_changed(self, names) -> None:
        if set(names) & (PERMEABILITY_ARRAYS | CONDUCTIVITY_ARRAYS | {'mu_dc_loss'}):
            self._host_dirty = True

    def set_frequency(self, frequency) -> None:
        """New frequency [Hz] (a reused sweep build): the host system is rebuilt on the kept curl matrix and the
        RecycledFactor solves by GMRES on the old factor or refactorises on its plan."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency > 0 Hz, got {frequency}')
        if frequency != self.frequency:
            self.frequency = frequency
            self.omega = 2.0 * math.pi * frequency
            self._host_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next step re-solves when an input changed."""
        for probe, _node in self.probes:
            probe.clear()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when materials, constraints or a source changed (always at the first call); probes sample after
        a re-solve and at every dt = inf call."""
        quasi_static_step(t, dt, (self._host_dirty or self.system.operator_dirty or self._source_dirty
                                  or self._n_harmonic_solves == 0), self._re_solve, self._record_probes)

    def _re_solve(self):
        """Host system when dirty, the harmonic solve and the published fields."""
        if self._host_dirty or self.system.operator_dirty:
            self._build_host()
        self._solve()
        self._publish()
        self._source_dirty = False

    def _record_probes(self, time, replace_same_time) -> None:
        for probe, node in self.probes:
            probe.record_value(np.float32(abs(self.values[node])), time, replace_same_time)

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        state = {name: getattr(self.fields, name) for name in AC_FIELD_NAMES}
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def renderer(self):
        return FEMFieldRenderer(self, 'magnetic', MAGNETIC_AC_FIELD_INFOS,
                                lambda: f'f = {self.frequency:.4g} Hz, solve {self.n_solves}')

    # --- properties and records -------------------------------------------------
    @property
    def n_solves(self) -> int:
        return self._n_harmonic_solves

    @property
    def host_factor_bytes(self):
        """Host L + U of the last factorisation (Simulation.memory_report), None before one."""
        return self._factor.factor_bytes

    def _ring(self) -> float:
        return 2.0 * math.pi if self._axisymmetric else 1.0

    def scalars(self) -> dict:
        """energy [J/m, J] (with the energy inside thin layers, gaps and impedance conductors), eddy_loss /
        magnetic_loss [W/m, W] (time averages, volume elements only) of the window times window_mirror_factor (its
        images on the model mirror planes), per coil COIL_RESULT_KEYS, per thin layer / impedance boundary
        <name>_loss [W/m, W]; {} before a solve."""
        if self._n_harmonic_solves == 0:
            return {}
        ring = self._ring() * self.window_mirror_factor
        surface_energy = sum(energy for _, energy in self._surface_values.values())
        values = {'energy': 0.25 * ring * self._power.real + ring * surface_energy,
                  'eddy_loss': ring * self._eddy_power, 'magnetic_loss': 0.5 * self.omega * ring * self._power.imag}
        for name, (loss, _) in self._surface_values.items():
            if loss is not None:
                values[f'{name}_loss'] = ring * loss
        for coil in self.coils:
            result = self.coil_results(coil)
            values.update({f'{coil.name}_{key}': result[key] for key in COIL_RESULT_KEYS})
        return values

    def work_counters(self) -> dict:
        """Solves; factorisations / recycled GMRES are the 'linear' role's record, or added here for a private
        (script) solver."""
        counters = {'solves': self._n_harmonic_solves}
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_summary(self):
        """One log line: back end, unknowns, circuit rows, solves, factorisations and recycled solves."""
        if self._host is None:
            return None
        n_rows = sum(1 for conductor in self._host.conductors if conductor.drive == 'current')
        solver = self.host_solver
        return (f'{solver.back_end} P{self.order} triangles at {self.frequency:.4g} Hz, {self._host.free.size:,} '
                f'unknowns + {n_rows} circuit rows, {self._n_harmonic_solves} solves, '
                f'{solver.n_factorizations} factorisations, {solver.n_recycled_solves} recycled '
                f'({solver.total_recycled_iterations} GMRES iterations)')

    # --- magnetics API (the definition callbacks on triangles) ---------------
    def set_external_field(self, B_x: float, B_y: float) -> None:
        """Uniform applied flux density amplitude [T] at phase 0 on the window-edge dofs (as magnetostatics)."""
        self.system.set_external_field(B_x, B_y)

    def add_fixed_potential(self, mask, value) -> None:
        """Hold planar A_z [T m] / axisymmetric psi = r A_phi [T m^2] (phase 0) on every dof of the masked elements; no
        eddy current flows there."""
        self.system.add_held(self._element_mask(mask, 'fixed potential'), float(value))
        self._host_dirty = True

    def add_source(self, mask, density) -> None:
        """Add a current density amplitude J_z / J_phi [A/m^2] at phase 0 (number or per-element array) to J_applied."""
        xp = self.xp
        self.fields.J_applied_re += xp.where(xp.asarray(mask), xp.asarray(density, dtype=DTYPE), DTYPE(0.0)).astype(
            DTYPE, copy=False)
        self._source_dirty = True

    def add_coil(self, name: str, mask, current: float = 1.0, phase: float = 0.0, turns: int = 1,
                 conductor: str = 'stranded', drive: str = 'current', voltage: float = 0.0,
                 fill_factor: float = 1.0) -> FEMACCoilRegion:
        """Stranded coil (J = turns * I / area, I = current e^(j phase deg)) or solid conductor (circuit row: drive
        'current' prescribes I, 'voltage' the loop voltage, V/m planar, V axisymmetric), as on tensor meshes."""
        drive, value = coil_drive(name, conductor, drive, current, voltage, phase, turns, fill_factor)
        elements = self._element_mask(mask, f"coil '{name}'")
        area = float(self._area[elements].sum())
        if not area > 0.0:
            raise ValueError(f"coil '{name}' selects no window element")
        coil = FEMACCoilRegion(name, elements, conductor, drive, value, int(turns), float(fill_factor), area,
                               self._coil_mirror_factor(name, self._coil_touched_faces(elements), conductor == 'solid'))
        if conductor == 'stranded':
            density = coil.turns * value / area
            self.fields.J_applied_re += self.xp.asarray(np.where(elements, density.real, 0.0), dtype=DTYPE)
            self.fields.J_applied_im += self.xp.asarray(np.where(elements, density.imag, 0.0), dtype=DTYPE)
        self.coils.append(coil)
        self._host_dirty = True   # stranded elements lose their eddy currents, solid ones add a circuit row
        self._source_dirty = True
        return coil

    def add_thin_layer(self, name: str, edges, outer_faces=(), thickness: float = 1e-4, sigma: float = 0.0,
                       mu_r: float = 1.0, backing: str = 'insulation') -> ThinLayer:
        """Conducting / magnetic sheet of `thickness` [m], sigma [S/m], mu_r on mesh edges (object outlines: interior
        edges get doubled dofs and the exact 1D two-port, edges on the window boundary are dropped) and on whole outer
        faces (one-sided, `backing` behind: 'insulation' A = 0, 'symmetry' H_t = 0; the face becomes natural)."""
        if backing not in LAYER_BACKINGS:
            raise ValueError(f"thin layer '{name}': backing must be one of {', '.join(LAYER_BACKINGS)}, got "
                             f'{backing!r}')
        interior, _ = window_edge_sides(self.domain.mesh, edges, self.system.window_elements)
        outer = self._claim_faces(name, outer_faces)
        if not (interior.size or outer.size):
            raise ValueError(f"thin layer '{name}' selects no interior or outer-face edge of the window")
        if not (float(thickness) > 0.0 and float(mu_r) > 0.0 and float(sigma) >= 0.0):
            raise ValueError(f"thin layer '{name}': thickness > 0, mu_r > 0 and sigma >= 0 needed")
        return self._add_layer(ThinLayer(name, interior, outer, float(thickness), float(sigma), float(mu_r), backing))

    def add_thin_gap(self, name: str, edges, thickness: float, mu_r: float = 1.0) -> ThinGap:
        """Thin low-permeability gap (thickness [m], mu_r) on interior mesh edges (line objects): B_n continuous, the
        reluctance d / (mu0 mu_r) per area crossed."""
        interior, _ = window_edge_sides(self.domain.mesh, edges, self.system.window_elements)
        if not interior.size:
            raise ValueError(f"thin gap '{name}' selects no interior edge of the window")
        if not (float(thickness) > 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"thin gap '{name}': thickness > 0 and mu_r > 0 needed")
        return self._add_layer(ThinGap(name, interior, float(thickness), float(mu_r)))

    def add_impedance_boundary(self, name: str, conductor_mask=None, outer_faces=(), sigma: float = 5.8e7,
                               mu_r: float = 1.0) -> ImpedanceBoundary:
        """Leontovich surface impedance Z_s = (1 + j) / (sigma delta) of a good conductor: on whole outer faces (the
        conductor beyond the window; the face becomes natural) and on the outline of the masked conductor elements
        (left out of the solve: no field inside, their interior dofs held at 0)."""
        window = self.system.window_elements
        excluded = None
        edges = [self._claim_faces(name, outer_faces)]
        if conductor_mask is not None:
            excluded = self._element_mask(conductor_mask, f"impedance boundary '{name}'")
            if not excluded.any():
                raise ValueError(f"impedance boundary '{name}': the conductor selects no window element")
            edges.append(interface_edges(self.domain.mesh, window, excluded))
        edges = np.unique(np.concatenate(edges))
        if not edges.size:
            raise ValueError(f"impedance boundary '{name}' selects no edge between a conductor and the solved region")
        if not (float(sigma) > 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"impedance boundary '{name}': sigma > 0 and mu_r > 0 needed")
        return self._add_layer(ImpedanceBoundary(name, edges, excluded, float(sigma), float(mu_r)))

    def layer_results(self, layer) -> dict:
        """loss [W/m planar, W axisymmetric] (time average; None for a gap) and energy [J/m, J] of a thin layer, gap or
        impedance boundary in the last solve, times window_mirror_factor."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: '{layer.name}' needs a solve first")
        loss, energy = self._surface_values[layer.name]
        ring = self._ring() * self.window_mirror_factor
        return {'loss': None if loss is None else ring * loss, 'energy': ring * energy}

    def _claim_faces(self, name, faces) -> np.ndarray:
        """Edges of whole outer faces taken by a one-sided term: natural there (checked again at assembly)."""
        edges = []
        for face in faces:
            if self._axisymmetric and face == 'x_lo':
                raise ValueError(f"{self._label()}: '{name}' cannot act on x_lo, the symmetry axis (A_phi = 0)")
            if face in self._layer_faces:
                raise ValueError(f"{self._label()}: outer face {face} already carries '{self._layer_faces[face]}'")
            self._layer_faces[face] = name
            self.system.set_face(face, 'natural')
            edges.append(self.system.face_edges(face))
        return np.unique(np.concatenate(edges)).astype(np.int64) if edges else np.zeros(0, dtype=np.int64)

    def _add_layer(self, layer):
        if any(item.name == layer.name for item in self._layers):
            raise ValueError(f"{self._label()}: a layer named '{layer.name}' exists")
        self._layers.append(layer)
        self._surface = None
        self._host_dirty = True
        return layer

    def _surface_layout(self):
        """_SurfaceLayout of the layers (None without any), built once after the features: the sheet split, its
        blocks, the excluded conductor elements and the dofs they alone touch; refuses sheets touching held or
        excluded elements, gaps on sheet edges and one-sided terms on faces another condition holds."""
        if not self._layers:
            return None
        if self._surface is not None:
            return self._surface
        system, mesh = self.system, self.domain.mesh
        dofs = system.dofs
        window = system.window_elements
        for face, name in self._layer_faces.items():
            if system.face_kinds[face] != 'natural' or system.external_field is not None:
                raise ValueError(f"{self._label()}: '{name}' needs outer face {face} free, but magnetic insulation or "
                                 'the external field holds it (drop that condition there)')
        excluded = np.zeros(mesh.n_elements, dtype=bool)
        for item in self._layers:
            if isinstance(item, ImpedanceBoundary) and item.excluded is not None:
                excluded |= item.excluded
        held = system.held_elements()
        if (held & excluded).any():
            raise ValueError(f'{self._label()}: an impedance-boundary conductor overlaps a held region')
        sheet = [item.edges for item in self._layers if isinstance(item, ThinLayer)]
        sheet_edges = np.unique(np.concatenate(sheet)) if sheet else np.zeros(0, dtype=np.int64)
        touched = mesh.edge_elements[sheet_edges].astype(np.int64)
        if ((held | excluded)[touched[touched >= 0]]).any():
            raise ValueError(f'{self._label()}: a thin layer touches a held region or an impedance-boundary '
                             'conductor (its doubled dofs would be held on one side only)')
        for item in self._layers:
            if isinstance(item, ThinGap) and np.intersect1d(item.edges, sheet_edges).size:
                raise ValueError(f"{self._label()}: thin gap '{item.name}' lies on a thin layer")
        split = split_sheet_dofs(dofs, sheet_edges, f"{self._label()} thin layer")
        n_dofs = dofs.n_dofs if split is None else split.n_dofs
        inactive = None
        if excluded.any():
            element_dofs = dofs.element_dofs if split is None else split.element_dofs
            solved = np.zeros(n_dofs, dtype=bool)
            solved[element_dofs[dofs.element_position[np.flatnonzero(window & ~excluded)]].ravel()] = True
            inactive = ~solved
        self._surface = _SurfaceLayout(split, split_blocks(system.blocks, split), n_dofs, excluded, inactive)
        return self._surface

    @property
    def _blocks(self):
        """CurlBlocks of the solve numbering (the sheet split's when thin layers double dofs)."""
        return self.system.blocks if self._surface is None else self._surface.blocks

    def coil_results(self, coil: FEMACCoilRegion) -> dict:
        """Complex current and loop voltage (stranded: R_dc I + j omega flux linkage; solid: the circuit unknown and
        I = v G - j omega g . a), Z = V / I -> resistance, inductance, power; planar per unit length, axisymmetric
        whole rings; a coil reaching mirror planes is the unfolded one (as MagneticACPhysics.coil_results)."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"{self._label()}: coil '{coil.name}' needs a solve first")
        host = self._host
        ring = self._ring()
        elements = coil.elements
        if coil.conductor == 'stranded':
            current = coil.value
            linkage = coil.turns * ring * complex(self._element_potential_integrals[elements].sum()) / coil.area
            sigma = host.sigma[elements]
            path = ring * self._measure[elements]   # x-y area, or 2 pi r over the r-z area
            resistance_dc = stranded_resistance(coil.turns, coil.fill_factor, coil.area, path, sigma)
            voltage = coil.mirror_factor * (resistance_dc * current + 1j * self.omega * linkage)
        else:
            row = next(conductor for conductor in host.conductors if conductor.name == coil.name)
            drive_value = self._conductor_drives[coil.name]
            loads = host.conductor_loads[coil.name] @ self._potential
            current = coil.mirror_factor * complex(drive_value * row.conductance - 1j * self.omega * loads)
            voltage = ring * drive_value
        return {**coil_result_values(current, voltage, self.omega, coil.conductor, coil.drive),
                'mirror_factor': coil.mirror_factor}

    def field_energy(self) -> float:
        """Time-averaged magnetic energy (1/4) Re int B* . nu B dV [J/m planar, J axisymmetric]."""
        return self.scalars().get('energy', math.nan)

    def warm_start_fields(self) -> dict:
        """Host copy of the coupled source (the direct solve needs no starting unknown)."""
        return {'source': np.array(to_host(self.fields.J_coupled))}

    def seed_warm_start(self, fields) -> tuple:
        self.xp.copyto(self.fields.J_coupled, self.xp.asarray(fields['source'], dtype=DTYPE))
        self._source_dirty = True
        return ('J_coupled',)

    def solution_state(self, materials=False) -> dict:
        """TriangleMagneticBase.solution_state plus the full-mesh complex A and nodal B of the display."""
        nodal_flux = None if self._nodal_flux is None else self._nodal_flux.copy()
        return {**super().solution_state(materials), 'values': self.values.copy(), 'nodal_flux': nodal_flux}

    def restore_solution(self, state) -> None:
        """Write a solution_state back (A and the nodal B are replaced per solve, never written in place)."""
        super().restore_solution(state)
        self.values = state['values'].copy()
        self._nodal_flux = None if state['nodal_flux'] is None else state['nodal_flux'].copy()

    # --- display fields -----------------------------------------------------------
    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients): A and B (re / im, magnitudes) nodal (B averaged to the nodes), the rest per
        element."""
        system = self.system
        if component in NODAL_FIELDS:
            if component.startswith('A_'):
                values = self.values
            elif self._nodal_flux is None:
                return system.full, np.zeros(system.full.n_dofs)
            elif component == 'B_abs':
                return system.full, np.sqrt(np.sum(np.abs(self._nodal_flux) ** 2, axis=1))
            else:
                values = self._nodal_flux[:, 0 if component.startswith('B_x') else 1]
            part = component.rsplit('_', 1)[1]
            return system.full, {'re': values.real, 'im': values.imag, 'abs': np.abs(values)}[part]
        if component in AC_FIELD_NAMES:
            return system.element_map, _host(getattr(self.fields, component))
        if component in self.material_schema:
            return system.element_map, _host(getattr(self.domain.materials, component))
        raise KeyError(f"{self._label()} has no field '{component}'")

    def error_indicator(self):
        """eta^2 per element (float64 (n_elements,)) of the last solve for mesh refinement (S7.7): Kelly jumps h_E /
        |nu| int_E |[H . t]|^2 ds of the complex tangential H over edges between window elements (1/2 per side) and on
        symmetry faces (one-sided); r weights axisymmetric."""
        if self._n_harmonic_solves == 0:
            raise ValueError(f'{self._label()}: the error indicator needs a solve')
        host = self._host
        return self._kelly_indicator(np.where(self.system.window_elements,
                                              2.0 / (np.abs(host.nu_xx) + np.abs(host.nu_yy)), 0.0))

    # --- internals ------------------------------------------------------------------
    def _edge_tangential_field(self, sides, side, rows):
        """(k, q) complex H . t (t = the normal out of side 0 turned by +90 deg) at the edge points of `rows` from the
        element on `side`."""
        host = self._host
        elements = sides.elements[rows, side]
        values, gradients = lagrange_at(self.system.full, self.values, elements, sides.reference_points(side, rows))
        if self._axisymmetric:
            flux_x, flux_y = -gradients[..., 1], gradients[..., 0] + values / sides.points[rows][..., 0]
        else:
            flux_x, flux_y = gradients[..., 1], -gradients[..., 0]
        normal = sides.normals[rows]
        return (host.nu_yy[elements][:, None] * flux_y * normal[..., 0]
                - host.nu_xx[elements][:, None] * flux_x * normal[..., 1])

    def _complex_reluctivities(self):
        """Per-element (nu_xx, nu_yy) = 1 / (mu0 (mu_dc - j mu_dc_loss)) of the window (1 / mu0 off it)."""
        materials = self.domain.materials
        window = self.system.window_elements
        mu_xx, mu_yy = _host(materials.mu_dc_xx), _host(materials.mu_dc_yy)
        valid = np.isfinite(mu_xx) & np.isfinite(mu_yy) & (mu_xx > 0.0) & (mu_yy > 0.0)
        if (window & ~valid).any():
            raise ValueError(f'{self._label()}: mu_dc_xx / mu_dc_yy must be finite and > 0 in every window element')
        loss = np.zeros(mu_xx.size)
        if 'mu_dc_loss' in materials.property_names():
            loss = _host(materials.mu_dc_loss)
            if not np.all(np.isfinite(loss[window]) & (loss[window] >= 0.0)):
                raise ValueError(f'{self._label()}: mu_dc_loss must be finite and >= 0 in every window element')
        mu_xx, mu_yy, loss = (np.where(window, value, default) for value, default in ((mu_xx, 1.0), (mu_yy, 1.0),
                                                                                      (loss, 0.0)))
        return 1.0 / (MU0 * (mu_xx - 1j * loss)), 1.0 / (MU0 * (mu_yy - 1j * loss))

    def _conductivity(self):
        """Per-element sigma_dc seen by the out-of-plane current (isotropic in-plane components required), 0 off the
        window."""
        materials = self.domain.materials
        window = self.system.window_elements
        sigma_xx, sigma_yy = _host(materials.sigma_dc_xx), _host(materials.sigma_dc_yy)
        if not np.all(np.isfinite(sigma_xx[window]) & (sigma_xx[window] >= 0.0)):
            raise ValueError(f"{self._label()}: sigma_dc must be finite and >= 0 in every window element")
        if not np.array_equal(sigma_xx[window], sigma_yy[window]):
            raise NotImplementedError(f'{self._label()}: the eddy current flows out of the plane, so it needs '
                                      'sigma_dc_xx = sigma_dc_yy (an anisotropic sigma_dc has no defined out-of-plane '
                                      'value here): use the isotropic sigma_dc')
        return np.where(window, sigma_xx, 0.0)

    def _point_values(self, per_element, radius_power=0):
        """Per block (m, q) point values of a per-element array, divided by r^radius_power at the points."""
        return [np.broadcast_to(per_element[block.elements][:, None], block.weights.shape)
                / block.points[..., 0] ** radius_power for block in self.system.blocks]

    def _build_host(self):
        """Complex operator K(nu) + j omega M(sigma_eddy) on the curl quadrature (+ the thin-layer, gap and impedance
        terms on the split numbering), the fixed-dof elimination and the solid-conductor rows (g = int sigma phi / r
        dV, G = int sigma / r dA)."""
        system = self.system
        surface = self._surface_layout()
        blocks = self._blocks
        free, fixed, fixed_values = system.constraints()
        n_dofs = system.dofs.n_dofs
        excluded = np.zeros(self.domain.mesh.n_elements, dtype=bool)
        if surface is not None:
            n_dofs, excluded = surface.n_dofs, surface.excluded
            free, fixed, fixed_values = extended_constraints(free, fixed, fixed_values, surface.split, n_dofs,
                                                             surface.inactive)
        nu_xx, nu_yy = self._complex_reluctivities()
        sigma = self._conductivity()
        held = system.held_elements()
        stranded = np.zeros(held.size, dtype=bool)
        for coil in self.coils:
            if (coil.elements & excluded).any():
                raise ValueError(f"{self._label()}: coil '{coil.name}' overlaps an impedance-boundary conductor, which "
                                 'is not solved')
            if coil.conductor == 'stranded':
                stranded |= coil.elements
        sigma_eddy = np.where(held | stranded | excluded, 0.0, sigma)
        n_rows = sum(1 for coil in self.coils if coil.conductor == 'solid' and coil.drive == 'current')
        on_cudss = self.host_solver.back_end in CUDSS_BACK_ENDS   # cuDSS: its own estimate after planning guards it
        issue = None if on_cudss else triangle_size_issue(free.size + n_rows, self.order, self.host_solver.back_end)
        if issue is not None and issue[0] == 'error':
            raise ValueError(f'{self._label()}: {issue[1]}')
        kept = self._kept_curl   # (nu_xx, nu_yy, free, curl): a sigma-only change (sigma(T) coupling) reuses it
        if (kept is not None and np.array_equal(kept[0], nu_xx) and np.array_equal(kept[1], nu_yy)
                and np.array_equal(kept[2], free)):
            curl = kept[3]
        else:
            solved = ~excluded   # an impedance conductor carries no field: no stiffness there
            tangents = []
            for block in blocks:
                tangent = np.zeros(block.weights.shape + (2, 2), dtype=np.complex128)
                tangent[..., 0, 0] = np.where(solved[block.elements], nu_xx[block.elements], 0.0)[:, None]
                tangent[..., 1, 1] = np.where(solved[block.elements], nu_yy[block.elements], 0.0)[:, None]
                tangents.append(tangent)
            curl = assemble_curl_tangent(blocks, tangents, n_dofs).tocsr()
            if not self._axisymmetric:   # the A / r term anchors every axisymmetric region
                system.check_anchors(curl.real[free][:, free].tocsr())
            self._kept_curl = (np.array(nu_xx), np.array(nu_yy), np.array(free), curl)
        operator = (curl + 1j * self.omega * block_mass(blocks, sigma_eddy, n_dofs)).tocsr()
        self._surface_matrices = self._surface_terms(surface)
        if self._surface_matrices:   # pattern_sum: every stored entry kept (the factor plan sees one pattern)
            operator = pattern_sum([operator, *self._surface_matrices.values()])
        rows = operator[free]
        conductors, loads = [], {}
        for coil in self.coils:
            if coil.conductor != 'solid':
                continue
            conducting = np.where(coil.elements, sigma_eddy, 0.0)
            if not conducting.any():
                raise ValueError(f"{self._label()}: solid conductor '{coil.name}' has no conducting free element "
                                 '(sigma_dc > 0)')
            radius_power = int(self._axisymmetric)   # E = v / r - j omega A_phi axisymmetric
            if self._axisymmetric:
                corners = self.domain.mesh.points[self.domain.mesh.triangles[conducting > 0.0]][..., 0]
                if (corners <= self._axis_tolerance).any():
                    raise NotImplementedError(
                        f"{self._label()}: solid conductor '{coil.name}' touches the axis, where its applied field v / "
                        'r is singular (no finite loop voltage drives a ring of zero radius): keep the conductor off '
                        'the axis or make it a stranded coil')
            load = block_load(blocks, self._point_values(conducting, radius_power), n_dofs)
            conductance = quadrature_integral(blocks, self._point_values(conducting, 2 * radius_power))
            free_load = load[free]
            positions = np.flatnonzero(free_load != 0.0)
            value = coil.value if coil.drive == 'current' or not self._axisymmetric else coil.value / (2.0 * math.pi)
            conductors.append(ConductorRow(coil.name, positions, free_load[positions], coil.drive, value,
                                           float(conductance), complex(load[fixed] @ fixed_values)))
            loads[coil.name] = load
        self._host = _FEMHostSystem(free, fixed, fixed_values, rows[:, free].tocsr(), rows[:, fixed] @ fixed_values,
                                    tuple(conductors), loads, nu_xx, nu_yy, sigma, sigma_eddy, held | excluded)
        self._operator_revision += 1
        self._host_dirty = False

    def _surface_terms(self, surface) -> dict:
        """Feature name -> CSR on the solve numbering of every thin layer (at this frequency), gap and impedance
        boundary; {} without layers."""
        if surface is None:
            return {}
        dofs, split = self.system.dofs, surface.split
        element_dofs = dofs.element_dofs if split is None else split.element_dofs
        matrices = {}
        for item in self._layers:
            if isinstance(item, ThinLayer):
                matrices[item.name] = layer_matrix(dofs, split, item, self.omega, self._axisymmetric)
            elif isinstance(item, ThinGap):
                matrices[item.name] = gap_matrix(dofs, element_dofs, surface.n_dofs, item, self._axisymmetric,
                                                 self._axis_tolerance)
            else:
                matrices[item.name] = impedance_matrix(dofs, element_dofs, surface.n_dofs, item, self.omega,
                                                       self._axisymmetric)
        return matrices

    def _solve(self):
        """One complex solve of the bordered system (RecycledFactor); stores the solve-numbering dof values (window
        dofs, then sheet copies), the full-mesh A (window side of each sheet) and the solid conductors' v_k."""
        host = self._host
        system = self.system
        n_dofs = system.dofs.n_dofs if self._surface is None else self._surface.n_dofs
        solved = system.window_elements
        if self._surface is not None:
            solved = solved & ~self._surface.excluded
        density = np.where(solved, _host(self.fields.J_coupled) + _host(self.fields.J_applied_re)
                           + 1j * _host(self.fields.J_applied_im), 0.0)
        loads = block_load(self._blocks, self._point_values(density), n_dofs)
        matrix, rhs = bordered_system(host.matrix_free, loads[host.free] - host.lift, host.conductors, self.omega)
        solution = self._factor.solve(matrix, rhs, self._operator_revision)
        n_free = host.free.size
        potential = np.empty(n_dofs, dtype=np.complex128)
        potential[host.fixed] = host.fixed_values
        potential[host.free] = solution[:n_free]
        border = iter(solution[n_free:])
        self._conductor_drives = {conductor.name: complex(next(border)) if conductor.drive == 'current'
                                  else conductor.value for conductor in host.conductors}
        self._potential = potential
        self.values = system.full_values(potential[:system.dofs.n_dofs])
        self._n_harmonic_solves += 1

    def _publish(self):
        """Per-element phasor state (A at the centroid, element means of B, E, the loss and energy densities), the
        power / loss integrals and the nodal B of the display."""
        host = self._host
        system = self.system
        blocks = self._blocks
        count = self.domain.mesh.n_elements
        window = system.window_elements
        # held elements: B of the interpolated psi / r only; impedance conductors (in host.held) carry no field
        active = np.where(window & ~host.held, 1.0, 0.0)
        drive = np.zeros(count, dtype=np.complex128)
        for coil in self.coils:
            if coil.name in self._conductor_drives:
                drive[coil.elements] = self._conductor_drives[coil.name]
        flux = quadrature_flux_density(blocks, self._potential)
        point_potential = quadrature_values(blocks, self._potential)
        applied = self._point_values(drive, int(self._axisymmetric))
        field_E = [field - 1j * self.omega * value for field, value in zip(applied, point_potential)]
        q_eddy, q_magnetic, w_mag, power = [], [], [], []
        for block, block_flux, block_E in zip(blocks, flux, field_E):
            elements = block.elements
            weight = active[elements][:, None]
            flux_x2, flux_y2 = np.abs(block_flux[..., 0]) ** 2, np.abs(block_flux[..., 1]) ** 2
            nu_xx, nu_yy = host.nu_xx[elements][:, None], host.nu_yy[elements][:, None]
            q_eddy.append(0.5 * host.sigma_eddy[elements][:, None] * np.abs(block_E) ** 2)
            q_magnetic.append(0.5 * self.omega * weight * (nu_xx.imag * flux_x2 + nu_yy.imag * flux_y2))
            w_mag.append(0.25 * weight * (nu_xx.real * flux_x2 + nu_yy.real * flux_y2))
            power.append(weight * (nu_xx * flux_x2 + nu_yy * flux_y2))
        self._power = complex(quadrature_integral(blocks, power))
        self._eddy_power = quadrature_integral(blocks, q_eddy)
        self._element_potential_integrals = element_integrals(blocks, point_potential, count)
        safe = np.where(self._measure > 0.0, self._measure, 1.0)
        mean_flux = element_integrals(blocks, flux, count) / safe[:, None]
        mean_flux *= active[:, None]
        J_conduction = host.sigma_eddy * element_integrals(blocks, field_E, count) / safe
        centroid = np.where(window, self.values[system.full.element_dofs] @ lagrange_basis(self.order, CENTROID)[0][0],
                            0.0)
        J_total = (_host(self.fields.J_coupled) + _host(self.fields.J_applied_re) + 1j * _host(self.fields.J_applied_im)
                   + J_conduction)
        values = {'A_re': centroid.real, 'A_im': centroid.imag, 'A_abs': np.abs(centroid),
                  'B_x_re': mean_flux[:, 0].real, 'B_x_im': mean_flux[:, 0].imag,
                  'B_y_re': mean_flux[:, 1].real, 'B_y_im': mean_flux[:, 1].imag,
                  'B_abs': np.sqrt(np.sum(np.abs(mean_flux) ** 2, axis=1)),
                  'J_conduction_re': J_conduction.real, 'J_conduction_im': J_conduction.imag,
                  'J_total_re': J_total.real, 'J_total_im': J_total.imag, 'J_total_abs': np.abs(J_total),
                  'q_eddy': element_integrals(blocks, q_eddy, count) / safe,
                  'q_magnetic': element_integrals(blocks, q_magnetic, count) / safe,
                  'w_mag': element_integrals(blocks, w_mag, count) / safe}
        xp = self.xp
        for name, array in values.items():
            xp.copyto(getattr(self.fields, name), xp.asarray(array, dtype=DTYPE))
        self._surface_values = {}
        for layer in self._layers:
            loss, energy = surface_loss_and_energy(self._surface_matrices[layer.name], self._potential, self.omega)
            self._surface_values[layer.name] = (None if isinstance(layer, ThinGap) else loss, energy)
        split = None if self._surface is None else self._surface.split
        self._nodal_flux = system.nodal_flux_density(self._potential, None if split is None else split.dofs)
