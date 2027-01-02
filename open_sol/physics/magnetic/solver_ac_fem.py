"""magnetic_fields_ac on a triangle mesh (MagneticACFEMPhysics): complex Lagrange P1 / P2 A (planar A_z, axisymmetric
A_phi) of curl(nu curl A) + j omega sigma A = J in B-space on the window elements (displacement_current: sigma + j
omega eps0 eps_dc), on the curl quadrature and the constraints of system_fem.MagneticFEMSystem; solid conductors as
bordered circuit rows (circuit.py), one complex host factor per operator through the 'linear' sparse_direct role.
State per element (D12), display by fem_field. Saturating materials (ac_nonlinear): 'effective_curve' (fixed point on
ln nu_eff of the J_s / bh_curve elements) or 'small_signal' (the full in-plane differential reluctivity tensor of a
magnetostatics bias on the same mesh). Moving conductors (add_moving_conductor, motion2d; prescribed speed, Eulerian):
J = sigma (E + e) with the motional EMF e of v x B, the nonsymmetric C joins the operator (complex LU).
Open space beyond window faces (set_bem_exterior): it carries no current and no wave, so its boundary-element block is
the real symmetric one of magnetostatics at every frequency (built once), planar closed at a return distance R
(system_fem header, closed exterior): A = 0 at R, where a net current returns. The operator stays complex symmetric and
the net current, induced, circuit- or voltage-driven, is an outcome of the solve. Axisymmetric: the block of A_phi on
rings (per radian) as it is, ring currents close on themselves (no net current, no R; energy of all space).
Passive metal and sheets in a planar applied field: every connected piece has a v of its own that holds its net current
at 0 (passive_pieces.py), one bordered row each after the coils'.
Superconductors (setting superconductivity, london.py): the real London term S A, S = 1 / (mu0 lambda^2), joins the eddy
term of the elements with london_depth and of thin layers; their kinetic energy is counted beside the magnetic one."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, MU0, TRIANGLE_MESH
from ...core.model_check import model_check_of
from ...core.solver_base import quasi_static_step
from ...fem.assembly import CsrAccumulator, pattern_sum
from ...fem.dofs import on_elements
from ...fem.elements import lagrange_basis
from ...fem.indicators import lagrange_at
from ...fem.magnetostatics import (assemble_curl_tangent, block_load, block_mass, element_integrals,
                                   quadrature_flux_density, quadrature_integral, quadrature_values)
from ...fem.mesher import window_inset
from ...fem.renderer import FEMFieldRenderer
from ...solvers.direct_estimates import runtime_size_issue
from ...solvers.sparse_direct import SparseDirectSolver
from .circuit import (CIRCUIT_DRIVE, COIL_RESULT_KEYS, ConductorRow, RecycledFactor, add_to_cells,
                      bordered_system, coil_drive, coil_result_values, stranded_resistance, triangle_size_issue,
                      tune_circuit)
from .ac_nonlinear import (EFFECTIVE_CURVE, SMALL_SIGNAL, bias_text, bind_bias_source, check_settings,
                           effective_curves, effective_iteration, loss_factor, run_effective_loop)
from .core_loss import CoreLossRegion, CoreLossSet, peak_flux_density
from .displacement import absolute_permittivity, out_of_plane_permittivity, permittivity_columns
from .fields import AC_FIELD_NAMES
from .homogenization import (LAMINATION_NORMALS_2D, LaminationRegion, homogenized_reluctivities,
                             litz_resistance_factor, litz_winding)
from .london import (LONDON_ARRAY, kinetic_scalars, layer_stiffness, london_stiffnesses,
                     refuse_stranded_superconductor, refuse_superconductors)
from .materials import (CONDUCTIVITY_ARRAYS, MAGNETIC_AC_SCHEMA, MAGNETIZATION_SCALE_ARRAY, PERMEABILITY_ARRAYS,
                        PERMITTIVITY_ARRAYS, SATURATION_ARRAY, check_conductivity, check_magnetic_loss,
                        check_vacuum_layer)
from .motion2d import bind_region, motion_terms, moving_conductor_2d, record_outputs, region_scalars, still_parts
from .passive_pieces import (AC_CURE, LoosePieces, image_nodes, isolated_numbers, passive_pieces,
                             window_edge_nodes)
from .saturation import bh_curve
from .renderer import MAGNETIC_AC_FIELD_INFOS
from .solver import REMEDY_TEXT
from .solver_fem import DISCRETIZATIONS, NET_CURRENT_TOLERANCE, ElementFields, TriangleMagneticBase, _host
from .system_fem import CENTROID, MagneticFEMSystem, exterior_return_distance
from .thin_layers import (LAYER_BACKINGS, ImpedanceBoundary, ThinGap, ThinLayer, blocks_matrix, extended_constraints,
                          gap_matrix, impedance_blocks, interface_edges, kinetic_blocks, layer_blocks, split_blocks,
                          split_sheet_dofs, surface_heat, surface_loss_and_energy, window_edge_sides)
from .windings import LOSS_CHUNK, CoilSuperposition, DrivenFields, add_products, add_resistance, anti_hermitian_loss

NODAL_FIELDS = ('A_re', 'A_im', 'A_abs', 'B_x_re', 'B_x_im', 'B_y_re', 'B_y_im', 'B_abs')   # fem_field: nodal values


@dataclass(eq=False)
class FEMACCoilRegion:
    """Runtime object of an AC coil on triangles: host bool window elements, 'stranded' / 'solid', drive, complex value
    (current [A]; voltage V/m planar, V axisymmetric), turns, fill factor, cross-section area (r-z area) [m^2],
    mirror_factor (2 per model mirror plane it reaches: its image joins it, stranded in series, solid in parallel),
    winding ('uniform' / 'litz', homogenization.py) and the litz strand radius [m]. value is live: harmonic_losses sets
    it (show_fields), nothing else may."""
    name: str
    elements: np.ndarray
    conductor: str
    drive: str
    value: complex
    turns: int
    fill_factor: float
    area: float
    mirror_factor: float = 1.0
    winding: str = 'uniform'
    strand_radius: float = 0.0


@dataclass(eq=False)
class CircuitDevice:
    """Port target of a coil with drive 'circuit' (core.circuit sets circuit_current, the complex current of the
    unfolded coil [A] that the external circuit solved; the coil region itself stays frozen)."""
    name: str
    circuit_current: complex = 0j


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
class _PassiveMetal:
    """The isolated passive pieces of one assembly: count, piece per mesh element (n_elements,) and per dof of the thin
    layers and walls on the solve numbering (n_dofs,) (-1: none), ConductorRow per piece."""
    count: int
    elements: np.ndarray
    dofs: np.ndarray
    rows: tuple

    def element_drives(self, drives) -> np.ndarray:
        """(..., n_elements) v of every element from (..., count) v per piece."""
        return np.where(self.elements >= 0, drives[..., self.elements], 0.0)

    def surface_potential(self, potential, drives, omega) -> np.ndarray:
        """(..., n_dofs) A - v / (j omega) on the sheets and walls: what their admittance blocks act on."""
        return potential - np.where(self.dofs >= 0, drives[..., self.dofs], 0.0) / (1j * omega)


@dataclass(frozen=True, eq=False)
class _FEMHostSystem:
    """Host arrays of one assembly: free / fixed window dofs and fixed values, the eliminated complex matrix and the
    lifting of the fixed values (both on the solve's unknowns: P^T .. P with periodic pairs), conductor rows with their
    full window load g (current evaluation), per-element complex reluctivities (nu_xy: the off-diagonal entry of a
    small-signal tensor, None without one), conductivities (raw and eddy: 0 in held and stranded elements), the held
    mask (held regions and impedance-boundary conductors: no field there) and the absolute permittivity eps0 eps_dc of
    the elements carrying displacement current (the eddy elements; None with displacement_current off); london: the
    London stiffness 1 / (mu0 lambda^2) of the superconducting eddy elements (0 elsewhere; None without any). passive:
    the isolated passive pieces (None without any); their rows follow the coils' in `conductors`."""
    free: np.ndarray
    fixed: np.ndarray
    fixed_values: np.ndarray
    matrix_free: object
    lift: np.ndarray
    conductors: tuple
    conductor_loads: dict
    nu_xx: np.ndarray
    nu_yy: np.ndarray
    nu_xy: object
    sigma: np.ndarray
    sigma_eddy: np.ndarray
    held: np.ndarray
    permittivity: np.ndarray | None = None
    london: np.ndarray | None = None
    passive: _PassiveMetal | None = None

    @property
    def coil_rows(self) -> tuple:
        """The ConductorRows of the solid coils (without the passive pieces')."""
        return self.conductors if self.passive is None else self.conductors[:-self.passive.count]

    def admittivity(self, omega) -> np.ndarray:
        """sigma_eddy + j omega eps0 eps_dc - j S / omega per element (sigma_eddy itself without the last two)."""
        return _admittivity(omega, self.conduction(omega), self.permittivity)

    def conduction(self, omega) -> np.ndarray:
        """The part of it that moves charge carriers: sigma_eddy - j S / omega."""
        return self.sigma_eddy if self.london is None else self.sigma_eddy - 1j / omega * self.london


def _admittivity(omega, conduction, permittivity):
    return conduction if permittivity is None else conduction + 1j * omega * permittivity


class MagneticACFEMPhysics(CoilSuperposition, TriangleMagneticBase):
    """curl(nu curl A) + j omega sigma A = J at one frequency on a fem.domain.TriangleDomain (window elements; the PML
    layer ring holds the window field at the clamped position): host complex factor of the eliminated, bordered
    system, GMRES on the old factor after an operator change; per unit z length or whole rings (x 2 pi)."""

    type_label = 'magnetic_fields_ac'
    material_schema = dict(MAGNETIC_AC_SCHEMA)
    _probe_component = 'A_abs'
    _element_field_names = AC_FIELD_NAMES
    _rendered_materials = ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx')
    _flux_jumps = dict.fromkeys((*(name for name in NODAL_FIELDS if name.startswith('B_')), 'w_mag', 'q_magnetic',
                                 'mu_dc_xx', 'mu_dc_yy'), ('mu', 'curve', 'saturation', 'sheet'))

    def __init__(self, domain, frequency: float, axisymmetric: bool = False, discretization: str = 'quadratic',
                 host_solver=None, nonlinearity: str = 'none', bias_physics=None, nonlinear_tolerance: float = 1e-6,
                 nonlinear_max_iterations: int = 50, nonlinear_relaxation: float = 0.5, displacement: bool = False,
                 superconductivity: bool = False):
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self.type_label}: MagneticACFEMPhysics needs a triangle mesh (fem TriangleDomain); a '
                             'tensor grid uses MagneticACPhysics')
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency > 0 Hz, got {frequency}')
        if discretization not in DISCRETIZATIONS:
            raise ValueError(f"discretization must be one of {', '.join(DISCRETIZATIONS)}, got {discretization!r}")
        self.frequency = float(frequency)
        self.omega = 2.0 * math.pi * self.frequency
        self.displacement = bool(displacement)   # sigma + j omega eps0 eps_dc in the eddy elements
        self.superconductivity = bool(superconductivity)   # the London term of the elements with london_depth
        self._axisymmetric = bool(axisymmetric)
        self.order = DISCRETIZATIONS[discretization]
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver)
        self.system = None
        self.circuit = None          # external circuit coupling (core.circuit.FieldCircuit), None without one
        self.nonlinearity = check_settings(self.type_label, nonlinearity, bias_physics)
        # BiasedSolver: the bias physics name while small_signal (the stationary study binds it), else None
        self.bias_physics = bias_physics if self.nonlinearity == SMALL_SIGNAL else None
        self.picard = (effective_iteration(lambda: f'{self._label()} effective permeability', lambda: self.name,
                                           nonlinear_tolerance, nonlinear_max_iterations, nonlinear_relaxation)
                       if self.nonlinearity == EFFECTIVE_CURVE else None)
        self.runtime_warnings = []   # append-only (unconverged effective-curve loops); the studies log new ones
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
        self._core_losses = CoreLossSet(mesh.n_elements, self._label())
        self.coils = []
        self.laminations = []        # homogenization.LaminationRegion (laminated_core features)
        self._circuit_devices = {}   # coil name -> CircuitDevice of the coils with drive 'circuit'
        self._bordered = None        # bordered host matrix of the last solve (circuit_solve)
        self.probes = []             # (FieldProbe, node)
        self.values = np.zeros(self.system.full.n_dofs, dtype=np.complex128)   # full-mesh A of the last solve
        self._potential = None       # window dof values of the last solve
        self._host = None
        self._host_dirty = True
        self._source_dirty = True
        self._operator_revision = 0
        self._conductor_drives = {}
        self._piece_drives = np.zeros(0, dtype=np.complex128)   # v of the isolated passive pieces (last solve)
        self._nodal_flux = None      # full-mesh (n_dofs, 2) complex nodal B
        self._element_potential_integrals = None   # int A dV per element (linkage)
        self._power = 0.0            # int B* . nu B dV of the active elements (per radian when axisymmetric)
        self._eddy_power = 0.0       # int q_eddy dV (per radian)
        self._electric_energy = 0.0  # (1/4) int eps0 eps_dc |E|^2 dV (per radian), displacement_current only
        self._kinetic_energy = 0.0   # of the supercurrents (per radian), thin layers included; superconductivity only
        self.kinetic_inductance = None   # (n, n) of the last impedance_matrix, superconductivity only
        self._n_harmonic_solves = 0
        self._kept_curl = None       # (nu_xx, nu_yy, nu_xy, free dofs, curl CSR) of the last host build
        self._bh_curves = []         # (host bool element mask, saturation.BHCurve) of effective_curve, later wins
        self._effective = None       # ac_nonlinear.EffectiveCurves of the saturating elements, None: none
        self._effective_state = None   # ln nu_eff (k,) of those elements (the loop state, warm start)
        self._nonlinear_stale = True
        self._bias = None            # small_signal: (bias solver, its revision, elements, (k, 3) pairs) once bound
        self._layers = []            # thin_layers ThinLayer / ThinGap / ImpedanceBoundary, in apply order
        self._layer_faces = {}       # outer face -> feature name of a one-sided layer / impedance boundary on it
        self._surface = None         # _SurfaceLayout of the layers (built with the first host system after them)
        self._surface_matrices = {}  # feature name -> CSR of the last host build (the split numbering)
        self._surface_values = {}    # feature name -> (loss, energy) of the last solve (per radian when axisymmetric)
        self._surface_blocks = []    # thin_layers.SurfaceBlocks of the lossy layers (sheets, impedance) of that build
        self._surface_density = None   # per-element float32 [W/m^3] of their loss (surface_loss_density), None: none
        self.moving = []             # motion2d.MovingConductor2D regions (add_moving_conductor)
        self._motion_parts = []      # motion2d.MotionPart of the last host build ([] without a moving region)
        self._still_parts = []       # motion2d.still_parts of the still moving regions (outputs only)
        self.bem_faces = frozenset()   # window faces of the BEM exterior (set_bem_exterior)
        self.return_distance = None    # [m], where its net current returns (axisymmetric: None, there is none)
        self._exterior_energy = 0.0    # (1/4) c Re (A - g)^H D' (A - g) [J/m; J / rad] outside the window (last solve)
        self._exterior_current = 0j    # net current [A] of the drawn window (last solve)
        self._net_current_warned = False

    def _infinite_changed(self) -> None:
        """The system's blocks (and their measures) were rebuilt for an infinite-element layer: rebuild the host."""
        self._measure = self.system.element_measure
        self._area = self.system.element_area
        self._kept_curl = None
        self._host_dirty = True

    def finalize(self) -> None:
        """Assemble the host system early: a non-positive permeability, a floating region or an oversized system fails
        before the first solve; so does a coil with drive 'circuit' that no external circuit names."""
        unbound = [name for name in self._circuit_devices
                   if self.circuit is None or not self.circuit.drives(self._circuit_devices[name])]
        if unbound:
            raise ValueError(f"{self._label()}: coil(s) {', '.join(unbound)} have drive 'circuit' but no "
                             'external_circuit feature names them')
        self._refresh_nonlinear()
        self._build_host()   # small_signal: still without the bias (bound later by the stationary study)

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & (PERMEABILITY_ARRAYS | CONDUCTIVITY_ARRAYS
                    | {'mu_dc_loss', SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY}) or (
                        self.displacement and not names.isdisjoint(PERMITTIVITY_ARRAYS)) or (
                            self.superconductivity and LONDON_ARRAY in names):
            self._host_dirty = True
            if self.circuit is not None:
                self.circuit.forget_tuning()
        if names & (PERMEABILITY_ARRAYS | {SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY}):
            self._nonlinear_stale = True

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated B-H curve [(H [A/m], B [T]), ...] (saturation.bh_curve rules) on the masked window elements of an
        'effective_curve' solve (mu_dc ignored there but for the loss tangent); a later curve wins shared elements.
        False (nothing added) when the mask covers no window element; ValueError for another nonlinearity."""
        if self.nonlinearity != EFFECTIVE_CURVE:
            raise ValueError(f"{self._label()}: a B-H curve needs ac_nonlinearity 'effective_curve' (got "
                             f"'{self.nonlinearity}')")
        curve = bh_curve(rows, np)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.system.window_elements
        if not elements.any():
            return False
        self._bh_curves.append((elements, curve))
        self._nonlinear_stale = True
        self._host_dirty = True
        return True

    def bind_bias(self, physics_by_name) -> list:
        """BiasedSolver (small_signal): the differential reluctivity tensors of the bias physics' saturating elements
        at its latest solve (ac_nonlinear.bind_bias_source: same mesh); the next step rebuilds the operator."""
        bias, elements, flux, pairs = bind_bias_source(self, physics_by_name, 2)
        if bool(getattr(bias, 'axisymmetric', False)) != self._axisymmetric:
            raise ValueError(f"{self._label()}: bias_physics '{self.bias_physics}' and this physics differ in geometry "
                             '(planar / axisymmetric)')
        self._bias = (bias, bias.bias_revision(), elements, pairs)
        self._host_dirty = True
        if self.circuit is not None:
            self.circuit.forget_tuning()
        return [('info', bias_text(f"'{self.bias_physics}'", elements.size, flux))]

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
        """Host system when dirty, the harmonic solve (the effective_curve loop when elements saturate) and the
        published fields; small_signal raises unless the current bias is bound."""
        if self.nonlinearity == SMALL_SIGNAL:
            self._check_bias()
        self._refresh_nonlinear()
        if self._effective is not None:
            self._solve_effective()
        elif self.harmonics is not None:
            self.harmonics.run(self)   # ends on the operator and the fields of the fundamental
        else:
            tune_circuit(self, self._port_operator)
            self.build_operator()
            self._solve()
        self._publish()
        if self.harmonics is not None:
            self.harmonics.publish(self)
        self._source_dirty = False

    def build_operator(self) -> None:
        """The host system of the present materials and frequency, when anything changed."""
        if self._host_dirty or self.system.operator_dirty:
            self._build_host()

    def _port_operator(self) -> _FEMHostSystem:
        """The host system of the present frequency, ready for circuit_solve without a field solve."""
        self.build_operator()
        host = self._host
        self._bordered, _ = bordered_system(host.matrix_free, np.zeros(host.matrix_free.shape[0]), host.conductors,
                                            self.omega)
        return host

    def _check_bias(self) -> None:
        """RuntimeError unless bind_bias ran after the bias physics' latest solve."""
        if self._bias is None:
            raise RuntimeError(f"{self._label()}: ac_nonlinearity 'small_signal' needs the stationary study, which "
                               f"solves bias_physics '{self.bias_physics}' first and binds its field")
        if self._bias[0].bias_revision() != self._bias[1]:
            raise RuntimeError(f"{self._label()}: bias_physics '{self.bias_physics}' was solved again after the bind: "
                               'the small-signal operator would use a stale bias')

    def _refresh_nonlinear(self) -> None:
        """effective_curve: the saturating elements (ac_nonlinear.effective_curves: J_s > 0 with mu_dc > 1, or a B-H
        table); the loop state restarts at B = 0 when that set changes."""
        if self.nonlinearity != EFFECTIVE_CURVE or not self._nonlinear_stale:
            return
        self._nonlinear_stale = False
        materials = self.domain.materials
        window = self.system.window_elements
        permeability = np.stack([_host(materials.mu_dc_xx), _host(materials.mu_dc_yy)], axis=1)
        polarization = (_host(materials.saturation_polarization) if SATURATION_ARRAY in materials.property_names()
                        else None)
        scale = (_host(materials.magnetization_scale)
                 if self._bh_curves and MAGNETIZATION_SCALE_ARRAY in materials.property_names() else None)
        curves = effective_curves(window & ~self.system.held_elements(), permeability, polarization,
                                  [mask for mask, _ in self._bh_curves], [curve for _, curve in self._bh_curves],
                                  self._label(), 'element', scale)
        if curves is None or not curves.same_items(self._effective):
            self._effective_state = None if curves is None else curves.initial_log_reluctivity()
        self._effective = curves
        self._host_dirty = True

    def _surface_terms(self, surface) -> tuple:
        """(feature name -> CSR on the solve numbering of every thin layer (at this frequency), gap and impedance
        boundary, the SurfaceBlocks of the lossy ones (sheets and impedance boundaries)); ({}, []) without layers."""
        if surface is None:
            return {}, []
        dofs, split = self.system.dofs, surface.split
        element_dofs = dofs.element_dofs if split is None else split.element_dofs
        matrices, lossy = {}, []
        for item in self._layers:
            if isinstance(item, ThinGap):
                matrices[item.name] = gap_matrix(dofs, element_dofs, surface.n_dofs, item, self._axisymmetric,
                                                 self._axis_tolerance)
                continue
            if isinstance(item, ThinLayer):
                parts = layer_blocks(dofs, split, item, self.omega, self._axisymmetric)
            else:
                parts = impedance_blocks(dofs, element_dofs, item, self.omega, self._axisymmetric)
            matrices[item.name] = blocks_matrix(parts, surface.n_dofs)
            lossy.extend(parts)
        return matrices, lossy

    def _solve_effective(self) -> None:
        """Fixed point on ln nu_eff (ac_nonlinear.run_effective_loop): each iteration builds the operator with the
        state (read by _complex_reluctivities), solves and proposes ln nu_eff at the elements' peak B. The fields are
        the last iterate's solve."""
        curves = self._effective

        def propose(state):   # the state itself, read through self._effective_state
            self._build_host()
            self._solve()
            return np.log(curves.reluctivity(self._peak_flux()[curves.items]))

        run_effective_loop(self, self._effective_state, propose)

    def _peak_flux(self) -> np.ndarray:
        """(n_elements,) sqrt(mean over the curl quadrature of max_t |B(t)|^2) [T] of the last solve (0 off the active
        window)."""
        system = self.system
        count = self.domain.mesh.n_elements
        blocks = self._blocks
        flux = quadrature_flux_density(blocks, self._potential)
        squares = [peak_flux_density((block_flux[..., 0], block_flux[..., 1])) ** 2 for block_flux in flux]
        mean = element_integrals(blocks, squares, count) / np.where(self._measure > 0.0, self._measure, 1.0)
        solved = system.active_elements()
        if self._surface is not None:
            solved = np.where(self._surface.excluded, 0.0, solved)
        return np.sqrt(np.maximum(mean, 0.0)) * solved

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

    def magnetic_stress_fields(self) -> tuple:
        """model.solver_hooks.MagneticStressSolver: ((B_x, B_y), (H_x, H_y)) complex64 PEAK phasors (exp(+j omega t))
        on the backend, planar (x, y) or axisymmetric (r, z) element means (n_elements,) of the last solve, H = nu B
        with the solve's complex reluctivity per element (mu_dc_loss, effective_curve nu_eff, the small-signal tensor
        with its cross term nu_xy); 0 in held and non-window elements; RuntimeError before a solve."""
        host = self._host
        if self._n_harmonic_solves == 0 or host is None:
            raise RuntimeError(f'{self._label()}: the magnetic stress fields need a solve first')
        flux = [_host(getattr(self.fields, f'B_{axis}_re')) + 1j * _host(getattr(self.fields, f'B_{axis}_im'))
                for axis in 'xy']
        field = [host.nu_xx * flux[0], host.nu_yy * flux[1]]
        if host.nu_xy is not None:
            field = [field[0] + host.nu_xy * flux[1], field[1] + host.nu_xy * flux[0]]
        xp = self.xp
        return (tuple(xp.asarray(values, dtype=np.complex64) for values in flux),
                tuple(xp.asarray(values, dtype=np.complex64) for values in field))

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
        magnetic_loss [W/m, W] (time averages, volume elements only; displacement_current: electric_energy [J/m, J];
        superconductivity: london.KINETIC_SCALARS, the kinetic energy not in energy) of the window times
        window_mirror_factor (its images on the model mirror planes; energy with a BEM exterior: with the field
        outside, planar out to return_distance, of the scattered field beside an external field), exterior_current_re /
        _im [A] with a planar BEM exterior (the net current that returns at return_distance, all image planes unfolded),
        per coil COIL_RESULT_KEYS, per TUNED_AT capacitor its value and inductance, per thin layer / impedance boundary
        and per core_loss region <name>_loss [W/m, W];
        with harmonic_losses the losses of the whole period and its own (HarmonicLosses.scalars), else with coils
        winding_loss;
        with moving conductors mechanical_power [W/m, W] (the time average of int v . (J x B) dV over them, x
        window_mirror_factor; eddy_loss holds their full int |J|^2 / (2 sigma) dV) and per region
        motion2d.region_scalars; {} before a solve."""
        if self._n_harmonic_solves == 0:
            return {}
        ring = self._ring() * self.window_mirror_factor
        surface_energy = sum(energy for _, energy in self._surface_values.values())   # magnetic
        values = {'energy': 0.25 * ring * self._power.real + ring * (surface_energy + self._exterior_energy),
                  'eddy_loss': ring * self._eddy_power, 'magnetic_loss': 0.5 * self.omega * ring * self._power.imag}
        if self.displacement:
            values['electric_energy'] = ring * self._electric_energy
        if self.superconductivity:
            values.update(kinetic_scalars(ring * self._kinetic_energy, values['energy']))
        if self.bem_faces and not self._axisymmetric:
            current = 2 ** len(self.system.exterior.planes) * self._exterior_current   # 0 beside an odd plane
            values['exterior_current_re'], values['exterior_current_im'] = current.real, current.imag
        for name, (loss, _) in self._surface_values.items():
            if loss is not None:
                values[f'{name}_loss'] = ring * loss
        for coil in self.coils:
            result = self.coil_results(coil)
            values.update({f'{coil.name}_{key}': result[key] for key in COIL_RESULT_KEYS})
        values.update({f'{region.name}_loss': region.loss for region in self._core_losses.regions})
        if self.circuit is not None:
            values.update(self.circuit.tuned_scalars())
        if self.moving:
            values['mechanical_power'] = self.window_mirror_factor * sum(region.power for region in self.moving)
            values.update(region_scalars(self.moving, self.mirror_faces, self.domain.mesh.window,
                                         self._axisymmetric))
        if self.harmonics is not None:   # the means over the period in place of the fundamental's
            values.update(self.harmonics.scalars(self.coils))
        elif self.coils:
            values['winding_loss'] = self.winding_loss()
        return values

    def work_counters(self) -> dict:
        """Solves (and the effective_curve loop's nonlinear_* counters once it ran); factorisations / recycled GMRES
        are the 'linear' role's record, or added here for a private (script) solver."""
        counters = {'solves': self._n_harmonic_solves}
        if self.picard is not None and self.picard.n_runs:
            counters.update(self.picard.work_counters())
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_summary(self):
        """One log line: back end, unknowns, circuit rows, solves, factorisations and recycled solves."""
        if self._host is None:
            return None
        n_rows = sum(1 for conductor in self._host.conductors if conductor.drive == 'current') + (
            0 if self.circuit is None else self.circuit.n_rows)
        solver = self.host_solver
        return (f'{solver.back_end} P{self.order} triangles at {self.frequency:.4g} Hz, {self._host.free.size:,} '
                f'unknowns + {n_rows} circuit rows, {self._n_harmonic_solves} solves, '
                f'{solver.n_factorizations} factorisations, {solver.n_recycled_solves} recycled '
                f'({solver.total_recycled_iterations} GMRES iterations)')

    # --- magnetics API (the definition callbacks on triangles) ---------------
    def set_external_field(self, B_x: float, B_y: float) -> None:
        """Uniform applied flux density amplitude [T] at phase 0 on the window-edge dofs of the faces that are no model
        mirror plane (as magnetostatics: the reference point on every odd plane, a misfitting field raises); with a BEM
        exterior it applies at infinity and no face is held."""
        self.system.set_external_field(B_x, B_y, self.mirror_faces)

    def set_bem_exterior(self, faces, max_boundary_dofs=None, return_distance=None) -> None:
        """Unbounded air beyond the window faces `faces` (MagneticFEMSystem.set_bem_exterior), planar closed at
        return_distance [m] (None: system_fem.DEFAULT_RETURN_DISTANCE): a net current of the model returns there, A
        counts from 0 there. Axisymmetric: x_hi and any y faces, no return distance (a value raises), A from 0 at
        infinity. After set_mirror_faces; ValueError for a mirror plane among the faces and with displacement_current
        (its waves would leave the window; the block is quasi-static)."""
        opened = self._open_faces(faces)
        if self.displacement:
            raise ValueError(f'{self._label()}: a BEM exterior is quasi-static empty space (no displacement current, '
                             'no radiation) and needs displacement_current off')
        distance = exterior_return_distance(return_distance, self._axisymmetric, self._label())
        self.system.set_bem_exterior(faces, max_boundary_dofs, distance)
        self.bem_faces = opened
        self.return_distance = distance
        self._kept_curl = None
        self._host_dirty = True

    def refuse_exterior_bodies(self) -> None:
        """ValueError when anything but air lies on a BEM exterior face: the force DENSITY of the Maxwell force
        couplings takes an element's own stress there, not the outside one."""
        if not self.bem_faces:
            return
        if self._host is None or self._host_dirty:
            self._refresh_nonlinear()
            self._build_host()
        host = self._host
        owners = np.unique(self._edge_owners(self._exterior_edges()))
        matter = host.held[owners]
        for reluctivity in (host.nu_xx, host.nu_yy):
            matter = matter | (np.abs(MU0 * reluctivity[owners] - 1.0) > 1e-12)
        if matter.any():
            raise ValueError(f'{self._label()}: a magnetic body or fixed potential region lies on a BEM exterior face, '
                             'where the Maxwell force coupling cannot read the stress outside it: keep one element '
                             'layer of air there')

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
                 fill_factor: float = 1.0, winding: str = 'uniform', strands: int = 1,
                 strand_diameter: float = 0.0) -> FEMACCoilRegion:
        """Stranded coil (J = turns * I / area, I = current e^(j phase deg)) or solid conductor (circuit row: drive
        'current' prescribes I, 'voltage' the loop voltage, V/m planar, V axisymmetric), as on tensor meshes; drive
        'circuit' (either conductor): an external circuit sets the current through the port protocol of core.circuit
        (circuit_ports). A stranded winding 'litz' is homogenized (MagneticACPhysics.add_coil)."""
        drive, value = coil_drive(name, conductor, drive, current, voltage, phase, turns, fill_factor,
                                  allow_circuit=True)
        if any(coil.name == name for coil in self.coils):
            raise ValueError(f"{self._label()}: duplicate coil name '{name}'")
        elements = self._element_mask(mask, f"coil '{name}'")
        area = float(self._area[elements].sum())
        if not area > 0.0:
            raise ValueError(f"coil '{name}' selects no window element")
        fill, strand_radius = litz_winding(name, conductor, winding, turns, strands, strand_diameter, fill_factor,
                                           area, model_check_of(self.domain))
        coil = FEMACCoilRegion(name, elements, conductor, drive, value, int(turns), fill, area,
                               self._coil_mirror_factor(name, self._coil_touched_faces(elements), conductor == 'solid'),
                               winding, strand_radius)
        if drive == CIRCUIT_DRIVE:
            self._circuit_devices[name] = CircuitDevice(name)
        elif conductor == 'stranded':
            density = coil.turns * value / area
            self.fields.J_applied_re += self.xp.asarray(np.where(elements, density.real, 0.0), dtype=DTYPE)
            self.fields.J_applied_im += self.xp.asarray(np.where(elements, density.imag, 0.0), dtype=DTYPE)
        self.coils.append(coil)
        self._host_dirty = True   # stranded elements lose their eddy currents, solid ones add a circuit row
        self._source_dirty = True
        return coil

    def add_lamination(self, name: str, mask, normal: str, stacking_factor: float,
                       thickness: float) -> LaminationRegion:
        """Laminated core on the masked window elements (as MagneticACPhysics.add_lamination)."""
        if normal not in LAMINATION_NORMALS_2D:
            raise ValueError(f"laminated core '{name}': normal must be one of {LAMINATION_NORMALS_2D}, got {normal!r}")
        elements = self._element_mask(mask, f"laminated core '{name}'")
        if not elements.any():
            raise ValueError(f"laminated core '{name}' selects no window element")
        region = LaminationRegion(name, elements, normal, float(stacking_factor), float(thickness))
        self.laminations.append(region)
        self._host_dirty = True
        return region

    def add_moving_conductor(self, name, mask, motion='translation', velocity=(0.0, 0.0), centre=(0.0, 0.0),
                             speed=0.0, max_peclet=1.0, check_invariance=True, stabilization='none',
                             dynamics='prescribed'):
        """Prescribed rigid motion of the conductor on the masked window elements (motion2d, Eulerian: J = sigma (E +
        (v x B) . e_out) there, the steady state of a body moving at constant speed through the time-harmonic field):
        planar 'translation' at velocity (v_x, v_y) [m/s] or 'rotation' about the z axis through centre (2,) [m] at
        speed [rpm]; axisymmetric an axial translation (0, v_z), a radial one only overridden (motion2d.bind_region).
        stabilization 'streamline' as motion3d's (max_peclet then warns instead of refusing). Refused at the build
        (_motion_matrix): beside a periodic / sector condition; on a coil, laminated core or litz winding, a held
        region, an impedance-boundary conductor, the infinite-element layer, another moving region, under a thin layer
        / gap / impedance boundary, an element without sigma_dc; an element Peclet number above max_peclet without
        stabilization, a mirror-plane misfit, a
        region visibly not invariant under its motion (unless check_invariance False). The operator turns
        nonsymmetric (complex LU) unless the region stands still (speed 0 / v = 0: no motion term, its loss, force
        and torque still reported)."""
        label = self._label()
        if any(item.name == name for item in (*self.coils, *self.moving)):
            raise ValueError(f"{label}: duplicate coil / moving conductor name '{name}'")
        region = moving_conductor_2d(name, self._element_mask(mask, f"moving conductor '{name}'"), motion, velocity,
                                     centre, speed, max_peclet, label, self._axisymmetric, check_invariance,
                                     stabilization, dynamics)
        if not region.mask.any():
            raise ValueError(f"{label}: moving conductor '{name}' selects no window element")
        self.moving.append(region)
        self._host_dirty = True
        return region

    def impedance_matrix(self, fields=None) -> tuple:
        """(coil names, complex Z [n, n]) by superposition on the kept factor, Z_ij = V_i / I_j of the unfolded coils
        (coil_results' conventions; fields: unit_fields(), solved here when None): every other source off, fixed dofs at
        0; circuit-driven coils count as current-driven, voltage-driven solid conductors are refused. With a planar BEM
        exterior each unit current returns at return_distance: the entries of coils with a net current grow with its
        logarithm, combinations of zero net current do not depend on it. superconductivity: also sets
        kinetic_inductance, the symmetric (n, n) part of Im Z / omega the carriers' kinetic energy holds (london.py;
        same units and mirror rule as Z)."""
        fields = self.unit_fields() if fields is None else fields
        if self.superconductivity:
            # energy of the drawn part per unit unfolded currents, times the images that belong to coil i as in Z
            kinetic = np.zeros((len(self.coils), len(self.coils)))
            if self._host.london is not None:
                passive = [None] * len(self.coils) if fields.passive is None else fields.passive
                supercurrents = np.array([self._superconductor_field(*row)
                                          for row in zip(fields.potential, fields.drives, passive)])
                kinetic += np.real(supercurrents @ supercurrents.conj().T)
            for layer in self._layers:
                if isinstance(layer, ThinLayer) and layer.stiffness:
                    for part in kinetic_blocks(self.system.dofs, self._surface.split, layer, self.omega,
                                               self._axisymmetric):
                        local = self._sheet_potential(fields)[:, part.local]
                        kinetic += np.einsum('aki,kij,bkj->ab', local, part.blocks, local.conj(), optimize=True).real
            self.kinetic_inductance = self._ring() * kinetic * np.array([[coil.mirror_factor] for coil in self.coils])
        return tuple(coil.name for coil in self.coils), self.coil_voltages(fields).T

    def driven_fields(self, currents, steady=False) -> DrivenFields:
        """DrivenFields of the unfolded coil currents (m, coils) [A] on the current operator, everything else off; one
        back-substitution per pattern. steady: the direct-current limit (currents by resistance, no field solved)."""
        host, system = self._host, self.system
        currents = np.asarray(currents, dtype=np.complex128)
        drawn = currents / np.array([coil.mirror_factor if coil.conductor == 'solid' else 1.0 for coil in self.coils])
        index = {coil.name: position for position, coil in enumerate(self.coils)}
        solid = [index[conductor.name] for conductor in host.coil_rows]
        passive = (None if host.passive is None
                   else np.zeros((currents.shape[0], host.passive.count), dtype=np.complex128))
        drives = np.zeros(currents.shape, dtype=np.complex128)
        n_dofs = system.dofs.n_dofs if self._surface is None else self._surface.n_dofs
        potential = np.zeros((currents.shape[0], n_dofs), dtype=np.complex128)
        if steady:
            drives[:, solid] = drawn[:, solid] / np.array([conductor.conductance for conductor in host.coil_rows])
            return DrivenFields(currents, potential, drives, True, passive)
        n_unknowns = host.matrix_free.shape[0]   # the free dofs, or their periodic class roots
        matrix, _ = bordered_system(host.matrix_free, np.zeros(n_unknowns), host.conductors, self.omega)
        for row in range(currents.shape[0]):
            density = np.zeros(self.domain.mesh.n_elements, dtype=np.complex128)
            for position, coil in enumerate(self.coils):
                if coil.conductor == 'stranded':
                    density[coil.elements] += coil.turns * drawn[row, position] / coil.area
            loads = block_load(self._blocks, self._point_values(density), n_dofs)
            rhs = np.concatenate([system.restrict_free(loads[host.free]), drawn[row, solid] / (1j * self.omega),
                                  np.zeros(0 if passive is None else host.passive.count)])
            solution = self._factor.solve(matrix, rhs, self._operator_revision)
            potential[row, host.free] = system.prolong_free(solution[:n_unknowns])
            drives[row, solid] = solution[n_unknowns:n_unknowns + len(solid)]
            if passive is not None:
                passive[row] = solution[n_unknowns + len(solid):]
        return DrivenFields(currents, potential, drives, passive=passive)

    def _sheet_potential(self, fields) -> np.ndarray:
        """(m, n_dofs) what the sheets' and walls' admittance blocks act on (_PassiveMetal.surface_potential)."""
        passive = self._host.passive
        return (fields.potential if passive is None
                else passive.surface_potential(fields.potential, fields.passive, self.omega))

    def _coil_linkages(self, potential) -> np.ndarray:
        """(m, coils) turns int A dA / area of potentials (m, n_dofs): the drawn coil's flux linkage per radian / m."""
        count = self.domain.mesh.n_elements
        linkages = np.empty((potential.shape[0], len(self.coils)), dtype=np.complex128)
        for row, values in enumerate(potential):
            integrals = element_integrals(self._blocks, quadrature_values(self._blocks, values), count)
            linkages[row] = [coil.turns * integrals[coil.elements].sum() / coil.area for coil in self.coils]
        return linkages

    # --- loss forms of driven fields (windings.py) -------------------------------------------------
    @property
    def n_loss_items(self) -> int:
        return self.domain.mesh.n_elements

    def loss_item_mask(self, mask) -> np.ndarray:
        """Host bool per element of a model mask (a material region, a selection)."""
        return np.asarray(to_host(mask), dtype=bool).reshape(-1)

    def loss_items(self) -> np.ndarray:
        """Indices of the elements that can lose power at some frequency: eddy currents, magnetic loss, windings."""
        host = self._host
        lossy = (host.sigma_eddy != 0.0) | (host.nu_xx.imag != 0.0) | (host.nu_yy.imag != 0.0)
        for coil in self.coils:
            lossy |= coil.elements
        return np.flatnonzero(lossy & self.system.window_elements & ~host.held)

    def loss_forms(self, fields, labels, count) -> tuple:
        """(ohmic, magnetic) Hermitian forms (count, m, m) [Ohm/m planar, Ohm axisymmetric] of the drawn elements'
        loss, summed per label (n_elements,) (-1: left out): (1/2) I^H R I, at the current frequency or (steady) for
        direct currents; stranded coils with their resistance, spread as path / sigma_dc."""
        host = self._host
        ring = self._ring()
        patterns = fields.currents.shape[0]
        ohmic = np.zeros((count, patterns, patterns), dtype=np.complex128)
        magnetic = np.zeros_like(ohmic)
        drive = np.zeros((patterns, labels.size), dtype=np.complex128)
        for index, coil in enumerate(self.coils):
            if coil.conductor == 'solid':
                drive[:, coil.elements] = fields.drives[:, index, None]
            else:
                resistance = np.zeros(labels.size)
                resistance[coil.elements] = self._stranded_loss_shares(coil, fields.steady)
                add_resistance(ohmic, labels, resistance, fields.currents[:, index])
        if host.passive is not None:
            drive += host.passive.element_drives(fields.passive)
        active = self.system.window_elements & ~host.held & (labels >= 0)
        eddy = active & (host.sigma_eddy != 0.0)
        cross = np.zeros(labels.size) if host.nu_xy is None else host.nu_xy.imag
        loss = np.stack([host.nu_xx.imag, cross, cross, host.nu_yy.imag], axis=-1).reshape(-1, 2, 2)
        lossy = active & (loss != 0.0).any(axis=(1, 2)) & (not fields.steady)
        for block in self._blocks:
            for start in range(0, block.elements.size, LOSS_CHUNK):
                part = slice(start, start + LOSS_CHUNK)
                elements = block.elements[part]
                conducting, magnetised = np.flatnonzero(eddy[elements]), np.flatnonzero(lossy[elements])
                weights = ring * block.weights[part]
                local = fields.potential[:, block.element_dofs[part]] if not fields.steady else None   # (m, e, n)
                if conducting.size:
                    chosen = elements[conducting]
                    field = np.repeat(drive[:, chosen].T[:, None, :], weights.shape[1], axis=1)
                    if self._axisymmetric:
                        field /= block.points[part][conducting, :, 0][..., None]
                    if local is not None:
                        field -= 1j * self.omega * np.einsum('qn,men->eqm', block.basis, local[:, conducting],
                                                             optimize=True)
                    add_products(ohmic, labels[chosen], field,
                                 (host.sigma_eddy[chosen][:, None] * weights[conducting])[..., None] * field)
                if magnetised.size:
                    chosen = elements[magnetised]
                    flux = np.einsum('eqcn,men->eqcm', block.operator[part][magnetised], local[:, magnetised],
                                     optimize=True)
                    field = self.omega * np.einsum('ecd,eqdm,eq->eqcm', loss[chosen], flux, weights[magnetised],
                                                   optimize=True)
                    shape = (chosen.size, -1, patterns)
                    add_products(magnetic, labels[chosen], flux.reshape(shape), field.reshape(shape))
        return ohmic, magnetic

    def surface_loss_forms(self, fields) -> dict:
        """{name: (m, m) loss form} of the thin layers and impedance boundaries (drawn; not in loss_forms)."""
        if fields.steady:
            return {}
        forms = {}
        potential = self._sheet_potential(fields)
        for layer in self._layers:
            if not isinstance(layer, ThinGap):
                product = potential.conj() @ (self._surface_matrices[layer.name] @ potential.T)
                forms[layer.name] = self._ring() * self.omega * anti_hermitian_loss(product)
        return forms

    def surface_heat_forms(self, fields, items) -> np.ndarray:
        """(items, m, m) the same loss per heated element (surface_loss_density's rule), items all of them."""
        patterns = fields.currents.shape[0]
        forms = np.zeros((items.size, patterns, patterns), dtype=np.complex128)
        if fields.steady:
            return forms
        position = np.full(self.n_loss_items, -1, dtype=np.int64)
        position[items] = np.arange(items.size)
        potential = self._sheet_potential(fields)
        for part in self._surface_blocks:
            local = potential[:, part.local]   # (m, k, dofs)
            product = np.einsum('aki,kij,bkj->kab', local.conj(), part.blocks, local, optimize=True)
            half = 0.5 * self._ring() * self.omega * anti_hermitian_loss(product)
            for side in range(2):
                np.add.at(forms, position[part.heated[:, side]], half)
        return forms

    def surface_heat_items(self) -> np.ndarray:
        """The elements that take the loss of the thin layers and impedance boundaries."""
        return np.unique(np.concatenate([np.zeros(0, dtype=np.int64),
                                         *(part.heated.ravel() for part in self._surface_blocks)]))

    def lossy_layer_names(self) -> tuple:
        return tuple(layer.name for layer in self._layers if not isinstance(layer, ThinGap))

    # --- what harmonic_losses reads and writes (harmonic_losses.py) ---------------------------------
    def _foreign_sources(self) -> bool:
        return bool(self.system.external_field is not None or np.any(self._host.fixed_values != 0.0)
                    or self.xp.any(self.fields.J_coupled != 0.0))

    def show_fields(self, fields) -> None:
        """Take the first pattern of `fields` (solved on the current operator) as the solution, its currents as the
        coils'."""
        self._carry(fields.currents[0])
        density = np.zeros(self.n_loss_items, dtype=np.complex128)
        for coil in self.coils:
            if coil.conductor == 'stranded':
                density[coil.elements] += coil.turns * coil.value / coil.area
        for array, values in ((self.fields.J_applied_re, density.real), (self.fields.J_applied_im, density.imag)):
            array[...] = self.xp.asarray(values, dtype=DTYPE)
        self._potential = fields.potential[0].copy()
        self.values = self.system.full_values(self._potential[:self.system.dofs.n_dofs])
        self._conductor_drives = {coil.name: complex(value) for coil, value in zip(self.coils, fields.drives[0])
                                  if coil.conductor == 'solid'}
        self._piece_drives = np.zeros(0, dtype=np.complex128) if fields.passive is None else fields.passive[0].copy()
        self._n_harmonic_solves += 1

    def _core_blocks(self):
        """(block, rows of its elements in a core_loss region) of the curl quadrature."""
        inside = (self._core_losses.region_of >= 0) & ~self._host.held
        for block in self._blocks:
            rows = np.flatnonzero(inside[block.elements])
            if rows.size:
                yield block, rows

    def core_points(self) -> tuple:
        """(element, weight) of the quadrature points in the core_loss regions [m^2 planar, m^3 axisymmetric]."""
        parts = [(np.repeat(block.elements[rows], block.weights.shape[1]), self._ring() * block.weights[rows].ravel())
                 for block, rows in self._core_blocks()]
        return tuple(np.concatenate(values) for values in zip(*parts))

    def core_point_flux(self, fields) -> np.ndarray:
        """(m, points, 2) B phasors of the patterns at core_points (empty without a core_loss region)."""
        patterns = fields.currents.shape[0]
        parts = [np.einsum('eqcn,men->meqc', block.operator[rows], fields.potential[:, block.element_dofs[rows]],
                           optimize=True).reshape(patterns, -1, 2) for block, rows in self._core_blocks()]
        return np.concatenate([np.zeros((patterns, 0, 2), dtype=np.complex128), *parts], axis=1)

    def publish_losses(self, items, ohmic, magnetic, layer_items, layers, core) -> None:
        """Loss per element [W/m planar, W axisymmetric, drawn] (items, ohmic, magnetic; the thin layers' in their
        heated elements; core: (hysteresis, classical, excess) over all elements, None without) as densities in
        q_eddy, q_magnetic, surface_loss_density and q_core, the last one's regions with their totals."""
        volume = self._ring() * np.where(self._measure > 0.0, self._measure, np.inf)
        xp = self.xp

        def write(array, chosen, power):
            density = np.zeros(volume.size)
            density[chosen] = power / volume[chosen]
            array[...] = xp.asarray(density, dtype=DTYPE)
        write(self.fields.q_eddy, items, ohmic)
        write(self.fields.q_magnetic, items, magnetic)
        if self._surface_density is not None:
            write(self._surface_density, layer_items, layers)
        if core is not None:
            write(self.fields.q_core, slice(None), sum(core))
            regions = self._core_losses.items
            self._core_losses.set_totals(regions, [part[regions] for part in core], self.window_mirror_factor)

    def _superconductor_field(self, potential, drives, passive) -> np.ndarray:
        """sqrt(S dV) E / omega at the quadrature points of the superconducting elements (one vector), E = v / r - j
        omega A of the dof values and the applied fields v of the coils and the passive pieces (None: none): |.|^2 sums
        to int S |E|^2 dV / omega^2."""
        london = self._host.london
        drive = np.zeros(london.size, dtype=np.complex128)
        for coil, value in zip(self.coils, drives):
            if coil.conductor == 'solid':
                drive[coil.elements] = value
        if passive is not None:
            drive += self._host.passive.element_drives(passive)
        parts = []
        for block, values, applied in zip(self._blocks, quadrature_values(self._blocks, potential),
                                          self._point_values(drive, int(self._axisymmetric))):
            rows = london[block.elements] > 0.0
            scale = np.sqrt(london[block.elements[rows]][:, None] * block.weights[rows]) / self.omega
            parts.append((scale * (applied[rows] - 1j * self.omega * values[rows])).ravel())
        return np.concatenate(parts)

    def add_core_loss(self, name, mask, parameters) -> CoreLossRegion:
        """core_loss feature (core_loss.CoreLossParameters) on the masked window elements: its density, integrated on
        the curl quadrature from the point B phasors, joins q_core and its totals (x window_mirror_factor, whole rings
        axisymmetric) the scalars at every solve."""
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.system.window_elements
        region = self._core_losses.add(name, elements, parameters)
        self._source_dirty = True   # a solve publishes q_core
        return region

    def add_thin_layer(self, name: str, edges, outer_faces=(), thickness: float = 1e-4, sigma: float = 0.0,
                       mu_r: float = 1.0, backing: str = 'insulation', london_depth: float = 0.0) -> ThinLayer:
        """Conducting / magnetic sheet of `thickness` [m], sigma [S/m], mu_r on mesh edges (object outlines: interior
        edges get doubled dofs and the exact 1D two-port, edges on the window boundary are dropped) and on whole outer
        faces (one-sided, `backing` behind: 'insulation' A = 0, 'symmetry' H_t = 0; the face becomes natural).
        london_depth [m] > 0: a superconducting film (needs superconductivity and mu_r = 1), sigma its normal fluid."""
        if backing not in LAYER_BACKINGS:
            raise ValueError(f"thin layer '{name}': backing must be one of {', '.join(LAYER_BACKINGS)}, got "
                             f'{backing!r}')
        interior, _ = window_edge_sides(self.domain.mesh, edges, self.system.window_elements)
        outer = self._claim_faces(name, outer_faces)
        if not (interior.size or outer.size):
            raise ValueError(f"thin layer '{name}' selects no interior or outer-face edge of the window")
        if not (float(thickness) > 0.0 and float(mu_r) > 0.0 and float(sigma) >= 0.0):
            raise ValueError(f"thin layer '{name}': thickness > 0, mu_r > 0 and sigma >= 0 needed")
        stiffness = layer_stiffness(name, london_depth, mu_r, self.superconductivity)
        return self._add_layer(ThinLayer(name, interior, outer, float(thickness), float(sigma), float(mu_r), backing,
                                         stiffness))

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

    def surface_loss_density(self):
        """Per-element float32 [W/m^3] on the backend (time average of the last solve, 0 before one): the loss of the
        thin layers and impedance boundaries as a volume density in the elements beside their edges (an interior
        sheet edge half into each side, an outer-face edge into the element beside it, an impedance conductor's
        outline into the conductor's own excluded element), so its window integral (x 2 pi axisymmetric, x
        window_mirror_factor) is the sum of their <feature>_loss scalars; None without a sheet or impedance boundary.
        A persistent buffer: copy before keeping it."""
        return self._surface_density

    def winding_loss(self) -> float:
        """Resistive loss of the stranded coils [W/m planar, W axisymmetric]: Re R |I|^2 / 2 summed, x
        window_mirror_factor (a litz winding with its skin effect; its proximity loss is in magnetic_loss)."""
        return self.window_mirror_factor * sum(
            float(np.real(self._stranded_resistance(coil))) * 0.5 * abs(self._stranded_current(coil)) ** 2
            for coil in self.coils if coil.conductor == 'stranded')

    def add_winding_loss(self, out) -> None:
        """Add the stranded coils' resistive loss density [W/m^3] (time average, in the drawn cells, as path /
        sigma_dc) to out; nothing with harmonic_losses, whose q_eddy holds it."""
        if self.harmonics is not None:
            return
        for coil in self.coils:
            if coil.conductor == 'stranded':
                power = 0.5 * abs(self._stranded_current(coil)) ** 2 * self._stranded_loss_shares(coil, False)
                add_to_cells(out, np.flatnonzero(coil.elements), power / (self._ring() * self._measure[coil.elements]))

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
        excluded elements, gaps on sheet edges and one-sided terms on faces another condition holds; gaps beside
        excluded elements unless model_check is overridden; beside a BEM exterior (after system.constraints())
        one-sided terms and sheets / excluded conductors that touch its faces."""
        if not self._layers:
            return None
        if self._surface is not None:
            return self._surface
        system, mesh = self.system, self.domain.mesh
        if system.periodic is not None:
            raise ValueError(f'{self._label()}: thin layers, thin gaps and impedance boundaries beside a periodic / '
                             'sector condition are not supported (the sheet split and the periodic ties share no dof '
                             'numbering yet)')
        if system.infinite is not None:
            raise ValueError(f'{self._label()}: thin layers, thin gaps and impedance boundaries beside an '
                             'infinite-element layer are not supported (the sheet split and the reduced exterior field '
                             'share no dof numbering yet)')
        dofs = system.dofs
        window = system.window_elements
        if self.bem_faces and self._layer_faces:
            raise ValueError(f"{self._label()}: '{next(iter(self._layer_faces.values()))}' lies on an outer face "
                             'beside a BEM exterior: every outer face is open space or an infinite image plane of it, '
                             'neither takes a one-sided thin layer / impedance boundary (draw the sheet or conductor '
                             'inside)')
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
            if isinstance(item, ThinGap) and excluded[mesh.edge_elements[item.edges]].any():
                model_check_of(self.domain).refuse(
                    f"{self._label()}: thin gap '{item.name}' lies beside elements left out of the solve (an "
                    'impedance-boundary conductor): a gap needs solved elements on both sides',
                    'the gap acts on the solved side only, in series with the conductor surface; magnetic forces on '
                    'its faces average B with the 0 of the elements left out and are wrong')
        split = split_sheet_dofs(dofs, sheet_edges, f"{self._label()} thin layer")
        n_dofs = dofs.n_dofs if split is None else split.n_dofs
        inactive = None
        if excluded.any():
            element_dofs = dofs.element_dofs if split is None else split.element_dofs
            solved = np.zeros(n_dofs, dtype=bool)
            solved[element_dofs[dofs.element_position[np.flatnonzero(window & ~excluded)]].ravel()] = True
            inactive = ~solved
        if self.bem_faces:
            trace = np.zeros(dofs.n_dofs, dtype=bool)
            trace[system.exterior_terms()[0]] = True
            if split is not None and trace[split.origin].any():
                raise ValueError(f'{self._label()}: a thin layer reaches a BEM exterior face, where its two sides '
                                 'would take different potentials against one outside value: end it one element before '
                                 'the face, or move the face out')
            if excluded.any() and trace[dofs.element_dofs[dofs.element_position[np.flatnonzero(
                    window & excluded)]]].any():
                raise ValueError(f'{self._label()}: an impedance-boundary conductor touches a BEM exterior face: its '
                                 'inside is not solved, so the open space has no field to join there. Keep one element '
                                 'layer of air between them')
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
            current = self._stranded_current(coil)
            linkage = coil.turns * ring * complex(self._element_potential_integrals[elements].sum()) / coil.area
            voltage = coil.mirror_factor * (self._stranded_resistance(coil) * current + 1j * self.omega * linkage)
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
        """TriangleMagneticBase.solution_state plus the full-mesh complex A, nodal B of the display and the surface
        loss density (heat couplings)."""
        nodal_flux = None if self._nodal_flux is None else self._nodal_flux.copy()
        surface = None if self._surface_density is None else np.array(_host(self._surface_density), copy=True)
        return {**super().solution_state(materials), 'values': self.values.copy(), 'nodal_flux': nodal_flux,
                'outlines': self.outline_state(), 'surface_density': surface,
                'harmonics': None if self.harmonics is None else self.harmonics.outcome,
                'moving': [(region.power, region.loss, region.force.copy(), region.torque) for region in self.moving],
                'circuit_currents': {name: device.circuit_current for name, device in self._circuit_devices.items()},
                'tuned': {} if self.circuit is None else self.circuit.tuned_values}

    def restore_solution(self, state) -> None:
        """Write a solution_state back (A and the nodal B are replaced per solve, never written in place)."""
        super().restore_solution(state)
        self.values = state['values'].copy()
        self._nodal_flux = None if state['nodal_flux'] is None else state['nodal_flux'].copy()
        self.restore_outline_state(state['outlines'])
        saved = state['surface_density']
        if saved is not None and self._surface_density is None:
            raise ValueError(f"{self._label()}: the saved state has thin layer / impedance boundary losses, this "
                             'physics has none')
        if self._surface_density is not None:   # saved None: stored before the first host build (no solve: 0)
            self._surface_density[...] = 0.0 if saved is None else self.xp.asarray(saved, dtype=DTYPE)
        if set(state['circuit_currents']) != set(self._circuit_devices):
            raise ValueError(f"{self._label()}: the saved circuit-driven coils differ from this physics' coils")
        for name, current in state['circuit_currents'].items():
            self._circuit_devices[name].circuit_current = current
        if self.circuit is not None:
            self.circuit.set_tuned(state['tuned'])
        if self.harmonics is not None:
            self.harmonics.outcome = state.get('harmonics')
        moving = state.get('moving', [])
        if len(moving) != len(self.moving):
            raise ValueError(f'{self._label()}: the saved state and this physics differ in their moving conductors')
        for region, (power, loss, force, torque) in zip(self.moving, moving):
            region.power, region.loss, region.force, region.torque = power, loss, force.copy(), torque

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(device, column, voltage_scale, series, offset)] of the circuit-driven coils on the bordered system of the
        solve (free dofs, then one row per current-driven / circuit-driven solid conductor). Stranded: column = (turns
        / area) int phi over the winding on the free dofs (J = turns I / area), V = m (R_dc I + j omega ring column .
        A) with the held dofs' part as offset; solid: the border row's rhs I / (j omega m), V = ring v (m: the
        mirror_factor, stranded images in series, solid ones in parallel)."""
        if not self._circuit_devices:
            return []
        system = self.system
        n_free = host.matrix_free.shape[0]   # the free dofs, or their periodic class roots
        size = n_free + sum(1 for conductor in host.conductors if conductor.drive == 'current')
        border = {conductor.name: n_free + k for k, conductor in
                  enumerate(c for c in host.conductors if c.drive == 'current')}
        ring = self._ring()
        ports = []
        for coil in self.coils:
            if coil.drive != CIRCUIT_DRIVE:
                continue
            column = np.zeros(size, dtype=np.complex128)
            factor = coil.mirror_factor
            if coil.conductor == 'stranded':
                n_dofs = system.dofs.n_dofs if self._surface is None else self._surface.n_dofs
                load = (coil.turns / coil.area) * block_load(self._blocks, self._point_values(
                    coil.elements.astype(np.float64)), n_dofs)
                column[:n_free] = system.restrict_free(load[host.free])
                scale = 1j * self.omega * ring * factor
                ports.append((self._circuit_devices[coil.name], column, scale,
                              factor * self._stranded_resistance(coil),
                              scale * complex(load[host.fixed] @ host.fixed_values)))
            else:
                column[border[coil.name]] = 1.0 / (1j * self.omega * factor)
                ports.append((self._circuit_devices[coil.name], column, 1j * self.omega * ring * factor, 0.0, 0.0))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the bordered system of the current solve for an rhs of its size (the kept factor)."""
        return self._factor.solve(self._bordered, rhs, self._operator_revision)

    def _stranded_current(self, coil) -> complex:
        """Complex current of a stranded coil: prescribed, or the last circuit solve's."""
        return self._circuit_devices[coil.name].circuit_current if coil.drive == CIRCUIT_DRIVE else coil.value

    def _stranded_resistance(self, coil, steady=False):
        """R_dc of the drawn stranded winding [Ohm/m planar, Ohm axisymmetric] from the host sigma_dc; a litz winding:
        times its complex skin factor (homogenization.py), so complex (steady: for direct current, without it)."""
        elements = coil.elements
        sigma = self._host.sigma[elements]
        path = self._ring() * self._measure[elements]   # x-y area, or 2 pi r over the r-z area
        resistance = stranded_resistance(coil.turns, coil.fill_factor, coil.area, path, sigma)
        if coil.winding == 'litz' and not steady:
            resistance *= litz_resistance_factor(self.omega, sigma, coil.strand_radius, coil.fill_factor,
                                                 f"{self._label()}: litz coil '{coil.name}'",
                                                 model_check_of(self.domain))
        return resistance

    def _stranded_loss_shares(self, coil, steady) -> np.ndarray:
        """Re _stranded_resistance over the coil's elements (uniform current density: path / sigma_dc each)."""
        sigma = self._host.sigma[coil.elements]
        share = np.where(sigma != 0.0, self._measure[coil.elements] / np.where(sigma != 0.0, sigma, 1.0), 0.0)
        total = share.sum()
        return np.real(self._stranded_resistance(coil, steady)) * (share / total if total != 0.0 else share)

    def _circuit_density(self, count) -> np.ndarray:
        """(count,) complex turns I / area of the circuit-driven stranded coils (J_total; their prescribed J_applied
        stays 0)."""
        density = np.zeros(count, dtype=np.complex128)
        for coil in self.coils:
            if coil.drive == CIRCUIT_DRIVE and coil.conductor == 'stranded':
                density[coil.elements] += coil.turns * self._stranded_current(coil) / coil.area
        return density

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

    @property
    def outline_jumps(self) -> dict:
        """B with the permeability and at every sheet; A only where a thin layer keeps two sides or an impedance
        conductor is left out (its closed form inside is not the mesh's 0)."""
        surface = self._surface
        if surface is None or (surface.split is None and not surface.excluded.any()):
            return self._flux_jumps
        return {**self._flux_jumps, 'A_re': ('sheet',), 'A_im': ('sheet',), 'A_abs': ('sheet',)}

    def outline_materials(self) -> tuple:
        """The solve's reluctivity (homogenized windings and cores included); elements on a curve enter with their
        mu_dc, the curve they follow and J_s, never with nu(|B|)."""
        host, materials = self._host, self.domain.materials
        nu = np.stack([host.nu_xx, host.nu_yy], axis=1)
        law, polarization, items = np.zeros(host.held.size), np.zeros(host.held.size), None
        if self._effective is not None:
            items = self._effective.items
            law[items] = 1.0
            for index, (mask, _) in enumerate(self._bh_curves):
                law[mask] = index + 2.0
            if SATURATION_ARRAY in materials.property_names():
                polarization = _host(materials.saturation_polarization)
        elif self._bias is not None:   # the bias' own bodies
            bodies, items = self._bias[0].outline_materials()[0], self._bias[2]
            law, polarization = bodies['curve'], bodies['saturation']
        if items is not None:
            nu[items] = 1.0 / (MU0 * np.stack([_host(materials.mu_dc_xx)[items], _host(materials.mu_dc_yy)[items]],
                                              axis=1))
        return {'mu': nu, 'curve': law, 'saturation': polarization}, self._empty_elements() | host.held

    def outline_edges(self) -> dict:
        """Interior thin layers (their current steps the tangential H, their flux A) and thin gaps."""
        sheets = [item.edges for item in self._layers if isinstance(item, (ThinLayer, ThinGap))]
        return {'sheet': np.concatenate([np.zeros(0, dtype=np.int64), *sheets])}

    def outline_shown(self):
        return self._nodal_flux

    def _own_node_values(self, elements) -> dict:
        surface = self._surface
        split = None if surface is None else surface.split
        dofs = on_elements(self.system.dofs if split is None else split.dofs, elements)
        flux = self.system.local_flux(dofs, self._potential)
        flux[self._host.held[elements]] = 0.0
        values = {'B_abs': np.sqrt(np.sum(np.abs(flux) ** 2, axis=-1))}
        for column, name in enumerate(('B_x', 'B_y')):
            values[f'{name}_re'], values[f'{name}_im'] = flux[..., column].real, flux[..., column].imag
        if 'A_abs' in self.outline_jumps:
            potential = self._potential[dofs.element_dofs]
            potential[surface.excluded[elements]] = 0.0
            values.update(A_re=potential.real, A_im=potential.imag, A_abs=np.abs(potential))
        return values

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
        field_x = host.nu_xx[elements][:, None] * flux_x
        field_y = host.nu_yy[elements][:, None] * flux_y
        if host.nu_xy is not None:
            cross = host.nu_xy[elements][:, None]
            field_x, field_y = field_x + cross * flux_y, field_y + cross * flux_x
        return field_y * normal[..., 0] - field_x * normal[..., 1]

    def _complex_reluctivities(self):
        """Per-element (nu_xx, nu_yy, nu_xy) = 1 / (mu0 (mu_dc - j mu_dc_loss)) of the window (1 / mu0 off it; nu_xy
        None); the saturating elements of effective_curve take exp(state) and those of a bound small_signal bias its
        tensor (nu_xy an array then), both times the loss factor 1 / (1 - j mu_dc_loss / mu_dc)."""
        materials = self.domain.materials
        window = self.system.window_elements
        mu_xx, mu_yy = _host(materials.mu_dc_xx), _host(materials.mu_dc_yy)
        valid = np.isfinite(mu_xx) & np.isfinite(mu_yy) & (mu_xx > 0.0) & (mu_yy > 0.0)
        if (window & ~valid).any():
            raise ValueError(f'{self._label()}: mu_dc_xx / mu_dc_yy must be finite and > 0 in every window element')
        loss = np.zeros(mu_xx.size)
        if 'mu_dc_loss' in materials.property_names():
            loss = _host(materials.mu_dc_loss)
            check_magnetic_loss(loss[window], self._label(), model_check_of(self.domain))
        mu_xx, mu_yy, loss = (np.where(window, value, default) for value, default in ((mu_xx, 1.0), (mu_yy, 1.0),
                                                                                      (loss, 0.0)))
        nu_xx, nu_yy, nu_xy = 1.0 / (MU0 * (mu_xx - 1j * loss)), 1.0 / (MU0 * (mu_yy - 1j * loss)), None
        if self._effective is not None:
            items = self._effective.items
            value = np.exp(self._effective_state) * loss_factor(mu_xx[items], loss[items])
            nu_xx[items] = value
            nu_yy[items] = value
        if self._bias is not None:
            _, _, elements, pairs = self._bias
            factor = loss_factor(mu_xx[elements], loss[elements])
            nu_xx[elements] = pairs[:, 0] * factor
            nu_yy[elements] = pairs[:, 1] * factor
            nu_xy = np.zeros(nu_xx.size, dtype=np.complex128)
            nu_xy[elements] = pairs[:, 2] * factor
        return nu_xx, nu_yy, nu_xy

    def _conductivity(self):
        """Per-element sigma_dc seen by the out-of-plane current (isotropic in-plane components required), 0 off the
        window."""
        materials = self.domain.materials
        window = self.system.window_elements
        sigma_xx, sigma_yy = _host(materials.sigma_dc_xx), _host(materials.sigma_dc_yy)
        check_conductivity(sigma_xx[window], self._label(), model_check_of(self.domain))
        if not np.array_equal(sigma_xx[window], sigma_yy[window]):
            raise NotImplementedError(f'{self._label()}: the eddy current flows out of the plane, so it needs '
                                      'sigma_dc_xx = sigma_dc_yy (an anisotropic sigma_dc has no defined out-of-plane '
                                      'value here): use the isotropic sigma_dc')
        return np.where(window, sigma_xx, 0.0)

    def _permittivity(self):
        """Per-element eps_dc seen by the out-of-plane field (isotropic in-plane components required), 1 off the window;
        None when no material set eps_dc (vacuum, 1); read only with displacement_current."""
        materials = self.domain.materials
        window = self.system.window_elements
        values = permittivity_columns(materials, PERMITTIVITY_ARRAYS,
                                      lambda name: np.where(window, _host(getattr(materials, name)), 1.0),
                                      self._label())
        return None if values is None else out_of_plane_permittivity(values, self._label())

    def _core_density(self, blocks, flux, active, count) -> np.ndarray:
        """Per element int q_core dV (per radian axisymmetric) of the core_loss regions from the quadrature-point B
        phasors (densities nonlinear in B: integrated per point, never from the element mean), and their totals."""
        core = self._core_losses
        if not core:
            return np.zeros(count)
        parts = ([], [], [])
        for block, block_flux in zip(blocks, flux):
            elements = block.elements
            densities = core.harmonic_densities(core.parameter_arrays(elements, padded=True),
                                                (block_flux[..., 0], block_flux[..., 1]), self.frequency)
            for target, density in zip(parts, densities):
                target.append(active[elements][:, None] * density)
        integrals = [element_integrals(blocks, part, count) for part in parts]
        items = core.items
        core.set_totals(items, [integral[items] for integral in integrals], self._ring() * self.window_mirror_factor)
        return sum(integrals)

    def _point_values(self, per_element, radius_power=0):
        """Per block (m, q) point values of a per-element array, divided by r^radius_power at the points."""
        return [np.broadcast_to(per_element[block.elements][:, None], block.weights.shape)
                / block.points[..., 0] ** radius_power for block in self.system.blocks]

    def _build_host(self):
        """Complex operator K(nu) + j omega M(sigma_eddy) on the curl quadrature (+ the thin-layer, gap and impedance
        terms on the split numbering), the fixed-dof elimination and the solid-conductor rows (g = int sigma phi / r
        dV, G = int sigma / r dA)."""
        system = self.system
        constraints = system.constraints()   # first: it builds the BEM exterior the layout checks against
        surface = self._surface_layout()
        blocks = self._blocks
        free, fixed, fixed_values = constraints
        n_dofs = system.dofs.n_dofs
        excluded = np.zeros(self.domain.mesh.n_elements, dtype=bool)
        if surface is not None:
            n_dofs, excluded = surface.n_dofs, surface.excluded
            free, fixed, fixed_values = extended_constraints(free, fixed, fixed_values, surface.split, n_dofs,
                                                             surface.inactive)
        nu_xx, nu_yy, nu_xy = self._complex_reluctivities()
        sigma = self._conductivity()
        held = system.held_elements()
        stranded = np.zeros(held.size, dtype=bool)
        for coil in self.coils:
            if (coil.elements & excluded).any():
                raise ValueError(f"{self._label()}: coil '{coil.name}' overlaps an impedance-boundary conductor, which "
                                 'is not solved')
            if coil.conductor == 'stranded':
                stranded |= coil.elements
        laminated = np.zeros(held.size, dtype=bool)
        litz = [(coil.name, coil.elements, coil.strand_radius, coil.fill_factor) for coil in self.coils
                if coil.winding == 'litz']
        if self.laminations or litz:
            if nu_xy is not None:
                raise NotImplementedError(f'{self._label()}: laminated cores and litz windings take the isotropic '
                                          'permeability of their elements; the small-signal (biased) tensor '
                                          'reluctivity has an off-diagonal term there: keep them off the biased '
                                          'region or use a linear model')
            nu_xx, nu_yy, laminated = homogenized_reluctivities(nu_xx, nu_yy, sigma, self.omega, self.laminations,
                                                                litz, self._label(), model_check_of(self.domain))
        eddy = system.window_elements & ~(held | stranded | excluded | laminated)   # eddy (and displacement) current
        sigma_eddy = np.where(eddy, sigma, 0.0)
        london = self._london_stiffness(stranded, held | excluded, laminated, sigma)
        eps = self._permittivity() if self.displacement else None
        infinite = system.infinite
        if infinite is not None:   # the layer is lossless air: no conductor, mu_dc = 1, no magnetic loss
            beyond = (infinite.layer | infinite.outside) & system.window_elements
            self._check_layer_conductors(beyond & (sigma != 0.0))
            if london is not None:
                refuse_superconductors(beyond & (london > 0.0), 'the infinite-element layer or beyond it, which is '
                                       'empty space', self._label())
            layer = infinite.layer & system.window_elements
            check_vacuum_layer(1.0 / (MU0 * np.stack((nu_xx[layer], nu_yy[layer]))), self._label(),
                               model_check_of(self.domain), system.external_field is not None)
            if self._core_losses.regions and beyond[self._core_losses.items].any():
                raise ValueError(f'{self._label()}: a core_loss region reaches the infinite-element layer or beyond '
                                 'it: keep lossy cores inside the layer')
            if self.displacement:   # the layer maps quasi-static empty space: no displacement current there
                if eps is not None and (eps[beyond] != 1.0).any():
                    raise ValueError(f'{self._label()}: eps_dc is not 1 in the infinite-element layer or beyond it: '
                                     'the layer represents quasi-static empty space; keep dielectrics inside it')
                eddy = eddy & ~beyond
        permittivity = None
        if self.displacement:   # eps0 eps_dc of every eddy element, vacuum (unset eps_dc = 1) included
            permittivity = absolute_permittivity(np.where(eddy, 1.0 if eps is None else eps, 0.0))
        admittivity = _admittivity(self.omega, sigma_eddy if london is None else sigma_eddy - 1j / self.omega * london,
                                   permittivity)
        motion = self._motion_matrix(blocks, sigma_eddy, held | excluded, stranded | laminated, n_dofs)
        self._surface_matrices, self._surface_blocks = self._surface_terms(surface)
        pieces = self._isolated_pieces(constraints, sigma_eddy, london, held, surface)
        n_rows = (0 if pieces is None else pieces.count) + sum(
            1 for coil in self.coils if coil.conductor == 'solid' and coil.drive in ('current', CIRCUIT_DRIVE))
        n_unknowns = free.size + n_rows
        issue = runtime_size_issue(triangle_size_issue(n_unknowns, self.order), self.host_solver, n_unknowns)
        if issue is not None and issue[0] == 'error':
            raise ValueError(f'{self._label()}: {issue[1]}')
        if surface is None:   # else the split numbering: minimum degree
            system.expect_order(self.host_solver, n_rows)
        if self._surface_blocks and self._surface_density is None:
            self._surface_density = self.xp.zeros(self.domain.mesh.n_elements, dtype=DTYPE)
        kept = self._kept_curl   # (nu_xx, nu_yy, nu_xy, free, curl): a sigma-only change (sigma(T)) reuses it
        if (kept is not None and np.array_equal(kept[0], nu_xx) and np.array_equal(kept[1], nu_yy)
                and (kept[2] is None) == (nu_xy is None) and (nu_xy is None or np.array_equal(kept[2], nu_xy))
                and np.array_equal(kept[3], free)):
            curl = kept[4]
        else:
            tangents = []
            solved = ~excluded   # an impedance conductor carries no field: no stiffness there
            for block in blocks:
                tangent = np.zeros(block.weights.shape + (2, 2), dtype=np.complex128)
                weight = solved[block.elements]
                tangent[..., 0, 0] = np.where(weight, nu_xx[block.elements], 0.0)[:, None]
                tangent[..., 1, 1] = np.where(weight, nu_yy[block.elements], 0.0)[:, None]
                if nu_xy is not None:   # the symmetric small-signal tensor (B-space: (B_x, B_y) or (B_r, B_z))
                    tangent[..., 0, 1] = np.where(weight, nu_xy[block.elements], 0.0)[:, None]
                    tangent[..., 1, 0] = tangent[..., 0, 1]
                tangents.append(tangent)
            curl = assemble_curl_tangent(blocks, tangents, n_dofs).tocsr()
            if system.exterior is not None:   # real, frequency-independent: kept with the curl matrix
                curl = (curl + system.exterior.csr(system.exterior_terms()[0], n_dofs)).tocsr()
            if not self._axisymmetric:   # the A / r term anchors every axisymmetric region
                # with the surface terms: a closed thin layer (a tube) is the only link of its inside to the outside
                stiffness = curl
                if self._surface_matrices:
                    stiffness = pattern_sum([curl, *self._surface_matrices.values()])
                system.check_anchors(system.reduce_free(stiffness.real[free][:, free].tocsr()))
            self._kept_curl = (np.array(nu_xx), np.array(nu_yy), None if nu_xy is None else np.array(nu_xy),
                               np.array(free), curl)
        operator = (curl + 1j * self.omega * block_mass(blocks, admittivity, n_dofs)).tocsr()
        extra = [*self._surface_matrices.values()] + ([] if motion is None else [motion])
        if extra:   # pattern_sum: every stored entry kept (the factor plan sees one pattern)
            operator = pattern_sum([operator, *extra])
        rows = operator[free]
        conductors, loads = [], {}
        for coil in self.coils:
            if coil.conductor != 'solid':
                continue
            conducting = np.where(coil.elements, admittivity, 0.0)   # complex with the displacement current
            conducts = sigma_eddy > 0.0 if london is None else (sigma_eddy > 0.0) | (london > 0.0)
            if not (coil.elements & conducts).any():
                raise ValueError(f"{self._label()}: solid conductor '{coil.name}' has no conducting free element "
                                 '(sigma_dc > 0, or london_depth > 0 with superconductivity on)')
            radius_power = int(self._axisymmetric)   # E = v / r - j omega A_phi axisymmetric
            if self._axisymmetric:
                corners = self.domain.mesh.points[self.domain.mesh.triangles[conducting != 0.0]][..., 0]
                if (corners <= self._axis_tolerance).any():
                    raise NotImplementedError(
                        f"{self._label()}: solid conductor '{coil.name}' touches the axis, where its applied field v / "
                        'r is singular (no finite loop voltage drives a ring of zero radius): keep the conductor off '
                        'the axis or make it a stranded coil')
            load = block_load(blocks, self._point_values(conducting, radius_power), n_dofs)
            conductance = quadrature_integral(blocks, self._point_values(conducting, 2 * radius_power))
            free_load = system.restrict_free(load[free])   # on the solve's unknowns
            positions = np.flatnonzero(free_load != 0.0)
            circuit = coil.drive == CIRCUIT_DRIVE   # a current-driven row whose current the circuit sets (port rhs)
            value = (0j if circuit else coil.value if coil.drive == 'current' or not self._axisymmetric
                     else coil.value / (2.0 * math.pi))
            conductors.append(ConductorRow(coil.name, positions, free_load[positions],
                                           'current' if circuit else coil.drive, value,
                                           conductance, complex(load[fixed] @ fixed_values)))
            loads[coil.name] = load
        passive = None
        if pieces is not None:
            passive = self._passive_metal(pieces, blocks, admittivity, free, fixed, fixed_values, n_dofs)
            conductors += passive.rows
        self._host = _FEMHostSystem(free, fixed, fixed_values, system.reduce_free(rows[:, free].tocsr()),
                                    system.restrict_free(rows[:, fixed] @ fixed_values), tuple(conductors), loads,
                                    nu_xx, nu_yy, nu_xy, sigma, sigma_eddy, held | excluded, permittivity, london,
                                    passive)
        self._operator_revision += 1
        self._host_dirty = False
        if self.circuit is not None:
            self.circuit.operator_changed()

    def _isolated_pieces(self, constraints, sigma_eddy, london, held, surface):
        """PassivePieces of the metal (eddy elements outside the solid coils), conducting thin layers and impedance
        walls in a planar applied field without a BEM exterior (passive_pieces header); None without any. constraints: the
        window map's (free, fixed, fixed values)."""
        system, mesh = self.system, self.domain.mesh
        if self._axisymmetric or system.external_field is None or system.exterior is not None:
            return None
        elements, element_dofs, parts, edge_dofs = self._passive_rows(sigma_eddy, london, surface)
        edges = np.concatenate([np.zeros(0, dtype=np.int64)] + [part.edges[inside] for part, inside in parts])
        _, fixed, fixed_values = constraints
        ids = system.dofs.global_ids[fixed]
        nodal = ids < mesh.n_points
        held_nodes, values = np.zeros(mesh.n_points, dtype=bool), np.zeros(mesh.n_points)
        held_nodes[ids[nodal]], values[ids[nodal]] = True, fixed_values[nodal]
        stopped = image_nodes(mesh, system.window_elements, held_nodes, values)
        stopped[mesh.triangles[held].ravel()] = True
        return passive_pieces(mesh, elements, element_dofs, edges, edge_dofs, stopped)

    def _passive_rows(self, sigma_eddy, london, surface) -> tuple:
        """Passive metal: (element ids (eddy elements outside the solid coils), their corner dofs (m, 3) on the solve's
        numbering, [(surface block part, bool rows of its conducting layers and walls)], those rows' dofs (n, k))."""
        system = self.system
        metal = sigma_eddy != 0.0 if london is None else (sigma_eddy != 0.0) | (london > 0.0)
        for coil in self.coils:
            if coil.conductor == 'solid':
                metal &= ~coil.elements
        parts, edge_dofs = [], [np.zeros((0, 1), dtype=np.int64)]
        conducting = [item.edges for item in self._layers if isinstance(item, ImpedanceBoundary)
                      or (isinstance(item, ThinLayer) and (item.sigma > 0.0 or item.stiffness > 0.0))]
        if conducting:
            conducting = np.concatenate(conducting)
            for part in self._surface_blocks:   # every part has one width: interior sheets twice a wall's
                inside = np.isin(part.edges, conducting)
                parts.append((part, inside))
                edge_dofs.append(part.local[inside])
        width = max(rows.shape[1] for rows in edge_dofs)
        edge_dofs = np.concatenate([np.pad(rows, ((0, 0), (0, width - rows.shape[1])), mode='edge')
                                    for rows in edge_dofs])
        elements = np.flatnonzero(metal)
        split = None if surface is None else surface.split
        element_dofs = (system.dofs if split is None else split).element_dofs
        return elements, element_dofs[system.dofs.element_position[elements]][:, :3], parts, edge_dofs

    def finished_run_warnings(self) -> list:
        """The loose metal beside coils that carries a net current in the phasor solution shown now (passive_pieces
        header); nothing in an external field or beside a BEM exterior (their own rules)."""
        host, system, mesh = self._host, self.system, self.domain.mesh
        if (host is None or self._potential is None or self._axisymmetric or system.external_field is not None
                or system.exterior is not None or not host.fixed.size):
            return []
        elements, element_dofs, parts, edge_dofs = self._passive_rows(host.sigma_eddy, host.london, self._surface)
        edges = np.concatenate([np.zeros(0, dtype=np.int64)] + [part.edges[inside] for part, inside in parts])
        stopped = np.zeros(mesh.n_points, dtype=bool)
        stopped[window_edge_nodes(mesh, system.window_elements).ravel()] = True
        stopped[mesh.triangles[system.held_elements()].ravel()] = True   # (host.held: the impedance conductors too)
        numbers, count = isolated_numbers(element_dofs, edge_dofs, np.concatenate(
            [stopped[mesh.triangles[elements]].any(axis=1), stopped[mesh.edges[edges]].any(axis=1)]))
        if not count:
            return []
        points = mesh.points[:, :2]
        loose = LoosePieces(numbers, count, np.concatenate([points[mesh.triangles[elements]].mean(axis=1),
                                                            points[mesh.edges[edges]].mean(axis=1)]),
                            np.arange(numbers.size) >= elements.size)
        total, conduction = ((_host(getattr(self.fields, f'{name}_re')) + 1j * _host(getattr(
            self.fields, f'{name}_im'))) * self._measure for name in ('J_total', 'J_conduction'))
        # a sheet's force S a is -K per edge (the reluctance part of a two-sided sheet adds up to 0)
        sheets = [-np.einsum('kij,kj->k', part.blocks, self._potential[part.local])[inside] for part, inside in parts]
        loose.add(np.concatenate([conduction[elements], *sheets]),
                  [complex(total[coil.elements].sum()) for coil in self.coils])
        text = loose.warning(self._label(), AC_CURE)
        return [] if text is None else [text]

    def _passive_metal(self, pieces, blocks, admittivity, free, fixed, fixed_values, n_dofs) -> _PassiveMetal:
        """Their rows of net current 0: g = (j omega M + S) 1 / (j omega) over the piece (S: the admittance blocks of
        its sheets and walls), G = 1 . g; a moving piece's row also holds its v x B current, - 1 . C A."""
        from scipy.sparse import coo_matrix
        scale = 1.0 / (1j * self.omega)

        def columns(parts):   # [(dofs (k, n), piece (k,), values (k, n))] -> CSC (n_dofs, count)
            entries = [(dofs[piece >= 0], piece[piece >= 0], values[piece >= 0]) for dofs, piece, values in parts]
            rows = np.concatenate([dofs.ravel() for dofs, _, _ in entries])
            owners = np.concatenate([np.repeat(piece, dofs.shape[1]) for dofs, piece, _ in entries])
            data = np.concatenate([values.ravel() for _, _, values in entries]).astype(np.complex128)
            return coo_matrix((data, (rows, owners)), shape=(n_dofs, pieces.count)).tocsc()
        parts = [(block.element_dofs, pieces.elements[block.elements],
                  admittivity[block.elements][:, None] * (block.weights @ block.basis)) for block in blocks]
        dof_piece = np.full(n_dofs, -1, dtype=np.int64)
        for part in self._surface_blocks:
            piece = pieces.edges[part.edges]
            dof_piece[part.local] = piece[:, None]
            parts.append((part.local, piece, scale * part.blocks.sum(axis=1)))
        weights = columns(parts)
        row_weights = weights
        if self._motion_parts:
            row_weights = weights + columns([(part.block.element_dofs, pieces.elements[part.block.elements],
                                              scale * part.blocks.sum(axis=1)) for part in self._motion_parts])
        conductance = np.asarray(weights.sum(axis=0)).ravel()
        offsets = row_weights[fixed].T @ fixed_values
        held_load, held_row = weights[free].tocsc(), row_weights[free].tocsc()
        rows = []
        for piece in range(pieces.count):
            column, row = (matrix[:, [piece]].toarray().ravel() for matrix in (held_load, held_row))
            positions = np.flatnonzero((column != 0.0) | (row != 0.0))
            rows.append(ConductorRow(f'(passive piece {piece + 1})', positions, column[positions], 'current', 0j,
                                     complex(conductance[piece]), complex(offsets[piece]),
                                     None if row_weights is weights else row[positions]))
        return _PassiveMetal(pieces.count, pieces.elements, dof_piece, tuple(rows))

    def _london_stiffness(self, stranded, unsolved, laminated, sigma):
        """Per-element London stiffness of the eddy elements (london.london_stiffnesses; None without a superconductor
        or with superconductivity off). Refused: a superconductor under a stranded winding (overridable), a laminated
        core, a moving conductor or an impedance-boundary conductor."""
        if not self.superconductivity:
            return None
        window = self.system.window_elements
        london = london_stiffnesses(self.domain.materials, lambda name: _host(getattr(self.domain.materials, name)),
                                    window, self._label())
        if london is None or not london.any():
            return None
        carrying = london > 0.0
        if self._surface is not None:
            refuse_superconductors(carrying & self._surface.excluded, 'an impedance_boundary conductor (draw a film as '
                                   'a thin_layer with london_depth)', self._label())
        refuse_superconductors(carrying & laminated, 'a laminated core or litz winding', self._label())
        for region in self.moving:
            refuse_superconductors(carrying & region.mask, f"moving conductor '{region.name}'", self._label())
        if (carrying & stranded).any():
            refuse_stranded_superconductor(model_check_of(self.domain), self._label())
        return np.where(stranded | unsolved, 0.0, london)

    def _check_layer_conductors(self, conducting) -> None:
        """The overridable refusal of a conducting infinite-element layer (soil, sea water; conducting: host bool, the
        elements with sigma_dc in the layer or beyond it): the mapped quadrature carries its eddy mass and loss. Final
        beside an external field (its lift has no eddy term in the layer) and in a coil."""
        if not conducting.any():
            return
        message = (f'{self._label()}: sigma_dc is non-zero in the infinite-element layer or beyond it: the layer '
                   'represents empty space; keep conductors inside it')
        if self.system.external_field is not None:
            raise ValueError(f'{message} (the external field would induce currents in the unbounded exterior)')
        for coil in self.coils:
            if (coil.elements & conducting).any():
                raise ValueError(f"{message} (coil '{coil.name}' reaches it)")
        model_check_of(self.domain).refuse(
            message, 'the exterior conducts out to infinity and its loss counts in eddy_loss; the few stretched '
                     'elements of the layer resolve the skin depth badly, so the currents and the loss there are '
                     'rough; J and q_eddy read 0 in the layer and sigma_dc beyond its outer surface has no effect',
            key=f'{self._label()}: sigma_dc of the infinite-element layer')

    def _motion_matrix(self, blocks, sigma_eddy, unsolved, wound, n_dofs):
        """CSR (n_dofs, n_dofs) of the moving conductors' C and streamline terms on the curl quadrature (motion2d.MotionPart
        per block chunk: _motion_parts), None without; the refusals of add_moving_conductor (motion2d.bind_region:
        unsolved / wound host bool masks, the held and impedance-conductor / coil, laminated and litz elements); the
        factor turns LU with them. Peclet warnings join runtime_warnings once. A still region (speed 0) adds no term
        (None when every region is still): its parts (_still_parts) only feed record_outputs."""
        symmetric = all(region.still for region in self.moving)   # a still region adds no (nonsymmetric) C
        if self._factor.symmetric != symmetric:
            self._factor.drop()
            self._factor.symmetric = symmetric
        self._motion_parts, self._still_parts = [], []
        if not self.moving:
            return None
        system, mesh = self.system, self.domain.mesh
        label = self._label()
        names = ', '.join(region.name for region in self.moving)
        if system.periodic is not None:
            raise ValueError(f'{label}: moving conductor(s) {names} beside a periodic / sector condition: not built '
                             '(the image across the cut would have to move alike)')
        solved = system.window_elements & ~unsolved
        if system.infinite is not None:
            solved &= ~(system.infinite.layer | system.infinite.outside)
        materials = self.domain.materials
        tensor = np.stack([_host(materials.mu_dc_xx), _host(materials.mu_dc_yy)], axis=1)
        coils = np.zeros(mesh.n_elements, dtype=bool)
        for coil in self.coils:
            coils |= coil.elements
        sheets = [item.edges for item in self._layers]
        beside_layers = np.zeros(mesh.n_elements, dtype=bool)
        if sheets:
            owners = mesh.edge_elements[np.concatenate(sheets).astype(np.int64)].astype(np.int64)
            beside_layers[owners[owners >= 0]] = True
        claims = [('a coil (a stranded winding has no eddy current; a solid conductor beside motion is not built)',
                   coils), ('a laminated core or litz winding', wound & ~coils),
                  ('a thin layer, thin gap or impedance boundary (keep them off moving conductors)', beside_layers)]
        taken = np.zeros(mesh.n_elements, dtype=bool)
        warnings = []
        for region in self.moving:
            bind_region(region, self.domain, solved, sigma_eddy, tensor.max(axis=1), tensor,
                        claims + [('another moving conductor', taken)], self.mirror_faces, label, warnings)
            taken |= region.mask
            crossed = sorted(region.touched & self.bem_faces)
            if crossed and not region.still:
                raise ValueError(f"{label}: moving conductor '{region.name}' reaches the BEM exterior face(s) "
                                 f"{', '.join(crossed)}: it would have to run on through the empty space outside. End "
                                 'the window faces it crosses in magnetic insulation / symmetry planes (left out of '
                                 'the exterior), or keep the conductor inside')
        self.runtime_warnings.extend(warning for warning in warnings if warning not in self.runtime_warnings)
        self._motion_parts = motion_terms(self.moving, blocks, mesh, sigma_eddy, tensor.max(axis=1),
                                          self._axisymmetric)
        self._still_parts = still_parts(self.moving, blocks, sigma_eddy)   # outputs only (a locked rotor's eddies)
        if not self._motion_parts:
            return None
        matrix = CsrAccumulator((n_dofs, n_dofs))
        for part in self._motion_parts:
            matrix.add(part.block.element_dofs, part.blocks)
        return matrix.result()

    def _solve(self):
        """One complex solve of the bordered system (RecycledFactor; closed through the external circuit when one drives
        coils); stores the solve-numbering dof values (window dofs, then sheet copies), the full-mesh A (window side of
        each sheet) and the solid conductors' v_k."""
        host = self._host
        system = self.system
        n_dofs = system.dofs.n_dofs if self._surface is None else self._surface.n_dofs
        solved = system.window_elements
        if self._surface is not None:
            solved = solved & ~self._surface.excluded
        density = np.where(solved, _host(self.fields.J_coupled) + _host(self.fields.J_applied_re)
                           + 1j * _host(self.fields.J_applied_im), 0.0)
        system.check_layer_sources(density)
        loads = block_load(self._blocks, self._point_values(density), n_dofs)
        if system.infinite is not None and system.external_field is not None:
            loads = loads + system.background_terms()[1]   # the applied field (phase 0) in the reduced exterior
        if system.exterior is not None:
            incident = system.exterior_terms()[1]
            if incident is not None:   # the applied field at infinity (phase 0), window dofs (sheet copies: none)
                loads[:incident.size] += incident
        matrix, rhs = bordered_system(host.matrix_free, system.restrict_free(loads[host.free]) - host.lift,
                                      host.conductors, self.omega)
        self._bordered = matrix
        if self.circuit is None:
            solution = self._factor.solve(matrix, rhs, self._operator_revision)
        else:
            solution = self.circuit.solve_harmonic(self, host, rhs)
        n_unknowns = host.matrix_free.shape[0]   # the free dofs, or their periodic class roots
        potential = np.empty(n_dofs, dtype=np.complex128)
        potential[host.fixed] = host.fixed_values
        potential[host.free] = system.prolong_free(solution[:n_unknowns])
        border = iter(solution[n_unknowns:])
        self._conductor_drives = {conductor.name: complex(next(border)) if conductor.drive == 'current'
                                  else conductor.value for conductor in host.coil_rows}
        self._piece_drives = np.array(list(border), dtype=np.complex128)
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
        active = np.where(window & ~host.held, 1.0, 0.0)   # held elements: B of the interpolated psi / r only
        # element means of an infinite-element layer are 0 (mapped fields belong to no drawn point); totals keep it
        shown = active if system.infinite is None else np.where(system.infinite.layer, 0.0, active)
        drive = np.zeros(count, dtype=np.complex128)
        for coil in self.coils:
            if coil.name in self._conductor_drives:
                drive[coil.elements] = self._conductor_drives[coil.name]
        surface_potential = self._potential
        if host.passive is not None:
            drive += host.passive.element_drives(self._piece_drives)
            surface_potential = host.passive.surface_potential(self._potential, self._piece_drives, self.omega)
        flux = quadrature_flux_density(blocks, self._potential)
        if system.infinite is not None and system.external_field is not None:
            # the layer's unknown is total next to the inner surface: its field (energy only) is that of A - g
            scattered = self._potential - system.background_lift()
            flux = [quadrature_flux_density([block], scattered)[0] if system.infinite.layer[block.elements].all()
                    else values for block, values in zip(blocks, flux)]
        point_potential = quadrature_values(blocks, self._potential)
        applied = self._point_values(drive, int(self._axisymmetric))
        field_E = [field - 1j * self.omega * value for field, value in zip(applied, point_potential)]
        conduction_E = field_E   # E + the motional EMF e of the moving conductors (their J = sigma (E + e))
        if self._motion_parts:
            parts = self._motion_parts
            motion = record_outputs(parts, self._potential, [field_E[part.index][part.rows] for part in parts],
                                    self._axisymmetric, self._ring(), phasor=True)
            conduction_E = [values.copy() for values in field_E]
            for part, (_, emf) in zip(parts, motion):
                conduction_E[part.index][part.rows] += emf
        if self._still_parts:   # still moving regions: loss, force, torque of J = sigma E (power 0)
            record_outputs(self._still_parts, self._potential,
                           [field_E[part.index][part.rows] for part in self._still_parts], self._axisymmetric,
                           self._ring(), phasor=True)
        q_eddy, q_magnetic, w_mag, power, w_el, w_kinetic = [], [], [], [], [], []
        for block, block_flux, block_E, block_conduction in zip(blocks, flux, field_E, conduction_E):
            elements = block.elements
            weight = active[elements][:, None]
            flux_x2, flux_y2 = np.abs(block_flux[..., 0]) ** 2, np.abs(block_flux[..., 1]) ** 2
            nu_xx, nu_yy = host.nu_xx[elements][:, None], host.nu_yy[elements][:, None]
            # B* . nu B per point (real and imaginary parts of nu separately: both real symmetric)
            real_part = nu_xx.real * flux_x2 + nu_yy.real * flux_y2
            imag_part = nu_xx.imag * flux_x2 + nu_yy.imag * flux_y2
            if host.nu_xy is not None:
                cross = 2.0 * np.real(np.conj(block_flux[..., 0]) * block_flux[..., 1])
                nu_xy = host.nu_xy[elements][:, None]
                real_part = real_part + nu_xy.real * cross
                imag_part = imag_part + nu_xy.imag * cross
            q_eddy.append(0.5 * host.sigma_eddy[elements][:, None] * np.abs(block_conduction) ** 2)
            if host.permittivity is not None:
                w_el.append(0.25 * host.permittivity[elements][:, None] * np.abs(block_E) ** 2)
            if host.london is not None:   # S |E|^2 / (4 omega^2) = mu0 lambda^2 |J_s|^2 / 4
                w_kinetic.append(0.25 / self.omega ** 2 * host.london[elements][:, None] * np.abs(block_E) ** 2)
            q_magnetic.append(0.5 * self.omega * weight * imag_part)
            w_mag.append(0.25 * weight * real_part)
            power.append(weight * (real_part + 1j * imag_part))
        self._power = complex(quadrature_integral(blocks, power))
        self._eddy_power = quadrature_integral(blocks, q_eddy)
        self._electric_energy = quadrature_integral(blocks, w_el) if w_el else 0.0
        self._kinetic_energy = quadrature_integral(blocks, w_kinetic) if w_kinetic else 0.0
        self._element_potential_integrals = element_integrals(blocks, point_potential, count)
        safe = np.where(self._measure > 0.0, self._measure, 1.0)
        mean_flux = element_integrals(blocks, flux, count) / safe[:, None]
        mean_flux *= shown[:, None]
        mean_E = element_integrals(blocks, field_E, count) / safe
        J_conduction = shown * host.conduction(self.omega) * (
            mean_E if conduction_E is field_E else element_integrals(blocks, conduction_E, count) / safe)
        local_values = self.values[system.full.element_dofs]
        split = None if self._surface is None else self._surface.split
        if split is not None:   # each element's own side of a sheet (the full map shows the window side)
            positions = split.dofs.element_position
            rows = np.flatnonzero(positions >= 0)
            local_values[rows] = self._potential[split.element_dofs[positions[rows]]]
        centroid = np.where(window, local_values @ lagrange_basis(self.order, CENTROID)[0][0], 0.0)
        J_total = (_host(self.fields.J_coupled) + _host(self.fields.J_applied_re) + 1j * _host(self.fields.J_applied_im)
                   + J_conduction + self._circuit_density(count))
        if host.permittivity is not None:   # the displacement current j omega eps0 eps_dc E
            J_total = J_total + 1j * self.omega * host.permittivity * mean_E
        values = {'A_re': centroid.real, 'A_im': centroid.imag, 'A_abs': np.abs(centroid),
                  'B_x_re': mean_flux[:, 0].real, 'B_x_im': mean_flux[:, 0].imag,
                  'B_y_re': mean_flux[:, 1].real, 'B_y_im': mean_flux[:, 1].imag,
                  'B_abs': np.sqrt(np.sum(np.abs(mean_flux) ** 2, axis=1)),
                  'J_conduction_re': J_conduction.real, 'J_conduction_im': J_conduction.imag,
                  'J_total_re': J_total.real, 'J_total_im': J_total.imag, 'J_total_abs': np.abs(J_total),
                  'q_eddy': shown * element_integrals(blocks, q_eddy, count) / safe,
                  'q_magnetic': shown * element_integrals(blocks, q_magnetic, count) / safe,
                  'w_mag': shown * element_integrals(blocks, w_mag, count) / safe,
                  'q_core': shown * self._core_density(blocks, flux, active, count) / safe}
        xp = self.xp
        for name, array in values.items():
            xp.copyto(getattr(self.fields, name), xp.asarray(array, dtype=DTYPE))
        self._surface_values = {}
        for layer in self._layers:
            loss, energy = surface_loss_and_energy(
                self._surface_matrices[layer.name],
                self._potential if isinstance(layer, ThinGap) else surface_potential, self.omega)
            if isinstance(layer, ThinLayer) and layer.stiffness:   # energy holds the carriers' too
                kinetic = self._layer_kinetic_energy(layer, surface_potential)
                self._kinetic_energy += kinetic
                energy -= kinetic
            self._surface_values[layer.name] = (None if isinstance(layer, ThinGap) else loss, energy)
        if self._surface_blocks:   # per radian / per m over per radian / per m measures: W/m^3
            heat = surface_heat(self._surface_blocks, surface_potential, self.omega, count)
            if (heat[self._measure <= 0.0] != 0.0).any():
                raise ValueError(f'{self._label()}: a thin layer / impedance boundary puts its loss into an element '
                                 'of zero measure')
            xp.copyto(self._surface_density, xp.asarray(heat / safe, dtype=DTYPE))
        self._nodal_flux = system.nodal_flux_density(self._potential, None if split is None else split.dofs)
        if self._surface is not None and self._surface.inactive is not None:   # no field in an impedance conductor
            inside = system.full_values(self._surface.inactive[:system.dofs.n_dofs].astype(np.float64)) > 0.0
            self._nodal_flux[inside] = 0.0
        if system.exterior is not None:
            quadratic, self._exterior_current = system.closed_exterior_outcome(self._potential)
            self._exterior_energy = 0.25 * quadratic
            self._warn_net_current(J_total)

    def _layer_kinetic_energy(self, layer, surface_potential) -> float:
        """Time-averaged kinetic energy [J/m; J / rad] of a superconducting thin layer at the dof values its blocks act
        on (_PassiveMetal.surface_potential)."""
        parts = kinetic_blocks(self.system.dofs, self._surface.split, layer, self.omega, self._axisymmetric)
        potential = [surface_potential[part.local] for part in parts]
        return 0.25 * sum(float(np.einsum('ki,kij,kj->', values.conj(), part.blocks, values).real)
                          for part, values in zip(parts, potential))

    def _warn_net_current(self, density) -> None:
        """One warning when the drawn model carries a net current through a BEM exterior (it returns at return_distance,
        which then sets part of the inductances and the energy; none in axisymmetric geometry). density: host complex
        J_total per element."""
        net = abs(self._exterior_current)
        if self._net_current_warned or net <= NET_CURRENT_TOLERANCE * float(np.abs(density) @ self._measure):
            return
        self._net_current_warned = True
        self.runtime_warnings.append(
            f'{self._label()}: the drawn currents, induced ones included, add up to {net:.4g} A (peak) and the model '
            f'is open to infinity: this net current returns at return_distance = {self.return_distance:.4g} m. '
            'Voltages, inductances and the energy depend on that distance through its logarithm (0.2 uH/m x ln of the '
            'ratio). Draw the return conductor for values without it, or set return_distance to where the real return '
            'runs; a passive bar with open ends is a solid coil of current 0')
