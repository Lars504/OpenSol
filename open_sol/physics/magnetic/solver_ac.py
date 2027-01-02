"""Time-harmonic (eddy-current) 2D magnetic fields: MagneticPhysics' window, held cells, external-field ring and
anchor check, solved on the host as one complex SuperLU system K(nu) + j omega sigma A / r (+ solid-conductor rows;
displacement_current: sigma + j omega eps0 eps_dc in the eddy term);
exp(+j omega t) phasors, peak amplitudes. Planar A_z or axisymmetric psi = r A_phi on the planar operator. Fields on
the Domain's xp (gpu or cpu backend). ac_nonlinearity 'effective_curve' (ac_nonlinear): a fixed point on ln nu_eff of
the saturating cells (J_s or a B-H table); 'small_signal' needs the full nu tensor of triangles and is refused here."""
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.backend import to_host

from ...core.constants import DTYPE, FACES, MU0
from ...core.fv_diffusion import edge_extension_views
from ...core.gpu_memory import format_bytes
from ...core.model_check import model_check_of
from ...core.solver_base import quasi_static_step
from ...solvers.host_direct import factor_label
from ...solvers.direct_estimates import runtime_size_issue, size_issue
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .ac_nonlinear import (EFFECTIVE_CURVE, NO_NONLINEARITY, SMALL_SIGNAL, check_settings, effective_curves,
                           effective_iteration, loss_factor, run_effective_loop)
from .ac_operator import HostOperator, assemble_operator, face_fluxes_at_centres, face_power
from .circuit import (COIL_RESULT_KEYS, ConductorRow, RecycledFactor, add_to_cells, bordered_system,
                      coil_drive, coil_result_values, stranded_resistance)
from .core_loss import CoreLossRegion, CoreLossSet, peak_flux_density
from .displacement import absolute_permittivity, out_of_plane_permittivity, permittivity_columns
from .fields import AC_FIELD_NAMES, MagneticFieldsAC2D
from .homogenization import (LAMINATION_NORMALS_2D, LaminationRegion, homogenized_reluctivities,
                             litz_resistance_factor, litz_winding)
from .materials import (CONDUCTIVITY_ARRAYS, MAGNETIC_AC_SCHEMA, MAGNETIZATION_SCALE_ARRAY, PERMEABILITY_ARRAYS,
                        PERMITTIVITY_ARRAYS, SATURATION_ARRAY, check_conductivity, check_magnetic_loss)
from .mirror_totals import tensor_touched_faces
from .passive_pieces import AC_CURE, LoosePieces, passive_cells, stopped_cells
from .renderer import MagneticACRenderer
from .saturation import bh_curve
from .solver import MagneticPhysics
from .windings import CoilSuperposition, DrivenFields, add_products, add_resistance

_UNEXTENDED_FIELDS = frozenset({'A_re', 'J_coupled', 'J_applied_re', 'J_applied_im'})   # A_re: DiffusionPhysicsBase


@dataclass(eq=False)
class ACCoilRegion:
    """Runtime object of an AC coil: host bool window mask, 'stranded' (J = turns I / area, no eddy currents in its
    cells) or 'solid' (one circuit row), drive, complex drive value (current [A]; voltage V/m planar, V axisymmetric),
    turns, fill factor (stranded resistance), cross-section area [m^2], mirror_factor (2 per model mirror plane it
    reaches: its image joins it, stranded in series, solid in parallel), winding ('uniform' or 'litz': homogenized
    round strands, homogenization.py) and the litz strand radius [m]. value is live: harmonic_losses sets it
    (show_fields), nothing else may."""
    name: str
    mask_window: np.ndarray
    conductor: str
    drive: str
    value: complex
    turns: int
    fill_factor: float
    area: float
    mirror_factor: float = 1.0
    winding: str = 'uniform'
    strand_radius: float = 0.0


class _AssemblyOnlySolver:
    """Linear solver stand-in of the real DiffusionSystem assembly (anchor check, held cells): float64, never solves,
    so no PCG workspace, device CSR product or (ignores_preconditioner) Jacobi inverse diagonal is kept for the host
    complex solve."""

    precision = 'double'
    ignores_preconditioner = True   # DiffusionSystem._keeps_inverse_diagonal: no float64 window diagonal kept for it
    tolerance, max_iterations = 1e-8, 1
    n_solves, last_iters, last_converged, last_residual, last_warning, n_unconverged = 0, 0, True, 0.0, None, 0

    def __init__(self, backend):
        self.backend = backend
        self.label = lambda: 'magnetic_fields_ac'
        self.compute_residual = False

    def factorize(self, operator, inverse_diagonal) -> None:
        """Nothing to factorise: the host SuperLU of the complex system is the solve."""

    def solve(self, rhs, solution, reference) -> None:
        raise RuntimeError(f'{self.label()}: the real assembly is never solved (host complex solve only)')


@dataclass(frozen=True, eq=False)
class _HostSystem:
    """Host arrays of one assembly: operator (face conductances and terms; matrix None), held mask / values, free /
    held flat indices, eliminated matrix and its held + boundary drive, conductor rows, reluctivities, conductivities
    (raw and eddy: 0 in held and stranded cells), r_c column (1 planar), cell areas dx dy and the absolute
    permittivity eps0 eps_dc of the cells carrying displacement current (where eddy currents may flow; None with
    displacement_current off)."""
    operator: object
    held: np.ndarray
    held_index: np.ndarray
    held_values: np.ndarray
    free_index: np.ndarray
    matrix_free: object
    held_drive: np.ndarray
    conductors: tuple
    nu_xx: np.ndarray
    nu_yy: np.ndarray
    sigma: np.ndarray
    sigma_eddy: np.ndarray
    radius: np.ndarray
    cell_area: np.ndarray
    permittivity: np.ndarray | None = None
    pieces: np.ndarray | None = None   # passive_pieces.passive_cells of an applied field: -1 outside; None: none
    n_pieces: int = 0                  # their rows follow the coils' in `conductors`

    @property
    def coil_rows(self) -> tuple:
        """The ConductorRows of the solid coils (without the isolated passive pieces')."""
        return self.conductors[:len(self.conductors) - self.n_pieces]

    def piece_drives(self, drives) -> np.ndarray:
        """(..., nx, ny) v of every window cell from (..., n_pieces) v per piece."""
        return np.where(self.pieces >= 0, drives[..., self.pieces], 0.0)

    def admittivity(self, omega) -> np.ndarray:
        """sigma_eddy + j omega eps0 eps_dc (complex window array; sigma_eddy itself without displacement current)."""
        return self.sigma_eddy if self.permittivity is None else self.sigma_eddy + 1j * omega * self.permittivity


class MagneticACPhysics(CoilSuperposition, MagneticPhysics):
    """curl(nu curl A) + j omega sigma A = J at one frequency (magnetic_fields_ac): one complex factor of the eliminated
    window system by the 'linear' role (host SuperLU / MUMPS / PARDISO or cuDSS, circuit.RecycledFactor), refactorised
    only when a recycled-factor GMRES misses (operator change); fields copied to the run backend. displacement: sigma
    -> sigma + j omega eps0 eps_dc in the cells carrying eddy current (vacuum eps_dc = 1 included)."""

    type_label = 'magnetic_fields_ac'
    _base_material_schema = MAGNETIC_AC_SCHEMA
    _solution_fields = AC_FIELD_NAMES                                   # solution_state (MagneticPhysics)
    _rendered_materials = ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx')
    _probe_field = 'A_abs'
    _probe_label = 'vector potential amplitude probe'

    def __init__(self, domain, frequency: float, axisymmetric: bool = False, host_solver=None,
                 nonlinearity: str = NO_NONLINEARITY, bias_physics=None, nonlinear_tolerance: float = 1e-6,
                 nonlinear_max_iterations: int = 50, nonlinear_relaxation: float = 0.5, displacement: bool = False):
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'magnetic_fields_ac needs a finite frequency > 0 Hz, got {frequency}')
        self.displacement = bool(displacement)
        self._electric_energy = 0.0   # (1/4) int eps0 eps_dc |E|^2 dV of the window (per radian), displacement only
        self.nonlinearity = check_settings('magnetic_fields_ac', nonlinearity, bias_physics)
        if self.nonlinearity == SMALL_SIGNAL:
            raise ValueError("magnetic_fields_ac: ac_nonlinearity 'small_signal' needs a triangle mesh (the "
                             'differential permeability is a full 2 x 2 tensor, the tensor-grid operator holds nu_xx / '
                             'nu_yy only)')
        self._ac_curves = []   # effective_curve: (host flat window bool mask, host saturation.BHCurve), later wins
        self.frequency = float(frequency)
        self.omega = 2.0 * math.pi * self.frequency
        # the build's 'linear' sparse_direct solver (ctx.solvers; host factorisations only), else a private one whose
        # counters work_counters reports
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver)
        self._operator_revision = 0
        self._host_dirty = True
        self._host = None
        self._solution = None            # host complex window unknown of the last solve
        self._conductor_drives = {}      # solid conductor -> v_k of the last solve
        self._piece_drives = np.zeros(0, dtype=np.complex128)   # v of the isolated passive pieces (last solve)
        self._q_eddy = None
        self._n_harmonic_solves = 0
        self.laminations = []            # homogenization.LaminationRegion (laminated_core features)
        # the real DiffusionSystem assembly only checks anchors and holds the held cells: no PCG behind it (the anchor
        # check then runs at once on the gpu too, never deferred to a CG solve that never comes)
        super().__init__(domain, axisymmetric=axisymmetric, precision='float64',
                         linear_solver=_AssemblyOnlySolver(domain.backend.name))
        # (after MagneticPhysics.__init__, whose saturation loop never runs here: its picard is replaced)
        self.picard = (effective_iteration(lambda: f"magnetic_fields_ac '{self.name}' effective permeability",
                                           lambda: self.name, nonlinear_tolerance, nonlinear_max_iterations,
                                           nonlinear_relaxation)
                       if self.nonlinearity == EFFECTIVE_CURVE else None)

    def set_infinite_elements(self, mask, kind: str, center, pole_distance: float = 0.0):
        """Not built on rectangular cells (the complex AC operator, ac_operator, does not read the stretched FV
        geometry of MagneticPhysics.set_infinite_elements): NotImplementedError; triangles (MagneticACFEMPhysics)
        have it."""
        raise NotImplementedError(f"magnetic_fields_ac '{self.name}': no infinite-element layer on rectangular cells "
                                  '(the complex AC operator does not read the stretched geometry): use a triangle '
                                  'mesh')

    # --- PhysicsSolver contract ---------------------------------------------

    @property
    def n_solves(self) -> int:
        return self._n_harmonic_solves

    @property
    def host_factor_bytes(self):
        """SuperLU L + U of the last factorisation (Simulation.memory_report), None before one."""
        return self._factor.factor_bytes

    def prepare(self, domain) -> None:
        """Register the permeability / conductivity arrays, prepare the window system and allocate the phasor fields."""
        self.domain = domain
        self.xp = domain.xp   # numpy (cpu backend) or cupy: fields, sources and the inherited helpers
        domain.materials.add_properties(self.material_schema)
        system = self.system
        system.prepare(domain)
        self._core_losses = CoreLossSet(system.n_window, f"magnetic_fields_ac '{self.name}'")
        nx, ny = domain.grid.nx, domain.grid.ny
        if self.fields is None or (self.fields.nx, self.fields.ny) != (nx, ny):
            self.fields = MagneticFieldsAC2D(nx, ny, xp=self.xp)
        if min(system.window_shape) < 3:
            raise ValueError(f"magnetic_fields_ac '{self.name}' needs at least 3 x 3 window cells, got "
                             f"{system.window_shape}")
        window = system.window
        self._source_window = self.fields.J_coupled[window]
        self._applied_source_window = self.fields.J_applied_re[window]
        self._applied_imag_window = self.fields.J_applied_im[window]
        x_range, y_range = self._bind_window(self.fields.A_re)
        self._derived_pml_copies = [
            pair for field_name in AC_FIELD_NAMES if field_name not in _UNEXTENDED_FIELDS
            for pair in edge_extension_views(getattr(self.fields, field_name), x_range, y_range)]
        self._bind_geometry()
        self._source_dirty = True
        self._host_dirty = True
        self._kept_operator = None   # (nu_xx, nu_yy, held, BC key, HostOperator without the sigma diagonal)
        self._effective = None         # ac_nonlinear.EffectiveCurves of the saturating window cells (flat), None: none
        self._effective_state = None   # ln nu_eff (k,) of those cells (loop state, warm start)
        self._nonlinear_stale = True

    def materials_changed(self, names) -> None:
        names = set(names)
        if PERMEABILITY_ARRAYS & names:
            self.system.operator_dirty = True
        if names & (CONDUCTIVITY_ARRAYS | {'mu_dc_loss', SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY}) or (
                self.displacement and not names.isdisjoint(PERMITTIVITY_ARRAYS)):
            self._host_dirty = True
        if names & (PERMEABILITY_ARRAYS | {SATURATION_ARRAY, MAGNETIZATION_SCALE_ARRAY}):
            self._nonlinear_stale = True

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated B-H curve [(H [A/m], B [T]), ...] (saturation.bh_curve rules) on the window cells under the
        full-grid bool mask of an 'effective_curve' solve (mu_dc then only sets the loss tangent); a later curve wins
        shared cells. False when the mask covers no window cell; ValueError for another ac_nonlinearity."""
        if self.nonlinearity != EFFECTIVE_CURVE:
            raise ValueError(f"magnetic_fields_ac '{self.name}': a B-H curve needs ac_nonlinearity 'effective_curve' "
                             f"(got '{self.nonlinearity}')")
        curve = bh_curve(rows, np)
        mask_window = np.asarray(to_host(self.system.window_mask(mask, 'B-H curve')), dtype=bool).reshape(-1)
        if not mask_window.any():
            return False
        self._ac_curves.append((mask_window.copy(), curve))
        self._nonlinear_stale = True
        self._host_dirty = True
        return True

    def set_frequency(self, frequency) -> None:
        """New frequency [Hz] (a reused sweep build): the host system is rebuilt on the kept K(nu) stencil and the
        RecycledFactor solves by GMRES on the old factor or refactorises on its plan."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'magnetic_fields_ac needs a finite frequency > 0 Hz, got {frequency}')
        if frequency != self.frequency:
            self.frequency = frequency
            self.omega = 2.0 * math.pi * frequency
            self._host_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next step re-solves when an input changed."""
        for probe in self.probes:
            probe.clear()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the operator, a material or a source changed (always at the first call); probes as
        MagneticPhysics."""
        quasi_static_step(t, dt, (self.system.operator_dirty or self._host_dirty or self._source_dirty
                                  or self._n_harmonic_solves == 0), self._re_solve, self._record_probes)

    def _re_solve(self):
        """Assembly / host system when dirty, the harmonic solve (the effective_curve loop when cells saturate) and the
        fields."""
        if self.system.operator_dirty:
            self._assemble()
        self._refresh_nonlinear()
        if self._effective is not None:
            self._solve_effective()
        elif self.harmonics is not None:
            self.harmonics.run(self)   # ends on the operator and the fields of the fundamental
        else:
            self.build_operator()
            self._solve_harmonic()
        self._update_fields()
        if self.harmonics is not None:
            self.harmonics.publish(self)
        self._source_dirty = False

    def build_operator(self) -> None:
        """The host system of the present materials and frequency, when anything changed."""
        if self._host_dirty:
            self._build_host_system()

    def _refresh_nonlinear(self) -> None:
        """effective_curve: the saturating window cells (ac_nonlinear.effective_curves: J_s > 0 with mu_dc > 1, or a B-H
        table); the loop state restarts at B = 0 when that set changes."""
        if self.nonlinearity != EFFECTIVE_CURVE or not self._nonlinear_stale:
            return
        self._nonlinear_stale = False
        materials = self.domain.materials
        window = self.system.window
        permeability = np.stack([to_host(materials.mu_dc_xx[window]).astype(np.float64).reshape(-1),
                                 to_host(materials.mu_dc_yy[window]).astype(np.float64).reshape(-1)], axis=1)
        polarization = (to_host(materials.saturation_polarization[window]).astype(np.float64).reshape(-1)
                        if SATURATION_ARRAY in materials.property_names() else None)
        scale = (to_host(materials.magnetization_scale[window]).astype(np.float64).reshape(-1)
                 if self._ac_curves and MAGNETIZATION_SCALE_ARRAY in materials.property_names() else None)
        curves = effective_curves(np.ones(permeability.shape[0], dtype=bool), permeability, polarization,
                                  [mask for mask, _ in self._ac_curves], [curve for _, curve in self._ac_curves],
                                  f"magnetic_fields_ac '{self.name}'", 'cell', scale)
        if curves is None or not curves.same_items(self._effective):
            self._effective_state = None if curves is None else curves.initial_log_reluctivity()
        self._effective = curves
        self._host_dirty = True

    def _solve_effective(self) -> None:
        """Fixed point on ln nu_eff (ac_nonlinear.run_effective_loop): each iteration builds the host system with the
        state (read by _complex_reluctivities), solves and proposes ln nu_eff at the cells' peak |B(t)|. The fields
        are the last iterate's solve."""
        curves = self._effective
        items = curves.items

        def propose(state):   # the state itself, read through self._effective_state
            self._build_host_system()
            self._solve_harmonic()
            B_x, B_y = self._cell_flux()
            return np.log(curves.reluctivity(peak_flux_density((B_x.reshape(-1)[items], B_y.reshape(-1)[items]))))

        run_effective_loop(self, self._effective_state, propose)

    def _cell_flux(self, unknown=None):
        """Host complex (B_x, B_y) window phasors of the last solve (or of a window unknown): H from
        the face fluxes at the cell centres over nu
        (axisymmetric: (B_r, B_z))."""
        host = self._host
        system = self.system
        flux_x, flux_y = face_fluxes_at_centres(host.operator, self._solution if unknown is None else unknown,
                                                system.dx_window, system.dy_window, host.held)
        sign = -1.0 if self._axisymmetric else 1.0   # flux = (H_y, -H_x) planar, (-H_z, H_r) axisymmetric
        return -sign * flux_y / host.nu_xx, sign * flux_x / host.nu_yy

    def state(self) -> dict:
        materials = self.domain.materials
        state = {name: getattr(self.fields, name) for name in AC_FIELD_NAMES}
        for array_name in self.material_schema:
            state[array_name] = getattr(materials, array_name)
        return state

    def surface_loss_density(self):
        """None: the tensor grid has no thin layers or impedance boundaries (MagneticACFEMPhysics's port)."""
        return None

    def winding_loss(self) -> float:
        """Resistive loss of the stranded coils [W/m planar, W axisymmetric]: Re R |I|^2 / 2 summed, x
        window_mirror_factor (a litz winding with its skin effect; its proximity loss is in magnetic_loss)."""
        return self.window_mirror_factor * sum(
            float(np.real(self._stranded_resistance(coil))) * 0.5 * abs(coil.value) ** 2
            for coil in self.coils if coil.conductor == 'stranded')

    def add_winding_loss(self, out) -> None:
        """Add the stranded coils' resistive loss density [W/m^3] (time average, in the drawn cells, as path /
        sigma_dc) to out; nothing with harmonic_losses, whose q_eddy holds it."""
        if self.harmonics is not None:
            return
        for coil in self.coils:
            if coil.conductor == 'stranded' and coil.value != 0:
                power = 0.5 * abs(coil.value) ** 2 * self._stranded_loss_shares(coil, False)
                add_to_cells(out[self.system.window], np.nonzero(coil.mask_window), power / self._coil_path(coil))

    def renderer(self):
        return MagneticACRenderer(self)

    def scalars(self) -> dict:
        """energy [J/m, J], eddy_loss / magnetic_loss [W/m, W] (time averages; displacement_current: electric_energy
        [J/m, J]) of the window times window_mirror_factor (its images on the model mirror planes), per coil
        COIL_RESULT_KEYS; with harmonic_losses the losses of the whole period and its own (HarmonicLosses.scalars), else
        with coils winding_loss; {} before a solve."""
        if self._n_harmonic_solves == 0:
            return {}
        power = face_power(self._host.operator, self._solution, self._host.held)
        ring = (2.0 * math.pi if self._axisymmetric else 1.0) * self.window_mirror_factor
        values = {'energy': 0.25 * ring * power.real,
                  'eddy_loss': self.window_mirror_factor * float(np.sum(self._q_eddy * self._cell_volume())),
                  'magnetic_loss': 0.5 * self.omega * ring * power.imag}
        if self.displacement:
            values['electric_energy'] = self.window_mirror_factor * self._electric_energy
        for coil in self.coils:
            result = self.coil_results(coil)
            values.update({f'{coil.name}_{key}': result[key] for key in COIL_RESULT_KEYS})
        values.update({f'{region.name}_loss': region.loss for region in self._core_losses.regions})
        if self.harmonics is not None:   # the means over the period in place of the fundamental's
            values.update(self.harmonics.scalars(self.coils))
        elif self.coils:
            values['winding_loss'] = self.winding_loss()
        return values

    def magnetic_stress_fields(self) -> tuple:
        """model.solver_hooks.MagneticStressSolver: ((B_x, B_y), (H_x, H_y)) full-grid complex64 PEAK phasors (exp(+j
        omega t)) on the backend, planar (x, y) or axisymmetric (r, z) cell values of the last solve, H = nu B with the
        solve's complex window reluctivity (mu_dc_loss, effective_curve nu_eff), i.e. the face-flux H at the centres;
        held cells 0; the PML ring edge-extended like B. RuntimeError before a solve."""
        host = self._host
        if self._n_harmonic_solves == 0 or host is None:
            raise RuntimeError(f"magnetic_fields_ac '{self.name}': the magnetic stress fields need a solve first")
        xp = self.xp
        fields = self.fields
        shape = fields.B_x_re.shape
        pad = tuple((part.start, size - part.stop) for part, size in zip(self.system.window, shape))
        flux, field = [], []
        for axis, reluctivity in (('x', host.nu_xx), ('y', host.nu_yy)):
            values = getattr(fields, f'B_{axis}_re').astype(np.complex64) + 1j * getattr(fields, f'B_{axis}_im')
            flux.append(values.astype(np.complex64, copy=False))
            field.append(xp.asarray(np.pad(reluctivity, pad, mode='edge'), dtype=np.complex64) * flux[-1])
        return tuple(flux), tuple(field)

    def work_counters(self) -> dict:
        """Solves (summary 'solvers' physics counters); factorisations / recycled GMRES are the 'linear' role's record,
        or added here for a private (script) solver."""
        counters = {'solves': self._n_harmonic_solves}
        if self.picard is not None and self.picard.n_runs:
            counters.update(self.picard.work_counters())
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_summary(self):
        """One log line: unknowns, circuit rows, solves, factorisations, recycled solves and the last factor size."""
        if self._host is None:
            return None
        n_rows = sum(1 for conductor in self._host.conductors if conductor.drive == 'current')
        factor = '' if self.host_factor_bytes is None else f', last factor {format_bytes(self.host_factor_bytes)}'
        solver = self.host_solver
        library = factor_label(solver.back_end)   # SuperLU, MUMPS, PARDISO (host) or cuDSS
        where = '' if solver.back_end in CUDSS_BACK_ENDS else 'host '
        return (f'{where}{library} at {self.frequency:.4g} Hz, {self._host.free_index.size:,} unknowns + {n_rows} '
                f'circuit rows, {self._n_harmonic_solves} solves, {solver.n_factorizations} factorisations, '
                f'{solver.n_recycled_solves} recycled ({solver.total_recycled_iterations} GMRES iterations){factor}')

    # --- magnetics API ------------------------------------------------------------

    def add_coil(self, name: str, mask, current: float = 1.0, phase: float = 0.0, turns: int = 1,
                 conductor: str = 'stranded', drive: str = 'current', voltage: float = 0.0,
                 fill_factor: float = 1.0, winding: str = 'uniform', strands: int = 1,
                 strand_diameter: float = 0.0) -> ACCoilRegion:
        """Stranded coil (J = turns * I / area, I = current e^(j phase deg), always current-driven) or solid conductor
        (circuit row: drive 'current' prescribes I, 'voltage' the loop voltage, V/m planar, V axisymmetric); a stranded
        winding 'litz' of `strands` round strands per turn [strand_diameter m] is homogenized (proximity permeability
        on its cells, skin impedance in its resistance; homogenization.py)."""
        drive, value = coil_drive(name, conductor, drive, current, voltage, phase, turns, fill_factor)
        system = self.system
        mask_window = system.window_mask(mask, f"coil '{name}'")
        mask_host = np.array(to_host(mask_window))   # a copy: to_host returns the live array on the cpu
        area = float(np.sum(np.outer(system.dx_window, system.dy_window)[mask_host]))
        if not area > 0.0:
            raise ValueError(f"coil '{name}' selects no window cell")
        fill, strand_radius = litz_winding(name, conductor, winding, turns, strands, strand_diameter, fill_factor,
                                           area, model_check_of(self.domain))
        coil = ACCoilRegion(name, mask_host, conductor, drive, value, int(turns), fill, area,
                            self._coil_mirror_factor(name, tensor_touched_faces(mask_host), conductor == 'solid'),
                            winding, strand_radius)
        if conductor == 'stranded':
            density = coil.turns * value / area
            self._applied_source_window += self.xp.where(mask_window, DTYPE(density.real), DTYPE(0.0))
            self._applied_imag_window += self.xp.where(mask_window, DTYPE(density.imag), DTYPE(0.0))
        self.coils.append(coil)
        self._host_dirty = True   # stranded cells lose their eddy currents, solid ones add a circuit row
        self._source_dirty = True
        return coil

    def add_core_loss(self, name, mask, parameters) -> CoreLossRegion:
        """core_loss feature (core_loss.CoreLossParameters) on the masked window cells: its density joins q_core and
        its totals (x window_mirror_factor, whole rings axisymmetric) the scalars at every solve."""
        window_mask = np.array(to_host(self.system.window_mask(mask, f"core_loss '{name}'")), dtype=bool)
        region = self._core_losses.add(name, window_mask, parameters)
        self._source_dirty = True   # a solve publishes q_core
        return region


    def add_lamination(self, name: str, mask, normal: str, stacking_factor: float,
                       thickness: float) -> LaminationRegion:
        """Laminated core on the masked cells (homogenization.py): sheets of the cells' (isotropic) mu_dc and sigma_dc,
        `thickness` [m] each, normal along 'x', 'y' or 'out_of_plane' (axisymmetric x = r, y = z, out of plane = phi),
        stacking factor = sheet share; complex in-plane / series normal permeability, no eddy current of its own."""
        if normal not in LAMINATION_NORMALS_2D:
            raise ValueError(f"laminated core '{name}': normal must be one of {LAMINATION_NORMALS_2D}, got {normal!r}")
        mask_host = np.array(to_host(self.system.window_mask(mask, f"laminated core '{name}'")))
        if not mask_host.any():
            raise ValueError(f"laminated core '{name}' selects no window cell")
        region = LaminationRegion(name, mask_host, normal, float(stacking_factor), float(thickness))
        self.laminations.append(region)
        self._host_dirty = True
        return region

    def impedance_matrix(self, fields=None) -> tuple:
        """(coil names, complex Z [n, n]) of the last solve's operator by superposition: coil j alone at unit current
        (current-driven solid conductors at 0 A otherwise; held potentials, external field and other sources off), one
        direct re-solve per coil on the kept factor (fields: unit_fields(), solved here when None); Z_ij = V_i / I_j of
        the unfolded coils (coil_results' mirror conventions). Stranded diagonal includes the (litz: complex) winding
        resistance. Voltage-driven solid conductors are refused."""
        fields = self.unit_fields() if fields is None else fields
        return tuple(coil.name for coil in self.coils), self.coil_voltages(fields).T

    def driven_fields(self, currents, steady=False) -> DrivenFields:
        """DrivenFields (potential: the window unknown, r A_phi axisymmetric) of the unfolded coil currents (m, coils)
        [A], everything else off; one back-substitution per pattern. steady: the direct-current limit (currents by
        resistance, no field solved)."""
        host = self._host
        currents = np.asarray(currents, dtype=np.complex128)
        drawn = currents / np.array([coil.mirror_factor if coil.conductor == 'solid' else 1.0 for coil in self.coils])
        index = {coil.name: position for position, coil in enumerate(self.coils)}
        solid = [index[conductor.name] for conductor in host.coil_rows]
        passive = np.zeros((currents.shape[0], host.n_pieces), dtype=np.complex128) if host.n_pieces else None
        drives = np.zeros(currents.shape, dtype=np.complex128)
        potential = np.zeros((currents.shape[0], *host.held.shape), dtype=np.complex128)
        if steady:
            drives[:, solid] = drawn[:, solid] / np.array([conductor.conductance for conductor in host.coil_rows])
            return DrivenFields(currents, potential, drives, True, passive)
        n_free = host.free_index.size
        matrix, _ = bordered_system(host.matrix_free, np.zeros(n_free), host.conductors, self.omega)
        for row in range(currents.shape[0]):
            source = np.zeros(host.held.shape, dtype=np.complex128)
            for position, coil in enumerate(self.coils):
                if coil.conductor == 'stranded':
                    source[coil.mask_window] += coil.turns * drawn[row, position] / coil.area
            rhs = np.concatenate([(source * host.cell_area).ravel()[host.free_index],
                                  drawn[row, solid] / (1j * self.omega), np.zeros(host.n_pieces)])
            solution = self._factor.solve(matrix, rhs, self._operator_revision)
            potential[row].reshape(-1)[host.free_index] = solution[:n_free]
            drives[row, solid] = solution[n_free:n_free + len(solid)]
            if passive is not None:
                passive[row] = solution[n_free + len(solid):]
        return DrivenFields(currents, potential, drives, passive=passive)

    def _coil_linkages(self, potential) -> np.ndarray:
        """(m, coils) turns int A dA / area of window unknowns (m, nx, ny): flux linkage of the drawn coil per radian /
        m."""
        area = self._host.cell_area
        return np.stack([coil.turns / coil.area * (potential[:, coil.mask_window] @ area[coil.mask_window])
                         for coil in self.coils], axis=1)

    # --- loss forms of driven fields (windings.py) -------------------------------------------------
    @property
    def n_loss_items(self) -> int:
        return self.system.n_window

    def loss_item_mask(self, mask) -> np.ndarray:
        """Host bool per window cell (flat) of a full-grid model mask (a material region, a selection)."""
        return np.asarray(to_host(mask), dtype=bool).reshape(self.fields.A_re.shape)[self.system.window].reshape(-1)

    def winding_devices(self) -> list:
        return [(coil.name, coil.mask_window.reshape(-1), coil.mirror_factor) for coil in self.coils]

    def loss_items(self) -> np.ndarray:
        """Flat indices of the window cells that can lose power at some frequency."""
        host = self._host
        lossy = (host.sigma_eddy != 0.0) | (host.nu_xx.imag != 0.0) | (host.nu_yy.imag != 0.0)
        for coil in self.coils:
            lossy = lossy | coil.mask_window
        return np.flatnonzero(lossy & ~host.held)

    def loss_forms(self, fields, labels, count) -> tuple:
        """(ohmic, magnetic) Hermitian forms (count, m, m) [Ohm/m planar, Ohm axisymmetric] of the drawn window cells'
        loss, summed per label (n_window,) (-1: left out): (1/2) I^H R I, at the current frequency or (steady) for
        direct currents; stranded coils with their resistance, spread as path / sigma_dc. Magnetic loss with the cell
        centres' B, as q_magnetic (the operator itself averages nu over two cells: they differ at an interface)."""
        host = self._host
        patterns = fields.currents.shape[0]
        ohmic = np.zeros((count, patterns, patterns), dtype=np.complex128)
        magnetic = np.zeros_like(ohmic)
        drive = np.zeros((patterns, *host.held.shape), dtype=np.complex128)
        for index, coil in enumerate(self.coils):
            if coil.conductor == 'solid':
                drive[:, coil.mask_window] = fields.drives[:, index, None]
            else:
                resistance = np.zeros(host.held.shape)
                resistance[coil.mask_window] = self._stranded_loss_shares(coil, fields.steady)
                add_resistance(ohmic, labels, resistance.reshape(-1), fields.currents[:, index])
        if fields.passive is not None:
            drive += host.piece_drives(fields.passive)
        kept = ~host.held & (labels.reshape(host.held.shape) >= 0)
        volume = self._cell_volume()
        eddy = kept & (host.sigma_eddy != 0.0)
        if eddy.any():
            radius = np.broadcast_to(host.radius, host.held.shape)[eddy]
            field = ((drive[:, eddy] - 1j * self.omega * fields.potential[:, eddy]) / radius).T[:, None, :]
            add_products(ohmic, labels[eddy.reshape(-1)], field,
                         (host.sigma_eddy[eddy] * volume[eddy])[:, None, None] * field)
        lossy = kept & ((host.nu_xx.imag != 0.0) | (host.nu_yy.imag != 0.0))
        if lossy.any() and not fields.steady:
            flux = self._pattern_flux(fields, lossy)   # (cells, 2, m)
            weight = self.omega * np.stack([host.nu_xx.imag[lossy], host.nu_yy.imag[lossy]], axis=-1)
            add_products(magnetic, labels[lossy.reshape(-1)], flux, (weight * volume[lossy][:, None])[..., None] * flux)
        return ohmic, magnetic

    def surface_loss_forms(self, fields) -> dict:
        """{}: no thin layer or impedance boundary on rectangular cells."""
        return {}

    def surface_heat_items(self) -> np.ndarray:
        return np.zeros(0, dtype=np.int64)

    def surface_heat_forms(self, fields, items) -> np.ndarray:
        return np.zeros((0, *2 * fields.currents.shape[:1]), dtype=np.complex128)

    def lossy_layer_names(self) -> tuple:
        return ()

    def _pattern_flux(self, fields, cells) -> np.ndarray:
        """(cells, 2, m) B phasors of the patterns in the masked window cells, without an applied field's share."""
        still = self._cell_flux(np.zeros(self._host.held.shape, dtype=np.complex128))
        return np.stack([np.stack([(part - rest)[cells] for part, rest in zip(self._cell_flux(values), still)], axis=-1)
                         for values in fields.potential], axis=-1)

    # --- what harmonic_losses reads and writes (harmonic_losses.py) ---------------------------------
    def _foreign_sources(self) -> bool:
        return bool(self.xp.any(self._source_window != 0.0) or np.any(self._host.held_drive != 0.0)
                    or np.any(self._host.held_values != 0.0))

    def show_fields(self, fields) -> None:
        """Take the first pattern of `fields` (solved on the current operator) as the solution, its currents as the
        coils'."""
        self._carry(fields.currents[0])
        density = np.zeros(self._host.held.shape, dtype=np.complex128)
        for coil in self.coils:
            if coil.conductor == 'stranded':
                density[coil.mask_window] += coil.turns * coil.value / coil.area
        for array, values in ((self._applied_source_window, density.real), (self._applied_imag_window, density.imag)):
            array[...] = self.xp.asarray(values, dtype=DTYPE)
        self._solution = fields.potential[0].copy()
        self._conductor_drives = {coil.name: complex(value) for coil, value in zip(self.coils, fields.drives[0])
                                  if coil.conductor == 'solid'}
        self._piece_drives = np.zeros(0, dtype=np.complex128) if fields.passive is None else fields.passive[0].copy()
        self._n_harmonic_solves += 1

    def _core_mask(self) -> np.ndarray:
        return (self._core_losses.region_of >= 0).reshape(self._host.held.shape)

    def core_points(self) -> tuple:
        """(flat window cell, volume) of the cells in the core_loss regions."""
        mask = self._core_mask()
        return np.flatnonzero(mask), self._cell_volume()[mask]

    def core_point_flux(self, fields) -> np.ndarray:
        """(m, points, 2) B phasors of the patterns at core_points (empty without a core_loss region)."""
        return np.transpose(self._pattern_flux(fields, self._core_mask()), (2, 0, 1))

    def publish_losses(self, items, ohmic, magnetic, layer_items, layers, core) -> None:
        """Loss per window cell [W/m planar, W axisymmetric, drawn] (items, ohmic, magnetic; core: (hysteresis,
        classical, excess) over all cells, None without) as densities in q_eddy, q_magnetic and q_core, the last
        one's regions with their totals; edge-extended into the PML ring."""
        volume = self._cell_volume()

        def write(name, chosen, power):
            density = np.zeros(volume.size)
            density[chosen] = power
            getattr(self.fields, name)[self.system.window] = self.xp.asarray(
                (density.reshape(volume.shape) / volume).astype(np.float32))
        write('q_eddy', items, ohmic)
        write('q_magnetic', items, magnetic)
        if core is not None:
            write('q_core', slice(None), sum(core))
            regions = self._core_losses.items
            self._core_losses.set_totals(regions, [part[regions] for part in core], self.window_mirror_factor)
        for destination, source in self._derived_pml_copies:
            self.xp.copyto(destination, source)

    def _ring(self) -> float:
        return 2.0 * math.pi if self._axisymmetric else 1.0

    def _label(self) -> str:
        return f"magnetic_fields_ac '{self.name}'"

    def _stranded_resistance(self, coil, steady=False):
        """Winding resistance of a stranded coil [Ohm/m planar, Ohm axisymmetric] before the mirror factor: R_dc from
        the cells' sigma_dc and fill factor, a litz winding times its complex skin factor (homogenization.py; steady:
        for direct current, without it)."""
        sigma = self._host.sigma[coil.mask_window]
        resistance = stranded_resistance(coil.turns, coil.fill_factor, coil.area, self._coil_path(coil), sigma)
        if coil.winding == 'litz' and not steady:
            resistance *= litz_resistance_factor(self.omega, sigma, coil.strand_radius, coil.fill_factor,
                                                 f"magnetic_fields_ac '{self.name}': litz coil '{coil.name}'",
                                                 model_check_of(self.domain))
        return resistance

    def _coil_path(self, coil) -> np.ndarray:
        """Cell area (planar) or area x 2 pi r (axisymmetric) of the coil's cells."""
        return self._cell_volume()[coil.mask_window]

    def _stranded_loss_shares(self, coil, steady) -> np.ndarray:
        """Re _stranded_resistance over the coil's cells (uniform current density: path / sigma_dc each)."""
        sigma = self._host.sigma[coil.mask_window]
        share = np.where(sigma != 0.0, self._coil_path(coil) / np.where(sigma != 0.0, sigma, 1.0), 0.0)
        total = share.sum()
        return np.real(self._stranded_resistance(coil, steady)) * (share / total if total != 0.0 else share)

    def coil_results(self, coil: ACCoilRegion) -> dict:
        """Complex current and loop voltage (stranded: R I + j omega flux linkage, R from the coil cells' sigma_dc and
        fill_factor; solid: the circuit unknown), Z = V / I -> resistance Re Z, inductance Im Z / omega, power
        Re(V I*) / 2; planar per unit length (A, V/m, Ohm/m, H/m, W/m), axisymmetric whole rings (A, V, Ohm, H, W).
        A coil reaching mirror planes is the unfolded one (mirror_factor f): stranded in series (voltage x f at the
        same current), solid in parallel (current x f at the same voltage)."""
        if self._n_harmonic_solves == 0:
            raise RuntimeError(f"magnetic_fields_ac '{self.name}': coil '{coil.name}' needs a solve first")
        host = self._host
        mask = coil.mask_window
        ring = 2.0 * math.pi if self._axisymmetric else 1.0
        unknown = self._solution
        if coil.conductor == 'stranded':
            current = coil.value
            linkage = coil.turns * ring * complex(np.sum(unknown[mask] * host.cell_area[mask])) / coil.area
            voltage = coil.mirror_factor * (self._stranded_resistance(coil) * current + 1j * self.omega * linkage)
        else:
            drive_value = self._conductor_drives[coil.name]
            weights = (host.admittivity(self.omega) * host.cell_area / host.radius)[mask]
            current = coil.mirror_factor * complex(np.sum(weights * (drive_value - 1j * self.omega * unknown[mask])))
            voltage = ring * drive_value
        return {**coil_result_values(current, voltage, self.omega, coil.conductor, coil.drive),
                'mirror_factor': coil.mirror_factor}

    def field_energy(self) -> float:
        """Time-averaged magnetic energy (1/4) Re(u^H K u) of the free cells [J/m planar, J axisymmetric]."""
        return self.scalars().get('energy', math.nan)

    def warm_start_fields(self) -> dict:
        """Host copy of the coupled source (the direct solve needs no starting unknown)."""
        return {'source': np.array(to_host(self._source_window))}

    def seed_warm_start(self, fields) -> tuple:
        self.xp.copyto(self._source_window, self.xp.asarray(fields['source'], dtype=DTYPE))
        self._source_dirty = True
        return ('J_coupled',)

    # --- internals ------------------------------------------------------------

    def _assemble(self):
        """Real window assembly for its checks (mu_dc, held cells, anchors), then its float64 A_solve values dropped:
        nothing solves the real system (build_rhs / solve raise 'assemble before ...'), so they would only sit beside
        the complex factor (cuDSS: on the device at the run's peak). The face conductances and assembled c it keeps
        are error_indicator's (flux_jump_indicator); the next assembly rebuilds A_solve on the kept pattern."""
        super()._assemble()   # real operator: mu_dc check, held cells, anchor check
        self.system.A_solve = None
        self._host_dirty = True

    def _cell_volume(self):
        """Host cell volumes: dx dy planar, ring 2 pi r_c dr dz axisymmetric."""
        host = self._host
        return host.cell_area * (2.0 * math.pi * host.radius if self._axisymmetric else 1.0)

    def _complex_reluctivities(self):
        """Host (nu_xx, nu_yy) = 1 / (mu0 (mu_dc - j mu_dc_loss)) of the window (mu_dc_loss only when allocated);
        effective_curve cells take exp(state) / (1 - j mu_dc_loss / mu_dc) on both axes."""
        materials = self.domain.materials
        window = self.system.window
        mu_xx = to_host(materials.mu_dc_xx[window]).astype(np.float64)
        mu_yy = to_host(materials.mu_dc_yy[window]).astype(np.float64)
        loss = 0.0
        if 'mu_dc_loss' in materials.property_names():
            loss = to_host(materials.mu_dc_loss[window]).astype(np.float64)
            check_magnetic_loss(loss, f"magnetic_fields_ac '{self.name}'", model_check_of(self.domain))
        nu_xx, nu_yy = 1.0 / (MU0 * (mu_xx - 1j * loss)), 1.0 / (MU0 * (mu_yy - 1j * loss))
        if self._effective is not None:
            items = self._effective.items
            loss_items = np.broadcast_to(loss, mu_xx.shape).reshape(-1)[items]
            effective = np.exp(self._effective_state) * loss_factor(mu_xx.reshape(-1)[items], loss_items)
            nu_xx.reshape(-1)[items] = effective
            nu_yy.reshape(-1)[items] = effective
        return nu_xx, nu_yy

    def _conductivity(self):
        """Host sigma_dc of the window seen by the out-of-plane current (isotropic in-plane components required)."""
        materials = self.domain.materials
        window = self.system.window
        sigma_xx = to_host(materials.sigma_dc_xx[window]).astype(np.float64)
        sigma_yy = to_host(materials.sigma_dc_yy[window]).astype(np.float64)
        check_conductivity(sigma_xx, f"magnetic_fields_ac '{self.name}'", model_check_of(self.domain))
        if not np.array_equal(sigma_xx, sigma_yy):
            raise NotImplementedError(f"magnetic_fields_ac '{self.name}': the eddy current flows out of the plane, so "
                                      'it needs sigma_dc_xx = sigma_dc_yy (an anisotropic sigma_dc has no defined '
                                      'out-of-plane value here): use the isotropic sigma_dc')
        return sigma_xx

    def _permittivity(self):
        """Host window eps_dc seen by the out-of-plane field (isotropic in-plane components required), None when no
        material set eps_dc (vacuum, 1); read only with displacement_current."""
        materials = self.domain.materials
        window = self.system.window
        values = permittivity_columns(
            materials, PERMITTIVITY_ARRAYS,
            lambda name: to_host(getattr(materials, name)[window]).astype(np.float64).reshape(-1),
            f"magnetic_fields_ac '{self.name}'")
        if values is None:
            return None
        return out_of_plane_permittivity(values, f"magnetic_fields_ac '{self.name}'").reshape(self.system.window_shape)

    def _build_host_system(self):
        """Host operator K(nu) / r-form + j omega sigma A / r, held-cell elimination and the conductor rows."""
        system = self.system
        issue = runtime_size_issue(size_issue('scipy_splu', *system.window_shape, False, False), self.host_solver,
                                   math.prod(system.window_shape))
        if issue is not None and issue[0] == 'error':
            raise ValueError(f"magnetic_fields_ac '{self.name}': {issue[1]}")
        dx, dy = system.dx_window, system.dy_window
        nu_xx, nu_yy = self._complex_reluctivities()
        sigma = self._conductivity()
        radius = (self._x_centres if self._axisymmetric else np.ones_like(self._x_centres))[:, None]
        held = np.array(to_host(system.fixed_user))   # a copy (the live mask on the cpu)
        stranded = np.zeros(system.window_shape, dtype=bool)
        for coil in self.coils:
            if coil.conductor == 'stranded':
                stranded |= coil.mask_window
        laminated = np.zeros(system.window_shape, dtype=bool)
        litz = [(coil.name, coil.mask_window, coil.strand_radius, coil.fill_factor) for coil in self.coils
                if coil.winding == 'litz']
        if self.laminations or litz:
            nu_xx, nu_yy, laminated = homogenized_reluctivities(nu_xx, nu_yy, sigma, self.omega, self.laminations,
                                                                litz, f"magnetic_fields_ac '{self.name}'",
                                                                model_check_of(self.domain))
        eddy = ~(stranded | held | laminated)   # cells whose eddy (and displacement) current flows
        sigma_eddy = np.where(eddy, sigma, 0.0)
        permittivity = None
        if self.displacement:   # eps0 eps_dc of every eddy cell, vacuum (unset eps_dc = 1) included
            eps = self._permittivity()
            permittivity = absolute_permittivity(np.where(eddy, 1.0 if eps is None else eps, 0.0))
        cell_area = np.outer(dx, dy)
        # sigma A / r_c [c]: the midpoint of int sigma A_phi dA = int sigma psi / r dA, exact for A_phi linear in r
        # across the cell (the uniform-field mode psi = B r^2 / 2 on any r widths); complex sigma + j omega eps0 eps_dc
        # with the displacement current
        admittivity = sigma_eddy if permittivity is None else sigma_eddy + 1j * self.omega * permittivity
        sigma_weight = admittivity * cell_area / radius
        bcs = {face: getattr(self.bcs, face) for face in FACES}   # axisymmetric x_lo: conductance_factor 2 (axis)
        operator = self._operator_with(nu_xx, nu_yy, held, bcs, radius, 1j * self.omega * sigma_weight)
        held_flat = held.ravel()
        free_index = np.flatnonzero(~held_flat)
        held_index = np.flatnonzero(held_flat)
        held_values = to_host(system.fixed_user_values).astype(np.float64).ravel()[held_index]
        rows = operator.matrix[free_index]
        positions = np.full(held_flat.size, -1)
        positions[free_index] = np.arange(free_index.size)
        conductors = []
        for coil in self.coils:
            if coil.conductor != 'solid':
                continue
            cells = np.flatnonzero(coil.mask_window.ravel() & ~held_flat)
            weights = sigma_weight.ravel()[cells]   # complex with the displacement current
            if not np.sum(sigma_eddy.ravel()[cells]) > 0.0:
                raise ValueError(f"magnetic_fields_ac '{self.name}': solid conductor '{coil.name}' has no conducting "
                                 'free cell (sigma_dc > 0)')
            value = coil.value if coil.drive == 'current' or not self._axisymmetric else coil.value / (2.0 * math.pi)
            conductance = complex(np.sum(weights)) if permittivity is not None else float(np.sum(weights))
            conductors.append(ConductorRow(coil.name, positions[cells], weights, coil.drive, value, conductance))
        pieces, n_pieces = self._isolated_cells(sigma_eddy, held)
        by_piece = [] if not n_pieces else np.split(
            np.argsort(pieces, axis=None, kind='stable'), np.cumsum(np.bincount(pieces.ravel() + 1)))[1:-1]
        for piece, cells in enumerate(by_piece):
            weights = sigma_weight.ravel()[cells]
            conductors.append(ConductorRow(f'(passive piece {piece + 1})', positions[cells], weights, 'current', 0j,
                                           complex(np.sum(weights))))
        # the kept operator drops its full complex CSR: only its face conductances / terms are read after this (fields,
        # power, indicator); the eliminated matrix_free is the one kept beside the factor
        self._host = _HostSystem(
            replace(operator, matrix=None), held, held_index, held_values, free_index, rows[:, free_index].tocsr(),
            operator.boundary_rhs.ravel()[free_index] - rows[:, held_index] @ held_values, tuple(conductors),
            nu_xx, nu_yy, sigma, sigma_eddy, radius, cell_area, permittivity, pieces, n_pieces)
        self._operator_revision += 1
        self._host_dirty = False

    def _isolated_cells(self, sigma_eddy, held) -> tuple:
        """passive_cells of the conducting cells outside the solid coils in a planar applied field (None, 0 else):
        each piece's net current is held at 0 (passive_pieces header)."""
        if self._axisymmetric or self._external_ring_held is None:
            return None, 0
        flux, ring = self._external_ring_held
        pieces, count = passive_cells(self._passive_metal(sigma_eddy),
                                      stopped_cells(held, ring, flux, self.mirror_faces))
        return (pieces, count) if count else (None, 0)

    def _passive_metal(self, sigma_eddy) -> np.ndarray:
        """Host bool window mask of the conducting cells outside the solid coils."""
        metal = sigma_eddy != 0.0
        for coil in self.coils:
            if coil.conductor == 'solid':
                metal &= ~coil.mask_window
        return metal

    def finished_run_warnings(self) -> list:
        """The loose metal beside coils that carries a net current in the phasor solution shown now (passive_pieces
        header); nothing in an external field."""
        host = self._host
        if (host is None or self._solution is None or self._axisymmetric or self._external_field_set
                or all(getattr(self.bcs, face).kind == 'neumann' for face in FACES) and not host.held.any()):
            return []
        from scipy.ndimage import binary_dilation
        stopped = binary_dilation(host.held)
        stopped[[0, -1], :] = stopped[:, [0, -1]] = True
        numbers, count = passive_cells(self._passive_metal(host.sigma_eddy), stopped)
        if not count:
            return []
        points = np.stack(np.meshgrid(self._x_centres, self._y_centres, indexing='ij'), axis=-1).reshape(-1, 2)
        loose = LoosePieces(numbers.ravel(), count, points, np.zeros(numbers.size, dtype=bool))
        total, conduction = ((to_host(getattr(self.fields, f'{name}_re'))[self.system.window] + 1j * to_host(getattr(
            self.fields, f'{name}_im'))[self.system.window]) * host.cell_area for name in ('J_total', 'J_conduction'))
        loose.add(conduction.ravel(), [complex(total[coil.mask_window].sum()) for coil in self.coils])
        text = loose.warning(f"magnetic_fields_ac '{self.name}'", AC_CURE)
        return [] if text is None else [text]

    def _operator_with(self, nu_xx, nu_yy, held, bcs, radius, diagonal_extra):
        """HostOperator K(nu) + diag(diagonal_extra): the face conductances and stencil CSR kept while nu, the held
        cells and the BCs stay (a sigma-only change, e.g. sigma_dc(heat_T), re-adds only the j omega sigma diagonal)."""
        bc_key = tuple((face, bc.kind, bc.value, bc.h, bc.external, bc.conductance_factor) for face, bc in bcs.items())
        kept = self._kept_operator
        if not (kept is not None and kept[3] == bc_key and np.array_equal(kept[0], nu_xx)
                and np.array_equal(kept[1], nu_yy) and np.array_equal(kept[2], held)):
            system = self.system
            # axisymmetric: the psi-form half cells of the real system (_half_x, MagneticPhysics._bind_geometry)
            base = assemble_operator(nu_yy / radius, nu_xx / radius, system.dx_window, system.dy_window, held, bcs,
                                     np.zeros(held.shape), self._half_x)
            kept = self._kept_operator = (nu_xx, nu_yy, held, bc_key, base)
        base = kept[4]
        # every diagonal entry is stored (the stencil's COO lists each cell): a new data array on the same index arrays
        matrix = base.matrix.copy()
        matrix.setdiag(matrix.diagonal() + np.asarray(diagonal_extra).ravel())
        return HostOperator(matrix, base.boundary_rhs, base.conductance_x, base.conductance_y, base.face_terms)

    def _solve_harmonic(self):
        """One complex solve: direct with the current factorisation, recycled GMRES after an operator change,
        refactorised when that misses; stores the window unknown and the solid conductors' v_k."""
        host = self._host
        source = ((to_host(self._source_window).astype(np.float64)
                   + to_host(self._applied_source_window).astype(np.float64)
                   + 1j * to_host(self._applied_imag_window).astype(np.float64)) * host.cell_area)
        matrix, rhs = bordered_system(host.matrix_free, host.held_drive + source.ravel()[host.free_index],
                                      host.conductors, self.omega)
        solution = self._factor.solve(matrix, rhs, self._operator_revision)
        n_free = host.free_index.size
        unknown = np.zeros(host.held.size, dtype=np.complex128)
        unknown[host.held_index] = host.held_values
        unknown[host.free_index] = solution[:n_free]
        self._solution = unknown.reshape(host.held.shape)
        border = iter(solution[n_free:])
        self._conductor_drives = {conductor.name: complex(next(border)) if conductor.drive == 'current'
                                  else conductor.value for conductor in host.coil_rows}
        self._piece_drives = np.array(list(border), dtype=np.complex128)
        self._n_harmonic_solves += 1

    def _update_fields(self):
        """Phasor fields from the solution (host float64, one transfer each): B = H / nu from the face fluxes, E = (v_k -
        j omega u) / r, J_conduction = sigma_eddy E, q_eddy = sigma_eddy |E|^2 / 2, q_magnetic = omega Im(nu) |B|^2 / 2,
        w_mag = Re(nu) |B|^2 / 4 (J_total adds j omega eps0 eps_dc E with the displacement current, whose electric
        energy (1/4) int eps0 eps_dc |E|^2 dV is kept for the scalars); edge-extended into the PML ring."""
        host = self._host
        system = self.system
        unknown = self._solution
        held = host.held
        B_x, B_y = self._cell_flux()
        drive = np.zeros(unknown.shape, dtype=np.complex128)
        for coil in self.coils:
            if coil.name in self._conductor_drives:
                drive[coil.mask_window] = self._conductor_drives[coil.name]
        if host.n_pieces:
            drive += host.piece_drives(self._piece_drives)
        field_E = np.where(held, 0.0, (drive - 1j * self.omega * unknown) / host.radius)
        J_conduction = host.sigma_eddy * field_E
        self._q_eddy = 0.5 * host.sigma_eddy * np.abs(field_E) ** 2
        J_total = (to_host(self._source_window) + to_host(self._applied_source_window)
                   + 1j * to_host(self._applied_imag_window) + J_conduction)
        if host.permittivity is not None:   # the displacement current and its electric energy
            J_total = J_total + 1j * self.omega * host.permittivity * field_E
            self._electric_energy = 0.25 * float(np.sum(host.permittivity * np.abs(field_E) ** 2 * self._cell_volume()))
        B_x2, B_y2 = np.abs(B_x) ** 2, np.abs(B_y) ** 2
        q_core = self._core_density(B_x, B_y)
        potential = unknown / host.radius
        values = {'A_re': potential.real, 'A_im': potential.imag, 'A_abs': np.abs(potential),
                  'B_x_re': B_x.real, 'B_x_im': B_x.imag, 'B_y_re': B_y.real, 'B_y_im': B_y.imag,
                  'B_abs': np.sqrt(B_x2 + B_y2),
                  'J_conduction_re': J_conduction.real, 'J_conduction_im': J_conduction.imag,
                  'J_total_re': J_total.real, 'J_total_im': J_total.imag, 'J_total_abs': np.abs(J_total),
                  'q_eddy': self._q_eddy,
                  'q_magnetic': 0.5 * self.omega * (host.nu_xx.imag * B_x2 + host.nu_yy.imag * B_y2),
                  'w_mag': 0.25 * (host.nu_xx.real * B_x2 + host.nu_yy.real * B_y2), 'q_core': q_core}
        window = system.window
        xp = self.xp
        for name, array in values.items():
            getattr(self.fields, name)[window] = xp.asarray(array.astype(np.float32))
        self._extend_into_pml()
        for destination, source in self._derived_pml_copies:
            xp.copyto(destination, source)

    def _core_density(self, B_x, B_y) -> np.ndarray:
        """Window q_core [W/m^3] of the core_loss regions at the cell B phasors (window arrays) and their totals."""
        q_core = np.zeros(B_x.shape)
        core = self._core_losses
        if not core:
            return q_core
        items = core.items
        flux = (B_x.reshape(-1)[items], B_y.reshape(-1)[items])
        parts = core.harmonic_densities(core.parameter_arrays(items), flux, self.frequency)
        volume = self._cell_volume().reshape(-1)[items]
        core.set_totals(items, [part * volume for part in parts], self.window_mirror_factor)
        q_core.reshape(-1)[items] = sum(parts)
        return q_core

    def _indicator_flux(self):
        """error_indicator's flux: the complex host face fluxes of the last phasor solve (|jump|^2 per face)."""
        if self._host is None or self._solution is None:
            raise ValueError(f"magnetic_fields_ac '{self.name}' has no phasor solve yet")
        system = self.system
        return face_fluxes_at_centres(self._host.operator, self._solution, system.dx_window, system.dy_window,
                                      self._host.held)
