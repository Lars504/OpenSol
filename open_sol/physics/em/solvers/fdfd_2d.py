"""2D FDFD electromagnetics: one sparse Helmholtz solve per angular frequency for E_z ('ez') or H_z ('hz') on the A1
Yee operators (Bloch k != 0 on the wrap entries), with phasor sources, harmonic monitors, conducting sheets and the EM
loss protocol."""
import cmath
import math
import time
from dataclasses import replace

import numpy as np
from ....core.backend import check_backend_array, host_copy, to_host, write_host_into

from ....core.constants import C0, DTYPE, EPS0, FACES, MU0
from ....core.error_indicators import energy_interpolation_indicator
from ....core.gpu_memory import format_bytes
from ....core.model_check import model_check_of
from ....core.solver_base import PhysicsSolver
from ..adjoint import (OBJECTIVE_QUANTITIES, EpsSensitivity, FieldFunctionObjective, FluxObjective,
                       IntensityObjective, ModePowerObjective, eps_sensitivity, is_objective, objectives_unit)
from ....core.cut_cells import union_test
from ....core.metric import window_metric
from ..bloch_bands import BlochPencil, live_block, solve_band_diagrams, yee_axis_positions
from ..boundaries import MIRROR_TYPES, WALL_SIGNS, BCType, solver_boundary_config
from ..conformal_pec import build_conformal_fdfd
from ....core.design_density import DesignRegion, paint_regions
from ..design_mixture import adopt_design_poles, region_mixture
from ..eigenfrequency import solve_resonances
from ....solvers.arpack_shift_invert import LDLT_FACTORIZATIONS, ArpackShiftInvertSolver
from ....solvers.cudss_factor import CudssAccuracyError, is_cudss_factor
from ....solvers.host_direct import HOST_DIRECT_BACK_ENDS
from ....solvers.line_block import LineBlockFactorization, LineBlockSolver, RejectedLineBlockSolve
from ....solvers.reduced_basis import ResidualReducedBasis
from ....solvers.direct_estimates import qr_workspace_bytes, runtime_superlu_sized, size_issue
from ....solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from ..fdfd_line_block import LINE_BLOCK_TEXT, WavelengthBatchPlan, fdfd_block_axis, fdfd_layout
from ..fdfd_monitors import HarmonicFluxMonitor, HarmonicNearToFar, HarmonicProbe, forget_record
from ..fdfd_power_balance import harmonic_power_balance, harmonic_source_power, power_balance_skip_reason
from ..fdfd_ports import HarmonicModeMonitor, ModeSourcePhasor
from ..fdfd_sources import (ElectricDipolePhasor, FocusedBeamPhasor, MagneticCurrentPhasor, PlaneWavePhasor,
                            PointCurrentPhasor, SheetCurrentPhasor)
from ..focused_beam import DriveFields, FocusedBeamDrive, focused_beam_line
from ..harmonic import (HarmonicSystem, absorbed_power_ez, absorbed_power_hz, cell_permeability, cell_permittivity,
                        face_mean_at_centres, off_diagonal_entries)
from ..index_reference import OFF_DIAGONAL_ARRAY
from ..materials import (GYRATION_Z, check_pole, material_solution_state, register_em_arrays,
                         restore_material_solution, tfsf_outline_warnings)
from ..operators import (EDifference, KeptYeeOperators, active_coupling_faces, bloch_wrap_phases,
                         helmholtz_operator, off_diagonal_face_couplings, pin_image_cells, stretched_cell_areas,
                         yee_e_differences, yee_operators)
from ..placement import (PERMITTIVITY_ARRAYS, box_window_faces, electric_dipole_faces,
                         flux_line_cells, line_mirror_factor, mirror_planes, near_to_far_box_cells, point_source_cell,
                         port_cells, probe_cell, require_polarization, sheet_line, tfsf_box_cells, tfsf_open_faces)
from ..renderer import FDFDRendererEz, FDFDRendererHz
from ..nonlinear_coupling import ISOTROPY_TOLERANCE, ModeField, ModeWindow, window_rows_energy
from ..resonance_budget import StoredEnergyMonitor, interior_window_rows, pencil_budget, port_budget, port_power
from ..resonance_mode_shape import scalar_grid_shape
from ..resonance_shifts import MultiShiftResonances
from ..resonance_tuning import (ResonancePeak, design_cells, has_objective, objective_value, omega_window,
                                solve_at_peak, strongest_resonance)
from ..sheet_conductivity import ConductingSheet, SheetConductivity
from ..sources import bloch_line_phase
from ..subpixel_smoothing import SubpixelSmoothing
from ..yee_grid import cell_row, cpml_grading_cell_size, face_average, face_pec, grid_cell_widths, lower_face
from .fdtd_2d_base import add_pec_cells, record_dispersive_region
from .harmonic_shell import COMPONENT_UNITS, HarmonicEMShell
from .host_fdfd import fell_back_to_superlu
from .kept_factor import KeptFactor


def _loss_imaginary_part(cell_eps, host_eps, name):
    """float32 Im(cell eps) on the run backend (HarmonicSystem.loss_eps_imag, q_abs's only per-solve read of the cell
    eps) from the assembly's complex128 cells; ValueError naming `name` when the host copy holds a non-zero |Im eps|
    outside float32's normal range (it would flush to 0 or overflow: those cells' q_abs lost). One host pass per
    assembly over the copy it already made, no device sync."""
    magnitude = np.abs(host_eps.imag)
    limits = np.finfo(np.float32)
    lost = (magnitude != 0.0) & ((magnitude < limits.tiny) | (magnitude > limits.max))
    if lost.any():
        largest, smallest = float(magnitude[lost].max()), float(magnitude[lost].min())
        raise ValueError(f'FDFD: Im({name}) of {int(lost.sum())} cell(s) lies outside the float32 range of the '
                         f'absorbed-power density (|Im eps| {smallest:.3g} .. {largest:.3g}, float32 normal range '
                         f'{float(limits.tiny):.3g} .. {float(limits.max):.3g}); set sigma_e / the pole damping to 0 '
                         'for a lossless material or to a value inside that range')
    del magnitude, lost
    return cell_eps.imag.astype(DTYPE)


def _window_faces(faces, axis, window, periodic, wrap_factor, xp):
    """New (mx + 1, my) / (mx, my + 1) array of the hi-face values `faces` (nx, ny) of the window cells along `axis`
    with the window's lower edge face first (FDFDPhysics.drive_fields): the hi face of the cell below, on a periodic
    axis the wrapped last face x wrap_factor, at an unpadded wall the first face repeated (yee_grid.lower_face)."""
    part, other = window[axis], window[1 - axis]
    lower = lower_face(part.start, periodic)   # -1: the wrapped last face
    row = cell_row(faces, axis, lower)[other]
    if lower < 0 and wrap_factor != 1.0:
        row = row * wrap_factor
    inner = faces[window]
    return xp.concatenate((xp.expand_dims(row, axis), inner), axis=axis)


# Wall / mirror faces (boundaries.WALL_SIGNS, shared with the FDTD rows): outermost cell = sign x its inner neighbour
# (sign 0: pinned to 0). Even faces (sign +1) also get face weight 0 on the inner face: zero flux, and a face current
# there drops.
_REJECTED = 'rejected'   # _line_factor of a system whose line-block solve missed the accept tolerance
_SPARSE_DIRECT_TEXT = 'sparse direct'
_REDUCED_TEXT = 'reduced basis'
_NOT_KEPT = 'not kept'   # _restored_sensitivity of a restored snapshot whose solve kept no adjoint gradient


class FDFDPhysics(MultiShiftResonances, FocusedBeamDrive, HarmonicEMShell, PhysicsSolver):
    """Frequency-domain EM on a Domain, polarisation 'ez' (E_z, H_x, H_y) or 'hz' (H_z, E_x, E_y): assembles the complex
    Helmholtz system at omega, factorises it once per (omega, materials) and solves for the summed phasor sources."""
    # Dirty flags are host bools: _system_dirty (materials, eps slots, PEC, poles, a new omega) reassembles and
    # refactorises (scipy_splu at an unchanged omega: GMRES on the old factor first, see _solve_linear);
    # _solution_dirty (that, or a new source) re-solves in step(). Port protocol (fdfd_ports mode source /
    # monitor): a source / monitor with solve(physics, omega) and `warnings` re-solves its modes at finalize and after
    # every reassembly (before any add_to_rhs / record); finalize collects the warnings.

    name = 'em'
    _drive_source_type = FocusedBeamPhasor   # focused_beam.FocusedBeamDrive: the beams of the drive contract
    subpixel_smoothing = None   # SubpixelSmoothing of the model-wide switch (set_subpixel_smoothing); ports read it
    loss_tangent = 0.0          # artificial uniform loss of the operator (set_loss_tangent)
    # Polar (r, phi) Domains (symmetry 2.16 item 5 / 2.18; model files: definition_polar's rules). x = r - radius_min,
    # y = phi; the metric sits in the A1 ops (operators.yee_operators), so
    # face fields are E_r / E_phi (hz) or H_r / H_phi (ez) under their _x / _y names. Faces: x_lo a pec / pmc wall at
    # radius_min > 0, or the origin (radius_min 0, set 'pmc': zero face length, no wall row); x_hi cpml (cylindrical PML,
    # complex r) / pec / pmc; y faces pec / pmc / mirrors (rays are mirror lines: C_nv) or periodic / bloch on a domain
    # whose angle_wrap joins them, bloch_ky = the azimuthal order m [1/rad] (F(phi + span) = F(phi) e^{-j m span}: the
    # C_N sector phase of a standard Floquet periodicity; the domain's angle_wrap only says the faces are joined).
    coordinate_grids = ('cartesian', 'polar')

    def __init__(self, domain, polarization='ez', boundary_config=None, wavelength=1.55e-6, linear_solver='auto',
                 eigen_solver=None):
        if polarization not in PERMITTIVITY_ARRAYS:
            raise ValueError(f"polarization must be 'ez' (E_z, H_x, H_y) or 'hz' (H_z, E_x, E_y), "
                             f"got {polarization!r}")
        self.domain = domain
        self.polarization = polarization
        self.xp = domain.xp   # run backend arrays: cupy + cupyx CSR ('gpu') or numpy + scipy CSR ('cpu')

        bc = solver_boundary_config(domain, boundary_config, 'FDFDPhysics')
        self.boundary_config = bc
        self._wall_rows = _outer_wall_rows(bc, polarization)
        # core.metric.WindowMetric of the whole grid (real radii, PML cells included) on a polar Domain, else None
        self.metric = None
        if domain.coordinates.polar:
            _check_polar_boundaries(domain, bc)
            self.metric = window_metric(*grid_cell_widths(domain.grid), domain.coordinates)
            if domain.coordinates.radius_min == 0.0:   # the origin: zero face length, no wall row
                self._wall_rows = tuple(row for row in self._wall_rows if not (row[0] == 0 and row[1] == 0))
        # Bloch k != 0 (operators header): the phasor one period below index 0 is the stored last value times e^{+j k L}
        # per axis (1 on other axes): face-to-centre means, wrapped dipole faces and port neighbours use it.
        self.lower_wrap_factors = tuple(cmath.exp(1j * phase)
                                        for phase in bloch_wrap_phases(grid_cell_widths(domain.grid), bc))

        # omega, the float32 full-grid state (_field_re / _field_im / _q_abs, rewritten in place by every solve, zeros
        # before the first) and the hz eps_xy_update change (HarmonicEMShell)
        self._init_harmonic_shell(wavelength, (domain.grid.nx, domain.grid.ny))
        # The build's 'linear' / 'eigen' solvers (ctx.solvers); scripts pass a back_end choice, 'line_block' or nothing
        # and get private ones, whose counters work_counters then reports (a role runtime's are the summary's role
        # record). A line_block linear solver (fdfd_line_block) keeps one block factor per system; its rejected and
        # transposed (adjoint) solves go to a private host-reference SparseDirectSolver (_reference_solver, lazy).
        self._private_solvers = []
        if isinstance(linear_solver, str) and linear_solver == 'line_block':
            linear_solver = LineBlockSolver(backend=domain.backend.name)
            self._private_solvers.append(linear_solver)
        elif not isinstance(linear_solver, (SparseDirectSolver, LineBlockSolver)):
            linear_solver = SparseDirectSolver(back_end=linear_solver, backend=domain.backend.name)
            self._private_solvers.append(linear_solver)
        self._line_block = linear_solver if isinstance(linear_solver, LineBlockSolver) else None
        self._line_layout = None        # fdfd_line_block.fdfd_layout of the grid (first line-block factorisation)
        self._line_factor = None        # LineBlockFactor of system.operator, _REJECTED or None
        self._line_factor_index = 0     # shift index of system.operator in _line_factor (a wavelength batch holds several)
        # Wavelength batches (Part II stage 3, plan_harmonic_frequencies): the study's plan (fdfd_line_block
        # WavelengthBatchPlan) and the kept factorize_operators batch {omega: shift index}.
        self._batch_plan = WavelengthBatchPlan()
        self._material_serial = 0       # bumped by every system change except a new omega
        self._batch_factor = None
        self._batch_omegas = {}
        self._batch_serial = None
        self.last_batch_size = None     # wavelengths of the last batched line-block factorisation
        self._reference_solver = None   # line_block: SparseDirectSolver of rejected / non-symmetric transposed solves
        self._reference_factorization = None   # its Factorization of system.operator
        self._adjoint_symmetry = None   # line_block: (system, host D or None) of _adjoint_symmetrizer
        self.n_line_block_fallbacks = 0   # driven systems the line-block factor rejected (solved by the reference)
        self.last_linear_text = None    # 'line-block' / 'sparse direct' / 'reduced basis' of the last driven solve
        self.runtime_warnings = []      # append-only (rejected line-block solves); the studies log new entries
        # frequency_domain sweep_method 'reduced' (start_reduced_wavelengths): solvers.reduced_basis.ResidualReducedBasis
        # of the exact driven solutions, tried before every driven factorisation; None = direct solves
        self._reduced_sweep = None
        if eigen_solver is None:
            eigen_solver = ArpackShiftInvertSolver()
            self._private_solvers.append(eigen_solver)
        self.linear_solver = linear_solver   # back end resolved at finalize, else at the first solve
        self.eigen_solver = eigen_solver

        # hz: eps_xx / eps_yy are what E_x / E_y see (as FDTDEngine2D_Hz): arrays the model build registered are kept,
        # new ones start from eps_r when it exists.
        register_em_arrays(domain.materials, polarization)

        self.sources = []
        self.monitors = []
        self.port_sweep = None        # port_sweep2d.HarmonicPortSweep (sparameters feature): every solve runs its ports
        # (pole, bounding-box slices, xp bool mask cropped to the box; box and mask None = everywhere) per dispersive
        # region, and the union PEC cell mask (xp bool, None until a PEC region): read by the assembly and the ports.
        self.dispersive_regions = []
        self.pec_cells = None
        # Conformal PEC (solver_defaults.conformal_boundaries): the model's geometry locator (set_conformal_boundaries),
        # the union cell mask and outline tests of add_conformal_pec_region, and their conformal_pec.ConformalFDFD on the
        # run backend (built at finalize or the first assembly; None again after a new PEC region).
        self.conformal_locator = None
        self.conformal_pec = None
        self._conformal_mask = None
        self._conformal_tests = []
        self.design_regions = []      # design_density.DesignRegion (optimization study; eps written into the arrays)
        self._design_mixtures = []    # design_mixture.MaterialMixture whose poles dispersive_regions holds
        self._recycle_any_omega, self._tuned_omegas, self._nominal_omega = False, set(), None   # solve_at_resonance
        self.phase_change_media = []  # phase_change.PhaseChangeMedium (eps / sigma_e written into the arrays)
        self.conducting_sheets = []   # sheet_conductivity.ConductingSheet: operator terms + loss, never in the arrays
        self._extra_permittivity = None   # (box | None, ez array | hz (xx, yy)): see set_extra_permittivity
        self.finalize_warnings = []
        self.enable_q_accum = False   # loss-protocol flag set by the runner; q_abs is computed by every solve

        self.solution = None          # xp complex128 (nx, ny) E_z / H_z of the last solve
        self.system = None            # HarmonicSystem of the last assembly
        self._system_solved = False   # the last driven solve used self.system (solve_adjoint's guard)
        self.solved_omega = None      # rad/s of the last solve
        self.host_factor_bytes = None   # host factor bytes (SuperLU L + U, MUMPS / PARDISO; Simulation.memory_report)
        self.last_factor_seconds = None   # host wall time of the last factorisation
        self.last_solve_seconds = None    # host wall time of the last whole solve (incl. any refactorisation)
        self.last_recycled_iterations = None   # GMRES iterations of the last solve if it reused an older factor
        self.n_solves = 0             # completed solves: cadenced couplings skip a transfer while it is unchanged
        self.n_extra_solves = 0       # solve_moved_beam solves (scan positions; solution / monitors untouched)
        self.eigen_solve = None       # eigenfrequency.EigenSolve of the last solve_eigenfrequencies
        self.resonance_region = None  # eigenfrequency.ResonanceRegion of a resonance_table selection, None = none
        self.min_q_factor = 0.0       # set_min_q_factor
        self.selected_resonance = None   # 1-based resonance shown in solution / state, None = the driven solve
        # Quantum features (model.definition_quantum records, solver_hooks.QuantumFeatureSolver); the loss budget of the
        # eigen solves they request: HarmonicEMShell.request_loss_budget
        self.quantum_features = []
        # nonlinear_mode_coupling (nonlinear_coupling): resonance numbers whose window fields the next eigen solves keep
        # (request_mode_fields: this physics' couplings and those naming it as partner), the kept ModeField per number
        # and their ModeWindow (last eigen solve), and the NonlinearModeCoupling features this physics owns
        self.mode_field_request = set()
        self.mode_fields = {}
        self.mode_window = None
        self.nonlinear_couplings = []
        self.dispersion_sweeps = []   # bloch_bands.BandDiagram of the bloch_bands features (solve_dispersion_sweeps)
        self._factorization = None
        self._factorization_current = False   # factor of system.operator itself (else of an earlier one at omega)
        self._factored_omega = None
        # cuDSS back ends: the factor of an older system, refactorised in place by the next factorisation (plan reused
        # while the pattern holds); a general LU factor's adjoint solves use a factor of the transpose (lazy, alike)
        self._cudss_previous = KeptFactor()
        self._transposed_factorization = None
        self._transposed_previous = KeptFactor()
        self._yee_ops = None          # (omega, YeeOperators2D): materials-independent, reused while omega is unchanged
        self._kept_yee = None         # operators.KeptYeeOperators of a Cartesian grid (its kron patterns, first assembly)
        self._face_fields = None      # cached face_fields() of the last solve
        self._pending_state_system = None   # system of a solve whose q_abs / state arrays are not written yet (lazy)
        self._sensitivity = None      # ((n_solves, objectives), EpsSensitivity): eps_sensitivity() cache
        # EpsSensitivity of a restored snapshot (restore_solution; _NOT_KEPT: none kept), None = the live solve's cache
        self._restored_sensitivity = None
        self._system_dirty = True
        self._solution_dirty = True
        self._port_modes_current = False

    # --- PhysicsSolver contract (+ HarmonicEMShell) ---

    def finalize(self) -> None:
        """Resolve the linear back end (ValueError naming 'pip install scipy' or the other choice; also for a grid over
        its size limit) and solve the port modes at omega; finalize_warnings = the ports' warnings plus non-uniform TFSF
        box edges and (hz) port / sheet-source lines on eps_xy cells."""
        self.finalize_warnings = []
        self.adopt_design_poles()   # those of another physics on this mesh
        if self.port_sweep is not None:
            self.port_sweep.bind()
        self._conformal_arrays()    # built with the model (steady memory), not at the first solve
        self._check_solver_size()   # resolves the back end first
        self._solve_port_modes()
        for port in self._mode_ports():
            self.finalize_warnings.extend(port.warnings)
        self.finalize_warnings.extend(tfsf_outline_warnings(
            self, [source for source in self.sources if isinstance(source, PlaneWavePhasor)], uniform=True))
        self.finalize_warnings.extend(self._off_diagonal_line_warnings())

    def _off_diagonal_line_warnings(self):
        """hz: one warning per mode port / line source / beam whose line cells hold a non-zero eps_xy or gyration_z of
        the assembly (material values now; a later eps_xy_update coupling is not checked): they solve with the diagonal
        eps only."""
        if self.polarization != 'hz':
            return []
        terms = [(name, values) for name, values in (('eps_xy', self.assembly_eps_xy()),
                                                     ('gyration_z', self.assembly_gyration())) if values is not None]
        if not terms:
            return []
        warnings = []
        for item in (*self.sources, *self.monitors):
            if isinstance(item, SheetCurrentPhasor):
                label, line = item.label, item.line
                consequence = ('its launch is calibrated with the face permittivity eps_ii - eps_xy^2 / eps_jj and '
                               'ignores the off-diagonal coupling, so the radiated amplitude is approximate')
            elif hasattr(item, 'port') and hasattr(item, 'solve'):   # mode source / monitor / mode-power objective
                label, line = item.port.label, item.port.line_index(item.position)
                consequence = ('its slab modes are solved with eps_xx / eps_yy only, so the injected or measured mode '
                               'is not the guided mode of the anisotropic line and powers / fractions are approximate')
            else:
                continue
            for name, values in terms:
                largest = float(self.xp.abs(values[line]).max())   # one host sync per line, at finalize only
                if largest > 0.0:
                    warnings.append(f"{label}: its line cells have an off-diagonal {name} (max |{name}| "
                                    f"{largest:.3g}); {consequence}. Put the line in cells without {name} (isotropic, "
                                    'unrotated or unmagnetised)')
        return warnings

    def set_subpixel_smoothing(self, geometry):
        """Average the current eps (background + undamped poles at the assembly's omega) on the interface locations of
        `geometry` (core.interface_geometry) in every assembly and in the port lines; None switches it off."""
        self.subpixel_smoothing = None if geometry is None else SubpixelSmoothing(
            geometry, self.polarization, self.dispersive_regions)
        self._mark_system_dirty()

    def renderer(self):
        renderer_class = FDFDRendererEz if self.polarization == 'ez' else FDFDRendererHz
        return renderer_class(self)

    def plan_harmonic_frequencies(self, omegas):
        """frequency_domain study hook: the omegas [rad/s] solve_harmonic follows, in order; a line_block linear solver
        then factorises up to MAX_BATCH_WAVELENGTHS of them per batch (Part II stage 3); () ends the plan. A reduced
        sweep plans no batch (most wavelengths are never factorised)."""
        if self._reduced_sweep is not None:
            omegas = ()
        if not self._batch_plan.plan(omegas, self._material_serial):
            self._release_batch()

    def start_reduced_wavelengths(self, tolerance, max_basis):
        """frequency_domain sweep_method 'reduced' (solver_hooks.ReducedWavelengthSolver): from now on every driven
        solve first tries the residual-checked reduced basis of the earlier exact solutions (solvers.reduced_basis);
        tensor grids only (FEM FDFD has its own class)."""
        grid = self.domain.grid
        self._reduced_sweep = ResidualReducedBasis(grid.nx * grid.ny, self.xp, tolerance, max_basis,
                                                   label=f"em_fdfd_{self.polarization} '{self.name}' reduced sweep")

    def finish_reduced_wavelengths(self):
        """End the reduced sweep: its record (solvers.reduced_basis.ResidualReducedBasis.record), basis freed; {} when
        none ran."""
        sweep, self._reduced_sweep = self._reduced_sweep, None
        if sweep is None:
            return {}
        record = sweep.record()
        sweep.release()
        return record

    def set_resonance_region(self, region):
        """Keep the ResonanceRegion (host bool (nx, ny) cells) whose energy fraction the eigen solve reports / filters;
        ValueError for another shape."""
        if region.cells.shape != self._field_re.shape:
            raise ValueError(f'resonance region cells {region.cells.shape} do not match the grid {self._field_re.shape}')
        self.resonance_region = region

    def set_min_q_factor(self, value):
        """The eigen solve leaves out decaying resonances of a lower quality factor and searches on (0: none)."""
        self.min_q_factor = float(value)

    def solve_eigenfrequencies(self, n_resonances):
        """eigenfrequency study hook: up to n_resonances resonances nearest the wavelength setting (shift-invert on the
        system assembled there, eigenfrequency.solve_resonances; a line_block linear solver's factor of that system,
        else the eigen role's own factor; host SuperLU after a line-block rejection) -> EigenSolve, kept as
        eigen_solve; with a loss budget requested (request_loss_budget) also loss_budgets; with mode fields requested
        (request_mode_fields) also mode_window and mode_fields."""
        self.eigen_solve = None
        self.loss_budgets = None
        self.mode_fields = {}
        self.mode_window = None
        # the eigen solve factors on its own: no cuDSS factor of the driven solves (current, transposed or kept for a
        # plan) stays beside it, nor beside the assembly below; a later driven solve factorises again
        self._release_device_factors()
        # SuperLU: the scipy_splu size rule below; line_block: the block-axis rule
        system = self._refresh_system(check_driven_size=self._line_block is not None)
        shape = self._field_re.shape
        mass = self._eigen_mass(system)
        cell_areas = self._cell_areas()   # of the PML-share filter
        in_window = np.zeros(shape, dtype=bool)
        in_window[self.domain.physical_window()] = True
        host_operator = _host_sparse(system.operator)
        arguments = (host_operator, mass, system.omega, cell_areas, in_window, n_resonances)
        # E2: D A measured complex symmetric (none with a Bloch phase or eps_xy): ARPACK to 1e-6 + float64 Rayleigh
        # quotients on any factor when A is complex (PML / loss)
        # A loss budget needs converged vectors (its error ~ vector error x 2 Q, resonance_budget header): no E2 polish
        # (ARPACK to the eigen node's tolerance, machine precision by default); a mixed factor still stops at 1e-6.
        # Kept mode fields likewise: the nonlinear rates are products of 3-4 of them.
        budgeted = self.loss_budget_request is not None or bool(self.mode_field_request)
        options = {'field_of': lambda vector: vector.reshape(shape), 'eigen_solver': self.eigen_solver,
                   'min_q_factor': self.min_q_factor, 'shift_request': self.shift_request,
                   'symmetrizer': self._eigen_symmetrizer(system.omega),
                   'left_symmetrizer' if budgeted else 'rayleigh_symmetrizer': self._adjoint_symmetrizer(host_operator)}
        energy_constant = 0.5 * (EPS0 if system.polarization == 'ez' else MU0)   # U = this x Re(E_M) (M = eps | mu)
        if self.resonance_region is not None:
            options.update(in_region=self.resonance_region.cells.ravel(),
                           min_region_fraction=self.resonance_region.min_fraction)
        # a search about several shifts makes its own factors
        kept = self._system_line_factor() if self._line_block is not None and self.shift_request is None else None
        factorization = (None if kept is None else
                         LineBlockFactorization(kept[0], kept[1], f'{self._line_block.label()} (shift-invert)'))
        size_warnings = self._eigen_size_warnings() if factorization is None else ()
        mode_window = (self._mode_window(system, host_operator, mass, cell_areas, in_window)
                       if self.mode_field_request else None)
        # gpu, the eigen role's own factor: the search runs on host copies, so the device system waits freed
        parked = factorization is None and self._park_device_system()
        del system
        rejection = None
        try:
            self.eigen_solve = solve_resonances(*arguments, factorization=factorization, **options,
                                                warnings=size_warnings)
        except RejectedLineBlockSolve as exc:
            rejection = str(exc)
        if rejection is not None:   # after the except: the search's basis is freed first
            self.n_line_block_fallbacks += 1
            self.runtime_warnings.append(f'{rejection}; shift-invert by host SuperLU instead')
            self._reject_line_factor()
            self.eigen_solve = solve_resonances(*arguments, **options, warnings=self._eigen_size_warnings())
        budgets = None
        request = self.loss_budget_request   # None with kept mode fields alone: no budget (only the polish skip)
        if request is not None:   # operator parts on the host operator before it goes (resonance_budget.pencil_budget)
            budgets = pencil_budget(host_operator, mass, arguments[2], self.eigen_solve.resonances, cell_areas,
                                    in_window, energy_constant=energy_constant, region_labels=request['labels'],
                                    region_names=request['region_names'])
        if parked:   # the same system again (materials and omega unchanged): select_resonance reads it
            del arguments, host_operator, options
            self._refresh_system(check_driven_size=False)
        if mode_window is not None:   # hz face fields need the current system
            self._keep_mode_fields(mode_window, mass, energy_constant)
        if budgets is not None:   # ports need the current system (face fields, port modes at its omega)
            self._add_port_budgets(budgets)
            self._keep_loss_budgets(budgets)
        return self.eigen_solve

    def _cell_areas(self):
        """Host (nx, ny) cell areas [m^2] (polar: r_c dr x dphi)."""
        factors = (self.domain.cell_widths() if self.metric is None
                   else (self.metric.volume.along_x, self.metric.volume.along_y))
        return np.outer(*(np.asarray(factor, dtype=np.float64) for factor in factors))

    def _eigen_mass(self, system):
        """Host complex128 flat (nx*ny,) mass diagonal M of the eigenproblem of `system` (eps, hz: mu), 0 on its
        identity rows: PEC and the outermost wall / mirror cells."""
        # host arrays of the system
        cell_mass = np.asarray(to_host(system.cell_eps if system.polarization == 'ez' else system.cell_mu),
                               dtype=np.complex128)
        if system.cell_area_fractions is not None:   # hz conformal PEC: the free-area mass of the cut cells
            cell_mass = cell_mass * to_host(system.cell_area_fractions)
        mass = cell_mass.ravel().copy()
        mass[np.asarray(to_host(self._pinned_cells(system.pec_cells)), dtype=bool).ravel()] = 0.0
        return mass

    def bloch_pencil(self):
        """bloch_bands.BlochPencil (the band sweep) of the free cells of the system assembled at the wavelength setting,
        on host copies: neither the system nor a driven factor is touched. Its eigen solves use the eigen role's own
        factor, also with a line_block linear solver. Polar grids: NotImplementedError."""
        self._require_cartesian('the Bloch band sweep')
        system = self._refresh_system(check_driven_size=False)   # the eigen size rule below
        config, shape = self.boundary_config, self._field_re.shape
        mass = self._eigen_mass(system)
        live = np.flatnonzero(mass)
        cell_widths = grid_cell_widths(self.domain.grid)   # the widths of the operator
        volumes = np.outer(*cell_widths).ravel()[live]
        cells = np.stack(np.unravel_index(live, shape), axis=1)
        positions = np.stack([centres[cells[:, axis]]
                              for axis, (centres, _) in enumerate(yee_axis_positions(cell_widths))], axis=1)
        in_window = np.zeros(shape, dtype=bool)
        in_window[self.domain.physical_window()] = True
        search = {'eigen_solver': self.eigen_solver, 'warnings': self._eigen_size_warnings()}
        if self.resonance_region is not None:
            search.update(in_region=self.resonance_region.cells.ravel()[live],
                          min_region_fraction=self.resonance_region.min_fraction)

        def field_of(vector):   # as Resonance.field of solve_eigenfrequencies: 0 on the identity rows
            field = np.zeros(mass.size, dtype=np.complex128)
            field[live] = vector
            return field.reshape(shape)

        return BlochPencil(live_block(_host_sparse(system.operator), live), mass[live], volumes, system.omega,
                           cells=cells, positions=positions, grid_shape=shape,
                           periodic=(config.periodic_x, config.periodic_y),
                           periods=[float(np.sum(widths)) for widths in cell_widths],
                           phases=bloch_wrap_phases(cell_widths, config), energy_weights=volumes,
                           in_window=in_window.ravel()[live], has_pml=config.needs_cpml, search=search,
                           field_of=field_of)

    def solve_dispersion_sweeps(self, progress=None):
        """solver_hooks.DispersionSweepSolver hook of the eigenfrequency study: bloch_bands.solve_band_diagrams."""
        return solve_band_diagrams(self, progress)

    def _add_port_budgets(self, budgets):
        """resonance_budget.port_budget of each budget with the requested ports: the resonance field and its face
        fields at the resonance omega (the curl at system.omega rescaled by omega_t / omega) through
        HarmonicModeMonitor.amplitudes (port modes at the target omega; nothing recorded)."""
        monitors = self._budget_monitors(HarmonicModeMonitor)
        if not monitors:
            return
        system, xp = self.system, self.xp
        ops = system.ops
        for budget, resonance in zip(budgets, self.eigen_solve.resonances):
            field = xp.asarray(resonance.field, dtype=xp.complex128)
            flat = field.ravel()
            shape = field.shape
            face_fields = self._weighted_face_fields((ops.dy_h @ flat).reshape(shape), (ops.dx_h @ flat).reshape(shape))
            rescale = system.omega / complex(resonance.omega)
            face_fields = tuple(values * rescale for values in face_fields)
            powers = {name: port_power(*monitor.amplitudes(self, system.omega, field, face_fields))
                      for name, monitor in monitors.items()}
            del field, flat, face_fields
            port_budget(budget, powers)

    def request_mode_fields(self, numbers, label):
        """Keep the window fields (nonlinear_coupling.ModeField) of resonances `numbers` (1-based) of the next eigen
        solves for the nonlinear_mode_coupling `label` (its own modes, or those it reads here as partner; requests
        merge). ValueError on a grid the coupling sums cannot read: polar metric (Cartesian cell areas), Bloch phase
        (phase-matched Bloch factors not handled), mirror faces (half-domain sums would need the mode parities)."""
        reasons = []
        if self.metric is not None:
            reasons.append('a polar grid')
        if self.boundary_config.has_bloch_phase:
            reasons.append('a Bloch phase (bloch_kx / bloch_ky != 0)')
        if self.boundary_config.ghost_faces:
            reasons.append(f"mirror faces {', '.join(self.boundary_config.ghost_faces)}")
        if reasons:
            raise ValueError(f"{label}: em_fdfd_{self.polarization} '{self.name}' has {' and '.join(reasons)}; the "
                             'nonlinear coupling sums need a Cartesian grid of the whole cavity without a Bloch phase '
                             '(unfold the mirror, set bloch_k* = 0)')
        for number in numbers:
            if int(number) < 1:
                raise ValueError(f'{label}: resonance number {number!r} must be >= 1')
            self.mode_field_request.add(int(number))

    def add_nonlinear_coupling(self, coupling):
        """Own a nonlinear_coupling.NonlinearModeCoupling (feature apply): its own resonances are kept by the next eigen
        solves -> coupling."""
        self.request_mode_fields(coupling.own_numbers(), coupling.label)
        self.nonlinear_couplings.append(coupling)
        return coupling

    def evaluate_mode_couplings(self, physics_by_name):
        """solver_hooks.ModeCouplingSolver: evaluate every owned nonlinear_mode_coupling on the kept fields of the last
        eigen solves (this physics' and its partners' in physics_by_name: both solved before)."""
        for coupling in self.nonlinear_couplings:
            coupling.evaluate(self, physics_by_name)

    def _mode_window(self, system, host_operator, mass, cell_areas, in_window):
        """nonlinear_coupling.ModeWindow of this eigen solve: the loss budget's interior window rows W (window, free, no
        operator entry outside the window), their cell areas, n0^2 = Re eps (hz: the mean of Re eps_xx and Re eps_yy)
        and isotropy. ValueError with conformal PEC (cut cells: fields and areas not collocated for the sums)."""
        if self.conformal_pec is not None or system.cell_area_fractions is not None:
            raise ValueError(f"nonlinear mode coupling: em_fdfd_{self.polarization} '{self.name}' has conformal PEC "
                             'cut cells, whose fields and areas the coupling sums do not handle; switch '
                             'conformal_boundaries off for this model')
        rows = interior_window_rows(host_operator, in_window, mass != 0.0)
        if system.polarization == 'ez':
            n0_squared = np.asarray(to_host(system.cell_eps), dtype=np.complex128).ravel()[rows].real.copy()
            isotropic = np.ones(n0_squared.shape, dtype=bool)
        else:
            eps_xx = np.asarray(to_host(system.cell_eps_xx), dtype=np.complex128).ravel()[rows]
            eps_yy = np.asarray(to_host(system.cell_eps_yy), dtype=np.complex128).ravel()[rows]
            n0_squared = 0.5 * (eps_xx.real + eps_yy.real)
            isotropic = np.abs(eps_xx - eps_yy) <= ISOTROPY_TOLERANCE * np.abs(eps_xx)
            for extra in (system.cell_eps_xy, system.cell_gyration):
                if extra is not None:
                    isotropic &= np.asarray(to_host(extra)).ravel()[rows] == 0.0
        return ModeWindow(rows, np.asarray(cell_areas, dtype=np.float64).ravel()[rows].copy(), n0_squared, isotropic)

    def _keep_mode_fields(self, window, mass, energy_constant):
        """mode_window and mode_fields of the requested resonance numbers the last eigen solve found, on the window's
        rows: ez E_z = the resonance field; hz E_x / E_y = the face fields of its curl at system.omega, rescaled to the
        complex resonance omega (as _add_port_budgets), averaged to the cell centres (harmonic.face_mean_at_centres);
        U' from the same rows and mass as the loss budget (nonlinear_coupling header). A number beyond the solve's count
        is skipped (the coupling reading it reports it)."""
        self.mode_window = window
        rows = window.rows
        positions = np.flatnonzero(rows)
        row_mass = mass[rows]
        system, xp = self.system, self.xp
        resonances = self.eigen_solve.resonances
        for number in sorted(self.mode_field_request):
            if number > len(resonances):
                continue
            resonance = resonances[number - 1]
            values = np.asarray(to_host(resonance.field), dtype=np.complex128).ravel()[rows]
            field = np.zeros((3, positions.size), dtype=np.complex128)
            if system.polarization == 'ez':
                field[2] = values
            else:
                ops = system.ops
                device = xp.asarray(resonance.field, dtype=xp.complex128)
                shape, flat = device.shape, device.ravel()
                faces = self._weighted_face_fields((ops.dy_h @ flat).reshape(shape), (ops.dx_h @ flat).reshape(shape))
                del device, flat
                rescale = system.omega / complex(resonance.omega)
                device_rows = xp.asarray(positions)
                # E_x on the hi-y faces (mean along y), E_y on the hi-x faces (mean along x)
                for component, (axis, periodic) in enumerate(((1, system.periodic_y), (0, system.periodic_x))):
                    centres = face_mean_at_centres(faces[component], axis, periodic, xp=xp)
                    field[component] = to_host(centres.ravel()[device_rows]) * rescale
                    del centres
                del faces, device_rows
            energy = window_rows_energy(energy_constant, window.areas, row_mass, values)
            self.mode_fields[number] = ModeField(number, complex(resonance.omega), field, energy)

    def _park_device_system(self) -> bool:
        """Free the device HarmonicSystem (Helmholtz operator, system arrays, the Yee operators of the omega and the kept
        Yee / Helmholtz patterns: ~0.35 kB per cell; the parked entry maps and plan terms go from the pinned host
        memory with them) for an eigen search on its host copies, the freed
        blocks returned to the device (the own cuDSS factor lies outside the pool); the system is marked dirty, so the
        next _refresh_system reassembles it (one first assembly with its plan build: tens of ms per 1e6 cells beside
        a search of seconds). True when parked: the gpu backend without a line_block solver (whose factor is kept)."""
        if self.xp is np or self._line_block is not None:
            return False
        from ....core.gpu_memory import release_cached_blocks
        self._refresh_pending_state()   # it reads this system's face fields
        self.system = None
        self._face_fields = None
        self._adjoint_symmetry = None
        self._yee_ops = None
        self._kept_yee = None
        self._system_solved = False
        self._mark_system_dirty(ports=False, omega_only=True)   # materials unchanged: no new serial, ports kept
        release_cached_blocks()
        return True

    def _eigen_symmetrizer(self, omega):
        """_symmetrizer for an eigen solver whose own factorization is an LDL^T (cuDSS, MUMPS, PARDISO), else None."""
        symmetrizer = self._symmetrizer(omega)
        if self._line_block is None:   # a cpu 'auto' decides SuperLU / PARDISO / MUMPS before the branch
            self.eigen_solver.hint_unknowns(self.system.operator.shape[0], symmetric=symmetrizer is not None)
        return symmetrizer if getattr(self.eigen_solver, 'factorization', None) in LDLT_FACTORIZATIONS else None

    def _symmetrizer(self, omega):
        """Stretched cell areas D of the system at omega (D A complex symmetric: a cuDSS / MUMPS / PARDISO factor of
        D A is an LDL^T), None with a Bloch phase or a gyration_z in the current system (non-reciprocal: no D makes D A
        symmetric, so a general LU)."""
        if self.boundary_config.has_bloch_phase or (self.system is not None
                                                    and self.system.cell_gyration is not None):
            return None
        domain = self.domain
        cell_widths = grid_cell_widths(domain.grid)
        polar = self.metric is not None   # as _assemble: PML graded on the outermost r width
        pml_dx = float(cell_widths[0][-1]) if polar else cpml_grading_cell_size(domain)
        return stretched_cell_areas(cell_widths, self.boundary_config, pml_dx, omega,
                                    polar_radius_min=domain.coordinates.radius_min if polar else None)

    def _eigen_size_warnings(self):
        """[warning] of the host size rule of the shift-invert factor (whatever the linear back end), [] below it
        or on cuDSS, MUMPS or PARDISO; ValueError beyond its limit."""
        shape = self._field_re.shape
        issue = size_issue('scipy_splu', *shape, False, False)
        if issue is None or not runtime_superlu_sized(self.eigen_solver, math.prod(shape),
                                                      symmetric=self._symmetrizer(self.omega) is not None):
            return []
        if issue[0] == 'error':
            raise ValueError(f'eigenfrequency solve: {issue[1]}')
        return [issue[1]]

    def mode_shape(self, resonance):
        """ModeShapeSolver hook: resonance_mode_shape of the last eigen solve."""
        return scalar_grid_shape(self.domain, self._eigen_mass(self.system), self._cell_areas(), resonance)

    def select_resonance(self, number):
        """Show resonance `number` (1-based) of the last eigenfrequency solve in solution, q_abs and the state arrays
        (in-plane fields from the curl at the target omega); the next step() solves the driven problem again."""
        resonance = self.eigen_solve.resonances[number - 1]
        xp = self.xp
        if self.solution is None:
            self.solution = xp.empty(self._field_re.shape, dtype=xp.complex128)
        xp.copyto(self.solution, xp.asarray(resonance.field))
        self.selected_resonance = number
        self._refresh_state(self.system)
        self._solution_dirty = True

    def face_curls(self, solution=None):
        """Fresh complex128 (hi-y, hi-x) (dy_h u, dx_h u) of the last solve (solution: another driven solution of the
        current system, e.g. solve_moved_beam's); hz adds the sources' face currents (dy_h H_z + J_x, dx_h H_z - J_y =
        D_x, -D_y up to j omega eps0): what face_fields weights and scales."""
        shown = solution is None
        if (shown and self.solution is None) or self.system is None:
            raise ValueError("not solved yet: FDFDPhysics face fields need a solve (step or solve_harmonic) first")
        system = self.system
        ops = system.ops
        field = self.solution if shown else solution
        shape = field.shape
        field = field.ravel()
        y_face_curls = (ops.dy_h @ field).reshape(shape)   # d/dy on the hi-y faces
        x_face_curls = (ops.dx_h @ field).reshape(shape)   # d/dx on the hi-x faces
        if system.polarization == 'hz':
            # Right-hand-side-only sources (TFSF / mode) have no face currents; a shown resonance is source-free.
            for source in (self.sources if not shown or self.selected_resonance is None else ()):
                if hasattr(source, 'face_currents'):
                    jx_faces, jy_faces = source.face_currents(self, system)
                    if jx_faces is not None:
                        y_face_curls += jx_faces
                    if jy_faces is not None:
                        x_face_curls -= jy_faces
        return y_face_curls, x_face_curls

    def face_fields(self, solution=None):
        """complex128 (nx, ny) in-plane fields of the last solve: ez (hx on hi-y, hy on hi-x faces), hz (ex on hi-y, ey
        on hi-x faces, 0 on PEC faces); face_curls weighted (+ the eps_xy couplings) and scaled, cached per solve.
        solution: those of another driven solution of the current system instead (fresh arrays, not cached)."""
        if solution is not None:
            return self._weighted_face_fields(*self.face_curls(solution))
        if self._face_fields is None:
            self._face_fields = self._weighted_face_fields(*self.face_curls())
        return self._face_fields

    def _weighted_face_fields(self, y_face_fields, x_face_fields):
        """face_fields from face_curls (written in place)."""
        system = self.system
        shape = y_face_fields.shape
        if system.polarization == 'ez':
            # Faraday: H_x = -(dy_h E_z) / (j omega mu0 mu_face), H_y = (dx_h E_z) / (j omega mu0 mu_face)
            curl_scale = 1.0 / (1j * system.omega * MU0)
            y_scale, x_scale = -curl_scale, curl_scale
        else:
            # Ampere: E_x = (dy_h H_z + J_xF) / (j omega eps0 eps_xface), E_y = -(dx_h H_z - J_yF) / (j omega eps0
            # eps_yface); on a sheet face the curl alone would be ~2/(k w_perp) times the field. Weight 0 on PEC
            # faces gives E = 0 there.
            curl_scale = 1.0 / (1j * system.omega * EPS0)
            y_scale, x_scale = curl_scale, -curl_scale
        # eps_xy (harmonic.py header): D_x = y_face_fields, D_y = -x_face_fields; E_x += X_xy D_y, E_y += X_yx D_x
        coupled = None
        if system.off_diagonal is not None:
            y_faces_from_x_faces, x_faces_from_y_faces = system.off_diagonal
            coupled = ((y_faces_from_x_faces @ x_face_fields.ravel()).reshape(shape),
                       (x_faces_from_y_faces @ y_face_fields.ravel()).reshape(shape))
        y_face_fields *= system.weight_hi_y_faces
        x_face_fields *= system.weight_hi_x_faces
        if coupled is not None:   # E_x = y_scale (V D_x - X_xy x_faces), E_y = x_scale (V x_faces - X_yx D_x)
            y_face_fields -= coupled[0]
            x_face_fields -= coupled[1]
        y_face_fields *= y_scale
        x_face_fields *= x_scale
        return y_face_fields, x_face_fields

    def error_indicator(self):
        """S7.7 hook: energy-weighted interpolation eta^2 parts (2, *window) of the shown solution (driven
        or the selected resonance): out-of-plane field and face fields, E x eps0 |eps| of the cells, H x mu0."""
        if self.solution is None or self.system is None:
            raise ValueError(f"em_fdfd_{self.polarization} '{self.name}' has no solution yet")
        system = self.system
        window = tuple(self.domain.physical_window())
        widths = [np.asarray(axis_widths, dtype=np.float64)[axis_window]
                  for axis_widths, axis_window in zip(self.domain.cell_widths(), window)]

        def host(values):
            return np.asarray(to_host(values))[window]

        y_face_fields, x_face_fields = self.face_fields()   # ez: (H_x, H_y), hz: (E_x, E_y)
        if self.polarization == 'ez':
            components = [(host(self.solution), EPS0 * np.abs(host(system.cell_eps))),
                          (host(y_face_fields), MU0), (host(x_face_fields), MU0)]
        else:
            components = [(host(self.solution), MU0),
                          (host(y_face_fields), EPS0 * np.abs(host(system.cell_eps_xx))),
                          (host(x_face_fields), EPS0 * np.abs(host(system.cell_eps_yy)))]
        parts = energy_interpolation_indicator(components, widths)
        if self.metric is not None:   # the cell area is r_c dr d_phi
            parts *= np.asarray(self.metric.y_length.along_x, dtype=np.float64)[window[0]][:, None]
        return parts

    # --- solve ---

    def _mark_system_dirty(self, ports=True, omega_only=False):
        """Reassemble and re-solve at the next solve; ports=False keeps the port modes (a change they do not see);
        omega_only: a new omega alone (planned wavelength batches stay valid)."""
        self._system_dirty = True
        self._solution_dirty = True
        if not omega_only:
            self._material_serial += 1
        if ports:
            self._port_modes_current = False

    def _check_solver_size(self):
        """sparse_direct size check of the full grid (ValueError before an oversized factorisation); line_block: its
        block-axis rule (ValueError for two periodic axes)."""
        if self._line_block is not None:
            fdfd_block_axis(*self._grid_shape_and_periodicity())
            return
        self.linear_solver.check_size(*self._grid_shape_and_periodicity())

    def _grid_shape_and_periodicity(self):
        """(nx, ny, periodic_x, periodic_y) of the full grid: the sparse_direct size and QR-order arguments."""
        grid, bc = self.domain.grid, self.boundary_config
        return grid.nx, grid.ny, bool(bc.periodic_x), bool(bc.periodic_y)

    def _mode_ports(self):
        """Sources and monitors following the port protocol (solve(physics, omega), warnings); a port sweep's monitors
        come first (its sources launch the modes they follow)."""
        ports = [port for port in (*self.sources, *self.monitors) if hasattr(port, 'solve')]
        if self.port_sweep is None:
            return ports
        swept = self.port_sweep.port_sources   # all of them: `sources` holds the one last solved
        return [port for port in ports if port not in swept] + swept

    def _solve_port_modes(self):
        """Re-solve the port modes at omega unless they are current (finalize already solved them)."""
        if self._port_modes_current:
            return
        for port in self._mode_ports():
            port.solve(self, self.omega)
        self._port_modes_current = True

    def record_monitors(self):
        """Record the last solve in every monitor (after _solve(record_monitors=False), e.g. a converged NLFD channel)."""
        if self.solution is None or self.system is None:
            raise ValueError("not solved yet: FDFDPhysics.record_monitors needs a solve first")
        self._refresh_pending_state()
        for monitor in self.monitors:
            monitor.record(self, self.system)

    def state(self) -> dict:
        """HarmonicEMShell.state after a pending state refresh (_solve(record_monitors=False) defers it)."""
        self._refresh_pending_state()
        return super().state()

    def take_absorbed_power(self, merge_previous: bool = False):
        """HarmonicEMShell.take_absorbed_power after a pending state refresh."""
        self._refresh_pending_state()
        return super().take_absorbed_power(merge_previous)

    def _solve(self, record_monitors=True):
        """Solve at self.omega: reassemble and refactorise only when the system changed, sum the source currents,
        refresh the solution, q_abs and the state arrays, then record every monitor (unless record_monitors is False:
        an iterate of the nonlinear physics; n_solves counts it anyway, q_abs / state arrays wait for their first read:
        _refresh_pending_state). With a port_sweep: one such solve per port on the one factor."""
        solve_start = time.perf_counter()
        # the last gradient belongs to the previous solve (its key holds n_solves): freed before the factorisation
        self._sensitivity = None
        system = self._refresh_system(check_driven_size=True)
        self._solve_port_modes()
        # the factor first, then the rhs: the rhs (16 B per cell) and its sources' temporaries never share the device
        # with the factorisation peak (the sources read the system and other channels' fields, never the factor).
        # A reduced sweep factorises lazily instead (_solve_linear, beside its rhs): only where the basis misses, so
        # the wavelengths it solves skip the factorisation (memory_estimates books that rhs with the refactorisation)
        if self._reduced_sweep is None:
            self._prepare_driven_factor()
        if self.port_sweep is None:
            self._solve_excitation(system, record_monitors)
        elif record_monitors:
            self.port_sweep.solve_ports(system)
        else:
            raise ValueError('FDFDPhysics: a port sweep needs recorded solves (a nonlinear iterate drives no ports)')
        self.last_solve_seconds = time.perf_counter() - solve_start

    def _solve_excitation(self, system, record_monitors):
        """The part of _solve after the factor: right-hand side of the current sources, solution, state, records."""
        xp = self.xp
        rhs = xp.zeros(self._field_re.shape, dtype=xp.complex128)
        for source in self.sources:
            source.add_to_rhs(rhs, self, system)
        self._zero_fixed_rows(rhs, system)
        # Kept complex128: face fields, flux, q_abs and port amplitudes difference neighbours of it.
        solution = self._driven_solution(rhs.ravel()).reshape(rhs.shape)
        if self.solution is None:
            self.solution = xp.empty(solution.shape, dtype=xp.complex128)
        xp.copyto(self.solution, solution)
        del solution
        # conservation check (record_monitors: a final solve, not a nonlinear iterate): P_src from the rhs, which it
        # overwrites (its last use)
        balance_skip = power_balance_skip_reason(self, system) if record_monitors else 'not checked'
        source_power = harmonic_source_power(self, system, rhs) if balance_skip is None else None
        del rhs
        self.selected_resonance = None
        self._restored_sensitivity = None   # a solve is live again (restore_solution never outlives a read)
        self._refresh_state(system, lazy=not record_monitors)
        self._solution_dirty = False
        self._system_solved = True
        self.n_solves += 1
        if record_monitors:
            self.record_monitors()
            self._note_power_balance(system, balance_skip, source_power)

    def _note_power_balance(self, system, skip_reason, source_power):
        """Keep the worst em_power_balance record of the driven solves (conservation_records), or the first skip."""
        if skip_reason is not None:
            if self._power_balance is None:
                self._power_balance = {'check': 'em_power_balance', 'skipped': skip_reason}
            return
        face_fields = (self._face_fields if self._face_fields is not None   # ez: transient when no monitor read them
                       else self._weighted_face_fields(*self.face_curls()))
        plain_face_fields = None
        if system.polarization == 'hz' and any(hasattr(source, 'face_currents') for source in self.sources):
            ops = system.ops
            flat, shape = self.solution.ravel(), self.solution.shape
            plain_face_fields = self._weighted_face_fields((ops.dy_h @ flat).reshape(shape),
                                                           (ops.dx_h @ flat).reshape(shape))
        record = harmonic_power_balance(self, system, source_power, self._q_abs, face_fields, plain_face_fields)
        del face_fields, plain_face_fields
        self._keep_power_balance(record)

    def _driven_solution(self, flat_rhs):
        """x of system.operator x = flat_rhs: the reduced basis' solution when a reduced sweep runs and it meets its
        tolerance, else _solve_linear (then added to the basis)."""
        sweep = self._reduced_sweep
        if sweep is None:
            return self._solve_linear(flat_rhs)
        solution = sweep.try_reduced(self.system.operator, flat_rhs)
        if solution is not None:
            self.last_linear_text = _REDUCED_TEXT
            self.last_recycled_iterations = None
            return solution
        solution = self._solve_linear(flat_rhs)
        if self._line_block is None:   # the line-block path names its own solve
            self.last_linear_text = _SPARSE_DIRECT_TEXT
        sweep.add(solution)
        return solution

    def _zero_fixed_rows(self, rhs, system):
        """Zero the rhs (in place) on the identity rows: the system's PEC cells and the pinned outermost wall / mirror
        cells (every driven solve: _solve, solve_moved_beam)."""
        xp = self.xp
        if system.pec_cells is not None:
            # ez: pinned rows (E_z = 0); hz: the uncoupled k0^2 mu row of a PEC cell then gives H_z = 0
            xp.copyto(rhs, rhs.dtype.type(0), where=system.pec_cells)
        for axis, outer, _, _, _ in self._wall_rows:   # pinned outermost wall / mirror cells
            cell_row(rhs, axis, outer)[...] = 0

    def _refresh_system(self, check_driven_size):
        """HarmonicSystem at self.omega, reassembled when dirty (old system and any non-recyclable factor freed first);
        check_driven_size: the back end's size rule per factorisation (scripts skip finalize, free memory changes)."""
        if self._system_dirty:
            self._refresh_pending_state()   # it reads this system's face fields
            self.system = None
            self._face_fields = None
            factorization = self._factorization
            if factorization is not None and not (factorization.recyclable and (self._recycle_any_omega
                                                                                or self._factored_omega == self.omega)):
                self._factorization = None
                if is_cudss_factor(factorization):   # kept for its plan: refactorised in place next
                    self._cudss_previous.keep(factorization)
            self._transposed_previous.keep(self._transposed_factorization)
            self._transposed_factorization = None
            self._factorization_current = False
            self._drop_line_factor()
            self._reference_factorization = None
            if check_driven_size:
                self._check_solver_size()
            self._system_solved = False
            self.system = self._assemble(self.omega)
            self._system_dirty = False
        return self.system

    def _refresh_state(self, system, lazy=False):
        """Wall rows of self.solution (face-field cache reset), then q_abs and the float32 state arrays from it; lazy:
        those wait for _refresh_pending_state (state(), take_absorbed_power, record_monitors, a reassembly)."""
        self._fill_wall_rows(system.pec_cells)
        self._face_fields = None
        self.solved_omega = system.omega
        self._pending_state_system = system
        if not lazy:
            self._refresh_pending_state()

    def _refresh_pending_state(self):
        """Write q_abs and the float32 state arrays of the solution whose refresh _refresh_state deferred (else no-op)."""
        system = self._pending_state_system
        if system is None:
            return
        self._pending_state_system = None
        if system.polarization == 'ez':
            power_density = absorbed_power_ez(system.omega, system.loss_eps_imag[0], self.solution)
        else:
            ex_faces, ey_faces = self.face_fields()
            power_density = absorbed_power_hz(system.omega, *system.loss_eps_imag, ex_faces, ey_faces,
                                              system.periodic_x, system.periodic_y, system.face_fractions)
        xp = self.xp
        xp.copyto(self._q_abs, power_density)
        del power_density
        self._add_sheet_losses(system)
        xp.copyto(self._field_re, self.solution.real)
        xp.copyto(self._field_im, self.solution.imag)

    def _add_sheet_losses(self, system):
        """q_abs += 1/2 Re sigma_s |E_t|^2 / (line-cell width) on the line cells of every conducting sheet (ez: E_z of the
        cells; hz: the tangential E on their hi faces), so q_abs dA sums to the sheet's operator loss."""
        if not self.conducting_sheets:
            return
        face_fields = self.face_fields() if system.polarization == 'hz' else None
        for sheet in self.conducting_sheets:
            if face_fields is None:
                tangential = self.solution[sheet.line]
            else:   # E_x on the hi-y faces (sheet along x), E_y on the hi-x faces (sheet along y)
                tangential = face_fields[0 if sheet.axis == 'x' else 1][sheet.line]
            loss_scale = 0.5 * sheet.sigma(system.omega).real / sheet.cell_width
            self._q_abs[sheet.line] += (loss_scale * self.xp.abs(tangential) ** 2).astype(DTYPE)

    def _fill_wall_rows(self, fixed_cells, solution=None):
        """Outermost wall / mirror cells (solved as 0) of `solution` (None = self.solution; in place) = sign x their
        inner neighbour, as the FDTD rows; x faces first, so a corner takes sign_x sign_y of its diagonal neighbour; the
        fixed PEC cells (HarmonicSystem.pec_cells) back to 0."""
        solution = self.solution if solution is None else solution
        filled = False
        xp = self.xp
        for axis, outer, inner, _, sign in self._wall_rows:
            if sign != 0.0:
                xp.multiply(cell_row(solution, axis, inner), sign, out=cell_row(solution, axis, outer))
                filled = True
        if filled and fixed_cells is not None:
            xp.copyto(solution, solution.dtype.type(0), where=fixed_cells)

    def _drop_line_factor(self):
        """Release the line-block factor of the previous system (none without a line_block solver; a wavelength batch
        stays for its other omegas)."""
        if (self._line_factor is not None and self._line_factor != _REJECTED
                and self._line_factor is not self._batch_factor):
            self._line_factor.release()
        self._line_factor = None

    def _reject_line_factor(self):
        """The line-block factor missed its tolerance: drop it and, without a kept batch, the bound operator's caches
        (as large as the factor) before the reference factor; the next system binds anew."""
        self._drop_line_factor()
        self._line_factor = _REJECTED
        if self._batch_factor is None and self._line_block.owner is self:
            self._line_block.release()

    def _release_batch(self):
        """Drop the kept wavelength batch (its device inverses and operator caches)."""
        if self._batch_factor is not None:
            self._batch_factor.release()
        self._batch_factor = None
        self._batch_omegas = {}

    def _batch_factor_of_system(self):
        """(LineBlockFactor, shift index) of system.omega in a wavelength batch (a new batch of the next planned omegas
        from this one when it is planned but not in the kept batch), None: not planned, materials changed since the
        plan, or fewer than two omegas fit (the single-system factor then)."""
        omega = self.system.omega
        current = self._batch_serial == self._material_serial
        if self._batch_plan.stale(self._batch_factor, current, self._line_block, self):
            self._release_batch()
        if self._batch_factor is not None and omega in self._batch_omegas:
            return self._batch_factor, self._batch_omegas[omega]
        upcoming = self._batch_plan.upcoming(omega, self._material_serial)
        if upcoming is None:
            return None
        self._release_batch()   # before sizing the next batch: its inverses count as used memory
        layout = self._line_layout
        host_operator = _host_sparse(self.system.operator)
        n_batch = self._batch_plan.batch_count(len(upcoming), self._line_block, layout, host_operator.nnz)
        if n_batch < 2:
            return None
        batch_omegas = upcoming[:n_batch]   # the other omegas assembled here and again at their solve (deterministic)
        operators = [host_operator] + [_host_sparse(self._assemble(other).operator) for other in batch_omegas[1:]]
        self._batch_factor = self._line_block.factorize_operators(operators, layout, owner=self)
        self._batch_omegas = {value: index for index, value in enumerate(batch_omegas)}
        self._batch_serial = self._material_serial
        self.last_batch_size = n_batch
        return self._batch_factor, 0

    def _system_line_factor(self):
        """(LineBlockFactor, shift index) of system.operator: a planned wavelength batch entry, else bound and
        factorised on first use (re-bound when the shared solver holds another operator); None once this system was
        rejected."""
        if self._line_factor == _REJECTED:
            return None
        if self._line_factor is not None and not self._line_factor.valid:
            self._line_factor = None
        if self._line_factor is None:
            start = time.perf_counter()
            if self._line_layout is None:
                self._line_layout = fdfd_layout(*self._grid_shape_and_periodicity())
            batched = self._batch_factor_of_system()
            if batched is not None:
                self._line_factor, self._line_factor_index = batched
            else:
                self._line_block.set_operator(_host_sparse(self.system.operator), self._line_layout, (), owner=self)
                self._line_factor = self._line_block.factorize(np.zeros((1, 0), dtype=np.complex128))
                self._line_factor_index = 0
                self.last_batch_size = None
            if batched is None or batched[1] == 0:   # a reused batch entry factorised nothing
                self.last_factor_seconds = time.perf_counter() - start
        return self._line_factor, self._line_factor_index

    def _solve_line_block(self, flat_rhs):
        """x by the line-block factor of system.operator (_system_line_factor), None when it rejects the solve (this
        system then goes to the reference solver until it changes; run-log warning)."""
        kept = self._system_line_factor()
        if kept is None:
            return None
        solution, relative, accepted = kept[0].solve(to_host(flat_rhs), kept[1])
        if accepted:
            return self.xp.asarray(solution)
        self.n_line_block_fallbacks += 1
        self.runtime_warnings.append(
            f'{self._line_block.label()}: line-block relative residual {relative:.3g} above the accept tolerance '
            f'{self._line_block.accept_tolerance:g} at lambda = {2.0 * math.pi * C0 / self.system.omega * 1e9:.6g} nm; '
            'solved by a host sparse direct factor instead (precision double rarely rejects)')
        self._reject_line_factor()
        return None

    def _adjoint_symmetrizer(self, host_operator=None):
        """Host D of the current system when D A is complex symmetric (so A^T = D A D^-1), else None (Bloch phase,
        eps_xy, or a measured asymmetry above cudss_factor.SYMMETRY_TOLERANCE); checked once per system (host_operator:
        a host copy of system.operator the caller holds, else one is downloaded)."""
        system = self.system
        if self._adjoint_symmetry is not None and self._adjoint_symmetry[0] is system:
            return self._adjoint_symmetry[1]
        symmetrizer = None if system.off_diagonal is not None else self._symmetrizer(system.omega)
        if symmetrizer is not None:
            import scipy.sparse
            from ....solvers.cudss_factor import SYMMETRY_TOLERANCE, relative_asymmetry
            host = host_operator if host_operator is not None else _host_sparse(system.operator)
            if relative_asymmetry(scipy.sparse.diags(symmetrizer) @ host) > SYMMETRY_TOLERANCE:
                symmetrizer = None
        self._adjoint_symmetry = (system, symmetrizer)
        return symmetrizer

    def _line_block_adjoint(self, flat_rhs):
        """x of operator^T x = flat_rhs on the kept line-block factor of the operator: x = D solve(flat_rhs / D) when
        D A is complex symmetric; None otherwise or on a rejection (the reference factor solves it)."""
        symmetrizer = self._adjoint_symmetrizer()
        if symmetrizer is None:
            return None
        scale = self.xp.asarray(symmetrizer)
        solution = self._solve_line_block(flat_rhs / scale)
        return None if solution is None else solution * scale

    def _solve_reference(self, flat_rhs, transpose):
        """x of the line_block physics' private SparseDirectSolver ('auto'): one factor per system, transposed too."""
        if self._reference_solver is None:
            self._reference_solver = SparseDirectSolver(backend=self.domain.backend.name,
                                                        label=lambda: f'{self._line_block.label()} reference')
            self._private_solvers.append(self._reference_solver)
        if self._reference_factorization is None:
            self._reference_solver.check_size(*self._grid_shape_and_periodicity())
            self._reference_factorization = self._reference_solver.factorize(self.system.operator,
                                                                             *self._grid_shape_and_periodicity())
            self.host_factor_bytes = self._reference_factorization.host_bytes
        return self._reference_factorization.solve(flat_rhs, transpose=transpose)

    def _solve_linear(self, flat_rhs, transpose=False):
        """x of system.operator x = flat_rhs (transpose: operator^T, the adjoint solve): line_block: its factor (a
        transposed or rejected solve: the reference sparse direct factor); sparse_direct: GMRES preconditioned by a
        SuperLU factor of an earlier operator at this omega while it reaches sparse_direct.RECYCLE_RTOL, else
        (re)factorise and solve directly."""
        if not transpose:
            self.last_recycled_iterations = None
        if self._line_block is not None:
            if transpose:
                solution = self._line_block_adjoint(flat_rhs)
            else:
                solution = self._solve_line_block(flat_rhs)
                self.last_linear_text = LINE_BLOCK_TEXT if solution is not None else _SPARSE_DIRECT_TEXT
            return solution if solution is not None else self._solve_reference(flat_rhs, transpose)
        if transpose and self._transposed_factorization is not None:   # the transpose's LU of this system (the
            return self._checked_transposed_solve(flat_rhs)            # driven LU may have been refactorised into it)
        if self._factorization is not None and not self._factorization_current:
            near = self._recycle_any_omega or self.solved_omega == self.omega
            initial_guess = self.solution if near and not transpose else None
            solution, iterations = self.linear_solver.solve_recycled(self._factorization, self.system.operator,
                                                                     flat_rhs, initial_guess, transpose=transpose)
            if solution is not None:
                if not transpose:
                    self.last_recycled_iterations = iterations
                return solution
            self._factorization = None   # too far from the factored operator: refactorise
        if self._factorization is None:
            self._factorize_operator()
        if transpose and is_cudss_factor(self._factorization) and not self._factorization.symmetric:
            return self._checked_transposed_solve(flat_rhs)
        try:
            return self._factorization.solve(flat_rhs, transpose=transpose)
        except CudssAccuracyError as error:   # a refreshed factor's deferred check missed at this, its first solve
            return self._fall_back_solve(error, flat_rhs, transpose)

    def factorise_current(self):
        """Hold a factor of the present operator itself (many back-substitutions follow: resonance_tuning)."""
        if self._line_block is None and not self._factorization_current:
            self._factorization = None
            self._factorize_operator()

    def _prepare_driven_factor(self):
        """Before a driven solve builds its rhs: factorise system.operator when no factor of it or of an earlier
        operator at this omega (GMRES-recycled by _solve_linear) is kept; line_block: the system's block factor."""
        if self._line_block is not None:
            self._system_line_factor()   # None once rejected: the reference factor waits for its rhs
        elif self._factorization is None:
            self._factorize_operator()

    def _factorize_operator(self):
        """_factorization = the 'linear' solver's factor of system.operator (cuDSS: LDL^T of D A, an LU when not
        symmetric, on the kept plan; MUMPS / PARDISO: host LDL^T of D A; SuperLU otherwise)."""
        options = {}
        if self.linear_solver.back_end in CUDSS_BACK_ENDS:   # LDL^T of D A (LU when not symmetric), plan reused
            previous = self._cudss_previous.take_previous()
            if previous is None:   # one LU on the device (_transposed_solve): the adjoint's, refactorised back
                previous = self._transposed_previous.take_previous()
            if previous is None:
                previous, self._transposed_factorization = self._transposed_factorization, None
            options = {'previous': previous, 'symmetric': True,   # K1: checked by the first solve (_solve_linear)
                       'symmetrizer': self._symmetrizer(self.system.omega), 'defer_check': True}
            del previous
        elif self.linear_solver.back_end in HOST_DIRECT_BACK_ENDS:   # host LDL^T of D A (LU when not symmetric):
            self._release_kept_cudss()   # recyclable and transposes natively, like SuperLU
            options = {'symmetric': True, 'symmetrizer': self._symmetrizer(self.system.omega)}
        else:   # SuperLU (also after an 'auto' runtime fell back from cuDSS: its kept factors are freed)
            self._release_kept_cudss()
        self._factorization = self.linear_solver.factorize(self.system.operator,
                                                           *self._grid_shape_and_periodicity(), **options)
        self.last_factor_seconds = self.linear_solver.last_factor_seconds
        self.host_factor_bytes = self._factorization.host_bytes
        self._factored_omega = self.system.omega
        self._factorization_current = True

    def _checked_transposed_solve(self, flat_rhs):
        """_transposed_solve inside _solve_linear's deferred-check catch (K1)."""
        try:
            return self._transposed_solve(flat_rhs)
        except CudssAccuracyError as error:
            return self._fall_back_solve(error, flat_rhs, True)

    def _fall_back_solve(self, error, flat_rhs, transpose):
        """A refreshed factor's deferred check missed at its first solve: an 'auto' runtime falls back to SuperLU for
        good (B1b), every cuDSS factor is dropped and the solve redone there; else the error is raised."""
        if not fell_back_to_superlu(self.linear_solver, error, flat_rhs.size):
            raise error
        self._drop_cudss_factors()
        return self._solve_linear(flat_rhs, transpose)   # refactorised on SuperLU (fall_back changed back_end)

    def _drop_cudss_factors(self):
        """Release every cuDSS factor of this physics (driven, transposed, kept for a plan) after an 'auto' fall_back."""
        for name in ('_factorization', '_transposed_factorization'):
            factorization = getattr(self, name)
            if is_cudss_factor(factorization):
                factorization.release()   # idempotent: a failed deferred check released it already
                setattr(self, name, None)
        self._factorization_current = False
        self._release_kept_cudss()

    def _release_device_factors(self):
        """Release every cuDSS factor of the driven solves (the current one and its transpose too; a host SuperLU /
        MUMPS / PARDISO factor stays) before a factorisation of the physics' own, e.g. the eigen solve's."""
        if is_cudss_factor(self._factorization):
            self._factorization.release()
            self._factorization = None
            self._factorization_current = False
        if is_cudss_factor(self._transposed_factorization):
            self._transposed_factorization.release()
            self._transposed_factorization = None
        self._release_kept_cudss()

    def _release_kept_cudss(self):
        """Release the cuDSS factors kept only for their plan (_cudss_previous, _transposed_previous)."""
        self._cudss_previous.release()
        self._transposed_previous.release()

    def _transposed_solve(self, flat_rhs):
        """x of system.operator^T x = flat_rhs by a cuDSS LU of the transpose (the adjoint solve when the driven factor
        is a general LU: Bloch phase, gyration_z), factorised on first use per system, plan reused. One LU on the device
        when A^T has A's pattern (the 5-point Bloch operator: structurally symmetric): the driven factor is refactorised
        into the transpose's (the same plan and options), a later driven solve of this system refactorises it back
        (one numeric refactorisation per switch; a forward -> adjoint -> new system sequence costs no more
        factorisations than two kept LUs did); another pattern (eps_xy couplings) keeps a second LU, as before."""
        if self._transposed_factorization is None:
            transposed = self.system.operator.T.tocsr()
            previous = self._transposed_previous.take_previous()
            if previous is None and is_cudss_factor(self._factorization) and _same_device_pattern(transposed,
                                                                                                  self.system.operator):
                previous, self._factorization = self._factorization, None
                self._factorization_current = False
            self._transposed_factorization = self.linear_solver.factorize(   # the driven options: one plan for both
                transposed, *self._grid_shape_and_periodicity(), previous=previous, symmetric=True,
                symmetrizer=self._symmetrizer(self.system.omega), defer_check=True)   # K1: _checked_transposed_solve
            del transposed, previous
        return self._transposed_factorization.solve(flat_rhs)

    def solve_summary(self):
        """One line on the last solve for the study log (back end, unknowns, wall times, factor size); None before."""
        if self.last_solve_seconds is None:
            return None
        grid = self.domain.grid
        linear = self.linear_solver
        if self._line_block is not None:
            layout = self._line_layout
            blocks = '' if layout is None else f', {layout.n_blocks} blocks of b = {layout.block_size}'
            text = (f'{grid.nx * grid.ny:,} unknowns, line-block solver ({linear.precision}{blocks}), last solve '
                    f'{self.last_linear_text}, solve {self.last_solve_seconds:.3g} s')
            if self.last_factor_seconds is not None:
                batch = ('' if self.last_batch_size is None
                         else f', one batch of {self.last_batch_size} wavelengths: later ones in it are solve-only')
                text += f' (last line-block factorisation {self.last_factor_seconds:.3g} s{batch})'
            if self.n_line_block_fallbacks:
                text += f'; {self.n_line_block_fallbacks} system(s) rejected and solved by host sparse direct'
            return text
        text = (f'{grid.nx * grid.ny:,} unknowns, sparse direct back end {linear.back_end}, solve '
                f'{self.last_solve_seconds:.3g} s')
        sweep = self._reduced_sweep
        if sweep is not None:   # the line-block branch above returns before: its text names the last solve instead
            text += (f' ({self.last_linear_text}; reduced sweep so far {sweep.n_reduced} reduced / {sweep.n_exact} '
                     f'exact, basis {sweep.size})')
        if linear.back_end == 'cusolver_qr':   # keyed on the back end: a device factor (cuDSS) also has no host bytes
            workspace = qr_workspace_bytes(*self._grid_shape_and_periodicity())
            return f'{text} (GPU QR refactorised in every solve, estimated workspace {format_bytes(workspace)})'
        if linear.n_recycled_solves:   # counts of the solver (shared by the NLFD channels)
            last = (f'{self.last_recycled_iterations} GMRES iterations'
                    if self.last_recycled_iterations is not None else 'factorised')
            text = (f'{text}; {linear.n_factorizations} factorisations, {linear.n_recycled_solves} solves '
                    f'GMRES-preconditioned by an earlier factor; last solve {last}')
        factor_seconds = 'n/a' if self.last_factor_seconds is None else f'{self.last_factor_seconds:.3g} s'
        if linear.back_end == 'scipy_splu':
            return (f'{text} (SuperLU factorisation {factor_seconds}, L + U factors '
                    f'{format_bytes(self.host_factor_bytes or 0)} of host memory)')
        description = getattr(self._factorization, 'description', None) or linear.back_end
        if linear.back_end in HOST_DIRECT_BACK_ENDS:   # library factor outside numpy: its own memory report
            return (f'{text} ({description} factorisation {factor_seconds}, factor '
                    f'{format_bytes(self.host_factor_bytes or 0)} of host memory)')
        if linear.back_end in CUDSS_BACK_ENDS:   # counts of the role solver (adjoint transposes included)
            return (f'{text} ({description} factorisation {factor_seconds}; {linear.n_factorizations} cuDSS '
                    f'factorisations on {linear.n_cudss_plans} plan(s))')
        return f'{text} ({description} factorisation {factor_seconds})'

    def work_counters(self):
        """Solves so far (summary 'solvers' physics counters; with a focused beam also extra_solves, the scan solves of
        solve_moved_beam), plus the counters of private (script) linear / eigen solvers; a build's role solvers report
        their own."""
        counters = {'solves': self.n_solves}
        self._drive_counters(counters)
        if self._line_block is not None:   # the reference sparse direct (rejected / adjoint solves) is private
            counters['line_block_fallbacks'] = self.n_line_block_fallbacks
        for solver in self._private_solvers:
            counters.update(solver.work_counters())
        return counters

    def _assemble(self, omega):
        """HarmonicSystem of the current materials (+ extra_permittivity) at omega: A1 operators with the complex PML
        stretch, complex128 Helmholtz operator (ez: PEC cells pinned; hz: PEC face weights 0; wall / mirror rows:
        WALL_SIGNS; conformal_pec weights); conducting sheets enter the operator only, not cell / face eps. cell_mu and
        the hz E-face eps go to the host (HarmonicSystem comment: read by lines / cells only; gpu: one transfer of
        16 / 48 B per cell per assembly), what the solves read stays on the run backend."""
        domain = self.domain
        materials = domain.materials
        xp = self.xp
        bc = self.boundary_config
        periodic_x, periodic_y = bool(bc.periodic_x), bool(bc.periodic_y)
        cell_dx, cell_dy = grid_cell_widths(domain.grid)
        # a system keeps its e differences matrix-free (below): a reassembly at its omega gathers the CSR again
        if self._yee_ops is None or self._yee_ops[0] != omega or isinstance(self._yee_ops[1].dx_e, EDifference):
            self._yee_ops = None   # free the previous omega's operators first
            polar = self.metric is not None   # polar: PML cells graded on the outermost r width (no mesh_config)
            if polar:
                self._yee_ops = (omega, yee_operators((cell_dx, cell_dy), bc, float(cell_dx[-1]), omega=omega, xp=xp,
                                                      polar_radius_min=domain.coordinates.radius_min))
            else:   # kept kron patterns: a new omega rebuilds only the 1D differences (wavelength scans)
                if self._kept_yee is None:
                    self._kept_yee = KeptYeeOperators((cell_dx, cell_dy), bc, cpml_grading_cell_size(domain), xp=xp)
                self._yee_ops = (omega, self._kept_yee.at(omega))
        ops = self._yee_ops[1]
        k0_squared = (omega / C0) ** 2
        cell_mu = cell_permeability(materials, omega, xp=xp)
        pec_cells = self.pec_cells
        conformal = self._conformal_arrays()
        if self.polarization == 'ez':
            cell_eps = cell_permittivity(materials, 'eps_r', self.dispersive_regions, omega, xp=xp)
            self._add_extra_permittivity((cell_eps,))
            if self.subpixel_smoothing is not None:   # averaged eps on the interface cells
                self.subpixel_smoothing.add_deltas('cells', cell_eps, materials, omega)
            # W = 1 / mu_face on both face sets, mu_face = the face's lower cell = the cell itself (A3 convention)
            weight_hi_x_faces = 1.0 / cell_mu
            if conformal is not None:   # E_z = 0 at the drawn wall: each link into the metal over t d (conformal_pec)
                weight_hi_y_faces = weight_hi_x_faces * conformal.face_scale_hi_y
                weight_hi_x_faces *= conformal.face_scale_hi_x
            else:
                weight_hi_y_faces = weight_hi_x_faces.copy() if self._wall_rows else weight_hi_x_faces
            self._zero_even_wall_faces(weight_hi_x_faces, weight_hi_y_faces)
            cell_term = k0_squared * cell_eps
            if self.loss_tangent != 0.0:
                cell_term *= 1.0 - 1j * self.loss_tangent
            for sheet in self.conducting_sheets:   # diagonal -j omega mu0 sigma_s / w_perp on the line cells
                cell_term[sheet.line] += k0_squared * sheet.permittivity_change(omega)
            operator = self._helmholtz(ops, weight_hi_x_faces, weight_hi_y_faces, cell_term)
            del cell_term
            operator = self._pin_outer_cells(operator, pec_cells)
            ops = self._drop_e_operators(ops, omega)
            host_eps, loss_part = self._kept_cells(cell_eps, 'eps_r')
            return HarmonicSystem(
                polarization='ez', omega=omega, ops=ops, operator=operator, weight_hi_x_faces=weight_hi_x_faces,
                weight_hi_y_faces=weight_hi_y_faces, cell_eps=host_eps, cell_eps_xx=None, cell_eps_yy=None,
                cell_mu=to_host(cell_mu), eps_hi_x_faces=None, eps_hi_y_faces=None, pec_cells=pec_cells,
                periodic_x=periodic_x, periodic_y=periodic_y,
                loss_eps_imag=(loss_part,))

        cell_eps_xx = cell_permittivity(materials, 'eps_xx', self.dispersive_regions, omega, xp=xp)
        cell_eps_yy = cell_permittivity(materials, 'eps_yy', self.dispersive_regions, omega, xp=xp)
        self._add_extra_permittivity((cell_eps_xx, cell_eps_yy))
        cell_eps_xy = self.assembly_eps_xy()   # kept on the system: the adjoint chain rule reads them
        cell_gyration = self.assembly_gyration()
        if (cell_eps_xy is not None or cell_gyration is not None) and self.metric is not None:
            raise NotImplementedError('FDFDPhysics: eps_xy / gyration_z on a polar grid is not supported (its face '
                                      'couplings use Cartesian cell areas; components there are radial / angular, so '
                                      'a Cartesian crystal is off-diagonal everywhere)')
        along_x, along_y, eta_xy, eta_yx = cell_eps_xx, cell_eps_yy, None, None
        if cell_eps_xy is not None or cell_gyration is not None:
            # E_x / E_y see 1 / eta_xx, 1 / eta_yy along their faces (harmonic.py header)
            xy_entry, yx_entry = off_diagonal_entries(cell_eps_xy, cell_gyration, xp=xp)
            product = xy_entry * yx_entry   # eps_xy^2 + g^2
            along_x = cell_eps_xx - product / cell_eps_yy
            along_y = cell_eps_yy - product / cell_eps_xx
            determinant = cell_eps_xx * cell_eps_yy - product
            eta_xy = -xy_entry / determinant
            if cell_gyration is not None:   # eta_yx != eta_xy: non-reciprocal
                eta_yx = -yx_entry / determinant
            del xy_entry, yx_entry, product, determinant
        eps_hi_y_faces = face_average(along_x, 1, periodic_y, cell_dy, xp=xp)   # eps_xx at E_x
        eps_hi_x_faces = face_average(along_y, 0, periodic_x, cell_dx, xp=xp)   # eps_yy at E_y
        del along_x, along_y
        if self.subpixel_smoothing is not None:   # averaged eps on the interface faces
            self.subpixel_smoothing.add_deltas('faces_y', eps_hi_y_faces, materials, omega)
            self.subpixel_smoothing.add_deltas('faces_x', eps_hi_x_faces, materials, omega)
        if self.loss_tangent != 0.0:
            if eta_xy is not None:
                raise NotImplementedError('FDFDPhysics: an artificial loss tangent (q_limit) with eps_xy / gyration_z '
                                          'is not supported')
            eps_hi_x_faces *= 1.0 - 1j * self.loss_tangent
            eps_hi_y_faces *= 1.0 - 1j * self.loss_tangent
        weight_hi_x_faces = 1.0 / eps_hi_x_faces   # V_x
        weight_hi_y_faces = 1.0 / eps_hi_y_faces   # V_y
        for sheet in self.conducting_sheets:   # tangential face: eps_face - j sigma_s / (omega eps0 w_dual)
            sheet_weights = weight_hi_y_faces if sheet.axis == 'x' else weight_hi_x_faces   # E_x / E_y faces
            sheet_weights[sheet.line] = 1.0 / (1.0 / sheet_weights[sheet.line] + sheet.permittivity_change(omega))
        face_fractions = cell_area_fractions = None
        if conformal is not None:   # Dey-Mittra: only the metal cells without a free face stay H_z = 0 rows
            pec_cells = conformal.fixed_cells
            face_fractions = (conformal.fraction_hi_x, conformal.fraction_hi_y)
            cell_area_fractions = conformal.area_fraction
            for weights, fractions in zip((weight_hi_x_faces, weight_hi_y_faces), face_fractions):
                xp.copyto(weights, weights.dtype.type(0), where=fractions == 0.0)   # E faces wholly in the metal
        if pec_cells is not None:
            xp.copyto(weight_hi_x_faces, weight_hi_x_faces.dtype.type(0),
                      where=face_pec(pec_cells, 0, periodic_x, xp=xp))
            xp.copyto(weight_hi_y_faces, weight_hi_y_faces.dtype.type(0),
                      where=face_pec(pec_cells, 1, periodic_y, xp=xp))
        self._zero_even_wall_faces(weight_hi_x_faces, weight_hi_y_faces)
        if conformal is None:
            operator = self._helmholtz(ops, weight_hi_x_faces, weight_hi_y_faces, k0_squared * cell_mu)
        else:   # area-scaled: K (free lengths l / L on the faces) - k0^2 mu diag(A_free), so still complex symmetric
            operator = self._helmholtz(ops, weight_hi_x_faces * face_fractions[0],
                                       weight_hi_y_faces * face_fractions[1], k0_squared * cell_mu * cell_area_fractions)
        off_diagonal = None
        if eta_xy is not None:   # E faces with weight 0 (PEC, even walls) and never-updated last faces carry no E
            active_hi_x_faces, active_hi_y_faces = active_coupling_faces(weight_hi_x_faces, weight_hi_y_faces,
                                                                         periodic_x, periodic_y)
            off_diagonal = off_diagonal_face_couplings((cell_dx, cell_dy), (periodic_x, periodic_y),
                                                       self.lower_wrap_factors, eta_xy, active_hi_x_faces,
                                                       active_hi_y_faces, xp=xp, eta_yx=eta_yx)
            del eta_xy, eta_yx, active_hi_x_faces, active_hi_y_faces
            y_faces_from_x_faces, x_faces_from_y_faces = off_diagonal
            operator = (operator - ops.dx_e @ x_faces_from_y_faces @ ops.dy_h
                        - ops.dy_e @ y_faces_from_x_faces @ ops.dx_h).tocsr()
        operator = self._pin_outer_cells(operator, None)
        ops = self._drop_e_operators(ops, omega)
        (host_eps_xx, loss_xx), (host_eps_yy, loss_yy) = (self._kept_cells(cell_eps_xx, 'eps_xx'),
                                                          self._kept_cells(cell_eps_yy, 'eps_yy'))
        return HarmonicSystem(
            polarization='hz', omega=omega, ops=ops, operator=operator, weight_hi_x_faces=weight_hi_x_faces,
            weight_hi_y_faces=weight_hi_y_faces, cell_eps=None, cell_eps_xx=host_eps_xx, cell_eps_yy=host_eps_yy,
            cell_mu=to_host(cell_mu), eps_hi_x_faces=to_host(eps_hi_x_faces), eps_hi_y_faces=to_host(eps_hi_y_faces),
            pec_cells=pec_cells,
            periodic_x=periodic_x, periodic_y=periodic_y, off_diagonal=off_diagonal, cell_eps_xy=cell_eps_xy,
            cell_gyration=cell_gyration, face_fractions=face_fractions, cell_area_fractions=cell_area_fractions,
            loss_eps_imag=(loss_xx, loss_yy))

    def _kept_cells(self, cell_eps, name):
        """(host copy of the cell eps without an artificial loss: port modes and lines, Im eps of q_abs with it)."""
        host_eps = to_host(cell_eps)
        if self.loss_tangent == 0.0:
            return host_eps, _loss_imaginary_part(cell_eps, host_eps, name)
        lossy = cell_eps * (1.0 - 1j * self.loss_tangent)
        return host_eps, _loss_imaginary_part(lossy, to_host(lossy), name)

    def _drop_e_operators(self, ops, omega):
        """ops with dx_e / dy_e as matrix-free operators.EDifference (yee_e_differences at omega), also in the omega
        cache: only the assembly reads the e CSR (Helmholtz plan, eps_xy couplings); the hz face-current rhs and the
        adjoints apply the e differences per solve without them (88 B per cell less on the device)."""
        domain = self.domain
        cell_widths = grid_cell_widths(domain.grid)
        if self.metric is not None:   # as the polar yee_operators of the assembly
            e_differences = yee_e_differences(cell_widths, self.boundary_config, float(cell_widths[0][-1]), omega,
                                              xp=self.xp, polar_radius_min=domain.coordinates.radius_min)
        else:
            e_differences = yee_e_differences(cell_widths, self.boundary_config, cpml_grading_cell_size(domain), omega,
                                              xp=self.xp)
        ops = replace(ops, dx_e=e_differences[0], dy_e=e_differences[1])
        self._yee_ops = (omega, ops)
        return ops

    def assembly_eps_xy(self):
        """hz float64 (nx, ny) eps_xy the assembly uses = the material eps_xy + the eps_xy_update change, 0 in PEC cells
        and in the outer two cell rows of every wall / mirror face (pinned images assume 5 points); None when all 0."""
        materials = self.domain.materials
        return self._assembled_off_diagonal(((getattr(materials, OFF_DIAGONAL_ARRAY)
                                              if OFF_DIAGONAL_ARRAY in materials.property_names() else None),
                                             self._coupled_eps_xy))

    def assembly_gyration(self):
        """hz float64 (nx, ny) gyration g (material gyration_z: eps_xy +- j g, harmonic.py header) the assembly uses, 0
        in PEC cells and the outer two cell rows of every wall face (as assembly_eps_xy); None when all 0 or ez."""
        materials = self.domain.materials
        if self.polarization != 'hz' or GYRATION_Z not in materials.property_names():
            return None
        return self._assembled_off_diagonal((getattr(materials, GYRATION_Z),))

    def _assembled_off_diagonal(self, arrays):
        """float64 (nx, ny) sum of the non-None arrays, zeroed in PEC cells and the outer two rows of every wall /
        mirror face; None without any or when all 0 (one host sync)."""
        parts = [array for array in arrays if array is not None]
        if not parts:
            return None
        xp = self.xp
        cell_values = parts[0].astype(xp.float64)
        for part in parts[1:]:
            cell_values += part
        if self.pec_cells is not None:
            xp.copyto(cell_values, 0.0, where=self.pec_cells)
        for axis, outer, inner, _, _ in self._wall_rows:
            cell_row(cell_values, axis, outer)[...] = 0.0
            cell_row(cell_values, axis, inner)[...] = 0.0
        if not bool(xp.any(cell_values != 0.0)):   # one host sync per assembly: all zero keeps 5 points
            return None
        return cell_values

    def _add_extra_permittivity(self, cell_eps_arrays):
        """Add extra_permittivity in place to the assembly's cell eps(omega) (ez (eps,), hz (eps_xx, eps_yy))."""
        if self._extra_permittivity is None:
            return
        box, values = self._extra_permittivity
        for cell_eps, extra in zip(cell_eps_arrays, values):
            if extra is not None:
                region = cell_eps if box is None else cell_eps[box]   # a view: += writes into cell_eps
                region += extra

    def _helmholtz(self, ops, weight_hi_x_faces, weight_hi_y_faces, cell_term):
        """helmholtz_operator; Cartesian: on the kept term plan of _kept_yee (one fixed pattern for every omega)."""
        if self._kept_yee is not None:   # falls back itself for ops it did not make
            return self._kept_yee.helmholtz(ops, weight_hi_x_faces, weight_hi_y_faces, cell_term)
        return helmholtz_operator(ops, weight_hi_x_faces, weight_hi_y_faces, cell_term, xp=self.xp)

    def _zero_even_wall_faces(self, weight_hi_x_faces, weight_hi_y_faces):
        """Face weight 0 on the inner face of each even (sign +1) wall / mirror row: zero flux, E (hz) / H (ez) = 0."""
        for axis, _, _, inner_face, sign in self._wall_rows:
            if sign == 1.0:
                cell_row(weight_hi_x_faces if axis == 0 else weight_hi_y_faces, axis, inner_face)[...] = 0

    def _pinned_cells(self, pec_cells):
        """New run-backend bool (nx, ny) of the cells solved as identity rows: pec_cells (None = none) and the
        outermost wall / mirror cells."""
        xp = self.xp
        pinned = xp.zeros(self._field_re.shape, dtype=xp.bool_) if pec_cells is None else pec_cells.copy()
        for axis, outer, _, _, _ in self._wall_rows:
            cell_row(pinned, axis, outer)[...] = True
        return pinned

    def _pin_outer_cells(self, operator, pec_cells):
        """pin_image_cells of the outermost wall / mirror cells (u = sign u_inner) and of `pec_cells` (ez, sign 0);
        the operator itself when there is neither."""
        if not self._wall_rows and pec_cells is None:
            return operator
        xp = self.xp
        pinned = self._pinned_cells(pec_cells)
        image_signs = xp.zeros(self._field_re.shape, dtype=xp.float64)
        for axis, outer, _, _, sign in self._wall_rows:
            cell_row(image_signs, axis, outer)[...] = sign
        if pec_cells is not None:   # an E_z PEC cell on a wall row is 0 (the FDTD's PEC keep), no image
            xp.copyto(image_signs, 0.0, where=pec_cells)
        return pin_image_cells(operator, pinned, image_signs, xp=xp)

    # --- material helpers ---

    def add_dispersive(self, pole, mask):
        """Record a Drude / Lorentz pole on a bool cell mask of the run backend (None = everywhere) for the assembly (no
        ADE); the permittivity arrays stay the background."""
        check_pole(pole)
        if mask is not None:
            check_backend_array(mask, self._field_re.shape, self.xp.bool_, 'Pole mask', xp=self.xp)
        record_dispersive_region(self.dispersive_regions, pole, mask)
        self._mark_system_dirty()

    def add_pec_region(self, mask):
        """Perfect electric conductor on a bool (nx, ny) cell mask of the run backend."""
        check_backend_array(mask, self._field_re.shape, self.xp.bool_, 'PEC mask', xp=self.xp)
        self.pec_cells = add_pec_cells(self.pec_cells, mask)
        self.conformal_pec = None   # the free cells changed
        self._mark_system_dirty()

    def set_conformal_boundaries(self, locator):
        """solver_defaults.conformal_boundaries: pec_domain features call add_conformal_pec_region with
        locator.inside(entities) (model.boundary_locator.GeometryLocator, duck-typed); None = staircased PEC."""
        self.conformal_locator = locator

    def add_conformal_pec_region(self, mask, inside):
        """PEC on the run-backend bool mask whose drawn outline is inside(x, y) -> bool (host): pec_cells now (ports,
        sources read the staircase), the assembly by conformal_pec (ez: wall distances, hz: free lengths / areas)."""
        self._require_cartesian('conformal PEC')
        self.add_pec_region(mask)
        self._conformal_mask = add_pec_cells(self._conformal_mask, mask)
        self._conformal_tests.append(inside)

    def _conformal_arrays(self):
        """conformal_pec.ConformalFDFD of the conformal regions on the run backend (one host build per PEC change), None
        without one."""
        if not self._conformal_tests:
            return None
        if self.conformal_pec is None:
            config = self.boundary_config
            host_arrays = build_conformal_fdfd(self.domain, self.polarization, to_host(self.pec_cells),
                                               to_host(self._conformal_mask), union_test(self._conformal_tests),
                                               (bool(config.periodic_x), bool(config.periodic_y)))
            self.conformal_pec = host_arrays.on_backend(self.xp)
        return self.conformal_pec

    @property
    def extra_permittivity(self):
        """None or (box slices | None = full grid, ez (array,) | hz (xx | None, yy | None)) complex128 relative eps added
        to the cell eps(omega) of the assembly before the face averaging (set_extra_permittivity)."""
        return self._extra_permittivity

    def set_extra_permittivity(self, values, box=None):
        """Physics-private permittivity change on `box` (2 slices; None = full grid), never written into the
        MaterialGrid (e.g. an NLFD channel's Kerr eps): ez one complex xp array, hz (xx, yy) (None = no change);
        None clears it. Sources and q_abs see it (Im < 0 = loss); port modes do not (they stay current)."""
        if values is None:
            self._extra_permittivity = None
            self._mark_system_dirty(ports=False)
            return
        values = (values,) if self.polarization == 'ez' else tuple(values)
        if len(values) != len(self.permittivity_arrays):
            raise ValueError(f"extra_permittivity of an {self.polarization!r} physics needs "
                             f"{len(self.permittivity_arrays)} array(s) ({', '.join(self.permittivity_arrays)}), got "
                             f"{len(values)}")
        grid_shape = self._field_re.shape
        if box is None:
            box_shape = grid_shape
        else:
            box = tuple(box)
            if len(box) != 2 or not all(isinstance(part, slice) and part.step in (None, 1) for part in box):
                raise ValueError(f"extra_permittivity box must be two step-1 slices, got {box!r}")
            box_shape = tuple(len(range(*part.indices(size))) for part, size in zip(box, grid_shape))
        xp = self.xp
        for extra in values:
            if extra is not None and (not isinstance(extra, xp.ndarray) or extra.shape != box_shape):
                raise ValueError(f"extra_permittivity arrays must be {xp.__name__} arrays of the box shape {box_shape}, "
                                 f"got {type(extra).__name__} {getattr(extra, 'shape', None)}")
        self._extra_permittivity = (box, tuple(None if extra is None else extra.astype(xp.complex128, copy=False)
                                               for extra in values))
        self._mark_system_dirty(ports=False)

    def add_conducting_sheet(self, axis, position, span=None, conductivity=0j):
        """Zero-thickness conducting sheet (2D material) on an axis-aligned line (axis 'x' = along x at y = position;
        span as add_line_source): only the tangential E conducts, `conductivity` = sigma_s [S] (complex number) or a
        callable omega -> complex (sheet_conductivity.SheetConductivity); exp(+j omega t), inductive Im < 0."""
        self._require_cartesian('add_conducting_sheet')
        if not callable(conductivity):
            conductivity = SheetConductivity('constant', value=complex(conductivity))
        line = sheet_line(self.domain, self.boundary_config, self.polarization, axis, position, span,
                          "Conducting sheet")
        dx_cells, dy_cells = grid_cell_widths(self.domain.grid)
        cell_width = float((dy_cells if axis == 'x' else dx_cells)[line.line_cell])
        # ez: E_z at the line-cell centres, the delta spread over the cell (Yee width); hz: the tangential E on their
        # hi faces, spread over the dual face spacing (sheet_line's normal_width there)
        normal_width = cell_width if self.polarization == 'ez' else line.normal_width
        sheet = ConductingSheet(axis, line.line_cell, line.along, normal_width, cell_width, conductivity)
        sheet.sigma(self.omega)   # fail now on a non-finite model value
        self.conducting_sheets.append(sheet)
        self._mark_system_dirty(ports=False)   # port modes do not see a sheet
        return sheet

    # --- sources (FDTD amplitude meanings; phase [deg], 0 = cos carrier) ---

    def _add_source(self, source):
        self.sources.append(source)
        self._solution_dirty = True
        if hasattr(source, 'solve'):
            self._port_modes_current = False
        return source

    def add_point_source(self, x, y, current=1e-3, phase=0.0):
        """z-directed filament current `current` [A] at (x, y) (ez only): J = I e^{j phase} / (dx_i dy_j) (polar: (x,
        y) = (r - radius_min, phi), the sector area r_c dr dphi)."""
        require_polarization(self.polarization, 'ez', 'add_point_source')
        ix, iy, cell_area = self._point_cell(x, y, "Point source")
        return self._add_source(PointCurrentPhasor(ix, iy, current, phase, cell_area))

    def add_magnetic_line_current(self, x, y, magnetic_current=1.0, phase=0.0):
        """z-directed magnetic line current K_m = `magnetic_current` [V] at (x, y) (hz only; polar as add_point_source);
        in a uniform medium |H_z| = omega eps0 eps_r K_m / 4 |H0^(2)(k r)|."""
        require_polarization(self.polarization, 'hz', 'add_magnetic_line_current')
        ix, iy, cell_area = self._point_cell(x, y, "Magnetic line current")
        return self._add_source(MagneticCurrentPhasor(ix, iy, magnetic_current, phase, cell_area))

    def _point_cell(self, x, y, label):
        """(ix, iy, cell area [m^2]) of a point source: placement.point_source_cell, the metric area on a polar grid."""
        ix, iy, cell_area = point_source_cell(self.domain, x, y, label)
        if self.metric is not None:
            cell_area = float(self.metric.volume.along_x[ix] * self.metric.volume.along_y[iy])
        return ix, iy, cell_area

    def _require_cartesian(self, label):
        """NotImplementedError on a polar Domain for a feature whose placement / weights assume Cartesian cells."""
        if self.metric is not None:
            raise NotImplementedError(
                f'FDFDPhysics: {label} is not available on a polar (r, phi) grid yet (its placement or weights use '
                'Cartesian cell widths); polar runs take point / magnetic line currents, probes, flux monitors, PEC, '
                'poles and the eigenfrequency solve')

    def add_electric_dipole(self, x, y, dipole_moment=1e-3, orientation=0.0, phase=0.0):
        """In-plane electric dipole (hz only), M = `dipole_moment` [A] along `orientation` [deg, ccw from +x] on the
        faces around the cell; |H_z| = k M/4 |H1^(2)(k r)| |sin(phi - theta)|."""
        require_polarization(self.polarization, 'hz', 'add_electric_dipole')
        self._require_cartesian('add_electric_dipole')
        ix, iy, _ = point_source_cell(self.domain, x, y, "Electric dipole")
        faces = electric_dipole_faces(self.domain, self.boundary_config, ix, iy, dipole_moment, orientation)
        # The lo face of cell 0 wraps to the last face, one period up: Bloch factor e^{-j k L} = 1 / lower wrap factor.
        phased_faces = []
        for component, i, j, current_density in faces:
            if component == 'ey' and i > ix:
                current_density /= self.lower_wrap_factors[0]
            elif component == 'ex' and j > iy:
                current_density /= self.lower_wrap_factors[1]
            phased_faces.append((component, i, j, current_density))
        return self._add_source(ElectricDipolePhasor(ix, iy, phased_faces, phase, dipole_moment=dipole_moment))

    def add_line_source(self, axis, position, amplitude=1.0, phase=0.0, span=None):
        """Sheet current radiating `amplitude` [V/m] to each side in the local medium; axis 'x' = line along x at
        y = position. span = (start, end) physical -> cells [cell(start), cell(end)+1), an end on a cpml window edge
        continued through the PML; None = whole grid line."""
        return self._add_sheet_current(axis, position, amplitude, phase, span, "Line source")

    def add_gaussian_beam(self, axis, position, waist, center, amplitude=1.0, phase=0.0, span=None):
        """Line source with transverse factor exp(-((s - center)/waist)^2); `amplitude` = peak field [V/m] on the
        waist line."""
        if not waist > 0:
            raise ValueError(f"Gaussian beam waist must be > 0, got {waist}")
        return self._add_sheet_current(axis, position, amplitude, phase, span, "Gaussian beam", waist=waist,
                                       center=center)

    def _add_sheet_current(self, axis, position, amplitude, phase, span, label, waist=None, center=None):
        """ez: J_z through the line cells' centres; hz: J_x (axis 'x') / J_y (axis 'y') on their hi faces; Bloch k != 0:
        times e^{-j k.r} along the line (sources.bloch_line_phase, as the FDTD Bloch line sources)."""
        self._require_cartesian(label)
        sheet = sheet_line(self.domain, self.boundary_config, self.polarization, axis, position, span, label,
                           waist=waist, center=center)
        line_phase = None
        if self.boundary_config.has_bloch_phase:
            line_phase = bloch_line_phase(self.domain.grid, self.boundary_config, axis, sheet.line_cell,
                                          sheet.span_cells)
        return self._add_source(SheetCurrentPhasor(axis, sheet, amplitude, phase, self.polarization, line_phase,
                                                   label=label))

    def add_tfsf(self, x0, y0, x1, y1, amplitude=1.0, phase=0.0, model_check=None):
        """+x plane wave of incident peak `amplitude` [V/m] (E_z on ez; in-plane |E| on hz, H_z = n |E| / eta0) inside
        the box (uniform or graded grids; box edges in one uniform background medium, else finalize warns; on a periodic
        y axis the box may span every y cell), scattered field outside it; a Bloch ky != 0 makes it the oblique wave at
        ky (model_check, None: the domain's, decides on graded y cells)."""
        self._require_cartesian('add_tfsf')
        d = self.domain
        bc = self.boundary_config
        periodic_y = bc.periodic_y
        # a box reaching a y mirror face of the wave's parity opens onto it: the pinned ghost row and the zero face
        # weight of an even mirror (WALL_SIGNS +1) leave no correction there, so nothing else changes
        cells = tfsf_box_cells(d, x0, y0, x1, y1, full_period_y=periodic_y, boundary_config=bc,
                               polarization=self.polarization)
        ix0, ix1, iy0, iy1 = cells
        full_period_y = periodic_y and iy0 == 0 and iy1 == d.grid.ny
        return self._add_source(PlaneWavePhasor(ix0, ix1, iy0, iy1, amplitude, phase, self.polarization,
                                                grid_cell_widths(d.grid), full_period_y=full_period_y,
                                                bloch_ky=bc.bloch_ky if bc.bloch_y else 0.0,
                                                open_faces=tfsf_open_faces(bc, box_window_faces(d, cells),
                                                                           self.polarization),
                                                model_check=model_check_of(d) if model_check is None else model_check))

    def add_mode_source(self, axis, position, span, power=1.0, mode_number=1, direction='positive', phase=0.0):
        """One-sided source of slab mode `mode_number` carrying `power` [W/m] toward +normal ('positive') or -normal on
        a line (axis 'x' = along x at y = position); span = (start, end) along the line [m]."""
        self._require_cartesian('add_mode_source')
        power = float(power)
        if not (math.isfinite(power) and power > 0):
            raise ValueError(f"mode source power must be finite and > 0 [W/m], got {power}")
        line_cell, span_cells, label = port_cells(self.domain, axis, position, span, 'Mode source')
        return self._add_source(ModeSourcePhasor(self, axis, line_cell, span_cells, power, mode_number, direction,
                                                 phase, label))

    # --- focused beams and their drive contract (brillouin_scattering: physics/mechanics) ---

    def add_focused_beam(self, axis, position, span, power, waist, focus, numerical_aperture=None,
                         direction='positive', phase=0.0, name='', model_check=None):
        """One-sided focused beam (fdfd_sources.FocusedBeamPhasor, focused_beam.py) from a line (axis 'x' = along x at
        y = position; span = (start, end) along it [m]): `power` [W/m] in the unfolded structure toward +normal
        ('positive') or -normal, waist [m] = 1/e field radius at the focus, focus = drawing-frame (x, y) [m],
        numerical_aperture caps the angular spectrum (None: propagating waves only), phase [deg] of the incident
        out-of-plane field at the focus; name keys drive_sources ('' = 'focused_beam_<k>'). NotImplementedError on a
        polar grid; ValueError for a periodic axis, a mirror face normal to the beam axis, a focus off the mirror plane
        the line ends on, or a repeated name; model_check (None: the domain's) decides on non-uniform cells along or
        across the line."""
        self._require_cartesian('add_focused_beam')
        name = self._drive_source_name(name)
        label = f"Focused beam '{name}'"
        line = focused_beam_line(self.domain, self.boundary_config, self.polarization, axis, position, span,
                                 direction, label, model_check)
        return self._add_source(FocusedBeamPhasor(line, power, waist, focus, numerical_aperture, phase,
                                                  self.polarization, name))

    def _require_driven_solution(self, method):
        """ValueError unless solution is the driven solve of the current system (no reassembly, no new source, no shown
        resonance since)."""
        if self.solution is None or self.system is None:
            raise ValueError(f'{method}: not solved yet (the optics solves in the background stage of the study first)')
        if self._system_dirty or self._solution_dirty:
            raise ValueError(f'{method}: the system or a source of this physics changed since its last solve (a '
                             'coupling or material update after the background solve?); solve it again first (step())')
        if self.selected_resonance is not None:
            raise ValueError(f'{method}: resonance {self.selected_resonance} is shown, not the driven solve; solve the '
                             'driven problem first (step())')

    def _moved_beam_solution(self, source, moved):
        """solve_moved_beam (focused_beam.FocusedBeamDrive; offset = (dx, dy) [m], an along-line offset of a beam
        ending on a mirror plane refused): run-backend complex128 (nx, ny) solution with `moved` in place of `source`
        on the factor of the last solve (wall rows filled, PEC zeroed); the face-field cache stays that of the last
        solve."""
        system = self.system
        xp = self.xp
        # as _solve: a factor that must be made again (an adjoint solve refactorised the one LU into the transpose's)
        # before the rhs exists, never beside it
        self._prepare_driven_factor()
        rhs = xp.zeros(self._field_re.shape, dtype=xp.complex128)
        for item in self.sources:
            (moved if item is source else item).add_to_rhs(rhs, self, system)
        self._zero_fixed_rows(rhs, system)
        solution = self._solve_linear(rhs.ravel()).reshape(rhs.shape)   # a fresh array of the back end
        del rhs
        self._fill_wall_rows(system.pec_cells, solution)
        return solution

    def drive_fields(self, solution):
        """focused_beam.DriveFields (host) of a driven solution of the current system (self.solution or a
        solve_moved_beam result): the window E on its Yee points (ez E_z at the cell centres; hz E_x on the y faces and
        E_y on the x faces of Ampere's law, the sources' face currents included, from the window's lower edge face to
        its upper one: the lower one is the hi face of the cell below, wrapped on a periodic axis (Bloch phase
        included), the first face repeated at an unpadded wall as face_mean_at_centres does), their grids, the
        staircase cell permittivity each component sees (ez eps_r of the system without the subpixel-smoothing deltas;
        hz the eps_xx / eps_yy cells, which smoothing never changes), the staircase PEC cells and omega. ValueError as
        solve_moved_beam's state checks, or for another shape."""
        self._require_driven_solution('drive_fields')
        if tuple(solution.shape) != self._field_re.shape:
            raise ValueError(f'drive_fields: solution shape {tuple(solution.shape)} is not the grid '
                             f'{self._field_re.shape}')
        xp = self.xp
        system = self.system
        window = tuple(self.domain.physical_window())
        x, y = (np.array(np.asarray(centres, dtype=np.float64)[part])
                for centres, part in zip(self.domain.cell_centers(), window))
        if self.polarization == 'ez':
            # the system's cell eps is a host array (HarmonicSystem comment): the window is copied there, and the
            # staircase subtracts the float32 deltas (SubpixelSmoothing.delta, on the materials' backend) on the host,
            # as optomechanics reads it: no complex128 full-grid temporary beside the kept factor
            cell_eps = np.array(system.cell_eps[window])
            if self.subpixel_smoothing is not None:
                deltas = xp.zeros(self._field_re.shape, dtype=DTYPE)
                self.subpixel_smoothing.add_deltas('cells', deltas, self.domain.materials, system.omega)
                cell_eps -= to_host(deltas[window])
                del deltas
            fields = {'ez': host_copy(solution[window])}
            grids = {'ez': (x, y)}
            eps = {'ez': cell_eps}
        else:
            ex_faces, ey_faces = self.face_fields(None if solution is self.solution else solution)
            wrap_x, wrap_y = self.lower_wrap_factors
            config = self.boundary_config
            edges = tuple(np.array(np.asarray(axis_edges, dtype=np.float64)[part.start:part.stop + 1])
                          for axis_edges, part in zip(self.domain.cell_edges(), window))
            fields = {}
            for name, faces, axis, periodic, wrap in (('ex', ex_faces, 1, config.periodic_y, wrap_y),
                                                      ('ey', ey_faces, 0, config.periodic_x, wrap_x)):
                fields[name] = to_host(_window_faces(faces, axis, window, periodic, wrap, xp))
            del ex_faces, ey_faces
            grids = {'ex': (x, edges[1]), 'ey': (edges[0], y)}
            # host arrays of the system (HarmonicSystem comment): window copies
            eps = {'ex': np.array(system.cell_eps_xx[window]), 'ey': np.array(system.cell_eps_yy[window])}
        pec = None if self.pec_cells is None else np.array(to_host(self.pec_cells[window]), dtype=bool)
        return DriveFields(omega=float(system.omega), x=x, y=y, fields=fields, grids=grids, eps=eps, pec=pec,
                           polarization=self.polarization)

    # --- monitors ---

    def _add_monitor(self, monitor):
        """Append a monitor (its device arrays moved to the run backend first); it records the last solve at once when
        there is one."""
        if hasattr(monitor, 'use_array_module'):
            monitor.use_array_module(self.xp)
        self.monitors.append(monitor)
        if hasattr(monitor, 'solve'):
            self._port_modes_current = False
        if self.solution is not None and self.system is not None:
            monitor.record(self, self.system)
        return monitor

    def add_field_probe(self, x, y, field_component=None):
        """Complex phasor of one component at the cell containing (x, y) per solve; None = the out-of-plane field."""
        ix, iy, field_component = probe_cell(self.domain, self.polarization, x, y, field_component)
        return self._add_monitor(HarmonicProbe(ix, iy, field_component, COMPONENT_UNITS[field_component],
                                               polar=self.metric is not None))

    def add_flux_monitor(self, axis, position, span):
        """Time-averaged Poynting power [W/m] through a line (axis 'x' = along x at y = position, as add_line_source;
        > 0 toward +y); span = (start, end) along the line [m]. The monitor's own `axis` is the normal. Polar: axis 'x'
        = a ray at phi = position (power toward +phi), axis 'y' = the arc through the hi r faces of the line cells
        (outward; arc lengths r_f dphi, so a closed circle gives the exact discrete power balance)."""
        normal_axis, line_cell, span_cells, along_widths = flux_line_cells(self.domain, axis, position, span)
        if self.metric is not None and normal_axis == 'x':
            along_widths = self.metric.x_face_area.along_x[line_cell + 1] * self.metric.x_face_area.along_y
        return self._add_monitor(HarmonicFluxMonitor(normal_axis, line_cell, span_cells, along_widths,
                                                     self.polarization))

    def add_mode_monitor(self, axis, position, span, mode_number=1):
        """Powers of slab mode `mode_number` travelling toward +normal / -normal through a line (axis as
        add_mode_source) per solve (fdfd_ports.harmonic_mode_monitor_result)."""
        self._require_cartesian('add_mode_monitor')
        line_cell, span_cells, label = port_cells(self.domain, axis, position, span, 'Mode monitor')
        return self._add_monitor(HarmonicModeMonitor(self, axis, line_cell, span_cells, mode_number, label))

    def add_stored_energy_monitor(self, cells, label='Stored energy'):
        """Time-averaged EM energy [J/m] in the host bool (nx, ny) `cells` inside the physical window per driven solve,
        and photons per watt of a single mode source (resonance_budget.StoredEnergyMonitor)."""
        return self._add_monitor(StoredEnergyMonitor(self, cells, label))

    def add_near_to_far(self, x0, y0, x1, y1):
        """Near-to-far-field box: the out-of-plane field and the tangential in-plane field (face mean) of every solve
        sampled on the centres of columns x0, x1 and rows y0, y1 of the half-open cell box, corners included."""
        self._require_cartesian('add_near_to_far')
        d = self.domain
        ix0, ix1, iy0, iy1 = near_to_far_box_cells(d, x0, y0, x1, y1)
        return self._add_monitor(HarmonicNearToFar(ix0, ix1, iy0, iy1, d.cell_centers(), polarization=self.polarization,
                                                   mirrors=mirror_planes(d, self.boundary_config)))

    # --- adjoint sensitivity (adjoint.py) ---

    def add_objective(self, axis, position, span, quantity='flux', mode_number=1, weight=1.0):
        """Objective term weight * value on a line (axis as add_flux_monitor): 'flux' [W/m] through it, or
        'mode_power_positive' / 'mode_power_negative' = |a|^2 [W/m] of mode_number; J sums every term."""
        self._require_cartesian('add_objective')
        if quantity not in OBJECTIVE_QUANTITIES:
            raise ValueError(f"objective quantity must be one of {', '.join(OBJECTIVE_QUANTITIES)}, got {quantity!r}")
        if quantity == 'flux':
            normal_axis, line_cell, span_cells, along_widths = flux_line_cells(self.domain, axis, position, span)
            mirror_factor = line_mirror_factor(self.domain, self.boundary_config, normal_axis, span_cells)
            return self.add_objective_monitor(FluxObjective(normal_axis, line_cell, span_cells, along_widths,
                                                            self.polarization, weight, mirror_factor))
        line_cell, span_cells, label = port_cells(self.domain, axis, position, span, 'Objective')
        return self.add_objective_monitor(ModePowerObjective(self, axis, line_cell, span_cells, mode_number, label,
                                                             quantity.rsplit('_', 1)[1], weight))

    def add_intensity_objective(self, cells, weight=1.0, label='Intensity objective'):
        """Objective term weight * integral of |E|^2 dA [V^2] over a bool (nx, ny) mask (adjoint.IntensityObjective)."""
        self._require_cartesian('add_intensity_objective')
        return self.add_objective_monitor(IntensityObjective(self, cells, weight, label))

    def add_field_objective(self, function, unit='', label='Field objective'):
        """An objective given by a Python function of the fields and its derivative (adjoint.FieldFunctionObjective)."""
        return self.add_objective_monitor(FieldFunctionObjective(self, function, unit, label))

    def add_objective_monitor(self, objective):
        """Keep an objective (adjoint.is_objective) and label the design regions with the unit of J."""
        self._add_monitor(objective)
        for region in self.design_regions:
            region.objective_unit = self.objective_unit
        return objective

    @property
    def objective_unit(self) -> str:
        """Unit of J (optimization study labels, design_region result)."""
        return objectives_unit(self.monitors)

    def set_loss_tangent(self, value):
        """Artificial uniform loss: the operator holds (1 - j value) times every relative permittivity, which adds value
        to 1 / Q of every resonance (a limit 1 / value on Q); counted in the absorbed power, not in the port modes.
        0: none."""
        value = float(value)
        if not (math.isfinite(value) and value >= 0.0):
            raise ValueError(f'loss tangent must be finite and >= 0, got {value!r}')
        if value != self.loss_tangent:
            self.loss_tangent = value
            self._mark_system_dirty(ports=False)

    def solve_adjoint(self, flat_rhs):
        """x of operator^T x = flat_rhs (unconjugated) for the system of the last solve, on its factorisation (SuperLU
        trans='T', MUMPS / PARDISO transposed solves; GMRES-recycled or refactorised like a forward solve); ValueError
        when the solution shown is not the driven solve of self.system (a resonance, or a reassembly since)."""
        if self.solution is None or self.system is None:
            raise ValueError("not solved yet: FDFDPhysics.solve_adjoint needs a solve (step or solve_harmonic) first")
        if not self._system_solved or self.selected_resonance is not None:
            raise ValueError('FDFDPhysics.solve_adjoint: the assembled system is not that of the last driven solve (a '
                             'resonance is shown, or an eigenfrequency solve reassembled it since); solve again first')
        return self._solve_linear(self.xp.asarray(flat_rhs, dtype=self.xp.complex128), transpose=True)

    def eps_sensitivity(self):
        """adjoint.EpsSensitivity of the objectives at the last driven solve (one transposed solve, cached per solve and
        objectives; hz also dJ/d eps_xy); zeros without objectives, before a solve or while a resonance is shown."""
        objectives = self.objective_monitors()
        if self.selected_resonance is not None or not objectives:
            grid = self.domain.grid
            return EpsSensitivity(0.0, None, {}, self.xp.zeros((grid.nx, grid.ny), dtype=DTYPE))
        restored = self._restored_sensitivity
        if restored is _NOT_KEPT:   # the live system belongs to another solve: no transposed solve can serve it
            raise ValueError('eps_sensitivity: this snapshot kept no adjoint gradient (kept only when the optimization '
                             'iteration or a read computed it before the snapshot was recorded)')
        if restored is not None:
            return restored
        key = (self.n_solves, objectives)
        if self._sensitivity is None or self._sensitivity[0] != key:
            self._sensitivity = None   # free the previous gradient first
            self._sensitivity = (key, eps_sensitivity(self, self._wall_rows))
        return self._sensitivity[1]

    def objective_monitors(self) -> tuple:
        """The objective features among the monitors (adjoint.is_objective), in monitor order."""
        return tuple(monitor for monitor in self.monitors if is_objective(monitor))

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---

    def solution_state(self, materials=False):
        """Host copies of what the renderer reads from the shown solve: the phasor and its face fields (they need that
        solve's system), q_abs, its omega / resonance, the adjoint gradient when computed for it (never solved here),
        the design densities; materials: the permittivity arrays, sigma_e, crystallinity and the hz eps_xy change."""
        self._refresh_pending_state()
        shown = self.solution is not None
        state = {'solution': host_copy(self.solution) if shown else None,
                 'face_fields': tuple(host_copy(values) for values in self.face_fields()) if shown else None,
                 'q_abs': host_copy(self._q_abs), 'solved_omega': self.solved_omega,
                 'selected_resonance': self.selected_resonance, 'n_solves': self.n_solves,
                 'sensitivity': self._kept_sensitivity_state(),
                 'design': [(region.density.copy(), region.map.projection_beta) for region in self.design_regions]}
        if materials:
            state['materials'] = material_solution_state(self, (*self.permittivity_arrays, 'sigma_e'))
            state['coupled_eps_xy'] = self._coupled_eps_xy_state()
        return state

    def _kept_sensitivity_state(self):
        """Host copies of the eps_sensitivity() result of the shown solve (the restored one, else the cache when it
        belongs to this solve and objective set), None when none was computed."""
        sensitivity = self._restored_sensitivity
        if sensitivity is None:
            cached = self._sensitivity
            if cached is None or cached[0] != (self.n_solves, self.objective_monitors()):
                return None
            sensitivity = cached[1]
        elif sensitivity is _NOT_KEPT:
            return None
        off_diagonal = sensitivity.off_diagonal_density
        return {'objective': sensitivity.objective, 'omega': sensitivity.omega,
                'density': host_copy(sensitivity.density),
                'off_diagonal_density': None if off_diagonal is None else host_copy(off_diagonal)}

    def restore_solution(self, state):
        """Write a solution_state back (in place where arrays exist; the system is not reassembled: a snapshot read only
        renders); a state of another solve shows its kept gradient (cell_gradients left out) or refuses eps_sensitivity."""
        xp = self.xp
        self._pending_state_system = None   # solution_state of the live solve refreshed it before this restore
        solution = state['solution']
        if solution is None:
            self.solution = None
            self._face_fields = None
            self._field_re.fill(DTYPE(0.0))
            self._field_im.fill(DTYPE(0.0))
        else:
            if self.solution is None:
                self.solution = xp.empty(solution.shape, dtype=solution.dtype)
            write_host_into(self.solution, solution)
            self._face_fields = tuple(xp.asarray(values) for values in state['face_fields'])
            xp.copyto(self._field_re, self.solution.real)
            xp.copyto(self._field_im, self.solution.imag)
        write_host_into(self._q_abs, state['q_abs'])
        self.solved_omega = state['solved_omega']
        self.selected_resonance = state['selected_resonance']
        kept = state['sensitivity']
        if state['n_solves'] == self.n_solves:
            self._restored_sensitivity = None   # the live solve: eps_sensitivity() computes or reuses its own cache
        elif kept is None:
            self._restored_sensitivity = _NOT_KEPT
        else:
            self._restored_sensitivity = EpsSensitivity(
                kept['objective'], kept['omega'], {}, xp.asarray(kept['density']),
                None if kept['off_diagonal_density'] is None else xp.asarray(kept['off_diagonal_density']))
        if len(state['design']) != len(self.design_regions):
            raise RuntimeError(f"FDFDPhysics restore_solution: {len(state['design'])} design regions in the state, "
                               f'{len(self.design_regions)} in the solver (a state of another build?)')
        for region, (density, beta) in zip(self.design_regions, state['design']):
            region.density = density.copy()
            region.map.projection_beta = beta
        if 'materials' in state:
            restore_material_solution(self, state['materials'])
            self._restore_coupled_eps_xy(state['coupled_eps_xy'])

    # --- tuning to the resonance of a design (resonance_tuning.py; solver_hooks.ResonanceTunedSolver) ---

    def retune_window(self, half_range, omega=None) -> tuple:
        """(lowest, nominal, highest) omega of the wavelength setting (or of `omega`) -+ half_range [m]."""
        if omega is not None:
            return omega_window(2.0 * math.pi * C0 / omega, half_range)
        if self._nominal_omega is None:
            self._nominal_omega = self.omega   # tuned solves move omega
        return omega_window(2.0 * math.pi * C0 / self._nominal_omega, half_range)

    def solve_at_resonance(self, window, previous=None):
        """Solve where the objectives' J peaks within the omega window -> ResonancePeak (previous: that of the design
        before); the monitors keep this solve only. Without a weighted objective: the nominal omega."""
        if not has_objective(self):
            self.solve_harmonic(window[1])
            return ResonancePeak(window[1], window[-1] - window[0], 1)
        tried = set(self._tuned_omegas)

        def evaluate(omega):
            tried.add(omega)
            self.solve_harmonic(omega)
            return objective_value(self)
        self._recycle_any_omega = True   # a factor at a nearby omega preconditions as one of a nearby design does
        try:
            peak = solve_at_peak(evaluate, lambda: strongest_resonance(self, window, design_cells(self)), window,
                                 previous)
        finally:
            self._recycle_any_omega = False
            self.forget_solves(tried - {self.omega})
            self._tuned_omegas = {self.omega}
        return peak

    def forget_solves(self, omegas):
        """Drop the monitors' records at these omega."""
        for monitor in self.monitors:
            for omega in omegas:
                forget_record(monitor, omega)

    # --- design regions (design_density.py, optimization study) ---

    def add_design_region(self, mask, eps_min, eps_max, initial_density=0.5, filter_radius=0.0, projection_beta=0.0,
                          projection_eta=0.5, loss=None, extrude_axis=None, materials=None):
        """Density design region on the window cells of a bool (nx, ny) mask of the run backend; writes eps_min + rho_bar
        (eps_max - eps_min) of initial_density into the permittivity arrays (ValueError when it overlaps an earlier
        region); loss = (sigma_e at density 0, at density 1) [S/m] does the same in sigma_e; materials = two
        design_mixture.DesignMaterial in place of the numbers; extrude_axis 'x' | 'y': one density per line of cells
        along it."""
        self._require_cartesian('add_design_region')
        check_backend_array(mask, self._field_re.shape, self.xp.bool_, 'Design region mask', xp=self.xp)
        return self._add_region(DesignRegion(
            self.domain, mask, self.permittivity_arrays, eps_min, eps_max, initial_density, filter_radius,
            projection_beta, projection_eta, objective_unit=self.objective_unit, extrude_axis=extrude_axis,
            mixture=region_mixture(self.permittivity_arrays, eps_min, eps_max, self.omega, loss, materials)))

    def add_shape_region(self, mask, outline, eps_min, eps_max):
        """Design region whose variables are the parameters of a core.shape_map.ShapeOutline on the window cells of a
        mask (as add_design_region): eps_min + s (eps_max - eps_min), s = the exact share of the cell inside it."""
        from ....core.shape_map import ShapeRegion
        self._require_cartesian('add_shape_region')
        check_backend_array(mask, self._field_re.shape, self.xp.bool_, 'Shape region mask', xp=self.xp)
        return self._add_region(ShapeRegion(self.domain, mask, self.permittivity_arrays, outline, eps_min, eps_max,
                                            objective_unit=self.objective_unit))

    def _add_region(self, region):
        """Keep and write a new design region; ValueError when it shares cells with an earlier one."""
        if any(region.overlaps(other) for other in self.design_regions):
            raise ValueError('design regions of one physics must not share cells')
        self.design_regions.append(region)
        self.adopt_design_poles()
        region.write()
        self.materials_changed(region.array_names)
        return region

    def adopt_design_poles(self):
        """Take over the poles of the design regions between two materials on this grid (design_mixture)."""
        if adopt_design_poles(self, self._design_mixtures):
            self._mark_system_dirty()

    def design_density(self):
        """float32 (nx, ny) projected density rho_bar of every design region, 0 elsewhere (fresh array)."""
        return paint_regions(self.design_regions, self._field_re.shape, self.xp)


def _host_sparse(operator):
    """Host scipy copy of a cupyx sparse matrix; a scipy matrix (cpu backend) itself."""
    return operator if isinstance(operator.data, np.ndarray) else operator.get()


def _same_device_pattern(first, second) -> bool:
    """Whether two cupyx CSR matrices have one canonical pattern (cudss_factor.canonical_csr; compared on the device,
    one host sync per comparison)."""
    import cupy as cp
    from ....solvers.cudss_factor import canonical_csr
    first, second = canonical_csr(first), canonical_csr(second)
    return (first.shape == second.shape and first.indices.size == second.indices.size
            and bool(cp.array_equal(first.indptr, second.indptr))
            and bool(cp.array_equal(first.indices, second.indices)))


def _outer_wall_rows(boundary_config, polarization):
    """(axis, outermost index, inner neighbour index, inner face index, WALL_SIGNS sign) per wall / mirror face, x
    faces first (indices along the axis; hi side negative)."""
    rows = []
    for axis, axis_name in ((0, 'x'), (1, 'y')):
        for side, outer, inner, inner_face in (('lo', 0, 1, 0), ('hi', -1, -2, -2)):
            sign = WALL_SIGNS[polarization].get(getattr(boundary_config, f'{axis_name}_{side}'))
            if sign is not None:
                rows.append((axis, outer, inner, inner_face, sign))
    return tuple(rows)


def _check_polar_boundaries(domain, bc):
    """ValueError for faces a polar (r, phi) FDFD cannot take (FDFDPhysics class comment): r is no periodic, mirror or
    x_lo cpml axis, phi no cpml axis, the origin needs 'pmc', periodic / bloch phi faces need joined domain faces."""
    coordinates = domain.coordinates
    if coordinates.line:
        raise ValueError('FDFDPhysics: a 1D line window (symmetry 2.20) has no EM form; use a 2D polar Domain')
    faces = {face: getattr(bc, face) for face in FACES}
    refused = [f'{face} {value.value}' for face, value in faces.items()
               if (face != 'x_hi' and value == BCType.CPML) or (face[0] == 'x' and (
                   value in MIRROR_TYPES or value in (BCType.PERIODIC, BCType.BLOCH)))]
    if refused:
        raise ValueError(f"FDFDPhysics on a polar grid: {', '.join(refused)} is not allowed (cpml only on x_hi = "
                         'the outer circle; an r = const circle is no mirror or period; phi faces take pec / pmc / '
                         'mirrors or periodic / bloch)')
    if coordinates.radius_min == 0.0 and faces['x_lo'] != BCType.PMC:
        raise ValueError(f"FDFDPhysics on a polar grid from the origin (radius_min 0): x_lo must be 'pmc', the "
                         f"placeholder of the origin (zero face length, no wall row), got {faces['x_lo'].value!r}")
    if bc.periodic_y != (coordinates.angle_wrap != 'none'):
        raise ValueError(f"FDFDPhysics on a polar grid: periodic / bloch phi faces (bc y_lo {faces['y_lo'].value}) "
                         f"need a domain whose angle_wrap joins them and the reverse (angle_wrap "
                         f"{coordinates.angle_wrap!r}); the EM phase is bloch_ky = azimuthal order m [1/rad]")
