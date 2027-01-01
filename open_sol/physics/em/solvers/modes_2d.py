"""Cross-section eigenmodes on a Domain (xy = waveguide cross-section, propagation along z): ModePhysics solves the
full-vector modes on the host (cross_section_modes) and exposes one of them; table / dispersion monitors record every
solve."""
import copy
import math
import re
import time
from types import SimpleNamespace

import numpy as np
from ....core.backend import check_backend_array, to_host

from ....core.constants import C0, DTYPE, EPS0, MU0
from ....core.cut_cells import dual_cell_cuts, union_test
from ....core.error_indicators import energy_interpolation_indicator
from ....core.gpu_memory import format_bytes
from ....core.solver_base import PhysicsSolver
from ....core.wavelengths import wavelength_label
from ..boundaries import FACES, MIRROR_TYPES, solver_boundary_config
from ..cross_section_modes import (BEND_MODELS, GROUP_RELATIVE_STEP, LINE_BLOCK_BOTH_PERIODIC_TEXT,
                                   MODE_ARPACK_TOLERANCE_FLOOR, CrossSectionMaterials, bloch_wrap_factors,
                                   centre_fields, line_block_layout,
                                   mode_group_indices, mode_overlap, mode_point_materials, mode_step_betas,
                                   nonreciprocal_shift, prepare_cross_section_modes, reshifted_problem,
                                   size_issue_for, solve_prepared_modes)
from ..fdfd_line_block import WavelengthBatchPlan
from ....solvers.arpack_shift_invert import ArpackShiftInvertSolver
from ....solvers.direct_estimates import runtime_superlu_sized
from ....solvers.host_direct import HOST_DIRECT_FACTORIZATIONS, factor_label
from ....solvers.line_block import LineBlockSolver, RejectedLineBlockSolve, batch_factorizations
from ....solvers.sparse_direct import scipy_available
from ..guided_modes import complete_search, faces_leak_index, is_guided, passive_gain_message
from ..fibre_coupling import FibreCouplingMonitor
from ..harmonic import cell_permeability, cell_permittivity, write_float32
from ..materials import GYRATION_ARRAYS, check_pole, register_em_arrays
from ..mode_dispersion import (RingDispersionMonitor, dispersion_lost_text, dispersion_steps,
                               modes_with_dispersion)
from ..index_sensitivity import IndexSensitivityMonitor, grid_wall_traces
from ..mode_fields import GridModePoints
from ..mode_follow import ModeFollow
from ..mode_perturbation import IndexShiftMonitor
from ..nonlinear_overlap import ShgOverlapMonitor
from ..renderer import ModeRenderer
from ..resonance_budget import guided_mode_budget
from ..roughness_loss import RoughnessLossMonitor
from ..subpixel_smoothing import SubpixelSmoothing
from ..wavelength_rerun import WavelengthRerun
from ..yee_grid import cpml_grading_cell_size, grid_cell_widths
from .fdtd_2d_base import add_pec_cells, record_dispersive_region

MODE_POLARIZATION = 'modes'   # EM_MATERIAL_SCHEMAS key; no in-plane polarisation (placement helpers refuse it)
MODE_PERMITTIVITY_ARRAYS = ('eps_r', 'eps_xx', 'eps_yy')   # eps_r holds eps_zz (as for the E_z types)
# the MaterialGrid arrays the cross-section operator reads (_cross_section_materials: host float32 copies)
MODE_SYSTEM_MATERIALS = (*MODE_PERMITTIVITY_ARRAYS, 'sigma_e', 'mu_r', 'sigma_m')
MODE_PERMITTIVITY_SLOTS = {f'{array}_update': array for array in MODE_PERMITTIVITY_ARRAYS}
MODE_FIELD_NAMES = ('ex', 'ey', 'ez', 'hx', 'hy', 'hz', 'e_intensity', 'h_abs', 'sz')   # ModeRenderer's mode fields
# the mode fields state() serves (couplings, material expressions read them): on the run backend; the other seven are
# only rendered and stay host numpy (the renderer uploads its read window)
DEVICE_MODE_FIELDS = frozenset({'e_intensity', 'sz'})
# beta2 / dispersion_parameter / beta3: the 'dispersion' setting (mode_dispersion; NaN without it); 'selected' last
MODE_TABLE_COLUMNS = ('mode_number', 'n_eff', 'n_eff_imag', 'loss_db_per_cm', 'n_group', 'te_fraction',
                      'effective_area', 'pml_fraction', 'delta_beta', 'beta2', 'dispersion_parameter', 'beta3',
                      'guided', 'selected')
MODE_TABLE_UNITS = ('1', '1', '1', 'dB/cm', '1', '1', 'm^2', '1', '1/m', 's^2/m', 'ps/(nm km)', 's^3/m', '1', '')
FOLLOW_COLUMNS = ('rank', 'followed_share')   # last in the mode table while a mode is followed (mode_follow)
_DB_PER_NEPER = 20.0 / math.log(10.0)   # power loss in dB of a field decaying by e^-1
# factor_kind prefixes of the eigen solver's own MUMPS / PARDISO factor (its description, e.g. 'MUMPS LDL^T')
HOST_DIRECT_KINDS = tuple(dict.fromkeys(factor_label(name) for name in HOST_DIRECT_FACTORIZATIONS))


def bend_reference(reference_x, size_x):
    """x [m] where the bend factor is 1: the bend_reference_x setting, None = size_x / 2 (ModePhysics, validation)."""
    return 0.5 * float(size_x) if reference_x is None else float(reference_x)


def bend_factor_message(x_edges, radius, reference_x):
    """Problem text when the bend scale factor 1 + (x - reference_x) / radius is <= 0 at a grid edge x, else None."""
    if radius == 0.0:
        return None
    edge = float(np.min(x_edges)) if radius > 0.0 else float(np.max(x_edges))
    factor = 1.0 + (edge - reference_x) / radius
    if factor > 0.0:
        return None
    return (f'bend_radius {radius:.4g} m with reference x {reference_x:.4g} m maps the grid edge x = {edge:.4g} m '
            f'(PML included) to a scale factor 1 + (x - x_ref) / R = {factor:.3g} <= 0: the centre of curvature lies '
            f'inside the grid; use |bend_radius| > {abs(edge - reference_x):.4g} m or move the reference')


def _complex_text(value):
    """'2.441780' or '2.441780 - 1.2e-05j' of a complex n_eff."""
    text = f'{value.real:.6f}'
    if value.imag != 0.0:
        text += f" {'-' if value.imag < 0 else '+'} {abs(value.imag):.3g}j"
    return text


def shift_text(info) -> str:
    """'searched from n_eff = 2.211, 1.94, ' of a solve that took several shifts (solve summaries), else ''."""
    shifts = info.get('shifts', ())
    return '' if len(shifts) < 2 else f"searched from n_eff = {', '.join(f'{shift:.4g}' for shift in shifts)}, "


class _ModeStudyMixin(WavelengthRerun):
    """Mode-study members of ModePhysics and FEMModePhysics: the solve_modes / solve_harmonic hooks, the post-solve
    bookkeeping (warnings, counters, selection, monitors, timings), n_eff texts, scalars and the table / dispersion /
    ring-dispersion monitors; a subclass gives _solve_once(omega) -> (modes, solve info, warnings, mode dispersions:
    a mode_dispersion.ModeDispersion per mode or None) and select_mode(number)."""

    def _init_mode_study(self, wavelength, n_modes, mode_index, n_eff_guess, group_index, dispersion_step=None):
        """Mode-study settings and the empty solve record; dispersion_step = relative omega step h of the dispersion
        stencil (None = off; mode_dispersion.dispersion_steps validates it)."""
        self.omega = self.setting_omega = 2.0 * math.pi * C0 / _positive(wavelength, 'wavelength [m]')
        self.n_modes = _positive_int(n_modes, 'n_modes')
        self.mode_index = _positive_int(mode_index, 'mode_index')
        self.n_eff_guess = None if n_eff_guess is None else _positive(n_eff_guess, 'n_eff_guess')
        self.group_index = bool(group_index)
        self.dispersion_step = None if dispersion_step is None else float(dispersion_step)
        if self.dispersion_step is not None:
            dispersion_steps(self.dispersion_step)   # ValueError outside the allowed range
        self.modes = []               # modes of the last solve, descending Re beta^2
        self.mode_dispersions = []    # mode_dispersion.ModeDispersion per mode (None without the dispersion setting)
        self.guided = []              # bool per mode (guided_modes.is_guided)
        self.mode_follow = None       # mode_follow.ModeFollow (follow_mode): keeps the number of one mode
        self._logged_messages = set()
        self._mode_points = None      # (n_solves, mode_fields reader)
        self.delta_betas = []         # beta_forward - beta_backward [rad/m] per mode (gyration_x / _y; 0 without)
        self.selected_mode = None     # 1-based number shown (None: no mode)
        self.solved_omega = None
        self.last_solve_info = None   # solve info of the last solve
        self.host_factor_bytes = None   # SuperLU factor of the last solve (Simulation.memory_report)
        self.last_solve_seconds = None
        self.total_solve_seconds = 0.0
        self.n_solves = 0
        self.n_modes_found = 0        # summed over every solve (work_counters)
        # stationary / time_dependent studies (definition_mode_shift.SOLVED_ONCE_STUDIES; set by the definition): the
        # first step() or coupled index solves the modes once; permittivity_writes counts the later index changes
        self.solves_in_step = False
        self.permittivity_writes = 0

    def set_follow_mode(self, number):
        """Follow mode `number` of the first solve by its field: it keeps that number in every later one (0: off)."""
        self.mode_follow = ModeFollow(_positive_int(number, 'follow_mode')) if number else None

    def follow_modes_in(self, store, key, value_of):
        """Study hook (every build of a study): the followed fields live in `store`, value_of() -> sweep value."""
        if self.mode_follow is not None:
            self.mode_follow.attach(store, key, value_of)

    def _completed(self, solve, n_modes, omega, guess, search_at, boundary_config=None):
        """`solve` with the guided modes that its first shift missed (guided_modes.complete_search; search_at(index, count)
        -> CrossSectionSolve); its info gains 'leak_index' and the messages among its 'warnings'."""
        leak_index = self.leak_index(omega, boundary_config)
        solve, messages = complete_search(solve, n_modes, leak_index, search_at, guess=guess)
        solve.info.update(leak_index=leak_index, warnings=solve.info['warnings'] + messages)
        return solve

    def leak_index(self, omega, boundary_config=None) -> float | None:
        """Effective index at omega [rad/s] below which a mode radiates through a cpml face (guided_modes; the straight
        guide's for a bend), None without a cpml face; boundary_config: of a solve with other mirror faces."""
        return faces_leak_index(self._face_stacks(omega), boundary_config or self.boundary_config, omega)

    def log_once(self, label, message):
        """Append 'label: message' to the run-log warnings unless this message was logged before, also with other numbers
        (one line for the wavelengths of a run; the tables have every value)."""
        kind = re.sub(r'\d[\d.e+-]*', '#', f'{label}: {message}')
        if kind not in self._logged_messages:
            self._logged_messages.add(kind)
            self.runtime_warnings.append(f'{label}: {message}')

    def solve_modes(self) -> int:
        """Solve at the wavelength setting (mode_analysis study hook); the number of modes found."""
        self._solve()
        return len(self.modes)

    def reset_records(self):
        """RerunSolver (reused sweep build): omega back to the wavelength setting (a frequency_domain run left its last
        one) and the per-wavelength records dropped (every monitor's clear(): an accumulating monitor needs one); every
        study hook solves afresh anyway, from the start vector of a new build (last modes as start vectors save nothing
        measurable here and mix a degenerate pair in another way)."""
        self.omega = self.setting_omega
        self.modes, self.mode_dispersions, self.guided = [], [], []
        if self.solves_in_step:
            self.solved_omega = None   # the new run solves its modes
        self._logged_messages.clear()
        for monitor in self.monitors:
            clear = getattr(monitor, 'clear', None)
            if clear is not None:
                clear()

    def step(self, t: float = None, dt: float = None):
        """Stationary / time_dependent studies (solves_in_step): the one solve of the run, then the monitors that follow
        the index; else nothing (the modes are solved by the mode_analysis / frequency_domain hooks)."""
        if not self.solves_in_step:
            return
        self._solve_once_per_run()
        for monitor in self.monitors:
            follow = getattr(monitor, 'follow', None)
            if follow is not None:
                follow(t)

    def _solve_once_per_run(self):
        if self.solved_omega is None:
            self._solve()

    def _index_changes(self):
        """Before a coupling writes a permittivity: the modes of this run are those of the index at its start."""
        if self.solves_in_step:
            self._solve_once_per_run()
        self.permittivity_writes += 1

    def solve_harmonic(self, omega):
        """Solve at `omega` [rad/s] (frequency_domain study hook) and select mode_index."""
        self.omega = float(omega)
        self._solve()

    def n_eff_text(self, number):
        """'n_eff = 2.441780' (complex when lossy) of mode `number` (1-based) of the last solve."""
        return f'n_eff = {_complex_text(complex(self.modes[number - 1].n_eff))}'

    def selection_label(self):
        """'mode 1: n_eff = ... (lambda = 1550 nm)' of the selected mode; None before a solve or without modes."""
        if self.selected_mode is None:
            return None
        return (f'mode {self.selected_mode}: {self.n_eff_text(self.selected_mode)} '
                f'({wavelength_label(2.0 * math.pi * C0 / self.solved_omega)})')

    def scalars(self) -> dict:
        """{'n_eff_k': Re n_eff, 'delta_beta_k': beta_forward - beta_backward [rad/m] of mode k} of the last solve,
        modes found only (E5 scalar outputs)."""
        values = {f'n_eff_{number}': complex(mode.n_eff).real for number, mode in enumerate(self.modes, start=1)}
        values.update({f'delta_beta_{number}': shift for number, shift in enumerate(self.delta_betas, start=1)})
        return values

    def _nonreciprocal_shifts(self, modes):
        """beta_forward - beta_backward per mode [rad/m]: 0 here (ModePhysics computes it from gyration_x / _y)."""
        return [0.0] * len(modes)

    def _solve(self):
        """Solve at self.omega on the current materials (group indices when enabled), select mode_index, record the
        monitors."""
        start = time.perf_counter()
        omega = self.omega
        modes, info, warnings, dispersions = self._solve_once(omega)
        label = wavelength_label(2.0 * math.pi * C0 / omega)
        for warning in warnings:
            self.log_once(label, warning)
        self.solved_omega = omega
        self.n_solves += 1
        if self.mode_follow is not None:
            follow, warning = self.mode_follow.recognise(modes, self.mode_points(), omega)
            modes, dispersions = [modes[index] for index in follow.order], [dispersions[index]
                                                                            for index in follow.order]
            if warning is not None:
                self.runtime_warnings.append(f'{label}: {warning}')
        self.modes = modes
        self.guided = [is_guided(mode, info['leak_index']) for mode in modes]
        self.mode_dispersions = list(dispersions)
        self.delta_betas = self._nonreciprocal_shifts(modes)
        self.last_solve_info = info
        self.host_factor_bytes = info['factor_host_bytes']
        self.n_modes_found += len(modes)
        if self.mode_index > len(modes):
            shown = f'mode {len(modes)} is shown' if modes else 'nothing is shown'
            self.runtime_warnings.append(
                f'{label}: {len(modes)} mode(s) found, fewer than mode_index {self.mode_index}: {shown} (raise '
                f'n_modes, set n_eff_guess near the wanted mode, or widen the domain: modes mostly in the PML are '
                f'dropped)')
        self.select_mode(self.mode_index)
        if self._passive(omega):
            gain = passive_gain_message(modes, [_mode_scalars(mode)[2] for mode in modes], info['leak_index'])
            if gain is not None:
                self.log_once(label, gain)
        for monitor in self.monitors:
            monitor.record(self)
        self.last_solve_seconds = time.perf_counter() - start
        self.total_solve_seconds += self.last_solve_seconds

    def mode_points(self):
        """The mode_fields reader of the last solve's modes (points, weights, complex fields), one per solve."""
        if self.solved_omega is None:
            raise ValueError(f"em_modes '{self.name}' has no mode solve yet")
        if self._mode_points is None or self._mode_points[0] != self.n_solves:
            self._mode_points = (self.n_solves, self._new_mode_points(self.solved_omega))
        return self._mode_points[1]

    def complex_mode_fields(self, number):
        """mode_fields.ModeFields of mode `number` (1-based) of the last solve, on the materials as they are now (the
        permittivity columns; the grid's normal E at interfaces)."""
        points = self.mode_points()
        if not 1 <= int(number) <= len(self.modes):
            raise ValueError(f"em_modes '{self.name}' has no mode {number}: {len(self.modes)} mode(s) were found")
        return points.mode_fields(self.modes[int(number) - 1], number)

    def component_shares(self) -> dict:
        """{component: (peak |Re|, peak modulus) of the shown mode} over the window (real_part_note)."""
        if self.selected_mode is None:
            return {}
        fields = self.mode_points().read(self.modes[self.selected_mode - 1])
        return {name: (float(np.max(np.abs(values.real), initial=0.0)), float(np.max(np.abs(values), initial=0.0)))
                for name, values in fields.items()}

    def mirror_kinds(self) -> dict:
        """{face: 'symmetric' | 'antisymmetric'} of the mirror planes of the solve."""
        return {face: getattr(self.boundary_config, face).value for face in FACES
                if getattr(self.boundary_config, face) in MIRROR_TYPES}

    def _mirrored_config(self, mirrors):
        """The boundary configuration with the mirror faces of `mirrors` {face: kind} set (None: as it is)."""
        if not mirrors or mirrors == self.mirror_kinds():
            return self.boundary_config
        config = copy.copy(self.boundary_config)
        for face, kind in mirrors.items():
            setattr(config, face, kind)
        return config

    def add_shg_overlap(self, d_tensor, mask, pump_mode=1, harmonic_mode=None, n_harmonic_modes=4,
                        harmonic_n_eff_guess=None, ring_crystal='local', d_source=''):
        """SHG coupled-mode overlap of the pump mode with the 2 omega modes per solve (nonlinear_overlap.
        ShgOverlapMonitor) on a device or host bool mask of the chi2 cells (nx, ny) or elements; d_tensor (3, 3, 3) [m/V]
        in model axes, harmonic_mode: a number or None (largest overlap), ring_crystal 'local' | 'fixed'; ValueError with
        a Bloch k != 0 or a fixed ring crystal without a bend."""
        if self.boundary_config.has_bloch_phase:
            raise ValueError('shg_overlap needs Bloch k = 0: the 2 omega modes would need the Bloch wave vector 2 k')
        bent = self.bend is not None and float(self.bend[0]) != 0.0
        if bent and any(face[0] == 'x' for face in self.mirror_kinds()):
            raise ValueError('shg_overlap: a bend has no mirror plane normal to x')
        return self._add_monitor(ShgOverlapMonitor(d_tensor, np.asarray(to_host(mask), dtype=bool), pump_mode,
                                                   harmonic_mode, n_harmonic_modes, harmonic_n_eff_guess, ring_crystal,
                                                   bent=bent, d_source=d_source))

    def add_mode_table(self):
        """Scalar data of every mode of the last solve (mode_table_result)."""
        return self._add_monitor(ModeTableMonitor())

    def add_index_sensitivity(self, mask):
        """First-order sensitivities of every n_eff to the permittivity and the walls of the cells or elements of a
        device or host bool mask (index_sensitivity)."""
        return self._add_monitor(IndexSensitivityMonitor(to_host(mask)))

    def add_mode_dispersion(self, mode_number=1):
        """Scalar data of mode `mode_number` per solved wavelength, followed by overlap (mode_dispersion_result)."""
        return self._add_monitor(ModeDispersionMonitor(mode_number))

    def add_ring_dispersion(self, mode_number=1, ring_radius=None, mu_max=50):
        """Ring integrated dispersion of mode `mode_number` (mode_dispersion.ring_dispersion_result); ValueError
        without the dispersion setting."""
        if self.dispersion_step is None:
            raise ValueError("ring_dispersion needs the em_modes setting 'dispersion'")
        return self._add_monitor(RingDispersionMonitor(mode_number, ring_radius, mu_max))

    def _follow_text(self) -> str:
        return '' if self.mode_follow is None else self.mode_follow.text()

    def add_index_shift(self, mode_number=1):
        """First-order index shift of mode `mode_number` by later permittivity changes
        (mode_perturbation.IndexShiftMonitor)."""
        return self._add_monitor(IndexShiftMonitor(self, mode_number))

    def _stencil_text(self) -> str:
        """' with the dispersion' / ' with the group index' / '' of the solve summary."""
        if self.dispersion_step is not None:
            return ' with the dispersion'
        return ' with the group index' if self.group_index else ''

    def _stencil_dispersions(self, modes, omega, step_betas):
        """(modes with the stencil n_group, ModeDispersion per mode) of the tracked stencil betas."""
        return modes_with_dispersion(modes, omega, self.dispersion_step, step_betas)

    def _add_monitor(self, monitor):
        """Append a monitor; it records the last solve at once when there is one."""
        self.monitors.append(monitor)
        if self.solved_omega is not None:
            monitor.record(self)
        return monitor


class ModePhysics(_ModeStudyMixin, PhysicsSolver):
    """Full-vector cross-section modes at omega: n_modes modes (descending Re beta^2) of the diagonal-anisotropic eps
    and mu, solved by the study hooks solve_modes / solve_harmonic; the selected one feeds the renderer and state."""

    counts_undamped_poles = True   # index couplings: n0 with chi(omega) of the undamped poles (em.index_reference)
    # Attribute set of FDFDPhysics (domain, polarization, boundary_config, sources, monitors, dispersive_regions,
    # pec_cells, finalize_warnings, permittivity_arrays, enable_q_accum, solved_omega, n_solves), so placement,
    # couplings and the Visualizer treat it alike. Every hook call re-solves (materials are read fresh); step solves
    # once, in studies without a hook of its own. Monitors follow record(physics) after every solve.
    # A LineBlockSolver as shifted_solver factors the shift-invert operators instead of host SuperLU: the solve's own
    # operators (omega and, with group_index, omega (1 +- step)) and, in a frequency_domain study
    # (plan_harmonic_frequencies), those of the next planned wavelengths, up to MAX_BATCH_WAVELENGTHS operators per
    # factorize_operators batch; the assembled problems are kept with the batch (_material_serial guards it) and a
    # rejected solve redoes that eigen-solve on SuperLU (run-log warning). Detached solves (shg_overlap, bend_overlap)
    # take the eigen solver's own factor (SuperLU, or cuDSS LU with factorization cudss: no host size rule then).

    name = 'modes'

    def __init__(self, domain, boundary_config=None, wavelength=1.55e-6, n_modes=4, mode_index=1, n_eff_guess=None,
                 bend_radius=0.0, bend_reference_x=None, group_index=False, eigen_solver=None, bend_model='exact',
                 shifted_solver=None, dispersion_step=None):
        self.domain = domain
        # the build's 'eigen' solver (ctx.solvers), else a private one whose counters work_counters reports
        self._owns_eigen_solver = eigen_solver is None
        self.eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
        # the build's 'shifted' role: a LineBlockSolver factors the shift-invert operators, anything else = SuperLU
        self.shifted_solver = shifted_solver
        self._line_block = shifted_solver if isinstance(shifted_solver, LineBlockSolver) else None
        self._batch_plan = WavelengthBatchPlan()   # the frequency_domain study's plan (fdfd_line_block)
        # bumped by every change of the solved system (inject_source, materials_changed, add_pec_region, add_dispersive,
        # set_subpixel_smoothing; a new one bumps it too): a kept line-block batch of an older serial is stale
        self._material_serial = 0
        self._batch = {}              # omega -> line_block.LineBlockFactorization of the kept batch
        self._batch_problems = {}     # omega -> its unsolved cross_section_modes.CrossSectionProblem
        self._batch_serial = None
        self.last_batch_size = None   # operators of the last line-block batch
        self.n_line_block_fallbacks = 0   # eigen-solves the line-block factor rejected (redone on SuperLU)
        self.polarization = MODE_POLARIZATION
        bc = solver_boundary_config(domain, boundary_config, 'ModePhysics')
        self.boundary_config = bc   # Bloch k: phased operator wrap entries (cross_section_modes header)
        self._init_mode_study(wavelength, n_modes, mode_index, n_eff_guess, group_index, dispersion_step)
        bend_radius = float(bend_radius)
        x_edges = domain.cell_edges()[0]
        reference_x = bend_reference(bend_reference_x, domain.size_x)
        message = bend_factor_message(x_edges, bend_radius, reference_x)
        if message is not None:
            raise ValueError(f'ModePhysics: {message}')
        if bend_model not in BEND_MODELS:
            raise ValueError(f"ModePhysics bend_model must be one of {', '.join(BEND_MODELS)}, got {bend_model!r}")
        self._bend = None if bend_radius == 0.0 else (bend_radius, reference_x, x_edges, bend_model)
        self._cell_widths = grid_cell_widths(domain.grid)
        self._pml_dx = cpml_grading_cell_size(domain)
        self.wrap_factors = bloch_wrap_factors(self._cell_widths, bc)   # (1, 1) unless Bloch k != 0

        # eps_xx / eps_yy new to the MaterialGrid start from eps_r (an E_z physics or script registered it).
        register_em_arrays(domain.materials, MODE_POLARIZATION)

        self.sources = []   # none (placement / Visualizer protocol)
        self.monitors = []  # ModeTableMonitor / ModeDispersionMonitor
        self.dispersive_regions = []
        self.pec_cells = None
        self.finalize_warnings = []
        self.runtime_warnings = []    # append-only (fewer modes than mode_index); the studies log new entries
        self.enable_q_accum = False   # loss-protocol flag only: em_modes has no absorbed power
        self.subpixel_smoothing = None   # SubpixelSmoothing ('modes') of the model-wide switch (set_subpixel_smoothing)
        # Conformal PEC (solver_defaults.conformal_boundaries): the builder's geometry locator, the union mask and
        # outline tests of add_conformal_pec_region, their dual-cell cuts (host, built at the first solve)
        self.conformal_locator = None
        self._conformal_mask = None
        self._conformal_tests = []
        self._pec_cuts = None
        # Quantum features (model.definition_quantum records) and the ring-form loss budget (resonance_budget.
        # guided_mode_budget, from the modes of the last solve): request_loss_budget sets the external rate
        self.quantum_features = []
        self.loss_budget_request = None
        self._budget_points = None

        self._centre_phasors = (None, {})   # (key, complex centre fields of the shown mode): centre_phasor
        shape = (domain.grid.nx, domain.grid.ny)
        # float32 full-grid fields of the selected mode at the cell centres, rewritten in place (zeros before a
        # solve): DEVICE_MODE_FIELDS on the run backend (domain.xp), the rest host numpy
        self.mode_fields = {name: (domain.xp if name in DEVICE_MODE_FIELDS else np).zeros(shape, dtype=DTYPE)
                            for name in MODE_FIELD_NAMES}

    @property
    def permittivity_arrays(self) -> tuple:
        """MaterialGrid permittivity arrays the solve reads: eps_r (= eps_zz), eps_xx, eps_yy."""
        return MODE_PERMITTIVITY_ARRAYS

    # --- PhysicsSolver contract ---

    def prepare(self, domain):
        return

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        """Float32 full-grid e_intensity [V^2/m^2] and sz [W/m^2] of the selected mode, the permittivity arrays,
        sigma_e and 'q_accum': None (loss-protocol key, never a field)."""
        materials = self.domain.materials
        state = {'e_intensity': self.mode_fields['e_intensity'], 'sz': self.mode_fields['sz']}
        for name in MODE_PERMITTIVITY_ARRAYS:
            state[name] = getattr(materials, name)
        state['sigma_e'] = materials.sigma_e
        state['q_accum'] = None
        return state

    def inject_source(self, name: str, array):
        """Copy a coupling's array into the permittivity array of slot `name` (eps_r_update = eps_zz, eps_xx_update,
        eps_yy_update); the next solve reads it."""
        if name not in MODE_PERMITTIVITY_SLOTS:
            raise ValueError(f"ModePhysics accepts sources {', '.join(MODE_PERMITTIVITY_SLOTS)}; got '{name}'")
        self._index_changes()
        xp = self.domain.xp
        xp.copyto(getattr(self.domain.materials, MODE_PERMITTIVITY_SLOTS[name]), xp.asarray(array, dtype=DTYPE))
        self._material_serial += 1

    @property
    def _superlu_sized(self) -> bool:
        """The host SuperLU size rule holds for the eigen solver's factor (not cuDSS, MUMPS or PARDISO)."""
        return runtime_superlu_sized(self.eigen_solver, 2 * self.domain.grid.nx * self.domain.grid.ny, symmetric=False)

    def finalize(self) -> None:
        """ValueError without scipy, for a grid over the size limit of host SuperLU or two periodic
        axes (line_block); finalize_warnings = its size warning."""
        self.finalize_warnings = []
        if not scipy_available():
            raise ValueError('em_modes needs scipy (host sparse eigensolver), which is not installed: pip install scipy')
        bc = self.boundary_config
        if self._line_block is not None:
            if bc.periodic_x and bc.periodic_y:
                raise ValueError(f'ModePhysics: {LINE_BLOCK_BOTH_PERIODIC_TEXT}')
            return
        if not self._superlu_sized:
            return
        issue = size_issue_for(self.domain.grid.nx, self.domain.grid.ny)
        if issue is not None:
            if issue[0] == 'error':
                raise ValueError(issue[1])
            self.finalize_warnings.append(issue[1])

    def materials_changed(self, names) -> None:
        self.permittivity_writes += 1
        self._material_serial += 1   # every solve reads the MaterialGrid afresh; a kept line-block batch is stale

    def renderer(self):
        return ModeRenderer(self)

    def set_subpixel_smoothing(self, geometry):
        """Average the current eps on the interface geometry (igor 1.5, model.subpixel_geometry) in every solve and in
        point_materials (E_x / E_y faces anisotropic, E_z cells arithmetic); None switches it off."""
        self.subpixel_smoothing = None if geometry is None else SubpixelSmoothing(
            geometry, MODE_POLARIZATION, self.dispersive_regions)
        self._material_serial += 1

    def set_conformal_boundaries(self, locator):
        """solver_defaults.conformal_boundaries: pec_domain features call add_conformal_pec_region with
        locator.inside(entities) (model.boundary_locator, duck-typed); None = staircased."""
        self.conformal_locator = locator

    def add_conformal_pec_region(self, mask, inside):
        """PEC on a run-backend bool (nx, ny) cell mask whose drawn outline is inside(x, y) (host): every solve then uses
        the conformal Faraday operators of cross_section_modes (core.cut_cells.dual_cell_cuts of the union)."""
        self.add_pec_region(mask)
        self._conformal_mask = add_pec_cells(self._conformal_mask, mask)
        self._conformal_tests.append(inside)
        self._pec_cuts = None

    def _dual_cuts(self):
        """(link_x, link_y, area) of the conformal PEC regions on the full grid (cached), None without any."""
        if not self._conformal_tests:
            return None
        if self._pec_cuts is None:
            x_centres, y_centres = self.domain.cell_centers()
            self._pec_cuts = dual_cell_cuts(x_centres, y_centres, to_host(self._conformal_mask),
                                            union_test(self._conformal_tests))
        return self._pec_cuts

    # --- study hooks ---

    def plan_harmonic_frequencies(self, omegas):
        """frequency_domain study hook: the omegas [rad/s] solve_harmonic follows, in order; a line_block shifted solver
        then batches the shift-invert operators of the next wavelengths too; () ends the plan."""
        if not self._batch_plan.plan(omegas, self._material_serial):
            self._release_batch()

    def select_mode(self, number):
        """Show mode `number` (1-based, clamped to the modes found) in mode_fields / state; zeros without modes."""
        if not self.modes:
            self.selected_mode = None
            for values in self.mode_fields.values():
                values.fill(0)
            return
        number = min(max(int(number), 1), len(self.modes))
        bc = self.boundary_config
        centres = centre_fields(self.modes[number - 1], bool(bc.periodic_x), bool(bc.periodic_y), self.wrap_factors)
        host_fields = {name: centres[name].real for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz')}
        host_fields['e_intensity'] = sum(np.abs(centres[name]) ** 2 for name in ('ex', 'ey', 'ez'))
        host_fields['h_abs'] = np.sqrt(sum(np.abs(centres[name]) ** 2 for name in ('hx', 'hy', 'hz')))
        host_fields['sz'] = 0.5 * np.real(centres['ex'] * np.conj(centres['hy'])
                                          - centres['ey'] * np.conj(centres['hx']))
        for name, values in host_fields.items():
            write_float32(self.mode_fields[name], values)
        self.selected_mode = number

    def centre_phasor(self, component):
        """Complex full-grid component ('ex' .. 'hz') of the shown mode at the cell centres (plain face means, as the
        real parts of mode_fields); None without one."""
        if self.selected_mode is None:
            return None
        key = (self.n_solves, self.selected_mode)
        if self._centre_phasors[0] != key:
            bc = self.boundary_config
            self._centre_phasors = (key, centre_fields(self.modes[self.selected_mode - 1], bool(bc.periodic_x),
                                                       bool(bc.periodic_y), self.wrap_factors))
        return self._centre_phasors[1][component]

    def _nonreciprocal_shifts(self, modes):
        """beta_forward - beta_backward [rad/m] per mode, first order in the material gyration_x / gyration_y
        (cross_section_modes.nonreciprocal_shift); zeros when no material sets them."""
        materials = self.domain.materials
        gyration = {name: np.asarray(to_host(getattr(materials, name)), dtype=np.float64)
                    for name in GYRATION_ARRAYS[MODE_POLARIZATION] if name in materials.property_names()}
        gyration = {name: values for name, values in gyration.items() if np.any(values != 0.0)}
        if not gyration or not modes:
            return [0.0] * len(modes)
        if self._bend is not None:   # validation refuses it: the perturbation integral has no bend metric
            self.runtime_warnings.append('gyration_x / gyration_y with a bend: delta_beta is not computed (NaN)')
            return [math.nan] * len(modes)
        point_materials = self.point_materials(self.omega)   # the eps of the solve (_solve: before solved_omega)
        return [nonreciprocal_shift(mode, point_materials, gyration.get('gyration_x'), gyration.get('gyration_y'),
                                    self.wrap_factors) for mode in modes]

    def request_loss_budget(self, external_linewidth=0.0, **unused):
        """Enable loss_budget(number) with the external (bus) coupling external_linewidth = kappa_ex / (2 pi) [Hz]
        (0 = none; several requests must agree); ValueError for ports or region labels (a cross-section has neither)."""
        if any(value for value in unused.values()):
            raise ValueError(f"em_modes loss budget: {', '.join(sorted(unused))} not supported (ring form: absorption "
                             'and bend radiation from the cross-section, the external rate from external_linewidth)')
        external = float(external_linewidth)
        if not (math.isfinite(external) and external >= 0.0):
            raise ValueError(f'em_modes loss budget: external_linewidth {external_linewidth!r} Hz must be >= 0')
        earlier = 0.0 if self.loss_budget_request is None else self.loss_budget_request['external_linewidth']
        if earlier and external and earlier != external:
            raise ValueError(f'em_modes loss budget: external_linewidth {external:g} Hz differs from {earlier:g} Hz of '
                             'an earlier request')
        self.loss_budget_request = {'external_linewidth': external or earlier}
        self._budget_points = None   # (n_solves, ModePointMaterials) of loss_budget

    def loss_budget(self, number):
        """solver_hooks.LossBudgetSolver, ring form (resonance_budget.guided_mode_budget): the budget dict of mode
        `number` (1-based) of the last solve, with the point materials of its omega (the current materials: call it
        before they change); ValueError before a solve, without a requested budget, for a mode not found, without the
        group index or for an evanescent mode."""
        if self.loss_budget_request is None:
            raise ValueError(f"em_modes '{self.name}': no loss budget was requested (add a loss_budget feature)")
        if self.solved_omega is None:
            raise ValueError(f"not solved yet: em_modes '{self.name}' loss budget needs a mode solve")
        if not 1 <= int(number) <= len(self.modes):
            raise ValueError(f'loss budget: mode {number} not found ({len(self.modes)} mode(s) solved)')
        external = 2.0 * math.pi * self.loss_budget_request['external_linewidth']
        if self._budget_points is None or self._budget_points[0] != self.n_solves:   # one per solve, every mode
            self._budget_points = (self.n_solves, self.point_materials())
        return guided_mode_budget(self.modes[int(number) - 1], self._budget_points[1], int(number), external)

    @property
    def bend(self):
        """The cross_section_modes bend tuple (radius, reference_x, full-grid x edges, model) its solves use; None
        straight."""
        return self._bend

    def point_materials(self, omega=None):
        """cross_section_modes.ModePointMaterials of the current MaterialGrid at omega [rad/s], default the last solve's
        (the eps its modes saw while the materials are unchanged); ValueError without either."""
        omega = self.solved_omega if omega is None else float(omega)
        if omega is None:
            raise ValueError(f"em_modes '{self.name}' has no mode solve yet")
        return mode_point_materials(self._cell_widths, self.boundary_config, self._pml_dx,
                                    self._cross_section_materials(omega), self._bend, omega=omega)

    def error_indicator(self):
        """S7.7 hook: energy-weighted interpolation eta^2 parts (2, *window) of the selected mode (after a
        study the mode_index one): E components x eps0 |eps_ii|, H x mu0 (core.error_indicators)."""
        if self.selected_mode is None:
            raise ValueError(f"em_modes '{self.name}' has no solved mode")
        bc = self.boundary_config
        centres = centre_fields(self.modes[self.selected_mode - 1], bool(bc.periodic_x), bool(bc.periodic_y),
                                self.wrap_factors)
        window = tuple(self.domain.physical_window())
        widths = [np.asarray(axis_widths, dtype=np.float64)[axis_window]
                  for axis_widths, axis_window in zip(self.domain.cell_widths(), window)]
        materials = self.domain.materials
        components = [(np.asarray(centres[component])[window],
                       EPS0 * np.abs(np.asarray(to_host(getattr(materials, array)[window]), dtype=np.float64)))
                      for component, array in (('ex', 'eps_xx'), ('ey', 'eps_yy'), ('ez', 'eps_r'))]
        components += [(np.asarray(centres[component])[window], MU0) for component in ('hx', 'hy', 'hz')]
        return energy_interpolation_indicator(components, widths)

    def solve_summary(self):
        """One line on the last solve for the study log (modes found, unknowns, wall times, factor size); None before."""
        if self.last_solve_seconds is None:
            return None
        info = self.last_solve_info
        kind = info.get('factor_kind', 'SuperLU')
        if kind == 'SuperLU':
            factor = (f'SuperLU factorisation {info["factor_seconds"]:.3g} s, L + U factors '
                      f'{format_bytes(info["factor_host_bytes"])} of host memory')
        elif kind.startswith('cuDSS'):   # the eigen solver's factorization cudss
            factor = f'{kind} factorisation on the GPU {info["factor_seconds"]:.3g} s'
        elif kind.startswith(HOST_DIRECT_KINDS):   # the eigen solver's factorization mumps / pardiso
            factor = (f'{kind} factorisation {info["factor_seconds"]:.3g} s, factor '
                      f'{format_bytes(info["factor_host_bytes"])} of host memory')
        else:
            batch = '' if self.last_batch_size is None else f', one batch of {self.last_batch_size} operators'
            factor = f'{info["factor_kind"]} factor of the shifted solver ({self._line_block.precision}{batch})'
        return (f'{len(self.modes)} of {self.n_modes} modes at '
                f'{wavelength_label(2.0 * math.pi * C0 / self.solved_omega)}: {info["n_unknowns"]:,} unknowns, '
                f'solve {self.last_solve_seconds:.3g} s{self._stencil_text()} '
                f'({factor}; eigs {info["eigen_seconds"]:.3g} s, '
                f'{info["operator_applications"]} operator applications, {info["eigenvalues_converged"]} of '
                f'{info["eigenvalues_requested"]} eigenvalues to full accuracy, '
                f'{shift_text(info)}{info["pml_modes_dropped"]} PML modes dropped){self._follow_text()}')

    def work_counters(self):
        """Work of every solve so far (summary 'solvers' physics counters; the eigen role's ARPACK counts, group-index
        solves included, are its own record, or added here for a private solver); solve_seconds is host wall time."""
        counters = {'solves': self.n_solves, 'modes_found': self.n_modes_found,
                    'solve_seconds': self.total_solve_seconds}
        if self._line_block is not None:
            counters['line_block_fallbacks'] = self.n_line_block_fallbacks
        if self._owns_eigen_solver:
            counters.update(self.eigen_solver.work_counters())
        return counters

    def _solve_once(self, omega):
        """(modes, solve info, new warnings, mode dispersions) of one solve at omega (group indices or the dispersion
        stencil when enabled; a line-block batch whose operators are all solved is released). The main solve starts
        from the last solve's modes (E5: frequency scans, re-solves; a random share guards missed modes) at
        MODE_ARPACK_TOLERANCE_FLOOR (E3); the tracked solves (group index: omega (1 +- GROUP_RELATIVE_STEP);
        dispersion: omega (1 + s h), mode_dispersion.DISPERSION_STEP_MULTIPLES) start from this solve's modes at machine
        precision (PML floor on CPML), targeted at them unless a line-block batch holds their operators
        (mode_step_betas; its cost rule reads this solve's applications)."""
        solve = self._solve_at(omega, self.n_modes, start_vector=self.modes or None,
                               tolerance_floor=MODE_ARPACK_TOLERANCE_FLOOR, warm_guard=True)
        solve = self._completed(solve, self.n_modes, omega, self.n_eff_guess,
                                self._search_at(omega, self._bend, MODE_ARPACK_TOLERANCE_FLOOR))
        modes = list(solve.modes)
        dispersions = [None] * len(modes)
        warnings = [warning for warning in solve.info['warnings'] if warning not in self.finalize_warnings]
        tracking = dict(n_eff_guess=self.n_eff_guess, bend=self._bend, n_modes=self.n_modes,
                        eigen_solver=self.eigen_solver, solve_at=self._solve_at,
                        prepare_at=lambda shifted_omega: self._prepared(shifted_omega, self.n_eff_guess, self._bend,
                                                                        check_size=self._superlu_sized),
                        targeted=self._line_block is None, main_applications=solve.info['operator_applications'])
        if self.dispersion_step is not None and modes:
            step_betas, step_info = mode_step_betas(
                self._cell_widths, self.boundary_config, self._pml_dx, self._cross_section_materials, omega, modes,
                dispersion_steps(self.dispersion_step), lost_text=dispersion_lost_text(), **tracking)
            modes, dispersions = self._stencil_dispersions(modes, omega, step_betas)
            warnings.extend(step_info['warnings'])
        elif self.group_index and modes:
            modes, group_info = mode_group_indices(
                self._cell_widths, self.boundary_config, self._pml_dx, self._cross_section_materials, omega, modes,
                relative_step=GROUP_RELATIVE_STEP, **tracking)
            warnings.extend(group_info['warnings'])
        if self._line_block is not None and not self._batch_problems:
            self._release_batch()   # every operator of the batch solved
        return modes, solve.info, warnings, dispersions

    def _solve_at(self, omega, n_modes, start_vector=None, n_required=None, n_extra=0, tolerance_floor=0.0,
                  warm_guard=False):
        """CrossSectionSolve at omega of the current materials: the eigen solver's factor (host SuperLU, cuDSS, MUMPS /
        PARDISO), or the line-block batch entry of omega (a rejected solve: SuperLU on the same problem, run-log
        warning); n_required / n_extra / tolerance_floor / warm_guard as solve_prepared_modes (mode_group_indices'
        full searches pass the first two)."""
        options = {'start_vector': start_vector, 'eigen_solver': self.eigen_solver, 'tolerance_floor': tolerance_floor,
                   'warm_guard': warm_guard, 'n_required': n_required, 'n_extra': n_extra}
        if self._line_block is None:
            problem = self._prepared(omega, self.n_eff_guess, self._bend, check_size=self._superlu_sized)
            return solve_prepared_modes(problem, n_modes, **options)
        problem, factorization = self._batched_problem(omega)
        try:
            return solve_prepared_modes(problem, n_modes, factorization=factorization, **options)
        except RejectedLineBlockSolve as exc:
            rejection = str(exc)
        # after the except: the search's basis is freed first, with the last problem of the batch its inverses too
        self.n_line_block_fallbacks += 1
        self.runtime_warnings.append(f'{wavelength_label(2.0 * math.pi * C0 / omega)}: {rejection}; shift-invert by '
                                     f'the eigen solver\'s {self.eigen_solver.factorization} factor instead')
        if not self._batch_problems:
            self._release_batch()
        return solve_prepared_modes(problem, n_modes, **options)

    def _problem_omegas(self, omega):
        """Omegas of the shift-invert operators one solve at omega needs: omega, then the dispersion stencil omega (1 +
        s h) or, with the group index, omega (1 +- step) (mode_step_betas order; line-block batches only, whose tracked
        steps are full searches)."""
        if self.dispersion_step is not None:
            return [omega] + [omega * (1.0 + step) for step in dispersion_steps(self.dispersion_step)]
        if not self.group_index:
            return [omega]
        return [omega, omega * (1.0 + GROUP_RELATIVE_STEP), omega * (1.0 - GROUP_RELATIVE_STEP)]

    def _problem_sequence(self):
        """Operator omegas in solve order from the current solve on: its own, then those of the later planned
        wavelengths (a plan of the current material state that contains self.omega)."""
        centre = self.omega
        wavelengths = self._batch_plan.upcoming(centre, self._material_serial) or [centre]
        return list(dict.fromkeys(omega for wavelength in wavelengths for omega in self._problem_omegas(wavelength)))

    def _prepared(self, omega, n_eff_guess, bend, check_size=False, boundary_config=None):
        """cross_section_modes.CrossSectionProblem at omega of the current materials (check_size: the host SuperLU size
        rule)."""
        return prepare_cross_section_modes(self._cell_widths, boundary_config or self.boundary_config, self._pml_dx,
                                           self._cross_section_materials(omega), omega, n_eff_guess=n_eff_guess,
                                           bend=bend, check_size=check_size)

    def _batched_problem(self, omega):
        """(CrossSectionProblem, LineBlockFactorization) of omega, taken out of the kept batch; a new batch of the next
        operators of _problem_sequence (at most MAX_BATCH_WAVELENGTHS, what line_block.MEMORY_FRACTION of the free
        memory holds, one layout) when the batch lacks it or is stale."""
        entry = next(iter(self._batch.values()), None)
        if self._batch_plan.stale(entry, self._batch_serial == self._material_serial, self._line_block, self):
            self._release_batch()
        if omega not in self._batch_problems:
            self._release_batch()   # before sizing the next batch: its inverses count as used memory
            sequence = self._problem_sequence()
            upcoming = sequence[sequence.index(omega):] if omega in sequence else [omega]
            first = self._prepared(omega, self.n_eff_guess, self._bend)
            layout = line_block_layout(first)
            n_batch = self._batch_plan.batch_count(len(upcoming), self._line_block, layout, first.operator.nnz)
            problems = [first]
            for other in upcoming[1:n_batch]:
                problem = self._prepared(other, self.n_eff_guess, self._bend)
                if not np.array_equal(problem.active_index, first.active_index):
                    break
                problems.append(problem)
            labels = [f'{self._line_block.label()} ({wavelength_label(2.0 * math.pi * C0 / problem.omega)})'
                      for problem in problems]
            entries = batch_factorizations(self._line_block, [problem.operator for problem in problems], layout,
                                           labels, owner=self)
            self._batch = {problem.omega: entry for problem, entry in zip(problems, entries)}
            self._batch_problems = {problem.omega: problem for problem in problems}
            self._batch_serial = self._material_serial
            self.last_batch_size = len(problems)
        return self._batch_problems.pop(omega), self._batch[omega]

    def _release_batch(self):
        """Drop the kept line-block batch (device inverses, operator caches) and its unsolved problems."""
        for entry in self._batch.values():
            entry.release()   # one shared LineBlockFactor: the first call frees it
            break
        self._batch = {}
        self._batch_problems = {}
        self._batch_serial = None

    def _cross_section_materials(self, omega, smoothed=True):
        """CrossSectionMaterials at omega: host complex128 eps_xx / eps_yy / eps_zz (sigma_e, poles) and mu (sigma_m)
        of every cell, host bool PEC cells, the subpixel-smoothing deltas at omega when enabled, the
        conformal PEC cuts when any (smoothed False: the plain cells, without both). Computed on the host from
        float32 copies of the six material arrays and the pole masks: no complex128 device temporaries (detached solves and point_materials ran them beside a kept line-block
        batch, which is sized to the free memory) and 24 instead of 64 B per cell moved."""
        materials = self.domain.materials
        cells = SimpleNamespace(**{name: to_host(getattr(materials, name)) for name in MODE_SYSTEM_MATERIALS})
        regions = [(pole, box, None if mask is None else to_host(mask)) for pole, box, mask in self.dispersive_regions]
        eps = {name: cell_permittivity(cells, name, regions, omega, xp=np) for name in MODE_PERMITTIVITY_ARRAYS}
        pec = (np.zeros((self.domain.grid.nx, self.domain.grid.ny), dtype=bool) if self.pec_cells is None
               else to_host(self.pec_cells).copy())
        smoothing = self.subpixel_smoothing if smoothed else None
        deltas = None if smoothing is None else smoothing.point_deltas(materials, omega)
        return CrossSectionMaterials(eps_xx=eps['eps_xx'], eps_yy=eps['eps_yy'], eps_zz=eps['eps_r'],
                                     mu=cell_permeability(cells, omega, xp=np), pec=pec,
                                     eps_point_deltas=deltas, pec_cuts=self._dual_cuts() if smoothed else None)

    def solve_detached(self, omega, n_modes, n_eff_guess=None, straight=False, mirrors=None):
        """CrossSectionSolve at omega of the current materials (same grid, walls, bend unless straight, eigen solver;
        mirrors: {face: kind} of its mirror faces, None as they are; the guided modes complete: _completed), leaving
        modes, selection and monitors untouched (the 2 omega modes of shg_overlap, the straight guide of bend_overlap)."""
        omega, bend = float(omega), None if straight else self._bend
        config = self._mirrored_config(mirrors)
        problem = self._prepared(omega, n_eff_guess, bend, check_size=self._superlu_sized, boundary_config=config)
        solve = solve_prepared_modes(problem, int(n_modes), eigen_solver=self.eigen_solver)
        return self._completed(solve, int(n_modes), omega, n_eff_guess,
                               self._search_at(omega, bend, 0.0, config), config)

    def wall_traces(self, mask):
        """mode -> index_sensitivity.WallTrace on the walls of a host bool (nx, ny) cell mask."""
        return grid_wall_traces(self, mask)

    def _new_mode_points(self, omega):
        return GridModePoints(self.point_materials, omega, self.domain.cell_centers(), self.domain.physical_window(),
                              self.wrap_factors)

    def _search_at(self, omega, bend, tolerance_floor, boundary_config=None):
        """search_at(index, count) of guided_modes.complete_search: one assembly, made at the first call."""
        prepared = []

        def search(n_eff_guess, count):
            if not prepared:
                prepared.append(self._prepared(omega, n_eff_guess, bend, boundary_config=boundary_config))
            return solve_prepared_modes(reshifted_problem(prepared[0], n_eff_guess), count,
                                        eigen_solver=self.eigen_solver, tolerance_floor=tolerance_floor)
        return search

    def _face_stacks(self, omega):
        """stacks(face) of guided_modes.faces_leak_index: the window cells along each face, conductors included."""
        materials = self._cross_section_materials(omega, smoothed=False)
        window, widths = self.domain.physical_window(), self._cell_widths

        def stack(face):
            across, along = (0, 1) if face[0] == 'x' else (1, 0)
            index = [window[0], window[1]]
            index[across] = window[across].stop - 1 if face.endswith('hi') else window[across].start
            index = tuple(index)
            eps = (materials.eps_xx, materials.eps_yy)
            return (np.asarray(widths[along])[window[along]], eps[across][index], eps[along][index],
                    materials.eps_zz[index], materials.mu[index], materials.pec[index])
        return stack

    def _passive(self, omega) -> bool:
        """No material amplifies at omega (Im eps, Im mu <= 0 everywhere)."""
        materials = self._cross_section_materials(omega, smoothed=False)
        return all(bool(np.all(values.imag <= 0.0))
                   for values in (materials.eps_xx, materials.eps_yy, materials.eps_zz, materials.mu))

    # --- material helpers ---

    def add_dispersive(self, pole, mask):
        """Record a Drude / Lorentz pole on a run-backend bool cell mask (None = everywhere): its chi(omega) joins every
        solve; the permittivity arrays stay the background."""
        check_pole(pole)
        if mask is not None:
            check_backend_array(mask, self.mode_fields['ex'].shape, np.bool_, 'Pole mask', xp=self.domain.xp)
        record_dispersive_region(self.dispersive_regions, pole, mask)
        self._material_serial += 1

    def add_pec_region(self, mask):
        """Perfect electric conductor on a run-backend bool (nx, ny) cell mask."""
        check_backend_array(mask, self.mode_fields['ex'].shape, np.bool_, 'PEC mask', xp=self.domain.xp)
        self.pec_cells = add_pec_cells(self.pec_cells, mask)
        self._material_serial += 1

    # --- monitors (+ the mode table / dispersion of _ModeStudyMixin) ---

    def add_roughness_loss(self, cell_mask, sigma, correlation_length, autocorrelation='exponential',
                           walls='vertical', cladding_index=None, model_check=None):
        """Interface roughness loss of every mode per solve on the walls of a device or host bool (nx, ny) cell mask
        (roughness_loss.RoughnessLossMonitor); its record raises for mirror faces or a Bloch phase, model_check (None:
        the domain's) decides on a bend."""
        mask = np.asarray(to_host(cell_mask), dtype=bool)
        return self._add_monitor(RoughnessLossMonitor(mask, sigma, correlation_length, autocorrelation, walls,
                                                      cladding_index, model_check))

    def add_fibre_coupling(self, fibre, polarization='x', fibre_x=None, fibre_y=None, scan_range=0.0,
                           scan_points=21):
        """Butt coupling of every mode per solve with a fibre_coupling.FibreMode (FibreCouplingMonitor); its record
        raises for mirror or periodic faces."""
        return self._add_monitor(FibreCouplingMonitor(fibre, polarization, fibre_x, fibre_y, scan_range, scan_points))

    def add_bend_overlap(self, n_straight_modes=4, straight_n_eff_guess=None):
        """Straight-to-bend junction per solve (BendOverlapMonitor); ValueError for a straight guide."""
        if self.bend is None:
            raise ValueError('bend_overlap needs a bent guide (bend_radius != 0): a straight guide matches itself')
        return self._add_monitor(BendOverlapMonitor(n_straight_modes, straight_n_eff_guess))


def _positive(value, what):
    """float(value), ValueError unless finite and > 0."""
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'ModePhysics {what} must be finite and > 0, got {value!r}')
    return value


def _positive_int(value, what):
    """int(value), ValueError unless >= 1."""
    if int(value) != value or int(value) < 1:
        raise ValueError(f'ModePhysics {what} must be an integer >= 1, got {value!r}')
    return int(value)


def _mode_scalars(mode):
    """[Re n_eff, Im n_eff, loss dB/cm, n_group (NaN when not computed), te_fraction, effective_area [m^2],
    pml_fraction] of a CrossSectionMode."""
    n_eff = complex(mode.n_eff)
    n_group = math.nan if mode.n_group is None else complex(mode.n_group).real
    loss_db_per_cm = -_DB_PER_NEPER * complex(mode.beta).imag / 100.0   # Im beta < 0 = loss
    return [n_eff.real, n_eff.imag, loss_db_per_cm, n_group, float(mode.te_fraction), float(mode.effective_area),
            float(mode.pml_fraction)]


def _dispersion_scalars(dispersion):
    """[beta2 s^2/m, D ps/(nm km), beta3 s^3/m] of a mode_dispersion.ModeDispersion; NaN without one."""
    if dispersion is None:
        return [math.nan] * 3
    return [float(dispersion.beta2), float(dispersion.dispersion_parameter), float(dispersion.beta3)]


class ModeTableMonitor:
    """Rows of every mode of the last solve (MODE_TABLE_COLUMNS) and the selected number."""

    def __init__(self):
        self.rows = None
        self.omega = None
        self.follow = None   # mode_follow.ModeFollowRecord of the solve

    def record(self, physics):
        self.omega = physics.solved_omega
        self.follow = None if physics.mode_follow is None else physics.mode_follow.record
        selected = physics.selected_mode
        self.rows = [[number, *_mode_scalars(mode), shift, *_dispersion_scalars(dispersion), float(guided),
                      number == selected]
                     for number, (mode, shift, dispersion, guided) in enumerate(
                         zip(physics.modes, physics.delta_betas, physics.mode_dispersions, physics.guided), start=1)]


class ModeDispersionMonitor:
    """Scalars of one mode per solved omega: mode_number at the first solve with that many modes, then the mode of
    largest |mode_overlap| with the previously followed one."""

    def __init__(self, mode_number=1):
        self.mode_number = _positive_int(mode_number, 'mode_dispersion mode_number')
        self._records = {}     # omega [rad/s] -> _mode_scalars + [delta_beta, overlap with the previously followed one]
        self._followed = None  # CrossSectionMode of the last record

    def clear(self):
        """Drop every record (a rerun of a reused sweep build starts the dispersion afresh)."""
        self._records = {}
        self._followed = None

    def record(self, physics):
        modes = physics.modes
        if self._followed is None:
            index, overlap = (self.mode_number - 1, 1.0) if self.mode_number <= len(modes) else (None, math.nan)
        elif modes:
            overlaps = [mode_overlap(self._followed, mode) for mode in modes]
            index = int(np.argmax(overlaps))
            overlap = overlaps[index]
        else:
            index, overlap = None, math.nan
        if index is None:   # not found (yet): NaN row, keep following the previous mode
            self._records[float(physics.solved_omega)] = [math.nan] * (len(MODE_TABLE_COLUMNS) - 2) + [overlap]
            return
        self._followed = modes[index]
        self._records[float(physics.solved_omega)] = (_mode_scalars(modes[index]) + [physics.delta_betas[index]]
                                                      + _dispersion_scalars(physics.mode_dispersions[index])
                                                      + [float(physics.guided[index]), overlap])

    def recorded(self):
        """(omega float64 in ascending wavelength order, float64 (n, 13) rows); ValueError before the first solve."""
        if not self._records:
            raise ValueError('not solved yet: the mode dispersion has no solve (run a mode_analysis or '
                             'frequency_domain study)')
        omegas = sorted(self._records, reverse=True)
        return (np.array(omegas, dtype=np.float64),
                np.array([self._records[omega] for omega in omegas], dtype=np.float64))


class BendOverlapMonitor:
    """Straight-to-bend junction of the last solve: the straight guide's modes (solve_detached straight, same
    materials) and per bent mode the straight mode of largest mode_overlap (power coupling at the junction plane)."""

    def __init__(self, n_straight_modes=4, straight_n_eff_guess=None):
        self.n_straight_modes = _positive_int(n_straight_modes, 'bend_overlap n_straight_modes')
        self.straight_n_eff_guess = (None if straight_n_eff_guess is None
                                     else _positive(straight_n_eff_guess, 'bend_overlap straight_n_eff_guess'))
        self.rows = None
        self.omega = None
        self.straight_modes = []   # CrossSectionMode of the straight guide at the last solve

    def record(self, physics):
        straight = physics.solve_detached(physics.solved_omega, self.n_straight_modes, self.straight_n_eff_guess,
                                          straight=True).modes
        rows = []
        for number, bent in enumerate(physics.modes, start=1):
            overlaps = [mode_overlap(bent, mode) for mode in straight]
            best = int(np.argmax(overlaps)) if overlaps else None
            overlap = math.nan if best is None else float(overlaps[best])
            same = float(overlaps[number - 1]) if number <= len(overlaps) else math.nan
            loss_db = -10.0 * math.log10(overlap) if overlap > 0.0 else math.nan
            n_eff = complex(bent.n_eff)
            rows.append([number, n_eff.real, n_eff.imag, math.nan if best is None else best + 1,
                         math.nan if best is None else complex(straight[best].n_eff).real, overlap, loss_db, same])
        self.omega, self.rows, self.straight_modes = physics.solved_omega, rows, straight


BEND_OVERLAP_COLUMNS = ('mode_number', 'n_eff', 'n_eff_imag', 'straight_mode', 'n_eff_straight', 'overlap',
                        'junction_loss_db', 'overlap_same_rank')
BEND_OVERLAP_UNITS = ('1', '1', '1', '1', '1', '1', 'dB', '1')


def bend_overlap_result(monitor) -> dict:
    """'table' of a BendOverlapMonitor (BEND_OVERLAP_COLUMNS, one row per bent mode); extras wavelength [m],
    n_straight_found; ValueError before the first solve."""
    if monitor.rows is None:
        raise ValueError('not solved yet: bend_overlap has no solve (run a mode_analysis or frequency_domain study)')
    return {'kind': 'table', 'columns': list(BEND_OVERLAP_COLUMNS), 'units': list(BEND_OVERLAP_UNITS),
            'rows': [list(row) for row in monitor.rows], 'wavelength': float(2.0 * math.pi * C0 / monitor.omega),
            'n_straight_found': len(monitor.straight_modes)}


def mode_table_result(monitor) -> dict:
    """'table' of a ModeTableMonitor (last solve, descending Re beta^2; with follow_mode the followed mode at its number
    and FOLLOW_COLUMNS last); extras wavelength [m], selected_mode, followed_mode; ValueError before the first solve."""
    if monitor.rows is None:
        raise ValueError('not solved yet: the mode table has no solve (run a mode_analysis or frequency_domain study)')
    selected = next((row[0] for row in monitor.rows if row[-1]), None)
    result = {'kind': 'table', 'columns': list(MODE_TABLE_COLUMNS), 'units': list(MODE_TABLE_UNITS),
              'rows': [list(row) for row in monitor.rows], 'wavelength': float(2.0 * math.pi * C0 / monitor.omega),
              'selected_mode': selected}
    if monitor.follow is not None:
        result.update(columns=[*result['columns'], *FOLLOW_COLUMNS], units=[*result['units'], '1', '1'],
                      rows=[[*row, rank, share] for row, rank, share in
                            zip(result['rows'], monitor.follow.ranks, monitor.follow.shares)],
                      followed_mode=monitor.follow.number)
    return result


def mode_dispersion_result(monitor) -> dict:
    """'xy' of a ModeDispersionMonitor vs ascending wavelength [m]: series n_eff (Re), n_eff_imag, loss_db_per_cm,
    n_group, te_fraction, effective_area, pml_fraction, delta_beta, beta2, dispersion_parameter, beta3, guided,
    overlap; extras frequency, wavelength, mode_number."""
    omegas, values = monitor.recorded()
    names = MODE_TABLE_COLUMNS[1:-1] + ('overlap',)
    units = MODE_TABLE_UNITS[1:-1] + ('1',)
    frequency = omegas / (2.0 * math.pi)
    wavelength = C0 / frequency
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Effective index',
            'series': {name: values[:, column] for column, name in enumerate(names)},
            'series_units': dict(zip(names, units)), 'frequency': frequency, 'wavelength': wavelength.copy(),
            'mode_number': monitor.mode_number}
