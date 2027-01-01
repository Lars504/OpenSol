"""Shared members of the host-solved Yee harmonic physics (em_fdfd_bor's BORPhysics, em_fdfd_conical's ConicalPhysics):
HostFDFDBase holds omega, the float32 display fields and state, the permittivity slots, the loss protocol, the
stationary / frequency_domain hooks, labels, counters, poles / PEC masks and the kept driven factor (GMRES recycling
after a material change, cuDSS factors kept for their plan)."""
import math
import time

import numpy as np

from ....core.backend import check_backend_array, host_copy, write_host_into
from ....core.constants import C0, DTYPE
from ....core.gpu_memory import format_bytes
from ....core.memory_estimate import COMPLEX128_CSR_ENTRY_BYTES
from ....core.wavelengths import wavelength_label
from ....solvers.arpack_shift_invert import ArpackShiftInvertSolver
from ....solvers.cudss_factor import (ACCEPT_RESIDUAL, BACKWARD_ERROR_TOLERANCE, CudssAccuracyError,
                                      is_cudss_factor)
from ....solvers.direct_estimates import runtime_size_issue
from ....solvers.host_direct import is_host_direct_factor, limited_blas_threads
from ....solvers.sparse_direct import (CUDSS_BACK_ENDS, SUPERLU_BLAS_THREADS, SYMMETRIC_OPTION_BACK_ENDS,
                                       Factorization, SparseDirectSolver, scipy_available, superlu_elimination_order,
                                       symmetric_permutation)
from ..fdfd_monitors import CentrePhasorProbe
from ..harmonic import write_float32
from ..materials import check_pole, material_solution_state, restore_material_solution
from ..placement import window_cell
from ..wavelength_rerun import WavelengthRerun
from .fdtd_2d_base import add_pec_cells, record_dispersive_region
from .kept_factor import KeptFactor

SUPERLU_TEXT = 'host SuperLU'
# MaterialGrid arrays the assembly reads (a change re-reads the materials)
SYSTEM_MATERIALS = frozenset({'eps_r', 'eps_xx', 'eps_yy', 'sigma_e', 'mu_r', 'sigma_m'})


def fell_back_to_superlu(linear_solver, error, n_unknowns) -> bool:
    """Whether a cuDSS CudssAccuracyError of a deferred check is redone on SuperLU: this miss switched an 'auto'
    runtime (fall_back), or it switched earlier (a factor of a physics sharing the solver, made before the switch)."""
    if linear_solver.fall_back(error, n_unknowns):
        return True
    return linear_solver.auto_fallback is not None and linear_solver.back_end not in CUDSS_BACK_ENDS


def direct_text(factorization):
    """solve_summary text of a 'linear' solver factor: its cuDSS / MUMPS / PARDISO description, else host SuperLU."""
    if is_cudss_factor(factorization) or is_host_direct_factor(factorization):
        return factorization.description
    return SUPERLU_TEXT


# Curl-curl operators K - k0^2 M: eliminating the edges around a grid node leaves the last one the pivot k0^2 M alone (K
# is blind to gradients), ~(k h)^2 of its column. Below sparse_direct's pivot threshold 0.01 (over 60 cells per
# wavelength) SuperLU then swaps rows, which breaks the elimination order: 1.24e5 BOR unknowns at (k h)^2 = 0.025 took
# 184 s and 2.8 GiB, 2.7 s and 0.3 GiB with every pivot on the diagonal (residual 4e-13). cuDSS and PARDISO keep the
# diagonal alike. Here and not in sparse_direct, whose edits outdate the stored machine profiles.
def diagonal_pivot_factorization(operator, orderings=None):
    """'scipy_splu' Factorization (complex128) of a complex symmetric host CSR (canonical format) with SuperLU's pivots
    on the diagonal, in the minimum-degree order (kept and reused by `orderings`, a sparse_direct.SuperLUOrdering);
    None when a probe solve misses the accuracy cuDSS and PARDISO factors are held to (relative residual or backward
    error)."""
    import scipy.sparse.linalg
    operator = operator.astype(np.complex128, copy=False)
    n_unknowns = int(operator.shape[0])
    ordering = None if orderings is None else orderings.lookup(operator)
    if ordering is None:
        matrix = operator.tocsc()
    else:
        matrix = orderings.permuted(operator, np.complex128)
        if matrix is None:
            matrix = symmetric_permutation(operator, ordering)
    with limited_blas_threads(SUPERLU_BLAS_THREADS):
        host_lu = scipy.sparse.linalg.splu(matrix, permc_spec='MMD_AT_PLUS_A' if ordering is None else 'NATURAL',
                                           diag_pivot_thresh=0.0, options={'SymmetricMode': True})
    factor = Factorization('scipy_splu', n_unknowns, int(host_lu.nnz) * COMPLEX128_CSR_ENTRY_BYTES, host_lu=host_lu,
                           ordering=ordering)
    random = np.random.default_rng(0)
    probe = random.standard_normal(n_unknowns) + 1j * random.standard_normal(n_unknowns)
    solution = factor.solve_host(probe)
    residual, probe_norm = np.linalg.norm(probe - operator @ solution), np.linalg.norm(probe)
    operator_norm = float(abs(operator).sum(axis=1).max())
    if not (residual <= ACCEPT_RESIDUAL * probe_norm or residual <= BACKWARD_ERROR_TOLERANCE * (
            operator_norm * np.linalg.norm(solution) + probe_norm)):   # also NaN
        return None
    if ordering is None and orderings is not None:
        orderings.remember(operator, superlu_elimination_order(host_lu))
    return factor


class HostFDFDBase(WavelengthRerun):
    """Mixin of the host-solved harmonic contract; the class sets type_label / permittivity_slots / state_names /
    field_components / component_units and gives _solve(), _mark_assembly_dirty(omega_only=False), _grid_size_issue()
    and _add_monitor(monitor)."""

    counts_undamped_poles = True   # index couplings: n0 with chi(omega) of the undamped poles (em.index_reference)
    # Driven factor: _factorization (of system's operator itself while _factorization_current, else of an earlier one at
    # the same omega and active set: a GMRES preconditioner, sparse_direct RECYCLE_*); a replaced cuDSS factor is kept
    # as _cudss_previous and refactorised in place by the next factorisation (one plan while the pattern holds). MUMPS /
    # PARDISO factors take the same symmetric options (LDL^T) but are recyclable like SuperLU: never kept as previous.

    type_label = ''              # model type name in messages
    permittivity_arrays = ('eps_r', 'eps_xx', 'eps_yy')
    permittivity_slots = {}      # source slot -> permittivity array
    state_names = ()             # float32 full-grid display fields (fields)
    # the display fields kept on the run backend (state() / the loss protocol read them there); the others are only
    # rendered and stay host numpy (CentreFieldRenderer uploads the read window). None: all of state_names
    device_field_names = None
    field_components = ()        # centre phasor components of add_field_probe
    component_units = {}         # field component -> unit
    _line_block = None           # a LineBlockSolver 'shifted' role (BORPhysics), else None

    def _init_host_fdfd(self, domain, wavelength, linear_solver, eigen_solver):
        """omega of the wavelength setting, the 'linear' / 'eigen' solvers (private ones when None: work_counters
        reports them), the empty source / monitor / solve record and the zero display fields."""
        label = type(self).__name__
        wavelength = float(wavelength)
        if not (math.isfinite(wavelength) and wavelength > 0.0):
            raise ValueError(f'{label} wavelength must be finite and > 0 [m], got {wavelength!r}')
        self._omega = 2.0 * math.pi * C0 / wavelength
        # The build's 'linear' (sparse_direct: host SuperLU, cuDSS / MUMPS / PARDISO on their back ends, never
        # 'cusolver_qr') / 'eigen' (arpack_shift_invert) solvers; scripts pass nothing and get private ones, reported in
        # work_counters.
        self._private_solvers = []
        if linear_solver is None:
            linear_solver = SparseDirectSolver(back_end='scipy_splu')
            self._private_solvers.append(linear_solver)
        if linear_solver.back_end_choice == 'cusolver_qr':
            raise ValueError(f"{label} factorises a host matrix (SuperLU or cuDSS): a linear solver with back_end "
                             "'cusolver_qr' cannot serve it")
        if eigen_solver is None:
            eigen_solver = ArpackShiftInvertSolver()
            self._private_solvers.append(eigen_solver)
        self.linear_solver = linear_solver
        self.eigen_solver = eigen_solver

        self.sources = []
        self.monitors = []
        self.dispersive_regions = []
        self.pec_cells = None
        self.finalize_warnings = []
        self.runtime_warnings = []    # append-only; the studies log new entries
        self.enable_q_accum = False   # loss-protocol flag set by the runner; q_abs is computed by every solve
        self.solution = None          # host complex128 active vector of the shown driven solve
        self.centre_phasors = None    # host dict of complex128 (nx, ny) centre phasors of the shown solution
        self.solved_omega = None
        self.eigen_solve = None       # EigenSolve of the last solve_eigenfrequencies
        self.selected_resonance = None   # 1-based resonance shown, None = the driven solve
        self.host_factor_bytes = None   # host bytes of the driven factor (SuperLU L + U, MUMPS, PARDISO)
        self.last_solve_seconds = None
        self.last_factor_seconds = None
        self.last_recycled_iterations = None   # GMRES iterations of the last solve if it reused an older factor
        self.n_solves = 0
        self._factorization = None
        self._factorization_current = False
        self._cudss_previous = KeptFactor()
        self._system_dirty = True
        self._solution_dirty = True
        shape = (domain.grid.nx, domain.grid.ny)
        # float32 full-grid fields, rewritten in place by every solve / selection (zeros before the first): on the run
        # backend, or host numpy when device_field_names leaves them out
        device = self.device_field_names
        self.fields = {name: (self.xp if device is None or name in device else np).zeros(shape, dtype=DTYPE)
                       for name in self.state_names}

    @property
    def omega(self) -> float:
        """Angular frequency [rad/s] of the next solve (the wavelength setting, or the study)."""
        return self._omega

    @omega.setter
    def omega(self, omega):
        omega = float(omega)
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'{type(self).__name__} omega must be finite and > 0 [rad/s], got {omega!r}')
        if omega != self._omega:
            self._omega = omega
            self._mark_assembly_dirty(omega_only=True)

    # --- PhysicsSolver contract ---

    def prepare(self, domain):
        return

    def step(self, t: float = None, dt: float = None):
        """Solve at self.omega when the system or the sources changed since the last solve (stationary study, flush)."""
        if self._solution_dirty:
            self._solve()

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        """Float32 full-grid e_intensity [V^2/m^2] and q_abs [W/m^3] of the shown solution, eps_r, eps_xx, eps_yy,
        sigma_e and 'q_accum': None (loss-protocol key, never a field)."""
        materials = self.domain.materials
        return {'e_intensity': self.fields['e_intensity'], 'q_abs': self.fields['q_abs'], 'eps_r': materials.eps_r,
                'eps_xx': materials.eps_xx, 'eps_yy': materials.eps_yy, 'sigma_e': materials.sigma_e,
                'q_accum': None}

    def inject_source(self, name: str, array):
        """Copy a coupling's array into its permittivity array (permittivity_slots); the next solve re-reads it."""
        if name not in self.permittivity_slots:
            raise ValueError(f"{type(self).__name__} accepts sources {', '.join(self.permittivity_slots)}; got "
                             f"'{name}'")
        xp = self.xp
        xp.copyto(getattr(self.domain.materials, self.permittivity_slots[name]), xp.asarray(array, dtype=DTYPE))
        self._mark_assembly_dirty()

    def finalize(self) -> None:
        """ValueError without scipy or for a grid over the host solver's size limit (none where the
        eigen or the linear solver runs on cuDSS, MUMPS or PARDISO, or with a line_block shifted solver: the driven /
        eigen solve keeps its own check); finalize_warnings = its warning."""
        self.finalize_warnings = []
        if not scipy_available():
            raise ValueError(f'{self.type_label} needs scipy (host sparse direct and eigen solvers), which is not '
                             'installed: pip install scipy')
        if self._line_block is not None:
            return
        issue = runtime_size_issue(self._linear_size_issue(), self.eigen_solver, self._grid_unknowns(),
                                   symmetric=not self.boundary_config.has_bloch_phase)
        if issue is not None:
            if issue[0] == 'error':
                raise ValueError(issue[1])
            self.finalize_warnings.append(issue[1])

    def _grid_unknowns(self) -> int:
        return 3 * self.domain.grid.nx * self.domain.grid.ny

    def _linear_size_issue(self):
        """_grid_size_issue for the 'linear' solver's factor: None on cuDSS, MUMPS or PARDISO."""
        return runtime_size_issue(self._grid_size_issue(), self.linear_solver, self._grid_unknowns())

    def materials_changed(self, names) -> None:
        if not SYSTEM_MATERIALS.isdisjoint(names):
            self._mark_assembly_dirty()

    def take_absorbed_power(self, merge_previous: bool = False):
        """EM loss protocol: q_abs [W/m^3] of the last solve (float32 full-grid run backend, overwritten by the next), None
        before the first solve; merge_previous is ignored (no accumulation window)."""
        return None if self.solved_omega is None else self.fields['q_abs']

    def solve_harmonic(self, omega):
        """Solve now at `omega` [rad/s] (frequency_domain study hook) and record the monitors."""
        self.omega = omega
        self._solve()

    def selection_label(self):
        """'resonance k: lambda = ..., Q = ...' while a resonance is shown, else 'lambda = <nm> nm' of the last
        solve; None before any."""
        if self.selected_resonance is not None:
            resonance = self.eigen_solve.resonances[self.selected_resonance - 1]
            return f'resonance {self.selected_resonance}: {resonance.text()}'
        if self.solved_omega is None:
            return None
        return wavelength_label(2.0 * math.pi * C0 / self.solved_omega)

    def work_counters(self):
        """Driven solves so far (summary 'solvers' physics counters), plus the counters of private (script) linear /
        eigen solvers; a build's role solvers report their own."""
        counters = {'solves': self.n_solves}
        for solver in self._private_solvers:
            counters.update(solver.work_counters())
        return counters

    def _cudss_summary(self, text):
        """solve_summary of a cuDSS 'linear' solver: `text`, then the last factorisation time and the factorisations /
        plans so far."""
        linear = self.linear_solver
        factor = '' if self.last_factor_seconds is None else f'factorisation {self.last_factor_seconds:.3g} s; '
        return f'{text} ({factor}{linear.n_factorizations} cuDSS factorisations on {linear.n_cudss_plans} plan(s))'

    def _host_factor_summary(self, host_direct):
        """solve_summary tail of a host factor: the GMRES-recycled solves, then the last factorisation time and host
        bytes (host_direct: the MUMPS / PARDISO library's own factor, else SuperLU's L + U); '' without either."""
        linear = self.linear_solver
        text = ''
        if linear.n_recycled_solves:
            last = (f'{self.last_recycled_iterations} GMRES iterations' if self.last_recycled_iterations is not None
                    else 'factorised')
            text += (f'; {linear.n_factorizations} factorisations, {linear.n_recycled_solves} solves '
                     f'GMRES-preconditioned by an earlier factor; last solve {last}')
        if self.last_factor_seconds is not None:
            factors = 'factor' if host_direct else 'L + U factors'
            text += (f' (factorisation {self.last_factor_seconds:.3g} s, {factors} '
                     f'{format_bytes(self.host_factor_bytes or 0)} of host memory)')
        return text

    # --- driven factor ---

    @property
    def _linear_on_cudss(self) -> bool:
        """Whether the 'linear' solver resolves to a cuDSS back end."""
        return self.linear_solver.back_end in CUDSS_BACK_ENDS

    @property
    def _linear_symmetric_options(self) -> bool:
        """Whether the 'linear' solver's factor honours symmetric / symmetrizer / row_scale (cuDSS, MUMPS, PARDISO)."""
        return self.linear_solver.back_end in SYMMETRIC_OPTION_BACK_ENDS

    def _release_kept_cudss(self):
        """Release the cuDSS factor kept only for its plan."""
        self._cudss_previous.release()

    def _release_device_factors(self):
        """Release the driven cuDSS factors (the current one and the one kept for its plan; a host SuperLU / MUMPS /
        PARDISO factor stays) before the eigen solve's own factorisation needs the device memory."""
        if is_cudss_factor(self._factorization):
            self._factorization.release()
            self._factorization = None
            self._factorization_current = False
        self._release_kept_cudss()

    def _keep_cudss_plan(self, factorization):
        """Keep a cuDSS factor no longer solved with as _cudss_previous (an older kept one released); others: no-op."""
        if is_cudss_factor(factorization):
            self._cudss_previous.keep(factorization)

    def _retire_factorization(self):
        """Drop the driven factor; a cuDSS one stays as _cudss_previous for its plan."""
        factorization, self._factorization = self._factorization, None
        self._keep_cudss_plan(factorization)

    def _operator_replaced(self, same_layout):
        """A new operator: the kept factor stays as a recycling preconditioner when it is recyclable and same_layout
        (same omega, order / k_z and active set), else it is retired."""
        if self._factorization is not None and self._factorization.recyclable and same_layout:
            self._factorization_current = False
        else:
            self._retire_factorization()

    def _factorize_operator(self, operator, cudss_options, symmetric_by_construction=False):
        """Factorization of a host operator by the 'linear' solver: cuDSS (LDL^T with cudss_options() refactorising
        _cudss_previous; deferred check: _checked_solve_host), MUMPS / PARDISO (LDL^T with the same options; the kept
        cuDSS factor freed) or host SuperLU (the kept cuDSS factor freed; also after an 'auto' runtime fell back);
        symmetric_by_construction (BOR C^T W C - k0^2 M): canonicalised in place, no asymmetry check, SuperLU with
        diagonal pivots (diagonal_pivot_factorization; its row swaps only when that misses the accuracy);
        host_factor_bytes (None on cuDSS) and last_factor_seconds."""
        linear = self.linear_solver
        linear.hint_unknowns(operator.shape[0])   # a cpu 'auto' decides SuperLU / PARDISO / MUMPS before the branch
        if symmetric_by_construction and not operator.has_canonical_format:
            operator.sum_duplicates()   # sorted, no duplicates: what symmetric_known vouches for (same matrix)
        if self._linear_symmetric_options:
            previous = self._cudss_previous.take_previous()
            if not self._linear_on_cudss and previous is not None:   # host back end: no cuDSS plan to refactorise
                previous.release()
                previous = None
            # K1: every solve of this factor is inside _checked_solve_host, so a refresh skips its probe
            factorization = linear.factorize_host(operator, symmetric=True, previous=previous, defer_check=True,
                                                  symmetric_known=symmetric_by_construction, **cudss_options())
        else:
            self._release_kept_cudss()
            start = time.perf_counter()
            factorization = None
            if symmetric_by_construction and linear.pivoting in ('auto', 'fast'):   # else the limit that was asked for
                factorization = diagonal_pivot_factorization(operator, linear.orderings)
            factorization = (linear.factorize_host(operator) if factorization is None
                             else linear.counted(factorization, start))
        self.host_factor_bytes = None if is_cudss_factor(factorization) else factorization.host_bytes
        self.last_factor_seconds = linear.last_factor_seconds
        return factorization

    def _solve_kept_factor(self, operator, rhs, initial_guess, factorize):
        """x of operator x = rhs: GMRES on the factor of an earlier operator while it reaches sparse_direct.RECYCLE_RTOL,
        else (re)factorise by factorize() and solve directly."""
        self.last_recycled_iterations = None
        if self._factorization is not None and not self._factorization_current:
            solution, iterations = self.linear_solver.solve_recycled_host(self._factorization, operator, rhs,
                                                                          initial_guess)
            if solution is not None:
                self.last_recycled_iterations = iterations
                return solution
            self._factorization = None   # too far from the factored operator: refactorise
        if self._factorization is None:
            self._factorization = factorize()
            self._factorization_current = True
        solution, self._factorization = self._checked_solve_host(self._factorization, rhs, factorize)
        return solution

    def _checked_solve_host(self, factorization, rhs, factorize):
        """(factorization.solve_host(rhs), factor used): a deferred cuDSS check missed at this first solve -> an 'auto'
        runtime falls back to SuperLU (fell_back_to_superlu), refactorises by factorize() and solves again, else raises."""
        try:
            return factorization.solve_host(rhs), factorization
        except CudssAccuracyError as error:
            if not fell_back_to_superlu(self.linear_solver, error, rhs.shape[0]):
                raise
            factorization.release()   # idempotent: the failed check released it already
            self._release_kept_cudss()
            factorization = factorize()
            return factorization.solve_host(rhs), factorization

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---

    def solution_state(self, materials=False):
        """Host copies of what the renderer reads (the float32 display fields, the shown omega / resonance); materials:
        the permittivity arrays and sigma_e too."""
        state = {'fields': {name: host_copy(values) for name, values in self.fields.items()},
                 'solved_omega': self.solved_omega, 'selected_resonance': self.selected_resonance}
        if materials:
            state['materials'] = material_solution_state(self, (*self.permittivity_arrays, 'sigma_e'))
        return state

    def restore_solution(self, state):
        """Write a solution_state back in place; solution / centre_phasors (monitors) stay live: a read only renders."""
        for name, values in self.fields.items():
            write_host_into(values, state['fields'][name])
        self.solved_omega = state['solved_omega']
        self.selected_resonance = state['selected_resonance']
        if 'materials' in state:
            restore_material_solution(self, state['materials'])

    def _show_fields(self, host_fields, phasors, omega):
        """Write the display fields (float32, one host-to-device copy each) and keep the centre phasors."""
        for name, values in self.fields.items():
            write_float32(values, host_fields[name])
        self.centre_phasors = phasors
        self.solved_omega = omega

    # --- sources, probes and material helpers ---

    def _forget_solves(self):
        """WavelengthRerun: no initial guess from the earlier run; the next solve is due."""
        self.solution = self.centre_phasors = None
        self._solution_dirty = True

    def _add_source(self, source):
        """Append a driven source; the next step() solves again."""
        self.sources.append(source)
        self._solution_dirty = True
        return source

    def add_field_probe(self, x, y, field_component='ez'):
        """Complex centre phasor of one component (field_components) in the cell containing (x, y) per driven solve."""
        if field_component not in self.field_components:
            raise ValueError(f'field probe component must be one of {self.field_components}, got {field_component!r}')
        ix, iy = window_cell(self.domain, x, y, 'Field probe')
        return self._add_monitor(CentrePhasorProbe(ix, iy, field_component, self.component_units[field_component]))

    def add_dispersive(self, pole, mask):
        """Record a Drude / Lorentz pole on a run-backend bool cell mask (None = everywhere): its chi(omega) joins every
        solve (all three components); the permittivity arrays stay the background."""
        check_pole(pole)
        if mask is not None:
            check_backend_array(mask, self.fields['e_intensity'].shape, self.xp.bool_, 'Pole mask', xp=self.xp)
        record_dispersive_region(self.dispersive_regions, pole, mask)
        self._mark_assembly_dirty()

    def add_pec_region(self, mask):
        """Perfect electric conductor on a run-backend bool (nx, ny) cell mask (rings / z-invariant in 3D)."""
        check_backend_array(mask, self.fields['e_intensity'].shape, self.xp.bool_, 'PEC mask', xp=self.xp)
        self.pec_cells = add_pec_cells(self.pec_cells, mask)
        self._mark_assembly_dirty()
