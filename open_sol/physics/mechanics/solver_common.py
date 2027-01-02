"""Dimension-free part of the static solid mechanics physics (2D plane strain and 3D): the PhysicsSolver contract with
the re-solve logic, coupled source slots, convergence record, reactions, warm start and the element Lame coefficients;
ElasticSystemBase = the PCGSolver and settings shared by ElasticSystem / ElasticSystem3D."""
import itertools
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import array_module, host_copy, ndimage_module, sparse_module, to_host, write_host_into
from ...core.constants import DTYPE
from ...core.error_indicators import compliance, face_jump_indicator
from ...core.model_check import model_check_of
from ...core.monitors import probe_counts, rewind_probes
from ...core.power_balance import DrivenPowerRecords
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.elasticity import GUIDED_COMPONENTS
from ...fem.reduced_outputs import field_policy
from ...solvers.pcg import SOLVER_DTYPE_NAMES, PCGSolver
from .buckling_loads import SplitLoads
from .duffing import START_FRACTION, fit_mode, sample_mode, solves_per_mode
from .fields import SWELLING_SLOT
from .frequency_response import add_driven_powers, new_power_balance
from .gas_film import GasFilmSolver
from .interface_solids import LinearSurfaceTerms
from .materials import (EXPANSION_ARRAYS, LOSS_ARRAYS, MECHANICAL_SCHEMA, PHOTOELASTIC_ARRAYS, SOLVER_PRECISIONS,
                        STIFFNESS_ARRAYS, lame_coefficients, lame_from_moduli)
from .nonlinear_start import LAST_START, MAX_STEP_CUTS, solve_from_start
from .point_hold import PointHolds
from .reaction_history import record_reactions
from .safety import UTILISATION, element_utilisation, require_solution
from .solid_design import SolidDesign
from .solid_outlines import SolidOutlines
from .stress_measures import STRESS_COMPONENTS_2D, STRESS_MEASURES_2D, plane_measure
from .sweep_state import SweptSolid
from .structural_dynamics import STEPPED
from .tangent_update import newton_proposer
from .thermoelastic import gas_inverses
from .viscoelastic import DISPLACEMENT, MIXED, element_moduli, group_indices, harmonic_parts, parameter_groups

PHASE_ONE_TEXT = '; relaxed on the periodic cell at phase 1 (k = 0, free rigid motions fixed without a force)'
MATERIAL_STATE_ARRAYS = ('youngs_modulus', 'poisson_ratio')
# Newton scale floor of the FEM solids: the largest displacement counts at least this fraction of the mesh window
# extent (a zero solution)
_NEWTON_SCALE_FLOOR = 1e-12


class ElasticSystemBase:
    """Precision / tolerance settings, the run backend (xp / sparse / ndimage modules) and the solvers.pcg.PCGSolver of
    an elastic window system (2D: or a sparse_direct runtime through DiffusionDirectSolver); the convergence record is
    the linear solver's."""

    accepts_direct = False   # 2D ElasticSystem: a sparse_direct runtime factorises A_solve

    def __init__(self, precision, tol, max_iter, label, compute_residual=False, linear_solver=None, backend='gpu'):
        from ...solvers.diffusion_direct import DiffusionDirectSolver
        from ...solvers.sparse_direct import SparseDirectSolver   # numpy only at module level
        if isinstance(linear_solver, SparseDirectSolver):
            linear_solver = DiffusionDirectSolver(linear_solver)   # PCGSolver protocol: factorize / solve
        self.direct = isinstance(linear_solver, DiffusionDirectSolver)   # exact solves of a factor of A_solve
        if self.direct and not self.accepts_direct:
            raise ValueError(f'{label()}: the sparse_direct linear solver is not available on a 3D rectangular mesh; '
                             'assign Automatic or a pcg node')
        if linear_solver is not None:   # the build's 'linear' solver (ctx.solvers): its precision, tol and limit win
            precision = SOLVER_DTYPE_NAMES[linear_solver.precision]
        if precision not in SOLVER_PRECISIONS:
            raise ValueError(f"precision must be one of {', '.join(SOLVER_PRECISIONS)}, got {precision!r}")
        self.precision = precision
        self.dtype = np.float64 if precision == 'float64' else np.float32
        self.label = label                  # () -> e.g. "solid mechanics 'solid'"
        self.backend = backend              # 'gpu' (cupy / cupyx) or 'cpu' (numpy / scipy)
        self.xp = array_module(backend)
        self.sparse = sparse_module(backend)
        self.ndimage = ndimage_module(backend)
        if linear_solver is None:
            linear_solver = PCGSolver(SOLVER_PRECISIONS[precision], float(tol), int(max_iter), label=label,
                                      backend=backend)
        if getattr(linear_solver, 'backend', backend) != backend:
            raise ValueError(f"{label()}: the linear solver runs on the {linear_solver.backend} backend, the domain on "
                             f"the {backend} one")
        linear_solver.label = label         # messages name the physics
        linear_solver.compute_residual = bool(compute_residual)
        self.linear_solver = linear_solver
        self.direct_solves = 0              # static solves outside the PCG (2D piezoelectric host SuperLU)

    # shared window-system layer (2D ElasticSystem, 3D ElasticSystem3D); hooks _assembled() / _solvable()
    def cell_nodes(self, mask_window):
        """Bool node array (node_shape) of the corner nodes of the masked window cells (2D or 3D)."""
        nodes = self.xp.zeros(self.node_shape, dtype=self.xp.bool_)
        cells = mask_window.shape
        for shift in itertools.product((0, 1), repeat=len(cells)):
            nodes[tuple(slice(start, start + count) for start, count in zip(shift, cells))] |= mask_window
        return nodes

    def window_mask(self, mask, label):
        """Window view (bool) of a full-grid mask; ValueError naming `label` for another shape."""
        mask = self.xp.asarray(mask)
        if mask.shape != self.grid_shape:
            raise ValueError(f"{label}: mask must be a full-grid {self.grid_shape} boolean array, got shape "
                             f"{mask.shape}")
        return mask[self.window].astype(self.xp.bool_, copy=False)

    def seed_unknown(self, values) -> None:
        """Warm start: write a flat nodal displacement on the free dofs of the last assembly."""
        if not self._assembled():
            raise RuntimeError('assemble before seed_unknown')
        values = self.xp.asarray(values, dtype=self.dtype)
        if values.shape != (self.n_dofs,):
            raise ValueError(f'{self.label()}: seed must have {self.n_dofs} dofs, got shape {values.shape}')
        self.xp.copyto(self.unknown, values, where=self.free.astype(self.xp.bool_, copy=False))

    def solve(self) -> None:
        """Block-Jacobi PCG (PCGSolver, stop reference ||b||) on the eliminated system from the current unknown; the
        solver records the convergence."""
        if not self._solvable():
            raise RuntimeError('assemble and build_rhs before solve')
        solution = self._solution
        self.xp.subtract(self.unknown, self.fixed_values, out=solution)
        self.linear_solver.solve(self.rhs, solution)
        self.xp.add(solution, self.fixed_values, out=self.unknown)

    def require_backend(self, domain) -> None:
        """ValueError when the domain runs on another backend than the system was built for."""
        if domain.backend.name != self.backend:
            raise ValueError(f"{self.label()}: the system was built for the {self.backend} backend, the domain runs on "
                             f"{domain.backend.name}")

    @property
    def n_solves(self) -> int:
        return self.linear_solver.n_solves + self.direct_solves

    @property
    def last_iters(self) -> int:
        return self.linear_solver.last_iters

    @property
    def last_converged(self) -> bool:
        return self.linear_solver.last_converged

    @property
    def last_residual(self) -> float:
        return self.linear_solver.last_residual

    @property
    def last_warning(self):
        return self.linear_solver.last_warning

    @property
    def n_unconverged(self) -> int:
        return self.linear_solver.n_unconverged


class HostInputCache:
    """Mixin of the FEM solids: host copies of material / input arrays (alpha, dT, sigma0, beta, rho, eta) read by
    every load, prestress and output pass, kept read-only until _drop_host_inputs (materials_changed, inject_source, an
    assembly, a temperature feature)."""

    _host_inputs = None

    def _host_input(self, key, compute):
        """compute() once per key until the next _drop_host_inputs (arrays and tuples of arrays made read-only)."""
        if self._host_inputs is None:
            self._host_inputs = {}
        if key not in self._host_inputs:
            value = compute()
            for array in (value if isinstance(value, tuple) else (value,)):
                if isinstance(array, np.ndarray):
                    array.flags.writeable = False
            self._host_inputs[key] = value
        return self._host_inputs[key]

    def _drop_host_inputs(self) -> None:
        self._host_inputs = None


def host_array(array) -> np.ndarray:
    """Host float64 numpy copy of a numpy / cupy array (core.backend.to_host)."""
    return np.asarray(to_host(array), dtype=np.float64)


def _require_published(unpublished_frequency, label) -> None:
    """RuntimeError when the shown fields are not the last solved frequency's (a fields-free solve of the field policy):
    a solution_state then would hold another frequency's fields."""
    if unpublished_frequency is not None:
        raise RuntimeError(f'{label}: the shown fields are not those of the last solved frequency '
                           f'({unpublished_frequency:.6g} Hz, skipped by the field policy): no solution state of it')


def _copy_or_none(array):
    return None if array is None else np.array(array)


class FEMSolidCommon(SplitLoads, LinearSurfaceTerms, GasFilmSolver, SolidDesign, SolidOutlines, SweptSolid,
                     HostInputCache, DrivenPowerRecords, PointHolds):
    """The FEM solids' shared layer (SolidMechanicsFEMPhysics on triangles, SolidMechanicsFEMPhysics3D on tetrahedra):
    records and Newton reporting, element masks / values, the temperature change, density and loss reads, the loads
    flag, and the template methods of both kinds (relaxed Lame pair, viscoelastic moduli and group terms, harmonic
    output moduli, the Newton static state, the Duffing models of the modes, the frequency-response reset / plan /
    publish hooks); the subclass gives system, fields, _solid, _window_elements, _elastic_elements, _stiffness,
    _assemble, _label, duffing_features and the per-dimension hooks (section "dimension hooks" below)."""

    _output_groups = {}   # output group -> its field names (computed on first read)
    # a skipped frequency's direct solution the solver keeps itself (tetrahedra: piezoelectric; elastic ones stay in
    # the HarmonicSystem), else None
    _unpublished_solution = None
    safety_checks = ()        # safety.SafetyCheck of the safety_factor features
    _kept_samples = None      # stress_samples() of the shown solution
    _points_current = False   # system.unknown is the shown solution (False: a restored state holds its outputs only)
    _nonlinear_residual = (math.nan, math.nan)   # (|free residual|, |free f_ext|) [N] of the last nonlinear state

    def _ensure_outputs(self, names=None):
        """Compute the pending output groups (_pending_outputs) holding any of `names` (None = every group)."""
        names = None if names is None else set(names)
        for group, members in self._output_groups.items():
            if group in self._pending_outputs and (names is None or names.intersection(members)):
                getattr(self, f'_write_{group}_outputs')()
                self._pending_outputs.discard(group)
        if names is None and self.safety_checks and self._points_current:
            self._utilisation()   # the inputs / stiffness may change next: point stresses of this solution's own

    def stress_samples(self):
        """safety.StressSamples of the shown solution (_element_stresses), kept until the next one."""
        if self._kept_samples is None:
            require_solution(self._points_current, self._label())
            self._kept_samples = self._element_stresses()
        return self._kept_samples

    def _utilisation(self) -> np.ndarray:
        """(n_elements,) largest strength utilisation per element of the safety_factor features on the shown solution,
        kept beside the nodal outputs until the next one."""
        kept = self._nodal.get(UTILISATION)
        if kept is None:
            kept = self._nodal[UTILISATION] = element_utilisation(self.safety_checks, self.stress_samples())
        return kept

    def _nonlinear_text(self) -> str:
        """'N Newton iterations over M load step(s), <start>' of the last nonlinear solve (+ halved increments,
        unconverged)."""
        if self._nonlinear_record is None:
            return 'no nonlinear solve yet'
        converged, _, iterations, origin = self._nonlinear_record
        cuts = self._nonlinear_start.step_cuts
        return (f'{iterations} Newton iteration(s) over {self.load_steps} load step(s), {origin}'
                + (f', {cuts} halving(s) of a load increment ({self._nonlinear_start.increments} increments)'
                   if cuts else '')
                + ('' if converged else ', NOT converged'))

    def _require_converged_state(self, purpose) -> None:
        """Refusal (override: linearise about the last Newton state) naming the Newton record, the last update, the free
        residual and the remedies when the last nonlinear static state of `purpose` did not converge; ValueError at any
        level for a non-finite one."""
        record = self._nonlinear_record
        if record is None or record[0]:
            return
        _, warning, iterations, origin = record
        start, newton = self._nonlinear_start, self._newton
        residual, load = self._nonlinear_residual
        if not (math.isfinite(residual) and math.isfinite(load)):
            raise ValueError(f'{self._label()}: the geometrically nonlinear static state for {purpose} did not '
                             f'converge and is not finite ({warning})')
        model_check_of(self.domain).refuse(
            f'{self._label()}: the geometrically nonlinear static state for {purpose} did not converge '
            f'({iterations} Newton iteration(s) of at most {newton.settings.max_iterations} per load increment, '
            f'{start.increments} converged increment(s) of load_steps {self.load_steps} after {start.step_cuts} '
            f'halving(s), {origin}; last update {newton.last_change:.2e} x the displacement scale, tolerance '
            f'{newton.settings.tolerance:.1e}; free residual |f_int - f_ext| {residual:.3e} N against |f_ext| '
            f'{load:.3e} N): {warning}. Remedies: raise load_steps (smaller first increments) or '
            "nonlinear_max_iterations, tangent_update 'every_iteration', check that the supports stop every rigid "
            'motion (a buckling or snapping solid has no nearby equilibrium), or lower the initial stress / thermal '
            'strain',
            'modes and responses are linearised about the last Newton state, which is out of balance by that residual '
            '(it may stop short of the full load or prestress): their frequencies are off by an unknown amount, and '
            'modes with omega^2 <= 0 are dropped; reported once',
            key=(self.name, 'unconverged static state'))

    @property
    def prestressed(self) -> bool:
        """PrestressSolver: the studies call solve_static_state first (setting stress_stiffening or
        geometric_nonlinearity: the pencils then linearise about the nonlinear static state; an electrostatic
        transducer: about its biased equilibrium)."""
        return self.stress_stiffening or self.geometric_nonlinearity or self.electrostatic_bias is not None

    # --- frame loads (rotating_frame.py), superposition of modes (modal_superposition.py) ---
    inertial_loads = None   # rotating_frame.InertialLoads of the acceleration_load / centrifugal_load features
    modal_results = ()      # the RandomVibration and ShockResponse features, at most one each

    def add_frame_load(self, load):
        """Add a rotating_frame.AccelerationLoad / CentrifugalLoad; ValueError where its force is not modelled."""
        from .rotating_frame import CentrifugalLoad, InertialLoads
        refused = [text for text, flag in (
            ('an elastic PML', bool(self.pml_faces)), ('azimuthal_order > 0', getattr(self, 'azimuthal_order', 0) > 0),
            ('guided modes', getattr(self, 'guided', False))) if flag]
        if load.kind == CentrifugalLoad.kind:   # the spin softening is not in the stiffness, no Coriolis force
            refused += [text for text, flag in (('stress_stiffening', self.stress_stiffening),
                                                ('geometric_nonlinearity', self.geometric_nonlinearity),
                                                ('time integration with inertia', self.dynamic),
                                                ('an electrostatic_transducer', self.electrostatic_bias is not None))
                        if flag]
        if refused:
            raise ValueError(f"{self._label()}: {load.kind} '{load.name}' is not available with {', '.join(refused)}")
        if self.inertial_loads is None:
            self.inertial_loads = InertialLoads(self)
        self.inertial_loads.add(load)
        return load

    def add_modal_result(self, result):
        """Add a modal_superposition.ModalResult (one per kind: its display fields carry the kind's name)."""
        if any(other.prefix == result.prefix for other in self.modal_results):
            raise ValueError(f'{self._label()}: only one {result.prefix} response per solid')
        self.modal_results = (*self.modal_results, result)
        return result

    # --- process steps (process_steps.py) ---
    process_steps = None   # process_steps.ProcessSteps of the process_step / process_history features

    def process_sequence(self):
        """The process_steps.ProcessSteps of this solid, made by the first feature that asks."""
        if self.process_steps is None:
            from .process_steps import ProcessSteps
            self.process_steps = ProcessSteps(self)
        return self.process_steps

    def _keep_present_elements(self) -> None:
        """Process steps: only the elements present at the running step (else at the end) are solid."""
        if self.process_steps is not None:
            self._solid = self.process_steps.restrict(self._solid)
            if self._frequency_elements is not None:
                self._frequency_elements = self._frequency_elements & self._solid

    # --- rigid connectors (rigid_connector.py) ---
    def add_rigid_connector(self, connector):
        """Let the nodes of a rigid_connector.RigidConnector move as one body."""
        self.system.add_connector(connector)
        self._loads_dirty = True
        return connector

    def _check_connectors(self) -> None:
        """Every _assemble: ValueError when the solid has something its rigid connectors do not carry."""
        if self.system.connectors:
            from .rigid_connector import refused_by_solid
            refused = refused_by_solid(self)
            if refused:
                raise ValueError(f"{self._label()}: a rigid connector is not available with {', '.join(refused)}")

    def _refuse_connectors(self, what) -> None:
        if self.system.connectors:
            raise ValueError(f'{self._label()}: {what} is not available with a rigid connector')

    def _record_connectors(self, frequency, displacement, residual) -> None:
        for connector in self.system.connectors:
            connector.record(frequency, displacement.reshape(-1), residual.reshape(-1))

    def _connector_rows(self) -> np.ndarray:
        """Displacement dofs their harmonic records read."""
        rows = [connector.rows for connector in self.system.connectors]
        return np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)

    # --- electrostatic transducer (electrostatic_bias.py) ---
    electrostatic_bias = None   # electrostatic_bias.ElectrostaticBias of the feature electrostatic_transducer

    def _required_bias(self):
        if self.electrostatic_bias is None:
            raise ValueError(f'{self._label()}: an electrostatic_pull_in study needs an electrostatic_transducer '
                             "feature on the solid (or leave this physics out of the study's solved physics)")
        return self.electrostatic_bias

    def solve_pull_in(self, options):
        """PullInSolver hook: the electrostatic_bias.PullInCurve of voltage over deflection through pull-in."""
        return self._required_bias().solve_pull_in(options)

    def select_pull_in_point(self, number=None) -> int:
        """PullInSolver hook: show equilibrium `number` (1-based; None: the pull-in point, else the last one) of that
        curve, here and in its electrostatics -> its number."""
        return self._required_bias().select_point(number)

    def dt_limit(self) -> float:
        return math.inf

    # --- steps taken back (PhysicsSolver.repeat_refusal): the linear static state follows from the inputs alone, a
    # moving one also from the vectors of its last step ---
    def repeat_refusal(self) -> str:
        if self.transient_coupling is not None:
            return 'a solid that steps together with a fluid or a film cannot take a step back'
        for name, what in (('geometric_nonlinearity', 'geometric nonlinearity'),
                           ('electrostatic_bias', 'an electrostatic bias'), ('process_steps', 'process steps')):
            if getattr(self, name, None):
                return f'with {what} the state can depend on how it was reached'
        return ''

    def step_state(self):
        """Probe samples and fatigue counts; a moving solid: also the vectors its next step starts from (None before
        the first one, which then starts anew)."""
        integrator = self._integrator
        moving = None if integrator is None else {name: getattr(integrator, name) for name in STEPPED}
        return (probe_counts(self.probes), [check.recorded() for check in getattr(self, 'fatigue_checks', ())],
                moving)

    def restore_step(self, state) -> None:
        counts, fatigue, moving = state
        rewind_probes(self.probes, counts)
        for check, recorded in zip(getattr(self, 'fatigue_checks', ()), fatigue):
            check.put_back(recorded)
        if self.dynamics is None:
            return
        if moving is None:
            self._reset_dynamic_state()
            return
        for name, value in moving.items():
            setattr(self._integrator, name, value)
        self._show_dynamic()
        self._loads_dirty = True   # the load inputs hold the end of the step that is gone

    def state(self) -> dict:
        """Per-element arrays (n_elements,): the outputs at the element centroids (every pending group computed), the
        inputs and E / nu."""
        self._ensure_outputs()
        state = {name: getattr(self.fields, name) for name in self.output_arrays + self.input_arrays}
        state.update({name: getattr(self.domain.materials, name) for name in MATERIAL_STATE_ARRAYS})
        return state

    @property
    def _loads_dirty(self) -> bool:
        """A load input changed since the last static solve (setting True also drops the kept frequency-response load)."""
        return self._load_inputs_changed

    @_loads_dirty.setter
    def _loads_dirty(self, value) -> None:
        self._load_inputs_changed = bool(value)
        if value:
            self._harmonic_load = None   # (dof map key, read-only load) of _harmonic_inputs

    @property
    def n_solves(self) -> int:
        return self.system.n_solves

    @property
    def precision(self) -> str:
        return 'float64'

    @property
    def last_converged(self) -> bool:
        nonlinear = self._nonlinear_record is None or self._nonlinear_record[0]
        return self.system.linear_solver.last_converged and nonlinear

    @property
    def last_warning(self):
        if self._nonlinear_record is not None and not self._nonlinear_record[0]:
            return self._nonlinear_record[1]
        return self.system.linear_solver.last_warning

    @property
    def n_unconverged(self) -> int:
        return self.system.linear_solver.n_unconverged + (0 if self._newton is None else self._newton.n_unconverged)

    def add_temperature_change(self, mask, delta_T) -> None:
        """Add a temperature change [K] (number or per-element array) to temperature_rise_ext under mask."""
        elements = self._element_mask(mask, 'temperature change')
        change = np.where(elements, self._element_values(delta_T, 'temperature change'), 0.0)
        self._ensure_outputs()   # pending outputs belong to the inputs of their solve (as inject_source)
        xp = self.domain.xp
        self.fields.temperature_rise_ext += xp.asarray(change, dtype=DTYPE)
        self._drop_host_inputs()
        self._loads_dirty = True
        self._drop_prestress()

    def _drop_prestress(self) -> None:
        """Forget the kept static state (K_sigma / K_T) of the modes: one of its inputs changed."""
        self._prestress = None

    def rebuild_operator(self) -> None:
        self._assemble()

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ----------------
    def solution_state(self, materials=False) -> dict:
        """Host copies of the input fields and the shown solution: without materials its displacement and output
        settings (_shown_solution; the outputs recompute on read, on this assembly), with materials (couplings may
        re-assemble) the computed outputs, nodal values and E / nu. RuntimeError while a sweep frequency is unpublished."""
        _require_published(self._unpublished_frequency, self._label())
        inputs = self.input_arrays + (() if self.fields.swelling_strain is None else (SWELLING_SLOT,))
        state = {'inputs': {name: host_copy(getattr(self.fields, name)) for name in inputs}}
        if self.design_regions:
            state['design'] = self.design_density().copy()
        if not materials:
            state['assembly'] = self._stiffness   # identity only: restore refuses a state of another assembly
            state['shown'] = None if not (self._pending_outputs or self._nodal) else self._shown_solution()
            return state
        self._ensure_outputs()
        state['outputs'] = {name: host_copy(getattr(self.fields, name)) for name in self.output_arrays}
        state['nodal'] = {name: np.array(values) for name, values in self._nodal.items()}
        state['computed'] = self._computed_outputs()
        state['outlines'] = self.outline_state()   # the sides at the outlines between bodies
        state['materials'] = {name: host_copy(getattr(self.domain.materials, name)) for name in MATERIAL_STATE_ARRAYS}
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back: the input fields in place, then the shown solution marked pending (outputs
        recompute on read) or the computed outputs / E / nu in place; shown None = nothing solved yet (zero outputs)."""
        if self.fields.swelling_strain is not None and SWELLING_SLOT not in state['inputs']:
            self.fields.swelling_strain.fill(0.0)   # a state from before the first transfer
        for name, values in state['inputs'].items():
            write_host_into(self._slot_array(name), values)
        self._drop_host_inputs()
        if self.design_regions:
            self._restore_design_density(state['design'])
        if 'outputs' in state:
            self._points_current, self._kept_samples = False, None
            for name, values in state['outputs'].items():
                write_host_into(getattr(self.fields, name), values)
            for name, values in state['materials'].items():
                write_host_into(getattr(self.domain.materials, name), values)
            self._nodal = {name: values.copy() for name, values in state['nodal'].items()}
            self._restore_computed_outputs(state['computed'])
            self._pending_outputs = set()
            self.restore_outline_state(state['outlines'])
            return
        if state['assembly'] is not self._stiffness:
            raise RuntimeError(f'{self._label()}: the solid was re-assembled since this solution state was taken (its '
                               'outputs would recompute on another stiffness)')
        if state['shown'] is None:
            self._points_current, self._kept_samples = False, None
            for name in self.output_arrays:
                getattr(self.fields, name).fill(0.0)
            self._nodal = {}
            self._restore_computed_outputs(None)
            self._pending_outputs = set()
            return
        self._show_solution_state(state['shown'])

    def harmonic_reaction_table(self, region) -> dict:
        """'table' of the support's complex reaction per solved frequency (frequency_response.reaction_table)."""
        from .frequency_response import reaction_table   # lazy: frequency_response is the FEM solids' module
        return reaction_table(self._harmonic_reactions[region.name], region.name)

    def _element_mask(self, mask, what):
        """Host bool (n_elements,) of a build mask, window elements only."""
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.size != self.domain.n_elements:
            raise ValueError(f'{self._label()} {what}: mask has {mask.size} values, expected one per element '
                             f'({self.domain.n_elements})')
        return mask & self._window_elements

    def _element_values(self, value, what):
        """Host float64 (n_elements,) of a number or a per-element array."""
        if isinstance(value, (int, float, np.integer, np.floating)):
            return np.full(self.domain.n_elements, float(value))
        values = host_array(value).reshape(-1)
        if values.size == 1:
            return np.full(self.domain.n_elements, float(values[0]))
        if values.size != self.domain.n_elements:
            raise ValueError(f'{self._label()} {what}: {values.size} values, expected one per element')
        return values

    def _solid_density(self, study):
        """Host rho per element (0 off the solid); ValueError naming `study` when a solid element has none."""
        density = host_array(self.domain.materials.rho)
        massless = self._solid & ~(density > 0.0)
        if massless.any():
            raise ValueError(f'{self._label()}: {int(massless.sum())} solid element(s) (youngs_modulus, c11 or a shear '
                             f'/ bulk modulus > 0; liquids in the mixed formulation) have no density rho > 0: {study} '
                             'needs the mass of every solid element')
        return np.where(self._solid, density, 0.0)

    def _temperature_change(self):
        """Host dT [K] per element: coupled temperature_rise + applied temperature_rise_ext (cached, read-only)."""
        return self._host_input('temperature_change', lambda: host_array(self.fields.temperature_rise)
                                + host_array(self.fields.temperature_rise_ext))

    def _slot_array(self, name):
        """The per-element array of an input field; the swelling slot's is made on its first use. ValueError for a
        swelling strain on a piezoelectric solid."""
        if name == SWELLING_SLOT and self.fields.swelling_strain is None:
            if self.piezoelectric:
                raise ValueError(f'{self._label()}: a swelling strain on a piezoelectric solid is not supported (the '
                                 'charge it moves is not modelled)')
            self.fields.swelling_strain = self.domain.xp.zeros(self.domain.n_elements, dtype=DTYPE)
        return getattr(self.fields, name)

    def _swelling(self):
        """Host isotropic free swelling strain per element (cached, read-only), None without one."""
        if self.fields.swelling_strain is None:
            return None
        return self._host_input('swelling', lambda: host_array(self.fields.swelling_strain))

    def _loss_values(self, name, elements):
        """Host float64 loss array `name` (LOSS_ARRAYS) on the bool element mask, 0 elsewhere (0 when no material set
        it)."""
        materials = self.domain.materials
        if name not in set(materials.property_names()):
            return np.zeros(self.domain.n_elements)
        return np.where(elements, host_array(getattr(materials, name)), 0.0)

    def _loss_factors(self):
        """Host mechanical_loss_factor eta per element on the solid (0 elsewhere and where no material sets it; cached,
        read-only: test eta.any())."""
        return self._host_input('loss_factor', lambda: self._loss_values(LOSS_ARRAYS[0], self._solid))

    def _refuse_mixed(self, what) -> None:
        """ValueError for the mixed formulation outside a frequency response."""
        if self.formulation == MIXED:
            raise ValueError(f'{self._label()}: formulation mixed runs in the frequency_response study only, not {what}')

    def _refuse_free_body(self, what) -> None:
        """ValueError for `what` (a static solve) while the last assembly left rigid motions free, except in a periodic
        cell (its gauge: bloch3d.CellGauge)."""
        count = self.system.n_rigid_motions
        if count and getattr(self.system, 'bloch', None) is None:
            raise ValueError(f'{self._label()}: {count} rigid motion(s) of the solid are free (supports missing; '
                             'allowed only for the vibration modes of an eigenfrequency study with target_frequency > '
                             f'0, which drops their 0 Hz modes, and for a frequency response), so {what} is not '
                             'available: add Fixed, Roller or Displacement supports or a Fixed (domain) region that '
                             'stop every rigid motion')

    def _warn_cell_load(self, text) -> None:
        """A small net load on a free periodic cell (bloch3d.CellGauge), reported once per build."""
        model_check_of(self.domain).warn(text, key=(self.name, 'net load of a periodic cell'))

    # --- element stiffness and viscoelastic moduli (both kinds) ----------------
    def _relaxed_lame(self):
        """(lame_lambda, mu, viscoelastic.ElementModuli or None) host per element of _elastic_elements (0 elsewhere):
        E / nu, replaced where set by the shear_modulus / bulk_modulus route (relaxed G0, K0; an unset K0 (mixed):
        deviatoric). ValueError for a poisson_ratio outside (-1, 0.5) where youngs_modulus > 0."""
        materials = self.domain.materials
        window = self._elastic_elements
        youngs_modulus = np.where(window, host_array(materials.youngs_modulus), 0.0)
        poisson_ratio = np.where(window, host_array(materials.poisson_ratio), 0.0)
        elastic = youngs_modulus > 0.0
        out_of_range = elastic & ((poisson_ratio <= -1.0) | (poisson_ratio >= 0.5))
        if out_of_range.any():
            raise ValueError(f"{self._label()}: poisson_ratio must lie in (-1, 0.5) in every element with youngs_modulus "
                             f"> 0; found values from {poisson_ratio[elastic].min():.6g} to "
                             f'{poisson_ratio[elastic].max():.6g}')
        lame_lambda, mu = lame_coefficients(youngs_modulus * elastic, poisson_ratio * elastic)
        moduli = element_moduli(materials, window, youngs_modulus, poisson_ratio, self._label,
                                required=self.formulation == MIXED)
        if moduli is not None and moduli.moduli_route.any():   # G0 / K0 route (K0 unset: deviatoric, mixed only)
            route = moduli.moduli_route
            route_lambda, route_mu = lame_from_moduli(moduli.shear, np.where(np.isfinite(moduli.bulk), moduli.bulk,
                                                                             0.0))
            lame_lambda, mu = np.where(route, route_lambda, lame_lambda), np.where(route, route_mu, mu)
        return lame_lambda, mu, moduli

    def _refuse_mixed_routes(self, tensor, moduli, isotropic_pattern) -> None:
        """ValueError for elements that set c_ij entries together with shear_modulus / bulk_modulus or viscoelastic
        moduli (the viscoelastic law is isotropic). tensor: {c_ij name: host values per element (NaN = unset) or None
        (not allocated)}; an entry counts as set where finite, outside isotropic_pattern (the entries an isotropic C
        fills) only where also != 0."""
        if moduli is None:
            return
        entries = [np.isfinite(values) if name in isotropic_pattern else np.isfinite(values) & (values != 0.0)
                   for name, values in tensor.items() if values is not None]
        if not entries:
            return
        mixed_routes = np.any(entries, axis=0) & (moduli.moduli_route | moduli.frequency_dependent)
        if mixed_routes.any():
            raise ValueError(f'{self._label()}: {int(mixed_routes.sum())} element(s) set c_ij entries together with '
                             'shear_modulus / bulk_modulus or viscoelastic moduli (viscosity, relaxation branches): '
                             'the viscoelastic law is isotropic')

    def _viscoelastic_moduli(self):
        """viscoelastic.ElementModuli of the current materials (kept until an assembly or a viscoelastic material
        change; None without any modulus / viscoelastic array: _frequency_elements None since the last assembly, and
        the arrays are allocated at the build)."""
        if self._moduli is None and self._frequency_elements is not None:
            materials = self.domain.materials
            window = self._elastic_elements
            youngs_modulus = np.where(window, host_array(materials.youngs_modulus), 0.0)
            poisson_ratio = np.where(window, host_array(materials.poisson_ratio), 0.0)
            self._moduli = element_moduli(materials, window, youngs_modulus, poisson_ratio, self._label,
                                          required=self.formulation == MIXED)
            if self._moduli is not None and self.formulation == DISPLACEMENT:   # a changed viscosity / branch
                self._frequency_elements = self._solid & self._moduli.frequency_dependent
        return self._moduli

    def _viscoelastic_terms(self) -> tuple:
        """(FrequencyTerm tuple, ViscoelasticGroup tuple) of the omega-dependent members: per parameter group the excess
        G*_g - G0 (1 + j eta) on the unit-shear stiffness D_g and K*_g - K0 (1 + j eta) on the unit-bulk V_g (only the
        parts that depend on omega; the relaxed part is inside K + j L), one gradient pass for every group
        (_unit_group_stiffness); (), () without frequency-dependent members. ValueError with a prestress (not linear in
        the moduli) and where _refuse_frequency_moduli refuses."""
        from .frequency_response import FrequencyTerm   # lazy: frequency_response is the FEM solids' module
        moduli = self._viscoelastic_moduli()   # refreshes _frequency_elements after a viscoelastic material change
        elements = self._frequency_elements
        if moduli is None or elements is None or not elements.any():
            return (), ()
        self._refuse_frequency_moduli()
        if self.stress_stiffening or self.geometric_nonlinearity:
            raise ValueError(f'{self._label()}: frequency-dependent moduli are not available with stress_stiffening or '
                             'geometric_nonlinearity')
        groups = parameter_groups(moduli, elements, self._label)
        parts = tuple(part for part in ('shear', 'bulk')
                      if any(group.law(part).frequency_dependent for group in groups))
        matrices = self._unit_group_stiffness(parts, group_indices(groups, self.domain.n_elements), len(groups))
        terms = []
        for group, group_matrices in zip(groups, matrices):
            for part, matrix in zip(parts, group_matrices):
                law = group.law(part)
                if law.frequency_dependent:
                    terms.append(FrequencyTerm(matrix, law.excess, f'{part} modulus excess of group {group.index}'))
        return tuple(terms), groups

    def _harmonic_moduli(self, omega, viscoelastic):
        """(C', C'') of C*(omega) (_harmonic_pair: 2D ElementStiffness, 3D (n, 6, 6)) for the complex-correct outputs of
        a shown response / damped mode: eta C and (viscoelastic: a frequency response) the group laws of the
        omega-dependent members; None when C* = C (no loss factor, no frequency-dependent member: the outputs stay
        those of C). Mixed: the deviatoric pair 2 G* dev eps of every member (its group law, eta included; the pressure
        unknowns carry the volumetric part)."""
        if self.formulation == MIXED:
            if not (viscoelastic and omega):
                raise ValueError(f'{self._label()}: formulation mixed shows frequency responses only')
            shear, bulk = harmonic_parts(self._viscoelastic_moduli(), self._solid, omega)
            return self._harmonic_pair(shear, bulk, np.zeros(self.domain.n_elements), self._solid, deviatoric=True)
        moduli = self._viscoelastic_moduli() if viscoelastic and omega else None
        frequency = None if moduli is None else self._frequency_elements
        frequency = None if frequency is None or not frequency.any() else frequency
        eta = self._loss_factors()
        if not eta.any() and frequency is None:
            return None
        shear = bulk = None
        if frequency is not None:
            shear, bulk = harmonic_parts(moduli, frequency, omega)
        return self._harmonic_pair(shear, bulk, eta, frequency)

    # --- geometric nonlinearity (total-Lagrangian Newton, both kinds) ----------
    def _nonlinear_state(self, with_loads=True, extra_load=None, load_steps=None, cold_fallback=True,
                         max_cuts=MAX_STEP_CUTS):
        """(displacement (n_dofs, c), residual f_int - f_ext (c n_dofs,)) of the geometrically nonlinear static state
        over the Newton unknowns (_newton_layout; triangles: the solid map, tetrahedra: the full map): Newton on
        f_int(u) = int (B + B_NL)^T S dV = f_ext (S = C E(u) + sigma0 - beta dT) over load_steps increments of the dead
        loads and held values (with_loads False: no loads, holds at 0, sigma0 - beta dT alone; extra_load: a flat (c
        n_dofs,) dead load added to the loads, with_loads only: the modal loads of solve_duffing_coefficients); each
        step the damped loop of core.damped_iteration on the fixed pattern of the kind's tangent assembler
        (_newton_assembler; tangent_update: a factorisation per iteration, or kept while the residual falls fast;
        newton_proposer). Start
        (nonlinear_start): a sweep seed or the last converged state of this assembly, ramped from its load and held
        values (the cold ramp from u = 0 when it fails; cold_fallback False: none, the record unconverged), else u = 0.
        load_steps None: the setting (duffing_coefficients passes 1 and max_cuts 0: its increments are already small,
        its amplitude search retries smaller itself). Each Newton step is taken in full (tangent_update header); an
        increment that does not converge is halved (max_cuts per ramp); a cold ramp brings sigma0 - beta dT in with the
        loads (nonlinear_start.ramp). self._nonlinear_residual: (|free residual|, |free f_ext|) of the returned state."""
        self._refuse_newton_terms()   # springs and interface layers are not in this Newton
        system = self.system
        held, active = self._newton_layout()
        n_vector = held.size
        fixed_stress = self._fixed_stress(thermal=True)   # sigma0 and the thermal strain are static in both kinds
        external = self._external_load() if with_loads else np.zeros(n_vector)
        if extra_load is not None:
            if not with_loads or np.shape(extra_load) != (n_vector,):
                raise ValueError(f'{self._label()}: an extra Newton load needs with_loads and shape ({n_vector},), got '
                                 f'{np.shape(extra_load)}')
            external = external + extra_load
        target = system.fixed_values() if with_loads else np.zeros(n_vector)
        assembler = self._newton_assembler()
        window = np.asarray(self.domain.mesh.window, dtype=np.float64)   # (low corner, high corner)
        half = window.size // 2
        floor = _NEWTON_SCALE_FLOOR * float(np.max(window[half:] - window[:half]))
        scale = np.array(floor)   # max |proposal| of the latest Newton step: updated in place by propose
        latest = {}               # 'state', 'force', 'fraction': the latest internal force, its displacement and stress share
        policy = self._tangent_policy
        policy.reset()            # the runtime may have factorised K or a pencil since the last Newton solve
        propose_for = newton_proposer(policy, assembler, system, fixed_stress, held.reshape(-1), system.free, scale,
                                      floor, latest)
        self._take_full_seed()
        steps = self.load_steps if load_steps is None else int(load_steps)
        jumps = []
        self._nonlinear_start.on_jump = None if extra_load is not None else lambda *jump: jumps.append(jump)
        state, self._nonlinear_record = solve_from_start(self._nonlinear_start, with_loads, self._newton, steps,
                                                         propose_for, scale, external, target,
                                                         on_cold_ramp=policy.reset, active=active,
                                                         cold_fallback=cold_fallback, max_cuts=max_cuts)
        policy.reset()            # release the held tangent values
        if self._nonlinear_record[0]:
            self._tell_jumps(jumps)
        if latest and latest.get('fraction') == 1.0 and np.array_equal(latest['state'], state):
            force = latest['force']   # an unconverged cold ramp may have stopped short of the full fixed stress
        else:
            force = assembler.force(state, initial_stress=fixed_stress)
        residual = force - external
        free = np.asarray(system.free, dtype=bool)
        self._nonlinear_residual = (float(np.linalg.norm(residual[free])), float(np.linalg.norm(external[free])))
        return state.reshape(-1, held.shape[1]), residual

    def _tell_jumps(self, jumps) -> None:
        """Warn of the jumps to another equilibrium (nonlinear_start.ramp) of a converged nonlinear solve."""
        for low, high, size, left in jumps:
            if left:
                model_check_of(self.domain).warn(
                    f'{self._label()}: the load step up to {high:.4g} of the full load left the equilibrium it came '
                    f'from and landed on another one, up to {size:.3g} m away',
                    'the first one still exists there, so a slowly loaded body would not have moved to it; raise '
                    'load_steps')
                continue
            model_check_of(self.domain).warn(
                f'{self._label()}: snap-through: at about {0.5 * (low + high):.4g} of the full load (between {low:.6g} '
                f'and {high:.6g}) the equilibrium ends and the solid jumps by up to {size:.3g} m to another one',
                'the result is a static equilibrium too, but the motion in between is not computed, and a structure '
                'with several other equilibria may land on a different one. nonlinear_solid (material_model '
                'neo_hookean) takes a load_path study, which follows the whole path with its unstable part; a '
                'prescribed displacement in place of the load holds the solid all the way')

    def _take_full_seed(self) -> None:
        """Hook: hand a pending sweep seed to the NonlinearStart (triangles map it onto the solid map here; tetrahedra
        seed it directly in seed_warm_start)."""

    # --- reduced-order Duffing models of the modes (feature duffing_coefficients, both kinds) ---
    def solve_duffing_coefficients(self, progress=None):
        """ModalNonlinearitySolver hook (eigenfrequency study, after the resonance snapshots): per duffing_coefficients
        runtime and listed mode (1-based, of eigen_solve) the implicit condensation of duffing.py: the modal force f M
        phi / m on the free dofs added to the static loads, Newton solves warm-started from the nonlinear static state
        u0 along duffing.sample_mode's forces (_nonlinear_state), q = phi^T M (u - u0) / m, the pinned fit (k = omega0^2
        m) stored in the runtime (x the planar thickness: _duffing_depth). One factor at a time: the Newton tangents
        refactorise the 'linear' runtime after the eigen pencil was released, released again here. The shown
        resonance, the modes, the static state and its warm start / Newton record stay as they were (restored on
        any exit). progress(done, total) per static solve (total a guess; may raise Cancelled) -> [(level, text)]."""
        features = list(self.duffing_features)
        if not features:
            return []
        label = self._label()
        base, record = self._duffing_start(label)
        newton, start = self._newton, self._nonlinear_start
        eigen_solve, mass_matrix, system = self.eigen_solve, self.modal_mass, self.system
        free = np.asarray(system.free, dtype=bool)
        n_vector = free.size
        static_state = base[1]
        points = self._solid_dof_points()
        extents = np.ptp(points, axis=0)
        extents = extents[extents > 0.0]
        if not extents.size:
            raise ValueError(f'{label}: duffing_coefficients needs a solid of nonzero extent')
        start_amplitude = START_FRACTION * float(np.min(extents))
        depth, per_depth = self._duffing_depth()
        total = sum(len(runtime.mode_numbers) * solves_per_mode(runtime.n_amplitudes) for runtime in features)
        done = [0]
        lines = []

        def restart():
            start.last = base

        try:
            for runtime in features:
                fits = []
                for number in runtime.mode_numbers:
                    if number > len(eigen_solve.resonances):
                        raise ValueError(f"{label}: duffing_coefficients '{runtime.name}' asks mode {number}, the "
                                         f'eigenfrequency solve found {len(eigen_solve.resonances)}: raise n_resonances')
                    resonance = eigen_solve.resonances[number - 1]
                    mode = np.asarray(resonance.displacement)
                    if np.iscomplexobj(mode) or mode.size < n_vector:
                        raise ValueError(f'{label}: duffing_coefficients needs real (undamped) modes of the elastic '
                                         f'unknowns; mode {number} is complex (a loss factor, PML or Bloch phase)')
                    mode = np.array(mode[:n_vector], dtype=np.float64)
                    mode /= float(np.max(np.linalg.norm(mode.reshape(-1, system.components), axis=1)))   # peak node |u| 1
                    weighted = np.asarray(mass_matrix @ mode, dtype=np.float64).reshape(-1)
                    modal_mass = float(mode @ weighted)
                    if not modal_mass > 0.0:
                        raise ValueError(f'{label}: mode {number} has no modal mass (rho unset on the solid?)')
                    load_shape = np.where(free, weighted / modal_mass, 0.0)   # load of a unit modal force
                    stiffness = float(resonance.omega) ** 2 * modal_mass

                    def solve(force, weighted=weighted, modal_mass=modal_mass, load_shape=load_shape):
                        # one load step from the warm start (the increments are already small), no cold ramp (it
                        # may land on another equilibrium branch): a failed or raising solve is a failed sample (the
                        # search retries smaller, a ramp raises with the advice), its unconverged count taken back
                        unconverged = newton.n_unconverged
                        try:
                            state, _ = self._nonlinear_state(with_loads=True, extra_load=force * load_shape,
                                                             load_steps=1, cold_fallback=False, max_cuts=0)
                            converged, warning, _, origin = self._nonlinear_record
                        except (ArithmeticError, RuntimeError) as error:   # non-finite update, singular factor
                            state, converged, warning, origin = None, False, f'{type(error).__name__}: {error}', ''
                        done[0] += 1
                        if progress is not None:
                            progress(min(done[0], total), max(total, done[0]))
                        if not converged:
                            newton.n_unconverged = unconverged
                            return None, warning
                        if origin != LAST_START:   # restart() always leaves a warm start: a cold start is a bug
                            raise RuntimeError(f'{label}: a duffing_coefficients solve started from {origin!r}, not '
                                               'the warm start')
                        return float(weighted @ (state.reshape(-1) - static_state)) / modal_mass, ''

                    samples = sample_mode(solve, restart, stiffness, start_amplitude, runtime.nonlinear_ratio,
                                          runtime.n_amplitudes, f"{label}: duffing_coefficients '{runtime.name}' mode "
                                                                f'{number}')
                    fits.append(fit_mode(number, resonance.frequency, modal_mass, stiffness, samples, depth))
                runtime.store(eigen_solve, fits, per_depth)
                lines.append(('info', runtime.summary()))
        finally:
            start.last = base
            self._nonlinear_record = record
            system.release_factor()   # the last tangent factor (cuDSS: device memory)
        return lines

    def _duffing_start(self, label):
        """(the NonlinearStart.last of the converged nonlinear static state u0 with every load, its Newton record);
        ValueError where the modes are not linearised about such a state."""
        if not self.geometric_nonlinearity:
            raise ValueError(f'{label}: duffing_coefficients needs geometric_nonlinearity on')
        refused = self._static_refused()
        if refused or getattr(self.system, 'bloch', None) is not None or self.system.pml is not None:
            raise ValueError(f"{label}: duffing_coefficients needs a nonlinear static state: "
                             f"{refused or 'a Bloch cell or an elastic PML'} has none")
        if getattr(self, 'piezoelectric', False):
            raise ValueError(f'{label}: duffing_coefficients does not model a piezoelectric solid')
        if self.eigen_solve is None or self.modal_mass is None:
            raise ValueError(f'{label}: duffing_coefficients needs an eigenfrequency solve first')
        if self.electrostatic_bias is not None:
            raise ValueError(f'{label}: duffing_coefficients knows the elastic nonlinearity only, not that of the '
                             'electrostatic force of an electrostatic_transducer')
        prestress = self._prestress
        if prestress is None or not prestress[0] or prestress[3] is None:
            raise ValueError(f'{label}: duffing_coefficients needs the modes about the nonlinear static state of every '
                             'load (the eigenfrequency study with geometric_nonlinearity)')
        record = self._nonlinear_record
        last = self._nonlinear_start.last
        if record is None or not record[0] or last is None or not last[0]:
            raise ValueError(f'{label}: duffing_coefficients needs a converged nonlinear static state '
                             f'({self._nonlinear_text()})')
        return last, record

    # --- frequency_response study hooks (both kinds) ---------------------------
    def solve_window_resonances(self, n_resonances):
        """ResonanceWindowSolver hook: solve_eigenfrequencies about the static state without the loads; Q with the
        damping of the squeeze films (thermoelastic.gas_inverses)."""
        self.modal_loads = False
        try:
            solve = self.solve_eigenfrequencies(n_resonances)
            losses = [1.0 / resonance.q_factor + gas for resonance, gas in
                      zip(solve.resonances, gas_inverses(self, len(solve.resonances)))]
            return (solve, [self.mode_shape(resonance) for resonance in solve.resonances],
                    [1.0 / loss if loss else math.inf for loss in losses])
        finally:
            self.modal_loads, self.eigen_solve, self.modal_mass = True, None, None
            for film in self.squeeze_films:
                film.rows = None

    def mode_shape(self, resonance):
        """ModeShapeSolver hook: displacements at the dof points, the diagonal of the mass."""
        points = self._mode_points()
        components = GUIDED_COMPONENTS if getattr(self, 'guided', False) else self.system.components
        count = components * len(points)   # piezoelectric: the potential follows
        return (points, np.asarray(resonance.displacement).reshape(-1)[:count].reshape(-1, components),
                np.abs(self.modal_mass.diagonal()[:count:components]))

    def response_shape(self):
        """ResonanceWindowSolver hook: the complex displacement of the shown response."""
        return self._complex_displacement

    def _add_power_balance(self, system, frequency) -> None:
        """The power balance of the last driven solve, of a frequency_response.HarmonicSystem (None: solved outside, in
        a coupled system)."""
        if system is None:
            self._power_balance.skip('the solid is solved in one system with a fluid or a film: the power that passes '
                                     'on is no load of the solid')
        else:
            add_driven_powers(self._power_balance, system, frequency)

    def reset_frequency_response(self):
        """Forget the FrequencyPoints, frequency probe and support reaction records of an earlier frequency_response run
        (the study calls it first), the plan and field policy and the kept systems' reduced models
        (_clear_harmonic_plans)."""
        self.frequency_points = []
        for record, *_ in self.frequency_probes:
            record.clear()
        for record in self._harmonic_reactions.values():
            record.clear()
        for connector in self.system.connectors:
            connector.clear()
        self.reduced_sweep, self._field_policy, self._unpublished_frequency = None, None, None
        self._unpublished_solution = None
        self._record_rows = None
        self._clear_harmonic_plans()
        self._clear_gas_records()
        self._power_balance = new_power_balance(getattr(self, 'physics_drives', ()))   # triangles only
        if self.electrostatic_bias is not None:
            self.electrostatic_bias.records = []

    def plan_frequency_response(self, frequencies, options):
        """ReducedSweepSolver hook (after reset_frequency_response): options {method, tolerance, moments, max_points,
        modal_count, fields}; 'direct' -> None (only the field policy, R6), else the reduced model of the kept harmonic
        system over frequencies [Hz] with the record rows precomputed (_plan_reduced; _refuse_reduced first) -> its info
        dict."""
        method = options.get('method', 'direct')
        if method == 'direct':
            self._field_policy = field_policy(options, frequencies)
            return None
        self._refuse_reduced(method)
        if method == 'modal':
            self._refuse_connectors("sweep_method 'modal' (use 'adaptive' or 'direct')")
        frequencies = np.asarray(frequencies, dtype=np.float64).ravel()
        if not (frequencies.size and np.all(np.isfinite(frequencies)) and np.all(frequencies > 0.0)):
            raise ValueError(f'{self._label()}: a reduced frequency sweep needs frequencies > 0 Hz')
        if self.harmonic_coupling is not None:   # one reduced model of the joined system, for both physics
            self.reduced_sweep = self._plan_coupled_sweep(2.0 * math.pi * frequencies, options)
            self._field_policy = field_policy(options, frequencies)
            return self.reduced_sweep
        load, operators = self._harmonic_inputs()
        reduced = dict(tolerance=options.get('tolerance', 1e-6), moments=options.get('moments', 4),
                       max_points=options.get('max_points', 40), modal_count=options.get('modal_count', 20),
                       eigen_solver=self.eigen_solver, label=self._label())
        info = self._plan_reduced(2.0 * math.pi * frequencies, method, load, operators, reduced)
        self._field_policy = field_policy(options, frequencies)
        self.reduced_sweep = info
        return info

    def _plan_coupled_sweep(self, omegas, options) -> dict:
        """The plan of a harmonic_coupling that reduces the joined system: plan_sweep(omegas, options, name) -> info."""
        plan = getattr(self.harmonic_coupling, 'plan_sweep', None)
        if plan is None:
            raise ValueError(f"{self._label()}: sweep_method '{options['method']}' reduces this physics alone, but it "
                             "is solved in one system with another one: use sweep_method 'direct'")
        return plan(omegas, options, self.name)

    def publish_frequency_response(self):
        """ReducedSweepSolver hook: show the last solved frequency when the field policy skipped it (the kept direct
        solution: _unpublished_solution, else the current HarmonicSystem's last one; or a re-solve, of the reduced
        model when planned)."""
        frequency, self._unpublished_frequency = self._unpublished_frequency, None
        solution, self._unpublished_solution = self._unpublished_solution, None
        if frequency is None:
            return
        omega = 2.0 * math.pi * frequency
        if solution is None and self.reduced_sweep is None:
            harmonic = self._current_harmonic()   # kept by the current harmonic operators
            solution = None if harmonic is None else harmonic.last_solution()
        if solution is None:
            load, operators = self._harmonic_inputs()
            solution, _ = self._harmonic_solve(omega, load, operators)
        self._show_frequency_response(solution, omega)

    def _refuse_reduced(self, method) -> None:
        """Hook: ValueError for a reduced sweep `method` this solid cannot plan (checked before any assembly)."""

    # --- dimension hooks: _harmonic_pair(shear, bulk, loss, members, deviatoric=False) (the stiffness pair function),
    # _unit_group_stiffness(parts, indices, n_groups) (the group assembler), _refuse_frequency_moduli(),
    # _newton_layout() -> (held (n_dofs, c), active or None), _newton_assembler() (the tangent assembler),
    # _harmonic_inputs() -> (load, operators), _harmonic_solve(omega, load, operators, fields=True) -> (x, A x),
    # _current_harmonic(), _plan_reduced(omegas, method, load, operators, reduced), _clear_harmonic_plans(),
    # _show_frequency_response(solution, omega), _solid_dof_points() -> (n, d) points of the solid's dofs,
    # _mode_points() -> (n, d) points of every dof a MechanicalResonance.displacement holds,
    # _duffing_depth() -> (planar depth factor, per m of depth)
    def _refuse_frequency_moduli(self) -> None:
        """Hook: ValueError where the formulation is not linear in the moduli (triangles: plane stress)."""

    # --- linear buckling study hooks (model.solver_hooks.BucklingSolver; buckling.py) ----
    buckling_solve = None          # buckling.BucklingSolve of the last solve_buckling
    selected_buckling_mode = None  # 1-based buckling mode shown, None = another solution
    constant_initial_stress = False   # setting: the materials' initial stress is a constant load (buckling_loads)
    _coupled_inputs = ('fields.temperature_rise', 'fields.swelling_strain', 'fields.body_force_x',
                       'fields.body_force_y', '_coupled_traction')   # buckling_loads paths of the source slots

    def _empty_loads(self) -> dict:
        """SplitLoads hook: the inputs of a static solve, without a load (a crack's face pressure always scales)."""
        fields, system = self.fields, self.system
        inputs = {path: None for path in (*self._coupled_inputs, 'inertial_loads', '_host_inputs')}
        for name in ('temperature_rise_ext', *(path.split('.')[1] for path in self._coupled_inputs
                                               if path.startswith('fields.') and path != 'fields.swelling_strain')):
            inputs[f'fields.{name}'] = self.domain.xp.zeros_like(getattr(fields, name))
        # a later support of another feature puts its dofs' constant part back to 0 (system.hold, set_held_values)
        system.constant_held = np.zeros_like(system.held_values)
        return {**inputs, 'system.held_values': system.constant_held, '_body_force': np.zeros_like(self._body_force),
                '_tractions': [], '_pressures': self._no_pressures(), 'cracks': (), '_supports': [],
                '_time_followers': []}

    def _constant_geometric(self):
        """K_sigma of the static state of the constant loads alone (buckling_loads), None without any."""
        if not (self.splits_loads or self.constant_initial_stress):
            return None
        inputs = self.constant_load_inputs()
        if self.constant_coupled_loads:
            inputs.share(self._coupled_inputs)
        inputs.put('_host_inputs', None if self.constant_initial_stress else {'initial_stress': None})
        with inputs.active():
            self.system.solve(self._total_load())
            return self._static_geometric()

    def _no_pressures(self):
        """Hook: the empty value of _pressures."""
        return []

    def _static_geometric(self):
        """Hook: K_sigma of the linear static state in system.unknown."""
        raise NotImplementedError

    def solve_buckling(self, n_modes):
        """BucklingSolver hook: the static solve of every load (shown until a mode is selected; its K_sigma kept as
        the prestress of later pencils, as solve_static_state(True)), then up to n_modes smallest positive load factors
        of (K + lambda K_sigma) phi = 0 (K the elastic stiffness, supports homogeneous) -> buckling.BucklingSolve, kept
        as buckling_solve; with constant loads their state is solved first (on the same K factor) and the factors
        multiply the others (buckling_loads). ValueError where no linear static state exists (_buckling_refused,
        _static_refused)."""
        from .buckling import solve_buckling
        self.buckling_solve = None
        self.selected_buckling_mode = None
        self._refuse_mixed('a linear buckling study')
        self._refuse_connectors('a linear buckling study')
        refused = ('an electrostatic_transducer (its pull-in: electrostatic_pull_in study)'
                   if self.electrostatic_bias is not None else
                   'process steps' if self.process_steps is not None else self._buckling_refused())
        if refused:
            raise ValueError(f'{self._label()}: a linear buckling study is not available with {refused}')
        system = self.system
        if system.operator_dirty:
            self._assemble()
        static = self._static_refused()
        if static:
            raise ValueError(f'{self._label()}: linear buckling needs the static state of the loads, but {static} has '
                             'none: add supports that stop every rigid motion')
        constant = self._constant_geometric()
        self.solve_static_state(with_loads=True)
        geometric = self._prestress[1]
        # tetrahedra may keep the static K_ff factor for a modal pencil: the buckling factor is the eigen runtime's
        getattr(getattr(self, '_take_pencil_factor', lambda: None)(), 'release', lambda: None)()
        if geometric is None:
            raise ValueError(f'{self._label()}: linear buckling found no geometric stiffness of the static state')
        self.buckling_solve = solve_buckling(system.operator, geometric, system.free, system.components, n_modes,
                                             self.eigen_solver, constant=constant, label=self._label())
        return self.buckling_solve

    def _buckling_refused(self) -> str:
        """Hook: why the solid has no linear buckling study ('' when it has one)."""
        raise NotImplementedError

    def select_buckling_mode(self, number):
        """BucklingSolver hook: show buckling mode `number` (1-based): the peak-normalised shape (1 m), its strain and
        the stress of that shape (no thermal part or initial stress; the scale is arbitrary)."""
        if self.buckling_solve is None:
            raise ValueError(f'{self._label()}: no linear buckling solve yet')
        mode = self.buckling_solve.modes[number - 1]
        self.system.unknown = np.array(mode.displacement, dtype=np.float64).reshape(-1, self.system.components)
        self._show_buckling_shape()
        self._shows_mode, self._shows_harmonic = True, False
        self.selected_resonance = None
        self.selected_buckling_mode = number

    def _show_buckling_shape(self) -> None:
        """Hook: mark the outputs of the real system.unknown (a mode shape: no thermal part, static energy
        densities) pending."""
        raise NotImplementedError


@dataclass(frozen=True, eq=False)
class HarmonicOperators:
    """Host pieces of the frequency-response pencil of one assembly (the FEM solids' _build_harmonic_operators):
    `operator` the constant real part beyond the system K (None = the solver's pencil stiffness _pencil_stiffness;
    mixed: the saddle coupling + the constant groups' G0 D_g and pressure blocks, mixed_harmonic_operators), `loss` (or
    None), `mass`, `terms` (frequency_response.FrequencyTerm), `scale_terms` (SchurScaleTerm), `n_unknowns` (rows of the
    full vector: c n_u (+ n_p mixed, x = [u; p])), `pressure` (the mixed fem PressureSpace / PressureSpace3D, or None),
    `free` (bool over the unknowns, or over the columns of column_map) and `column_map` (None, the m = 1 axis ties,
    mixed: ties (+) the selection of the free pressure dofs), `groups` the viscoelastic.ViscoelasticGroup of the terms
    (mixed: every member, the pressure zones), `pressure_gauges` the pressure dofs held at 0 as the gauge of an enclosed
    incompressible region (touching incompressible groups are one region; int64, mixed) and `volume_checks` one
    (description, held u dofs int64, weights float64) per gauge: the region's summed coupling row 1^T B on the held
    displacements (check_held_volumes); mixed also `coupling` B (n_p, n_u), `pressure_masses` M_p,g and
    `pressure_free` (bool (n_p,), axis and gauge dofs False) as assembled, for the projected drives of
    drive_projection."""
    operator: object
    loss: object
    mass: object
    free: object
    n_unknowns: int
    column_map: object = None
    terms: tuple = ()
    scale_terms: tuple = ()
    pressure: object = None
    groups: tuple = ()
    pressure_gauges: object = ()
    volume_checks: tuple = ()
    coupling: object = None
    pressure_masses: tuple = ()
    pressure_free: object = None

    def drive_projection(self):
        """fem.elastic_drives.PressureProjection of the mixed pieces (a physics drive's mean normal stress projected
        onto the pressure space), None for the displacement formulation."""
        if self.pressure is None:
            return None
        from ...fem.elastic_drives import PressureProjection
        return PressureProjection(space=self.pressure, coupling=self.coupling, masses=tuple(self.pressure_masses),
                                  free=self.pressure_free)

    def check_held_volumes(self, fixed, label) -> None:
        """ValueError when the held displacements `fixed` (over every unknown, [u; p]) change the volume of an enclosed
        incompressible region: its pinned gauge drops the region's volume equation 1^T B u = 0, which the free
        displacements cannot meet (B^T 1 vanishes on them), so the system is solvable only when 1^T B u_held = 0;
        refused when |1^T B u_held| > HELD_VOLUME_TOLERANCE x sum |1^T B| |u_held| (per solve: the held entries
        only)."""
        for description, dofs, weights in self.volume_checks:
            held = np.asarray(fixed)[dofs]
            change = complex(weights @ held)
            scale = float(np.abs(weights) @ np.abs(held))
            if abs(change) > HELD_VOLUME_TOLERANCE * scale:
                raise ValueError(f'{label()}: the prescribed displacements change the volume of {description} by '
                                 f'{abs(change):.4g} (int div u dV, {abs(change) / scale:.3g} of the held motion '
                                 f'across its boundary, tolerance {HELD_VOLUME_TOLERANCE:g}): a liquid without bulk '
                                 'modulus enclosed by held displacements keeps its volume; prescribe a '
                                 'volume-preserving motion, free a displacement on its boundary or give it a '
                                 'bulk_modulus')

    def summary(self) -> str:
        """'' or '; mixed: N pressure dofs in K groups[ (G enclosed incompressible region(s): ...)]' and / or ';
        viscoelastic: N group(s), M frequency term(s)'."""
        text = ''
        if self.pressure is not None:
            text += f'; mixed: {self.pressure.n_dofs:,} pressure dofs in {self.pressure.n_groups} groups'
            if len(self.pressure_gauges):
                text += (f' ({len(self.pressure_gauges)} enclosed incompressible region(s), touching incompressible '
                         'groups counted as one: the pressure level of a liquid enclosed by held displacements is '
                         'free, p = 0 at one node of each)')
        if self.terms:
            text += f'; viscoelastic: {len(self.groups)} group(s), {len(self.terms)} frequency term(s)'
        return text


# |B^T 1| on the free displacements below this share of its largest value: the constant pressure of an incompressible
# region is a null vector of the saddle point (a liquid enclosed by held displacements; round-off ~1e-15 there)
_ENCLOSED_TOLERANCE = 1e-9
# |1^T B u_held| of an enclosed incompressible region relative to sum |1^T B| |u_held| above which its held
# displacements change its volume (HarmonicOperators.check_held_volumes): the exact-quadrature row sums
# leave round-off ~1e-15 for a volume-preserving motion (a rigid bead in a closed box)
HELD_VOLUME_TOLERANCE = 1e-9


def mixed_harmonic_operators(groups, deviatoric, coupling, pressure_masses, space, mass, displacement_free,
                             pressure_free, prolongation, label) -> HarmonicOperators:
    """HarmonicOperators of the mixed u-p frequency response (both FEM solids) in x = [u; p] (n = n_u + n_p) from the
    viscoelastic.ViscoelasticGroup of every member (the pressure zones, in index order), their unit-shear stiffness D_g
    (n_u, n_u), the coupling B (n_p, n_u) and pressure masses M_p,g (fem.mixed_elasticity), the space, the u mass,
    the free u dofs (bool (n_u,)), the free pressure dofs (bool (n_p,): the axis ones False at m >= 1) and the m = 1
    axis-tie prolongation (n_u, n_r) or None. A = [[sum_g G*_g D_g - w^2 M, -B^T], [-B, -sum_g M_p,g / K*_g]]
    (fem.mixed_elasticity header): constant groups folded into operator (G0 D_g, -Re(1 / K*) M_p,g) and loss (eta G0
    D_g, -Im(1 / K*) M_p,g), omega-dependent ones FrequencyTerms (G*_g D_g; -1 / K*_g M_p,g); an incompressible group's
    pressure block is 0 but kept in the pattern (stored zeros without a column map, else a FrequencyTerm of coefficient
    0: a congruence drops exact zeros); one SchurScaleTerm of B (the per-frequency Schur proxy sum_j B_pj^2 / d_j of
    the pressure rows, frequency_response). Column map: None (free = u free + pressure free) or block_diag(P,
    selection of the free pressure dofs) (free = every column). The gauges of enclosed incompressible regions
    (_pressure_gauges: over the union of the incompressible groups) are held at 0. ValueError for an incompressible
    region whose every coupled displacement is held."""
    import scipy.sparse
    from ...fem.assembly import pattern_sum
    from ...fem.mixed_elasticity import embedded, saddle_coupling
    from .frequency_response import FrequencyTerm, SchurScaleTerm
    groups = tuple(groups)
    n_p, n_u = coupling.shape
    if space.n_dofs != n_p or space.n_groups != len(groups) or len(deviatoric) != len(groups) \
            or len(pressure_masses) != len(groups) or any(group.index != index for index, group in enumerate(groups)):
        raise ValueError(f'{label()}: the mixed pieces disagree ({len(groups)} groups, {space.n_groups} pressure '
                         f'zones, {n_p} pressure dofs, B {coupling.shape})')
    n_total = n_u + n_p
    pressure_free = np.array(pressure_free, dtype=bool)
    gauges, volume_checks = _pressure_gauges(coupling, space,
                                             [group.index for group in groups if group.bulk.incompressible],
                                             pressure_free, np.asarray(displacement_free, dtype=bool), prolongation,
                                             label)
    pressure_free[gauges] = False
    if prolongation is None:
        column_map = None
        free = np.concatenate([np.asarray(displacement_free, dtype=bool), pressure_free])
    else:
        kept = np.flatnonzero(pressure_free)
        selection = scipy.sparse.csr_matrix((np.ones(kept.size), (kept, np.arange(kept.size))), shape=(n_p, kept.size))
        # the m = 1 column map (booked: definition_viscoelastic.viscoelastic_memory_items)
        column_map = scipy.sparse.block_diag((prolongation, selection), format='csr')
        free = np.ones(column_map.shape[1], dtype=bool)
    # the embedded blocks, scaled constant copies and pattern sums (booked:
    # definition_viscoelastic.viscoelastic_memory_items, 'mixed saddle-point blocks ...')
    constant = [saddle_coupling(coupling, n_u)]
    loss_parts, terms = [], []
    for group, shear_matrix, pressure_mass in zip(groups, deviatoric, pressure_masses):
        index, shear, bulk = group.index, group.shear, group.bulk
        shear_block = embedded(shear_matrix, n_total)
        if shear.frequency_dependent:
            terms.append(FrequencyTerm(shear_block, shear.at, f'G* of group {index}'))
        else:
            constant.append(shear.relaxed * shear_block)
            if shear.loss_factor:
                loss_parts.append((shear.relaxed * shear.loss_factor) * shear_block)
        pressure_block = embedded(pressure_mass, n_total, row_offset=n_u, column_offset=n_u)
        if bulk.frequency_dependent:
            terms.append(FrequencyTerm(pressure_block, _negative_compliance(bulk), f'-1 / K* of group {index}'))
        elif bulk.incompressible:   # 1 / K* = 0: the pressure diagonal stays stored (PARDISO symmetric types need it)
            if column_map is None:
                constant.append(pressure_block * 0.0)
            else:
                terms.append(FrequencyTerm(pressure_block, _zero_coefficient, f'incompressible group {index}'))
        else:
            compliance = bulk.compliance(0.0)   # constant: (1 - j eta) / (K0 (1 + eta^2))
            constant.append(-compliance.real * pressure_block)
            if compliance.imag:
                loss_parts.append(-compliance.imag * pressure_block)
    # the pressure rows' row scale: B embedded at the pressure rows / u columns, its Schur proxy taken per frequency
    # (frequency_response.SchurScaleTerm: a fixed modulus weight is (h / delta)^2 off in inertia-dominated cells;
    # booked: definition_viscoelastic 'mixed Schur row scale')
    scale_terms = (SchurScaleTerm(embedded(coupling, n_total, row_offset=n_u)),)
    return HarmonicOperators(pattern_sum(constant), pattern_sum(loss_parts) if loss_parts else None,
                             embedded(mass, n_total), free, n_total, column_map=column_map, terms=tuple(terms),
                             scale_terms=scale_terms, pressure=space, groups=groups,
                             pressure_gauges=np.asarray(gauges, dtype=np.int64), volume_checks=volume_checks,
                             coupling=coupling.tocsr(), pressure_masses=tuple(mass.tocsr() for mass in pressure_masses),
                             pressure_free=_read_only_mask(pressure_free))


def _read_only_mask(mask) -> np.ndarray:
    mask = np.array(mask, dtype=bool)
    mask.flags.writeable = False
    return mask


def _negative_compliance(law):
    """omega -> -1 / K*(omega) of a bulk ModulusLaw (the pressure block coefficient)."""
    return lambda omega: -law.compliance(omega)


def _zero_coefficient(omega) -> complex:
    """The coefficient of an incompressible group's pressure block (kept for its pattern)."""
    return 0j


def _pressure_gauges(coupling, space, incompressible, pressure_free, displacement_free, prolongation,
                     label) -> tuple:
    """(int64 pressure dofs held at 0, volume checks): one gauge per connected region of the UNION of the
    incompressible groups (fem.mixed_elasticity pressure_regions: groups touching at a mesh node are one region; its
    free dofs) whose constant pressure q = 1 is a null vector of the saddle point: B^T q vanishes on the free
    displacements (liquids enclosed by held displacements: int q div v dV is a boundary integral of v . n there, so the
    pressure level is undetermined; on an interface between two incompressible groups the terms of both cancel, since v
    is continuous there, so neither group alone is enclosed although the pair is; at an azimuthal order m >= 1 q is no
    cos(m phi) null vector and no region is pinned). The gauge is the region's dof farthest from its centroid (a wall
    far from the drive). Per gauge a volume check (description, held u dofs, B^T q there;
    HarmonicOperators.check_held_volumes): the pin drops the equation q^T B u = 0, which only the held displacements
    enter. ValueError for a region of one group whose every coupled displacement is held (no free displacement in an
    incompressible zone: its whole pressure block is singular)."""
    from ...fem.mixed_elasticity import pressure_regions
    gauges, checks = [], []
    if not incompressible:
        return np.zeros(0, dtype=np.int64), ()
    coupling = coupling.tocsr()
    if prolongation is None:
        free_rows = displacement_free

        def restricted(vector):
            return vector[displacement_free]
    else:
        prolongation = prolongation.tocsr()
        free_rows = np.diff(prolongation.indptr) > 0   # u dofs that some reduced column moves (ties included)

        def restricted(vector):
            return prolongation.T @ vector
    points = space.dof_points()

    def describe(region):
        groups = np.unique(np.searchsorted(space.offsets, region, side='right') - 1)
        low, high = points[region].min(axis=0), points[region].max(axis=0)
        where = ', '.join(f'{low[axis]:.4g} .. {high[axis]:.4g} m' for axis in range(low.size))
        return (f"the incompressible region of viscoelastic parameter group{'s' if groups.size > 1 else ''} "
                f"{', '.join(str(int(group)) for group in groups)} (no bulk modulus; {region.size} pressure dofs in "
                f'{where})')

    for group in incompressible:   # a pressure dof coupled to held displacements only is singular in any union
        for region in pressure_regions(space, [group]):
            region = region[pressure_free[region]]
            if not region.size:
                continue
            rows = coupling[region]
            if not free_rows[np.unique(rows.indices[np.abs(rows.data) > 0.0])].any():
                raise ValueError(f'{label()}: {describe(region)} has every displacement held, so its pressure is '
                                 'undetermined: give the held region a bulk_modulus or youngs_modulus, or leave a free '
                                 'displacement in it')
    for region in pressure_regions(space, incompressible):
        region = region[pressure_free[region]]
        if not region.size:
            continue
        force = np.asarray(coupling[region].sum(axis=0)).ravel()   # B^T q of q = 1 on the region
        scale = float(np.abs(force).max())
        residual = restricted(force)
        if scale > 0.0 and (not residual.size or float(np.abs(residual).max()) <= _ENCLOSED_TOLERANCE * scale):
            offsets = points[region] - points[region].mean(axis=0)
            gauges.append(int(region[np.argmax(np.sum(offsets ** 2, axis=1))]))
            held = np.flatnonzero(~free_rows & (force != 0.0))   # the region's boundary dofs (a few per node)
            checks.append((describe(region), held, force[held]))
    return np.asarray(gauges, dtype=np.int64), tuple(checks)


@dataclass(frozen=True, eq=False)
class SupportRegion:
    """Runtime object of a support feature: its name and held dofs (node-shaped backend bool, last axis the component)."""
    name: str
    dof_mask: object


class SolidMechanicsBase(PhysicsSolver):
    """Static elasticity on the physical window, one system solve per change. Subclasses set output_arrays /
    input_arrays / source_slots and supply _new_fields, _pml_copy_pairs, _assemble, _build_rhs, _write_outputs (window
    only: callers go through _show_outputs / _extend_into_pml), renderer."""

    name = 'solid'
    material_schema = MECHANICAL_SCHEMA
    output_arrays = ()
    input_arrays = ()
    source_slots = ()
    _unpublished_frequency = None   # [Hz] a frequency response solved without showing its fields (2D field policy)

    def _init_solid(self, system, domain) -> None:
        """Bind the window system (ElasticSystem / ElasticSystem3D) and prepare on the domain."""
        self.system = system
        self.domain = domain
        self.fields = None
        self.probes = []
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the mechanical arrays, allocate the window system and fields (clears supports and loads); assembly
        is deferred."""
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        self.system.prepare(domain)
        grid_shape = tuple(domain.materials.shape)
        if self.fields is None or getattr(self.fields, 'shape', None) != grid_shape:
            self.fields = self._new_fields(grid_shape)
        self._pml_copies = self._pml_copy_pairs()
        self._loads_dirty = True

    def finalize(self) -> None:
        """Assemble once (fails early on a solid region that can move as a rigid body)."""
        self._assemble()

    def materials_changed(self, names) -> None:
        names = set(names)
        if STIFFNESS_ARRAYS & names:
            self.system.operator_dirty = True
            self._loads_dirty = True   # the thermal load scales with lambda and mu
        if (EXPANSION_ARRAYS | PHOTOELASTIC_ARRAYS) & names:
            self._loads_dirty = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the stiffness, a support, a load or an input changed (always at the first call); probes
        sample after a re-solve and at every dt = inf call, never on unchanged time steps."""
        system = self.system
        quasi_static_step(t, dt, system.operator_dirty or self._loads_dirty or system.n_solves == 0, self._re_solve,
                          self._record_probes)

    def _re_solve(self):
        """Assembly when dirty, the load vector, one solve and the shown outputs."""
        if self.system.operator_dirty:
            self._assemble()
        self._build_rhs()
        self._solve_system()
        self._show_outputs()
        self._loads_dirty = False

    def _record_probes(self, t, replace_same_time) -> None:
        """Record every probe at time t from the output fields, a stress measure from the stress components at its cell
        (the 3D solid computes its outputs on read)."""
        record_reactions(self, t)
        fields = self.fields
        for probe in self.probes:
            if probe.field_component in STRESS_MEASURES_2D:
                cell = (probe.ix, probe.iy)
                probe.record_value(plane_measure(probe.field_component,
                                                 *(getattr(fields, name)[cell] for name in STRESS_COMPONENTS_2D)),
                                   t, replace_same_time)
            else:
                probe.record(fields, t, replace_same_time)

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        fields = self.fields
        materials = self.domain.materials
        state = {name: getattr(fields, name) for name in self.output_arrays + self.input_arrays}
        state.update({name: getattr(materials, name) for name in MATERIAL_STATE_ARRAYS})
        return state

    def inject_source(self, name: str, array) -> None:
        if name not in self.source_slots:
            raise ValueError(f"{self.system.label()} accepts sources {', '.join(self.source_slots)}; got '{name}'")
        xp = self.system.xp
        xp.copyto(getattr(self.fields, name), xp.asarray(array, dtype=DTYPE))
        self._loads_dirty = True

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ----------------
    def solution_state(self, materials=False) -> dict:
        """Host copies of every output and input field (full grid: the outputs are written eagerly per solve);
        materials: E / nu too. RuntimeError while a frequency response's last solve is unpublished."""
        _require_published(self._unpublished_frequency, self.system.label())
        state = {'fields': {name: host_copy(getattr(self.fields, name))
                            for name in self.output_arrays + self.input_arrays}}
        if materials:
            state['materials'] = {name: host_copy(getattr(self.domain.materials, name))
                                  for name in MATERIAL_STATE_ARRAYS}
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back in place (the loads stay as they are: no re-solve follows a read)."""
        for name, values in state['fields'].items():
            write_host_into(getattr(self.fields, name), values)
        for name, values in state.get('materials', {}).items():
            write_host_into(getattr(self.domain.materials, name), values)

    # --- solver settings and convergence record (the system holds them) -------

    @property
    def window(self):
        """Slices (x, y[, z]) of the physical window the displacement is solved on."""
        return self.system.window

    @property
    def precision(self) -> str:
        return self.system.precision

    @property
    def n_solves(self) -> int:
        return self.system.n_solves

    @property
    def last_iters(self) -> int:
        return self.system.last_iters

    @property
    def last_converged(self) -> bool:
        return self.system.last_converged

    @property
    def last_warning(self):
        """Message of the latest non-converged solve (never cleared), None before one."""
        return self.system.last_warning

    @property
    def n_unconverged(self) -> int:
        return self.system.n_unconverged

    # --- reactions, re-assembly, warm start -----------------------------------

    def reaction(self, region: SupportRegion) -> tuple:
        """Force components the support of `region` exerts on the solid in the last solve (sum of K u - f over its
        held dofs; a dof held by two supports counts in both): N/m in 2D, N in 3D."""
        return self.system.reaction(region.dof_mask)

    def rebuild_operator(self) -> None:
        """Re-assemble the stiffness, held-dof elimination, rigid-mode check and preconditioner."""
        self._assemble()

    def warm_start_fields(self) -> dict:
        """Host copy of the nodal displacement, to seed a build on the same mesh (sweep warm start)."""
        return {'u': np.array(to_host(self.system.unknown))}

    def seed_warm_start(self, fields) -> tuple:
        """Write warm_start_fields() of another build on the free dofs; no state slot is seeded (the outputs wait for
        the next solve)."""
        self.system.seed_unknown(fields['u'])
        return ()

    def error_indicator(self):
        """S7.7 hook: Kelly traction-jump eta^2 parts (2, *window), host float64, of the shown stresses
        across faces between solid elements, weighted 1 / c11 per element (2D; (r, z) faces ring-weighted)."""
        if self.domain.dimensions != 2 or getattr(self, '_stiffness', None) is None:
            raise NotImplementedError(f'{self.system.label()}: the traction-jump error indicator needs a solved 2D '
                                      'solid')
        system = self.system
        window = system.window
        stress_xx, stress_yy, stress_xy = (np.asarray(to_host(getattr(self.fields, name)[window]), dtype=np.float64)
                                           for name in ('stress_xx', 'stress_yy', 'stress_xy'))
        solid = np.asarray(to_host(self._solid), dtype=bool)
        dx, dy = system.dx_window[:, None], system.dy_window[None, :]
        if system.axisymmetric:   # ring faces: r_face dz (x faces), r_c dr (y faces); 2 pi drops out
            r_nodes = system.r_nodes
            x_area, y_area = r_nodes[1:-1, None] * dy, 0.5 * (r_nodes[:-1] + r_nodes[1:])[:, None] * dx
        else:
            x_area, y_area = dy, dx
        stiffness_scale = compliance(to_host(self._stiffness.values['c11']))
        return face_jump_indicator((stress_xx, stress_xy), (stress_xy, stress_yy), solid[:-1, :] & solid[1:, :],
                                   solid[:, :-1] & solid[:, 1:], dx, dy, x_area, y_area, stiffness_scale,
                                   stiffness_scale)

    # --- shared internals -----------------------------------------------------

    def _show_outputs(self, thermal=True) -> None:
        """_write_outputs (window only), then _extend_into_pml."""
        self._write_outputs(thermal=thermal)
        self._extend_into_pml()

    def _extend_into_pml(self) -> None:
        """Edge-extend the window outputs into the PML ring (after every output write)."""
        for destination, source in self._pml_copies:   # in order: later 3D axes span the extended earlier ones
            self.system.xp.copyto(destination, source)

    def _solve_system(self):
        """The static solve of step (the system's PCG; the 2D piezoelectric solid overrides it)."""
        self.system.solve()

    def _element_lame(self):
        """(lambda, mu, solid) per window element in the solve dtype: void cells (youngs_modulus <= 0) get lambda = mu
        = 0; ValueError for a poisson_ratio outside (-1, 0.5) in a solid cell."""
        materials, system = self.domain.materials, self.system
        youngs_modulus = materials.youngs_modulus[system.window].astype(system.dtype)   # fresh copies
        poisson_ratio = materials.poisson_ratio[system.window].astype(system.dtype)
        solid = youngs_modulus > 0
        out_of_range = solid & ((poisson_ratio <= -1.0) | (poisson_ratio >= 0.5))
        if bool(out_of_range.any()):
            raise ValueError(f"{system.label()}: poisson_ratio must lie in (-1, 0.5) in every cell with youngs_modulus "
                             f"> 0; found values from {float(poisson_ratio[solid].min()):.6g} to "
                             f"{float(poisson_ratio[solid].max()):.6g}")
        del out_of_range
        system.xp.multiply(youngs_modulus, solid, out=youngs_modulus)
        system.xp.multiply(poisson_ratio, solid, out=poisson_ratio)
        lame_lambda, mu = lame_coefficients(youngs_modulus, poisson_ratio)
        return lame_lambda, mu, solid
