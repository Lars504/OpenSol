"""Shared base of the H-formulation transient solvers (magnetic_fields_h_transient on triangles, h_formulation, and
magnetic_fields_h_transient_3d on tetrahedra, h_formulation3d): HTransientBase (the step / sub-step driver over
core.sub_steps.SubStepLoop, held values and drawn currents, the drive of an applied field along periodic cuts, the Kim
J_c lag, the saturable and hysteretic terms, probes, counters) and NewtonExits, the one convergence rule of both
Newton loops (h_formulation module docstring: max-norm and energy-norm exits; a coupled step ends only on the settled
circuit test) with its iteration-log stream. A subclass keeps its own discretisation, Newton loop body, operator and
fields. check_conducting (a conductor of which only a part conducts: a warning through core.model_check) also serves the
A-formulation transients solver_transient_fem and solver_transient_fem3d.

Linear permanent magnets (remanence arrays): B = mu H + s(t) B_r, so the flux functional is b = M h + s L, L_e = int B_r
. W_e dV (_bind_remanence; exact: the element mean of W_e). A step solves (c0 b - b_hist) / dt + curl E = 0 with b the
total one: L joins the right-hand side, the operator stays, and a constant s L drops out of the step. So the magnets act
through the state the run starts from (magnet_start):
- 'magnetized': s = 1 from the start, h = the static field of the magnets without any current (_magnet_start): h = Q y,
  Q the discrete gradients of the window nodes that keep every held edge at 0 and the periodic ties (_curl_free_basis),
  Q^T (M h + b_sat(h) + L) = 0: weakly div B = 0. b_hist is then the b of that state, a rest state of the step exactly.
  Conductors and superconductors hold the flux of the magnets without currents (field cooled); the applied field, the
  currents and the circuit start from 0 on top of it.
- 'ramped': h = 0, B = 0 at the start, s = sin^2(pi t / (2 magnet_ramp_time)): the magnets are magnetised in place and
  the changing flux induces currents (zero-field cooled). No unramped start exists: a jump of s in the first step would
  induce the current sheets of that step's length.
B_r that changes during the run (heat_T, a parameter) keeps the committed b, so its dB_r/dt induces E as well.
Energy: the stored density of a magnet is (1/2) mu H^2 = int H d(B - s B_r); the rest of H . dB, -h . (c0 R - R_hist)
with R = s L (_magnetising_work: what magnetises the magnet), counts as input, so the energy balance stays exact.
Beside Jiles-Atherton iron (h_hysteresis) only 'ramped' runs: the static start knows no field history. A
magnetized start books its stored energy as input: the work of an infinitely slow ramp without currents (h . b = 0 along
it)."""
import math
from types import SimpleNamespace

import numpy as np

from ...core.backend import to_host
from ...core.iteration_log import IterationStream, active_log
from ...core.mirror import touch_factor
from ...core.model_check import model_check_of
from ...core.solver_base import SUB_STEPS, PhysicsSolver
from ...core.sub_steps import (FieldNotConverged, SubStepLoop, change_time_step, check_step_control, controller_at,
                               start_controller)
from ...core.time_stepping import bdf_local_error, error_norm
from ...fem.assembly import scatter_local
from .circuit import RecycledFactor
from .hysteresis import JA_PARAMETERS
from .materials import SATURATION_ARRAY
from .saturation import bh_curve
from .superconductor import current_ratio, step_laws
from .waveforms import Waveform, common_period

CONVERGED = 'converged'   # NewtonExits: the step's Newton loop ends
RETRY = 'retry'           # NewtonExits: a coupled step takes another iteration (only the circuit test may end it)
MAGNET_STARTS = ('magnetized', 'ramped')   # what permanent magnets do at the start of a run (module header)
DEFAULT_MAGNET_RAMP_TIME = 1e-2   # s, 'ramped' (= definition_h)
HYSTERESIS_ENERGY = 'hysteresis_energy'    # scalar beside h_formulation.ENERGY_NAMES
OVERCURRENT_FIELD = 10.0  # E / E_c above which a stopped run names the superconductor's current as the cause
SPAN_TOLERANCE = 1e-6     # x the longest held-edge extent [m]: a held edge shorter along an axis is normal to it


def check_conducting(solver, what, conducting, condition, consequence) -> None:
    """The conducting (bool per element) share of a conductor: ValueError when no element conducts, a warning
    (consequence) when only some do; condition: what makes an element conduct."""
    if conducting.all():
        return
    if not conducting.any():
        raise ValueError(f'{what} has no element with {condition}: nothing there can carry its current')
    model_check_of(solver.domain).warn(
        f'{what}: {int(conducting.size - conducting.sum())} of its {conducting.size} elements are without {condition}',
        consequence, key=(what, 'conducting'))


def row_labels(keys) -> tuple:
    """(int labels (n,), count) of the connected components of rows of non-negative int keys (n, k): rows sharing a key
    are connected."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    rows, width = keys.shape
    if rows == 0:
        return np.zeros(0, dtype=np.int64), 0
    incidence = csr_matrix((np.ones(keys.size), keys.ravel(), np.arange(0, keys.size + 1, width)))
    count, labels = connected_components(incidence @ incidence.T, directed=False)
    return labels, count


def tie_offsets(count, first, second, jumps) -> tuple:
    """(offsets o (count, k), bool (k,)) with o[first] - o[second] = jumps (r, k) along every relation between `count`
    items; False for a column that no offsets satisfy (relations closing a loop with a net jump). Level by level from
    one item per connected component."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    graph = csr_matrix((np.ones(first.size), (first, second)), shape=(count, count))
    known = np.zeros(count, dtype=bool)
    known[np.unique(connected_components(graph, directed=False)[1], return_index=True)[1]] = True
    offsets = np.zeros((count, jumps.shape[1]))
    moved = True
    while moved:
        moved = False
        for item, neighbour, sign in ((first, second, 1.0), (second, first, -1.0)):
            reached = known[neighbour] & ~known[item]
            if reached.any():
                offsets[item[reached]] = offsets[neighbour[reached]] + sign * jumps[reached]
                known[item[reached]] = True
                moved = True
    return offsets, np.abs(offsets[first] - offsets[second] - jumps).max(axis=0, initial=0.0) < 0.5


def cut_faces(entry) -> str:
    """'x_hi/x_lo' of a (condition, destination, source) entry of _translations."""
    return '/'.join(sorted(entry[0].faces))


class NewtonExits:
    """Convergence rule of one H-formulation Newton loop (one step attempt): `coupled(iteration, size, values,
    settled)` judges a circuit-coupled linearised step, `full_step(iteration, size, values)` the max-norm exit of a
    Newton update (its full step is taken on CONVERGED and RETRY), `energy_floor(descent)` the round-off exit in the
    energy norm (the update is dropped on RETRY). Relative sizes are logged in the iteration log (nonlinear models)."""

    def __init__(self, solver, coupled):
        self.coupled = bool(coupled)
        self.tolerance = solver.tolerance
        self.nonlinear = solver._nonlinear
        self.first_descent = None   # |dPhi/dalpha(0)| of the first Newton update: the energy-norm scale of the step
        self.log = active_log() if self.nonlinear else None
        self.stream = None
        if self.log is not None:
            hysteretic = solver._hysteresis is not None   # (its elements join the saturating ones in _saturable)
            curves = solver._saturable is not None and not (hysteretic and len(solver._saturable.parts) == 1)
            task = ' and '.join(text for text, present in (('the E-J power law', solver._superconducting),
                                                           ('the saturation curves', curves),
                                                           ('the Jiles-Atherton hysteresis', hysteretic)) if present)
            self.stream = IterationStream(f'{solver.name}/newton', solver.name, f'solving one time step of {task}',
                                          'Newton with a line search on the residual along the update' if hysteretic
                                          else 'Newton with an exact line search on the step functional',
                                          'largest edge change / largest |h|', tolerance=self.tolerance,
                                          solve_label='time step')

    @staticmethod
    def relative(size, values) -> float:
        """size / max |h| (a Python float: a zero state reads inf, no numpy warning)."""
        return size / max(float(np.abs(values).max(initial=0.0)), float(np.finfo(np.float64).tiny))

    def coupled_step(self, iteration, size, values, settled) -> bool:
        """The coupled step (circuit closed) ends the loop: a linear field (one coupled solve is exact) or a step
        within the tolerance with the circuit currents settled."""
        relative = self.relative(size, values)
        if self.log is not None:
            self.log.add(self.stream, iteration, relative)
        return not self.nonlinear or (settled and relative <= self.tolerance)

    def full_step(self, iteration, size, values):
        """CONVERGED / RETRY (take the full update; coupled: the circuit test decides) when the update is within the
        tolerance or the field is linear (Phi quadratic: the full step is its minimum), else None."""
        relative = self.relative(size, values)
        if self.log is not None and not self.coupled:
            self.log.add(self.stream, iteration, relative)
        if relative <= self.tolerance or not self.nonlinear:
            return RETRY if self.coupled else CONVERGED
        return None

    def energy_floor(self, descent):
        """CONVERGED / RETRY (drop the round-off update; coupled: the circuit test decides) when the update's descent
        dPhi/dalpha(0) = `descent` is no longer negative and below tolerance^2 of the first update's (converged in the
        energy norm: h_formulation module docstring), else None."""
        if self.first_descent is None:
            self.first_descent = abs(descent)
            return None
        if not descent < 0.0 and abs(descent) <= self.tolerance ** 2 * self.first_descent:
            return RETRY if self.coupled else CONVERGED
        return None


class HTransientBase(SubStepLoop, PhysicsSolver):
    """What the 2D and 3D H-formulation solvers share (module header). The subclass provides the attributes the
    methods read (conductors, superconductors, external, circuit, probes, _held / profiles, _history, _flux, _mass,
    _saturable, _mean_flux, _element_values, counters) and _build / _attempt / _accept, for periodic conditions also
    _periodic_conditions, _translations, _natural_on, _cut_integral, _through_bodies and THROUGH_BODIES_REMEDY; for
    hysteretic elements _mass_points and _tied_edges; for permanent magnets (module header) remanence_arrays,
    _mean_operator, _set_fields, _edge_ends, _tied_edges and _static_search.

    History: [(t, h, lift factor, b, s L)] newest first, b = M h + sum_q w_q W . B(H_q) + s L (n_dofs) the flux
    functional int B . W_e dV of the committed step under the permeability it was solved with (_flux: the latest), s L
    its remanence part (_remanent; None without magnets). The BDF history combines b, never the current M with an old h,
    so a step conserves B when mu or the remanence changes between steps (materials_changed -> _build)."""

    long_step = SUB_STEPS   # every step runs the sub-step loop, also without a circuit
    remanence_arrays = ()   # material arrays of B_r per axis (subclass)
    _hysteresis = None      # h_hysteresis.HystereticMass, the last part of _saturable (its state survives a rebuild)

    def finalize(self) -> None:
        """Materials, regions, held edges, conductor constraints and the operator pattern now (bad inputs fail before
        the first step); a conductor with drive 'circuit' that no external circuit names is an error."""
        self._refuse_unbound_conductors()
        check_step_control(self, needs_circuit=False)
        self._build()
        if self._start_pending:
            self._magnet_start()

    def transport_regions(self) -> list:
        """The conductors of features of their own (the 2D type: and its windings)."""
        return self.conductors

    def _refuse_unbound_conductors(self) -> None:
        """ValueError for conductors with drive 'circuit' that no external circuit names (magnetic_fields_h_ac too)."""
        unbound = [conductor.name for conductor in self.transport_regions()
                   if conductor.drive == 'circuit' and (self.circuit is None or not self.circuit.drives(conductor))]
        if unbound:
            raise ValueError(f"{self._label()}: conductor(s) {', '.join(unbound)} have drive 'circuit' but no "
                             'external_circuit feature names them')

    def solve_start(self, t) -> None:
        """The static field of magnetized magnets; else the run starts from rest."""
        if not self._built:   # materials changed since finalize: whether the start is out of date shows in the build
            self._build()
        if self._start_pending:
            self._magnet_start()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """One step over [t, t + dt] in controller sub-steps (fields, probes and conductor values belong to t + dt); dt
        None / inf: only a probe sample at t (end-of-run flush)."""
        t = 0.0 if t is None else float(t)
        if dt is None or not math.isfinite(dt):
            self._record_probes(t)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a step needs dt > 0, got {dt}')
        if not self._built:
            self._build()
        if self._start_pending:   # after reset_records, or materials changed before the first step
            self._magnet_start()
        if self.n_steps == 0 and self.magnet_ramp is not None and self._remanence_load is not None and t > 0.0:
            raise ValueError(f'{self._label()}: the first step starts at t = {t:.9g} s, but the ramp of the permanent '
                             'magnets runs from t = 0: they would jump to a part of their remanence. Start the study '
                             "at t = 0, or use magnet_start 'magnetized'")
        self._advance(t, t + float(dt))
        self._record_probes(t + float(dt))

    variable_time_step = True

    def set_time_step(self, time_step) -> None:
        change_time_step(self, time_step)

    def dt_limit(self) -> float:
        return self.time_step

    @property
    def n_solves(self) -> int:
        return self.n_steps

    @property
    def window_mirror_factor(self) -> float:
        """2 per model mirror plane times the periodic copies (sector_factor): the window reaches every plane and is
        one of the copies, so its energies and losses count each image."""
        return touch_factor(self.mirror_faces, self.mirror_faces) * self.sector_factor

    def work_counters(self) -> dict:
        counters = {'solves': self.n_steps, 'newton_iterations': self._newton_iterations,
                    'line_search_evaluations': self._line_search_evaluations}
        if self._controller is not None:
            counters.update({f'sub_step_{name}': value for name, value in self._controller.counters().items()})
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated anhysteretic B-H curve (saturation.bh_curve rules) on the masked window elements: isotropic B =
        mu(|H|) H, mu_dc ignored there; a later curve wins shared elements. False when the mask covers no window
        element."""
        curve = bh_curve(rows)
        elements = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not elements.any():
            return False
        self._bh_curves.append((elements, curve))
        self._built = False
        return True

    # --- time stepping (core.sub_steps.SubStepLoop) -----------------------------------------------------------------
    def _advance(self, t, t_end) -> None:
        """Sub-steps from t to t_end (core.sub_steps.SubStepLoop: max_step = time_step, adaptive on the dt ladder; a
        field or circuit Newton failure retakes shorter, adaptive steps judged on bdf_local_error of h and, with an
        external circuit, its error_norm; the first step from rest is accepted unjudged and followed by a restart;
        with an external circuit the steps land on its breakpoints and switching events). A new controller starts at
        the circuit's committed time (bitwise: stage times land exactly) with the history of h reset to that point."""
        if not controller_at(self._controller, t):
            self._controller = start_controller(t, self.circuit, self.time_scheme, self.time_step,
                                                self.adaptive_time_step, self._label())
            self._history = [(self._controller.t, self.values.copy(), self._lift_factor, self._flux,
                              self._remanent)]
        try:
            self._run_sub_steps(self._controller, t_end)
        except RuntimeError as error:
            cause = self._overcurrent(self._controller.t)
            if cause:
                raise RuntimeError(f'{error}. {cause}') from error
            raise

    def _overcurrent(self, time) -> str:
        """The likely cause of a stopped run: the superconducting element without a normal_resistivity furthest above
        J_c at the accepted currents (E > OVERCURRENT_FIELD E_c there: the power law carries no more), else ''."""
        if not any(region.normal_resistivity is None for region in self.superconductors):
            return ''
        critical = self._critical(time)
        fields = [self._element_values[name] for name in ('J_x', 'J_y', 'J_z') if name in self._element_values]
        ratio = current_ratio(np.sqrt(sum(values[self.elements[self._sc_positions]] ** 2 for values in fields)),
                              critical)
        if self._sc_normal is not None:
            ratio = np.where(np.isfinite(self._sc_normal), 0.0, ratio)
        worst = int(np.argmax(ratio))
        if ratio[worst] <= 1.0 or ratio[worst] ** self._sc_index[worst] <= OVERCURRENT_FIELD:
            return ''
        position = self._sc_positions[worst]
        region = self.superconductors[self._sc_owner[worst]]
        place = ', '.join(f'{value:.4g}' for value in self._centroids[position])
        states = ''
        if region.names is not None and region.names.references:
            column = int(np.searchsorted(region.names.elements, self.elements[position]))
            states = ', ' + ', '.join(f'{name} = {values[column]:.5g}' for name, values in
                                      zip(region.names.references, region.names.inputs))
        return (f"Cause: superconductor '{region.name}' carries more than its critical current: |J| = "
                f'{ratio[worst]:.4g} J_c at ({place}) m, t = {time:.6g} s (J_c = {critical[worst]:.4g} A/m^2{states}), '
                'and has no normal_resistivity, so the power law must take all of it and its field grows without '
                'bound. Set normal_resistivity (the normal state or the stabiliser): it carries what exceeds J_c')

    def _sub_step_error(self, attempt, previous, order) -> float:
        norm = self._step_error(attempt, order)
        if self.circuit is not None:
            norm = max(norm, self.circuit.error_norm(rtol=self.time_tolerance))
        return norm

    def _sub_step_restarted(self) -> None:
        self._history = self._history[:1]

    def _sub_step_accepted(self, attempt, restart) -> None:
        if restart:
            self._history = self._history[:1]

    def _discard(self, attempt) -> None:
        """Drop an _attempt (rejected or retaken): the circuit's pending step, the conductors' circuit currents back to
        the committed ones."""
        if self.circuit is not None:
            self.circuit.discard()
        for conductor, current in zip(self.conductors, attempt.saved):
            conductor.circuit_current = current

    def _step_error(self, attempt, order) -> float:
        times = [attempt.time] + [entry[0] for entry in self._history]
        values = [attempt.values] + [entry[1] for entry in self._history]
        error = bdf_local_error(order, times[:4], values[:4])
        peak = max(self._peak, float(np.abs(attempt.values).max(initial=0.0)))
        return error_norm(error, attempt.values, values[1], rtol=self.time_tolerance,
                          atol=self.time_tolerance * max(peak, np.finfo(np.float64).tiny))

    # --- drives and laws --------------------------------------------------------------------------------------------
    def _held_values(self, time, circuit=True) -> np.ndarray:
        """Held edge values at `time`: the applied field and the conductors' line-field profiles (circuit False: without
        the conductors of drive 'circuit', whose current is their latest circuit current)."""
        values = np.zeros(self._held.size)
        if self.external is not None:
            values += self.external.factor(time) * self._external_profile
        for conductor, profile in zip(self.conductors, self._conductor_profiles):
            if circuit or conductor.drive != 'circuit':
                values += conductor.prescribed(time) * profile
        return values

    def _drawn_currents(self, time) -> np.ndarray:
        """Current of each conductor's drawn part [A] at `time` (drive 'circuit': its latest circuit current)."""
        return np.array([conductor.prescribed(time) for conductor in self.conductors])

    def field_law_inputs_changed(self) -> None:
        """State fields of other physics a superconductor's law reads were re-set: each step reads them anew."""

    def _critical(self, time) -> np.ndarray:
        """J_c per superconducting element for the step to `time`, at the latest accepted element-mean B (one step lag);
        sets the step's n and rho_n (_sc_index, _sc_normal) beside it. A step's J_ratio divides by the J_c it was
        solved with (its `critical`), never by this after _set_fields moved B on."""
        if not self.superconductors:
            return np.zeros(0)
        critical, self._sc_index, self._sc_normal = step_laws(self.superconductors, self._sc_owner,
                                                              self._mean_flux[self._sc_positions], time)
        return critical

    @staticmethod
    def _stiffened(before, after) -> bool:
        """True when the superconductors' resistivity at the state moved onto new currents is far above the one the
        tangent was built with: its Newton step would overshoot by orders of magnitude."""
        return bool(before is not None and before.size) and float(after.max()) > 10.0 * float(before.max())

    def _factor_solve(self, matrix, rhs, revision, reference=0.0, block=False):
        """RecycledFactor.solve (block: solve_block of the columns of rhs); a tangent that is singular in
        double precision (|J| >> J_c: the power law outweighs the mass by more than 1e16) has the step retaken
        shorter."""
        try:
            if block:
                return self._factor.solve_block(matrix, rhs, revision)
            return self._factor.solve(matrix, rhs, revision, reference=reference)
        except (RuntimeError, ZeroDivisionError) as error:
            if not self._nonlinear or not (isinstance(error, ZeroDivisionError) or 'singular' in str(error).lower()):
                raise
            raise FieldNotConverged(f'{self._label()}: singular tangent ({error}): a shorter step') from error

    def _solve_multipliers(self, schur, rhs) -> np.ndarray:
        """Schur solve of the current constraints; a singular matrix (the power law overflowed: |J| >> J_c) has the
        step retaken shorter."""
        try:
            return np.linalg.solve(schur, rhs)
        except np.linalg.LinAlgError as error:
            raise FieldNotConverged(f'{self._label()}: singular current constraints (|J| >> J_c): a shorter '
                                    'step') from error

    def _magnetic(self, values):
        """(point H, the law there (h_saturation.CurvePoints; beside hysteretic elements h_hysteresis.JoinedPoints: a
        trial from the accepted state), sum_q w_q W . B per element (p, k)) of the saturable elements at h (their part
        of the flux functional b); None without them."""
        mass = self._saturable
        if mass is None:
            return None
        field = mass.field(values)
        terms = mass.terms(field)
        return field, terms, mass.forces(terms.flux)

    def _saturable_step(self, magnetic):
        """Of the converged _magnetic: (stored energy: int H dB, of hysteretic elements h_hysteresis' state function W,
        b of the saturable elements (n_dofs), element-mean B); None without them."""
        if magnetic is None:
            return None
        field, terms, forces = magnetic
        mass = self._saturable
        return (mass.stored_energy(field, terms), scatter_local(self.values.size, mass.dofs, forces),
                mass.mean_flux(terms))

    # --- Jiles-Atherton hysteresis (h_hysteresis) ---------------------------------------------------------------------
    def _set_hysteresis_model(self, model) -> None:
        from .h_hysteresis import HYSTERESIS_MODELS   # lazy: h_common also serves the A-formulation transients
        if model not in HYSTERESIS_MODELS:
            raise ValueError(f'{self.type_label}: hysteresis_model must be one of {HYSTERESIS_MODELS}, got {model!r}')
        self.hysteresis_model = model

    def _bind_hysteresis(self, hidden) -> None:
        """_hysteresis: the HystereticMass of the window elements with ja_ms > 0 at the points of the Whitney mass
        (_mass_points; their mu_dc is unused), joined with the saturating elements in _saturable; None without one. Once
        stepped it is kept with its state (the ja_* arrays may not change: _ja_changed). ValueError beside a saturating
        curve; elements in the infinite-element layer or beyond it (hidden: their positions or mask) are refused,
        overridden they are air. After _bind_saturable."""
        from .h_hysteresis import HystereticMass, JoinedMass   # lazy: as _set_hysteresis_model
        names = self.domain.materials.property_names()
        if not self.n_steps:
            self._hysteresis = None
            strength = self._host_material('ja_ms') if 'ja_ms' in names else np.zeros(self.elements.size)
            if not np.isfinite(strength).all():
                raise ValueError(f'{self._label()}: ja_ms must be finite in every window element')
            if (strength[hidden] > 0.0).any():
                model_check_of(self.domain).refuse(
                    f'{self._label()}: a hysteretic material (ja_ms) reaches the infinite-element layer or the '
                    'elements beyond it: the layer is linear air; keep it inside', 'the part in the layer or beyond '
                    'it is taken as air: the field it would draw outside the modelled region is missing')
                strength[hidden] = 0.0
            positions = np.flatnonzero(strength > 0.0)
            if positions.size:
                parameters = [self._host_material(name)[positions] if name in names else np.zeros(positions.size)
                              for name in JA_PARAMETERS]
                self._hysteresis = HystereticMass(positions, self._element_dofs[positions],
                                                  *self._mass_points(positions), parameters, self.hysteresis_model,
                                                  f'{self._label()} Jiles-Atherton')
        if self._hysteresis is None:
            return
        positions = self._hysteresis.positions
        saturating = (SATURATION_ARRAY in names and (self._host_material(SATURATION_ARRAY)[positions] > 0.0).any())
        if saturating or (self._saturable is not None and np.isin(positions, self._saturable.positions).any()):
            raise ValueError(f'{self._label()}: an element has both ja_ms and a saturation (saturation_polarization or '
                             'bh_curve): the hysteresis model saturates itself, remove the curve')
        turned = any(condition.symmetry.kind == 'rotation' and abs(math.sin(2.0 * condition.symmetry.angle)) > 1e-9
                     for condition, *_ in self._tied_edges())
        if turned and self.hysteresis_model == 'component':
            model_check_of(self.domain).warn(
                f"{self._label()}: hysteresis_model 'component' beside a rotational sector whose angle is no multiple "
                'of 90 deg', 'the law along the coordinate axes is another one in the turned copies, so the sector is '
                "no part of one full model; use hysteresis_model 'vector' (isotropic)",
                key=(self.name, 'component hysteresis in a sector'))
        parts = (self._hysteresis,) if self._saturable is None else (self._saturable, self._hysteresis)
        self._saturable = JoinedMass(parts)

    def _ja_changed(self, names) -> None:
        """materials_changed: Jiles-Atherton arrays rebind before the first step, a ValueError after it."""
        if set(names) & set(JA_PARAMETERS):
            if self.n_steps:
                raise ValueError(f'{self._label()}: Jiles-Atherton parameters cannot change during a run (the '
                                 'hysteresis state would lose its meaning)')
            self._built = False

    def _rest_hysteresis(self) -> None:
        """The demagnetised state (_rest)."""
        if self._hysteresis is not None:
            self._hysteresis.law.reset()

    def _hysteresis_state(self):
        """The accepted JAFieldState for solution_state (its arrays are never written in place); None without
        hysteretic elements."""
        return None if self._hysteresis is None else self._hysteresis.law.state

    def _restore_hysteresis(self, state) -> None:
        """restore_solution: the _hysteresis_state of the solution state `state`; ValueError when its hysteretic
        elements are not this run's. Before n_steps is restored (an unbuilt solver binds its elements here)."""
        hysteresis = state.get('hysteresis')
        if hysteresis is not None and self._hysteresis is None and not self._built:
            self._build()   # binds the hysteretic elements the state belongs to
        if hysteresis is None and self._hysteresis is not None and state['n_steps'] == 0:   # saved before the build
            self._hysteresis.law.reset()
        elif ((hysteresis is None) != (self._hysteresis is None)
              or (hysteresis is not None and hysteresis.field.shape != self._hysteresis.law.state.field.shape)):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their hysteretic elements')
        if hysteresis is not None:
            self._hysteresis.law.accept(hysteresis)

    def _pending_hysteresis(self, magnetic):
        """Of the converged _magnetic: the hysteretic elements' (end state, loss per element [J per depth unit]) for
        _accept_hysteresis; None without them."""
        return None if self._hysteresis is None else self._hysteresis.pending(magnetic[1].parts[-1])

    def _accept_hysteresis(self, pending, measure) -> float:
        """Commits the Jiles-Atherton trial of an accepted step: the state, its loss into hysteresis_energy and the heat
        port's window (measure: the element weights); returns that loss, which leaves the work H . dB (0 without
        hysteretic elements)."""
        if pending is None:
            return 0.0
        state, lost = pending
        self._hysteresis.law.accept(state)
        positions = self._hysteresis.positions
        self._loss_energy[positions] += lost / measure[positions]
        total = float(lost.sum())
        self._energies[HYSTERESIS_ENERGY] += total
        return total

    def _drive_rate(self, time, scale, lift_history) -> tuple:
        """(f, BDF rate of f) of the external field when it enters as a load (the lift of an infinite-element layer, the
        E jump on periodic cuts), (0, 0) otherwise; lift_history = w_n f_n + w_prev f_n-1 over dt, f = 0 at rest."""
        if self._lift_unit is None and self._cut_load is None:
            return 0.0, 0.0
        factor = self.external.factor(time)
        return factor, scale * factor - lift_history

    # --- permanent magnets (module header) --------------------------------------------------------------------------
    def _set_magnet_start(self, magnet_start, magnet_ramp_time) -> None:
        """Checks and keeps the start setting: magnet_ramp (the Waveform s(t); None: magnetized from the start)."""
        if magnet_start not in MAGNET_STARTS:
            raise ValueError(f'{self.type_label}: magnet_start must be one of {MAGNET_STARTS}, got {magnet_start!r}')
        self.magnet_ramp = None
        if magnet_start == 'ramped':
            if not (math.isfinite(magnet_ramp_time) and magnet_ramp_time > 0.0):
                raise ValueError(f"{self.type_label}: magnet_start 'ramped' needs a finite magnet_ramp_time > 0 s, got "
                                 f'{magnet_ramp_time}')
            self.magnet_ramp = Waveform('constant', ramp_time=float(magnet_ramp_time))
        self.magnet_start = magnet_start

    def _rest_magnets(self) -> None:
        """Rest state of the magnets (_rest): no remanence committed, the static start due with magnetized magnets."""
        self._remanent = None         # s L of the committed state
        self._start_pending = self._remanence_load is not None and self.magnet_ramp is None

    def _remanence_present(self) -> tuple:
        """The remanence arrays the materials of this model carry."""
        present = self.domain.materials.property_names()
        return tuple(name for name in self.remanence_arrays if name in present)

    def _bind_remanence(self, measure, hidden) -> None:
        """_remanence (positions (p,), B_r (p, axes)) of the magnet elements and _remanence_load L_e = int B_r . W_e dV
        (n_dofs), both None without a magnet, of the build's materials (measure: the element weights of the integrals;
        hidden: positions in an infinite-element layer or beyond it, where a magnet is refused, overridden left out);
        after _bind_saturable and _bind_held. Before the first step the static start is due again."""
        self._remanence = self._remanence_load = None
        present = self._remanence_present()
        if present:
            strength = np.stack([self._host_material(name) if name in present else np.zeros(self.elements.size)
                                 for name in self.remanence_arrays], axis=1)
            if not np.isfinite(strength).all():
                raise ValueError(f'{self._label()}: the remanence must be finite in every window element')
            if strength[hidden].any():
                model_check_of(self.domain).refuse(
                    f'{self._label()}: a permanent magnet (remanence) reaches the infinite-element layer or the '
                    'elements beyond it: the layer is air; keep the magnet inside', 'the part of the magnet in the '
                    'layer or beyond it is left out, and its field with it')
                strength[hidden] = 0.0
            positions = np.flatnonzero(strength.any(axis=1))
            if positions.size:
                if self._saturable is not None and np.isin(positions, self._saturable.positions).any():
                    raise ValueError(f'{self._label()}: an element has a remanence beside saturation_polarization, a '
                                     'bh_curve or ja_ms: a permanent magnet is linear here (B = mu0 mu_dc H + B_r); '
                                     'give it mu_dc only')
                if self._hysteresis is not None and self.magnet_ramp is None:
                    raise ValueError(f"{self._label()}: magnet_start 'magnetized' beside hysteretic material (ja_ms): "
                                     'its state depends on how the field of the magnets came about, which the static '
                                     "start does not know; use magnet_start 'ramped'")
                applied = np.zeros(self.values.size, dtype=bool)
                applied[self._held[self._applied]] = True
                if applied[self._element_dofs[positions]].any():
                    model_check_of(self.domain).warn(
                        f'{self._label()}: a permanent magnet touches an outer face without a feature', 'such a face '
                        'holds the applied field along it, whatever the magnet does: it acts on the field of the '
                        'magnet like ideal iron. Keep several magnet sizes of air around the magnet, use infinite '
                        'elements, or give the face the condition it stands for',
                        key=(self.name, 'magnet on an outer face'))
                strength = strength[positions]
                self._remanence = (positions, strength)
                self._remanence_load = scatter_local(
                    self.values.size, self._element_dofs[positions],
                    measure[positions, None] * np.einsum('pkd,pd->pk', self._mean_operator[positions], strength))
        if self.n_steps == 0:   # (also when the magnets of an earlier start are gone)
            self._start_pending = (self._remanent is not None
                                   or (self._remanence_load is not None and self.magnet_ramp is None))

    def _magnet_terms(self, time, weight, weight_previous):
        """(R = s(time) L, its history combination w_n R_n + w_prev R_n-1, s) of a step; None without magnets now and
        in the history."""
        earlier = self._history[1][4] if weight_previous else None
        if self._remanence_load is None and self._remanent is None and earlier is None:
            return None
        factor = 1.0 if self.magnet_ramp is None else self.magnet_ramp(time)
        load = np.zeros(self.values.size) if self._remanence_load is None else factor * self._remanence_load
        history = np.zeros(self.values.size)
        for part, committed in ((weight, self._remanent), (weight_previous, earlier)):
            if committed is not None:
                history += part * committed
        return load, history, factor

    def _magnetising_work(self, step) -> float:
        """-h . (c0 R - R_hist) of a step with magnets [J per depth unit]: the energy that magnetises them, counted as
        input and taken out of the work H . dB (module header); 0 up to round-off while the remanence stays."""
        load, history, _ = step.magnet
        return -step.dt * float(step.values @ (step.scale * load - history / step.dt))

    def _add_remanence(self, flux, step) -> None:
        """Adds s B_r to the element-mean mu H (m, axes) in place."""
        if step.magnet is not None and self._remanence is not None:
            positions, strength = self._remanence
            flux[positions] += step.magnet[2] * strength

    def _magnet_start(self) -> None:
        """The state a run with magnetized magnets starts from (module header): the static field as h, b, the committed
        remanence, the energies and the element fields; the plain rest state when the magnets are gone."""
        load = self._remanence_load
        if load is None:
            self._rest()
            return
        values, magnetic = self._static_field(load)
        flux = self._mass @ values
        energy = 0.5 * float(values @ flux)
        saturable = self._saturable_step(magnetic)
        if saturable is not None:
            energy += saturable[0]
            flux = flux + saturable[1]
        self._start_pending = False
        self.values, self._flux, self._remanent = values, flux + load, load
        self._peak = float(np.abs(values).max(initial=0.0))
        self._energies['input_energy'] = self._energies['magnetic_energy'] = energy
        self._controller, self._history = None, []
        idle = np.zeros_like(self._element_current)
        self._set_fields(SimpleNamespace(values=values, current=idle, field=idle, saturable=saturable,
                                         critical=np.ones(self._sc_positions.size), magnet=(load, None, 1.0)),
                         np.zeros(self.elements.size))

    def _static_field(self, load) -> tuple:
        """(h, its _magnetic) of the static start: the minimum of (1/2) h . M h + the saturable co-energy + h . L over
        the curl-free h = Q y; linear one solve, with saturable elements Newton with the solver's line search and exits.
        The nodal factor lives here only; an 'auto' runtime decides its back end by the size of the step operator."""
        from scipy.sparse import csr_matrix
        self.host_solver.hint_unknowns(int(self._free.sum()) if self._reduction is None else self._reduction.n_reduced)
        basis = self._curl_free_basis()
        values = np.zeros(self.values.size)
        magnetic = self._magnetic(values)
        exits = None if magnetic is None else NewtonExits(self, False)
        try:
            for iteration in range(1, self.max_iterations + 1):
                residual = self._mass @ values + load
                operator = self._mass
                if magnetic is not None:
                    dofs, blocks = self._saturable.dofs, self._saturable.tangent(magnetic[1])
                    residual += scatter_local(values.size, dofs, magnetic[2])
                    width = dofs.shape[1]
                    operator = operator + csr_matrix(
                        (blocks.ravel(), (np.repeat(dofs, width, axis=1).ravel(), np.tile(dofs, (1, width)).ravel())),
                        shape=operator.shape)
                matrix = (basis.T @ (operator @ basis)).tocsr()
                matrix = (0.5 * (matrix + matrix.T)).tocsr()   # the product is symmetric up to round-off only
                matrix.sort_indices()
                factor = RecycledFactor(self.host_solver, real=True)   # of this iteration (its pattern may change)
                try:
                    update = basis @ np.real(to_host(factor.solve(matrix, -(basis.T @ residual), iteration)))
                finally:
                    factor.drop()
                size = float(np.abs(update).max(initial=0.0))
                if not math.isfinite(size):
                    raise FieldNotConverged('a non-finite solution')
                if magnetic is None:
                    return update, None
                action = exits.full_step(iteration, size, values)
                if action is not None:
                    values = values + update
                    return values, self._magnetic(values)
                if exits.energy_floor(float(update @ residual)) is not None:
                    return values, magnetic
                values = values + self._static_search(values, update, residual, magnetic) * update
                magnetic = self._magnetic(values)
            raise FieldNotConverged(f'no convergence in {self.max_iterations} Newton iterations')
        except FieldNotConverged as error:
            raise RuntimeError(f'{self._label()}: the static field of the permanent magnets the run starts from was '
                               f'not found ({error}): raise nonlinear_max_iterations, or magnetise them during the run '
                               "(magnet_start 'ramped')") from error

    def _curl_free_basis(self):
        """CSR Q (n_dofs, n) of the curl-free h = Q y with every held edge at 0 that satisfy the periodic ties: h_e =
        u_high - u_low of node values u with the ends of each held edge tied (+1) and the nodes of the cuts tied with
        the sign of their condition; one node class fixed at 0 unless an antiperiodic condition fixes the constant.
        Between periodic (+1) translations alone u may also grow by a jump per period (a mean H across the cell, set by
        a zero mean flux there): one more column per translation, unless held edges close a loop along it. (A rotation
        axis lies in the window, so a rotation takes no jump; an antiperiodic condition removes them.)"""
        from scipy.sparse import csr_matrix, hstack
        from ...fem.periodic_constraints import PeriodicConstraints
        n_dofs = self.values.size
        dofs, ends = self._edge_ends()
        nodes, ends = np.unique(ends, return_inverse=True)
        ends = ends.reshape(-1, 2)
        row_of = np.full(n_dofs, -1, dtype=np.int64)
        row_of[dofs] = np.arange(dofs.size)
        held = ends[row_of[self._held]]
        ties = self._tied_edges()
        antiperiodic = any(condition.sign < 0.0 for condition, *_ in ties)
        shifts = [] if antiperiodic else [index for index, (condition, *_) in enumerate(ties)
                                          if condition.symmetry.kind == 'translation']
        first, second, signs = [held[:, 1]], [held[:, 0]], [np.ones(held.shape[0])]
        jumps = [np.zeros((held.shape[0], len(shifts)))]
        for index, (condition, destination, source, sign) in enumerate(ties):
            images, origins = ends[row_of[destination]], ends[row_of[source]]
            same = np.asarray(sign) * condition.sign > 0.0   # lower node -> lower node
            origins = np.where(same[:, None], origins, origins[:, ::-1])
            first.append(images.ravel())
            second.append(origins.ravel())
            signs.append(np.full(images.size, float(condition.sign)))
            jump = np.zeros((images.size, len(shifts)))
            if index in shifts:
                jump[:, shifts.index(index)] = 1.0
            jumps.append(jump)
        first, second = np.concatenate(first), np.concatenate(second)
        classes = PeriodicConstraints(nodes.size, first, second, np.concatenate(signs), label=self._label)
        free = np.ones(nodes.size, dtype=bool)
        free[classes.tied[classes.zero_of]] = False
        free = np.flatnonzero(free)
        gradient = csr_matrix((np.tile([-1.0, 1.0], dofs.size), (np.repeat(dofs, 2), ends.ravel())),
                              shape=(n_dofs, nodes.size))
        basis = (gradient[:, free] @ classes.reduction(free).prolongation).tocsr()
        if not antiperiodic:
            basis = basis[:, 1:]
        if shifts:
            offsets, open_loop = tie_offsets(nodes.size, first, second, np.concatenate(jumps))
            basis = hstack([basis, csr_matrix(gradient @ offsets[:, open_loop])], format='csr')
        return basis

    # --- applied field along periodic cuts --------------------------------------------------------------------------
    def _cut_images(self, axis) -> np.ndarray:
        """Int64 (n_dofs,): the source dof of every destination dof of the translation along `axis`, else the dof."""
        images = np.arange(self.values.size, dtype=np.int64)
        for condition, destination, source in self._translations():
            if condition.symmetry.shift[axis] != 0.0:
                images[destination] = source
        return images

    def _bind_cut_drive(self, conducting) -> None:
        """_cut_load G (n_dofs; None: every component acts through held edges) of the applied components B_k beside
        periodic conditions that no held edge carries, because every outer face along axis k is a cut or natural;
        conducting: bool per window element (superconducting or sigma_dc > 0).

        H is periodic across a translation by p a (a a unit axis, p > 0), but E is not: the flux p B_k f per length
        between a face and its image needs the jump E(x + p a) - E(x) = p f' a x B_k (curl E = -f' B_k in the mean). The
        boundary term of the two cut faces of the weak form is then f' G, G_e = p int_cut W_e . B_k dS over the face at
        the upper end of the axis (the ties add the two faces), on the right-hand side of mu dH/dt + curl E = 0; it
        feeds in f' G . h per unit time, the Poynting input through the cuts. The jump sits in the air of the seam, so
        each component takes a cut that no conducting region crosses.

        Bodies that run on without end along a x B_k (every body in 2D) are joined at infinity inside the cell, but not
        with their images across the jump: with several of them the loop currents would depend on where the cell is cut,
        so all but one need a zero net current of their own (_through_bodies). Refused otherwise, and for a component
        with no such cut, one along a face held at 0 (beside a face that holds B_k a net current through the cell) and
        one across a natural face (E_t = 0 there lets no flux through). Without periodic conditions a component that no
        face carries is refused too. The refusals go through core.model_check: overridden, a component without a usable
        cut is left out of the model, one held at 0 on another face acts through the held faces alone, and one whose
        cut a conductor crosses or whose cell holds several bodies is driven across the cut as drawn. Beside infinite
        elements the field is applied at infinity (_bind_infinite_external)."""
        self._cut_load = None
        if self.external is None or self._infinite is not None:
            return
        refuse = model_check_of(self.domain).refuse
        periodic = bool(self._periodic_conditions)
        spans = np.abs(self._held_high - self._held_low)
        limit = SPAN_TOLERANCE * float(spans.max(initial=0.0))
        carried = spans[self._applied].max(axis=0, initial=0.0) > limit
        zeroed = spans[~self._applied].max(axis=0, initial=0.0) > limit
        conductive = np.zeros(self.values.size, dtype=bool)
        conductive[self._element_dofs[conducting].ravel()] = True
        for axis, strength in enumerate(self.external.flux):
            if strength == 0.0 or (carried[axis] and not (periodic and zeroed[axis])):
                continue
            name = 'xyz'[axis]
            text = f"{self._label()}: external_field '{self.external.name}' component B_{name} = {strength:g} T "
            left_out = f'B_{name} is left out: the model runs as if the component were 0'
            if carried[axis]:
                refuse(f'{text}lies along a perfect magnetic conductor / symmetry face (H_t = 0) and along a face that '
                       'holds the applied field: beside the periodic condition their difference is a net current '
                       'through the cell. Remove that face condition, or set the component to 0',
                       f'B_{name} is held on its own faces and 0 on the other, so the conductors carry the net current '
                       'of that difference, with its losses')
                continue
            text += 'lies along no outer face that holds the applied field: '
            if not periodic or zeroed[axis]:
                refuse(f'{text}every face along {name} is a perfect magnetic conductor / symmetry face (H_t = 0), '
                       'magnetic insulation or a periodic cut, so it would have no effect. Leave the faces along '
                       f'{name} without a feature, or set the component to 0', left_out)
                continue
            if any(self._natural_on(f'{name}_{end}') for end in ('lo', 'hi')):
                refuse(f'{text}it would enter by the jump of E across a periodic cut, but magnetic insulation on a '
                       f'face normal to {name} lets no flux through. Remove that insulation, or set the component to 0',
                       left_out)
                continue
            cuts = [entry for entry in self._translations() if entry[0].symmetry.shift[axis] == 0.0]
            if not cuts:
                refuse(f'{text}every face along {name} is magnetic insulation or a rotational cut, and no periodic '
                       'translation cut runs along it to carry the field. Leave one face without a feature, or set the '
                       'component to 0', left_out)
                continue
            clear = [entry for entry in cuts if not (conductive[entry[1]] & conductive[entry[2]]).any()]
            if not clear:
                faces = '; '.join(cut_faces(entry) for entry in cuts)
                refuse(f'{text}it enters by the jump of E across a periodic cut along {name} ({faces}), but a '
                       'conducting region crosses the cut and would join all copies: no periodic solution. Move the '
                       'window so that the cut lies in air between the copies, or set the component to 0',
                       f'the jump of E is applied at the cut {cut_faces(cuts[0])}, inside that region: the mean '
                       f'B_{name} over the cell is right, the current and losses in the region depend on where the '
                       'cell is cut')
                clear = cuts
            bodies = self._through_bodies(conducting, axis, int(np.argmax(np.abs(clear[0][0].symmetry.shift))))
            if bodies > 1:
                refuse(f'{text}it enters by the jump of E across the periodic cut {cut_faces(clear[0])}, and {bodies} '
                       'separate conducting bodies run through the cell: joined at infinity inside the cell but not '
                       f'with their copies, their currents would depend on where the cell is cut. '
                       f'{self.THROUGH_BODIES_REMEDY}',
                       f'the bodies stay joined at infinity and the field enters at the cut {cut_faces(clear[0])}: the '
                       f'mean B_{name} over the cell is right, the currents and losses hold only for this placement of '
                       'the cut')
            condition = clear[0][0]
            face = next(face for face in condition.faces if face.endswith('_hi'))
            length = float(np.abs(condition.symmetry.shift).max())
            load = length * strength * self._cut_integral(face, axis)
            self._cut_load = load if self._cut_load is None else self._cut_load + load

    def drive_period(self):
        """Common period [s] of the drives (waveforms.common_period), None without one."""
        return common_period(self._drive_waveforms())

    def _drive_waveforms(self) -> list:
        waveforms = [conductor.waveform for conductor in self.conductors if conductor.amplitude != 0.0]
        if self.external is not None and any(value != 0.0 for value in self.external.flux):
            waveforms.append(self.external.waveform)
        return waveforms

    # --- small helpers ----------------------------------------------------------------------------------------------
    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _host_material(self, name) -> np.ndarray:
        return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)[self.elements]

    def _record_probes(self, time) -> None:
        for probe, element, _ in self.probes:
            probe.record_value(np.float32(self._element_values[probe.field_component][element]), time, True)
