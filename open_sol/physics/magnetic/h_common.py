"""Shared base of the H-formulation transient solvers (magnetic_fields_h_transient on triangles, h_formulation, and
magnetic_fields_h_transient_3d on tetrahedra, h_formulation3d): HTransientBase (the step / sub-step driver over
core.sub_steps.SubStepLoop, held values and drawn currents, the Kim J_c lag, the saturable history, probes, counters)
and NewtonExits, the one convergence rule of both Newton loops (h_formulation module docstring: max-norm and
energy-norm exits; a coupled step ends only on the settled circuit test) with its iteration-log stream. A subclass
keeps its own discretisation, Newton loop body, operator and fields."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.iteration_log import IterationStream, active_log
from ...core.mirror import touch_factor
from ...core.solver_base import PhysicsSolver
from ...core.sub_steps import SubStepLoop, controller_at, start_controller
from ...core.time_stepping import bdf_local_error, error_norm
from .saturation import bh_curve

CONVERGED = 'converged'   # NewtonExits: the step's Newton loop ends
RETRY = 'retry'           # NewtonExits: a coupled step takes another iteration (only the circuit test may end it)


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
            task = ' and '.join(text for text, present in (('the E-J power law', solver._superconducting),
                                                           ('the saturation curves', solver._saturable is not None))
                                if present)
            self.stream = IterationStream(f'{solver.name}/newton', solver.name, f'solving one time step of {task}',
                                          'Newton with an exact line search on the step functional',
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
    methods read (conductors, superconductors, external, circuit, probes, _held / profiles, _history, _saturable,
    _mean_flux, _element_values, counters) and _build / _attempt / _accept."""

    def finalize(self) -> None:
        """Materials, regions, held edges, conductor constraints and the operator pattern now (bad inputs fail before
        the first step); a conductor with drive 'circuit' that no external circuit names is an error."""
        unbound = [conductor.name for conductor in self.conductors
                   if conductor.drive == 'circuit' and (self.circuit is None or not self.circuit.drives(conductor))]
        if unbound:
            raise ValueError(f"{self._label()}: conductor(s) {', '.join(unbound)} have drive 'circuit' but no "
                             'external_circuit feature names them')
        self._build()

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
        self._advance(t, t + float(dt))
        self._record_probes(t + float(dt))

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
            self._history = [(self._controller.t, self.values.copy(), self._lift_factor)]
        self._run_sub_steps(self._controller, t_end)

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

    def _critical(self) -> np.ndarray:
        """J_c per superconducting element at the latest accepted element-mean B (Kim: one step lag). A step's
        J_ratio divides by the J_c it was solved with (its `critical`), never by this after _set_fields moved B on."""
        parts = [region.critical(self._mean_flux[region.positions]) for region in self.superconductors]
        return np.concatenate(parts) if parts else np.zeros(0)

    def _flux_history(self, weight, weight_previous, dt):
        """B_hist / dt (p, q, d) at the saturable points: the BDF history combines B, not H (w_n B(H_n) + w_prev
        B(H_n-1)), B re-evaluated from the kept h of those steps (single-valued curve); None without saturable
        elements."""
        mass = self._saturable
        if mass is None:
            return None
        flux = weight * mass.terms(mass.field(self.values)).flux
        if weight_previous:
            flux = flux + weight_previous * mass.terms(mass.field(self._history[1][1])).flux
        return flux / dt

    def _magnetic(self, values, scale, flux_history):
        """(point H, h_saturation.CurvePoints, point forces (c0 B - B_hist) / dt) of the saturable elements at h;
        None without them."""
        mass = self._saturable
        if mass is None:
            return None
        field = mass.field(values)
        terms = mass.terms(field)
        return field, terms, scale * terms.flux - flux_history

    def _saturable_energy(self, values) -> float:
        """Stored energy int H dB of the saturable elements at h (0 without them)."""
        mass = self._saturable
        if mass is None:
            return 0.0
        field = mass.field(values)
        return mass.stored_energy(field, mass.terms(field))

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
