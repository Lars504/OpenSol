"""What the time-harmonic H-formulation solvers share (magnetic_fields_h_ac on triangles, h_harmonic, and
magnetic_fields_h_ac_3d on tetrahedra, h_harmonic3d): HarmonicHFormulation, a mixin placed before the transient solver
class each of them subclasses. It replaces the time stepping by one solve per frequency (quasi-static contract), sums
the held profiles of an applied field with phases, repeats a solve on its residual, closes an external circuit, refuses
what has no linear phasor and keeps the solution state.

Phasors: exp(+j omega t), peak amplitudes: X(t) = Re(X e^{j omega t}). d/dt -> j omega in the transient's step equation,
residual r(h) = j omega M h + curl part + loads, constraints C h = I (rows C), operator K = K_rho + j omega M complex
symmetric (plain transposes, never conjugate).

Correction loop (_corrected_solve): in air rho_air / |K| exceeds omega mu0 by many orders of magnitude, so a residual
that is small beside the curl term may still leave an error in the curl-free part of h. Every solve is therefore
repeated on its residual (at least two solves) until the last correction is below CORRECTION_TOLERANCE x max |h|; one
that is still above CORRECTION_LIMIT after CORRECTION_SOLVES raises.

External circuit (solver.circuit = core.circuit.FieldCircuit, linear netlists; its X elements are the conductors of
drive 'circuit', _circuit_rows / _circuit_mask over the conductors): the field is affine in the conductor currents, so
the harmonic circuit is closed exactly through the transient's port layout (its circuit_ports). circuit_solve is the
bordered system without loads, on the kept factor with the corrections above; _close_circuit solves it for the loads
and the prescribed currents. The field is then corrected at the currents found, as a current-driven one, and
_check_ports compares its conductor voltages with the circuit's (PORT_LIMIT).

A solver class provides: probe_components (its element field names, also those of _rest), current_axes (shape of J per
element), time_domain_type (the type its refusals point to), conductor_state (the conductor attributes of a solution
state), _solve_field, _free_solve, _constrained_update, _phasor_residual (loads=False: its linear part), _reactions,
_field_voltage, renderer and scalars."""
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...core.model_check import model_check_of
from ...core.solver_base import quasi_static_step
from .circuit import RecycledFactor
from .materials import SATURATION_ARRAY

CORRECTION_TOLERANCE = 1e-9   # last correction of a solve / max |h|
CORRECTION_LIMIT = 1e-6       # ... above which the solve raises after CORRECTION_SOLVES
CORRECTION_SOLVES = 6         # solves on the residual per frequency (two on a factor of the operator itself)
PORT_LIMIT = 1e-4             # |V of the field - V of the circuit| / the voltage scale above which a solve raises
AIR_LOSS_WARNING = 0.01       # share of loss_power in air_resistivity elements beside conductors that is reported
NO_PHASOR = ('the material is computed linear at its mu_dc: without saturation, harmonics, hysteresis loss or the '
             'static field of a magnet')   # what an overridden refusal of a nonlinear material computes


class HarmonicHFormulation:
    """Mixin of the time-harmonic H-formulation solvers (module header)."""

    long_step = None
    # no steps to record or to average a loss over (loss couplings read q_loss)
    add_step_recorder = take_loss_power = None
    current_axes = ()
    time_domain_type = ''
    conductor_state = ()

    def __init__(self, domain, frequency, **options):
        self._matrix = None
        self._dirty = True
        self.materials_checked = False   # the model path refuses nonlinear materials by name (the definition's create)
        self.frequency = self.omega = 0.0
        self.set_frequency(frequency)
        super().__init__(domain, 1.0, **options)   # (the time step is unused)
        self._factor = RecycledFactor(self.host_solver)   # complex symmetric

    # --- PhysicsSolver contract ---------------------------------------------
    def _rest(self) -> None:
        n_elements = self.window.size
        self.values = np.zeros(self.dofs.n_dofs, dtype=np.complex128)
        self.time = 0.0
        self.n_steps = 0              # solves (HTransientBase.n_solves; the features' "before the first step")
        self._totals = {}
        self._element_current = np.zeros((self.elements.size, *self.current_axes), dtype=np.complex128)
        self._element_values = {name: np.zeros(n_elements) for name in self.probe_components}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in self.probe_components}
        self._dirty = True

    def finalize(self) -> None:
        """Materials, regions, held edges and conductor constraints now: bad inputs fail before the first solve; so
        does a conductor with drive 'circuit' that no external circuit names."""
        self._refuse_unbound_conductors()
        self._build()

    def dt_limit(self) -> float:
        return math.inf

    def set_frequency(self, frequency) -> None:
        """New frequency [Hz] (a reused sweep build): the operator is assembled anew from the kept element blocks."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self.type_label} needs a finite frequency > 0 Hz, got {frequency}')
        if frequency != self.frequency:
            self.frequency = frequency
            self.omega = 2.0 * math.pi * frequency
            self._matrix = None
            self._dirty = True

    def materials_changed(self, names) -> None:
        if set(names) & {*self.material_schema, SATURATION_ARRAY, 'ja_ms', *self.remanence_arrays}:
            self._built = False
            self._dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): the probe series cleared; the next step re-solves when an input changed."""
        for probe, *_ in self.probes:
            probe.clear()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the frequency, a material or a feature changed (always at the first call); probes sample
        after a re-solve and at every dt = inf call."""
        quasi_static_step(t, dt, self._dirty or not self._built, self._solve_field, self._record_probes)

    def _record_probes(self, time, replace_same_time) -> None:
        for probe, element, _ in self.probes:
            probe.record_value(np.float32(self._element_values[probe.field_component][element]), time,
                               replace_same_time)

    def _time_label(self) -> str:
        return f'f = {self.frequency:.4g} Hz, solve {self.n_steps}'

    def work_counters(self) -> dict:
        counters = {'solves': self.n_steps}
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solution_state(self, materials=False) -> dict:
        state = {'values': self.values.copy(), 'frequency': self.frequency, 'n_steps': self.n_steps,
                 'totals': dict(self._totals), 'element_current': self._element_current.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'conductors': [tuple(getattr(conductor, name) for name in self.conductor_state)
                                for conductor in self.conductors],
                 'circuit': None if self.circuit is None else self.circuit.snapshot()}
        if materials:
            state['materials'] = {name: np.array(to_host(getattr(self.domain.materials, name)))
                                  for name in self.material_schema}
        return state

    def restore_solution(self, state) -> None:
        if (len(state['conductors']) != len(self.conductors) or state['values'].shape != self.values.shape):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their dofs or conductors')
        if (state['circuit'] is None) != (self.circuit is None):
            raise ValueError(f'{self._label()}: the saved state and this run differ in their external circuit')
        if self.circuit is not None:
            self.circuit.restore(state['circuit'])
        self.set_frequency(state['frequency'])
        self.values, self.n_steps = state['values'].copy(), state['n_steps']
        self._totals = dict(state['totals'])
        self._element_current = state['element_current'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        for conductor, values in zip(self.conductors, state['conductors']):
            for name, value in zip(self.conductor_state, values):
                setattr(conductor, name, value)
        if 'materials' in state:
            for name, values in state['materials'].items():
                getattr(self.domain.materials, name)[...] = self.xp.asarray(values, dtype=DTYPE)
            self.materials_changed(state['materials'])
        for name in self.probe_components:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)
        self._dirty = self._dirty or self.n_steps == 0

    # --- features without a phasor --------------------------------------------
    def add_superconductor(self, name, *args, **kwargs):
        raise ValueError(f"{self._label()}: superconductor '{name}': the E-J power law is nonlinear and has no phasor; "
                         f'use {self.time_domain_type}')

    def add_bh_curve(self, mask, rows):
        raise ValueError(f'{self._label()}: a B-H curve is nonlinear and has no phasor: use mu_dc, or '
                         f'{self.time_domain_type}')

    # --- build ----------------------------------------------------------------
    def _build(self) -> None:
        if not self.materials_checked:
            self._refuse_nonlinear_arrays()
        super()._build()
        self._matrix = None
        self._dirty = True

    def _refuse_nonlinear_arrays(self) -> None:
        """Overridable refusal of the material arrays of a nonlinear law or a remanence (another physics' vocabulary)
        that are not 0 on the window."""
        present = self.domain.materials.property_names()
        for name in (SATURATION_ARRAY, 'ja_ms', *self.remanence_arrays):
            if name in present and self._host_material(name).any():
                model_check_of(self.domain).refuse(
                    f'{self._label()}: {name} is set on the window: a saturating or hysteretic material and a '
                    f'permanent magnet have no linear phasor; use {self.time_domain_type}', NO_PHASOR,
                    key=(self.name, 'nonlinear material', name))

    def _bind_saturable(self, *permeabilities):
        return None

    def _bind_hysteresis(self, hidden) -> None:
        pass

    def _bind_remanence(self, measure, hidden) -> None:
        pass

    def _bind_cut_drive(self, conducting) -> None:
        bind = super()._bind_cut_drive
        self._superpose(lambda: bind(conducting), ('_cut_load',))

    def _superpose(self, bind, names) -> None:
        """bind() once per real part of the applied field (external.parts()); the attributes `names`, linear in it,
        become the sums times the parts' phase factors (None where every part leaves None)."""
        if self.external is None:
            bind()
            return
        flux, totals = self.external.flux, dict.fromkeys(names)
        try:
            for part, factor in self.external.parts():
                self.external.flux = part
                bind()
                for name in names:
                    values = getattr(self, name)
                    if values is not None:
                        totals[name] = factor * values + (0.0 if totals[name] is None else totals[name])
        finally:
            self.external.flux = flux
        for name, values in totals.items():
            setattr(self, name, values)

    # --- solve ----------------------------------------------------------------
    def _drawn_phasors(self) -> np.ndarray:
        """Peak current phasor of each conductor's drawn part [A] (drive 'circuit': its latest circuit current)."""
        return np.array([conductor.phasor for conductor in self.conductors], dtype=np.complex128)

    def _held_phasors(self, currents) -> np.ndarray:
        """Held edge values: the applied field and the line-field profiles of the drawn currents."""
        return self._external_profile + currents @ self._conductor_profiles

    def _corrected_solve(self, values, currents, residual_of) -> np.ndarray:
        """h whose residual_of(h) vanishes on the free edges up to the constraint forces and whose constrained currents
        are `currents`, from `values` (its held edges stay), solved on the residual until the last correction is below
        CORRECTION_TOLERANCE (module header)."""
        for index in range(CORRECTION_SOLVES):
            residual = residual_of(values)
            rhs = np.where(self._free, -residual, 0.0)
            update = self._free_solve(rhs) if rhs.any() else rhs
            update = self._constrained_update(update, values, currents)
            values = values + update
            size, peak = (float(np.abs(array).max(initial=0.0)) for array in (update, values))
            if not math.isfinite(size):
                raise RuntimeError(f'{self._label()}: non-finite solution at {self.frequency:.6g} Hz')
            if size <= CORRECTION_TOLERANCE * peak:
                break
        else:
            if size > CORRECTION_LIMIT * peak:
                raise RuntimeError(f'{self._label()}: the field at {self.frequency:.6g} Hz still changes by '
                                   f'{size / peak:.2g} of its peak after {CORRECTION_SOLVES} solves: the operator is '
                                   'badly conditioned (rho_air / (omega mu0 element area)); lower air_resistivity')
        return values

    def _free_solve(self, rhs) -> np.ndarray:
        """Full-length K^-1 rhs on the free edges for a full-length rhs that is 0 on the held ones."""
        raise NotImplementedError

    def _constrained_update(self, update, values, currents) -> np.ndarray:
        """`update` corrected along K^-1 C^T so that the constrained currents of values + update are `currents`; the
        update itself without constraints."""
        raise NotImplementedError

    # external circuit (circuit_ports: the transient's, core.circuit protocol)
    def circuit_solve(self, rhs) -> np.ndarray:
        """x = [h (n_dofs); mu (constraint rows); nu (held edges)] of the bordered system of the subclass' module header
        for rhs = [a (n_dofs); b (constraint rows); d (held edges)] (complex, linear in rhs; nu: the held edges'
        reaction)."""
        rhs = np.asarray(rhs, dtype=np.complex128)
        n_dofs, held = self.dofs.n_dofs, rhs.size - self._held.size
        load, currents = rhs[:n_dofs], rhs[n_dofs:held]

        def residual_of(values):
            return self._phasor_residual(values, loads=False)[0] - load
        values = np.zeros(n_dofs, dtype=np.complex128)
        values[self._held] = rhs[held:]
        values = self._corrected_solve(values, currents, residual_of)
        return np.concatenate((values, *self._reactions(residual_of(values))))

    def _reactions(self, residual) -> tuple:
        """(mu per constraint row, nu per held edge) of a converged residual K h - a."""
        raise NotImplementedError

    def _constraint_currents(self, drawn) -> np.ndarray:
        """The right-hand sides of the current constraints of the conductors' drawn phasors (one row per conductor)."""
        return drawn

    def _close_circuit(self) -> np.ndarray:
        """h of the field and the external circuit solved together (FieldCircuit.solve_harmonic, which sets the
        conductors' circuit currents): right-hand side = minus the loads (r at h = 0), the prescribed currents and the
        held values without the circuit conductors."""
        loads = self._phasor_residual(np.zeros(self.dofs.n_dofs, dtype=np.complex128))[0]
        prescribed = np.where(self._circuit_mask, 0.0, self._drawn_phasors())
        rhs = np.concatenate((-loads, self._constraint_currents(prescribed), self._held_phasors(prescribed)))
        return np.array(self.circuit.solve_harmonic(self, None, rhs)[:self.dofs.n_dofs])

    def _field_voltage(self, conductor, current) -> float:
        """Voltage scale [V] of a conductor beside its terminal voltage: the peak of |E| x the path length in it."""
        raise NotImplementedError

    def _check_ports(self, voltages, current) -> None:
        """RuntimeError when the voltage of a circuit-driven conductor in the final field misses the circuit's by more
        than PORT_LIMIT of its scale: |V| or, larger near a short circuit, _field_voltage."""
        last = self.circuit.last
        closed = {element.device: complex(last[element.name][0]) for element in self.circuit.netlist.devices}
        for k in self._circuit_rows:
            conductor = self.conductors[k]
            scale = max(abs(voltages[k]), self._field_voltage(conductor, current))
            error = abs(voltages[k] - closed[conductor.name])
            if error > PORT_LIMIT * scale:
                raise RuntimeError(f"{self._label()}: at {self.frequency:.6g} Hz the voltage of conductor "
                                   f"'{conductor.name}' in the field misses the external circuit's by "
                                   f'{error / scale:.2g} of its scale: the port impedances lost their accuracy to a '
                                   'badly conditioned operator (rho_air / (omega mu0 element area)); lower '
                                   'air_resistivity')

    # --- results ----------------------------------------------------------------
    def _warn_air_loss(self, loss, air_loss) -> None:
        """Warning when the elements without sigma_dc (beside conductors) carry a visible share of the loss."""
        if air_loss > AIR_LOSS_WARNING * loss:
            model_check_of(self.domain).warn(
                f'{self._label()}: at {self.frequency:.6g} Hz {air_loss / loss:.2g} of loss_power is lost in elements '
                'without sigma_dc', 'the air_resistivity lets eddy currents flow in the air at this frequency: raise '
                'it, or read the loss of the conductors (air_loss_power is the part to leave out)',
                key=(self.name, 'air loss'))

    def _write_fields(self, columns) -> None:
        """{field name: value per window element} into the host and backend element fields."""
        for name, column in columns.items():
            full = self._element_values[name]
            full[self.elements] = column
            self._state[name][...] = self.xp.asarray(full, dtype=DTYPE)

    def _phasor_field(self, name) -> np.ndarray:
        """Host complex128 peak phasor per mesh element of the element field <name>_re / _im of the latest solve."""
        return self._element_values[f'{name}_re'] + 1j * self._element_values[f'{name}_im']

    def _power_scalars(self, window) -> dict:
        """The window's time averages from _totals (loss, air_loss, energy, complex input power of the drawn part) x
        window (images, copies, depth): Re S = loss_power, Im S = 2 omega magnetic_energy; what is missing over |S| is
        power_balance_error (0 without a drive)."""
        loss, energy, power = (window * self._totals[name] for name in ('loss', 'energy', 'power'))
        missing = abs(power - loss - 2j * self.omega * energy)
        return {'loss_power': loss, 'air_loss_power': window * self._totals['air_loss'], 'input_power': power.real,
                'reactive_power': power.imag, 'magnetic_energy': energy,
                'power_balance_error': missing / abs(power) if missing else 0.0}

    def _impedance_scalars(self, name, current, voltage) -> dict:
        """<name>_resistance [Ohm] and _inductance [H] of V / I = R + j omega L (NaN for a current 0)."""
        impedance = voltage / current if current else complex(math.nan, math.nan)
        return {f'{name}_resistance': impedance.real, f'{name}_inductance': impedance.imag / self.omega}


def phasor_scalars(name, phasors) -> dict:
    """{<name>_<key>_re / _im: part} of {key: complex phasor}."""
    values = {}
    for key, phasor in phasors.items():
        phasor = complex(phasor)
        values[f'{name}_{key}_re'], values[f'{name}_{key}_im'] = phasor.real, phasor.imag
    return values
