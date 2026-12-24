"""Driven time-harmonic response of the plate and shell types (frequency_response study): the solver mixin
FrequencyResponse with the study hooks, the scaled frequency_response.HarmonicSystem of the assembled structure, the
records per frequency (displacement at points, support reactions, charge of piezoelectric layers) and the imaginary
parts of the shown state. Host numpy / scipy."""
# (K (1 + j eta) + K_sigma + j omega C - omega^2 M) u = f, exp(+j omega t), C = alpha M + beta K (K_sigma included, as
# plate_shell_dynamics.LinearDynamics), eta the mechanical_loss_factor of the drawn material or of a layer on the
# elastic stiffness only (L = the loss operator; prestress and large deflection store energy without loss).
# Constant and driving parts, as the FEM solids: every load, the coupled loads and the layers' voltages at t = 0 are the
# amplitudes (phase 0) of the drive; film stress, temperature, the layers' bias voltage and the plate's prestress are
# constant. A constant part is never shown and only enters through the stiffness: K_sigma of the plate's given
# prestress; for the shell with prestressed_modes K_sigma of the static state of the constant parts and of the loads
# marked constant_load, with large_deflection the tangent K_T there (the drive then acts on the deformed shell).
# The system is solved scaled, S A S y = S f, u = S y with S = 1 / sqrt(K_ii): translations and rotations differ by h^2,
# which SuperLU's pivot test and the residual norm of a reduced sweep must not see. Moments, shear forces and layer
# stresses of the shown state are Re(D kappa) with the elastic stiffness, as in a time-dependent run: the damping part
# (eta or omega beta times the quadrature strain) is left out.
import math
from dataclasses import dataclass

import numpy as np

from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.renderer import FieldInfo
from ...model.schema import FREQUENCY_RESPONSE_STUDY
from .frequency_response import FrequencyTerm, HarmonicSystem, reaction_table
from .plate_shell_dynamics import checked_rayleigh

SWEEP_METHODS = ('direct', 'adaptive', 'modal')
# largest |S (A u - f)| / |S f| on the free dofs of a direct solve: reached only where round-off sets the amplitude,
# i.e. on an undamped resonance
RESIDUAL_LIMIT = 1e-4


def response_field(name, label, unit, signed=True) -> FieldInfo:
    """FieldInfo of a field that exists in the frequency_response study only."""
    return FieldInfo(name, label, unit=unit, signed=signed, cmap='RdBu_r' if signed else 'viridis',
                     requires_study=FREQUENCY_RESPONSE_STUDY)


def element_loss_factors(materials, elements):
    """(m,) mechanical_loss_factor of the drawn material on the elements, or None when it is 0 everywhere."""
    from ...core.backend import to_host
    if 'mechanical_loss_factor' not in materials.property_names():
        return None
    loss = np.asarray(to_host(materials.mechanical_loss_factor), dtype=np.float64).reshape(-1)[elements]
    if np.any(~(loss >= 0.0)):
        raise ValueError('mechanical_loss_factor must be >= 0 on every plate / shell element')
    return loss if np.any(loss) else None


@dataclass(frozen=True, eq=False)
class ShownResponse:
    """The solved frequency on show: frequency [Hz] and the imaginary part (n_dofs,) of the displacement whose real part
    the solver's shown vector holds."""
    frequency: float
    imaginary: np.ndarray

    def text(self) -> str:
        return f'f = {self.frequency:.6g} Hz'

    def copied(self):
        return ShownResponse(self.frequency, self.imaginary.copy())


@dataclass(frozen=True, eq=False)
class _DrivenSystem:
    """The HarmonicSystem in scaled unknowns of one assembly (mass: its identity) with the load f over every dof."""
    mass: object
    system: HarmonicSystem
    scale: np.ndarray
    load: np.ndarray


class FrequencyResponse:
    """Study hooks (model.solver_hooks FrequencyResponseSolver, ReducedSweepSolver) of a plate / shell solver, which
    gives COMPONENTS-wise dofs (`response_components` per node), mass, supports, held, _free(), rayleigh_settings and
    the hooks _response_operators() -> (K, L or None, f) over every dof (assembled; K with its prestress),
    _show_response(u, omega, frequency) and _response_charge(layer, u) -> complex charge [C] of the drive."""

    response_components = 0        # dofs per node
    response_forces = {}           # {force component: node dof} of a support's reaction record
    response_displacements = {}    # {probe component: node dof}

    def _prepare_response(self):
        """No records and no system yet (prepare)."""
        self.frequency_probes = []     # (HarmonicProbeRecord, dof-owning node)
        self.charge_records = {}       # layer name -> HarmonicProbeRecord of its charge
        self._reaction_records = {}    # support name -> HarmonicProbeRecord
        self.shown_response = None     # ShownResponse, None while another solution is shown
        self.reduced_sweep = None      # info of the planned reduced model
        self._driven = None            # _DrivenSystem
        self.n_harmonic_solves = self.n_harmonic_factorizations = 0

    # --- features ---------------------------------------------------------------

    def add_frequency_probe(self, node, label='') -> HarmonicProbeRecord:
        """Record the complex displacement [m] at a mesh node at every solved frequency."""
        record = HarmonicProbeRecord(tuple(self.response_displacements), unit='m', label=label or 'Displacement')
        self.frequency_probes.append((record, self._response_node(node)))
        return record

    def _response_node(self, node) -> int:
        """The mesh node that owns the dofs of a node."""
        return int(node)

    def record_layer_charge(self, name) -> str:
        """Record the complex charge [C] of a piezoelectric layer's top electrode at every solved frequency."""
        self.charge_records.setdefault(name, HarmonicProbeRecord('charge', unit='C', label=f'Charge of {name}'))
        return name

    # --- study hooks ------------------------------------------------------------

    def reset_frequency_response(self):
        """Forget the records and the system of an earlier run (the static state, the load and the factor with it)."""
        for record, _ in self.frequency_probes:
            record.clear()
        for record in self.charge_records.values():
            record.clear()
        self._reaction_records = {support.name: HarmonicProbeRecord(tuple(self.response_forces), unit='N',
                                                                   label=f'Reaction of {support.name}')
                                  for support in self.supports}
        self._driven = self.reduced_sweep = None

    def plan_frequency_response(self, frequencies, options):
        """'direct' -> None; 'adaptive' / 'modal': the reduced model of the band (HarmonicSystem.plan_reduced) -> its
        info. The shown state is a host vector whose fields are formed when read, so options['fields'] needs no care."""
        method = options.get('method', 'direct')
        if method == 'direct':
            return None
        driven = self._driven_system()
        before = driven.system.factorizations
        self.reduced_sweep = driven.system.plan_reduced(
            2.0 * math.pi * np.asarray(frequencies, dtype=np.float64), method, np.zeros(driven.load.size),
            driven.scale * driven.load, tolerance=options['tolerance'], moments=options['moments'],
            max_points=options['max_points'], modal_count=options['modal_count'], label=self._label())
        self.n_harmonic_factorizations += driven.system.factorizations - before
        return self.reduced_sweep

    def publish_frequency_response(self):
        """Every solve is shown at once: nothing to do."""

    def solve_frequency_response(self, frequency):
        """The response at frequency [Hz] > 0 (module header) by one factor, or by the planned reduced model; records
        the probes, reactions and charges and shows it."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        omega = 2.0 * math.pi * frequency
        driven = self._driven_system()
        system, load = driven.system, driven.scale * driven.load
        before = system.factorizations
        resonance = (f'{self._label()}: the response at {frequency:.6g} Hz is set by round-off: an undamped resonance '
                     'lies there. Add damping (mechanical_loss_factor of the material, rayleigh_alpha, rayleigh_beta) '
                     'or move the frequency')
        try:
            solution, product = system.solve(omega, np.zeros(load.size), load)
        except RuntimeError as exc:
            if 'singular' not in str(exc):
                raise
            raise ValueError(f'{resonance} ({exc})') from None
        self.n_harmonic_factorizations += system.factorizations - before
        self.n_harmonic_solves += 1
        residual = product - load
        if system.reduced_model is None:   # a reduced model reports its own residuals
            free = system.free_dofs
            error = float(np.linalg.norm(residual[free]) / np.linalg.norm(load[free]))
            if not error <= RESIDUAL_LIMIT:
                raise ValueError(f'{resonance} (relative residual {error:.1e})')
        displacement, reaction = driven.scale * solution, residual / driven.scale
        self._record_response(frequency, displacement, reaction)
        self._show_response(displacement, omega, frequency)

    def _driven_system(self) -> _DrivenSystem:
        """The kept system, rebuilt after a reset or a new assembly."""
        if self._dirty:
            self._assemble()
        if self._driven is not None and self._driven.mass is self.mass:
            return self._driven
        from ...fem.line_fem import _equilibration, _scaled
        label = self._label()
        if np.any(~(self._surface_density > 0.0)):
            raise ValueError(f'{label}: a frequency response needs rho > 0 on every element')
        alpha, beta = checked_rayleigh(self.domain, label, *self.rayleigh_settings)
        stiffness, loss, load = self._response_operators()
        free = np.zeros(self.n_dofs, dtype=bool)
        free[self._free()] = True
        if not np.any(load[free]):
            raise ValueError(f'{label}: nothing drives the frequency response: every load is 0 at t = 0, where the '
                             'loads and voltages are read as amplitudes (film stress, temperature, bias voltages and '
                             'constant loads do not vibrate)')
        scale = _equilibration(stiffness)
        terms = ()
        if alpha != 0.0 or beta != 0.0:
            damping = _scaled((alpha * self.mass + beta * stiffness).tocsr(), scale)
            terms = (FrequencyTerm(damping, lambda omega: 1j * omega, 'Rayleigh damping', power=(1j, 1)),)
        system = HarmonicSystem(_scaled(stiffness, scale), None if loss is None else _scaled(loss, scale),
                                _scaled(self.mass, scale), free, terms=terms)
        self._driven = _DrivenSystem(self.mass, system, scale, load)
        return self._driven

    # --- records and results --------------------------------------------------------

    def _record_response(self, frequency, displacement, reaction):
        for record, node in self.frequency_probes:
            first = self.response_components * node
            record.record(frequency, {name: displacement[first + dof]
                                      for name, dof in self.response_displacements.items()})
        for support in self.supports:
            dofs = support.dofs
            self._reaction_records[support.name].record(frequency, {
                name: reaction[dofs[dofs % self.response_components == dof]].sum()
                for name, dof in self.response_forces.items()})
        for name, record in self.charge_records.items():
            record.record(frequency, self._response_charge(name, displacement))

    def response_reactions(self, support) -> dict:
        """'table' of the support's complex force [N] per solved frequency."""
        return reaction_table(self._reaction_records[support.name], support.name)

    def response_charges(self, name) -> dict:
        """'table' of the complex charge of a layer's top electrode per solved frequency and, when its own voltage V
        drives, the admittance Y = j omega Q / V."""
        frequencies, values = self.charge_records[name].recorded()
        charge = np.asarray(values['charge'], dtype=np.complex128)
        voltage = self.layers.drive_conditions(0.0).voltages[self.layers.index(name)]
        columns = {'frequency': ('Hz', np.asarray(frequencies, dtype=np.float64)), 'charge_re': ('C', charge.real),
                   'charge_im': ('C', charge.imag)}
        if voltage:
            admittance = 2j * math.pi * columns['frequency'][1] * charge / voltage
            columns.update(admittance_re=('S', admittance.real), admittance_im=('S', admittance.imag),
                           admittance_abs=('S', np.abs(admittance)))
        series = {column: array.tolist() for column, (_, array) in columns.items()}
        return {'kind': 'table', 'columns': list(columns), 'units': [unit for unit, _ in columns.values()],
                'rows': [list(row) for row in zip(*series.values())], **series, 'voltage': voltage, 'layer': name}

    def _response_state(self):
        """Host copy of the shown response for a solution_state (None: another solution is shown)."""
        return None if self.shown_response is None else self.shown_response.copied()

    def _response_counters(self) -> dict:
        """Work counters, {} before a frequency response."""
        if not self.n_harmonic_solves and not self.n_harmonic_factorizations:
            return {}
        return {'harmonic_solves': self.n_harmonic_solves, 'harmonic_factorizations': self.n_harmonic_factorizations}
