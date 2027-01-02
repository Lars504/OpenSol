"""Shared part of the membrane solvers (MembraneBase): per-element coefficients of D (1 + j eta) del^4 w - div(T (1 +
j eta) grad w) - rho_s omega^2 w = p (material + coupled tension, plate bending, holes), the fem.harmonic system rebuilt
per PML reference, the eigenfrequency / frequency_response study hooks, harmonic probes and the per-element phasor
state. Host numpy (scipy in fem)."""
# exp(+j omega t); w = out-of-plane displacement [m], T = tension tensor [N/m] (sigma h of a film), D = bending stiffness
# [N m] (E h^3 / 12 (1 - nu^2)), rho_s = areal density [kg/m^2], eta = loss factor, p = pressure [Pa]. The
# loss of the material, eta_b, adds to eta in the D term alone; a film without plate elements takes it from
# bending_loss.py. A plate (bending) solve runs when any material sets bending_stiffness (the optional array exists at prepare): Hermite line elements in
# 1D, the C0 interior penalty form on P2 triangles. A hole is an element with rho_s <= 0, every tension component 0
# (material + coupled) and no bending stiffness: it carries no dofs and its outline is a free edge. Subclasses
# (solver_fem: triangles, solver_line: 1D) provide the geometry: _prepare_geometry, _element_values, _field_array,
# _new_system, _apply_coefficients, _pml, _probe_value, _element_phasors (or an own _publish), renderer; for the time
# domain (transient.py, a MembraneDynamics given at construction) also _probe_row, _group_load, _initial_rows and (triangles)
# _setup_time_port. Time domain: the system is built without a PML stretch (the ring a damping layer), the stepper at the
# first step (operators factored once: a material or coupled tension change during the run is refused), fields published
# lazily (_sync_shown: when read), probes / ports / energies recorded on the backend per step.
import math
import time
from dataclasses import dataclass, replace

import numpy as np

from ...core.backend import host_copy, to_host, write_host_into
from ...core.constants import DTYPE, FACES
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.model_check import model_check_of
from ...core.power_balance import NO_FIELD_REASON, DrivenPowerBalance
from ...core.solver_base import ONE_LONG_STEP, PhysicsSolver
from ...fem.harmonic_resonances import solve_damped_resonances, solve_harmonic_resonances, solve_system_resonances
from ...fem.resonance_search import solve_resonances_at_targets, solve_resonances_in_band
from ...fem.reduced_outputs import field_policy, wants_fields
from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver
from .bending_loss import (FINE_MESH, LAYER_CONSEQUENCE, LAYER_REFUSE, LAYER_WARN, LOW_TENSION, LOW_TENSION_SHARE,
                           SHIFT_WARN, SLACK_LOSS_REFUSE, layer_text)
from .materials import (ALPHA_ARRAY, BENDING_ARRAY, BENDING_LOSS_ARRAY, BETA_ARRAY, COEFFICIENT_ARRAYS, COUPLED_PRESSURE_SLOT,
                        COUPLED_TENSION_SLOTS, DENSITY_ARRAY, FILM_BENDING_ARRAY, LOSS_ARRAY, MEMBRANE_SCHEMA, POISSON_ARRAY, SHEET_MODULUS_ARRAY,
                        STRETCHING_LOSS_ARRAY, TENSION_ARRAYS, WIDTH_ARRAY)
from .biased_film import DOUBLE_WARN, BiasedFilm
from .renderer import STATE_FIELD_NAMES
from .stretching import INERTIA_CONSEQUENCE, INERTIA_WARN, inertia_text

DISCRETIZATIONS = {'quadratic': 2, 'linear': 1}   # setting discretization -> Lagrange order
# compression of the film at rest (_check_slack_film). Relaxed films with round holes have no compressed element on any
# mesh (r = 0.35 and 0.45 of the cell, 5 to 80 elements per cell); round-off stays under the first, real cases measured:
# sharp hole corners 0.4 % of the mean tension on 6 % of the film, stress along one axis 25 % on 70 %.
SLACK_TENSION = 1e-3     # x mean tension: smaller compression counts as none
SLACK_SHARE = 0.05       # of the film: compressed without a node surrounded by compressed elements
# The modes of the rest of the film survive a small compressed area. Modes 1 to 6 of cells with round and square holes and
# uneven stress, film against plate (area, lowest / mean tension): up to 8.6 %, 4 %: each still there within 4 %, most 2 % (the lowest
# three within 0.7 %), with at most one false mode among them, from 3 % on; 17 to 26 %, 2 %: there within 2 %, but up to 7
# false modes among them; 18 to 57 %, 14 to 69 %: nothing left to recognise.
SLACK_REFUSE = 0.10      # of the film: a film compressed on more is refused, below there is a warning
UNRESOLVED_ELEMENTS = 10  # beside unresolved steps: a sharp corner of a relaxed film gives 12 or more, round holes up to 6
SLACK_CONSEQUENCE = 'modes, motion and loss near the compressed film are mesh noise and change with every mesh'
CORNER_ADVICE = 'round the corners'
SEAM_JUMP = 0.03         # rms jump of T n across a periodic pair / mean tension: relaxed periodic cells, a / 8: 0.014 at most,
#                          a / 20: 0.012, a / 40: 0.005 (cut through holes or not); cells whose solid was on rollers: 0.08 to 0.36
LISTED_MODES = 6         # in the warnings about the loss of modes
RESONANCE_LABEL = 'membrane'                      # names the resonances in the eigen-solve summary


def _modes_text(found) -> str:
    """'f Hz (share %), ...' of [(frequency [Hz], share)]."""
    modes = ', '.join(f'{frequency:.6g} Hz ({100.0 * min(share, 1.0):.0f} %)' for frequency, share in found[:LISTED_MODES])
    return modes + (f' and {len(found) - LISTED_MODES} more' if len(found) > LISTED_MODES else '')


@dataclass(frozen=True, eq=False)
class MembraneProbe:
    """Harmonic probe of w at one location (triangles: a mesh node; 1D: x [m]) with its HarmonicProbeRecord."""
    name: str
    location: object
    record: HarmonicProbeRecord


@dataclass(frozen=True, eq=False)
class ResonanceTableMonitor:
    """Runtime object of a resonance_table feature (its result reads the solver's eigen_solve)."""
    name: str


@dataclass(frozen=True, eq=False)
class EnergyMonitor:
    """Runtime object of an energy_monitor feature: its name and stride [steps] (the result reads energy_series)."""
    name: str
    every: int


@dataclass(frozen=True, eq=False)
class MembraneCoefficients:
    """Host float64 per element: tension components [N/m] (material + coupled), loss factor, areal density, bending
    stiffness [N m] and plate Poisson ratio (0 without a plate), the hole mask, whether any loss is set (complex
    operator), the viscous damping coefficients rayleigh_alpha [1/s] / rayleigh_beta [s] (C = alpha M + beta K per
    element; 0 when unset), the loss factor of the bending term alone and the bending stiffness of a film without plate
    elements [N m] (bending_loss.py; 0 when unset). The tension components are the values at the element centres: a term
    that integrates or samples the tension takes tension_at / tension_tensor_at."""
    tension_xx: np.ndarray
    tension_yy: np.ndarray
    tension_xy: np.ndarray
    loss: np.ndarray
    density: np.ndarray
    hole: np.ndarray
    lossy: bool
    bending: np.ndarray
    poisson: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    bending_loss: np.ndarray
    film_bending: np.ndarray
    tension_field: object = None   # tension_field.TensionField where the tension varies inside a material, else None
    at_rest: bool = False   # that field is the stress of a solid alone: in equilibrium, free edges without a force
    typed: bool = False     # a material sets a part of the tension

    @property
    def viscous(self) -> bool:
        """Any element has a mass- or stiffness-proportional damping coefficient (a damping matrix C)."""
        return bool(np.any(self.alpha != 0.0) or np.any(self.beta != 0.0))

    def damping_density(self) -> np.ndarray:
        """rho_s alpha [kg/(m^2 s)] per element: the coefficient of the mass-proportional damping form."""
        return self.density * self.alpha

    def complex_bending(self) -> np.ndarray:
        """D (1 + j (eta + eta_b)) per element (complex128 with a loss, else float64)."""
        if self.bending_lossy:
            return self.bending * (1.0 + 1j * (self.loss + self.bending_loss))
        return self.bending * (1.0 + 1j * self.loss) if self.lossy else self.bending.copy()

    @property
    def bending_lossy(self) -> bool:
        """Any element has a loss of its bending term alone."""
        return bool(np.any(self.bending_loss != 0.0))

    def tension_at(self, points, elements) -> tuple:
        """(T_xx, T_yy, T_xy) [N/m] of elements (any shape s) at one point each, points (*s, d)."""
        if self.tension_field is None:
            return self.tension_xx[elements], self.tension_yy[elements], self.tension_xy[elements]
        shape = np.shape(elements)
        values = self.tension_field.at(np.reshape(points, (-1, 1, np.shape(points)[-1])), np.reshape(elements, -1))
        return tuple(np.moveaxis(values.reshape(*shape, 3), -1, 0))

    def tension_tensor_at(self):
        """The tension for a form that takes both: (n_elements, 2, 2), or f(points (m, q, 2), elements (m,)) -> (m, q, 2,
        2) where it varies."""
        if self.tension_field is None:
            return tension_tensor(self.tension_xx, self.tension_yy, self.tension_xy)
        return self.tension_field.tensor

    def lowest_tension(self) -> np.ndarray:
        """Smaller principal tension [N/m] at the element centres."""
        return (0.5 * (self.tension_xx + self.tension_yy)
                - np.hypot(0.5 * (self.tension_xx - self.tension_yy), self.tension_xy))

    def wave_speed(self, elements, omega=0.0) -> float:
        """Largest phase speed [m/s] over the elements (bool mask) with mass and a restoring force: of the propagating
        plate wave at omega [rad/s], c^2 = (T + sqrt(T^2 + 4 D rho_s omega^2)) / (2 rho_s) (T = the largest principal
        tension, above max(T_xx, T_yy) with shear T_xy; D the bending stiffness; = T / rho_s without D or at omega 0); 0
        if none."""
        mean = 0.5 * (self.tension_xx + self.tension_yy)
        radius = np.hypot(0.5 * (self.tension_xx - self.tension_yy), self.tension_xy)
        tension = np.maximum(mean + radius, 0.0)   # the fastest film wave runs along the largest principal tension
        bending_term = 4.0 * self.bending * self.density * float(omega) ** 2
        squared = np.zeros_like(tension)
        usable = elements & (self.density > 0.0)
        squared[usable] = ((tension[usable] + np.sqrt(tension[usable] ** 2 + bending_term[usable]))
                           / (2.0 * self.density[usable]))
        usable &= squared > 0.0
        if not usable.any():
            return 0.0
        return float(np.sqrt(np.max(squared[usable])))


def _rise(gains):
    """Relative rise of a frequency whose omega^2 rises by `gains`."""
    return np.sqrt(1.0 + np.maximum(gains, 0.0)) - 1.0


def tension_tensor(xx, yy, xy) -> np.ndarray:
    """(n, 2, 2) symmetric tension tensor [N/m] of its components (n,)."""
    tensor = np.empty((len(xx), 2, 2))
    tensor[:, 0, 0], tensor[:, 1, 1] = xx, yy
    tensor[:, 0, 1] = tensor[:, 1, 0] = xy
    return tensor


class MembraneBase(BiasedFilm, PhysicsSolver):
    """Membrane solver shared part (module header); the studies drive it through solve_eigenfrequencies /
    select_resonance and reset_frequency_response / solve_frequency_response (step does nothing)."""

    name = 'membrane'
    type_label = 'membrane'
    material_schema = dict(MEMBRANE_SCHEMA)
    coordinate_grids = ('cartesian',)
    conformal_locator = None     # moot: no tensor walls
    source_slots = (*COUPLED_TENSION_SLOTS, COUPLED_PRESSURE_SLOT)

    def __init__(self, domain, *, linear_solver=None, eigen_solver=None, target_frequency=0.0,
                 discretization='quadratic', pml_frequency=None, dynamics=None):
        if discretization not in DISCRETIZATIONS:
            raise ValueError(f"discretization must be one of {', '.join(DISCRETIZATIONS)}, got {discretization!r}")
        target_frequency = float(target_frequency)
        if not (math.isfinite(target_frequency) and target_frequency >= 0.0):
            raise ValueError(f'membrane target_frequency must be finite and >= 0 Hz, got {target_frequency!r}')
        if pml_frequency is not None and not (math.isfinite(float(pml_frequency)) and float(pml_frequency) > 0.0):
            raise ValueError(f'membrane pml_frequency must be None or a finite value > 0 Hz, got {pml_frequency!r}')
        self.order = DISCRETIZATIONS[discretization]
        self.target_frequency = target_frequency
        self.pml_frequency = None if pml_frequency is None else float(pml_frequency)
        self.linear_solver = linear_solver   # 'linear' sparse_direct runtime (None: the system's private SuperLU)
        self.dynamics = dynamics             # transient.MembraneDynamics of a time_dependent study, else None
        self._owns_eigen_solver = eigen_solver is None
        self.eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
        self.prepare(domain)

    long_step = ONE_LONG_STEP   # implicit generalised-alpha / Newmark, a factor per step size
    film_elasticity = {}        # material name -> (E [Pa], nu, thickness [m] or None, its source), see film_rigidity
    film_thickness = None       # [m] of the solid whose stress is the tension (coupling solid_membrane_tension)
    material_masks = ()         # (material name, mask per element) of the build, for refusals that name a material
    _compressed_materials = ()  # names of the materials set to a compressive tension (buckling_cause)
    damping_check = None        # ModelCheck of a negative loss_factor / Rayleigh damping (None: the domain's)

    def _label(self):
        return f"membrane '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the material arrays, allocate the per-element state and slots (clears conditions, loads and
        probes); the harmonic system is built at the first solve (its PML strength needs the reference frequency)."""
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        self.bending = BENDING_ARRAY in set(domain.materials.property_names())   # plate: a material sets D
        self.fields = {name: self.xp.zeros(self._field_shape(), dtype=DTYPE)
                       for name in STATE_FIELD_NAMES + COUPLED_TENSION_SLOTS}
        self.eigen_solve = None          # fem.harmonic_resonances.HarmonicResonanceSolve of the last eigen solve
        self.resonance_region = None     # (bool per element, min_region_fraction) of a resonance_table selection
        self._power_balance = DrivenPowerBalance('drawn film (without mirror images)')
        self.steady_states = None        # steady_state_report.SteadyStateReport of the last nonlinear_vibration study
        self.selected_resonance = None   # 1-based resonance shown, None = a driven solve (or nothing)
        self.response_frequency = None   # [Hz] of the shown driven solve
        self.probes = []
        self.system = None
        self._system_key = None
        self._pml_of = None   # (omega_reference, coefficients, mesh, PML stretch) of the last _ready_system
        self._coefficients = None
        self._widths = None   # width [m] per element of a ribbon (1D, _ribbon), None: a film of 1 m along y
        self._coefficients_dirty = True
        self._coefficients_applied = False   # the system holds the current coefficients
        self._response_reference = None  # [Hz] PML reference of the running frequency response
        self.reduced_sweep = None        # info of the reduced sweep model (plan_frequency_response) or None
        self._field_policy = None        # fields of a sweep (fem.reduced_outputs.field_policy) or None = all
        self._unpublished_frequency = None   # [Hz] solved without publishing its fields (field policy)
        self.n_frequency_solves = 0
        self.assembly_seconds = 0.0      # host wall time of _ready_system (dof maps, PML, assembly, pencil)
        # time domain: loads by time function {key: (function or None = 1, [(kind, payload)])}, initial values
        # [(element mask, displacement, velocity)], energy monitors, time-domain ports, the stepper and what is shown
        self._load_groups = {}
        self.clamp_pads = []     # resonance_rows.ClampPad: clamps with a mobility
        self._coupled_points = None      # set_coupled_tension_points (replaced, never written in place)
        self._coupled_pressure = None    # coupled_pressure slot: host float64 [Pa] per element (None: no coupling)
        self._initial_values = []
        self.energy_monitors = []
        self.time_ports = []
        self.stepper = None
        self.transient_time = None       # [s] of the shown time-domain state, None outside the time domain
        self._shown_step = None          # stepper.n_steps of the shown state
        self._probe_columns = {}         # probe name -> column of the stepper's output rows
        self._time_step_text = ''        # what the log says about the fitted time step (_fit_time_step)
        self._dilution = None            # (eigen solve, factors) of dilution_factors
        self._low_tension_told = self._bending_told = False
        self._reruns = 0                 # study runs before this one on the kept build (reset_records)
        self._unresolved_text = ''       # places of _check_unresolved_tension that _warn_film_loss has not told yet
        self._material_index = None      # material number per element (_material_numbers)
        self._material_names = []
        self._judge = None               # (system, coefficients, bending_check.BendingJudge) of a driven sweep
        self._bent = None                # (system, plate bending form) of _bending_operator, kept in a reused sweep
        self._region_systems = {}        # domain_energy: mask key -> (system, region stiffness, region mass)
        self._duffing = None             # (eigen solve, stretching, rows) of duffing_rows
        self._stretching = None          # (system, stretching.StretchingBase or None) of stretching()
        # rest shape (rest_shape.py): electrodes, static pressures [(element mask, Pa)], the RestShape of the harmonic
        # systems with its raised tension and RestExtension, the last electrostatic_pull_in curve
        self.electrodes = []
        self._static_pressure = None
        self._rest = self._rest_tension = self._rest_extension = None
        self.pull_in = None
        self._prepare_geometry()
        self._show_values(np.zeros(self._n_full(), dtype=np.complex128))

    def finalize(self) -> None:
        """Read the coefficients once: a negative or non-finite areal density, a model of holes only, or stretching film
        that joins film without a sheet Young modulus fails here."""
        self._read_coefficients()
        self._material_numbers()
        self._check_stretching()
        self._compressed_materials = self._materials_of(self._compressed_elements()[0])
        self.material_masks = ()   # element masks of the build: not kept for the run

    def materials_changed(self, names) -> None:
        if set(names) & (COEFFICIENT_ARRAYS | {SHEET_MODULUS_ARRAY, STRETCHING_LOSS_ARRAY}):
            self._coefficients_dirty = True
            self._compressed_materials = ()   # read off the masks at finalize, which are gone

    def solve_start(self, t) -> None:
        if self.dynamics is not None:
            self._ensure_stepper(float(t))

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Time domain (dynamics set): one step of dt [s] from t (the stepper built at the first one); else nothing (the
        eigenfrequency and frequency_response studies call their hooks)."""
        if self.dynamics is None or dt is None or not math.isfinite(dt):
            return
        self._advance(float(t), float(dt), 1)

    def advance_ticks(self, n_ticks, t, dt, stop_time):
        """MultiphysicsRunner hand-off: up to n_ticks steps of dt while t < stop_time (one finiteness check per chunk);
        returns (ticks run, t after them). Without dynamics the ticks pass with nothing to do."""
        count = 0
        end = float(t)
        while count < int(n_ticks) and end < stop_time:
            end += float(dt)
            count += 1
        if count and self.dynamics is not None:
            self._advance(float(t), float(dt), count)
        return count, end

    def _advance(self, t, dt, count) -> None:
        stepper = self._ensure_stepper(t)
        if abs(stepper.t - t) > 1e-6 * dt:
            raise RuntimeError(f'{self._label()}: the runner steps from t = {t:.9g} s, the membrane state is at '
                               f'{stepper.t:.9g} s')
        if self._coefficients_dirty or self.system is None:
            raise ValueError(f'{self._label()}: a material, coupled tension or condition changed during the time-domain '
                             'run; the membrane factors its operators once (set them before the first step)')
        for _ in range(count):
            stepper.step(dt)
        stepper.check_finite()

    variable_time_step = True

    def time_step_refusal(self) -> str:
        return ('its guide ports read the amplitude of their carrier from equal time steps' if self.time_ports else '')

    def set_time_step(self, time_step) -> None:
        self.dynamics = replace(self.dynamics, time_step=float(time_step))

    def dt_limit(self) -> float:
        return math.inf if self.dynamics is None else float(self.dynamics.time_step)

    def state(self) -> dict:
        """Per element (1D: per cell) w_re / w_im / w_abs of the shown solution, the coupled slots and the materials."""
        self._sync_shown()
        state = dict(self.fields)
        materials = self.domain.materials
        for name in materials.property_names():
            if name in COEFFICIENT_ARRAYS:
                state[name] = getattr(materials, name)
        return state

    def inject_source(self, name: str, array) -> None:
        """Write a source slot, one value per element (1D: per cell): a coupled tension [N/m], added to the material
        tension, or coupled_pressure [Pa] along +z, added to the pressure loads (_set_coupled_pressure)."""
        if name not in self.source_slots:
            raise ValueError(f"{self._label()} accepts sources {', '.join(self.source_slots)}; got '{name}'")
        if name == COUPLED_PRESSURE_SLOT:
            self._set_coupled_pressure(self._host_array(array))
            return
        target = self.fields[name]
        values = self.xp.asarray(array, dtype=DTYPE)
        if values.size != target.size:
            raise ValueError(f"{self._label()}: source '{name}' needs {target.size} values (one per element / cell), "
                             f'got {values.size}')
        values = values.reshape(target.shape)
        if bool(self.xp.array_equal(values, target)):   # a kept background solid hands over the same tension again
            return
        self.xp.copyto(target, values)
        self._coupled_points = None   # those of the old tension (set_coupled_tension_points follows the slots)
        self._coefficients_dirty = True

    def set_coupled_tension_points(self, values) -> None:
        """The coupled tension [N/m] inside the elements, (n_elements, 6, 3) (xx, yy, xy) at the P2 nodes of each, beside
        its slots (written first); None: one value per element is all there is."""
        kept = self._coupled_points
        if values is kept or (values is not None and kept is not None and np.array_equal(values, kept)):
            return
        self._coupled_points = values
        self._coefficients_dirty = True

    def _set_coupled_pressure(self, values) -> None:
        """Keep the coupled pressure [Pa] (host, one value per element; 0 in a PML ring). Time domain: the running
        stepper takes it from its next step on (load vector only, the factors stay); else the system is rebuilt with
        it at the next solve. Unchanged values change nothing."""
        values = np.array(values, dtype=np.float64).reshape(-1)
        if values.size != self._n_elements():
            raise ValueError(f"{self._label()}: source '{COUPLED_PRESSURE_SLOT}' needs {self._n_elements()} values "
                             f'(one per element / cell), got {values.size}')
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{self._label()}: source '{COUPLED_PRESSURE_SLOT}' is not finite in every element")
        values[~self._stretch_window()] = 0.0
        if self._coupled_pressure is not None and np.array_equal(values, self._coupled_pressure):
            return
        self._coupled_pressure = values
        if self.stepper is not None:
            self.stepper.set_coupled_load(self._coupled_load(self.system))
        elif self.dynamics is None:   # time domain: read when the stepper is built (_ensure_stepper)
            self._discard_system()

    def _coupled_load(self, system) -> np.ndarray:
        """Host free-dof load of the coupled pressure (the time domain's extra load column)."""
        load = np.asarray(self._group_load(system, [('pressure', (self._coupled_pressure,))]))
        return load.real[system.pencil.free]

    def _total_pressure(self) -> np.ndarray:
        """Complex pressure amplitude [Pa] per element of the driven solve: the features plus the coupled one."""
        if self._coupled_pressure is None:
            return self._pressure.copy()
        return self._pressure + self._coupled_pressure

    def set_conformal_boundaries(self, locator) -> None:
        """solver_defaults.conformal_boundaries: nothing to do."""

    # --- properties, counters ---------------------------------------------------
    @property
    def n_solves(self) -> int:
        return self.n_frequency_solves

    def work_counters(self) -> dict:
        """Driven solves, assemblies and assembly_seconds (system build wall time); the private eigen / linear
        runtimes' counters when no build runtime counts them (scripts)."""
        counters = {'frequency_solves': self.n_frequency_solves,
                    'assemblies': 0 if self.system is None else self.system.n_assemblies,
                    'assembly_seconds': self.assembly_seconds}
        if self._owns_eigen_solver and self.eigen_solver.n_eigen_solves:
            counters.update(self.eigen_solver.work_counters())
        if self.linear_solver is None and self.system is not None and self.n_frequency_solves:
            counters.update({f'private_{name}': value
                             for name, value in self.system.linear_solver.work_counters().items()
                             if name != 'back_end'})
        return counters

    def solve_summary(self):
        """One log line: unknowns, assemblies and driven solves (None before a system exists)."""
        system = self.system
        if system is None or system.pencil is None:
            return None
        pencil = system.pencil
        kind = 'plate (bending + tension)' if self.bending else 'membrane'
        text = (f'host {self._element_text()} {kind}: {pencil.free.size:,} free + {pencil.fixed.size:,} clamped '
                f'unknowns, {system.n_assemblies} assemblies, {self.n_frequency_solves} driven solves')
        stepper = self.stepper
        if stepper is not None and stepper.stretching is not None and stepper.n_steps:
            text += f', {stepper.stretch_iterations / stepper.n_steps:.2f} stretching iterations per step'
        return text + (f'; {self._time_step_text}' if self._time_step_text else '')

    def _element_text(self) -> str:
        return f'P{self.order}'

    # --- coefficients and the system ------------------------------------------------
    def _host_array(self, array) -> np.ndarray:
        return self._element_values(np.asarray(to_host(array), dtype=np.float64))

    def _read_coefficients(self) -> MembraneCoefficients:
        """MembraneCoefficients of the materials + coupled slots (cached until a material or slot changes)."""
        if self._coefficients is not None and not self._coefficients_dirty:
            return self._coefficients
        materials = self.domain.materials
        present = set(materials.property_names())

        def material(name):
            if name not in present:
                return np.zeros(self._n_elements())
            return self._host_array(getattr(materials, name))

        material_tension = [material(name) for name in TENSION_ARRAYS]
        coupled_tension = [self._host_array(self.fields[slot]) for slot in COUPLED_TENSION_SLOTS]
        loss, density = material(LOSS_ARRAY), material(DENSITY_ARRAY)
        bending, poisson = material(BENDING_ARRAY), material(POISSON_ARRAY)
        alpha, beta = material(ALPHA_ARRAY), material(BETA_ARRAY)
        bending_loss, film_bending = material(BENDING_LOSS_ARRAY), material(FILM_BENDING_ARRAY)
        raised = self._rest_tension      # the stretching of a deflected rest shape (_bring_to_rest), None: a flat film
        if WIDTH_ARRAY in present:
            material_tension, density, bending, film_bending = self._ribbon(
                material(WIDTH_ARRAY), material_tension, coupled_tension, density, bending, film_bending, poisson)
        tension = {name: first + second for name, first, second in zip(TENSION_ARRAYS, material_tension, coupled_tension)}
        if raised is not None:
            centre = raised[:, None] * [1.0, 0.0, 0.0] if raised.ndim == 1 else raised[:, 6]
            tension = {name: values + centre[:, row] for row, (name, values) in enumerate(tension.items())}
        for name, values in (*tension.items(), (LOSS_ARRAY, loss), (DENSITY_ARRAY, density), (BENDING_ARRAY, bending),
                             (POISSON_ARRAY, poisson), (ALPHA_ARRAY, alpha), (BETA_ARRAY, beta),
                             (BENDING_LOSS_ARRAY, bending_loss), (FILM_BENDING_ARRAY, film_bending)):
            if not np.all(np.isfinite(values)):
                raise ValueError(f'{self._label()}: {name} is not finite in every element')
        if (density < 0.0).any():
            raise ValueError(f'{self._label()}: areal_density must be >= 0 in every element (min {density.min():.4g} '
                             'kg/m^2)')
        damping_check = self.damping_check or model_check_of(self.domain)
        for name, values, unit in ((LOSS_ARRAY, loss, ''), (ALPHA_ARRAY, alpha, ' 1/s'), (BETA_ARRAY, beta, ' s'),
                                   (BENDING_LOSS_ARRAY, bending_loss, '')):
            if (values < 0.0).any():
                damping_check.refuse(f'{self._label()}: {name} must be >= 0 in every element (min {values.min():.4g}'
                                     f'{unit})', 'negative damping feeds energy into the film: resonances grow '
                                     '(negative Q) and a time-domain run grows exponentially',
                                     key=(self.name, name, 'negative'))
        if (bending < 0.0).any():
            raise ValueError(f'{self._label()}: bending_stiffness must be >= 0 in every element (min '
                             f'{bending.min():.4g} N m)')
        if ((poisson <= -1.0) | (poisson > 0.5)).any():
            raise ValueError(f'{self._label()}: plate_poisson_ratio must lie in (-1, 0.5] in every element')
        hole = ((density <= 0.0) & (tension['tension_xx'] == 0.0) & (tension['tension_yy'] == 0.0)
                & (tension['tension_xy'] == 0.0) & (bending == 0.0))
        if hole.all():
            raise ValueError(f'{self._label()}: no element has tension or areal_density, so there is no membrane: '
                             'assign a material with tension and areal_density')
        self._check_bending_loss(bending, bending_loss, film_bending, hole)
        self._coefficients = MembraneCoefficients(tension['tension_xx'], tension['tension_yy'],
                                                  tension['tension_xy'], loss, density, hole, bool(np.any(loss != 0.0)),
                                                  bending, poisson, alpha, beta, bending_loss, film_bending,
                                                  self._tension_field(np.stack(material_tension, axis=1),
                                                                      np.stack(coupled_tension, axis=1), hole,
                                                                      centre if raised is not None and raised.ndim == 1
                                                                      else raised),
                                                  typed=bool(np.any(material_tension)))
        if self._coefficients.tension_field is not None and not self._coefficients.typed and raised is None:
            self._coefficients = replace(self._coefficients, at_rest=True)
        self._coefficients_dirty = False
        self._coefficients_applied = False
        self._drop_derived_operators()   # those of the old coefficients
        return self._coefficients

    def _ribbon(self, width, tension, coupled, density, bending, film_bending, poisson) -> tuple:
        """(tension components, areal density, bending and film bending stiffness) of a ribbon of this width [m] per
        element: times the width (1D models)."""
        raise ValueError(f'{self._label()}: {WIDTH_ARRAY} is the width of a ribbon in a 1D model; a 2D model draws it')

    _tension_unit = 'N/m'   # of MembraneCoefficients' tension in messages
    _ribbon_hint = ''       # why a film between two clamps is slack (2D), in messages

    def _plate_advice(self, coefficients) -> str:
        """The cure of a film that is too slack to go without bending."""
        instead = f' in place of {FILM_BENDING_ARRAY}' if coefficients.film_bending.any() else ''
        layers = (', with the first elements at clamped edges at most twice as high as sqrt(D / T)'
                  if coefficients.bending_lossy else '')
        return f'{BENDING_ARRAY} (a plate){instead}{layers}'

    def _check_bending_loss(self, bending, bending_loss, film_bending, hole) -> None:
        """ValueError for a bending loss without a bending stiffness to act on, for both kinds of bending stiffness in
        one model and for a film stiffness off quadratic elements."""
        if (film_bending < 0.0).any():
            raise ValueError(f'{self._label()}: {FILM_BENDING_ARRAY} must be >= 0 in every element (min '
                             f'{film_bending.min():.4g} N m)')
        if self.bending and film_bending.any():
            raise ValueError(f'{self._label()}: {FILM_BENDING_ARRAY} and {BENDING_ARRAY} in one model: with '
                             f'{BENDING_ARRAY} the whole film is a plate, whose bending is solved; set one of the two')
        bare = np.flatnonzero((bending_loss != 0.0) & (bending + film_bending == 0.0) & ~hole)
        if bare.size:
            raise ValueError(f'{self._label()}: {BENDING_LOSS_ARRAY} acts on the bending of the film, but the film '
                             f'{self._places_text(bare)} has no bending stiffness: set {BENDING_ARRAY} (a plate; any '
                             f'film, ribbons too) or {FILM_BENDING_ARRAY} (a film held all round, or a 1D model)')
        if np.any(bending_loss * film_bending != 0.0) and self.order != 2:
            raise ValueError(f'{self._label()}: {BENDING_LOSS_ARRAY} needs discretization quadratic (the curvature of '
                             'the film)')

    def _material_numbers(self) -> np.ndarray:
        """Number (1, 2, ...; 0: none) of the material that paints each element in _material_names; read off the masks of
        the build at the first call (finalize), kept for the run."""
        if self._material_index is None:
            self._material_index = np.zeros(self._n_elements(), dtype=np.int32)
            for number, (_, mask) in enumerate(self.material_masks, start=1):
                self._material_index[self._element_values(np.asarray(to_host(mask), dtype=np.float64)) != 0.0] = number
            self._material_names = [name for name, _ in self.material_masks]
        return self._material_index

    def _material_regions(self, hole) -> np.ndarray:
        """Number of the material per element, -1 on holes: the tension may jump across their borders."""
        return np.where(hole, -1, self._material_numbers())

    def _tension_field(self, material, coupled, hole, raised=None):
        """tension_field.tension_field of the tensions (n_elements, 3) that the materials set and that a coupling wrote, and
        of the stretching at rest (a line: (n_elements, 3), triangles: RestShape.raised)."""
        raise NotImplementedError

    def _check_slack_film(self, coefficients) -> None:
        """Judge the tension at rest before a solve (every study): a film without bending that is compressed over an area
        of more than SLACK_REFUSE is refused (its shortest waves grow fastest: no mode, no motion converges with the
        mesh), a smaller one warned about; a plate is warned about when the compressed area is wider than it can hold
        flat."""
        lowest = self._slack_tension(coefficients)
        film = self._solved_elements() & self._stretch_window() & ~coefficients.hole
        if not film.any() or not (lowest[film] < 0.0).any():
            return
        areas = self._element_measures(self.system)
        highest = coefficients.tension_xx + coefficients.tension_yy - coefficients.lowest_tension()
        reference = np.average(np.maximum(np.abs(coefficients.lowest_tension()), np.abs(highest))[film],
                               weights=areas[film])
        compressed = film & (lowest < -SLACK_TENSION * reference)
        if not compressed.any():
            return
        plate = coefficients.bending > 0.0
        for elements, bends in ((compressed & ~plate, False), (compressed & plate, True)):
            share = float(areas[elements].sum() / areas[film].sum())
            if share == 0.0 or not (share > SLACK_SHARE or self._holds_inner_node(compressed)):
                continue
            worst = int(np.flatnonzero(elements)[np.argmin(lowest[elements])])
            names = ', '.join(f"'{name}'" for name in self._materials_of(elements))
            text = (f"the film{f' (material {names})' if names else ''} is compressed at rest on {100.0 * share:.3g} % of "
                    f'the film area, down to {float(lowest[worst]):.4g} {self._tension_unit} {self._element_places(np.array([worst]))}')
            if not bends and share <= SLACK_REFUSE:
                model_check_of(self.domain).warn(
                    f'{self._label()}: {text}', 'modes and motion near it may be mesh noise, and false modes can stand '
                    f'between the right ones: {CORNER_ADVICE} of the holes, raise the tension there, or use '
                    f'{BENDING_ARRAY} (a plate)', key=(self.name, 'slack film'))
                continue
            if not bends:
                model_check_of(self.domain).refuse(
                    f'{self._label()}: {text}. Without bending such a film has no valid mode or motion: it wrinkles as '
                    f'finely as the mesh allows. Set {self._plate_advice(coefficients)}, or raise the tension there'
                    f'{self._ribbon_hint}', SLACK_CONSEQUENCE, key=(self.name, 'slack film'))
                continue
            width = self._region_width(elements)
            length = math.pi * math.sqrt(float(np.average(coefficients.bending[elements], weights=areas[elements]))
                                         / -float(np.average(lowest[elements], weights=areas[elements])))
            if width > length:
                model_check_of(self.domain).warn(
                    f'{self._label()}: {text}, about {width:.3g} m wide; a supported plate of this stiffness and '
                    f'compression buckles from {length:.3g} m (pi sqrt(D / |T|))',
                    'the film may be buckled at rest, and the results are those of small motion about the flat film',
                    key=(self.name, 'slack plate'))

    def _check_unresolved_tension(self, coefficients) -> None:
        """Warn when a bending loss rests on a tension that steps inside a material or that the mesh does not resolve
        (tension_field: stepped, unresolved)."""
        field = coefficients.tension_field
        if field is None or not coefficients.bending_lossy:
            return
        if field.stepped.size and field.origins.shape[1] == 2:
            model_check_of(self.domain).warn(
                f'{self._label()}: {BENDING_LOSS_ARRAY}: the tension steps inside one material '
                f'{self._places_text(field.stepped)}', 'the loss of the kink there is right only where the edges of the '
                'mesh follow the step (else it changes from mesh to mesh by tens of percent): draw the film on one side '
                'of the step as an object of its own', key=(self.name, 'tension step'))
        # a plate under the solid's own stress converges at a sharp corner too: bending_check judges what is left
        if field.unresolved.size < UNRESOLVED_ELEMENTS or (self.bending and self._coupled_points is not None):
            return
        text = f'the tension changes faster than the mesh can follow {self._places_text(field.unresolved)}'
        if not self.bending:
            self._unresolved_text = text   # told after the solve, with the modes concerned (_warn_film_loss)
            return
        model_check_of(self.domain).warn(
            f'{self._label()}: {BENDING_LOSS_ARRAY}: {text}', 'the bending loss of modes that bend there does not converge '
            f'with the mesh at the sharp corner of a hole: {CORNER_ADVICE}; elsewhere, refine the mesh',
            key=(self.name, 'unresolved tension'))

    def _check_periodic_tension(self, coefficients) -> None:
        """Bloch cells: warn when the tension of a material does not continue across a periodic pair of sides."""

    def _check_pulled_sides(self, system, coefficients) -> None:
        """Triangles: warn when a tension typed in the materials pulls across free edges of the film."""

    def _check_fine_film_mesh(self, coefficients) -> None:
        """Warn where the film's elements are so small against sqrt(D / T) that the loss form is no small part of the
        stiffness at the scale of the mesh: the solved film then avoids the bending it should show."""
        if self.bending or not coefficients.bending_lossy:
            return
        areas = self._element_measures(self.system)
        sizes = self._element_sizes_squared()
        film = (coefficients.film_bending * coefficients.bending_loss > 0.0) & self._stretch_window() & ~coefficients.hole
        tension = np.maximum(self._slack_tension(coefficients), 0.0)
        fine = film & (coefficients.film_bending * coefficients.bending_loss > FINE_MESH * sizes * tension)
        if areas[fine].sum() > 0.1 * areas[film].sum():
            model_check_of(self.domain).warn(
                f'{self._label()}: {BENDING_LOSS_ARRAY}: the elements are too small for a film without bending '
                f'{self._places_text(np.flatnonzero(fine))}: {BENDING_LOSS_ARRAY} (sqrt(D / T) / element size)^2 is above '
                f'{FINE_MESH:g}', 'the Q factor comes out too high and rises as the mesh is refined: take larger '
                f'elements or, where the film is hardly pulled in one direction, {self._plate_advice(coefficients)}',
                key=(self.name, 'fine film mesh'))

    def _slack_tension(self, coefficients) -> np.ndarray:
        """Per element, the tension [N/m] whose sign decides whether short waves are held."""
        return coefficients.lowest_tension()

    def _element_sizes_squared(self) -> np.ndarray:
        raise NotImplementedError

    def _holds_inner_node(self, elements) -> bool:
        """The bool elements surround a mesh node completely: the area is resolved, no round-off beside an edge."""
        raise NotImplementedError

    def _region_width(self, elements) -> float:
        """Width [m] of the widest connected piece of the bool elements (4 area / outline; 1D: its length)."""
        raise NotImplementedError

    def _refuse_slack_layer(self, elements) -> None:
        raise ValueError(f'{self._label()}: {BENDING_LOSS_ARRAY}: the film {self._places_text(elements)} has no tension '
                         'across a clamped edge or a kink there, so it has no thin edge layer whose loss is known: solve '
                         f'the bending instead ({BENDING_ARRAY} in place of {FILM_BENDING_ARRAY})')

    def _judge_layers(self, elements, ratios) -> None:
        """Refuse or warn when the first plate elements at the clamped edges are too high for the edge layer that holds
        most of the bending loss (bending_loss.LAYER_WARN / LAYER_REFUSE)."""
        if not ratios.size or ratios.max() <= LAYER_WARN:
            return
        worst = float(ratios.max())
        text = (f'{BENDING_LOSS_ARRAY}: {layer_text(worst)} ({self._element_places(elements[np.argsort(-ratios)])})')
        if worst > LAYER_REFUSE:
            model_check_of(self.domain).refuse(f'{self._label()}: {text}', LAYER_CONSEQUENCE,
                                               key=(self.name, BENDING_LOSS_ARRAY, 'layer'))
        else:
            model_check_of(self.domain).warn(f'{self._label()}: {text}', key=(self.name, BENDING_LOSS_ARRAY, 'layer'))

    def _ready_system(self, omega_reference):
        """The harmonic system for a PML reference angular frequency [rad/s] (rebuilt when the PML stretch changes),
        its coefficients brought up to date and assembled (timed: assembly_seconds, the seconds_counter of the
        estimate's build items, definition._build_items): callers do not wrap it in another timed group, and later work
        on the system (Bloch / per-frequency reduction, port DtN) stays in the study's untimed rest."""
        self._bring_to_rest()
        started = time.perf_counter()
        coefficients = self._read_coefficients()
        cached, mesh = self._pml_of, getattr(self.domain, 'mesh', None)   # a sweep keeps one reference: build once
        if cached is None or not (cached[0] == omega_reference and cached[1] is coefficients and cached[2] is mesh):
            cached = self._pml_of = (omega_reference, coefficients, mesh, self._pml(omega_reference, coefficients))
        pml = cached[3]
        key = None if pml is None else tuple((face, pml.widths[face], pml.strength[face]) for face in pml.faces)
        if self.system is None or key != self._system_key:
            self._release_factor()
            self.system = self._new_system(pml)
            self._system_key = key
            self._coefficients_applied = False
        if not self._coefficients_applied:
            self._check_slack_film(coefficients)
            self._check_unresolved_tension(coefficients)
            self._check_fine_film_mesh(coefficients)
            self._check_periodic_tension(coefficients)
            self._check_pulled_sides(self.system, coefficients)
            self._apply_coefficients(self.system, coefficients)
            if self._rest is not None:
                self._extend_system(self.system)
            self._coefficients_applied = True
        self.system.ensure_assembled()   # here, not lazily inside the first solve: the build timer holds it
        self.assembly_seconds += time.perf_counter() - started
        return self.system

    def _discard_system(self) -> None:
        """A condition or load changed: the next solve rebuilds the system (features apply before any solve)."""
        self._release_factor()
        self.system = None
        self._system_key = None
        if self._rest is not None:
            self._forget_rest()
        self._drop_derived_operators()

    def _drop_derived_operators(self) -> None:
        """Forget the operators built from the system and its coefficients: the regions of domain_energies, the judge of the
        bending loss and the stretching (its in-plane factor freed)."""
        self._region_systems, self._bent, self._judge = {}, None, None
        kept, self._stretching = self._stretching, None
        if kept is not None and kept[1] is not None:
            kept[1].release()

    def _release_factor(self) -> None:
        """Free the driven factor of the system being replaced (a cuDSS factor lives outside the cupy pool; within one
        system the next frequency refactorises it in place: factorize_host(previous=), plan kept)."""
        factor = None if self.system is None else self.system.factor
        release = getattr(factor, 'release', None)
        if release is not None:
            release()

    # --- outer face API (the definition callbacks; _valid_faces: FACES, a 1D line LINE_FACES) ----------------------
    _valid_faces = FACES

    def _check_face(self, face) -> None:
        if face not in self._valid_faces:
            raise ValueError(f'{self._label()}: unknown face {face!r}; expected one of {self._valid_faces}')

    def clamp_face(self, face) -> None:
        """Hold w = 0 (with bending also the normal slope) on an outer face / line end (the window edge; with a PML on
        that face its outer side, held anyway)."""
        self._check_face(face)
        self._face_clamps.add(face)
        self._discard_system()

    def add_clamp_mobility(self, name, mobility, face='', edges=None) -> None:
        """resonance_rows.ClampPad of a clamped outer face or of clamped mesh edges: its force and the Q of the loss into
        it in the resonance table."""
        from .resonance_rows import ClampPad
        self.clamp_pads.append(ClampPad(name, mobility, face, edges))

    def support_face(self, face) -> None:
        """Hold w = 0 on an outer face / line end, its slope free (simply supported; = clamp_face without bending)."""
        self._check_face(face)
        self._face_supports.add(face)
        self._discard_system()

    def symmetry_face(self, face) -> None:
        """Even mirror plane on an outer face / line end: with bending the normal slope held (2D: Nitsche) and w free;
        a film / string keeps its free edge."""
        self._check_face(face)
        self._face_symmetries.add(face)
        self._discard_system()

    def add_face_force(self, face, force, time_function=None) -> None:
        """Add a transverse force per length [N/m] (complex amplitude; time domain: times time_function(t), None = 1)
        along an outer face / at a line end (1D: per length along y); a held face drops it."""
        self._check_face(face)
        self._face_forces[face] = self._face_forces.get(face, 0.0) + complex(force)
        self._record_load(time_function, 'face', face, complex(force))
        self._discard_system()

    def _record_load(self, time_function, kind, *payload) -> None:
        """Keep a load for the time domain in the group of its time function (None = the constant 1): ('pressure',
        complex per element), ('face', face, force), ('edges', mesh edges, force), ('point', point, force)."""
        key = None if time_function is None else id(time_function)
        self._load_groups.setdefault(key, (time_function, []))[1].append((kind, payload))

    # --- eigenfrequency study hooks -------------------------------------------
    def set_resonance_region(self, element_mask, min_fraction=0.0) -> None:
        """Region of the resonance table (bool per element / cell, field-shaped or (n_elements,)): every resonance
        reports its energy share there (region_energy_fraction), those below min_fraction [0, 1] are dropped."""
        min_fraction = float(min_fraction)
        if not 0.0 <= min_fraction <= 1.0:
            raise ValueError(f'{self._label()}: min_region_fraction must lie in [0, 1], got {min_fraction!r}')
        mask = np.asarray(to_host(element_mask), dtype=bool)
        mask = mask.reshape(-1) if mask.size == self._n_elements() else self._element_values(mask) != 0.0
        if not mask.any():
            raise ValueError(f'{self._label()}: the resonance region selects no element')
        self.resonance_region = (mask, min_fraction)

    def _region_filters(self) -> dict:
        """region_elements / min_region_fraction keywords of the resonance solves ({} without a region)."""
        if self.resonance_region is None:
            return {}
        mask, min_fraction = self.resonance_region
        return {'region_elements': mask, 'min_region_fraction': min_fraction}

    def solve_eigenfrequencies(self, n_resonances):
        """Up to n_resonances resonances nearest target_frequency (fem.harmonic_resonances on K u = omega^2 M u, the
        quadratic (K + j omega C - omega^2 M) u = 0 with viscous damping, clamped dofs held at 0, PML strength set at
        pml_frequency or the target; the resonance table's region filter) -> HarmonicResonanceSolve."""
        self.eigen_solve = None
        reference = self.pml_frequency if self.pml_frequency is not None else self.target_frequency
        system = self._ready_system(2.0 * math.pi * reference)
        self.eigen_solve = solve_system_resonances(system, self.target_frequency, n_resonances,
                                                   eigen_solver=self.eigen_solver, label=RESONANCE_LABEL, damped=True,
                                                   buckling_cause=self.buckling_cause, **self._region_filters())
        self.selected_resonance = None
        self._judge_resonances(self.eigen_solve)
        return self.eigen_solve

    def solve_eigenfrequencies_targets(self, n_resonances, target_frequencies):
        """Union of the n_resonances resonances nearest each target [Hz] (fem.resonance_search; PML strength at
        pml_frequency, else the mean target), frequency order -> HarmonicResonanceSolve."""
        targets = [float(target) for target in target_frequencies]
        reference = sum(targets) / len(targets) if targets else self.target_frequency
        return self._multi_shift_solve(reference, lambda solve_at, count_below: solve_resonances_at_targets(
            solve_at, targets, n_resonances))

    def solve_eigenfrequencies_band(self, f_lo, f_hi, n_per_slice, max_resonances):
        """Every resonance with f_lo <= Re f < f_hi [Hz] (at most max_resonances; inertia-counted for a real pencil;
        PML strength at pml_frequency, else the band centre), frequency order -> HarmonicResonanceSolve."""
        return self._multi_shift_solve(0.5 * (float(f_lo) + float(f_hi)), lambda solve_at, count_below:
                                       solve_resonances_in_band(solve_at, f_lo, f_hi, n_per_slice, max_resonances,
                                                                count_below))

    def _multi_shift_solve(self, reference, search):
        """search(solve_at, count_below) on the system built for the PML reference [Hz] (pml_frequency wins) -> its
        HarmonicResonanceSolve, kept as eigen_solve."""
        self.eigen_solve = None
        reference = self.pml_frequency if self.pml_frequency is not None else reference
        system = self._ready_system(2.0 * math.pi * reference)
        solve_at, count_below = self._shift_solver(system)
        try:
            self.eigen_solve = search(solve_at, count_below)
        finally:
            if count_below is not None:   # the kept inertia factor (InertiaCounter)
                count_below.release()
        self.selected_resonance = None
        self._judge_resonances(self.eigen_solve)
        return self.eigen_solve

    def _shift_solver(self, system):
        """(solve_at, count_below) of the system's eigen pencil (pencil_shift_solver; with viscous damping the
        quadratic pencil, no inertia count); a new pencil variant (a Bloch cell: the reduced pencil) overrides this,
        never the searches."""
        filters = self._region_filters()
        eigen = system.eigen_pencil(filters.get('region_elements'), damped=True)
        system.expect_order(self.eigen_solver)
        return pencil_shift_solver(eigen.stiffness, eigen.mass, self.eigen_solver, in_window=eigen.in_window,
                                   energy_weights=eigen.energy_weights(), in_region=eigen.in_region,
                                   field_of=eigen.spread, damping=eigen.damping, buckling_cause=self.buckling_cause,
                                   min_region_fraction=filters.get('min_region_fraction', 0.0),
                                   negative=0 if system.extension is None else system.extension.negative)

    def select_resonance(self, number):
        """Show resonance `number` (1-based): w scaled to 1 m real at its peak displacement dof (Hermite slope dofs
        do not count)."""
        resonance = self.eigen_solve.resonances[number - 1]
        values = np.array(resonance.field, dtype=np.complex128)
        displacement = values[self._displacement_dofs()]
        peak = displacement[int(np.argmax(np.abs(displacement)))] if displacement.size else 0.0
        self._show_values(values / peak if peak != 0.0 else values)
        self.selected_resonance = number
        self.response_frequency = None
        self._publish()

    # --- frequency_response study hooks -------------------------------------------
    def solve_window_resonances(self, n_resonances):
        """ResonanceWindowSolver hook: solve_eigenfrequencies with the shapes, the resonance table left empty."""
        solve = self.solve_eigenfrequencies(n_resonances)
        shapes = [self.mode_shape(resonance) for resonance in solve.resonances]
        self.eigen_solve = None
        return solve, shapes, [resonance.q_factor for resonance in solve.resonances]

    def mode_shape(self, resonance):
        """ModeShapeSolver hook: w at its dof points, the diagonal of the mass (0 on held dofs)."""
        dofs = self._displacement_dofs()
        weights = np.zeros(self.system.values.size)
        weights[self.system.global_ids[self.system.pencil.free]] = np.abs(self.system.pencil.part('mass').diagonal())
        return self._dof_points()[dofs], np.asarray(resonance.field)[dofs][:, None], weights[dofs]

    def response_shape(self):
        """ResonanceWindowSolver hook: the complex w of the shown response."""
        return np.asarray(self.values)[self._displacement_dofs()][:, None]

    def reset_frequency_response(self):
        """Forget the probe / port records, the PML reference and any reduced model of an earlier frequency_response run."""
        self._response_reference = None
        self._power_balance.clear()
        self.reduced_sweep = None
        self._field_policy, self._unpublished_frequency = None, None
        if self.system is not None:
            self.system.clear_reduced()
        for probe in self.probes:
            probe.record.clear()
        self._clear_electrode_records()
        self._reset_records()

    def plan_frequency_response(self, frequencies, options):
        """ReducedSweepSolver hook (after reset_frequency_response): options {method, tolerance, moments, max_points,
        modal_count, fields}; 'direct' -> None (only the field policy, R6), else the system's reduced model over
        frequencies [Hz] -> its info dict."""
        method = options.get('method', 'direct')
        if method == 'direct':
            self._field_policy = field_policy(options, frequencies)
            return None
        frequencies = np.asarray(frequencies, dtype=np.float64).ravel()
        if not (frequencies.size and np.all(np.isfinite(frequencies)) and np.all(frequencies > 0.0)):
            raise ValueError(f'{self._label()}: a reduced frequency sweep needs frequencies > 0 Hz')
        if self._response_reference is None:   # as solve_frequency_response: the first frequency in solve order
            self._response_reference = self.pml_frequency if self.pml_frequency is not None else float(frequencies[0])
        system = self._ready_system(2.0 * math.pi * self._response_reference)
        self.reduced_sweep = system.plan_reduced(
            2.0 * math.pi * frequencies, method, tolerance=options.get('tolerance', 1e-6),
            moments=options.get('moments', 4), max_points=options.get('max_points', 40),
            modal_count=options.get('modal_count', 20), eigen_solver=self.eigen_solver)
        self._field_policy = field_policy(options, frequencies)
        return self.reduced_sweep

    def solve_frequency_response(self, frequency):
        """Driven response at frequency [Hz] > 0 of every pressure / line / point force (complex amplitudes) with the
        loss factor: one complex factor of K + j omega C - omega^2 M on the 'linear' role (or the planned reduced model,
        probes / projections from L V); records the probes; publishes fields only where the field policy asks."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a frequency response needs a frequency > 0 Hz, got {frequency!r}')
        if self._response_reference is None:
            self._response_reference = self.pml_frequency if self.pml_frequency is not None else frequency
        system = self._ready_system(2.0 * math.pi * self._response_reference)
        fields = wants_fields(self._field_policy, frequency)
        system.solve(2.0 * math.pi * frequency, fields=fields)   # a direct solve writes system.values either way
        self.response_frequency = frequency
        self.selected_resonance = None
        self.n_frequency_solves += 1
        if system.fields_current:
            self._add_power_balance(system, system.solution, frequency)
            self._judge_low_tension(None, 2.0 * math.pi * frequency)
            self._judge_bending(None, 2.0 * math.pi * frequency)
        else:
            self._power_balance.skip(NO_FIELD_REASON)
            self._warn_film_loss([], None)
        for probe in self.probes:
            probe.record.record(frequency, complex(system.linear_output(
                ('probe', probe.name), lambda values, probe=probe: self._probe_value(probe, values))))
        self._record_electrodes(system, frequency)
        self._record_frequency(frequency)
        if fields:
            self._show_values(np.array(system.values, dtype=np.complex128), system.device_values())
            self._publish()
        self._unpublished_frequency = None if fields else frequency

    def publish_frequency_response(self):
        """ReducedSweepSolver hook: show the last solved frequency's fields when the field policy skipped them (direct
        values, or V y of a fields-free reduced solve)."""
        frequency, self._unpublished_frequency = self._unpublished_frequency, None
        system = self.system
        if frequency is None or system is None:
            return
        # device_values: None after a reduced publish (V y on the host)
        self._show_values(np.array(system.publish_fields(), dtype=np.complex128), system.device_values())
        self._publish()

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): forget the solves, records and per-solve warnings of the last run; the
        system and its coefficients stay until a material, a coupled slot or the Bloch wave vector changes."""
        self.eigen_solve = self.steady_states = None
        self.selected_resonance = self.response_frequency = None
        self.reset_frequency_response()
        self._low_tension_told = self._bending_told = False
        self._reruns += 1

    # --- power balance (solver_hooks.ConservationSolver) ------------------------
    def _add_power_balance(self, system, solution, frequency, scale=1.0, stretching=0.0) -> None:
        """Balance of one driven solution (system-numbering w at frequency [Hz], loads x `scale`): work of the loads +
        the ports' incident power (+ interference) = their outgoing power (every strip mode) + losses (loss factor and
        PML together) + damping (Rayleigh) + what the stretching loses, `stretching` [W]."""
        omega = 2.0 * math.pi * float(frequency)
        products = system.power_products(omega, solution, scale)
        flows = [port.power_flow(omega, solution, scale) for port in getattr(system, 'ports', ())]
        incident, interference, outgoing = (sum(flow[name] for flow in flows)
                                            for name in ('incident', 'interference', 'outgoing'))
        self._power_balance.add(
            frequency, {'loads': 0.5 * omega * products['loads'], 'incident': incident, 'interference': interference},
            {'outgoing': outgoing, 'losses': 0.5 * omega * products['lossy'],
             'damping': 0.5 * omega * products['damping'],
             **({'stretching': stretching} if stretching else {})}, apparent=0.5 * omega * products['apparent'])

    def conservation_records(self) -> list:
        """ConservationSolver hook: the power balance of the worst driven frequency (frequency_response) or steady state
        (nonlinear_vibration); [] when nothing was driven."""
        if self.steady_states is not None:
            self._power_balance.clear()
            report, system = self.steady_states, self.system
            level = report.columns.index('drive_level')
            silent = np.zeros(system.pencil.shape[0], dtype=np.complex128)
            for row, vector, omega, lost in zip(report.rows, report.solutions.T, report.omegas, report.stretching_losses,
                                                strict=True):
                scale = row[level]
                if report.level_unit:   # a power [W] of the whole film: the factor on the incident amplitudes
                    scale = math.sqrt(scale / sum(port.power_factor * port.power_flow(omega, silent)['incident']
                                                  for port in system.ports))
                solution = silent.copy()
                solution[system.pencil.free] = vector
                self._add_power_balance(system, solution, float(omega) / (2.0 * math.pi), scale, lost)
        return self._power_balance.records()

    # --- nonlinear_vibration study hooks (steady_state_report.py) --------------
    def solve_steady_states(self, options, progress=None):
        """SteadyStatesSolver hook: the SteadyStateReport of every steady state (options: the study's params)."""
        from .steady_state_report import solve_study
        self.steady_states = solve_study(self, options, progress)
        self._warn_film_loss([], None)
        return self.steady_states

    def select_steady_state(self, number):
        """Show row `number` (1-based) of the steady_states table: its complex w, as a driven response."""
        report = self.steady_states
        self._show_values(self.system._spread(free_vector=report.solutions[:, number - 1]))
        self.selected_resonance = None
        self.response_frequency = float(report.omegas[number - 1]) / (2.0 * math.pi)
        self._publish()

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) -----------------
    def solution_state(self, materials=False) -> dict:
        """Host copies of the shown solution: full-numbering w, the per-element phasor fields and what the label
        names; materials: the coupled slots and the coefficient materials (tension / density displays).
        RuntimeError while the last solved frequency is unpublished."""
        if self._unpublished_frequency is not None:
            raise RuntimeError(f'{self._label()}: the shown fields are not those of the last solved frequency '
                               f'({self._unpublished_frequency:.6g} Hz, skipped by the field policy)')
        self._sync_shown()
        state = {'values': np.array(self.values), 'selected_resonance': self.selected_resonance,
                 'response_frequency': self.response_frequency,
                 'phasors': {name: host_copy(self.fields[name]) for name in STATE_FIELD_NAMES}}
        if materials:
            grid = self.domain.materials
            present = set(grid.property_names())
            state['slots'] = {name: host_copy(self.fields[name]) for name in COUPLED_TENSION_SLOTS}
            state['coupled_points'] = self._coupled_points
            state['coupled_pressure'] = None if self._coupled_pressure is None else self._coupled_pressure.copy()
            state['materials'] = {name: host_copy(getattr(grid, name)) for name in COEFFICIENT_ARRAYS
                                  if name in present}
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back (values replaced, never written in place: the line phasor cache keys on them);
        slots / materials only where they differ, which re-reads the coefficients (the next solve re-applies them)."""
        self._show_values(np.array(state['values']))
        self.selected_resonance, self.response_frequency = state['selected_resonance'], state['response_frequency']
        for name, values in state['phasors'].items():
            write_host_into(self.fields[name], values)
        grid = self.domain.materials
        targets = [(self.fields[name], values) for name, values in state.get('slots', {}).items()]
        targets += [(getattr(grid, name), values) for name, values in state.get('materials', {}).items()]
        for target, values in targets:
            if not np.array_equal(to_host(target), values):
                write_host_into(target, values)
                self._coefficients_dirty = True
        if 'coupled_points' in state:
            self.set_coupled_tension_points(state['coupled_points'])
        if state.get('coupled_pressure') is not None:
            self._set_coupled_pressure(state['coupled_pressure'])

    # --- probes and state ---------------------------------------------------------
    def _show_values(self, values, device_values=None) -> None:
        """Set the shown full-numbering w (host `values`, replaced, never written in place) and its cupy copy when it
        is the system's last direct cuDSS solve (`device_values`; _publish then forms the phasors on the device, R6):
        the one writer of both, so a stale device copy never outlives new values."""
        self.values = values
        self._device_values = device_values

    @property
    def film_values(self) -> np.ndarray:
        """The shown full-numbering w without the unknowns of a stretched rest shape behind it."""
        return self.values[:self._n_full()]

    def _new_probe(self, name, location) -> MembraneProbe:
        probe = MembraneProbe(str(name), location, HarmonicProbeRecord('w', unit='m', label=f'w at {name}'))
        self.probes.append(probe)
        return probe

    def _publish(self) -> None:
        """Per-element phasor state (w at the element centroid / cell centre) of the shown solution."""
        phasors = self._element_phasors()
        stacked = np.stack([self._field_array(values) for values in (phasors.real, phasors.imag, np.abs(phasors))])
        stacked = self.xp.asarray(stacked, dtype=DTYPE)   # one transfer for the three fields
        for name, values in zip(('w_re', 'w_im', 'w_abs'), stacked):
            self.xp.copyto(self.fields[name], values)

    def _display_values(self, component) -> np.ndarray:
        """Host per-element values of a non-phasor display field: total tension_xx / _yy / _xy, areal_density."""
        coefficients = self._read_coefficients()
        return {'tension_xx': coefficients.tension_xx, 'tension_yy': coefficients.tension_yy,
                'tension_xy': coefficients.tension_xy, 'areal_density': coefficients.density}[component]

    # --- time_dependent study ---------------------------------------------------------------
    def add_initial_values(self, element_mask, displacement=None, velocity=None) -> None:
        """Start displacement [m] / velocity [m/s] on every dof of the masked elements (field-shaped or per element):
        each a number, a callable of the (n, 2) dof points (x, y; a line: y = 0) or None (unset); later calls overwrite
        the dofs they set. initial_state static_equilibrium takes the velocity only."""
        mask = np.asarray(to_host(element_mask))
        elements = mask.reshape(-1) != 0 if mask.size == self._n_elements() else self._element_values(mask) != 0.0
        self._initial_values.append((elements, displacement, velocity))

    def add_energy_monitor(self, name, every=1):
        """Energy series of the time domain (transient.ENERGY_QUANTITIES every `every` steps; several monitors: the
        smallest stride) -> the monitor (its result reads energy_series())."""
        every = int(every)
        if every < 1:
            raise ValueError(f'{self._label()}: energy monitor every must be >= 1 step, got {every!r}')
        monitor = EnergyMonitor(str(name), every)
        self.energy_monitors.append(monitor)
        return monitor

    def add_time_port(self, port, model_check=None):
        """A transient.TimeDomainPort (triangles; on a face with an absorbing ring) -> the port."""
        raise ValueError(f'{self._label()}: time-domain ports need a triangle mesh')

    def _ensure_stepper(self, t):
        """The transient.MembraneStepper of the current system, built at the first step at t [s]: real K, C, M of the
        free dofs, one load column per time function (+ port drives), output rows of the probes and ports, the start
        state."""
        if self.stepper is not None:
            return self.stepper
        from .electrode import TimeElectrodes
        from .transient import MembraneStepper, time_function_value
        if self.dynamics is None:
            raise RuntimeError(f'{self._label()}: no time-domain settings (dynamics)')
        if self.eigen_solve is not None or self.response_frequency is not None:
            raise RuntimeError(f'{self._label()}: the time domain runs on a fresh build')
        system = self._ready_system(0.0)   # time domain: no PML stretch (_pml returns None), the ring a damping layer
        pencil = system.pencil
        if pencil.fixed.size and np.any(system.fixed_value != 0.0):
            raise ValueError(f'{self._label()}: the time domain holds clamped dofs at 0 only')
        free = pencil.free
        n_full = self._n_full()
        full_free = system.global_ids[free]
        scale = np.real(np.asarray(system._physical_values(np.ones(n_full, dtype=np.complex128))))[full_free]
        self._free_map = (full_free, scale)
        columns, functions = [], []
        for function, items in self._load_groups.values():
            load = np.asarray(self._group_load(system, items), dtype=np.complex128)
            if np.any(np.abs(load.imag) > 1e-12 * max(float(np.abs(load).max()), 1e-300)):
                raise ValueError(f'{self._label()}: a load with a nonzero phase in the time domain (give phase 0 and '
                                 'shape it with time_function)')
            columns.append(load.real[free])
            functions.append(function)
        import scipy.sparse
        rows = []
        self._probe_columns = {}
        fitted_omega = self._fit_time_step()
        for probe in self.probes:
            self._probe_columns[probe.name] = sum(row.shape[0] for row in rows)
            row = scipy.sparse.csr_matrix(self._probe_row(probe))
            rows.append(row[:, full_free] @ scipy.sparse.diags(scale))
        for port in self.time_ports:
            self._setup_time_port(system, port)
            drive = port.drive()
            if drive is not None:
                columns.append(drive[0][free])
                functions.append(drive[1])
            start = sum(row.shape[0] for row in rows)
            rows.append(scipy.sparse.csr_matrix(port.amplitude_rows()[:, free]))
            port.output_slice = slice(start, start + port.mode_count)
        outputs = scipy.sparse.vstack(rows).tocsr() if rows else None
        load_columns = np.column_stack(columns) if columns else np.zeros((free.size, 0))
        displacement, velocity = self._initial_state(system)
        electrodes = None
        if self.electrodes:
            electrodes = TimeElectrodes(self._electrode_film(system), self._label())
        every = min((monitor.every for monitor in self.energy_monitors), default=0)
        stretching = self.stretching(system)
        if self.dynamics.initial_state == 'static_equilibrium' and (electrodes is not None or stretching is not None):
            weights = [time_function_value(function, t) for function in functions]
            loads = load_columns @ weights if weights else np.zeros(free.size)
            if self._coupled_pressure is not None:
                loads = loads + self._coupled_load(system)
            displacement = self._start_shape(system, t, loads)
        stepper = MembraneStepper(self._label(), self.dynamics, pencil.part('stiffness'),
                                  pencil.part('damping') if pencil.has_damping else None, pencil.part('mass'),
                                  load_columns, functions, outputs, system.linear_solver, self.xp, energy_every=every,
                                  stretching=stretching, fitted_omega=fitted_omega,
                                  model_check=model_check_of(self.domain), electrodes=electrodes)
        if self._coupled_pressure is not None:
            stepper.set_coupled_load(self._coupled_load(system))
        stepper.start(t, displacement, velocity, self.dynamics.initial_state)
        self.stepper = stepper
        self._sync_shown()
        return stepper

    def _fit_time_step(self):
        """Angular frequency the time scheme is fitted to (transient.fitted_step): fitted_frequency, else the carrier of
        the driven time-domain ports (the middle of several), None without either. Fills the ports' result extras and
        warns of numerical damping that matters beside the Rayleigh damping, and of carriers one step cannot fit."""
        from .transient import CARRIER_SPREAD, NUMERICAL_DAMPING_SHARE, fitted_step, time_parameters
        dynamics = self.dynamics
        carriers = [port.omega for port in self.time_ports if port.incident_mode]
        if dynamics.fitted_frequency is not None:
            omega = 2.0 * math.pi * float(dynamics.fitted_frequency)
        elif carriers:
            omega = 0.5 * (min(carriers) + max(carriers))
        else:
            return None
        dt = float(dynamics.time_step)
        parameters = time_parameters(dynamics.time_integration, dynamics.rho_infinity)
        try:
            inner, quality = fitted_step(parameters, omega, dt)
            errors = [fitted_step(parameters, carrier, dt)[0] / inner - 1.0 for carrier in carriers]
        except ValueError as exc:
            raise ValueError(f'{self._label()}: {exc}') from None
        warnings = []
        worst = max((abs(error) for error in errors), default=0.0)
        if worst > CARRIER_SPREAD:
            warnings.append(f'the time step is fitted to {omega / (2.0 * math.pi):.6g} Hz; at the carrier farthest from '
                            f'it resonances are still displaced by {worst:.2g} of their frequency: use more steps per '
                            'period, or one run per carrier')
        coefficients = self._read_coefficients()
        losses = (coefficients.alpha / omega + coefficients.beta * omega)[~coefficients.hole]
        losses = losses[losses > 0.0]
        if losses.size and math.isfinite(quality) and 1.0 / quality > NUMERICAL_DAMPING_SHARE * float(losses.min()):
            warnings.append(f'{dynamics.time_integration} (rho_infinity {dynamics.rho_infinity:g}) damps by itself: '
                            f'quality factor {quality:.3g} at {omega / (2.0 * math.pi):.6g} Hz, '
                            f'{1.0 / (quality * float(losses.min())):.2g} of the weakest rayleigh damping there (quality '
                            f'factor {1.0 / float(losses.min()):.3g}): newmark has none; or take more steps per period')
        for text in warnings:
            model_check_of(self.domain).warn(f'{self._label()}: {text}')
        self._time_step_text = (f'time step fitted to {omega / (2.0 * math.pi):.6g} Hz (inner step {inner / dt:.6f} of '
                                f'time_step), numerical quality factor there '
                                + (f'{quality:.3g}' if math.isfinite(quality) else 'infinite'))
        for port, error in zip([port for port in self.time_ports if port.incident_mode], errors):
            port.scheme = {'fitted_step_ratio': inner / dt, 'fitted_frequency': omega / (2.0 * math.pi),
                           'numerical_q_factor': quality}
            if warnings:
                port.scheme['warnings'] = list(warnings)
        return omega

    def _initial_state(self, system) -> tuple:
        """(u0, v0) host float64 on the free dofs of the initial_values (system units)."""
        free = system.pencil.free
        position = np.full(len(system.global_ids), -1, dtype=np.int64)
        position[free] = np.arange(free.size)
        state = [np.zeros(free.size), np.zeros(free.size)]
        static = self.dynamics.initial_state == 'static_equilibrium'
        for elements, displacement, velocity in self._initial_values:
            for index, value in enumerate((displacement, velocity)):
                if value is None or (index == 0 and static):
                    continue
                rows, values = self._initial_rows(system, elements, value)
                keep = position[rows] >= 0
                state[index][position[rows[keep]]] = np.asarray(values, dtype=np.float64)[keep]
        if self.dynamics.initial_state == 'rest' and (np.any(state[0]) or np.any(state[1])):
            raise ValueError(f"{self._label()}: initial_values features with initial_state 'rest': set initial_state "
                             "'initial_values'")
        return state[0], state[1]

    def _full_from_free(self, values):
        """Physical full-numbering values of free-dof values on the stepper's backend (0 on held / inactive dofs)."""
        xp = self.stepper.xp
        full_free, scale = self._free_map
        if not hasattr(self, '_free_map_xp') or self._free_map_xp[0] is not full_free:
            self._free_map_xp = (full_free, xp.asarray(full_free), xp.asarray(scale))
        _, ids, factors = self._free_map_xp
        full = xp.zeros(self._n_full(), dtype=np.float64)
        full[ids] = values * factors
        return full

    def _sync_shown(self) -> None:
        """Publish the stepper's state when it moved since the last publish (time domain; lazy: on read)."""
        stepper = self.stepper
        if stepper is None or self._shown_step == stepper.n_steps:
            return
        full = self._full_from_free(stepper.u).astype(np.complex128)
        self._show_values(np.asarray(stepper.host(full)), full if stepper.device else None)
        self.transient_time = stepper.t
        self._shown_step = stepper.n_steps
        self._publish()

    def velocity_values(self) -> np.ndarray:
        """Host float64 physical full-numbering w_t [m/s] of the time-domain state (zeros outside the time domain)."""
        if self.stepper is None:
            return np.zeros(self._n_full())
        return np.asarray(self.stepper.host(self._full_from_free(self.stepper.v)))

    def probe_series(self, probe):
        """(times [s], w [m]) of a probe in the time domain, None outside it."""
        if self.stepper is None or self.stepper.outputs is None:
            return None
        times, values = self.stepper.outputs.data()
        return times, values[:, self._probe_columns[probe.name]]

    def time_port_series(self, port):
        """(times [s], total a_n (n, mode_count)) of a time-domain port."""
        if self.stepper is None or self.stepper.outputs is None or port.output_slice is None:
            raise ValueError(f"{self._label()}: time-domain port '{port.name}' has no record (run a time_dependent "
                             'study)')
        self._judge_ringing(port)
        times, values = self.stepper.outputs.data()
        return times, values[:, port.output_slice]

    def energy_series(self):
        """(times [s], {ENERGY_QUANTITIES: (n,)}) of the energy monitors."""
        from .transient import ENERGY_QUANTITIES
        if self.stepper is None or self.stepper.energies is None:
            raise ValueError(f'{self._label()}: no energy record (run a time_dependent study)')
        times, values = self.stepper.energies.data()
        return times, {name: values[:, index] for index, name in enumerate(ENERGY_QUANTITIES)}

    # --- scalar outputs, domain energies, error indicator -------------------------------------
    def scalars(self) -> dict:
        """transient.MEMBRANE_SCALARS, NaN where undefined. Time domain: ENERGY_QUANTITIES of the current state [J].
        Otherwise of the shown solution (a selected resonance scaled to 1 m peak, or a driven response, cycle
        averages): kinetic_energy 1/4 omega^2 w^H M w, strain_energy 1/4 Re w^H K w, total_energy their sum,
        effective_mass w^H M w / max |w|^2 [kg] (the mass a point oscillator at the peak would need). With an injected
        coupled_pressure also its total coupled_force_z [N] over the elements that are no hole."""
        from .transient import MEMBRANE_SCALARS
        result = dict.fromkeys(MEMBRANE_SCALARS, math.nan)
        if self._coupled_pressure is not None:
            force = self._coupled_pressure * self._element_measures(self.system)
            result['coupled_force_z'] = float(np.sum(force[~self._read_coefficients().hole]))
        if self.stepper is not None:
            return {**result, **self.stepper.energy_values()}
        shown = self._shown_vector()
        if shown is None:
            return result
        system, vector, omega = shown
        stiffness, mass = system.pencil.part('stiffness'), system.pencil.part('mass')
        kinetic = float(np.real(np.vdot(vector, mass @ vector)))
        strain = float(np.real(np.vdot(vector, stiffness @ vector)))
        physical = np.abs(np.asarray(self.values))[self._displacement_dofs()]
        peak = float(physical.max()) if physical.size else 0.0
        result.update(kinetic_energy=0.25 * omega * omega * kinetic, strain_energy=0.25 * strain,
                      total_energy=0.25 * omega * omega * kinetic + 0.25 * strain,
                      effective_mass=kinetic / (peak * peak) if peak > 0.0 else math.nan)
        return result

    def _shown_vector(self):
        """(system, free-dof system-unit values of the shown solution, omega [rad/s]) or None before a solve."""
        system = self.system
        if system is None or system.pencil is None:
            return None
        if self.selected_resonance is not None:
            omega = float(self.eigen_solve.resonances[self.selected_resonance - 1].omega.real)
        elif self.response_frequency is not None:
            omega = 2.0 * math.pi * self.response_frequency
        else:
            return None
        full = np.asarray(self.values, dtype=np.complex128)
        scale = np.real(np.asarray(system._physical_values(np.ones(full.size, dtype=np.complex128))))
        ids = system.global_ids[system.pencil.free]
        return system, full[ids] / scale[ids], omega

    def domain_energies(self, element_masks) -> list:
        """Per element mask (field-shaped or per element): {kinetic_energy, strain_energy [J]} of the shown solution
        (cycle averages as scalars(); time domain: the instantaneous 1/2 v M_D v, 1/2 u K_D u) with M_D, K_D the forms
        of the elements of the mask alone (an extra assembly per mask, kept until the system changes; plate interior
        penalty edges count half to each side)."""
        if self.stepper is not None:
            self._sync_shown()
            system = self.system
            u = np.asarray(self.stepper.host(self.stepper.u))
            v = np.asarray(self.stepper.host(self.stepper.v))
        else:
            shown = self._shown_vector()
            if shown is None:
                raise ValueError(f'{self._label()}: domain energies need a solved state')
            system, vector, omega = shown
        results = []
        for mask in element_masks:
            stiffness, mass = self._region_operators(system, mask)
            if self.stepper is not None:
                results.append({'kinetic_energy': 0.5 * float(v @ (mass @ v)),
                                'strain_energy': 0.5 * float(u @ (stiffness @ u))})
            else:
                results.append({'kinetic_energy': 0.25 * omega * omega * float(np.real(np.vdot(vector, mass @ vector))),
                                'strain_energy': 0.25 * float(np.real(np.vdot(vector, stiffness @ vector)))})
        return results

    def _region_operators(self, system, mask) -> tuple:
        """(K_D, M_D) free x free of the masked elements: a copy of the system built with every coefficient outside the
        mask 0 (the same active elements, conditions and PML stretch, so the same free numbering); ports and their
        DtN terms left out."""
        mask = np.asarray(to_host(mask))
        elements = mask.reshape(-1) != 0 if mask.size == self._n_elements() else self._element_values(mask) != 0.0
        key = elements.tobytes()
        cached = self._region_systems.get(key)
        if cached is not None and cached[0] is system:
            return cached[1:]
        coefficients = self._read_coefficients()
        weight = elements.astype(np.float64)
        operators = self._operators_with(system, weight=weight, coefficients=replace(
                         coefficients, tension_xx=coefficients.tension_xx * weight,
                         tension_yy=coefficients.tension_yy * weight, tension_xy=coefficients.tension_xy * weight,
                         density=coefficients.density * weight, bending=coefficients.bending * weight,
                         alpha=coefficients.alpha * 0.0, beta=coefficients.beta * 0.0,
                         bending_loss=coefficients.bending_loss * 0.0,
                         tension_field=None if coefficients.tension_field is None
                         else coefficients.tension_field.scaled(weight)))
        self._region_systems[key] = (system, *operators)
        return operators

    def _operators_with(self, system, coefficients, weight=None) -> tuple:
        """(K, M) free x free of a copy of the system without ports, built with other coefficients on the same elements;
        weight (per element): of the terms of a deflected rest shape too (None: without them)."""
        pml = self._pml_of[3] if self._pml_of is not None else None
        copy = self._new_system(pml, ports=False)
        self._apply_coefficients(copy, coefficients)
        if system.extension is not None:
            copy.set_extension(system.extension.masked(weight))
        copy.ensure_assembled()
        if not (np.array_equal(copy.global_ids, system.global_ids)
                and np.array_equal(copy.pencil.free, system.pencil.free)):
            raise RuntimeError(f'{self._label()}: the region system has another numbering than the solved one')
        return copy.pencil.part('stiffness'), copy.pencil.part('mass')

    # --- bending energy beside the tension (bending_loss_factor) ------------------------------
    def dilution_factors(self) -> list | None:
        """Per resonance of the last eigen solve: elastic energy of the window / bending energy of the film that has a
        bending_loss_factor (closed-form layers included for a film without bending); None without such a loss. Q of the
        bending loss alone = this / the mean of bending_loss_factor weighted by that bending energy."""
        if self.eigen_solve is None or self.system is None or self.system.pencil is None:
            return None
        coefficients = self._read_coefficients()
        if not coefficients.bending_lossy:
            return None
        if self._dilution is None or self._dilution[0] is not self.eigen_solve:
            system = self.system
            bending = self._bending_operator(system, coefficients)
            window = self._stretch_window()
            total = (system.pencil.part('stiffness') if window.all() else self._region_operators(system, window)[0])
            seams = self._seam_operator(system, coefficients.bending)
            factors = []
            for resonance in self.eigen_solve.resonances:
                vector = self._free_vector(system, resonance.field)
                bent = float(np.real(np.vdot(vector, bending @ vector)))
                stored = float(np.real(np.vdot(vector, total @ vector)))
                if seams is not None:
                    stored += float(np.real(np.vdot(vector, seams @ vector)))
                factors.append(stored / bent if bent > 0.0 else math.nan)
            self._dilution = (self.eigen_solve, factors)
        return list(self._dilution[1])

    def _bending_operator(self, system, coefficients):
        """Free x free form of twice the bending energy of the elements with a bending_loss_factor."""
        lossy = coefficients.bending_loss * (coefficients.bending + coefficients.film_bending) > 0.0
        if not self.bending:
            values = np.unique(coefficients.bending_loss[lossy])
            if values.size == 1:
                return self._free_block(system, system.film_loss_matrix) / float(values[0])
            return self._free_block(system, self._film_loss_form(system, coefficients, lossy.astype(np.float64)))
        rigidity = coefficients.bending * (lossy & self._stretch_window())
        if self._bent is not None and self._bent[0] is system:
            bent = self._bent[1]
        else:
            zero = np.zeros(self._n_elements())
            bent, _ = self._operators_with(system, replace(
                coefficients, tension_xx=zero, tension_yy=zero, tension_xy=zero, tension_field=None, loss=zero,
                alpha=zero, beta=zero, bending=rigidity, bending_loss=zero))
            if self._reruns:   # a reused sweep: the same at every Bloch wave vector
                self._bent = (system, bent)
        seams = self._seam_operator(system, rigidity)
        return bent if seams is None else bent + seams

    def _seam_operator(self, system, rigidity):
        """Free x free bending terms across the seams of a Bloch cell of plates, None without them."""
        return None

    def _film_loss_form(self, system, coefficients, loss, layers=True, stored=False):
        """System-numbering CSR of the film's bending loss form (bending_loss.py) with another loss factor per element;
        layers False: the curvature inside alone; stored: the energy the bending adds (loss 1)."""
        raise NotImplementedError

    @staticmethod
    def _free_block(system, matrix):
        free, matrix = system.pencil.free, matrix.tocsr()
        if matrix.shape[0] < system.pencil.shape[0]:   # a form of w alone beside the unknowns of a rest shape
            matrix = matrix.copy()
            matrix.resize(system.pencil.shape)
        return matrix[free][:, free]

    def _free_vector(self, system, field) -> np.ndarray:
        """Free-dof system-unit values of full-numbering physical ones."""
        scale = np.real(np.asarray(system._physical_values(np.ones(system.values.size, dtype=np.complex128))))
        ids = system.global_ids[system.pencil.free]
        return np.asarray(field, dtype=np.complex128)[ids] / scale[ids]

    def _judge_resonances(self, solve) -> None:
        """Everything a film without bending may get wrong in the resonances of a solve, and the loss of a plate."""
        self._judge_rest(solve)
        self._judge_low_tension(solve)
        self._judge_bending(solve)
        self._judge_frequencies(solve)

    def film_rigidity(self, coefficients) -> tuple:
        """(D [N m], nu per element, where D comes from) of a film solved without bending, as far as its materials say it:
        film_bending_stiffness, else E h^3 / (12 (1 - nu^2)) (film_elasticity; 0: unknown); None when no element has one."""
        if coefficients.film_bending.any():
            return coefficients.film_bending, coefficients.poisson, FILM_BENDING_ARRAY
        rigidity, poisson, sources = np.zeros(self._n_elements()), np.zeros(self._n_elements()), []
        if self.film_elasticity:
            numbers = self._material_numbers()
            for number, name in enumerate(self._material_names, start=1):
                modulus, ratio, thickness, source = self.film_elasticity.get(name, (0.0, 0.0, None, ''))
                if self.film_thickness is not None:
                    thickness, source = self.film_thickness, 'the thickness of the solid'
                film = (numbers == number) & ~coefficients.hole
                if thickness is None or not modulus or not film.any():
                    continue
                rigidity[film], poisson[film] = modulus * thickness ** 3 / (12.0 * (1.0 - ratio ** 2)), ratio
                sources.append(f"E h^3 / (12 (1 - nu^2)) with h = {thickness:.3g} m, {source}")
        if not rigidity.any():
            return None
        return rigidity if self._widths is None else rigidity * self._widths, poisson, sources[0]

    def _judge_frequencies(self, solve) -> None:
        """Warn (once per solve, for the worst resonance) when the bending that a film without it leaves out would raise a
        frequency by more than SHIFT_WARN: first order, from the modes (bending_loss.py, stored)."""
        if self.bending or self.order != 2 or not solve.resonances:
            return
        coefficients = self._read_coefficients()
        known = self.film_rigidity(coefficients)
        if known is None:
            return
        rigidity, poisson, source = known
        system, window = self.system, self._stretch_window()
        stiff = replace(coefficients, film_bending=rigidity, poisson=poisson,
                        bending_loss=(rigidity > 0.0).astype(np.float64))
        form = self._free_block(system, self._film_loss_form(system, stiff, stiff.bending_loss, stored=True))
        total = system.pencil.part('stiffness') if window.all() else self._region_operators(system, window)[0]
        vectors = [self._free_vector(system, resonance.field) for resonance in solve.resonances]
        omegas = [float(np.real(resonance.omega)) for resonance in solve.resonances]
        gains = np.array([float(np.real(np.vdot(vector, form @ vector)))
                          / max(float(np.real(np.vdot(vector, total @ vector))), 1e-300) for vector in vectors])
        above = np.flatnonzero(_rise(gains) > SHIFT_WARN)
        slack = [i for i in above
                 if self._slack_bending(system, stiff, omegas[i], vectors[i], form) > LOW_TENSION_SHARE]
        above = np.setdiff1d(above, slack)
        if above.size:
            gains[above] *= 1.0 - self._false_bending(system, stiff, form, [(omegas[i], vectors[i]) for i in above])
            above = above[_rise(gains[above]) > SHIFT_WARN]
        if not above.size and not slack:
            return
        found = []
        if above.size:
            worst = above[np.argmax(gains[above])]
            count = '' if above.size == 1 else f' ({above.size} of {len(gains)} by more than {100.0 * SHIFT_WARN:g} %)'
            found.append(f'most that of {omegas[worst] / (2.0 * math.pi):.6g} Hz, '
                         f'by about {100.0 * _rise(gains[worst]):.2g} %{count}')
        if slack:
            lowest = min(omegas[i] for i in slack) / (2.0 * math.pi)
            found.append(f'{len(slack)} of {len(gains)}, from {lowest:.6g} Hz on, by an amount that only '
                         'the plate tells (they bend where the film is slack or nearly so)')
        film = (rigidity > 0.0) & window
        highest = coefficients.tension_xx + coefficients.tension_yy - coefficients.lowest_tension()
        layer = math.sqrt(float(np.min(rigidity[film] / np.maximum(highest[film], 1e-300))))
        plate = rigidity if self._widths is None else rigidity / np.where(film, self._widths, 1.0)
        instead = f' in place of {FILM_BENDING_ARRAY}' if coefficients.film_bending.any() else ''
        model_check_of(self.domain).warn(
            f'{self._label()}: the film is solved without its bending, which would raise the frequencies: '
            + '; '.join(found),
            f'the table holds the lower frequencies. To solve the bending set {BENDING_ARRAY}{instead}, here '
            f'{plate[film].max():.3g} N m ({source}), with the first elements at clamped edges at most '
            f'{2.0 * layer:.2g} m high',
            key=(self.name, 'bending shift', self._reruns))

    def _slack_bending(self, system, coefficients, omega, vector, form) -> float:
        """Share of the bending energy `form` of a mode in film that its bending holds more than its tension (T^2 < D rho_s
        omega^2, slack film included): there the mode changes its shape, and no first order holds."""
        lowest = self._slack_tension(coefficients)
        slack = (coefficients.film_bending > 0.0) & (
            (lowest <= 0.0) | (lowest ** 2 < coefficients.film_bending * coefficients.density * omega ** 2))
        if not slack.any():
            return 0.0
        part = self._film_loss_form(system, coefficients, slack.astype(np.float64), layers=False)
        part = self._free_block(system, part)
        return float(np.real(np.vdot(vector, part @ vector))) / float(np.real(np.vdot(vector, form @ vector)))

    def _false_bending(self, system, coefficients, form, states) -> np.ndarray:
        """Per state (omega, free-dof values) the share of the bending energy `form` that the mesh makes (bending_check)."""
        return np.zeros(len(states))

    def _judge_low_tension(self, solve, omega=None) -> None:
        """Warn (once) when much of a film's bending loss lies where the tension is too low for the film without bending:
        T^2 < D rho_s omega^2 / LOW_TENSION, i.e. waves not long against sqrt(D / T); refuse resonances of which more than
        SLACK_LOSS_REFUSE lies where the film is slack or the bending holds it more than the tension. solve: its resonances, None: the
        driven solution of the system at omega [rad/s]."""
        coefficients = self._read_coefficients()
        if self.bending or not coefficients.bending_lossy or self._low_tension_told:
            return
        system = self.system
        states = ([(float(np.real(resonance.omega)), resonance.field) for resonance in solve.resonances]
                  if omega is None else [(omega, None)])
        lowest = self._slack_tension(coefficients)
        lossy = coefficients.film_bending * coefficients.bending_loss
        strength = coefficients.film_bending * coefficients.density
        inside = (lossy > 0.0) & self._solved_elements() & self._stretch_window() & ~coefficients.hole
        found, lame, place, total = [], [], None, None
        for omega, field in states:
            low = inside & ((lowest <= 0.0) | (LOW_TENSION * lowest ** 2 < strength * omega ** 2))
            if not low.any():
                continue
            if total is None:
                total = self._free_block(system, system.film_loss_matrix)
            vector = (self._free_vector(system, field) if field is not None
                      else np.asarray(system.solution)[system.pencil.free])
            part = self._free_block(system, self._film_loss_form(system, coefficients, coefficients.bending_loss * low,
                                                                 layers=False))
            lost = float(np.real(np.vdot(vector, total @ vector)))
            share = float(np.real(np.vdot(vector, part @ vector))) / lost if lost > 0.0 else 0.0
            if share > LOW_TENSION_SHARE:
                found.append((omega / (2.0 * math.pi), share))
                place = np.flatnonzero(low)[np.argmin(lowest[low])]
                slack = low & ((lowest <= 0.0) | (lowest ** 2 < strength * omega ** 2))
                if solve is not None and slack.any():
                    part = self._free_block(system, self._film_loss_form(
                        system, coefficients, coefficients.bending_loss * slack, layers=False))
                    share = float(np.real(np.vdot(vector, part @ vector))) / lost
                    if share > SLACK_LOSS_REFUSE:
                        lame.append((omega / (2.0 * math.pi), share))
        if lame:
            model_check_of(self.domain).refuse(
                f'{self._label()}: {BENDING_LOSS_ARRAY}: {len(lame)} of {len(states)} resonances, {_modes_text(lame)}, lose the '
                f'share in brackets in film that is slack, compressed or held by less tension than its bending '
                f'(T^2 < D rho_s omega^2), lowest {self._places_text(np.array([place]))}. A film without bending has no right '
                f'curvature there, so these Q factors mean nothing: use {self._plate_advice(coefficients)}, or raise the '
                f'tension there{self._ribbon_hint}',
                'their Q factors and loss rates are wrong by a factor, often by orders of magnitude, their frequencies too '
                'low, and false modes stand between the right ones',
                key=(self.name, 'slack loss', self._reruns))
        self._warn_film_loss(found, place, None if solve is None else len(states))

    def _judge_bending(self, solve, omega=None) -> None:
        """Judge how much of the bending loss of each resonance (solve None: of the driven solution at omega [rad/s]) is
        false (triangles: bending_check.py)."""

    def _warn_film_loss(self, found, place, count=None) -> None:
        """One warning about the closed-form loss of a film where it fails: found [(frequency [Hz], share of its bending loss
        in film of low tension)] of the count resonances (None: a driven frequency), the element of the lowest tension,
        and the sharp corners of _check_unresolved_tension."""
        corners, self._unresolved_text = self._unresolved_text, ''
        if not found and not corners:
            return
        told, advice = [], f'use {self._plate_advice(self._read_coefficients())}'
        if found:
            self._low_tension_told = True
            who = 'the motion at' if count is None else f'{len(found)} of {count} resonances,'
            told.append(f'{who} {_modes_text(found)}, lose the share in brackets in film whose tension is too low to be solved '
                        f'without bending, lowest {self._places_text(np.array([place]))}')
        if corners:
            told.append(corners)
            result = ('at the sharp corners of relaxed holes the Q factor of a film comes out far too low, and falls further '
                      f'as the mesh is refined: {CORNER_ADVICE}, or {advice} (elsewhere, refine the mesh)')
        else:
            result = ('their bending loss is unreliable, usually too high by up to about that share (too low where the '
                      'film is held across the direction of low tension), and their frequencies are too low, since this '
                      f'film does not resist bending: {advice}')
        model_check_of(self.domain).warn(f"{self._label()}: {BENDING_LOSS_ARRAY}: {'; '.join(told)}", result,
                                         key=(self.name, 'film loss', self._reruns))

    # --- geometric nonlinearity (tension from stretching) --------------------------------------
    def _stretching_moduli(self):
        """(E h [N/m], nu) host per element (a ribbon: E h width [N], 0), None when no material sets sheet_youngs_modulus."""
        materials = self.domain.materials
        present = set(materials.property_names())
        if SHEET_MODULUS_ARRAY not in present:
            return None
        modulus = self._host_array(getattr(materials, SHEET_MODULUS_ARRAY))
        if not np.all(np.isfinite(modulus)) or (modulus < 0.0).any():
            raise ValueError(f'{self._label()}: sheet_youngs_modulus must be finite and >= 0 in every element')
        if not modulus.any():
            return None
        if POISSON_ARRAY not in present:
            raise ValueError(f'{self._label()}: sheet_youngs_modulus needs plate_poisson_ratio (0 for a film that does '
                             'not contract sideways, or a narrow string)')
        poisson = self._read_coefficients().poisson
        return (modulus, poisson) if self._widths is None else (modulus * self._widths, np.zeros_like(poisson))

    def _stretching_loss(self) -> np.ndarray:
        """Loss factor of the stretching per element (0 without one)."""
        materials = self.domain.materials
        if STRETCHING_LOSS_ARRAY not in set(materials.property_names()):
            return np.zeros(self._n_elements())
        loss = self._host_array(getattr(materials, STRETCHING_LOSS_ARRAY))
        if not np.all(np.isfinite(loss)):
            raise ValueError(f'{self._label()}: {STRETCHING_LOSS_ARRAY} is not finite in every element')
        if (loss < 0.0).any():
            (self.damping_check or model_check_of(self.domain)).refuse(
                f'{self._label()}: {STRETCHING_LOSS_ARRAY} must be >= 0 in every element (min {loss.min():.4g})',
                'large motion then feeds energy into the film', key=(self.name, STRETCHING_LOSS_ARRAY, 'negative'))
        return loss

    def _stretching_elements(self, modulus) -> np.ndarray:
        """Bool per element of the solved film that stretches; ValueError where it touches film without a sheet Young
        modulus (that border would act as a free edge)."""
        solved = self._solved_elements() & ~self._read_coefficients().hole
        elements = solved & (modulus > 0.0)
        bare = self._bare_neighbours(elements, solved & ~elements)
        if bare.size:
            raise ValueError(
                f'{self._label()}: the film {self._places_text(bare)} has no sheet_youngs_modulus but joins film that '
                'stretches: set sheet_youngs_modulus and plate_poisson_ratio on the whole film (guides and frames too: '
                'the result does not depend on how much of a guide is drawn)')
        return elements

    def _places_text(self, elements) -> str:
        """Where these elements lie, with the materials that paint them."""
        names = self._materials_of(elements)
        quoted = ', '.join(f"'{name}'" for name in names)
        return self._element_places(elements) + (f' (material {quoted})' if names else '')

    def _materials_of(self, elements) -> list:
        """Names of the materials that paint these elements (bool or indices)."""
        numbers = np.unique(self._material_numbers()[elements])
        return [self._material_names[number - 1] for number in numbers if number > 0]

    def _compressed_elements(self) -> tuple:
        """(bool per element with a negative lowest principal tension, those principal values [N/m]) off the holes."""
        coefficients = self._read_coefficients()
        lowest = coefficients.lowest_tension()
        return (lowest < 0.0) & ~coefficients.hole, lowest

    def buckling_cause(self) -> str:
        """Which film is compressed, for the warning of dropped buckled modes (fem.harmonic_resonances); '' none."""
        compressed, lowest = self._compressed_elements()
        if not compressed.any():
            return ''
        names = ', '.join(f"'{name}'" for name in self._compressed_materials)
        coupled = any(np.any(self._host_array(self.fields[slot]) != 0.0) for slot in COUPLED_TENSION_SLOTS)
        return ('a compressive tension beyond the buckling load of the film, down to '
                f'{float(lowest[compressed].min()):.4g} {self._tension_unit} on {int(np.count_nonzero(compressed))} of '
                f'{np.count_nonzero(~self._read_coefficients().hole)} film elements'
                + (f' (set compressive: material {names})' if names else '')
                + (', coupled tension included' if coupled else ''))

    def _check_stretching(self) -> None:
        """finalize: refuse what stretching() would refuse after the solve."""
        moduli = self._stretching_moduli()
        if moduli is not None:
            self._stretching_elements(moduli[0])

    def stretching(self, system=None):
        """stretching.StretchingBase of the sheet Young modulus E h and Poisson ratio of the materials on the free dofs of
        a system (None: the current one; kept until it or the coefficients change), None when no window film has E h >
        0. ValueError on a Bloch cell and in a guide along y (axial_wavenumber): validate refuses both too."""
        system = self.system if system is None else system
        if system is None or system.pencil is None:
            return None
        if self._stretching is not None and self._stretching[0] is system:
            return self._stretching[1]
        if self._rest is not None:   # of the static system, whose numbering is that of this one
            return self._rest.stretch
        moduli = self._stretching_moduli()
        stretch = None
        if moduli is not None:
            elements = self._stretching_elements(moduli[0])
            if (elements & self._stretch_window()).any():
                stretch = self._new_stretching(system, elements, *moduli)
        self._stretching = (system, stretch)
        return stretch

    def unit_mode(self, system, resonance):
        """(free-dof system-unit values of a resonance at 1 m peak, real there, index of the peak among the displacement
        dofs); None for a mode without displacement."""
        field = np.asarray(resonance.field, dtype=np.complex128)
        shown = field[self._displacement_dofs()]
        top = int(np.argmax(np.abs(shown))) if shown.size else 0
        peak = shown[top] if shown.size else 0.0
        return None if peak == 0.0 else (self._free_vector(system, field / peak), top)

    @staticmethod
    def oscillates(resonance) -> bool:
        """Re omega > 0. An eigen solve with ports can also return overdamped modes and mirror images at -conj(omega)."""
        return float(np.real(resonance.omega)) > 1e-9 * abs(resonance.omega)

    def duffing_rows(self) -> list | None:
        """Per resonance of the last eigen solve [modal_mass [kg], duffing_k3 [N/m^3], amplitude_frequency_coefficient
        [1/m^2] and, with a stretching loss, amplitude_loss_coefficient [1/m^2]] of the mode at 1 m peak (as select_resonance; a complex mode: the average over one period,
        stretching.py; about a rest shape RestShape.duffing, NaN unless it oscillates), None without sheet_youngs_modulus and bias. Mass and k3 are those of the whole film: x 2 per mirror plane
        the film of the mode reaches (_mirror_images), as the port powers."""
        if self.eigen_solve is None or self.system is None or self.system.pencil is None:
            return None
        system = self.system
        stretch = self.stretching(system)
        biased = self._rest is not None and (self._rest.deflected or any(electrode.bias for electrode in self.electrodes))
        if stretch is None and not biased:
            return None
        if self._duffing is not None and self._duffing[0] is self.eigen_solve and self._duffing[1] is stretch:
            return [list(row) for row in self._duffing[2]]
        mass = system.pencil.part('mass')
        images = self._mirror_images(system)
        rows, heavy, doubled = [], [], []
        lossy = stretch is not None and stretch.lossy
        about_rest, release = self._rest_duffing(system) if biased else (None, None)
        about = self._rest.free.size if biased else None
        try:
            for resonance in self.eigen_solve.resonances:
                unit = self.unit_mode(system, resonance)
                if unit is None:
                    rows.append([math.nan] * (4 if lossy else 3))
                    continue
                vector, top = unit
                whole = 1.0 if images is None else float(images[self._displacement_dofs()][top])
                modal_mass = whole * float(np.real(np.vdot(vector, mass @ vector)))
                omega = float(np.real(resonance.omega))
                if biased and not self.oscillates(resonance):
                    rows.append([modal_mass] + [math.nan] * (3 if lossy else 2))
                    continue
                if biased:
                    total, steady, double = about_rest(vector, omega)
                    lost, k3 = 0.5 * total.imag, whole * 4.0 / 3.0 * total.real
                    # only for the check of the in-plane inertia
                    energy, _, moved = (0.0, 0.0, 0.0) if stretch is None else stretch.harmonic_terms(vector[:about])
                    if abs(double) > DOUBLE_WARN * abs(steady) and abs(double) > 0.1 * abs(total):
                        doubled.append((omega / (2.0 * math.pi), abs(double / total)))
                else:
                    energy, lost, moved = stretch.harmonic_terms(vector)
                    k3 = whole * 32.0 / 3.0 * energy
                modal_stiffness = omega * omega * modal_mass
                held = modal_stiffness > 0.0
                rows.append([modal_mass, k3, 3.0 * k3 / (8.0 * modal_stiffness) if held else math.nan])
                if lossy:
                    rows[-1].append(2.0 * whole * lost / modal_stiffness if held else math.nan)
                if energy > 0.0:
                    heavy.append((omega / (2.0 * math.pi), omega * omega * moved / energy))
        finally:
            if stretch is not None:
                stretch.release()   # the in-plane factor: the rows are kept
            if biased:
                release()
        if doubled:
            model_check_of(self.domain).warn(
                f'{self._label()}: the deflected film answers strongly at twice the frequency of {_modes_text(doubled)} (in '
                'brackets the share of duffing_k3 from there)', 'another resonance lies near twice the frequency: duffing_k3 '
                'holds for small motion only, and both resonances then exchange energy',
                key=(self.name, 'double frequency', self._reruns))
        heavy = [(frequency, share) for frequency, share in heavy if share > INERTIA_WARN]
        if heavy:
            model_check_of(self.domain).warn(
                f'{self._label()}: {inertia_text(_modes_text(heavy))}', INERTIA_CONSEQUENCE,
                key=(self.name, 'in-plane inertia', self._reruns))
        self._duffing = (self.eigen_solve, stretch, rows)
        return [list(row) for row in rows]

    def mark_odd_mirror_faces(self, faces) -> None:
        """Outer faces of the antisymmetry feature (held as simply supported): mirror planes; a squeeze film vents
        there."""
        self._face_odd_mirrors.update(face for face in faces if face in FACES)

    def mirror_planes(self) -> list:
        """Outer faces that symmetry / antisymmetry features make mirror planes of the film."""
        return sorted((self._face_symmetries | self._face_odd_mirrors) - set(getattr(self, 'pml_faces', ())))

    def _mirror_images(self, system):
        """Per full dof: 2 ** (mirror planes that the connected film it lies on reaches), the drawn part x this = the
        whole film; None without mirror planes."""
        planes = self.mirror_planes()
        if not planes:
            return None
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        element_dofs, size = self._film_dofs(system), self._n_full()
        first = np.repeat(element_dofs[:, 0], element_dofs.shape[1])
        graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, element_dofs.ravel())), shape=(size, size))
        count, part = connected_components(graph, directed=False)
        images = np.ones(count)
        for face in planes:
            images[np.unique(part[self._face_dofs(system, face)])] *= 2.0
        return images[part]

    # --- subclass hooks -------------------------------------------------------------
    def _film_dofs(self, system) -> np.ndarray:
        """(solved elements, n) full-numbering dofs that connect the film."""
        raise NotImplementedError

    def _face_dofs(self, system, face) -> np.ndarray:
        """Full-numbering dofs on an outer face (those off the film too)."""
        raise NotImplementedError

    def _pad_pieces(self, system, pad) -> list:
        """Per connected piece of the film's edge that a resonance_rows.ClampPad holds: full-numbering displacement dofs."""
        raise NotImplementedError

    def _shape_samples(self, system, fields):
        """Yields blocks (values (modes, points) of the full-numbering fields [(dofs,) per mode], weights and areal density
        (points,), positions (points, dimensions)) of quadrature points on the film of the window."""
        raise NotImplementedError

    def _stretch_window(self) -> np.ndarray:
        """Bool per element: the elements whose deflection stretches the film (no PML ring)."""
        raise NotImplementedError

    def _solved_elements(self) -> np.ndarray:
        """Bool per element: the solved region before holes (a PML ring included)."""
        return self._stretch_window()

    def _bare_neighbours(self, elements, others) -> np.ndarray:
        """Indices of `others` (bool per element) that share an edge (1D: a node) with `elements`, held ones left out."""
        raise NotImplementedError

    def _element_places(self, elements) -> str:
        """'near (x, y) m ...' of some element indices, for a refusal."""
        raise NotImplementedError

    def _new_stretching(self, system, elements, modulus, poisson):
        """stretching.StretchingBase of the stretching film `elements` on the system's free dofs."""
        raise NotImplementedError

    def _element_measures(self, system) -> np.ndarray:
        """Area [m^2] per element (1D: cell width x 1 m along y)."""
        raise NotImplementedError

    def _prepare_geometry(self) -> None:
        raise NotImplementedError

    def _field_shape(self) -> tuple:
        raise NotImplementedError

    def _n_elements(self) -> int:
        raise NotImplementedError

    def _n_full(self) -> int:
        raise NotImplementedError

    def _element_values(self, array) -> np.ndarray:
        """Host float64 (n_elements,) of a field-shaped host array."""
        raise NotImplementedError

    def _field_array(self, values) -> np.ndarray:
        """Field-shaped host array of per-element values (inverse of _element_values; 0 outside the window)."""
        raise NotImplementedError

    def _new_system(self, pml):
        raise NotImplementedError

    def _apply_coefficients(self, system, coefficients) -> None:
        raise NotImplementedError

    def _pml(self, omega_reference, coefficients):
        return None

    def _probe_value(self, probe, values) -> complex:
        """w of the probe for full-numbering values (linear in values)."""
        raise NotImplementedError

    def _element_phasors(self) -> np.ndarray:
        raise NotImplementedError

    def _displacement_dofs(self):
        """Index of the full-numbering dofs that are displacements (every one of w; Hermite lines: the w dofs)."""
        return slice(0, self._n_full())

    def _dof_points(self) -> np.ndarray:
        """(n_full, d) positions [m] of the full numbering."""
        raise NotImplementedError

    def _probe_row(self, probe):
        """(1, n_full) sparse row giving the probe's w from physical full-numbering values (time domain)."""
        raise NotImplementedError

    def _group_load(self, system, items) -> np.ndarray:
        """System-numbering complex load of one time-function group's items (_record_load)."""
        raise NotImplementedError

    def _initial_rows(self, system, elements, value) -> tuple:
        """(system positions, values in system units) of an initial value (number or callable of (n, 2) points) on
        the dofs of the masked elements."""
        raise NotImplementedError

    def _setup_time_port(self, system, port) -> None:
        raise ValueError(f'{self._label()}: time-domain ports need a triangle mesh')

    def _record_frequency(self, frequency) -> None:
        """After a driven solve at frequency [Hz]: record feature outputs beyond the probes (ports)."""

    def _reset_records(self) -> None:
        """Forget the records _record_frequency wrote."""


def complex_amplitude(amplitude, phase_degrees):
    """amplitude (number or host array) x exp(j phase) [deg] as complex128."""
    return np.asarray(amplitude, dtype=np.complex128) * complex(np.exp(1j * math.radians(float(phase_degrees))))


def pencil_shift_solver(stiffness, mass, eigen_solver, pencil='auto', damping=None, negative=0, **filters):
    """(solve_at(target [Hz], n) -> HarmonicResonanceSolve, count_below(omega^2) -> eigenvalues below (an
    InertiaCounter: the caller releases it), or None for a complex or damped pencil) of a host K, M (and a viscous
    damping C: the quadratic pencil, solve_damped_resonances; pencil 'general' = not complex symmetric) on the free
    unknowns (fem.resonance_search); negative: InertiaCounter; filters as solve_harmonic_resonances."""
    if damping is not None:
        def solve_damped_at(target_frequency, n_resonances):
            return solve_damped_resonances(stiffness, damping, mass, target_frequency, n_resonances,
                                           eigen_solver=eigen_solver, symmetric=pencil != 'general',
                                           label=RESONANCE_LABEL, **filters)
        return solve_damped_at, None

    def solve_at(target_frequency, n_resonances):
        return solve_harmonic_resonances(stiffness, mass, target_frequency, n_resonances, eigen_solver=eigen_solver,
                                         pencil=pencil, label=RESONANCE_LABEL, **filters)

    real = not (np.iscomplexobj(stiffness.data) or np.iscomplexobj(mass.data))
    return solve_at, (InertiaCounter(stiffness, mass, eigen_solver, negative) if real else None)


class InertiaCounter:
    """count_below(omega^2) -> eigenvalues below of a real symmetric host K, M: one ShiftPencil of the eigen solver and
    its factor kept across counts (refactorised in place, a cuDSS plan reused, as mechanics.modal.ModalPencil);
    release() frees the factor (a cuDSS factor lives outside the cupy pool). negative: negative eigenvalues that
    massless unknowns (rest_shape.RestExtension) add at every shift, not counted."""

    def __init__(self, stiffness, mass, eigen_solver, negative=0):
        self.negative = negative
        self.stiffness, self.mass = stiffness.tocsr(), mass.tocsr()
        self.eigen_solver = eigen_solver
        self.pencil = None
        self.factor = None

    def __call__(self, eigenvalue):
        if self.pencil is None:
            self.pencil = self.eigen_solver.shift_pencil((self.stiffness,), self.mass, np.float64, symmetric=True)
        try:
            shift_inertia, self.factor = self.eigen_solver.count_below(self.stiffness, self.mass, eigenvalue,
                                                                       previous=self.factor, pencil=self.pencil)
        except Exception:
            self.release()
            raise
        return None if shift_inertia is None else shift_inertia.n_below - self.negative

    def release(self) -> None:
        factor, self.factor = self.factor, None
        self.pencil = None
        release = getattr(factor, 'release', None)
        if release is not None:
            release()
