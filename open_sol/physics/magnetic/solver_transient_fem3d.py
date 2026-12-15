"""magnetic_fields_transient_3d on a tetrahedron mesh (MagneticTransientFEMPhysics3D): 3D time-domain magnetics with
eddy currents, curl(H(B)) + sigma (dA/dt + V grad phi0) + alpha A = curl T, for the modified vector potential A (E =
-dA/dt in plain conductors: no nodal electric potential) on Nedelec (first kind) degree 1 / 2 edge elements on the
window elements (real float64). alpha_e = gauge x nu0 / (mu_e L^2) per element (mu_e the build's largest initial
relative permeability, L the window diagonal): a small gauge mass; every load stays orthogonal to gradients (coils int
T . curl W, the natural face loads, solid-conductor terms M_sigma grad phi0), so A is the discretely divergence-free
one. Time: variable-step BDF2 (backward Euler on the first step) or backward Euler; each step minimises Phi(x) = int
w(B) + x^T Q x / 2 - b . x, Q = (c0 / dt) M_sigma (+ conductor border) + M_alpha (+ the linear curl part), by Newton on
the saturating elements (single-valued curves: J_s or bh_curve, isotropic; tangent nu I + (nu_d - nu) e e^T per rule
point, nedelec_curl_tangent_blocks_3d) with an Armijo line search on Phi; a linear model factorises once per c0 / dt.
One real symmetric LDL^T per operator through the 'linear' sparse_direct role (circuit.RecycledFactor(real=True)).
Stranded coils driven by a current waveform, a voltage waveform (internal Schur complement on the cached port
responses) or an external circuit (core.circuit transient ports, backward Euler only); solid conductors with two
terminal faces (E = -dA/dt - V grad phi0, phi0 the DC potential: 1 on the plus face, 0 on the minus face) driven by a
voltage, a net current (bordered unknown V dt / c0) or an external circuit. Outer faces: insulation (n x A = 0, the
default), perfect magnetic conductor or an applied tangential H(t) (natural load); model mirror planes (MirrorTotals:
energies, coils and conductors unfolded, the drives belong to the unfolded devices). Element fields at the latest step;
heat-coupling port take_loss_power (ohmic loss + hysteretic work). Constitutive seam: constitutive_points (single-valued
B -> H, the tangent, w) and hysteresis3d.HysteresisPoints3D (Jiles-Atherton where ja_ms > 0, component-wise, state per
element at degree 1 / per Newton rule point at degree 2; Newton then globalises by a residual-norm line search, the
trapezoid JA energy being only sub-increment consistent). Energy bookkeeping (_bookkeeping): input = stored + hysteresis
+ eddy + numerical dissipation, closed to the Newton residual for either time scheme. Lorentz force density: element
means of J x B (lorentz_force_density, the 3D Lorentz coupling). Moving conductors (motion3d, Eulerian): J = sigma (E +
v x B) with a prescribed rigid translation / rotation, the operator term -C (nonsymmetric: RecycledFactor then factors
LU, and Newton globalises by the residual-norm search), drag force / torque and the mechanical power in the
bookkeeping."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FACES_3D, MU0
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.iteration_log import IterationStream, active_log
from ...fem.assembly3d import nedelec_blocks_3d, nedelec_curl_tangent_blocks_3d, rule_values_3d
from ...fem.dofs3d import lagrange_dofs_3d, nedelec_gradient_matrix
from ...fem.elements3d import piola_curls_3d, tetrahedron_geometry
from ...fem.fixed_pattern import FixedPatternCsr, scatter_add
from ...fem.mesh3d import sliver_warnings
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_nedelec_3d
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .circuit import RecycledFactor
from .coils3d import coil_edge_drive_per_ampere
from .fields import TRANSIENT_3D_FIELD_NAMES, TRANSIENT_3D_PROBE_COMPONENTS
from .hysteresis import JA_PARAMETERS
from .hysteresis3d import HysteresisPoints3D
from .lorentz3d import reached_planes, rule_positions, totals_scalars, unfold_totals
from .materials import (CONDUCTIVITY_3D_ARRAYS, MAGNETIC_TRANSIENT_3D_SCHEMA, PERMEABILITY_3D_ARRAYS,
                        SATURATION_ARRAY)
from .motion3d import element_peclet, moving_conductor, refuse_mirror_misfit, velocity_blocks
from .nedelec_common3d import AXES, CONDUCTIVITY_NAMES, ORDERS, PERMEABILITY_NAMES, POST_CHUNK, NedelecMagnetics3D
from .renderer import MAGNETIC_TRANSIENT_3D_FIELD_INFOS
from .saturation import bh_curve, refuse_curve_conflicts, saturation_curve_terms, tabulated_curve_terms
from .solver_transient_fem import WAVEFORMS, waveform_value
from .system_fem import ARMIJO_FRACTION, ENERGY_ROUNDING, MIN_STEP
from .transient_points3d import (CURRENT, ENERGY, FIELD_MAGNITUDE, FLUX, FORCE, LOSS, MOMENT, N_INTEGRALS, RIGHT_WORK,
                                 VOLUME, rule_basis, step_kernels)

DEFAULT_GAUGE = 1e-6        # alpha_e = gauge_regularization x nu0 / (mu_e L^2)
TIME_SCHEMES = ('bdf2', 'backward_euler')
COIL_DRIVES = ('current', 'voltage', 'circuit')
CONDUCTOR_DRIVES = ('voltage', 'current', 'circuit')
ASSEMBLY_CHUNK = 50_000     # elements per block stack of the linear assembly (bounds the (m, n, n) temporaries)
NONLINEAR_CHUNK = 20_000    # saturating elements per tangent group (one FixedPatternCsr slot map each)
HYSTERETIC = -3             # curve index of a Jiles-Atherton element (-2 linear, -1 J_s curve, k >= 0 bh_curve k)
ENERGY_NAMES = ('energy', 'eddy_loss', 'eddy_energy', 'hysteresis_energy', 'mechanical_power', 'mechanical_energy',
                'input_energy', 'numerical_dissipation')
RESIDUAL_DECREASE = 1e-4    # sufficient decrease of the residual-norm line search (hysteretic models)
FIELD_ROUNDING = 1e-12      # round-off of a JA field H = B / mu0 - M relative to B / mu0 (the Newton residual floor)
EPSILON = float(np.finfo(np.float64).eps)
# eps x the gauge condition estimate (_gauge_condition): a nonlinear model warns above WARNING (the JA slab self-test
# stalled at ~2 on quadratic elements and passed at ~0.5 on linear ones), the warning suggests the gauge of TARGET, a
# Newton failure names the gauge above HINT
GAUGE_ROUNDING_WARNING, GAUGE_ROUNDING_TARGET, GAUGE_ROUNDING_HINT = 1.0, 1e-2, 1e-2


def bdf_coefficients(dt, dt_previous, scheme) -> tuple:
    """(c0, w_n, w_previous) of dA/dt ~ (c0 a_n+1 - w_n a_n - w_previous a_n-1) / dt: backward Euler (1, 1, 0) for
    'backward_euler' or without a previous step (dt_previous None), else variable-step BDF2 with r = dt / dt_previous:
    ((1 + 2 r) / (1 + r), 1 + r, -r^2 / (1 + r))."""
    if scheme not in TIME_SCHEMES:
        raise ValueError(f'time_scheme must be one of {TIME_SCHEMES}, got {scheme!r}')
    if scheme == 'backward_euler' or dt_previous is None:
        return 1.0, 1.0, 0.0
    ratio = dt / dt_previous
    return (1.0 + 2.0 * ratio) / (1.0 + ratio), 1.0 + ratio, -ratio * ratio / (1.0 + ratio)


def constitutive_points(flux, curve_index, permeability, polarization, curves) -> tuple:
    """(H (m, q, 3) [A/m], tangent D (m, q, 6) [m/H] in fem.assembly3d pair order (xx, yy, zz, xy, xz, yz), energy
    density w (m, q) [J/m^3]) of rule-point flux densities B (m, q, 3) on saturating elements: curve_index (m,) -1 the
    J_s curve of permeability (m,) mu_dc and polarization (m,) J_s (saturation.saturation_curve_terms), k >= 0 the
    BHCurve curves[k] (tabulated_curve_terms); H = nu B, D = nu I + (nu_d - nu) e e^T (e = B / |B|). The single-valued
    half of the Newton loop's constitutive seam (_points; the Jiles-Atherton elements go to HysteresisPoints3D)."""
    magnitude = np.sqrt(np.einsum('mqc,mqc->mq', flux, flux))
    secant = np.empty_like(magnitude)
    differential = np.empty_like(magnitude)
    energy = np.empty_like(magnitude)
    saturating = curve_index < 0
    if saturating.any():
        terms = saturation_curve_terms(magnitude[saturating], permeability[saturating, None],
                                       polarization[saturating, None], np)
        secant[saturating], differential[saturating], energy[saturating] = terms
    for index, curve in enumerate(curves):
        rows = curve_index == index
        if rows.any():
            secant[rows], differential[rows], energy[rows] = tabulated_curve_terms(magnitude[rows], curve, np)
    if (curve_index >= len(curves)).any():
        raise ValueError(f'constitutive_points: curve index beyond the {len(curves)} curves')
    safe = np.where(magnitude > 0.0, magnitude, 1.0)
    direction = flux / safe[..., None]
    extra = differential - secant
    tangent = np.empty(magnitude.shape + (6,))
    tangent[..., :3] = secant[..., None] + extra[..., None] * direction * direction
    tangent[..., 3] = extra * direction[..., 0] * direction[..., 1]
    tangent[..., 4] = extra * direction[..., 0] * direction[..., 2]
    tangent[..., 5] = extra * direction[..., 1] * direction[..., 2]
    return secant[..., None] * flux, tangent, energy


@dataclass(eq=False)
class TransientCoil3D:
    """Stranded coil on tetrahedra (coils3d edge drive T): axis index, turns, fill factor, host bool winding, T per
    ampere (Nedelec-1 edge dofs), its load int T . curl W per ampere (n_dofs,), drive 'current' (amplitude [A] x
    waveform), 'voltage' (amplitude [V] x waveform at the terminals) or 'circuit' (an external circuit); R_dc [Ohm];
    current / voltage / flux_linkage of the latest step (circuit_current: the last solved port current), all of the
    DRAWN winding; mirror_factor: 2 per model mirror plane the winding reaches (its images in series: a voltage drive
    belongs to the unfolded coil, terminal_voltage / _flux_linkage / _resistance unfold the drawn values)."""
    name: str
    axis_index: int
    turns: int
    fill_factor: float
    winding: np.ndarray
    per_ampere: np.ndarray
    load: np.ndarray
    drive: str
    amplitude: float
    waveform: str
    frequency: float
    phase: float
    resistance: float = math.nan
    circuit_current: complex = 0j
    current: float = 0.0
    voltage: float = 0.0
    flux_linkage: float = 0.0
    mirror_factor: float = 1.0

    def prescribed(self, time) -> float:
        """The drive at `time` on the drawn winding (a voltage drive: the unfolded value / mirror_factor)."""
        value = waveform_value(self.waveform, self.amplitude, self.frequency, self.phase, time)
        return value / self.mirror_factor if self.drive == 'voltage' else value

    @property
    def solved_current(self) -> float:
        return self.current

    @property
    def terminal_voltage(self) -> float:
        return self.mirror_factor * self.voltage

    @property
    def terminal_flux_linkage(self) -> float:
        return self.mirror_factor * self.flux_linkage

    @property
    def terminal_resistance(self) -> float:
        return self.mirror_factor * self.resistance


@dataclass(eq=False)
class FieldFaces3D:
    """Applied tangential H(t) = field x waveform on outer faces (the faces of solver._face_group == its index that
    are still magnetic_field faces at the build): its load per unit waveform (n_dofs,), None before a build."""
    name: str
    field: np.ndarray
    waveform: str
    frequency: float
    phase: float
    load: np.ndarray = None

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, self.frequency, self.phase, time)


@dataclass(eq=False)
class SolidConductor3D:
    """Solid conductor with two terminal faces (window sides plus_face / minus_face; current I enters at plus, V = phi
    plus - phi minus): E = -dA/dt - V grad phi0 on its elements. Drive 'voltage' (amplitude [V] x waveform), 'current'
    (amplitude [A] x waveform: V a bordered unknown) or 'circuit'. Build data: elements, phi0 (Lagrange of the Nedelec
    degree), g = G phi0 (n_dofs), coupling c = M_sigma,k g, conductance G_c = g . c [S] of the drawn part. current /
    voltage: the DRAWN part's values of the latest step; current_factor / voltage_factor: 2 per even mirror plane it
    reaches (images in parallel) / per odd plane holding a terminal (in series): the drive values belong to the
    unfolded conductor, terminal_current / _voltage and resistance (DC) unfold."""
    name: str
    mask: np.ndarray
    plus_face: str
    minus_face: str
    drive: str
    amplitude: float
    waveform: str
    frequency: float
    phase: float
    elements: np.ndarray = None
    potential: np.ndarray = None
    gradient: np.ndarray = None
    coupling: np.ndarray = None
    conductance: float = math.nan
    circuit_current: complex = 0j
    current: float = 0.0
    voltage: float = 0.0
    current_factor: float = 1.0
    voltage_factor: float = 1.0

    def prescribed(self, time) -> float:
        """The drive at `time` on the drawn part: the unfolded voltage / voltage_factor or current / current_factor."""
        value = waveform_value(self.waveform, self.amplitude, self.frequency, self.phase, time)
        return value / (self.voltage_factor if self.drive == 'voltage' else self.current_factor)

    @property
    def terminal_current(self) -> float:
        return self.current_factor * self.current

    @property
    def terminal_voltage(self) -> float:
        return self.voltage_factor * self.voltage

    @property
    def resistance(self) -> float:
        """DC resistance [Ohm] of the unfolded conductor."""
        return self.voltage_factor / (self.current_factor * self.conductance)


class MagneticTransientFEMPhysics3D(NedelecMagnetics3D):
    """Transient A on a fem.domain3d.TetrahedronDomain (window elements; insulation-face and untouched dofs held at 0):
    BDF2 / backward Euler with a Newton loop per step on the saturating elements; the free unknowns (+ one border row
    per current- or circuit-driven solid conductor) factorised as one real symmetric system."""

    type_label = 'magnetic_fields_transient_3d'
    material_schema = dict(MAGNETIC_TRANSIENT_3D_SCHEMA)
    value_dtype = np.float64
    probe_components = TRANSIENT_3D_PROBE_COMPONENTS

    def __init__(self, domain, time_step: float, discretization: str = 'quadratic', time_scheme: str = 'bdf2',
                 gauge_regularization: float = DEFAULT_GAUGE, nonlinear_tolerance: float = 1e-8,
                 nonlinear_max_iterations: int = 30, host_solver=None):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        if discretization not in ORDERS:
            raise ValueError(f"discretization must be one of {', '.join(ORDERS)}, got {discretization!r}")
        if time_scheme not in TIME_SCHEMES:
            raise ValueError(f"time_scheme must be one of {', '.join(TIME_SCHEMES)}, got {time_scheme!r}")
        if not (math.isfinite(gauge_regularization) and gauge_regularization > 0.0):
            raise ValueError(f'{self.type_label}: gauge_regularization must be finite and > 0, got '
                             f'{gauge_regularization}')
        if not (nonlinear_tolerance > 0.0 and int(nonlinear_max_iterations) >= 1):
            raise ValueError(f'{self.type_label}: needs nonlinear_tolerance > 0 and nonlinear_max_iterations >= 1')
        self.time_step = float(time_step)
        self.time_scheme = time_scheme
        self.gauge_regularization = float(gauge_regularization)
        self.tolerance = float(nonlinear_tolerance)
        self.max_iterations = int(nonlinear_max_iterations)
        self._order_setting = ORDERS[discretization]
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver, real=True)
        self.circuit = None
        self.finalize_warnings = []
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Dof maps, outer faces (all insulation) and the rest state; clears faces, coils, conductors, curves and
        probes; assembly is deferred to finalize."""
        self._prepare_space(domain, self._order_setting)
        n_elements = self.window.size
        self._face_group = np.full(self.outer_faces.size, -1, dtype=np.int64)   # FieldFaces3D index per outer face
        self.boundaries = []
        self.conductors = []
        self.moving = []             # MovingConductor3D regions (motion3d)
        self._bh_curves = []         # (host element mask, BHCurve)
        self.values = np.zeros(self.dofs.n_dofs)   # A at self.time (full numbering)
        self._previous = None        # A one step earlier (BDF2 history), None before the second step
        self._dt_previous = None
        self._rate = np.zeros(self.dofs.n_dofs)    # dA/dt of the latest step
        self.time = 0.0
        self.n_steps = 0
        self._newton_iterations = 0
        self._energies = dict.fromkeys(ENERGY_NAMES, 0.0)
        self._loss_energy = np.zeros(n_elements)
        self._loss_time = 0.0
        self._coil_current_density = np.zeros((n_elements, 3))
        self._element_values = {name: np.zeros(n_elements) for name in TRANSIENT_3D_FIELD_NAMES}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in TRANSIENT_3D_FIELD_NAMES}
        self._lorentz = np.zeros((n_elements, 3))   # element mean of J x B [N/m^3] at the latest step
        self._lorentz_totals = {}    # body name -> (int J x B dV, int r x (J x B) dV) of the latest step (drawn bodies)
        self._hysteresis = None      # HysteresisPoints3D of the ja_ms > 0 elements (kept over rebuilds), None without
        self._velocity_data = None   # pattern data of the motion term C (motion3d), None without moving conductors
        self._host_dirty = True
        self._built = False
        self._matrix = None          # the reduced (bordered) operator of the factor
        self._operator_key = None    # c0 / dt of the constant part
        self._operator_revision = 0
        self._voltage_responses = None   # (revision, columns, responses) of the voltage-driven coils
        self._step_context = None    # (c0 / dt, dt, history) of the step being solved
        self._numpy_points = 0       # rule points the numpy post-processing did (transient_points3d.step_kernels)

    def finalize(self) -> None:
        """Validate the drives against the circuit, build the operator data (bad inputs fail before the first step);
        warns on slivers."""
        unbound = [item.name for item in (*self.coils, *self.conductors)
                   if item.drive == 'circuit' and (self.circuit is None or not self.circuit.drives(item))]
        if unbound:
            raise ValueError(f"{self._label()}: {', '.join(unbound)} have drive 'circuit' but no external_circuit "
                             'feature names them')
        if self.circuit is not None and self.time_scheme != 'backward_euler':
            raise ValueError(f"{self._label()}: an external circuit steps by backward Euler: set time_scheme "
                             "'backward_euler'")
        if self.circuit is not None and any(coil.drive == 'voltage' for coil in self.coils):
            raise ValueError(f"{self._label()}: a coil with drive 'voltage' beside an external circuit: drive it "
                             'from the circuit (a V source)')
        self._check_mirror_face_kinds()
        self._build()
        self.finalize_warnings = list(sliver_warnings(self.domain.mesh))
        condition, shortest = self._gauge_conditioning
        rounding = EPSILON * condition
        if self._nonlinear.size and rounding > GAUGE_ROUNDING_WARNING:
            self.finalize_warnings.append(
                f'{self._label()}: gauge_regularization {self.gauge_regularization:g} leaves the step operator a '
                f'condition of ~{condition:.2g} (largest initial mu_r x (order x window diagonal / shortest edge '
                f'{shortest:.3g} m)^2 / gauge), so each solve has a relative round-off of ~{rounding:.2g} and Newton '
                f'can stall above its tolerance; raise gauge_regularization to about '
                f'{self.gauge_regularization * rounding / GAUGE_ROUNDING_TARGET:.1g}')

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & set(JA_PARAMETERS):
            if self.n_steps:
                raise ValueError(f'{self._label()}: Jiles-Atherton parameters cannot change during a run (the '
                                 'hysteresis state would lose its meaning)')
            self._hysteresis = None   # rebuilt from the new arrays (demagnetised) at the next build
            self._host_dirty = True
        if names & (PERMEABILITY_3D_ARRAYS | CONDUCTIVITY_3D_ARRAYS | {SATURATION_ARRAY}):
            self._host_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to rest at t = 0 (A, history, energies, loss window, circuit) and
        clear the probe series."""
        for probe, _element, _reference in self.probes:
            probe.clear()
        self.values = np.zeros(self.dofs.n_dofs)
        self._previous = None
        self._dt_previous = None
        self._rate = np.zeros(self.dofs.n_dofs)
        self.time = 0.0
        self.n_steps = 0
        self._energies = dict.fromkeys(ENERGY_NAMES, 0.0)
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        self._coil_current_density[...] = 0.0
        self._element_values = {name: np.zeros(self.window.size) for name in TRANSIENT_3D_FIELD_NAMES}
        for name in TRANSIENT_3D_FIELD_NAMES:
            self._state[name][...] = 0.0
        self._lorentz[...] = 0.0
        self._lorentz_totals = {}
        if self._hysteresis is not None:
            self._hysteresis.reset()
        for coil in self.coils:
            coil.current = coil.voltage = coil.flux_linkage = 0.0
            coil.circuit_current = 0j
        for conductor in self.conductors:
            conductor.current = conductor.voltage = 0.0
            conductor.circuit_current = 0j
        for region in self.moving:
            region.power = 0.0
        if self.circuit is not None:
            self.circuit.reset()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """One BDF2 / backward-Euler step over [t, t + dt] (fields, probes and terminal values belong to t + dt); dt
        None / inf: only a probe sample at t (end-of-run flush)."""
        t = 0.0 if t is None else float(t)
        if dt is None or not math.isfinite(dt):
            self._record_probes(t)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a step needs dt > 0, got {dt}')
        self._advance(t + float(dt), float(dt))
        self._record_probes(t + float(dt))

    def dt_limit(self) -> float:
        return self.time_step

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        raise ValueError(f"{self.type_label} '{self.name}' has no source slots; got '{name}'")

    def take_loss_power(self, out) -> bool:
        """Heat-coupling port (magnetic_transient_3d_heat_loss): write the mean ohmic loss density plus the hysteretic
        work rate (trapezoid int H . dB per step on the ja_ms elements: the loop loss over whole cycles) [W/m^3] per
        element since the last call into out ((n_elements,) on the backend), then restart the window; False (out
        untouched)
        when no step ran since. Each call restarts the window: one reader per physics."""
        if not self._loss_time > 0.0:
            return False
        out[...] = self.xp.asarray(self._loss_energy / self._loss_time, dtype=DTYPE)
        self._loss_energy[...] = 0.0
        self._loss_time = 0.0
        return True

    def renderer(self):
        return LagrangeSampleRenderer(self, 'magnetic', MAGNETIC_TRANSIENT_3D_FIELD_INFOS,
                                      lambda: f't = {self.time:.4g} s, step {self.n_steps}')

    # --- properties and records ------------------------------------------------
    @property
    def n_solves(self) -> int:
        return self.n_steps

    @property
    def host_factor_bytes(self):
        return self._factor.factor_bytes

    def scalars(self) -> dict:
        """energy [J] (int w dV of the single-valued materials at the latest step), eddy_loss [W] (ohmic loss int sigma
        |E|^2 dV of eddy currents and solid conductors at the latest step), eddy_energy [J] (cumulative, eddy_loss x dt
        per step), hysteresis_energy [J] (cumulative trapezoid int H . dB over the hysteretic elements), the
        mechanical_power [W] (int v . (J x B) dV over the moving conductors at the latest step: the field's work rate
        on them) and mechanical_energy [J] (its cumulative dt sum), the bookkeeping input_energy, numerical_dissipation
        and energy_balance_error = input - energy - hysteresis - eddy - mechanical - numerical [J] (_bookkeeping), the
        _energies entries x the window mirror factor (2 per model mirror plane; 1 without), per coil <coil>_current /
        _voltage / _flux_linkage, per solid conductor <conductor>_current / _voltage (the unfolded terminal values),
        per moving conductor <region>_power [W] (with its joined mirror images) and, for a rotation,
        <region>_axis_torque [N m] (about its axis); {} before a step."""
        if self.n_steps == 0:
            return {}
        factor = self.window_mirror_factor
        values = {key: factor * value for key, value in self._energies.items()}
        values['energy_balance_error'] = (values['input_energy'] - values['energy'] - values['hysteresis_energy']
                                          - values['eddy_energy'] - values['mechanical_energy']
                                          - values['numerical_dissipation'])
        values.update(self.lorentz_scalars())
        values.update(self._motion_scalars())
        for coil in self.coils:
            values.update({f'{coil.name}_current': coil.current, f'{coil.name}_voltage': coil.terminal_voltage,
                           f'{coil.name}_flux_linkage': coil.terminal_flux_linkage})
        for conductor in self.conductors:
            values.update({f'{conductor.name}_current': conductor.terminal_current,
                           f'{conductor.name}_voltage': conductor.terminal_voltage})
        return values

    def field_energy(self) -> float:
        return self.window_mirror_factor * self._energies['energy']

    def lorentz_force_density(self) -> tuple:
        """(f_x, f_y, f_z) [N/m^3] (n_elements,) float32 on the backend: element means of J x B at the latest step (J
        = coil + sigma E, rule-point products; 0 outside the window and before a step): the LorentzForceSolver
        hook."""
        xp = self.xp
        return tuple(xp.asarray(self._lorentz[:, axis], dtype=DTYPE) for axis in range(3))

    def lorentz_scalars(self) -> dict:
        """<body>_force_x / _y / _z [N] and _torque_x / _y / _z [N m] (about the model origin) of each coil, solid
        conductor and of the whole window ('lorentz') at the latest step: int J x B dV and int r x (J x B) dV, unfolded
        over the model mirror planes the body reaches (lorentz3d; none without mirror planes)."""
        mirror = getattr(self, 'mirror_faces', {}) or {}
        window = self.domain.mesh.window
        values = {}
        for name, (force, moment) in self._lorentz_totals.items():
            planes = reached_planes(mirror, self._body_touched(name), window) if mirror else []
            values.update(totals_scalars(name, *unfold_totals(force, moment, planes)))
        return values

    def _motion_scalars(self) -> dict:
        """<region>_power (x 2 per model mirror plane the region reaches: its joined images move with it) and, for a
        rotation, <region>_axis_torque of the unfolded Lorentz totals about the axis."""
        mirror = getattr(self, 'mirror_faces', {}) or {}
        window = self.domain.mesh.window
        values = {}
        for region in self.moving:
            planes = reached_planes(mirror, self._body_touched(region.name), window) if mirror else []
            values[f'{region.name}_power'] = 2.0 ** len(planes) * region.power
            if region.motion == 'rotation' and region.name in self._lorentz_totals:
                values[f'{region.name}_axis_torque'] = region.axis_torque(
                    *unfold_totals(*self._lorentz_totals[region.name], planes))
        return values

    def _body_touched(self, name) -> set:
        """Window sides an element of body `name` (a coil, a conductor, a moving region, 'lorentz' = the window) has a
        face on."""
        mesh = self.domain.mesh
        if name == 'lorentz':
            mask = self.window
        else:
            item = next(item for item in (*self.coils, *self.conductors, *self.moving) if item.name == name)
            mask = item.winding if isinstance(item, TransientCoil3D) else item.mask
        touched = set()
        for side in FACES_3D:
            owners = mesh.face_elements[self._side_faces[side], 0]
            if mask[owners[owners >= 0]].any():
                touched.add(side)
        return touched

    def work_counters(self) -> dict:
        counters = {'solves': self.n_steps, 'newton_iterations': self._newton_iterations}
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solve_summary(self):
        if self._matrix is None:
            return None
        solver = self.host_solver
        return (f'{solver.back_end} Nedelec degree {self.order} tetrahedra ({self.time_scheme}), '
                f'{self._matrix.shape[0]:,} unknowns, {self.n_steps} steps, {self._newton_iterations} Newton '
                f'iterations, {solver.n_factorizations} factorisations')

    # --- magnetics API (the definition callbacks) --------------------------------
    def set_boundary(self, faces, kind, field=(0.0, 0.0, 0.0), waveform='constant', frequency=0.0, phase=0.0,
                     name='magnetic_field') -> None:
        """Condition on outer window faces (mesh face indices; a later call wins shared faces): 'insulation',
        'perfect_magnetic_conductor' or 'magnetic_field' (n x H = n x field f(t), field the H amplitude [A/m] (3,), f
        the waveform)."""
        positions = self._face_positions(faces, kind)
        self._face_kind[positions] = ('insulation', 'perfect_magnetic_conductor', 'magnetic_field').index(kind)
        self._face_group[positions] = -1
        if kind == 'magnetic_field':
            field = np.asarray(field, dtype=np.float64).reshape(3)
            if not np.isfinite(field).all():
                raise ValueError(f'{self._label()}: the applied H must be finite, got {field}')
            if waveform not in WAVEFORMS:
                raise ValueError(f'{self._label()}: waveform must be one of {WAVEFORMS}, got {waveform!r}')
            self._face_group[positions] = len(self.boundaries)
            self.boundaries.append(FieldFaces3D(name, field, waveform, float(frequency), float(phase)))
        self._host_dirty = True

    def add_coil(self, name, mask, axis, turns, amplitude=1.0, waveform='constant', frequency=0.0, phase=0.0,
                 fill_factor=1.0, drive='current') -> TransientCoil3D:
        """Stranded coil around axis 'x' / 'y' / 'z' on the masked winding elements (closed around a hole in every
        section normal to the axis, coils3d): J = turns I curl(T per ampere), no eddy current in the winding; drive
        'current' (I = amplitude f(t)), 'voltage' (terminal V = amplitude f(t), V = R_dc I + d(flux linkage)/dt) or
        'circuit'."""
        if int(turns) < 1 or not 0.0 < float(fill_factor) <= 1.0:
            raise ValueError(f"coil '{name}': need turns >= 1 and 0 < fill_factor <= 1, got {turns}, {fill_factor}")
        if axis not in AXES:
            raise ValueError(f"coil '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        if drive not in COIL_DRIVES:
            raise ValueError(f"coil '{name}': drive must be one of {COIL_DRIVES}, got {drive!r}")
        if waveform not in WAVEFORMS:
            raise ValueError(f"coil '{name}': waveform must be one of {WAVEFORMS}, got {waveform!r}")
        self._refuse_duplicate(name)
        winding = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        per_ampere, _length = coil_edge_drive_per_ampere(self.domain.mesh, winding, axis, int(turns),
                                                         f"coil '{name}'", self.domain.locate)
        coil = TransientCoil3D(name, AXES.index(axis), int(turns), float(fill_factor), winding, per_ampere,
                               self._curl_load(per_ampere), drive, float(amplitude), waveform, float(frequency),
                               float(phase),
                               mirror_factor=self._coil_mirror_factor(name, self._touched_mirror_faces(winding)))
        self.coils.append(coil)
        self._host_dirty = True   # the winding loses its eddy currents
        return coil

    def add_solid_conductor(self, name, mask, plus_face='x_lo', minus_face='x_hi', drive='voltage', amplitude=1.0,
                            waveform='constant', frequency=0.0, phase=0.0) -> SolidConductor3D:
        """Solid conductor on the masked elements (sigma_dc > 0 on every axis, no coil winding or other conductor)
        between its faces on the window sides plus_face and minus_face (insulation faces): drive 'voltage' (V =
        amplitude f(t)), 'current' (I = amplitude f(t), entering at plus) or 'circuit'."""
        if plus_face not in FACES_3D or minus_face not in FACES_3D or plus_face == minus_face:
            raise ValueError(f"solid conductor '{name}': plus_face and minus_face must be two different window sides "
                             f'of {FACES_3D}, got {plus_face!r}, {minus_face!r}')
        if drive not in CONDUCTOR_DRIVES:
            raise ValueError(f"solid conductor '{name}': drive must be one of {CONDUCTOR_DRIVES}, got {drive!r}")
        if waveform not in WAVEFORMS:
            raise ValueError(f"solid conductor '{name}': waveform must be one of {WAVEFORMS}, got {waveform!r}")
        self._refuse_duplicate(name)
        conductor = SolidConductor3D(name, np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window, plus_face,
                                     minus_face, drive, float(amplitude), waveform, float(frequency), float(phase))
        if not conductor.mask.any():
            raise ValueError(f"{self._label()}: solid conductor '{name}' selects no window element")
        conductor.current_factor, conductor.voltage_factor = self._conductor_mirror_factors(
            name, conductor.mask, plus_face, minus_face)
        self.conductors.append(conductor)
        self._host_dirty = True
        return conductor

    def add_moving_conductor(self, name, mask, motion='translation', velocity=(0.0, 0.0, 0.0), axis=(0.0, 0.0, 1.0),
                             centre=(0.0, 0.0, 0.0), speed=0.0, max_peclet=1.0):
        """Prescribed rigid motion of the conductor on the masked window elements (motion3d, Eulerian: the mesh stays,
        J = sigma (E + v x B) there): 'translation' at velocity (3,) [m/s] or 'rotation' about the unit axis through
        centre [m] at speed [rpm] (right-handed about +axis). The region must be invariant under its motion (not
        checked); refused at the build: a coil winding, solid conductor, Jiles-Atherton element or another moving
        region in it, an element without sigma_dc, an element Peclet number above max_peclet."""
        self._refuse_duplicate(name)
        region = moving_conductor(name, np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window, motion,
                                  velocity, axis, centre, speed, max_peclet, self._label())
        if not region.mask.any():
            raise ValueError(f"{self._label()}: moving conductor '{name}' selects no window element")
        self.moving.append(region)
        self._host_dirty = True
        return region

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated B-H curve [(H [A/m], B [T]), ...] on the masked window elements (isotropic, mu_dc ignored there;
        a later curve wins shared elements). False when the mask covers no window element."""
        curve = bh_curve(rows, np)
        element_mask = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        if not element_mask.any():
            return False
        self._bh_curves.append((element_mask, curve))
        self._host_dirty = True
        return True

    def solution_state(self, materials=False) -> dict:
        """Host copies of what lagrange_field, the scalars and the next step read (A, its history, the element fields,
        energies, loss window, terminal values); materials: the permeability and conductivity arrays."""
        state = {'values': self.values.copy(), 'time': self.time, 'n_steps': self.n_steps,
                 'previous': None if self._previous is None else self._previous.copy(),
                 'dt_previous': self._dt_previous, 'rate': self._rate.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'energies': dict(self._energies), 'loss_window': (self._loss_energy.copy(), self._loss_time),
                 'coil_density': self._coil_current_density.copy(),
                 'coils': [(coil.current, coil.voltage, coil.flux_linkage, coil.circuit_current)
                           for coil in self.coils],
                 'conductors': [(conductor.current, conductor.voltage, conductor.circuit_current)
                                for conductor in self.conductors],
                 'lorentz': (self._lorentz.copy(), dict(self._lorentz_totals)),
                 'moving': [region.power for region in self.moving],
                 'hysteresis': None if self._hysteresis is None else self._hysteresis.state}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def restore_solution(self, state) -> None:
        self.values = state['values'].copy()
        self.time, self.n_steps = state['time'], state['n_steps']
        self._previous = None if state['previous'] is None else state['previous'].copy()
        self._dt_previous = state['dt_previous']
        self._rate = state['rate'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        self._energies = dict(state['energies'])
        loss_energy, self._loss_time = state['loss_window']
        self._loss_energy = loss_energy.copy()
        self._coil_current_density = state['coil_density'].copy()
        for coil, values in zip(self.coils, state['coils']):
            coil.current, coil.voltage, coil.flux_linkage, coil.circuit_current = values
        for conductor, values in zip(self.conductors, state['conductors']):
            conductor.current, conductor.voltage, conductor.circuit_current = values
        lorentz, totals = state['lorentz']
        self._lorentz, self._lorentz_totals = lorentz.copy(), dict(totals)
        for region, power in zip(self.moving, state['moving']):
            region.power = power
        if state['hysteresis'] is not None and self._hysteresis is None and self._host_dirty:
            self._build()   # the JA rows exist from the build on
        if (state['hysteresis'] is None) != (self._hysteresis is None):
            raise ValueError(f'{self._label()}: a saved state and this build disagree on hysteresis (a saved state '
                             'of another material set)')
        if self._hysteresis is not None:
            self._hysteresis.restore(state['hysteresis'])
        for name in TRANSIENT_3D_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    # --- external circuit port protocol (core.circuit) ----------------------------
    def circuit_ports(self, host) -> list:
        """[(target, column, voltage_scale, series, offset)] of the circuit-driven coils and conductors in the current
        step (s = c0 / dt), unfolded over the model mirror planes: coil V = m (R I + s load . A - load . history / dt)
        (column load[free], border rows 0; m its mirror_factor); conductor V = voltage_factor s q (column
        1 / current_factor on its border row: the drawn share of the unfolded current)."""
        scale, dt, history = self._step_context
        n_free = self._free.size
        size = n_free + len(self._bordered)
        ports = []
        for coil in self.coils:
            if coil.drive == 'circuit':
                column = np.zeros(size)
                column[:n_free] = coil.load[self._free]
                factor = coil.mirror_factor
                ports.append((coil, column, factor * scale, factor * coil.resistance,
                              -factor * float(coil.load @ history) / dt))
        for position, conductor in enumerate(self._bordered):
            if conductor.drive == 'circuit':
                column = np.zeros(size)
                column[n_free + position] = 1.0 / conductor.current_factor
                ports.append((conductor, column, scale * conductor.voltage_factor * conductor.current_factor, 0.0,
                              0.0))
        return ports

    def circuit_solve(self, rhs) -> np.ndarray:
        """Solution of the current (bordered) step operator for a rhs over the free dofs and border rows."""
        return self._factor.solve(self._matrix, rhs, self._operator_revision)

    # --- build ----------------------------------------------------------------------
    def _refuse_duplicate(self, name) -> None:
        if any(item.name == name for item in (*self.coils, *self.conductors, *self.moving)):
            raise ValueError(f"{self._label()}: duplicate coil / conductor / moving conductor name '{name}'")

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in (*PERMEABILITY_NAMES, *CONDUCTIVITY_NAMES)}

    def _saturation(self, permeability):
        """(curve index per element (n,) int64: -2 linear, -1 the J_s curve, k the k-th bh_curve, HYSTERETIC a
        Jiles-Atherton element; J_s (n,) float64) with the refusals: J_s beside a bh_curve, J_s with differing mu_dc
        axes, ja_ms beside J_s or a bh_curve."""
        n_elements = self.window.size
        polarization = np.zeros(n_elements)
        if SATURATION_ARRAY in self.domain.materials.property_names():
            polarization = np.where(self.window, self._host_material(SATURATION_ARRAY), 0.0)
            if not (np.isfinite(polarization).all() and (polarization >= 0.0).all()):
                raise ValueError(f'{self._label()}: {SATURATION_ARRAY} must be finite and >= 0 in every window '
                                 'element')
        curve_index = np.full(n_elements, -2, dtype=np.int64)
        saturating = (polarization > 0.0) & (permeability.max(axis=1) > 1.0)
        if (saturating & ((permeability[:, 1] != permeability[:, 0])
                          | (permeability[:, 2] != permeability[:, 0]))).any():
            raise ValueError(f'{self._label()}: an element sets {SATURATION_ARRAY} with different mu_dc_xx / mu_dc_yy '
                             '/ mu_dc_zz: the saturating curve is isotropic')
        curve_index[saturating] = -1
        for index, (mask, _curve) in enumerate(self._bh_curves):
            if (mask & (polarization > 0.0)).any():
                refuse_curve_conflicts(self._label(), 'element', curve_and_polarization=True)
            curve_index[mask] = index
        hysteretic = self._hysteretic_mask()
        if (hysteretic & ((polarization > 0.0) | (curve_index >= 0))).any():
            raise ValueError(f'{self._label()}: an element sets ja_ms beside {SATURATION_ARRAY} or a bh_curve: give '
                             'one magnetisation law per material')
        curve_index[hysteretic] = HYSTERETIC
        return curve_index, polarization

    def _hysteretic_mask(self) -> np.ndarray:
        """(n,) bool: window elements with ja_ms > 0 (all False without the optional array)."""
        if 'ja_ms' not in self.domain.materials.property_names():
            return np.zeros(self.window.size, dtype=bool)
        ms = self._host_material('ja_ms')
        if not np.isfinite(ms[self.window]).all():
            raise ValueError(f'{self._label()}: ja_ms must be finite in every window element')
        return self.window & (ms > 0.0)

    def _bind_hysteresis(self, curve_index) -> None:
        """Keep the HysteresisPoints3D of the same hysteretic elements, else build it demagnetised (refused after the
        first step: the state would be lost); ja_c / ja_alpha default to 0 without their arrays, ja_a / ja_k are NaN
        then (JilesAtherton refuses them)."""
        elements = np.flatnonzero(curve_index == HYSTERETIC)
        if self._hysteresis is not None and np.array_equal(self._hysteresis.elements, elements):
            return
        if self.n_steps:
            raise ValueError(f'{self._label()}: the set of Jiles-Atherton elements changed during a run')
        if elements.size == 0:
            self._hysteresis = None
            return
        names = self.domain.materials.property_names()
        defaults = {'ja_c': 0.0, 'ja_alpha': 0.0}
        parameters = [self._host_material(name)[elements] if name in names
                      else np.full(elements.size, defaults.get(name, math.nan)) for name in JA_PARAMETERS]
        # degree 1: the curl is constant per element (one JA row); degree 2: one row per Newton rule point
        points = 1 if self.order == 1 else tetrahedron_rule(2 * self.order).points.shape[0]
        self._hysteresis = HysteresisPoints3D(elements, parameters, points, f'{self._label()} Jiles-Atherton')

    def _gauge_condition(self, mesh, largest_permeability) -> tuple:
        """(condition estimate mu_r,max (order L / h_min)^2 / gauge of the step operator, h_min): the stiffest curl rows
        (nu0 / h^2) against the weakest gauge (gauge nu0 / (mu_r L^2)); its product with eps is the relative round-off of
        each solve, mostly in the gradient part of A, which the Newton residual and B then carry."""
        shortest = math.inf
        pairs = np.array([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])
        for start in range(0, self.elements.size, ASSEMBLY_CHUNK):
            corners = mesh.points[mesh.tets[self.elements[start:start + ASSEMBLY_CHUNK]]]   # (m, 4, 3)
            edges = corners[:, pairs[:, 1], :] - corners[:, pairs[:, 0], :]
            shortest = min(shortest, float(np.sqrt(np.einsum('mec,mec->me', edges, edges).min(initial=math.inf))))
        ratio = self.order * self._diagonal / shortest
        return largest_permeability * ratio * ratio / self.gauge_regularization, shortest

    def _build(self):
        """Operator data on the window elements: linear curl (non-saturating elements), gauge and eddy masses summed
        once into a FixedPatternCsr (one slot-map group per NONLINEAR_CHUNK saturating elements), the face loads per
        unit waveform, coil resistances and the solid conductors' potentials."""
        mesh = self.domain.mesh
        dofs = self.dofs
        permeability = self._permeabilities()
        sigma = self._conductivities()
        curve_index, polarization = self._saturation(permeability)
        winding = np.zeros(self.window.size, dtype=bool)
        for coil in self.coils:
            if (winding & coil.winding).any():
                raise ValueError(f"{self._label()}: coil '{coil.name}' overlaps another coil's winding")
            winding |= coil.winding
        sigma_eddy = np.where(winding[:, None], 0.0, sigma)
        curves = [curve for _, curve in self._bh_curves]
        self._bind_hysteresis(curve_index)
        nonlinear = np.flatnonzero((curve_index >= -1) | (curve_index == HYSTERETIC))
        initial = permeability.max(axis=1)
        for index, curve in enumerate(curves):
            initial[curve_index == index] = 1.0 / (MU0 * curve.initial_reluctivity)
        if self._hysteresis is not None:   # the initial JA permeability 1 + chi_an(0) / (1 - alpha chi_an(0))
            model = self._hysteresis.model
            susceptibility = model.ms[::self._hysteresis.points, 0] / (3.0 * model.a[::self._hysteresis.points, 0])
            initial[self._hysteresis.elements] = 1.0 + susceptibility / np.maximum(
                1.0 - model.alpha[::self._hysteresis.points, 0] * susceptibility, 1e-12)
        alpha = self.gauge_regularization / (MU0 * initial * self._diagonal ** 2)
        self._gauge_conditioning = self._gauge_condition(mesh, float(initial.max(initial=1.0)))
        reluctivity = 1.0 / (MU0 * permeability)
        linear_reluctivity = np.where((curve_index != -2)[:, None], 0.0, reluctivity)
        fixed = self._held_dofs()
        free_mask = np.ones(dofs.n_dofs, dtype=bool)
        free_mask[fixed] = False
        free = np.flatnonzero(free_mask)
        bordered = [conductor for conductor in self.conductors if conductor.drive in ('current', 'circuit')]
        n_rows = 0 if self.circuit is None else self.circuit.n_rows
        self.host_solver.hint_unknowns(free.size + len(bordered) + n_rows)
        if (self.host_solver.back_end not in CUDSS_BACK_ENDS
                and free.size + len(bordered) + n_rows > SPLU_VECTOR_3D_LIMIT_UNKNOWNS):
            raise ValueError(f'{self._label()}: {free.size + len(bordered) + n_rows:,} unknowns exceed the '
                             f'{SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of the host direct solver: coarsen the mesh '
                             'away from the conductors, use linear elements or shrink the domain')
        groups = [dofs.element_dofs[nonlinear[start:start + NONLINEAR_CHUNK]]
                  for start in range(0, nonlinear.size, NONLINEAR_CHUNK)]
        pattern = FixedPatternCsr(dofs.n_dofs, [dofs.element_dofs[self.elements]], slots=False).with_groups(
            groups, free=free_mask)
        curl_data, gauge_data, sigma_data = pattern.zeros(), pattern.zeros(), pattern.zeros()
        for start in range(0, self.elements.size, ASSEMBLY_CHUNK):
            chunk = self.elements[start:start + ASSEMBLY_CHUNK]
            _, curl_blocks, gauge_blocks = nedelec_blocks_3d(dofs, linear_reluctivity, alpha, chunk)
            pattern.add_elements(curl_data, dofs.element_dofs[chunk], curl_blocks)
            pattern.add_elements(gauge_data, dofs.element_dofs[chunk], gauge_blocks)
        conducting = self.elements[sigma_eddy[self.elements].any(axis=1)]
        for start in range(0, conducting.size, ASSEMBLY_CHUNK):
            chunk = conducting[start:start + ASSEMBLY_CHUNK]
            _, _, sigma_blocks = nedelec_blocks_3d(dofs, None, sigma_eddy, chunk)
            pattern.add_elements(sigma_data, dofs.element_dofs[chunk], sigma_blocks)
        self._pattern = pattern
        self._curl_data, self._gauge_data, self._sigma_data = curl_data, gauge_data, sigma_data
        self._sigma_matrix = pattern.full(sigma_data)
        self._gauge_matrix = pattern.full(gauge_data)   # the bookkeeping's gauge work dA . M_alpha A
        self._free, self._free_mask = free, free_mask
        self._nonlinear = nonlinear
        self._nonlinear_curve = curve_index[nonlinear]
        self._linear_elements = curve_index == -2   # (n,) bool: H = nu B (w_mag and the stored energy exact)
        self._hysteretic_position = np.full(self.window.size, -1, dtype=np.int64)   # index in the JA element list
        self._hysteretic_curl_mass = (0.0, 0.0)
        if self._hysteresis is not None:
            self._hysteretic_position[self._hysteresis.elements] = np.arange(self._hysteresis.size)
            self._hysteretic_curl_mass = self._curl_mass(self._hysteresis.elements, free)
        self._nonlinear_mu = permeability[nonlinear, 0]
        self._nonlinear_polarization = polarization[nonlinear]
        self._curves = curves
        self._reluctivity = reluctivity
        self._sigma_eddy = sigma_eddy
        self._bordered = bordered
        for group, boundary in enumerate(self.boundaries):
            rows = np.flatnonzero((self._face_group == group) & (self._face_kind == 2))
            boundary.load = self._field_face_load(rows, boundary.field) if rows.size else None
        for coil in self.coils:
            coil.resistance = self._coil_resistance(coil, sigma)
        self._conductor_of = np.full(self.window.size, -1, dtype=np.int64)
        self._body_of = np.full(self.window.size, -1, dtype=np.int64)   # Lorentz totals: coil k, conductor n + k
        for index, coil in enumerate(self.coils):
            self._body_of[coil.winding] = index
        for index, conductor in enumerate(self.conductors):
            self._body_of[conductor.mask] = len(self.coils) + index
        if self.conductors:
            gradient_matrix = nedelec_gradient_matrix(dofs)
            lagrange = lagrange_dofs_3d(mesh, self.order)
            for index, conductor in enumerate(self.conductors):
                self._bind_conductor(index, conductor, sigma_eddy, winding, gradient_matrix, lagrange)
        self._conductor_gradients = np.array([conductor.gradient for conductor in self.conductors],
                                             dtype=np.float64).reshape(len(self.conductors), dofs.n_dofs)
        self._bind_motion(sigma_eddy, winding, curve_index, initial)
        self._operator_key = None
        self._voltage_responses = None
        self._host_dirty = False
        self._built = True

    def _bind_motion(self, sigma_eddy, winding, curve_index, initial) -> None:
        """Elements, refusals (overlaps, an element without sigma_dc, the Peclet limit, a mirror-plane misfit) and the
        motion term C (motion3d.velocity_blocks, on the post-processing rule) of the moving regions: pattern data
        self._velocity_data and the full self._velocity_matrix (the bookkeeping), None without; the factor turns LU
        with motion (C is nonsymmetric). initial: (n,) the initial relative permeability (the Peclet number's)."""
        self._moving_of = np.full(self.window.size, -1, dtype=np.int64)
        self._velocity_data = self._velocity_matrix = None
        self._factor.symmetric = not self.moving
        if not self.moving:
            return
        mesh = self.domain.mesh
        mirror = getattr(self, 'mirror_faces', {}) or {}   # MirrorTotals (the mirror-plane base), else none
        data = self._pattern.zeros()
        for index, region in enumerate(self.moving):
            elements = np.flatnonzero(region.mask)
            clash = (winding[elements] | (self._conductor_of[elements] >= 0) | (curve_index[elements] == HYSTERETIC)
                     | (self._moving_of[elements] >= 0))
            if clash.any():
                raise ValueError(f"{self._label()}: moving conductor '{region.name}' overlaps a coil winding, a solid "
                                 'conductor, a Jiles-Atherton material (its state would have to move with it) or '
                                 'another moving conductor')
            if not sigma_eddy[elements].any(axis=1).all():
                raise ValueError(f"{self._label()}: moving conductor '{region.name}' has elements without sigma_dc > "
                                 '0: select only the conductor')
            peclet = element_peclet(mesh, elements, region, initial[elements], sigma_eddy[elements])
            region.peclet = float(peclet.max())
            if region.peclet > region.max_peclet:
                raise ValueError(f"{self._label()}: moving conductor '{region.name}': the element Peclet number mu "
                                 f'sigma |v| h / 2 reaches {region.peclet:.3g} > max_peclet {region.max_peclet:g} '
                                 '(the Galerkin motion term has no upwinding and oscillates there): refine the mesh in '
                                 'the region, lower the speed, or raise max_peclet knowingly')
            if mirror:
                refuse_mirror_misfit(region, self._body_touched(region.name) & set(mirror), self._label())
            region.elements = elements
            self._moving_of[elements] = index
            self._body_of[elements] = len(self.coils) + len(self.conductors) + index
            for start in range(0, elements.size, ASSEMBLY_CHUNK):
                chunk = elements[start:start + ASSEMBLY_CHUNK]
                self._pattern.add_elements(data, self.dofs.element_dofs[chunk],
                                           velocity_blocks(self.dofs, sigma_eddy, chunk, region, 2 * self.order))
        self._velocity_data = data
        self._velocity_matrix = self._pattern.full(data)

    # --- operator -------------------------------------------------------------------
    def _bordered_matrix(self, reduced, scale):
        """The reduced operator bordered by one row / column per current- or circuit-driven conductor (unknown q = V /
        s, s = c0 / dt): column s c[free], diagonal s G_c (symmetric)."""
        if not self._bordered:
            return reduced
        import scipy.sparse   # lazy (module rule)
        columns = scipy.sparse.csr_matrix(np.stack([scale * conductor.coupling[self._free]
                                                    for conductor in self._bordered], axis=1))
        diagonal = scipy.sparse.diags([scale * conductor.conductance for conductor in self._bordered])
        return scipy.sparse.bmat([[reduced, columns], [columns.T, diagonal]], format='csr')

    def _constant_operator(self, scale):
        """(data, bordered reduced matrix) of the constant part K_linear + M_alpha + s M_sigma - C (the motion term;
        + border), rebuilt when s = c0 / dt changes."""
        if self._operator_key != scale:
            data = self._curl_data + self._gauge_data + scale * self._sigma_data
            if self._velocity_data is not None:
                data -= self._velocity_data
            self._constant = (data, self._bordered_matrix(self._pattern.reduced(data), scale))
            self._operator_key = scale
            if self._nonlinear.size == 0:
                self._set_matrix(self._constant[1])
        return self._constant

    def _set_matrix(self, matrix) -> None:
        self._matrix = matrix
        self._operator_revision += 1
        self._voltage_responses = None
        if self.circuit is not None:
            self.circuit.operator_changed()

    def _points(self, chunk, part, flux) -> tuple:
        """(H (m, q, 3), tangent D (m, q, 6), energy density w (m, q); 0 on hysteretic elements) at the rule-point flux
        of the nonlinear elements chunk = self._nonlinear[part]: constitutive_points on the single-valued curves, the
        Jiles-Atherton rows (a trial of the current pass) on the hysteretic ones."""
        curve = self._nonlinear_curve[part]
        hysteretic = curve == HYSTERETIC
        if not hysteretic.any():
            return constitutive_points(flux, curve, self._nonlinear_mu[part], self._nonlinear_polarization[part],
                                       self._curves)
        field = np.empty_like(flux)
        tangent = np.empty(flux.shape[:2] + (6,))
        density = np.zeros(flux.shape[:2])
        single = ~hysteretic
        if single.any():
            field[single], tangent[single], density[single] = constitutive_points(
                flux[single], curve[single], self._nonlinear_mu[part][single],
                self._nonlinear_polarization[part][single], self._curves)
        field[hysteretic], tangent[hysteretic] = self._hysteresis.evaluate(
            self._hysteretic_position[chunk[hysteretic]], flux[hysteretic])
        return field, tangent, density

    def _nonlinear_terms(self, values, tangents=False, forces=True, first_pass=False) -> tuple:
        """(internal force int H . curl W_i (n_dofs,) or None, energy int w dV of the single-valued elements, per-group
        tangents D (m, q, 6) or None, largest |B| at the rule points) of the nonlinear elements at A = values; one
        hysteresis pass (its trial is the state the step commits when this is the converged A); first_pass: values is
        the accepted A of the step's start (reversible JA tangents: the direction of B is not known yet)."""
        mesh = self.domain.mesh
        dofs = self.dofs
        degree = 2 * self.order
        force = np.zeros(dofs.n_dofs) if forces else None
        energy = peak = 0.0
        stored = [] if tangents else None
        _, _, reference_curls = rule_basis(self.order, degree)
        flat_curls = np.ascontiguousarray(reference_curls.transpose(0, 2, 1)).reshape(-1, dofs.n_local)   # (3 q, n)
        if self._hysteresis is not None:
            self._hysteresis.begin(first_pass)
        for start in range(0, self._nonlinear.size, NONLINEAR_CHUNK):
            chunk = self._nonlinear[start:start + NONLINEAR_CHUNK]
            part = slice(start, start + chunk.size)
            _, flux, weights = rule_values_3d(dofs, values, chunk, degree)
            field, tangent, density = self._points(chunk, part, flux)
            energy += float(np.einsum('mq,mq->', density, weights))
            peak = max(peak, float(np.sqrt(np.einsum('mqc,mqc->mq', flux, flux).max(initial=0.0))))
            if forces:   # H pulled back to the reference frame (J^T H / det J), then the shared reference curls
                geometry = tetrahedron_geometry(mesh, chunk)
                pulled = np.einsum('mqc,mcd->mqd', field * weights[..., None],
                                   geometry.jacobian / geometry.determinant[:, None, None])
                scatter_add(force, dofs.element_dofs[chunk],
                            np.einsum('mk,kn->mn', pulled.reshape(chunk.size, -1), flat_curls))
            if tangents:
                stored.append(tangent)
        return force, energy, stored, peak

    def _flux_peak(self, values) -> float:
        """Largest |curl values| at the rule points of the saturating elements (the Newton step measure)."""
        degree = 2 * self.order
        peak = 0.0
        for start in range(0, self._nonlinear.size, NONLINEAR_CHUNK):
            _, flux, _ = rule_values_3d(self.dofs, values, self._nonlinear[start:start + NONLINEAR_CHUNK], degree)
            peak = max(peak, float(np.sqrt(np.einsum('mqc,mqc->mq', flux, flux).max(initial=0.0))))
        return peak

    def _curl_mass(self, elements, free) -> tuple:
        """(max, 2-norm) over the free dofs of sum_elements int |curl W_i| dV: x |B| / mu0 the size of the force terms
        int (B / mu0) . curl W_i and int M . curl W_i whose cancellation gives a JA element's internal force."""
        degree = 2 * self.order
        _, _, reference_curls = rule_basis(self.order, degree)
        zeros = np.zeros(self.dofs.n_dofs)
        mass = np.zeros(self.dofs.n_dofs)
        for start in range(0, elements.size, NONLINEAR_CHUNK):
            chunk = elements[start:start + NONLINEAR_CHUNK]
            _, _, weights = rule_values_3d(self.dofs, zeros, chunk, degree)
            curls = piola_curls_3d(reference_curls, tetrahedron_geometry(self.domain.mesh, chunk))
            scatter_add(mass, self.dofs.element_dofs[chunk],
                        np.einsum('mqn,mq->mn', np.sqrt(np.einsum('mqnc,mqnc->mqn', curls, curls)), weights))
        mass = mass[free]
        return float(mass.max(initial=0.0)), float(np.linalg.norm(mass))

    def _tangent_operator(self, constant_data, tangents, scale):
        """Bordered reduced matrix of the constant data plus the saturating elements' tangent blocks."""
        data = constant_data.copy()
        degree = 2 * self.order
        for group, start in enumerate(range(0, self._nonlinear.size, NONLINEAR_CHUNK)):
            chunk = self._nonlinear[start:start + NONLINEAR_CHUNK]
            self._pattern.add(data, group, nedelec_curl_tangent_blocks_3d(self.dofs, tangents[group], chunk, degree))
        return self._bordered_matrix(self._pattern.reduced(data), scale)

    # --- time step ------------------------------------------------------------------
    def _prescribed_load(self, time) -> np.ndarray:
        """(n_dofs,) current-driven coil, applied-field and voltage-driven conductor (-V c) loads at `time`."""
        load = np.zeros(self.dofs.n_dofs)
        for coil in self.coils:
            if coil.drive == 'current':
                load += coil.prescribed(time) * coil.load
        for boundary in self.boundaries:
            if boundary.load is not None:
                load += boundary.factor(time) * boundary.load
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                load -= conductor.prescribed(time) * conductor.coupling
        return load

    def _port_load(self) -> np.ndarray:
        """The unknown-space load of the last solve's port currents (voltage / circuit coils, circuit conductors):
        frozen in the line search."""
        n_free = self._free.size
        load = np.zeros(n_free + len(self._bordered))
        for coil in self.coils:
            if coil.drive != 'current':
                load[:n_free] += float(np.real(coil.circuit_current)) * coil.load[self._free]
        for position, conductor in enumerate(self._bordered):
            if conductor.drive == 'circuit':
                load[n_free + position] += float(np.real(conductor.circuit_current)) / conductor.current_factor
        return load

    def _solve_system(self, rhs, time, dt) -> np.ndarray:
        """Real solution of the current operator for rhs with the circuit closed (core.circuit), or the voltage-driven
        coils' currents I = Z^-1 (V(t) - V_open) on the cached port responses, or plain."""
        if self.circuit is not None:
            return np.real(self.circuit.solve_transient(self, None, rhs, time, dt))
        solution = np.real(self._factor.solve(self._matrix, rhs, self._operator_revision))
        driven = [coil for coil in self.coils if coil.drive == 'voltage']
        if not driven:
            return solution
        scale, _dt, history = self._step_context
        n_free = self._free.size
        if self._voltage_responses is None or self._voltage_responses[0] != self._operator_revision:
            columns = np.zeros((rhs.size, len(driven)))
            for position, coil in enumerate(driven):
                columns[:n_free, position] = coil.load[self._free]
            responses = np.stack([np.real(self._factor.solve(self._matrix, columns[:, position],
                                                             self._operator_revision))
                                  for position in range(len(driven))], axis=1)
            self._voltage_responses = (self._operator_revision, columns, responses)
        _, columns, responses = self._voltage_responses
        impedance = scale * (columns.T @ responses) + np.diag([coil.resistance for coil in driven])
        open_voltage = scale * (columns.T @ solution) - np.array([float(coil.load @ history) / dt for coil in driven])
        currents = np.linalg.solve(impedance, np.array([coil.prescribed(time) for coil in driven]) - open_voltage)
        for coil, current in zip(driven, currents):
            coil.circuit_current = complex(current)
        return solution + responses @ currents

    def _advance(self, time, dt):
        """One step: the linear solve or the Newton loop with an Armijo line search on Phi; commit the circuit,
        publish."""
        if self._host_dirty:
            self._build()
        c0, weight, weight_previous = bdf_coefficients(dt, self._dt_previous if self._previous is not None else None,
                                                       self.time_scheme)
        scale = c0 / dt
        history = weight * self.values
        if weight_previous:
            history = history + weight_previous * self._previous
        self._step_context = (scale, dt, history)
        free = self._free
        n_free = free.size
        load = self._prescribed_load(time) + (self._sigma_matrix @ history) / dt
        border = np.array([(conductor.prescribed(time) if conductor.drive == 'current' else 0.0)
                           + float(conductor.coupling @ history) / dt for conductor in self._bordered])
        rhs = np.concatenate((load[free], border))
        constant_data, constant = self._constant_operator(scale)
        state = np.concatenate((self.values[free], [conductor.voltage / scale for conductor in self._bordered]))
        if self._nonlinear.size == 0:
            state = self._solve_system(rhs, time, dt)
            iterations = 1
        else:
            state, iterations = self._newton(state, rhs, constant_data, constant, scale, time, dt)
        if self.circuit is not None:
            self.circuit.commit()
        old_hysteresis = None
        if self._hysteresis is not None:   # the last Newton pass was at the converged A
            old_hysteresis = self._hysteresis.state
            self._hysteresis.commit()
        self._newton_iterations += iterations
        values = np.zeros(self.dofs.n_dofs)
        values[free] = state[:n_free]
        self._finish_step(values, state[n_free:], history, scale, time, dt, old_hysteresis)

    def _full(self, state) -> np.ndarray:
        values = np.zeros(self.dofs.n_dofs)
        values[self._free] = state[:self._free.size]
        return values

    def _newton(self, state, rhs, constant_data, constant, scale, time, dt) -> tuple:
        """Newton on Phi(x) = W(A) + x^T C x / 2 - (rhs + port loads) . x (C the constant operator): exact tangent,
        Armijo backtracking (halving down to MIN_STEP; with Jiles-Atherton elements the residual-norm search
        _residual_step and the JA sub-increment tangent instead, the reversible one in the first pass; with moving
        conductors also that search: the motion term is nonsymmetric, so Phi does not exist), stop when the relative
        residual max |R| / max(|loads|, |internal force|) (plus the JA round-off floor FIELD_ROUNDING max |B| / mu0 int
        |curl W_i|) and the relative flux change max |curl s d| / max |B| (rule points of the saturating elements) are
        both <= tolerance; RuntimeError otherwise. Never a change of A itself: its gradient part is fixed only by the
        tiny gauge mass, so every solve moves it by ~ cond x eps |A| (1e-3 at gauge 1e-9) without changing B; the
        nonlinearity sees only B on the saturating elements, the rest is linear (the residual)."""
        free = self._free
        n_border = len(self._bordered)
        log = active_log()
        stream = IterationStream(f'{self.name}/newton', self.name, 'solving one time step of the nonlinear B-H '
                                 'laws', 'Newton with a line search on the step energy (hysteresis: on the residual)',
                                 'largest residual / largest load', tolerance=self.tolerance, solve_label='time step')
        port_load = np.zeros_like(rhs)
        change = step_flux = math.inf
        iterations = 0
        while True:
            force, energy, tangents, flux_peak = self._nonlinear_terms(self._full(state), tangents=True,
                                                                       first_pass=iterations == 0)
            if iterations:
                change = step_flux / max(flux_peak, 1e-300)
            internal = np.concatenate((force[free], np.zeros(n_border)))
            loads = rhs + port_load
            residual = internal + constant @ state - loads
            norm_scale = max(float(np.abs(loads).max(initial=0.0)), float(np.abs(internal).max(initial=0.0)), 1e-300)
            largest = float(np.abs(residual).max(initial=0.0))
            relative = largest / norm_scale
            # round-off of the JA fields: where the applied H passes 0 the loads vanish while B stays remanent
            rounding = FIELD_ROUNDING * flux_peak / MU0
            if log is not None:
                log.add(stream, iterations, relative)
            if (iterations and largest <= self.tolerance * norm_scale + rounding * self._hysteretic_curl_mass[0]
                    and change <= self.tolerance):
                return state, iterations
            if iterations >= self.max_iterations:
                rounding = EPSILON * self._gauge_conditioning[0]
                hint = ('' if rounding < GAUGE_ROUNDING_HINT else
                        f'; or raise gauge_regularization: each solve has a relative round-off of ~{rounding:.2g} '
                        f'(eps x the condition ~{self._gauge_conditioning[0]:.2g} the gauge leaves)')
                raise RuntimeError(f'{self._label()}: the Newton loop of the step to t = {time:.6g} s did not converge '
                                   f'in {self.max_iterations} iterations (relative residual {relative:.3g}, flux change '
                                   f'{change:.3g}); use a smaller time_step or raise nonlinear_max_iterations{hint}')
            self._set_matrix(self._tangent_operator(constant_data, tangents, scale))
            solution = self._solve_system(self._matrix @ state - residual - port_load, time, dt)
            port_load = self._port_load()
            loads = rhs + port_load
            direction = solution - state
            constant_state, constant_direction = constant @ state, constant @ direction
            slope = float((internal + constant_state - loads) @ direction)
            start = energy + 0.5 * float(state @ constant_state) - float(loads @ state)
            slack = ENERGY_ROUNDING * (abs(start) + abs(float(loads @ state)) + abs(slope))
            step = 1.0
            if self._hysteresis is not None or self._velocity_data is not None:   # no step energy Phi
                step = self._residual_step(state, direction, constant, loads, internal + constant_state - loads,
                                           ENERGY_ROUNDING * (float(np.linalg.norm(loads))
                                                              + float(np.linalg.norm(internal)))
                                           + rounding * self._hysteretic_curl_mass[1], iterations, time)
            elif slope < 0.0:
                while True:
                    trial = state + step * direction
                    _, trial_energy, _, _ = self._nonlinear_terms(self._full(trial), forces=False)
                    trial_phi = (trial_energy + 0.5 * float(state @ constant_state)
                                 + step * float(direction @ constant_state)
                                 + 0.5 * step * step * float(direction @ constant_direction) - float(loads @ trial))
                    if trial_phi <= start + ARMIJO_FRACTION * step * slope + slack or step <= MIN_STEP:
                        break
                    step *= 0.5
                if trial_phi > start + slack:
                    raise RuntimeError(f'{self._label()}: the line search of Newton step {iterations + 1} (t = '
                                       f'{time:.6g} s) found no energy decrease down to step {MIN_STEP:g}')
            state = state + step * direction
            step_flux = step * self._flux_peak(self._full(direction))
            iterations += 1

    def _residual_step(self, state, direction, constant, loads, residual, floor, iteration, time) -> float:
        """Step length of a hysteretic Newton update: halve from 1 until ||R(x + t d)|| <= (1 - RESIDUAL_DECREASE t)
        ||R(x)|| + floor (R the step residual at the frozen loads, floor the rounding level), down to MIN_STEP;
        RuntimeError when even that does not decrease the residual. The trapezoid JA energy is consistent with H(B)
        only to the sub-increment size, so the Armijo search on Phi would stall: the residual norm is the merit."""
        free = self._free
        border = np.zeros(len(self._bordered))
        start = float(np.linalg.norm(residual))
        step = 1.0
        while True:
            trial_state = state + step * direction
            force, _, _, _ = self._nonlinear_terms(self._full(trial_state))
            trial = float(np.linalg.norm(np.concatenate((force[free], border)) + constant @ trial_state - loads))
            if trial <= (1.0 - RESIDUAL_DECREASE * step) * start + floor or step <= MIN_STEP:
                break
            step *= 0.5
        if trial > start + floor:
            raise RuntimeError(f'{self._label()}: the residual line search of Newton step {iteration + 1} (t = '
                               f'{time:.6g} s) found no residual decrease down to step {MIN_STEP:g} (residual norm '
                               f'{start:.3g} -> {trial:.3g}, loads {float(np.linalg.norm(loads)):.3g}, round-off floor '
                               f'{floor:.3g}); use a smaller time_step')
        return step

    def _finish_step(self, values, border, history, scale, time, dt, old_hysteresis=None):
        """Terminal values, element fields, energies, the bookkeeping and the loss window of an accepted step
        (old_hysteresis: the JA state before it); the BDF history moves on."""
        rate = scale * values - history / dt
        change = values - self.values
        bordered = {id(conductor): position for position, conductor in enumerate(self._bordered)}
        for conductor in self.conductors:
            if conductor.drive == 'voltage':
                conductor.voltage = conductor.prescribed(time)
            else:
                conductor.voltage = scale * float(border[bordered[id(conductor)]])
            conductor.current = float(conductor.coupling @ rate) + conductor.voltage * conductor.conductance
        for coil in self.coils:
            coil.current = coil.prescribed(time) if coil.drive == 'current' else float(np.real(coil.circuit_current))
            coil.flux_linkage = float(coil.load @ values)
            coil.voltage = coil.resistance * coil.current + float(coil.load @ rate)
        self._previous, self._dt_previous = self.values, dt
        self.values, self._rate = values, rate
        self.time = time
        self.n_steps += 1
        right_work, hysteresis_work = self._publish(dt, old_hysteresis)
        self._bookkeeping(change, rate, time, dt, right_work, hysteresis_work)

    def _bookkeeping(self, change, rate, time, dt, right_work, hysteresis_work) -> None:
        """Energy bookkeeping of the step just published. Dotting the step equation with dA = A_n+1 - A_n: input =
        sum_coils I dlambda + sum_faces f(t) load . dA + sum_conductors V I dt equals the right-point work int H_n+1 .
        dB dV (right_work) + dA . M_alpha A_n+1 + eddy_loss dt + (dA - dt rate) . (M_sigma rate + sum V c) (the BDF2
        remainder; 0 for backward Euler). Split: the stored energy change (energy, exact on the single-valued
        elements), hysteresis_energy (the trapezoid int (H_n + H_n+1) / 2 . dB on the hysteretic elements), eddy_energy
        and numerical_dissipation (the rest: (1/2) dH . dB of the right-point rule, the gauge and BDF2 terms), so
        energy_balance_error closes to the Newton residual. Moving conductors add -C A_n+1 to the dissipative row
        (dt rate . (M_sigma rate - C A_n+1) = dt (ohmic loss + int v . (J x B) dV) on the rule points: their eddy and
        mechanical_energy shares) and C's share of the BDF2 remainder."""
        supplied = 0.0
        for coil in self.coils:
            supplied += coil.current * float(coil.load @ change)
        for boundary in self.boundaries:
            if boundary.load is not None:
                supplied += boundary.factor(time) * float(boundary.load @ change)
        coupled = self._sigma_matrix @ rate
        if self._velocity_matrix is not None:
            coupled = coupled - self._velocity_matrix @ self.values
        for conductor in self.conductors:
            supplied += dt * conductor.voltage * conductor.current
            coupled = coupled + conductor.voltage * conductor.coupling
        remainder = float((change - dt * rate) @ coupled) + float(change @ (self._gauge_matrix @ self.values))
        energies = self._energies
        stored_change = energies['energy'] - self._stored_before
        energies['input_energy'] += supplied
        energies['hysteresis_energy'] += hysteresis_work
        energies['numerical_dissipation'] += right_work - stored_change - hysteresis_work + remainder

    def _publish(self, dt, old_hysteresis=None) -> tuple:
        """Element means of B, H, J (coils + sigma E), q_eddy, w_mag (single-valued materials), w_hyst (cumulative,
        hysteretic elements) and the Lorentz density J x B (rule-point products); energy (single-valued materials),
        eddy_loss and eddy_energy; the moving regions' mechanical power int v . (J x B) dV (and mechanical_power /
        _energy); the loss window (ohmic + hysteretic work); float32 state copies. Returns the step's
        (right-point work int H_n+1 . (B_n+1 - B_n) dV, hysteretic trapezoid work) for _bookkeeping (old_hysteresis:
        the JA state before the step)."""
        count = self.window.size
        values = {name: np.zeros(count) for name in TRANSIENT_3D_FIELD_NAMES}
        values['w_hyst'] = self._element_values['w_hyst'].copy()
        lorentz = np.zeros((count, 3))
        bodies = [item.name for item in (*self.coils, *self.conductors, *self.moving)]
        powers = np.zeros(len(self.moving))   # int v . (J x B) dV per moving region
        body_force, body_moment = np.zeros((len(bodies), 3)), np.zeros((len(bodies), 3))
        window_force, window_moment = np.zeros(3), np.zeros(3)
        mesh = self.domain.mesh
        rule, reference_vectors, reference_curls = rule_basis(self.order, 2 * self.order)
        step_fields, step_integrals = step_kernels(self._numpy_points)
        self._numpy_points += self.elements.size * rule.weights.size
        coil_density = self._coil_density()
        self._coil_current_density = coil_density
        voltages = np.array([conductor.voltage for conductor in self.conductors], dtype=np.float64)
        energy = eddy = right_work = hysteresis_work = 0.0
        self._stored_before = self._energies['energy']
        hysteresis = self._hysteresis
        work_density = np.zeros(count)   # hysteretic trapezoid work density [J/m^3] of this step
        for start in range(0, self.elements.size, POST_CHUNK):
            chunk = self.elements[start:start + POST_CHUNK]
            point_shape = (chunk.size, rule.weights.size)
            # B, its change over the step, H = nu B (the nonlinear rows replaced below), E, the rule points
            flux, change, field, electric, positions = (np.empty(point_shape + (3,)) for _ in range(5))
            density, weights = np.empty(point_shape), np.empty(point_shape)
            step_fields(mesh.points, mesh.tets[chunk], self.dofs.element_dofs[chunk], rule.points, rule.weights,
                        reference_vectors, reference_curls, self.values, self._previous, self._rate,
                        self._conductor_of[chunk], voltages, self._conductor_gradients, self._reluctivity[chunk], flux,
                        change, field, density, electric, positions, weights)
            nonlinear = np.flatnonzero(~self._linear_elements[chunk])
            hysteretic_rows = self._hysteretic_position[chunk[nonlinear]] >= 0
            single = nonlinear[~hysteretic_rows]
            if single.size:
                part = np.searchsorted(self._nonlinear, chunk[single])
                field[single], _, density[single] = constitutive_points(
                    flux[single], self._nonlinear_curve[part], self._nonlinear_mu[part],
                    self._nonlinear_polarization[part], self._curves)
            rows = nonlinear[hysteretic_rows]
            if rows.size:
                slots = self._hysteretic_position[chunk[rows]]
                new_B, new_H = hysteresis.accepted(hysteresis.state, slots)
                old_B, old_H = hysteresis.accepted(old_hysteresis, slots)
                shape = (rows.size, flux.shape[1])
                field[rows] = np.broadcast_to(new_H, shape + (3,))
                density[rows] = 0.0
                trapezoid = np.broadcast_to(0.5 * np.einsum('mpc,mpc->mp', new_H + old_H, new_B - old_B), shape)
                element_work = np.einsum('mq,mq->m', trapezoid, weights[rows])
                work_density[chunk[rows]] = element_work / weights[rows].sum(axis=1)
                hysteresis_work += float(element_work.sum())
            sigma = self._sigma_eddy[chunk]
            if self.moving:   # v x B drives J there too, and v . (J x B) is the mechanical power (no coil in a region)
                moving = self._moving_of[chunk]
                for index in np.unique(moving[moving >= 0]):
                    rows = moving == index
                    velocity = self.moving[index].velocity_at(positions[rows])
                    electric[rows] += np.cross(velocity, flux[rows])
                    powers[index] += float(np.einsum('mqc,mqc,mq->', velocity, np.cross(
                        sigma[rows][:, None, :] * electric[rows], flux[rows]), weights[rows]))
            integrals = np.empty((chunk.size, N_INTEGRALS))
            step_integrals(flux, change, field, density, electric, positions, weights, sigma, coil_density[chunk],
                           integrals)
            volume = integrals[:, VOLUME]
            mean_flux, mean_current = integrals[:, FLUX] / volume[:, None], integrals[:, CURRENT] / volume[:, None]
            element_force, element_moment = integrals[:, FORCE], integrals[:, MOMENT]
            right_work += float(integrals[:, RIGHT_WORK].sum())
            lorentz[chunk] = element_force / volume[:, None]
            owners = self._body_of[chunk]
            kept = owners >= 0
            if kept.any():
                np.add.at(body_force, owners[kept], element_force[kept])
                np.add.at(body_moment, owners[kept], element_moment[kept])
            window_force += element_force.sum(axis=0)
            window_moment += element_moment.sum(axis=0)
            for axis, name in enumerate(AXES):
                values[f'B_{name}'][chunk] = mean_flux[:, axis]
                values[f'J_{name}'][chunk] = mean_current[:, axis]
            values['B_abs'][chunk] = np.sqrt(np.einsum('mc,mc->m', mean_flux, mean_flux))
            values['J_abs'][chunk] = np.sqrt(np.einsum('mc,mc->m', mean_current, mean_current))
            values['H_abs'][chunk] = integrals[:, FIELD_MAGNITUDE] / volume
            element_energy, element_loss = integrals[:, ENERGY], integrals[:, LOSS]
            values['w_mag'][chunk] = element_energy / volume
            values['q_eddy'][chunk] = element_loss / volume
            energy += float(element_energy.sum())
            eddy += float(element_loss.sum())
        values['w_hyst'] += work_density
        self._element_values = values
        self._lorentz = lorentz
        self._lorentz_totals = {name: (body_force[index], body_moment[index]) for index, name in enumerate(bodies)}
        self._lorentz_totals['lorentz'] = (window_force, window_moment)
        self._energies['energy'] = energy
        self._energies['eddy_loss'] = eddy
        self._energies['eddy_energy'] += eddy * dt
        for region, power in zip(self.moving, powers):
            region.power = float(power)
        self._energies['mechanical_power'] = float(powers.sum())
        self._energies['mechanical_energy'] += float(powers.sum()) * dt
        self._loss_energy += dt * values['q_eddy'] + work_density
        self._loss_time += dt
        xp = self.xp
        for name in TRANSIENT_3D_FIELD_NAMES:
            self._state[name][...] = xp.asarray(values[name], dtype=DTYPE)
        return right_work, hysteresis_work

    def _record_probes(self, time) -> None:
        """B components / |B| or |J| (coil density + sigma E, E with v x B on a moving conductor) at the probe points,
        one sample per call."""
        for probe, element, reference in self.probes:
            component = probe.field_component
            if component == 'J_abs':
                rate, _ = evaluate_nedelec_3d(self.dofs, self._rate, np.array([element]), reference[None, :])
                electric = -rate[0]
                owner = self._conductor_of[element] if self._built else -1
                if owner >= 0:
                    conductor = self.conductors[owner]
                    gradient, _ = evaluate_nedelec_3d(self.dofs, conductor.gradient, np.array([element]),
                                                      reference[None, :])
                    electric = electric - conductor.voltage * gradient[0]
                moving = self._moving_of[element] if self._built else -1
                if moving >= 0:
                    _, flux = evaluate_nedelec_3d(self.dofs, self.values, np.array([element]), reference[None, :])
                    point = rule_positions(self.domain.mesh, [element], reference[None, :])[0, 0]
                    electric = electric + np.cross(self.moving[moving].velocity_at(point), flux[0])
                current = self._coil_current_density[element] + self._sigma_eddy[element] * electric \
                    if self._built else self._coil_current_density[element]
                value = float(np.sqrt(np.sum(current ** 2)))
            else:
                _, flux = evaluate_nedelec_3d(self.dofs, self.values, np.array([element]), reference[None, :])
                value = (float(np.sqrt(np.sum(flux[0] ** 2))) if component == 'B_abs'
                         else float(flux[0][AXES.index(component[-1])]))
            probe.record_value(np.float32(value), time, True)
