"""Straight in-plane beam on a 1D model (type beam, definition_beam.py): axial u_x and transverse u_y deflection with the
section rotation theta (counterclockwise, = du_y/dx for Euler-Bernoulli) on the cells of the line, two-node elements
with (u_x, u_y, theta) per node; Euler-Bernoulli (Hermite cubic) or Timoshenko (the interdependent interpolation
element, phi = 12 E I / (kappa G A h^2)), both exact for end and nodal loads and uniform loads per cell. Stationary,
eigenfrequency (consistent mass), linear_buckling (geometric stiffness of the static axial force; loads that stay
constant: buckling_loads.py), time_dependent (quasi_static, Newmark, generalised-alpha with Rayleigh damping) and
frequency_response (line_dynamics.py) studies. Host numpy / scipy banded solves."""
# Units: the section (area A, second moment I) is the whole cross-section, so forces are N, moments N m, loads per
# length N/m. Internal forces at a section x (on the part left of the cut, from the right part): N tension positive,
# M = E I dtheta/dx (sagging positive with u_y up), V = dM/dx; from the element's left end force s_L = K_e u_e - f_e
# (f_e its distributed-load vector): N = -s_x - q_x xi h, V = s_y + q_y xi h, M = -s_m + xi h s_y + q_y (xi h)^2 / 2,
# exact for uniform loads. Fields at the cell centres and probes at any x add the fixed-fixed element bubbles of the
# uniform cell load (w: q h^4 xi^2 (1 - xi)^2 / (24 E I) + Timoshenko q h^2 xi (1 - xi) / (2 kappa G A); theta: q h^3
# xi (1 - xi) (1 - 2 xi) / (12 E I); u_x: q_x h^2 xi (1 - xi) / (2 E A)), so they are exact between nodes too. A
# temperature change (line_thermal.py) adds end vectors only, so N and M come out without the free thermal strain.
# Timoshenko mass and geometric stiffness use the Hermite (Euler-Bernoulli) forms, plus the rotary inertia rho I: exact
# as h -> 0 up to the rotary-inertia x shear coupling (O(phi (r / L)^2)); the buckling load of a Timoshenko column is
# the Engesser-type P_E / (1 + P_E / (kappa G A)) only to that order. Supports hold dofs at the ends only (no interior
# supports), at zero or at prescribed values (line_settlement.py, static states); buckling and
# eigenfrequency need a body held against rigid motion (no free-free modes).
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, TENSOR_MESH
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo, PhysicsRenderer
from ...core.run_log import modes_text
from ...core.solver_base import ONE_LONG_STEP, PhysicsSolver, quasi_static_step
from ...model.schema import FREQUENCY_RESPONSE_STUDY
from ...solvers.block_krylov import self_adjoint_pairs
from .buckling import MU_FLOOR, BucklingMode, BucklingSolve
from .buckling_loads import SplitLoads, require_stable, split_pencil
from .final_temperature import FinalTemperature
from .line_dynamics import DRIVING, EVERY, PRESTRESS_SOURCES, LineFrequencyResponse, prestressed_stiffness, takes
from .line_settlement import settled_displacement, static_only
from .line_thermal import EXPANSION_ARRAYS, TEMPERATURE_SLOT, LineTemperature, material_cells
from .materials import LOSS_ARRAYS
from .plate_shell_dynamics import check_structure_poisson, checked_rayleigh, equilibrated_superlu
from .reaction_history import record_reactions

THEORIES = ('euler_bernoulli', 'timoshenko')
TIME_INTEGRATIONS = ('quasi_static', 'newmark', 'generalized_alpha')
COMPONENTS = 3                      # u_x, u_y, theta per node
ENDS = ('x_lo', 'x_hi')
SUPPORT_HOLDS = {'fixed': (0, 1, 2), 'pinned': (0, 1), 'roller': (1,)}
DENSE_BUCKLING_DOFS = 600           # dense generalized eigh up to this many free dofs, ARPACK above
REACTION_COLUMNS = ('feature', 'F_x', 'F_y', 'M_z')
END_COLUMNS = ('feature', 'u_x', 'u_y', 'rotation')

FIELD_INFOS = {info.name: info for info in (
    FieldInfo('u_y', 'Deflection u_y', unit='m', signed=True, cmap='RdBu_r', primary=True),
    FieldInfo('u_x', 'Axial displacement u_x', unit='m', signed=True, cmap='RdBu_r'),
    FieldInfo('rotation', 'Section rotation', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('bending_moment', 'Bending moment M', unit='N*m', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_force', 'Shear force V = dM/dx', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('axial_force', 'Axial force N (tension > 0)', unit='N', signed=True, cmap='RdBu_r'),
    # frequency_response: Im of the complex displacement (the fields above hold real parts, phase 0)
    FieldInfo('u_x_im', 'Axial displacement u_x, imaginary part', unit='m', signed=True, cmap='RdBu_r',
              requires_study=FREQUENCY_RESPONSE_STUDY),
    FieldInfo('u_y_im', 'Deflection u_y, imaginary part', unit='m', signed=True, cmap='RdBu_r',
              requires_study=FREQUENCY_RESPONSE_STUDY),
)}
PROBE_COMPONENTS = tuple(name for name, info in FIELD_INFOS.items() if not info.requires_study)


@dataclass(frozen=True, eq=False)
class BeamResonance:
    """One undamped mode: frequency [Hz], angular frequency [rad/s] and the shape over every dof (peak node |(u_x,
    u_y)| of 1 m, its largest component positive)."""
    frequency: float
    omega: float
    displacement: np.ndarray
    q_factor = None   # undamped: the solve knows no Q (solver_hooks.EigenfrequencySolver)

    def text(self) -> str:
        return f'f = {self.frequency:.6g} Hz'


@dataclass(frozen=True, eq=False)
class BeamEigenSolve:
    """Modes nearest the target first and the solve info (n_requested, n_free, target_frequency, warnings)."""
    resonances: list
    info: dict

    def summary(self) -> str:
        info = self.info
        return (f"{len(self.resonances)} of {info['n_requested']} beam modes nearest {info['target_frequency']:.6g} Hz"
                + modes_text(self.resonances))

    def solver_summary(self) -> str:
        return f"{self.info['n_free']:,} free dofs ({self.info['eigen_seconds']:.3g} s)"


@dataclass(frozen=True, eq=False)
class BeamSupport:
    """A support feature: its name, the held dofs (flat indices) and per held component the prescribed value(t) or None
    (0), repeated for every end (values[k] belongs to dofs[k])."""
    name: str
    dofs: np.ndarray
    values: tuple = ()


@dataclass(frozen=True, eq=False)
class BeamEnd:
    """An end_load feature: its name and the end node."""
    name: str
    node: int


def _translation_normalised(vector) -> np.ndarray:
    """vector / s, s the peak node |(u_x, u_y)| signed so that the largest translation there is positive."""
    nodes = vector.reshape(-1, COMPONENTS)[:, :2]
    magnitude = np.hypot(nodes[:, 0], nodes[:, 1])
    peak = int(np.argmax(magnitude))
    if not magnitude[peak] > 0.0:
        raise ValueError('beam mode: no translation (a pure-rotation vector)')
    value = nodes[peak, int(np.argmax(np.abs(nodes[peak])))]
    return vector / (magnitude[peak] * math.copysign(1.0, value))


def _constant(value):
    value = float(value)
    return lambda t: value


def _callable(value):
    return value if callable(value) else _constant(value)


class BeamPhysics(SplitLoads, LineFrequencyResponse, FinalTemperature, PhysicsSolver):
    """Beam on the window cells of a padding-free 1D tensor Domain (module header). Section constants are physics
    settings; youngs_modulus, poisson_ratio (Timoshenko: G = E / (2 (1 + nu))) and rho are per-cell material
    properties."""

    coordinate_grids = ('cartesian',)
    long_step = ONE_LONG_STEP
    variable_time_step = True

    def __init__(self, domain, theory='euler_bernoulli', area=1e-4, second_moment=1e-8, shear_correction=5.0 / 6.0,
                 stepping=False, time_integration='newmark', time_step=1e-3, rho_infinity=0.8, rayleigh_alpha=0.0,
                 rayleigh_beta=0.0, target_frequency=0.0, prestressed_modes=False):
        if theory not in THEORIES:
            raise ValueError(f"beam: theory must be one of {', '.join(THEORIES)}, got {theory!r}")
        if time_integration not in TIME_INTEGRATIONS:
            raise ValueError(f"beam: time_integration must be one of {', '.join(TIME_INTEGRATIONS)}, got "
                             f'{time_integration!r}')
        for label, value in (('area', area), ('second_moment', second_moment), ('shear_correction', shear_correction),
                             ('time_step', time_step)):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f'beam: {label} must be finite and > 0, got {value!r}')
        if not (math.isfinite(float(target_frequency)) and float(target_frequency) >= 0.0):
            raise ValueError(f'beam: target_frequency must be finite and >= 0, got {target_frequency!r}')
        if not 0.0 <= float(rho_infinity) <= 1.0:
            raise ValueError(f'beam: rho_infinity must lie in [0, 1], got {rho_infinity!r}')
        from .nonlinear_solid import time_parameters
        self.theory = theory
        self.area, self.second_moment = float(area), float(second_moment)
        self.shear_correction = float(shear_correction)
        self.stepping = bool(stepping)
        self.time_integration = time_integration
        self.dynamic = self.stepping and time_integration != 'quasi_static'
        self.time_step = float(time_step)
        self.rayleigh = checked_rayleigh(domain, 'beam', rayleigh_alpha, rayleigh_beta)
        self.target_frequency = float(target_frequency)
        self.prestressed_modes = bool(prestressed_modes)
        self._alpha_m, self._alpha_f, self._gamma, self._beta = time_parameters(time_integration, rho_infinity)
        self.material_schema = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0}
        self.prepare(domain)   # features add supports / loads right after create, before finalize

    def _label(self):
        return f"beam '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the material arrays and the line (clears supports, loads and probes)."""
        coordinates = getattr(domain, 'coordinates', None)
        if domain.grid_kind != TENSOR_MESH or not getattr(coordinates, 'line', False):
            raise ValueError(f'{self._label()}: needs a 1D model (DomainSpec size_y null)')
        self.domain = domain
        self.constant_loads = None   # buckling_loads: rebuilt by the features
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        window_x, window_y = domain.physical_window()
        self._window = (window_x, window_y)
        self.edges = np.asarray(domain.cell_edges()[0], dtype=np.float64)[window_x.start:window_x.stop + 1]
        self.lengths = np.diff(self.edges)
        if self.lengths.size < 1 or np.any(self.lengths <= 0.0):
            raise ValueError(f'{self._label()}: the line needs cells of positive length')
        self.n_cells = int(self.lengths.size)
        self.n_dofs = COMPONENTS * (self.n_cells + 1)
        self.element_dofs = (COMPONENTS * np.arange(self.n_cells)[:, None] + np.arange(2 * COMPONENTS)[None, :])
        self.held = np.zeros(self.n_dofs, dtype=bool)
        self.supports = []
        # loads, each with `constant` last: no drive of a frequency response but part of its static state
        self._end_loads = []    # (unit load vector (n_dofs,), value(t), constant) of end loads
        self._point_loads = []  # (x [m], F_x(t), F_y(t), M_z(t), constant)
        self._loads = []        # end and point loads as (unit vector, value(t)), built by _assemble
        self._distributed = []  # (q_x per cell, q_y per cell, factor(t), constant) [N/m]
        self.temperature = LineTemperature()
        self.probes = []        # (FieldProbe, x [m])
        self.eigen_solve = None
        self.selected_resonance = None
        self.buckling_solve = None
        self.selected_buckling_mode = None
        self.time = 0.0
        self.n_static_solves = self.n_time_steps = self.n_eigen_solves = self.n_buckling_solves = 0
        self._solved = False
        self._dirty = True
        self._u = np.zeros(self.n_dofs)
        self._v = np.zeros(self.n_dofs)
        self._a = None
        self._reaction = np.zeros(self.n_dofs)
        self._clear_response()
        self._show(self._u, 0.0, None)

    def finalize(self) -> None:
        self._assemble()

    def materials_changed(self, names) -> None:
        if set(names) & {*self.material_schema, *EXPANSION_ARRAYS}:
            self._dirty = True

    def inject_source(self, name, array) -> None:
        """temperature_rise [K], a full-grid array (the window is read): added to the thermal_load features from the
        next solve or time step on (the stiffness stays)."""
        if name != TEMPERATURE_SLOT:
            raise KeyError(f"{self._label()} has no source '{name}'")
        self.temperature.inject(self._label(), np.asarray(to_host(array))[self._window])

    def dt_limit(self) -> float:
        return self.time_step if self.stepping else math.inf

    def state(self) -> dict:
        return {}

    def solve_start(self, t) -> None:
        """quasi_static: the static solve of the loads at t."""
        if self.stepping and not self.dynamic:
            if self._dirty:
                self._assemble()
            self._static_solve(float(t))
            self._solved = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary (dt None / inf or not stepping): the static solve of the loads at t; time_dependent: one step to
        t + dt (quasi_static: the static solve at t + dt), probes sampled at the end."""
        t = 0.0 if t is None else float(t)
        finite = dt is not None and math.isfinite(dt)
        if not finite or not self.stepping:
            quasi_static_step(t, dt, self._dirty or self.temperature.changed or not self._solved,
                              lambda: self._static_solve(t), self._record_probes)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a time step needs dt > 0, got {dt}')
        if self._dirty:
            self._assemble()
        end = t + float(dt)
        if self.dynamic:
            self._dynamic_step(t, end)
        else:
            self._static_solve(end)
        self.time = end
        self.n_time_steps += 1
        self._solved = True
        self._record_probes(end, False)

    def renderer(self):
        return BeamRenderer(self)

    def work_counters(self) -> dict:
        return {'static_solves': self.n_static_solves, 'time_steps': self.n_time_steps,
                'eigen_solves': self.n_eigen_solves, 'buckling_solves': self.n_buckling_solves,
                'frequency_solves': self.n_frequency_solves}

    def solution_state(self, materials=False) -> dict:
        if not self._solved:
            return {}
        return {'shown': self._shown_u.copy(), 'factor': self._shown_factor,
                'loads': tuple(load.copy() for load in self._shown_loads), 'u': self._u.copy(), 'v': self._v.copy(),
                'reaction': self._reaction.copy(), 'time': self.time, 'frequency': self._shown_frequency,
                'imaginary': None if self._shown_imaginary is None else self._shown_imaginary.copy()}

    def restore_solution(self, state) -> None:
        if not state:
            return
        self._u, self._v, self._reaction = state['u'].copy(), state['v'].copy(), state['reaction'].copy()
        self.time = state['time']
        self._show(state['shown'], state['time'], state['factor'], state['loads'], state['imaginary'],
                   state['frequency'])

    # --- features --------------------------------------------------------------

    def end_node(self, face) -> int:
        if face not in ENDS:
            raise ValueError(f"{self._label()}: supports and end loads act on the ends x_lo / x_hi, got {face!r}")
        return 0 if face == 'x_lo' else self.n_cells

    def add_support(self, name, faces, kind, values=()) -> BeamSupport:
        """Hold the SUPPORT_HOLDS[kind] components at the end nodes of `faces`, at the prescribed values (per component
        a callable of t or None; default zero)."""
        if kind not in SUPPORT_HOLDS:
            raise ValueError(f"{self._label()}: support kind must be one of {', '.join(SUPPORT_HOLDS)}, got {kind!r}")
        if not faces:
            raise ValueError(f"{self._label()}: support '{name}' selects no end (x_lo / x_hi)")
        dofs = np.array([COMPONENTS * self.end_node(face) + component for face in faces
                         for component in SUPPORT_HOLDS[kind]], dtype=np.int64)
        values = tuple(values) or (None,) * len(SUPPORT_HOLDS[kind])
        static_only(self._label(), name, values, self.dynamic)
        self.held[dofs] = True
        support = BeamSupport(name, dofs, values * len(faces))
        self.supports.append(support)
        self._dirty = True
        return support

    def add_end_load(self, name, face, force_x, force_y, moment, constant=False) -> BeamEnd:
        """Force (F_x, F_y) [N] and moment M_z [N m] (callables of t or numbers) at an end node."""
        node = self.end_node(face)
        for component, value in enumerate((force_x, force_y, moment)):
            unit = np.zeros(self.n_dofs)
            unit[COMPONENTS * node + component] = 1.0
            self._end_loads.append((unit, _callable(value), bool(constant)))
        self._dirty = True
        return BeamEnd(name, node)

    def add_point_load(self, x, force_x, force_y, moment, constant=False) -> None:
        """Force and moment at x [m] on the line: the element's consistent nodal loads (exact shape functions, built
        at assembly: they depend on the Timoshenko phi of the element)."""
        self._locate(x)
        self._point_loads.append((float(x), *(_callable(value) for value in (force_x, force_y, moment)),
                                  bool(constant)))
        self._dirty = True

    def _point_load_units(self) -> list:
        """(unit vector, value(t), constant) of every point load's force x, force y and moment."""
        units = []
        for x, force_x, force_y, moment, constant in self._point_loads:
            element, xi = self._locate(x)
            _, values_w, values_theta = self._shape(element, xi)
            dofs = self.element_dofs[element]
            axial = np.zeros(self.n_dofs)
            axial[dofs[[0, 3]]] = (1.0 - xi, xi)
            bending = dofs[[1, 2, 4, 5]]
            transverse = np.zeros(self.n_dofs)
            transverse[bending] = values_w
            rotation = np.zeros(self.n_dofs)
            rotation[bending] = values_theta
            units.extend((unit, value, constant) for unit, value in (
                (axial, force_x), (transverse, force_y), (rotation, moment)))
        return units

    def add_distributed_load(self, mask, q_x, q_y, factor, constant=False) -> None:
        """Load per length (q_x, q_y) [N/m] per window cell (full-grid arrays or numbers) on the masked cells, times
        factor(t) (callable or number)."""
        cells = np.asarray(to_host(mask), dtype=bool)[self._window].reshape(-1)
        q_x, q_y = (self._cell_values(value, cells, 'load') for value in (q_x, q_y))
        self._distributed.append((q_x, q_y, _callable(factor), bool(constant)))
        self._dirty = True

    def add_thermal_load(self, mask, change, gradient, factor) -> None:
        """Temperature change [K] at the centroid and its gradient dT/dy [K/m] through the depth per window cell
        (full-grid arrays or numbers) on the masked cells, times factor(t) (callable or number)."""
        cells = np.asarray(to_host(mask), dtype=bool)[self._window].reshape(-1)
        change, gradient = (self._cell_values(value, cells, 'temperature') for value in (change, gradient))
        self.temperature.terms.append((change, gradient, np.zeros(self.n_cells), _callable(factor)))
        self._dirty = True

    def _cell_values(self, value, cells, what) -> np.ndarray:
        """Float64 (n_cells,) of a full-grid array or number, 0 off the bool window cells."""
        array = np.asarray(to_host(value), dtype=np.float64)
        array = array[self._window].reshape(-1) if array.ndim else np.full(self.n_cells, float(array))
        if not np.all(np.isfinite(array[cells])):
            raise ValueError(f'{self._label()}: a distributed {what} is not finite on a selected cell')
        return np.where(cells, array, 0.0)

    def add_probe(self, x, component) -> FieldProbe:
        if component not in PROBE_COMPONENTS:
            raise ValueError(f"beam probe component {component!r} is not one of {', '.join(PROBE_COMPONENTS)}")
        element, _ = self._locate(x)
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, float(x)))
        return probe

    def reaction(self, support) -> list:
        """[F_x, F_y, M_z] the support exerts on the beam at the end of the last solve (N, N m; dynamics: inertia and
        damping included)."""
        if not self._solved:
            raise ValueError(f"support '{support.name}': not solved yet")
        return [float(value) for value in self._support_totals(support, self._reaction)]

    @staticmethod
    def _support_totals(support, reaction) -> np.ndarray:
        totals = np.zeros(COMPONENTS, dtype=reaction.dtype)
        np.add.at(totals, support.dofs % COMPONENTS, reaction[support.dofs])
        return totals

    def harmonic_support_forces(self, support) -> dict:
        """{F_x, F_y, M_z: complex amplitude} of the last frequency solve."""
        return dict(zip(REACTION_COLUMNS[1:], self._support_totals(support, self._harmonic_reaction)))

    def end_values(self, end) -> list:
        """[u_x, u_y, rotation] of an end node in the shown state."""
        return [float(value) for value in self._shown_u[COMPONENTS * end.node:COMPONENTS * end.node + COMPONENTS]]

    # --- assembly ----------------------------------------------------------------

    def _materials(self):
        materials = self.domain.materials

        def cells(name):
            return np.asarray(to_host(getattr(materials, name)), dtype=np.float64)[self._window].reshape(-1)
        return cells('youngs_modulus'), cells('poisson_ratio'), cells('rho')

    def element_loss_factors(self) -> np.ndarray:
        """(n_cells,) structural loss factor eta (0 where no material sets it)."""
        return np.broadcast_to(material_cells(self.domain, LOSS_ARRAYS[0], self._window).reshape(-1), (self.n_cells,))

    def _check_density(self, what):
        if np.any(~(self._materials()[2] > 0.0)):
            raise ValueError(f'{self._label()}: {what} needs rho > 0 on every cell')

    def _assemble(self):
        """Element blocks (stiffness, mass, unit geometric stiffness) and the global CSR K, M and C."""
        youngs, poisson, rho = self._materials()
        if np.any(~np.isfinite(youngs) | (youngs <= 0.0)):
            raise ValueError(f'{self._label()}: youngs_modulus must be > 0 on every cell of the line')
        h = self.lengths
        area, inertia = self.area, self.second_moment
        self.axial_stiffness = youngs * area
        self.bending_stiffness = youngs * inertia
        if self.theory == 'timoshenko':
            check_structure_poisson(self.domain, f'{self._label()} (Timoshenko)', poisson, 'every cell')
            self.shear_stiffness = self.shear_correction * area * youngs / (2.0 * (1.0 + poisson))
            self.phi = 12.0 * self.bending_stiffness / (self.shear_stiffness * h ** 2)
        else:
            self.shear_stiffness = np.full(self.n_cells, math.inf)
            self.phi = np.zeros(self.n_cells)
        self.temperature.bind(material_cells(self.domain, EXPANSION_ARRAYS[0], self._window).reshape(-1),
                              self.axial_stiffness, 0.0, self.bending_stiffness)
        phi = self.phi
        stiffness = np.zeros((self.n_cells, 6, 6))
        axial = self.axial_stiffness / h
        stiffness[:, 0, 0] = stiffness[:, 3, 3] = axial
        stiffness[:, 0, 3] = stiffness[:, 3, 0] = -axial
        bend = self.bending_stiffness / ((1.0 + phi) * h ** 3)
        unit = np.stack([np.stack([12.0 + 0 * h, 6 * h, -12.0 + 0 * h, 6 * h], 1),
                         np.stack([6 * h, (4 + phi) * h ** 2, -6 * h, (2 - phi) * h ** 2], 1),
                         np.stack([-12.0 + 0 * h, -6 * h, 12.0 + 0 * h, -6 * h], 1),
                         np.stack([6 * h, (2 - phi) * h ** 2, -6 * h, (4 + phi) * h ** 2], 1)], 1)
        rows, columns = np.ix_([1, 2, 4, 5], [1, 2, 4, 5])   # bending dofs (u_y1, theta1, u_y2, theta2)
        stiffness[:, rows, columns] = bend[:, None, None] * unit
        cubic = np.stack([np.stack([36.0 + 0 * h, 3 * h, -36.0 + 0 * h, 3 * h], 1),
                          np.stack([3 * h, 4 * h ** 2, -3 * h, -h ** 2], 1),
                          np.stack([-36.0 + 0 * h, -3 * h, 36.0 + 0 * h, -3 * h], 1),
                          np.stack([3 * h, -h ** 2, -3 * h, 4 * h ** 2], 1)], 1) / (30.0 * h)[:, None, None]
        geometric = np.zeros((self.n_cells, 6, 6))   # per unit axial force N
        geometric[:, rows, columns] = cubic
        mass = np.zeros((self.n_cells, 6, 6))
        line_mass = rho * area * h
        mass[:, 0, 0] = mass[:, 3, 3] = line_mass / 3.0
        mass[:, 0, 3] = mass[:, 3, 0] = line_mass / 6.0
        hermite = np.stack([np.stack([156.0 + 0 * h, 22 * h, 54.0 + 0 * h, -13 * h], 1),
                            np.stack([22 * h, 4 * h ** 2, 13 * h, -3 * h ** 2], 1),
                            np.stack([54.0 + 0 * h, 13 * h, 156.0 + 0 * h, -22 * h], 1),
                            np.stack([-13 * h, -3 * h ** 2, -22 * h, 4 * h ** 2], 1)], 1)
        block = (line_mass / 420.0)[:, None, None] * hermite
        if self.theory == 'timoshenko':
            block = block + (rho * inertia)[:, None, None] * cubic
        mass[:, rows, columns] = block
        self.element_stiffness, self.element_mass, self.element_geometric = stiffness, mass, geometric
        self._loads = self._end_loads + self._point_load_units()
        self.stiffness = self._global(stiffness)
        self.mass = self._global(mass)
        alpha, beta = self.rayleigh
        self.damping = (alpha * self.mass + beta * self.stiffness) if (alpha != 0.0 or beta != 0.0) else None
        if self.dynamic and np.any(~(rho > 0.0)):
            raise ValueError(f'{self._label()}: dynamics ({self.time_integration}) needs rho > 0 on every cell')
        self._check_supports()
        self._a = None
        self._dirty = False

    def _global(self, blocks):
        """Host CSR (n_dofs, n_dofs) of element blocks (m, 6, 6)."""
        import scipy.sparse
        rows = np.repeat(self.element_dofs, 6, axis=1).ravel()
        columns = np.tile(self.element_dofs, (1, 6)).ravel()
        return scipy.sparse.csr_matrix((blocks.ravel(), (rows, columns)), shape=(self.n_dofs, self.n_dofs))

    def _check_supports(self):
        """ValueError when the held dofs leave a rigid motion (axial translation, transverse translation / rotation)."""
        held = self.held.reshape(-1, COMPONENTS)
        axial = held[:, 0].any()
        transverse = held[:, 1].sum() >= 2 or (held[:, 1].any() and held[:, 2].any())
        if not (axial and transverse):
            missing = [text for text, ok in (('axial (u_x)', axial), ('transverse (u_y and rotation)', transverse))
                       if not ok]
            raise ValueError(f"{self._label()}: the supports leave a rigid {' and '.join(missing)} motion; hold u_x "
                             'somewhere and u_y at both ends or u_y and the rotation at one end (fixed / pinned / '
                             'roller)')

    # --- shape functions ---------------------------------------------------------

    def _locate(self, x):
        """(element, xi in [0, 1]) of x [m] on the line (ValueError off it)."""
        x = float(x)
        span = self.edges[-1] - self.edges[0]
        if not self.edges[0] - 1e-9 * span <= x <= self.edges[-1] + 1e-9 * span:
            raise ValueError(f'{self._label()}: x = {x} m lies off the line [{self.edges[0]}, {self.edges[-1]}] m')
        element = int(np.clip(np.searchsorted(self.edges, x, side='right') - 1, 0, self.n_cells - 1))
        xi = float(np.clip((x - self.edges[element]) / self.lengths[element], 0.0, 1.0))
        return element, xi

    def _shape(self, element, xi):
        """(axial (2,), w (4,), theta (4,)) shape values at xi of one element (interdependent interpolation:
        Hermite at phi = 0), bending dofs (w1, theta1, w2, theta2)."""
        phi, h = float(self.phi[element]), float(self.lengths[element])
        scale = 1.0 / (1.0 + phi)
        w = scale * np.array([2 * xi ** 3 - 3 * xi ** 2 - phi * xi + 1 + phi,
                              h * (xi ** 3 - (2 + phi / 2) * xi ** 2 + (1 + phi / 2) * xi),
                              -(2 * xi ** 3 - 3 * xi ** 2 - phi * xi),
                              h * (xi ** 3 - (1 - phi / 2) * xi ** 2 - phi / 2 * xi)])
        theta = scale * np.array([6.0 / h * (xi ** 2 - xi), 3 * xi ** 2 - (4 + phi) * xi + 1 + phi,
                                  -6.0 / h * (xi ** 2 - xi), 3 * xi ** 2 - (2 - phi) * xi])
        return np.array([1.0 - xi, xi]), w, theta

    # --- loads --------------------------------------------------------------------

    def _cell_loads(self, t, part=EVERY):
        """Per cell at time t: (q_x, q_y) [N/m] of the mechanical loads and the N_th [N], M_th [N m] of the thermal
        ones (line_thermal) of a part of the loads."""
        q_x, q_y = np.zeros(self.n_cells), np.zeros(self.n_cells)
        for load_x, load_y, factor, constant in self._distributed:
            if takes(part, constant):
                value = float(factor(t))
                q_x += value * load_x
                q_y += value * load_y
        resultants = None if part == DRIVING else self.temperature.resultants(t)
        if resultants is None:
            return q_x, q_y, np.zeros(self.n_cells), np.zeros(self.n_cells)
        return q_x, q_y, resultants[:, 0], resultants[:, 2]

    def _external(self, t, part=EVERY):
        """(full load vector (n_dofs,), _cell_loads) at time t of a part of the loads (line_dynamics)."""
        loads = np.zeros(self.n_dofs)
        for unit, value, constant in self._loads:
            if takes(part, constant):
                loads += float(value(t)) * unit
        cell_loads = self._cell_loads(t, part)
        np.add.at(loads, self.element_dofs, self._element_loads(*cell_loads, self.lengths))
        return loads, cell_loads

    # --- solves -------------------------------------------------------------------

    def _free(self):
        return np.flatnonzero(~self.held)

    def _solve_free(self, matrix, rhs, cause='a mechanism the supports do not hold'):
        """Free-dof solution of matrix u = rhs (held dofs 0; real or complex) by the equilibrated banded LU; cause: what
        a singular matrix means."""
        from scipy.linalg import LinAlgError

        from ...fem.line_fem import band_solve, restrict
        free = self._free()
        solution = np.zeros(self.n_dofs, dtype=np.result_type(matrix.dtype, rhs.dtype))
        try:
            solution[free] = band_solve(restrict(matrix, free), rhs[free])
        except LinAlgError as exc:
            raise ValueError(f'{self._label()}: singular system ({exc}): {cause}') from None
        if not np.all(np.isfinite(solution)):
            raise ValueError(f'{self._label()}: non-finite solution (a mechanism or a degenerate section)')
        return solution

    def _solve_static(self, loads, t):
        """K u = loads on the free dofs with the supports at their prescribed values at t."""
        settled = settled_displacement(self._label(), self.n_dofs, (
            (support.name, [dof], value) for support in self.supports
            for dof, value in zip(support.dofs, support.values)), t)
        if settled is None:
            return self._solve_free(self.stiffness, loads)
        return settled + self._solve_free(self.stiffness, loads - self.stiffness @ settled)

    def _solve_response(self, omega, loads):
        """Complex (u, A u) of A(omega) u = loads, A the matrices of line_dynamics.ResponseMatrices: one banded LU."""
        response = self._response
        matrix = response.stiffness - (omega * omega) * response.mass
        if response.loss is not None:
            matrix = matrix + 1j * response.loss
        if response.damping is not None:
            matrix = matrix + (1j * omega) * response.damping
        solution = self._solve_free(matrix.tocsr(), loads, 'an undamped resonance: add damping or move the frequency')
        solution = solution.astype(np.complex128)
        return solution, matrix @ solution

    def _empty_loads(self) -> dict:
        """buckling_loads.SplitLoads hook."""
        return {**{name: [] for name in ('_end_loads', '_point_loads', '_loads', '_distributed', 'supports',
                                         'temperature.terms')}, 'temperature.injected': None}

    def _constant_geometric(self):
        """K_sigma of the static state of the constant loads alone (buckling_loads); None without any."""
        if not self.splits_loads:
            return None
        inputs = self.constant_load_inputs()
        if self.constant_coupled_loads:
            inputs.share(('temperature.injected',))
        with inputs.active():
            self._loads = self._end_loads + self._point_load_units()
            loads, cell_loads = self._external(self.time)
            return self._geometric_stiffness(self._solve_static(loads, self.time), cell_loads)

    def _static_solve(self, t):
        """K u = f(t) with the supports held; reactions K u - f."""
        if self._dirty:
            self._assemble()
        loads, cell_loads = self._external(t)
        self._u = self._solve_static(loads, t)
        self._reaction = self.stiffness @ self._u - loads
        self.n_static_solves += 1
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(self._u, t, None, cell_loads)
        return loads

    def _dynamic_step(self, start, end):
        """One generalised-alpha (Newmark: alpha_m = alpha_f = 0) step [start, end]; linear, so one solve."""
        dt = end - start
        mass, damping, stiffness = self.mass, self.damping, self.stiffness
        alpha_m, alpha_f, gamma, beta = self._alpha_m, self._alpha_f, self._gamma, self._beta
        if self._a is None:   # rest start: M_ff a0 = (f0 - K u0 - C v0)_f
            loads0, _ = self._external(start)
            rhs = loads0 - stiffness @ self._u - (damping @ self._v if damping is not None else 0.0)
            self._a = self._solve_free(mass, rhs)
            self._loads0 = loads0
        u0, v0, a0, loads0 = self._u, self._v, self._a, self._loads0
        loads1, cell_loads = self._external(end)

        def kinematics(u1):
            a1 = (u1 - u0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
            return a1, v0 + dt * ((1.0 - gamma) * a0 + gamma * a1)

        def residual(u1):
            a1, v1 = kinematics(u1)
            value = mass @ ((1.0 - alpha_m) * a1 + alpha_m * a0) + stiffness @ ((1.0 - alpha_f) * u1 + alpha_f * u0)
            if damping is not None:
                value += damping @ ((1.0 - alpha_f) * v1 + alpha_f * v0)
            return value - ((1.0 - alpha_f) * loads1 + alpha_f * loads0)

        effective = ((1.0 - alpha_m) / (beta * dt * dt)) * mass + (1.0 - alpha_f) * stiffness
        if damping is not None:
            effective = effective + ((1.0 - alpha_f) * gamma / (beta * dt)) * damping
        zero = np.zeros(self.n_dofs)
        u1 = self._solve_free(effective, -residual(zero))
        a1, v1 = kinematics(u1)
        self._u, self._v, self._a, self._loads0 = u1, v1, a1, loads1
        self._reaction = mass @ a1 + stiffness @ u1 - loads1 + (damping @ v1 if damping is not None else 0.0)
        self._show(u1, end, None, cell_loads)

    def _geometric_stiffness(self, displacement, cell_loads):
        """CSR sum N K_G1 of the axial forces N (at the middle of every cell) of a static state."""
        axial = self._section_forces(displacement, cell_loads, 0.5)['axial_force']
        return self._global(axial[:, None, None] * self.element_geometric)

    def _prestressed_stiffness(self, part=EVERY):
        """K + K_sigma of the static state of the settled supports and a part of the loads (EVERY, STATIC) at the
        current time."""
        loads, cell_loads = self._external(self.time, part)
        geometric = self._geometric_stiffness(self._solve_static(loads, self.time), cell_loads)
        return prestressed_stiffness(self._label(), self.stiffness, geometric, self._free(), PRESTRESS_SOURCES[part])

    def solve_eigenfrequencies(self, n_resonances):
        """BeamEigenSolve of the n_resonances undamped modes nearest target_frequency (K - omega^2 M on the free
        dofs, line_fem.line_eigenpairs; prestressed_modes: K + K_sigma of the static state of every load); mode 1
        shown."""
        from ...fem.line_fem import line_eigenpairs
        if self._dirty:
            self._assemble()
        self._check_density('an eigenfrequency solve')
        started = time.perf_counter()
        free = self._free()
        count = int(n_resonances)
        if count < 1:
            raise ValueError(f'{self._label()}: n_resonances must be >= 1, got {n_resonances!r}')
        warnings = []
        if count > free.size:
            warnings.append(f'{count} modes asked, the line has {free.size} free dofs')
            count = free.size
        target = (2.0 * math.pi * self.target_frequency) ** 2
        stiffness = self._prestressed_stiffness() if self.prestressed_modes else self.stiffness
        values, vectors = line_eigenpairs(stiffness, self.mass, free, count, target)
        if np.any(np.iscomplex(values)) or np.any(values.real <= 0.0):
            raise ValueError(f'{self._label()}: non-positive or complex omega^2 ({values}): check rho > 0 and the '
                             'supports')
        resonances = []
        for value, vector in zip(values.real, vectors.T.real):
            omega = math.sqrt(float(value))
            resonances.append(BeamResonance(omega / (2.0 * math.pi), omega, _translation_normalised(vector)))
        self.eigen_solve = BeamEigenSolve(resonances, {
            'n_requested': int(n_resonances), 'n_free': int(free.size), 'target_frequency': self.target_frequency,
            'eigen_seconds': time.perf_counter() - started, 'warnings': warnings})
        self.n_eigen_solves += 1
        self._solved = True
        self.selected_buckling_mode = None
        if resonances:
            self.select_resonance(1)
        return self.eigen_solve

    def select_resonance(self, number):
        if self.eigen_solve is None or not 1 <= int(number) <= len(self.eigen_solve.resonances):
            raise ValueError(f'{self._label()}: no resonance {number}')
        self.selected_resonance = int(number)
        self._show(self.eigen_solve.resonances[number - 1].displacement, self.time, None)

    def mode_surface(self):
        """structural_modes.ModeSurface of the beam: every cell a tube of the rectangle with the section's A and I
        (depth sqrt(12 I / A) along y), clipped to a visible width."""
        from .structural_modes import display_half_widths, tube_surface
        depth = math.sqrt(12.0 * self.second_moment / self.area)
        half = display_half_widths(np.array([0.5 * depth, 0.5 * self.area / depth]), self.edges[-1] - self.edges[0])
        starts, ends = np.zeros((self.n_cells, 3)), np.zeros((self.n_cells, 3))
        starts[:, 0], ends[:, 0] = self.edges[:-1], self.edges[1:]

        def local_ends(vector):
            local = np.zeros((self.n_cells, 2, 6))
            local[:, :, [0, 1, 5]] = vector[self.element_dofs].reshape(-1, 2, COMPONENTS)   # u_x, u_y, theta_z
            return local
        return tube_surface(starts, ends, np.broadcast_to(np.eye(3), (self.n_cells, 3, 3)),
                            np.broadcast_to(half, (self.n_cells, 2)), self._materials()[2],
                            np.zeros(self.n_cells, dtype=bool), (starts[0], ends[-1]), local_ends)

    def solve_buckling(self, n_modes):
        """BucklingSolve: the static state of every load (axial force N per cell, its mean over the cell), K_G =
        sum N K_G1, then the smallest positive lambda of (K + lambda K_G) phi = 0 (-K_G phi = mu K phi, lambda = 1 /
        mu: dense eigh up to DENSE_BUCKLING_DOFS free dofs, ARPACK 'LA' on one factor of K above); mode 1 shown.
        Constant loads: K + K_G of their state in place of K, K_G that of the others (buckling_loads)."""
        import scipy.linalg

        from ...fem.line_fem import _equilibration, _scaled, restrict
        count = int(n_modes)
        if count < 1:
            raise ValueError(f'{self._label()}: n_modes must be >= 1, got {n_modes!r}')
        started = time.perf_counter()
        self._static_solve(self.time)
        elastic, geometric = self.stiffness, self._geometric_stiffness(self._u, self._shown_loads)
        constant = self._constant_geometric()
        if constant is not None:
            elastic, geometric = split_pencil(self._label(), elastic, geometric, constant)
        free = self._free()
        stiffness = restrict(elastic, free)
        scale = _equilibration(stiffness)
        stiffness = _scaled(stiffness, scale)
        if constant is not None:
            require_stable(self._label(), stiffness)
        pencil = _scaled(-restrict(geometric, free), scale)
        if not np.any(pencil.data):
            raise ValueError(f'{self._label()}: no axial force in the static state: apply an axial load')
        wanted = min(count, free.size - 1)
        if free.size <= DENSE_BUCKLING_DOFS:
            mu, vectors = scipy.linalg.eigh(pencil.toarray(), stiffness.toarray())
            converged = mu.size
        else:
            factor = equilibrated_superlu(stiffness)
            mu, vectors = self_adjoint_pairs(lambda rows: factor.solve(pencil @ rows), lambda rows: stiffness @ rows,
                                             free.size, wanted, algebraic=True)
            converged = mu.size
        top = float(np.max(np.abs(mu))) if mu.size else 0.0
        positive = np.flatnonzero(mu > MU_FLOOR * top)
        order = positive[np.argsort(-mu[positive])][:count]
        modes = []
        for index in order:
            full = np.zeros(self.n_dofs)
            full[free] = scale * vectors[:, index]
            modes.append(BucklingMode(load_factor=float(1.0 / mu[index]), displacement=_translation_normalised(full),
                                      scaled_only=constant is not None))
        warnings = []
        if len(modes) < count:
            warnings.append(f'{len(modes)} of {count} positive buckling load factors found: the beam is mostly in '
                            'tension (the reversed load may buckle) or has too few free dofs')
        seconds = time.perf_counter() - started
        self.buckling_solve = BucklingSolve(modes, {
            'n_requested': count, 'n_free': int(free.size), 'eigenvalues_requested': int(wanted),
            'eigenvalues_converged': int(converged), 'negative': int(mu.size - positive.size),
            'operator_applications': 0, 'factor_seconds': 0.0, 'eigen_seconds': seconds, 'wall_seconds': seconds,
            'warnings': warnings, **({} if constant is None else {'constant_loads': True})})
        self.n_buckling_solves += 1
        self.selected_resonance = None
        if modes:
            self.select_buckling_mode(1)
        return self.buckling_solve

    def select_buckling_mode(self, number):
        if self.buckling_solve is None or not 1 <= int(number) <= len(self.buckling_solve.modes):
            raise ValueError(f'{self._label()}: no buckling mode {number}')
        self.selected_buckling_mode = int(number)
        self._show(self.buckling_solve.modes[number - 1].displacement, self.time,
                   self.buckling_solve.modes[number - 1].load_factor)

    # --- outputs ------------------------------------------------------------------

    def _show(self, displacement, t, factor, cell_loads=None, imaginary=None, frequency=None):
        """Show a displacement over every dof with its cell loads (None: unloaded, e.g. a mode shape); imaginary,
        frequency [Hz]: the imaginary part of a frequency response whose real part `displacement` is."""
        self._shown_imaginary, self._shown_frequency = imaginary, frequency
        self._shown_u = np.array(displacement, dtype=np.float64)
        self._shown_loads = cell_loads if cell_loads is not None else tuple(np.zeros((4, self.n_cells)))
        self._shown_factor = factor
        self._shown_time = t
        self._outputs = None

    def _section_forces(self, displacement, cell_loads, xi, elements=None, imaginary=None) -> dict:
        """{field: values} at xi of every element (or `elements`), module header formulas; imaginary: Im u of a
        frequency response (forces at phase 0 with the structural loss, line_dynamics)."""
        elements = np.arange(self.n_cells) if elements is None else np.asarray(elements)
        q_x, q_y, axial, moment = (np.asarray(load)[elements] for load in cell_loads)
        h = self.lengths[elements]
        local = displacement[self.element_dofs[elements]]
        if imaginary is not None:
            local = local - self.element_loss_factors()[elements, None] * imaginary[self.element_dofs[elements]]
        ends = np.einsum('mij,mj->mi', self.element_stiffness[elements], local)
        ends -= self._element_loads(q_x, q_y, axial, moment, h)
        xi = np.asarray(xi, dtype=np.float64)
        x = xi * h
        return {'axial_force': -ends[:, 0] - q_x * x, 'shear_force': ends[:, 1] + q_y * x,
                'bending_moment': -ends[:, 2] + x * ends[:, 1] + 0.5 * q_y * x * x}

    @staticmethod
    def _element_loads(q_x, q_y, axial, moment, h) -> np.ndarray:
        """(m, 6) element vectors of uniform loads q_x, q_y and thermal resultants N_th, M_th on elements of lengths h
        (exact for both theories)."""
        return np.stack([q_x * h / 2 - axial, q_y * h / 2, q_y * h ** 2 / 12 - moment, q_x * h / 2 + axial, q_y * h / 2,
                         moment - q_y * h ** 2 / 12], axis=1)

    def _kinematics(self, displacement, cell_loads, element, xi) -> dict:
        """{u_x, u_y, rotation} at xi of one element, with the cell-load bubbles."""
        axial, values_w, values_theta = self._shape(element, xi)
        local = displacement[self.element_dofs[element]]
        bending = local[[1, 2, 4, 5]]
        q_x, q_y = (float(load[element]) for load in cell_loads)
        h = float(self.lengths[element])
        bend = float(self.bending_stiffness[element])
        shear = float(self.shear_stiffness[element])
        bubble = xi * (1.0 - xi)
        return {'u_x': float(axial @ local[[0, 3]]) + q_x * h * h * bubble / (2.0 * float(self.axial_stiffness[element])),
                'u_y': float(values_w @ bending) + q_y * h ** 4 * bubble ** 2 / (24.0 * bend)
                + (q_y * h * h * bubble / (2.0 * shear) if math.isfinite(shear) else 0.0),
                'rotation': float(values_theta @ bending) + q_y * h ** 3 * bubble * (1.0 - 2.0 * xi) / (12.0 * bend)}

    def _ensure_outputs(self) -> dict:
        """{field: (n_cells,) values at the cell centres} of the shown state."""
        if self._outputs is None:
            outputs = self._section_forces(self._shown_u, self._shown_loads, 0.5, imaginary=self._shown_imaginary)
            outputs.update(self._centre_kinematics(self._shown_u, self._bubble_loads()))
            if self._shown_imaginary is None:
                outputs['u_x_im'] = outputs['u_y_im'] = np.zeros(self.n_cells)
            else:
                imaginary = self._centre_kinematics(self._shown_imaginary, self._bubble_loads(imaginary=True))
                outputs['u_x_im'], outputs['u_y_im'] = imaginary['u_x'], imaginary['u_y']
            self._outputs = outputs
        return self._outputs

    def _bubble_loads(self, imaginary=False) -> tuple:
        """The shown q_x, q_y as the bubbles take them: divided by 1 + j eta in a frequency response (real or imaginary
        part)."""
        q_x, q_y = self._shown_loads[:2]
        if self._shown_imaginary is None:
            return q_x, q_y
        softening = 1.0 / (1.0 + 1j * self.element_loss_factors())
        part = softening.imag if imaginary else softening.real
        return q_x * part, q_y * part

    def _centre_kinematics(self, displacement, loads) -> dict:
        """{u_x, u_y, rotation: (n_cells,)} at the cell centres of a displacement with the bubbles of q_x, q_y."""
        local = displacement[self.element_dofs]
        q_x, q_y = loads
        h = self.lengths
        shear_term = np.where(np.isfinite(self.shear_stiffness), q_y * h * h / (8.0 * self.shear_stiffness), 0.0)
        phi = self.phi
        return {'u_x': 0.5 * (local[:, 0] + local[:, 3]) + q_x * h * h / (8.0 * self.axial_stiffness),
                'u_y': (0.5 * (local[:, 1] + local[:, 4]) + h * (local[:, 2] - local[:, 5]) / 8.0
                        + q_y * h ** 4 / (384.0 * self.bending_stiffness) + shear_term),
                'rotation': (1.5 * (local[:, 4] - local[:, 1]) / h
                             + (0.5 * phi - 0.25) * (local[:, 2] + local[:, 5])) / (1.0 + phi)}

    def value_at(self, x, component) -> float:
        """A field at x [m] of the shown state (exact element interpolation with the cell-load bubbles)."""
        element, xi = self._locate(x)
        if component in ('u_x', 'u_y', 'rotation'):
            return self._kinematics(self._shown_u, self._bubble_loads(), element, xi)[component]
        return float(self._section_forces(self._shown_u, self._shown_loads, xi, [element],
                                          self._shown_imaginary)[component][0])

    def probe_phasors(self, x, components) -> dict:
        """{u_x / u_y: complex amplitude} at x [m] of the shown frequency response."""
        element, xi = self._locate(x)
        real = self._kinematics(self._shown_u, self._bubble_loads(), element, xi)
        imaginary = self._kinematics(self._shown_imaginary, self._bubble_loads(imaginary=True), element, xi)
        return {name: complex(real[name], imaginary[name]) for name in components}

    def window_field(self, component):
        """Float32 (n_cells, 1) run-backend array of a field at the cell centres."""
        if component not in FIELD_INFOS:
            raise KeyError(f"{self._label()} has no field '{component}'")
        return self.xp.asarray(self._ensure_outputs()[component].reshape(-1, 1), dtype=DTYPE)

    def time_label(self):
        if self.selected_resonance is not None:
            return f'resonance {self.selected_resonance}: {self.eigen_solve.resonances[self.selected_resonance - 1].text()}'
        if self.selected_buckling_mode is not None:
            mode = self.buckling_solve.modes[self.selected_buckling_mode - 1]
            return f'buckling mode {self.selected_buckling_mode}: {mode.text()}'
        if self._shown_frequency is not None:
            return f'f = {self._shown_frequency:.6g} Hz'
        return f't = {self._shown_time:.6g} s' if self.stepping else None

    def _record_probes(self, t, replace_same_time):
        record_reactions(self, t)
        for probe, x in self.probes:
            probe.record_value(np.float32(self.value_at(x, probe.field_component)), t, replace_same_time)


class BeamRenderer(PhysicsRenderer):
    """(n_cells, 1) fields of a beam (BeamPhysics.window_field)."""

    field_infos = FIELD_INFOS

    def __init__(self, physics):
        self.physics = physics
        self.name = physics.name

    def device_field(self, component):
        self.field_info(component)
        return self.physics.window_field(component)

    def time_label(self):
        return self.physics.time_label()
