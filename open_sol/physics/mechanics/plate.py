"""Reissner-Mindlin plate (type plate, definition_plate.py) on 2D triangle meshes: the flat plate in the x, y plane with
deflection w along z and normal rotations (beta_x, beta_y) (in-plane displacement z beta) per node, MITC3 elements
(P1 w and beta; the transverse shear strain gamma = grad w + beta interpolated in the lowest-order Nedelec space by its
tangential values at the edge midpoints: no shear locking for thin plates), the thickness a physics setting. Stationary
(pressure and point forces), eigenfrequency (consistent mass rho h, rotary inertia rho h^3 / 12), linear_buckling (a
uniform in-plane prestress N_xx, N_yy, N_xy scaled by the load factor; constant_prestress stays) and time_dependent
(quasi_static, Newmark, generalised-alpha with Rayleigh damping: plate_shell_dynamics) and frequency_response
(plate_shell_response) studies. Host numpy assembly, scipy sparse solves."""
# Bending: kappa = (d beta_x/dx, d beta_y/dy, d beta_x/dy + d beta_y/dx), M = D_b kappa, D_b = D [[1, nu, 0], [nu, 1,
# 0], [0, 0, (1 - nu) / 2]], D = E h^3 / (12 (1 - nu^2)): for a thin plate beta -> -grad w, so M_xx = -D (w_xx + nu
# w_yy) (positive when the plate curves down along x under an upward load). Shear: Q = kappa G h gamma_h, gamma_h =
# sum_e g_e N_e with the Whitney functions N_e = l_i grad l_j - l_j grad l_i of the element edges (i -> j) and g_e =
# (w_j - w_i) + (x_j - x_i) . (beta_i + beta_j) / 2 (the tangential strain at the edge midpoint times the edge length);
# integrated by the edge-midpoint rule (exact for the quadratic integrand). Supports: clamped (w, beta_x, beta_y),
# simply supported = 'hard' on outer faces (w and the rotation along the face: beta_y on x faces, beta_x on y faces;
# object outlines hold w only: 'soft'), symmetry on outer faces (the rotation across the face: beta_x on x faces).
# mitc3_blocks is shared with the shell type (shell.py: membrane, curved surfaces). Prestress: the uniform membrane
# force N = [[N_xx, N_xy], [N_xy, N_yy]] (physics settings, tension > 0) adds K_sigma = int grad(w)^T N grad(w) dA (P1
# w, constant gradients; the thin-plate form, no rotation terms) to the stiffness of every study; linear_buckling
# solves (K + lambda K_sigma) phi = 0 with K the elastic stiffness (shell.py's ARPACK regular mode). Loads are
# callables of t evaluated at the end of each step (as the beam); a coupling adds the source slot coupled_pressure (Pa
# along +z per element, kept until the next injection); dynamics: plate_shell_dynamics.LinearDynamics on K
# (prestress included) and the consistent mass, initial values at the nodes (held dofs start at 0), rest-start
# acceleration. Layered sections (laminate.py: `layers`, a LayerStack; with a layer the bending stiffness is D* = D -
# B A^-1 B, the shear stiffness that of the stack, the rotary inertia that about the neutral plane, and film stress,
# thermal strain and voltages load the plate by their moment, f = -int B^T M_i dA; edges free in the plane but for the
# given prestress: laminate.py says when that is exact). Not here: membrane action (no in-plane dofs; the prestress is
# given, not solved; large deflection: the shell type), plate on elastic foundation, P2 / MITC6 elements. A fluid film
# between the plate and a fixed wall (plate_film.py) replaces the static solve by a coupled one.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo
from ...core.run_log import modes_text
from ...core.solver_base import ONE_LONG_STEP, PhysicsSolver, quasi_static_step
from ...fem.assembly import scatter_local
from ...fem.renderer import FEMFieldRenderer
from ...solvers.block_krylov import self_adjoint_pairs
from .buckling import MU_FLOOR, BucklingMode, BucklingSolve
from .buckling_loads import require_stable, split_pencil
from .final_temperature import FinalTemperature
from .laminate import LAYER_FIELD_INFOS, TEMPERATURE_SLOT, LaminateSection, LayerStack, curvature_fit
from .plate_film import FILM_FIELD_INFOS, FILM_IGNORED, PlateFilm
from .plate_shell_dynamics import (TIME_INTEGRATIONS, CoupledLoads, LinearDynamics, check_rigid_motions,
                                   base_acceleration_load, check_structure_poisson, checked_nodes, energy_monitor,
                                   host_solve, host_superlu, record_energy_monitors, restrict, section_side_value,
                                   shift_invert_modes, time_callable, validated_check)
from .plate_shell_dynamics import energies as state_energies
from .plate_shell_response import FrequencyResponse, ShownResponse, element_loss_factors, response_field
from .reaction_history import record_reactions

COMPONENTS = 3            # w, beta_x, beta_y per node
SUPPORT_KINDS = ('clamped', 'simply_supported', 'symmetry')
COUPLED_LOAD_SLOTS = {'coupled_pressure': (0, 'z')}   # source slot -> (node dof, global axis): CoupledLoads
_EDGES = ((0, 1), (1, 2), (2, 0))
FIELD_INFOS = {info.name: info for info in (
    FieldInfo('w', 'Deflection w', unit='m', signed=True, cmap='RdBu_r', primary=True),
    FieldInfo('rotation_x', 'Rotation beta_x', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('rotation_y', 'Rotation beta_y', unit='rad', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_xx', 'Bending moment M_xx', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_yy', 'Bending moment M_yy', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('moment_xy', 'Twisting moment M_xy', unit='N', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_x', 'Shear force Q_x', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('shear_y', 'Shear force Q_y', unit='N/m', signed=True, cmap='RdBu_r'),
    FieldInfo('velocity_w', 'Velocity dw/dt', unit='m/s', signed=True, cmap='RdBu_r'),
)}
_NODAL = {'w': 0, 'rotation_x': 1, 'rotation_y': 2}
RESPONSE_FIELD_INFOS = {info.name: info for info in (
    response_field('w_abs', 'Deflection amplitude |w|', 'm', signed=False),
    response_field('w_im', 'Deflection w, imaginary part', 'm'),
    response_field('rotation_x_im', 'Rotation beta_x, imaginary part', 'rad'),
    response_field('rotation_y_im', 'Rotation beta_y, imaginary part', 'rad'),
)}


@dataclass(frozen=True, eq=False)
class PlateResonance:
    """One undamped mode: frequency [Hz], angular frequency [rad/s], shape over every dof (peak |w| 1 m, positive)."""
    frequency: float
    omega: float
    displacement: np.ndarray
    q_factor = None   # undamped: the solve knows no Q (solver_hooks.EigenfrequencySolver)

    def text(self) -> str:
        return f'f = {self.frequency:.6g} Hz'


@dataclass(frozen=True, eq=False)
class PlateEigenSolve:
    resonances: list
    info: dict

    def summary(self) -> str:
        info = self.info
        return (f"{len(self.resonances)} of {info['n_requested']} plate modes nearest {info['target_frequency']:.6g} Hz"
                + modes_text(self.resonances))

    def solver_summary(self) -> str:
        return f"{self.info['n_free']:,} free dofs ({self.info['eigen_seconds']:.3g} s)"


@dataclass(frozen=True, eq=False)
class PlateSupport:
    name: str
    dofs: np.ndarray    # flat held dof indices


@dataclass(frozen=True, eq=False)
class Mitc3Blocks:
    """Per-element MITC3 data of triangles in their own plane: stiffness (m, 9, 9) on local dofs 3 k + (w, beta_x,
    beta_y), area (m,), barycentric gradients (m, 3, 2), bending operator B (m, 3, 9), moduli D_b (m, 3, 3), shear
    strain operator at the edge midpoints (m, 3, 2, 9)."""
    stiffness: np.ndarray
    area: np.ndarray
    gradients: np.ndarray
    bending: np.ndarray
    modulus: np.ndarray
    shear_strain: np.ndarray


def triangle_gradients(points, label):
    """(area (m,), barycentric gradients (m, 3, 2)) of counterclockwise 2D triangles (m, 3, 2); ValueError for a
    degenerate or clockwise one."""
    edge_a, edge_b = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
    twice_area = edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
    if np.any(twice_area <= 0.0):
        raise ValueError(f'{label}: a triangle is degenerate or clockwise')
    # grad l_k = rot(x_{k+2} - x_{k+1}) / (2 A)
    opposite = points[:, [2, 0, 1]] - points[:, [1, 2, 0]]
    return 0.5 * twice_area, np.stack([-opposite[..., 1], opposite[..., 0]], axis=-1) / twice_area[:, None, None]


def mitc3_blocks(points, flexural, shear, nu, label, modulus=None) -> Mitc3Blocks:
    """MITC3 bending + transverse shear blocks (module header) of 2D triangles (m, 3, 2) with per-element D, kappa G h
    and nu; a layered section gives modulus (m, 3, 3) and shear (m, 2, 2) instead (flexural and nu unused)."""
    m = len(points)
    area, gradients = triangle_gradients(points, label)
    # bending B (m, 3, 9): local dofs 3 k + (w, beta_x, beta_y)
    bending = np.zeros((m, 3, 9))
    bending[:, 0, 1::3] = gradients[..., 0]
    bending[:, 1, 2::3] = gradients[..., 1]
    bending[:, 2, 1::3] = gradients[..., 1]
    bending[:, 2, 2::3] = gradients[..., 0]
    if modulus is None:
        modulus = np.zeros((m, 3, 3))
        modulus[:, 0, 0] = modulus[:, 1, 1] = flexural
        modulus[:, 0, 1] = modulus[:, 1, 0] = flexural * nu
        modulus[:, 2, 2] = flexural * (1.0 - nu) / 2.0
    stiffness = area[:, None, None] * np.einsum('mai,mab,mbj->mij', bending, modulus, bending)
    # shear: g_e (m, 3 edges, 9) and the Whitney functions at the edge midpoints (m, q 3, e 3, 2)
    tying = np.zeros((m, 3, 9))
    for index, (i, j) in enumerate(_EDGES):
        chord = points[:, j] - points[:, i]
        tying[:, index, 3 * j] += 1.0
        tying[:, index, 3 * i] -= 1.0
        for node in (i, j):
            tying[:, index, 3 * node + 1] += 0.5 * chord[:, 0]
            tying[:, index, 3 * node + 2] += 0.5 * chord[:, 1]
    midpoints = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5]])   # barycentrics of the 3 points
    whitney = np.empty((m, 3, 3, 2))
    for index, (i, j) in enumerate(_EDGES):
        whitney[:, :, index] = (midpoints[None, :, i, None] * gradients[:, None, j]
                                - midpoints[None, :, j, None] * gradients[:, None, i])
    strain = np.einsum('mqed,mei->mqdi', whitney, tying)   # gamma_h at the points (m, q, 2, 9)
    if shear.ndim == 1:
        stiffness += (shear * area / 3.0)[:, None, None] * np.einsum('mqdi,mqdj->mij', strain, strain)
    else:
        stiffness += (area / 3.0)[:, None, None] * np.einsum('mqdi,mde,mqej->mij', strain, shear, strain, optimize=True)
    return Mitc3Blocks(stiffness, area, gradients, bending, modulus, strain)


class MindlinPlatePhysics(FrequencyResponse, FinalTemperature, PhysicsSolver):
    """MITC3 Reissner-Mindlin plate on the window elements with youngs_modulus > 0 (module header)."""

    long_step = ONE_LONG_STEP
    variable_time_step = True
    response_components, response_forces, response_displacements = COMPONENTS, {'F_z': 0}, {'w': 0}

    def __init__(self, domain, thickness=1e-3, shear_correction=5.0 / 6.0, target_frequency=0.0, stepping=False,
                 time_integration='newmark', time_step=1e-4, rho_infinity=0.8, rayleigh_alpha=0.0, rayleigh_beta=0.0,
                 prestress=(0.0, 0.0, 0.0), stack_reference='middle', stack_offset=0.0, stress_layer='',
                 stress_position='extreme', constant_prestress=(0.0, 0.0, 0.0)):
        for label, value in (('thickness', thickness), ('shear_correction', shear_correction),
                             ('time_step', time_step)):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f'plate: {label} must be finite and > 0, got {value!r}')
        if not (math.isfinite(float(target_frequency)) and float(target_frequency) >= 0.0):
            raise ValueError(f'plate: target_frequency must be finite and >= 0, got {target_frequency!r}')
        if time_integration not in TIME_INTEGRATIONS:
            raise ValueError(f"plate: time_integration must be one of {', '.join(TIME_INTEGRATIONS)}, got "
                             f'{time_integration!r}')
        prestress, constant_prestress = (tuple(float(value) for value in forces)
                                         for forces in (prestress, constant_prestress))
        for forces in (prestress, constant_prestress):
            if len(forces) != 3 or not all(math.isfinite(value) for value in forces):
                raise ValueError(f'plate: prestress must be three finite values (N_xx, N_yy, N_xy), got {forces!r}')
        self.thickness = float(thickness)
        self.shear_correction = float(shear_correction)
        self.target_frequency = float(target_frequency)
        self.stepping = bool(stepping)
        self.time_integration = time_integration
        self.dynamic = self.stepping and time_integration != 'quasi_static'
        self.time_step = float(time_step)
        self.constant_prestress = constant_prestress   # the part a linear buckling solve does not scale
        self.prestress = tuple(scaled + constant for scaled, constant in zip(prestress, constant_prestress))
        self.rayleigh_settings = (rayleigh_alpha, rayleigh_beta)
        self.layers = LayerStack(domain.n_elements, stack_reference, stack_offset, stress_layer, stress_position)
        # validates the scheme constants now; bound to K and M at every assembly
        self.dynamics = (LinearDynamics('plate', time_integration, rho_infinity, rayleigh_alpha, rayleigh_beta,
                                         domain)
                         if self.dynamic else None)
        self.material_schema = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0}
        self.prepare(domain)   # features add supports / loads right after create, before finalize

    def _label(self):
        return f"plate '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self._label()}: needs a triangle mesh, got {domain.grid_kind}')
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        self.n_points = int(mesh.n_points)
        self.n_dofs = COMPONENTS * self.n_points
        self._window = np.asarray(to_host(domain.window_elements()), dtype=bool)
        self.held = np.zeros(self.n_dofs, dtype=bool)
        self.supports = []
        self._pressures = []      # (per-element array [Pa], factor(t))
        self._point_forces = []   # (node, force(t) [N])
        self._base_accelerations = []   # a_z(t) [m/s^2] of the supports
        self._load_terms = []     # (load vector (n_dofs,), factor(t)), built by _assemble
        self._coupled = CoupledLoads(COUPLED_LOAD_SLOTS, COMPONENTS, domain.n_elements)
        self.probes = []          # (FieldProbe, node)
        self.energy_monitors = []
        self.film = None          # plate_film.PlateFilm of the fluid_film features (fluid_film())
        self._film_step = None    # (film state at the start, dt) of the last step under a coupled temperature
        self.eigen_solve = self.buckling_solve = None
        self.selected_resonance = self.selected_buckling_mode = None
        self.time = 0.0
        self.n_static_solves = self.n_eigen_solves = self.n_buckling_solves = self.n_time_steps = 0
        self.n_static_factorizations = 0
        self._solved = False
        self._dirty = True
        self._u = np.zeros(self.n_dofs)   # time state (initial values written here before the first step)
        self._v = np.zeros(self.n_dofs)
        self._a = None                    # None: the next dynamic step starts from rest (M a0 = f0 - K u0 - C v0)
        self._loads0 = None
        self._reaction = np.zeros(self.n_dofs)
        self._static_factor = None
        self._shown = self._u
        self._shown_v = self._v
        self._outputs = None
        self._element_map = None
        self.elements = None
        # layered sections: the section integrals, the initial-stress values and load of the last solve, the shown
        # state's (None: a mode shape) and its layer stresses
        self._section = self._conditions = self._initial_load = self._shown_conditions = self._layer_outputs = None
        self._prepare_response()

    def finalize(self) -> None:
        self._assemble()

    def materials_changed(self, names) -> None:
        if set(names) & set(self.material_schema):
            self._dirty = True

    def dt_limit(self) -> float:
        return self.time_step if self.stepping else math.inf

    def state(self) -> dict:
        return {}

    def inject_source(self, name, array) -> None:
        """coupled_pressure [Pa] along +z, one value per mesh element: added to the pressure features from the next
        solve or time step on (the stiffness and its factor stay); temperature_rise [K] of a layered section: added to
        the thermal loads."""
        if name == TEMPERATURE_SLOT:
            self.layers.inject(self._label(), array)
            return
        self._coupled.inject(self._label(), name, array)

    def solve_start(self, t) -> None:
        """quasi_static: the static solve of the loads at t (a fluid film starts as it is)."""
        if self.stepping and not self.dynamic and self.film is None:
            if self._dirty:
                self._assemble()
            self._static_solve(float(t))
            self._solved = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary (dt None / inf or not stepping): the static solve of the loads at t; time_dependent: one step to
        t + dt (quasi_static: the static solve at t + dt), probes and energy monitors sampled at the end."""
        t = 0.0 if t is None else float(t)
        if dt is None or not math.isfinite(dt) or not self.stepping:
            changed = self._dirty or self._coupled.changed or self.layers.changed or not self._solved
            if self.film is not None and self.stepping and self._solved:
                changed = False   # the flush after a time run: the film has no step to take (never its steady state)
            quasi_static_step(t, dt, changed, lambda: self._static_solve(t), self._record_probes)
            return
        if not dt > 0.0:
            raise ValueError(f'{self._label()}: a time step needs dt > 0, got {dt}')
        if self._dirty:
            self._assemble()
        end = t + float(dt)
        if self.dynamic:
            self._dynamic_step(t, end)
        else:
            if self.film is not None and self.layers.injected is not None:
                self._film_step = self.film.state(), float(dt)
            self._static_solve(end, float(dt))
        self.time = end
        self.n_time_steps += 1
        self._solved = True
        self._record_probes(end, False)

    def _temperature_changed(self) -> bool:
        return self.layers.changed

    def _solve_last_step(self) -> None:
        """FinalTemperature: with a film the same step again, from the state at its start."""
        if self.film is None:
            self._static_solve(self.time)
            return
        start, dt = self._film_step
        self.film.step_back(start)
        self._static_solve(self.time, dt)

    def renderer(self):
        infos = {**FIELD_INFOS, **(LAYER_FIELD_INFOS if self.layers else {}), **RESPONSE_FIELD_INFOS}
        if self.film is not None:
            infos = {**infos, **FILM_FIELD_INFOS}
        return FEMFieldRenderer(self, self.name, infos, self._time_label)

    def _time_label(self):
        if self.shown_response is not None:
            return self.shown_response.text()
        if self.selected_resonance is not None:
            return (f'resonance {self.selected_resonance}: '
                    f'{self.eigen_solve.resonances[self.selected_resonance - 1].text()}')
        if self.selected_buckling_mode is not None:
            return (f'buckling mode {self.selected_buckling_mode}: '
                    f'{self.buckling_solve.modes[self.selected_buckling_mode - 1].text()}')
        return f't = {self.time:.6g} s' if self.stepping else None

    def work_counters(self) -> dict:
        factorizations = self.n_static_factorizations + (self.dynamics.n_factorizations if self.dynamics else 0)
        film = {} if self.film is None else {'film_newton_iterations': self.film.n_iterations}
        return {'static_solves': self.n_static_solves, 'eigen_solves': self.n_eigen_solves,
                'buckling_solves': self.n_buckling_solves, 'time_steps': self.n_time_steps,
                'factorizations': factorizations, **film, **self._response_counters()}

    def scalars(self) -> dict:
        """kinetic_energy, strain_energy, total_energy [J] of the time state (the last stationary solve or time step;
        1/2 u.K u with the prestress, layers: + the work of their initial stress), with an injected coupled_pressure
        also its total coupled_force_z [N]; {} before a solve and for a frequency response."""
        return {**self.energies(), **self._coupled.force} if self._solved and self.shown_response is None else {}

    def energies(self) -> dict:
        if self.elements is None:
            raise RuntimeError(f'{self._label()}: not assembled yet')
        return state_energies(self.stiffness, self.mass, self._u, self._v, self._initial_load)

    def solution_state(self, materials=False) -> dict:
        """SolutionStateSolver: host copies of the time state and the shown one."""
        if not self._solved:
            return {}
        return {'u': self._u.copy(), 'v': self._v.copy(), 'a': None if self._a is None else self._a.copy(),
                'loads0': None if self._loads0 is None else self._loads0.copy(), 'reaction': self._reaction.copy(),
                'time': self.time, 'shown': self._shown.copy(), 'shown_v': self._shown_v.copy(),
                'coupled': self._coupled.state(), 'layers': self._layer_state(), 'response': self._response_state(),
                'film': None if self.film is None else self.film.state()}

    def _layer_state(self):
        """Host copies of the injected temperature and the initial-stress values and load (None without layers)."""
        if not self.layers:
            return None
        copied = [None if values is None else values.copied() for values in (self._conditions, self._shown_conditions)]
        return {'injected': None if self.layers.injected is None else self.layers.injected.copy(),
                'conditions': copied[0], 'shown': copied[1],
                'initial_load': None if self._initial_load is None else self._initial_load.copy()}

    def restore_solution(self, state) -> None:
        if not state:
            return
        self._u, self._v, self._reaction = state['u'].copy(), state['v'].copy(), state['reaction'].copy()
        self._a = None if state['a'] is None else state['a'].copy()
        self._loads0 = None if state['loads0'] is None else state['loads0'].copy()
        self.time = state['time']
        self._coupled.restore(state['coupled'])
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(state['shown'], state['shown_v'])
        self.shown_response = state['response']
        layers = state['layers']
        if layers is not None:
            self.layers.injected, self.layers.changed = layers['injected'], False
            self._conditions, self._initial_load = layers['conditions'], layers['initial_load']
            self._shown_conditions = layers['shown']
        if self.film is not None and state['film'] is not None:
            self.film.restore(state['film'])

    # --- features --------------------------------------------------------------

    def fluid_film(self) -> PlateFilm:
        """The fluid film between the plate and a fixed wall (plate_film.py), created by the first film feature."""
        if self.film is None:
            if self.dynamic:
                raise ValueError(f'{self._label()}: a fluid film needs time_integration quasi_static: the inertia of '
                                 'the fluid is not modelled')
            self.film = PlateFilm(self)
        return self.film

    def add_layer(self, layer):
        """A laminate.Layer on top of those added before (module header)."""
        self.layers.add(layer)
        self._dirty = True
        return layer

    def add_thermal_load(self, temperature, gradient, factor=None) -> None:
        """Temperature change [K] on the drawn surface and its gradient [K/m] along +z (numbers or per-element arrays)
        times factor(t), acting on every layer with a thermal expansion."""
        self.layers.add_thermal_load(temperature, gradient, time_callable(1.0 if factor is None else factor))
        self._dirty = True

    def add_support(self, name, kind, face_edges, outline_edges) -> PlateSupport:
        """Hold dofs on the nodes of mesh edges: face_edges {face: edges} of outer faces, outline_edges object
        outline / line edges (module header for what each kind holds)."""
        if kind not in SUPPORT_KINDS:
            raise ValueError(f"{self._label()}: support kind must be one of {', '.join(SUPPORT_KINDS)}, got {kind!r}")
        edges = self.domain.mesh.edges
        held = []
        for face, face_edge_ids in face_edges.items():
            nodes = np.unique(edges[np.asarray(face_edge_ids, dtype=np.int64)].ravel())
            across, along = (1, 2) if face in ('x_lo', 'x_hi') else (2, 1)   # beta_x across an x face
            components = {'clamped': (0, 1, 2), 'simply_supported': (0, along), 'symmetry': (across,)}[kind]
            held.extend(COMPONENTS * nodes[:, None] + np.asarray(components)[None, :])
        if len(outline_edges):
            if kind == 'symmetry':
                raise ValueError(f"{self._label()}: symmetry '{name}' acts on outer faces only")
            nodes = np.unique(edges[np.asarray(outline_edges, dtype=np.int64)].ravel())
            components = (0, 1, 2) if kind == 'clamped' else (0,)
            held.extend(COMPONENTS * nodes[:, None] + np.asarray(components)[None, :])
        dofs = np.unique(np.concatenate([np.ravel(block) for block in held])) if held else np.zeros(0, np.int64)
        if not dofs.size:
            raise ValueError(f"{self._label()}: support '{name}' selects no mesh edge")
        self.held[dofs] = True
        support = PlateSupport(name, dofs)
        self.supports.append(support)
        self._dirty = True
        return support

    def add_pressure(self, pressure, factor=None) -> None:
        """Pressure along +z [Pa]: a number or a per-element array (0 off the selection), times factor(t) (callable
        or number; None = 1)."""
        values = np.asarray(to_host(pressure), dtype=np.float64)
        values = values.reshape(-1) if values.ndim else np.full(self.domain.n_elements, float(values))
        if values.size != self.domain.n_elements or not np.all(np.isfinite(values)):
            raise ValueError(f'{self._label()}: the pressure must be finite, one value per mesh element')
        self._pressures.append((values, time_callable(1.0 if factor is None else factor)))
        self._dirty = True

    def add_point_force(self, node, force) -> None:
        """Force along +z [N] at a mesh node: a number or a callable of t."""
        node = int(checked_nodes(node, self.n_points, self._label())[0])
        self._point_forces.append((node, time_callable(force)))
        self._dirty = True

    def add_base_acceleration(self, acceleration) -> None:
        """Acceleration a_z [m/s^2] (a number or a callable of t) of all supports together: the load -M a_z, the
        deflection relative to the supports."""
        self._base_accelerations.append(time_callable(acceleration))
        self._dirty = True

    def set_initial_values(self, nodes, displacement, velocity) -> None:
        """Initial (w, beta_x, beta_y) and their rates (k, 3) at mesh nodes (k,) for the dynamic time integrations
        (held dofs start at 0); before the first step."""
        nodes = checked_nodes(nodes, self.n_points, self._label())
        if self.n_time_steps:
            raise ValueError(f'{self._label()}: initial values must be set before the first time step')
        for name, values in (('displacement', displacement), ('velocity', velocity)):
            values = np.asarray(values, dtype=np.float64)
            if values.shape != (nodes.size, COMPONENTS) or not np.all(np.isfinite(values)):
                raise ValueError(f'{self._label()}: initial {name} must be finite, {COMPONENTS} values per node')
        dofs = COMPONENTS * nodes[:, None] + np.arange(COMPONENTS)[None, :]
        self._u[dofs] = displacement
        self._v[dofs] = velocity
        self._a = None

    def add_probe(self, node, component) -> FieldProbe:
        known = (*FIELD_INFOS, *LAYER_FIELD_INFOS, *FILM_FIELD_INFOS)   # the latter two refused without layers / film
        if component not in known:
            raise ValueError(f"plate probe component {component!r} is not one of {', '.join(known)}")
        node = int(checked_nodes(node, self.n_points, self._label())[0])
        probe = FieldProbe(node, 0, component)
        self.probes.append((probe, node))
        return probe

    def add_energy_monitor(self, quantity) -> FieldProbe:
        """Timeseries of one of ENERGY_QUANTITIES [J] per solve / time step."""
        monitor = energy_monitor(quantity)
        self.energy_monitors.append(monitor)
        return monitor

    def reaction(self, support) -> float:
        """Total transverse force F_z [N] the support exerts on the plate in the last static solve or time step
        (dynamics: inertia and damping included)."""
        if not self._solved:
            raise ValueError(f"support '{support.name}': not solved yet")
        held_w = support.dofs[support.dofs % COMPONENTS == 0]
        return float(self._reaction[held_w].sum())

    # --- assembly ----------------------------------------------------------------

    def _assemble(self):
        """MITC3 stiffness, consistent mass and the load vector on the plate elements."""
        import scipy.sparse
        self.layers.check(self._label())
        materials = self.domain.materials
        youngs = np.asarray(to_host(materials.youngs_modulus), dtype=np.float64).reshape(-1)
        poisson = np.asarray(to_host(materials.poisson_ratio), dtype=np.float64).reshape(-1)
        rho = np.asarray(to_host(materials.rho), dtype=np.float64).reshape(-1)
        plate = self._window & ((youngs > 0.0) | self.layers.covered if self.layers else youngs > 0.0)
        if not plate.any():
            raise ValueError(f'{self._label()}: no window element has youngs_modulus > 0')
        check_structure_poisson(self.domain, self._label(), poisson[plate], 'every plate element')
        self.elements = np.flatnonzero(plate)
        mesh = self.domain.mesh
        corners = mesh.triangles[self.elements][:, :3].astype(np.int64)
        points = np.asarray(mesh.points, dtype=np.float64)[corners]            # (m, 3, 2)
        e, nu = youngs[self.elements], poisson[self.elements]
        thickness = self.thickness
        if self.layers:
            section = self._section = LaminateSection(self.layers, self.elements, e, nu, rho[self.elements], thickness,
                                                      self.shear_correction, self._label())
            self._note_approximate_section(section)
            shear = section.shear
            blocks = mitc3_blocks(points, None, shear, None, self._label(), modulus=section.reduced)
            surface_density, rotary_density = section.mass[0], section.neutral_rotary
        else:
            flexural = e * thickness ** 3 / (12.0 * (1.0 - nu ** 2))
            shear = self.shear_correction * e / (2.0 * (1.0 + nu)) * thickness
            blocks = mitc3_blocks(points, flexural, shear, nu, self._label())
            surface_density = rho[self.elements] * thickness
            rotary_density = rho[self.elements] * thickness ** 3 / 12.0
        self._surface_density, self._area = surface_density, blocks.area
        stiffness, area = blocks.stiffness, blocks.area
        m = len(self.elements)
        bending, modulus, strain = blocks.bending, blocks.modulus, blocks.shear_strain
        self._bending, self._modulus, self._shear_strain, self._shear = bending, modulus, strain, shear
        dofs = (COMPONENTS * corners[:, :, None] + np.arange(COMPONENTS)[None, None, :]).reshape(m, 9)
        self._element_dofs = dofs
        p1_mass = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
        mass = np.zeros((m, 9, 9))
        surface = surface_density * area
        mass[:, 0::3, 0::3] = surface[:, None, None] * p1_mass
        rotary = rotary_density * area
        for component in (1, 2):
            mass[:, component::3, component::3] = rotary[:, None, None] * p1_mass
        rows = np.repeat(dofs, 9, axis=1).ravel()
        columns = np.tile(dofs, (1, 9)).ravel()
        shape = (self.n_dofs, self.n_dofs)
        self._elastic = scipy.sparse.csr_matrix((stiffness.ravel(), (rows, columns)), shape=shape)
        self.mass = scipy.sparse.csr_matrix((mass.ravel(), (rows, columns)), shape=shape)
        # K_sigma of the prestress on w (module header); the stiffness of every study but linear_buckling's K
        def geometric_blocks(forces):
            n_xx, n_yy, n_xy = forces
            membrane = np.array([[n_xx, n_xy], [n_xy, n_yy]])
            pair = area[:, None, None] * np.einsum('mkd,de,mle->mkl', blocks.gradients, membrane, blocks.gradients)
            geometric = np.zeros((m, 9, 9))
            geometric[:, 0::3, 0::3] = pair
            return geometric

        self._geometric = self._constant_geometric = None   # of the whole prestress, of its constant part
        if any(self.constant_prestress):
            constant = geometric_blocks(self.constant_prestress)
            self._constant_geometric = scipy.sparse.csr_matrix((constant.ravel(), (rows, columns)), shape=shape)
        if any(self.prestress) or self._constant_geometric is not None:
            geometric = geometric_blocks(self.prestress)
            self._geometric = scipy.sparse.csr_matrix((geometric.ravel(), (rows, columns)), shape=shape)
            self.stiffness = scipy.sparse.csr_matrix(((stiffness + geometric).ravel(), (rows, columns)), shape=shape)
        else:
            self.stiffness = self._elastic
        terms = []
        for pressure, factor in self._pressures:
            share = np.repeat((pressure[self.elements] * area / 3.0)[:, None], 3, axis=1)
            terms.append((scatter_local(self.n_dofs, COMPONENTS * corners, share), factor))
        for node, factor in self._point_forces:
            unit = np.zeros(self.n_dofs)
            unit[COMPONENTS * node] = 1.0
            terms.append((unit, factor))
        for factor in self._base_accelerations:
            terms.append((base_acceleration_load(self.mass, 0, COMPONENTS, self._label()), factor))
        self._load_terms = terms
        self._coupled.bind(self.elements, corners, area, self.n_dofs)
        used = np.zeros(self.n_points, dtype=bool)
        used[corners.ravel()] = True
        self._unused = np.repeat(~used, COMPONENTS)   # off-plate nodes: held at 0 (no element touches them)
        self._static_factor = None
        if self.film is not None:
            self.film.bound = False
        if self.dynamics is not None:
            if np.any(~(self._surface_density > 0.0)):
                raise ValueError(f'{self._label()}: dynamics ({self.time_integration}) needs rho > 0 on every plate '
                                 'element')
            self.dynamics.label = self._label()
            self.dynamics.bind(self.stiffness, self.mass, self._free())
        self._a = None   # a re-assembly restarts the dynamics from the current (u, v) at rest acceleration
        self._outputs = self._layer_outputs = None
        self._dirty = False

    def _note_approximate_section(self, section):
        if section.unsymmetric:
            model_check_of(self.domain).warn(
                f'{self._label()}: the layers have no common neutral plane (an unsymmetric stack of unlike Poisson '
                'ratios or directions)', 'the plate has no in-plane displacements and takes the reduced bending '
                'stiffness D - B A^-1 B, exact only where the curvature is uniform; the shell type solves the in-plane '
                'motion', key=(self.name, 'reduced stiffness'))

    def _free(self):
        return np.flatnonzero(~(self.held | self._unused))

    def _check_rigid_motions(self):
        """ValueError naming a rigid motion (w = t_z + omega_x y - omega_y x, beta_x = omega_y, beta_y = -omega_x:
        beta = -grad w) the supports leave free on a connected part (plate_shell_dynamics.check_rigid_motions; motion
        coordinates (t_z, omega_x s, omega_y s)); the dynamics and eigen solves allow free bodies."""
        def rows(relative, component):
            motion = np.zeros((component.size, 3))
            deflection = component == 0
            motion[deflection] = np.stack([np.ones(int(deflection.sum())), relative[deflection, 1],
                                           -relative[deflection, 0]], axis=1)
            motion[component == 1, 2] = 1.0
            motion[component == 2, 1] = -1.0
            return motion

        corners = self._element_dofs[:, ::COMPONENTS] // COMPONENTS
        points = np.asarray(self.domain.mesh.points, dtype=np.float64)
        positions = np.column_stack([points[:, 0], points[:, 1], np.zeros(len(points))])
        check_rigid_motions(self._label(), positions, corners, self.held.reshape(-1, COMPONENTS), rows,
                            np.eye(6)[[2, 3, 4]], 'w held on a line with the rotation about it, on two lines, or at '
                            'three points not in a line')

    def _external(self, t) -> np.ndarray:
        """Load vector (n_dofs,) at time t, the coupled loads as last injected."""
        loads = np.zeros(self.n_dofs)
        for vector, factor in self._load_terms:
            loads += float(factor(t)) * vector
        coupled = self._coupled.vector()
        if coupled is not None:
            loads += coupled
        if self.layers:
            self._conditions = self.layers.conditions(t)
            moment = self._section.plate_initial_moment(self._conditions, self.prestress)
            self._initial_load = self._moment_load(moment)
            loads += self._initial_load
        return loads

    def _moment_load(self, moment) -> np.ndarray:
        """-int B^T M dA (n_dofs,) of an initial moment (m, 3)."""
        local = -self._area[:, None] * np.einsum('mai,ma->mi', self._bending, moment)
        return scatter_local(self.n_dofs, self._element_dofs, local)

    # --- solves -------------------------------------------------------------------

    def _static_solve(self, t=0.0, dt=None):
        """K u = f(t) with the supports held (one kept factor of K_ff: quasi-static steps reuse it); reactions. With a
        fluid film the coupled solve of plate_film (dt: the step that ends at t, None stationary)."""
        if self._dirty:
            self._assemble()
        loads = self._external(t)
        if self.film is not None:
            if not self.film.bound:
                self._check_rigid_motions()
                self.film.bind(self.stiffness, self._free())
            solution = self.film.solve(loads, t, dt, self._u)
            self._take_static(solution, loads + self.film.load)
            return
        free = self._free()
        if self._static_factor is None:
            self._check_rigid_motions()
            self._static_factor = host_superlu(restrict(self.stiffness, free), self._label(),
                                               'plate stiffness (hold w on a line or at three points not in a line; '
                                               'a compressive prestress at or beyond buckling)',
                                               model_check_of(self.domain))
            self.n_static_factorizations += 1
        solution = np.zeros(self.n_dofs)
        solution[free] = host_solve(self._static_factor, loads[free], self._label())
        self._take_static(solution, loads)

    def _take_static(self, solution, loads):
        """The static state `solution` under every load on the plate: state, reactions, shown fields."""
        self._u = solution
        self._v = np.zeros(self.n_dofs)
        self._a = None
        self._reaction = self.stiffness @ solution - loads
        self.n_static_solves += 1
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(solution, self._v)

    def _dynamic_step(self, start, end):
        """One generalised-alpha / Newmark step [start, end] (plate_shell_dynamics); the first starts from the initial
        values at rest acceleration (held dofs 0)."""
        dynamics = self.dynamics
        if self._a is None:
            fixed = self.held | self._unused
            self._u[fixed] = 0.0
            self._v[fixed] = 0.0
            self._loads0 = self._external(start)
            self._a = dynamics.initial_acceleration(self._u, self._v, self._loads0)
        loads1 = self._external(end)
        u1, v1, a1 = dynamics.step(self._u, self._v, self._a, self._loads0, loads1, end - start)
        self._u, self._v, self._a, self._loads0 = u1, v1, a1, loads1
        self._reaction = dynamics.reaction(u1, v1, a1, loads1)
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(u1, v1)

    def solve_eigenfrequencies(self, n_resonances):
        """PlateEigenSolve of the n_resonances modes nearest target_frequency (shift-invert eigsh of K - omega^2 M on
        the free dofs: plate_shell_dynamics.shift_invert_modes); mode 1 shown."""
        self._leave_out_film('natural frequencies')
        if self._dirty:
            self._assemble()
        if np.any(~(self._surface_density > 0.0)):
            raise ValueError(f'{self._label()}: an eigenfrequency solve needs rho > 0 on every plate element')
        count = int(n_resonances)
        free = self._free()
        if not 1 <= count < free.size:
            raise ValueError(f'{self._label()}: n_resonances must lie in [1, {free.size - 1}], got {n_resonances!r}')
        started = time.perf_counter()
        shift = (2.0 * math.pi * self.target_frequency) ** 2
        cause = 'a rigid motion the supports leave' + (
            ' or a prestress at or beyond the buckling load' if self._geometric is not None else '')
        values, vectors = shift_invert_modes(restrict(self.stiffness, free), restrict(self.mass, free), count, shift,
                                             self._label(), cause, model_check_of(self.domain))
        resonances = []
        for index in range(count):
            full = np.zeros(self.n_dofs)
            full[free] = vectors[:, index]
            w = full[0::3]
            peak = int(np.argmax(np.abs(w)))
            if not abs(w[peak]) > 0.0:
                raise ValueError(f'{self._label()}: a mode without deflection')
            omega = math.sqrt(float(values[index]))
            resonances.append(PlateResonance(omega / (2.0 * math.pi), omega, full / w[peak]))
        self.eigen_solve = PlateEigenSolve(resonances, {
            'n_requested': count, 'n_free': int(free.size), 'target_frequency': self.target_frequency,
            'eigen_seconds': time.perf_counter() - started, 'warnings': []})
        self.n_eigen_solves += 1
        self._solved = True
        self.select_resonance(1)
        return self.eigen_solve

    # --- frequency response (plate_shell_response) ----------------------------------

    def _response_operators(self) -> tuple:
        """(K with the prestress, L, f): the loads and layer voltages at t = 0 as amplitudes."""
        if self.film is not None:
            raise ValueError(f'{self._label()}: a frequency response cannot include the fluid film (the inertia of the '
                             'fluid is not modelled): remove the fluid_film features')
        load = np.zeros(self.n_dofs)
        for vector, factor in self._load_terms:
            load += float(factor(0.0)) * vector
        coupled = self._coupled.vector()
        if coupled is not None:
            load += coupled
        if self.layers:
            load += self._moment_load(self._section.plate_initial_moment(self.layers.drive_conditions(0.0),
                                                                         self.prestress))
        return self.stiffness, self._loss_stiffness(), load

    def _loss_stiffness(self):
        """Loss operator L (n_dofs, n_dofs) of the loss factors, None without one."""
        import scipy.sparse
        drawn = element_loss_factors(self.domain.materials, self.elements)
        points = np.asarray(self.domain.mesh.points, dtype=np.float64)[self._element_dofs[:, ::COMPONENTS]
                                                                       // COMPONENTS]
        if self.layers:
            section = self._section.loss_section(np.zeros(len(self.elements)) if drawn is None else drawn)
            if section is None:
                return None
            modulus, shear = section.reduced, section.shear
        elif drawn is None:
            return None
        else:
            modulus, shear = drawn[:, None, None] * self._modulus, drawn * self._shear
        blocks = mitc3_blocks(points, None, shear, None, self._label(), modulus=modulus).stiffness
        rows, columns = np.repeat(self._element_dofs, 9, axis=1).ravel(), np.tile(self._element_dofs, (1, 9)).ravel()
        return scipy.sparse.csr_matrix((blocks.ravel(), (rows, columns)), shape=(self.n_dofs, self.n_dofs))

    def _show_response(self, displacement, omega, frequency):
        """The response u (n_dofs,) complex as shown state: its real part, the velocity Re(j omega u) and the drive's
        initial stress; the imaginary part kept in shown_response."""
        self._solved = True
        self.selected_resonance = self.selected_buckling_mode = None
        self._show(displacement.real.copy(), -omega * displacement.imag)
        self._shown_conditions = self.layers.drive_conditions(0.0) if self.layers else None
        self.shown_response = ShownResponse(frequency, displacement.imag.copy())

    def _response_charge(self, name, displacement) -> complex:
        conditions = self.layers.drive_conditions(0.0)
        real, imaginary = (self._section.layer_charge(name, *self._layer_strains(part, given), given, self._area)[0]
                           for part, given in ((displacement.real, conditions), (displacement.imag, None)))
        return complex(real, imaginary)

    def _layer_strains(self, displacement, conditions) -> tuple:
        """(eps0, kappa) (m, 3) of a displacement under the initial stress of `conditions` (None: none)."""
        curvature = np.einsum('mai,mi->ma', self._bending, displacement[self._element_dofs])
        return self._section.plate_strain(curvature, conditions, self.prestress), curvature

    def _response_output(self, component) -> np.ndarray:
        """(n_elements,) means of a RESPONSE_FIELD_INFOS field (0 before the first solved frequency)."""
        full = np.zeros(self.domain.n_elements)
        if self.shown_response is not None:
            imaginary = self.shown_response.imaginary
            index = _NODAL[component.rsplit('_', 1)[0]]
            values = np.hypot(self._shown, imaginary) if component == 'w_abs' else imaginary
            full[self.elements] = values[self._element_dofs[:, index::COMPONENTS]].mean(axis=1)
        return full

    def _leave_out_film(self, what):
        """Refusal (overridable) of a solve that does not see the fluid film."""
        if self.film is not None:
            validated_check(self.domain).refuse(f'{self._label()}: the {what} do not include the fluid film',
                                                FILM_IGNORED)

    def select_resonance(self, number):
        if self.eigen_solve is None or not 1 <= int(number) <= len(self.eigen_solve.resonances):
            raise ValueError(f'{self._label()}: no resonance {number}')
        self.selected_resonance = int(number)
        self.selected_buckling_mode = None
        self._show(self.eigen_solve.resonances[number - 1].displacement, None)

    def mode_surface(self):
        """structural_modes.ModeSurface of the plate: a closed slab of the plate thickness around z = 0, under layers
        between the underside and the upper side of each stack."""
        from .structural_modes import slab_surface
        mesh = self.domain.mesh
        plane = np.asarray(mesh.points, dtype=np.float64)
        points = np.column_stack([plane, np.zeros(len(plane))])
        section, neutral = self._section, 0.0
        if section is None:
            below = above = 0.5 * self.thickness
            density = np.asarray(to_host(self.domain.materials.rho), dtype=np.float64).reshape(-1)[self.elements]
        else:
            below, above, density = -section.bottom, section.bottom + section.height, section.mass[0] / section.height
            neutral = section.neutral_height

        def mid_motion(vector):
            w, beta_x, beta_y = vector.reshape(-1, COMPONENTS).T
            zero = np.zeros_like(w)
            return np.stack([zero, zero, w], axis=1), np.stack([-beta_y, beta_x, zero], axis=1)   # u = z beta
        corners = mesh.triangles[self.elements][:, :3].astype(np.int64)
        return slab_surface(points, np.broadcast_to([0.0, 0.0, 1.0], (*corners.shape, 3)), corners, below, above,
                            density, (points.min(axis=0), points.max(axis=0)), mid_motion, neutral=neutral)

    def solve_buckling(self, n_modes):
        """BucklingSolve of the prestress (module header): the smallest positive lambda of (K + lambda K_sigma) phi =
        0 (-K_sigma phi = mu K phi, lambda = 1 / mu: ARPACK regular mode, 'LA', K^-1 by one LU of the symmetrically
        scaled elastic K_ff); shapes at a peak |w| of 1 m; mode 1 shown. constant_prestress: its K_sigma joins K, lambda
        multiplies the rest (buckling_loads)."""

        from ...fem.line_fem import _equilibration, _scaled
        self._leave_out_film('buckling loads')
        count = int(n_modes)
        if count < 1:
            raise ValueError(f'{self._label()}: n_modes must be >= 1, got {n_modes!r}')
        if self._dirty:
            self._assemble()
        if self._geometric is None:
            raise ValueError(f'{self._label()}: linear buckling needs an in-plane prestress (prestress_n_xx, _n_yy or '
                             '_n_xy != 0)')
        started = time.perf_counter()
        self._check_rigid_motions()
        free = self._free()
        wanted = min(count, free.size - 1)
        elastic, geometric, constant = self._elastic, self._geometric, self._constant_geometric
        if constant is not None:
            elastic, geometric = split_pencil(self._label(), elastic, geometric, constant)
        stiffness = restrict(elastic, free)
        scale = _equilibration(stiffness)
        stiffness = _scaled(stiffness, scale).tocsc()
        pencil = _scaled(-restrict(geometric, free), scale)
        factor = host_superlu(stiffness, self._label(), 'plate stiffness (hold w on a line or at three points not in a '
                                                       'line)', model_check_of(self.domain))
        if constant is not None:
            require_stable(self._label(), stiffness, factor.lu)
        factor_seconds = time.perf_counter() - started
        mu, vectors = self_adjoint_pairs(lambda rows: host_solve(factor, pencil @ rows, self._label()),
                                         lambda rows: stiffness @ rows, stiffness.shape[0], wanted, algebraic=True)
        top = float(np.max(np.abs(mu))) if mu.size else 0.0
        positive = np.flatnonzero(mu > MU_FLOOR * top)
        order = positive[np.argsort(-mu[positive])][:count]
        modes = []
        for index in order:
            full = np.zeros(self.n_dofs)
            full[free] = scale * vectors[:, index]
            modes.append(BucklingMode(load_factor=float(1.0 / mu[index]), displacement=self._peak_w(full),
                                      scaled_only=constant is not None))
        warnings = []
        if len(modes) < count:
            warnings.append(f'{len(modes)} of {count} positive buckling load factors found: the prestress is mostly '
                            'tension (the reversed prestress may buckle) or the plate has too few free dofs')
        seconds = time.perf_counter() - started
        self.buckling_solve = BucklingSolve(modes, {
            'n_requested': count, 'n_free': int(free.size), 'eigenvalues_requested': int(wanted),
            'eigenvalues_converged': int(mu.size), 'negative': int(mu.size - positive.size),
            'operator_applications': 0, 'factor_seconds': factor_seconds, 'eigen_seconds': seconds - factor_seconds,
            'wall_seconds': seconds, 'warnings': warnings,
            **({} if constant is None else {'constant_loads': True})})
        self.n_buckling_solves += 1
        self._solved = True
        self.selected_resonance = None
        if modes:
            self.select_buckling_mode(1)
        return self.buckling_solve

    def select_buckling_mode(self, number):
        if self.buckling_solve is None or not 1 <= int(number) <= len(self.buckling_solve.modes):
            raise ValueError(f'{self._label()}: no buckling mode {number}')
        self.selected_buckling_mode = int(number)
        self.selected_resonance = None
        self._show(self.buckling_solve.modes[number - 1].displacement, None)

    def _peak_w(self, full):
        """full / w at the node of the peak |w| (that w becomes 1 m)."""
        w = full[0::COMPONENTS]
        peak = int(np.argmax(np.abs(w)))
        if not abs(w[peak]) > 0.0:
            raise ValueError(f'{self._label()}: a mode without deflection')
        return full / w[peak]

    # --- outputs ------------------------------------------------------------------

    def _show(self, displacement, velocity):
        """Show a displacement over every dof and its velocity (None: 0, e.g. a mode shape)."""
        self._shown = displacement
        self._shown_v = np.zeros(self.n_dofs) if velocity is None else velocity
        self._shown_conditions = None if velocity is None else self._conditions
        self._outputs = self._layer_outputs = self.shown_response = None

    def _ensure_outputs(self) -> dict:
        """{field: (n_elements,) values}: element means of w and the rotations, the constant moments and the shear
        force at the centroid (0 off the plate)."""
        if self._outputs is None:
            if self.elements is None:
                raise RuntimeError(f'{self._label()}: not assembled yet')
            local = self._shown[self._element_dofs]                     # (m, 9)
            moments = np.einsum('mab,mbi,mi->ma', self._modulus, self._bending, local)
            shear_strain = np.einsum('mqdi,mi->md', self._shear_strain, local)
            if self.layers:
                shear = np.einsum('mde,me->md', self._shear, shear_strain) / 3.0
                if self._shown_conditions is not None:
                    moments = moments + self._section.plate_initial_moment(self._shown_conditions, self.prestress)
            else:
                shear = self._shear[:, None] * shear_strain / 3.0
            columns = {'w': local[:, 0::3].mean(axis=1), 'rotation_x': local[:, 1::3].mean(axis=1),
                       'rotation_y': local[:, 2::3].mean(axis=1), 'moment_xx': moments[:, 0],
                       'moment_yy': moments[:, 1], 'moment_xy': moments[:, 2], 'shear_x': shear[:, 0],
                       'shear_y': shear[:, 1],
                       'velocity_w': self._shown_v[self._element_dofs[:, 0::3]].mean(axis=1)}
            outputs = {}
            for name, values in columns.items():
                full = np.zeros(self.domain.n_elements)
                full[self.elements] = values
                outputs[name] = full
            self._outputs = outputs
        return self._outputs

    def error_indicator(self):
        """eta^2 per mesh element of the shown state for mesh refinement (section_jumps: jumps of the edge moment and
        shear force); ValueError for a mode shape or without a solve."""
        from .section_jumps import plate_indicator
        return plate_indicator(self)

    # --- layered sections ---------------------------------------------------------

    def section_state(self) -> tuple:
        """(eps0, kappa) (m, 3) of the shown state on the plate elements (a mode shape: without the initial stress)."""
        if not self.layers or self._section is None:
            raise ValueError(f'{self._label()}: no layered section (add layer features)')
        return self._layer_strains(self._shown, self._shown_conditions)

    def _element_output(self, component) -> np.ndarray:
        """(n_elements,) values of a field, 0 off the plate."""
        if component in FILM_FIELD_INFOS:
            return self.film.element_output(component)
        if component in RESPONSE_FIELD_INFOS:
            return self._response_output(component)
        if component not in LAYER_FIELD_INFOS:
            return self._ensure_outputs()[component]
        if self._layer_outputs is None:
            fields = self._section.stress_fields(*self.section_state(), self._shown_conditions)
            self._layer_outputs = {}
            for name, values in fields.items():
                full = np.zeros(self.domain.n_elements)
                full[self.elements] = values
                self._layer_outputs[name] = full
        return self._layer_outputs[component]

    def layer_stress_rows(self, cells) -> list:
        """LaminateSection.stress_rows of the shown state over the mesh elements `cells` (n_elements,) bool."""
        strain, curvature = self.section_state()
        return self._section.stress_rows(strain, curvature, self._shown_conditions, self._area, cells[self.elements])

    def layer_charge(self, name) -> dict:
        """Charge, capacitances and open-circuit voltage of a piezoelectric layer in the last static solve or time step
        (laminate.py); the free capacitance and open-circuit voltage only of a static state (kept factor of K)."""
        if not self._solved or self._conditions is None:
            raise ValueError(f"layer '{name}': not solved yet")
        section = self._section
        charge, blocked, voltage = section.layer_charge(name, *self._layer_strains(self._u, self._conditions),
                                                        self._conditions, self._area)
        result = {'voltage': voltage, 'charge': charge, 'capacitance_blocked': blocked}
        if self._static_factor is not None:
            force, moment = section.unit_voltage(name)
            moment = moment - np.einsum('mij,mj->mi', np.swapaxes(section.neutral, 1, 2), force)
            free, unit = self._free(), np.zeros(self.n_dofs)
            unit[free] = host_solve(self._static_factor, self._moment_load(moment)[free], self._label())
            strain, curvature = self._layer_strains(unit, None)
            strain = strain - np.einsum('mij,mj->mi', section.compliance, force)
            result['capacitance'] = blocked + section.layer_charge(name, strain, curvature, None, self._area)[0]
            result['open_circuit_voltage'] = voltage - charge / result['capacitance']
        return result

    def curvature(self, cells) -> dict:
        """laminate.curvature_fit of the shown deflection over the nodes of the mesh elements `cells` (n_elements,)."""
        corners = self.domain.mesh.triangles[self.elements[cells[self.elements]]][:, :3]
        if not corners.size:
            raise ValueError(f'{self._label()}: the curvature fit selects no plate element')
        nodes = np.unique(corners)
        return curvature_fit(np.asarray(self.domain.mesh.points, dtype=np.float64)[nodes],
                             self._shown[COMPONENTS * nodes])

    def fem_field(self, component) -> tuple:
        """(P0 DofMap, per-element values) of a component."""
        from ...fem.dofs import lagrange_dofs
        if (component not in FIELD_INFOS and component not in RESPONSE_FIELD_INFOS
                and not (self.layers and component in LAYER_FIELD_INFOS)
                and not (self.film is not None and component in FILM_FIELD_INFOS)):
            raise ValueError(f"{self._label()} has no field '{component}'")
        if self._element_map is None:
            self._element_map = lagrange_dofs(self.domain.mesh, 0)
        return self._element_map, self._element_output(component)

    def section_columns(self) -> tuple:
        """(stiffnesses, initial resultants): the arrays per plate element in which two sections differ."""
        stiffnesses, section = [self._modulus, self._shear], self._section
        if section is None:
            return stiffnesses, []
        return ([*stiffnesses, section.membrane, section.coupling, section.height],
                [] if self._shown_conditions is None else section.initial_resultants(self._shown_conditions))

    def value_at_node(self, node, component) -> float:
        """w, the rotations and velocity_w: the nodal value; moments, shear and layer stresses: the mean over the plate
        elements at the node, on a line where the section changes those of one side (section_side_value)."""
        index = _NODAL.get(component)
        if index is not None:
            return float(self._shown[COMPONENTS * node + index])
        if component == 'velocity_w':
            return float(self._shown_v[COMPONENTS * node])
        if component in FILM_FIELD_INFOS:
            if self.film is None:
                raise ValueError(f"{self._label()}: '{component}' needs a fluid_film")
            return self.film.value_at_node(node, component)
        corners = self.domain.mesh.triangles[self.elements][:, :3]
        touching = np.flatnonzero(np.any(corners == node, axis=1))
        if not touching.size:
            raise ValueError(f'{self._label()}: probe node {node} touches no plate element')
        values = self._element_output(component)[self.elements[touching]]
        sided = section_side_value(self, component, node, corners[touching], values, touching)
        return float(values.mean()) if sided is None else sided

    def _record_probes(self, t, replace_same_time):
        record_reactions(self, t)
        for probe, node in self.probes:
            probe.record_value(np.float32(self.value_at_node(node, probe.field_component)), t, replace_same_time)
        if self.film is not None:
            self.film.record(t, replace_same_time)
        if self.energy_monitors:
            record_energy_monitors(self.energy_monitors, self.energies(), t, replace_same_time)
