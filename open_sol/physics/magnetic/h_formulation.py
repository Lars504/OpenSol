"""magnetic_fields_h_transient (MagneticHTransientFEMPhysics): the 2D planar H formulation of time-domain magnetics on a
triangle mesh, for superconductors (E-J power law) and conductors carrying prescribed transport currents.

Unknowns: the in-plane H = (H_x, H_y) on lowest-order Nedelec (Whitney) edges of the window triangles, one circulation
h_e per edge (fem.dofs.nedelec_dofs degree 1, along the lower -> higher node); J_z = curl_z H is constant per element,
J_K = (1 / |K|) sum_k s_k h_k (s_k the mesh edge_signs, ccw). Equation: mu dH/dt + curl(E_z(J_z)) = 0 with E = rho(J) J
per element: superconductors E = E_c (|J| / J_c)^n sign(J) (Kim J_c(B) = J_c0 / (1 + |B| / B_0) at the element-mean B
of the step start: one step lag), normal conductors E = J / sigma_dc (the sigma_dc_xx array is the out-of-plane
conductivity), every other element (air, iron, insulators) E = rho_air J with the air_resistivity setting (default
1 Ohm m: the usual floor; its eddy time mu0 L^2 / rho_air is far below any step, and it keeps the curl-curl term
definite, so the factor is SPD). mu = mu0 mu_dc_xx / mu_dc_yy (linear, diagonal) in the Whitney mass.

Per step (backward Euler, or variable BDF2 dH/dt ~ (c0 h - hist) / dt, core.time_stepping) the field minimises the
convex Phi(h) = (c0 / 2 dt) h^T M h - h^T M hist / dt + sum_K |K| U(J_K) (U' = E) over the free edges subject to the
transport constraints C_c^T h = I_c(t) (C_c: the element curl signs summed over conductor c, +-1 on its boundary
edges: the circulation of H around it). Newton with one Lagrange multiplier per conductor (Schur complement on the
SPD tangent: Z = K^-1 C, S = C^T Z, lambda = S^-1 (C^T u - g), dh = u - Z lambda; one real LDL^T per iteration
through the 'linear' sparse_direct role, held rows replaced by the identity), the dE/dJ tangent scalar per element. The
first iteration of a step lifts the field onto the new currents (h += Z S^-1 (I - C^T h)). Line search: the exact
minimum of the convex Phi along dh (safeguarded 1D Newton on dPhi/dalpha, steps up to ALPHA_MAX: the slow side of a
steep power law is accelerated). Converged when the full Newton step is <= nonlinear_tolerance x max |h|. A failure
(iteration limit, no descent, a non-finite law) raises FieldNotConverged and the step is retaken shorter
(StepController.newton_failed). A linear model (no superconductor) solves once per step and keeps its factor while
c0 / dt holds. adaptive_time_step: bdf_local_error of h (rtol time_tolerance, atol rtol x the peak |h|).

Boundary (outer window edges): faces without a feature hold H_t = the applied field: B0 / mu0 f(t) of an
external_field (exact edge circulation (B0 / mu0) . (p_hi - p_lo)) plus per transport conductor the field of a line
current I_c(t) at its area centroid (exact circulation I_c d_theta / 2 pi): every held outer loop then circles exactly
sum I_c, the air carries no net current. perfect_magnetic_conductor faces hold H_t = 0, magnetic_insulation faces are
natural (E_z = 0: B_n stays 0). A nonzero transport current needs every outer face at the default (ValueError at the
build); with every face held the applied profile must close (its circulation 0). Mirror planes, axisymmetric models
and model mirror faces are refused.

Energy per accepted step (per depth, x thickness in the scalars): input = dt (-sum lambda_c I_c + h_held^T R_held),
loss = dt sum |K| E J, magnetic W = (1/2) h^T M h, numerical dissipation h^T M (c0 h - hist) - dW (backward Euler:
(1/2) dh^T M dh); energy_balance_error = input - W - loss - dissipation (the Newton residual outside span C). The
transport voltage V_c = -lambda_c x thickness (lambda_c the least-squares multiplier of the converged residual), its
power V I."""
import math
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, MU0, TRIANGLE_MESH
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver
from ...core.time_stepping import (BDF_SCHEMES, LAND_FRACTION, StepController, bdf_coefficients, bdf_local_error,
                                   error_norm)
from ...fem.assembly import blocks_csr, scatter_local
from ...fem.diffusion import window_face_edges
from ...fem.dofs import lagrange_dofs, nedelec_dofs
from ...fem.renderer import FEMFieldRenderer
from ...solvers.sparse_direct import SparseDirectSolver
from .circuit import RecycledFactor
from .materials import MAGNETIC_AC_SCHEMA
from .renderer import MAGNETIC_H_FIELD_INFOS
from .superconductor import SuperconductorRegion, cycle_energy
from .waveforms import as_waveform, common_period, waveform_value

H_FIELD_NAMES = ('B_x', 'B_y', 'B_abs', 'H_x', 'H_y', 'J_z', 'E_z', 'q_loss', 'J_ratio')
H_PROBE_COMPONENTS = ('B_abs', 'B_x', 'B_y', 'H_x', 'H_y', 'J_z', 'E_z', 'q_loss', 'J_ratio')
H_TIME_SCHEMES = BDF_SCHEMES                 # ('backward_euler', 'bdf2')
DEFAULT_AIR_RESISTIVITY = 1.0                # Ohm m (= definition_h)
DEFAULT_TIME_TOLERANCE = 1e-3                # = physics.circuit_feature.DEFAULT_TIME_TOLERANCE
ALPHA_MAX = 64.0                             # longest line-search step / Newton step
LINE_SEARCH_TOLERANCE = 1e-2                 # |dPhi/dalpha| / |dPhi/dalpha(0)| that ends the line search
LINE_SEARCH_ITERATIONS = 60
MAX_STEP_ATTEMPTS = 100_000                  # step attempts per step() call
CLOSURE_TOLERANCE = 1e-9                     # circulation of a closed held profile / its sum of |values|
FACES = ('x_lo', 'x_hi', 'y_lo', 'y_hi')
ENERGY_NAMES = ('input_energy', 'magnetic_energy', 'loss_energy', 'loss_power', 'numerical_dissipation')
# local Whitney edge k runs from node A[k] to node B[k] (fem.mesh: local edge k = nodes (k + 1, k + 2))
_A, _B = np.array([1, 2, 0]), np.array([2, 0, 1])

# An attempted step (_attempt -> _accept): end time, dt, the converged h, history (w_n h_n + w_prev h_n-1), c0 / dt,
# element J and E, the conductor currents and multipliers, the held reaction power h_held^T R_held, Newton iterations
_HStep = namedtuple('_HStep', 'time dt values history scale current field currents multipliers held_power iterations')


class FieldNotConverged(RuntimeError):
    """The Newton loop of one H-formulation step failed (the step is retaken shorter)."""


@dataclass(eq=False)
class HExternalField:
    """Uniform applied flux density (B_x, B_y) [T] x waveform, held as H_t = B / mu0 on the default outer faces."""
    name: str
    flux: tuple
    waveform: object

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, 0.0, 0.0, time)


@dataclass(eq=False)
class TransportConductor:
    """One 'conductor' feature: a net current amplitude x waveform through its (parallel) domains, held by a Lagrange
    multiplier on the circulation of H around them; its records (per depth: x thickness at the scalars)."""
    name: str
    mask: np.ndarray                 # host bool (n_elements,)
    amplitude: float                 # A (0: isolated, no net current)
    waveform: object
    positions: np.ndarray = None     # positions among the window elements (build)
    column: np.ndarray = None        # C_c (n_dofs,)
    centre: tuple = None             # area centroid [m]
    current: float = 0.0             # I of the latest step [A]
    multiplier: float = 0.0          # lambda [V/m] of the latest step
    loss: float = 0.0                # int E . J dA of the latest step [W/m]
    energy: float = 0.0
    times: list = field(default_factory=list)
    energies: list = field(default_factory=list)

    def prescribed(self, time) -> float:
        return waveform_value(self.waveform, self.amplitude, 0.0, 0.0, time)

    def clear(self) -> None:
        self.current = self.multiplier = self.loss = self.energy = 0.0
        self.times.clear()
        self.energies.clear()

    def record(self, time, loss, energy_step) -> None:
        self.loss = loss
        self.energy += energy_step
        self.times.append(time)
        self.energies.append(self.energy)

    def cycle_loss(self, period) -> float:
        return cycle_energy(self.times, self.energies, period)


class MagneticHTransientFEMPhysics(PhysicsSolver):
    """Transient planar H formulation on a fem.domain.TriangleDomain (Whitney edges of the window elements; held outer
    edges: the applied field, perfect magnetic conductor faces 0; magnetic insulation faces natural)."""

    name = 'magnetic'
    type_label = 'magnetic_fields_h_transient'
    material_schema = dict(MAGNETIC_AC_SCHEMA)

    def __init__(self, domain, time_step: float, thickness: float = 1.0,
                 air_resistivity: float = DEFAULT_AIR_RESISTIVITY, nonlinear_tolerance: float = 1e-6,
                 nonlinear_max_iterations: int = 50, host_solver=None, time_scheme='backward_euler',
                 adaptive_time_step=False, time_tolerance=DEFAULT_TIME_TOLERANCE):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        if not (math.isfinite(thickness) and thickness > 0.0):
            raise ValueError(f'{self.type_label}: thickness must be finite and > 0 m, got {thickness}')
        if not (math.isfinite(air_resistivity) and air_resistivity > 0.0):
            raise ValueError(f'{self.type_label}: air_resistivity must be finite and > 0 Ohm m, got {air_resistivity}')
        if not (nonlinear_tolerance > 0.0 and int(nonlinear_max_iterations) >= 1):
            raise ValueError(f'{self.type_label}: needs nonlinear_tolerance > 0 and nonlinear_max_iterations >= 1')
        if time_scheme not in H_TIME_SCHEMES:
            raise ValueError(f'{self.type_label}: time_scheme must be one of {H_TIME_SCHEMES}, got {time_scheme!r}')
        if not 0.0 < time_tolerance <= 0.1:
            raise ValueError(f'{self.type_label}: time_tolerance must be in (0, 0.1], got {time_tolerance}')
        self.time_step = float(time_step)
        self.thickness = float(thickness)
        self.air_resistivity = float(air_resistivity)
        self.tolerance = float(nonlinear_tolerance)
        self.max_iterations = int(nonlinear_max_iterations)
        self.time_scheme = time_scheme
        self.adaptive_time_step = bool(adaptive_time_step)
        self.time_tolerance = float(time_tolerance)
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        self._factor = RecycledFactor(self.host_solver, real=True)
        self._revision = 0
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Dof map, element geometry and Whitney blocks, outer edges; clears the features and probes; rest state."""
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{self.type_label} runs on triangle meshes, got {domain.grid_kind!r}')
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        self.window = np.asarray(mesh.pml_faces == 0, dtype=bool)
        if not self.window.any():
            raise ValueError(f'{self.type_label}: the mesh has no window element')
        self.elements = np.flatnonzero(self.window)
        self.dofs = nedelec_dofs(mesh, 1, elements=self.window)
        self.element_map = lagrange_dofs(mesh, 0)
        self._geometry()
        self._outer_dofs = self.dofs.edge_dofs(self.dofs.boundary_edges())
        self._face_dofs = {face: self.dofs.edge_dofs(window_face_edges(mesh, face)) for face in FACES}
        on_faces = np.unique(np.concatenate(list(self._face_dofs.values())))
        stray = np.setdiff1d(self._outer_dofs, on_faces)
        if stray.size:
            raise ValueError(f'{self._label()}: {stray.size} outer window edges lie on no outer face (a hole in the '
                             'window): the H formulation needs one outer boundary')
        self._insulated = np.zeros(self.dofs.n_dofs, dtype=bool)   # natural outer edges (magnetic insulation)
        self._pmc = np.zeros(self.dofs.n_dofs, dtype=bool)         # held at 0 (perfect magnetic conductor)
        self.superconductors, self.conductors, self.probes = [], [], []
        self.external = None
        self._built = False
        self._linear_key = None       # (c0 / dt, operator, revision) of the kept factor of a linear model
        self._response_cache = None   # (revision, Z rows, S) of the conductor responses
        self._controller = None
        self._history = []            # [(t, h)] newest first since the last restart (up to 4)
        self._rest()

    def _rest(self) -> None:
        n_elements = self.window.size
        self.values = np.zeros(self.dofs.n_dofs)
        self.time = 0.0
        self.n_steps = 0
        self._newton_iterations = 0
        self._line_search_evaluations = 0
        self._peak = 0.0              # largest |h| of the accepted steps (adaptive atol)
        self._energies = {name: 0.0 for name in ENERGY_NAMES}
        self._mean_flux = np.zeros((self.elements.size, 2))   # element-mean B of the latest step (Kim J_c)
        self._element_current = np.zeros(self.elements.size)
        self._element_values = {name: np.zeros(n_elements) for name in H_FIELD_NAMES}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in H_FIELD_NAMES}
        self._controller = None
        self._history = []
        for region in (*self.superconductors, *self.conductors):
            region.clear()

    def finalize(self) -> None:
        """Materials, regions, held edges and conductor constraints now (bad inputs fail before the first step)."""
        self._build()

    def materials_changed(self, names) -> None:
        if set(names) & set(self.material_schema):
            self._built = False
            self._linear_key = None

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to rest at t = 0 and the probe series cleared."""
        for probe, *_ in self.probes:
            probe.clear()
        self._rest()
        self._linear_key = None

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

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx'):
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def renderer(self):
        def label():
            return f't = {self.time:.4g} s, step {self.n_steps}'
        return FEMFieldRenderer(self, 'magnetic', MAGNETIC_H_FIELD_INFOS, label)

    @property
    def n_solves(self) -> int:
        return self.n_steps

    def scalars(self) -> dict:
        """Energies [J] (input_energy, magnetic_energy, loss_energy, numerical_dissipation, energy_balance_error),
        loss_power [W] of the latest step; per superconductor / conductor <name>_loss [W], _energy [J], _cycle_loss [J]
        (the last whole common drive period), _magnetization_x / _y [A/m] (the area mean of (y - y_c) J, -(x - x_c) J
        about its centroid); per conductor _current [A] and _voltage [V] (-lambda x thickness). All for the thickness;
        {} before a step."""
        if self.n_steps == 0:
            return {}
        depth = self.thickness
        values = {name: depth * value for name, value in self._energies.items()}
        values['energy_balance_error'] = (values['input_energy'] - values['magnetic_energy'] - values['loss_energy']
                                          - values['numerical_dissipation'])
        period = common_period(self._drive_waveforms())
        for region in (*self.superconductors, *self.conductors):
            magnetisation = self._magnetisation(region.positions)
            values.update({f'{region.name}_loss': depth * region.loss, f'{region.name}_energy': depth * region.energy,
                           f'{region.name}_cycle_loss': depth * region.cycle_loss(period),
                           f'{region.name}_magnetization_x': magnetisation[0],
                           f'{region.name}_magnetization_y': magnetisation[1]})
        for conductor in self.conductors:
            values[f'{conductor.name}_current'] = conductor.current
            values[f'{conductor.name}_voltage'] = -conductor.multiplier * depth
        return values

    def work_counters(self) -> dict:
        counters = {'solves': self.n_steps, 'newton_iterations': self._newton_iterations,
                    'line_search_evaluations': self._line_search_evaluations}
        if self._controller is not None:
            counters.update({f'sub_step_{name}': value for name, value in self._controller.counters().items()})
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def fem_field(self, component) -> tuple:
        """(P0 DofMap, host values per mesh element)."""
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)),
                                                dtype=np.float64).reshape(-1)
        raise KeyError(f"{self._label()} has no field '{component}'")

    def solution_state(self, materials=False) -> dict:
        state = {'values': self.values.copy(), 'time': self.time, 'n_steps': self.n_steps, 'peak': self._peak,
                 'energies': dict(self._energies), 'mean_flux': self._mean_flux.copy(),
                 'element_current': self._element_current.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'regions': [(region.loss, region.energy, list(region.times), list(region.energies))
                             for region in (*self.superconductors, *self.conductors)],
                 'conductors': [(conductor.current, conductor.multiplier) for conductor in self.conductors]}
        if materials:
            state['materials'] = {name: np.asarray(to_host(getattr(self.domain.materials, name))).copy()
                                  for name in ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx')}
        return state

    def restore_solution(self, state) -> None:
        """The saved step; the time scheme restarts by backward Euler from it."""
        regions = (*self.superconductors, *self.conductors)
        if len(state['regions']) != len(regions) or state['values'].shape != self.values.shape:
            raise ValueError(f'{self._label()}: the saved state and this run differ in their dofs or regions')
        self.values = state['values'].copy()
        self.time, self.n_steps, self._peak = state['time'], state['n_steps'], state['peak']
        self._energies = dict(state['energies'])
        self._mean_flux = state['mean_flux'].copy()
        self._element_current = state['element_current'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        for region, (loss, energy, times, energies) in zip(regions, state['regions']):
            region.loss, region.energy, region.times, region.energies = loss, energy, list(times), list(energies)
        for conductor, (current, multiplier) in zip(self.conductors, state['conductors']):
            conductor.current, conductor.multiplier = current, multiplier
        if 'materials' in state:
            for name, values in state['materials'].items():
                getattr(self.domain.materials, name)[...] = self.xp.asarray(values)
            self._built = False
        self._controller = None
        self._history = []
        for name in H_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)

    # --- features -----------------------------------------------------------
    def set_insulation(self, edges) -> None:
        """Magnetic insulation (natural: E_z = 0, B_n stays 0) on outer edges."""
        self._insulated[self._outer(edges, 'magnetic insulation')] = True
        self._built = False

    def set_perfect_magnetic_conductor(self, edges) -> None:
        """H_t = 0 held on outer edges (wins over the applied field there)."""
        self._pmc[self._outer(edges, 'a perfect magnetic conductor')] = True
        self._built = False

    def add_external_field(self, name, B_x, B_y, waveform='sine', frequency=50.0, phase=0.0) -> HExternalField:
        """Uniform applied (B_x, B_y) [T] x waveform on the default outer faces (H_t = B / mu0); one per physics."""
        if self.external is not None:
            raise ValueError(f"{self._label()}: one external_field per physics ('{self.external.name}' exists)")
        flux = (float(B_x), float(B_y))
        if not all(math.isfinite(value) for value in flux):
            raise ValueError(f"{self._label()}: external_field '{name}' needs finite B_x, B_y, got {flux}")
        self.external = HExternalField(name, flux, as_waveform(waveform, frequency, phase))
        self._built = False
        return self.external

    def add_superconductor(self, name, mask, critical_current, power_index=25.0, critical_field=1e-4,
                           kim_field=0.0) -> SuperconductorRegion:
        """E = E_c (|J| / J_c)^n sign(J) over the masked window elements (J_c0 [A/m^2], n, E_c [V/m], Kim B_0 [T], 0:
        J_c independent of B); their materials need sigma_dc = 0, no other superconductor there."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: superconductors are added before the first step')
        region = SuperconductorRegion(name, self._mask(mask, f"superconductor '{name}'"), float(critical_current),
                                      float(power_index), float(critical_field), float(kim_field))
        self.superconductors.append(region)
        self._built = False
        return region

    def add_conductor(self, name, mask, current=0.0, waveform='sine', frequency=50.0, phase=0.0) -> TransportConductor:
        """Net transport current current x waveform [A] along +z through the masked elements (superconducting or
        sigma_dc > 0, in parallel: one voltage), away from the window edge and from other conductors; 0: an isolated
        conductor (no net current)."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: conductors are added before the first step')
        if not math.isfinite(float(current)):
            raise ValueError(f"{self._label()}: conductor '{name}' needs a finite current, got {current}")
        conductor = TransportConductor(name, self._mask(mask, f"conductor '{name}'"), float(current),
                                       as_waveform(waveform, frequency, phase))
        self.conductors.append(conductor)
        self._built = False
        return conductor

    def add_probe_at(self, point, component='B_abs', name=None) -> FieldProbe:
        """Record an H_PROBE_COMPONENTS element value at (x, y) [m] after every step."""
        if component not in H_PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {H_PROBE_COMPONENTS}, got '
                             f'{component!r}')
        location = self.domain.located(np.asarray(point, dtype=np.float64).reshape(-1)[:2].reshape(1, 2)).location
        element = int(location.element[0])
        if element < 0 or not self.window[element]:
            raise ValueError(f'{self._label()}: point {tuple(point)} lies outside the window elements')
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, name or f'probe_{len(self.probes)}'))
        return probe

    # --- build ----------------------------------------------------------------
    def _geometry(self) -> None:
        """Per window element: area, barycentric gradients, edge signs, the unit-mu Whitney masses along x and y
        (global orientation), the curl weights s / |K| and the element-mean operator of H."""
        mesh = self.domain.mesh
        corners = mesh.points[mesh.triangles[self.elements]].astype(np.float64)   # (m, 3, 2), ccw
        edge_a, edge_b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        area = 0.5 * (edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])
        if not np.all(area > 0.0):
            raise ValueError(f'{self._label()}: {int((area <= 0.0).sum())} window triangles are not counter-clockwise '
                             'or degenerate')
        following, last = np.roll(corners, -1, axis=1), np.roll(corners, -2, axis=1)   # nodes i + 1, i + 2
        grads = np.empty_like(corners)
        grads[..., 0] = (following[..., 1] - last[..., 1]) / (2.0 * area[:, None])
        grads[..., 1] = (last[..., 0] - following[..., 0]) / (2.0 * area[:, None])
        signs = mesh.edge_signs[self.elements].astype(np.float64)
        moments = area[:, None, None] * (1.0 + np.eye(3))[None] / 12.0    # int lambda_a lambda_b dA
        outer = signs[:, :, None] * signs[:, None, :]
        A, B = _A, _B

        def whitney_mass(component):   # int W_i . W_j along one axis, W_k = l_a grad l_b - l_b grad l_a
            g = grads[..., component]
            pair = g[:, :, None] * g[:, None, :]
            return outer * (pair[:, B[:, None], B[None, :]] * moments[:, A[:, None], A[None, :]]
                            - pair[:, B[:, None], A[None, :]] * moments[:, A[:, None], B[None, :]]
                            - pair[:, A[:, None], B[None, :]] * moments[:, B[:, None], A[None, :]]
                            + pair[:, A[:, None], A[None, :]] * moments[:, B[:, None], B[None, :]])

        self._area = area
        self._signs = signs
        self._mass_x, self._mass_y = whitney_mass(0), whitney_mass(1)
        self._curl_outer = outer / area[:, None, None]                      # (s s^T) / |K|
        self._curl_weights = signs / area[:, None]                          # J_K = sum_k (s_k / |K|) h_k
        self._mean_operator = signs[:, :, None] * (grads[:, B] - grads[:, A]) / 3.0   # (m, 3, 2): mean H per h_k
        self._centroids = corners.mean(axis=1)
        self._rows = np.arange(self.elements.size)
        self._element_dofs = self.dofs.element_dofs

    def _build(self) -> None:
        """Materials (mu, the linear resistivity), the superconductor law arrays, the conductor constraints and the
        held edges with their applied profiles; ValueError on inconsistent inputs."""
        mu_xx, mu_yy, sigma = (self._host_material(name) for name in ('mu_dc_xx', 'mu_dc_yy', 'sigma_dc_xx'))
        if not (np.all(np.isfinite(mu_xx)) and np.all(np.isfinite(mu_yy)) and np.all(mu_xx > 0.0)
                and np.all(mu_yy > 0.0)):
            raise ValueError(f'{self._label()}: mu_dc_xx and mu_dc_yy must be finite and > 0 on every window element')
        if not (np.all(np.isfinite(sigma)) and np.all(sigma >= 0.0)):
            raise ValueError(f'{self._label()}: sigma_dc must be finite and >= 0')
        self._mu = MU0 * np.stack([mu_xx, mu_yy], axis=1)                 # (m, 2)
        self._mass_blocks = MU0 * (mu_xx[:, None, None] * self._mass_x + mu_yy[:, None, None] * self._mass_y)
        self._mass = blocks_csr(self.dofs, self._rows, self._mass_blocks).tocsr()
        superconducting = np.zeros(self.elements.size, dtype=bool)
        for region in self.superconductors:
            region.positions = np.flatnonzero(region.mask[self.elements])
            if superconducting[region.positions].any():
                raise ValueError(f"{self._label()}: superconductor '{region.name}' overlaps another superconductor")
            if (sigma[region.positions] > 0.0).any():
                raise ValueError(f"{self._label()}: superconductor '{region.name}' lies on material with sigma_dc > 0: "
                                 'model a stabiliser as its own domain (a normal conductor beside it)')
            superconducting[region.positions] = True
        self._rho = np.where(sigma > 0.0, 1.0 / np.where(sigma > 0.0, sigma, 1.0), self.air_resistivity)
        self._rho[superconducting] = 0.0
        self._nonlinear = bool(self.superconductors)
        positions = [region.positions for region in self.superconductors]
        self._sc_positions = np.concatenate(positions) if positions else np.zeros(0, dtype=np.int64)
        self._sc_index = np.concatenate([np.full(p.size, r.power_index) for p, r in
                                         zip(positions, self.superconductors)]) if positions else np.zeros(0)
        self._sc_field = np.concatenate([np.full(p.size, r.critical_field) for p, r in
                                         zip(positions, self.superconductors)]) if positions else np.zeros(0)
        self._bind_held()
        self._bind_conductors(superconducting, sigma)
        self._built = True
        self._linear_key = None

    def _bind_held(self) -> None:
        """Held dofs (outer edges not insulated), the identity-row mask of the tangent, the applied profile of the
        external field per unit waveform (0 on perfect-magnetic-conductor edges)."""
        held = np.zeros(self.dofs.n_dofs, dtype=bool)
        held[self._outer_dofs] = True
        held &= ~self._insulated
        self._held = np.flatnonzero(held)
        self._free = ~held
        local_free = self._free[self._element_dofs].astype(np.float64)
        self._block_mask = local_free[:, :, None] * local_free[:, None, :]
        mesh = self.domain.mesh
        edges = mesh.edges[self.dofs.global_ids[self._held]].astype(np.int64)
        self._held_low = mesh.points[edges[:, 0]].astype(np.float64)
        self._held_high = mesh.points[edges[:, 1]].astype(np.float64)
        self._applied = ~self._pmc[self._held]   # held at the applied field (else 0)
        self._external_profile = np.zeros(self._held.size)
        if self.external is not None:
            field_strength = np.array(self.external.flux) / MU0
            self._external_profile = np.where(self._applied, (self._held_high - self._held_low) @ field_strength, 0.0)
        # ccw orientation of each outer edge (its one window element's sign): circulations of held profiles
        self._orientation = scatter_local(self.dofs.n_dofs, self._element_dofs, self._signs)[self._held]
        if not self._insulated[self._outer_dofs].any():
            closure = float(self._orientation @ self._external_profile)
            if abs(closure) > CLOSURE_TOLERANCE * max(float(np.abs(self._external_profile).sum()), 1e-300):
                raise ValueError(f"{self._label()}: external_field '{self.external.name}' with the perfect magnetic "
                                 f'conductor faces leaves a circulation of {closure * MU0:.6g} T m around the window '
                                 '(a net current through it): use magnetic_insulation on a face, or a field the '
                                 'held faces close')

    def _bind_conductors(self, superconducting, sigma) -> None:
        """Per conductor: its positions, the constraint column C_c (support off the held edges and the other
        conductors), centroid and line-current profile on the held edges."""
        taken = np.zeros(self.elements.size, dtype=bool)
        support = np.zeros(self.dofs.n_dofs, dtype=bool)
        driven = [conductor.name for conductor in self.conductors if conductor.amplitude != 0.0]
        if driven and (self._insulated[self._outer_dofs].any() or self._pmc[self._outer_dofs].any()):
            raise ValueError(f"{self._label()}: conductor '{driven[0]}' carries a transport current: every outer face "
                             'must hold the applied field (no magnetic_insulation or perfect_magnetic_conductor), '
                             'so the window edge circles the net current')
        columns, profiles = [], []
        for conductor in self.conductors:
            positions = np.flatnonzero(conductor.mask[self.elements])
            if taken[positions].any():
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' overlaps another conductor")
            passive = ~(superconducting[positions] | (sigma[positions] > 0.0))
            if passive.any():
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' has {int(passive.sum())} elements "
                                 'that are neither superconducting nor of sigma_dc > 0 (the current would flow through '
                                 'the air resistivity)')
            taken[positions] = True
            column = scatter_local(self.dofs.n_dofs, self._element_dofs[positions], self._signs[positions])
            column[np.abs(column) < 0.5] = 0.0   # interior edges cancel exactly (+-1 sums)
            edges = np.flatnonzero(column)
            if edges.size == 0:
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' has no boundary inside the window")
            if (~self._free[edges]).any() or np.isin(edges, self._outer_dofs).any():
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' touches the window edge: keep it "
                                 'inside, with air around it')
            if support[edges].any():
                raise ValueError(f"{self._label()}: conductor '{conductor.name}' shares an edge with another conductor "
                                 '(join them in one feature: its domains are in parallel)')
            support[edges] = True
            area = self._area[positions]
            centre = (area @ self._centroids[positions]) / area.sum()
            conductor.positions, conductor.column, conductor.centre = positions, column, (float(centre[0]),
                                                                                         float(centre[1]))
            start, end = self._held_low - centre, self._held_high - centre
            angle = np.arctan2(start[:, 0] * end[:, 1] - start[:, 1] * end[:, 0], np.einsum('ec,ec->e', start, end))
            profile = np.where(self._applied, angle / (2.0 * math.pi), 0.0)
            if not self._insulated[self._outer_dofs].any() and not self._pmc[self._outer_dofs].any():
                circles = float(self._orientation @ profile)
                if abs(circles - 1.0) > 1e-6:
                    raise ValueError(f"{self._label()}: the window edge circles conductor '{conductor.name}' "
                                     f'{circles:.6g} times (expected once): its centroid lies outside the window?')
            columns.append(column)
            profiles.append(profile)
        self._columns = np.array(columns).reshape(len(columns), self.dofs.n_dofs)
        self._counts = np.einsum('cn,cn->c', self._columns, self._columns)
        self._conductor_profiles = np.array(profiles).reshape(len(profiles), self._held.size)

    # --- time stepping --------------------------------------------------------
    def _advance(self, t, t_end) -> None:
        """Sub-steps from t to t_end (StepController: max_step = time_step; a Newton failure retakes shorter, adaptive
        steps judged on bdf_local_error of h; the first step from rest is accepted unjudged and followed by a
        restart)."""
        controller = self._controller
        if controller is None or abs(controller.t - t) > LAND_FRACTION * max(abs(t), controller.min_step):
            controller = StepController(self.time_scheme, self.time_step, adaptive=self.adaptive_time_step,
                                        label=self._label())
            controller.reset(t)
            self._controller = controller
            self._history = [(t, self.values.copy())]
        attempts = 0
        last_failure = ''
        while t_end - controller.t > LAND_FRACTION * max(abs(controller.t), controller.min_step):
            attempts += 1
            if attempts > MAX_STEP_ATTEMPTS:
                raise RuntimeError(f'{self._label()}: {MAX_STEP_ATTEMPTS} step attempts at t = {controller.t:.9g} s '
                                   f'({controller.counters()})')
            start = controller.t
            try:
                controller.propose(t_end)
            except RuntimeError as exc:
                hint = f'; last failure: {last_failure}' if last_failure else ''
                raise RuntimeError(f'{self._label()}: the step to t = {t_end:.9g} s stopped at t = {start:.9g} s: '
                                   f'{exc}{hint}') from None
            t_new = controller.pending_step[1]
            previous = controller.previous_step
            first = self.n_steps == 0
            try:
                attempt = self._attempt(t_new, t_new - start, previous)
            except FieldNotConverged as exc:
                last_failure = str(exc)
                controller.newton_failed()
                continue
            if self.adaptive_time_step and not first:
                norm = self._step_error(attempt, controller.step_order)
                if not controller.judge(norm):
                    last_failure = f'local error norm {norm:.3g} (time_tolerance {self.time_tolerance:g})'
                    continue
            else:
                controller.accept(1.0 if self.adaptive_time_step else None)
            self._accept(attempt)
            if first and self.adaptive_time_step and not controller.restart:
                controller.mark_restart()
            if controller.restart:
                self._history = self._history[:1]
            last_failure = ''

    def _step_error(self, attempt, order) -> float:
        times = [attempt.time] + [time for time, _ in self._history]
        values = [attempt.values] + [values for _, values in self._history]
        error = bdf_local_error(order, times[:4], values[:4])
        peak = max(self._peak, float(np.abs(attempt.values).max(initial=0.0)))
        return error_norm(error, attempt.values, values[1], rtol=self.time_tolerance,
                          atol=self.time_tolerance * max(peak, np.finfo(np.float64).tiny))

    def _held_values(self, time) -> np.ndarray:
        values = np.zeros(self._held.size)
        if self.external is not None:
            values += self.external.factor(time) * self._external_profile
        for conductor, profile in zip(self.conductors, self._conductor_profiles):
            values += conductor.prescribed(time) * profile
        return values

    def _critical(self) -> np.ndarray:
        """J_c per superconducting element at the latest accepted element-mean B (Kim: one step lag)."""
        parts = [region.critical(self._mean_flux[region.positions]) for region in self.superconductors]
        return np.concatenate(parts) if parts else np.zeros(0)

    def _law(self, current, critical) -> tuple:
        """(E, dE/dJ) per window element at J: rho J on the linear elements, the power law on the superconductors
        (overflow gives inf: the caller rejects it)."""
        electric = self._rho * current
        slope = self._rho.copy()
        positions = self._sc_positions
        if positions.size:
            with np.errstate(over='ignore', invalid='ignore'):
                ratio = current[positions] / critical
                power = np.abs(ratio) ** (self._sc_index - 1.0)
                electric[positions] = self._sc_field * power * ratio
                slope[positions] = self._sc_index * self._sc_field * power / critical
        return electric, slope

    def _current(self, values) -> np.ndarray:
        return np.einsum('mk,mk->m', values[self._element_dofs], self._curl_weights)

    def _tangent(self, scale, slope):
        """The SPD tangent (c0 / dt) M + sum dE/dJ s s^T / |K| with the held rows and columns replaced by the
        identity (x the mean free diagonal)."""
        blocks = (scale * self._mass_blocks + slope[:, None, None] * self._curl_outer) * self._block_mask
        matrix = blocks_csr(self.dofs, self._rows, blocks).tocsr()
        diagonal = matrix.diagonal()
        if self._held.size:
            diagonal[self._held] = float(np.mean(diagonal[self._free])) if self._free.any() else 1.0
        matrix.setdiag(diagonal)
        return matrix

    def _attempt(self, time, dt, dt_previous) -> _HStep:
        """One step of the scheme to `time` (no committed state changes): Newton with the transport multipliers and
        the exact convex line search; FieldNotConverged on failure."""
        c0, weight, weight_previous = bdf_coefficients(dt, dt_previous, self.time_scheme)
        history = weight * self.values
        if weight_previous:
            if len(self._history) < 2:
                raise RuntimeError(f'{self._label()}: a BDF2 step without the previous step in the history')
            history = history + weight_previous * self._history[1][1]
        scale = c0 / dt
        mass_history = (self._mass @ history) / dt
        critical = self._critical()
        values = self.values.copy()
        values[self._held] = self._held_values(time)
        currents = np.array([conductor.prescribed(time) for conductor in self.conductors])
        columns = self._columns
        lifted = not columns.shape[0]
        iterations = 0
        converged = False
        while iterations < self.max_iterations:
            iterations += 1
            current = self._current(values)
            electric, slope = self._law(current, critical)
            residual = self._residual(values, scale, mass_history, electric)
            matrix, revision = self._operator(scale, slope)
            if not lifted:   # onto the new transport currents along the inductive (K-orthogonal) correction
                responses, schur = self._responses(matrix, revision)
                values = values + responses.T @ np.linalg.solve(schur, currents - columns @ values)
                lifted = True
                current = self._current(values)
                electric, slope = self._law(current, critical)
                residual = self._residual(values, scale, mass_history, electric)
            free_residual = np.where(self._free, residual, 0.0)
            update = self._factor.solve(matrix, -free_residual, revision)
            if columns.shape[0]:
                responses, schur = self._responses(matrix, revision)
                multipliers = np.linalg.solve(schur, columns @ update - (currents - columns @ values))
                update = update - responses.T @ multipliers
            update[~self._free] = 0.0
            size = float(np.abs(update).max(initial=0.0))
            if not math.isfinite(size):
                raise FieldNotConverged(f'{self._label()}: non-finite Newton update at t = {time:.9g} s')
            if size <= self.tolerance * max(float(np.abs(values).max(initial=0.0)), np.finfo(np.float64).tiny):
                values = values + update
                converged = True
                break
            if not self._nonlinear:   # Phi is quadratic: the full step is its minimum
                values = values + update
                converged = True
                break
            alpha = self._line_search(values, update, current, electric, free_residual, scale, critical, time)
            values = values + alpha * update
        self._newton_iterations += iterations
        if not converged:
            raise FieldNotConverged(f'{self._label()}: Newton did not converge in {self.max_iterations} iterations at '
                                    f't = {time:.9g} s (dt {dt:.3g} s)')
        current = self._current(values)
        electric, _ = self._law(current, critical)
        residual = self._residual(values, scale, mass_history, electric)
        free_residual = np.where(self._free, residual, 0.0)
        multipliers = (-(columns @ free_residual) / self._counts if columns.shape[0] else np.zeros(0))
        held_power = float(values[self._held] @ residual[self._held])
        return _HStep(time, dt, values, history, scale, current, electric, currents, multipliers, held_power,
                      iterations)

    def _residual(self, values, scale, mass_history, electric) -> np.ndarray:
        residual = scale * (self._mass @ values) - mass_history
        residual += scatter_local(self.dofs.n_dofs, self._element_dofs, electric[:, None] * self._signs)
        if not np.all(np.isfinite(residual)):
            raise FieldNotConverged(f'{self._label()}: non-finite residual (the power law overflowed: |J| >> J_c; '
                                    'a shorter step)')
        return residual

    def _operator(self, scale, slope) -> tuple:
        """(tangent, revision): a linear model keeps its operator while c0 / dt holds."""
        if not np.all(np.isfinite(slope)):
            raise FieldNotConverged(f'{self._label()}: non-finite dE/dJ (the power law overflowed): a shorter step')
        if not self._nonlinear:
            if self._linear_key is not None and self._linear_key[0] == scale:
                return self._linear_key[1], self._linear_key[2]
            self._revision += 1
            matrix = self._tangent(scale, slope)
            self._linear_key = (scale, matrix, self._revision)
            return matrix, self._revision
        self._revision += 1
        return self._tangent(scale, slope), self._revision

    def _responses(self, matrix, revision) -> tuple:
        """(Z = K^-1 C as rows (k, n), S = C^T Z (k, k)) of the operator of `revision` (cached per revision)."""
        cached = self._response_cache
        if cached is not None and cached[0] == revision:
            return cached[1], cached[2]
        responses = np.array([self._factor.solve(matrix, column, revision) for column in self._columns])
        responses[:, ~self._free] = 0.0
        schur = responses @ self._columns.T
        schur = 0.5 * (schur + schur.T)
        self._response_cache = (revision, responses, schur)
        return responses, schur

    def _line_search(self, values, update, current, electric, free_residual, scale, critical, time) -> float:
        """Exact minimum of the convex Phi along the update: safeguarded 1D Newton on dPhi/dalpha = slope0 + alpha
        dh^T (c0/dt) M dh + sum |K| dJ (E(J + alpha dJ) - E(J)), bracket grown to ALPHA_MAX."""
        slope0 = float(update @ free_residual)
        if not slope0 < 0.0:
            raise FieldNotConverged(f'{self._label()}: the Newton update is no descent direction at t = {time:.9g} s '
                                    f'(dPhi = {slope0:.3g})')
        curvature = scale * float(update @ (self._mass @ update))
        change = self._current(update)
        weighted = self._area * change

        def derivatives(alpha):
            self._line_search_evaluations += 1
            trial_field, trial_slope = self._law(current + alpha * change, critical)
            with np.errstate(over='ignore', invalid='ignore'):
                first = slope0 + alpha * curvature + float(weighted @ (trial_field - electric))
                second = curvature + float((weighted * change) @ trial_slope)
            return (first if math.isfinite(first) else math.inf), second

        low, high = 0.0, 1.0
        first, second = derivatives(high)
        while first < 0.0 and high < ALPHA_MAX:
            low, high = high, 2.0 * high
            first, second = derivatives(high)
        if first < 0.0:
            return high
        alpha = high
        for _ in range(LINE_SEARCH_ITERATIONS):
            if abs(first) <= LINE_SEARCH_TOLERANCE * abs(slope0):
                break
            if first < 0.0:
                low = alpha
            else:
                high = alpha
            if high - low <= 1e-12 * high:
                break
            proposal = alpha - first / second if math.isfinite(first) and second > 0.0 else -1.0
            alpha = proposal if low < proposal < high else 0.5 * (low + high)
            first, second = derivatives(alpha)
        if not alpha > 0.0 or (first > 0.0 and alpha <= 1e-12):
            raise FieldNotConverged(f'{self._label()}: the line search found no decrease at t = {time:.9g} s')
        return alpha

    def _accept(self, step) -> None:
        """Commit the step: h, history, energies, region records, element fields."""
        mass_values = self._mass @ step.values
        energy_old = 0.5 * float(self.values @ (self._mass @ self.values))
        energy_new = 0.5 * float(step.values @ mass_values)
        work = float(step.values @ (step.scale * mass_values - (self._mass @ step.history) / step.dt)) * step.dt
        density = step.field * step.current                     # W/m^3 per window element
        power = float(self._area @ density)
        transport = float(-(step.multipliers @ step.currents)) if step.multipliers.size else 0.0
        energies = self._energies
        energies['input_energy'] += step.dt * (transport + step.held_power)
        energies['loss_energy'] += step.dt * power
        energies['loss_power'] = power
        energies['numerical_dissipation'] += work - (energy_new - energy_old)
        energies['magnetic_energy'] = energy_new
        for region in self.superconductors:
            loss = float(self._area[region.positions] @ density[region.positions])
            region.record(step.time, loss, step.dt * loss)
        for conductor, current, multiplier in zip(self.conductors, step.currents, step.multipliers):
            loss = float(self._area[conductor.positions] @ density[conductor.positions])
            conductor.current, conductor.multiplier = float(current), float(multiplier)
            conductor.record(step.time, loss, step.dt * loss)
        self.values = step.values
        self.time = step.time
        self.n_steps += 1
        self._peak = max(self._peak, float(np.abs(step.values).max(initial=0.0)))
        self._history = [(step.time, step.values)] + self._history[:3]
        self._element_current = step.current
        self._set_fields(step, density)

    def _set_fields(self, step, density) -> None:
        mean_field = np.einsum('mk,mkc->mc', step.values[self._element_dofs], self._mean_operator)
        flux = self._mu * mean_field
        self._mean_flux = flux
        ratio = np.zeros(self.elements.size)
        if self._sc_positions.size:
            ratio[self._sc_positions] = np.abs(step.current[self._sc_positions]) / self._critical()
        columns = {'B_x': flux[:, 0], 'B_y': flux[:, 1], 'B_abs': np.hypot(flux[:, 0], flux[:, 1]),
                   'H_x': mean_field[:, 0], 'H_y': mean_field[:, 1], 'J_z': step.current, 'E_z': step.field,
                   'q_loss': density, 'J_ratio': ratio}
        for name, values in columns.items():
            full = self._element_values[name]
            full[self.elements] = values
            self._state[name][...] = self.xp.asarray(full, dtype=DTYPE)

    def _magnetisation(self, positions) -> tuple:
        """Area-mean magnetisation (int (y - y_c) J dA, -int (x - x_c) J dA) / area [A/m] about the area centroid."""
        area = self._area[positions]
        total = float(area.sum())
        centre = (area @ self._centroids[positions]) / total
        moment = area * self._element_current[positions]
        offset = self._centroids[positions] - centre
        return float(moment @ offset[:, 1]) / total, -float(moment @ offset[:, 0]) / total

    def _drive_waveforms(self) -> list:
        waveforms = [conductor.waveform for conductor in self.conductors if conductor.amplitude != 0.0]
        if self.external is not None and any(value != 0.0 for value in self.external.flux):
            waveforms.append(self.external.waveform)
        return waveforms

    # --- helpers -------------------------------------------------------------
    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _mask(self, mask, what) -> np.ndarray:
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != self.window.shape or not (mask & self.window).any():
            raise ValueError(f'{self._label()}: {what} selects no window element')
        return mask

    def _outer(self, edges, what) -> np.ndarray:
        dofs = self.dofs.edge_dofs(np.unique(np.asarray(edges, dtype=np.int64)))
        if dofs.size == 0 or not np.isin(dofs, self._outer_dofs).all():
            raise ValueError(f'{self._label()}: {what} needs outer window edges')
        return dofs

    def _host_material(self, name) -> np.ndarray:
        return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)[self.elements]

    def _record_probes(self, time) -> None:
        for probe, element, _ in self.probes:
            probe.record_value(np.float32(self._element_values[probe.field_component][element]), time, True)
