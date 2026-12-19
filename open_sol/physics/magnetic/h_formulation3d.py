"""magnetic_fields_h_transient_3d (MagneticHTransientFEMPhysics3D): the 3D H formulation of time-domain magnetics on a
tetrahedron mesh, for superconductors (isotropic E-J power law) and normal conductors in an applied uniform field.

Unknowns: H on lowest-order Nedelec (Whitney) edges of the window tetrahedra, one circulation h_e per edge
(fem.dofs3d.nedelec_dofs_3d degree 1, along the lower -> higher node: elements keep ascending nodes, so no signs).
J = curl H is constant per element: J_K = sum_k h_k curl W_k, curl W_ab = 2 grad L_a x grad L_b. Equation: mu dH/dt +
curl E(J) = 0 with E per element: superconductors E = rho(|J|) J, rho = (E_c / J_c) (|J| / J_c)^(n - 1) (isotropic power
law on |J|; Kim J_c(B) = J_c0 / (1 + |B| / B_0) at the element-mean B of the step start: one step lag), normal
conductors E_c = J_c / sigma_dc_cc per axis (diagonal; an element conducting along some axes only raises), every other
element E = rho_air J (air_resistivity). mu = mu0 diag(mu_dc_xx, _yy, _zz) in the Whitney mass (linear). No gauge: with
E = rho J in the air the step operator (c0 / dt) M + curl^T rho curl is SPD (the Whitney mass is definite on the whole
edge space), and every step keeps the discrete div(mu H) of the free nodes (the residual dotted with a node gradient
is G^T M (c0 h - hist)), so it stays 0 from rest.

Per step (backward Euler, or variable BDF2 dH/dt ~ (c0 h - hist) / dt, core.time_stepping) h minimises the convex
Phi(h) = (c0 / 2 dt) h^T M h - h^T M hist / dt + sum_K |K| U(J_K) (U' = E: U convex, rho nondecreasing in |J|) over the
free edges. Newton tangent (c0 / dt) M + sum_K |K| C_K D_K C_K^T, C_K (6, 3) the element curls, D_K = dE/dJ: rho I +
(n - 1) rho J J^T / |J|^2 on superconductors (SPD for n >= 1), diag(1 / sigma_dc) or rho_air I elsewhere. One real
LDL^T per iteration through the 'linear' sparse_direct role on the free-free block of one FixedPatternCsr (group 0: the
window elements, their mass and linear curl data summed once per build, the constant part once per c0 / dt; group 1:
the superconductors' tangent blocks per iteration). Line search: the exact minimum of the convex Phi along the update
(safeguarded 1D Newton, as h_formulation). Converged when the full Newton step is <= nonlinear_tolerance x max |h|. A
failure raises FieldNotConverged and the step is retaken shorter (StepController.newton_failed). A linear model (no
superconductor) solves once per step and keeps its factor while c0 / dt holds (operator_cache.scale_key).
adaptive_time_step: bdf_local_error of h (rtol time_tolerance, atol rtol x the peak |h|).

Boundary (outer window faces; every boundary face of the window must lie on one): faces without a feature hold n x H =
the applied field: B0 / mu0 f(t) of an external_field (exact edge circulations (B0 / mu0) . (p_hi - p_lo));
perfect_magnetic_conductor faces hold n x H = 0 (they win over the applied field on shared edges); magnetic_insulation
faces are natural (n x E = 0: B . n keeps its value, 0 from rest). An edge shared by a held and a natural face is held.
Every outer face whose three edges are held must close (circulation 0: no current through the boundary), else
ValueError. Not here (refused by the definition or raising): transport currents (the 3D net-current constraint needs
the thick cuts of the air's first cohomology), model mirror planes, nonlinear or hysteretic permeability, curved
elements.

Energy per accepted step: input = dt h_held^T R_held (the work of the held boundary field), loss = dt sum |K| E . J,
magnetic W = (1/2) h^T M h, numerical dissipation h^T M (c0 h - hist) - dW (backward Euler: (1/2) dh^T M dh);
energy_balance_error = input - W - loss - dissipation = -dt h_free^T r_free (the Newton residual)."""
import math
from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FACES_3D, MU0, TETRAHEDRON_MESH
from ...core.iteration_log import IterationStream, active_log
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver
from ...core.time_stepping import (BDF_SCHEMES, LAND_FRACTION, StepController, bdf_coefficients, bdf_local_error,
                                   error_norm)
from ...fem.assembly import scatter_local
from ...fem.dofs3d import _face_edges, lagrange_dofs_3d, nedelec_dofs_3d
from ...fem.elements3d import LOCAL_EDGES, REFERENCE_GRADIENTS_3D, piola_vectors_3d, tetrahedron_geometry
from ...fem.fixed_pattern import FixedPatternCsr
from ...fem.mesh3d import interface_faces, window_faces
from ...fem.renderer3d import LagrangeSampleRenderer
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .circuit import RecycledFactor
from .h_formulation import (ALPHA_MAX, CLOSURE_TOLERANCE, DEFAULT_AIR_RESISTIVITY, DEFAULT_TIME_TOLERANCE,
                            ENERGY_NAMES, LINE_SEARCH_ITERATIONS, LINE_SEARCH_TOLERANCE, MAX_STEP_ATTEMPTS,
                            FieldNotConverged)
from .materials import MAGNETIC_AC_3D_SCHEMA
from .operator_cache import scale_key
from .renderer import MAGNETIC_H_3D_FIELD_INFOS
from .superconductor import SuperconductorRegion, cycle_energy
from .waveforms import as_waveform, common_period, waveform_value

H3_FIELD_NAMES = ('B_abs', 'B_x', 'B_y', 'B_z', 'H_abs', 'H_x', 'H_y', 'H_z', 'J_abs', 'J_x', 'J_y', 'J_z', 'E_x',
                  'E_y', 'E_z', 'q_loss', 'J_ratio')
H3_PROBE_COMPONENTS = H3_FIELD_NAMES
H3_TIME_SCHEMES = BDF_SCHEMES                # ('backward_euler', 'bdf2')
PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
CONDUCTIVITY_NAMES = ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')
ASSEMBLY_CHUNK = 50_000                      # window elements per mass / linear-curl block stack of the build
# outer face kinds (set_insulation / set_perfect_magnetic_conductor; the last call on a face wins)
APPLIED, INSULATION, PMC = 0, 1, 2
_A = np.array([a for a, _ in LOCAL_EDGES])   # local edge k runs from node _A[k] to node _B[k] (lower -> higher)
_B = np.array([b for _, b in LOCAL_EDGES])
_MOMENTS = (1.0 + np.eye(4)) / 20.0          # int L_p L_q dV / |K|
_P_AA, _P_AB = _MOMENTS[np.ix_(_A, _A)], _MOMENTS[np.ix_(_A, _B)]
_P_BA, _P_BB = _MOMENTS[np.ix_(_B, _A)], _MOMENTS[np.ix_(_B, _B)]

# An attempted step (_attempt -> _accept): end time, dt, the converged h, history (w_n h_n + w_prev h_n-1), c0 / dt,
# element J and E (m, 3), the superconductors' J_c, the held reaction power h_held^T R_held, Newton iterations
_HStep3 = namedtuple('_HStep3', 'time dt values history scale current field critical held_power iterations')


@dataclass(eq=False)
class HExternalField3D:
    """Uniform applied flux density (B_x, B_y, B_z) [T] x waveform, held as n x H = n x B / mu0 on the default outer
    faces."""
    name: str
    flux: tuple
    waveform: object

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, 0.0, 0.0, time)


class MagneticHTransientFEMPhysics3D(PhysicsSolver):
    """Transient H formulation on a fem.domain3d.TetrahedronDomain (Whitney edges of the window elements; held outer
    edges: the applied field, perfect magnetic conductor faces 0; magnetic insulation faces natural)."""

    name = 'magnetic'
    type_label = 'magnetic_fields_h_transient_3d'
    material_schema = dict(MAGNETIC_AC_3D_SCHEMA)

    def __init__(self, domain, time_step: float, air_resistivity: float = DEFAULT_AIR_RESISTIVITY,
                 nonlinear_tolerance: float = 1e-6, nonlinear_max_iterations: int = 50, host_solver=None,
                 time_scheme='backward_euler', adaptive_time_step=False, time_tolerance=DEFAULT_TIME_TOLERANCE):
        if not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'{self.type_label} needs a finite time_step > 0 s, got {time_step}')
        if not (math.isfinite(air_resistivity) and air_resistivity > 0.0):
            raise ValueError(f'{self.type_label}: air_resistivity must be finite and > 0 Ohm m, got {air_resistivity}')
        if not (nonlinear_tolerance > 0.0 and int(nonlinear_max_iterations) >= 1):
            raise ValueError(f'{self.type_label}: needs nonlinear_tolerance > 0 and nonlinear_max_iterations >= 1')
        if time_scheme not in H3_TIME_SCHEMES:
            raise ValueError(f'{self.type_label}: time_scheme must be one of {H3_TIME_SCHEMES}, got {time_scheme!r}')
        if not 0.0 < time_tolerance <= 0.1:
            raise ValueError(f'{self.type_label}: time_tolerance must be in (0, 0.1], got {time_tolerance}')
        self.time_step = float(time_step)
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
        """Dof map, element geometry, outer faces (all applied); clears the features and probes; rest state."""
        if domain.grid_kind != TETRAHEDRON_MESH:
            raise ValueError(f'{self.type_label} runs on tetrahedron meshes, got {domain.grid_kind!r}')
        mesh = domain.mesh
        if mesh.edge_midpoints is not None and mesh.curved_elements().any():
            raise NotImplementedError(f'{self.type_label}: curved (second-order geometry) tetrahedra are not supported '
                                      '(the Whitney blocks use the affine map): mesh with straight elements')
        self.domain = domain
        self.xp = domain.xp
        domain.materials.add_properties(self.material_schema)
        self.window = mesh.window_elements()
        self.elements = np.flatnonzero(self.window)
        if self.elements.size == 0:
            raise ValueError(f'{self.type_label}: the mesh has no window element')
        self.dofs = nedelec_dofs_3d(mesh, 1)
        self.element_map = lagrange_dofs_3d(mesh, 0)
        self._element_dofs = self.dofs.element_dofs[self.elements]
        self._used = np.zeros(self.dofs.n_dofs, dtype=bool)   # edges of a window element (others stay 0, not solved)
        self._used[self._element_dofs.ravel()] = True
        self.outer_faces = np.unique(np.concatenate([window_faces(mesh, face) for face in FACES_3D]))
        stray = np.setdiff1d(interface_faces(mesh, self.window), self.outer_faces)
        if stray.size:
            raise ValueError(f'{self._label()}: {stray.size} boundary faces of the window lie on no outer face (a '
                             'hole in the window): the H formulation needs one outer boundary')
        self._outer_face_edges = _face_edges(mesh, self.outer_faces)   # (k, 3): edges ab, ac, bc of each face
        self._face_kind = np.full(self.outer_faces.size, APPLIED, dtype=np.int8)
        x0, y0, z0, x1, y1, z1 = (float(value) for value in mesh.window)
        self._window_centre = np.array([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
        self._geometry()
        self.superconductors, self.probes = [], []
        self.external = None
        self._built = False
        self._pattern = None
        self._constant = None         # (scale key, data) of (c0 / dt) M + the linear curl term
        self._linear_key = None       # (scale key, reduced matrix, revision) of a linear model's kept operator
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
        self._loss_times, self._loss_totals = [], []   # accepted step times and the cumulative window loss then
        self._mean_flux = np.zeros((self.elements.size, 3))   # element-mean B of the latest step (Kim J_c)
        self._element_current = np.zeros((self.elements.size, 3))
        self._element_values = {name: np.zeros(n_elements) for name in H3_FIELD_NAMES}
        self._state = {name: self.xp.zeros(n_elements, dtype=DTYPE) for name in H3_FIELD_NAMES}
        self._controller = None
        self._history = []
        for region in self.superconductors:
            region.clear()

    def finalize(self) -> None:
        """Materials, regions, held edges and the operator pattern now (bad inputs fail before the first step)."""
        self._build()

    def materials_changed(self, names) -> None:
        if set(names) & set(self.material_schema):
            self._built = False

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): back to rest at t = 0 and the probe series cleared."""
        for probe, *_ in self.probes:
            probe.clear()
        self._rest()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """One step over [t, t + dt] in controller sub-steps (fields and probes belong to t + dt); dt None / inf: only
        a probe sample at t (end-of-run flush)."""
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
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def renderer(self):
        return LagrangeSampleRenderer(self, 'magnetic', MAGNETIC_H_3D_FIELD_INFOS,
                                      lambda: f't = {self.time:.4g} s, step {self.n_steps}')

    def lagrange_field(self, component) -> tuple:
        """(P0 DofMap3D, host per-element values) of a renderer component."""
        if component in self._element_values:
            return self.element_map, self._element_values[component]
        if component in self.material_schema:
            return self.element_map, np.asarray(to_host(getattr(self.domain.materials, component)),
                                                dtype=np.float64).reshape(-1)
        raise KeyError(f"{self._label()} has no field '{component}'")

    @property
    def n_solves(self) -> int:
        return self.n_steps

    def scalars(self) -> dict:
        """Energies [J] (input_energy, magnetic_energy, loss_energy, numerical_dissipation, energy_balance_error),
        loss_power [W] of the latest step, cycle_loss [J] of the window over the last whole drive period (0 before one),
        magnetic_moment_x / _y / _z [A m^2] of the window (1/2 int (r - c) x J dV about the window centre, air
        currents included); per superconductor <name>_loss [W], _energy [J], _cycle_loss [J], _magnetization_x / _y /
        _z [A/m] (1/2 int (r - r_c) x J dV / V about its centroid); {} before a step."""
        if self.n_steps == 0:
            return {}
        if not self._built:   # a restored solution: the region positions of the current features
            self._build()
        values = dict(self._energies)
        values['energy_balance_error'] = (values['input_energy'] - values['magnetic_energy'] - values['loss_energy']
                                          - values['numerical_dissipation'])
        period = common_period(self._drive_waveforms())
        values['cycle_loss'] = cycle_energy(self._loss_times, self._loss_totals, period)
        moment = self._moment(np.arange(self.elements.size), self._window_centre)
        values.update({f'magnetic_moment_{axis}': float(moment[index]) for index, axis in enumerate('xyz')})
        for region in self.superconductors:
            volume = self._volume[region.positions]
            centre = (volume @ self._centroids[region.positions]) / float(volume.sum())
            magnetisation = self._moment(region.positions, centre) / float(volume.sum())
            values.update({f'{region.name}_loss': region.loss, f'{region.name}_energy': region.energy,
                           f'{region.name}_cycle_loss': region.cycle_loss(period)})
            values.update({f'{region.name}_magnetization_{axis}': float(magnetisation[index])
                           for index, axis in enumerate('xyz')})
        return values

    def work_counters(self) -> dict:
        counters = {'solves': self.n_steps, 'newton_iterations': self._newton_iterations,
                    'line_search_evaluations': self._line_search_evaluations}
        if self._controller is not None:
            counters.update({f'sub_step_{name}': value for name, value in self._controller.counters().items()})
        if self._owns_host_solver:
            counters.update(self.host_solver.work_counters())
        return counters

    def solution_state(self, materials=False) -> dict:
        state = {'values': self.values.copy(), 'time': self.time, 'n_steps': self.n_steps, 'peak': self._peak,
                 'energies': dict(self._energies), 'loss_record': (list(self._loss_times), list(self._loss_totals)),
                 'mean_flux': self._mean_flux.copy(), 'element_current': self._element_current.copy(),
                 'element_values': {name: values.copy() for name, values in self._element_values.items()},
                 'regions': [(region.loss, region.energy, list(region.times), list(region.energies))
                             for region in self.superconductors]}
        if materials:
            state['materials'] = {name: np.asarray(to_host(getattr(self.domain.materials, name))).copy()
                                  for name in self.material_schema}
        return state

    def restore_solution(self, state) -> None:
        """The saved step; the time scheme restarts by backward Euler from it."""
        if len(state['regions']) != len(self.superconductors) or state['values'].shape != self.values.shape:
            raise ValueError(f'{self._label()}: the saved state and this run differ in their dofs or regions')
        self.values = state['values'].copy()
        self.time, self.n_steps, self._peak = state['time'], state['n_steps'], state['peak']
        self._energies = dict(state['energies'])
        self._loss_times, self._loss_totals = (list(record) for record in state['loss_record'])
        self._mean_flux = state['mean_flux'].copy()
        self._element_current = state['element_current'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        for region, (loss, energy, times, energies) in zip(self.superconductors, state['regions']):
            region.loss, region.energy, region.times, region.energies = loss, energy, list(times), list(energies)
        if 'materials' in state:
            for name, values in state['materials'].items():
                getattr(self.domain.materials, name)[...] = self.xp.asarray(values)
            self._built = False
        self._controller = None
        self._history = []
        for name in H3_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)

    # --- features -----------------------------------------------------------
    def set_insulation(self, faces) -> None:
        """Magnetic insulation (natural: n x E = 0, B . n keeps its value) on outer window faces (mesh faces)."""
        self._face_kind[self._outer(faces, 'magnetic insulation')] = INSULATION
        self._built = False

    def set_perfect_magnetic_conductor(self, faces) -> None:
        """n x H = 0 held on outer window faces (mesh faces; wins over the applied field on their edges)."""
        self._face_kind[self._outer(faces, 'a perfect magnetic conductor')] = PMC
        self._built = False

    def add_external_field(self, name, B_x, B_y, B_z, waveform='sine', frequency=50.0, phase=0.0) -> HExternalField3D:
        """Uniform applied (B_x, B_y, B_z) [T] x waveform on the default outer faces (n x H = n x B / mu0); one per
        physics."""
        if self.external is not None:
            raise ValueError(f"{self._label()}: one external_field per physics ('{self.external.name}' exists)")
        flux = (float(B_x), float(B_y), float(B_z))
        if not all(math.isfinite(value) for value in flux):
            raise ValueError(f"{self._label()}: external_field '{name}' needs finite B_x, B_y, B_z, got {flux}")
        self.external = HExternalField3D(name, flux, as_waveform(waveform, frequency, phase))
        self._built = False
        return self.external

    def add_superconductor(self, name, mask, critical_current, power_index=25.0, critical_field=1e-4,
                           kim_field=0.0) -> SuperconductorRegion:
        """E = E_c (|J| / J_c)^n J / |J| over the masked window elements (J_c0 [A/m^2], n, E_c [V/m], Kim B_0 [T], 0:
        J_c independent of B); their materials need sigma_dc = 0, no other superconductor there."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: superconductors are added before the first step')
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != self.window.shape or not (mask & self.window).any():
            raise ValueError(f"{self._label()}: superconductor '{name}' selects no window element")
        region = SuperconductorRegion(name, mask, float(critical_current), float(power_index), float(critical_field),
                                      float(kim_field))
        self.superconductors.append(region)
        self._built = False
        return region

    def add_probe_at(self, point, component='B_abs', name=None) -> FieldProbe:
        """Record an H3_PROBE_COMPONENTS element value at (x, y, z) [m] after every step."""
        if component not in H3_PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {H3_PROBE_COMPONENTS}, got '
                             f'{component!r}')
        elements, _ = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        element = int(elements[0])
        if element < 0 or not self.window[element]:
            raise ValueError(f'{self._label()}: point {tuple(float(value) for value in point)} lies outside the window '
                             'elements')
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, name or f'probe_{len(self.probes)}'))
        return probe

    # --- build ----------------------------------------------------------------
    def _geometry(self) -> None:
        """Per window element: volume |K|, barycentric gradients (m, 4, 3), Whitney curls (m, 6, 3), the element-mean
        operator of H (mean W_ab = (grad L_b - grad L_a) / 4) and the centroids."""
        mesh = self.domain.mesh
        geometry = tetrahedron_geometry(mesh, self.elements)
        grads = piola_vectors_3d(REFERENCE_GRADIENTS_3D[None], geometry)[:, 0]   # (m, 4, 3) physical grad L_k
        self._volume = np.abs(geometry.determinant) / 6.0
        self._grads = grads
        self._curls = 2.0 * np.cross(grads[:, _A], grads[:, _B])   # curl W_ab = 2 grad L_a x grad L_b
        self._mean_operator = 0.25 * (grads[:, _B] - grads[:, _A])
        self._centroids = mesh.points[mesh.tets[self.elements]].mean(axis=1)

    def _mass_blocks(self, positions, mu) -> np.ndarray:
        """(k, 6, 6) int W_i . mu W_j dV of the window elements at `positions`, mu (k, 3) the absolute diagonal
        permeability: W_ab = L_a grad L_b - L_b grad L_a with int L_p L_q dV = |K| (1 + d_pq) / 20."""
        grads = self._grads[positions]
        low, high = grads[:, _A], grads[:, _B]

        def pair(left, right):
            return np.einsum('kic,kc,kjc->kij', left, mu, right)

        blocks = (pair(high, high) * _P_AA - pair(high, low) * _P_AB - pair(low, high) * _P_BA
                  + pair(low, low) * _P_BB)
        return blocks * self._volume[positions, None, None]

    def _build(self) -> None:
        """Materials (mu, the linear resistivities), the superconductor law arrays, the held edges with their applied
        profile, the operator pattern with the mass and linear curl data; ValueError on inconsistent inputs."""
        mu = np.stack([self._host_material(name) for name in PERMEABILITY_NAMES], axis=1)
        if not (np.isfinite(mu).all() and (mu > 0.0).all()):
            raise ValueError(f'{self._label()}: mu_dc_xx / _yy / _zz must be finite and > 0 on every window element')
        sigma = np.stack([self._host_material(name) for name in CONDUCTIVITY_NAMES], axis=1)
        if not (np.isfinite(sigma).all() and (sigma >= 0.0).all()):
            raise ValueError(f'{self._label()}: sigma_dc must be finite and >= 0')
        conducting = sigma > 0.0
        partial = conducting.any(axis=1) & ~conducting.all(axis=1)
        if partial.any():
            raise ValueError(f'{self._label()}: {int(partial.sum())} window elements conduct along some axes only '
                             '(sigma_dc_xx / _yy / _zz: all > 0 or all 0); E along an axis without conductivity is '
                             'not defined')
        superconducting = np.zeros(self.elements.size, dtype=bool)
        for region in self.superconductors:
            region.positions = np.flatnonzero(region.mask[self.elements])
            if superconducting[region.positions].any():
                raise ValueError(f"{self._label()}: superconductor '{region.name}' overlaps another superconductor")
            if conducting[region.positions].any():
                raise ValueError(f"{self._label()}: superconductor '{region.name}' lies on material with sigma_dc > 0: "
                                 'model a stabiliser as its own domain (a normal conductor beside it)')
            superconducting[region.positions] = True
        self._mu = MU0 * mu
        self._rho = np.where(conducting, 1.0 / np.where(conducting, sigma, 1.0), self.air_resistivity)
        self._rho[superconducting] = 0.0
        positions = [region.positions for region in self.superconductors]
        self._sc_positions = np.concatenate(positions) if positions else np.zeros(0, dtype=np.int64)
        self._nonlinear = bool(self._sc_positions.size)
        self._sc_index = np.concatenate([np.full(p.size, r.power_index) for p, r in
                                         zip(positions, self.superconductors)]) if positions else np.zeros(0)
        self._sc_field = np.concatenate([np.full(p.size, r.critical_field) for p, r in
                                         zip(positions, self.superconductors)]) if positions else np.zeros(0)
        self._sc_curls = self._curls[self._sc_positions]
        self._sc_volume = self._volume[self._sc_positions]
        self._sc_curl_outer = (self._sc_volume[:, None, None]
                               * np.einsum('sic,sjc->sij', self._sc_curls, self._sc_curls))   # |K| C C^T
        self._bind_held()
        free = self._used.copy()
        free[self._held] = False
        n_free = int(free.sum())
        if n_free == 0:
            raise ValueError(f'{self._label()}: every edge is held: nothing to solve')
        if self.host_solver.back_end not in CUDSS_BACK_ENDS and n_free > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
            raise ValueError(f'{self._label()}: {n_free:,} unknowns exceed the {SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit '
                             'of the host direct solver: coarsen the mesh or run on the gpu with cuDSS')
        groups = [self._element_dofs] + ([self._element_dofs[self._sc_positions]] if self._nonlinear else [])
        pattern = FixedPatternCsr(self.dofs.n_dofs, groups, free=free)
        mass_data, curl_data = pattern.zeros(), pattern.zeros()
        for start in range(0, self.elements.size, ASSEMBLY_CHUNK):
            chunk = np.arange(start, min(start + ASSEMBLY_CHUNK, self.elements.size))
            pattern.add(mass_data, 0, self._mass_blocks(chunk, self._mu[chunk]), elements=chunk)
            curls = self._curls[chunk]
            weighted = self._volume[chunk, None] * self._rho[chunk]   # |K| diag(rho), 0 on superconductors
            pattern.add(curl_data, 0, np.einsum('kic,kc,kjc->kij', curls, weighted, curls), elements=chunk)
        self._pattern = pattern
        self._mass_data, self._curl_data = mass_data, curl_data
        self._mass = pattern.full(mass_data)
        self._free = free
        self._free_index = np.flatnonzero(free)
        self._constant = None
        self._linear_key = None
        self._built = True

    def _bind_held(self) -> None:
        """Held edges (outer edges of a face that is not magnetic insulation), their applied profile per unit waveform
        (0 on perfect-magnetic-conductor edges); ValueError when a face with three held edges does not close."""
        n_dofs = self.dofs.n_dofs
        face_edges = self._outer_face_edges
        held = np.zeros(n_dofs, dtype=bool)
        held[face_edges[self._face_kind != INSULATION].ravel()] = True
        zero = np.zeros(n_dofs, dtype=bool)
        zero[face_edges[self._face_kind == PMC].ravel()] = True
        self._held = np.flatnonzero(held)
        mesh = self.domain.mesh
        edges = mesh.edges[self._held].astype(np.int64)   # degree 1: dof = mesh edge, lower node first
        span = mesh.points[edges[:, 1]] - mesh.points[edges[:, 0]]
        self._external_profile = np.zeros(self._held.size)
        if self.external is not None:
            strength = np.array(self.external.flux) / MU0
            self._external_profile = np.where(zero[self._held], 0.0, span @ strength)
            profile = np.zeros(n_dofs)
            profile[self._held] = self._external_profile
            closed = held[face_edges].all(axis=1)
            values = profile[face_edges[closed]]                  # (k, 3): ab, ac, bc
            circulation = values[:, 0] + values[:, 2] - values[:, 1]   # a -> b -> c -> a
            bad = np.abs(circulation) > CLOSURE_TOLERANCE * np.abs(values).sum(axis=1)
            if bad.any():
                worst = int(np.argmax(np.abs(circulation)))
                raise ValueError(f"{self._label()}: external_field '{self.external.name}' with the perfect magnetic "
                                 f'conductor faces leaves {int(bad.sum())} held outer faces unclosed (largest '
                                 f'circulation {circulation[worst] * MU0:.6g} T m: a current through the boundary); '
                                 'a perfect_magnetic_conductor face needs the applied field normal to it, or use '
                                 'magnetic_insulation there')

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
        if self.external is None:
            return np.zeros(self._held.size)
        return self.external.factor(time) * self._external_profile

    def _critical(self) -> np.ndarray:
        """J_c per superconducting element at the latest accepted element-mean B (Kim: one step lag)."""
        parts = [region.critical(self._mean_flux[region.positions]) for region in self.superconductors]
        return np.concatenate(parts) if parts else np.zeros(0)

    def _sc_law(self, current, critical) -> tuple:
        """(E (s, 3), rho (s,), spread (s,)) of the superconducting elements at their J (s, 3): E = rho J, rho = (E_c /
        J_c) (|J| / J_c)^(n - 1), dE/dJ = rho I + spread J J^T with spread = (n - 1) rho / |J|^2 (0 at J = 0); overflow
        gives inf (the caller rejects it)."""
        with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
            squared = np.einsum('sc,sc->s', current, current)
            ratio = np.sqrt(squared) / critical
            resistivity = self._sc_field / critical * ratio ** (self._sc_index - 1.0)
            spread = np.where(squared > 0.0, (self._sc_index - 1.0) * resistivity
                              / np.maximum(squared, np.finfo(np.float64).tiny), 0.0)
        return resistivity[:, None] * current, resistivity, spread

    def _law(self, current, critical) -> tuple:
        """(E (m, 3), superconductors' rho (s,), spread (s,)) at the element J (m, 3): diag(rho) J on the linear
        elements, the power law on the superconductors."""
        electric = self._rho * current
        if not self._nonlinear:
            return electric, None, None
        sc_field, resistivity, spread = self._sc_law(current[self._sc_positions], critical)
        electric[self._sc_positions] = sc_field
        return electric, resistivity, spread

    def _current(self, values) -> np.ndarray:
        return np.einsum('mk,mkc->mc', values[self._element_dofs], self._curls)

    def _operator(self, scale, current, resistivity, spread) -> tuple:
        """(reduced free-free tangent, revision): the constant part (c0 / dt) M + sum |K| C diag(rho) C^T per c0 / dt
        (a linear model keeps the matrix and its factor while it holds), plus the superconductors' |K| C D C^T."""
        key = scale_key(scale)
        if self._constant is None or self._constant[0] != key:
            self._constant = (key, scale * self._mass_data + self._curl_data)
            self._linear_key = None
        if not self._nonlinear:
            if self._linear_key is None:
                self._revision += 1
                self._linear_key = (key, self._pattern.reduced(self._constant[1]), self._revision)
            return self._linear_key[1], self._linear_key[2]
        if not (np.all(np.isfinite(resistivity)) and np.all(np.isfinite(spread))):
            raise FieldNotConverged(f'{self._label()}: non-finite dE/dJ (the power law overflowed): a shorter step')
        sc_current = current[self._sc_positions]
        response = np.einsum('sic,sc->si', self._sc_curls, sc_current)   # C J
        blocks = (resistivity[:, None, None] * self._sc_curl_outer
                  + (self._sc_volume * spread)[:, None, None] * response[:, :, None] * response[:, None, :])
        data = self._constant[1].copy()
        self._pattern.add(data, 1, blocks)
        self._revision += 1
        return self._pattern.reduced(data), self._revision

    def _attempt(self, time, dt, dt_previous) -> _HStep3:
        """One step of the scheme to `time` (no committed state changes): Newton with the exact convex line search;
        FieldNotConverged on failure."""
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
        log = active_log() if self._nonlinear else None
        stream = (IterationStream(f'{self.name}/newton', self.name, 'solving one time step of the E-J power law',
                                  'Newton with an exact line search on the step functional',
                                  'largest edge change / largest |h|', tolerance=self.tolerance,
                                  solve_label='time step') if log is not None else None)
        iterations = 0
        converged = False
        while iterations < self.max_iterations:
            iterations += 1
            current = self._current(values)
            electric, resistivity, spread = self._law(current, critical)
            residual = self._residual(values, scale, mass_history, electric)
            matrix, revision = self._operator(scale, current, resistivity, spread)
            free_residual = residual[self._free_index]
            solution = np.real(to_host(self._factor.solve(matrix, -free_residual, revision)))
            update = np.zeros(self.values.size)
            update[self._free_index] = solution
            size = float(np.abs(solution).max(initial=0.0))
            if not math.isfinite(size):
                raise FieldNotConverged(f'{self._label()}: non-finite Newton update at t = {time:.9g} s')
            relative = size / max(float(np.abs(values).max(initial=0.0)), np.finfo(np.float64).tiny)
            if log is not None:
                log.add(stream, iterations, relative)
            if relative <= self.tolerance or not self._nonlinear:   # linear: Phi is quadratic, the full step solves it
                values = values + update
                converged = True
                break
            alpha = self._line_search(update, solution, free_residual, current, electric, scale, critical, time)
            values = values + alpha * update
        self._newton_iterations += iterations
        if not converged:
            raise FieldNotConverged(f'{self._label()}: Newton did not converge in {self.max_iterations} iterations at '
                                    f't = {time:.9g} s (dt {dt:.3g} s)')
        current = self._current(values)
        electric, _, _ = self._law(current, critical)
        residual = self._residual(values, scale, mass_history, electric)
        held_power = float(values[self._held] @ residual[self._held])
        return _HStep3(time, dt, values, history, scale, current, electric, critical, held_power, iterations)

    def _residual(self, values, scale, mass_history, electric) -> np.ndarray:
        residual = scale * (self._mass @ values) - mass_history
        local = np.einsum('mkc,mc->mk', self._curls, electric) * self._volume[:, None]   # |K| C E
        residual += scatter_local(self.dofs.n_dofs, self._element_dofs, local)
        if not np.all(np.isfinite(residual)):
            raise FieldNotConverged(f'{self._label()}: non-finite residual (the power law overflowed: |J| >> J_c; '
                                    'a shorter step)')
        return residual

    def _line_search(self, update, solution, free_residual, current, electric, scale, critical, time) -> float:
        """Exact minimum of the convex Phi along the update: safeguarded 1D Newton on dPhi/dalpha = slope0 + alpha
        (dh^T (c0/dt) M dh + sum |K| dJ . diag(rho) dJ) + sum_sc |K| dJ . (E(J + alpha dJ) - E(J)), the bracket grown
        to ALPHA_MAX."""
        slope0 = float(solution @ free_residual)
        if not slope0 < 0.0:
            raise FieldNotConverged(f'{self._label()}: the Newton update is no descent direction at t = {time:.9g} s '
                                    f'(dPhi = {slope0:.3g})')
        change = self._current(update)
        curvature = (scale * float(update @ (self._mass @ update))
                     + float(np.einsum('m,mc,mc->', self._volume, self._rho, change * change)))
        positions = self._sc_positions
        sc_current, sc_change, sc_field = current[positions], change[positions], electric[positions]
        weighted = self._sc_volume[:, None] * sc_change

        def derivatives(alpha):
            self._line_search_evaluations += 1
            trial = sc_current + alpha * sc_change
            trial_field, resistivity, spread = self._sc_law(trial, critical)
            with np.errstate(over='ignore', invalid='ignore'):
                first = slope0 + alpha * curvature + float(np.einsum('sc,sc->', weighted, trial_field - sc_field))
                along = np.einsum('sc,sc->s', trial, sc_change)
                second = curvature + float(self._sc_volume
                                           @ (resistivity * np.einsum('sc,sc->s', sc_change, sc_change)
                                              + spread * along * along))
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
        """Commit the step: h, history, energies, loss records, element fields."""
        mass_values = self._mass @ step.values
        energy_old = 0.5 * float(self.values @ (self._mass @ self.values))
        energy_new = 0.5 * float(step.values @ mass_values)
        work = float(step.values @ (step.scale * mass_values - (self._mass @ step.history) / step.dt)) * step.dt
        density = np.einsum('mc,mc->m', step.field, step.current)   # W/m^3 per window element
        power = float(self._volume @ density)
        energies = self._energies
        energies['input_energy'] += step.dt * step.held_power
        energies['loss_energy'] += step.dt * power
        energies['loss_power'] = power
        energies['numerical_dissipation'] += work - (energy_new - energy_old)
        energies['magnetic_energy'] = energy_new
        self._loss_times.append(step.time)
        self._loss_totals.append(energies['loss_energy'])
        for region in self.superconductors:
            loss = float(self._volume[region.positions] @ density[region.positions])
            region.record(step.time, loss, step.dt * loss)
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
        if self._nonlinear:
            sc_current = step.current[self._sc_positions]
            ratio[self._sc_positions] = np.sqrt(np.einsum('sc,sc->s', sc_current, sc_current)) / step.critical
        columns = {'B_abs': np.sqrt(np.einsum('mc,mc->m', flux, flux)),
                   'H_abs': np.sqrt(np.einsum('mc,mc->m', mean_field, mean_field)),
                   'J_abs': np.sqrt(np.einsum('mc,mc->m', step.current, step.current)),
                   'q_loss': density, 'J_ratio': ratio}
        for index, axis in enumerate('xyz'):
            columns.update({f'B_{axis}': flux[:, index], f'H_{axis}': mean_field[:, index],
                            f'J_{axis}': step.current[:, index], f'E_{axis}': step.field[:, index]})
        for name, values in columns.items():
            full = self._element_values[name]
            full[self.elements] = values
            self._state[name][...] = self.xp.asarray(full, dtype=DTYPE)

    def _moment(self, positions, centre) -> np.ndarray:
        """1/2 int (r - centre) x J dV [A m^2] over the window elements at `positions` (J constant per element:
        exact with the element centroids)."""
        arms = self._centroids[positions] - centre
        return 0.5 * (self._volume[positions] @ np.cross(arms, self._element_current[positions]))

    def _drive_waveforms(self) -> list:
        if self.external is not None and any(value != 0.0 for value in self.external.flux):
            return [self.external.waveform]
        return []

    # --- helpers -------------------------------------------------------------
    def _label(self) -> str:
        return f"{self.type_label} '{self.name}'"

    def _outer(self, faces, what) -> np.ndarray:
        """Positions in outer_faces of mesh faces (ValueError unless all are outer window faces)."""
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        positions = np.minimum(np.searchsorted(self.outer_faces, faces), self.outer_faces.size - 1)
        if faces.size == 0 or not np.array_equal(self.outer_faces[positions], faces):
            raise ValueError(f'{self._label()}: {what} needs outer window faces')
        return positions

    def _host_material(self, name) -> np.ndarray:
        return np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64).reshape(-1)[self.elements]

    def _record_probes(self, time) -> None:
        for probe, element, _ in self.probes:
            probe.record_value(np.float32(self._element_values[probe.field_component][element]), time, True)
