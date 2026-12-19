"""magnetic_fields_h_transient_3d (MagneticHTransientFEMPhysics3D): the 3D H formulation of time-domain magnetics on a
tetrahedron mesh, for superconductors (isotropic E-J power law) and normal conductors in an applied uniform field, with
transport currents through conductors that cross the window, and model mirror planes.

Unknowns: H on lowest-order Nedelec (Whitney) edges of the window tetrahedra, one circulation h_e per edge
(fem.dofs3d.nedelec_dofs_3d degree 1, along the lower -> higher node: elements keep ascending nodes, so no signs).
J = curl H is constant per element: J_K = sum_k h_k curl W_k, curl W_ab = 2 grad L_a x grad L_b. Equation: mu dH/dt +
curl E(J) = 0 with E per element: superconductors E = rho(|J|) J, rho = (E_c / J_c) (|J| / J_c)^(n - 1) (isotropic power
law on |J|; Kim J_c(B) = J_c0 / (1 + |B| / B_0) at the element-mean B of the step start: one step lag), normal
conductors E_c = J_c / sigma_dc_cc per axis (diagonal; an element conducting along some axes only raises), every other
element E = rho_air J (air_resistivity). mu = mu0 diag(mu_dc_xx, _yy, _zz) in the Whitney mass; saturating elements
(saturation_polarization > 0 with mu_dc > 1, isotropic, or a bh_curve: add_bh_curve) follow B = mu(|H|) H
(h_saturation.SaturableMass, as h_formulation: the co-energy term (1 / dt) sum_q w_q [c0 W(H_q) - B_hist . H_q] at the 4
points of the degree-2 rule, exact for their Whitney mass; B_hist the BDF history of B, not H), out of M. No gauge: with
E = rho J in the air the step operator (c0 / dt) M + curl^T rho curl is SPD (the Whitney mass is definite on the whole
edge space), and every step keeps the discrete div(mu H) of the free nodes (the residual dotted with a node gradient is
G^T M (c0 h - hist)), so it stays 0 from rest.

Per step (backward Euler, or variable BDF2 dH/dt ~ (c0 h - hist) / dt, core.time_stepping) h minimises the convex Phi(h)
= (c0 / 2 dt) h^T M h - h^T M hist / dt + Phi_mag(h) + sum_K |K| U(J_K) (U' = E: U convex, rho nondecreasing in |J|)
over the free edges (Phi_mag the saturable elements' co-energy term; the discrete div B(H) of the free nodes is
conserved likewise). Newton tangent (c0 / dt) M + sum_K |K| C_K D_K C_K^T, C_K (6, 3) the element curls, D_K = dE/dJ:
rho I + (n - 1) rho J J^T / |J|^2 on superconductors (SPD for n >= 1), diag(1 / sigma_dc) or rho_air I elsewhere. One
real LDL^T through the 'linear' sparse_direct role on the free-free block of one FixedPatternCsr (group 0: the window
elements, their mass and linear curl data summed once per build, the constant part once per c0 / dt; group 1: the
superconductors' tangent blocks per iteration; the last group: the saturable elements' blocks); a changed tangent is
first re-solved by CG on the kept factor (as h_formulation: circuit.RecycledFactor reuse_tolerance), refactorised when
that fails or stalls. Line search: the exact minimum of the convex Phi along the update (safeguarded 1D Newton, as
h_formulation). Converged when the full Newton step is <= nonlinear_tolerance x max |h|. A failure raises
FieldNotConverged and the step is retaken shorter (StepController.newton_failed). A linear model (no superconductor, no
saturable element) solves once per step and keeps its factor while c0 / dt holds (operator_cache.scale_key).
adaptive_time_step: bdf_local_error of h (rtol time_tolerance, atol rtol x the peak |h|).

Boundary (outer window faces; every boundary face of the window must lie on one): faces without a feature hold n x H =
the applied field: B0 / mu0 f(t) of an external_field (exact edge circulations (B0 / mu0) . (p_hi - p_lo)) plus the
field of every transport conductor; perfect_magnetic_conductor and symmetry faces hold n x H = 0 (they win over the
applied field on shared edges); magnetic_insulation faces are natural (n x E = 0: B . n keeps its value, 0 from rest).
An edge shared by a held and a natural face is held. Every outer face whose three edges are held (conductor patches
excepted) must close under each held profile (circulation 0: no current through the boundary), else ValueError.

Transport currents (add_conductor): the conductor's elements must cross the window. Its boundary triangles on the
outer faces, minus those on even mirror planes it lies against, form exactly two patches (connected through shared
edges) on two different window sides at the default; I(t) > 0 flows from the patch on the side first in FACES_3D (x_lo,
x_hi, y_lo, y_hi, z_lo, z_hi) to the other. The patch interiors are natural (n x E = 0: the current enters normal to
the face, an equipotential end), their rims are held, and the default faces hold the field of an infinite straight line
current through the two (area-weighted) patch centroids and of its mirror images: edge circulation I d_phi / 2 pi about
the line, exact for any straight edge. That profile circles each patch rim exactly once (checked), so the held
boundary carries the net current itself: no Lagrange multiplier (every loop linking the conductor on the boundary is
held: the 2D type's constraint row would have no free edge). Exact boundary field for a straight round wire normal to
two opposite sides; other cross-sections differ by their multipole fields, a bent conductor by the bend (keep the faces
away from what is measured). The transport voltage is the conductor's share of the boundary work, V = p_c . R_held (p_c
its profile per unit drawn current on the held edges, R the step residual there): V I is the power its drive feeds in
(resistive and inductive). Refused at the build (ValueError): conductors with no patch (closed rings, bodies inside the
window: a ring's current needs a cut), one or more than two patches, both on one side, a patch on a set face, elements
that are neither superconducting nor of sigma_dc > 0, overlapping conductors or shared rim edges; with a nonzero
current also any magnetic_insulation / perfect_magnetic_conductor face off the mirror planes and two mirror planes on
one axis (an infinite row of images).

Model mirror planes (set_mirror_faces {face: sign of J}, core.mirror FACE_FEATURE_SIGNS / MIRROR_FEATURES): +1 (J even:
symmetry, or a perfect magnetic conductor on another physics' plane) holds n x H = 0 on the plane, -1 (J odd: magnetic
insulation, or an unset face on another physics' plane) is natural; the applied field must fit every plane
(mirror_fields, potential 'vector_3d'). Totals count the images: the window energies and losses x 2 per plane, its
magnetic moment that of the unfolded window, a region's totals x 2 per plane it reaches (touch_factor), its
magnetisation that of the joined region. A conductor lying against an even plane joins its image in parallel (the
feature current is the joined conductor's, the drawn part carries current / 2 per plane, one voltage); one reaching an
odd plane raises. Not here: anisotropic saturation (J_s with differing mu_dc axes raises), hysteresis and remanence (no
ja_* / remanence properties), curved elements (raise). The external field is held as n x H whatever the material on the
face: a saturable element there is well defined (its B is B(H), not the B0 of the feature).

Energy per accepted step: input = dt h_held^T R_held (the work of the held boundary field, the transport drives
included), loss = dt sum |K| E . J, magnetic W = (1/2) h^T M h + the saturable points' int H dB = H . B - W(H) (not mu
H^2 / 2), numerical dissipation h^T M (c0 h - hist) + sum_q w_q H . (c0 B - B_hist) - dW (backward Euler, linear: (1/2)
dh^T M dh); energy_balance_error = input - W - loss - dissipation = -dt h_free^T r_free (the
Newton residual)."""
import math
from collections import namedtuple
from dataclasses import dataclass, field

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FACES_3D, MU0, TETRAHEDRON_MESH
from ...core.iteration_log import IterationStream, active_log
from ...core.mirror import touch_factor
from ...core.monitors import FieldProbe
from ...core.solver_base import PhysicsSolver
from ...core.time_stepping import (BDF_SCHEMES, LAND_FRACTION, StepController, bdf_coefficients, bdf_local_error,
                                   error_norm)
from ...fem.assembly import scatter_local
from ...fem.dofs3d import _face_edges, lagrange_dofs_3d, nedelec_dofs_3d
from ...fem.elements3d import LOCAL_EDGES, REFERENCE_GRADIENTS_3D, piola_vectors_3d, tetrahedron_geometry
from ...fem.fixed_pattern import FixedPatternCsr
from ...fem.mesh3d import interface_faces, window_faces
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.renderer3d import LagrangeSampleRenderer
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS
from ...solvers.sparse_direct import CUDSS_BACK_ENDS, SparseDirectSolver
from .circuit import RecycledFactor, newton_reuse_tolerance
from .coils_general3d import patch_labels
from .h_formulation import (ALPHA_MAX, CLOSURE_TOLERANCE, DEFAULT_AIR_RESISTIVITY, DEFAULT_TIME_TOLERANCE,
                            ENERGY_NAMES, LINE_SEARCH_ITERATIONS, LINE_SEARCH_TOLERANCE, MAX_STEP_ATTEMPTS,
                            FieldNotConverged)
from .h_saturation import SaturableMass, saturating_elements
from .materials import MAGNETIC_AC_3D_SCHEMA, SATURATION_ARRAY
from .mirror_fields import check_external_field
from .operator_cache import scale_key
from .renderer import MAGNETIC_H_3D_FIELD_INFOS
from .saturation import bh_curve
from .superconductor import SuperconductorRegion, cycle_energy
from .waveforms import as_waveform, common_period, waveform_value

H3_FIELD_NAMES = ('B_abs', 'B_x', 'B_y', 'B_z', 'H_abs', 'H_x', 'H_y', 'H_z', 'J_abs', 'J_x', 'J_y', 'J_z', 'E_x',
                  'E_y', 'E_z', 'q_loss', 'J_ratio')
H3_PROBE_COMPONENTS = H3_FIELD_NAMES
H3_TIME_SCHEMES = BDF_SCHEMES                # ('backward_euler', 'bdf2')
PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
CONDUCTIVITY_NAMES = ('sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')
ASSEMBLY_CHUNK = 50_000                      # window elements per mass / linear-curl block stack of the build
# outer face kinds (set_insulation / set_perfect_magnetic_conductor / set_symmetry; the last call on a face wins)
APPLIED, INSULATION, PMC, SYMMETRY = 0, 1, 2, 3
_KIND_NAMES = {APPLIED: 'the default (applied field)', INSULATION: 'magnetic_insulation',
               PMC: 'perfect_magnetic_conductor', SYMMETRY: 'symmetry'}
LOOP_TOLERANCE = 1e-6                        # |circulation of a conductor's profile around its patch rim -+ 1|
LINE_CLEARANCE = 1e-9                        # x the window extent: a held node this close to a profile line raises
_A = np.array([a for a, _ in LOCAL_EDGES])   # local edge k runs from node _A[k] to node _B[k] (lower -> higher)
_B = np.array([b for _, b in LOCAL_EDGES])
_MOMENTS = (1.0 + np.eye(4)) / 20.0          # int L_p L_q dV / |K|
_P_AA, _P_AB = _MOMENTS[np.ix_(_A, _A)], _MOMENTS[np.ix_(_A, _B)]
_P_BA, _P_BB = _MOMENTS[np.ix_(_B, _A)], _MOMENTS[np.ix_(_B, _B)]

# An attempted step (_attempt -> _accept): end time, dt, the converged h, history (w_n h_n + w_prev h_n-1), c0 / dt,
# element J and E (m, 3), the superconductors' J_c, the held reaction power h_held^T R_held, the conductors' drawn
# currents and voltages, Newton iterations, the saturable elements' (stored energy, magnetic work dt h . r_mag,
# element-mean B (p, 3)) or None without them
_HStep3 = namedtuple('_HStep3', 'time dt values history scale current field critical held_power currents voltages '
                                'iterations saturable')


@dataclass(eq=False)
class HExternalField3D:
    """Uniform applied flux density (B_x, B_y, B_z) [T] x waveform, held as n x H = n x B / mu0 on the default outer
    faces."""
    name: str
    flux: tuple
    waveform: object

    def factor(self, time) -> float:
        return waveform_value(self.waveform, 1.0, 0.0, 0.0, time)


@dataclass(eq=False)
class TransportConductor3D:
    """One 'conductor' feature crossing the window: a net current amplitude x waveform through its (parallel) domains
    from the entry patch to the exit patch (module header), held by the boundary profile; its records. amplitude is the
    current of the joined conductor when it lies against even mirror planes (the drawn part carries amplitude /
    joined)."""
    name: str
    mask: np.ndarray                 # host bool (n_elements,)
    amplitude: float                 # A (0: no net current)
    waveform: object
    positions: np.ndarray = None     # positions among the window elements (build)
    ends: tuple = None               # area centroids [m] of the entry and exit patches (build)
    loops: tuple = None              # per patch (rim edges, outward circulation signs) (build)
    reached: frozenset = frozenset()   # even mirror faces it lies against (build)
    joined: float = 1.0              # 2 per reached plane: its images in parallel
    current: float = 0.0             # I of the drawn part at the latest step [A]
    voltage: float = 0.0             # V [V] of the latest step
    loss: float = 0.0                # int E . J dV of the latest step [W]
    energy: float = 0.0
    times: list = field(default_factory=list)
    energies: list = field(default_factory=list)

    def prescribed(self, time) -> float:
        """Current of the drawn part [A] at `time` (the joined conductor's / joined)."""
        return waveform_value(self.waveform, self.amplitude, 0.0, 0.0, time) / self.joined

    def clear(self) -> None:
        self.current = self.voltage = self.loss = self.energy = 0.0
        self.times.clear()
        self.energies.clear()

    def record(self, time, loss, energy_step) -> None:
        self.loss = loss
        self.energy += energy_step
        self.times.append(time)
        self.energies.append(self.energy)

    def cycle_loss(self, period) -> float:
        return cycle_energy(self.times, self.energies, period)


class MagneticHTransientFEMPhysics3D(PhysicsSolver):
    """Transient H formulation on a fem.domain3d.TetrahedronDomain (Whitney edges of the window elements; held outer
    edges: the applied field and the transport conductors' fields, perfect magnetic conductor, symmetry faces and even
    mirror planes 0; magnetic insulation faces, odd mirror planes and the conductors' patch interiors natural)."""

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
        self.mirror_faces = {}   # {face: sign of J} (set_mirror_faces)
        self._owns_host_solver = host_solver is None
        self.host_solver = SparseDirectSolver(backend=domain.backend.name) if host_solver is None else host_solver
        # SPD tangents: a changed one is re-solved by CG on the kept factor when that converges
        self._factor = RecycledFactor(self.host_solver, real=True, positive_definite=True,
                                      reuse_tolerance=newton_reuse_tolerance(self.tolerance))
        self._revision = 0
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Dof map, element geometry, outer faces (all applied: their side, owner, outward orientation); clears the
        features and probes; rest state."""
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
        sides = [window_faces(mesh, face) for face in FACES_3D]
        self.outer_faces, first = np.unique(np.concatenate(sides), return_index=True)
        self._side = np.repeat(np.arange(len(FACES_3D)), [faces.size for faces in sides])[first]   # FACES_3D index
        stray = np.setdiff1d(interface_faces(mesh, self.window), self.outer_faces)
        if stray.size:
            raise ValueError(f'{self._label()}: {stray.size} boundary faces of the window lie on no outer face (a '
                             'hole in the window): the H formulation needs one outer boundary')
        self._outer_face_edges = _face_edges(mesh, self.outer_faces)   # (k, 3): edges ab, ac, bc of each face
        self._face_kind = np.full(self.outer_faces.size, APPLIED, dtype=np.int8)
        bounds = np.array([float(value) for value in mesh.window], dtype=np.float64)
        self._planes = {face: bounds['xyz'.index(face[0]) + (3 if face.endswith('hi') else 0)] for face in FACES_3D}
        self._window_centre = 0.5 * (bounds[:3] + bounds[3:])
        self._extent = float(np.max(bounds[3:] - bounds[:3]))
        self._geometry()
        self._outer_geometry()
        self.superconductors, self.conductors, self.probes = [], [], []
        self.external = None
        self._bh_curves = []          # (host bool mesh-element mask, saturation.BHCurve), later wins
        self._saturable = None        # h_saturation.SaturableMass of the saturating elements (build), None: linear mu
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
        for region in (*self.superconductors, *self.conductors):
            region.clear()

    def finalize(self) -> None:
        """Materials, regions, held edges and the operator pattern now (bad inputs fail before the first step)."""
        self._build()

    def materials_changed(self, names) -> None:
        if set(names) & (set(self.material_schema) | {SATURATION_ARRAY}):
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

    @property
    def window_mirror_factor(self) -> float:
        """2 per model mirror plane: the window reaches every plane, so its energies and losses count each image."""
        return touch_factor(self.mirror_faces, self.mirror_faces)

    def scalars(self) -> dict:
        """Energies [J] (input_energy, magnetic_energy, loss_energy, numerical_dissipation, energy_balance_error),
        loss_power [W] of the latest step, cycle_loss [J] of the window over the last whole common drive period (0
        before one), magnetic_moment_x / _y / _z [A m^2] of the window (1/2 int (r - c) x J dV about the window centre,
        air currents included); per superconductor / conductor <name>_loss [W], _energy [J], _cycle_loss [J],
        _magnetization_x / _y / _z [A/m] (1/2 int (r - r_c) x J dV / V about its centroid); per conductor _current [A]
        (of the joined conductor) and _voltage [V]. With the mirror images: window totals x 2 per plane and the moment of
        the unfolded window, region totals x 2 per plane the region reaches and the magnetisation of the joined region
        (nan with two reached planes on one axis: an infinite row); {} before a step."""
        if self.n_steps == 0:
            return {}
        if not self._built:   # a restored solution: the region positions of the current features
            self._build()
        window = self.window_mirror_factor
        values = {name: window * value for name, value in self._energies.items()}
        values['energy_balance_error'] = (values['input_energy'] - values['magnetic_energy'] - values['loss_energy']
                                          - values['numerical_dissipation'])
        period = common_period(self._drive_waveforms())
        values['cycle_loss'] = window * cycle_energy(self._loss_times, self._loss_totals, period)
        moment = self._unfolded_moment(np.arange(self.elements.size), self._window_centre, self.mirror_faces)
        values.update({f'magnetic_moment_{axis}': float(moment[index]) for index, axis in enumerate('xyz')})
        for region, touched in zip((*self.superconductors, *self.conductors), self._region_faces):
            scale = touch_factor(self.mirror_faces, touched)
            volume = self._volume[region.positions]
            centre = (volume @ self._centroids[region.positions]) / float(volume.sum())
            magnetisation = self._unfolded_moment(region.positions, centre, touched) / (scale * float(volume.sum()))
            values.update({f'{region.name}_loss': scale * region.loss, f'{region.name}_energy': scale * region.energy,
                           f'{region.name}_cycle_loss': scale * region.cycle_loss(period)})
            values.update({f'{region.name}_magnetization_{axis}': float(magnetisation[index])
                           for index, axis in enumerate('xyz')})
        for conductor in self.conductors:
            values[f'{conductor.name}_current'] = conductor.current * conductor.joined
            values[f'{conductor.name}_voltage'] = conductor.voltage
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
                             for region in (*self.superconductors, *self.conductors)],
                 'conductors': [(conductor.current, conductor.voltage) for conductor in self.conductors]}
        if materials:
            state['materials'] = {name: np.asarray(to_host(getattr(self.domain.materials, name))).copy()
                                  for name in self.material_schema}
        return state

    def restore_solution(self, state) -> None:
        """The saved step; the time scheme restarts by backward Euler from it."""
        regions = (*self.superconductors, *self.conductors)
        if len(state['regions']) != len(regions) or state['values'].shape != self.values.shape:
            raise ValueError(f'{self._label()}: the saved state and this run differ in their dofs or regions')
        self.values = state['values'].copy()
        self.time, self.n_steps, self._peak = state['time'], state['n_steps'], state['peak']
        self._energies = dict(state['energies'])
        self._loss_times, self._loss_totals = (list(record) for record in state['loss_record'])
        self._mean_flux = state['mean_flux'].copy()
        self._element_current = state['element_current'].copy()
        self._element_values = {name: values.copy() for name, values in state['element_values'].items()}
        for region, (loss, energy, times, energies) in zip(regions, state['regions']):
            region.loss, region.energy, region.times, region.energies = loss, energy, list(times), list(energies)
        for conductor, (current, voltage) in zip(self.conductors, state['conductors']):
            conductor.current, conductor.voltage = current, voltage
        if 'materials' in state:
            for name, values in state['materials'].items():
                getattr(self.domain.materials, name)[...] = self.xp.asarray(values)
            self._built = False
        self._controller = None
        self._history = []
        for name in H3_FIELD_NAMES:
            self._state[name][...] = self.xp.asarray(self._element_values[name], dtype=DTYPE)

    # --- features -----------------------------------------------------------
    def set_mirror_faces(self, faces) -> None:
        """Model mirror planes on the window edge, {face: sign of J} (core.mirror.mirror_faces(spec, physics)): +1
        (J even, B normal to the plane) holds n x H = 0 there, -1 (J odd, B along it) is natural; totals count the
        images."""
        faces = {str(face): int(sign) for face, sign in dict(faces).items()}
        bad = [face for face, sign in faces.items() if face not in FACES_3D or sign not in (1, -1)]
        if bad:
            raise ValueError(f'{self._label()}: mirror faces need a face of {FACES_3D} and a sign +1 / -1, got '
                             f"{', '.join(f'{face}: {faces[face]}' for face in bad)}")
        self.mirror_faces = faces
        self._built = False

    def set_symmetry(self, faces) -> None:
        """Symmetry (n x H = 0 held: B crosses at right angles, J even) on outer window faces (mesh faces): they must
        lie on the +1 faces given to set_mirror_faces (checked at the build; the model path passes the plane there)."""
        self._face_kind[self._outer(faces, 'a symmetry plane')] = SYMMETRY
        self._built = False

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

    def add_conductor(self, name, mask, current=0.0, waveform='sine', frequency=50.0,
                      phase=0.0) -> TransportConductor3D:
        """Net transport current current x waveform [A] through the masked elements (superconducting or sigma_dc > 0,
        in parallel: one voltage), which must cross the window: two patches on two window sides at the default, the
        current flowing from the patch on the side first in FACES_3D to the other (module header); lying against even
        mirror planes it joins its images (current is the joined conductor's); 0: no net current."""
        if self.n_steps:
            raise ValueError(f'{self._label()}: conductors are added before the first step')
        if not math.isfinite(float(current)):
            raise ValueError(f"{self._label()}: conductor '{name}' needs a finite current, got {current}")
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != self.window.shape or not (mask & self.window).any():
            raise ValueError(f"{self._label()}: conductor '{name}' selects no window element")
        conductor = TransportConductor3D(name, mask, float(current), as_waveform(waveform, frequency, phase))
        self.conductors.append(conductor)
        self._built = False
        return conductor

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

    def _outer_geometry(self) -> None:
        """Per outer face: the position of its window element, the sign of its a -> b -> c circulation against the
        outward normal (ascending nodes a < b < c), its area and centroid."""
        mesh = self.domain.mesh
        position = np.full(self.window.size, -1, dtype=np.int64)
        position[self.elements] = np.arange(self.elements.size)
        sides = mesh.face_elements[self.outer_faces].astype(np.int64)            # (k, 2), -1 none
        members = np.where(sides >= 0, position[np.maximum(sides, 0)], -1)
        owner = np.where(members[:, 0] >= 0, members[:, 0], members[:, 1])
        if (owner < 0).any() or ((members >= 0).sum(axis=1) != 1).any():
            raise ValueError(f'{self._label()}: an outer window face does not border exactly one window element')
        corners = mesh.points[mesh.faces[self.outer_faces]].astype(np.float64)   # (k, 3, 3)
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self._outer_owner = owner
        self._outer_centres = corners.mean(axis=1)
        self._outer_sign = np.where(np.einsum('kc,kc->k', normal, self._outer_centres - self._centroids[owner]) > 0.0,
                                    1.0, -1.0)
        self._outer_area = 0.5 * np.sqrt(np.einsum('kc,kc->k', normal, normal))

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
        """Materials (mu, the linear resistivities), the superconductor law arrays, the face conditions with the mirror
        planes, the conductors' patches, the held edges with their applied and conductor profiles, the operator pattern
        with the mass and linear curl data; ValueError on inconsistent inputs."""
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
        self._saturable = self._bind_saturable(mu)
        self._rho = np.where(conducting, 1.0 / np.where(conducting, sigma, 1.0), self.air_resistivity)
        self._rho[superconducting] = 0.0
        positions = [region.positions for region in self.superconductors]
        self._sc_positions = np.concatenate(positions) if positions else np.zeros(0, dtype=np.int64)
        self._superconducting = bool(self._sc_positions.size)
        self._nonlinear = self._superconducting or self._saturable is not None
        self._sc_index = np.concatenate([np.full(p.size, r.power_index) for p, r in
                                         zip(positions, self.superconductors)]) if positions else np.zeros(0)
        self._sc_field = np.concatenate([np.full(p.size, r.critical_field) for p, r in
                                         zip(positions, self.superconductors)]) if positions else np.zeros(0)
        self._sc_curls = self._curls[self._sc_positions]
        self._sc_volume = self._volume[self._sc_positions]
        self._sc_curl_outer = (self._sc_volume[:, None, None]
                               * np.einsum('sic,sjc->sij', self._sc_curls, self._sc_curls))   # |K| C C^T
        self._face_conditions()
        self._bind_conductors(superconducting | conducting.all(axis=1))
        self._bind_held()
        self._region_faces = ([self._reached(region.positions) for region in self.superconductors]
                              + [conductor.reached for conductor in self.conductors])
        free = self._used.copy()
        free[self._held] = False
        n_free = int(free.sum())
        if n_free == 0:
            raise ValueError(f'{self._label()}: every edge is held: nothing to solve')
        if self.host_solver.back_end not in CUDSS_BACK_ENDS and n_free > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
            raise ValueError(f'{self._label()}: {n_free:,} unknowns exceed the {SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit '
                             'of the host direct solver: coarsen the mesh or run on the gpu with cuDSS')
        groups = [self._element_dofs] + ([self._element_dofs[self._sc_positions]] if self._superconducting else [])
        if self._saturable is not None:   # their tangent blocks per Newton iteration
            groups.append(self._saturable.dofs)
        self._saturable_group = len(groups) - 1
        pattern = FixedPatternCsr(self.dofs.n_dofs, groups, free=free)
        mass_data, curl_data = pattern.zeros(), pattern.zeros()
        linear_mu = self._mu
        if self._saturable is not None:   # their magnetic term is the quadrature one: M holds the linear elements only
            linear_mu = self._mu.copy()
            linear_mu[self._saturable.positions] = 0.0
        for start in range(0, self.elements.size, ASSEMBLY_CHUNK):
            chunk = np.arange(start, min(start + ASSEMBLY_CHUNK, self.elements.size))
            pattern.add(mass_data, 0, self._mass_blocks(chunk, linear_mu[chunk]), elements=chunk)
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

    def _bind_saturable(self, mu):
        """SaturableMass of the saturating window elements (J_s > 0 with mu_dc > 1, isotropic; bh_curve masks), None
        without one: the Whitney functions W_ab = L_a grad L_b - L_b grad L_a at the 4 points of the degree-2 rule
        (exact for the Whitney mass), weights 6 |K| w_q."""
        polarization = (self._host_material(SATURATION_ARRAY)
                        if SATURATION_ARRAY in self.domain.materials.property_names() else None)
        tables = [(mask[self.elements], curve) for mask, curve in self._bh_curves]
        positions, curve_index = saturating_elements(self._label(), mu, polarization, tables)
        if positions.size == 0:
            return None
        rule = tetrahedron_rule(2)
        lam = np.column_stack([1.0 - rule.points.sum(axis=1), rule.points])   # (q, 4) barycentric (symmetric rule)
        grads = self._grads[positions]
        basis = (lam[None, :, _A, None] * grads[:, None, _B, :] - lam[None, :, _B, None] * grads[:, None, _A, :])
        weights = 6.0 * self._volume[positions, None] * rule.weights[None, :]
        return SaturableMass(positions, self._element_dofs[positions], basis, weights, mu[positions, 0],
                             np.zeros(positions.size) if polarization is None else polarization[positions],
                             curve_index, [curve for _, curve in tables], self._label())

    def _face_conditions(self) -> None:
        """Per outer face: its mirror-plane sign (0 off the planes), natural (magnetic insulation, odd planes) and held
        at 0 (perfect magnetic conductor, symmetry, even planes); ValueError on contradicting conditions."""
        plane = np.zeros(self.outer_faces.size, dtype=np.int8)
        for face, sign in self.mirror_faces.items():
            plane[self._side == FACES_3D.index(face)] = sign
        kind = self._face_kind
        for clash, text in (((kind == SYMMETRY) & (plane <= 0), 'symmetry faces lie on no even mirror face (scripts: '
                                                                'set_mirror_faces({face: 1}) for each symmetry face)'),
                            ((kind == INSULATION) & (plane > 0), 'magnetic insulation on an even mirror plane'),
                            ((kind == PMC) & (plane < 0), 'a perfect magnetic conductor on an odd mirror plane')):
            if clash.any():
                raise ValueError(f'{self._label()}: {text} ({int(clash.sum())} faces)')
        self._plane = plane
        self._natural_face = (kind == INSULATION) | (plane < 0)
        self._zero_face = (kind == PMC) | (kind == SYMMETRY) | (plane > 0)

    def _reached(self, positions) -> frozenset:
        """Model mirror faces on which a window element at `positions` has an outer face."""
        if not self.mirror_faces:
            return frozenset()
        member = np.zeros(self.elements.size, dtype=bool)
        member[positions] = True
        sides = np.unique(self._side[member[self._outer_owner]])
        return frozenset(FACES_3D[side] for side in sides if FACES_3D[side] in self.mirror_faces)

    def _bind_conductors(self, conductive) -> None:
        """Per conductor (conductive: bool per window position, superconducting or sigma_dc > 0): its positions, the
        mirror faces it reaches (even: joined; odd: ValueError), its two patches (entry first: the side first in
        FACES_3D) with their rim loops (edges, outward circulation signs) and area centroids; the patch-interior edges
        (natural) and the patch faces of all conductors; ValueError for the refusals of the module header."""
        n_dofs = self.dofs.n_dofs
        taken = np.zeros(self.elements.size, dtype=bool)
        rims = np.zeros(n_dofs, dtype=bool)
        self._patch_interior = np.zeros(n_dofs, dtype=bool)
        self._patch_face = np.zeros(self.outer_faces.size, dtype=bool)
        driven = [conductor.name for conductor in self.conductors if conductor.amplitude != 0.0]
        if driven:
            set_faces = np.isin(self._face_kind, (INSULATION, PMC)) & (self._plane == 0)
            if set_faces.any():
                sides = ', '.join(FACES_3D[side] for side in np.unique(self._side[set_faces]))
                raise ValueError(f"{self._label()}: conductor '{driven[0]}' carries a transport current: every outer "
                                 'face that is no mirror plane must hold the applied field and the conductors\' '
                                 f'fields, but {sides} {"is" if "," not in sides else "are"} set by '
                                 'magnetic_insulation / perfect_magnetic_conductor')
            if self._image_maps() is None:
                raise ValueError(f"{self._label()}: conductor '{driven[0]}' carries a transport current between two "
                                 f"mirror planes on one axis ({', '.join(sorted(self.mirror_faces))}): its images "
                                 'would form an infinite row; model the window up to one plane per axis')
        for conductor in self.conductors:
            label = f"{self._label()}: conductor '{conductor.name}'"
            positions = np.flatnonzero(conductor.mask[self.elements])
            if taken[positions].any():
                raise ValueError(f'{label} overlaps another conductor')
            passive = ~conductive[positions]
            if passive.any():
                raise ValueError(f'{label} has {int(passive.sum())} elements that are neither superconducting nor of '
                                 'sigma_dc > 0 (the current would flow through the air resistivity)')
            taken[positions] = True
            member = np.zeros(self.elements.size, dtype=bool)
            member[positions] = True
            owned = np.flatnonzero(member[self._outer_owner])           # its outer faces (positions in outer_faces)
            plane = self._plane[owned]
            odd = sorted({FACES_3D[side] for side in self._side[owned[plane < 0]]})
            if odd:
                raise ValueError(f"{label} reaches the mirror plane(s) {', '.join(odd)}, where the current is odd "
                                 '(magnetic insulation): its image would carry the opposite current, which one '
                                 'conductor cannot. Keep it off the plane (its image is then a separate conductor), or '
                                 'use a symmetry face there')
            reached = frozenset(FACES_3D[side] for side in self._side[owned[plane > 0]])
            crossing = owned[plane == 0]
            set_kind = self._face_kind[crossing] != APPLIED
            if set_kind.any():
                kinds = sorted({_KIND_NAMES[kind] for kind in self._face_kind[crossing[set_kind]]})
                sides = sorted({FACES_3D[side] for side in self._side[crossing[set_kind]]})
                raise ValueError(f"{label} meets the window side(s) {', '.join(sides)} set by {', '.join(kinds)}: the "
                                 'sides it crosses must hold the default (the applied field and its current)')
            labels, count = patch_labels(self._outer_face_edges[crossing])
            if count != 2:
                reason = ('it meets no window side: a closed ring or a body inside the window (a ring\'s current needs '
                          'a cut, not supported; a body inside needs no conductor feature)' if count == 0 else
                          f'it meets the window sides in {count} connected patch(es): it must enter through one side '
                          'and leave through another, off the other sides (air around it) and off the window edges '
                          '(one feature per strand)')
                raise ValueError(f'{label} must cross the window, but {reason}')
            patches = sorted((crossing[labels == index] for index in range(2)), key=lambda patch: self._side[patch].min())
            sides = [np.unique(self._side[patch]) for patch in patches]
            if any(side.size != 1 for side in sides) or sides[0][0] == sides[1][0]:
                names = ' and '.join('/'.join(FACES_3D[index] for index in side) for side in sides)
                raise ValueError(f'{label} crosses the window sides {names}: each patch must lie on one side and the '
                                 'two on different sides (it enters through one, leaves through another)')
            loops, ends = [], []
            for patch in patches:
                edges, signs, inner = self._patch_loop(patch)
                if rims[edges].any():
                    raise ValueError(f'{label} shares a patch edge with another conductor (join them in one feature: '
                                     'its domains are in parallel)')
                rims[edges] = True
                self._patch_interior[inner] = True
                self._patch_face[patch] = True
                area = self._outer_area[patch]
                loops.append((edges, signs))
                ends.append((area @ self._outer_centres[patch]) / float(area.sum()))
            conductor.positions, conductor.loops, conductor.ends = positions, tuple(loops), tuple(ends)
            conductor.reached = reached
            conductor.joined = touch_factor(self.mirror_faces, reached)

    def _patch_loop(self, patch) -> tuple:
        """(rim edges, their signs, interior edges) of a patch of outer faces: the sum of the faces' circulations
        a -> b -> c -> a oriented by the outward normal (the outward flux of J through the patch per edge value); the
        interior edges cancel."""
        edges = self._outer_face_edges[patch]                                   # (p, 3): ab, ac, bc
        signs = np.repeat(self._outer_sign[patch][:, None], 3, axis=1) * np.array([1.0, -1.0, 1.0])
        unique, inverse = np.unique(edges.ravel(), return_inverse=True)
        sums = np.bincount(inverse, weights=signs.ravel(), minlength=unique.size)
        rim = np.abs(sums) > 0.5   # +-1 on the rim, 0 inside (exact sums of +-1)
        return unique[rim], np.sign(sums[rim]), unique[~rim]

    def _bind_held(self) -> None:
        """Held edges (outer edges of a face that is not natural, the conductors' patch interiors excepted), their
        applied profile per unit waveform and each conductor's profile per unit drawn current (0 on perfect magnetic
        conductor, symmetry and even-plane edges); ValueError when a face with three held edges (patches excepted) does
        not close under a profile, or a conductor profile does not circle its patch rims once."""
        n_dofs = self.dofs.n_dofs
        face_edges = self._outer_face_edges
        held = np.zeros(n_dofs, dtype=bool)
        held[face_edges[~self._natural_face].ravel()] = True
        held &= ~self._patch_interior
        zero = np.zeros(n_dofs, dtype=bool)
        zero[face_edges[self._zero_face].ravel()] = True
        self._held = np.flatnonzero(held)
        applied = ~zero[self._held]
        mesh = self.domain.mesh
        edges = mesh.edges[self._held].astype(np.int64)   # degree 1: dof = mesh edge, lower node first
        self._held_low = mesh.points[edges[:, 0]].astype(np.float64)
        self._held_high = mesh.points[edges[:, 1]].astype(np.float64)
        closed = held[face_edges].all(axis=1) & ~self._patch_face

        def full(profile):
            values = np.zeros(n_dofs)
            values[self._held] = profile
            return values

        def check_closed(profile, what):
            values = full(profile)[face_edges[closed]]                     # (k, 3): ab, ac, bc
            circulation = values[:, 0] + values[:, 2] - values[:, 1]       # a -> b -> c -> a
            bad = np.abs(circulation) > CLOSURE_TOLERANCE * np.abs(values).sum(axis=1)
            if bad.any():
                raise ValueError(f'{self._label()}: {what} leaves {int(bad.sum())} held outer faces unclosed (largest '
                                 f'circulation {float(np.abs(circulation).max()):.6g} A: a current through the '
                                 'boundary)')

        self._external_profile = np.zeros(self._held.size)
        if self.external is not None:
            check_external_field(self.mirror_faces, self.external.flux, 'vector_3d', self._label())
            strength = np.array(self.external.flux) / MU0
            self._external_profile = np.where(applied, (self._held_high - self._held_low) @ strength, 0.0)
            check_closed(self._external_profile,
                         f"external_field '{self.external.name}' with the perfect magnetic conductor / symmetry faces "
                         '(a perfect_magnetic_conductor face needs the applied field normal to it, or use '
                         'magnetic_insulation there)')
            for conductor in self.conductors:
                for edges_loop, signs in conductor.loops:
                    values = full(self._external_profile)[edges_loop]
                    if abs(float(signs @ values)) > CLOSURE_TOLERANCE * max(float(np.abs(values).sum()), 1e-300):
                        raise ValueError(f"{self._label()}: external_field '{self.external.name}' drives a net current "
                                         f"through conductor '{conductor.name}' (its held faces do not close around "
                                         'the patch)')
        images = self._image_maps()
        profiles = []
        for conductor in self.conductors:
            profile = np.zeros(self._held.size)
            if conductor.amplitude != 0.0:
                start, end = conductor.ends
                for reflect, sign in images:
                    profile += sign * self._line_profile(reflect(start), reflect(end))
                profile = np.where(applied, profile, 0.0)
                check_closed(profile, f"the field of conductor '{conductor.name}' (its line through the patch "
                                      'centroids, or an image line, passes through a held face)')
                for (edges_loop, signs), expected in zip(conductor.loops, (-1.0, 1.0)):   # outward flux: in, then out
                    circles = float(signs @ full(profile)[edges_loop])
                    if abs(circles - expected) > LOOP_TOLERANCE:
                        raise ValueError(f"{self._label()}: the field of conductor '{conductor.name}' circles a patch "
                                         f'{circles:.6g} times (expected {expected:+g}): a patch centroid lies outside '
                                         'its patch (a curved or ring-shaped cross-section)?')
            profiles.append(profile)
        self._conductor_profiles = np.array(profiles).reshape(len(profiles), self._held.size)

    def _image_maps(self):
        """[(reflect(point) -> point, sign)] of the identity and the mirror images across the model mirror planes
        (sign: the product of the plane signs); None with two planes on one axis (an infinite row of images)."""
        planes = {}
        for face, sign in self.mirror_faces.items():
            axis = 'xyz'.index(face[0])
            if axis in planes:
                return None
            planes[axis] = (self._planes[face], sign)
        maps = [((), 1)]
        for axis, (coordinate, sign) in planes.items():
            maps += [(reflections + ((axis, coordinate),), image_sign * sign) for reflections, image_sign in maps]

        def reflector(reflections):
            def reflect(point):
                point = np.array(point, dtype=np.float64)
                for axis, coordinate in reflections:
                    point[axis] = 2.0 * coordinate - point[axis]
                return point
            return reflect
        return [(reflector(reflections), sign) for reflections, sign in maps]

    def _line_profile(self, start, end) -> np.ndarray:
        """Circulation along each held edge of the field of a unit current on the infinite line through start -> end
        (along start -> end): d_phi / 2 pi of the edge about the line (exact for a straight edge: the field lies in the
        planes normal to the line, the 2D line-current field there); ValueError when a held node lies on the line."""
        direction = np.asarray(end, dtype=np.float64) - start
        length = float(np.linalg.norm(direction))
        if not length > LINE_CLEARANCE * self._extent:
            raise ValueError(f'{self._label()}: a conductor line has coincident ends')
        direction /= length

        def across(points):
            offset = points - start
            return offset - np.outer(offset @ direction, direction)

        low, high = across(self._held_low), across(self._held_high)
        clearance = min(float(np.sqrt(np.einsum('ec,ec->e', low, low)).min(initial=np.inf)),
                        float(np.sqrt(np.einsum('ec,ec->e', high, high)).min(initial=np.inf)))
        if not clearance > LINE_CLEARANCE * self._extent:
            raise ValueError(f'{self._label()}: a held outer node lies on the line of a transport conductor (or of '
                             'its mirror image)')
        angle = np.arctan2(np.cross(low, high) @ direction, np.einsum('ec,ec->e', low, high))
        return angle / (2.0 * math.pi)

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
        if not self._superconducting:
            return electric, None, None
        sc_field, resistivity, spread = self._sc_law(current[self._sc_positions], critical)
        electric[self._sc_positions] = sc_field
        return electric, resistivity, spread

    def _current(self, values) -> np.ndarray:
        return np.einsum('mk,mkc->mc', values[self._element_dofs], self._curls)

    def _operator(self, scale, current, resistivity, spread, magnetic=None) -> tuple:
        """(reduced free-free tangent, revision): the constant part (c0 / dt) M + sum |K| C diag(rho) C^T per c0 / dt
        (a linear model keeps the matrix and its factor while it holds), plus the superconductors' |K| C D C^T and the
        saturable elements' (c0 / dt) sum_q w_q W_i . dB/dH W_j."""
        key = scale_key(scale)
        if self._constant is None or self._constant[0] != key:
            self._constant = (key, scale * self._mass_data + self._curl_data)
            self._linear_key = None
        if not self._nonlinear:
            if self._linear_key is None:
                self._revision += 1
                self._linear_key = (key, self._pattern.reduced(self._constant[1]), self._revision)
            return self._linear_key[1], self._linear_key[2]
        data = self._constant[1].copy()
        if self._superconducting:
            if not (np.all(np.isfinite(resistivity)) and np.all(np.isfinite(spread))):
                raise FieldNotConverged(f'{self._label()}: non-finite dE/dJ (the power law overflowed): a shorter '
                                        'step')
            sc_current = current[self._sc_positions]
            response = np.einsum('sic,sc->si', self._sc_curls, sc_current)   # C J
            blocks = (resistivity[:, None, None] * self._sc_curl_outer
                      + (self._sc_volume * spread)[:, None, None] * response[:, :, None] * response[:, None, :])
            self._pattern.add(data, 1, blocks)
        if magnetic is not None:
            self._pattern.add(data, self._saturable_group, scale * self._saturable.tangent(magnetic[1]))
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
        flux_history = self._flux_history(weight, weight_previous, dt)
        critical = self._critical()
        values = self.values.copy()
        values[self._held] = self._held_values(time)
        log = active_log() if self._nonlinear else None
        task = ' and '.join(text for text, present in (('the E-J power law', self._superconducting),
                                                       ('the saturation curves', self._saturable is not None))
                            if present)
        stream = (IterationStream(f'{self.name}/newton', self.name, f'solving one time step of {task}',
                                  'Newton with an exact line search on the step functional',
                                  'largest edge change / largest |h|', tolerance=self.tolerance,
                                  solve_label='time step') if log is not None else None)
        iterations = 0
        converged = False
        while iterations < self.max_iterations:
            iterations += 1
            current = self._current(values)
            electric, resistivity, spread = self._law(current, critical)
            magnetic = self._magnetic(values, scale, flux_history)
            residual = self._residual(values, scale, mass_history, electric, magnetic)
            matrix, revision = self._operator(scale, current, resistivity, spread, magnetic)
            free_residual = residual[self._free_index]
            # a kept-factor re-solve is judged against the state (max |h|: the convergence test's scale)
            solution = np.real(to_host(self._factor.solve(matrix, -free_residual, revision,
                                                          reference=float(np.abs(values).max(initial=0.0)))))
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
            alpha = self._line_search(update, solution, free_residual, current, electric, scale, critical, time,
                                      magnetic)
            values = values + alpha * update
        self._newton_iterations += iterations
        if not converged:
            raise FieldNotConverged(f'{self._label()}: Newton did not converge in {self.max_iterations} iterations at '
                                    f't = {time:.9g} s (dt {dt:.3g} s)')
        current = self._current(values)
        electric, _, _ = self._law(current, critical)
        magnetic = self._magnetic(values, scale, flux_history)
        residual = self._residual(values, scale, mass_history, electric, magnetic)
        held_power = float(values[self._held] @ residual[self._held])
        currents = np.array([conductor.prescribed(time) for conductor in self.conductors])
        voltages = self._conductor_profiles @ residual[self._held]   # each drive's boundary work per drawn ampere
        saturable = None
        if magnetic is not None:
            field, terms, forces = magnetic
            mass = self._saturable
            saturable = (mass.stored_energy(field, terms), dt * mass.work(field, forces), mass.mean_flux(terms))
        return _HStep3(time, dt, values, history, scale, current, electric, critical, held_power, currents, voltages,
                       iterations, saturable)

    def _flux_history(self, weight, weight_previous, dt):
        """B_hist / dt (p, q, 3) at the saturable points: the BDF history combines B, not H (w_n B(H_n) + w_prev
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

    def _residual(self, values, scale, mass_history, electric, magnetic=None) -> np.ndarray:
        residual = scale * (self._mass @ values) - mass_history
        local = np.einsum('mkc,mc->mk', self._curls, electric) * self._volume[:, None]   # |K| C E
        residual += scatter_local(self.dofs.n_dofs, self._element_dofs, local)
        if magnetic is not None:
            residual += scatter_local(self.dofs.n_dofs, self._saturable.dofs, self._saturable.forces(magnetic[2]))
        if not np.all(np.isfinite(residual)):
            raise FieldNotConverged(f'{self._label()}: non-finite residual (the power law overflowed: |J| >> J_c; '
                                    'a shorter step)')
        return residual

    def _line_search(self, update, solution, free_residual, current, electric, scale, critical, time,
                     magnetic=None) -> float:
        """Exact minimum of the convex Phi along the update: safeguarded 1D Newton on dPhi/dalpha = slope0 + alpha
        (dh^T (c0/dt) M dh + sum |K| dJ . diag(rho) dJ) + sum_sc |K| dJ . (E(J + alpha dJ) - E(J)) + (c0/dt) sum_q w_q
        dH . (B(H + alpha dH) - B(H)) (the saturable points: the co-energy W along the direction), the bracket grown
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
        if magnetic is not None:
            mass, point_field, point_flux = self._saturable, magnetic[0], magnetic[1].flux
            point_change = mass.field(update)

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
            if magnetic is not None:
                along_field, bend = mass.line_terms(point_field, point_change, point_flux, alpha)
                first, second = first + scale * along_field, second + scale * bend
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
        energy_old = 0.5 * float(self.values @ (self._mass @ self.values)) + self._saturable_energy(self.values)
        energy_new = 0.5 * float(step.values @ mass_values)
        work = float(step.values @ (step.scale * mass_values - (self._mass @ step.history) / step.dt)) * step.dt
        if step.saturable is not None:   # int H dB = H . B - W and the work H . (c0 B - B_hist) of the saturable points
            energy_new += step.saturable[0]
            work += step.saturable[1]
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
        for conductor, current, voltage in zip(self.conductors, step.currents, step.voltages):
            loss = float(self._volume[conductor.positions] @ density[conductor.positions])
            conductor.current, conductor.voltage = float(current), float(voltage)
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
        if step.saturable is not None:   # the point mean of B(H)
            flux[self._saturable.positions] = step.saturable[2]
        self._mean_flux = flux
        ratio = np.zeros(self.elements.size)
        if self._superconducting:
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

    def _unfolded_moment(self, positions, centre, touched) -> np.ndarray:
        """1/2 int (r - c) x J dV [A m^2] of the window elements at `positions` joined with their images across the
        mirror planes `touched`: c = centre with each plane's coordinate, a plane normal to axis a of sign s multiplies
        the a part by (1 + s) and the others by (1 - s) (J polar: m' = -s R m about a point on the plane); nan with two
        planes on one axis (an infinite row of images)."""
        axes = [face[0] for face in touched]
        if len(set(axes)) != len(axes):
            return np.full(3, np.nan)
        centre = np.array(centre, dtype=np.float64)
        factors = np.ones(3)
        for face in touched:
            axis, sign = 'xyz'.index(face[0]), self.mirror_faces[face]
            centre[axis] = self._planes[face]
            part = np.full(3, 1.0 - sign)
            part[axis] = 1.0 + sign
            factors *= part
        return factors * self._moment(positions, centre)

    def _moment(self, positions, centre) -> np.ndarray:
        """1/2 int (r - centre) x J dV [A m^2] over the window elements at `positions` (J constant per element:
        exact with the element centroids)."""
        arms = self._centroids[positions] - centre
        return 0.5 * (self._volume[positions] @ np.cross(arms, self._element_current[positions]))

    def _drive_waveforms(self) -> list:
        waveforms = [conductor.waveform for conductor in self.conductors if conductor.amplitude != 0.0]
        if self.external is not None and any(value != 0.0 for value in self.external.flux):
            waveforms.append(self.external.waveform)
        return waveforms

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
