"""magnetostatics_3d on a tetrahedron mesh (the FEM analogue of solver3d.py): the reduced scalar potential u = mu0 phi_m
by Lagrange P1 / P2 (fem.diffusion3d) with C = mu_dc per axis; the drive w = mu0 T + B_r / mu_dc enters as the gradient
load int grad v . mu w (coil T as Nedelec-1 edge integrals, coils3d), symmetry (u = 0) / insulation faces, ideal-iron
held elements, a uniform external field on the window faces' dofs, a corner anchor, a saturation loop on ln mu per
element, Newton on the convex co-energy with nonlinear magnets (magnet_newton3d); open space beyond the window by an
infinite-element layer or a FEM-BEM exterior; energy, coil flux linkage and the coils' Lorentz force / torque
(body_totals) by exact quadrature. State per element (D12), phi_m nodal."""
# BEM exterior (set_bem_exterior; fem.bem_coupling). The weak form is int mu grad u . grad v - int grad v . (mu mu0 T +
# B_r) = -int_Gamma B_n v (B_n out of the window, continuous). Outside, air without coil field: B = -grad u, so B_n =
# -du/dn = (S u) and the exterior coefficient in the units of u = mu0 phi_m is mu_r = 1: the block joins as it is, SPD.
# Only the total B_n enters, so mu != 1, a remanence, a magnet law or saturating iron beside Gamma need nothing. The
# one condition is on T: H_t = T_t - grad_s u / mu0 is continuous with a u single-valued on Gamma only if n x T = 0
# there (T_n is free: a coil end flush with Gamma), i.e. every Nedelec-1 dof of T on the edges of Gamma is 0
# (_check_exterior_coils). With v = u the discrete energies add up to W_window + W_exterior = I Lambda / 2, W_exterior =
# u . D u / (2 mu0) (images included: the drawn part of the exterior, unfolded like the window's energy).
import copy
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host, write_host_into
from ...core.body_totals import reached_planes, totals_scalars, unfold_totals
from ...core.constants import DTYPE, FACES_3D, MU0
from ...core.damped_iteration import DampedIteration, DampingSettings
from ...core.fv_diffusion import host_copies, write_host_copies
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.solver_base import quasi_static_step
from ...fem.assembly3d import (assemble_lagrange_gradient_load_3d, assemble_lagrange_stiffness_3d, point_values_3d,
                               rule_values_3d)
from ...fem.diffusion3d import FEMDiffusionPhysicsBase3D, coefficient_tensor_3d
from ...fem.dofs3d import nedelec_dofs_3d
from ...fem.elements3d import tetrahedron_geometry
from ...fem.field_samplers import ElementLinearVectorSampler, ElementVectorSampler
from ...fem.mesh3d import sliver_warnings
from ...fem.quadrature3d import tetrahedron_rule
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_lagrange_3d, evaluate_nedelec_3d
from .coils_general3d import coil_per_ampere, open_terminal
from .fields import (MAGNETIC_3D_CURRENT_NAMES, MAGNETIC_3D_FIELD_NAMES, MAGNETIC_3D_PERMEABILITY_NAME,
                     MAGNETIC_3D_PROBE_COMPONENTS)
from .materials import (MAGNETIC_3D_SCHEMA, MAGNETIZATION_SCALE_ARRAY, PERMEABILITY_3D_ARRAYS, REMANENCE_3D_ARRAYS,
                        SATURATION_ARRAY, check_vacuum_layer)
from .lorentz3d import rule_positions
from .magnet_law import MAGNET_ARRAYS, MAGNET_COERCIVITY, MAGNET_KNEE_WIDTH, MAGNET_SATURATION, magnet_law_from_arrays
from .magnet_newton3d import CurveRegion, MagnetRegion, NonlinearMagnets3D
from .mirror_totals import MirrorTotals, element_touched_faces
from .renderer import MAGNETIC_3D_FIELD_INFOS
from .saturation import (ANDERSON_DEPTH, TENSOR_NONLINEAR_METHODS, bh_curve, curve_energy_density, nonlinear_set,
                         run_saturation_loop, saturation_coenergy_terms, saturation_curve_terms,
                         saturation_permeability, tabulated_coenergy_terms, tabulated_curve_terms,
                         tabulated_reluctivity)
from .solver3d import REMEDY_TEXT_3D
from .thin_layers import sheet_stiffness_3d

RULE_DEGREE = 2          # exact for every product here: affine elements, P0 mu, linear B (P2 grad u, Nedelec-1 T)
POST_CHUNK = 20_000      # elements per post-processing / load block (bounds the (m, q, 10, 3) P2 temporaries)
EXTERIOR_COIL_TOLERANCE = 1e-9    # coil T on an exterior edge over the coil's largest edge value: above it refused
EXTERIOR_FLUX_TOLERANCE = 1e-2   # |net| / sum of |nodal| flux into the exterior beside held iron: above it a warning
COIL_FIELD_CACHE_BYTES = 256 * 2 ** 20   # total-T rule values kept across saturation iterations (host), at most
_ANCHOR_TEXT = 'symmetry face, ideal iron region, external field, open exterior or the corner anchor'
_PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
_AXES = 'xyz'
_ELEMENT_FIELDS = ('B_x', 'B_y', 'B_z', 'B_abs', 'H_x', 'H_y', 'H_z', 'w_mag')
_CORNERS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])   # reference corners


@dataclass(eq=False)
class CoilRegionFEM3D:
    """Stranded coil on tetrahedra: axis index, turns, current [A] (> 0 counter-clockwise seen from +axis; the live
    value: MagneticFEMPhysics3D.set_coil_current changes it, nothing else may), axial
    length h [m], the host float64 Nedelec-1 dofs of T per ampere (n_edges,) [1], mirror_factor (2 per model mirror
    plane its winding reaches: its image joins it in series), the window sides its winding touches and terminal: a
    'window_face' computed path's (side, faces where n x T is free; coils_general3d.open_terminal), else None."""
    name: str
    axis_index: int
    turns: int
    current: float
    axial_length: float
    per_ampere: np.ndarray
    mirror_factor: float = 1.0
    touched: frozenset = frozenset()
    terminal: tuple | None = None


class MagneticFEMPhysics3D(MirrorTotals, FEMDiffusionPhysicsBase3D):
    """magnetostatics_3d on a fem.domain3d.TetrahedronDomain: div(mu (w - grad u)) = 0 by Lagrange elements of `order`
    (2 quadratic, 1 linear); one direct solve per change (a saturation loop when an element saturates, a Newton loop
    with nonlinear magnets, whose demagnetisation is committed after it); B = mu (w - grad u), H = (B - B_r) / (mu0 mu)
    per element (means), 0 in held elements; energy and coil results of the model unfolded over its mirror planes
    (set_mirror_faces)."""

    name = 'magnetic'
    type_label = 'magnetostatics_3d'
    material_schema = MAGNETIC_3D_SCHEMA
    bem_faces = frozenset()   # window faces of the BEM exterior (set_bem_exterior)

    def __init__(self, domain, order: int = 2, linear_solver=None, nonlinear_tolerance: float = 1e-6,
                 nonlinear_max_iterations: int = 100, nonlinear_relaxation: float = 0.5,
                 nonlinear_method: str = 'auto'):
        self._init_fem(domain, order, linear_solver, lambda: f"{self.type_label} '{self.name}'",
                       'magnetic scalar potential', _ANCHOR_TEXT, REMEDY_TEXT_3D.format(item='element'))
        nonlinear_method = 'anderson' if nonlinear_method == 'auto' else nonlinear_method
        if nonlinear_method not in TENSOR_NONLINEAR_METHODS:
            raise ValueError(f"{self.type_label}: nonlinear_method must be 'auto' or one of {TENSOR_NONLINEAR_METHODS}, "
                             f'got {nonlinear_method!r}')
        self.picard = DampedIteration(
            DampingSettings(nonlinear_tolerance, nonlinear_max_iterations, nonlinear_relaxation,
                            anderson_depth=ANDERSON_DEPTH if nonlinear_method == 'anderson' else 0),
            label=lambda: f"{self.type_label} '{self.name}' saturation", physics=lambda: self.name,
            task='finding the permeability that matches the field (iron saturating along its B-H curve)',
            quantity='largest change of ln(permeability) between iterations')
        self._newton = NonlinearMagnets3D(nonlinear_tolerance, nonlinear_max_iterations, RULE_DEGREE, POST_CHUNK,
                                          lambda: f"{self.type_label} '{self.name}'")   # with nonlinear magnets
        self.runtime_warnings = []      # append-only (unconverged saturation / Newton loops)
        self.finalize_warnings = []
        mesh = domain.mesh
        self.coils = []
        self.edge_map = nedelec_dofs_3d(mesh, 1)   # coil T dofs (line integrals per edge)
        self._held = np.zeros(mesh.n_elements, dtype=bool)
        self._external = None           # (dof ids, values) of the applied field on the window faces
        self._external_handle = None
        self._applied = None            # float64 (3,) applied B [T] of set_external_field, None without one
        self._infinite = None           # fem.infinite_elements.InfiniteElementMap of an infinite-element layer
        self._background = None         # (active elements, load) of the applied field with infinite elements
        self._exterior_setup = None     # (window faces, dof limit) of set_bem_exterior, None without one
        self._incident = None           # (block, applied field, load, u_inc on its dofs) with a BEM exterior
        self._exterior_flux_warned = False
        self._anchor_handle = None
        self._anchor_dof = None
        self._bh_curves = []            # (element mask, saturation.BHCurve), later wins
        self._nonlinear = None          # int64 saturating elements (J_s > 0 or a curve); None: no loop
        self._nonlinear_mask = None     # their bool element mask (the set comparison of the next refresh)
        self._compact_curves = []       # (bool mask over the saturating elements, BHCurve) per add_bh_curve
        self._saturation = None         # float64 J_s of the saturating elements
        self._magnetization_scale = None   # float64 Curie-law table scale of the saturating elements (None: 1)
        self._log_permeability_state = None   # float64 ln mu_r per saturating element (warm start); None = mu_dc
        self._saturation_stale = True
        self._permeability = None       # host float64 (n_elements, 3) mu_dc of the last full assembly
        self._assembled = None          # host float64 (n_elements, 3) assembled mu (secant where saturating)
        self._source_dirty = True
        self._values = {}               # host float64 per-element fields (_ELEMENT_FIELDS, J_*, 'B_rms')
        self._energy = math.nan
        self._linkages = {}             # coil name -> flux linkage [Wb] of the last solve
        self._sheets = []               # (name, interior faces, CSR) of the thin magnetic layers (system.extra_terms)
        self._coil_forces = {}          # coil name -> (int J x B dV, int r x (J x B) dV) of the last solve (drawn)
        # total-T rule values per element chunk (mesh- and current-constant): {'key': (element set, currents), chunk
        # key -> (m, q, 3)}; cleared at every full assembly (the active / held sets may change)
        self._coil_field_cache = {}
        self._flux_drive = None         # (assembled mu, total-T dofs or None) of the solve behind _values
        self._flux_sampler = None       # flux_sampler's kept sampler of that solve (None: build on the next call)
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        """Register the permeability arrays, allocate the per-element float32 state; assembly is deferred."""
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        count = domain.mesh.n_elements
        xp = self.xp
        self._state = {name: xp.zeros(count, dtype=DTYPE) for name in MAGNETIC_3D_FIELD_NAMES}
        self._values = {name: np.zeros(count) for name in (*_ELEMENT_FIELDS, 'B_rms')}
        self._flux_drive = self._flux_sampler = None
        self._source_dirty = True
        self._saturation_stale = True
        self._log_permeability_state = None
        self._magnet = None          # magnet_law.MagnetLaw: its caps persist across re-solves of this build
        self._magnet_elements = np.zeros(0, dtype=np.int64)   # sorted elements of its rows (free ones)
        self._magnet_stale = True    # bind the magnets before the next assembly / solve
        self._solved_magnet = None   # (the law as solved, row per element or -1): what the shown fields were read with
        self._start_known = False    # system.values hold a start for Newton before the first solve

    def finalize(self) -> None:
        """Assemble once (fails early on a non-positive permeability or an unanchored region); warns on slivers."""
        self._assemble()
        self.finalize_warnings = sliver_warnings(self.domain.mesh)

    def materials_changed(self, names) -> None:
        names = set(names)
        if names & (PERMEABILITY_3D_ARRAYS | set(REMANENCE_3D_ARRAYS) | {SATURATION_ARRAY} | set(MAGNET_ARRAYS)):
            self._magnet_stale = True   # a parameter change (temperature) keeps the demagnetisation
        if names.intersection(MAGNET_ARRAYS):
            self._source_dirty = True
        if PERMEABILITY_3D_ARRAYS & names:
            self.system.operator_dirty = True
        if names.intersection(REMANENCE_3D_ARRAYS):
            self._source_dirty = True
        if SATURATION_ARRAY in names or MAGNETIZATION_SCALE_ARRAY in names:
            self._saturation_stale = True
            self.system.operator_dirty = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the operator or a drive changed (always at the first call; a saturation loop when an
        element saturates); probes sample after a re-solve and at every dt = inf call."""
        system = self.system
        quasi_static_step(t, dt, system.operator_dirty or self._source_dirty or system.n_solves == 0, self._re_solve,
                          self._record_probes)

    def _re_solve(self):
        """The Newton loop with nonlinear magnets, the saturation loop when an element saturates, else assembly (when
        dirty) and one direct solve."""
        if self._magnet_stale:
            self._bind_magnets()
        if self._saturation_stale:
            self._refresh_saturation()
        if self._magnet is not None:
            self._solve_magnets()
        elif self._nonlinear is not None:
            self._solve_saturated()
        else:
            if self.system.operator_dirty:
                self._assemble()
            self._solve_once()
        self._source_dirty = False

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        state = dict(self._state)
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        raise ValueError(f"{self.type_label} '{self.name}' has no source slots; got '{name}'")

    def renderer(self):
        return LagrangeSampleRenderer(self, 'magnetic', MAGNETIC_3D_FIELD_INFOS, self._time_label)

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---
    def solution_state(self, materials=False) -> dict:
        """Host copies of what lagrange_field reads: the unknown u (phi_m; also the next solve's start), the per-element
        fields and, while elements saturate, the assembled mu (mu_eff); the solve's (mu, coil T) of flux_sampler by
        reference (both replaced, never written in place); the nonlinear magnets' caps; materials: mu_dc_xx / _yy /
        _zz."""
        state = {'values': self.system.values.copy(),
                 'element_values': {name: values.copy() for name, values in self._values.items()},
                 'assembled': (self._assembled.copy() if self._nonlinear is not None and self._assembled is not None
                               else None),
                 'flux_drive': self._flux_drive,
                 'magnet_caps': None if self._magnet is None else self._magnet.cap.copy()}
        if materials:
            state['materials'] = host_copies(self._material_arrays())
        return state

    def restore_solution(self, state) -> None:
        """Write a solution_state back (u in place; the per-element dict and the assembled mu are replaced per solve).
        ValueError when its nonlinear magnets are not this build's."""
        caps = state.get('magnet_caps')
        if caps is not None and (self._magnet is None or caps.shape != self._magnet.cap.shape):
            raise ValueError(f"{self.type_label} '{self.name}': the saved state and this build differ in their "
                             'nonlinear magnets')
        if caps is not None:
            self._magnet.cap = caps.copy()
        self._start_known = True
        write_host_into(self.system.values, state['values'])
        self._values = {name: values.copy() for name, values in state['element_values'].items()}
        if state['assembled'] is not None:
            self._assembled = state['assembled'].copy()
        self._flux_drive, self._flux_sampler = state['flux_drive'], None
        if 'materials' in state:
            write_host_copies(self._material_arrays(), state['materials'])

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in _PERMEABILITY_NAMES}

    def scalars(self) -> dict:
        """energy [J], per coil <name>_flux_linkage [Wb] / <name>_inductance [H] and the Lorentz totals
        <name>_force_x / _y / _z [N], _torque_x / _y / _z [N m] (about the model origin; lorentz_totals); {} before a
        solve."""
        if self.system.n_solves == 0:
            return {}
        values = {'energy': self.field_energy()}
        for coil in self.coils:
            result = self.coil_results(coil)
            values[f'{coil.name}_flux_linkage'] = result['flux_linkage']
            values[f'{coil.name}_inductance'] = result['inductance']
            values.update(totals_scalars(coil.name, *self.lorentz_totals(coil)))
        return values

    def bias_revision(self) -> int:
        """MagneticBiasSource: changes with every solve."""
        return self.system.n_solves

    def bias_reluctivity(self) -> tuple:
        """MagneticBiasSource: (elements (k,) int64, element mean B (k, 3) [T], differential reluctivity (k, 6) (xx, yy,
        zz, xy, xz, yz) [m/H]) of the active saturating elements at the latest solve: nu I + (nu_d - nu) e e^T with e
        along the mean B and the curve's B-indexed secant nu and slope nu_d at the element's B_rms (the magnitude the
        saturation loop reads; at its fixed point the secant is the assembled mu)."""
        from .ac_nonlinear import reluctivity_pairs   # numpy only
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.type_label} '{self.name}': the bias needs a solve first")
        nonlinear = self._nonlinear
        if nonlinear is None:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3)), np.zeros((0, 6))
        if self._permeability is None:
            self._read_permeability()
        keep = np.flatnonzero((self.system.active & ~self._held)[nonlinear])
        elements = nonlinear[keep]
        flux = np.stack([self._values[f'B_{axis}'][elements] for axis in 'xyz'], axis=1)
        magnitude = self._values['B_rms'][elements]
        secant, differential, _ = saturation_curve_terms(magnitude, self._permeability[elements, 0],
                                                         self._saturation[keep], np)
        scale = self._magnetization_scale
        for compact, curve in self._compact_curves:
            rows = np.flatnonzero(compact[keep])
            if rows.size:
                secant[rows], differential[rows], _ = tabulated_curve_terms(
                    magnitude[rows], curve, np, None if scale is None else scale[keep][rows])
        return elements, flux, reluctivity_pairs(flux, secant, differential)

    def lorentz_force_density(self) -> tuple:
        """(f_x, f_y, f_z) [N/m^3] (n_elements,) float32 on the backend: J x B element means of the last solve (J =
        curl T constant per element, so J x mean B is exact); 0 without a coil, before a solve, in held and shell
        elements (the LorentzForceSolver hook). Coil currents only: no magnetisation force."""
        count = self.domain.mesh.n_elements
        xp = self.xp
        if not self.coils or self.system.n_solves == 0:
            return tuple(xp.zeros(count, dtype=DTYPE) for _ in range(3))
        values = self._values
        current = np.stack([values[name] for name in MAGNETIC_3D_CURRENT_NAMES], axis=1)
        flux = np.stack([values[f'B_{axis}'] for axis in _AXES], axis=1)
        density = np.cross(current, flux)
        return tuple(xp.asarray(density[:, axis], dtype=DTYPE) for axis in range(3))

    def magnetic_stress_fields(self) -> tuple:
        """((B_x, B_y, B_z) [T], (H_x, H_y, H_z) [A/m]) float32 element means (n_elements,) of the last solve on the
        backend, H = (B - B_r) / (mu0 mu) with the assembled mu (the MagneticStressSolver hook); 0 before a solve."""
        xp = self.xp
        return tuple(tuple(xp.asarray(self._values[f'{name}_{axis}'], dtype=DTYPE) for axis in _AXES) for name in 'BH')

    def lorentz_totals(self, coil: CoilRegionFEM3D) -> tuple:
        """(F, M) (3,) [N], [N m] of a coil at the last solve: int J x B dV and int r x (J x B) dV over its winding
        (its own J, the total B, exact quadrature), unfolded over the model mirror planes it reaches (body_totals)."""
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.type_label} '{self.name}': coil '{coil.name}' needs a solve first")
        force, moment = self._coil_forces[coil.name]
        planes = reached_planes(self.mirror_faces, coil.touched, self.domain.mesh.window) if self.mirror_faces else []
        return unfold_totals(force, moment, planes)

    def work_counters(self) -> dict:
        """The counters of the saturation loop and of the magnets' Newton loop (nonlinear_runs / _iterations /
        _unconverged, Newton also _backtracks) once one ran, else {}."""
        counters = self.picard.work_counters() if self.picard.n_runs else {}
        newton = self._newton
        if newton.n_runs:
            for key, count in (('runs', newton.n_runs), ('iterations', newton.total_iterations),
                               ('unconverged', newton.n_unconverged), ('backtracks', newton.total_backtracks)):
                counters[f'nonlinear_{key}'] = counters.get(f'nonlinear_{key}', 0) + count
        return counters

    # --- magnetics API (set_face_bc: BCSide('neumann', 0) = insulation, the default; ('dirichlet', 0) = symmetry) ---
    def add_ideal_iron(self, mask, potential=0.0) -> None:
        """Hold Omega = potential [A] (a number; u = mu0 Omega) on every dof of the masked elements: ideal iron (H = 0
        inside, B normal to its surface); B and H read 0 there."""
        element_mask = self.element_mask(mask) & self.system.window_elements
        self.system.add_held(element_mask, MU0 * float(potential))
        self._held |= element_mask
        self._magnet_stale = True   # a held magnet element has no field
        self._source_dirty = True

    def set_external_field(self, B_x: float, B_y: float, B_z: float) -> None:
        """Uniform applied flux density [T]: u = -B . (r - c) on every dof of the window faces that are no model mirror
        plane (c on every symmetry plane, else the window corner: mirror_fields.reference_point; a mirror face keeps
        its own condition), re-imposed at each assembly so it wins dofs shared with face features and held elements.
        With an infinite-element layer or a BEM exterior the field is applied at infinity instead (_external_constraint,
        _incident_field). After set_mirror_faces; ValueError when the field does not fit a plane."""
        from .mirror_fields import check_external_field
        if self.periodic_faces:
            raise ValueError(f"{self.type_label} '{self.name}': a uniform external field holds the window faces, also "
                             'the faces of the periodic / sector condition (a uniform field is no antiperiodic image '
                             'of itself): model the field by coils or magnets instead')
        field = np.array([B_x, B_y, B_z], dtype=np.float64)
        check_external_field(dict(self.mirror_faces), field, 'scalar_3d', f"{self.type_label} '{self.name}'")
        self._applied = field
        self._background = None
        self._external = self._external_constraint()
        if self._external_handle is None:
            self._external_handle = self.system.add_fixed_dofs(*self._external)
        self._source_dirty = True

    def _external_constraint(self) -> tuple:
        """(dof ids, values) the applied field holds: u = -B . (r - c) on the window faces that are no model mirror
        plane (set_external_field); with a BEM exterior none (_incident_field is a load); with infinite elements the
        faces the layer reaches at the far field (reduced u = 0) and the symmetry (u = 0) faces at the background g
        (_background_lift); an insulation face of the inner region must be parallel to the field (ValueError; faces only
        the layer or the held outside reach are free)."""
        from .mirror_fields import reference_point
        system = self.system
        if self._exterior_setup is not None:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        if self._infinite is None:
            mirrors = dict(self.mirror_faces)
            held_faces = [face for face in FACES_3D if face not in mirrors]
            if not held_faces:
                raise ValueError(f"{self.type_label} '{self.name}': every window face is a model mirror plane, so the "
                                 'external field holds no face')
            x0, y0, z0, x1, y1, z1 = (float(value) for value in self.domain.mesh.window)
            centre = reference_point(mirrors, ((x0, x1), (y0, y1), (z0, z1)), (x0, y0, z0))
            ids = system.full.face_dofs(np.unique(np.concatenate([system.face_faces(face) for face in held_faces])))
            return ids, -((system.full.dof_points()[ids] - centre) @ self._applied)
        reached = set(self._infinite.layer_faces)
        inner_dofs = system.full.element_dofs_of(self._infinite.inner)
        held_faces = []
        for face in FACES_3D:
            if face in reached or self.bcs[face].kind == 'dirichlet':
                held_faces.append(face)
            elif (self._applied[_AXES.index(face[0])] != 0.0
                  and np.intersect1d(system.full.face_dofs(system.face_faces(face)), inner_dofs).size):
                raise ValueError(f"{self.type_label} '{self.name}': the external field crosses the insulation face "
                                 f'{face} (field along it there), which the infinite-element layer does not reach: '
                                 'make the field parallel to that face, or let the layer cover it')
        if not held_faces:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        ids = system.full.face_dofs(np.unique(np.concatenate([system.face_faces(face) for face in held_faces])))
        return ids, self._background_lift()[ids]

    def set_infinite_elements(self, mask, kind: str, center, axis: str = 'z', pole_distance: float = 0.0):
        """Infinite-element layer on the masked window elements (fem.infinite_elements.infinite_element_map: kind
        'cartesian' / 'cylindrical' (about `axis`) / 'spherical', centre (x, y, z) [m], pole_distance [m], 0 = the
        outer surface at infinity): its stiffness integrates over the mapped exterior, the elements beyond its outer
        surface are held at u = 0 (the far field), its energy counts in the totals and its element fields read 0.
        Air only (mu_dc = 1, no remanence, coil or saturation there: ValueError at assembly). Returns the map."""
        if self.system.periodic is not None:
            raise ValueError(f"{self.type_label} '{self.name}': infinite elements beside a periodic / sector condition "
                             'are not supported')
        if self._exterior_setup is not None:
            raise ValueError(f"{self.type_label} '{self.name}': infinite elements and a BEM exterior are two open "
                             'boundaries; keep one')
        from ...fem.infinite_elements import infinite_element_map
        if self._infinite is not None:
            raise ValueError(f"{self.type_label} '{self.name}': one infinite-element layer per physics (select every "
                             'part of it in one feature)')
        mesh = self.domain.mesh
        window = self.system.window_elements
        mapping = infinite_element_map(mesh.points, mesh.tets, window, self.element_mask(mask) & window, kind, center,
                                       axis=axis, pole_distance=float(pole_distance),
                                       label=f"{self.type_label} '{self.name}' infinite elements",
                                       model_check=model_check_of(self.domain))
        self._infinite = mapping
        self.system.stretch = mapping
        if mapping.outside.any():
            self.system.add_held(mapping.outside, 0.0)
            self._held |= mapping.outside
            self._magnet_stale = True
        self._background = None
        self.system.operator_dirty = True
        self._source_dirty = True
        return mapping

    def _background_lift(self) -> np.ndarray:
        """Full-mesh g: u0 = -B . (x - c) (c = the layer centre) on the dofs of the inner region, 0 elsewhere; the
        unknown is the total u inside, the reduced u - g in the layer."""
        full = self.system.full
        lift = np.zeros(full.n_dofs)
        ids = np.unique(full.element_dofs_of(self._infinite.inner))
        lift[ids] = -((full.dof_points()[ids] - np.asarray(self._infinite.center)) @ self._applied)
        return lift

    def _background_load(self):
        """(n_dofs,) load of the applied field with infinite elements: -int_inner B . grad v dV + K_layer g (the
        reduced energy over all space; only dofs next to the inner surface and on mirror faces feel it, never the outer
        surface, where the uniform-field integral would not converge); cached per active set."""
        system, mapping = self.system, self._infinite
        cached = self._background
        if cached is not None and np.array_equal(cached[0], system.active):
            return cached[1]
        full = system.full
        count = self.domain.mesh.n_elements
        inner = np.flatnonzero(mapping.inner & system.active)
        load = -assemble_lagrange_gradient_load_3d(full, np.broadcast_to(self._applied, (count, 3)), elements=inner,
                                                   degree=RULE_DEGREE)
        layer = np.flatnonzero(mapping.layer & system.active)
        if layer.size:
            stiffness = assemble_lagrange_stiffness_3d(
                full, mapping.stiffness_coefficient(np.broadcast_to(np.eye(3), (count, 3, 3))), elements=layer,
                degree=mapping.quadrature_degree(2 * system.order))
            load += stiffness @ self._background_lift()
        self._background = (system.active.copy(), load)
        return load

    def _check_infinite_layer(self) -> None:
        """The layer is air: mu_dc = 1 on every axis (check_vacuum_layer), no remanence, no ideal iron, saturation or
        coil field there."""
        layer = self._infinite.layer
        label = f"{self.type_label} '{self.name}'"
        check_vacuum_layer(self._permeability[layer], label, model_check_of(self.domain),
                           self._applied is not None)
        remanence = self._remanence()
        if remanence is not None and remanence[layer].any():
            raise ValueError(f'{label}: a remanence reaches the infinite-element layer: keep magnets inside it')
        if (self._held & layer).any():
            raise ValueError(f'{label}: an ideal-iron region reaches the infinite-element layer: keep it inside')
        if self._nonlinear_mask is not None and self._nonlinear is not None and (self._nonlinear_mask & layer).any():
            raise ValueError(f'{label}: a saturating material reaches the infinite-element layer: keep it inside')
        edges = self.domain.mesh.element_edges[layer]
        for coil in self.coils:
            if np.any(coil.per_ampere[edges] != 0.0):
                raise ValueError(f"{label}: coil '{coil.name}' has its field T in the infinite-element layer (the "
                                 'layer cuts through its winding or hole): keep coils inside the layer')

    # --- BEM exterior (fem.bem_coupling; bem_exterior.py; header comment) ---
    def set_bem_exterior(self, faces, max_boundary_dofs=None) -> None:
        """Unbounded air beyond the window faces `faces`: the dense Steklov block of fem.bem_coupling (coefficient mu_r
        = 1) on their dofs, built at the next assembly (refused above max_boundary_dofs dofs, None:
        bem_coupling.MAX_BOUNDARY_DOFS, or the free host memory) and rebuilt when a plane changes kind. The other
        window faces are infinite planes by images, one per axis at most: insulation (+1) or symmetry (-1). phi_m = 0
        at infinity (no corner anchor; ideal-iron potentials count from there); an external field is applied at
        infinity. No other condition on the faces (set_face_bc raises), no mirror plane, no coil T along them (checked
        at assembly); not beside infinite elements or a periodic / sector condition; once per physics."""
        from ...fem.bem_coupling import MAX_BOUNDARY_DOFS
        label = f"{self.type_label} '{self.name}'"
        if self._exterior_setup is not None:
            raise ValueError(f'{label}: one BEM exterior per physics (select all of its faces in one feature)')
        if self._infinite is not None:
            raise ValueError(f'{label}: a BEM exterior and infinite elements are two open boundaries; keep one')
        if self.periodic_faces:
            raise ValueError(f'{label}: a BEM exterior beside a periodic / sector condition is not supported (it '
                             'images the other window faces as infinite planes, which a periodic cell has not)')
        requested = set(faces)
        unknown = sorted(requested - set(FACES_3D))
        faces = tuple(face for face in FACES_3D if face in requested)
        if unknown or not faces:
            raise ValueError(f"{label}: the BEM exterior needs window faces of {FACES_3D}, got "
                             f"{', '.join(unknown) or 'none'}")
        taken = [face for face in faces if face in self.mirror_faces or self.bcs[face].kind != 'neumann']
        if taken:
            raise ValueError(f"{label}: the BEM exterior faces {', '.join(taken)} are mirror planes or carry a "
                             'symmetry condition (open space must lie beyond them)')
        limit = MAX_BOUNDARY_DOFS if max_boundary_dofs is None else int(max_boundary_dofs)
        if limit < 1:
            raise ValueError(f'{label}: max_boundary_dofs must be >= 1, got {max_boundary_dofs!r}')
        self._exterior_setup = (faces, limit)
        self.bem_faces = frozenset(faces)
        self.system.operator_dirty = True
        self._source_dirty = True

    def _exterior_mesh_faces(self) -> np.ndarray:
        """Int64 mesh faces of the window on the BEM exterior faces."""
        return np.concatenate([self.system.face_faces(face) for face in self._exterior_setup[0]])

    def _update_exterior(self) -> None:
        """The exterior block on system.exterior for the current planes (kept while they repeat)."""
        from ...fem.bem_coupling import exterior_block, exterior_surface
        label = f"{self.type_label} '{self.name}' BEM exterior"
        faces, limit = self._exterior_setup
        signs = {'neumann': 1.0, 'dirichlet': -1.0}   # insulation: phi_m even, symmetry (phi_m = 0): odd
        planes = tuple((face, signs[self.bcs[face].kind]) for face in FACES_3D if face not in self.bem_faces)
        system = self.system
        if system.exterior is None or system.exterior.planes != planes:
            surface = exterior_surface(system.mesh, system.order, {face: system.face_faces(face) for face in faces},
                                       planes, label=label)
            system.set_exterior_block(exterior_block(surface, 1.0, max_boundary_dofs=limit, label=label))

    def _check_exterior_coils(self) -> None:
        """ValueError unless every coil's T has no part along the BEM exterior faces (header comment)."""
        if not self.coils:
            return
        edges = self.edge_map.face_dofs(self._exterior_mesh_faces())
        for coil in self.coils:
            if coil.terminal is not None and coil.terminal[0] in self.bem_faces:
                raise ValueError(f"{self.type_label} '{self.name}': coil '{coil.name}' has its terminals on the BEM "
                                 f'exterior face {coil.terminal[0]}: leave that face out of the exterior (an '
                                 'insulating plane), or close the winding inside the model')
            largest = np.abs(coil.per_ampere).max(initial=0.0)
            if (np.abs(coil.per_ampere[edges]) > EXTERIOR_COIL_TOLERANCE * largest).any():
                raise ValueError(f"{self.type_label} '{self.name}': coil '{coil.name}' has its field T along a BEM "
                                 'exterior face (the side of its winding or its hole reaches the face), but outside T '
                                 'is 0: move the face out, or keep the winding at least one element layer inside it')

    def _incident_field(self) -> tuple:
        """(load (n_dofs,), u_inc on the block's dofs) of the applied field at infinity on the BEM exterior: u_inc = -B
        . (x - c), c on every symmetry plane (mirror_fields.reference_point), kept while the block and the field repeat;
        ValueError when it does not fit the image planes."""
        from ...fem.bem_coupling import incident_plane_problems
        from .mirror_fields import reference_point
        system = self.system
        block, applied = system.exterior, self._applied
        cached = self._incident
        if cached is not None and cached[0] is block and cached[1] is applied:
            return cached[2:]
        window = tuple(float(value) for value in self.domain.mesh.window)
        centre = reference_point({face: int(sign) for face, sign in block.planes},
                                 tuple(zip(window[:3], window[3:])), window[:3])
        offset = float(applied @ centre)
        problems = incident_plane_problems(applied, offset, block.planes, window)
        if problems:
            raise ValueError(f"{self.type_label} '{self.name}': the external field does not fit the infinite planes "
                             f"outside the BEM exterior (grounded = symmetry): {'; '.join(problems)}")
        trace = offset - system.full.dof_points()[block.full_ids] @ applied
        self._incident = (block, applied, system.exterior_incident_load(applied, offset), trace)
        return self._incident[2:]

    def _exterior_energy(self) -> float:
        """int B^2 / (2 mu0) dV [J] of the open space beyond the drawn faces (with an applied field: of the field it
        scatters); held ideal iron beside it: its net flux is checked (_check_exterior_flux)."""
        block = self.system.exterior
        values, load = self.system.values[block.full_ids], None
        if self._applied is not None:
            load, incident = self._incident_field()
            values = values - incident
        if self._held.any() and not self._exterior_flux_warned:
            self._check_exterior_flux(block, load)
        return 0.5 * block.coefficient * float(values @ (block.unit @ values)) / MU0

    def _check_exterior_flux(self, block, load) -> None:
        """A run warning (once) when ideal iron held at its potentials sends a net flux into the exterior (div B = 0
        allows none; free elements conserve it by themselves), unless a symmetry plane may carry it."""
        if any(sign < 0.0 for _, sign in block.planes):
            return
        flux = block.coefficient * (block.unit @ self.system.values[block.full_ids])
        if load is not None:
            flux -= load[block.full_ids]
        net, scale = float(flux.sum()), float(np.abs(flux).sum())
        if abs(net) > EXTERIOR_FLUX_TOLERANCE * scale:
            self._exterior_flux_warned = True
            self.runtime_warnings.append(
                f"{self.type_label} '{self.name}': the ideal iron sends a net flux of {net:.4g} Wb through the open "
                'exterior to infinity, which no real body does: its potentials count from phi_m = 0 at infinity. '
                'Choose them so that the net flux vanishes, or draw the iron as a material of high mu_dc')

    def exterior_stress_faces(self) -> tuple | None:
        """(mesh faces, mu0) of the BEM exterior for the Maxwell-stress totals (SurfaceFaces.set_gaps): a body on an
        exterior face takes the stress of the air outside, B_n and H_t continuous; None without an exterior. ValueError
        with ideal iron on one (its elements read B = 0, the field outside is not stored)."""
        if self._exterior_setup is None:
            return None
        faces = self._exterior_mesh_faces()
        if self._held[self._face_owners(faces)].any():
            raise ValueError('ideal iron lies on a BEM exterior face, where the field just outside it is not known: '
                             'keep one element layer of air there')
        return faces, np.full(faces.size, MU0)

    def refuse_exterior_bodies(self) -> None:
        """ValueError when anything but air lies on a BEM exterior face: the force DENSITY of the Maxwell force
        couplings takes an element's own stress there, not the outside one."""
        if self._exterior_setup is None:
            return
        owners = np.unique(self._face_owners(self._exterior_mesh_faces()))
        if self._permeability is None:
            self._read_permeability()
        matter = self._held[owners] | (self._permeability[owners] != 1.0).any(axis=1)
        remanence = self._remanence()
        if remanence is not None:
            matter |= (remanence[owners] != 0.0).any(axis=1)
        if self._nonlinear is not None:
            matter |= self._nonlinear_mask[owners]
        if matter.any():
            raise ValueError(f"{self.type_label} '{self.name}': a magnetic body lies on a BEM exterior face, where the "
                             'Maxwell force coupling cannot read the stress outside it: keep one element layer of air '
                             'there')

    def _face_owners(self, faces) -> np.ndarray:
        """Int64 window element of each window mesh face."""
        pairs = self.domain.mesh.face_elements[faces].astype(np.int64)
        first = (pairs[:, 0] >= 0) & self.system.window_elements[np.maximum(pairs[:, 0], 0)]
        return np.where(first, pairs[:, 0], pairs[:, 1])

    def add_coil(self, name: str, mask, axis: str, turns: int, current: float, path=None) -> CoilRegionFEM3D:
        """Stranded coil around axis 'x' / 'y' / 'z' on the masked winding elements (closed around a hole in every
        section normal to the axis): T = turns current / h * s along the axis as Nedelec-1 edge integrals (coils3d),
        J = curl T per element. path: a coils_general3d.CoilPath (any winding shape, terminals inside the model;
        axis then unused), None for the axis ramp."""
        if int(turns) < 1:
            raise ValueError(f"coil '{name}': turns must be >= 1, got {turns}")
        if axis not in _AXES:
            raise ValueError(f"coil '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        winding = self.element_mask(mask) & self.system.window_elements
        per_ampere, axial_length = coil_per_ampere(self.domain.mesh, winding, axis, int(turns), f"coil '{name}'",
                                                   self.domain.locate, path)
        owners = self.domain.mesh.face_elements
        touched = element_touched_faces(winding, {face: owners[self.system.face_faces(face)] for face in FACES_3D})
        if self.periodic_faces:   # T (winding and hole) must stay off the cuts: H = T - grad phi_m is tied there
            nodes = np.unique(self.domain.mesh.edges[per_ampere != 0.0])
            touched |= {face for face in self.periodic_faces
                        if np.isin(nodes, self.domain.mesh.faces[self.system.face_faces(face)]).any()}
        coil = CoilRegionFEM3D(name, _AXES.index(axis), int(turns), float(current), axial_length, per_ampere,
                               self._coil_mirror_factor(name, touched, closed_winding=True), frozenset(touched),
                               open_terminal(self.domain.mesh, per_ampere, path))
        self.coils.append(coil)
        self._write_current_density()
        self._source_dirty = True
        return coil

    def set_coil_current(self, coil: CoilRegionFEM3D, current: float) -> None:
        """Change a coil's current [A] (a reused sweep build): J and the drive load follow (the T cache keys on the
        currents); the next step re-solves on the kept factor (linear) or warm-starts the saturation loop."""
        if float(current) == coil.current:
            return
        coil.current = float(current)
        self._write_current_density()
        self._source_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series and take the nonlinear magnets back to their virgin
        caps (a fresh build's state: the next step re-solves); the next run re-solves when an input changed (the factor
        kept while the operator holds, the saturation loop from the last value's ln mu state, Newton from its u)."""
        for probe, *_ in self.probes:
            probe.clear()
        if self._magnet is not None and (self._magnet.cap < 1.0).any():
            self._magnet.reset()
            self._source_dirty = True

    def add_thin_layer(self, name: str, faces, thickness: float, mu_r: float) -> None:
        """Thin magnetic sheet (thickness [m], mu_r) on interior mesh faces (object interfaces): its tangential flux
        mu0 mu_r d (-grad_s Omega) adds int mu_r d grad_s u . grad_s v dA to the operator (u single-valued: B_n jumps
        by the sheet's flux divergence; thin_layers.sheet_stiffness_3d), its energy u . K u / (2 mu0) joins the energy
        scalar. A coil field (T) on the sheet's elements is refused at assembly (its drive would need the sheet
        term)."""
        if not (float(thickness) > 0.0 and float(mu_r) > 0.0):
            raise ValueError(f"thin layer '{name}': thickness > 0 and mu_r > 0 needed")
        mesh = self.domain.mesh
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        pairs = mesh.face_elements[faces].astype(np.int64)
        window = self.system.window_elements
        interior = ((pairs >= 0) & window[np.maximum(pairs, 0)]).all(axis=1)
        if not interior.any():
            raise ValueError(f"thin layer '{name}' selects no interior face of the window (outer faces carry no "
                             'sheet here)')
        faces = faces[interior]
        matrix = sheet_stiffness_3d(self.system.full, faces, float(mu_r) * float(thickness))
        if any(entry[0] == name for entry in self._sheets):
            raise ValueError(f"{self.type_label} '{self.name}': a thin layer named '{name}' exists")
        self._sheets.append((name, faces, matrix))
        self.system.extra_terms[f'thin layer {name}'] = matrix
        self.system.operator_dirty = True
        self._source_dirty = True

    def _check_coil_terminals(self) -> None:
        """ValueError unless the side of every 'window_face' coil (coil.terminal) is magnetic insulation (natural phi_m:
        a symmetry face would force the tangential H, T's part included, to 0) and the external field holds no phi_m
        dof where its T is free (after _update_constraints)."""
        for coil in self.coils:
            if coil.terminal is None:
                continue
            side, faces = coil.terminal
            if self.bcs[side].kind != 'neumann':
                raise ValueError(f"{self.type_label} '{self.name}': coil '{coil.name}' has its terminals on the window "
                                 f"side {side}, which must be magnetic insulation (the coil field T crosses it), but "
                                 f"has a {self.bcs[side].kind} (symmetry) condition: set magnetic_insulation on {side}")
            held = self._external[0] if self._external is not None else ()
            if len(held) and np.isin(self.system.full.face_dofs(faces), held).any():
                raise ValueError(f"{self.type_label} '{self.name}': coil '{coil.name}' has its terminals on the window "
                                 f'side {side}, where the external field holds phi_m (the side must stay natural '
                                 'insulation): make that side a model mirror plane, or drop the external field')

    def _check_sheet_drives(self) -> None:
        """A coil T on an element beside a thin sheet raises (the sheet's own w drive is not assembled)."""
        if not (self._sheets and self.coils):
            return
        mesh = self.domain.mesh
        coil_dofs = self._coil_dofs()
        for name, faces, _ in self._sheets:
            elements = np.unique(mesh.face_elements[faces].astype(np.int64))
            field, _, _ = rule_values_3d(self.edge_map, coil_dofs, elements, RULE_DEGREE)
            if np.abs(field).max(initial=0.0) > 0.0:
                raise NotImplementedError(f"{self.type_label} '{self.name}': thin layer '{name}' lies where a coil's "
                                          'drive field T is not zero (inside a coil opening or winding): move the '
                                          'sheet outside the coils')

    def set_face_bc(self, face, bc, keep_sequence=False) -> None:
        """FEMDiffusionPhysicsBase3D.set_face_bc; a face of a periodic / sector condition or of the BEM exterior takes
        no other condition."""
        if face in self.periodic_faces:
            raise ValueError(f"{self.type_label} '{self.name}': {face} is a face of a periodic / sector condition; no "
                             'other face condition applies there')
        if face in self.bem_faces:
            raise ValueError(f"{self.type_label} '{self.name}': {face} is a face of the BEM exterior (open space "
                             'beyond it); no other face condition applies there')
        super().set_face_bc(face, bc, keep_sequence=keep_sequence)

    def add_periodic_condition(self, condition) -> None:
        """Periodic / sector condition (periodic.PeriodicCondition): every phi_m dof on the source face's window faces
        ties to the dof at its image on the destination face(s), u_dst = sign u_src (B(T x) = sign R B(x);
        fem.periodic_constraints, matched within MATCH_TOLERANCE x the longest window side, unmatched points raise);
        the faces keep the natural condition, the totals count condition.copies (MirrorTotals). Before the coils and
        the external field; every face entity of a window face must be a window element's (a conducting mu > 0)."""
        if self._infinite is not None:
            raise ValueError(f"{self.type_label} '{self.name}': a periodic / sector condition beside infinite elements "
                             'is not supported')
        if self._exterior_setup is not None:
            raise ValueError(f"{self.type_label} '{self.name}': a periodic / sector condition beside a BEM exterior is "
                             'not supported')
        from ...fem.periodic_constraints import MATCH_TOLERANCE, lagrange_pairs
        faces = tuple(condition.faces)
        bad = [face for face in faces if face not in FACES_3D]
        if bad:
            raise ValueError(f"{self.type_label} '{self.name}': periodic condition {condition.name!r} needs faces of "
                             f"{FACES_3D}, got {', '.join(bad)}")
        if self._external is not None:
            raise ValueError(f"{self.type_label} '{self.name}': periodic condition {condition.name!r} cannot join a "
                             'uniform external field (it holds the cut faces too)')
        set_faces = [face for face in faces if self.bcs[face].kind != 'neumann']
        if set_faces:
            raise ValueError(f"{self.type_label} '{self.name}': periodic condition {condition.name!r} sits on "
                             f"{', '.join(set_faces)}, which already carries a symmetry condition")
        self._register_periodic(condition)
        system, window = self.system, self.domain.mesh.window
        source = system.full.face_dofs(system.face_faces(condition.source_face))
        destination = np.unique(np.concatenate([system.full.face_dofs(system.face_faces(face))
                                                for face in condition.destination_faces]))
        extent = max(window[3] - window[0], window[4] - window[1], window[5] - window[2])
        destination_ids, source_ids = lagrange_pairs(system.full.dof_points(), source, destination, condition.symmetry,
                                                     MATCH_TOLERANCE * extent,
                                                     f"{self.type_label} '{self.name}' periodic condition "
                                                     f'{condition.name!r}')
        system.add_periodic_pairs(destination_ids, source_ids, condition.sign)
        self._source_dirty = True

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated B-H curve [(H [A/m], B [T]), ...] on the masked window elements (isotropic, mu_dc ignored there;
        a later curve wins shared elements). False when the mask covers no window element."""
        curve = bh_curve(rows, np)
        element_mask = self.element_mask(mask) & self.system.window_elements
        if not element_mask.any():
            return False
        self._bh_curves.append((element_mask, curve))
        self._log_permeability_state = None
        self._saturation_stale = self._magnet_stale = True
        self.system.operator_dirty = True
        return True

    def coil_results(self, coil: CoilRegionFEM3D, totals=None) -> dict:
        """current, turns (the drawn winding's), flux_linkage [Wb] = mirror_factor x int T / I . B dV over the free
        elements (with an external field, ideal iron at a potential or a symmetry face up to their boundary term; its
        images on the mirror planes it reaches join it in series), inductance = flux_linkage / current [H] (nan at
        zero current), energy [J] (field_energy), mirror_factor; totals: unused (the tensor signature)."""
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.type_label} '{self.name}': coil '{coil.name}' needs a solve first")
        linkage = coil.mirror_factor * self._linkages[coil.name]
        inductance = linkage / coil.current if coil.current != 0.0 else float('nan')
        return {'current': coil.current, 'turns': coil.turns, 'flux_linkage': linkage, 'inductance': inductance,
                'energy': self.field_energy(), 'mirror_factor': coil.mirror_factor}

    def inductance_matrix(self) -> tuple:
        """(coil names, L [n, n] in H) on the operator of the last solve (saturating: its secant mu, frozen; nonlinear
        magnets: their recoil permeability at its mean H, one more assembly, _frozen_magnets): per coil
        j one direct re-solve with the gradient load of unit current in j alone (held potentials and the external
        field subtracted by one solve without drive; no remanence), L_ij = mirror_factor_i int T_i / I . B_j dV over the
        free elements (coil_results' unfolding: a coil's images join it in series). Symmetric to the solver tolerance
        when the coils share one mirror factor. The last solve's values, load and solve count are restored (one
        factorisation, n + 1 solves on it)."""
        system = self.system
        if system.n_solves == 0 or system.operator_dirty or self._source_dirty:
            raise RuntimeError(f"{self.type_label} '{self.name}': the inductance matrix needs a solve of the current "
                               'model first')
        if not self.coils:
            raise ValueError(f"{self.type_label} '{self.name}': the inductance matrix needs at least one coil")
        kept = (system.values.copy(), system._load, system.n_solves)
        start = None if system._solution is None else system._solution.copy()   # None: no free dof
        free = np.flatnonzero(system.active & ~self._held)
        active = np.flatnonzero(system.active)
        count = len(self.coils)
        matrix = np.zeros((count, count))
        magnets = None
        if self._magnet is not None:
            magnets = self._frozen_magnets()
            system.assemble(magnets)

        def flux_of(chunk, field):   # mu_r . field of the frozen operator
            if magnets is None:
                return self._assembled[chunk][:, None, :] * field
            return np.einsum('mab,mqb->mqa', magnets[chunk], field)

        try:
            system.solve(None, extra_load=None)
            base = system.values.copy()
            for j, driven in enumerate(self.coils):
                load = np.zeros(system.full.n_dofs)
                for start in range(0, active.size, POST_CHUNK):
                    chunk = active[start:start + POST_CHUNK]
                    field, _, _ = rule_values_3d(self.edge_map, driven.per_ampere, chunk, RULE_DEGREE)
                    load += assemble_lagrange_gradient_load_3d(
                        system.full, MU0 * flux_of(chunk, field), elements=chunk, degree=RULE_DEGREE)
                system.solve(None, extra_load=load)
                response = system.values - base
                for start in range(0, free.size, POST_CHUNK):
                    chunk = free[start:start + POST_CHUNK]
                    _, gradient, weights = rule_values_3d(system.full, response, chunk, RULE_DEGREE)
                    field, _, _ = rule_values_3d(self.edge_map, driven.per_ampere, chunk, RULE_DEGREE)
                    flux = flux_of(chunk, MU0 * field - gradient)
                    for i, coil in enumerate(self.coils):
                        own = field if i == j else rule_values_3d(self.edge_map, coil.per_ampere, chunk,
                                                                  RULE_DEGREE)[0]
                        matrix[i, j] += float(np.einsum('mqc,mqc,mq->', own, flux, weights))
        finally:
            system.values[...] = kept[0]
            system._load, system.n_solves = kept[1], kept[2]
            if start is not None:   # an iterative solve of a small current must not start at 1 A
                system._solution[...] = start
        factors = np.array([coil.mirror_factor for coil in self.coils])
        return tuple(coil.name for coil in self.coils), factors[:, None] * matrix

    def _frozen_magnets(self) -> np.ndarray:
        """(n_elements, 3, 3) relative permeability of the last solve with the nonlinear magnets on their recoil lines:
        mu_dc across the easy axis, 1 + dL / dH / mu0 along it at the element mean H (= mu_dc without
        magnet_saturation)."""
        law, elements = self._magnet, self._magnet_elements
        tensor = coefficient_tensor_3d(*self._assembled.T)
        field = np.stack([self._values[f'H_{axis}'][elements] for axis in _AXES], axis=1)
        slope = law.reversible(np.einsum('nc,nc->n', field, law.axis), np.arange(law.size))[1]
        tensor[elements] += (slope / MU0 - law.susceptibility)[:, None, None] * (law.axis[:, :, None]
                                                                                * law.axis[:, None, :])
        return tensor

    def field_energy(self, totals=None) -> float:
        """Energy [J] = int sum_c B_c^2 / (2 mu0 mu_c) dV over the free elements (held excluded; with remanence the
        energy of B alone; saturating: the secant value; nonlinear magnets: int w dV of their law, w = int H . dB from
        the remanent state) plus that of the open space (_layer_energy, _exterior_energy), times window_mirror_factor
        (the images on the model mirror planes)."""
        return self.window_mirror_factor * self._energy

    def add_probe_at(self, point, component: str = 'B_abs') -> FieldProbe:
        """Record B_abs [T] (|B| evaluated at the point) or phi_m [A] at (x, y, z) [m] whenever step records."""
        if component not in MAGNETIC_3D_PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {MAGNETIC_3D_PROBE_COMPONENTS}, got '
                             f'{component!r}')
        element, reference = self._locate_point(point, 'magnetic probe')
        probe = FieldProbe(element, 0, component)
        self.probes.append((probe, element, reference))
        return probe

    def flux_sampler(self):
        """fem.field_samplers sampler of B [T] = mu (mu0 T - grad u) + B_r of the solve behind the shown fields, at
        located points (charged_particle_tracing reads it): an ElementVectorSampler of the element means where B is
        constant per element (linear order, no coil: exact), else an ElementLinearVectorSampler of B at the element
        corners (P2 grad u and Nedelec-1 T are linear on the affine elements the post-processing integrates: exact, the
        means unchanged); 0 in held / inactive / infinite-layer elements. Kept until the next solve or restore
        (fingerprint() digests it once)."""
        if self.system.n_solves == 0 or self._flux_drive is None:
            raise RuntimeError(f"{self.type_label} '{self.name}': the flux sampler needs a solve first")
        if self._flux_sampler is None:
            self._flux_sampler = self._build_flux_sampler()
        return self._flux_sampler

    def _build_flux_sampler(self):
        """flux_sampler's sampler: corners = mean B + mu (X_k - mean_k X_k), X = mu0 T - grad u at the four reference
        corners (B_r, constant per element, stays in the means; the corner mean of a linear field is its element
        mean). Nonlinear magnets (J not linear): the recoil slope about the mean, so the means hold there too."""
        mean = np.column_stack([self._values[f'B_{axis}'] for axis in _AXES])
        assembled, coil_dofs = self._flux_drive
        system = self.system
        order = int(system.full.order)
        if order > 2:
            raise NotImplementedError(f"{self.type_label} '{self.name}': flux_sampler assumes a linear grad u (order "
                                      f'<= 2), got order {order}')
        if order == 1 and coil_dofs is None:
            return ElementVectorSampler(self.domain, mean)
        corners = np.repeat(mean[:, None, :], 4, axis=1)
        elements = self._field_elements()
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            _, gradient = point_values_3d(system.full, system.values, chunk, _CORNERS)          # (m, 4, 3)
            part = -gradient
            if coil_dofs is not None:
                part += MU0 * point_values_3d(self.edge_map, coil_dofs, chunk, _CORNERS)[0]
            corners[chunk] += assembled[chunk][:, None, :] * (part - part.mean(axis=1, keepdims=True))
        return ElementLinearVectorSampler(self.domain, corners)

    def rebuild_operator(self) -> None:
        self._assemble()

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host coefficients) of a renderer component: phi_m nodal, the rest per element."""
        system = self.system
        if component == 'phi_m':
            return system.full, system.values / MU0
        if component in self._values:
            return self.element_field(self._values[component])
        if component in MAGNETIC_3D_CURRENT_NAMES:   # zeros before a coil
            return self.element_field(np.zeros(self.domain.mesh.n_elements))
        if component == MAGNETIC_3D_PERMEABILITY_NAME:
            if self._nonlinear is not None and self._assembled is not None:
                return self.element_field(self._assembled.mean(axis=1))
            materials = self.domain.materials
            return self.element_field(sum(np.asarray(to_host(getattr(materials, name)), dtype=np.float64)
                                          for name in _PERMEABILITY_NAMES) / 3.0)
        if component in _PERMEABILITY_NAMES:
            return self.element_field(getattr(self.domain.materials, component))
        raise KeyError(f"{self.type_label} '{self.name}' has no field '{component}'")

    def warm_start_fields(self) -> dict:
        """Host copy of the unknown u, to seed a build on the same mesh."""
        return {'values': self.system.values.copy()}

    def seed_warm_start(self, fields) -> tuple:
        self.system.values[...] = fields['values']
        self._start_known = True
        self._state['phi_m'][...] = self.xp.asarray(self.system.centroid_values() / MU0, dtype=DTYPE)
        self._source_dirty = True
        return ('phi_m',)

    # --- internals ------------------------------------------------------------
    def _rhs_changed(self) -> None:
        self._source_dirty = True

    def _values_changed(self) -> None:
        self._source_dirty = True

    def _time_label(self):
        return f'solve {self.n_solves}'

    def _assemble(self, full=True):
        """Assembly with C = mu_dc per axis (exp of the loop state in saturating elements); full=False (later
        saturation iterations) skips the anchor / external-field update and the mu_dc read."""
        if full:
            self._prepare_assembly()
        coefficients = self._permeability.copy()
        if self._log_permeability_state is not None:
            coefficients[self._nonlinear] = np.exp(self._log_permeability_state)[:, None]
        self.system.assemble(coefficient_tensor_3d(*coefficients.T))
        self._assembled = coefficients

    def _prepare_assembly(self):
        """What precedes the first assembly after a change: constraints, mu_dc, the magnets' law and the checks."""
        self._update_constraints()
        self._check_coil_terminals()
        if self._exterior_setup is not None:
            self._check_exterior_coils()
            self._update_exterior()
        self._read_permeability()
        if self._magnet_stale:
            self._bind_magnets()
        if self._infinite is not None:
            self._check_infinite_layer()
        self._check_sheet_drives()
        self._coil_field_cache = {}

    def _update_constraints(self):
        """Re-impose the external field (wins shared dofs) and hold the window node nearest the window's lower corner
        at u = 0 when nothing else anchors (no symmetry face, held element, applied field or BEM exterior)."""
        system = self.system
        if self._external is not None:
            self._external = self._external_constraint()   # face settings may follow the external field feature
            system.set_fixed_dofs(self._external_handle, *self._external)
        periodic = self.system.periodic
        needed = (self._exterior_setup is None   # phi_m = 0 at infinity
                  and (self._external is None or not self._external[0].size) and not self._held.any()
                  and all(self.bcs[face].kind == 'neumann' for face in FACES_3D)   # empty: a field at infinity
                  and (periodic is None or not periodic.antiperiodic))   # antiperiodic ties fix the constant
        if self._anchor_handle is None and not needed:
            return
        if self._anchor_dof is None:
            mesh = self.domain.mesh
            nodes = np.unique(mesh.tets[system.window_elements])
            distance = np.linalg.norm(mesh.points[nodes] - np.asarray(mesh.window[:3]), axis=1)
            self._anchor_dof = int(nodes[np.argmin(distance)])
        ids = [self._anchor_dof] if needed else []
        if self._anchor_handle is None:
            self._anchor_handle = system.add_fixed_dofs(ids, 0.0)
        else:
            system.set_fixed_dofs(self._anchor_handle, ids, 0.0)

    def _read_permeability(self):
        """Host float64 (n_elements, 3) mu_dc, checked finite and > 0 on the window elements."""
        materials = self.domain.materials
        permeability = np.stack([np.asarray(to_host(getattr(materials, name)), dtype=np.float64)
                                 for name in _PERMEABILITY_NAMES], axis=1)
        window = permeability[self.system.window_elements]
        if not (np.isfinite(window).all() and (window > 0.0).all()):
            raise ValueError(f"{self.type_label} '{self.name}': mu_dc_xx / mu_dc_yy / mu_dc_zz must be finite and > 0 "
                             'in every window element')
        self._permeability = permeability

    def _host_material(self, name):
        """Host float64 per-element material array, None when no material allocated it."""
        materials = self.domain.materials
        if name not in materials.property_names():
            return None
        return np.asarray(to_host(getattr(materials, name)), dtype=np.float64)

    def _remanence(self):
        """Host float64 (n_elements, 3) B_r, None without a remanence array."""
        components = [self._host_material(name) for name in REMANENCE_3D_ARRAYS]
        if all(component is None for component in components):
            return None
        count = self.domain.mesh.n_elements
        return np.stack([np.zeros(count) if component is None else component for component in components], axis=1)

    def _bind_magnets(self):
        """The nonlinear magnets (magnet_coercivity > 0 in a free window element): a MagnetLaw of their remanence,
        isotropic mu_dc (recoil), coercivity, knee width and J_s; the caps persist while the element set stays (a new
        set: virgin). Raises beside a saturating curve, without a remanence or with mu_dc differing between axes."""
        self._magnet_stale = False
        label = f"{self.type_label} '{self.name}'"
        elements = np.zeros(0, dtype=np.int64)
        coercivity = self._host_material(MAGNET_COERCIVITY)
        if coercivity is not None:
            window = self.system.window_elements
            if not np.isfinite(coercivity[window]).all():
                raise ValueError(f'{label}: magnet_coercivity must be finite in every window element')
            elements = np.flatnonzero((coercivity > 0.0) & window & ~self._held)
        previous = self._magnet
        if not np.array_equal(elements, self._magnet_elements):
            previous = None
            self.system.operator_dirty = True   # the linear / saturation path assembles other coefficients
        self._magnet_elements = elements
        if not elements.size:
            self._magnet = self._solved_magnet = None
            return
        saturation = self._host_material(SATURATION_ARRAY)
        if ((saturation is not None and (saturation[elements] > 0.0).any())
                or any(mask[elements].any() for mask, _ in self._bh_curves)):
            raise ValueError(f'{label}: magnet_coercivity beside saturation_polarization or a bh_curve in one element: '
                             'give the magnet one law (magnet_saturation saturates it)')
        self._read_permeability()
        permeability = self._permeability[elements]
        if (np.ptp(permeability, axis=1) > 1e-12 * permeability[:, 0]).any():
            raise ValueError(f'{label}: a nonlinear magnet needs an isotropic mu_dc (its recoil permeability)')
        remanence = self._remanence()
        if remanence is None:
            raise ValueError(f'{label}: magnet_coercivity needs a remanence (it sets the easy axis)')
        optional = [self._host_material(name) for name in (MAGNET_KNEE_WIDTH, MAGNET_SATURATION)]
        optional = [np.zeros(elements.size) if values is None else values[elements] for values in optional]
        self._magnet = magnet_law_from_arrays(remanence[elements], permeability[:, 0], coercivity[elements], *optional,
                                              previous=previous, label=f'{label} magnet')

    def _solve_magnets(self):
        """Newton (magnet_newton3d) with the nonlinear magnets and, beside them, the saturating elements; then the
        fields of that solve (its caps) and the magnets' irreversible demagnetisation (caps at each element's lowest H
        along the easy axis over the rule points)."""
        self._prepare_assembly()
        law, elements, system = self._magnet, self._magnet_elements, self.system
        base = self._permeability.copy()   # mu_r = 1 where the regions carry the polarisation J
        base[elements] = 1.0
        remanence = self._remanence()
        remanence[elements] = 0.0
        coil_dofs = self._coil_dofs() if self.coils else None

        def coil_field(region_elements):
            if coil_dofs is None:
                return None
            return np.concatenate([self._coil_field(coil_dofs, region_elements[start:start + POST_CHUNK])
                                   for start in range(0, region_elements.size, POST_CHUNK)])

        magnets = MagnetRegion(elements, law, coil_field(elements))
        regions, curves = [magnets], None
        if self._nonlinear is not None:
            base[self._nonlinear] = 1.0
            rows = np.flatnonzero(~self._held[self._nonlinear])
            if rows.size:
                curves = CurveRegion(self._nonlinear[rows], lambda strength: self._curve_coenergy(rows, strength),
                                     coil_field(self._nonlinear[rows]))
                regions.append(curves)
        coefficients = coefficient_tensor_3d(*base.T)
        if not self._newton.solve(system, regions, lambda: system.assemble(coefficients),
                                  lambda: self._drive_load(base, remanence),
                                  started=system.n_solves > 0 or self._start_known):
            self.runtime_warnings.append(self._newton.last_warning)
        assembled = self._permeability.copy()
        if self._nonlinear is not None:
            strength = np.zeros(self._nonlinear.size)
            if curves is not None:
                strength[rows] = curves.strength
            self._log_permeability_state = self._saturated_log_permeability(strength)
            assembled[self._nonlinear] = np.exp(self._log_permeability_state)[:, None]
        self._assembled = assembled
        lookup = np.full(self.domain.mesh.n_elements, -1, dtype=np.int64)
        lookup[elements] = magnets.rows
        self._solved_magnet = (copy.copy(law), lookup)   # shallow: the law replaces its arrays, never writes them
        self._update_fields()
        law.commit(law.caps_after(magnets.rows, magnets.along))

    def _curve_coenergy(self, rows, field_strength) -> tuple:
        """(secant mu, differential mu [H/m], co-energy [J/m^3]) of the saturating elements self._nonlinear[rows] at
        |H| = field_strength: the curves of _saturated_log_permeability, H-indexed with their slope and integral."""
        terms = saturation_coenergy_terms(field_strength, self._permeability[self._nonlinear[rows], 0],
                                          self._saturation[rows], np)
        for compact, curve in self._compact_curves:
            selected = np.flatnonzero(compact[rows])
            if selected.size:
                scale = None if self._magnetization_scale is None else self._magnetization_scale[rows][selected]
                for values, tabulated in zip(terms, tabulated_coenergy_terms(field_strength[selected], curve, np,
                                                                             scale)):
                    values[selected] = tabulated
        return terms

    def _magnet_polarization(self, law, rows, linear_flux, permeability) -> tuple:
        """(P (m, q, 3) = B - mu0 mu_dc H [T], H (m, q, 3) [A/m]) of nonlinear magnet rows at mu0 mu_dc H =
        linear_flux (m, q, 3), mu_dc = permeability (m, 3): what the remanence is in a linear magnet."""
        field = linear_flux / (MU0 * permeability[:, None, :])
        return law.field_terms(rows, field, tangent=False)[0] - (linear_flux - MU0 * field), field

    def _refresh_saturation(self):
        """The saturating window elements (J_s > 0 or a B-H curve: saturation.nonlinear_set, which refuses curve / J_s
        and remanence conflicts; None: no loop), their J_s and compact curve masks; a J_s element with mu_dc
        differing between axes raises; the compact loop state is dropped when the saturating set changes or vanishes."""
        self._saturation_stale = False
        previous = None if self._nonlinear is None else (self._nonlinear_mask, self._nonlinear)
        self._nonlinear = None
        self._saturation = None
        window = self.system.window_elements
        saturation = self._host_material(SATURATION_ARRAY)
        saturating = None if saturation is None else (saturation > 0.0) & window
        if saturating is not None and saturating.any():
            permeability = np.stack([np.asarray(to_host(getattr(self.domain.materials, name)), dtype=np.float64)
                                     for name in _PERMEABILITY_NAMES], axis=1)[saturating]
            if ((permeability[:, 1] != permeability[:, 0]) | (permeability[:, 2] != permeability[:, 0])).any():
                raise ValueError(f"{self.type_label} '{self.name}': an element with saturation_polarization > 0 has "
                                 'different mu_dc_xx / mu_dc_yy / mu_dc_zz (the saturating curve is isotropic: give '
                                 'one mu_dc)')
        else:
            saturating = None

        def remanent():
            remanence = self._remanence()
            return None if remanence is None else (remanence != 0.0).any(axis=1)

        mask, elements, reset, compact_masks = nonlinear_set(
            np, saturating, [element_mask for element_mask, _ in self._bh_curves], remanent,
            f"{self.type_label} '{self.name}'", 'element', previous)
        if reset:
            self._log_permeability_state = None   # the compact state indexes the old set: restart at H = 0
        if mask is None:
            return
        self._nonlinear_mask, self._nonlinear = mask, elements
        self._saturation = (np.zeros(elements.size) if saturating is None
                            else np.where(saturating, saturation, 0.0)[elements])
        self._compact_curves = [(compact, curve) for compact, (_, curve) in zip(compact_masks, self._bh_curves)]
        scale = self._host_material(MAGNETIZATION_SCALE_ARRAY) if self._compact_curves else None
        self._magnetization_scale = None if scale is None else scale[elements]   # the Curie law (curie.py)
        if MAGNETIC_3D_PERMEABILITY_NAME not in self._state:
            self._state[MAGNETIC_3D_PERMEABILITY_NAME] = self.xp.zeros(self.domain.mesh.n_elements, dtype=DTYPE)

    def _solve_saturated(self):
        """Fixed point on ln mu_r of the saturating elements (saturation.run_saturation_loop): each iteration
        assembles with mu = exp(state) there (the first one fully), refactors, solves and proposes ln of the curves'
        secant mu_r at the element |H| = B_rms / (mu0 mu_r), H-based for both curves. The first state is the H = 0
        limit."""
        if self._log_permeability_state is None:
            self._read_permeability()
            self._log_permeability_state = self._saturated_log_permeability(np.zeros(self._nonlinear.size))

        def propose(log_permeability, full):   # the state itself, read by _assemble through the attribute
            self._assemble(full=full)
            self.system.solve(None, extra_load=self._drive_load(self._assembled, self._remanence()))
            # (the fields and linkages once, after the loop)
            field_strength = self._saturating_flux_rms() / (MU0 * np.exp(log_permeability))
            return self._saturated_log_permeability(field_strength)

        run_saturation_loop(self, self._log_permeability_state, propose)   # double direct solves: no stall watch

    def _saturated_log_permeability(self, field_strength):
        """ln of the secant mu_r of the saturating elements at |H| = field_strength (J_s curve with mu_dc_xx, each B-H
        table on its elements)."""
        secant = saturation_permeability(field_strength, self._permeability[self._nonlinear, 0], self._saturation, np)
        for compact, curve in self._compact_curves:
            secant = np.where(compact, 1.0 / (MU0 * tabulated_reluctivity(field_strength, curve, np,
                                                                          self._magnetization_scale)), secant)
        return np.log(secant)

    def _coil_field(self, coil_dofs, chunk):
        """Total-T rule values (m, q, 3) [A/m] of an element chunk, kept across saturation iterations while the coil
        currents hold (up to COIL_FIELD_CACHE_BYTES; full assemblies clear it)."""
        cache = self._coil_field_cache
        currents = tuple((id(coil), coil.current) for coil in self.coils)
        if cache.get('currents') != currents:
            cache.clear()
            cache.update(currents=currents, bytes=0)
        key = (int(chunk[0]), int(chunk[-1]), int(chunk.size))   # sorted subsets of one element set: unique
        field = cache.get(key)
        if field is None:
            field, _, _ = rule_values_3d(self.edge_map, coil_dofs, chunk, RULE_DEGREE)
            if cache['bytes'] + field.nbytes <= COIL_FIELD_CACHE_BYTES:
                cache[key] = field
                cache['bytes'] += field.nbytes
        return field

    def _coil_dofs(self):
        """Nedelec-1 dofs of the total T [A] (sum of current x T per ampere: line integrals add over axes)."""
        return sum(coil.current * coil.per_ampere for coil in self.coils)

    def _solve_once(self):
        """One solve on the assembled operator with the drive's gradient load, then the fields and scalars."""
        self.system.solve(None, extra_load=self._drive_load(self._assembled, self._remanence()))
        self._update_fields()

    def _drive_load(self, permeability, remanence):
        """int grad v . (mu0 mu T + B_r) dV over the active elements at mu = permeability (n_elements, 3) and B_r =
        remanence (n_elements, 3) or None, plus the load of an applied field at infinity (None without any)."""
        background = None
        if self._applied is not None and self._infinite is not None:
            background = self._background_load()
        elif self._applied is not None and self._exterior_setup is not None:
            background = self._incident_field()[0]
        if not self.coils and remanence is None:
            return background
        system = self.system
        elements = np.flatnonzero(system.active)
        if not self.coils:   # B_r constant per element
            load = assemble_lagrange_gradient_load_3d(system.full, remanence, elements=elements, degree=RULE_DEGREE)
            return load if background is None else load + background
        coil_dofs = self._coil_dofs()
        load = np.zeros(system.full.n_dofs)
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            coil_field = self._coil_field(coil_dofs, chunk)
            vector = MU0 * permeability[chunk][:, None, :] * coil_field
            if remanence is not None:
                vector = vector + remanence[chunk][:, None, :]
            load += assemble_lagrange_gradient_load_3d(system.full, vector, elements=chunk, degree=RULE_DEGREE)
        return load if background is None else load + background

    def _chunk_flux(self, chunk, coil_dofs, remanence) -> tuple:
        """(B (m, q, 3) = mu (mu0 T - grad u) + B_r, rule weights (m, q), mu (m, 3), B_r (m, 1 or q, 3)) of the last
        solve on an element chunk; in nonlinear magnets B_r is B - mu0 mu_dc H of their law at each point."""
        system = self.system
        _, gradient, weights = rule_values_3d(system.full, system.values, chunk, RULE_DEGREE)
        mu = self._assembled[chunk]   # (m, 3)
        flux = -mu[:, None, :] * gradient
        if coil_dofs is not None:
            flux += MU0 * mu[:, None, :] * self._coil_field(coil_dofs, chunk)
        residual = np.zeros((chunk.size, 1, 3)) if remanence is None else remanence[chunk][:, None, :]
        if self._solved_magnet is not None:
            law, lookup = self._solved_magnet
            rows = lookup[chunk]
            kept = np.flatnonzero(rows >= 0)
            if kept.size:
                residual = np.broadcast_to(residual, flux.shape).copy()
                residual[kept] = self._magnet_polarization(law, rows[kept], flux[kept], mu[kept])[0]
        flux += residual
        return flux, weights, mu, residual

    def _saturating_flux_rms(self):
        """B_rms [T] (k,) of the saturating elements of the last solve, 0 in held / inactive ones: the loop's only read
        (_update_fields' formula on those elements alone)."""
        nonlinear = self._nonlinear
        flux_rms = np.zeros(nonlinear.size)
        remanence = self._remanence()
        coil_dofs = self._coil_dofs() if self.coils else None
        positions = np.flatnonzero((self.system.active & ~self._held)[nonlinear])
        for start in range(0, positions.size, POST_CHUNK):   # sorted subsets of the field chunks' element set
            chunk_positions = positions[start:start + POST_CHUNK]
            flux, weights, _, _ = self._chunk_flux(nonlinear[chunk_positions], coil_dofs, remanence)
            flux_rms[chunk_positions] = np.sqrt(np.einsum('mqc,mqc,mq->m', flux, flux, weights) / weights.sum(axis=1))
        return flux_rms

    def _field_elements(self) -> np.ndarray:
        """int64 elements with a field: active, not held, not in an infinite-element layer (_layer_energy)."""
        free = self.system.active & ~self._held
        if self._infinite is not None:
            free &= ~self._infinite.layer
        return np.flatnonzero(free)

    def _field_chunks(self, coil_dofs, remanence):
        """Yield (chunk, B, weights, mu, B_r) per POST_CHUNK block of the _field_elements."""
        elements = self._field_elements()
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            yield (chunk, *self._chunk_flux(chunk, coil_dofs, remanence))

    def _coil_linkages(self, chunk, flux, weights, linkages, forces) -> None:
        """linkages[coil] += int T / I . B dV and forces[coil] += (int J x B dV, int r x (J x B) dV) over the chunk (J
        = current curl T per ampere: one Nedelec evaluation per coil)."""
        positions = None
        for coil in self.coils:
            per_ampere, curls, _ = rule_values_3d(self.edge_map, coil.per_ampere, chunk, RULE_DEGREE)
            linkages[coil.name] += float(np.einsum('mqc,mqc,mq->', per_ampere, flux, weights))
            rows = np.flatnonzero(np.abs(curls[:, 0, :]).max(axis=1) > 0.0)   # the winding elements in the chunk
            if rows.size and coil.current != 0.0:
                if positions is None:
                    positions = rule_positions(self.domain.mesh, chunk, tetrahedron_rule(RULE_DEGREE).points)
                density = np.cross(coil.current * curls[rows], flux[rows])
                force, moment = forces[coil.name]
                forces[coil.name] = (force + np.einsum('mqc,mq->c', density, weights[rows]),
                                     moment + np.einsum('mqc,mq->c', np.cross(positions[rows], density),
                                                        weights[rows]))

    def _update_fields(self):
        """Per free element at the rule points: B = mu (mu0 T - grad u) + B_r; element means of B, H = (B - B_r) / (mu0
        mu), w_mag = B^2 / (2 mu0 mu) (saturating elements: int_0^B H dB of their curves per point, _saturated_energy;
        the energy scalar stays the secant W = I Lambda / 2; nonlinear magnets: their law's w = H . B - int_0^H B . dH
        in both), B_abs = |mean B|, B_rms; the energy and each coil's linkage int T / I . B dV;
        phi_m at the centroids; 0 in held / shell elements. Copies the float32 state."""
        system = self.system
        count = self.domain.mesh.n_elements
        values = {name: np.zeros(count) for name in (*_ELEMENT_FIELDS, 'B_rms')}
        energy = 0.0
        coil_linkages = {coil.name: 0.0 for coil in self.coils}
        coil_forces = {coil.name: (np.zeros(3), np.zeros(3)) for coil in self.coils}
        saturated = None   # row of each element among the saturating ones (-1 elsewhere) after a saturation loop
        if (self._nonlinear is not None and self._log_permeability_state is not None
                and self._permeability is not None):
            saturated = np.full(count, -1, dtype=np.int64)
            saturated[self._nonlinear] = np.arange(self._nonlinear.size)
        coil_dofs = self._coil_dofs() if self.coils else None
        self._flux_drive, self._flux_sampler = (self._assembled, coil_dofs), None
        for chunk, flux, weights, mu, residual in self._field_chunks(coil_dofs, self._remanence()):
            volume = weights.sum(axis=1)
            mean_flux = np.einsum('mqc,mq->mc', flux, weights) / volume[:, None]
            mean_residual = (residual[:, 0] if residual.shape[1] == 1
                             else np.einsum('mqc,mq->mc', residual, weights) / volume[:, None])
            field_strength = (mean_flux - mean_residual) / (MU0 * mu)
            for axis, name in enumerate(_AXES):
                values[f'B_{name}'][chunk] = mean_flux[:, axis]
                values[f'H_{name}'][chunk] = field_strength[:, axis]
            values['B_abs'][chunk] = np.linalg.norm(mean_flux, axis=1)
            # B^2 / (2 mu0 mu): the density of the energy scalar below (as 2D; B . H / 2 differs inside magnets), the
            # curves' int_0^B H dB on saturating elements
            stored = np.einsum('mqc,mqc,mc,mq->m', flux, flux, 0.5 / (MU0 * mu), weights)
            if self._solved_magnet is not None:
                self._magnet_energy(chunk, flux, residual, weights, mu, stored)
            values['w_mag'][chunk] = stored / volume
            if saturated is not None:
                self._saturated_energy(chunk, saturated[chunk], flux, weights, volume, values['w_mag'])
            values['B_rms'][chunk] = np.sqrt(np.einsum('mqc,mqc,mq->m', flux, flux, weights) / volume)
            energy += float(stored.sum())
            self._coil_linkages(chunk, flux, weights, coil_linkages, coil_forces)
        if self._infinite is not None:
            energy += self._layer_energy()
        if self._exterior_setup is not None:
            energy += self._exterior_energy()
        current_density = {name: self._values[name] for name in MAGNETIC_3D_CURRENT_NAMES if name in self._values}
        self._values = {**values, **current_density}
        for _, _, matrix in self._sheets:   # the sheets' energy mu_r d int |grad_s u|^2 dA / (2 mu0)
            energy += 0.5 * float(system.values @ (matrix @ system.values)) / MU0
        self._energy = energy
        self._linkages = coil_linkages
        self._coil_forces = coil_forces
        xp = self.xp
        self._state['phi_m'][...] = xp.asarray(system.centroid_values() / MU0, dtype=DTYPE)
        for name in _ELEMENT_FIELDS:
            self._state[name][...] = xp.asarray(values[name], dtype=DTYPE)
        if MAGNETIC_3D_PERMEABILITY_NAME in self._state:
            self._state[MAGNETIC_3D_PERMEABILITY_NAME][...] = xp.asarray(self._assembled.mean(axis=1), dtype=DTYPE)

    def _magnet_energy(self, chunk, flux, residual, weights, mu, stored) -> None:
        """stored (m,) [J] of the chunk's nonlinear magnet elements = int w dV of their law, w = H . B - int_0^H B . dH
        (0 at the remanent state; dw / dB = H; the 2D triangle solver's density)."""
        law, lookup = self._solved_magnet
        rows = lookup[chunk]
        kept = np.flatnonzero(rows >= 0)
        if not kept.size:
            return
        field = (flux[kept] - residual[kept]) / (MU0 * mu[kept][:, None, :])
        coenergy = law.field_terms(rows[kept], field, tangent=False)[2]
        density = (np.einsum('mqc,mqc->mq', field, flux[kept] - 0.5 * MU0 * field) - coenergy)
        stored[kept] = np.einsum('mq,mq->m', density, weights[kept])

    def _saturated_energy(self, chunk, rows, flux, weights, volume, w_mag) -> None:
        """w_mag[chunk] of the chunk's saturating elements (rows >= 0: their rows among self._nonlinear) = the element
        mean of int_0^|B| H dB of their curves at the rule points' |B| (saturation.curve_energy_density; J_s elements
        have an isotropic mu_dc)."""
        kept = np.flatnonzero(rows >= 0)
        if not kept.size:
            return
        index = rows[kept]
        magnitude = np.sqrt(np.einsum('mqc,mqc->mq', flux[kept], flux[kept]))
        elements = self._nonlinear[index]
        saturation = None if self._saturation is None else self._saturation[index][:, None]
        curves = [(compact[index][:, None], curve) for compact, curve in self._compact_curves]
        scale = None if self._magnetization_scale is None else self._magnetization_scale[index][:, None]
        density = curve_energy_density(magnitude, (self._permeability[elements, 0][:, None],), saturation, curves,
                                       scale, np)
        w_mag[chunk[kept]] = np.einsum('mq,mq->m', density, weights[kept]) / volume[kept]

    def _layer_energy(self) -> float:
        """int B'^2 / (2 mu0 mu_r) dV' of the infinite-element layer at its rule (B' = -mu_r F^-T grad (u - g) of the
        reduced potential, mu_r = 1 unless model_check is overridden, g the background lift with an applied field): the
        exterior's energy (with an applied field the energy of the field it scatters)."""
        mapping, system = self._infinite, self.system
        elements = np.flatnonzero(system.active & mapping.layer)
        degree = mapping.quadrature_degree(RULE_DEGREE)
        reference = tetrahedron_rule(degree).points
        values = system.values if self._applied is None else system.values - self._background_lift()
        energy = 0.0
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            _, gradient, weights = rule_values_3d(system.full, values, chunk, degree)
            points = tetrahedron_geometry(self.domain.mesh, chunk).points(reference)
            physical, volume = mapping.gradient_transform(points, gradient)
            energy += float(np.einsum('mqc,mqc,mc,mq,mq->', physical, physical, self._permeability[chunk], weights,
                                      volume, optimize=True)) / (2.0 * MU0)
        return energy

    def _write_current_density(self):
        """J = curl T [A/m^2] per window element (constant on Nedelec-1), host float64 and float32 state."""
        system = self.system
        count = self.domain.mesh.n_elements
        density = np.zeros((count, 3))
        elements = np.flatnonzero(system.window_elements)
        coil_dofs = self._coil_dofs()
        for start in range(0, elements.size, POST_CHUNK):
            chunk = elements[start:start + POST_CHUNK]
            _, curls, _ = rule_values_3d(self.edge_map, coil_dofs, chunk, RULE_DEGREE)
            density[chunk] = curls[:, 0, :]
        xp = self.xp
        for axis, name in enumerate(MAGNETIC_3D_CURRENT_NAMES):
            self._values[name] = density[:, axis]
            self._state[name] = xp.asarray(density[:, axis], dtype=DTYPE)

    def _record_probes(self, time, replace_same_time=False) -> None:
        """B_abs = |mu (mu0 T - grad u) + B_r| at the point (0 in a held element) or phi_m = u / mu0."""
        if not self.probes:
            return
        system = self.system
        remanence = self._remanence()
        coil_dofs = self._coil_dofs() if self.coils else None
        for probe, element, reference in self.probes:
            elements, point = np.array([element]), reference[None, :]
            potential, gradient = evaluate_lagrange_3d(system.full, system.values, elements, point)
            if probe.field_component == 'phi_m':
                value = potential[0] / MU0
            elif self._held[element] or self._assembled is None:
                value = 0.0
            else:
                mu = self._assembled[element]
                flux = -mu * gradient[0]
                if coil_dofs is not None:
                    flux = flux + MU0 * mu * evaluate_nedelec_3d(self.edge_map, coil_dofs, elements, point)[0][0]
                row = -1 if self._solved_magnet is None else int(self._solved_magnet[1][element])
                if row >= 0:   # flux is mu0 mu_dc H so far
                    flux = flux + self._magnet_polarization(self._solved_magnet[0], np.array([row]),
                                                            flux[None, None, :], mu[None, :])[0][0, 0]
                elif remanence is not None:
                    flux = flux + remanence[element]
                value = float(np.linalg.norm(flux))
            probe.record_value(np.float32(value), time, replace_same_time)
