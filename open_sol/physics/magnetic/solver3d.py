"""3D magnetostatics by the reduced magnetic scalar potential on the 7-point DiffusionSystem:
unknown u = mu0 Omega [T m] with c = mu_dc per axis, so the physical face flux c (w - grad u) is B itself; the drive w =
mu0 T + B_r / mu_dc enters as face terms (stranded coils by T-Omega: T along the coil axis, J = curl T), symmetry (u =
0) / insulation (Neumann) faces, ideal-iron held regions, a uniform external field on the held outer ring and a corner
anchor for all-Neumann models; saturating materials (J_s curve, B-H tables) by a fixed point on ln mu; energy and coil
flux linkage from the face flows; the coils' Lorentz force density and force / torque totals from the cell-centre J
and B (core.body_totals). Cartesian Domain3D only."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.body_totals import reached_planes, totals_scalars, unfold_totals
from ...core.constants import DTYPE, FACES_3D, MU0
from ...core.damped_iteration import DampedIteration, DampingSettings
from ...core.fv_diffusion import DiffusionPhysicsBase, DiffusionSystem, FieldSnapshots, ScalarBoundaryConfig
from ...core.fv_diffusion_3d import (axis_centre_flux_3d, axis_face_flow_3d, axis_face_flow_energy_3d,
                                     centre_gradient_3d, edge_extension_views_3d, face_drive_divergence_3d,
                                     face_drive_integrals_3d, face_drive_terms_3d)
from ...core.monitors import FieldProbe
from ...core.solver_base import quasi_static_step
from .coils3d import coil_drive_per_ampere
from .kept_preconditioner import KeptPreconditionerSolver, kept_preconditioner_solver
from .fields import (MAGNETIC_3D_CURRENT_NAMES, MAGNETIC_3D_FIELD_NAMES, MAGNETIC_3D_PERMEABILITY_NAME,
                     MAGNETIC_3D_PROBE_COMPONENTS, MagneticFields3D)
from .materials import (MAGNETIC_3D_SCHEMA, MAGNETIZATION_SCALE_ARRAY, PERMEABILITY_3D_ARRAYS, REMANENCE_3D_ARRAYS,
                        SATURATION_ARRAY)
from .mirror_totals import MirrorTotals, tensor_touched_faces
from .renderer import MagneticRenderer3D
from .saturation import (ANDERSON_DEPTH, TENSOR_NONLINEAR_METHODS, bh_curve, curve_energy_density, nonlinear_set,
                         run_saturation_loop, saturation_permeability, tabulated_reluctivity)

_ANCHOR_TEXT = 'symmetry face, ideal iron region, external-field ring or the corner anchor'
REMEDY_TEXT_3D = 'Give every window {item} mu_dc > 0.'   # item: cell / element (solver_fem3d)
_PERMEABILITY_NAMES = ('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')
_AXES = 'xyz'


@dataclass(eq=False)
class CoilRegion3D:
    """Runtime object of a stranded coil: axis index (0, 1, 2), turns, current [A] (> 0 counter-clockwise seen from
    +axis; the live value: MagneticPhysics3D.set_coil_current changes it, nothing else may), axial length h [m], T per ampere [1/m] (HOST float64 window array along the axis: read once per assembly
    and per scalars read, so it stays off the device peak; its readers upload it), mirror_factor (2 per model
    mirror plane its winding reaches: its image joins it in series) and the window sides its winding touches."""
    name: str
    axis_index: int
    turns: int
    current: float
    axial_length: float
    per_ampere: object
    mirror_factor: float = 1.0
    touched: frozenset = frozenset()


class MagneticPhysics3D(MirrorTotals, FieldSnapshots, DiffusionPhysicsBase):
    """3D magnetostatics div(mu_dc (grad u - w)) = 0 on the physical window of a Cartesian Domain3D: one DiffusionSystem
    solve per change (a saturation loop when a cell saturates); phi_m = u / mu0, B from the face fluxes, H = (B - B_r)
    / (mu0 mu_dc), J = curl T, edge-extended into any PML shell; energy and coil results of the model unfolded over its
    mirror planes (set_mirror_faces)."""

    name = 'magnetic'
    type_label = 'magnetostatics_3d'
    material_schema = MAGNETIC_3D_SCHEMA
    _probe_field = 'B_abs'
    _probe_label = 'magnetic probe'
    coordinate_grids = ('cartesian',)   # the ring potential, the drives and the coil slices read Cartesian widths

    def __init__(self, domain, tol: float = 1e-8, max_iter: int = 5000, compute_residual: bool = False,
                 precision: str = 'float64', nonlinear_tolerance: float = 1e-6, nonlinear_max_iterations: int = 100,
                 nonlinear_relaxation: float = 0.5, nonlinear_method: str = 'auto', linear_solver=None):
        if domain.dimensions != 3:
            raise ValueError(f'{self.type_label} needs a 3D domain (2D models: magnetostatics)')
        system = DiffusionSystem(
            domain, precision, tol, max_iter, label=lambda: f"{self.type_label} '{self.name}'",
            unknown_name='magnetic scalar potential', anchor_text=_ANCHOR_TEXT,
            remedy_text=REMEDY_TEXT_3D.format(item='cell'),
            compute_residual=compute_residual,
            linear_solver=kept_preconditioner_solver(linear_solver))   # kept across the saturation loop
        self._init_diffusion(domain, ScalarBoundaryConfig(), system)   # every face insulated (Neumann, decision 4)
        self.coils = []
        self._source_dirty = True
        self._drive_stale = True
        self._face_drives = None   # face_drive_terms_3d of w = mu0 T + B_r / mu_dc (None: no coil, no remanence)
        self._drive_rhs = None
        self._assembled_unsolved = False   # an assembly since the last solve: face flow / B reads raise
        self._corner_anchored = False   # window cell (0, 0, 0) held at u = 0 by the type (all-Neumann models)
        # saturation: fixed point on ln of the isotropic secant mu_r of the saturating cells (float64 window, 0
        # elsewhere), Anderson-mixed or damped Picard, as the 2D tensor loop
        nonlinear_method = 'anderson' if nonlinear_method == 'auto' else nonlinear_method
        if nonlinear_method not in TENSOR_NONLINEAR_METHODS:
            raise ValueError(f"{self.type_label}: nonlinear_method must be 'auto' or one of {TENSOR_NONLINEAR_METHODS}, "
                             f'got {nonlinear_method!r} (no Newton tangent on tensor grids)')
        self.runtime_warnings = []      # append-only (unconverged saturation loops); the studies log new ones
        self.picard = DampedIteration(
            DampingSettings(nonlinear_tolerance, nonlinear_max_iterations, nonlinear_relaxation,
                            anderson_depth=ANDERSON_DEPTH if nonlinear_method == 'anderson' else 0),
            label=lambda: f"{self.type_label} '{self.name}' saturation", physics=lambda: self.name,
            task='finding the permeability that matches the field (iron saturating along its B-H curve)',
            quantity='largest change of ln(permeability) between iterations')
        self._log_permeability_state = None   # loop state (warm start of the next loop); None = linear mu_dc
        self._saturation = None         # float64 J_s [T] of the saturating cells (k,), None = no J_s > 0
        self._bh_curves = []            # (window bool mask, saturation.BHCurve) per add_bh_curve, later wins
        self._magnetization_scale = None   # float64 (k,) Curie-law table scale of the saturating cells (None: 1)
        self._nonlinear_cells = None    # bool window of the J_s > 0 and curve cells; None: no loop
        self._nonlinear_flat = None     # their flat window indices (k,): the compact loop state's cells
        self._saturation_stale = True
        self._permeability = None       # checked mu_dc_xx / _yy / _zz window views of the last full assembly
        self.prepare(domain)

    def set_infinite_elements(self, mask, kind: str, center, axis: str = 'z', pole_distance: float = 0.0):
        """Not built on rectangular cells (the stretch of MagneticPhysics.set_infinite_elements is 2D only):
        NotImplementedError; tetrahedra (MagneticFEMPhysics3D) have it."""
        raise NotImplementedError(f"magnetostatics_3d '{self.name}': no infinite-element layer on rectangular cells "
                                  '(the cell stretch is built for 2D windows only): use a tetrahedron mesh')

    # --- PhysicsSolver contract ---------------------------------------------

    def prepare(self, domain) -> None:
        """Register the permeability arrays, prepare the window system and allocate the fields; assembly is deferred."""
        self.domain = domain
        self.xp = domain.xp   # numpy (cpu backend) or cupy
        domain.materials.add_properties(self.material_schema)
        system = self.system
        system.prepare(domain)
        if isinstance(system.linear_solver, KeptPreconditionerSolver):
            system.linear_solver.bind_window(system.window_shape)
        if min(system.window_shape) < 3:
            raise ValueError(f"{self.type_label} '{self.name}' needs at least 3 x 3 x 3 window cells, got "
                             f'{system.window_shape}')
        shape = tuple(domain.materials.shape)
        if self.fields is None or self.fields.shape != shape:
            self.fields = MagneticFields3D(shape, xp=self.xp)
        window = system.window
        self._phi_window = self.fields.phi_m[window]
        self._bind_window(self.fields.phi_m)
        self._derived_pml_copies = [pair for field_name in MAGNETIC_3D_FIELD_NAMES[1:]
                                    for pair in edge_extension_views_3d(getattr(self.fields, field_name), window)]
        # build_rhs input: no volume sources (0-d: the source kernels broadcast it, no float32 window)
        self._zero_source = self.xp.zeros((), dtype=DTYPE)
        # window face / centre coordinates [m] from the window's lower corner (host float64), the external ring's frame
        self._faces = tuple(np.concatenate(([0.0], np.cumsum(widths)))
                            for widths in (system.dx_window, system.dy_window, system.dz_window))
        self._centres = tuple(0.5 * (faces[:-1] + faces[1:]) for faces in self._faces)
        self._source_dirty = True
        self._drive_stale = True
        self._assembled_unsolved = False
        self._corner_anchored = False
        self._log_permeability_state = None
        self._saturation_stale = True

    def finalize(self) -> None:
        """Assemble once (fails early on a non-positive permeability)."""
        self._assemble()

    def materials_changed(self, names) -> None:
        names = set(names)
        if PERMEABILITY_3D_ARRAYS & names:
            self.system.operator_dirty = True
        if names.intersection(REMANENCE_3D_ARRAYS):
            self._drive_stale = True
            self._source_dirty = True
        if SATURATION_ARRAY in names or MAGNETIZATION_SCALE_ARRAY in names:
            self._saturation_stale = True
            self.system.operator_dirty = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the operator or a drive changed (always at the first call; a saturation loop when a
        material sets saturation_polarization or a B-H curve); probes sample after a re-solve and at every dt = inf
        call, never on unchanged time steps."""
        system = self.system
        quasi_static_step(t, dt, system.operator_dirty or self._source_dirty or system.n_solves == 0, self._re_solve,
                          self._record_probes)

    def _re_solve(self):
        """The saturation loop when a cell saturates, else assembly (when dirty) and one linear solve."""
        if self._saturation_stale:
            self._refresh_saturation()
        if self._nonlinear_cells is not None:
            self._solve_saturated()
        else:
            if self.system.operator_dirty:
                self._assemble()
            self._solve_once()
        self._source_dirty = False

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        fields = self.fields
        names = (MAGNETIC_3D_FIELD_NAMES + (MAGNETIC_3D_CURRENT_NAMES if fields.has_current_density else ())
                 + ((MAGNETIC_3D_PERMEABILITY_NAME,) if fields.has_effective_permeability else ()))
        state = {name: getattr(fields, name) for name in names}
        for array_name in self.material_schema:
            state[array_name] = getattr(self.domain.materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        raise ValueError(f"{self.type_label} '{self.name}' has no source slots; got '{name}'")

    def renderer(self):
        return MagneticRenderer3D(self)

    # --- snapshot solutions (FieldSnapshots): the full-grid fields the renderer reads (phi_m, B, H, w_mag; J and
    # mu_eff once allocated), materials: mu_dc_xx / _yy / _zz ---
    def _solution_arrays(self) -> dict:
        fields = self.fields
        names = (MAGNETIC_3D_FIELD_NAMES + (MAGNETIC_3D_CURRENT_NAMES if fields.has_current_density else ())
                 + ((MAGNETIC_3D_PERMEABILITY_NAME,) if fields.has_effective_permeability else ()))
        return {name: getattr(fields, name) for name in names}

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in _PERMEABILITY_NAMES}

    def scalars(self) -> dict:
        """energy [J], per coil <name>_flux_linkage [Wb] / <name>_inductance [H] and the Lorentz totals
        <name>_force_x / _y / _z [N], _torque_x / _y / _z [N m] (about the model origin; lorentz_totals); {} before a
        solve."""
        if self.system.n_solves == 0:
            return {}
        totals = self._flow_totals()
        values = {'energy': self.field_energy(totals)}
        for coil in self.coils:
            result = self.coil_results(coil, totals)
            values[f'{coil.name}_flux_linkage'] = result['flux_linkage']
            values[f'{coil.name}_inductance'] = result['inductance']
            values.update(totals_scalars(coil.name, *self.lorentz_totals(coil)))
        return values

    def lorentz_force_density(self) -> tuple:
        """(f_x, f_y, f_z) = J x B [N/m^3] full-grid float32 (persistent buffers, rewritten per call) of the last solve:
        the cell-centre coil J = curl T and B on the window, 0 in the PML shell, before a solve and without a coil (the
        LorentzForceSolver hook). Coil currents only: no magnetisation force. One component at a time (one window
        temporary)."""
        fields = self.fields
        xp = self.xp
        buffers = getattr(self, '_lorentz_buffers', None)
        if buffers is None or buffers[0].shape != fields.B_abs.shape:
            buffers = self._lorentz_buffers = tuple(xp.zeros(fields.B_abs.shape, dtype=DTYPE) for _ in range(3))
        if not fields.has_current_density or self.system.n_solves == 0:
            for buffer in buffers:
                buffer[...] = 0.0
            return buffers
        window = self.system.window
        current = (fields.J_x[window], fields.J_y[window], fields.J_z[window])
        flux = (fields.B_x[window], fields.B_y[window], fields.B_z[window])
        for axis in range(3):
            first, second = (axis + 1) % 3, (axis + 2) % 3
            view = buffers[axis][window]
            xp.multiply(current[first], flux[second], out=view)
            view -= current[second] * flux[first]
        return buffers

    def lorentz_totals(self, coil: CoilRegion3D) -> tuple:
        """(F, M) (3,) [N], [N m] of a coil at the last solve: the cell sums of its own J = curl(I T) times the total
        cell-centre B (int J x B dV, int r x (J x B) dV, r the cell centre from the window corner = the model origin),
        unfolded over the model mirror planes it reaches (body_totals); cached per solve. Two window arrays of J beside
        one force component at a time."""
        system = self.system
        if system.n_solves == 0:
            raise RuntimeError(f"{self.type_label} '{self.name}': coil '{coil.name}' needs a solve first")
        cache = getattr(self, '_lorentz_cache', None)
        if cache is None or cache[0] != system.n_solves:
            cache = self._lorentz_cache = (system.n_solves, {})
        if coil.name not in cache[1]:
            cache[1][coil.name] = self._coil_lorentz(coil)
        force, moment = cache[1][coil.name]
        window = tuple(float(faces[0]) for faces in self._faces) + tuple(float(faces[-1]) for faces in self._faces)
        planes = reached_planes(self.mirror_faces, coil.touched, window) if self.mirror_faces else []
        return unfold_totals(force, moment, planes)

    def _coil_lorentz(self, coil) -> tuple:
        """(int J x B dV, int r x (J x B) dV) (3,) of one coil's cells (unreduced over mirror planes)."""
        xp = self.xp
        system = self.system
        window = system.window
        fields = self.fields
        flux = (fields.B_x[window], fields.B_y[window], fields.B_z[window])
        potential = xp.asarray(coil.per_ampere) * coil.current
        axis = coil.axis_index
        current = [None, None, None]
        for gradient_axis in range(3):
            if gradient_axis == axis:
                continue
            component = 3 - axis - gradient_axis
            sign = 1.0 if (gradient_axis - component) % 3 == 1 else -1.0   # as _write_current_density
            current[component] = sign * centre_gradient_3d(potential, gradient_axis, system.geometry_3d)
        del potential
        widths = (system.dx_window, system.dy_window, system.dz_window)
        shapes = ((-1, 1, 1), (1, -1, 1), (1, 1, -1))
        volume = 1.0
        for width, shape in zip(widths, shapes):
            volume = volume * xp.asarray(np.asarray(width, dtype=np.float64).reshape(shape))
        centres = [xp.asarray(centre.reshape(shape)) for centre, shape in zip(self._centres, shapes)]
        force, moment = np.zeros(3), np.zeros(3)
        for component in range(3):
            first, second = (component + 1) % 3, (component + 2) % 3
            density = 0.0
            if current[first] is not None:
                density = density + current[first] * flux[second]
            if current[second] is not None:
                density = density - current[second] * flux[first]
            if isinstance(density, float):
                continue
            weighted = density * volume
            del density
            force[component] = float(xp.sum(weighted, dtype=xp.float64))
            # r x f: f_c enters M_first with +r_second and M_second with -r_first ((c, first, second) cyclic)
            moment[first] += float(xp.sum(weighted * centres[second], dtype=xp.float64))
            moment[second] -= float(xp.sum(weighted * centres[first], dtype=xp.float64))
            del weighted
        return force, moment

    def work_counters(self) -> dict:
        """The saturation loop's counters (nonlinear_runs / _iterations / _unconverged) and its kept-preconditioner
        solves once it ran, else {}."""
        if not self.picard.n_runs:
            return {}
        counters = self.picard.work_counters()
        if isinstance(self.system.linear_solver, KeptPreconditionerSolver):
            counters.update(self.system.linear_solver.work_counters())
        return counters

    # --- magnetics API (settings, set_face_bc: DiffusionPhysicsBase; BCSide('neumann', 0) = magnetic insulation, the
    # default; BCSide('dirichlet', 0) = symmetry, u = 0: field normal to the face) ----------------------------------

    def add_boundary_flux(self, weights, value, outline=False) -> None:
        raise NotImplementedError(f"{self.type_label} '{self.name}' takes no boundary flux (a normal B through a face "
                                  'is not a magnetic source)')

    def add_ideal_iron(self, mask, potential=0.0) -> None:
        """Hold Omega = potential [A] (u = mu0 Omega; scalar or full-grid array) on the window cells under mask: ideal
        iron (mu -> inf: H = 0 inside, B normal to its surface); B and H read 0 there."""
        self._release_corner_anchor()   # a later held region decides the anchor again
        system = self.system
        mask_window = system.window_mask(mask, 'ideal iron')
        values = system.window_values(potential, 'ideal iron potential', system.dtype)
        system.set_fixed(mask_window, MU0 * values)   # operator_dirty: the re-assembly refreshes the drives too

    def set_external_field(self, B_x: float, B_y: float, B_z: float) -> None:
        """Uniform external flux density [T]: the outermost window cells of every face that is no model mirror plane
        are held at u = -B . (r - c) evaluated at their faces toward the free cells (c on every symmetry plane, else the
        window's lower corner: mirror_fields.reference_point), so a uniform field is exact on any widths; a mirror
        face keeps its own condition. After set_mirror_faces; ValueError when the field does not fit a plane."""
        self._release_corner_anchor()
        values, mask = self._external_ring((float(B_x), float(B_y), float(B_z)))
        self.system.set_fixed(mask, values)

    def add_coil(self, name: str, mask, axis: str, turns: int, current: float, path=None) -> CoilRegion3D:
        """Stranded coil around axis 'x' / 'y' / 'z' on the masked winding cells (closed around a hole in every slice
        normal to the axis): T = turns current / h * s along the axis (coils3d), J = curl T. A computed current path
        (path, coils_general3d) is tetrahedra only."""
        if path is not None:
            raise NotImplementedError(f"coil '{name}': a computed current path (any winding shape) needs a tetrahedron "
                                      'mesh; the tensor grid winds around the coil axis only')
        if int(turns) < 1:
            raise ValueError(f"coil '{name}': turns must be >= 1, got {turns}")
        if axis not in _AXES:
            raise ValueError(f"coil '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        system = self.system
        mask_window = system.window_mask(mask, f"coil '{name}'")
        mask_host = to_host(mask_window)
        per_ampere, axial_length = coil_drive_per_ampere(
            mask_host, axis, (system.dx_window, system.dy_window, system.dz_window), int(turns), f"coil '{name}'")
        touched = tensor_touched_faces(mask_host)
        coil = CoilRegion3D(name, _AXES.index(axis), int(turns), float(current), axial_length,
                            np.asarray(per_ampere, dtype=np.float64), self._coil_mirror_factor(name, touched),
                            frozenset(touched))
        self.coils.append(coil)
        self._write_current_density()
        self._drive_stale = True
        self._source_dirty = True
        return coil

    def set_coil_current(self, coil: CoilRegion3D, current: float) -> None:
        """Change a coil's current [A] (a reused sweep build): J and the face drive follow; the next step re-solves
        (the saturation loop from its last state)."""
        if float(current) == coil.current:
            return
        coil.current = float(current)
        self._write_current_density()
        self._drive_stale = True
        self._source_dirty = True

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next run re-solves when an input changed."""
        for probe in self.probes:
            probe.clear()

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated anhysteretic B-H curve [(H [A/m], B [T]), ...] (saturation.bh_curve rules) on the window cells
        under the full-grid bool mask: isotropic mu_r = B(|H|) / (mu0 |H|) there, mu_dc ignored; a later curve wins
        shared cells. False (nothing added) when the mask covers no window cell."""
        curve = bh_curve(rows, self.xp)
        mask_window = self.system.window_mask(mask, 'B-H curve').copy()
        if not bool(self.xp.any(mask_window)):
            return False
        self._bh_curves.append((mask_window, curve))
        self._log_permeability_state = None   # the next loop starts from every curve's H = 0 limit
        self._saturation_stale = True
        self.system.operator_dirty = True
        return True

    def coil_results(self, coil: CoilRegion3D, totals=None) -> dict:
        """current, turns (the drawn winding's), flux_linkage [Wb] = mirror_factor x the sum over the faces normal to
        the coil axis of B_n A times the integral of T / I across the face (with a ring or held cells, up to their
        boundary term: decision 5; its images on the mirror planes it reaches join it in series), inductance =
        flux_linkage / current [H] (nan at zero current), energy [J] (field_energy), mirror_factor; totals:
        _flow_totals() when already computed."""
        if self.system.n_solves == 0:
            raise RuntimeError(f"{self.type_label} '{self.name}': coil '{coil.name}' needs a solve first")
        totals = self._flow_totals() if totals is None else totals
        linkage = coil.mirror_factor * totals[1][coil]
        inductance = linkage / coil.current if coil.current != 0.0 else float('nan')
        return {'current': coil.current, 'turns': coil.turns, 'flux_linkage': linkage, 'inductance': inductance,
                'energy': self.field_energy(totals), 'mirror_factor': coil.mirror_factor}

    def field_energy(self, totals=None) -> float:
        """Energy [J] = sum over the faces touching a free cell of (B_n A)^2 / (2 mu0 conductance), i.e. of B_n^2 / (2 mu0
        mu_face) times the face volume A d (held-free faces: the free half cell; held cells and the ring excluded; with
        remanence the energy of B alone, not the magnet's co-energy), times window_mirror_factor (the images on the
        model mirror planes); totals: _flow_totals() when already computed."""
        totals = self._flow_totals() if totals is None else totals
        return self.window_mirror_factor * totals[0] / (2.0 * MU0)

    def add_probe(self, ix: int, iy: int, iz: int, component: str = 'B_abs') -> FieldProbe:
        """Record field `component` (B_abs [T] or phi_m [A]) at full-grid cell (ix, iy, iz) whenever step records."""
        if component not in MAGNETIC_3D_PROBE_COMPONENTS:
            raise ValueError(f'{self.type_label} probe component must be one of {MAGNETIC_3D_PROBE_COMPONENTS}, got '
                             f'{component!r}')
        self.system.require_window_cell(ix, iy, self._probe_label, iz)
        probe = FieldProbe(ix, iy, component, iz=iz)
        self.probes.append(probe)
        return probe

    def rebuild_operator(self) -> None:
        """Re-assemble the operator, held-cell elimination and preconditioner."""
        self._assemble()

    def warm_start_fields(self) -> dict:
        """Host copy of the window unknown u, to seed a build on the same mesh."""
        return {'unknown': np.array(to_host(self.system.unknown2d))}

    def seed_warm_start(self, fields) -> tuple:
        """Write warm_start_fields() of another build (unknown on free cells, phi_m); B and H wait for the next solve."""
        self.system.seed_unknown(fields['unknown'])
        self._write_potential_field()
        self._source_dirty = True
        return ('phi_m',)

    # --- internals ------------------------------------------------------------

    def _assemble(self, full=True):
        """Assembly with c = mu_dc per axis, exp of the saturation state in the saturating cells (the system keeps
        solve-dtype copies: H and the remanence drive read them); full=False (later saturation iterations: only those
        c > 0 changed) skips the corner anchor, the mu_dc read / check and the anchor check. The stale drive terms and
        the kept wrapper's binding of the previous operator go first: they would sit beside the new assembly and its
        multigrid setup / factorisation (the peak)."""
        self._face_drives = self._drive_rhs = None   # depend on the assembled c: rebuilt by the next solve
        self._drive_stale = True
        self._assembled_unsolved = True
        if isinstance(self.system.linear_solver, KeptPreconditionerSolver):   # no PCGSolver: the system skips it
            self.system.linear_solver.release_operator()
        if full:
            self._update_corner_anchor()
            self._read_permeability()
        coefficients = self._permeability
        if self._log_permeability_state is not None:   # the compact state (k,) on the saturating cells
            secant = self.xp.exp(self._log_permeability_state).astype(self.system.dtype)
            updated = []
            for mu in coefficients:
                coefficient = mu.astype(self.system.dtype)   # a contiguous copy of the window view
                coefficient.reshape(-1)[self._nonlinear_flat] = secant
                updated.append(coefficient)
            coefficients = tuple(updated)
        self.system.assemble(coefficients[0], coefficients[1], None, self.bcs, 0.0, c_zz=coefficients[2],
                             check_anchors=full)

    def _read_permeability(self):
        """Keep the window views of mu_dc_xx / _yy / _zz, checked finite and > 0."""
        materials = self.domain.materials
        window = self.system.window
        xp = self.xp
        permeability = tuple(getattr(materials, name)[window] for name in _PERMEABILITY_NAMES)
        if any(bool(xp.any(~(mu > 0) | ~xp.isfinite(mu))) for mu in permeability):
            raise ValueError(f"{self.type_label} '{self.name}': mu_dc_xx / mu_dc_yy / mu_dc_zz must be finite and > 0 "
                             'in every window cell')
        self._permeability = permeability

    def _refresh_saturation(self):
        """Compact J_s and the saturating cells (J_s > 0 or a B-H curve: saturation.nonlinear_set, which refuses curve /
        J_s and remanence conflicts; None: no loop, mu_eff stays unallocated); a J_s cell with mu_dc differing between
        axes raises (one sync); the loop state is dropped when the saturating set changes or vanishes."""
        self._saturation_stale = False
        self._saturation = None
        materials = self.domain.materials
        names = materials.property_names()
        window = self.system.window
        xp = self.xp
        saturation = saturating = None
        if SATURATION_ARRAY in names:
            saturation = materials.saturation_polarization[window].astype(np.float64)
            saturating = saturation > 0.0
            if bool(xp.any(saturating)):
                mu_xx, mu_yy, mu_zz = (getattr(materials, name)[window] for name in _PERMEABILITY_NAMES)
                if bool(xp.any(saturating & ((mu_xx != mu_yy) | (mu_xx != mu_zz)))):
                    raise ValueError(f"{self.type_label} '{self.name}': a cell with saturation_polarization > 0 has "
                                     'different mu_dc_xx / mu_dc_yy / mu_dc_zz (the saturating curve is isotropic: '
                                     'give one mu_dc)')
            else:
                saturating = None

        def remanent():
            mask = None
            for name in REMANENCE_3D_ARRAYS:
                if name in names:
                    nonzero = getattr(materials, name)[window] != 0
                    mask = nonzero if mask is None else mask | nonzero
            return mask

        previous = None if self._nonlinear_cells is None else (self._nonlinear_cells, self._nonlinear_flat)
        self._nonlinear_cells = None   # until the checks pass
        cells, flat, reset, compact_masks = nonlinear_set(
            xp, saturating, [mask for mask, _ in self._bh_curves], remanent, f"{self.type_label} '{self.name}'",
            'cell', previous)
        if reset:
            self._log_permeability_state = None   # restart from every curve's H = 0 limit (none: the linear mu_dc)
        self._nonlinear_cells, self._nonlinear_flat = cells, flat
        if cells is None:
            return
        if saturating is not None:   # compact J_s and curve masks on the saturating cells (C order)
            self._saturation = saturation.reshape(-1)[flat]
        self._compact_curves = [(mask, curve) for mask, (_, curve) in zip(compact_masks, self._bh_curves)]
        self._magnetization_scale = None
        if self._compact_curves and MAGNETIZATION_SCALE_ARRAY in names:   # the Curie law (curie.py)
            self._magnetization_scale = materials.magnetization_scale[window].astype(np.float64).reshape(-1)[flat]
        fields = self.fields
        if not fields.has_effective_permeability:
            fields.allocate_effective_permeability()
            self._permeability_pml_copies = edge_extension_views_3d(fields.mu_eff, window)

    def _solve_saturated(self):
        """Fixed point on ln mu_r of the saturating cells (saturation.run_saturation_loop, Anderson-mixed or damped
        Picard): each iteration assembles with c = exp(state) there (the first one fully), solves warm-started at the
        previous u and proposes ln of the curves' secant mu_r at the centre |H| = |B| / (mu0 mu_r), H-based for both
        curves (|B| from the face fluxes, decision 7). The first state is every curve's H = 0 limit."""
        xp = self.xp
        if self._log_permeability_state is None:
            self._read_permeability()
            self._log_permeability_state = self._saturated_log_permeability(
                xp.zeros(self._nonlinear_flat.size, dtype=np.float64))

        def propose(log_permeability, full):   # the state itself, read by _assemble through the attribute
            self._assemble(full=full)
            self._solve_once(fields=False)
            field_magnitude = self._saturating_flux_magnitude() / (MU0 * xp.exp(log_permeability))
            return self._saturated_log_permeability(field_magnitude)

        linear_solver = self.system.linear_solver
        run_saturation_loop(self, self._log_permeability_state, propose,
                            kept=linear_solver if isinstance(linear_solver, KeptPreconditionerSolver) else None,
                            stall=self.system.dtype == np.float32)

    def _saturating_flux_magnitude(self):
        """float64 centre |B| (k,) of the saturating cells from the latest solve: operator flux plus the drive face
        terms, as _update_fields computes B there (one window component at a time, compacted at once)."""
        flat = self._nonlinear_flat
        free = ~self.system.fixed_user
        magnitude_squared = 0.0
        for axis in range(3):
            component = self._flux_density_component(axis, free).ravel()[flat].astype(np.float64)
            magnitude_squared = magnitude_squared + component * component
        return self.xp.sqrt(magnitude_squared)

    def _flux_density_component(self, axis, free):
        """Window B along axis [T] = (operator face flow + drive face term) over the face areas, averaged to the
        centres (held cells 0): the one B of _update_fields and _saturating_flux_magnitude (never T - grad u)."""
        return axis_centre_flux_3d(self._total_face_flow(axis), axis, self.system.geometry_3d, free)

    def _saturated_log_permeability(self, field_magnitude):
        """ln of the secant mu_r (float64 (k,)) of the curves on the saturating cells at their float64 centre |H| =
        field_magnitude (k,) (J_s curve with mu_dc_xx, isotropic there; each B-H table on its cells)."""
        xp = self.xp
        cells = xp.unravel_index(self._nonlinear_flat, self.system.window_shape)   # a window view: ravel would copy it
        permeability = self._permeability[0][cells].astype(np.float64)
        secant = (permeability if self._saturation is None
                  else saturation_permeability(field_magnitude, permeability, self._saturation, xp))
        for mask, curve in self._compact_curves:
            secant = xp.where(mask, 1.0 / (MU0 * tabulated_reluctivity(field_magnitude, curve, xp,
                                                                       self._magnetization_scale)), secant)
        return xp.log(secant)

    def _update_corner_anchor(self):
        """Hold window cell (0, 0, 0) at u = 0 when no face is a symmetry face and no cell is held (the all-Neumann
        problem is consistent, unique up to a constant); release it once a symmetry face exists. Held regions and the
        ring release it themselves before they hold."""
        dirichlet_face = any(getattr(self.bcs, face).kind != 'neumann' for face in FACES_3D)
        if self._corner_anchored:
            if dirichlet_face:
                self._release_corner_anchor()
            return
        system = self.system
        if dirichlet_face or bool(self.xp.any(system.fixed_user)):
            return
        corner = self.xp.zeros(system.window_shape, dtype=bool)
        corner[0, 0, 0] = True
        system.set_fixed(corner, self.xp.zeros((), dtype=system.dtype))
        self._corner_anchored = True

    def _release_corner_anchor(self):
        if not self._corner_anchored:
            return
        system = self.system
        system.fixed_user[0, 0, 0] = False
        system.fixed_user_values[0, 0, 0] = 0.0
        system.operator_dirty = True
        self._corner_anchored = False

    def _external_ring(self, field):
        """(values, mask) window device arrays of the held outer ring on the faces that are no model mirror plane: u =
        -B . (r - c) on each such outer cell layer at its face toward the free cells (x layers first, then y, z: a cell
        of two ringed layers touches no free cell; a cell whose other layer lies on a mirror plane keeps the value of
        its ringed layer, toward its free neighbour); c = mirror_fields.reference_point (on every symmetry plane)."""
        from .mirror_fields import check_external_field, reference_point
        mirrors = dict(self.mirror_faces)
        check_external_field(mirrors, field, 'scalar_3d', f"{self.type_label} '{self.name}'")
        centre = reference_point(mirrors, tuple((0.0, faces[-1]) for faces in self._faces), (0.0, 0.0, 0.0))
        xp = self.xp
        system = self.system
        values = xp.zeros(system.window_shape, dtype=system.dtype)
        mask = xp.zeros(system.window_shape, dtype=bool)
        for axis in range(3):
            for edge, face_index in ((0, 1), (-1, -2)):   # the layer's face shared with the free neighbour layer
                if f"{'xyz'[axis]}_{'lo' if edge == 0 else 'hi'}" in mirrors:
                    continue
                coordinates = list(self._centres)
                coordinates[axis] = self._faces[axis][[face_index]]
                grids = np.meshgrid(*coordinates, indexing='ij')
                layer = np.take(-(field[0] * (grids[0] - centre[0]) + field[1] * (grids[1] - centre[1])
                                  + field[2] * (grids[2] - centre[2])), 0, axis=axis)
                index = [slice(None)] * 3
                index[axis] = edge
                values[tuple(index)] = xp.asarray(layer, dtype=system.dtype)
                mask[tuple(index)] = True
        return values, mask

    def _solve_once(self, fields=True):
        """One linear solve on the assembled operator: rhs (coil and remanence face drives), CG, fields (fields=False:
        the saturation loop's iterations, which read only _saturating_flux_magnitude)."""
        system = self.system
        system.build_rhs(self._zero_source, self._zero_source)
        self._add_drive_rhs()
        system.solve()
        self._assembled_unsolved = False
        if fields:
            self._update_fields()

    def _add_drive_rhs(self):
        """Add the face drive's divergence to the rhs built by build_rhs (free rows) and to rhs_full; no-op without a
        coil or remanence array."""
        if self._drive_stale:
            self._face_drives = self._drive_terms()
            self._drive_rhs = None if self._face_drives is None else face_drive_divergence_3d(self._face_drives)
            self._drive_stale = False
        if self._drive_rhs is None:
            return
        system = self.system
        system.rhs2d += system.free * self._drive_rhs
        system.rhs_full += self._drive_rhs

    def _drive_terms(self):
        """face_drive_terms_3d of w = B_r / mu_dc (the assembled c) + mu0 I T per coil along its axis; None without a
        coil or an allocated remanence array."""
        materials = self.domain.materials
        names = materials.property_names()
        if not self.coils and not any(name in names for name in REMANENCE_3D_ARRAYS):
            return None
        system = self.system
        coefficients = (system.assembled_c_xx, system.assembled_c_yy, system.assembled_c_zz)
        drives = [getattr(materials, name)[system.window] / coefficient if name in names else None
                  for name, coefficient in zip(REMANENCE_3D_ARRAYS, coefficients)]
        for coil in self.coils:
            coil_drive = self.xp.asarray(coil.per_ampere) * (MU0 * coil.current)   # the host T, uploaded
            axis = coil.axis_index
            drives[axis] = coil_drive if drives[axis] is None else drives[axis] + coil_drive
        zero = self.xp.zeros((), dtype=system.dtype)
        return face_drive_terms_3d(tuple(zero if drive is None else drive for drive in drives),
                                   system.face_conductances, system.face_terms, system.geometry_3d, ~system.fixed_user)

    def _total_face_flow(self, axis):
        """Face flows [T m^2] = B_n A toward +axis of the last solve (one face array): operator flows plus the drive
        terms; raises after an assembly without its solve (the flows would mix the new operator with the old u)."""
        if self._assembled_unsolved:
            raise RuntimeError(f"{self.type_label} '{self.name}': the operator was re-assembled since the last solve "
                               '(step first)')
        system = self.system
        flow = axis_face_flow_3d(system.unknown2d, system.face_conductances[axis], system.face_terms, axis)
        if self._face_drives is not None:
            flow += self._face_drives[axis]
        return flow

    def _flow_totals(self):
        """(sum of flow^2 / conductance over the faces touching a free cell, {coil: sum over the faces normal to its axis
        of B_n A times the integral of T / I across the face}) of the last solve, axis by axis (one axis' flows and one
        uploaded T at a time): field_energy and coil_results read the same face flows."""
        system = self.system
        xp = self.xp
        free = ~system.fixed_user
        energy = 0.0
        linkages = {}
        for axis in range(3):
            flow = self._total_face_flow(axis)
            energy += axis_face_flow_energy_3d(flow, axis, system.face_conductances[axis], system.face_terms, free)
            for coil in self.coils:
                if coil.axis_index == axis:
                    integral = face_drive_integrals_3d(xp.asarray(coil.per_ampere), axis, system.geometry_3d, free)
                    linkages[coil] = float(xp.sum(flow * integral, dtype=xp.float64))
                    del integral
            del flow
        return energy, linkages

    def _write_current_density(self):
        """J = curl T [A/m^2] of every coil (T along axis a: J_i = eps_ija dT/dx_j, the transverse centre gradients),
        written to the window and edge-extended; allocates J with the first coil."""
        fields = self.fields
        system = self.system
        window = system.window
        if not fields.has_current_density:
            fields.allocate_current_density()
            self._current_pml_copies = [pair for field_name in MAGNETIC_3D_CURRENT_NAMES
                                        for pair in edge_extension_views_3d(getattr(fields, field_name), window)]
        density = [0.0, 0.0, 0.0]
        for coil in self.coils:
            potential = self.xp.asarray(coil.per_ampere) * coil.current   # T [A/m] (the host T, uploaded)
            axis = coil.axis_index
            for gradient_axis in range(3):
                if gradient_axis == axis:
                    continue
                component = 3 - axis - gradient_axis
                sign = 1.0 if (gradient_axis - component) % 3 == 1 else -1.0   # Levi-Civita eps(component, j, axis)
                density[component] = density[component] + sign * centre_gradient_3d(potential, gradient_axis,
                                                                                    system.geometry_3d)
        for name, values in zip(MAGNETIC_3D_CURRENT_NAMES, density):
            getattr(fields, name)[window] = values
        for destination, source in self._current_pml_copies:
            self.xp.copyto(destination, source)

    def _write_potential_field(self):
        """phi_m = u / mu0 [A] on the window, edge-extended into the PML shell."""
        self.xp.copyto(self._phi_window, self.system.unknown2d / MU0)
        self._extend_into_pml()

    def _update_fields(self):
        """phi_m; B = operator face flux + drive face terms averaged to the centres (0 in held cells), H = (B - B_r) /
        (mu0 c) with the assembled c (secant mu in saturating cells), B_abs, w_mag = sum B_c^2 / (2 mu0 mu_c) (the
        energy scalar's density, as 2D), on saturating cells int_0^B H dB of their curves (the energy scalar stays the
        secant W = I Lambda / 2), mu_eff = the mean of the three c when allocated; edge-extended. Axis by axis:
        one component's face flows and centre values at a time beside the two accumulators (|B|^2, energy)."""
        system = self.system
        xp = self.xp
        window = system.window
        fields = self.fields
        self._write_potential_field()
        free = ~system.fixed_user
        names = self.domain.materials.property_names()
        coefficients = (system.assembled_c_xx, system.assembled_c_yy, system.assembled_c_zz)
        magnitude_squared = energy = None
        for axis, coefficient, remanence_name in zip(range(3), coefficients, REMANENCE_3D_ARRAYS):
            flux_density = self._flux_density_component(axis, free)
            scale = MU0 * coefficient
            if remanence_name in names:
                field_strength = flux_density - xp.where(free, getattr(self.domain.materials, remanence_name)[window],
                                                         0.0)
                field_strength /= scale
            else:
                field_strength = flux_density / scale
            getattr(fields, f'B_{_AXES[axis]}')[window] = flux_density
            getattr(fields, f'H_{_AXES[axis]}')[window] = field_strength
            del field_strength
            square = flux_density * flux_density
            del flux_density
            if magnitude_squared is None:
                magnitude_squared, energy = square, square / scale
            else:
                magnitude_squared += square
                square /= scale
                energy += square   # B^2 / (mu0 mu): as 2D and the energy
            del square, scale
        fields.B_abs[window] = xp.sqrt(magnitude_squared)
        energy *= 0.5
        if (self._nonlinear_cells is not None and self._log_permeability_state is not None
                and self._permeability is not None):   # int_0^B H dB of the curves on the saturating cells
            cells = xp.unravel_index(self._nonlinear_flat, self.system.window_shape)
            permeability = self._permeability[0][cells].astype(np.float64)   # (J_s cells: isotropic mu_dc)
            energy[cells] = curve_energy_density(xp.sqrt(magnitude_squared[cells].astype(np.float64)), (permeability,),
                                                 self._saturation, self._compact_curves, self._magnetization_scale, xp)
        del magnitude_squared
        fields.w_mag[window] = energy
        del energy
        for destination, source in self._derived_pml_copies:
            xp.copyto(destination, source)
        if fields.has_effective_permeability:
            fields.mu_eff[window] = sum(coefficients) / 3.0
            for destination, source in self._permeability_pml_copies:
                xp.copyto(destination, source)
