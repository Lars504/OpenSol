"""2D magnetostatics on the DiffusionSystem: planar A_z, or axisymmetric flux function psi = r A_phi on the PLANAR
operator with c = nu / r_c; stranded coils, held regions, a uniform external field (held outer ring) and remanence as
face sources. Per unit z length (planar) or whole rings (axisymmetric)."""
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FACES, MU0
from ...core.damped_iteration import DampedIteration, DampingSettings
from ...core.fv_diffusion import (BCSide, DiffusionPhysicsBase, DiffusionSystem, FieldSnapshots, ScalarBoundaryConfig,
                                  edge_extension_views)
from ...core.model_check import model_check_of
from ...core.solver_base import quasi_static_step
from .fields import MagneticFields2D
from .kept_preconditioner import KeptPreconditionerSolver, kept_preconditioner_solver
from .materials import (MAGNETIC_SCHEMA, MAGNETIZATION_SCALE_ARRAY, PERMEABILITY_ARRAYS, REMANENCE_ARRAYS,
                        SATURATION_ARRAY, check_vacuum_layer)
from .mirror_totals import MirrorTotals, tensor_touched_faces
from .renderer import MagneticRenderer
from .saturation import (ANDERSON_DEPTH, TENSOR_NONLINEAR_METHODS, bh_curve, curve_energy_density, nonlinear_set,
                         run_saturation_loop, saturation_reluctivity, tabulated_reluctivity)

_ANCHOR_TEXT = 'magnetic insulation face, held potential or external-field ring'
REMEDY_TEXT = 'Keep magnetic insulation (the default) on at least one face, or add an external field.'
_DERIVED_FIELDS = ('B_x', 'B_y', 'B_abs', 'H_x', 'H_y', 'w_mag')


@dataclass(frozen=True, eq=False)
class CoilRegion:
    """Runtime object of a stranded coil: window cells, turns, build current [A] (> 0 along +z / +phi; the live one is
    the solver's, set_coil_current), cross-section area [m^2] (the r-z area when axisymmetric) and mirror_factor (2 per
    model mirror plane it reaches: its image joins it in series)."""
    name: str
    mask_window: object     # bool window mask of the run backend
    turns: int
    current: float
    area: float
    mirror_factor: float = 1.0


def face_drive_terms(system, drive_x, drive_y):
    """Face terms [c u] (toward +x (nx+1, ny), toward +y (nx, ny+1)) of a cell-centred drive [u / m] whose physical
    flux is -c (grad u - drive): flux * face length = conductance * (u_lower - u_upper) + term, the drive integrated
    over each half cell as drive x its half length (the system's half-cell ratios: psi form drive r_c B_r, exact
    int r B_r dr). Held half cells carry none, outer faces only through their face-term conductance (Neumann: none)."""
    xp = system.xp
    free = ~system.fixed_user
    dtype = system.dtype
    half_lengths = system.face_geometry.half_length

    def half_integrals(drive, axis, widths):
        """(toward the lower face, toward the upper face) drive x half length (one array without half ratios)."""
        if half_lengths[axis] is None:
            half = xp.where(free, 0.5 * drive * widths, 0.0).astype(dtype, copy=False)
            return half, half
        return tuple(xp.where(free, 0.5 * drive * length, 0.0).astype(dtype, copy=False)
                     for length in half_lengths[axis])

    lower_x, upper_x = half_integrals(drive_x, 0, system.dx_window_device[:, None])
    lower_y, upper_y = half_integrals(drive_y, 1, system.dy_window_device[None, :])
    conductance_x, conductance_y = system.face_conductances
    nx, ny = system.window_shape
    face_drive_x = xp.zeros((nx + 1, ny), dtype=dtype)   # toward +x, per face [c u]
    face_drive_x[1:-1, :] = conductance_x * (upper_x[:-1, :] + lower_x[1:, :])
    face_drive_y = xp.zeros((nx, ny + 1), dtype=dtype)
    face_drive_y[:, 1:-1] = conductance_y * (upper_y[:, :-1] + lower_y[:, 1:])
    for face, (cells, conductance, _) in system.face_terms.items():
        if face == 'x_lo':
            face_drive_x[0, :] = conductance * lower_x[cells]
        elif face == 'x_hi':
            face_drive_x[-1, :] = conductance * upper_x[cells]
        elif face == 'y_lo':
            face_drive_y[:, 0] = conductance * lower_y[cells]
        else:
            face_drive_y[:, -1] = conductance * upper_y[cells]
    return face_drive_x, face_drive_y


def face_divergence_source(face_drive_x, face_drive_y):
    """Window rhs [c u] of face_drive_terms: minus their net outflow per cell."""
    return -(face_drive_x[1:, :] - face_drive_x[:-1, :]) - (face_drive_y[:, 1:] - face_drive_y[:, :-1])


class MagneticPhysics(MirrorTotals, FieldSnapshots, DiffusionPhysicsBase):
    """2D magnetostatics -curl(nu curl A) = J on the physical window (c_xx = nu_yy / r, c_yy = nu_xx / r; r = 1
    planar): one DiffusionSystem solve per change; A, B, H and w_mag edge-extended into the PML ring; energy and coil
    results of the model unfolded over its mirror planes (set_mirror_faces)."""

    name = 'magnetic'
    type_label = 'magnetostatics'           # message prefix (MagneticACPhysics: magnetic_fields_ac)
    _base_material_schema = MAGNETIC_SCHEMA
    _solution_fields = ('A', *_DERIVED_FIELDS, 'J_coupled', 'J_applied')   # fields attributes the renderer reads
    _rendered_materials = ('mu_dc_xx', 'mu_dc_yy')                          # MaterialGrid arrays it reads
    _probe_field = 'A'
    _probe_label = 'vector potential probe'
    coordinate_grids = ('cartesian',)       # B, H, coils and face sources read Cartesian cell widths
    _infinite = None                # fem.infinite_elements.TensorInfiniteLayer of set_infinite_elements (planar only)
    _external_field_set = False     # set_external_field ran (no infinite-element layer beside it on rectangular cells)
    _external_ring_held = None      # (flux (B_x, B_y), host bool window mask of the cells it holds) of that call

    def __init__(self, domain, axisymmetric: bool = False, tol: float = 1e-8, max_iter: int = 5000,
                 compute_residual: bool = False, precision: str = 'float64', nonlinear_tolerance: float = 1e-6,
                 nonlinear_max_iterations: int = 100, nonlinear_relaxation: float = 0.5,
                 nonlinear_method: str = 'auto', linear_solver=None):
        if domain.dimensions != 2:
            raise ValueError(f'{self.type_label} needs a 2D domain (a 3D vector potential needs edge elements)')
        self._axisymmetric = bool(axisymmetric)
        self.material_schema = dict(self._base_material_schema)
        # planar operator in both geometries: the ring-weighted one would cancel the 1 / r of c; linear_solver (the
        # build's pcg) replaces precision / tol / max_iter; a multigrid / direct one keeps its build across the
        # saturation loop (kept_preconditioner)
        system = DiffusionSystem(
            domain, precision, tol, max_iter, label=lambda: f"{self.type_label} '{self.name}'",
            unknown_name='vector potential', anchor_text=_ANCHOR_TEXT, remedy_text=REMEDY_TEXT,
            compute_residual=compute_residual, axisymmetric=False,
            linear_solver=kept_preconditioner_solver(linear_solver))
        insulation = ScalarBoundaryConfig(**{face: BCSide('dirichlet', value=0.0) for face in FACES})
        if self._axisymmetric:
            # Axis rule: the x_lo half cell's series resistance int r / nu dr puts c at r_c / 2, doubling the planar
            # Dirichlet half-cell conductance (psi = 0 on the axis)
            insulation.x_lo = BCSide('dirichlet', value=0.0, conductance_factor=2.0)
        self._init_diffusion(domain, insulation, system)
        self.coils = []
        self._coil_currents = {}        # CoilRegion -> live current [A] (set_coil_current: a reused sweep build)
        self._source_dirty = True
        self._remanence_stale = True
        self._remanence_rhs = None
        self._remanence_drives = None   # face_drive_terms of the remanence (None: no remanence arrays)
        # B-H saturation (stage 4): fixed point on ln of the secant reluctivities (nu_xx, nu_yy) of the window, float64
        # (2, wx, wy), Anderson-mixed or damped Picard
        nonlinear_method = 'anderson' if nonlinear_method == 'auto' else nonlinear_method
        if nonlinear_method not in TENSOR_NONLINEAR_METHODS:
            raise ValueError(f"{self.type_label}: nonlinear_method on a tensor mesh must be 'auto' or one of "
                             f"{TENSOR_NONLINEAR_METHODS}, got {nonlinear_method!r} (newton runs on triangle meshes)")
        self.runtime_warnings = []      # append-only (unconverged saturation loops); the studies log new ones
        self.picard = DampedIteration(
            DampingSettings(nonlinear_tolerance, nonlinear_max_iterations, nonlinear_relaxation,
                            anderson_depth=ANDERSON_DEPTH if nonlinear_method == 'anderson' else 0),
            label=lambda: f"{self.type_label} '{self.name}' saturation", physics=lambda: self.name,
            task='finding the permeability that matches the field (iron saturating along its B-H curve)',
            quantity='largest change of ln(permeability) between iterations')
        # ln nu loop state (2, k) on the saturating cells only (warm start of the next loop); None = linear nu
        self._log_reluctivity_state = None
        self._saturation = None         # float64 J_s [T] of the saturating cells (k,), None = no J_s > 0
        self._bh_curves = []            # (window bool mask, cupy saturation.BHCurve) per add_bh_curve, later wins
        self._magnetization_scale = None   # float64 (k,) Curie-law table scale of the saturating cells (None: 1)
        self._nonlinear = False         # J_s > 0 or a B-H table somewhere: the saturation loop runs
        self._nonlinear_cells = None    # window bool mask of the last refresh's saturating cells
        self._nonlinear_flat = None     # their flat window indices (k,): the compact loop state's cells
        self._saturation_stale = True
        # while the saturation loop runs (_coefficients): the checked window views of mu_dc_xx / _yy (the float32
        # material arrays, no copy) and the solve-dtype nu_xx / nu_yy (2, k) the last assembly put on the saturating
        # cells (the state moves on after the last solve: fields and |B| read these); every other nu is rebuilt from mu
        self._permeability = self._assembled_reluctivity = None
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------

    @property
    def axisymmetric(self) -> bool:
        """True in (r, z) geometry (x = r from the window's x_lo edge); the system itself stays planar."""
        return self._axisymmetric

    def prepare(self, domain) -> None:
        """Register the permeability arrays, prepare the window system and allocate the fields; assembly is deferred."""
        self.domain = domain
        self.xp = domain.xp   # numpy (cpu backend) or cupy
        domain.materials.add_properties(self.material_schema)
        system = self.system
        system.prepare(domain)
        if isinstance(system.linear_solver, KeptPreconditionerSolver):
            system.linear_solver.bind_window(system.window_shape)

        nx, ny = domain.grid.nx, domain.grid.ny
        if self.fields is None or (self.fields.nx, self.fields.ny) != (nx, ny):
            self.fields = MagneticFields2D(nx, ny, xp=self.xp)
        window = system.window
        if min(system.window_shape) < 3:
            raise ValueError(f"magnetostatics '{self.name}' needs at least 3 x 3 window cells, got "
                             f"{system.window_shape}")
        self._A_window = self.fields.A[window]
        self._source_window = self.fields.J_coupled[window]
        self._applied_source_window = self.fields.J_applied[window]
        x_range, y_range = self._bind_window(self.fields.A)
        self._derived_pml_copies = [
            pair for field_name in _DERIVED_FIELDS
            for pair in edge_extension_views(getattr(self.fields, field_name), x_range, y_range)]
        self._bind_geometry()
        self._source_dirty = True
        self._remanence_stale = True
        self._log_reluctivity_state = None
        self._nonlinear_cells = None
        self._permeability = self._assembled_reluctivity = None   # views / values of the previous domain's window
        self._saturation_stale = True

    def _bind_geometry(self):
        """Window cell edges / centres from the window's x_lo / y_lo edge (host float64; x = r when axisymmetric),
        r_c as a solve-dtype (wx, 1) device column (1 planar), the zero cross term and (axisymmetric) the exact psi-form
        half cells along r: system half-cell ratios 1 -+ dr / (4 r_c), the ring integrals int r / nu dr = (dr / 2)(r_c
        -+ dr / 4) / nu of each half (the axis half keeps ratio 1: its r_c / 2 is the x_lo conductance_factor 2), and
        their host lengths _half_x (ac_operator), None planar."""
        system = self.system
        self._x_faces = np.concatenate(([0.0], np.cumsum(system.dx_window)))
        self._y_faces = np.concatenate(([0.0], np.cumsum(system.dy_window)))
        self._x_centres = 0.5 * (self._x_faces[:-1] + self._x_faces[1:])
        self._y_centres = 0.5 * (self._y_faces[:-1] + self._y_faces[1:])
        radius = self._x_centres if self._axisymmetric else np.ones_like(self._x_centres)
        self._radius_window = self.xp.asarray(radius, dtype=system.dtype)[:, None]
        self._zero_cross_term = self.xp.zeros((), dtype=system.dtype)
        self._half_x = None
        if self._axisymmetric:
            widths = system.dx_window
            quarter = 0.25 * widths / self._x_centres
            lower, upper = 1.0 - quarter, 1.0 + quarter
            lower[0] = 1.0   # the axis half cell: conductance_factor 2 of the x_lo BCSide (exact: ratio 1 / 2)
            system.set_half_cell_ratios(0, lower, upper)
            self._half_x = (widths * lower, widths * upper)
        if self._infinite is not None:   # system.prepare dropped the stretch
            self._infinite.bind(system)

    def finalize(self) -> None:
        """Assemble once (fails early on non-positive permeability or a floating region)."""
        self._assemble()

    def materials_changed(self, names) -> None:
        names = set(names)
        if PERMEABILITY_ARRAYS & names:
            self.system.operator_dirty = True
        if names.intersection(REMANENCE_ARRAYS):
            self._remanence_stale = True
            self._source_dirty = True
        if SATURATION_ARRAY in names or MAGNETIZATION_SCALE_ARRAY in names:
            self._saturation_stale = True
            self.system.operator_dirty = True

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Re-solve only when the operator or a source changed (always at the first call; a saturation loop when a
        material sets saturation_polarization or a B-H curve); probes sample after a re-solve and at every dt = inf
        call, never on unchanged time steps. With an infinite-element layer its contents are checked first."""
        system = self.system
        if self._infinite is not None and (system.operator_dirty or self._source_dirty or system.n_solves == 0):
            self._check_infinite_layer()
        quasi_static_step(t, dt, system.operator_dirty or self._source_dirty or system.n_solves == 0, self._re_solve,
                          self._record_probes)

    def _re_solve(self):
        """The saturation loop when a material saturates, else assembly (when dirty) and one linear solve."""
        if self._saturation_stale:
            self._refresh_saturation()
        if self._nonlinear:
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
        materials = self.domain.materials
        state = {name: getattr(fields, name) for name in ('A', *_DERIVED_FIELDS, 'J_coupled', 'J_applied')}
        for array_name in self.material_schema:
            state[array_name] = getattr(materials, array_name)
        return state

    def inject_source(self, name: str, array) -> None:
        if name != 'current_density':
            raise ValueError(f"magnetostatics '{self.name}' accepts source 'current_density'; got '{name}'")
        self.xp.copyto(self.fields.J_coupled, self.xp.asarray(array, dtype=DTYPE))
        self._source_dirty = True

    def renderer(self):
        return MagneticRenderer(self)

    def reset_records(self) -> None:
        """RerunSolver (reused sweep build): clear the probe series; the next run re-solves when a source changed (the
        saturation loop starts from the last value's state)."""
        for probe in self.probes:
            probe.clear()

    def scalars(self) -> dict:
        """energy [J/m planar, J axisymmetric], per coil <name>_flux_linkage / <name>_inductance; {} before a solve."""
        if self.system.n_solves == 0:
            return {}
        values = {'energy': self.field_energy()}
        for coil in self.coils:
            result = self.coil_results(coil)
            values[f'{coil.name}_flux_linkage'] = result['flux_linkage']
            values[f'{coil.name}_inductance'] = result['inductance']
        return values

    def work_counters(self) -> dict:
        """The saturation Picard loop's counters (nonlinear_runs / _iterations / _unconverged) and its kept-preconditioner
        solves once it ran, else {}."""
        if not self.picard.n_runs:
            return {}
        counters = self.picard.work_counters()
        if isinstance(self.system.linear_solver, KeptPreconditionerSolver):
            counters.update(self.system.linear_solver.work_counters())
        return counters

    # --- magnetics API (shared settings, add_boundary_flux, probes: DiffusionPhysicsBase) ---------------------

    def set_face_bc(self, face: str, bc: BCSide) -> None:
        """As DiffusionPhysicsBase; axisymmetric x_lo is the axis (psi = 0) and cannot be changed."""
        if self._axisymmetric and face == 'x_lo':
            raise ValueError(f"magnetostatics '{self.name}': x_lo is the symmetry axis in axisymmetric geometry "
                             '(psi = r A_phi = 0 there); its condition is fixed')
        super().set_face_bc(face, self._layer_face_bc(face, bc))

    def set_face_value(self, face: str, bc: BCSide) -> None:
        """As DiffusionPhysicsBase; a face the infinite-element layer reaches stays at A = 0 (set_face_bc)."""
        super().set_face_value(face, self._layer_face_bc(face, bc))

    def _layer_face_bc(self, face, bc):
        """bc, or A = 0 on a face the infinite-element layer reaches (only insulation / Neumann 0 accepted there)."""
        if self._infinite is None:
            return bc
        self._check_face_bc(face, bc)
        return self._infinite.checked_face_bc(face, bc, BCSide('dirichlet', value=0.0))

    def set_infinite_elements(self, mask, kind: str, center, pole_distance: float = 0.0):
        """Cartesian infinite-element layer on the masked window cells (fem.infinite_elements.TensorInfiniteLayer):
        the window minus one inner box of cells, each reached side stretched by s -> s P / (P - s) (P = pole_distance,
        0 = the side's thickness) through half-cell ratios and transverse face areas, its outer faces at A = 0 (the
        far field). center is unused (a frame has none). Planar only; one per physics, after set_mirror_faces (a
        mirror face cannot be stretched); no external field beside it (its applied-at-infinity reduction is built on
        triangles only). The layer stays source-free air (checked before each changed solve); B, H and w_mag read 0
        there, A is the stretched-coordinate value; energy and linkages include it. Returns the TensorLayerStretch."""
        label = f"{self.type_label} '{self.name}'"
        if kind != 'cartesian':
            raise ValueError(f"{label}: rectangular cells take a 'cartesian' infinite-element layer (a frame of cells "
                             f'around an inner box) only, got {kind!r}: a ring / shell layer needs a triangle mesh')
        if self._axisymmetric:
            raise NotImplementedError(f'{label}: an axisymmetric infinite-element layer on rectangular cells is not '
                                      'built (the psi form already holds the half-cell ratios along r): use a triangle '
                                      'mesh')
        if self._infinite is not None:
            raise ValueError(f'{label}: one infinite-element layer per physics (select every part of the frame in '
                             'one feature)')
        if self._external_field_set:
            raise NotImplementedError(f'{label}: an external field beside an infinite-element layer is applied at '
                                      'infinity, which is built on triangle meshes only')
        from ...fem.infinite_elements import TensorInfiniteLayer
        system = self.system
        layer = TensorInfiniteLayer(system, system.window_mask(mask, 'infinite-element layer'), pole_distance, label)
        mirrored = sorted(set(layer.faces) & set(self.mirror_faces))
        if mirrored:
            raise ValueError(f"{label}: the infinite-element layer reaches {', '.join(mirrored)}, a model mirror plane "
                             '(it cannot be stretched): leave the mirror sides out of the layer')
        for face in layer.faces:
            setattr(self.bcs, face, layer.checked_face_bc(face, getattr(self.bcs, face),
                                                          BCSide('dirichlet', value=0.0)))
        layer.bind(system)
        self._infinite = layer
        self._remanence_stale = True
        return layer.stretch

    def _check_infinite_layer(self):
        """ValueError when the infinite-element layer holds anything but source-free linear air: mu_dc off 1
        (check_vacuum_layer: a warning up to NEAR_VACUUM, beyond it overridable), remanence, saturation_polarization,
        a B-H curve, a current (applied or coupled) or a held cell (one host read)."""
        layer = self._infinite.mask
        xp = self.xp
        materials = self.domain.materials
        names = materials.property_names()
        window = self.system.window
        deviation = xp.maximum(xp.abs(materials.mu_dc_xx[window] - 1), xp.abs(materials.mu_dc_yy[window] - 1))
        checks = {'a current (coil, current source or coupled current)':
                      (self._applied_source_window != 0) | (self._source_window != 0),
                  'a held potential (fixed_potential)': self.system.fixed_user}
        for name in REMANENCE_ARRAYS:
            if name in names:
                checks[name] = getattr(materials, name)[window] != 0
        if SATURATION_ARRAY in names:
            checks['saturation_polarization'] = materials.saturation_polarization[window] > 0
        for index, (mask, _) in enumerate(self._bh_curves):
            checks[f'B-H curve {index + 1}'] = mask
        found = to_host(xp.stack([xp.max(xp.where(layer, deviation, 0))]
                                 + [xp.any(layer & value).astype(deviation.dtype) for value in checks.values()]))
        check_vacuum_layer(1.0 + float(found[0]), f"{self.type_label} '{self.name}'", model_check_of(self.domain))
        bad = [name for name, hit in zip(checks, found[1:]) if hit]
        if bad:
            raise ValueError(f"{self.type_label} '{self.name}': the infinite-element layer must be source-free linear "
                             f"air, but it holds {', '.join(bad)}: keep materials, coils and held regions inside the "
                             'modelled region')

    def add_fixed_potential(self, mask, value) -> None:
        """Hold the unknown (planar A_z [T m], axisymmetric psi = r A_phi [T m^2]; scalar or full-grid array) on the
        window cells under mask."""
        system = self.system
        mask_window = system.window_mask(mask, 'fixed potential')
        system.set_fixed(mask_window, system.window_values(value, 'fixed potential', system.dtype))

    def add_source(self, mask, density) -> None:
        """Add a current density J_z / J_phi [A/m^2] (scalar or full-grid array) to J_applied on the masked cells."""
        mask_window = self.system.window_mask(mask, 'current source')
        density_window = self.system.window_values(density, 'current source density', DTYPE)
        self._applied_source_window += self.xp.where(mask_window, density_window, DTYPE(0.0))
        self._source_dirty = True

    def add_coil(self, name: str, mask, turns: int, current: float) -> CoilRegion:
        """Stranded coil: J = turns * current / area on the masked window cells (area = their r-z / x-y area)."""
        if int(turns) < 1:
            raise ValueError(f"coil '{name}': turns must be >= 1, got {turns}")
        system = self.system
        mask_window = system.window_mask(mask, f"coil '{name}'").copy()
        xp = self.xp
        area = float(xp.sum(xp.where(mask_window, system.cell_area, 0.0)))
        if not area > 0.0:
            raise ValueError(f"coil '{name}' selects no window cell")
        coil = CoilRegion(name, mask_window, int(turns), float(current), area,
                          self._coil_mirror_factor(name, tensor_touched_faces(to_host(mask_window))))
        self._applied_source_window += xp.where(mask_window, DTYPE(coil.turns * coil.current / area), DTYPE(0.0))
        self._source_dirty = True
        self.coils.append(coil)
        self._coil_currents[coil] = coil.current
        return coil

    def set_coil_current(self, coil: CoilRegion, current: float) -> None:
        """Change a coil's current [A] (J_applied by the difference; coil_results reports the new one)."""
        change = float(current) - self._coil_currents[coil]
        if change == 0.0:
            return
        self._applied_source_window += self.xp.where(coil.mask_window, DTYPE(coil.turns * change / coil.area),
                                                     DTYPE(0.0))
        self._coil_currents[coil] = float(current)
        self._source_dirty = True

    def add_bh_curve(self, mask, rows) -> bool:
        """Tabulated anhysteretic B-H curve [(H [A/m], B [T]), ...] (saturation.bh_curve rules) on the window cells
        under the full-grid bool mask: nu_xx = nu_yy = H(|B|) / |B| there, mu_dc ignored; a later curve wins shared
        cells. False (nothing added) when the mask covers no window cell."""
        curve = bh_curve(rows, self.xp)
        mask_window = self.system.window_mask(mask, 'B-H curve').copy()
        if not bool(self.xp.any(mask_window)):
            return False
        self._bh_curves.append((mask_window, curve))
        self._log_reluctivity_state = None   # the next loop starts from every curve's B = 0 limit
        self._saturation_stale = True
        self.system.operator_dirty = True
        return True

    def set_external_field(self, B_x: float, B_y: float) -> None:
        """Uniform external flux density [T] by holding the outermost window cells of every face that is no model mirror
        plane at the external potential evaluated at their faces toward the free cells (axisymmetric: B_y = B_z only,
        x_lo is the axis); a mirror plane keeps its own face condition, the potential's reference point lies on every
        odd plane (mirror_fields). After set_mirror_faces; ValueError when the field does not fit a mirror plane."""
        if self._infinite is not None:
            raise NotImplementedError(f"{self.type_label} '{self.name}': an external field beside an infinite-element "
                                      'layer is applied at infinity, which is built on triangle meshes only')
        values, mask = self._external_ring(float(B_x), float(B_y))
        self._external_field_set = True
        self._external_ring_held = ((float(B_x), float(B_y)), mask)
        system = self.system
        system.set_fixed(self.xp.asarray(mask), self.xp.asarray(values, dtype=system.dtype))

    def coil_results(self, coil: CoilRegion) -> dict:
        """current, turns (the drawn cross-section's), flux_linkage [Wb/m planar, Wb axisymmetric] = mirror_factor x
        turns / area * integral of A (2 pi psi) over the coil (its images on the mirror planes it reaches join it in
        series), inductance = flux_linkage / current [H/m, H] (nan at zero current), mirror_factor."""
        system = self.system
        if system.n_solves == 0:
            raise RuntimeError(f"magnetostatics '{self.name}': coil '{coil.name}' needs a solve first")
        weight = 2.0 * math.pi if self._axisymmetric else 1.0
        integral = float(self.xp.sum(self.xp.where(coil.mask_window, system.unknown2d * system.cell_area, 0.0)))
        linkage = coil.mirror_factor * coil.turns * weight * integral / coil.area
        current = self._coil_currents.get(coil, coil.current)
        inductance = linkage / current if current != 0.0 else float('nan')
        return {'current': current, 'turns': coil.turns, 'flux_linkage': linkage, 'inductance': inductance,
                'mirror_factor': coil.mirror_factor}

    def field_energy(self) -> float:
        """Energy (1/2) u^T K u of the free cells [J/m planar, J axisymmetric (x 2 pi)] times window_mirror_factor (the
        images on the model mirror planes): every face touching a free cell (held-free faces: the free half cell) and
        outer faces of free cells (the axis face with its factor 2); with remanence the energy of B alone (not the
        magnet co-energy)."""
        system = self.system
        xp = self.xp
        unknown = system.unknown2d
        free = ~system.fixed_user
        conductance_x, conductance_y = system.face_conductances
        total = (xp.sum(xp.where(free[:-1, :] | free[1:, :],
                                 conductance_x * (unknown[:-1, :] - unknown[1:, :]) ** 2, 0.0))
                 + xp.sum(xp.where(free[:, :-1] | free[:, 1:],
                                   conductance_y * (unknown[:, :-1] - unknown[:, 1:]) ** 2, 0.0)))
        for cells, conductance, rhs in system.face_terms.values():
            conducting = (conductance > 0) & free[cells]
            total += xp.sum(xp.where(conducting, (conductance * unknown[cells] - rhs) ** 2
                                     / xp.where(conducting, conductance, 1.0), 0.0))
        return 0.5 * (2.0 * math.pi if self._axisymmetric else 1.0) * self.window_mirror_factor * float(total)

    def rebuild_operator(self) -> None:
        """Re-assemble the operator, held-cell elimination, anchor check and Jacobi preconditioner."""
        self._assemble()

    def warm_start_fields(self) -> dict:
        """Host copies of the window unknown (A_z or psi) and coupled source, to seed a build on the same mesh."""
        return {'unknown': np.array(to_host(self.system.unknown2d)), 'source': np.array(to_host(self._source_window))}

    def seed_warm_start(self, fields) -> tuple:
        """Write warm_start_fields() of another build (unknown on free cells, A, source); returns the slots seeded
        (B, H and w_mag wait for the next solve)."""
        self.system.seed_unknown(fields['unknown'])
        self._write_potential_field()
        self.xp.copyto(self._source_window, self.xp.asarray(fields['source'], dtype=DTYPE))
        self._source_dirty = True
        return ('A', 'J_coupled')

    # --- snapshot solutions (FieldSnapshots; MagneticACPhysics too): the full-grid fields the renderer reads
    # (_solution_fields), materials: _rendered_materials ---
    def _solution_arrays(self) -> dict:
        return {name: getattr(self.fields, name) for name in self._solution_fields}

    def _material_arrays(self) -> dict:
        materials = self.domain.materials
        return {name: getattr(materials, name) for name in self._rendered_materials}

    # --- internals ------------------------------------------------------------

    def _coefficients(self, read_permeability=True):
        """(c_xx, c_yy) = (nu_yy / r, nu_xx / r) window arrays in the solve dtype; nu = exp of the saturation loop state
        when set, else 1 / (mu0 mu_dc). While the saturation loop runs it keeps the mu_dc_xx / _yy window views (read
        and checked unless read_permeability is False) and the assembled nu of the saturating cells (fields, |B|); a
        linear model keeps neither. No window copy is kept: nu is rebuilt per assembly / field update (_reluctivities),
        the kept compact nu is exactly what the operator holds."""
        if read_permeability:
            self._read_permeability()
        elif self._permeability is None:
            raise RuntimeError(f"magnetostatics '{self.name}': no kept mu_dc views (a full assembly reads them)")
        self._assembled_reluctivity = (None if self._log_reluctivity_state is None else   # the compact loop state
                                       self.xp.exp(self._log_reluctivity_state).astype(self.system.dtype))
        nu_xx, nu_yy = self._reluctivities()
        if not self._nonlinear:   # linear: nothing kept between assemblies
            self._permeability = self._assembled_reluctivity = None
        return nu_yy / self._radius_window, nu_xx / self._radius_window

    def _read_permeability(self):
        """Keep the mu_dc_xx / _yy window views (float32 material arrays, no copy) after checking them finite and > 0
        (one sync)."""
        materials = self.domain.materials
        window = self.system.window
        mu_xx, mu_yy = materials.mu_dc_xx[window], materials.mu_dc_yy[window]
        xp = self.xp
        if bool(xp.any(~(mu_xx > 0) | ~(mu_yy > 0) | ~xp.isfinite(mu_xx) | ~xp.isfinite(mu_yy))):
            raise ValueError(f"magnetostatics '{self.name}': mu_dc_xx / mu_dc_yy must be finite and > 0 in every "
                             'window cell')
        self._permeability = (mu_xx, mu_yy)

    def _reluctivities(self):
        """(nu_xx, nu_yy) solve-dtype window arrays of the assembled operator: 1 / (mu0 mu_dc) of the loop's kept views
        (else of the materials: a linear model keeps none; checked by its assembly), the assembled nu on the
        saturating cells."""
        dtype = self.system.dtype
        if self._permeability is not None:
            mu_xx, mu_yy = self._permeability
        else:
            materials = self.domain.materials
            window = self.system.window
            mu_xx, mu_yy = materials.mu_dc_xx[window], materials.mu_dc_yy[window]
        nu_xx = 1.0 / (MU0 * mu_xx.astype(dtype))
        nu_yy = 1.0 / (MU0 * mu_yy.astype(dtype))
        if self._assembled_reluctivity is not None:
            flat = self._nonlinear_flat
            nu_xx.reshape(-1)[flat] = self._assembled_reluctivity[0]
            nu_yy.reshape(-1)[flat] = self._assembled_reluctivity[1]
        return nu_xx, nu_yy

    def _assemble(self, full=True):
        """Assemble with the current nu; full=False (later saturation iterations: only nu changed, every c > 0) reuses
        the checked mu_dc copies and skips the anchor check."""
        c_xx, c_yy = self._coefficients(read_permeability=full)
        self.system.assemble(c_xx, c_yy, self._zero_cross_term, self.bcs, 0.0, check_anchors=full)
        self._remanence_stale = True

    def _solve_once(self, fields=True):
        """One linear solve on the assembled operator: rhs (sources, coils, remanence), CG, fields (fields=False: the
        saturation loop's iterations, which read only _saturating_flux_magnitude)."""
        system = self.system
        system.build_rhs(self._source_window, self._applied_source_window)
        self._add_remanence_rhs()
        system.solve()
        if fields:
            self._update_fields()

    def _refresh_saturation(self):
        """Compact J_s of the saturating cells (None without J_s > 0) and whether the loop runs (J_s or a B-H curve:
        saturation.nonlinear_set, which refuses curve / J_s and remanence conflicts); the loop state is dropped when
        the saturating set changes or vanishes."""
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
            if not bool(xp.any(saturating)):
                saturating = None

        def remanent():
            mask = None
            for name in REMANENCE_ARRAYS:
                if name in names:
                    nonzero = getattr(materials, name)[window] != 0
                    mask = nonzero if mask is None else mask | nonzero
            return mask

        previous = None if self._nonlinear_cells is None else (self._nonlinear_cells, self._nonlinear_flat)
        cells, flat, reset, compact_masks = nonlinear_set(
            xp, saturating, [mask for mask, _ in self._bh_curves], remanent, f"magnetostatics '{self.name}'", 'cell',
            previous)
        if reset:
            self._log_reluctivity_state = None   # restart from every curve's B = 0 limit (none: the linear nu)
            self._assembled_reluctivity = None   # (of the old set's cells)
        self._nonlinear = cells is not None
        if not self._nonlinear:
            self._permeability = None   # kept only while saturating
        self._nonlinear_cells, self._nonlinear_flat = cells, flat
        if saturating is not None:
            self._saturation = saturation.reshape(-1)[flat]
        # the B-H curve cells of each table among the saturating cells (compact masks)
        self._compact_curves = [(mask, curve) for mask, (_, curve) in zip(compact_masks, self._bh_curves)]
        self._magnetization_scale = None
        if self._compact_curves and MAGNETIZATION_SCALE_ARRAY in names:   # the Curie law (curie.py)
            self._magnetization_scale = materials.magnetization_scale[window].astype(np.float64).reshape(-1)[flat]

    def _solve_saturated(self):
        """Fixed point on ln nu (saturation.run_saturation_loop, Anderson-mixed or damped Picard): each iteration
        assembles with the current nu (the first one also checks mu_dc and anchors), solves warm-started at the previous
        A and proposes ln nu of the curves (J_s: nu(|B|), tables: |H| / B(|H|)). The first state is every curve's B = 0
        limit (the linear 1 / (mu0 mu_dc) for J_s curves)."""
        if self._log_reluctivity_state is None:
            self._read_permeability()   # the B = 0 proposal reads mu_dc (no coefficient windows built here)
            zeros = self.xp.zeros(self._nonlinear_flat.size, dtype=np.float64)
            self._log_reluctivity_state = self._saturated_log_reluctivity(zeros, zeros)

        def propose(log_reluctivity, full):   # the state itself, read by _coefficients through the attribute
            self._assemble(full=full)
            self._solve_once(fields=False)
            flux_magnitude = self._saturating_flux_magnitude()
            # |H| = nu |B| in the (isotropic) table cells: B = H / nu there (no remanence), read by the tables only
            field_magnitude = (self._assembled_reluctivity[0].astype(np.float64) * flux_magnitude
                               if self._bh_curves else None)
            return self._saturated_log_reluctivity(flux_magnitude, field_magnitude)

        linear_solver = self.system.linear_solver
        run_saturation_loop(self, self._log_reluctivity_state, propose,
                            kept=linear_solver if isinstance(linear_solver, KeptPreconditionerSolver) else None,
                            stall=self.system.dtype == np.float32)

    def _saturating_flux_magnitude(self):
        """float64 cell-centre |B| (k,) of the saturating cells from the latest solve, as _update_fields computes it
        (saturating cells carry no remanence; a magnet neighbour's face terms enter their H)."""
        flat = self._nonlinear_flat
        flux_x, flux_y = self._physical_flux_at_centres()
        # |B| = hypot(H_x / nu_xx, H_y / nu_yy) with (H_x, H_y) = +-(-flux_y, flux_x): the signs drop out
        B_x = flux_y.reshape(-1)[flat] / self._assembled_reluctivity[0]
        B_y = flux_x.reshape(-1)[flat] / self._assembled_reluctivity[1]
        return self.xp.hypot(B_x, B_y).astype(np.float64)

    def _physical_flux_at_centres(self):
        """Window (flux_x, flux_y) = -c grad u plus the remanence face terms, averaged to the centres (held cells 0):
        the one flux source of _update_fields and _saturating_flux_magnitude."""
        system = self.system
        xp = self.xp
        flux_x, flux_y = system.flux_at_centres()   # -c grad u; held cells 0
        if self._remanence_drives is not None:   # flux * length = operator part + face term
            face_drive_x, face_drive_y = self._remanence_drives
            free = ~system.fixed_user
            flux_x += xp.where(free, 0.5 * (face_drive_x[:-1, :] + face_drive_x[1:, :])
                               / system.dy_window_device[None, :], 0.0)
            flux_y += xp.where(free, 0.5 * (face_drive_y[:, :-1] + face_drive_y[:, 1:])
                               / system.dx_window_device[:, None], 0.0)
        return flux_x, flux_y

    def _saturated_log_reluctivity(self, flux_magnitude, field_magnitude):
        """ln (nu_xx, nu_yy) float64 (2, k) of the curves on the saturating cells at their float64 cell-centre |B| =
        flux_magnitude (k,): the J_s curve per axis (no J_s: linear 1 / (mu0 mu_dc)), then each B-H table on both axes
        of its cells at the centre |H| = field_magnitude (H-based: the B-based proposal diverges on the table's steep
        mu0 extension)."""
        xp = self.xp
        flat = self._nonlinear_flat
        cells = xp.unravel_index(flat, self.system.window_shape)   # the kept mu_dc are window views (no flat view)
        mu_xx, mu_yy = (mu[cells].astype(np.float64) for mu in self._permeability)
        if self._saturation is not None:
            nu_xx = saturation_reluctivity(flux_magnitude, mu_xx, self._saturation, xp)
            nu_yy = saturation_reluctivity(flux_magnitude, mu_yy, self._saturation, xp)
        else:
            nu_xx, nu_yy = 1.0 / (MU0 * mu_xx), 1.0 / (MU0 * mu_yy)
        for mask, curve in self._compact_curves:
            tabulated = tabulated_reluctivity(field_magnitude, curve, xp, self._magnetization_scale)
            nu_xx = xp.where(mask, tabulated, nu_xx)
            nu_yy = xp.where(mask, tabulated, nu_yy)
        return xp.log(xp.stack((nu_xx, nu_yy)))

    def _add_remanence_rhs(self):
        """Add the remanence face source to the rhs built by build_rhs (free rows) and to rhs_full; no-op without
        allocated remanence arrays."""
        if self._remanence_stale:
            self._remanence_drives = self._remanence_face_drives()
            self._remanence_rhs = (None if self._remanence_drives is None
                                   else face_divergence_source(*self._remanence_drives))
            self._remanence_stale = False
        if self._remanence_rhs is None:
            return
        system = self.system
        system.rhs2d += system.free * self._remanence_rhs
        system.rhs_full += self._remanence_rhs

    def _remanence_face_drives(self):
        """face_drive_terms of H = nu (B - B_r): drive (-B_ry, B_rx) planar, (r B_rz, 0) axisymmetric; None when no
        remanence array is allocated."""
        materials = self.domain.materials
        allocated = [name for name in REMANENCE_ARRAYS if name in materials.property_names()]
        if not allocated:
            return None
        system = self.system
        window = system.window
        dtype = system.dtype
        zeros = self.xp.zeros(system.window_shape, dtype=dtype)
        remanence_x = materials.remanence_x[window].astype(dtype) if 'remanence_x' in allocated else zeros
        remanence_y = materials.remanence_y[window].astype(dtype) if 'remanence_y' in allocated else zeros
        if self._axisymmetric:
            if bool(self.xp.any(remanence_x != 0)):
                raise NotImplementedError(f"magnetostatics '{self.name}': radial remanence (remanence_x) is not "
                                          'available in axisymmetric geometry; magnetise along z (remanence_y)')
            face_drive_x, face_drive_y = face_drive_terms(system, self._radius_window * remanence_y, zeros)
            # axis half cell (ratio 1): int_0^r_c r B dr = B r_c^2 / 2 is half of v_c dr / 2 (its conductance carries
            # the 2); every other half is exact through the half-cell ratios
            face_drive_x[0, :] *= 0.5
            return face_drive_x, face_drive_y
        return face_drive_terms(system, -remanence_y, remanence_x)

    def _external_ring(self, B_x, B_y):
        """(values, mask) host window arrays of the held outer ring on the faces that are no model mirror plane: planar
        A = B_x (y - c_y) - B_y (x - c_x) at the ring cells' faces toward the free cells (c: mirror_fields.
        reference_point, on every odd plane, else the window's lower corner); axisymmetric psi = B_z r^2 / 2 (x_hi at
        its inner face, exact with the ring-integral half cells; the z rows at the centres). A mirror face keeps its
        own condition (its ring layer stays free, except the corner cells of a ringed neighbour face)."""
        from .mirror_fields import check_external_field, reference_point
        x_faces, y_faces, x_centres, y_centres = self._x_faces, self._y_faces, self._x_centres, self._y_centres
        shape = self.system.window_shape
        values = np.zeros(shape)
        mask = np.zeros(shape, dtype=bool)
        mirrors = dict(self.mirror_faces)
        label = f"{self.type_label} '{self.name}'"
        if self._axisymmetric and B_x != 0.0:
            raise ValueError(f'{label}: an axisymmetric external field is axial only (B_x = B_r must be 0, got {B_x})')
        check_external_field(mirrors, (B_x, B_y), 'vector_2d', label)
        # x layers first, then the y layers of the ringed y faces: a corner cell keeps the value of the layer whose
        # free neighbour it faces (a mirror y face frees the x layer's corner neighbour along x)
        if self._axisymmetric:
            values[-1, :] = 0.5 * B_y * x_faces[-2] ** 2   # at the face shared with the free neighbour (held = ideal)
            y_values = {'y_lo': 0.5 * B_y * x_centres ** 2, 'y_hi': 0.5 * B_y * x_centres ** 2}
            layers = {'x_hi': (-1, slice(None))}
        else:
            centre_x, centre_y = reference_point(mirrors, ((0.0, x_faces[-1]), (0.0, y_faces[-1])), (0.0, 0.0))

            def potential(x, y):
                return B_x * (y - centre_y) - B_y * (x - centre_x)
            values[0, :] = potential(x_faces[1], y_centres)
            values[-1, :] = potential(x_faces[-2], y_centres)
            y_values = {'y_lo': potential(x_centres, y_faces[1]), 'y_hi': potential(x_centres, y_faces[-2])}
            layers = {'x_lo': (0, slice(None)), 'x_hi': (-1, slice(None))}
        layers.update({'y_lo': (slice(None), 0), 'y_hi': (slice(None), -1)})
        for face, layer in layers.items():
            if face in mirrors:
                continue
            if face in y_values:
                values[layer] = y_values[face]
            mask[layer] = True
        return values, mask

    def _write_potential_field(self):
        """Field A from the unknown (axisymmetric A_phi = psi / r_c), edge-extended into the PML ring."""
        unknown = self.system.unknown2d
        self.xp.copyto(self._A_window, unknown / self._radius_window if self._axisymmetric else unknown)
        self._extend_into_pml()

    def _update_fields(self):
        """A from the unknown; H from the physical face fluxes (operator flux + remanence face terms) averaged to the
        centres, B = H / nu + B_r (both 0 in held cells), w_mag = (nu_xx B_x^2 + nu_yy B_y^2) / 2, on saturating cells
        int_0^B H dB of their curves (_saturated_energy_density; the energy scalar stays the secant W = I Lambda / 2);
        edge-extended."""
        system = self.system
        xp = self.xp
        window = system.window
        fields = self.fields
        self._write_potential_field()

        # in place on the two fresh flux arrays (the out-of-place expressions' values up to the rounding of B^2): H, then
        # B, then the energy density terms, beside the two nu windows (~5 solve-dtype windows at once instead of ~11)
        flux_x, flux_y = self._physical_flux_at_centres()
        H_x, H_y = flux_y, flux_x   # flux = (H_y, -H_x) planar, (-H_z, H_r) axisymmetric
        if self._axisymmetric:
            H_y *= -1.0
        else:
            H_x *= -1.0
        fields.H_x[window] = H_x
        fields.H_y[window] = H_y
        nu_xx, nu_yy = self._reluctivities()
        B_x, B_y = H_x, H_y
        B_x /= nu_xx
        B_y /= nu_yy
        materials = self.domain.materials
        remanent = [(name, flux_density) for name, flux_density in (('remanence_x', B_x), ('remanence_y', B_y))
                    if name in materials.property_names()]
        free = ~system.fixed_user if remanent else None
        for name, flux_density in remanent:   # B = H / nu + B_r (free cells)
            flux_density += xp.where(free, getattr(materials, name)[window], 0.0)
        fields.B_x[window] = B_x
        fields.B_y[window] = B_y
        fields.B_abs[window] = xp.hypot(B_x, B_y)
        saturated = (self._saturated_energy_density(B_x, B_y) if self._assembled_reluctivity is not None
                     and self._permeability is not None else None)
        B_x *= B_x   # w_mag = (nu_xx B_x^2 + nu_yy B_y^2) / 2
        B_x *= nu_xx
        B_y *= B_y
        B_y *= nu_yy
        B_x += B_y
        B_x *= 0.5
        if saturated is not None:
            cells, density = saturated
            B_x[cells] = density
        fields.w_mag[window] = B_x
        if self._infinite is not None:   # stretched-coordinate values in the layer: read 0 (as on triangles)
            self._infinite.zero_fields(*(getattr(fields, name)[window] for name in _DERIVED_FIELDS))
        for destination, source in self._derived_pml_copies:
            xp.copyto(destination, source)

    def _saturated_energy_density(self, B_x, B_y) -> tuple:
        """(window cells, float64 (k,) int_0^B H dB) of the saturating cells at their centre B (window B_x / B_y, no
        remanence there): the J_s curve of each axis' mu_dc weighted by B_c^2 / |B|^2 (exact for isotropic mu_dc; the
        per-axis secant law has no energy otherwise), each B-H table B-indexed (saturation.curve_energy_density)."""
        xp = self.xp
        cells = xp.unravel_index(self._nonlinear_flat, self.system.window_shape)   # window arrays: no flat view kept
        flux_x, flux_y = B_x[cells].astype(np.float64), B_y[cells].astype(np.float64)
        square_x, square_y = flux_x * flux_x, flux_y * flux_y
        squared = square_x + square_y
        safe = xp.where(squared > 0.0, squared, 1.0)
        permeabilities = tuple(mu[cells].astype(np.float64) for mu in self._permeability)
        density = curve_energy_density(xp.sqrt(squared), permeabilities, self._saturation, self._compact_curves,
                                       self._magnetization_scale, xp, shares=(square_x / safe, square_y / safe))
        return cells, density

    def _applied_source_changed(self):
        self._source_dirty = True

    def _indicator_flux(self):
        """error_indicator's flux: (H_y, H_x) of the window, the physical flux (+-H_y, -+H_x) with the remanence face
        terms (signs drop out of the squared jumps)."""
        window = self.system.window
        return self.fields.H_y[window], self.fields.H_x[window]
