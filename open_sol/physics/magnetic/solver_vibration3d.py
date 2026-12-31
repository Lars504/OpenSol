"""magnetostrictive_vibration_3d on a tetrahedron mesh (MagnetostrictiveVibrationPhysics3D): small vibrations of a
magnetostrictive structure about a static magnetic bias, the 3D counterpart of solver_vibration. One monolithic (u, A)
system (vibration_system3d: Lagrange P1 / P2 displacement, Nedelec degree 1 / 2 vector potential); the studies (bias by
Newton, linearised response with eddy currents, inertia and losses, current- and voltage-driven coils, blocked
impedance, undamped eigenfrequencies, two-tone mixing) are vibration_common.VibrationStudies, the edge-element space,
outer faces, coil load and mirror planes nedelec_common3d.NedelecMagnetics3D. Studies: stationary (bias, the response at
the frequency setting, mixing), frequency_response and eigenfrequency. Host numpy / scipy, factors through the 'linear'
sparse_direct role."""
# Outer faces are magnetic insulation (n x A = 0) unless a feature says otherwise, as in every 3D A type (the 2D
# vibration type leaves them natural). Coil windings carry no eddy current (stranded). Held unknowns: u where no solid
# element touches (E = 0 everywhere around) and on the supports, A on the insulation faces (0, or A0 = B x (r - c) / 2
# of an external field: bias and small signal) and off the window.
# Mirror planes: symmetry holds u_n = 0 and n x H = 0 (A_t even), antisymmetry u_n = 0 and n x A = 0 (A_t odd). The
# strain is even in (B_bias, b) taken together, so u mirrors alike on both. Eigenfrequencies: only the modes with that
# parity, u_n = 0 on every plane.
# Infinite elements (set_infinite_elements): the layer enters the magnetic part of the system (vibration_system3d), so
# the bias, the harmonic operator and the modes all see the unbounded exterior; quasi-static, it is exact at every
# frequency. External field beside it, applied at infinity (as magnetic_fields_ac_3d): the unknown is the total A in the
# modelled region and A - A0 in the layer, A0 = B0 x (r - c) / 2 about the layer centre c. With the lift g (A0 on the
# region's dofs, 0 on the others) the layer acts on A - g and the loads gain int_region curl W . H0 dV + int W .
# (n x H0) dS (its natural window faces) + K_layer g, K_layer with the gauge term. The modes and the mixing products (no
# applied field of their own: the total A is what the layer acts on) have no lift.
# Mixing tones: small-signal drives are kept per tone (rows of _held_ac and _load_ac, the lifts _lift_ac).
# magnetic_field features of different tones add up on a shared face (of one tone: the later wins), external fields are
# one per tone; the bias is the sum over the tones.
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import FACES_3D, MU0, TETRAHEDRON_MESH
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.model_check import model_check_of
from ...fem.elasticity3d import assemble_face_traction_3d
from ...fem.elements3d import lagrange_basis_3d
from ...fem.mesh3d import sliver_warnings
from ...fem.outline_fields import OutlineFieldsMixin
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_nedelec_3d
from ...solvers.direct_estimates import SPLU_VECTOR_3D_LIMIT_UNKNOWNS, runtime_superlu_sized
from ...solvers.host_direct import host_library_remedy
from .coils_general3d import coil_per_ampere, open_terminal
from .nedelec_common3d import AXES, FACE_KINDS, PERMEABILITY_NAMES, NedelecMagnetics3D
from .vibration_common import DISCRETIZATIONS, OPTIONAL_ARRAYS, TwoToneMixing, VibrationCoil, VibrationStudies
from .vibration_fields3d import FIELD_INFOS, MATERIAL_SCHEMA, MIXING_UNITS, PROBE_UNITS, STRESS_ROWS, TYPE_NAME
from .vibration_system3d import VibrationSystem3D

_PLANE_KIND = {1: 'perfect_magnetic_conductor', -1: 'insulation'}   # face kind of a mirror plane by the sign of A_t
_EIGEN_START_SEED = 6       # Lanczos start vector: degenerate pairs (square and round sections) come out alike each run
_SUPPORT_TOLERANCE = 1e-9   # basis values below this do not reach a located point
_FIELD_ROUNDING = 1e-12     # components of an applied field below this share of it count as 0 (as mirror_fields)


@dataclass(eq=False)
class VibrationCoil3D(VibrationCoil):
    """VibrationCoil on tetrahedra: linkage = int T . curl W per ampere over the Nedelec dofs (area unused, NaN), the
    terminal faces of an open path (coils_general3d.open_terminal; None: closed) and T per ampere on the mesh edges
    (with `winding` read by NedelecMagnetics3D._check_infinite_layer)."""
    terminal: tuple = None
    per_ampere: np.ndarray = None

    @property
    def winding(self) -> np.ndarray:
        return self.elements


@dataclass(eq=False)
class VibrationProbe3D:
    """A located point: its element, reference coordinates and Lagrange basis values there; quantity and record of a
    vibration_probe (None: a bias probe or a mixing point)."""
    name: str
    element: int
    reference: np.ndarray
    basis: np.ndarray
    quantity: str = None
    record: HarmonicProbeRecord = None


class MagnetostrictiveVibrationPhysics3D(OutlineFieldsMixin, VibrationStudies, NedelecMagnetics3D):
    """Coupled magnetostrictive small-signal solver (module header) on the window elements of a TetrahedronDomain."""

    type_label = TYPE_NAME
    material_schema = dict(MATERIAL_SCHEMA)
    value_dtype = np.complex128
    permeability_names = PERMEABILITY_NAMES
    mixing_quantities = MIXING_UNITS
    eigen_start_seed = _EIGEN_START_SEED
    outline_jumps = {name: () for name in FIELD_INFOS if name.startswith(('u_', 'bias_u_'))}
    _outline_solution = (None, None)   # (shown phasor, bias) of outline_shown

    def __init__(self, domain, *, discretization='quadratic', gauge_regularization=1e-6, frequency=0.0,
                 target_frequency=0.0, rayleigh_alpha=0.0, rayleigh_beta=0.0, nonlinear_tolerance=1e-8,
                 nonlinear_max_iterations=30, blocked_impedance=True, linear_solver=None):
        if domain.grid_kind != TETRAHEDRON_MESH:
            raise ValueError(f'{TYPE_NAME} needs a tetrahedron mesh, got {domain.grid_kind} (triangles: '
                             'magnetostrictive_vibration)')
        if discretization not in DISCRETIZATIONS:
            raise ValueError(f"{TYPE_NAME}: discretization must be one of {', '.join(DISCRETIZATIONS)}, got "
                             f'{discretization!r}')
        self._check_settings((('gauge_regularization', gauge_regularization),
                              ('nonlinear_tolerance', nonlinear_tolerance)),
                             (('frequency', frequency), ('target_frequency', target_frequency),
                              ('rayleigh_alpha', rayleigh_alpha), ('rayleigh_beta', rayleigh_beta)))
        if linear_solver is None:
            raise ValueError(f"{TYPE_NAME}: the 'linear' solver role runtime is required (the build hands it over)")
        self.discretization = discretization
        self.gauge_regularization = float(gauge_regularization)
        self.frequency = float(frequency)
        self.target_frequency = float(target_frequency)
        self.rayleigh_alpha = float(rayleigh_alpha)
        self.rayleigh_beta = float(rayleigh_beta)
        self.nonlinear_tolerance = float(nonlinear_tolerance)
        self.nonlinear_max_iterations = int(nonlinear_max_iterations)
        self.blocked_impedance = bool(blocked_impedance)
        self.linear_solver = linear_solver
        self.prepare(domain)

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        self.conductors = []
        self._prepare_space(domain, DISCRETIZATIONS[self.discretization])
        self.system = VibrationSystem3D(domain.mesh, self.elements, self.dofs, self.order, self._label())
        self._reset_studies()
        n_vector, n_faces, n_tones = self.system.n_vector, self.outer_faces.size, len(self.tones)
        self._supported = np.zeros(n_vector, dtype=bool)           # u components the features hold at 0
        self._traction_bias = np.zeros(n_vector)
        self._traction_ac = np.zeros((n_tones, n_vector), dtype=np.complex128)
        self._support_faces = []                                   # (text, mesh faces) of the fixed / roller features
        self._loaded_faces = []                                    # (text, mesh faces) of the boundary loads
        self._field_bias = np.zeros((n_tones, n_faces, 3))         # applied H of the magnetic_field faces
        self._field_ac = np.zeros((n_tones, n_faces, 3), dtype=np.complex128)
        self._external = None                      # {tone index: (B bias (3,), B amplitude (3,), phase factor)}
        self._lift_bias = None                     # _external_potential of the bias external field
        self._lift_ac = {}                         # {tone index: that of its phasor} (infinite elements only)
        self._layer_force = None                                   # (K_layer g, g . K_layer g / 2) of _lift_bias g
        self._solid = None                                         # bool (n_elements,): elements with E > 0
        self._solid_dofs = None                                    # bool (n_scalar,): Lagrange dofs of the solid
        self._element_values = {}                                  # NedelecMagnetics3D's display store: unused
        self.finalize_warnings = []

    def finalize(self) -> None:
        """Checks of the faces, coil terminals and mirror planes, then the laws, holds, loads and pattern (_bind); the
        bias is solved by the first study call."""
        self._check_mirror_face_kinds()
        self._check_coil_terminals()
        self._check_mirror_supports()
        self._bind()
        self.finalize_warnings = sliver_warnings(self.domain.mesh)
        self._warn_layer_probes()
        self._finalized = True

    def materials_changed(self, names) -> None:
        if set(names) & (set(self.material_schema) | set(OPTIONAL_ARRAYS)):
            if self._finalized:
                self._bind()
            self._invalidate_bias()

    def _bind(self) -> None:
        """Material laws, the solid elements, held unknowns and their values, loads; the pattern is rebuilt when the
        solid or the holds changed."""
        self._check_layer(self._conductivities())
        self._set_laws()
        system, mesh, label = self.system, self.domain.mesh, self._label()
        solid = self.window & (self._material_values('youngs_modulus') > 0.0)
        if not solid.any():
            raise ValueError(f'{label}: no window element has youngs_modulus > 0 (nothing vibrates)')
        solid_dofs = np.zeros(system.n_scalar, dtype=bool)
        solid_dofs[system.lagrange.element_dofs[solid].ravel()] = True
        self._check_solid_faces(solid)
        held = np.zeros(system.n_unknowns, dtype=bool)
        held[:system.n_vector] = self._supported | np.repeat(~solid_dofs, 3)
        held[system.n_vector + self._held_dofs()] = True
        free = ~held
        if not (solid_dofs & free[:system.n_vector].reshape(-1, 3).any(axis=1)).any():
            raise ValueError(f'{label}: every displacement of the solid is held (nothing vibrates)')
        self._held_bias[:] = 0.0
        self._held_ac[:] = 0.0
        self._apply_external_field()
        self._load_bias[:] = 0.0
        self._load_ac[:] = 0.0
        self._load_bias[:system.n_vector] = self._traction_bias
        self._load_ac[:, :system.n_vector] = self._traction_ac
        self._add_face_loads()
        for coil in self.coils:
            self._load_bias[self._potential] += coil.current_bias * coil.linkage
            self._load_ac[self.tones.index(coil.tone), self._potential] += coil.current * coil.linkage
        n_free = int(free.sum())
        self.linear_solver.hint_unknowns(n_free)
        if n_free > SPLU_VECTOR_3D_LIMIT_UNKNOWNS and runtime_superlu_sized(self.linear_solver, n_free):
            raise ValueError(f'{label}: {n_free:,} free unknowns exceed the {SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} limit of '
                             'the host direct solver: coarsen the mesh, use linear elements or run on the gpu with '
                             f'cuDSS, or take {host_library_remedy()}')
        if (system.pattern is None or not np.array_equal(held, self._held)
                or not np.array_equal(solid, self._solid)):
            self._held, self._solid, self._solid_dofs = held, solid, solid_dofs
            self._factor = self._blocked_factor = None   # factors of the old pattern
            system.set_layout(solid, free, self.gauge_regularization / (MU0 * self._diagonal ** 2))
        self._add_background_loads()
        for probe in self.probes:
            if not probe.quantity.startswith('B_') and not self._on_solid(probe):
                raise ValueError(f"{label}: probe '{probe.name}' of {probe.quantity} does not lie on the solid "
                                 f'(youngs_modulus > 0; element centroid {mesh.centroids()[probe.element]} m): there '
                                 'is no displacement there')

    def _check_solid_faces(self, solid) -> None:
        """ValueError for a support without any face on the solid and for a load with a face off it."""
        pairs = self.domain.mesh.face_elements
        def on_solid(faces):
            sides = pairs[faces]
            return ((sides >= 0) & solid[np.maximum(sides, 0)]).any(axis=1)
        for text, faces in self._support_faces:
            if not on_solid(faces).any():
                raise ValueError(f'{self._label()}: {text} touches no solid element (youngs_modulus > 0)')
        for text, faces in self._loaded_faces:
            off = int((~on_solid(faces)).sum())
            if off:
                raise ValueError(f'{self._label()}: {text}: {off} of its {faces.size} faces have no solid element '
                                 '(youngs_modulus > 0) beside them, their load would act on nothing: select the '
                                 'faces of the solid object')

    def _check_mirror_supports(self) -> None:
        """ValueError unless u_n = 0 is held on every model mirror plane (another physics may have set the plane)."""
        for face in self.mirror_faces:
            dofs = self.system.lagrange.face_dofs(self._side_faces[face])
            if not self._supported[3 * dofs + AXES.index(face[0])].all():
                raise ValueError(f'{self._label()}: {face} is a model mirror plane but its normal displacement is '
                                 'free: set a symmetry or antisymmetry feature (or a roller) of this physics there')

    def _check_layer(self, sigma) -> None:
        """The infinite-element layer: NedelecMagnetics3D._check_infinite_layer, then ValueError for a solid in it or
        beyond it and, beside an external field, for a natural window face of the layer the field does not cross
        normally (its natural condition holds the reduced field)."""
        mapping = self._infinite
        if mapping is None:
            return
        self._check_infinite_layer(self._permeabilities(), sigma)
        solid = (mapping.layer | mapping.outside) & (self._material_values('youngs_modulus') > 0.0)
        if solid.any():
            raise ValueError(f'{self._label()}: {int(solid.sum())} element(s) of the infinite-element layer or beyond '
                             'it have youngs_modulus > 0: the layer is stretched air, a solid there cannot vibrate; '
                             'keep every solid inside the layer')
        if self._external is None:
            return
        fields = np.stack([self._external_bias(), *(amplitude for _, amplitude, _ in self._external.values())])
        natural = (self._face_kind != 0) & mapping.layer[self._outer_face_owners()]
        for face in FACES_3D:
            tangential = np.abs(np.delete(fields, AXES.index(face[0]), axis=1)).max(axis=1)
            along = (tangential > _FIELD_ROUNDING * np.abs(fields).max(axis=1)).any()
            if along and natural[np.searchsorted(self.outer_faces, self._side_faces[face])].any():
                raise ValueError(f'{self._label()}: the external field runs along the natural (perfect magnetic '
                                 f'conductor) face {face} of the infinite-element layer, whose natural condition holds '
                                 'the reduced field there: make the field normal to that face or make it magnetic '
                                 'insulation')

    def _warn_layer_probes(self) -> None:
        """Warn about B probes in the infinite-element layer or beyond it: they read no field of the open space."""
        mapping = self._infinite
        if mapping is None:
            return
        for probe in (*self.probes, *self.bias_probes, *(mixing.point for mixing in self.mixings)):
            if mapping.inner[probe.element]:
                continue
            what = ('0, the region beyond the layer is not solved' if mapping.outside[probe.element]
                    else 'the stretched field of the drawn coordinates (the reduced one beside an external field), not '
                         'the B at that point')
            model_check_of(self.domain).warn(f"{self._label()}: probe '{probe.name}' lies in the infinite-element "
                                             'layer or beyond it', f'its B reads {what}; put it inside the layer')

    def _external_bias(self) -> np.ndarray:
        """(3,) bias flux density of the external fields [T], summed over the tones."""
        return np.sum([bias for bias, _, _ in self._external.values()], axis=0)

    def _external_potential(self, field) -> np.ndarray:
        """(n_dofs,) A0 = B0 x (r - c) / 2 of a uniform field on every dof; beside an infinite-element layer the lift:
        A0 about the layer centre on the dofs of the modelled region, 0 on the others."""
        if self._infinite is None:
            return self._applied_potential_dofs(field)
        lift = np.zeros(self.dofs.n_dofs)
        region = self.dofs.element_dofs_of(self._infinite.inner)
        lift[region] = self._applied_potential_dofs(field, centre=self._infinite.center)[region]
        return lift

    def _apply_external_field(self) -> None:
        """Bias and small-signal A0 of the external field on the insulation faces' dofs."""
        self._lift_bias, self._lift_ac = None, {}
        if self._external is None:
            return
        held = self.dofs.face_dofs(self.outer_faces[self._face_kind == 0])
        if not held.size and self._infinite is None:
            raise ValueError(f'{self._label()}: an external_field acts through the magnetic insulation faces, but '
                             'every outer face carries another condition')
        bias = self._external_bias()
        index = self.system.n_vector + held
        if bias.any():
            self._lift_bias = self._external_potential(bias)
            self._held_bias[index] = self._lift_bias[held]
        for tone, (_, amplitude, phase) in self._external.items():
            if amplitude.any():
                potential = self._external_potential(amplitude)
                self._held_ac[tone, index] = phase * potential[held]
                if self._infinite is not None:
                    self._lift_ac[tone] = phase * potential

    def _small_signal_lift(self, tones):
        """(n_dofs,) lift of a response driven by the tones (indices into self.tones); None without any."""
        lifts = [self._lift_ac[tone] for tone in tones if tone in self._lift_ac]
        return sum(lifts[1:], lifts[0]) if lifts else None

    def _add_background_loads(self) -> None:
        """Loads of an external field applied at infinity beside an infinite-element layer (module notes), and the
        layer force of the bias lift for the energy."""
        self._layer_force = None
        if self._external is None or self._infinite is None:
            return
        bias = self._external_bias()
        if bias.any():
            curl_part, gauge_part = self.system.layer_force(self._lift_bias)
            self._layer_force = (curl_part, 0.5 * float(self._lift_bias @ curl_part))
            self._load_bias[self._potential] += self._region_load(bias) + curl_part + gauge_part
        for tone, (_, amplitude, phase) in self._external.items():
            if amplitude.any():
                curl_part, gauge_part = self.system.layer_force(self._external_potential(amplitude))
                self._load_ac[tone, self._potential] += phase * (self._region_load(amplitude) + curl_part + gauge_part)

    def _region_load(self, field) -> np.ndarray:
        """(n_dofs,) int curl W . H0 dV over the modelled region inside the infinite-element layer + int W . (n x H0) dS
        over its natural window faces, H0 = field / mu0."""
        mesh, region = self.domain.mesh, self._infinite.inner
        applied = np.asarray(field, dtype=np.float64) / MU0
        edge_values = (mesh.points[mesh.edges[:, 1]] - mesh.points[mesh.edges[:, 0]]) @ applied
        load = self._curl_load(edge_values, np.flatnonzero(region))
        rows = np.flatnonzero((self._face_kind != 0) & region[self._outer_face_owners()])
        if rows.size:
            load -= self._field_face_load(rows, applied)
        return load

    def _add_face_loads(self) -> None:
        """-int W . (n x H) dS of the magnetic_field faces, one assembly per distinct (bias, small signal per tone)
        set of values."""
        rows = np.flatnonzero(self._face_kind == FACE_KINDS.index('magnetic_field'))
        if not rows.size:
            return
        amplitudes = self._field_ac[:, rows]
        given = np.concatenate([self._field_bias[:, rows].sum(axis=0), *amplitudes.real, *amplitudes.imag], axis=1)
        values, groups = np.unique(given, axis=0, return_inverse=True)
        groups = np.asarray(groups).reshape(-1)
        for index, value in enumerate(values):
            selected = rows[groups == index]
            bias, *parts = value.reshape(-1, 3)
            if bias.any():
                self._load_bias[self._potential] += self._field_face_load(selected, bias)
            n_tones = len(self.tones)
            for tone in range(n_tones):
                field = parts[tone] + 1j * parts[n_tones + tone]
                if field.any():
                    self._load_ac[tone, self._potential] += self._field_face_load(selected, field)

    def renderer(self):
        return LagrangeSampleRenderer(self, self.name, FIELD_INFOS, lambda: self._shown_label)

    # --- features --------------------------------------------------------------
    def set_boundary(self, faces, kind, field_bias=(0.0, 0.0, 0.0), field=(0.0, 0.0, 0.0), phase_deg=0.0,
                     tone='all') -> None:
        """Magnetic condition on outer window faces (mesh faces; a later call wins shared faces): 'insulation' (n x A =
        0, or n x A0 of the external field), 'perfect_magnetic_conductor' (n x H = 0) or 'magnetic_field' (n x H = n x
        (field_bias + Re(field e^{j phase} e^{j omega t})) [A/m], the small signal in the solves of `tone`; calls of
        different tones add up on a face, their biases too)."""
        row = self._check_tone(tone)
        positions = self._face_positions(faces, kind)
        bias = np.asarray(field_bias, dtype=np.float64).reshape(3)
        amplitude = np.asarray(field, dtype=np.float64).reshape(3) * np.exp(1j * math.radians(float(phase_deg)))
        if not (np.isfinite(bias).all() and np.isfinite(amplitude).all()):
            raise ValueError(f'{self._label()}: the applied H must be finite, got {field_bias} and {field}')
        self._face_kind[positions] = FACE_KINDS.index(kind)
        if kind == 'magnetic_field':
            self._field_bias[row, positions] = bias
            self._field_ac[row, positions] = amplitude
        else:
            self._field_bias[:, positions] = 0.0
            self._field_ac[:, positions] = 0.0
        self._invalidate_bias()

    def set_external_field(self, field_bias, field, phase_deg=0.0, tone='all') -> None:
        """Uniform applied flux density [T], bias and small signal: n x A = n x A0 on every insulation face (beside
        infinite elements applied at infinity: module notes). One per `tone`, the fields of different tones add up."""
        row = self._check_tone(tone)
        bias = np.asarray(field_bias, dtype=np.float64).reshape(3)
        amplitude = np.asarray(field, dtype=np.float64).reshape(3)
        if not (np.isfinite(bias).all() and np.isfinite(amplitude).all()):
            raise ValueError(f'{self._label()}: the external field must be finite, got {field_bias} and {field}')
        if self._external is not None and row in self._external:
            raise ValueError(f"{self._label()}: one external field per tone, got a second one of tone '{tone}'")
        phase = np.exp(1j * math.radians(float(phase_deg)))
        self._external = {**(self._external or {}), row: (bias, amplitude, phase)}
        self._invalidate_bias()

    def set_infinite_elements(self, mask, kind, center, axis='z', pole_distance=0.0):
        """NedelecMagnetics3D.set_infinite_elements (layer mask, kind 'cartesian' / 'cylindrical' / 'spherical', centre
        [m], pole distance [m]); the layer joins the coupled system. Returns the map."""
        mapping = super().set_infinite_elements(mask, kind, center, axis=axis, pole_distance=pole_distance)
        self.system.set_layer(mapping, self.elements)
        self._invalidate_bias()
        return mapping

    def add_coil(self, name, mask, axis, turns, current_bias, current, phase_deg, drive='current', voltage=0.0,
                 resistance=0.0, path=None, tone='all') -> VibrationCoil3D:
        """Stranded coil around `axis` on the masked winding elements (coils3d; path: coils_general3d.CoilPath or None):
        J = turns I curl(T per ampere), DC bias current and the small-signal drive of _coil_drive in the solves of
        `tone`. set_mirror_faces first (its images join in series)."""
        self._check_tone(tone)
        if int(turns) != turns:
            raise ValueError(f"{self._label()}: coil '{name}' needs a whole number of turns, got {turns!r}")
        if axis not in AXES:
            raise ValueError(f"{self._label()}: coil '{name}': axis must be 'x', 'y' or 'z', got {axis!r}")
        if any(coil.name == name for coil in self.coils):
            raise ValueError(f"{self._label()}: duplicate coil name '{name}'")
        current, voltage, resistance = self._coil_drive(name, turns, current, phase_deg, drive, voltage, resistance)
        mesh = self.domain.mesh
        winding = np.asarray(to_host(mask), dtype=bool).reshape(-1) & self.window
        per_ampere, _ = coil_per_ampere(mesh, winding, axis, int(turns), f"coil '{name}'", self.domain.locate, path)
        factor = self._coil_mirror_factor(name, self._coil_touched_faces(winding, per_ampere), closed_winding=True)
        return self._register_coil(VibrationCoil3D(
            name, winding, int(turns), math.nan, float(current_bias), current, tone, drive, voltage,
            resistance, linkage=self._curl_load(per_ampere), mirror_factor=factor,
            terminal=open_terminal(mesh, per_ampere, path), per_ampere=per_ampere))

    def add_fixed(self, name, faces) -> None:
        """u = 0 on mesh faces (outer or object faces)."""
        faces = np.asarray(faces, dtype=np.int64)
        dofs = self.system.lagrange.face_dofs(faces)
        self._supported[(3 * dofs[:, None] + np.arange(3)).ravel()] = True
        self._support_faces.append((f"fixed '{name}'", faces))
        self._invalidate_bias()

    def add_roller(self, name, face, kind='roller') -> None:
        """u_n = 0 on a window side ('x_lo', ...)."""
        if face not in FACES_3D:
            raise ValueError(f'{self._label()}: {kind} acts on outer faces only, got {face!r}')
        faces = self._side_faces[face]
        self._supported[3 * self.system.lagrange.face_dofs(faces) + AXES.index(face[0])] = True
        if kind == 'roller':
            self._support_faces.append((f"roller '{name}' on {face}", faces))
        self._invalidate_bias()

    def add_mirror_plane(self, name, face, sign) -> None:
        """symmetry (sign +1: n x H = 0) / antisymmetry (-1: n x A = 0) feature on a window side, with u_n = 0."""
        if self.mirror_faces.get(face) != sign:
            raise ValueError(f'{self._label()}: face {face} is no model mirror plane of sign {sign:+d} (internal: '
                             'core.mirror MIRROR_FEATURES)')
        self.add_roller(name, face, kind='mirror plane')
        self.set_boundary(self._side_faces[face], _PLANE_KIND[sign])

    def add_boundary_load(self, name, faces, traction_bias, traction, phase_deg, tone='all') -> None:
        """Traction t = traction_bias + Re(traction e^{j phase} e^{j omega t}) [Pa] on mesh faces of the solid, the
        small signal in the solves of `tone`."""
        row = self._check_tone(tone)
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        values = np.asarray([traction_bias, traction], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"{self._label()}: boundary_load '{name}' needs finite tractions, got {values}")
        lagrange = self.system.lagrange
        self._traction_bias += assemble_face_traction_3d(lagrange, faces, values[0])
        self._traction_ac[row] += (np.exp(1j * math.radians(float(phase_deg)))
                                   * assemble_face_traction_3d(lagrange, faces, values[1]))
        self._loaded_faces.append((f"boundary_load '{name}'", faces))
        self._invalidate_bias()

    def _located(self, name, point) -> tuple:
        """(element, reference (3,), Lagrange basis (n,)) of a point [m] in a window element."""
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        element = int(elements[0])
        if element < 0 or not self.window[element]:
            raise ValueError(f"{self._label()}: probe '{name}' at {tuple(float(value) for value in point)} m lies "
                             'outside the window elements')
        basis, _ = lagrange_basis_3d(self.order, reference[:1], gradients=False)
        return element, np.array(reference[0]), basis[0]

    def add_probe(self, name, point, quantity) -> VibrationProbe3D:
        if quantity not in PROBE_UNITS:
            raise ValueError(f"{self._label()}: probe quantity must be one of {', '.join(PROBE_UNITS)}, got "
                             f'{quantity!r}')
        probe = VibrationProbe3D(name, *self._located(name, point), quantity,
                                 HarmonicProbeRecord(quantity, unit=PROBE_UNITS[quantity], label=f'{name} {quantity}'))
        self.probes.append(probe)
        return probe

    def add_bias_probe(self, name, point) -> VibrationProbe3D:
        probe = VibrationProbe3D(name, *self._located(name, point))
        self.bias_probes.append(probe)
        return probe

    def add_mixing(self, name, point, frequency_1, frequency_2) -> TwoToneMixing:
        return self._register_mixing(name, VibrationProbe3D(name, *self._located(name, point)), frequency_1,
                                     frequency_2)

    # --- hooks of VibrationStudies ----------------------------------------------
    def _bias_start(self) -> np.ndarray:
        """The held values and, in an external field, its uniform B everywhere: from A = 0 inside, the whole flux of the
        first iterate would crowd into the elements at the window faces, deep in saturation (infinite elements: the
        lift, a zero reduced field in the layer)."""
        x = super()._bias_start()
        if self._lift_bias is not None:
            potential = x[self._potential]   # a view
            free = ~self._held[self._potential]
            potential[free] = self._lift_bias[free]
        return x

    def _bias_energy(self) -> float:
        """VibrationStudies._bias_energy; beside an external field applied at infinity the layer counts the field of A
        - g alone (g its lift): the energy of the applied field itself in the open space diverges."""
        energy = super()._bias_energy()
        if self._layer_force is not None:
            force, constant = self._layer_force
            energy += self._window_mirror_factor() * (constant - float(force @ self._bias[self._potential]))
        return energy

    def _newton_system(self, x, loads, free) -> tuple:
        return self.system.residual_and_tangent(x, loads)   # its pattern holds the free mask

    def _linearised_operator(self, x) -> tuple:
        sigma = self._conductivities()
        for coil in self.coils:
            sigma[coil.elements] = 0.0   # stranded winding
        held = np.flatnonzero(self._held & (self._held_ac != 0.0).any(axis=0))
        parts, held_parts = self.system.bias_operator(x, self._material_values('mechanical_loss_factor'),
                                                      self._material_values('rho'), sigma, held)
        return np.flatnonzero(~self._held), held, parts, held_parts

    def _state_norms(self, x) -> tuple:
        """|u| and sqrt(int |B|^2): the gauge part of A carries round-off that no Newton step reduces."""
        return np.linalg.norm(x[:self.system.n_vector]), self.system.flux_norm(x[self._potential])

    def _window_mirror_factor(self) -> float:
        return self.window_mirror_factor

    def _probe_value(self, x, omega, probe) -> complex:
        kind, axis = probe.quantity.split('_')
        if kind == 'B':
            lift = self._small_signal_lift(range(len(self.tones)))   # a response is driven by every tone
            return complex(self._flux_at(x, probe, lift)[AXES.index(axis)])
        value = self._displacement_at(x, probe)[AXES.index(axis)]
        return complex(1j * omega * value if kind == 'velocity' else value)

    def _mixing_values(self, x, point, tones) -> list:
        """u (NaN off the solid) and B at the point; in an infinite-element layer without the lift of the tones."""
        u = self._displacement_at(x, point) if self._on_solid(point) else np.full(3, complex(math.nan, math.nan))
        return [*u, *self._flux_at(x, point, self._small_signal_lift(tones))]

    def _check_eigen_model(self) -> None:
        """ValueError for a solid element without density or a connected part of the solid whose held displacements
        leave a rigid motion free (a mode at 0 Hz about a static bias that is not unique), naming the motion."""
        from ..mechanics.plate_shell_dynamics import check_rigid_motions

        massless = self._solid & ~(self._material_values('rho') > 0.0)
        if massless.any():
            raise ValueError(f'{self._label()}: an eigenfrequency solve needs rho > 0 on every solid element '
                             f'(youngs_modulus > 0); {int(massless.sum())} have none')

        def rows(relative, component):   # u_a = t_a + omega . (x cross e_a)
            directions = np.eye(3)[component]
            return np.concatenate([directions, np.cross(relative, directions)], axis=1)
        lagrange = self.system.lagrange
        check_rigid_motions(self._label(), lagrange.dof_points(), lagrange.element_dofs[self._solid],
                            self._held[:self.system.n_vector].reshape(-1, 3), rows, np.eye(6),
                            'a fixed face, or rollers / mirror planes on outer faces normal to x, y and z; a free '
                            'part is solved from its mirror planes')

    def _mode_peak(self, u) -> float:
        """Peak |u| over the dofs, signed as the largest component there."""
        vectors = u.reshape(-1, 3)
        peak = vectors[int(np.argmax(np.einsum('nc,nc->n', vectors, vectors)))]
        return float(np.copysign(np.linalg.norm(peak), peak[int(np.argmax(np.abs(peak)))]))

    # --- point values --------------------------------------------------------------
    def _on_solid(self, probe) -> bool:
        """Every Lagrange dof with a value at the probe point belongs to the solid."""
        reached = np.abs(probe.basis) > _SUPPORT_TOLERANCE
        return bool(self._solid_dofs[self.system.lagrange.element_dofs[probe.element][reached]].all())

    def _displacement_at(self, x, probe) -> np.ndarray:
        dofs = self.system.lagrange.element_dofs[probe.element]
        return probe.basis @ x[3 * dofs[:, None] + np.arange(3)]

    def _flux_at(self, x, probe, lift) -> np.ndarray:
        """B at a probe; in an infinite-element layer curl (A - lift) of the drawn coordinates (lift None: 0)."""
        potential = x[self._potential]
        if lift is not None and self._infinite is not None and self._infinite.layer[probe.element]:
            potential = potential - lift
        _, curls = evaluate_nedelec_3d(self.dofs, potential, np.array([probe.element]),
                                       probe.reference[None, :])
        return curls[0]

    def bias_values(self, probe) -> dict:
        """Static bias {u_x, u_y, u_z, B_x, B_y, B_z} at a bias probe (u NaN off the solid)."""
        self._ensure_bias()
        u = self._displacement_at(self._bias, probe) if self._on_solid(probe) else np.full(3, np.nan)
        flux = self._flux_at(self._bias, probe, self._lift_bias)
        return {**{f'u_{axis}': float(u[index]) for index, axis in enumerate(AXES)},
                **{f'B_{axis}': float(flux[index]) for index, axis in enumerate(AXES)}}

    # --- outputs -----------------------------------------------------------------------
    def _ensure_outputs(self) -> dict:
        """{P0 field: (n_elements,) float64} of the shown phasor and the bias."""
        if self._outputs is None:
            system = self.system
            bias = np.zeros(system.n_unknowns) if self._bias is None else self._bias
            driven = self._shown_omega > 0.0 and self.selected_resonance is None   # a mode, the static state: no lift
            lift = self._small_signal_lift(range(len(self.tones))) if driven else None
            _, flux = system.element_means(self._shown, lift)
            _, bias_flux = system.element_means(bias, None if self._bias is None else self._lift_bias)
            sigma, field_h = system.element_law_means(bias)
            outputs = {'B_abs': np.sqrt((np.abs(flux) ** 2).sum(axis=1)),
                       'bias_B_abs': np.sqrt((bias_flux ** 2).sum(axis=1))}
            for index, axis in enumerate(AXES):
                outputs[f'B_{axis}'] = flux[:, index].real
                outputs[f'bias_B_{axis}'] = bias_flux[:, index]
                outputs[f'bias_H_{axis}'] = field_h[:, index]
            for name, (row, _) in STRESS_ROWS.items():
                outputs[f'bias_stress_{name}'] = sigma[:, row]
            self._outputs = outputs
        return self._outputs

    def outline_materials(self) -> tuple:
        """u ends where youngs_modulus is 0."""
        return {}, ~self._solid

    def outline_shown(self):
        if self._outline_solution[0] is not self._shown or self._outline_solution[1] is not self._bias:
            self._outline_solution = (self._shown, self._bias)
        return self._outline_solution

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host float64 values) of a renderer component: displacements on the Lagrange map (0 off the
        solid), the rest per element."""
        if component not in FIELD_INFOS:
            raise KeyError(f"{self._label()} has no field '{component}'")
        lagrange, n_vector = self.system.lagrange, self.system.n_vector
        if component == 'u_abs':
            u = self._shown[:n_vector].reshape(-1, 3)
            return lagrange, np.sqrt((np.abs(u) ** 2).sum(axis=1))
        if component.startswith('bias_u_'):
            source = np.zeros(self.system.n_unknowns) if self._bias is None else self._bias
        elif component.startswith('u_'):
            source = self._shown.imag if component.endswith('_im') else self._shown.real
        else:
            return self.element_map, self._ensure_outputs()[component]
        return lagrange, source[:n_vector][AXES.index(component.removesuffix('_im')[-1])::3]
