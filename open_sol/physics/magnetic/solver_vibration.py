"""magnetostrictive_vibration on a triangle mesh (MagnetostrictiveVibrationPhysics): small vibrations of a
magnetostrictive structure about a static magnetic bias. One monolithic (u, A) system (vibration_system.py): Newton
on the coupled static problem (the bias: coil currents, applied fields and potentials, tractions; magnetostriction both
ways through the material law), then the linearised operator about that state at frequency f with eddy currents j
omega sigma A, inertia -omega^2 rho, the mechanical loss factor and Rayleigh damping, its coils driven by a current or
by a voltage through a series resistance; bias-dependent eigenfrequencies of the coupled pencil (magnetic dofs condensed
by the solve, shift-invert ARPACK); two-tone mixing (the second-order source of the law's third derivatives solved at
f1 + f2, |f1 - f2|, 2 f1, 2 f2 and DC). Studies: stationary (bias, the first-order response at the frequency setting,
mixing), frequency_response (one solve per frequency), eigenfrequency.
Host numpy / scipy, factors through the 'linear' sparse_direct role."""
# Phasors: exp(+j omega t), physical = Re(X e^{j omega t}). Second order of R(x0 + dx) = K dx + 1/2 R''[dx, dx] with
# dx = Re(x1 e^{j w1 t}) + Re(x2 e^{j w2 t}): source phasors 1/2 R''[x1, x2] at w1 + w2, 1/2 R''[x1, x2*] at w1 - w2,
# 1/4 R''[x1, x1] at 2 w1 and the static 1/4 (R''[x1, x1*] + R''[x2, x2*]); each product solves K(w_s) x_s = -source
# with every drive and held value at 0: a current-driven coil carries no product current (its product voltage is open
# circuit), a voltage-driven one is a loop closed through its resistance and does. Included: the law's material
# nonlinearity only (no geometric nonlinearity, no Maxwell stress of the field in air, no eddy-current or inertia
# nonlinearity: those terms are linear in this model). The study code (bias, harmonic solves, voltage-driven coils) is
# vibration_common.VibrationStudies, shared with the 3D type.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver
from ...fem.diffusion import window_face_edges
from ...fem.renderer import FEMFieldRenderer
from .vibration_common import DISCRETIZATIONS, VibrationCoil, VibrationStudies, _combine
from .vibration_system import VibrationSystem

TYPE_NAME = 'magnetostrictive_vibration'
TONES = ('all', 'tone_1', 'tone_2')     # drive feature param 'tone': which mixing tone a small-signal drive belongs to
PROBE_QUANTITIES = ('u_x', 'u_y', 'velocity_x', 'velocity_y', 'B_x', 'B_y', 'A')
PROBE_UNITS = {'u_x': 'm', 'u_y': 'm', 'velocity_x': 'm/s', 'velocity_y': 'm/s', 'B_x': 'T', 'B_y': 'T', 'A': 'T m'}
MIXING_PRODUCTS = ('tone_1', 'tone_2', 'sum', 'difference', 'harmonic_1', 'harmonic_2', 'dc')
MIXING_QUANTITIES = ('u_x', 'u_y', 'B_x', 'B_y')
_FACE_NORMALS = {'x_lo': (-1.0, 0.0), 'x_hi': (1.0, 0.0), 'y_lo': (0.0, -1.0), 'y_hi': (0.0, 1.0)}
MATERIAL_SCHEMA = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0, 'mechanical_loss_factor': 0.0,
                   'mu_dc_xx': 1.0, 'mu_dc_yy': 1.0, 'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0}

FIELD_INFOS = {info.name: info for info in (
    FieldInfo('u_abs', 'Vibration amplitude |u|', unit='m', cmap='viridis', primary=True),
    FieldInfo('u_x', 'Displacement x (axisymmetric: r), real part', unit='m', signed=True, cmap='RdBu_r',
              parity='polar_x'),
    FieldInfo('u_y', 'Displacement y (axisymmetric: z), real part', unit='m', signed=True, cmap='RdBu_r',
              parity='polar_y'),
    FieldInfo('u_x_im', 'Displacement x, imaginary part', unit='m', signed=True, cmap='RdBu_r', parity='polar_x'),
    FieldInfo('u_y_im', 'Displacement y, imaginary part', unit='m', signed=True, cmap='RdBu_r', parity='polar_y'),
    FieldInfo('A', 'Magnetic vector potential (z; axisymmetric: phi), real part', unit='T m', signed=True,
              cmap='RdBu_r', parity='polar_z'),
    FieldInfo('B_abs', 'Small-signal flux density amplitude', unit='T', cmap='viridis'),
    FieldInfo('B_x', 'Small-signal flux density x (axisymmetric: r), real part', unit='T', signed=True,
              cmap='RdBu_r', parity='axial_x'),
    FieldInfo('B_y', 'Small-signal flux density y (axisymmetric: z), real part', unit='T', signed=True,
              cmap='RdBu_r', parity='axial_y'),
    FieldInfo('bias_u_x', 'Bias displacement x (axisymmetric: r)', unit='m', signed=True, cmap='RdBu_r',
              parity='polar_x'),
    FieldInfo('bias_u_y', 'Bias displacement y (axisymmetric: z)', unit='m', signed=True, cmap='RdBu_r',
              parity='polar_y'),
    FieldInfo('bias_B_abs', 'Bias flux density magnitude', unit='T', cmap='viridis'),
    FieldInfo('bias_B_x', 'Bias flux density x (axisymmetric: r)', unit='T', signed=True, cmap='RdBu_r',
              parity='axial_x'),
    FieldInfo('bias_B_y', 'Bias flux density y (axisymmetric: z)', unit='T', signed=True, cmap='RdBu_r',
              parity='axial_y'),
    FieldInfo('bias_H_x', 'Bias magnetic field x (axisymmetric: r)', unit='A/m', signed=True, cmap='RdBu_r',
              parity='axial_x'),
    FieldInfo('bias_H_y', 'Bias magnetic field y (axisymmetric: z)', unit='A/m', signed=True, cmap='RdBu_r',
              parity='axial_y'),
    FieldInfo('bias_stress_xx', 'Bias stress xx (axisymmetric: rr)', unit='Pa', signed=True, cmap='RdBu_r',
              parity='even'),
    FieldInfo('bias_stress_yy', 'Bias stress yy (axisymmetric: zz)', unit='Pa', signed=True, cmap='RdBu_r',
              parity='even'),
    FieldInfo('bias_stress_zz', 'Bias stress zz (out of plane; axisymmetric: hoop)', unit='Pa', signed=True,
              cmap='RdBu_r', parity='even'),
    FieldInfo('bias_stress_xy', 'Bias shear stress xy (axisymmetric: rz)', unit='Pa', signed=True, cmap='RdBu_r',
              parity='axial_z'),
)}
_NODAL_FIELDS = {'u_x': (0, 'real'), 'u_y': (1, 'real'), 'u_x_im': (0, 'imag'), 'u_y_im': (1, 'imag'),
                 'A': (2, 'real'), 'bias_u_x': (0, 'bias'), 'bias_u_y': (1, 'bias')}


@dataclass(eq=False)
class VibrationProbe:
    name: str
    node: int
    quantity: str
    record: HarmonicProbeRecord


@dataclass(eq=False)
class BiasProbe:
    name: str
    node: int


@dataclass(eq=False)
class TwoToneMixing:
    """Mixing feature: point node, tone frequencies [Hz] and the latest table rows (None before a stationary solve)."""
    name: str
    node: int
    frequency_1: float
    frequency_2: float
    rows: list = None


@dataclass(frozen=True, eq=False)
class VibrationResonance:
    """One undamped coupled mode: frequency [Hz], angular frequency, full system vector (peak |u| = 1 m)."""
    frequency: float
    omega: float
    vector: np.ndarray

    def text(self) -> str:
        return f'f = {self.frequency:.6g} Hz'


@dataclass(frozen=True, eq=False)
class VibrationEigenSolve:
    resonances: list
    info: dict

    def summary(self) -> str:
        info = self.info
        return (f"{len(self.resonances)} of {info['n_requested']} coupled magneto-elastic modes nearest "
                f"{info['target_frequency']:.6g} Hz: {info['n_free']:,} free unknowns ({info['n_mechanical']:,} "
                f"mechanical), shift-invert ARPACK on the magnetically condensed pencil, {info['eigen_seconds']:.3g} s")


class MagnetostrictiveVibrationPhysics(VibrationStudies, PhysicsSolver):
    """Coupled magnetostrictive small-signal solver (module header) on the window elements of a TriangleDomain."""

    type_label = TYPE_NAME
    material_schema = dict(MATERIAL_SCHEMA)
    tones = TONES

    def __init__(self, domain, *, axisymmetric=False, discretization='quadratic', thickness=1.0, frequency=0.0,
                 target_frequency=0.0, rayleigh_alpha=0.0, rayleigh_beta=0.0, nonlinear_tolerance=1e-10,
                 nonlinear_max_iterations=30, blocked_impedance=True, linear_solver=None):
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{TYPE_NAME} needs a triangle mesh, got {domain.grid_kind}')
        if discretization not in DISCRETIZATIONS:
            raise ValueError(f"{TYPE_NAME}: discretization must be one of {', '.join(DISCRETIZATIONS)}, got "
                             f'{discretization!r}')
        self._check_settings((('thickness', thickness), ('nonlinear_tolerance', nonlinear_tolerance)),
                             (('frequency', frequency), ('target_frequency', target_frequency),
                              ('rayleigh_alpha', rayleigh_alpha), ('rayleigh_beta', rayleigh_beta)))
        if linear_solver is None:
            raise ValueError(f"{TYPE_NAME}: the 'linear' solver role runtime is required (the build hands it over)")
        self.axisymmetric = bool(axisymmetric)
        self.order = DISCRETIZATIONS[discretization]
        self.thickness = float(thickness)
        self.frequency = float(frequency)
        self.target_frequency = float(target_frequency)
        self.rayleigh_alpha = float(rayleigh_alpha)
        self.rayleigh_beta = float(rayleigh_beta)
        self.nonlinear_tolerance = float(nonlinear_tolerance)
        self.nonlinear_max_iterations = int(nonlinear_max_iterations)
        self.blocked_impedance = bool(blocked_impedance)
        self.linear_solver = linear_solver
        self.prepare(domain)

    def _label(self) -> str:
        return f"{TYPE_NAME} '{self.name}'"

    # --- PhysicsSolver contract ---------------------------------------------
    def prepare(self, domain) -> None:
        self.domain = domain
        domain.materials.add_properties(self.material_schema)
        mesh = domain.mesh
        window = np.asarray(to_host(domain.window_elements()), dtype=bool).reshape(-1)
        self._window = window
        self.system = VibrationSystem(mesh, np.flatnonzero(window), self.order, self.axisymmetric, self.thickness,
                                      self._label())
        self._reset_studies()
        self._magnetic_held = False      # a feature holds A somewhere (gauge of the planar A)
        self.mixings = []
        self.mirror_faces = {}           # model mirror planes {face: sign} (set_mirror_faces)
        self._symmetry_faces = set()     # outer faces of this physics' symmetry features
        self.eigen_solve = None
        self._full_map = None
        self._element_map = None
        self.n_eigen_solves = self.n_mixing_solves = 0

    def finalize(self) -> None:
        """Material laws per element group, the axis rule (axisymmetric), the void-solid and gauge holds, coil
        linkages and mirror factors; the bias is solved by the first study call."""
        self._set_laws()
        system = self.system
        dofs = system.dofs
        points = dofs.dof_points()
        if self.axisymmetric:   # A_phi = 0 and u_r = 0 on r = 0
            axis = np.flatnonzero(points[:, 0] <= system.axis_tolerance)
            self._hold(system.a_index(axis), 0.0)
            self._hold(system.u_index(axis, 0), 0.0)
        solid = self._material_values('youngs_modulus') > 0.0
        touched = np.zeros(system.n_scalar, dtype=bool)
        touched[dofs.element_dofs[solid[dofs.elements]].ravel()] = True
        void = np.flatnonzero(~touched)
        self._hold(system.u_index(void, 0), 0.0)
        self._hold(system.u_index(void, 1), 0.0)
        if not solid[dofs.elements].any():
            raise ValueError(f'{self._label()}: no window element has youngs_modulus > 0 (nothing vibrates)')
        if not self.axisymmetric and not self._magnetic_held:
            if (self._material_values('sigma_dc_xx')[dofs.elements] > 0.0).any():
                raise ValueError(f'{self._label()}: a conducting material (sigma_dc > 0) in a planar model needs a '
                                 'magnetic_insulation or magnetic_potential face: with natural faces alone the '
                                 'constant part of A (an applied E_z = -j omega A in every conductor) is undetermined')
            self._hold(system.a_index([0]), 0.0)   # gauge anchor: B does not depend on it
        sigma_xx, sigma_yy = self._material_values('sigma_dc_xx'), self._material_values('sigma_dc_yy')
        if not np.allclose(sigma_xx[dofs.elements], sigma_yy[dofs.elements], rtol=1e-6, atol=0.0):
            raise ValueError(f'{self._label()}: sigma_dc_xx must equal sigma_dc_yy (the eddy current flows along z / '
                             'phi: one conductivity)')
        for face, sign in self.mirror_faces.items():
            if sign != 1 or face not in self._symmetry_faces:
                raise ValueError(f'{self._label()}: the model mirrors on {face} (sign {sign}); this physics supports '
                                 'even mirror planes only, through its own symmetry feature on that face (u_n = 0, '
                                 'n x H = 0)')
        for face in self._symmetry_faces:
            if face not in self.mirror_faces:
                raise ValueError(f'{self._label()}: symmetry face {face} is no model mirror plane (internal: '
                                 'core.mirror MIRROR_FEATURES)')
        measures = system.element_measures()
        for coil in self.coils:
            if not coil.elements[dofs.elements].any():
                raise ValueError(f"{self._label()}: coil '{coil.name}' covers no window element")
            coil.area = float(self._plain_areas()[coil.elements].sum())
            coil.linkage = system.domain_load(coil.elements, coil.turns / coil.area)
            coil.mirror_factor = 2.0 ** sum(self._reaches_face(coil.elements, face) for face in self.mirror_faces)
            if not measures[coil.elements].sum() > 0.0:
                raise ValueError(f"{self._label()}: coil '{coil.name}' has no volume")
            self._load_bias[system.a_index(np.arange(system.n_scalar))] += coil.current_bias * coil.linkage
            self._load_ac[TONES.index(coil.tone), system.a_index(np.arange(system.n_scalar))] += (
                coil.current * coil.linkage)
        self._finalized = True

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self):
        if self.selected_resonance is not None:
            return (f'resonance {self.selected_resonance}: '
                    f'{self.eigen_solve.resonances[self.selected_resonance - 1].text()}')
        return self._shown_label

    def work_counters(self) -> dict:
        return {**super().work_counters(), 'eigen_solves': self.n_eigen_solves, 'mixing_solves': self.n_mixing_solves}

    # --- features --------------------------------------------------------------
    def _hold(self, indices, bias, ac=0.0, tone='all'):
        """Hold system indices at a bias value and a small-signal phasor of `tone` (later holds win)."""
        indices = np.asarray(indices, dtype=np.int64)
        self._held[indices] = True
        self._held_bias[indices] = bias
        self._held_ac[:, indices] = 0.0
        self._held_ac[TONES.index(tone), indices] = ac
        self._invalidate_bias()

    def _face_dofs(self, edges) -> np.ndarray:
        return self.system.dofs.edge_dofs(np.asarray(edges, dtype=np.int64))

    def _check_tone(self, tone):
        if tone not in TONES:
            raise ValueError(f"{self._label()}: tone must be one of {', '.join(TONES)}, got {tone!r}")

    def set_mirror_faces(self, faces) -> None:
        """Model mirror planes {face: sign} (core.mirror.mirror_faces with this physics' signs): each must be one of
        this physics' symmetry faces (checked at finalize); coils reaching one count their image in series."""
        self.mirror_faces = dict(faces)

    def add_coil(self, name, element_mask, turns, current_bias, current, phase_deg, tone='all', drive='current',
                 voltage=0.0, resistance=0.0) -> VibrationCoil:
        """A coil; drive 'current' prescribes `current` (voltage and resistance unused), 'voltage' the source `voltage`
        in series with `resistance` (current unused)."""
        self._check_tone(tone)
        mask = np.asarray(element_mask, dtype=bool).reshape(-1) & self._window
        current, voltage, resistance = self._coil_drive(name, turns, current, phase_deg, drive, voltage, resistance)
        return self._register_coil(VibrationCoil(name, mask, float(turns), 0.0, float(current_bias), current, tone,
                                                 drive, voltage, resistance))

    def add_magnetic_insulation(self, edges) -> None:
        self._hold(self.system.a_index(self._face_dofs(edges)), 0.0)
        self._magnetic_held = True

    def add_magnetic_potential(self, edges, potential_bias, potential, phase_deg, tone='all') -> None:
        self._check_tone(tone)
        phasor = complex(float(potential) * np.exp(1j * math.radians(float(phase_deg))))
        self._hold(self.system.a_index(self._face_dofs(edges)), float(potential_bias), phasor, tone)
        self._magnetic_held = True

    def add_magnetic_field(self, face, edges, field_bias, field, phase_deg, tone='all') -> None:
        """Applied tangential H on an outer face: the natural load -s int N (n x H)_z dS (module vibration_system)."""
        self._check_tone(tone)
        if face not in _FACE_NORMALS:
            raise ValueError(f'{self._label()}: magnetic_field acts on outer faces only, got {face!r}')
        if face in self.mirror_faces:
            raise ValueError(f'{self._label()}: magnetic_field on the mirror plane {face} (a symmetry face holds n x H '
                             '= 0; an applied field there has no mirror image)')
        nx, ny = _FACE_NORMALS[face]
        sign = -1.0 if self.axisymmetric else 1.0
        shape = self.system.edge_load(edges, 1.0)
        index = self.system.a_index(np.arange(self.system.n_scalar))
        bias = float(nx * field_bias[1] - ny * field_bias[0])
        phasor = complex(nx * field[1] - ny * field[0]) * np.exp(1j * math.radians(float(phase_deg)))
        self._load_bias[index] -= sign * bias * shape
        self._load_ac[TONES.index(tone), index] -= sign * phasor * shape
        self._invalidate_bias()

    def add_fixed(self, edges) -> None:
        dofs = self._face_dofs(edges)
        self._hold(self.system.u_index(dofs, 0), 0.0)
        self._hold(self.system.u_index(dofs, 1), 0.0)

    def add_roller(self, face, edges) -> None:
        if face not in _FACE_NORMALS:
            raise ValueError(f'{self._label()}: roller acts on outer faces only, got {face!r}')
        self._hold(self.system.u_index(self._face_dofs(edges), 0 if face[0] == 'x' else 1), 0.0)

    def add_symmetry(self, face, edges) -> None:
        """Mirror plane: u_n = 0 (roller) and the natural magnetic face n x H = 0 (A even); coils reaching it count
        their image in series."""
        self.add_roller(face, edges)
        self._symmetry_faces.add(face)

    def add_boundary_load(self, edges, traction_bias, traction, phase_deg, tone='all') -> None:
        self._check_tone(tone)
        shape = self.system.edge_load(edges, 1.0)
        phase = np.exp(1j * math.radians(float(phase_deg)))
        for component in (0, 1):
            index = self.system.u_index(np.arange(self.system.n_scalar), component)
            self._load_bias[index] += float(traction_bias[component]) * shape
            self._load_ac[TONES.index(tone), index] += complex(traction[component]) * phase * shape
        self._invalidate_bias()

    def add_probe(self, name, node, quantity) -> VibrationProbe:
        if quantity not in PROBE_QUANTITIES:
            raise ValueError(f"{self._label()}: probe quantity must be one of {', '.join(PROBE_QUANTITIES)}, got "
                             f'{quantity!r}')
        probe = VibrationProbe(name, int(node), quantity,
                               HarmonicProbeRecord(quantity, unit=PROBE_UNITS[quantity], label=f'{name} {quantity}'))
        self.probes.append(probe)
        return probe

    def add_bias_probe(self, name, node) -> BiasProbe:
        probe = BiasProbe(name, int(node))
        self.bias_probes.append(probe)
        return probe

    def add_mixing(self, name, node, frequency_1, frequency_2) -> TwoToneMixing:
        for label, value in (('frequency_1', frequency_1), ('frequency_2', frequency_2)):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f"{self._label()}: two_tone_mixing '{name}' needs {label} > 0 Hz, got {value!r}")
        mixing = TwoToneMixing(name, int(node), float(frequency_1), float(frequency_2))
        self.mixings.append(mixing)
        return mixing

    # --- materials ---------------------------------------------------------------
    def _plain_areas(self) -> np.ndarray:
        mesh = self.domain.mesh
        corners = mesh.points[mesh.triangles[:, :3]]
        edge_a, edge_b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        return 0.5 * np.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])

    def _reaches_face(self, element_mask, face) -> bool:
        mesh = self.domain.mesh
        edges = window_face_edges(mesh, face)
        owners = mesh.edge_elements[edges]
        owners = owners[owners >= 0]
        return bool(element_mask[owners].any())

    # --- hooks of VibrationStudies ----------------------------------------------
    def _newton_system(self, x, loads, free) -> tuple:
        residual, tangent = self.system.residual_and_tangent(x, loads)
        return residual, tangent[free][:, free].tocsr()

    def _linearised_operator(self, x) -> tuple:
        tangent = self.system.bias_tangent(x, self._material_values('mechanical_loss_factor'),
                                           self._material_values('rho'), self._material_values('sigma_dc_xx'))
        parts = (tangent.elastic, tangent.elastic_loss, tangent.coupling, tangent.magnetic, tangent.inertia,
                 tangent.eddy)
        free, held = np.flatnonzero(~self._held), np.flatnonzero(self._held)
        return (free, held, tuple(part[free][:, free].tocsr() for part in parts),
                tuple(part[free][:, held].tocsr() for part in parts))

    def _state_norms(self, x) -> tuple:
        n = self.system.n_vector
        return np.linalg.norm(x[:n]), np.linalg.norm(x[n:])

    def _window_mirror_factor(self) -> float:
        return 2.0 ** len(self.mirror_faces)

    def _probe_value(self, x, omega, probe) -> complex:
        values = self.system.node_values(x, probe.node)
        if probe.quantity.startswith('velocity_'):
            return complex(1j * omega * values['u_' + probe.quantity[-1]])
        return complex(values[probe.quantity])

    def _stationary_extras(self) -> None:
        for mixing in self.mixings:
            self.solve_mixing(mixing)

    # --- two-tone mixing -----------------------------------------------------------
    def solve_mixing(self, mixing) -> list:
        """First-order states of tone 1 ('all' + 'tone_1' drives at frequency_1) and tone 2, the second-order
        products (module header) solved on K(omega_s) with every voltage source at 0; rows [product, frequency, u_x,
        u_y, B_x, B_y re / im at the node, per coil its induced voltage and, voltage-driven, its current re / im]."""
        self._ensure_bias()
        f1, f2 = mixing.frequency_1, mixing.frequency_2
        w1, w2 = 2.0 * math.pi * f1, 2.0 * math.pi * f2
        x1, currents1 = self._solve_harmonic(w1, *self._drive((0, 1)))
        x2, currents2 = self._solve_harmonic(w2, *self._drive((0, 2)))
        bias = self._bias
        source = self.system.second_order_source
        zero = np.zeros(self.system.n_unknowns, dtype=np.complex128)
        no_voltages = np.zeros(len(self._voltage_coils), dtype=np.complex128)
        if f1 >= f2:
            difference = 0.5 * source(bias, x1, np.conj(x2))
        else:
            difference = 0.5 * source(bias, x2, np.conj(x1))
        products = {
            'tone_1': (f1, (x1, currents1)), 'tone_2': (f2, (x2, currents2)),
            'sum': (f1 + f2, -0.5 * source(bias, x1, x2)),
            'difference': (abs(f1 - f2), -difference),
            'harmonic_1': (2.0 * f1, -0.25 * source(bias, x1, x1)),
            'harmonic_2': (2.0 * f2, -0.25 * source(bias, x2, x2)),
            'dc': (0.0, -0.25 * (source(bias, x1, np.conj(x1)) + source(bias, x2, np.conj(x2))).real
                   .astype(np.complex128)),
        }
        rows = []
        for product in MIXING_PRODUCTS:
            frequency, value = products[product]
            if product in ('tone_1', 'tone_2'):
                x, currents = value
            else:
                x, currents = self._solve_harmonic(2.0 * math.pi * frequency, value, zero, no_voltages)
                self.n_mixing_solves += 1
            node = self.system.node_values(x, mixing.node)
            row = [product, frequency]
            for quantity in MIXING_QUANTITIES:
                row += [float(np.real(node[quantity])), float(np.imag(node[quantity]))]
            for coil in self.coils:
                voltage = self._coil_voltage(coil, x, 2.0 * math.pi * frequency)
                row += [voltage.real, voltage.imag]
                if coil.loop is not None:
                    row += [float(currents[coil.loop].real), float(currents[coil.loop].imag)]
            rows.append(row)
        mixing.rows = rows
        return rows

    def mixing_columns(self) -> tuple:
        """(columns, units) of a two_tone_mixing table."""
        columns, units = ['product', 'frequency'], ['', 'Hz']
        for quantity in MIXING_QUANTITIES:
            columns += [f'{quantity}_re', f'{quantity}_im']
            units += [PROBE_UNITS[quantity]] * 2
        for coil in self.coils:
            columns += [f'voltage_{coil.name}_re', f'voltage_{coil.name}_im']
            units += ['V', 'V']
            if coil.loop is not None:
                columns += [f'current_{coil.name}_re', f'current_{coil.name}_im']
                units += ['A', 'A']
        return columns, units

    # --- eigenfrequencies ------------------------------------------------------------
    def solve_eigenfrequencies(self, n_resonances):
        """Undamped coupled modes nearest target_frequency: (K - omega^2 M) x = 0 about the bias without eddy currents
        and losses, every coil open (also a voltage-driven one); ARPACK shift-invert on the mechanical unknowns, each
        operator application one solve of the full (u, A) pencil K - sigma M with the A rows' right-hand side 0 (the
        magnetic dofs condensed exactly). Mode 1 shown."""
        import scipy.sparse
        import scipy.sparse.linalg

        self._ensure_bias()
        started = time.perf_counter()
        free = self._operator[0]
        stiffness = _combine(self._operator[2], (1.0, 0.0, 1.0, 1.0, 0.0, 0.0))
        inertia = self._operator[2][4]
        mechanical = np.flatnonzero(free < 2 * self.system.n_scalar)
        count = int(n_resonances)
        if not 1 <= count < mechanical.size - 1:
            raise ValueError(f'{self._label()}: n_resonances must lie in [1, {mechanical.size - 2}], got '
                             f'{n_resonances!r}')
        mass = inertia[mechanical][:, mechanical].tocsc()
        if not np.all(mass.diagonal() > 0.0):
            raise ValueError(f'{self._label()}: an eigenfrequency solve needs rho > 0 on every solid element')
        shift = (2.0 * math.pi * self.target_frequency) ** 2
        pencil = _combine((stiffness, inertia), (1.0, -shift))
        diagonal = np.abs(_combine((stiffness, inertia), (1.0, shift)).diagonal())
        factor = self.linear_solver.factorize_host(pencil, real=True, symmetric=True,
                                                   row_scale=1.0 / np.sqrt(diagonal), scale_superlu=True)

        def solve_full(vector):
            rhs = np.zeros(free.size)
            rhs[mechanical] = vector
            return np.real(factor.solve_host(rhs))

        operator_inverse = scipy.sparse.linalg.LinearOperator((mechanical.size, mechanical.size), dtype=np.float64,
                                                              matvec=lambda vector: solve_full(vector)[mechanical])

        def unused(vector):
            raise RuntimeError('shift-invert eigsh applied A (only OPinv and M are used in that mode)')
        placeholder = scipy.sparse.linalg.LinearOperator((mechanical.size, mechanical.size), dtype=np.float64,
                                                         matvec=unused)
        values, vectors = scipy.sparse.linalg.eigsh(placeholder, k=count, M=mass, sigma=shift, which='LM',
                                                    OPinv=operator_inverse)
        if np.any(values <= 0.0):
            raise ValueError(f'{self._label()}: non-positive omega^2 {values}: a rigid motion the supports leave')
        order = np.argsort(np.abs(values - shift), kind='stable')
        resonances = []
        for index in order:
            omega2 = float(values[index])
            full = np.zeros(self.system.n_unknowns)
            response = solve_full(mass @ vectors[:, index])   # = x / (omega^2 - sigma): its A part completes the mode
            full[free] = (omega2 - shift) * response
            u = full[:2 * self.system.n_scalar]
            peak = int(np.argmax(np.abs(u)))
            full /= u[peak]
            omega = math.sqrt(omega2)
            resonances.append(VibrationResonance(omega / (2.0 * math.pi), omega, full))
        release = getattr(factor, 'release', None)
        if release is not None:
            release()
        self.eigen_solve = VibrationEigenSolve(resonances, {
            'n_requested': count, 'n_free': int(free.size), 'n_mechanical': int(mechanical.size),
            'target_frequency': self.target_frequency, 'eigen_seconds': time.perf_counter() - started,
            'warnings': []})
        self.n_eigen_solves += 1
        self.select_resonance(1)
        return self.eigen_solve

    def select_resonance(self, number):
        if self.eigen_solve is None or not 1 <= int(number) <= len(self.eigen_solve.resonances):
            raise ValueError(f'{self._label()}: no resonance {number}')
        self.selected_resonance = int(number)
        resonance = self.eigen_solve.resonances[number - 1]
        self._show(resonance.vector.astype(np.complex128), resonance.omega, None)

    # --- outputs -----------------------------------------------------------------------
    def _ensure_outputs(self) -> dict:
        """{P0 field: (n_elements,) float64} of the shown phasor and the bias."""
        if self._outputs is None:
            system = self.system
            outputs = {}
            _, flux = system.element_means(self._shown)
            outputs['B_x'], outputs['B_y'] = flux[:, 0].real, flux[:, 1].real
            outputs['B_abs'] = np.sqrt(np.abs(flux[:, 0]) ** 2 + np.abs(flux[:, 1]) ** 2)
            bias = np.zeros(system.n_unknowns) if self._bias is None else self._bias
            _, flux = system.element_means(bias)
            outputs['bias_B_x'], outputs['bias_B_y'] = flux[:, 0], flux[:, 1]
            outputs['bias_B_abs'] = np.hypot(flux[:, 0], flux[:, 1])
            if self._bias is None:
                sigma, field_h = np.zeros((self.domain.mesh.n_elements, 6)), np.zeros((self.domain.mesh.n_elements, 3))
            else:
                sigma, field_h = system.element_law_means(bias)
            outputs['bias_H_x'], outputs['bias_H_y'] = field_h[:, 0], field_h[:, 1]
            for name, row in (('bias_stress_xx', 0), ('bias_stress_yy', 1), ('bias_stress_zz', 2),
                              ('bias_stress_xy', 5)):
                outputs[name] = sigma[:, row]
            self._outputs = outputs
        return self._outputs

    def _nodal(self, values) -> tuple:
        """(full-mesh scalar DofMap, values over its dofs) of window-dof values (0 off the window)."""
        from ...fem.dofs import lagrange_dofs
        if self._full_map is None:
            full = lagrange_dofs(self.domain.mesh, self.order)
            self._full_map = (full, np.searchsorted(full.global_ids, self.system.dofs.global_ids))
        full, positions = self._full_map
        result = np.zeros(full.n_dofs)
        result[positions] = values
        return full, result

    def fem_field(self, component) -> tuple:
        if component not in FIELD_INFOS:
            raise ValueError(f"{self._label()} has no field '{component}'")
        n = self.system.n_scalar
        if component == 'u_abs':
            u = self._shown[:2 * n]
            return self._nodal(np.sqrt(np.abs(u[0::2]) ** 2 + np.abs(u[1::2]) ** 2))
        if component in _NODAL_FIELDS:
            index, part = _NODAL_FIELDS[component]
            if part == 'bias':
                source = np.zeros(self.system.n_unknowns) if self._bias is None else self._bias
            else:
                source = getattr(self._shown, part)
            values = source[2 * n:] if index == 2 else source[:2 * n][index::2]
            return self._nodal(values)
        from ...fem.dofs import lagrange_dofs
        if self._element_map is None:
            self._element_map = lagrange_dofs(self.domain.mesh, 0)
        return self._element_map, self._ensure_outputs()[component]

    def bias_values(self, node) -> dict:
        """Static bias {u_x, u_y, A, B_x, B_y} at a node."""
        self._ensure_bias()
        return {name: float(np.real(value)) for name, value in self.system.node_values(self._bias, node).items()}
