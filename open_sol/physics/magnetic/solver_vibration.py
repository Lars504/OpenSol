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
# nonlinearity: those terms are linear in this model).
# Voltage-driven coils: V = R I + j omega m (l . A) of the unfolded coil (m mirror_factor, l linkage), I unknown and
# entering the A rows as I l. The currents are eliminated (_solve_harmonic): K [x0, Y] = [load, l_k] in one block solve
# on the factor K has anyway, then the small dense S I = V - j omega m l . A0, S = diag(R) + j omega m l^T Y. A bordered
# system would add rows dense over each coil, break the one CSR pattern its parts and refreshed factors share, and carry
# a zero diagonal at R = 0 that the 1 / sqrt|diag| row scaling cannot take.
import math
import time
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.harmonic_probe import HarmonicProbeRecord
from ...core.model_check import model_check_of
from ...core.renderer import FieldInfo
from ...core.solver_base import PhysicsSolver, quasi_static_step
from ...fem.diffusion import window_face_edges
from ...fem.renderer import FEMFieldRenderer
from .vibration_system import LinearMagnetoelasticLaw, VibrationSystem, magnetostrictive_law

TYPE_NAME = 'magnetostrictive_vibration'
DISCRETIZATIONS = {'linear': 1, 'quadratic': 2}
COIL_DRIVES = ('current', 'voltage')     # small-signal drive of a coil (its DC bias is always a current)
SINGULAR_COILS = 1e-12          # the equilibrated coil equations are singular below this smallest singular value
TONES = ('all', 'tone_1', 'tone_2')     # drive feature param 'tone': which mixing tone a small-signal drive belongs to
PROBE_QUANTITIES = ('u_x', 'u_y', 'velocity_x', 'velocity_y', 'B_x', 'B_y', 'A')
PROBE_UNITS = {'u_x': 'm', 'u_y': 'm', 'velocity_x': 'm/s', 'velocity_y': 'm/s', 'B_x': 'T', 'B_y': 'T', 'A': 'T m'}
MIXING_PRODUCTS = ('tone_1', 'tone_2', 'sum', 'difference', 'harmonic_1', 'harmonic_2', 'dc')
MIXING_QUANTITIES = ('u_x', 'u_y', 'B_x', 'B_y')
LINE_SEARCH_HALVINGS = 10       # Newton step halvings before the bias solve gives up
_FACE_NORMALS = {'x_lo': (-1.0, 0.0), 'x_hi': (1.0, 0.0), 'y_lo': (0.0, -1.0), 'y_hi': (0.0, 1.0)}
# magnetostriction material values: any non-zero entry makes an element group magnetostrictive (law of Phase 2)
MAGNETOSTRICTION_ARRAYS = ('magnetostriction', 'lambda_100', 'lambda_111')
MATERIAL_SCHEMA = {'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0, 'mechanical_loss_factor': 0.0,
                   'mu_dc_xx': 1.0, 'mu_dc_yy': 1.0, 'sigma_dc_xx': 0.0, 'sigma_dc_yy': 0.0}
OPTIONAL_ARRAYS = ('saturation_polarization',) + MAGNETOSTRICTION_ARRAYS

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
class VibrationCoil:
    """A stranded coil: window element mask, turns, x-y (r-z) area [m^2], DC bias current and small-signal drive
    phasor (drive 'current': current [A]; 'voltage': voltage [V] behind the series resistance [Ohm], both of the
    unfolded coil, current unused), tone, the scalar-dof linkage vector g (int N turns / area dV: flux linkage = g . A,
    load = I g), mirror_factor (2 per model mirror plane it reaches: its image in series), the harmonic record of Z,
    Z_blocked, Z_motional and, voltage-driven, its position among the voltage-driven coils and the record of its
    solved current."""
    name: str
    elements: np.ndarray
    turns: float
    area: float
    current_bias: float
    current: complex
    tone: str
    drive: str = 'current'
    voltage: complex = 0j
    resistance: float = 0.0
    linkage: np.ndarray = None
    mirror_factor: float = 1.0
    record: HarmonicProbeRecord = None
    bias_flux_linkage: float = math.nan
    loop: int = None
    current_record: HarmonicProbeRecord = None

    @property
    def driven(self) -> bool:
        return (self.voltage if self.drive == 'voltage' else self.current) != 0.0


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


class MagnetostrictiveVibrationPhysics(PhysicsSolver):
    """Coupled magnetostrictive small-signal solver (module header) on the window elements of a TriangleDomain."""

    type_label = TYPE_NAME
    material_schema = dict(MATERIAL_SCHEMA)

    def __init__(self, domain, *, axisymmetric=False, discretization='quadratic', thickness=1.0, frequency=0.0,
                 target_frequency=0.0, rayleigh_alpha=0.0, rayleigh_beta=0.0, nonlinear_tolerance=1e-10,
                 nonlinear_max_iterations=30, blocked_impedance=True, linear_solver=None):
        if domain.grid_kind != TRIANGLE_MESH:
            raise ValueError(f'{TYPE_NAME} needs a triangle mesh, got {domain.grid_kind}')
        if discretization not in DISCRETIZATIONS:
            raise ValueError(f"{TYPE_NAME}: discretization must be one of {', '.join(DISCRETIZATIONS)}, got "
                             f'{discretization!r}')
        for label, value in (('thickness', thickness), ('nonlinear_tolerance', nonlinear_tolerance)):
            if not (math.isfinite(float(value)) and float(value) > 0.0):
                raise ValueError(f'{TYPE_NAME}: {label} must be finite and > 0, got {value!r}')
        for label, value in (('frequency', frequency), ('target_frequency', target_frequency),
                             ('rayleigh_alpha', rayleigh_alpha), ('rayleigh_beta', rayleigh_beta)):
            if not (math.isfinite(float(value)) and float(value) >= 0.0):
                raise ValueError(f'{TYPE_NAME}: {label} must be finite and >= 0, got {value!r}')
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
        n = self.system.n_unknowns
        self._held = np.zeros(n, dtype=bool)
        self._held_bias = np.zeros(n)
        self._held_ac = np.zeros((len(TONES), n), dtype=np.complex128)
        self._load_bias = np.zeros(n)
        self._load_ac = np.zeros((len(TONES), n), dtype=np.complex128)
        self._magnetic_held = False      # a feature holds A somewhere (gauge of the planar A)
        self.coils = []
        self._voltage_coils = []         # the coils of drive 'voltage' (VibrationCoil.loop indexes them)
        self.probes = []
        self.bias_probes = []
        self.mixings = []
        self.mirror_faces = {}           # model mirror planes {face: sign} (set_mirror_faces)
        self._symmetry_faces = set()     # outer faces of this physics' symmetry features
        self.eigen_solve = None
        self.selected_resonance = None
        self._bias = None                # converged bias system vector (host float64)
        self._stationary_solved = False
        self._bias_tangent = None        # vibration_system.BiasTangent at the bias
        self._operator = None            # (free, held) restricted BiasTangent parts, built with the bias
        self._factor = None
        self._blocked_factor = None
        self._shown = np.zeros(n, dtype=np.complex128)
        self._shown_omega = 0.0
        self._shown_label = None
        self._outputs = None
        self._full_map = None
        self._element_map = None
        self._finalized = False
        self.n_bias_solves = self.n_newton_iterations = self.n_harmonic_solves = self.n_eigen_solves = 0
        self.n_mixing_solves = 0
        self.runtime_warnings = []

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
        solid = self._element_values('youngs_modulus') > 0.0
        touched = np.zeros(system.n_scalar, dtype=bool)
        touched[dofs.element_dofs[solid[dofs.elements]].ravel()] = True
        void = np.flatnonzero(~touched)
        self._hold(system.u_index(void, 0), 0.0)
        self._hold(system.u_index(void, 1), 0.0)
        if not solid[dofs.elements].any():
            raise ValueError(f'{self._label()}: no window element has youngs_modulus > 0 (nothing vibrates)')
        if not self.axisymmetric and not self._magnetic_held:
            if (self._element_values('sigma_dc_xx')[dofs.elements] > 0.0).any():
                raise ValueError(f'{self._label()}: a conducting material (sigma_dc > 0) in a planar model needs a '
                                 'magnetic_insulation or magnetic_potential face: with natural faces alone the '
                                 'constant part of A (an applied E_z = -j omega A in every conductor) is undetermined')
            self._hold(system.a_index([0]), 0.0)   # gauge anchor: B does not depend on it
        sigma_xx, sigma_yy = self._element_values('sigma_dc_xx'), self._element_values('sigma_dc_yy')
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

    def materials_changed(self, names) -> None:
        if set(names) & (set(MATERIAL_SCHEMA) | set(OPTIONAL_ARRAYS)):
            if self._finalized:
                self._set_laws()
            self._invalidate_bias()

    def dt_limit(self) -> float:
        return math.inf

    def state(self) -> dict:
        return {}

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Stationary: the bias, then (frequency > 0) the first-order response at the frequency setting and every
        two_tone_mixing feature; probes recorded."""
        quasi_static_step(t, dt, not self._stationary_solved, self._stationary_solve, self._record_probes)

    def renderer(self):
        return FEMFieldRenderer(self, self.name, FIELD_INFOS, self._time_label)

    def _time_label(self):
        if self.selected_resonance is not None:
            return (f'resonance {self.selected_resonance}: '
                    f'{self.eigen_solve.resonances[self.selected_resonance - 1].text()}')
        return self._shown_label

    def work_counters(self) -> dict:
        return {'bias_solves': self.n_bias_solves, 'newton_iterations': self.n_newton_iterations,
                'harmonic_solves': self.n_harmonic_solves, 'eigen_solves': self.n_eigen_solves,
                'mixing_solves': self.n_mixing_solves}

    def scalars(self) -> dict:
        """bias_energy [J] (the free energy int psi dV of the bias, x the mirror images; planar per thickness)."""
        if self._bias is None:
            return {}
        return {'bias_energy': self._bias_energy()}

    def solution_state(self, materials=False) -> dict:
        """SolutionStateSolver: the shown phasor (the bias stays live)."""
        return {'shown': self._shown.copy(), 'omega': self._shown_omega, 'label': self._shown_label}

    def restore_solution(self, state) -> None:
        if not state:
            return
        self.selected_resonance = None
        self._show(state['shown'], state['omega'], state['label'])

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
        if drive not in COIL_DRIVES:
            raise ValueError(f"{self._label()}: coil '{name}': drive must be one of {', '.join(COIL_DRIVES)}, got "
                             f'{drive!r}')
        mask = np.asarray(element_mask, dtype=bool).reshape(-1) & self._window
        if not (math.isfinite(float(turns)) and float(turns) > 0.0):
            raise ValueError(f"{self._label()}: coil '{name}' needs turns > 0, got {turns!r}")
        phase = np.exp(1j * math.radians(float(phase_deg)))
        by_voltage = drive == 'voltage'
        if by_voltage and not (math.isfinite(float(resistance)) and float(resistance) >= 0.0):
            raise ValueError(f"{self._label()}: coil '{name}' needs a finite resistance >= 0, got {resistance!r}")
        coil = VibrationCoil(name, mask, float(turns), 0.0, float(current_bias),
                             0j if by_voltage else complex(float(current) * phase), tone, drive,
                             complex(float(voltage) * phase) if by_voltage else 0j,
                             float(resistance) if by_voltage else 0.0,
                             record=HarmonicProbeRecord(('impedance', 'impedance_blocked', 'motional_impedance'),
                                                        unit='Ohm', label=f'{name} impedance'))
        if by_voltage:
            coil.loop = len(self._voltage_coils)
            coil.current_record = HarmonicProbeRecord('current', unit='A', label=f'{name} current')
            self._voltage_coils.append(coil)
        self.coils.append(coil)
        self._invalidate_bias()
        return coil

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
    def _element_values(self, name) -> np.ndarray:
        """Host float64 per-element values of a material array (0 for an unallocated optional one)."""
        materials = self.domain.materials
        if name not in materials.property_names():
            return np.zeros(self.domain.mesh.n_elements)
        return np.asarray(to_host(materials.device_array(name)), dtype=np.float64).reshape(-1)

    def _plain_areas(self) -> np.ndarray:
        mesh = self.domain.mesh
        corners = mesh.points[mesh.triangles[:, :3]]
        edge_a, edge_b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        return 0.5 * np.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])

    def _set_laws(self) -> None:
        """One law per distinct material tuple of the window elements: LinearMagnetoelasticLaw where every
        magnetostriction value is 0, else vibration_system.magnetostrictive_law (isotropic: magnetostriction;
        cubic along the model axes: lambda_100 / lambda_111; axisymmetric refused, overridable)."""
        names = ('youngs_modulus', 'poisson_ratio', 'mu_dc_xx', 'mu_dc_yy', 'saturation_polarization',
                 *MAGNETOSTRICTION_ARRAYS)
        columns = np.stack([self._element_values(name) for name in names], axis=1)
        elements = np.flatnonzero(self._window)
        unique, inverse = np.unique(columns[elements], axis=0, return_inverse=True)
        laws = []
        for row in unique:
            values = dict(zip(names, (float(value) for value in row)))
            lambda_s, lambda_100, lambda_111 = (values[name] for name in MAGNETOSTRICTION_ARRAYS)
            if lambda_s == 0.0 and lambda_100 == 0.0 and lambda_111 == 0.0:
                laws.append(LinearMagnetoelasticLaw(values['youngs_modulus'], values['poisson_ratio'],
                                                    values['mu_dc_xx'], values['mu_dc_yy']))
                continue
            if values['mu_dc_xx'] != values['mu_dc_yy']:
                raise ValueError(f'{self._label()}: a magnetostrictive material needs mu_dc_xx = mu_dc_yy (isotropic '
                                 f"initial permeability), got {values['mu_dc_xx']} / {values['mu_dc_yy']}")
            if not values['youngs_modulus'] > 0.0:
                raise ValueError(f'{self._label()}: a magnetostrictive material needs youngs_modulus > 0')
            cubic = lambda_100 != 0.0 or lambda_111 != 0.0
            if cubic and lambda_s != 0.0:
                raise ValueError(f'{self._label()}: set either magnetostriction (isotropic) or lambda_100 / '
                                 '_111 (cubic), not both, in one material')
            if cubic and self.axisymmetric:
                model_check_of(self.domain).refuse(
                    f'{self._label()}: a cubic magnetostrictive crystal has no axisymmetric form (its axes do not turn '
                    'with phi): use the isotropic magnetostriction',
                    'the crystal axes follow r, z and phi around the ring: a radial texture, not one crystal')
            laws.append(magnetostrictive_law(
                values['youngs_modulus'], values['poisson_ratio'], values['mu_dc_xx'],
                values['saturation_polarization'], magnetostriction=None if cubic else lambda_s,
                magnetostriction_100=lambda_100 if cubic else None, magnetostriction_111=lambda_111 if cubic else None))
        index = np.full(self.domain.mesh.n_elements, -1, dtype=np.int64)
        index[elements] = inverse.reshape(-1)
        self.system.set_laws(laws, index)
        self._linear = all(getattr(law, 'linear', False) for law in laws)

    def _reaches_face(self, element_mask, face) -> bool:
        mesh = self.domain.mesh
        edges = window_face_edges(mesh, face)
        owners = mesh.edge_elements[edges]
        owners = owners[owners >= 0]
        return bool(element_mask[owners].any())

    # --- bias ------------------------------------------------------------------
    def _invalidate_bias(self) -> None:
        self._bias = None
        self._bias_tangent = None
        self._operator = None
        self._stationary_solved = False

    def _scaled_norm(self, residual, scale) -> float:
        return float(np.linalg.norm(residual * scale))

    def solve_bias(self) -> str:
        """Newton on the static coupled problem (energy-consistent tangent, residual-norm line search on the
        diagonally scaled residual); converged when the u and A parts of the step are each <= nonlinear_tolerance x
        their state (a linear model: one solve); else refused, overridable (the last iterate). Builds the bias
        tangent. -> log text."""
        if not self._finalized:
            raise RuntimeError(f'{self._label()}: not finalized')
        started = time.perf_counter()
        system = self.system
        free = np.flatnonzero(~self._held)
        x = np.zeros(system.n_unknowns)
        x[self._held] = self._held_bias[self._held]
        loads = self._load_bias
        parts = (np.arange(2 * system.n_scalar), np.arange(2 * system.n_scalar, system.n_unknowns))
        iterations, converged, reference = 0, False, None
        while iterations < self.nonlinear_max_iterations:
            residual, tangent = system.residual_and_tangent(x, loads)
            restricted = tangent[free][:, free].tocsr()
            diagonal = np.abs(restricted.diagonal())
            if not np.all(diagonal > 0.0):
                raise ValueError(f'{self._label()}: the bias tangent has a zero diagonal entry (an unsupported or '
                                 'disconnected part)')
            scale = 1.0 / np.sqrt(diagonal)
            factor = self.linear_solver.factorize_host(restricted, real=True, symmetric=True, row_scale=scale,
                                                       scale_superlu=True)
            step = -np.real(factor.solve_host(residual[free]))
            release = getattr(factor, 'release', None)
            if release is not None:
                release()
            iterations += 1
            if self._linear:
                x[free] += step
                converged = True
                break
            norm0 = self._scaled_norm(residual[free], scale)
            if reference is None:
                reference = norm0
            length, trial_norm = 1.0, norm0
            for _ in range(LINE_SEARCH_HALVINGS):
                trial = x.copy()
                trial[free] += length * step
                trial_norm = self._scaled_norm(system.residual(trial, loads)[free], scale)
                if norm0 == 0.0 or trial_norm <= (1.0 - 1e-4 * length) * norm0:
                    break
                length *= 0.5
            x[free] += length * step
            full_step = np.zeros(system.n_unknowns)
            full_step[free] = length * step
            # converged: each part's step small against its state, or the scaled residual small against the first
            if trial_norm <= self.nonlinear_tolerance * reference or all(
                    np.linalg.norm(full_step[part]) <= self.nonlinear_tolerance * np.linalg.norm(x[part])
                    for part in parts):
                converged = True
                break
        self.n_newton_iterations += iterations
        if not converged:
            message = (f'{self._label()}: the bias Newton loop did not converge in {iterations} iterations (raise '
                       'nonlinear_max_iterations, or lower the bias: the law may be near saturation)')
            if not np.isfinite(x).all():
                raise ValueError(f'{message}; its last iterate is not finite')
            model_check_of(self.domain).refuse(
                message, 'the last iterate is taken as the bias: vibrations, resonances, impedances and mixing '
                         'products are linearised about a state that is not in equilibrium',
                key=f'{self._label()}: bias Newton loop')
        self._bias = x
        self._bias_tangent = system.bias_tangent(x, self._element_values('mechanical_loss_factor'),
                                                 self._element_values('rho'), self._element_values('sigma_dc_xx'))
        held = np.flatnonzero(self._held)
        self._operator = (free, held, tuple(part[free][:, free].tocsr() for part in self._parts()),
                          tuple(part[free][:, held].tocsr() for part in self._parts()))
        self.n_bias_solves += 1
        self._outputs = None
        for coil in self.coils:
            coil.bias_flux_linkage = coil.mirror_factor * float(coil.linkage @ x[system.a_index(np.arange(
                system.n_scalar))])
        return (f'bias: {iterations} Newton iteration(s), {free.size:,} free unknowns, '
                f'{time.perf_counter() - started:.3g} s')

    def _parts(self):
        tangent = self._bias_tangent
        return (tangent.elastic, tangent.elastic_loss, tangent.coupling, tangent.magnetic, tangent.inertia,
                tangent.eddy)

    def _ensure_bias(self) -> None:
        if self._bias is None:
            self.solve_bias()

    # --- PrestressSolver (eigenfrequency / frequency_response call it after their background stage) ---
    prestressed = True

    def solve_static_state(self, with_loads):
        """The bias (every bias drive, whatever with_loads: the small-signal studies linearise about it)."""
        return self.solve_bias()

    def _bias_energy(self) -> float:
        total = 0.0
        system = self.system
        for block, state in zip(system.blocks, system.point_states(self._bias)):
            for law, selection in system._groups(block):
                energy = np.asarray(law.energy(state.eps[selection].reshape(-1, 6),
                                               state.B[selection].reshape(-1, 3)), dtype=np.float64)
                total += float(np.sum(block.weights[selection].reshape(-1) * energy))
        return total * self._window_mirror_factor()

    def _window_mirror_factor(self) -> float:
        return 2.0 ** len(self.mirror_faces)

    # --- harmonic solves -------------------------------------------------------
    def _operator_at(self, omega, part):
        """(K_ff, K_fh) of K(omega) restricted to the free rows (part 0) / free x held columns (part 1); omega = 0: the
        real static tangent (a loss factor is a property of vibration, not of a DC state)."""
        matrices = self._operator[2 + part]
        coefficients = (1.0 + 1j * omega * self.rayleigh_beta, 1j, 1.0, 1.0,
                        -omega * omega + 1j * omega * self.rayleigh_alpha, 1j * omega)
        if omega == 0.0:
            coefficients = (1.0, 0.0, 1.0, 1.0, 0.0, 0.0)
        return _combine(matrices, coefficients)

    def _solve_harmonic(self, omega, load, held_values, voltages=None, blocked=False):
        """(complex system vector, currents [A] of the voltage-driven coils) of K(omega) x = load + sum_k I_k l_k with x
        = held_values on the held indices and the coil equations of the source phasors voltages [V] (module header);
        voltages None: those coils open (I = 0). omega = 0: I = 0, the steady state of a loop with R > 0 and no DC
        source; at R = 0 the current of a static state is undetermined and taken as 0 too. blocked: u held at 0 (the
        magnetic block alone, for the blocked impedance)."""
        import scipy.sparse
        free, held = self._operator[0], self._operator[1]
        K_ff = self._operator_at(omega, 0)
        rhs = np.asarray(load, dtype=np.complex128)[free]
        if np.any(held_values[held] != 0.0):
            rhs = rhs - self._operator_at(omega, 1) @ held_values[held]
        keep = np.arange(free.size)
        if blocked:
            keep = np.flatnonzero(free >= 2 * self.system.n_scalar)
            K_ff = K_ff[keep][:, keep].tocsr()
            rhs = rhs[keep]
        diagonal = np.abs(_combine(self._operator[2], (1.0, 0.0, 1.0, 1.0, omega * omega, 0.0)).diagonal())[keep]
        if not np.all(diagonal > 0.0):
            raise ValueError(f'{self._label()}: zero diagonal in the harmonic operator')
        scale = 1.0 / np.sqrt(diagonal)
        real = not np.iscomplexobj(K_ff.data) or not np.any(K_ff.data.imag)
        matrix = scipy.sparse.csr_matrix(K_ff.real) if real else K_ff
        previous = self._blocked_factor if blocked else self._factor
        factor = self.linear_solver.factorize_host(matrix, real=real, symmetric=True, row_scale=scale,
                                                   scale_superlu=True, previous=previous)
        if blocked:
            self._blocked_factor = factor
        else:
            self._factor = factor
        rhs = rhs.astype(np.complex128)
        unknowns = free[keep]
        currents = np.zeros(len(self._voltage_coils), dtype=np.complex128)
        x = np.array(held_values, dtype=np.complex128)
        if blocked:
            x[free[free < 2 * self.system.n_scalar]] = 0.0
        if voltages is None or omega == 0.0 or not self._voltage_coils:
            x[unknowns] = np.asarray(factor.solve_host(rhs), dtype=np.complex128)
        else:
            linkages = self._linkage_columns(unknowns)
            solutions = np.asarray(factor.solve_host_block(np.column_stack([rhs, linkages])), dtype=np.complex128)
            x[unknowns] = solutions[:, 0]
            currents = self._loop_currents(omega, voltages, linkages, solutions[:, 1:], x)
            x[unknowns] += solutions[:, 1:] @ currents
        self.n_harmonic_solves += 1
        return x, currents

    def _linkage_columns(self, unknowns) -> np.ndarray:
        """(n, k) linkage vectors of the voltage-driven coils on the system indices `unknowns` (0 on the u rows)."""
        scalar = unknowns - 2 * self.system.n_scalar
        rows = np.flatnonzero(scalar >= 0)
        columns = np.zeros((unknowns.size, len(self._voltage_coils)))
        for coil in self._voltage_coils:
            columns[rows, coil.loop] = coil.linkage[scalar[rows]]
        return columns

    def _loop_currents(self, omega, voltages, linkages, responses, open_state) -> np.ndarray:
        """(k,) currents of the voltage-driven coils: S I = V - j omega m l . A of open_state (every such coil open),
        S = diag(R) + j omega m l^T Y, responses Y = K^-1 l. S is judged and solved scaled by the sizes its diagonal
        would have without cancellation; ValueError when it is singular."""
        coils = self._voltage_coils
        weights = omega * np.array([coil.mirror_factor for coil in coils])
        resistances = np.array([coil.resistance for coil in coils])
        sizes = resistances + weights * np.einsum('nk,nk->k', np.abs(linkages), np.abs(responses))
        names = ', '.join(f"'{coil.name}'" for coil in coils)
        message = (f'{self._label()}: V = R I + j omega (flux linkage) does not determine the currents of the '
                   f'voltage-driven coil(s) {names} at {omega / (2.0 * math.pi):.6g} Hz. A coil with resistance 0 '
                   'needs an impedance of its own: not A held over its whole section, not two such coils on the same '
                   'region, not a lossless series resonance. Set resistance > 0')
        if not np.all(sizes > 0.0):
            raise ValueError(message)
        scale = 1.0 / np.sqrt(sizes)
        matrix = np.diag(resistances) + 1j * weights[:, None] * (linkages.T @ responses)
        matrix = scale[:, None] * matrix * scale
        if not np.linalg.svd(matrix, compute_uv=False)[-1] > SINGULAR_COILS:
            raise ValueError(message)
        induced = np.array([self._coil_voltage(coil, open_state, omega) for coil in coils])
        return scale * np.linalg.solve(matrix, scale * (np.asarray(voltages) - induced))

    def _drive(self, tones):
        """(load, held values, source voltages of the voltage-driven coils) of the small-signal drives of the tones
        (indices into TONES); a coil of another tone keeps its loop closed at V = 0."""
        voltages = np.array([coil.voltage if TONES.index(coil.tone) in tones else 0j for coil in self._voltage_coils],
                            dtype=np.complex128)
        return (self._load_ac[list(tones)].sum(axis=0), self._held_ac[list(tones)].sum(axis=0), voltages)

    def _coil_voltage(self, coil, x, omega) -> complex:
        """Induced voltage j omega m l . A of the unfolded coil (no resistance: V_source = R I + this)."""
        a = x[self.system.a_index(np.arange(self.system.n_scalar))]
        return complex(1j * omega * coil.mirror_factor * (coil.linkage @ a))

    def solve_response(self, frequency) -> np.ndarray:
        """First-order response to every small-signal drive at frequency [Hz] (> 0): shown, probes and coil records
        (Z = induced voltage / I of the unfolded coil, Z_blocked with u held at 0 and the same coil currents, Z_motional
        = Z - Z_blocked; a voltage-driven coil with its solved I, also recorded): Z does not depend on the drive."""
        frequency = float(frequency)
        if not (math.isfinite(frequency) and frequency > 0.0):
            raise ValueError(f'{self._label()}: a small-signal solve needs a frequency > 0 Hz, got {frequency!r}')
        self._ensure_bias()
        omega = 2.0 * math.pi * frequency
        load, held, voltages = self._drive(range(len(TONES)))
        x, loop_currents = self._solve_harmonic(omega, load, held, voltages)
        blocked = None
        if self.blocked_impedance and any(coil.driven for coil in self.coils):
            # the solved currents as loads: every coil carries the current of x, whatever drives it
            a = self.system.a_index(np.arange(self.system.n_scalar))
            for coil in self._voltage_coils:
                load[a] += loop_currents[coil.loop] * coil.linkage
            blocked, _ = self._solve_harmonic(omega, load, held, blocked=True)
        for coil in self.coils:
            current = coil.current if coil.loop is None else complex(loop_currents[coil.loop])
            if coil.current_record is not None:
                coil.current_record.record(frequency, current)
            if not coil.driven or current == 0.0:   # V = 0 through R: V_induced / I = -R, no property of the coil
                values = {name: complex(math.nan, math.nan) for name in coil.record.components}
            else:
                impedance = self._coil_voltage(coil, x, omega) / current
                blocked_impedance = (self._coil_voltage(coil, blocked, omega) / current if blocked is not None
                                     else complex(math.nan, math.nan))
                values = {'impedance': impedance, 'impedance_blocked': blocked_impedance,
                          'motional_impedance': impedance - blocked_impedance}
            coil.record.record(frequency, values)
        for probe in self.probes:
            probe.record.record(frequency, self._probe_value(x, omega, probe.node, probe.quantity))
        self.selected_resonance = None
        self._show(x, omega, f'f = {frequency:.6g} Hz (small signal)')
        return x

    def _probe_value(self, x, omega, node, quantity) -> complex:
        values = self.system.node_values(x, node)
        if quantity.startswith('velocity_'):
            return complex(1j * omega * values['u_' + quantity[-1]])
        return complex(values[quantity])

    # --- FrequencyResponseSolver -------------------------------------------------
    def reset_frequency_response(self):
        for coil in self.coils:
            coil.record.clear()
            if coil.current_record is not None:
                coil.current_record.clear()
        for probe in self.probes:
            probe.record.clear()

    def solve_frequency_response(self, frequency):
        self.solve_response(frequency)

    # --- stationary ----------------------------------------------------------------
    def _stationary_solve(self) -> None:
        self.solve_bias()
        if self.frequency > 0.0:
            self.solve_response(self.frequency)
        else:
            self.selected_resonance = None
            self._show(np.zeros(self.system.n_unknowns, dtype=np.complex128), 0.0, 'bias (static)')
        for mixing in self.mixings:
            self.solve_mixing(mixing)
        self._stationary_solved = True

    def _record_probes(self, time_value, replace_same_time) -> None:
        """Probes record per frequency (solve_response); nothing per time."""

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
    def _show(self, vector, omega, label) -> None:
        self._shown = np.asarray(vector, dtype=np.complex128)
        self._shown_omega = float(omega)
        self._shown_label = label
        self._outputs = None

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


def _combine(matrices, coefficients):
    """CSR sum c_k M_k of the restricted operator parts (one pattern: data arrays only, real when every c_k is)."""
    import scipy.sparse

    first = matrices[0]
    same = all(matrix.indices.size == first.indices.size and np.array_equal(matrix.indptr, first.indptr)
               and np.array_equal(matrix.indices, first.indices) for matrix in matrices[1:])
    complex_sum = any(np.iscomplexobj(value) and np.imag(value) != 0.0 for value in coefficients)
    dtype = np.complex128 if complex_sum else np.float64
    if not same:
        from ...fem.assembly import pattern_sum
        return pattern_sum([(coefficient if complex_sum else float(np.real(coefficient))) * matrix.astype(dtype)
                            for matrix, coefficient in zip(matrices, coefficients)])
    data = np.zeros(first.data.size, dtype=dtype)
    for matrix, coefficient in zip(matrices, coefficients):
        if coefficient != 0.0:
            data += (coefficient if complex_sum else float(np.real(coefficient))) * matrix.data
    return scipy.sparse.csr_matrix((data, first.indices, first.indptr), shape=first.shape)


