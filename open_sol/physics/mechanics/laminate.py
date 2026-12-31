"""Layered sections of the plate and shell types (classical laminate stiffness with a shear stiffness from equilibrium):
the ordered layers and their loads (LayerStack: film stress, thermal strain, piezoelectric voltage), the section
integrals over the structural elements (LaminateSection: A, B, D, shear stiffness, masses, initial force and moment
resultants, the stress at any height of any layer), the least-squares curvature and bow of a deflection, and the bow of
a blanket stack deposited layer by layer (blanket_states). Host numpy, float64, arrays per structural element (m,
...)."""
# Heights: z runs along the element normal (plate: +z, shell: the facet normal e3), z = 0 on the drawn surface. Layers
# are stacked upwards in the order they were added; reference 'middle' / 'bottom' / 'top' puts the mid-height, the
# underside or the upper side of each element's own stack on the drawn surface, `offset` then shifts it along +z.
# Elements without a layer keep one homogeneous layer of the drawn material and the physics' thickness.
# In-plane strain eps(z) = eps0 + z kappa (engineering shear, kappa = (beta_x,x, beta_y,y, beta_x,y + beta_y,x)), axes
# 1, 2 = the element axes (plate x, y; shell facet e1, e2). Layer axes turned by angle about +z: strain' = T strain,
# Q = T^T Q' T, stress = T^T stress'. Plane stress in every layer:
#   stress(z) = Q (eps(z) - alpha dT(z) - d E3) + s,  dT(z) = T + z G,  E3 = -V / h_layer,  V = phi(top) - phi(bottom),
# s the film stress of the unstrained section (eps = 0), so with sigma_0 = s - Q alpha dT - Q d E3 (e form: -e E3)
#   N = A eps0 + B kappa + N0,  M = B eps0 + D kappa + M0,  (A, B, D) = int Q (1, z, z^2) dz,
#   (N0, M0) = int sigma_0 (1, z) dz.
# Shear stiffness H (2 x 2, Q = H gamma): the transverse shear stress follows from equilibrium with the bending stress
# of a membrane-force-free section, stress = Q (z - P) kappa, P = A^-1 B, kappa = D*^-1 M, D* = D - B P. With F(z) =
# int_bottom^z Q (z' - P) dz' D*^-1 and cylindrical bending about both axes (M_11,1 = Q_1, M_22,2 = Q_2, the other
# moment derivatives 0): tau = -[[F_11, F_32], [F_31, F_22]] (Q_1, Q_2) =: S(z) (Q_1, Q_2), and equal shear energy gives
# H^-1 = int S^T G^-1 S dz (piecewise quartic: 3 Gauss points per layer are exact). One homogeneous layer: 5/6 G h. No
# correction factor is left over; it covers soft cores (sandwiches), which A_44-type sums with 5/6 do not.
# Plate (no membrane dofs): the in-plane force is the given N_p (its prestress settings, applied in the plane z = 0), so
# eps0 = A^-1 (N_p - N0 - B kappa), M = D* kappa + M0 + B A^-1 (N_p - N0). This is the exact small-deflection solution
# when the edges are free to move in the plane and A^-1 B kappa is a compatible strain field: for every symmetric stack
# (B = 0 about the mid-height), for isotropic layers of one Poisson ratio (a shifted neutral plane) and for a constant
# curvature; otherwise it is the reduced-bending-stiffness approximation, and edges held in the plane need the shell.
# Mass per area: (m0, m1, m2) = int rho (1, z, z^2) dz; the plate's rotary inertia is taken about the neutral plane z_n
# = (P_11 + P_22) / 2.
# Electrode charge of a piezoelectric layer (its top electrode): D3 = e . (eps - alpha dT) + eps_33 E3 averaged over the
# layer, q = -int D3 dA (+ eps_33 A / h V for a blocked layer); eps_33 at constant in-plane strain. The charge a film
# stress would add is not included (constant polarisation), nor pyroelectricity.
# Vibrations at a frequency (plate_shell_response.py): Q -> Q (1 + j eta) per layer gives the loss section int eta Q (1,
# z, z^2) dz; for D* and H (functions of the whole stack) it is the first order in eta, D*'' = int eta (z - P)^T Q (z -
# P) dz and H'' = H (int eta S^T G^-1 S dz) H, exact for one eta throughout. The bias voltage, film stress and
# temperature are constant and belong to the static state; the voltage alone drives.
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.constants import EPS0
from ...core.renderer import FieldInfo

REFERENCES = ('middle', 'bottom', 'top')
STRESS_POSITIONS = ('extreme', 'bottom', 'middle', 'top')
TEMPERATURE_SLOT = 'temperature_rise'   # source slot [K] per element, written by heat_layered_thermal_strain
_GAUSS_POINTS, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(3)
UNSYMMETRIC_TOLERANCE = 1e-9            # |A^-1 B - z_n 1| / stack height below which a neutral plane exists
LAYER_FIELD_INFOS = {info.name: info for info in (
    FieldInfo('stress_11', 'Layer stress along axis 1 (mesh x)', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('stress_22', 'Layer stress along axis 2 (mesh y)', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('stress_12', 'Layer shear stress in the plane', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('von_mises', 'Layer von Mises stress', unit='Pa', signed=False, cmap='viridis'),
    FieldInfo('principal_max', 'Largest in-plane principal stress of the layer', unit='Pa', signed=True,
              cmap='RdBu_r'),
    FieldInfo('principal_min', 'Smallest in-plane principal stress of the layer', unit='Pa', signed=True,
              cmap='RdBu_r'),
)}


# ---- layer constants ----
def plane_stress_stiffness(e1, e2, nu12, g12) -> np.ndarray:
    """(..., 3, 3) plane-stress Q' in layer axes on (eps_1, eps_2, gamma_12); ValueError unless E > 0, G12 > 0 and
    nu12^2 < E1 / E2 (positive definite)."""
    e1, e2, nu12, g12 = np.broadcast_arrays(*(np.asarray(value, dtype=np.float64) for value in (e1, e2, nu12, g12)))
    if not (np.all(e1 > 0.0) and np.all(e2 > 0.0) and np.all(g12 > 0.0)):
        raise ValueError('a layer needs Young\'s moduli and shear moduli > 0')
    determinant = 1.0 - nu12 ** 2 * e2 / e1
    if not np.all(determinant > 0.0):
        raise ValueError('a layer needs nu12^2 < E1 / E2 (its stiffness would not be positive definite)')
    stiffness = np.zeros(e1.shape + (3, 3))
    stiffness[..., 0, 0] = e1 / determinant
    stiffness[..., 1, 1] = e2 / determinant
    stiffness[..., 0, 1] = stiffness[..., 1, 0] = nu12 * e2 / determinant
    stiffness[..., 2, 2] = g12
    return stiffness


def strain_rotation(angle) -> np.ndarray:
    """T (3, 3): the strain (eps_1, eps_2, gamma_12) in axes turned by angle [rad] about +z from that in the element
    axes; stresses go back by T^T."""
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c * c, s * s, c * s], [s * s, c * c, -c * s], [-2.0 * c * s, 2.0 * c * s, c * c - s * s]])


@dataclass(frozen=True, eq=False)
class Layer:
    """One layer on the elements `cells` (n_elements,): thickness [m]; elastic (E1, E2, nu12, G12, G13, G23) or None
    (E and nu of the drawn material); rho [kg/m^3] or None (drawn material); angle [rad] of its axis 1 from element
    axis 1; expansion (alpha_1, alpha_2) [1/K]; stress (s_1, s_2, s_12) [Pa] of the unstrained layer, all in layer axes;
    piezo '' (none), 'strain' (coefficients d31, d32 [m/V]) or 'stress' (e31,f, e32,f [C/m^2]); voltage callable t ->
    phi(top) - phi(bottom) [V]; permittivity eps_33 / eps_0 at constant in-plane strain; bias: constant voltage [V] on
    top of `voltage`; loss: structural loss factor, None = that of the drawn material; constant: a linear buckling solve
    does not scale its film stress and voltages (constant_conditions)."""
    name: str
    cells: np.ndarray
    thickness: float
    elastic: tuple | None = None
    rho: float | None = None
    angle: float = 0.0
    expansion: tuple = (0.0, 0.0)
    stress: tuple = (0.0, 0.0, 0.0)
    piezo: str = ''
    coefficients: tuple = (0.0, 0.0)
    voltage: object = None
    permittivity: float = 1.0
    bias: float = 0.0
    loss: float | None = None
    constant: bool = False


@dataclass(frozen=True, eq=False)
class Conditions:
    """The values the initial stress depends on at one time: a voltage [V] per layer, the temperature change [K] on the
    drawn surface and its gradient along +z [K/m] per mesh element (None: 0). driven: the amplitudes of a harmonic
    drive, so without film stress and the given in-plane force of a plate (both constant). film: the numbers of the
    layers whose film stress counts (None: every one)."""
    voltages: tuple
    temperature: np.ndarray | None = None
    gradient: np.ndarray | None = None
    driven: bool = False
    film: tuple | None = None

    def plus(self, other, factor):
        """The conditions self + factor x other (other driven: voltages and temperatures alone)."""
        def add(first, second):
            if second is None:
                return first
            return factor * second if first is None else first + factor * second
        return Conditions(tuple(first + factor * second for first, second in zip(self.voltages, other.voltages)),
                          add(self.temperature, other.temperature), add(self.gradient, other.gradient), self.driven,
                          self.film)

    def copied(self):
        return Conditions(self.voltages, *(None if values is None else values.copy()
                                           for values in (self.temperature, self.gradient)), self.driven,
                          self.film)


class LayerStack:
    """The layers, thermal loads and injected temperature of one plate / shell physics (module header), in the order
    added; falsy without a layer. `changed`: a temperature was injected since the last conditions()."""

    def __init__(self, n_elements, reference='middle', offset=0.0, stress_layer='', stress_position='extreme'):
        if reference not in REFERENCES:
            raise ValueError(f"stack_reference must be one of {', '.join(REFERENCES)}, got {reference!r}")
        if stress_position not in STRESS_POSITIONS:
            raise ValueError(f"stress_position must be one of {', '.join(STRESS_POSITIONS)}, got {stress_position!r}")
        if not math.isfinite(float(offset)):
            raise ValueError(f'stack_offset must be finite, got {offset!r}')
        self.n_elements = int(n_elements)
        self.reference, self.offset = reference, float(offset)
        self.stress_layer, self.stress_position = str(stress_layer or ''), stress_position
        self.layers = []
        self.thermal_loads = []       # (temperature (n_elements,), gradient (n_elements,), factor(t), constant)
        self.injected = None          # float64 temperature change per element of the source slot
        self.changed = False

    def __bool__(self):
        return bool(self.layers)

    def check(self, label) -> None:
        """ValueError for a temperature without a layer to act on."""
        if not self.layers and (self.thermal_loads or self.injected is not None):
            raise ValueError(f'{label}: a temperature change acts on the layers of the section: add layer features')

    @property
    def covered(self) -> np.ndarray:
        """Bool (n_elements,): the elements under at least one layer."""
        covered = np.zeros(self.n_elements, dtype=bool)
        for layer in self.layers:
            covered |= layer.cells
        return covered

    def add(self, layer) -> Layer:
        cells = np.asarray(to_host(layer.cells), dtype=bool).reshape(-1)
        numbers = (layer.thickness, layer.angle, *layer.expansion, *layer.stress, *layer.coefficients,
                   layer.permittivity, layer.bias, *(layer.elastic or ()),
                   *(value for value in (layer.rho, layer.loss) if value is not None))
        if cells.size != self.n_elements or not cells.any():
            raise ValueError(f"layer '{layer.name}' covers no element")
        if not all(math.isfinite(float(value)) for value in numbers) or not layer.thickness > 0.0:
            raise ValueError(f"layer '{layer.name}' needs finite constants and a thickness > 0")
        if any(other.name == layer.name for other in self.layers):
            raise ValueError(f"two layers are called '{layer.name}'")
        if layer.piezo not in ('', 'strain', 'stress'):
            raise ValueError(f"layer '{layer.name}': unknown piezoelectric data {layer.piezo!r}")
        if layer.rho is not None and layer.rho < 0.0:
            raise ValueError(f"layer '{layer.name}': rho must be >= 0")
        if layer.loss is not None and layer.loss < 0.0:
            raise ValueError(f"layer '{layer.name}': the loss factor must be >= 0")
        if layer.elastic is not None:
            e1, e2, nu12, g12, g13, g23 = layer.elastic
            try:
                plane_stress_stiffness(e1, e2, nu12, g12)
            except ValueError as exc:
                raise ValueError(f"layer '{layer.name}': {exc}") from None
            if not (g13 > 0.0 and g23 > 0.0):
                raise ValueError(f"layer '{layer.name}': G13 and G23 must be > 0")
        self.layers.append(layer)
        return layer

    def add_thermal_load(self, temperature, gradient, factor, constant=False) -> None:
        values = [np.array(np.broadcast_to(np.asarray(to_host(array), dtype=np.float64).reshape(-1)
                                           if np.ndim(array) else np.float64(array), (self.n_elements,)))
                  for array in (temperature, gradient)]
        if not all(np.all(np.isfinite(array)) for array in values):
            raise ValueError('a thermal load must be finite on every element')
        self.thermal_loads.append((*values, factor, bool(constant)))

    def inject(self, label, array) -> None:
        """The temperature change of the source slot, one value [K] per mesh element."""
        if not self.layers:
            raise ValueError(f'{label}: a temperature change acts on the layers of the section: add layer features')
        values = np.array(to_host(array), dtype=np.float64).reshape(-1)
        if values.size != self.n_elements or not np.all(np.isfinite(values)):
            raise ValueError(f"{label}: source '{TEMPERATURE_SLOT}' needs one finite value per mesh element "
                             f'({self.n_elements}), got {values.size}')
        if self.injected is not None and np.array_equal(self.injected, values):
            return
        self.injected, self.changed = values, True

    def drive_conditions(self, t) -> Conditions:
        """The voltages at t as amplitudes of a harmonic drive (the bias voltages, film stresses and temperatures are
        constant: conditions(t, driven=False))."""
        return Conditions(self._voltages(t), driven=True)

    def path_conditions(self, loads, temperature) -> tuple:
        """(constant, scaled) Conditions at t = 0 of a load path that scales the voltages (loads) and / or the
        temperatures not marked constant (temperature). Bias and film stress are constant."""
        self.changed = False
        voltages, still = self._voltages(0.0), (0.0,) * len(self.layers)
        kept, scaled = (self.thermal_loads, []) if not temperature else (
            [load for load in self.thermal_loads if load[-1]], [load for load in self.thermal_loads if not load[-1]])
        bias = tuple(layer.bias + (0.0 if loads else voltage) for layer, voltage in zip(self.layers, voltages))
        return (Conditions(bias, *self._temperatures(0.0, kept, None if temperature else self.injected)),
                Conditions(voltages if loads else still,
                           *self._temperatures(0.0, scaled, self.injected if temperature else None), driven=True))

    def _voltages(self, t) -> tuple:
        return tuple(0.0 if layer.voltage is None else float(layer.voltage(t)) for layer in self.layers)

    def conditions(self, t, driven=True) -> Conditions:
        """The values at t; driven False: without the voltages that drive a harmonic response (their bias stays)."""
        self.changed = False
        voltages = self._voltages(t) if driven else (0.0,) * len(self.layers)
        voltages = tuple(voltage + layer.bias for voltage, layer in zip(voltages, self.layers))
        return Conditions(voltages, *self._temperatures(t, self.thermal_loads, self.injected))

    @staticmethod
    def _temperatures(t, loads, injected) -> tuple:
        """(temperature, gradient) per mesh element of thermal loads at t on top of an injected temperature; None: 0."""
        temperature = None if injected is None else injected.copy()
        gradient = None
        for load_temperature, load_gradient, factor, _ in loads:
            scale = float(factor(t))
            temperature = scale * load_temperature + (0.0 if temperature is None else temperature)
            gradient = scale * load_gradient + (0.0 if gradient is None else gradient)
        return temperature, gradient

    @property
    def has_constant(self) -> bool:
        """A layer or thermal load is marked constant (constant_conditions)."""
        return any(layer.constant for layer in self.layers) or any(load[-1] for load in self.thermal_loads)

    def constant_conditions(self, t, coupled) -> Conditions:
        """The part of conditions(t) that a linear buckling solve does not scale: film stress and voltages of the layers
        marked constant, the thermal loads marked so and, with coupled, the injected temperature."""
        voltages = tuple(voltage + layer.bias if layer.constant else 0.0
                         for voltage, layer in zip(self._voltages(t), self.layers))
        loads = [load for load in self.thermal_loads if load[-1]]
        return Conditions(voltages, *self._temperatures(t, loads, self.injected if coupled else None),
                          film=tuple(number for number, layer in enumerate(self.layers) if layer.constant))

    def index(self, name) -> int:
        for index, layer in enumerate(self.layers):
            if layer.name == name:
                return index
        raise ValueError(f"no layer '{name}' (layers: {', '.join(layer.name for layer in self.layers) or 'none'})")


# ---- section integrals ----
class _Piece:
    """One layer on the m structural elements: present (m,), its underside and upper side z0, z1 (equal where absent), Q
    (m, 3, 3) and G (m, 2, 2) in element axes, density (m,), thermal stress per kelvin Q alpha (m, 3), film stress (3,),
    the piezoelectric e (m, 3) of stress = -e E3, the thermal strain per kelvin (3,)."""
    __slots__ = ('name', 'number', 'present', 'z0', 'z1', 'stiffness', 'shear', 'density', 'thermal', 'residual',
                 'coupling', 'expansion', 'permittivity', 'piezo', 'loss')


@dataclass(frozen=True, eq=False)
class LossSection:
    """Imaginary parts of the section stiffnesses (module header): membrane, coupling, bending, reduced (D*) (m, 3, 3)
    and shear (m, 2, 2)."""
    membrane: np.ndarray
    coupling: np.ndarray
    bending: np.ndarray
    reduced: np.ndarray
    shear: np.ndarray

    @property
    def shear_modulus_thickness(self) -> np.ndarray:
        return _shear_modulus_thickness(self.membrane)


def _shear_modulus_thickness(a) -> np.ndarray:
    """(m,) rotation-invariant in-plane G h of a membrane stiffness (m, 3, 3) (isotropic: exactly G h)."""
    return (a[:, 0, 0] + a[:, 1, 1] - 2.0 * a[:, 0, 1]) / 8.0 + 0.5 * a[:, 2, 2]


def _moments(piece):
    """int (1, z, z^2) dz over the piece, each (m,)."""
    z0, z1 = piece.z0, piece.z1
    return z1 - z0, 0.5 * (z1 - z0) * (z1 + z0), (z1 - z0) * (z1 * z1 + z1 * z0 + z0 * z0) / 3.0


class LaminateSection:
    """Section integrals of a LayerStack on the structural elements (module header): membrane A, coupling B, bending D
    (m, 3, 3), shear H (m, 2, 2), mass (m0, m1, m2) (m,), and D* / A^-1 for the plate. youngs, poisson, rho: the drawn
    material on those elements; thickness, shear_correction: of the elements no layer covers."""

    def __init__(self, stack, elements, youngs, poisson, rho, thickness, shear_correction, label):
        self.stack, self.elements, self.label = stack, elements, label
        self.m = len(elements)
        if stack.stress_layer:
            stack.index(stack.stress_layer)   # refuses an unknown name
        covered = stack.covered[elements]
        self.covered = covered
        pieces = []
        if not covered.all():
            pieces.append(self._piece(Layer('', ~stack.covered, thickness), -1, youngs, poisson, rho))
        for number, layer in enumerate(stack.layers):
            pieces.append(self._piece(layer, number, youngs, poisson, rho))
        height = np.zeros(self.m)
        for piece in pieces:
            piece.z0 = height.copy()
            height = height + piece.z1   # z1 holds the piece's own height here
            piece.z1 = height
        shift = {'middle': -0.5 * height, 'bottom': np.zeros(self.m), 'top': -height}[stack.reference] + stack.offset
        for piece in pieces:
            piece.z0, piece.z1 = piece.z0 + shift, piece.z1 + shift
        self.pieces, self.height, self.bottom = pieces, height, shift
        self.membrane, self.coupling, self.bending = (np.zeros((self.m, 3, 3)) for _ in range(3))
        self.mass = np.zeros((3, self.m))
        self._film_force, self._film_moment = np.zeros((self.m, 3)), np.zeros((self.m, 3))
        for piece in pieces:
            weights = _moments(piece)
            for total, weight in zip((self.membrane, self.coupling, self.bending), weights):
                total += weight[:, None, None] * piece.stiffness
            self.mass += piece.density * np.array(weights)
            self._film_force += weights[0][:, None] * piece.residual
            self._film_moment += weights[1][:, None] * piece.residual
        self.compliance = np.linalg.inv(self.membrane)
        self.neutral = self.compliance @ self.coupling               # P = A^-1 B
        self.reduced = self.bending - self.coupling @ self.neutral   # D* = D - B A^-1 B
        self.reduced = 0.5 * (self.reduced + np.swapaxes(self.reduced, 1, 2))
        self.shear = self._shear_stiffness()
        if not covered.all():   # the homogeneous elements keep the user's correction factor
            bare = ~covered
            modulus = youngs[bare] / (2.0 * (1.0 + poisson[bare]))
            self.shear[bare] = (shear_correction * modulus * thickness)[:, None, None] * np.eye(2)

    def _piece(self, layer, number, youngs, poisson, rho) -> _Piece:
        piece = _Piece()
        present = layer.cells[self.elements]
        piece.name, piece.number, piece.present, piece.piezo = layer.name, number, present, layer.piezo
        rotation = strain_rotation(layer.angle)
        drawn = layer.elastic is None
        if drawn:
            if not np.all(youngs[present] > 0.0):
                raise ValueError(f"{self.label}: layer '{layer.name}' takes the drawn material, which has no "
                                 'youngs_modulus > 0 on some of its elements')
            e, nu = np.where(present, youngs, 1.0), np.where(present, poisson, 0.0)
            g = e / (2.0 * (1.0 + nu))
            local = plane_stress_stiffness(e, e, nu, g)
            shear = g[:, None, None] * np.eye(2)
        else:
            e1, e2, nu12, g12, g13, g23 = layer.elastic
            local = plane_stress_stiffness(e1, e2, nu12, g12)[None]
            c, s = math.cos(layer.angle), math.sin(layer.angle)
            shear = np.array([[c * c * g13 + s * s * g23, c * s * (g13 - g23)],
                              [c * s * (g13 - g23), s * s * g13 + c * c * g23]])[None]
        shape = (self.m, 3)
        piece.stiffness = np.broadcast_to(rotation.T @ local @ rotation, shape + (3,))
        piece.shear = np.broadcast_to(shear, (self.m, 2, 2))
        piece.density = rho if layer.rho is None else np.full(self.m, float(layer.rho))
        expansion = np.array([*layer.expansion, 0.0])
        piece.thermal = np.broadcast_to((local @ expansion) @ rotation, shape)
        piece.expansion = np.linalg.solve(rotation, expansion)
        piece.residual = np.asarray(layer.stress, dtype=np.float64) @ rotation
        constants = np.array([*layer.coefficients, 0.0])
        if layer.piezo == 'strain':
            constants = local @ constants
        piece.coupling = np.broadcast_to((constants if layer.piezo else np.zeros(3)) @ rotation, shape)
        piece.permittivity = EPS0 * float(layer.permittivity)
        piece.loss = layer.loss
        piece.z1 = np.where(present, float(layer.thickness), 0.0)
        return piece

    def _shear_stiffness(self) -> np.ndarray:
        """H (m, 2, 2) of the module header."""
        return np.linalg.inv(self._shear_compliance())

    def _shear_compliance(self, factors=None) -> np.ndarray:
        """int S^T G^-1 S dz (m, 2, 2), symmetric; factors [(m,) per piece]: its integrand times them."""
        curvature = np.linalg.inv(self.reduced)
        running = np.zeros((self.m, 3, 3))   # int_bottom^z0 Q (z - P) dz
        compliance = np.zeros((self.m, 2, 2))
        for index, piece in enumerate(self.pieces):
            height = piece.z1 - piece.z0
            flexibility = np.linalg.inv(piece.shear)
            if factors is not None:
                flexibility = factors[index][:, None, None] * flexibility
            for point, weight in zip(_GAUSS_POINTS, _GAUSS_WEIGHTS):
                rise = 0.5 * height * (1.0 + point)
                first = rise * (piece.z0 + 0.5 * rise)   # int_z0^(z0 + rise) z dz
                partial = running + (first[:, None, None] * piece.stiffness
                                     - rise[:, None, None] * (piece.stiffness @ self.neutral))
                force = partial @ curvature
                shape = -np.stack([np.stack([force[:, 0, 0], force[:, 2, 1]], axis=1),
                                   np.stack([force[:, 2, 0], force[:, 1, 1]], axis=1)], axis=1)
                compliance += (0.5 * weight * height)[:, None, None] * (np.swapaxes(shape, 1, 2) @ flexibility @ shape)
            _, first, _ = _moments(piece)
            running += (first[:, None, None] * piece.stiffness
                        - height[:, None, None] * (piece.stiffness @ self.neutral))
        return 0.5 * (compliance + np.swapaxes(compliance, 1, 2))

    @property
    def shear_modulus_thickness(self) -> np.ndarray:
        """In-plane G h of A: the drilling penalty's scale."""
        return _shear_modulus_thickness(self.membrane)

    def loss_section(self, drawn):
        """LossSection of the loss factors, drawn (m,) that of the drawn material on the elements (module header); None
        when every one is 0."""
        factors = [drawn if piece.loss is None else np.full(self.m, piece.loss) for piece in self.pieces]
        if not any(np.any(factor[piece.present]) for factor, piece in zip(factors, self.pieces)):
            return None
        membrane, coupling, bending = (np.zeros((self.m, 3, 3)) for _ in range(3))
        for piece, factor in zip(self.pieces, factors):
            for total, weight in zip((membrane, coupling, bending), _moments(piece)):
                total += (weight * factor)[:, None, None] * piece.stiffness
        turned = np.swapaxes(self.neutral, 1, 2)
        mixed = coupling @ self.neutral
        reduced = bending - mixed - np.swapaxes(mixed, 1, 2) + turned @ membrane @ self.neutral
        shear = self.shear @ self._shear_compliance(factors) @ self.shear
        bare = ~self.covered   # the homogeneous elements: their stiffness is not that of the equilibrium stress
        shear[bare] = drawn[bare, None, None] * self.shear[bare]
        return LossSection(membrane, coupling, bending, reduced, shear)

    @property
    def unsymmetric(self) -> bool:
        """True when some element's stack has no neutral plane: A^-1 B is no multiple of the unit matrix, so no choice
        of the reference height removes B (the case the plate only approximates: module header)."""
        shift = self.neutral_height
        rest = np.abs(self.neutral - shift[:, None, None] * np.eye(3)).max(axis=(1, 2))
        return bool(np.any(rest > UNSYMMETRIC_TOLERANCE * self.height))

    @property
    def neutral_height(self) -> np.ndarray:
        """(m,) height z_n = (P_11 + P_22) / 2 of the neutral plane [m]."""
        return 0.5 * (self.neutral[:, 0, 0] + self.neutral[:, 1, 1])

    @property
    def neutral_rotary(self) -> np.ndarray:
        """(m,) rotary inertia per area about the neutral plane."""
        shift = self.neutral_height
        m0, m1, m2 = self.mass
        return m2 - 2.0 * shift * m1 + shift ** 2 * m0

    # --- initial stress ---------------------------------------------------------

    def _thermal(self, conditions):
        return tuple(np.zeros(self.m) if values is None else values[self.elements]
                     for values in (conditions.temperature, conditions.gradient))

    def initial_resultants(self, conditions) -> tuple:
        """(N0 (m, 3) [N/m], M0 (m, 3) [N]) of film stress, thermal strain and voltages."""
        if conditions.driven:
            force, moment = np.zeros((self.m, 3)), np.zeros((self.m, 3))
        elif conditions.film is not None:
            force, moment = np.zeros((self.m, 3)), np.zeros((self.m, 3))
            for piece in self.pieces:
                if piece.number in conditions.film:
                    w0, w1, _ = _moments(piece)
                    force += w0[:, None] * piece.residual
                    moment += w1[:, None] * piece.residual
        else:
            force, moment = self._film_force.copy(), self._film_moment.copy()
        thermal = conditions.temperature is not None or conditions.gradient is not None
        temperature, gradient = self._thermal(conditions) if thermal else (None, None)
        for piece in self.pieces:
            if thermal:
                w0, w1, w2 = _moments(piece)
                force -= (temperature * w0 + gradient * w1)[:, None] * piece.thermal
                moment -= (temperature * w1 + gradient * w2)[:, None] * piece.thermal
            if piece.piezo:
                unit_force, unit_moment = self._unit_voltage(piece)
                voltage = conditions.voltages[piece.number]
                force += voltage * unit_force
                moment += voltage * unit_moment
        return force, moment

    @staticmethod
    def _unit_voltage(piece) -> tuple:
        """(N0, M0) per volt on the piece: sigma_0 = -e E3 = e V / h."""
        force = np.where(piece.present[:, None], piece.coupling, 0.0)
        return force, (0.5 * (piece.z0 + piece.z1))[:, None] * force

    def piezo_piece(self, name) -> _Piece:
        number = self.stack.index(name)
        piece = next(piece for piece in self.pieces if piece.number == number)
        if not piece.piezo:
            raise ValueError(f"layer '{name}' has no piezoelectric data")
        return piece

    def unit_voltage(self, name) -> tuple:
        """(N0, M0) per volt on the layer `name`."""
        return self._unit_voltage(self.piezo_piece(name))

    def layer_charge(self, name, strain, curvature, conditions, area) -> tuple:
        """(charge [C] of the top electrode, its blocked capacitance [F], the voltage [V]) of a piezoelectric layer in
        the state (eps0, kappa) (module header); conditions None: strains per unit of something (no thermal part, no
        voltage)."""
        piece = self.piezo_piece(name)
        height = np.where(piece.present, piece.z1 - piece.z0, 1.0)
        middle = 0.5 * (piece.z0 + piece.z1)
        total = strain + middle[:, None] * curvature
        voltage = 0.0
        if conditions is not None:
            temperature, gradient = self._thermal(conditions)
            total = total - (temperature + middle * gradient)[:, None] * piece.expansion
            voltage = conditions.voltages[piece.number]
        weight = np.where(piece.present, area, 0.0)
        capacitance = float(np.sum(piece.permittivity * weight / height))
        charge = -float(np.sum(weight * np.einsum('mi,mi->m', piece.coupling, total))) + capacitance * voltage
        return charge, capacitance, voltage

    # --- plate -------------------------------------------------------------------

    def plate_initial_moment(self, conditions, prestress) -> np.ndarray:
        """(m, 3) moment at kappa = 0 of a section carrying the in-plane force prestress (3,) in z = 0."""
        force, moment = self.initial_resultants(conditions)
        given = np.zeros(3) if conditions.driven else np.asarray(prestress)
        return moment + np.einsum('mij,mj->mi', np.swapaxes(self.neutral, 1, 2), given - force)

    def plate_strain(self, curvature, conditions, prestress) -> np.ndarray:
        """(m, 3) eps0 of that section; conditions None: of a mode shape (no initial stress, no prestress)."""
        strain = -np.einsum('mij,mj->mi', self.neutral, curvature)
        if conditions is None:
            return strain
        force, _ = self.initial_resultants(conditions)
        given = np.zeros(3) if conditions.driven else np.asarray(prestress)
        return strain + np.einsum('mij,mj->mi', self.compliance, given - force)

    # --- stress recovery -----------------------------------------------------------

    def stress(self, piece, position, strain, curvature, conditions) -> np.ndarray:
        """(m, 3) stress (11, 22, 12) [Pa] of a piece at position 'bottom' / 'middle' / 'top' of it, 0 where absent;
        conditions None: without the initial stress (mode shapes)."""
        z = {'bottom': piece.z0, 'middle': 0.5 * (piece.z0 + piece.z1), 'top': piece.z1}[position]
        stress = np.einsum('mij,mj->mi', piece.stiffness, strain + z[:, None] * curvature)
        if conditions is not None:
            temperature, gradient = self._thermal(conditions)
            if not conditions.driven:
                stress = stress + piece.residual
            stress = stress - (temperature + z * gradient)[:, None] * piece.thermal
            if piece.piezo:
                height = np.where(piece.present, piece.z1 - piece.z0, 1.0)
                stress = stress + (conditions.voltages[piece.number] / height)[:, None] * piece.coupling
        return np.where(piece.present[:, None], stress, 0.0)

    def stress_fields(self, strain, curvature, conditions) -> dict:
        """{LAYER_FIELD_INFOS name: (m,)} at the stack's stress_layer and stress_position; '' = every layer, 'extreme'
        = per element the position (faces of the layers) of the largest von Mises stress."""
        stack = self.stack
        pieces = self.pieces
        if stack.stress_layer:
            number = stack.index(stack.stress_layer)
            pieces = [piece for piece in pieces if piece.number == number]
        positions = ('bottom', 'top') if stack.stress_position == 'extreme' else (stack.stress_position,)
        best, largest = np.zeros((self.m, 3)), np.full(self.m, -1.0)
        for piece in pieces:
            for position in positions:
                stress = self.stress(piece, position, strain, curvature, conditions)
                measure = np.where(piece.present, von_mises(stress), -1.0)
                better = measure > largest
                best[better], largest[better] = stress[better], measure[better]
        high, low = principal_stresses(best)
        return {'stress_11': best[:, 0], 'stress_22': best[:, 1], 'stress_12': best[:, 2],
                'von_mises': np.maximum(largest, 0.0), 'principal_max': high, 'principal_min': low}

    def stress_rows(self, strain, curvature, conditions, area, selected) -> list:
        """[layer, face, area means of stress_11, _22, _12, largest von Mises, principal_max, smallest principal_min]
        per layer and face over the `selected` (m,) elements it covers."""
        rows = []
        for piece in self.pieces:
            cells = piece.present & selected
            if not cells.any():
                continue
            weight = area[cells] / area[cells].sum()
            for face in ('bottom', 'top'):
                stress = self.stress(piece, face, strain, curvature, conditions)[cells]
                high, low = principal_stresses(stress)
                rows.append([piece.name or 'drawn material', face, *(float(weight @ stress[:, i]) for i in range(3)),
                             float(von_mises(stress).max()), float(high.max()), float(low.min())])
        return rows


def von_mises(stress) -> np.ndarray:
    """Plane-stress von Mises measure of (n, 3) stresses (11, 22, 12)."""
    s11, s22, s12 = stress[:, 0], stress[:, 1], stress[:, 2]
    return np.sqrt(np.maximum(s11 ** 2 - s11 * s22 + s22 ** 2 + 3.0 * s12 ** 2, 0.0))


def principal_stresses(stress) -> tuple:
    """(largest, smallest) in-plane principal stress of (n, 3) stresses (11, 22, 12)."""
    centre, radius = 0.5 * (stress[:, 0] + stress[:, 1]), np.hypot(0.5 * (stress[:, 0] - stress[:, 1]), stress[:, 2])
    return centre + radius, centre - radius


# ---- curvature and bow ----
def curvature_fit(points, deflection) -> dict:
    """Least-squares w = a + b x + c y + (k_xx x^2 + 2 k_xy x y + k_yy y^2) / 2 through nodal deflections (n,) at points
    (n, 2): curvature_xx, _yy, _xy [1/m] (w_,xx: positive where the edges stand higher than the middle), bow [m] = the
    fitted deflection at the middle of the points' bounding box minus the mean of the one at its four corners (negative
    where the middle is lower), peak_to_valley [m] of the deflection about its best-fit plane, residual [m] (rms of the
    quadratic fit). ValueError for points that do not determine the fit."""
    points, deflection = np.asarray(points, dtype=np.float64), np.asarray(deflection, dtype=np.float64)
    low, high = points.min(axis=0), points.max(axis=0)
    scale = 0.5 * float(np.max(high - low))
    if not scale > 0.0:
        raise ValueError('the curvature fit needs points spread over an area')
    x, y = ((points - 0.5 * (low + high)) / scale).T
    columns = np.stack([np.ones_like(x), x, y, 0.5 * x * x, x * y, 0.5 * y * y], axis=1)
    fit, _, rank, _ = np.linalg.lstsq(columns, deflection, rcond=1e-10)
    if rank < 6:
        raise ValueError('the curvature fit needs at least 6 mesh nodes that lie on no single conic')
    plane = columns[:, :3] @ np.linalg.lstsq(columns[:, :3], deflection, rcond=None)[0]
    half_x, half_y = 0.5 * (high - low)
    kxx, kxy, kyy = (float(value) / scale ** 2 for value in fit[3:])
    return {'curvature_xx': kxx, 'curvature_yy': kyy, 'curvature_xy': kxy,
            'bow': -0.5 * (kxx * half_x ** 2 + kyy * half_y ** 2),
            'peak_to_valley': float(np.ptp(deflection - plane)),
            'residual': float(np.sqrt(np.mean((columns @ fit - deflection) ** 2)))}


# ---- a blanket stack made layer by layer ----
def blanket_states(layers, temperatures, final_temperature=None) -> list:
    """The free states of a flat sheet made of `layers` (Layer with elastic constants; the first is the wafer, the
    others are deposited on its upper side one after another at temperatures[i] [K]), without edge effects: after every
    layer, then at final_temperature (None: no such state), a dict temperature, curvature (3,) of w (_xx, _yy, _xy;
    positive: the edges stand higher), stress [(3,) mean stress per layer present], overestimate [1/m^4]
    (_bow_overestimate)."""
    # Birth of a film on the wafer as strained and bowed by then (eps_b, kappa_b, T_b), as process_steps.py:
    #   stress(z) = Q (eps0 - eps_b + z (kappa - kappa_b) - alpha (T - T_b)) + s,
    # and no resultant force and moment over the layers present: 6 linear equations per state.
    if len(temperatures) != len(layers):
        raise ValueError(f'{len(layers)} layers need {len(layers)} deposition temperatures, got {len(temperatures)}')
    state = np.zeros(6)              # eps0, kappa about the middle of the wafer
    matrix, load = np.zeros((6, 6)), np.zeros(6)
    height = -0.5 * layers[0].thickness
    pieces, states = [], []

    def settle(temperature):
        thermal = np.zeros(6)
        for middle, weights, stiffness, expansion, _, born in pieces:
            thermal += np.kron(weights[:2], stiffness @ expansion) * (temperature - born[1])
        solution = np.linalg.solve(matrix, load + thermal)
        stresses = [stiffness @ (solution[:3] - born[0][:3] + middle * (solution[3:] - born[0][3:])
                                 - expansion * (temperature - born[1])) + residual
                    for middle, _, stiffness, expansion, residual, born in pieces]
        total = height + 0.5 * layers[0].thickness
        states.append({'temperature': float(temperature), 'curvature': -solution[3:] * (1.0, 1.0, 0.5),
                       'stress': stresses, 'overestimate': _bow_overestimate(pieces[0][2], solution[3:], total)})
        return solution

    for index, (layer, temperature) in enumerate(zip(layers, temperatures)):
        if index and temperature != temperatures[index - 1]:   # the film meets the wafer at its own temperature
            state = settle(temperature)
            states.pop()
        rotation = strain_rotation(layer.angle)
        stiffness = rotation.T @ plane_stress_stiffness(*layer.elastic[:4]) @ rotation
        expansion = np.linalg.solve(rotation, np.array([*layer.expansion, 0.0]))
        residual = rotation.T @ np.asarray(layer.stress, dtype=np.float64)
        low, high = height, height + layer.thickness
        weights = np.array([high - low, 0.5 * (high ** 2 - low ** 2), (high ** 3 - low ** 3) / 3.0])
        block = np.kron(np.array([[weights[0], weights[1]], [weights[1], weights[2]]]), stiffness)
        matrix += block
        load += block @ state - np.kron(weights[:2], residual)
        pieces.append((0.5 * (low + high), weights, stiffness, expansion, residual, (state, float(temperature))))
        height = high
        state = settle(temperature)
    if final_temperature is not None:
        settle(final_temperature)
    return states


def _bow_overestimate(stiffness, curvature, thickness) -> float:
    """c [1/m^4]: small-deflection theory overstates the curvature of a free disc of radius R by the share c R^4."""
    # A disc bent to the uniform curvatures k1, k2 has the Gaussian curvature K = k1 k2, which the middle plane can only
    # take by stretching: laplace^2 phi = -E K with free edges gives sigma_rr = E K (R^2 - r^2) / 16, sigma_tt = E K
    # (R^2 - 3 r^2) / 16 and the energy pi E t K^2 R^6 / 384, beside the bending energy pi R^2 E t^3 k^2 / (12 (1 -
    # nu)) of k1 = k2 = k. The energy minimum about the linear k0 then lies at k = k0 (1 - (1 - nu) / 4 (w / t)^2) with
    # the deflection w = k R^2 / 2 (first order in the bracket): the bow must be well below the thickness.
    gaussian = curvature[0] * curvature[1] - 0.25 * curvature[2] ** 2
    poisson = stiffness[0, 1] / stiffness[0, 0]
    return float((1.0 - poisson) / 16.0 * abs(gaussian) / thickness ** 2)
