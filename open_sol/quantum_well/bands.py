"""Subbands of a planar stack of semiconductor layers (host numpy; scipy inside functions): electrons in one effective
mass band (BenDaniel-Duke), holes in the 4x4 Luttinger-Kohn Hamiltonian in the axial approximation, both against the
in-plane wavenumber k, with biaxial strain and an optional uniform field. No Poisson equation: the bands are flat but
for the field given, whatever the carrier density.

Units: lengths in m, energies in eV; u = hbar^2 / (2 m_0). z runs along the growth direction, 0 at the stack centre.

Electrons:  H = u [ -d/dz (1/m) d/dz + k^2 / m ] + E_c(z) + F z          (field F [V/m]: the force on them is -e F)
    nonparabolic: 1/m -> 1 / (m (1 + a (E - E_c))), a = (1 - m)^2 / E_g, E - E_c counted from the layer's flat band
    edge; solved for E state by state.

Holes: with k along x and the J = 3/2 states in the order 3/2, 1/2, -1/2, -3/2, the axial 4x4 Hamiltonian splits into
two real 2x2 blocks s = +1, -1 for (heavy, light) envelopes F, G. Hole energies (downwards positive), W = -E_v(z) - F z:
    H_s = [ P + Q + W_hh        -(S + s R)       ]     P + Q = u [ -d/dz (g1 - 2 g2) d/dz + (g1 + g2) k^2 ]
          [ -(S + s R)^T   P - Q + W_lh - 2 s u k D' ]     P - Q = u [ -d/dz (g1 + 2 g2) d/dz + (g1 - g2) k^2 ]
    R = u sqrt(3) (g2 + g3) / 2 k^2,   S = 2 sqrt(3) u k (n+ d/dz + d/dz n-),   D = n+ - n-,
    n- = (g1 - 2 g2 + 1) / 6,   n+ = g3 - n-.
Operator ordering (M. G. Burt, J. Phys. Condens. Matter 4, 6651 (1992); B. A. Foreman, Phys. Rev. B 48, 4964 (1993)):
the k_x k_z term of the X, Z valence functions is k_x N+ k_z + k_z N- k_x, N+ from remote states of s symmetry and N-
from those of p symmetry (d-like ones neglected). Symmetrising it (n+ = n- = g3 / 2) loses the ellipticity of the
equations at interfaces: unphysical interface states and wrong in-plane masses. In a bulk layer both give E = P -+
sqrt(Q^2 + R^2 + S^2). The mirror z -> -z exchanges the blocks, so a mirror-symmetric stack without field solves one and
counts it twice.

Discretisation: spectral elements (Lagrange polynomials on Gauss-Lobatto points, material constant per element,
interfaces on element ends), so every operator above enters in its weak form without derivatives of the parameters; the
mass matrix is diagonal, which leaves a standard symmetric eigenproblem. Envelopes vanish at both ends of the stack: the
outer barriers must be thick enough for the bound states, and states above the barrier edge belong to that box.

Transitions: per hole state of one block and summed over both electron spins, averaged over the direction of k,
    |M_TE|^2 = P^2 (I_hh^2 / 2 + I_lh^2 / 6),   |M_TM|^2 = P^2 (2/3) I_lh^2,   P^2 = m_0 E_P / 2,
I the overlap of the electron envelope with F and G. Stored as strength = 2 |M|^2 / m_0 [eV]."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, HBAR
from ..core.model_check import SCRIPT_STRICT
from .materials import INP_LATTICE_CONSTANT, Semiconductor

HBAR2_2M = HBAR ** 2 / (2.0 * ELECTRON_MASS * ELEMENTARY_CHARGE)   # u of the header [eV m^2]
_NEWTON_STEPS = 40
_NEWTON_TOLERANCE = 1e-10   # [eV]


@dataclass(frozen=True)
class Layer:
    """One layer: thickness [m], Semiconductor, and whether it is a well (carrier densities and the gain refer to the
    total thickness of the layers marked as wells)."""
    thickness: float
    material: Semiconductor
    well: bool = False

    def __post_init__(self):
        if not (math.isfinite(self.thickness) and self.thickness > 0.0):
            raise ValueError(f'a layer thickness must be finite and > 0 [m], got {self.thickness!r}')
        if not isinstance(self.material, Semiconductor):
            raise TypeError(f'a layer material must be a Semiconductor (ingaasp(...)), got {self.material!r}')


@dataclass(frozen=True)
class Stack:
    """Layers in growth direction on a substrate of the given lattice constant [m] (default InP); at least one well."""
    layers: tuple
    substrate_lattice: float = INP_LATTICE_CONSTANT

    def __post_init__(self):
        object.__setattr__(self, 'layers', tuple(self.layers))
        if not any(layer.well for layer in self.layers):
            raise ValueError('the stack needs at least one Layer(..., well=True): densities and gain refer to the '
                             'wells')
        if not (math.isfinite(self.substrate_lattice) and self.substrate_lattice > 0.0):
            raise ValueError(f'substrate_lattice must be > 0 [m], got {self.substrate_lattice!r}')
        temperatures = {layer.material.temperature for layer in self.layers}
        if len(temperatures) > 1:
            raise ValueError(f'the layer materials hold for different temperatures {sorted(temperatures)} K')

    @property
    def interfaces(self):
        """Layer boundaries [m], n_layers + 1 values, centred on 0."""
        edges = np.concatenate([[0.0], np.cumsum([layer.thickness for layer in self.layers])])
        return edges - 0.5 * edges[-1]

    @property
    def well_thickness(self):
        """Total thickness of the wells [m]."""
        return float(sum(layer.thickness for layer in self.layers if layer.well))

    @property
    def is_symmetric(self):
        """Whether the stack equals its mirror image."""
        return all(a.material == b.material and a.well == b.well and math.isclose(a.thickness, b.thickness,
                                                                                rel_tol=1e-9)
                   for a, b in zip(self.layers, reversed(self.layers)))


def quantum_wells(well, well_thickness, barrier, count=1, barrier_thickness=10e-9, outer_thickness=12e-9,
                  outer=None, substrate_lattice=INP_LATTICE_CONSTANT):
    """Stack of `count` equal wells with `barrier` layers between them and `outer` layers (default: the barrier
    material) at both ends. Wells that do not couple have the gain per well thickness of a single one: solve that."""
    if int(count) != count or count < 1:
        raise ValueError(f'quantum_wells needs a whole number of wells >= 1, got {count!r}')
    end = Layer(outer_thickness, barrier if outer is None else outer)
    layers = [end, Layer(well_thickness, well, well=True)]
    for _ in range(int(count) - 1):
        layers += [Layer(barrier_thickness, barrier), Layer(well_thickness, well, well=True)]
    return Stack((*layers, end), substrate_lattice)


# ---- spectral elements ----
def _gauss_lobatto(order):
    """Nodes, weights and derivative matrix D[i, j] = l_j'(x_i) of the Gauss-Lobatto points of a polynomial order."""
    legendre = np.polynomial.legendre.Legendre.basis(order)
    nodes = np.concatenate([[-1.0], np.sort(legendre.deriv().roots().real), [1.0]])
    values = legendre(nodes)
    weights = 2.0 / (order * (order + 1) * values ** 2)
    difference = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(difference, 1.0)
    derivative = values[:, None] / values[None, :] / difference
    np.fill_diagonal(derivative, 0.0)
    derivative[0, 0], derivative[-1, -1] = -0.25 * order * (order + 1), 0.25 * order * (order + 1)
    return nodes, weights, derivative


class _Operators:
    """Spectral-element matrices of a stack on the inner nodes, scaled by the diagonal mass matrix on both sides, so
    that a vector v holds sqrt(mass) x nodal values and v . v is the norm. Layer parameters are arrays per layer."""

    def __init__(self, stack, order, element_size):
        edges = stack.interfaces
        thicknesses = np.diff(edges)
        counts = np.maximum(np.ceil(thicknesses / element_size - 1e-9).astype(int), 1)
        self._layer = np.repeat(np.arange(counts.size), counts)           # layer of every element
        widths = np.repeat(thicknesses / counts, counts)
        starts = np.concatenate([left + np.arange(count) * (thickness / count)
                                 for left, count, thickness in zip(edges[:-1], counts, thicknesses)])
        nodes, weights, derivative = _gauss_lobatto(order)
        self._size = order * widths.size + 1
        node = order * np.arange(widths.size)[:, None] + np.arange(order + 1)    # (element, local node) -> node
        self._node = node
        self._flat = node[:, :, None] * self._size + node[:, None, :]
        self._weight = 0.5 * widths[:, None] * weights                           # (element, local node)
        mass = np.bincount(node.ravel(), self._weight.ravel(), self._size)
        self._scale = 1.0 / np.sqrt(mass)
        stiffness = derivative.T @ (weights[:, None] * derivative)
        self._stiffness = stiffness / (0.5 * widths[:, None, None])       # int l_i' l_j'
        self._gradient = np.broadcast_to(weights[:, None] * derivative, self._stiffness.shape)   # int l_i l_j'
        z = np.empty(self._size)
        z[node] = starts[:, None] + 0.5 * widths[:, None] * (nodes + 1.0)
        self.z = z[1:-1]
        self.scale = self._scale[1:-1]
        self.size = self._size - 2

    def _assemble(self, values, elements):
        entries = np.asarray(values, dtype=np.float64)[self._layer][:, None, None] * elements
        matrix = np.bincount(self._flat.ravel(), entries.ravel(), self._size ** 2).reshape(self._size, self._size)
        return (self._scale[:, None] * matrix * self._scale)[1:-1, 1:-1]

    def stiffness(self, values):
        """-d/dz a d/dz."""
        return self._assemble(values, self._stiffness)

    def gradient(self, values):
        """a d/dz; d/dz a is minus its transpose."""
        return self._assemble(values, self._gradient)

    def diagonal(self, values):
        """Multiplication by a (an interface node takes the mean of its elements): the diagonal."""
        entries = np.asarray(values, dtype=np.float64)[self._layer][:, None] * self._weight
        total = np.bincount(self._node.ravel(), entries.ravel(), self._size)
        return (total * self._scale ** 2)[1:-1]


def _lowest(matrix, first, last):
    """Eigenvalues and eigenvectors first..last (from 0) of a symmetric matrix."""
    from scipy.linalg import eigh
    return eigh(matrix, subset_by_index=[first, last], driver='evr', check_finite=False)


def _count_below(matrix, energy):
    from scipy.linalg import eigh
    return int(eigh(matrix, eigvals_only=True, subset_by_value=[-np.inf, energy], driver='evr',
                    check_finite=False).size)


# ---- Hamiltonians ----
def _layer_values(stack, function):
    return np.array([function(layer.material) for layer in stack.layers], dtype=np.float64)


def _hole_matrices(operators, stack, field):
    """(H0, [H1 of block +1, H1 of block -1], [H2 ...]) with H_s(k) = H0 + k H1 + k^2 H2 [eV]."""
    gamma1, gamma2, gamma3 = (_layer_values(stack, lambda m, key=key: getattr(m, key))
                              for key in ('gamma1', 'gamma2', 'gamma3'))
    edges = _layer_values(stack, lambda m: m.edges(stack.substrate_lattice))
    n = operators.size
    tilt = field * operators.z
    minus = (gamma1 - 2.0 * gamma2 + 1.0) / 6.0
    plus = gamma3 - minus
    zero = np.zeros((2 * n, 2 * n))
    diagonal = np.arange(n)
    constant = zero.copy()
    constant[:n, :n] = HBAR2_2M * operators.stiffness(gamma1 - 2.0 * gamma2)
    constant[n:, n:] = HBAR2_2M * operators.stiffness(gamma1 + 2.0 * gamma2)
    constant[diagonal, diagonal] -= operators.diagonal(edges[:, 1]) + tilt
    constant[n + diagonal, n + diagonal] -= operators.diagonal(edges[:, 2]) + tilt
    # S / k, and D' in weak form: int l_i D' l_j = -int D (l_i l_j)'
    mixing = 2.0 * math.sqrt(3.0) * HBAR2_2M * (operators.gradient(plus) - operators.gradient(minus).T)
    jump = operators.gradient(plus - minus)
    interface = -(jump + jump.T)
    linear, quadratic = [], []
    for sign in (1.0, -1.0):
        first, second = zero.copy(), zero.copy()
        first[:n, n:], first[n:, :n] = -mixing, -mixing.T
        first[n:, n:] = -2.0 * sign * HBAR2_2M * interface
        second[diagonal, diagonal] = HBAR2_2M * operators.diagonal(gamma1 + gamma2)
        second[n + diagonal, n + diagonal] = HBAR2_2M * operators.diagonal(gamma1 - gamma2)
        warping = -sign * HBAR2_2M * math.sqrt(3.0) * operators.diagonal(0.5 * (gamma2 + gamma3))
        second[diagonal, n + diagonal] = second[n + diagonal, diagonal] = warping
        linear.append(first)
        quadratic.append(second)
    return constant, linear, quadratic


class _ElectronMatrix:
    """H(k^2) of the electrons [eV], parabolic or at one energy of the energy-dependent mass."""

    def __init__(self, operators, stack, field):
        self._operators = operators
        mass = _layer_values(stack, lambda m: m.electron_mass)
        self._inverse = 1.0 / mass
        self._edges = _layer_values(stack, lambda m: m.edges(stack.substrate_lattice)[0])
        self._bend = (1.0 - mass) ** 2 / _layer_values(stack, lambda m: m.band_gap)
        self._potential = operators.diagonal(self._edges) + field * operators.z
        self._parabolic = self._kinetic(self._inverse)

    def _kinetic(self, inverse):
        return (HBAR2_2M * self._operators.stiffness(inverse), HBAR2_2M * self._operators.diagonal(inverse))

    def _matrix(self, kinetic, k_squared):
        matrix = kinetic[0].copy()
        np.fill_diagonal(matrix, np.diagonal(matrix) + k_squared * kinetic[1] + self._potential)
        return matrix

    def parabolic(self, k_squared):
        return self._matrix(self._parabolic, k_squared)

    def nonparabolic_state(self, k_squared, index, energy):
        """(energy, vector) of state `index` of the energy-dependent mass, by Newton steps from `energy`."""
        for _ in range(_NEWTON_STEPS):
            factor = 1.0 + self._bend * (energy - self._edges)
            if np.min(factor) <= 0.0:
                raise ValueError('nonparabolicity: the energy-dependent electron mass of a layer is not positive at '
                                 f'{energy:.4g} eV (barrier too high for this model); use nonparabolicity=False')
            values, vectors = _lowest(self._matrix(self._kinetic(self._inverse / factor), k_squared), index, index)
            vector = vectors[:, 0]
            stiffness, diagonal = self._kinetic(-self._inverse * self._bend / factor ** 2)
            slope = float(vector @ stiffness @ vector + k_squared * np.sum(diagonal * vector ** 2))   # <= 0
            step = (float(values[0]) - energy) / (1.0 - slope)
            energy += step
            if abs(step) < _NEWTON_TOLERANCE:
                return energy, vector
        raise RuntimeError(f'nonparabolicity: electron subband {index + 1} at k = {math.sqrt(k_squared):.4g} 1/m did '
                           f'not converge in {_NEWTON_STEPS} steps')


# ---- result ----
@dataclass(frozen=True, eq=False)
class Bands:
    """Subbands of a stack against the in-plane wavenumber k [1/m]. Index order: hole block, electron subband, hole
    subband, k. Subbands are numbered by energy at every k (from 0)."""
    stack: Stack
    k: np.ndarray                   # (n_k,) [1/m], from 0
    electron: np.ndarray            # (n_e, n_k) [eV], on the scale of Semiconductor.valence_edge; spin degenerate
    hole: np.ndarray                # (n_blocks, n_h, n_k) [eV]: hole energies = -electron energy on that scale
    block_weight: float             # hole states per listed one: 2 with one block (mirror-symmetric stack), else 1
    strength_te: np.ndarray         # (n_blocks, n_e, n_h, n_k) 2 |M|^2 / m_0 [eV], module header
    strength_tm: np.ndarray
    heavy_fraction: np.ndarray      # (n_blocks, n_h, n_k): share of the heavy-hole envelope
    z: np.ndarray                   # (n_z,) inner nodes [m]; envelopes at k = 0 in 1/sqrt(m)
    electron_envelopes: np.ndarray  # (n_e, n_z)
    heavy_envelopes: np.ndarray     # (n_h, n_z) of the first block
    light_envelopes: np.ndarray
    bound_electrons: int | None     # subbands below the outer barriers' flat-band edge; None without barriers
    bound_holes: int | None
    field: float                    # [V/m]

    @property
    def temperature(self):
        """Temperature [K] the band parameters hold for."""
        return self.stack.layers[0].material.temperature

    @property
    def transition_energies(self):
        """(n_e, n_h) transition energies at k = 0 [eV]."""
        return self.electron[:, None, 0] + self.hole[0, None, :, 0]


def _subband_count(requested, bound, carrier):
    if requested is not None:
        if int(requested) != requested or requested < 1:
            raise ValueError(f'{carrier}_subbands must be a whole number >= 1, got {requested!r}')
        return int(requested)
    if bound is None:
        raise ValueError('the stack begins or ends with a well, so no barrier edge says which subbands are bound: '
                         f'give {carrier}_subbands')
    if bound == 0:
        raise ValueError(f'the stack binds no {carrier} below the edge of its outer layers (thicker or deeper well, '
                         f'another offset), or give {carrier}_subbands to use states of the whole box')
    return bound


def solve_bands(stack, k_max=2.0e9, n_k=81, electron_subbands=None, hole_subbands=None, field=0.0,
                nonparabolicity=False, order=4, element_size=1.0e-9, model_check=SCRIPT_STRICT):
    """Bands of a Stack on n_k equidistant in-plane wavenumbers 0..k_max [1/m].

    electron_subbands / hole_subbands: how many to keep (default: those bound at k = 0, below the edges of both outer
    layers without field; heavy and light holes counted together). A larger number adds states of the box between the
    stack's ends, a crude continuum. field [V/m] along +z tilts the bands (quantum-confined Stark effect): subbands
    that sit mostly outside the wells at k = 0 are then refused, since a tilted barrier collects states at the end of
    the box (give fewer subbands or thinner outer barriers). nonparabolicity: energy-dependent electron mass (module
    header). order, element_size: polynomial order and largest element [m] of the discretisation."""
    k_max, field = float(k_max), float(field)
    if not (math.isfinite(k_max) and k_max > 0.0 and math.isfinite(field)):
        raise ValueError(f'solve_bands needs a finite k_max > 0 and a finite field, got {k_max!r}, {field!r}')
    if int(n_k) != n_k or n_k < 4 or int(order) != order or order < 1 or not element_size > 0.0:
        raise ValueError(f'solve_bands needs n_k >= 4, order >= 1 and element_size > 0, got {n_k!r}, {order!r}, '
                         f'{element_size!r}')
    operators = _Operators(stack, int(order), float(element_size))
    n = operators.size
    k = np.linspace(0.0, k_max, int(n_k))
    flat_electrons = _ElectronMatrix(operators, stack, 0.0)
    flat_holes = _hole_matrices(operators, stack, 0.0)[0]
    bound_electrons = bound_holes = None
    ends = (stack.layers[0], stack.layers[-1])
    if not any(layer.well for layer in ends):
        edges = [layer.material.edges(stack.substrate_lattice) for layer in ends]
        bound_electrons = _count_below(flat_electrons.parabolic(0.0), min(edge[0] for edge in edges))
        bound_holes = _count_below(flat_holes, min(-max(edge[1:]) for edge in edges))
    n_e = _subband_count(electron_subbands, bound_electrons, 'electron')
    n_h = _subband_count(hole_subbands, bound_holes, 'hole')
    if n_e > n or n_h > 2 * n:
        raise ValueError(f'the grid of {n} points cannot give {n_e} electron and {n_h} hole subbands; use a smaller '
                         'element_size')

    electrons = _ElectronMatrix(operators, stack, field) if field else flat_electrons
    constant, linear, quadratic = _hole_matrices(operators, stack, field)
    n_blocks = 1 if field == 0.0 and stack.is_symmetric else 2
    momentum = operators.diagonal(_layer_values(stack, lambda m: math.sqrt(m.kane_energy)))[:, None]
    electron = np.empty((n_e, k.size))
    hole = np.empty((n_blocks, n_h, k.size))
    strength_te, strength_tm = np.empty((2, n_blocks, n_e, n_h, k.size))
    heavy_fraction = np.empty((n_blocks, n_h, k.size))
    for i, wavenumber in enumerate(k):
        values, vectors = _lowest(electrons.parabolic(wavenumber ** 2), 0, n_e - 1)
        if nonparabolicity:
            vectors = vectors.copy()
            for state in range(n_e):
                guess = values[state] if i == 0 else electron[state, i - 1]
                values[state], vectors[:, state] = electrons.nonparabolic_state(wavenumber ** 2, state, float(guess))
        electron[:, i] = values
        weighted = momentum * vectors
        for block in range(n_blocks):
            matrix = constant + wavenumber * linear[block] + wavenumber ** 2 * quadratic[block]
            hole[block, :, i], states = _lowest(matrix, 0, n_h - 1)
            heavy, light = (weighted.T @ states[:n]) ** 2, (weighted.T @ states[n:]) ** 2
            strength_te[block, :, :, i] = 0.5 * heavy + light / 6.0
            strength_tm[block, :, :, i] = 2.0 / 3.0 * light
            heavy_fraction[block, :, i] = np.sum(states[:n] ** 2, axis=0)
            if i == 0 and block == 0:
                first_electrons, first_holes = vectors, states
    if field:
        inside = operators.diagonal([float(layer.well) for layer in stack.layers])
        for carrier, share in (('electron', inside @ first_electrons ** 2),
                               ('hole', inside @ (first_holes[:n] ** 2 + first_holes[n:] ** 2))):
            if np.min(share) < 0.5:
                state = int(np.argmin(share))
                model_check.refuse(
                    f'the field {field:.4g} V/m puts {carrier} subband {state + 1} mostly outside the wells '
                    f'({share[state]:.2f} of it inside): keep fewer {carrier}_subbands, or make the outer barriers '
                    'thinner', 'this state belongs to the tilted barrier at the end of the box: its energy depends on '
                    'the barrier thickness, and its carriers and transitions are counted as if it were a well state')
    return Bands(stack=stack, k=k, electron=electron, hole=hole, block_weight=2.0 / n_blocks, strength_te=strength_te,
                 strength_tm=strength_tm, heavy_fraction=heavy_fraction, z=operators.z,
                 electron_envelopes=_envelopes(first_electrons, operators.scale),
                 heavy_envelopes=_envelopes(first_holes[:n], operators.scale),
                 light_envelopes=_envelopes(first_holes[n:], operators.scale),
                 bound_electrons=bound_electrons, bound_holes=bound_holes, field=field)


def _envelopes(vectors, scale):
    """(state, z) nodal envelopes with a positive largest value."""
    envelopes = (scale[:, None] * vectors).T
    largest = np.take_along_axis(envelopes, np.argmax(np.abs(envelopes), axis=1)[:, None], axis=1)
    return envelopes * np.where(largest < 0.0, -1.0, 1.0)
