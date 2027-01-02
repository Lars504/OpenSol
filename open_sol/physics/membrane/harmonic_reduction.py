"""The driven film with stretching (T(omega) W + F1(W) = s f, one harmonic) on a small basis of real shapes: the operator
at one frequency or over a band (DrivenOperator), the reduced matrices, the cubic force as a tensor, its exact Jacobian
and the growth rates of a state (HarmonicReduction). Used by steady_states.py."""
# w = Re(W exp(j omega t)), T(omega) = K + j omega C - omega^2 M + X(omega) (X: port terms), F1 of stretching.py. F1 has no
# constant mass or time scale of its own, so all states of one drive, over any drive level and a band of frequencies,
# lie close to one small space: the linear response, the resonances near omega and the static answers to a few cubic
# forces. W = V a with V real and orthonormal (weights: the diagonal of |M|), a complex. V real keeps every in-plane
# solve real and the reduced T complex symmetric; the residual is made orthogonal to V (Galerkin), so a frequency shift
# of a state is wrong only by the square of what V leaves out.
#
# Force: N of a pair, N_ij = R(grad v_i x grad v_j), G_ijkl = int N_ij : (grad v_k x grad v_l), symmetric under i <-> j, k
# <-> l and (ij) <-> (kl). With a = x + j y: S_kl = 1/4 Re(a_i conj a_j) G_ijkl (from N0), D_kl = 1/8 a_i a_j G_ijkl (from
# 1/2 N2), F1 = S a + D conj(a). One in-plane solve per pair; a new shape adds pairs, the old ones are kept. A loss of the
# stretching acts on the part at 2 omega: D_kl = 1/8 a_i a_j (G + j H)_ijkl with H from N''_ij (stretching.py), of the
# same symmetries.
#
# Frequencies go in as the detuning d = omega - reference, T = (K - reference^2 M) - (2 reference d + d^2) M + j omega C + X:
# with omega itself the rounding of K - omega^2 M and of omega, 1e-16 of it, changes from step to step and is 1e-7 of a
# linewidth at Q = 1e9, more than a curve can be followed with. Formed once, at a reference on the resonance, it is a
# constant shift. Its products K v - reference^2 M v are formed in extended precision (at_reference): they cancel down to a
# linewidth, and the rounding of K v is 1e4 times that of the result on a fine mesh.
#
# Growth: in the frame of the drive W(t) changes slowly, T(omega - j d/dt) ~ T - j T' d/dt: -j T'(omega) dW/dt = -(T W + F1 -
# s f), T' = dT/domega = j C - 2 omega M + X'. A disturbance grows as exp(lambda t), lambda the eigenvalues of (j T')^-1 J
# with the real-split Jacobian J (F1 holds conj W, so J is linear over the reals only). Without stretching lambda = j
# (omega_r - omega): the decay of the amplitude of each resonance. Valid while |lambda| << omega.
import math

import numpy as np

BAND_TOLERANCE = 1e-9          # relative error of the port terms interpolated over the band (they hold the leakage)
_BAND_INTERVALS = (4, 8, 16, 32)   # Chebyshev points over the band, doubled until BAND_TOLERANCE
_POINT_STEP = 1e-4             # relative frequency step of the port terms' derivative at a single frequency
_RANK_TOLERANCE = 1e-10        # a new shape that keeps less than this of its norm beside the basis is dropped


class DrivenOperator:
    """T(omega) and the load at drive 1 on the free dofs of an assembled harmonic system, at one angular frequency
    (omega_high None) or over [omega_low, omega_high]: the port terms are interpolated over Chebyshev points there.
    drive_scale(omega): factor on every load that keeps the incident power over the band (needs ports; None: 1)."""

    def __init__(self, system, omega_low, omega_high=None, drive_scale=None):
        self.system = system
        self.drive_scale = drive_scale
        if system.pencil.fixed.size and np.any(system._fixed_value != 0.0):
            raise ValueError(f'{system.label()}: nonlinear steady states need every hold at w = 0')
        self._read_matrices(system)
        self.load = np.array(system.load_vector()[self.free], dtype=np.complex128)
        self.weights = np.abs(self.mass.diagonal())
        if not np.all(self.weights > 0.0):   # a dof of massless film (areal_density 0): a small weight of its own
            self.weights = np.maximum(self.weights, 1e-12 * self.weights.max())
        self.omega_low = float(omega_low)
        self.omega_high = float(omega_low if omega_high is None else omega_high)
        self.reference = 0.5 * (self.omega_low + self.omega_high)   # [rad/s] of the detunings (module header)
        self.has_ports = system.frequency_terms(self.omega_low)[0] is not None
        if drive_scale is not None and not self.has_ports:
            raise ValueError(f'{system.label()}: a drive given as incident power needs a port')
        self.nodes = self._nodes()

    def _read_matrices(self, system) -> None:
        pencil = system.pencil
        self.free = pencil.free
        self.stiffness, self.mass = pencil.part('stiffness'), pencil.part('mass')
        self.damping = pencil.part('damping') if pencil.has_damping else None

    def _stiffness_product(self, vectors):
        return self.stiffness @ vectors

    def release(self) -> None:
        """Free what the operator factored itself (nothing here)."""

    def _nodes(self) -> np.ndarray:
        """Interpolation points of the port terms, their matrices and loads read there."""
        self.port_matrices, self.port_loads = [], []
        if not self.has_ports:
            return np.array([self.omega_low])
        if self.omega_high == self.omega_low:
            nodes = self.omega_low * (1.0 + _POINT_STEP * np.array([-1.0, 0.0, 1.0]))
            self._read(nodes)
            return nodes
        middle, half = 0.5 * (self.omega_high + self.omega_low), 0.5 * (self.omega_high - self.omega_low)
        previous = None
        for count in _BAND_INTERVALS:
            nodes = middle - half * np.cos(np.pi * np.arange(count + 1) / count)
            self._read(nodes)
            if previous is not None and self._band_error(nodes, *previous) <= BAND_TOLERANCE:
                return nodes
            previous = nodes, self.port_matrices, self.port_loads
        raise ValueError(f'{self.system.label()}: the port terms change too sharply between '
                         f'{self.omega_low / (2.0 * math.pi):.6g} and {self.omega_high / (2.0 * math.pi):.6g} Hz: a guide '
                         'mode of a port has its cut-off there or close by; sweep each side of the cut-off by itself')

    def _read(self, nodes) -> None:
        self.port_matrices, self.port_loads = [], []
        for omega in nodes:
            matrix, load = self.exact_ports(omega)
            self.port_matrices.append(matrix)
            self.port_loads.append(load)

    def exact_ports(self, omega) -> tuple:
        """(free x free CSR of the port terms, their load) at omega, not interpolated. With drive_scale the change of
        `load` counts there too: load + this one = drive_scale (load + port load)."""
        matrix, load = self.system.frequency_terms(float(omega))
        load = load[self.free]
        if self.drive_scale is not None:
            scale = self.drive_scale(float(omega))
            load = scale * load + (scale - 1.0) * self.load
        return matrix.tocsr()[self.free][:, self.free], load

    def _band_error(self, nodes, old_nodes, old_matrices, old_loads) -> float:
        """Largest relative error of the coarser interpolation at the points it has not seen."""
        worst = 0.0
        for index in range(1, len(nodes), 2):
            weights = lagrange_weights(old_nodes, nodes[index])
            matrix = sum(weight * part for weight, part in zip(weights, old_matrices))
            load = sum(weight * part for weight, part in zip(weights, old_loads))
            exact, exact_load = self.port_matrices[index], self.port_loads[index]
            difference = (matrix - exact).tocsr()
            worst = max(worst, np.abs(difference.data).max(initial=0.0) / max(np.abs(exact.data).max(initial=0.0),
                                                                               1e-300))
            if np.any(exact_load != 0.0):
                worst = max(worst, float(np.abs(load - exact_load).max() / np.abs(exact_load).max()))
        return worst

    def port_weights(self, omega) -> tuple:
        """Weights of the interpolation points for the port terms and for their derivative at omega."""
        values = lagrange_weights(self.nodes, omega)
        return values, values @ differentiation_matrix(self.nodes) if len(self.nodes) > 1 else np.zeros(1)

    def at_reference(self, vectors) -> np.ndarray:
        """(K - reference^2 M) of free-dof columns, summed in extended precision (module header)."""
        wide = np.asarray(vectors).astype(np.clongdouble if np.iscomplexobj(vectors) else np.longdouble)
        result = self._stiffness_product(wide) - np.longdouble(self.reference) ** 2 * (self.mass @ wide)
        return result.astype(np.complex128 if np.iscomplexobj(result) else np.float64)

    def apply(self, detuning, vector) -> np.ndarray:
        """T(reference + detuning) W with the exact port terms."""
        omega = self.reference + detuning
        result = self.at_reference(vector) - detuning * (2.0 * self.reference + detuning) * (self.mass @ vector)
        if self.damping is not None:
            result = result + 1j * omega * (self.damping @ vector)
        if self.has_ports:
            result = result + self.exact_ports(omega)[0] @ vector
        return result

    def load_at(self, omega) -> np.ndarray:
        """The load of drive level 1 at omega with the exact port terms."""
        return self.load + self.exact_ports(omega)[1] if self.has_ports else self.load


def lagrange_weights(nodes, position) -> np.ndarray:
    """Weights of the values at the nodes in their interpolating polynomial at `position` (barycentric)."""
    distance = position - nodes
    if np.any(distance == 0.0):
        return (distance == 0.0).astype(np.float64)
    weights = _barycentric(nodes) / distance
    return weights / weights.sum()


def _barycentric(nodes) -> np.ndarray:
    span = 0.25 * (nodes.max() - nodes.min()) if len(nodes) > 1 else 1.0
    differences = (nodes[:, None] - nodes[None, :]) / span
    np.fill_diagonal(differences, 1.0)
    return 1.0 / np.prod(differences, axis=1)


def differentiation_matrix(nodes) -> np.ndarray:
    """D with (D f)_i the derivative at node i of the polynomial through f."""
    weights = _barycentric(nodes)
    differences = nodes[:, None] - nodes[None, :]
    np.fill_diagonal(differences, 1.0)
    matrix = (weights[None, :] / weights[:, None]) / differences
    np.fill_diagonal(matrix, 0.0)
    np.fill_diagonal(matrix, -matrix.sum(axis=1))
    return matrix


class HarmonicReduction:
    """The equation of the module header on the basis V (free dofs, m), grown by extend(). stretching: StretchingBase
    of the same free dofs."""

    def __init__(self, operator, stretching):
        self.operator = operator
        self.stretching = stretching
        size = operator.free.size
        self.basis = np.zeros((size, 0))
        self.force_tensor = np.zeros((0, 0, 0, 0))
        self.loss_tensor = np.zeros((0, 0, 0, 0)) if stretching.lossy else None    # H
        self._gradients = []                    # per shape (rows, points) on the run backend
        self._tensions = []                     # N of each shape alone, R(1/2 grad v x grad v)
        self._kept = {}                         # the last linear() per detuning

    @property
    def size(self) -> int:
        return self.basis.shape[1]

    # ---- the basis ----
    def split_norm(self, vectors) -> np.ndarray:
        """Norm of free-dof columns in the weights of the basis."""
        return np.sqrt(np.sum(self.operator.weights[:, None] * np.abs(vectors.reshape(len(vectors), -1)) ** 2, axis=0))

    def beside_basis(self, vectors) -> np.ndarray:
        """The part of (complex) free-dof columns the basis does not hold."""
        for _ in range(2):   # the second pass removes the round-off of the first
            vectors = vectors - self.basis @ (self.basis.T @ (self.operator.weights[:, None] * vectors))
        return vectors

    def extend(self, vectors, tolerance=_RANK_TOLERANCE) -> int:
        """Add the real and imaginary parts of free-dof columns, each column scaled to its own size: what lies beside
        the basis with a singular value above tolerance; returns the number of new shapes."""
        vectors = np.asarray(vectors).reshape(self.basis.shape[0], -1)
        norms = self.split_norm(vectors)
        vectors = vectors[:, norms > 0.0] / norms[norms > 0.0]
        rest = self.beside_basis(np.concatenate((vectors.real, vectors.imag), axis=1))
        root = np.sqrt(self.operator.weights)[:, None]
        left, values, _ = np.linalg.svd(root * rest, full_matrices=False)
        new = left[:, values > max(tolerance, _RANK_TOLERANCE)] / root
        if not new.shape[1]:
            return 0
        new = self.beside_basis(new)
        new = new / self.split_norm(new)
        first = self.size
        self.basis = np.concatenate((self.basis, new), axis=1)
        self.project()
        self._grow_tensor(first)
        return new.shape[1]

    def project(self) -> None:
        """The matrices of the basis at the operator's reference."""
        operator, basis = self.operator, self.basis
        self._at_reference = basis.T @ operator.at_reference(basis)
        self.mass = basis.T @ (operator.mass @ basis)
        self._damping = None if operator.damping is None else basis.T @ (operator.damping @ basis)
        self._load = basis.T @ operator.load
        self._port_matrices = (np.stack([basis.T @ (matrix @ basis) for matrix in operator.port_matrices])
                               if operator.has_ports else None)
        self._port_loads = (np.stack([basis.T @ load for load in operator.port_loads]) if operator.has_ports else None)
        self._kept = {}

    def _grow_tensor(self, first) -> None:
        """G of the pairs with a shape from `first` on (one in-plane solve each), the others kept."""
        stretch, xp = self.stretching, self.stretching.xp
        count = self.size
        shapes = [xp.asarray(self.basis[:, index]) for index in range(count)]
        for shape in shapes[first:]:
            self._gradients.append(stretch.gradient(shape))
            self._tensions.append(stretch.evaluate(shape)[2])
        tensors = []
        for kept in (self.force_tensor, self.loss_tensor):
            tensors.append(None if kept is None else np.zeros((count,) * 4))
            if kept is not None:
                tensors[-1][:first, :first, :first, :first] = kept
        gradients = xp.stack(self._gradients, axis=-1)            # (rows, points, m)
        weighted = gradients * stretch.weights[None, :, None]
        for later in range(first, count):
            for earlier in range(later + 1):
                if earlier == later:
                    tension = 2.0 * self._tensions[later]
                else:
                    both = stretch.evaluate(shapes[earlier] + shapes[later])[2]
                    tension = both - self._tensions[earlier] - self._tensions[later]
                for tensor, lost in zip(tensors, (False, True)):
                    if tensor is None:
                        continue
                    part = stretch.loss_tension(tension) if lost else tension
                    block = _pair_block(xp, part[..., None], gradients, weighted)
                    block = np.asarray(block.get() if hasattr(block, 'get') else block)
                    tensor[earlier, later] = tensor[later, earlier] = block
                    tensor[:, :, earlier, later] = tensor[:, :, later, earlier] = block
        self.force_tensor, self.loss_tensor = tensors

    def full(self, coordinates) -> np.ndarray:
        """W on the free dofs (system units)."""
        return self.basis @ coordinates

    def coordinates_of(self, vectors) -> np.ndarray:
        """Coordinates of the part of free-dof columns the basis holds."""
        return self.basis.T @ (self.operator.weights.reshape((-1,) + (1,) * (np.ndim(vectors) - 1)) * vectors)

    # ---- the equation ----
    def linear(self, detuning) -> tuple:
        """(T, dT/domega, f, df/domega) on the basis at reference + detuning (drive level 1)."""
        kept = self._kept.get(detuning)
        if kept is not None:
            return kept
        reference = self.operator.reference
        omega = reference + detuning
        matrix = self._at_reference - detuning * (2.0 * reference + detuning) * self.mass
        derivative = -2.0 * omega * self.mass
        load, load_derivative = self._load, np.zeros(self.size, dtype=np.complex128)
        if self._damping is not None:
            matrix = matrix + 1j * omega * self._damping
            derivative = derivative + 1j * self._damping
        if self._port_matrices is not None:
            values, slopes = self.operator.port_weights(omega)
            matrix = matrix + np.tensordot(values, self._port_matrices, axes=1)
            derivative = derivative + np.tensordot(slopes, self._port_matrices, axes=1)
            load = load + values @ self._port_loads
            load_derivative = slopes @ self._port_loads
        self._kept = {detuning: (matrix.astype(np.complex128), derivative.astype(np.complex128), load, load_derivative)}
        return self._kept[detuning]

    def stretching_terms(self, a, detuning=None) -> tuple:
        """(S real, D complex) of a state (module header): F1 = S a + D conj(a), the same at every detuning."""
        size = self.size
        x, y = a.real, a.imag
        mixed = np.outer(x, y)
        products = np.stack((0.25 * (np.outer(x, x) + np.outer(y, y)), 0.125 * (np.outer(x, x) - np.outer(y, y)),
                             0.125 * (mixed + mixed.T))).reshape(3, size * size)
        steady, real, imaginary = (products @ self.force_tensor.reshape(size * size, size * size)).reshape(3, size, size)
        double = real + 1j * imaginary
        if self.loss_tensor is not None:
            real, imaginary = (products[1:] @ self.loss_tensor.reshape(size * size, size * size)).reshape(2, size, size)
            double = double + 1j * (real + 1j * imaginary)
        return steady, double

    def force(self, a, detuning=None) -> np.ndarray:
        """F1 on the basis."""
        steady, double = self.stretching_terms(a)
        return steady @ a + double @ a.conj()

    def force_by_detuning(self, a, detuning):
        """dF1 / domega (None: 0)."""

    def force_and_slopes(self, a, detuning=None) -> tuple:
        """(F1, dF1/dx, dF1/dy) for a = x + j y; the slopes are complex (m, m), row: equation."""
        steady, double = self.stretching_terms(a)
        size = self.size
        flat = self.force_tensor.reshape(size, size ** 3)
        along_x = (a.real @ flat).reshape(size, size, size)      # x_i G_ijkl
        along_y = (a.imag @ flat).reshape(size, size, size)

        def pair(first, second):                                # sum_ik first_i G_ijkl second_k, (j, l)
            return np.einsum('jkl,k->jl', first, second)
        xx, xy, yy = pair(along_x, a.real), pair(along_x, a.imag), pair(along_y, a.imag)
        yx = xy.T
        turned = 0.25 * (xx + yy + 1j * (yx - xy)).T                 # 1/4 a_i conj(a_k) G_ijkl, (l, j)
        if self.loss_tensor is not None:
            turned = turned + 0.25j * np.einsum('jkl,k->lj', (a @ self.loss_tensor.reshape(size, size ** 3)).reshape(
                size, size, size), a.conj())
        slope_x = steady + double + 0.5 * (xx + 1j * xy).T + turned
        slope_y = 1j * steady - 1j * double + 0.5 * (yx + 1j * yy).T + 1j * turned
        return steady @ a + double @ a.conj(), slope_x, slope_y

    def growth_rates(self, detuning, slope_x, slope_y, vectors=False):
        """Eigenvalues lambda [1/s] (2 m,) of a state from its slopes (module header), rightmost first; with vectors
        also their real-split columns."""
        matrix, derivative = self.linear(detuning)[:2]
        jacobian = np.concatenate((matrix + slope_x, 1j * matrix + slope_y), axis=1)
        flow = np.linalg.solve(1j * derivative, jacobian)
        split = np.concatenate((flow.real, flow.imag))
        if not vectors:
            rates = np.linalg.eigvals(split)
            return rates[np.argsort(-rates.real)]
        rates, columns = np.linalg.eig(split)
        order = np.argsort(-rates.real)
        return rates[order], columns[:, order]


def _pair_block(xp, tension, gradients, weighted):
    """int N : (grad v_k x grad v_l) (m, m) of one N (strain rows, points, 1)."""
    if len(gradients) == 1:
        return (tension[0] * weighted[0]).T @ gradients[0]
    along_x = tension[0] * weighted[0] + tension[2] * weighted[1]
    along_y = tension[2] * weighted[0] + tension[1] * weighted[1]
    return along_x.T @ gradients[0] + along_y.T @ gradients[1]
