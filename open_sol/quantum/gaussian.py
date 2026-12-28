"""Linear open quantum systems (Gaussian, host numpy, scipy inside functions): GaussianSystem built from named modes,
a quadratic Hamiltonian, Lindblad channels and Brownian baths, compiled into a LinearModel for steady covariances,
vectorised transfer functions and spectra, homodyne-conditioned covariances and measurement-based feedback."""
# Units and frame: hbar = 1 inside (H in rad/s); frequencies of spectra are analysis frequencies f [Hz], W = 2 pi f;
# every rate here is an angular / energy rate [rad/s]. a(t) ~ exp(-i omega t) in the frame of the drive; Fourier
# f(W) = int f(t) exp(+i W t) dt.
# State r = (X_1, P_1, ..., X_n, P_n), X = (a + a^dag) / sqrt(2), P = (a - a^dag) / (i sqrt(2)), [r_i, r_j] = i Omega_ij,
# Omega = direct sum of [[0, 1], [-1, 0]]. H = (1/2) r^T G r (G real symmetric): dr/dt = Omega G r.
# Lindblad channel k: L_k = c_k^T r (c_k complex, sqrt(rad/s)); adjoint dissipator D(r_j) = (L^dag [r_j, L] + [L^dag,
# r_j] L) / 2 = -(Omega Im(c c^dag) r)_j = (Omega Im(c* c^T) r)_j, so A = Omega (G + Im(C^dag C)), C rows c_k^T.
# Input noise of channel k (Gardiner-Collett, b_in white, [b_in(t), b_in^dag(t')] = delta(t - t')): -[r, L^dag] b_in +
# b_in^dag [r, L] = B_k (X_in, P_in)^T with B_k = sqrt(2) Omega [-Im c_k, Re c_k] (2n x 2). Output b_out = b_in + L:
# r_out,k = r_in,k + K_k r, K_k = sqrt(2) [Re c_k^T; Im c_k^T]. L = sqrt(kappa) a: c = sqrt(kappa / 2) (1, i) at the
# mode, A = -kappa / 2, B = -sqrt(kappa) I, K = sqrt(kappa) I (kappa = energy decay rate).
# Inputs are white: <r_in(t) r_in(t')^T> = (V_in + i J_in / 2) delta(t - t'), V_in the symmetrised 2 x 2 covariance
# (vacuum I / 2), J_in = [[0, 1], [-1, 0]].
# Brownian bath of a mode with dX/dt = Omega_m P (Q >> 1, not rotating-wave): drift -Gamma on P, one real noise xi on
# P with column (0, sqrt(2 Gamma)) and variance n_th + 1/2: D_pp = Gamma (2 n_th + 1), equilibrium V = (n_th + 1/2) I.
# Its unsymmetrised spectrum is taken as n_th + 1/2 + W / (2 Omega_m): the odd part is exact for an Ohmic bath (S(W)
# - S(-W) = W / Omega_m), the even part white at n_th(Omega_m) (accurate within the mechanical lines; far from them,
# |W| > (2 n_th + 1) Omega_m, that bath term alone can go negative). A Brownian bath breaks the exact commutator
# identities below (its drift -Gamma has no white commutator partner), so the commutator checks refuse it.
# Steady covariance (every Re eig(A) < 0, else UnstableSystemError naming the largest growth rate): A V + V A^T + D = 0,
# D = sum_k B_k V_in,k B_k^T (scipy solve_continuous_lyapunov; residual checked, RESIDUAL_LIMIT). Forward accuracy ~
# eps x (largest rate / smallest damping): ~1e-6 at Q = 1e10.
# Transfer functions: r(W) = (-i W - A)^-1 B r_in(W); system rows R: T = R (-i W - A)^-1 B; outputs T_k = S_k + K_k
# (-i W - A)^-1 B (S_k picks channel k's own input). Spectra S_sym(W) = T V_in T^dag (two-sided per Hz: int S df over
# all f = covariance), S(W) = T (V_in + i J_in / 2) T^dag unsymmetrised. One eigendecomposition A = U diag(l) U^-1 serves
# every W: R (-i W - A)^-1 B = (R U) diag(1 / (-i W - l)) (U^-1 B); when cond(U) > EIGEN_CONDITION_LIMIT (defective or
# near-defective A, e.g. an exceptional point) a batched np.linalg.solve over W is used instead ('auto').
# Commutator identities (Lindblad channels only, exact): A Omega + Omega A^T + sum_k B_k J B_k^T = 0
# (commutator_residual) and T(W) J_in T(W)^dag = J_out at every W (output_commutator_error).
# Homodyne of channel k at angle theta (u = (cos, sin)), efficiency eta: dy = C_m r dt + dW, C_m = sqrt(2 eta) u^T K_k,
# noise variance R = 2 eta u^T V_in,k u + (1 - eta), cross covariance with the process noise N = sqrt(2 eta) B_k V_in,k u.
# Conditional covariance: A V + V A^T + D - (V C^T + N) R^-1 (V C^T + N)^T = 0 (scipy solve_continuous_are(A^T, C^T, D,
# R, s=N), the stabilising solution: A - L C stable, L = (V C^T + N) R^-1). The Schur method must reorder the
# Hamiltonian pencil's pairs -g +- i W / +g +- i W apart; LAPACK refuses that swap when g / |H| ~ 1e-8 (a Q ~ 1e7 mode
# beside a 50 GHz cavity: g ~ 1e3, |H| ~ 1e11 rad/s). A stable drift then takes Newton-Kleinman: gain L_0 = 0 (A
# stable), V_k the error covariance of gain L_k, (A - L_k C) V_k + V_k (A - L_k C)^T + D - N L_k^T - L_k N^T + L_k R
# L_k^T = 0 (Bartels-Stewart, no reordering), L_{k+1} = (V_k C^T + N) R^-1: every A - L_k C stable, V_k falls
# monotonically to the stabilising solution (quadratically near it).
# Feedback (state augmentation): y = C_m r + sqrt(2 eta) u^T r_in,k + sqrt(2 (1 - eta)) u^T r_det (r_det a vacuum input
# of the detector loss); filter dz/dt = A_f z + b_f y; force a (c_f^T z + d_f y) added to dr/dt (a = actuator column):
# A' = [[A + d_f a C_m, a c_f^T], [b_f C_m, A_f]], every input column extended by its share of y.
# Output that drives the modes (`feed_output`: absorbed light that heats): dr/dt += F r_out,k, r_out,k = r_in,k + K_k r,
# so A += F K_k and B_k += F; that output is used up and no longer listed.
import math
from dataclasses import dataclass

import numpy as np

from ..core.model_check import STRICT
from .measures import symplectic_eigenvalues, symplectic_form

EIGEN_CONDITION_LIMIT = 1e6   # cond(U) above which the eigen path would lose > ~1e-10: batched solve instead
MARGINAL_FRACTION = 1e-14     # max Re eig(A) >= -this x max |eig(A)| counts as undamped (raised)
# relative residual of the Lyapunov / Riccati solutions above which they raise (LinearModel.model_check overrides a
# finite one)
RESIDUAL_LIMIT = 1e-8
NEWTON_TOLERANCE = 1e-13      # relative Riccati residual at which the Newton-Kleinman fallback stops
NEWTON_MAX_STEPS = 100        # Newton-Kleinman steps before it raises (V_k ~halves per step far from the solution)
TRANSFER_METHODS = ('auto', 'eigen', 'solve')
CHANNEL_KINDS = ('port', 'absorption', 'radiation')
_J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
_TWO_PI = 2.0 * math.pi


class UnstableSystemError(ValueError):
    """The linearised system has a growing or undamped mode (at or above an instability threshold): the linear
    steady state does not exist."""


# ---- validation and input states ----
def _finite(name, value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return value


def nonnegative(name, value):
    """float(value) >= 0 (ValueError naming it otherwise)."""
    value = _finite(name, value)
    if value < 0.0:
        raise ValueError(f'{name} must be >= 0, got {value!r}')
    return value


def positive(name, value):
    """float(value) > 0 (ValueError naming it otherwise)."""
    value = _finite(name, value)
    if value <= 0.0:
        raise ValueError(f'{name} must be > 0, got {value!r}')
    return value


def efficiency_value(value, name='efficiency'):
    """float(value) in (0, 1] (ValueError otherwise)."""
    value = _finite(name, value)
    if not 0.0 < value <= 1.0:
        raise ValueError(f'{name} must be in (0, 1], got {value!r}')
    return value


def input_covariance(matrix):
    """Validated float64 2 x 2 symmetrised input covariance (vacuum I / 2): symmetric, positive and admissible
    (det >= 1/4, i.e. V + i J / 2 >= 0); None gives the vacuum."""
    if matrix is None:
        return vacuum_input()
    value = np.array(matrix, dtype=np.float64)
    if value.shape != (2, 2) or not np.all(np.isfinite(value)):
        raise ValueError(f'an input covariance must be a finite 2 x 2 matrix, got shape {value.shape}')
    if abs(value[0, 1] - value[1, 0]) > 1e-12 * float(np.max(np.abs(value))):
        raise ValueError(f'the input covariance is not symmetric: {value.tolist()}')
    value = 0.5 * (value + value.T)
    determinant = float(np.linalg.det(value))
    if value[0, 0] <= 0.0 or value[1, 1] <= 0.0 or determinant < 0.25 * (1.0 - 1e-12):
        raise ValueError(f'the input covariance violates the uncertainty relation (needs positive diagonal and det >= '
                         f'1/4, vacuum = I/2): det {determinant!r}, matrix {value.tolist()}')
    return value


def vacuum_input():
    """Vacuum (or coherent-state) input covariance I / 2."""
    return 0.5 * np.eye(2)


def thermal_input(occupation):
    """Thermal input covariance (n + 1/2) I of mean occupation n >= 0."""
    return (nonnegative('thermal occupation', occupation) + 0.5) * np.eye(2)


def squeezed_input(squeezing_db, angle=0.0, antisqueezing_db=None):
    """Squeezed input covariance (1/2) R(angle) diag(10^(-squeezing_db / 10), 10^(antisqueezing_db / 10)) R^T:
    squeezing_db >= 0 dB below shot noise in the quadrature at `angle` [rad] (X cos + P sin), antisqueezing_db (None =
    squeezing_db: pure) above it in the orthogonal one; antisqueezing_db < squeezing_db is unphysical (raised)."""
    squeezing_db = nonnegative('squeezing_db', squeezing_db)
    antisqueezing_db = squeezing_db if antisqueezing_db is None else nonnegative('antisqueezing_db', antisqueezing_db)
    if antisqueezing_db < squeezing_db * (1.0 - 1e-12):
        raise ValueError(f'antisqueezing_db ({antisqueezing_db!r}) below squeezing_db ({squeezing_db!r}) violates the '
                         'uncertainty relation')
    cos, sin = math.cos(angle), math.sin(angle)
    rotation = np.array([[cos, -sin], [sin, cos]])
    diagonal = np.diag([10.0 ** (-squeezing_db / 10.0), 10.0 ** (antisqueezing_db / 10.0)])
    return 0.5 * rotation @ diagonal @ rotation.T


def rotated_input(matrix, angle):
    """An input covariance given in a frame rotated by `angle` [rad] expressed in the system frame: R V R^T (a
    quadrature at angle t of the given frame is the one at t + angle of the system frame)."""
    cos, sin = math.cos(angle), math.sin(angle)
    rotation = np.array([[cos, -sin], [sin, cos]])
    return rotation @ input_covariance(matrix) @ rotation.T


def physical_check(covariance, tolerance=1e-9):
    """Smallest symplectic eigenvalue of a quantum covariance (vacuum 1/2); ValueError when it is below 1/2 by more
    than tolerance x 1/2 (the state violates the uncertainty relation)."""
    smallest = float(symplectic_eigenvalues(covariance)[0])
    if smallest < 0.5 * (1.0 - tolerance):
        raise ValueError(f'the covariance violates the uncertainty relation: smallest symplectic eigenvalue '
                         f'{smallest!r} < 1/2')
    return smallest


@dataclass(frozen=True, eq=False)
class DecayChannel:
    """One decay channel of a mode: name, linewidth kappa_k / (2 pi) [Hz] (energy decay rate, FWHM), kind ('port':
    an accessible input / output, 'absorption', 'radiation') and the input state's 2 x 2 symmetrised covariance (None
    = vacuum)."""
    name: str
    linewidth: float
    kind: str = 'port'
    input_covariance: object = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f'a decay channel needs a non-empty name, got {self.name!r}')
        nonnegative(f"linewidth of channel '{self.name}'", self.linewidth)
        if self.kind not in CHANNEL_KINDS:
            raise ValueError(f"channel '{self.name}': kind must be one of {CHANNEL_KINDS}, got {self.kind!r}")
        if self.input_covariance is not None:
            input_covariance(self.input_covariance)

    @property
    def kappa(self):
        """Energy decay rate [rad/s] = 2 pi linewidth."""
        return _TWO_PI * float(self.linewidth)


def total_kappa(channels):
    """Sum of the channels' energy decay rates [rad/s] (> 0 required)."""
    kappa = sum(channel.kappa for channel in channels)
    if not kappa > 0.0:
        raise ValueError('the decay channels sum to a zero linewidth: give at least one channel a linewidth > 0')
    return kappa


def unique_channels(channels):
    """Tuple of DecayChannels with unique names (ValueError otherwise)."""
    channels = tuple(channels)
    if not channels or not all(isinstance(channel, DecayChannel) for channel in channels):
        raise ValueError('channels must be a non-empty sequence of DecayChannel')
    names = [channel.name for channel in channels]
    if len(set(names)) != len(names):
        raise ValueError(f'channel names must be unique, got {names}')
    return channels


def _angular(frequencies):
    """W = 2 pi f [rad/s] of finite analysis frequencies f [Hz] (scalar or 1D)."""
    values = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f'frequencies must be a non-empty finite 1D array [Hz], got shape {values.shape}')
    return _TWO_PI * values


# ---- the compiled linear model ----
@dataclass(frozen=True, eq=False)
class NoiseInput:
    """One white noise input of a LinearModel: columns (N, q) of the drift equation, symmetrised covariance (q, q),
    commutator matrix (q, q) (J of a Lindblad input, 0 for classical noise) and, for a Brownian bath, the oscillator
    frequency [rad/s] of its Ohmic odd part (0 = none)."""
    name: str
    columns: np.ndarray
    covariance: np.ndarray
    commutator: np.ndarray
    ohmic_frequency: float = 0.0

    @property
    def size(self):
        return self.columns.shape[1]


class LinearModel:
    """Compiled linear system dr/dt = A r + sum_k columns_k r_in,k with outputs r_out,k = r_in,k + K_k r: drift A (N,
    N), NoiseInputs, outputs {channel: (K (2, N), input index)}. The first n_quantum = 2 n_modes states are the mode
    quadratures, any further ones classical filter states (feedback). Built by GaussianSystem.model() or
    with_feedback; keep one for repeated spectra (the eigendecomposition is cached). model_check (a core.model_check
    ModelCheck, handed on by with_feedback; may be set later) overrides an inaccurate covariance solve. used_up: names
    of Lindblad inputs whose output drives the modes and is not listed (GaussianSystem.feed_output)."""

    def __init__(self, drift, inputs, outputs, mode_names, n_quantum, model_check=STRICT, used_up=()):
        self.model_check = model_check
        self.used_up = frozenset(used_up)
        drift = np.array(drift, dtype=np.float64)
        if drift.ndim != 2 or drift.shape[0] != drift.shape[1] or not np.all(np.isfinite(drift)):
            raise ValueError(f'the drift must be a finite square matrix, got shape {drift.shape}')
        self.drift = drift
        self.drift.setflags(write=False)
        self.inputs = tuple(inputs)
        names = [item.name for item in self.inputs]
        if len(set(names)) != len(names):
            raise ValueError(f'input names must be unique, got {names}')
        for item in self.inputs:
            if item.columns.shape[0] != drift.shape[0]:
                raise ValueError(f"input '{item.name}': {item.columns.shape[0]} rows for {drift.shape[0]} states")
        self.outputs = dict(outputs)
        self.mode_names = tuple(mode_names)
        self.n_quantum = int(n_quantum)
        self._input_index = {name: index for index, name in enumerate(names)}
        offsets = np.cumsum([0] + [item.size for item in self.inputs])
        self._slices = [slice(int(start), int(stop)) for start, stop in zip(offsets[:-1], offsets[1:])]
        self.n_noise = int(offsets[-1])
        self._columns = (np.hstack([item.columns for item in self.inputs]) if self.inputs
                         else np.zeros((drift.shape[0], 0)))
        self._eigen = None

    # -- structure --
    @property
    def dimension(self):
        return self.drift.shape[0]

    @property
    def n_classical(self):
        """Number of classical (filter) states after the mode quadratures."""
        return self.dimension - self.n_quantum

    def mode_slots(self, mode):
        """(X, P) state indices of a mode name."""
        if mode not in self.mode_names:
            raise ValueError(f'unknown mode {mode!r}; modes: {self.mode_names}')
        index = 2 * self.mode_names.index(mode)
        return index, index + 1

    def quadrature(self, mode, angle=0.0):
        """Row vector (N,) of X_angle = X cos + P sin of a mode."""
        row = np.zeros(self.dimension)
        x_slot, p_slot = self.mode_slots(mode)
        row[x_slot], row[p_slot] = math.cos(angle), math.sin(angle)
        return row

    def input_slice(self, name):
        """Slice of input `name` in the stacked noise vector."""
        if name not in self._input_index:
            raise ValueError(f'unknown input {name!r}; inputs: {list(self._input_index)}')
        return self._slices[self._input_index[name]]

    def _output(self, channel):
        if channel not in self.outputs:
            raise ValueError(f'unknown output channel {channel!r}; channels: {list(self.outputs)}')
        return self.outputs[channel]

    # -- stability --
    def eigenvalues(self):
        """Eigenvalues of the drift [rad/s] (growth rates = real parts)."""
        return np.linalg.eigvals(self.drift)

    def check_stable(self):
        """Largest real part of the drift's eigenvalues [rad/s]; UnstableSystemError when it is >= -MARGINAL_FRACTION x
        the largest |eigenvalue| (a growing or undamped mode: no steady state)."""
        values = self.eigenvalues()
        worst = int(np.argmax(values.real))
        growth = float(values[worst].real)
        scale = float(np.max(np.abs(values))) if values.size else 0.0
        if growth >= -MARGINAL_FRACTION * scale:
            raise UnstableSystemError(
                f'the linear system is unstable or undamped: largest growth rate {growth:.6g} rad/s '
                f'({growth / _TWO_PI:.6g} Hz) at eigenvalue {complex(values[worst])!r}; above an instability '
                'threshold (parametric, optomechanical, bistable branch) or a mode without damping the linearised '
                'steady state does not exist')
        return growth

    def mode_eigenvalue(self, mode):
        """Eigenvalue (Im >= 0 of each conjugate pair) whose eigenvector weighs most on a mode's quadratures:
        -2 Re = its energy damping rate, Im = its angular frequency [rad/s] (ambiguous in strong hybridisation)."""
        slots = list(self.mode_slots(mode))
        values, vectors = np.linalg.eig(self.drift)
        weights = np.sum(np.abs(vectors[slots, :]) ** 2, axis=0) / np.sum(np.abs(vectors) ** 2, axis=0)
        weights = np.where(values.imag >= -1e-12 * np.abs(values), weights, -1.0)
        return complex(values[int(np.argmax(weights))])

    # -- covariances --
    def _refuse_residual(self, text, residual) -> None:
        """RuntimeError(text) for a covariance of relative residual > RESIDUAL_LIMIT, unless it is finite and
        model_check overrides it (one report per decade)."""
        if not math.isfinite(residual):
            raise RuntimeError(text)
        try:
            self.model_check.refuse(text, 'the covariance solves its equation only to that residual, and its error can '
                                    'be larger by the ratio of the largest rate to the smallest damping: occupations, '
                                    'squeezing and entanglement read from it are unreliable',
                                    key=('covariance residual', math.floor(math.log10(residual))))
        except ValueError as error:
            raise RuntimeError(str(error)) from None

    def _selected(self, inputs):
        """[(index, covariance)] of the inputs a call includes: None = all with their own covariance, else {name:
        covariance or None (= own)}."""
        if inputs is None:
            return [(index, item.covariance) for index, item in enumerate(self.inputs)]
        selected = []
        for name, covariance in dict(inputs).items():
            if name not in self._input_index:
                raise ValueError(f'unknown input {name!r}; inputs: {list(self._input_index)}')
            index = self._input_index[name]
            item = self.inputs[index]
            value = item.covariance if covariance is None else np.array(covariance, dtype=np.float64).reshape(
                item.covariance.shape)
            selected.append((index, value))
        return selected

    def diffusion(self, inputs=None):
        """D = sum over the selected inputs of columns V columns^T (see _selected for `inputs`)."""
        diffusion = np.zeros((self.dimension, self.dimension))
        for index, covariance in self._selected(inputs):
            columns = self.inputs[index].columns
            diffusion += columns @ covariance @ columns.T
        return 0.5 * (diffusion + diffusion.T)

    def steady_covariance(self, inputs=None):
        """Steady symmetrised covariance V (N, N) from A V + V A^T + D = 0 (UnstableSystemError when not stable);
        `inputs` {name: covariance or None} keeps only those inputs (contributions add linearly)."""
        from scipy.linalg import solve_continuous_lyapunov
        self.check_stable()
        diffusion = self.diffusion(inputs)
        covariance = solve_continuous_lyapunov(self.drift, -diffusion)
        covariance = 0.5 * (covariance + covariance.T)
        residual = self.drift @ covariance + covariance @ self.drift.T + diffusion
        scale = (2.0 * np.linalg.norm(self.drift) * np.linalg.norm(covariance) + np.linalg.norm(diffusion))
        relative = float(np.linalg.norm(residual) / scale) if scale != 0.0 else 0.0
        if not relative <= RESIDUAL_LIMIT:
            self._refuse_residual(f'Lyapunov solve inaccurate: relative residual {relative:.3g} > {RESIDUAL_LIMIT}',
                                  relative)
        return covariance

    # -- frequency domain --
    def _decomposition(self):
        """(values, vectors, inverse, condition) of the drift, or (None, None, None, condition) when cond(U) exceeds
        EIGEN_CONDITION_LIMIT."""
        if self._eigen is None:
            values, vectors = np.linalg.eig(self.drift)
            condition = float(np.linalg.cond(vectors))
            if math.isfinite(condition) and condition <= EIGEN_CONDITION_LIMIT:
                self._eigen = (values, vectors, np.linalg.inv(vectors), condition)
            else:
                self._eigen = (None, None, None, condition)
        return self._eigen

    def resolvent(self, frequencies, left, right, method='auto'):
        """left (p, N) (-i W - A)^-1 right (N, q) at every analysis frequency f [Hz] (W = 2 pi f): (n_f, p, q)
        complex. method 'eigen' (one decomposition; refused when cond(U) > EIGEN_CONDITION_LIMIT), 'solve' (batched
        dense solves) or 'auto' (eigen unless ill-conditioned)."""
        if method not in TRANSFER_METHODS:
            raise ValueError(f'method must be one of {TRANSFER_METHODS}, got {method!r}')
        omegas = _angular(frequencies)
        left = np.atleast_2d(np.asarray(left))
        right = np.asarray(right)
        right = right.reshape(-1, 1) if right.ndim == 1 else right
        n = self.dimension
        if left.shape[1] != n or right.shape[0] != n:
            raise ValueError(f'resolvent: left {left.shape} / right {right.shape} do not match {n} states')
        values, vectors, inverse, condition = self._decomposition()
        if method == 'eigen' and values is None:
            raise ValueError(f'eigen path refused: eigenvector condition number {condition:.3g} > '
                             f'{EIGEN_CONDITION_LIMIT:g} (defective or near-defective drift); use method solve')
        if values is not None and method != 'solve':
            weights = 1.0 / (-1j * omegas[:, None] - values[None, :])
            return (((left @ vectors)[None, :, :] * weights[:, None, :]) @ (inverse @ right))
        matrices = (-1j * omegas)[:, None, None] * np.eye(n)[None, :, :] - self.drift[None, :, :]
        solved = np.linalg.solve(matrices, np.broadcast_to(right.astype(np.complex128), (omegas.size, n,
                                                                                          right.shape[1])))
        return left @ solved

    def transfer(self, frequencies, rows, method='auto'):
        """Transfer (n_f, p, n_noise) from the stacked inputs to the system observables rows (p, N) @ r."""
        return self.resolvent(frequencies, rows, self._columns, method)

    def output_rows(self, channels):
        """Stacked output rows (2 m, N) of the listed channels."""
        return np.vstack([self._output(channel)[0] for channel in channels])

    def output_transfer(self, frequencies, channels, method='auto'):
        """Transfer (n_f, 2 m, n_noise) from the stacked inputs to the output quadratures of the listed channels
        (each its own input plus K r)."""
        channels = [channels] if isinstance(channels, str) else list(channels)
        transfer = self.resolvent(frequencies, self.output_rows(channels), self._columns, method)
        for position, channel in enumerate(channels):
            own = self._slices[self._output(channel)[1]]
            transfer[:, 2 * position:2 * position + 2, own] += np.eye(2)
        return transfer

    def input_weights(self, frequencies, symmetrized=True, inputs=None):
        """Stacked input matrix: (n_noise, n_noise) of the selected inputs' covariances (symmetrized), else (n_f,
        n_noise, n_noise) of V + i J / 2 plus the Ohmic odd part W / (2 Omega_m) of Brownian inputs."""
        weights = np.zeros((self.n_noise, self.n_noise), dtype=np.complex128)
        ohmic = []
        for index, covariance in self._selected(inputs):
            item, block = self.inputs[index], self._slices[index]
            weights[block, block] = covariance
            if not symmetrized:
                weights[block, block] += 0.5j * item.commutator
                if item.ohmic_frequency > 0.0:
                    ohmic.append((block, item.ohmic_frequency))
        if not ohmic:
            return weights
        omegas = _angular(frequencies)
        stacked = np.repeat(weights[None, :, :], omegas.size, axis=0)
        for block, frequency in ohmic:
            stacked[:, block, block] += (omegas / (2.0 * frequency))[:, None, None]
        return stacked

    def _spectrum(self, frequencies, transfer, symmetrized, inputs):
        self.check_stable()
        weights = self.input_weights(frequencies, symmetrized, inputs)
        return transfer @ weights @ np.conj(np.swapaxes(transfer, -1, -2))

    def spectrum(self, frequencies, rows, symmetrized=True, inputs=None, method='auto'):
        """Cross-spectral matrix (n_f, p, p) of the system observables rows (p, N) @ r at analysis frequencies f [Hz]:
        two-sided per Hz (int over all f = covariance), symmetrised (T V_in T^dag) or unsymmetrised (sideband
        asymmetry); `inputs` {name: covariance or None} keeps only those inputs."""
        rows = np.atleast_2d(np.asarray(rows))
        return self._spectrum(frequencies, self.transfer(frequencies, rows, method), symmetrized, inputs)

    def output_spectrum(self, frequencies, channels, symmetrized=True, inputs=None, method='auto'):
        """Cross-spectral matrix (n_f, 2 m, 2 m) of the output quadratures (X_out, P_out per channel); vacuum
        I / 2."""
        return self._spectrum(frequencies, self.output_transfer(frequencies, channels, method), symmetrized, inputs)

    def output_flux(self, frequencies, channel, method='auto'):
        """Photon flux per Hz (n_f,) [photons / s / Hz] leaving by `channel` at laser + f (f < 0: below it), normally
        ordered: a_out = sum_k c1 a_k + c2 a_k^dag -> sum_k |c1|^2 <a^dag a> + |c2|^2 (<a^dag a> + 1)
        + 2 Re(c1^* c2 <a^dag a^dag>), so vacuum gives 0 without a difference of large numbers. Lindblad inputs only."""
        if any(item.size != 2 or not np.any(item.commutator) for item in self.inputs):
            raise ValueError('output_flux needs Lindblad channels alone: a Brownian bath has no white commutator (use '
                             'a rotating-wave bath)')
        self.check_stable()
        transfer = self.output_transfer(frequencies, [channel], method)
        row = (transfer[:, 0, :] + 1j * transfer[:, 1, :]) / math.sqrt(2.0)
        flux = np.zeros(len(row))
        for item, block in zip(self.inputs, self._slices):
            x, p = row[:, block].T
            kept, turned = (x - 1j * p) / math.sqrt(2.0), (x + 1j * p) / math.sqrt(2.0)
            v = item.covariance
            quanta, pairs = 0.5 * (v[0, 0] + v[1, 1] - 1.0), complex(0.5 * (v[0, 0] - v[1, 1]), v[0, 1])
            flux += (np.abs(kept) ** 2 * quanta + np.abs(turned) ** 2 * (quanta + 1.0)
                     + 2.0 * (np.conj(kept) * turned * np.conj(pairs)).real)
        return flux

    def homodyne_spectrum(self, frequencies, channel, angle, efficiency=1.0, method='auto'):
        """Detected homodyne noise of output `channel` at quadrature angle [rad] in shot-noise units (vacuum 1),
        efficiency eta: eta 2 u^T S_sym u + 1 - eta; (n_f,) real."""
        efficiency = efficiency_value(efficiency)
        spectrum = self.output_spectrum(frequencies, [channel], method=method)
        u = np.array([math.cos(angle), math.sin(angle)])
        detected = 2.0 * np.einsum('i,fij,j->f', u, spectrum, u).real
        return efficiency * detected + (1.0 - efficiency)

    # -- measurement --
    def _measurement(self, measurement):
        """(C_m row (N,), R, N column (N,), channel input index, u, eta) of one homodyne measurement (channel, angle,
        efficiency)."""
        if len(measurement) != 3:
            raise ValueError(f'a measurement is (channel, angle, efficiency), got {measurement!r}')
        channel, angle, efficiency = measurement
        efficiency = efficiency_value(efficiency, f"efficiency of the measurement of '{channel}'")
        rows, index = self._output(channel)
        item = self.inputs[index]
        u = np.array([math.cos(angle), math.sin(angle)])
        row = math.sqrt(2.0 * efficiency) * (u @ rows)
        noise = 2.0 * efficiency * float(u @ item.covariance @ u) + (1.0 - efficiency)
        cross = math.sqrt(2.0 * efficiency) * (item.columns @ item.covariance @ u)
        return row, noise, cross, index, u, efficiency

    def conditional_covariance(self, measurements):
        """Covariance of the state conditioned on continuous homodyne records [(channel, angle, efficiency), ...]
        (one per channel): the stabilising solution of the filter Riccati equation with the cross term (no stability
        of A needed, only detectability); Schur method, Newton-Kleinman when that fails on a stable drift. When that
        fails too, a stabilising Schur solution of a residual above RESIDUAL_LIMIT is what model_check overrides."""
        from scipy.linalg import solve_continuous_are
        if isinstance(measurements, tuple) and measurements and isinstance(measurements[0], str):
            measurements = [measurements]
        measurements = list(measurements)
        if not measurements:
            raise ValueError('conditional_covariance needs at least one measurement')
        channels = [measurement[0] for measurement in measurements]
        if len(set(channels)) != len(channels):
            raise ValueError(f'each channel may be measured once, got {channels}')
        parts = [self._measurement(measurement) for measurement in measurements]
        rows = np.vstack([part[0] for part in parts])
        noise = np.diag([part[1] for part in parts])
        cross = np.column_stack([part[2] for part in parts])
        diffusion = self.diffusion()
        inaccurate = None   # (covariance, residual) of a stabilising Schur solution above RESIDUAL_LIMIT
        try:
            covariance = solve_continuous_are(self.drift.T, rows.T, diffusion, noise, s=cross)
        except (np.linalg.LinAlgError, ValueError) as error:
            failure = f'Schur method: {error}'
        else:
            covariance = 0.5 * (covariance + covariance.T)
            residual, gain = self._riccati_residual(covariance, rows, noise, cross, diffusion)
            if math.isfinite(residual) and self._filter_stable(gain @ np.linalg.inv(noise), rows):
                if residual <= RESIDUAL_LIMIT:
                    return covariance
                inaccurate = (covariance, residual)
            failure = f'Schur method: relative residual {residual:.3g} or not stabilising'
        try:   # its result has a residual <= RESIDUAL_LIMIT
            return self._kleinman_covariance(rows, noise, cross, diffusion, failure)
        except RuntimeError as error:
            if inaccurate is None:
                raise
            covariance, residual = inaccurate
            self._refuse_residual(f'Riccati solve inaccurate: relative residual {residual:.3g} > {RESIDUAL_LIMIT} '
                                  f'({error})', residual)
            return covariance

    def _riccati_residual(self, covariance, rows, noise, cross, diffusion) -> tuple:
        """(relative residual of the filter Riccati equation at covariance, gain V C^T + N (N, m))."""
        gain = covariance @ rows.T + cross
        residual = (self.drift @ covariance + covariance @ self.drift.T + diffusion
                    - gain @ np.linalg.solve(noise, gain.T))
        scale = (2.0 * np.linalg.norm(self.drift) * np.linalg.norm(covariance) + np.linalg.norm(diffusion)
                 + np.linalg.norm(gain) ** 2 / np.min(np.diag(noise)))
        return (float(np.linalg.norm(residual) / scale) if scale > 0.0 else 0.0), gain

    def _filter_stable(self, filter_gain, rows) -> bool:
        """True when the filter drift A - L C is stable (every Re eig < -MARGINAL_FRACTION x the largest |eig|)."""
        values = np.linalg.eigvals(self.drift - filter_gain @ rows)
        return bool(float(np.max(values.real)) < -MARGINAL_FRACTION * float(np.max(np.abs(values))))

    def _kleinman_covariance(self, rows, noise, cross, diffusion, failure):
        """Stabilising Riccati solution by Newton-Kleinman from the zero gain (header; needs a stable drift, else
        RuntimeError naming the Schur failure)."""
        from scipy.linalg import solve_continuous_lyapunov
        if not self._filter_stable(np.zeros((self.dimension, rows.shape[0])), rows):
            raise RuntimeError(f'conditional covariance: no stabilising Riccati solution ({failure}); every undamped '
                               'or growing mode must be seen by the measurement')
        inverse_noise = np.linalg.inv(noise)
        filter_gain = np.zeros((self.dimension, rows.shape[0]))
        previous, residual = math.inf, math.inf
        for _ in range(NEWTON_MAX_STEPS):
            forcing = (diffusion - cross @ filter_gain.T - filter_gain @ cross.T
                       + filter_gain @ noise @ filter_gain.T)
            covariance = solve_continuous_lyapunov(self.drift - filter_gain @ rows, -0.5 * (forcing + forcing.T))
            covariance = 0.5 * (covariance + covariance.T)
            residual, gain = self._riccati_residual(covariance, rows, noise, cross, diffusion)
            # converged, or stalled at round-off (quadratic steps shrink the residual far more than 2x)
            if residual <= NEWTON_TOLERANCE or (residual <= RESIDUAL_LIMIT and residual > 0.5 * previous):
                return covariance
            previous = residual
            filter_gain = gain @ inverse_noise
            if not self._filter_stable(filter_gain, rows):
                raise RuntimeError(f'conditional covariance: a Newton-Kleinman gain left the filter unstable '
                                   f'(relative residual {residual:.3g}; {failure}): no stabilising Riccati solution')
        raise RuntimeError(f'conditional covariance: Newton-Kleinman did not converge in {NEWTON_MAX_STEPS} steps '
                           f'(relative residual {residual:.3g}; {failure})')

    def with_feedback(self, measurement, actuator, filter_drift=(), filter_input=(), filter_output=(),
                      filter_feedthrough=0.0, detector_name=None):
        """Closed-loop LinearModel of a homodyne measurement (channel, angle, efficiency) driving a linear filter
        dz/dt = filter_drift z + filter_input y whose output filter_output . z + filter_feedthrough y multiplies the
        actuator column (N,) added to dr/dt (a force on P of a mode: actuator = its P unit vector times the force
        scale [rad/s per unit current]). y is the normalised current C_m r + white noise (unit vacuum variance). The
        detector loss enters as a vacuum input named detector_name (default '<channel>_detector'). An empty filter
        (n_f = 0) is static feedback."""
        row, _, _, index, u, efficiency = self._measurement(measurement)
        actuator = np.asarray(actuator, dtype=np.float64).reshape(-1)
        if actuator.size != self.dimension or not np.all(np.isfinite(actuator)):
            raise ValueError(f'the actuator must be a finite vector of {self.dimension} entries')
        filter_drift = np.atleast_2d(np.asarray(filter_drift, dtype=np.float64)) if np.size(filter_drift) else \
            np.zeros((0, 0))
        n_filter = filter_drift.shape[0]
        filter_input = np.asarray(filter_input, dtype=np.float64).reshape(-1)
        filter_output = np.asarray(filter_output, dtype=np.float64).reshape(-1)
        if filter_drift.shape != (n_filter, n_filter) or filter_input.size != n_filter \
                or filter_output.size != n_filter:
            raise ValueError(f'filter shapes do not match: drift {filter_drift.shape}, input {filter_input.shape}, '
                             f'output {filter_output.shape}')
        feedthrough = _finite('filter_feedthrough', filter_feedthrough)
        if not (np.all(np.isfinite(filter_drift)) and np.all(np.isfinite(filter_input))
                and np.all(np.isfinite(filter_output))):
            raise ValueError('the filter holds non-finite values')
        n = self.dimension
        drift = np.zeros((n + n_filter, n + n_filter))
        drift[:n, :n] = self.drift + feedthrough * np.outer(actuator, row)
        drift[:n, n:] = np.outer(actuator, filter_output)
        drift[n:, :n] = np.outer(filter_input, row)
        drift[n:, n:] = filter_drift
        share = np.concatenate([feedthrough * actuator, filter_input])   # how one unit of current noise enters
        inputs = []
        for position, item in enumerate(self.inputs):
            columns = np.vstack([item.columns, np.zeros((n_filter, item.size))])
            if position == index:
                columns = columns + np.outer(share, math.sqrt(2.0 * efficiency) * u)
            inputs.append(NoiseInput(item.name, columns, item.covariance, item.commutator, item.ohmic_frequency))
        if efficiency < 1.0:
            name = detector_name or f'{measurement[0]}_detector'
            inputs.append(NoiseInput(name, np.outer(share, math.sqrt(2.0 * (1.0 - efficiency)) * u), vacuum_input(),
                                     _J2.copy()))
        outputs = {channel: (np.hstack([rows, np.zeros((2, n_filter))]), position)
                   for channel, (rows, position) in self.outputs.items()}
        return LinearModel(drift, inputs, outputs, self.mode_names, self.n_quantum, self.model_check)

    # -- commutator check --
    def output_commutator_error(self, frequencies, method='auto'):
        """max |T J_in T^dag - J_out| over the analysis frequencies f [Hz] and every output pair (0 up to round-off for
        a physical system of Lindblad channels; T is J-unitary). Refused with Brownian baths or filter states."""
        if (self.n_classical or len(self.outputs) + len(self.used_up) != len(self.inputs)
                or any(item.ohmic_frequency > 0.0 or not np.any(item.commutator) for item in self.inputs)):
            raise ValueError('output_commutator_error holds only when every input is a Lindblad channel with its '
                             'output and there is no feedback: a Brownian bath or classical noise has no white '
                             'commutator (use a rotating-wave bath for the check), a detector input no output')
        channels = list(self.outputs)
        transfer = self.output_transfer(frequencies, channels, method)
        commutator = np.zeros((self.n_noise, self.n_noise))
        for index, item in enumerate(self.inputs):
            commutator[self._slices[index], self._slices[index]] = item.commutator
        result = transfer @ commutator @ np.conj(np.swapaxes(transfer, -1, -2))
        expected = np.kron(np.eye(len(channels)), _J2)
        return float(np.max(np.abs(result - expected[None, :, :])))


# ---- the builder ----
class GaussianSystem:
    """Named bosonic modes with a quadratic Hamiltonian (1/2) r^T G r [rad/s], Lindblad channels L_k = c_k^T r and
    Brownian baths; model() compiles the LinearModel (drift, inputs, outputs) that every analysis uses. Rates are
    angular / energy rates [rad/s]; spectra take analysis frequencies [Hz]."""

    def __init__(self, modes):
        modes = (modes,) if isinstance(modes, str) else tuple(modes)
        if not modes or not all(isinstance(mode, str) and mode for mode in modes):
            raise ValueError(f'modes must be non-empty names, got {modes!r}')
        if len(set(modes)) != len(modes):
            raise ValueError(f'mode names must be unique, got {modes}')
        self.modes = modes
        self.hamiltonian = np.zeros((2 * len(modes), 2 * len(modes)))
        self._channels = []   # (name, c (2n,) complex, V_in (2, 2))
        self._baths = []      # (name, mode, gamma, n_thermal, omega)
        self._fed = {}        # channel name: (2n, 2) F of feed_output

    @property
    def n_modes(self):
        return len(self.modes)

    @property
    def dimension(self):
        return 2 * len(self.modes)

    def index(self, mode):
        """Index of a mode name."""
        if mode not in self.modes:
            raise ValueError(f'unknown mode {mode!r}; modes: {self.modes}')
        return self.modes.index(mode)

    def quadrature(self, mode, angle=0.0):
        """Row vector (2n,) of X_angle = X cos + P sin of a mode."""
        row = np.zeros(self.dimension)
        i = 2 * self.index(mode)
        row[i], row[i + 1] = math.cos(angle), math.sin(angle)
        return row

    @property
    def channel_names(self):
        return tuple(name for name, _, _ in self._channels)

    @property
    def bath_names(self):
        return tuple(bath[0] for bath in self._baths)

    def _check_name(self, name):
        if not isinstance(name, str) or not name:
            raise ValueError(f'a channel / bath name must be a non-empty string, got {name!r}')
        if name in self.channel_names or name in self.bath_names:
            raise ValueError(f'channel / bath name {name!r} is already used')

    # -- Hamiltonian pieces --
    def add_hamiltonian_block(self, mode_a, mode_b, block):
        """Add a 2 x 2 block: H += r_a^T block r_b (mode_a != mode_b) or (1/2) r_a^T block r_a (same mode; block
        symmetric) [rad/s]."""
        block = np.array(block, dtype=np.float64)
        if block.shape != (2, 2) or not np.all(np.isfinite(block)):
            raise ValueError(f'a Hamiltonian block must be a finite 2 x 2 matrix, got shape {block.shape}')
        i, j = 2 * self.index(mode_a), 2 * self.index(mode_b)
        if i == j:
            if abs(block[0, 1] - block[1, 0]) > 1e-12 * max(float(np.max(np.abs(block))), 1e-300):
                raise ValueError(f'a single-mode Hamiltonian block must be symmetric, got {block.tolist()}')
            self.hamiltonian[i:i + 2, i:i + 2] += 0.5 * (block + block.T)
        else:
            self.hamiltonian[i:i + 2, j:j + 2] += block
            self.hamiltonian[j:j + 2, i:i + 2] += block.T

    def add_frequency(self, mode, omega):
        """H += omega a^dag a [rad/s]: a mechanical frequency Omega_m, or -Delta for an optical mode in the frame of
        its drive (Delta = omega_laser - omega_cavity)."""
        self.add_hamiltonian_block(mode, mode, _finite('omega', omega) * np.eye(2))

    def add_beam_splitter(self, mode_a, mode_b, rate, phase=0.0):
        """H += rate (exp(i phase) a^dag b + exp(-i phase) a b^dag) = rate (X_a' X_b + P_a' P_b), a' = a exp(-i
        phase) [rad/s]."""
        rate = _finite('rate', rate)
        cos, sin = math.cos(phase), math.sin(phase)
        self._pair(mode_a, mode_b, rate * np.array([[cos, -sin], [sin, cos]]))

    def add_two_mode_squeezing(self, mode_a, mode_b, rate, phase=0.0):
        """H += i rate (exp(i phase) a^dag b^dag - exp(-i phase) a b) = rate (X_a' P_b + P_a' X_b) [rad/s]: at phase 0
        X_a + X_b and P_a - P_b grow, X_a - X_b and P_a + P_b are squeezed (threshold rate = sqrt(kappa_a kappa_b) / 2
        at zero detunings); phase -pi/2 gives rate (a^dag b^dag + a b)."""
        rate = _finite('rate', rate)
        cos, sin = math.cos(phase), math.sin(phase)
        self._pair(mode_a, mode_b, rate * np.array([[-sin, cos], [cos, sin]]))

    def add_squeezing(self, mode, rate, angle=0.0):
        """Degenerate parametric gain H += (rate / 2) (X_t P_t + P_t X_t) = i (rate / 2) (exp(2 i angle) a^dag^2 -
        exp(-2 i angle) a^2), X_t the quadrature at `angle`: X_t grows at `rate` [rad/s], the quadrature at angle +
        pi/2 decays at it (threshold rate = kappa / 2 at zero detuning)."""
        rate = _finite('rate', rate)
        sin2, cos2 = math.sin(2.0 * angle), math.cos(2.0 * angle)
        self.add_hamiltonian_block(mode, mode, rate * np.array([[-sin2, cos2], [cos2, sin2]]))

    def add_position_coupling(self, mode_a, mode_b, rate, angle_a=0.0, angle_b=0.0):
        """H += 2 rate X_a X_b = rate (a + a^dag)(b + b^dag) [rad/s] (quadratures at angle_a / angle_b): the
        linearised radiation pressure coupling with rate = g = g0 sqrt(n_cav), the intracavity field real."""
        rate = _finite('rate', rate)
        u_a = np.array([math.cos(angle_a), math.sin(angle_a)])
        u_b = np.array([math.cos(angle_b), math.sin(angle_b)])
        self._pair(mode_a, mode_b, 2.0 * rate * np.outer(u_a, u_b))

    def _pair(self, mode_a, mode_b, block):
        if self.index(mode_a) == self.index(mode_b):
            raise ValueError(f'a two-mode coupling needs two different modes, got {mode_a!r} twice')
        self.add_hamiltonian_block(mode_a, mode_b, block)

    # -- dissipation --
    def add_channel(self, name, coupling, input_covariance_matrix=None):
        """Lindblad channel L = coupling . r (complex vector (2n,), sqrt(rad/s)) with a white input of 2 x 2
        symmetrised covariance (None = vacuum); its output is r_in + K r."""
        self._check_name(name)
        coupling = np.asarray(coupling, dtype=np.complex128).reshape(-1)
        if coupling.size != self.dimension or not np.all(np.isfinite(coupling)):
            raise ValueError(f"channel '{name}': coupling must be a finite vector of {self.dimension} entries")
        self._channels.append((name, coupling.copy(), input_covariance(input_covariance_matrix)))

    def add_port(self, name, mode, kappa, input_covariance_matrix=None):
        """Channel L = sqrt(kappa) a of energy decay rate kappa >= 0 [rad/s] (input-output: a_out = a_in + sqrt(kappa)
        a); a thermal input gives a rotating-wave thermal bath."""
        kappa = nonnegative(f"kappa of channel '{name}'", kappa)
        coupling = np.zeros(self.dimension, dtype=np.complex128)
        i = 2 * self.index(mode)
        coupling[i], coupling[i + 1] = math.sqrt(kappa / 2.0), 1j * math.sqrt(kappa / 2.0)
        self.add_channel(name, coupling, input_covariance_matrix)

    def add_brownian_bath(self, name, mode, gamma, n_thermal, oscillator_frequency):
        """Brownian (Caldeira-Leggett, Q >> 1) bath of a mode whose X moves as dX/dt = Omega_m P: damping gamma >= 0
        [rad/s] on P, white thermal force D_pp = gamma (2 n_thermal + 1); oscillator_frequency Omega_m [rad/s] sets
        the Ohmic odd part of unsymmetrised spectra."""
        self._check_name(name)
        self.index(mode)
        self._baths.append((name, mode, nonnegative(f"gamma of bath '{name}'", gamma),
                            nonnegative(f"n_thermal of bath '{name}'", n_thermal),
                            positive(f"oscillator_frequency of bath '{name}'", oscillator_frequency)))

    def feed_output(self, name, columns):
        """The output of channel `name` drives the modes: dr/dt += columns r_out (columns (2n, 2) real, rad/s x 1 /
        sqrt(rad/s)), added to what it already does. It keeps the commutators only where `commutator_residual` says
        so."""
        if name not in self.channel_names:
            raise ValueError(f'unknown channel {name!r}; channels: {self.channel_names}')
        columns = np.array(columns, dtype=np.float64)
        if columns.shape != (self.dimension, 2) or not np.all(np.isfinite(columns)):
            raise ValueError(f"channel '{name}': columns must be a finite ({self.dimension}, 2) matrix")
        self._fed[name] = self._fed.get(name, 0.0) + columns

    def _columns_and_rows(self, name, coupling) -> tuple:
        """(B_k (2n, 2), K_k (2, 2n)) of a channel (header)."""
        columns = math.sqrt(2.0) * symplectic_form(self.n_modes) @ np.column_stack([-coupling.imag, coupling.real])
        if name in self._fed:
            columns = columns + self._fed[name]
        return columns, math.sqrt(2.0) * np.vstack([coupling.real, coupling.imag])

    # -- compile --
    def drift(self, brownian=True):
        """A = Omega (G + Im(C^dag C)) (minus the Brownian damping when `brownian`)."""
        omega = symplectic_form(self.n_modes)
        dissipative = np.zeros((self.dimension, self.dimension))
        for _, coupling, _ in self._channels:
            dissipative += np.imag(np.outer(np.conj(coupling), coupling))
        drift = omega @ (self.hamiltonian + dissipative)
        for name, coupling, _ in self._channels:
            if name in self._fed:
                drift += self._fed[name] @ self._columns_and_rows(name, coupling)[1]
        if brownian:
            for _, mode, gamma, _, _ in self._baths:
                p_slot = 2 * self.index(mode) + 1
                drift[p_slot, p_slot] -= gamma
        return drift

    def model(self):
        """The LinearModel of the current system (inputs: channels in order, then Brownian baths)."""
        inputs, outputs = [], {}
        for name, coupling, covariance in self._channels:
            columns, rows = self._columns_and_rows(name, coupling)
            if name not in self._fed:
                outputs[name] = (rows, len(inputs))
            inputs.append(NoiseInput(name, columns, covariance, _J2.copy()))
        for name, mode, gamma, n_thermal, frequency in self._baths:
            column = np.zeros((self.dimension, 1))
            column[2 * self.index(mode) + 1, 0] = math.sqrt(2.0 * gamma)
            inputs.append(NoiseInput(name, column, np.array([[n_thermal + 0.5]]), np.zeros((1, 1)), frequency))
        return LinearModel(self.drift(), inputs, outputs, self.modes, self.dimension, used_up=self._fed)

    def commutator_residual(self):
        """max |A_L Omega + Omega A_L^T + sum_k B_k J B_k^T| / max(|A_L|, |B|^2) over the Lindblad part (Brownian
        baths left out: they break it): 0 up to round-off when the drift and input matrices are consistent."""
        omega = symplectic_form(self.n_modes)
        drift = self.drift(brownian=False)
        total = drift @ omega + omega @ drift.T
        scale = float(np.max(np.abs(drift))) if self.dimension else 0.0
        for name, coupling, _ in self._channels:
            columns, _ = self._columns_and_rows(name, coupling)
            total += columns @ _J2 @ columns.T
            scale = max(scale, float(np.max(np.abs(columns))) ** 2)
        return float(np.max(np.abs(total))) / max(scale, 1e-300)

    # -- conveniences (each compiles a fresh model; keep model() for repeated calls) --
    def steady_covariance(self, inputs=None):
        """LinearModel.steady_covariance of model()."""
        return self.model().steady_covariance(inputs)

    def conditional_covariance(self, measurements):
        """LinearModel.conditional_covariance of model()."""
        return self.model().conditional_covariance(measurements)
