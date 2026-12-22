"""Networks of coupled Kerr resonators, ports and delay lines on plain numbers (host numpy): the linear S matrix at a
frequency array, the nonlinear steady state (Newton) and its pseudo-arclength continuation along drive power or
frequency with fold points and stability, and a fixed-step time-domain integrator with delayed channel history."""
# Convention exp(+j omega t), rates and frequencies in rad/s, |a|^2 = stored energy [J], |s|^2 = power [W] (resonators
# header). Modes m = 0..N-1 (temporal coupled-mode theory, Haus / Fan, Suh & Joannopoulos 2004):
#   da/dt = j (H + diag(X |a|^2)) a - (Gamma / 2) a + D^T x,   y = C x + D a
# H = diag(omega_m) + G, G Hermitian (beam-splitter couplings g_mn [rad/s]: da_m/dt += j g_mn a_n), X [rad/s per J] the
# Kerr matrix (X_mm self-Kerr, X_mn the shift of m per energy in n; resonators.kerr_from_coefficient), Gamma =
# diag(kappa_i,m + sum_c |D_cm|^2). x / y are the incoming / outgoing waves of the channels; couplers fix C and D with
# D^dag D = the external rates and C D^* = -D (energy conservation and time reversal; input coupling = D^T):
#   port (one channel, reflection):           C = [-1],               D = sqrt(kappa_e)
#   bus, even (standing-wave mode beside a guide, channels left / right):
#                                             C = [[0, 1], [1, 0]],   D = -j sqrt(kappa_e / 2) [1, 1]
#   bus, odd:                                 C = [[0, 1], [1, 0]],   D = sqrt(kappa_e / 2) [1, -1]
# (two ports on one mode = the in-line two-port of resonators). A one-mode port / even bus reproduces
# resonators.KerrResonator 'reflection' / 'side' exactly (the phase of D is a gauge of a).
# Delay lines join two channels both ways: x_b = t y_a, x_a = t y_b, t(omega) = sqrt(T) exp(-j (phi + tau (omega -
# omega_ref) + gdd (omega - omega_ref)^2 / 2)): phase phi = k(omega_ref) L, group delay tau = L / v_g, gdd = beta2 L
# [s^2], T = exp(-alpha L) the power transmission (alpha [1/m] the power attenuation). Unjoined channels are the network
# ports (in creation order).
# Frequency domain: S_loc = C + D M^-1 D^T with M = j (omega - H) + Gamma / 2 (all channels), then the internal
# channels i (joined) are eliminated: S = S_ee + S_ei (1 - T S_ii)^-1 T S_ie. Steady state at drive s (port waves at
# omega): with W T = (1 - T C_ii)^-1 T,
#   R(a) = M0 a - j (X |a|^2) a - B s = 0,  M0 = j (omega - H) + Gamma / 2 - D_i^T W T D_i,  B = D_e^T + D_i^T W T C_ie
#   outputs y_e = (C_ee + C_ei W T C_ie) s + (D_e + C_ei W T D_i) a
# solved by Newton on (Re a, Im a) (d(|a|^2) = a^* da + a da^*). Without delay lines the dynamics in the frame of the
# drive are db/dt = -R(b): a state is stable iff every eigenvalue of the real Jacobian J of R has a positive real part;
# with delay lines the linearisation is a delay equation and 'stable' is None (integrate in time to decide).
# Continuation: pseudo-arclength (Keller) in scaled variables (a / a_scale, mu = (lambda - lambda_0) / (lambda_1 -
# lambda_0)), tangent from [J, dR/dmu] with orientation kept; a fold is where the tangent's mu component changes sign,
# located by bisection of the arclength step (lambda then exact to the corrector's tolerance: lambda is quadratic in
# the arclength there). 'segment' counts the folds passed (branch label: 0 = the starting branch).
# Time domain (frame rotating at the carrier omega): RK4 on the modes; a joined channel receives t(omega) y(t - tau) of
# its partner (envelope delayed by the group delay, carrier phase and loss from t at omega; no dispersion: gdd must be
# 0), y taken from a ring buffer and linearly interpolated at the RK4 stage times (second order in dt unless tau is a
# multiple of dt / 2; a constant steady state is exact). tau >= dt (no algebraic loops); the history before t = 0 is 0.
# Solid result tables that feed these: stage 2 band_dispersion (group_velocity [m/s],
# phase_velocity or the wavenumber at the carrier, gvd_beta2 [s^2/m]) -> guide_line; stage 1 frequency_response S of a
# waveguide_port feature (a guide section's S21 per (port:mode) channel) -> line_from_s21; resonator rows ->
# CircuitNetwork mode frequencies / kappa_i / Kerr (resonators header), couplers' kappa_e from resonators.fit_resonance.
import math
from dataclasses import InitVar, dataclass

import numpy as np

from ..core.model_check import SCRIPT_STRICT, reported_elsewhere

PORT = 'port'
BUS = 'bus'
PARITIES = ('even', 'odd')
VARIED = ('power', 'frequency')
_CONDITION_LIMIT = 1e12   # cond(1 - T C_ii) above this: an undamped loop of direct paths and lines at omega
_GAIN_CONSEQUENCE = ('the line amplifies by a fixed factor, without saturation or noise; in a loop whose gain exceeds '
                     'its loss the steady states are not stable and a run in time grows without limit')
_FD_STEP = 1e-6           # frequency continuation with delay lines: central difference step / |lambda_1 - lambda_0|


def _finite(name, value) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite, got {value!r}')
    return value


def _positive(name, value) -> float:
    value = _finite(name, value)
    if value <= 0.0:
        raise ValueError(f'{name} must be > 0, got {value!r}')
    return value


# ---- delay lines ----
@dataclass(frozen=True)
class DelayLine:
    """A two-way guide section: phase phi [rad] at omega_ref [rad/s], group delay tau [s], power transmission T in (0,
    1] (a gain, T > 1, goes to model_check.refuse: core.model_check), group delay dispersion gdd = beta2 L [s^2]."""
    phase: float
    delay: float
    reference: float
    transmission: float = 1.0
    dispersion: float = 0.0
    model_check: InitVar[object] = SCRIPT_STRICT

    def __post_init__(self, model_check):
        for name in ('phase', 'reference', 'dispersion'):
            _finite(name, getattr(self, name))
        if not (math.isfinite(self.delay) and self.delay >= 0.0):
            raise ValueError(f'DelayLine: delay must be finite and >= 0, got {self.delay!r}')
        if not 0.0 < self.transmission <= 1.0:
            text = f'DelayLine: transmission must be in (0, 1] (a passive line), got {self.transmission!r}'
            if not (math.isfinite(self.transmission) and self.transmission > 0.0):
                raise ValueError(text)
            model_check.refuse(text, _GAIN_CONSEQUENCE)

    def transfer(self, omega):
        """t(omega) = sqrt(T) exp(-j (phi + tau (omega - omega_ref) + gdd (omega - omega_ref)^2 / 2))."""
        offset = np.asarray(omega, dtype=np.float64) - self.reference
        return math.sqrt(self.transmission) * np.exp(-1j * (self.phase + offset * (self.delay
                                                                                     + 0.5 * self.dispersion * offset)))


def guide_line(length, group_velocity, phase_velocity, reference, attenuation=0.0, beta2=0.0,
               model_check=SCRIPT_STRICT) -> DelayLine:
    """DelayLine of a guide of length L [m]: phi = omega_ref L / v_p, tau = L / v_g, T = exp(-alpha L) (alpha [1/m]
    power attenuation, e.g. omega / (Q v_g) of a mode's temporal Q; a gain, < 0, goes to model_check.refuse), gdd =
    beta2 L (beta2 [s^2/m] = d^2k/domega^2)."""
    length = _positive('length', length)
    reference = _positive('reference', reference)
    attenuation = _finite('attenuation', attenuation)
    if attenuation < 0.0:
        model_check.refuse(f'guide_line: attenuation must be >= 0 (a passive guide), got {attenuation!r}',
                           _GAIN_CONSEQUENCE)
    return DelayLine(reference * length / _positive('phase_velocity', phase_velocity),
                     length / _positive('group_velocity', group_velocity), reference, math.exp(-attenuation * length),
                     _finite('beta2', beta2) * length, reported_elsewhere())


def line_from_s21(omega, s21, dispersion=False, model_check=SCRIPT_STRICT) -> DelayLine:
    """DelayLine of a guide section's transmission S21 (n,) at omega (n,) [rad/s] ascending: phase -arg S21 unwrapped
    (samples closer than pi / tau), fitted by least squares as phi + tau (omega - omega_ref) [+ gdd (omega -
    omega_ref)^2 / 2 with dispersion] about omega_ref = the mean frequency; T = mean |S21|^2 (a gain, above
    1, goes to model_check.refuse). ValueError for a negative group delay."""
    w = np.asarray(omega, dtype=np.float64).reshape(-1)
    s = np.asarray(s21, dtype=np.complex128).reshape(-1)
    if w.size != s.size or w.size < (3 if dispersion else 2) or np.any(np.diff(w) <= 0.0):
        raise ValueError('line_from_s21: needs ascending omega and S21 of one length (>= 2 samples, >= 3 with '
                         'dispersion)')
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(s)) and np.all(s != 0.0)):
        raise ValueError('line_from_s21: omega and S21 must be finite, S21 nonzero')
    reference = float(np.mean(w))
    offset = w - reference
    scale = float(np.max(np.abs(offset)))
    unit = offset / scale   # O(1) columns: unscaled ones span (omega - omega_ref)^2 ~ 1e13 and lose the quadratic term
    phase = -np.unwrap(np.angle(s))
    columns = [np.ones_like(unit), unit] + ([0.5 * unit * unit] if dispersion else [])
    coefficients = np.linalg.lstsq(np.stack(columns, axis=1), phase, rcond=None)[0]
    coefficients[1:] /= scale ** np.arange(1, len(columns))
    transmission = float(np.mean(np.abs(s) ** 2))
    if transmission > 1.0 + 1e-9:
        model_check.refuse(f'line_from_s21: mean |S21|^2 = {transmission:.6g} > 1 (gain): not a passive line',
                           _GAIN_CONSEQUENCE)
    elif transmission > 1.0:   # round-off
        transmission = 1.0
    if coefficients[1] < 0.0:
        raise ValueError(f'line_from_s21: negative group delay {coefficients[1]:.4g} s: the phase must fall with '
                         'frequency (exp(+j omega t)); check the convention of the S data or the unwrapping')
    return DelayLine(float(coefficients[0]), float(coefficients[1]), reference, transmission,
                     float(coefficients[2]) if dispersion else 0.0, reported_elsewhere())


# ---- the network ----
class CircuitNetwork:
    """N Kerr modes (frequencies omega_m [rad/s], intrinsic rates kappa_i [rad/s], Kerr X: None, (N,) self-Kerr or (N,
    N) [rad/s per J]) with beam-splitter couplings, couplers (add_port, add_bus) and delay lines (add_line) between
    their channels; the unjoined channels are the ports (module header)."""

    def __init__(self, frequencies, kappa_i=0.0, kerr=None, couplings=()):
        omega = np.asarray(frequencies, dtype=np.float64).reshape(-1)
        if omega.size < 1 or not np.all(np.isfinite(omega)) or np.any(omega <= 0.0):
            raise ValueError('CircuitNetwork: frequencies must be >= 1 finite angular frequencies > 0 [rad/s]')
        n = omega.size
        losses = np.broadcast_to(np.asarray(kappa_i, dtype=np.float64), (n,)).copy()
        if not np.all(np.isfinite(losses)) or np.any(losses < 0.0):
            raise ValueError('CircuitNetwork: kappa_i must be finite and >= 0')
        self.frequencies = omega
        self.kappa_i = losses
        self.kerr = np.zeros((n, n))
        if kerr is not None:
            values = np.asarray(kerr, dtype=np.float64)
            if values.shape == (n,):
                values = np.diag(values)
            if values.shape != (n, n) or not np.all(np.isfinite(values)):
                raise ValueError(f'CircuitNetwork: kerr must be finite, (N,) or (N, N) with N = {n}, got shape '
                                 f'{values.shape}')
            self.kerr = values.copy()
        self.coupling = np.zeros((n, n), dtype=np.complex128)
        self._channels = []      # names in creation order
        self._couplers = []      # (channel indices, C block, D rows (n_channels, N))
        self._lines = []         # (channel a, channel b, DelayLine)
        for i, j, rate in couplings:
            self.add_coupling(i, j, rate)

    @property
    def n_modes(self) -> int:
        return self.frequencies.size

    # ---- building ----
    def _mode(self, mode) -> int:
        index = int(mode)
        if index != mode or not 0 <= index < self.n_modes:
            raise ValueError(f'CircuitNetwork: mode must be an integer in [0, {self.n_modes}), got {mode!r}')
        return index

    def add_coupling(self, i, j, rate) -> None:
        """Beam-splitter coupling g [rad/s] between modes i != j (H_ij += g, H_ji += conj(g))."""
        i, j = self._mode(i), self._mode(j)
        if i == j:
            raise ValueError('CircuitNetwork.add_coupling: a mode does not couple to itself (shift its frequency)')
        rate = complex(rate)
        if not (math.isfinite(rate.real) and math.isfinite(rate.imag)):
            raise ValueError(f'CircuitNetwork.add_coupling: rate must be finite, got {rate!r}')
        self.coupling[i, j] += rate
        self.coupling[j, i] += rate.conjugate()

    def _new_channels(self, names):
        for name in names:
            if not isinstance(name, str) or not name:
                raise ValueError(f'CircuitNetwork: channel names must be non-empty strings, got {name!r}')
            if name in self._channels:
                raise ValueError(f'CircuitNetwork: channel {name!r} exists already')
        start = len(self._channels)
        self._channels.extend(names)
        return list(range(start, start + len(names)))

    def add_port(self, mode, kappa_e, name) -> None:
        """One reflection channel on `mode` with external rate kappa_e [rad/s] (> 0)."""
        mode, kappa_e = self._mode(mode), _positive('kappa_e', kappa_e)
        indices = self._new_channels([name])
        rows = np.zeros((1, self.n_modes), dtype=np.complex128)
        rows[0, mode] = math.sqrt(kappa_e)
        self._couplers.append((indices, np.array([[-1.0 + 0j]]), rows))

    def add_bus(self, mode, kappa_e, names, parity='even') -> None:
        """A guide passing `mode` (channels names = (left, right)), total external rate kappa_e [rad/s] split equally
        into both directions; parity 'even' / 'odd' of the mode's coupling to the two directions."""
        mode, kappa_e = self._mode(mode), _positive('kappa_e', kappa_e)
        if parity not in PARITIES:
            raise ValueError(f"CircuitNetwork.add_bus: parity must be one of {', '.join(PARITIES)}, got {parity!r}")
        if len(names) != 2:
            raise ValueError(f'CircuitNetwork.add_bus: names must be (left, right), got {names!r}')
        indices = self._new_channels(list(names))
        rows = np.zeros((2, self.n_modes), dtype=np.complex128)
        amplitude = math.sqrt(0.5 * kappa_e)
        rows[:, mode] = (-1j * amplitude, -1j * amplitude) if parity == 'even' else (amplitude, -amplitude)
        self._couplers.append((indices, np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128), rows))

    def add_line(self, channel_a, channel_b, line) -> None:
        """Join two channels by a DelayLine (both directions)."""
        if not isinstance(line, DelayLine):
            raise ValueError('CircuitNetwork.add_line: line must be a DelayLine (guide_line, line_from_s21)')
        indices = []
        for name in (channel_a, channel_b):
            if name not in self._channels:
                raise ValueError(f'CircuitNetwork.add_line: unknown channel {name!r}; channels: {self._channels}')
            indices.append(self._channels.index(name))
        joined = {index for a, b, _ in self._lines for index in (a, b)}
        if indices[0] == indices[1] or joined & set(indices):
            raise ValueError(f'CircuitNetwork.add_line: {channel_a!r} and {channel_b!r} must be two distinct channels '
                             'not joined yet')
        self._lines.append((indices[0], indices[1], line))

    # ---- matrices ----
    @property
    def ports(self) -> list:
        """Names of the unjoined channels (the network ports), in creation order."""
        joined = {index for a, b, _ in self._lines for index in (a, b)}
        return [name for index, name in enumerate(self._channels) if index not in joined]

    def _system(self) -> dict:
        """H, Gamma (N,), C, D over all channels and the external / internal channel indices."""
        if not self._channels:
            raise ValueError('CircuitNetwork: no channels (add_port / add_bus)')
        n_channels = len(self._channels)
        c_matrix = np.zeros((n_channels, n_channels), dtype=np.complex128)
        d_matrix = np.zeros((n_channels, self.n_modes), dtype=np.complex128)
        for indices, block, rows in self._couplers:
            c_matrix[np.ix_(indices, indices)] = block
            d_matrix[indices] = rows
        joined = [index for a, b, _ in self._lines for index in (a, b)]
        joined_set = set(joined)
        external = [index for index in range(n_channels) if index not in joined_set]
        if not external:
            raise ValueError('CircuitNetwork: every channel is joined by a line: no ports')
        gamma = self.kappa_i + np.sum(np.abs(d_matrix) ** 2, axis=0)
        if np.any(gamma <= 0.0):
            raise ValueError('CircuitNetwork: a mode without any loss or port (Gamma = 0) has no steady state')
        return {'H': np.diag(self.frequencies).astype(np.complex128) + self.coupling, 'gamma': gamma, 'C': c_matrix,
                'D': d_matrix, 'external': external, 'internal': joined}

    def _transfer(self, system, omega):
        """(n_f, n_i, n_i) line transfer matrix over the internal channels (in system['internal'] order)."""
        omega = np.atleast_1d(np.asarray(omega, dtype=np.float64))
        position = {index: k for k, index in enumerate(system['internal'])}
        transfer = np.zeros((omega.size, len(position), len(position)), dtype=np.complex128)
        for a, b, line in self._lines:
            t = line.transfer(omega)
            transfer[:, position[b], position[a]] = t     # x_b = t y_a
            transfer[:, position[a], position[b]] = t
        return transfer

    def s_matrix(self, omega) -> np.ndarray:
        """Linear S (n_f, n_ports, n_ports) at angular frequencies omega (n_f,) [rad/s] (Kerr off), ports in `ports`
        order. ValueError where the joined channels form an undamped loop (singular 1 - T S_ii)."""
        omega = np.atleast_1d(_finite_array('omega', omega)).reshape(-1)
        system = self._system()
        n = self.n_modes
        m = 1j * (omega[:, None, None] * np.eye(n) - system['H']) + np.diag(0.5 * system['gamma'])
        d_matrix = system['D']
        columns = np.broadcast_to(d_matrix.T, (omega.size,) + d_matrix.T.shape)
        local = system['C'] + d_matrix @ np.linalg.solve(m, columns)
        external, internal = system['external'], system['internal']
        s_ee = local[:, external][:, :, external]
        if not internal:
            return s_ee
        transfer = self._transfer(system, omega)
        s_ii = local[:, internal][:, :, internal]
        loop = np.eye(len(internal)) - transfer @ s_ii
        _check_loop(loop, omega)
        return s_ee + local[:, external][:, :, internal] @ np.linalg.solve(loop, transfer @ local[:, internal][:, :,
                                                                                                          external])

    def _reduced(self, system, omega, offset=None) -> tuple:
        """(M0, B, direct, through) of the steady state at one omega (module header): R(a) = M0 a - j (X |a|^2) a - B
        s, outputs = direct s + through a. With `offset` the frequency is omega + offset and M0 is formed in the frame
        of omega (offset - (H - omega)): a frequency continuation steps offsets of ~kappa on a carrier ~1e4 kappa,
        where omega + offset alone rounds to eps omega (above its corrector tolerance at high Q)."""
        n = self.n_modes
        if offset is None:
            m0 = 1j * (omega * np.eye(n) - system['H']) + np.diag(0.5 * system['gamma'])
        else:
            m0 = 1j * (offset * np.eye(n) - (system['H'] - omega * np.eye(n))) + np.diag(0.5 * system['gamma'])
            omega = omega + offset
        c_matrix, d_matrix = system['C'], system['D']
        external, internal = system['external'], system['internal']
        d_e = d_matrix[external]
        c_ee = c_matrix[np.ix_(external, external)]
        if not internal:
            return m0, d_e.T.copy(), c_ee, d_e
        transfer = self._transfer(system, omega)[0]
        loop = np.eye(len(internal)) - transfer @ c_matrix[np.ix_(internal, internal)]
        _check_loop(loop[None], np.atleast_1d(omega))
        wt = np.linalg.solve(loop, transfer)
        d_i = d_matrix[internal]
        c_ie, c_ei = c_matrix[np.ix_(internal, external)], c_matrix[np.ix_(external, internal)]
        return (m0 - d_i.T @ wt @ d_i, d_e.T + d_i.T @ wt @ c_ie, c_ee + c_ei @ wt @ c_ie, d_e + c_ei @ wt @ d_i)

    def _drive(self, drive) -> np.ndarray:
        values = np.asarray(drive, dtype=np.complex128).reshape(-1)
        if values.size != len(self.ports) or not np.all(np.isfinite(values)):
            raise ValueError(f'CircuitNetwork: drive must be {len(self.ports)} finite complex port waves [sqrt(W)] '
                             f'(ports {self.ports}), got {values.size}')
        return values

    # ---- nonlinear steady state ----
    def _residual(self, a, m0, rhs):
        return m0 @ a - 1j * (self.kerr @ (a.real * a.real + a.imag * a.imag)) * a - rhs

    def _jacobian(self, a, m0):
        """Real (2N, 2N) Jacobian of (Re R, Im R) in (Re a, Im a)."""
        energy = a.real * a.real + a.imag * a.imag
        holomorphic = m0 - 1j * np.diag(self.kerr @ energy) - 1j * a[:, None] * self.kerr * a.conj()[None, :]
        conjugate = -1j * a[:, None] * self.kerr * a[None, :]
        plus, minus = holomorphic + conjugate, holomorphic - conjugate
        return np.block([[plus.real, -minus.imag], [plus.imag, minus.real]])

    def _stability(self, a, m0, has_lines):
        if has_lines:
            return None
        return bool(np.min(np.linalg.eigvals(self._jacobian(a, m0)).real) > 0.0)

    def steady_state(self, drive, omega, initial=None, tolerance=1e-12, max_iterations=60) -> dict:
        """One steady state at drive frequency omega [rad/s] with port waves `drive` (n_ports,) [sqrt(W)]: Newton from
        `initial` (default the linear solution); {'amplitudes' (N,), 'energies' (N,) [J], 'outputs' (n_ports,),
        'iterations', 'stable' (None with delay lines)}. Which branch a bistable drive lands on depends on the start:
        use continuation for branches. RuntimeError when Newton does not reach |R| <= tolerance |B s|."""
        system = self._system()
        s = self._drive(drive)
        omega = _finite('omega', omega)
        m0, b_matrix, direct, through = self._reduced(system, omega)
        rhs = b_matrix @ s
        a = np.linalg.solve(m0, rhs) if initial is None else np.asarray(initial, dtype=np.complex128).reshape(-1).copy()
        if a.size != self.n_modes:
            raise ValueError(f'CircuitNetwork.steady_state: initial needs {self.n_modes} amplitudes')
        scale = max(float(np.linalg.norm(rhs)), 1e-300)
        n = self.n_modes
        for iteration in range(max_iterations + 1):
            residual = self._residual(a, m0, rhs)
            if float(np.linalg.norm(residual)) <= tolerance * scale:
                break
            if iteration == max_iterations:
                raise RuntimeError(f'CircuitNetwork.steady_state: Newton did not converge in {max_iterations} '
                                   f'iterations (|R| / |B s| = {np.linalg.norm(residual) / scale:.3g}); start nearer '
                                   'or use continuation')
            step = np.linalg.solve(self._jacobian(a, m0), -np.concatenate([residual.real, residual.imag]))
            a = a + step[:n] + 1j * step[n:]
        return {'amplitudes': a, 'energies': np.abs(a) ** 2, 'outputs': direct @ s + through @ a,
                'iterations': iteration, 'stable': self._stability(a, m0, bool(self._lines))}

    def continuation(self, drive, omega, vary='power', stop=None, max_step=0.02, min_step=1e-9, tolerance=1e-12,
                     max_points=20000) -> dict:
        """Follow the steady-state branch from (drive, omega) while varying 'power' (lambda = total port power [W],
        the drive pattern scaled by sqrt(lambda / |drive|^2); from |drive|^2 > 0 to stop) or 'frequency' (lambda =
        omega [rad/s], drive fixed; to stop). Pseudo-arclength steps of at most max_step in scaled units (module
        header), the Newton corrector to |R| <= tolerance |B s|. {'parameter' (n,), 'amplitudes' (n, N), 'energies'
        (n, N), 'outputs' (n, n_ports), 'stable' (n,) bool or None (delay lines), 'segment' (n,) folds passed, 'fold'
        (n,) bool, 'folds': [{'parameter', 'amplitudes', 'energies', 'index'}], 'ended' ('stop', or 'start' when the
        branch turned back past the start)}. RuntimeError when the step falls below min_step or max_points is hit."""
        if vary not in VARIED:
            raise ValueError(f"continuation: vary must be one of {', '.join(VARIED)}, got {vary!r}")
        system = self._system()
        s = self._drive(drive)
        omega = _finite('omega', omega)
        has_lines = bool(self._lines)
        n = self.n_modes
        if vary == 'power':
            start = float(np.sum(np.abs(s) ** 2))
            if start <= 0.0:
                raise ValueError('continuation: the drive must be nonzero (its power is the starting parameter)')
            unit = s / math.sqrt(start)
            fixed = self._reduced(system, omega)

            def root(lam):
                if not lam > 0.0:
                    raise RuntimeError(f'continuation: the power branch reached P = {lam:.4g} W <= 0 (it turned back '
                                       'past zero drive); start nearer the branch or lower max_step')
                return math.sqrt(lam)

            def parts(lam):
                return fixed[0], fixed[1] @ (root(lam) * unit), fixed

            def derivative(a, lam):
                return -(fixed[1] @ unit) / (2.0 * root(lam))
        else:   # lam is the offset from the starting frequency (_reduced: frame of omega), reported as omega + lam
            start = omega

            def parts(lam):
                reduced = self._reduced(system, omega, lam)
                return reduced[0], reduced[1] @ s, reduced
        stop = _finite('stop', stop) if stop is not None else None
        if stop is None or stop == start or (vary == 'power' and stop <= 0.0):
            raise ValueError(f'continuation: stop must be a {vary} different from the start {start:.6g} (power > 0)')
        span = stop - start
        base = start if vary == 'power' else 0.0   # lam = base + w[-1] span: frequency offsets stay exact
        report = 0.0 if vary == 'power' else start
        if vary == 'frequency':
            step = _FD_STEP * abs(span)

            def derivative(a, lam):
                if not has_lines:
                    return 1j * a
                upper, lower = parts(lam + step), parts(lam - step)
                return ((upper[0] - lower[0]) @ a - (upper[1] - lower[1])) / (2.0 * step)
        samples = np.linspace(0.0, span, 9) if vary == 'frequency' else np.array([start, stop])
        linear = [np.linalg.solve(*parts(lam)[:2]) for lam in samples]
        a_scale = max(max(float(np.linalg.norm(a)) for a in linear), 1e-300)
        r_scale = max(max(float(np.linalg.norm(parts(lam)[1])) for lam in samples), 1e-300)

        def unpack(w):
            return (w[:n] + 1j * w[n:2 * n]) * a_scale, base + w[-1] * span

        def evaluate(w):
            a, lam = unpack(w)
            m0, rhs, _ = parts(lam)
            residual = self._residual(a, m0, rhs) / r_scale
            jac_z = self._jacobian(a, m0) * (a_scale / r_scale)
            jac_mu = derivative(a, lam) * (span / r_scale)
            jac = np.concatenate([jac_z, np.concatenate([jac_mu.real, jac_mu.imag])[:, None]], axis=1)
            return np.concatenate([residual.real, residual.imag]), jac

        def tangent(w, previous):
            jac = evaluate(w)[1]
            augmented = np.vstack([jac, previous[None, :]])
            rhs = np.zeros(2 * n + 1)
            rhs[-1] = 1.0
            vector = np.linalg.solve(augmented, rhs)
            vector /= np.linalg.norm(vector)
            return vector if vector @ previous > 0.0 else -vector

        def correct(predicted, direction, fixed_mu=False):
            """Newton on R = 0 plus the hyperplane through `predicted` normal to `direction` (or mu fixed)."""
            w = predicted.copy()
            for iteration in range(12):
                residual, jac = evaluate(w)
                if float(np.linalg.norm(residual)) <= tolerance:
                    return w, iteration
                row = np.zeros(2 * n + 1)
                if fixed_mu:
                    row[-1] = 1.0
                    constraint = 0.0
                else:
                    row = direction
                    constraint = float(direction @ (w - predicted))
                w = w + np.linalg.solve(np.vstack([jac, row[None, :]]), -np.append(residual, constraint))
            residual = evaluate(w)[0]
            return (w, 12) if float(np.linalg.norm(residual)) <= tolerance else (None, 12)

        first = np.zeros(2 * n + 1)
        first[:n], first[n:2 * n] = linear[0].real / a_scale, linear[0].imag / a_scale
        point, _ = correct(first, None, fixed_mu=True)
        if point is None:
            raise RuntimeError('continuation: Newton failed at the starting point')
        axis = np.zeros(2 * n + 1)
        axis[-1] = 1.0
        direction = tangent(point, axis)
        path, folds_at, segments = [point], [False], [0]
        folds = []
        segment, h, ended = 0, max_step, 'stop'
        while True:
            if len(path) >= max_points:
                raise RuntimeError(f'continuation: {max_points} points without reaching stop: raise max_points or '
                                   'max_step')
            candidate, iterations = correct(point + h * direction, direction)
            if candidate is None:
                h *= 0.5
                if h < min_step:
                    raise RuntimeError(f'continuation: step below {min_step:g} at {vary} '
                                       f'{report + unpack(point)[1]:.8g}: the corrector fails (a branch point?)')
                continue
            new_direction = tangent(candidate, direction)
            if direction[-1] * new_direction[-1] < 0.0:   # the mu component changed sign: a fold in (0, h]
                low, high = 0.0, h
                fold_point = candidate
                for _ in range(80):
                    middle = 0.5 * (low + high)
                    trial, _ = correct(point + middle * direction, direction)
                    if trial is None:
                        break
                    fold_point = trial
                    if tangent(trial, direction)[-1] * direction[-1] > 0.0:
                        low = middle
                    else:
                        high = middle
                    if high - low <= 1e-15 * max(1.0, high):
                        break
                path.append(fold_point)
                folds_at.append(True)
                segments.append(segment)
                segment += 1
                folds.append(len(path) - 1)
            mu = candidate[-1]
            if mu >= 1.0 or mu <= 0.0:
                target = 1.0 if mu >= 1.0 else 0.0
                fraction = (target - point[-1]) / (mu - point[-1])
                guess = point + fraction * (candidate - point)
                guess[-1] = target
                final, _ = correct(guess, None, fixed_mu=True)
                if final is None:
                    raise RuntimeError(f'continuation: Newton failed at the end point ({vary} {report + unpack(guess)[1]:.8g})')
                path.append(final)
                folds_at.append(False)
                segments.append(segment)
                ended = 'stop' if target == 1.0 else 'start'
                break
            path.append(candidate)
            folds_at.append(False)
            segments.append(segment)
            point, direction = candidate, new_direction
            h = min(1.5 * h, max_step) if iterations <= 3 else h
        parameters, amplitudes, outputs, stable = [], [], [], []
        for w in path:
            a, lam = unpack(w)
            m0, rhs, reduced = parts(lam)
            s_here = math.sqrt(lam) * unit if vary == 'power' else s
            parameters.append(report + lam)
            amplitudes.append(a)
            outputs.append(reduced[2] @ s_here + reduced[3] @ a)
            stable.append(self._stability(a, m0, has_lines))
        amplitudes = np.array(amplitudes)
        result = {'parameter': np.array(parameters), 'amplitudes': amplitudes, 'energies': np.abs(amplitudes) ** 2,
                  'outputs': np.array(outputs), 'stable': None if has_lines else np.array(stable, dtype=bool),
                  'segment': np.array(segments), 'fold': np.array(folds_at), 'ended': ended}
        result['folds'] = [{'parameter': result['parameter'][index], 'amplitudes': amplitudes[index],
                            'energies': result['energies'][index], 'index': index} for index in folds]
        return result

    # ---- time domain ----
    def integrate(self, drive, omega, duration, dt, initial=None, record_every=1) -> dict:
        """Fixed-step RK4 in the frame rotating at the carrier omega [rad/s] (module header): drive = port envelopes
        (n_ports,) [sqrt(W)] constant or a callable t -> (n_ports,); modes from `initial` (default 0); records every
        `record_every` steps. {'time' (n_rec,) [s], 'amplitudes' (n_rec, N), 'outputs' (n_rec, n_ports) envelopes,
        'final' (N,)}. ValueError for a line with dispersion or a delay below dt."""
        system = self._system()
        omega = _finite('omega', omega)
        steps = max(1, int(math.ceil(_positive('duration', duration) / _positive('dt', dt) - 1e-9)))
        dt = float(duration) / steps
        record_every = int(record_every)
        if record_every < 1:
            raise ValueError(f'integrate: record_every must be >= 1, got {record_every!r}')
        if callable(drive):
            def drive_at(t):
                return self._drive(drive(t))
        else:
            constant = self._drive(drive)

            def drive_at(t):
                return constant
        n_channels = len(self._channels)
        external = system['external']
        receivers, sources, transfers, delays = [], [], [], []
        for a, b, line in self._lines:
            if line.dispersion != 0.0:
                raise ValueError('integrate: a delay line with dispersion (gdd != 0) is frequency-domain only: '
                                 'build the time-domain line without beta2 (the envelope would need its own solver)')
            if line.delay < dt * (1.0 - 1e-12):
                raise ValueError(f'integrate: a line delay {line.delay:.4g} s below dt = {dt:.4g} s (an algebraic '
                                 'loop): lower dt')
            t_carrier = complex(line.transfer(omega))
            for receiver, source in ((b, a), (a, b)):
                receivers.append(receiver)
                sources.append(source)
                transfers.append(t_carrier)
                delays.append(line.delay)
        receivers, sources = np.array(receivers, dtype=int), np.array(sources, dtype=int)
        transfers, delays = np.array(transfers, dtype=np.complex128), np.array(delays)
        buffer_length = (int(math.ceil(float(np.max(delays)) / dt)) + 3) if delays.size else 1
        history = np.zeros((buffer_length, n_channels), dtype=np.complex128)
        stages = []   # (whole steps back k, fraction f) per stage offset c of the step: y(n + c - tau / dt)
        for offset in (0.0, 0.5, 1.0):
            back = np.maximum(delays / dt - offset, 0.0)
            whole = np.floor(back).astype(int)
            stages.append((whole, back - whole))
        matrix = 1j * (system['H'] - omega * np.eye(self.n_modes)) - np.diag(0.5 * system['gamma'])
        c_matrix, d_matrix = system['C'], system['D']
        d_t = d_matrix.T
        kerr_j = 1j * self.kerr

        def incoming(step_index, stage, t):
            x = np.zeros(n_channels, dtype=np.complex128)
            x[external] = drive_at(t)
            if receivers.size:
                whole, fraction = stages[stage]
                newer = history[(step_index - whole) % buffer_length, sources]
                older = history[(step_index - whole - 1) % buffer_length, sources]
                x[receivers] = transfers * ((1.0 - fraction) * newer + fraction * older)
            return x

        def rate(b, x):
            return matrix @ b + (kerr_j @ (b.real * b.real + b.imag * b.imag)) * b + d_t @ x

        b = np.zeros(self.n_modes, dtype=np.complex128) if initial is None else np.asarray(
            initial, dtype=np.complex128).reshape(-1).copy()
        if b.size != self.n_modes:
            raise ValueError(f'integrate: initial needs {self.n_modes} amplitudes')
        x_now = incoming(0, 0, 0.0)
        history[0] = c_matrix @ x_now + d_matrix @ b
        n_records = steps // record_every + 1
        times = np.empty(n_records)
        amplitudes = np.empty((n_records, self.n_modes), dtype=np.complex128)
        outputs = np.empty((n_records, len(external)), dtype=np.complex128)
        times[0], amplitudes[0], outputs[0] = 0.0, b, history[0, external]
        record = 1
        half_dt, sixth = 0.5 * dt, dt / 6.0
        for index in range(steps):
            t = index * dt
            x_half = incoming(index, 1, t + half_dt)
            x_next = incoming(index, 2, t + dt)
            k1 = rate(b, x_now)
            k2 = rate(b + half_dt * k1, x_half)
            k3 = rate(b + half_dt * k2, x_half)
            k4 = rate(b + dt * k3, x_next)
            b = b + sixth * (k1 + 2.0 * (k2 + k3) + k4)
            y = c_matrix @ x_next + d_matrix @ b
            history[(index + 1) % buffer_length] = y
            x_now = x_next
            if (index + 1) % record_every == 0:
                times[record], amplitudes[record], outputs[record] = t + dt, b, y[external]
                record += 1
        return {'time': times[:record], 'amplitudes': amplitudes[:record], 'outputs': outputs[:record], 'final': b}


def _finite_array(name, value) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must be finite')
    return array


def _check_loop(loop, omega) -> None:
    """ValueError where 1 - T C_ii (or 1 - T S_ii) is singular: an undamped loop through lines at that omega."""
    condition = np.linalg.cond(loop)
    bad = ~(condition < _CONDITION_LIMIT)
    if np.any(bad):
        where = float(np.atleast_1d(omega)[np.argmax(bad)])
        raise ValueError(f'CircuitNetwork: the joined channels form an undamped loop at omega = {where:.8g} rad/s '
                         f'(cond {float(np.max(condition)):.3g}): add loss or a port to the loop')
