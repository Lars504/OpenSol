"""Networks of Kerr resonators in time: many runs at once with drives, resonators and thermal noise of their own, the
spread of fabricated resonators and the count of the states reached; behind CircuitNetwork.integrate and spread (host
numpy)."""
# Frame rotating at the carrier omega (network header). The lines without delay are eliminated at the carrier, as in the
# steady state; what is left are the modes and the channels r = ports e and ends d of the delayed lines:
#   da/dt = -M a + j (X |a|^2 + delta(t)) a + B x_r,   y_r = C_r x_r + D_r a,   x_d(t) = t_l y_partner(t - tau)
# M the M0 of the steady state (per run where the resonators differ), t_l the line at the carrier (no dispersion).
# Step: ETDRK4 of resonator_dynamics with the matrix L = -M: linear modes, couplings and fixed points exact, one step h
# for the whole run and all runs. h = dt / 2^k, the largest with
#   h (3 max |X| |a|^2 + max |delta|) <= STEP,  two steps of a function of time in a row not bent more than CURVATURE;
# a step that breaks this starts the whole run anew with a smaller h (so the noise of a run depends on the seed only).
# With delays also 2 tau >= 2 h and h |M| <= _DELAY_STEP: y_d is kept at every half step and interpolated linearly.
# Functions of a matrix z = -M h: Taylor series of phi_3 at |z| <= 1/2, phi_k-1 = z phi_k + 1 / (k - 1)!, then doubled,
#   phi_k(2 z) = 2^-k (e^z phi_k(z) + sum_(j=1..k) phi_j(z) / (k - j)!),
# not by eigenvectors: one-way chains of equal resonators have none to spare (exceptional points).
# Noise: white classical waves of spectral density k_B T from every loss: sqrt(kappa_i) xi into the modes, xi into the
# open ports, (1 - |t|^2) k_B T at each end of a line, covariance k_B T (1 - S S^dag) out of a junction (Bosma): of an
# isolator that is the wave its absorbing load sends back through 'in', where no wave from 'out' arrives. All at one T:
# waves of covariance k_B T 1 enter and leave every part, so <a a^dag> = k_B T 1 whatever the wiring, reciprocal or not.
# The direct joins are eliminated with their noise, which leaves correlated white forces F_a and outgoing waves F_y with
# the densities S_aa, S_ay, S_yy. Per half step h' the response of the modes and the mean wave are drawn together:
#   <z z^dag> = int_0^h' e^(-M s) S_aa e^(-M^dag s) ds,  <z w^dag> = phi_1(-M h') S_ay,  <w w^dag> = S_yy / h'
# so that a linear network without delays has its exact statistics at any step; the stages of the Kerr term see z. The
# mean waves w travel the delayed lines with y_d, a delay rounded to half steps (to _DELAY_ROUNDING of it; without noise
# it is exact); the error of equipartition is then of second order in h |M|, about 1e-4.
# Arrays of the loop have the runs last, (modes, runs): a matrix shared by all runs is one BLAS product, one per run a
# sum over its entries of long products.
import math

import numpy as np

from ..core.constants import K_B
from ..core.model_check import SCRIPT_STRICT
from .resonator_dynamics import CURVATURE, STEP, _check_turning, _etdrk4, _Signal, _step_weights, _thermal_energy

_DELAY_STEP = 0.1          # h |M| with delayed lines: linear interpolation errs by about (h |M| / 2)^2 / 8
_DELAY_ROUNDING = 0.02     # largest relative change of a delay that noise rounds to half steps
_MAX_HALVINGS = 24         # of dt
_HALVINGS_AT_ONCE = 2      # the amplitudes after a step that was too long overstate what is needed
_FUNCTION_HALVINGS = 12    # of dt to follow a function of time
_DEFAULT_STEPS = 200
_TAYLOR = 14               # terms at |z| <= 1/2: 0.5^15 / 15! ~ 1e-17
_RANK = 1e-15              # eigenvalues of the noise covariance below this share of the largest are round-off
_VARIED = ('frequencies', 'kappa_i', 'kappa_e', 'kerr', 'coupling', 'drive')
_NEAR = 0.5                # end_states: nearest state at most this far, in distances to the next one


# ---- functions of matrices (..., n, n) ----
def _dagger(matrix):
    return np.conj(np.swapaxes(matrix, -1, -2))


def _halvings(matrix, limit) -> int:
    """Halvings that bring the largest row sum of all matrices to the limit."""
    norm = float(np.max(np.sum(np.abs(matrix), axis=-1)))
    if not math.isfinite(norm):
        raise ArithmeticError('CircuitNetwork: rates that are not finite')
    return max(0, math.ceil(math.log2(norm / limit))) if norm > 0.0 else 0


def _matrix_phi(z) -> tuple:
    """e^z, phi_1, phi_2, phi_3 of matrices z (module header)."""
    eye, halvings = np.eye(z.shape[-1]), _halvings(z, 0.5)
    y = z / 2.0 ** halvings
    third = np.zeros_like(y) + eye / math.factorial(_TAYLOR + 3)
    for k in range(_TAYLOR - 1, -1, -1):
        third = y @ third + eye / math.factorial(k + 3)
    second = y @ third + 0.5 * eye
    first = y @ second + eye
    whole = y @ first + eye
    for _ in range(halvings):
        third = 0.125 * (whole @ third + 0.5 * first + second + third)
        second = 0.25 * (whole @ second + first + second)
        first = 0.5 * (whole @ first + first)
        whole = whole @ whole
    return whole, first, second, third


def _accumulated(m, density, span):
    """int_0^span e^(-m s) density e^(-m^dag s) ds of a Hermitian density."""
    halvings = _halvings(m * span, 0.25)
    span = span / 2.0 ** halvings
    term = total = span * density
    for k in range(1, _TAYLOR):
        change = m @ term
        term = -span / (k + 1) * (change + _dagger(change))
        total = total + term
    decay = _matrix_phi(-m * span)[0]
    for _ in range(halvings):
        total = total + decay @ total @ _dagger(decay)
        decay = decay @ decay
    return total


def _runs_last(matrix):
    return np.ascontiguousarray(np.moveaxis(matrix, 0, -1)) if matrix.ndim == 3 else matrix


def _apply(matrix, vector):
    """(i, j) or (i, j, runs) times (j, runs)."""
    return matrix @ vector if matrix.ndim == 2 else np.einsum('ijr,jr->ir', matrix, vector)


# ---- arguments ----
def _real(name, value, shape, positive=False) -> np.ndarray:
    array = np.asarray(value)
    if np.iscomplexobj(array):
        raise ValueError(f'{name} must be real')
    array = array.astype(np.float64)
    if array.shape[1:] != shape or not np.all(np.isfinite(array)) or (positive and np.any(array <= 0.0)):
        raise ValueError(f"{name}: finite{' positive' if positive else ''} values of shape (runs"
                         f"{''.join(f', {size}' for size in shape)}) are needed, got shape {array.shape}")
    return array


def _checked_variation(network, variation) -> dict:
    """variation with its shapes checked; 'kerr' (runs, N, N)."""
    variation = {name: value for name, value in (variation or {}).items() if value is not None}
    unknown = [name for name in variation if name not in _VARIED]
    if unknown:
        raise ValueError(f"integrate: variation has {', '.join(map(repr, unknown))}; known: {', '.join(_VARIED)}")
    n = network.n_modes
    found = {}
    for name, value in variation.items():
        where = f'integrate: variation {name!r}'
        if name == 'kerr':
            value = np.asarray(value)
            found[name] = (_real(where, value, (n, n)) if value.ndim == 3
                           else _real(where, value, (n,))[:, :, None] * np.eye(n))
        elif name == 'coupling':
            array = np.asarray(value, dtype=np.complex128)
            if array.shape[1:] != (n, n) or not np.all(np.isfinite(array)) or np.any(
                    np.abs(array - _dagger(array)) > 1e-12 * np.max(np.abs(array), initial=0.0)):
                raise ValueError(f'{where}: finite Hermitian matrices (runs, {n}, {n}) are needed, got shape '
                                 f'{array.shape}')
            found[name] = array
        elif name == 'drive':
            array = np.asarray(value, dtype=np.complex128)
            if array.shape[1:] != (len(network.ports),) or not np.all(np.isfinite(array)):
                raise ValueError(f'{where}: finite factors of shape (runs, {len(network.ports)}) are needed, got '
                                 f'{array.shape}')
            found[name] = array
        else:
            found[name] = _real(where, value, (network.coupler_rates().size if name == 'kappa_e' else n,),
                                name in ('frequencies', 'kappa_e'))
    if 'kappa_i' in found and np.any(found['kappa_i'] < 0.0):
        raise ValueError("integrate: variation 'kappa_i' must be >= 0")
    return found


class _Drive:
    """The waves into the ports over the times of a run: (ports, runs or 1) at fractions of an interval."""

    def __init__(self, network, drive, times, factors):
        self.ports, self.times = network.ports, times
        self.signals = self.function = None
        if isinstance(drive, dict):
            unknown = [name for name in drive if name not in self.ports]
            if unknown:
                raise ValueError(f'integrate: drive names {unknown}, the ports are {self.ports}')
            self.signals = {self.ports.index(name): _Signal(f'drive {name!r}', value, times, dtype=np.complex128)
                            for name, value in drive.items()}
            self.shapes = [signal.samples.shape[1:] for signal in self.signals.values()]
            for signal in self.signals.values():
                signal.align(1)
            self.is_function = any(signal.function is not None for signal in self.signals.values())
            self.is_constant = all(signal.is_constant for signal in self.signals.values())
        else:
            self.function = drive if callable(drive) else None
            self.constant = self._checked(drive(0.0) if callable(drive) else drive)
            self.shapes = [self.constant.shape[1:] if self.constant.shape[1] > 1 else ()]
            self.is_function, self.is_constant = callable(drive), not callable(drive)
        self.factors = None if factors is None else factors.T

    def _checked(self, value):
        array = np.asarray(value, dtype=np.complex128)
        if array.ndim not in (1, 2) or array.shape[-1] != len(self.ports) or not np.all(np.isfinite(array)):
            raise ValueError(f'CircuitNetwork: drive must be {len(self.ports)} finite complex port waves [sqrt(W)] '
                             f'(ports {self.ports}), or (runs, {len(self.ports)}) of them, got shape {array.shape}')
        return array[:, None] if array.ndim == 1 else array.T

    def check(self, model_check):
        for signal in (self.signals or {}).values():
            if signal.function is None:
                _check_turning(signal.samples, model_check, 'CircuitNetwork.integrate')

    def values(self, index, fractions):
        """(m, ports, runs or 1)."""
        if self.signals is None:
            if self.function is None:
                found = self.constant[None]
            else:
                start, stop = self.times[index], self.times[index + 1]
                found = np.stack([self._checked(self.function(float(t)))
                                  for t in start + fractions * (stop - start)])
        else:
            parts = {port: signal.values(index, fractions) for port, signal in self.signals.items()}
            shape = np.broadcast_shapes((1, 1), *(part.shape for part in parts.values()))
            found = np.zeros((shape[0], len(self.ports), shape[1]), dtype=np.complex128)
            for port, part in parts.items():
                found[:, port] = part
        return found if self.factors is None else found * self.factors


class _Shifts:
    """Frequency shifts over time: the middle of each, part of the matrix M, and the rest of it over time."""

    def __init__(self, network, shifts, times):
        self.signals = {network._mode(mode): _Signal(f'shift of mode {mode}', value, times)
                        for mode, value in (shifts or {}).items()}
        self.shapes = [signal.samples.shape[1:] for signal in self.signals.values()]
        self.n_modes, self.middle = network.n_modes, {}
        for mode, signal in self.signals.items():
            signal.align(1)
            self.middle[mode] = 0.5 * (np.min(signal.samples, axis=0) + np.max(signal.samples, axis=0))
        self.moving = {mode: signal for mode, signal in self.signals.items() if not signal.is_constant}
        self.is_function = any(signal.function is not None for signal in self.moving.values())

    def add_middle(self, frequencies):
        """frequencies (N,) or (runs, N) with the middle shifts."""
        if not self.signals:
            return frequencies
        runs = np.broadcast_shapes(frequencies.shape[:-1], *((m.shape if m.size > 1 else ())
                                                             for m in self.middle.values()))
        found = np.broadcast_to(frequencies, runs + (self.n_modes,)).copy()
        for mode, middle in self.middle.items():
            found[..., mode] += middle if runs else middle[0]
        return found

    def values(self, index, fractions):
        """(m, modes, runs or 1) about the middle."""
        parts = {mode: signal.values(index, fractions) - self.middle[mode] for mode, signal in self.moving.items()}
        shape = np.broadcast_shapes((1, 1), *(part.shape for part in parts.values()))
        found = np.zeros((shape[0], self.n_modes, shape[1]))
        for mode, part in parts.items():
            found[:, mode] = part
        return found


def _run_count(runs, sizes) -> tuple:
    """(number of runs, whether the results have a run axis)."""
    if runs is not None and (int(runs) != runs or runs < 1):
        raise ValueError(f'runs must be a whole number >= 1, got {runs!r}')
    given = {size for size in sizes if size != 1} | ({int(runs)} if runs is not None else set())
    if len(given) > 1:
        raise ValueError(f'integrate: the arguments are for different numbers of runs: {sorted(given)}')
    return (given.pop() if given else 1), bool(runs is not None or sizes)


def _relative_temperatures(network, temperature, temperatures, model_check) -> tuple:
    """(k_B T [J] of the hottest, its share for the rest, for the modes (N,) and for the ports)."""
    own = dict(temperatures or {})
    ports = network.ports
    modes = np.full(network.n_modes, float(temperature))
    waves = np.full(len(ports), float(temperature))
    for name, value in own.items():
        if isinstance(name, str):
            if name not in ports:
                raise ValueError(f'integrate: temperatures names {name!r}, the ports are {ports}')
            waves[ports.index(name)] = value
        else:
            modes[network._mode(name)] = value
    every = np.concatenate([[float(temperature)], modes, waves])
    for value in np.unique(every):
        _thermal_energy(float(np.max(network.frequencies)), value, model_check, 'CircuitNetwork')
    hottest = float(np.max(every))
    if hottest == 0.0:
        return 0.0, 0.0, modes, waves
    return K_B * hottest, float(temperature) / hottest, modes / hottest, waves / hottest


# ---- the network for one run ----
class _Setup:
    """Matrices of the network at the carrier, in units of 1 / s, batched (runs, ...) where the resonators differ."""

    def __init__(self, network, omega, variation, shares):
        self.kerr = variation.get('kerr', network.kerr)
        system = network._system(variation)
        lines = network._lines
        for _, _, line in lines:
            if line.dispersion != 0.0:
                raise ValueError('integrate: a delay line with dispersion (gdd != 0) is frequency-domain only: '
                                 'build the time-domain line without beta2 (the envelope would need its own solver)')
        direct = [item for item in lines if item[2].delay == 0.0]
        delayed = [item for item in lines if item[2].delay > 0.0]
        joins = network._joins(system, omega, direct)
        _check_join_gain(joins)
        self.n_ports, self.n_modes = len(system['external']), network.n_modes
        ends = [index for a, b, _ in delayed for index in (a, b)]
        rest = system['external'] + ends
        self.m, self.into, self.direct, self.out = network._reduced(system, omega, joins=joins, channels=rest)
        self.transfer = np.array([line.transfer(omega) for _, _, line in delayed for _ in range(2)],
                                 dtype=np.complex128)            # into each end, from the other one (its partner)
        self.delays = np.array([line.delay for _, _, line in delayed for _ in range(2)])
        self.partner = np.arange(len(ends)) ^ 1
        if shares is not None:
            self._densities(network, system, joins, rest, variation, *shares)

    def _densities(self, network, system, joins, rest, variation, share, modes, waves):
        """S_aa, S_ay and S_yy (y at the delayed ends) in units of k_B T of the hottest (module header)."""
        joined, wt, transfer, c_matrix = joins
        n_channels, ports = c_matrix.shape[0], self.n_ports
        entering = np.concatenate([waves, share * np.maximum(1.0 - np.abs(self.transfer) ** 2, 0.0)])
        values, vectors = np.linalg.eigh(np.eye(n_channels) - c_matrix @ _dagger(c_matrix))
        junctions = share * (vectors * np.maximum(values, 0.0)) @ _dagger(vectors)
        lossy = share * np.maximum(1.0 - np.sum(np.abs(transfer) ** 2, axis=1), 0.0)     # waves into the joined ends
        solved = np.eye(len(joined)) + wt @ c_matrix[np.ix_(joined, joined)]               # (1 - T C_ii)^-1
        d_joined = np.swapaxes(system['D'][..., joined, :], -1, -2)
        out_joined = c_matrix[np.ix_(rest[ports:], joined)]
        ends = len(rest) - ports
        force = np.zeros(d_joined.shape[:-1] + (n_channels,), dtype=np.complex128)         # of junction waves
        force[..., joined] = d_joined @ wt
        wave = np.zeros((ends, n_channels), dtype=np.complex128)
        wave[:, joined] = out_joined @ wt
        wave[np.arange(ends), rest[ports:]] += 1.0
        kappa_i = variation.get('kappa_i', network.kappa_i)
        y_direct = self.direct[ports:]
        sources = ((self.into, y_direct, np.diag(entering)), (force, wave, junctions),
                   (d_joined @ solved, out_joined @ solved, np.diag(lossy)))
        self.s_aa = (kappa_i * modes)[..., None] * np.eye(self.n_modes) + sum(
            a @ density @ _dagger(a) for a, _, density in sources)
        self.s_ay = sum(a @ density @ _dagger(y) for a, y, density in sources)
        self.s_yy = sum(y @ density @ _dagger(y) for _, y, density in sources)

    def noise_root(self, half):
        """Factor L of the covariance of (z, w sqrt(h')) per half step: unit white numbers -> them."""
        covariance = _accumulated(self.m, self.s_aa, half)
        if self.delays.size:
            cross = math.sqrt(half) * _matrix_phi(-self.m * half)[1] @ self.s_ay
            corner = np.broadcast_to(self.s_yy, cross.shape[:-2] + self.s_yy.shape)
            covariance = np.concatenate([np.concatenate([covariance, cross], axis=-1),
                                         np.concatenate([_dagger(cross), corner], axis=-1)], axis=-2)
        values, vectors = np.linalg.eigh(0.5 * (covariance + _dagger(covariance)))
        largest = float(np.max(values))
        if np.min(values) < -1e-9 * largest:
            raise ArithmeticError('CircuitNetwork: the covariance of the noise is not positive')
        keep = np.any(values.reshape(-1, values.shape[-1]) > _RANK * largest, axis=0)
        return (vectors * np.sqrt(np.maximum(values, 0.0))[..., None, :])[..., keep]


def _check_join_gain(joins) -> None:
    joined, _, transfer, c_matrix = joins
    if joined:
        radius = float(np.max(np.abs(np.linalg.eigvals(transfer @ c_matrix[np.ix_(joined, joined)]))))
        if radius > 1.0 + 1e-9:
            raise ValueError(f'integrate: a wave grows by {radius:.4g} per round trip through joins without delay: '
                             'without a delay or a saturation there is nothing to compute in time')


# ---- the run ----
def integrate(network, drive, omega, duration, dt, initial, record_every, runs, variation, shifts, temperature,
              temperatures, seed, settle, model_check=SCRIPT_STRICT) -> dict:
    """CircuitNetwork.integrate."""
    omega, duration = float(omega), float(duration)
    for name, value in (('omega', omega), ('duration', duration), ('dt', 1.0 if dt is None else float(dt))):
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f'integrate: {name} must be finite and > 0, got {value!r}')
    if int(record_every) != record_every or record_every < 1:
        raise ValueError(f'integrate: record_every must be a whole number >= 1, got {record_every!r}')
    if not (math.isfinite(settle) and settle >= 0.0):
        raise ValueError(f'integrate: settle must be finite and >= 0 s, got {settle!r}')
    steps = _DEFAULT_STEPS if dt is None else max(1, math.ceil(duration / dt - 1e-9))
    dt = duration / steps
    times = np.linspace(0.0, duration, steps + 1)
    variation = _checked_variation(network, variation)
    thermal, *shares = _relative_temperatures(network, temperature, temperatures, model_check)
    drive = _Drive(network, drive, times, variation.get('drive'))
    drive.check(model_check)
    moving = _Shifts(network, shifts, times)
    steady = initial if isinstance(initial, dict) else None
    start = np.zeros(network.n_modes) if initial is None else initial['amplitudes'] if steady else initial
    start = np.asarray(start, dtype=np.complex128)
    if start.ndim not in (1, 2) or start.shape[-1] != network.n_modes or not np.all(np.isfinite(start)):
        raise ValueError(f'integrate: initial needs {network.n_modes} finite amplitudes, or (runs, '
                         f'{network.n_modes}), got shape {start.shape}')
    sizes = [value.shape[0] for value in variation.values()] + [
        shape[0] for shape in drive.shapes + moving.shapes + [start.shape[:-1]] if shape]
    count, has_runs = _run_count(runs, sizes)
    frequencies = variation.get('frequencies', network.frequencies)
    moved = moving.add_middle(frequencies)
    if moved is not frequencies:
        variation['frequencies'] = moved
    if network._tables:
        changes = network._table_variation(network._system(variation), omega)
        from .network import _JUNCTION_VARIATION
        if changes > _JUNCTION_VARIATION:
            model_check.warn(f'CircuitNetwork.integrate: a tabulated junction changes by up to {changes:.2g} over the '
                             'lines of the modes', 'the run keeps its S matrix at the carrier, without the delay and '
                             'the filtering this stands for (a guide of some length belongs into add_line)')
    setup = _Setup(network, omega, variation, shares if thermal else None)
    start = np.broadcast_to(start[:, None] if start.ndim == 1 else start.T, (network.n_modes, count))
    noise_seed = np.random.default_rng(seed).integers(2 ** 63) if thermal else None
    halvings = _first_halvings(setup, dt, start, thermal, model_check)
    while True:
        if halvings > _MAX_HALVINGS:
            raise ArithmeticError(f'CircuitNetwork: steps below {dt / 2.0 ** _MAX_HALVINGS:.3g} s are needed: the '
                                  'drive, a shift or the Kerr shift is far out of range')
        found = _attempt(setup, drive, moving, dt, steps, int(record_every), halvings, start, steady, thermal,
                         noise_seed, math.ceil(settle / dt - 1e-9))
        if isinstance(found, dict):
            break
        halvings += found
    records = found['amplitudes'].shape[0]
    found = {'time': times[::int(record_every)][:records], **found}
    if not has_runs:
        for name in ('amplitudes', 'outputs'):
            found[name] = found[name][:, 0]
        for name in ('final', 'settled'):
            if name in found:
                found[name] = found[name][0]
    return found


def _first_halvings(setup, dt, start, thermal, model_check) -> int:
    rate = 3.0 * float(np.max(np.abs(setup.kerr) @ np.max(np.abs(start) ** 2, axis=1)))
    halvings = max(0, math.ceil(math.log2(dt * rate / STEP))) if rate > 0.0 else 0
    if setup.delays.size:
        shortest = float(np.min(setup.delays))
        halvings = max(halvings, _halvings(setup.m * dt, _DELAY_STEP))
        for_delay = math.ceil(math.log2(dt / shortest) - 1e-9)
        if for_delay > halvings + 3:
            model_check.warn(f'CircuitNetwork.integrate: a line with the short delay {shortest:.3g} s sets the step',
                             'the run takes more than eight times the steps its modes need; give such a line the delay '
                             '0, its phase and loss stay')
        halvings = max(halvings, for_delay)
        while thermal and halvings < _MAX_HALVINGS:
            back = setup.delays * 2.0 ** (halvings + 1) / dt
            if np.all(np.abs(np.round(back) - back) <= _DELAY_ROUNDING * back):
                break
            halvings += 1
    return halvings


def _attempt(setup, drive, moving, dt, steps, record_every, halvings, start, steady, thermal, noise_seed,
             settle_steps):
    """The run with steps dt / 2^halvings: its result, or the further halvings a step asked for."""
    parts = 1 << halvings
    h = dt / parts
    half = 0.5 * h
    whole, *weights = _matrix_phi(-setup.m * h)
    decay, first, _, _ = _matrix_phi(-setup.m * half)
    coefficients = [_runs_last(matrix) for matrix in (decay, whole, half * first, *_step_weights(h, *weights))]
    n_ports, n_modes, runs = setup.n_ports, setup.n_modes, start.shape[1]
    ends = setup.delays.size
    into_ports, into_ends = (_runs_last(setup.into[..., part]) for part in (slice(n_ports), slice(n_ports, None)))
    out_ports, out_ends = (_runs_last(setup.out[..., part, :]) for part in (slice(n_ports), slice(n_ports, None)))
    direct = setup.direct
    transfer = setup.transfer[:, None]
    back = 2.0 * setup.delays / h
    if thermal:
        back = np.round(back)
    newer = np.floor(back + 1e-9).astype(int)
    share = np.maximum(back - newer, 0.0)[:, None]
    length = int(np.max(newer, initial=0)) + 4
    smooth = np.zeros((length, ends, runs), dtype=np.complex128)     # y_d at every half step
    white = np.zeros((length, ends, runs), dtype=np.complex128)      # its mean noise over the half step that follows
    partner = setup.partner
    if thermal:
        root = _runs_last(setup.noise_root(half))
        generator = np.random.default_rng(noise_seed)
        sigma = math.sqrt(0.5 * thermal)
        spread_ends = _runs_last(half * first @ setup.into[..., n_ports:])   # mean waves into the ends -> modes

    def returning(place):
        """Waves into the delayed ends at the half step `place`."""
        rows = (place - newer) % length
        found = smooth[rows, partner]
        if np.any(share):
            found = (1.0 - share) * found + share * smooth[(rows - 1) % length, partner]
        return transfer * found

    def noisy(place):
        """Two half steps of noise from `place` on: what each adds to the modes."""
        draws = generator.standard_normal((2, root.shape[1], 2 * runs)).view(np.complex128)
        kicks = []
        for part in range(2):
            drawn = _apply(root, sigma * draws[part])
            kick = drawn[:n_modes]
            if ends:
                entering = transfer * white[(place + part - newer) % length, partner]
                kick = kick + _apply(spread_ends, entering)
                white[(place + part) % length] = (drawn[n_modes:] / math.sqrt(half) + direct[n_ports:, n_ports:]
                                                  @ entering)
            kicks.append(kick)
        return kicks

    kerr = setup.kerr
    diagonal = np.diagonal(kerr, axis1=-2, axis2=-1)
    if np.count_nonzero(kerr) == np.count_nonzero(diagonal):
        self_kerr = diagonal.T if diagonal.ndim == 2 else diagonal[:, None]

        def frequency_shift(energy):
            return self_kerr * energy
    else:
        kerr = _runs_last(kerr)

        def frequency_shift(energy):
            return _apply(kerr, energy)
    linear = not np.any(kerr)
    fractions = np.linspace(0.0, 1.0, 2 * parts + 1)
    followed = halvings < _FUNCTION_HALVINGS
    scales = [0.0, 0.0]
    bent = [False, False]

    def too_bent(signal, values):
        """Whether two steps in a row see the function `signal` (0 drive, 1 shifts) bend too much."""
        if values.shape[0] == 1:
            return False
        scales[signal] = max(scales[signal], float(np.max(np.abs(values))))
        bends = np.max(np.abs(values[:-2:2] - 2.0 * values[1::2] + values[2::2]).reshape(parts, -1), axis=1)
        bends = np.append(bent[signal], bends > CURVATURE * scales[signal])
        bent[signal] = bool(bends[-1])
        return bool(np.any(bends[1:] & bends[:-1]))

    b = start.astype(np.complex128)
    waves = drive.values(0, fractions)
    if ends and steady is not None:
        smooth[:] = _steady_ends(setup, waves[0], b)
    incoming = returning(0)
    records = steps // record_every + 1
    amplitudes = np.empty((records, runs, n_modes), dtype=np.complex128)
    outputs = np.empty((records, runs, n_ports), dtype=np.complex128)

    def record(number, wave):
        amplitudes[number] = b.T
        outputs[number] = (direct[:n_ports, :n_ports] @ wave + direct[:n_ports, n_ports:] @ incoming
                           + _apply(out_ports, b)).T

    if ends:
        smooth[0] = direct[n_ports:, :n_ports] @ waves[0] + direct[n_ports:, n_ports:] @ incoming + _apply(out_ends, b)
    record(0, waves[0])
    offsets = moving.values(0, fractions) if moving.moving else None
    final = None
    for index in range(steps + settle_steps):
        if index == steps:            # no noise from here on, drive and shifts held
            final = b
            thermal = 0.0
            white[:] = 0.0
            waves = waves[-1:]
            offsets = None if offsets is None else offsets[-1:]
        elif 0 < index < steps:
            if not drive.is_constant:
                waves = drive.values(index, fractions)
            if offsets is not None:
                offsets = moving.values(index, fractions)
        if followed and index < steps and (drive.is_function and too_bent(0, waves)
                                           or moving.is_function and too_bent(1, offsets)):
            return 1
        if index == 0 or index == steps or waves.shape[0] > 1:
            forces = [_apply(into_ports, wave) for wave in waves]
        largest_offset = 0.0 if offsets is None else float(np.max(np.abs(offsets)))
        for part in range(parts):
            force = forces[2 * part:2 * part + 3] if len(forces) > 1 else forces * 3
            offset = None if offsets is None else (offsets[2 * part:2 * part + 3] if offsets.shape[0] > 1
                                                   else np.broadcast_to(offsets, (3,) + offsets.shape[1:]))
            place = 2 * (index * parts + part)
            if ends:
                arriving = [incoming, returning(place + 1), returning(place + 2)]
                force = [known + _apply(into_ends, wave) for known, wave in zip(force, arriving)]
            kicks = noisy(place) if thermal else None
            if not linear:
                largest = float(np.max(np.abs(frequency_shift(b.real * b.real + b.imag * b.imag))))
                if not math.isfinite(largest):
                    raise ArithmeticError('CircuitNetwork: the amplitudes are not finite')
                rate = 3.0 * largest + largest_offset
            else:
                rate = largest_offset
            if h * rate > STEP:
                return min(_HALVINGS_AT_ONCE, math.ceil(math.log2(h * rate / STEP)))

            def rest(x, stage, force=force, offset=offset):
                if linear and offset is None:
                    return force[stage]
                shift = 0.0 if linear else frequency_shift(x.real * x.real + x.imag * x.imag)
                if offset is not None:
                    shift = shift + offset[stage]
                return 1j * shift * x + force[stage]

            middle, b = _etdrk4(b, coefficients, rest, _apply, kicks)
            if ends:
                later = waves[2 * part + 1:2 * part + 3] if waves.shape[0] > 1 else (waves[0], waves[0])
                for step, mode, wave, arrived in zip((1, 2), (middle, b), later, arriving[1:]):
                    smooth[(place + step) % length] = (direct[n_ports:, :n_ports] @ wave + direct[n_ports:, n_ports:]
                                                       @ arrived + _apply(out_ends, mode))
                incoming = arriving[2]
        if index < steps and (index + 1) % record_every == 0:
            record((index + 1) // record_every, waves[-1])
    if not np.all(np.isfinite(b)):
        raise ArithmeticError('CircuitNetwork: the amplitudes are not finite')
    found = {'amplitudes': amplitudes, 'outputs': outputs, 'final': (b if final is None else final).T.copy()}
    if settle_steps:
        found['settled'] = b.T.copy()
    return found


def _steady_ends(setup, wave, b):
    """y_d of a steady state b (modes, runs) under the port waves `wave`."""
    n_ports, ends = setup.n_ports, setup.delays.size
    back = np.zeros((ends, ends), dtype=np.complex128)
    back[np.arange(ends), setup.partner] = setup.transfer
    known = setup.direct[n_ports:, :n_ports] @ wave + _apply(_runs_last(setup.out[..., n_ports:, :]), b)
    return np.linalg.solve(np.eye(ends) - setup.direct[n_ports:, n_ports:] @ back, known)


# ---- spread and count ----
def spread(network, runs, seed, frequencies, kappa_i, kappa_e, kerr, coupling, drive_amplitude, drive_phase) -> dict:
    """CircuitNetwork.spread."""
    if int(runs) != runs or runs < 1:
        raise ValueError(f'runs must be a whole number >= 1, got {runs!r}')
    runs, n = int(runs), network.n_modes
    rates, ports = network.coupler_rates(), len(network.ports)
    generator = np.random.default_rng(seed)

    def errors(name, size, count):
        """(runs, count) normal numbers of the standard deviations `size`, drawn in any case."""
        size = np.asarray(size, dtype=np.float64)
        if not np.all(np.isfinite(size)) or np.any(size < 0.0) or size.shape not in ((), (count,)):
            raise ValueError(f'spread: {name} must be finite and >= 0, one number or {count} of them, got {size!r}')
        return size * generator.standard_normal((runs, count))

    found = {'frequencies': network.frequencies * (1.0 + errors('frequencies', frequencies, n)),
             'kappa_i': network.kappa_i * np.exp(errors('kappa_i', kappa_i, n)),
             'kappa_e': rates * np.exp(errors('kappa_e', kappa_e, rates.size))}
    factors = np.exp(0.5 * errors('kerr', kerr, n))
    found['kerr'] = network.kerr * (factors[:, :, None] * factors[:, None, :])
    pairs = np.triu_indices(n, 1)
    links = np.ones((runs, n, n))
    links[:, pairs[0], pairs[1]] = np.exp(errors('coupling', coupling, pairs[0].size))
    links[:, pairs[1], pairs[0]] = links[:, pairs[0], pairs[1]]
    found['coupling'] = network.coupling * links
    amplitude, phase = errors('drive_amplitude', drive_amplitude, ports), errors('drive_phase', drive_phase, ports)
    found['drive'] = np.exp(amplitude + 1j * phase)
    given = {'frequencies': frequencies, 'kappa_i': kappa_i, 'kappa_e': kappa_e, 'kerr': kerr, 'coupling': coupling,
             'drive': np.any(drive_amplitude) or np.any(drive_phase)}
    return {name: value for name, value in found.items() if np.any(given[name])}


def end_states(amplitudes, states) -> dict:
    """Which of the given states each run ended in, e.g. the truth table of a gate or the errors of a memory.

    amplitudes (runs, N): 'settled' of CircuitNetwork.integrate(settle=...), which tells the basin a run belongs to, or
    'final'. states: {name: amplitudes (N,)} of two or more states, as steady_state or continuation give them; to ask
    some of the modes only, cut both to them. The sizes |a| are compared, not the phases, which differ between
    resonators of unequal frequency; a run must be twice as near to its state as to the next one.

    {'state' (runs,): position in `names`, -1 for none of them, 'names', 'counts', 'fractions', 'errors': {name: ..}
    (one standard deviation of the binomial count; 1 / runs where no or every run is there), 'undecided': number of
    runs with -1}."""
    found = np.abs(np.asarray(amplitudes, dtype=np.complex128))
    names = list(states)
    sizes = np.abs(np.array([np.asarray(states[name], dtype=np.complex128) for name in names]))
    if found.ndim != 2 or sizes.shape != (len(names), found.shape[1]) or len(names) < 2 or found.shape[0] < 1:
        raise ValueError(f'end_states: amplitudes (runs, N) and two or more states (N,) are needed, got shapes '
                         f'{found.shape} and {sizes.shape}')
    if not (np.all(np.isfinite(found)) and np.all(np.isfinite(sizes))):
        raise ValueError('end_states: the amplitudes must be finite')
    distance = np.sqrt(np.sum((found[:, None] - sizes) ** 2, axis=2))
    order = np.sort(distance, axis=1)
    state = np.where(order[:, 0] <= _NEAR * order[:, 1], np.argmin(distance, axis=1), -1)
    runs = found.shape[0]
    counts = [int(np.count_nonzero(state == index)) for index in range(len(names))]
    shares = [count / runs for count in counts]
    return {'state': state, 'names': names, 'counts': dict(zip(names, counts)), 'fractions': dict(zip(names, shares)),
            'errors': {name: math.sqrt(p * (1.0 - p) / runs) if 0.0 < p < 1.0 else 1.0 / runs
                       for name, p in zip(names, shares)}, 'undecided': int(np.count_nonzero(state < 0))}
