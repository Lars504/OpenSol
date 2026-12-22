"""Harmonic-balance numerics of the periodic steady state (periodic_fem.py; plain numpy, no model imports): drive
spectra of the waveforms.Waveform kinds and of the external circuits' sources (core.circuit_sources.SourceSpec: SIN,
PULSE, PWM in their steady periodic state, truncated at the highest kept order), the base frequency of commensurate
tones, the kept harmonic orders, the
alternating frequency-time transform (AFT: harmonics <-> equally spaced samples over one period by real FFTs), the
lowest value of a harmonic series over a period, the real packing of the complex harmonic unknowns and a restarted
right-preconditioned GMRES on real vectors (the harmonic Jacobian is only real-linear: the nonlinearity couples A_k
with conj(A_m)).

Convention (as magnetic_fields_ac): x(t) = X_0 + Re sum_k>0 X_k exp(j k omega0 t), peak phasors, omega0 = 2 pi f0;
the harmonic_analysis tables' C_k equal X_k (sine amplitude |X_k|, sine phase angle(j X_k))."""
import math

import numpy as np

HARMONIC_SETS = ('auto', 'all', 'odd')
MAX_BASE_ORDER = 1000       # tones are commensurate when each is a whole multiple (<= this) of one base frequency
COMMENSURATE_TOLERANCE = 1e-9   # relative mismatch of a tone against a whole multiple of the base frequency
MIN_TIME_POINTS = 16        # automatic AFT samples per period: at least this many ...
OVERSAMPLING = 4            # ... and the power of two >= OVERSAMPLING x the highest kept order (aliasing of the
                            # saturating law's harmonics into the kept ones stays below the truncation)
MINIMUM_ITERATIONS = 6      # points tried by period_minimum around the lowest sample (Newton: quadratic convergence)
GMRES_RESTART = 30          # Krylov vectors per GMRES cycle (each a real vector of the whole harmonic unknown)
SPECTRUM_FLOOR = 1e-12      # circuit-source harmonics below this x the largest are exact zeros (the even orders of a
                            # half-wave symmetric pulse train come out at round-off)


def waveform_spectrum(waveform, amplitude=1.0) -> tuple:
    """(dc, ((frequency [Hz], peak phasor), ...)) of amplitude x a waveforms.Waveform in its steady periodic state:
    sine offset + sin(2 pi f t + phase) -> dc offset, phasor -j e^(j phase); sum_of_sines a_k sin(2 pi n_k f t +
    phase_k) -> one tone per term at n_k f; constant -> dc 1; a ramped start is a transient and ignored. An expression
    has no spectrum: ValueError. Tones of one frequency are summed; a tone at 0 Hz is a constant (dc)."""
    amplitude = float(amplitude)
    if waveform.kind == 'constant':
        return amplitude, ()
    if waveform.kind == 'expression':
        raise ValueError(f'the waveform {waveform.describe()} has no harmonic spectrum: a periodic steady-state '
                         "study needs 'sine', 'sum_of_sines' or 'constant' drives")
    if waveform.kind == 'sine':
        terms = ((float(waveform.frequency), 1.0, float(waveform.phase)),)
    else:
        terms = tuple((float(order) * float(waveform.frequency), float(value), float(phase))
                      for order, value, phase in waveform.harmonics)
    dc = amplitude * float(waveform.offset)
    tones = {}
    for frequency, value, phase in terms:
        if frequency <= 0.0:
            dc += amplitude * value * math.sin(math.radians(phase))
            continue
        phasor = -1j * amplitude * value * complex(math.cos(math.radians(phase)), math.sin(math.radians(phase)))
        tones[frequency] = tones.get(frequency, 0j) + phasor
    return dc, tuple(sorted(tones.items()))


def source_fundamental(spec, label='source') -> float:
    """Fundamental frequency [Hz] of an external-circuit source (core.circuit_sources.SourceSpec: its transient
    waveform, else DC; the AC phasor is not read, as in a transient run) in its steady periodic state; 0 for a
    constant. ValueError for a waveform without one: PWL (no period), a damped SIN (theta != 0 decays), a PULSE with
    ncycles > 0 (it stops), a sinusoidal PWM whose modulation and carrier have no common period (orders <=
    MAX_BASE_ORDER)."""
    if spec.is_constant:
        return 0.0
    if spec.sin is not None:
        damping = float(spec.sin[4])
        if damping != 0.0:
            raise ValueError(f'{label}: SIN with damping theta = {damping:g} 1/s has no periodic steady state (it '
                             'decays): a periodic steady-state study needs theta = 0')
        return float(spec.sin[2])
    if spec.pwl is not None:
        raise ValueError(f'{label}: a PWL waveform has no period: a periodic steady-state study needs SIN, PULSE or '
                         'PWM sources (or DC)')
    if spec.pulse is not None:
        cycles = int(spec.pulse[7])
        if cycles:
            raise ValueError(f'{label}: PULSE with ncycles = {cycles} stops after them (no periodic steady state): set '
                             'ncycles 0')
        return 1.0 / float(spec.pulse[6])
    frequency, modulation = float(spec.pwm[2]), float(spec.pwm[7])
    if modulation == 0.0:
        return frequency
    try:
        return base_frequency((frequency, modulation))
    except ValueError:
        raise ValueError(f'{label}: PWM carrier {frequency:g} Hz and modulation fmod {modulation:g} Hz have no common '
                         f'period (orders <= {MAX_BASE_ORDER}): the pulse train never repeats') from None


def _edge_harmonics(edges, period, orders) -> np.ndarray:
    """Peak phasors (len(orders),) of a periodic piecewise-linear signal from its edges over one period: (midpoint
    [s], width [s] (0: an ideal jump), height) each, x' = sum of the edge ramps, so j w X = (2 / period) sum h
    exp(-j w m) sinc(w width / 2) at w = 2 pi order / period."""
    midpoints, widths, heights = (np.asarray(part, dtype=np.float64) for part in zip(*edges))
    omega = 2.0 * math.pi * np.asarray(orders, dtype=np.float64)[:, None] / float(period)
    terms = heights[None, :] * np.exp(-1j * omega * midpoints[None, :]) * np.sinc(omega * widths[None, :]
                                                                                   / (2.0 * math.pi))
    return (2.0 / float(period)) * terms.sum(axis=1) / (1j * omega[:, 0])


def source_spectrum(spec, base, highest, label='source') -> dict:
    """{order: peak phasor} (order 0: the real mean; conventions as waveform_spectrum) of an external-circuit source's
    steady periodic state on the base frequency [Hz] up to order `highest`: SIN(vo va f td 0 phase) the dc vo and
    -j va exp(j (phase - 360 f td)) at f; PULSE / PWM the exact Fourier series of their trapezoidal (or ideal) edges
    (the sinusoidal PWM over the common period of carrier and modulation), truncated at `highest` (their spectrum
    has no end); harmonics below SPECTRUM_FLOOR x the largest dropped. ValueError when the source's fundamental is no
    whole multiple of base or exceeds `highest` (source_fundamental's refusals too)."""
    fundamental = source_fundamental(spec, label)
    if not fundamental:
        value = float(spec.at(0.0))
        return {0: complex(value)} if value != 0.0 else {}
    multiple = whole_multiple(fundamental, base)
    if not multiple:
        raise ValueError(f'{label}: its period 1 / {fundamental:g} Hz is no whole fraction of the steady state period '
                         f'1 / {base:g} Hz (its frequency must be a whole multiple of the base frequency)')
    if multiple > int(highest):
        raise ValueError(f'{label}: its fundamental {fundamental:g} Hz is order {multiple} of the base frequency '
                         f'{base:g} Hz, above highest_order {int(highest)}: raise highest_order')
    if spec.sin is not None:
        offset, amplitude, frequency, delay, _, phase = (float(value) for value in spec.sin)
        angle = math.radians(phase) - 2.0 * math.pi * frequency * delay
        out = {multiple: -1j * amplitude * complex(math.cos(angle), math.sin(angle))}
        if offset != 0.0:
            out[0] = complex(offset)
        return out
    if spec.pulse is not None:
        low, high, delay, rise, fall, width, period, _ = spec.pulse
        height = high - low
        edges = ((delay + 0.5 * rise, rise, height), (delay + rise + width + 0.5 * fall, fall, -height))
        mean = low + height * (0.5 * rise + width + 0.5 * fall) / period
    else:
        low, high, frequency, duty, delay, rise, fall, modulation, index, phase = spec.pwm
        carrier = 1.0 / frequency
        period = 1.0 / fundamental
        count = int(round(period / carrier))
        k = np.arange(count, dtype=np.float64)
        duties = (np.full(count, duty) if modulation == 0.0 else
                  duty + 0.5 * index * np.sin(2.0 * math.pi * modulation / frequency * k + math.radians(phase)))
        height = high - low
        starts = delay + k * carrier
        edges = tuple(zip(starts + 0.5 * (1.0 - duties) * carrier, np.full(count, rise), np.full(count, height)))
        edges += tuple(zip(starts + 0.5 * (1.0 + duties) * carrier, np.full(count, fall), np.full(count, -height)))
        mean = low + height * float(duties.mean())
    harmonics = np.arange(1, int(highest) // multiple + 1)
    values = _edge_harmonics(edges, period, harmonics)
    largest = max(float(np.abs(values).max()), abs(mean))
    out = {int(order) * multiple: complex(value) for order, value in zip(harmonics, values)
           if abs(value) > SPECTRUM_FLOOR * largest}
    if abs(mean) > SPECTRUM_FLOOR * largest:
        out[0] = complex(mean)
    return out


def whole_multiple(frequency, base) -> int:
    """The order n with frequency = n base (COMMENSURATE_TOLERANCE relative), else 0."""
    ratio = frequency / base
    order = int(round(ratio))
    return order if order >= 1 and abs(ratio - order) <= COMMENSURATE_TOLERANCE * ratio else 0


def base_frequency(frequencies, period=0.0) -> float:
    """The base frequency f0 [Hz] of the periodic steady state: 1 / period when period > 0 (every tone a whole multiple
    of it, else ValueError), else the largest f0 of which every tone is a whole multiple of order <= MAX_BASE_ORDER
    (two tones 50 and 60 Hz: 10 Hz). Incommensurate tones (no such f0) and no tone at all raise ValueError: a
    quasi-periodic drive has no period, it needs a multi-time harmonic balance (one base frequency per tone), which is
    not implemented."""
    tones = sorted({float(value) for value in frequencies if float(value) > 0.0})
    if period > 0.0:
        base = 1.0 / float(period)
        stray = [value for value in tones if not whole_multiple(value, base)]
        if stray:
            raise ValueError(f'the drive tones {", ".join(f"{value:g}" for value in stray)} Hz are no whole '
                             f'multiples of 1 / period = {base:g} Hz: set the period to a common period of every tone '
                             '(or 0: the automatic one)')
        return base
    if not tones:
        raise ValueError('no drive is periodic (sine or sum_of_sines): a periodic steady state needs a periodic '
                         'drive, or set the period')
    lowest = tones[0]
    for divisor in range(1, MAX_BASE_ORDER + 1):
        base = lowest / divisor
        if all(whole_multiple(value, base) and whole_multiple(value, base) <= MAX_BASE_ORDER for value in tones):
            return base
    raise ValueError(f'the drive tones {", ".join(f"{value:g}" for value in tones)} Hz are incommensurate (no common '
                     f'period with orders <= {MAX_BASE_ORDER}): a quasi-periodic drive needs a multi-time harmonic '
                     'balance, which is not implemented; round the tones to multiples of one base frequency or run '
                     'the time-dependent study')


def spectrum_orders(spectrum, base) -> dict:
    """{order: phasor} of a waveform_spectrum on the base frequency (order 0: the dc, real); ValueError for a tone
    that is no whole multiple (base_frequency checked them all)."""
    dc, tones = spectrum
    orders = {0: complex(dc)} if dc != 0.0 else {}
    for frequency, phasor in tones:
        order = whole_multiple(frequency, base)
        if not order:
            raise ValueError(f'drive tone {frequency:g} Hz is no whole multiple of the base frequency {base:g} Hz')
        orders[order] = orders.get(order, 0j) + phasor
    return orders


def kept_orders(choice, highest, drive_orders, even_needed) -> np.ndarray:
    """Sorted int64 harmonic orders of the unknowns: 'all' 0..highest, 'odd' the odd ones <= highest, 'auto' odd when
    every drive order (drive_orders) is odd and nothing needs a dc or even part (even_needed: a dc drive, remanence,
    or a material law that is not odd in B), else all. ValueError when a drive order exceeds `highest` or 'odd' meets
    an even drive order (half-wave symmetry is then broken)."""
    if choice not in HARMONIC_SETS:
        raise ValueError(f'harmonics must be one of {HARMONIC_SETS}, got {choice!r}')
    highest = int(highest)
    if highest < 1:
        raise ValueError(f'highest_order must be >= 1, got {highest}')
    drive_orders = sorted(set(int(order) for order in drive_orders))
    beyond = [order for order in drive_orders if order > highest]
    if beyond:
        raise ValueError(f'drive harmonic order(s) {beyond} of the base frequency exceed highest_order {highest}: '
                         'raise highest_order')
    odd_drives = all(order % 2 == 1 for order in drive_orders) and not even_needed
    if choice == 'odd' and not odd_drives:
        raise ValueError("harmonics 'odd' (half-wave symmetry) needs drives at odd orders of the base frequency only, "
                         "no dc drive and no remanence: use 'all' or 'auto'")
    if choice == 'odd' or (choice == 'auto' and odd_drives):
        return np.arange(1, highest + 1, 2, dtype=np.int64)
    return np.arange(0, highest + 1, dtype=np.int64)


def time_points(orders, requested=0, minimum=MIN_TIME_POINTS) -> int:
    """AFT samples per period: `requested` (> 2 x the highest order, else ValueError), or 0: the power of two >=
    max(minimum, OVERSAMPLING x the highest order)."""
    highest = int(np.max(orders))
    if requested:
        if int(requested) <= 2 * highest:
            raise ValueError(f'time_points {requested} must exceed twice the highest kept order {highest} (Nyquist)')
        return int(requested)
    return 1 << int(math.ceil(math.log2(max(minimum, OVERSAMPLING * highest))))


class AFT:
    """Alternating frequency-time transform over n_time equally spaced samples t_n = n T / n_time of one period on the
    kept `orders` (all < n_time / 2): `samples` (n_orders, ...) complex harmonics -> (n_time, ...) real values,
    `harmonics` (n_time, ...) real samples -> (n_orders, ...) complex harmonics of the kept orders (the others
    dropped). harmonics(samples(X)) = X to round-off."""

    def __init__(self, orders, n_time):
        self.orders = np.asarray(orders, dtype=np.int64)
        self.n_time = int(n_time)
        if self.orders.size == 0 or int(self.orders.max()) >= self.n_time / 2.0 or int(self.orders.min()) < 0:
            raise ValueError(f'AFT: orders {self.orders.tolist()} need 0 <= order < n_time / 2 ({self.n_time} samples)')
        # synthesis weights of the rfft bins: n_time for the dc, n_time / 2 for the others
        self._weights = np.where(self.orders == 0, float(self.n_time), 0.5 * self.n_time)

    def samples(self, harmonics) -> np.ndarray:
        harmonics = np.asarray(harmonics)
        spectrum = np.zeros((self.n_time // 2 + 1,) + harmonics.shape[1:], dtype=np.complex128)
        weights = self._weights.reshape((-1,) + (1,) * (harmonics.ndim - 1))
        spectrum[self.orders] = harmonics * weights
        if self.orders[0] == 0:
            spectrum[0] = spectrum[0].real   # the dc stays real
        return np.fft.irfft(spectrum, n=self.n_time, axis=0)

    def harmonics(self, samples) -> np.ndarray:
        spectrum = np.fft.rfft(np.asarray(samples, dtype=np.float64), axis=0)[self.orders]
        weights = self._weights.reshape((-1,) + (1,) * (spectrum.ndim - 1))
        out = spectrum / weights
        if self.orders[0] == 0:
            out[0] = out[0].real
        return out

    def times(self, period) -> np.ndarray:
        return np.arange(self.n_time) * (float(period) / self.n_time)


def at_time(harmonics, orders, omega, time) -> np.ndarray:
    """Real values at `time` [s] of harmonics (n_orders, ...) on `orders` of the base angular frequency omega."""
    phases = np.exp(1j * omega * float(time) * np.asarray(orders, dtype=np.float64))
    return np.real(np.tensordot(phases, harmonics, axes=(0, 0)))


def period_minimum(harmonics, orders, samples) -> tuple:
    """(minimum (n,), phasors (n_orders, n)) over one period of the real series sum_k Re(X_k exp(j k theta)) with
    harmonics (n_orders, n) on `orders`, from its equally spaced samples (n_time, n): the lowest sample, refined between
    its two neighbours by the parabola through the three and Newton on the derivative of the trigonometric polynomial
    itself (MINIMUM_ITERATIONS; a point replaces the best one only when it is lower), so the minimum does not depend on
    where the samples fall (but for two almost equal minima: the one with the lowest sample is taken).
    phasors = exp(j k theta) at the minimum: Re(sum_k dX_k phasors_k) is its first-order
    change (theta is stationary there)."""
    count = samples.shape[0]
    spacing = 2.0 * math.pi / count
    columns = np.arange(samples.shape[1])
    first = samples.argmin(axis=0)
    lowest = samples[first, columns]
    left, right = samples[first - 1, columns], samples[(first + 1) % count, columns]
    bend = left - 2.0 * lowest + right
    start = first * spacing
    best = start.copy()
    angle = start + 0.5 * spacing * np.where(bend > 0.0, (left - right) / np.where(bend > 0.0, bend, 1.0), 0.0)
    order = 1j * np.asarray(orders, dtype=np.float64)[:, None]
    for _ in range(MINIMUM_ITERATIONS):
        terms = harmonics * np.exp(order * angle)
        value = terms.real.sum(axis=0)
        lower = value < lowest
        lowest, best = np.where(lower, value, lowest), np.where(lower, angle, best)
        slope, curvature = (order * terms).real.sum(axis=0), (order * order * terms).real.sum(axis=0)
        convex = curvature > 0.0
        angle = np.clip(angle - np.where(convex, slope / np.where(convex, curvature, 1.0), 0.0), start - spacing,
                        start + spacing)
    return lowest, np.exp(order * best)


def mean_product(first, second, orders) -> float:
    """Period mean of x(t) y(t) summed over the trailing entries, from harmonics (n_orders, ...) on `orders`: x_0 y_0
    + sum_k>0 Re(x_k conj(y_k)) / 2."""
    weights = np.where(np.asarray(orders) == 0, 1.0, 0.5)
    products = np.real(np.asarray(first) * np.conj(np.asarray(second)))
    return float(np.sum(products.reshape(products.shape[0], -1).sum(axis=1) * weights))


class RealPacking:
    """Real vector <-> complex (n_orders, size) harmonic unknowns: order 0 contributes its real part only (the dc is
    real), every other order its real and imaginary parts."""

    def __init__(self, orders, size):
        self.orders = np.asarray(orders, dtype=np.int64)
        self.size = int(size)
        self.has_dc = bool(self.orders.size and self.orders[0] == 0)
        self.length = self.size * (2 * self.orders.size - int(self.has_dc))

    def pack(self, values) -> np.ndarray:
        values = np.asarray(values)
        parts = []
        for index in range(self.orders.size):
            parts.append(values[index].real)
            if not (index == 0 and self.has_dc):
                parts.append(values[index].imag)
        return np.concatenate(parts).astype(np.float64, copy=False)

    def unpack(self, vector) -> np.ndarray:
        out = np.zeros((self.orders.size, self.size), dtype=np.complex128)
        position = 0
        for index in range(self.orders.size):
            out[index].real = vector[position:position + self.size]
            position += self.size
            if not (index == 0 and self.has_dc):
                out[index].imag = vector[position:position + self.size]
                position += self.size
        return out


def gmres(apply, precondition, rhs, tolerance, max_iterations, restart=GMRES_RESTART, record=None) -> tuple:
    """(x, iterations, relative residual estimate) of A x = rhs on real vectors by restarted GMRES with right
    preconditioning (A M^-1 y = rhs, x = M^-1 y; M fixed), zero start, until |rhs - A x| <= tolerance |rhs| or
    max_iterations; classical Gram-Schmidt twice per step (BLAS-2 products of the basis), Givens rotations;
    record(iteration, relative residual) after every iteration (None: nothing recorded)."""
    rhs = np.asarray(rhs, dtype=np.float64)
    norm_rhs = float(np.linalg.norm(rhs))
    x = np.zeros_like(rhs)
    if norm_rhs == 0.0:
        return x, 0, 0.0
    residual = rhs.copy()
    total = 0
    relative = 1.0
    while True:
        beta = float(np.linalg.norm(residual))
        relative = beta / norm_rhs
        if relative <= tolerance or total >= max_iterations:
            return x, total, relative
        size = min(restart, max_iterations - total)
        basis = np.empty((size + 1, rhs.size))
        hessenberg = np.zeros((size + 1, size))
        cosines, sines = np.zeros(size), np.zeros(size)
        g = np.zeros(size + 1)
        g[0] = beta
        basis[0] = residual / beta
        used = 0
        breakdown = False
        for j in range(size):
            w = apply(precondition(basis[j]))
            h = basis[:j + 1] @ w
            w -= basis[:j + 1].T @ h
            again = basis[:j + 1] @ w          # second pass (CGS2): orthogonal to round-off
            w -= basis[:j + 1].T @ again
            h += again
            length = float(np.linalg.norm(w))
            hessenberg[:j + 1, j] = h
            hessenberg[j + 1, j] = length
            for i in range(j):   # earlier rotations on the new column
                first, second = hessenberg[i, j], hessenberg[i + 1, j]
                hessenberg[i, j] = cosines[i] * first + sines[i] * second
                hessenberg[i + 1, j] = -sines[i] * first + cosines[i] * second
            radius = math.hypot(hessenberg[j, j], hessenberg[j + 1, j])
            if radius == 0.0:
                breakdown = True
                break
            cosines[j], sines[j] = hessenberg[j, j] / radius, hessenberg[j + 1, j] / radius
            hessenberg[j, j], hessenberg[j + 1, j] = radius, 0.0
            g[j + 1] = -sines[j] * g[j]
            g[j] = cosines[j] * g[j]
            used = j + 1
            total += 1
            relative = abs(g[j + 1]) / norm_rhs
            if record is not None:
                record(total, relative)
            if length <= 1e-300:   # lucky breakdown: the Krylov space holds the solution
                breakdown = True
                break
            basis[j + 1] = w / length
            if relative <= tolerance:
                break
        if used:
            coefficients = np.linalg.solve(np.triu(hessenberg[:used, :used]), g[:used])
            x += precondition(basis[:used].T @ coefficients)
        if breakdown or not used:
            residual = rhs - apply(x)
            return x, total, float(np.linalg.norm(residual)) / norm_rhs
        residual = rhs - apply(x)
