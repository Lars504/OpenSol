"""Moving band in the harmonic-balance periodic steady state of magnetic_fields_transient (periodic_fem.py): a rotor
turning at a prescribed constant speed omega_m, theta(t) = theta0 + omega_m t (dynamic motion is refused: its speed is
no drive). The rotor mesh stays in its own frame (as in a time-dependent run), so its harmonics are rotor-frame time
harmonics; band order n turns the rotor-stator coupling by exp(-i n theta(t)), which shifts a rotor-frame time order k
to the stator-frame orders k -+ s_n, s_n = n omega_m / omega0. The steady state is periodic only when every shift is a
whole number: n_min f_m = m f0 for the lowest band order n_min (1 on the full turn, p_s periodic, p_s / 2 antiperiodic
sectors; every other order is a whole multiple of it), so the band adds the tone n_min |f_m| to the base-frequency
search (a synchronous machine: n_min f_m is the electrical frequency of the rotor field, the rotor's own field is dc
in its frame, m = 1 in a one-pole-pair sector, 1 / p of the electrical frequency in a full model of p pole pairs).

Coupling, exact in the harmonic domain (chosen over sampling it through the AFT: the band is linear, so the shift is a
cheap index map on the 2 (2 N (+ 1)) Fourier amplitudes of the two circles with no aliasing, and the same map gives
the preconditioner's exact condensed correction below): the turning energy sum_n c_n Re(z1_n exp(-i n theta) conj
z2_n) (MovingBand.coupling) gives the stator force c_n exp(-i n theta(t)) z1_n(t) and the rotor force c_n
exp(i n theta(t)) z2_n(t), complex signals whose two-sided coefficients are the circle amplitudes' shifted by -+ s_n;
their real and imaginary parts are projected on the kept orders (Galerkin truncation: a rotor-side order k + s_n beyond
highest_order is dropped, which keeps the energy identity mean(I dlambda/dt) = mean torque x omega_m exact for linear
models). The angle-mean block (MovingBand.mean_matrix: rotor-rotor, stator-stator, the mean term's coupling) joins K
in every order's factor; at standstill the whole block at theta0 does and nothing turns.

Preconditioner: the per-order factors M_b alone leave the strong rotor-stator coupling of a thin gap (|c_n| ~ the
diagonal for n << r / gap) to GMRES; with Q the amplitude rows on the solve's unknowns (ties folded, as CondensedBand)
and C the shift map, Woodbury gives the exact inverse of M_b + Q^T C Q from G = Q M_b^-1 Q^T (amplitude_count solves
per order factor) and the dense real system I + C G over the packed amplitude harmonics (LU per refresh), so a linear
model converges in one GMRES iteration; above WOODBURY_LIMIT packed unknowns only M_b is used. Results are sampled at
the band's own sample count (> 3 x highest order + the largest shift: torque, band energy and band-field harmonics
without aliasing): the torque waveform over one period (ripple), its mean, the mean band energy, the band-element
fields. Numpy only (scipy.linalg inside prepare / precondition)."""
import math

import numpy as np

from ...core.constants import MU0
from .harmonic_balance import AFT, whole_multiple

WOODBURY_LIMIT = 4096        # packed real amplitude unknowns (amplitude_count x (2 orders - dc)) up to which the
                             # preconditioner holds the band's turning coupling exactly (a dense LU of that size)
WOODBURY_COLUMNS = 256       # columns of C G formed per batch (bounds the shifted spectra's memory)
MAX_BAND_SAMPLES = 1 << 16   # band samples per period (3 x highest order + the largest shift, a power of two)


def band_tone(band) -> float:
    """n_min |f_m| [Hz] of a moving_band.MovingBand: its lowest harmonic order times its mechanical frequency (0 at
    standstill); the base frequency f0 of the periodic steady state must divide it."""
    return float(band.orders(1)[0]) * abs(band.omega) / (2.0 * math.pi)


def band_requirement(band) -> str:
    """What the periodic steady state asks of a turning band (text of the refusals)."""
    lowest = int(round(float(band.orders(1)[0])))
    rpm = band.omega * 60.0 / (2.0 * math.pi)
    return (f"moving band '{band.name}' turns at {rpm:g} rpm: its lowest harmonic order {lowest} x the mechanical "
            f'frequency is the tone {band_tone(band):g} Hz, which must be a whole multiple m of the base frequency f0 '
            f'({lowest} f_m = m f0: every band order then shifts the time harmonics by whole orders); set a speed '
            'commensurate with the drives (a synchronous machine: the electrical frequency = pole pairs x f_m) or '
            'the period to a common period of both')


class PeriodicBand:
    """The turning band of one PeriodicSteadyState: shifts s_n (m x n / n_min), the angle-mean / standstill block
    `fixed` (scipy CSR on the full numbering), the harmonic shift map `cross`, the Woodbury correction of the
    preconditioner (prepare / precondition) and the sampled results (samples, torques, energies, fluxes)."""

    def __init__(self, solver, base, label):
        band = solver.band
        if band.dynamic:   # PeriodicSteadyState._refuse names it to the user
            raise RuntimeError(f"{label}: moving band '{band.name}' has no prescribed speed")
        self.band = band
        self.label = label
        self.omega = float(band.omega)       # rad/s
        self.theta0 = float(band.theta0)     # rad at t = 0
        self.period = 1.0 / float(base)
        self.count = int(band.harmonics)
        self.half = band.amplitude_count // 2
        orders = band.orders(self.count)
        tone = band_tone(band)
        self.ratio = 0
        if tone > 0.0:
            multiple = whole_multiple(tone, base)
            if not multiple:
                raise ValueError(f'{label}: {band_requirement(band)} (base frequency {base:g} Hz)')
            self.ratio = int(math.copysign(multiple, self.omega))
        self.turning = self.ratio != 0
        steps = np.rint(orders / orders[0]).astype(np.int64)   # n / n_min: 1, 2, 3, ... or 1, 3, 5, ...
        self.shifts = steps * self.ratio
        self.odd_shift = bool(np.any(self.shifts % 2))
        self.coupling = np.asarray(band.coupling, dtype=np.float64)
        self.phases = orders * self.theta0
        self.factor = None
        self.rows = self.positions = None

    # --- binding -----------------------------------------------------------------------------------------------
    def bind(self, orders, time_points) -> None:
        """The kept orders, the band's sample count (a power of two > 3 x highest order + the largest shift, at least
        the AFT's), the shift index maps and the fixed block."""
        self.orders = np.asarray(orders, dtype=np.int64)
        self.highest = int(self.orders.max())
        self.has_dc = bool(self.orders[0] == 0)
        self._positive = self.orders > 0
        self.length = self.band.amplitude_count * (2 * self.orders.size - int(self.has_dc))
        self.spread = int(np.abs(self.shifts).max()) if self.turning else 0
        needed = 3 * self.highest + self.spread + 1
        if needed > MAX_BAND_SAMPLES:
            raise ValueError(f"{self.label}: moving band '{self.band.name}' shifts the time orders by up to "
                             f'{self.spread}: its results would need more than {MAX_BAND_SAMPLES} samples per period; '
                             'keep fewer band harmonics')
        self.aft = AFT(self.orders, max(int(time_points), 1 << int(math.ceil(math.log2(needed)))))
        self.times = self.aft.times(self.period)
        self.thetas = self.theta0 + self.omega * self.times
        self.fixed = self.band.mean_matrix() if self.turning else self.band.matrix(self.theta0)
        if not self.turning:
            return
        highest = self.highest
        k, s = self.orders[:, None], self.shifts[None, :]

        def clipped(index):
            valid = (index >= 0) & (index <= 2 * highest)
            return np.clip(index, 0, 2 * highest), valid.astype(np.float64)

        # stator forces: coefficient of exp(i l omega0 t) = c exp(-i phi) z1_(l + s); rotor: c exp(i phi) z2_(l - s)
        self._stator_maps = (*clipped(highest + k + s), *clipped(highest - k + s))
        self._rotor_maps = (*clipped(highest + k - s), *clipped(highest - k - s))
        self._stator_coefficients = self.coupling * np.exp(-1j * self.phases)
        self._rotor_coefficients = self.coupling * np.exp(1j * self.phases)

    def bind_unknowns(self, columns, signs) -> None:
        """Q on the solve's field unknowns (MagneticTransientFEMPhysics._band_unknowns: circle dofs inner then outer,
        their unknown or -1 when pinned, their tie signs): rows (amplitude_count, m) at positions (m,)."""
        band = self.band
        columns = np.asarray(columns, dtype=np.int64)
        count, n_inner = band.amplitude_count, band.inner_dofs.size
        rows = np.zeros((count, columns.size))
        rows[:count // 2, :n_inner] = band.inner_rows
        rows[count // 2:, n_inner:] = band.outer_rows
        rows *= np.asarray(signs, dtype=np.float64)
        free = columns >= 0
        self.rows, self.positions = rows[:, free], columns[free]

    # --- harmonic algebra --------------------------------------------------------------------------------------
    def amplitudes(self, A) -> np.ndarray:
        """(n_orders, amplitude_count) harmonics of the circle amplitudes of nodal harmonics A (n_orders, n_dofs)."""
        band = self.band
        return np.concatenate((A[:, band.inner_dofs] @ band.inner_rows.T, A[:, band.outer_dofs] @ band.outer_rows.T),
                              axis=1)

    def nodal(self, forces, n_dofs) -> np.ndarray:
        """(n_orders, n_dofs) nodal rows Q^T forces of amplitude forces (n_orders, amplitude_count)."""
        band = self.band
        out = np.zeros((forces.shape[0], n_dofs), dtype=np.complex128)
        out[:, band.inner_dofs] = forces[:, :self.half] @ band.inner_rows
        out[:, band.outer_dofs] = forces[:, self.half:] @ band.outer_rows
        return out

    def force(self, A) -> np.ndarray:
        """(n_orders, n_dofs) band force of nodal harmonics A: the fixed block per order and the turning coupling."""
        out = (self.fixed @ A.T).T.astype(np.complex128)
        if self.turning:
            out += self.turning_force(A)
        return out

    def turning_force(self, A) -> np.ndarray:
        """(n_orders, n_dofs) of the turning coupling alone (the Jacobian's band term beside the fixed block)."""
        return self.nodal(self.cross(self.amplitudes(A)), A.shape[1])

    def _two_sided(self, values) -> np.ndarray:
        """(2 H + 1, m, ...) two-sided spectrum (index l + H: the coefficient of exp(i l omega0 t)) of real signals
        given by their peak phasors (n_orders, m, ...) on the kept orders (the dc real)."""
        highest = self.highest
        out = np.zeros((2 * highest + 1,) + values.shape[1:], dtype=np.complex128)
        orders = self.orders[self._positive]
        out[highest + orders] = 0.5 * values[self._positive]
        out[highest - orders] = 0.5 * np.conj(values[self._positive])
        if self.has_dc:
            out[highest] = values[0].real
        return out

    def _forces(self, spectrum, maps, coefficients) -> tuple:
        """(Re, Im) peak phasors (n_orders, N, ...) on the kept orders of the complex signals g_n with coefficient
        coefficients_n x spectrum[l + H + shift] at order l (maps: the clipped indices at l = +k and -k with their
        in-range weights)."""
        plus, plus_valid, minus, minus_valid = maps
        columns = np.arange(self.count)[None, :]
        extra = (1,) * (spectrum.ndim - 2)
        g_plus = spectrum[plus, columns] * (coefficients * plus_valid).reshape(plus.shape + extra)
        g_minus = np.conj(spectrum[minus, columns] * (coefficients * minus_valid).reshape(minus.shape + extra))
        real, imaginary = g_plus + g_minus, -1j * (g_plus - g_minus)
        if self.has_dc:   # order 0: g_plus = conj(g_minus) = the coefficient itself
            real[0], imaginary[0] = g_plus[0].real, g_plus[0].imag
        return real, imaginary

    def cross(self, amplitudes) -> np.ndarray:
        """Turning band forces (n_orders, amplitude_count, ...) on the kept orders of amplitude harmonics (n_orders,
        amplitude_count, ...): the projection of X(theta(t)) a(t) (MovingBand.apply_turning), real-linear (the dc
        input's imaginary part is ignored, the dc output real); the mean entries get nothing (the fixed block)."""
        count, half = self.count, self.half
        rotor = self._two_sided(amplitudes[:, :count]) + 1j * self._two_sided(amplitudes[:, count:2 * count])
        stator = (self._two_sided(amplitudes[:, half:half + count])
                  + 1j * self._two_sided(amplitudes[:, half + count:half + 2 * count]))
        out = np.zeros(amplitudes.shape, dtype=np.complex128)
        out[:, half:half + count], out[:, half + count:half + 2 * count] = self._forces(
            rotor, self._stator_maps, self._stator_coefficients)
        out[:, :count], out[:, count:2 * count] = self._forces(stator, self._rotor_maps, self._rotor_coefficients)
        return out

    def _pack(self, values) -> np.ndarray:
        """(length, ...) real packing of amplitude harmonics (n_orders, amplitude_count, ...) (RealPacking's layout:
        per order the real parts, then the imaginary ones; the dc real only)."""
        parts = []
        for position in range(self.orders.size):
            parts.append(values[position].real)
            if not (position == 0 and self.has_dc):
                parts.append(values[position].imag)
        return np.concatenate(parts, axis=0)

    def _unpack(self, vector) -> np.ndarray:
        count = self.band.amplitude_count
        out = np.zeros((self.orders.size, count), dtype=np.complex128)
        start = 0
        for position in range(self.orders.size):
            out[position].real = vector[start:start + count]
            start += count
            if not (position == 0 and self.has_dc):
                out[position].imag = vector[start:start + count]
                start += count
        return out

    # --- preconditioner ----------------------------------------------------------------------------------------
    def release(self) -> None:
        self.factor = None

    def prepare(self, base, shape) -> None:
        """The Woodbury correction for the base preconditioner `base` ((n_orders, size) residual -> its block-diagonal
        solve, the current factors): G per order from amplitude_count base solves of the unit amplitude loads, the
        LU of I + C G; none at standstill (the whole block is in the factors) or above WOODBURY_LIMIT."""
        from scipy.linalg import lu_factor   # lazy: scipy only inside functions
        self.factor = None
        if not self.turning or self.length > WOODBURY_LIMIT:
            return
        n_orders, count = self.orders.size, self.band.amplitude_count
        compliance = np.empty((n_orders, count, count), dtype=np.complex128)   # G_k = Q M_k^-1 Q^T
        loads = np.zeros(shape, dtype=np.complex128)
        for column in range(count):
            loads[:, self.positions] = self.rows[column]
            compliance[:, :, column] = base(loads)[:, self.positions] @ self.rows.T
        # packed column c: its order position, unit amplitude and part (1: the real part, 1j: the imaginary one)
        widths = np.full(n_orders, 2 * count)
        if self.has_dc:
            widths[0] = count
        position = np.repeat(np.arange(n_orders), widths)
        local = np.arange(self.length) - (np.cumsum(widths) - widths)[position]
        unit, part = local % count, np.where(local >= count, 1j, 1.0)
        system = np.eye(self.length)
        for start in range(0, self.length, WOODBURY_COLUMNS):
            columns = np.arange(start, min(start + WOODBURY_COLUMNS, self.length))
            responses = np.zeros((n_orders, count, columns.size), dtype=np.complex128)
            responses[position[columns], :, np.arange(columns.size)] = (
                compliance[position[columns], :, unit[columns]] * part[columns, None])
            system[:, columns] += self._pack(self.cross(responses))
        factor = lu_factor(system, overwrite_a=True, check_finite=False)
        if not np.all(np.isfinite(factor[0])):
            raise RuntimeError(f"{self.label}: the condensed preconditioner of moving band '{self.band.name}' is not "
                               'finite')
        self.factor = factor

    def precondition(self, base, residual) -> np.ndarray:
        """(M_b + Q^T C Q)^-1 residual by Woodbury (M_b: base), or base alone without the correction."""
        from scipy.linalg import lu_solve
        first = base(residual)
        if self.factor is None:
            return first
        amplitudes = first[:, self.positions] @ self.rows.T
        forces = self._unpack(lu_solve(self.factor, self._pack(self.cross(amplitudes)), check_finite=False))
        loads = np.zeros_like(residual)
        loads[:, self.positions] = forces @ self.rows
        return first - base(loads)

    # --- results -----------------------------------------------------------------------------------------------
    def theta_at(self, time) -> float:
        return self.theta0 + self.omega * float(time)

    def samples(self, A) -> np.ndarray:
        """(n_band, amplitude_count) circle amplitudes at the band's sample times (self.times, angles self.thetas)."""
        return self.aft.samples(self.amplitudes(A))

    def torques(self, samples, thickness) -> np.ndarray:
        """(n_band,) torque on the rotor [N m] of the whole machine at the sample times."""
        return np.array([self.band.torque_of_amplitudes(values, theta, thickness)
                         for values, theta in zip(samples, self.thetas)])

    def energies(self, samples) -> np.ndarray:
        """(n_band,) band energy [J/m] of the drawn window at the sample times."""
        return np.array([self.band.energy_of_amplitudes(values, theta) for values, theta in zip(samples, self.thetas)])

    def fields(self, samples) -> np.ndarray:
        """(n_band, band elements, 4) B_x, B_y [T], H_x, H_y [A/m] at the band element centroids (stator frame) at the
        sample times."""
        out = None
        for number, (values, theta) in enumerate(zip(samples, self.thetas)):
            flux_x, flux_y = self.band.flux_of_amplitudes(values, theta)
            if out is None:
                out = np.empty((self.aft.n_time, flux_x.size, 4))
            out[number, :, 0], out[number, :, 1] = flux_x, flux_y
        out[..., 2:] = out[..., :2] / MU0
        return out
