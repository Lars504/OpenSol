"""Reduced-order Duffing models of the vibration modes of the geometrically nonlinear FEM solids (implicit
condensation): the pinned fits of modal force against modal amplitude, the backbone coefficient, the critical
amplitude, the driven one-mode response, the amplitude sampling of the static solves and the runtimes of the
duffing_coefficients / duffing_response features. numpy only."""
# Method (implicit condensation, Hollkamp & Gordon 2008; the force-based ICE of Muravyov & Rizzi 2003). Mode phi of the
# pencil (K_T, M) about the nonlinear static state u0 (eigenfrequency study, geometric_nonlinearity), scaled to a peak
# nodal |u| of 1 m, its largest component positive (modal.MechanicalResonance). The static load s M phi on the free
# dofs (a body-force-like distribution, dead load) is added to every static load of the state and solved by the
# solid's total-Lagrangian Newton; q = phi^T M (u - u0) / m (m = phi^T M phi, the modal mass) and the modal force
# f = phi^T (s M phi) = s m. Linearly K_T^-1 M phi = phi / omega0^2, so f = k q exactly with k = omega0^2 m: k is pinned
# (fitting it trades against alpha, selftests_nonlinear) and checked against a symmetric pair of loads at
# LINEAR_FRACTION of the largest one. The other modes respond statically (the membrane stretching of a beam or plate is
# condensed in: that is the point), so f(q) = k q + beta q^2 + alpha q^3 + c3 q^4 + c4 q^5 (c3, c4 nuisance terms)
# fitted by least squares on (f - k q) / q over n amplitudes of each sign. Valid while the other modes stay quasi-static
# (their frequencies well above omega0 and no internal resonance 2:1 / 3:1 with them).
# One-mode model: m q'' + (m omega0 / Q) q' + k q + beta q^2 + alpha q^3 = F cos(Omega t). Backbone (Nayfeh & Mook,
# Nonlinear Oscillations, 1979, sec. 4.1, Lindstedt-Poincare / multiple scales to second order): omega = omega0 (1 +
# kappa a^2), kappa = 3 alpha / (8 k) - 5 beta^2 / (12 k^2), a = the first-harmonic amplitude. Driven response, first
# order near resonance (Nayfeh & Mook sec. 4.1.1): a^2 [(sigma - b a^2)^2 + gamma^2] = G^2, sigma = Omega - omega0,
# b = kappa omega0, gamma = omega0 / (2 Q), G = F / (2 m omega0); in x = a^2 |b| / gamma, s = sigma / gamma, g = G^2 |b|
# / gamma^3 the cubic x [(s - e x)^2 + 1] = g (e = sign b), whose middle root (three real roots) is the unstable branch.
# The peak a_p = G / gamma = F Q / k sits at sigma = b a_p^2. Three roots exist first at g_c = 8 / (3 sqrt 3) (s = e
# sqrt 3, x = 2 / sqrt 3), so the peak amplitude at the onset of bistability is a_c = 2 / sqrt(3 sqrt(3) Q |kappa|)
# (= 2 / (3^(3/4) sqrt(Q |kappa|)), Kaajakari et al., IEEE Trans. UFFC 51, 2004, x_c with omega = omega0 (1 + kappa
# A^2)) and the drive F_c = k a_c / Q. Units: planar 2D per m of depth (x thickness when set), else whole bodies.
import math
from dataclasses import dataclass

import numpy as np

from ...core.model_check import model_check_of

START_FRACTION = 0.1        # first trial amplitude / the smallest side of the solid's bounding box
SEARCH_STEPS = 12           # amplitude search steps (a +f and a -f solve each) before giving up
ACCEPTED_SHARE = (0.7, 1.4)  # accepted nonlinear force share at the largest amplitude / nonlinear_ratio
SCALE_LIMITS = (0.25, 4.0)  # amplitude change per search step
SHARE_FLOOR = 1e-12         # shares below this are taken as numerical noise (the scale limit then rules)
FORCE_FACTOR_FLOOR = 0.5    # a softening search never aims below k q x this
LINEAR_FRACTION = 1e-3      # the symmetric pair of loads that checks k, relative to the largest load
SEARCH_SOLVES_GUESS = 6     # amplitude search solves per mode (time estimate: ~3 steps of +-f; stops when accepted)
RESPONSE_WINDOW = 6.0       # the response spans the peak and the linear resonance +- this many gamma
MAX_BACKBONE_SHIFT = 0.5    # |kappa| a^2 above this is outside the one-mode model (frequency shift of 50 %): warns
BACKBONE_POINTS = 201
TABLE_COLUMNS = ('resonance_number', 'frequency', 'modal_mass', 'modal_stiffness', 'quadratic_coefficient',
                 'cubic_coefficient', 'backbone_coefficient', 'nonlinearity', 'critical_amplitude', 'fit_residual',
                 'linear_stiffness_error', 'amplitude_min', 'amplitude_max')
RESPONSE_SERIES = ('backbone', 'response_lower', 'response_upper', 'response_unstable')
_ROOT_TOLERANCE = 1e-7      # |Im x| / (1 + |x|) of a real root of the scaled response cubic


def solves_per_mode(n_amplitudes) -> int:
    """Static solves of one mode: the amplitude search (SEARCH_SOLVES_GUESS), the linear pair and both ramps."""
    return SEARCH_SOLVES_GUESS + 2 + 2 * int(n_amplitudes)


def units(per_depth) -> dict:
    """{mass, stiffness, quadratic, cubic, force} units: per m of depth (planar 2D without thickness) or whole."""
    if per_depth:
        return {'mass': 'kg/m', 'stiffness': 'N/m^2', 'quadratic': 'N/m^3', 'cubic': 'N/m^4', 'force': 'N/m'}
    return {'mass': 'kg', 'stiffness': 'N/m', 'quadratic': 'N/m^2', 'cubic': 'N/m^3', 'force': 'N'}


# ---- fits ----
def pinned_duffing_fit(linear_point, points):
    """(k, alpha) from (amplitude, force) samples: k = F / a of the linear-load point, alpha of the least-squares fit
    F / a - k = alpha a^2 + c a^4 over the other points. The columns are scaled by the largest |a| (unscaled, a ~ 1e-8 m
    puts a^4 ~ 1e-16 x a^2 below lstsq's rank cutoff: c is dropped and leaks into alpha)."""
    stiffness = linear_point[1] / linear_point[0]
    a = np.array([point[0] for point in points])
    forces = np.array([point[1] for point in points])
    scale = float(np.max(np.abs(a)))
    s = a / scale
    design = np.stack([s ** 2, s ** 4], axis=1)
    coefficients = np.linalg.lstsq(design, forces / a - stiffness, rcond=None)[0]
    return float(stiffness), float(coefficients[0]) / scale ** 2


def modal_force_fit(amplitudes, forces, stiffness) -> tuple:
    """(beta, alpha, residual) of f = k q + beta q^2 + alpha q^3 + c3 q^4 + c4 q^5 with k pinned: least squares of
    (f - k q) / q on the samples (q != 0, both signs; at least 5); residual = rms(f - f_fit) / rms(f - k q) (0 when f
    = k q exactly)."""
    q = np.asarray(amplitudes, dtype=np.float64).reshape(-1)
    f = np.asarray(forces, dtype=np.float64).reshape(-1)
    if q.size != f.size or q.size < 5:
        raise ValueError(f'modal_force_fit: needs at least 5 (amplitude, force) samples, got {q.size} / {f.size}')
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(f)) and np.all(q != 0.0)):
        raise ValueError('modal_force_fit: amplitudes must be finite and nonzero, forces finite')
    scale = float(np.max(np.abs(q)))
    x = q / scale
    design = np.stack([x, x ** 2, x ** 3, x ** 4], axis=1)
    nonlinear = f - float(stiffness) * q
    coefficients = np.linalg.lstsq(design, nonlinear / q, rcond=None)[0]
    beta, alpha = float(coefficients[0]) / scale, float(coefficients[1]) / scale ** 2
    size = math.sqrt(float(np.mean(nonlinear ** 2)))
    misfit = math.sqrt(float(np.mean((nonlinear - q * (design @ coefficients)) ** 2)))
    return beta, alpha, (misfit / size if size > 0.0 else 0.0)


def backbone_coefficient(stiffness, quadratic, cubic) -> float:
    """kappa [1/m^2] of omega = omega0 (1 + kappa a^2): 3 alpha / (8 k) - 5 beta^2 / (12 k^2) (Nayfeh & Mook)."""
    return 3.0 * cubic / (8.0 * stiffness) - 5.0 * quadratic ** 2 / (12.0 * stiffness ** 2)


def critical_amplitude(kappa, quality_factor) -> float:
    """Peak amplitude [m] at the onset of bistability 2 / sqrt(3 sqrt(3) Q |kappa|) (inf for kappa = 0)."""
    if kappa == 0.0:
        return math.inf
    return 2.0 / math.sqrt(3.0 * math.sqrt(3.0) * float(quality_factor) * abs(kappa))


def critical_drive_force(stiffness, kappa, quality_factor) -> float:
    """Modal drive amplitude F_c = k a_c / Q at the onset of bistability (the peak F Q / k reaches a_c)."""
    return stiffness * critical_amplitude(kappa, quality_factor) / float(quality_factor)


def backbone_frequencies(frequency, kappa, amplitudes) -> np.ndarray:
    """f0 (1 + kappa a^2) [Hz] of first-harmonic amplitudes a [m]."""
    amplitudes = np.asarray(amplitudes, dtype=np.float64)
    return frequency * (1.0 + kappa * amplitudes ** 2)


def scaled_response_roots(detuning, drive, sign) -> np.ndarray:
    """(n, 3) real positive roots x of x [(s - e x)^2 + 1] = g at the scaled detunings s (n,), drive g > 0 and e = sign
    (+-1), ascending; NaN where fewer than three are real (one real root: column 0 = column 2 = it, column 1 NaN; a
    double root at a vertical tangent: columns 0 / 2 the two distinct values)."""
    s = np.asarray(detuning, dtype=np.float64).reshape(-1)
    if not (drive > 0.0 and sign in (1.0, -1.0, 1, -1)):
        raise ValueError(f'scaled_response_roots: needs a drive g > 0 and sign +-1, got {drive!r}, {sign!r}')
    companion = np.zeros((s.size, 3, 3))
    companion[:, 0, 0] = 2.0 * sign * s          # -c2 of x^3 + c2 x^2 + c1 x + c0, c2 = -2 e s
    companion[:, 0, 1] = -(s ** 2 + 1.0)         # -c1
    companion[:, 0, 2] = drive                   # -c0, c0 = -g
    companion[:, 1, 0] = 1.0
    companion[:, 2, 1] = 1.0
    roots = np.linalg.eigvals(companion)
    real = np.abs(roots.imag) <= _ROOT_TOLERANCE * (1.0 + np.abs(roots))
    values = np.where(real, roots.real, np.nan)
    for _ in range(2):   # polish the real roots (simple roots: two Newton steps reach round-off)
        residual = values * ((s[:, None] - sign * values) ** 2 + 1.0) - drive
        slope = 3.0 * values ** 2 - 4.0 * sign * s[:, None] * values + s[:, None] ** 2 + 1.0
        step = np.where(np.abs(slope) > 1e-8 * (1.0 + values ** 2), residual / np.where(slope == 0.0, 1.0, slope), 0.0)
        values = values - np.nan_to_num(step)
    values = np.sort(values, axis=1)   # NaN last
    count = np.sum(np.isfinite(values), axis=1)
    if np.any(count == 0):
        raise ArithmeticError('scaled_response_roots: a cubic without a real root (round-off beyond the tolerance)')
    result = np.full((s.size, 3), np.nan)
    last = values[np.arange(s.size), count - 1]
    result[:, 0], result[:, 2] = values[:, 0], last
    three = count == 3
    result[three, 1] = values[three, 1]
    return result


@dataclass(frozen=True, eq=False)
class ModalFit:
    """Duffing model of one mode: 1-based resonance number, frequency [Hz], modal mass m, k = omega0^2 m, beta, alpha
    (units: units(per_depth)), fit residual, k_lin / k - 1 of the linear pair, and the samples (q [m], f)."""
    number: int
    frequency: float
    mass: float
    stiffness: float
    quadratic: float
    cubic: float
    residual: float
    linear_stiffness_error: float
    amplitudes: tuple
    forces: tuple

    @property
    def backbone(self) -> float:
        return backbone_coefficient(self.stiffness, self.quadratic, self.cubic)

    @property
    def nonlinearity(self) -> str:
        kappa = self.backbone
        return 'hardening' if kappa > 0.0 else 'softening' if kappa < 0.0 else 'linear'


def fit_mode(number, frequency, mass, stiffness, samples, depth=1.0) -> ModalFit:
    """ModalFit of sample_mode's samples (per m of depth) scaled by depth (planar thickness, else 1)."""
    amplitudes, forces, linear_stiffness = samples
    beta, alpha, residual = modal_force_fit(amplitudes, forces, stiffness)
    return ModalFit(int(number), float(frequency), depth * float(mass), depth * float(stiffness), depth * beta,
                    depth * alpha, residual, linear_stiffness / stiffness - 1.0,
                    tuple(float(value) for value in amplitudes), tuple(depth * float(value) for value in forces))


# ---- sampling ----
def sample_mode(solve, restart, stiffness, start_amplitude, nonlinear_ratio, n_amplitudes, label) -> tuple:
    """(amplitudes (2n,), modal forces (2n,), k_lin) of one mode from static solves: solve(f) -> (q, '') or (None,
    warning) for a modal force f (unconverged or failed: None; one load step from the warm start), restart() puts the
    warm start back to the static state u0. The search (each solve from u0) finds the force whose larger nonlinear
    share of +-f, |f - k q| / (k |q|), lies in ACCEPTED_SHARE x nonlinear_ratio; then the symmetric pair at
    +-LINEAR_FRACTION of it (k_lin) and the ramps 0 -> +-that force in n_amplitudes equal steps (each warm-started
    from the last). ValueError when the search finds no such force or a ramp solve does not converge."""
    if not 0.0 < nonlinear_ratio < 1.0:
        raise ValueError(f'{label}: nonlinear_ratio must be in (0, 1), got {nonlinear_ratio!r}')
    if int(n_amplitudes) < 3:
        raise ValueError(f'{label}: n_amplitudes must be >= 3, got {n_amplitudes!r}')
    if not (stiffness > 0.0 and start_amplitude > 0.0):
        raise ValueError(f'{label}: needs a modal stiffness > 0 (a mode above 0 Hz) and a start amplitude > 0, got '
                         f'{stiffness!r}, {start_amplitude!r}')
    force = _searched_force(solve, restart, stiffness, start_amplitude, nonlinear_ratio, label)
    pair = []
    for sign in (1.0, -1.0):
        restart()
        pair.append(_required(solve, sign * LINEAR_FRACTION * force, label, 'linear check'))
    linear_stiffness = 2.0 * LINEAR_FRACTION * force / (pair[0] - pair[1])
    amplitudes, forces = [], []
    for sign in (1.0, -1.0):
        restart()
        for step in range(1, int(n_amplitudes) + 1):
            value = sign * force * step / int(n_amplitudes)
            amplitudes.append(_required(solve, value, label, f'ramp step {step} of {n_amplitudes}'))
            forces.append(value)
    restart()
    if any(amplitude * value <= 0.0 for amplitude, value in zip(amplitudes, forces)):
        raise ValueError(f'{label}: a modal amplitude has the opposite sign of its force (a snap-through or another '
                         f'equilibrium branch): lower nonlinear_ratio')
    return np.array(amplitudes), np.array(forces), float(linear_stiffness)


def _required(solve, force, label, what):
    """q of a converged solve; ValueError otherwise."""
    amplitude, warning = solve(force)
    if amplitude is None:
        raise ValueError(f'{label}: the static solve at modal force {force:.6g} ({what}) did not converge ({warning}); '
                         'lower nonlinear_ratio or raise n_amplitudes (smaller load increments)')
    return amplitude


def _searched_force(solve, restart, stiffness, start_amplitude, nonlinear_ratio, label) -> float:
    """The positive modal force f whose larger nonlinear share of the solves at +f and -f lies in ACCEPTED_SHARE x
    nonlinear_ratio (a quadratic beta mode reaches its limit point on one side only; cubic extrapolation of the +f
    share, steps limited to SCALE_LIMITS; an unconverged or failed solve restarts 4x smaller)."""
    low, high = (bound * nonlinear_ratio for bound in ACCEPTED_SHARE)
    amplitude, guess = float(start_amplitude), 0.0   # target q and the expected signed +f share there
    history = []
    for _ in range(SEARCH_STEPS):
        force = stiffness * amplitude * max(1.0 + guess, FORCE_FACTOR_FLOOR)
        shares, failed = [], ''
        for sign in (1.0, -1.0):
            restart()
            measured, warning = solve(sign * force)
            if measured is None:
                failed = f'f {sign * force:.4g}: not converged ({warning})'
                break
            if not sign * measured > 0.0:
                raise ValueError(f'{label}: the modal force {sign * force:.6g} moved the mode by q = {measured:.6g} m '
                                 '(not along it): the static state may be unstable or the force beyond a limit '
                                 'point; lower nonlinear_ratio')
            shares.append((measured, (sign * force - stiffness * measured) / (stiffness * measured)))   # > 0 hardening
        if failed:
            history.append(failed)
            amplitude, guess = amplitude * SCALE_LIMITS[0], guess * SCALE_LIMITS[0] ** 2
            continue
        (measured, share), (_, share_negative) = shares
        larger = max(abs(share), abs(share_negative))
        history.append(f'q {measured:.4g} m: shares +f {share:.3g}, -f {share_negative:.3g}')
        if low <= larger <= high:
            restart()
            return force
        scale = min(max(math.sqrt(nonlinear_ratio / max(larger, SHARE_FLOOR)), SCALE_LIMITS[0]), SCALE_LIMITS[1])
        amplitude, guess = measured * scale, share * scale ** 2
    restart()
    raise ValueError(f'{label}: no modal force in {SEARCH_STEPS} search steps gave a nonlinear share |f - k q| / (k q) '
                     f"near nonlinear_ratio {nonlinear_ratio:g} ({'; '.join(history)}): the mode may be (nearly) linear "
                     'over the amplitudes reached, or its Newton solves fail; change nonlinear_ratio')


# ---- driven one-mode response ----
def driven_response(fit, quality_factor, drive_force, n_frequencies) -> dict:
    """{'frequency' (n,) [Hz], 'lower' / 'upper' / 'unstable' (n,) [m] first-harmonic amplitudes (lower = upper where
    single-valued, unstable NaN there), 'peak_amplitude' F Q / k, 'peak_frequency' f0 (1 + kappa a_p^2), 'peak_shift'
    kappa a_p^2, 'bistable'} of the ModalFit driven by the modal force amplitude F at quality factor Q: the grid spans
    the linear resonance and the peak +- RESPONSE_WINDOW gamma, the peak frequency inserted. The equation is evaluated
    at any shift (outside the one-mode model above MAX_BACKBONE_SHIFT: DuffingResponse warns). A softening peak at or
    below 0 Hz (shift <= -1) is not reached: peak_frequency None, the grid starts just above 0 Hz."""
    q_factor, force = float(quality_factor), float(drive_force)
    if not (q_factor > 0.0 and force > 0.0 and int(n_frequencies) >= 3):
        raise ValueError(f'driven_response: needs Q > 0, a drive force > 0 and >= 3 frequencies, got {quality_factor!r}, '
                         f'{drive_force!r}, {n_frequencies!r}')
    omega0 = 2.0 * math.pi * fit.frequency
    kappa = fit.backbone
    gamma = omega0 / (2.0 * q_factor)
    peak = force * q_factor / fit.stiffness            # = G / gamma
    shift = kappa * peak ** 2
    detuning_peak = omega0 * max(shift, -1.0)          # shift <= -1: 0 Hz, which the positive filter drops
    low = min(0.0, detuning_peak) - RESPONSE_WINDOW * gamma
    high = max(0.0, detuning_peak) + RESPONSE_WINDOW * gamma
    detuning = np.unique(np.append(np.linspace(low, high, int(n_frequencies)), detuning_peak))
    detuning = detuning[omega0 + detuning > 0.0]
    drive = force / (2.0 * fit.mass * omega0)          # G
    b = kappa * omega0
    if b == 0.0:
        squared = drive ** 2 / (detuning ** 2 + gamma ** 2)
        lower = np.sqrt(squared)
        upper = lower.copy()
        unstable = np.full(detuning.size, np.nan)
    else:
        roots = scaled_response_roots(detuning / gamma, drive ** 2 * abs(b) / gamma ** 3, math.copysign(1.0, b))
        amplitudes = np.sqrt(roots * gamma / abs(b))
        lower, unstable, upper = amplitudes[:, 0], amplitudes[:, 1], amplitudes[:, 2]
    return {'frequency': (omega0 + detuning) / (2.0 * math.pi), 'lower': lower, 'upper': upper, 'unstable': unstable,
            'peak_amplitude': peak, 'peak_frequency': fit.frequency * (1.0 + shift) if shift > -1.0 else None,
            'peak_shift': shift, 'bistable': bool(np.any(np.isfinite(unstable)))}


# ---- feature runtimes ----
class DuffingCoefficients:
    """Runtime of one duffing_coefficients feature: its settings and the ModalFit per listed mode of the last
    eigenfrequency solve (stored by the solid's solve_duffing_coefficients; a result of another solve raises)."""

    def __init__(self, name, mode_numbers, nonlinear_ratio, n_amplitudes, quality_factor=None):
        numbers = [float(number) for number in mode_numbers]
        if not numbers or any(number != int(number) or number < 1 for number in numbers) or len(set(numbers)) != len(
                numbers):
            raise ValueError(f"duffing_coefficients '{name}': mode_numbers must be distinct integers >= 1, got "
                             f'{list(mode_numbers)!r}')
        self.name = name
        self.mode_numbers = tuple(int(number) for number in numbers)
        self.nonlinear_ratio = float(nonlinear_ratio)
        self.n_amplitudes = int(n_amplitudes)
        self.quality_factor = None if quality_factor is None else float(quality_factor)
        self._solve = None      # the modal.ModalSolve the fits belong to
        self.fits = ()
        self.per_depth = False

    def store(self, eigen_solve, fits, per_depth) -> None:
        self._solve, self.fits, self.per_depth = eigen_solve, tuple(fits), bool(per_depth)

    def current_fits(self, solver) -> tuple:
        """The fits of the solver's current eigenfrequency solve; ValueError when none were solved for it."""
        if self._solve is None or getattr(solver, 'eigen_solve', None) is not self._solve:
            raise ValueError(f"duffing_coefficients '{self.name}': no coefficients of the current eigenfrequency solve "
                             '(they are solved by an eigenfrequency study only, after its resonances)')
        return self.fits

    def fit(self, solver, number) -> ModalFit:
        for fit in self.current_fits(solver):
            if fit.number == number:
                return fit
        raise ValueError(f"duffing_coefficients '{self.name}' lists modes {', '.join(map(str, self.mode_numbers))}, not "
                         f'{number}')

    def summary(self) -> str:
        """Log text: kappa and the fit residual per mode."""
        parts = [f'mode {fit.number}: kappa {fit.backbone:.4g} 1/m^2 ({fit.nonlinearity}), alpha {fit.cubic:.4g}, beta '
                 f'{fit.quadratic:.4g}, fit residual {fit.residual:.2g}, k check {fit.linear_stiffness_error:.2g}'
                 for fit in self.fits]
        return f"duffing_coefficients '{self.name}': " + '; '.join(parts)

    def table(self, solver) -> dict:
        """'table' result (TABLE_COLUMNS) with the extras units by name, the samples, nonlinear_ratio, quality_factor
        and selected_resonance."""
        fits = self.current_fits(solver)
        unit = units(self.per_depth)
        rows = []
        for fit in fits:
            kappa = fit.backbone
            critical = (None if self.quality_factor is None or kappa == 0.0
                        else critical_amplitude(kappa, self.quality_factor))
            rows.append([fit.number, fit.frequency, fit.mass, fit.stiffness, fit.quadratic, fit.cubic, kappa,
                         fit.nonlinearity, critical, fit.residual, fit.linear_stiffness_error, min(fit.amplitudes),
                         max(fit.amplitudes)])
        return {'kind': 'table', 'columns': list(TABLE_COLUMNS),
                'units': ['1', 'Hz', unit['mass'], unit['stiffness'], unit['quadratic'], unit['cubic'], '1/m^2', '',
                          'm', '1', '1', 'm', 'm'],
                'rows': rows, 'sample_amplitudes': [list(fit.amplitudes) for fit in fits],
                'sample_forces': [list(fit.forces) for fit in fits], 'force_unit': unit['force'],
                'nonlinear_ratio': self.nonlinear_ratio, 'quality_factor': self.quality_factor,
                'selected_resonance': getattr(solver, 'selected_resonance', None)}


class DuffingResponse:
    """Runtime of one duffing_response feature: the coefficients feature it reads (by name; '' = the solid's only
    one), the mode, the drive force (None: the backbone alone) and the frequency count."""

    def __init__(self, name, coefficients, mode_number, drive_force, n_frequencies):
        self.name = name
        self.coefficients = str(coefficients or '')
        self.mode_number = int(mode_number)
        self.drive_force = None if drive_force is None else float(drive_force)
        self.n_frequencies = int(n_frequencies)

    def _source(self, solver) -> DuffingCoefficients:
        features = list(getattr(solver, 'duffing_features', ()))
        if self.coefficients:
            named = [feature for feature in features if feature.name == self.coefficients]
            if not named:
                raise ValueError(f"duffing_response '{self.name}': no enabled duffing_coefficients feature named "
                                 f"'{self.coefficients}' on this solid")
            return named[0]
        if len(features) != 1:
            raise ValueError(f"duffing_response '{self.name}': the solid has {len(features)} duffing_coefficients "
                             'features: name one in coefficients')
        return features[0]

    def _warn_shift(self, solver, fit, response) -> None:
        """The warning (once per build) of a drive past MAX_BACKBONE_SHIFT."""
        consequence = (f'above {MAX_BACKBONE_SHIFT:g} the one-mode Duffing model is extrapolated (it leaves out '
                       'stiffness terms beyond the cubic one, higher harmonics and the dynamics of the other modes), '
                       'so the driven curves, peak_frequency and the bistable range are only indicative; lower '
                       'drive_force for a reliable response')
        if response['peak_frequency'] is None:
            consequence += ('. The softening peak lies at or below 0 Hz and is not reached: peak_frequency is empty '
                            'and the curves start just above 0 Hz')
        model_check_of(solver.domain).warn(
            f"duffing_response '{solver.name}.{self.name}': the drive force {self.drive_force:.4g} moves the peak of "
            f"mode {fit.number} by kappa a^2 = {response['peak_shift']:.3g} of its frequency (a = F Q / k = "
            f"{response['peak_amplitude']:.4g} m)", consequence, key=('duffing_response', solver.name, self.name))

    def result(self, solver) -> dict:
        """'xy' result: x = drive frequency [Hz]; series backbone (its own x: series_x), response_lower /
        response_upper (equal where single-valued) and response_unstable (the middle branch, NaN elsewhere) [m]; the
        extras of the mode and the drive. No drive_force: the backbone alone (x = its frequencies). A peak shift above
        MAX_BACKBONE_SHIFT warns once per build."""
        source = self._source(solver)
        fit = source.fit(solver, self.mode_number)
        kappa = fit.backbone
        quality = source.quality_factor
        extent = max(abs(min(fit.amplitudes)), abs(max(fit.amplitudes)))
        extras = {'resonance_number': fit.number, 'frequency': fit.frequency, 'backbone_coefficient': kappa,
                  'modal_mass': fit.mass, 'modal_stiffness': fit.stiffness, 'quality_factor': quality,
                  'drive_force': self.drive_force, 'force_unit': units(source.per_depth)['force'],
                  'critical_amplitude': (None if quality is None or kappa == 0.0 else critical_amplitude(kappa, quality)),
                  'critical_drive_force': (None if quality is None or kappa == 0.0
                                           else critical_drive_force(fit.stiffness, kappa, quality)),
                  'amplitude_max': extent}
        if self.drive_force is None:
            amplitudes = np.linspace(0.0, extent, BACKBONE_POINTS)
            frequencies = backbone_frequencies(fit.frequency, kappa, amplitudes)
            return {'kind': 'xy', 'x': frequencies, 'x_label': 'Frequency', 'x_unit': 'Hz', 'y_label': 'Amplitude',
                    'series': {'backbone': amplitudes}, 'series_units': {'backbone': 'm'}, **extras}
        if quality is None:
            raise ValueError(f"duffing_response '{self.name}': drive_force needs the quality_factor of "
                             f"duffing_coefficients '{source.name}'")
        response = driven_response(fit, quality, self.drive_force, self.n_frequencies)
        shift = response['peak_shift']
        if abs(shift) > MAX_BACKBONE_SHIFT:
            self._warn_shift(solver, fit, response)
        top = max(extent, 1.1 * response['peak_amplitude'])
        if kappa:   # up to MAX_BACKBONE_SHIFT, or the peak beyond it (softening: at most down to 0 Hz)
            limit = max(MAX_BACKBONE_SHIFT, abs(shift) if kappa > 0.0 else min(abs(shift), 1.0))
            top = min(top, math.sqrt(limit / abs(kappa)))
        amplitudes = np.linspace(0.0, top, BACKBONE_POINTS)
        return {'kind': 'xy', 'x': response['frequency'], 'x_label': 'Frequency', 'x_unit': 'Hz',
                'y_label': 'Amplitude',
                'series': {'backbone': amplitudes, 'response_lower': response['lower'],
                           'response_upper': response['upper'], 'response_unstable': response['unstable']},
                'series_x': {'backbone': backbone_frequencies(fit.frequency, kappa, amplitudes)},
                'series_units': {name: 'm' for name in RESPONSE_SERIES},
                'peak_amplitude': response['peak_amplitude'], 'peak_frequency': response['peak_frequency'],
                'bistable': response['bistable'], **extras}
