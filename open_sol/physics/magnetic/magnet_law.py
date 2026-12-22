"""Nonlinear permanent-magnet law with irreversible demagnetisation (host numpy): B-indexed (evaluate) for the
vector-potential Newton solvers of triangle magnetostatics (system_fem), magnetic_fields_transient (2D) and
magnetic_fields_transient_3d, H-indexed (field_terms) for the scalar potential of magnetostatics_3d on tetrahedra
(magnet_newton3d).

Per magnet element the easy axis e = B_r / |B_r| (the remanence arrays), along it the intrinsic polarisation

    J(H) = J_a min(tanh((H + H_k) / H_w), m) + L(H),   L(H) = J_x tanh(mu0 chi H / J_x)   (no J_s: L = mu0 chi H),

B_par = mu0 H_par + J(H_par), across it B_perp = mu0 mu_rec H_perp, with mu_rec = mu_dc (the recoil permeability,
isotropic) and chi = mu_rec - 1. The knee amplitude J_a and centre H_k follow from the virgin curve (m = 1) through
the remanence J(0) = B_r and the intrinsic coercivity J(-H_ci) = 0; H_w is the knee width (default KNEE_FRACTION
H_ci); J_x = J_s - B_r is the headroom to the saturation polarisation J_s (unset: L stays linear), so J -> +-(J_a +
J_x) ~ +-J_s far from the knee. The slope at the remanence is mu0 (mu_rec + J_a sech^2(H_k / H_w) / (mu0 H_w)): mu_rec
whenever H_k >> H_w.

Irreversible demagnetisation: m (one per element, 1 = virgin) caps the knee term. While the operating point stays above
the cap the magnet moves on the recoil line J = J_a m + L(H) (slope mu_rec); a field past the knee lowers the cap to
tanh((H + H_k) / H_w) at the lowest H_par reached (commit, after a converged solve / accepted step: the minimum over
the element's rule points), so removing the field leaves the reduced remanence J_a m (the recoil-line construction).
The cap is a fraction of the knee term, so B_r(T) / H_ci(T) changing with temperature (material expressions of heat_T
or of a parameter) scales the recoil intercept J_a(T) m reversibly while a loss past the knee stays. No
remagnetisation: m never rises (reset: a new build, reset_records, a changed magnet element set).

H(B) inverts the strictly increasing B_par(H_par) (slope >= mu0) by a bracketed Newton per point; the tangent dH / dB =
(I - e e^T) / (mu0 mu_rec) + e e^T / (dB_par / dH_par) takes the recoil slope at the cap (the stiffer side, as the JA
first pass); the energy density w(B) = H_par B_par - int_0^H_par B_par dH + |B_perp|^2 / (2 mu0 mu_rec) (closed form;
dw / dB = H, zero at H = 0, the remanent state) is exact for the frozen cap, so Newton's energy line search holds.

H-indexed the same curve needs no inversion: J(H), dJ / dH and the co-energy int_0^H J . dH (convex in H: dJ / dH >= 0)
in closed form, across the axis J_perp = mu0 chi H_perp; both directions share the parameters, the caps and
caps_after."""
import math

import numpy as np

from ...core.constants import MU0

MAGNET_COERCIVITY = 'magnet_coercivity'      # H_ci [A/m] > 0: the element follows this law (needs a remanence)
MAGNET_KNEE_WIDTH = 'magnet_knee_width'      # H_w [A/m]; unset / 0: KNEE_FRACTION H_ci
MAGNET_SATURATION = 'magnet_saturation'      # J_s [T] > B_r; unset / 0: L linear (no saturation)
MAGNET_ARRAYS = (MAGNET_COERCIVITY, MAGNET_KNEE_WIDTH, MAGNET_SATURATION)
KNEE_FRACTION = 0.05            # default knee width / H_ci
_CAP_LIMIT = 1.0 - 1e-15        # |m| clip of artanh (tanh rounds to +-1 far from the knee)
_INVERSION_TOLERANCE = 1e-14    # |B_par(H) - B_par| relative to |B_par| + J_a + |J| + mu0 mu_rec |H|
_INVERSION_ITERATIONS = 200     # bracketed Newton (bisection fallback: ~60 halvings from the bracket)
_KNEE_ITERATIONS = 200          # bisection of the knee centre
_LN2 = math.log(2.0)


def log_cosh(x):
    """ln cosh(x) without overflow: |x| + ln(1 + exp(-2|x|)) - ln 2."""
    magnitude = np.abs(x)
    return magnitude + np.log1p(np.exp(-2.0 * magnitude)) - _LN2


def knee_parameters(remanence, coercivity, width, reversible_coercive) -> tuple:
    """(J_a, H_k) [T, A/m] of the knee term from J_a tanh(H_k / H_w) = B_r and J_a tanh((H_k - H_ci) / H_w) = c (c =
    L(H_ci) >= 0, the reversible polarisation at the coercivity; c < B_r): bisection on u = (H_k - H_ci) / H_w in [0,
    artanh(c / B_r)] of tanh(u + H_ci / H_w) - (B_r / c) tanh(u) (decreasing; c = 0: u = 0)."""
    remanence, coercivity, width, c = (np.asarray(value, dtype=np.float64) for value in
                                       (remanence, coercivity, width, reversible_coercive))
    offset = coercivity / width
    positive = c > 0.0
    ratio = np.where(positive, remanence / np.where(positive, c, 1.0), 1.0)
    low = np.zeros_like(remanence)
    high = np.where(positive, np.arctanh(np.clip(np.where(positive, c / remanence, 0.0), 0.0, _CAP_LIMIT)), 0.0)
    for _ in range(_KNEE_ITERATIONS):
        middle = 0.5 * (low + high)
        above = np.tanh(middle + offset) - ratio * np.tanh(middle) > 0.0
        low, high = np.where(above, middle, low), np.where(above, high, middle)
        if float(np.max(high - low, initial=0.0)) <= 1e-17:
            break
    knee = coercivity + width * np.where(positive, 0.5 * (low + high), 0.0)
    return remanence / np.tanh(knee / width), knee


class MagnetLaw:
    """The law of n magnet elements (parameters (n,), remanence vectors (n, c), c = 2 or 3) and their caps m (n,)
    (the irreversible state, 1 = virgin). evaluate never changes the state; commit lowers the caps."""

    def __init__(self, remanence, recoil, coercivity, knee_width, saturation, label='magnet'):
        remanence = np.asarray(remanence, dtype=np.float64)
        recoil, coercivity, knee_width, saturation = (np.asarray(value, dtype=np.float64).reshape(-1)
                                                      for value in (recoil, coercivity, knee_width, saturation))
        if remanence.ndim != 2 or remanence.shape[1] not in (2, 3):
            raise ValueError(f'{label}: remanence vectors must be (n, 2) or (n, 3), got {remanence.shape}')
        self.label = label
        self.cap = np.ones(remanence.shape[0])
        self.set_parameters(remanence, recoil, coercivity, knee_width, saturation)

    @property
    def size(self) -> int:
        return self.cap.size

    def set_parameters(self, remanence, recoil, coercivity, knee_width, saturation) -> None:
        """New parameters of the same elements (a temperature change): the caps stay. ValueError naming the first
        broken rule: |B_r| > 0, H_ci > 0, mu_rec >= 1, knee width >= 0 (0: KNEE_FRACTION H_ci), J_s = 0 or > |B_r|,
        and B_r above the reversible polarisation L(H_ci) (else the recoil line alone reaches J = 0 before H_ci)."""
        label = self.label
        remanence = np.asarray(remanence, dtype=np.float64)
        recoil, coercivity, knee_width, saturation = (np.asarray(value, dtype=np.float64).reshape(-1)
                                                      for value in (recoil, coercivity, knee_width, saturation))
        count = self.cap.size
        if remanence.shape[0] != count or not (recoil.size == coercivity.size == knee_width.size == saturation.size
                                               == count):
            raise ValueError(f'{label}: the parameter arrays must hold {count} magnet elements')
        values = np.concatenate((remanence.ravel(), recoil, coercivity, knee_width, saturation))
        if not np.isfinite(values).all():
            raise ValueError(f'{label}: the magnet parameters must be finite in every magnet element')
        magnitude = np.sqrt(np.einsum('nc,nc->n', remanence, remanence))
        rules = ((magnitude > 0.0, 'a remanence |B_r| > 0 (it sets the easy axis)'),
                 (coercivity > 0.0, 'magnet_coercivity H_ci > 0'),
                 (recoil >= 1.0, 'mu_dc >= 1 (the recoil permeability)'),
                 (knee_width >= 0.0, 'magnet_knee_width >= 0'),
                 ((saturation == 0.0) | (saturation > magnitude), 'magnet_saturation 0 (none) or > |B_r|'))
        for valid, rule in rules:
            if not valid.all():
                raise ValueError(f'{label}: needs {rule} in every magnet element (magnet_coercivity > 0)')
        self.axis = remanence / magnitude[:, None]
        self.remanence = magnitude
        self.recoil = recoil
        self.coercivity = coercivity
        self.width = np.where(knee_width > 0.0, knee_width, KNEE_FRACTION * coercivity)
        self.susceptibility = recoil - 1.0
        self.headroom = np.where(saturation > 0.0, saturation - magnitude, math.inf)   # J_x [T]
        self._saturating = np.isfinite(self.headroom) & (self.susceptibility > 0.0)
        reversible = self.reversible(coercivity, np.arange(count))[0]
        if not (reversible < magnitude).all():
            raise ValueError(f'{label}: |B_r| must exceed the reversible polarisation L(H_ci) = mu0 (mu_dc - 1) H_ci '
                             '(saturated by magnet_saturation) in every magnet element: lower magnet_coercivity or '
                             'mu_dc')
        self.amplitude, self.knee = knee_parameters(magnitude, coercivity, self.width, reversible)

    # ---- scalar law along the easy axis (rows: magnet element indices, broadcast against H) ----
    def _column(self, values, rows, field):
        value = values[rows]
        return value.reshape(value.shape + (1,) * (np.ndim(field) - value.ndim))

    def reversible(self, field, rows) -> tuple:
        """(L, dL / dH, int_0^H L dH) of the reversible polarisation at H_par = field [A/m]."""
        field = np.asarray(field, dtype=np.float64)
        chi = self._column(self.susceptibility, rows, field)
        saturating = self._column(self._saturating, rows, field)
        headroom = np.where(saturating, self._column(self.headroom, rows, field), 1.0)
        argument = np.where(saturating, MU0 * chi * field / headroom, 0.0)
        tangent = np.tanh(argument)
        safe_chi = np.where(chi > 0.0, chi, 1.0)
        value = np.where(saturating, headroom * tangent, MU0 * chi * field)
        slope = np.where(saturating, MU0 * chi * (1.0 - tangent * tangent), MU0 * chi)
        integral = np.where(saturating, headroom * headroom / (MU0 * safe_chi) * log_cosh(argument),
                            0.5 * MU0 * chi * field * field)
        return value, slope, integral

    def polarization(self, field, rows, cap=None) -> tuple:
        """(J, dJ / dH) along the easy axis at H_par = field with the caps (cap None: the state's); at the cap the
        recoil slope (the knee term's slope counts only strictly below it)."""
        cap = self._column(self.cap if cap is None else np.asarray(cap, dtype=np.float64), rows, field)
        amplitude, knee, width = (self._column(values, rows, field) for values in (self.amplitude, self.knee,
                                                                                   self.width))
        knee_term = np.tanh((field + knee) / width)
        below = knee_term < cap
        value, slope, _ = self.reversible(field, rows)
        value = value + amplitude * np.where(below, knee_term, cap)
        slope = slope + np.where(below, amplitude * (1.0 - knee_term * knee_term) / width, 0.0)
        return value, slope

    def coenergy(self, field, rows, cap=None):
        """int_0^H_par B_par dH (the complementary energy density along the axis) at H_par = field for the caps."""
        return 0.5 * MU0 * field * field + self.polarization_coenergy(field, rows, cap)

    def polarization_coenergy(self, field, rows, cap=None):
        """int_0^H_par J dH (coenergy without the vacuum part mu0 H^2 / 2) at H_par = field for the caps."""
        cap = np.clip(self._column(self.cap if cap is None else np.asarray(cap, dtype=np.float64), rows, field),
                      -_CAP_LIMIT, 1.0)
        amplitude, knee, width = (self._column(values, rows, field) for values in (self.amplitude, self.knee,
                                                                                   self.width))
        capped = cap < 1.0
        corner = np.where(capped, width * np.arctanh(np.where(capped, cap, 0.0)) - knee, math.inf)   # H at the cap

        def knee_integral(at):   # antiderivative of min(tanh((H + H_k) / H_w), m)
            below = np.minimum(at, corner)
            return width * log_cosh((below + knee) / width) + np.where(capped, cap * np.maximum(at - corner, 0.0),
                                                                       0.0)

        _, _, reversible = self.reversible(field, rows)
        return amplitude * (knee_integral(field) - knee_integral(np.zeros_like(field))) + reversible

    def field_along(self, flux, rows, cap=None):
        """H_par [A/m] with B_par(H_par) = flux (B_par [T], any shape broadcast against rows' trailing axes) for the
        caps: Newton bracketed by |H - H0| <= |B_par(H0) - B_par| / mu0 (slope >= mu0), bisection where it leaves the
        bracket; RuntimeError when it does not converge."""
        flux = np.asarray(flux, dtype=np.float64)
        cap_values = self.cap if cap is None else np.asarray(cap, dtype=np.float64)
        recoil = self._column(self.recoil, rows, flux)
        intercept = self._column(self.amplitude, rows, flux) * np.minimum(self._column(cap_values, rows, flux), 1.0)
        field = (flux - intercept) / (MU0 * recoil)
        polarization, slope = self.polarization(field, rows, cap)
        residual = MU0 * field + polarization - flux
        low = field - np.maximum(residual, 0.0) / MU0
        high = field + np.maximum(-residual, 0.0) / MU0
        scale = np.abs(flux) + np.abs(intercept)
        for _ in range(_INVERSION_ITERATIONS):
            done = (np.abs(residual) <= _INVERSION_TOLERANCE * (scale + np.abs(polarization) + MU0 * recoil
                                                                * np.abs(field))) | (high - low <= 1e-15 * (
                np.abs(field) + 1.0))
            if done.all():
                return field
            low = np.where(residual < 0.0, field, low)
            high = np.where(residual > 0.0, field, high)
            newton = field - residual / (MU0 + slope)
            proposal = np.where((newton > low) & (newton < high), newton, 0.5 * (low + high))
            field = np.where(done, field, proposal)
            polarization, slope = self.polarization(field, rows, cap)
            residual = MU0 * field + polarization - flux
        largest = float(np.abs(residual).max())
        raise RuntimeError(f'{self.label}: the inversion H(B) of the magnet law did not converge in '
                           f'{_INVERSION_ITERATIONS} iterations (largest residual {largest:.3g} T)')

    # ---- vector law at rule points ----
    def evaluate(self, rows, flux, tangent=True, cap=None) -> tuple:
        """(H (m, q, c) [A/m], dH / dB (m, q, c, c) [m/H] or None, energy density w (m, q) [J/m^3], H_par (m, q)) at
        rule-point flux densities (m, q, c) for the caps (None: the state) of `rows`: (m,) one law row per element
        (shared by its points), or (m, q) one row per point."""
        flux = np.asarray(flux, dtype=np.float64)
        rows = np.asarray(rows, dtype=np.int64)
        if rows.ndim == 1:
            rows = rows[:, None]                                               # (m, 1): the element's row
        axis = self.axis[rows]                                                 # (m, 1 or q, c)
        along = np.einsum('mqc,mqc->mq', flux, np.broadcast_to(axis, flux.shape))
        across = flux - along[..., None] * axis
        transverse = 1.0 / (MU0 * self.recoil[rows])                           # (m, 1 or q)
        field_along = self.field_along(along, rows, cap)
        field = field_along[..., None] * axis + transverse[..., None] * across
        energy = (field_along * along - self.coenergy(field_along, rows, cap)
                  + 0.5 * transverse * np.einsum('mqc,mqc->mq', across, across))
        stiffness = None
        if tangent:
            _, slope = self.polarization(field_along, rows, cap)
            outer = axis[..., :, None] * axis[..., None, :]                    # (m, 1, c, c)
            identity = np.eye(flux.shape[-1])
            stiffness = (transverse[..., None, None] * (identity - outer)
                         + (1.0 / (MU0 + slope))[..., None, None] * outer)
        return field, stiffness, energy, field_along

    def field_terms(self, rows, field, tangent=True, cap=None) -> tuple:
        """The H-indexed law at rule-point fields (m, q, c) [A/m], rows (m,): (J (m, q, c) = B - mu0 H [T], dJ / dH (m,
        q, c, c) [H/m] symmetric or None, co-energy density int_0^H J . dH (m, q) [J/m^3], H_par (m, q)) for the caps
        (None: the state). At the cap the recoil slope (polarization)."""
        field = np.asarray(field, dtype=np.float64)
        rows = np.asarray(rows, dtype=np.int64)[:, None]                       # (m, 1): the element's row
        axis = self.axis[rows]                                                 # (m, 1, c)
        along = np.einsum('mqc,mqc->mq', field, np.broadcast_to(axis, field.shape))
        across = field - along[..., None] * axis
        transverse = MU0 * self.susceptibility[rows]                           # (m, 1)
        value, slope = self.polarization(along, rows, cap)
        polarization = value[..., None] * axis + transverse[..., None] * across
        coenergy = (self.polarization_coenergy(along, rows, cap)
                    + 0.5 * transverse * np.einsum('mqc,mqc->mq', across, across))
        stiffness = None
        if tangent:
            outer = axis[..., :, None] * axis[..., None, :]                    # (m, 1, c, c)
            stiffness = (transverse[..., None, None] * (np.eye(field.shape[-1]) - outer)
                         + slope[..., None, None] * outer)
        return polarization, stiffness, coenergy, along

    def caps_after(self, rows, field_along) -> np.ndarray:
        """The caps (n,) after accepting H_par (m, q) at rule points: the state's lowered to tanh((H + H_k) / H_w)
        where that is below it, per row: rows (m,) take each element's lowest H_par over its points, rows (m, q) each
        point's own (evaluate's row forms)."""
        rows = np.asarray(rows, dtype=np.int64)
        field_along = np.asarray(field_along, dtype=np.float64)
        lowest = field_along.reshape(rows.size, -1).min(axis=1) if rows.ndim == 1 else field_along
        reached = np.tanh((lowest + self.knee[rows]) / self.width[rows])
        caps = self.cap.copy()
        np.minimum.at(caps, rows.reshape(-1), reached.reshape(-1))
        return caps

    def cycle_caps(self, rows, lowest) -> tuple:
        """The state of a steady cycle whose lowest B_par [T] is `lowest` (r,) at the law rows `rows` (r,), without
        changing the state (periodic_fem): (caps (n,) of caps_after at the H_par of that point on the state's curve,
        share (r,) = d(J_a m) / d(lowest B_par)): with s = J_a (1 - m^2) / H_w the knee slope there, share = s / (mu0 +
        dL/dH + s) where the cycle lowers the cap, 0 where the state's cap holds."""
        rows = np.asarray(rows, dtype=np.int64)
        field = self.field_along(lowest, rows)
        caps = self.caps_after(rows[:, None], field[:, None])
        reached = caps[rows]
        slope = np.where(reached < self.cap[rows],
                         self.amplitude[rows] * (1.0 - reached * reached) / self.width[rows], 0.0)
        return caps, slope / (MU0 + self.reversible(field, rows)[1] + slope)

    def commit(self, caps) -> None:
        """Accept new caps (never above the state's: no remagnetisation)."""
        caps = np.asarray(caps, dtype=np.float64)
        if caps.shape != self.cap.shape or (caps > self.cap).any():
            raise ValueError(f'{self.label}: committed caps must keep the shape and never rise')
        self.cap = caps

    def reset(self) -> None:
        """Back to the virgin state (every cap 1)."""
        self.cap = np.ones_like(self.cap)

    def remanent_polarization(self, rows=None) -> np.ndarray:
        """J at H_par = 0 of the current caps: the remanence the elements return to without a field [T]."""
        rows = np.arange(self.size) if rows is None else np.asarray(rows, dtype=np.int64)
        return self.polarization(np.zeros(rows.size), rows)[0]


def magnet_law_from_arrays(remanence, recoil, coercivity, knee_width, saturation, previous, label):
    """A MagnetLaw of the current parameter arrays (rows: the magnet elements), keeping the caps of `previous` (a
    MagnetLaw of the same element count: a temperature or parameter change) or virgin (previous None)."""
    if previous is not None and previous.size == np.asarray(recoil).size:
        previous.set_parameters(remanence, recoil, coercivity, knee_width, saturation)
        return previous
    return MagnetLaw(remanence, recoil, coercivity, knee_width, saturation, label=label)


def magnetize_ja(model, magnetization) -> None:
    """Start a Jiles-Atherton model (hysteresis.JilesAtherton or vector_hysteresis.VectorJilesAtherton, already reset)
    from the initial magnetisation M0 (n, components) [A/m] of its rows instead of the demagnetised state: H = 0, M =
    Mirr = M0 (the reversible share taken as 0 there), B = mu0 M0; the last direction sign(M0) per component (0: +1)
    for the component model, M0 / |M0| (0 for M0 = 0) for the vector model. ValueError unless |M0| < Ms (per
    component for the component model, the norm for the vector model)."""
    from .hysteresis import JAState
    state = model.state
    magnetization = np.asarray(magnetization, dtype=np.float64)
    if magnetization.shape != state.M.shape:
        raise ValueError(f'{model.label}: the initial magnetisation must be {state.M.shape}, got '
                         f'{magnetization.shape}')
    if not np.isfinite(magnetization).all():
        raise ValueError(f'{model.label}: the initial magnetisation must be finite')
    vector = not np.all(state.direction == 1.0)   # reset: the component model's directions are +1, the vector's 0
    if vector:
        norm = np.sqrt(np.einsum('nc,nc->n', magnetization, magnetization))
        if not (norm < model.ms[:, 0]).all():
            raise ValueError(f'{model.label}: the initial magnetisation |M0| must stay below ja_ms')
        direction = magnetization / np.where(norm > 0.0, norm, 1.0)[:, None]
    else:
        if not (np.abs(magnetization) < model.ms).all():
            raise ValueError(f'{model.label}: each initial magnetisation component must stay below ja_ms')
        direction = np.where(magnetization < 0.0, -1.0, 1.0)
    model.accept(JAState(MU0 * magnetization, np.zeros_like(magnetization), magnetization.copy(),
                         magnetization.copy(), direction))
