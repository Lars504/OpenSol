"""Laminated cores and litz windings of magnetic_fields_transient in the time domain (host numpy, scipy.special inside
functions): the frequency-domain homogenization of homogenization.py (lamination_permeabilities,
litz_proximity_permeability, strand_internal_impedance / litz_strand_resistivity) turned into Foster series with
auxiliary states (foster_series.py, the impedance boundary's machinery): per FEM element rule point and in-plane
component a branch state per mode, eliminated per BDF step into a reluctivity that depends on c0 / dt alone (the keyed
operator cache holds) and a history offset (a load like a remanence); the litz skin effect as an RL ladder in the
coil's voltage (an external circuit port's series term and offset). What is exact and what is approximated: module
comments below."""
# 1. Laminated core (sheet mu_s, sigma, thickness d, stacking factor F; homogenization.py header): the in-plane
#    permeability mu_in(s) = (1 - F) + F mu_s tanh(x) / x, x^2 = s tau, tau = mu0 mu_s sigma d^2 / 4 (the 1D sheet in a
#    tangential field), has the exact Mittag-Leffler series tanh(x) / x = sum_k 2 / (x^2 + q_k^2), q_k = (k - 1/2) pi:
#    mu_in(s) = (1 - F) + sum_k r_k p_k / (s + p_k), r_k = 2 F mu_s / q_k^2, p_k = q_k^2 / tau (a LEVEL Foster series:
#    B = mu0 mu_in(s) H, flux states per mode driven by H). Modes 1..N are kept exactly; the tail k > N is ONE more
#    branch with its exact dc share r_t = F mu_s (1 - sum_{k<=N} 2 / q_k^2) and its exact first moment r_t / p_t = F
#    mu_s tau (1/3 - sum_{k<=N} 2 / q_k^4) (closed forms: sum 2 / q_k^2 = 1, sum 2 / q_k^4 = 1/3). So mu_in(0) (the
#    static stack permeability F mu_s + 1 - F) and the low-frequency loss (the classical sigma d^2 / 12 (dB/dt)^2 per
#    sheet volume) are exact for every N, the modes 1..N exactly, the tail approximately (one relaxation instead of
#    its modes, all faster than the N-th: tau_k = tau / q_k^2). N = 0 is the classical lamination model (one branch,
#    tau / 3). The normal component mu_n = 1 / (F / mu_s + 1 - F) is static (no eddy current of the normal flux).
#    Requires a linear sheet (one mu_s per element, isotropic, B-linear); saturating / hysteretic / magnet elements are
#    refused. Per step: x = mu0 H, B = gain(c) x - u, so H = (B + u) / (mu0 gain(c)): nu_in(c) = 1 / (mu0 gain(c)) in
#    the operator, the history part as a load. Energy (1/mu0) (constant x^2 / 2 + sum z^2 / (2 r)), loss (1/mu0) sum
#    (dz/dt)^2 / (r p) per volume: the sheets' eddy-current loss.
# 2. Litz proximity: the bundle's relative permeability mu_r(s) = (1 + phi beta) / (1 - phi beta), beta = J2(k a) /
#    J0(k a), (k a)^2 = -s T, T = mu0 sigma a^2 (Maxwell Garnett of round strands: homogenization.py). Its reluctivity
#    ratio nu_r(s) = 1 / mu_r(s) is a RATE Foster function (H = nu0 nu_r(s) B, states driven by dB/dt) with exact dc
#    value 1; beta itself has the exact Mittag-Leffler series -beta(s) = sum_m (4 / j_0m^2) s / (s + j_0m^2 / T), but
#    the mixing makes nu_r a rational function of beta, so nu_r is either FITTED (proximity_poles >= 1:
#    foster_series.fit_foster over the band with the dc value 1 held, residuals relative to |nu_r - 1|: the dispersive
#    part to its own accuracy; error reported, warning above FIT_TOLERANCE) or the LOW-ORDER model (proximity_poles =
#    0): nu_r ~ 1 + s phi T / 4, i.e. H = nu0 B + (phi sigma a^2 / 4) dB/dt, exact to first order in s (mu'' = phi (a /
#    delta)^2 / 2: the classical proximity loss phi sigma a^2 omega^2 B^2 / 8 per volume, valid while a << delta).
# 3. Litz skin: the winding resistance R(s) = R_dc z(s) with z(s) = sigma litz_strand_resistivity: the strand
#    internal impedance pi a^2 sigma Z_int(s) = 1 + sum_m s / (s + p_m), p_m = j_1m^2 / T (exact Mittag-Leffler series
#    of k a J0 / (2 J1)), plus the local-field term s T (ln(1 / phi) / 4 - 1 / 8). Modes with p_m <= SKIN_POLE_REACH x 2
#    pi f_max are kept exactly; the rest is its exact low-frequency slope (the internal inductance tail T / 8 - sum_{m
#    <= N} T / j_1m^2), so z(0) = 1 and dz/ds(0) are exact, the kept modes exact, the remaining ones approximated by an
#    inductance (they matter only for steps / signals faster than 1 / p_{N+1}). The slope may be negative for dense
#    bundles (the local correction subtracts the uniform-disk self energy the homogenized winding already holds). A
#    RATE series used as an impedance: V = R_dc (z I) with branch voltages z_m (parallel R-L), loss R_dc (I^2 + sum
#    z_m^2), per step V = R_dc (gain(c) I - u): an external circuit's port series R_dc gain(c) and offset; a current
#    drive only post-processes it (coil voltage, <coil>_ohmic_loss). Not in the field's energy balance (the coil's R_dc
#    I^2 is not either).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0
from .foster_series import LEVEL, RATE, FosterSeries, branch_history, check_band, fit_error, fit_foster
from .homogenization import LAMINATION_NORMALS_2D, lamination_permeabilities, litz_proximity_permeability

DEFAULT_LAMINATION_MODES = 4    # exact modes of the laminated_core series (+ the lumped tail)
MAX_LAMINATION_MODES = 50
DEFAULT_PROXIMITY_POLES = 0     # 0: the low-order proximity model; >= 1: the fitted nu_r(s)
SKIN_POLE_REACH = 10.0          # skin modes with p_m below this x 2 pi f_max are kept exactly
MAX_SKIN_TERMS = 40
DEFAULT_LITZ_F_MIN, DEFAULT_LITZ_F_MAX = 10.0, 1e5   # Hz
_SMALL_ARGUMENT = 1e-3          # |k a| below it: beta by its series


def lamination_time_constant(mu_sheet, sigma, thickness):
    """tau = mu0 mu_s sigma d^2 / 4 [s] of the sheet (mode k decays with tau / ((k - 1/2) pi)^2)."""
    return MU0 * np.asarray(mu_sheet, dtype=np.float64) * np.asarray(sigma, dtype=np.float64) * thickness ** 2 / 4.0


def lamination_series(mu_sheet, sigma, thickness, stacking, n_modes) -> FosterSeries:
    """LEVEL FosterSeries of mu_in(s) per element (constant (e, 1, 1), residues / poles (e, 1, 1, n_modes + 1): modes
    1..N then the lumped tail; module header 1) of sheets mu_sheet (e,) and sigma (e,) > 0."""
    if not 0.0 < stacking <= 1.0 or not thickness > 0.0:
        raise ValueError(f'lamination: need 0 < stacking factor <= 1 and a thickness > 0, got {stacking}, {thickness}')
    n_modes = int(n_modes)
    if not 0 <= n_modes <= MAX_LAMINATION_MODES:
        raise ValueError(f'lamination: n_modes must be 0 .. {MAX_LAMINATION_MODES}, got {n_modes}')
    mu_sheet = np.asarray(mu_sheet, dtype=np.float64).reshape(-1)
    tau = lamination_time_constant(mu_sheet, sigma, thickness).reshape(-1)
    if not (tau > 0.0).all():
        raise ValueError('lamination: the sheets need sigma_dc > 0 and mu_dc > 0 (no sheet eddy current otherwise: give '
                         'the region an anisotropic mu_dc instead)')
    q = (np.arange(1, n_modes + 1) - 0.5) * math.pi
    share = 2.0 / q ** 2                                   # dc share of mode k (sums to 1 over all k)
    moment = 2.0 / q ** 4                                  # its first moment / tau (sums to 1/3)
    tail_share = 1.0 - share.sum()
    tail_moment = 1.0 / 3.0 - moment.sum()
    weights = stacking * mu_sheet[:, None]
    residues = np.concatenate([weights * share[None, :], weights * tail_share], axis=1)
    poles = np.concatenate([q[None, :] ** 2 / tau[:, None], (tail_share / tail_moment) / tau[:, None]], axis=1)
    shape = (mu_sheet.size, 1, 1, n_modes + 1)
    return FosterSeries(np.full((mu_sheet.size, 1, 1), 1.0 - stacking), 0.0, residues.reshape(shape),
                        poles.reshape(shape), kind=LEVEL)


def strand_constant(sigma, radius) -> float:
    """T = mu0 sigma a^2 [s] of a round strand ((k a)^2 = -s T)."""
    return MU0 * float(sigma) * float(radius) ** 2


def strand_polarizability_s(s, sigma, radius) -> np.ndarray:
    """beta(s) = J2(k a) / J0(k a), (k a)^2 = -s T, elementwise for complex s on the right half plane (s = j omega:
    homogenization.strand_polarizability); series -s T / 8 + (s T)^2 / 48 at |k a| < _SMALL_ARGUMENT."""
    from scipy.special import jve   # jv(v, z) exp(-|Im z|): the scale cancels in the ratio
    s = np.asarray(s, dtype=np.complex128)
    x = np.sqrt(-s * strand_constant(sigma, radius))
    small = np.abs(x) < _SMALL_ARGUMENT
    safe = np.where(small, 1.0, x)
    return np.where(small, x ** 2 / 8.0 + x ** 4 / 48.0, jve(2, safe) / jve(0, safe))


def litz_reluctivity_ratio(s, sigma, radius, fill) -> np.ndarray:
    """nu_r(s) = 1 / mu_r(s) = (1 - phi beta) / (1 + phi beta) of a litz bundle (module header 2)."""
    beta = strand_polarizability_s(s, sigma, radius)
    return (1.0 - fill * beta) / (1.0 + fill * beta)


def proximity_series(sigma, radius, fill, f_min, f_max, n_poles) -> tuple:
    """(RATE FosterSeries of nu_r(s) with constant 1, its max relative error over [f_min, f_max] Hz on the dispersive
    part |nu_r - 1|): n_poles 0 the low-order model 1 + s phi T / 4, else the passive fit (module header 2)."""
    f_min, f_max, n_poles = check_band(f_min, f_max, n_poles, 'litz proximity fit', min_poles=0)

    def target(s):
        return litz_reluctivity_ratio(s, sigma, radius, fill)

    if n_poles == 0:
        series = FosterSeries(1.0, fill * strand_constant(sigma, radius) / 4.0, np.zeros(0), np.zeros(0))
    else:
        series = fit_foster(target, f_min, f_max, n_poles, constant=1.0)
    return series, fit_error(series, target, f_min, f_max, constant=1.0)


def skin_series(sigma, radius, fill, f_max) -> FosterSeries:
    """RATE FosterSeries of z(s) = R(s) / R_dc of a litz winding (constant 1, residues 1 at the kept poles j_1m^2 / T,
    the slope of the rest and the local field; module header 3)."""
    from scipy.special import jn_zeros
    constant = strand_constant(sigma, radius)
    zeros = jn_zeros(1, MAX_SKIN_TERMS)
    poles = zeros ** 2 / constant
    kept = poles <= SKIN_POLE_REACH * 2.0 * math.pi * float(f_max)
    if kept.all():
        raise ValueError(f'litz skin series: more than {MAX_SKIN_TERMS} strand modes below {SKIN_POLE_REACH:g} x f_max '
                         f'= {f_max:g} Hz: the strands are far thicker than the skin depth there (a winding of solid '
                         'conductors, not litz)')
    slope = constant * (math.log(1.0 / fill) / 4.0 - float((1.0 / zeros[kept] ** 2).sum()))
    return FosterSeries(1.0, slope, np.ones(int(kept.sum())), poles[kept])


# ---- runtime objects of the solver ----
@dataclass(eq=False)
class LaminatedCore:
    """A laminated_core feature of magnetic_fields_transient: host bool window mask, normal (LAMINATION_NORMALS_2D),
    stacking factor, sheet thickness [m], exact modes N; the DispersiveRegion of the latest build."""
    name: str
    mask: np.ndarray
    normal: str
    stacking: float
    thickness: float
    n_modes: int
    region: object = None


def lamination_components(normal) -> tuple:
    """(dispersive in-plane components, static normal components) among (0: x / r, 1: y / z) of a lamination normal
    (as homogenization.homogenized_reluctivities: 'x' -> B_x normal, 'y' -> B_y normal, 'out_of_plane' -> both
    in-plane)."""
    if normal not in LAMINATION_NORMALS_2D:
        raise ValueError(f'lamination normal must be one of {LAMINATION_NORMALS_2D}, got {normal!r}')
    return {'x': ((1,), (0,)), 'y': ((0,), (1,)), 'out_of_plane': ((0, 1), ())}[normal]


class DispersiveRegion:
    """One laminated core or litz winding over FEM elements (positions among the solver's elements): its series
    (LEVEL lamination: x = mu0 H, y = B; RATE litz: x = B, y = H / nu0), dispersive components, the static reluctivity
    (e, 2) of the other components (0 on the dispersive ones), the rule weights (e, q) per depth and the curl Gram
    blocks (e, 2, 3, 3) = int Q_c^T Q_c dV per component; branch states (e, q, n_dispersive, b) of the accepted step and
    the one before (BDF2); loss rate [W per depth] of the latest step and the cumulative loss [J per depth]."""

    def __init__(self, name, positions, series, components, static, weights, gram, label):
        self.name, self.label = name, label
        self.positions = np.asarray(positions, dtype=np.int64)
        self.series = series
        self.components = tuple(components)
        self.static = np.asarray(static, dtype=np.float64)
        self.weights = weights
        self.gram = gram
        self.factor = 1.0 / MU0   # energy scale: 1 / mu0 (LEVEL, x = mu0 H) = nu0 (RATE, H = nu0 y)
        self.exact = None         # the frequency-domain law it homogenizes (exact_reluctivity; set by the solver)
        shape = (self.positions.size, weights.shape[1], len(self.components), series.n_branches)
        self.states = np.zeros(shape)
        self.previous = None
        self.loss = 0.0
        self.dissipated = 0.0
        self._step = None
        self._blocks = (None, None)
        self.dc = self.reluctivity(0.0)

    def adopt(self, other) -> None:
        """Keep the branch states and records of the previous build's region (same layout; a material change rebuilds
        the series), else RuntimeError."""
        if other.states.shape != self.states.shape or (other.positions != self.positions).any():
            raise RuntimeError(f"{self.label}: '{self.name}' changed its elements or modes during a run")
        self.states, self.previous = other.states, other.previous
        self.loss, self.dissipated = other.loss, other.dissipated

    def _gain(self, c) -> np.ndarray:
        """(e,) series gain at real s = c (a lamination's per element, a litz winding's one value broadcast)."""
        gain = np.asarray(self.series.discrete(c), dtype=np.float64)
        return np.broadcast_to(gain.reshape(-1) if gain.ndim else gain, (self.positions.size,))

    def reluctivity(self, c) -> np.ndarray:
        """(e, 2) reluctivity of the step operator at c = c0 / dt (c = 0: the dc value)."""
        out = self.static.copy()
        gain = self._gain(c)
        value = 1.0 / (MU0 * gain) if self.series.kind == LEVEL else gain / MU0
        for component in self.components:
            out[:, component] = value
        return out

    def blocks(self, c) -> np.ndarray:
        """(e, 3, 3) element blocks sum_c nu_c(c) int Q_c^T Q_c dV of the step operator (kept for the last c)."""
        if self._blocks[0] == c:
            return self._blocks[1]
        blocks = np.einsum('ec,ecij->eij', self.reluctivity(c), self.gram)
        self._blocks = (c, blocks)
        return blocks

    def begin_step(self, c, dt, weight, weight_previous, history_flux) -> None:
        """The step context: c = c0 / dt, dt, the branch history h_z and (RATE) the flux history h_B (e, q, 2) at the
        points, the step's reluctivity (e, 1, 2) and field offset (e, q, 2): H = nu B - offset."""
        comps = list(self.components)
        h_z = branch_history(self.states, self.previous, weight, weight_previous, f"{self.label} '{self.name}'")
        h_x = history_flux[..., comps] if self.series.kind == RATE else None
        u = self.series.offset(c, dt, h_x, h_z)
        nu = self.reluctivity(c)[:, None, :]
        offset = np.zeros(history_flux.shape)
        if self.series.kind == LEVEL:      # H = (B + u) / (mu0 gain)
            offset[..., comps] = -nu[..., comps] * u
        else:                              # H = nu0 (gain B - u)
            offset[..., comps] = u / MU0
        self._step = (float(c), float(dt), h_x, h_z, nu, offset)

    def end_step(self) -> None:
        self._step = None

    @property
    def field_offset(self) -> np.ndarray:
        """(e, q, 2) offset of the step's affine law H = nu B - offset (begin_step first, else RuntimeError)."""
        if self._step is None:
            raise RuntimeError(f"{self.label}: '{self.name}' has no step context")
        return self._step[5]

    def field(self, flux) -> np.ndarray:
        """H (e, q, 2) at the points' B (e, q, 2): the step's affine law, outside a step the dc reluctivity."""
        if self._step is None:
            return self.dc[:, None, :] * flux
        return self._step[4] * flux - self._step[5]

    def trial(self, flux, field) -> tuple:
        """(branch states (e, q, n, b) or None outside a step, stored energy int w dV (e,) per depth, loss rate int p dV
        (e,) per depth) at the trial B / H of the step."""
        comps = list(self.components)
        static = [component for component in range(2) if component not in comps]
        density = np.zeros(flux.shape[:2])
        for component in static:
            density += 0.5 * self.static[:, None, component] * flux[..., component] ** 2
        if self._step is None:
            density += 0.5 * np.einsum('ec,eqc->eq', self.dc[:, comps], flux[..., comps] ** 2)
            return None, np.einsum('eq,eq->e', self.weights, density), np.zeros(self.positions.size)
        c, dt, h_x, h_z, _, _ = self._step
        series = self.series
        value = MU0 * field[..., comps] if series.kind == LEVEL else flux[..., comps]
        states = series.states(c, dt, value, h_x, h_z)
        density += self.factor * series.stored(value, states).sum(axis=-1)
        if series.kind == LEVEL:
            loss = series.loss_rate(None, states, c * states - h_z / dt)
        else:
            loss = series.loss_rate(c * value - h_x / dt, states, None)
        loss = self.factor * loss.sum(axis=-1)
        return (states, np.einsum('eq,eq->e', self.weights, density), np.einsum('eq,eq->e', self.weights, loss))

    def accept(self, states, loss, dt) -> None:
        """Commit the accepted step's branch states and its loss rate (per depth)."""
        if states is None:
            raise RuntimeError(f"{self.label}: '{self.name}' accepted a step without its branch states")
        self.previous, self.states = self.states, states
        self.loss = float(loss)
        self.dissipated += float(dt) * self.loss

    def reset(self) -> None:
        self.states = np.zeros(self.states.shape)
        self.previous = None
        self.loss = self.dissipated = 0.0
        self._step = None

    def state(self) -> tuple:
        return (self.states.copy(), None if self.previous is None else self.previous.copy(), self.loss,
                self.dissipated)

    def restore(self, saved) -> None:
        states, previous, self.loss, self.dissipated = saved
        if states.shape != self.states.shape:
            raise ValueError(f"{self.label}: the saved state of '{self.name}' has another layout")
        self.states = states.copy()
        self.previous = None if previous is None else previous.copy()


def exact_reluctivity(region, omega) -> np.ndarray:
    """(e, 2) complex reluctivity of a DispersiveRegion at omega [rad/s] from the exact frequency-domain law its
    series approximates (region.exact, homogenization.py; the harmonic balance's per-order law): ('lamination',
    sheet mu (e,), sheet sigma (e,), thickness, stacking): its dispersive components 1 / (mu0 mu_in), the static ones
    the region's 1 / (mu0 mu_n); ('litz', sigma, strand radius, fill): 1 / (mu0 mu_r) of the bundle on both. omega 0:
    the series' dc reluctivity (region.dc, the omega -> 0 limit of both laws)."""
    if omega == 0.0:
        return region.dc.astype(np.complex128)
    if region.exact is None:
        raise RuntimeError(f"{region.label}: '{region.name}' has no frequency-domain law (exact) bound")
    kind, *values = region.exact
    out = region.static.astype(np.complex128)
    if kind == 'lamination':
        mu_sheet, sigma, thickness, stacking = values
        mu_in, _ = lamination_permeabilities(omega, mu_sheet, sigma, thickness, stacking)
        value = 1.0 / (MU0 * mu_in)
    elif kind == 'litz':
        sigma, radius, fill = values
        value = np.full(region.positions.size, 1.0 / (MU0 * litz_proximity_permeability(omega, sigma, radius, fill)))
    else:
        raise ValueError(f'{region.label}: unknown homogenized law {kind!r}')
    for component in region.components:
        out[:, component] = value
    return out


class SkinLadder:
    """The skin-effect RL ladder of one litz coil (module header 3): series z(s) (RATE, constant 1), R_dc of the drawn
    winding [Ohm], branch states (b,) and coil currents of the accepted step and the one before; the step's gain and
    offset (V = R_dc (gain I - offset)); loss rate [W] of the drawn winding at the latest step."""

    def __init__(self, series, label):
        self.series = series
        self.label = label
        self.resistance = math.nan
        self.reset()

    def reset(self) -> None:
        self.states = np.zeros(self.series.n_branches)
        self.previous = None
        self.currents = (0.0, 0.0)   # I_n, I_n-1 of the accepted steps
        self.loss = 0.0
        self._step = None

    def begin_step(self, c, dt, weight, weight_previous) -> None:
        h_i = weight * self.currents[0] + (weight_previous * self.currents[1] if weight_previous else 0.0)
        h_z = branch_history(self.states, self.previous, weight, weight_previous, self.label)
        series = self.series
        self._step = (float(c), float(dt), h_i, h_z, float(series.discrete(c)),
                      float(series.offset(c, dt, h_i, h_z)))

    def end_step(self) -> None:
        self._step = None

    @property
    def gain(self) -> float:
        return self._step[4]

    @property
    def offset(self) -> float:
        return self._step[5]

    def voltage(self, current) -> float:
        """R_dc (gain I - offset) of the step (the resistive-inductive strand part of the winding voltage)."""
        return self.resistance * (self.gain * float(current) - self.offset)

    def accept(self, current) -> None:
        """Commit the step's current: branch states, loss R_dc (I^2 + sum z_m^2 / r_m)."""
        c, dt, h_i, h_z, _, _ = self._step
        states = self.series.states(c, dt, float(current), h_i, h_z)
        self.previous, self.states = self.states, states
        self.currents = (float(current), self.currents[0])
        self.loss = self.resistance * (float(current) ** 2 + float((states ** 2 / self.series.residues).sum()))

    def state(self) -> tuple:
        return (self.states.copy(), None if self.previous is None else self.previous.copy(), self.currents, self.loss)

    def restore(self, saved) -> None:
        states, previous, self.currents, self.loss = saved
        self.states = states.copy()
        self.previous = None if previous is None else previous.copy()
