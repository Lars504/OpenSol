"""Laminated cores and litz windings of magnetic_fields_transient and magnetic_fields_transient_3d in the time domain
(host numpy, scipy.special inside functions): the frequency-domain homogenization of homogenization.py
(lamination_permeabilities, litz_proximity_permeability, strand_internal_impedance / litz_strand_resistivity) turned
into Foster series with auxiliary states (foster_series.py, the impedance boundary's machinery): per FEM element rule
point and in-plane component a branch state per mode, eliminated per BDF step into a reluctivity that depends on c0 / dt
alone (the keyed operator cache holds) and a history offset (a load like a remanence); the litz skin effect as an RL
ladder in the coil's voltage (an external circuit port's series term and offset). 2D: DispersiveRegion (diagonal
in-plane components); 3D: TensorDispersiveRegion (per element an orthonormal frame, the series on its local axes). What
is exact and what is approximated: module comments below."""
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
# 4. 3D (magnetic_fields_transient_3d, TensorDispersiveRegion): the reluctivity is nu = R^T diag(nu_1, nu_2, nu_3) R per
#    element, R an orthonormal frame (rows = local axes), the series acting on the local components B_loc = R B (LEVEL:
#    x = mu0 H_loc). Lamination: local axes the two in-plane window axes (the sheet series, branch states per axis and
#    rule point) and the normal (static mu_n). Litz: frame (t1, t2, d), d = curl T / |curl T| the strand direction per
#    element: the transverse pair follows the proximity series (exact for any transverse direction: isotropic), the
#    axial component the exact parallel mix mu_a(s) = 1 + phi beta(s) (homogenization.litz_axial_permeability), whose
#    Mittag-Leffler series -beta(s) = sum_m (4 / j_0m^2) s / (s + j_0m^2 / T) makes a LEVEL series like the
#    lamination's: modes up to SKIN_POLE_REACH x 2 pi f_max exact, the rest one lumped branch with the exact dc share
#    and first moment (sum 1 / j_0m^4 = 1 / 32), so the dc value 1 and the low-frequency axial loss phi (a / delta)^2 /
#    4 are exact. Per step H = nu(c) B - offset per rule point (nu(c) element-constant: the operator depends on c
#    alone); energy and loss as in 1-3 per local component, summed.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import MU0
from ...core.model_check import STRICT
from .foster_series import LEVEL, RATE, FosterSeries, branch_history, check_band, fit_error, fit_foster
from .homogenization import (LAMINATION_NORMALS_2D, LAMINATION_NORMALS_3D, lamination_permeabilities,
                             litz_proximity_permeability)

DEFAULT_LAMINATION_MODES = 4    # exact modes of the laminated_core series (+ the lumped tail)
MAX_LAMINATION_MODES = 50
DEFAULT_PROXIMITY_POLES = 0     # 0: the low-order proximity model; >= 1: the fitted nu_r(s)
SKIN_POLE_REACH = 10.0          # skin modes with p_m below this x 2 pi f_max are kept exactly
MAX_SKIN_TERMS = 40
_TRUNCATED_MODES = (f'only the slowest {MAX_SKIN_TERMS} strand modes are resolved, the faster ones act as one lumped '
                    'term: the skin and proximity loss at the upper end of the band is too low')
DEFAULT_LITZ_F_MIN, DEFAULT_LITZ_F_MAX = 10.0, 1e5   # Hz
_SMALL_ARGUMENT = 1e-3          # |k a| below it: beta by its series


def lamination_time_constant(mu_sheet, sigma, thickness):
    """tau = mu0 mu_s sigma d^2 / 4 [s] of the sheet (mode k decays with tau / ((k - 1/2) pi)^2)."""
    return MU0 * np.asarray(mu_sheet, dtype=np.float64) * np.asarray(sigma, dtype=np.float64) * thickness ** 2 / 4.0


def mode_series(constant, weight, shares, moments, total_moment, time_constant) -> FosterSeries:
    """LEVEL FosterSeries constant + weight sum_k share_k p_k / (s + p_k) of an exact Mittag-Leffler mode series whose
    shares sum to 1 and whose first moments sum to total_moment x time_constant: the given modes kept exactly (p_k =
    share_k / (moment_k time_constant)), the rest ONE lumped branch with their exact dc share 1 - sum share_k and first
    moment total_moment - sum moment_k (so the dc value and the low-frequency slope are exact for any count; module
    header 1). weight / time_constant: floats or (e,) arrays (an (e,) series broadcasts as (e, 1, 1) against (e, q,
    n) inputs: residues / poles (e, 1, 1, modes + 1)); constant a float or (e,)."""
    shares, moments = np.asarray(shares, dtype=np.float64), np.asarray(moments, dtype=np.float64)
    tail_share, tail_moment = 1.0 - float(shares.sum()), float(total_moment) - float(moments.sum())
    if not (tail_share > 0.0 and tail_moment > 0.0):
        raise ValueError(f'mode series: no positive tail left (dc share {tail_share:.3g}, moment {tail_moment:.3g}): '
                         'keep fewer exact modes')
    rates = np.concatenate([shares / moments, [tail_share / tail_moment]])   # p_k x time_constant
    shares = np.concatenate([shares, [tail_share]])
    if np.ndim(weight) == 0 and np.ndim(time_constant) == 0:
        return FosterSeries(float(constant), 0.0, float(weight) * shares, rates / float(time_constant), kind=LEVEL)
    weight = np.asarray(weight, dtype=np.float64).reshape(-1)
    time_constant = np.broadcast_to(np.asarray(time_constant, dtype=np.float64).reshape(-1), weight.shape)
    shape = (weight.size, 1, 1, shares.size)
    return FosterSeries(np.broadcast_to(np.asarray(constant, dtype=np.float64).reshape(-1), weight.shape).reshape(
                            weight.size, 1, 1).copy(), 0.0,
                        (weight[:, None] * shares[None, :]).reshape(shape),
                        (rates[None, :] / time_constant[:, None]).reshape(shape), kind=LEVEL)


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
    # dc share 2 / q_k^2 of mode k (sums to 1), first moment 2 / q_k^4 tau (sums to tau / 3)
    return mode_series(np.full(mu_sheet.size, 1.0 - stacking), stacking * mu_sheet, 2.0 / q ** 2, 2.0 / q ** 4,
                       1.0 / 3.0, tau)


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


def skin_series(sigma, radius, fill, f_max, check=STRICT) -> FosterSeries:
    """RATE FosterSeries of z(s) = R(s) / R_dc of a litz winding (constant 1, residues 1 at the kept poles j_1m^2 / T,
    the slope of the rest and the local field; module header 3)."""
    from scipy.special import jn_zeros
    constant = strand_constant(sigma, radius)
    zeros = jn_zeros(1, MAX_SKIN_TERMS)
    poles = zeros ** 2 / constant
    kept = poles <= SKIN_POLE_REACH * 2.0 * math.pi * float(f_max)
    if kept.all():
        check.refuse(f'litz skin series: more than {MAX_SKIN_TERMS} strand modes below {SKIN_POLE_REACH:g} x f_max '
                     f'= {f_max:g} Hz: the strands are far thicker than the skin depth there (a winding of solid '
                     'conductors, not litz)', _TRUNCATED_MODES)
    slope = constant * (math.log(1.0 / fill) / 4.0 - float((1.0 / zeros[kept] ** 2).sum()))
    return FosterSeries(1.0, slope, np.ones(int(kept.sum())), poles[kept])


def litz_axial_series(sigma, radius, fill, f_max, check=STRICT) -> FosterSeries:
    """LEVEL FosterSeries of the axial permeability of straight round strands (3D litz, module header 4): mu_a(s) = 1 +
    phi beta(s) = (1 - phi) + phi sum_m (4 / j_0m^2) p_m / (s + p_m), p_m = j_0m^2 / T, the modes with p_m <=
    SKIN_POLE_REACH x 2 pi f_max kept exactly, the rest one lumped branch with their exact dc share and first moment
    (sum 4 / j_0m^4 = 1 / 8): scalar constant / residues / poles."""
    from scipy.special import jn_zeros
    constant = strand_constant(sigma, radius)
    zeros = jn_zeros(0, MAX_SKIN_TERMS)
    kept = zeros ** 2 / constant <= SKIN_POLE_REACH * 2.0 * math.pi * float(f_max)
    if kept.all():
        check.refuse(f'litz axial series: more than {MAX_SKIN_TERMS} strand modes below {SKIN_POLE_REACH:g} x f_max '
                     f'= {f_max:g} Hz: the strands are far thicker than the skin depth there (a winding of solid '
                     'conductors, not litz)', _TRUNCATED_MODES)
    zeros = zeros[kept]
    return mode_series(1.0 - float(fill), float(fill), 4.0 / zeros ** 2, 4.0 / zeros ** 4, 1.0 / 8.0, constant)


def adopted_skin_ladder(previous, sigma, radius, fill, f_max, label, running, check=STRICT) -> 'SkinLadder':
    """The SkinLadder of a litz coil (skin_series; label names it in errors); running (a rebuild during a run): the
    previous build's ladder hands over its states (ValueError when its number of strand modes differs: sigma_dc
    changed). Its resistance is set by the solver (R_dc of the drawn winding)."""
    skin = SkinLadder(skin_series(sigma, radius, fill, f_max, check), label)
    if previous is not None and running:
        if previous.series.n_branches != skin.series.n_branches:
            raise ValueError(f'{label}: the number of skin modes changed during a run (sigma_dc changed): keep the '
                             'strand conductivity fixed')
        skin.restore(previous.state())
    return skin


# ---- runtime objects of the solver ----
@dataclass(eq=False)
class LaminatedCore:
    """A laminated_core feature of magnetic_fields_transient (normal of LAMINATION_NORMALS_2D) or
    magnetic_fields_transient_3d (LAMINATION_NORMALS_3D): host bool window mask, normal, stacking factor, sheet
    thickness [m], exact modes N; the DispersiveRegion / TensorDispersiveRegion of the latest build."""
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


# ---- 3D: tensor regions (magnetic_fields_transient_3d; module header 4) ----
@dataclass(frozen=True, eq=False)
class SeriesPart:
    """One Foster series of a TensorDispersiveRegion acting on its local axes (indices into the frame rows)."""
    series: FosterSeries
    axes: tuple


def lamination_frame(normal) -> np.ndarray:
    """(3, 3) frame of a 3D lamination normal 'x' / 'y' / 'z' (LAMINATION_NORMALS_3D): rows the two in-plane window axes
    (local axes 0, 1: the sheet series) then the normal (local axis 2: static mu_n)."""
    if normal not in LAMINATION_NORMALS_3D:
        raise ValueError(f'lamination normal must be one of {LAMINATION_NORMALS_3D}, got {normal!r}')
    axis = LAMINATION_NORMALS_3D.index(normal)
    return np.eye(3)[[*(other for other in range(3) if other != axis), axis]]


def strand_frames(directions, fallback) -> np.ndarray:
    """(k, 3, 3) right-handed orthonormal frames (t1, t2, d) of the strand directions (k, 3) (unit rows; a zero row, an
    element without current, takes the unit vector `fallback`): local axes 0, 1 across the strands, 2 along them."""
    directions = np.array(directions, dtype=np.float64).reshape(-1, 3)
    norms = np.sqrt(np.einsum('kc,kc->k', directions, directions))
    directions[norms <= 0.5] = np.asarray(fallback, dtype=np.float64).reshape(3)
    directions /= np.sqrt(np.einsum('kc,kc->k', directions, directions))[:, None]
    first = np.cross(directions, np.eye(3)[np.argmin(np.abs(directions), axis=1)])
    first /= np.sqrt(np.einsum('kc,kc->k', first, first))[:, None]
    return np.stack([first, np.cross(directions, first), directions], axis=1)


def _copies(arrays):
    return None if arrays is None else tuple(array.copy() for array in arrays)


class TensorDispersiveRegion:
    """One laminated core or litz winding of magnetic_fields_transient_3d (module header 4) over window elements
    (sorted indices): frames (e, 3, 3) orthonormal rows = local axes (a broadcast view is fine: read only), parts
    (SeriesPart: the series on its local axes, every axis at most once; LEVEL: x = mu0 H_loc, y = B_loc; RATE: x =
    B_loc, y = H_loc / nu0), static (e, 3) local reluctivity of the axes no part covers (0 on the parts' axes), the
    rule weights (e, q) (rule weight x |det J| at the solver's region rule); branch states per part (e, q, n_axes, b)
    of the accepted step and the one before (BDF2); loss rate [W] of the latest step, cumulative loss [J] (drawn
    window)."""

    def __init__(self, name, elements, frames, parts, static, weights, label):
        self.name, self.label = name, label
        self.elements = np.asarray(elements, dtype=np.int64)
        count = self.elements.size
        self.frames = frames
        self.parts = tuple(parts)
        covered = [axis for part in self.parts for axis in part.axes]
        if len(set(covered)) != len(covered) or not set(covered) <= {0, 1, 2}:
            raise ValueError(f"{label}: '{name}' has series parts on overlapping or invalid local axes {covered}")
        self.static = np.asarray(static, dtype=np.float64)
        if frames.shape != (count, 3, 3) or self.static.shape != (count, 3) or (self.static[:, covered] != 0.0).any():
            raise ValueError(f"{label}: '{name}' needs frames ({count}, 3, 3) and a static reluctivity ({count}, 3) "
                             'that is 0 on the series axes')
        self.weights = weights
        self.factor = 1.0 / MU0   # energy scale, as DispersiveRegion
        self.states = tuple(np.zeros((count, weights.shape[1], len(part.axes), part.series.n_branches))
                            for part in self.parts)
        self.previous = None
        self.loss = 0.0
        self.dissipated = 0.0
        self._step = None
        self._tensor = (None, None)
        self.dc = self.reluctivity(0.0)

    @property
    def needs_history(self) -> bool:
        """Whether begin_step needs the flux history (a RATE part)."""
        return any(part.series.kind == RATE for part in self.parts)

    def adopt(self, other) -> None:
        """Keep the branch states and records of the previous build's region (same elements and layout), else
        RuntimeError."""
        if (other.elements.shape != self.elements.shape or (other.elements != self.elements).any()
                or [states.shape for states in other.states] != [states.shape for states in self.states]):
            raise RuntimeError(f"{self.label}: '{self.name}' changed its elements or modes during a run")
        self.states, self.previous = other.states, other.previous
        self.loss, self.dissipated = other.loss, other.dissipated

    def _gain(self, series, c) -> np.ndarray:
        gain = np.asarray(series.discrete(c), dtype=np.float64)
        return np.broadcast_to(gain.reshape(-1) if gain.ndim else gain, (self.elements.size,))

    def reluctivity(self, c) -> np.ndarray:
        """(e, 3) local reluctivity of the step operator at c = c0 / dt (c = 0: the dc value)."""
        out = self.static.copy()
        for part in self.parts:
            gain = self._gain(part.series, c)
            value = 1.0 / (MU0 * gain) if part.series.kind == LEVEL else gain / MU0
            for axis in part.axes:
                out[:, axis] = value
        return out

    def tensor(self, c) -> np.ndarray:
        """(e, 3, 3) window-frame reluctivity R^T diag(nu(c)) R (kept for the last c)."""
        if self._tensor[0] == c:
            return self._tensor[1]
        tensor = np.einsum('eki,ek,ekj->eij', self.frames, self.reluctivity(c), self.frames)
        self._tensor = (c, tensor)
        return tensor

    def pairs(self, c) -> np.ndarray:
        """(e, 6) tensor(c) in the pair order (xx, yy, zz, xy, xz, yz) of fem.assembly3d."""
        tensor = self.tensor(c)
        return np.stack([tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2], tensor[:, 0, 1], tensor[:, 0, 2],
                         tensor[:, 1, 2]], axis=1)

    def _local(self, vectors) -> np.ndarray:
        return np.einsum('eij,eqj->eqi', self.frames, vectors)

    def _global(self, vectors) -> np.ndarray:
        return np.einsum('eji,eqj->eqi', self.frames, vectors)

    def begin_step(self, c, dt, weight, weight_previous, history_flux) -> None:
        """The step context: c = c0 / dt, dt, per part the branch history h_z and (RATE) the local flux history h_B
        (history_flux: (e, q, 3) window-frame B of the scheme history at the points; None without a RATE part), the
        step tensor and the field offset (e, q, 3): H = nu(c) B - offset."""
        local_history = None if history_flux is None else self._local(history_flux)
        nu = self.reluctivity(c)
        count, points = self.weights.shape
        offset = np.zeros((count, points, 3))
        histories = []
        for index, part in enumerate(self.parts):
            axes = list(part.axes)
            previous = None if self.previous is None else self.previous[index]
            h_z = branch_history(self.states[index], previous, weight, weight_previous, f"{self.label} '{self.name}'")
            h_x = None
            if part.series.kind == RATE:
                if local_history is None:
                    raise RuntimeError(f"{self.label}: '{self.name}' needs the flux history of the step")
                h_x = local_history[..., axes]
            u = part.series.offset(c, dt, h_x, h_z)
            if part.series.kind == LEVEL:   # H = (B + u) / (mu0 gain)
                offset[..., axes] = -nu[:, None, axes] * u
            else:                           # H = nu0 (gain B - u)
                offset[..., axes] = u / MU0
            histories.append((h_x, h_z))
        self._step = (float(c), float(dt), histories, self.tensor(c), self._global(offset))

    def end_step(self) -> None:
        self._step = None

    @property
    def field_offset(self) -> np.ndarray:
        """(e, q, 3) window-frame offset of the step's affine law H = nu B - offset (begin_step first, else
        RuntimeError)."""
        if self._step is None:
            raise RuntimeError(f"{self.label}: '{self.name}' has no step context")
        return self._step[4]

    def field(self, flux) -> np.ndarray:
        """H (e, q, 3) at the points' B (e, q, 3), window frame: the step's affine law, outside a step the dc law."""
        if self._step is None:
            return np.einsum('eij,eqj->eqi', self.tensor(0.0), flux)
        return np.einsum('eij,eqj->eqi', self._step[3], flux) - self._step[4]

    def trial(self, flux, field) -> tuple:
        """(branch states per part or None outside a step, stored energy int w dV (e,), loss rate int p dV (e,)) at the
        trial window-frame B / H (e, q, 3) of the step."""
        local_flux = self._local(flux)
        density = np.zeros(flux.shape[:2])
        loss = np.zeros(flux.shape[:2])
        covered = [axis for part in self.parts for axis in part.axes]
        for axis in range(3):
            if axis not in covered:
                density += 0.5 * self.static[:, None, axis] * local_flux[..., axis] ** 2
        if self._step is None:
            for axis in covered:
                density += 0.5 * self.dc[:, None, axis] * local_flux[..., axis] ** 2
            return None, np.einsum('eq,eq->e', self.weights, density), np.zeros(self.elements.size)
        c, dt, histories, _, _ = self._step
        local_field = self._local(field)
        states = []
        for part, (h_x, h_z) in zip(self.parts, histories):
            series, axes = part.series, list(part.axes)
            value = MU0 * local_field[..., axes] if series.kind == LEVEL else local_flux[..., axes]
            branch = series.states(c, dt, value, h_x, h_z)
            density += self.factor * series.stored(value, branch).sum(axis=-1)
            if series.kind == RATE:
                loss += self.factor * series.loss_rate(c * value - h_x / dt, branch, None).sum(axis=-1)
            elif series.n_branches:
                loss += self.factor * series.loss_rate(None, branch, c * branch - h_z / dt).sum(axis=-1)
            states.append(branch)
        return (tuple(states), np.einsum('eq,eq->e', self.weights, density),
                np.einsum('eq,eq->e', self.weights, loss))

    def accept(self, states, loss, dt) -> None:
        """Commit the accepted step's branch states and its loss rate [W] (drawn window)."""
        if states is None:
            raise RuntimeError(f"{self.label}: '{self.name}' accepted a step without its branch states")
        self.previous, self.states = self.states, states
        self.loss = float(loss)
        self.dissipated += float(dt) * self.loss

    def reset(self) -> None:
        self.states = tuple(np.zeros(states.shape) for states in self.states)
        self.previous = None
        self.loss = self.dissipated = 0.0
        self._step = None

    def state(self) -> tuple:
        return _copies(self.states), _copies(self.previous), self.loss, self.dissipated

    def restore(self, saved) -> None:
        states, previous, self.loss, self.dissipated = saved
        if [array.shape for array in states] != [array.shape for array in self.states]:
            raise ValueError(f"{self.label}: the saved state of '{self.name}' has another layout")
        self.states, self.previous = _copies(states), _copies(previous)
        self._step = None
