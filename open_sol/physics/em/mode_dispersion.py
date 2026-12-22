"""Group-velocity dispersion of cross-section modes (em_modes setting 'dispersion'): the five-point frequency stencil
omega (1 + s h), s = -2..2, of each mode followed by overlap, the coefficients n_group, beta2, D and beta3 it gives,
the ring integrated dispersion D_int and the ring_dispersion monitor with its result; host numpy only."""
# Method (em_modes help 'dispersion'): the main solve gives beta(omega); the modes are followed by mode_overlap to omega
# (1 + s h), s = +-1, +-2 (cross_section_modes.mode_step_betas on Yee cells, tracked_betas of full solves on
# triangles), the materials re-evaluated at each omega (pole chi, sigma_e: material dispersion included), and the
# central differences of Re beta in omega (step d = h omega):
#   beta1 = (8 (b1 - b-1) - (b2 - b-2)) / (12 d)               fourth order, error ~ d^4 beta^(5) / 30
#   beta2 = (-b2 + 16 b1 - 30 b0 + 16 b-1 - b-2) / (12 d^2)     fourth order, error ~ d^4 beta^(6) / 90
#   beta3 = (b2 - 2 b1 + 2 b-1 - b-2) / (2 d^3)                 second order, error ~ d^2 beta^(5) / 4
# Round-off: a beta error e (the main solve keeps |d beta^2| <= 1e-10 |beta^2 - shift|: e ~ 1e-11 beta; the stencil
# solves run at machine precision or the PML floor 1e-12) enters beta2 as up to ~5 e / d^2 and beta3 as ~3 e / d^3; the
# truncation falls as h^4 (h^2 for beta3). For beta2 omega^2 / beta ~ 5e-3 (bulk silica at 1.55 um) h = 1e-2 balances
# them near a few 1e-5 relative; strongly guiding wires (~0.1) are better. Larger h risks losing a mode near cutoff or
# an anticrossing (tracking below overlap 0.9: NaN and a run-log warning), smaller h amplifies round-off as 1 / h^2.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0

DISPERSION_STEP_MULTIPLES = (1, -1, 2, -2)   # stencil offsets in units of the relative step h (0 = the main solve)
DEFAULT_DISPERSION_STEP = 1e-2
DISPERSION_STEP_LIMITS = (1e-6, 0.2)         # inclusive range the stencil computes with (omega (1 - 2 h) well above 0)
DISPERSION_STEP_SOFT_LIMITS = (1e-4, 0.05)   # range of the em_modes dispersion_step unless model_check is 'warning'
DISPERSION_STEP_CONSEQUENCE = (
    'the stencil runs with this step. Below 1e-4 the round-off of beta2 (as 1 / h^2) and beta3 (as 1 / h^3) can exceed '
    'the value; above 0.05 the truncation error (as h^4, beta3 as h^2) grows, and a mode that changes too much between '
    'the frequencies is lost (NaN with a warning)')
PS_PER_NM_KM = 1e6                           # D [s/m^2] -> ps/(nm km): 1e12 ps/s / (1e9 nm/m x 1e-3 km/m)
_DISPERSION_LOST = 'n_group, beta2, beta3 NaN'


def dispersion_steps(relative_step) -> tuple:
    """Relative omega offsets (s h for s in DISPERSION_STEP_MULTIPLES) of the stencil solves; ValueError outside
    DISPERSION_STEP_LIMITS."""
    step = float(relative_step)
    low, high = DISPERSION_STEP_LIMITS
    if not (math.isfinite(step) and low <= step <= high):
        raise ValueError(f'dispersion step must be in [{low:g}, {high:g}] (relative to omega), got {relative_step!r}')
    return tuple(multiple * step for multiple in DISPERSION_STEP_MULTIPLES)


def dispersion_lost_text() -> str:
    """Ending of the run-log warning of a mode not followed to a stencil frequency."""
    return _DISPERSION_LOST


@dataclass(frozen=True)
class ModeDispersion:
    """Dispersion of one mode at omega [rad/s]: beta = Re beta [1/m], beta1 = d beta / d omega [s/m], beta2 [s^2/m],
    beta3 [s^3/m] (NaN where the mode was lost at a stencil frequency); n_group_complex = C0 d beta / d omega of the
    complex beta (the mode's n_group)."""
    omega: float
    beta: float
    beta1: float
    beta2: float
    beta3: float
    n_group_complex: complex

    @property
    def n_group(self) -> float:
        """C0 beta1 [1]."""
        return C0 * self.beta1

    @property
    def dispersion_parameter(self) -> float:
        """D = -(2 pi C0 / lambda^2) beta2 = -(omega^2 / (2 pi C0)) beta2 in ps/(nm km) (> 0 anomalous)."""
        return -(self.omega ** 2 / (2.0 * math.pi * C0)) * self.beta2 * PS_PER_NM_KM


def stencil_dispersion(beta0, betas, omega, relative_step) -> ModeDispersion:
    """ModeDispersion from the centre beta0 and the stencil betas ordered as DISPERSION_STEP_MULTIPLES (complex, at
    omega (1 + s h)); the derivatives are those of Re beta (the n_group_complex of complex beta); NaN propagates."""
    omega = float(omega)
    step = float(omega * relative_step)
    values = dict(zip(DISPERSION_STEP_MULTIPLES, (complex(beta) for beta in betas)))
    if set(values) != set(DISPERSION_STEP_MULTIPLES):
        raise ValueError(f'stencil_dispersion needs {len(DISPERSION_STEP_MULTIPLES)} betas, got {len(betas)}')
    centre = complex(beta0)
    first = (8.0 * (values[1] - values[-1]) - (values[2] - values[-2])) / (12.0 * step)
    second = (-values[2] + 16.0 * values[1] - 30.0 * centre + 16.0 * values[-1] - values[-2]) / (12.0 * step ** 2)
    third = (values[2] - 2.0 * values[1] + 2.0 * values[-1] - values[-2]) / (2.0 * step ** 3)
    return ModeDispersion(omega=omega, beta=centre.real, beta1=first.real, beta2=second.real, beta3=third.real,
                          n_group_complex=complex(C0 * first))


def modes_with_dispersion(modes, omega, relative_step, step_betas):
    """(copies of modes with n_group from the stencil, [ModeDispersion per mode]) of the stencil betas per step
    (step_betas[s][m], steps in DISPERSION_STEP_MULTIPLES order); the modes are frozen dataclasses with n_group."""
    from dataclasses import replace
    dispersions = [stencil_dispersion(mode.beta, [betas[index] for betas in step_betas], omega, relative_step)
                   for index, mode in enumerate(modes)]
    return ([replace(mode, n_group=dispersion.n_group_complex) for mode, dispersion in zip(modes, dispersions)],
            dispersions)


def bulk_dispersion(eps_derivatives, omega):
    """(beta, beta1, beta2, beta3) of a plane wave beta = (omega / C0) n(omega) in a medium of eps(omega) given as
    (eps, eps', eps'', eps''') [eps', ... per rad/s^k], real and positive eps: n' = eps' / (2 n), n'' = (eps'' - 2
    n'^2) / (2 n), n''' = (eps''' - 6 n' n'') / (2 n), beta_k = (k n^(k-1) + omega n^(k)) / C0 (self-test reference)."""
    eps, d1, d2, d3 = (float(value) for value in eps_derivatives)
    n = math.sqrt(eps)
    n1 = d1 / (2.0 * n)
    n2 = (d2 - 2.0 * n1 ** 2) / (2.0 * n)
    n3 = (d3 - 6.0 * n1 * n2) / (2.0 * n)
    omega = float(omega)
    return (omega * n / C0, (n + omega * n1) / C0, (2.0 * n1 + omega * n2) / C0, (3.0 * n2 + omega * n3) / C0)


def lorentz_eps_derivatives(background, poles, omega):
    """(eps, eps', eps'', eps''') of background + sum delta_eps w0^2 / (w0^2 - omega^2) (lossless Lorentz poles
    (delta_eps, omega_0); a Sellmeier term B lambda^2 / (lambda^2 - C) is the pole (B, 2 pi C0 / sqrt(C))) at omega."""
    omega = float(omega)
    total = [float(background), 0.0, 0.0, 0.0]
    for delta_eps, omega_0 in poles:
        strength = float(delta_eps) * float(omega_0) ** 2
        denominator = float(omega_0) ** 2 - omega ** 2
        total[0] += strength / denominator
        total[1] += strength * 2.0 * omega / denominator ** 2
        total[2] += strength * (2.0 / denominator ** 2 + 8.0 * omega ** 2 / denominator ** 3)
        total[3] += strength * (24.0 * omega / denominator ** 3 + 48.0 * omega ** 3 / denominator ** 4)
    return tuple(total)


# ---- ring integrated dispersion ----
@dataclass(frozen=True)
class RingDispersion:
    """Taylor coefficients of the ring resonances omega_mu = omega_0 + D1 mu + D2 mu^2 / 2 + D3 mu^3 / 6 [rad/s] around
    the solve frequency omega_0 (mu = relative azimuthal mode number) of a ring of radius R [m] whose mode has
    azimuthal propagation constant nu = beta R (azimuthal_order, not rounded)."""
    omega: float
    radius: float
    azimuthal_order: float
    d1: float
    d2: float
    d3: float

    def integrated(self, mu):
        """D_int(mu) = omega_mu - omega_0 - D1 mu = D2 mu^2 / 2 + D3 mu^3 / 6 [rad/s] (float64 array)."""
        mu = np.asarray(mu, dtype=np.float64)
        return 0.5 * self.d2 * mu ** 2 + self.d3 * mu ** 3 / 6.0


def ring_dispersion(dispersion, radius) -> RingDispersion:
    """RingDispersion of a ModeDispersion on a ring of radius [m]: the inverse of mu(omega) = R beta(omega): D1 = 1 / (R
    beta1), D2 = -beta2 / (R^2 beta1^3), D3 = (3 beta2^2 - beta1 beta3) / (R^3 beta1^5); ValueError for R <= 0."""
    radius = float(radius)
    if not (math.isfinite(radius) and radius > 0.0):
        raise ValueError(f'ring radius must be finite and > 0 [m], got {radius!r}')
    beta1, beta2, beta3 = dispersion.beta1, dispersion.beta2, dispersion.beta3
    return RingDispersion(omega=dispersion.omega, radius=radius, azimuthal_order=dispersion.beta * radius,
                          d1=1.0 / (radius * beta1), d2=-beta2 / (radius ** 2 * beta1 ** 3),
                          d3=(3.0 * beta2 ** 2 - beta1 * beta3) / (radius ** 3 * beta1 ** 5))


class RingDispersionMonitor:
    """Ring Taylor coefficients of mode `mode_number` (rank of the last solve, no tracking) on a ring of ring_radius
    [m] (None: |bend_radius| of the physics) for relative mode numbers -mu_max..mu_max."""

    def __init__(self, mode_number=1, ring_radius=None, mu_max=50):
        if int(mode_number) != mode_number or int(mode_number) < 1:
            raise ValueError(f'ring_dispersion mode_number must be an integer >= 1, got {mode_number!r}')
        if int(mu_max) != mu_max or int(mu_max) < 1:
            raise ValueError(f'ring_dispersion mu_max must be an integer >= 1, got {mu_max!r}')
        self.mode_number = int(mode_number)
        self.ring_radius = None if ring_radius is None else float(ring_radius)
        self.mu_max = int(mu_max)
        self.ring = None        # RingDispersion of the last solve (None: mode not found)
        self.omega = None
        self.n_eff = math.nan

    def record(self, physics):
        """Coefficients of the last solve; ValueError without the physics' dispersion setting or a radius."""
        dispersions = getattr(physics, 'mode_dispersions', None)
        if not getattr(physics, 'dispersion_step', None) or dispersions is None:
            raise ValueError("ring_dispersion needs the em_modes setting 'dispersion' (the stencil solves give beta1 - "
                             'beta3)')
        radius = self.ring_radius
        if radius is None:
            bend = getattr(physics, 'bend', None)
            if bend is None:
                raise ValueError('ring_dispersion of a straight guide needs ring_radius (or a bend_radius)')
            radius = abs(float(bend[0]))
        self.omega = physics.solved_omega
        if self.mode_number > len(physics.modes):
            self.ring, self.n_eff = None, math.nan
            return
        self.n_eff = complex(physics.modes[self.mode_number - 1].n_eff).real
        self.ring = ring_dispersion(dispersions[self.mode_number - 1], radius)


def ring_dispersion_result(monitor) -> dict:
    """'xy' of a RingDispersionMonitor: x = mu (-mu_max..mu_max), series d_int = D_int / (2 pi) [Hz] and frequency =
    omega_mu / (2 pi) [Hz]; extras fsr = D1 / (2 pi), d2, d3 (/ 2 pi) [Hz], azimuthal_order, ring_radius [m],
    frequency_0 [Hz], wavelength [m], n_eff, mode_number (NaN series when the mode was not found); ValueError before a
    solve."""
    if monitor.omega is None:
        raise ValueError('not solved yet: ring_dispersion has no solve (run a mode_analysis or frequency_domain study)')
    mu = np.arange(-monitor.mu_max, monitor.mu_max + 1, dtype=np.float64)
    ring = monitor.ring
    two_pi = 2.0 * math.pi
    if ring is None:
        nan = np.full(mu.shape, math.nan)
        d_int, frequency = nan, nan.copy()
        fsr = d2 = d3 = order = radius = math.nan
    else:
        d_int = ring.integrated(mu) / two_pi
        frequency = (ring.omega + ring.d1 * mu) / two_pi + d_int
        fsr, d2, d3 = ring.d1 / two_pi, ring.d2 / two_pi, ring.d3 / two_pi
        order, radius = ring.azimuthal_order, ring.radius
    return {'kind': 'xy', 'x': mu, 'x_label': 'Relative mode number', 'x_unit': '1',
            'y_label': 'Integrated dispersion', 'series': {'d_int': d_int, 'frequency': frequency},
            'series_units': {'d_int': 'Hz', 'frequency': 'Hz'}, 'fsr': float(fsr), 'd2': float(d2), 'd3': float(d3),
            'azimuthal_order': float(order), 'ring_radius': float(radius),
            'frequency_0': float(monitor.omega / two_pi), 'wavelength': float(two_pi * C0 / monitor.omega),
            'n_eff': float(monitor.n_eff), 'mode_number': monitor.mode_number}
