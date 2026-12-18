"""Saturating materials in the time-harmonic magnetic types (magnetic_fields_ac on tensor and triangle meshes,
magnetic_fields_ac_3d), shared by their solvers: the setting ac_nonlinearity, the differential reluctivity tensor of a
small-signal solve about a static bias, the effective reluctivity of the 'effective_curve' fixed point and the bias
binding (numpy only, host arrays; no cupy).

Small signal ('small_signal'): the alternating field b rides on the static field B0 of another physics (the bias:
magnetostatics on the same triangles, magnetostatics_3d on the same tetrahedra), so H(B0 + b) = H0 + nu_d b with the
differential reluctivity tensor nu_d = dH/dB at B0 = nu_par e e^T + nu_perp (I - e e^T), e = B0 / |B0|, nu_par =
d|H| / d|B| (the slope of the curve) and nu_perp = |H| / |B| (the secant: B turned at fixed |B| turns H with it);
equivalently mu_d = mu_par e e^T + mu_perp (I - e e^T), mu_par = dB/dH, mu_perp = B / H. It is the Newton tangent of
the static problem, taken per element at the bias element's mean B (its magnitude B_rms on tetrahedra, as their
saturation loop reads it). Linear elements keep 1 / (mu0 mu_dc); a remanent magnet (linear in every static solver)
keeps its recoil permeability mu_dc.

Effective curve ('effective_curve'): every saturating element takes the isotropic nu_eff = H0 / B1, where B1 is the
fundamental (first Fourier sine coefficient) of B(H0 sin(omega t)) on its anhysteretic curve, at the H0 for which
B1 equals the element's peak flux density B_p (the describing function of the curve under a sinusoidal H). B_p =
sqrt(mean over the element's points of max_t |B(t)|^2) (core_loss.peak_flux_density: the major semi-axis of an
elliptical field). A fixed point on ln nu_eff (core.damped_iteration, Anderson-mixed). Below the knee nu_eff -> 1 /
(mu0 mu_dc); deep in saturation B1 -> mu0 H0 + 4 J_s / pi (Frohlich-Kennelly: the fundamental of a square
polarisation). The harmonics of B are not modelled (no harmonic balance): energy and losses are the fundamental's.

Losses with either option: mu_dc_loss enters as the element's loss tangent mu_dc_loss / mu_dc, nu = nu_real / (1 - j
mu_dc_loss / mu_dc) (the linear 1 / (mu0 (mu_dc - j mu_dc_loss)) where nu_real = 1 / (mu0 mu_dc))."""
import math

import numpy as np

from ...core.constants import MU0
from ...core.damped_iteration import DampedIteration, DampingSettings
from .saturation import ANDERSON_DEPTH, refuse_curve_conflicts

NO_NONLINEARITY = 'none'
EFFECTIVE_CURVE = 'effective_curve'
SMALL_SIGNAL = 'small_signal'
AC_NONLINEARITIES = (NO_NONLINEARITY, EFFECTIVE_CURVE, SMALL_SIGNAL)
_SERIES_LIMIT = 1e-2        # x = a H0 below which the Frohlich fundamental is its 5-term series (error ~x^6)
_ATAN_SERIES_LIMIT = 1e-4   # u below which atan(u) / u and atanh(u) / u are their series (error ~u^6)
_BISECTION_STEPS = 48       # halvings of the log-H0 bracket [ln(B / (mu0 mu_dc)), ln(B / mu0)]: < 1e-13 relative
TABLE_POINTS = 4096         # log-spaced H0 of a B-H table's inverse fundamental (log-log interpolation, ~1e-6)
_TABLE_REACH = 1e4          # the table grid runs from the first node's H to this x the last node's H


# ---- small signal ----
def reluctivity_pairs(flux, secant, differential) -> np.ndarray:
    """float64 pair entries of nu I + (nu_d - nu) e e^T, e = flux / |flux| (e = 0, so nu I, where flux = 0): flux (k, 2)
    -> (k, 3) (xx, yy, xy); flux (k, 3) -> (k, 6) (xx, yy, zz, xy, xz, yz); secant nu and differential nu_d (k,)
    [m/H]."""
    flux = np.asarray(flux, dtype=np.float64)
    if flux.ndim != 2 or flux.shape[1] not in (2, 3):
        raise ValueError(f'reluctivity_pairs: flux must be (k, 2) or (k, 3), got {flux.shape}')
    magnitude = np.sqrt(np.sum(flux * flux, axis=1))
    direction = flux / np.where(magnitude > 0.0, magnitude, 1.0)[:, None]
    secant = np.asarray(secant, dtype=np.float64)
    excess = np.asarray(differential, dtype=np.float64) - secant
    if flux.shape[1] == 2:
        x, y = direction.T
        return np.stack([secant + excess * x * x, secant + excess * y * y, excess * x * y], axis=1)
    x, y, z = direction.T
    return np.stack([secant + excess * x * x, secant + excess * y * y, secant + excess * z * z,
                     excess * x * y, excess * x * z, excess * y * z], axis=1)


def loss_factor(permeability, loss) -> np.ndarray:
    """Complex 1 / (1 - j mu_dc_loss / mu_dc) per item: nu = nu_real x this (the loss tangent kept on a nonlinear
    nu_real)."""
    return 1.0 / (1.0 - 1j * np.asarray(loss, dtype=np.float64) / np.asarray(permeability, dtype=np.float64))


def bind_bias_source(solver, physics_by_name, components):
    """(bias solver, elements (k,) int64, flux (k, components) [T], pairs (k, 3 or 6) [m/H]) of solver.bias_physics
    (model.solver_hooks.MagneticBiasSource, on the solver's own domain); ValueError / TypeError naming the problem."""
    from ...model.solver_hooks import MagneticBiasSource   # lazy: no model import at solver import time
    name = solver.bias_physics
    label = solver._label()
    bias = physics_by_name.get(name)
    if bias is None:
        raise ValueError(f"{label}: bias_physics '{name}' is not a physics of this model")
    if not isinstance(bias, MagneticBiasSource):
        raise TypeError(f"{label}: bias_physics '{name}' ({type(bias).__name__}) provides no static magnetic bias "
                        '(magnetostatics on triangles, magnetostatics_3d on tetrahedra)')
    if bias.domain is not solver.domain:
        raise ValueError(f"{label}: bias_physics '{name}' runs on another mesh: the small-signal solve reads its "
                         'element fields, so both must use the same mesh')
    elements, flux, pairs = bias.bias_reluctivity()
    elements = np.asarray(elements, dtype=np.int64).reshape(-1)
    flux = np.asarray(flux, dtype=np.float64)
    pairs = np.asarray(pairs, dtype=np.float64)
    n_pairs = 3 if components == 2 else 6
    if flux.shape != (elements.size, components) or pairs.shape != (elements.size, n_pairs):
        raise ValueError(f"{label}: bias_physics '{name}' returned flux {flux.shape} / pairs {pairs.shape} for "
                         f'{elements.size} elements (expected ({elements.size}, {components}) / ({elements.size}, '
                         f'{n_pairs}))')
    if not np.isfinite(pairs).all():
        raise ValueError(f"{label}: bias_physics '{name}' gave a non-finite differential reluctivity")
    if elements.size and (np.any(np.diff(elements) <= 0) or elements[0] < 0):
        raise ValueError(f"{label}: bias_physics '{name}' returned unsorted or repeated element indices")
    return bias, elements, flux, pairs


def bias_text(label, count, flux) -> str:
    """Log line of a bind: the number of biased elements and their largest |B0|."""
    largest = float(np.sqrt(np.max(np.sum(flux * flux, axis=1)))) if count else 0.0
    return (f'small-signal solve about {label}: {count:,} saturating elements take the differential permeability '
            f'(largest bias |B| {largest:.3g} T)')


# ---- effective curve: the fundamental of B under a sinusoidal H ----
def _ratio_integral(x) -> np.ndarray:
    """K(x) = int_0^(pi/2) dtheta / (1 + x sin(theta)) for x > 0: 2 / (1 + x) f(u), u = sqrt(|x - 1| / (x + 1)), f =
    atan(u) / u for x < 1, atanh(u) / u for x > 1 (both 1 at u = 0), stable through x = 1."""
    u = np.sqrt(np.abs(x - 1.0) / (x + 1.0))
    small = u < _ATAN_SERIES_LIMIT
    safe = np.where(small, 0.5, u)
    below = x < 1.0
    exact = np.where(below, np.arctan(safe), np.arctanh(np.minimum(safe, 1.0 - 1e-16))) / safe
    series = 1.0 + np.where(below, -1.0, 1.0) * u * u / 3.0 + u ** 4 / 5.0
    return 2.0 / (1.0 + x) * np.where(small, series, exact)


def frohlich_fundamental(x) -> np.ndarray:
    """g(x) = (4 / pi) int_0^(pi/2) x s^2 / (1 + x s) dtheta, s = sin(theta), x = a H0 >= 0: the fundamental of the
    Frohlich-Kennelly polarisation per J_s under H = H0 s. Closed form (4 / pi) (1 - (pi / 2 - K(x)) / x); below x =
    1e-2 the series x - 8 x^2 / (3 pi) + 3 x^3 / 4 - 32 x^4 / (15 pi) + 5 x^5 / 8. g ~ x at small x, -> 4 / pi."""
    x = np.asarray(x, dtype=np.float64)
    small = x < _SERIES_LIMIT
    series = x * (1.0 - x * (8.0 / (3.0 * math.pi) - x * (0.75 - x * (32.0 / (15.0 * math.pi) - 0.625 * x))))
    safe = np.where(small, 1.0, x)
    closed = (4.0 / math.pi) * (1.0 - (0.5 * math.pi - _ratio_integral(safe)) / safe)
    return np.where(small, series, closed)


def frohlich_flux(field, permeability, polarization) -> np.ndarray:
    """Fundamental B1 [T] of B(H) = mu0 H + J_s a H / (1 + a H), a = mu0 (mu_dc - 1) / J_s, under H0 sin(theta), H0 =
    field >= 0 [A/m] (mu_dc > 1, J_s > 0 per item)."""
    slope = MU0 * (np.asarray(permeability, dtype=np.float64) - 1.0) / polarization
    return MU0 * field + polarization * frohlich_fundamental(slope * field)


def frohlich_effective_reluctivity(peak, permeability, polarization) -> np.ndarray:
    """nu_eff = H0 / B_p [m/H] with frohlich_flux(H0) = B_p = peak >= 0 (bisection on ln H0 inside [B_p / (mu0 mu_dc),
    B_p / mu0], where B1 / H0 runs from mu0 mu_dc down to mu0); 1 / (mu0 mu_dc) at B_p = 0."""
    peak = np.asarray(peak, dtype=np.float64)
    permeability = np.asarray(permeability, dtype=np.float64)
    positive = peak > 0.0
    target = np.where(positive, peak, 1.0)
    low = np.log(target / (MU0 * permeability))
    high = np.log(target / MU0)
    for _ in range(_BISECTION_STEPS):
        middle = 0.5 * (low + high)
        below = frohlich_flux(np.exp(middle), permeability, polarization) < target
        low = np.where(below, middle, low)
        high = np.where(below, high, middle)
    return np.where(positive, np.exp(0.5 * (low + high)) / target, 1.0 / (MU0 * permeability))


def table_flux(field, curve) -> np.ndarray:
    """Fundamental B1 [T] of a saturation.BHCurve (host numpy arrays) under H0 sin(theta) for H0 = field (n,) >= 0
    [A/m], exact per segment (B = c_k + m_k H between the nodes, B_n + mu0 (H - H_n) beyond the last):
    int (c + m H0 s) s dtheta = c [-cos] + m H0 [theta - sin cos] / 2 between the angles asin(H_k / H0)."""
    field = np.asarray(field, dtype=np.float64).reshape(-1)
    nodes_h = np.asarray(curve.field_strength, dtype=np.float64)
    nodes_b = np.asarray(curve.flux_density, dtype=np.float64)
    slopes = np.append(np.diff(nodes_b) / np.diff(nodes_h), MU0)   # segment k from node k (last: beyond the table)
    offsets = nodes_b - slopes * nodes_h
    safe = np.where(field > 0.0, field, 1.0)
    start = np.clip(nodes_h[None, :] / safe[:, None], 0.0, 1.0)          # sin of the segment's first angle
    end = np.concatenate((start[:, 1:], np.ones((field.size, 1))), axis=1)

    def primitives(sine):
        cosine = np.sqrt(1.0 - sine * sine)
        return -cosine, np.arcsin(sine) - sine * cosine

    first_cos, first_arc = primitives(start)
    last_cos, last_arc = primitives(end)
    total = (offsets * (last_cos - first_cos)).sum(axis=1) + 0.5 * safe * (slopes * (last_arc - first_arc)).sum(axis=1)
    return np.where(field > 0.0, (4.0 / math.pi) * total, 0.0)


class EffectiveTable:
    """Inverse fundamental of one B-H table: B1 on a log-spaced H0 grid from the first node's H (below it B is linear:
    B1 = H0 / nu_initial exactly) to _TABLE_REACH x the last node's; reluctivity(peak) = H0 / B_p at B1(H0) = B_p by
    log-log interpolation (above the grid H0 = H_top + (B_p - B1_top) / mu0, the slope there)."""

    def __init__(self, curve):
        nodes_h = np.asarray(curve.field_strength, dtype=np.float64)
        self.field = np.geomspace(nodes_h[1], _TABLE_REACH * nodes_h[-1], TABLE_POINTS)
        self.flux = table_flux(self.field, curve)
        if not (np.isfinite(self.flux).all() and (np.diff(self.flux) > 0.0).all()):
            raise ValueError('bh_curve: the fundamental of the table is not strictly increasing (a degenerate table)')
        self.initial = float(curve.initial_reluctivity)
        # largest B1 / (mu0 H0) (the scaled inverse's bracket: tables often start convex, above the initial value)
        self._largest_permeability = max(1.0 / (MU0 * self.initial), float(np.max(self.flux / (MU0 * self.field))))
        self._log_field = np.log(self.field)
        self._log_flux = np.log(self.flux)

    def reluctivity(self, peak, scale=None) -> np.ndarray:
        """nu_eff at the peaks B_p; scale (per peak, None = 1): the Curie law's magnetisation scale s, B1_s(H0) = mu0
        H0 + s (B1(H0) - mu0 H0) (linear in the curve), inverted by bisection on ln H0 (table_fundamental below)."""
        peak = np.asarray(peak, dtype=np.float64)
        positive = peak > 0.0
        target = np.where(positive, peak, 1.0)
        if scale is not None:
            scale = np.broadcast_to(np.asarray(scale, dtype=np.float64), peak.shape)
            initial = 1.0 / (MU0 + scale * (1.0 / self.initial - MU0))
            low = np.log(target / (MU0 * (1.0 + scale * (self._largest_permeability - 1.0))))
            high = np.log(target / MU0)
            for _ in range(_BISECTION_STEPS):
                middle = 0.5 * (low + high)
                field = np.exp(middle)
                below = MU0 * field + scale * (self.fundamental(field) - MU0 * field) < target
                low = np.where(below, middle, low)
                high = np.where(below, high, middle)
            return np.where(positive, np.exp(0.5 * (low + high)) / target, initial)
        field = np.exp(np.interp(np.log(target), self._log_flux, self._log_field))
        field = np.where(target < self.flux[0], target * self.initial, field)
        field = np.where(target > self.flux[-1], self.field[-1] + (target - self.flux[-1]) / MU0, field)
        return np.where(positive, field / target, self.initial)

    def fundamental(self, field) -> np.ndarray:
        """B1 [T] at H0 = field (> 0) from the grid: H0 / nu_initial below it, log-log interpolation on it, B1_top + mu0
        (H0 - H_top) above it."""
        flux = np.exp(np.interp(np.log(field), self._log_field, self._log_flux))
        flux = np.where(field < self.field[0], field / self.initial, flux)
        return np.where(field > self.field[-1], self.flux[-1] + MU0 * (field - self.field[-1]), flux)


class EffectiveCurves:
    """The saturating items (window cells / elements, int64 (k,) ascending) of an 'effective_curve' solve: per item
    mu_dc (loss tangent and the Frohlich-Kennelly curve), J_s (0 on table items), the index of its EffectiveTable
    (-1: the J_s curve) and the table magnetisation scale (the Curie law; None = 1 everywhere)."""

    def __init__(self, items, permeability, polarization, tables, table_index, scale=None):
        self.items = np.asarray(items, dtype=np.int64)
        self.permeability = np.asarray(permeability, dtype=np.float64)
        self.polarization = np.asarray(polarization, dtype=np.float64)
        self.tables = tuple(tables)
        self.table_index = np.asarray(table_index, dtype=np.int64)
        self.scale = None if scale is None else np.asarray(scale, dtype=np.float64).reshape(-1)
        self._frohlich = np.flatnonzero(self.table_index < 0)

    @property
    def size(self) -> int:
        return int(self.items.size)

    def reluctivity(self, peak) -> np.ndarray:
        """nu_eff (k,) [m/H] at the items' peak flux densities B_p (k,) [T]."""
        peak = np.asarray(peak, dtype=np.float64)
        values = np.empty(self.size)
        rows = self._frohlich
        values[rows] = frohlich_effective_reluctivity(peak[rows], self.permeability[rows], self.polarization[rows])
        for index, table in enumerate(self.tables):
            rows = np.flatnonzero(self.table_index == index)
            values[rows] = table.reluctivity(peak[rows], None if self.scale is None else self.scale[rows])
        return values

    def initial_log_reluctivity(self) -> np.ndarray:
        """ln nu_eff at B_p = 0: the loop's first state."""
        return np.log(self.reluctivity(np.zeros(self.size)))

    def same_items(self, other) -> bool:
        return other is not None and np.array_equal(self.items, other.items)


def effective_curves(window, permeability, polarization, curve_masks, curves, label, item, scale=None):
    """EffectiveCurves of the window items (bool (n,)) with J_s > 0 and mu_dc > 1 (polarization (n,) or None) or under a
    B-H table (curve_masks: bool (n,) host masks of curves, saturation.BHCurve with host arrays; later wins), None
    when none saturates. permeability (n, d) mu_dc per axis: a J_s item with differing axes, a table item with J_s >
    0, or a table that bh_curve accepted but whose fundamental degenerates raise. scale: (n,) table magnetisation
    scale of the Curie law (the magnetization_scale array; None without it)."""
    permeability = np.asarray(permeability, dtype=np.float64)
    saturating = np.zeros(window.shape, dtype=bool)
    if polarization is not None:
        polarization = np.asarray(polarization, dtype=np.float64)
        saturating = window & (polarization > 0.0) & (permeability[:, 0] > 1.0)
        if (saturating & (np.abs(permeability - permeability[:, :1]) > 1e-12 * permeability[:, :1]).any(axis=1)).any():
            raise ValueError(f'{label}: saturation_polarization needs an isotropic mu_dc (the curve has one '
                             'permeability): give one mu_dc for the saturating material')
    table_index = np.full(window.shape, -1, dtype=np.int64)
    for index, mask in enumerate(curve_masks):
        mask = np.asarray(mask, dtype=bool) & window
        refuse_curve_conflicts(label, item, curve_and_polarization=bool((mask & saturating).any()))
        table_index[mask] = index
    items = np.flatnonzero(saturating | (table_index >= 0))
    if items.size == 0:
        return None
    polarization_items = (np.zeros(items.size) if polarization is None
                          else np.where(table_index[items] >= 0, 0.0, polarization[items]))
    return EffectiveCurves(items, permeability[items, 0], polarization_items,
                           [EffectiveTable(curve) for curve in curves], table_index[items],
                           None if scale is None else np.asarray(scale, dtype=np.float64).reshape(-1)[items])


def effective_iteration(label, physics, tolerance, max_iterations, relaxation) -> DampedIteration:
    """The 'effective_curve' fixed point on ln nu_eff: Anderson mixing of ANDERSON_DEPTH iterates at the relaxation."""
    return DampedIteration(DampingSettings(float(tolerance), int(max_iterations), float(relaxation),
                                           anderson_depth=ANDERSON_DEPTH),
                           label=label, physics=physics,
                           task='finding the effective permeability of the saturating materials in the alternating '
                                'field',
                           quantity='largest change of ln(effective reluctivity) between iterations')


def run_effective_loop(solver, state, propose) -> bool:
    """solver.picard.run on ln nu_eff (scale 1: relative changes); an unconverged loop appends its warning to
    solver.runtime_warnings (the studies log it) and keeps the damped state. Returns converged."""
    picard = solver.picard
    converged = picard.run(state, propose, 1.0)
    if not converged:
        solver.runtime_warnings.append(picard.last_warning)
    return converged


def check_settings(label, nonlinearity, bias_physics) -> str:
    """The checked nonlinearity: one of AC_NONLINEARITIES; 'small_signal' needs a bias_physics name."""
    if nonlinearity not in AC_NONLINEARITIES:
        raise ValueError(f"{label}: ac_nonlinearity must be one of {', '.join(AC_NONLINEARITIES)}, got "
                         f'{nonlinearity!r}')
    if nonlinearity == SMALL_SIGNAL and not bias_physics:
        raise ValueError(f"{label}: ac_nonlinearity 'small_signal' needs bias_physics (the static magnetic physics "
                         'to linearise about)')
    return nonlinearity
