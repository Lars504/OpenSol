"""Implicit updates of the inelastic laws of constitutive.LAWS with a scalar equation per quadrature point that needs a
safeguarded solve: Anand viscoplasticity (anand_increments), J2 plasticity with Voce isotropic hardening and up to three
Armstrong-Frederick back stresses (chaboche_return) and creep increments beyond the reach of the plain Newton iteration
(creep_increments), all on the bracketed Newton iteration falling_root. Host numpy, small strain."""
# Notation: q = sqrt(3/2) |dev sigma| the uniaxial (tensile) von Mises stress, d the increment of the equivalent
# inelastic strain over the step (d eps_in = 3/2 d s / q along the flow direction), q_trial the elastic trial value.
#
# Anand (Brown, Kim, Anand, Int. J. Plasticity 5 (1989) 95): one scalar internal variable s, the deformation resistance
# [Pa], no yield surface. Rate r = A exp(-(Q/R) / T) sinh(xi q / s)^(1/m); ds/dt = h0 |1 - s/s*|^a sign(1 - s/s*) r,
# s* = s_hat (r / A exp(Q/R / T))^n. xi multiplies the stress inside sinh (it is not divided out of s), and q is the
# TENSILE equivalent stress: published solder constants are fits of uniaxial tests in this form (a set fitted to shear
# stress and shear rate must be converted first). Steady state at a constant rate: s = s*, q = s*/xi asinh(z), z = (r /
# A_T)^m, A_T = A exp(-(Q/R)/T).
# Backward Euler with T at the end of the step: with r = d / dt the flow rule gives s explicitly, s_f(d) = q / c, q =
# q_trial - 3 G d, c = asinh(z) / xi, so the update is ONE equation in d, solved in y = ln d (the rate spans tens of
# decades between tiny stresses and fast steps, r ~ q^(1/m)):
#   v(y) = q_trial - 3 G d - c (s_n + h0 d |B|^a sign B) = 0,   B = 1 - s_f / s*(d).
# v > 0 at any d with q >= q_trial / 2 and s_f >= s_n + h0 d, i.e. at ln d = min(ln(q_trial / 6 G), ln(dt A_T) + ln
# sinh(xi q_trial / 2 / (s_n + h0 q_trial / 6 G)) / m); v < 0 at d = q_trial / 3 G (q = 0, B = 1): a rigorous bracket.
# While s hardens, v falls monotonically (one root). While it softens (s > s*) a long step can have several: the one the
# bracket closes on is taken, and a root with dv/dy >= 0 is a failure (step cut).
# Points whose rate cannot change the stress (3 G d <= NEGLIGIBLE_FLOW q_trial) keep s and take d explicitly.
# Tangent: radial return, so symmetric: dev sigma = (q / q_trial) s_trial with dd/dq_trial = -d (dv/dq_trial) /
# (dv/dy), dv/dq_trial = 1 + h0 d a |B|^(a-1) / s*. Strong softening within a step can make dq/dq_trial negative; it is
# cut off at 0 there (a positive semidefinite tangent for the Cholesky factor: Newton converges linearly there).
#
# Chaboche: yield q(s - X) = sigma_y + R(p), R = H p + Q (1 - exp(-b p)) (p the accumulated plastic strain), X = sum
# X_i, dX_i = 2/3 C_i d eps_p - gamma_i X_i dp + (dC_i / C_i) X_i. Kept state: the back strains a_i = 3 X_i / (2 C_i),
# d a_i = d eps_p - gamma_i a_i dp, so the last term, needed when C_i follows the temperature, is exact and a closed
# temperature cycle leaves no spurious back stress. Backward Euler: a_i = w_i (a_i,n + d eps_p), w_i = 1 / (1 + gamma_i
# dp); s - X is parallel to xi(dp) = s_trial - sum 2/3 C_i w_i a_i,n (unit tensor n), and
#   g(dp) = sqrt(3/2) |xi| - (3 G + sum C_i w_i) dp - sigma_y - R(p_n + dp) = 0, falling with g' <= -3 G - R' because
# gamma_i sqrt(2/3) |a_i| <= 1 (the update keeps this): one root.
# Exact tangent (D = -g', q_xi = sqrt(3/2) |xi|, theta = 1 - 3 G dp / q_xi, v = sum 2/3 C_i gamma_i w_i^2 a_i,n, v' =
# its part normal to n): K 1 (x) 1 + 2 G theta I_dev + 2 G (1 - theta - 3 G / D) n (x) n - 2 G (3 G dp / (|xi| D))
# v' (x) n.
# The last term is unsymmetric and vanishes while the back stress stays parallel to the flow. The solvers factorise
# symmetric matrices, so its symmetric part is returned. For non-negative constants that tangent is positive definite
# (H' = D - 3 G, V = sqrt(3/2) |v'|: V^2 <= 2 H' sum C_i w_i^2, hence the off-diagonal term is at most sqrt((1 -
# theta) / 2) of the geometric mean of the diagonal), and Newton converges, linearly instead of quadratically where the
# loading turns, with a factor of at most sqrt((1 - theta) / (1 + theta)) < 1.
# Work int sigma : d eps_p: R exactly, the back stresses by the trapezoidal rule at the end-of-step C_i.
import math

import numpy as np

ROOT_MAX_ITERATIONS = 150
LOG_TOLERANCE = 1e-10          # last Newton change of ln d (stress error < 3 G d x this even at an extreme step)
STRAIN_TOLERANCE = 1e-12       # last Newton change of dp over its upper bound
NEGLIGIBLE_FLOW = 1e-14        # 3 G d / q_trial below which a step does not flow
YIELD_TOLERANCE = 1e-12        # overstress / yield stress of an elastic point (as the J2 return)
BACK_STRESSES = 3


def falling_root(function, low, high, start, tolerance, label):
    """(N,) roots x of a function with value > 0 at low and <= 0 at high: function(x) -> (value, slope). Newton steps,
    replaced by a bisection of the bracket where one leaves it or is longer than half the step before.
    FloatingPointError after ROOT_MAX_ITERATIONS."""
    low, high = np.array(low, dtype=np.float64), np.array(high, dtype=np.float64)
    x = np.clip(start, low, high)
    previous = high - low
    for _ in range(ROOT_MAX_ITERATIONS):
        value, slope = function(x)
        right = value > 0.0   # the root lies right of x
        low, high = np.where(right, x, low), np.where(right, high, x)
        with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
            step = -value / slope
        falling = np.isfinite(step) & (slope < 0.0)
        settled = falling & (np.abs(step) <= tolerance)
        newton = falling & (x + step > low) & (x + step < high) & (np.abs(step) <= 0.5 * previous)
        step = np.where(settled | newton, step, 0.5 * (low + high) - x)
        previous = np.abs(step)
        x = np.clip(x + step, low, high)
        if np.all(settled | (high - low <= tolerance)):
            return x
    raise FloatingPointError(f'{label}: the implicit update did not converge in {ROOT_MAX_ITERATIONS} iterations')


def log_sinh(value) -> np.ndarray:
    """ln sinh(value) for value >= 0 without overflow (-inf at 0)."""
    with np.errstate(divide='ignore'):
        return value + np.log(-np.expm1(-2.0 * value)) - math.log(2.0)


def arcsinh_exp(exponent) -> tuple:
    """(asinh(z), z / sqrt(1 + z^2)) of z = exp(exponent) without overflow; the second is d asinh(z) / d exponent."""
    small = np.exp(-np.abs(exponent))   # z or 1 / z, whichever is <= 1
    root = np.sqrt(1.0 + small * small)
    above = exponent > 0.0
    return (np.where(above, exponent + np.log1p(root), np.arcsinh(small)),
            np.where(above, 1.0, small) / root)


# ---- creep of the Norton and Garofalo laws ----
def creep_increments(model, q_trial, shear, parameters, time_step) -> tuple:
    """(d, dt df/dq at the end of the step) of the backward-Euler creep increment d = dt f(q_trial - 3 G d), solved in
    ln d with the inverse law q(rate), at (N,) points with q_trial > 0: reaches steps far beyond the stress scale of
    the law (constitutive.creep_rate would overflow there)."""
    coefficient = np.broadcast_to(np.asarray(parameters.creep_coefficient, dtype=np.float64), q_trial.shape)
    exponent = np.asarray(parameters.creep_exponent, dtype=np.float64)
    reference = 1.0 if model == 'norton_creep' else np.asarray(parameters.creep_reference_stress, dtype=np.float64)
    with np.errstate(divide='ignore'):
        origin = np.log(time_step * coefficient)   # ln d at unit base (-inf: no creep at this point)
    creeping = np.isfinite(origin)
    increment, slope = np.zeros(q_trial.shape), np.zeros(q_trial.shape)
    if not creeping.any():
        return increment, slope
    trial, stiffness, origin = q_trial[creeping], 3.0 * shear[creeping], origin[creeping]
    exponent, reference = (np.broadcast_to(value, q_trial.shape)[creeping] for value in (exponent, reference))

    def flow_stress(logarithm):
        """(q, dq / d ln d) of the rate d / dt."""
        ratio = (logarithm - origin) / exponent
        if model == 'norton_creep':
            stress = np.exp(ratio)
            return stress, stress / exponent
        base, growth = arcsinh_exp(ratio)
        return reference * base, reference * growth / exponent

    def residual(logarithm):
        strain = stiffness * np.exp(logarithm)
        stress, growth = flow_stress(logarithm)
        return trial - strain - stress, -strain - growth

    half = 0.5 * trial / reference
    base = np.log(half) if model == 'norton_creep' else log_sinh(half)
    high = np.log(trial / stiffness)
    low = np.minimum(high - math.log(2.0), origin + exponent * base)
    logarithm = falling_root(residual, low, high, high, LOG_TOLERANCE, model)
    increment[creeping] = np.exp(logarithm)
    slope[creeping] = increment[creeping] / flow_stress(logarithm)[1]
    return increment, slope


# ---- Anand viscoplasticity ----
def anand_increments(q_trial, shear, resistance, parameters, temperature, time_step) -> tuple:
    """(d, dd / dq_trial, s) at the end of a step of `time_step` > 0 [s] at the absolute `temperature` [K] from the
    deformation resistance `resistance` [Pa], at (N,) points with q_trial > 0 (header). parameters: anand_s0 ...
    anand_a (numbers; anand_h0 also (N,))."""
    xi, m, h0, s_hat = parameters.anand_xi, parameters.anand_m, parameters.anand_h0, parameters.anand_s_hat
    n, a = parameters.anand_n, parameters.anand_a
    stiffness = 3.0 * shear
    origin = math.log(parameters.anand_rate) + math.log(time_step) - parameters.anand_q_over_r / temperature
    origin = np.broadcast_to(origin, q_trial.shape)   # ln(dt A_T): ln d at z = 1
    high = np.log(q_trial / stiffness)
    explicit = origin + log_sinh(xi * q_trial / resistance) / m   # the rate at the trial stress and s_n
    flowing = explicit > high + math.log(NEGLIGIBLE_FLOW)
    increment, slope, updated = np.exp(np.minimum(explicit, high)), np.zeros(q_trial.shape), resistance.copy()
    if not flowing.any():
        return increment, slope, updated
    trial, stiffness, origin, start = q_trial[flowing], stiffness[flowing], origin[flowing], resistance[flowing]
    high, explicit = high[flowing], explicit[flowing]
    h0 = np.broadcast_to(h0, q_trial.shape)[flowing]

    def terms(logarithm):
        """(c, dc/dy, s from the hardening equation, ds/dy, h0 d a |B|^(a-1) / s*) at y = ln d."""
        strain = np.exp(logarithm)
        ratio = logarithm - origin
        base, growth = arcsinh_exp(m * ratio)
        scale, scale_slope = base / xi, m * growth / xi
        saturation = s_hat * np.exp(n * ratio)
        flow = (trial - stiffness * strain) / scale / saturation          # s_f / s*
        distance = 1.0 - flow
        distance_slope = (stiffness * strain / scale / saturation) + flow * (scale_slope / scale + n)
        sensitivity = h0 * strain * a * np.abs(distance) ** (a - 1.0)
        growth = h0 * strain * np.sign(distance) * np.abs(distance) ** a
        return scale, scale_slope, start + growth, growth + sensitivity * distance_slope, sensitivity / saturation

    def residual(logarithm):
        scale, scale_slope, level, level_slope, _ = terms(logarithm)
        strain = stiffness * np.exp(logarithm)
        return trial - strain - scale * level, -strain - scale_slope * level - scale * level_slope

    bound = log_sinh(0.5 * xi * trial / (start + h0 * trial / (2.0 * stiffness))) / m
    low = np.minimum(high - math.log(2.0), origin + bound)
    logarithm = falling_root(residual, low, high, np.minimum(explicit, high), LOG_TOLERANCE, 'anand')
    _, _, level, _, relief = terms(logarithm)
    fall = residual(logarithm)[1]
    if not (np.all(fall < 0.0) and np.all(level > 0.0)):
        raise FloatingPointError('anand: the step is too long for the softening of the deformation resistance')
    strain = np.exp(logarithm)
    increment[flowing] = strain
    slope[flowing] = np.minimum(-strain * (1.0 + relief) / fall, 1.0 / stiffness)   # cut off: dq / dq_trial >= 0
    updated[flowing] = level
    return increment, slope, updated


# ---- J2 plasticity with Voce and Armstrong-Frederick hardening ----
def _inner(first, second) -> np.ndarray:
    return np.einsum('nij,nij->n', first, second)


def chaboche_return(trial_deviator, shear, parameters, history) -> tuple:
    """Return of (N, 3, 3) trial deviators 2 G dev(eps - eps_p) to the yield surface: (deviator, trial history, None or
    (rows, theta, normal factor, coupling factor, n, v')), the last the tangent data of the yielding points in units of
    2 G (header): theta I_dev + normal n (x) n - coupling / 2 (v' (x) n + n (x) v')."""
    count = len(trial_deviator)
    varying = parameters.varying
    accumulated = history['equivalent_plastic_strain']

    def at(value, rows):
        return np.broadcast_to(np.asarray(value, dtype=np.float64), count)[rows]

    active = [index for index in range(1, BACK_STRESSES + 1)
              if f'kinematic_modulus_{index}' in varying or np.any(getattr(parameters, f'kinematic_modulus_{index}'))]
    everywhere = slice(None)
    relative = trial_deviator
    for index in active:
        modulus = at(getattr(parameters, f'kinematic_modulus_{index}'), everywhere)
        relative = relative - (2.0 / 3.0 * modulus)[:, None, None] * history[f'back_strain_{index}']
    yield_stress = at(parameters.yield_stress, everywhere)
    linear, saturation = (at(getattr(parameters, name), everywhere) for name in ('isotropic_hardening', 'voce_stress'))
    rate = float(parameters.voce_rate)
    radius = yield_stress + linear * accumulated - saturation * np.expm1(-rate * accumulated)
    overstress = np.sqrt(1.5 * _inner(relative, relative)) - radius
    rows = np.flatnonzero(overstress > YIELD_TOLERANCE * yield_stress)
    trial = dict(history)   # the committed arrays are never written: new arrays below
    if not rows.size:
        return trial_deviator, trial, None

    local, stiffness, start = trial_deviator[rows], 3.0 * at(shear, rows), accumulated[rows]
    yield_stress, linear, saturation = yield_stress[rows], linear[rows], saturation[rows]
    terms = [(at(getattr(parameters, f'kinematic_modulus_{index}'), rows),
              float(getattr(parameters, f'kinematic_recovery_{index}')), history[f'back_strain_{index}'][rows])
             for index in active]

    def state(step):
        """(g, g', xi, |xi|, v) at the plastic strain increments `step`."""
        shifted, recovery_flow = local, np.zeros_like(local)
        moduli = moduli_slope = 0.0
        for modulus, recovery, back in terms:
            weight = 1.0 / (1.0 + recovery * step)
            shifted = shifted - (2.0 / 3.0 * modulus * weight)[:, None, None] * back
            recovery_flow = recovery_flow + (2.0 / 3.0 * modulus * recovery * weight * weight)[:, None, None] * back
            moduli = moduli + modulus * weight
            moduli_slope = moduli_slope + modulus * weight * weight
        norm = np.sqrt(_inner(shifted, shifted))
        turning = _inner(shifted, recovery_flow) / np.where(norm > 0.0, norm, 1.0)
        level = start + step
        decay = saturation * np.exp(-rate * level)
        value = (math.sqrt(1.5) * norm - (stiffness + moduli) * step
                 - (yield_stress + linear * level + saturation - decay))
        slope = math.sqrt(1.5) * turning - stiffness - moduli_slope - linear - rate * decay
        return value, slope, shifted, norm, recovery_flow

    high = math.sqrt(1.5) * np.sqrt(_inner(local, local))
    for modulus, _, back in terms:
        high = high + math.sqrt(2.0 / 3.0) * modulus * np.sqrt(_inner(back, back))
    high = high / stiffness
    zero = np.zeros(rows.size)
    step = falling_root(lambda value: state(value)[:2], zero, high, zero, STRAIN_TOLERANCE * high,
                        'chaboche_plasticity')
    _, slope, shifted, norm, recovery_flow = state(step)
    level = start + step
    if not (np.all(yield_stress + linear * level - saturation * np.expm1(-rate * level) > 0.0) and np.all(norm > 0.0)
            and np.all(slope < 0.0)):
        raise FloatingPointError('chaboche_plasticity: the softening has used up the yield stress, or falls faster '
                                 'than 3 G')
    normal = shifted / norm[:, None, None]
    flow = (math.sqrt(1.5) * step)[:, None, None] * normal
    deviator = trial_deviator.copy()
    deviator[rows] = local - (2.0 / 3.0 * stiffness)[:, None, None] * flow
    # int R dp exactly, int X : d eps_p by the trapezoidal rule
    work = (yield_stress + saturation + linear * (start + 0.5 * step)) * step
    if rate > 0.0:
        work = work + saturation * np.exp(-rate * start) * np.expm1(-rate * step) / rate
    else:   # exp(-b p) = 1: no Voce part
        work = work - saturation * step
    for index, (modulus, recovery, back) in zip(active, terms):
        moved = (back + flow) / (1.0 + recovery * step)[:, None, None]
        work = work + modulus / 3.0 * _inner(back + moved, flow)
        name = f'back_strain_{index}'
        trial[name] = history[name].copy()
        trial[name][rows] = moved
    for name, change in (('plastic_strain', flow), ('equivalent_plastic_strain', step), ('inelastic_work', work)):
        trial[name] = history[name].copy()
        trial[name][rows] += change
    fall = -slope
    shrink = stiffness * step / (math.sqrt(1.5) * norm)   # 1 - theta
    turned = recovery_flow - _inner(normal, recovery_flow)[:, None, None] * normal
    return deviator, trial, (rows, 1.0 - shrink, shrink - stiffness / fall, stiffness * step / (norm * fall), normal,
                             turned)
