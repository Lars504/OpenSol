"""The material law `viscoelastic` of constitutive.LAWS (nonlinear solids, time_dependent): small-strain generalised
Maxwell solid (Prony series in shear and bulk) with a time-temperature shift, a glass transition in the thermal
expansion (material_points.MaterialGroup) and a cure that shrinks and stiffens the material (cure.py). Host numpy;
constants, their check, the start of the history and the exact update of a time step."""
# Moduli as in the frequency-domain material (viscoelastic.py): youngs_modulus and poisson_ratio give the RELAXED moduli
# G_0, K_0 and each row (tau_i, G_i, K_i) of relaxation_branches adds a Maxwell branch on top, G(t) = G_0 + sum G_i
# exp(-t / tau_i), K(t) alike, the transform of G*(w) = G_0 + sum G_i j w tau_i / (1 + j w tau_i). At once the material
# answers with G_0 + sum G_i, after a long time (and in a stationary solve: LawStep.relaxed) with G_0.
# Update. xi = int dt / a_T(T(t)) is the reduced time, d xi its increment, x_i = d xi / tau_i. A strain that runs
# linearly in xi over the step gives (Taylor, Pister, Goudreau 1970; Simo, Hughes, Computational Inelasticity, ch. 10)
#   h_i = exp(-x_i) h_i,n + 2 G_i c_i dev(d e),  c_i = (1 - exp(-x_i)) / x_i,  p_i = exp(-x_i) p_i,n + K_i c_i tr(d e),
# exact at any step length; row 0 of the branch arrays is the relaxed part (tau = inf: x = 0, c = 1). Stress = sum h_i +
# sum p_i 1, tangent = sum K_i c_i 1 (x) 1 + 2 sum G_i c_i I_dev: constant over the step, so Newton needs one update.
# e = strain without the thermal part and without the shrinkage. A step that begins at the reference state sees the
# whole strain, thermal strain and temperature jump of t = 0 as a ramp over the step.
# Shift: ln(1 / a_T) at the ends of sub-intervals of about SHIFT_INTERVAL kelvin (T linear in t over the step), 1 / a_T
# averaged over each by the logarithmic mean (exact where ln a_T is linear in T; relative error (d^2 ln a_T / dT^2)
# SHIFT_INTERVAL^2 / 12, about 1 % at the reference temperature of the WLF law with the universal constants, falling
# fast above it). wlf log10 a_T = -C_1 (T - T_r) / (C_2 + T - T_r), refused at T <= T_r - C_2; arrhenius ln a_T = (Q/R)
# (1 / T - 1 / T_r); wlf_arrhenius: WLF from T_r up, Arrhenius below (both 1 at T_r; the slope may jump).
# Cure: p over the same sub-intervals (cure.advance_cure); shrinkage strain -(s / 3)(p - p_0) 1, s the volume share lost
# from p = 0 to 1. The moduli grow by g(p) in the incremental form above: d e meets the present modulus (g averaged over
# the step), stress already there is not rescaled, so stiffening at constant strain leaves the stress alone and a strain
# taken up while soft stays locked in as a stress-free one. Without growth the sum equals the total form.
# Dissipation (history inelastic_work): int sum h_i : h_i / (2 G_i tau_i) + p_i^2 / (K_i tau_i) d xi, exact for the same
# strain path; with growing moduli the present ones stand in the denominators. Heat, not the stored part.
# Everything that depends on the step and the committed state alone (_Increment) is evaluated once per increment and
# kept in LawStep.cache.
import math

import numpy as np

from .cure import advance_cure, decay_mean, exponential_mean, modulus_share, rate_integral

SHIFT_MODELS = ('none', 'wlf', 'arrhenius', 'wlf_arrhenius')
CURE_MODELS = ('none', 'kamal')
GROWTH_MODELS = ('none', 'shear', 'shear_and_bulk')
# Williams, Landel, Ferry, J. Am. Chem. Soc. 77 (1955) 3701: "universal" constants of amorphous polymers, T_r = T_g
UNIVERSAL_WLF = (17.44, 51.6)
# constants of the law -> default (None: must be given where the chosen models read it)
TRANSITION = ('glass_transition_temperature', 'expansion_above_transition')   # taken by every law (checked_transition)
DEFAULTS = {
    'relaxation_branches': None, 'shift_model': 'none', 'shift_reference_temperature': None,
    'wlf_c1': UNIVERSAL_WLF[0], 'wlf_c2': UNIVERSAL_WLF[1], 'shift_q_over_r': None,
    'glass_transition_temperature': None, 'expansion_above_transition': None,
    'cure_model': 'none', 'cure_rate_1': 0.0, 'cure_q_over_r_1': 0.0, 'cure_rate_2': 0.0, 'cure_q_over_r_2': 0.0,
    'cure_order_m': 1.0, 'cure_order_n': 1.0, 'initial_degree_of_cure': 0.0, 'cure_shrinkage': 0.0,
    'modulus_growth': 'none', 'gel_degree_of_cure': 0.5, 'uncured_modulus_fraction': 0.01,
    'modulus_growth_exponent': 8.0 / 3.0}
_TEXTS = {'shift_model': SHIFT_MODELS, 'cure_model': CURE_MODELS, 'modulus_growth': GROWTH_MODELS}
SHIFT_INTERVAL = 2.0       # [K] of temperature change per sub-interval of a step
MAX_INTERVALS = 64
GROWTH_INTERVALS = 4       # least sub-intervals of a step while the moduli grow
_LOG_SHIFT_LIMIT = 600.0   # |ln a_T| beyond it changes nothing: frozen or fully relaxed
_SERIES_LIMIT = 0.02       # x below which the branch-strain part of the dissipation takes its series
_ROWS, _COLUMNS = np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2])   # xx, yy, zz, xy, xz, yz
_FULL = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])                            # component of each tensor entry
_WEIGHTS = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])                            # of a double contraction


# ---- constants ----
def checked_viscoelastic(values) -> dict:
    """The constants of the law (DEFAULTS filled in; relaxation_branches a tuple of (tau, G, K)); ValueError for a
    missing or impossible one among those the chosen models read."""
    constants = {}
    for name, default in DEFAULTS.items():
        value = values.get(name)
        value = default if value is None else value
        if name in _TEXTS:
            if value not in _TEXTS[name]:
                raise ValueError(f"viscoelastic: {name} must be one of {', '.join(_TEXTS[name])}, got {value!r}")
        elif name == 'relaxation_branches':
            value = tuple(tuple(float(entry) for entry in row) for row in (value or ()))
        elif value is not None:
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f'viscoelastic: {name} must be finite')
        constants[name] = value
    _check_branches(constants)
    _check_shift(constants)
    constants.update(checked_transition(constants, 'viscoelastic'))
    _check_cure(constants)
    return constants


def _need(constants, names, reader) -> None:
    missing = [name for name in names if constants[name] is None]
    if missing:
        raise ValueError(f"viscoelastic: {reader} needs {', '.join(missing)}")


def _check_branches(constants) -> None:
    branches = constants['relaxation_branches']
    if not branches and constants['cure_model'] == 'none':
        raise ValueError('viscoelastic: relaxation_branches is empty: give at least one row (relaxation time, shear '
                         'modulus, bulk modulus), or a cure_model')
    for row in branches:
        if len(row) != 3 or not all(math.isfinite(entry) for entry in row):
            raise ValueError('viscoelastic: a row of relaxation_branches is (relaxation time [s], shear modulus [Pa], '
                             f'bulk modulus [Pa]), got {row}')
        if not (row[0] > 0.0 and min(row[1:]) >= 0.0 and max(row[1:]) > 0.0):
            raise ValueError('viscoelastic: a row of relaxation_branches needs a relaxation time > 0 and moduli >= 0, '
                             f'one of them > 0, got {row}')


def _check_shift(constants) -> None:
    model = constants['shift_model']
    if model == 'none':
        return
    _need(constants, ('shift_reference_temperature',), f'shift_model {model}')
    if not constants['shift_reference_temperature'] > 0.0:
        raise ValueError('viscoelastic: shift_reference_temperature must be > 0 K')
    if model != 'arrhenius' and not min(constants['wlf_c1'], constants['wlf_c2']) > 0.0:
        raise ValueError('viscoelastic: wlf_c1 and wlf_c2 must be > 0')
    if model != 'wlf':
        _need(constants, ('shift_q_over_r',), f'shift_model {model}')
        if not constants['shift_q_over_r'] >= 0.0:
            raise ValueError('viscoelastic: shift_q_over_r must be >= 0 K')


def has_transition(values) -> bool:
    """A second thermal expansion is set (raw, resolved or checked values)."""
    return values.get('expansion_above_transition') not in (None, '')


def checked_transition(values, model) -> dict:
    """{} or the two TRANSITION constants of the thermal strain of a law `model` (transition_strain); ValueError for a
    missing or impossible one."""
    if not has_transition(values):
        return {}
    constants = {name: math.nan if values.get(name) is None else float(values[name]) for name in TRANSITION}
    if not constants['glass_transition_temperature'] > 0.0:
        raise ValueError(f'{model}: expansion_above_transition needs glass_transition_temperature > 0 K')
    if not all(map(math.isfinite, constants.values())):
        raise ValueError(f"{model}: {' and '.join(TRANSITION)} must be finite")
    return constants


def _check_cure(constants) -> None:
    if constants['cure_model'] == 'none':
        return
    first, second = constants['cure_rate_1'], constants['cure_rate_2']
    if not (min(first, second) >= 0.0 and first + second > 0.0):
        raise ValueError('viscoelastic: the kamal cure needs cure_rate_1, cure_rate_2 >= 0, one of them > 0')
    if min(constants['cure_q_over_r_1'], constants['cure_q_over_r_2'], constants['cure_order_m']) < 0.0:
        raise ValueError('viscoelastic: cure_q_over_r_1, cure_q_over_r_2 and cure_order_m must be >= 0')
    if not constants['cure_order_n'] > 0.0:
        raise ValueError('viscoelastic: cure_order_n must be > 0')
    start = constants['initial_degree_of_cure']
    if not 0.0 <= start < 1.0:
        raise ValueError('viscoelastic: initial_degree_of_cure must lie in [0, 1)')
    if first == 0.0 and start == 0.0 and constants['cure_order_m'] > 0.0:
        raise ValueError('viscoelastic: with cure_rate_1 = 0 the autocatalytic cure never starts from '
                         'initial_degree_of_cure 0; give a small one')
    if not 0.0 <= constants['cure_shrinkage'] < 1.0:
        raise ValueError('viscoelastic: cure_shrinkage must lie in [0, 1) (a share of the volume)')
    if constants['modulus_growth'] != 'none' and not (
            0.0 <= constants['gel_degree_of_cure'] < 1.0 and 0.0 < constants['uncured_modulus_fraction'] <= 1.0
            and constants['modulus_growth_exponent'] > 0.0):
        raise ValueError('viscoelastic: modulus_growth needs gel_degree_of_cure in [0, 1), uncured_modulus_fraction in '
                         '(0, 1] and modulus_growth_exponent > 0')


def follows_temperature(values) -> bool:
    """The law reads the absolute temperature with these constants (raw, resolved or checked)."""
    return (values.get('shift_model') or 'none') != 'none' or (values.get('cure_model') or 'none') != 'none'


def start_history(constants, count) -> dict:
    """History arrays whose size or start value the constants set: the stress of the relaxed part and of each branch,
    deviator (N, 1 + branches, 6: xx, yy, zz, xy, xz, yz) and mean (N, 1 + branches); degree_of_cure when it cures."""
    rows = 1 + len(constants['relaxation_branches'])
    history = {'branch_deviator': np.zeros((count, rows, 6)), 'branch_mean_stress': np.zeros((count, rows))}
    if constants['cure_model'] != 'none':
        history['degree_of_cure'] = np.full(count, constants['initial_degree_of_cure'])
    return history


def transition_strain(constants, expansion, rise, reference_temperature) -> np.ndarray:
    """(N, 3) thermal strain of a glass transition per axis: `expansion` (N, 3) up to it and expansion_above_transition
    beyond, along the way from reference_temperature to reference_temperature + rise."""
    above = constants['expansion_above_transition']
    transition = constants['glass_transition_temperature'] - reference_temperature   # as a rise
    beyond = np.maximum(rise - transition, 0.0) - max(-transition, 0.0)
    return expansion * rise[:, None] + (above - expansion) * beyond[:, None]


# ---- one increment ----
def shift_rate(parameters, temperature) -> np.ndarray:
    """ln(1 / a_T): how many times faster the relaxation runs than at shift_reference_temperature (T [K])."""
    model = parameters.shift_model
    temperature = np.asarray(temperature, dtype=np.float64)
    reference = parameters.shift_reference_temperature
    lowest = float(temperature.min())
    if model == 'wlf' and lowest <= reference - parameters.wlf_c2:
        raise ValueError(f'viscoelastic: the wlf shift has no value at {lowest:g} K (its pole lies at '
                         f'{reference - parameters.wlf_c2:g} K); it holds above about shift_reference_temperature = '
                         f'{reference:g} K: use shift_model wlf_arrhenius')
    if model != 'arrhenius':
        distance = temperature - reference
        if model == 'wlf_arrhenius':
            distance = np.maximum(distance, 0.0)
        rate = math.log(10.0) * parameters.wlf_c1 * distance / (parameters.wlf_c2 + distance)
    if model != 'wlf':
        arrhenius = parameters.shift_q_over_r * (1.0 / reference - 1.0 / temperature)
        rate = arrhenius if model == 'arrhenius' else np.where(temperature < reference, arrhenius, rate)
    return np.clip(rate, -_LOG_SHIFT_LIMIT, _LOG_SHIFT_LIMIT)


def _step_state(parameters, degree, step) -> tuple:
    """(d xi ((N,) or (1,)), degree of cure at the end, mean modulus share g over the step, None = 1) of a LawStep."""
    cures = parameters.cure_model != 'none'
    shifts = parameters.shift_model != 'none'
    grows = cures and parameters.modulus_growth != 'none'

    def share(value):
        return modulus_share(value, parameters.gel_degree_of_cure, parameters.uncured_modulus_fraction,
                             parameters.modulus_growth_exponent) if grows else None
    duration = float(step.time_step)
    if step.relaxed or duration <= 0.0 or not (cures or shifts):
        return np.full(1, max(duration, 0.0)), degree, share(degree)
    if step.temperature_start is None or step.temperature_end is None:
        raise ValueError('viscoelastic with a shift or cure model needs the temperature of the points '
                         '(LawStep.temperature_start, temperature_end)')
    start = np.atleast_1d(np.asarray(step.temperature_start, dtype=np.float64))
    change = np.atleast_1d(np.asarray(step.temperature_end, dtype=np.float64)) - start
    largest = float(np.abs(change).max())
    lowest = float(np.minimum(start, start + change).min())
    if not (math.isfinite(largest) and lowest > 0.0):
        raise ValueError(f'viscoelastic: the temperatures of the points must be finite and > 0 K, got {lowest:g} K')
    intervals = max(min(math.ceil(largest / SHIFT_INTERVAL), MAX_INTERVALS), GROWTH_INTERVALS if grows else 1)
    length = duration / intervals
    reduced = np.zeros(change.shape) if shifts else np.full(1, duration)
    before, rate_before = start, shift_rate(parameters, start) if shifts else None
    share_before, mean_share = share(degree), 0.0 if grows else None
    for index in range(1, intervals + 1):
        after = start + (index / intervals) * change
        if shifts:
            rate_after = shift_rate(parameters, after)
            reduced = reduced + length * exponential_mean(rate_before, rate_after)
            rate_before = rate_after
        if cures:
            degree = advance_cure(
                degree, rate_integral(parameters.cure_rate_1, parameters.cure_q_over_r_1, before, after, length),
                rate_integral(parameters.cure_rate_2, parameters.cure_q_over_r_2, before, after, length),
                parameters.cure_order_m, parameters.cure_order_n)
        if grows:
            share_after = share(degree)
            mean_share = mean_share + 0.5 * (share_before + share_after) / intervals
            share_before = share_after
        before = after
    return reduced, degree, mean_share


class _Increment:
    """What an increment fixes before Newton starts, per point (N or 1) and row (relaxed part, then the branches):
    decay exp(-x), the stiffnesses shear_rows 2 G c and bulk_rows K c, their sums bulk / shear (tangent moduli), the
    shrinkage strain, the degree of cure at the end and the factors of the dissipation; `tangent`: kept by the
    caller."""

    def __init__(self, bulk, shear, parameters, history, step):
        count = len(history['mechanical_strain'])
        branches = np.array(parameters.relaxation_branches, dtype=np.float64).reshape(-1, 3)
        times = branches[:, 0]
        self.degree = history.get('degree_of_cure')
        self.shrinkage = np.zeros(1)
        reduced, share = np.full(1, max(float(step.time_step), 0.0)), None
        if self.degree is not None or parameters.shift_model != 'none':
            reduced, self.degree, share = _step_state(parameters, self.degree, step)
        if self.degree is not None:
            self.shrinkage = parameters.cure_shrinkage / 3.0 * (self.degree - parameters.initial_degree_of_cure)
        x = np.zeros((reduced.size, 1 + times.size))
        x[:, 1:] = reduced[:, None] / times
        self.decay, mean = np.exp(-x), decay_mean(x)
        if step.relaxed:
            self.decay[:, 1:] = mean[:, 1:] = 0.0
        self.dissipates = bool(times.size) and not step.relaxed and float(step.time_step) > 0.0
        shear_moduli = np.empty((count, 1 + times.size))
        shear_moduli[:, 0], shear_moduli[:, 1:] = shear, branches[:, 1]
        bulk_moduli = np.empty((count, 1 + times.size))
        bulk_moduli[:, 0], bulk_moduli[:, 1:] = bulk, branches[:, 2]
        if share is not None:
            shear_moduli *= share[:, None]
            if parameters.modulus_growth == 'shear_and_bulk':
                bulk_moduli *= share[:, None]
        self.shear_rows, self.bulk_rows = 2.0 * shear_moduli * mean, bulk_moduli * mean
        self.shear, self.bulk = 0.5 * self.shear_rows.sum(axis=1), self.bulk_rows.sum(axis=1)
        self.tangent = None
        if self.dissipates:
            self._prepare_work(x, mean, shear_moduli, bulk_moduli, history)

    def _prepare_work(self, x, mean, shear_moduli, bulk_moduli, history) -> None:
        """The dissipation of the header with h(y) = h_n exp(-y) + 2 G d e (1 - exp(-y)) / x, y = 0 .. x, as
        work_start + cross (h_n : d e) + 2 G J |d e|^2 per branch (bulk alike)."""
        stored = -0.5 * np.expm1(-2.0 * x)          # int exp(-2 y) dy
        self.cross = x * mean * mean                # 2 / x int exp(-y) (1 - exp(-y)) dy
        safe = np.maximum(x, _SERIES_LIMIT)
        squared = np.where(x < _SERIES_LIMIT, x * (1.0 / 3.0 - x * (0.25 - x * (7.0 / 60.0 - x / 24.0))),
                           (safe + 2.0 * np.expm1(-safe) - 0.5 * np.expm1(-2.0 * safe)) / safe / safe)
        deviator, pressure = history['branch_deviator'], history['branch_mean_stress']
        inverse_shear = np.divide(0.5, shear_moduli, out=np.zeros_like(shear_moduli), where=shear_moduli > 0.0)
        inverse_bulk = np.divide(1.0, bulk_moduli, out=np.zeros_like(bulk_moduli), where=bulk_moduli > 0.0)
        self.work_start = np.sum(stored * (inverse_shear * (np.square(deviator) @ _WEIGHTS)
                                           + inverse_bulk * np.square(pressure)), axis=1)
        self.shear_work = 2.0 * np.sum(shear_moduli * squared, axis=1)
        self.bulk_work = np.sum(bulk_moduli * squared, axis=1)

    def work(self, deviator, volume, history) -> np.ndarray:
        """(N,) dissipated energy per volume of the step with the strain increment dev (N, 6), volume (N,)."""
        crossed = np.einsum('nr,nrc,nc->n', np.broadcast_to(self.cross, self.shear_rows.shape),
                            history['branch_deviator'], deviator * _WEIGHTS)
        return (self.work_start + crossed + np.sum(self.cross * history['branch_mean_stress'], axis=1) * volume
                + self.shear_work * (np.square(deviator) @ _WEIGHTS) + self.bulk_work * volume * volume)


def viscoelastic_response(strain, bulk, shear, parameters, history, step) -> tuple:
    """(Cauchy stress (N, 3, 3), _Increment, trial history) at strains (N, 3, 3) free of thermal strain; bulk, shear:
    the relaxed moduli K_0, G_0 (numbers or (N,)); parameters: checked_viscoelastic's constants."""
    kept = step.cache.get('viscoelastic')
    if kept is not None and kept[0] is history and kept[1] is parameters:
        increment = kept[2]
    else:
        increment = _Increment(bulk, shear, parameters, history, step)
        step.cache['viscoelastic'] = (history, parameters, increment)
    mechanical = strain[:, _ROWS, _COLUMNS]
    mechanical[:, :3] += increment.shrinkage[:, None]
    deviator = mechanical - history['mechanical_strain']
    volume = deviator[:, :3].sum(axis=1)
    deviator[:, :3] -= volume[:, None] / 3.0
    branch_deviator = (increment.decay[:, :, None] * history['branch_deviator']
                       + increment.shear_rows[:, :, None] * deviator[:, None, :])
    branch_mean = increment.decay * history['branch_mean_stress'] + increment.bulk_rows * volume[:, None]
    stress = branch_deviator.sum(axis=1)
    stress[:, :3] += branch_mean.sum(axis=1)[:, None]
    trial = {'mechanical_strain': mechanical, 'branch_deviator': branch_deviator, 'branch_mean_stress': branch_mean,
             'inelastic_work': history['inelastic_work']}
    if increment.dissipates:
        trial['inelastic_work'] = trial['inelastic_work'] + increment.work(deviator, volume, history)
    if increment.degree is not None:
        trial['degree_of_cure'] = increment.degree
    return stress[:, _FULL], increment, trial
