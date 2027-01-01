"""Conductivity laws of insulators as dimensionless factors on one measured value, 1 at the reference field and
temperature: hopping_factor, exponential_factor, field_grading_factor, called by these names in material expressions
(model/expressions.py), e.g. sigma_dc = "1e-14 * hopping_factor(currents_E_abs, heat_T, 0.84, 1e-7, 1e7, 343)". Every
function takes the array module first and numbers or arrays; sums of logarithms, so no intermediate overflows. Above
exp(MAX_EXPONENT), which only trial fields of a Newton solve reach, a law is constant."""
from .constants import ELEMENTARY_CHARGE, K_B

MAX_EXPONENT = 80.0        # exp of it (5.5e34) still is a float32 number
_SERIES_LIMIT = 1e-2       # below: ln(sinh(x) / x) = x^2 / 6 - x^4 / 180 (next term x^6 / 2835)


def _limited_exp(xp, exponent):
    return xp.exp(xp.minimum(exponent, MAX_EXPONENT))


def _log_sinhc(xp, x):
    """ln(sinh(x) / x) of x >= 0."""
    large = xp.maximum(x, _SERIES_LIMIT)
    return xp.where(x < _SERIES_LIMIT, x * x * (1.0 / 6.0 - x * x / 180.0),
                    large + xp.log1p(-xp.exp(-2.0 * large)) - xp.log(2.0 * large))


def hopping_factor(xp, field, temperature, activation_energy, field_coefficient, reference_field,
                   reference_temperature):
    """sigma(E, T) / sigma(E_ref, T_ref) of hopping between traps, J = A exp(-W / kT) sinh(B E): exp(-W / k (1 / T -
    1 / T_ref)) x [sinh(B E) / (B E)] / [sinh(B E_ref) / (B E_ref)], W [eV], B [m/V], E [V/m] by its magnitude."""
    thermal = activation_energy * (ELEMENTARY_CHARGE / K_B) * (1.0 / reference_temperature - 1.0 / temperature)
    slopes = [_log_sinhc(xp, xp.asarray(xp.abs(field_coefficient * xp.asarray(value))))
              for value in (field, reference_field)]
    return _limited_exp(xp, thermal + slopes[0] - slopes[1])


def exponential_factor(xp, field, temperature, field_coefficient, temperature_coefficient, reference_field,
                       reference_temperature):
    """exp(beta (|E| - E_ref) + alpha (T - T_ref)), beta [m/V], alpha [1/K]."""
    return _limited_exp(xp, field_coefficient * (xp.abs(xp.asarray(field)) - reference_field)
                        + xp.asarray(temperature_coefficient * (temperature - reference_temperature)))


def field_grading_factor(xp, field, switching_field, exponent, upper_field):
    """(1 + (|E| / E_switch)^n) / (1 + (|E| / E_upper)^n), n > 0: 1 at low field, rising as E^n above the switching
    field, constant (E_upper / E_switch)^n far above the upper one."""
    magnitude = xp.log(xp.abs(xp.asarray(field)))   # -inf at 0
    zero = xp.zeros_like(magnitude)
    first, second = (xp.logaddexp(zero, exponent * (magnitude - xp.log(xp.asarray(value))))
                     for value in (switching_field, upper_field))
    return _limited_exp(xp, first - second)


CONDUCTION_LAWS = {'hopping_factor': hopping_factor, 'exponential_factor': exponential_factor,
                   'field_grading_factor': field_grading_factor}
