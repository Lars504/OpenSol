"""Safe arithmetic expressions over parameters, coordinates and physics fields (numpy / cupy generic)."""
import ast
import builtins
import collections
import difflib
import functools
import importlib
import keyword
import math
import re
import unicodedata

import numpy as np

from ..core.conduction_laws import CONDUCTION_LAWS
from ..core.piecewise_linear import PIECEWISE_LINEAR
from ..core.constants import C0, ELEMENTARY_CHARGE, EPS0, HBAR, K_B, MU0, N_A, PLANCK


class ExpressionError(ValueError):
    """Invalid, unsafe or non-evaluable expression; the message names the offending part."""


def error_message(exc) -> str:
    """User-facing message of an exception (KeyError without the repr quotes)."""
    return str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)


BUILTIN_CONSTANTS = {
    'pi': math.pi, 'c_const': float(C0), 'eps0_const': float(EPS0), 'mu0_const': float(MU0),
    'h_const': float(PLANCK), 'hbar_const': float(HBAR), 'e_const': float(ELEMENTARY_CHARGE),
    'kB_const': float(K_B), 'NA_const': float(N_A),
    'nm': 1e-9, 'um': 1e-6, 'mm': 1e-3, 'cm': 1e-2,
    'fs': 1e-15, 'ps': 1e-12, 'ns': 1e-9, 'us': 1e-6, 'ms': 1e-3, 'minute': 60.0, 'hour': 3600.0,
    'THz': 1e12, 'GHz': 1e9, 'MHz': 1e6, 'kHz': 1e3,
    'mV': 1e-3, 'kV': 1e3, 'MV': 1e6, 'kA': 1e3, 'kW': 1e3, 'MPa': 1e6, 'GPa': 1e9,
}
CONSTANT_DESCRIPTIONS = {   # builtin constant -> meaning (describe('expressions'); describe checks the keys)
    'pi': 'ratio of circumference to diameter of a circle',
    'c_const': 'speed of light in vacuum [m/s]',
    'eps0_const': 'vacuum permittivity [F/m]',
    'mu0_const': 'vacuum permeability [H/m]',
    'h_const': 'Planck constant [J s]',
    'hbar_const': 'reduced Planck constant [J s]',
    'e_const': 'elementary charge [C]',
    'kB_const': 'Boltzmann constant [J/K]',
    'NA_const': 'Avogadro constant [1/mol]',
    'nm': 'length unit 1e-9 (m)',
    'um': 'length unit 1e-6 (m)',
    'mm': 'length unit 1e-3 (m)',
    'cm': 'length unit 1e-2 (m)',
    'fs': 'time unit 1e-15 (s)',
    'ps': 'time unit 1e-12 (s)',
    'ns': 'time unit 1e-9 (s)',
    'us': 'time unit 1e-6 (s)',
    'ms': 'time unit 1e-3 (s)',
    'minute': 'time unit 60 (s)',
    'hour': 'time unit 3600 (s)',
    'THz': 'frequency unit 1e12 (Hz)',
    'GHz': 'frequency unit 1e9 (Hz)',
    'MHz': 'frequency unit 1e6 (Hz)',
    'kHz': 'frequency unit 1e3 (Hz)',
    'mV': 'voltage unit 1e-3 (V)',
    'kV': 'voltage unit 1e3 (V)',
    'MV': 'voltage unit 1e6 (V)',
    'kA': 'current unit 1e3 (A)',
    'kW': 'power unit 1e3 (W)',
    'MPa': 'pressure unit 1e6 (Pa)',
    'GPa': 'pressure unit 1e9 (Pa)',
}

_ARRAY_FUNCTIONS = {   # expression function -> numpy / cupy attribute
    'sin': 'sin', 'cos': 'cos', 'tan': 'tan', 'asin': 'arcsin', 'acos': 'arccos', 'atan': 'arctan',
    'atan2': 'arctan2', 'sinh': 'sinh', 'cosh': 'cosh', 'tanh': 'tanh', 'exp': 'exp', 'log': 'log',
    'log10': 'log10', 'sqrt': 'sqrt', 'abs': 'abs', 'min': 'minimum', 'max': 'maximum', 'where': 'where',
    'floor': 'floor', 'ceil': 'ceil', 'sign': 'sign', 'pow': 'power', 'hypot': 'hypot',
}
# real special functions of one argument: scipy.special on numpy (imported on first call), cupyx.scipy.special on cupy
_SPECIAL_FUNCTIONS = ('j0', 'j1', 'y0', 'y1', 'i0', 'i1', 'k0', 'k1', 'erf', 'erfc')
# complex intermediates (the final value must stay real: Expression.evaluate). A complex literal (1j) or a call of
# one of these switches an expression to the complex function table (_function_table(xp, True): real-only functions
# and comparisons refuse complex values there; real inputs give the real results); every other expression keeps the
# real table unchanged. ** compiles to the table's pow (_power: numpy semantics for real operands, so a negative base
# to a fractional power is nan whatever the scalar type), so ** alone never makes a value complex.
_COMPLEX_ARRAY_FUNCTIONS = {'re': 'real', 'im': 'imag', 'conj': 'conj', 'arg': 'angle'}   # -> numpy / cupy attribute
# Bessel functions of complex argument -> scipy.special name; host only (cupyx.scipy.special has no complex ones:
# a cupy array argument raises); 'spherical' ones take a whole order n and an optional derivative flag
_COMPLEX_SPECIAL_FUNCTIONS = {'besselj': 'jv', 'bessely': 'yv', 'besseli': 'iv', 'besselk': 'kv'}
_SPHERICAL_FUNCTIONS = {'spherical_jn': 'spherical_jn', 'spherical_yn': 'spherical_yn'}
COMPLEX_FUNCTION_NAMES = (frozenset(_COMPLEX_ARRAY_FUNCTIONS) | frozenset(_COMPLEX_SPECIAL_FUNCTIONS)
                          | frozenset(_SPHERICAL_FUNCTIONS))
# real-only functions: refuse complex arguments in the complex table (numpy would order complex values
# lexicographically in min / max, give z/|z| for sign and scipy a complex erf, cupy may not: never silently)
_REAL_ONLY_FUNCTIONS = ('atan2', 'floor', 'ceil', 'sign', 'min', 'max', 'hypot', *_SPECIAL_FUNCTIONS,
                        *CONDUCTION_LAWS, *PIECEWISE_LINEAR)
_COMPLEX_SPELLINGS = {'j0': 'besselj(0, z)', 'j1': 'besselj(1, z)', 'y0': 'bessely(0, z)', 'y1': 'bessely(1, z)',
                      'i0': 'besseli(0, z)', 'i1': 'besseli(1, z)', 'k0': 'besselk(0, z)', 'k1': 'besselk(1, z)'}
# elementwise only: 3D derived values reduce one z plane at a time (field_access_tensor._evaluate_planes) and 3D
# builds evaluate per z-slab, so a non-local function (a gradient, a neighbour read) would silently break both
FUNCTION_NAMES = (frozenset(_ARRAY_FUNCTIONS) | frozenset(_SPECIAL_FUNCTIONS) | COMPLEX_FUNCTION_NAMES
                  | frozenset(CONDUCTION_LAWS)     # core.conduction_laws: named laws of sigma_dc
                  | frozenset(PIECEWISE_LINEAR))   # core.piecewise_linear: tables and temperature cycles
_VARIADIC_FUNCTIONS = frozenset({'min', 'max'})
# (min args, max args or None) in _ARRAY_FUNCTIONS, _SPECIAL_FUNCTIONS, then the complex functions' order
# (independent of the hash seed)
FUNCTION_ARITY = {name: (1, 1) for name in (*_ARRAY_FUNCTIONS, *_SPECIAL_FUNCTIONS, *_COMPLEX_ARRAY_FUNCTIONS)}
FUNCTION_ARITY.update(atan2=(2, 2), pow=(2, 2), hypot=(2, 2), where=(3, 3), min=(2, None), max=(2, None))
FUNCTION_ARITY.update(dict.fromkeys(_COMPLEX_SPECIAL_FUNCTIONS, (2, 2)), **dict.fromkeys(_SPHERICAL_FUNCTIONS, (2, 3)))
FUNCTION_ARITY.update(hopping_factor=(6, 6), exponential_factor=(6, 6), field_grading_factor=(4, 4))
FUNCTION_ARITY.update(interpolate=(3, None), temperature_cycle=(7, 7))
FUNCTION_DESCRIPTIONS = {   # function -> one-line signature and meaning (describe('expressions'))
    'sin': 'sin(x): sine of an angle x in rad (complex x too)',
    'cos': 'cos(x): cosine of an angle x in rad (complex x too)',
    'tan': 'tan(x): tangent of an angle x in rad (complex x too)',
    'asin': 'asin(x): inverse sine in rad, for real x in [-1, 1] (nan outside); principal value for complex x',
    'acos': 'acos(x): inverse cosine in rad, for real x in [-1, 1] (nan outside); principal value for complex x',
    'atan': 'atan(x): inverse tangent in rad, in (-pi/2, pi/2); principal value for complex x',
    'atan2': 'atan2(y, x): angle of the point (x, y) in rad, in [-pi, pi], counter-clockwise from +x (real y, x; '
             'the angle of a complex z is arg(z))',
    'sinh': 'sinh(x): hyperbolic sine (complex x too)',
    'cosh': 'cosh(x): hyperbolic cosine (complex x too)',
    'tanh': 'tanh(x): hyperbolic tangent (complex x too)',
    'exp': 'exp(x): e to the power x (complex x too: exp(1j*phi) = cos(phi) + 1j*sin(phi))',
    'log': 'log(x): natural logarithm, for real x > 0 (nan below 0); principal value for complex x (imaginary part '
           'in (-pi, pi])',
    'log10': 'log10(x): base-10 logarithm, for real x > 0 (nan below 0); principal value for complex x',
    'sqrt': 'sqrt(x): square root, for real x >= 0 (nan below 0); principal root for complex x (real part >= 0), so '
            'sqrt(x + 0j) of a real x < 0 gives 1j*sqrt(-x)',
    'abs': 'abs(x): absolute value; the modulus |z| of a complex z',
    'min': 'min(a, b, ...): element-wise minimum of 2 or more real arguments',
    'max': 'max(a, b, ...): element-wise maximum of 2 or more real arguments',
    'where': 'where(condition, a, b): element-wise a where condition is true (non-zero), else b; both a and b '
             'are evaluated everywhere (a, b may be complex, the condition is real)',
    'floor': 'floor(x): largest whole number <= x (a float)',
    'ceil': 'ceil(x): smallest whole number >= x (a float)',
    'sign': 'sign(x): -1, 0 or 1 by the sign of a real x',
    'pow': 'pow(a, b): a to the power b, same as a**b: real a, b give the real power (nan for a < 0 and a '
           'fractional b, like sqrt); principal value exp(b*log(a)) when a or b is complex, e.g. pow(a + 0j, 1/3)',
    'hypot': 'hypot(a, b): sqrt(a**2 + b**2) of real a, b without intermediate overflow',
    're': 're(z): real part of a complex z (a real z unchanged)',
    'im': 'im(z): imaginary part of a complex z (0 for a real z)',
    'conj': 'conj(z): complex conjugate of z',
    'arg': 'arg(z): angle of a complex z in rad, in (-pi, pi] (0 or pi for a real z)',
    'besselj': 'besselj(v, z): Bessel function of the first kind J_v of real order v (integer n for J_n) and real '
               'or complex z (nan for a real z < 0 and a non-integer v; CPU only: a gpu array argument raises)',
    'bessely': 'bessely(v, z): Bessel function of the second kind Y_v of real order v and real z > 0 or complex z '
               '(CPU only)',
    'besseli': 'besseli(v, z): modified Bessel function of the first kind I_v of real order v and real or complex z '
               '(nan for a real z < 0 and a non-integer v; CPU only)',
    'besselk': 'besselk(v, z): modified Bessel function of the second kind K_v of real order v and real z > 0 or '
               'complex z (CPU only)',
    'spherical_jn': 'spherical_jn(n, z[, derivative]): spherical Bessel function of the first kind j_n of whole '
                    'order 0 <= n <= 10000 and real or complex z; derivative 1 gives dj_n/dz (default 0; CPU only)',
    'spherical_yn': 'spherical_yn(n, z[, derivative]): spherical Bessel function of the second kind y_n of whole '
                    'order 0 <= n <= 10000 and real z > 0 or complex z; derivative 1 gives dy_n/dz (default 0; CPU '
                    'only)',
    'j0': 'j0(x): Bessel function of the first kind J_0 (real x)',
    'j1': 'j1(x): Bessel function of the first kind J_1 (real x)',
    'y0': 'y0(x): Bessel function of the second kind Y_0, for x > 0 (-inf at 0, nan below)',
    'y1': 'y1(x): Bessel function of the second kind Y_1, for x > 0 (-inf at 0, nan below)',
    'i0': 'i0(x): modified Bessel function of the first kind I_0 (overflows to inf above x ~ 700)',
    'i1': 'i1(x): modified Bessel function of the first kind I_1 (overflows to inf above x ~ 700)',
    'k0': 'k0(x): modified Bessel function of the second kind K_0, for x > 0 (inf at 0, nan below)',
    'k1': 'k1(x): modified Bessel function of the second kind K_1, for x > 0 (inf at 0, nan below)',
    'erf': 'erf(x): error function (2/sqrt(pi)) * integral of exp(-u**2) from 0 to x, in (-1, 1)',
    'erfc': 'erfc(x): complementary error function 1 - erf(x), accurate where erf(x) is close to 1',
    'hopping_factor': 'hopping_factor(E, T, W, B, E_ref, T_ref): conductivity of an insulator by hopping between '
                      'traps, over its value at field E_ref [V/m] and temperature T_ref [K]: exp(-W/k (1/T - '
                      '1/T_ref)) * (sinh(B E)/(B E)) / (sinh(B E_ref)/(B E_ref)), activation energy W [eV], field '
                      'coefficient B [m/V]; e.g. sigma_dc = sigma_ref * hopping_factor(currents_E_abs, heat_T, W, B, E_ref, '
                      'T_ref)',
    'exponential_factor': 'exponential_factor(E, T, beta, alpha, E_ref, T_ref): exp(beta (E - E_ref) + alpha (T - '
                          'T_ref)), the conductivity of an insulator over its value at E_ref [V/m], T_ref [K] by '
                          'exponential field (beta [m/V]) and temperature (alpha [1/K]) coefficients',
    'field_grading_factor': 'field_grading_factor(E, E_switch, n, E_upper): (1 + (E/E_switch)**n) / (1 + (E/E_upper)'
                            '**n), the conductivity of a field grading material over its low-field value: constant '
                            'below the switching field, a power law above it, constant again far above E_upper',
    'interpolate': 'interpolate(x, x1, y1, x2, y2, ...): straight lines through the points of a table, x1 < x2 < ..., '
                   'the first and the last value beyond them; the points are numbers or parameters. With t as x a '
                   'course in time, e.g. interpolate(t, 0, 20, 600, 150, 900, 150, 1500, 20); with T a temperature '
                   'dependence, e.g. interpolate(T, 298, 1, 398, 0.85) as youngs_modulus_factor',
    'temperature_cycle': 'temperature_cycle(t, start, low, high, ramp, dwell, cycles): thermal cycling test; from '
                         'start at t = 0 to low (as fast as the ramps), then `cycles` times dwell [s] at low, ramp [s] '
                         'to high, dwell at high, ramp to low; low afterwards. One cycle lasts 2 (ramp + dwell) and '
                         'ends where it began; low and high swapped: the hot side first. E.g. temperature_cycle(t, 25, '
                         '-40, 125, 900, 900, 3) in C, or in K above the stress-free state for a temperature change '
                         'with delta_T 1. The nonlinear solids divide a step at every corner; give ramps and dwells '
                         'their own steps with the study setting stages',
}

THREE_D_COORDINATE_NAMES = frozenset({'z'})      # 3D models only (validate rejects them in a 2D model)
# cell-centre coordinates [m] of field-dependent values (one place)
FIELD_COORDINATE_NAMES = frozenset({'x', 'y'}) | THREE_D_COORDINATE_NAMES
# simulated time [s]: derived values, state-dependent material properties and time_dependent feature params (0
# outside a time_dependent study; re-evaluated at the start of every runner step)
TIME_NAMES = frozenset({'t'})
# where (model.analytic) a curve first reaches DerivedValueSpec.level: operations over a source, and values of over_time
PASSAGES = ('rises_to', 'falls_to')
# DerivedValueSpec.source and the key of DerivedCurveSpec.inputs that read the points of the parameter sweep
SWEEP_SOURCE = 'sweep'
COORDINATE_NAMES = FIELD_COORDINATE_NAMES | TIME_NAMES
RESERVED_NAMES = frozenset(BUILTIN_CONSTANTS) | FUNCTION_NAMES | COORDINATE_NAMES | frozenset({'value'})
# the parser NFKC-normalises the micro sign (U+00B5) to Greek mu (U+03BC): '5*µm' then means 5*um
_NAME_ALIASES = {'μm': 'um', 'μs': 'us'}
_VARIABLE_DESCRIPTIONS = {   # what a reserved name stands for that is neither a function nor a constant
    'x': 'x = the coordinate [m]', 'y': 'y = the coordinate [m]', 'z': 'z = the height in 3D models [m]',
    't': 't = the time [s]', 'value': 'value = the field value a coupling transfers'}


def is_reserved_name(name):
    """True for RESERVED_NAMES and the parser's aliases of them (non-ASCII, so kept out of RESERVED_NAMES, which
    describe lists): a parameter or alias named so would be read as the reserved name."""
    return name in RESERVED_NAMES or name in _NAME_ALIASES


def reserved_name_message(name):
    """Reserved-name error text naming what the name is (k0 / i0 / j0 meant as wave number or current are traps)."""
    meaning = (FUNCTION_DESCRIPTIONS.get(name) or CONSTANT_DESCRIPTIONS.get(name)
               or _VARIABLE_DESCRIPTIONS.get(name)
               or (f'spelling of {_NAME_ALIASES[name]!r}' if name in _NAME_ALIASES else None))
    return f"'{name}' is a reserved name" + (f' ({meaning}): choose another name' if meaning else '')


_FAILED_DEPENDENCY = re.compile(r"depends on (?:parameter )?'([^']+)', which has an error"
                                r'|depends on circular parameters (\S+) ->')
_PARAMETER_ISSUE = re.compile(r"parameter '([^']+)': ")   # the validation issue of a failed parameter


def follow_on_groups(messages) -> list:
    """[(index of a cause, [indices that only follow from it])] of validation messages: what depends on a failed
    parameter (evaluate_parameters, the validator's 'depends on parameter ...') goes to the issue of the parameter at
    the start of the chain. The causes with followers first, the others in order."""
    def dependency(message):
        found = _FAILED_DEPENDENCY.search(message)
        return None if found is None else found[1] or found[2]

    place_of = {}
    for index, message in enumerate(messages):
        found = _PARAMETER_ISSUE.match(message)
        if found is not None:
            place_of.setdefault(found[1], index)
    groups = {}
    for index, message in enumerate(messages):
        cause, seen = index, {index}
        while True:
            earlier = place_of.get(dependency(messages[cause]))
            if earlier is None or earlier in seen:
                break
            seen.add(earlier)
            cause = earlier
        followers = groups.setdefault(cause, [])
        if cause != index:
            followers.append(index)
    return sorted(((cause, followers) for cause, followers in groups.items()),
                  key=lambda group: (not group[1], group[0]))


def follow_on_text(count, places=()) -> str:
    """'9 more errors follow from it (geometry beam, study, ...)' behind the issue of a failed parameter."""
    names = list(dict.fromkeys(places))
    where = f" ({', '.join(names[:4])}{', ...' if len(names) > 4 else ''})" if names else ''
    return f"{count} more error{'' if count == 1 else 's'} follow{'s' if count == 1 else ''} from it{where}"


_FUNCTION_SPELLINGS = {   # common spelling -> expression function (unknown-function hint)
    'ln': 'log', 'real': 're', 'imag': 'im', 'conjugate': 'conj', 'angle': 'arg', 'phase': 'arg',
    'jv': 'besselj', 'yv': 'bessely', 'iv': 'besseli', 'kv': 'besselk', 'jn': 'besselj', 'yn': 'bessely'}
_SYNTAX_HINTS = {   # disallowed AST node / operator class -> actionable message
    'BitXor': "'^' is not allowed: use ** for powers",
    'BitAnd': "'&' is not allowed: use (a < x)*(x < b) for 'and'",
    'BitOr': "'|' is not allowed: use max(c1, c2) for 'or'",
    'Invert': "'~' is not allowed: use (c == 0) for 'not'",
    'Not': "'not' is not allowed: use (c == 0)",
    'BoolOp': "'and' / 'or' are not allowed: use (a < x)*(x < b) for 'and', max(c1, c2) for 'or', or where()",
    'IfExp': "'a if c else b' is not allowed: use where(c, a, b)",
    'MatMult': "'@' is not allowed: use * for products",
    'Attribute': 'attribute access (a.b) is not allowed: call functions by their plain name, e.g. sin(x)',
    'Subscript': 'indexing (a[i]) is not allowed',
}

MAX_EXPRESSION_LENGTH = 2000
MAX_SPHERICAL_ORDER = 10_000   # spherical_jn / _yn order cap (Mie series of a sphere ~1600 wavelengths in radius)
# C-level imports (e.g. cupy compiling a kernel on first use) look up __import__ in the calling frame's builtins, so an
# empty dict raises KeyError '__import__'; the whitelist (no attributes, no free name outside the namespace) keeps it
# unreachable from expression text.
_EVAL_GLOBALS = {'__builtins__': {'__import__': builtins.__import__}}
_BINARY_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod, ast.FloorDiv)
_UNARY_OPERATORS = (ast.UAdd, ast.USub)
_COMPARISON_OPERATORS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
_EVALUATION_ERRORS = (OverflowError, ZeroDivisionError, FloatingPointError, RecursionError, MemoryError,
                      TypeError, ValueError)
# eval-scope names of the comparison-operand guard a complex expression's comparisons are wrapped in and of the power
# every ** compiles to (_compile_cached); refused as free names
_REAL_OPERAND = 'real_operand__'
_POWER = 'power__'
_INTERNAL_NAMES = frozenset((_REAL_OPERAND, _POWER))


class Expression:
    """Compiled, whitelisted expression shared through the compile cache; `names` = free names (called functions
    and builtin constants excluded; an uncalled function name is a free name); `complex_values`: it has a complex
    literal or a complex function call (evaluated with the complex function table, comparisons guarded);
    `_powers`: it has a ** (compiled to a call of the table's pow); `switch_names`: those of its names that are
    threshold switches (with_switches: a feature value that changes when one acts)."""

    __slots__ = ('text', 'names', '_code', '_constant_names', '_function_names', 'complex_values', '_powers',
                 'switch_names')

    def __init__(self, text, names, code, constant_names, function_names, complex_values=False, powers=False):
        self.text = text
        self.names = names
        self._code = code
        self._constant_names = constant_names
        self._function_names = function_names
        self.complex_values = complex_values
        self._powers = powers
        self.switch_names = frozenset()

    def __repr__(self):
        return f'Expression({self.text!r})'

    def with_switches(self, names):
        """A copy of its own (compiled ones are shared) whose switch_names are `names`."""
        own = Expression(self.text, self.names, self._code, self._constant_names, self._function_names,
                         self.complex_values, self._powers)
        own.switch_names = frozenset(names)
        return own

    def check_names(self, available_names, allowed=None):
        """Raise ExpressionError naming every free name not in `available_names`, with close matches among them;
        `allowed` (optional text) says what this value may use."""
        missing = sorted(self.names.difference(available_names))
        if missing:
            raise ExpressionError(_unknown_names_message(missing, available_names, allowed))

    def evaluate(self, namespace, xp=np, functions=None):
        """Scalar or array value; `namespace` maps free names to scalars/arrays (shadows builtin constants),
        functions run as `xp.*` (calls with scalar arguments only go through numpy and return floats); `functions`
        {name: callable} supplies the extra call names the expression was compiled with."""
        self.check_names(namespace)
        scope = {name: namespace[name] for name in self.names}
        for name in self._constant_names:
            scope[name] = namespace[name] if name in namespace else BUILTIN_CONSTANTS[name]
        table = _function_table(xp, self.complex_values)
        for name in self._function_names:
            if name in table:
                scope[name] = table[name]
            elif functions is not None and name in functions:
                scope[name] = functions[name]
            else:
                raise ExpressionError(f'{name}() is not available here (derived-curve expressions only)')
        if self.complex_values:
            scope[_REAL_OPERAND] = _real_operand
        if self._powers:
            scope[_POWER] = table['pow']
        try:
            # numpy warns on NaN / inf where cupy is silent (e.g. the unused branch of where(x > 0, sqrt(x), 0) or of
            # where(x < 700, exp(x), 0)): silent on both backends, non-finite values that are used are refused downstream
            with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
                result = eval(self._code, _EVAL_GLOBALS, scope)
        except _EVALUATION_ERRORS as exc:
            raise ExpressionError(f'cannot evaluate {_quoted(self.text)}: {exc}') from exc
        if _is_complex(result):
            raise ExpressionError(f'{_quoted(self.text)} gives complex values: a value must be real, so take the '
                                  'part you mean with re(...), im(...), abs(...) or arg(...)')
        return result


def compile_expression(text, functions=None):
    """Parse and whitelist-check `text` -> cached Expression (an Expression passes through unchanged); functions:
    extra call names {name: (min args, max args)} that evaluate(functions=) supplies; ExpressionError on bad syntax
    or disallowed nodes."""
    if isinstance(text, Expression):
        return text
    if not isinstance(text, str):
        raise ExpressionError(f'expression must be text, got {type(text).__name__}')
    return _compile_cached(text, tuple(sorted(functions.items())) if functions else ())


def parse_expression(text, functions=None):
    """Checked syntax tree (ast.Expression) of `text`: whitelisted like compile_expression (same errors, the length
    cap included), name aliases applied and int constants turned into floats, before the rewrites of compilation (no
    power calls, no comparison guards), so source-to-source transformations (model.expression_derivatives) read
    plain operators; expression_from_tree compiles a tree. functions: extra call names {name: (min, max) args}."""
    if not isinstance(text, str):
        raise ExpressionError(f'expression must be text, got {type(text).__name__}')
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise ExpressionError(f'expression longer than {MAX_EXPRESSION_LENGTH} characters')
    source = text.strip()
    if not source:
        raise ExpressionError('empty expression')
    extra_arity = dict(functions) if functions else {}
    tree, _, _, _ = _checked_tree(source, lambda: ast.parse(source, mode='eval'), extra_arity)
    return tree


def expression_from_tree(tree, functions=None):
    """Expression compiled from a syntax tree (an ast.Expression or a bare expression node) built from checked parts
    (parse_expression trees, Name / float Constant nodes, whitelisted calls): checked again, no length cap, text =
    ast.unparse(tree). The tree itself is not changed (compiled from a copy; shared sub-trees are fine)."""
    body = tree.body if isinstance(tree, ast.Expression) else tree
    if not isinstance(body, ast.expr):
        raise ExpressionError(f'expression_from_tree needs an expression node, got {type(body).__name__}')
    try:
        source = ast.unparse(body)
    except RecursionError:
        raise ExpressionError('expression is nested too deeply') from None
    extra_arity = dict(functions) if functions else {}
    checked = _checked_tree(source, lambda: ast.fix_missing_locations(ast.Expression(body=_copied_node(body))),
                            extra_arity)
    return _compiled(source, *checked)


def _copied_node(node):
    """Deep copy of a syntax tree that also expands shared sub-trees (a derivative tree reuses nodes) into distinct
    nodes, so the in-place rewrites of compilation never meet one node twice."""
    if isinstance(node, list):
        return [_copied_node(item) for item in node]
    if not isinstance(node, ast.AST):
        return node
    copied = type(node)(**{name: _copied_node(value) for name, value in ast.iter_fields(node)})
    return ast.copy_location(copied, node)


def _checked_tree(source, make_tree, extra_arity):
    """(ast.Expression, free names, constant names, function names) of make_tree() after the whitelist walk
    (_check_node, in place); syntax and size failures as ExpressionError naming `source`."""
    free_names, constant_names, function_names = set(), set(), set()
    try:
        tree = make_tree()
        _check_node(tree.body, free_names, constant_names, function_names, extra_arity)
    except ExpressionError:
        raise
    except SyntaxError as exc:
        raise ExpressionError(f'invalid expression {_quoted(source)}: {exc.msg}') from None
    except RecursionError:
        raise ExpressionError(f'expression {_quoted(source)} is nested too deeply') from None
    except (ValueError, TypeError, OverflowError, MemoryError) as exc:
        raise ExpressionError(f'invalid expression {_quoted(source)}: {exc}') from None
    return tree, free_names, constant_names, function_names


@functools.lru_cache(maxsize=4096)
def _compile_cached(text, extra_arity=()):
    """LRU-cached body of compile_expression (failures raise and are therefore not cached); extra_arity: sorted
    (name, (min, max)) pairs of the extra call names."""
    if len(text) > MAX_EXPRESSION_LENGTH:
        raise ExpressionError(f'expression longer than {MAX_EXPRESSION_LENGTH} characters')
    source = text.strip()
    if not source:
        raise ExpressionError('empty expression')
    return _compiled(source, *_checked_tree(source, lambda: ast.parse(source, mode='eval'), dict(extra_arity)))


def _compiled(source, tree, free_names, constant_names, function_names):
    """Expression of a checked tree (_checked_tree; rewritten in place: comparison guards of a complex expression,
    power calls)."""
    try:
        internal = sorted(free_names & _INTERNAL_NAMES)
        if internal:
            raise ExpressionError(f"'{internal[0]}' is an internal name of expressions; rename it in "
                                  f'{_quoted(source)}')
        # complex intermediates come only from a 1j literal or a complex function (** of real operands stays real:
        # _power): those expressions take the complex table and guarded comparisons
        complex_values = bool(function_names & COMPLEX_FUNCTION_NAMES) or any(
            isinstance(node, ast.Constant) and isinstance(node.value, complex) for node in ast.walk(tree))
        if complex_values:
            _guard_comparisons(tree)
        powers = any(isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) for node in ast.walk(tree))
        if powers:
            tree = ast.fix_missing_locations(_PowerCalls().visit(tree))
        code = compile(tree, '<expression>', 'eval')
    except ExpressionError:
        raise
    except SyntaxError as exc:
        raise ExpressionError(f'invalid expression {_quoted(source)}: {exc.msg}') from None
    except RecursionError:
        raise ExpressionError(f'expression {_quoted(source)} is nested too deeply') from None
    except (ValueError, TypeError, OverflowError, MemoryError) as exc:
        raise ExpressionError(f'invalid expression {_quoted(source)}: {exc}') from None
    both = sorted(free_names & function_names)   # one eval scope slot per name
    if both:
        raise ExpressionError(f"'{both[0]}' is used both as a name and as the function {both[0]}(...) in "
                              f'{_quoted(source)}; use it one way only')
    return Expression(source, frozenset(free_names), code, tuple(sorted(constant_names)),
                      tuple(sorted(function_names)), complex_values, powers)


def _guard_comparisons(tree):
    """Wrap both operands of every comparison of a complex expression in the _REAL_OPERAND guard (in place): numpy
    orders complex arrays lexicographically, so a complex comparison would pass silently."""
    def guarded(operand):
        return ast.copy_location(ast.Call(ast.Name(_REAL_OPERAND, ast.Load()), [operand], []), operand)

    for node in [node for node in ast.walk(tree) if isinstance(node, ast.Compare)]:   # one operator each
        node.left, node.comparators = guarded(node.left), [guarded(node.comparators[0])]
    ast.fix_missing_locations(tree)


class _PowerCalls(ast.NodeTransformer):
    """Rewrites every a ** b into a call of the _POWER scope name (the table's pow), so ** and pow are one rule."""

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return ast.copy_location(ast.Call(ast.Name(_POWER, ast.Load()), [node.left, node.right], []), node)
        return node


def _check_node(node, free_names, constant_names, function_names, extra_arity):
    """Whitelist walk: raise on disallowed syntax, coerce int constants to float and keep imaginary literals (1j)
    complex in place, collect names (extra_arity: {name: (min, max)} of call names allowed besides FUNCTION_NAMES)."""
    names = (free_names, constant_names, function_names, extra_arity)
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, _BINARY_OPERATORS):
            raise ExpressionError(_not_allowed_message(node.op, 'operator'))
        _check_node(node.left, *names)
        _check_node(node.right, *names)
    elif isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, _UNARY_OPERATORS):
            raise ExpressionError(_not_allowed_message(node.op, 'operator'))
        _check_node(node.operand, *names)
    elif isinstance(node, ast.Compare):
        if len(node.ops) != 1:
            raise ExpressionError('chained comparisons are not allowed')
        if not isinstance(node.ops[0], _COMPARISON_OPERATORS):
            raise ExpressionError(f'comparison {type(node.ops[0]).__name__} is not allowed')
        _check_node(node.left, *names)
        _check_node(node.comparators[0], *names)
    elif isinstance(node, ast.Call):
        if not (isinstance(node.func, ast.Name) and (node.func.id in FUNCTION_NAMES or node.func.id in extra_arity)):
            raise ExpressionError(_unknown_function_message(node.func, extra_arity))
        name = node.func.id
        if node.keywords:
            raise ExpressionError(f'{name}() takes positional arguments only')
        min_args, max_args = FUNCTION_ARITY[name] if name in FUNCTION_NAMES else extra_arity[name]
        n_args = len(node.args)
        if n_args < min_args or (max_args is not None and n_args > max_args):
            raise ExpressionError(f'{name}() takes {arity_text(min_args, max_args)}, got {n_args}')
        function_names.add(name)
        for argument in node.args:
            _check_node(argument, *names)
    elif isinstance(node, ast.Name):   # an uncalled function name is a free name (e.g. an xy series 'abs')
        node.id = _NAME_ALIASES.get(node.id, node.id)
        (constant_names if node.id in BUILTIN_CONSTANTS else free_names).add(node.id)
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float, complex)):
            raise ExpressionError(f'constant {node.value!r} is not allowed')
        if not isinstance(node.value, complex):   # the parser gives imaginary literals (2.5j) as complex already
            node.value = float(node.value)
    else:
        raise ExpressionError(_not_allowed_message(node, None))


def _not_allowed_message(node, category):
    """Hint for a disallowed node or operator (category 'operator' or None) from _SYNTAX_HINTS, else its class name."""
    name = type(node).__name__
    if name in _SYNTAX_HINTS:
        return _SYNTAX_HINTS[name]
    return f'operator {name} is not allowed' if category else f'{name} is not allowed in expressions'


def _unknown_function_message(func_node, extra_names=()):
    """Unknown call target -> message with a missing-'*' hint or close function names, plus the function list
    (extra_names: the extra call names of this expression)."""
    text = _quoted(ast.unparse(func_node))
    if not isinstance(func_node, ast.Name) or func_node.id in BUILTIN_CONSTANTS or func_node.id in COORDINATE_NAMES:
        return f"{text} is not a function: missing '*' before '('?"
    known = sorted(FUNCTION_NAMES.union(extra_names))
    close = ([_FUNCTION_SPELLINGS[func_node.id]] if func_node.id in _FUNCTION_SPELLINGS
             else difflib.get_close_matches(func_node.id, known, n=3))
    hint = f'did you mean {_or_list(close)}' if close else "or a missing '*' before '('"
    return f"unknown function {text} ({hint}?); functions: {', '.join(known)}"


def _or_list(names):
    """Quoted names joined as 'a', 'b' or 'c'."""
    quoted = [f"'{name}'" for name in names]
    return quoted[0] if len(quoted) == 1 else f"{', '.join(quoted[:-1])} or {quoted[-1]}"


def arity_text(min_args, max_args):
    """'1 argument', '2 arguments', '1 to 2 arguments' or 'at least 2 arguments' (errors and describe)."""
    if max_args is None:
        return f'at least {min_args} arguments'
    if min_args < max_args:
        return f'{min_args} to {max_args} arguments'
    return f"{min_args} argument{'' if min_args == 1 else 's'}"


def _quoted(text, limit=60):
    """Quoted, shortened expression text for messages."""
    return repr(text if len(text) <= limit else text[:limit - 3] + '...')


def _unknown_names_message(names, available_names=(), allowed=None):
    """Message listing unknown free names (sorted by the caller) with suggestions from `available_names`
    ('<physics>_<name>' qualified names first, else close spellings) and the optional `allowed` text."""
    listed = ', '.join(f"'{name}'" for name in names)
    message = f"unknown name{'s' if len(names) > 1 else ''} {listed}"
    candidates = sorted(name for name in available_names if isinstance(name, str))
    suggestions = []
    for name in names:
        matches = ([candidate for candidate in candidates if candidate.endswith(f'_{name}')]
                   or difflib.get_close_matches(name, candidates, n=3))
        if matches:
            suggestions.append(_or_list(matches) + (f" for '{name}'" if len(names) > 1 else ''))
    if suggestions:
        message += f"; did you mean {', '.join(suggestions)}?"
    functions = [name for name in names if name in FUNCTION_NAMES]
    if functions:
        message += f"; '{functions[0]}' is a function: call it as {functions[0]}(...)"
    return f'{message} ({allowed})' if allowed else message


@functools.lru_cache(maxsize=None)
def _function_table(xp, complex_values=False):
    """Expression function name -> callable for array module `xp`; complex_values: the table of complex expressions
    (Expression.complex_values): the real one plus the complex functions, real-only functions refusing complex
    arguments (where: its condition)."""
    if complex_values:
        table = dict(_function_table(xp, False))
        for name in _REAL_ONLY_FUNCTIONS:
            table[name] = _real_only(name, table[name])
        table['where'] = _real_only('where', table['where'], checked=1)
        for name, attribute in _COMPLEX_ARRAY_FUNCTIONS.items():
            table[name] = _dispatching(getattr(np, attribute), getattr(xp, attribute), xp.ndarray)
        for name, scipy_name in (*_COMPLEX_SPECIAL_FUNCTIONS.items(), *_SPHERICAL_FUNCTIONS.items()):
            host = (_spherical_function(name, scipy_name) if name in _SPHERICAL_FUNCTIONS
                    else _lazy_function('scipy.special', scipy_name))
            table[name] = _dispatching(host, host if xp is np else _host_only(name), xp.ndarray)
        return table
    table = {}
    for name, attribute in _ARRAY_FUNCTIONS.items():
        xp_function = getattr(xp, attribute)
        if name == 'where':   # cupy.where needs an array condition (a parameter comparison gives a bool)
            xp_function = lambda condition, if_true, if_false: xp.where(xp.asarray(condition), if_true, if_false)
        function = _dispatching(getattr(np, attribute), xp_function, xp.ndarray)
        table[name] = _variadic(function) if name in _VARIADIC_FUNCTIONS else function
    table['pow'] = _power   # also every ** (_PowerCalls); the operator dispatches to numpy / cupy itself
    xp_special_module = 'scipy.special' if xp is np else 'cupyx.scipy.special'
    for name, law in CONDUCTION_LAWS.items():
        table[name] = _dispatching(functools.partial(law, np), functools.partial(law, xp), xp.ndarray)
    for name, function in PIECEWISE_LINEAR.items():
        table[name] = _dispatching(functools.partial(function, np), functools.partial(function, xp), xp.ndarray)
    for name in _SPECIAL_FUNCTIONS:
        table[name] = _dispatching(_lazy_function('scipy.special', name), _lazy_function(xp_special_module, name),
                                   xp.ndarray)
    return table


_PYTHON_REALS = (float, int)   # exact types: numpy scalars (np.float64 is a float subclass) already give nan


def _power(base, exponent):
    """a ** b and pow(a, b) of an expression: numpy power semantics for real operands (nan for a negative base to a
    fractional power, like sqrt), also for two Python numbers, where float ** float would be complex; the principal
    value when an operand is complex. Arrays take the operator itself: their dtype (float32 stays float32) and
    numpy's fast scalar powers (** 2 -> square, ** 0.5 -> sqrt) as before; Python numbers stay Python floats (an
    integer power of a negative number exact, an overflow or 0 ** -1 raises as Python does)."""
    if (type(base) in _PYTHON_REALS and type(exponent) in _PYTHON_REALS and base < 0
            and not float(exponent).is_integer()):
        return math.nan
    return base ** exponent


def _is_complex(value):
    """True for a Python / numpy complex scalar or a complex numpy / cupy array (O(1): the dtype only)."""
    return isinstance(value, complex) or getattr(getattr(value, 'dtype', None), 'kind', '') == 'c'


def _real_only(name, function, checked=None):
    """`function` refusing complex values among its arguments (the first `checked`; None = all)."""
    hint = f' (for a complex argument: {_COMPLEX_SPELLINGS[name]})' if name in _COMPLEX_SPELLINGS else ''

    def call(*args):
        for argument in args[:checked]:
            if _is_complex(argument):
                raise ExpressionError(f'{name}() takes real values, got a complex one: pass re(...), im(...) or '
                                      f'abs(...) of it{hint}')
        return function(*args)
    return call


def _real_operand(value):
    """Comparison operand of a complex expression, unchanged when real (_guard_comparisons)."""
    if _is_complex(value):
        raise ExpressionError('comparisons take real values, got a complex one: compare re(...), im(...) or abs(...)')
    return value


def _host_only(name):
    """Stand-in of a scipy-only function for a cupy array argument: raises (no silent host round trip)."""
    def call(*args):
        raise ExpressionError(f'{name}() is evaluated by scipy on the CPU only and cannot take a gpu array: use it '
                              'in parameters, references and analytic curves, or run on the cpu backend')
    return call


def _spherical_function(name, scipy_name):
    """scipy.special spherical Bessel function as an expression call (n, z[, derivative]): n a whole number >= 0,
    derivative 0 or 1 (expression numbers arrive as floats; scipy wants an integer order and a bool)."""
    def call(order, argument, derivative=0.0):
        n = _whole_number(name, 'order n', order)
        if n > MAX_SPHERICAL_ORDER:   # scipy recurs n times per argument: a typo like 1e8 would hang the evaluation
            raise ExpressionError(f'{name}() takes an order n <= {MAX_SPHERICAL_ORDER}, got {n}')
        flag = _whole_number(name, 'derivative', derivative)
        if flag > 1:
            raise ExpressionError(f'{name}() takes derivative 0 or 1, got {flag}')
        return getattr(importlib.import_module('scipy.special'), scipy_name)(n, argument, derivative=bool(flag))
    return call


def _whole_number(name, what, value):
    """int of a single real whole number >= 0 (an argument of `name`), else ExpressionError."""
    if np.ndim(value) != 0 or _is_complex(value) or not math.isfinite(float(value)) or float(value) < 0 \
            or not float(value).is_integer():
        raise ExpressionError(f'{name}() takes a single whole number >= 0 as {what}, got {value!r}')
    return int(value)


def _lazy_function(module_name, name):
    """Callable importing module_name on first use and calling its function `name` (keeps scipy off the import)."""
    def call(*args):
        return getattr(importlib.import_module(module_name), name)(*args)
    return call


def _variadic(binary_function):
    """Pairwise reduction so min/max accept two or more arguments (each pair dispatched on its own)."""
    return lambda *args: functools.reduce(binary_function, args)


def _dispatching(numpy_function, xp_function, xp_array_type):
    """xp_function when any argument is an xp array, else numpy with 0-d results returned as Python scalars."""
    def call(*args):
        for argument in args:
            if isinstance(argument, xp_array_type):
                return xp_function(*args)
        result = numpy_function(*args)
        if isinstance(result, (np.ndarray, np.generic)) and result.ndim == 0:
            return result.item()
        return result
    return call


def _is_number(value):
    """int/float (numpy included), excluding bool."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def evaluate_scalar(value, parameters):
    """Number, expression text or Expression -> finite float over `parameters`; ExpressionError otherwise."""
    if _is_number(value):
        result, description = value, 'the number'
    elif isinstance(value, (str, Expression)):
        expression = compile_expression(value)
        result, description = expression.evaluate(parameters), _quoted(expression.text)
    else:
        raise ExpressionError(f'expected a number or expression, got {type(value).__name__}')
    if np.ndim(result) != 0:
        raise ExpressionError(f'{description} gives an array, expected a single number')
    try:
        number = float(result)
    except (OverflowError, TypeError, ValueError) as exc:   # e.g. an int beyond the float range
        raise ExpressionError(f'{description} is not a representable number: {exc}') from None
    if not math.isfinite(number):
        raise ExpressionError(f'{description} is not finite ({number})')
    return number


def renamable_names(text, extra_arity=None) -> frozenset:
    """Names of the expression `text` that a rename may meet: its free names, and its built-in constants, because an
    older file may hold a parameter whose name became a unit (hour): renaming it must reach the expressions that use
    it, or they would silently take the unit. Empty for text that does not parse."""
    try:
        expression = compile_expression(text, extra_arity)
    except ExpressionError:
        return frozenset()
    return expression.names | frozenset(expression._constant_names)


def referenced_names(value):
    """Free names of an expression (empty for numbers); ExpressionError on bad syntax or a non-numeric value."""
    if _is_number(value):
        return frozenset()
    if isinstance(value, Expression):
        return value.names
    if isinstance(value, str):
        return compile_expression(value).names
    raise ExpressionError(f'expected a number or expression, got {type(value).__name__}')


def is_identifier(name):
    """True for a non-keyword Python identifier that is NFKC-normalised (the parser rewrites other spellings,
    e.g. the micro sign, so such a name could never be referenced in an expression)."""
    return (isinstance(name, str) and name.isidentifier() and not keyword.iskeyword(name)
            and unicodedata.normalize('NFKC', name) == name)


def evaluate_parameters(parameter_specs, errors=None, without_value=None):
    """(name, expression) pairs or ParameterSpecs in any order -> {name: float} in input order, evaluated in
    dependency order. errors=dict -> partial mode: failures stored as {name: message}, never raises.
    without_value=set -> gets the names of the failures whose expression is sound but has no finite value at these
    numbers (acos(1.2), 1/0), and of those that fail only because they use such a parameter."""
    order, raw_values, dependencies, failures = [], {}, {}, {}
    valueless = set() if without_value is None else without_value
    dependent_failures = set()   # names failing only because a dependency failed
    for item in parameter_specs:
        name, raw = item if isinstance(item, (tuple, list)) else (item.name, item.expression)
        if not isinstance(name, str):   # malformed spec (e.g. a JSON list): keyed by its repr, fails as invalid
            name = repr(name)
        if name in raw_values or name in failures:
            failures[name] = 'defined more than once'
            raw_values.pop(name, None)
            dependencies.pop(name, None)
            continue
        order.append(name)
        if not is_identifier(name):
            failures[name] = f'{name!r} is not a valid name'
        elif is_reserved_name(name):
            failures[name] = reserved_name_message(name) + (   # an older file, before the name became a unit
                f', in the expressions too (there {name} is now the built-in value)' if name in BUILTIN_CONSTANTS
                else '')
        else:
            try:
                dependencies[name] = referenced_names(raw)
                raw_values[name] = raw
            except ExpressionError as exc:
                failures[name] = str(exc)

    for name, names_used in dependencies.items():
        unknown = sorted(used for used in names_used if used not in dependencies and used not in failures)
        if unknown:
            failures[name] = _unknown_names_message(unknown, dependencies)

    # Kahn order: a parameter is evaluated (or fails with its first failed dependency) once all its pending
    # dependencies are done; names left waiting sit on or behind a cycle (below)
    values = {}
    pending = [name for name in order if name in dependencies and name not in failures]
    pending_set = set(pending)
    waiting = {name: {used for used in dependencies[name] if used in pending_set} for name in pending}
    dependents = {}
    for name in pending:
        for used in waiting[name]:
            dependents.setdefault(used, []).append(name)
    ready = collections.deque(name for name in pending if not waiting[name])
    while ready:
        name = ready.popleft()
        failed = sorted(used for used in dependencies[name] if used in failures)
        if failed:
            failures[name] = f"depends on '{failed[0]}', which has an error"
            dependent_failures.add(name)
            if valueless.issuperset(failed):
                valueless.add(name)
        else:
            try:
                values[name] = evaluate_scalar(raw_values[name], values)
            except ExpressionError as exc:
                failures[name] = str(exc)
                if not _is_number(raw_values[name]):
                    valueless.add(name)
        for dependent in dependents.get(name, ()):
            waiting[dependent].discard(name)
            if not waiting[dependent]:
                ready.append(dependent)

    unresolved = {name for name in pending if name not in values and name not in failures}
    for name in sorted(unresolved):
        cycle = _dependency_cycle(name, dependencies, unresolved)
        if cycle[0] == name:
            failures[name] = f"circular dependency: {' -> '.join(cycle)}"
        else:   # reaches a cycle it is not part of
            failures[name] = f"depends on circular parameters {' -> '.join(cycle)}"
            dependent_failures.add(name)
    if errors is not None:
        errors.update(failures)
    else:
        failed_names = [name for name in order if name in failures]
        root_causes = [name for name in failed_names if name not in dependent_failures]
        if failed_names:
            name = (root_causes or failed_names)[0]
            raise ExpressionError(f"parameter '{name}': {failures[name]}")
    return {name: values[name] for name in order if name in values}


def _dependency_cycle(start, dependencies, unresolved):
    """Cycle [a, b, ..., a] reached from `start` by following its smallest unresolved dependency."""
    path = [start]
    while True:
        next_name = min(used for used in dependencies[path[-1]] if used in unresolved)
        if next_name in path:
            return path[path.index(next_name):] + [next_name]
        path.append(next_name)


def definition_texts(text):
    """[(name, expression text), ...] of a 'definitions' value 'u = i/8; s = 3*u**2 - 2*u**3' (empty parts skipped);
    ExpressionError for a part without 'name = '."""
    if not isinstance(text, str):
        raise ExpressionError(f"expected text like 'u = i/8; s = 3*u**2 - 2*u**3', got {type(text).__name__}")
    definitions = []
    for part in text.split(';'):
        if part.strip():
            name, equals, expression = part.partition('=')
            if not equals or not is_identifier(name.strip()) or expression.startswith('='):
                raise ExpressionError(f"{_quoted(part.strip())} is no definition: write 'name = expression', several "
                                      "separated by ';'")
            definitions.append((name.strip(), expression.strip()))
    return definitions


def rename_in_definitions(text, rename_expression):
    """A 'definitions' text with rename_expression(expression text) applied to every right side; unchanged if it does
    not parse."""
    try:
        definition_texts(text)
    except ExpressionError:
        return text
    parts = [part.partition('=') for part in text.split(';')]
    return ';'.join(name + equals + rename_expression(expression) for name, equals, expression in parts)


def rename_in_expression(text, old, new):
    """Rename free name `old` to `new` (AST-aware, function names untouched) by splicing the source text, so the
    user's formatting is kept; text unchanged if parsing fails."""
    if not isinstance(text, str) or old == new:
        return text
    stripped = text.strip()
    try:
        tree = ast.parse(stripped, mode='eval')
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        return text
    called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
    name_spans = sorted(((node.lineno, node.col_offset, node.end_col_offset) for node in ast.walk(tree)
                         if isinstance(node, ast.Name) and node.id == old and id(node) not in called), reverse=True)
    if not name_spans:
        return text
    source_bytes = bytearray(stripped.encode('utf-8'))   # ast column offsets are UTF-8 byte offsets
    line_starts = [0]
    for line in bytes(source_bytes).splitlines(keepends=True):
        line_starts.append(line_starts[-1] + len(line))
    for lineno, start_col, end_col in name_spans:   # from the end backwards: earlier offsets stay valid
        line_start = line_starts[lineno - 1]
        source_bytes[line_start + start_col:line_start + end_col] = new.encode('utf-8')
    leading = text[:len(text) - len(text.lstrip())]
    trailing = text[len(text.rstrip()):]
    return leading + source_bytes.decode('utf-8') + trailing
