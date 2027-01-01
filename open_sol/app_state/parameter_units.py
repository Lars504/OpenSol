"""Units of the model parameters, inferred from their expressions for display only (nothing in a run reads them).

A unit comes from the unit names and constants of an expression (1550*nm, c_const/lambda0), followed through other
parameters. It is None (unknown, shown as no unit) as soon as a parameter that is a plain number takes part (T = 293.15
may be kelvin or anything else), or where terms of different units are added (an empirical fit such as
1.45 - 2e3*lambda0). Numbers inside an expression count as plain factors. s^-1 is 'Hz', but '1/s' when pi or hbar took
part: an angular frequency must not read as Hz."""
import ast
from fractions import Fraction
from typing import NamedTuple

from ..model.expressions import (BUILTIN_CONSTANTS, FUNCTION_NAMES, ExpressionError, expression_from_tree,
                                 parse_expression, referenced_names)

BASE_UNITS = ('m', 'kg', 's', 'A', 'K', 'mol')
_FALLBACK_ORDER = (1, 0, 2, 3, 4, 5)   # indices of BASE_UNITS as a composed unit lists them: kg m s A K mol


class Quantity(NamedTuple):
    exponents: tuple          # of BASE_UNITS
    angular: bool = False     # pi or hbar took part: s^-1 may be rad/s


PLAIN = Quantity((0, 0, 0, 0, 0, 0))
_HERTZ = (0, 0, -1, 0, 0, 0)
_CONSTANT_QUANTITIES = {
    'pi': Quantity(PLAIN.exponents, angular=True), 'c_const': Quantity((1, 0, -1, 0, 0, 0)),
    'eps0_const': Quantity((-3, -1, 4, 2, 0, 0)), 'mu0_const': Quantity((1, 1, -2, -2, 0, 0)),
    'h_const': Quantity((2, 1, -1, 0, 0, 0)), 'hbar_const': Quantity((2, 1, -1, 0, 0, 0), angular=True),
    'e_const': Quantity((0, 0, 1, 1, 0, 0)), 'kB_const': Quantity((2, 1, -2, 0, -1, 0)),
    'NA_const': Quantity((0, 0, 0, 0, 0, -1)),
    **dict.fromkeys(('nm', 'um', 'mm', 'cm'), Quantity((1, 0, 0, 0, 0, 0))),
    **dict.fromkeys(('fs', 'ps', 'ns', 'us', 'ms', 'minute', 'hour'), Quantity((0, 0, 1, 0, 0, 0))),
    **dict.fromkeys(('THz', 'GHz', 'MHz', 'kHz'), Quantity(_HERTZ)),
    **dict.fromkeys(('mV', 'kV', 'MV'), Quantity((2, 1, -3, -1, 0, 0))), 'kA': Quantity((0, 0, 0, 1, 0, 0)),
    'kW': Quantity((2, 1, -3, 0, 0, 0)), **dict.fromkeys(('MPa', 'GPa'), Quantity((-1, 1, -2, 0, 0, 0))),
}
if set(_CONSTANT_QUANTITIES) != set(BUILTIN_CONSTANTS):
    raise RuntimeError('parameter_units: _CONSTANT_QUANTITIES does not match expressions.BUILTIN_CONSTANTS: '
                       f'{sorted(set(_CONSTANT_QUANTITIES) ^ set(BUILTIN_CONSTANTS))}')

_NAMED_UNITS = {   # exponents -> unit text (others: composed from the base units)
    _HERTZ: 'Hz', (2, 1, -2, 0, 0, 0): 'J', (2, 1, -3, 0, 0, 0): 'W', (2, 1, -3, -1, 0, 0): 'V',
    (0, 0, 1, 1, 0, 0): 'C', (1, 1, -2, 0, 0, 0): 'N', (-1, 1, -2, 0, 0, 0): 'Pa', (0, 1, -2, -1, 0, 0): 'T',
    (2, 1, -2, -1, 0, 0): 'Wb', (-2, -1, 4, 2, 0, 0): 'F', (2, 1, -2, -2, 0, 0): 'H', (2, 1, -3, -2, 0, 0): 'ohm',
    (-2, -1, 3, 2, 0, 0): 'S', (-3, -1, 4, 2, 0, 0): 'F/m', (1, 1, -2, -2, 0, 0): 'H/m',
    (-3, -1, 3, 2, 0, 0): 'S/m', (1, 1, -3, -1, 0, 0): 'V/m', (0, 1, -3, 0, 0, 0): 'W/m^2',
    (2, 1, -1, 0, 0, 0): 'J s', (2, 1, -2, 0, -1, 0): 'J/K',
}

_SAME_UNIT_FUNCTIONS = frozenset({'abs', 'floor', 'ceil', 're', 'im', 'conj'})   # the unit of their argument
_SUM_FUNCTIONS = frozenset({'min', 'max', 'hypot'})                              # arguments of one unit
_MAX_ROOT = 12   # exponents are taken as fractions with at most this denominator (1/3 as a float)


def parameter_units(parameter_specs, values) -> dict:
    """{name: unit text} of the evaluated parameters (`values`: evaluate_parameters' result); '' = a plain number,
    None = unknown."""
    expressions = {spec.name: spec.expression for spec in parameter_specs if spec.name in values}
    quantities = {}
    pending = list(expressions)
    while pending:   # depth first over the names used: evaluated parameters have no cycles
        name = pending[-1]
        if name in quantities:
            pending.pop()
            continue
        used_first = [used for used in referenced_names(expressions[name]) if used not in quantities]
        if used_first:
            pending.extend(used_first)
            continue
        quantities[name] = _expression_quantity(expressions[name], quantities)
        pending.pop()
    return {name: None if quantities[name] is None else unit_text(quantities[name]) for name in expressions}


def unit_text(quantity) -> str:
    """'m', 'Hz', 'V/m', else composed as 'kg m/(A s^2)'; '' for a plain number."""
    if quantity.exponents == _HERTZ and quantity.angular:
        return '1/s'
    if quantity.exponents in _NAMED_UNITS:
        return _NAMED_UNITS[quantity.exponents]

    def factors(sign):
        powers = [(BASE_UNITS[index], sign * quantity.exponents[index]) for index in _FALLBACK_ORDER]
        return [unit if power == 1 else f'{unit}^{float(power):.3g}' for unit, power in powers if power > 0]
    above, below = factors(1), factors(-1)
    if not below:
        return ' '.join(above)
    divisor = below[0] if len(below) == 1 else f"({' '.join(below)})"
    return f"{' '.join(above) or '1'}/{divisor}"


def _expression_quantity(expression, quantities):
    """Quantity of a parameter's number or expression, None = unknown (also numbers only: nothing says their unit)."""
    if not isinstance(expression, str):
        return None
    tree = parse_expression(expression).body
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    if not names - FUNCTION_NAMES - {'pi'}:
        return None
    return _quantity(tree, quantities)


def _quantity(node, quantities):
    """Quantity of a syntax tree over the parameters' `quantities`, None = unknown."""
    if isinstance(node, ast.Constant):
        return PLAIN
    if isinstance(node, ast.Name):
        return _CONSTANT_QUANTITIES[node.id] if node.id in _CONSTANT_QUANTITIES else quantities[node.id]
    if isinstance(node, ast.UnaryOp):
        return _quantity(node.operand, quantities)
    if isinstance(node, ast.Compare):
        return PLAIN
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, (ast.Add, ast.Sub, ast.Mod)):
            return _common((node.left, node.right), quantities)
        if isinstance(node.op, ast.Pow):
            return _power(node.left, node.right, quantities)
        sign = 1 if isinstance(node.op, ast.Mult) else -1   # division and floor division
        left, right = _quantity(node.left, quantities), _quantity(node.right, quantities)
        if left is None or right is None:
            return None
        return Quantity(tuple(a + sign * b for a, b in zip(left.exponents, right.exponents, strict=True)),
                        left.angular or right.angular)
    if isinstance(node, ast.Call):
        name = node.func.id
        if name in _SAME_UNIT_FUNCTIONS:
            return _quantity(node.args[0], quantities)
        if name in _SUM_FUNCTIONS:
            return _common(node.args, quantities)
        if name == 'where':
            return _common(node.args[1:], quantities)
        if name == 'pow':
            return _power(*node.args, quantities)
        if name == 'sqrt':
            return _raised(_quantity(node.args[0], quantities), Fraction(1, 2))
        return PLAIN   # sin, exp, log, sign, Bessel functions, ...: numbers
    raise TypeError(f'parameter_units: unexpected syntax node {type(node).__name__}')


def _common(nodes, quantities):
    """The one quantity of added / compared terms (a literal 0 fits any), None when one is unknown or they differ."""
    terms = [_quantity(node, quantities) for node in nodes
             if not (isinstance(node, ast.Constant) and node.value == 0)]
    if not terms:
        return PLAIN
    if None in terms or len({term.exponents for term in terms}) != 1:
        return None
    return Quantity(terms[0].exponents, any(term.angular for term in terms))


def _power(base_node, exponent_node, quantities):
    """Quantity of base ** exponent; a base with a unit needs an exponent of numbers only."""
    base = _quantity(base_node, quantities)
    if base is None:
        return None
    if base.exponents == PLAIN.exponents:
        return base
    try:
        exponent = float(expression_from_tree(exponent_node).evaluate({}))
    except ExpressionError:   # it names parameters, or is no number
        return None
    fraction = Fraction(exponent).limit_denominator(_MAX_ROOT)
    return _raised(base, fraction) if abs(float(fraction) - exponent) < 1e-9 else None


def _raised(quantity, exponent):
    """quantity ** exponent (a Fraction), None stays None."""
    if quantity is None:
        return None
    return Quantity(tuple(power * exponent for power in quantity.exponents), quantity.angular)
