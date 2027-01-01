"""Exact source-to-source derivatives of checked expression trees (model.expressions.parse_expression, before its
power rewrite): differentiate(tree, name) -> the derivative tree (compile it with expressions.expression_from_tree),
the folding constructors it builds with (constant, add, sub, mul, div, neg, power, call), constant_value / is_zero,
names_of and node_count. Rules cover every real function of expressions.FUNCTION_NAMES; a complex function (or any
call without a rule) whose argument depends on the name raises ExpressionError, as does a derivative larger than
MAX_DERIVATIVE_NODES nodes."""
# Derivative trees share sub-trees with the differentiated tree and with each other (a DAG; node_count counts the
# expanded tree, expression_from_tree compiles a copy that expands it). Piecewise-constant parts (floor, ceil, sign,
# //, comparisons, the condition of where) differentiate to 0; abs, min, max and where take the derivative of the
# branch they pick. Singular points (a**b at a = 0 with b < 1, sqrt(0), log(0), y1(0)) give inf / nan values, which
# the evaluating code refuses (coefficients.evaluate): regularise such expressions (eps + ux**2 + uy**2).
import ast
import math

from ..core.conduction_laws import CONDUCTION_LAWS
from ..core.constants import ELEMENTARY_CHARGE, K_B
from .expressions import COMPLEX_FUNCTION_NAMES, ExpressionError

MAX_DERIVATIVE_NODES = 20_000
# real functions with a derivative rule; the rest of expressions.FUNCTION_NAMES (the complex ones) refuse a dependent
# argument (selftest pde_expression_derivatives checks the split covers FUNCTION_NAMES)
DERIVATIVE_RULES = frozenset({
    'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'atan2', 'sinh', 'cosh', 'tanh', 'exp', 'log', 'log10', 'sqrt',
    'abs', 'min', 'max', 'where', 'floor', 'ceil', 'sign', 'pow', 'hypot', 'j0', 'j1', 'y0', 'y1', 'i0', 'i1', 'k0',
    'k1', 'erf', 'erfc', 'interpolate', *CONDUCTION_LAWS})
NOT_DIFFERENTIABLE = COMPLEX_FUNCTION_NAMES | {'temperature_cycle'}   # of time only
_PIECEWISE_CONSTANT = frozenset({'floor', 'ceil', 'sign'})
_TWO_OVER_SQRT_PI = 2.0 / math.sqrt(math.pi)


# ---- folding constructors ----
def constant(value) -> ast.expr:
    """Tree of a real number (a negative one as -(|value|), so the text reparses with the same meaning)."""
    value = float(value)
    if value < 0.0:
        return ast.UnaryOp(ast.USub(), ast.Constant(-value))
    return ast.Constant(value + 0.0)   # -0.0 -> 0.0


def constant_value(node):
    """float of a real constant tree (a number with any unary signs), else None."""
    if isinstance(node, ast.Expression):
        node = node.body
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        inner = constant_value(node.operand)
        if inner is not None:
            return -inner if isinstance(node.op, ast.USub) else inner
    return None


def is_zero(node) -> bool:
    """True for a tree that is the constant 0."""
    return constant_value(node) == 0.0


def _folded(value, unfolded):
    return constant(value) if math.isfinite(value) else unfolded()


def add(a, b) -> ast.expr:
    """a + b (zeros dropped, constants folded)."""
    first, second = constant_value(a), constant_value(b)
    if first == 0.0:
        return b
    if second == 0.0:
        return a
    if first is not None and second is not None:
        return _folded(first + second, lambda: ast.BinOp(a, ast.Add(), b))
    return ast.BinOp(a, ast.Add(), b)


def neg(a) -> ast.expr:
    """-a (constants folded, double negations removed)."""
    value = constant_value(a)
    if value is not None:
        return constant(-value)
    if isinstance(a, ast.UnaryOp) and isinstance(a.op, ast.USub):
        return a.operand
    return ast.UnaryOp(ast.USub(), a)


def sub(a, b) -> ast.expr:
    """a - b (zeros dropped, constants folded)."""
    first, second = constant_value(a), constant_value(b)
    if second == 0.0:
        return a
    if first == 0.0:
        return neg(b)
    if first is not None and second is not None:
        return _folded(first - second, lambda: ast.BinOp(a, ast.Sub(), b))
    return ast.BinOp(a, ast.Sub(), b)


def mul(a, b) -> ast.expr:
    """a * b (zero and unit factors folded, constants folded)."""
    first, second = constant_value(a), constant_value(b)
    if first == 0.0 or second == 0.0:
        return constant(0.0)
    if first == 1.0:
        return b
    if second == 1.0:
        return a
    if first == -1.0:
        return neg(b)
    if second == -1.0:
        return neg(a)
    if first is not None and second is not None:
        return _folded(first * second, lambda: ast.BinOp(a, ast.Mult(), b))
    return ast.BinOp(a, ast.Mult(), b)


def div(a, b) -> ast.expr:
    """a / b (zero numerator and unit denominator folded, constants folded)."""
    first, second = constant_value(a), constant_value(b)
    if second == 1.0:
        return a
    if first == 0.0 and second != 0.0:
        return constant(0.0)
    if first is not None and second is not None and second != 0.0:
        return _folded(first / second, lambda: ast.BinOp(a, ast.Div(), b))
    return ast.BinOp(a, ast.Div(), b)


def power(a, b) -> ast.expr:
    """a ** b (exponents 0 and 1 folded, real constant powers folded)."""
    base, exponent = constant_value(a), constant_value(b)
    if exponent == 0.0:
        return constant(1.0)
    if exponent == 1.0:
        return a
    if base is not None and exponent is not None and (base > 0.0 or exponent.is_integer()):
        try:
            return _folded(math.pow(base, exponent), lambda: ast.BinOp(a, ast.Pow(), b))
        except (OverflowError, ValueError, ZeroDivisionError):
            pass
    return ast.BinOp(a, ast.Pow(), b)


def call(name, *args) -> ast.expr:
    """name(args...)."""
    return ast.Call(ast.Name(name, ast.Load()), list(args), [])


def _compare(a, operator, b) -> ast.expr:
    return ast.Compare(a, [operator], [b])


# ---- inspection ----
def names_of(tree) -> frozenset:
    """Free names of a tree (called function names excluded)."""
    body = tree.body if isinstance(tree, ast.Expression) else tree
    called = {id(node.func) for node in ast.walk(body) if isinstance(node, ast.Call)}
    return frozenset(node.id for node in ast.walk(body) if isinstance(node, ast.Name) and id(node) not in called)


def node_count(tree) -> int:
    """Expression nodes of the tree with shared sub-trees counted once per use (the size it compiles to)."""
    body = tree.body if isinstance(tree, ast.Expression) else tree
    sizes = {}

    def size(node):
        key = id(node)
        found = sizes.get(key)
        if found is None:
            found = sizes[key] = 1 + sum(size(child) for child in ast.iter_child_nodes(node)
                                         if isinstance(child, ast.expr))
        return found
    return size(body)


def _text(node, limit=60) -> str:
    try:
        text = ast.unparse(node)
    except (RecursionError, ValueError, TypeError):
        text = type(node).__name__
    return repr(text if len(text) <= limit else text[:limit - 3] + '...')


# ---- differentiation ----
def differentiate(tree, name) -> ast.expr:
    """Exact derivative tree of a checked expression tree (ast.Expression or node) with respect to free name `name`
    (every other name a constant); ExpressionError for a function without a rule (complex functions included) whose
    argument depends on `name`, or a result above MAX_DERIVATIVE_NODES nodes."""
    body = tree.body if isinstance(tree, ast.Expression) else tree
    try:
        result = _Differentiator(name).derivative(body)
        count = node_count(result)
    except RecursionError:
        raise ExpressionError(f'{_text(body)} is nested too deeply to differentiate') from None
    if count > MAX_DERIVATIVE_NODES:
        raise ExpressionError(f"the derivative of {_text(body)} with respect to '{name}' has {count} nodes (more "
                              f'than {MAX_DERIVATIVE_NODES}): simplify the expression')
    return result


class _Differentiator:
    """Derivatives with respect to one name, memoised per node (shared sub-trees differentiate once)."""

    def __init__(self, name):
        self.name = name
        self._depends = {}
        self._done = {}

    def depends(self, node) -> bool:
        key = id(node)
        found = self._depends.get(key)
        if found is None:
            if isinstance(node, ast.Name):
                found = node.id == self.name
            elif isinstance(node, ast.Call):
                found = any(self.depends(argument) for argument in node.args)
            else:
                found = any(self.depends(child) for child in ast.iter_child_nodes(node) if isinstance(child, ast.expr))
            self._depends[key] = found
        return found

    def derivative(self, node) -> ast.expr:
        if not self.depends(node):
            return constant(0.0)
        key = id(node)
        found = self._done.get(key)
        if found is None:
            found = self._done[key] = self._rule(node)
        return found

    def _rule(self, node) -> ast.expr:
        if isinstance(node, ast.Name):
            return constant(1.0)
        if isinstance(node, ast.UnaryOp):
            inner = self.derivative(node.operand)
            if isinstance(node.op, ast.USub):
                return neg(inner)
            if isinstance(node.op, ast.UAdd):
                return inner
        elif isinstance(node, ast.BinOp):
            return self._binary(node)
        elif isinstance(node, ast.Compare):
            return constant(0.0)
        elif isinstance(node, ast.Call):
            return self._call(node)
        raise ExpressionError(f"cannot differentiate {_text(node)} with respect to '{self.name}'")

    def _binary(self, node) -> ast.expr:
        a, b, operator = node.left, node.right, node.op
        if isinstance(operator, ast.Add):
            return add(self.derivative(a), self.derivative(b))
        if isinstance(operator, ast.Sub):
            return sub(self.derivative(a), self.derivative(b))
        if isinstance(operator, ast.Mult):
            return add(mul(self.derivative(a), b), mul(a, self.derivative(b)))
        if isinstance(operator, ast.Div):
            first = div(self.derivative(a), b)
            if not self.depends(b):
                return first
            return sub(first, div(mul(a, self.derivative(b)), power(b, constant(2.0))))
        if isinstance(operator, ast.Pow):
            return self._power(a, b, node)
        if isinstance(operator, ast.Mod):   # a % b = a - floor(a / b) b
            return sub(self.derivative(a), mul(call('floor', div(a, b)), self.derivative(b)))
        if isinstance(operator, ast.FloorDiv):
            return constant(0.0)
        raise ExpressionError(f"cannot differentiate {_text(node)} with respect to '{self.name}'")

    def _power(self, a, b, node) -> ast.expr:
        """d(a ** b): b a**(b - 1) da for an exponent independent of the name, a**b log(a) db for a base independent
        of it, else a**b (db log(a) + b da / a)."""
        if not self.depends(b):
            exponent = constant_value(b)
            reduced = constant(exponent - 1.0) if exponent is not None else sub(b, constant(1.0))
            return mul(mul(b, power(a, reduced)), self.derivative(a))
        if not self.depends(a):
            return mul(mul(node, call('log', a)), self.derivative(b))
        return mul(node, add(mul(self.derivative(b), call('log', a)), div(mul(b, self.derivative(a)), a)))

    def _call(self, node) -> ast.expr:
        name, args = node.func.id, node.args
        if name not in DERIVATIVE_RULES:
            raise ExpressionError(f"cannot differentiate {name}() with respect to '{self.name}' (in {_text(node)})")
        if name in _PIECEWISE_CONSTANT:
            return constant(0.0)
        if name == 'pow':
            return self._power(args[0], args[1], node)
        if name == 'where':
            first, second = self.derivative(args[1]), self.derivative(args[2])
            if is_zero(first) and is_zero(second):
                return constant(0.0)
            return call('where', args[0], first, second)
        if name in ('min', 'max'):   # pairwise: the derivative of the branch picked (ties: the first)
            operator = ast.LtE() if name == 'min' else ast.GtE()
            picked, slope = args[0], self.derivative(args[0])
            for argument in args[1:]:
                other = self.derivative(argument)
                slope = (constant(0.0) if is_zero(slope) and is_zero(other)
                         else call('where', _compare(picked, operator, argument), slope, other))
                picked = call(name, picked, argument)
            return slope
        if name == 'atan2':   # atan2(y, x): (x dy - y dx) / (x^2 + y^2)
            y, x = args
            return div(sub(mul(x, self.derivative(y)), mul(y, self.derivative(x))),
                       add(power(x, constant(2.0)), power(y, constant(2.0))))
        if name == 'hypot':
            a, b = args
            return div(add(mul(a, self.derivative(a)), mul(b, self.derivative(b))), node)
        if name in CONDUCTION_LAWS:
            return self._conduction_law(name, args, node)
        if name == 'interpolate':
            return mul(self._table_slope(args, node), self.derivative(args[0]))
        a = args[0]
        return mul(self._outer(name, a, node), self.derivative(a))

    def _conduction_law(self, name, args, node) -> ast.expr:
        """Law x its logarithmic derivative (core.conduction_laws) by the field and the temperature; its coefficients
        must not depend on the name."""
        states = 1 if name == 'field_grading_factor' else 2
        if any(self.depends(argument) for argument in args[states:]):
            raise ExpressionError(f"cannot differentiate {name}() with respect to '{self.name}' by its coefficients "
                                  f'(in {_text(node)}): only its field and temperature may depend on it')
        field = args[0]
        one, magnitude = constant(1.0), call('abs', field)
        if name == 'field_grading_factor':   # n / |E| (1 / (1 + (E_s / |E|)^n) - 1 / (1 + (E_u / |E|)^n))
            first, second = (div(one, add(one, power(div(value, magnitude), args[2]))) for value in (args[1], args[3]))
            by_field, by_temperature = mul(div(args[2], magnitude), sub(first, second)), None
        elif name == 'exponential_factor':
            by_field, by_temperature = args[2], args[3]
        else:   # B (coth(B |E|) - 1 / (B |E|)), W / (k T^2)
            x = call('abs', mul(args[3], field))
            by_field = mul(call('abs', args[3]), call(
                'where', _compare(x, ast.Lt(), constant(0.01)), div(x, constant(3.0)),
                sub(div(one, call('tanh', x)), div(one, x))))
            by_temperature = div(mul(args[2], constant(ELEMENTARY_CHARGE / K_B)), power(args[1], constant(2.0)))
        slope = mul(mul(by_field, call('sign', field)), self.derivative(field))
        if by_temperature is not None:
            slope = add(slope, mul(by_temperature, self.derivative(args[1])))
        return mul(node, slope)

    def _table_slope(self, args, node) -> ast.expr:
        """Slope of interpolate(x, x1, y1, ...) at x: that of its piece, 0 beyond the ends; the table must not depend
        on the name."""
        x, *table = args
        if any(self.depends(argument) for argument in table):
            raise ExpressionError(f"cannot differentiate interpolate() with respect to '{self.name}' by its table (in "
                                  f'{_text(node)})')
        places, values = table[::2], table[1::2]
        slope = constant(0.0)
        for k in reversed(range(len(places) - 1)):
            piece = div(sub(values[k + 1], values[k]), sub(places[k + 1], places[k]))
            slope = call('where', _compare(x, ast.Lt(), places[k + 1]), piece, slope)
        return call('where', _compare(x, ast.Lt(), places[0]), constant(0.0), slope)

    @staticmethod
    def _outer(name, a, node) -> ast.expr:
        """f'(a) of a one-argument function f (node = f(a), reused where f' contains f)."""
        if name == 'sin':
            return call('cos', a)
        if name == 'cos':
            return neg(call('sin', a))
        if name == 'tan':
            return div(constant(1.0), power(call('cos', a), constant(2.0)))
        if name in ('asin', 'acos'):
            slope = div(constant(1.0), call('sqrt', sub(constant(1.0), power(a, constant(2.0)))))
            return slope if name == 'asin' else neg(slope)
        if name == 'atan':
            return div(constant(1.0), add(constant(1.0), power(a, constant(2.0))))
        if name == 'sinh':
            return call('cosh', a)
        if name == 'cosh':
            return call('sinh', a)
        if name == 'tanh':
            return div(constant(1.0), power(call('cosh', a), constant(2.0)))
        if name == 'exp':
            return node
        if name == 'log':
            return div(constant(1.0), a)
        if name == 'log10':
            return div(constant(1.0), mul(a, constant(math.log(10.0))))
        if name == 'sqrt':
            return div(constant(0.5), node)
        if name == 'abs':
            return call('sign', a)
        if name in ('erf', 'erfc'):
            slope = mul(constant(_TWO_OVER_SQRT_PI), call('exp', neg(power(a, constant(2.0)))))
            return slope if name == 'erf' else neg(slope)
        if name == 'j0':
            return neg(call('j1', a))
        if name == 'y0':
            return neg(call('y1', a))
        if name == 'i0':
            return call('i1', a)
        if name == 'k0':
            return neg(call('k1', a))
        if name in ('j1', 'i1'):   # J1' = J0 - J1 / x, I1' = I0 - I1 / x; both 1/2 at x = 0
            regular = sub(call('j0' if name == 'j1' else 'i0', a), div(node, a))
            return call('where', _compare(a, ast.Eq(), constant(0.0)), constant(0.5), regular)
        if name == 'y1':
            return sub(call('y0', a), div(node, a))
        if name == 'k1':
            return neg(add(call('k0', a), div(node, a)))
        raise ExpressionError(f'no derivative rule for {name}()')
