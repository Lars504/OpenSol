"""Terms of the general_form_pde and weak_form_pde types (shared by the solver and the definitions' validation): the
vocabulary beside coefficients.py (first / second rate names ut / utt, test symbols test__u / test__ux), lowering of
grad(), dot() and test() to scalar trees, the check that a weak expression is linear in the test functions, and
FormTerms = the per-point flux F_k and source S_k (boundaries: the density G_k) of the residual convention of
fem/coefficient_pde.py with their exact derivatives (source-to-source, model.expression_derivatives) with respect to
every solution and rate name they read, compiled once."""
# Conventions (0 = int W, COMSOL sign): R_k,i = int F_k . grad phi_i + S_k phi_i - boundary int G_k phi_i with
# F_k,a = -dW/dtest(u_k,a), S_k = -dW/dtest(u_k) on domains and G_k = +dW/dtest(u_k) on boundaries. A general form
# e_a u_tt + d_a u_t + div(Gamma) = F (-n . Gamma = g - q u on flux boundaries) is the weak form
# W = Gamma . grad(test(u)) + (F - d_a u_t - e_a u_tt) test(u), boundary (g - q u) test(u); a constraint R = 0 with
# multiplier lam the boundary form lam sum_l dR/du_l test(u_l) + test(lam) R (lam = n . c grad u for -div(c grad u)).
import ast
import functools
from dataclasses import dataclass

from ...model.expression_derivatives import add, differentiate, is_zero, mul, names_of, neg, sub
from ...model.expressions import COMPLEX_FUNCTION_NAMES, ExpressionError, expression_from_tree, parse_expression
from .coefficients import AXES, COUPLED_SLOTS, VARIABLE_NAMES, gradient_names, time_derivative_names
from .coefficients import is_zero as text_is_zero

TEST_PREFIX = 'test__'   # reserved name prefix of the test symbols
FORM_FUNCTIONS = {'test': (1, 1), 'grad': (1, 1), 'dot': (2, 2)}   # call names of weak expressions (lowered away)
RATE_KINDS = ('value', 'ut', 'utt')   # derivative kinds: d/d(u, grad u), d/du_t, d/du_tt
GENERAL_TEXTS = ('flux_x', 'flux_y', 'flux_z', 'source', 'd_a', 'e_a')


def second_rate_names(n_variables) -> tuple:
    """('utt', ...) of the first n_variables."""
    return tuple(f'{variable}tt' for variable in VARIABLE_NAMES[:n_variables])


def test_symbol(name) -> str:
    """Name of the test function of a variable or gradient name ('u' -> 'test__u', 'ux' -> 'test__ux')."""
    return TEST_PREFIX + name


def variable_names(variable, dimension) -> tuple:
    """Every name of one variable in a form: value, gradients, first and second rate."""
    return (variable, *gradient_names(variable, dimension), f'{variable}t', f'{variable}tt')


def form_names(n_variables, dimension) -> dict:
    """Solution and rate name -> (variable index, gradient axis or -1, kind of RATE_KINDS)."""
    names = {}
    for index, variable in enumerate(VARIABLE_NAMES[:n_variables]):
        names[variable] = (index, -1, 'value')
        for axis, name in enumerate(gradient_names(variable, dimension)):
            names[name] = (index, axis, 'value')
        names[f'{variable}t'] = (index, -1, 'ut')
        names[f'{variable}tt'] = (index, -1, 'utt')
    return names


def reserved_names(n_variables, dimension) -> set:
    """Names a parameter may not take in a form type (solution, rate and coupled-slot names)."""
    return set(form_names(n_variables, dimension)) | set(COUPLED_SLOTS)


def three_d_names(n_variables) -> frozenset:
    """Names valid only in a 3D model (z and the z gradients)."""
    return frozenset({'z', *(f'{variable}z' for variable in VARIABLE_NAMES[:n_variables])})


def domain_names(parameters, n_variables, dimension) -> set:
    """Names a domain form may read: parameters, x, y (z), t, every solution and rate name, the coupled slots."""
    return (set(parameters) | set(AXES[:dimension]) | {'t'} | set(form_names(n_variables, dimension))
            | set(COUPLED_SLOTS))


def boundary_names(parameters, n_variables, dimension, rates=True) -> set:
    """Names a boundary form may read: parameters, x, y (z), t, the variable values and (rates) their first rates."""
    names = set(parameters) | set(AXES[:dimension]) | {'t'} | set(VARIABLE_NAMES[:n_variables])
    return names | set(time_derivative_names(n_variables)) if rates else names


DOMAIN_NAMES_TEXT = ('parameters, x, y (z in 3D), t, the dependent variables u, v, w, their gradients ux, uy, uz, vx, '
                     '..., their rates ut, utt, vt, ..., the coupled sources coupled_1..3 and test(...), grad(...), '
                     'dot(..., ...)')
BOUNDARY_NAMES_TEXT = ('parameters, x, y (z in 3D), t, the dependent variables u, v, w, their rates ut, vt, wt and '
                       'test(...)')
VALUE_NAMES_TEXT = 'parameters, x, y (z in 3D), t and the dependent variables u, v, w (no gradients, no rates)'


@dataclass(eq=False)
class FormTerms:
    """Compiled terms of one form feature. boundary: source holds the densities G_k (no flux); else flux {(k, a):
    Expression} = F_k,a and source {k: Expression} = S_k. derivatives {(k, a or -1, l, b or -1, kind): Expression}
    (non-zero only): d term_(k, a) / d name, the name variable l's value (b = -1) or gradient b (kind 'value') or its
    rate (kind 'ut' / 'utt', b = -1). rows: equations k with a test function; names: free names of every tree;
    jacobian_names: those of the derivatives; text: the source text (messages)."""
    label: str
    boundary: bool
    flux: dict
    source: dict
    derivatives: dict
    rows: frozenset
    names: frozenset
    jacobian_names: frozenset
    text: str

    def expressions(self):
        """Every compiled Expression (residual terms, then derivatives)."""
        return (*self.flux.values(), *self.source.values(), *self.derivatives.values())

    def reads(self, variable, dimension) -> bool:
        """True when a term reads a name of `variable` (value, gradient or rate)."""
        return bool(self.names & set(variable_names(variable, dimension)))

    def rate_kinds(self) -> set:
        """Derivative kinds 'ut' / 'utt' present (the time orders)."""
        return {key[4] for key in self.derivatives if key[4] != 'value'}


def check_names(terms, available, allowed_text, n_variables) -> None:
    """ExpressionError naming the first unknown name of the terms (a 3D-only name in 2D says so)."""
    missing = sorted(terms.names - set(available))
    if not missing:
        return
    three_d = [name for name in missing if name in three_d_names(n_variables)]
    if three_d:
        raise ExpressionError(f"'{three_d[0]}' needs a 3D model")
    for expression in terms.expressions():
        expression.check_names(available, allowed_text)


# ---- lowering and linearity ----
def _text(node, limit=60) -> str:
    try:
        text = ast.unparse(node)
    except (RecursionError, ValueError, TypeError):
        text = type(node).__name__
    return repr(text if len(text) <= limit else text[:limit - 3] + '...')


def _name(name) -> ast.Name:
    return ast.Name(name, ast.Load())


def lower(tree, n_variables, dimension, boundary=False) -> ast.expr:
    """Scalar tree of a parsed form (ast.Expression or node): grad(u) -> (ux, uy[, uz]), test(u) -> test__u,
    test(ux) -> test__ux, grad(test(u)) / test(grad(u)) -> the test gradient names, dot(a, b) -> sum a_i b_i of two
    such vectors. ExpressionError for a vector outside dot(), test() of anything but a variable or gradient name, a
    name with the reserved test__ prefix and (boundary) any gradient."""
    variables = VARIABLE_NAMES[:n_variables]
    gradients_of = {variable: gradient_names(variable, dimension) for variable in variables}
    gradient_set = {name for names in gradients_of.values() for name in names}
    where = ' on boundaries ' if boundary else ' '

    def no_gradients(node):
        if boundary:
            raise ExpressionError(f'gradients are not available on boundaries ({_text(node)}): boundary terms may use '
                                  'the values and rates of the dependent variables only')

    def variable_of(node):
        return node.id if isinstance(node, ast.Name) and node.id in variables else None

    def scalar(node):
        lowered = visit(node)
        if isinstance(lowered, list):
            raise ExpressionError(f'{_text(node)} is a vector: grad(...) is only allowed inside dot(a, b)')
        return lowered

    def visit(node):
        if isinstance(node, ast.Call):
            name, args = node.func.id, node.args
            if name == 'grad':
                no_gradients(node)
                variable = variable_of(args[0])
                if variable is not None:
                    return [_name(gradient) for gradient in gradients_of[variable]]
                inner = args[0]
                if isinstance(inner, ast.Call) and inner.func.id == 'test' and variable_of(inner.args[0]):
                    return [_name(test_symbol(gradient)) for gradient in gradients_of[variable_of(inner.args[0])]]
                raise ExpressionError(f"grad() takes a dependent variable ({', '.join(variables)}) or test() of one, "
                                      f'got {_text(args[0])}')
            if name == 'test':
                argument = args[0]
                if variable_of(argument) is not None:
                    return _name(test_symbol(argument.id))
                if isinstance(argument, ast.Name) and argument.id in gradient_set:
                    no_gradients(node)
                    return _name(test_symbol(argument.id))
                if isinstance(argument, ast.Call) and argument.func.id == 'grad' and variable_of(argument.args[0]):
                    no_gradients(node)
                    return [_name(test_symbol(gradient)) for gradient in gradients_of[variable_of(argument.args[0])]]
                allowed = ', '.join(variables) + ('' if boundary else ' or a gradient name such as ux')
                raise ExpressionError(f'test() takes a dependent variable{where}({allowed}), got {_text(argument)}')
            if name == 'dot':
                first, second = visit(args[0]), visit(args[1])
                if not (isinstance(first, list) and isinstance(second, list)):
                    raise ExpressionError(f'dot(a, b) takes two vectors such as grad(u) and grad(test(u)), got '
                                          f'{_text(node)}')
                total = ast.BinOp(first[0], ast.Mult(), second[0])
                for a, b in zip(first[1:], second[1:]):
                    total = ast.BinOp(total, ast.Add(), ast.BinOp(a, ast.Mult(), b))
                return total
            return ast.Call(_name(name), [scalar(argument) for argument in args], [])
        if isinstance(node, ast.BinOp):
            return ast.BinOp(scalar(node.left), node.op, scalar(node.right))
        if isinstance(node, ast.UnaryOp):
            return ast.UnaryOp(node.op, scalar(node.operand))
        if isinstance(node, ast.Compare):
            return ast.Compare(scalar(node.left), list(node.ops), [scalar(node.comparators[0])])
        if isinstance(node, ast.Name):
            if node.id.startswith(TEST_PREFIX):
                raise ExpressionError(f"names starting with '{TEST_PREFIX}' are reserved: write test(...) for a test "
                                      f"function (got '{node.id}')")
            if node.id in gradient_set:
                no_gradients(node)
            return _name(node.id)
        if isinstance(node, ast.Constant):
            return ast.Constant(node.value)
        raise ExpressionError(f'{type(node).__name__} is not allowed in a form')

    return scalar(tree.body if isinstance(tree, ast.Expression) else tree)


def _refuse_complex(tree) -> None:
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, complex)) or (
                isinstance(node, ast.Call) and node.func.id in COMPLEX_FUNCTION_NAMES):
            raise ExpressionError(f'complex values are not allowed in a PDE form ({_text(node)}): the dependent '
                                  'variables are real')


_ZERO, _FREE, _LINEAR = 'zero', 'free', 'linear'


def check_test_linear(tree) -> None:
    """ExpressionError unless the lowered tree is linear in the test symbols (every term carries exactly one test
    function factor; where() conditions and function arguments free of them)."""
    kind = _linearity(tree)
    if kind != _LINEAR:
        raise ExpressionError(f'{_text(tree)} has no test function: multiply every term by test(u), test(ux), ... '
                              '(e.g. f*test(u) or -dot(grad(u), grad(test(u))))')


def _linearity(node) -> str:
    if isinstance(node, ast.Constant):
        return _ZERO if node.value == 0 else _FREE
    if isinstance(node, ast.Name):
        return _LINEAR if node.id.startswith(TEST_PREFIX) else _FREE
    if isinstance(node, ast.UnaryOp):
        return _linearity(node.operand)
    if isinstance(node, ast.BinOp):
        left, right = _linearity(node.left), _linearity(node.right)
        operator = node.op
        if isinstance(operator, (ast.Add, ast.Sub)):
            return _sum_kind(node, ((node.left, left), (node.right, right)))
        if isinstance(operator, ast.Mult):
            if _ZERO in (left, right):
                return _ZERO
            if left == right == _LINEAR:
                raise ExpressionError(f'{_text(node)} multiplies two test functions: a weak expression must be linear '
                                      'in the test functions')
            return _LINEAR if _LINEAR in (left, right) else _FREE
        if isinstance(operator, ast.Div):
            if right == _LINEAR:
                raise ExpressionError(f'{_text(node)} divides by a test function: a weak expression must be linear '
                                      'in the test functions')
            return left
        if _LINEAR in (left, right):
            raise ExpressionError(f'{_text(node)}: a power, % or // of a test function is not linear in the test '
                                  'functions')
        return _FREE
    if isinstance(node, ast.Compare):
        if _LINEAR in (_linearity(node.left), _linearity(node.comparators[0])):
            raise ExpressionError(f'{_text(node)} compares a test function: a weak expression must be linear in the '
                                  'test functions')
        return _FREE
    if isinstance(node, ast.Call):
        kinds = [_linearity(argument) for argument in node.args]
        if node.func.id == 'where':
            if kinds[0] == _LINEAR:
                raise ExpressionError(f'{_text(node)}: the condition of where() may not use a test function')
            return _sum_kind(node, ((node.args[1], kinds[1]), (node.args[2], kinds[2])))
        if _LINEAR in kinds:
            raise ExpressionError(f'{_text(node)}: {node.func.id}() of a test function is not linear in the test '
                                  'functions (only where() branches may hold them)')
        return _FREE
    raise ExpressionError(f'{type(node).__name__} is not allowed in a form')


def _sum_kind(node, parts) -> str:
    """Kind of a sum (or where() branches): every non-zero part linear, or every part free of tests."""
    kinds = {kind for _, kind in parts} - {_ZERO}
    if kinds == {_LINEAR, _FREE}:
        free = next(part for part, kind in parts if kind == _FREE)
        raise ExpressionError(f'the term {_text(free)} of {_text(node)} has no test function: every term of a weak '
                              'expression is multiplied by test(...)')
    return next(iter(kinds)) if kinds else _ZERO


# ---- compilation ----
def _compile_terms(tree, label, text, n_variables, dimension, boundary) -> FormTerms:
    """FormTerms of a lowered weak tree that is linear in the test symbols."""
    variables = VARIABLE_NAMES[:n_variables]
    residual = {}   # (k, a or -1) -> tree
    for k, variable in enumerate(variables):
        coefficient = differentiate(tree, test_symbol(variable))
        if not is_zero(coefficient):
            residual[(k, -1)] = coefficient if boundary else neg(coefficient)
        if boundary:
            continue
        for a, gradient in enumerate(gradient_names(variable, dimension)):
            coefficient = differentiate(tree, test_symbol(gradient))
            if not is_zero(coefficient):
                residual[(k, a)] = neg(coefficient)
    names = form_names(n_variables, dimension)
    derivatives = {}
    for (k, a), term in residual.items():
        read = names_of(term)
        leftover = sorted(name for name in read if name.startswith(TEST_PREFIX))
        if leftover:   # the linearity check makes this impossible: fail loudly if it ever is not
            raise ExpressionError(f'{label}: internal error, the coefficient of a test function still reads '
                                  f"'{leftover[0]}'")
        for name in sorted(read & names.keys()):
            slope = differentiate(term, name)
            if not is_zero(slope):
                variable, axis, kind = names[name]
                derivatives[(k, a, variable, axis, kind)] = expression_from_tree(slope)
    compiled = {key: expression_from_tree(term) for key, term in residual.items()}
    flux = {key: expression for key, expression in compiled.items() if key[1] >= 0}
    source = {key[0]: expression for key, expression in compiled.items() if key[1] < 0}
    rows = frozenset(key[0] for key in compiled)
    all_names, jacobian_names = set(), set()
    for expression in compiled.values():
        all_names |= expression.names
    for expression in derivatives.values():
        jacobian_names |= expression.names
    return FormTerms(label, boundary, flux, source, derivatives, rows, frozenset(all_names | jacobian_names),
                     frozenset(jacobian_names), text)


@functools.lru_cache(maxsize=256)
def compile_weak(text, n_variables, dimension, boundary=False, label='weak') -> FormTerms:
    """FormTerms of a weak expression (0 = int W over the domain, or the boundary with boundary=True: no gradients);
    ExpressionError for bad syntax, complex values, a vector outside dot(), a term without a test function or one not
    linear in the test functions."""
    tree = lower(parse_expression(str(text), FORM_FUNCTIONS), n_variables, dimension, boundary)
    _refuse_complex(tree)
    check_test_linear(tree)
    return _compile_terms(tree, label, str(text), n_variables, dimension, boundary)


def _plain(text, n_variables, dimension, boundary=False) -> ast.expr:
    """Lowered tree of a plain expression (no test functions; boundary: no gradients), complex values refused."""
    tree = lower(parse_expression(str(text)), n_variables, dimension, boundary)
    _refuse_complex(tree)
    return tree


def compile_general(texts, equation, n_variables, dimension, label='general_form') -> FormTerms:
    """FormTerms of the general form e_a u_tt + d_a u_t + div(Gamma) = F of equation `equation` (0-based): texts
    {flux_x, flux_y, flux_z: Gamma components, source: F, d_a, e_a} (unset = 0); ExpressionError for a 3D component
    in 2D or no term at all."""
    variable = VARIABLE_NAMES[equation]
    terms = []
    for index, axis in enumerate(AXES):
        key = f'flux_{axis}'
        text = texts.get(key)
        if text_is_zero(text):
            continue
        if index >= dimension:
            raise ExpressionError(f'{key} needs a 3D model (leave it empty in 2D)')
        symbol = test_symbol(gradient_names(variable, dimension)[index])
        terms.append(mul(_plain(text, n_variables, dimension), _name(symbol)))
    scalar = None
    if not text_is_zero(texts.get('source')):
        scalar = _plain(texts['source'], n_variables, dimension)
    for key, rate in (('d_a', f'{variable}t'), ('e_a', f'{variable}tt')):
        if not text_is_zero(texts.get(key)):
            term = mul(_plain(texts[key], n_variables, dimension), _name(rate))
            scalar = neg(term) if scalar is None else sub(scalar, term)
    if scalar is not None:
        terms.append(mul(scalar, _name(test_symbol(variable))))
    if not terms:
        raise ExpressionError(f'equation {equation + 1} ({variable}) has no term: set a flux component or the source')
    tree = terms[0]
    for term in terms[1:]:
        tree = add(tree, term)
    text = '; '.join(f'{key} = {texts[key]}' for key in GENERAL_TEXTS if not text_is_zero(texts.get(key)))
    return _compile_terms(tree, label, text, n_variables, dimension, boundary=False)


def compile_flux(g, q, equation, n_variables, dimension, label='flux'):
    """Boundary FormTerms of -n . Gamma = g - q u_equation (general form flux boundary), None when g and q are 0."""
    if text_is_zero(g) and text_is_zero(q):
        return None
    variable = VARIABLE_NAMES[equation]
    density = None if text_is_zero(g) else _plain(g, n_variables, dimension, boundary=True)
    if not text_is_zero(q):
        absorbed = mul(_plain(q, n_variables, dimension, boundary=True), _name(variable))
        density = neg(absorbed) if density is None else sub(density, absorbed)
    tree = mul(density, _name(test_symbol(variable)))
    return _compile_terms(tree, label, f'g = {g}; q = {q}', n_variables, dimension, boundary=True)


def compile_constraint(text, multiplier, n_variables, dimension, label='constraint') -> tuple:
    """(boundary FormTerms of lam sum_l dR/du_l test(u_l) + test(lam) R, constrained variable indices) of a constraint
    R = text = 0 with the multiplier variable `multiplier` (0-based); ExpressionError when R reads gradients, rates,
    the multiplier itself or no dependent variable."""
    variables = VARIABLE_NAMES[:n_variables]
    tree = _plain(text, n_variables, dimension, boundary=True)
    lam = variables[multiplier]
    read = names_of(tree)
    if lam in read:
        raise ExpressionError(f"the constraint may not read its own multiplier '{lam}'")
    rates = sorted(read & set(time_derivative_names(n_variables)))
    if rates:
        raise ExpressionError(f"a constraint may not read time derivatives ('{rates[0]}')")
    terms = [mul(_name(test_symbol(lam)), tree)]
    constrained = []
    for index, variable in enumerate(variables):
        if index == multiplier:
            continue
        slope = differentiate(tree, variable)
        if not is_zero(slope):
            constrained.append(index)
            terms.append(mul(mul(_name(lam), slope), _name(test_symbol(variable))))
    if not constrained:
        raise ExpressionError(f"the constraint {_text(tree)} reads no dependent variable (other than the multiplier "
                              f"'{lam}')")
    weak = terms[0]
    for term in terms[1:]:
        weak = add(weak, term)
    return _compile_terms(weak, label, str(text), n_variables, dimension, boundary=True), tuple(constrained)
