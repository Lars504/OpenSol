"""Names and evaluation of the coefficient_form_pde coefficients (shared by the solver and the definition's
validation): dependent variables u, v, w with their gradient names (ux, uy, uz, ...) and time-derivative names (ut,
...), the coupled source slots coupled_1..3, the coefficient vocabulary per dimension, and CoefficientSet = the
compiled expressions of one coefficients feature on its elements, evaluated vectorised over (elements, quadrature
points) with finite-difference derivatives with respect to the solution names they reference."""
from dataclasses import dataclass

import numpy as np

from ...model.expressions import compile_expression

VARIABLE_NAMES = ('u', 'v', 'w')
MAX_VARIABLES = len(VARIABLE_NAMES)
COUPLED_SLOTS = ('coupled_1', 'coupled_2', 'coupled_3')
AXES = 'xyz'

# coefficient -> (role, axis or axes); c is isotropic, c_ab components override it (c_ab = c_ba: symmetric)
_COEFFICIENTS_2D = ('c', 'c_xx', 'c_yy', 'c_xy', 'alpha_x', 'alpha_y', 'gamma_x', 'gamma_y', 'beta_x', 'beta_y',
                    'a', 'f', 'd_a', 'e_a')
_COEFFICIENTS_3D = ('c', 'c_xx', 'c_yy', 'c_zz', 'c_xy', 'c_xz', 'c_yz', 'alpha_x', 'alpha_y', 'alpha_z',
                    'gamma_x', 'gamma_y', 'gamma_z', 'beta_x', 'beta_y', 'beta_z', 'a', 'f', 'd_a', 'e_a')
ALL_COEFFICIENTS = _COEFFICIENTS_3D
# coefficients entering the Jacobian (a change re-factorises); f and gamma enter the residual only
MATRIX_COEFFICIENTS = frozenset({'c', 'c_xx', 'c_yy', 'c_zz', 'c_xy', 'c_xz', 'c_yz', 'alpha_x', 'alpha_y',
                                 'alpha_z', 'beta_x', 'beta_y', 'beta_z', 'a', 'd_a', 'e_a'})
TIME_COEFFICIENTS = frozenset({'d_a', 'e_a'})
FD_RELATIVE_STEP = 1e-7   # finite-difference step h = FD_RELATIVE_STEP (|z| + scale) of a solution name z


def coefficient_names(dimension) -> tuple:
    """Coefficient names of a 2D (triangles) or 3D (tetrahedra) model."""
    return _COEFFICIENTS_3D if dimension == 3 else _COEFFICIENTS_2D


def gradient_names(variable, dimension) -> tuple:
    """('ux', 'uy'[, 'uz']) of a variable name."""
    return tuple(f'{variable}{axis}' for axis in AXES[:dimension])


def solution_names(n_variables, dimension) -> dict:
    """Solution name -> (variable index, -1 for the value or the gradient axis) of the first n_variables."""
    names = {}
    for index, variable in enumerate(VARIABLE_NAMES[:n_variables]):
        names[variable] = (index, -1)
        for axis, name in enumerate(gradient_names(variable, dimension)):
            names[name] = (index, axis)
    return names


def time_derivative_names(n_variables) -> tuple:
    """('ut', ...) of the first n_variables (state fields, not allowed in coefficients)."""
    return tuple(f'{variable}t' for variable in VARIABLE_NAMES[:n_variables])


def is_unset(text) -> bool:
    """True for an empty coefficient (None or blank text)."""
    return text is None or (isinstance(text, str) and not text.strip())


def is_zero(text) -> bool:
    """True for an unset coefficient or the literal 0."""
    if is_unset(text):
        return True
    try:
        return float(text) == 0.0
    except (TypeError, ValueError):
        return False


@dataclass(eq=False)
class CoefficientSet:
    """Compiled coefficients of one coefficients feature: equation index, positions (into the space's active
    elements) it covers, expressions {coefficient: Expression} (zero / unset ones left out)."""
    name: str
    equation: int
    positions: np.ndarray
    expressions: dict

    def names(self) -> set:
        found = set()
        for expression in self.expressions.values():
            found |= expression.names
        return found


def compile_coefficients(name, equation, positions, texts, dimension) -> CoefficientSet:
    """CoefficientSet of raw coefficient texts {coefficient: text} (unset / zero left out); ValueError for a name of
    another dimension."""
    allowed = coefficient_names(dimension)
    expressions = {}
    for coefficient, text in texts.items():
        if coefficient not in allowed:
            raise ValueError(f"coefficients '{name}': coefficient '{coefficient}' is not one of a {dimension}D model")
        if not is_zero(text):
            expressions[coefficient] = compile_expression(str(text))
    return CoefficientSet(name, int(equation), np.asarray(positions, dtype=np.int64), expressions)


def evaluate(expression, namespace, shape, label) -> np.ndarray:
    """float64 array of `shape` of an expression over the namespace (scalars broadcast); ValueError when not finite."""
    result = np.asarray(expression.evaluate(namespace), dtype=np.float64)
    result = np.broadcast_to(result, shape)
    if not np.isfinite(result).all():
        raise ValueError(f'{label}: {expression.text!r} gives non-finite values')
    return result


def evaluate_with_derivatives(expressions, namespace, shape, solution_scales, label, derivatives=True) -> tuple:
    """({coefficient: values (shape)}, {coefficient: {solution name: d value / d name (shape)}}) of compiled
    expressions; derivatives by one forward difference per referenced solution name (step FD_RELATIVE_STEP (|z| +
    scale), solution_scales {name: scale > 0}); derivatives False: none (Picard)."""
    values = {coefficient: evaluate(expression, namespace, shape, f'{label} {coefficient}')
              for coefficient, expression in expressions.items()}
    slopes = {}
    if not derivatives:
        return values, slopes
    referenced = set()
    for expression in expressions.values():
        referenced |= expression.names & solution_scales.keys()
    for name in sorted(referenced):
        base = namespace[name]
        step = FD_RELATIVE_STEP * (np.abs(base) + solution_scales[name])
        namespace[name] = base + step
        try:
            for coefficient, expression in expressions.items():
                if name in expression.names:
                    moved = evaluate(expression, namespace, shape, f'{label} {coefficient}')
                    slopes.setdefault(coefficient, {})[name] = (moved - values[coefficient]) / step
        finally:
            namespace[name] = base
    return values, slopes
