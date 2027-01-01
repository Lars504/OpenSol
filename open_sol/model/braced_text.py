"""Texts that name parameters inside (Param.parameter_text): SPICE-like values with expressions in braces, such as
PWL(0 0 {t_rev} 1 {t_rev + 2*ms} -1), circuit netlists with the same, and texts that are one expression. It finds the
names, puts the numbers in (schema, when a value is resolved) and renames a parameter.

Outside the braces a text means what its own reader says (SPICE suffixes: 1m = 1e-3); inside, numbers, units and names
are those of every expression of the model (model.expressions: 2*ms). In a netlist {name} of its own .param or .subckt
parameter stays the netlist's (core.circuit_netlist.outer_braces)."""
import re

from ..core.circuit_netlist import outer_braces
from .expressions import (ExpressionError, compile_expression, error_message, evaluate_scalar, renamable_names,
                          rename_in_expression)

# Param.parameter_text: each number may be an expression in braces; the same in a netlist, which has braces of its own;
# the whole text is one expression
PARAMETER_TEXTS = ('braces', 'netlist', 'expression')
_BRACES = re.compile(r'\{([^{}]*)\}')
_VALUE_START, _VALUE_END = ' \t\r\n,;(=', ' \t\r\n,;)'   # what may stand beside a brace that is replaced


def _braces(text, form) -> list:
    """[(start, end, expression text, where)] of the braces of `text` that the model evaluates; ExpressionError for an
    unpaired brace."""
    if '{' not in text and '}' not in text:
        return []
    if form == 'netlist':
        try:
            return [(start, end, inside, f'line {number}: ') for start, end, inside, number in outer_braces(text)]
        except ValueError as exc:
            raise ExpressionError(str(exc)) from None
    rest = _BRACES.sub('', text)
    if '{' in rest or '}' in rest:
        raise ExpressionError(f'a brace without its partner in {text!r} (an expression in braces has none inside)')
    return [(match.start(), match.end(), match.group(1), '') for match in _BRACES.finditer(text)]


def text_names(text, form) -> frozenset:
    """Free names of the expressions in `text` (form: Param.parameter_text); none for what does not parse (validation
    reports it) and for values that are no text."""
    if not form or not isinstance(text, str):
        return frozenset()
    names = set()
    try:
        for inside in [text] if form == 'expression' else [entry[2] for entry in _braces(text, form)]:
            names |= compile_expression(inside).names
    except ExpressionError:
        return frozenset()
    return frozenset(names)


def with_numbers(text, form, parameters) -> str:
    """`text` with every expression in braces replaced by its value over the parameters {name: value}; ExpressionError
    naming the expression. Without braces, and in the form 'expression', the text itself."""
    if form == 'expression' or not isinstance(text, str):
        return text
    parts, end = [], 0
    for start, stop, inside, where in _braces(text, form):
        braced = text[start:stop]
        try:
            if (start and text[start - 1] not in _VALUE_START) or (stop < len(text) and text[stop] not in _VALUE_END):
                raise ExpressionError('the braces hold one whole value: leave a blank before and after them, and write '
                                      'a unit inside ({5*um}, not {5}u)')
            expression = compile_expression(inside)
            expression.check_names(parameters, 'a value in braces takes parameters and units; it is a number, so the '
                                               'time t cannot enter')
            number = evaluate_scalar(expression, parameters)
        except ExpressionError as exc:
            raise ExpressionError(f'{where}{braced}: {error_message(exc)}') from None
        parts += [text[end:start], repr(float(number))]
        end = stop
    return ''.join(parts) + text[end:] if parts else text


def rename_in_text(text, form, rename):
    """`text` with rename(name) -> new name or None applied to the names of its expressions; unchanged if the braces
    do not parse."""
    try:
        places = [(0, len(text), text, '')] if form == 'expression' else _braces(text, form)
    except ExpressionError:
        return text
    for start, stop, inside, _ in reversed(places):   # from the end: earlier places stay valid
        changed = inside
        for name in sorted(renamable_names(inside)):
            new = rename(name)
            if new is not None and new != name:
                changed = rename_in_expression(changed, name, new)
        if changed != inside:
            text = text[:start] + (changed if form == 'expression' else f'{{{changed}}}') + text[stop:]
    return text
