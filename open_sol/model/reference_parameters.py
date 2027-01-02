"""Parameters that only references read (derived value references, analytic curves, directly or through other
parameters): one without a finite value (acos(1.2), 1/0) leaves its references out instead of stopping the model."""
# What the model itself reads is decided without the registry: a parameter counts as read where its name stands as a
# word in any text of the spec but the references, names and descriptions. A word too many keeps an error an error.
import re
from dataclasses import fields, is_dataclass

from .expressions import ExpressionError, evaluate_parameters, referenced_names

_WORD = re.compile(r'[^\W\d]\w*')
_FREE_TEXT = frozenset({'title', 'description', 'label', 'unit'})   # read by people only
# ModelSpec lists whose items hold references: (the field with the reference, the kind in messages)
_REFERENCES = {'derived_values': ('reference', 'derived value'), 'analytic_curves': ('expression', 'analytic curve'),
               'derived_curves': ('reference', 'derived curve')}
_NAMED_ITEMS = ('geometry', 'selections', 'materials', 'physics', 'features', 'couplings', 'meshes', 'solvers',
                *_REFERENCES)   # their names are no parameters (those of a study's items are)


def model_parameters(spec, errors=None, unavailable=None, changed=None) -> dict:
    """{name: float} of spec.parameters as evaluate_parameters gives them (errors: its partial mode), the parameters
    of changed {name: number} set to it. One that has no value and that references alone read is no error: it is left
    out, with its message in the dict unavailable."""
    changed = changed or {}
    pairs = [(item.name, repr(float(changed[item.name])) if item.name in changed else item.expression)
             for item in spec.parameters]
    failures, without_value = {}, set()
    values = evaluate_parameters(pairs, errors=failures, without_value=without_value)
    spared = _read_by_references_only(spec, pairs, without_value) if without_value else frozenset()
    if unavailable is not None:
        unavailable.update((name, failures[name]) for name in spared)
    left = {name: message for name, message in failures.items() if name not in spared}
    if errors is not None:
        errors.update(left)
    elif left:
        evaluate_parameters([pair for pair in pairs if pair[0] not in spared])   # raises, naming the root cause
    return values


def _read_by_references_only(spec, pairs, names) -> frozenset:
    """Those of the parameter names that some reference reads and nothing else of the model does."""
    used = _dependencies(pairs)
    read = set()
    for item in fields(spec):
        if item.name not in ('parameters', *_FREE_TEXT):
            _collect_words(getattr(spec, item.name), item.name, read)
    model = _with_used(read & set(used), used)
    references = frozenset().union(*(_with_used(item_names, used) for _, item_names in _references(spec)))
    return frozenset(names) & references - model


def _dependencies(pairs) -> dict:
    return {name: _names(raw) for name, raw in pairs if isinstance(name, str)}


def _names(raw) -> frozenset:
    """Free names of an expression; none for one that does not parse (validation reports it)."""
    try:
        return referenced_names(raw)
    except ExpressionError:
        return frozenset()


def _with_used(names, used) -> frozenset:
    """names and every parameter they depend on."""
    found, pending = set(), list(names)
    while pending:
        name = pending.pop()
        if name not in found:
            found.add(name)
            pending.extend(used.get(name, ()))
    return frozenset(found)


def _references(spec):
    """(kind and name as messages write it, names its reference reads) of every reference of the spec."""
    for items, (field_name, kind) in _REFERENCES.items():
        for item in getattr(spec, items):
            raw = getattr(item, field_name, None)
            if raw is not None:
                yield f"{kind} '{item.name}'", _names(raw)


def _collect_words(value, held_in, words):
    """Add the words of every text below value, the value of a field named held_in, to words, without the free texts,
    the names of _NAMED_ITEMS and the references."""
    if isinstance(value, str):
        words.update(_WORD.findall(value))
    elif isinstance(value, dict):
        for item in value.values():
            _collect_words(item, '', words)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_words(item, held_in, words)
    elif is_dataclass(value):
        skipped = {*_FREE_TEXT, _REFERENCES.get(held_in, ('',))[0], 'name' if held_in in _NAMED_ITEMS else ''}
        for item in fields(value):
            if item.name not in skipped:
                _collect_words(getattr(value, item.name), item.name, words)


def unavailable_texts(spec, unavailable) -> list:
    """One text per parameter of model_parameters' unavailable that fails by itself: why, and the references that are
    left out with it."""
    used = _dependencies([(item.name, item.expression) for item in spec.parameters])
    readers = [(label, _with_used(names, used)) for label, names in _references(spec)]
    texts = []
    for name, message in unavailable.items():
        if used.get(name, frozenset()).isdisjoint(unavailable):
            left_out = ', '.join(label for label, names in readers if name in names)
            texts.append(f"parameter '{name}': {message}. Only references read it, so the model runs; not available: "
                         f'the reference of {left_out}')
    return texts


def missing_parameters(curve, spec, parameters) -> list:
    """Parameters of the spec that an analytic curve reads and that have no value in parameters (those
    model_parameters left out): the curve cannot be drawn or compared."""
    return sorted(_names(curve.expression) & {item.name for item in spec.parameters if isinstance(item.name, str)}
                  - set(parameters))
