"""JSON text of a model as a person would write it (files of examples/, saved models, templates in describe): one entity
per line, a longer one over a few filled lines."""
import json

_LINE_WIDTH = 120   # longer: only a line with one text (and its key) that does not fit


def json_lines(value, indent='', prefix='', suffix=''):
    """Lines of a plain JSON value: one while it fits _LINE_WIDTH. Else the model, a list of objects and an object that
    holds named ones (physics) get a line per item; any other list or object is filled, an item of several lines
    standing alone. ValueError on nan / inf."""
    text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if not (isinstance(value, (dict, list)) and value) or len(indent + prefix + text + suffix) <= _LINE_WIDTH:
        return [f'{indent}{prefix}{text}{suffix}']
    if isinstance(value, dict):
        opening, closing = '{', '}'
        items = [(f'{json.dumps(key, ensure_ascii=False)}: ', item) for key, item in value.items()]
        one_each = not indent or any(_is_object_list(item) and 'name' in item[0] for item in value.values())
    else:
        opening, closing = '[', ']'
        items, one_each = [('', item) for item in value], _is_object_list(value)
    ends = [','] * (len(items) - 1) + ['' if one_each else closing + suffix]
    lines = [f'{indent}{prefix}{opening}']
    if one_each:
        for (key, item), end in zip(items, ends):
            lines += json_lines(item, indent + '  ', key, end)
        return lines + [f'{indent}{closing}{suffix}']
    inner = indent + ('  ' if prefix else ' ')
    gap, room = '', True   # room: the last line may take another item
    for (key, item), end in zip(items, ends):
        parts = json_lines(item, inner, key, end)
        joined = lines[-1] + gap + parts[0][len(inner):]
        if room and len(parts) == 1 and len(joined) <= _LINE_WIDTH:
            lines[-1] = joined
        else:
            lines += parts
        gap, room = ' ', len(parts) == 1
    return lines


def _is_object_list(value):
    return isinstance(value, list) and bool(value) and isinstance(value[0], dict)
