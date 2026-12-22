"""Process stack files (UTF-8 JSON; the format: model.process_stack), read and written as a pair; CPU only."""
import json
from pathlib import Path

from ..model.process_stack import ProcessStack
from .model_io import _write_text_atomic

STACK_SUFFIX = '.json'


def write_stack(stack, path) -> str:
    """Write a ProcessStack as a JSON file (one line per layer and material, atomic); returns str(path). ValueError
    for a stack that read_stack would refuse."""
    path = Path(path)
    data = stack.to_dict()

    def text(value):
        return json.dumps(value, ensure_ascii=False, allow_nan=False)

    blocks = []
    for key, value in data.items():
        if key == 'layers':
            rows = ',\n'.join(f'    {text(layer)}' for layer in value)
            blocks.append(f'  "layers": [\n{rows}\n  ]')
        elif key == 'materials':
            rows = ',\n'.join(f'    {text(name)}: {text(material)}' for name, material in value.items())
            blocks.append(f'  "materials": {{\n{rows}\n  }}')
        else:
            blocks.append(f'  {text(key)}: {text(value)}')
    _write_text_atomic(path, '{\n' + ',\n'.join(blocks) + '\n}\n')
    return str(path)


def read_stack(path) -> ProcessStack:
    """The checked ProcessStack of a file; ValueError naming the file for invalid JSON or a wrong stack, OSError when
    it cannot be read."""
    path = Path(path)
    try:
        return ProcessStack.from_dict(json.loads(path.read_text(encoding='utf-8-sig'),
                                                 object_pairs_hook=_unique_keys))
    except ValueError as exc:   # JSONDecodeError and UnicodeDecodeError are ValueErrors; OSError propagates
        raise ValueError(f'{path}: {exc}') from exc


def _unique_keys(pairs) -> dict:
    """An object's dict; ValueError on a key given twice (json would keep the last without a word)."""
    result = dict(pairs)
    if len(result) != len(pairs):
        keys = [key for key, _ in pairs]
        raise ValueError(f'the key {next(key for key in keys if keys.count(key) > 1)!r} is given twice in one object')
    return result
