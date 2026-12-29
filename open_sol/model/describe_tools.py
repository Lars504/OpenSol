"""The Python tools of the package for describe: every name that a scripting package exports (its __all__), with
signature and docstring, read from the source text: no package is imported and no list of names is kept here."""
import ast
import inspect
import re
from functools import cache

from . import describe as reference_text
from .describe_search import Entry, _ascii, _Index, first_sentence
from .import_contracts import PACKAGE_DIR, ROOT_PACKAGE

# Packages whose __all__ is for scripts, in the order that decides under which one a name exported twice is listed.
SCRIPTING_PACKAGES = ('circuit', 'quantum', 'thin_film', 'rcwa', 'plane_wave', 'quantum_well', 'laser',
                      'photonic_link', 'photonic_circuit', 'api', '')   # '': the package root (Simulation, ...)
# The other packages with an __all__: layers of the finite element program, their names are for its own modules.
_PROGRAM_PACKAGES = frozenset(('core', 'coupling', 'fem', 'io', 'materials', 'model', 'solvers', 'viz'))
PACKAGE_KIND, CONSTANT_KIND, METHOD_KIND = 'Python package', 'Python constant', 'Python method'
_MAX_VALUE_CHARS = 200     # of a constant shown


# ---- source text ----
@cache
def _parsed(path):
    return ast.parse(path.read_text(encoding='utf-8'), filename=str(path))


def _package_path(package):
    return PACKAGE_DIR.joinpath(*package.split('.'), '__init__.py') if package else PACKAGE_DIR / '__init__.py'


def _assigned(tree):
    """{name: value node} of the module's assignments."""
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            found.update((target.id, node.value) for target in node.targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            found[node.target.id] = node.value
    return found


def _exported_names(tree):
    value = _assigned(tree).get('__all__')
    return [] if value is None else list(ast.literal_eval(value))


def _module_file(folder, module):
    """The file of a dotted module below folder ('' : the folder's own package)."""
    path = folder.joinpath(*module.split('.')) if module else folder
    return path.with_suffix('.py') if path.with_suffix('.py').is_file() else path / '__init__.py'


def _defined(path, name):
    """(file, node) that defines a name seen in the module at path: a class, a function, the value of a constant or a
    module; follows the relative imports, also of the modules that a module __getattr__ loads. None: not found."""
    tree = _parsed(path)
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name == name:
            return path, node
    for node in tree.body:
        if not (isinstance(node, ast.ImportFrom) and node.level):
            continue
        for alias in node.names:
            if (alias.asname or alias.name) != name:
                continue
            folder = path.parents[node.level - 1]
            source = _module_file(folder, node.module or '')
            if node.module is None or source.name == '__init__.py':   # maybe a module of that package
                module = _module_file(source.parent, alias.name)
                if module.is_file():
                    return module, _parsed(module)
            return _defined(source, alias.name)
    value = _assigned(tree).get(name)
    if value is not None:
        return path, value
    lazy = [item for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == '__getattr__'
            for item in ast.walk(node) if isinstance(item, ast.ImportFrom) and item.level and item.module is None]
    modules = [_module_file(path.parents[item.level - 1], alias.name) for item in lazy for alias in item.names]
    return next((found for module in modules if module.is_file() and (found := _defined(module, name))), None)


# ---- signatures ----
def _arguments(function, bound):
    """'(x, y=1) -> dict' of a function node, without its first argument for a bound one."""
    arguments = function.args
    if bound:
        arguments = ast.arguments(**{key: getattr(arguments, key) for key in arguments._fields})
        first = 'posonlyargs' if arguments.posonlyargs else 'args'
        setattr(arguments, first, getattr(arguments, first)[1:])
    returns = f' -> {ast.unparse(function.returns)}' if function.returns is not None else ''
    return f'({ast.unparse(arguments)}){returns}'


def _decorators(node):
    return {ast.unparse(decorator).partition('(')[0].rpartition('.')[2] for decorator in node.decorator_list}


def _class_arguments(node):
    """'(...)' of a class: of its __init__, else the fields of a dataclass or named tuple."""
    own = {item.name: item for item in node.body if isinstance(item, ast.FunctionDef)}
    if '__init__' in own:
        return _arguments(own['__init__'], True)
    if 'dataclass' not in _decorators(node) and 'NamedTuple' not in map(ast.unparse, node.bases):
        return ''
    fields = []
    for item in node.body:
        if not isinstance(item, ast.AnnAssign) or 'ClassVar' in ast.unparse(item.annotation):
            continue
        text, value = f'{item.target.id}: {ast.unparse(item.annotation)}', item.value
        if isinstance(value, ast.Call) and ast.unparse(value.func).rpartition('.')[2] == 'field':
            options = {option.arg: option.value for option in value.keywords}
            if ast.unparse(options.get('init', ast.Constant(True))) == 'False':
                continue
            value = options.get('default', ast.Constant(...) if 'default_factory' in options else None)
        fields.append(text if value is None else f'{text} = {ast.unparse(value)}')
    return f"({', '.join(fields)})"


def _doc(node):
    return _ascii(inspect.cleandoc(ast.get_docstring(node) or ''))


# ---- entries ----
def _tool(topic, path, node):
    """The Entry of one exported name and those of its public methods; data = its record."""
    name = topic.rpartition('.')[2]
    source = path.relative_to(PACKAGE_DIR.parent).as_posix()
    record = {'name': name, 'topic': topic, 'module': topic.rpartition('.')[0], 'source': source}
    if isinstance(node, ast.Module):
        return [_package(topic, path)]
    if not isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        value = _ascii(ast.unparse(node))
        record['signature'] = f"{name} = {value if len(value) <= _MAX_VALUE_CHARS else '...'}"
        return [Entry(topic, CONSTANT_KIND, name, '', '', record['module'], data={**record, 'doc': ''})]
    kind, methods = 'Python function', []
    if isinstance(node, ast.ClassDef):
        kind = 'Python class'
        bases = [ast.unparse(base) for base in node.bases]
        record.update(signature=_ascii(f'{name}{_class_arguments(node)}'), doc=_doc(node), bases=bases, methods=methods)
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and not item.name.startswith('_'):
                marks = _decorators(item)
                if 'setter' in marks:
                    continue
                form = next((mark for mark in ('classmethod', 'staticmethod') if mark in marks),
                            'property' if marks & {'property', 'cached_property'} else 'method')
                arguments = '' if form == 'property' else _arguments(item, form != 'staticmethod')
                methods.append({'name': item.name, 'kind': form, 'signature': _ascii(f'{item.name}{arguments}'),
                                'doc': _doc(item)})
    else:
        record.update(signature=_ascii(f'{name}{_arguments(node, False)}'), doc=_doc(node))
    snake = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', name)
    entries = [Entry(topic, kind, name, '', _flowing(record['doc']), record['module'], data=record,
                     aliases=(snake,) if snake != name else ())]
    entries += [Entry(f"{topic}.{method['name']}", METHOD_KIND, method['name'], '', _flowing(method['doc']), topic,
                      data={**method, 'topic': f"{topic}.{method['name']}", 'module': topic, 'source': source})
                for method in methods if method['doc']]
    return entries


def _flowing(doc):
    return ' '.join(doc.split())


def _package(topic, path):
    doc = _doc(_parsed(path))
    return Entry(topic, PACKAGE_KIND, topic.rpartition('.')[2], '', _flowing(doc), '', data={
        'name': topic.rpartition('.')[2], 'topic': topic, 'module': topic, 'doc': doc, 'signature': f'import {topic}',
        'source': path.relative_to(PACKAGE_DIR.parent).as_posix()})


@cache
def tool_index():
    """describe_search's index of the tools: packages, exported names, public methods with a docstring."""
    entries, seen, missing = [], set(), []
    for package in SCRIPTING_PACKAGES:
        path = _package_path(package)
        owner = f'{ROOT_PACKAGE}.{package}' if package else ROOT_PACKAGE
        entries.append(_package(owner, path))
        for name in _exported_names(_parsed(path)):
            found = _defined(path, name)
            if found is None:   # describe goes on without it, the self-test reports it (tool_problems)
                missing.append(f'{owner}.{name}')
                continue
            source, node = found
            key = (source, id(node))
            if key not in seen and not (isinstance(node, ast.Module) and name in SCRIPTING_PACKAGES):
                seen.add(key)
                entries += _tool(f'{owner}.{name}', source, node)
    index = _Index(entries)
    index.missing = missing
    return index


def is_code_name(word) -> bool:
    """Whether a word is written as code: an underscore, a dot or a capital inside it."""
    return re.search(r'[A-Za-z0-9][._][A-Za-z]|[a-z0-9][A-Z]', word) is not None


def package_lines() -> list:
    """'- `open_sol.circuit` - first sentence of its docstring' per scripting package but the root and api."""
    return [f'- `{entry.topic}` - {first_sentence(entry.text)}' for entry in tool_index().entries
            if entry.kind == PACKAGE_KIND and entry.name not in (ROOT_PACKAGE, 'api')]


def tool_problems() -> list:
    """Packages with an __all__ that neither SCRIPTING_PACKAGES nor _PROGRAM_PACKAGES knows, or that are gone; exported
    names whose definition is not found."""
    known = _PROGRAM_PACKAGES | set(SCRIPTING_PACKAGES) - {''}
    found = {path.parent.name for path in PACKAGE_DIR.glob('*/__init__.py') if _exported_names(_parsed(path))}
    return ([f'describe_tools: package {name} has an __all__: add it to SCRIPTING_PACKAGES or _PROGRAM_PACKAGES'
             for name in sorted(found - known)]
            + [f'describe_tools: package {name} has no __all__ any more' for name in sorted(known - found)]
            + [f'describe_tools: {name} is exported, but no definition is found' for name in tool_index().missing])


# ---- text ----
def tool_text(query, entry, brief) -> str:
    """What describe shows of a tool: signature, import, docstring, its public methods (a package: its names); brief
    (None: where the text is a long one): methods by their first sentence."""
    text = '\n'.join(_lines(query, entry, bool(brief))) + '\n'
    if brief is None and len(text) > reference_text.SHORT_VIEW_CHARS:
        return '\n'.join(_lines(query, entry, True)) + '\n'
    return text


def _lines(query, entry, brief):
    record = entry.data
    module, name = record['module'], record['name']
    lines = [f'{query} = `{entry.topic}`, {entry.kind}:', '']
    if entry.kind == PACKAGE_KIND:
        lines += ['```python', record['signature'], '```', '', *record['doc'].split('\n'), '',
                  'Its names (describe <name> shows one):', '']
        return lines + [f'- `{name}`{_after(text)}' for name, text in _names_of_package(entry.topic)]
    if entry.kind == METHOD_KIND:
        mark = '' if record['kind'] == 'method' else f"   # {record['kind']}"
        return lines + ['```python', record['signature'] + mark, '```', '', *record['doc'].split('\n'), '',
                        f'The class: python -m open_sol describe {module}']
    lines += ['```python', f'from {module} import {name}', record['signature'], '```', '']
    if record['doc']:
        lines += [*record['doc'].split('\n'), '']
    if record.get('bases'):
        lines += [f"Based on {', '.join(record['bases'])}.", '']
    if record.get('methods'):
        lines += ['Methods' + (f' (one whole: describe {name}.<method>):' if brief else ':'), '']
        for method in record['methods']:
            mark = '' if method['kind'] == 'method' else f" ({method['kind']})"
            lines.append(f"- `{method['signature']}`{mark}")
            doc = method['doc'].split('\n') if not brief else [first_sentence(_flowing(method['doc']))]
            lines += [f'  {line}'.rstrip() for line in doc if line or not brief]
        lines.append('')
    return lines + [f"Equations, units and signs: the header of {record['source']}"]


def _after(text):
    return f': {first_sentence(text)}' if text else ''


def _names_of_package(package):
    return [(entry.name, entry.text) for entry in tool_index().entries
            if entry.kind != METHOD_KIND and entry.topic.rpartition('.')[0] == package and entry.topic != package]
