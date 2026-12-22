"""File > Import layout… rules of the browser GUI (web.layout_api, static/app.js): the dialog's fields (the file unit
and GDS cell per chosen file kind, the target fields per target: move into the current model or the margin of a new
one, solid slices), its plain texts, the Read layers step over io.fab_import.read_layout (layer rows with their
suggested material), the request checks that turn the dialog's answers into api.import_layout arguments (a process stack
file, model.process_stack, takes the place of the per-layer answers; the answers can be saved as one), the document
edit of an import into the current model, and the Messages lines of an import. Qt-free; every text is made here."""
import dataclasses
import os
import re
import threading

from ..io.fab_import import (CELL_HINT, GDS_SUFFIXES, IMPORT_SUFFIXES, STL_SUFFIXES, UNIT_HINT, UNITLESS_SUFFIXES,
                             import_format, read_layout)
from ..io.stack_io import STACK_SUFFIX, read_stack, write_stack
from ..model.expressions import error_message, evaluate_parameters, evaluate_scalar
from ..model.layout_import import (OFFSET_HINT, OUTSIDE_NOTE, SLICES_HINT, check_sidewall_angle, layer_material_name)
from ..model.process_stack import mask_fills_window, mask_layers, parse_mask, stack_of_layers, unlisted_layers
from ..model.spec import ModelSpec, _expression_names, _to_plain
from .layout_export import FILE_UNITS

if not set(STL_SUFFIXES) <= set(UNITLESS_SUFFIXES):   # the STL unit check below relies on it
    raise ImportError('layout_import: STL files must be among the fab_import files that take a unit')
FILE_UNIT = 'file'   # the unit choice that keeps the file's own length unit (unit=None)
TARGETS = ('add', 'replace')   # import into the current model | replace it with a new model
EDIT_LABEL = 'Import layout'   # the undo label of an import into the current model

TITLE = 'Import layout'
INTRO = ('Reads the shapes of fabrication files (chip layouts, CAD drawings, pictures, circuit-board files, solids) '
         'and turns each layer into objects painted by one material. Choose the files, read their layers, then '
         'choose which layers to import and their materials.')
FILES_LABEL = 'Files'
FILES_TIP = ('The files to import: GDSII chip layouts (.gds), DXF drawings (.dxf), SVG pictures (.svg; each top-level '
             'group is a layer), Gerber circuit-board files (.gbr, .ger; one layer per file) and STL solids (.stl; '
             'one solid layer per file). Layers of the same name in several files are joined.')
NO_FILES_TEXT = 'Add the files to import.'
ADD_FILES = 'Add files…'
REMOVE_FILE = 'Remove'
READ_LABEL = 'Read layers'
READ_TIP = ('Read the chosen files and list their layers. Done by itself when the files, unit or GDS cell change; '
            'read again after editing a file on disk.')
STALE_TEXT = 'Read the layers of the chosen files first.'
FILES_CHANGED_TEXT = ('The files hold other layers than the ones read: read the layers again, then choose what to '
                      'import.')
MODEL_CHANGED_TEXT = 'The model changed while the layout was imported: import it again.'
UNIT_LABEL = 'Length unit in the files'
UNIT_TIP = ('The length one number in the DXF, SVG and STL files stands for. As the file says: the unit the file '
            'names (DXF drawing units, SVG sizes); STL files name none. GDS and Gerber files always carry their own.')
STL_UNIT_TEXT = f'STL files carry no length unit: choose one under {UNIT_LABEL!r}.'
CELL_LABEL = 'GDS top cell'
CELL_TIP = ('The cell of the GDS file to import, with every cell it places. Leave it empty when the file has one top '
            'cell (a cell no other cell places) that draws shapes: tool metadata cells such as KLayout\'s '
            '$$$CONTEXT_INFO$$$ are skipped.')
TARGET_LABEL = 'Import'
TARGET_LABELS = {'add': 'Add to the current model', 'replace': 'Replace the current model with a new one'}
if tuple(TARGET_LABELS) != TARGETS:
    raise ImportError(f'layout_import.TARGET_LABELS must name every target {TARGETS} in order')
TARGET_TIPS = {
    'add': ('The layers become new objects and materials of the open model (one undoable edit), at the coordinates '
            'of the files moved by the shift below. Materials of the model with the same name take the new objects.'),
    'replace': ('A new untitled model sized around the layout, with the margin below on every side. The open model is '
                'closed (you are asked first when it has unsaved changes).'),
}
ONE_D_TEXT = ('A 1D model cannot take imported shapes: its geometry is a line along x. Choose '
              f"'{TARGET_LABELS['replace']}'.")
COLUMNS = {'include': 'Import', 'layer': 'Layer', 'kind': 'Kind', 'file': 'File', 'material': 'Material',
           'z0': 'Bottom z [m]', 'z1': 'Top z [m]', 'angle': 'Wall angle [deg]'}
COLUMN_TIPS = {
    'include': 'Unchecked layers are left out.',
    'layer': ("The layer's name in the file: GDS 'layer/datatype' numbers, DXF layer names, SVG top-level groups; a "
              'Gerber or STL file is one layer named after the file.'),
    'kind': 'Flat: outlines in the plane (extruded over the heights in a 3D model). Solid: an STL body (3D models).',
    'file': 'The file (or files) the layer comes from.',
    'material': ('The material that paints the layer: a name of letters, digits and _, not starting with a digit. A '
                 'name the model already has adds the objects to that material.'),
    'z0': 'Bottom of the flat layer in the 3D model, in metres: a number or an expression of the model parameters.',
    'z1': 'Top of the flat layer in the 3D model, in metres: a number or an expression of the model parameters.',
    'angle': ('Tilt of the side walls from the vertical. 0 gives straight walls; a positive angle makes the shapes '
              'narrower toward the top (walls quoted as 82 degrees from the horizontal are 8 here), a negative one '
              'wider. The shapes have their drawn size at the bottom.'),
}
KIND_TEXTS = {False: 'Flat', True: 'Solid'}
Z_HINTS = {
    'add': 'The model is 3D: give every imported flat layer its bottom and top height.',
    'replace': ('Leave the heights empty for a flat (2D) model. Heights, or an imported solid layer, make the new '
                'model 3D: then every imported flat layer needs both heights.'),
}
NO_LAYERS_TEXT = 'Include at least one layer.'
STACK_LABEL = 'Process stack'
STACK_TIP = ('A file that says what the fabrication process makes of every layer: material, height, thickness, wall '
             'angle, films and etched regions. With one, nothing needs to be filled in per layer and the result is a '
             '3D model. Without one, fill in the table below; it can be saved as a stack file for the next layout.')
NO_STACK_TEXT = 'None: the layers are set below'
STACK_CHOOSE = 'Choose…'
STACK_CLEAR = 'None'
STACK_SAVE = 'Save as process stack…'
STACK_SAVE_TIP = ('Write the materials, heights and wall angles below into a stack file, so the next layout of this '
                  'process needs only that file. Every imported layer needs its two heights.')
STACK_SAVE_TITLE = 'Save process stack'
STACK_COLUMNS = (   # (header, tip) of the read-only table of a chosen stack; {unit}: the file's length unit
    ('Stack layer', "The name of the entry in the stack file; its objects are named after it."),
    ('Drawn on', 'The layout layers that draw it, combined with and / or / not.'),
    ('Material', 'A material of the stack file or of the library.'),
    ('Bottom z [{unit}]', 'Height of its bottom in the process, before the stack is placed in the model.'),
    ('Top z [{unit}]', 'Height of its top in the process, before the stack is placed in the model.'),
    ('Wall angle [deg]', 'Tilt of its walls from the vertical; positive is narrower toward the top.'),
    ('In these files', 'Whether the chosen files draw it.'))
STACK_FILM_TEXT = 'Whole window'
STACK_HINT = ('Later rows win where two overlap. To change something, edit the stack file and press Read layers.')
STACK_2D_TEXT = ('A process stack builds a 3D model, and this model is not 3D. Choose '
                 f"'{TARGET_LABELS['replace']}', or open a 3D model.")
SHIFT_TIP = ('Moves the imported shapes by this much, in metres: a number or an expression of the model parameters. '
             '0 keeps the coordinates of the files.')
MARGIN_TIP = ('Space around the layout on every side of the new model, in metres. Empty: a tenth of the largest '
              'extent of the layout, or what the process stack says. With a process stack a negative margin cuts the '
              'layout, so its waveguides run out through the sides.')
SLICES_TIP = ('Solids with slanted or curved faces are approximated by this many flat steps in height. Solids whose '
              'faces are all horizontal or vertical are imported exactly: leave it empty for them.')
_INTEGER = re.compile(r'\s*\d+\s*')
SLICES_LABEL = 'Steps of slanted solids'
_HINTS = ((UNIT_HINT, f"choose the unit under '{UNIT_LABEL}'"), (CELL_HINT, f"fill in '{CELL_LABEL}'"),
          (SLICES_HINT, f"fill in '{SLICES_LABEL}'"), (OFFSET_HINT, 'use the Shift fields'))
_READ_LOCK = threading.Lock()
_LAST_READ = {}   # one entry: {(paths, unit, cell, file stamps): (Layout, sources)} of the last Read layers


def dialog_text(text) -> str:
    """A reader / import message with its option advice ('give unit', ...) in the dialog's words."""
    for hint, words in _HINTS:
        text = text.replace(hint, words)
    return text


def file_kinds(paths) -> list:
    """io.fab_import.import_format of each path ('gds' | 'dxf' | 'svg' | 'gerber' | 'stl'); ValueError naming a
    file of another ending."""
    return [import_format(path) for path in paths]


def file_fields() -> list:
    """The fields of the chosen files: [{key, label, kind ('choice' | 'text'), tip, value, choices [[key, label]]
    (choice), suffixes (shown while a chosen file ends in one of them)}]."""
    return [{'key': 'unit', 'label': UNIT_LABEL, 'kind': 'choice', 'tip': UNIT_TIP, 'value': FILE_UNIT,
             'choices': [[FILE_UNIT, 'As the file says']] + [[key, label] for key, _, label in FILE_UNITS],
             'suffixes': list(UNITLESS_SUFFIXES)},
            {'key': 'cell', 'label': CELL_LABEL, 'kind': 'text', 'tip': CELL_TIP, 'value': '',
             'suffixes': list(GDS_SUFFIXES)}]


def target_fields(spec) -> list:
    """The fields of the import target for this model: [{key, label, kind 'text', tip, value, targets (the targets it
    applies to), solid (true: shown only while a solid layer is imported)}]. A field absent here never applies."""
    fields = [{'key': key, 'label': f'Shift {axis} [m]', 'kind': 'text', 'tip': SHIFT_TIP, 'value': '0',
               'targets': ['add'], 'solid': False}
              for key, axis in (('dx', 'x'), ('dy', 'y')) + ((('dz', 'z'),) if spec.dimensions == 3 else ())]
    fields += [{'key': 'margin', 'label': 'Margin [m]', 'kind': 'text', 'tip': MARGIN_TIP, 'value': '',
                'targets': ['replace'], 'solid': False},
               {'key': 'slices', 'label': SLICES_LABEL, 'kind': 'text', 'tip': SLICES_TIP, 'value': '',
                'targets': list(TARGETS), 'solid': True}]
    return fields


def dialog_info(spec, start_folder) -> dict:
    """GET /api/layout/import_info: {title, intro, folder (the file dialog's start), files_label, files_tip,
    no_files, add_files, remove_file, read_label, read_tip, stale, suffixes (the file filter), file_fields,
    target_label, targets [[key, label, tip, problem (null: allowed)]], target (the default), three_d (the current
    model is 3D), columns, column_tips, z_hints {target: text}, target_fields, no_layers, stack {label, tip, none,
    choose, clear, save, save_tip, save_title, suffixes} (the process stack row and the save button)}."""
    add_problem = ONE_D_TEXT if spec.dimensions == 1 else None
    return {'title': TITLE, 'intro': INTRO, 'folder': start_folder, 'files_label': FILES_LABEL,
            'files_tip': FILES_TIP, 'no_files': NO_FILES_TEXT, 'add_files': ADD_FILES, 'remove_file': REMOVE_FILE,
            'read_label': READ_LABEL, 'read_tip': READ_TIP, 'stale': STALE_TEXT, 'suffixes': list(IMPORT_SUFFIXES),
            'file_fields': file_fields(), 'target_label': TARGET_LABEL,
            'targets': [[key, TARGET_LABELS[key], TARGET_TIPS[key], add_problem if key == 'add' else None]
                        for key in TARGETS],
            'target': TARGETS[1] if add_problem else TARGETS[0], 'three_d': spec.dimensions == 3,
            'columns': dict(COLUMNS), 'column_tips': dict(COLUMN_TIPS), 'z_hints': dict(Z_HINTS),
            'target_fields': target_fields(spec), 'no_layers': NO_LAYERS_TEXT,
            'stack': {'label': STACK_LABEL, 'tip': STACK_TIP, 'none': NO_STACK_TEXT, 'choose': STACK_CHOOSE,
                      'clear': STACK_CLEAR, 'save': STACK_SAVE, 'save_tip': STACK_SAVE_TIP,
                      'save_title': STACK_SAVE_TITLE, 'suffixes': [STACK_SUFFIX]}}


def read_arguments(body) -> dict:
    """io.fab_import.read_layout keyword arguments {paths, unit, cell} of the answers {files: [path], unit (FILE_UNIT
    or a layout_export.FILE_UNITS key), cell}: the unit only when a DXF / SVG / STL file is chosen, the cell only
    for a GDS file (else they are ignored, as the dialog hides them). ValueError with a plain text for a missing or
    wrong answer."""
    files = body.get('files')
    if not isinstance(files, list) or not all(isinstance(path, str) for path in files):
        raise ValueError(f'files must be a list of file paths, got {files!r}')
    paths = [os.path.abspath(os.path.expanduser(path.strip())) for path in files if path.strip()]
    if not paths:
        raise ValueError(NO_FILES_TEXT)
    if len(set(paths)) != len(paths):
        raise ValueError('A file is chosen twice: remove the copy.')
    kinds = file_kinds(paths)
    for path in paths:
        if not os.path.isfile(path):
            raise ValueError(f'The file {path} does not exist.')
    unit = cell = None
    if any(path.lower().endswith(UNITLESS_SUFFIXES) for path in paths):
        units = {key: value for key, value, _ in FILE_UNITS}
        key = body.get('unit')
        if key != FILE_UNIT and key not in units:
            raise ValueError(f"unit must be one of {', '.join((FILE_UNIT,) + tuple(units))}, got {key!r}")
        if key == FILE_UNIT and 'stl' in kinds:
            raise ValueError(STL_UNIT_TEXT)
        unit = None if key == FILE_UNIT else units[key]
    if any(path.lower().endswith(GDS_SUFFIXES) for path in paths):
        text = body.get('cell')
        if not isinstance(text, str):
            raise ValueError(f'cell must be a text, got {text!r}')
        cell = text.strip() or None
    return {'paths': paths, 'unit': unit, 'cell': cell}


def _read_error(exc, paths) -> ValueError:
    """The refusal of a file that could not be read (OSError: the user's to fix, not a server error)."""
    name = exc.filename or (paths[0] if len(paths) == 1 else ', '.join(paths))
    return ValueError(f'Could not read {name}: {exc.strerror or exc}')


def read_files(arguments) -> tuple:
    """(Layout, sources) of io.fab_import.read_layout for read_arguments {paths, unit, cell} on the caller's thread
    (CPU): the last result while the same files are unchanged (size and modification time), so the import does not
    read what Read layers just read. ValueError with the reader's text (dialog_text) for a file it cannot read."""
    paths = arguments['paths']
    try:
        stamps = tuple((stat.st_mtime_ns, stat.st_size) for stat in map(os.stat, paths))
        key = (tuple(paths), arguments['unit'], arguments['cell'], stamps)
        with _READ_LOCK:
            cached = _LAST_READ.get(key)
        if cached is not None:
            return cached
        result = read_layout(paths, unit=arguments['unit'], cell=arguments['cell'])
    except OSError as exc:
        raise _read_error(exc, paths) from exc
    except ValueError as exc:
        raise ValueError(dialog_text(str(exc))) from exc
    with _READ_LOCK:
        _LAST_READ.clear()
        _LAST_READ[key] = result
    return result


def read_stack_file(body):
    """(ProcessStack, path) of the answer stack_file (''  or absent: (None, '')); ValueError with a plain text."""
    text = _answer_text({'stack_file': '', **body}, 'stack_file', STACK_LABEL)
    if not text:
        return None, ''
    path = os.path.abspath(os.path.expanduser(text))
    try:
        return read_stack(path), path
    except OSError as exc:
        raise _read_error(exc, [path]) from exc


def stack_table(stack, names) -> dict:
    """The read-only table of a chosen stack for a layout with these layer names: {columns: [[header, tip]], rows:
    [[text]], hint}."""
    rows = []
    for layer in stack.layers:
        mask = None if layer.mask is None else parse_mask(layer.mask)
        missing = sorted(mask_layers(mask) - set(names))
        absent = f" ({', '.join(missing)} not in the files)" if missing else ''
        built = mask_fills_window(mask) or bool(mask_layers(mask) & set(names))
        rows.append([layer.name, STACK_FILM_TEXT if mask is None else layer.mask, layer.material, f'{layer.z:g}',
                     f'{layer.z + layer.thickness:g}', f'{layer.sidewall_angle:g}' if mask is not None else '',
                     ('Film' if mask is None else 'Yes' if built else 'No') + absent])
    extra = unlisted_layers(stack, names)
    hint = STACK_HINT + (f" Layers of the files that the stack does not name (not imported): {', '.join(extra)}."
                         if extra else '')
    return {'columns': [[label.format(unit=stack.length_unit), tip] for label, tip in STACK_COLUMNS], 'rows': rows,
            'hint': hint}


def read_layers(body) -> dict:
    """POST /api/layout/import_layers: the layers of the chosen files (read_arguments, read_files): {layers: [{name,
    solid, kind (text), material (the suggested name), file (full paths), file_text (file names)}], lines: [[level,
    text]] (one 'warning' line per reader note), status, stack (null, or the stack_table of the chosen stack_file)}.
    ValueError with the reader's text for a file it cannot read."""
    arguments = read_arguments(body)
    stack, _ = read_stack_file(body)
    layout, sources = read_files(arguments)
    rows = []
    for layer in layout.layers:
        solid = layer.triangles is not None
        files = sources[layer.name].split(', ')
        rows.append({'name': layer.name, 'solid': solid, 'kind': KIND_TEXTS[solid],
                     'material': layer_material_name(layer.name), 'file': sources[layer.name],
                     'file_text': ', '.join(os.path.basename(path) for path in files)})
    count = len(rows)
    return {'layers': rows, 'stack': None if stack is None else stack_table(stack, [row['name'] for row in rows]),
            'lines': [['warning', f'Import layout: {dialog_text(note)}'] for note in layout.notes],
            'status': f"{count} layer{'' if count == 1 else 's'} read"
                      + (f", {len(layout.notes)} note{'' if len(layout.notes) == 1 else 's'} in Messages"
                         if layout.notes else '')}


def _answer_text(body, key, label):
    text = body.get(key)
    if not isinstance(text, str):
        raise ValueError(f'{label}: expected a text, got {text!r}')
    return text.strip()


def _number(text, values, label) -> float:
    try:
        return evaluate_scalar(text, values)
    except ValueError as exc:   # ExpressionError included: the label tells which answer is wrong
        raise ValueError(f'{label}: {error_message(exc)}') from exc


def import_arguments(spec, body) -> dict:
    """{target, files, layers (the imported layer names; None with a process stack), read (the read_arguments, for
    read_files), and the api.import_layout keyword arguments materials, stack, sidewalls, process_stack, offset,
    margin, slices, title} of the dialog's answers {files, unit, cell, stack_file (a process stack file: the layer
    answers are then ignored; '' none), target: 'add' | 'replace', layers: [{name, solid, include, material, z0, z1,
    angle}] (the rows of read_layers), dx, dy, dz, margin, slices}. Expressions are evaluated over the current model's
    parameters when adding to it, over none for a new model; the fields target_fields does not apply to the target are
    ignored whatever the body says. ValueError with a plain text for a missing or wrong answer."""
    read = read_arguments(body)
    target = body.get('target')
    if target not in TARGETS:
        raise ValueError(f"target must be one of {', '.join(TARGETS)}, got {target!r}")
    if target == 'add' and spec.dimensions == 1:
        raise ValueError(ONE_D_TEXT)
    process_stack, _ = read_stack_file(body)
    if process_stack is not None and target == 'add' and spec.dimensions != 3:
        raise ValueError(STACK_2D_TEXT)
    rows = [] if process_stack is not None else body.get('layers')
    if process_stack is None and (not isinstance(rows, list) or not rows):
        raise ValueError(STALE_TEXT)
    parameter_values = None

    def number(text, label):
        nonlocal parameter_values
        if parameter_values is None:
            parameter_values = evaluate_parameters(spec.parameters) if target == 'add' else {}
        return _number(text, parameter_values, label)

    materials, chosen, names = {}, [], set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get('name'), str):
            raise ValueError(f'a layer answer must be an object with its name, got {row!r}')
        name = row['name']
        if name in names:
            raise ValueError(f"layer '{name}' is answered twice")
        names.add(name)
        for key in ('include', 'solid'):
            if not isinstance(row.get(key), bool):
                raise ValueError(f"layer '{name}': {key} must be true or false, got {row.get(key)!r}")
        if not row['include']:
            materials[name] = None
            continue
        material = _answer_text(row, 'material', f"Material of layer '{name}'")
        if not material:
            raise ValueError(f"Give the material of layer '{name}' (or uncheck it to leave it out).")
        materials[name] = material
        chosen.append(row)
    if not chosen and process_stack is None:
        raise ValueError(NO_LAYERS_TEXT)
    # solid echoes the read_layers row: api.import_layout refuses a wrong one itself, check_imported changed files
    solids = [row['name'] for row in chosen if row['solid']]
    heights = {}
    if target == 'replace' or spec.dimensions == 3:   # the height columns apply
        for row in chosen:
            if row['solid']:
                continue
            texts = [_answer_text(row, key, f"{COLUMNS[key]} of layer '{row['name']}'") for key in ('z0', 'z1')]
            if any(texts):
                heights[row['name']] = texts
    three_d = spec.dimensions == 3 if target == 'add' else bool(heights or solids)
    if not three_d and solids:
        raise ValueError(f"Layer '{solids[0]}' is a solid: it fits only into a 3D model. Leave it out, choose "
                         f"'{TARGET_LABELS['replace']}', or open a 3D model.")
    stack, sidewalls = {}, {}
    if three_d:
        why = 'the model is 3D' if target == 'add' else 'the new model is 3D (a height is given or a solid is imported)'
        for row in chosen:
            if row['solid']:
                continue
            texts = heights.get(row['name'], ['', ''])
            if not all(texts):
                raise ValueError(f"Give the bottom and top height of layer '{row['name']}': {why}.")
            z0, z1 = (number(text, f"{COLUMNS[key]} of layer '{row['name']}'")
                      for text, key in zip(texts, ('z0', 'z1')))
            if not z1 > z0:
                raise ValueError(f"Layer '{row['name']}': the top height must be above the bottom height.")
            stack[row['name']] = (z0, z1)
            text = _answer_text(row, 'angle', f"{COLUMNS['angle']} of layer '{row['name']}'")
            if text:   # empty: vertical walls
                sidewalls[row['name']] = number(text, f"{COLUMNS['angle']} of layer '{row['name']}'")
                check_sidewall_angle(row['name'], sidewalls[row['name']])
    applies = {field['key']: field for field in target_fields(spec)
               if target in field['targets'] and (not field['solid'] or solids)}
    offset = None
    if target == 'add':
        shift = []
        for key in ('dx', 'dy', 'dz'):
            if key not in applies:
                continue
            label = applies[key]['label']
            text = _answer_text(body, key, label)
            if not text:
                raise ValueError(f'Give {label} (0 keeps the coordinates of the files).')
            shift.append(number(text, label))
        offset = tuple(shift)
    margin = None
    if 'margin' in applies:
        text = _answer_text(body, 'margin', applies['margin']['label'])
        if text:
            margin = number(text, applies['margin']['label'])
            if not margin >= 0.0 and process_stack is None:
                raise ValueError(f"{applies['margin']['label']}: give zero or more, got {text}.")
    slices = None
    if 'slices' in applies:
        text = _answer_text(body, 'slices', applies['slices']['label'])
        if text:
            if not _INTEGER.fullmatch(text) or int(text) < 1:
                raise ValueError(f"{applies['slices']['label']}: give a whole number of at least 1, got {text}.")
            slices = int(text)
    return {'target': target, 'files': read['paths'], 'read': read,
            'layers': None if process_stack is not None else [row['name'] for row in chosen],
            'materials': materials, 'stack': stack or None, 'sidewalls': sidewalls, 'process_stack': process_stack,
            'offset': offset, 'margin': margin, 'slices': slices, 'title': new_model_title(read['paths'])}


def save_stack(spec, body) -> dict:
    """POST /api/layout/save_stack: write the per-layer answers (import_arguments) as a process stack file at the
    answer path, in micrometres: {path, lines, status}. A material takes its definition from the current model, else
    the library, else an empty one with a warning. ValueError with a plain text for answers a stack cannot hold."""
    path = _answer_text(body, 'path', STACK_LABEL)
    if not path.lower().endswith(STACK_SUFFIX):
        raise ValueError(f'A process stack file ends in {STACK_SUFFIX}, got {path!r}.')
    arguments = import_arguments(spec, {**body, 'stack_file': ''})
    heights, materials = arguments['stack'] or {}, arguments['materials']
    if not heights:
        raise ValueError('A process stack describes a 3D model: give the bottom and top height of every imported '
                         f"layer (choose '{TARGET_LABELS['replace']}' when the current model is not 3D).")
    solids = [name for name in arguments['layers'] if name not in heights]
    if solids:
        raise ValueError(f"Layer '{solids[0]}' is a solid: a process stack holds flat layers only. Leave it out.")
    used = {materials[name] for name in arguments['layers']}
    definitions = {material.name: material for material in spec.materials if material.name in used}
    parameters = {parameter.name for parameter in spec.parameters}
    for name, material in definitions.items():
        needed = sorted(parameters & _names_in(_to_plain([material.properties, material.dispersion], 'material')))
        if needed:
            raise ValueError(f"Material '{name}' uses parameters of this model ({', '.join(needed)}), which a stack "
                             'file cannot hold: give it numbers first.')
    stack, undefined = stack_of_layers(
        [(name, materials[name], *heights[name], arguments['sidewalls'].get(name, 0.0))
         for name in arguments['layers']],
        definitions=definitions, margin=arguments['margin'],
        ignore_layers=[name for name, material in materials.items() if material is None], title=arguments['title'])
    try:
        written = write_stack(stack, os.path.abspath(os.path.expanduser(path)))
    except OSError as exc:
        raise ValueError(f'Could not write {exc.filename or path}: {exc.strerror or exc}') from exc
    lines = [['info', f'Process stack saved to {written}']]
    lines += [['warning', f"Process stack: material '{name}' is neither in this model nor in the library: its entry in "
                          'the file has no properties yet'] for name in undefined]
    return {'path': written, 'lines': lines, 'status': f'Process stack saved to {written}'}


def _names_in(value) -> set:
    """Names used by the expression texts of a nested plain value."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        return set().union(*map(_names_in, value))
    return set(_expression_names(value))


def new_model_title(paths) -> str:
    """The title of a model made from the files: 'Layout <first file stem>' (' and more' for several files)."""
    stem = os.path.splitext(os.path.basename(paths[0]))[0]
    return f"Layout {stem}{' and more' if len(paths) > 1 else ''}"


def check_imported(result, imported) -> None:
    """ValueError (FILES_CHANGED_TEXT) when the api.import_layout result holds other layers than the answers imported
    (the files changed after Read layers: a layer the dialog never showed would be imported with its default
    material). imported None: a process stack chose the layers."""
    if imported is not None and sorted(record['layer'] for record in result['layers']) != sorted(imported):
        raise ValueError(FILES_CHANGED_TEXT)


def import_edit(imported):
    """The ModelDocument.mutate fn of an import into the current model: the document's spec takes every ModelSpec
    field of the imported model (api.import_layout's copy of it plus the new objects and materials); its
    source_folder (not a field) stays."""
    if not isinstance(imported, ModelSpec):
        raise TypeError(f'expected the imported ModelSpec, got {type(imported).__name__}')

    def apply(spec):
        for item in dataclasses.fields(ModelSpec):
            setattr(spec, item.name, getattr(imported, item.name))
    return apply


def import_report(result, target) -> dict:
    """The Messages lines and status text of an api.import_layout result: {lines: [[level, text]] (one 'info' line
    per imported layer: its material, object count and file; one 'warning' line per note), status}."""
    lines = []
    for record in result['layers']:
        count = record['objects']
        origin = f"imported from {record['file']}" if record['file'] else 'added as a film'
        place = (f", z = {record['z0']:g} to {record['z1']:g} m" if 'z0' in record else '')
        lines.append(['info', f"Layer '{record['layer']}' {origin}: {count} object{'' if count == 1 else 's'} painted "
                              f"by material '{record['material']}'{place}"])
    lines += [['warning', f'Import layout: {dialog_text(note)}'] for note in result['notes']
              if note != OUTSIDE_NOTE]   # the canvas notes geometry outside the simulated region
    count = len(result['layers'])
    layers = f"{count} layer{'' if count == 1 else 's'}"
    status = (f'Imported {layers} into the model (Edit > Undo takes them out again)' if target == 'add'
              else f"New model '{result['model'].title}' from {layers} (untitled: Save As keeps it)")
    return {'lines': lines, 'status': status}
