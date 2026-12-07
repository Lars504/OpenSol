"""File > Export layout… rules of the browser GUI (web.layout_api, static/app.js): the dialog's fields for a model
(which apply to which fab format of io.fab_export and to which layer choice, their defaults: the cut height at
mid-height of a 3D domain, the file unit), its plain texts, the request checks that turn the dialog's answers into
api.export_layout arguments, and the log lines of a written layout. Qt-free; every text is made here."""
import math
import os

from ..core.mirror import mirror_faces
from ..io.fab_export import DEFAULT_UNIT, FAB_FORMATS, GERBER_UNIT, PLANE_FORMATS, SOLID_FORMATS
from ..model.expressions import error_message, evaluate_parameters, evaluate_scalar
from ..model.fab_layout import LAYER_MODES
from ..model.geometry import domain_size_z
from .form_text import format_number, format_quantity
from .result_pages import file_stem

GERBER_FORMAT = '.gbr'   # the plane format with a fixed unit (fab_export.GERBER_UNIT: millimetres)
if GERBER_FORMAT not in PLANE_FORMATS:
    raise ImportError(f'layout_export: {GERBER_FORMAT} is not one of the fab plane formats {PLANE_FORMATS}')
if not math.isclose(GERBER_UNIT, 1e-3):   # GERBER_UNIT_TEXT says millimetres
    raise ImportError(f'layout_export.GERBER_UNIT_TEXT says millimetres, fab_export.GERBER_UNIT is {GERBER_UNIT:g} m')
FORMAT_LABELS = {
    '.gds': 'GDSII chip layout (.gds)',
    '.dxf': 'DXF drawing for CAD programs (.dxf)',
    '.svg': 'SVG picture (.svg)',
    '.gbr': 'Gerber circuit-board files, one file per layer (.gbr)',
    '.stl': 'STL solid for CAD and 3D printing, one file per layer (.stl)',
}
if tuple(FORMAT_LABELS) != FAB_FORMATS:
    raise ImportError(f'layout_export.FORMAT_LABELS must name every fab format {FAB_FORMATS} in order')
LAYER_LABELS = {'material': 'One layer per material', 'object': 'One layer per drawn object'}
if tuple(LAYER_LABELS) != LAYER_MODES:
    raise ImportError(f'layout_export.LAYER_LABELS must name every layer choice {LAYER_MODES} in order')
FILE_UNITS = (('nm', 1e-9, 'Nanometres'), ('um', 1e-6, 'Micrometres'), ('mm', 1e-3, 'Millimetres'),
              ('m', 1.0, 'Metres'))   # (key, [m], label) of the file unit choice
DEFAULT_UNIT_KEY = next(key for key, value, _ in FILE_UNITS if math.isclose(value, DEFAULT_UNIT))

TITLE = 'Export layout'
INTRO = ('Writes the shapes of the model as fabrication files: chip layouts, drawings for CAD programs, circuit-board '
         'files or solids. The model is exported at its current parameter values.')
FILE_LABEL = 'File'
FILE_TIP = 'The file to write. Its ending chooses the format: ' + ', '.join(FORMAT_LABELS.values()) + '.'
NO_FORMAT_TEXT = ('Choose a file name ending in ' + ', '.join(FAB_FORMATS[:-1]) + ' or ' + FAB_FORMATS[-1]
                  + ': the ending chooses the format.')
ONE_D_TEXT = 'A 1D model has no layout to export: its geometry is a line along x.'
LAYERS_TIP = ('One layer per material: the region each material fills; where materials overlap, the one painted '
              'last wins, as in the simulation. One layer per drawn object: each object as drawn, overlaps kept.')
UNIT_TIP = 'The length one number in the file stands for. Chip layout programs usually expect micrometres.'
GERBER_UNIT_TEXT = 'Millimetres (Gerber files are always in millimetres)'
BACKGROUND_TIP = ('Also export the background material: the material that fills the whole simulated region where no '
                  'object is.')
UNFOLD_TIP = ('The model simulates only part of the device and uses mirror planes for the rest. Checked, the file '
              'also holds the mirrored part, so it shows the whole device.')
CLIP_TIP = 'Trim every layer to the simulated region: objects reaching past its edge are cut off there.'
THICKNESS_TIP = ('The flat drawing is stretched upward into a solid this tall, in metres. A number or an expression '
                 'of the model parameters.')


def _cut_height_tip(size_z):
    span = '' if size_z is None else f' (0 to {format_quantity(size_z, "m")})'
    return ('Height of the horizontal cut through the 3D model, in metres from the bottom of the simulated region'
            f'{span}. A number or an expression of the model parameters.')


def default_file_name(model_path) -> str:
    """'<model file stem>.gds' ('layout.gds' for an untitled model)."""
    stem = os.path.splitext(os.path.basename(model_path))[0] if model_path else ''
    return file_stem(stem, 'layout') + FAB_FORMATS[0]


def dialog_fields(spec) -> list:
    """The dialog's fields for this model: [{key, label, kind ('choice' | 'text' | 'check' | 'fixed'), tip, value
    (choice key, text or bool), choices [[key, label]] (choice), text (fixed), formats (the suffixes it applies to),
    layers (the layer choices it applies to; None: all)}]. A field absent here never applies to this model."""
    three_d = spec.dimensions == 3
    size_z = None
    if three_d:
        try:   # the default cut height; a model whose height does not evaluate leaves it empty (the export says why)
            size_z = domain_size_z(spec, evaluate_parameters(spec.parameters))
        except ValueError:
            size_z = None
    all_formats = list(FAB_FORMATS)
    fields = [{'key': 'layers', 'label': 'Layers', 'kind': 'choice', 'tip': LAYERS_TIP, 'value': LAYER_MODES[0],
               'choices': [[mode, LAYER_LABELS[mode]] for mode in LAYER_MODES], 'formats': all_formats,
               'layers': None}]
    if three_d:
        fields.append({'key': 'z', 'label': 'Cut height [m]', 'kind': 'text', 'tip': _cut_height_tip(size_z),
                       'value': '' if size_z is None else format_number(0.5 * size_z), 'formats': list(PLANE_FORMATS),
                       'layers': None})
    else:
        fields.append({'key': 'thickness', 'label': 'Thickness [m]', 'kind': 'text', 'tip': THICKNESS_TIP,
                       'value': '', 'formats': list(SOLID_FORMATS), 'layers': None})
    fields += [
        {'key': 'unit', 'label': 'Length unit in the file', 'kind': 'choice', 'tip': UNIT_TIP,
         'value': DEFAULT_UNIT_KEY, 'choices': [[key, label] for key, _, label in FILE_UNITS],
         'formats': [suffix for suffix in FAB_FORMATS if suffix != GERBER_FORMAT], 'layers': None},
        {'key': 'gerber_unit', 'label': 'Length unit in the file', 'kind': 'fixed', 'tip': UNIT_TIP,
         'text': GERBER_UNIT_TEXT, 'formats': [GERBER_FORMAT], 'layers': None},
        {'key': 'background', 'label': 'Include the background material', 'kind': 'check', 'tip': BACKGROUND_TIP,
         'value': False, 'formats': all_formats, 'layers': ['material']},
    ]
    if mirror_faces(spec):
        fields.append({'key': 'unfold', 'label': 'Add the mirrored part', 'kind': 'check', 'tip': UNFOLD_TIP,
                       'value': True, 'formats': all_formats, 'layers': None})
    fields.append({'key': 'clip', 'label': 'Trim to the simulated region', 'kind': 'check', 'tip': CLIP_TIP,
                   'value': False, 'formats': all_formats, 'layers': None})
    return fields


def dialog_info(spec, start_folder, model_path) -> dict:
    """GET /api/layout/info: {available, reason} for a model without a layout (1D), else {available, title, intro,
    path (start_folder / default_file_name), file_label, file_tip, suffixes (the file filter), formats {suffix:
    label}, no_format, fields (dialog_fields)}."""
    if spec.dimensions == 1:
        return {'available': False, 'reason': ONE_D_TEXT}
    return {'available': True, 'title': TITLE, 'intro': INTRO,
            'path': os.path.join(start_folder, default_file_name(model_path)), 'file_label': FILE_LABEL,
            'file_tip': FILE_TIP,
            'suffixes': list(FAB_FORMATS), 'formats': dict(FORMAT_LABELS), 'no_format': NO_FORMAT_TEXT,
            'fields': dialog_fields(spec)}


def export_arguments(spec, body) -> dict:
    """api.export_layout keyword arguments (path included) of the dialog's answers {path, layers, z, thickness, unit
    (a FILE_UNITS key), background, unfold, clip}: the fields dialog_fields does not apply to this format and layer
    choice are left at export_layout's defaults whatever the body says. ValueError with a plain text for a missing
    or wrong answer."""
    if spec.dimensions == 1:
        raise ValueError(ONE_D_TEXT)
    path = body.get('path')
    if not isinstance(path, str) or not path.strip():
        raise ValueError('Give the file to write.')
    path = os.path.abspath(os.path.expanduser(path.strip()))
    suffix = os.path.splitext(path)[1].lower()
    if suffix not in FAB_FORMATS:
        raise ValueError(NO_FORMAT_TEXT)
    folder = os.path.dirname(path)
    if not os.path.isdir(folder):
        raise ValueError(f'The folder {folder} does not exist.')
    layers = body.get('layers')
    if layers not in LAYER_MODES:
        raise ValueError(f"layers must be one of {', '.join(LAYER_MODES)}, got {layers!r}")
    applies = {field['key']: field for field in dialog_fields(spec)
               if suffix in field['formats'] and (field['layers'] is None or layers in field['layers'])}
    arguments = {'path': path, 'layers': layers}
    values = None
    for key, missing in (('z', 'Give the cut height.'), ('thickness', 'Give the thickness.')):
        if key not in applies:
            continue
        text = body.get(key)
        if not isinstance(text, str):
            raise ValueError(f'{key} must be a text, got {text!r}')
        if not text.strip():
            raise ValueError(missing)
        if values is None:
            values = evaluate_parameters(spec.parameters)
        try:
            arguments[key] = evaluate_scalar(text.strip(), values)
        except ValueError as exc:   # ExpressionError included: the field's label tells which answer is wrong
            raise ValueError(f"{applies[key]['label']}: {error_message(exc)}") from exc
    if 'unit' in applies:
        units = {key: value for key, value, _ in FILE_UNITS}
        if body.get('unit') not in units:
            raise ValueError(f"unit must be one of {', '.join(units)}, got {body.get('unit')!r}")
        arguments['unit'] = units[body['unit']]
    for key in ('background', 'unfold', 'clip'):
        if key in applies:
            if not isinstance(body.get(key), bool):
                raise ValueError(f'{key} must be true or false, got {body.get(key)!r}')
            arguments[key] = body[key]
    return arguments


def export_report(result) -> dict:
    """The Messages lines and status text of an api.export_layout result: {lines: [[level, text]] (one 'info' line
    per written file with its layers, one 'warning' line per note), status}."""
    by_file = {}
    for record in result['layers']:
        by_file.setdefault(record['file'], []).append(record)
    lines = []
    for path in result['files']:
        what = 'triangles' if os.path.splitext(path)[1].lower() in SOLID_FORMATS else 'shapes'
        parts = []
        for record in by_file.get(path, []):
            number = record.get('gds_layer')
            gds = f'GDS layer {number[0]}/{number[1]}, ' if number else ''
            parts.append(f"'{record['layer']}' ({gds}{record['items']} {what})")
        layer_word = 'layer' if len(parts) == 1 else 'layers'
        lines.append(['info', f"Layout written to {path}: {layer_word} {', '.join(parts)}"])
    lines += [['warning', f'Export layout: {note}'] for note in result['notes']]
    count = len(result['files'])
    status = (f'Layout exported to {result["files"][0]}' if count == 1
              else f'Layout exported to {count} files in {os.path.dirname(result["files"][0])}')
    return {'lines': lines, 'status': status}
