"""Export and import layout routes of the browser GUI (File > Export layout… / Import layout…): fabrication files of
the document's geometry through api.export_layout, and model geometry from fabrication files through api.import_layout
(both CPU, numpy: run on the request thread, as the 3D preview's scene_figure, never under doc_lock); the dialogs'
fields, texts and answer checks from app_state.layout_export / layout_import.

  GET  /api/layout/info    app_state.layout_export.dialog_info: {available: false, reason} (a 1D model) | {available:
                           true, title, intro, path (the export folder / '<model stem>.gds'), file_tip, suffixes,
                           formats {suffix: label}, no_format, fields: [{key, label, kind: choice | text | check |
                           fixed, tip, value, choices, text, formats, layers}]}: a field shows while the file's suffix
                           is in its formats and the layer choice in its layers (null: any)
  POST /api/layout/export  {path, layers, z, thickness, unit (a FILE_UNITS key), background, unfold, clip} ->
                           {files, lines: [[level, text]], status}: the files written, the page's Messages lines (one
                           per file, one per note) and its status text. A model or answer that does not fit is a
                           refusal (400 {ok: false, error}: export_layout's ValueError / KeyError, a write error).
  GET  /api/layout/import_info    app_state.layout_import.dialog_info: {title, intro, folder, files_label, files_tip,
                           no_files, add_files, remove_file, read_label, read_tip, stale, suffixes, stack (texts
                           of the process stack row and its save button), file_fields: [{key, label, kind: choice |
                           text, tip, value, choices, suffixes}] (shown while a chosen file ends in one of its
                           suffixes), target_label, targets: [[key, label, tip, problem]], target,
                           three_d, columns, column_tips, z_hints {target: text}, target_fields: [{key, label, kind,
                           tip, value, targets, solid}] (shown for its targets, solid ones only while a solid layer is
                           imported), no_layers}
  POST /api/layout/import_layers  {files: [path], unit, cell, stack_file (a process stack file, '' none)} ->
                           {layers: [{name, solid, kind, material, file, file_text}], stack (null | {columns: [[label,
                           tip]], rows: [[text]], hint}: the stack read against these layers), lines: [[level, text]],
                           status}: Read layers (io.fab_import.read_layout)
  POST /api/layout/save_stack  the import's body plus {path} -> {path, lines, status}: the per-layer answers written
                           as a process stack file (io.stack_io); the document is not touched
  POST /api/layout/import  {files, unit, cell, stack_file, target: 'add' | 'replace', layers: [{name, solid, include,
                           material, z0, z1, angle}] (ignored with a stack_file), dx, dy, dz, margin, slices} ->
                           {target, lines: [[level, text]], status}: 'add'
                           is one undoable document edit (ModelDocument.mutate 'all', refused when the model changed
                           during the import), 'replace' the File > New / Open replacement (ModelDocument.set_spec,
                           untitled; the page asks about unsaved changes first); the files Read layers read are
                           not read again while unchanged (layout_import.read_files). Refusals as the export's."""
import os

from ..app_state import layout_import
from ..app_state.layout_export import dialog_info, export_arguments, export_report
from .app_settings import DIRECTORIES


def register(app):
    app.route('GET', '/api/layout/info', _get_info, exact=True)
    app.route('POST', '/api/layout/export', _post_export, exact=True)
    app.route('GET', '/api/layout/import_info', _get_import_info, exact=True)
    app.route('POST', '/api/layout/import_layers', _post_import_layers, exact=True)
    app.route('POST', '/api/layout/save_stack', _post_save_stack, exact=True)
    app.route('POST', '/api/layout/import', _post_import, exact=True)


def _get_info(app, _req):
    with app.doc_lock:
        spec = app.document.spec.copy()
        model_path = app.document.path
    folder = app.app_settings.start_directory('export', model_path)[0]
    return dialog_info(spec, folder, model_path)


def _post_export(app, req):
    if not isinstance(req.json, dict):
        raise ValueError('expected a JSON object body')
    with app.doc_lock:   # the document's current spec (its own copy: export_layout copies it again)
        spec = app.document.spec.copy()
    arguments = export_arguments(spec, req.json)
    path = arguments.pop('path')
    from ..api import export_layout   # api only inside functions (contract api_importers)
    try:
        result = export_layout(spec, path, **arguments)
    except OSError as exc:   # a file that cannot be written: the user's to fix, not a server error
        raise ValueError(f'Could not write {exc.filename or path}: {exc.strerror or exc}') from exc
    app.app_settings.remember_directory(path, 'export')
    return {'files': result['files'], **export_report(result)}


def _get_import_info(app, _req):
    with app.doc_lock:
        spec = app.document.spec.copy()
    # the folder this process last imported from, else the working folder the server started in (not the model's)
    remembered = app.app_settings.get(DIRECTORIES).get('import', '')
    folder = remembered if remembered and os.path.isdir(remembered) else os.getcwd()
    return layout_import.dialog_info(spec, folder)


def _post_import_layers(app, req):
    if not isinstance(req.json, dict):
        raise ValueError('expected a JSON object body')
    return layout_import.read_layers(req.json)


def _post_save_stack(app, req):
    if not isinstance(req.json, dict):
        raise ValueError('expected a JSON object body')
    with app.doc_lock:   # its materials define the stack's
        spec = app.document.spec.copy()
    result = layout_import.save_stack(spec, req.json)
    app.app_settings.remember_directory(result['path'], 'import')
    return result


def _post_import(app, req):
    if not isinstance(req.json, dict):
        raise ValueError('expected a JSON object body')
    with app.doc_lock:   # the model to add to, and its revision: the edit is refused when it changed meanwhile
        spec = app.document.spec.copy()
        revision = app.document.revision
    arguments = layout_import.import_arguments(spec, req.json)
    target, files, imported = arguments.pop('target'), arguments.pop('files'), arguments.pop('layers')
    layout = layout_import.read_files(arguments.pop('read'))   # Read layers' result while the files are unchanged
    from ..api import import_layout   # api only inside functions (contract api_importers)
    try:
        result = import_layout(files, model=spec if target == 'add' else None, layout=layout, **arguments)
    except ValueError as exc:   # option advice in the dialog's words
        raise ValueError(layout_import.dialog_text(str(exc))) from exc
    layout_import.check_imported(result, imported)
    with app.doc_lock:
        if target == 'add':
            if app.document.revision != revision:
                raise ValueError(layout_import.MODEL_CHANGED_TEXT)
            app.document.mutate('all', layout_import.import_edit(result['model']), layout_import.EDIT_LABEL)
        else:   # File > New / Open's replacement (_cmd_new / _cmd_open): an untitled model, undo cleared
            app.document.set_spec(result['model'], path=None)
    app.app_settings.remember_directory(files[0], 'import')
    return {'target': target, **layout_import.import_report(result, target)}
