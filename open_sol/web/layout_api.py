"""Export layout routes of the browser GUI (File > Export layout…): fabrication files of the document's geometry
through api.export_layout (CPU, numpy: run on the request thread, as the 3D preview's scene_figure), the dialog's
fields, texts and answer checks from app_state.layout_export.

  GET  /api/layout/info    app_state.layout_export.dialog_info: {available: false, reason} (a 1D model) | {available:
                           true, title, intro, path (the export folder / '<model stem>.gds'), file_tip, suffixes,
                           formats {suffix: label}, no_format, fields: [{key, label, kind: choice | text | check |
                           fixed, tip, value, choices, text, formats, layers}]}: a field shows while the file's suffix
                           is in its formats and the layer choice in its layers (null: any)
  POST /api/layout/export  {path, layers, z, thickness, unit (a FILE_UNITS key), background, unfold, clip} ->
                           {files, lines: [[level, text]], status}: the files written, the page's Messages lines (one
                           per file, one per note) and its status text. A model or answer that does not fit is a
                           refusal (400 {ok: false, error}: export_layout's ValueError / KeyError, a write error)."""
from ..app_state.layout_export import dialog_info, export_arguments, export_report


def register(app):
    app.route('GET', '/api/layout/info', _get_info, exact=True)
    app.route('POST', '/api/layout/export', _post_export, exact=True)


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
