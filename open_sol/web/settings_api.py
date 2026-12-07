"""Settings routes of the browser GUI: settings (app_settings.AppSettings: recent files saved, the rest for this
process), recent files, file-dialog start folders and the Examples menu tree. Paths are the server's (the browser
never sees its disk otherwise)."""
from ..model.schema import get_registry
from .app_settings import SETTINGS, AppSettings, ExampleCatalog, examples_menu_tree


def _query_value(req, name, default=None):
    """One query parameter (parse_qs lists: the last value); default when absent."""
    value = (req.query or {}).get(name, default)
    if isinstance(value, (list, tuple)):
        value = value[-1] if value else default
    return value


def _body(req) -> dict:
    body = req.json
    if not isinstance(body, dict):
        raise ValueError('expected a JSON object as the request body')
    return body


def _document_path(app, req):
    """The model file the start folder follows: query 'document' (the window's model path), else the app's document
    (app_state ModelDocument.path) when the app has one, else None (untitled)."""
    path = _query_value(req, 'document')
    if path:
        return path
    document = getattr(app, 'document', None)
    if document is None:
        return None
    with app.doc_lock:   # the document is read only under it (server.py contract)
        return document.path


def register(app):
    """GET /api/settings -> {key: value} of every known key; POST /api/settings {key, value} -> {key, value: stored}
    (dict-valued keys merge per entry, None resets; unknown key or invalid value -> 400). GET /api/recent ->
    {files}; POST /api/recent {path} adds one first, {remove: path} drops one, {clear: true} empties it. GET
    /api/start_dir?kind=&document= -> {directory, source}; POST /api/start_dir {path, kind} remembers path's folder.
    GET /api/examples[?folder=] -> app_settings.examples_menu_tree. The AppSettings is app.app_settings (made here
    when absent), so other routes record opened files through it."""
    settings = getattr(app, 'app_settings', None)
    if settings is None:
        settings = AppSettings()
        app.app_settings = settings
    catalogs = {}                          # one ExampleCatalog, made on the first request (registry import)

    def catalog():
        if 'catalog' not in catalogs:
            registry = getattr(app, 'registry', None) or get_registry()
            catalogs['catalog'] = ExampleCatalog(registry)
        return catalogs['catalog']

    def get_settings(_app, _req):
        return {'path': str(settings.path), 'settings': settings.get_all(), 'keys': list(SETTINGS)}

    def post_settings(_app, req):
        body = _body(req)
        if 'key' not in body or 'value' not in body:
            raise ValueError("expected {'key': <setting name>, 'value': <value or null>}")
        key = body['key']
        return {'key': key, 'value': settings.set(key, body['value'])}

    def get_recent(_app, _req):
        return {'files': settings.recent_files()}

    def post_recent(_app, req):
        body = _body(req)
        if body.get('clear') is True:
            files = settings.set('recent_files', [])
        elif isinstance(body.get('remove'), str):
            files = settings.remove_recent_file(body['remove'])
        elif isinstance(body.get('path'), str):
            files = settings.add_recent_file(body['path'])
        else:
            raise ValueError("expected {'path': file} to add, {'remove': file} or {'clear': true}")
        return {'files': files}

    def get_start_dir(app_, req):
        directory, source = settings.start_directory(_query_value(req, 'kind', 'model'), _document_path(app_, req))
        return {'directory': directory, 'source': source}

    def post_start_dir(_app, req):
        body = _body(req)
        if not isinstance(body.get('path'), str) or not body['path']:
            raise ValueError("expected {'path': chosen file or folder, 'kind': ...}")
        return {'directory': settings.remember_directory(body['path'], body.get('kind', 'model'))}

    def get_examples(_app, req):
        return examples_menu_tree(catalog(), _query_value(req, 'folder'))

    app.route('GET', '/api/settings', get_settings)
    app.route('POST', '/api/settings', post_settings)
    app.route('GET', '/api/recent', get_recent)
    app.route('POST', '/api/recent', post_recent)
    app.route('GET', '/api/start_dir', get_start_dir)
    app.route('POST', '/api/start_dir', post_start_dir)
    app.route('GET', '/api/examples', get_examples)
