"""Performance routes of the browser GUI (static/performance.js): the run history of this computer as first, previous
and current run of one model, of one module and of all modules. Data: times_report.history; rules, texts and tables:
app_state.run_history_view; drawings: app_state.run_history_charts.

  GET  /api/performance?<choices>&width=PX   {scope, name, crumbs, controls, search, html, chart, table, after, page, css,
                                  tip, picture, open_model, model}: the view for the choices of run_history_view.Choice (scope '': the
                                  open model if it has runs, else all modules). chart: SVG at that width; table: the
                                  same numbers as HTML; model: null or {name, open (it is the open model), file (it can
                                  be opened), solver_box (the solver that takes the most time)}. Clickable parts carry data-scope / data-name, data-show, data-pick
                                  (a solver) and data-box (a box of the solve flow)
  GET  /api/performance/picture.svg?<choices>   the chart as saved: heading, legend, light colours
  POST /api/performance/save {path, choices, png?}   .svg / .png (png: base64 of picture.svg rendered by the page), .csv (the
                                  numbers of every page) or .json (what `times --history` writes) -> {path}

What is saved is made from history.shared: no folder of the user is in it. The answer for a module or for everything is
kept until the history file changes."""
import base64
import json
import os
import threading

from ..app_state import run_history_charts as charts
from ..app_state import run_history_view as view
from ..core.time_estimate import format_seconds

ROUTE_PREFIX = '/api/performance'
KEPT = 3                       # answers of the history kept (modules, everything)
MAX_PNG_BYTES = 48 * 1024**2
PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
WIDTHS = 300.0, 1500.0         # of the drawing [px]
SCRIPT = 'performance.js'


def register(app):
    routes = _PerformanceRoutes(app)
    app.route('GET', ROUTE_PREFIX, routes.show, exact=True)
    app.route('GET', ROUTE_PREFIX + '/picture.svg', routes.picture, exact=True)
    app.route('POST', ROUTE_PREFIX + '/save', routes.save, exact=True)
    if SCRIPT not in app.static_scripts:
        app.static_scripts.append(SCRIPT)


class _PerformanceRoutes:
    def __init__(self, app):
        self.app = app
        self.lock = threading.Lock()
        self.kept = {}                 # (scope, name): (state of the history file, answer), oldest first

    # ---- the history ----
    def _query(self, choice) -> dict:
        from ..times_report import history
        if choice.scope == view.MODEL:   # reads the model file too: it may have changed
            return history.query(model=choice.name)
        key, state = (choice.scope, choice.name), _file_state()
        with self.lock:
            known = self.kept.pop(key, None)
            if known is None or known[0] != state:
                known = state, history.query(module=choice.name if choice.scope == view.MODULE else None)
            self.kept[key] = known
            while len(self.kept) > KEPT:
                self.kept.pop(next(iter(self.kept)))
            return known[1]

    def _open_model(self) -> 'dict | None':
        """The history of the open model, None without one."""
        from ..times_report import history
        with self.app.doc_lock:
            file = self.app.document.history_file
        result = None if file is None else history.query(model=file)
        return result if result and result['models'] else None

    # ---- GET ----
    def show(self, _app, req):
        from ..times_report.tables import NOISE_SECONDS
        values = dict(req.query or {})
        low, high = WIDTHS
        width = min(max(float(values.pop('width', 800.0)), low), high)
        notes = []
        opened = self._open_model()
        open_key = opened['models'][0]['model'] if opened else None
        if not values.get('scope'):
            values['scope'] = view.MODEL if opened else view.ALL
            values['name'] = open_key or ''
            if not opened:
                notes.append(view.MODEL_NOT_RUN)
        choice = view.parsed(values)
        result = self._query(choice)
        reply = {'scope': choice.scope, 'name': choice.name, 'crumbs': view.crumbs(choice, result),
                 'controls': view.controls(choice), 'search': choice.scope != view.MODEL, 'filter_tip': view.FILTER_TIP,
                 'css': charts.palette_css('.perf-panel'), 'tip': view.READING.format(floor=format_seconds(NOISE_SECONDS)), 'chart': '', 'table': '', 'page': None,
                 'model': None, 'open_model': open_key, 'picture': f'performance_{_file_word(choice, result)}'}
        if not result['models']:
            from ..times_report import history_store
            off = history_store.path() is None
            return {**reply, 'controls': [], 'search': False, 'html': view.empty_html(off)}
        fill = {view.MODEL: _model, view.ALL: _modules}[choice.scope] if not choice.is_list else _list
        reply.update(fill(result, choice, width))
        reply['html'] = view.notes_html(notes) + reply['html']
        if choice.scope == view.MODEL:
            entry = view.shown_entry(result, choice)
            reply['model'] = {'name': entry['model'], 'open': entry['model'] == open_key,
                              'file': entry['file'] if entry['file'] and os.path.isfile(entry['file']) else None,
                              'solver_box': view.main_solver_box(view.shown_series(entry, choice))}
        return reply

    def picture(self, _app, req):
        choice = view.parsed(dict(req.query or {}))
        return 'image/svg+xml', self._picture(choice).encode('utf-8'), {'Cache-Control': 'no-store'}

    def _shared(self, choice) -> dict:
        from ..times_report import history
        result = history.shared(self._query(choice))
        if not result['models']:
            raise ValueError('there are no runs to save')
        return result

    def _picture(self, choice) -> str:
        result = self._shared(choice)
        draw = {view.MODEL: _model, view.ALL: _modules}[choice.scope] if not choice.is_list else _list
        return draw(result, choice, charts.PICTURE_WIDTH, themed=False)['chart']

    # ---- POST ----
    def save(self, _app, req):
        body = req.json if isinstance(req.json, dict) else {}
        path, values = body.get('path'), body.get('choices')
        if not isinstance(path, str) or not path or not isinstance(values, dict):
            raise ValueError("expected {'path': a .png, .svg, .csv or .json file, 'choices': {...}, 'png': base64 for a .png}")
        choice = view.parsed(values)
        path = os.path.abspath(os.path.expanduser(path))
        suffix = os.path.splitext(path)[1].lower()
        if suffix == '.svg':
            content = self._picture(choice).encode('utf-8')
        elif suffix == '.png':
            content = _png_bytes(body.get('png'))
        elif suffix == '.csv':
            content = view.csv_text(self._shared(choice), choice).encode('utf-8-sig')   # a spreadsheet reads × and →
        elif suffix == '.json':
            content = json.dumps(self._shared(choice), indent=1).encode('utf-8')
        else:
            raise ValueError(f'a file of type .png, .svg, .csv or .json is needed, got {os.path.basename(path)!r}')
        with open(path, 'wb') as file:
            file.write(content)
        return {'path': path}


# ---- the three views: {html, chart, table, page} ----
def _model(result, choice, width, themed=True) -> dict:
    from ..times_report.tables import NOISE_SECONDS
    entry = view.shown_entry(result, choice)
    series = view.shown_series(entry, choice)
    lines = () if themed else charts.picture_lines(choice, result, view.solver_text(series))
    chart = charts.model_chart(entry, choice, series, NOISE_SECONDS, width, themed, lines)
    if not themed:
        return {'chart': chart}
    return {'html': view.model_html(result, entry, series, choice), 'chart': chart, 'table': view.boxes_table(series, choice)}


def _list(result, choice, width, themed=True) -> dict:
    from ..times_report.tables import NOISE_SECONDS
    items = view.items_of(result['models'], choice)
    parts = view.sections(items, choice)
    shown, page = view.page_of(parts, choice.page)
    module = choice.name if choice.scope == view.MODULE else ''
    if not parts:
        if not themed:
            raise ValueError(view.NO_MATCH)
        chart = ''
    else:
        lines = () if themed else charts.picture_lines(choice, result, f"Rows {page['text']}" if page else '')
        chart = charts.list_chart(shown, parts, choice, module, NOISE_SECONDS, width, themed, lines)
    if not themed:
        return {'chart': chart}
    models = len({item.key for item in items})
    html = (view.tiles_html(view.counts_of(items), choice, models) + view.sum_html(items, choice)
            + ('' if parts else view.notes_html([view.NO_MATCH])))
    renew = [view.RENEW_NOTE.format(name=module)] if any(item.entry['group'] == 'example' for item in items) and module else []
    return {'html': html, 'chart': chart, 'table': view.list_table(shown, choice), 'page': page,
            'after': view.notes_html(renew)}


def _modules(result, choice, width, themed=True) -> dict:
    rows = view.modules_of(result['models'], choice)
    lines = () if themed else charts.picture_lines(choice, result, view.MODULE_NOTE)
    if not rows:
        if not themed:
            raise ValueError(view.NO_MATCH)
        return {'html': view.notes_html([view.NO_MATCH]), 'chart': ''}
    chart = charts.modules_chart(rows, choice, width, themed, lines)
    if not themed:
        return {'chart': chart}
    own = [view.item_of(entry, entry['series'][0], choice.against) for entry in result['models']
           if entry['series'][0]['as_written'] and choice.group in ('', entry['group'])]
    return {'html': view.tiles_html(view.counts_of(own), choice, len(own)) + view.sum_html(own, choice), 'chart': chart,
            'after': view.lists_html(result['models'], choice) + view.notes_html([view.MODULE_NOTE, *result['notes']]),
            'table': view.modules_table(rows)}


def _file_state() -> tuple:
    """Changes with every run that is recorded."""
    from ..times_report import history_store
    file = history_store.path()
    if file is None or not file.is_file():
        return str(file), None
    state = file.stat()
    return str(file), state.st_mtime_ns, state.st_size


def _file_word(choice, result) -> str:
    """A name for a saved file: 'heat', 'all_modules', 'slab_steady'."""
    if choice.scope == view.ALL:
        return 'all_models' if choice.is_list else 'all_modules'
    name = result['scope']['name'].rpartition('/')[2].removesuffix('.json')
    return ''.join(char if char.isalnum() or char in '-_' else '_' for char in name)


def _png_bytes(text) -> bytes:
    if not isinstance(text, str):
        raise ValueError("png: base64 of the rendered picture is needed")
    data = base64.b64decode(text.removeprefix('data:image/png;base64,'), validate=True)
    if not data.startswith(PNG_MAGIC) or len(data) > MAX_PNG_BYTES:
        raise ValueError('png: not a PNG picture, or too large')
    return data
