# open_sol/web — gotchas

Sub file of the root `structure_conventions.md` (read that first): the browser GUI's local server. The protocol
(routes, SSE event types and payloads, the extension contract) lives in the `server.py` module docstring: change it
there and in `static/` together.

- One process = one ModelDocument + one BackendWorker (as one Qt window = one process). A second model needs a second
  server; never a second worker or document in the same process.
- Threading: request threads, the pump thread (`worker_pump.WorkerPump`, 30 ms polls) and the backend worker. Every
  document access and every pump call holds `app.doc_lock` (one RLock shared by both, so no lock order exists). Document
  signal handlers and pump handlers run under it and only queue SSE messages (`EventHub.publish` never blocks): never
  do I/O or wait there. `app.worker_call` blocks for the pump, so it refuses to run while the caller holds the lock.
- Document edits are not re-entrant (as in the Qt GUI): a signal handler must not edit the document.
- `WorkerPump` is a port of `gui.worker_bridge.WorkerBridge` (job tracking, generation, latest-value order): a change of
  one is a change of the other. Differences: `on_error` gets the TaskFailed event, events carry `current` instead of an
  `event_is_current` query.
- Payloads go through `jsonify.to_jsonable`: ndarrays become `{'$array': id, shape, dtype}` references into the LRU
  `ArrayStore` (bytes at `/array/<id>`, little-endian); never send arrays as JSON lists. An unknown type raises
  TypeError (an `error` event): extend `to_jsonable`, do not stringify. Non-finite floats become null.
- Errors: `server.USER_ERRORS` -> `{ok: false, error}`; anything else -> HTTP 500 + an `error` SSE event + stderr.
- Loopback hosts only by default; the Host / Origin / JSON content-type checks (`_Handler._origin_allowed`) guard against
  other web pages driving the server (it can open, save and run files). Remote use: SSH tunnel.
- `model_view.tree` repeats `gui.model_tree._tree_nodes`'s node order with plainer labels (that one needs Qt helpers):
  a new tree node goes into both.
- Settings (`app_settings.AppSettings`, one per process: `app.app_settings`, made before the extensions register and
  reused by `settings_api`): one JSON file shared by every server process; each write is read-modify-write of its own
  key under an inter-process file lock (atomic replace), so never cache and write back the whole object. Open / Save
  record the recent file and the model folder outside doc_lock; Open example does not (as the Qt GUI: a recent entry
  would open the example titled, and Save would overwrite it). `start_directory` falls back to the home folder.
- Plot styles: ONE PlotStyle per key (`PLOT_STYLE_KEYS`), shared by every plot of that kind (as the Qt GUI's
  `_SharedPlotStyle`), not one per plot.
- Examples: the only list is `GET /api/examples` (`app_settings.examples_menu_tree`; the `list_examples` op calls
  that route); `open_example` takes its `file`.
  `app_settings.ExampleCatalog` is a copy of `gui/examples.py` (gui imports Qt): change both together with
  examples/README.md "Naming".
