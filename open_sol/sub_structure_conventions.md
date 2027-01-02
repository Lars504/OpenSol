# open_sol (package root: api, CLI) — conventions & gotchas

Read the first section always, then those of the files you touch (`grep '^#'`). Root rules: structure_conventions.md.

## Facade and imports (`api/__init__.py`)
- `api/__init__.py` only re-exports the public names. No submodule shares a name with a facade function, so that
  `api.run` and `api.check` stay the functions.
- Dependencies run one way: common <- check_report; common <- pages <- results <- run_pipeline <- app / layout_cells /
  selftest_runner / surrogates. `design_loop` imports only common and the builder; it knows the solvers by their
  methods (no physics import). `photonic_circuits` imports only io.results_io and photonic_circuit, `circuit_page` also
  run_page and viz.
- A helper that code outside the package needs is public in its submodule and imported from there
  (`common.apply_parameters`, `selftest_runner.variant_specs`), never added to the facade.
- Code that patches an internal patches the submodule whose globals look it up; patching the facade changes nothing.
- A new argument in `api/` or `__main__.py` goes into `model/describe.py` by hand: no
  self-test sees that it is missing there.

## run (`run_pipeline.py`)
- `api.run` blocks and makes the calling thread the GPU thread: never beside a GUI BackendWorker in one process.
- It runs a private copy. `parameters=` and `backend=` reach model.json; live output off and `snapshots=False` do not.
- Status 'failed' raises RunError by default (`raise_on_failure` None; True: 'partial' too), with out_dir after
  summary.json and log.txt are written, the Results closed: the exception must hold no session. A caller that reads the
  report or the status of a failed run passes `raise_on_failure=False`: with out_dir only argument errors, an
  unreadable model file and KeyboardInterrupt then escape. Without out_dir an invalid model or a failed build re-raises
  its own exception too; a failed study returns its Results either way, 'failed' before any value is read. 'timeout'
  returns partial results: max_wall_time is checked at study checkpoints only.
- The error of a failed run of a loop goes through `study.lost_run_text`: `study.distinct_errors` reads that ending to
  list each error once with the runs it stopped. The progress events print themselves (`__str__` in `study.py`).
- A digest that fails is an {'error'} entry plus a warning, the status stays. A result the study does not solve for has
  no entry in the summary's 'results' (with `FeatureType.result_studies` one in 'results_not_applicable'): readers must
  take a missing key. A GPU OOM there re-raises, never an entry.
- Web pages: `run(html=)` writes while the session is live (only then a 3D page has its volume); its failure is a
  warning, but the CLI `run --html` exits 1. `run`, `show --html` and `export_html()` without `what` share
  `run_page.write_results_page`, the page of the whole run: what it shows of a run is chosen there.
- The page of the run must come out for every run, failed ones too: a part that fails is named on the page and in the
  log (`_tell`), as is everything shown coarser or left out. Options the caller gave raise instead. A picture or curve
  that is of one case of many says which.
- Pages of curves and tables: `curve_pages.curve_page_names` lists what has one, under the names of the figures. A new
  result kind that `figure()` draws as curves joins `CURVE_KINDS`, a new whole-run figure `curve_page_names`; what is
  drawn comes from the function that draws the figure (`viz.result_plots.xy_layout`), never from a second rule.
- `curve_error` is computed while the session is live, since line curves read the field. A failing curve is a NaN record
  with a 'note', never a run failure.

## Results (`results.py`, `pages.py`)
- An error because something is not there ends with `Results._outcome_text()` (why the run did not complete), never with
  a text of its own. `_left_out` holds why a built result is missing: subtract it from any list of results, so that
  live, closed and loaded lists agree.
- Solvers start from zeros or T0, not from NaN: a new live read calls `_check_solved(physics)` first, else it hands out
  the start state as a solution. Gap: a start state that varies in space (contact potentials) passes with the warning
  of a failed study.
- A live Results holds its GPU session until `close()` or the end of `with`: `r = run(...)` in a loop builds beside the
  old one. A close skips its leak check while a Results built later is live.
- What is drawn or compared over the results of a run takes `Results._built_parameters()` (per sweep value
  `analytic.parameters_with`), never `evaluate_parameters(spec)`: that is wrong after a cancelled sweep and for a loaded
  run.
- Every figure of a run comes from `Results._figure_jobs` (figures=True and `show <run dir> --figures`): a new kind goes
  there. Exception: `model.app_outputs` draws the images of an app from the live session.
- Which plane of a 3D field is drawn is chosen in one place, `api.field_pictures` (figures, pages, scene, digest): never
  draw `Results.field` of a 3D run directly, its cut at mid-height may lie in the air beside the field.
