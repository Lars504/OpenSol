# open_sol (package root: api, CLI) — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Gotchas of the api package / __main__.py. Current
state, no changelog.

- `api/__init__.py` is a facade: it re-exports the public names (`__all__`, EXAMPLES_DIR, SELFTEST_REPORT_FILES) of
  common (shared helpers, template / load / save, scene_figure), check_report, run_pipeline, results, pages
  (ResultsPages: export_html and its page builders, a base class of Results), layout_cells (layout_cell_model,
  simulate_cell, layout_lines_model), photonic_circuits (load / save / check / run of a photonic circuit file, its
  catalogue; imports only io.results_io and photonic_circuit), surrogates (save / load of a surrogate,
  optimize_parameters: runs through `run` as parameter studies of method 'list') and selftest_runner. No submodule
  shares a name with a facade function (`api.run` / `api.check` / `api.selftest` stay the functions). Dependencies run
  one way: common <- check_report; common <- pages <- results <- run_pipeline <- selftest_runner / layout_cells /
  surrogates. A name used outside the package is public in its submodule (`common.apply_parameters` / `cells_text`,
  `selftest_runner.variant_specs` / `case_record` / `set_outcome` / `set_error` / `CHECK_KEYS`), imported from there,
  never added to the facade. Code patching an internal (vram_profile: `_selftest_run`, `_registered_case`) patches the
  submodule whose globals look it up; patching the facade attribute changes nothing.
- `api.run` blocks and makes the calling thread the GPU thread: never mix it with a GUI BackendWorker in one process.
  It runs a private copy (live output off; `parameters=` / `backend=` set on it, so model.json records them;
  `snapshots=False` writes `StudyType.final_state_settings` into the copy only). Selftest examples pass
  `snapshots=False` unless an analytic curve names a snapshot; `_selftest_run` fills only the final-state settings a
  case leaves unset. With out_dir only argument errors (an unreadable model file's OSError included) and
  KeyboardInterrupt escape (every other failure is status 'failed' with summary.json + log.txt); without, a failed
  build re-raises its exception (model errors: ModelError with `.issues`), a failed run raises RunError, and
  'timeout' (max_wall_time, checked at study checkpoints only) returns partial results. A summary digest (field,
  result, sweep / sector result) that fails is an {'error'} entry plus one warning line, the status unchanged; a
  result the study does not solve for (`ResultNotSolved`) has no entry (one info line), so readers of summary
  'results' take a missing key; a GPU OOM there re-raises (a post-run failure), never an error entry.
- Every error a `Results` reader raises because something is not there ends with `Results._outcome_text()` (why the run
  did not complete; '' when it did), never a text of its own. `_left_out` holds why a built result is missing:
  `result_names()` is the built results without it, so live, closed and loaded lists agree. Solvers start from zeros
  (or T0), not NaN: a live read calls `_check_solved(physics)` first, which refuses a physics the ended run never
  solved (`runner.tick` 0, not in `runner.solved`, primary field one single number); a starting state that varies in
  space (contact potentials) passes with the RuntimeWarning of a failed study.
- A live Results holds its session (GPU memory) until `close()` / `with`. `r = run(...)` in a loop builds next to the
  old session: `run` warns (log + RuntimeWarning) while earlier Results are live, and a close skips its leak check
  while a later-built Results is live.
- Whatever is drawn or compared over a run's results (curves, figures, scene figures, summary `curve_error`) takes the
  parameters the results came from, `Results._built_parameters()` (summary 'parameters'; per sweep value
  `analytic.parameters_with`), never `evaluate_parameters(spec)`: that is wrong after a cancelled sweep and for a
  loaded run. `curve_error` is computed in `_run_summary` while the session is live (line curves read the field);
  a failing curve is a NaN record with a 'note', never a run failure.
- Every figure of a run comes from ONE `Results._figure_jobs` (run figures=True and CLI `show <run dir> --figures`):
  a new figure kind goes there. App images are the exception: `model.app_outputs` draws them from the live session
  (shared with the GUI app form, which has no Results); `api.run_app` collects them before closing its Results.
- A new argument in `api/` / `__main__.py` is added to `model/describe.py` by hand (`api_reference_current` only
  compares the .md with describe's text), then `describe --update-reference`.
