# tools_profilers/time_profilers — conventions & gotchas

Read the first section always, then those of the files you touch (`grep '^#'`). Usage and what is measured: `README.md`
here; how a script works: its module docstring. Root rules: structure_conventions.md.

## Read always
- No check of open_sol scans this folder (import contracts, structure index, self-tests). Runners, problems and part
  lists mirror the consumers in open_sol by name and signature: after changing such a consumer, a private method or a
  summary key, grep `tools_profilers/` and rerun the profiler that uses it.
- Import open_sol inside functions only in solver_profiler's modules and in `profiler_harness.py`: the parent and
  run_all must start without it. The same holds for `method_profilers/`.
- open_sol's gmsh disk cache must be off (`OPEN_SOL_MESH_CACHE` = ''). `tools_profilers/__init__.py` and
  `profiler_harness.py` do it; an entry point outside both does it too, else its profile times a disk read.

## solver_profiler (`solver_profiler.py`, `solver_catalog.py`, `case_runner.py`, `runners.py`, `problems.py`)
- The solver choices come from the registry (`solver_catalog.solver_candidates`), never from a list by hand. Every
  SolverType that can fill a profiled role needs a `runners.RUNNERS` entry.
- The parent rebuilds a killed case from the partial lines of the child: a new field of a case that the tables need
  goes into the partial line of the assembly too.
- Prepare the inputs of a timed call (scaled refactor copy, dtype casts) before its timer starts, and read every clock
  through `runners._clock`, which synchronises the device.
- `ProblemClass.ignored_settings` is a claim about the consumer in open_sol: recheck it when that code changes.
- `problems.elastic_modes_system` builds its solver on stand-ins of the build context: a new attribute that the pcg
  create or `definition_common.solid_linear_solver` reads is added there.

## Case scripts (`case_profilers/profiler_solver_*.py`)
- One script per solver engine. Shared part lists (`profiler_*_parts.py`, `_common.py`) and helpers of the harness are
  imported, never copied. Scripts import siblings by bare name and run as scripts, not with `-m`.
- Time what a StudyType or FeatureType callback calls, never the callback itself: the registry keeps the function
  object of its registration.
- Time functions of a phase, never kernels of a step: every timed call synchronises the GPU at entry and exit. Compare
  with `--no-sync`.
- Self-test specs put the `exact_cg` node (double, tolerance 1e-12) on every pcg physics; a profile on it times the
  accuracy of the self-test (~70 % of the tensor 3D profile once). Drop it with `without_exact_cg`.
- A twin of a model with another solver gets its own script, not a run in an existing one: the plotted point of a
  command sums the walls of its runs.
- `check_profiles.py` runs all scripts in one process: a `__main__` block only calls the harness `main()`, reads
  sys.argv at call time and leaves no module state that harms the next script.

## Harness (`profiler_harness.py`)
- A target that does not resolve is only listed in the report ("parts that did not resolve"): look there after a
  rename. A new solver module or library adapter adds its phases to `SOLVER_ROLE_PARTS`.
- An option that changes results goes into the folder name (`output_name`) or into `case_input` in `main`, else
  profiles of different settings share a report or a changed one is reused.
- `--compare` / `--solver-type` leave a role as written only when the validation error of its physics names the
  compared node in quotes (`_refused_roles`). A physics that refuses a solver node therefore writes
  "... solver '<node>': ...", else the variant runs and fails in its build.
- Reuse (`--if-changed`): the units come from the code objects of the timed cProfile, not from a tracer, which would
  slow the runs. Not seen: code of the warm-up and of other threads.
- A new quantity per run goes into the `RunPieces` piece, else a resumed profile loses it.
- Solution check: the tag of the self-test (`ORIGIN_ATTRIBUTE`) survives deepcopy, `refined` and edits in place, but
  not a spec rebuilt from `to_dict()`. The check runs on the scaled spec, so a check() reads dx and dt from the
  results, never from the constants of its case.

## run_all and plot (`run_all_profilers.py`, `profile_points_page.html`)
- run_all loads the harness and `open_sol/model/selftest_cache.py` as single files: both stay stdlib only at module
  level.
- `main` is shared: `run_all_examples.py` replaces module globals (`COMMANDS`, `OUT`, `SOLVERS`, ...) before calling it.
  Helpers read them at call time, never bind them at import or as defaults.
- `profile_points.json` is the only record of first / previous / current: `load_points` never drops what it cannot
  read. A new layout or a renamed variant needs a mapping there (`RENAMED_VARIANTS`); a renamed `COMMANDS` entry starts
  a new series.
- A new library back end joins the harness's `LIBRARY_GROUPS`, else it is grouped by array library and precision. A new
  opt-in solver type joins `TYPE_GROUPS` and gets a `_typed` entry in `SOLVERS`, with one `SOLVER_COLORS` slot each.
- Read by name on both sides, silently empty when renamed on one: the fields of runs.json (`wall_seconds`,
  `gpu_peak_bytes`, `host_peak_bytes`, `status`, `groups`, `automatic_groups`) and the data keys of
  `profile_points_page.html`. Also open_sol's role counters `factorizations` / `eigen_factorizations`: without the
  counter a run counts although it never factorised.
- A source that run_all must see lies under `FINGERPRINT_FOLDERS`; a file that a run writes must not, since it would
  start every command again.

## example_profilers (`example_profiler.py`, `run_all_examples.py`)
- Choose the examples of a `GROUPS` entry by self-test wall: one or two of a few seconds, several only when each is
  under ~2 s. Cover engines, studies and mesh kinds before adding seconds.
- Built on case_profilers, never a copy: harness (`OUT_ROOT` set before `main`), part lists, and the PARTS and loaders
  of the case scripts. Pass part lists through `unique_parts`.
- The examples run on `--backend` (default gpu), not on their own `solver_defaults.backend`: a profile can differ from
  the self-test's run.

## method_profilers (`profiler_<method>.py`, `_common.py`, `run_all_methods.py`)
- `_common.py` has the example to start from. `argument_parser(...).parse_args` comes first in `main`: it checks the
  backend and sets the GPU budget. `run_all_methods.py` finds the scripts by name (`profiler_*.py`), so a shared module
  gets another name.
- Both methods solve the same problem on the same backend, and the reference is neither of the two timed solutions: a
  closed form, or a much finer solution.
- One `Report` per table, each with its own name, ended by `finish()`: run_all counts a report without it as failed.
- `timed` calls the function several times: a cache or a kept factor of open_sol makes the later calls cheaper. Clear it
  inside the function, or say in a note that the warm cost is meant.
- `REPORT_MARKER` lines and the `finished` key of report.json are read by run_all_methods, and `run_command` comes from
  `case_profilers/run_all_profilers.py`.
