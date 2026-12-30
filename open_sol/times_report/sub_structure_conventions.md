# open_sol/times_report — conventions & gotchas

Root rules: structure_conventions.md. A self-test appends a line per run to `selftest_times.jsonl` (`records`); `times`
reads them all and tells where the time went (`tables`, `output`). Contract `times_report_on_top`: only
those who record runs (`api`, `app_state`, `method_compare`), `__main__` and the self-test import this package.

- `records.run_record` reads a summary only, so a results folder of any run gives the same record. A new key of
  `core.run_times` passes through by itself; one that repeats what is known already joins `_TAKEN`.
- What fails while a record is made or written is told at the end: it never ends a self-test of hours. A line is
  written when its test ends, never at the end of the call.
- A change of the lines that `tables` cannot read from an old file raises `FORMAT_VERSION`.
- A size is what the recipe of the solver was asked for (`TimeItem.unknowns`) or what the physics counted; without either
  it is the cells, and says so. Never compare the two kinds.
- A phase of clock 'queued' is the time to start work: it is in the sums, never in a comparison per unit or a price.
- A time that is not in a table is told in `overview` (short runs, first imports, checks). Keys and columns of
  times.json are read by agents: add, never rename; describe topic `results` lists them.

## Run history (`history_store`, `history`)
- One SQLite file per checkout (`local_data/run_history`, variable `OPEN_SOL_RUN_HISTORY`): `history_store` writes and
  prunes, `history.query` is the only reader for the command line and the GUI. Another table layout or another meaning of
  a digest raises `FORMAT_VERSION` of the store.
- `problem_digest` and `choice_of` leave out every value that is the default of its field: a new field of `ModelSpec`
  needs nothing here, one that only chooses a solver or words belongs in `_SOLVER_KEYS` / `_DEFAULTS_KEYS`.
- The series is what was asked for (Automatic, or the nodes of the model), not what ran: a later version that picks
  another solver stays comparable, and `differs` says it.
- Other machine, mesh size, timing level, a first run of a program against a later one, or a self-test (fewer
  snapshots, traced model checks) against a plain run: never a verdict; of the last pair the solver steps are compared.
  On Python 3.11 a self-test is told every call of a function: that one goes with its like only. A new thing that makes
  times incomparable belongs in `history_store.conditions_of` and, with its words, in `history._differs`.
- Paths of the user stay in the file: what is written for others goes through `history.shared`.
- Writing the history never ends or fails a run: a warning.
