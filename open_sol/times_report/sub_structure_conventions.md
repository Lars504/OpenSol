# open_sol/times_report — conventions & gotchas

Root rules: structure_conventions.md. A self-test appends a line per run to `selftest_times.jsonl` (`records`); `times`
reads them all and tells where the time went (`tables`, `output`). Contract `times_report_on_top`: only
`api.selftest_runner` (records), `__main__` and the self-test import this package.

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
