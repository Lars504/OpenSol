# Method profilers

Each `profiler_<method>.py` sets a new numerical method against the one open_sol uses now, on the same problem: every
table shows the error against a reference (a closed form or a converged solution) beside the seconds. Run from any folder:

```
python tools_profilers/time_profilers/method_profilers/run_all_methods.py --quick          # all, small sizes
python tools_profilers/time_profilers/method_profilers/run_all_methods.py [--only SUBSTRING ...] [--timeout S]
python tools_profilers/time_profilers/method_profilers/profiler_<method>.py [--backend gpu|cpu] [--quick] [--repeat N] [--out FOLDER]
```

- `--backend` is gpu unless given. Without a usable GPU a script stops with an error; it never changes to the cpu.
- Reports: `out/<table>/<date>/report.md` and `report.json` (rows, units, notes, settings, machine record: CPU, GPU,
  package versions, git commit). Rows are saved one by one, so a stopped run keeps those it finished and says so.
- Seconds: the best of the warm repeats (`--repeat`, default 3; a short function gets more). The first call (library
  loading, kernel compilation) is the warm-up and is not counted. The device is synchronised at each clock reading.
- Device memory: the high water of the cupy pool in one call. cuDSS factors lie outside the pool.
- `run_all_methods.py` runs each script in its own process, continues after a failure, lists every report at the end and
  exits with 1 when a script failed. Log: `out/run_all_methods.log`.

A new script: copy the example at the top of `_common.py`. `run_all_methods.py` finds it by its name.
