# tools_profilers/time_profilers — conventions & gotchas

What each script answers, and what the program answers itself: `tools_profilers/README.md`. How a script works: its
docstring. Root rules: structure_conventions.md.

## Read always
- No new script for what `run --timing`, `compare` or `times` can answer, or could with a small extension.
- No check of open_sol scans this folder (import contracts, structure index, self-tests). The scripts use private
  names of open_sol: after changing one, grep `tools_profilers/` and start the script that uses it.
- open_sol's gmsh disk cache must be off (`OPEN_SOL_MESH_CACHE` = ''), else a profile times a disk read.
  `tools_profilers/__init__.py` does it: a script that runs models imports the package.

## gpu_function_times.py
- The functions are wrapped before the registry exists, since it keeps the function objects that it is given: no import
  of open_sol.api's registry (`get_registry`) before `wrap`.
- Inside a captured step graph nothing can be waited for: the graphs are off at timing 'split', the default.

## cuDSS scripts
- cudss_factor.py, which every stored machine profile hashes, names the path of `cudss_phase_profile.py`: do not move
  the script.

## method_profilers (`profiler_<method>.py`, `_common.py`, `run_all_methods.py`)
- `_common.py` has the example to start from. `argument_parser(...).parse_args` comes first in `main`: it checks the
  backend and sets the GPU budget. open_sol is imported inside functions. `run_all_methods.py` finds the scripts by name
  (`profiler_*.py`), so a shared module gets another name.
- Both methods solve the same problem on the same backend, and the reference is neither of the two timed solutions: a
  closed form, or a much finer solution.
- One `Report` per table, each with its own name, ended by `finish()`: run_all counts a report without it as failed.
- `timed` calls the function several times: a cache or a kept factor of open_sol makes the later calls cheaper. Clear it
  inside the function, or say in a note that the warm cost is meant.
- `REPORT_MARKER` lines and the `finished` key of report.json are read by run_all_methods.
