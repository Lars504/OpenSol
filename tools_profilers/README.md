# Profilers

For developers of open_sol; not part of the package. Times, memory and solver comparisons of models are in the program
itself. The scripts here answer only what it cannot.

## Use the program for

| Question | Command (`python -m open_sol ...`) |
|---|---|
| Where did the time of a run go? | every `run` says it; all of it: `run_times` in summary.json, or the solve flow in the browser |
| Exact times on the graphics card, parts of a step, the preconditioner | `run MODEL.json --timing split` |
| Which functions, with callers, and where the program waits for the card | `run MODEL.json --timing functions` |
| Which solver or back end is fastest, least memory, same result? | `compare MODEL.json --step solver:heat:linear --backends cpu gpu` |
| How do time and memory grow with the size? | `compare MODEL.json --step KEY --refine 1 1.5 2` or `--scan NAME=V1,V2` |
| A whole module | `compare --module heat --step linear`; `run --module heat` |
| Slower or faster than before? | `times --history MODEL.json`, `times --history --module heat`, the Performance page of the browser |
| This version against another checkout | `compare MODEL.json --step KEY --checkout FOLDER` |
| Every self-test and example: most to gain first, scaling, outliers | `selftest`, then `times` |
| Estimates of time and memory against the run | `profile` once per machine, then any run (solve flow) |
| Peak memory of a run on the graphics card, build, study and cuDSS factors | `compare` (per solver choice), Compare runs in the browser (any stored runs) |

Small models to measure on: `open_sol/method_compare/models/`. Every run of a self-test leaves its model.json in its run
folder. Threads: set OMP_NUM_THREADS and MKL_NUM_THREADS before the command.

## Use a script here for

Run from any folder, as `python tools_profilers/<folder>/<script>.py --help`. Results go into `out/` beside the script.

| Question | Script | Needs |
|---|---|---|
| Time of chosen functions on the graphics card inside one phase, also against an older record or checkout | `time_profilers/gpu_function_times.py` | GPU |
| Do the switches of cudss_factor.py that are off (refactorisation phase, raw solve, AMD ordering) pay off? | `time_profilers/cudss_phase_profile.py` | GPU, nvmath |
| Plan, factor and solve time and fill of every cuDSS ordering | `time_profilers/measure_cudss_reordering.py` | GPU, nvmath |
| Which line of code holds the GPU memory at the peak; bytes cuDSS really takes per phase | `memory_profilers/vram_profile.py` | GPU, nvmath |
| GPU memory of all self-tests in two checkouts, part by part | `memory_profilers/gpu_selftests.py` in each, then `compare_vram_reports.py` | GPU |
| Counted fill of a mesh against the one cuDSS finds | `memory_profilers/dissection_vs_cudss.py` | GPU, nvmath |
| A numerical method against another one, error beside seconds | `time_profilers/method_profilers/` | GPU, or `--backend cpu` |

The method profilers compare what is no solver choice of a model: band sweeps (`profiler_bloch_bands`), plane waves
against em_fdfd_3d (`profiler_plane_wave_bands`), gap design (`profiler_gap_design`), interface tensors of the 3D FDTD
(`profiler_interface_tensor`) and the factorisation rules of the RCWA (`profiler_rcwa_factorization`).
`run_all_methods.py --quick` runs them all on small sizes; each table is a report.md and report.json.
