# tools_profilers/memory_profilers — conventions & gotchas

Read the section of the script you touch (`grep '^#'`). Usage and output: the docstring of each script. Root rules:
structure_conventions.md.

## vram_profile.py
- It patches private names of open_sol at import: the selftest hooks on `api.selftest_runner` (never on the api facade,
  whose names nobody looks up), `model.study.build_session` / `_run_built`, methods of `CudssFactorization` and nvmath's
  `DirectSolver`. A missing method raises at import, a renamed attribute only inside the run: run it once after a
  refactor of study, api or cudss_factor.
- Pool bytes are the used bytes of the hook, open_sol's run part is based on reserved bytes: they differ by the
  fragmentation of the pool.
- Device bytes outside the pool come from memGetInfo, which is device-wide and moves in 2 MiB steps on Windows. Trust
  only a delta around a call without cupy pool traffic (nvmath's DirectSolver calls), never one around open_sol code
  that allocates or frees pool blocks.
- Tried and dropped: a background poller of memGetInfo made runs 6-30x slower and showed nothing more.

## gpu_selftests.py
- Not ported to the api package: `import_api` still expects one file open_sol/api.py, and the script reads and patches
  private names on the facade that now live in `api.selftest_runner` and others. It raises at the start.
- One script runs both sides of a comparison: it imports open_sol from the checkout it is given. The base checkout is a
  second worktree run from its own folder, since the editable install points at the main clone.
- It leaves out the cpu runs of mixed cases, so their checks may fail: only the vram records matter.
- The light selection `out/gpu_light_selection.json` is one file for both checkouts, so that both run the same names.
  New heavy GPU cases are not in it until `--pick-from` rebuilds it from a `--heavy` run.

## compare_vram_reports.py
- No import of open_sol at module level: gpu_selftests imports it after loading the open_sol of the other checkout.
- Runs are matched by name: a case whose spec changed between the checkouts compares different models.
- A reused record (selftest cache) carries the vram of the run that stored it. Edits of `selftest_cache.UNTRACKED_PATHS`
  files need `--reset`.
- A run counts in every solver and physics label it has, so the group sums overlap.
- 'external' is the plan estimate of cuDSS: for the measured device bytes run vram_profile.py in both checkouts.

## dissection_vs_cudss.py
- The values are graph Laplacian + I, so the fill depends on the pattern only. Read a ratio on the site graphs first
  (cheap); `--dofs` needs the float32 factor of the run's pattern on the GPU.
