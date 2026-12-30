# open_sol/method_compare — conventions & gotchas

Root rules: structure_conventions.md. `compare` on the command line and the 'Compare methods' dialog of the browser GUI
(`web/method_compare_api.py`) run the solver choices of one step of a model against the model as written.

- No hand-kept list of solvers: `catalog` asks the registry and the solver rules of `model.schema`. A new solver type or
  setting appears by itself; only a setting that is a choice of method (not a tolerance) belongs in `catalog`.
- Nothing imports this package except `__main__`, `web` (inside functions) and its self-test (contract
  `method_compare_on_top`).
- `child.py` is run as a file, with the open_sol of `code_folder` (`--checkout`: another version): only the standard
  library at module level, and of open_sol only `api` and what an older version has too (else behind an ImportError).
- Only the first run checks the residuals of the solves; `report.run_record` takes the time of that off.
- Parent and child talk through files only (case.json, result.json, log.txt): a killed child leaves what it had.
- The first case of every size and version is the model as written; every other case is judged against it. Never call a
  case the fastest whose result differs, that did not converge, or that ran while something else computed.
- A choice that was hopeless on one mesh (`runner._HOPELESS`) is not run on finer ones: a new end status
  belongs there or is meant to go on. Every advice names the size it holds for.
- Never compare fields of different meshes; no exponent from fewer than three sizes.
- Every text, number format and table cell comes from `report`; the command line, the page and the dialog lay them out.
- `models/`: small systems no template has, for measurements (parameter `cell`). They are not examples for users.
