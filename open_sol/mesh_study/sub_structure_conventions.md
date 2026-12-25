# open_sol/mesh_study — conventions & gotchas

Root rules: structure_conventions.md. The CLI mesh-study; its gates and their rules are `analysis.gates`.

- A new part is a module with `run(options: StudyOptions)` plus a `PARTS` entry, and a record in `analysis.gates` when
  it gates something.
- Records are one JSON line per run, failed runs too. `read_records` keeps the last line per label (family, h, swept
  values): a re-run supersedes, it never edits a file.
- `run_variants` refuses repeated labels within a case. It does not see the prototypes part, which appends to
  `accuracy_coax.jsonl` too: its families must not reuse the labels of the tensor runs, or one replaces the other.
- Variants change a model only through `apply_variant`: parameters, the one mesh, `solver_defaults` flags, one solver
  node. Models whose solver settings matter carry their own pcg node (`models/*.json`: double, tolerance 1e-10).
