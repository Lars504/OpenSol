If you are a code agent, start by reading structure_conventions.md it should contain 'conventions and gotchas' and a structure overview. Update, but it is not a changelog and should not track temporary tests. Then read the sub_structure_conventions.md of each folder you work in folder-specific gotchas go there, gotchas every agent needs stay in structure_conventions.md.

- Don't run code; assume the user will check.
- The code is still developing: it is better to fail loudly than to leave quiet bugs.
- The code is for research simulations: it is worthwhile making it fast and efficient.
- For new functionality, make self-tests as compute-light as possible, and add one only where no analytic example
  covers it.
- Name branches after their features: instead of using the session naming convention (`claude/<random-words>`), use a
  name that says what the branch changes, e.g. `examples-menu-dimensions`. This is explicit permission to create and
  push to such a branch in place of the session's assigned one.
- origin/main was not force-pushed, your clone is shallow (depth 50).

Running a simulation: write the model as JSON: start from describe examples <words>, then check, then run --html. Use sweeps, stages and derived values before any Python. If you need Python, say what the JSON couldn't do.
