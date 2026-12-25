# open_sol/physics/species — conventions & gotchas

Root rules: structure_conventions.md. Type `species_transport` (triangles, planar / axisymmetric; stationary and
time_dependent): equations and limits are in the texts of `definition.py`, the space scheme and its signs in the header
of `transport.py`, one step in the comment at the top of `solver.py`, reactions and surface laws in `terms.py`.

## Scheme (`transport.py`)
- Unknowns are nodal concentrations, numbered species after species over the nodes of each species' own domain
  (`ids[species, node]`, -1 where it cannot go). Bodies without a species feature are walls, never a small D.
- Every exchange is an edge flux that leaves one box and enters the other; every law acts on the box share of its node.
  Never add a Galerkin term: the amount would no longer be conserved, nor c stay >= 0.
- Potentials are nodal: only then is the Boltzmann distribution exact. An element-wise field is no substitute.
- Outflow is what the balance of the box leaves over, never a separately integrated u . n: the two differ by the
  interpolation error.
- `balanced_flow` changes the velocity that is used, not the displayed one; `velocity_correction` tells how much.
  Without it a uniform concentration drifts. A surface that the flow crosses needs a held or an outflow condition.
- Thin layers beside a wall under a flow need `MeshSpec.boundary_layers`: on irregular triangles the fitted fluxes also
  spread across the flow (uptake 10 % high at 6 elements per layer).
- A held 0 may not touch a held inlet: the flux between them grows without bound with refinement.

## Terms (`terms.py`)
- `NodalTerm.gain` is > 0 into the solution, summed over the box shares; `slope` is its exact derivative.
- A term whose slope depends on the solution or the step sets `nonlinear`. A linear one bumps `matrix_revision` when its
  constants change, else the kept factor goes stale.
- `kind` says where the balance books a gain: BOUNDARY (inflow), PRODUCTION, or STORAGE (kept by the term itself,
  `bound_amount`). The wrong one makes `species_balance` (model/conservation.py) fail.
- Only `accept` advances the state of a term, once per accepted step: `gain` and `slope` are called at any trial
  concentration.
- Sites of a `SurfaceBinding` are per feature: two species on one surface do not compete.
- `ElectrodeFlux`: N = s i / (n F), i > 0 from the electrode into the solution.

## Time and steady state (`solver.py`)
- Time-dependent values are those at the start of the runner step, which is cut into parts of at most `time_step`.
  Flows are the mean over the last part.
- A singular steady state often factorises: `_factorize` therefore solves once for a known answer. Keep that check.

## Not built
- Ions acting back on the potential (Poisson-Nernst-Planck): needs one system for phi and c. The lagged coupling to
  electrostatics diverges once the domain is longer than the Debye length, and in time it needs steps below the charge
  relaxation time.
- Electroneutrality, partition coefficient, moving mesh, tensor mesh, tetrahedra.
- `reset_records`: a sweep rebuilds. A mirror feature: beside a mirror plane of another physics the amounts and rates
  stay those of the drawn half.

## Self-tests
- A new term joins `_channel_features` in `selftests.py`: balance, Jacobian, stored state and refusals run there with
  every term at once. Analytic: `examples/fluid/species_*.json`, `examples/multiphysics/species_*.json`.
