# open_sol/physics/species — conventions & gotchas

Sub file of the root `structure_conventions.md`. Type `species_transport` (triangles, planar / axisymmetric; stationary
and time_dependent): equations and limits are in the texts of `definition.py`, the space scheme and its signs in the
header of `transport.py`, one step in the comment at the top of `solver.py`, reactions and surface laws in `terms.py`.

## Unknowns and scheme
- Unknown: nodal concentration [mol/m^3], numbered species after species over the nodes of each species' own domain
  (`ids[species, node]`, -1 where it cannot go). Bodies without a species feature are walls, never a small D.
- Every exchange is an edge flux a c_i - b c_j that leaves one box and enters the other, every law acts on the box share
  of its node. Do not add a Galerkin term: the amount would no longer be conserved, nor c stay >= 0.
- Thin layers beside a wall under a flow need boundary layers in the mesh (`MeshSpec.boundary_layers`): on irregular
  triangles the fitted fluxes also spread across the flow and converge slowly (uptake 10 % high at 6 elements per
  layer). A held 0 may not touch a held inlet: the flux between them grows without bound with refinement.
- Potentials are nodal (mesh nodes): only then is the Boltzmann distribution exact. An element-wise field is no
  substitute.
- `balanced_flow` changes the prescribed or coupled velocity, not the displayed one. Its open nodes are the held and
  the outflow nodes, so a surface the flow crosses needs one of the two; `velocity_correction` tells how much changed.
  Without it a uniform concentration would drift.
- Outflow: the flow leaving is what the balance of the box leaves over, never a separately integrated u . n (they would
  differ by the interpolation error). At a held node all exchange counts as inflow of the holding feature.

## Terms
- `NodalTerm.gain` is > 0 into the solution, summed over the box shares; `slope` its exact derivative. A term whose
  slope depends on the solution or on the step sets `nonlinear`; a linear one bumps `matrix_revision` when its constants
  change, else the kept factor goes stale (`_factorize` key: dt, transport revision, term revisions).
- `kind` says where the balance books a gain: BOUNDARY (inflow), PRODUCTION, STORAGE (kept by the term itself,
  `bound_amount`). A new term must pick the right one, or `species_balance` (model/conservation.py) fails.
- `SurfaceBinding` keeps the bound density itself and eliminates it node by node; only `accept` advances it, once per
  accepted step, so `gain` / `slope` may be called at any trial concentration. Sites are per feature: two species on one
  surface do not compete.
- A held or outflow surface takes no other law of the same species (refused in validation per face, at build per edge).
- `ElectrodeFlux` takes its current from a value or from the slot 'electrode_current' (coupling sub file); N = s i /
  (n F), i > 0 from the electrode into the solution. Before the first transfer a coupled one raises.
- A surface feature needs edges with the species on exactly one side: a surface inside its domain is refused.

## Time and steady state
- Time-dependent values are those at the start of the runner step (`follow_time`); it is cut into parts of at most
  `time_step`. Flows are the mean over the last part, records of flows start after it.
- A singular steady state often factorises: `_factorize` solves once for a known answer and raises when that fails.

## Not built
- Poisson-Nernst-Planck (ions acting back on the potential): electrostatics takes a charge density only through a lagged
  coupling, which diverges once the domain is longer than the Debye length and in time needs steps below the charge
  relaxation time; it needs one system for phi and c. Also no electroneutrality, partition coefficient, moving mesh,
  tensor mesh or tetrahedra, no `reset_records` (a sweep rebuilds), no mirror feature: beside a mirror plane of another
  physics the amounts and rates stay those of the drawn half.

## Tests
Analytic: `examples/fluid/species_*.json`, coupled `examples/multiphysics/species_*.json`. `selftests.py`:
uniform concentration in a pipe flow (axisymmetric), balance, Jacobian, stored state and refusals with every term at
once (extend `_channel_features` with a new term).
