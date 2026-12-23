# open_sol/physics/migration — conventions & gotchas

Sub file of the root `structure_conventions.md`. Type `electromigration` (triangles planar / axisymmetric, tetrahedra;
stationary and time_dependent): settings, features and limits are in the texts of `definition.py`, the discrete step in
the header of `solver.py`, forces, signs and sources in `laws.py`.

## Signs
- sigma > 0 is tension; atoms go towards tension. j is the conventional current density. Z* > 0: atoms go against j, so
  tension builds at the end j flows to (cathode end). Q* > 0: atoms go from hot to cold, tension at the hot end.
- The drive is a gradient F [Pa/m]; it is a load (`system.gradient_load`), never an advection term: no upwinding.
- Reactions of held nodes are atomic volume leaving the metal; a void volume is minus their sum over time.

## Operator and time step
- The equation is divided by B and by `_scale` (m ~ 1e-28 underflows float32); reactions convert with `_scale`.
- `_advance` copies the nodal stress before `_assemble`, which overwrites held nodes: the start value of a surface that
  has just opened belongs to the balance. `FEMDiffusionSystem.solve` adds storage x `system.values` itself, so the load
  holds the difference to the wanted base.
- Two solves per step with one operator; its key is the stage length (`_assembled_step`), not the step length. The
  estimates count two solves and one assembly.
- Lumped linear elements. The scheme is not monotone: a jump can overshoot a little in single steps.

## Steady state
- A piece of metal (nodes connected through migrating elements) without a held surface has one node held at 0 for the
  solve and is then shifted to keep int sigma / B dV; every solve resets those nodes to 0 first.
- With two held surfaces on one piece the volume per surface is NaN (the steady state does not define it);
  `total_void_volume` stays defined.

## Materials and surfaces
- `migrates` = diffusivity, atomic volume and modulus all > 0; some of them only is an error; other elements are left
  out (a wall), never given a small D. Metals of different atomic volume that touch are an overridable refusal.
- A void_surface keeps the facets with metal on exactly one side. One with a critical stress starts as a Neumann
  condition and turns into a Dirichlet one from the step after the crossing on.
- No material constant or default for one is built in (Cu and Al data scatter widely); tests and examples mark theirs as
  illustrative.

## Not built
- Vacancy concentration with its own relaxation, stress-dependent D, plastic flow, several atom species, a moving void
  surface, feedback of a void on the current, migration strain into a solid (the missing metal of a void would not be in
  it), thermal stress from a temperature change during the run, Black's equation (a derived value can hold it). Moving
  meshes and changing materials are refused; no `reset_records`, so a sweep rebuilds.
- The estimates use the shared FEM diffusion recipes, uncalibrated.

## Self-tests
`selftests.py`: closed line under current (series, steady state in every geometry), relaxation to a void, void at a
critical stress. `coupling/selftests_migration.py`: currents, heat gradient and start stress of a solid.
