# open_sol/physics/moisture — conventions & gotchas

Sub file of the root `structure_conventions.md`. Type `moisture_transport` (triangles planar / axisymmetric, tetrahedra;
stationary and time_dependent): equation, features and limits are in the texts of `definition.py`, the discrete step in
the header of `solver.py`, laws and sources in `laws.py`.

## Unknown and time step
- The unknown is p = C / S(T) [Pa], continuous between materials; C jumps. Never solve for C or for C / C_sat with a
  constant C_sat: both lose water, or gain it, when S(T) changes.
- The storage term is M(S1) p1 - M(S0) p0. `FEMDiffusionSystem` adds M(S1) p0, so `_advance` passes the difference as
  `extra_load`, held dofs included; it refreshes stale held values first (`_refresh_constant_terms`), since the
  difference reads them. `_water_masses` belongs to the laws of the last accepted step: replace it, never write into it.
- The assembled operator is divided by `_scale` (D S ~ 1e-17 underflows float32). Every flux, reaction and Robin
  coefficient converts with it.
- `_assembled_step` is the key of the operator (step length); `_set_laws` clears it when T changes.
- Linear elements with a row-sum lumped mass only: no over- or undershoot of p at a humidity jump.

## Elements and boundaries
- `absorbing` = diffusivity and solubility > 0; other elements are left out of the system (impermeable wall), never
  given a small D. Per-element laws are 0 there, the temperature stays a valid number.
- An ambient on bodies takes the outline of their union: other absorbing material behind it is an error, another drawn
  body an overridable refusal. The surroundings are the domain background.
- `interface_moisture` on bodies leaves out the cuts (`fem.object_surfaces.selected_facets`): the axis and
  mirror planes, which only another physics can make. An ambient needs no cut rule: it takes facets
  between two elements only.
- Relative humidity always refers to p_sat at a stated temperature; `saturation_pressure` raises outside 273.16 to
  647.096 K (validation repeats it through `temperature_problem`).

## Time and temperature
- `step(t, dt)` cuts the runner step at the ends of the climate steps (`ClimateSteps.intervals`); a part belongs to the
  row that holds its end. Records sample every part, couplings see the end of the runner step.
- temperature_source: uniform, steps (of climate_steps) or coupled (slot 'temperature', absolute K per element, constant
  over a runner step). `temperature` is in every case the one of the start state.
- No standard profile, material constant or default for one is built in; examples and tests mark theirs as made up.

## Not built
- Dual-stage uptake, reaction, hysteresis, stress-assisted diffusion, condensation, vapour in pores or a delaminated gap
  (popcorning): a runtime warning tells when the relative humidity passes 1. Moving meshes and changing materials are
  refused; no `reset_records`, so a sweep rebuilds. Couplings: `coupling/definitions_moisture.py`.
- The estimates use the shared FEM diffusion recipes, uncalibrated.

## Self-tests
`selftests.py`: plate uptake (Fourier series, first order in time), layered permeation, sealed heating (water
conserved), climate steps. `coupling/selftests_moisture.py`: free swelling and thermal expansion of every solid type.
