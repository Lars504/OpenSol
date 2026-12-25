# open_sol/physics/moisture — conventions & gotchas

Root rules: structure_conventions.md. Type `moisture_transport` (triangles planar / axisymmetric, tetrahedra; stationary
and time_dependent): equation, features and limits are in the texts of `definition.py`, the discrete step in the header
of `solver.py`, laws and sources in `laws.py`. Couplings: coupling/definitions_moisture.py.

## Unknown and time step (`solver.py`)
- The unknown is p = C / S(T) [Pa], continuous between materials. Never solve for C or for C / C_sat with a constant
  C_sat: both lose or gain water when S(T) changes.
- `FEMDiffusionSystem` adds M(S1) p0 itself, so `_advance` passes the difference to M(S0) p0 as `extra_load`, held dofs
  included. Refresh stale held values first (`_refresh_constant_terms`), since the difference reads them.
- `_water_masses` belongs to the laws of the last accepted step and to the stored states: replace it, never write into
  it.
- The operator is divided by `_scale` (D S ~ 1e-17 underflows float32): every flux, reaction and Robin coefficient
  converts with it.
- `_assembled_step` is the key of the operator (step length); `_set_laws` clears it when T changes.
- Linear elements with a row-sum lumped mass only: they keep p between its bounds at a humidity jump.

## Elements and boundaries
- Elements that do not absorb are left out of the system (impermeable wall), never given a small D.
- An ambient on bodies takes the outline of their union. It needs no rule for cuts, since it takes facets between two
  elements only.
- `interface_moisture` on bodies leaves out the axis and the mirror planes (`fem.object_surfaces.selected_facets`):
  only another physics can make such cuts.
- Relative humidity always refers to p_sat at a stated temperature.

## Time and temperature
- A part of a step belongs to the climate row that holds its end. Records sample every part, couplings see the end of
  the runner step.
- `temperature` is in every case the one of the start state.
- No standard profile, material constant or default for one is built in; examples and tests mark theirs as made up.

## Not built
- Dual-stage uptake, reaction, hysteresis, stress-assisted diffusion, condensation, vapour in pores or a delaminated gap
  (popcorning): a warning tells when the relative humidity passes 1. `reset_records`: a sweep rebuilds.
- The estimates use the shared FEM diffusion recipes, uncalibrated.
