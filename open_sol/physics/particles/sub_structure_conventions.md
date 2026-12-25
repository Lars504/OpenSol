# open_sol/physics/particles — conventions & gotchas

Read the first two sections always, then those of the files you touch (`grep '^#'`). Root rules:
structure_conventions.md. Frames, the ParticleFields contract, stepping and wall rules: header of `tracer.py`; reads of
the sources: header of `solver.py`; emission law: header of `emission.py`.

## Layout
- `tracer.py`, `residence.py` and `emission.py` are plain host numpy without model or domain.
- The package registers before `potential` and `magnetic`: source type names are literals in `definition.py`, never
  imports.

## Sources (`solver.py`, `definition.py`)
- A new static source type joins the allowed tuples of `definition.py` and `ChargedParticlePhysics._sources`. AC and
  transient types are refused (`DYNAMIC_SOURCE_TYPES`).
- A new 3D B source exposes a hook `flux_sampler()` with a `fingerprint()`. Never a case per type in the tracer, never
  the element means of `lagrange_field`.
- The source keeps its sampler until its next solve or restore, so that the digest of a read stays cheap.
- Every read digests the source fields and traces again on a change (`_ensure`): the result never depends on the order
  of the solvers.
- A warning appended by a later read never reaches the log and the summary: `read_sources` traces after the last solve
  for that.
- Free space ends at the infinite-element layers of the sources and at the PML ring.
- Mirror planes are refused. With model_check 'warning' they are window walls, and currents and counts stay those of
  the modelled half.

## Walls, steps and records (`tracer.py`, `solver.py`)
- A wall is a face between a free element and a non-free one or the mesh boundary, never one between two free elements:
  no thin walls, no counting planes.
- Wall index 0 is the window and everything unclaimed. Face claims (particle_wall) beat element claims
  (particle_obstacle).
- The normal at a hit is that of the surface where `locate` ends the free region. A chord's normal beside a curved
  `locate` reflects a grazing particle into the wall at every step.
- Keep the cap of the adaptive step (TRANSIT_FRACTION of `element_height`) in any new integrator: its error test sees
  neither walls nor elements between the stages, and dwell times and wall hits rest on the cap.
- A new integrator books its moves through `_Run.book` only.
- A release's `current` is shared equally by its particles, with the sign of the charge. Wall currents and
  `space_charge` sum these weights: per metre of depth (planar), whole rings (axisymmetric).

## Space-charge feedback (`emission.py`, coupling/definitions_space_charge.py)
- The fields see the beam only through the coupling `particles_electrostatics_space_charge`. The loop is the stationary
  study's (relaxation, Anderson mixing), never one of this package.
- A field_transfer back into the electric source is a validation error: the read of a source is no coupling, so the
  study would see no cycle.
- With the feedback `space_charge` is the primary field, so the study judges convergence on V and the deposit. Warnings
  of intermediate traces are dropped; `read_sources` reports the last one.
- Without feedback or emitter (`exact_residence` off) a step is booked whole on one element.
- Currents and start momenta of an emitter are a function of V alone, set as new arrays per trace and part of
  `solution_state`: the digest of the source fields must stay the only test for a new trace.
- The charge between the surface and the virtual surface is added analytically; `end_time` starts at the virtual one.
- The emission law corrects the gap voltage for the mesh, since the load spreads an element's charge evenly. Refining at
  a FIXED virtual distance removes the correction; the automatic distance follows the mesh (3 elements), so there its
  share of the gap voltage stays.

## Estimates
- Counted per particle and integrator round. The rounds of an automatic step are a guess (`rounds_guess`); the tracer's
  counter `iterations` tells the real number.
