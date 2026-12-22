# open_sol/physics/particles — conventions & gotchas

Sub file of the root `structure_conventions.md` (read that first). Frames, the ParticleFields contract, the Boris /
adaptive rules and wall handling are in the tracer.py header; source reads in the solver.py header; settings and
feature texts in definition.py.

## Layout
- `tracer.py`: the engine on plain host numpy (no model, no domain): `trace_particles` over any ParticleFields
  object. `solver.py`: `MeshParticleFields` (the triangle / tetrahedron provider over `fem.field_samplers`),
  `ChargedParticlePhysics`, the release / wall runtimes. `definition.py`: the `charged_particle_tracing` type.
  `residence.py`: residence times split at element faces, the time laws of a move and of the emitter gap (plain numpy).
  `emission.py`: `SpaceChargeEmitter` (Child-Langmuir over a virtual diode; equations in its header).
  `selftests.py`: uniform fields (planar, axisymmetric, tetrahedra; a gpu variant of the planar run) and walls (curved
  mirror, obstacle and dwell time of adaptive steps).
- The package sorts before `potential` / `magnetic`: source type names are literals in definition.py, never imports.

## Sources
- Static only: electrostatics / electric_currents (E = -grad V of `nodal_field()`, `kind` in
  `solver.ELECTRIC_SOURCE_KINDS`), magnetostatics on triangles (B = curl of `fem_field('A')`, pointwise) and
  magnetostatics_3d on tetrahedra (B pointwise from the source's own hook `flux_sampler()`: a corner table read
  linearly, or the element means where B is constant per element; never `lagrange_field` means, and never a per-type
  case in the tracer: a new 3D B source exposes a `flux_sampler()` with `fingerprint()`). AC / transient types are
  refused by validate (`definition.DYNAMIC_SOURCE_TYPES`): a new static source type joins the allowed tuples and
  `ChargedParticlePhysics._sources`.
- The 3D digest is the sampler's `fingerprint()` (computed once per source solve: the source keeps the sampler until
  its next solve / restore), so reads stay cheap; the 2D digests hash the coefficient vectors per read.
- Every read (step, fields, scalars, results) digests the source fields and re-traces on a change (`_ensure`), so the
  trace never depends on the solve order (physics without couplings may step before their sources). The study's hook
  `read_sources` (`solver_hooks.SourceReadingSolver`) traces after the last solve: a warning appended by a later read
  never reaches the log and summary. step() traces only once every source has
  `n_solves > 0`; results raise before that, fields / scalars stay empty. A source must live on the same domain
  object (same mesh), same geometry (planar / axisymmetric), azimuthal order 0, no moving mesh (checked at the trace).
- The infinite-element layers of the sources (their `infinite_elements` features, read at create) and the PML ring
  are not free space; periodic sides are plain walls (validate warns); mirror planes are refused; with
  model_check 'warning' they are window walls ('specular' = the mirrored partner where the field is even about the
  plane), and currents and counts stay those of the modelled half.

## Walls and records
- Free space is per element (`ChargedParticlePhysics.free`); a wall is any face between a free element and a
  non-free one or the mesh boundary. A face between two free elements is never a wall, so a `particle_wall` whose faces all
  lie between free elements raises at finalize (`_check_walls`: no thin walls, no counting planes). Wall index 0 = window / unclaimed (setting
  `wall_interaction`); face claims (particle_wall) beat element claims (particle_obstacle).
- Wall identification at a crossing uses the straight element's barycentric coordinates (`MeshParticleFields.wall`): the
  normal is that of the surface `locate` ends the free region at, in the crossing point (triangles: the P2 edge with a
  quadratic-geometry source; tetrahedra: the P2 face of a mesh with mid-edge nodes; else straight). Never a chord's
  normal beside a curved locate: a grazing particle would be reflected into the wall again at every step.
- The adaptive step is capped per particle at TRANSIT_FRACTION of `element_height` (its error test sees neither walls
  nor elements between the stages); keep the cap in any new integrator, dwell time and wall hits rest on it.
- Weights: a release's `current` is shared equally by its particles with the sign of the charge; wall currents and the
  `space_charge` field sum these weights (charge flow x dwell time / element volume: planar per metre of depth,
  axisymmetric whole rings, `ring_angle`).

## Space-charge feedback (steady beams)
- The fields see the beam only through the coupling `particles_electrostatics_space_charge`
  (`coupling/definitions_space_charge.py`; self-tests beside it). Its create calls `enable_space_charge_feedback`; the
  loop is the stationary study's (its relaxation / Anderson mixing), never one of this package. A `field_transfer` back
  into the electric source is a validation error: the source read is no coupling, so the study would see no cycle.
- With the feedback `space_charge` is the primary field (`renderer`), so the study judges convergence on V and the
  deposit; the warnings of intermediate traces are dropped, `read_sources` reports the last trace and the beam
  (`_feedback_warnings`: returned current = virtual cathode, current still flying, self magnetic field).
- `exact_residence` (feedback or an emitter): the tracer books every move through `fields.walk`; without it a step is
  booked whole on one element and results stay as they were. A new integrator books through `_Run.book` only.
  `_beam_totals` raises when the deposit is not current x flight time.
- An emitter's currents and start momenta are a function of V alone, set per trace (`_emit`, new arrays each time) and
  part of `solution_state`: the digest of the source fields stays the only re-trace test. The charge between the surface
  and the virtual surface is added to the deposit analytically; `end_time` starts at the virtual surface.
- The emission law reads V with a mesh correction (an element's charge is spread evenly by the load). Refining the mesh at
  a fixed virtual distance removes it; the automatic distance follows the mesh (3 elements), so there it stays constant
  relative to the gap voltage while its effect on the current falls with the distance over the electrode gap.

## Estimates
- Memory and time are counted from the code per particle and per integrator round (definition.py constants); the
  rounds of an automatic step are a guess (`rounds_guess`), counted by the tracer's `iterations` counter. A
  magnetostatics_3d source adds the corner table its `flux_sampler` keeps (memory and one build, whatever its order).
