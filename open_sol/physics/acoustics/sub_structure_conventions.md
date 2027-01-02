# open_sol/physics/acoustics: conventions & gotchas

Read the first section always, then those of the files you touch (`grep '^#'`). Equations, sign conventions and discrete
forms are in the comment block at the top of each module (elastic_waves: also the comments in `kernels.py`); here is
only what spans files. Time convention exp(+j omega t) everywhere.

## Read always
- pressure_acoustics, pressure_acoustics_transient, thermoviscous_acoustics, the two boundary-element types and the two
  ray types are separate physics types. The transient solver must not offer the frequency-response hooks, so it shares
  module functions and the material Params with pressure_acoustics, never `AcousticHarmonicBase`.
- 2D and 3D of pressure_acoustics share `AcousticHarmonicBase`; the 3D transient class subclasses the 2D one. A 3D class
  replaces only the mesh hooks: shared code that touches edges, `lagrange_values` or `mesh.pml_faces` directly breaks 3D
  without an error.
- The boundary-element and the ray solvers of 2D and 3D are separate classes: a fix in one goes into the other by hand.
- Acoustics imports mechanics, never the reverse. The solid has only the class attributes `harmonic_coupling` and
  `transient_coupling` and the public `harmonic_parts()` and `show_dynamic_state()`.
- What is built on an assembled system or holds a factor is dropped before the rebuild: `_release_system`
  (pressure_acoustics), `_release_factor` (thermoviscous), `_release_factors` (transient). A new cache joins there; left
  to the garbage collector it kept a whole old system alive.
- The CUDA, numba and numpy forms of a kernel change together: `kernels.py`, `bem3d.pair_sums_kernel`,
  `ray_trace3d.traverse_kernel` (there also the order of the candidates).
- Diffuse ray reflections draw other random numbers on cpu and gpu: compare the two backends with specular walls only.

## elastic_waves: stepping (`solver.py`, `kernels.py`, `sources.py`)
- `advance` and `_advance_block` build the same launch list in the same order. A new launch goes into both; one with a
  scalar that changes per step (eager, as the heating) stays out of the cache and also ends the run in `_quiet_steps`.
- The step graphs hold the pointers of cached launches (`_launch_arguments`, probe recorder, `table_launches`). Every
  array in them is rewritten in place, never reassigned, also by material rebuilds and `restore_solution`.
- The value table of a source holds the values of its eager `inject_*`: change both together.
- Three pairs are adjoint and keep the energy: the corner and cell means of c16 / c26, the axisymmetric velocity and
  stress updates, the piezoelectric stress and bound charge. Change one side only with the other.
- These are written twice and change in the same edit: coefficient precedence in the kernel and
  `definition._material_moduli`; `kernels.stability_stiffness` and `definition.stability_stiffness` /
  `piezo_stiffening`; the axisymmetric time-step factor and `definition._cell_weights`.
- The run-time estimate prices the velocity, stress and c16 / c26 kernels as numba. A per-step kernel without a numba
  twin is several times slower than its price on the cpu.
- Coefficient storage: `va_x` / `va_y` exist only while a cell has damping, and c22 is the c11 array while no cell sets
  c11 or c22. New code that reads va or c22 checks both cases (`va_x is None`, `c22 is c11`). A new cached launch that
  holds c22 is dropped with `_launch_cache` and `_pulse_tables` when the layout changes. The memory estimate mirrors
  this (`material_sets`).
- A CPML row takes the damping of the low or high layer by its index, never by its position: an axisymmetric layer may
  reach past the middle.

## elastic_waves: Parked material arrays (`definition._parked_material_arrays`, `solver.PARKABLE_ARRAYS`)
- In a model run on the gpu the coefficient inputs move to the host after the first coefficient build (core sub file,
  `MaterialGrid.park`). c16 / c26 never do: the stress kernel reads them every step.
- A new device reader of a material array calls `require_device_materials` (or reads `device_array`), and
  `_parked_material_arrays` keeps the array resident in its case.
- A coupling into the physics stops the parking, unless its type is in `definition._SLOT_COUPLINGS_IN`. Add a type there
  only when it writes source slots alone, with the arrays its slot readers take on the device.
- The fields are allocated only after the first `_update_time_step`, so that the build peak never holds the parked
  arrays, the fields and the temporaries together. The memory estimate counts on it.
- With parked arrays a coefficient rebuild runs on the host (seconds on large grids): never per step.
- Arrays that a coupling reads at every transfer stay on the device: uploading them each time would save only a few per
  cent of a peak that the optical factor sets.

## elastic_waves: mirror planes and couplings (`definition.py`, `renderer.py`, `couplings.py`)
- Every mirror plane is even. An odd one (v_t = 0, s_nn = 0) would need samples on the low face.
- bc 'symmetric' is the 'rigid' wall plus the mark as a model mirror plane. `_solver_faces` gives the solver 'rigid', so
  solver code and couplings never see 'symmetric'. Only run p_wave_mirror of elastic_wave_speeds tests it.
- Normal stresses, pressure and strains have parity 'scalar', not 'even', so that parity sectors can combine them.
- elastic_waves has no `domain_requirements`: its absorbing layers lie inside the window and never conflict with the
  boundaries of an EM physics.
- Its time step exists only after the build. Validation reads `definition.estimated_time_step`, and `check.json` leaves
  the value out.
- acoustics_em_acousto_optic takes the `every` k of the optical physics: it transfers on ticks k-1, 2k-1, ..., so the
  optics is solved on the strain of its own tick.
- em_acoustics_photoacoustic transfers only after an optical solve. The acoustic step of tick 0 runs before the first
  one, so there is no heating in the first step.
- The piezoelectric field slots act at the transfer. A stress probe of that tick was read before it and lacks this
  change; velocities do not.

## pressure_acoustics (`solver_harmonic_fem.py`, `solver_harmonic_fem3d.py`, `definition_harmonic.py`)
- sound_soft / antisymmetry hold p = 0 on the whole face with its PML sides (`face_entities`). Pressure and impedance
  act on the window part only (`_window_face_entities`), since their values are not stretched in the PML.
- `_create` calls `set_mirror_faces` before the features apply. Object entities on a mirror plane are dropped, so a
  sheet source drawn on one is not modelled. The mesh counts window-edge pieces of a cut object as its outline.
- Surface results are those of the unfolded surface (`_mirror_factors`), point sources are not rescaled: the unfolded
  model holds the source and its images. Only pressure_acoustics_duct_mirror tests the factors.
- `self.full` numbers the dofs of every element, obstacles included. An object outline at the window edge has pieces
  that border no fluid but share an end node with it, so every boundary term and surface integral takes the entities
  of `touches_fluid` only (transient too). Exception: the background's flux on the window faces keeps the entities
  behind obstacles, where it cancels the boundary term of the void's volume operators. The mechanics and
  diffusion maps hold their own elements and need no filter.
- The device publish (`_centroid_state_kernel`) and the host route (`_centroid_values`) must give the same state.
- Every array kept on the device between two frequencies stands beside the next factor: `_device_publish` uploads p_b
  per publish and frees it. The largest transient is the 26 complex vectors of a cudss_mixed solve.
- K and M are complex only with a PML, C exists only with an impedance. A pencil without both gives a real factor on
  cuDSS, MUMPS and PARDISO, on host SuperLU it is complex always (`_pencil_terms`).

## Sound ports and periodic faces (`joined_solve.py`, `sound_ports.py`, `definition_ports.py`)
- Waves carry exp(-j k_t . r_t) and peak 1. The test functions carry the conjugate phase: P^H A P, never P^T A P.
- Ports are a border of one unknown per wave, never a dense block on the face: the order puts it last. With real phases
  the waves are turned into real ones (`real_waves`), otherwise the matrix is no longer symmetric.
- The number of waves follows the highest frequency of the sweep (`omega_max`), and `JoinedPencil` keeps entries that
  cancel (a scipy product drops them): the pattern stays, so orders and analyses are reused. Keep both.
- The fluid's `CellTerms` owns the Bloch wave vector. The coupled solid takes it from there and its own `bloch_k` is not
  read; nothing calls `set_bloch_k` in a coupled solve.
- Integrals of a wave over the port face are exact (`wave_degree`), never on the few points of an element load. With
  exact ones any number of decaying orders is right on any face mesh, so there is no limit for them.
- What a port has to say of all frequencies is one line in `port_result`, never a warning per record.
- A held value on a periodic side must carry the phase of the tie (`check_held`); only 0 always does.
- The feature rules stand twice, as build refusals and in `port_and_cell_issues`: change both.
- Joined frequencies take the host route (`factorize_host`): no device pencil. `_joined_memory` and `_time_estimate`
  mirror it.
- A new term of the fluid or the solid must reach `JoinedPencil` as a fixed matrix times a function of omega (times a
  phase). One that is not raises in `JoinedSweep.check_split`, in adaptive sweeps only.
- The adaptive sweep is one model for both physics: `plan_sweep` trains it at the first call, the second physics gets
  its info with `shared_with`. Results come from the ordinary solution path, so a new record needs nothing here.
- While it trains, the port orders are frozen at the top frequency (`CellTerms.frozen`): derivatives sample above it.

## Thermoviscous losses of pressure_acoustics (`thermoviscous.py`)
- A loss is a fixed matrix X_k times a complex c_k(omega), added per frequency by `frequency_terms`, never assembled
  into K / M: so the pencil stays real and its plan is reused.
- The members of a loss are active fluid entities only. Others would leave the pattern of K and take the slower host
  factorisation without a word: refuse them.
- `LossOperators` is rebuilt after `assemble`, because it reads `global_ids`.
- Coefficients depend on rho nonlinearly, so members are grouped per distinct (rho, c): n fluids in a region cost n
  terms.
- A new loss feature joins `_loss_term_count` (memory, run time and solve method read it) and the refusal of reduced
  sweeps, because its coefficients are not polynomial in omega.
- To get the gas damping of a vibrating plate: vibrating_boundary and thermoviscous_boundary_layer on the same outline;
  the resistance is the real part of the surface_pressure weighted by the mode shape, top minus bottom.

## pressure_acoustics_transient (`solver_transient_fem.py`, `solver_transient_fem3d.py`)
- The energy balance is exact only because held dofs follow the Newmark kinematics from the exact derivatives of the
  signal, and their reaction work is counted. Exact signal values for v and a would break it.
- v is the time integral of the pressure gradient: the fluid is at rest at t = 0.
- A material change during a run keeps the state but ends the energy balance; `reset_records` returns to t = 0.
- The explicit scheme takes linear elements only: row sums of the P2 mass are not positive at the vertices.
- The explicit time step in the estimate is a guess from the element shape (`_EXPLICIT_CFL_SHAPE`, uncalibrated).

## structure_coupling (`structure_coupling*.py`, `definition_coupling.py`)
- It is a feature of the acoustics, not a coupling type: both physics share one monolithic matrix, no arrays per tick.
- frequency_response: the acoustics binds the solid in its `reset_frequency_response`, which runs before any solve.
  Whichever physics is called first solves, and each side takes its part once (`_take`). So a repeated frequency solves
  again, and a solid outside the solved physics does not stop the fluid.
- The binding outlives the study: a later frequency_response of the solid alone is still coupled, its eigenfrequency
  study is not.
- In a coupled frequency the solid keeps its result in `_unpublished_solution`: its own `HarmonicSystem` never saw it.
- time_dependent: bound at `finalize`. The physics that steps first advances both (`advance_to`), the other one only
  publishes.
- What the coupled step cannot carry of a dynamic solid is listed twice: `DynamicSolid._check_transient_coupling` raises
  and `definition_dynamics.transient_coupling_refusals` reports. Keep them in step.
- `TransientStructureCoupling` and the tetrahedron mixin build on `StructureCoupling`: do not reuse an attribute name of
  the base for a method (`_newmark_factor` has its name because `_factor` is taken). `TetrahedronInterface` comes first
  in the bases, or the 2D interface is used.
- `n_interface_edges` counts faces on tetrahedra.
- The run-time estimate still books the solid's own factors, which a coupled run does not make.
- `restore_solution` of the transient fluid leaves the coupled state as it is: enough for showing a snapshot (its only
  use), not for continuing a run from one.

## Boundary elements (`bem2d.py`, `bem3d.py`, `solver_bem*.py`, `definition_bem*.py`)
- 3D reuses `bem2d.KINDS`, `boundary_coefficients` and the field infos of `solver_bem`: a new body kind or field goes
  into the 2D files first. `surface3d.py` only re-exports `fem/surface_triangles.py`, which electrostatics shares.
- The mesh gives the outlines and the display only. Its window is no boundary, and points outside the mesh are fluid.
- 3D assembles one matrix in chunks and factorises it in place as its transpose, so the peak is about one matrix (16 n^2
  bytes) instead of two or three. Whether cupyx keeps to `overwrite_a` was not measured.
- Arrays handed to `pair_sums_kernel` are C-contiguous: numpy `nonzero` returns strided views.
- The phase of the far field refers to the result's `reference_point`; magnitudes do not depend on it.
- The self term takes the panel as small against the wavelength: watch `min_panels_per_wavelength` (6 or more).
- In 3D the volume mesh is curved and checked although only its surface counts. gmsh can leave a flat tetrahedron with
  all nodes on a sphere, which folds and raises: change the element sizes, a finer mesh is not always better.
- The run-time estimate of 2D counts unfused array operations (`_KERNEL_ARRAYS`): a change of `_kernels` changes it.

## Rays (`ray_trace.py`, `ray_trace3d.py`, `solver_rays*.py`, `definition_rays*.py`)
- A repeated step traces the same rays again; results do not add up over calls.
- `leaked_rays` counts gaps between walls. A ray stuck in the 3D grid raises: a bug of the traversal, not physics.
- 2D cost is rays x segments, without a grid. Straight touching edges merge, so a fine mesh costs nothing, but curved
  outlines and many obstacles do.
- Run-time items are priced per bounce of all rays, in two counts (`bounce_counts`): rounds of the loop (its last ray)
  and work (the mean ray). Priced per ray, each one would pay a launch.
- Estimates read the window size by `model.geometry.domain_size` / `domain_size_z`: the numbers in the spec may be
  parameter names.
- Accuracy of a 3D receiver: about 100 rays through it give 1 %, 800 give 0.1 %, better than hit counting. In a room of
  6 x 4 x 3 m the arrivals merge beyond about 4 m, so compare early arrivals with image sources.
- Thin walls count twice in the surface area of the 3D decay record.

## thermoviscous_acoustics (`solver_thermoviscous.py`, `fem/thermoviscous.py`)
- Factorise only through `HarmonicSystem` with its `SchurScaleTerm`, never by a bare `splu`, and add blocks by
  `pattern_sum` / `embedded`, never by `+`.
- A pressure port is the traction -p0 n, never a held p: the P1 pressure is the multiplier of the continuity equation.
- With gamma = 1 or kappa = 0 the temperature is dropped: never divide by gamma - 1.

## Solve methods and estimates (`definition*.py`)
- Methods are built inside the memory estimators from the item labels. A new item, source kind or coupling slot joins a
  step. A run-time label that a step names is a module constant or is read from the shared recipe (`_host_item_labels`).
- pressure_acoustics assembles at `finalize`, but its time items stand in the study: the 'assemble' step names them.
- Structure coupling, boundary-element, ray and thermoviscous estimates are bounds or guesses, all uncalibrated.

## Not built
- elastic_waves: torsion (v_phi), stretched r in the CPML of the hoop terms; half_storage with slots, piezo or c16 / c26
  (needs a scale from the coupling; the strain accumulator adds stored units); traction-free outer faces (use vacuum
  cells); CPML alpha / kappa (stability in strongly anisotropic media unchecked); axisymmetric piezo, pyroelectric and
  thermal-strain charge; moving-boundary and yz / xz terms of the acousto-optic effect.
- elastic_waves on triangles: decided against. They would pay only for curved free surfaces, whose modes and response
  solid_mechanics has. If needed: explicit P1 on `fem/elasticity.py` with lumped mass; P2 needs a lumped P2 + bubble.
- pressure_acoustics: eigenfrequency study (also the Bloch bands of a cell), m > 0, thin rigid sheets inside (need
  doubled dofs). Sound ports: fluid with losses or a second fluid on the port face.
- pressure_acoustics_transient: PML or sponge (needs auxiliary fields; rho c impedance is the only absorber), explicit
  P2, symmetry features, thermoviscous losses, amplitudes that vary in space, coupling slots, stepping on the device.
- structure_coupling: piezoelectric or mixed u-p solids, several solids, m > 0, an energy balance,
  periodic faces in 3D (small: `_ties` with the tetrahedron cell and the refusals of the 3D solid); in time also
  the explicit scheme, damping, an initial state of the solid.
- Boundary elements: fast multipole or H-matrix, half space, interior problems, coupling to FEM, axisymmetric (needs
  ring kernels, little gain over 3D), open screens, a far field in 2D.
- Rays: frequency bands, source directivity, edge diffraction, transmission, room parameters (T30, C80), a grid in 2D.
- thermoviscous_acoustics: PML, background wave, tetrahedra, m > 0, reduced sweeps, impedance walls, oblique or curved
  slip walls and ports, a coupling to pressure_acoustics.
- No cpu against gpu test of the piezoelectric kernels and the volume scatter of elastic_waves.
