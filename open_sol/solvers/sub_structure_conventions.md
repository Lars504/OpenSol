# open_sol/solvers — conventions & gotchas

Read the first two sections always, then those of the files you touch (`grep '^#'`). How one runtime works is in its
module header and docstrings; here is only what spans files. Root rules: structure_conventions.md "Solver roles".

## Layout and imports
- `roles.py` imports no package module and `__init__` only `roles`; runtimes import only numpy and sibling solvers
  modules at module level (core, cupy, scipy, nvmath inside functions). model.schema and GUI-thread checks import them.
- `roles.py` therefore spells the mesh kinds out: they must equal the ones in `core.constants`, so change both.
- An edit of `sparse_direct.py`, `cudss_factor.py` or `host_direct.py` outdates every stored machine profile, because
  core.time_profile hashes them. Only runtime code goes there: size, memory, fill and time rules go to
  `direct_estimates`, DiffusionDirectSolver code to `diffusion_direct`, Krylov on a kept factor to `pcg`.
- `cudss_factor.py` is the one cuDSS wrapper.
- Use the shared helpers, never a local copy:
  - cudss_factor: `canonical_csr` / `csr_rows`, `gmres_refine` (GMRES-IR on any array module), `ProbedFactor` (base of
    the cuDSS and host direct factors), `release_factor`, `is_cudss_factor`, and `reusable`, the one test "refactorise
    `previous=` or release it"; host_direct: `is_host_direct_factor`.
  - sparse_direct: `require_backend_operator`, `recycled_gmres`, `cudss_precision`; diffusion_direct:
    `ExactSolveRecord`.
  - pcg: `DeviceCsrProduct` (CSR product a CUDA graph can capture), `kept_factor_krylov` (real CG / GMRES on the factor
    of an earlier matrix).
  - device_matrices: `device_matrix`, with `device_matrix_bytes` / `device_product_bytes` for the estimators.
- `device_matrix` is the way for a real matrix to meet complex cupy vectors (root file, cupyx casts it to complex128). A
  real matrix uploaded as complex128 wastes the same memory for good.
- cupyx `csr_matrix((data, indices, indptr))` takes cupy arrays only; numpy arrays raise a misleading 'data, indices,
  and indptr should be 1-D'.

## Model path (roles.py, definition.py, solve_steps.py, schema.resolved_solvers)
Resolution:
- `schema.resolved_solvers` is the one resolution of a role. Other code composes the same pieces
  (`SolverRole.automatic`, `with_node_precision` / `with_default_precision`, `auto_back_end_values`) and never reads a
  node's raw settings.
- Estimators and validate callbacks read it through the definition_helpers readers (`linear_solver_precision`,
  `resolved_back_end`, ...). `vctx.solvers` is None when it does not resolve.
- Take the grid from `schema.solver_grid(spec, physics_spec)`. 'line' and 'tensor_3d' are tensor meshes too: test
  `roles.TENSOR_GRID_KINDS`, never == TENSOR_MESH.
- grid_defaults win over backend_defaults, so a backend default (gpu pcg 'mixed' of the solids) holds on tensor meshes
  only.
- `solver_defaults.precision` also replaces the precision in a role's Automatic settings. A node of the Automatic type
  without a precision takes the Automatic one.
- The GUI writes the default precision into a node at creation, so a later change of solver_defaults does not reach it;
  a JSON node without one follows the change.
- A study default (a kept sparse_direct factor in 2D transients) resolves without the study when the factor does not
  fit. Hand the `plain_roles` of the one `estimates.estimate_model` call to `resolved_solvers`, `estimate_memory`,
  `validate` and `estimate_time`: without it all but validate silently resolve the study default.
- The reasons and measurements of an Automatic choice belong at the role (model.definition_helpers, solids:
  physics.mechanics.definition), not here.

Adding or changing a role, type or back end:
- A runtime works on the arrays of `SolverRequest.backend` only. An array of the other backend is a TypeError, never a
  silent transfer.
- A back end not every physics can hold goes into `SolverType.opt_in_settings` and the role's `setting_choices`. A role
  of a shared type goes into `opt_in_roles` and the physics role's `opt_in_types`.
- A back end or factorization that needs a package joins the SolverType validate and `definition._direct_choice_reasons`
  (the GUI greys it there). For Automatic the physics checks report it (`definition_fdfd.direct_solver_issues`).
- Apply a size rule at validation and in the runtime alike (`direct_estimates.*_size_issue`;
  `definition_helpers.cg_solver_issues` counts `SolverRole.direct_components` per cell or node). The limits are
  SuperLU's: ask first whether SuperLU will factorise (`definition_helpers.superlu_sized` / `superlu_size_issues` at
  validation, `direct_estimates.runtime_superlu_sized` / `runtime_size_issue` in the solver; both decide an 'auto').
  cuDSS, MUMPS and PARDISO refuse by their own estimate, also where memory_check 'warning' is asked for
  (`core.memory_guard`). On an element mesh not
  built yet it is a warning (model sub file "No refusal on estimated element counts").
- `solver_misfit` cannot see features. A feature that refuses a stepper precision declares `FeatureType.precisions`; a
  refusal that depends on physics settings stays in the physics validate.
- A change of a role's precisions or Automatic type updates its row in the `solver_default_precision` self-test tables.
- Self-tests take nodes from `model.selftest_helpers` (`with_exact_cg`, `with_direct_node`, `skip_without_host_direct`).
  One that counts CG iterations in a 2D transient pins a pcg node, one that needs a SuperLU reference a scipy_splu node.

Records, recipes and steps:
- A runtime injected by the build reports in its role record (`study._solver_records`). One that a script constructor
  made is private and reports in the physics' `work_counters`.
- Every SolverType sets `time_estimate` (the stepper has none: the physics counts steps). Counter, timer and recipe item
  change in the same edit; a timer sits only at an existing sync.
- Name recipe and memory items by the runtime's label constants (`*_ITEM`, `direct_estimates.time_item_labels`), never
  by a literal. `solve_steps` finds them by label, and the solve flow notes a missing one.
- Pass `shift_invert_steps` the caller's `PencilNotation`, so that one solve does not mix two notations.
- `SparseDirectSolver.count_recycled` is the one counter of re-solves on an earlier factor. `gmres_iterations` counts
  every Krylov iteration, CG too; the name stays for stored summaries.

## Run times (`step_times.py`, `timed_direct.py`; core sub file "Run times")
- A runtime with a class attribute `flow_step = None` gets the step key of its box from `model.builder`; its set-up,
  factorise, solve and search methods carry `step_times.timed`. A runtime that wraps another hands the key on.
- The sparse_direct family is timed from outside by `TimedDirectSolver` (those files are hashed): a new factorise entry
  point or solve method of a factor joins the lists there, a new factor class its `_TIMED_CLASSES`.
- Parts of an iteration (the preconditioner of CG) are `step_times.split_part`, and recorded graphs around them are off
  while `step_times.splits()`.
- True residuals (`residual_check`, for `compare`): a runtime with matrix, right-hand side and solution at hand calls
  `note` after its outermost solve, outside the `timed` method; a factorise method gets `remembers_matrix` ABOVE
  `timed`. Never a guess: no matrix, or one changed in place since, is 'not known'.

## Iteration log streams (definition.py; core sub file "Iteration log")
- The create of an iterating runtime sets `iteration_owner = (physics, role)`: the stream key and plot title.
- Not recorded on purpose: the eigenvalue searches, the refinement in sparse_direct / cudss_factor
  / host_direct (hashed files), line_block's few sweeps.

## pcg (`PCGSolver`)
- Pass the `factorize` options after (operator, preconditioner, n_unknowns) only to a PCGSolver: the direct runtimes
  that stand in for it do not take them.
- Call `release_operator()` BEFORE building or uploading the next CSR, else both are held through the setup while the
  estimates book one.
- Call `release_block_graphs()` when replacing an array that a callback reads: a captured graph holds its pointers.
- Inside a captured block, callbacks and fused objects launch plain kernels: no sync, no allocation, no graph of their
  own.
- A workspace change updates `workspace_bytes` / `mixed_extra_bytes`. The physics estimators book them (the SolverType
  estimate is empty); the caller books the partial sums of a fused iteration and its own float32 operator.
- The interval of residual reads follows the BOUND preconditioner (`check_interval`), and cg_iterations round up to it.
  magnetic `kept_preconditioner._bind_callback` relies on this: it binds under 'jacobi', then restores 'multigrid'.
- `last_stalled` means the solve stopped at the round-off floor of the system. A caller with a fallback preconditioner
  must not take it for a weak preconditioner (`ElasticSystem3D._guarded_solve`).
- Stop reference: 'rhs' for steady solves, 'initial_residual' for implicit steps. `last_residual` is relative to it.

## multigrid (`MultigridPreconditioner`; pcg preconditioner 'multigrid')
- Never multiply the full fine operator on the backend: cuSPARSE workspace limits. Use row blocks (`_row_blocks`) and on
  the gpu column chunks (`_column_ranges`).
- Take row blocks with `_rows`, never `matrix[start:stop]`: a CSR slice copies even over the full range.
- PCGSolver builds its own hierarchy only from an assembled scalar CSR at 'single' / 'double'. A matrix-free operator
  brings a V-cycle callback and reports through `preconditioner_counters` and `SolverWork.setup_ops`.
- The summary says 'multigrid' also where Jacobi was bound (small models, no strong links); see the counters
  multigrid_jacobi_binds / _fallbacks and _lagged_*. The memory estimate always books the hierarchy.
- A layout change updates `hierarchy_bytes`, `setup_extra_bytes`, `tentative_bytes`, `kept_host_bytes` and
  `aggregation_host_bytes`. The counters of `_record_size` measure them.
- Never pin setup seconds in a self-test: they depend on the machine.
- Between setups the device holds only P, R, coarse operators, level vectors, coarsest solver and nonzero mask. The
  tentative prolongators stay on the host.
- The cached pattern takes the index arrays of the current operator; keeping a copy of the first would pin its indices.
- R = P^T is stored and coarse operators are full on purpose: the capturable row kernels then gather without atomics.
- Iteration estimates run low: 3D takes 20-35 iterations to 1e-8, not ~12, and 2D grows with the mesh (32 at 4e4 cells,
  98 at 2.6e6). The estimate stays a priori; the gap is the solver's.
- Tried without gain: threshold 0 below the finest level, |a_ij| strength, smoother weight, V(2,2), float64 hierarchy, a
  larger coarsest level. Not tried: W- or K-cycles.

## elastic_multigrid (`ElasticMultigridSolver`; pcg 'multigrid' of a solid on tetrahedra)
- `_DeviceLevel` is a twin of `_HostLevel`: change both.
- Pre- and post-smoothing apply the same Chebyshev polynomial: CG needs a symmetric V-cycle.
- P2 operators pass the P1 inclusion as first prolongation. Aggregating P2 nodes gives denser levels and mixes nodes of
  very different stiffness.
- Vectors are padded to three values per kept node and must be 0 at held components.
- Non-convergence raises, never a warning.
- It stands in for DiffusionDirectSolver: a new method that callers ask of a direct runtime joins `_DIRECT_ONLY`, so
  that it raises here.
- Its memory and op counts are guesses, and the recipe uses the iteration count of a scalar problem.

## line_block (`LineBlockSolver`; roles 'shifted' and opt-in 'linear')
- One runtime serves several consumers: pass `owner=` and bind again only when `solver.owner` is another.
- set_operator, factorize_operators and release invalidate every kept `LineBlockFactor`: test `valid` before solving.
- Operators must be block-tridiagonal in the line order. A periodic or Bloch wrap goes inside the blocks
  (physics/em/fdfd_line_block).
- Book `operator_bytes` plus ONE `shift_bytes`: chunks grow into free memory at run time, and booking them all would
  refuse runs that fit. Kept factors pass `kept=True` in every estimate and sizing.
- The consumer re-solves a rejected shift: solve_shifted flags it, `LineBlockFactorization.solve_host` raises
  `RejectedLineBlockSolve`, and a shift-invert consumer catches that and repeats the eigen solve on host SuperLU.
- Role 'linear' belongs to em_fdfd_ez / _hz only; em_fdfd_bor and em_modes come through 'shifted'. An unsymmetric D A
  sends the adjoint solve to the reference sparse_direct factor.
- The cpu path is for parity, not speed: at least 7x slower per solve than SuperLU.
- The `*_PER_BLOCK` recipe constants are counted from `_factor` / `_sweep` / `_kept_sweep`: a loop change updates them.
  A solve_shifted caller passes `SolverWork.batch_shifts`.
- Not yet: transposed solves of an unsymmetric operator, one rhs per shift, a measured BATCHED_INVERSE_MAX_BLOCK, a
  device matvec for shift-invert, one-launch sweeps of chunks or several rhs.

## sparse_direct (`SparseDirectSolver`, `DiffusionDirectSolver`, cudss_factor, direct_estimates)
Choosing the back end:
- 'auto' -> `host_direct.automatic_library()` (cpu: PARDISO with pydiso, else MUMPS with python-mumps) from
  AUTO_HOST_MIN_UNKNOWNS unknowns, a limit for 2D and one for 3D systems, SuperLU below. One rule decides
  (`automatic_takes_library`: it also knows a slow BLAS); call it through `auto_takes_library` /
  `auto_eigen_takes_library`, never compare with a limit. Never test for 'pardiso' where a rule holds for either
  library. Size and memory rules keep SuperLU's numbers for 'auto' (conservative).
- A system counts as 3D by the values' `AUTO_DIMENSIONS_KEY`, set by `schema.auto_back_end_values` from the grid. Pass
  `expected_back_end` the whole values, not the name. A role whose operator is flat on a 3D grid (cross-sections) says
  `flat_operator`. Without the mark (hand-made runtimes) the 2D rule holds: pass `dimensions=3`.
- Call `hint_unknowns(n)` before branching on `back_end`: an undecided cpu 'auto' answers 'scipy_splu', so the caller
  would take the SuperLU branch. The factorize entry points and check_size hint themselves.
- Eigen 'auto' -> the same library by its own rule, `ArpackShiftInvertSolver.hint_unknowns`: a symmetric shifted
  operator (LDL^T) from the AUTO_EIGEN_MIN_UNKNOWNS of its library and dimensions, a general LU in 3D only (em_modes on
  tensor meshes and EME stay SuperLU: the winner depends on the machine).
- `eigen_factorization(solvers)` answers 'auto' as set; `eigen_factorization(solvers, unknowns, symmetric)` the run's
  choice: memory items, time recipes and method texts of a host factor use the second, size limits the first (SuperLU's
  numbers: a refusal ends there). A time recipe passes `SolverWork.symmetric`.
- pardiso_mixed is never a good 'auto': its refinement makes mechanics solves 6-8x slower than the double factor's.
- The text of a SuperLU size or memory limit names the library that would help: `host_direct.host_library_remedy()`.
- 'auto' -> cuDSS only where the role has `auto_back_ends` (gpu with nvmath). `expected_back_end` / `resolve_back_end`
  without a role give SuperLU.
- A library refusal switches an 'auto' runtime to SuperLU for good (`fall_back`), and the entry point factorises again.
  An explicitly chosen node raises.
- A role lists cudss / cudss_mixed only when all its consumers can hold a CudssFactorization: no transposed LU solve, no
  recycling, no LU inertia. The 'shifted' roles do not.
- Test back ends by the groups CUDSS_BACK_ENDS, SYMMETRIC_OPTION_BACK_ENDS, MIXED_BACK_ENDS, HOST_FACTOR_BACK_ENDS and
  host_direct.HOST_DIRECT_*, never by a spelled-out tuple.
- A type that factorises host matrices refuses cusolver_qr at validation
  (`definition_common.host_matrix_back_end_issues`).

Factorising:
- The runtime keeps no factor. A consumer holds its own and passes the one to replace as `previous=`, so that the plan
  or analysis is reused.
- Entry point per operator:
  - DiffusionSystem CSR: DiffusionDirectSolver;
  - FEM Newton tangent: `factorize_host_operator(symmetric_known=)` / `factorize_device_values`;
  - unsymmetric Newton Jacobian: `factorize_values`;
  - frequency sweep of a pencil: `pencil` + `factorize_pencil`, never a host A(omega) per frequency (root
    "Performance");
  - 2D FDFD wavelengths: `factorize(previous=)`.
- `device_pencil` and `factorize_device_csr` are cuDSS only: ask `pencil`, which gives a HostPencil on MUMPS / PARDISO.
- Never modify indptr / indices in place: patterns are matched by identity. Pass `symmetric_known` only for a canonical
  symmetric CSR.
- Terms not polynomial in omega go through `factorize_pencil(extra=)` at `pencil.slots` mapped once, never as extra
  pencil terms. A lower-stored pencil takes lower entries only.
- With `defer_check` (default True in factorize_pencil / factorize_values, False elsewhere) the first solve is the
  check. Catch CudssAccuracyError / HostDirectAccuracyError there, and factorise again when `fall_back(error, n)` is
  True (`DiffusionDirectSolver.solve` does it itself). `factorize` / `factorize_host` defer on cuDSS only.
- A factor that is never solved (inertia) passes `defer_check=False`.
- No library tells the inertia of a complex factor: a Hermitian pencil to be counted goes through
  `_factorize_shift(counted=True)`, whose one `HermitianFactor` solves and counts.
- SuperLU ignores `row_scale` unless `scale_superlu=True`. Pass it only for operators whose rows have different units
  (saddle points, port borders, coupled structures): the pivot test compares |a_jj| with its column. bead_drag unscaled
  had 105x fill instead of 5.2x.
- SuperLU's estimate is the count of `fem.dissection`, which holds for the order counted. A new SuperLU factor on
  tetrahedra therefore calls `dissection.expect_order(runtime, ...)` before it factorises (n_rows = its rows, border
  included; else it silently orders by minimum degree, 1.5 to 2.5x the count and up to 7x slower) or multiplies its
  estimate by `direct_estimates.MINIMUM_DEGREE_FILL_3D`. Triangles take a counted
  order from `dissection.TRIANGLE_ORDER_ROWS` rows, and one of their own pass only where `dissection.order_pays`.
- DiffusionDirectSolver: call `release_factor()` before another large factorisation, or `detach_factor()` to own the
  factor. Set `positive_definite = False` before factorising a shifted pencil.
- The 'linear' runtime of solid_mechanics_3d on tetrahedra also gets indefinite and complex symmetric operators,
  although its role says 'spd'.

Solving:
- Solve a SuperLU factor through `Factorization.solve_host` / `_lu_solve`, never `_host_lu.solve`: ordering and row
  scale are undone there.
- Raw SuperLU objects go through `_host_superlu` / `superlu_solve`, which hold BLAS at one thread: 3x faster than 16.
- `_host_superlu` returns a `CheckedSuperLU`: the first nonzero solve (or `superlu_inertia`, by a probe) checks the
  accuracy and may replace the factor, so read `perm_c` / `nnz` for bookkeeping before it. A direct `splu` has no check:
  pass `pivot_threshold=0.0` instead when the diagonal must be kept.
- `pivoting` (sparse_direct, arpack_shift_invert) is the pivot threshold of the runtime's SuperLU factors: a new way to
  a SuperLU factor passes on `runtime.pivot_threshold`. A solver that a physics builds itself keeps the default and has
  no warning. `rounding` says when the default is worth one (a high Q, a drive on a resonance); 'fast' never warns.
- Several right-hand sides: `solve_host_block`, never a loop. A rule per vector (probe, deferred check, mixed
  refinement) is kept inside it, column by column.

cuDSS orderings and switches:
- Orderings and parked plans pass between factor objects only inside a study (`cudss_orderings_kept`) or the GUI worker,
  so that a self-test never plans on another case's ordering.
- REFACTORIZATION_PHASE, RAW_SOLVE and REORDERING_ALGORITHM stay off until
  tools_profilers/time_profilers/cudss_phase_profile.py shows a gain.

Memory items of a cuDSS factor (eigen role too), only through the direct_estimates helpers:
- Per plan `operator_copy_bytes` + `solve_buffer_bytes` as run items and `solve_peak_bytes` as a transient. Sweep
  callers book these beside `device_pencil_bytes`.
- A caller that refreshes values adds `index_map_bytes` (run) + `refresh_peak_bytes` (transient). A symmetric_known host
  operator takes `fused_index_map_bytes` + `fused_refresh_peak_bytes` instead.
- The factor is an external item, `factor_device_bytes`, with a counted `FactorFill` wherever the mesh gives one.
- On MUMPS / PARDISO a pencil sweep books the copied terms of its HostPencil as a host item.
- A MUMPS / PARDISO factor is two items, both booked: its values (the counted fill x `host_direct.superlu_bytes_scale`)
  and `solver_host_bytes` (what the library keeps beside them: PARDISO_*_BYTES, MUMPS_BYTES per stored entry and row,
  read off its own counters on patterns of known fill, and our own copies). Pass the back end as `library`.
- An estimator that names a cpu 'auto' passes the unknowns (`linear_host_direct_at`, `host_direct.sized_direct`): the
  run takes a host library from AUTO_HOST_MIN_UNKNOWNS on, and the estimate must book the same library.
- Refit the factor rule from cudss_permanent_bytes / eigen_permanent_bytes and *_lu_entries, never from
  *_factor_device_bytes: those include the copies booked above.

Time recipe:
- Pass the matrix rows (no Yee equivalent), `nnz` (cuDSS raises without it) and the host factor's `factor_scale` /
  `solve_scale` whatever the back end; the recipe decides what applies. Also `device_values`, `ordering_kept`, `plans`.
- SuperLU multiplies its curve by the scale, cuDSS ignores it, PARDISO only adds the extra flops: it is bound by its
  rows, and multiplying read 5-7x long.
- A runtime that factors systems of several sizes hints the largest and passes it as `SolverWork.auto_unknowns`: 'auto'
  decides once, by the hint.

## banded (`BandedSolver`; role 'linear' of 1D models)
- PCGSolver protocol, double precision, host only; its O(n) memory is not estimated.
- Not yet: batches per order (m / l / q), complex operators.

## arpack_shift_invert (`ArpackShiftInvertSolver`; role 'eigen'; cuDSS API: nvmath_guide.md in the repo root)
- Set a tolerance floor (`tolerance_floor=`, grep `ARPACK_TOLERANCE_FLOOR`) only where nothing needs round-off
  eigenvalues: CPML clusters, Rayleigh-polished solves. Every other caller passes 0. A linewidth is wrong by about the
  tolerance x Q, and so is a Q factor.
- `eigs` / `eigs_host` of a general map: pass `sizes=` wherever the unknowns have different units or weights (edge and
  node values, (u, omega u), PDE variables): `mass_sizes(M, K)`, or `field_sizes` without a mass. Else a mode misses its
  own equation by 1e-2 and a linewidth by many times itself, at a passed tolerance.
- Judge a change of the search by |K x - lambda M x| / |lambda M x| of every pair, not by its eigenvalues: include a mode
  next to the shift (theta 1e8 x the others), a free body and a long Bloch wave (lambda 1e-11 of |K| / |M|).
- A search that may continue with more pairs calls `eigs_resumable(wider_basis=)`, else `resume=` its state is invalid.
- `single_basis` (complex64) needs tolerance >= SINGLE_BASIS_MIN_TOLERANCE and a float64 polish on a symmetric pencil:
  its relation holds to fp32 x |theta_max| only, so pairs far from the shift are not certified.
- Never use `single_basis` with the squared Cayley map: there the vectors themselves go wrong, and no polish repairs
  them.
- Estimators read the same rule as the run (`memory_estimates.search_single_basis`,
  `arnoldi_basis_bytes(single_basis=True)`).
- Apply a device B through `device_factor_matvec` / `ShiftPencil.device_mass` and book `device_matrix_bytes`, not a
  complex128 CSR. `symmetric=` storage has a slower product: fine beside a factor solve, not in a product-bound loop.
- 'auto' -> cuDSS only where `eigen_role(auto_factorizations=)` is set: all consumers of that role must cope with a
  CudssFactorization.
- A `fallback_refusal` hook raises where SuperLU would be hopeless (em_fdfd_3d tetrahedra).
- A caller that can move a singular shift passes `singular_fallback=False`, else one zero pivot on an exact eigenvalue
  switches the runtime to SuperLU for good.
- Every factorisation goes through the private SparseDirectSolver, which counts it. A counter the eigen record needs
  joins the `_EIGEN_*_COUNTERS` table, never a second count.
- Many pairs asked for, few kept (a PML cluster): `wanted_pairs.search_answer`, never a loose tolerance for all pairs
  and a selection by those vectors. Its module header says when a pair may be left out: a new way to rank or drop
  pairs is told to it (`value_of`, `share_grams`), never applied to its result only.
- Recipe: a Krylov-Schur caller passes `SolverWork.restarts`, a host search nothing (counted by
  `block_krylov.search_applications`), a caller with counts of its own `applications_per_basis` (a judged search:
  `wanted_pairs.JUDGED_APPLICATIONS_PER_BASIS`, `run_backend='cpu'`); both together raise. Only the polished
  search of em_fdfd_3d passes restarts so far.
- Several vectors per solve (`block_krylov`): a caller of `eigs_host` with a factor of its own passes `block_matvec=`
  (the map on (n, b)) and `factor=`; `eigsh_shifted` / `eigs_shifted` do it themselves. The block is chosen from
  counts and the machine profile, never from a clock: repeated runs give the same digits. Estimators count the vectors
  with `definition_helpers.eigen_search_rows`, not `arnoldi_basis_size`.
- A Krylov search from b vectors sees only b copies of a degenerate eigenvalue: no new call of scipy `eigs` / `eigsh`
  where more than one value or a vector is wanted. With an eigen solver at hand use its searches, without one
  `block_krylov.self_adjoint_pairs` / `general_pairs` (they raise when unfinished). Keep `_probe` in any change of a
  stop: fewer than b copies found prove that there are no more, b or more do not.
- Recipe: a caller that sizes by equivalent unknowns also passes `operator_rows`: the *_mixed size rule reads real rows.

## block_eigen (`BlockEigenSolver`; opt-in 'eigen')
- A new consumer needs:
  - a role from `eigen_role(block_eigen=True)` and an `isinstance` dispatch where it calls the eigen runtime;
  - block callbacks of one launch each, and exactly the pairs it keeps (no EXTRA_EIGENVALUES);
  - validation of what LOBPCG cannot do: interior targets, bands, zero eigenvalues (the residual divides by |lambda|);
  - memory: `block_bytes` plus its own operator copies and preconditioner; time items.
- Complex Hermitian pencils: `lowest(complex_rows=True)`, `block_bytes(complex_rows=True)` and
  `SolverWork.value_bytes=16` (the time recipe) go together. A row is the vector itself: pass and read
  `vectors.T`, never the conjugate transpose. A callback with the wrong conjugate gives the right eigenvalues (K and
  K^* share them) and wrong vectors, so a test needs a residual with an independent K.
- `start_rows` (sweeps): keep at least the guard rows random. A mode that the start rows are orthogonal to is found by
  the random rows alone, so the stop also waits for the best of them (`WATCHED_RESIDUAL`).
- Not yet: hard locking, a fused residual + norm kernel, dropping unconverged pairs (returned with a
  warning), FEM pencils, Maxwell, a price for a private multigrid build.

## reduced_basis (`ResidualReducedBasis`; frequency_domain sweep_method 'reduced')
- Not a solver role: a physics holds it for one sweep, calls `try_reduced` before every factorisation and `add` after an
  exact solve; with several columns per point `try_reduced_block` / `add_block`.
- It needs only operator and rhs per point. `fem.reduced_harmonic` needs an affine split in omega.
- A reduced solve leaves no factor. Code that reads the driven factor afterwards (the FDFD adjoint) factorises on
  demand.
- Keep the sweep order: mode ports track modes by overlap with the previous solve.
- `PhysicsType.wavelength_sweep_grids` says where it runs.

## bloch_basis (`solve_bands`; bands at many Bloch vectors from few full solves)
- Not a solver role: a caller hands over its operator product, its full eigen solver and the phase of every unknown at
  that unknown's own position (Yee components differ).
- The full solver returns several modes more than wanted, nearest the same target: a band known to no neighbouring exact
  solve is missed without a sign. Its tolerance is below that of the sweep.
- Hermitian eigenvalue errors are second order in the residual, those with loss first order: a lossy sweep needs a
  smaller tolerance.

## nedelec_krylov (`NedelecKrylovSolver`; opt-in 'linear' of em_fdfd_3d on tetrahedra)
- The physics owns the hierarchy: fem3d hands over prolongation, gradient space and shift operator per frequency. The
  runtime never sees a mesh.
- A prolongation keeps full column rank: a dependent column makes the coarse factor singular.
- Identity columns keep the border unknowns and the degree-2 dofs of the PML shell exact. With the shell at degree 1,
  GMRES did not converge in 500 iterations.
- Bloch and linear elements are refused: their coarse numbering has no edge structure.
- The returned KrylovSolve stands in for a factor, so callers need no branch. Non-convergence raises, never a partial
  solution.
- Memory comes from `nedelec_krylov.memory_items` inside the em3d estimate. A new item takes a label constant, else
  `solve_steps` sorts it into the 'prepare' step.
- The recipe's iteration count and coarse share are uncalibrated; compare the summary's iterations.
- One host sync per iteration on the gpu: a new stage keeps that.
- Open: block or Gauss-Seidel smoothers, a Hiptmair-Xu level for low frequency, recycled Krylov spaces.

## host_direct (`HostDirectFactorization`; MUMPS and MKL PARDISO)
- Wrap a loop that alternates PARDISO calls with BLAS work in `quiet_openblas`: a factor covers only its own calls. BLAS
  work outside such a loop needs OPENBLAS_NUM_THREADS=1 (INSTALL.md).
- `quiet_openblas` and `limited_blas_threads` act on the whole process while held: only for vector-sized BLAS work,
  never around PARDISO / MUMPS or dense BLAS-3 work.
- Kept analyses live within a study (`host_analyses_kept`), off in scripts and self-tests, like the cuDSS orderings.
- *_mixed halves the factor memory but costs time in 2D (the float32 factor is only 1.4x faster). Use it for memory or
  for large 3D.
- Works on both backends: a cupyx operator is pulled to the host and solutions return as cupy.
- Repeated runs give identical digits, on any number of threads: MUMPS never chooses its ordering itself (`auto` may
  take the threaded SCOTCH) and solves without its tree threads; MKL_CBWR is set before MKL's first use. Compare several
  processes on 4 threads after a change here.
- A factorisation that fails names non-finite values first (`non_finite_error`): NonFiniteOperatorError is final, no
  back end falls back from it.
- What the user must hear about the library of a run (slow BLAS, missing METIS) goes through `library_notes`.
- Not yet: out-of-core, MUMPS BLR, MPI, user orderings (python-mumps cannot hand over a permutation), a
  HostPencil route for the em FDFD sweeps (host_fdfd and fdfd_2d_fem rebuild A(omega)), PARDISO Hermitian types, a
  thread-count setting.

## explicit_kernels (`StepperConfig`; role 'stepper')
- A create reads `stepper_precision(ctx.solvers(name))`. fp16 storage: core sub file "Half storage"; double in em_fdtd:
  physics/em sub file "Stepper precision".

## Tried and dropped
Do not rebuild one without an answer to its finding. The code of the first three is not kept.
- batched_direct (frequency sweeps in cuDSS batches): 1.1-2.2x slower than cudss_mixed per system.
- time_filter (FDFD resonances from an FDTD run): found 0-3 of 6 resonances on open disks at the cost of the factor. A
  rebuild must refuse gyration_z, which em_fdtd_hz never reads.
- mumps_blr (block low-rank MUMPS + GMRES): compressed 2-10 % of the entries, factor 1.4-2.1x slower, no memory saved. A
  retry needs the memory flags, a looser drop threshold and a much larger 3D case.
- pcg 'mixed2' (float64 CG on a float32 / float64 split operator; commit 60545a7): correct, but same device peak and no
  faster product, while 'mixed' ran 33 % faster. Reduced precision pays only with float32 vectors, and device memory is
  won at the assembly temporaries.
