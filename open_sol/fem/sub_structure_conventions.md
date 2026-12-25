# open_sol/fem — conventions & gotchas

FEM on triangles and tetrahedra (section "Tetrahedra"). Which physics run on element meshes and their per-element
state / `field_dofs` / `fem_field` contract: root "Meshes per physics"; the physics side lives in each physics sub
file ("Triangle meshes"). Error indicators: section "Error indicators" (users: grep `def error_indicator`).

## Layout and imports
- Module contents: `structure_index.md`. Import rules: contracts fem_below_model, fem_init_no_core,
  fem_squeeze_film_light (`model/import_contracts.py`). `selftests.py` (FEM_SELFTEST_CASES, registered by
  model.study.register) collects every fem case list: a new one appends there.
- Private helpers (`_name`) are imported across fem modules and by a few physics modules (grep `import .*\b_` under
  fem / physics): changing one touches those users. Shared triangle helpers to reuse, never re-derive:
  `assembly.nodal_average` (nodal recovery), `diffusion.window_face_edges` / `ring_dof_locations` /
  `floating_region_count`, `mesher.window_inset` / `clamp_into_window` (window sides and the ring's edge extension).

- The surface part of drawn objects (outline facets off mirror planes, the axis, periodic sides and absorbing layers):
  `object_surfaces.py`, for any solver with `domain`, `system.face_edges` / `face_faces`, `name` and, where it has them,
  `axisymmetric` and `periodic` (bool per axis). A condition on objects takes its facets there, never from
  `ctx.boundary_edges` / `boundary_faces` alone, unless it acts only between two elements.

## Mesh data
- Field meanings: `TriangleMesh` / `PSLG` field comments (fem/mesh.py). Object membership of elements comes from
  `triangle_meshing.element_masks`, never `region` (objects overlap; region is the LAST object holding the centroid).
- The built-in mesher is deterministic (no jitter, stable sorts): same model, same machine, same `digest`. No
  stored-digest self-test catches a change, so a speed change to the mesher must keep every digest (compare them).

## Mesher (built-in)
- Algorithm: `mesher.py` docstrings (build_pslg, mesh_pslg, _RefineState, _delaunay, smooth). Traps:
  - coincident straight pieces (touching objects, mirror images, window sides) are sampled once (`_sample_pieces`):
    size regions end at an object's edge, so copies one round-off apart see different sizes, and separate samples put
    nearly coincident nodes on one line (Qhull drops them and the mesher raises). New straight chains go through it;
  - a local Delaunay update returns kept rows first and `_RefineState` carries their circumcircles and last round's
    bad / size_bad flags, so a round evaluates only new rows: a new per-triangle quantity is carried the same way or
    computed for all rows;
  - Qhull options, translation or point order flip call times between ~0.05 s and seconds and flip co-circular ties
    (digests); QJ is faster but drops triangles. Tried and dropped: scipy incremental `add_points` (2.4x slower), seed
    lattices / Poisson-disk seeds (slower overall), circumcentre thinning spacing 0.35 R (more nodes) or 0.7 R (no
    faster).
- Periodic sides (`TriangleSizing.periodic_axes`): side nodes match exactly (`periodic_pslg` + paired splits); gmsh
  pins them by `Transfinite Curve = 2` (`write_geo`). A mirror axis pairs through the reflection (only the other axis
  is paired in the half mesh). No periodic size field.
- Boundary layers (`boundary_layers.py`, rules in its header): the layer nodes are fixed PSLG vertices placed before
  refinement; `mesh_pslg(layers=)` keeps refinement out of the zone quads (no centre inside, zone triangles never bad)
  and splits an `exempt` (layered) segment only when it is no Delaunay edge: beside a corner where the rows converge
  (mitred column) the row nodes lie inside the circle of a long side, which then halves towards the corner (below
  h_min: raises). Zone triangles (`LayerSet.zone_triangles`): structural (chain / row / column neighbours) plus, with
  points, a centroid inside a cell (the split cells), so a stretched cell is never re-flagged as a quality failure;
  the quality report and size-ratio checks skip `layer_elements`. A new constraint near a zone goes through
  `_check_zones`. Built-in mesher only (gmsh refuses).

## gmsh (optional)
- An external process (never imported, linked or vendored): rules in the `gmsh_io` / `gmsh3d` headers (pinned output
  options against user option files, exit 0 after an error, MathEval length). Numbers into .geo / .pos only via
  `gmsh_io.geo_number`. 3D size fields and their estimate twins: model sub file "Tetrahedron meshes". Many size
  points (> `gmsh3d.SIZE_VIEW_MIN_POINTS`, the 3D adaptive levels) go in as one inline background view (PostView
  field) sampled from `gmsh3d.point_size_function`, never as one Ball field each (a Min of N fields costs O(N) per
  size query); a new user of size points keeps the Ball ramp semantics both share.

## Elements and geometry
- Local numbering and bases: `elements.py` header and `nedelec_basis` (it applies the edge signs itself: dof maps carry
  none). Geometry order (D6): 1 = affine (the domain is the node polygon), 2 = P2 map on elements with a curved edge
  (`lagrange_dofs` default: P1 -> 1, P0 / P2 -> 2; `nedelec_dofs`: the degree). Isoparametric P2 reproduces linear
  fields exactly on curved elements, quadratic ones only on affine elements (P2 on order 1 is subparametric).
- Rule degrees: `assembly._degree` (2 x order, clamped to the largest Dunavant rule 6: an axisymmetric P2 load is not
  exact), curved elements >= `CURVED_DEGREE`, edges +2 on geometry order 2.

## Dofs and assembly
- Coefficient forms: `assembly` / `assembly3d` headers. A constant tensor goes per element
  (`np.broadcast_to(K, (n_elements, 2, 2))`): a bare (2, 2) array reads as per-element values. `SplitCoefficient` is
  one class (assembly; assembly3d re-exports it): its `degree` (rule of the varying elements) is honoured by the 2D
  `assemble_stiffness` and the 3D `nedelec_blocks_3d` (so every Nedelec assembler built on it), the 3D Lagrange
  assemblers refuse it (one `degree=` per call). Nedelec coefficients may be full symmetric (n_elements, 3, 3) /
  callables' (m, q, 3, 3): checked symmetric (an asymmetric one raises: the folded pair products assume C = C^T);
  `coefficient_at` without `full=` (fem.envelope3d) refuses full tensors and SplitCoefficients.
- Element blocks are batched matmuls (`_tensor_blocks`, elasticity `_material_blocks` / `_basis_product_blocks`):
  coefficient tensors and shared rules broadcast, never materialised per (element, point); basis values alone via
  `elements.lagrange_values`. Element-constant coefficients on straight elements take the affine reference form.
  Mesh-constant integrals are cached read-only per dof map (`assembly._cached`, `DofMap.edge_quadrature`,
  `DofMap3D.face_quadrature`), so repeated terms pay only the coefficient.
- Axisymmetric weights differ by module: fem.assembly (scalar stiffness / mass / loads) integrates x r, fem.elasticity
  x 2 pi r (`RING`, whole rings). Code mixing them (thermoelastic damping: the scalar thermal operators against
  `assemble_strain_source`) scales the scalar ones by RING, else a ratio of the two is off by 2 pi.
- Elastic drives (`elastic_drives.py`: point-stress and edge-traction drives at given quadrature points, the Brillouin
  loads) take B, rows and ring weights from elasticity's own helpers (`_form_operator_at`, the stiffness groups' form;
  `_weights`, `_azimuthal_terms`), so they pair with K / K_m by construction: a change of the elasticity rows, weights
  or element chunks moves both (fem_elastic_drive_* pin transpose, loads and the order-m phi integral). Their
  `DrivePoints` hold the dof map they were built on and refuse another: rebuild them after a re-assembly gives a new
  map (a kept strain operator, `keep_operator`, dies with them). Edge drives take points, weights and normals from
  `indicators.edge_sides` and the basis from `assembly._edge_quadrature` unchecked: both must keep one Gauss rule and
  `edge_geometry` per degree (fem_elastic_drive_constant_stress compares the edge drive with assemble_edge_traction).
  A stress drive on a mixed u-p solid takes `projection=` (`PressureProjection`: the solid's own B, M_p,g and free
  pressure dofs, never a re-assembly on other rules): its mean normal stress goes in as B^T M_p^-1 int N_p s dV, since
  the non-P1 part of tr eps carries no bulk stiffness and a plain point drive excites it (elastic_drives header). Its
  normal rows must stay the rows `mixed_elasticity` sums into tr eps (fem_elastic_drive_pressure_projection).
- Stable patterns: `_to_csr`, `blocks_csr`, `element_blocks_csr`, `assemble_nedelec_parts_3d` and FixedPatternCsr keep
  explicit zeros, so every assembly over one dof map (same free / fixed split) has one CSR pattern whatever the
  coefficients: the precondition of cuDSS plan reuse. Never `eliminate_zeros` such an operator; sum terms per root "Solver contract"
  (`pattern_sum`). `CsrAccumulator` adds its batches with `+` (exact-zero sums drop): not for a pattern refreshed in
  place.
- FixedPatternCsr (`fixed_pattern.py` header and docstrings: numba row sum / slot search / block scatter, cold
  thresholds, kept patterns and free restrictions): kept objects share their index arrays (`kept_pattern`, `with_groups`,
  `free_restriction`, `full()` / `reduced()` results): never sort / eliminate_zeros / sum_duplicates such a CSR in
  place or write into its index arrays (`full(copy_pattern=True)` / `TangentAssembler3D.tangent()` give own copies,
  e.g. for pencils). The reduced CSR is canonical: hand it to
  `DiffusionDirectSolver.factorize_host_operator(symmetric_known=True)`. Element orderings that scatter a chunk over
  the whole matrix make each bincount O(nnz) (root bincount rule). The numba paths are host twins compared by
  fem_fixed_pattern_row_sum_numba / fem_elastic_assembly_numba; in a cold process the first numba user pays the import
  + cache load (~1 s: on a 3D P2 profile it sat inside the pattern build).
- Nedelec volume matrices (assembly3d header): repeated assemblies (em_fdfd_3d per driven frequency, magnetic AC 3D
  per solve) go through `assemble_nedelec_parts_3d` (blocks streamed per chunk into the dof map's kept pattern / slot
  maps), never whole-mesh `nedelec_blocks_3d` stacks into `element_blocks_csr` (degree 2, 64k elements: 13 s and > 2 GB
  per call); a caller that edits blocks does it in its chunk function (magnetic AC small-signal bias). One element list
  per dof map is tracked: its digest covers the part order and the chunk size, so keep both fixed across calls; another
  list assembled between them (a one-off subset) restarts the NEDELEC_REUSE_CALLS count, and each new list keeps a base
  pattern (`fixed_pattern.KEPT_BASE_PATTERNS` per dof map, oldest dropped).
- Block patterns (`FixedPatternCsr(block=3)`, interleaved vector dofs 3 d + component): which 3D terms share the kept
  base per mesh (stiffness, TangentAssembler3D, geometric stiffness, compact scalar mass): elasticity3d header;
  `check=False` rule: `FixedPatternCsr.add_elements`.
- Device tangents (`TangentAssembler3D(device=True)`, class docstring): the Green-Lagrange helpers take xp from their
  first array (`elasticity3d._array_module`): keep new code in them xp-generic. Device sums are atomic scatter_add
  (round-off differs from the host bincount). The memory estimate books the byte-capped device chunk (mechanics
  definition3d calls `device_tangent_chunk_elements` / `tangent_chunk_element_bytes`). The 2D TangentAssembler has
  no device twin. The device assembler keeps only float64 J^-1 / |det J| and S0 element rows per element and expands
  gradients, weights and per-point S0 per chunk (`_device_geometry`): a new per-point input is expanded there and
  counted in `tangent_chunk_element_bytes`, never kept per rule point.
- DevicePatternCsr keeps no block-pattern indices or slots on the device: per group the scalar element dofs and uint16
  column ranks (the scatter kernel recomputes each slot by the `_block_slots` rule: a slot-rule change edits both),
  the scalar pattern and the free take; the Newton loop reads `product` / `reduced_values` only. `full()` /
  `reduced()` upload the host indices per call (checks, pencils): never per Newton iteration. Estimates:
  `device_pattern_bytes` (mechanics `_device_tangent_items`, the chunk sizing).
- Element kernels (`tangent_kernel3d`: CUDA / numba / batched numpy-cupy; `tangent_kernel2d`: numba / numpy, planar
  groups only; module headers): a formula change edits the CUDA source, the numba twin and the batched elasticity
  helpers together (fem3d_tangent_assembler[_gpu], fem3d_tangent_kernel_numba, solid_fem_tangent_kernel_numba compare
  them).
- Bloch (2D twins of mesh3d / dofs3d, Lagrange only; `dofs` header): `bloch_master_map(partners_of)` needs no mesh
  object (mechanics bloch2d pairs tensor-grid Q1 nodes with it): reuse it for a new grid kind.

## Domain, sampling, transfers
- TriangleDomain (`domain.py`): per-element MaterialGrid (D12), `coordinate_grids()` = centroids clamped into the
  window (`clamp_into_window`, as `element_masks`), so `BuildContext.eval_field` works unchanged.
- Session reads: `model/field_access_triangles.TriangleAccess` (`fem_field` contract, rasters, display triangulation,
  quadrature-sampled derived values); node values by `sampling.node_values` (global ids, never located nodes).
- Located points (`TriangleDomain.located` / `quadrature_located`, `LocatedPoints.sampler`): a READ-ONLY points array
  seen before is matched by identity and a sampler is kept per dof map by identity, so callers keep raster / window
  point sets read-only and reuse them (TriangleAccess keeps them per raster shape), and a renderer keeps its DofMap (a
  new map per read rebuilds the sampler). Session code never keeps basis arrays at module level (root "Selftest
  reuse"); `raster_sampler` / `locator` module caches are for scripts and self-tests.
- Ever-new point sets (field-line stages, particle steps: `field_samplers`) locate through
  `TriangleDomain.point_locator(order)` / `TetrahedronDomain.point_locator()`, the same locators without the point-set
  store: `located()` / `locate()` would hash every set and evict the Session's kept rasters. Several fields read at one
  point set share one location: `field_samplers.locate_points` once per geometry order, then each sampler's
  `located(points, element, location)` (its `__call__` locates on its own: for single-field callers).
- PointLocator: locate with the dof map's geometry order. On strongly graded meshes one bucket can hold ~40 % of the
  elements (seconds for ~10^4 points in the refined zone): locate few points there or read values from the dofs.
- Transfers (`transfer.py` header and docstrings): the build uses them through `model.mesh_transfer.TriangleTransfer`
  (float32 in / out; a source array is per element unless apply gets its dofs, never guessed by length). Window-side points are evaluated at `clamp_into_window`.
  Conservative triangle <-> tensor paths sample each element with sub-triangles finer than the narrowest window cell
  under its box (`_cell_subdivisions`, ValueError beyond MAX_SUBDIVISIONS); triangles -> triangles corrects each
  source element to its exact integral (`_exact_total_entries`). Sampled, not clipped: a per-cell noise of
  ~1 / subdivisions remains; exact polygon clipping is the open full fix.
- 3D transfers (`transfer3d.py`: tetrahedra <-> a 3D Cartesian tensor grid, tetrahedra -> tetrahedra; the model uses
  them through `model.mesh_transfer.TetrahedronTransfer`) keep the 2D conventions (FEMTransfer, P0 targets, clamping,
  0 for points no element holds) and are sampled too: n^3 Freudenthal sub-tetrahedra per element
  (`quadrature3d.subdivided_tetrahedron_rule`). Its sub-tetrahedra are not all element edges / n: one diagonal is the
  sum of two, so `SUBTETRAHEDRON_SPAN` 2 keeps them one narrowest cell across (cost ~70 samples per covered cell when
  elements and cells are alike; a window cell may get none: tensor -> tetrahedra gives it whole to the element at its
  centre, tetrahedra -> tensor leaves it 0, totals stay exact). Locators come from the caller (the domains' kept
  `point_locator()`), never one per call in the build. Elements are affine (Lagrange evaluation on curved meshes).
- `material_transfer.material_transfer` (any pair of box grids and element meshes, tensor <-> tensor included) is the
  one that never mixes materials, for fields with jumps at interfaces: rule and error orders in its header. Its targets
  are a list of cells, and cells it cannot serve come back in `missing`: the caller must refuse or name them.
- 2D gmsh size view (`gmsh_io.write_size_view`): a grid of at most _VIEW_CELLS per side, cells quartered where the
  size ramps below the cell width (`_refined_view_cells`, RuntimeError above _VIEW_MAX_CELLS); a refinement smaller
  than a cell and invisible at its corners and centre is still missed.

## Scalar diffusion (`diffusion.py`; 3D: section "Scalar diffusion on tetrahedra")
- Contract (numbering, active elements, condition sequences, anchors, factor reuse, ring extension): the
  FEMDiffusionSystem[Common] docstrings and `floating_region_count`. Only a condition kind / Robin h change, held
  regions, losses and materials re-assemble; Dirichlet / Robin-external values refresh the lift on the next solve and
  Neumann values are read every solve, so a fixed-dt transient factors once. Terms whose inputs repeat (KeptTerms,
  SlotSum, ReducedSplit) are reused, so a radiation or sigma(T) loop re-assembles only what moved, on one pattern.
- Lumped capacity (heat phase change, both dims): `assemble(capacity_over_dt, lumped=element mask, nodal_capacity=)`
  keeps the consistent mass off the lumped elements and adds a FULL-numbering diagonal (explicit zeros: stable
  pattern; `row_sum_masses` = assemble_load of the masked density, order 1 only: P2 row sums are <= 0).
  `solve(extra_load=)` is full numbering too. Extra solves on the kept factor that must leave no trace (difference
  columns: potential terminal_matrix) bracket them with `solve_state` / `restore_solve_state` (a new attribute a
  solve or a constants refresh reassigns or writes joins it). An iterative solve starts at the last solution
  (`_solution`; cells: `unknown`) and keeps its rounding, converged by its own recurrence: after a probe of another
  size (1 V beside 1 nV) put the start back, restoring `values` is not enough. Nonlinear loops use
  `reduced_residual(values)` and `set_free_values` (also extends the ring / shell padding). On a moving mesh
  `row_sum_masses` integrates on the current view (2D: an all-element map on the view, scattered to `full`; 3D:
  `full` already is on the view).
- `gradient_load(vector, density=None)` (2D and 3D): full-numbering int grad phi_i . g (+ int phi_i f) with P0 g / f
  over the elements of the LAST assembly (raises before one); 2D reads the cached element_gradient_integrals (no
  geometry per call). The weak divergence of a per-element flux (the thermoelectric loads); it takes no infinite-element
  stretch, so callers refuse fluxes in the layer.
- `FEMDiffusionSystemCommon.extra_operator` (None by default): a callable (element ids, their dofs, n_dofs, tensor)
  -> host CSR summed into every assembly (2D and 3D); heat_fluid's convection. It must have zero row sums (it anchors
  nothing) and, when nonsymmetric, the owner must clear symmetric_known / positive_definite and use a general LU.
- `FEMDiffusionSystemCommon.set_unsymmetric(flag)` (before the assembly; the Hall conductivity of electric_currents):
  `DiffusionDirectSolver.unsymmetric` makes every factorize path ask for a general LU, whatever symmetric_known /
  positive_definite say, and makes the entry points that vouch for symmetry raise; an iterative solver raises. The
  estimators and the solve method take `unsymmetric=` in the same edit (LU fill, no lower-triangle maps).
  It combines with the lumped capacity (heat_fluid phase change): both are terms of one assembly, so the reduced
  operator, `reduced_residual` and the factor include it.
- Outer faces act on the WINDOW EDGE (`face_edges`), not the mesh's outer face tags (the harmonic systems do the
  opposite). Object outlines = `BuildContext.boundary_edges`; a flux there is a line source feeding both sides (unlike
  tensor perimeter cells inside the object).
- Axisymmetric integrals, reactions and fluxes are per radian: physics multiply held fluxes by 2 pi, point sources are
  whole-ring totals. `face_flux(face)` counts only the dofs its condition won (a shared corner once);
  `inward_flux(edges, condition)` counts every dof of the edges.
- Estimates (`fem_diffusion_estimate[_3d]`, `fem_system_estimate`, `direct_factor_item`, `cudss_diffusion_estimate`:
  docstrings; all uncalibrated): entries per row only from `lagrange_entries_per_dof` (mesh-estimate counts; P2
  triangles ~11.5, measured 11.2 on heat_fem_cpu_gpu), never a constant; time estimates take `fem_time_system` (real
  unknowns x entries per row), never inflated "equivalent cells" (LU costs grow ~n^1.5 / ~n^2). The cuDSS first plan
  peak was measured at ~39 B per entry (heat_fem_cpu_gpu, before the symmetry vouching: re-measure).
- `cudss_diffusion_estimate(symmetric_known=)` follows `DiffusionDirectSolver.symmetric_known` of the system it books
  (True: DiffusionSystem, FEMDiffusionSystemCommon, the 2D ElasticSystem; False, the default: MagneticFEMSystem, so
  `fem_diffusion_estimate(symmetric_known=False)` there): a new owner that vouches sets both in the same edit.
- `_factorize` unbinds a pcg (`release_operator`) before the new run-backend copy, so a re-assembly never holds two
  device operators: the refactorisation transient books no second CSR (multigrid: the setup transients only).
- Solve method of every diffusion physics, tensor (DiffusionSystem) and element meshes alike (`diffusion_solve_method`,
  model sub file "Solve methods"): it places the estimate's items by `diffusion_item_groups` (no label is retyped:
  host arrays -> assembly, the 'linear' tag -> solver set-up, `CUDSS_SOLVE_PHASE` -> solve, other run / phase items
  -> write-back, the DiffusionSystem `REASSEMBLY_PHASE` / `CAPACITY_REFRESH_PHASE` -> assembly; untagged device arrays
  kept from the build belong to no step), so an estimator change keeps its item in the right step only while it keeps
  that convention: a new host temporary ends its label with '(transient)', a new solver array carries
  `solver_item('linear', ...)`, a re-assembly copy sits in `FEM_REFACTOR_PHASE`. The study
  part (what repeats: time steps, fixed point, Newton) is the physics' `repeat`; the linear job's steps come from
  `solvers.solve_steps` (`diffusion_solver_steps`: cuDSS / PARDISO double are Cholesky as DiffusionDirectSolver
  factors them).
- Solve-flow teaching of the diffusion physics (heat, potential, 2D / 3D magnetostatics) is one `DiffusionWords` per
  physics: governing equation and symbols, and the letters `diffusion_teaching` writes the cell balance (finite
  volumes: series face conductance, Robin / Dirichlet half cells, the storage term) or Galerkin matrices (fem_order >
  0) with. `flux_text=''` drops the set-flux term (magnetostatics has none); a repeat's teaching dict rides as the third
  item of the physics' `repeat` tuple (`coupled_repeat_teaching` for coupled rounds). A new boundary condition or
  discretisation changes the equations here. Every enabled feature that adds a term to the matrix must show in the
  equations: a volumetric loss (`add_loss` / `add_diagonal_loss`: heat out_of_plane_convection, the potential
  electrolyte) sets `loss` / `loss_text` / `loss_drive` and its term in the governing equation (both or neither of
  loss and loss_drive, else ValueError).

## Factor entry count (`dissection.py`)
- Method and why: module header (cut at the elements wholly above the plane, never by centroid: a centroid split tears
  swept prism columns, 1.56x cuDSS's entries on sin_square_membrane_modes_3d). The count bounds a good ordering from
  above and fits nothing: a count below cudss_lu_entries / eigen_lu_entries (summary.json) means cuDSS orders worse,
  a lead on its ordering options. The cut axis is the one with the fewest separator nodes (`cut_axis='smallest'`):
  the spread axis alone counted Nedelec 2 at 1.32x cuDSS's lu_nnz on the nanobeam eighth model (smallest 1.13x, nodes
  0.92x either way). "Wholly above" is judged from the element's vertices (`element_lowest`), never from clique
  points inside it: Nedelec sites (edge midpoints, face centroids) split a mesh layer's elements apart and the
  separator zigzagged through the layer (87k-element nanobeam mesh: Nedelec 2 at 1.77x cuDSS, its nodes 0.97x). A
  new clique cover whose points are not the vertices passes `element_lowest`. Compare a change of the cut rule with
  `tools_profilers/memory_profilers/dissection_vs_cudss.py`.
- "Elements" may be any clique cover of an operator's pattern with a point per unknown (physics/em/memory_estimates
  `_bor_factor_entries`: curl points of the tensor BOR operator).
- `MeshDissection` (counted on first use, equal per digest) reaches estimates as `estimate.dissection` through
  `meshing.built_mesh_counts` / `with_built_counts` (None on unbuilt meshes; the GUI's built counts carry it, so its
  first count runs on the GUI thread); consumers: grep `dissection` under physics.

## Error indicators (`indicators.py`)
- eta^2 per element (float64), energy-norm weighted like the tensor A2 hooks (1 / c, 0 where c is 0); hooks: grep
  `def error_indicator`. `edge_sides` / `add_edge_terms` / `lagrange_at` / `nedelec_at` are shared by em (fem_fdfd,
  fem_modes), magnetic, membrane bending_fem and the solids: a change to the side / normal / edge-sign conventions
  touches them. Tetrahedron faces: `indicators3d.face_sides` (same fields as EdgeSides, `add_edge_terms` takes both).
  `split_sides(sides, cut)` turns shared facets into two one-sided ones where the dofs are doubled (interface layers,
  cracks): without it the jump of the two bodies counts.

## Tetrahedra (host numpy, scipy inside functions)
- The 2D modules stay 2D (no dimension switches); dimension-free pieces are imported by the 3D ones (assembly3d
  re-exports the Dirichlet helpers, diffusion3d reuses diffusion's EdgeCondition and Common classes).
- Window extension: `mesh3d.clamp_into_window_3d` (inset_centroids, region tags, shell dofs; 2D twin
  `mesher.clamp_into_window`), never a hand-written clip.
- Faces: `TetrahedronMesh.object_faces` come from `model.tetrahedral_meshing.tetrahedralize` via `element_membership`
  (the builder's mask function at `inset_centroids()`), so tags and masks never disagree; `BuildContext.boundary_faces`
  reads them. `face_tags` are outer-only (the node bounding box: the PML shell's outer side); window planes are
  `window_faces`.
- Element nodes ascend (Nedelec needs no signs): never reorder `tets` rows or their nodes after building.
- Periodic sides: `mesh3d.periodic_node_partners` -> `dofs3d.periodic_dof_partners` / `bloch_masters` (em3d
  `fem3d.bloch_identification`, the solid's `bloch3d`; prolongation stays the caller's). The Kuhn split pairs under any
  grading; gmsh only with `periodic_axes` (Lagrange only: node order is the mesher's); swept prisms pair Lagrange on
  x / y / z, Nedelec x / y not (the 2D mesher gives no matching node order: em_fdfd_3d refuses periodic x / y on swept
  meshes). Split prisms can be obtuse, so `n_poor` may count some.
- `region` / object membership: the last solid holding the inset centroid; gmsh volumes whose tags agree on
  >= ENTITY_MAJORITY take that tag throughout. `entity_majority` is one bincount over the cached `_entity_groups`,
  never a loop over entities (it runs per object of every selection).
- Location (`TetrahedronDomain.locate`, `PointLocator3D`): READ-ONLY arrays remembered per point set; callers copy
  first, renderers keep no location cache and pass the points on unchanged (`sample_plane` arrays match by identity).
  Points missed by the k-d tree passes (graded meshes: a large element's centroid lies far away) fall to a vectorised
  grid over the element boxes (built on first miss, at most BUCKET_ENTRY_CAP entries per element); a point on a face
  may land in either element.
- Lagrange face operators (`assembly3d.assemble_face_mass_3d` / `_load_3d` / `_stiffness_3d`) evaluate the trace by
  the face-local basis `_face_basis` on the face's ascending nodes, matched by `DofMap3D.face_local_dofs` (nodes, then
  edges ab, ac, bc): any face operator, also one coupling two maps on one mesh (acoustics structure_coupling3d), uses
  that pair, never element-local traces. The face stiffness (surface gradient) assumes affine faces (one metric per
  face) and raises on degenerate ones.
- `fem.assembly.congruence(T, A)` = T^T A T (a diagonal T scales A's pattern, explicit zeros kept): use it for
  electrode / dof maps instead of `T.T @ A @ T` (two SpGEMMs).
- gmsh3d (header: fragmenting and clipping, size fields, composite / surface sizes, cylinder ramps, caches): its
  output may depend only on the .geo text (the cache key, in memory and on disk); bump `_MESH_CACHE_FORMAT` when cached
  arrays change meaning; a gmsh binary replaced at the same path needs a new process. Size fields keep numpy twins
  (`SizedRegion.sizes` / `surface_sizes`, `Solid.edge_distance`) the estimate uses: change both. Self-tests clearing
  the memory cache (`fem_tetrahedron_composite_sizes`, `fem_gmsh3d_disk_cache`) count `gmsh_run_count()`.
- gmsh3d solids (header "Prisms"): a cylinder or prism `Solid` keeps its own frame (`axis`, `FRAME_AXES` = the in-plane
  axes of model.geometry.plane_axes, then the axis): code reading its values goes through `Solid.local` /
  `model_point`, never x / y / z by position (axis 2 writes the .geo it always did, so caches and .geo-text self-tests
  of z cylinders stay valid). Prism loops must keep equal structure at both ends (segment for segment, quarter arcs
  between perpendicular radii: `_check_loops`), so a taper that changes the topology (a rounded corner closing) gets no
  solid; the numpy twins sample arcs (PRISM_ARC_SAMPLES), so prism `contains` differs from the exact model test within
  a sagitta. Prisms are sized over their bounding box and have no edge sizes: a sharper rule needs a gmsh field and its
  numpy twin together. Prism points / curves / loops take `newp` / `newc` / `newcl` tags (a fixed tag can collide with
  a primitive's own sub-entities); volume tags stay `_FIRST_SOLID_TAG + index`, CAD imports come after every solid so
  their automatic volume tags cannot take a solid's.
- Sheets (`sheets3d.py`; `TetrahedronMesh.sheets`: label -> SheetFaces kind / faces / nodes / area): any mesher may
  conform to a sheet; `sheets3d.sheet_faces` is the one finder and refuses a sheet its faces do not cover (area check),
  so a mesh that misses one fails at build, never a PEC with holes. Users of sheet faces (PEC dofs, later impedance /
  resistive sheets, lumped ports) take them from `TetrahedronMesh.sheets` by kind (`sheet_face_ids`, `sheet_dofs`),
  never by searching planes again; a new sheet kind joins `core.constants.SHEET_KINDS` (geometry, fem and the physics
  read it there). Sheet faces are interior faces with two elements: a one-sided term (impedance) must pick its side
  explicitly. `TetrahedronMesh` copies made with `replace` keep sheets and cad_volumes; a mesh rebuilt from points /
  tets (refinement, transfers) loses them.
- CAD imports (gmsh3d header "CAD imports"): fragments are classified against the far, never-fragmented Duplicata
  copies, so `_split_cad_copies` / `_cad_membership` run on the RAW arrays (also from the disk cache) before clipping;
  the copies' place (CAD_COPY_SHIFT) bounds how far a CAD shape may reach beyond the box (refused beyond). The file's
  size / mtime sit in a .geo comment: without them an edited CAD file would hit the cached mesh.
- `assembly3d.nedelec_curl_tangent_blocks_3d(dofs, tensor, elements)`: curl-curl blocks with a symmetric 3 x 3
  tensor per element and quadrature point (m, q, 6 pairs in the order xx, yy, zz, xy, xz, yz), at the
  tetrahedron_rule(degree) points (default 2 x the Nedelec degree; `rule_values_3d` at that degree gives the curls). These are the Newton tangents of magnetic_fields_transient_3d.
  Affine only: it raises on a curved mesh, so it is not on the curved-tetrahedra list below. With a diagonal
  tensor it equals `nedelec_blocks_3d` (self-test fem_nedelec_tangent_blocks).
- `assembly3d.nedelec_off_diagonal_blocks_3d(dofs, elements, shear, axial, stretches)`: mass blocks of the off-diagonal
  part of a tensor (symmetric xy / xz / yz entries, and j E x g of a vector g) for the listed elements, added by the
  caller to the diagonal blocks (assembly3d header "Off-diagonal mass tensors"). Blocks come back in the order of
  `elements`, straight and curved. The axial part is antisymmetric (row = test, column = trial): transposing it
  reverses g.
- Field values at rule points (`rule_values_3d`, called per step by the 3D post-processing) contract the coefficients
  with the REFERENCE basis first and map the (m, q, 3) result per point (the Piola maps are linear): forming the
  (m, q, n, 3) physical basis cost 6x on P2. Thin products like (m, n <= 20) x (n, q 3) go through einsum, not a
  BLAS matmul: a threaded BLAS spins on them (measured 10x slower on a loaded 4-core machine).

## Nedelec surface terms on tetrahedra (`nedelec_faces3d.py`: ports, impedance, ABC)
- Orientation rule (module header): traces use face data only (surface barycentric gradients), and every face-local
  sign is +1 because element and face nodes ascend (Tetrahedra bullet): the face-local functions are W_ab, W_ac, W_bc
  (degree 2: L_lo W, L_hi W per edge, then L_a W_bc, L_b W_ca = 3D face slots 0, 1). The owner element decides only the
  normal side and the materials; traces are owner-independent (fem_nedelec_faces3d_terms compares them with the volume
  basis in both neighbours). A mesh path that stops sorting nodes breaks this silently in the volume too.
- Curved faces (FaceSet.curved, fem.curved3d): rule points / weights / `point_normals` follow the P2 face and traces
  come from the owner's P2 map; `normals` stays the chord normal (side reference only). Integrals with a normal
  inside (cross loads / overlaps, far-field currents) take `point_normals(degree)`, never `normals[:, None]`; code
  integrating with `_trace_coefficients` / `gradients` / `areas` directly is flat-only and refuses `FaceSet.curved`
  (em3d `direction_terms` of lumped ports).
- Port face map (`PortFace`): 2D nodes keep the ascending 3D node order (2D edge dofs = 3D edge dofs, sign +1) and a
  triangle is stored (a, b, c) when CCW in (u, v), else (b, a, c): then the 2D interior dofs map to the 3D face dofs as
  a signed permutation (swapped: 2D slot 0 -> -F1, slot 1 -> -F0). Never rotate / re-order `PortFace.mesh` triangles
  or renumber its nodes (another CCW rotation gives (-F0, F0 + F1), not a permutation). The map is indexed by
  fem.dofs `global_ids`, so element-subset maps (fem_modes' PEC subset) go through `trace_coefficients` /
  `mode_coefficients`, never by position. It relies on fem.elements' degree-2 interior functions (L_0 W_12, L_1 W_20,
  unsigned) and fem.dofs' id layout: a change there breaks the port map (fem_nedelec_faces3d_port_map).
- Frame: (u, v, d) = ((d + 1) % 3, (d + 2) % 3, d), right-handed; the 2D x, y, z of fem_modes are u, v, d, so its
  exp(-j beta z) travels +d: a port whose inside is -d launches its mode along -d. Per-triangle materials are the owner
  (inside) element's (`element_values`, diagonal tensors via `frame_components`); PortFace.mesh carries pml_faces bits
  where the plane crosses the 3D PML shell (fem_modes' pml_ring then needs matching cpml faces).
- Face coefficients here are a number, one value per FaceSet ROW (k,) or a callable of (points, mesh faces): unlike
  assembly3d's face coefficients, never a per-mesh-face (n_faces,) array. The 'cross' load / overlap ((n x W) . g)
  depend on the normals out of the owner (`point_normals`: per point on curved rows); 'tangential' ones and the face
  mass do not. Overlaps are unconjugated.
- The tangential mass keeps explicit zeros and its pattern lies inside the volume pattern of the same DofMap3D (a
  face's dofs belong to its owner element): add it to K - k0^2 M with `pattern_sum`, never `+`.
- `plane_faces` refuses a rectangle whose outline cuts faces (port outlines must be meshed) and an interior plane
  without `inside`; `active` masks elements out as owners (PEC / excluded regions).
- Normal curl (`normal_curl_blocks` / `normal_curl_values`; the magnetic thin gap): n . curl W_I = c[q, I] / area
  with n = N / |N| of the ascending face nodes (`_NORMAL_SIGNS` = eps of (a, b, c)); `normal_curl_values` turns it to
  `FaceSet.normals` per row. Only face-local functions have a normal curl, so the blocks are face data only and fit
  any dof map of the degree (split maps: the caller picks the side's `face_local_dofs`). Flat faces only (curved rows
  raise: the 1 / area form needs an affine face).

## Curved tetrahedra (`curved3d.py`; P2 isoparametric geometry of the Nedelec path and the quadratic solid)
- A mesh is curved when `TetrahedronMesh.edge_midpoints` is set and some midpoint leaves its chord
  (`curved_edges` / `curved_elements`, CHORD_RTOL); `curved_mesh` snaps only edges of `surface_faces` (outer boundary
  or region / mesher-volume interface) whose three nodes lie on one analytic surface of the Solids (`solid_surfaces`:
  spheres, cylinder mantles, `RuledMantle` = the arc sides of prisms: elliptic cylinders, cone frusta, tapered rounded
  corners) and that are facets of it (`_facets`: an interface face separates the inside from the outside of the
  surface, so chord and cap faces stay straight; an outer boundary face must not be flat on an axis plane, so a
  synthetic mesh needs node angles off the axes). A new surface kind gives `tolerance`, `distance`, `on_surface`,
  `inside` and `project(points, fixed)`. An edge of a face flat on an axis plane (caps, window sides, layer planes)
  keeps that coordinate; an edge on two surfaces goes to their intersection (alternating projections, chord kept when
  they do not settle). An interior chord between surface nodes stays straight (bending it folds its elements), and
  `curved_mesh` returns
  the mesh itself when nothing moves, so straight meshes keep `edge_midpoints` None and every fast path. A copy that
  changes nodes or edges must drop or rebuild the midpoints (build_tetrahedron_mesh does not carry them; `replace`
  does: never `replace` points on a curved mesh).
  The digest includes the midpoints.
- Who honours it: `assembly3d.nedelec_blocks_3d` (split once per call, i.e. per streamed chunk of
  `assemble_nedelec_parts_3d`, curved part point by point at the degree +
  CURVED_EXTRA_DEGREE; `curved_nedelec_blocks` is the curved path, equal to the affine one on chord midpoints),
  `sampling3d.evaluate_nedelec_3d` / `nedelec_at_reference` (affine locate, Newton to P2 coordinates),
  `nedelec_faces3d` (curved rows: P2 face points / weights / point normals, owner traces), the em3d far field and
  `PointLocator3D` (which element's P2 image holds a point; it still returns that element's AFFINE coordinates),
  `envelope3d.envelope_blocks_3d` (the beam-envelope curl terms: same split and element order as nedelec_blocks_3d,
  so its blocks add to the curl blocks before the sparse sum).
  Lagrange maps: only `lagrange_dofs_3d(mesh, 2, geometry_order=2)` (`DofMap3D.isoparametric`; the solid passes it)
  follows the P2 map, in every assembler, load, face term, point value and sampler of assembly3d / elasticity3d /
  mixed_elasticity3d / sampling3d; the default map stays affine on a curved mesh (heat, potential, ...), as do the 3D
  error indicators and dissection counts. A new Lagrange integral loops over `assembly3d.rule_chunks_3d` (points:
  `point_chunks_3d`): straight elements first with their rule and affine geometry, then curved ones at degree +
  CURVED_EXTRA_DEGREE with per-point maps; element order changes, so results go to rows by the yielded chunk. A new
  Nedelec-path consumer of element geometry must branch on
  `mesh.edge_midpoints is not None` once per call (never per element) and use curved3d's maps.
- Degrees (assembly3d header): cof J grad N has degree 3 and n dA degree 2 on a P2 element, so the uniform-stress
  patch test, uniform loads and pressures are exact at + 2; a P1 field on a curved element cannot hold a uniform
  strain and is refused. The device TangentAssembler3D refuses curved elements (one J^-1 per element there).
- Port faces must be flat (`port_face_mesh` refuses curved rows: the 2D mode mesh is straight, so a curved edge on a
  port plane, e.g. a coax rim, breaks the exact dof map; open). Validity: `check_curved_elements` raises for folded
  elements and counts nearly folded ones (`mesh.thin_elements`), which `model.meshing.make_domain` hands to the
  build's ModelCheck (`refuse_thin_elements`): element meshes are kept across builds, so a refusal judged in the
  mesher alone is lost on a reused mesh (det J sampled on a degree-CHECK_LATTICE lattice plus rule points: a sampled bound, not a proof). An element with all four nodes on one surface (two curved faces bulging into each other) cannot
  stay valid: the plain Kuhn split of a cube mapped to a ball has them along the cube edges (selftests_curved3d
  `ball_mesh` splits per octant from the inner corner instead); gmsh meshes rarely do.

- Box method (`voronoi3d.py`): circumcentric dual per element (signed facet area / length per LOCAL_EDGES edge,
  signed corner shares summing to |K|), not the P1 cotangent stiffness (`p1_gradients_3d`). Element pieces are not
  exact for linear fields; only their sum around an interior node closes. Signs are the consumer's call: Kuhn splits
  give no negative piece (tensor FV exactly), Delaunay alone only non-negative summed weights inside one material.

## Scalar diffusion on tetrahedra (`diffusion3d.py`)
- FEMDiffusionSystem3D / FEMDiffusionPhysicsBase3D mirror the 2D classes through `diffusion.FEMDiffusionSystemCommon`
  / `FEMDiffusionPhysicsCommon`: a change to conditions, sequences, anchors, factor reuse or held / loss terms goes
  there, for both. 3D-only: full-mesh numbering throughout, outer faces on `window_faces`, a Neumann value on a
  two-sided interface face is a sheet source feeding both sides, exact point deltas (dropped in inactive elements).
  `extra_terms` (name -> constant full-numbering CSR) are added to every assembled operator after the kept terms
  (owner surface terms such as magnetic thin sheets: no anchor checks, no slot map; changing one needs
  `operator_dirty`).
- `set_link(name, SurfaceLink)` (`surface_links.py`; 3D only) adds a conductance between facing surfaces without
  shared nodes, given at paired points. It joins the kept terms before the anchor check: two bodies it joins are one
  region, a link of zero conductance joins nothing, and only another pairing changes the pattern. `set_link(name,
  None)` announces one whose value comes later: `assemble` raises until then, and a finalize that assembles must ask
  `awaits_links` first. Reports read `assembled_links` (those `values` was solved with), never `links` (maybe newer).
- Both dims: `add_fixed_dofs` / `set_fixed_dofs` take FULL-mesh ids (2D maps them onto the active dof map per
  assembly, inactive ones skipped; a set takes a new sequence and wins shared dofs).
- `add_periodic_pairs` (both dims; full-mesh ids; electrodes: `periodic_constraints.electrode_pairs`): the fixed
  values propagate through the classes (`_fixed_values`: a fixed member fixes its class, disagreeing members raise),
  the assembly reduces the free block (P^T K P) and anchors reduced rows with `any_rows`; `_check_anchors` labels the
  regions of P^T K P itself (not the ReducedSplit cache: ties may join regions). 2D restricts the full classes to each
  active map (`PeriodicConstraints.restricted`, kept per map: a member of no active element drops out, the class
  stays tied through it); 3D works on the full numbering, where a class whose ROOT is inactive raises in `reduction`.
  `reduced_index(full ids)` gives the factorised row of a free dof (its class root's): where an electrode's charge
  load and potential sit. `free_ids` / `fixed_ids` / `reduced_residual` / `set_free_values` stay in the unreduced
  free numbering (`reduced_residual` does not fit a reduction); `class_reaction(column)` is the signed residual of one
  tie class (row gathers only: a tied electrode's flux = its load + s_m x that).

## Periodic constraints (`periodic_constraints.py`)
- Master-slave elimination with one +-1 per row of P (`second` terms below: a second entry in some rows): `reduce` =
  P^T K P by a bincount scatter whose slot map is kept
  per input pattern (one reduced pattern per assembly pattern: cuDSS plan reuse; explicit zeros kept). Entries (i, j)
  and (j, i) sum in different orders: symmetric to round-off, not bitwise.
- Order: `propagate` the fixed values through the classes BEFORE `reduction(free)` (a free dof whose root is fixed, or
  a free dof of a zero class, raises); fixed members of one class must agree to FIXED_AGREEMENT.
- `restricted(ids)` (a subset numbering: 2D active maps) re-ties each class to its lowest member in the subset and
  keeps a zero class zero by a self pair x = -x; `MasterSlaveReduction.column_of(dofs)` is the reduced unknown of a
  class (refuses non-free dofs). `electrode_pairs` ties each electrode's dofs to its lowest dof and refuses a dof of
  two electrodes (a shared node would short them silently, as AC `_claim`) and an empty electrode. A floating
  electrode on an antiperiodic cut is a zero class (held at 0): callers refuse that combination.
- Matching never guesses: an image farther than MATCH_TOLERANCE x the longest window side, two images on one point, or
  a destination point that is no image raises. Nedelec-1 pairs also need the two faces triangulated as images (Kuhn
  boxes: a quarter turn about z with equal x / y cells or a translation pair; a half turn of a face onto itself does
  not, its diagonals flip). Degree-2 pairs are derived from the degree-1 ones (`nedelec_degree_2_ties`: edge ties
  for the constructor, face ties for `attached`; of a half turn of a boundary onto itself one face of each pair); a
  face that is its own image (it straddles the axis) raises. Its caller: `NedelecMagnetics3D._tie_classes`
  (both 3D A types).
  `nedelec_edge_pairs` takes
  triangle meshes too (2D Whitney edges); a uniform field held beside tied faces is judged by `uniform_image_misfit`
  (sign R v = v), the one rule of its callers.
- `attached(destination, source, sign)` re-ties fresh dofs onto existing classes without a union-find pass (a
  sliding interface's per-position ties): destinations must be untied, distinct and no source; the result keeps no
  reduction (each position builds its own P and slot map). `second` adds one more term per destination, for the 2 x 2
  tie of a face's two degree-2 Nedelec dofs under a node permutation (`nedelec_face_ties`: entries 0 / +-1; one row
  has two entries unless the face's highest node maps to the image's highest): such a dof and its sources must be
  free together or all held at 0. `attached` may be applied again on top (cut faces below, a rotor position above),
  but a tie that ends on a two-term row raises (one second term per row holds no chain). `restricted` refuses second
  terms. Code
  reading `column` / `sign` directly misses them (use restrict, restrict_absolute, prolong, prolongation).
  Rows with any number of weighted entries: `cylinder_trace.InterpolatedReduction` (a sliding surface without a
  repeating mesh), built on the classes by `interpolated_reduction`, not by `attached`. Its P^T K P scatter keeps every
  pair of terms, fine for ~6 entries per row; rows of tens of entries (degree 2) take `ProductReduction` (sparse
  products on a kept pattern: scipy's product alone may drop cancelling entries, which would cost a new symbolic
  factorisation). Two-entry rows of the base classes are carried along; an interpolated row may not end on one.
  `CylinderTrace(closed=girth)`: a tube that slides along its axis (its "height" is the arc length and wraps, its
  "angle" the scaled axial coordinate and has the period's sign); without it both height ends are free edges.
- `prism_layers.polar_prism_mesh` (= `polar_footprint` + `arrow_prism_mesh`) splits prisms by per-prism keys from
  edge arrows (inner -> outer, angle k -> k + 1, box node -> box corner), not by global node order: the global min-key
  rule cannot be invariant under an angular shift on a closed ring (the wrap). The triangles carry their vertices in
  arrow order; a new triangle kind of the footprint keeps one direction per 2D edge and an acyclic order per triangle,
  else the prisms stop conforming silently (interior faces become untagged boundary faces). The result is invariant
  under one angular cell inside its last ring and its radial cut planes match under a half turn; the optional box
  ring (closed ring only: the model's polar meshes) is not invariant (corners snapped within 0.1 pitch of a ray, else
  fanned from the cell's inner node; a folding triangle raises).

## Vector elasticity on tetrahedra (`elasticity3d.py`)
- Numbering, Voigt rows, patterns, PML stretch: module header. Point evaluations (`element_strains_3d`,
  `element_gradients_3d`) run on the displacement's module (cupy, self-tests only: J^-1 and element dofs uploaded per
  call, never kept on the dof map); physics outputs stay on the host, so a new device caller pays the uploads per call.
- `elements3d.lagrange_basis_3d` returns memoised READ-ONLY arrays: never write into a basis / gradient table; the
  memo lookup stays inside the function (root "Selftest reuse"). Callers that need no gradients pass
  `gradients=False` (the P2 (p, 10, 3) table cost most of a located-sample evaluation).
- Every elastic assembler a harmonic pencil uses takes `stretch=` (single and `_groups_3d`, rule degree + 2): a new
  one without it leaves the PML shell unstretched (it reflects). physics/mechanics/safe_modes3d reads the private
  `assembly3d._face_basis` / `_face_basis_derivatives` and `FaceSet.gradients[:, 1:3]` (the face-local order of
  `DofMap3D.face_local_dofs`): a change there trips its section mass self-check.

## Complex scalar harmonic systems (`harmonic.py`, `harmonic3d.py`, `pml.py`, resonances)
- Contract (operator, pencil and pattern reuse, cuDSS / MUMPS / PARDISO pencils, conditions, PML, resonances): the
  module headers. Unlike the diffusion systems, face conditions act on the mesh's outer edge / face tags (a wall
  continues along the other faces' PML layers) and the active elements are `set_active(mask)`, not a > 0. Edge, face
  and point terms are not stretched: keep Robin / Neumann boundaries and point loads out of the PML.
- Per-frequency terms never re-assemble or change the reduced pattern. Code outside fem uses only the public API of
  `HarmonicSystemBase` (header: `frequency_terms`, `set_frequency_load` / `set_held_offsets`, `solution` / `factor` /
  `fixed_value`, `ensure_assembled()`); `load_vector`, `operator` and `reactions` hold pencil terms only. Subclass
  hooks (`_assemble_terms`, `_physical_values`, ...) are for subclasses (grep `class .*HarmonicSystem` under physics).
- Real stays real: pencil terms keep their own dtype (`part`, the DevicePencil terms), so a pencil without PML,
  complex coefficient or damping term combines real values and factors real on a DevicePencil / HostPencil
  (`pencil.reduced(omega)` / `operator(omega)` are always complex copies, the host SuperLU route factors those: a new
  device or factor path reads the parts). Estimators book complex terms
  / factor only for what makes them complex (pressure_acoustics: PML; impedance adds the real damping term; membrane:
  loss / PML terms, ports' complex DtN extra).
- harmonic_resonances' complex / general paths hand M to `device_factor_matvec` as it is (a real M stays float64 on
  the device, a complex symmetric pencil its lower triangle, probed). A complex64 Krylov basis (eigen tolerance >=
  `SINGLE_BASIS_MIN_TOLERANCE`) only on a complex symmetric cuDSS LDL^T, whose candidates then take the float64
  unconjugated Rayleigh quotient: the fp32 Arnoldi error is ~1e-7 max |theta|, beyond the tolerance for resonances
  far from the shift; a general pencil (Bloch) has no stationary quotient and keeps complex128. The membrane estimate
  mirrors both.

## Mixed u-p (`mixed_elasticity.py`, `mixed_elasticity3d.py`; the mechanics mixed formulation)
- B and M_p take the elasticity rules and weights (`_operator_at` / `_azimuthal_terms`: x 2 pi r RING, x pi r at m >= 1)
  and tr eps from the stiffness's own strain operator rows, never fem.assembly's x r: B must match K's rules. The
  integrands are polynomial on isoparametric P2 elements at the stiffness's rule degrees (CURVED_DEGREE,
  AXISYMMETRIC_DEGREE; 3D affine), so the row sums B^T 1 are exact to round-off: the mechanics gauge detection and
  volume check (tolerance 1e-9) rely on it; a lower rule there breaks them. A PML stretch (`stretch=`, 2D) keeps it:
  tr eps J is an exact divergence in the stretched coordinates and the planar rule gains + 2 as the stiffness's (the
  axisymmetric corner integrand reaches degree 6).
- Pressure maps per group take the displacement map's geometry order; a group's dofs are offsets[g] + its own
  numbering (nodes shared by groups carry one dof per group): node values go through `nodal_pressure[_3d]` (groups
  averaged) or `pressure_at[_3d]`, never a global-id lookup; regions across groups through `pressure_regions(space,
  groups)` (joins the duplicates by `dof_nodes()`).
- Group assemblers (`assemble_elastic_stiffness_groups[_3d]`, `assemble_pressure_terms[_3d]`): one strain operator per
  element chunk for every group and set; 3D CsrAccumulators per (group, set), never `kept_pattern` (group patterns
  would evict K's kept block pattern). `embedded` / `saddle_coupling` keep explicit zeros (index shifts and
  pattern_sum, no bmat).

## Thermoviscous v-p-T (`thermoviscous.py`; the thermoviscous_acoustics pencil)
- Every block carries the elasticity ring weights (x 2 pi r): K_v / M_rho / B from elasticity and mixed_elasticity,
  the P1 masses M_beta and C_a from `assemble_mixed_mass` (elasticity `_groups` / `_weights`); the fem.assembly K_T /
  M_T carry x r only and are scaled by RING. Per-element coefficients (beta, a) are 0 off the fluid, never inf.
- Layout [v interleaved | p | T on the velocity's P2 map]; blocks placed by `embedded`, summed by `pattern_sum`.

## Squeeze film (`squeeze_film.py`; runtimes: physics/mechanics/squeeze_film.py tets, physics/membrane/squeeze_film.py)
- Equation, units, vents and the two routes of w: module header. A shape that is not the film's own full coefficients
  goes through the volume source on the ACTIVE dof map (never the full map: a boundary dof's support outside the film
  would count). An incompressible film factors its K part alone (real conductance: a real factor), never
  `operator(0.0)` (a complex copy).
- Driven solids take `SqueezeFilm.pressure_blocks` (footprint of tetrahedra) or `film_integrals.line_film_blocks` (edges
  of triangles, whole rings when axisymmetric); hole leak, slide and free-molecular impedances with their sources and
  ranges: `gas_film.py` header (pure formulas, no mesh).

## Reduced sweeps (`reduced_harmonic.py`, `reduced_outputs.py`)
- Contract: module headers and `HarmonicSystemBase.plan_reduced`. Per-frequency loads / held values go in as
  `plan_reduced(extra_loads=, held_offsets_of=)` with set_frequency_load / set_held_offsets None (refused otherwise);
  `solve()` raises when the operator, load or held values changed after planning; a vector_of must not change while
  the model lives (a changed background needs a new plan).
- `_physical_values(full)` (line Hermite slopes) applies in every write and in `linear_output`'s columns: never
  scale values after solve.

## Line elements (`line_fem.py`)
- Edges = `Domain.cell_edges()[0]` of a 1D model. Hermite w / w' rows differ by ~1 / h^2 in SI: `band_solve` /
  `line_eigenpairs` equilibrate symmetrically, other direct solves should too. `band_solve` refactorises per call:
  sweeps use the role's `factorize_host`.

## Piezoelectric blocks, 2D (`piezo2d.py`)
- Columns of e: planar (xx, yy, xy), axisymmetric (rr, zz, tt, rz), as the StressField rows; u on the solid map, phi on
  the full map. The PML stretch is `elasticity`'s (same argument), without it the blocks are real.

## Prestress (`elasticity.py` / `elasticity3d.py`)
- `StressField` Voigt rows: planar (xx, yy, xy), axisymmetric (rr, zz, tt, rz), 3D (xx, yy, zz, yz, xz, xy), Pa; a
  varying callable wants `degree=`. Planar K_sigma never sees sigma_zz.
- 2D K + K_sigma have different patterns: `pattern_sum` where a factor is refreshed (3D shares the kept block
  pattern). `initial_stress_force[_3d]` has the sign of the thermal load; nonlinear reactions come from the internal
  force, not K u - f.

## Total-Lagrangian kernels (`finite_strain.py`; mechanics nonlinear_solid)
- Reduced F = (F_xx, F_xy, F_yx, F_yy, F_zz) rows (module header): the material models (mechanics constitutive.py)
  take and return that order, P (n_points, 5) and A (n_points, 5, 5); a new kinematic term edits `_operator` and
  `deformation` together. Points are numbered group by group (`_element_groups` order), so material history arrays
  are tied to one assembler: rebuild both together. `element_volumes()` (2D and 3D) = the quadrature volume per mesh
  element (axisymmetric: the whole ring), 0 outside the solid.
- Extra block groups (contact edges) share the solid's FixedPatternCsr: their dofs must be solid-map dofs, and
  `add_blocks` indexes them after the element groups; `members=` adds blocks for some rows of a group only
  (`FixedPatternCsr.add(elements=)`, one bincount). G is rebuilt per call, never cached. `set_extra_groups`
  replaces them (a new pattern; the point data stay): anything computed on the old pattern (elastic K, mass, damping,
  solver analyses) must be rebuilt by the caller.
- 3D (`finite_strain3d.py`; nonlinear_solid_3d): full F rows (9, F_iJ at 3 i + J) on the FULL-mesh map of the
  solid elements (no solid map: inactive dofs are simply outside the pattern and the free set). The pattern is
  `kept_pattern(block=3)` whose groups are SCALAR element / face dofs (blocks (m, 3 r, 3 r) interleaved 3 d + c), one
  group per CHUNK_ELEMENTS chunk, extra groups (contact faces) after them: a face group must touch a solid element.
  Rules: P1 one point, P2 the 4-point degree-2 rule (not TangentAssembler3D's 14), mass from the exact reference
  products; the tangent multiplies only the lower column groups (A must be symmetric). Affine elements only.
  `coupling_groups=True` (interface layers of the solid, contact pairs): an extra group may join dofs that share no
  element; the pattern is then built from all groups, not from the elements alone; `set_extra_groups` as in 2D.

## Coefficient-form spaces (`coefficient_pde.py`; runtime: physics/pde)
- `CoefficientSpace` blocks are (m, N r, N r) with local row N p + k (field k of dof p), matching
  `FixedPatternCsr(block=N)`; flux / source arrays are per quadrature point (m, q, N[, d]), the caller evaluates the
  coefficients. One pattern group per chunk of CHUNK_ELEMENTS: assemble chunk by chunk, never the whole mesh at once.
- `DeformedMesh` is an immutable view (points and midside points moved; P2 geometry stays straight on tetrahedra):
  the geometry cache is keyed by the view object, so make a new view per displacement. `BoundaryTrace` sorts and
  de-duplicates its entities: index anything per entity by `trace.entities`, not the caller's order.
- Diffusion systems on a moving mesh (`FEMDiffusionPhysicsCommon.set_mesh_displacement` -> `set_geometry(view)`):
  2D keeps `full` / `element_map` on the reference mesh (state numbering, faces, PML ring) and builds the active
  assembly map on the view; 3D swaps `full` to a Lagrange map on the view (same numbering; `reference_full` keeps
  the PML shell locations). Both drop the KeptTerms: anything cached per dof map or per kept term follows the
  geometry, anything cached on the system against the mesh must be dropped in set_geometry too. Indicators
  (fem/indicators.py) and point probes stay on the reference geometry (probes follow the moving material point).

## Infinite elements (`infinite_elements.py`)
- Rational depth map s' = s P / (P - s) (P = pole_distance, 0 = layer thickness: the outer surface at infinity), slope
  1 at the inner surface. The Jacobian is singular ON the outer surface: never evaluate it at nodes there (rule
  points only; `rational_depth` raises at s >= P), and layer elements get `quadrature_degree` (+2, capped).
- Radial kinds need the inner surface to be a circle / sphere about the centre (checked to 1e-6 relative on the inner
  nodes): a faceted mesh is fine as long as its vertices lie on the surface (curved / gmsh outlines). Any other
  surface goes to the refusal of `infinite_element_map(model_check=)` (callers pass `model_check_of(self.domain)`);
  overridden, the stretch starts at the largest inner radius. A 3D layer
  element may then have all four corners on the inner sphere (a notch between facets): the map is the identity in it.
- Consumers: `magnetostatics.curl_quadrature` (2D curl blocks: Piola B' = F B / det F), the scalar stiffness via
  `assembly.SplitCoefficient(tensor, map.stiffness_coefficient(tensor, axisymmetric), map.layer[, degree=])`
  (det F F^-1 C F^-T, x r' / r on (r, z): the assembly's weights hold r, the mapped measure r'): 3D
  `assemble_lagrange_stiffness_3d` (one `degree=` per call), 2D `assemble_stiffness` (the layer at
  `SplitCoefficient.degree` = `map.quadrature_degree(stiffness_degree(dofs, axisymmetric))`, the rest at the default
  rule / reference matrices); 3D Nedelec through `assembly3d.nedelec_blocks_3d` with
  `SplitCoefficient(nu, map.curl_coefficient(nu), map.layer, degree=map.quadrature_degree(2 * order))` (F^T nu F /
  det F) and the same for the mass term with `map.vector_mass_coefficient(sigma)` (det F F^-1 sigma F^-T, i.e.
  tensor_factor): the unknown in the layer is the covariant pullback F^T A' (header), so its B = det F F^-1 B'. The tensor keeps its dtype (complex AC admittivities). Stiffness only: loss / capacity on
  a stretched layer raise (a mass-type term would need det F x r' / r; `assemble_mass` refuses a SplitCoefficient).
- Beside periodic / sector ties the stretch must commute with the symmetry, else tied dofs see different exteriors:
  `InfiniteElementMap.check_symmetry(source, destination, symmetry, extent, label)` compares the mapped points of tied
  pairs (pairs on / beyond the outer surface skipped). Used by magnetic transient 3D; potential's open boundaries
  carry their own copy (`check_stretch_periodic`).
- Diffusion systems (both dims): `FEMDiffusionSystemCommon.set_infinite_elements(map)` sets `stretch` (the assembly's
  SplitCoefficient hook), holds `outside` (add_held) and the outer surface (add_fixed_dofs) at u = 0: the layer's
  boundary edges / faces away from the inner region whose corners all pass `map.on_outer_surface`, minus the window
  edges / faces of the sides the layer does not stretch (`map.layer_faces`; a frame-corner face on a mirror plane
  has every corner on some outer face; the same rule as magnetic nedelec_common3d), so mirror planes crossing the
  layer stay free; a radial layer ending on the mesh boundary inside the window is held too (that surface rule is
  `layer_outer_surface(mesh, map, unstretched_sides)`, shared with the complex AC potential solver). 2D refuses
  (NotImplementedError) loss / capacity ON the layer (3D: any loss / capacity, a volume source or point source in
  it), a nodal capacity or extra_operator, a P0 or point source in the layer and a moved layer node; outlines, held bodies and
  Neumann / Robin terms inside the layer are the caller's to refuse. Physics side:
  `FEMDiffusionPhysicsCommon.set_infinite_elements(mask, kind, centre, axis, pole_distance)` builds the map (3D
  magnetostatics overrides it with its own background-field layer), `infinite` / `infinite_faces` (the reached window
  faces), and a reached face takes only Neumann 0 or Dirichlet reference_value (set_face_bc raises otherwise).
  `infinity_reaction()` sums the reaction over the dofs those two conditions own (`_dof_owner` sequences, so a later
  condition's shared dof counts there): the flux from infinity; keep the handle pair (`_infinite_conditions`) if the
  holds change.
- Rectangular cells (`tensor_layer_stretch` -> `TensorLayerStretch`, runtime `TensorInfiniteLayer`; the 2D tensor
  magnetostatics / potential solvers): the 'cartesian' map only, F = diag(g_x, g_y), put into the FV geometry instead
  of a coefficient (module notes): half-cell ratios along an axis (lengths 1 / g) and transverse face-area factors
  (g of the other axis), so any diagonal c is stretched unchanged and cell volumes stay physical (no volume terms in
  the layer). Cell values act as P1 nodes: a link's resistance is link^2 / int(1 / g) split equally over its halves,
  a modelled cell keeps ratio 1 (its half belongs to it), the outermost half runs from the last centre to the outer
  face (pole there at pole_distance 0, the face held at 0); transverse area = mapped width int g, the outermost
  cell's outer half weighted by the linear profile ((w - s) / (w - s_c))^2 (int g alone diverges at the pole). The
  layer must be exactly the window minus one inner box of cells (sides without layer cells stay unstretched);
  anything else raises pointing to the triangle mesh. Accuracy follows the P1 note: ~10 cells across the layer for
  the 2D dipole tail; with 1-2 cells the exterior is too stiff. Owners re-bind after every prepare (the system drops
  the stretch), zero their derived cell fields in the layer (`zero_fields`) and route face BCs through
  `checked_face_bc`.
- A planar 2D layer holds no net line charge with the outer surface at infinity: ln r' diverges there (and the natural
  condition would force zero total flux). Fix u = 0 there only for charge-neutral fields (dipoles); a monopole needs a
  finite pole (pole_distance > thickness) with a held value, or a held electrode taking the charge.

## Interface layers (`interface_layers.py`; thin films, contact resistances)
- Rules (sides, ends, junctions, copy numbering, the jump block): module header. Users: the diffusion systems'
  `add_interface_layer` (below; heat contact_layer, whose layer fluxes / mean jumps read `facet_trace_weights` on the
  same map as the coupling), magnetic thin_layers `split_sheet_dofs` (junctions refused), magnetic_fields_ac_3d
  interior sheets (`split_nedelec_interface` + `split_dof_map_3d` of the Nedelec map, junctions refused), and the
  place a complex system (electric_currents_ac) would take it: split_interface + split_dof_map(_3d) of its full map +
  interface_coupling_matrix (complex h) in its operator.
- Nedelec splits (`InterfaceSplit.family` 'nedelec') count DOFS, not entities: `n_entities` = the unsplit n_dofs
  (`DofMap3D.entity_count`), `origin` = original dofs, slots = element-local dof slots; a degree-2 edge copy is two
  dofs, each sheet face's own two dofs always split. Only element-based reads see the sides: `face_dofs` returns every
  side, `dof_points` puts copies at their entity, and `nedelec_faces3d.face_local_dofs` reads the FaceSet owner's
  own side on a split map (entity numbering only without copies), so a two-sided face term builds one FaceSet per
  side (owners `face_elements[:, 0] / [:, 1]`). Single-valued data on such a map (a continuous applied A0, T) needs
  its copies filled from the originals (magnetic `_to_solve_map`); interface_coupling_matrix stays Lagrange-only.
- Copies are numbered after every mesh entity (`DofMap` / `DofMap3D.copy_origin`): entity lookups (`edge_dofs`,
  `node_dofs`, `face_dofs`) return every side of a split entity, element lookups (`element_dofs`, 3D
  `face_local_dofs(faces, elements)`) the element's own side. Elements outside the split set keep the originals, so a
  one-sided face term or trace reading beside an unsolved region must take the set's element: `face_local_dofs`
  without `elements` does (`DofMap3D.split_elements`, so every `assemble_face_*_3d` too), 2D readings use
  `split_side_elements` (2D edge terms run on the active map); `dof_points` / `entity_ids` put a copy at its entity;
  `sampling.node_values` (display nodes) shows the first side. Code that reads a split map by entity must decide
  which it wants (held regions: `held_side_dofs`).
- The split groups on a fixed element set chosen at setup (`interface_elements`, default the window), not the active
  set of each assembly: an end the active set alone separates (a film ending on an element that stops conducting
  later) stays shared there (conforming, local error). A physics passes the elements carrying its unknown.
- Diffusion systems (both dims): `add_interface_layer(facets, h, elements)` before the first assembly (RuntimeError
  after: the full numbering grows; `full` and `values` are replaced, so nothing may keep them across it), the union of
  every layer split once; `set_interface_coefficient` any time (re-assembly). The term is one kept term per layer
  (inputs: map / active set, facets, h, a version that set_interface_coefficient bumps: a callable h is otherwise
  reused while the same object). Refused: complex h; a facet with one solved side unless `electrodes` numbers it; Robin
  or nonzero Neumann conditions on layer facets; periodic / electrode ties on split entities; a layer in an
  infinite-element layer; a point source on a split node (2D). Dirichlet edges / faces hold every side; held regions
  (2D) their own side (`_held_dofs`, also `region_dofs` reactions), every side when their elements are unsolved; full
  ids taken before the split name the first side.
- Electrode sides (`InterfaceSplit.electrode_sides`, `add_interface_layer(..., electrodes)`; module header): a facet
  with one solved element under an electrode gets copies per (entity, electrode) that NO element uses, numbered after
  the interior copies. `ElectrodeDofMap(3D)`'s `edge_dofs` / `face_dofs` return on such a facet only the copies (what
  an electrode holds, ties and reads its reaction on); the element side is `facet_trace_dofs(dofs, facets, elements)`.
  A dof set taken from `element_dofs` misses them: held or tied regions use `held_region_dofs`, a compressed or
  active map must keep them (3D `active_dofs`), and the film anchors its region through `_film_anchors`. Periodic
  ties are added before such a layer and may not reach it; electrode ties come after it.

## Shells (`surface_stiffness.py`; thin conducting shells, tangential conduction along facets)
- Trace rule (module header): per facet the solved elements' trace; none solved -> a carrier (first allowed element
  beside it); two solved sides on doubled dofs (an interface layer on the same facet) -> the linear-profile film
  blocks [[K/3, K/6], [K/6, K/3]] (not a refusal). 3D face blocks are `assembly3d.face_stiffness_blocks_3d` (the same
  kernel as `assemble_face_stiffness_3d`).
- Diffusion systems (`add_shell(facets, h)`, any time, re-assembled; one kept term per shell keyed on map, solved set,
  facets, h and a version): 2D compresses the map to the active elements, so carriers (elements a shell reads with
  no conduction of their own) join the map; their dofs no solved element or shell uses (`_orphans`) are held at their
  current values with sequence 0 (every condition wins; a periodically tied one stays free), and they read value /
  gradient 0 in `element_integrals` (measure kept). Edge conditions on a carrier's edges now act (they would be
  skipped without the shell). 3D adds the shells' trace dofs to the active dofs and `_dirichlet_dofs` makes a
  Dirichlet face hold the shell dofs on its faces that have no active element beside them (reactions too).
  `shell_parts(handle)` reads the last assembly's map (the one of `values` after a solve), not checked for dirtiness.
- Not in an infinite-element layer (NotImplementedError at assembly); complex h refused on the real systems.
- Naming: diffusion3d's `_shell` / `_extend_into_shell` are the PML shell (dofs outside the window), unrelated.

## Laplace boundary elements (`bem_laplace.py`, `bem_hmatrix.py`; runtime: physics/potential electrostatics_bem)
- Host numpy only (scipy inside `cholesky_columns`), flat P0 panels (triangles 3D, segments 2D), Galerkin single
  layer. `galerkin_lower` fills only the LOWER triangle (incl. the diagonal) and `cholesky_columns` factors it in
  place: never symmetrise or copy the matrix in between (one n x n float64 is the memory budget the estimators use).
- Pair tiers by centroid distance / the larger diameter: < TOUCH_FACTOR composite outer rule x analytic inner integral
  (Wilton / segment closed forms), < NEAR_FACTOR outer rule x analytic, < FAR_FACTOR product rule, beyond the
  centroid rule; the diagonal: 3D the 'self' composite rule x analytic, 2D the closed form L^2 (ln L - 3/2).
  Changing a factor or RULE_POINTS changes the estimators in physics/potential/definition_bem.py (they import them).
- Images: `image=` of every kernel entry point is None, one LaplacePanels (a grounded plane: sign -1) or
  ((LaplacePanels, sign), ...) (`signed_images`; `plane_images` makes all reflection products of planes on different
  axes, sign +1 mirror / -1 grounded or odd). The 2D kernel's R0 shift counts 1 + sum of the signs times: 0 with any odd
  plane; with even planes only, R0 must span the images too (`log_capacity_radius(panels, images)`).
- The tier dispatch is one function (`_tier_values`) shared by the dense blocks (`_pair_block`: galerkin_lower,
  galerkin_rows of fem.bem_coupling) and the listed pairs (`galerkin_entries`: the H-matrix's near blocks and ACA rows /
  columns): a tier change reaches all of them; never give the H-matrix a quadrature of its own, or its near field
  stops equalling the dense matrix (the selftest compares the two).
- Ring panels (`laplace_panels(corners, axisymmetric=True)`, (r, z) meridian segments, r >= 0): each is a ring;
  measure 2 pi r_c L (ring area), diameter L, scale 1 / (4 pi eps) as in 3D. Kernel `ring_kernel` = 2 K(m) / (pi R+)
  and its closed-form -grad (no 1 / r anywhere: D = (E - (1 - m) K) / m takes a series below RING_SERIES_M, so axis
  points / panels touching the axis are safe). Inner integrals (`ring_integrals`) subtract the log 2 pi r' f ~ -2 ln
  rho with the 2D segment closed forms and Gauss the rest ('ring' rule, RING_INNER_POINTS); the self pair is the
  'self' outer rule x ring_integrals (never the planar closed form); the product / centroid tiers weight by r / r_c.
  Every dispatch goes through `_pair_kernel` / `_point_kernel` / `_radial_weights`: a new tier must handle ring
  panels there, and RING_RULE_POINTS (imported by the electrostatics_bem and bem_exterior estimators) follows the
  rules. Images: only planes z = const (axis 1); a mirror in r is refused. A ring panel's `measure` is its ring area:
  per-length quantities (surface_curls' d/ds) take `diameter` (= L), per-corner weights `corner_moments` (not
  measure / 2). The FEM-BEM exterior's ring operators (module header): `cosine=True` threads Maue's cos(phi) kernel
  f1 through the same tiers (galerkin_rows only; never the H-matrix or electrostatics_bem), and the ring double layer
  swaps roles (outer rule on the SOURCE panel, ring_integrals of the target, `on_panel` principal value for the self
  pair). The A_phi trace (`vector_potential=True`: trace_mass, surface_curls, double_layer_rows) is not the scalar
  one: `cosine=True` with field is the curl form -(1 / r) grad(r f1), its trace functions are linear in r u over the
  swept area (`_potential_shapes`; exactly 0 at an axis corner), and its far pairs need `axis_moments` (f1 ~ r at the
  axis, which the centroid rule misses at any distance). The scalar (mode 0) ring field's remainder keeps a ln
  rho / r curvature term integrated by Gauss as it is (near points, DL self pairs): a tighter field needs its
  subtraction (the coefficient (4 r' / R+^2) grad_x R+), not a finer rule.

- H-matrix (`bem_hmatrix.py`; electrostatics_bem method 'aca' only, the FEM-BEM exterior stays dense): everything
  inside is in cluster order (`ClusterTree.order`), products and `solve` take / return panel order. Blocks are stored
  once with the LATER cluster as rows (the lower convention of galerkin_lower: the target is the later panel) and
  used with their transpose, so the operator is exactly symmetric; a new block kind keeps that (CG and the
  block-Jacobi Cholesky assume it). ACA runs in lockstep over batches of blocks (ragged segments): per-block or
  per-entry Python loops there cost more than the arithmetic at 1e5 panels. Admissibility tests the boxes of the panel
  corners, not the centroids. Changing LEAF_SIZE, ETA, ACA_BATCH_VALUES or the rank / near-leaf models changes the
  estimators in physics/potential/definition_bem.py and solver_bem.hmatrix_bytes (they import them).
  Each batch is recompressed right after its ACA (`_recompressed`, batched per ACA rank and size class): the stored
  ranks (statistics max_rank / far_values) are below the ACA ones (aca_max_rank / aca_far_values); aca_rank_model
  stays the uncalibrated ACA-rank model (no principled recompression factor), so the far-memory estimates are upper
  ones (expected stored saving 30-50 %). `_aca_lockstep` zero-fills its factors: columns past a block's rank add
  nothing, which `point_sums_hmatrix` relies on (it applies the flat factors without slicing per block).
- Point sums (`point_sums_hmatrix`; electrostatics_bem's field for method aca, solver_bem.fast_field): a point cluster
  tree against the panels' (`cross_blocks`: far needs a positive box distance, else a single point would be
  admissible inside a panel box). The point tiers are one function (`_point_pair_integrals`, full integrals: analytic
  as is, the 'middle' rule x the measure) shared by `point_sums` and `point_entries`, so the near pairs equal the direct
  sum; a tier change reaches both. Far pairs: ONE ACA of the stacked (potential, field) rows per point, field rows
  weighted by the block's centre distance and unweighted after; the first pivot is a potential row (a field row may
  vanish identically). Planar 2D without images shifts the kernel by -ln R0 inside and takes the shift's sum off (ring
  panels never: their kernel decays). The cluster tree of ring panels is on the (r, z) coordinates.
- Forces between panel sets (`bem_forces.interaction`; electrostatics_bem's force_calculation): the centroid rule on the
  body x point_sums (or point_sums_hmatrix), then listed near pairs replaced by their tier's double integral. The value
  taken off must stay the one point_sums gave (`_listed_point_values`), so a change of the point tiers reaches both.
  The caller leaves the body's own panels out of the second set (`outside_panels`): no self tier exists here.
- P1 traces (`galerkin_rows`, `double_layer_rows`, `surface_curls`, `trace_mass`; fem.bem_coupling): normals follow
  the corner order (3D counter-clockwise, 2D the LEFT normal of c0 -> c1); the double layer is set to 0 in a panel's
  own plane (coplanar pairs, the principal value), so own-face and seam-image pairs need no special case.
- `surface_triangles.py` (moved from acoustics/surface3d, which re-exports it): flat sub-triangles of curved faces for
  every BEM; `surface_mesh.py` is unrelated.

## Dielectric regions (`bem_regions.py`; runtime: electrostatics_bem, dielectrics 'materials')
- Symmetric multi-region form on the skeleton of panels between two sides: one P1 potential per skeleton point and one
  Steklov block `steklov_fluxes` per region (`ExteriorSurface.bounded` for all but region 0, the unbounded background),
  normals INTO the region; sum_R eps_R D_R on the free dofs. Never replace it by a single layer of the total charge
  with the normal-jump condition: that is unsymmetric and loses accuracy like the permittivity ratio.
- Constants are projected out of D and T of a bounded region only without an odd / grounded plane (a constant is no
  solution there): `constant_kernel` in `_steklov`. A region closes on a plane only where it has a face in it.
- Dofs are numbered from the mesh topology (`lattice_ids`), never by coordinates; `surface_triangles(...).flipped` keeps
  them in step with the reoriented corners. Side codes: regions >= 0, `conductor_side(k)` = -1 - k.
- Ring blocks are per radian (RING_ANGLE), everything `dielectric_columns` returns is of whole rings, for vacuum
  permittivity 1. The estimators in potential/definition_bem.py follow `region_solve_bytes`.

## FEM-BEM exterior (`bem_coupling.py`; runtime: bem_exterior of physics/potential and the magnetic types)
- Axisymmetric (r, z) (`exterior_surface(axisymmetric=True)`, ring panels): the 3D formulation on rings, W by Maue
  with the cosine kernel (a second Galerkin pass per set), the block divided by RING_ANGLE (per radian like the FEM's
  x r integrals; `ExteriorBlock.axisymmetric`, set_exterior_block refuses a mismatch). x_lo on the axis (`on_axis`)
  is neither a side nor a plane: callers leave it out of both; planes z = const only.
- A_phi of ring currents (`exterior_surface(axisymmetric=True, vector_potential=True)`; module header): the same D from
  the pair (u, (1 / r) d(r u)/dn), so the FEM side must be the curl form of A_phi, not a scalar Laplacian; V takes the
  cosine kernel f1 and W the plain mean (swapped against the scalar trace). Always anchored, never neutral: ring
  currents have no net-current far field, so a return distance or a gauge has no meaning there.
- Symmetric Costabel coupling: D = W + B^T V^-1 B per unit exterior coefficient, B = M / 2 - K (P0 test, P1 trial on
  the window-face trace; P2 faces split at their chord midpoints, so the hats sit on the P2 dofs: a variational
  crime). The block is SPD (3D) / PSD with D 1 = 0 projected (planar 2D zero net flux gauge, V shifted by ln R0 of
  every image set: the gauge's V~^-1 is shift invariant). Keep any change symmetric: the direct and PCG solvers
  assume it (DiffusionDirectSolver symmetric_known).
- A net flux Q through a neutral (planar 2D) block needs no line source: load c Q e with `ExteriorBlock.equilibrium`
  e (1^T e = 1), far level u_inf = e . u + Q rho with `robin` rho (r counted in metres), outside energy c (u . D u +
  Q^2 rho) / 2 out to 1 m; exact in the Galerkin sense, so energy = load . u / 2 holds to round-off. Read by
  MagneticFEMSystem (net current); the potential types hold Q at 0. Q unknown: u = 0 at a distance R closes the block to
  D + e e^T / rho_R, rho_R = rho + 2^planes ln R / (2 pi) (MagneticFEMSystem._closed_exterior, magnetic_fields_ac).
- Window faces outside Gamma are image planes; an image set reverses its corner order for an odd count of
  reflections so its computed normal stays outward (curls, double layer); signs multiply. Two planes on one axis
  are refused (infinite images).
- FEMDiffusionSystemCommon.set_exterior_block: the block enters every assembly as the KeptTerms term 'exterior'
  (key: the assembly map / full map and the block object; a new coefficient is a new block), dense n^2 in the
  pattern sum, reduced split and factor; anchored_dofs only when block.anchors. Refused beside infinite elements,
  on interface-split trace dofs and on inactive trace dofs. Guards (max_boundary_dofs, host memory) run before any
  dense allocation; the estimators (exterior_bytes / flops) must follow steklov_unit's arrays.
- Incident potential (`exterior_incident_load`): coefficient x (D u_inc of the interpolated trace + the system's OWN
  face load of du_inc/dn per exterior face, `_outer_face_load`), never the BEM trace mass: P2 traces on split P1 hats
  would break the patch test (a homogeneous model must return u_inc exactly). u_inc must obey the image planes.
- Edge elements (`edge_flux_matrix`): int phi_i n . curl W_j of the block's hats (P2 ones on the split pieces,
  `_FACE_PIECES`: `_sides_3d` and the table share it) and Nedelec degree 1 / 2 functions, exact on flat faces; the
  exterior trace is then an unknown of its own (magnetic `edge_exterior3d.py`), not a FEM trace, so no P2 trace is
  replaced by hats there. The build order of the exterior surface must equal the Nedelec degree.

## Shape derivatives and mesh extension (`shape_derivative.py`, `mesh_extension.py`)
- `FieldElements` differentiates 1/2 int grad phi . eps grad phi with respect to the vertices of straight P1 / P2
  simplices at fixed coefficients of phi; curved edges count as straight, eps does not rotate with the element.
  `move` raises `InvertedElements` before anything is evaluated on a turned-over element.
- `MeshExtension` / `BodyTrace` are linear and built on the reference mesh; `pull_back` / `transpose` are the exact
  transposes. Vertices slide only in axis-parallel outer faces; every other outline vertex is held. Both hold factors:
  the owner calls `release`.

## Self-tests
- Most fem cases are CPU `check({})` cases with first-estimate tolerances; error = number of failed sub-checks; gmsh
  parts skip without gmsh. Shared helpers: selftests_mesh_sizes3d (.geo field trees, refusal text, ring specs; grep its
  importers) and selftests_harmonic `_checker` (SubChecks + add_bound; also reduced_harmonic, resonance_search and
  mechanics squeeze_film).
- Disc meshes come from `selftests_mesher.disc_mesh(h, ring)` / `disc_region_mesh(h)`, a module cache shared by every
  fem case: never write into their arrays; reuse existing sizes (a new h_max costs a new mesh).
- `fem_array_triangle_mesh` (model/selftests_geometry_array: an array of circles meshes to the digest of the circles
  written out) and `fem_mesher_conformity` (the MeshSpec path mesh has the digest of the raw `mesh_pslg` mesh of the
  explicit TriangleSizing: a schema default change that splits them fails `same_mesh_twice`; then pass the MeshSpec
  fields) guard build_pslg / meshing changes.
