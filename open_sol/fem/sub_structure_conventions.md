# open_sol/fem — conventions & gotchas

FEM on triangles and tetrahedra, boundary elements, and their shared constraints. Host numpy, scipy inside functions.
Read "Shared rules" and "Dofs and assembly" always, then the sections of your files. What a module does is in its
header; its conventions often stand in the comment block right below the imports. Module list: `structure_index.md`.

## Shared rules
- The 2D modules stay 2D (no dimension switches). Dimension-free pieces are imported by the 3D modules.
- Private helpers (`_name`) are imported across fem modules and by physics modules: grep `import .*\b_` before changing
  one.
- Reuse, never re-derive: `assembly.nodal_average` (nodal recovery), `diffusion.window_face_edges` /
  `ring_dof_locations` / `floating_region_count`, `mesher.window_inset` / `clamp_into_window`,
  `mesh3d.clamp_into_window_3d`.
- A condition on the surface of drawn objects takes its facets from `object_surfaces.py`, never from
  `ctx.boundary_edges` / `boundary_faces` alone: those include the cuts at mirror planes, the axis, periodic sides and
  absorbing layers. Exception: a term that acts only between two elements.
- `elements3d.lagrange_basis_3d` returns memoised READ-ONLY arrays: never write into a basis or gradient table.
- Axisymmetric weights differ by module: `assembly` integrates x r (per radian), `elasticity` x 2 pi r (`RING`, whole
  rings), at order m >= 1 x pi r. Code that mixes them scales the scalar matrices by RING, else it is off by 2 pi.

## Mesh data (`mesh.py`, `mesh3d.py`)
- Membership of an element in an object comes from `triangle_meshing.element_masks`, never from `region`: objects
  overlap, and region is only the LAST object holding the centroid. Tetrahedra: tags and masks both use the builder's
  mask at `inset_centroids()`, so they never disagree.
- The nodes of a tetrahedron ascend, so Nedelec dofs need no signs. Never reorder `tets` rows or their nodes: the signs
  then break without an error, in the volume and on faces.
- `TetrahedronMesh.face_tags` are the outer faces only (the PML shell's outer side). Window planes are `window_faces`.
- `replace` on a TetrahedronMesh keeps sheets, cad_volumes and midpoints; a mesh rebuilt from points / tets loses them.
  Never `replace` the points of a curved mesh: its midpoints would stay behind.
- Periodic sides of tetrahedra: the Kuhn split pairs under any grading; gmsh only with `periodic_axes`, and Lagrange
  only. Swept prisms pair Lagrange dofs on x / y / z but Nedelec dofs only on z (em_fdfd_3d refuses the rest).
- `entity_majority` runs per object of every selection: keep it one bincount, no loop over entities. Never use it bare:
  `mesh.by_entity_majority` keeps what is no misread sliver. The PML shell is one gmsh volume, so a solid that ends at
  the window goes on in it by element tags alone, however few they are.
- Only gmsh conforms to every surface. Builtin tetrahedra put flat object faces on grid planes (closer than dx / 4: one
  plane, and validate warns, `mesh_objects.loose_faces`); round and tilted ones are a staircase, whose area no element
  size corrects. What reads areas judges `object_surfaces.share_off_drawing`.

## Mesher (`mesher.py`, `boundary_layers.py`)
- The mesher is deterministic: same input, same `digest`. No self-test stores a digest, so a speed change must compare
  the digests itself.
- The size field is called for many pieces at once (`_spacings`), never per piece: a sized region costs per call and per
  outline edge.
- Coincident straight pieces (touching objects, mirror images, window sides) are sampled once (`_sample_pieces`), and
  new straight chains go through it: two samples one round-off apart put nearly coincident nodes on a line and Qhull
  drops them.
- A local Delaunay update returns the kept rows first, and `_RefineState` carries their values. A new per-triangle
  quantity is carried the same way or computed for all rows.
- Qhull options, a translation or the point order change call times from 0.05 s to seconds and flip co-circular ties
  (digests).
- Tried and dropped: QJ (loses triangles), scipy incremental `add_points` (2.4x slower), seed lattices and Poisson-disk
  seeds, circumcentre spacing 0.35 R (more nodes) or 0.7 R (no faster).
- Periodic sides: there is no periodic size field. With a mirror axis only the other axis is paired in the half mesh.
- Slanted cells: the shift is a property of the mesh (`periodic_shift` [m], 0 <= shift < L_x: y_hi at x is y_lo at
  x - shift, wrapped by L_x), so `bloch_masters`, `periodic_node_partners` and `pair_entities` know it. The node on the
  fold x = shift has two partners: pair edges and faces by `pair_entities` with `wrapped_node_partners`, never by the
  partners of their nodes; beyond the fold the phase is that of a2 - a1.
- Boundary layers: refinement stays out of the zone. A layered (`exempt`) segment is split only when it is no Delaunay
  edge: near a corner where rows converge it would halve down to below h_min.
- Zone triangles are never bad: quality report and size-ratio checks skip `layer_elements`. Any new constraint near a
  zone goes through `_check_zones`. gmsh refuses layers.

## gmsh (`gmsh_io.py`, `gmsh3d.py`; optional)
- gmsh is an external process: never import, link or vendor it. Numbers get into .geo / .pos only by
  `gmsh_io.geo_number`.
- The output of gmsh3d may depend only on the .geo text (the cache key, in memory and on disk). Bump
  `_MESH_CACHE_FORMAT` when cached arrays change meaning. A gmsh binary replaced at the same path needs a new process.
- Size fields have numpy twins that the estimate uses (`SizedRegion.sizes` / `surface_sizes`, `Solid.edge_distance`):
  change both.
- Many size points (> `gmsh3d.SIZE_VIEW_MIN_POINTS`) go in as one background view, never as one Ball field each (every
  size query costs O(fields)). Both follow the same ramp.
- 2D size view: a refinement smaller than a raster cell and unseen at its corners and centre is missed.
- Solids keep their own frame (`Solid.axis`): read values by `Solid.local` / `model_point`, never x / y / z by position.
- Prism loops need the same structure at both ends, so a taper that changes the topology gets no solid. Prisms are sized
  over their bounding box and have no edge sizes. The numpy `contains` samples arcs, so it differs by a sagitta.
- Tags: prism points / curves / loops take `newp` / `newc` / `newcl` (fixed tags collide with those of primitives). CAD
  imports come after every solid, so their automatic volume tags cannot take a solid's.
- CAD imports are classified on the RAW arrays (`_split_cad_copies`, `_cad_membership`) before clipping, also from the
  disk cache. The file's size and mtime stand in a .geo comment: without them an edited file hits the cached mesh.
- Sheets (`sheets3d.py`): `sheet_faces` is the one finder and refuses a sheet the faces do not cover. Users take faces
  from `TetrahedronMesh.sheets` by kind, never by searching planes. A new kind joins `core.constants.SHEET_KINDS`.
- Sheet faces have two elements: a one-sided term (impedance) must choose its side.

## Faces alone (`film_skin.py`; optional gmsh)
- `TetrahedronMesh.film_only`: one flat loose tetrahedron on each side of every triangle. Faces of the drawing:
  `drawn_faces` / `film_faces`; every other face, volume and centroid belongs to a loose element.
- gmsh lays rows only on faces with 3 or 4 sides and `Transfinite` data goes by tags: rows after BooleanFragments may
  change between the runs, rows before it may not (tags would shift).
- gmsh's middle nodes INSIDE narrow ring faces lie beside where they belong (elements fold at 10 nm rims):
  `_middles_in_rows` replaces them. Middles must lie on the shortest way between the corners, not just on the face: else the
  curvature that the film reads is off by any factor while places and areas are right.
- A coarse triangle with two edges on one round line folds: no measure of how much a face bends (`bend_size`).
- An edge line that bends unevenly (an oval) needs smaller elements at its tight ends (`_tight_ends`): else second-order
  elements meet at angles that the solid does not have, and moving vortices feel these.
- `narrow_nodes` asks for what `vortex_flow_charts` needs around a vortex; make only the largest flagged elements finer
  (`_finer`), refining all of them makes five times the triangles.
- `film_edges.refine_edges` cuts the finished triangles beside sharp edges, before `skin_mesh`. New middle nodes come
  from the bent parent, so the faces stay as they were; new nodes on both sides of a side must be the same ones.

## Elements and geometry (`elements.py`, `elements3d.py`)
- Geometry order: 1 = affine (the domain is the node polygon), 2 = P2 map on elements with a curved edge. Defaults:
  `lagrange_dofs` P1 -> 1, P0 / P2 -> 2; `nedelec_dofs`: the degree.
- P2 on curved elements reproduces linear fields exactly, quadratic ones not.
- `nedelec_basis` (2D) applies the edge signs itself: dof maps carry none.
- `assembly._degree` stops at the largest Dunavant rule (6): an axisymmetric P2 load is not exact.

## Dofs and assembly (`dofs*.py`, `assembly*.py`, `fixed_pattern.py`)
Coefficients:
- A constant tensor goes per element (`np.broadcast_to(K, (n_elements, 2, 2))`): a bare (2, 2) array reads as
  per-element values.
- `SplitCoefficient.degree` is honoured by the 2D stiffness and `nedelec_blocks_3d`. The 3D Lagrange assemblers refuse
  it: they take one `degree=` per call. The other Nedelec block functions take no SplitCoefficient.
- `nedelec_off_diagonal_blocks_3d`: the axial part is antisymmetric (row = test, column = trial), so transposing it
  reverses g. Blocks come in the order of `elements`.
- `nedelec_curl_tangent_blocks_3d` (Newton tangents) is affine only and raises on a curved mesh.

Speed:
- Element blocks are batched matmuls. Coefficients and rules broadcast, never materialised per (element, point).
- Mesh-constant integrals are kept read-only per dof map (`assembly._cached`, `DofMap.edge_quadrature`,
  `DofMap3D.face_quadrature`), so a repeated term pays only its coefficient.
- `congruence(T, A)` replaces `T.T @ A @ T` for electrode / dof maps (two sparse products otherwise).
- Point values (`rule_values_3d`) contract with the REFERENCE basis first and map the result: forming the physical P2
  basis cost 6x. Thin products use einsum, not BLAS: a threaded BLAS spins on them (10x slower on a loaded machine).
- Element orders that scatter a chunk over the whole matrix make each bincount O(nnz).
- Repeated Nedelec volume matrices go through `assemble_nedelec_parts_3d`, never whole-mesh `nedelec_blocks_3d` stacks
  (degree 2, 64k elements: 13 s and > 2 GB per call). A caller that edits blocks does it in its chunk function.
- Its slot maps follow one element list per dof map: keep part order and chunk size the same between calls. Another list
  in between restarts the count, and only `KEPT_BASE_PATTERNS` (2) patterns live per dof map.
- A new user of numba pays ~1 s for import and cache load in a cold process.

Patterns:
- Every assembly over one dof map keeps explicit zeros, so it has one CSR pattern whatever the coefficients: cuDSS plan
  reuse needs this. Never `eliminate_zeros` such an operator; sum terms by `pattern_sum` (root "Solver contract").
- `CsrAccumulator` adds batches by `+`, which drops exact zeros: not for a pattern that is refreshed in place.
- Objects of `FixedPatternCsr` / `kept_pattern` / `full()` / `reduced()` share index arrays: never sort, sum_duplicates
  or write into them. Own copies: `full(copy_pattern=True)`, `TangentAssembler3D.tangent()`.
- The reduced CSR is canonical: factor it with `factorize_host_operator(symmetric_known=True)`.

Block patterns (`FixedPatternCsr(block=3)`):
- The stiffness, `TangentAssembler3D`, K_sigma and the scalar mass of one element set share one kept base per mesh
  (elasticity3d header). Terms per element group take a `CsrAccumulator`, never `kept_pattern`: they would evict K's
  pattern.
- The slot rule stands twice, in `_block_slots` and in the CUDA scatter kernel of `DevicePatternCsr`: change both.

Device tangents (`TangentAssembler3D(device=True)`):
- The Green-Lagrange helpers take xp from their first array: keep new code there xp-generic.
- The device keeps only J^-1, |det J| and S0 rows per element. A new per-point input is expanded in `_device_geometry`
  and counted in `tangent_chunk_element_bytes`, never kept per point.
- The Newton loop reads `product` / `reduced_values`. `full()` / `reduced()` upload the host indices per call: never per
  iteration.
- A new S0 value needs a new stress object: the device keeps S0 per object.
- Curved elements are refused. The 2D TangentAssembler has no device twin.
- Element kernels (`tangent_kernel2d`, `tangent_kernel3d`): a formula change edits the CUDA source, the numba twin and
  the batched elasticity helpers together (compared by fem3d_tangent_assembler[_gpu] and the *_tangent_kernel_numba
  cases).

Bloch: `dofs.bloch_master_map(partners_of)` needs no mesh object; reuse it for a new kind of grid.

## Domain, sampling, transfers (`domain*.py`, `sampling*.py`, `field_samplers.py`, `transfer*.py`)
Reading fields:
- A physics whose `fem_field` gives node means of a field that jumps at an outline takes
  `outline_fields.OutlineFieldsMixin` (the hook is in its docstring): elements at an outline then keep their own node
  values in every number. `outline_materials` must name every material the field jumps with, else the sides stay mixed;
  a field-dependent property enters with its zero-field value, else every element is cut and the map is rebuilt.
- A continuous field that ends at the edge of its body (pressure, displacement, carriers) takes the mixin too, with `()`
  in `outline_jumps` and the empty elements as void: else its node values spill into the empty element beside the body.
- `outline_materials` gives what separates bodies. An input that is only known per element (a temperature, a painted
  modulus) steps everywhere: name it in `outline_smooth`, or its smooth part cuts the whole body.
- Tetrahedra have no copied nodes: `own_values` goes as `own=` into `evaluate_lagrange_3d` / `centroid_values_3d`. A
  new reader of a jumping 3D field passes it (or samples through the renderer), else it mixes the sides.
- Node means that leave out the empty elements already (the solids): `outline_own_walls = False`, so that a uniform body
  in a part-filled window reads as before. An element that is empty for a component then has no row of it, also
  where it is cut for a component of another region (the potential in a gap without stiffness): it reads 0.
- `dofs.with_own_nodes` copies have no mesh entity: continuous values reach them through `copy_origin`.
- Node values come from `sampling.node_values` (global ids), never from located nodes.
- The module-level caches `raster_sampler` / `locator` are for scripts and self-tests, not for Session code.
- `TetrahedronDomain.sample_centres` is read by RESULTS (summary ranges, saved cuts, run comparisons), so it never
  depends on a display setting. Finer pictures come from `cut_points` and go to `FieldData.display`.
- A line reads the solution at `line_points` of the element domain (Session.segment_profile / cut_line_profile), never
  a cut or raster. Its points on a facet go to `line_points.upper_side`; `locate()` of any other point set keeps the
  element found first, which changes with the rounding.
- `located()` / `locate()` keep a READ-ONLY points array by identity, and a sampler per dof map by identity. So callers
  keep and reuse read-only point sets, copy before they write, and a renderer keeps its DofMap.
- Point sets that never repeat (field-line stages, particle steps) take `point_locator()`: `located()` would hash each
  set and evict the Session's rasters.
- Several fields at one point set: one `field_samplers.locate_points` per geometry order, then each sampler's
  `located(...)`.
- Locate with the geometry order of the dof map.
- Triangles: on a strongly graded mesh one bucket can hold ~40 % of the elements (seconds for 10^4 points in the fine
  zone): read values from the dofs there. A point on a face of two elements may land in either.

Transfers:
- `mesh_transfer.TriangleTransfer` takes a source array as per element unless it gets its dofs: never guess by length.
- Overlaps are sampled, not clipped: a noise of ~1 / subdivisions per cell remains (exact clipping is open). Totals are
  exact.
- 3D: sub-tetrahedra have a diagonal of two edges, hence `SUBTETRAHEDRON_SPAN` 2 (~70 samples per covered cell).
- 3D: a window cell may get no sample. Tensor -> tetrahedra gives it to the element at its centre, tetrahedra -> tensor
  leaves it 0.
- In the build, locators come from the domains' `point_locator()`, never one per call.
- `material_transfer.material_transfer` is the only transfer that never mixes materials: use it for fields that jump at
  interfaces. Targets it cannot serve come back in `missing`: the caller must refuse or name them.

## Scalar diffusion (`diffusion.py`; also the shared part of `diffusion3d.py`)
Conditions and assembly:
- Changes for both dimensions go into `FEMDiffusionSystemCommon` / `FEMDiffusionPhysicsCommon`.
- Only a new condition kind, Robin h, held region, loss or material re-assembles. Dirichlet and Robin-external values
  refresh the lift, Neumann values are read at every solve: a transient with fixed dt factors once.
- Elements that store or lose but do not conduct (`IdleElements`) never enter the consistent matrices, which would ask
  M du/dt = 0 of their rows: their storage, loss and source are diagonal shares per dof, none on a dof that a
  conducting element holds (that dof keeps the conductor's balance exact). A caller that prices storage or reads the
  capacity uses `storage_masses`.
- Outer faces act on the WINDOW EDGE, not on the mesh's outer tags. The harmonic systems do the opposite.
- A flux on an object outline is a line source that feeds both sides (tensor grids: the perimeter cells inside).
- Axisymmetric integrals, reactions and fluxes are per radian; point sources are whole-ring totals. Physics multiply
  held fluxes by 2 pi.
- `face_flux(face)` counts only the dofs its condition won, `inward_flux(edges, condition)` every dof of the edges.
- `add_fixed_dofs` / `set_fixed_dofs` take FULL-mesh ids. A set takes a new sequence and wins shared dofs.
- `gradient_load` works on the elements of the LAST assembly and knows no infinite-element stretch: callers refuse
  fluxes in the layer. A flux per element or, on quadratic elements, at the element corners (`corner_fields.py`).
- `extra_operator` must have zero row sums, since it anchors nothing. When it is nonsymmetric, the owner clears
  symmetric_known / positive_definite and uses a general LU.
- `set_unsymmetric(flag)` comes before the assembly (Hall conductivity). The estimators and the solve method take
  `unsymmetric=` in the same edit.

Solves and state:
- Lumped capacity is for order 1 only: P2 row sums are <= 0.
- `extra_load` and `row_sum_masses` use the FULL numbering. `free_ids` / `fixed_ids` / `reduced_residual` /
  `solve_change` / `set_free_values` use the unreduced free numbering.
- An owner with its own iteration (heat with latent heat) calls `assembled_load`, `keep_load`, `reduced_residual` and
  `solve_change`, then `set_free_values`. The next plain solve factorises again by itself.
- Extra solves that must leave no trace are bracketed by `solve_state` / `restore_solve_state`. A new attribute that a
  solve or a constants refresh writes joins it.
- An iterative solve starts at the last solution and keeps its rounding. After a probe of another size (1 V beside 1 nV)
  put the start back (`_solution`; cells: `unknown`): restoring `values` is not enough.
- `_factorize` releases a pcg operator before the new copy, so the estimate books no second CSR.

Periodic and electrode ties (`add_periodic_pairs`, full-mesh ids):
- 2D restricts the classes to each active map. In 3D a class whose ROOT is inactive raises.
- `reduced_index(full ids)` is the factorised row of a dof (its class root): an electrode's charge load and potential
  sit there. `reduced_residual` does not fit a reduction.
- `_check_anchors` labels the regions of P^T K P itself, since ties may join regions.

Diffusion systems on a moving mesh (`set_mesh_displacement` -> `set_geometry(view)`):
- 2D keeps `full` / `element_map` on the reference mesh and builds the assembly map on the view. 3D swaps `full` itself;
  `reference_full` keeps the shell locations.
- What is cached per dof map or as a KeptTerms entry follows the geometry. What is cached on the system must be dropped
  in `set_geometry`.
- Probes and the 2D error indicators stay on the reference geometry; on tetrahedra the scalar one follows the mesh of
  the solve.

Estimates and solve method:
- Entries per row come from `lagrange_entries_per_dof`, never a constant. Times take `fem_time_system` (real unknowns),
  never "equivalent cells": LU costs grow as n^1.5 / n^2.
- `cudss_diffusion_estimate(symmetric_known=)` follows the system it books (False for MagneticFEMSystem): a new owner
  that vouches for symmetry sets both in the same edit.
- `diffusion_solve_method` sorts estimate items by convention (`diffusion_item_groups`): a host temporary ends its label
  with '(transient)', a solver array is a `solver_item('linear', ...)`, a re-assembly copy sits in `FEM_REFACTOR_PHASE`.
  An item that breaks this is shown in the wrong step.
- Every feature that adds a term to the matrix must show in the taught equations (`DiffusionWords`): a volumetric loss
  sets `loss`, `loss_text` and `loss_drive`. A new boundary condition or discretisation changes `diffusion_teaching`.
  Pass `axisymmetric` on (element integrals carry r, per radian); `ring_curl` is the A_phi form of `magnetostatics.py`.
- Open: the cuDSS first-plan peak (~39 B per entry) was measured before symmetry was vouched for.

## Factor entry count (`dissection.py`)
- The count bounds a good ordering from above and fits nothing. Below cudss_lu_entries / eigen_lu_entries of
  summary.json it means that cuDSS orders worse.
- Cut at the elements wholly above the plane, never by centroid: a centroid cut tears swept prism columns (1.56x the
  entries).
- Weigh every cut position of every axis, not the middle or the longest axis: a perforated slab has its thin places
  between the holes (a middle cut counted 2.9x PARDISO's own entries there, the chosen one 1.25x).
- "Wholly above" is judged by the element's vertices (`element_lowest`), never by clique points inside it (1.77x). A
  clique cover whose points are not the vertices passes `element_lowest`.
- Check a change of the cut rule with `tools_profilers/memory_profilers/dissection_vs_cudss.py`.
- `estimate.dissection` is None on an unbuilt mesh: ask `direct_estimates.mesh_factor_entries`, which then counts on a
  square / cube of the vertices, an upper figure.
- One `MeshDissection` per mesh (`mesh.dissection`), so a count serves the build, its checks and the GUI. An estimate
  may hold a `CountedPairs`, which never counts (the document's thread; large triangle meshes): `count` may be None
  there, so keep a figure for that case.
- A count on triangles can take longer than the factorisation: `estimates._memory_stages` first takes
  `direct_estimates.triangle_factor_bound` and counts only when that does not fit easily. Code that estimates memory for
  something else than the memory check passes `meshing.with_known_fills(meshes)`. Item labels say 'counted fill' /
  'factor': `MemoryEstimate.with_bounded_fill` turns them into 'upper bound of the fill'.
- The count's order is the one SuperLU gets (`expect_order`). Clique kinds ('penalty', 'lagrange+nedelec'), `part=` and
  `periodic=` (`definition_periodic.closed_axes`) of estimate and solver must match: on triangles below
  `order_pays` only an order that was counted is used, anything else falls back to minimum degree without a message.
- An operator that lives on a part of the mesh passes `part=` to `mesh_factor_entries`
  (`definition_helpers.material_part` / `entity_part`): the share of the whole mesh's count is far too much for a thin
  solid in air. The key names selections only; `model.meshing.part_elements` turns it into elements by the builder's
  paint rules.

## Error indicators (`indicators.py`, `indicators3d.py`)
- `edge_sides`, `add_edge_terms`, `lagrange_at` and `nedelec_at` are shared by em, magnetic, membrane and the solids: a
  change of side, normal or edge sign touches all of them.
- `diffusion_indicator` serves triangles and tetrahedra: the physics in it is written once on facets, what differs
  (rules, maps, hat functions) sits in `TriangleView` and `indicators3d.TetrahedronView`.
- It knows c grad u, the volume source and the conditions of the system. A new load, flux, tie or boundary block of heat
  / potential joins its arguments or `_untested_facets`, else its flux jump reads as an error.
- Magnetostatics, moisture and migration on tetrahedra have no `error_indicator`.
- Where dofs are doubled (interface layers, cracks) use `split_sides(sides, cut)`, else the jump between the two bodies
  counts as an error.

## Tetrahedra (`assembly3d.py`, `sampling3d.py`)
- Every face operator, also one that couples two maps, uses the pair `_face_basis` + `DofMap3D.face_local_dofs`
  (ascending face nodes, then edges ab, ac, bc), never element-local traces.
- physics/mechanics/safe_modes3d reads `_face_basis`, `_face_basis_derivatives` and `FaceSet.gradients[:, 1:3]`: a
  change there trips its section-mass check.
- Face stiffness (surface gradient) assumes affine faces.

## Nedelec surface terms on tetrahedra (`nedelec_faces3d.py`; ports, impedance, ABC)
- Traces use face data only. Every face-local sign is +1 because nodes ascend. The owner element decides only the
  normal's side and the materials.
- Integrals with a normal inside take `point_normals(degree)`, never `normals[:, None]` (`normals` is the chord normal).
  Code that uses `_trace_coefficients`, `gradients` or `areas` directly is flat-only and refuses `FaceSet.curved`.
- Face coefficients here are a number, one value per FaceSet ROW or a callable, never a per-mesh-face array as in
  assembly3d.
- 'cross' loads and overlaps depend on the normal out of the owner, 'tangential' ones do not. Overlaps are unconjugated.
- Add the tangential mass by `pattern_sum`, never `+`: its explicit zeros lie inside the volume pattern.
- Port map (`PortFace`): never rotate or re-order the triangles of `PortFace.mesh` or renumber its nodes. Only this
  order makes the 2D -> 3D dof map a signed permutation.
- The port map relies on the degree-2 interior functions of `elements` and the id layout of `dofs`. Maps on an element
  subset go through `trace_coefficients` / `mode_coefficients`, never by position.
- The port frame (u, v, d) is right-handed and exp(-j beta z) travels +d: a port whose inside is -d launches its mode
  along -d.
- Where the port plane crosses the PML shell, fem_modes' ring needs matching cpml faces.
- `normal_curl_blocks` is for flat faces and fits any dof map of the degree. On a split map the caller picks the side.

## Curved tetrahedra (`curved3d.py`; the Nedelec path and the quadratic solid)
Building:
- Straight meshes keep `edge_midpoints` None and with it every fast path. A copy that changes nodes or edges must drop
  or rebuild the midpoints.
- `surface_faces` / `_facets` choose what bends. Interior chords between surface nodes stay straight, else their
  elements fold. An outer face flat on an axis plane is never taken as curved: synthetic meshes need node angles off the
  axes.
- Only real faces (outer, or between two regions) hold their edges in an axis plane. A swept mesh goes on above an
  object as facets that lie flat on one by chance; holding those pulls the rim off its circle and folds elements.
- A fold depends on the bulge of an edge against the element width beyond it, not on layer thickness: smaller elements
  across the wall alone make it worse. The advice of a refusal follows the mesh kind (`advice`).
- A new surface kind gives `tolerance`, `distance`, `on_surface`, `inside` and `project(points, fixed)`.
- An element with all four nodes on one surface cannot stay valid. gmsh leaves one now and then, at sizes that change
  with its version: `_straight_slivers` keeps its edges straight, up to 1 % of the bent edges, more is refused. A plain
  Kuhn split of a ball is full of them; use the octant
  split of `ball_mesh` (selftests_curved3d).
- Nearly folded elements are kept (`mesh.thin_elements`) and judged in each build (`refuse_thin_elements`), not in
  the mesher: a reused mesh would lose the refusal.

Using:
- Lagrange maps follow the P2 geometry only as `lagrange_dofs_3d(mesh, 2, geometry_order=2)` (the solid). Heat,
  potential, the 3D indicators and dissection stay affine on a curved mesh.
- A new Lagrange integral loops over `rule_chunks_3d` (points: `point_chunks_3d`). It yields straight elements first, so
  results go to rows by the yielded chunk.
- A new Nedelec consumer of geometry branches on `mesh.edge_midpoints is not None` once per call and uses curved3d's
  maps.
- `PointLocator3D` finds the right curved element but returns its AFFINE coordinates: turn them into P2 ones first
  (`p2_located`).
- A P1 field on curved elements cannot hold a uniform strain and is refused.
- Port faces must be flat. Open: a curved edge on a port plane (a coax rim).

Box method (`voronoi3d.py`): the circumcentric dual is not the P1 stiffness. Only the sum around an interior node is
exact, not each element's share. Signs are the consumer's: Kuhn splits have no negative piece, Delaunay meshes only
non-negative summed weights inside one material.

## Scalar diffusion on tetrahedra (`diffusion3d.py`, `surface_links.py`)
Shared rules: "Scalar diffusion". 3D only:
- Full-mesh numbering throughout. A Neumann value on a two-sided interface face feeds both sides.
- A point source in an inactive element is dropped.
- `extra_terms` (name -> CSR) have no anchor check; changing one needs `operator_dirty`.
- `set_link(name, SurfaceLink)` joins facing surfaces without shared nodes. A link of zero conductance anchors nothing.
- `set_link(name, None)` announces a link whose value comes later: `assemble` raises until then, and a finalize that
  assembles asks `awaits_links` first.
- Reports read `assembled_links` (what `values` was solved with), never `links`.

## Periodic constraints (`periodic_constraints.py`, `cylinder_trace.py`, `prism_layers.py`)
- `propagate` the fixed values BEFORE `reduction(free)`.
- P^T K P is symmetric to round-off, not bitwise.
- A floating electrode on an antiperiodic cut is a zero class (held at 0): callers refuse the combination.
- A uniform field held beside tied faces is judged by `uniform_image_misfit`, the one rule for all callers.
- Nedelec pairs need the two sides triangulated as images. In Kuhn boxes a translation or a quarter turn (equal x / y
  cells) works, a half turn of a face onto itself does not. A face that is its own image raises.
- `attached` ties fresh dofs to existing classes without a new union-find. With `second` terms a dof and its sources
  must be free together or all held at 0.
- Code that reads `column` / `sign` directly misses the second terms: use restrict, restrict_absolute, prolong,
  prolongation.
- Rows of any weights (a sliding surface) are built by `interpolated_reduction`, not `attached`. Rows of tens of entries
  (degree 2) take `ProductReduction`; scipy's product alone may drop cancelling entries and cost a new symbolic
  factorisation.
- `CylinderTrace(closed=girth)` is a tube sliding along its axis; without it both height ends are free edges.
- `polar_prism_mesh` splits prisms by edge arrows, not by global node order: the global rule cannot be invariant under a
  shift on a closed ring.
- A new triangle kind of `polar_footprint` keeps one direction per 2D edge and an acyclic order per triangle, else the
  prisms stop conforming silently (interior faces become boundary faces).
- The polar mesh is invariant under one angular cell inside its last ring only, and only where the rings are
  round (`maps` make them ellipses): the box ring is not.

## Vector elasticity (`elasticity.py`, `elasticity3d.py`, `elastic_drives.py`)
- Every assembler a harmonic pencil uses takes `stretch=`. One without it leaves the PML unstretched, and it reflects.
- Point evaluations on cupy upload J^-1 and dofs per call: only self-tests use them.
- Prestress: `StressField` rows are planar (xx, yy, xy), axisymmetric (rr, zz, tt, rz), 3D (xx, yy, zz, yz, xz, xy). A
  varying callable wants `degree=`.
- Planar K_sigma never sees sigma_zz.
- 2D K and K_sigma have different patterns: use `pattern_sum` where a factor is refreshed.
- `initial_stress_force[_3d]` has the sign of the thermal load. Nonlinear reactions come from the internal force, not K
  u - f.

Elastic drives (point stress and edge traction; Brillouin):
- They take B, rows and weights from elasticity's own helpers, so they pair with K by construction: a change of the
  elasticity rows, weights or chunks moves both.
- `DrivePoints` belong to one dof map and refuse another: rebuild them after a re-assembly made a new map.
- `indicators.edge_sides` and `assembly._edge_quadrature` must keep one Gauss rule per degree: nothing checks this at
  run time.
- A stress drive on a mixed u-p solid takes `projection=` (`PressureProjection` of the solid's own B, M_p,g and free
  pressure dofs). A plain point drive excites the part of tr eps that has no bulk stiffness. Its normal rows must stay
  the rows `mixed_elasticity` sums into tr eps.

## Mixed u-p (`mixed_elasticity.py`, `mixed_elasticity3d.py`)
- B and M_p use the rules, ring weights and strain rows of the stiffness, never assembly's x r. At these rules the row
  sums B^T 1 are exact; the mechanics gauge detection and volume check (1e-9) rely on it.
- A node shared by groups carries one pressure dof per group: read it by `nodal_pressure[_3d]` or `pressure_at[_3d]`,
  never by a global id.

## Thermoviscous v-p-T (`thermoviscous.py`)
- All blocks carry whole-ring weights: the scalar K_T / M_T of assembly are scaled by RING.
- Coefficients per element are 0 off the fluid, never inf.

## Complex scalar harmonic systems (`harmonic.py`, `harmonic3d.py`, `pml.py`, `harmonic_resonances.py`)
- Unlike the diffusion systems, face conditions act on the mesh's outer tags, and the active elements are
  `set_active(mask)`.
- Edge, face and point terms are not stretched: keep Robin / Neumann boundaries and point loads out of the PML.
- Terms per frequency (`frequency_terms`, `set_frequency_load`, `set_held_offsets`) never re-assemble or change the
  pattern.
- Code outside fem uses only the public API of `HarmonicSystemBase`. `load_vector`, `operator` and `reactions` hold the
  pencil terms only.
- Real stays real: a pencil without PML, complex coefficient or damping factors real. A new factor path reads the parts,
  since `pencil.reduced(omega)` / `operator(omega)` are complex copies. Estimators book complex only for what makes it
  complex.
- `_physical_values` (Hermite slopes of a line) applies in every write: never scale values after a solve.
- Resonances: the complex64 basis is only for a complex symmetric cuDSS factor, whose values are then polished by a
  float64 Rayleigh quotient. A general pencil (Bloch) has no such quotient and keeps complex128. The membrane estimate
  mirrors both.

- A buckled mode is judged by its strain energy Re(u^H K u) < 0, never by omega alone (Q < 1/2 also has Re omega^2 < 0).
  K must be the structure's own: with frozen frequency terms in the pencil pass `strain=`. A physics that knows its
  compressive part passes `buckling_cause=`; mechanics `modal.py` uses the same helpers.

## Reduced sweeps (`reduced_harmonic.py`, `reduced_bordered.py`, `reduced_outputs.py`)
- Loads and held values per frequency go in as `plan_reduced(extra_loads=, held_offsets_of=)`.
- A `vector_of` must not change while the model lives: a changed background needs a new plan. Nothing checks this.
- `BorderedHarmonicModel`: the caller scales rows and columns first. Fluid and solid unknowns differ by many orders, and
  an unscaled residual watches one of them. It also has to solve `direct_omegas` itself.
- A small residual does not make a small output right (sound behind a wall of 80 dB): name such outputs in
  `FrequencyState.ports`.

## Squeeze film and gas films (`squeeze_film.py`, `gas_film.py`)
- A shape that is not the film's own full coefficients goes through the volume source on the ACTIVE dof map, never the
  full one: the support of a boundary dof outside the film would count.
- An incompressible film factors its K alone (real), never `operator(0.0)` (a complex copy).
- Solids take `SqueezeFilm.pressure_blocks` (tetrahedra) or `film_integrals.line_film_blocks` (edges of triangles).

## Line elements (`line_fem.py`) and piezoelectric blocks (`piezo2d.py`)
- Hermite w and w' rows differ by ~1 / h^2 in SI. `band_solve` / `line_eigenpairs` equilibrate; other direct solves
  should too.
- `band_solve` factorises per call: sweeps use the role's `factorize_host`.
- Columns of e follow the StressField rows. u sits on the solid map, phi on the full map.

## Total-Lagrangian kernels (`finite_strain.py`, `finite_strain3d.py`; mechanics nonlinear_solid*)
- 2D rows are (F_xx, F_xy, F_yx, F_yy, F_zz), 3D rows F_iJ at 3 i + J. The material models take and return this order. A
  new kinematic term edits `_operator` and `deformation` together.
- Points are numbered group by group, so the history arrays of a material belong to one assembler: rebuild both
  together.
- Extra groups (contact, layers) come after the element groups. Their dofs must lie on solid elements.
  `coupling_groups=True` lets a group join dofs that share no element.
- After `set_extra_groups` rebuild all that was computed on the old pattern: K, mass, damping, solver analyses.
- 3D multiplies only the lower column groups: A must be symmetric. Straight elements only.

## Coefficient-form spaces (`coefficient_pde.py`; runtime physics/pde)
- Assemble chunk by chunk, never the whole mesh at once.
- `DeformedMesh` is an immutable view and the geometry cache is keyed by it: make a new view per displacement.
- `BoundaryTrace` sorts and de-duplicates its entities: index by `trace.entities`, not by the caller's order.

## Infinite elements (`infinite_elements.py`)
The map:
- The Jacobian is singular ON the outer surface: evaluate at rule points only, never at nodes there. Layer elements take
  `quadrature_degree`.
- Radial kinds need the inner nodes on a circle / sphere (1e-6). Overridden, the stretch starts at the largest inner
  radius.
- For scalar unknowns the layer carries the stiffness only: loss, capacity and sources there raise, since they would
  need another factor. The Nedelec mass term has its own (`InfiniteElementMap.vector_mass_coefficient`).
- A Nedelec unknown in the layer is the pullback F^T A': its B is det F F^-1 B'.
- Beside periodic or sector ties the stretch must commute with the symmetry (`InfiniteElementMap.check_symmetry`), else
  tied dofs see different exteriors. potential keeps its own copy (`check_stretch_periodic`).
- Planar 2D: never hold a net line charge with the outer surface at infinity (ln r diverges). A monopole needs
  pole_distance > thickness with a held value, or a held electrode that takes the charge.

In the diffusion systems (`FEMDiffusionSystemCommon.set_infinite_elements`):
- The outer surface is held at 0 (`layer_outer_surface`, shared with the complex AC solver). Mirror planes that cross
  the layer stay free.
- The caller refuses outlines, held bodies and Neumann / Robin terms inside the layer.
- `infinity_reaction()` sums the dofs its two conditions still own: a later condition takes shared dofs away. Keep
  `_infinite_conditions` in step when the holds change.

Rectangular cells (`tensor_layer_stretch`, `TensorInfiniteLayer`): the same map as half-cell ratios and face-area
factors.
- Owners bind it again after every prepare, zero their derived fields in the layer (`zero_fields`) and route face
  conditions through `checked_face_bc`.
- The outermost half face takes the profile-weighted area: the plain integral of g diverges at the pole.
- It needs ~10 cells across the layer for a 2D dipole tail; with 1-2 cells the exterior is too stiff.

## Interface layers (`interface_layers.py`; thin films, contact resistances)
Split maps:
- Copies are numbered after all mesh entities. Entity lookups (`edge_dofs`, `node_dofs`, `face_dofs`) return every side,
  element lookups (`element_dofs`, `face_local_dofs(faces, elements)`) the element's own side. Code that reads by entity
  must decide which it wants (held regions: `held_side_dofs`).
- Elements outside the split set keep the originals. A one-sided term beside an unsolved region takes the set's element:
  3D `face_local_dofs` without `elements`, 2D `split_side_elements`.
- `node_values` shows the first side.
- The split groups on a fixed element set chosen at setup, not on the active set of each assembly. An end that only the
  active set separates stays shared (a local error).

Nedelec splits:
- They count DOFS, not entities (`n_entities` = the unsplit n_dofs).
- A two-sided face term builds one FaceSet per side.
- Single-valued data on such a map (applied A0, T) needs its copies filled from the originals.
- `interface_coupling_matrix` stays Lagrange-only.

Diffusion systems (`add_interface_layer(facets, h, elements)`):
- Call it before the first assembly (it raises after). `full` and `values` are replaced: keep no reference across it.
- Full ids taken before the split name the first side.
- The kept term reuses a callable h while it is the same object: tell a change by `set_interface_coefficient`.
- Order: periodic ties before the layer and not reaching it, electrode ties after it.

Electrode sides (`add_interface_layer(..., electrodes)`):
- Their copies belong to NO element. A dof set taken from `element_dofs` misses them: held or tied regions use
  `held_region_dofs`, a compressed or active map must keep them.
- `edge_dofs` / `face_dofs` return only the copies on such a facet; the element side is `facet_trace_dofs`.
- The film anchors its region (`_film_anchors`).

## Shells (`surface_stiffness.py`; thin conducting shells)
- A facet reads the traces of its solved elements, or of one carrier element when none is solved. Two sides on doubled
  dofs take the film form, no refusal.
- 2D: carriers join the assembly map. Their unused dofs are held with sequence 0, they read value and gradient 0, and
  edge conditions on their edges now act.
- 3D: a Dirichlet face also holds the shell dofs on it that have no active element.
- `shell_parts(handle)` reads the last assembly's map and does not check whether it is outdated.
- `_shell` / `_extend_into_shell` in diffusion3d mean the PML shell, not these.

## Laplace boundary elements (`bem_laplace.py`, `bem_hmatrix.py`, `bem_forces.py`; runtime electrostatics_bem)
Dense kernels:
- `galerkin_lower` fills only the LOWER triangle and `cholesky_columns` factors it in place: never symmetrise or copy it
  (one n x n float64 is the memory budget).
- One function per tier rule: `_tier_values` (pairs), `_point_pair_integrals` (points). Dense blocks, H-matrix, point
  sums and forces share them. Never give one its own quadrature, else near field and dense matrix disagree.
- TOUCH / NEAR / FAR_FACTOR, RULE_POINTS, RING_RULE_POINTS, LEAF_SIZE, ETA and ACA_BATCH_VALUES are imported by the
  estimators in potential/definition_bem.py: a change moves both.
- 2D kernels: R0 must span the images too when all planes are even (`log_capacity_radius(panels, images)`).
- P1 traces: normals follow the corner order (2D: the LEFT normal of c0 -> c1).

Ring panels (axisymmetric):
- Every dispatch goes through `_pair_kernel` / `_point_kernel` / `_radial_weights`: a new tier must handle rings there.
  The self pair uses `ring_integrals`, never the planar closed form.
- `measure` is the ring's area: per-length quantities take `diameter`, per-corner weights `corner_moments`, not measure
  / 2.
- Images only in planes z = const.
- `cosine=True` (Maue, A_phi) is for `galerkin_rows` only, not for the H-matrix or electrostatics_bem.
- The A_phi trace is linear in r u, not in u. Its far pairs need `axis_moments`: the centroid rule misses f1 ~ r at the
  axis at any distance.
- Known limit: the scalar ring field keeps a ln rho / r term integrated by Gauss. A tighter field needs its subtraction,
  not a finer rule.

H-matrix (method 'aca'; the FEM-BEM exterior stays dense):
- Each block is stored once, with the LATER cluster as rows, and used with its transpose. A new block kind keeps this:
  CG and the block Cholesky need exact symmetry.
- ACA runs in lockstep over batches: a Python loop per block costs more than the arithmetic at 1e5 panels.
- Admissibility tests boxes of the corners, not of the centroids. For points it needs a positive distance, else a point
  is admissible inside a panel box.
- `_aca_lockstep` zero-fills columns past a block's rank; `point_sums_hmatrix` relies on it. Its first pivot is a
  potential row: a field row may vanish.
- `aca_rank_model` ignores the recompression, so far-memory estimates are upper bounds (30-50 % saving expected).

Forces: the caller leaves the body's own panels out (`outside_panels`), since there is no self tier. The value taken off
a near pair is the one `point_sums` gave (`_listed_point_values`).

## Dielectric regions (`bem_regions.py`; electrostatics_bem with dielectrics 'materials')
- Keep the symmetric multi-region form. Never replace it by a single layer of the total charge with the normal-jump
  condition: that is unsymmetric and loses accuracy like the permittivity ratio.
- Constants are projected out of a bounded region only without an odd / grounded plane.
- Dofs are numbered from the mesh topology (`lattice_ids`), never by coordinates.
- Blocks are per radian, but what `dielectric_columns` returns is of whole rings, for vacuum permittivity 1.
- The estimators follow `region_solve_bytes`.

## FEM-BEM exterior (`bem_coupling.py`; runtime bem_exterior of potential and the magnetic types)
- D = W + B^T V^-1 B is symmetric, and the direct and PCG solvers assume it: keep any change symmetric.
- Axisymmetric blocks are per radian. x_lo on the axis is neither a side nor a plane: callers leave it out of both.
- A_phi of ring currents: the FEM side must be the curl form of A_phi, not a scalar Laplacian. The block is always
  anchored, so a return distance or gauge has no meaning.
- Net flux Q through a neutral (planar 2D) block: load c Q e with `equilibrium` e, never a line source. Unknown Q closes
  the block at a return distance R (`MagneticFEMSystem._closed_exterior`). The potential types hold Q at 0.
- `set_exterior_block`: a new coefficient is a new block. The guards run before any dense allocation.
- `exterior_bytes` / `exterior_flops` must follow the arrays of `steklov_unit`.
- The incident load uses the system's OWN face load (`_outer_face_load`), never the BEM trace mass: P2 traces on split
  P1 hats would break the patch test. u_inc must obey the image planes.
- `edge_flux_matrix`: the order of the exterior surface must equal the Nedelec degree. The exterior trace is an unknown
  of its own.
- An odd number of reflections reverses the corner order of an image, so its normal stays outward.
- `surface_triangles.py` is the one face splitter for every BEM. `surface_mesh.py` is unrelated.

## Shape derivatives and mesh extension (`shape_derivative.py`, `mesh_extension.py`)
- Curved edges count as straight, and eps does not rotate with the element.
- `pull_back` / `transpose` are the exact transposes of the linear maps: change them together.
- Vertices slide only in axis-parallel outer faces; every other outline vertex is held.
- Both classes hold factors: the owner calls `release`.

## Self-tests
- A new case list joins `selftests.FEM_SELFTEST_CASES`. Parts that need gmsh skip without it.
- Disc meshes come from `selftests_mesher.disc_mesh` / `disc_region_mesh`, a shared cache: never write into their
  arrays, and reuse existing sizes.
- `fem_mesher_conformity` compares the MeshSpec mesh with an explicit TriangleSizing: when a schema default changes,
  pass the new fields there.
- Self-tests that clear the gmsh memory cache count `gmsh_run_count()`.
