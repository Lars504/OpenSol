# open_sol/physics/ale — conventions & gotchas

Sub file of the root `structure_conventions.md`. The `moving_mesh` type (ALE mesh displacement on 2D triangles and 3D
tetrahedra): features and settings in `definition.py`, numerics in the `solver.py` header, the coupling transforms in
`coupling.py` (the CouplingTypes and their self-tests: coupling/definitions_ale.py, coupling/selftests_ale.py).

## Layout and contracts
- The mesh never moves the shared `TriangleMesh` / `TetrahedronMesh`: consumers get `nodal_displacement()` and build
  their own view (`fem.coefficient_pde.DeformedMesh`). Renderers keep the reference mesh.
- Deformed-geometry consumers (moving_mesh_deformation targets): coefficient_form_pde, general_form_pde and
  weak_form_pde (one solver class tree: own view and geometry revision) and the FEM diffusion physics through `FEMDiffusionPhysicsCommon.set_mesh_displacement` (electrostatics,
  electric_currents, heat on triangles / tetrahedra; fem sub file); electric_currents_ac / _transient through
  `potential/moving_geometry.MovingMeshHost` (potential sub file). The solids stay Lagrangian on the reference mesh
  (small displacement). A new consumer needs a `set_mesh_displacement` hook and a re-assembly keyed on the geometry;
  pressure_acoustics has none (frequency-domain stages and the acoustic system would all need it).
- Transient consumers: the three PDE types add the ALE mesh-velocity term (pde sub file); transient heat raises
  when the mesh moves after its first step (`_before_mesh_motion`); electric_currents_transient conserves the charge
  of its nodes (potential sub file; the only target with an initial transfer); the other potential physics are
  quasi-static.
- The couplings are hooks (transform calls the target, returns None), not source slots: see the coupling sub file.
- Dimension: 2D / 3D vocabularies in `fields.py` (`field_infos(dimension)`); the type declares the union as
  output_fields. z names (dz, coupled_z, mesh_displacement_z, volume ratio) are 3D only and refused in 2D models.
- Electrostatic force (`ElectrostaticForceTraction`): interface = facets between the solid's `solid_elements` (window
  only) and solved non-solid elements; E from the field-side element on the system's current geometry, D from the
  physics' `operator_tensor()` (eps0 eps_dc). Per facet: total force / reference measure as a uniform traction. The
  facet set is re-found when either mask changes. The facet helpers (`_triangle_edge_field`, `_tetrahedron_face_field`)
  return normals into the field element, which is already the solid's outward normal: a second flip pushes the plate
  away (right size, wrong sign); MaxwellStressTraction's `boundary_field` normals point out of the PDE domain instead.
- prescribed_deformation defaults dz to coupled_z: 2D validation and the applies accept it as 0 (`_PLANAR_DZ`), else
  every 2D model with the default would be refused.

## Numerics
- One operator on the reference mesh (linear smoothing), factorised once at finalize; a solve only re-evaluates the
  fixed values (`_fixed_values`) and back-substitutes. A feature that changes the constraint set after finalize is
  refused. Stiffening weights are element measure ratios: on a non-uniform mesh even a linear stretch is no longer
  reproduced exactly (the self-tests switch stiffening off).
- Estimates: one factorisation at the build, per solve only the fixed values and a back-substitution
  (`definition._time_estimate`), priced on `_free_unknowns` (the default outer hold taken out).
- Constraint owners per unknown, later wins: default outer boundary (window outline / faces, ring nodes, unused
  nodes) < features in spec order. mesh_slip holds only the normal component and only on outer faces; its facets also
  drop out of the default hold for the tangential components (built in finalize, before the owners), else a slip face
  stays clamped. A corner node on another default-fixed face stays held.
- Every solve checks the signed measure ratio (area / volume) of the window elements and raises on <= 0: past MEMS
  pull-in the stationary fixed point therefore ends in an error, not a warning.
- Electrostatics + electrostatic_solid_force with a dynamic solid is staggered: the force lags the motion by one step,
  which damps or drives the vibration to first order in the step. The solid's electrostatic_transducer feature
  (mechanics sub file) iterates each step and also covers modes, frequency response and pull-in.
- 3D probes interpolate the P1 displacement at the located point (fixed element and reference coordinates).
