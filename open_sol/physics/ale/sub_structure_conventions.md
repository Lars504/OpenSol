# open_sol/physics/ale — conventions & gotchas

Read the first section always. Root rules: structure_conventions.md. The `moving_mesh` type (mesh displacement on
triangles and tetrahedra): settings in `definition.py`, numerics in the header of `solver.py`, transforms of the
couplings in `coupling.py`, their types in coupling/definitions_ale.py.

## Contracts with the consumers
- Never move the shared `TriangleMesh` / `TetrahedronMesh`: consumers take `nodal_displacement()` and build their own
  view (`fem.coefficient_pde.DeformedMesh`). Renderers keep the reference mesh.
- A new consumer needs a `set_mesh_displacement` hook and a re-assembly keyed on the geometry. It exists in the pde
  types, in `FEMDiffusionPhysicsCommon` (electrostatics, electric_currents, heat) and in
  `potential/moving_geometry.MovingMeshHost` (electric_currents_ac / _transient).
- Solids stay Lagrangian on the reference mesh. pressure_acoustics has no hook: its frequency-domain stages and the
  acoustic system would all need it.
- In transient runs the consumers differ: the pde types add the mesh-velocity term, heat raises when the mesh moves
  after its first step, electric_currents_transient conserves the charge of its nodes and is the only target with an
  initial transfer. The other potential types are quasi-static.
- z names (dz, coupled_z, mesh_displacement_z) are 3D only. `prescribed_deformation` defaults dz to coupled_z, so 2D
  code accepts exactly that default as 0 (`_PLANAR_DZ`).

## Electrostatic force (`coupling.ElectrostaticForceTraction`)
- `_triangle_edge_field` / `_tetrahedron_face_field` return normals into the field element, which already is outward
  for the solid. A second flip gives the right size with the wrong sign. MaxwellStressTraction's `boundary_field`
  normals point the other way, out of the PDE domain.
- With a dynamic solid the coupling is staggered: the force lags the motion by one step, which damps or drives the
  vibration to first order in the step. The solid's electrostatic_transducer feature iterates each step and also covers
  modes, frequency response and pull-in.

## Numerics (`solver.py`)
- One operator on the reference mesh, factorised once at finalize; a solve only evaluates the fixed values. A feature
  that changes the constraint set later is refused.
- Owners per unknown, later wins: the default outer hold, then the features in spec order.
- The facets of mesh_slip drop out of the default hold for the tangential components before the owners are built, else
  the slip face stays clamped. A corner node on another held face stays held.
- With stiffening even a linear stretch is not exact on a non-uniform mesh: self-tests of exactness switch it off.
- Past pull-in the stationary fixed point ends in an error: every solve raises on an inverted element.
