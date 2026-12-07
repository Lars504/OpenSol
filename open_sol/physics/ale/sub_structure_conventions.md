# open_sol/physics/ale — conventions & gotchas

Sub file of the root `structure_conventions.md`. The `moving_mesh` type (ALE mesh displacement on 2D triangles):
features and settings in `definition.py`, numerics in the `solver.py` header, the coupling transforms in `coupling.py`
(the CouplingTypes and their self-tests: coupling/definitions_ale.py, coupling/selftests_ale.py).

## Layout and contracts
- The mesh never moves the shared `TriangleMesh`: consumers get `nodal_displacement()` and build their own view
  (coefficient_form_pde: `fem.coefficient_pde.DeformedMesh`). Renderers keep the reference mesh.
- Only coefficient_form_pde consumes the deformed geometry (moving_mesh_deformation); the other physics (solid,
  potential, heat) solve on the reference mesh. A new consumer needs a `set_mesh_displacement`-style hook and a
  re-assembly keyed on its geometry revision.
- The couplings are hooks (transform calls the target, returns None), not source slots: see the coupling sub file.

## Numerics
- One operator on the reference mesh (linear smoothing), factorised once at finalize; a solve only re-evaluates the
  fixed values (`_fixed_values`) and back-substitutes. A feature that changes the constraint set after finalize is
  refused. Stiffening weights are element area ratios: on a non-uniform mesh even a linear stretch is no longer
  reproduced exactly (the self-tests switch stiffening off).
- Constraint owners per unknown, later wins: default outer boundary (window outline, ring nodes, unused nodes) <
  features in spec order. mesh_slip holds only the normal component and only on outer faces; its edges also drop
  out of the default hold for the tangential component (built in finalize, before the owners), else a slip face
  stays clamped. A corner node on another default-fixed face stays held.
- Every solve checks the signed area ratio of the window elements and raises on <= 0: past MEMS pull-in the
  stationary fixed point therefore ends in an error, not a warning.
- No mesh-velocity (ALE convection) term reaches the PDE: transient PDEs on a moving mesh take u_t at fixed nodes.
