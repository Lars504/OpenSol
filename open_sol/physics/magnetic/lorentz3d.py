"""Lorentz-force totals of the 3D magnetic solvers (magnetostatics_3d tensor / tetrahedra,
magnetic_fields_transient_3d): net force F = int J x B dV and moment M = int r x (J x B) dV about the model origin of
a body (a coil winding, a solid conductor, the window), unfolded over the model mirror planes it reaches
(core.body_totals: FORCE_SUFFIXES, reached_planes, unfold_totals, totals_scalars, the image rule). Here only the
rule-point positions on tetrahedra. numpy only."""
import numpy as np


def rule_positions(mesh, elements, reference_points) -> np.ndarray:
    """(m, q, 3) physical points [m] of reference rule points (q, 3) on tetrahedra `elements` (affine map from node
    0)."""
    corners = mesh.points[mesh.tets[np.asarray(elements, dtype=np.int64)]]   # (m, 4, 3)
    edges = corners[:, 1:, :] - corners[:, :1, :]                            # (m, 3, 3): x_k - x_0
    return corners[:, None, 0, :] + np.einsum('qk,mkc->mqc', np.asarray(reference_points, dtype=np.float64), edges)
