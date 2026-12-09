"""Lorentz-force totals of the 3D magnetic solvers (magnetostatics_3d tensor / tetrahedra,
magnetic_fields_transient_3d): net force F = int J x B dV and moment M = int r x (J x B) dV about the model origin of
a body (a coil winding, a solid conductor, the window), unfolded over the model mirror planes it reaches. The force
density is a polar vector whatever the plane's field parity (J and B flip together), so the image of a body under the
reflection x' = L x + t (L diagonal, t = 2 c e_axis for the plane at coordinate c) carries F' = L F and M' = det(L) L
M + t x F'; a body reaching k planes joins its 2^k - 1 images (every subset of the reflections). Two planes normal to
one axis would repeat the body without end: refused. Moment about a point p: M - p x F. numpy only."""
import itertools

import numpy as np

from ...core.constants import FACES_3D

FORCE_SUFFIXES = ('force_x', 'force_y', 'force_z', 'torque_x', 'torque_y', 'torque_z')   # scalar names per body


def reached_planes(mirror_faces, touched, window) -> list:
    """[(axis, coordinate)] of the model mirror planes (mirror_faces {face: sign}) among the outer faces `touched`;
    window: (x0, y0, z0, x1, y1, z1) [m] of the physical window. ValueError for two planes normal to one axis."""
    planes = []
    for face in FACES_3D:
        if face in mirror_faces and face in touched:
            axis = 'xyz'.index(face[0])
            planes.append((axis, float(window[axis] if face.endswith('lo') else window[axis + 3])))
    axes = [axis for axis, _ in planes]
    if len(set(axes)) != len(axes):
        raise ValueError(f"Lorentz-force totals: the body reaches both mirror planes normal to {'xyz'[axes[0]]} (an "
                         'endless row of images); keep one of them a plain boundary')
    return planes


def unfold_totals(force, moment, planes) -> tuple:
    """(F, M) (3,) float64 of a body and its images over `planes` (reached_planes)."""
    force = np.asarray(force, dtype=np.float64)
    moment = np.asarray(moment, dtype=np.float64)
    total_force, total_moment = force.copy(), moment.copy()
    for count in range(1, len(planes) + 1):
        for subset in itertools.combinations(planes, count):
            reflection = np.ones(3)
            shift = np.zeros(3)
            for axis, coordinate in subset:
                reflection[axis] = -1.0
                shift[axis] = 2.0 * coordinate
            image_force = reflection * force
            total_force += image_force
            total_moment += float(np.prod(reflection)) * reflection * moment + np.cross(shift, image_force)
    return total_force, total_moment


def rule_positions(mesh, elements, reference_points) -> np.ndarray:
    """(m, q, 3) physical points [m] of reference rule points (q, 3) on tetrahedra `elements` (affine map from node
    0)."""
    corners = mesh.points[mesh.tets[np.asarray(elements, dtype=np.int64)]]   # (m, 4, 3)
    edges = corners[:, 1:, :] - corners[:, :1, :]                            # (m, 3, 3): x_k - x_0
    return corners[:, None, 0, :] + np.einsum('qk,mkc->mqc', np.asarray(reference_points, dtype=np.float64), edges)


def force_and_moment(density, positions, weights) -> tuple:
    """(int f dV, int r x f dV) (3,) float64 of rule-point force densities f (m, q, 3) at positions (m, q, 3) with
    weights (m, q) (the rule weights times the element volumes)."""
    force = np.einsum('mqc,mq->c', density, weights)
    moment = np.einsum('mqc,mq->c', np.cross(positions, density), weights)
    return force, moment


def totals_scalars(name, force, moment) -> dict:
    """{<name>_force_x .. _torque_z: value} of FORCE_SUFFIXES."""
    return {f'{name}_{suffix}': float(value) for suffix, value in zip(FORCE_SUFFIXES, (*force, *moment))}
