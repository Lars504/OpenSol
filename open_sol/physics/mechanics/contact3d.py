"""Rigid-plane contact of the 3D nonlinear solid (nonlinear_solid3d.py), optionally with Coulomb friction, and the
vector return map both 3D contacts use (coulomb_return_3d): contact.RigidPlaneContact on the outer faces of a
tetrahedron mesh, one contact point per face node (P1 corners; P2 corners and edge nodes) with lumped area weights, the
plane through a point with an outward unit normal (towards the solid), moved by motion(t) -> (dx, dy, dz) [m]. Gap,
penalty / augmented-Lagrangian pressure, rounds and accept are the 2D class's contact protocol (dimension-free planes;
disc / bore shapes are refused there for 3D normals); the binding, the friction terms and the result row are 3D. Between
two deformable bodies: contact_pair3d.py. Host numpy."""
# Lumped weights per face (area A): P1 A / 3 per corner; P2 A / 12 per corner and A / 4 per edge node (the consistent
# int N_a dA would give the P2 corners 0: inert corners leave the contact front unconstrained, as the 2D header notes
# for Gauss points). eps per node = penalty_factor x E_max / h, h the mean over the contact faces at the node of the
# face size sqrt(4 A / sqrt 3) (the side of the equilateral triangle of area A). Points are the full-mesh dof ids of the
# face nodes (the 3D solid's state is on the full map); faces with no solid element are dropped (their dofs are outside
# the tangent pattern). The face blocks (k, 3 r, 3 r) are an extra group of fem.finite_strain3d's pattern (scalar dofs
# `local`, block 3). pressure_max: the corner pressure recovered from the nodal forces, (f_v + 1/2 sum of the forces at
# the edge nodes of the contact edges at v) / (sum of A / 3 of the contact faces at v) (P1: f_v / sum A / 3), so the P2
# corner / edge-node split of the lumping does not show as a pressure oscillation (a converged augmented-Lagrangian
# P2 patch carries a uniform pressure on its edge nodes alone: 4/3 p there, 0 at the corners, exact in the recovery).
# contact_area: the lumped weights of the active points, a corner also active where its recovered pressure is > 0.
# Friction (Laursen-Simo with the bound b = mu pbar frozen within a Newton solve, as contact.py, with vectors): slip w =
# P (y - y_n) of the position y relative to the moving plane, P = I - n n^T, y_n the committed one; q_trial = lambda_T -
# eps_T w; stick |q_trial| <= b (b > 0): q = q_trial, D = I; slip: q = b e, e = q_trial / |q_trial|, D = (b / |q_trial|)
# (I - e e^T); -dq / dw = eps_T D. The frozen bound makes q the gradient of a potential of w, so the tangent m_a [act
# eps n n^T + eps_T P D P] is exact, symmetric and positive semidefinite, slipping points included: Newton stays
# quadratic and the symmetric factorisation stays valid. The dependence of b on the pressure, whose tangent would be
# unsymmetric, is settled by the owner's rounds (a fixed point, linear convergence).
import math

import numpy as np

from ...fem.assembly3d import face_areas_3d
from ...fem.elasticity3d import COMPONENTS, vector_dofs_3d
from ...fem.fixed_pattern import scatter_add
from .contact import RigidPlaneContact

CONTACT_TABLE_COLUMNS_3D = ('feature', 'F_x', 'F_y', 'F_z', 'F_n', 'gap_min', 'pressure_max', 'contact_area', 'F_t',
                            'stick_area')
_P2_EDGE_COLUMNS = ((0, 3), (0, 4), (1, 3), (1, 5), (2, 4), (2, 5))   # (corner, edge node) of a face: ab, ac, bc


def coulomb_return_3d(slip, multipliers, penalty, bound) -> tuple:
    """(q (..., 3), stick (...), D (..., 3, 3)) of the frozen-bound return map q_trial = multipliers - penalty slip of
    vectors (module header); no traction and D = 0 where the bound is 0."""
    trial = multipliers - penalty[..., None] * slip
    size = np.linalg.norm(trial, axis=-1)
    stick = (size <= bound) & (bound > 0.0)
    length = np.maximum(size, 1e-300)
    ratio = np.where(stick, 1.0, np.where(size > 0.0, bound / length, 0.0))
    direction = np.where(stick, 0.0, 1.0 / length)[..., None] * trial
    stiffness = ratio[..., None, None] * (np.eye(COMPONENTS) - direction[..., :, None] * direction[..., None, :])
    return ratio[..., None] * trial, stick, stiffness


class RigidPlaneContact3D(RigidPlaneContact):
    """One 3D rigid_contact feature on mesh faces (`faces`); see the module docstring. bind(full, solid, youngs_max)
    places the points on the full-mesh map before every assembly."""

    def __init__(self, name, faces, point, normal, motion, penalty_factor, method, friction=0.0,
                 tangential_factor=1.0):
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        if not faces.size:
            raise ValueError(f"contact '{name}': its selection has no mesh face")
        if np.size(point) != 3 or np.size(normal) != 3:
            raise ValueError(f"contact '{name}': point and normal need 3 components, got {point!r}, {normal!r}")
        super().__init__(name, faces, point, normal, motion, penalty_factor, method, friction=friction,
                         tangential_factor=tangential_factor)
        self.faces = self.edges
        self.areas = None

    def bind(self, full, solid, youngs_max) -> None:
        """Contact points at the nodes of the faces adjacent to a solid element (host bool (n_elements,)) on the
        full-mesh Lagrange P1 / P2 map `full`; resets multipliers and state. ValueError when no face touches the
        solid."""
        mesh = full.mesh
        adjacent = mesh.face_elements[self.faces].astype(np.int64)
        on_solid = solid[adjacent[:, 0]] | ((adjacent[:, 1] >= 0) & solid[np.maximum(adjacent[:, 1], 0)])
        if not on_solid.any():
            raise ValueError(f"contact '{self.name}': none of its faces bounds a solid element (youngs_modulus > 0)")
        faces = self.faces[on_solid]
        local = full.face_local_dofs(faces)                     # (k, 3 | 6) full-map scalar dofs
        areas = face_areas_3d(mesh, faces)
        if full.order == 1:
            weights = np.repeat(areas[:, None] / 3.0, 3, axis=1)
        else:
            weights = np.concatenate([np.repeat(areas[:, None] / 12.0, 3, axis=1),
                                      np.repeat(areas[:, None] / 4.0, 3, axis=1)], axis=1)
        size = np.sqrt(4.0 * areas / math.sqrt(3.0))
        flat = local.ravel()
        size_sum = np.bincount(flat, weights=np.repeat(size, local.shape[1]), minlength=full.n_dofs)
        count = np.bincount(flat, minlength=full.n_dofs)
        node_size = size_sum[local] / count[local]
        self.bound_faces = faces
        self.areas = areas
        self.weights = weights                                  # contact_area: sum of the active point weights
        self.local = local
        self.reference = np.asarray(full.dof_points()[local], dtype=np.float64)   # (k, r, 3)
        self.group_dofs = vector_dofs_3d(local)
        self.penalty = self.penalty_factor * float(youngs_max) / node_size
        self.tangential_penalty = self.tangential_factor * self.penalty
        self.multipliers = np.zeros(weights.shape)                                   # lambda_N
        self.tangential = np.zeros(weights.shape + ((COMPONENTS,) if self.friction > 0.0 else ()))   # lambda_T
        self.bound_pressure = np.zeros(weights.shape)                                # pbar of the friction bound
        self.committed_s = self._in_plane(self.reference - self.point)[1] if self.friction > 0.0 else None   # y_n
        self.n_dofs = full.n_dofs
        self.state = None

    @property
    def groups(self) -> list:
        """Scalar dof groups of the tangent pattern (block 3; the 2D class: vector dofs)."""
        return [self.local]

    def _in_plane(self, relative) -> tuple:
        """(gap (k, r), in-plane part (k, r, 3)) of positions relative to a point of the plane."""
        gap = relative @ self.normal
        return gap, relative - gap[..., None] * self.normal

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        """The contact protocol's evaluate; without friction the 2D class's, with it the vector return map (module
        header): record 'traction' (k, r, 3) and 's' (k, r, 3) are vectors in the plane."""
        if not self.friction > 0.0:
            return super().evaluate(displacement, t, n_vector, motion_scale)
        origin = self.point + (motion_scale * np.asarray(self.motion(t), dtype=np.float64) if motion_scale else 0.0)
        gap, position = self._in_plane(self._current(displacement) - origin)
        trial = (self.multipliers if self.augmented else 0.0) - self.penalty * gap
        pressure, active = np.maximum(trial, 0.0), trial > 0.0
        traction, stick, stiffness = coulomb_return_3d(position - self.committed_s, self.tangential,
                                                       self.tangential_penalty, self.friction * self.bound_pressure)
        weights, normal = self.weights, self.normal
        local_force = weights[..., None] * (pressure[..., None] * normal + traction)
        force = np.zeros(n_vector)
        scatter_add(force, self.group_dofs, local_force.reshape(len(local_force), -1))

        def tangent():
            normal_projector = np.outer(normal, normal)
            in_plane = np.eye(COMPONENTS) - normal_projector
            node = (weights * np.where(active, self.penalty, 0.0))[..., None, None] * normal_projector
            node = node + (weights * self.tangential_penalty)[..., None, None] * (in_plane @ stiffness @ in_plane)
            k, r = gap.shape
            width = COMPONENTS * r
            return [(None, np.einsum('kade,ab->kadbe', node, np.eye(r)).reshape(k, width, width))]

        record = {'gap': gap, 'pressure': pressure, 'traction': traction, 'stick': stick, 's': position,
                  'total': local_force.reshape(-1, COMPONENTS).sum(axis=0)}
        return force, tangent, record

    def _corner_pressures(self, pressure) -> np.ndarray:
        """Recovered corner pressures (module header) at the corners of the bound faces ((n_dofs,), 0 off them)."""
        local, n_dofs = self.local, self.n_dofs
        forces = np.bincount(local.ravel(), weights=(self.weights * pressure).ravel(), minlength=n_dofs)
        corners = local[:, :3]
        share = np.bincount(corners.ravel(), weights=np.repeat(self.areas / 3.0, 3), minlength=n_dofs)
        numerator = np.zeros(n_dofs)
        numerator[corners.ravel()] = forces[corners.ravel()]
        if local.shape[1] == 6:
            pairs = np.unique(np.concatenate([local[:, [corner, edge]] for corner, edge in _P2_EDGE_COLUMNS]), axis=0)
            numerator += 0.5 * np.bincount(pairs[:, 0], weights=forces[pairs[:, 1]], minlength=n_dofs)
        return np.where(share > 0.0, numerator / np.where(share > 0.0, share, 1.0), 0.0)

    def table_row(self) -> list:
        """CONTACT_TABLE_COLUMNS_3D of the last converged state: the plane's force on the solid [N], its normal part F_n
        and the size F_t of its in-plane (friction) part, pressure_max the recovered corner pressure [Pa], contact_area
        / stick_area the active / sticking lumped area [m^2]."""
        if self.state is None:
            raise RuntimeError(f"contact '{self.name}': no converged solve yet")
        gap, pressure, total = self.state['gap'], self.state['pressure'], self.state['total']
        corner_pressures = self._corner_pressures(pressure)
        active = pressure > 0.0
        active[:, :3] |= corner_pressures[self.local[:, :3]] > 0.0   # P2 corners carried by their edge nodes
        return [self.name, float(total[0]), float(total[1]), float(total[2]), float(total @ self.normal),
                float(gap.min()), float(corner_pressures.max(initial=0.0)), float(self.weights[active].sum()),
                float(np.linalg.norm(total - (total @ self.normal) * self.normal)) if self.friction > 0.0 else 0.0,
                float(self.weights[(pressure > 0.0) & self.state['stick']].sum())]
