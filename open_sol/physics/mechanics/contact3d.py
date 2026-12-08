"""Frictionless rigid-plane contact of the 3D nonlinear solid (nonlinear_solid3d.py): contact.RigidPlaneContact on the
outer faces of a tetrahedron mesh, one contact point per face node (P1 corners; P2 corners and edge nodes) with lumped
area weights, the plane through a point with an outward unit normal (towards the solid), moved by motion(t) -> (dx, dy,
dz) [m]. Gap, penalty / augmented-Lagrangian pressure, force, tangent blocks, rounds and accept are the 2D class's
contact protocol (dimension-free planes; friction and disc / bore shapes are refused there for 3D normals); only the
binding and the result row are 3D. Host numpy."""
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
import math

import numpy as np

from ...fem.assembly3d import face_areas_3d
from ...fem.elasticity3d import vector_dofs_3d
from .contact import RigidPlaneContact

CONTACT_TABLE_COLUMNS_3D = ('feature', 'F_x', 'F_y', 'F_z', 'F_n', 'gap_min', 'pressure_max', 'contact_area')
_P2_EDGE_COLUMNS = ((0, 3), (0, 4), (1, 3), (1, 5), (2, 4), (2, 5))   # (corner, edge node) of a face: ab, ac, bc


class RigidPlaneContact3D(RigidPlaneContact):
    """One 3D rigid_contact feature on mesh faces (`faces`); see the module docstring. bind(full, solid, youngs_max)
    places the points on the full-mesh map before every assembly."""

    def __init__(self, name, faces, point, normal, motion, penalty_factor, method):
        faces = np.unique(np.asarray(faces, dtype=np.int64))
        if not faces.size:
            raise ValueError(f"contact '{name}': its selection has no mesh face")
        if np.size(point) != 3 or np.size(normal) != 3:
            raise ValueError(f"contact '{name}': point and normal need 3 components, got {point!r}, {normal!r}")
        super().__init__(name, faces, point, normal, motion, penalty_factor, method)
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
        self.tangential_penalty = self.tangential_factor * self.penalty   # protocol fields; frictionless in 3D
        self.multipliers = np.zeros(weights.shape)
        self.tangential = np.zeros(weights.shape)
        self.bound_pressure = np.zeros(weights.shape)
        self.committed_s = None
        self.n_dofs = full.n_dofs
        self.state = None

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
        """[name, F_x, F_y, F_z, F_n, gap_min, pressure_max, contact_area] of the last converged state (the plane's
        force on the solid [N]; pressure_max the recovered corner pressure [Pa], contact_area the active lumped area
        [m^2])."""
        if self.state is None:
            raise RuntimeError(f"contact '{self.name}': no converged solve yet")
        gap, pressure, total = self.state['gap'], self.state['pressure'], self.state['total']
        corner_pressures = self._corner_pressures(pressure)
        active = pressure > 0.0
        active[:, :3] |= corner_pressures[self.local[:, :3]] > 0.0   # P2 corners carried by their edge nodes
        return [self.name, float(total[0]), float(total[1]), float(total[2]), float(total @ self.normal),
                float(gap.min()), float(corner_pressures.max(initial=0.0)), float(self.weights[active].sum())]
