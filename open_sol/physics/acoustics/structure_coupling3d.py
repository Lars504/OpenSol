"""Two-way acoustic-structure interaction on tetrahedron meshes: pressure_acoustics / pressure_acoustics_transient with a
solid_mechanics_3d FEM solid (feature structure_coupling): the face interface of the solid and fluid Lagrange traces
(TetrahedronInterface) under the monolithic frequency solve of structure_coupling (StructureCoupling3D) and the
monolithic Newmark steps of structure_coupling_transient (TransientStructureCoupling3D). Host numpy, scipy inside
functions. Acoustics imports mechanics, never the reverse: the 3D solid carries only the hooks harmonic_coupling /
transient_coupling and the public harmonic_parts() / show_dynamic_state()."""
# Interface Gamma: mesh faces between a selected solid element (the feature's domains, rigid obstacles of the fluid) and
# an active fluid element; n the unit face normal out of the solid (affine faces: constant per face). S[(i, c), j] =
# int_Gamma N_i n_c phi_j dA with N the solid's and phi the fluid's Lagrange traces: both maps live on the one
# full-mesh numbering, so a face's trace is the face-local P1 / P2 basis on its sorted nodes (fem.assembly3d
# _face_basis, DofMap3D.face_local_dofs) for either side, exact at the face rule of degree order_s + order_f. Solid
# rows 3 d + c (ElasticFEMSystem3D numbering), fluid columns the acoustic system numbering. The equations, scaling and
# refusals are those of the 2D headers (w = 1: no ring weight in 3D); additionally refused: a piezoelectric solid, an
# elastic PML, periodic (Bloch) axes.
import numpy as np

from ...fem.assembly3d import _face_basis, face_areas_3d
from ...fem.quadrature3d import triangle_face_rule
from ..mechanics.solver_fem3d import SolidMechanicsFEMPhysics3D
from .structure_coupling import StructureCoupling
from .structure_coupling_transient import TransientStructureCoupling


class TetrahedronInterface:
    """Mixin over StructureCoupling / TransientStructureCoupling: the solid_mechanics_3d checks and the face
    interface matrix S (module header)."""

    def _checked_solid(self):
        """The solid physics, checked against the acoustics (module header refusals)."""
        solid = self._physics.get(self.solid_name)
        if solid is None:
            raise ValueError(f"{self._label()}: no physics named '{self.solid_name}' in the model")
        if not isinstance(solid, SolidMechanicsFEMPhysics3D):
            raise ValueError(f"{self._label()}: '{self.solid_name}' is a {type(solid).__name__}, not a "
                             'solid_mechanics_3d physics on tetrahedra')
        if solid.domain.mesh is not self.acoustics.mesh:
            raise ValueError(f"{self._label()}: '{self.solid_name}' runs on another mesh: both physics need one mesh")
        refusals = [text for text, flag in (('piezoelectric on', solid.piezoelectric),
                                            ('an elastic PML', bool(solid.pml_faces)),
                                            ('periodic (Bloch) axes', any(solid.periodic) or self.periodic_cell))
                    if flag]
        if refusals:
            raise ValueError(f"{self._label()}: the solid '{self.solid_name}' has {', '.join(refusals)}: not with a "
                             'structure coupling')
        return solid

    def _interface_matrix(self, system):
        """S (CSR, 3 x solid scalar dofs x acoustic system dofs; module header), kept while the acoustic system, the
        solid dof map and its solid element set stay; ValueError without an interface face or with an element both
        solid and fluid."""
        import scipy.sparse
        acoustics, solid = self.acoustics, self.solid
        elastic = solid.system
        kept = self._interface
        if (kept is not None and kept[0] is system and kept[1][0] is elastic.full
                and kept[1][1] is elastic.solid):
            return kept[2]
        if elastic.solid is None:
            raise RuntimeError(f"{self._label()}: the solid '{self.solid_name}' is not assembled")
        mesh = acoustics.mesh
        fluid = np.asarray(acoustics.fluid_elements, dtype=bool)
        solid_elements = np.asarray(elastic.solid, dtype=bool)
        overlap = fluid & solid_elements
        if overlap.any():
            raise ValueError(f'{self._label()}: {int(overlap.sum()):,} elements are both fluid (rho, sound_speed > 0, '
                             f"not selected) and stiff elements of '{self.solid_name}': select them in the coupling")
        missing = self.members & ~solid_elements
        if missing.any():
            raise ValueError(f"{self._label()}: {int(missing.sum()):,} selected elements are no elements of the solid "
                             f"'{self.solid_name}' (no stiffness there, or outside its window)")
        pairs = np.asarray(mesh.face_elements, dtype=np.int64)
        first, second = pairs[:, 0], pairs[:, 1]
        inside = second >= 0
        other = np.maximum(second, 0)
        solid_first = self.members[first] & inside & fluid[other]
        solid_second = inside & self.members[other] & fluid[first]
        faces = np.flatnonzero(solid_first | solid_second).astype(np.int64)
        if not faces.size:
            raise ValueError(f'{self._label()}: the selected solid domains share no face with the fluid')
        solid_side = np.where(solid_first[faces], first[faces], second[faces])
        corners = mesh.points[mesh.faces[faces]]                              # (k, 3, 3)
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        toward = mesh.centroids()[solid_side] - corners.mean(axis=1)
        normals[np.einsum('kd,kd->k', toward, normals) > 0.0] *= -1.0      # out of the solid, into the fluid
        solid_order, fluid_order = int(elastic.full.order), int(acoustics.full.order)
        bary, rule_weights = triangle_face_rule(solid_order + fluid_order)
        products = np.einsum('q,qi,qj->ij', rule_weights, _face_basis(solid_order, bary),
                             _face_basis(fluid_order, bary))                 # (n_s, n_f) per unit area
        components = int(elastic.components)
        # (k, c, n_s, n_f) int N_i n_c phi_j dA per face
        blocks = (face_areas_3d(mesh, faces)[:, None, None, None] * normals[:, :, None, None]
                  * products[None, None, :, :])
        solid_dofs = elastic.full.face_local_dofs(faces)                        # (k, n_s) full numbering
        full_ids = acoustics.full.face_local_dofs(faces)                        # (k, n_f) full numbering
        global_ids = np.asarray(system.global_ids, dtype=np.int64)
        fluid_dofs = np.searchsorted(global_ids, full_ids)
        if not np.array_equal(global_ids[np.minimum(fluid_dofs, global_ids.size - 1)], full_ids):
            raise RuntimeError(f'{self._label()}: an interface fluid dof is not in the acoustic system')
        rows = components * solid_dofs[:, None, :, None] + np.arange(components)[None, :, None, None]
        rows = np.broadcast_to(rows, blocks.shape)
        columns = np.broadcast_to(fluid_dofs[:, None, None, :], blocks.shape)
        matrix = scipy.sparse.coo_matrix((blocks.ravel(), (rows.ravel(), columns.ravel())),
                                         shape=(components * int(elastic.n_dofs), int(global_ids.size))).tocsr()
        matrix.sum_duplicates()
        self._interface = (system, (elastic.full, elastic.solid), matrix)
        self._coupling_blocks = None
        self.n_interface_edges = int(faces.size)   # interface faces (the counter keeps the 2D name)
        return matrix

    def text(self) -> str:
        return (f"structure coupling '{self.name}' with '{self.solid_name}': {self.n_interface_edges:,} interface "
                'faces')


class StructureCoupling3D(TetrahedronInterface, StructureCoupling):
    """structure_coupling of pressure_acoustics on tetrahedra (frequency_response; structure_coupling header)."""


class TransientStructureCoupling3D(TetrahedronInterface, TransientStructureCoupling):
    """structure_coupling of pressure_acoustics_transient on tetrahedra (structure_coupling_transient header)."""
