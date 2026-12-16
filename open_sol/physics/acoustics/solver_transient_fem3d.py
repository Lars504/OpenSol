"""pressure_acoustics_transient on tetrahedron meshes (PressureAcousticsTransientPhysics3D): solver_transient_fem's
schemes, sources, held values, probes and energy balance on real Lagrange P1 / P2 tetrahedra (affine), outer faces on
their window faces, object interface faces as boundaries, LagrangeSampleRenderer display. Host numpy, scipy inside
functions."""
# Equations, schemes and the energy identity: solver_transient_fem header (3D: no ring weight, energies in J). Only the
# mesh-kind hooks differ: K, M by fem.assembly3d's affine reference forms over the active elements, impedance C and
# wall loads over mesh faces (face rule order + 2, as pressure_acoustics on tetrahedra), point sources and probes by
# TetrahedronDomain.locate. No time-domain PML: the rho c impedance face is the absorber (exact at normal incidence);
# a PML shell of another physics on the mesh stays outside the fluid (window elements only).
import numpy as np

from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...fem.assembly3d import (assemble_face_load_3d, assemble_face_mass_3d, assemble_lagrange_mass_3d,
                               assemble_lagrange_stiffness_3d)
from ...fem.dofs3d import lagrange_dofs_3d
from ...fem.elements3d import lagrange_basis_3d
from ...fem.mesh3d import window_faces
from ...fem.renderer3d import LagrangeSampleRenderer
from ...fem.sampling3d import evaluate_lagrange_3d
from .solver_transient_fem import PressureAcousticsTransientPhysics


class PressureAcousticsTransientPhysics3D(PressureAcousticsTransientPhysics):
    """pressure_acoustics_transient on a fem.domain3d.TetrahedronDomain (module header): window elements, outer faces
    on their window faces (fem.mesh3d.window_faces), object interfaces as mesh faces."""

    grid_kind = TETRAHEDRON_MESH
    dimensions = 3
    faces = FACES_3D

    @property
    def geometry_order(self) -> int:
        return 1   # the Lagrange assemblers on tetrahedra stay affine (fem.assembly3d header)

    def renderer(self):
        return LagrangeSampleRenderer(self, self.name, self._field_infos(), self._time_label)

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host float64 coefficients) of a display component (the Session's tetrahedron reads)."""
        return self.fem_field(component)

    # --- mesh-kind hooks ------------------------------------------------------
    def _dof_maps(self) -> tuple:
        return lagrange_dofs_3d(self.mesh, self.order), lagrange_dofs_3d(self.mesh, 0)

    def _window_elements(self) -> np.ndarray:
        return np.asarray(self.mesh.window_elements(), dtype=bool)

    def _assemble_operators(self, a, m, active) -> tuple:
        return (assemble_lagrange_stiffness_3d(self.full, a, active),
                assemble_lagrange_mass_3d(self.full, m, active))

    def _window_face_entities(self, face) -> np.ndarray:
        return np.asarray(window_faces(self.mesh, face), dtype=np.int64)

    def _entity_dofs(self, entities) -> np.ndarray:
        return self.full.face_dofs(np.asarray(entities, dtype=np.int64))

    def _face_degree(self) -> int:
        return self.order + 2

    def _entity_mass(self, entities, coefficient):
        # a per-face coefficient is constant per face: the default rule 2 x order is exact
        return assemble_face_mass_3d(self.full, np.asarray(entities, dtype=np.int64), coefficient)

    def _entity_load(self, entities) -> np.ndarray:
        return assemble_face_load_3d(self.full, np.asarray(entities, dtype=np.int64), 1.0,
                                     degree=self._face_degree())

    def _entity_pairs(self, entities) -> np.ndarray:
        return self.mesh.face_elements[np.asarray(entities, dtype=np.int64)]

    def _n_entities(self) -> int:
        return int(self.mesh.n_faces)

    def _basis_at(self, reference) -> np.ndarray:
        basis, _ = lagrange_basis_3d(self.order, np.asarray(reference, dtype=np.float64)[None, :], False)
        return np.asarray(basis[0], dtype=np.float64)

    def _centroid_basis(self) -> np.ndarray:
        return lagrange_basis_3d(self.order, np.full((1, 3), 0.25), False)[0][0]   # centroid_values_3d's basis

    def _centroid_gradients(self, coefficients) -> np.ndarray:
        count = self.mesh.n_elements
        _, gradients = evaluate_lagrange_3d(self.full, coefficients, np.arange(count, dtype=np.int64),
                                            np.full((count, 3), 0.25))
        return np.nan_to_num(gradients)

    def _energy_unit(self) -> str:
        return 'J'

    def _locate(self, point) -> tuple:
        elements, reference = self.domain.locate(np.asarray(point, dtype=np.float64).reshape(1, 3))
        element = int(elements[0])
        if element < 0:
            raise ValueError(f'{self._label()}: point {tuple(float(value) for value in point)} m lies outside the mesh')
        return element, np.asarray(reference[0], dtype=np.float64)
