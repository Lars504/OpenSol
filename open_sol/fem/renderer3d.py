"""Shared renderer of tetrahedron-mesh scalar physics (the 2D fem.renderer.FEMFieldRenderer
analogue): sample(component, points) of the physics' lagrange_field(component) -> (DofMap3D, host coefficients) (nodal
P1 / P2 unknowns, P0 element fields), NaN outside the mesh: the Session's tetrahedron reads; device_field = the values
at the element centroids as a float32 run-backend (n_elements,) vector (not a window image)."""
import numpy as np

from ..core.renderer import PhysicsRenderer
from .outline_fields import beside_walls, with_own_values
from .renderer import FEMFieldRenderer
from .sampling3d import centroid_values_3d, evaluate_lagrange_3d


class LagrangeSampleRenderer(PhysicsRenderer):
    """Renderer of a physics with `domain` (TetrahedronDomain) and lagrange_field(component) -> (DofMap3D,
    coefficients); field_infos per instance."""

    def __init__(self, physics, name, field_infos, time_label=None):
        self.physics = physics
        self.name = name
        self.field_infos = dict(field_infos)
        self._time_label = time_label

    def lagrange_field(self, component) -> tuple:
        """(DofMap3D, host float64 coefficients) of a component (P0 maps: one value per element)."""
        self.field_info(component)
        dofs, coefficients = self.physics.lagrange_field(component)
        return dofs, np.asarray(coefficients, dtype=np.float64)

    def sample(self, component, points, located=None) -> np.ndarray:
        """Host float64 (p,) values of `component` at points (p, 3) [m]; NaN outside the mesh (locations remembered by
        the domain). Where the component jumps at a material outline the elements there keep their own values (the
        physics' fem.outline_fields.OutlineFieldsMixin). located: (elements, reference) to read the points in."""
        dofs, coefficients = self.lagrange_field(component)
        own = self._own_values(component, dofs)
        if located is None:
            located = self.physics.domain.locate(points)
            void = self.outline_void(component)
            if void is not None:
                located = beside_walls(dofs.mesh, *located, void)
        values, _ = evaluate_lagrange_3d(dofs, coefficients, *located, gradients=False, own=own)
        return values

    def _own_values(self, component, dofs):
        read = getattr(self.physics, 'own_values', None)
        return None if read is None or dofs.order == 0 else read(component)

    outline_cut, outline_void = FEMFieldRenderer.outline_cut, FEMFieldRenderer.outline_void
    field_elements = FEMFieldRenderer.field_elements

    def node_values(self, component, elements) -> tuple:
        """(host values (m, n_local) at the element nodes of mesh elements (m,), each element its own; their points
        (n_local, 3) of one of them by points(row))."""
        dofs, coefficients = self.lagrange_field(component)
        values = with_own_values(coefficients[dofs.element_dofs[elements]], elements, self._own_values(component, dofs))
        return values, lambda row: dofs.dof_points()[dofs.element_dofs[elements[row]]]

    def device_field(self, component):
        """float32 run-backend (n_elements,) values at the element centroids."""
        dofs, coefficients = self.lagrange_field(component)
        return self.physics.domain.xp.asarray(centroid_values_3d(
            dofs, coefficients, own=self._own_values(component, dofs)), dtype=np.float32)

    def time_label(self):
        return self._time_label() if self._time_label is not None else None
