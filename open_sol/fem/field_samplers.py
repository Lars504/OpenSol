"""Field-line samplers (core.field_lines FieldSampler) on element meshes: scale x grad u of a Lagrange field (E = -grad
V: scale -1) at points located on a triangle mesh (the domain's PointLocator, the dof map's geometry order) or a
tetrahedron mesh (its kept PointLocator3D); the finite-element gradient itself (P2: linear inside each element), no
recovery. Host numpy."""
import numpy as np

from .sampling import evaluate
from .sampling3d import evaluate_lagrange_3d


class LagrangeGradientSampler:
    """FieldSampler of scale x grad u: domain a TriangleDomain or TetrahedronDomain, (dofs, coefficients) a Lagrange
    field on its mesh (a physics' nodal_field(): the full-mesh map, host float64), stop None or host bool per mesh
    element where lines end (held electrodes, the PML ring, infinite-element layers). A point is valid when it lies in
    an element of the dof map outside `stop` with a finite gradient. The locators come from the domain
    (point_locator), so repeated evaluations never rebuild them; points are located afresh per call (no store)."""

    def __init__(self, domain, dofs, coefficients, scale=-1.0, stop=None):
        self.dimensions = int(domain.dimensions)
        if dofs.family != 'lagrange':
            raise ValueError(f'LagrangeGradientSampler: needs a Lagrange dof map, got {dofs.family!r}')
        self.dofs = dofs
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.scale = float(scale)
        count = domain.mesh.n_elements
        self.stop = None if stop is None else np.asarray(stop, dtype=bool)
        if self.stop is not None and self.stop.shape != (count,):
            raise ValueError(f'LagrangeGradientSampler: stop mask shape {self.stop.shape} != ({count},)')
        self._locator = (domain.point_locator(dofs.geometry_order) if self.dimensions == 2
                         else domain.point_locator())

    def __call__(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, self.dimensions)
        if self.dimensions == 2:
            location = self._locator.locate(points)
            element = location.element
            _, gradient = evaluate(self.dofs, self.coefficients, location=location, gradient=True)
        else:
            element, reference = self._locator.locate(points)
            _, gradient = evaluate_lagrange_3d(self.dofs, self.coefficients, element, reference, gradients=True)
        valid = (element >= 0) & np.isfinite(gradient).all(axis=1)
        if self.stop is not None:
            valid &= ~self.stop[np.maximum(element, 0)]
        return self.scale * np.where(valid[:, None], gradient, 0.0), valid
