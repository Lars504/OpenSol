"""Field samplers (core.field_lines FieldSampler) on element meshes, at points located on a triangle mesh (the domain's
PointLocator, the dof map's geometry order) or a tetrahedron mesh (its kept PointLocator3D): scale x grad u of a
Lagrange field (E = -grad V: scale -1; the finite-element gradient itself, P2: linear inside each element, no
recovery), B = curl of a 2D Lagrange vector potential (planar A_z or axisymmetric A_phi), vectors constant per
element (element means) and vectors linear per tetrahedron (corner values: magnetostatics_3d flux_sampler). Each
sampler also reads points located once by `locate_points` (`located`), so several fields at one point set share one
location (particle tracing). Host numpy."""
import hashlib

import numpy as np

from .sampling import evaluate
from .sampling3d import evaluate_lagrange_3d

AXIS_FRACTION = 1e-12   # x the window size: axisymmetric points this close to r = 0 take the axis limit of A / r


def locate_points(domain, points, geometry_order=2) -> tuple:
    """(elements (n,) int64, -1 outside the mesh; location) of host float64 (n, d) points [m]: on a TriangleDomain a
    sampling.Location of its point_locator(geometry_order), on a TetrahedronDomain the reference coordinates (n, 3)
    of its point_locator() (geometry_order ignored). The located() reads of the samplers below take both."""
    if int(domain.dimensions) == 2:
        location = domain.point_locator(int(geometry_order)).locate(points)
        return np.asarray(location.element, dtype=np.int64), location
    element, reference = domain.point_locator().locate(points)
    return np.asarray(element, dtype=np.int64), reference


class _ElementSampler:
    """Shared part: dimensions, the domain, the per-element stop mask and the locate-then-read __call__."""

    geometry_order = 2   # triangles: the PointLocator order located() expects (tetrahedra: ignored)

    def _init_common(self, domain, stop, label):
        self.dimensions = int(domain.dimensions)
        self.domain = domain
        count = domain.mesh.n_elements
        self.stop = None if stop is None else np.asarray(stop, dtype=bool)
        if self.stop is not None and self.stop.shape != (count,):
            raise ValueError(f'{label}: stop mask shape {self.stop.shape} != ({count},)')

    def _valid(self, element, finite) -> np.ndarray:
        valid = (element >= 0) & finite
        if self.stop is not None:
            valid &= ~self.stop[np.maximum(element, 0)]
        return valid

    def __call__(self, points):
        points = np.asarray(points, dtype=np.float64).reshape(-1, self.dimensions)
        element, location = locate_points(self.domain, points, self.geometry_order)
        result = self.located(points, element, location)
        return result[0], result[-1]


class LagrangeGradientSampler(_ElementSampler):
    """FieldSampler of scale x grad u: domain a TriangleDomain or TetrahedronDomain, (dofs, coefficients) a Lagrange
    field on its mesh (a physics' nodal_field(): the full-mesh map, host float64), stop None or host bool per mesh
    element where lines end (held electrodes, the PML ring, infinite-element layers). A point is valid when it lies in
    an element of the dof map outside `stop` with a finite gradient. The locators come from the domain
    (point_locator), so repeated evaluations never rebuild them; points are located afresh per call (no store)."""

    def __init__(self, domain, dofs, coefficients, scale=-1.0, stop=None):
        self._init_common(domain, stop, 'LagrangeGradientSampler')
        if dofs.family != 'lagrange':
            raise ValueError(f'LagrangeGradientSampler: needs a Lagrange dof map, got {dofs.family!r}')
        self.dofs = dofs
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        self.scale = float(scale)
        self.geometry_order = int(getattr(dofs, 'geometry_order', 2) or 2) if self.dimensions == 2 else 2

    def located(self, points, element, location) -> tuple:
        """(scale x grad u (n, d), u (n,), valid (n,)) at points located by locate_points(domain, points,
        self.geometry_order); 0 / NaN-free where invalid."""
        if self.dimensions == 2:
            values, gradient = evaluate(self.dofs, self.coefficients, location=location, gradient=True)
        else:
            values, gradient = evaluate_lagrange_3d(self.dofs, self.coefficients, element, location, gradients=True)
        valid = self._valid(element, np.isfinite(gradient).all(axis=1) & np.isfinite(values))
        return (self.scale * np.where(valid[:, None], gradient, 0.0), np.where(valid, values, 0.0), valid)


class MagneticFluxSampler(_ElementSampler):
    """FieldSampler of B [T] = curl of a Lagrange vector potential on a TriangleDomain (fem.magnetostatics): planar A_z
    -> B = (dA/dy, -dA/dx); axisymmetric A_phi -> B = (-dA/dz, dA/dr + A / r) with the axis limit 2 dA/dr at r <=
    AXIS_FRACTION x the window size (A = 0 on the axis). (dofs, coefficients): the solver's full-mesh map and host
    float64 values (magnetostatics fem_field('A')); the finite-element curl itself (P2: linear B per element)."""

    def __init__(self, domain, dofs, coefficients, axisymmetric=False, stop=None):
        self._init_common(domain, stop, 'MagneticFluxSampler')
        if self.dimensions != 2 or dofs.family != 'lagrange':
            raise ValueError('MagneticFluxSampler: needs a Lagrange vector potential on a triangle mesh')
        self.dofs = dofs
        self.coefficients = np.asarray(coefficients, dtype=np.float64)
        if np.iscomplexobj(self.coefficients):
            raise ValueError('MagneticFluxSampler: needs a real (static) vector potential')
        self.axisymmetric = bool(axisymmetric)
        self.geometry_order = int(getattr(dofs, 'geometry_order', 2) or 2)
        window = domain.mesh.window
        self.axis_radius = AXIS_FRACTION * max(window[2] - window[0], window[3] - window[1])

    def located(self, points, element, location) -> tuple:
        """(B (n, 2) in the drawn plane (B_x, B_y) / (B_r, B_z), valid (n,)) at located points (n, 2)."""
        values, gradient = evaluate(self.dofs, self.coefficients, location=location, gradient=True)
        valid = self._valid(element, np.isfinite(gradient).all(axis=1) & np.isfinite(values))
        gradient = np.where(valid[:, None], gradient, 0.0)
        flux = np.empty_like(gradient)
        if self.axisymmetric:
            radius = np.asarray(points, dtype=np.float64)[:, 0]
            on_axis = radius <= self.axis_radius
            over_r = np.where(on_axis, gradient[:, 0], np.where(valid, values, 0.0) / np.where(on_axis, 1.0, radius))
            flux[:, 0] = -gradient[:, 1]
            flux[:, 1] = gradient[:, 0] + over_r
        else:
            flux[:, 0] = gradient[:, 1]
            flux[:, 1] = -gradient[:, 0]
        return flux, valid


class _ElementValuesSampler(_ElementSampler):
    """Shared part of the samplers over per-element value tables: `values` (the caller's float64 array, not copied) is
    made read-only and digested once."""

    def _init_values(self, domain, values, stop, label, shape):
        self._init_common(domain, stop, label)
        self.values = np.asarray(values, dtype=np.float64)
        if self.values.shape != shape:
            raise ValueError(f'{label}: values shape {self.values.shape} != {shape}')
        self.values.flags.writeable = False   # fingerprint() digests once
        self._fingerprint = None

    def fingerprint(self) -> bytes:
        """16-byte blake2b digest of the values (computed once; the table is read-only)."""
        if self._fingerprint is None:
            self._fingerprint = hashlib.blake2b(np.ascontiguousarray(self.values).tobytes(), digest_size=16).digest()
        return self._fingerprint


class ElementVectorSampler(_ElementValuesSampler):
    """FieldSampler of a vector constant per element: values host float64 (n_elements, d) (element means, e.g.
    magnetostatics_3d flux_sampler where B is constant per element); first order in the element size where the field
    varies, exact for a field constant per element. A point is valid in any element outside `stop` with finite
    values."""

    def __init__(self, domain, values, stop=None):
        shape = (domain.mesh.n_elements, int(domain.dimensions))
        self._init_values(domain, values, stop, 'ElementVectorSampler', shape)

    def located(self, points, element, location) -> tuple:
        """(values (n, d), valid (n,)) of the containing elements."""
        rows = self.values[np.maximum(element, 0)]
        valid = self._valid(element, np.isfinite(rows).all(axis=1))
        return np.where(valid[:, None], rows, 0.0), valid


class ElementLinearVectorSampler(_ElementValuesSampler):
    """FieldSampler of a vector linear per tetrahedron: values host float64 (n_elements, 4, 3), its values at each
    element's corners in local node order (magnetostatics_3d flux_sampler: P2 grad u and Nedelec-1 T are linear on
    affine elements, so exact there), read at the located points' affine reference coordinates xi as sum_k lambda_k
    values[k] (lambda = (1 - sum xi, xi)); a point in a curved element's crescent (slightly outside [0, 1])
    extrapolates, as the Lagrange reads do. Tetrahedra only. A point is valid in any element outside `stop` with a
    finite value."""

    def __init__(self, domain, values, stop=None):
        if int(domain.dimensions) != 3:
            raise ValueError('ElementLinearVectorSampler: needs a tetrahedron mesh')
        self._init_values(domain, values, stop, 'ElementLinearVectorSampler', (domain.mesh.n_elements, 4, 3))

    def located(self, points, element, location) -> tuple:
        """(values (n, 3), valid (n,)) at points located by locate_points (reference coordinates (n, 3))."""
        reference = np.asarray(location, dtype=np.float64)
        corners = self.values[np.maximum(element, 0)]                                 # (n, 4, 3)
        weights = np.column_stack([1.0 - reference.sum(axis=1), reference])           # (n, 4)
        field = np.einsum('nk,nkc->nc', weights, corners)
        valid = self._valid(element, np.isfinite(field).all(axis=1))
        return np.where(valid[:, None], field, 0.0), valid
