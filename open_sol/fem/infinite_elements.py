"""Infinite-element coordinate maps (physics-neutral): InfiniteElementMap stretches a layer of elements around the
modelled region onto the unbounded exterior by the rational depth map s -> s P / (P - s) (Cartesian per axis,
cylindrical about an axis or in the plane, spherical about a centre), with the mapped points and Jacobian F = dx'/dx at
quadrature points, the scalar-Laplace tensor factor det F F^-1 C F^-T, the 3D Nedelec (H(curl)) factors F^T nu F / det F
(curl-curl) and det F F^-1 sigma F^-T (vector mass), and the 2D curl (Piola) transform of planar A_z / axisymmetric
A_phi; infinite_element_map derives a map from a mesh and the layer's elements. Rectangular cells (2D tensor-grid
FV): tensor_layer_stretch / TensorInfiniteLayer, the cartesian map as half-cell ratios and transverse face areas. Host
numpy."""
# Map (decisions): s = the depth into the layer from its inner surface (an inner box face, or the inner radius r0 of a
# radial part), P = the pole distance >= the layer thickness w: s' = s P / (P - s), ds'/ds = (P / (P - s))^2. The
# slope is 1 at s = 0 and the tangential factor r' / r is 1 there, so F = I across the inner surface (no metric jump
# where the modelled region meets the layer). P = w (the default) sends the outer surface to infinity: a 2D dipole
# A ~ 1 / r' ~ (P - s) / P^2 is linear and a 3D one ~ 1 / r'^2 quadratic in the depth near the outer surface, so P1 / P2
# hold the far field of a localized source almost exactly; P > w puts the outer surface at the finite distance
# w P / (P - w) beyond the inner one. Every evaluation point must have s < P (quadrature points of the layer's elements
# always do; nodes ON the outer surface are at infinity and are never mapped: ValueError).
# Parts: radial_axes (2 or 3 axes) are stretched about `center` by rho -> r0 + s'(rho - r0); the other axes (the
# Cartesian ones) per face beyond the inner box `bounds` by x -> edge +- s'(|x - edge|). F is diagonal on the Cartesian
# axes, F = g I + (g' - g) e e^T (g = rho' / rho, g' = d rho' / d rho, e = the radial unit vector) on the radial ones;
# det F = prod of the Cartesian slopes x g^(n - 1) g' (n radial axes). Axisymmetric (r, z) = (x, y): a 'spherical'
# layer is radial in the (r, z) plane about a centre on the axis (r = 0 maps to r' = 0), a 'cylindrical' / 'cartesian'
# one stretches r and z separately (a cylinder shell and its end caps).
# Weak forms (physical = mapped coordinates x'): scalar int a grad'u . grad'v dV' = int grad u . (det F F^-1 a F^-T)
# grad v dV (tensor_factor / stiffness_coefficient; axisymmetric (r, z): the per-radian measure r' dA' = (r' / r)
# det F x (r dA), so the factor gains r' / r, the assembly's weights already holding r; m = 0 has no phi gradient, so
# nothing else changes); 2D curl: planar B' = F B / det F (B = (dA/dy, -dA/dx), the 2D Piola transform: R F^-T R^T =
# F / det F), dV' = det F dV; axisymmetric B' = (F / det F) Rax (grad A + A F^T e_r / r'), Rax (g_r, g_z) = (-g_z,
# g_r), per-radian weight r' det F dA = (r' / r) det F x (r dA) (curl_transform_2d). The unknown keeps its physical
# value at the mapped point (A_phi, not psi; a scalar potential u, not a scaled one).
# 3D H(curl) (Nedelec A): x' = phi(x), F = dx'/dx (F_ij = d x'_i / d x_j), J = det F > 0. The unknown is the covariant
# pullback A(x) = F^T A'(phi(x)) (A . dx = A' . dx': tangential traces, hence the Nedelec dofs, unchanged; A = A' where
# F = I, i.e. across the inner surface), so A' = F^-T A, curl' A' = F curl A / J (the curl transforms as a 2-form) and
# dV' = J dV. Then int curl'A' . nu curl'B' dV' = int curl A . (F^T nu F / J) curl B dV (curl_tensor_factor /
# curl_coefficient) and int A' . sigma B' dV' = int A . (J F^-1 sigma F^-T) B dV (tensor_factor /
# vector_mass_coefficient: the scalar-Laplace factor, since grad u transforms like A). Both stay symmetric (complex
# symmetric for complex nu / sigma). A Cartesian x layer (F = diag(g, 1, 1), g = ds'/ds): nu diag(g, 1 / g, 1 / g),
# sigma diag(1 / g, g, g). The layer's field values (dofs, probes, displays) are the pulled-back A and B = curl A =
# J F^-1 B', not the physical A' / B' at the mapped point. Gauge / mass terms on the layer take the same mass factor
# (they are int A' . alpha A').
import math
from dataclasses import dataclass

import numpy as np

from ..core.model_check import STRICT

INFINITE_ELEMENT_KINDS = ('cartesian', 'cylindrical', 'spherical')
AXES = 'xyz'
INFINITE_RULE_EXTRA = 2     # extra quadrature degree on layer elements (rational map; triangles clamp to Dunavant 6)
_SURFACE_SPREAD = 1e-6      # relative spread of the radius over a radial layer's inner surface nodes before raising
SYMMETRY_RTOL = 1e-6        # x max(extent, |mapped point|): check_symmetry's tolerance (the stretch across a cut)


def rational_depth(depth, pole):
    """(s' = s P / (P - s), ds'/ds = (P / (P - s))^2) of depths 0 <= s < P [m] (arrays); ValueError at s >= P (a point
    on or beyond the pole: the mapped exterior is at infinity there)."""
    depth = np.asarray(depth, dtype=np.float64)
    if depth.size and not float(depth.max()) < pole:
        raise ValueError(f'infinite elements: a point lies {float(depth.max()):.6g} m deep in a layer whose pole is at '
                         f'{pole:.6g} m (its outer surface maps to infinity): only interior points can be mapped')
    ratio = pole / (pole - depth)
    return depth * ratio, ratio * ratio


@dataclass(frozen=True, eq=False)
class InfiniteElementMap:
    """Coordinate stretch of an infinite-element layer (module header): kind, centre (d,) [m] (radial parts; also the
    origin a physics may give an applied potential), radial_axes (axes stretched radially, () = none), radius r0 and
    radial_pole P [m] of the radial part, bounds (lo_0.., hi_0..) of the inner box on the Cartesian axes [m], poles
    {face: P [m]} of the Cartesian layer faces (absent = no layer there), thickness {face or 'radial': w [m]}, and the
    bool (n_elements,) masks of the layer, of the modelled region inside it (`inner`) and of the elements beyond its
    outer surface (`outside`: corners of a radial layer inscribed in the window, held at the far-field value)."""
    kind: str
    center: tuple
    radial_axes: tuple
    radius: float
    radial_pole: float
    bounds: tuple
    poles: dict
    thickness: dict
    layer: np.ndarray
    inner: np.ndarray
    outside: np.ndarray

    @property
    def dimensions(self) -> int:
        return len(self.center)

    @property
    def cartesian_axes(self) -> tuple:
        return tuple(axis for axis in range(self.dimensions) if axis not in self.radial_axes)

    @property
    def layer_faces(self) -> tuple:
        """Window faces ('x_lo', ...) the Cartesian layer reaches (a radial layer: none; its outer surface is
        inside the window or touches it only at points)."""
        return tuple(face for face in sorted(self.poles) if self.poles[face] > 0.0)

    def on_outer_surface(self, points) -> np.ndarray:
        """Bool (...,) of points (..., d) [m] on the layer's outer surface (some part's depth within tolerance of its
        thickness: the far field, at infinity when the pole equals the thickness); tolerance _SURFACE_SPREAD x the
        outer radius (radial part, faceted outlines) or 1e-9 x the layer's extent (Cartesian faces)."""
        points = np.asarray(points, dtype=np.float64)
        d = self.dimensions
        extent = (max(self.bounds[d + axis] - self.bounds[axis] for axis in range(d))
                  + 2.0 * max(self.thickness.values()))
        reached = np.zeros(points.shape[:-1], dtype=bool)
        for axis in self.cartesian_axes:
            for face, sign, edge in ((f'{AXES[axis]}_lo', -1.0, self.bounds[axis]),
                                     (f'{AXES[axis]}_hi', 1.0, self.bounds[d + axis])):
                if face in self.thickness:
                    reached |= sign * (points[..., axis] - edge) >= self.thickness[face] - 1e-9 * extent
        if self.radial_axes:
            axes = np.asarray(self.radial_axes)
            rho = np.sqrt(np.sum((points[..., axes] - np.asarray(self.center)[axes]) ** 2, axis=-1))
            outer = self.radius + self.thickness['radial']
            reached |= rho >= outer - _SURFACE_SPREAD * outer
        return reached

    def quadrature_degree(self, degree) -> int:
        """Rule degree of the layer's elements for a form of rule degree `degree` elsewhere."""
        return int(degree) + INFINITE_RULE_EXTRA

    def jacobian(self, points) -> tuple:
        """(mapped points (..., d), F (..., d, d), F^-1 (..., d, d), det F (...,)) at points (..., d) [m] (identity off
        the layer's depth ranges); ValueError for a point at or beyond a pole."""
        points = np.asarray(points, dtype=np.float64)
        d = self.dimensions
        if points.shape[-1] != d:
            raise ValueError(f'InfiniteElementMap of dimension {d}: points must have {d} coordinates, got shape '
                             f'{points.shape}')
        lead = points.shape[:-1]
        flat = points.reshape(-1, d)
        count = flat.shape[0]
        mapped = flat.copy()
        forward = np.zeros((count, d, d))
        inverse = np.zeros((count, d, d))
        for axis in range(d):
            forward[:, axis, axis] = 1.0
            inverse[:, axis, axis] = 1.0
        determinant = np.ones(count)
        for axis in self.cartesian_axes:
            for face, sign, edge in ((f'{AXES[axis]}_lo', -1.0, self.bounds[axis]),
                                     (f'{AXES[axis]}_hi', 1.0, self.bounds[d + axis])):
                pole = self.poles.get(face, 0.0)
                if pole <= 0.0:
                    continue
                depth = sign * (flat[:, axis] - edge)
                rows = np.flatnonzero(depth > 0.0)
                if not rows.size:
                    continue
                stretched, slope = rational_depth(depth[rows], pole)
                mapped[rows, axis] = edge + sign * stretched
                forward[rows, axis, axis] = slope
                inverse[rows, axis, axis] = 1.0 / slope
                determinant[rows] *= slope
        if self.radial_axes:
            axes = np.asarray(self.radial_axes)
            offset = flat[:, axes] - np.asarray(self.center, dtype=np.float64)[axes]
            radius = np.sqrt(np.sum(offset * offset, axis=1))
            rows = np.flatnonzero(radius > self.radius)
            if rows.size:
                stretched, slope = rational_depth(radius[rows] - self.radius, self.radial_pole)
                rho = radius[rows]
                ratio = (self.radius + stretched) / rho
                unit = offset[rows] / rho[:, None]
                n = axes.size
                identity = np.eye(n)
                outer = unit[:, :, None] * unit[:, None, :]
                index = np.ix_(rows, axes, axes)
                forward[index] = ratio[:, None, None] * identity + (slope - ratio)[:, None, None] * outer
                inverse[index] = identity / ratio[:, None, None] + (1.0 / slope - 1.0 / ratio)[:, None, None] * outer
                mapped[np.ix_(rows, axes)] = np.asarray(self.center)[axes] + ratio[:, None] * offset[rows]
                determinant[rows] *= ratio ** (n - 1) * slope
        return (mapped.reshape(lead + (d,)), forward.reshape(lead + (d, d)), inverse.reshape(lead + (d, d)),
                determinant.reshape(lead))

    def tensor_factor(self, points, tensor=None, axisymmetric=False) -> np.ndarray:
        """(..., d, d) det F F^-1 C F^-T (x r' / r when axisymmetric: 2D (r, z), weights holding r) at points (..., d):
        the mapped coefficient of a scalar operator -div(C grad u) (C (..., d, d) broadcast against the points, None =
        the identity; complex C gives a complex factor); components written out. ValueError for an axisymmetric point
        at r <= 0 (rule points never are)."""
        mapped, _, inverse, determinant = self.jacobian(points)
        d = self.dimensions
        if axisymmetric:
            if d != 2:
                raise ValueError('infinite elements: an axisymmetric tensor factor needs a 2D (r, z) map')
            radius = np.asarray(points, dtype=np.float64)[..., 0]
            if not (radius > 0.0).all():
                raise ValueError('infinite elements: an axisymmetric stiffness point lies on or beyond the axis '
                                 '(r <= 0): only rule points inside elements can be mapped')
            determinant = determinant * (mapped[..., 0] / radius)
        if tensor is None:
            product = inverse   # F^-1 C with C = I
        else:
            tensor = np.asarray(tensor)
            tensor = np.broadcast_to(tensor, np.broadcast_shapes(tensor.shape, inverse.shape))
            product = np.empty(tensor.shape, dtype=np.result_type(tensor.dtype, np.float64))
            for row in range(d):
                for column in range(d):
                    product[..., row, column] = sum(inverse[..., row, k] * tensor[..., k, column] for k in range(d))
        result = np.empty(product.shape, dtype=product.dtype)
        for row in range(d):
            for column in range(d):
                result[..., row, column] = determinant * sum(product[..., row, k] * inverse[..., column, k]
                                                             for k in range(d))
        return result

    def stiffness_coefficient(self, tensor, axisymmetric=False):
        """Callable f(points (m, q, d), elements (m,)) -> (m, q, d, d) of the mapped per-element tensors C (n_elements,
        d, d) over the whole mesh, real or complex (kept: AC admittivities), x r' / r when axisymmetric (2D (r, z)):
        the varying function of a fem.assembly SplitCoefficient (2D assemble_stiffness, 3D Lagrange stiffness) on the
        layer's elements."""
        tensor = np.asarray(tensor)
        d = self.dimensions
        if tensor.ndim != 3 or tensor.shape[1:] != (d, d):
            raise ValueError(f'infinite elements: the stiffness tensor must be per element (n_elements, {d}, {d}), '
                             f'got shape {tensor.shape}')
        if not (np.issubdtype(tensor.dtype, np.floating) or np.issubdtype(tensor.dtype, np.complexfloating)):
            tensor = tensor.astype(np.float64)

        def coefficient(points, elements):
            return self.tensor_factor(points, tensor[np.asarray(elements)][:, None, :, :], axisymmetric)
        return coefficient

    def curl_tensor_factor(self, points, tensor=None) -> np.ndarray:
        """(..., 3, 3) F^T C F / det F at points (..., 3) (3D maps only): the mapped curl-curl coefficient of a Nedelec
        (H(curl)) unknown (module header; C (..., 3, 3) broadcast against the points, None = the identity; complex C
        gives a complex factor); components written out. The vector-mass factor det F F^-1 C F^-T is tensor_factor."""
        if self.dimensions != 3:
            raise ValueError('infinite elements: the Nedelec curl factor F^T C F / det F needs a 3D map (a 2D curl '
                             'is a scalar: its factor is C / det F)')
        _, forward, _, determinant = self.jacobian(points)
        if tensor is None:
            product = forward.swapaxes(-1, -2)   # F^T C with C = I
        else:
            tensor = np.asarray(tensor)
            tensor = np.broadcast_to(tensor, np.broadcast_shapes(tensor.shape, forward.shape))
            product = np.empty(tensor.shape, dtype=np.result_type(tensor.dtype, np.float64))
            for row in range(3):
                for column in range(3):
                    product[..., row, column] = sum(forward[..., k, row] * tensor[..., k, column] for k in range(3))
        scale = 1.0 / determinant
        result = np.empty(product.shape, dtype=product.dtype)
        for row in range(3):
            for column in range(3):
                result[..., row, column] = scale * sum(product[..., row, k] * forward[..., k, column]
                                                       for k in range(3))
        return result

    def curl_coefficient(self, tensor):
        """Callable f(points (m, q, 3), elements (m,)) -> (m, q, 3, 3) F^T nu F / det F of the per-element nu over the
        whole mesh ((n_elements,) isotropic, (n_elements, 3) diagonal or (n_elements, 3, 3) symmetric; real or complex,
        kept): the varying function of a fem.assembly SplitCoefficient for the curl-curl term of
        fem.assembly3d.nedelec_blocks_3d on the layer's elements (3D maps only)."""
        tensor = self._element_tensors(tensor, 'curl')

        def coefficient(points, elements):
            return self.curl_tensor_factor(points, _expanded(tensor[np.asarray(elements)])[:, None, :, :])
        return coefficient

    def vector_mass_coefficient(self, tensor):
        """Callable f(points (m, q, 3), elements (m,)) -> (m, q, 3, 3) det F F^-1 sigma F^-T of the per-element sigma
        over the whole mesh (forms of curl_coefficient): the varying function of a SplitCoefficient for the vector mass
        term (conductivity, j omega sigma, gauge) of fem.assembly3d.nedelec_blocks_3d on the layer's elements (3D maps
        only; the 2D / 3D scalar stiffness takes stiffness_coefficient)."""
        tensor = self._element_tensors(tensor, 'vector mass')

        def coefficient(points, elements):
            return self.tensor_factor(points, _expanded(tensor[np.asarray(elements)])[:, None, :, :])
        return coefficient

    def _element_tensors(self, tensor, what) -> np.ndarray:
        """Per-element (n_elements,) / (n_elements, 3) / (n_elements, 3, 3) values of a Nedelec layer coefficient,
        float64 unless complex (3D maps only; expanded to 3 x 3 per chunk by _expanded, never over the mesh)."""
        if self.dimensions != 3:
            raise ValueError(f'infinite elements: the Nedelec {what} coefficient needs a 3D map')
        tensor = np.asarray(tensor)
        if tensor.ndim not in (1, 2, 3) or tensor.shape[1:] not in ((), (3,), (3, 3)):
            raise ValueError(f'infinite elements: the {what} coefficient must be per element (n_elements,), '
                             f'(n_elements, 3) or (n_elements, 3, 3), got shape {tensor.shape}')
        if tensor.shape[0] != self.layer.shape[0]:
            raise ValueError(f'infinite elements: the {what} coefficient has {tensor.shape[0]} elements, the mesh '
                             f'{self.layer.shape[0]}')
        if not np.iscomplexobj(tensor):
            tensor = tensor.astype(np.float64, copy=False)
        return tensor

    def gradient_transform(self, points, gradients) -> tuple:
        """(physical gradients F^-T g (..., d), volume factor det F (...,)) of reference gradients g (..., d) at
        points (..., d)."""
        _, _, inverse, determinant = self.jacobian(points)
        d = self.dimensions
        physical = np.empty(np.broadcast_shapes(np.shape(gradients), inverse.shape[:-1]))
        for row in range(d):
            physical[..., row] = sum(inverse[..., k, row] * gradients[..., k] for k in range(d))
        return physical, determinant

    def curl_transform_2d(self, values, gradients, points, axisymmetric) -> tuple:
        """(Q' (m, q, 2, n), weight factor (m, q), mapped points (m, q, 2)) of Lagrange values (q, n) and physical
        gradients (m, q, n, 2) at points (m, q, 2): B' of each basis function at the mapped point (module header:
        planar F Q / det F, axisymmetric (F / det F) Rax (grad + phi F^T e_r / r')) and the factor turning the
        element's weights into mapped ones (planar det F; axisymmetric det F r' / r: the weights already hold r)."""
        if self.dimensions != 2:
            raise ValueError('curl_transform_2d needs a 2D infinite-element map')
        mapped, forward, _, determinant = self.jacobian(points)
        f00, f01 = forward[..., 0, 0][..., None], forward[..., 0, 1][..., None]
        f10, f11 = forward[..., 1, 0][..., None], forward[..., 1, 1][..., None]
        scale = 1.0 / determinant[..., None]
        if axisymmetric:
            radius = mapped[..., 0:1]
            if not (radius > 0.0).all():
                raise ValueError('infinite elements: an axisymmetric layer quadrature point maps onto the axis')
            gradient_r = gradients[..., 0] + values[None] * f00 / radius
            gradient_z = gradients[..., 1] + values[None] * f01 / radius
            first, second = -gradient_z, gradient_r            # Rax G
            factor = determinant * mapped[..., 0] / points[..., 0]
        else:
            first, second = gradients[..., 1], -gradients[..., 0]   # Q = (dA/dy, -dA/dx)
            factor = determinant
        operator = np.empty(gradients.shape[:2] + (2,) + gradients.shape[2:3])
        operator[..., 0, :] = (f00 * first + f01 * second) * scale
        operator[..., 1, :] = (f10 * first + f11 * second) * scale
        return operator, factor, mapped

    def text(self) -> str:
        """'spherical about (x, y, z), r0 1.5 mm, w 0.6 mm' or the Cartesian faces with their thicknesses (logs)."""
        parts = []
        if self.radial_axes:
            parts.append(f"{self.kind} about ({', '.join(f'{value:.6g}' for value in self.center)}) m, r0 "
                         f"{self.radius:.6g} m, thickness {self.thickness.get('radial', 0.0):.6g} m, pole "
                         f'{self.radial_pole:.6g} m')
        for face in self.layer_faces:
            parts.append(f'{face} thickness {self.thickness[face]:.6g} m, pole {self.poles[face]:.6g} m')
        return '; '.join(parts)

    def check_symmetry(self, source_points, destination_points, symmetry, extent, label) -> None:
        """ValueError (naming label) unless the stretch commutes with a periodic / sector map (a
        fem.periodic_constraints.SymmetryMap with points()): the mapped source points (n, d) taken through `symmetry`
        land on the mapped destination points (n, d, the source points' partners) within SYMMETRY_RTOL x max(extent,
        |mapped point|) [m]; pairs on or beyond the outer surface are skipped (held at the far field). Then the
        Jacobian commutes too (F(T x) R = R F(x)), so dofs tied across the cut see one mapped exterior: a translation
        needs a cartesian layer that does not stretch the periodic faces, a rotation a radial layer about the
        rotation axis."""
        source_points = np.asarray(source_points, dtype=np.float64)
        destination_points = np.asarray(destination_points, dtype=np.float64)
        keep = ~(self.on_outer_surface(source_points) | self.on_outer_surface(destination_points))
        if not keep.any():
            return
        mapped_source = self.jacobian(source_points[keep])[0]
        mapped_destination = self.jacobian(destination_points[keep])[0]
        image = symmetry.points(mapped_source)
        scale = np.maximum(float(extent), np.abs(mapped_destination).max(axis=1))
        miss = np.abs(image - mapped_destination).max(axis=1) > SYMMETRY_RTOL * scale
        if miss.any():
            where = np.round(destination_points[keep][int(np.argmax(miss))], 12).tolist()
            raise ValueError(f'{label}: the infinite-element layer is not stretched alike on both sides of the cut '
                             f"(first mismatch at {where} m): a translation needs a 'cartesian' layer that does not "
                             'stretch the periodic faces, a rotation a radial layer about the rotation axis')


def _expanded(values) -> np.ndarray:
    """(m, 3, 3) tensors of per-element values (m,) isotropic, (m, 3) diagonal or (m, 3, 3) (returned as given)."""
    if values.ndim == 3:
        return values
    full = np.zeros((values.shape[0], 3, 3), dtype=values.dtype)
    for axis in range(3):
        full[:, axis, axis] = values if values.ndim == 1 else values[:, axis]
    return full


def radial_axes_of(kind, dimensions, axisymmetric=False, axis=None) -> tuple:
    """Axes stretched radially by a layer kind: cartesian (); cylindrical: 2D planar (0, 1), axisymmetric () (r and z
    stretched separately), 3D the two axes normal to `axis` ('x' / 'y' / 'z'); spherical: 3D (0, 1, 2), axisymmetric
    (0, 1) about a centre on the axis; ValueError for a planar 2D 'spherical' layer."""
    if kind not in INFINITE_ELEMENT_KINDS:
        raise ValueError(f"infinite elements: geometry type must be one of {', '.join(INFINITE_ELEMENT_KINDS)}, got "
                         f'{kind!r}')
    if kind == 'cartesian':
        return ()
    if dimensions == 2:
        if kind == 'cylindrical':
            return () if axisymmetric else (0, 1)
        if not axisymmetric:
            raise ValueError("infinite elements: a planar 2D model has no 'spherical' layer (a circle in the plane is "
                             "the cross-section of a cylinder): use 'cylindrical'")
        return (0, 1)
    if kind == 'spherical':
        return (0, 1, 2)
    if axis not in AXES:
        raise ValueError(f"infinite elements: a cylindrical 3D layer needs its axis 'x', 'y' or 'z', got {axis!r}")
    return tuple(index for index in range(3) if AXES[index] != axis)


def _components(element_nodes, elements, n_points) -> np.ndarray:
    """Int64 (n_elements,) connected component of every listed element (bool mask) through shared nodes, -1 off it."""
    import scipy.sparse
    from scipy.sparse.csgraph import connected_components
    listed = np.flatnonzero(elements)
    labels = np.full(elements.size, -1, dtype=np.int64)
    if not listed.size:
        return labels
    corners = element_nodes[listed]
    rows = np.repeat(np.arange(listed.size), corners.shape[1])
    incidence = scipy.sparse.csr_matrix((np.ones(rows.size), (rows, corners.ravel())), shape=(listed.size, n_points))
    _, found = connected_components(incidence @ incidence.T, directed=False)
    labels[listed] = found
    return labels


def infinite_element_map(points, element_nodes, window_elements, layer, kind, center, axis=None, pole_distance=0.0,
                         axisymmetric=False, window=None, label='infinite elements',
                         model_check=STRICT) -> InfiniteElementMap:
    """InfiniteElementMap of a mesh (corner nodes points (n_points, d), element_nodes (n_elements, d + 1)) whose bool
    `layer` elements form the infinite-element layer: the modelled region (`inner`) is the connected part of the other
    window elements holding the element nearest the centre, the rest (`outside`) lies beyond the layer; inner box /
    radius = the inner region's node bounds / largest radius, thickness = the layer nodes' extent beyond them, pole per
    part = pole_distance (> 0) or the thickness (0: the outer surface at infinity). ValueError when the layer is
    empty, does not separate the inner region from the outside, an element between the surfaces is not in the layer,
    or the pole is closer than the thickness. A radial layer whose inner surface is no circle / sphere about the centre
    goes to model_check.refuse (core.model_check): stretched from the largest inner radius when overridden."""
    points = np.asarray(points, dtype=np.float64)
    element_nodes = np.asarray(element_nodes, dtype=np.int64)
    dimensions = points.shape[1]
    window_elements = np.asarray(window_elements, dtype=bool)
    layer = np.asarray(layer, dtype=bool) & window_elements
    center = np.asarray(center, dtype=np.float64).reshape(-1)
    if center.size != dimensions:
        raise ValueError(f'{label}: the centre needs {dimensions} coordinates, got {center.size}')
    radial_axes = radial_axes_of(kind, dimensions, axisymmetric, axis)
    if axisymmetric and kind == 'spherical' and abs(center[0]) > 0.0:
        raise ValueError(f'{label}: an axisymmetric spherical layer is centred on the axis: centre r (x) must be 0, '
                         f'got {center[0]:.6g} m')
    if not layer.any():
        raise ValueError(f'{label}: the layer selects no window element')
    extent = float(np.max(points.max(axis=0) - points.min(axis=0)))
    tolerance = 1e-9 * extent
    others = window_elements & ~layer
    centroids = points[element_nodes].mean(axis=1)
    labels = _components(element_nodes, others, points.shape[0])
    candidates = np.flatnonzero(others)
    if not candidates.size:
        raise ValueError(f'{label}: every window element is in the layer: nothing is left to model inside it')
    nearest = candidates[np.argmin(np.sum((centroids[candidates] - center) ** 2, axis=1))]
    inner = others & (labels == labels[nearest])
    outside = others & ~inner
    inner_nodes = np.unique(element_nodes[inner])
    layer_nodes = np.unique(element_nodes[layer])
    shared = np.intersect1d(inner_nodes, layer_nodes)
    if not shared.size:
        raise ValueError(f'{label}: the layer does not touch the region around the centre: it must enclose it')
    if np.intersect1d(np.unique(element_nodes[outside]), inner_nodes).size:
        raise ValueError(f'{label}: the region around the centre touches elements beyond the layer: the layer must '
                         'enclose it completely (except on mirror planes)')
    thickness, poles = {}, {}
    radius = radial_pole = 0.0
    round_surface = True

    def pole_of(width, where):
        if pole_distance > 0.0:
            if pole_distance < width * (1.0 - 1e-9):
                raise ValueError(f'{label}: pole distance {pole_distance:.6g} m is shorter than the layer thickness '
                                 f'{width:.6g} m ({where}): give >= the thickness, or 0 (outer surface at infinity)')
            return float(max(pole_distance, width))
        return float(width)

    if radial_axes:
        axes = np.asarray(radial_axes)
        rho = np.sqrt(np.sum((points[:, axes] - center[axes]) ** 2, axis=1))
        radius = float(rho[inner_nodes].max())
        outer_radius = float(rho[layer_nodes].max())
        width = outer_radius - radius
        if not width > tolerance:
            raise ValueError(f'{label}: the layer reaches no farther from the centre than the region inside it')
        if len(radial_axes) == dimensions:   # a pure radial layer: its inner surface is a circle / sphere
            interface = rho[shared]
            if float(interface.max() - interface.min()) > _SURFACE_SPREAD * radius:
                round_surface = False
                model_check.refuse(
                    f'{label}: the inner surface of the {kind} layer is no circle / sphere about the centre '
                    f"({', '.join(f'{value:.6g}' for value in center)}) m: its node radii range "
                    f'{float(interface.min()):.6g} .. {float(interface.max()):.6g} m (check the centre)',
                    'the layer is stretched only beyond the largest of these radii and is ordinary space nearer in; '
                    'where its outer surface lies nearer than the largest outer radius the model ends there at a '
                    'finite distance, so the field near the layer and the totals are less accurate')
        thickness['radial'] = width
        radial_pole = pole_of(width, 'radial')
    bounds = [0.0] * (2 * dimensions)
    for axis_index in range(dimensions):
        bounds[axis_index] = float(points[inner_nodes, axis_index].min())
        bounds[dimensions + axis_index] = float(points[inner_nodes, axis_index].max())
    for axis_index in (index for index in range(dimensions) if index not in radial_axes):
        low = float(points[layer_nodes, axis_index].min())
        high = float(points[layer_nodes, axis_index].max())
        for face, width in ((f'{AXES[axis_index]}_lo', bounds[axis_index] - low),
                            (f'{AXES[axis_index]}_hi', high - bounds[dimensions + axis_index])):
            if width > tolerance:
                thickness[face] = width
                poles[face] = pole_of(width, face)
    if axisymmetric and 'x_lo' in poles:
        raise ValueError(f'{label}: an axisymmetric layer cannot lie on x_lo (r < 0): the axis is there')
    mapping = InfiniteElementMap(kind=kind, center=tuple(float(value) for value in center),
                                 radial_axes=tuple(int(axis_index) for axis_index in radial_axes), radius=radius,
                                 radial_pole=radial_pole, bounds=tuple(bounds), poles=poles, thickness=thickness,
                                 layer=layer, inner=inner, outside=outside)
    _check_layer_depths(mapping, points, element_nodes, tolerance, label, round_surface)
    return mapping


def _depths(mapping, nodes_points) -> np.ndarray:
    """(..., ) largest depth into any part of the layer of points (..., d) (negative: inside the inner surfaces)."""
    d = mapping.dimensions
    depth = np.full(nodes_points.shape[:-1], -np.inf)
    for axis in mapping.cartesian_axes:
        for face, sign, edge in ((f'{AXES[axis]}_lo', -1.0, mapping.bounds[axis]),
                                 (f'{AXES[axis]}_hi', 1.0, mapping.bounds[d + axis])):
            if face in mapping.poles:
                depth = np.maximum(depth, sign * (nodes_points[..., axis] - edge))
    if mapping.radial_axes:
        axes = np.asarray(mapping.radial_axes)
        rho = np.sqrt(np.sum((nodes_points[..., axes] - np.asarray(mapping.center)[axes]) ** 2, axis=-1))
        depth = np.maximum(depth, rho - mapping.radius)
    return depth


def _check_layer_depths(mapping, points, element_nodes, tolerance, label, round_surface) -> None:
    """Every layer element reaches into the layer (some corner deeper than the tolerance; on a pure radial layer also
    one with every corner on the inner surface: it fills a notch between the facets, where the map is the identity; not
    judged without a round_surface, an overridden refusal of infinite_element_map);
    every outside element lies beyond the layer's outer surface (each corner at least the thickness deep)."""
    corners = points[element_nodes]
    depth = _depths(mapping, corners)                      # (n_elements, d + 1)
    shallow = mapping.layer & ~(depth.max(axis=1) > tolerance)
    if len(mapping.radial_axes) == mapping.dimensions:
        shallow &= depth.min(axis=1) < -max(tolerance, _SURFACE_SPREAD * mapping.radius)
    if round_surface and shallow.any():
        raise ValueError(f'{label}: {int(shallow.sum())} layer element(s) lie inside the inner surface of the layer '
                         '(the layer selection overlaps the modelled region, or the centre is wrong)')
    if mapping.outside.any():
        widths = [width for width in mapping.thickness.values()]
        if mapping.radial_axes and len(mapping.radial_axes) == mapping.dimensions:
            reach = mapping.thickness['radial'] - tolerance
            between = mapping.outside & ~(depth.min(axis=1) >= reach)
        else:
            between = mapping.outside & ~(depth.max(axis=1) >= min(widths) - tolerance)
        if between.any():
            raise ValueError(f'{label}: {int(between.sum())} element(s) beyond the region around the centre are '
                             'neither in the layer nor beyond its outer surface: the layer must be a closed shell '
                             '(add those parts to its selection)')


# ---- rectangular cells (the 2D tensor-grid DiffusionSystem physics) ----
# A 'cartesian' layer on rectangular cells is the same separable map per axis, F = diag(g_x(x), g_y(y)), built into the
# FV geometry instead of a coefficient (TensorLayerStretch; core.fv_diffusion.DiffusionSystem.set_coordinate_stretch):
# the scalar operator det F F^-1 C F^-T = diag(c_xx g_y / g_x, c_yy g_x / g_y) is, cell by cell, a length 1 / g_x along
# x (half-cell ratios) times an area g_y across it (transverse face-area factors), so any diagonal c works unchanged.
# Cell values are treated as P1 nodes in the layer: a link between two centres (and the outermost half, from the last
# centre to the outer face held at 0) has the resistance (link length)^2 / int_link (1 / g) of a field linear in the
# depth s (exact for the far field of a 2D dipole near the pole, u ~ P - s, as the element layer's P1 / P2), split
# equally over the link's two halves (a modelled cell keeps its own half: its ratio stays 1); a cell's transverse area
# is int_cell g (the mapped width), except the outer half of the outermost cell, which takes int g ((w - s) / (w -
# s_c))^2 (the same linear profile down to 0 at the face: finite where int g diverges at the pole). The outer faces the
# layer reaches are held at 0 (ground at infinity, or the grounded box at w P / (P - w) for a finite pole).
@dataclass(frozen=True, eq=False)
class TensorLayerStretch:
    """Cartesian infinite-element layer of a 2D rectangular-cell window (module notes above): layer host bool (wx, wy)
    of its cells, inner (i0, i1, j0, j1) the half-open index box of the modelled region, bounds (x_lo, y_lo, x_hi, y_hi)
    of that box [m] from the window's lower corner, poles / thickness {face: P / w [m]} of the faces the layer reaches,
    half_ratios per axis (lower (n,), upper (n,)) and area_factors per axis (n,) (host float64, 1 off the layer), as
    DiffusionSystem.set_coordinate_stretch takes them."""
    layer: np.ndarray
    inner: tuple
    bounds: tuple
    poles: dict
    thickness: dict
    half_ratios: tuple
    area_factors: tuple

    @property
    def layer_faces(self) -> tuple:
        """Window faces the layer reaches (stretched, held at 0)."""
        return tuple(sorted(self.poles))


def _axis_stretch(widths, low, high, pole_distance, axis_name, label):
    """(lower ratios, upper ratios, area factors (n,), {face: pole}, {face: thickness}) along one axis of cell widths
    (n,) [m] whose cells low..high - 1 are the modelled region (cells before / after it: the layer's lo / hi side)."""
    widths = np.asarray(widths, dtype=np.float64)
    count = widths.size
    edges = np.concatenate(([0.0], np.cumsum(widths)))
    centres = 0.5 * (edges[:-1] + edges[1:])
    sides = {}   # 'lo' / 'hi' -> (sign, inner edge, pole)
    poles, thickness = {}, {}
    for side, present, edge, width in (('lo', low > 0, edges[low], edges[low] - edges[0]),
                                       ('hi', high < count, edges[high], edges[-1] - edges[high])):
        if not present:
            continue
        if pole_distance > 0.0 and pole_distance < width * (1.0 - 1e-9):
            raise ValueError(f'{label}: pole distance {pole_distance:.6g} m is shorter than the layer thickness '
                             f'{width:.6g} m ({axis_name}_{side}): give >= the thickness, or 0 (outer surface at '
                             'infinity)')
        pole = float(max(pole_distance, width)) if pole_distance > 0.0 else float(width)
        sides[side] = (-1.0 if side == 'lo' else 1.0, float(edge), pole)
        poles[f'{axis_name}_{side}'] = pole
        thickness[f'{axis_name}_{side}'] = float(width)

    def depth_range(side, x_a, x_b):
        """Depths (s_near, s_far) into `side` of the part of [x_a, x_b] beyond its inner edge (None: none)."""
        sign, edge, _ = sides[side]
        s_a, s_b = sign * (x_a - edge), sign * (x_b - edge)
        near, far = max(min(s_a, s_b), 0.0), max(s_a, s_b)
        return (near, far) if far > near else None

    def inverse_slope_integral(x_a, x_b):
        """int_{x_a}^{x_b} 1 / g dx (1 / g = ((P - s) / P)^2 in the layer, 1 inside)."""
        total = x_b - x_a
        for side, (_, _, pole) in sides.items():
            part = depth_range(side, x_a, x_b)
            if part is not None:
                near, far = part
                total += ((pole - near) ** 3 - (pole - far) ** 3) / (3.0 * pole * pole) - (far - near)
        return total

    def mapped(side, depth):
        pole = sides[side][2]
        return depth * pole / (pole - depth)

    lower, upper, area = np.ones(count), np.ones(count), np.ones(count)
    modelled = np.zeros(count, dtype=bool)
    modelled[low:high] = True
    links = [k for k in range(count - 1) if not (modelled[k] and modelled[k + 1])]
    for k in links:   # interior faces with a layer cell on either side
        link = centres[k + 1] - centres[k]
        total = link * link / inverse_slope_integral(centres[k], centres[k + 1])   # half lengths L_k / 2 + L_k+1 / 2
        if modelled[k]:
            lower[k + 1] = (total - 0.5 * widths[k]) / (0.5 * widths[k + 1])
        elif modelled[k + 1]:
            upper[k] = (total - 0.5 * widths[k + 1]) / (0.5 * widths[k])
        else:
            lower[k + 1] = upper[k] = total / link
    for side, cell, face_edge in (('lo', 0, edges[0]), ('hi', count - 1, edges[-1])):
        if side not in sides:
            continue
        half = 0.5 * widths[cell]
        ratio = half / inverse_slope_integral(min(face_edge, centres[cell]), max(face_edge, centres[cell]))
        if side == 'lo':
            lower[cell] = ratio
        else:
            upper[cell] = ratio
    for side, cells in (('lo', range(0, low)), ('hi', range(high, count))):
        if side not in sides:
            continue
        sign, edge, pole = sides[side]
        width = thickness[f'{axis_name}_{side}']
        for cell in cells:
            near, far = sorted(sign * (value - edge) for value in (edges[cell], edges[cell + 1]))
            if far < width * (1.0 - 1e-12):   # an inner layer cell: its mapped width
                area[cell] = (mapped(side, far) - mapped(side, near)) / widths[cell]
                continue
            # the outermost cell: its mapped inner half + its profile-weighted outer half
            centre = sign * (centres[cell] - edge)
            t_0, t_1 = pole - width, pole - centre   # T = P - s over the outer half
            profile = (t_1 - t_0) if t_0 <= 0.0 else (t_1 - t_0 - 2.0 * t_0 * math.log1p((t_1 - t_0) / t_0)
                                                      + t_0 - t_0 * t_0 / t_1)
            outer = pole * pole * profile / (width - centre) ** 2
            area[cell] = (mapped(side, centre) - mapped(side, near) + outer) / widths[cell]
    return lower, upper, area, poles, thickness


def tensor_layer_stretch(widths, layer, pole_distance=0.0, label='infinite elements') -> TensorLayerStretch:
    """TensorLayerStretch of a 2D window of cell widths (dx (wx,), dy (wy,)) [m] whose host bool (wx, wy) `layer`
    cells form the cartesian layer: the window minus one inner box of cells (a frame, or part of one: sides without
    layer cells stay unstretched); pole per reached face = pole_distance (> 0, >= that face's thickness) or the
    thickness (0: the outer surface at infinity). ValueError when the layer is empty, fills the window, is not the
    window minus a box, or a pole is closer than its thickness."""
    widths = tuple(np.asarray(values, dtype=np.float64).reshape(-1) for values in widths)
    if len(widths) != 2:
        raise ValueError(f'{label}: a layer of rectangular cells needs the x and y cell widths (2D), got '
                         f'{len(widths)} axes')
    shape = tuple(values.size for values in widths)
    layer = np.asarray(layer, dtype=bool)
    if layer.shape != shape:
        raise ValueError(f'{label}: the layer mask has shape {layer.shape}, the window {shape}')
    if not layer.any():
        raise ValueError(f'{label}: the layer selects no window cell')
    modelled = ~layer
    if not modelled.any():
        raise ValueError(f'{label}: every window cell is in the layer: nothing is left to model inside it')
    box = []
    for axis in range(2):
        present = np.flatnonzero(modelled.any(axis=1 - axis))
        box.append((int(present[0]), int(present[-1]) + 1))
    expected = np.ones(shape, dtype=bool)
    expected[box[0][0]:box[0][1], box[1][0]:box[1][1]] = False
    if not np.array_equal(layer, expected):
        raise ValueError(f"{label}: a 'cartesian' layer on rectangular cells is the window minus one inner box of "
                         'cells (a frame of rectangles reaching the window faces; sides without layer cells stay '
                         f'unstretched), but {int(np.count_nonzero(layer != expected))} cells differ from the frame '
                         f'around cells x {box[0][0]}..{box[0][1] - 1}, y {box[1][0]}..{box[1][1] - 1}: a ring / shell '
                         'layer needs a triangle mesh')
    pole_distance = float(pole_distance)
    if not (math.isfinite(pole_distance) and pole_distance >= 0.0):
        raise ValueError(f'{label}: pole_distance must be finite and >= 0, got {pole_distance!r}')
    ratios, areas, poles, thickness, bounds = [], [], {}, {}, [0.0] * 4
    for axis, ((low, high), axis_widths) in enumerate(zip(box, widths)):
        lower, upper, area, axis_poles, axis_thickness = _axis_stretch(axis_widths, low, high, pole_distance,
                                                                       AXES[axis], label)
        ratios.append((lower, upper))
        areas.append(area)
        poles.update(axis_poles)
        thickness.update(axis_thickness)
        bounds[axis] = float(np.sum(axis_widths[:low]))
        bounds[2 + axis] = float(np.sum(axis_widths[:high]))
    return TensorLayerStretch(layer=layer, inner=(box[0][0], box[0][1], box[1][0], box[1][1]), bounds=tuple(bounds),
                              poles=poles, thickness=thickness, half_ratios=tuple(ratios), area_factors=tuple(areas))


class TensorInfiniteLayer:
    """Runtime cartesian layer of a 2D rectangular-cell DiffusionSystem physics (magnetostatics, electrostatics /
    electric_currents tensor solvers): the TensorLayerStretch of the window, its device bool window mask `mask` (cell
    fields read 0 there: zero_fields) and the reached faces (held at 0: checked_face_bc). bind(system) puts the stretch
    into a prepared system (again after every prepare: DiffusionSystem.prepare drops it)."""

    def __init__(self, system, mask_window, pole_distance, label):
        from ..core.backend import to_host
        self.label = label
        self.stretch = tensor_layer_stretch((system.dx_window, system.dy_window),
                                            np.asarray(to_host(mask_window), dtype=bool), pole_distance, label)
        self.window_shape = tuple(system.window_shape)
        self.mask = system.xp.asarray(self.stretch.layer)
        self.keep = ~self.mask   # device bool: multiplies the cell fields (0 in the layer)

    @property
    def faces(self) -> tuple:
        return self.stretch.layer_faces

    def bind(self, system) -> None:
        """Stretch the prepared system's geometry (half-cell ratios and transverse face areas); ValueError when its
        window changed shape since the layer was built."""
        if tuple(system.window_shape) != self.window_shape:
            raise ValueError(f'{self.label}: the window changed from {self.window_shape} to {system.window_shape} '
                             'cells since the infinite-element layer was set: set it again')
        system.set_coordinate_stretch(self.stretch.half_ratios, self.stretch.area_factors)

    def checked_face_bc(self, face, bc, ground):
        """The BC to keep on `face`: `bc` on a face the layer does not reach, `ground` (the caller's Dirichlet 0) on a
        reached one, where only Dirichlet 0 or Neumann 0 are accepted (the face lies at infinity); ValueError
        otherwise."""
        if face not in self.stretch.poles:
            return bc
        trivial = ((bc.kind == 'dirichlet' and bc.value == 0.0 and bc.conductance_factor == 1.0)
                   or (bc.kind == 'neumann' and bc.value == 0.0))
        if not trivial:
            raise ValueError(f'{self.label}: {face} is an outer face of the infinite-element layer (held at 0, the '
                             f'ground at infinity): it takes no {bc.kind} condition of value {bc.value!r} / external '
                             f'{bc.external!r}; keep face conditions off the faces the layer reaches')
        return ground

    def zero_fields(self, *arrays) -> None:
        """Set the layer cells of window arrays (wx, wy) to 0 in place (their values are stretched-coordinate ones)."""
        for array in arrays:
            if array is not None:
                array *= self.keep
