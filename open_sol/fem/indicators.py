"""Error indicators on triangle and tetrahedron meshes: eta^2 per element of a scalar Lagrange solution (element
residual + Kelly facet jumps of the normal flux C grad u . n, energy-norm weighted, P1 / P2) and the edge sampling of
both sides of an edge that the em_modes jumps (tangential H, normal D), the solids, plate and shell share (tetrahedra:
indicators3d.FaceSides, the same interface). Host numpy."""
import math
from collections import namedtuple
from dataclasses import dataclass, replace

import numpy as np

from .elements import (REFERENCE_GRADIENTS, _inverse_2x2, barycentric, curved_elements, edge_geometry,
                       edge_reference_points, element_geometry, lagrange_basis, nedelec_basis, physical_gradients,
                       piola_vectors)
from .fixed_pattern import scatter_add
from .quadrature import CURVED_DEGREE, gauss_line, triangle_rule

EDGE_DEGREE = 4          # Gauss rule along edges (jumps of P2 fluxes are linear: squared quadratic)
RESIDUAL_DEGREE = 4      # element rule of the residual integral (CURVED_DEGREE on curved elements)
CHUNK_ITEMS = 32768      # edges / elements per evaluation block
SOURCE_TOLERANCE = 1e-2    # CarriedFlux: a node whose load of j is below this x its element parts has no source of j


def element_sizes(mesh) -> np.ndarray:
    """Float64 (n_elements,) equilateral-equivalent edge length sqrt(4 A / sqrt(3)) of the straight elements [m]."""
    corners = mesh.points[mesh.triangles]
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    area = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    return np.sqrt(4.0 * area / math.sqrt(3.0))


def element_diameters(mesh) -> np.ndarray:
    """Float64 (n_elements,) longest straight edge [m]."""
    corners = mesh.points[mesh.triangles]
    return np.max(np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2), axis=1)


@dataclass(frozen=True, eq=False)
class EdgeSides:
    """Mesh edges sampled at Gauss points with the elements on both sides (second -1: one-sided, an outline of the
    element set): local edge indices, points, weights |dx/dt| w (sum = edge length), unit normals out of side 0."""
    edges: np.ndarray        # int64 (k,)
    elements: np.ndarray     # int64 (k, 2)
    local: np.ndarray        # int64 (k, 2) local edge index of the edge in each side's element (-1 without)
    signs: np.ndarray        # int8 (k, 2) mesh.edge_signs of that local edge (0 without)
    t: np.ndarray            # (q,) parameters from the lower to the higher node
    points: np.ndarray       # (k, q, 2) [m]
    weights: np.ndarray      # (k, q) [m]
    normals: np.ndarray      # (k, q, 2)
    lengths: np.ndarray      # (k,) [m]

    @property
    def facets(self) -> np.ndarray:
        """The mesh facets (edges) sampled: the dimension-free name of FaceSides too."""
        return self.edges

    @property
    def two_sided(self) -> np.ndarray:
        return self.elements[:, 1] >= 0

    def trace_values(self, order, nodal) -> np.ndarray:
        """(k, q, ...) values at the points of P1 / P2 trace node values (k, 2 | 3, ...) (lower node, higher node, edge:
        interface_layers.facet_trace_dofs)."""
        from .interface_layers import trace_basis
        return np.einsum('qn,kn...->kq...', trace_basis(order, np.asarray(self.t))[0], nodal)

    def reference_points(self, side, rows=None) -> np.ndarray:
        """(k, q, 2) reference points of the sample points in the element of `side` (0 / 1) of the rows (None = all;
        rows of a missing side are invalid)."""
        rows = np.arange(len(self.edges)) if rows is None else np.asarray(rows, dtype=np.int64)
        return edge_reference_points(self.signs[rows, side], np.maximum(self.local[rows, side], 0), self.t)

    def select(self, rows) -> 'EdgeSides':
        """The rows `rows` (int indices or bool mask) as an EdgeSides."""
        rows = np.flatnonzero(rows) if np.asarray(rows).dtype == bool else np.asarray(rows, dtype=np.int64)
        return EdgeSides(edges=self.edges[rows], elements=self.elements[rows], local=self.local[rows],
                         signs=self.signs[rows], t=self.t, points=self.points[rows], weights=self.weights[rows],
                         normals=self.normals[rows], lengths=self.lengths[rows])


def edge_sides(mesh, edges, inside, geometry_order=2, degree=EDGE_DEGREE) -> EdgeSides:
    """EdgeSides of mesh edges with at least one element in the bool element set `inside` (others dropped): side 0 an
    element of the set, side 1 the other one when it is in the set too; geometry_order 2 follows curved edges."""
    edges = np.asarray(edges, dtype=np.int64)
    inside = np.asarray(inside, dtype=bool)
    pairs = mesh.edge_elements[edges].astype(np.int64)
    first_in = inside[pairs[:, 0]]
    second_in = (pairs[:, 1] >= 0) & inside[np.maximum(pairs[:, 1], 0)]
    keep = first_in | second_in
    edges, pairs, first_in, second_in = edges[keep], pairs[keep], first_in[keep], second_in[keep]
    side0 = np.where(first_in, pairs[:, 0], pairs[:, 1])
    side1 = np.where(first_in & second_in, pairs[:, 1], -1)
    elements = np.stack([side0, side1], axis=1)
    local = np.full(elements.shape, -1, dtype=np.int64)
    signs = np.zeros(elements.shape, dtype=np.int8)
    for side in (0, 1):
        present = elements[:, side] >= 0
        local[present, side] = np.argmax(mesh.element_edges[elements[present, side]] == edges[present, None], axis=1)
        signs[present, side] = mesh.edge_signs[elements[present, side], local[present, side]]
    t, gauss_weights = gauss_line(degree + (2 if geometry_order == 2 else 0))
    points, line_jacobians, tangents = edge_geometry(mesh, edges, t, order=geometry_order)
    weights = gauss_weights[None, :] * line_jacobians
    normals = np.stack([tangents[..., 1], -tangents[..., 0]], axis=-1)
    centroids = mesh.points[mesh.triangles[side0]].mean(axis=1)
    middle = points.mean(axis=1)
    outward = np.einsum('kc,kc->k', middle - centroids, normals.mean(axis=1)) >= 0.0
    normals = np.where(outward[:, None, None], normals, -normals)
    return EdgeSides(edges=edges, elements=elements, local=local, signs=signs, t=t, points=points, weights=weights,
                     normals=normals, lengths=weights.sum(axis=1))


def split_sides(sides, cut):
    """EdgeSides / FaceSides with the two-sided rows under the bool mask `cut` replaced by two one-sided rows, each with
    the normal out of its own element: facets across which the field may jump (interface layers, cracks). The other
    rows keep their order and come first."""
    cut = np.asarray(cut, dtype=bool) & sides.two_sided
    if not cut.any():
        return sides
    kept, torn = np.flatnonzero(~cut), np.flatnonzero(cut)
    result = sides.select(np.concatenate([kept, torn, torn]))   # fancy indexing: fresh arrays
    first, second = slice(kept.size, kept.size + torn.size), slice(kept.size + torn.size, None)
    columns = {}
    for name, missing in (('elements', -1), ('local', -1), ('signs', 0)):
        values = getattr(result, name, None)
        if values is not None:
            values[second, 0] = values[second, 1]
            values[first, 1] = values[second, 1] = missing
            columns[name] = values
    normals = np.array(result.normals)
    normals[second] *= -1.0
    return replace(result, normals=normals, **columns)


def lagrange_at(dofs, coefficients, elements, reference_points) -> tuple:
    """(values (k, q), physical gradients (k, q, 2)) of a Lagrange field (coefficients in the DofMap's numbering, real or
    complex) at per-element reference points (k, q, 2) of mesh elements (k,) of the map."""
    elements = np.asarray(elements, dtype=np.int64)
    positions = dofs.element_position[elements]
    if (positions < 0).any():
        raise ValueError('lagrange_at: elements outside the dof map')
    local = np.asarray(coefficients)[dofs.element_dofs[positions]]
    values, reference_gradients = lagrange_basis(dofs.order, reference_points)
    geometry = element_geometry(dofs.mesh, elements, reference_points, dofs.geometry_order)
    gradients = physical_gradients(reference_gradients, geometry.inverse)
    return np.einsum('kqn,kn->kq', values, local), np.einsum('kqnc,kn->kqc', gradients, local)


def nedelec_at(dofs, coefficients, elements, reference_points) -> tuple:
    """(physical vectors (k, q, 2), curls (k, q)) of a Nedelec field (coefficients in the DofMap's numbering) at
    per-element reference points (k, q, 2) of mesh elements (k,) of the map."""
    elements = np.asarray(elements, dtype=np.int64)
    positions = dofs.element_position[elements]
    if (positions < 0).any():
        raise ValueError('nedelec_at: elements outside the dof map')
    local = np.asarray(coefficients)[dofs.element_dofs[positions]]
    mesh = dofs.mesh
    vectors, curls = nedelec_basis(dofs.order, reference_points, mesh.edge_signs[elements][:, None, :])
    geometry = element_geometry(mesh, elements, reference_points, dofs.geometry_order)
    vectors = piola_vectors(vectors, geometry.inverse)
    curls = curls / geometry.determinant[..., None]
    return np.einsum('kqnc,kn->kqc', vectors, local), np.einsum('kqn,kn->kq', curls, local)


def add_edge_terms(eta_squared, sides, terms, compliance=None) -> None:
    """eta_squared (n_elements,) += h_E x share x compliance x terms per edge or face (sides: EdgeSides or
    indicators3d.FaceSides; terms (k,) = int_E |jump|^2 ds, or (k, 2) per side), share 1/2 to each side of a two-sided
    edge, 1 to a one-sided one; compliance None = 1, else per element."""
    terms = np.asarray(terms, dtype=np.float64)
    two_sided = sides.two_sided
    for side in (0, 1):
        present = sides.elements[:, side] >= 0
        elements = sides.elements[present, side]
        side_terms = terms[present, side] if terms.ndim == 2 else terms[present]
        share = np.where(two_sided[present], 0.5, 1.0) * sides.lengths[present] * side_terms
        if compliance is not None:
            share = share * np.asarray(compliance, dtype=np.float64)[elements]
        scatter_add(eta_squared, elements, share)


# ---- scalar diffusion (fem.diffusion.FEMDiffusionSystem, diffusion3d.FEMDiffusionSystem3D) ----
@dataclass(frozen=True, eq=False)
class CarriedFlux:
    """A flux s (u + offset) j that a source-free vector j carries besides -C grad u (Peltier heat S T J), as the solve
    has it: the load int s (u + offset) j . grad v, on linear elements with j per element; else corner_fields.
    carried_load, whose residual is the element mean of s j . grad u (it is in the source density too)."""
    vector: np.ndarray        # s j: (n_elements, d) per element or (n_elements, d + 1, d) at the element corners
    coefficient: np.ndarray   # (n_elements,) s
    carriers: np.ndarray      # bool (n_elements,) j can flow here
    offset: float


def diffusion_indicator(system, tensor, source_density=None, load_flux=None, carried=None,
                        convection=None) -> np.ndarray:
    """eta^2 per mesh element (float64 (n_elements,), 0 off the free active ones) of the last solve of a
    FEMDiffusionSystem[3D] with coefficient tensors (n_elements, d, d): h_K^2 / c_K int_K R^2 with R = f + a (u_ext - u)
    + div(C grad u), plus h_E / c_K int_E J^2 over its facets (edges, tetrahedra: faces; 1/2 per side of an interior
    one), J = (C grad u . n) jump minus surface sources; Neumann / Robin / insulated facets one-sided, Dirichlet and
    held facets none; c_K = the mean diagonal of C; r-weighted when axisymmetric. Point sources are not counted.
    Every other term of the solve is passed in, else its flux jumps read as errors: load_flux g (n_elements, d), or at
    the element corners (n_elements, d + 1, d), the load int g . grad v (C grad u - g instead of C grad u); carried, a
    CarriedFlux; convection b (n_elements, d) of b . grad u. No residual in an infinite-element layer and no jump on
    facets of _untested_facets."""
    tetrahedra = hasattr(system.mesh, 'tets')
    if system.n_solves == 0 or (system.active if tetrahedra else system.dofs) is None:
        raise RuntimeError(f'{system.label()}: the error indicator needs a solve first')
    if tetrahedra:
        from .indicators3d import TetrahedronView
        view = TetrahedronView(system)
    else:
        view = TriangleView(system)
    tensor = np.asarray(tensor, dtype=np.float64)
    count, dimension = tensor.shape[:2]
    held = np.zeros(count, dtype=bool)
    for mask, _, _ in system.held:
        held |= mask
    if system.stretch is not None:   # the operator there is C on the mapped exterior, not the tensor
        held |= system.stretch.layer
    free = view.active & ~held
    diagonal = np.trace(tensor, axis1=1, axis2=2) / dimension
    compliance = np.where(diagonal > 0.0, 1.0 / np.where(diagonal > 0.0, diagonal, 1.0), 0.0)
    density = (np.zeros(count) if source_density is None
               else np.broadcast_to(np.asarray(source_density, dtype=np.float64), (count,)))
    eta_squared = np.zeros(count)
    # div(s (u + offset) j) = s j . grad u: div j = 0, a step of s is a jump; uniform in an element: a convection
    varying = None
    if carried is not None and (view.dofs.order > 1 or carried.vector.ndim == 3):
        varying = carried.vector
    elif carried is not None:
        convection = carried.vector if convection is None else convection + carried.vector
    _add_residuals(eta_squared, view, tensor, density, np.flatnonzero(free), compliance, load_flux, convection, varying)
    _add_flux_jumps(eta_squared, view, tensor, free, held, compliance, load_flux, carried)
    return eta_squared


# One block of a view's residual rule: element ids (k,), u (k, q), grad u (k, q, d), weights (k, q), div(C grad u)
# (k, 1 | q) or None on P1, radii (k, q) when axisymmetric else None, corner weights of the points (q, d + 1), J^-1
# (k, 1 | q, d, d)
RuleBlock = namedtuple('RuleBlock', 'elements values gradients weights divergence radius corners inverse')


class TriangleView:
    """What diffusion_indicator reads of a solved FEMDiffusionSystem: its last assembly's map, the mesh under
    dimension-free names, the solution on elements and beside edges (tetrahedra: indicators3d.TetrahedronView, the
    same names)."""

    def __init__(self, system):
        mesh, self.dofs = system.mesh, system.dofs
        self.system, self.mesh = system, mesh
        self.values = system.values[self.dofs.global_ids]
        self.active = np.zeros(mesh.n_elements, dtype=bool)
        self.active[self.dofs.elements] = True
        self.nodes = mesh.triangles
        self.facets, self.facet_elements, self.element_facets = mesh.edges, mesh.edge_elements, mesh.element_edges
        self.conditions = list(system._all_edge_conditions())   # (edges, condition, sequence)
        self.axisymmetric = system.axisymmetric

    def diameters(self) -> np.ndarray:
        return element_diameters(self.mesh)

    def rule_blocks(self, elements, tensor):
        """The RuleBlocks of the elements, each at the points of its residual rule."""
        mesh, dofs, u = self.mesh, self.dofs, self.values
        curved = (curved_elements(mesh, elements) if self.system.geometry_order == 2
                  else np.zeros(len(elements), dtype=bool))
        isoparametric = dofs.geometry_order == 2   # the curved group runs on the P2 map
        for group, degree, on_p2_map in ((~curved, RESIDUAL_DEGREE, False), (curved, CURVED_DEGREE, isoparametric)):
            chosen = elements[group]
            rule = triangle_rule(degree)
            basis, reference_gradients = lagrange_basis(dofs.order, rule.points)   # the shared rule: one basis
            corners = barycentric(rule.points)
            for start in range(0, chosen.size, CHUNK_ITEMS):
                chunk = chosen[start:start + CHUNK_ITEMS]
                geometry = element_geometry(mesh, chunk, rule.points, dofs.geometry_order)   # values and weights alike
                local = u[dofs.element_dofs[dofs.element_position[chunk]]]
                values = np.einsum('qn,kn->kq', basis, local)
                gradients = np.einsum('kqnc,kn->kqc', physical_gradients(reference_gradients, geometry.inverse), local)
                weights = rule.weights[None, :] * geometry.determinant
                divergence = None
                if dofs.order == 2:
                    divergence = (_divergence_p2_curved(mesh, local, chunk, tensor, gradients, geometry.inverse)
                                  if on_p2_map else _divergence_p2(mesh, dofs, u, chunk, tensor)[:, None])
                yield RuleBlock(chunk, values, gradients, weights, divergence,
                                geometry.points[..., 0] if self.axisymmetric else None, corners, geometry.inverse)

    def sides(self, facets, inside) -> EdgeSides:
        return edge_sides(self.mesh, facets, inside, self.dofs.geometry_order)

    def beside(self, sides, side, rows) -> tuple:
        """(values (k, q), gradients (k, q, d)) at the sample points of `rows` in their element on `side`."""
        return lagrange_at(self.dofs, self.values, sides.elements[rows, side], sides.reference_points(side, rows))

    def hat_loads(self, elements, vector) -> np.ndarray:
        """(k, n) int_K vector . grad(phi) of the hat functions of the elements' corners, times r when axisymmetric;
        vector (k, d) per element (r: that of the centroid) or (k, d + 1, d) at the corners."""
        corners = self.mesh.points[self.nodes[elements]]
        radii = corners[..., 0] if self.axisymmetric else None
        weighted = vector.ndim == 3 and radii is not None
        if weighted:   # the mean of r x vector, both linear
            vector = (radii.sum(axis=1)[:, None] * vector.sum(axis=1) + np.einsum('kn,knc->kc', radii, vector)) / 12.0
        elif vector.ndim == 3:
            vector = vector.mean(axis=1)
        opposite = np.roll(corners, 1, axis=1) - np.roll(corners, -1, axis=1)   # 2 A grad(phi) = its quarter turn
        load = 0.5 * (opposite[..., 1] * vector[:, None, 0] - opposite[..., 0] * vector[:, None, 1])
        return load if radii is None or weighted else load * radii.mean(axis=1)[:, None]


def _corner_weights(points) -> np.ndarray:
    """(..., d + 1) weights of the element corners at reference points (..., d)."""
    return np.concatenate([1.0 - points.sum(axis=-1, keepdims=True), points], axis=-1)


def _linear_at(vector, elements, corners) -> np.ndarray:
    """(k, 1 | q, d) values of a vector per element (n_elements, d) or at its corners (n_elements, d + 1, d) in the
    elements (k,) at points of corner weights (q, d + 1) or (k, q, d + 1)."""
    values = vector[elements]
    return values[:, None] if values.ndim == 2 else np.einsum('...qn,...nc->...qc', corners, values)


def _add_residuals(eta_squared, view, tensor, density, elements, compliance, load_flux, convection,
                   carried=None) -> None:
    """eta_squared += h_K^2 / c_K int_K R^2 (r dA axisymmetric) on the free elements; carried: the vector of a
    CarriedFlux whose s j . grad u the solve takes as its element mean."""
    system, diameters = view.system, view.diameters()
    for chunk, values, gradients, weights, divergence, radius, corners, inverse in view.rule_blocks(elements, tensor):
        residual = (density[chunk, None] + system.loss_drive[chunk, None]
                    - system.loss_coefficient[chunk, None] * values)
        if divergence is not None:
            residual = residual + divergence
        if load_flux is not None and load_flux.ndim == 3:   # div g, 0 for g per element
            ends = load_flux[chunk]
            residual = residual - np.einsum('kqjc,kjc->kq', inverse, ends[:, 1:] - ends[:, :1])
        if convection is not None:
            residual = residual - np.einsum('kc,kqc->kq', convection[chunk], gradients)
        if carried is not None:
            measure = weights if radius is None else weights * radius
            heat = np.einsum('kq,kq->k', (_linear_at(carried, chunk, corners) * gradients).sum(axis=2), measure)
            residual = residual - (heat / measure.sum(axis=1))[:, None]
        if radius is not None:
            flux_r = np.einsum('kc,kqc->kq', tensor[chunk, 0, :], gradients)
            if load_flux is not None:
                flux_r = flux_r - _linear_at(load_flux, chunk, corners)[..., 0]
            residual = residual + flux_r / np.where(radius > 0.0, radius, np.inf)
            weights = weights * radius
        integral = np.sum(residual ** 2 * weights, axis=1)
        eta_squared[chunk] += diameters[chunk] ** 2 * compliance[chunk] * integral   # chunk indices are unique


def _p2_reference_hessians() -> np.ndarray:
    """(6, 2, 2) constant reference Hessians d2 N / dxi_p dxi_r of the P2 basis (corners 4 g_k g_k^T, midside k
    4 (g_a g_b^T + g_b g_a^T), g = REFERENCE_GRADIENTS)."""
    hessians = np.empty((6, 2, 2))
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        hessians[k] = 4.0 * np.outer(REFERENCE_GRADIENTS[k], REFERENCE_GRADIENTS[k])
        hessians[3 + k] = 4.0 * (np.outer(REFERENCE_GRADIENTS[a], REFERENCE_GRADIENTS[b])
                                 + np.outer(REFERENCE_GRADIENTS[b], REFERENCE_GRADIENTS[a]))
    return hessians


def _divergence_p2_curved(mesh, local, elements, tensor, gradients, inverse) -> np.ndarray:
    """(k, q) div(C grad u) of a P2 field on isoparametric P2 elements at rule points (gradients (k, q, 2) and J^-1
    (k, q, 2, 2) there): H_x = J^-T (H_xi u - sum_c du/dx_c H_xi x_c) J^-1, so linear fields give 0 exactly."""
    hessians = _p2_reference_hessians()
    nodes = np.concatenate([mesh.points[mesh.triangles[elements]],
                            mesh.midside_points[mesh.element_edges[elements]]], axis=1)   # (k, 6, 2), as element_geometry
    field_hessian = np.einsum('kn,npr->kpr', local, hessians)                              # (k, 2, 2)
    geometry_hessian = np.einsum('knc,npr->kcpr', nodes, hessians)                         # (k, 2, 2, 2)
    reference_hessian = field_hessian[:, None] - np.einsum('kqc,kcpr->kqpr', gradients, geometry_hessian)
    mapped_tensor = np.einsum('kqpi,kij,kqrj->kqpr', inverse, tensor[elements], inverse)  # J^-1 C J^-T
    return np.einsum('kqpr,kqpr->kq', mapped_tensor, reference_hessian)


def _divergence_p2(mesh, dofs, u, elements, tensor) -> np.ndarray:
    """div(C grad u) per element of a P2 field from the constant Hessians of its basis on the affine corner map (exact
    on straight elements and P2 fields on affine geometry; curved P2 maps: _divergence_p2_curved)."""
    corners = mesh.points[mesh.triangles[elements]]
    jacobian = np.stack([corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]], axis=2)   # dx_c / dxi_d
    determinant = jacobian[:, 0, 0] * jacobian[:, 1, 1] - jacobian[:, 0, 1] * jacobian[:, 1, 0]
    inverse = _inverse_2x2(jacobian, determinant[:, None, None])   # closed form: no LAPACK loop over 2x2 stacks
    gradients = np.einsum('kdc,nd->knc', inverse, REFERENCE_GRADIENTS)   # grad L_n = J^-T grad_xi L_n
    local = u[dofs.element_dofs[dofs.element_position[elements]]]
    coefficient = tensor[elements]

    def contraction(first, second):   # g_a . C g_b
        return np.einsum('kc,kcd,kd->k', gradients[:, first], coefficient, gradients[:, second])

    result = np.zeros(len(elements))
    for k in range(3):   # corner L_k (2 L_k - 1): tr(C 4 g_k g_k^T); midside 4 L_a L_b: tr(C 4 (g_a g_b^T + g_b g_a^T))
        a, b = (k + 1) % 3, (k + 2) % 3
        result += 4.0 * local[:, k] * contraction(k, k) + 8.0 * local[:, 3 + k] * contraction(a, b)
    return result


def _on_facets(value, facets):
    """A condition value (number or per mesh facet array) on the listed facets."""
    value = np.asarray(value, dtype=np.float64)
    return value if value.ndim == 0 else value[facets]


def _facet_conditions(view) -> tuple:
    """Per mesh facet (held by a Dirichlet condition, inward flux, robin h, robin external): as in the solve a
    Dirichlet condition holds its facets whatever else sits there, and the others add up (convection and radiation)."""
    n_facets = len(view.facets)
    dirichlet = np.zeros(n_facets, dtype=bool)
    value, h, external = np.zeros(n_facets), np.zeros(n_facets), np.zeros(n_facets)
    for facets, condition, _ in view.conditions:
        if not len(facets):
            continue
        if condition.kind == 'dirichlet':
            dirichlet[facets] = True
        elif condition.kind == 'neumann':
            value[facets] += condition.value
        else:   # h (external - u) + h' (external' - u)
            before, added = h[facets], _on_facets(condition.h, facets)
            total, drive = before + added, _on_facets(condition.external, facets)
            external[facets] = np.where(before > 0.0, (before * external[facets] + added * drive)
                                        / np.where(total > 0.0, total, 1.0), drive)
            h[facets] = total
    return dirichlet, value, h, external


def _untested_facets(view):
    """Bool (n_facets,) of the facets whose flux only the reactions of the solve know, None without any: tied electrodes
    and periodic faces, a BEM exterior, conducting shells, films under an electrode, conductances between facing
    surfaces (tetrahedra)."""
    system, periodic, split = view.system, view.system.periodic, view.system.interface_split
    films = None if split is None else split.electrode_sides
    links = getattr(system, 'assembled_links', {})
    if periodic is None and films is None and system.exterior is None and not system.shells and not links:
        return None
    untested = np.zeros(len(view.facets), dtype=bool)
    if periodic is not None:
        tie = np.full(system.full.n_dofs, -1, dtype=np.int64)
        tie[periodic.tied] = periodic.root_of
        roots = tie[view.facets]
        outline = (view.facet_elements < 0).any(axis=1)
        for face in system.face_conditions:
            outline[system._window_side(face)] = True
        untested |= (roots >= 0).all(axis=1) & (outline | (roots == roots[:, :1]).all(axis=1))
    if films is not None:
        untested[films.facets] = True
    if system.exterior is not None:
        for face in system.exterior.faces:
            untested[system._window_side(face)] = True
    for facets, _, _ in system.shells:
        untested[facets] = True
    for link in links.values():
        untested[link.faces] = True
    return untested


def _source_free_facets(view, carried) -> np.ndarray:
    """Bool (n_facets,): j of a CarriedFlux has no source on the facet, i.e. its load int j . grad(phi) vanishes at one
    of its nodes at least (hat functions phi; the solve of j balances exactly that). Nodes at carriers with s = 0,
    where j is not known, do not count."""
    known = carried.carriers & (carried.coefficient != 0.0)
    nodes = view.nodes[known]
    coefficient = carried.coefficient[known].reshape((-1,) + (1,) * (carried.vector.ndim - 1))
    load = view.hat_loads(np.flatnonzero(known), carried.vector[known] / coefficient)
    balance, size = (np.bincount(nodes.ravel(), values.ravel(), minlength=view.mesh.n_points)
                     for values in (load, np.abs(load)))
    free = np.abs(balance) <= SOURCE_TOLERANCE * size
    free[view.nodes[carried.carriers & ~known]] = False
    return free[view.facets].any(axis=1)


def _normal_part(sides, side, vector, rows=slice(None)) -> np.ndarray:
    """(k, q) component along the normals (out of side 0) of a vector per element or at its corners, in the elements of
    `side` of the rows (a missing side: invalid)."""
    elements = np.maximum(sides.elements[rows, side], 0)
    if vector.ndim == 2:
        return np.einsum('kqc,kc->kq', sides.normals[rows], vector[elements])
    corners = _corner_weights(sides.reference_points(side, None if isinstance(rows, slice) else rows))
    return np.einsum('kqc,kqc->kq', sides.normals[rows], _linear_at(vector, elements, corners))


def _carried_jump(sides, carried, first, second, source_free) -> np.ndarray:
    """(k, q) jump of s (u + offset) j . n (first, second: u of both sides). On source-free facets j . n is continuous
    (the mean of the sides that know it) and 0 where the carriers end; the difference of its two discrete values there
    is the error of j, to which a solution on constant s does not react."""
    elements = np.maximum(sides.elements, 0)
    present = sides.elements >= 0
    s = np.where(present, carried.coefficient[elements], 0.0)
    flux = np.stack([_normal_part(sides, side, carried.vector) for side in (0, 1)], axis=1) * present[..., None]
    known = s != 0.0
    normal = np.where(known[..., None], flux / np.where(known, s, 1.0)[..., None], 0.0)
    mean = normal.sum(axis=1) / np.maximum(known.sum(axis=1), 1)[:, None]
    mean[~(carried.carriers[elements] & present).all(axis=1)] = 0.0
    free = source_free[sides.facets]
    normal[free] = mean[free][:, None]
    return (s[:, 0, None] * (first + carried.offset) * normal[:, 0]
            - s[:, 1, None] * (second + carried.offset) * normal[:, 1])


def _add_flux_jumps(eta_squared, view, tensor, free, held, compliance, load_flux, carried) -> None:
    """eta_squared += h_E / c_K int_E J^2 (r ds axisymmetric) on the facets of the free elements (see
    diffusion_indicator)."""
    dirichlet, value, h, external = _facet_conditions(view)
    untested = _untested_facets(view)
    source_free = None if carried is None else _source_free_facets(view, carried)
    listed = np.zeros(len(view.facets), dtype=bool)
    listed[view.element_facets[free]] = True
    candidates = np.flatnonzero(listed)
    for start in range(0, candidates.size, CHUNK_ITEMS):
        sides = view.sides(candidates[start:start + CHUNK_ITEMS], free)
        pairs = view.facet_elements[sides.facets]
        other = np.where(pairs[:, 0] == sides.elements[:, 0], pairs[:, 1], pairs[:, 0])
        next_to_held = (other >= 0) & held[np.maximum(other, 0)]
        keep = ~dirichlet[sides.facets] & ~(~sides.two_sided & next_to_held)
        if untested is not None:
            keep &= ~untested[sides.facets]
        if not keep.any():
            continue
        sides = sides.select(keep)
        facets = sides.facets
        values, gradients = view.beside(sides, 0, np.arange(len(facets)))
        jump = np.einsum('kqc,kcd,kqd->kq', sides.normals, tensor[sides.elements[:, 0]], gradients)
        two_sided = sides.two_sided
        if two_sided.any():
            rows = np.flatnonzero(two_sided)
            other_values, other_gradients = view.beside(sides, 1, rows)
            jump[rows] -= np.einsum('kqc,kcd,kqd->kq', sides.normals[rows], tensor[sides.elements[rows, 1]],
                                    other_gradients)
            if load_flux is not None:
                jump[rows] += _normal_part(sides, 1, load_flux, rows)
        if load_flux is not None:
            jump -= _normal_part(sides, 0, load_flux)
        if carried is not None:
            second = np.zeros_like(values)
            if two_sided.any():
                second[rows] = other_values
            jump -= _carried_jump(sides, carried, values, second, source_free)
        surface_source = value[facets, None] + h[facets, None] * (external[facets, None] - values)
        jump = jump - surface_source
        weights = sides.weights * sides.points[..., 0] if view.axisymmetric else sides.weights
        add_edge_terms(eta_squared, sides, np.sum(jump ** 2 * weights, axis=1), compliance)
