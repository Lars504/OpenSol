"""Residual error indicator of the tetrahedral Nedelec fields of em_fdfd_3d (mesh refinement 'adaptive'): eta^2 per
element from the element residual of curl nu curl E - k0^2 eps E (- j omega mu0 J) and of div(eps E), plus the jumps
of tangential nu curl E (H) and normal eps E (D) across interior faces; vectorised over element / face chunks."""
# Choice: the explicit residual estimator of Maxwell's equations in H(curl) (Beck, Hiptmair, Hoppe, Wohlmuth 2000;
# Monk's book ch. 11), not a recovery indicator: it needs no global projection, works for degree 1 and 2 alike and
# sees material interfaces and sources through the jumps. Per window element K (PML shell and PEC elements: 0, the
# refinement stays in the physical window like the 2D triangle path):
#   eta_K^2 = h_K^2 (||R_K||^2 + ||k0^2 div(eps E)||^2) + sum_F (h_F / 2) (||[n x nu curl E]||^2 + ||k0^2 [n . eps E]||^2)
#   R_K = nu curl curl E - k0^2 eps E - j omega mu0 J_F   (the strong form of the driven system, FDTD source sign)
# h_K the longest edge, h_F = sqrt(2 area); faces shared by two active elements only (outer faces, port faces and
# faces against PEC / PML elements carry no jump: their condition is imposed). Element constants: eps (diagonal) and
# nu = 1 / mu per element (fem3d materials). Closed forms on the barycentric gradients G (physical, per element),
# W_ab = L_a G_b - L_b G_a (div of every component product is 0 for a diagonal eps):
#   degree 1: curl curl W_ab = 0, div(eps W_ab) = 0;
#   degree 2 (L_c W_ab): curl curl = 3 [(G_c . G_b) G_a - (G_c . G_a) G_b] (constant), div(eps L_c W_ab) = sum_k eps_k
#   G_c,k W_ab,k. Off-diagonal eps terms T (fem_tensor3d: shear + j e_ijk g_k) join D = eps E + T E in R and in the
# jumps, and the divergence gets sum_ij T_ij d_i E_j: d_i W_ab,j = G_a,i G_b,j - G_b,i G_a,j (0 against a symmetric T,
# div(j E x g) = j g . curl E for a gyration), + G_c,i W_ab,j for degree 2.
# Point dipoles: J = p delta(x - x0) is not square integrable, so R takes its discrete representer in
# the element K0 holding x0: the density p phi(x) with phi the L2 projection of delta onto the scalar polynomials of
# the Nedelec degree on K0 (int_K0 phi q = q(x0) for every such q; phi = L(x) . G^-1 L(x0) / |det J| with L the
# Lagrange basis of that degree and G its reference Gram matrix). Every Nedelec component on K0 lies in that space, so
# the representer gives exactly the discrete load int W_i . J; the singular remainder (the true field's 1 / r^3 near
# x0) shows as a large residual and large jumps around K0, which is what refines towards the source. Curved (P2
# geometry) elements: the volume terms take their chord (affine) map and the face terms the chord normals and areas,
# while the face fields come from the curved evaluation at the shared P2 face points (sampling3d.nedelec_at_reference):
# an approximation of the marking quantity only (the solve and the sources use the curved maps). Several fields
# (the columns of a driven solve) each get an equal share of the summed raw totals (each steers alike; the total
# stays the raw eta^2 sum, which the convergence report shows falling).
import numpy as np

from ...core.constants import C0, MU0
from ...fem.elements3d import (LOCAL_EDGES, LOCAL_FACES, REFERENCE_GRADIENTS_3D, barycentric_3d, lagrange_basis_3d,
                               tetrahedron_geometry)
from ...fem.quadrature3d import tetrahedron_rule, triangle_face_rule
from ...fem.sampling3d import nedelec_at_reference

ELEMENT_CHUNK = 8192       # elements per vectorised volume chunk ((m, q, n, 3) complex arrays)
FACE_CHUNK = 16384         # interior faces per vectorised jump chunk


def _local_triples(order):
    """(c, a, b) per local Nedelec dof in fem.elements3d order (c None: the Whitney function itself)."""
    if order == 1:
        return [(None, a, b) for a, b in LOCAL_EDGES]
    triples = []
    for a, b in LOCAL_EDGES:
        triples += [(a, a, b), (b, a, b)]
    for a, b, c in LOCAL_FACES:
        triples += [(a, b, c), (b, c, a)]
    return triples


def _point_densities(order, elements, determinants, point_sources, rule_points):
    """(m, q, 3) complex J [A/m^2] at the rule points of the elements from the point dipoles in them (module header:
    the L2 projection of delta onto the degree-`order` scalar polynomials), or None when none lies in them."""
    if not point_sources:
        return None
    position = {int(element): index for index, element in enumerate(elements)}
    hits = [(position[element], reference, moment) for element, reference, moment in point_sources
            if element in position]
    if not hits:
        return None
    basis, _ = lagrange_basis_3d(order, rule_points, gradients=False)   # (q, n)
    weights = tetrahedron_rule(2 * order).weights
    gram_inverse = np.linalg.inv(basis.T @ (weights[:, None] * basis))   # reference Gram matrix of the basis
    densities = np.zeros((len(elements), len(rule_points), 3), dtype=np.complex128)
    for index, reference, moment in hits:
        at_point, _ = lagrange_basis_3d(order, np.asarray(reference, dtype=np.float64)[None, :], gradients=False)
        profile = basis @ (gram_inverse @ at_point[0]) / abs(float(determinants[index]))   # (q,) [1/m^3]
        densities[index] += profile[:, None] * np.asarray(moment, dtype=np.complex128)[None, :]
    return densities


def _volume_terms(dofs, coefficients, elements, eps, inverse_mu, k0_squared, currents, omega, point_sources=None,
                  tensors=None):
    """(m,) h_K^2 (||R||^2 + ||k0^2 div(eps E)||^2) of the elements (module header); point_sources [(element,
    reference (3,), moment (3,) complex [A m])] of the field's point dipoles."""
    mesh, order = dofs.mesh, dofs.order
    geometry = tetrahedron_geometry(mesh, elements)
    # physical barycentric gradients (m, 4, 3): grad L_k = J^-T grad_ref L_k
    gradients = np.einsum('kj,mji->mki', REFERENCE_GRADIENTS_3D, geometry.inverse)
    rule = tetrahedron_rule(2 * order)
    bary = barycentric_3d(rule.points)                         # (q, 4)
    local = coefficients[dofs.element_dofs[elements]]          # (m, n)
    field = np.zeros((len(elements), len(rule.weights), 3), dtype=np.complex128)
    divergence = np.zeros((len(elements), len(rule.weights)), dtype=np.complex128)
    curl_curl = np.zeros((len(elements), 3), dtype=np.complex128)
    eps_e = eps[elements]                                      # (m, 3)
    extra = None if tensors is None else tensors.matrices(elements)   # (m, 3, 3) off-diagonal terms T, None = none
    for index, (c, a, b) in enumerate(_local_triples(order)):
        whitney = (bary[None, :, a, None] * gradients[:, None, b, :]
                   - bary[None, :, b, None] * gradients[:, None, a, :])   # (m, q, 3)
        weight = local[:, index]
        if extra is not None:   # sum_ij T_ij d_i E_j (module header)
            g_a, g_b = gradients[:, a, :], gradients[:, b, :]
            turned = np.einsum('mi,mij,mj->m', g_a, extra, g_b) - np.einsum('mi,mij,mj->m', g_b, extra, g_a)
            if c is None:
                divergence += (weight * turned)[:, None]
            else:
                divergence += weight[:, None] * (bary[None, :, c] * turned[:, None] + np.einsum(
                    'mi,mij,mqj->mq', gradients[:, c, :], extra, whitney))
        if c is None:
            field += weight[:, None, None] * whitney
            continue
        field += weight[:, None, None] * bary[None, :, c, None] * whitney
        divergence += weight[:, None] * np.einsum('mk,mk,mqk->mq', eps_e, gradients[:, c, :], whitney)
        g_cb = np.einsum('mk,mk->m', gradients[:, c, :], gradients[:, b, :])
        g_ca = np.einsum('mk,mk->m', gradients[:, c, :], gradients[:, a, :])
        curl_curl += weight[:, None] * 3.0 * (g_cb[:, None] * gradients[:, a, :] - g_ca[:, None] * gradients[:, b, :])
    residual = inverse_mu[elements][:, None, None] * curl_curl[:, None, :] - k0_squared * eps_e[:, None, :] * field
    if extra is not None:
        residual -= k0_squared * np.einsum('mij,mqj->mqi', extra, field)
    if currents is not None:
        residual -= 1j * omega * MU0 * currents[elements][:, None, :]
    densities = _point_densities(order, elements, geometry.determinant, point_sources, rule.points)
    if densities is not None:
        residual -= 1j * omega * MU0 * densities
    volume = np.abs(geometry.determinant)
    residual_norm = volume * np.einsum('q,mq->m', rule.weights, np.sum(np.abs(residual) ** 2, axis=2))
    divergence_norm = volume * np.einsum('q,mq->m', rule.weights, np.abs(k0_squared * divergence) ** 2)
    corners = mesh.points[mesh.tets[elements]]
    longest = np.max([np.linalg.norm(corners[:, b] - corners[:, a], axis=1) for a, b in LOCAL_EDGES], axis=0)
    return longest ** 2 * (residual_norm + divergence_norm)


def _interior_faces(mesh, active):
    """(owners (f, 2) elements, local faces (f, 2)) of the faces shared by two active elements."""
    n_elements = mesh.n_elements
    faces = mesh.element_faces.astype(np.int64).ravel()            # element-major: element e, local face k
    order = np.argsort(faces, kind='stable')
    sorted_faces = faces[order]
    pair = np.flatnonzero(sorted_faces[1:] == sorted_faces[:-1])   # two owners at most (conforming mesh)
    first, second = order[pair], order[pair + 1]
    owners = np.stack([first // 4, second // 4], axis=1)
    local = np.stack([first % 4, second % 4], axis=1)
    keep = active[owners[:, 0]] & active[owners[:, 1]]
    if owners.size and owners.max() >= n_elements:
        raise RuntimeError('fem_indicator3d: face table inconsistent with the elements')
    return owners[keep], local[keep]


def _face_reference(local_faces, face_bary):
    """(f, q, 3) element reference coordinates of the face rule points on local faces (f,) (LOCAL_FACES: nodes
    ascending in both owners, so both sides see the same physical points)."""
    reference_bary = np.zeros((len(local_faces), face_bary.shape[0], 4))
    for k, nodes in enumerate(LOCAL_FACES):
        chosen = local_faces == k
        for slot, node in enumerate(nodes):
            reference_bary[chosen, :, node] = face_bary[:, slot]
    return reference_bary[:, :, 1:]


def _jump_terms(dofs, coefficients, owners, local, eps, inverse_mu, k0_squared, n_elements, tensors=None):
    """(n_elements,) sum over the interior faces of (h_F / 2) (||[n x nu curl E]||^2 + ||k0^2 [n . eps E]||^2), half
    to each owner."""
    mesh = dofs.mesh
    face_bary, weights = triangle_face_rule(2 * dofs.order)
    q = len(weights)
    totals = np.zeros(n_elements)
    for start in range(0, len(owners), FACE_CHUNK):
        chunk_owners, chunk_local = owners[start:start + FACE_CHUNK], local[start:start + FACE_CHUNK]
        sides = []
        for side in range(2):
            elements = np.repeat(chunk_owners[:, side], q)
            reference = _face_reference(chunk_local[:, side], face_bary).reshape(-1, 3)
            # reference coordinates of the face point in each owner: on curved owners the P2 face point both share
            # (no affine-to-P2 Newton, which would move it to the chord)
            field, curl = nedelec_at_reference(dofs, coefficients, elements, reference)
            field = field.reshape(-1, q, 3)
            displacement = field * eps[chunk_owners[:, side]][:, None, :]
            extra = None if tensors is None else tensors.matrices(chunk_owners[:, side])
            if extra is not None:
                displacement = displacement + np.einsum('fij,fqj->fqi', extra, field)
            sides.append((displacement,
                          curl.reshape(-1, q, 3) * inverse_mu[chunk_owners[:, side]][:, None, None]))
        nodes = mesh.tets[chunk_owners[:, 0][:, None], np.array(LOCAL_FACES)[chunk_local[:, 0]]]   # (f, 3)
        corners = mesh.points[nodes]
        normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        double_area = np.linalg.norm(normal, axis=1)
        normal /= double_area[:, None]
        area = 0.5 * double_area
        tangential = np.cross(normal[:, None, :], sides[0][1] - sides[1][1])
        normal_jump = np.einsum('fk,fqk->fq', normal, sides[0][0] - sides[1][0])
        integrand = np.sum(np.abs(tangential) ** 2, axis=2) + np.abs(k0_squared * normal_jump) ** 2
        value = 0.5 * np.sqrt(2.0 * area) * area * (integrand @ weights)
        totals += np.bincount(chunk_owners[:, 0], weights=0.5 * value, minlength=n_elements)
        totals += np.bincount(chunk_owners[:, 1], weights=0.5 * value, minlength=n_elements)
    return totals


def nedelec_error_indicator(dofs, fields, eps, inverse_mu, pec, window, tensors=None) -> np.ndarray:
    """float64 (n_elements,) eta^2 (module header) of Nedelec fields [(coefficients (n_dofs,), omega [rad/s] (complex
    for a resonance), currents (n_elements, 3) complex J_F [A/m^2] or None, point dipoles [(element, reference (3,),
    moment (3,) complex I l [A m])] or None)], each scaled to an equal share of the raw eta^2 sum;
    eps (m, 3) / inverse_mu (m,) complex per element, pec / window bool per element (0 outside window & ~pec); tensors:
    the fem_tensor3d.TensorMaterials3D of the off-diagonal eps terms, None = none."""
    n_elements = dofs.mesh.n_elements
    active = np.asarray(window, dtype=bool) & ~np.asarray(pec, dtype=bool)
    elements = np.flatnonzero(active)
    owners, local = _interior_faces(dofs.mesh, active)
    total = np.zeros(n_elements)
    raw_totals = []
    for coefficients, omega, currents, point_sources in fields:
        coefficients = np.asarray(coefficients, dtype=np.complex128)
        k0_squared = (omega / C0) ** 2
        own = _jump_terms(dofs, coefficients, owners, local, eps, inverse_mu, k0_squared, n_elements, tensors)
        for start in range(0, len(elements), ELEMENT_CHUNK):
            chunk = elements[start:start + ELEMENT_CHUNK]
            own[chunk] += _volume_terms(dofs, coefficients, chunk, eps, inverse_mu, k0_squared, currents, omega,
                                        point_sources, tensors)
        own[~active] = 0.0
        weight = float(own.sum())
        if np.isfinite(weight) and weight > 0.0:
            total += own / weight
            raw_totals.append(weight)
    # equal column shares, rescaled so the sum is the raw eta^2 sum (the convergence rows' indicator_total falls)
    return total * float(np.mean(raw_totals)) if raw_totals else total
