"""Kelly error indicators of the MITC3 plate and the flat-facet shell: eta^2 per mesh element from the jumps of the
moment and force resultants over the element edges (plate_indicator, shell_indicator), edges paired by their nodes in
space, so the facets on both sides of a fold and of a closed seam are neighbours. Host numpy."""
# On every element edge, with n the edge normal in the element's own plane pointing out of it: the moment per length
# M n and the force per length, plate Q . n + n . N grad w along z (N the prestress), shell N n in the facet plane + Q .
# n along its normal (large deflection: N the second Piola-Kirchhoff forces along the deformed axes e_a + du/dx_a). The
# shell turns them to global vectors (moments as conjugates of the global rotations: m_1 e_2 - m_2 e_1 for the plate's
# (m_1, m_2) on (beta_1, beta_2) = (theta_2, -theta_1)); on a shared edge the two outward resultants cancel
# in equilibrium: their sum less the applied edge load is the jump, at folds as on flat surfaces. A free edge: the
# element's own resultant less the load. On a joint of several patches with matching nodes any number k of facets meets
# (shell_patches): the jump is the balance of all of them. Edges on which the balance has another member count nothing
# (left out, warned once): those under a rib (the force it takes up is no error) and those on the lines of a joint whose
# nodes do not match (no edge faces another there).
# eta_K^2 = sum over the edges of share x h_E x int_E (|dM|^2 / D + |dN|^2 / A + dQ^2 (1 / (kappa G h) + h_E^2 / D)) ds,
# share 1 / k per facet at an edge of k (1/2 of a shared edge, 1 of a free one); dN the part of the force jump in the
# element's plane, dQ along its normal; D, A, kappa G h the means of the section's diagonal stiffnesses (laminates:
# without the membrane-bending coupling), so all terms are energies and add up. h_E^2 / D is what makes the shear term
# reliable for thin plates (Stenberg and Lovadina's estimator: h (h^2 + t^2) |[Q . n]|^2 / t^3), where Q is a
# multiplier of the Kirchhoff constraint and converges only in a weaker norm; where elements are larger than the
# thickness, MITC3's Q oscillates on unstructured meshes and this term dominates the sum (far above the energy error:
# read ratios, not values). M and N are constant per element: as for P1 solids the jumps carry the element residual
# (Carstensen and Verfuerth), so Q - div M and the loads are not added.
# Held components (both end nodes held in it) count nothing on edges of either kind: the support, on an outline or a
# line inside, takes that jump. The rotations of a shell about the facet normal are only held by the drilling penalty,
# its small moments are not counted. Point forces and supports leave their (true, singular) jumps. Lengths are those on
# the surface; the refinement uses only the ratio of the new to the old size, the same in the parameter plane.
# Linear functions along an edge: int_E |v|^2 ds = L / 3 (|a|^2 + a . b + |b|^2) from the end values, exact.
import numpy as np

from ...core.model_check import model_check_of
from .plate import _EDGES, triangle_gradients

_OPPOSITE = np.array([2, 0, 1])                       # the corner across from local edge (0, 1), (1, 2), (2, 0)
_ENDS = np.array(_EDGES)
# corner values of a field linear in the element from its values at the edge midpoints: 1 at an edge's own corners, -1
# across from it
_TO_CORNERS = 1.0 - 2.0 * (np.arange(3)[:, None] == _OPPOSITE[None, :])


def _outward(area, gradients) -> tuple:
    """(outward unit normals (m, 3, 2) in the element plane, lengths (m, 3)) of the local edges."""
    across = gradients[:, _OPPOSITE]
    size = np.linalg.norm(across, axis=-1)
    return -across / size[..., None], 2.0 * area[:, None] * size


def _shear_at_ends(shear, midpoint_strain, normals) -> np.ndarray:
    """(m, 3 edges, 2 ends) Q . n of the shear strains at the edge midpoints (m, 3, 2)."""
    force = (shear[:, None, None] * midpoint_strain if shear.ndim == 1
             else np.einsum('mde,mqe->mqd', shear, midpoint_strain))
    corners = np.einsum('vq,mqd->mvd', _TO_CORNERS, force)
    return np.einsum('mevd,med->mev', corners[:, _ENDS], normals)


def _shared_jumps(nodes, resultants, held, applied=None, joined=False, left_out=None) -> tuple:
    """(jumps (m, 3, 2, c), share (m, 3)) of outward edge resultants (m, 3 edges, 2 ends in _EDGES order, c): on every
    element edge the sum over the elements at it less the applied load, held components 0. nodes (m, 3): the dof-owning
    corner nodes; held (n_nodes, c); applied: (node pairs (k, 2), vectors (k, c)) lists; joined: more than two elements
    may meet at an edge; left_out: node pairs (k, 2) of edges that count nothing."""
    m, _, _, width = resultants.shape
    ends = nodes[:, _ENDS].reshape(-1, 2)                                  # (3 m, 2)
    turned = ends[:, 0] > ends[:, 1]
    values = resultants.reshape(3 * m, 2, width)
    values = np.where(turned[:, None, None], values[:, ::-1], values)      # lower node first
    count = len(held)
    keys, edge = np.unique(ends.min(axis=1) * count + ends.max(axis=1), return_inverse=True)
    edge = edge.reshape(-1)
    sharing = np.bincount(edge, minlength=keys.size)
    if sharing.max() > 2 and not joined:
        raise RuntimeError(f'section_jumps: an edge with {int(sharing.max())} elements (one surface mesh expected)')
    total = np.stack([np.bincount(edge, weights=column, minlength=keys.size)
                      for column in values.reshape(3 * m, 2 * width).T], axis=1).reshape(keys.size, 2, width)
    for pairs, vectors in applied or ():
        wanted = pairs.min(axis=1) * count + pairs.max(axis=1)
        row = np.minimum(np.searchsorted(keys, wanted), keys.size - 1)
        found = keys[row] == wanted                                        # others: beside no element
        for column in range(width):
            total[:, :, column] -= np.bincount(row[found], weights=vectors[found, column],
                                               minlength=keys.size)[:, None]
    fixed = held[keys // count] & held[keys % count]                       # both end nodes, per component
    total *= ~fixed[:, None, :]
    if left_out is not None:
        total[np.isin(keys, left_out.min(axis=1) * count + left_out.max(axis=1))] = 0.0
    return total[edge].reshape(m, 3, 2, width), (1.0 / sharing[edge]).reshape(m, 3)


def _squared(ends) -> np.ndarray:
    """(m, 3) mean square along the edge of linear vectors (m, 3, 2, ...) given at its ends."""
    first, second = (ends[:, :, side].reshape(*ends.shape[:2], -1) for side in (0, 1))
    return np.sum(first * first + first * second + second * second, axis=-1) / 3.0


def _mean_diagonal(modulus) -> np.ndarray:
    return modulus if modulus.ndim == 1 else 0.5 * (modulus[:, 0, 0] + modulus[:, 1, 1])


def _require_state(solver, shows_shape) -> None:
    if not solver._solved or shows_shape or solver.shown_response is not None:
        raise ValueError(f'{solver._label()}: the error indicator needs a static or time-dependent solve (not a '
                         'vibration mode, a buckling shape or a frequency response)')


def plate_indicator(solver) -> np.ndarray:
    """eta^2 (n_elements,) [J] of the shown state of a MindlinPlatePhysics (module header)."""
    _require_state(solver, solver.selected_resonance is not None or solver.selected_buckling_mode is not None)
    mesh = solver.domain.mesh
    nodes = solver._element_dofs[:, ::3] // 3
    area, gradients = triangle_gradients(np.asarray(mesh.points, dtype=np.float64)[nodes], solver._label())
    normals, lengths = _outward(area, gradients)
    local, outputs = solver._shown[solver._element_dofs], solver._ensure_outputs()
    m_xx, m_yy, m_xy = (outputs[f'moment_{name}'][solver.elements][:, None] for name in ('xx', 'yy', 'xy'))
    n_x, n_y = normals[..., 0], normals[..., 1]
    force = _shear_at_ends(solver._shear, np.einsum('mqdi,mi->mqd', solver._shear_strain, local), normals)
    if any(solver.prestress):
        n_xx, n_yy, n_xy = solver.prestress
        slope = np.einsum('mkd,mk->md', gradients, local[:, 0::3])
        pull = slope @ np.array([[n_xx, n_xy], [n_xy, n_yy]])
        force = force + np.einsum('md,med->me', pull, normals)[..., None]
    moment = np.stack([m_xx * n_x + m_xy * n_y, m_xy * n_x + m_yy * n_y], axis=-1)
    resultants = np.concatenate([force[..., None], np.broadcast_to(moment[:, :, None], (*force.shape, 2))], axis=-1)
    jumps, share = _shared_jumps(nodes, resultants, solver.held.reshape(-1, 3))
    bending = 1.0 / _mean_diagonal(solver._modulus)[:, None]
    shear = 1.0 / _mean_diagonal(solver._shear)[:, None] + lengths ** 2 * bending
    terms = bending * _squared(jumps[..., 1:]) + shear * _squared(jumps[..., :1])
    result = np.zeros(solver.domain.n_elements)
    result[solver.elements] = np.sum(share * lengths ** 2 * terms, axis=1)
    return result


def _left_out_edges(solver):
    """Node pairs (k, 2) of the edges under ribs and of joints without matching nodes (module header), None without."""
    pairs, what = [], []
    if solver._rib_sums is not None:
        pairs.append(solver._rib_sums.owner_pairs())
        what.append('under ribs')
    if solver._ties is not None:
        pairs.append(solver.structure.loose_pairs)
        what.append('on joints whose nodes do not match')
    if not pairs:
        return None
    model_check_of(solver.domain).warn(
        f"{solver._label()}: error indicator: the edges {' and '.join(what)} are left out",
        'the mesh is not refined for errors right at those lines', key=(solver.name, 'left out edges'))
    return np.concatenate(pairs)


def shell_indicator(solver) -> np.ndarray:
    """eta^2 (n_elements,) [J] of the shown state of a ShellPhysics (module header)."""
    _require_state(solver, not solver._shown_is_state)
    blocks, frame = solver._blocks, solver._rotation                       # frame rows: the facet axes
    normals, lengths = _outward(solver._area, solver._gradients)
    nodes = solver._element_dofs[:, ::6] // 6
    local, outputs = solver._local_dofs(solver._shown), solver._ensure_outputs()
    bending = local.reshape(-1, 3, 6)[:, :, [2, 4, 3]] * np.array([1.0, 1.0, -1.0])      # (w, beta_1, beta_2)
    strain = np.einsum('mqdi,mi->mqd', blocks.shear_strain, bending.reshape(-1, 9))
    shear = _shear_at_ends(solver._shear, strain, normals)

    def on_edges(name):   # the constant symmetric tensor (11, 22, 12) times the edge normals: (m, 3, 2)
        s_11, s_22, s_12 = (outputs[f'{name}_{pair}'][solver.elements][:, None] for pair in ('11', '22', '12'))
        return np.stack([s_11 * normals[..., 0] + s_12 * normals[..., 1],
                         s_12 * normals[..., 0] + s_22 * normals[..., 1]], axis=-1)

    axes = frame[:, :2]
    if solver.large_deflection:   # e_a + du / dx_a, u the global translations
        translations = solver._shown.reshape(-1, 6)[nodes][:, :, :3]
        axes = axes + np.einsum('mka,mki->mai', solver._gradients, translations)
    force = (np.einsum('mea,mai->mei', on_edges('membrane'), axes)[:, :, None]
             + shear[..., None] * frame[:, None, None, 2])
    moment = on_edges('moment')
    moment = moment[..., :1] * frame[:, None, 1] - moment[..., 1:] * frame[:, None, 0]
    resultants = np.concatenate([force, np.broadcast_to(moment[:, :, None], force.shape)], axis=-1)
    applied = []
    for pairs, functions, _ in solver._edge_loads:
        vector = [float(function(solver._load_time)) for function in functions] + [0.0] * 3
        applied.append((solver._node_map[pairs], np.broadcast_to(vector, (len(pairs), 6))))
    jumps, share = _shared_jumps(nodes, resultants, solver.held.reshape(-1, 6), applied,
                                 solver.structure is not None, _left_out_edges(solver))
    force, moment = jumps[..., :3], jumps[..., 3:]
    across = np.einsum('mevi,mi->mev', force, frame[:, 2])
    in_plane = np.maximum(_squared(force) - _squared(across), 0.0)
    flexibility = 1.0 / _mean_diagonal(blocks.modulus)[:, None]
    terms = (flexibility * _squared(moment) + in_plane / _mean_diagonal(solver._membrane_modulus)[:, None]
             + (1.0 / _mean_diagonal(solver._shear)[:, None] + lengths ** 2 * flexibility) * _squared(across))
    result = np.zeros(solver.domain.n_elements)
    result[solver.elements] = np.sum(share * lengths ** 2 * terms, axis=1)
    return result
