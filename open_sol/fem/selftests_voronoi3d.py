"""Self-test of the circumcentric dual of tetrahedra (fem.voronoi3d; CPU, no runs: specs() empty, check({}) works
directly): closed-form weights and shares of an orthoscheme and a regular tetrahedron, closure of the dual cells of a
jittered Kuhn box, the tensor finite-volume weights of a graded Kuhn box and the negative piece of a flat cap. error =
number of failed sub-checks (tolerance 0) with the measured values in details."""
import math

import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks

_RTOL = 1e-12   # closed forms and identities: float64 rounding only


def _close(value, expected, scale=None):
    value, expected = np.asarray(value, dtype=np.float64), np.asarray(expected, dtype=np.float64)
    scale = max(float(np.abs(expected).max(initial=0.0)), 1e-300) if scale is None else scale
    return bool(np.all(np.abs(value - expected) <= _RTOL * scale)), float(np.abs(value - expected).max(initial=0.0))


def _single(points):
    from .mesh3d import build_tetrahedron_mesh
    return build_tetrahedron_mesh(np.asarray(points, dtype=np.float64), np.array([[0, 1, 2, 3]]))


def _edge_sums(mesh, weights):
    """(n_edges,) element weights summed per mesh edge."""
    total = np.zeros(mesh.n_edges)
    np.add.at(total, mesh.element_edges.reshape(-1), weights.reshape(-1))
    return total


def _jittered_box(h):
    """Kuhn box of 4 x 3 x 3 cubes of side h with every interior node moved by up to 0.1 h (smooth pattern)."""
    from .mesh3d import build_tetrahedron_mesh, structured_box_mesh
    base = structured_box_mesh(np.arange(5) * h, np.arange(4) * h, np.arange(4) * h)
    points = base.points.copy()
    low, high = points.min(axis=0), points.max(axis=0)
    interior = ((points > low + 0.5 * h) & (points < high - 0.5 * h)).all(axis=1)
    phase = points / h
    shift = 0.1 * h * np.stack([np.sin(1.3 * phase[:, 1] + 0.7 * phase[:, 2]),
                                 np.cos(0.9 * phase[:, 0] + 1.7 * phase[:, 2]),
                                 np.sin(2.1 * phase[:, 0] - 0.4 * phase[:, 1])], axis=1)
    points[interior] += shift[interior]
    return build_tetrahedron_mesh(points, base.tets, window=base.window), interior


def _check_voronoi3d(results_by_name):
    from .mesh3d import structured_box_mesh
    from .voronoi3d import dual_edge_weights, dual_node_volumes, p1_gradients_3d

    checks = SubChecks()
    # unit orthoscheme 000, 100, 110, 111 (Kuhn path x, y, z): circumcentre at the 0-3 midpoint
    mesh = _single([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])
    weights = dual_edge_weights(mesh)
    ok, error = _close(weights[0], [1 / 8, 0.0, 0.0, 1 / 4, 0.0, 1 / 8], scale=1.0)
    checks.add('orthoscheme_weights', ok, {'weights': weights[0].tolist(), 'error': error})
    shares = dual_node_volumes(mesh)
    ok, error = _close(shares[0], [1 / 48, 1 / 16, 1 / 16, 1 / 48], scale=1.0)
    checks.add('orthoscheme_shares', ok, {'shares': shares[0].tolist(), 'error': error})
    # regular tetrahedron of edge a (alternate corners of a cube of side a / sqrt 2): w = a sqrt 2 / 24, shares V / 4
    side = 3e-7
    a = side * math.sqrt(2.0)
    mesh = _single(np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]]) * 0.5 * side
                   + [1e-6, 2e-6, -1e-6])
    weights, shares = dual_edge_weights(mesh), dual_node_volumes(mesh)
    ok, error = _close(weights[0], np.full(6, a * math.sqrt(2.0) / 24.0))
    checks.add('regular_weights', ok, {'weights': weights[0].tolist(), 'error': error})
    volume = a ** 3 / (6.0 * math.sqrt(2.0))
    ok, error = _close(shares[0], np.full(4, volume / 4.0))
    checks.add('regular_shares', ok, {'shares': shares[0].tolist(), 'error': error})
    # jittered Kuhn box: shares sum to each element's volume; the dual cell of every interior node closes (sum_j W_ij
    # d_ij = 0: zero box residual of a linear field); the P1 stiffness reproduces V I per element (p1_gradients_3d)
    h = 2e-8
    mesh, interior = _jittered_box(h)
    weights = dual_edge_weights(mesh)
    shares = dual_node_volumes(mesh, weights=weights)
    volumes = mesh.volumes()
    ok, error = _close(shares.sum(axis=1), volumes)
    checks.add('jittered_shares_sum_to_volume', ok, error)
    node_volume = np.bincount(mesh.tets.reshape(-1), weights=shares.reshape(-1), minlength=mesh.n_points)
    ok, error = _close(node_volume.sum(), 4 * 3 * 3 * h ** 3)
    checks.add('jittered_box_volume', ok, error)
    edge_weight = _edge_sums(mesh, weights)
    lo, hi = mesh.edges[:, 0], mesh.edges[:, 1]
    flux = edge_weight[:, None] * (mesh.points[hi] - mesh.points[lo])   # W d per edge: + at lo, - at hi
    residual = np.zeros((mesh.n_points, 3))
    magnitude = np.zeros(mesh.n_points)
    np.add.at(residual, lo, flux)
    np.add.at(residual, hi, -flux)
    np.add.at(magnitude, lo, np.linalg.norm(flux, axis=1))
    np.add.at(magnitude, hi, np.linalg.norm(flux, axis=1))
    closure = np.linalg.norm(residual[interior], axis=1) / magnitude[interior]
    checks.add('jittered_interior_cells_close', bool(closure.max() <= _RTOL * 100), float(closure.max()))
    gradients, p1_volumes = p1_gradients_3d(mesh)
    corners = mesh.points[mesh.tets]
    identity = np.zeros((mesh.n_elements, 3, 3))
    for i in range(4):
        for j in range(i + 1, 4):
            stiffness = -p1_volumes * np.einsum('mc,mc->m', gradients[:, i], gradients[:, j])
            d = corners[:, j] - corners[:, i]
            identity += stiffness[:, None, None] * np.einsum('mc,md->mcd', d, d)
    ok, error = _close(identity / p1_volumes[:, None, None], np.broadcast_to(np.eye(3), identity.shape), scale=1.0)
    checks.add('p1_stiffness_identity', ok, error)
    ok, error = _close(p1_volumes, volumes)
    checks.add('p1_volumes', ok, error)
    # graded Kuhn box: per edge the tensor finite-volume weight (dual face area / length), 0 on the diagonals, no
    # negative piece (orthoschemes: circumcentre on the longest edge)
    axes = [np.cumsum(np.r_[0.0, widths]) * 1e-8
            for widths in ([1.0, 1.5, 2.25, 3.0], [1.0, 0.5, 2.0], [0.7, 1.4, 1.4, 0.7, 2.8])]
    mesh = structured_box_mesh(*axes)
    weights = dual_edge_weights(mesh)
    edge_weight = _edge_sums(mesh, weights)
    d = mesh.points[mesh.edges[:, 1]] - mesh.points[mesh.edges[:, 0]]
    axis_aligned = (np.abs(d) > 0.0).sum(axis=1) == 1
    dual_widths = []
    for edges in axes:
        widths = np.diff(edges)
        dual_widths.append(0.5 * (np.r_[0.0, widths] + np.r_[widths, 0.0]))   # per node: half cells either side
    index = np.stack(np.unravel_index(np.arange(mesh.n_points), [len(edges) for edges in axes]), axis=1)
    expected = np.zeros(mesh.n_edges)
    aligned = np.flatnonzero(axis_aligned)
    axis = np.argmax(np.abs(d[aligned]), axis=1)
    node = index[mesh.edges[aligned, 0]]
    area = np.ones(len(aligned))
    for other in range(3):
        across = axis != other
        area[across] *= dual_widths[other][node[across, other]]
    expected[aligned] = area / np.abs(d[aligned, axis])
    ok, error = _close(edge_weight, expected)
    checks.add('graded_tensor_weights', ok, error)
    checks.add('graded_no_negative_piece', bool(weights.min() >= -_RTOL * np.abs(weights).max()),
               float(weights.min()))
    # flat cap (apex just over a face's interior): circumcentre far outside, a negative piece
    weights = dual_edge_weights(_single([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.3, 0.3, 0.05]]))
    checks.add('flat_cap_negative_piece', bool(weights.min() < 0.0), weights[0].tolist())
    return checks.result()


VORONOI_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_voronoi3d_weights',
        label='Circumcentric dual of tetrahedra: weights and shares',
        description='CPU checks of fem.voronoi3d, the box-method geometry of tetrahedra: the unit orthoscheme 000, 100,'
                    ' 110, 111 has edge weights (1/8, 0, 0, 1/4, 0, 1/8) and node shares (1/48, 1/16, 1/16, 1/48); a '
                    'regular tetrahedron of edge a has w = a sqrt 2 / 24 and shares V / 4. On a Kuhn box with '
                    'interior nodes jittered by up to 0.1 h the shares of every element sum to its volume and the '
                    'nodes to the box, the dual cell of every interior node closes (sum_j W_ij d_ij = 0 relative to '
                    'sum |W_ij d_ij|, so a linear field has zero box residual; the element pieces alone are not exact '
                    'for linear fields, unlike the P1 stiffness, whose sum -V grad L_i . grad L_j d d^T = V I is '
                    'checked per element). On a graded Kuhn box the summed weight of every axis edge is the tensor '
                    'finite-volume dual face area / length and 0 on the diagonals, with no negative piece; a flat cap '
                    'has a negative piece. Relative tolerance 1e-12 (1e-10 for the closure); '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_voronoi3d,
        max_wall_time=30.0),
)
