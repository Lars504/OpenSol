"""Self-tests of fem.periodic_constraints (CPU, specs() empty, check({}) builds everything directly): the union-find
classes with parities (chains, a class forced to zero, propagated fixed values, disagreeing values refused), the
master-slave reduction P^T K P / P^T r / P y against explicit sparse products (real and complex, pattern reuse), the
snapped quarter turn, the Nedelec-1 edge pairing of a Kuhn box under a quarter turn about z and a translation
(dof_dst = orientation x dof_src of exactly represented fields; a wrong shift refused), and the degree-2 edge and face
ties of that quarter turn on a randomly renumbered box (every node order of a face). error = number of failed
sub-checks (tolerance 0), values in details."""
import math

import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks

_ALGEBRA_TOLERANCE = 1e-14     # x the largest entry: P^T K P by scatter vs the sparse product (sums of +-1 x entries)
_EDGE_TOLERANCE = 1e-12        # x the largest dof: mapped Nedelec-1 dofs of exactly represented fields
_N_DOFS = 40
_SEED = 7
_BOX_CELLS = 3                 # Kuhn box cells per axis (x = y for the quarter turn)
_BOX_SIDE = 1e-3               # m


def _raises(checks, name, function, fragment):
    """Pass when function() raises ValueError whose message holds `fragment` (the intended refusal)."""
    try:
        function()
    except ValueError as exc:
        checks.add(name, fragment in str(exc), str(exc))
        return
    checks.add(name, False, 'nothing raised')


def _relative(values, expected) -> float:
    values, expected = np.asarray(values), np.asarray(expected)
    scale = float(np.abs(expected).max()) if expected.size else 0.0
    return float(np.abs(values - expected).max() / scale) if scale > 0.0 else math.inf


def _check_classes(checks):
    """Chain 0 -> 1 (+), 1 -> 2 (-); a loop 3 <-> 4 forcing x4 = -x3 = -x4 (zero); 5 untied."""
    from .periodic_constraints import PeriodicConstraints
    constraints = PeriodicConstraints(6, [1, 2, 4, 3], [0, 1, 3, 4], [1.0, -1.0, -1.0, 1.0])
    checks.add('tied_dofs', constraints.tied.tolist() == [0, 1, 2, 3, 4], constraints.tied.tolist())
    checks.add('antiperiodic_flag', constraints.antiperiodic, constraints.antiperiodic)
    zero = dict(zip(constraints.tied.tolist(), constraints.zero_of.tolist()))
    checks.add('zero_class', zero == {0: False, 1: False, 2: False, 3: True, 4: True}, zero)
    free_value = constraints.propagate(np.full(6, np.nan))
    checks.add('zero_class_fixed', free_value[3] == 0.0 and free_value[4] == 0.0 and np.isnan(free_value[:3]).all()
               and np.isnan(free_value[5]), free_value.tolist())
    held = np.full(6, np.nan)
    held[2] = 5.0
    value = constraints.propagate(held)
    checks.add('propagated_values', np.array_equal(value[:3], [-5.0, -5.0, 5.0]) and np.isnan(value[5]),
               value.tolist())
    free = np.flatnonzero(np.isnan(free_value))   # 0, 1, 2, 5
    reduction = constraints.reduction(free)
    y = np.array([1.5, -2.0])[:reduction.n_reduced]
    x = np.zeros(6)
    x[free] = reduction.prolong(y)
    checks.add('prolongation_ties', reduction.n_reduced == 2 and x[1] == x[0] and x[2] == -x[1],
               {'n_reduced': reduction.n_reduced, 'x': x.tolist()})
    checks.add('reduction_kept', constraints.reduction(free.copy()) is reduction)
    disagree = np.full(6, np.nan)
    disagree[0], disagree[2] = 1.0, 1.0   # x2 = -x0 would need -1
    _raises(checks, 'disagreeing_values_refused', lambda: constraints.propagate(disagree), 'different values')
    zero_held = np.full(6, np.nan)
    zero_held[3] = 2.0
    _raises(checks, 'held_zero_class_refused', lambda: constraints.propagate(zero_held), 'must be 0')
    split = np.array([1, 2, 5])   # dof 0 (the root of 1, 2) fixed without propagating
    _raises(checks, 'split_class_refused', lambda: constraints.reduction(split), 'not free')
    _raises(checks, 'bad_sign_refused', lambda: PeriodicConstraints(3, [1], [0], [0.5]), '+1')


def _check_subsets_and_electrodes(checks):
    """The chain / zero loop of _check_classes restricted to {0, 2, 3, 5} (the middle dof 1 dropped: x2 = -x0 stays
    tied, 3 alone stays zero); electrode_pairs of two electrodes and a shared dof refused; column_of the class root."""
    from .periodic_constraints import PeriodicConstraints, electrode_pairs
    constraints = PeriodicConstraints(6, [1, 2, 4, 3], [0, 1, 3, 4], [1.0, -1.0, -1.0, 1.0])
    subset = constraints.restricted([0, 2, 3, 5])   # subset dofs 0 1 2 3 = full 0 2 3 5
    held = np.full(4, np.nan)
    held[1] = 4.0
    value = subset.propagate(held)
    checks.add('restricted_classes', value[0] == -4.0 and value[2] == 0.0 and np.isnan(value[3]), value.tolist())
    free = np.flatnonzero(np.isnan(subset.propagate(np.full(4, np.nan))))   # 0, 1, 3 (2: zero class)
    reduction = subset.reduction(free)
    columns = reduction.column_of([0, 1, 3])
    checks.add('column_of_roots', reduction.n_reduced == 2 and columns[0] == columns[1] != columns[2],
               columns.tolist())
    _raises(checks, 'column_of_fixed_refused', lambda: reduction.column_of([2]), 'free dofs')
    destination, source, sign = electrode_pairs([[7, 3, 5], [9], [11, 10]], names=('a', 'b', 'c'))
    checks.add('electrode_pairs', destination.tolist() == [5, 7, 11] and source.tolist() == [3, 3, 10]
               and sign.tolist() == [1.0] * 3, {'destination': destination.tolist(), 'source': source.tolist()})
    _raises(checks, 'shared_electrode_dof_refused', lambda: electrode_pairs([[1, 2], [2, 3]], names=('a', 'b')),
            "'a' and 'b' share 1")
    _raises(checks, 'empty_electrode_refused', lambda: electrode_pairs([[1], []]), 'selects no dof')


def _check_reduction(checks):
    """Random symmetric sparse K (real and complex) with random +-1 pairs and two held dofs: reduce / restrict /
    prolong / reduce_rows against P^T K P, P^T r, P y, P^T C; a second matrix on the same pattern reuses the slots."""
    import scipy.sparse
    from .periodic_constraints import PeriodicConstraints
    rng = np.random.default_rng(_SEED)
    destination = rng.choice(_N_DOFS, size=12, replace=False)
    source = rng.integers(0, _N_DOFS, size=12)
    keep = destination != source
    destination, source = destination[keep], source[keep]
    sign = rng.choice([-1.0, 1.0], size=destination.size)
    constraints = PeriodicConstraints(_N_DOFS, destination, source, sign)
    held = np.full(_N_DOFS, np.nan)
    held[[3, 17]] = 0.0
    fixed = constraints.propagate(held)
    free = np.flatnonzero(np.isnan(fixed))
    reduction = constraints.reduction(free)
    prolongation = reduction.prolongation
    base = scipy.sparse.random(_N_DOFS, _N_DOFS, density=0.15, random_state=_SEED, format='csr')
    base = (base + base.T + scipy.sparse.identity(_N_DOFS)).tocsr()
    errors = {}
    for label, matrix in (('real', base), ('complex', (base * (1.0 - 0.3j)).tocsr())):
        block = matrix[free][:, free].tocsr()
        expected = (prolongation.T @ block @ prolongation).toarray()
        errors[f'reduce_{label}'] = _relative(reduction.reduce(block).toarray(), expected)
        again = block.copy()
        again.data = again.data * 2.0
        errors[f'reduce_{label}_same_pattern'] = _relative(reduction.reduce(again).toarray(), 2.0 * expected)
        vector = rng.normal(size=free.size) * (1.0 if label == 'real' else 1.0 + 0.5j)
        errors[f'restrict_{label}'] = _relative(reduction.restrict(vector), prolongation.T @ vector)
        reduced = rng.normal(size=reduction.n_reduced) * (1.0 if label == 'real' else 1.0 - 2.0j)
        errors[f'prolong_{label}'] = _relative(reduction.prolong(reduced), prolongation @ reduced)
    columns = scipy.sparse.random(free.size, 3, density=0.5, random_state=_SEED + 1, format='csr')
    errors['reduce_rows'] = _relative(reduction.reduce_rows(columns).toarray(), (prolongation.T @ columns).toarray())
    for name, error in errors.items():
        checks.add_error(name, error, _ALGEBRA_TOLERANCE)
    symmetric = reduction.reduce(base[free][:, free].tocsr())   # entries summed in another order across the diagonal
    checks.add_error('reduced_symmetric', abs(symmetric - symmetric.T).max() / abs(symmetric).max(),
                     _ALGEBRA_TOLERANCE)
    pairs_hold = all(np.abs(fixed[d] - s * fixed[r]) <= 0.0 for d, r, s in zip(destination, source, sign)
                     if not (np.isnan(fixed[d]) or np.isnan(fixed[r])))
    full = np.where(np.isnan(fixed), 0.0, fixed)
    full[free] = reduction.prolong(rng.normal(size=reduction.n_reduced))
    residual = float(np.abs(full[destination] - sign * full[source]).max())
    checks.add('pairs_satisfied', pairs_hold and residual == 0.0, residual)


def _check_symmetry_map(checks):
    from .periodic_constraints import SymmetryMap
    quarter = SymmetryMap('rotation', angle=0.5 * math.pi, centre=(0.0, 0.0))
    checks.add('quarter_turn_snapped', np.array_equal(quarter.matrix(), [[0.0, -1.0], [1.0, 0.0]]),
               quarter.matrix().tolist())
    about_x = SymmetryMap('rotation', angle=0.5 * math.pi, centre=(0.0, 0.0, 0.0), axis=0)
    checks.add('quarter_turn_about_x', np.array_equal(about_x.vectors([[0.0, 1.0, 0.0]]), [[0.0, 0.0, 1.0]]),
               about_x.vectors([[0.0, 1.0, 0.0]]).tolist())
    checks.add('power', np.allclose(quarter.power(2).points([[1.0, 2.0]]), [[-1.0, -2.0]], atol=1e-15))
    _raises(checks, 'zero_shift_refused', lambda: SymmetryMap('translation', shift=(0.0, 0.0)), 'non-zero')


def _box_mesh():
    from .mesh3d import structured_box_mesh
    edges = np.linspace(0.0, _BOX_SIDE, _BOX_CELLS + 1)
    return structured_box_mesh(edges, edges, np.linspace(0.0, 0.5 * _BOX_SIDE, 3))


def _plane_edges(mesh, axis, value):
    ends = mesh.points[mesh.edges]   # (n_edges, 2, 3)
    return np.flatnonzero(np.all(np.abs(ends[:, :, axis] - value) <= 1e-9 * _BOX_SIDE, axis=1))


def _whitney(mesh, field):
    """Nedelec-1 dofs int E . t (lower -> higher node) of a field linear in x (exact: E at the midpoint x length)."""
    start, end = mesh.points[mesh.edges[:, 0]], mesh.points[mesh.edges[:, 1]]
    return np.einsum('ec,ec->e', field(0.5 * (start + end)), end - start)


def _check_edge_pairs(checks):
    """Quarter turn about z through the origin: y_lo edges onto x_lo edges, E = M x with M commuting with the rotation
    (E(R x) = R E(x)); translation by the box side along x: x_lo onto x_hi, a constant E; a half shift refused, and a
    half turn of y_lo onto itself (its Kuhn diagonals have no image edge: a mirrored mesh is needed)."""
    from .periodic_constraints import SymmetryMap, nedelec_edge_pairs
    mesh = _box_mesh()
    tolerance = 1e-7 * _BOX_SIDE
    matrix = np.array([[0.7, -1.3, 0.0], [1.3, 0.7, 0.0], [0.0, 0.0, -0.4]])
    dofs = _whitney(mesh, lambda points: points @ matrix.T)
    quarter = SymmetryMap('rotation', angle=0.5 * math.pi, centre=(0.0, 0.0, 0.0), axis=2)
    destination, source, orientation = nedelec_edge_pairs(mesh, _plane_edges(mesh, 1, 0.0), _plane_edges(mesh, 0, 0.0),
                                                          quarter, tolerance, 'quarter turn')
    checks.add('quarter_turn_count', destination.size == _plane_edges(mesh, 0, 0.0).size, int(destination.size))
    checks.add_error('quarter_turn_dofs', _relative(dofs[destination], orientation * dofs[source]), _EDGE_TOLERANCE)
    constant = np.array([0.3, -1.1, 0.7])
    dofs = _whitney(mesh, lambda points: np.broadcast_to(constant, points.shape))
    shift = SymmetryMap('translation', shift=(_BOX_SIDE, 0.0, 0.0))
    destination, source, orientation = nedelec_edge_pairs(mesh, _plane_edges(mesh, 0, 0.0),
                                                          _plane_edges(mesh, 0, _BOX_SIDE), shift, tolerance,
                                                          'translation')
    checks.add('translation_orientation', bool((orientation > 0.0).all()), int((orientation < 0.0).sum()))
    checks.add_error('translation_dofs', _relative(dofs[destination], orientation * dofs[source]), _EDGE_TOLERANCE)
    half = SymmetryMap('translation', shift=(0.5 * _BOX_SIDE, 0.0, 0.0))
    _raises(checks, 'wrong_shift_refused', lambda: nedelec_edge_pairs(
        mesh, _plane_edges(mesh, 0, 0.0), _plane_edges(mesh, 0, _BOX_SIDE), half, tolerance, 'half shift'),
        'no destination point')
    half_turn = SymmetryMap('rotation', angle=math.pi, centre=(0.5 * _BOX_SIDE, 0.0, 0.0), axis=2)
    on_face = _plane_edges(mesh, 1, 0.0)   # the face maps onto itself, but its Kuhn diagonals onto the other diagonals
    _raises(checks, 'unmirrored_half_turn_refused', lambda: nedelec_edge_pairs(
        mesh, on_face, on_face, half_turn, tolerance, 'half turn'), 'triangulated differently')


def renumbered_mesh(mesh, seed):
    """The mesh with its nodes in random order: tied faces then meet in every node permutation."""
    from .mesh3d import build_tetrahedron_mesh
    order = np.random.default_rng(seed).permutation(mesh.n_points)
    return build_tetrahedron_mesh(mesh.points[order], np.argsort(order)[mesh.tets], window=mesh.window)


def linear_field_dofs(dofs, constant, matrix) -> np.ndarray:
    """Degree-2 Nedelec dofs (unsplit map) of the field constant + matrix x, exact: the skew part lies in degree 1, the
    symmetric part is the gradient of the P2 potential x . S x / 2."""
    from .dofs3d import lagrange_dofs_3d, nedelec_degree_prolongation, nedelec_gradient_matrix
    symmetric, skew = 0.5 * (matrix + matrix.T), 0.5 * (matrix - matrix.T)
    points = lagrange_dofs_3d(dofs.mesh, 2).dof_points()
    potential = 0.5 * np.einsum('nc,cd,nd->n', points, symmetric, points)
    return (nedelec_degree_prolongation(dofs) @ _whitney(dofs.mesh, lambda at: constant + at @ skew.T)
            + nedelec_gradient_matrix(dofs) @ potential)


def tie_error(constraints, values) -> tuple:
    """(relative misfit of the dof values against P x their class roots, second terms used) of all free dofs."""
    fixed = constraints.propagate(np.full(constraints.n_dofs, np.nan))
    free = np.flatnonzero(np.isnan(fixed))
    reduction = constraints.reduction(free)
    fixed[free] = reduction.prolong(reduction.masters(values[free]))
    return _relative(fixed, values), 0 if reduction.second is None else int(reduction.second[0].size)


def _check_degree_2_ties(checks):
    """The quarter turn y_lo -> x_lo on a renumbered box: linear fields E(R x) = sign R E(x) satisfy the edge and face
    ties; held rows, a chain through a two-term row."""
    from .dofs3d import nedelec_dofs_3d
    from .mesh3d import window_faces
    from .periodic_constraints import PeriodicConstraints, SymmetryMap, nedelec_degree_2_ties, nedelec_edge_pairs
    mesh = renumbered_mesh(_box_mesh(), _SEED)
    dofs = nedelec_dofs_3d(mesh, 2)
    quarter = SymmetryMap('rotation', angle=0.5 * math.pi, centre=(0.0, 0.0, 0.0), axis=2)
    destination, source, orientation = nedelec_edge_pairs(mesh, _plane_edges(mesh, 1, 0.0), _plane_edges(mesh, 0, 0.0),
                                                          quarter, 1e-7 * _BOX_SIDE, 'quarter turn')
    # M R = +- R M: the periodic field of _check_edge_pairs, a traceless symmetric in-plane M turns into -M
    fields = {1.0: [[0.7, -1.3, 0.0], [1.3, 0.7, 0.0], [0.0, 0.0, -0.4]],
              -1.0: [[0.7, -1.3, 0.0], [-1.3, -0.7, 0.0], [0.0, 0.0, 0.0]]}
    for sign, matrix in fields.items():
        edge_ties, face_ties = nedelec_degree_2_ties(
            mesh, window_faces(mesh, 'y_lo'), window_faces(mesh, 'x_lo'), (destination, source, sign * orientation),
            sign, 'quarter turn')
        constraints = PeriodicConstraints(dofs.n_dofs, *edge_ties).attached(*face_ties)
        error, second = tie_error(constraints, linear_field_dofs(dofs, np.zeros(3), np.array(matrix)))
        name = 'periodic' if sign > 0.0 else 'antiperiodic'
        checks.add_error(f'degree_2_{name}_ties', error, _EDGE_TOLERANCE)
        checks.add(f'degree_2_{name}_second_terms', second > 0, second)
    held = np.full(dofs.n_dofs, np.nan)
    held[np.concatenate(face_ties[:2])] = 0.0   # whole faces at 0: their rows drop out
    value = constraints.propagate(held)
    checks.add('held_faces_drop_out', constraints.reduction(np.flatnonzero(np.isnan(value))).second is None)
    row = face_ties[3][0][:1]
    held[:] = np.nan
    held[row] = 0.0
    value = constraints.propagate(held)
    _raises(checks, 'half_held_face_refused', lambda: constraints.reduction(np.flatnonzero(np.isnan(value))),
            'tied to two others')
    fresh = np.setdiff1d(np.arange(dofs.n_dofs), constraints.tied)[:1]
    _raises(checks, 'chained_tie_refused', lambda: constraints.attached(fresh, row, 1.0), 'chain')


def _check_periodic_constraints(_):
    checks = SubChecks()
    _check_classes(checks)
    _check_subsets_and_electrodes(checks)
    _check_reduction(checks)
    _check_symmetry_map(checks)
    _check_edge_pairs(checks)
    _check_degree_2_ties(checks)
    return checks.result()


PERIODIC_CONSTRAINTS_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_periodic_constraints',
        label='FEM periodic constraints: classes, master-slave reduction, edge and face pairing',
        description=(
            'CPU checks of fem.periodic_constraints: a chain x1 = x0, x2 = -x1 and a loop forcing x4 = -x3 = -x4 '
            '(zero class), propagated fixed values, prolongation satisfying every pair; refused: disagreeing fixed '
            'values, a held zero class, a free set splitting a class, a sign other than +-1. The classes restricted '
            'to a subset without the chain\'s middle dof (still tied, the zero class still zero), column_of the '
            'class root (a fixed dof refused); electrode_pairs ties each electrode to its lowest dof, a dof of two '
            'electrodes and an empty electrode refused. Random symmetric sparse '
            f'K (real and complex, {_N_DOFS} dofs) with random +-1 pairs: P^T K P by scatter, its reuse on the same '
            f'pattern, P^T r, P y and P^T C against explicit sparse products ({_ALGEBRA_TOLERANCE:g} x the largest '
            'entry), the reduced matrix exactly symmetric. Quarter turns snapped exactly. Nedelec-1 edge pairs of a '
            f'{_BOX_CELLS} x {_BOX_CELLS} x 2 Kuhn box: a quarter turn about z (y_lo onto x_lo) of E = M x with M '
            'commuting with the rotation, and a translation (x_lo onto x_hi) of a constant E: dof_dst = orientation x '
            f'dof_src ({_EDGE_TOLERANCE:g}); refused: a half shift, a half turn of y_lo onto itself (the Kuhn diagonals '
            'have no image edge). Degree 2 on the box with randomly numbered nodes: a periodic and an antiperiodic '
            f'linear field satisfy the edge and 2 x 2 face ties of the quarter turn ({_EDGE_TOLERANCE:g}); faces held '
            'whole drop out; refused: a half-held face, a tie chained through a two-term row. error = number of failed '
            'sub-checks, tolerance 0.'),
        specs=lambda: {},
        check=_check_periodic_constraints,
        max_wall_time=60.0),
)
