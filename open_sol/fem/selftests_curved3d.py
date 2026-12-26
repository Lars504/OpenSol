"""Self-tests of curved (P2 isoparametric) tetrahedra (fem.curved3d with the Nedelec assembly, sampling and face
traces; CPU, specs() empty, check({}) on structured meshes, no gmsh): affine equivalence of straight midpoints, the
volume of a ball mapped from a Kuhn cube (straight ~h^2 vs curved ~h^3-h^4); ball_mesh / sphere_surface serve the em3d
curved cavity test (physics/em3d/selftests_curved_fem3d)."""
import math

import numpy as np

from ..model.schema import SelfTestCase
from ..model.selftest_helpers import SubChecks, max_relative_error

_EQUIVALENCE_RTOL = 1e-12          # curved path with chord midpoints vs the affine path
_BALL_CELLS = (4, 8)               # octant-split Kuhn cells per side of the cube mapped to the ball
_BALL_RADIUS = 1.0
_STRAIGHT_ORDER = 1.8              # observed volume convergence orders (asymptotic 2 / >= 3; estimates)
_CURVED_ORDER = 2.8
_VALLEY = 0.15                     # share by which the nodes beside an edge move towards each other: a valley
_CURVED_GAIN = 20.0                # straight / curved volume error on the finer ball
_SEED = 9


def _box_mesh():
    from .mesh3d import structured_box_mesh
    from .selftests_harmonic import _graded
    edges = _graded(4, 1.0)
    return structured_box_mesh(edges, edges * 0.8, edges * 1.2)


def ball_mesh(cells, radius=_BALL_RADIUS, octants=True):
    """Kuhn cube [-1, 1]^3 (cells even) split per octant along the cell diagonal from the corner nearest the centre
    (mirror-conforming on the mid planes), nodes mapped p -> p |p|_inf / |p|_2 (cube surface onto the sphere), scaled
    to radius; straight (no edge midpoints). Every element keeps its inner corner off the surface: the plain Kuhn split
    leaves flat elements with all four nodes on the sphere along the cube edges, which no P2 surface map can keep
    valid (its two curved boundary faces bulge into each other); octants False gives that one."""
    from .mesh3d import _KUHN_PATHS, build_tetrahedron_mesh
    if cells < 2 or cells % 2:
        raise ValueError(f'ball_mesh needs an even number of cells per side, got {cells}')
    size = cells + 1
    axis = np.linspace(-1.0, 1.0, size)
    points = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), axis=-1).reshape(-1, 3)
    index = np.stack(np.meshgrid(*(np.arange(cells),) * 3, indexing='ij'), axis=-1).reshape(-1, 3)
    mirrored = (index < cells // 2) & octants           # (c, 3): this axis's diagonal runs from the high side

    def node(offset):
        corner = index + np.where(mirrored, 1 - np.asarray(offset), np.asarray(offset))
        return (corner[:, 0] * size + corner[:, 1]) * size + corner[:, 2]

    tets = []
    for path in _KUHN_PATHS:
        offset = [0, 0, 0]
        nodes = [node(offset)]
        for step in path:
            offset[step] = 1
            nodes.append(node(offset))
        tets.append(np.stack(nodes, axis=1))
    norm = np.linalg.norm(points, axis=1)
    scale = np.where(norm > 0.0, np.abs(points).max(axis=1) / np.where(norm > 0.0, norm, 1.0), 0.0)
    return build_tetrahedron_mesh(radius * points * scale[:, None], np.concatenate(tets))


def sphere_surface(radius=_BALL_RADIUS):
    from .curved3d import AnalyticSurface
    return AnalyticSurface('sphere', np.zeros(3), float(radius))


def _volume(mesh):
    """Volume of the mesh through the element maps (P2 on curved elements, degree-6 rule)."""
    from .curved3d import p2_geometry
    from .quadrature3d import tetrahedron_rule
    straight = ~mesh.curved_elements()
    total = float(mesh.volumes(np.flatnonzero(straight)).sum())
    curved = np.flatnonzero(~straight)
    if curved.size:
        rule = tetrahedron_rule(6)
        _, _, determinant, _ = p2_geometry(mesh, curved, rule.points)
        total += float(np.sum(np.abs(determinant) * rule.weights[None, :]))
    return total


def _check_equivalence(_):
    """Chord midpoints: the P2 geometry equals the affine one, the curved Nedelec blocks (element-constant and callable
    coefficients) equal the affine blocks, owner traces equal the face-only traces, the Newton inverse round-trips."""
    from dataclasses import replace

    from .assembly3d import curved_nedelec_blocks, nedelec_blocks_3d
    from .curved3d import p2_geometry, p2_reference
    from .dofs3d import nedelec_dofs_3d
    from .elements3d import tetrahedron_geometry
    from .nedelec_faces3d import _owner_traces, region_faces, tangential_traces
    from .quadrature3d import tetrahedron_rule
    checks = SubChecks()
    add = checks.add_bound
    base = _box_mesh()
    mesh = replace(base, edge_midpoints=base.points[base.edges].mean(axis=1))
    add('straight_midpoints_not_curved', float(mesh.curved), 0.0)
    elements = np.arange(mesh.n_elements)
    rule = tetrahedron_rule(4)
    _, jacobian, determinant, inverse = p2_geometry(mesh, elements, rule.points)
    affine = tetrahedron_geometry(mesh, elements)
    add('p2_jacobian_affine', max_relative_error(jacobian, np.broadcast_to(affine.jacobian[:, None], jacobian.shape)),
        _EQUIVALENCE_RTOL)
    add('p2_inverse_affine', max_relative_error(inverse, np.broadcast_to(affine.inverse[:, None], inverse.shape)),
        _EQUIVALENCE_RTOL)
    eps = 1.0 + np.arange(mesh.n_elements) % 3
    for order in (1, 2):
        dofs = nedelec_dofs_3d(mesh, order)
        _, curl, mass = nedelec_blocks_3d(dofs, 1.0, eps)
        curved_curl, curved_mass = curved_nedelec_blocks(dofs, 1.0, eps, elements, 2 * order)
        add(f'blocks_constant_p{order}', max(max_relative_error(curved_curl, curl),
                                             max_relative_error(curved_mass, mass)), _EQUIVALENCE_RTOL)

        def stretch(points, chunk):
            return 1.0 + 0.3j * points[..., 0][..., None] * np.ones(3)
        _, curl_callable, mass_callable = nedelec_blocks_3d(dofs, stretch, stretch, degree=2 * order + 2)
        curved_curl, curved_mass = curved_nedelec_blocks(dofs, stretch, stretch, elements, 2 * order + 2)
        add(f'blocks_callable_p{order}', max(max_relative_error(curved_curl, curl_callable),
                                             max_relative_error(curved_mass, mass_callable)), _EQUIVALENCE_RTOL)
        surface = region_faces(mesh, np.ones(mesh.n_elements, dtype=bool))
        rows = np.arange(len(surface))
        add(f'owner_traces_p{order}', max_relative_error(_owner_traces(surface, rows, order, 4),
                                                         tangential_traces(surface, order, 4)), _EQUIVALENCE_RTOL)
    rng = np.random.default_rng(_SEED)
    sample = rng.integers(0, mesh.n_elements, 50)
    reference = rng.dirichlet(np.ones(4), 50)[:, 1:]
    points, _, _, _ = p2_geometry(mesh, sample, reference[:, None, :])
    found = p2_reference(mesh, sample, points[:, 0], np.full((50, 3), 0.25))
    add('newton_round_trip', float(np.abs(found - reference).max()), 1e-10)
    del determinant
    return checks.result(elements=mesh.n_elements)


def _check_ball_volume(_):
    """Ball volume error of straight vs curved geometry at two refinements: orders and the gain."""
    from .curved3d import curved_mesh
    checks = SubChecks()
    add = checks.add_bound
    exact = 4.0 / 3.0 * math.pi * _BALL_RADIUS ** 3
    errors = {'straight': [], 'curved': []}
    for cells in _BALL_CELLS:
        straight = ball_mesh(cells)
        curved = curved_mesh(straight, [sphere_surface()])
        errors['straight'].append(abs(float(straight.volumes().sum()) / exact - 1.0))
        errors['curved'].append(abs(_volume(curved) / exact - 1.0))
    ratio = _BALL_CELLS[1] / _BALL_CELLS[0]
    add('straight_order', math.log(errors['straight'][0] / errors['straight'][1]) / math.log(ratio),
        _STRAIGHT_ORDER, at_least=True)
    add('curved_order', math.log(errors['curved'][0] / errors['curved'][1]) / math.log(ratio), _CURVED_ORDER,
        at_least=True)
    add('curved_gain', errors['straight'][1] / errors['curved'][1], _CURVED_GAIN, at_least=True)
    errors['valley'] = _valley_checks(checks, exact)
    return checks.result(errors=errors)


def _valley_checks(checks, exact) -> float:
    """What gmsh leaves here and there: a flat element outside, over an edge where two facets form a valley, all four
    nodes on the sphere. The edges of one stay straight and all others bend; those of a plain Kuhn ball, which has such
    elements along whole lines, are too many: refused. Returns the volume error."""
    from .curved3d import curved_mesh
    from .mesh3d import build_tetrahedron_mesh
    ball = ball_mesh(_BALL_CELLS[1])
    outer = np.flatnonzero(ball.face_elements[:, 1] < 0)
    centres = ball.points[ball.faces[outer]].mean(axis=1)
    first = outer[np.argmax(centres[:, 2])]                    # the facet next to the pole and one across an edge
    shared = np.array([len(set(ball.faces[first]) & set(face)) for face in ball.faces[outer]])
    nodes = [(set(ball.faces[face]) ^ set(ball.faces[first]), set(ball.faces[face]) & set(ball.faces[first]))
             for face in outer[shared == 2]]
    apart, edge = max(nodes, key=lambda pair: np.linalg.norm(np.subtract(*ball.points[sorted(pair[1])])))
    apart, edge = sorted(apart), sorted(edge)                  # the longest edge: across it lies the shortest diagonal
    points = ball.points.copy()
    points[apart] += _VALLEY * (points[apart].mean(axis=0) - points[apart])
    points[apart] *= _BALL_RADIUS / np.linalg.norm(points[apart], axis=1)[:, None]
    valley = build_tetrahedron_mesh(points, np.concatenate([ball.tets, [[*apart, *edge]]]),
                                    region=np.append(np.zeros(ball.n_elements, dtype=np.int32), -1))
    curved = curved_mesh(valley, [sphere_surface()])
    flat = curved.element_edges[-1]
    checks.add('valley_stays_straight', not curved.thin_elements and np.array_equal(
        curved.edge_midpoints[flat], points[curved.edges[flat]].mean(axis=1)), int(curved.curved_elements().sum()))
    checks.add('straight_edges_counted', curved.straight_edges == (5, 1152), curved.straight_edges)   # 8^2 x 6 x 3
    error = abs(_volume(curved) / exact - 1.0)
    checks.add_bound('valley_gain', abs(float(valley.volumes().sum()) / exact - 1.0) / error, _CURVED_GAIN,
                     at_least=True)
    checks.add_raises('plain_kuhn_refused', lambda: curved_mesh(ball_mesh(_BALL_CELLS[0], octants=False),
                                                                [sphere_surface()]))
    return error


def _check_tangent_blocks(_):
    """nedelec_curl_tangent_blocks_3d with a diagonal tensor per rule point (the per-element nu of every axis) equals
    the curl blocks of nedelec_blocks_3d, degree 1 and 2, on the graded box; nedelec_blocks_3d with full tensors: a
    rotated symmetric nu per element equals nedelec_curl_tangent_blocks_3d of it, a diagonal eps given as (m, 3, 3)
    equals the diagonal mass blocks, and a SplitCoefficient (the same tensors by a callable on half the elements)
    equals the per-element blocks."""
    from .assembly import SplitCoefficient
    from .assembly3d import _PAIR_FIRST, _PAIR_SECOND, nedelec_blocks_3d, nedelec_curl_tangent_blocks_3d
    from .dofs3d import nedelec_dofs_3d
    from .quadrature3d import tetrahedron_rule
    mesh = _box_mesh()
    rng = np.random.default_rng(_SEED)
    nu = rng.uniform(0.5, 2.0, (mesh.n_elements, 3))
    rotations = np.linalg.qr(rng.normal(size=(mesh.n_elements, 3, 3)))[0]
    full_nu = np.einsum('mab,mb,mcb->mac', rotations, nu, rotations)   # R diag(nu) R^T: symmetric, off-diagonal
    full_eps = np.zeros((mesh.n_elements, 3, 3))
    full_eps[:, np.arange(3), np.arange(3)] = nu
    varying = rng.random(mesh.n_elements) < 0.5
    split_nu = SplitCoefficient(full_nu, lambda points, chunk: np.broadcast_to(
        full_nu[chunk][:, None], points.shape[:2] + (3, 3)), varying)
    split_eps = SplitCoefficient(nu, lambda points, chunk: np.broadcast_to(
        full_eps[chunk][:, None], points.shape[:2] + (3, 3)), ~varying)
    elements = np.arange(mesh.n_elements, dtype=np.int64)
    checks = SubChecks()

    def compared(name, blocks, expected):
        checks.add_error(name, float(np.abs(blocks - expected).max()) / float(np.abs(expected).max()),
                         _EQUIVALENCE_RTOL)
    for degree in (1, 2):
        dofs = nedelec_dofs_3d(mesh, degree)
        n_points = len(tetrahedron_rule(2 * degree).weights)
        _, expected, expected_mass = nedelec_blocks_3d(dofs, nu, nu, elements)
        tensor = np.zeros((mesh.n_elements, n_points, 6))
        tensor[..., :3] = nu[:, None, :]
        compared(f'degree_{degree}', nedelec_curl_tangent_blocks_3d(dofs, tensor, elements), expected)
        rotated = np.broadcast_to(full_nu[:, None, _PAIR_FIRST, _PAIR_SECOND], (mesh.n_elements, n_points, 6))
        _, full_curl, full_mass = nedelec_blocks_3d(dofs, full_nu, full_eps, elements)
        compared(f'full_curl_degree_{degree}', full_curl, nedelec_curl_tangent_blocks_3d(dofs, rotated, elements))
        compared(f'full_mass_degree_{degree}', full_mass, expected_mass)
        _, split_curl, split_mass = nedelec_blocks_3d(dofs, split_nu, split_eps, elements)
        compared(f'split_curl_degree_{degree}', split_curl, full_curl)
        compared(f'split_mass_degree_{degree}', split_mass, expected_mass)
    return checks.result()


def _chunk_blocks(dofs, curl, mass, degree):
    """blocks(chunk) of assemble_nedelec_parts_3d: nedelec_blocks_3d's (K, M) of a chunk."""
    from .assembly3d import nedelec_blocks_3d

    def blocks(chunk):
        return nedelec_blocks_3d(dofs, curl, mass, chunk, degree)[1:]
    return blocks


def _csr_error(found, expected) -> float:
    """inf unless found has expected's shape and pattern (indptr, indices), else max |data difference| / max |data|."""
    if found is None or expected is None:
        return 0.0 if found is None and expected is None else math.inf
    if (found.shape != expected.shape or not np.array_equal(found.indptr, expected.indptr)
            or not np.array_equal(found.indices, expected.indices)):
        return math.inf
    if not expected.nnz:
        return 0.0
    return float(np.abs(found.data - expected.data).max()) / max(float(np.abs(expected.data).max()), 1e-300)


def _check_streamed_assembly(_):
    """assemble_nedelec_3d / assemble_nedelec_parts_3d (streamed into the kept pattern / slot maps) against the whole
    stacks of nedelec_blocks_3d summed by element_blocks_csr: same pattern, data within 1e-12, on the graded box with
    ~10 % bent edges (straight and curved elements), Nedelec degree 1 and 2: all elements with per-element nu / eps
    (the public wrapper, one chunk), an element subset with a complex callable stretch (several chunks), two parts
    (subset constant + rest callable, like the window and PML shell) with a free restriction; each over
    NEDELEC_REUSE_CALLS + 1 repeated calls (the last two on the kept slot maps, which must be kept)."""
    from dataclasses import replace

    from .assembly3d import (_NEDELEC_PATTERNS, NEDELEC_REUSE_CALLS, assemble_nedelec_3d, assemble_nedelec_parts_3d,
                             element_blocks_csr, nedelec_blocks_3d)
    from .dofs3d import nedelec_dofs_3d
    checks = SubChecks()
    base = _box_mesh()
    rng = np.random.default_rng(_SEED)
    ends = base.points[base.edges]
    lengths = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    bent = rng.random(base.n_edges) < 0.1
    midpoints = ends.mean(axis=1)
    midpoints[bent] += 0.02 * lengths[bent, None] * rng.standard_normal((int(bent.sum()), 3))
    mesh = replace(base, edge_midpoints=midpoints)
    curved = mesh.curved_elements()
    checks.add_bound('mixed_straight_and_curved', float(min(curved.sum(), (~curved).sum())), 1.0, at_least=True)
    nu = rng.uniform(0.5, 2.0, (mesh.n_elements, 3))
    eps = 1.0 + np.arange(mesh.n_elements) % 3
    subset = rng.random(mesh.n_elements) < 0.6

    def stretch(points, chunk):
        return 1.0 + 0.3j * points[..., 0][..., None] * np.ones(3)
    for order in (1, 2):
        dofs = nedelec_dofs_3d(mesh, order)
        varying = 2 * order + 2
        free = np.flatnonzero(rng.random(dofs.n_dofs) < 0.9)
        cases = {'all_constant': ([(None, nu, eps, None)], None, None),
                 'subset_callable': ([(subset, stretch, stretch, varying)], None, 37),
                 'parts_free': ([(subset, nu, eps, None), (~subset, stretch, stretch, varying)], free, 53)}
        for name, (spec, free_dofs, stream) in cases.items():
            listed, curls, masses = [], [], []
            for elements, curl, mass, degree in spec:
                part_elements, curl_blocks, mass_blocks = nedelec_blocks_3d(dofs, curl, mass, elements, degree)
                listed.append(part_elements)
                curls.append(curl_blocks)
                masses.append(mass_blocks)
            expected = element_blocks_csr(dofs.n_dofs, dofs.element_dofs[np.concatenate(listed)], (curls, masses),
                                          free=free_dofs)
            worst = 0.0
            for _call in range(NEDELEC_REUSE_CALLS + 1):
                if stream is None:
                    found = assemble_nedelec_3d(dofs, nu, eps)
                else:
                    parts = [(elements, _chunk_blocks(dofs, curl, mass, degree))
                             for elements, curl, mass, degree in spec]
                    found = assemble_nedelec_parts_3d(dofs, parts, free=free_dofs, stream_elements=stream)
                worst = max(worst, *(_csr_error(matrix, reference) for matrix, reference in zip(found, expected)))
            checks.add_error(f'{name}_p{order}', worst, _EQUIVALENCE_RTOL)
            state = _NEDELEC_PATTERNS.get(dofs)
            checks.add_bound(f'{name}_p{order}_slot_map_kept', float(state is None or state[2] is None), 0.0)
        curl, mass = assemble_nedelec_3d(dofs, None, eps, elements=subset)
        expected = element_blocks_csr(dofs.n_dofs, dofs.element_dofs[np.flatnonzero(subset)],
                                      (nedelec_blocks_3d(dofs, None, eps, subset)[2],))[0]
        checks.add_error(f'mass_only_p{order}', max(_csr_error(curl, None), _csr_error(mass, expected)),
                         _EQUIVALENCE_RTOL)
    return checks.result(elements=mesh.n_elements, curved_elements=int(curved.sum()))


CURVED_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='fem_curved3d_equivalence',
        label='FEM tetrahedra: curved geometry with straight midpoints = affine',
        description='CPU: a graded Kuhn box with chord midpoints as P2 geometry: not curved, P2 Jacobians / inverses '
                    'equal the affine ones, curved_nedelec_blocks (degree 1 and 2, per-element eps and a complex '
                    'callable stretch) equal the affine nedelec_blocks_3d, owner traces equal the face-only traces of '
                    'the box surface (1e-12), the Newton inverse map round-trips 50 random points (1e-10). error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_equivalence,
        max_wall_time=60.0),
    SelfTestCase(
        name='fem_curved3d_ball_volume',
        label='FEM tetrahedra: ball volume, straight vs curved geometry',
        description='CPU: octant-split Kuhn cubes of 4 and 8 cells per side mapped onto the unit ball (curved_mesh '
                    'snaps the boundary edge midpoints onto the sphere): straight volume error order >= 1.8, curved '
                    '(P2 map, degree-6 rule) order >= 2.8 and 20 x smaller on the finer ball (measured 1.93, 3.89, '
                    '457). One flat element over a valley of the finer surface, all nodes on the sphere, keeps '
                    'straight edges without losing that gain; the plain Kuhn ball, full of them, is refused. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_ball_volume,
        max_wall_time=60.0),
    SelfTestCase(
        name='fem_nedelec_tangent_blocks',
        label='FEM tetrahedra: full-tensor and split Nedelec blocks',
        description='CPU: on the graded Kuhn box, nedelec_curl_tangent_blocks_3d (a symmetric tensor per rule point, '
                    'the Newton tangent of magnetic_fields_transient_3d) with a diagonal tensor (random nu per element '
                    'and axis) equals the curl blocks of nedelec_blocks_3d; nedelec_blocks_3d with full (m, 3, 3) '
                    'tensors (a randomly rotated nu: = nedelec_curl_tangent_blocks_3d of it; a diagonal eps: = the '
                    'diagonal mass blocks) and with SplitCoefficients (the same tensors by callables on a random half '
                    'of the elements) equals the per-element blocks; Nedelec degree 1 and 2 (1e-12). error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_tangent_blocks,
        max_wall_time=60.0),
    SelfTestCase(
        name='fem_nedelec_streamed_assembly',
        label='FEM tetrahedra: streamed Nedelec assembly = whole-stack assembly',
        description='CPU: on the graded Kuhn box with ~10 % bent edges (straight and curved elements), '
                    'assemble_nedelec_3d / assemble_nedelec_parts_3d (blocks streamed per chunk into the kept pattern, '
                    'slot maps kept from the NEDELEC_REUSE_CALLS-th call) equal nedelec_blocks_3d + element_blocks_csr '
                    '(same CSR pattern, data within 1e-12 of the largest entry), Nedelec degree 1 and 2: all elements '
                    '(per-element nu / eps), a subset with a complex callable stretch over several chunks, window + '
                    'shell parts with a free restriction, each over NEDELEC_REUSE_CALLS + 1 calls (slot map kept), and '
                    'a mass-only call (K None). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_streamed_assembly,
        max_wall_time=60.0),
)
