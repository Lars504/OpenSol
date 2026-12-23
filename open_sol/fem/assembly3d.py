"""Assembly on a TetrahedronMesh: the Nedelec curl-curl and vector mass matrices with diagonal or full symmetric
tensor coefficients at quadrature points (PML stretch tensors, anisotropy, infinite-element layers); Lagrange P1 / P2
stiffness (full 3 x 3 tensors), mass, volume / point / gradient loads, face (Robin / Neumann) masses and loads, face
surface-gradient stiffness (tangential Laplacian of a wall), element integrals, field values at rule points or shared
reference points; Dirichlet elimination (fem.assembly's, dimension-free). Affine elements; the Nedelec blocks, and the
Lagrange terms of a dof map with geometry_order 2, also on curved (P2 isoparametric) elements. Host numpy, scipy inside
functions."""
# Coefficients: a number, per-element values over the WHOLE mesh ((n_elements,) isotropic, (n_elements, 3) diagonal,
# Lagrange stiffness and the Nedelec matrices also (n_elements, 3, 3) full), or a callable f(points (m, q, 3), mesh
# elements (m,)) -> (m, q) / (m, q, 3) / (m, q, 3, 3) at the quadrature points. Nedelec full tensors must be symmetric
# (complex symmetric for complex ones; checked to _SYMMETRY_RTOL): T = P^T C P folds to the 6 pairs of _NEDELEC_PAIRS.
# Face coefficients: a number, per mesh face (n_faces,), or f(points (k, q, 3), faces (k,)) -> (k, q). The default
# rule degree 2 x degree is exact for affine elements with element-constant coefficients; a varying coefficient (PML,
# x / y / z expressions) wants 2 more. Unconjugated products: complex coefficients give complex symmetric matrices.
# `elements` = None (all), indices or a bool mask; the matrices keep the full dof numbering (rows of dofs no listed
# element touches stay empty).
# Lagrange stiffness / mass (S4): an element-constant coefficient (number / per-element values) takes the affine
# reference form (one (m, 9) @ (9, n n) product, or c |det J| x the reference mass), only callables (and the varying
# elements of a SplitCoefficient: the PML shell) are integrated point by point. A dof map's element set assembled
# PATTERN_REUSE_CALLS times keeps its slot map (fixed_pattern.FixedPatternCsr): later terms and re-assemblies sum
# blocks by bincount instead of COO -> CSR (same canonical pattern, explicit zeros kept).
# Nedelec matrices (assemble_nedelec_3d, assemble_nedelec_parts_3d: em_fdfd_3d assembles K, M, W once per driven
# frequency): blocks are computed per STREAM_ELEMENTS chunk and summed straight into the CSR data, never as whole
# (m, n, n) stacks (degree 2 on 64k elements: 400-800 MB each). The value-free pattern of the listed elements' dofs is
# kept per dof map from the first call (fixed_pattern.kept_pattern); until a slot map is kept each chunk is scattered
# by a slot search (numba binary search, else one searchsorted per chunk shared by every matrix); the
# NEDELEC_REUSE_CALLS-th call on one element list (parts, order and chunk size: the digest) keeps the chunks' slot
# maps (int32 per block entry, <= PATTERN_MAX_SLOT_BYTES), it and later calls sum by the row-parallel numba row sum /
# bincount.
# The free restriction is fixed_pattern.free_restriction (kept per pattern arrays: K, M, W and later calls share it).
# nedelec_blocks_3d stays public (raw stacks for callers that edit blocks; the curved split per call / chunk).
# Nedelec SplitCoefficient (an infinite-element layer: the constant part on ordinary elements, the callable on the
# `varying` ones at SplitCoefficient.degree, None = the call's): nedelec_blocks_3d groups the element list once per
# call by the (curl, mass) parts and runs each group through the plain path (one group: no copy), so ordinary elements
# keep the affine reference form; curl and mass may be split by different masks / degrees. Diagonal coefficients stay
# on the cheaper (m, 3 c, 6) pair maps; full ones go through the (m, 6, 6) pair-pair maps (_pair_pair_maps).
# Curved elements (TetrahedronMesh.curved_elements, fem.curved3d): nedelec_blocks_3d splits the element list once per
# call into straight elements (the affine path, unchanged) and curved ones, integrated point by point with the P2 map
# (per-point P = J / det J, J^-T; weights |det J| w; callables see the curved points) at the rule degree +
# CURVED_EXTRA_DEGREE; a straight mesh (edge_midpoints None) never enters the curved path.
# The Lagrange assemblers stay affine on every mesh (they ignore edge_midpoints) unless the dof map is isoparametric
# (DofMap3D.geometry_order 2: the solid). Then rule_chunks_3d lists the straight elements first (unchanged affine
# path), then the curved ones with a curved3d.CurvedGeometry at the rule degree + CURVED_EXTRA_DEGREE, and a face set
# with a bent edge is integrated over its P2 faces. Why + 2: det J (J^-T grad N) = cof J grad N is a polynomial of
# degree 2 x (2 - 1) + 1 = 3 and det J one of degree 3, so with P2 fields the rule of the stiffness (2 -> 4) integrates
# the virtual work of a uniform stress exactly (the patch test) and those of the loads (4 -> 6) the work of a uniform
# force density (degree 5); the rest of the integrands is rational, the quadrature error of higher order than the
# interpolation error (the usual condition: exact for degree 2 (k - 1) on the reference element).
# Off-diagonal mass tensors (nedelec_off_diagonal_blocks_3d: crystals at an angle, gyrotropic media): blocks of the
# listed elements only, added by the caller to the diagonal mass blocks, so diagonal elements keep their cost.
# D_i = sum_{j != i} s_ij E_j (symmetric shear s) + j (E x g)_i (axial vector g, D_i = j e_ijk E_j g_k). Shear: the last
# three rows of _pair_pair_maps against the folded pair products (exactly symmetric blocks). Axial: W_i . (W_j x g) =
# g . (W_i x W_j), and with W = J^-T w (reference w) W_i x W_j = J (w_i x w_j) / det J, so the block is j (J^T g /
# det J) . (w_i x w_j) |det J|: three reference products, exactly antisymmetric (row i = test, column j = trial). A
# complex coordinate stretch S = diag(s_x, s_y, s_z) maps a tensor as det S S^-1 C S^-1: xy by s_z, xz by s_y,
# yz by s_x, and g to (s_x g_x, s_y g_y, s_z g_z).
import functools
import hashlib
import math
import weakref

import numpy as np

from .assembly import (PATTERN_MAX_SLOT_BYTES, PATTERN_REUSE_CALLS, DirichletSystem,   # noqa: F401
                       SplitCoefficient, _tensor_blocks, _to_csr, append_blocks, blocks_csr, eliminate_dirichlet,
                       restrict)   # DirichletSystem, eliminate_dirichlet, restrict, PATTERN_REUSE_CALLS,
#                                    SplitCoefficient (one class for 2D and 3D) re-exported
from .dofs3d import _face_edges
from .elements3d import (lagrange_basis_3d, nedelec_basis_3d, piola_vectors_3d,
                         tetrahedron_geometry)
from .fixed_pattern import scatter_add
from .quadrature3d import TETRAHEDRON_MAX_DEGREE, tetrahedron_rule, triangle_face_rule

CHUNK_ELEMENTS = 1000   # elements per vectorised block: (chunk, q <= 64, 20, 3) complex arrays stay <= ~60 MB
CURVED_EXTRA_DEGREE = 2   # extra rule degree on curved elements (non-polynomial P2 Jacobian inverses)
FACE_QUADRATURE_ENTRIES = 32      # face sets kept per DofMap3D (_face_entities), then the cache is cleared
STREAM_ELEMENTS = 8192   # elements per streamed chunk of assemble_nedelec_parts_3d (degree 2: ~52 MB complex / matrix)
# calls on one element list from which the Nedelec slot maps are kept (37k elements of degree 2: the numba build costs
# ~70 ms once, each call on the maps saves ~350 of 780 ms); a single assembly holds no map through its solve
NEDELEC_REUSE_CALLS = 2
_NEDELEC_PATTERNS = weakref.WeakKeyDictionary()   # DofMap3D -> [list digest, calls, slot pattern | None, element_dofs]


def element_chunks_3d(mesh, elements):
    """Yield (chunk, tetrahedron_geometry of it) per CHUNK_ELEMENTS block of an element index list."""
    for start in range(0, len(elements), CHUNK_ELEMENTS):
        chunk = elements[start:start + CHUNK_ELEMENTS]
        yield chunk, tetrahedron_geometry(mesh, chunk)


def split_curved(dofs, elements) -> tuple:
    """(straight elements, curved elements) of an int element list as an isoparametric Lagrange map integrates them
    (list order kept in both); any other map: all straight."""
    if not dofs.isoparametric:
        return elements, elements[:0]
    curved = dofs.mesh.curved_elements()[elements]
    return elements[~curved], elements[curved]


def curved_rule_degree(degree) -> int:
    """tetrahedron_rule degree on curved elements for the degree of the straight ones (header)."""
    return min(int(degree) + CURVED_EXTRA_DEGREE, TETRAHEDRON_MAX_DEGREE)


def point_chunks_3d(dofs, elements, reference_points):
    """element_chunks_3d of a Lagrange map at given reference points (q, 3): the straight elements, then the curved
    ones of an isoparametric map with their curved3d.CurvedGeometry at these points."""
    straight, curved = split_curved(dofs, elements)
    yield from element_chunks_3d(dofs.mesh, straight)
    if len(curved):
        from .curved3d import curved_geometry
        for start in range(0, len(curved), CHUNK_ELEMENTS):
            chunk = curved[start:start + CHUNK_ELEMENTS]
            yield chunk, curved_geometry(dofs.mesh, chunk, reference_points)


def rule_chunks_3d(dofs, elements, degree):
    """Yield (chunk, geometry, tetrahedron_rule) of the integrals of a Lagrange map over an int element list: straight
    elements first (affine, rule `degree`), then the curved ones of an isoparametric map (curved3d.CurvedGeometry at the
    points of rule curved_rule_degree(degree)). Rule tables belong to the yielded rule: read them per chunk."""
    straight, curved = split_curved(dofs, elements)
    rule = tetrahedron_rule(degree)
    for chunk, geometry in element_chunks_3d(dofs.mesh, straight):
        yield chunk, geometry, rule
    if len(curved):
        from .curved3d import curved_geometry
        rule = tetrahedron_rule(curved_rule_degree(degree))
        for start in range(0, len(curved), CHUNK_ELEMENTS):
            chunk = curved[start:start + CHUNK_ELEMENTS]
            yield chunk, curved_geometry(dofs.mesh, chunk, rule.points), rule


def _element_list(mesh, elements) -> np.ndarray:
    if elements is None:
        return np.arange(mesh.n_elements, dtype=np.int64)
    elements = np.asarray(elements)
    if elements.dtype == bool:
        if elements.shape != (mesh.n_elements,):
            raise ValueError(f'element mask has shape {elements.shape}, expected ({mesh.n_elements},)')
        return np.flatnonzero(elements).astype(np.int64)
    return np.unique(elements.astype(np.int64))


def coefficient_at(coefficient, points, elements, n_elements, n_points, full=False) -> np.ndarray:
    """(m, q, 3) diagonal-tensor values of a coefficient (module header forms) on elements (m,) at q points
    (points (m, q, 3), only read by callables); with full, a full symmetric tensor ((n_elements, 3, 3), a callable's
    (m, q, 3, 3)) comes back folded (m, q, 6) in _NEDELEC_PAIRS order (callers branch on the last axis: 3 or 6);
    without, a full tensor raises (diagonal-only consumers, e.g. fem.envelope3d)."""
    if isinstance(coefficient, SplitCoefficient):
        raise ValueError('coefficient_at: a SplitCoefficient is resolved per element part by nedelec_blocks_3d, not at '
                         'points (this consumer takes no SplitCoefficient)')
    if callable(coefficient):
        values = np.asarray(coefficient(points, elements))
        tensor = values.ndim == 4
    else:
        values = np.asarray(coefficient)
        tensor = values.ndim == 3
        if values.ndim == 0:
            values = np.broadcast_to(values, (len(elements), n_points))
        elif values.shape[0] == n_elements and (values.ndim in (1, 2) or values.shape[1:] == (3, 3)):
            values = values[elements]
            values = np.broadcast_to(values.reshape((len(elements), 1) + values.shape[1:]),
                                     (len(elements), n_points) + values.shape[1:])
        else:
            raise ValueError(f'coefficient of shape {values.shape}: expected a number, ({n_elements},), '
                             f'({n_elements}, 3), ({n_elements}, 3, 3) or a callable')
    if tensor:
        if not full:
            raise ValueError(f'coefficient of shape {values.shape}: a full 3 x 3 tensor where this consumer takes '
                             'diagonal coefficients only')
        if values.shape != (len(elements), n_points, 3, 3):
            raise ValueError(f'tensor coefficient values have shape {values.shape}, expected ({len(elements)}, '
                             f'{n_points}, 3, 3)')
        return _folded_symmetric(values)
    if values.ndim == 2:
        values = np.repeat(values[..., None], 3, axis=2)
    if values.shape != (len(elements), n_points, 3):
        raise ValueError(f'coefficient values have shape {values.shape}, expected ({len(elements)}, {n_points}[, 3])')
    return values


def assemble_nedelec_3d(dofs, curl_coefficient=None, mass_coefficient=None, elements=None, degree=None) -> tuple:
    """(K, M) scipy CSR (n_dofs, n_dofs): K = int curl W_i . nu curl W_j, M = int W_i . eps W_j over `elements` (None =
    all, indices or a bool mask) with coefficients nu = curl_coefficient, eps = mass_coefficient (module header forms,
    diagonal or full symmetric, or a SplitCoefficient; None skips that matrix: None returned); rule degree default 2 x the Nedelec degree (nedelec_blocks_3d); blocks streamed
    into one kept pattern (assemble_nedelec_parts_3d)."""
    def blocks(chunk):
        return nedelec_blocks_3d(dofs, curl_coefficient, mass_coefficient, chunk, degree)[1:]
    return assemble_nedelec_parts_3d(dofs, [(elements, blocks)])


def assemble_nedelec_parts_3d(dofs, parts, free=None, stream_elements=STREAM_ELEMENTS) -> tuple:
    """Canonical CSRs (explicit zeros kept) of several matrices of a Nedelec dof map summed over element parts, the
    blocks streamed per chunk of stream_elements (never whole (m, n, n) stacks): parts = [(elements (None = all,
    indices or a bool mask; sorted, unique), blocks(chunk int64 ascending) -> tuple of (k, n, n) blocks or None per
    matrix)], every chunk giving one tuple length and None for a matrix in all chunks or none (then None returned).
    Full (n_dofs, n_dofs), or with free (sorted dof indices) the free rows / columns renumbered (element_blocks_csr's
    free). The pattern of the part elements is kept per dof map; the slot map once NEDELEC_REUSE_CALLS calls asked for
    one element list (module header). Each matrix owns its index arrays (as element_blocks_csr)."""
    import scipy.sparse

    from .fixed_pattern import free_restriction, kept_pattern
    if dofs.family != 'nedelec':
        raise ValueError('assemble_nedelec_parts_3d needs a Nedelec dof map')
    if not parts:
        raise ValueError('assemble_nedelec_parts_3d: no element parts')
    stream_elements = int(stream_elements)
    if stream_elements < 1:
        raise ValueError(f'assemble_nedelec_parts_3d: stream_elements must be >= 1, got {stream_elements}')
    mesh, n, n_local = dofs.mesh, int(dofs.n_dofs), dofs.n_local
    parts = [(_element_list(mesh, elements), blocks_of) for elements, blocks_of in parts]
    listed = np.concatenate([elements for elements, _ in parts])
    # one (possibly empty) chunk per empty part, so every part's blocks tell which matrices it makes
    chunks = [(elements[start:start + stream_elements], blocks_of) for elements, blocks_of in parts
              for start in range(0, max(len(elements), 1), stream_elements)]
    base = kept_pattern(dofs, n, dofs.element_dofs[listed])
    grouped = _kept_nedelec_slots(dofs, base, listed, [len(elements) for elements, _ in parts], stream_elements,
                                  [chunk for chunk, _ in chunks if len(chunk)])
    keys = base._slot_keys() if grouped is None else None   # searched by the slot-free scatter of every chunk
    datas, present, group = [], None, 0
    for chunk, blocks_of in chunks:
        blocks = tuple(blocks_of(chunk))
        made = [block is not None for block in blocks]
        if present is None:
            present, datas = made, [None] * len(blocks)
        elif made != present:
            raise ValueError(f'assemble_nedelec_parts_3d: a chunk gave matrices {made}, an earlier one {present}')
        if not len(chunk):
            continue
        terms = []
        for index, block in enumerate(blocks):
            if block is None:
                continue
            block = np.asarray(block)
            if block.shape != (len(chunk), n_local, n_local):
                raise ValueError(f'assemble_nedelec_parts_3d: blocks of shape {block.shape} for {len(chunk)} elements '
                                 f'of {n_local} dofs')
            datas[index] = _widened(datas[index], block, base.nnz)
            terms.append((datas[index], block))
        if grouped is not None:
            for data, block in terms:
                grouped.add(data, group, block)
        else:   # base is the pattern of exactly these element dofs: no slot check
            base.add_element_terms(terms, dofs.element_dofs[chunk], check=False, slot_keys=keys)
        group += 1
        del blocks, terms
    del keys
    pattern = base if grouped is None else grouped
    free_mask = None
    if free is not None:
        free_mask = np.zeros(n, dtype=bool)
        free_mask[np.asarray(free, dtype=np.int64)] = True
    matrices = []
    for index, made in enumerate(present):
        if not made:
            matrices.append(None)
            continue
        data = np.zeros(pattern.nnz) if datas[index] is None else datas[index]
        datas[index] = None
        if free_mask is None:
            matrix = scipy.sparse.csr_matrix((data, pattern.indices.copy(), pattern.indptr.copy()), shape=(n, n))
        else:   # the restriction is kept per pattern arrays (fixed_pattern.free_restriction): K, M, ... share it
            full = pattern.full(data)
            full.has_canonical_format = True
            reduced = free_restriction(full, free_mask)
            del full
            matrix = scipy.sparse.csr_matrix((reduced.data, reduced.indices.copy(), reduced.indptr.copy()),
                                             shape=reduced.shape)
            del reduced
        del data
        matrix.has_canonical_format = True
        matrices.append(matrix)
    return tuple(matrices)


def nedelec_stream_bytes(n_elements, n_local, matrices, slot_map=True) -> int:
    """Host bytes assemble_nedelec_parts_3d holds besides its matrix-sized arrays (kept pattern, data, the restricted
    copies: booked with the matrices) for n_elements elements of n_local dofs: one streamed chunk of complex128 blocks
    per matrix (x 2: the chunk function's own temporaries, e.g. the curved / straight merge or the envelope sum) and,
    with slot_map (a repeated assembly), the kept int32 slot map when it is kept (<= PATTERN_MAX_SLOT_BYTES)."""
    n_elements, entries = int(n_elements), int(n_local) ** 2
    total = 2 * min(n_elements, STREAM_ELEMENTS) * entries * 16 * int(matrices)
    slots = 4 * n_elements * entries
    return total + (slots if slot_map and slots <= PATTERN_MAX_SLOT_BYTES else 0)


def _widened(data, blocks, nnz) -> np.ndarray:
    """The float64 / complex128 data (nnz,) a chunk's blocks are summed into: allocated at the first chunk, widened to
    complex when a later chunk is complex."""
    complex_blocks = np.iscomplexobj(blocks)
    if data is None:
        return np.zeros(nnz, dtype=np.complex128 if complex_blocks else np.float64)
    if complex_blocks and not np.iscomplexobj(data):
        return data.astype(np.complex128)
    return data


def _kept_nedelec_slots(dofs, base, listed, lengths, stream_elements, groups):
    """The kept FixedPatternCsr with the slot maps of the streamed chunks (groups: their element ids) of one element
    list (listed, the part lengths and the chunk size: the digest), built from the slot-free base pattern at the
    NEDELEC_REUSE_CALLS-th call on that list (slot map <= PATTERN_MAX_SLOT_BYTES), else None (slot-free scatter);
    one list per dof map, as assembly.kept_block_pattern."""
    hasher = hashlib.blake2b(np.ascontiguousarray(listed, dtype=np.int64), digest_size=16)
    hasher.update(np.array(list(lengths) + [stream_elements], dtype=np.int64).tobytes())
    digest = hasher.hexdigest()
    try:
        state = _NEDELEC_PATTERNS.get(dofs)
    except TypeError:   # not weak-referenceable: no reuse
        return None
    if state is None or state[0] != digest or state[3] is not dofs.element_dofs:
        state = [digest, 0, None, dofs.element_dofs]
        _NEDELEC_PATTERNS[dofs] = state
    state[1] += 1
    if (state[2] is None and state[1] >= NEDELEC_REUSE_CALLS
            and 4 * len(listed) * dofs.n_local ** 2 <= PATTERN_MAX_SLOT_BYTES):
        state[2] = base.with_groups([dofs.element_dofs[chunk] for chunk in groups])
    return state[2]


def nedelec_blocks_3d(dofs, curl_coefficient=None, mass_coefficient=None, elements=None, degree=None) -> tuple:
    """(elements (m,) int64 ascending, K blocks (m, n, n) or None, M blocks or None) of assemble_nedelec_3d before the
    sparse sum. Every block is T_ab against reference products (module constant _NEDELEC_PAIRS): T = P^T nu P |det J|
    per element (affine form) or per rule point (callables), P = J / det J for curls, J^-T for vectors; nu / eps
    diagonal or full symmetric (module header forms), or a SplitCoefficient (its varying elements by quadrature at its
    degree, None = this call's; module header)."""
    if dofs.family != 'nedelec':
        raise ValueError('assemble_nedelec_3d needs a Nedelec dof map')
    mesh = dofs.mesh
    elements = _element_list(mesh, elements)
    rule_degree = 2 * dofs.order if degree is None else int(degree)
    if isinstance(curl_coefficient, SplitCoefficient) or isinstance(mass_coefficient, SplitCoefficient):
        curl_blocks, mass_blocks = _split_nedelec_blocks(dofs, curl_coefficient, mass_coefficient, elements,
                                                         rule_degree)
        return elements, curl_blocks, mass_blocks
    curved = mesh.curved_elements()[elements] if mesh.edge_midpoints is not None else None
    if curved is not None and curved.any():   # module header: straight and curved parts, back in element order
        straight_part = _affine_nedelec_blocks(dofs, curl_coefficient, mass_coefficient, elements[~curved],
                                               rule_degree)
        curved_part = curved_nedelec_blocks(dofs, curl_coefficient, mass_coefficient, elements[curved],
                                            min(rule_degree + CURVED_EXTRA_DEGREE, TETRAHEDRON_MAX_DEGREE))
        merged = []
        for straight_blocks, curved_blocks in zip(straight_part, curved_part):
            if straight_blocks is None:
                merged.append(None)
                continue
            blocks = np.empty((len(elements),) + curved_blocks.shape[1:],
                              dtype=np.result_type(straight_blocks, curved_blocks))
            blocks[~curved], blocks[curved] = straight_blocks, curved_blocks
            merged.append(blocks)
        return elements, merged[0], merged[1]
    curl_blocks, mass_blocks = _affine_nedelec_blocks(dofs, curl_coefficient, mass_coefficient, elements, rule_degree)
    return elements, curl_blocks, mass_blocks


def _split_parts(coefficient, elements, n_elements, rule_degree) -> tuple:
    """(bool (m,) varying flags over elements or None, ((coefficient, rule degree) of the constant part[, of the
    varying part])) of a Nedelec coefficient: a SplitCoefficient gives two parts, anything else (None too) one."""
    if not isinstance(coefficient, SplitCoefficient):
        return None, ((coefficient, rule_degree),)
    constant = coefficient.constant
    if constant is None or callable(constant) or isinstance(constant, SplitCoefficient):
        raise ValueError('SplitCoefficient.constant must be a number or per-element values (nedelec_blocks_3d)')
    if not callable(coefficient.function):
        raise ValueError('SplitCoefficient.function must be a callable f(points, elements) (nedelec_blocks_3d)')
    varying = np.asarray(coefficient.varying)
    if varying.dtype != bool or varying.shape != (n_elements,):
        raise ValueError(f'SplitCoefficient.varying must be bool ({n_elements},), got {varying.dtype} {varying.shape}')
    degree = rule_degree if coefficient.degree is None else int(coefficient.degree)
    return varying[elements], ((constant, rule_degree), (coefficient.function, degree))


def _split_nedelec_blocks(dofs, curl_coefficient, mass_coefficient, elements, rule_degree) -> tuple:
    """(K blocks, M blocks) (m, n, n) or None of nedelec_blocks_3d with a SplitCoefficient: the elements grouped by
    their (curl part, mass part), each group through the plain nedelec_blocks_3d (curl and mass in one call when
    their degrees agree), the blocks back in element order (a single group: its blocks, no copy)."""
    n_elements = dofs.mesh.n_elements
    curl_flags, curl_parts = _split_parts(curl_coefficient, elements, n_elements, rule_degree)
    mass_flags, mass_parts = _split_parts(mass_coefficient, elements, n_elements, rule_degree)
    stacks = [None, None]
    for curl_label, (curl_part, curl_degree) in enumerate(curl_parts):
        for mass_label, (mass_part, mass_degree) in enumerate(mass_parts):
            selected = np.ones(len(elements), dtype=bool)
            if curl_flags is not None:
                selected &= curl_flags == bool(curl_label)
            if mass_flags is not None:
                selected &= mass_flags == bool(mass_label)
            positions = np.flatnonzero(selected)
            if not positions.size:
                continue
            subset = elements[positions]
            if curl_part is None or mass_part is None or curl_degree == mass_degree:
                part_degree = mass_degree if curl_part is None else curl_degree
                _, curl_blocks, mass_blocks = nedelec_blocks_3d(dofs, curl_part, mass_part, subset, part_degree)
            else:
                curl_blocks = nedelec_blocks_3d(dofs, curl_part, None, subset, curl_degree)[1]
                mass_blocks = nedelec_blocks_3d(dofs, None, mass_part, subset, mass_degree)[2]
            for index, blocks in enumerate((curl_blocks, mass_blocks)):
                if blocks is not None:
                    stacks[index] = _placed(stacks[index], blocks, positions, len(elements))
    return (_stacked(stacks[0], curl_coefficient, dofs.n_local), _stacked(stacks[1], mass_coefficient, dofs.n_local))


def _placed(stack, blocks, positions, count) -> np.ndarray:
    """The (count, n, n) stack with a group's blocks written at positions (ascending): the blocks themselves when the
    group is every element, else allocated on the first group, widened to complex when a later group is complex."""
    if stack is None and len(positions) == count:
        return blocks
    if stack is None:
        stack = np.empty((count,) + blocks.shape[1:], dtype=blocks.dtype)
    elif np.iscomplexobj(blocks) and not np.iscomplexobj(stack):
        stack = stack.astype(np.complex128)
    stack[positions] = blocks
    return stack


def _affine_nedelec_blocks(dofs, curl_coefficient, mass_coefficient, elements, rule_degree) -> tuple:
    """(K blocks, M blocks) (m, n, n) or None of straight elements (the affine form of nedelec_blocks_3d)."""
    mesh = dofs.mesh
    rule = tetrahedron_rule(rule_degree)
    needs_points = callable(curl_coefficient) or callable(mass_coefficient)
    curl_blocks = mass_blocks = None   # (m, n, n) stacks filled chunk by chunk (no list + concatenated copy)
    start = 0
    for chunk, geometry in element_chunks_3d(mesh, elements):
        absolute = np.abs(geometry.determinant)
        points = geometry.points(rule.points) if needs_points else None
        weights = absolute[:, None] * rule.weights[None, :] if needs_points else None   # (m, q)
        context = (chunk, mesh.n_elements, points, weights, absolute, dofs.order, rule_degree)
        if curl_coefficient is not None:
            curl_maps = geometry.jacobian / geometry.determinant[:, None, None]   # physical curl = P reference curl
            curl_blocks = _stored(curl_blocks, _mapped_blocks(curl_coefficient, curl_maps, 'curl', *context), start,
                                  len(elements))
        if mass_coefficient is not None:
            mass_maps = geometry.inverse.swapaxes(1, 2)   # physical vector = J^-T reference vector
            mass_blocks = _stored(mass_blocks, _mapped_blocks(mass_coefficient, mass_maps, 'mass', *context), start,
                                  len(elements))
        start += len(chunk)
    return _stacked(curl_blocks, curl_coefficient, dofs.n_local), _stacked(mass_blocks, mass_coefficient, dofs.n_local)


def _stacked(blocks, coefficient, n_local):
    """None without a coefficient, an empty (0, n, n) stack without elements, else the blocks."""
    if coefficient is None:
        return None
    return np.zeros((0, n_local, n_local)) if blocks is None else blocks


def curved_nedelec_blocks(dofs, curl_coefficient, mass_coefficient, elements, rule_degree) -> tuple:
    """(K blocks, M blocks) (m, n, n) or None of mesh elements (int (m,)) through their P2 map (fem.curved3d; on an
    element with straight midpoints exactly the affine blocks): per rule point P = J / det J (curls), J^-T (vectors),
    weights |det J| w, the coefficient (diagonal or full symmetric) at the curved points (module header forms)."""
    from .curved3d import p2_geometry
    mesh = dofs.mesh
    elements = np.asarray(elements, dtype=np.int64)
    rule = tetrahedron_rule(rule_degree)
    n_points = len(rule.weights)
    curl_blocks = mass_blocks = None
    for start in range(0, len(elements), CHUNK_ELEMENTS):
        chunk = elements[start:start + CHUNK_ELEMENTS]
        points, jacobian, determinant, inverse = p2_geometry(mesh, chunk, rule.points)
        weights = np.abs(determinant) * rule.weights[None, :]                    # (m, q)
        for kind, coefficient in (('curl', curl_coefficient), ('mass', mass_coefficient)):
            if coefficient is None:
                continue
            maps = jacobian / determinant[..., None, None] if kind == 'curl' else inverse.swapaxes(-1, -2)
            values = coefficient_at(coefficient, points, chunk, mesh.n_elements, n_points, full=True)
            values = values * weights[..., None]
            if values.shape[-1] == 6:   # full symmetric: (m, q, 6 l, 6 k) pair-pair maps per point
                tensor = np.einsum('mql,mqlk->mqk', values, _pair_pair_maps(maps)).reshape(len(chunk), -1)
            else:
                pair_maps = maps[..., :, _PAIR_FIRST] * maps[..., :, _PAIR_SECOND]   # (m, q, 3 c, 6)
                tensor = np.einsum('mqc,mqck->mqk', values, pair_maps).reshape(len(chunk), -1)
            blocks = _real_products(tensor, _nedelec_point_products(dofs.order, rule_degree, kind))
            blocks = blocks.reshape(len(chunk), dofs.n_local, dofs.n_local)
            if kind == 'curl':
                curl_blocks = _stored(curl_blocks, blocks, start, len(elements))
            else:
                mass_blocks = _stored(mass_blocks, blocks, start, len(elements))
    return _stacked(curl_blocks, curl_coefficient, dofs.n_local), _stacked(mass_blocks, mass_coefficient, dofs.n_local)


def nedelec_off_diagonal_blocks_3d(dofs, elements, shear=None, axial=None, stretches=None, degree=None) -> np.ndarray:
    """(m, n, n) mass blocks int W_i . (T W_j) dV of the off-diagonal tensor T per element (module header "Off-diagonal
    mass tensors"), rows in the order of `elements` (int (m,)): shear (m, 3) = the symmetric entries (xy, xz, yz), axial
    (m, 3) = the vector g of j E x g (either None: left out, not both), numbers real or complex; stretches: a callable
    points (m, q, 3) -> (m, q, 3) complex (s_x, s_y, s_z) of a coordinate stretch (a PML shell), None = none. Rule
    degree default 2 x the Nedelec degree (curved elements + CURVED_EXTRA_DEGREE through their P2 map)."""
    if dofs.family != 'nedelec':
        raise ValueError('nedelec_off_diagonal_blocks_3d needs a Nedelec dof map')
    mesh = dofs.mesh
    elements = np.asarray(elements, dtype=np.int64).reshape(-1)
    count, n_local = len(elements), dofs.n_local
    if shear is None and axial is None:
        raise ValueError('nedelec_off_diagonal_blocks_3d: neither shear nor axial entries')
    shear, axial = (None if values is None else np.asarray(values) for values in (shear, axial))
    for name, values in (('shear', shear), ('axial', axial)):
        if values is not None and values.shape != (count, 3):
            raise ValueError(f'nedelec_off_diagonal_blocks_3d: {name} of shape {values.shape}, expected ({count}, 3)')
    rule_degree = 2 * dofs.order if degree is None else int(degree)
    curved = mesh.curved_elements()[elements] if mesh.edge_midpoints is not None else np.zeros(count, dtype=bool)
    complex_blocks = axial is not None or stretches is not None or np.iscomplexobj(shear)
    blocks = np.zeros((count, n_local, n_local), dtype=np.complex128 if complex_blocks else np.float64)
    for on_curve in (False, True):
        positions = np.flatnonzero(curved == on_curve)
        part_degree = min(rule_degree + CURVED_EXTRA_DEGREE, TETRAHEDRON_MAX_DEGREE) if on_curve else rule_degree
        rule = tetrahedron_rule(part_degree)
        per_point = on_curve or stretches is not None   # else one term per element on the rule-summed products
        for start in range(0, len(positions), CHUNK_ELEMENTS):
            rows = positions[start:start + CHUNK_ELEMENTS]
            if on_curve:
                from .curved3d import p2_geometry
                points, jacobian, determinant, inverse = p2_geometry(mesh, elements[rows], rule.points)
            else:   # one map per element: a point axis of length 1 (broadcast)
                geometry = tetrahedron_geometry(mesh, elements[rows])
                points = geometry.points(rule.points) if per_point else None
                jacobian, inverse = geometry.jacobian[:, None], geometry.inverse[:, None]
                determinant = geometry.determinant[:, None]
            factors = np.ones((1, 1, 3)) if stretches is None else np.asarray(stretches(points))
            weights = rule.weights if per_point else np.ones(1)
            result = 0.0
            if shear is not None:   # (m, q, 1, 3) entries @ (m, q | 1, 3 rows, 6) maps
                values = (shear[rows][:, None, :] * factors[..., ::-1]
                          * (np.abs(determinant) * weights)[..., None])
                maps = _pair_pair_maps(inverse.swapaxes(-1, -2))[..., 3:, :]
                tensor = np.matmul(values[..., None, :], maps)[..., 0, :]
                products = (_nedelec_point_products if per_point else _nedelec_pair_products)(dofs.order, part_degree,
                                                                                             'mass')
                result = _real_products(tensor.reshape(len(rows), -1), products)
            if axial is not None:   # J^T g |det J| / det J = the row vector g J times the sign of det J
                values = axial[rows][:, None, :] * factors * (np.sign(determinant) * weights)[..., None]
                tensor = 1j * np.matmul(values[..., None, :], jacobian)[..., 0, :]
                result = result + _real_products(tensor.reshape(len(rows), -1),
                                                 _nedelec_cross_products(dofs.order, part_degree, not per_point))
            blocks[rows] = result.reshape(len(rows), n_local, n_local)
    return blocks


def _real_products(tensor, products) -> np.ndarray:
    """tensor @ products of a real products table: two real GEMMs for a complex tensor."""
    if not np.iscomplexobj(tensor):
        return tensor @ products
    blocks = np.empty((len(tensor), products.shape[1]), dtype=np.complex128)
    blocks.real = np.ascontiguousarray(tensor.real) @ products
    blocks.imag = np.ascontiguousarray(tensor.imag) @ products
    return blocks


def _stored(stack, blocks, start, count) -> np.ndarray:
    """The (count, n, n) stack with a chunk's blocks written at start: allocated on the first chunk, widened to complex
    when a later chunk is complex."""
    if stack is None:
        stack = np.empty((count,) + blocks.shape[1:], dtype=blocks.dtype)
    elif np.iscomplexobj(blocks) and not np.iscomplexobj(stack):
        stack = stack.astype(np.complex128)
    stack[start:start + len(blocks)] = blocks
    return stack


# symmetric component pairs (a, b), a <= b, of T_ab = sum_c P_ca nu_c P_cb: T is symmetric, so the 9 products W_i[a]
# W_j[b] fold to 6 (an off-diagonal pair carries W_i[a] W_j[b] + W_i[b] W_j[a])
_NEDELEC_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_PAIR_FIRST = np.array([pair[0] for pair in _NEDELEC_PAIRS])
_PAIR_SECOND = np.array([pair[1] for pair in _NEDELEC_PAIRS])
_OFF_DIAGONAL = _PAIR_FIRST != _PAIR_SECOND
_SYMMETRY_RTOL = 1e-10   # largest |C_cd - C_dc| / max |C| of a full Nedelec tensor (round-off of mapped tensors)


def _folded_symmetric(values) -> np.ndarray:
    """(..., 6) pairs (_NEDELEC_PAIRS order) of symmetric tensors (..., 3, 3), off-diagonal pairs the mean of both
    triangles; ValueError for an asymmetric tensor (the folded products assume C_cd = C_dc, unconjugated)."""
    upper = values[..., _PAIR_FIRST, _PAIR_SECOND]
    lower = values[..., _PAIR_SECOND, _PAIR_FIRST]
    if upper.size:
        scale = float(np.abs(upper).max())
        asymmetry = float(np.abs(upper[..., _OFF_DIAGONAL] - lower[..., _OFF_DIAGONAL]).max())
        if asymmetry > _SYMMETRY_RTOL * scale:
            raise ValueError(f'Nedelec tensor coefficient is not symmetric: |C_cd - C_dc| = {asymmetry:.3g} against '
                             f'max |C| = {scale:.3g} (the folded pair products need C = C^T, unconjugated)')
    folded = np.array(upper, dtype=np.result_type(upper.dtype, np.float64))
    folded[..., _OFF_DIAGONAL] = 0.5 * (upper[..., _OFF_DIAGONAL] + lower[..., _OFF_DIAGONAL])
    return folded


def _pair_pair_maps(maps) -> np.ndarray:
    """(..., 6 l, 6 k) Q of maps P (..., 3 c, 3 a) with T_k = sum_l C_l Q_lk, i.e. T_ab = sum_cd P_ca C_cd P_db folded
    (k = (a, b), the symmetric C folded l = (c, d), both _NEDELEC_PAIRS order): Q_lk = P_ca P_db + [c != d] P_da P_cb.
    Rows l < 3 are the diagonal pair maps P_ca P_cb."""
    c, d = _PAIR_FIRST[:, None], _PAIR_SECOND[:, None]
    a, b = _PAIR_FIRST[None, :], _PAIR_SECOND[None, :]
    return maps[..., c, a] * maps[..., d, b] + _OFF_DIAGONAL[:, None] * (maps[..., d, a] * maps[..., c, b])


def _mapped_blocks(coefficient, maps, kind, chunk, n_elements, points, weights, absolute, order, degree) -> np.ndarray:
    """(m, n, n) blocks of one chunk: T (m, [q,] 6) of the maps P (m, 3, 3) and the diagonal (pair maps) or full
    symmetric (pair-pair maps) coefficient, then one (m, [q] 6) @ ([q] 6, n n) product against the reference products
    (the point products for a callable; a complex T as two real GEMMs)."""
    if callable(coefficient):
        values = coefficient_at(coefficient, points, chunk, n_elements, weights.shape[1], full=True)
        values = values * weights[..., None]
        products = _nedelec_point_products(order, degree, kind)            # (q 6, n n)
    else:
        values = coefficient_at(coefficient, None, chunk, n_elements, 1, full=True) * absolute[:, None, None]
        products = _nedelec_pair_products(order, degree, kind)             # (6, n n)
    if values.shape[-1] == 6:   # full symmetric (m, q, 6 l)
        tensor = np.einsum('mql,mlk->mqk', values, _pair_pair_maps(maps))
    else:                       # diagonal (m, q, 3 c)
        pair_maps = maps[:, :, _PAIR_FIRST] * maps[:, :, _PAIR_SECOND]   # (m, 3 c, 6): P_ca P_cb
        tensor = np.einsum('mqc,mck->mqk', values, pair_maps)
    blocks = _real_products(tensor.reshape(len(maps), -1), products)
    n_local = math.isqrt(products.shape[1])
    return blocks.reshape(len(maps), n_local, n_local)


@functools.lru_cache(maxsize=None)
def _nedelec_point_products(order, degree, kind) -> np.ndarray:
    """Read-only (q 6, n n) reference products per point of tetrahedron_rule(degree), row 6 point + pair (_NEDELEC_PAIRS
    order): 'mass' W_i[a] W_j[b] (+ W_i[b] W_j[a] for a != b), 'curl' the same of curl W (no weights, no signs:
    ascending node orientation)."""
    rule = tetrahedron_rule(degree)
    vectors, curls = nedelec_basis_3d(order, rule.points)   # (q, n, 3) each
    basis = vectors if kind == 'mass' else curls
    products = np.einsum('qia,qjb->qabij', basis, basis)    # (q, 3, 3, n, n)
    folded = products[:, _PAIR_FIRST, _PAIR_SECOND]         # (q, 6, n, n)
    off_diagonal = _PAIR_FIRST != _PAIR_SECOND
    folded[:, off_diagonal] += products[:, _PAIR_SECOND[off_diagonal], _PAIR_FIRST[off_diagonal]]
    folded = np.ascontiguousarray(folded.reshape(len(rule.weights) * len(_NEDELEC_PAIRS), -1))
    folded.flags.writeable = False
    return folded


@functools.lru_cache(maxsize=None)
def _nedelec_pair_products(order, degree, kind) -> np.ndarray:
    """Read-only (6, n n) rule-weighted sums over the points of _nedelec_point_products (the affine form)."""
    point_products = _nedelec_point_products(order, degree, kind)
    weights = tetrahedron_rule(degree).weights
    summed = np.ascontiguousarray(np.einsum('q,qkx->kx', weights, point_products.reshape(len(weights), 6, -1)))
    summed.flags.writeable = False
    return summed


@functools.lru_cache(maxsize=None)
def _nedelec_cross_products(order, degree, summed) -> np.ndarray:
    """Read-only (q 3, n n) reference products per point of tetrahedron_rule(degree), row 3 point + c: component c of
    w_i x w_j (no weights; antisymmetric in i, j); summed: their rule-weighted sums (3, n n) (the affine form)."""
    rule = tetrahedron_rule(degree)
    vectors, _ = nedelec_basis_3d(order, rule.points)                      # (q, n, 3)
    products = np.moveaxis(np.cross(vectors[:, :, None, :], vectors[:, None, :, :]), 3, 1)   # (q, 3, n, n)
    if summed:
        products = np.einsum('q,qcij->cij', rule.weights, products)
    products = np.ascontiguousarray(products.reshape(-1, vectors.shape[1] ** 2))
    products.flags.writeable = False
    return products


def element_blocks_csr(n_dofs, element_dofs, block_arrays, free=None) -> tuple:
    """Canonical CSRs (explicit zeros kept) of square element blocks (m, n, n) over element_dofs (m, n), one per entry of
    block_arrays (None stays None; a list = parts in element order, summed without a concatenated copy), all from one
    COO -> CSR slot map; free (sorted dof indices): only their rows / columns, renumbered (free-free restriction)."""
    import scipy.sparse
    element_dofs = np.asarray(element_dofs)
    count, n_local = element_dofs.shape
    n_entries = count * n_local * n_local
    index_dtype = np.int32 if max(int(n_dofs), n_entries) < 2 ** 31 else np.int64
    element_dofs = element_dofs.astype(index_dtype, copy=False)
    n_rows = int(n_dofs)
    if free is not None:   # renumber the (m, n) element dofs, not the (m n n) COO entries: -1 outside free
        free = np.asarray(free)
        renumber = np.full(int(n_dofs), -1, dtype=index_dtype)
        renumber[free] = np.arange(free.size, dtype=index_dtype)
        element_dofs, n_rows = renumber[element_dofs], int(free.size)
    rows = np.repeat(element_dofs, n_local, axis=1).ravel()   # block entry (e, i, j): row dof i, column dof j
    columns = np.tile(element_dofs, (1, n_local)).ravel()
    take = None
    if free is not None:
        take = np.flatnonzero((rows >= 0) & (columns >= 0))
        rows, columns = rows[take], columns[take]
    shape = (n_rows, n_rows)
    slots, indptr, indices = _coo_slots(rows, columns, shape, index_dtype)
    del rows, columns
    matrices = []
    interleaved = None   # (2 s, 2 s + 1) of every slot: built at the first complex part, shared by every matrix
    for blocks in block_arrays:
        if blocks is None:
            matrices.append(None)
            continue
        parts = [np.asarray(part) for part in blocks] if isinstance(blocks, (list, tuple)) else [np.asarray(blocks)]
        if sum(part.size for part in parts) != n_entries:
            raise ValueError(f'element_blocks_csr: {sum(part.size for part in parts)} block values for {count} '
                             f'elements of {n_local} dofs')
        data, start = None, 0
        for part in parts:
            values, stop = part.reshape(-1), start + part.size
            low, high = start, stop
            if take is not None:   # take is ascending: this part's kept entries are one run of it
                low, high = np.searchsorted(take, (start, stop))
                values = values[take[low:high] - start]
            part_interleaved = None
            if np.iscomplexobj(values):
                if interleaved is None:
                    interleaved = _interleaved_slots(slots)
                part_interleaved = interleaved[2 * low:2 * high]
            summed = _slot_sums(slots[low:high], values, indices.size, part_interleaved)
            data = summed if data is None else data + summed
            start = stop
        matrix = scipy.sparse.csr_matrix((data, indices.copy(), indptr.copy()), shape=shape)
        matrix.has_canonical_format = True
        matrices.append(matrix)
    return tuple(matrices)


def _slot_sums(slots, values, n_slots, interleaved=None) -> np.ndarray:
    """(n_slots,) float64 / complex128 sums of values per slot: one bincount; complex values as their float64 view over
    the interleaved slots (2 s, 2 s + 1; given, else built here), bit-identical to one bincount per part."""
    if not np.iscomplexobj(values):
        return np.bincount(slots, weights=np.ascontiguousarray(values, dtype=np.float64), minlength=n_slots)
    if interleaved is None:
        interleaved = _interleaved_slots(slots)
    parts = np.ascontiguousarray(values, dtype=np.complex128).reshape(-1).view(np.float64)   # re, im per entry
    return np.bincount(interleaved, weights=parts, minlength=2 * n_slots).view(np.complex128)


def _interleaved_slots(slots) -> np.ndarray:
    """Int64 (2 k,) slots 2 s, 2 s + 1 of the real / imaginary part of each entry (16 B per entry, a build temporary)."""
    pairs = np.empty((len(slots), 2), dtype=np.int64)
    np.multiply(slots, 2, out=pairs[:, 0])
    np.add(pairs[:, 0], 1, out=pairs[:, 1])
    return pairs.reshape(-1)


def _coo_slots(rows, columns, shape, index_dtype) -> tuple:
    """(slots (k,) int64 = data position of every COO entry, indptr, indices) of the canonical CSR pattern of COO (rows,
    columns): one COO -> CSR of the entry numbers keeping duplicates, a per-row sort, duplicates sharing a slot."""
    import scipy.sparse
    if not rows.size:
        return np.zeros(0, dtype=np.int64), np.zeros(shape[0] + 1, dtype=index_dtype), np.zeros(0, dtype=index_dtype)
    entries = scipy.sparse.coo_matrix((np.arange(rows.size, dtype=np.float64), (rows, columns)), shape=shape)
    entries.has_canonical_format = True   # tocsr then skips sum_duplicates: every entry number stays its own value
    grouped = entries.tocsr()
    grouped.sort_indices()
    order = grouped.data.astype(np.int64)   # COO entry at each grouped position
    sorted_columns, starts = grouped.indices, grouped.indptr
    opens = np.empty(order.size, dtype=bool)   # the position opens a new slot
    opens[0] = True
    np.not_equal(sorted_columns[1:], sorted_columns[:-1], out=opens[1:])
    row_starts = starts[:-1][starts[:-1] < starts[1:]]
    opens[row_starts] = True
    position_slots = np.cumsum(opens, dtype=np.int64) - 1
    slots = np.empty(order.size, dtype=np.int64)
    slots[order] = position_slots
    indptr = np.concatenate([[0], position_slots + 1])[starts].astype(index_dtype)
    return slots, indptr, sorted_columns[opens].astype(index_dtype, copy=False)


# ---- Lagrange coefficients ----
def scalar_coefficient_at(coefficient, points, elements, n_elements, n_points) -> np.ndarray:
    """(m, q) values of a scalar coefficient (number, (n_elements,) or callable) on elements (m,) at q points (points
    (m, q, 3), only read by callables)."""
    if callable(coefficient):
        values = np.asarray(coefficient(points, elements))
    else:
        values = np.asarray(coefficient)
        if values.ndim == 1 and values.shape[0] == n_elements:
            values = values[elements][:, None]
        elif values.ndim != 0:
            raise ValueError(f'scalar coefficient of shape {values.shape}: expected a number, ({n_elements},) or a '
                             'callable')
    return np.broadcast_to(values, (len(elements), n_points))


def tensor_coefficient_at(coefficient, points, elements, n_elements, n_points) -> np.ndarray:
    """(m, q, 3, 3) values of a tensor coefficient (number, (n_elements,) isotropic, (n_elements, 3) diagonal,
    (n_elements, 3, 3) full or a callable giving (m, q[, 3[, 3]])) on elements (m,) at q points."""
    if callable(coefficient):
        values = np.asarray(coefficient(points, elements))
        lead = 2
    else:
        values = np.asarray(coefficient)
        lead = 0
        if values.ndim >= 1:
            if values.shape[0] != n_elements or values.shape[1:] not in ((), (3,), (3, 3)):
                raise ValueError(f'tensor coefficient of shape {values.shape}: expected a number, ({n_elements},), '
                                 f'({n_elements}, 3), ({n_elements}, 3, 3) or a callable')
            values = values[elements][:, None]
            lead = 2
    trailing = values.shape[lead:]
    if trailing == ():
        values = values[..., None, None] * np.eye(3)
    elif trailing == (3,):
        values = values[..., :, None] * np.eye(3)
    elif trailing != (3, 3):
        raise ValueError(f'tensor coefficient values of shape {values.shape}: expected (m, q[, 3[, 3]])')
    return np.broadcast_to(values, (len(elements), n_points, 3, 3))


def _require_lagrange(dofs, what, orders=(1, 2)) -> None:
    if dofs.family != 'lagrange' or dofs.order not in orders:
        raise ValueError(f"{what} needs a Lagrange dof map of order {' / '.join(map(str, orders))}")


def _rule_degree(default, degree) -> int:
    return min(max(int(default if degree is None else degree), 1), TETRAHEDRON_MAX_DEGREE)


@functools.lru_cache(maxsize=None)
def _reference_products(order, degree, kind) -> np.ndarray:
    """Read-only reference integrals at tetrahedron_rule(degree): 'mass' (n n,) sum_q w phi_i phi_j; 'stiffness' (9,
    n n) sum_q w dphi_i/dxi_a dphi_j/dxi_b in row 3 a + b."""
    rule = tetrahedron_rule(degree)
    values, gradients = lagrange_basis_3d(order, rule.points)   # (q, n), (q, n, 3)
    if kind == 'mass':
        products = np.einsum('q,qi,qj->ij', rule.weights, values, values).ravel()
    else:
        products = np.einsum('q,qia,qjb->abij', rule.weights, gradients, gradients).reshape(9, -1)
    products.flags.writeable = False
    return products


def _assemble_lagrange(dofs, elements, parts, kept=None):
    """CSR (n_dofs, n_dofs) of element blocks over the listed elements: parts = [(selected: bool over the element list
    or None = all, block(chunk) -> (m, n, n))]; summed on the scalar pattern of `kept` (a FixedPatternCsr built from
    exactly these elements' dofs, e.g. K's block pattern: no slot check), else on the kept slot map of the element set
    (assembly.blocks_csr), else by COO -> CSR. Either way canonical, explicit zeros kept (the pattern never depends on
    the values)."""
    import scipy.sparse
    elements = _element_list(dofs.mesh, elements)
    shape = (dofs.n_dofs, dofs.n_dofs)
    if not len(elements):
        return scipy.sparse.csr_matrix(shape)
    order, blocks = [], []
    for selected, block in parts:
        positions = np.arange(len(elements)) if selected is None else np.flatnonzero(selected)
        for start in range(0, len(positions), CHUNK_ELEMENTS):
            chunk = positions[start:start + CHUNK_ELEMENTS]
            order.append(chunk)
            blocks.append(block(elements[chunk]))
    blocks = np.concatenate(blocks)
    if len(parts) > 1:   # back to element-list order
        ordered = np.empty_like(blocks)
        ordered[np.concatenate(order)] = blocks
        blocks = ordered
    if kept is not None:
        return kept.scalar_csr(dofs.element_dofs[elements], blocks, check=False)
    return blocks_csr(dofs, elements, blocks)


def _volume_weights(geometry, rule) -> np.ndarray:
    """(m, q) quadrature weights x |det J| (of the element, or per point on curved ones)."""
    if geometry.determinant.ndim == 2:
        return np.abs(geometry.determinant) * rule.weights[None, :]
    return np.abs(geometry.determinant)[:, None] * rule.weights[None, :]


def _coefficient_parts(dofs, coefficient, elements, affine, quadrature) -> list:
    """_assemble_lagrange parts of a coefficient: a SplitCoefficient's constant elements by affine(constant), its
    varying ones by quadrature(function); a callable by quadrature; any other form by affine. Curved elements of an
    isoparametric map: quadrature(any form, curved=True)."""
    parts = _straight_parts(coefficient, elements, affine, quadrature)
    if not dofs.isoparametric:
        return parts
    curved = dofs.mesh.curved_elements()[elements]
    if isinstance(coefficient, SplitCoefficient):
        varying = parts[1][0]
        bent = [(curved & ~varying, quadrature(coefficient.constant, curved=True)),
                (curved & varying, quadrature(coefficient.function, curved=True))]
    else:
        bent = [(curved, quadrature(coefficient, curved=True))]
    return [(~curved if selected is None else selected & ~curved, block) for selected, block in parts] + bent


def _straight_parts(coefficient, elements, affine, quadrature) -> list:
    """_coefficient_parts of straight elements."""
    if isinstance(coefficient, SplitCoefficient):
        if callable(coefficient.constant):
            raise ValueError('SplitCoefficient.constant must be a number or per-element values, not a callable')
        if coefficient.degree is not None:
            raise ValueError('SplitCoefficient.degree is 2D only: the 3D Lagrange assemblers take one rule degree per '
                             'call (pass degree=)')
        varying = np.asarray(coefficient.varying, dtype=bool)[elements]
        return [(~varying, affine(coefficient.constant)), (varying, quadrature(coefficient.function))]
    if callable(coefficient):
        return [(None, quadrature(coefficient))]
    return [(None, affine(coefficient))]


def _map_geometry(mesh, chunk, rule, curved):
    """tetrahedron_geometry of a chunk, or with curved its curved3d.CurvedGeometry at the rule points."""
    if curved:
        from .curved3d import curved_geometry
        return curved_geometry(mesh, chunk, rule.points)
    return tetrahedron_geometry(mesh, chunk)


# ---- Lagrange volume terms ----
def assemble_lagrange_stiffness_3d(dofs, coefficient=1.0, elements=None, degree=None):
    """CSR (n_dofs, n_dofs) of int grad phi_i . C grad phi_j dV over `elements`, C scalar / diagonal / full 3 x 3, a
    callable or a SplitCoefficient (module header forms); rule degree default 2 (order - 1) (+2 for a callable that
    varies). Element-constant C: affine reference matrices (|det J| J^-1 C J^-T against 9 reference products)."""
    _require_lagrange(dofs, 'assemble_lagrange_stiffness_3d')
    mesh, n_local = dofs.mesh, dofs.n_local
    elements = _element_list(mesh, elements)
    rule_degree = _rule_degree(2 * dofs.order - 2, degree)

    def affine(constant):
        products = _reference_products(dofs.order, rule_degree, 'stiffness')

        def block(chunk):
            geometry = tetrahedron_geometry(mesh, chunk)
            tensor = tensor_coefficient_at(constant, None, chunk, mesh.n_elements, 1)[:, 0]   # (m, 3, 3)
            mapped = np.einsum('mab,mbc,mdc->mad', geometry.inverse, tensor, geometry.inverse)
            mapped = mapped * np.abs(geometry.determinant)[:, None, None]
            return (mapped.reshape(len(chunk), 9) @ products).reshape(len(chunk), n_local, n_local)
        return block

    def quadrature(function, curved=False):
        rule = tetrahedron_rule(curved_rule_degree(rule_degree) if curved else rule_degree)
        _, reference_gradients = lagrange_basis_3d(dofs.order, rule.points)

        def block(chunk):
            geometry = _map_geometry(mesh, chunk, rule, curved)
            gradients = piola_vectors_3d(reference_gradients, geometry)   # (m, q, n, 3)
            points = geometry.points(rule.points) if callable(function) else None
            tensor = tensor_coefficient_at(function, points, chunk, mesh.n_elements, len(rule.weights))
            return _tensor_blocks(gradients, gradients, tensor, _volume_weights(geometry, rule))
        return block
    return _assemble_lagrange(dofs, elements, _coefficient_parts(dofs, coefficient, elements, affine, quadrature))


def assemble_lagrange_mass_3d(dofs, coefficient=1.0, elements=None, degree=None, kept=None):
    """CSR (n_dofs, n_dofs) of int c phi_i phi_j dV over `elements` (P0 / P1 / P2; c scalar, a callable or a
    SplitCoefficient); rule degree default 2 x order. Element-constant c: c |det J| x the reference mass. kept: a
    FixedPatternCsr of exactly these elements' dofs whose scalar pattern takes the sum (_assemble_lagrange)."""
    _require_lagrange(dofs, 'assemble_lagrange_mass_3d', (0, 1, 2))
    mesh, n_local = dofs.mesh, dofs.n_local
    elements = _element_list(mesh, elements)
    rule_degree = _rule_degree(2 * dofs.order, degree)

    def affine(constant):
        products = _reference_products(dofs.order, rule_degree, 'mass')

        def block(chunk):
            geometry = tetrahedron_geometry(mesh, chunk)
            scale = scalar_coefficient_at(constant, None, chunk, mesh.n_elements, 1)[:, 0]
            scale = scale * np.abs(geometry.determinant)
            return (scale[:, None] * products[None, :]).reshape(len(chunk), n_local, n_local)
        return block

    def quadrature(function, curved=False):
        rule = tetrahedron_rule(curved_rule_degree(rule_degree) if curved else rule_degree)
        values, _ = lagrange_basis_3d(dofs.order, rule.points)   # (q, n)
        products = (values[:, :, None] * values[:, None, :]).reshape(len(values), -1)   # (q, n n)

        def block(chunk):
            geometry = _map_geometry(mesh, chunk, rule, curved)
            points = geometry.points(rule.points) if callable(function) else None
            scale = scalar_coefficient_at(function, points, chunk, mesh.n_elements, len(rule.weights))
            return ((scale * _volume_weights(geometry, rule)) @ products).reshape(len(chunk), n_local, n_local)
        return block
    return _assemble_lagrange(dofs, elements, _coefficient_parts(dofs, coefficient, elements, affine, quadrature),
                              kept)


def assemble_lagrange_load_3d(dofs, source=1.0, elements=None, degree=None) -> np.ndarray:
    """(n_dofs,) int f phi_i dV over `elements` (P0 / P1 / P2; f scalar per element or at points); rule degree default
    order + 2."""
    _require_lagrange(dofs, 'assemble_lagrange_load_3d', (0, 1, 2))
    mesh = dofs.mesh
    elements = _element_list(mesh, elements)
    result = np.zeros(dofs.n_dofs)
    for chunk, geometry, rule in rule_chunks_3d(dofs, elements, _rule_degree(dofs.order + 2, degree)):
        values, _ = lagrange_basis_3d(dofs.order, rule.points)
        points = geometry.points(rule.points) if callable(source) else None
        scale = scalar_coefficient_at(source, points, chunk, mesh.n_elements, len(rule.weights))
        local = (scale * _volume_weights(geometry, rule)) @ values
        if local.dtype != result.dtype:
            result = result.astype(np.result_type(result, local))
        scatter_add(result, dofs.element_dofs[chunk], local)
    return result


def assemble_point_load_3d(dofs, elements, reference, values) -> np.ndarray:
    """(n_dofs,) sum_p values_p phi_i(x_p) of point sources at located points (elements (p,) >= 0, reference (p, 3)
    from PointLocator3D.locate): the exact load of a point source."""
    _require_lagrange(dofs, 'assemble_point_load_3d', (0, 1, 2))
    elements = np.asarray(elements, dtype=np.int64)
    if (elements < 0).any():
        raise ValueError('assemble_point_load_3d: a point lies outside the mesh (element -1)')
    reference = np.asarray(reference, dtype=np.float64).reshape(-1, 3)
    if dofs.isoparametric:
        from .curved3d import p2_located
        reference = p2_located(dofs.mesh, elements, reference)
    basis, _ = lagrange_basis_3d(dofs.order, reference)   # (p, n)
    weights = np.broadcast_to(np.asarray(values), elements.shape)
    result = np.zeros(dofs.n_dofs, dtype=np.result_type(weights.dtype, np.float64))
    scatter_add(result, dofs.element_dofs[elements], basis * weights[:, None])
    return result


def assemble_lagrange_gradient_load_3d(dofs, vector, elements=None, degree=None) -> np.ndarray:
    """(n_dofs,) int grad phi_i . g dV over `elements` (the weak divergence of a vector field: drives of a reduced
    potential); g (n_elements, 3) per element, (m, q, 3) at the tetrahedron_rule(degree) points of the listed elements
    (rule_values_3d order; ValueError on an isoparametric map, whose curved elements take another rule) or a callable
    f(points (m, q, 3), elements) -> (m, q, 3); rule degree default the order."""
    _require_lagrange(dofs, 'assemble_lagrange_gradient_load_3d')
    mesh = dofs.mesh
    elements = _element_list(mesh, elements)
    rule_degree = _rule_degree(dofs.order, degree)
    n_points = len(tetrahedron_rule(rule_degree).weights)
    given = None if callable(vector) else np.asarray(vector)
    if given is not None and given.shape not in ((mesh.n_elements, 3), (len(elements), n_points, 3)):
        raise ValueError(f'gradient load vector of shape {given.shape}: expected ({mesh.n_elements}, 3), '
                         f'({len(elements)}, {n_points}, 3) or a callable')
    if given is not None and given.ndim == 3 and dofs.isoparametric:
        raise ValueError('assemble_lagrange_gradient_load_3d: values at the rule points of an isoparametric map with '
                         'curved elements (their rule differs); pass a callable or per-element values')
    result = np.zeros(dofs.n_dofs)
    chunk_offset = 0   # position of the chunk in `elements` (rows of a per-point given)
    for chunk, geometry, rule in rule_chunks_3d(dofs, elements, rule_degree):
        n_points = len(rule.weights)
        _, reference_gradients = lagrange_basis_3d(dofs.order, rule.points)
        if given is None:
            values = np.asarray(vector(geometry.points(rule.points), chunk))
        elif given.ndim == 2:
            values = np.broadcast_to(given[chunk][:, None, :], (len(chunk), n_points, 3))
        else:
            values = given[chunk_offset:chunk_offset + len(chunk)]
        chunk_offset += len(chunk)
        gradients = piola_vectors_3d(reference_gradients, geometry)   # (m, q, n, 3)
        local = np.einsum('mqni,mqi,mq->mn', gradients, values, _volume_weights(geometry, rule))
        if local.dtype != result.dtype:
            result = result.astype(np.result_type(result, local))
        scatter_add(result, dofs.element_dofs[chunk], local)
    return result


def nedelec_curl_tangent_blocks_3d(dofs, tensor, elements, degree=None) -> np.ndarray:
    """(m, n, n) float64 blocks int curl W_i . D curl W_j over straight `elements` (int (m,), affine maps only) for a
    full symmetric physical tensor per rule point: tensor (m, q, 6) in _NEDELEC_PAIRS order (xx, yy, zz, xy, xz, yz) at
    the tetrahedron_rule(degree) points (default 2 x the Nedelec degree, as nedelec_blocks_3d and rule_values_3d), e.g.
    a Newton tangent nu I + (nu_d - nu) e e^T. Per point T = P^T D P |det J| w (P = J / det J), folded like
    _mapped_blocks against _nedelec_point_products; a diagonal tensor gives nedelec_blocks_3d's curl blocks."""
    if dofs.family != 'nedelec':
        raise ValueError('nedelec_curl_tangent_blocks_3d needs a Nedelec dof map')
    mesh = dofs.mesh
    elements = np.asarray(elements, dtype=np.int64).reshape(-1)
    if mesh.edge_midpoints is not None and mesh.curved_elements()[elements].any():
        raise ValueError('nedelec_curl_tangent_blocks_3d: curved elements are not supported (affine maps only)')
    rule_degree = 2 * dofs.order if degree is None else int(degree)
    rule = tetrahedron_rule(rule_degree)
    n_points = len(rule.weights)
    tensor = np.asarray(tensor, dtype=np.float64)
    if tensor.shape != (len(elements), n_points, 6):
        raise ValueError(f'nedelec_curl_tangent_blocks_3d: tensor must be ({len(elements)}, {n_points}, 6), got '
                         f'{tensor.shape}')
    products = _nedelec_point_products(dofs.order, rule_degree, 'curl')   # (q 6, n n)
    n_local = dofs.n_local
    blocks = np.empty((len(elements), n_local, n_local))
    start = 0
    for chunk, geometry in element_chunks_3d(mesh, elements):
        count = len(chunk)
        maps = geometry.jacobian / geometry.determinant[:, None, None]       # (m, 3 c, 3 a)
        part = tensor[start:start + count]
        full = np.empty((count, n_points, 3, 3))                            # D_cd per point
        full[..., _PAIR_FIRST, _PAIR_SECOND] = part
        full[..., _PAIR_SECOND, _PAIR_FIRST] = part
        mapped = np.einsum('mca,mqcd,mdb->mqab', maps, full, maps)           # T_ab = P_ca D_cd P_db
        folded = mapped[..., _PAIR_FIRST, _PAIR_SECOND] * (np.abs(geometry.determinant)[:, None, None]
                                                           * rule.weights[None, :, None])
        blocks[start:start + count] = (folded.reshape(count, -1) @ products).reshape(count, n_local, n_local)
        start += count
    return blocks


def rule_values_3d(dofs, coefficients, elements=None, degree=2) -> tuple:
    """(values, derivatives, weights) of a field at the tetrahedron_rule(degree) points of `elements` (sorted, as the
    assemblers list them; callers chunk large meshes): Lagrange values (m, q) and gradients (m, q, 3), Nedelec vectors
    and curls (m, q, 3); weights (m, q) = rule weight x |det J|. An isoparametric map: per-point maps in its curved
    elements, on the same rule (no extra degree)."""
    mesh = dofs.mesh
    elements = _element_list(mesh, elements)
    rule = tetrahedron_rule(_rule_degree(degree, None))
    geometry = tetrahedron_geometry(mesh, elements)
    values, derivatives = _mapped_values(dofs, coefficients, elements, geometry, rule.points)
    weights = _volume_weights(geometry, rule)
    if dofs.isoparametric:
        rows = np.flatnonzero(mesh.curved_elements()[elements])
        if rows.size:
            weights[rows] = _volume_weights(_map_geometry(mesh, elements[rows], rule, True), rule)
    return values, derivatives, weights


def point_values_3d(dofs, coefficients, elements, points) -> tuple:
    """(values, derivatives) of a field at reference points (q, 3) shared by every element of `elements` (int64, kept
    in their order; callers chunk large meshes), the maps of rule_values_3d: Lagrange values (m, q) and
    gradients (m, q, 3), Nedelec vectors and curls (m, q, 3)."""
    elements = np.asarray(elements, dtype=np.int64)
    geometry = tetrahedron_geometry(dofs.mesh, elements)
    return _mapped_values(dofs, coefficients, elements, geometry, np.asarray(points, dtype=np.float64))


def _mapped_values(dofs, coefficients, elements, geometry, points) -> tuple:
    """rule_values_3d / point_values_3d: the reference sums mapped per point."""
    local = np.asarray(coefficients)[dofs.element_dofs[elements]]   # (m, n)
    if dofs.family == 'lagrange':
        basis, reference_gradients = lagrange_basis_3d(dofs.order, points)
        values = np.einsum('mn,qn->mq', local, basis)
        reference_rows = _reference_sum(reference_gradients, local)
        gradients = _rows_mapped(reference_rows, geometry.inverse)
        if dofs.isoparametric:
            rows = np.flatnonzero(dofs.mesh.curved_elements()[elements])
            if rows.size:
                from .curved3d import curved_geometry
                inverse = curved_geometry(dofs.mesh, elements[rows], points).inverse   # (r, q, 3, 3)
                gradients[rows] = np.einsum('rqa,rqac->rqc', reference_rows[rows], inverse)
        return values, gradients
    reference_vectors, reference_curls = nedelec_basis_3d(dofs.order, points)
    vectors = _rows_mapped(_reference_sum(reference_vectors, local), geometry.inverse)
    curls = _rows_mapped(_reference_sum(reference_curls, local), geometry.jacobian.swapaxes(1, 2))
    curls /= geometry.determinant[:, None, None]
    return vectors, curls


def _reference_sum(reference, local) -> np.ndarray:
    """(m, q, 3) sum_n local[m, n] reference[q, n, :]: the reference-frame field, mapped once per point afterwards
    (the Piola maps are linear, so the (m, q, n, 3) physical basis is never formed). einsum, not a BLAS GEMM: the
    product is thin (n <= 20 columns), and a threaded BLAS spins on it (10x slower on a loaded machine)."""
    count, n_local = local.shape
    flat = np.ascontiguousarray(reference.transpose(1, 0, 2)).reshape(n_local, -1)
    return np.einsum('mn,nk->mk', local, flat).reshape(count, reference.shape[0], 3)


def _rows_mapped(rows, matrices) -> np.ndarray:
    """(m, q, 3) rows (m, q, 3) @ matrices (m, 3, 3) per element, written out by component (no batched 3 x 3
    matmul)."""
    return (rows[..., 0, None] * matrices[:, None, 0, :] + rows[..., 1, None] * matrices[:, None, 1, :]
            + rows[..., 2, None] * matrices[:, None, 2, :])


# ---- Lagrange face terms (Robin / Neumann on outer or interface faces) ----
def _face_basis(order, bary) -> np.ndarray:
    """(q, 3 | 6) face-local P1 / P2 values at face barycentric points (q, 3) (DofMap3D.face_local_dofs order)."""
    if order == 1:
        return np.array(bary)
    first, second, third = bary.T
    return np.column_stack([first * (2.0 * first - 1.0), second * (2.0 * second - 1.0), third * (2.0 * third - 1.0),
                            4.0 * first * second, 4.0 * first * third, 4.0 * second * third])


def _face_entities(dofs, faces) -> tuple:
    """(face-local dofs (k, n), areas (k,)) of mesh faces, kept per face set in `dofs.face_quadrature` (read-only; on a
    map with interface copies the trace of the split set's element, DofMap3D.face_local_dofs): the
    per-solve Neumann / Robin face loads of a fixed face set skip the edge lookup."""
    key = hashlib.blake2b(faces.tobytes(), digest_size=16).digest()
    cache = dofs.face_quadrature
    found = cache.get(key)
    if found is None:
        if len(cache) >= FACE_QUADRATURE_ENTRIES:
            cache.clear()
        found = (dofs.face_local_dofs(faces), face_areas_3d(dofs.mesh, faces))
        for array in found:
            array.flags.writeable = False
        cache[key] = found
    return found


def curved_faces(dofs, faces) -> bool:
    """True when a face of the set has a bent edge that an isoparametric map follows (its integrals then run over the
    P2 faces of fem.curved3d.p2_face_geometry)."""
    return dofs.isoparametric and bool(dofs.mesh.curved_edges()[_face_edges(dofs.mesh, faces)].any())


def curved_face_geometry(dofs, faces, bary) -> tuple:
    """(points (k, q, 3), dA per unit rule weight (k, q), unit normals (k, q, 3) along (b - a) x (c - a) of the
    ascending face nodes) of mesh faces on the P2 map at face barycentrics (q, 3)."""
    from .curved3d import p2_face_geometry
    points, length, normals = p2_face_geometry(dofs.mesh, dofs.mesh.faces[faces], _face_edges(dofs.mesh, faces), bary)
    return points, 0.5 * length, normals


def _face_terms(dofs, faces, coefficient, degree):
    """(face-local dofs (k, n), basis (q, n), weights (k, q) = rule weight x area x coefficient) of mesh faces; with
    curved_faces the area element per point (the caller's degree + CURVED_EXTRA_DEGREE: it is no polynomial)."""
    _require_lagrange(dofs, 'face assembly')
    mesh = dofs.mesh
    faces = np.ascontiguousarray(faces, dtype=np.int64).reshape(-1)
    curved = curved_faces(dofs, faces)
    bary, rule_weights = triangle_face_rule(degree + CURVED_EXTRA_DEGREE if curved else degree)
    local, area = _face_entities(dofs, faces)
    points = None
    if curved:
        points, area_elements, _ = curved_face_geometry(dofs, faces, bary)
    if callable(coefficient):
        if points is None:
            points = np.einsum('qi,kic->kqc', bary, mesh.points[mesh.faces[faces]])
        scale = np.asarray(coefficient(points, faces))
    else:
        scale = np.asarray(coefficient)
        if scale.ndim == 1 and scale.shape[0] == mesh.n_faces:
            scale = scale[faces][:, None]
        elif scale.ndim != 0:
            raise ValueError(f'face coefficient of shape {scale.shape}: expected a number, ({mesh.n_faces},) or a '
                             'callable')
    area_weights = (area_elements if curved else area[:, None]) * rule_weights[None, :]
    weights = np.broadcast_to(scale, (len(faces), len(rule_weights))) * area_weights
    return local, _face_basis(dofs.order, bary), weights


def assemble_face_mass_3d(dofs, faces, coefficient=1.0, degree=None):
    """CSR (n_dofs, n_dofs) of int_faces h phi_i phi_j dA (Robin / convection h; face coefficient forms of the module
    header); rule degree default 2 x order."""
    local, basis, weights = _face_terms(dofs, faces, coefficient, 2 * dofs.order if degree is None else degree)
    rows, columns, blocks = [], [], []
    append_blocks(rows, columns, blocks, local, np.einsum('qi,qj,kq->kij', basis, basis, weights))
    return _to_csr(rows, columns, blocks, (dofs.n_dofs, dofs.n_dofs))


def assemble_face_load_3d(dofs, faces, source=1.0, degree=None) -> np.ndarray:
    """(n_dofs,) int_faces g phi_i dA (inward flux, Robin h T_ext; source as assemble_face_mass_3d's coefficient); rule
    degree default order + 2."""
    local, basis, weights = _face_terms(dofs, faces, source, dofs.order + 2 if degree is None else degree)
    values = np.einsum('qi,kq->ki', basis, weights)
    result = np.zeros(dofs.n_dofs, dtype=values.dtype)
    scatter_add(result, local, values)
    return result


def assemble_face_normal_load_3d(dofs, faces, outward, source=1.0, degree=None) -> np.ndarray:
    """(n_dofs, 3) int_faces g n phi_i dA with the unit normal n of each point, on the P2 faces of an isoparametric
    map's curved faces; outward (k,) bool: n along (b - a) x (c - a) of the ascending face nodes (False: against it);
    source as assemble_face_mass_3d's coefficient. n dA = (x_xi x x_eta) d xi d eta is a polynomial, so with P2 a
    uniform g is exact at the rule of the curved face loads (degree 4 of 6)."""
    faces = np.ascontiguousarray(faces, dtype=np.int64).reshape(-1)
    mesh = dofs.mesh
    degree = dofs.order + 2 if degree is None else degree
    local, basis, weights = _face_terms(dofs, faces, source, degree)
    if curved_faces(dofs, faces):
        bary, _ = triangle_face_rule(degree + CURVED_EXTRA_DEGREE)
        normals = curved_face_geometry(dofs, faces, bary)[2]
    else:
        corners = mesh.points[mesh.faces[faces]]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        normals = (normals / np.linalg.norm(normals, axis=1)[:, None])[:, None, :]
    signed = np.where(np.asarray(outward, dtype=bool), 1.0, -1.0)[:, None, None] * normals * weights[..., None]
    values = np.einsum('qi,kqc->kic', basis, signed)
    result = np.zeros((dofs.n_dofs, 3), dtype=values.dtype)
    for component in range(3):
        column = np.zeros(dofs.n_dofs, dtype=values.dtype)
        scatter_add(column, local, values[..., component])
        result[:, component] = column
    return result


def _face_basis_derivatives(order, bary) -> np.ndarray:
    """(q, n, 2) derivatives of the face-local P1 / P2 basis (_face_basis order) along the face parameters (s, t) =
    (b1, b2) at face barycentric points (q, 3) (b0 = 1 - s - t: d/ds = d/db1 - d/db0, d/dt = d/db2 - d/db0)."""
    count = len(bary)
    if order == 1:
        by_bary = np.broadcast_to(np.eye(3), (count, 3, 3))   # d phi_i / d b_j
    else:
        first, second, third = np.asarray(bary).T
        by_bary = np.zeros((count, 6, 3))
        by_bary[:, 0, 0] = 4.0 * first - 1.0
        by_bary[:, 1, 1] = 4.0 * second - 1.0
        by_bary[:, 2, 2] = 4.0 * third - 1.0
        by_bary[:, 3, 0], by_bary[:, 3, 1] = 4.0 * second, 4.0 * first
        by_bary[:, 4, 0], by_bary[:, 4, 2] = 4.0 * third, 4.0 * first
        by_bary[:, 5, 1], by_bary[:, 5, 2] = 4.0 * third, 4.0 * second
    return np.stack([by_bary[..., 1] - by_bary[..., 0], by_bary[..., 2] - by_bary[..., 0]], axis=-1)


def face_stiffness_blocks_3d(dofs, faces, coefficient=1.0, degree=None) -> tuple:
    """(face-local dofs (k, n) of mesh faces (DofMap3D.face_local_dofs, default side), blocks (k, n, n) of int_face
    h grad_t phi_i . grad_t phi_j dA in the face-local order) of mesh faces, grad_t the surface gradient of the trace on
    each (affine) face; face coefficient forms of the module header (complex allowed); rule degree default 2 (order -
    1) (exact for a face-constant h). The metric per face: with e1, e2 the edges from the first face node, grad_t u .
    grad_t v = [u_s, u_t] G^-1 [v_s, v_t]^T, G = [[e1.e1, e1.e2], [e1.e2, e2.e2]]. ValueError for a degenerate
    face."""
    mesh = dofs.mesh
    faces = np.ascontiguousarray(faces, dtype=np.int64).reshape(-1)
    if curved_faces(dofs, faces):
        raise ValueError('face surface-gradient stiffness: curved faces are not supported (one metric per flat face)')
    rule_degree = max(2 * (dofs.order - 1), 1) if degree is None else degree
    local, _, weights = _face_terms(dofs, faces, coefficient, rule_degree)   # weights: rule x area x h (k, q)
    bary, _ = triangle_face_rule(rule_degree)
    derivatives = _face_basis_derivatives(dofs.order, bary)                 # (q, n, 2)
    corners = mesh.points[mesh.faces[faces]]                                # (k, 3, 3)
    first, second = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    g11 = np.einsum('kc,kc->k', first, first)
    g12 = np.einsum('kc,kc->k', first, second)
    g22 = np.einsum('kc,kc->k', second, second)
    determinant = g11 * g22 - g12 * g12
    if not (determinant > 0.0).all():
        raise ValueError(f'face surface-gradient stiffness: {int(np.sum(~(determinant > 0.0)))} degenerate faces')
    inverse = np.stack([np.stack([g22, -g12], axis=-1), np.stack([-g12, g11], axis=-1)], axis=-2)
    inverse = inverse / determinant[:, None, None]                         # (k, 2, 2)
    return local, np.einsum('kq,qia,kab,qjb->kij', weights, derivatives, inverse, derivatives)


def assemble_face_stiffness_3d(dofs, faces, coefficient=1.0, degree=None):
    """CSR (n_dofs, n_dofs) of int_faces h grad_t phi_i . grad_t phi_j dA (a wall's tangential Laplacian: the
    thermoviscous boundary layer): face_stiffness_blocks_3d scattered on the faces' face-local dofs."""
    local, blocks = face_stiffness_blocks_3d(dofs, faces, coefficient, degree)
    rows, columns, stored = [], [], []
    append_blocks(rows, columns, stored, local, blocks)
    return _to_csr(rows, columns, stored, (dofs.n_dofs, dofs.n_dofs))


def face_areas_3d(mesh, faces) -> np.ndarray:
    """(k,) areas [m^2] of mesh faces."""
    corners = mesh.points[mesh.faces[np.asarray(faces, dtype=np.int64)]]
    return 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)


# ---- integrals ----
def element_basis_integrals_3d(dofs, elements, degree=None) -> tuple:
    """(measure (m,), int phi_n (m, n), int grad phi_n (m, n, 3)) of a Lagrange map on mesh elements (int (m,)) at the
    rule of `degree` (default 2 x order). Affine: |det J| x the reference rule sums (J^-1 is constant per element), so no
    per-point geometry: cheap enough per call that nothing is cached. Curved elements of an isoparametric map: point by
    point (rule_chunks_3d)."""
    _require_lagrange(dofs, 'element_basis_integrals_3d', (0, 1, 2))
    rule_degree = _rule_degree(2 * dofs.order, degree)
    rule = tetrahedron_rule(rule_degree)
    basis, reference_gradients = lagrange_basis_3d(dofs.order, rule.points)
    volume = np.zeros(0)
    gradients = np.zeros((0, basis.shape[1], 3))
    if len(elements):
        geometry = tetrahedron_geometry(dofs.mesh, elements)
        volume = np.abs(geometry.determinant)
        gradient_sums = np.einsum('q,qnk->nk', rule.weights, reference_gradients)   # (n, 3)
        gradients = volume[:, None, None] * piola_vectors_3d(gradient_sums, geometry)
    measure, integrals = volume * rule.weights.sum(), volume[:, None] * (rule.weights @ basis)[None, :]
    if len(elements) and dofs.isoparametric:
        rows = np.flatnonzero(dofs.mesh.curved_elements()[elements])
        rule = tetrahedron_rule(curved_rule_degree(rule_degree))
        basis, reference_gradients = lagrange_basis_3d(dofs.order, rule.points)
        for start in range(0, rows.size, CHUNK_ELEMENTS):
            part = rows[start:start + CHUNK_ELEMENTS]
            geometry = _map_geometry(dofs.mesh, np.asarray(elements)[part], rule, True)
            weights = _volume_weights(geometry, rule)
            measure[part] = weights.sum(axis=1)
            integrals[part] = weights @ basis
            gradients[part] = np.einsum('mqni,mq->mni', piola_vectors_3d(reference_gradients, geometry), weights)
    return measure, integrals, gradients


def element_integrals_3d(dofs, coefficients, elements=None, tensor=None, degree=None) -> dict:
    """Per mesh element (0 off `elements`) of a Lagrange field (coefficients (n_dofs,)): 'measure' (volume), 'value'
    (int u), 'gradient' (n_elements, 3) (int grad u) and, with tensor (n_elements, 3, 3), 'dissipation' (int grad u . C
    grad u); rule degree default 2 x order."""
    _require_lagrange(dofs, 'element_integrals_3d', (0, 1, 2))
    mesh = dofs.mesh
    count = mesh.n_elements
    coefficients = np.asarray(coefficients)
    result = {'measure': np.zeros(count), 'value': np.zeros(count), 'gradient': np.zeros((count, 3))}
    elements = _element_list(mesh, elements)
    if tensor is None:   # linear in the field: affine per-element integrals (no per-point geometry)
        measure, value_integrals, gradient_integrals = element_basis_integrals_3d(dofs, elements, degree)
        local = coefficients[dofs.element_dofs[elements]]   # (m, n)
        result['measure'][elements] = measure
        result['value'][elements] = np.einsum('mn,mn->m', value_integrals, local)
        result['gradient'][elements] = np.einsum('mnc,mn->mc', gradient_integrals, local)
        return result
    result['dissipation'] = np.zeros(count)
    for chunk, geometry, rule in rule_chunks_3d(dofs, elements, _rule_degree(2 * dofs.order, degree)):
        basis, reference_gradients = lagrange_basis_3d(dofs.order, rule.points)
        weights = _volume_weights(geometry, rule)
        local = coefficients[dofs.element_dofs[chunk]]   # (m, n)
        point_gradients = np.einsum('mqni,mn->mqi', piola_vectors_3d(reference_gradients, geometry), local)
        result['measure'][chunk] = weights.sum(axis=1)
        result['value'][chunk] = np.einsum('qn,mn,mq->m', basis, local, weights)
        result['gradient'][chunk] = np.einsum('mqi,mq->mi', point_gradients, weights)
        result['dissipation'][chunk] = np.einsum('mqi,mij,mqj,mq->m', point_gradients, tensor[chunk],
                                                 point_gradients, weights)
    return result
