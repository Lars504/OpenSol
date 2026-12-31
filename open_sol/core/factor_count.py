"""Counted factor entries and flops of structured grids: nested dissection of a box of cells, box by box, the fill of a
sparse direct factor where there is no built mesh to count on. numpy only."""
import itertools
import math
from functools import lru_cache

import numpy as np

# boxes of at most this many cells (or < 3 cells along every axis) stay in index order (solvers.sparse_direct.
# grid_nested_dissection orders by the same rule)
ND_LEAF_CELLS = 64


def box_dissection_entries(shape, unknowns_per_cell=1.0, leaf_cells=ND_LEAF_CELLS, yee_faces=False,
                           periodic=(), ordered_leaves=False, leaf_unknowns=None) -> float:
    """Counted factor entries of one triangle (diagonal included, in unknowns) of a structured-grid operator of
    +-1 cell coupling eliminated in grid_nested_dissection order (A5: FactorFill for 3D tensor cuDSS
    factors in place of CUDSS_FILL_3D's growth law): a box's separator plane S (or a leaf box) holds a dense
    triangle plus a full coupling to the ancestor-separator cells on the box's faces, s (s + 1) / 2 + s b with
    s = |S| and b = those face cells, each cell unknowns_per_cell unknowns (e.g. live Yee unknowns / cells).
    yee_faces (3D Yee curl-curl, a solver ordering the unknowns itself: cuDSS): a plane's separator is its two
    tangential E components only (module note below), the normal one joins the hi half. periodic (one bool per axis):
    the axis closes on itself, so its first cut only opens the ring and a second one halves it. ordered_leaves: a leaf
    box is eliminated in index order (_leaf_entries: SuperLU stores no more), not dense (what MUMPS / PARDISO / cuDSS
    merge into one front). leaf_unknowns: unknowns per cell inside a dense leaf box, where a cell of a separator holds
    fewer (unknowns_per_cell: a finite element mesh, whose separators are mesh lines)."""
    # yee_faces: E_a of cell i (on its +a face) couples to the tangential components of planes i and i + 1 and to no
    # E_a along a, so the tangential components of plane m alone separate the grid and E_a of plane m belongs to the
    # hi half. A box of cells [start, stop) per axis therefore holds component c on [start_c - 1, stop_c) along c when
    # its lo c-face is a separator (every 3 N component-cell is eliminated once); a plane normal to a holds, per
    # tangential component c, (extent_c + lo_c) x extent_d sites (d the third axis). Sites carry unknowns_per_cell / 3.
    shape = tuple(int(count) for count in shape)
    periodic = tuple(bool(wraps) for wraps in periodic) or (False,) * len(shape)
    if yee_faces and len(shape) != 3:
        raise ValueError(f'box_dissection_entries: yee_faces needs a 3D grid shape, got {shape}')
    if len(periodic) != len(shape) or (yee_faces and (any(periodic) or ordered_leaves)):
        raise ValueError(f'box_dissection_entries: periodic {periodic} needs one flag per axis of {shape}; no '
                         'periodic axis or ordered_leaves with yee_faces')
    if leaf_unknowns is not None and (yee_faces or ordered_leaves):
        raise ValueError('box_dissection_entries: leaf_unknowns goes with dense leaves of a grid without yee_faces')
    per_cell = float(unknowns_per_cell) / 3.0 if yee_faces else float(unknowns_per_cell)
    leaf_per_cell = per_cell if leaf_unknowns is None else float(leaf_unknowns)
    box = tuple((count, False, False, wraps) for count, wraps in zip(shape, periodic))
    return _box_counts(box, per_cell, leaf_per_cell, int(leaf_cells), bool(yee_faces), bool(ordered_leaves))[0]


def grid_factor_entries(n_unknowns, dimensions=2, ordered_leaves=False, periodic=False) -> float:
    """box_dissection_entries of a scalar +-1 cell operator on a square / cube of n_unknowns cells, the shape of a
    given size that fills most: the factor where only the size is known (ordered_leaves: of SuperLU; periodic: one
    axis closes on itself)."""
    side = max(int(round(max(float(n_unknowns), 1.0) ** (1.0 / dimensions))), 2)
    growth = 4.0 / 3.0 if dimensions == 3 else 1.0   # of the rounding of the side
    return (box_dissection_entries((side,) * dimensions, ordered_leaves=ordered_leaves,
                                   periodic=(periodic,) + (False,) * (dimensions - 1))
            * (float(n_unknowns) / side ** dimensions) ** growth)


def grid_factor_flops(n_unknowns, dimensions) -> float:
    """Flops (real, LDL^T) of the factor of the host curves' operator, one unknown per cell of a square / cube, counted
    on box_dissection_entries' elimination order: a column of c entries updates c^2 / 2 entries, 2 flops each."""
    side = max(int(round(max(float(n_unknowns), 1.0) ** (1.0 / dimensions))), 2)
    counted = _box_counts(((side, False, False, False),) * dimensions, 1.0, 1.0, ND_LEAF_CELLS, False)[1]
    # the rounding of the side, by the growth of the flops: n^(3/2) in 2D, n^2 in 3D
    return counted * (float(n_unknowns) / side ** dimensions) ** (2.0 if dimensions == 3 else 1.5)


@lru_cache(maxsize=4096)
def _leaf_entries(box) -> int:
    """Pairs of cells (a diagonal one included) in the factor columns of a leaf box eliminated in index order, longest
    axis slowest: a column reaches no further than one layer on (+ its diagonal neighbours), a cell on a bordering
    separator fills its row from its first neighbour in the box on."""
    box = sorted(box, key=lambda axis: -axis[0])
    extents = [axis[0] for axis in box]
    size = math.prod(extents)
    strides = [math.prod(extents[position + 1:]) for position in range(len(extents))]
    reach = size - 1 if any(wraps for *_, wraps in box) else sum(strides)
    pairs = sum(min(reach, size - 1 - position) + 1 for position in range(size))
    for axis, (extent, lo, hi, _wraps) in enumerate(box):
        others = [position for position in range(len(box)) if position != axis]
        for present, layer in ((lo, 0), (hi, extent - 1)):
            if present:
                for site in itertools.product(*(range(extents[other]) for other in others)):
                    first = layer * strides[axis] + sum(max(index - 1, 0) * strides[other]
                                                        for index, other in zip(site, others))
                    pairs += size - first
    return pairs


@lru_cache(maxsize=65536)
def _box_counts(box, per_cell, leaf_per_cell, leaf_cells, yee_faces, ordered_leaves=False) -> tuple:
    """(factor entries, flops) of one box and everything inside it: per axis (cells, its lo / hi face is an ancestor
    separator, an uncut periodic axis); cached, since a level has only a few distinct boxes."""
    extents = [extent for extent, *_ in box]
    if yee_faces:
        component_extents = [extent + lo for extent, lo, _hi, _wraps in box]

        def plane_sites(normal):   # tangential component sites of a plane normal to this axis, across the box
            return sum(component_extents[component] * extents[3 - normal - component]
                       for component in range(3) if component != normal)
    else:
        def plane_sites(normal):
            return math.prod(extents[:normal] + extents[normal + 1:])
    # sites just outside the box's faces (ancestor separators; none on the grid boundary)
    boundary = sum(plane_sites(axis) * (lo + hi) for axis, (_extent, lo, hi, _wraps) in enumerate(box))
    # an uncut periodic axis needs two planes to halve it: it is cut only when twice as long as the others
    axis = int(np.argmax([extent / (2 if wraps else 1) for extent, _lo, _hi, wraps in box]))
    entries = flops = 0.0
    leaf = math.prod(extents) <= leaf_cells or extents[axis] < 3
    if leaf:
        eliminated = (sum(component_extents[component] * math.prod(extents) // extents[component]
                          for component in range(3)) if yee_faces else math.prod(extents))
    else:
        eliminated = plane_sites(axis)
        extent, lo, hi, wraps = box[axis]
        if wraps:   # the ring opened by one plane: both ends of what is left border it
            parts = ((extent - 1, True, True, False),)
        else:       # the middle plane
            middle = extent // 2
            parts = ((middle, lo, True, False), (extent - middle - 1, True, hi, False))
        for part in parts:
            if part[0] > 0:
                part_entries, part_flops = _box_counts(box[:axis] + (part,) + box[axis + 1:], per_cell,
                                                       leaf_per_cell, leaf_cells, yee_faces, ordered_leaves)
                entries, flops = entries + part_entries, flops + part_flops
    unknowns, coupled = (leaf_per_cell if leaf else per_cell) * eliminated, per_cell * boundary
    # the separator's columns hold c = coupled + 1 .. coupled + unknowns entries: the sums of c and of c^2
    if leaf and ordered_leaves:   # (its flops stay those of a dense one)
        entries += per_cell ** 2 * _leaf_entries(box)
    else:
        entries += 0.5 * unknowns * (unknowns + 1.0) + unknowns * coupled
    flops += unknowns ** 3 / 3.0 + unknowns ** 2 * coupled + unknowns * coupled ** 2
    return entries, flops
