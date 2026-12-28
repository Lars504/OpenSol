"""Losses too small to matter for the fields (loss tangents up to materials.LOSSLESS_TANGENT: transparent glasses and
crystals), added to the eigenvalues of a lossless problem by first-order perturbation. Host numpy."""
# A x = l B x with A = A0 + dA, B = B0 + dB, left vectors y of the lossless problem (y^T, or y^H of a Hermitian one):
#   l - l0 = y (dA - l0 dB) x / (y B0 x),
# the discrete share of every lossy material, with an error of the order of the tangent squared: 1e-12 relative, less
# than what a complex solve leaves in so small an imaginary part. The lossless problem is real or Hermitian, which
# halves the time or better.
import numpy as np

# eigenvalues nearer to each other than MIXING_GAP times the largest change by a loss are taken together
MIXING_GAP = 1e3
EVEN_LOSS = 1e-3   # share by which the members of such a group may differ and still count as equal


def first_order_shifts(values, gram, change):
    """(shifts (m,) complex, groups) of the eigenvalues `values` (m,) real: gram = y_i B0 x_j, change = y_i (dA - l_j
    dB) x_j, both (m, m), of m left and right vectors. Members of a close group mix by the loss: groups lists (indices (g,),
    mixing (g, g)), the new vectors being x[:, indices] @ mixing, in the order of the shifts; a group whose members lose
    evenly keeps the vectors it has and is not listed."""
    values, gram, change = np.asarray(values, dtype=np.float64), np.asarray(gram), np.asarray(change)
    shifts = np.array(np.diagonal(change) / np.diagonal(gram), dtype=np.complex128)
    order = np.argsort(values)
    reach = MIXING_GAP * float(np.max(np.abs(shifts), initial=0.0))
    groups = []
    for group in np.split(order, 1 + np.flatnonzero(np.diff(values[order]) > reach)):
        if group.size < 2:
            continue
        block = np.ix_(group, group)
        centre = float(np.mean(values[group]))
        pair = np.diag(values[group] - centre) + np.linalg.solve(gram[block], change[block])
        moved = np.diagonal(pair)
        if np.abs(pair - np.mean(moved) * np.eye(group.size)).max() > EVEN_LOSS * np.abs(shifts[group]).max():
            moved, mixing = np.linalg.eig(pair)
            groups.append((group, mixing))
        shifts[group] = moved + (centre - values[group])
    return shifts, groups
