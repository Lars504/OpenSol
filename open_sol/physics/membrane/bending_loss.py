"""Loss of a film's material (bending_loss_factor eta_b), which acts through bending only: the closed-form loss terms of a
film without plate elements on triangles and lines, and the check that a plate's mesh resolves the clamped edge layers.
Host numpy, scipy inside functions."""
# A tensioned film stores nearly all its energy in the tension, which loses none, so Q is far above 1 / eta_b
# (dissipation dilution). The loss of a cycle is eta_b x the bending energy int D (w'')^2 (1D notation), in two places:
#  * inside, where w'' is that of the mode: the volume form eta_b int M(w) : H(v) dA of bending_fem, taken element by
#    element on the P2 film (its curvature converges with O(h); no edge terms: they would only couple neighbours);
#  * the edge layer. Next to a clamp the film (slope s = dw/dn of the tension-only solution) bends from slope 0 to s:
#    D w'''' = T_nn w'' gives w' = s (1 - exp(-x / l)), l = sqrt(D / T_nn), and
#        eta_b int D (w'')^2 dx = eta_b D s^2 / (2 l) = (eta_b / 2) sqrt(D T_nn) s^2 per length of edge.
#    At a kink (slopes s_1, s_2 along one direction, no clamp: a support line across the film, a line force, a border where
#    the tension jumps) each side bends to a common slope theta. With a_i = sqrt(D_i T_i) the moments a_i (theta - s_i)
#    balance at theta = (a_1 s_1 + a_2 s_2) / (a_1 + a_2), so the loss is sum_i (eta_i / 2) a_i (theta - s_i)^2 =
#    (s_1 - s_2)^2 a_1 a_2 (eta_1 a_2 + eta_2 a_1) / (2 (a_1 + a_2)^2). The product of the layer's curvature with the
#    moment M_i = D_i w'' of the mode there adds 2 (s_2 - s_1) (eta_1 M_1 a_2 + eta_2 M_2 a_1) / (a_1 + a_2). It is of the
#    order of the inside loss, and for modes with a small jump (most modes at a tension border) that is nearly all: without
#    it Q was 11 to 25 % low there. At a clamp the film is flat (w = 0, so w'' = 0 but for loads and curved edges, order l).
# Both are real symmetric forms L(w, v); j L enters the stiffness K, so every study, the port loss rates and the power
# balance hold it. No layer, no term (the curvature jumps by a finite amount at most, a loss of higher order in l / L):
# straight or curved simply supported and free edges, hole outlines, mirror planes, port cuts, borders of density
# alone. The seam of a Bloch cell is an inner line of the film: a kink where T_nn jumps across it (SeamPart, the slopes of
# the lo side times the Bloch phase: a Hermitian form). The corrections left out are of relative order l / L (the layer moves the wall inward by l) and l / R on an
# edge of radius R; the plate elements hold them. Where the tension varies its local value counts (tension_field.py: with
# one value per element the film kinks at every element border and the inside loss does not converge); where it goes to 0,
# at the free edge of a relaxed film, l / L is not small whatever the mesh, and MembraneBase._judge_low_tension says so.
# What no mesh cures: a film without bending pulled in one direction alone (a ribbon between two clamps, T = 0 across it) is
# a set of independent strings side by side, whose modes of one frequency mix at will: no shape, no curvature, no Q.
# The same terms with eta = 1 give the frequency that the film misses (stored=True), to first order in l: in a layer the
# bending energy comes with as much energy of the tension, so the quadratic form of a clamp is sqrt(D T_nn) s^2 instead
# of half of it (= the wall moved inward by l); inside the tension adds nothing. omega^2 rises by that form / w^T M w.
# L is a small part of K only while eta_b (l / h)^2 << 1 on the mesh (FINE_MESH). A PML ring takes no
# term: what reaches it is absorbed there.
from typing import NamedTuple

import numpy as np

from ...fem.assembly import _to_csr
from ...fem.indicators import edge_sides
from ...fem.line_fem import _physical_basis, _reference_table
from ...fem.quadrature import gauss_line, triangle_rule
from .bending_fem import (CHUNK_ITEMS, EDGE_DEGREE, _append, _local_dofs, _moments, _point_blocks, _straight_areas,
                          _volume_groups, _volume_terms, seam_edge_pairs, seam_phases, side_values)

TENSION_JUMP = 0.01      # relative jump of T_nn between two materials above which their border is a kink
# first plate elements at a clamp, height / l: relative error of the loss of a strip, triangles | Hermite lines: 1: 1 | 0.2 %,
# 2: 3 | 2 %, 3: 4 | 6 %, 4.3: 1 | 12 %, 6: 10 | 21 %, 8.5: 18 | 33 %, 14: 50 %
LAYER_WARN = 3.0
LAYER_REFUSE = 8.0
# low tension in a film with a closed-form bending loss: share of the loss there against the measured error of Q (plates):
# 0.05: 4 %, 0.11: 5 %, 0.26: 10 %, 0.58: 50 %, 0.89: 84 %
LOW_TENSION = 0.1
LOW_TENSION_SHARE = 0.15
# share of a mode's bending loss where the film is slack or k sqrt(D / T) > 1, above which its Q is refused: round holes and
# evenly stretched films 0 to 0.1 (Q right within 5 %); cells with square holes 0.5 (Q 45 % too low); ribbons with slack
# shoulders 0.8 to 0.9 (Q 2 to 10^4 x too low)
SLACK_LOSS_REFUSE = 0.5
SHIFT_WARN = 0.02        # relative rise of a film's frequency by its bending (first order) above which the solve warns
FINE_MESH = 5e-3         # eta_b (l / h)^2 above which Q of a film rises: 2.6e-3: 0.2 to 0.9 %, 1e-2: 2 to 9 % too high
LAYER_CONSEQUENCE = 'every Q factor, loss rate and resonant amplitude that rests on the bending loss is wrong'


def _slopes(mesh, sides, side, rows) -> np.ndarray:
    """(k, q, 6) derivatives of the P2 basis of the element on `side` of the rows along the edge normal out of side 0."""
    elements = sides.elements[rows, side]
    ones = np.ones(mesh.n_elements)
    return side_values(mesh, elements, sides.reference_points(side, rows), sides.normals[rows], ones, 0.0 * ones)[0]


def normal_tension(sides, tensor, side, rows) -> np.ndarray:
    """(k, q) T_nn [N/m] at the edge points, of the tension tensor of the element on `side`: (n_elements, 2, 2) or a
    callable of points and elements (MembraneCoefficients.tension_tensor_at)."""
    normals = sides.normals[rows]
    if callable(tensor):
        return np.einsum('kqc,kqcd,kqd->kq', normals, tensor(sides.points[rows], sides.elements[rows, side]), normals)
    return np.einsum('kqc,kcd,kqd->kq', normals, tensor[sides.elements[rows, side]], normals)


def clamped_sides(mesh, edges, inside):
    """Yield (EdgeSides, side, rows) of every side of the clamped mesh edges that lies in the bool element set."""
    if not len(edges) or not inside.any():
        return
    sides = edge_sides(mesh, np.unique(edges), inside, 2, EDGE_DEGREE)
    for side in (0, 1):
        rows = np.flatnonzero(sides.elements[:, side] >= 0)
        if rows.size:
            yield sides, side, rows


def tension_borders(mesh, inside, tensor, regions=None) -> np.ndarray:
    """Mesh edges between two elements of the bool set across which T_nn of the tension tensor (normal_tension) jumps by
    more than TENSION_JUMP. A tension that varies (callable) jumps at the borders of its regions (tension_field) alone,
    and there relative to the whole tensor: next to a relaxed edge T_nn is near 0."""
    if callable(tensor):
        inner = np.flatnonzero(mesh.edge_elements[:, 1] >= 0)
        one, other = regions[mesh.edge_elements[inner]].T
        sides = edge_sides(mesh, inner[one != other], inside, 2, EDGE_DEGREE)
        rows = np.flatnonzero(sides.two_sided)
        if not rows.size:
            return sides.edges[rows]
        one, other = (normal_tension(sides, tensor, side, rows) for side in (0, 1))
        jump = np.abs(one - other).max(axis=1)
        size = np.max([np.sqrt(0.5 * (tensor(sides.points[rows], sides.elements[rows, side]) ** 2).sum(axis=(-2, -1)))
                       for side in (0, 1)], axis=(0, 2))
        return sides.edges[rows[jump > TENSION_JUMP * size]]
    pairs = mesh.edge_elements.astype(np.int64)
    edges = np.flatnonzero((pairs[:, 1] >= 0) & inside[pairs[:, 0]] & inside[np.maximum(pairs[:, 1], 0)])
    first, second = tensor[pairs[edges, 0]], tensor[pairs[edges, 1]]
    differs = (first != second).any(axis=(1, 2))
    edges, first, second = edges[differs], first[differs], second[differs]
    ends = mesh.points[mesh.edges[edges].astype(np.int64)]
    along = ends[:, 1] - ends[:, 0]
    normals = np.stack([along[:, 1], -along[:, 0]], axis=1) / np.linalg.norm(along, axis=1)[:, None]
    one, other = (np.einsum('kc,kcd,kd->k', normals, side, normals) for side in (first, second))
    return edges[np.abs(one - other) > TENSION_JUMP * np.maximum(np.abs(one), np.abs(other))]


def assemble_film_bending_loss(dofs, bending, loss, poisson, tensor, clamped_edges, kink_edges, refuse, seams=(),
                               stored=False):
    """CSR (n_dofs, n_dofs), real but for a Bloch phase at a seam, in the DofMap's numbering (P2 Lagrange) of the loss form L of the module header: D
    [N m], eta_b and nu per mesh element (n_elements,), the tension tensor [N/m] (normal_tension); clamped_edges and
    kink_edges mesh edges; refuse(elements) raises where an edge layer would lie in film without a tension across it
    (None: no layer there); seams [SeamPart]: the kinks across periodic sides (reduced later with the Bloch prolongation);
    stored: the form of the energy that the bending adds, the tension of the layers included (module header)."""
    mesh, layer = dofs.mesh, 1.0 if stored else 0.5
    film = (dofs.element_position >= 0) & (mesh.pml_faces == 0) & (bending * loss > 0.0)
    rows, cols, values = [], [], []
    for selected, degree, curved, _ in _volume_groups(mesh, np.flatnonzero(film), None):
        for start in range(0, len(selected), CHUNK_ITEMS):
            chunk = selected[start:start + CHUNK_ITEMS]
            hessians, weights = _volume_terms(mesh, chunk, triangle_rule(degree), curved, None)
            moments = _moments(hessians, (bending * loss)[chunk], poisson[chunk])
            _append(rows, cols, values, _local_dofs(dofs, chunk), _point_blocks(hessians, moments, weights))

    def layer_stiffness(sides, side, points):
        """(k, q) sqrt(D T_nn) [N] on one side."""
        tension = normal_tension(sides, tensor, side, points)
        elements = sides.elements[points, side]
        if callable(tensor):   # next to a relaxed free edge T_nn -> 0: the reconstruction may pass it by O(h^3)
            mean = tension.mean(axis=1, keepdims=True)
            tension = np.where(mean > 0.0, np.maximum(tension, 1e-9 * mean), tension)
        slack = (tension <= 0.0).any(axis=1)
        if slack.any() and refuse is not None:
            refuse(elements[slack])
        return np.sqrt(bending[elements][:, None] * np.maximum(tension, 0.0))

    def kink(pair, weights):
        """(local dofs (k, 12), blocks (k, 12, 12)) of the kinks between the two sides (EdgeSides, side, rows, unit
        normals, both along one direction, bool rows whose points come in reverse order or None) of a pair."""
        stiffness, slopes, moments, etas, local = [], [], [], [], []
        for sides, side, points, normals, flip in pair:
            elements = sides.elements[points, side]
            slope, moment = side_values(mesh, elements, sides.reference_points(side, points), normals, bending * loss,
                                        poisson)[:2]
            parts = [layer_stiffness(sides, side, points), slope, moment]
            if flip is not None:
                parts = [np.where(flip.reshape(-1, *[1] * (part.ndim - 1)), part[:, ::-1], part) for part in parts]
            for kept, part in zip((stiffness, slopes, moments), parts):
                kept.append(part)
            etas.append(loss[elements][:, None])
            local.append(_local_dofs(dofs, elements))
        first, second = stiffness
        total = np.where(first + second > 0.0, first + second, 1.0)
        strength = layer * first * second * (etas[0] * second + etas[1] * first) / total ** 2
        jump = np.concatenate([slopes[0], -slopes[1]], axis=-1)
        shared = np.concatenate([moments[0] * (second / total)[..., None],
                                 moments[1] * (first / total)[..., None]], axis=-1)
        cross = _point_blocks(jump, shared, weights)
        return np.concatenate(local, axis=1), (_point_blocks(jump, jump, strength * weights) - cross
                                               - np.swapaxes(cross, 1, 2))
    for sides, side, points in clamped_sides(mesh, clamped_edges, film):
        slopes = _slopes(mesh, sides, side, points)
        weights = layer * loss[sides.elements[points, side]][:, None] * layer_stiffness(sides, side, points)
        _append(rows, cols, values, _local_dofs(dofs, sides.elements[points, side]),
                _point_blocks(slopes, slopes, weights * sides.weights[points]))
    kinks = np.setdiff1d(kink_edges, clamped_edges)
    if len(kinks) and film.any():
        # both sides need D > 0: the moment of a side without bending stiffness is 0, so the other side stays straight
        stiff = (dofs.element_position >= 0) & (mesh.pml_faces == 0) & (bending > 0.0)
        sides = edge_sides(mesh, kinks, stiff, 2, EDGE_DEGREE)
        points = np.flatnonzero(sides.two_sided)
        if points.size:
            _append(rows, cols, values, *kink([(sides, side, points, sides.normals[points], None) for side in (0, 1)],
                                              sides.weights[points]))
    for hi, lo, flip, factors, _ in seams:
        every = np.arange(len(hi.edges))
        local, blocks = kink([(hi, 0, every, hi.normals, None), (lo, 0, every, -lo.normals, flip)], hi.weights)
        _append(rows, cols, values, local, blocks * factors)
    return _to_csr(rows, cols, values, (dofs.n_dofs, dofs.n_dofs))


class SeamPart(NamedTuple):
    """Pairs of edges on two periodic sides: EdgeSides of the hi and of the lo side (one row each, normals out of their
    own element), bool rows whose Gauss points run the other way on lo, Bloch factors (k, 12, 12) of the element blocks
    (as bending_fem.assemble_seam_bending)."""
    hi: object
    lo: object
    flip: np.ndarray
    factors: np.ndarray
    wrapped: np.ndarray   # bool rows whose partner lies one more period on along the other axis

    def select(self, rows) -> 'SeamPart':
        return SeamPart(self.hi.select(rows), self.lo.select(rows), self.flip[rows], self.factors[rows],
                        self.wrapped[rows])

    def with_phases(self, mesh, axis, wavenumbers) -> 'SeamPart':
        """The same edges with the Bloch factors of other wavenumbers {axis: k [rad/m]}."""
        return self._replace(factors=_seam_factors(mesh, axis, self.wrapped, wavenumbers))

    def tension(self, tensor) -> tuple:
        """((k, q, 2) T n on hi, that on lo, both along the hi normal and in the order of the hi points; (k,) size of the
        tension there) [N/m]."""
        found, sizes = [], []
        for sides in (self.hi, self.lo):
            elements = sides.elements[:, 0]
            values = (tensor(sides.points, elements) if callable(tensor)
                      else np.broadcast_to(tensor[elements][:, None], (*sides.normals.shape, 2)))
            found.append(np.einsum('kqcd,kqd->kqc', values, sides.normals))
            sizes.append(np.sqrt(0.5 * (values ** 2).sum(axis=(-2, -1))).max(axis=1))
        lo = -np.where(self.flip[:, None, None], found[1][:, ::-1], found[1])
        return found[0], lo, np.maximum(*sizes)


def seam_part(mesh, axis, inside, wavenumbers) -> SeamPart:
    """The SeamPart of periodic axis 0 / 1: the edges with an element of the bool set on both sides."""
    hi_edges, lo_edges, flip, wrapped = seam_edge_pairs(mesh, axis, inside)
    hi, lo = (edge_sides(mesh, edges, inside, 2, EDGE_DEGREE) for edges in (hi_edges, lo_edges))
    return SeamPart(hi, lo, flip, _seam_factors(mesh, axis, wrapped, wavenumbers), wrapped)


def _seam_factors(mesh, axis, wrapped, wavenumbers) -> np.ndarray:
    """(k, 12, 12) Bloch factors of the element blocks of the seam edge pairs (hi element, lo element)."""
    phases = np.asarray(seam_phases(mesh, axis, wavenumbers))[wrapped.astype(np.int64)]
    if not np.any(phases.imag):
        phases = phases.real
    factors = np.ones((len(wrapped), 12, 12), dtype=phases.dtype)
    factors[:, :6, 6:] = phases[:, None, None]
    factors[:, 6:, :6] = np.conj(phases)[:, None, None]
    return factors


def assemble_line_bending_loss(dofs, bending, loss, poisson, tension, k_squared, clamped_nodes, active, refuse,
                               stored=False):
    """The loss form L in 1D: real CSR (n_dofs, n_dofs) on Lagrange P2 line elements, per m along y: the strip energy D
    (W''^2 + 2 (1 - nu) k_y^2 W'^2 + k_y^4 W^2 - 2 nu k_y^2 W W'') of the active elements x eta_b, the edge layer at the
    clamped end nodes and the kinks at inner nodes where the tension T_xx, (n_elements, 2) at the lower and upper end of
    each element, jumps. refuse, stored: as assemble_film_bending_loss."""
    layer = 1.0 if stored else 0.5
    film = active & (bending * loss > 0.0)
    rows, cols, values = [], [], []
    chosen = np.flatnonzero(film)
    t, gauss = gauss_line(4)
    widths = dofs.widths[chosen][:, None]
    basis, slope, curvature = (_physical_basis(dofs, _reference_table(dofs, t, order)[None], widths, order)
                               for order in range(3))
    basis = np.broadcast_to(basis, slope.shape)
    weights = gauss[None, :] * widths * (bending * loss)[chosen][:, None]
    nu = poisson[chosen][:, None]
    blocks = (_point_blocks(curvature, curvature, weights)
              + _point_blocks(slope, slope, 2.0 * (1.0 - nu) * k_squared * weights)
              + _point_blocks(basis, basis, k_squared ** 2 * weights))
    coupling = _point_blocks(basis, curvature, nu * k_squared * weights)
    _append(rows, cols, values, dofs.element_dofs[chosen], blocks - coupling - np.swapaxes(coupling, 1, 2))

    def layer_stiffness(elements, at):
        normal = tension[elements, at]
        if (normal <= 0.0).any() and refuse is not None:
            refuse(elements[normal <= 0.0])
        return np.sqrt(bending[elements] * np.maximum(normal, 0.0))

    def end_slopes(elements, at) -> np.ndarray:
        table = _reference_table(dofs, np.full((len(elements), 1), float(at)), 1)
        return _physical_basis(dofs, table, dofs.widths[elements][:, None], 1)                 # (k, 1, n)
    ends = [(0, 0)] if 0 in clamped_nodes else []
    ends += [(dofs.n_elements - 1, 1)] if dofs.n_elements in clamped_nodes else []
    for element, at in ends:
        if film[element]:
            element = np.array([element])
            slope = end_slopes(element, at)
            _append(rows, cols, values, dofs.element_dofs[element],
                    _point_blocks(slope, slope, (layer * loss[element] * layer_stiffness(element, at))[:, None]))
    stiff = active & (bending > 0.0)
    left = np.flatnonzero(stiff[:-1] & stiff[1:] & (film[:-1] | film[1:])
                          & (np.abs(tension[1:, 0] - tension[:-1, 1])
                             > TENSION_JUMP * np.maximum(np.abs(tension[:-1, 1]), np.abs(tension[1:, 0]))))
    if left.size:
        first, second = layer_stiffness(left, 1), layer_stiffness(left + 1, 0)
        total = np.where(first + second > 0.0, first + second, 1.0)
        weights = layer * first * second * (loss[left] * second + loss[left + 1] * first) / total ** 2
        jump = np.concatenate([end_slopes(left, 1), -end_slopes(left + 1, 0)], axis=-1)
        moments = []
        for elements, at, factor in ((left, 1, second / total), (left + 1, 0, first / total)):
            widths = dofs.widths[elements][:, None]
            basis, curvature = (_physical_basis(dofs, _reference_table(dofs, np.full((len(elements), 1), float(at)), order),
                                                widths, order) for order in (0, 2))
            moments.append((bending * loss)[elements][:, None, None] * factor[:, None, None]
                           * (curvature - poisson[elements][:, None, None] * k_squared * basis))
        cross = _point_blocks(jump, np.concatenate(moments, axis=-1), np.ones((left.size, 1)))
        _append(rows, cols, values, np.concatenate([dofs.element_dofs[left], dofs.element_dofs[left + 1]], axis=1),
                _point_blocks(jump, jump, weights[:, None]) - cross - np.swapaxes(cross, 1, 2))
    return _to_csr(rows, cols, values, (dofs.n_dofs, dofs.n_dofs))


def clamped_layer_ratios(mesh, solved, bending, loss, tensor, clamped_edges) -> tuple:
    """(elements, height / l) of the plate elements with a bending loss at the clamped mesh edges (P2 triangles): the
    height over the edge against the layer l = sqrt(D / T_nn); film without a tension across the edge has no layer."""
    film = solved & (mesh.pml_faces == 0) & (bending * loss > 0.0)
    elements, ratios = [np.zeros(0, dtype=np.int64)], [np.zeros(0)]
    for sides, side, points in clamped_sides(mesh, clamped_edges, film):
        beside = sides.elements[points, side]
        tension = np.maximum(normal_tension(sides, tensor, side, points).max(axis=1), 0.0)
        heights = 2.0 * _straight_areas(mesh, beside) / sides.lengths[points]
        elements.append(beside)
        ratios.append(heights * np.sqrt(tension / bending[beside]))
    return np.concatenate(elements), np.concatenate(ratios)


def layer_text(ratio) -> str:
    """What an element `ratio` x the layer thickness does to the loss, and what to do about it."""
    size = 'by roughly 5 to 30 %' if ratio <= LAYER_REFUSE else 'by tens of percent or more'
    return (f'the first elements at a clamped edge are {ratio:.3g} x as high as the layer sqrt(D / T) in which the film '
            f'bends there and loses most of its energy, so the loss (Q, loss_rate) is off {size}: refine the mesh at the '
            'clamped edges until they are at most twice as high as the layer. Only a 1D model, or a film that is pulled in '
            'every direction (held all round, no ribbon), may take film_bending_stiffness in place of bending_stiffness: the '
            'layer then comes from a closed form')
