"""Thin layers, thin gaps and fitted impedance boundaries of magnetic_fields_transient (P1 triangles, time domain):
the low-order thin-sheet model (tangential reluctance on doubled trace dofs plus the sheet eddy current sigma d dA/dt),
the thin gap's normal-flux stiffness, and the Leontovich boundary with its admittance kappa sqrt(s) as a Foster
RL-ladder (surface_impedance_fit) with one auxiliary state per branch and boundary dof; their operator blocks at the
scheme's c = c0 / dt (summed with the FEM element blocks on one FixedPatternCsr), the history load of a step, the
force at A, and the accepted step's work, stored energy, loss and per-element heat. Host numpy. The time stepping
(SurfaceTerm, TransientSurfaces) only sees per-face trace dofs and trace mass blocks M: magnetic_fields_transient_3d
uses it with M = the Nedelec tangential trace face mass (nedelec_faces3d.tangential_mass_blocks, built through
NedelecMagnetics3D._surface_parts) and its own pattern (groups / add_blocks)."""
# Conventions (per unit depth planar, per radian axisymmetric; M = edge_trace_mass, x r axisymmetric; nu = 1 / (mu0
# mu_r); time derivatives of the BDF step: dX/dt ~ c X_n+1 - h_X / dt, c = c0 / dt, h_X = w_n X_n + w_p X_n-1):
# - Sheet (interior, traces a1, a2 on the split dofs): force K a + D da/dt with K = (nu / d) [[1, -1], [-1, 1]] (x) M
#   (its tangential reluctance) and D = sigma d [[1/3, 1/6], [1/6, 1/3]] (x) M (the sheet eddy current; A linear
#   through the thickness). This is the low-frequency limit of thin_layers.layer_admittances with j omega -> d/dt:
#   nu gamma coth(gamma d) = (nu / d) (1 + (gamma d)^2 / 3 + ..) and nu gamma csch(gamma d) = (nu / d) (1 - (gamma
#   d)^2 / 6 + ..) with nu gamma^2 = j omega sigma give (nu / d) [[1, -1], [-1, 1]] + j omega sigma d [[1/3, 1/6], [1/6,
#   1/3]], term by term what is assembled. Outer face, 'insulation' backing (A = 0 behind): K = (nu / d) M, D = sigma d
#   / 3 M (nu gamma coth); 'symmetry' backing (H_t = 0 behind): K = 0, D = sigma d M (nu gamma tanh). Valid while d is
#   small against the skin depth at the step's frequency 1 / (2 pi dt) and the faster drive content (the definitions
#   warn above delta / 2). Stored (1/2) a K a, loss rate da/dt . D da/dt.
# - Thin gap: K = d nu int b(phi_i) b(phi_j) ds (thin_layers.edge_normal_flux_stiffness), single-valued A; stored
#   (1/2) a K a, no loss.
# - Impedance boundary (T = kappa M, kappa = sqrt(sigma / (mu0 mu_r))): H_t = kappa (a0 A + b dA/dt + sum_k zeta_k),
#   d zeta_k / dt + p_k zeta_k = r_k dA/dt per trace dof (zeta = z / kappa: surface_impedance_fit.branch_update with
#   kappa 1); eliminated per step: force T (Y(c) A - u), Y(c) = fit.discrete(c), u = (b + sum r_k / (c + p_k)) h_A /
#   dt - sum h_zeta_k / ((c + p_k) dt). Stored (1/2) a0 A T A + sum zeta_k T zeta_k / (2 r_k), loss rate b dA/dt T
#   dA/dt + sum p_k zeta_k T zeta_k / r_k (>= 0: every fit coefficient >= 0).
# - Accepted step: work dA . force(A_n+1) (what the residual balance charges the surface), the stored change and dt x
#   the right-point loss; the rest (>= 0 for backward Euler) is the scheme's algorithmic dissipation. Heat: per edge
#   its loss rate, half to each of its two heated mesh elements (sheet: both sides; outer face: the element beside it
#   twice; impedance: the excluded conductor element across an outline, else the solved element).
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.constants import MU0
from ...fem.assembly import scatter_local
from ...fem.fixed_pattern import FixedPatternCsr
from ...fem.interface_layers import edge_local_dofs, edge_positions, edge_trace_mass
from .surface_impedance_fit import branch_update
from .thin_layers import ImpedanceBoundary, ThinGap, ThinLayer, edge_normal_flux_stiffness

# Pieces of net current 0 in a planar applied field (isolate; solver_transient_fem._bind_pieces): E = -dA/dt + v, so
# every term of a piece acts on a' = A - u, du/dt = v in the step's scheme: u_n+1 = v / c + h_u / (c dt). Its force B a' - L'
# (L' the history load of a') reads B A - B 1 (v / c) - L with L = L' + B 1 h_u / (c dt), and its row 1 . force = 0.


@dataclass(frozen=True, eq=False)
class FittedImpedanceBoundary(ImpedanceBoundary):
    """A transient impedance boundary: ImpedanceBoundary plus its admittance fit (surface_impedance_fit.AdmittanceFit
    of sqrt(s)) and kappa = sqrt(sigma / (mu0 mu_r))."""
    fit: object = None
    kappa: float = math.nan


@dataclass(eq=False)
class SurfaceTerm:
    """One feature's edge blocks on the solve numbering: local dofs (k, m), heated mesh elements (k, 2), constant
    stiffness K, rate damping D, impedance trace T = kappa M (k, m, m each or None) with its unique trace dofs and the
    edges' positions in them; per depth: loss rate of the latest step [W], stored energy [J], cumulative loss [J]."""
    feature: object
    local: np.ndarray
    heated: np.ndarray
    stiffness: np.ndarray = None
    damping: np.ndarray = None
    trace: np.ndarray = None
    nodes: np.ndarray = None
    node_index: np.ndarray = None
    anchors: bool = False     # fixes the constant of A (pin-free): an impedance, a conducting sheet, A = 0 behind
    loss: float = 0.0
    energy: float = 0.0
    dissipated: float = 0.0
    current: np.ndarray = None   # (k,) current of every edge at the latest step [A], planar
    _cached: list = field(default_factory=lambda: [None, None])   # (scale, blocks) of the last blocks() call

    @property
    def fit(self):
        return self.feature.fit if self.trace is not None else None

    def blocks(self, scale) -> np.ndarray:
        """(k, m, m) operator blocks at c = scale: K + c D + Y(c) T (kept for the last scale)."""
        if self._cached[0] == scale:
            return self._cached[1]
        out = np.zeros((self.local.shape[0],) + (self.local.shape[1],) * 2)
        if self.stiffness is not None:
            out += self.stiffness
        if self.damping is not None:
            out += scale * self.damping
        if self.trace is not None:
            out += self.fit.discrete(scale) * self.trace
        self._cached[:] = [scale, out]
        return out


def _active_side(dofs, edges, active, label) -> tuple:
    """(map positions, mesh elements) of the one active element beside each edge (ValueError otherwise)."""
    pairs = dofs.mesh.edge_elements[edges].astype(np.int64)
    inside = (pairs >= 0) & active[np.maximum(pairs, 0)]
    if (inside.sum(axis=1) != 1).any():
        raise ValueError(f'{label}: {int((inside.sum(axis=1) != 1).sum())} edge(s) without exactly one solved '
                         'element beside them')
    element = np.where(inside[:, 0], pairs[:, 0], pairs[:, 1])
    return dofs.element_position[element], element


def _two_sides(dofs, edges, active, label) -> tuple:
    """Map positions (k,) of both neighbours of interior edges (both active, else ValueError)."""
    pairs = dofs.mesh.edge_elements[edges].astype(np.int64)
    if not ((pairs >= 0) & active[np.maximum(pairs, 0)]).all():
        raise ValueError(f'{label}: an interior edge has no solved element on one side (the moving band, an '
                         'impedance-boundary conductor or the window edge)')
    return edge_positions(dofs, edges, 0), edge_positions(dofs, edges, 1)


def two_port_blocks(layer, mass) -> tuple:
    """(stiffness, damping or None) (k, 2m, 2m) of an interior sheet from its one-side trace mass blocks (k, m, m):
    (nu / d) [[M, -M], [-M, M]] and sigma d [[M/3, M/6], [M/6, M/3]] (module header; the trace dofs ordered side 1,
    side 2)."""
    reluctivity = 1.0 / (MU0 * layer.mu_r)
    conductance = layer.sigma * layer.thickness   # sigma d [S]
    stiffness = (reluctivity / layer.thickness) * np.block([[mass, -mass], [-mass, mass]])
    damping = (conductance * np.block([[mass / 3.0, mass / 6.0], [mass / 6.0, mass / 3.0]])
               if conductance > 0.0 else None)
    return stiffness, damping


def backed_blocks(layer, mass) -> tuple:
    """(stiffness or None, damping or None, anchors) of an outer-face layer from its trace mass blocks (k, m, m):
    'insulation' backing (nu / d) M and sigma d / 3 M, 'symmetry' backing sigma d M only (module header)."""
    insulation = layer.backing == 'insulation'
    conductance = layer.sigma * layer.thickness
    stiffness = mass / (MU0 * layer.mu_r * layer.thickness) if insulation else None
    damping = (conductance / 3.0 if insulation else conductance) * mass if conductance > 0.0 else None
    return stiffness, damping, insulation or damping is not None


def sheet_term(layer, first, second, heated, mass) -> SurfaceTerm:
    """SurfaceTerm of an interior sheet: the two sides' trace dofs (k, m) each, the heated elements (k, 2) (one per
    side: half the loss each), the one-side trace mass blocks (k, m, m)."""
    if (first == second).all(axis=1).any():
        raise ValueError(f"thin layer '{layer.name}': an interior sheet face/edge kept one trace (its dofs were not "
                         'split)')
    stiffness, damping = two_port_blocks(layer, mass)
    return SurfaceTerm(layer, np.concatenate([first, second], axis=1), np.asarray(heated, dtype=np.int64),
                       stiffness=stiffness, damping=damping, anchors=damping is not None)


def backed_term(layer, local, element, mass) -> SurfaceTerm:
    """SurfaceTerm of an outer-face layer: trace dofs (k, m), the solved element beside each face/edge (k,) (heated
    twice), the trace mass blocks (k, m, m)."""
    stiffness, damping, anchors = backed_blocks(layer, mass)
    element = np.asarray(element, dtype=np.int64)
    return SurfaceTerm(layer, local, np.stack([element, element], axis=1), stiffness=stiffness, damping=damping,
                       anchors=anchors)


def trace_impedance_term(boundary, local, heated, mass) -> SurfaceTerm:
    """SurfaceTerm of a FittedImpedanceBoundary: trace dofs (k, m), heated elements (k,), trace mass blocks (k, m,
    m) (T = kappa M; the branch states live on the unique trace dofs)."""
    heated = np.asarray(heated, dtype=np.int64)
    nodes = np.unique(local)
    return SurfaceTerm(boundary, local, np.stack([heated, heated], axis=1), trace=boundary.kappa * mass,
                       nodes=nodes, node_index=np.searchsorted(nodes, local), anchors=True)


def sheet_terms(dofs, layer, active, axisymmetric, label) -> list:
    """SurfaceTerms of a ThinLayer on the split map: the interior two-port, the one-sided backed term (module
    header)."""
    terms = []
    if layer.edges.size:
        first_side, second_side = _two_sides(dofs, layer.edges, active, label)
        first = edge_local_dofs(dofs, dofs.element_dofs, layer.edges, first_side)
        second = edge_local_dofs(dofs, dofs.element_dofs, layer.edges, second_side)
        if (first == second).all(axis=1).any():
            raise ValueError(f'{label}: an interior sheet edge kept one trace (its dofs were not split)')
        terms.append(sheet_term(layer, first, second, dofs.mesh.edge_elements[layer.edges],
                                edge_trace_mass(dofs, layer.edges, axisymmetric)))
    if layer.outer_edges.size:
        positions, element = _active_side(dofs, layer.outer_edges, active, label)
        terms.append(backed_term(layer, edge_local_dofs(dofs, dofs.element_dofs, layer.outer_edges, positions),
                                 element, edge_trace_mass(dofs, layer.outer_edges, axisymmetric)))
    return terms


def gap_term(dofs, gap, active, axisymmetric, axis_tolerance, label) -> SurfaceTerm:
    """SurfaceTerm of a ThinGap (one side's trace dofs: A single-valued across it)."""
    first_side, _ = _two_sides(dofs, gap.edges, active, label)
    stiffness = gap.thickness / (MU0 * gap.mu_r) * edge_normal_flux_stiffness(dofs, gap.edges, axisymmetric,
                                                                             axis_tolerance)
    element = dofs.mesh.edge_elements[gap.edges].astype(np.int64)
    return SurfaceTerm(gap, edge_local_dofs(dofs, dofs.element_dofs, gap.edges, first_side), element,
                       stiffness=stiffness)


def impedance_term(dofs, boundary, active, axisymmetric, label) -> SurfaceTerm:
    """SurfaceTerm of a FittedImpedanceBoundary from the solved side of each edge; heated: the excluded conductor
    element across an object outline, the solved element beside an outer face."""
    positions, solved = _active_side(dofs, boundary.edges, active, label)
    local = edge_local_dofs(dofs, dofs.element_dofs, boundary.edges, positions)
    heated = solved
    if boundary.excluded is not None:
        pairs = dofs.mesh.edge_elements[boundary.edges].astype(np.int64)
        other = np.where(pairs[:, 0] == solved, pairs[:, 1], pairs[:, 0])
        heated = np.where((other >= 0) & boundary.excluded[np.maximum(other, 0)], other, solved)
    return trace_impedance_term(boundary, local, heated, edge_trace_mass(dofs, boundary.edges, axisymmetric))


def _apply(blocks, values) -> np.ndarray:
    return np.einsum('kij,kj->ki', blocks, values)


class TransientSurfaces:
    """The surface terms of one layout on the solve numbering (n_dofs), the impedance branch states zeta (b,
    n_nodes) of the accepted step and the one before (BDF2). With fem_local: an own FixedPatternCsr with the FEM
    element dofs (group 0) and one group per term (matrix()); without: the host adds the term blocks into its own
    pattern (groups(), add_blocks())."""

    def __init__(self, terms, n_dofs, fem_local=None):
        self.terms = list(terms)
        self.n_dofs = int(n_dofs)
        self.pattern = (None if fem_local is None else
                        FixedPatternCsr(self.n_dofs, [fem_local] + self.groups()))
        self.n_pieces, self.shift, self.previous_shift = 0, np.zeros(0), np.zeros(0)
        self.isolate([None] * len(self.terms), 0)
        self.reset()

    def isolate(self, pieces, n_pieces) -> None:
        """Piece of net current 0 (header) of every edge: per term (k,), -1 none (None: no edge of the term has one). A
        rebind in mid-run (new materials) keeps u."""
        if int(n_pieces) != self.n_pieces:
            self.shift, self.previous_shift = np.zeros(int(n_pieces)), np.zeros(int(n_pieces))
        self.pieces, self.n_pieces = list(pieces), int(n_pieces)
        self._columns = None
        self._node_pieces = []
        for term, piece in zip(self.terms, self.pieces):
            nodal = None
            if piece is not None and term.trace is not None:
                nodal = np.full(term.nodes.size, -1)
                nodal[term.node_index] = piece[:, None]
            self._node_pieces.append(nodal)

    def piece_columns(self, scale) -> tuple:
        """(CSR (n_dofs, n_pieces) B 1 / c, (n_pieces,) 1 . B 1 / c) of the pieces at c = scale (kept for the last)."""
        from scipy.sparse import csr_matrix
        if self._columns is None or self._columns[0] != scale:
            rows, columns, values = [], [], []
            for term, piece in zip(self.terms, self.pieces):
                if piece is not None:
                    inside = piece >= 0
                    rows.append(term.local[inside].ravel())
                    columns.append(np.repeat(piece[inside], term.local.shape[1]))
                    values.append(term.blocks(scale)[inside].sum(axis=2).ravel() / scale)
            columns, values = np.concatenate(columns), np.concatenate(values)
            self._columns = (scale, csr_matrix((values, (np.concatenate(rows), columns)),
                                               shape=(self.n_dofs, self.n_pieces)),
                             np.bincount(columns, values, minlength=self.n_pieces))
        return self._columns[1:]

    def groups(self) -> list:
        """The terms' local dofs (k, m) as pattern groups, in term order."""
        return [term.local for term in self.terms]

    def add_blocks(self, pattern, data, first_group, scale) -> None:
        """Add every term's blocks at c = scale into data of a host FixedPatternCsr whose groups first_group,
        first_group + 1, .. are groups()."""
        for group, term in enumerate(self.terms, start=first_group):
            pattern.add(data, group, term.blocks(scale))

    @property
    def anchors(self) -> bool:
        return any(term.anchors for term in self.terms)

    def reset(self) -> None:
        """At rest: branch states 0, the features' loss, energy and cumulative loss 0."""
        self.states = [None if term.fit is None else np.zeros((term.fit.n_branches, term.nodes.size))
                       for term in self.terms]   # (fit None: a periodic-study build, no time step)
        self.previous_states = [None] * len(self.terms)
        self.shift, self.previous_shift = np.zeros(self.n_pieces), np.zeros(self.n_pieces)
        for term in self.terms:
            term.loss = term.energy = term.dissipated = 0.0

    def matrix(self, fem_blocks, scale):
        """Host CSR (n, n) of the FEM element blocks (on the pattern's group 0 dofs) plus every term's blocks at c =
        scale; fixed pattern (explicit zeros kept)."""
        pattern = self.pattern
        if pattern is None:
            raise RuntimeError('TransientSurfaces.matrix needs the own pattern (built with fem_local)')
        data = pattern.zeros()
        pattern.add(data, 0, fem_blocks)
        self.add_blocks(pattern, data, 1, scale)
        return pattern.full(data, copy_pattern=True)

    def apply(self, values, scale) -> np.ndarray:
        """(n,) the terms' operator at c = scale times A (the force without the history load)."""
        out = np.zeros(self.n_dofs)
        for term in self.terms:
            out += scatter_local(self.n_dofs, term.local, _apply(term.blocks(scale), values[term.local]))
        return out

    def step_load(self, scale, dt, history, weight, weight_previous) -> tuple:
        """(history load (n,): D h_A / dt + T u, the impedance branch histories h_zeta per term (None elsewhere), last
        the pieces' h_u) of a step with c = scale and history = w_n A_n + w_p A_n-1 (the force is apply(A) - load).
        piece_load: 1 . load of each piece (header)."""
        load = np.zeros(self.n_dofs)
        histories = []
        shift = weight * self.shift + weight_previous * self.previous_shift
        padded = np.append(shift, 0.0)   # piece -1: none
        self.piece_load = np.zeros(self.n_pieces)
        for term, states, previous, piece, node_piece in zip(self.terms, self.states, self.previous_states, self.pieces,
                                                             self._node_pieces):
            local_load = np.zeros(term.local.shape)
            rate_history = history[term.local] / dt
            if piece is not None:
                rate_history -= padded[piece][:, None] / dt
                local_load += term.blocks(scale).sum(axis=2) * padded[piece][:, None] / (scale * dt)
            if term.damping is not None:
                local_load += _apply(term.damping, rate_history)
            branch_history = None
            if term.trace is not None:
                fit = term.fit
                branch_history = weight * states
                if weight_previous:
                    if previous is None:
                        raise RuntimeError(f"impedance boundary '{term.feature.name}': a BDF2 step without the "
                                           'branch states one step back')
                    branch_history = branch_history + weight_previous * previous
                inverse = 1.0 / (scale + fit.poles)
                nodal_history = history[term.nodes] if node_piece is None else history[term.nodes] - padded[node_piece]
                nodal = ((fit.slope + float((fit.residues * inverse).sum())) * nodal_history / dt
                         - (branch_history * inverse[:, None]).sum(axis=0) / dt)
                local_load += _apply(term.trace, nodal[term.node_index])
            load += scatter_local(self.n_dofs, term.local, local_load)
            if piece is not None:
                inside = piece >= 0
                self.piece_load += np.bincount(piece[inside], local_load[inside].sum(axis=1), minlength=self.n_pieces)
            histories.append(branch_history)
        return load, histories + [shift]

    def accept(self, values, start, history, scale, dt, histories, n_elements, drive=None) -> tuple:
        """Book an accepted step: per term the work dA . force(A_n+1), the new stored energy and the right-point loss
        rate (SurfaceTerm.loss / energy / dissipated, per depth), the branch states moved on. drive: v of the pieces
        (n_pieces,). Returns (work, stored change, loss rate) summed over the terms (per depth) and the loss rate per
        mesh element (n_elements,)."""
        old, shift_history = np.append(self.shift, 0.0), np.append(histories[-1], 0.0)
        new = old if not self.n_pieces else np.append((drive + histories[-1] / dt) / scale, 0.0)
        work = stored_change = power = 0.0
        heat = np.zeros(int(n_elements))
        new_states = []
        for term, branch_history, piece, node_piece in zip(self.terms, histories, self.pieces, self._node_pieces):
            now = values[term.local]
            change = now - start[term.local]
            rate = scale * now - history[term.local] / dt
            if piece is not None:   # a' = A - u
                now = now - new[piece][:, None]
                change = change - (new - old)[piece][:, None]
                rate = rate - (scale * new - shift_history / dt)[piece][:, None]
            force = np.zeros_like(now)
            energy = 0.0
            edge_loss = np.zeros(now.shape[0])
            if term.stiffness is not None:
                stiff = _apply(term.stiffness, now)
                force += stiff
                energy += 0.5 * float(np.sum(now * stiff))
            if term.damping is not None:
                damped = _apply(term.damping, rate)
                force += damped
                edge_loss += np.einsum('ki,ki->k', rate, damped)
            states = None
            if term.trace is not None:
                fit = term.fit
                nodal_rate = scale * values[term.nodes] - history[term.nodes] / dt
                if node_piece is not None:
                    nodal_rate = nodal_rate - (scale * new - shift_history / dt)[node_piece]
                states = branch_update(fit, scale, 1.0, nodal_rate, branch_history, dt)
                local_states = states[:, term.node_index]                       # (b, k, m)
                force += _apply(term.trace, fit.constant * now + fit.slope * rate + local_states.sum(axis=0))
                energy += 0.5 * fit.constant * float(np.sum(now * _apply(term.trace, now)))
                traced = np.einsum('kij,bkj->bki', term.trace, local_states)
                squares = np.einsum('bki,bki->bk', local_states, traced)         # zeta_k T zeta_k per edge
                energy += float((squares.sum(axis=1) / (2.0 * fit.residues)).sum())
                edge_loss += (fit.slope * np.einsum('ki,ki->k', rate, _apply(term.trace, rate))
                              + ((fit.poles / fit.residues)[:, None] * squares).sum(axis=0))
            new_states.append(states)
            term.current = -force.sum(axis=1)   # (a sheet's reluctance part adds up to 0)
            step_work = float(np.sum(change * force))
            work += step_work
            stored_change += energy - term.energy
            term.energy = energy
            term.loss = float(edge_loss.sum())
            term.dissipated += dt * term.loss
            power += term.loss
            heat += np.bincount(term.heated.ravel(), weights=np.repeat(0.5 * edge_loss, 2), minlength=heat.size)
        self.previous_states = self.states
        self.states = new_states
        self.shift, self.previous_shift = new[:-1], self.shift
        return work, stored_change, power, heat

    def state(self) -> dict:
        return {'states': [None if states is None else states.copy() for states in self.states],
                'previous': [None if states is None else states.copy() for states in self.previous_states],
                'terms': [(term.loss, term.energy, term.dissipated) for term in self.terms],
                'shifts': (self.shift.copy(), self.previous_shift.copy())}

    def restore(self, state) -> None:
        if len(state['terms']) != len(self.terms) or state['shifts'][0].size != self.n_pieces:
            raise ValueError('thin layers / impedance boundaries: the saved state has other surface terms')
        self.shift, self.previous_shift = (values.copy() for values in state['shifts'])
        for target, saved in ((self.states, state['states']), (self.previous_states, state['previous'])):
            for index, values in enumerate(saved):
                target[index] = None if values is None else values.copy()
        for term, (loss, energy, dissipated) in zip(self.terms, state['terms']):
            term.loss, term.energy, term.dissipated = loss, energy, dissipated

    def feature_values(self, feature) -> tuple:
        """(loss rate [W], stored energy [J], cumulative loss [J]) per depth of a feature (summed over its terms)."""
        terms = [term for term in self.terms if term.feature is feature]
        if not terms:
            raise KeyError(f"no surface term of '{feature.name}'")
        return (sum(term.loss for term in terms), sum(term.energy for term in terms),
                sum(term.dissipated for term in terms))


SURFACE_FEATURE_KINDS = (ThinLayer, ThinGap, FittedImpedanceBoundary)
