"""Time-domain dielectric dispersion of electric_currents_transient (PotentialTransientFEMPhysics,
solver_transient_fem.py): the materials' Debye relaxations (relaxation_* with alpha 0 and beta 1, and debye_poles),
Lorentz resonances (lorentz_poles) and Drude carriers (drude_tau) of core.dielectric_dispersion as auxiliary states,
stepped by the field's own BDF scheme and eliminated from the field system (host numpy). A constant loss (eps_dc_loss)
and fractional Cole-Cole / Havriliak-Negami relaxations have no finite-dimensional time-domain form: ValueError, unless
dispersion_fit.py replaced them by positive sums of Debye relaxations over a frequency band. Those are Debye terms like
any other; the terms of one fit share their elements, so they share one dof map and one assembled stiffness (scaled).

Representation: every pole term (the relaxation, one table row of a material region, the Drude carriers) keeps a
potential-like Lagrange field per group of its elements that share the term's time constants (tau, or omega_0 and
gamma): the term's elements renumbered so that elements of one group share their dofs and elements of different groups
never do (term dof = (group, field dof); fully broken, n_local dofs per element, when every element has its own tau).
On a term element P = -eps0 delta grad q (Debye / Lorentz polarisation, isotropic) or J = -sigma_dc grad u (Drude
current, sigma per axis), and the pole ODEs hold for the nodal values:
  Debye    tau dq/dt + q = phi                               (tau dP/dt + P = eps0 delta E)
  Lorentz  d2q/dt2 + gamma dq/dt + omega_0^2 q = omega_0^2 phi  (P'' + gamma P' + omega_0^2 P = eps0 delta omega_0^2 E)
  Drude    tau du/dt + u = phi                               (tau dJ/dt + J = sigma_dc E)
grad is linear and the coefficients are constant on a group, so the element fields obey the pointwise ODEs exactly on
P1 / P2 (curved and axisymmetric elements too: only the weak form's weights change). The field equation gains the
term's current S^T K c: K the Lagrange stiffness of eps0 delta (Debye / Lorentz) or sigma_dc (Drude) in the term's
numbering, S the gather of the field dofs, c = dq/dt (Debye), r = dq/dt (Lorentz: a second state) or u (Drude).

Time stepping with the field's coefficients (core.time_stepping.bdf_coefficients: c0, w_n, w_n-1; s = c0 / dt; H = w_n
x_n + w_n-1 x_n-1 of each state over the field's own history points, so restarts and variable BDF2 steps need nothing
of their own): per term dof c = beta phi + alpha with
  Debye    beta = s / (1 + tau s),                   alpha = -(H_q / dt) / (1 + tau s)
  Drude    beta = 1 / (1 + tau s),                   alpha = tau (H_u / dt) / (1 + tau s)
  Lorentz  beta = s w0^2 / (s^2 + gamma s + w0^2),   alpha = (s H_r / dt - w0^2 H_q / dt) / (s^2 + gamma s + w0^2)
then q = (c + H_q / dt) / s (Debye, Lorentz; r = c) or u = c. Eliminating c, the operator is the Lagrange stiffness of
sigma (0 on Drude elements) + s eps0 eps_inf + sum (eps0 delta or sigma_dc) beta per element (coefficient(scale)): it
depends on dt only through s = c0 / dt, one operator per scale as without dispersion; the history S^T K alpha goes to
the right-hand side (load). At s = 0 (the DC start) beta is 0 (Debye, Lorentz) or 1 (Drude).
A strength delta that changes during the run keeps q: P = -eps0 delta grad q follows it at once (the solver's charge
defects carry the change of S^T K q into the displacement current), q relaxes with tau as before.

Energies and losses (quadratic forms of K per term dof group): Debye stored q.K q / 2, loss tau c.K c; Lorentz stored
(q.K q + r.K r / w0^2) / 2, loss gamma r.K r / w0^2; Drude dissipation u.K u (a Joule loss), kinetic energy
tau u.K u / 2 (reactions)."""
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import EPS0
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES
from ...fem.assembly import assemble_stiffness
from ...fem.assembly3d import assemble_lagrange_stiffness_3d
from .fields_ac import ACTIVE_POLE_TEXT
from .solver_ac_fem import POST_CHUNK, element_rule_values

POLE_KINDS = ('debye', 'lorentz', 'drude')
# float64 vectors per pole dof besides the history states: H_q, H_r, beta, alpha, gathered held / phi, the new state
# (q, current), two stiffness products, the time constants (tau, omega_0^2, gamma, kind)
POLE_WORK_VECTORS = 13
POLE_INDEX_VECTORS = 3      # int64 per pole dof: the gather and its Debye / Lorentz and Drude parts


@dataclass(frozen=True, eq=False)
class PoleTerm:
    """One pole term: kind (POLE_KINDS), its mesh elements (sorted int64 (m,)), the stiffness coefficient per element
    and axis (m, d) (eps0 delta, or sigma_dc for Drude), its time constants per element ((m, 1) tau, or (m, 2)
    (omega_0, gamma)), its dof map (the field's map with these elements renumbered into the term's dofs; other rows
    unused), its slice [start, stop) of the stacked pole dofs, a label and whether it is a relaxation of a fit
    (dispersion_fit: its time constants are the fit's nodes, so they may not change while its state is alive)."""
    kind: str
    elements: np.ndarray
    weight: np.ndarray
    params: np.ndarray
    dof_map: object
    start: int
    stop: int
    label: str
    fitted: bool = False


@dataclass(frozen=True, eq=False)
class PoleState:
    """Auxiliary state of every pole dof (stacked over the terms): q (Debye / Lorentz polarisation potential, Drude u)
    and current c (Debye dq/dt, Lorentz r = dq/dt, Drude u: what multiplies K in the field equation)."""
    q: np.ndarray
    current: np.ndarray


def _term_map(dofs, dimensions, elements, params) -> tuple:
    """(dof map, gather (n_term,) int64, time constants per term dof (n_term, p)) of a term: its elements' dofs
    renumbered per group of equal time constants (element_dofs rows of other elements are 0 and never read)."""
    if dimensions == 3:
        positions = elements
    else:
        positions = dofs.element_position[elements]
        if (positions < 0).any():
            raise ValueError('dispersion poles on elements outside the dof map')
    local = dofs.element_dofs[positions]
    rows, group = np.unique(params, axis=0, return_inverse=True)
    group = np.asarray(group, dtype=np.int64).reshape(-1)
    n_dofs = int(dofs.n_dofs)
    unique, inverse = np.unique(group[:, None] * n_dofs + local, return_inverse=True)
    element_dofs = np.zeros_like(dofs.element_dofs)
    element_dofs[positions] = np.asarray(inverse, dtype=np.int64).reshape(local.shape)
    gather = unique % n_dofs
    if dimensions == 3:
        term_map = replace(dofs, element_dofs=element_dofs, n_dofs=int(unique.size), copy_origin=None)
    else:
        term_map = replace(dofs, element_dofs=element_dofs, global_ids=dofs.global_ids[gather], copy_origin=None)
    return term_map, gather, rows[unique // n_dofs]


def _term_stiffness(term_map, dimensions, axisymmetric, elements, weight):
    """CSR (n_term, n_term) Lagrange stiffness of the per-element diagonal coefficient `weight` (m, d) over the term's
    elements in its own numbering."""
    coefficient = np.zeros((term_map.mesh.n_elements, weight.shape[1]))
    coefficient[elements] = weight
    if dimensions == 3:
        return assemble_lagrange_stiffness_3d(term_map, coefficient, elements=elements).tocsr()
    mask = np.zeros(len(term_map.elements), dtype=bool)
    mask[term_map.element_position[elements]] = True
    return assemble_stiffness(term_map, coefficient, axisymmetric=axisymmetric, elements=mask).tocsr()


def _beta(kind, params, scale) -> np.ndarray:
    """beta (module header) per row of time constants params (n, p) at scale s = c0 / dt (>= 0)."""
    if kind == 'lorentz':
        square = params[:, 0] * params[:, 0]
        return scale * square / (scale * scale + params[:, 1] * scale + square)
    tau = params[:, 0]
    if kind == 'debye':
        return scale / (1.0 + tau * scale)
    return 1.0 / (1.0 + tau * scale)


class TransientPoles:
    """The pole terms of one host assembly (module header): stacked pole dofs (gather onto the field dofs, block
    diagonal stiffness K), the per-step elimination (step_terms, load, advance), reactions / energies (reactions) and
    the element densities of the fields and the heat loss window (element_terms). terms: [(kind, elements (sorted
    int64, m > 0), weight (m, d), params (m, p), label, family)]; family None, or (fit label, strength) of a
    relaxation of a fit: the terms of one label have the same elements, one time constant each and weights proportional
    to their strengths."""

    def __init__(self, dofs, dimensions, axisymmetric, terms):
        import scipy.sparse
        self.n_dofs = int(dofs.n_dofs)
        self.n_elements = int(dofs.mesh.n_elements)
        self.dimensions = int(dimensions)
        self.axisymmetric = bool(axisymmetric)
        self.terms = []
        gathers, matrices, kinds, tables = [], [], [], []
        shared = {}   # fit label -> (strength, dof map, gather, stiffness) of its first term
        start = 0
        for kind, elements, weight, params, label, family in terms:
            if kind not in POLE_KINDS:
                raise ValueError(f'dispersion pole kind must be one of {POLE_KINDS}, got {kind!r}')
            elements = np.asarray(elements, dtype=np.int64)
            weight = np.asarray(weight, dtype=np.float64)
            params = np.asarray(params, dtype=np.float64)
            if family is not None and family[0] in shared:
                strength, term_map, gather, matrix = shared[family[0]]
                matrix = matrix * (family[1] / strength)
                dof_params = np.broadcast_to(params[:1], (gather.size, params.shape[1]))
            else:
                term_map, gather, dof_params = _term_map(dofs, self.dimensions, elements, params)
                matrix = _term_stiffness(term_map, self.dimensions, self.axisymmetric, elements, weight)
                if family is not None:
                    shared[family[0]] = (family[1], term_map, gather, matrix)
            matrices.append(matrix)
            stop = start + gather.size
            self.terms.append(PoleTerm(kind, elements, weight, params, term_map, start, stop, label,
                                       family is not None))
            gathers.append(gather)
            kinds.append(np.full(gather.size, POLE_KINDS.index(kind), dtype=np.int8))
            tables.append(np.column_stack([dof_params, np.zeros((gather.size, 2 - dof_params.shape[1]))]))
            start = stop
        if not self.terms:
            raise ValueError('TransientPoles needs at least one pole term')
        self.size = start
        self.gather = np.concatenate(gathers)
        self.stiffness = scipy.sparse.block_diag(matrices, format='csr')
        kind = np.concatenate(kinds)
        table = np.concatenate(tables)
        self._debye = np.flatnonzero(kind == 0)
        self._lorentz = np.flatnonzero(kind == 1)
        self._drude = np.flatnonzero(kind == 2)
        self._polar = np.flatnonzero(kind != 2)   # Debye and Lorentz: polarisation (displacement) currents
        self._gather_polar = self.gather[self._polar]
        self._gather_drude = self.gather[self._drude]
        self._tau_debye = table[self._debye, 0]
        self._tau_drude = table[self._drude, 0]
        self._omega = table[self._lorentz, 0]
        self._omega_sq = self._omega ** 2
        self._gamma = table[self._lorentz, 1]
        self.elements_mask = np.zeros(self.n_elements, dtype=bool)
        for term in self.terms:
            self.elements_mask[term.elements] = True

    def same_layout(self, other) -> bool:
        """True when `other` (a TransientPoles or None) has the same terms, elements and dof grouping: a committed state
        of one is a state of the other (only weights / time constants may differ; the relaxations of a fit keep their
        time constants too: another fit has other nodes, whose states mean other things)."""
        if other is None or other.size != self.size or len(other.terms) != len(self.terms):
            return False
        if not np.array_equal(other.gather, self.gather):
            return False
        return (np.array_equal(self.fitted_times(), other.fitted_times())
                and all(mine.kind == theirs.kind and np.array_equal(mine.elements, theirs.elements)
                        and np.array_equal(mine.dof_map.element_dofs, theirs.dof_map.element_dofs)
                        for mine, theirs in zip(self.terms, other.terms)))

    def fitted_times(self) -> np.ndarray:
        """(n_terms,) tau [s] of the relaxations of fits, 0 for every other term: what a saved state must match."""
        return np.array([float(term.params[0, 0]) if term.fitted else 0.0 for term in self.terms])

    def coefficient(self, scale) -> np.ndarray:
        """(n_elements, d) the terms' part of the operator coefficient at scale s = c0 / dt (0: the DC operator):
        sum of weight x beta per element."""
        out = np.zeros((self.n_elements, self.dimensions))
        for term in self.terms:
            out[term.elements] += term.weight * _beta(term.kind, term.params, float(scale))[:, None]
        return out

    def zero_state(self) -> PoleState:
        """At rest (every polarisation and carrier current 0)."""
        return PoleState(np.zeros(self.size), np.zeros(self.size))

    def stationary_state(self, values) -> PoleState:
        """In equilibrium with the DC potential `values` (n_dofs,): q = u = phi, Debye / Lorentz rates 0, Drude
        current u."""
        q = values[self.gather]
        current = np.zeros(self.size)
        current[self._drude] = q[self._drude]
        return PoleState(q, current)

    def error_states(self, state) -> np.ndarray:
        """Potential-like [V] vector of the integrated states of `state` for a local-error norm (the solver's adaptive
        steps judge it like phi): q of every pole dof (Debye / Lorentz polarisation potential, Drude u), then the
        Lorentz rates r / omega_0 (the weight of r in the pole's stored energy)."""
        if not self._lorentz.size:
            return state.q
        return np.concatenate((state.q, state.current[self._lorentz] / self._omega))

    def history(self, weight, state, weight_previous=0.0, previous=None) -> tuple:
        """(H_q, H_r) = w_n x_n + w_n-1 x_n-1 of q and of the current (H_r only with Lorentz terms: their r; else
        None) over the committed states (previous None: backward Euler)."""
        history_q = weight * state.q
        history_r = weight * state.current if self._lorentz.size else None
        if weight_previous:
            history_q += weight_previous * previous.q
            if history_r is not None:
                history_r += weight_previous * previous.current
        return history_q, history_r

    def step_terms(self, scale, dt=None, history=None) -> tuple:
        """(beta, alpha) per pole dof of a step (module header): the current at the step end c = beta phi + alpha;
        scale = c0 / dt > 0 with dt and the history; dt None: the DC solve (scale 0, alpha 0)."""
        beta = np.empty(self.size)
        alpha = np.zeros(self.size)
        debye, lorentz, drude = self._debye, self._lorentz, self._drude
        if dt is None:
            beta[debye] = 0.0
            beta[lorentz] = 0.0
            beta[drude] = 1.0
            return beta, alpha
        history_q, history_r = history
        rate = history_q / dt
        denominator = 1.0 + self._tau_debye * scale
        beta[debye] = scale / denominator
        alpha[debye] = -rate[debye] / denominator
        denominator = 1.0 + self._tau_drude * scale
        beta[drude] = 1.0 / denominator
        alpha[drude] = self._tau_drude * rate[drude] / denominator
        if lorentz.size:
            square = self._omega_sq
            denominator = scale * scale + self._gamma * scale + square
            beta[lorentz] = scale * square / denominator
            alpha[lorentz] = (scale * history_r[lorentz] / dt - square * rate[lorentz]) / denominator
        return beta, alpha

    def load(self, vector) -> np.ndarray:
        """S^T K vector (n_dofs,): the field-equation load of pole-dof currents `vector` (per unit depth / radian)."""
        return np.bincount(self.gather, weights=self.stiffness @ vector, minlength=self.n_dofs)

    def charge(self, state) -> np.ndarray:
        """S^T K q (n_dofs,) of the Debye / Lorentz terms: their polarisation charge, which with C phi makes the charge
        vector of a state (per unit depth / radian)."""
        product = self.stiffness @ state.q
        return np.bincount(self._gather_polar, weights=product[self._polar], minlength=self.n_dofs)

    def advance(self, values, scale, dt, beta, alpha, history) -> PoleState:
        """The state at the step end from the solved potential `values` (n_dofs,) (step_terms' beta, alpha and the
        history of the same step)."""
        current = beta * values[self.gather] + alpha
        q = current.copy()
        polar = self._polar
        if polar.size:
            q[polar] = (current[polar] + history[0][polar] / dt) / scale
        return PoleState(q, current)

    def reactions(self, state) -> tuple:
        """(displacement (n_dofs,), conduction (n_dofs,), (joule, dielectric, stored, kinetic)) of a state: the
        Debye / Lorentz polarisation currents S^T K c and the Drude currents S^T K u per field dof, and the Drude
        dissipation u.K u [W], the dielectric loss [W], the polarisation energy [J] and the carriers' kinetic energy
        [J] (module header), all per unit depth / radian."""
        product = self.stiffness @ state.current
        work = state.current * product
        debye, lorentz, drude, polar = self._debye, self._lorentz, self._drude, self._polar
        displacement = np.bincount(self._gather_polar, weights=product[polar], minlength=self.n_dofs)
        conduction = np.bincount(self._gather_drude, weights=product[drude], minlength=self.n_dofs)
        joule = float(work[drude].sum())
        kinetic = 0.5 * float(self._tau_drude @ work[drude])
        dielectric = float(self._tau_debye @ work[debye])
        stored = 0.0
        if lorentz.size:
            dielectric += float((self._gamma / self._omega_sq) @ work[lorentz])
            stored += 0.5 * float((work[lorentz] / self._omega_sq).sum())
        if polar.size:
            stored += 0.5 * float(state.q[polar] @ (self.stiffness @ state.q)[polar])
        return displacement, conduction, (joule, dielectric, stored, kinetic)

    def element_terms(self, state, degree, fields=True):
        """Yield (kind, elements (a chunk of a term's), current (m, d), loss (m,), stored (m,) or None) per chunk of
        every term: element means of the term's current density (Debye / Lorentz dP/dt = -eps0 delta grad c, Drude
        J = -sigma grad u), of its loss density (Debye tau eps0 delta |grad c|^2, Lorentz gamma eps0 delta |grad r|^2 /
        omega_0^2, Drude sum sigma (d u)^2) and of its stored electric energy density (Debye eps0 delta |grad q|^2 / 2,
        Lorentz that + eps0 delta |grad r|^2 / (2 omega_0^2); Drude None) at the rule of `degree`. fields False: the
        loss alone (current and stored None)."""
        for term in self.terms:
            polar = term.kind != 'drude'
            current = state.current[term.start:term.stop]
            vectors = (current, state.q[term.start:term.stop]) if polar and fields else (current,)
            for start in range(0, term.elements.size, POST_CHUNK):
                chunk = term.elements[start:start + POST_CHUNK]
                weight = term.weight[start:start + POST_CHUNK]
                params = term.params[start:start + POST_CHUNK]
                parts, weights = element_rule_values(term.dof_map, vectors, chunk, degree, self.dimensions,
                                                     self.axisymmetric)
                volume = weights.sum(axis=1)
                gradient = parts[0][1]
                rate_square = np.einsum('mqc,mc,mq->m', gradient * gradient, weight, weights) / volume
                if term.kind == 'debye':
                    loss = params[:, 0] * rate_square
                elif term.kind == 'lorentz':
                    loss = params[:, 1] / (params[:, 0] * params[:, 0]) * rate_square
                else:
                    loss = rate_square
                if not fields:
                    yield term.kind, chunk, None, loss, None
                    continue
                mean = -weight * np.einsum('mqc,mq->mc', gradient, weights) / volume[:, None]
                stored = None
                if polar:
                    q_gradient = parts[1][1]
                    stored = 0.5 * np.einsum('mqc,mc,mq->m', q_gradient * q_gradient, weight, weights) / volume
                    if term.kind == 'lorentz':
                        stored += 0.5 * rate_square / (params[:, 0] * params[:, 0])
                yield term.kind, chunk, mean, loss, stored

    def polarisation_terms(self, state, degree):
        """Yield (elements (a chunk of a Debye / Lorentz term's), P (m, d)): element means of the term's polarisation
        P = -eps0 delta grad q at the rule of `degree` (the displacement beyond eps0 eps_inf E; Drude terms conduct:
        none)."""
        for term in self.terms:
            if term.kind == 'drude':
                continue
            q = state.q[term.start:term.stop]
            for start in range(0, term.elements.size, POST_CHUNK):
                chunk = term.elements[start:start + POST_CHUNK]
                weight = term.weight[start:start + POST_CHUNK]
                parts, weights = element_rule_values(term.dof_map, (q,), chunk, degree, self.dimensions,
                                                     self.axisymmetric)
                volume = weights.sum(axis=1)
                yield chunk, -weight * np.einsum('mqc,mq->mc', parts[0][1], weights) / volume[:, None]


def transient_poles(dispersion, sigma, dofs, dimensions, axisymmetric, label, fitted=()) -> tuple:
    """(TransientPoles or None, drude (n_elements,) bool) of a core.dielectric_dispersion.ElementDispersion of the
    window and the static conductivity sigma (n_elements, d) (0 off the window): a Debye term of the per-element
    relaxation (debye_relaxation: ValueError for Cole-Cole / Havriliak-Negami), one per Debye / Lorentz row of each
    material region, one Drude term of the elements with drude_tau > 0 and sigma_dc > 0 (their conduction moves into
    it: drude marks them) and one Debye term per relaxation of the fits `fitted` (dispersion_fit.FittedPoles, whose
    parts `dispersion` no longer holds). ValueError for a constant loss eps_dc_loss (no time-domain form) and for an
    active medium (a negative strength or Lorentz damping; no override)."""
    if dispersion.eps_loss is not None and dispersion.eps_loss.any():
        raise ValueError(f'{label}: a frequency-independent dielectric loss (eps_dc_loss) has no time-domain form (no '
                         'finite set of relaxations gives a constant loss at every frequency): turn on fit_dispersion '
                         '(a script: dispersion_fit=) to fit it over a frequency band, or remove it')
    try:
        delta, tau = dispersion.debye_relaxation()   # ValueError: alpha != 0 or beta != 1
    except ValueError as exc:
        raise ValueError(f'{exc}; turn on fit_dispersion (a script: dispersion_fit=) to fit it over a frequency '
                         'band') from None
    if (delta < 0.0).any() or any(row[0] < 0.0 or row[-1] < 0.0 for _, poles in dispersion.poles
                                  for row in (*poles.debye, *poles.lorentz)):
        raise ValueError(f'{label}: {ACTIVE_POLE_TEXT}')
    d = int(dimensions)
    terms = []
    relaxing = np.flatnonzero(delta > 0.0)       # delta is 0 off the active (window) elements
    if relaxing.size:
        terms.append(('debye', relaxing, np.repeat(EPS0 * delta[relaxing, None], d, axis=1), tau[relaxing, None],
                      'relaxation', None))
    for elements, poles in dispersion.poles:
        count = elements.size
        for number, (strength, time) in enumerate(poles.debye, 1):
            if strength > 0.0:
                terms.append(('debye', elements, np.full((count, d), EPS0 * strength), np.full((count, 1), time),
                              f'{poles.label}: Debye pole {number}', None))
        for number, (strength, omega_0, gamma) in enumerate(poles.lorentz, 1):
            if strength > 0.0:
                terms.append(('lorentz', elements, np.full((count, d), EPS0 * strength),
                              np.tile(np.array([[omega_0, gamma]]), (count, 1)),
                              f'{poles.label}: Lorentz pole {number}', None))
    drude = np.zeros(dispersion.n, dtype=bool)
    if dispersion.drude_tau is not None:
        drude = dispersion.active & (dispersion.drude_tau > 0.0) & (sigma > 0.0).any(axis=1)
        carriers = np.flatnonzero(drude)
        if carriers.size:
            terms.append(('drude', carriers, sigma[carriers], dispersion.drude_tau[carriers, None], 'Drude carriers',
                          None))
    for fit in fitted:
        unit = np.repeat(EPS0 * fit.scale[:, None], d, axis=1)
        for number, (strength, time) in enumerate(zip(fit.poles.strength, fit.poles.tau), 1):
            terms.append(('debye', fit.elements, unit * strength, np.broadcast_to(time, (fit.elements.size, 1)),
                          f'{fit.label}: relaxation {number}', (fit.label, float(strength))))
    if not terms:
        return None, drude
    return TransientPoles(dofs, dimensions, axisymmetric, terms), drude


def pole_memory_items(pole_dofs, pole_entries, term_rows, history_points, operator_entries) -> tuple:
    """Host items of TransientPoles (counted from the code above and the solver's use): per pole dof the history
    states (q and current per kept point) and POLE_WORK_VECTORS float64 + POLE_INDEX_VECTORS int64; the block-diagonal
    K and its per-term pieces while stacking (float64 CSR, pole_entries stored entries); the term dof maps (term_rows =
    sum over the terms of the dof map's element rows x n_local, int64; the relaxations of a fit share one map, their
    weights per element and axis count as rows too); per new operator the pole part of the
    coefficient assembled over the window and its reduction (2 float64 CSR of operator_entries)."""
    if not pole_dofs:
        return ()
    return (('dielectric dispersion: pole states (q and current per history point) and step vectors (host float64)',
             float(pole_dofs) * ((2 * history_points + POLE_WORK_VECTORS) * FLOAT64_BYTES
                                 + POLE_INDEX_VECTORS * INT64_BYTES)),
            ('dielectric dispersion: pole stiffness (float64 CSR, block diagonal, and its pieces while stacked), the '
             "terms' dof maps (int64) and one operator's pole part (full and reduced CSR)",
             2.0 * FLOAT64_CSR_ENTRY_BYTES * float(pole_entries) + INT64_BYTES * float(term_rows)
             + 2.0 * FLOAT64_CSR_ENTRY_BYTES * float(operator_entries)))
