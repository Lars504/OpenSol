"""Electrode reactions of electric currents on triangles and tetrahedra (host): the current of an electrode into an
electrolyte limited by the reaction on its surface (secondary current distribution). ReactionKinetics is the law of one
electrode, ElectrodeNewton the nonlinear solve of one physics, ElectrodeReactionMixin the part of
solver_fem.FEMPotentialMixin.

Law. eta = V_m - V - E_eq (metal potential, electrolyte potential at the surface, equilibrium potential); i(eta) is the
current density from the electrode into the electrolyte (> 0 anodic), so sigma dV/dn = i there (n out of the
electrolyte). With f = F / (R T): Butler-Volmer k = i0 (exp(alpha_a f s) - exp(-alpha_c f s)), Tafel one of the two
branches, linear k = i0 (alpha_a + alpha_c) f s; a limiting current density i = k / (1 + |k| / i_lim) and a film
resistance eta = s + R_f i. The activation overpotential s parametrises the curve: i(s), eta(s) and d i / d eta =
i'(s) / (1 + R_f i'(s)) are explicit and all rise with s, whatever the options.

Discretisation. int i(eta) phi_i dS at points of each facet:
- P1: the corners with the weights int phi_i dS (lumped): the reaction term of the matrix is diagonal, so it never
  spoils the sign pattern of the stiffness matrix (no oscillation of i where the overpotential changes fast).
- P2: inner points of a rule with positive weights (4 on an edge, 12 on a face). The corners of a P2 triangle have
  the lumped weight 0, so there is no lumped rule.

Iteration. The discrete energy 1/2 V K V - b V + sum w Phi(V_m - V - E_eq) - sum I V_m, Phi' = i, the second sum over
the electrodes with a prescribed current I, is convex in V and those V_m: one solution. Each round solves with i
linearised at one state s0 per point (not necessarily the values of a finite-element function); the solve gives the
tangent point
(eta_new, i0 + g (eta_new - eta0)). Where the curve is convex the solution lies between the state of that potential and
the state of that current, and the smaller of the two steps is taken when |i| grows: the step is then logarithmic in
the gap instead of one exp(gap) too large. When |i| falls the potential is matched, or, further, the current down to
SHRINK of its last value. Both differ from Newton's step in second order only: the end is quadratic. The second half
of the iteration limit, reached only when this fails, is Newton on V (and V_m) with an exact line search on the energy,
which converges from any start.

Start. One solve with a large surface conductance (START_CONDUCTANCE conductances of the element layer at the
electrode) gives the current distribution i_B limited by the electrolyte alone. The start is the state that carries
lambda i_B, lambda <= 1 from the power balance D - lambda P = sum w i_B eta(lambda i_B) (D the power of the held
voltages, P the ohmic loss of i_B: exact for one straight current path); lambda = 1 with sources or prescribed currents.
So 80 thermal voltages of overpotential need no more rounds than 1, and a tiny i0 never enters an operator alone.

Prescribed current. The total current of the linearised reactions is affine in the unknown V_m: per round one solve
at the present V_m, one with each unknown V_m raised by 1 V, a small dense system and the final solve, all on one
factor.

State. V solves the last linearised system; the current that balances it to round-off is the linearised i0 + g (eta -
eta0): it is what every output reports (off the law by the square of the tolerance). Not converged: the last linear
solve stays, counted and reported as an unconverged solve."""
import math
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np

from ...core.constants import DTYPE, FARADAY, GAS_CONSTANT
from ...core.damped_iteration import DampingSettings
from ...core.fv_diffusion import BCSide
from ...core.iteration_log import IterationStream, active_log
from ...fem.assembly import blocks_csr, scatter_local
from ...fem.assembly3d import _face_basis, face_areas_3d
from ...fem.diffusion import diagonal_csr
from ...fem.elements import edge_geometry
from ...fem.interface_layers import facet_trace_dofs, trace_basis
from ...fem.quadrature import gauss_line
from ...fem.quadrature3d import triangle_face_rule
from ...fem.surface_stiffness import facet_sides
from .contact_layers import facet_nodes
from .electrodes import has_voltage_reference
from .solver import DRIVE_VOLTAGE_PREFIX, HELD_SCALAR_PREFIXES

KINETICS = ('butler_volmer', 'tafel', 'linear')
BRANCHES = ('anodic', 'cathodic')
DRIVES = ('voltage', 'current')
MAX_EXPONENT = 300.0          # exponentials continue linearly beyond it (still convex and rising, no overflow)
START_CONDUCTANCE = 10.0      # surface conductance of the first solve over sigma / h of the facet
WARM_LIMIT = 5.0              # a kept linearisation whose first change exceeds this many thermal voltages is dropped
SHRINK = 0.1                  # smallest factor one round takes |i| down by when it matches the current
FACET_DEGREE = 6              # P2 points (2D + 1 with the ring weight r)
_FLOOR_CURRENT = 1e-12        # smallest |k| / i0 a Tafel branch is inverted at
_LIMIT_SHARE = 0.9            # largest start current density over the limiting one
_MARKER = 1e-200              # Robin h marking the reaction facets: anchors them in the system, adds nothing
_UNREFERENCED = 1e-9          # share of the own conductance below which a common shift of V_m draws no current
_BISECTIONS = 40
_SCALE_BISECTIONS = 25        # of ln lambda over [-100, 0]
_SCALAR_ROUNDS = 100


def _growing(exponent) -> tuple:
    """(exp(x) - 1, its derivative), continued linearly beyond MAX_EXPONENT."""
    kept = np.minimum(exponent, MAX_EXPONENT)
    slope = np.exp(kept)
    return np.expm1(kept) + slope * (exponent - kept), slope


@dataclass(frozen=True)
class ReactionKinetics:
    """The law i(eta) of one electrode (module docstring), parametrised by the activation overpotential s [V]."""
    model: str = 'butler_volmer'          # KINETICS
    exchange_current_density: float = 1.0   # i0 [A/m^2]
    alpha_a: float = 0.5
    alpha_c: float = 0.5
    temperature: float = 298.15           # [K]
    branch: str = 'anodic'                # BRANCHES, of 'tafel'
    limiting_current_density: float = 0.0   # [A/m^2], 0: none
    film_resistance: float = 0.0          # [ohm m^2]

    def __post_init__(self):
        if self.model not in KINETICS:
            raise ValueError(f"kinetics must be one of {', '.join(KINETICS)}, got {self.model!r}")
        if self.branch not in BRANCHES:
            raise ValueError(f"tafel branch must be one of {', '.join(BRANCHES)}, got {self.branch!r}")
        for name in ('exchange_current_density', 'alpha_a', 'alpha_c', 'temperature'):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f'{name} must be finite and > 0, got {value!r}')
        for name in ('limiting_current_density', 'film_resistance'):
            value = float(getattr(self, name))
            if not (math.isfinite(value) and value >= 0.0):
                raise ValueError(f'{name} must be finite and >= 0, got {value!r}')

    @property
    def rates(self) -> tuple:
        """(alpha_a, alpha_c) F / (R T) [1/V]."""
        scale = FARADAY / (GAS_CONSTANT * self.temperature)
        return self.alpha_a * scale, self.alpha_c * scale

    @property
    def rate(self) -> float:
        """The faster of the rates the law uses [1/V]: 1 / rate is the thermal voltage of the stop rule."""
        anodic, cathodic = self.rates
        if self.model == 'tafel':
            return anodic if self.branch == 'anodic' else cathodic
        return max(anodic, cathodic)

    def evaluate(self, activation) -> tuple:
        """(i [A/m^2], d i / d s [S/m^2]) at the activation overpotential s."""
        anodic, cathodic = self.rates
        scale = self.exchange_current_density
        if self.model == 'linear':
            slope = np.full(np.shape(activation), scale * (anodic + cathodic))
            current = slope * activation
        elif self.model == 'tafel':
            sign, rate = (1.0, anodic) if self.branch == 'anodic' else (-1.0, cathodic)
            exponent = sign * rate * activation
            growth = np.exp(np.minimum(exponent, MAX_EXPONENT))
            current = sign * scale * growth * (1.0 + np.maximum(exponent - MAX_EXPONENT, 0.0))
            slope = scale * rate * growth
        else:
            rise, rise_slope = _growing(anodic * activation)
            fall, fall_slope = _growing(-cathodic * activation)
            current = scale * (rise - fall)
            slope = scale * (anodic * rise_slope + cathodic * fall_slope)
        limit = self.limiting_current_density
        if limit > 0.0:
            damping = 1.0 + np.abs(current) / limit
            current, slope = current / damping, slope / damping / damping
        return current, slope

    def overpotential(self, activation, current):
        """eta = s + R_f i."""
        return activation + self.film_resistance * current

    def state_at_current(self, current) -> np.ndarray:
        """The s that carries i (|i| below the limiting current density). A Tafel branch: s = 0 for a current it cannot
        carry (0 or the other sign), at least _FLOOR_CURRENT i0."""
        current = np.asarray(current, dtype=np.float64)
        size = np.abs(current)
        limit = self.limiting_current_density
        if limit > 0.0:
            size = size / np.maximum(1.0 - size / limit, 1e-15)
        ratio = size / self.exchange_current_density
        anodic, cathodic = self.rates
        if self.model == 'linear':
            return np.sign(current) * ratio / (anodic + cathodic)
        if self.model == 'tafel':
            sign, rate = (1.0, anodic) if self.branch == 'anodic' else (-1.0, cathodic)
            return sign * np.log(np.where(sign * current > 0.0, np.maximum(ratio, _FLOOR_CURRENT), 1.0)) / rate
        # exp(p s) - exp(-q s) = ratio, s >= 0: ln(ratio + exp(-q s)) - p s is convex and falling, so Newton converges
        # from the upper bound ln(1 + ratio) / p after one overshoot
        growing = np.where(current >= 0.0, anodic, cathodic)
        decaying = np.where(current >= 0.0, cathodic, anodic)
        state = np.log1p(ratio) / growing
        for _ in range(_SCALAR_ROUNDS):
            decay = np.exp(-decaying * state)
            residual = np.log1p(ratio + np.expm1(-decaying * state)) - growing * state
            step = residual / (decaying * decay / (ratio + decay) + growing)
            state = state + step
            if (np.abs(step) * growing <= 1e-13 * (1.0 + growing * state)).all():
                break
        return np.sign(current) * state

    def state_at_potential(self, overpotential) -> np.ndarray:
        """The s with s + R_f i(s) = eta: a bracketed scalar Newton per point (none without a film)."""
        eta = np.asarray(overpotential, dtype=np.float64)
        film = self.film_resistance
        if film == 0.0:
            return eta.copy()
        low, high = np.minimum(eta, 0.0), np.maximum(eta, 0.0)   # i(0) = 0
        if self.model == 'tafel':   # i(0) = +-i0 (limited): s + R i(s) <= eta at the lower, >= at the upper end
            drop = film * float(np.abs(self.evaluate(np.zeros(1))[0][0]))
            low, high = (low - drop, eta) if self.branch == 'anodic' else (eta, high + drop)
        state = 0.5 * (low + high)
        resolution = 1e-13 * np.maximum(np.abs(eta), 1.0 / self.rate)
        for _ in range(_SCALAR_ROUNDS):
            current, slope = self.evaluate(state)
            residual = state + film * current - eta
            low, high = np.where(residual < 0.0, state, low), np.where(residual > 0.0, state, high)
            newton = state - residual / (1.0 + film * slope)
            # the film carries most of eta: Newton on the logarithm of the current instead (else one thermal voltage a
            # round)
            carried = eta - state
            film_drop = film * current
            logarithmic = (film_drop * carried > 0.0) & (np.abs(film_drop) > np.abs(carried)) & (slope > 0.0)
            safe_drop = np.where(logarithmic, film_drop, 1.0)
            safe_carried = np.where(logarithmic, carried, 1.0)
            proposal = np.where(logarithmic, state - np.log(safe_drop / safe_carried)
                                / (film * slope / safe_drop + 1.0 / safe_carried), newton)
            settled = np.abs(proposal - state) <= resolution   # before the bracket: a rounded step may leave it
            state = np.where(settled | ((proposal > low) & (proposal < high)), proposal, 0.5 * (low + high))
            if settled.all():
                return state
        raise RuntimeError('the overpotential of an electrode reaction with a film resistance was not resolved')


@dataclass(eq=False)
class ElectrodeReaction:
    """One electrode: its kinetics, drive and boundary (add_electrode_reaction), and the results of the last solve
    (whole electrode: rings when axisymmetric, x the mirror factor)."""
    name: str
    kinetics: ReactionKinetics
    drive: str = 'voltage'            # DRIVES: V_m given, or the total current given and V_m solved
    voltage: float = 0.0              # V_m [V] of drive 'voltage'
    target: float = 0.0               # current [flux_unit] into the electrolyte of drive 'current', unfolded
    equilibrium_potential: float = 0.0   # E_eq [V]
    faces: tuple = ()                 # outer faces
    facets: object = None             # int64 mesh facets of the object outlines, None without objects
    body: object = None               # bool per element: the objects themselves, the metal (not solved)
    conditions: dict = field(default_factory=dict)   # outer face -> its marker condition
    outline: object = None            # marker condition of `facets`
    kept: object = None               # int64 facets with an electrolyte element beside them
    rows: slice = field(default_factory=lambda: slice(0, 0))   # its rows of ElectrodeNewton's facet arrays
    factor: float = 1.0               # whole electrode over the drawn weights
    results: dict = field(default_factory=dict)      # RESULT_KEYS of the last solve


# current [flux_unit], electrode voltage [V], area mean overpotential [V], area mean and largest |i| [A/m^2],
# activation loss int i eta dS [W/m | W]
RESULT_KEYS = ('current', 'voltage', 'overpotential', 'mean_current_density', 'max_current_density',
               'activation_loss')


class _FacetDofs:
    """The trace dofs of the reaction facets in the assembly numbering (kept: fem.assembly keeps the pattern per
    object)."""

    def __init__(self, element_dofs, n_dofs):
        self.element_dofs = element_dofs
        self.n_dofs = n_dofs
        self.rows = np.arange(len(element_dofs))


class ElectrodeNewton:
    """The electrode reactions of one FEM potential solver (module docstring). Registers its tangent term as the
    system's extra_operator; `prepare` before each assembly, `solve` instead of the solver's linear solve."""

    def __init__(self, solver, tolerance=1e-6, max_iterations=100):
        system = solver.system
        if system.extra_operator is not None:
            raise RuntimeError(f'{system.label()}: electrode reactions need the extra operator term of the system')
        self.settings = DampingSettings(tolerance, max_iterations)
        self.solver = solver
        self.system = system
        self.reactions = []
        self.n_runs = self.n_iterations = self.last_iterations = self.n_unconverged = 0
        self.last_converged = True
        self.last_warning = None
        self._key = None                # (solved elements, geometry) the facet arrays belong to
        self._index = None              # (k,) reaction of each facet
        self._dofs = None               # (k, n) trace dofs, full numbering
        self._basis = None              # (q, n) of the points; None: the points are the P1 corners
        self._products = None           # (q, n n) phi_i phi_j of the points
        self._weights = None            # (k, q), per radian on (r, z)
        self._beside = self._size = None   # (k,) solved element beside each facet, facet size [m]
        self._primary = None            # (k, 1) surface conductance of the first solve [S/m^2]
        self._activation = None         # (k, q) s0 of the linearisation; None: the first solve's
        self._eta = self._current = self._conductance = None   # eta0, i0, g (k, q)
        self._metal = None              # (reactions,) V_m of the last solve
        self._density = None            # (k, q) current density at the points of the last solve
        self._load = None               # full-numbering reaction load of the last solve
        self._stale = True              # g changed since the last assembly
        self._warm = False
        self._seed = None               # (activation, metal) of another build
        self._facet_dofs = None
        self._stream = None
        self._warned = set()
        system.extra_operator = self._surface_operator

    def add(self, reaction) -> None:
        self.reactions.append(reaction)
        self._key = None
        self.system.operator_dirty = True

    # --- facets and points ----------------------------------------------------------
    def prepare(self, tensor) -> np.ndarray:
        """Before each assembly: the electrode bodies leave the conduction (tensor 0 there, in place), then the facets,
        points and weights of the present solved elements and geometry; raises on what the reactions do not support."""
        solver, system = self.solver, self.system
        label = system.label()
        if solver.infinite is not None:
            raise NotImplementedError(f'{label}: electrode reactions beside an infinite-element layer are not '
                                      'supported (the surface term is not mapped with it); use a BEM exterior or a '
                                      'larger domain')
        if any(condition.sign < 0 for condition, _, _ in solver._periodic):
            raise ValueError(f'{label}: electrode reactions with an antiperiodic condition are not supported: V -> -V '
                             'does not solve the neighbouring cell')
        for reaction in self.reactions:
            if reaction.body is not None:
                tensor[reaction.body] = 0.0
        solved = (np.einsum('mii->mi', tensor) > 0.0).any(axis=1) & system.window_elements
        if self._key is not None and self._key[1] is system.geometry and np.array_equal(self._key[0], solved):
            self._set_primary(tensor)
            return tensor
        same = self._key is not None and np.array_equal(self._key[0], solved)   # a moved mesh keeps its facets
        parts = [self._facets(reaction, solved, label) for reaction in self.reactions]
        facets = np.concatenate([part[0] for part in parts])
        elements = np.concatenate([part[1] for part in parts])
        if np.unique(facets).size != facets.size:
            raise ValueError(f'{label}: two electrode reactions share boundary facets; one boundary has one reaction')
        self._index = np.repeat(np.arange(len(parts)), [len(part[0]) for part in parts])
        start = 0
        for reaction, (kept, _) in zip(self.reactions, parts):
            reaction.kept, reaction.rows = kept, slice(start, start + len(kept))
            start += len(kept)
        self._dofs = facet_trace_dofs(system.full, facets, elements)
        self._refuse_shared(facets, label)
        self._beside = elements
        self._update_points(facets)
        self._set_primary(tensor)
        for reaction in self.reactions:
            if not (self._weights[reaction.rows].sum(axis=1) > 0.0).all():
                raise ValueError(f"{label}: electrode reaction '{reaction.name}' lies on the axis r = 0, which is no "
                                 'surface')
            reaction.factor = solver._ring_scale() * solver._facet_mirror_factor(reaction.kept)
        self._key = (solved, system.geometry)
        self._facet_dofs = None
        if not same:
            if self._metal is None or self._metal.size != len(self.reactions):
                self._metal = np.array([reaction.equilibrium_potential for reaction in self.reactions])
            self._linearise_primary()
        self._stale = True
        return tensor

    def _facets(self, reaction, solved, label) -> tuple:
        """(facets of one reaction with exactly one solved element beside them, that element)."""
        system, solver = self.system, self.solver
        mesh = system.mesh
        entities = system.face_edges if len(solver._axes) == 2 else system.face_faces
        facets = [np.asarray(entities(face), dtype=np.int64) for face in reaction.faces]
        if reaction.facets is not None:
            facets.append(reaction.facets)
        facets = np.unique(np.concatenate(facets))
        what = f"{label}: electrode reaction '{reaction.name}'"
        sides = facet_sides(mesh, facets)
        beside = (sides >= 0) & solved[np.maximum(sides, 0)]
        if ((sides >= 0) & solver._held_elements()[np.maximum(sides, 0)]).any():
            raise ValueError(f'{what} lies on the surface of a terminal, where the potential is held: select the '
                             'electrode in one of the two')
        count = beside.sum(axis=1)
        if (count == 2).any():
            raise ValueError(f'{what}: {int((count == 2).sum()):,} of its facets have the solved electrolyte on both '
                             'sides; an electrode surface has it on one (an object is taken as the solid electrode '
                             'body, a line or sheet has none)')
        facets, sides, beside = facets[count == 1], sides[count == 1], beside[count == 1]
        if not facets.size:
            raise ValueError(f'{what} touches no conducting element of the window: the electrolyte beside it needs '
                             'sigma_dc > 0 (an object is the electrode, not the electrolyte)')
        if solver.mirror_faces:
            points = mesh.points[facet_nodes(mesh, facets)]
            planes, tolerance = solver._window_planes()
            for mirror, axis, plane in planes:
                if (np.abs(points[..., axis] - plane) <= tolerance).all(axis=1).any():
                    raise ValueError(f"{what} lies in the model mirror plane '{mirror}': no current crosses a mirror "
                                     'plane; move the electrode or remove the mirror')
        return facets, np.where(beside[:, 0], sides[:, 0], sides[:, 1])

    def _refuse_shared(self, facets, label) -> None:
        """ValueError when another condition or a tied electrode sits on a reaction facet."""
        system = self.system
        own = {id(condition) for reaction in self.reactions for condition in self._markers(reaction)}
        conditions = (system._all_edge_conditions() if len(self.solver._axes) == 2 else system._all_face_conditions())
        for entities, condition, _ in conditions:
            if id(condition) in own or (condition.kind == 'neumann' and not np.any(condition.value)):
                continue
            shared = np.isin(facets, entities)
            if shared.any():
                name = self.reactions[self._index[np.argmax(shared)]].name
                raise ValueError(f"{label}: electrode reaction '{name}' shares boundary facets with another boundary "
                                 'condition (a voltage or a prescribed current): an electrode takes one of them')
        for entry in self.solver._electrodes.entries:
            shared = np.isin(self._dofs, entry.dofs).all(axis=1)
            if shared.any():
                name = self.reactions[self._index[np.argmax(shared)]].name
                raise ValueError(f"{label}: electrode reaction '{name}' lies on the electrode '{entry.region.name}' "
                                 f'(drive {entry.region.drive}): the reaction has its own drive, select the boundary '
                                 'once')

    @staticmethod
    def _markers(reaction) -> list:
        return [*reaction.conditions.values(), *(() if reaction.outline is None else (reaction.outline,))]

    def _set_primary(self, tensor) -> None:
        """The surface conductance of the first solve at the present sigma."""
        sigma = np.einsum('mii->mi', tensor[self._beside]).max(axis=1)
        self._primary = (START_CONDUCTANCE * sigma / self._size)[:, None]

    def _update_points(self, facets) -> None:
        """Basis values and weights of the points of the facets (P1: lumped onto the corners) and the facet sizes."""
        system, geometry = self.system, self.system.geometry
        linear = system.order == 1
        if len(self.solver._axes) == 3:
            areas = face_areas_3d(geometry, facets)
            size = np.sqrt(2.0 * areas)
            if linear:
                basis, weights = None, np.repeat(areas[:, None] / 3.0, 3, axis=1)
            else:
                barycentric, rule = triangle_face_rule(FACET_DEGREE)
                basis, weights = _face_basis(2, barycentric), areas[:, None] * rule
        else:
            ring = int(system.axisymmetric)
            t, rule = gauss_line((2 if linear else FACET_DEGREE) + ring)
            points, lengths, _ = edge_geometry(geometry, facets, t, system.geometry_order)
            weights = rule * lengths
            size = weights.sum(axis=1)
            if ring:
                weights = weights * points[..., 0]
            basis = trace_basis(system.order, np.asarray(t))[0]
            if linear:
                basis, weights = None, weights @ basis
        self._weights, self._basis, self._size = weights, basis, size
        self._products = None if basis is None else (basis[:, :, None] * basis[:, None, :]).reshape(len(basis), -1)

    def _at_points(self, values) -> np.ndarray:
        """(k, q) values at the points of a full-numbering vector."""
        local = values[self._dofs]
        return local if self._basis is None else local @ self._basis.T

    # --- linearisation ----------------------------------------------------------------
    def _linearise(self, activation) -> None:
        """i0, g and eta0 at the states `activation` of the points."""
        current, conductance, eta = np.empty_like(activation), np.empty_like(activation), np.empty_like(activation)
        for reaction in self.reactions:
            rows, kinetics = reaction.rows, reaction.kinetics
            state = activation[rows]
            current[rows], slope = kinetics.evaluate(state)
            conductance[rows] = slope / (1.0 + kinetics.film_resistance * slope)
            eta[rows] = kinetics.overpotential(state, current[rows])
        if not (np.isfinite(current).all() and np.isfinite(conductance).all()):
            raise FloatingPointError(f'{self.system.label()}: the current density of an electrode reaction is not '
                                     'finite')
        self._activation, self._current, self._conductance, self._eta = activation, current, conductance, eta
        self._stale = True

    def _linearise_primary(self) -> None:
        """The first solve: a large ohmic surface conductance in place of the reactions."""
        self._activation, self._warm = None, False
        self._current = np.zeros(self._weights.shape)
        self._eta = np.zeros(self._weights.shape)
        self._conductance = np.broadcast_to(self._primary, self._weights.shape).copy()
        self._stale = True

    def _each(self, method, values) -> np.ndarray:
        """kinetics.<method>(values) of every reaction on its rows."""
        result = np.empty_like(values)
        for reaction in self.reactions:
            result[reaction.rows] = getattr(reaction.kinetics, method)(values[reaction.rows])
        return result

    def _currents_at(self, eta) -> np.ndarray:
        """The law i(eta) at the points."""
        activation = self._each('state_at_potential', eta)
        result = np.empty_like(eta)
        for reaction in self.reactions:
            result[reaction.rows] = reaction.kinetics.evaluate(activation[reaction.rows])[0]
        return result

    def _totals(self, density) -> np.ndarray:
        """(reactions,) sum w density: the drawn electrode totals (per radian on (r, z))."""
        return np.bincount(self._index, weights=(self._weights * density).sum(axis=1), minlength=len(self.reactions))

    def _linear_current(self, eta) -> np.ndarray:
        return self._current + self._conductance * (eta - self._eta)

    # --- linear solves ------------------------------------------------------------------
    def _surface_operator(self, elements, element_dofs, n_dofs, tensor):
        """FEMDiffusionSystemCommon.extra_operator: sum w g phi_i phi_j."""
        numbering = np.full(self.system.values.size, -1, dtype=np.int64)
        numbering[self.system.full.element_dofs[elements]] = element_dofs
        local = numbering[self._dofs]
        if (local < 0).any():
            raise RuntimeError(f'{self.system.label()}: an electrode facet is not in the assembly')
        weighted = self._weights * self._conductance
        self._stale = False
        if self._basis is None:
            return diagonal_csr(scatter_local(n_dofs, local, weighted))
        kept = self._facet_dofs
        if kept is None or kept.n_dofs != n_dofs or not np.array_equal(kept.element_dofs, local):
            kept = self._facet_dofs = _FacetDofs(local, n_dofs)
        n_local = local.shape[1]
        return blocks_csr(kept, kept.rows, (weighted @ self._products).reshape(len(local), n_local, n_local))

    def _solve_at(self, metal) -> np.ndarray:
        """One solve on the present factor with the metal potentials `metal`; returns eta at the points."""
        offset = metal - np.array([reaction.equilibrium_potential for reaction in self.reactions])
        offset = offset[self._index][:, None]
        local = self._weights * self._linear_current(offset)
        if self._basis is not None:
            local = local @ self._basis
        self._load = scatter_local(self.system.values.size, self._dofs, local)
        self.solver._linear_solve(self._load)
        return offset - self._at_points(self.system.values)

    def _solve_round(self) -> np.ndarray:
        """Solve at the present linearisation, the unknown metal potentials included; returns eta at the points."""
        if self.system.operator_dirty:
            self.solver.rebuild_operator()
        elif self._stale:
            self.solver._assemble(self.solver._tensor)
        self.n_iterations += 1
        eta = self._solve_at(self._metal)
        driven = np.array([reaction.drive == 'current' for reaction in self.reactions])
        if driven.any():
            targets = np.array([reaction.target / reaction.factor for reaction in self.reactions])[driven]
            base = self._totals(self._linear_current(eta))[driven]
            response = np.empty((base.size, base.size))
            for column, index in enumerate(np.flatnonzero(driven)):
                raised = self._metal.copy()
                raised[index] += 1.0
                response[:, column] = self._totals(self._linear_current(self._solve_at(raised)))[driven] - base
            if self._activation is None:
                self._check_response(response, self._totals(self._conductance)[driven])
            metal = self._metal.copy()
            metal[driven] += np.linalg.solve(response, targets - base)
            self._metal = metal
            eta = self._solve_at(metal)
        if not np.isfinite(eta).all():
            raise FloatingPointError(f'{self.system.label()}: the solve of the electrode reactions gave a non-finite '
                                     'potential')
        return eta

    def _check_response(self, response, own) -> None:
        """ValueError when a common shift of prescribed-current electrodes draws no current: a region of electrolyte
        without a potential reference."""
        scale = np.sqrt(np.outer(own, own))
        if np.linalg.eigvalsh(0.5 * (response + response.T) / scale)[0] < _UNREFERENCED:
            names = ', '.join(reaction.name for reaction in self.reactions if reaction.drive == 'current')
            raise ValueError(f'{self.system.label()}: a connected region of the electrolyte touches only electrodes '
                             f'with a prescribed current ({names}): their potentials are undetermined. Give one '
                             'electrode of each region a voltage')

    def _check_solvable(self) -> None:
        """ValueError before the first solve: no potential reference but prescribed currents, or a prescribed current
        the kinetics cannot carry; a marker condition re-set by a later feature."""
        system, solver = self.system, self.solver
        label = system.label()
        outline = {id(entry[1]) for entry in solver._outline_conditions()}
        for reaction in self.reactions:
            for face, condition in reaction.conditions.items():
                if system.face_conditions[face][0] is not condition:
                    raise ValueError(f"{label}: outer face {face} of electrode reaction '{reaction.name}' was re-set "
                                     'by a later feature: an electrode face takes no other condition')
            if reaction.outline is not None and id(reaction.outline) not in outline:
                raise RuntimeError(f"{label}: the outline condition of electrode reaction '{reaction.name}' was lost")
            if reaction.drive != 'current':
                continue
            kinetics, area = reaction.kinetics, float(self._weights[reaction.rows].sum()) * reaction.factor
            limit = kinetics.limiting_current_density
            if limit > 0.0 and abs(reaction.target) >= limit * area:
                raise ValueError(f"{label}: electrode reaction '{reaction.name}' cannot carry {reaction.target:.6g} "
                                 f'{solver.flux_unit}: its limiting current is {limit * area:.6g} {solver.flux_unit}')
            if kinetics.model == 'tafel' and not reaction.target * (1.0 if kinetics.branch == 'anodic' else -1.0) > 0.0:
                raise ValueError(f"{label}: electrode reaction '{reaction.name}': the {kinetics.branch} Tafel branch "
                                 f"carries only current {'into' if kinetics.branch == 'anodic' else 'out of'} the "
                                 f'electrolyte, not {reaction.target:.6g} {solver.flux_unit}')
        if any(reaction.drive == 'voltage' for reaction in self.reactions):
            return
        own = {id(condition) for reaction in self.reactions for condition in self._markers(reaction)}
        others = SimpleNamespace(
            held=system.held, fixed_dofs=system.fixed_dofs, loss_coefficient=system.loss_coefficient,
            exterior=system.exterior, periodic=system.periodic,
            face_conditions={face: entry for face, entry in system.face_conditions.items() if id(entry[0]) not in own})
        if not has_voltage_reference(others, [entry for entry in solver._outline_conditions()
                                              if id(entry[1]) not in own]):
            raise ValueError(f'{label}: every electrode has a prescribed current, so the potential is undetermined: '
                             'give one electrode a voltage')

    # --- start and steps ------------------------------------------------------------------
    def _cold_start(self) -> None:
        """The state of the points from the current distribution of the electrolyte alone (module docstring,
        "Start")."""
        if self._activation is not None:
            self._linearise_primary()
        eta = self._solve_round()
        current = self._conductance * eta
        share = 1.0
        if all(reaction.drive == 'voltage' for reaction in self.reactions) and not self._other_loads():
            share = self._carried_share(current, eta)
        self._linearise(self._each('state_at_current', self._bounded(share * current)))

    def _bounded(self, current) -> np.ndarray:
        """`current` kept below _LIMIT_SHARE of the limiting current densities."""
        current = current.copy()
        for reaction in self.reactions:
            limit = reaction.kinetics.limiting_current_density
            if limit > 0.0:
                np.clip(current[reaction.rows], -_LIMIT_SHARE * limit, _LIMIT_SHARE * limit,
                        out=current[reaction.rows])
        return current

    def _system_ids(self) -> np.ndarray:
        """Full ids of the assembly dofs."""
        return self.system._full_ids(np.arange(self.system._matrix.shape[0]))

    def _other_loads(self) -> bool:
        """Whether anything but voltages and the reactions drives the last solve (sources, currents, EMFs)."""
        load = self._load[self._system_ids()]
        other = np.abs(self.system._load - load).max()
        return bool(other > 1e-9 * np.abs(load).max())

    def _carried_share(self, current, eta) -> float:
        """lambda in (0, 1] with D - lambda P = sum w i_B eta(lambda i_B) for the currents i_B of the first solve."""
        surface = float((self._weights * current * eta).sum())
        potential = self.system.values[self._system_ids()]
        level = float(np.mean(self._at_points(self.system.values)))   # V - const: the ohmic loss without cancellation
        potential = potential - level
        total = float(potential @ (self.system._matrix @ potential))
        at_points = self._at_points(self.system.values) - level
        ohmic = max(total - float((self._weights * self._conductance * at_points ** 2).sum()), 0.0)
        power = ohmic + surface
        if not power > 0.0:
            return 1.0

        def excess(share):
            carried = self._bounded(share * current)
            activation = self._each('state_at_current', carried)
            film = np.empty_like(carried)
            for reaction in self.reactions:
                film[reaction.rows] = reaction.kinetics.overpotential(activation[reaction.rows],
                                                                      carried[reaction.rows])
            return power - share * ohmic - float((self._weights * current * film).sum())

        if excess(1.0) >= 0.0:
            return 1.0
        low, high = -100.0, 0.0
        for _ in range(_SCALE_BISECTIONS):
            middle = 0.5 * (low + high)
            if excess(math.exp(middle)) >= 0.0:
                low = middle
            else:
                high = middle
        return math.exp(0.5 * (low + high))

    def _advanced(self, eta) -> np.ndarray:
        """The next state of the points for the solved overpotential `eta` (module docstring, "Iteration")."""
        result = np.empty_like(eta)
        tangent = self._linear_current(eta)
        for reaction in self.reactions:
            rows, kinetics = reaction.rows, reaction.kinetics
            state, current, target = self._activation[rows], self._current[rows], tangent[rows]
            matched = kinetics.state_at_potential(eta[rows])
            reached, _ = kinetics.evaluate(matched)
            outgrown = np.abs(reached - current) > np.abs(target - current)
            falling = ~outgrown & (target * current > 0.0) & (np.abs(target) < np.abs(current))
            wanted = np.where(outgrown, target, current)
            wanted = np.where(falling, np.sign(current) * np.maximum(np.abs(target), SHRINK * np.abs(current)), wanted)
            carried = kinetics.state_at_current(wanted)
            between = np.clip(carried, np.minimum(state, matched), np.maximum(state, matched))
            further = np.where(target > current, np.maximum(carried, matched), np.minimum(carried, matched))
            result[rows] = np.where(outgrown, between, np.where(falling, further, matched))
        return result

    def _line_search(self, difference, metal_change, update) -> float:
        """Step in (0, 1] minimising the energy along the full-numbering `difference` of V, `metal_change` of V_m
        (`update` of eta at the points) from the linearisation point: the root of its derivative, which rises with the
        step."""
        assembled = difference[self._system_ids()]
        at_points = metal_change[self._index][:, None] - update
        weights = self._weights
        quadratic = (float(assembled @ (self.system._matrix @ assembled))
                     - float((weights * self._conductance * at_points ** 2).sum()))
        weighted = weights * update
        solved = float((weighted * (self._current + self._conductance * update)).sum())

        def derivative(step):
            return float((weighted * self._currents_at(self._eta + step * update)).sum()) - solved \
                - (1.0 - step) * quadratic

        if derivative(1.0) <= 0.0:
            return 1.0
        low, high = 0.0, 1.0
        for _ in range(_BISECTIONS):
            middle = 0.5 * (low + high)
            if derivative(middle) <= 0.0:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)

    def _linearise_at(self, values, metal) -> None:
        """Linearise at the potential `values` (full numbering) and metal potentials `metal`."""
        offset = metal - np.array([reaction.equilibrium_potential for reaction in self.reactions])
        self._linearise(self._each('state_at_potential', offset[self._index][:, None] - self._at_points(values)))

    # --- solve ----------------------------------------------------------------------------
    def solve(self) -> None:
        """Solve to reaction_tolerance; the system then holds V, the reactions their results."""
        system, settings = self.system, self.settings
        if system.operator_dirty:   # new facets / points before anything reads them
            self.solver.rebuild_operator()
        self._check_solvable()
        for index, reaction in enumerate(self.reactions):
            if reaction.drive == 'voltage':
                self._metal[index] = reaction.voltage
        self._take_seed()
        rates = np.array([reaction.kinetics.rate for reaction in self.reactions])[self._index][:, None]
        log = active_log()
        self.n_runs += 1
        self.last_converged = False
        limit = int(settings.max_iterations)
        point_rounds = max(limit // 2, 1)
        if not self._warm:
            self._cold_start()
        eta = state = None
        change = math.nan
        for iteration in range(1, limit + 1):
            if eta is not None:
                if iteration == 2 and self._warm and change > WARM_LIMIT:
                    self._cold_start()
                elif iteration <= point_rounds:
                    self._linearise(self._advanced(eta))
                elif state is None:   # Newton on V itself from the last solution
                    state = system.values.copy(), self._metal.copy()
                    self._linearise_at(*state)
                else:
                    difference, metal_change = system.values - state[0], self._metal - state[1]
                    step = self._line_search(difference, metal_change, eta - self._eta)
                    state = state[0] + step * difference, state[1] + step * metal_change
                    self._linearise_at(*state)
            eta = self._solve_round()
            change = float((np.abs(eta - self._eta) * rates).max())
            self.last_iterations = iteration
            if log is not None:
                log.add(self._iteration_stream(), iteration, change)
            if change <= settings.tolerance:
                self.last_converged = True
                break
        self._warm = self.last_converged
        self._publish(eta)
        if not self.last_converged:
            self.n_unconverged += 1
            self.last_warning = (
                f'{system.label()}: the solve of the electrode reactions did not converge in {self.last_iterations} '
                f'rounds (last change {change:.2e} of the thermal voltage R T / (alpha F), tolerance '
                f'{settings.tolerance:.1e}): the potential and electrode currents shown do NOT satisfy the kinetics. '
                'Raise reaction_max_iterations, or reaction_tolerance if the change stalls near the accuracy of the '
                'linear solver')
        reach = float((np.abs(self._activation) * rates).max())
        if reach >= MAX_EXPONENT and 'exponent' not in self._warned:
            self._warned.add('exponent')
            self.solver.runtime_warnings.append(
                f"{self.solver.spec.label} '{self.solver.name}': an electrode overpotential reaches {reach:.3g} R T / "
                f'(alpha F); the exponential of its kinetics continues linearly beyond {MAX_EXPONENT:g} (check the '
                'voltages and equilibrium potentials)')

    def _iteration_stream(self):
        if self._stream is None:
            name = self.solver.name
            self._stream = IterationStream(
                f'{name}/nonlinear', name, 'solving the electrode reactions (overpotential and current)',
                'Newton iteration', 'largest overpotential update (thermal voltages R T / (alpha F))',
                tolerance=self.settings.tolerance, solve_label='nonlinear solve')
        return self._stream

    # --- results and state --------------------------------------------------------------------
    def _publish(self, eta) -> None:
        """The results of every reaction from the linearised current, and V_m on the dofs inside the electrode
        bodies (no solved element holds them)."""
        density = self._linear_current(eta)
        for index, reaction in enumerate(self.reactions):
            rows = reaction.rows
            weights, current, area = self._weights[rows], density[rows], float(self._weights[rows].sum())
            reaction.results = dict(zip(RESULT_KEYS, (
                float((weights * current).sum()) * reaction.factor, float(self._metal[index]),
                float((weights * eta[rows]).sum()) / area, float((weights * current).sum()) / area,
                float(np.abs(current).max()), float((weights * current * eta[rows]).sum()) * reaction.factor)))
        self._density = density
        full = self.system.full.element_dofs
        solved = np.unique(full[self._key[0]])
        for index, reaction in enumerate(self.reactions):
            if reaction.body is not None:
                self.system.values[np.setdiff1d(full[reaction.body], solved)] = self._metal[index]

    def write_bodies(self, potential, xp) -> None:
        """V_m on the elements of the electrode bodies of a per-element potential array (run backend)."""
        for reaction in self.reactions:
            if reaction.body is not None and reaction.results:
                potential[xp.asarray(reaction.body)] = DTYPE(reaction.results['voltage'])

    def profile(self, reaction) -> tuple:
        """(facet centres (k, d) [m], mean current density into the electrolyte per facet (k,) [A/m^2]) of the last
        solve."""
        if self._density is None:
            raise RuntimeError(f"{self.system.label()}: the current density of '{reaction.name}' needs a solve first")
        mesh, rows = self.system.geometry, reaction.rows
        weights = self._weights[rows]
        return (mesh.points[facet_nodes(self.system.mesh, reaction.kept)].mean(axis=1),
                (weights * self._density[rows]).sum(axis=1) / weights.sum(axis=1))

    def indicator_conditions(self) -> dict:
        """{marker condition id: (h, external)} per mesh facet of the reactions linearised at the facet means of the
        last solve, for the error indicator: h (external - V) is the mean current density of the facet."""
        weights = self._weights / self._weights.sum(axis=1, keepdims=True)
        current = (weights * self._density).sum(axis=1)
        potential = (weights * self._at_points(self.system.values)).sum(axis=1)
        conductance = (weights * self._conductance).sum(axis=1)
        conductance = np.maximum(conductance, 1e-9 * np.abs(current) + 1e-30)
        mesh = self.system.mesh
        n_facets = mesh.n_edges if len(self.solver._axes) == 2 else mesh.n_faces
        result = {}
        for reaction in self.reactions:
            h, external = np.zeros(n_facets), np.zeros(n_facets)
            h[reaction.kept] = conductance[reaction.rows]
            external[reaction.kept] = (potential + current / conductance)[reaction.rows]
            result.update({id(condition): (h, external) for condition in self._markers(reaction)})
        return result

    def warm_state(self) -> dict:
        """What another build's `seed` takes ({} before a converged solve)."""
        if not self._warm or self._activation is None:
            return {}
        return {'electrode_activation': self._activation.copy(), 'electrode_voltages': self._metal.copy()}

    def seed(self, fields) -> None:
        """Start the next solve from another build's warm_state."""
        if 'electrode_activation' in fields:
            self._seed = np.array(fields['electrode_activation']), np.array(fields['electrode_voltages'])

    def _take_seed(self) -> None:
        if self._seed is None:
            return
        activation, metal = self._seed
        self._seed = None
        if activation.shape != self._weights.shape or metal.size != len(self.reactions):
            return   # another electrode layout: the cold start
        for index, reaction in enumerate(self.reactions):
            if reaction.drive == 'current':
                self._metal[index] = metal[index]
        self._linearise(activation)
        self._warm = True

    def solution_state(self) -> dict:
        return {'results': [dict(reaction.results) for reaction in self.reactions],
                'density': None if self._density is None else self._density.copy()}

    def restore_solution(self, state) -> None:
        for reaction, results in zip(self.reactions, state['results']):
            reaction.results = dict(results)
        self._density = None if state['density'] is None else state['density'].copy()

    def work_counters(self) -> dict:
        """The counter names of core.damped_iteration (the first solve of a cold start included)."""
        return {'nonlinear_runs': self.n_runs, 'nonlinear_iterations': self.n_iterations,
                'nonlinear_unconverged': self.n_unconverged}


# <prefix><feature> scalar outputs beside current_<feature>: prefix -> RESULT_KEYS entry
REACTION_SCALAR_PREFIXES = {'overpotential_': 'overpotential', 'mean_current_density_': 'mean_current_density',
                            'max_current_density_': 'max_current_density', 'activation_loss_': 'activation_loss'}


class ElectrodeReactionMixin:
    """Electrode reactions of FEMPotentialMixin (electric currents, both element meshes)."""

    electrode_newton = None               # ElectrodeNewton of the reactions, None without
    _reaction_settings = (1e-6, 100)      # reaction_tolerance, reaction_max_iterations

    def set_reaction_iteration(self, tolerance, max_iterations) -> None:
        """The iteration settings of the electrode reactions (before the first add_electrode_reaction)."""
        if self.electrode_newton is not None:
            raise RuntimeError(f"{self.spec.label} '{self.name}': set the reaction iteration before the reactions")
        self._reaction_settings = (tolerance, max_iterations)

    def add_electrode_reaction(self, reaction):
        """An electrode whose current into the electrolyte follows reaction.kinetics: outer faces reaction.faces and /
        or the outline `facets` of solid electrode objects (`body`, their elements, which leave the solve: no
        conduction, V = V_m, E = J = 0). Returns the ElectrodeReaction (results: electrode_results)."""
        label = f"{self.spec.label} '{self.name}': electrode reaction '{reaction.name}'"
        if self.kind != 'currents':
            raise ValueError(f'{label} needs electric currents')
        if reaction.drive not in DRIVES:
            raise ValueError(f"{label}: drive must be one of {', '.join(DRIVES)}, got {reaction.drive!r}")
        self._check_electrode_values(reaction, label)
        if self.field_law_newton is not None:
            raise NotImplementedError(f'{label} beside a material whose sigma_dc depends on the field is not supported '
                                      '(two nested nonlinear solves)')
        if not reaction.faces and reaction.facets is None:
            raise ValueError(f'{label} selects no boundary')
        taken = [face for face in reaction.faces if self.bcs[face].kind != 'neumann' or (self.bcs[face].value or 0.0)]
        if taken:
            raise ValueError(f"{label}: outer face {', '.join(taken)} already has a condition; an electrode takes one")
        if self.electrode_newton is None:
            self.electrode_newton = ElectrodeNewton(self, *self._reaction_settings)
        if any(kept.name == reaction.name for kept in self.electrode_newton.reactions):
            raise ValueError(f'{label}: an electrode reaction of that name exists')
        marker = BCSide('robin', h=_MARKER, external=0.0)
        for face in reaction.faces:
            self.set_face_bc(face, marker)
            reaction.conditions[face] = self.system.face_conditions[face][0]
        if reaction.facets is not None:
            add = self.add_edge_condition if len(self._axes) == 2 else self.add_surface_condition
            reaction.outline = self._outline_conditions()[add(reaction.facets, marker)][1]
        if reaction.body is not None:
            reaction.body = self.element_mask(reaction.body).copy()
        self.electrode_newton.add(reaction)
        self._source_dirty = True
        return reaction

    def set_electrode_values(self, reaction, voltage, target, equilibrium_potential) -> None:
        """New voltage / target current / equilibrium potential of a reaction (a reused sweep build): solved again
        from the last linearisation."""
        reaction.voltage, reaction.target = voltage, target
        reaction.equilibrium_potential = equilibrium_potential
        self._check_electrode_values(reaction, f"{self.spec.label} '{self.name}': electrode reaction '{reaction.name}'")
        self._source_dirty = True

    @staticmethod
    def _check_electrode_values(reaction, label) -> None:
        for name in ('voltage', 'target', 'equilibrium_potential'):
            value = float(getattr(reaction, name))
            if not math.isfinite(value):
                raise ValueError(f'{label}: {name} must be finite, got {value!r}')
            setattr(reaction, name, value)

    def _electrode_scalars(self) -> dict:
        """current_<name>, REACTION_SCALAR_PREFIXES and, of a prescribed current, voltage_<name> of every reaction."""
        scalars = {}
        for reaction in () if self.electrode_newton is None else self.electrode_newton.reactions:
            results = self.electrode_results(reaction)
            scalars[f'{HELD_SCALAR_PREFIXES[self.kind]}{reaction.name}'] = results['current']
            if reaction.drive == 'current':
                scalars[f'{DRIVE_VOLTAGE_PREFIX}{reaction.name}'] = results['voltage']
            scalars.update({f'{prefix}{reaction.name}': results[key]
                            for prefix, key in REACTION_SCALAR_PREFIXES.items()})
        return scalars

    @contextmanager
    def _linearised_reactions(self):
        """Within it the marker conditions of the electrodes carry the linearised current density of the last
        solve as Robin conditions, for readers of the system's conditions (the error indicator)."""
        if self.electrode_newton is None or self.electrode_newton._density is None:
            yield
            return
        system = self.system
        linearised = self.electrode_newton.indicator_conditions()
        faces = dict(system.face_conditions)
        outline_entries = self._outline_conditions()
        outlines = [entry[1] for entry in outline_entries]

        def carried(condition):
            if id(condition) not in linearised:
                return condition
            h, external = linearised[id(condition)]
            return replace(condition, h=h, external=external)

        try:
            for face, (condition, sequence) in faces.items():
                system.face_conditions[face] = (carried(condition), sequence)
            for entry in outline_entries:
                entry[1] = carried(entry[1])
            yield
        finally:
            system.face_conditions.update(faces)
            for entry, condition in zip(outline_entries, outlines):
                entry[1] = condition

    def electrode_results(self, reaction) -> dict:
        """RESULT_KEYS of the last solve."""
        if not reaction.results:
            raise RuntimeError(f"{self.spec.label} '{self.name}': electrode reaction '{reaction.name}' needs a solve "
                               'first')
        return dict(reaction.results)

    def electrode_profile(self, name) -> tuple:
        """(facet centres (k, d) [m], current density into the electrolyte per facet (k,) [A/m^2]) of the electrode
        reaction `name` at the last solve."""
        for reaction in () if self.electrode_newton is None else self.electrode_newton.reactions:
            if reaction.name == name:
                return self.electrode_newton.profile(reaction)
        raise KeyError(f"{self.spec.label} '{self.name}' has no electrode reaction '{name}'")
