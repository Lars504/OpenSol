"""WallInTime: the vibrating solid under a flat film in a run in time. Its vibration modes (both partners) move together
with the film of nonlinear.py in one implicit step; SolidInTime: the modes, loads and given displacements of a
solid_mechanics solver; SolidHistory: the record of its swing. Host numpy."""
# Notation of nonlinear.py and wall_flow.py: h = d + eta at any height, V = v0 + grad phi, m(h) = rho_s h, a_j the real
# amplitudes of the shapes U_j of the solid (small), v = a_t, u_t = sum v_j U_j its velocity, B_s, C, Ma, Ka of
# linear.py "Moving wall", G and W of wall_flow.py. The flow is one against the wall, all of which is the one term int m
# V . u_t dA:
#   rho eta_t + B_s v = -div[m (V - u_t)] + G^H a,
#   rho phi_t = -(nonlinear.py) + m'(h) V . u_t - C a - Gamma rho (phi - P v),
#   d/dt [Ma v + B_s^T phi + int m U . V dA] + W v = -C^T eta - Ka a - G phi - M z - Gamma B_s^T (phi - P v) + F(t).
# Its linear part is B_f and E of the joint modes, so these are not added. P: potential nearest to a film that goes
# along (linear.add_flow_damping: friction against the wall). Left out: products of strain and wave (a / radius),
# changes of rho w_t^2 with eta (eta / thickness of the solid).
#
# Energy E + v^T Ma v / 2 + a^T Ka a / 2 + a^T C^T eta + a^T G phi: the first line times phi_t less the second times
# eta_t plus the third times v. The step is that of nonlinear.py with s = (a1 - a0) / span, v1 = 2 s - v0 and
#   m1 V1 - m0 V0 = mbar grad(phi1 - phi0) + (m1 - m0) (v0 + grad p),
# which closes this energy to the tolerance of the iteration at any step length and wave height; W does no work.
# The k unknowns s are a dense border of the film's matrix A: k more back substitutions with each new factor, then one
# small matrix D - c A^-1 b. As in nonlinear.py a kept matrix changes the number of rounds, not the result.
# Joint modes keep their shapes; every frequency f becomes atan(pi f a) / (pi a) (a: step).
#
# Loss. A loss factor (Ka (1 + j eta), L = Im) at every frequency has no form in time: it would act before its cause.
# Here every mode j has a spring beside its own that a dashpot lets go at the rate w_j of the bare mode: z' = v - w_j z,
# force M z, energy z^T M z / 2, loss z^T M w z, and Ka gives up M / 2. At x = w / w_j a mode then has the stiffness K +
# L (x^2 - 1) / (x^2 + 1) and the loss L 2 x / (1 + x^2): eta to (x - 1)^2 / 2 for joint modes beside it, and a shift of
# (x - 1) / 2 line widths, the same for both partners (a dashpot alone would have eta x). Between modes M_ij = 2 L_ij 2
# sqrt(w_i w_j) / (w_i + w_j), with which the loss is never negative.
#
# Vortices that move. v0 changes with their places x_i while h and phi stay, as in nonlinear.py; the third line then
# holds Ma v + Q with Q_j = int m U_j . v0 dA: the wall gets -dQ_j/dt, and a jump of Q where a vortex is born, leaves or
# meets another. A disk that turns about its axis has Q = L_z of the flow. v0 at the quadrature points would give Q with
# an error that jumps wherever a vortex enters another element, and every jump would push the solid (more than a swing
# of 1 pm holds). So with D = rho_s d of the film for which v0 is made and chi_j of the adjoint problem
#   int (1/D) grad chi_j . grad w dA = int (m/D) (z x U_j) . grad w dA,   on the edge lines like psi of vortex_flow.py:
#   Q_j = kappa sum_i n_i chi_j(x_i) + sum_h Gamma_h chi_j(hole h),
# as in vortex_signal.py: smooth in the places, also through births, pairs and vortices that leave. Within a step m
# changes and v0 does not: there the quadrature serves, and the next jump makes good what it was wrong by, so nothing
# adds up. G and W stay with the quadrature: errors of about 1 % and 0.1 % of their own, times a. The film sees the
# wall pass: against the wall (its friction, its pins, its release speed) a vortex and the liquid move with u_t less
# (vortex_drift.FilmNow).
# The work of this exchange, v . dQ, is that of the vortices on their way (ledger `work` of vortex_motion.py), to the
# accuracy of that ledger; here it counts as work done by moving rest states.
#
# Heat (heating.py). b_j [kg/m^2] with int b_j w dA = B_s,j for every w is the helium that the stretch of mode j takes
# up. It comes as superflow without entropy, so sum b_j s_j warms the film (`gathered`), and the third line gains -int
# V_T b_j dA (`feel`): with s theta = -V_T these are the two terms of thermal.py "Moving wall". Evaporation takes mu'
# with the friction against the wall. Superfluid that turns normal comes to rest on the wall and leaves it its
# momentum: where the mobile mass falls by dm, the wall gets dm V and the heat is dm (V^2 / 2 - V . u_t)
# (`slow_down`); the mass of this new normal fluid stays out of Ma. The heat does not expand the solid.
#
# Given displacements g(t) of held faces: the shapes of driven_wall.DrivenSolid.add_given with known amplitudes, at the
# ends of a step; their velocity from both ends and the middle of it. Loads: at the middle. The answer of the solid that
# is no mode in the run (static correction of DrivenSolid) is left out: as an unknown it would be a very stiff spring.
#
# Light: s_j = 2 pi x shift_per_displacement x (displacement of partner 1 at its largest place) joins the shift of the
# resonance (light_in_time.py), and -hbar n' s_j / f pushes the mode: again a potential energy of film and solid
# together.
import math

import numpy as np

from .driven_wall import _MARGIN, _MOST_MODES
from .face_motion import FaceSolid
from .laws import CIRCULATION_QUANTUM
from .wall_motion import SolidModes

_TWO_PI = 2.0 * math.pi
_FLOOR = 1e-6                 # x the velocity that the largest wave so far could give it at most: the least that counts
_MOST_GIVEN = 8                # independent patterns of given displacements in one run
SERIES = ('a_x', 'a_y', 'v_x', 'v_y')
LEFT_OUT = ('a run in time moves the solid in these modes only: what its loads bend at once beyond them is left out, '
            'also in its stresses and support forces')


def mode_signs(face, entities, profiles) -> np.ndarray:
    """+-1 per vibration (n, 3, k) of the section at mesh `entities`, that a_x counts with: at the rim of the face the
    larger of outwards and upwards is positive (else the motion around the axis)."""
    ends = face.mesh.edges[face.edges[-1]]
    node = ends[np.argmax(face.mesh.points[ends, 0])]
    rim = profiles[np.searchsorted(entities, node)]                                                          # (3, k)
    plane = np.where(np.abs(rim[0]) >= np.abs(rim[1]), rim[0], rim[1])
    value = np.where(np.abs(plane) > 1e-6 * np.abs(profiles).max(axis=(0, 1)), plane, rim[2])
    return np.where(value < 0.0, -1.0, 1.0)


class SolidInTime:
    """The solid of a planar film (solver.solid_face) in its vibration modes up to `highest` [Hz], at least the slowest
    one: columns = modes of partner 1, of partner 2, then given motions."""

    def __init__(self, film, highest):
        self.name, self.solver = film.solid_name, film._physics[film.solid_name]
        if getattr(self.solver, 'dynamics', None) is not None:
            raise ValueError(f"{film.label}: the film steps '{self.name}' in time, in its vibration modes: leave its "
                             'time_integration at quasi_static')
        self.solver._follow_time(0.0)
        self.driven = driven = FaceSolid(film.solid_face, self.solver, self.name, 0.0, _TWO_PI * highest)
        self.partners, count = driven.partners, driven.n_modes // driven.partners
        rows = len(driven.load) // self.partners
        single = driven.basis[:rows, :count]
        rates = np.sqrt(np.einsum('ij,ij->j', driven.basis, driven.stiffness @ driven.basis)[:count]) / _TWO_PI
        order = np.argsort(rates)
        kept = order[rates[order] <= (1.0 + _MARGIN) * highest]
        kept = kept if len(kept) else order[:1]
        self.missing = count >= _MOST_MODES and len(kept) == count
        single = single[:, kept] * mode_signs(film.solid_face, driven.entities, driven._profiles(single[:, kept]))
        driven.basis = np.kron(np.eye(self.partners), single)
        self.count = driven.n_modes = driven.basis.shape[1]
        known = driven.as_modes()
        squares = known.stiffness.diagonal()[:len(kept)]
        profiles = driven._profiles(single) / self.partners ** 0.5
        body = SolidModes(self.name, np.arange(1, len(kept) + 1), squares if squares.imag.any() else squares.real,
                          np.linalg.norm(profiles, axis=1).max(axis=0), np.eye(len(kept)), driven.entities, profiles,
                          driven.dofs.order, driven.elements)
        self.modes = film.solid_face.modes(body)
        self._force = None                     # of a constant load
        self.moves = bool(self.solver._time_followers)
        self.shows_load = driven.own(driven.load)

    def all_modes(self) -> SolidModes:
        return self.driven.as_modes()

    def follow(self, time) -> None:
        if self.moves:
            self.solver._follow_time(time)

    def given(self, time) -> np.ndarray:
        """(g,) amplitudes of the given motions; there may be a new one."""
        self.follow(time)
        held = self.driven._at(0, np.asarray(self.solver.system.fixed_values(), dtype=np.float64))
        if not held.any():
            return np.zeros(self.driven.given.shape[1])
        amplitudes = self.driven.add_given(held)
        if len(amplitudes) > _MOST_GIVEN:
            raise ValueError(f"superfluid film: the prescribed displacements of '{self.name}' have more than "
                             f'{_MOST_GIVEN} different patterns along its faces during the run: write them as one '
                             'pattern times a function of t')
        return amplitudes

    def force(self, time) -> np.ndarray:
        """(columns,) loads on the columns."""
        columns = self.count + self.driven.given.shape[1]
        if self._force is None or self.solver._loads_dirty or self.moves or len(self._force) != columns:
            self.follow(time)
            self.shows_load = np.asarray(self.solver._external_load(), dtype=np.float64)
            self.solver._loads_dirty = False
            self._force = self.driven.vectors.T @ self.driven._at(0, self.shows_load)
        return self._force

    def publish(self, amplitude, acceleration, time) -> None:
        """The motion now as the solution of the solid: the section at phi = 0 of partner 1."""
        driven = self.driven
        self.force(time)
        moved, pushed = driven.vectors @ amplitude, driven.vectors @ acceleration
        residual = driven.own(driven.stiffness @ moved + driven.mass @ pushed) - self.shows_load
        self.solver.show_dynamic_state(driven.own(moved).reshape(-1, driven.components), self.shows_load, residual,
                                       time)

    def notes(self) -> list:
        frequencies = self.modes.body.frequencies
        texts = [f"{len(frequencies)} vibration modes of '{self.name}' ({frequencies.min():.6g} to "
                 f'{frequencies.max():.6g} Hz{", each in two directions" * (self.partners - 1)}) move with the film; '
                 + LEFT_OUT]
        if self.missing:
            texts.append(f"'{self.name}' has more than {_MOST_MODES} modes that the steps resolve: the faster ones are "
                         'left out. A longer time_step takes fewer')
        return texts


class TypedSolid:
    """A solid given by its modes alone (wall_motion.SolidModes at the film's dofs), one direction, no loads."""
    missing, partners = False, 1

    def __init__(self, modes):
        self.modes, self.count = modes, len(modes.numbers)

    def all_modes(self):
        return self.modes

    def given(self, time):
        return np.zeros(0)

    def force(self, time):
        return np.zeros(self.count)

    def publish(self, amplitude, acceleration, time):
        pass

    def notes(self):
        return []


class SolidHistory:
    """The swing of the solid after every step of the study: t [s], a_x and a_y (n, k) [m] of partner 1 and 2 of every
    mode at the place of its largest motion, their rates v_x, v_y [m/s], energy [J] of the solid without helium.
    frequency [Hz] and loss_rate [1/s] of the bare modes; largest: a_x = largest x modal amplitude; step [s]: the
    longest one so far; axis (2,) [m]."""

    def __init__(self, wall):
        self.order, self.largest = wall.order, wall.largest
        self.frequency, self.loss_rate = wall.frequency, wall.loss_rate
        self.axis, self.partners, self.step = wall.axis, wall.partners, 0.0
        self.times, self.rows = [], []

    def sample(self, stepper, time) -> None:
        wall, count = stepper.wall, len(self.largest)
        self.times.append(time)
        parts = []
        for values in (wall.amplitude, wall.rate):
            own = values[:wall.count].reshape(self.partners, count) * self.largest
            parts += [own[0], own[1] if self.partners == 2 else np.zeros(count)]
        self.rows.append((parts, wall.own_energy(), wall.mode_energies()))

    def arrays(self) -> dict:
        found = {'t': np.array(self.times)}
        for index, name in enumerate(SERIES):
            found[name] = np.array([row[0][index] for row in self.rows]).reshape(-1, len(self.largest))
        return {**found, 'energy': np.array([row[1] for row in self.rows])}

    @property
    def main(self) -> int:
        """0-based column of the mode with the most energy over the run."""
        return int(np.argmax(np.sum([row[2] for row in self.rows], axis=0)))

    def result(self) -> dict:
        """'timeseries' result: the main mode as values, the other arrays beside it."""
        found, main = self.arrays(), self.main
        return {'kind': 'timeseries', 'values': found['a_x'][:, main], 'component': 'a_x', 'unit': 'm', **found,
                'main': main, 'mode': main + 1, 'frequency': self.frequency, 'loss_rate': self.loss_rate,
                'order': self.order, 'axis': self.axis, 'largest': self.largest, 'step': self.step}


class WallInTime:
    """The wall of a nonlinear.FilmTimeStepper (module header). solid: SolidInTime or TypedSolid; shift: [Hz/m]
    shift_per_displacement of the light, None: not said. amplitude, rate (k,): a, v now. One step: begin, then per round
    along, press, balance (residual), correct (Newton), at last take."""

    def __init__(self, stepper, solid, shift=None):
        self.stepper, self.solid, self.shift = stepper, solid, shift
        solver = stepper.solver
        if solid.missing:
            solver.warn_once('modes in time', f'{solver.label}: {solid.notes()[-1]}')
        self._refuse(solver, stepper)
        self.modes, self.partners = solid.modes, solid.partners
        self.order = 0 if solver.solid_face is None else solver.solid_face.order
        single = getattr(self.modes, 'body', None) or self.modes
        self.count, k = solid.count, solid.count // self.partners
        self.axis = np.zeros(2) if solver.solid_face is None else np.asarray(solver.solid_face.axis)
        self.frequency = np.asarray(single.frequencies, dtype=np.float64)
        self.loss_rate = np.asarray(single.squares).imag / (_TWO_PI * self.frequency)
        self.largest = np.array([self.modes.largest_displacement(unit) for unit in np.eye(self.count)[:k]])
        self._velocity = None                  # v0 of G and W
        self._swirl = None                     # _read_swirl of that v0
        self._build()
        self.amplitude, self.rate = np.zeros(self.columns), np.zeros(self.columns)
        self.acceleration, self.strain = np.zeros(self.columns), np.zeros(self.columns)
        self.reset()

    @staticmethod
    def _refuse(solver, stepper) -> None:
        reasons = (
            (solver.space.kind != 'planar',
             f"only a flat film seen from above moves with a solid in time; that of '{solver.solid_name}' does in an "
             'eigenfrequency or frequency_response study'),
            (solver.space.held.any(), 'a held_edge on a vibrating solid is not known: remove it'),
            (stepper.time_tolerance is not None,
             'time_tolerance judges the film only, not the solid: leave it empty and set time_step'),
            (solver.gravity and getattr(solver, 'up_direction', None) != 'out_of_plane',
             'gravity along the face of a vibrating solid is not known in time: set up_direction to out_of_plane'),
            (solver.filled is not None or solver.corner_helium() is not None,
             'helium in holes or inner corners is not known here: leave it out'))
        for found, text in reasons:
            if found:
                raise ValueError(f'{solver.label}: {text}')

    # ---- matrices ----
    def _build(self) -> None:
        """Everything that depends on the columns; again after a new given motion."""
        solver, space, all_modes = self.stepper.solver, self.stepper.solver.space, self.solid.all_modes()
        solver.solid_modes, solver.wall_motion, solver._film = all_modes, None, None
        film = solver.new_film(terms=False)
        wall, self.damping = film.wall, self.stepper.damping
        solver.solid_modes, solver.wall_motion = self.modes, None                   # what other parts of the solver see
        self.columns, self.space = wall.count, space
        self.free = np.arange(wall.count) < self.count
        self.solid_mass, self.mass, self.stiffness = wall.solid_mass, wall.mass, wall.stiffness.real.copy()
        loss = np.asarray(wall.stiffness).imag
        self.rates = rates = np.sqrt(self.stiffness.diagonal() / self.solid_mass.diagonal())                    # w_j
        self.lossy = bool(loss.any())
        if self.lossy:
            sums = np.add.outer(rates, rates)
            self.letting = 4.0 * loss * np.sqrt(np.outer(rates, rates)) / np.where(sums > 0.0, sums, 1.0)          # M
            self.stiffness -= 0.5 * self.letting
        self.lifted, self.stretched = wall.lifted, wall.stretched                                               # C, B_s
        self.shapes = [wall.shapes[:, c] for c in range(3)]                                                # (n_dofs, k)
        self.potential = film._carried_potential() if self.damping else None                                         # P
        self.moving = film.superfluid_density * film.thickness                                                    # R(d)
        if self.shift and self.held:
            raise ValueError(f'{solver.label}: shift_per_displacement knows the displacement of the vibrations only, '
                             'not one that a displacement feature of the solid prescribes: set it to 0, or remove that '
                             'feature')
        self.pull = np.zeros(self.columns)     # s_j of the light [rad/s per amplitude]
        if self.shift:
            self.pull[:len(self.largest)] = _TWO_PI * self.shift * self.largest
        self._tables = self._plane = self._taken_up = None
        self._set_flow(self._velocity)

    def _set_flow(self, velocity) -> None:
        """G and W of wall_flow.py on a plane, for v0 (m, q, 2) or None."""
        self._velocity = velocity
        self.pushed = self.turning = None
        if velocity is None:
            return
        space, k = self.space, self.columns
        if self._tables is None:
            slopes = np.array([[space.gradients_at_quadrature(self.shapes[c][:,
                                                                             j]) for c in range(3)] for j in range(k)])
            values = np.array([[space.values_at_quadrature(self.shapes[c][:, j]) for c in range(3)] for j in range(k)])
            weighted = values * (space.weights * self.moving)
            self._tables = slopes, slopes[:, 0, ..., 0] + slopes[:, 1, ..., 1], weighted.reshape(k, -1)
        slopes, trace, weighted = self._tables
        common = trace[..., None] * velocity - np.einsum('jcmqd,mqc->jmqd', slopes[:, :2], velocity)  # tr J v0 - J^T v0
        forward = np.einsum('jcmqd,mqd->jcmq', slopes, velocity)                                                  # J v0
        force = self.moving[..., None] * (common - np.moveaxis(forward[:, :2], 1, -1))
        self.pushed = np.array([space.gradient_load(own) for own in force])                                   # G (k, n)
        push = np.stack([common[..., 0], common[..., 1], forward[:, 2]], axis=1).reshape(k, -1)
        work = weighted @ push.T
        self.turning = work - work.T                                                                                 # W

    def reset(self) -> None:
        """At rest, at the start of a run."""
        self.amplitude, self.rate = np.zeros(self.columns), np.zeros(self.columns)
        self.acceleration, self.strain = np.zeros(self.columns), np.zeros(self.columns)                      # strain: z
        self.history = SolidHistory(self)
        self._means, self._peak = [], 0.0

    def start(self, time, velocity) -> None:
        """At rest but for the given motions, over the flow v0 (m, q, 2) or None."""
        self.reset()
        given = self.solid.given(time)
        self._widen()
        self.amplitude[self.count:], self._started = given, False
        self._set_flow(velocity)

    def add(self, amplitude, rate) -> None:
        """To the state at the start: modal amplitudes and rates (count,)."""
        self.amplitude[:self.count] += amplitude
        self.rate[:self.count] += rate
        self.strain[:self.count] += 0.5 * (amplitude + rate / self.rates[:self.count])             # z of a steady swing

    def carry(self, velocity, mobile) -> None:
        """The run starts with this flow and mobile mass (m, q)."""
        self._swirl = self._read_swirl(velocity, mobile)

    def _widen(self) -> None:
        """New given motions got columns."""
        more = self.count + self._n_given() - self.columns
        if not more:
            return
        self._build()
        self.amplitude, self.rate, self.acceleration, self.strain = (np.append(values, np.zeros(more)) for values in (
            self.amplitude, self.rate, self.acceleration, self.strain))
        self._means = []

    def _n_given(self) -> int:
        driven = getattr(self.solid, 'driven', None)
        return 0 if driven is None else driven.given.shape[1]

    # ---- what others read ----
    def velocity(self) -> np.ndarray:
        """(n_dofs, 2) [m/s] of the wall in the plane now."""
        return np.stack([shape @ self.rate for shape in self.shapes[:2]], axis=1)

    def own_energy(self) -> float:
        """[J] of the solid without helium."""
        return 0.5 * float(self.rate @ self.solid_mass @ self.rate) + self._bent()

    def _bent(self) -> float:
        """[J] in the springs of the solid."""
        energy = 0.5 * float(self.amplitude @ self.stiffness @ self.amplitude)
        return energy + 0.5 * float(self.strain @ self.letting @ self.strain) if self.lossy else energy

    def _mean_strain(self) -> np.ndarray:
        """z in the middle of the step."""
        return (self.strain + 0.5 * self.span * self.mean) / (1.0 + 0.5 * self.span * self.rates)

    def largest_displacement(self) -> float:
        """[m] of the solid in its modes, anywhere."""
        return self.modes.largest_displacement(self.amplitude[:self.count])

    def mode_energies(self) -> np.ndarray:
        """(modes,) [J] of both partners."""
        own = slice(None, self.count)
        energies = 0.5 * (self.rate[own] ** 2 * self.solid_mass.diagonal()[own]
                          + self.amplitude[own] ** 2 * self.stiffness.diagonal()[own])
        return energies.reshape(self.partners, -1).sum(axis=0)

    def energy(self, eta, phi) -> float:
        """What the header adds to E [J]."""
        total = 0.5 * float(self.rate @ self.mass @ self.rate) + self._bent()
        total += float(eta @ (self.lifted @ self.amplitude))
        return total if self.pushed is None else total + float(self.amplitude @ (self.pushed @ phi))

    def stretched_volume(self, since=None) -> float:
        """[m^3] of helium that the wall holds more by its stretch, at the same thickness; since: amplitudes then."""
        moved = self.amplitude if since is None else self.amplitude - np.append(since,
                                                                                np.zeros(self.columns - len(since)))
        return float((self.stretched @ moved).sum()) / self.stepper.density

    def light_shift(self) -> tuple:
        """(shift [rad/s] of the light by the wall at the start of the step, its change in it)."""
        return float(self.pull @ self.amplitude), self.span * float(self.pull @ self.mean)

    def _push(self, density) -> np.ndarray:
        """(k,) int U . density dA for two components (m, q, 2)."""
        return sum(shape.T @ self.space.load(density[..., c]) for c, shape in enumerate(self.shapes[:2]))

    # ---- heat ----
    @property
    def taken_up(self) -> tuple:
        """b_j of the header at the dofs (n_dofs, k) and at the quadrature points (k, m, q)."""
        if self._taken_up is None:
            from ...solvers.sparse_direct import SparseDirectSolver
            space = self.space
            factor = SparseDirectSolver(backend='cpu').factorize_host(space.mass(1.0), real=True, symmetric=True)
            nodal = np.column_stack([factor.solve_host(column) for column in self.stretched.T])
            self._taken_up = nodal, np.array([space.values_at_quadrature(column) for column in nodal.T])
        return self._taken_up

    def gathered(self) -> np.ndarray:
        """(m, q) [kg/m^2] of helium that the stretch of the wall takes up in the step, of this iterate."""
        return self.span * np.tensordot(self.mean, self.taken_up[1], 1)

    def slip(self, mean) -> np.ndarray:
        """The potential p of the flow against the wall, as far as linear_damping asks."""
        return mean - self.potential @ self.mean if self.damping else mean

    def slow_down(self, less, flow) -> np.ndarray:
        """Superfluid (`less` [kg/m^2], flow V) that turns normal at the start of the step hands its momentum to the
        wall; [J/m^2] that its kinetic energy leaves for the heat less."""
        momentum, free = less[..., None] * flow, self.free
        gained = self._push(momentum)
        jump = np.zeros(self.columns)
        jump[free] = np.linalg.solve(self.mass[free][:, free], gained[free])
        self._first, middle = self.rate + jump, self.rate + 0.5 * jump
        self._kick -= float(gained[~free] @ self.rate[~free])                  # what the hold of given motions gives
        return sum(momentum[..., c] * self.space.values_at_quadrature(shape @ middle)
                   for c, shape in enumerate(self.shapes[:2]))

    def feel(self, reaction, fountain) -> None:
        """The heat in the third line, after `balance`: V_T of the reaction, or the typed one."""
        push = fountain if reaction.push is None else reaction.push
        if np.ndim(push):
            self.miss += self.span * (self.taken_up[0].T @ self.space.load(push))
        self._reaction = reaction

    def _warm_border(self) -> tuple:
        """What the heat adds to the border: columns of the two lines of the film, rows (by delta, by p), corner."""
        space, span, reaction, (nodal, local) = self.space, self.span, self._reaction, self.taken_up
        damping, density = self.damping, self.stepper.density
        slips = None if not damping else [space.values_at_quadrature(column) for column in self.potential.T]

        def by_rate(by_stretch, by_potential):             # (m, q) per column: sigma = a b_j, d mu' = Gamma P_j
            parts = [span * by_stretch * own if by_stretch is not None else 0.0 for own in local]
            if damping and by_potential is not None:
                parts = [part + damping * by_potential * slip for part, slip in zip(parts, slips)]
            return parts

        def loads(parts):
            return np.column_stack([space.load(np.broadcast_to(part, space.weights.shape)) for part in parts])
        flux = loads(by_rate(reaction.flux_by_stretch, reaction.flux_by_potential))
        push = loads(by_rate(reaction.push_by_stretch, reaction.push_by_potential))
        rows = [np.zeros_like(nodal.T) if value is None else factor * loads(value * own for own in local).T
                for value, factor in ((reaction.push_by_height, span),
                                      (reaction.push_by_potential, -(2.0 + span * damping)))]
        return span * flux, span * density * push, *rows, span * nodal.T @ push

    # ---- a step ----
    def follow_flow(self, velocity, mobile) -> None:
        """v0 changed at once, thickness and phi did not: what the flow gains in Q the wall loses (header)."""
        (before, old), free = self._swirl, self.free           # v0 stood while the steps made `mobile` from `old`
        if self._velocity is not None:
            before = before + self._push((mobile - old)[..., None] * self._velocity)[free]
        self._swirl = self._read_swirl(velocity, mobile)
        self.rate[free] -= np.linalg.solve(self.mass[free][:, free], self._swirl[0] - before)
        self._set_flow(velocity)

    def _read_swirl(self, velocity, mobile) -> tuple:
        """(Q (count,) of the modes from the places of the vortices for v0 = velocity (header), its m)."""
        if velocity is None:
            return np.zeros(self.count), mobile
        solution = self.stepper.solver.vortices.solution
        flow, share = solution.flow, mobile / solution.flow.root ** 2                                          # m / D
        chi = np.stack([flow.adjoint(share[..., None] * flow.turned(own)) for own in self._across()], axis=1)
        places = flow.interpolate(chi, solution.elements, solution.reference)
        return (CIRCULATION_QUANTUM * (solution.quanta @ places) + solution.circulations @ chi[flow.hole_points],
                mobile)

    def _across(self) -> list:
        """(m, q, 2) motion U in the plane at the quadrature points of every mode."""
        if self._plane is None:
            self._plane = [np.stack([self.space.values_at_quadrature(shape[:, mode]) for shape in self.shapes[:2]],
                                    axis=-1) for mode in range(self.count)]
        return self._plane

    def begin(self, time, span) -> None:
        middle = self.solid.given(time + 0.5 * span)
        self.force = self.solid.force(time + 0.5 * span)
        end = self.solid.given(time + span)
        if self._n_given() != self.columns - self.count:
            self._widen()
            middle = self.solid.given(time + 0.5 * span)
            self.force = self.solid.force(time + 0.5 * span)
            end = self.solid.given(time + span)
        self.span, self._time, held = span, time, ~self.free
        first = self.amplitude[held]
        self._kick = 0.0
        if not self._started and held.any():                   # a signal may start at full speed: at once, as its work
            self.rate[held] = 0.0
            before = float(self.rate @ self.mass @ self.rate)
            self.rate[held] = (4.0 * middle - 3.0 * first - end) / span
            self._kick = 0.5 * (float(self.rate @ self.mass @ self.rate) - before)
        self._first = self.rate                                # `slow_down` may change it
        self._end = end, (3.0 * end - 4.0 * middle + first) / span
        self.mean = self.rate.copy()                                                                                 # s
        if len(self._means) == 2:
            (before, older), (last, newer) = self._means
            self.mean = newer + (time + 0.5 * span - last) / (last - before) * (newer - older)
        self.mean[held] = (end - first) / span
        self._photons = 0.0

    def along(self) -> np.ndarray:
        """(m, q, 2) mean velocity of the wall in the plane during the step, of this iterate."""
        return np.stack([self.space.values_at_quadrature(shape @ self.mean) for shape in self.shapes[:2]], axis=-1)

    def press(self, mean) -> tuple:
        """What the wall adds to the residuals of thickness and potential beside the transport; mean: p."""
        span, middle = self.span, self.amplitude + 0.5 * self.span * self.mean
        first, second = span * (self.stretched @ self.mean), span * (self.lifted @ middle)
        if self.pushed is not None:
            first = first - span * (middle @ self.pushed)
        if self.damping:
            second = second - span * self.damping * (self.stepper.inertia @ (self.potential @ self.mean))
        return first, second

    def balance(self, start, delta, mean, middle, mobile, mobile_slope, quotient, flow, end_flow) -> None:
        """The third line at an iterate; coefficients as in nonlinear.py, flows not against the wall."""
        span, change = self.span, 2.0 * (mean - start.phi)
        momentum = middle[..., None] * 2.0 * (self.space.gradients_at_quadrature(mean) - start.slope)
        momentum += (mobile - start.mobile)[..., None] * flow
        gain = 2.0 * (self.mean - self._first)
        gain[~self.free] = self._end[1] - self._first[~self.free]
        reach = self.amplitude + 0.5 * span * self.mean
        miss = (self.mass @ gain + self.stretched.T @ change + self._push(momentum)
                + span * (self.lifted.T @ (start.eta + 0.5 * delta) + self.stiffness @ reach - self.force))
        if self.lossy:
            miss += span * (self.letting @ self._mean_strain())
        if self.pushed is not None:
            miss += span * (self.turning @ self.mean + self.pushed @ mean)
        if self.damping:
            miss += span * self.damping * (self.stretched.T @ (mean - self.potential @ self.mean))
        light = self.stepper.light
        if light is not None:
            miss += span * light.push_per_shift() * self.pull
        self._gain, self.miss, self._reaction = gain, miss, None
        self._point = middle, mobile_slope, quotient, flow, end_flow

    def factorize(self, system, row, ratio) -> None:
        """The border of the matrix that `system` has just factorized (row, ratio: scaling of nonlinear.py)."""
        space, span, free = self.space, self.span, self.free
        middle, mobile_slope, quotient, flow, end_flow = self._point
        shapes = [shape[:, free] for shape in self.shapes[:2]]
        # int m U . grad w, int [m] V . U w, int m' V1 . U w
        along = np.stack([middle, np.zeros_like(middle)], axis=-1)
        across = along[..., ::-1]
        carried = space.advection(along).T @ shapes[0] + space.advection(across).T @ shapes[1]
        pressed, moved = (sum(space.mass(np.asarray(slope) * own[..., c]) @ shape for c, shape in enumerate(shapes))
                          for slope, own in ((quotient, flow), (mobile_slope, end_flow)))
        first, second = span * (self.stretched[:, free] + carried), span * (0.5 * span * self.lifted[:, free] - pressed)
        by_delta = (0.5 * span * self.lifted[:, free] + moved).T
        by_mean = 2.0 * (self.stretched[:, free] + carried).T
        corner = 2.0 * self.mass + 0.5 * span ** 2 * self.stiffness
        if self.lossy:
            corner = corner + 0.5 * span ** 2 * self.letting / (1.0 + 0.5 * span * self.rates)
        if self.pushed is not None:
            first = first - 0.5 * span ** 2 * self.pushed[free].T
            by_mean = by_mean + span * self.pushed[free]
            corner = corner + span * self.turning
        if self.damping:
            kept = self.stretched[:, free]
            second = second - span * self.damping * (self.stepper.inertia @ self.potential[:, free])
            by_mean = by_mean + span * self.damping * kept.T
            corner = corner - span * self.damping * (self.stretched.T @ self.potential)
        if self._reaction is not None:
            parts = self._warm_border()
            first, second = first + parts[0][:, free], second + parts[1][:, free]
            by_delta, by_mean, corner = by_delta + parts[2][free], by_mean + parts[3][free], corner + parts[4]
        self._rows = np.stack([by_delta, ratio * by_mean], axis=-1).reshape(first.shape[1], -1)             # c (k, 2 n)
        self._columns = np.stack([system.solve(row * np.stack([a, b / ratio], axis=1)).ravel()
                                  for a, b in zip(first.T, second.T)], axis=1)                              # A^-1 b
        self._inverse = np.linalg.inv(corner[free][:, free] - self._rows @ self._columns)
        self._reach = float((np.abs(self._inverse) @ np.abs(self._rows).sum(axis=1)).max())

    def correct(self, change, largest) -> tuple:
        """(change of the film's unknowns, size of that of the wall in its units); change: the film alone, largest: its
        largest thickness change so far."""
        own = self._inverse @ (self.miss[self.free] - self._rows @ change.ravel())
        self.mean[self.free] -= own
        scale = max(self._peak, float(np.abs(self.mean).max()), _FLOOR * self._reach * largest)
        size = float(np.abs(own).max()) / scale * largest if scale > 0.0 else 0.0
        return change - (self._columns @ own).reshape(change.shape), size

    @property
    def held(self) -> bool:
        """Some of its motion is given."""
        return self.columns > self.count

    def against(self, gathered, mean) -> tuple:
        """(rho M delta + what the stretching wall gathered, p of the flow against the wall): their product is the loss
        of linear_damping."""
        if not self.damping:
            return gathered, mean
        return gathered + self.span * (self.stretched @ self.mean), self.slip(mean)

    def take(self) -> tuple:
        """Accept the step: (work done on the solid, its loss) [J]."""
        span, held, mean = self.span, ~self.free, self.mean
        work = self._kick + span * float(self.force @ mean)
        first = self._first
        self._gain[self.free] = 2.0 * (mean - first)[self.free]            # with the last correction
        light = self.stepper.light
        if light is not None:
            work -= span * light.push_per_shift() * float(self.pull @ mean)
        ends = first + self._gain
        if held.any():                                         # the hold's push, and its part in the kinetic energy
            lead = 0.5 * (first + ends) - mean
            work += float(mean[held] @ self.miss[held] + lead[held] @ (self.mass @ self._gain)[held])
        loss = 0.0
        if self.lossy:
            strain = self._mean_strain()
            loss = span * float(strain @ self.letting @ (self.rates * strain))
            self.strain = 2.0 * strain - self.strain
        self.acceleration = self._gain / span
        self.amplitude, self.rate = self.amplitude + span * mean, ends
        self.amplitude[held], self.rate[held] = self._end
        self._means = self._means[-1:] + [(self._time + 0.5 * span, mean.copy())]
        self._peak, self._started = max(self._peak, float(np.abs(self.rate).max())), True
        self.history.step = max(self.history.step, span)
        return work, loss

    def publish(self, time) -> None:
        self.solid.publish(self.amplitude, self.acceleration, time)

    # ---- snapshots ----
    _KEPT = ('amplitude', 'rate', 'acceleration', 'strain', '_peak', '_started', '_velocity', '_swirl')

    def state(self) -> dict:
        return {'means': list(self._means), 'recorded': len(self.history.times),
                **{name: np.copy(getattr(self, name)) if isinstance(getattr(self, name), np.ndarray)
                   else getattr(self, name) for name in self._KEPT}}

    def restore(self, state) -> None:
        for name in self._KEPT:
            setattr(self, name, state[name])
        self._means = list(state['means'])
        del self.history.times[state['recorded']:], self.history.rows[state['recorded']:]
        more = self.columns - len(self.amplitude)              # a given motion found later on
        if more:
            self.amplitude, self.rate, self.acceleration, self.strain = (np.append(values,
                                                                                   np.zeros(more)) for values in (
                self.amplitude, self.rate, self.acceleration, self.strain))
            self._means = []
        self._set_flow(self._velocity)


class SteppedByFilm:
    """The hook transient_coupling of the solid under a film in time: the film moves it, its own step does nothing."""
    whole_solid = True             # also of an azimuthal order and with values of t

    def __init__(self, film):
        self.film = film

    def solid_step(self, t, dt) -> None:
        self.film.time_stepper.start(float(t))
