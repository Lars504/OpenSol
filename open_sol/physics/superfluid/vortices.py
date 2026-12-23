"""FilmVortices: the vortices and persistent currents of one superfluid film solver. It gives the film its background flow
(waves and thickness at rest), moves the vortices, and compares waves with and against the flow (splitting of the +-m
pairs, first-order theory and full solve). Host numpy, scipy inside functions."""
# Coupling to the film. With v0 the flow of the vortices at rest (vortex_flow.py), w = d(rho_s h)/dh and v_s = v0 + grad
# phi, the film equations about d(x) gain
#   rho eta_t += -div(w eta v0),   rho phi_t += -w v0 . grad phi - (1/2) w' v0^2 eta          (LinearFilm.add_background_flow)
#   U'(d) + V + (w / rho) v0^2 / 2 - (sigma / rho) lap d = mu_0                               (a static potential)
# (energy density rho_s h |v_s|^2 / 2, so its derivative by h at fixed v_s is w |v_s|^2 / 2; w' = 0 for a superfluid
# fraction that does not depend on the thickness). The dent of the static film is v0^2 / (2 c3^2) of the thickness: 0.05 %
# 0.2 um away from a single vortex in a 10 nm film, second order in the flow, the same for both senses of a wave. The flow
# itself is found on the film without that dent (its effect on v0 is of third order).
# The vortices do not follow the motion of the wave (they stay put or move by vortex_motion), and the sound that a moving
# vortex sends out is left out: both are of the order (v0 / c3)^2 too. In a time-dependent run the film at rest, and with
# it the dent, stays that of the first arrangement; only v0 itself follows the vortices.
#
# Cores. |v0| = kappa |n| / (2 pi r) exceeds the sound speed c3 near a vortex, where small waves on a still film make no
# sense (and the wave energy is no longer positive). Inside r_c = max(a0, CORE_ELEMENTS x element size, kappa |n| / (2 pi
# CORE_SPEED c3)) the liquid turns as a solid body, in the wave equation and the static potential alike. A wave longer than
# r_c does not see this: by symmetry the shift changes by ~(r_c / R)^2 of itself.
#
# Splitting. Modes x = (phi^, eta) of the film at rest, K0 x = omega B x, energy-orthogonal; the flow adds K1 = [[0, -j N^H],
# [j N, 0]], N = advection(w v0). In the basis scaled to x^H K0 x = 1 the frequencies of the film with flow are, to first
# order in v0 and between all modes in hand, the eigenvalues of
#   H_ab = omega_a delta_ab + sqrt(omega_a omega_b) x_a^H K1 x_b,   x_a^H K1 x_b = j (P - P^H)_ab,  P_ab = eta_a^H N phi_b.
# On a pair of real modes of equal frequency (cos m phi, sin m phi) H is omega + W sigma_y: two waves running around in
# opposite senses, omega +- |W|. H is linear in v0, so the contributions of single vortices add up (with sign). For a round
# film of uniform thickness phi^ = omega rho eta / (rho_s d k^2) gives, for a wave eta(r) exp(-j m phi),
#   delta omega = m (rho_s / rho) < v_phi / r >,   < f > = int f |eta|^2 dA / int |eta|^2 dA,
# v_phi averaged around the axis = kappa x (enclosed quanta) / (2 pi r): a vortex of n quanta at radius r_v of a disk splits
# the pair J_m(k r) by
#   omega_+ - omega_- = (m kappa n / pi) (rho_s / rho) int_(r_v)^R J_m^2(k r) dr / r / int_0^R J_m^2(k r) r dr     (disk_splitting)
# (derived here; S. Forstner et al., New J. Phys. 21 (2019) 053029, treat the same coupling: it depends on the profile of
# the mode and on r_v, vanishes for a vortex at the edge, falls as 1 / area, and adds up over the vortices).
import math

import numpy as np

from .laws import CIRCULATION_QUANTUM, third_sound_speed
from .modes import solve_film_modes
from .static_profile import solve_static_profile
from .vortex_flow import FilmEdges, FilmFlow, RingFlow, turned
from .vortex_motion import VortexArray, VortexHistory

CORE_RADIUS = 1e-10            # [m] "approximately 1 A": G. W. Rayfield, F. Reif, Phys. Rev. 136 (1964) A1194 (vortex rings
                               # in superfluid helium-4)
CORE_ELEMENTS = 0.2            # solid-body radius x the size of the element that holds the vortex
CORE_SPEED = 0.5               # x c3: fastest flow a single vortex gives the waves
FAST_FLOW = 0.5                # |v0| / c3 above which a warning follows (1: refused)
MIN_EDGE_CORES = 10.0          # a vortex starts at least this x the core radius away from an edge or another vortex
PAIR_TOLERANCE = 0.02          # relative distance of two modes at rest that count as one +-m pair
EXTRA_MODES = 2                # modes at rest beyond the wanted ones (the partner of the last)
MATCH_WEIGHT = 0.6             # share of the energy of a solved mode in the pair it is matched to
CLUSTER_TRIES = 2000           # random places per vortex before a cluster counts as impossible
_FRACTION_STEP = 1e-3          # relative thickness step of d(rho_s h)/dh
_NAME = 'vortex flow'          # registration name (no feature can have one with a space)


def mobile_fractions(helium, thickness) -> tuple:
    """(w / rho, w' h / rho) at thickness h: w = d(rho_s h)/dh, w' its derivative (central differences of the superfluid
    fraction; exactly rho_s / rho and 0 when that does not depend on h)."""
    h = np.asarray(thickness, dtype=np.float64)
    step = _FRACTION_STEP
    middle, above, below = (np.asarray(helium.superfluid_fraction(h * factor), dtype=np.float64)
                            for factor in (1.0, 1.0 + step, 1.0 - step))
    slope, bend = (above - below) / (2.0 * step), (above - 2.0 * middle + below) / step ** 2     # h r', h^2 r''
    return middle + slope, 2.0 * slope + bend


def disk_splitting(order, wavenumber, radius, vortex_radius, quanta=1.0, density_ratio=1.0) -> float:
    """f_+ - f_- [Hz] of the waves J_m(k r) exp(-+j m phi) of a uniform disk by a vortex at vortex_radius [m] (module
    header; > 0: the wave running with the vortex is faster)."""
    from scipy.special import jv
    from ...fem.quadrature import gauss_line
    t, weights = gauss_line(79)
    m = int(order)
    span = float(radius) - float(vortex_radius)
    r = float(vortex_radius) + span * t
    above = span * float(weights @ (jv(m, wavenumber * r) ** 2 / r))
    r = float(radius) * t
    below = float(radius) * float(weights @ (jv(m, wavenumber * r) ** 2 * r))
    return m * CIRCULATION_QUANTUM * quanta / math.pi * density_ratio * above / below / (2.0 * math.pi)


def film_vortices(solver) -> 'FilmVortices':
    """The solver's FilmVortices, made and registered on first use."""
    found = solver.vortices
    if found is None:
        found = solver.vortices = FilmVortices(solver)
    return found


class FilmVortices:
    """Module header. Features add sources before the first solve; positions change through `motion` only."""

    def __init__(self, solver):
        self.solver = solver
        self._points, self._clusters = [], []      # (feature, positions, quanta), (feature, cluster dict)
        self._holes = []                           # (feature, element mask, quanta)
        self._rings = []                           # (feature, quanta, radii | None, part)
        self.edges = self.flow = self.rings = None
        self.present = None                        # VortexArray now; `initial` as placed
        self.initial = None
        self.motion, self.history = None, None     # VortexMotion of a vortex_motion feature
        self._resting = False                      # inside the static solve without the flow
        self._sense = 1.0                          # -1 while the waves of the reversed flow are solved
        self._solution = self._velocity = None     # FlowSolution of `present` and its velocity
        self._rest_thickness = None
        solver.set_background_velocity(_NAME, lambda owner, space: self.velocity(space))
        solver.add_static_potential(_NAME, lambda owner, space: self._flow_potential(space))
        solver.add_linear_term(_NAME, lambda owner, film: self._couple(film))

    @property
    def label(self) -> str:
        return self.solver.label

    # ---- sources ----
    def add_vortices(self, name, positions, quanta) -> None:
        self._points.append((name, np.asarray(positions, dtype=np.float64).reshape(-1, 2), np.asarray(quanta, dtype=np.int64)))

    def add_cluster(self, name, *, count, sign, centre, radius, spacing, seed) -> None:
        """count vortices of one quantum at random places of a disk (centre, radius [m]) on the film, at least `spacing`
        [m] from each other and from every edge; sign +1, -1, or 0 for as many of each."""
        self._clusters.append((name, dict(count=int(count), sign=int(sign), centre=np.asarray(centre, dtype=np.float64),
                                          radius=float(radius), spacing=float(spacing), seed=int(seed))))

    def add_hole_current(self, name, mask, quanta) -> None:
        """Circulation of `quanta` around the hole of the film that holds the masked mesh elements."""
        self._holes.append((name, np.asarray(self.solver._window_values(mask), dtype=bool), int(quanta)))

    def add_ring(self, name, quanta, part, radii=None) -> None:
        """Outline: a current through film part `part` around the axis, or vortices of `quanta` in all spread between two
        radii [m] on its top face."""
        self._rings.append((name, int(quanta), radii, int(part)))

    @property
    def outline(self) -> bool:
        return self.solver.static_space.kind == 'outline'

    # ---- set-up on the finished film ----
    def _place(self) -> None:
        """Edge lines, holes and vortex positions, once."""
        if self.edges is not None or self.rings is not None:
            return
        space = self.solver.static_space
        if self.outline:
            rings = RingFlow(space, self.label)
            for name, _, radii, part in self._rings:
                try:
                    if radii is None:
                        rings.add_current(part)
                    else:
                        rings.add_vortices(*radii, part)
                except ValueError as error:
                    raise ValueError(f"{error} (feature '{name}')") from error
            self.rings = rings
            return
        edges = FilmEdges(space, self.label)
        hole_quanta, users = np.zeros(len(edges.holes), dtype=np.int64), {}
        film = np.zeros(self.solver.n_grid_elements, dtype=bool)
        film[space.element_entities] = True
        centroids = space.mesh.centroids()
        for name, mask, quanta in self._holes:
            what = f"the object of persistent_current '{name}'"
            if not mask.any():
                raise ValueError(f'{self.label}: {what} holds no mesh element')
            if (mask & film).any():
                raise ValueError(f'{self.label}: {what} carries film itself; select the object inside the hole')
            hole = edges.hole_around(centroids[mask], what)
            if hole in users:
                raise ValueError(f"{self.label}: persistent_current '{users[hole]}' and '{name}' give the circulation of the "
                                 'same hole')
            users[hole] = name
            hole_quanta[hole] = quanta
        positions = [np.empty((0, 2))] + [own for _, own, _ in self._points]
        quanta = [np.empty(0, dtype=np.int64)] + [own for _, _, own in self._points]
        for name, own, _ in self._points:
            self._require_on_film(edges, own, name)
        for name, cluster in self._clusters:
            placed = self._random_places(edges, name, cluster, np.concatenate(positions))
            positions.append(placed)
            signs = np.full(len(placed), cluster['sign'] or 1, dtype=np.int64)
            if cluster['sign'] == 0:
                signs[1::2] = -1
            quanta.append(signs)
        initial = VortexArray(np.concatenate(positions), np.concatenate(quanta), hole_quanta)
        if len(initial) > 1:
            apart = initial.separations()
            first, second = np.unravel_index(int(np.argmin(apart)), apart.shape)
            if apart[first, second] < MIN_EDGE_CORES * CORE_RADIUS:
                raise ValueError(f'{self.label}: vortices {first + 1} and {second + 1} lie {apart[first, second]:.3g} m apart, '
                                 'within a few core radii: their flow cannot be told apart; place one vortex with the sum '
                                 'of their quantum numbers, or move them')
        self.edges, self.initial, self.present = edges, initial, initial.copy()
        self.history = VortexHistory(len(initial))

    def _require_on_film(self, edges, positions, name) -> None:
        elements, _ = edges.locate(positions)
        away = edges.nearest(positions)[0]
        for (x, y), element, distance in zip(positions, elements, away):
            if element < 0:
                raise ValueError(f"{self.label}: the vortex of '{name}' at ({x:.6g}, {y:.6g}) m does not lie on the film (the "
                                 'flow of a vortex pinned in a hole is a persistent_current around that hole)')
            if distance < MIN_EDGE_CORES * CORE_RADIUS:
                raise ValueError(f"{self.label}: the vortex of '{name}' at ({x:.6g}, {y:.6g}) m lies on the edge of the film, "
                                 'where it has left the film: move it inwards')

    def _random_places(self, edges, name, cluster, taken) -> np.ndarray:
        random, spacing = np.random.default_rng(cluster['seed']), max(cluster['spacing'], MIN_EDGE_CORES * CORE_RADIUS)
        placed = np.empty((0, 2))
        wanted = cluster['count']
        for _ in range(CLUSTER_TRIES):
            draw = max(4 * (wanted - len(placed)), 16)
            r = cluster['radius'] * np.sqrt(random.random(draw))
            angle = 2.0 * math.pi * random.random(draw)
            points = cluster['centre'] + np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)
            points = points[edges.locate(points)[0] >= 0]
            points = points[edges.nearest(points)[0] >= spacing] if len(points) else points
            for point in points:
                others = np.concatenate([taken, placed])
                if not len(others) or np.linalg.norm(others - point, axis=1).min() >= spacing:
                    placed = np.concatenate([placed, point[None]])
                    if len(placed) == wanted:
                        return placed
        raise ValueError(f"{self.label}: only {len(placed)} of the {wanted} vortices of '{name}' find room on the film: enlarge "
                         'the radius, or lower the count or the smallest distance')

    # ---- flow ----
    def _solve_rest(self, space) -> None:
        """Thickness of the film without the flow and the flow solver on it."""
        solver, helium = self.solver, self.solver.helium
        self._place()
        self._resting = True
        try:
            amount = solver._held_amount(solver.static_potential(space))
            thickness = solve_static_profile(space, solver.law, helium.density, helium.surface_tension,
                                             start=self._rest_thickness, solver=solver.linear_solver,
                                             name=f'{self.label} (without flow)', **amount).thickness
        finally:
            self._resting = False
        self._rest_thickness, self._solution, self._velocity = thickness, None, None
        local = space.values_at_quadrature(thickness)
        fraction = np.broadcast_to(helium.superfluid_fraction(local), local.shape)
        self._speeds = third_sound_speed(local, solver.law, fraction)
        self.mass_at_quadrature = helium.density * fraction * local                             # D (m, q)
        if self.outline:
            return
        density = helium.density * np.asarray(helium.superfluid_fraction(thickness)) * thickness
        if self.flow is not None:
            if np.allclose(density, self._density, rtol=1e-12, atol=0.0):
                return
            self.flow.release()
        self._density = density
        self.flow = FilmFlow(self.edges, density, solver=solver.linear_solver, name=self.label)

    def _require_flow(self) -> None:
        """The flow of the present film (after a solver.invalidate() the static solve makes it anew)."""
        self.solver.profile
        if self._rest_thickness is None:                       # a profile that was restored, not solved
            self._solve_rest(self.solver.static_space)

    @property
    def solution(self):
        """FlowSolution of the vortices as they are now (planar films)."""
        if self._solution is None:
            self._solution = self.present.solve(self.flow)
            if self._solution is None:
                raise RuntimeError(f'{self.label}: a vortex lies off the film')
        return self._solution

    def _cores(self, elements, quanta) -> np.ndarray:
        """(n,) solid-body radius [m] of vortices in film elements (module header)."""
        sonic = CIRCULATION_QUANTUM * np.abs(quanta) / (2.0 * math.pi * CORE_SPEED * float(self._speeds.min()))
        return np.maximum(np.maximum(CORE_RADIUS, CORE_ELEMENTS * self.solver.element_sizes[elements]), sonic)

    def _axis_cores(self, quanta) -> np.ndarray:
        """(m, 1) solid-body radius [m] around the axis: 0 on a film part that does not reach it."""
        currents = [abs(own) * (radii is None) for own, (_, _, radii, _) in zip(quanta, self._rings)]
        parts = np.array([part - 1 for _, _, _, part in self._rings], dtype=np.int64)
        strongest = np.bincount(parts, currents, minlength=self.rings.space.n_components)
        nearest = self.rings.axis_elements()                       # per part, -1: does not reach the axis
        cores = np.where(nearest >= 0, self._cores(np.maximum(nearest, 0), strongest), 0.0)
        return cores[self.rings.part][:, None]

    def _present_velocity(self) -> np.ndarray:
        """(m, q, 2) v0 [m/s] of the vortices where they are, kept (read-only) until they move or the film changes."""
        if self._velocity is None:
            if self.outline:
                quanta = np.array([own for _, own, _, _ in self._rings])
                velocity = self.rings.velocity(self.rings.circulation(quanta), self._axis_cores(quanta))
            else:
                velocity = self.solution.velocity(self._cores(self.solution.elements, self.solution.quanta))
            velocity.setflags(write=False)
            self._velocity = velocity
        return self._velocity

    def velocity(self, space) -> np.ndarray:
        """(m, q, 2) v0 [m/s] at the film's quadrature points now (the same points on every space of the film)."""
        self._require_flow()
        return self._present_velocity()

    def single_flows(self):
        """((kind, number, x, y, quanta), (m, q, 2) velocity) of every vortex, hole current and ring alone, one after the
        other; the velocities add up to `velocity`."""
        self._require_flow()
        if self.outline:
            cores = self._axis_cores([quanta for _, quanta, _, _ in self._rings])
            for index, (_, quanta, radii, _) in enumerate(self._rings):
                own = np.zeros(len(self._rings))
                own[index] = quanta
                source = (('current', index + 1, None, None, quanta) if radii is None else
                          ('vortices', index + 1, self.rings.radii[index], None, quanta))
                yield source, self.rings.velocity(self.rings.circulation(own), cores)
            return
        present, still = self.present, np.zeros(len(self.present.hole_quanta))
        for index in range(len(present)):
            alone = self.flow.solve(present.positions[index:index + 1], present.quanta[index:index + 1], still)
            yield (('vortex', int(present.numbers[index]), *map(float, present.positions[index]),
                    int(present.quanta[index])), alone.velocity(self._cores(alone.elements, alone.quanta)))
        for hole in np.flatnonzero(present.hole_quanta):
            own = still.copy()
            own[hole] = CIRCULATION_QUANTUM * present.hole_quanta[hole]
            yield (('current', int(hole) + 1, None, None, int(present.hole_quanta[hole])),
                   self.flow.solve(np.empty((0, 2)), np.empty(0), own).velocity(np.empty(0)))

    # ---- what the film feels ----
    def _flow_potential(self, space):
        """(w / rho) v0^2 / 2 [m^2/s^2]; inside a static solve of the film the film without flow is solved first."""
        if self._resting:
            return 0.0
        if self._rest_thickness is None or self.solver._profile is None:
            self._solve_rest(space)
        velocity = self._present_velocity()
        square = (velocity ** 2).sum(axis=-1)
        mach = float(np.sqrt((square / self._speeds ** 2).max()))
        if mach >= 1.0:
            raise ValueError(f'{self.label}: the vortices and currents move the helium at {mach:.3g} times the speed of third '
                             'sound: such a film is not stable and has no waves about a rest state. Take fewer quanta, a '
                             'wider hole, or a thinner film (its third sound is faster)')
        if mach > FAST_FLOW * (1.0 + 1e-6):
            self.solver.warn_once('fast flow', f'the background flow reaches {mach:.2g} of the speed of third sound: the '
                                               'film is thinner there and first-order splittings are rough')
        local = space.values_at_quadrature(self._rest_thickness)
        return 0.5 * mobile_fractions(self.solver.helium, local)[0] * square

    def _couple(self, film) -> None:
        """The terms of the flow in a LinearFilm."""
        velocity = self._sense * self._present_velocity()
        mobile, bend = mobile_fractions(self.solver.helium, film.thickness)
        film.add_background_flow(velocity, film.density * mobile)
        if bend.any():
            film.add_restoring(0.5 * film.density * bend / film.thickness * (velocity ** 2).sum(axis=-1))

    def _coupling_matrix(self, film, velocity):
        """N = advection(w v0) of the module header."""
        mobile = film.density * mobile_fractions(self.solver.helium, film.thickness)[0]
        return film.space.advection(mobile[..., None] * velocity)

    # ---- totals ----
    def totals(self, core_radius) -> dict:
        """Kinetic energy [J], angular momentum [kg m^2/s] and circulation [m^2/s] of the present flow. Planar: along the
        outer edges, all film parts together; outline: along the outermost ring."""
        self._require_flow()
        if self.outline:
            quanta = np.array([own for _, own, _, _ in self._rings])
            circulation = self.rings.circulation(quanta)
            outermost = np.unravel_index(int(np.argmax(self.rings.space.radius)), circulation.shape)
            return {'kinetic_energy': self.rings.energy(circulation, self.mass_at_quadrature, core_radius),
                    'angular_momentum': self.rings.angular_momentum(circulation, self.mass_at_quadrature),
                    'circulation': float(circulation[outermost])}
        present = self.present
        return {'kinetic_energy': self.solution.energy(core_radius),
                'angular_momentum': self.solution.angular_momentum(),
                'circulation': CIRCULATION_QUANTUM * float(present.quanta.sum() + present.hole_quanta.sum())}

    def fastest(self) -> tuple:
        """(largest |v0| [m/s], largest |v0| / c3) at the quadrature points."""
        self._require_flow()
        speed = np.sqrt((self._present_velocity() ** 2).sum(axis=-1))
        return float(speed.max()), float((speed / self._speeds).max())

    def rows(self, core_radius) -> list:
        """(kind, number, x, y, quanta, speed x, speed y, distance to the nearest edge) of every vortex, hole current or
        ring; None where a value has no meaning."""
        self._require_flow()
        if self.outline:
            return [('current' if radii is None else 'vortices', index + 1, None if radii is None else self.rings.radii[index],
                     None, quanta, None, None, None) for index, (_, quanta, radii, _) in enumerate(self._rings)]
        present, rows = self.present, []
        if len(present):
            velocities = self.solution.vortex_velocities(core_radius)
            away = self.edges.nearest(present.positions)[0]
            rows = [('vortex', int(number), *map(float, place), int(quanta), *map(float, speed), float(distance))
                    for number, place, quanta, speed, distance in zip(present.numbers, present.positions, present.quanta,
                                                                      velocities, away)]
        return rows + [('current', hole + 1, None, None, int(quanta), None, None, None)
                       for hole, quanta in enumerate(present.hole_quanta)]

    # ---- motion ----
    def set_motion(self, motion) -> None:
        if self.motion is not None:
            raise ValueError(f'{self.label}: only one vortex_motion feature per film')
        self.motion = motion

    def _wave_drive(self, space, potential):
        """f(elements, reference) -> grad phi [m/s] of a film field at points."""
        slope = self.flow.nodal_slope(np.asarray(potential, dtype=np.float64))
        return lambda elements, reference: self.flow.interpolate(slope, elements, reference)

    def trajectories(self, duration, samples) -> VortexHistory:
        """History of the vortices over duration [s] on the film at rest, from their initial places."""
        self._require_flow()
        vortices, history = self.initial.copy(), VortexHistory(len(self.initial))
        core, times = self.motion.core_radius, np.linspace(0.0, float(duration), int(samples) + 1)
        self.motion.next_step = None
        history.record(0.0, vortices, self.flow, core)
        for start, end in zip(times[:-1], times[1:]):
            self.motion.advance(vortices, self.flow, start, end - start)
            history.record(end, vortices, self.flow, core)
        history.lost = list(vortices.lost)
        return history

    # time participant of the film's time stepper (solver header)
    def advance(self, solver, state, t, dt) -> None:
        """Move the vortices over the step [t, t + dt] in their own flow and that of the waves (state at t + dt)."""
        if self.flow is None:
            self._require_flow()
        times = self.history.times
        if times and t < times[-1] - 0.5 * dt:                   # the run starts again
            self.present, self.history, self._solution = self.initial.copy(), VortexHistory(len(self.initial)), None
            self.motion.next_step = None
        if not self.history.times:
            self.history.record(t, self.present, self.flow, self.motion.core_radius)
        self.motion.advance(self.present, self.flow, t, dt, self._wave_drive(solver.static_space, state.phi))
        self._solution = self._velocity = None
        self.history.record(t + dt, self.present, self.flow, self.motion.core_radius)

    def dt_limit(self) -> float:
        """Time in which the fastest vortex crosses its solid-body core: the waves see the flow of the last step."""
        if self.flow is None or not len(self.present):
            return math.inf
        solution = self.solution
        speeds = np.linalg.norm(solution.vortex_velocities(self.motion.core_radius), axis=1)
        cores = self._cores(solution.elements, solution.quanta)
        room = self.motion._room(self.present, self.edges)
        seen = (speeds > 0.0) & (room > cores)          # a pair closer than its cores has almost no flow far away
        return float((cores[seen] / speeds[seen]).min()) if seen.any() else math.inf

    # ---- splitting ----
    def splitting(self, eigen_solve) -> tuple:
        """(rows, notes) for the resonances of a film with this flow: one row per +-m pair and source ('total' first):
        (resonance at rest, frequency at rest [Hz], source kind, number, x, y, quanta, splitting at rest [Hz], first-order
        splitting [Hz], solved splitting [Hz] (total only)). Signs: > 0 when the counter-clockwise wave is the faster one."""
        solver = self.solver
        if self.outline and not solver.azimuthal_order:
            return [], ['waves of azimuthal order 0 have no partner running the other way: set azimuthal_order >= 1']
        rest = solver.new_film(terms=False)
        wanted = int(eigen_solve.info['requested']) + (0 if self.outline else EXTRA_MODES)
        modes = solve_film_modes(rest, solver.target_frequency, wanted, eigen_solver=solver.eigen_solver).modes
        phi = np.stack([mode.phi_amplitude for mode in modes], axis=1)
        eta = np.stack([mode.eta for mode in modes], axis=1)
        omega = np.array([mode.omega.real for mode in modes])
        weights = 1.0 / np.array([4.0 * mode.total_energy for mode in modes])                   # 1 / x^H K0 x
        scale = np.sqrt(omega * weights)

        def coupling(velocity):
            """sqrt(omega_a omega_b) x_a^H K1 x_b in the scaled basis [rad/s]."""
            product = eta.conj().T @ (self._coupling_matrix(rest, velocity) @ phi)
            return 1j * (product - product.conj().T) * scale[:, None] * scale
        total = coupling(self.velocity(rest.space))
        sources, parts = [], []
        for source, velocity in self.single_flows():
            sources.append(source)
            parts.append(coupling(velocity))
        energies = (rest.flux_stiffness @ phi, rest.restoring_matrix @ eta)
        if self.outline:
            return self._ring_rows(eigen_solve, rest, omega, weights, energies, sources, parts, total)
        rows, notes = [], []
        turning = coupling(self._rigid_rotation(rest.space))
        solved = [(mode.frequency, *self._shares(mode, rest, energies, weights)) for mode in eigen_solve.modes]
        levels, states = np.linalg.eigh(np.diag(omega) + total)                                  # between all modes in hand
        for pair in self._pairs(omega, notes):
            first, second = pair
            sense = math.copysign(1.0, turning[first, second].imag)
            still = (omega[second] - omega[first]) / (2.0 * math.pi)
            low, high = np.sort(np.argsort(-(np.abs(states[pair]) ** 2).sum(axis=0), kind='stable')[:2])
            size = (levels[high] - levels[low]) / (2.0 * math.pi)
            direction = math.copysign(1.0, total[first, second].imag * sense)
            matches = sorted(solved, key=lambda entry: -float(entry[1][pair].sum()))[:2]
            full, frequency = None, float(omega[pair].mean()) / (2.0 * math.pi)
            if len(matches) == 2 and all(entry[1][pair].sum() >= MATCH_WEIGHT for entry in matches):
                upper, lower = sorted(matches, key=lambda entry: -entry[0])
                state = upper[2][pair]
                turn = float((state.conj() @ turning[np.ix_(pair, pair)] @ state).real)
                full = math.copysign(upper[0] - lower[0], turn if turn else 1.0)
            else:
                notes.append(f'the pair at {frequency:.6g} Hz was not found complete in the solve with flow: ask the study '
                             'for more resonances')
            rows.append((first + 1, frequency, 'total', 0, None, None, None, still, direction * size, full))
            for source, part in zip(sources, parts):
                rows.append((first + 1, frequency, *source, still, 2.0 * part[first, second].imag * sense / (2.0 * math.pi),
                             None))
        if not rows:
            notes.append('no two resonances at rest lie close enough together to be a pair of waves running in opposite '
                         'senses')
        return rows, notes

    @staticmethod
    def _shares(mode, rest, energies, weights) -> tuple:
        """(share of the energy (k,), coefficient (k,)) of a solved mode on the scaled modes at rest; energies: K0 x of
        those as (phi part, eta part)."""
        overlap = (energies[0].conj().T @ mode.phi_amplitude + energies[1].conj().T @ mode.eta) * np.sqrt(weights)
        own = (np.vdot(mode.phi_amplitude, rest.flux_stiffness @ mode.phi_amplitude)
               + np.vdot(mode.eta, rest.restoring_matrix @ mode.eta)).real
        return np.abs(overlap) ** 2 / own, overlap

    def _rigid_rotation(self, space) -> np.ndarray:
        """(m, q, 2) flow 1 rad/s x (z x (x - centre)): the sense of a wave."""
        points = space.points
        centre = np.array([space.integral(points[..., axis]) for axis in (0, 1)]) / space.area
        return turned(points - centre)

    @staticmethod
    def _pairs(omega, notes) -> list:
        """(2,) mode numbers of neighbours at rest within PAIR_TOLERANCE; larger groups are left out."""
        close = np.diff(omega) < PAIR_TOLERANCE * omega[1:]
        groups = np.split(np.arange(len(omega)), np.flatnonzero(~close) + 1)
        for group in groups:
            if len(group) > 2:
                notes.append(f'{len(group)} resonances at rest crowd at {omega[group[0]] / (2.0 * math.pi):.6g} Hz: which of '
                             'them form pairs cannot be told, they are left out')
        return [group for group in groups if len(group) == 2]

    def _reversed_modes(self, count) -> tuple:
        """Modes of the film with every flow turned around: those of order -m in the present flow."""
        solver = self.solver
        self._sense = -1.0
        try:
            film = solver.new_film()
        finally:
            self._sense = 1.0
        return solve_film_modes(film, solver.target_frequency, count, eigen_solver=solver.eigen_solver).modes

    def _ring_rows(self, eigen_solve, rest, omega, weights, energies, sources, parts, total) -> tuple:
        """Splitting on an outline: +m against -m, which is +m in the opposite flow."""
        def nearest(shares):
            """The solved modes with the largest share of each mode at rest; None below MATCH_WEIGHT."""
            table = np.array([share for _, share in shares]).reshape(len(shares), len(omega))
            best = table.argmax(axis=0) if len(shares) else np.zeros(len(omega), dtype=np.int64)
            return [shares[index][0] if len(shares) and table[index, k] >= MATCH_WEIGHT else None
                    for k, index in enumerate(best)]
        along, back = (nearest([(mode, self._shares(mode, rest, energies, weights)[0]) for mode in modes])
                       for modes in (eigen_solve.modes, self._reversed_modes(len(omega))))
        rows, notes = [], []
        for number, (frequency, same, other) in enumerate(zip(omega / (2.0 * math.pi), along, back)):
            full = None if same is None or other is None else same.frequency - other.frequency
            if full is None:
                notes.append(f'the wave at {frequency:.6g} Hz was not found in both senses: ask the study for more '
                             'resonances')
            rows.append((number + 1, float(frequency), 'total', 0, None, None, None, 0.0,
                         float(total[number, number].real / math.pi), full))
            for source, part in zip(sources, parts):
                rows.append((number + 1, float(frequency), *source, 0.0, float(part[number, number].real / math.pi), None))
        return rows, notes
