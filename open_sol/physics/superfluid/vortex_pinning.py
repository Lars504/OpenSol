"""Pinning of point vortices on a superfluid film: sites of a smooth potential that hold one vortex each (PinSites), a
rough surface that holds slow vortices anywhere (SurfacePinning), the rules by which a vortex is caught and torn off
(Pinning), and the energy that keeps a vortex at a wall. Host numpy, no flow solver: vortex_motion.py hands the
velocities in."""
# Site. A place where the film is thinner (or bent) over a radius b far below the mesh. Model potential, compact and
# with a continuous slope, of a vortex of n quanta at the distance r = x b from the centre:
#   E_pin = -n^2 U (1 - x^2)^2 for x < 1, else 0;   U > 0 attracts, U < 0 repels.
# Its force F = -grad E_pin acts on the vortex like one more superfluid velocity (the Magnus force balances it, D =
# rho_s d):
#   u_pin = z x F / (kappa n D) = -(4 n U / (kappa D b)) x (1 - x^2) theta^: small orbits turn with Omega_0 = 4 |n| U /
#   (kappa D b^2) against the sense of the vortex.
# Largest force PIN_FORCE n^2 U / b at x = 1 / sqrt(3), so that a flow faster than v_c = PIN_FORCE |n| U / (kappa D b)
# tears the vortex off. In a flow w (load l = |w| / v_c < 1) the energy along the unit vector e = -sign(n) z x w^ is
#   H = -n^2 U [(1 - x^2)^2 + PIN_FORCE l x]:   rest at x1 = (2 / sqrt 3) sin(t), saddle at x2 = (2 / sqrt 3) sin(pi / 3
#   - t), t = asin(l) / 3.
# Depth of a disk of the thickness h + dh in a film h: U = -rho_s kappa^2 dh ln(b / a0) / (4 pi), exact for the energy
# in its middle against far away; the shape between is a choice, as is U ~ n^2 for all kinds of sites.
#
# Holding. A free vortex circles in the potential at constant energy and never settles; with a friction of 1e-6 it
# would take 1e6 turns. What stops it in a real film is the sound it sends out, which is not in the model. So a vortex
# that comes within the capture radius of an empty site with a load below REPIN is HELD: it sits at the centre of the
# site (its true place is off by x1 b, `rest_offset`), and the energy it had more is booked as capture_loss. The
# condition: the energy falls, or the vortex is on a closed path already (then the shift to the centre may cost up to
# 0.3 n^2 U, booked with its sign); one that would only pass at the rim is left alone. It is free again, at the
# centre, once the load exceeds 1.
# Rough surface: dry friction. A free vortex carried slower than REPIN |n| v_s is held where it is, at once or, with a
# mean free path L, with the probability 1 - exp(-dx / L) on a way dx; it is free again above |n| v_s (the picture of
# Y. P. Sachkou et al., Science 366, 1480 (2019), supplement S3.4). A vortex torn off a site may be held by the
# surface.
#
# Wall. A vortex at the small distance s from a wall with the flow v along it: dE = e0 ln(2 s / a0) - kappa D v s, e0 =
# kappa^2 D / (4 pi); top at s* = kappa / (4 pi v), height e0 [ln(kappa / (2 pi a0 v)) - 1].
import math
from dataclasses import dataclass

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_flow import turned

PIN_FORCE = 8.0 / (3.0 * math.sqrt(3.0))       # largest slope of (1 - x^2)^2
REPIN = 0.95                                   # load below which a vortex is held: at 1 it would flicker
FREE, SURFACE = -1, -2                         # `held`: moves, held by the rough surface; >= 0: the site that holds it
STEPS_PER_TURN = 20                            # of the mover, at least, for a free vortex that circles in a site
SITE_GAP = 0.5                                 # x the radius, twice the longest step across a site: a capture radius
                                               # crossed on a shorter way than half of this may go unnoticed
SITE_ERROR = 30.0                              # x the error per step (vortex_motion.POSITION_TOLERANCE) in a site
OVERLAP = 1e-9                                 # of the radii: sites that touch are no overlap
LEDGER = ('friction_loss', 'work', 'capture_loss', 'removal_loss', 'release_work', 'shaking_loss',
          'mesh_work', 'mesh_work_sum', 'mesh_work_largest', 'turnover')        # the last four: vortex_energy.py
_REACH = 2.0 / math.sqrt(3.0)


def new_ledger() -> dict:
    """Energies [J] booked so far, all 0 (vortex_motion.py says what they are)."""
    return dict.fromkeys(LEDGER, 0.0)


def step_depth(superfluid_density, thickness_change, radius, core_radius):
    """U [J] of a disk of `radius` [m] where the film is thicker by thickness_change [m] (< 0: thinner, attracts);
    superfluid_density rho_s [kg/m^3]."""
    return (-superfluid_density * CIRCULATION_QUANTUM ** 2 * thickness_change * np.log(radius / core_radius)
            / (4.0 * math.pi))


def release_distance(speed):
    """s* [m] from a wall at which a vortex in the flow `speed` [m/s] > 0 along it is neither drawn in nor carried
    off."""
    return CIRCULATION_QUANTUM / (4.0 * math.pi * speed)


def wall_barrier(mass, speed, core_radius):
    """Energy [J] that a vortex of one quantum needs to leave a straight wall with the flow `speed` [m/s] along it (inf
    without flow, 0 where the flow does it alone); mass D = rho_s d [kg/m^2]."""
    with np.errstate(divide='ignore'):
        height = np.log(CIRCULATION_QUANTUM / (2.0 * math.pi * core_radius * np.asarray(speed, dtype=np.float64))) - 1.0
    return CIRCULATION_QUANTUM ** 2 * mass / (4.0 * math.pi) * np.maximum(height, 0.0)


class PinSites:
    """p sites (module header): positions (p, 2) [m], radii b (p,) [m], depths U (p,) [J] of one quantum, capture_radii
    (p,) [m] <= b, names (p,) for messages. Sites do not overlap, so at most one acts on a vortex. `site` below: (n,)
    int, `mass`: (n,) D [kg/m^2] at the vortices."""

    def __init__(self, positions, radii, depths, capture_radii=None, names=None):
        from scipy.spatial import cKDTree
        self.positions = np.array(positions, dtype=np.float64).reshape(-1, 2)
        self._take(radii, depths, capture_radii, names)
        # one tree per power of 2 of the radius: a few large sites then do not widen the search among many small ones
        size = np.floor(np.log2(self.radii / self.radii.min())).astype(np.int64)
        self._groups = []
        for own in (np.flatnonzero(size == number) for number in np.unique(size)):
            radii = self.radii[own]
            self._groups.append((own, cKDTree(self.positions[own]), float(radii.min()), float(radii.max())))
        self._refuse_overlap(size)

    def _take(self, radii, depths, capture_radii, names) -> None:
        """What the sites at `positions` are, checked."""
        count = len(self.positions)
        self.radii, self.depths = (np.array(np.broadcast_to(np.asarray(values, dtype=np.float64), (count,)))
                                   for values in (radii, depths))
        self.capture_radii = (self.radii.copy() if capture_radii is None else
                              np.array(np.broadcast_to(np.asarray(capture_radii, dtype=np.float64), (count,))))
        self.names = [str(name) for name in (range(1, count + 1) if names is None else names)]
        if not count or len(self.names) != count:
            raise ValueError(f'vortex pinning: {count} sites with {len(self.names)} names')
        if not (np.isfinite(self.positions).all() and np.isfinite(self.radii).all() and (self.radii > 0.0).all()):
            raise ValueError('vortex pinning: a site needs a finite place and a radius > 0')
        if not (np.isfinite(self.depths).all() and (self.depths != 0.0).all()):
            raise ValueError('vortex pinning: the depth of a site must be finite and not 0')
        if not ((self.capture_radii > 0.0) & (self.capture_radii <= self.radii * (1.0 + OVERLAP))).all():
            raise ValueError('vortex pinning: a capture radius must be > 0 and not larger than the radius of its site')

    def __len__(self) -> int:
        return len(self.radii)

    def _refuse_overlap(self, size) -> None:
        for own, tree, _, largest in self._groups:
            above = np.flatnonzero(size >= size[own[0]])                    # each pair from its larger site
            for first, found in zip(above, tree.query_ball_point(self.positions[above], self.radii[above] + largest)):
                others = own[np.asarray(found, dtype=np.int64)]
                others = others[others != first]
                apart = np.linalg.norm(self.positions[others] - self.positions[first], axis=1)
                bad = np.flatnonzero(apart < (self.radii[first] + self.radii[others]) * (1.0 - OVERLAP))
                if len(bad):
                    second = int(others[bad[0]])
                    places = ["'{}' at ({:.6g}, {:.6g}) m".format(self.names[index], *self.positions[index])
                              for index in (first, second)]
                    raise ValueError(f'vortex pinning: the sites {places[0]} and {places[1]} overlap: move them apart, '
                                     'or draw one site for both')

    def nearest(self, points) -> tuple:
        """(site (n,), distance to its centre (n,) [m]) of the site with the nearest rim, the one around the point if
        any."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        site, distance = np.zeros(len(points), dtype=np.int64), np.full(len(points), np.inf)
        rim = np.full(len(points), np.inf)
        for own, tree, smallest, largest in self._groups:
            found, index = tree.query(points)
            index = own[index]
            gap = found - self.radii[index]
            if smallest < largest:          # another one may have a nearer rim: its centre lies within gap + largest
                for row in np.flatnonzero(self.radii[index] < largest):
                    near = own[np.asarray(tree.query_ball_point(points[row], gap[row] + largest), dtype=np.int64)]
                    if len(near):
                        away = np.linalg.norm(self.positions[near] - points[row], axis=1)
                        best = int(np.argmin(away - self.radii[near]))
                        if away[best] - self.radii[near[best]] < gap[row]:
                            index[row], found[row] = near[best], away[best]
                            gap[row] = away[best] - self.radii[near[best]]
            better = gap < rim
            site[better], distance[better], rim[better] = index[better], found[better], gap[better]
        return site, distance

    def _offset(self, points, site) -> tuple:
        """((n, 2) [m] slope of half the squared distance to the centres of sites (n,): on a plane the way from there,
        that distance squared (n,) [m^2])."""
        away = np.asarray(points, dtype=np.float64).reshape(-1, 2) - self.positions[site]
        return away, (away ** 2).sum(axis=1)

    def _shape(self, points) -> tuple:
        """(site (n,), offset from its centre / b (n, 2), 1 - x^2 (n,), 0 outside)."""
        site = self.nearest(points)[0]
        away, square = self._offset(points, site)
        return site, away / self.radii[site][:, None], np.maximum(1.0 - square / self.radii[site] ** 2, 0.0)

    def energy(self, points, quanta) -> np.ndarray:
        """(n,) E_pin [J] of vortices of quanta (n,) at points (n, 2)."""
        site, _, shape = self._shape(points)
        return -np.square(quanta) * self.depths[site] * shape ** 2

    def force(self, points, quanta) -> np.ndarray:
        """(n, 2) F = -grad E_pin [N]."""
        site, offset, shape = self._shape(points)
        return (-4.0 * np.square(quanta) * self.depths[site] / self.radii[site] * shape)[:, None] * offset

    def critical_speed(self, site, quanta, mass) -> np.ndarray:
        """(n,) v_c [m/s]: the fastest flow in which the site holds the vortex; 0 for a site that repels."""
        return (PIN_FORCE * np.abs(quanta) * np.maximum(self.depths[site], 0.0)
                / (CIRCULATION_QUANTUM * mass * self.radii[site]))

    def orbit_rate(self, site, quanta, mass) -> np.ndarray:
        """(n,) Omega_0 [rad/s] >= 0 of small orbits without flow (sense: module header)."""
        return 4.0 * np.abs(quanta * self.depths[site]) / (CIRCULATION_QUANTUM * mass * self.radii[site] ** 2)

    def _load(self, site, quanta, mass, speed) -> np.ndarray:
        limit = self.critical_speed(site, quanta, mass)
        return np.divide(speed, limit, out=np.full(np.shape(limit), np.inf), where=limit > 0.0)

    def rest_offset(self, site, quanta, mass, velocity) -> np.ndarray:
        """(n, 2) [m] from the centre to the place where a flow `velocity` (n, 2) [m/s] leaves the vortex at rest; NaN
        where there is none (load > 1, a site that repels)."""
        velocity = np.asarray(velocity, dtype=np.float64)
        speed = np.linalg.norm(velocity, axis=1)
        load = self._load(site, quanta, mass, speed)
        place = _REACH * np.sin(np.arcsin(np.minimum(load, 1.0)) / 3.0) * self.radii[site]
        place[load > 1.0] = np.nan
        direction = velocity / np.where(speed > 0.0, speed, 1.0)[:, None]
        return -(np.sign(quanta) * place)[:, None] * turned(direction)

    def barrier(self, site, quanta, mass, speed) -> np.ndarray:
        """(n,) [J] between the place of rest and the saddle over which the vortex leaves in a flow `speed` (n,) [m/s]:
        n^2 U without flow, 0 from the critical speed on."""
        load = np.minimum(self._load(site, quanta, mass, np.asarray(speed, dtype=np.float64)), 1.0)
        turn = np.arcsin(load) / 3.0
        rest, saddle = _REACH * np.sin(turn), _REACH * np.sin(math.pi / 3.0 - turn)
        height = (1.0 - rest ** 2) ** 2 - (1.0 - saddle ** 2) ** 2 + PIN_FORCE * load * (rest - saddle)
        return np.square(quanta) * np.maximum(self.depths[site], 0.0) * np.maximum(height, 0.0)

    def catches(self, site, points, quanta, mass, velocity) -> tuple:
        """((n,) bool: the vortex at the point lies on a closed path in the site, (n,) bool: on one, or its energy falls
        when it goes to the centre) in the flow `velocity` (n, 2), taken as uniform over the site."""
        speed = np.linalg.norm(velocity, axis=1)
        load = self._load(site, quanta, mass, speed)
        away, square = self._offset(points, site)
        offset, square = away / self.radii[site][:, None], square / self.radii[site] ** 2
        direction = -np.sign(quanta)[:, None] * turned(velocity) / np.where(speed > 0.0, speed, 1.0)[:, None]
        along, holds = (offset * direction).sum(axis=1), (load < 1.0) & (square < 1.0)
        tilt = PIN_FORCE * np.where(holds, load, 0.0)
        saddle = _REACH * np.sin(math.pi / 3.0 - np.arcsin(np.where(holds, load, 0.0)) / 3.0)
        energy = -np.maximum(1.0 - square, 0.0) ** 2 - tilt * along                          # H / (n^2 U)
        closed = holds & (energy < -(1.0 - saddle ** 2) ** 2 - tilt * saddle) & (along < saddle)
        return closed, closed | (holds & (energy >= -1.0))


@dataclass(frozen=True)
class SurfacePinning:
    """Rough surface: critical_velocity v_s [m/s] of one quantum, mean_free_path L [m] (None: held at once)."""
    critical_velocity: float
    mean_free_path: float | None = None

    def __post_init__(self):
        for name in ('critical_velocity', 'mean_free_path'):
            value = getattr(self, name)
            if value is None and name == 'mean_free_path':
                continue
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f'vortex pinning: {name} of a rough surface must be > 0, got {value!r}')


class Pinning:
    """What holds the vortices of one film: sites (PinSites | None), surface (SurfacePinning | None). capture False: a
    site never catches a vortex (one that is held from the start stays until it is torn off). seed: of the ways on a
    rough surface. ledger: energies booked by the mover (vortex_motion.py). temperature [K] is kept for readers, thermal
    release is not built."""

    def __init__(self, sites=None, surface=None, capture=True, temperature=None, seed=1):
        self.sites, self.surface, self.capture = sites, surface, bool(capture)
        self.temperature, self.seed = temperature, int(seed)
        self.reset()

    def reset(self) -> None:
        """Back to the start of a run."""
        self.ledger, self.random = new_ledger(), np.random.default_rng(self.seed)

    def solution_state(self) -> dict:
        return {'ledger': dict(self.ledger), 'random': self.random.bit_generator.state}

    def restore_solution(self, state) -> None:
        self.ledger = dict(state['ledger'])
        self.random.bit_generator.state = state['random']

    # ---- forces ----
    def pin_velocity(self, vortices, mass, positions=None) -> np.ndarray:
        """(n, 2) u_pin [m/s] of the sites at the vortices of a VortexArray (or at other positions of them)."""
        positions = vortices.positions if positions is None else positions
        if self.sites is None or not len(positions):
            return np.zeros((len(positions), 2))
        force = self.sites.force(positions, vortices.quanta)
        return turned(force) / (CIRCULATION_QUANTUM * vortices.quanta * mass)[:, None]

    def energies(self, positions, quanta) -> np.ndarray:
        """(n,) E_pin [J]."""
        if self.sites is None or not len(positions):
            return np.zeros(len(positions))
        return self.sites.energy(positions, quanta)

    # ---- steps of the mover ----
    def room(self, positions) -> np.ndarray:
        """(n,) [m] length against which the mover measures its errors near the sites: SITE_ERROR x that over which they
        vary at the vortices."""
        if self.sites is None:
            return np.full(len(positions), np.inf)
        site, distance = self.sites.nearest(positions)
        return SITE_ERROR * np.maximum(distance, self.sites.radii[site])

    def step_limit(self, positions, velocities) -> float:
        """Longest step [s] in which no vortex can jump over a site or its capture radius (inf: no limit)."""
        speeds = np.linalg.norm(velocities, axis=1)
        if self.sites is None or not speeds.any():
            return math.inf
        site, distance = self.sites.nearest(positions)
        gap = np.full(len(positions), np.inf)
        for reach in (self.sites.radii, self.sites.capture_radii) if self.capture else (self.sites.radii,):
            gap = np.minimum(gap, np.maximum(np.abs(distance - reach[site]), SITE_GAP * reach[site]))
        moving = speeds > 0.0
        return 0.5 * float((gap[moving] / speeds[moving]).min())

    def refuse_orbits(self, vortices, carried, mass, duration, max_steps, name) -> None:
        """RuntimeError when a free vortex on a closed path in a site needs more than max_steps steps for duration
        [s]."""
        free = np.flatnonzero(vortices.held == FREE)
        if self.sites is None or not len(free):
            return
        points, quanta = vortices.positions[free], vortices.quanta[free]
        site, distance = self.sites.nearest(points)
        closed = self.sites.catches(site, points, quanta, mass[free], carried[free])[0]
        rate = self.sites.orbit_rate(site, quanta, mass[free]) * (1.0 - np.square(distance / self.sites.radii[site]))
        steps = np.where(closed, rate * duration / (2.0 * math.pi) * STEPS_PER_TURN, 0.0)
        worst = int(np.argmax(steps))
        if steps[worst] > max_steps:
            load = np.linalg.norm(carried[free[worst]]) / self.sites.critical_speed(site, quanta, mass[free])[worst]
            raise RuntimeError(
                f"{name}: vortex {int(vortices.numbers[free[worst]])} circles freely in the pinning site "
                f"'{self.sites.names[site[worst]]}' at {rate[worst] / (2.0 * math.pi):.3g} turns per second (flow "
                f'{load:.2g} x the critical velocity): {duration:.3g} s would take more than {max_steps} steps. Let '
                f'the site hold it (capture at its radius, one vortex per site, below {REPIN} x the critical speed), '
                'shorten the time, or take a wider or shallower site')

    # ---- changes of state ----
    def transitions(self, vortices, carried, mass, time, paths) -> list:
        """Hold and tear off vortices of a VortexArray, each at most once: sets `held` and moves those a site catches to
        its centre (a new array `positions`). carried (n, 2) [m/s]: superfluid velocity at the vortices without the
        pins; paths (n,) [m]: way since the last call. Returns the events (dicts, vortex_motion.VortexArray), to be
        appended by the caller, who also books the energy."""
        sites, surface, events = self.sites, self.surface, []
        before, quanta = vortices.held.copy(), vortices.quanta
        speed = np.linalg.norm(carried, axis=1)

        def note(kind, index, site=None):
            events.append(vortices.event(time, kind, index, **({} if site is None else {'site': int(site) + 1})))
        if sites is not None:
            on_site = np.flatnonzero(before >= 0)
            limit = sites.critical_speed(before[on_site], quanta[on_site], mass[on_site])
            for index in on_site[speed[on_site] > limit]:
                vortices.held[index] = FREE
                note('release', index, before[index])
            if self.capture:
                self._capture(vortices, carried, mass, before, note)
        if surface is not None:
            total = np.linalg.norm(carried + self.pin_velocity(vortices, mass), axis=1) if sites is not None else speed
            limit = surface.critical_velocity * np.abs(quanta)
            for index in np.flatnonzero((before == SURFACE) & (total > limit)):
                vortices.held[index] = FREE
                note('release', index)
            slow = np.flatnonzero((before == FREE) & (vortices.held == FREE) & (total < REPIN * limit))
            if surface.mean_free_path is not None and len(slow):
                slow = slow[paths[slow] > 0.0]
                slow = slow[self.random.random(len(slow)) < -np.expm1(-paths[slow] / surface.mean_free_path)]
            for index in slow:
                vortices.held[index] = SURFACE
                note('capture', index)
        return events

    def _capture(self, vortices, carried, mass, before, note) -> None:
        """Let empty sites hold the free vortices within their capture radius, the nearest first."""
        sites, positions = self.sites, vortices.positions
        free = np.flatnonzero(before == FREE)
        if not len(free):
            return
        site, distance = sites.nearest(positions[free])
        near = distance <= sites.capture_radii[site]
        free, site, distance = free[near], site[near], distance[near]
        if not len(free):
            return
        taken = set(vortices.held[vortices.held >= 0].tolist())
        stuck = np.flatnonzero(before == SURFACE)                           # held by the rough surface inside a site
        if len(stuck):
            around, apart = sites.nearest(positions[stuck])
            taken.update(around[apart < sites.radii[around]].tolist())
        quanta, own_mass, flow = vortices.quanta[free], mass[free], carried[free]
        slow = np.linalg.norm(flow, axis=1) < REPIN * sites.critical_speed(site, quanta, own_mass)
        slow &= sites.catches(site, positions[free], quanta, own_mass, flow)[1]
        moved = positions.copy()
        for row in np.argsort(distance, kind='stable'):
            if slow[row] and int(site[row]) not in taken:
                index = free[row]
                taken.add(int(site[row]))
                vortices.held[index], moved[index] = site[row], sites.positions[site[row]]
                note('capture', index, site[row])
        vortices.positions = moved

    def shake(self, vortices, carried, mass, duration, friction) -> None:
        """Book as shaking_loss what friction takes from the vortices that sites hold while their place of rest moves
        with the flow (last call: `duration` [s] ago). A report only: held vortices stay at the centre and the waves do
        not feel it. friction: a number, or one per vortex."""
        rests = np.full((len(vortices), 2), np.nan)
        on_site = np.flatnonzero(vortices.held >= 0)
        if len(on_site) and np.any(friction):
            site, quanta, own_mass = vortices.held[on_site], vortices.quanta[on_site], mass[on_site]
            rests[on_site] = self.sites.rest_offset(site, quanta, own_mass, carried[on_site])
            moved = ((rests[on_site] - vortices.rests[on_site]) ** 2).sum(axis=1)
            known = np.isfinite(moved)
            power = np.abs(quanta) * own_mass * moved
            if np.ndim(friction):
                power, friction = power * friction[on_site], 1.0
            self.ledger['shaking_loss'] += float(friction * CIRCULATION_QUANTUM / duration * power[known].sum())
        vortices.rests = rests
