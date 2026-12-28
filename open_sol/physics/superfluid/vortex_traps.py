"""VortexTraps: where the uneven thickness of a planar superfluid film at rest holds a vortex, how firmly and for how
long: the energy of one vortex over the film, its minima, the passes out of them, escape by heat. Host numpy."""
# Energy. W(x) = energy of the flow with one vortex of quantum n = +-1 at x less that without it, hole currents kept
# (vortex_flow.py "Kinetic energy"); D = rho_s d of the film at rest with everything that shapes it (light, substrate,
# gravity, fountain pressure and rho_s(T) of heat: vortex_light.py), other free vortices left out. On a nearly flat
# film, e0 = kappa^2 / (4 pi):
#   W ~ e0 D ln(c / a0),   c the conformal radius of the film ((R^2 - r^2) / R on a disk),
# and a ripple dD exp(j k x) adds e0 dD [ln(2 / (k a0)) - gamma_E] (int dD v^2 / 2 over the flow kappa / (2 pi r)
# outside the core): the logarithm ends at the length of the pattern. The force -(rho_s kappa^2 / 4 pi) ln(l / a0) grad
# d towards thin film is eq. 65 of A. M. Turner, V. Vitelli, D. R. Nelson, Rev. Mod. Phys. 82, 1301 (2010)
# (arXiv:0807.0413). That light holds a vortex this way combines this with the optical potential of the film; no
# published measurement or calculation is known.
#
# Motion law, the one vortex_motion.py integrates, with s = sign n, friction a, a', g = 1 / (kappa D), J = z x:
#   x' = -M grad W,   M = g [a + s (1 - a') J],   dW / dt = -g a |grad W|^2.
# In a minimum with the curvatures H the vortex circles against its own sense with g (1 - a') sqrt(det H) and settles at
# the slowest decay of -M H. A flow u past it adds the force kappa D |u|: escape_speed = largest slope of W on the
# straight way to the lowest pass / (kappa D): a flow of the least favourable direction that rises slowly. A sudden one
# starts an orbit: with tiny friction 0.72 of it carries the vortex over a sine wall (1 - cos x = x sin x where it
# turns, there sin x = 0.72).
#
# Escape by heat, barrier B = W(pass) - W(minimum), T of the film at the trap, noise of the strength of the friction:
#  saddle     k = P Y(delta / P) (lambda / 2 pi) sqrt(det H_min / |det H_pass|) exp(-B / kT) / A, lambda > 0 the growing
#             eigenvalue of -M H_pass (J. S. Langer, Ann. Phys. 54, 258 (1969); for a mobility with an antisymmetric
#             part C. Landim, M. Mariani, I. Seo, arXiv:1701.00985). Its limit for a -> 0 does not depend on a, but a
#             vortex that loses less than kT per orbit does not refill the states at the pass as fast as they empty:
#               delta = energy lost in one orbit near the pass / kT = (a / (1 - a')) <1 / I>^-1 / kT,
#               I(E) = int |grad W| dl along the orbit of energy E, <..> = the mean with the weight exp(-(B - E) / kT),
#               Y = exp[(1 / 2 pi) int ln(1 - exp(-delta (x^2 + 1/4))) dx / (x^2 + 1/4)]
#             (V. I. Mel'nikov, S. V. Meshkov, J. Chem. Phys. 85, 1018 (1986)): Y = 1 for large, delta for small
#             delta: k ~ a then, however many passes there are.
#             P = number of passes an orbit meets, one h above the lowest counted as exp(-h / kT), each less the wall
#             beside it: P = sum over the minima - sum over the maxima of exp(-h / kT) along the rim of the basin. They
#             share the loss: exact for equal passes, the way from one to the next is one step of the equation behind Y.
#             A >= 1, the room in side hollows of the basin: int exp(-W / kT) dA over all of it / over its main part.
#             Simulated escapes agree (one and two passes, delta 1e-3 to 40).
#  ring       A round trap has a ring of passes at the distance l, det H_pass = 0. Only friction drives a vortex
#             outwards there, for any size of a: with c the curvature across, where the whole rim lies within
#             ROUND kT, u = half its height / kT:
#               k = (g a) 2 pi l exp(-u) I_0(u) sqrt(kT c / 2 pi) sqrt(det H_min) / (2 pi kT) exp(-B / kT) / A.
#  slow_loss  walls between the passes below CLEAR kT and delta < SLOW P: the saddle rate with the limit g (1 - a')
#             sqrt(det H_min) / 2 pi of the fraction, which needs no curvature at the pass.
#  else no rate: neither_saddle_nor_ring, or no_pass (the energy falls to the sides there too). Without a loss per orbit
#  from the map: loss_unknown, no time_held.
# held_at_least = 1 / the rate without the factor Y. The vortex that got out is taken as gone. Below SHALLOW kT nothing
# is given. The mobility is that at the minimum.
#
# Rings. Under an even ring of light the minimum is a closed valley, W equal along it but for some ripple (also that of the
# mesh). It is found on the map: the points below some level around a minimum enclose a hill, or a hole of the film, that
# rises as far above that level as the level lies above the bottom. On rays from the middle of the hill exact solves give the
# bottom W_v and the crest W_c of its way out as closed lines, between the rays by trigonometric interpolation. B = min W_c -
# min W_v. A bright ring with 2 M spots has 2 M waves along it, too many for a ray on each side of every one: the waves
# are read off the map, and the number of rays is such that every one of them shows as another slow wave (`_Waves`). The
# vortex moves along the valley without a barrier worth the name, so the rates above take for
#   sqrt(det H_min)   2 pi kT / int exp(-(W_v - min W_v) / kT) sqrt(2 pi kT / c_v) dl,    c_v the curvature across it,
# with l the mean radius of the crest: for equal rays the k of the first-passage integral of the radius. A minimum on the
# bottom has a row of its own where it holds more than HOLLOW kT and RIPPLE B. The same rays give the crest around a point
# trap whose passes look alike (curvature along the crest below LEVEL of that across it).
#
# Search. W on all points of the film: e0 <D> ln(c / a0) with the nearest edge for c, and for the change dD of D the
# ripple formula above, where waves longer than the distance to the edge get D ln(c / a0) instead: ln(k^2) becomes
# (lam ln lam - p ln p) / (lam - p), lam = -lap, p = (2 exp(-gamma_E) / c)^2, by resolvents (-lap + s)^-1 (trapezoidal
# rule in ln s). Then the difference from exact solves at some places, as a smooth surface (thin plate). The points in
# rising order fill basins (watershed). Where two meet, the shallower one has its way out: into the deeper one. The
# deeper one goes on with the other as a part of it, until it meets one as deep (within a hollow) or an edge. A hollow
# shallower than max(ripples of the mesh, HOLLOW kT; at T = 0 EVEN x the depth of its host) is no trap but part of its
# host. The deepest traps are refined with exact solves (Newton, slopes from the velocity of the vortex, curvatures from
# their differences; at the minimum in the end from a polynomial through W and slopes within the trap: where a dip
# is narrow against the way to the pass, differences over a tenth of that way gave 9 % too low a frequency, the
# polynomial 1 %, both against the exact W of a round film). All numbers of the table come from these, but the loss per
# orbit, the count of passes and the room in side hollows, which are read off the map, stretched to the exact depth.
# The map is good to 1e-3 e0 D over a shallow dip inside a disk, to 0.03 e0 D over a strong ring of light at its rim,
# to 0.2 e0 D near the corners of a small plate.
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.constants import K_B
from .laws import CIRCULATION_QUANTUM
from .vortex_flow import FilmEdges, FilmFlow, turned
from .vortex_light import SHARE_COLUMNS, LightShares, film_mass, film_temperature, is_warmed, return_flow_texts
from .vortex_orbits import powers, smooth_energy, spread_points

SAMPLES = 50                   # places of exact solves behind the map
LOG_STEP = 2.0                 # of the trapezoidal rule in ln s: error 6e-4
LOG_TAIL = 4.0                 # beyond the range of k^2 on the mesh
NOISE = (1e-3, 1e-4)           # basins flatter than these x (range of the pattern part, e0 D) are ripples of the mesh
DIFFERENCE = (0.3, 0.1)        # x element size, x distance minimum - pass (the larger one): step of the curvatures
FIT_SAMPLES, FIT_DEGREE = 24, 6                # exact solves and polynomial behind the curvature of a point trap ..
FIT_REACH = 0.25, 0.4          # .. within this x the distance to the pass, across a narrow one up to this x the depth
FIT_ELEMENTS, FIT_WIDEST = 2.0, 1.6            # .. but at least this x the element size, widened this much at most
FIT_ERRORS = 3.0               # true error of the root of its determinant / that by the scatter of the fit (22 meshes)
GOOD, USEFUL = 0.03, 0.08      # that error: larger ones are told; above the second the differences are better
FINE = 2.5                     # elements within the radius of the fit that are good
NEWTON_STEPS, NEWTON_ERROR = 9, 1e-2           # x element size
SOFT = 1e-3                    # x the largest curvature: smaller ones count as this in a Newton step
ESCAPE_SAMPLES = 7             # places on the way out
SHALLOW = 3.0                  # x kT
ROUND, CLEAR, SLOW = 0.1, 2.0, 0.3             # module header
HOLLOW, EVEN = 1.0, 0.05       # module header "Search"
LEVEL = 0.05                   # x the curvature across: a pass that falls faster than this to its sides is none
RING_LEVELS = 0.003, 0.01, 0.03, 0.07, 0.15, 0.3, 0.45     # x the depth: heights above the bottom at which a ring is looked for
RIPPLE = 0.01                  # x the depth of a ring: shallower hollows of its bottom are no traps, lower hills no middle
RING_RAYS, MOST_RAYS, RAY_POINTS = 24, 96, 100     # rays of exact solves around a ring, points of the map along a ray
LINE_POINTS = 384, 1536        # least and most points of a _Line, rays of the map
WAVE_SHARE = 0.03, 0.1         # a wave along a ring counts above these x (strongest one, k_B T)
MOST_EXITS = 200               # deepest ways out that are searched for rings
FEW_ELEMENTS, FEW_THICKNESSES = 2.0, 5.0       # distance minimum - pass, in longest edges of an element and in film
#                                                thicknesses, below which a warning follows (2 edges: 1 % in the depth)
LONGEST = 690.0                # ln of the longest time given
_EULER = 0.5772156649015329
_PIECES = {3: ((0, 1, 2),), 6: ((0, 5, 4), (1, 3, 5), (2, 4, 3), (3, 4, 5))}     # flat triangles of a P1 / P2 element
COLUMNS = (('trap', '1'), ('sense', '1'), ('x', 'm'), ('y', 'm'), ('thickness', 'm'), ('temperature', 'K'),
           ('depth', 'J'), ('depth_over_kt', '1'), ('way_out', '1'), ('pass_x', 'm'), ('pass_y', 'm'),
           ('orbit_frequency', 'Hz'), ('escape_speed', 'm/s'), ('settling_time', 's'), ('loss_over_kt', '1'),
           ('time_held', 's'), ('held_at_least', 's'), ('escape', '1'), ('shape', '1'), ('ring_radius', 'm'))


# ---- rates (no film) ----
def mobility(mass, friction=0.0, transverse=0.0, sense=1) -> np.ndarray:
    """M (2, 2) [1 / (kg / s)] of the module header; mass D [kg/m^2]."""
    return np.array([[friction, -sense * (1.0 - transverse)], [sense * (1.0 - transverse), friction]]) / (
        CIRCULATION_QUANTUM * mass)


def loss_factor(delta) -> float:
    """Y(delta) of the module header, with x = tan(t) / 2."""
    if not delta > 0.0:
        return 0.0
    count = 20000
    angle = (np.arange(count) + 0.5) * math.pi / count - 0.5 * math.pi
    return math.exp(float(np.log(-np.expm1(-delta / (4.0 * np.cos(angle) ** 2))).sum()) / count)


def saddle_rate(well, saddle, law) -> float:
    """(lambda / 2 pi) sqrt(det H_min / |det H_pass|) [1/s]; well: sqrt(det H_min) [J/m^2], saddle: curvature of the pass
    (2, 2) with one direction down, law: mobility."""
    growing = float(np.linalg.eigvals(-law @ saddle).real.max())
    return growing / (2.0 * math.pi) * well / math.sqrt(-np.linalg.det(saddle))


def ring_rate(well, distance, across, wall, law, heat) -> float:
    """The factor of exp(-B / kT) [1/s] of a ring of passes; well: sqrt(det H_min) [J/m^2], across: curvature > 0 at the
    ring, wall [J]: its highest - lowest place."""
    from scipy.special import i0e
    length = 2.0 * math.pi * distance * float(i0e(0.5 * wall / heat))
    return (law[0, 0] * length * math.sqrt(heat * across / (2.0 * math.pi)) * well
            / (2.0 * math.pi * heat))


@dataclass(eq=False)
class Trap:
    """One minimum: place (2,) [m], energy W there [J], curvature (2, 2), mass D, thickness; outlet (2,), barrier B [J],
    outlet_curvature, way_out; steepest [J/m] on the way; on the map: orbits (heights below the pass [J], I [J]), walls
    (k, 2) [J] (pass, wall beside it) above the lowest pass (`_persistence` of the rim; None: one pass of a ring with
    the curvature of the outlet), blur [J] of the walls by the mesh, hollows (energies above W, areas, part of the main
    basin) of a basin with side hollows."""
    place: np.ndarray
    energy: float
    curvature: np.ndarray
    mass: float
    thickness: float
    size: float                                # element size at the minimum
    outlet: np.ndarray = None
    barrier: float = math.nan
    outlet_curvature: np.ndarray = None
    way_out: str = ''
    steepest: float = math.nan
    orbits: tuple = ()
    walls: np.ndarray = None
    blur: float = 0.0
    hollows: tuple = ()
    temperature: float = 0.0
    valley: object = None                      # _Line of the bottom of a ring trap
    width: float = None                        # of a ring trap: from the bottom to the pass
    rim_radius: float = None                   # of the ring of passes; None: the distance
    error: float = 0.0                         # of sqrt(det curvature), relative
    wanted: float = math.inf                   # element size [m] around the minimum that gives it to GOOD

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.outlet - self.place)) if self.width is None else self.width

    def well(self, heat) -> float:
        """sqrt(det H_min) [J/m^2], for a ring trap what stands for it: 2 pi kT / int exp(-(W - W_min) / kT) dA."""
        if self.valley is None:
            return math.sqrt(np.linalg.det(self.curvature))
        line = self.valley
        shares = np.exp(-(line.energy - self.energy) / heat) * np.sqrt(2.0 * math.pi * heat / line.bend)
        return 2.0 * math.pi * heat / float(shares @ line.lengths)

    def loss(self, heat, friction, transverse) -> float | None:
        """delta of the module header; None: not known."""
        if transverse >= 1.0:
            return math.inf                    # no orbits: friction alone moves the vortex
        if not self.orbits:
            return None
        heights = np.linspace(0.0, min(self.orbits[0][-1], 20.0 * heat), 401)
        weights = np.exp(-heights / heat)
        mean = np.trapezoid(weights / np.interp(heights, *self.orbits), heights) / np.trapezoid(weights, heights)
        return friction / (1.0 - transverse) / (mean * heat)

    def room(self, heat) -> float:
        """A of the module header."""
        if not self.hollows:
            return 1.0
        energies, areas, main = self.hollows
        weights = areas * np.exp(-np.maximum(energies, 0.0) / heat)
        return max(1.0, float(weights.sum() / weights[main].sum())) if weights[main].sum() > 0.0 else 1.0

    def escape(self, heat, friction, transverse, sense) -> tuple:
        """(delta, time held, held at least, regime) at k_B T = heat; None: nothing can be said, the regime says why."""
        if not friction:
            return None, None, None, 'no_friction_given' if friction is None else 'no_friction'
        if not heat > 0.0:
            return None, None, None, 'no_temperature'
        if self.barrier < SHALLOW * heat:
            return None, None, None, 'too_shallow'
        law, soft = mobility(self.mass, friction, transverse, sense), np.linalg.eigvalsh(self.outlet_curvature)
        if soft[1] < LEVEL * soft[0]:
            return None, None, None, 'no_pass'
        delta, walls = self.loss(heat, friction, transverse), self.walls
        if walls is None:
            walls = np.array([[0.0, 2.0 * max(float(soft[1]), 0.0) * self.distance ** 2]])
        top = float(walls[:, 1].max())
        real = walls[(walls[:, 1] - walls[:, 0] > self.blur) | (walls[:, 0] == 0.0)]
        count = float((np.exp(-real[:, 0] / heat) - np.exp(-real[:, 1] / heat)).sum())
        well = self.well(heat)
        if top <= ROUND * heat + self.blur:
            regime, bound = 'ring', ring_rate(well, self.rim_radius or self.distance, -soft[0], top, law, heat)
            rate = bound
        elif real[:, 1].min() >= CLEAR * heat and soft[1] > 0.0:
            regime, bound = 'saddle', count * saddle_rate(well, self.outlet_curvature, law)
            rate = None if delta is None else bound * loss_factor(delta / count)
        elif delta is not None and delta < SLOW * count:
            regime, bound = 'slow_loss', count * abs(law[1, 0]) * well / (2.0 * math.pi)
            rate = bound * loss_factor(delta / count)
        else:
            return delta, None, None, 'neither_saddle_nor_ring'
        exponent = self.barrier / heat + math.log(self.room(heat))
        times = [None if own is None else exponent - math.log(own) for own in (rate, bound)]
        times = [None if own is None or own > LONGEST else math.exp(own) for own in times]
        if rate is None:
            return None, None, times[1], 'loss_unknown'
        return delta, *times, regime if times[0] is not None else 'practically_for_ever'


@dataclass(frozen=True, eq=False)
class _Waves:
    """Which waves a line around a ring has: count rays at even angles see the wave number k as the slow one bins[k] of
    slot {slot: (k, turned around)}, one per slot; points: places of the interpolated line."""
    count: int
    slots: dict
    points: int

    @classmethod
    def of(cls, lines, heat) -> '_Waves | None':
        """From W along lines on the map (.., n) at even angles; heat: k_B T [J]. None: no number of rays tells
        them apart."""
        points = np.shape(lines)[-1]
        sizes = 2.0 / points * np.abs(np.fft.rfft(np.atleast_2d(lines), axis=1))
        sizes[:, 0] = 0.0
        least = np.maximum(WAVE_SHARE[0] * sizes.max(axis=1, keepdims=True), WAVE_SHARE[1] * heat)
        found = (sizes >= least).any(axis=0)
        found[:4] = True
        waves = np.flatnonzero(found)
        if 3 * waves[-1] > points:
            return None
        for count in range(max(RING_RAYS, 3 * len(waves)), MOST_RAYS + 1):
            seen = (waves + (count - 1) // 2) % count - (count - 1) // 2
            slots = np.abs(seen)
            if len(np.unique(slots)) == len(waves) and 2 * slots.max() < count:
                return cls(count, {int(slot): (int(k), bool(own < 0)) for slot, k, own in zip(slots, waves, seen)},
                           points)
        return None

    @property
    def angles(self) -> np.ndarray:
        return 2.0 * math.pi * np.arange(self.count) / self.count

    def smooth(self, values) -> np.ndarray:
        """(points,) from values (count,) at the rays."""
        seen, waves = np.fft.rfft(values) / self.count, np.zeros(self.points // 2 + 1, dtype=np.complex128)
        for slot, value in enumerate(seen):
            k, turned_around = self.slots.get(slot, (slot, False))
            half = 0.5 if 2 * slot == self.count else 1.0                   # the shortest one, once for both its signs
            waves[k] += half * (np.conj(value) if turned_around else value)
        return np.fft.irfft(waves, self.points) * self.points

    def ripple(self, values) -> float:
        """Height of the short waves that are none of the known ones."""
        sizes = 2.0 / self.count * np.abs(np.fft.rfft(values))
        return 4.0 * math.sqrt(sum(float(size) ** 2 for slot, size in enumerate(sizes)
                                   if slot > self.count // 4 and slot not in self.slots))


@dataclass(eq=False)
class _Line:
    """A closed line around centre (2,), read at even angles (k,): radius [m], energy W [J], bend [J/m^2]: size of the
    curvature of W along the rays; ripple [J]: height of the waves that the mesh adds to W, from those shorter than any real one."""
    centre: np.ndarray
    radius: np.ndarray
    energy: np.ndarray
    bend: np.ndarray
    ripple: float

    @classmethod
    def through(cls, centre, radius, energy, bend, waves) -> '_Line':
        """By trigonometric interpolation of a few places at even angles."""
        return cls(centre, waves.smooth(radius), waves.smooth(energy), np.exp(waves.smooth(np.log(bend))),
                   waves.ripple(energy))

    @property
    def lengths(self) -> np.ndarray:
        step = 2.0 * math.pi / len(self.radius)
        return np.hypot(self.radius * step, 0.5 * (np.roll(self.radius, -1) - np.roll(self.radius, 1)))

    def place(self, index) -> np.ndarray:
        return self.centre + self.radius[index] * self.ray(index)

    def ray(self, index) -> np.ndarray:
        angle = 2.0 * math.pi * index / len(self.radius)
        return np.array([math.cos(angle), math.sin(angle)])

    def bend_along(self, index) -> float:
        """Curvature of W along the line."""
        low, middle, high = (float(self.energy[(index + step) % len(self.energy)]) for step in (-1, 0, 1))
        return (low - 2.0 * middle + high) / float(self.lengths[index]) ** 2

    def walls(self) -> np.ndarray:
        """`_persistence` of W along the line, less its lowest place."""
        count, own = len(self.energy), np.arange(len(self.energy))
        found = _persistence(self.energy, _graph(np.tile(own, 2), np.concatenate([np.roll(own, 1), np.roll(own, -1)]), count))
        return found - found[0, 0]


@dataclass(frozen=True, eq=False)
class _RingOnMap:
    """A ring-shaped valley of the map: point of its way out at the energy height, basin beyond, parts [(basin, height where
    it joined)], low: W at its lowest point; inside (n,) bool: its points below height; centre (2,), top [J] of the hill it
    goes around (inf: a hole of the film or higher than height); hollow [J]: smallest depth of a trap of its own."""
    point: int
    beyond: int
    parts: list
    height: float
    low: float
    inside: np.ndarray
    centre: np.ndarray
    top: float
    hollow: float

    def shallow(self, trap) -> float:
        """[J] below this a hollow of the bottom of the refined ring trap is none of its own."""
        return max(self.hollow, RIPPLE * trap.barrier, trap.valley.ripple)


def _graph(rows, columns, count):
    import scipy.sparse
    return scipy.sparse.coo_matrix((np.ones(len(rows), dtype=bool), (rows, columns)), shape=(count, count)).tocsr()


# ---- the map ----
def smooth_surface(places, values, points) -> np.ndarray:
    """Values at points (n, 2) of the thin plate spline near values (k,) at places (k, 2), smoothed as much as makes
    each value agree best with the surface of all others; their mean for fewer than 6 places."""
    count = len(places)
    if count < 6:
        return np.full(len(points), values.mean())

    def bend(first, second):
        squares = ((first[:, None] - second) ** 2).sum(axis=-1)
        return 0.5 * squares * np.log(np.maximum(squares, 1e-300))
    plane, best = np.column_stack([np.ones(count), places]), None
    system = np.zeros((count + 3, count + 3))
    system[:count, count:], system[count:, :count] = plane, plane.T
    for smoothing in [0.0, *np.geomspace(1e-3, 1e3, 13)]:
        system[:count, :count] = bend(places, places) + smoothing * np.eye(count)
        inverse = np.linalg.pinv(system)
        weights = inverse[:, :count] @ values
        miss = float(((weights[:count] / np.diag(inverse)[:count]) ** 2).sum())            # each left out in turn
        if best is None or miss < best[0]:
            best = miss, weights
    result = np.empty(len(points))
    for start in range(0, len(points), 4096):
        own = points[start:start + 4096]
        result[start:start + 4096] = (bend(own, places) @ best[1][:count]
                                      + np.column_stack([np.ones(len(own)), own]) @ best[1][count:])
    return result


def half_log_laplacian(space, values, smallest, floor) -> np.ndarray:
    """(1/2) L values (n_dofs,) of a film field with free edges, L = ln(k^2 x m^2) for the waves k^2 >> floor (n_dofs,)
    [1/m^2] in it, ln(floor x m^2) for the longer ones; smallest: element size [m]."""
    # L = ln p + int lam / (s + lam) ds / (s + p) = (lam ln lam - p ln p) / (lam - p), lam = -lap, p = floor
    from ...solvers.sparse_direct import SparseDirectSolver
    stiffness, mass, solver = space.stiffness(1.0), space.mass(1.0), SparseDirectSolver(backend='cpu')
    low, high = math.log(math.pi ** 2 / (4.0 * space.area)) - LOG_TAIL, math.log((math.pi / smallest) ** 2) + LOG_TAIL
    count = max(2, math.ceil((high - low) / LOG_STEP))
    step, load, result = (high - low) / count, mass @ values, np.log(floor) * values
    for t in low + step * np.arange(count + 1):
        s = math.exp(t)
        factor = solver.factorize_host(space.combine((1.0, stiffness), (s, mass)), real=True, symmetric=True,
                                       positive_definite=True)
        result = result + step * s / (s + floor) * (values - s * factor.solve_host(load))
    return 0.5 * result


def _persistence(values, adjacency) -> np.ndarray:
    """(k, 2) heights (minimum, where it joins a lower one) of values (n,) on a graph (CSR), the lowest first; the
    lowest minimum of a separate part: its largest value."""
    root, lowest, found = np.full(len(values), -1, dtype=np.int64), {}, []

    def top_of(v):
        while root[v] != v:
            root[v] = root[root[v]]
            v = root[v]
        return v
    largest = {}
    for v in np.argsort(values, kind='stable'):
        height, around = float(values[v]), adjacency.indices[adjacency.indptr[v]:adjacency.indptr[v + 1]]
        roots = sorted({int(top_of(w)) for w in around if root[w] >= 0}, key=lambda own: lowest[own])
        if not roots:
            roots, lowest[int(v)] = [int(v)], height
        root[v] = roots[0]
        largest[roots[0]] = height
        for own in roots[1:]:
            found.append((lowest.pop(own), height))
            root[own] = roots[0]
    return np.array(sorted(found + [(low, largest[own]) for own, low in lowest.items()]), dtype=np.float64)


class _Basins:
    """Watershed of values (n,) on a graph (CSR adjacency): labels (n,), the basin of every point; passes {basin: (point
    of its way out, basin beyond, [(basin that is part of it, height where that joined), ..])}. outlets: per closed edge
    line its points, taken as lowest; noise [J], heat (n,) k_B T [J]: what counts as a hollow (module header)."""

    def __init__(self, values, adjacency, outlets, noise, heat):
        count = len(values)
        self.labels = np.full(count, -1, dtype=np.int64)
        self.parent, self.lowest, self.point = [], [], []            # per basin: joined to, value, point of its minimum
        self.parts = []                                              # per root: [(basin in it, height where it joined)]
        self.passes, self.absorbed = {}, {}                          # absorbed: hollow -> its host
        self.exits = []            # every way out of joined basins, also of those a pass leads from: as passes, + energy
        self.n_edges, self.n_hollows = len(outlets), 0               # n_hollows: larger than the noise
        for number, points in enumerate(outlets):
            self.labels[points] = self._new(-math.inf, -1)
        start, columns = adjacency.indptr, adjacency.indices
        inner = np.flatnonzero(self.labels < 0)
        labels, values = self.labels, np.asarray(values, dtype=np.float64)
        for v in inner[np.argsort(values[inner], kind='stable')]:
            around = columns[start[v]:start[v + 1]]
            around = around[labels[around] >= 0]
            if not len(around):
                labels[v] = self._new(float(values[v]), int(v))
                continue
            height = np.where(labels[around] < self.n_edges, -math.inf, values[around])
            order = around[np.argsort(height, kind='stable')]
            labels[v] = labels[order[0]]
            near = labels[order]
            if (near == near[0]).all():
                continue
            touching = {}                                            # root -> basin of its lowest neighbour here
            for own in near:
                touching.setdefault(self._root(own), int(own))
            host, *others = sorted(touching, key=lambda root: self.lowest[root])
            for root in others:
                self._meet(int(v), float(values[v]), host, root, touching, noise, float(heat[v]))

    def _meet(self, v, height, host, root, touching, noise, heat) -> None:
        """The basins host and root, not deeper, join at point v."""
        depth, edge = height - self.lowest[root], host < self.n_edges
        if root >= self.n_edges:
            small = noise if edge else max(noise, HOLLOW * heat if heat > 0.0 else EVEN * (height - self.lowest[host]))
            if root not in self.passes and depth < small:
                self.absorbed[root] = touching[host]
                self.n_hollows += depth >= noise
                for own, _ in self.parts[root]:
                    self.passes.pop(own, None)
                    self.absorbed.setdefault(own, touching[host])
            else:
                self.exits.append((v, touching[host], list(self.parts[root]), height))
                if not edge and self.lowest[root] - self.lowest[host] < small:
                    self.exits.append((v, touching[root], list(self.parts[host]), height))
                if root not in self.passes:
                    self.passes[root] = (v, touching[host], list(self.parts[root]))
                if not edge and host not in self.passes and self.lowest[root] - self.lowest[host] < small:
                    self.passes[host] = (v, touching[root], list(self.parts[host]))
        self.parts[host] += [(own, height) for own, _ in self.parts[root]]
        self.parent[root] = host

    def _new(self, value, point) -> int:
        own = len(self.parent)
        self.parent.append(own)
        self.lowest.append(value)
        self.point.append(point)
        self.parts.append([(own, -math.inf)])
        return own

    def _root(self, label) -> int:
        label = int(label)
        while self.parent[label] != label:
            self.parent[label] = self.parent[self.parent[label]]
            label = self.parent[label]
        return label

    def basin(self, label) -> int:
        """The basin a hollow belongs to (else label)."""
        while label in self.absorbed:
            label = self.absorbed[label]
        return label

    def joined(self, parts) -> np.ndarray:
        """Per basin: height where it joined the trap of these parts (-inf itself, +inf never before its way out)."""
        heights = np.full(len(self.parent), math.inf)
        for own, height in parts:
            heights[own] = height
        return heights


@dataclass(eq=False)
class _Analysis:
    """Traps of one sense, deepest first, with the map (n_dofs,) [J], remarks (notes) and what may be wrong
    (warnings)."""
    traps: list
    energy_map: np.ndarray
    on_map: np.ndarray = None      # (k, 6) x, y, W of every minimum and of its pass [m, J] on the map, deepest first
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    missed: bool = False           # a deep trap of the map is not in the list (a warning names it)


class VortexTraps:
    """Module header, for one planar film solver (`solver.vortex_traps`). friction, transverse_friction None: those of
    its vortex_motion."""

    def __init__(self, solver, name, *, core_radius, friction=None, transverse_friction=None, largest_number=40):
        if solver.vortex_traps is not None:
            raise ValueError(f"{solver.label}: '{name}' and '{solver.vortex_traps.name}' are both a trap_table: one "
                             'per film')
        self.solver, self.name, self.core = solver, name, float(core_radius)
        self._friction, self._transverse = friction, transverse_friction
        self.largest_number = int(largest_number)
        self._own = self._found = None         # (profile, flow), (profile, {sense: _Analysis})
        self._shares = None                    # (profile, LightShares)
        solver.vortex_traps = self

    @property
    def label(self) -> str:
        return f"{self.solver.label}: trap_table '{self.name}'"

    def friction(self) -> tuple:
        """(a or None when nobody gives it, a')."""
        motion = None if self.solver.vortices is None else self.solver.vortices.motion
        first = self._friction if self._friction is not None or motion is None else motion.friction
        second = self._transverse if self._transverse is not None or motion is None else motion.transverse
        return first, 0.0 if second is None else second

    # ---- the film ----
    def _flow(self) -> tuple:
        """(FilmFlow, hole circulations (h,), thickness (n_dofs,)) of the film at rest."""
        solver, profile = self.solver, self.solver.profile
        if solver.vortices is not None:
            vortices = solver.vortices
            vortices._require_flow()
            return (vortices.flow, CIRCULATION_QUANTUM * vortices.present.hole_quanta.astype(np.float64),
                    vortices._rest_thickness)
        if self._own is None or self._own[0] is not profile:
            if self._own is not None:
                self._own[1].release()
            edges = FilmEdges(solver.static_space, solver.label)
            self._own = profile, FilmFlow(edges, film_mass(solver, profile.thickness), solver=solver.linear_solver,
                                          name=solver.label)
        flow = self._own[1]
        return flow, np.zeros(len(flow.edges.holes)), profile.thickness

    def edges(self) -> FilmEdges:
        return self._flow()[0].edges

    def analyses(self) -> dict:
        """{0: _Analysis} when both senses see the same energy, else {1: .., -1: ..}."""
        profile = self.solver.profile
        if self._found is None or self._found[0] is not profile:
            flow, circulations, thickness = self._flow()
            senses = (1, -1) if circulations.any() else (0,)
            self._found = profile, {sense: _Search(self, flow, circulations, thickness, sense or 1).run()
                                    for sense in senses}
        return self._found[1]

    # ---- results ----
    def energy_map(self) -> np.ndarray:
        """(n_dofs,) W [J] of a counter-clockwise quantum (estimate, header "Search"); 0 on outer edges."""
        found = self.analyses()
        return found[1 if 1 in found else 0].energy_map

    @property
    def deepest(self) -> float:
        """[J] barrier of the deepest trap, 0 without one."""
        return max((trap.barrier for found in self.analyses().values() for trap in found.traps), default=0.0)

    def light_shares(self) -> LightShares | None:
        """What pull and heat of light do to the film; None on a film that no heat warms."""
        solver, profile = self.solver, self.solver.profile
        if not is_warmed(solver):
            return None
        if self._shares is None or self._shares[0] is not profile:
            self._shares = profile, LightShares(solver, self._flow()[2])
        return self._shares[1]

    def _depths_by(self, shares) -> list:
        """[(depth_by_pull, depth_by_heat)] of all traps, in the order of `table`."""
        flow, circulations, _ = self._flow()
        traps = [(sense or 1, trap) for sense, found in self.analyses().items() for trap in found.traps]

        def depths(film):
            other = FilmFlow(flow.edges, film[1], solver=self.solver.linear_solver, name=self.solver.label)
            try:
                return np.array([other.solve(trap.outlet[None], [sense], circulations).energy(self.core)
                                 - other.solve(trap.place[None], [sense], circulations).energy(self.core)
                                 for sense, trap in traps])
            finally:
                other.release()
        # W at the two places with the film as it is, not the depth of the table: that of a ring is read between rays
        return list(zip(*shares.of(depths((None, flow.mass_thickness)), depths))) if traps else []

    @property
    def extra_columns(self) -> tuple:
        """Columns that `table` adds at the end."""
        return SHARE_COLUMNS if is_warmed(self.solver) else ()

    def table(self) -> tuple:
        """(rows of COLUMNS and `extra_columns`, notes, warnings)."""
        friction, transverse = self.friction()
        rows, notes, warnings, shares = [], [], [], self.light_shares()
        for sense, found in self.analyses().items():
            notes += [text for text in found.notes if text not in notes]
            warnings += [text for text in found.warnings if text not in warnings]
            for number, trap in enumerate(found.traps, start=1):
                heat = K_B * trap.temperature
                law, settling = mobility(trap.mass, friction or 0.0, transverse, sense or 1), None
                orbit, ring = None, trap.valley is not None
                if not ring:
                    orbit = abs(law[1, 0]) * math.sqrt(np.linalg.det(trap.curvature)) / (2.0 * math.pi)
                if friction:
                    rates = np.linalg.eigvals(law @ trap.curvature).real           # of a ring: 0 along it
                    settling = 1.0 / float(rates.max() if ring else rates.min())
                delta, held, least, regime = trap.escape(heat, friction, transverse, sense or 1)
                name = {0: 'either', 1: 'counter_clockwise', -1: 'clockwise'}[sense]
                rows.append([number, name, *map(float, trap.place), trap.thickness, trap.temperature,
                             trap.barrier, None if heat == 0.0 else trap.barrier / heat, trap.way_out,
                             *map(float, trap.outlet), orbit,
                             trap.steepest / (CIRCULATION_QUANTUM * trap.mass), settling, delta, held, least, regime,
                             'ring' if ring else 'point',
                             float(trap.valley.lengths.sum()) / (2.0 * math.pi) if ring else None])
        if shares is not None:
            rows = [[*row, *map(float, own)] for row, own in zip(rows, self._depths_by(shares))]
            told = return_flow_texts(self.solver, [
                (None if trap.valley is not None else trap.place, trap.outlet,
                 trap.steepest / (CIRCULATION_QUANTUM * trap.mass))
                for found in self.analyses().values() for trap in found.traps])
            notes, warnings = [*notes, shares.note(self.solver), *told[0]], [*warnings, *told[1]]
        if not rows and not any(found.missed for found in self.analyses().values()):
            notes.append('the film holds no trap: nowhere does the energy of a vortex have a minimum (it falls '
                         'towards every edge: a dip of the thickness must outdo that pull)')
        if rows and friction is None:
            notes.append('no times: nobody gives the mutual friction (friction here or in a vortex_motion)')
        return rows, notes, warnings


class _Search:
    """The traps of one sense."""

    def __init__(self, owner, flow, circulations, thickness, sense):
        self.owner, self.flow, self.circulations, self.sense = owner, flow, circulations, sense
        self.thickness, self.core, self.space, self.edges = thickness, owner.core, flow.space, flow.edges
        self.sizes, self.temperature = owner.solver.element_sizes, film_temperature(owner.solver)
        self.adjacency = flow.space.from_data(np.ones(flow.space.pattern.nnz))
        empty = flow.solve(np.empty((0, 2)), np.empty(0), circulations)
        self.still, self.streams = empty.energy(self.core), empty.rest
        self.unit = CIRCULATION_QUANTUM ** 2 / (4.0 * math.pi)       # e0
        self.notes, self.warnings = [], []

    def exact(self, place) -> tuple | None:
        """(W [J], grad W (2,) [J/m], D, thickness, element size) of the vortex at place (2,); None off the film."""
        found = self.flow.solve(place[None], [self.sense], self.circulations)
        if found is None:
            return None
        mass = float(self.flow.at_points(found.elements, found.reference)[0][0])
        slope = CIRCULATION_QUANTUM * self.sense * mass * turned(found.vortex_velocities(self.core)[0])
        thickness = float(self.flow.interpolate(self.thickness, found.elements, found.reference)[0])
        return found.energy(self.core) - self.still, slope, mass, thickness, float(self.sizes[found.elements[0]])

    # ---- map ----
    def _estimate(self) -> tuple:
        """(W (n_dofs,), size of basins that are ripples of the mesh [J])."""
        flow, space, edges = self.flow, self.space, self.edges
        mass, measure, part = flow.mass_thickness, space.load(1.0), space.component_of_dof
        mean = (space.component_sums(mass * measure) / space.component_sums(measure))[part]
        away, _, loop, bend = edges.nearest(space.dof_points)
        radius = np.maximum(away * np.maximum(2.0 - bend * away, 0.0), self.core)
        curved = np.bincount(loop, bend != 0.0, minlength=edges.n_loops) > 0.0
        for index in np.flatnonzero((bend == 0.0) & curved[loop]):     # as far from a whole arc: no nearest place
            around = self.adjacency.indices[self.adjacency.indptr[index]:self.adjacency.indptr[index + 1]]
            radius[index] = min(radius[index], radius[around[bend[around] != 0.0]].max(initial=0.0) or math.inf)
        change = mass - mean
        values = self.unit * mean * np.log(radius / self.core) - CIRCULATION_QUANTUM * self.sense * self.streams
        ripple = 0.0
        if not flow.uniform:
            pattern = self.unit * ((math.log(2.0 / self.core) - _EULER) * change
                                   - half_log_laplacian(space, change, float(self.sizes.min()),
                                                        (2.0 * math.exp(-_EULER) / radius) ** 2))
            values, ripple = values + pattern, NOISE[0] * float(np.ptp(pattern))
        values += self._correction(values)
        for number, dofs in enumerate(edges.dofs):
            hole = edges.hole_of_loop[number]
            values[dofs] = 0.0
            if hole >= 0:                      # the quantum joins the current of the hole
                joined = self.circulations.copy()
                joined[hole] += CIRCULATION_QUANTUM * self.sense
                values[dofs] = flow.solve(np.empty((0, 2)), np.empty(0), joined).energy(self.core) - self.still
        return values, max(ripple, NOISE[1] * self.unit * float(mean.max()))

    def _correction(self, values) -> np.ndarray:
        """Exact - estimate at SAMPLES points well inside, as a smooth surface through them per part of the film."""
        space, points = self.space, self.space.dof_points
        size = math.sqrt(space.area / SAMPLES)
        inside = np.ones(space.n_dofs, dtype=bool)
        inside[np.concatenate(self.edges.dofs)] = False
        inside = np.flatnonzero(inside)
        cells = np.floor(points[inside] / size).astype(np.int64)
        off = np.abs(points[inside] / size - cells - 0.5).max(axis=1)
        order = np.lexsort((off, cells[:, 1], cells[:, 0]))
        first = np.ones(len(order), dtype=bool)
        first[1:] = (np.diff(cells[order], axis=0) != 0).any(axis=1)
        chosen, errors = [], []
        for index in inside[order[first]]:
            found = self.exact(points[index])
            if found is not None:
                chosen.append(index)
                errors.append(found[0] - values[index])
        chosen, errors, result = np.array(chosen, dtype=np.int64), np.array(errors), np.zeros(space.n_dofs)
        for part in np.unique(space.component_of_dof[chosen]):
            own, here = space.component_of_dof == part, space.component_of_dof[chosen] == part
            result[own] = smooth_surface(points[chosen[here]] / size, errors[here], points[own] / size)
        return result

    # ---- exact places ----
    def _curvature(self, place, size, length) -> np.ndarray | None:
        step, columns = max(DIFFERENCE[0] * size, DIFFERENCE[1] * length), []
        for axis in np.eye(2):
            ahead, behind = self.exact(place + step * axis), self.exact(place - step * axis)
            if ahead is None or behind is None:
                return None
            columns.append((ahead[1] - behind[1]) / (2.0 * step))
        matrix = np.array(columns)
        return 0.5 * (matrix + matrix.T)

    def _refine_curvature(self, trap) -> None:
        """Set the curvature, its error and `wanted` of a trap with known pass, from a polynomial through W and its
        slopes in an ellipse within the trap: a narrow trap gets softer within the steps of DIFFERENCE, and shorter ones
        show the scatter of single solves. On a mesh too coarse for the fit the differences stay."""
        stiff, axes = np.linalg.eigh(trap.curvature)
        half = np.minimum(FIT_REACH[0] * trap.distance, np.sqrt(2.0 * FIT_REACH[1] * trap.barrier / stiff))
        spots, trap.wanted, trap.error = spread_points(FIT_SAMPLES), math.sqrt(half[0] * half[1]) / FINE, math.inf
        elements = self.edges.locate(trap.place + (spots * half) @ axes.T)[0]
        size = float(self.sizes[elements[elements >= 0]].mean())
        half = np.clip(FIT_ELEMENTS * size, half, FIT_WIDEST * half)
        half = np.minimum(half, 0.5 * float(self.edges.nearest(trap.place[None])[0][0]))
        found = [self.exact(place) for place in trap.place + (spots * half) @ axes.T]
        if any(own is None for own in found):
            return
        energies, slopes = (np.array([own[part] for own in found]) for part in (0, 1))
        coefficients, first, second, degree, _, spread = smooth_energy(
            spots, energies, slopes @ axes * half, (FIT_DEGREE,))
        # d2 / du2, d2 / du dv, d2 / dv2 in the middle, from the powers u^2, u v, v^2
        units = [powers(unit, first, second, degree) for unit in np.eye(len(first))]
        table = np.array([[2.0 * unit[2, 0], unit[1, 1], 2.0 * unit[0, 2]] for unit in units]).T
        (a, b, c), spread = table @ coefficients, table @ spread @ table.T
        det, slope = a * c - b * b, np.array([c, -2.0 * b, a])
        if not (a > 0.0 and det > 0.0):
            return
        trap.error = FIT_ERRORS * 0.5 * math.sqrt(float(slope @ spread @ slope)) / det
        if trap.error < USEFUL:
            trap.curvature = axes @ (np.array([[a, b], [b, c]]) / np.outer(half, half)) @ axes.T

    def _stationary(self, start, saddle, away) -> tuple | None:
        """(place, exact(place), curvature) of the minimum or the pass near start; None when there is none. away: [m]
        between them."""
        place, curvature = np.array(start, dtype=np.float64), None
        for count in range(NEWTON_STEPS):
            found = self.exact(place)
            if found is None:
                return None
            size = found[4]
            if count % 4 == 0:
                curvature = self._curvature(place, size, away)
                if curvature is None:
                    return None
            values, vectors = np.linalg.eigh(curvature)
            stiff = np.maximum(np.abs(values), SOFT * np.abs(values).max()) * (np.array([-1.0, 1.0]) if saddle else 1.0)
            step = -vectors @ ((vectors.T @ found[1]) / stiff)
            length = float(np.linalg.norm(step))
            place = place + step * min(1.0, size / length if length else 1.0)
            if length < NEWTON_ERROR * size:
                break
        found, curvature = self.exact(place), self._curvature(place, size, away)
        if found is None or curvature is None:
            return None
        values = np.linalg.eigvalsh(curvature)
        if saddle:                             # not a maximum, which falls to all sides
            return (place, found, curvature) if values[0] < 0.0 and values[1] >= LEVEL * values[0] else None
        return (place, found, curvature) if values[0] > 0.0 else None

    def _orbits(self, values, labels, joined, low, level) -> tuple:
        """(heights below the pass, I) on the map: int |grad W| dl along the lines of equal energy in the basins that joined
        (`_Basins.joined`) below level; low: W at the minimum."""
        dofs = self.space.element_dofs
        pieces = np.concatenate([dofs[:, list(own)] for own in _PIECES[dofs.shape[1]]])
        joined, height = joined[labels[pieces]], values[pieces]
        kept = ((joined < level) & (height < level)).any(axis=1)
        pieces, joined = pieces[kept], joined[kept].min(axis=1)
        points, height = self.space.dof_points[pieces], values[pieces]
        first, second = points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]
        double = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        rise = height[:, 1:] - height[:, :1]
        slope = np.hypot(second[:, 1] * rise[:, 0] - first[:, 1] * rise[:, 1],
                         first[:, 0] * rise[:, 1] - second[:, 0] * rise[:, 0]) / np.abs(double)
        depth = level - low
        below, integrals = depth * np.concatenate([[0.0], np.geomspace(0.01, 0.9, 12)]), []
        for own_level in level - below:
            under = height < own_level
            mixed = np.flatnonzero(under.any(axis=1) & ~under.all(axis=1) & (joined < own_level))
            odd = np.where(under[mixed].sum(axis=1) == 1, under[mixed].argmax(axis=1), (~under[mixed]).argmax(axis=1))
            crossings = []
            for turn in (1, 2):
                other = (odd + turn) % 3
                a, b = height[mixed, odd], height[mixed, other]
                share = ((own_level - a) / (b - a))[:, None]
                crossings.append((1.0 - share) * points[mixed, odd] + share * points[mixed, other])
            integrals.append(float((slope[mixed] * np.linalg.norm(crossings[1] - crossings[0], axis=1)).sum()))
        integrals = np.array(integrals)
        return (below, integrals) if (integrals > 0.0).all() else ()

    def _rim(self, values, basins, label) -> np.ndarray:
        """`_persistence` of the energy along the rim of a basin, less the lowest pass."""
        inside = (basins.joined(basins.passes[label][2]) < math.inf)[basins.labels]
        rows, columns = np.repeat(np.arange(len(values)), np.diff(self.adjacency.indptr)), self.adjacency.indices
        across = inside[rows] & ~inside[columns]
        beyond = np.full(len(values), math.inf)
        np.minimum.at(beyond, rows[across], values[columns[across]])
        rim = np.flatnonzero(np.isfinite(beyond))
        walls = _persistence(np.maximum(values[rim], beyond[rim]), self.adjacency[rim][:, rim])
        return walls - walls[0, 0]

    def _hollows(self, values, basins, label, level) -> tuple:
        """Trap.hollows on the map; () for a basin in one piece."""
        joined = basins.joined(basins.passes[label][2])[basins.labels]
        if len(basins.passes[label][2]) == 1:
            return ()
        inside = np.flatnonzero((joined < level) & (values < level))
        return (values[inside] - float(values[basins.point[label]]), self.space.load(1.0)[inside],
                joined[inside] == -math.inf)

    def _temperature_at(self, place) -> float:
        elements, reference = self.edges.locate(place[None])
        return float(self.flow.interpolate(self.temperature, elements, reference)[0])

    def _steepest(self, place, outlet) -> float:
        """[J/m] largest slope of W on the straight way."""
        away = outlet - place
        along = away / np.linalg.norm(away)
        slopes = np.array([0.0] + [float(self.exact(place + share * away)[1] @ along)
                                   for share in np.arange(1, ESCAPE_SAMPLES + 1) / (ESCAPE_SAMPLES + 1.0)] + [0.0])
        top = int(np.argmax(slopes))
        before, middle, after = slopes[max(top - 1, 0)], slopes[top], slopes[min(top + 1, len(slopes) - 1)]
        bend = before - 2.0 * middle + after
        return float(middle - (after - before) ** 2 / (8.0 * bend) if bend < 0.0 else middle)

    # ---- rings ----
    def _find_rings(self, values, basins, noise) -> list:
        """[_RingOnMap] of the ring-shaped valleys of the map: where the points below some level enclose a hill that rises
        more than twice as far above the bottom (module header "Rings")."""
        from scipy.sparse.csgraph import connected_components
        rows, columns = np.repeat(np.arange(len(values)), np.diff(self.adjacency.indptr)), self.adjacency.indices
        outer = np.zeros(len(values), dtype=bool)
        for number, dofs in enumerate(self.edges.dofs):
            outer[dofs] = self.edges.hole_of_loop[number] < 0
        rings, taken, weights = [], np.zeros(len(values), dtype=bool), self.space.load(1.0)
        exits = sorted(basins.exits, key=lambda found: min(basins.lowest[own] for own, _ in found[2]) - found[3])
        for point, beyond, parts, height in sorted(exits[:MOST_EXITS], key=lambda found: found[3]):
            low = min(basins.lowest[own] for own, _ in parts)
            inside = (basins.joined(parts) < math.inf)[basins.labels] & (values < height)
            heat = K_B * float(self.temperature[point])
            hollow = HOLLOW * heat if heat > 0.0 else EVEN * (height - low)
            least = max(noise, hollow, RIPPLE * (height - low))
            for share in RING_LEVELS:
                level = low + share * (height - low)
                if height - level < max(least, level - low):
                    break
                above = ~inside | (values >= level)
                kept = above[rows] & above[columns]
                number, piece = connected_components(_graph(rows[kept], columns[kept], len(values)), directed=False)
                tops = np.full(number, -math.inf)
                np.maximum.at(tops, piece[above], np.where(inside, values, math.inf)[above])
                tops[piece[outer]] = -math.inf
                tops[piece[taken & above]] = -math.inf
                hill = int(np.argmax(tops))
                if min(float(tops[hill]), height) - level < max(least, level - low):
                    continue
                hill = above & (piece == hill)
                taken |= hill
                centre = weights[hill] @ self.space.dof_points[hill] / weights[hill].sum()
                rings.append(_RingOnMap(point, beyond, parts, height, low, inside, centre, float(tops.max()), hollow))
                break
        return rings

    def _around(self, centre, radii, steps, waves) -> _Line | None:
        """The line where the exact W is stationary along the rays of waves from centre, near radii (n,) at even angles;
        steps (n,) [m]: of the differences. None: it leaves the film or bends the other way somewhere."""
        around = 2.0 * math.pi * np.arange(len(radii)) / len(radii)
        radii, steps = (np.interp(waves.angles, around, own, period=2.0 * math.pi) for own in (radii, steps))
        radius, energy, bend = (np.empty(len(radii)) for _ in range(3))
        for index, (angle, start, step) in enumerate(zip(waves.angles, radii, steps)):
            ray = np.array([math.cos(angle), math.sin(angle)])
            near, far = (self.exact(centre + (start + side * step) * ray) for side in (-1.0, 1.0))
            if near is None or far is None:
                return None
            before, after = float(near[1] @ ray), float(far[1] @ ray)
            curvature = (after - before) / (2.0 * step)
            if curvature == 0.0:
                return None
            place = start + min(max(-0.5 * (before + after) / curvature, -2.0 * step), 2.0 * step)
            found = self.exact(centre + place * ray)
            if found is None:
                return None
            rest = float(found[1] @ ray)
            radius[index], energy[index], bend[index] = (place - rest / curvature, found[0] - rest ** 2 / (2.0 * curvature),
                                                         curvature)
        if not ((bend > 0.0).all() or (bend < 0.0).all()) or not (radius > 0.0).all():
            return None
        return _Line.through(centre, radius, energy, np.abs(bend), waves)

    def _rays(self, values, centre) -> tuple:
        """Along rays from centre at even angles: radii (r,) [m], W of the map (n, r), NaN off the film, film elements
        (n, r) and reference coordinates (n, r, 2)."""
        far, count = float(np.linalg.norm(self.space.dof_points - centre, axis=1).max()), LINE_POINTS[0]
        count = 2 * int(min(max(count, 2.0 * math.pi * far / float(np.median(self.sizes))), LINE_POINTS[1])) // 2
        angles = 2.0 * math.pi * np.arange(count) / count
        radii = np.linspace(0.0, far, max(RAY_POINTS, int(2.0 * far / float(np.median(self.sizes)))))
        points = centre + radii[:, None] * np.stack([np.cos(angles), np.sin(angles)], axis=1)[:, None]
        elements, reference = self.edges.locate(points.reshape(-1, 2))
        found = np.full(len(elements), np.nan)
        on = elements >= 0
        found[on] = self.flow.interpolate(values, elements[on], reference[on])
        return radii, found.reshape(count, -1), elements.reshape(count, -1), reference.reshape(count, -1, 2)

    @staticmethod
    def _crests(energies, bottoms, outwards) -> np.ndarray:
        """Per ray the index of the first crest beyond the bottom, seen over dips of the map."""
        result = np.empty(len(energies), dtype=np.int64)
        for index, (values, bottom) in enumerate(zip(energies, bottoms)):
            way = values[bottom:] if outwards else values[bottom::-1]
            off = np.flatnonzero(np.isnan(way))
            way = way[:off[0]] if len(off) else way
            best = 0
            for step, value in enumerate(way):
                if value > way[best]:
                    best = step
                elif way[best] - value > 0.5 * (way[best] - way[0]):
                    break
            result[index] = bottom + best if outwards else bottom - best
        return result

    @staticmethod
    def _heights(energies, places) -> np.ndarray:
        """Per ray W of the map at the crest or bottom next to the index in places, by a parabola through 3 points."""
        own, places = np.arange(len(energies)), np.clip(places, 1, energies.shape[1] - 2)
        before, middle, after = (energies[own, places + step] for step in (-1, 0, 1))
        bend = before - 2.0 * middle + after
        with np.errstate(divide='ignore', invalid='ignore'):
            top = middle - (after - before) ** 2 / (8.0 * bend)
        return np.where(np.isfinite(top) & (np.abs(after - before) <= 2.0 * np.abs(bend)), top, middle)

    def _crest_around(self, values, place, distance, heat) -> _Line | None:
        """The line of passes around a point trap by exact solves; None where some way out has no crest."""
        radii, energies, *_ = self._rays(values, place)
        crests = self._crests(energies, np.zeros(len(energies), dtype=np.int64), True)
        step = max(DIFFERENCE[0] * float(np.median(self.sizes)), DIFFERENCE[1] * distance)
        if not (radii[crests] > step).all():
            return None
        waves = _Waves.of(self._heights(energies, crests), heat)
        return None if waves is None else self._around(place, radii[crests], np.full(len(crests), step), waves)

    def _ring_trap(self, values, basins, ring) -> Trap | None:
        """The ring trap by exact solves on rays from the hill inside; None where the valley is not one line around it."""
        radii, energies, elements, reference = self._rays(values, ring.centre)
        within = np.zeros(energies.shape, dtype=bool)
        on = elements >= 0
        within[on] = self.flow.interpolate(ring.inside.astype(np.float64), elements[on], reference[on]) > 0.5
        if not within.any(axis=1).all():
            return None
        bottoms = np.where(within, energies, math.inf).argmin(axis=1)
        away = self.space.dof_points[ring.point] - ring.centre
        nearest = int(round(math.atan2(away[1], away[0]) / (2.0 * math.pi) * len(energies))) % len(energies)
        outwards = float(np.linalg.norm(away)) > radii[bottoms[nearest]]
        crests = self._crests(energies, bottoms, outwards)
        size, heat = float(np.median(self.sizes)), K_B * float(self.temperature[ring.point])
        waves = _Waves.of([self._heights(energies, found) for found in (bottoms, crests)], heat)
        if waves is None:
            return None
        steps = np.maximum(DIFFERENCE[0] * size, DIFFERENCE[1] * np.abs(radii[crests] - radii[bottoms]))
        valley, crest = (self._around(ring.centre, radii[found], steps, waves) for found in (bottoms, crests))
        if valley is None or crest is None:
            return None
        lowest, passing = int(np.argmin(valley.energy)), int(np.argmin(crest.energy))
        place = valley.place(lowest)
        mass, thickness, size = self.exact(place)[2:]
        ray = valley.ray(lowest)
        trap = Trap(place, float(valley.energy[lowest]), valley.bend[lowest] * np.outer(ray, ray), mass, thickness, size)
        trap.valley, trap.width = valley, abs(float(crest.radius[passing] - valley.radius[passing]))
        self._set_rim(trap, crest)
        trap.temperature = self._temperature_at(place)
        trap.steepest = self._steepest(valley.place(passing), trap.outlet)
        level, joined = ring.height, basins.joined(ring.parts)
        if ring.top < level and trap.barrier > 0.0:                     # else the ways near the pass run in two pieces
            stretch = trap.barrier / (level - ring.low)
            trap.orbits = tuple(stretch * part for part in self._orbits(values, basins.labels, joined, ring.low, level))
        return trap if trap.barrier > 0.0 else None

    @staticmethod
    def _set_rim(trap, crest) -> None:
        """Pass and walls of a trap from the exact line of its crest."""
        lowest = int(np.argmin(crest.energy))
        ray, across = crest.ray(lowest), turned(crest.ray(lowest))
        trap.outlet, trap.barrier = crest.place(lowest), float(crest.energy[lowest]) - trap.energy
        trap.outlet_curvature = (crest.bend_along(lowest) * np.outer(across, across)
                                 - crest.bend[lowest] * np.outer(ray, ray))
        trap.walls, trap.blur, trap.rim_radius = crest.walls(), crest.ripple, float(crest.lengths.sum()) / (2.0 * math.pi)

    # ---- all together ----
    def run(self) -> _Analysis:
        values, noise = self._estimate()
        edges = self.edges
        basins = _Basins(values, self.adjacency, edges.dofs, noise, K_B * self.temperature)
        if basins.n_hollows:
            self.notes.append(f'{basins.n_hollows} hollow(s) too shallow to be a trap of their own (about 1 k_B T; at '
                              '0 K 5 % of the trap they lie in) count as part of a deeper trap')
        # refined traps by their basin or _RingOnMap; the ring that a basin is part of
        names, member, part_of, entries = {}, {}, {}, []
        for ring in self._find_rings(values, basins, noise):
            trap = self._ring_trap(values, basins, ring)
            if trap is None:
                self.warnings.append(
                    f'the energy has a ring-shaped valley around ({ring.centre[0]:.4g}, {ring.centre[1]:.4g}) m that exact solves '
                    f'do not follow all round. A vortex needs about {ring.height - ring.low:.2g} J to leave it (from the map); '
                    'traps listed on its bottom have only the depth to the next one there. Refine the mesh')
                continue
            names[ring], labels = trap, [label for label, _ in ring.parts]
            entries.append((min(labels, key=lambda label: basins.lowest[label]), ring.point, ring))
            for label in labels:
                if label in basins.passes and label not in member:
                    member[label], start = ring, basins.passes[label][0]
                    if start == ring.point or float(values[start]) - basins.lowest[label] < ring.shallow(trap):
                        part_of[label] = ring                            # the ring itself, or a hollow of its bottom
        entries += [(label, found[0], label) for label, found in basins.passes.items() if label not in part_of]
        entries.sort(key=lambda entry: basins.lowest[entry[0]] - values[entry[1]])
        on_map = np.array([[*self.space.dof_points[v], values[v]] for label, start, _ in entries
                           for v in (basins.point[label], start)]).reshape(-1, 6)
        limit = self.owner.largest_number
        if len(entries) > limit:
            self.notes.append(f'{len(entries)} traps found, the {limit} deepest are listed (largest_number)')
        found, lost, missed = [], dict.fromkeys(('minimum', 'pass', 'place of its own'), 0), False
        for *_, own in entries[:limit]:
            if own not in names:
                trap = self._trap(values, basins, own)
                if isinstance(trap, Trap) and any(np.linalg.norm(trap.place - other.place) < 0.5 * trap.size
                                                  for other in found if other.valley is None):
                    trap = 'place of its own'
                if not isinstance(trap, Trap):
                    depth, point = float(values[basins.passes[own][0]]) - basins.lowest[own], basins.point[own]
                    deep = depth >= max(SHALLOW * K_B * self.temperature[point], 10.0 * noise)
                    if deep and trap != 'place of its own':
                        x, y = self.space.dof_points[point]
                        missed = True
                        self.warnings.append(
                            f'a trap near ({x:.4g}, {y:.4g}) m, about {depth:.2g} J deep on the map, is missing here: '
                            f'exact solves do not find its {trap}. Refine the mesh there')
                        continue
                    lost[trap] += 1
                    continue
                if own in member and trap.barrier < member[own].shallow(names[member[own]]):
                    part_of[own] = member[own]
                    continue
                names[own] = trap
            found.append(names[own])
        if any(lost.values()):
            self.notes.append(f"{sum(lost.values())} shallow minimum(s) of the map left out: exact solves find no "
                              + ', '.join(f'{name} ({count})' for name, count in lost.items() if count))
        found.sort(key=lambda trap: -trap.barrier)
        for own, trap in names.items():
            partner = basins.basin(basins.passes[own][1] if own in basins.passes else own.beyond)
            if partner < edges.n_loops:
                hole = int(edges.hole_of_loop[partner])
                trap.way_out = f'hole {hole + 1}' if hole >= 0 else 'outer_edge'
            else:
                partner = names.get(part_of.get(partner, partner))
                trap.way_out = f'trap {found.index(partner) + 1}' if partner in found else 'other_trap'
        for number, trap in enumerate(found, start=1):
            if trap.valley is not None:
                self.notes.append(f'trap {number} is a ring: along its whole bottom the energy changes by '
                                  f'{float(np.ptp(trap.valley.energy)):.2g} J only, its depth of {trap.barrier:.3g} J is what it '
                                  'takes to leave the ring. Other traps listed on that bottom have the depth to the next one there')
        self._warn(found)
        self._tell_rough(found)
        return _Analysis(found, values, on_map, self.notes, self.warnings, missed)

    def _trap(self, values, basins, label) -> Trap | str:
        """The refined trap, or what the exact solves do not find."""
        points, start = self.space.dof_points, basins.passes[label][0]
        distance = float(np.linalg.norm(points[start] - points[basins.point[label]]))
        low = self._stationary(points[basins.point[label]], False, distance)
        if low is None:
            return 'minimum'
        place, (energy, _, mass, thickness, size), curvature = low
        trap = Trap(place, energy, curvature, mass, thickness, size)
        trap.temperature = self._temperature_at(place)
        high = self._stationary(points[start], True, distance)
        if high is None or high[1][0] <= energy:
            return 'pass'
        trap.outlet, trap.barrier, trap.outlet_curvature = high[0], float(high[1][0] - energy), high[2]
        soft = np.linalg.eigvalsh(trap.outlet_curvature)
        crest = None
        if soft[1] < LEVEL * abs(soft[0]):
            crest = self._crest_around(values, place, distance, K_B * trap.temperature)
        if crest is not None:                                            # nearly a ring of passes: too even for the map
            self._set_rim(trap, crest)
        self._refine_curvature(trap)
        trap.steepest = self._steepest(place, trap.outlet)
        level = float(values[start])
        stretch = trap.barrier / (level - float(values[basins.point[label]]))        # of the map to the exact depth
        trap.orbits = tuple(stretch * part for part in self._orbits(
            values, basins.labels, basins.joined(basins.passes[label][2]), float(values[basins.point[label]]), level))
        trap.hollows = self._hollows(values, basins, label, level)
        if trap.hollows:
            trap.hollows = (stretch * trap.hollows[0], *trap.hollows[1:])
        if crest is not None:
            return trap
        trap.walls = stretch * self._rim(values, basins, label)
        # two points of one element on both sides of the crest lie up to half an element from it
        trap.blur = abs(float(np.linalg.eigvalsh(trap.outlet_curvature)[0])) * high[1][4] ** 2 / 8.0
        return trap

    def _tell_rough(self, traps) -> None:
        """Note on traps too narrow for the mesh to give their small orbits well."""
        rough = [(number, trap) for number, trap in enumerate(traps, 1) if trap.error > GOOD]
        if rough:
            worst = max(trap.error for _, trap in rough)
            size = f'some {100.0 * worst:.0f} %' if worst < USEFUL else '10 to 15 %'
            names = ', '.join(str(number) for number, _ in rough)
            self.notes.append(f'trap {names}: orbit_frequency and settling_time '
                              f'are good to {size} only, the trap is narrow for its mesh. Elements of '
                              f'{min(trap.wanted for _, trap in rough):.2g} m there give them to {100.0 * GOOD:.0f} %')

    def _warn(self, traps) -> None:
        coarse = [trap for trap in traps if trap.distance < FEW_ELEMENTS * trap.size]
        if coarse:
            self.warnings.append(f'{len(coarse)} trap(s) are less than {FEW_ELEMENTS:g} mesh elements wide (from the '
                                 f'minimum to the pass {coarse[0].distance:.3g} m): refine the mesh there')
        small = [trap for trap in traps if trap.distance < FEW_THICKNESSES * trap.thickness]
        if small:
            self.warnings.append(f'{len(small)} trap(s) are narrower than {FEW_THICKNESSES:g} film thicknesses, where '
                                 'the film equation does not hold')
