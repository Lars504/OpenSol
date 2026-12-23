"""Motion of point vortices on a planar superfluid film: carried by the local superfluid velocity, slowed by mutual
friction with the resting normal fluid, removed when opposite vortices meet or one reaches an edge. Host numpy."""
# Vortex i moves with the velocity v_i that vortex_flow.FlowSolution.vortex_velocities gives (all others, the images in
# the edges, the currents around holes, the slope of the film) plus a velocity of the waves at its place. With the normal
# fluid clamped (v_n = 0) and the friction coefficients a, a' (rho_n B / (2 rho) and rho_n B' / (2 rho) of Hall and
# Vinen, both 0 at zero temperature), s = the sign of n_i:
#   x_i' = (1 - a') v_i - a s z x v_i.
# The energy of the flow then falls as dE/dt = -a sum_i kappa |n_i| D_i v_i^2 (0 without friction: the check).
# Removal at the capture distance: an opposite pair annihilates (unequal quantum numbers leave the rest at the place of
# the larger one); at the outer edge a vortex is gone; at a hole it adds its quanta to the current around that hole, so
# the circulation far away does not jump. Pinning, vortex creation and the sound a moving vortex sends out are not here.
#
# Time steps: Dormand - Prince 5(4), the error of each vortex measured against its distance to the nearest vortex or edge
# (POSITION_TOLERANCE x that distance per step). A step that leaves the film is repeated shorter. Every stage is one
# solve with the same factor.
import math

import numpy as np

from .laws import CIRCULATION_QUANTUM
from .vortex_flow import turned

POSITION_TOLERANCE = 1e-7      # error of a step / distance to the nearest vortex or edge
MAX_STEPS = 200000             # tried steps of one advance
FIRST_STEP = 0.05              # x distance / speed
STUCK_STEP = 1e-6              # x distance / speed: a shorter step cannot leave the film
RECORD_LIMIT = 4096            # recorded instants: beyond, every second one is dropped and the spacing doubles
_NODES = ((), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9),
          (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
          (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
          (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
_ERROR = np.array([71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40])


class VortexArray:
    """The vortices at one instant: positions (n, 2) [m], quanta (n,) int != 0, numbers (n,) (1-based, kept when others
    vanish), hole_quanta (h,) int circulation around each hole; lost: [(time, 'pair' | 'edge' | 'hole', numbers)]."""

    def __init__(self, positions, quanta, hole_quanta=()):
        self.positions = np.array(positions, dtype=np.float64).reshape(-1, 2)
        self.quanta = np.array(quanta, dtype=np.int64).reshape(-1)
        self.numbers = np.arange(1, len(self.quanta) + 1)
        self.hole_quanta = np.array(hole_quanta, dtype=np.int64).reshape(-1)
        self.lost = []

    def copy(self) -> 'VortexArray':
        other = VortexArray(self.positions, self.quanta, self.hole_quanta)
        other.numbers, other.lost = self.numbers.copy(), list(self.lost)
        return other

    def __len__(self) -> int:
        return len(self.quanta)

    def solve(self, flow, positions=None):
        """FlowSolution of a FilmFlow (None: a vortex off the film) at these or other positions."""
        return flow.solve(self.positions if positions is None else positions, self.quanta,
                          CIRCULATION_QUANTUM * self.hole_quanta)

    def _drop(self, kept) -> None:
        self.positions, self.quanta, self.numbers = self.positions[kept], self.quanta[kept], self.numbers[kept]

    def separations(self) -> np.ndarray:
        """(n, n) distances [m], inf on the diagonal."""
        apart = np.linalg.norm(self.positions[:, None] - self.positions, axis=-1)
        np.fill_diagonal(apart, np.inf)
        return apart

    def remove_close(self, edges, distance, time) -> bool:
        """Remove opposite pairs and vortices at an edge closer than `distance` [m]; whether anything was removed."""
        before = len(self.lost)
        while len(self) > 1:
            apart = np.where(self.quanta[:, None] * self.quanta < 0, self.separations(), np.inf)
            first, second = np.unravel_index(int(np.argmin(apart)), apart.shape)
            if not apart[first, second] < distance:
                break
            rest = int(self.quanta[first] + self.quanta[second])
            self.lost.append((time, 'pair', tuple(int(self.numbers[k]) for k in (first, second))))
            kept = np.ones(len(self), dtype=bool)
            large, small = (first, second) if abs(self.quanta[first]) >= abs(self.quanta[second]) else (second, first)
            kept[small] = False
            self.quanta[large] = rest
            kept[large] = rest != 0
            self._drop(kept)
        if len(self):
            away, _, loop, _ = edges.nearest(self.positions)
            reach = max(distance, 2.0 * edges.mismatch)        # nearer than that the mesh may end before the drawn edge
            gone = np.flatnonzero(away < reach)
            for index in gone:
                hole = int(edges.hole_of_loop[loop[index]])
                self.lost.append((time, 'edge' if hole < 0 else 'hole', (int(self.numbers[index]),)))
                if hole >= 0:
                    self.hole_quanta[hole] += self.quanta[index]
            if len(gone):
                self._drop(away >= reach)
        return len(self.lost) > before


class VortexMotion:
    """Mover of a VortexArray on a FilmFlow: friction a >= 0 and transverse_friction a' (module header), core_radius a0
    [m], capture_distance [m] (None: 2 a0)."""

    def __init__(self, friction=0.0, transverse_friction=0.0, core_radius=1e-10, capture_distance=None,
                 name='superfluid film'):
        self.friction, self.transverse, self.core_radius = float(friction), float(transverse_friction), float(core_radius)
        self.capture = 2.0 * self.core_radius if capture_distance is None else float(capture_distance)
        if not (self.friction >= 0.0 and self.core_radius > 0.0 and self.capture > 0.0):
            raise ValueError(f'{name}: vortex motion needs a friction coefficient >= 0 and a core radius and capture '
                             'distance > 0')
        self.name, self.next_step, self.steps = name, None, 0

    def velocities(self, vortices, flow, drive=None, positions=None):
        """(n, 2) [m/s] of the vortices; drive: f(elements, reference) -> (n, 2) further superfluid velocity (waves);
        None: a vortex off the film."""
        solution = vortices.solve(flow, positions)
        if solution is None:
            return None
        carried = solution.vortex_velocities(self.core_radius)
        if drive is not None:
            carried = carried + drive(solution.elements, solution.reference)
        if self.friction == 0.0 and self.transverse == 0.0:
            return carried
        return (1.0 - self.transverse) * carried - self.friction * np.sign(vortices.quanta)[:, None] * turned(carried)

    def _room(self, vortices, edges) -> np.ndarray:
        """(n,) [m] distance to the nearest vortex or edge."""
        room = edges.nearest(vortices.positions)[0]
        return np.minimum(room, vortices.separations().min(axis=1)) if len(vortices) > 1 else room

    def advance(self, vortices, flow, start, duration, drive=None) -> None:
        """Move the vortices (in place) from time start [s] over a duration [s] > 0, removing those that meet."""
        edges, passed = flow.edges, 0.0
        vortices.remove_close(edges, self.capture, start)
        first = None
        for _ in range(MAX_STEPS):
            remaining = duration - passed
            if not len(vortices) or remaining <= 1e-13 * duration:
                return
            if first is None:
                first, room = self.velocities(vortices, flow, drive), self._room(vortices, edges)
                if first is None:
                    raise RuntimeError(f'{self.name}: a vortex left the film without reaching its edge')
            speed = float((np.linalg.norm(first, axis=1) / room).max())
            if speed == 0.0:
                return
            if self.next_step is None:
                self.next_step = FIRST_STEP / speed
            step = min(self.next_step, remaining)
            slopes, positions = [first], None
            for weights in _NODES[1:]:
                positions = vortices.positions + step * sum(weight * slope for weight, slope in zip(weights, slopes)
                                                            if weight)
                slope = self.velocities(vortices, flow, drive, positions)
                if slope is None:
                    break
                slopes.append(slope)
            if len(slopes) < len(_NODES):                    # a stage lay off the film
                if step * speed < STUCK_STEP:
                    raise RuntimeError(f'{self.name}: a vortex at the edge of the film cannot move on without leaving the '
                                       'mesh: raise capture_distance')
                self.next_step = 0.25 * step
                continue
            miss = np.linalg.norm(step * np.tensordot(_ERROR, np.array(slopes), axes=1), axis=1)
            error = float((miss / (POSITION_TOLERANCE * room)).max())
            factor = 5.0 if error == 0.0 else min(5.0, max(0.2, 0.9 * error ** -0.2))
            if not math.isfinite(error) or error > 1.0:
                self.next_step = step * (factor if math.isfinite(error) else 0.2)
                continue
            self.steps += 1
            self.next_step = max(self.next_step, step * factor) if step == remaining else step * factor
            vortices.positions, passed = positions, passed + step
            changed = vortices.remove_close(edges, self.capture, start + passed)
            if changed:
                first, self.next_step = None, None
            else:
                first, room = slopes[-1], self._room(vortices, edges)
        raise RuntimeError(f'{self.name}: the vortices needed more than {MAX_STEPS} steps for {duration:.3g} s (now at '
                           f'{passed:.3g} s): two of them circle closely or crawl towards an edge. Raise '
                           'capture_distance or shorten the time')


class VortexHistory:
    """Recorded motion: times [s], positions and quanta of every vortex that ever was (NaN once gone), energy [J], angular
    momentum [kg m^2/s] and the number left."""

    def __init__(self, count):
        self.count, self.stride, self._skipped = int(count), 1, 0
        self.lost = []                         # as VortexArray.lost, of a finished path
        self.times, self.positions, self.energies, self.momenta, self.numbers = [], [], [], [], []

    def record(self, time, vortices, flow, core_radius, last=False) -> None:
        """One instant; every stride-th call counts (last: always)."""
        if self.times and not last:
            self._skipped += 1
            if self._skipped < self.stride:
                return
        self._skipped = 0
        solution = vortices.solve(flow)
        if solution is None:
            raise RuntimeError(f'{flow.name}: a vortex lies off the film')
        places = np.full((self.count, 2), np.nan)
        places[vortices.numbers - 1] = vortices.positions
        self.times.append(float(time))
        self.positions.append(places)
        self.energies.append(solution.energy(core_radius))
        self.momenta.append(solution.angular_momentum())
        self.numbers.append(len(vortices))
        if len(self.times) >= RECORD_LIMIT:
            self.stride *= 2
            for own in (self.times, self.positions, self.energies, self.momenta, self.numbers):
                del own[1::2]
