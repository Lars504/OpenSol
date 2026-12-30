"""SplittingResponse: the first-order splitting of the waves of a planar superfluid film as a function of the place of
the vortices, from one solve per pair of waves instead of one flow per place. Host numpy."""
# H_ab = j h_ab of vortices.py "Splitting" (real modes at rest, scaled) is linear in the flow v0 = z x grad psi / D:
#   h_ab = int v0 . G dA,   G = s_a s_b w (eta_a grad phi_b - eta_b grad phi_a),   w = d(rho_s h)/dh, s = the scale.
# Take chi_ab, 0 on the outer lines and constant on every hole line like psi, with
#   int (1/D) grad chi . grad v dA = int (z x G / D) . grad v dA   for all such v.
# The equation of psi (vortex_flow.py), tested with chi, gives
#   h_ab = kappa sum_i n_i chi_ab(x_i) + sum_h Gamma_h chi_ab(hole h):
# a fixed field per pair of modes, by the factor of the flow. The waves see a vortex with a core that turns like a solid
# body, on an even film the same as its circulation spread evenly over the disk of radius r_c: the mean of chi over it,
# by CORE_POINTS (exact for a cubic). On an even disk this meets the closed form to 5e-5, the flow of one place read at
# the quadrature points (first_order_splitting) to about 1e-3.
#
# Joint waves of film and vibrating solid: G holds the shares of the moving wall too (wall_flow.WallWaves), smooth like
# the one above, so nothing else changes.
#
# Holds for vortices slow against the waves. A wave that rings longer than a vortex takes for a turn sees the mean of
# the turn and gets sidebands at the frequency of the turns.
import math

import numpy as np

from .laws import CIRCULATION_QUANTUM

CORE_POINTS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]) * math.sqrt(0.5)       # x r_c
MATCH_WEIGHT = 0.6             # share of the energy of a mode with flow in the pair at rest it is matched to
REAL_MODE = 1e-6               # imaginary part of a mode at rest, relative: above, the fields above are not enough
MIXED_SPLITTING = 0.02         # change of a splitting by other waves, relative, above which a warning follows
SOLVED_SPLITTING = 0.1         # the first-order total against the solved one, relative: above, a warning follows
LEAST_SPLITTING = 1e-6         # x frequency: a smaller change is none (mesh, solver)
REAL_JOINT_MODE = 0.03         # the same of a joint mode, whose solid has losses: the error is its square


def most_real(phi, eta) -> tuple:
    """(phi, eta) (n, k) of modes with each turned to its most real phase, and the largest imaginary part left (relative
    to the largest entry of the same half)."""
    if not (np.iscomplexobj(phi) or np.iscomplexobj(eta)):
        return phi, eta, 0.0
    largest = [np.abs(half).max(axis=0) for half in (phi, eta)]
    turn = np.exp(-0.5j * np.angle(sum(((half / size) ** 2).sum(axis=0) for half, size in zip((phi, eta), largest))))
    phi, eta = phi * turn, eta * turn
    left = max(float((np.abs(half.imag).max(axis=0) / size).max()) for half, size in zip((phi, eta), largest))
    return phi.real, eta.real, left


def level_shift(distance, coupling) -> np.ndarray:
    """How far a level moves away from another one `distance` below it (< 0: above), coupling: |H_ab|^2."""
    size = np.abs(distance)
    return np.copysign(0.5 * (np.sqrt(size ** 2 + 4.0 * coupling) - size), distance)


def strongest_neighbour(omega, flow, basis, others) -> int:
    """The place in others, bases (k, n) of waves at rest, of those that change the distance of the two waves of a pair
    most (two levels at a time); omega, flow (k, k), basis: as in pair_sizes."""
    matrix, effects = np.diag(omega) + flow, []
    levels, own = np.linalg.eigh(basis.T @ matrix @ basis)
    for other in others:
        there, states = np.linalg.eigh(other.T @ matrix @ other)
        coupling = np.abs(own.conj().T @ (basis.T @ matrix @ other) @ states) ** 2
        shifts = level_shift(levels[:, None] - there, coupling).sum(axis=1)
        effects.append(abs(float(shifts[1] - shifts[0])))
    return int(np.argmax(effects))


def lone_waves(omega, pairs) -> np.ndarray:
    """(k, n) orthonormal waves at rest in none of the pairs [(k, 2) bases], each of one frequency."""
    outside = np.eye(len(omega)) - sum((basis @ basis.T for basis in pairs), np.zeros((len(omega),) * 2))
    share, waves = np.linalg.eigh(outside)
    waves = waves[:, share > 0.5]
    return waves @ np.linalg.eigh(waves.T @ (omega[:, None] * waves))[1]


def pair_sizes(omega, flow, basis, states=None) -> tuple:
    """(distance (t,) [rad/s] of the two waves of a pair with flow, whether (t,) others mix into them). The distance is < 0
    where the faster wave is the one that a flow with Im H_12 < 0 in the pair makes the faster one: other waves can turn
    that around against the flow in the pair. omega (k,): modes at rest, flow (t, k, k): H_ab - omega_a delta_ab, basis
    (k, 2): the pair, states: eigh of H."""
    still = np.diag(omega)
    levels, vectors = np.linalg.eigh(still + flow) if states is None else states
    parts = basis.T @ vectors                                                                   # (t, 2, k)
    shares = (np.abs(parts) ** 2).sum(axis=-2)
    found = np.sort(np.argsort(-shares, axis=-1, kind='stable')[:, :2], axis=-1)
    mixed = np.take_along_axis(shares, found, axis=-1).min(axis=-1) < MATCH_WEIGHT
    sizes = np.diff(np.take_along_axis(levels, found, axis=-1), axis=-1)[:, 0]
    faster = np.take_along_axis(parts, found[:, None, 1:], axis=-1)[..., 0]                      # (1, j s): level -s Im H_12
    turning = -(faster[:, 0].conj() * faster[:, 1]).imag
    if mixed.any():                                            # the pair alone
        alone = basis.T @ (still + flow) @ basis
        sizes = np.where(mixed, np.ptp(np.linalg.eigvalsh(alone), axis=-1), sizes)
        turning = np.where(mixed, alone[:, 0, 1].imag, turning)
    return np.copysign(sizes, turning), mixed


class SplittingResponse:
    """Module header. flow: the FilmFlow, of which only `space`, `adjoint`, `turned`, `locate`, `interpolate`,
    `hole_points` and `root` are used; weight w / D (m, q); real phi, eta (n_dofs, k) modes at rest, scale s (k,), omega
    (k,) [rad/s]; pairs [(number, (k, 2) real basis, sign of the counter-clockwise wave in H)]; cores: f(film elements,
    quanta) -> r_c [m]; wall: wall_flow.WallWaves of the solid under joint waves, whose v^ and a then stand behind phi
    and eta."""

    def __init__(self, flow, weight, phi, eta, scale, omega, pairs, cores, wall=None):
        if np.iscomplexobj(phi) or np.iscomplexobj(eta):
            raise ValueError(f'{flow.name}: the response of a splitting needs the real shapes of the waves at rest '
                             '(most_real)')
        self.flow, self.weight, self.omega, self.pairs, self.cores = flow, weight, omega, pairs, cores
        count, self.wall = flow.space.n_dofs, wall
        self.phi, self.eta = phi[:count] * scale, eta[:count] * scale
        self.moved = None if wall is None else eta[count:] * scale                    # a of the solid
        self._maps = {}                                        # number of a pair: field

    def _field(self, first, second) -> np.ndarray:
        """chi (n_dofs,) of two waves, each (k,) coefficients on the scaled modes at rest."""
        flow, space = self.flow, self.flow.space
        level = [space.values_at_quadrature(self.eta @ own) for own in (first, second)]
        slope = [space.gradients_at_quadrature(self.phi @ own) for own in (first, second)]
        carried = level[0][..., None] * slope[1] - level[1][..., None] * slope[0]
        load = self.weight[..., None] * flow.turned(carried)
        if self.wall is not None:
            load += flow.turned(self.wall.density(*(
                (self.moved @ own, self.moved @ (self.omega * own), eta, slopes)
                for own, eta, slopes in zip((first, second), level, slope)))) / (flow.root ** 2)[..., None]
        return flow.adjoint(load)

    def pair_map(self, number) -> np.ndarray:
        """(n_dofs,) splitting [Hz] of a pair by one counter-clockwise quantum at each place, > 0 where the
        counter-clockwise wave is the faster one."""
        if number not in self._maps:
            basis, sense = next((basis, sense) for own, basis, sense in self.pairs if own == number)
            self._maps[number] = sense * CIRCULATION_QUANTUM / math.pi * self._field(*basis.T)
        return self._maps[number]

    def neighbours(self, number, reach) -> list:
        """[(number, None: a wave without a partner, distance [rad/s] from the pair `number`, > 0 above it, couplings)] of
        the other waves at rest nearer than reach(their number) [rad/s]. couplings: per sense of the pair,
        counter-clockwise first, and per sense of the other one (one entry without a partner) the pair of (n_dofs,) fields
        a, b [rad/s] by a quantum at each place: |H_ab|^2 = a^2 + b^2 of their sums over the vortices."""
        middle = {own: 0.5 * float((basis ** 2).sum(axis=1) @ self.omega) for own, basis, _ in self.pairs}
        basis, sense = next((basis, sense) for own, basis, sense in self.pairs if own == number)
        others = [(own, middle[own] - middle[number], waves, turn) for own, waves, turn in self.pairs if own != number]
        others += [(None, float(wave ** 2 @ self.omega) - middle[number], wave[:, None], None)
                   for wave in lone_waves(self.omega, [basis for _, basis, _ in self.pairs]).T]
        found = []
        for own, distance, waves, turn in others:
            if abs(distance) >= reach(own):
                continue
            h = CIRCULATION_QUANTUM * np.array([[self._field(one, two) for two in waves.T] for one in basis.T])
            couplings = []
            for s in (-sense, sense):                          # the running wave x_1 + j s x_2: its level is -s h_12
                if turn is None:
                    couplings.append([math.sqrt(0.5) * h[:, 0]])
                else:
                    couplings.append([0.5 * np.stack([h[0, 0] + s * t * h[1, 1], t * h[0, 1] - s * h[1, 0]])
                                      for t in (-turn, turn)])
            found.append((own, distance, couplings))
        return found

    def matrices(self, positions, quanta, hole_quanta) -> np.ndarray:
        """(t, k, k) H_ab [rad/s] of the flow alone, vortices at positions (t, n, 2) [m] (NaN: not there) with quanta
        (t, n) and hole_quanta (t, h)."""
        flow, count = self.flow, len(self.omega)
        there = np.isfinite(positions).all(axis=-1) & (quanta != 0)
        rows, places, own = np.nonzero(there)[0], positions[there], quanta[there]
        elements, reference = flow.locate(places)
        if (elements < 0).any():
            raise RuntimeError(f'{flow.name}: a recorded place of a vortex lies off the film')
        around = places[:, None] + self.cores(elements, own)[:, None, None] * CORE_POINTS                  # (v, 4, 2)
        found, inside = flow.locate(around.reshape(-1, 2))
        over = (found.reshape(-1, len(CORE_POINTS)) < 0).any(axis=1).repeat(len(CORE_POINTS))              # an edge
        found = np.where(over, elements.repeat(len(CORE_POINTS)), found)
        inside = np.where(over[:, None], reference.repeat(len(CORE_POINTS), axis=0), inside)
        result, unit = np.zeros((len(positions), count, count), dtype=np.complex128), np.eye(count)
        for a in range(count):
            for b in range(a + 1, count):
                field = self._field(unit[a], unit[b])
                values = flow.interpolate(field, found, inside).reshape(-1, len(CORE_POINTS)).mean(axis=1)
                sums = np.bincount(rows, own * values, minlength=len(positions)) + hole_quanta @ field[flow.hole_points]
                result[:, a, b] = 1j * CIRCULATION_QUANTUM * sums
                result[:, b, a] = -result[:, a, b]
        return result

    def flows_along(self, history) -> np.ndarray:
        """`matrices` for the records of a VortexHistory."""
        quanta = np.array([history.quanta_at(time) for time in history.times])
        return self.matrices(np.array(history.positions), quanta, np.array(history.hole_quanta, dtype=np.float64))

    def along(self, history) -> tuple:
        """({number of a pair: (t,) first-order splitting [Hz], as in the table of vortex_splitting}, [numbers of the
        pairs that other waves mix into somewhere]) for the records of a VortexHistory."""
        return self.splittings(self.flows_along(history))

    def splittings(self, flows) -> tuple:
        """`along` for `matrices` (t, k, k)."""
        states, result, mixed = np.linalg.eigh(np.diag(self.omega) + flows), {}, []
        for number, basis, sense in self.pairs:
            sizes, crowded = pair_sizes(self.omega, flows, basis, states)
            result[number] = sense * sizes / (2.0 * math.pi)
            if crowded.any():
                mixed.append(number)
        return result, mixed

    def pair_matrices(self, flows) -> dict:
        """{number of a pair: (t, 2, 2) [rad/s] the Hermitian matrix that moves its two real waves, d c / dt = j M c,
        with what the other waves add in second order}: the two states of all waves that belong to the pair, turned onto
        it by the nearest unitary (without beats against the others, for flows that change slowly against the distance
        to them)."""
        still, result = np.diag(self.omega), {}
        levels, vectors = np.linalg.eigh(still + flows)
        for number, basis, _ in self.pairs:
            parts = basis.T @ vectors                                                            # (t, 2, k)
            shares = (np.abs(parts) ** 2).sum(axis=-2)
            found = np.sort(np.argsort(-shares, axis=-1, kind='stable')[:, :2], axis=-1)
            left, _, right = np.linalg.svd(np.take_along_axis(parts, found[:, None], axis=-1))
            unitary = left @ right
            own = np.take_along_axis(levels, found, axis=-1)
            matrix = (unitary * own[:, None]) @ np.conj(np.swapaxes(unitary, 1, 2))
            alone = np.take_along_axis(shares, found, axis=-1).min(axis=-1) < MATCH_WEIGHT       # as in pair_sizes
            matrix[alone] = basis.T @ (still + flows[alone]) @ basis
            result[number] = matrix
        return result

    def turning(self, number, matrices) -> np.ndarray:
        """(t,) [Hz] the splitting that the flow alone makes in the `pair_matrices` of a pair (sign as `along`): what
        turns a standing wave, without the splitting at rest of an uneven film."""
        sense = next(sense for own, _, sense in self.pairs if own == number)
        return sense / math.pi * matrices[:, 0, 1].imag
