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
# Holds for vortices slow against the waves. A wave that rings longer than a vortex takes for a turn sees the mean of
# the turn and gets sidebands at the frequency of the turns.
import math

import numpy as np

from .laws import CIRCULATION_QUANTUM

CORE_POINTS = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]]) * math.sqrt(0.5)       # x r_c
MATCH_WEIGHT = 0.6             # share of the energy of a mode with flow in the pair at rest it is matched to
OWN_WAVE = 1e-6                # share of a wave at rest outside a pair, below: it belongs to the pair
REAL_MODE = 1e-6               # imaginary part of a mode at rest, relative: above, the fields above are not enough


def pair_sizes(omega, flow, basis, states=None) -> tuple:
    """(distance (t,) [rad/s] of the two waves of a pair with flow, whether (t,) others mix into them). omega (k,):
    modes at rest, flow (t, k, k): H_ab - omega_a delta_ab, basis (k, 2): the pair, states: eigh of H."""
    still = np.diag(omega)
    levels, vectors = np.linalg.eigh(still + flow) if states is None else states
    shares = (np.abs(basis.T @ vectors) ** 2).sum(axis=-2)                                      # (t, k)
    found = np.sort(np.argsort(-shares, axis=-1, kind='stable')[:, :2], axis=-1)
    mixed = np.take_along_axis(shares, found, axis=-1).min(axis=-1) < MATCH_WEIGHT
    sizes = np.diff(np.take_along_axis(levels, found, axis=-1), axis=-1)[:, 0]
    if mixed.any():                                            # the pair alone
        sizes = np.where(mixed, np.ptp(np.linalg.eigvalsh(basis.T @ (still + flow) @ basis), axis=-1), sizes)
    return sizes, mixed


class SplittingResponse:
    """Module header. flow: the FilmFlow, of which only `space`, `adjoint`, `turned`, `locate`, `interpolate` and
    `hole_points` are used; weight w / D (m, q); phi, eta (n_dofs, k) modes at rest, scale s (k,), omega (k,)
    [rad/s]; pairs [(number, (k, 2) real basis, sign of the counter-clockwise wave in H)]; cores: f(film elements,
    quanta) -> r_c [m]."""

    def __init__(self, flow, weight, phi, eta, scale, omega, pairs, cores):
        for values in (phi, eta):
            if np.iscomplexobj(values) and np.abs(values.imag).max() > REAL_MODE * np.abs(values).max():
                raise ValueError(f'{flow.name}: the waves at rest are not real: their splitting along a path of '
                                 'vortices is not known')
        self.flow, self.weight, self.omega, self.pairs, self.cores = flow, weight, omega, pairs, cores
        self.phi, self.eta = np.real(phi) * scale, np.real(eta) * scale
        self._maps = {}                                        # number of a pair: field

    def _field(self, first, second) -> np.ndarray:
        """chi (n_dofs,) of two waves, each (phi^, eta) scaled."""
        flow, space = self.flow, self.flow.space
        phi, eta = (np.stack([one[part] for one in (first, second)]) for part in (0, 1))
        level = [space.values_at_quadrature(own) for own in eta]
        slope = [space.gradients_at_quadrature(own) for own in phi]
        carried = level[0][..., None] * slope[1] - level[1][..., None] * slope[0]
        return flow.adjoint(self.weight[..., None] * flow.turned(carried))

    def pair_map(self, number) -> np.ndarray:
        """(n_dofs,) splitting [Hz] of a pair by one counter-clockwise quantum at each place, > 0 where the
        counter-clockwise wave is the faster one."""
        if number not in self._maps:
            basis, sense = next((basis, sense) for own, basis, sense in self.pairs if own == number)
            waves = [(self.phi @ column, self.eta @ column) for column in basis.T]
            self._maps[number] = sense * CIRCULATION_QUANTUM / math.pi * self._field(*waves)
        return self._maps[number]

    def neighbours(self, number, reach) -> list:
        """[(distance [rad/s], (2, n_dofs) coupling [rad/s] of both waves of a pair at rest to the other one by a
        quantum at each place)] of the waves at rest within `reach` [rad/s] of it."""
        basis = next(basis for own, basis, _ in self.pairs if own == number)
        middle, found = 0.5 * float((basis ** 2).sum(axis=1) @ self.omega), []
        for other in np.flatnonzero(np.abs(self.omega - middle) < reach):
            rest = -basis @ basis[other]                       # that wave without the part in the pair
            rest[other] += 1.0
            if rest @ rest > OWN_WAVE:
                wave = self.phi @ rest, self.eta @ rest
                found.append((abs(float(self.omega[other] - middle)), CIRCULATION_QUANTUM * np.stack(
                    [self._field((self.phi @ column, self.eta @ column), wave) for column in basis.T])))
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
        result = np.zeros((len(positions), count, count), dtype=np.complex128)
        for a in range(count):
            for b in range(a + 1, count):
                field = self._field((self.phi[:, a], self.eta[:, a]), (self.phi[:, b], self.eta[:, b]))
                values = flow.interpolate(field, found, inside).reshape(-1, len(CORE_POINTS)).mean(axis=1)
                sums = np.bincount(rows, own * values, minlength=len(positions)) + hole_quanta @ field[flow.hole_points]
                result[:, a, b] = 1j * CIRCULATION_QUANTUM * sums
                result[:, b, a] = -result[:, a, b]
        return result

    def along(self, history) -> tuple:
        """({number of a pair: (t,) first-order splitting [Hz], as in the table of vortex_splitting}, [numbers of the
        pairs that other waves mix into somewhere]) for the records of a VortexHistory."""
        quanta = np.array([history.quanta_at(time) for time in history.times])
        flows = self.matrices(np.array(history.positions), quanta, np.array(history.hole_quanta, dtype=np.float64))
        states, result, mixed = np.linalg.eigh(np.diag(self.omega) + flows), {}, []
        for number, basis, sense in self.pairs:
            sizes, crowded = pair_sizes(self.omega, flows, basis, states)
            own = np.einsum('a,tab,b->t', basis[:, 0], flows.imag, basis[:, 1])
            result[number] = np.copysign(sizes / (2.0 * math.pi), own * sense)
            if crowded.any():
                mixed.append(number)
        return result, mixed
