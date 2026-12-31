"""Transient thermal impedance of a heat model without time stepping: a passive reduced model of K theta + C dtheta/dt =
load, projected on a few solves at real frequencies, whose modes are the Foster network of Z_ij(t)."""
# The basis V collects X(0) = K^-1 B (the resistances are then exact) and X(s) = (K + s C)^-1 B at a few real s > 0,
# orthonormal in K (V^T K V = 1). The Galerkin model b = V^T B, c = V^T C V of 1 theta + c dtheta/dt = b is symmetric,
# stable and passive; c = U diag(tau) U^T gives Z(t) = sum_k g_k g_k^T (1 - e^(-t / tau_k)), g = b^T U.
# Choice of s and the error: s starts at 1 / (slowest time) and 1 / (shortest time), then goes on beyond the upper end
# and to the middle (log scale) of every interval. Each further solve joins the basis; the change it makes in Z_ij(t),
# largest over all t >= shortest time and relative to sqrt(Z_ii(t) Z_jj(t)), closes its interval once it is within the
# tolerance, else both halves are tested. The response in s, H(s) = int s e^(-s t) Z(t) dt, is no measure of the error:
# it averages over t and agrees to 1e-8 where Z(t) at the shortest time is still off by 1e-4.
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import sparse_module, to_host
from ...core.foster_network import FosterNetwork, step_response
from ...solvers.diffusion_direct import DiffusionDirectSolver
from ...solvers.pcg import PCGSolver
from ...solvers.sparse_direct import SparseDirectSolver
from .thermal_network import reciprocal, unit_solutions

MAX_SHIFTS = 60
EXTENSION = 4.0           # factor between the frequencies beyond 1 / shortest_time
TEST_TIMES = 12           # per decade, of the change of Z(t)
DEPENDENT = 1e-8          # K-norm left of a solution after the projection, relative: below it is in the basis already
AUTO_DECADES = 1e-6       # shortest_time 0: this share of the slowest time constant
PCG_TOLERANCE = 1e-11     # of the shifted solves where the physics solves by PCG
_DROPPED = 1e-12          # share of R_ii below which a mode is left out


@dataclass(frozen=True, eq=False)
class ReducedNetwork:
    """The FosterNetwork [K/W, s] of a heat model with its checks: error = the largest change of Z_ij(t) at t >=
    shortest_time, relative to sqrt(Z_ii Z_jj), by the solves that closed an interval of s (they are part of the model,
    whose own error is smaller); reciprocity of the exact resistances."""
    network: FosterNetwork
    shortest_time: float
    error: float
    solves: int
    reciprocity: float


class _Projection:
    """The K-orthonormal basis V with K V kept, b = V^T B and c = V^T C V."""

    def __init__(self, stiffness, capacity, loads):
        self.stiffness, self.capacity, self.loads = stiffness, capacity, loads
        size = loads.shape[0]
        self.basis, self.image = np.zeros((size, 0)), np.zeros((size, 0))
        self.b, self.c = np.zeros((0, loads.shape[1])), np.zeros((0, 0))

    def add(self, block) -> int:
        """Append the independent part of a block of solutions (Gram-Schmidt in K, twice); returns the vectors kept."""
        kept, images = [], []
        for column in block.T:
            vector = column / np.linalg.norm(column)
            image = self.stiffness @ vector
            start = math.sqrt(vector @ image)
            for _ in range(2):
                vector = vector - self.basis @ (self.image.T @ vector)
                for other, other_image in zip(kept, images):
                    vector = vector - other * (other_image @ vector)
            image = self.stiffness @ vector
            norm = math.sqrt(max(vector @ image, 0.0))
            if norm > DEPENDENT * start:
                kept.append(vector / norm)
                images.append(image / norm)
        if kept:
            self.basis = np.column_stack([self.basis, *kept])
            self.image = np.column_stack([self.image, *images])
            self.b = self.basis.T @ self.loads
            cross = self.basis.T @ (self.capacity @ np.column_stack(kept))
            size = len(self.c)
            c = np.zeros((size + len(kept),) * 2)
            c[:size, :size] = self.c
            c[:, size:] = cross
            c[size:, :size] = cross[:size].T
            self.c = 0.5 * (c + c.T)
        return len(kept)

    def modes(self) -> tuple:
        """(time constants ascending, gains (n, m))."""
        tau, vectors = np.linalg.eigh(self.c)
        return np.maximum(tau, 0.0), self.b.T @ vectors


class _ShiftedSolver:
    """(K + s C)^-1 B at real s in double precision, apart from the live solve: by CG where the physics' linear solver
    is a PCGSolver (large models), else one host factor per s on a kept ordering."""

    def __init__(self, thermal, stiffness, capacity):
        self.stiffness, self.capacity = stiffness, capacity
        label = f"heat '{thermal.solver.name}' (thermal impedance)"
        live = thermal.system.linear_solver
        self.backend = 'cpu'
        if isinstance(live, PCGSolver):
            self.backend = live.backend
            self.solver = PCGSolver('double', PCG_TOLERANCE, max(live.max_iterations, 2000), label=lambda: label,
                                    backend=live.backend, preconditioner=live.preconditioner)
        else:
            self.solver = DiffusionDirectSolver(SparseDirectSolver('auto', label=lambda: label, backend='cpu'))
            self.solver.grid_shape = None if thermal.elements else thermal.system.window_shape
            if thermal.elements:
                thermal.system.expect_order(self.solver)

    def __call__(self, s, loads) -> np.ndarray:
        operator = (self.stiffness + s * self.capacity).tocsr()
        operator.sort_indices()
        if self.backend == 'gpu':
            operator = sparse_module('gpu').csr_matrix(operator)
        self.solver.factorize(operator)
        solutions = np.empty_like(loads)
        for j in range(loads.shape[1]):
            if self.backend == 'gpu':
                import cupy
                rhs = cupy.asarray(loads[:, j])
                solution = cupy.zeros_like(rhs)
            else:
                rhs, solution = loads[:, j].copy(), np.zeros(loads.shape[0])
            self.solver.solve(rhs, solution, 'rhs')
            if not self.solver.last_converged:
                raise RuntimeError(f'{self.solver.label()}: the solve at 1/s = {1.0 / s:.3g} s did not converge: use '
                                   'the sparse_direct linear solver')
            solutions[:, j] = to_host(solution)
        return solutions


def reduce_model(stiffness, capacity, loads, static, solve, shortest_time, tolerance) -> tuple:
    """(time constants, gains (n, m) with gains gains^T = loads^T static, shortest time, error, solves) of host
    matrices, loads (size, n), static = K^-1 loads and solve(s, loads) = (K + s C)^-1 loads (module header);
    shortest_time 0: AUTO_DECADES x the slowest time constant."""
    projection = _Projection(stiffness, capacity, loads)
    projection.add(static)
    slowest = projection.modes()[0].max()
    if not slowest > 0.0:
        raise ValueError('no heat capacity takes part in the heat flow: every time constant is 0 (set rho and cp)')
    shortest = shortest_time or AUTO_DECADES * slowest
    if not shortest < slowest:
        raise ValueError(f'the shortest time {shortest:.3g} s is not below the slowest time constant of the model, '
                         f'{slowest:.3g} s: nothing changes in between')
    times = np.geomspace(shortest, 10.0 * slowest, math.ceil(TEST_TIMES * math.log10(10.0 * slowest / shortest)) + 1)
    solves, response = 0, None

    def join(position):
        """Add the solves at s = e^position; returns the change they make in Z(t)."""
        nonlocal solves, response
        if solves >= MAX_SHIFTS:
            raise RuntimeError(f'the reduced thermal model did not reach the accuracy {tolerance:g} within '
                               f'{MAX_SHIFTS} frequencies: allow a larger error or a longer shortest time')
        solves += 1
        projection.add(solve(math.exp(position), loads))
        previous = response
        response = step_response(*projection.modes(), times)
        if previous is None:
            return math.inf
        own = np.sqrt(np.einsum('tii->ti', response))
        return float(np.max(np.abs(response - previous) / (own[:, :, None] * own[:, None, :])))

    low, high = math.log(1.0 / slowest), math.log(1.0 / shortest)
    for end in (high, low):
        join(end)
    intervals, error = [(low, high)], 0.0
    while True:
        change = join(high + math.log(EXTENSION))
        intervals.append((high, high + math.log(EXTENSION)))
        high = intervals[-1][1]
        if change <= tolerance:
            error = change
            break
    while intervals:
        first, last = intervals.pop(0)   # breadth first: a coarse cover before any refinement
        middle = 0.5 * (first + last)
        change = join(middle)
        if change <= tolerance:
            error = max(error, change)
        else:
            intervals += [(first, middle), (middle, last)]
    tau, gains = projection.modes()
    keep = np.max(gains ** 2 / np.sum(gains ** 2, axis=1, keepdims=True), axis=0) > _DROPPED
    return tau[keep], gains[:, keep], shortest, error, solves


def impedance_network(thermal, stiffness, capacity, regions, measure, shortest_time=0.0,
                      tolerance=1e-3) -> ReducedNetwork:
    """ReducedNetwork of the SourceRegions of a ThermalSystem with its stiffness() and capacity(); measure as
    thermal_network.steady_network."""
    loads, _, static = unit_solutions(thermal, regions)
    _, reciprocity = reciprocal(loads.T @ static, thermal.solver.name)
    tau, gains, shortest, error, solves = reduce_model(
        stiffness, capacity, loads, static, _ShiftedSolver(thermal, stiffness, capacity), shortest_time, tolerance)
    gains = gains / math.sqrt(float(measure) * thermal.ring_measure)
    return ReducedNetwork(FosterNetwork(tuple(region.name for region in regions), gains, tau), shortest, error, solves,
                          reciprocity)
