"""Resonances of a membrane with ports (eigenfrequency study): the nonlinear eigenproblem T(omega) w = (K + Z(omega) -
omega^2 M) w = 0 of a MembraneTriangleSystem whose ports add the frequency-dependent Dirichlet-to-Neumann blocks Z,
seeded by the linear pencil with Z frozen at the target and refined per resonance by residual inverse iteration with
the Rayleigh functional; complex omega (radiation Q) in a fem.harmonic_resonances.HarmonicResonanceSolve. Host numpy,
scipy inside functions."""
# exp(+j omega t), Im omega > 0 decays (radiation through the ports, loss). Z(omega) is complex symmetric (guide_modes:
# the exact strip DtN), continued to complex omega on the outgoing branch of guide_modes.outgoing_beta (leaky modes grow
# outward). Steps:
#  1. Seed: fem.harmonic_resonances.solve_harmonic_resonances on (K + Z(omega_t)) u = omega^2 M u (Z frozen at the target
#     omega_t = 2 pi target_frequency > 0; a complex symmetric pencil, shift-invert ARPACK with the usual filters).
#  2. Per seed (omega_0, u_0), residual inverse iteration (Neumaier 1985) on a fixed factor of T(sigma), sigma = omega_0:
#       omega_{k+1}: the root nearest omega_k of the Rayleigh functional u_k^T T(omega) u_k = 0 (unconjugated: T is
#       complex symmetric, left = right eigenvector, so omega is stationary in u), a secant iteration on
#       g(omega) = omega^2 - (u^T K u + u^T Z(omega) u) / u^T M u (cheap: Z only on the port dofs);
#       u_{k+1} = u_k - T(sigma)^-1 T(omega_{k+1}) u_k, scaled to 1 at its largest entry.
#     The contraction factor is ~ |omega - sigma| / (distance to the next eigenvalue): a few iterations, since the seed is
#     close (Z varies slowly against M omega^2). When the residual shrinks by less than REFACTOR_RATIO per iteration the
#     factor is renewed at the current omega (at most MAX_REFACTORIZATIONS times: then Newton-like convergence).
#     Converged when the relative residual |T(omega) u| / (|K u| + |omega|^2 |M u|) <= RESIDUAL_TOLERANCE, or when it stalls
#     below STALL_TOLERANCE with |delta omega| <= OMEGA_TOLERANCE |omega| (the factor's round-off floor). Iterations are
#     recorded in core.iteration_log (one solve per resonance).
#  3. Not converged within MAX_ITERATIONS: dropped with an info warning (also a seed converging onto a resonance already
#     found). Kept resonances are ordered by |omega - omega_t|, energy shares from the lumped |M| weights (pml_fraction:
#     outside the window), fields in the full numbering scaled to 1 at their peak.
#  4. Loss rates of every kept resonance (port_loss_rates): from u^H T(omega) u = 0 with k = u^H K u, m = u^H M u, z_p =
#     u^H Z_p(omega) u. A field w(t) = Re u exp(j omega t) sends the cycle-averaged power P_p = Im(conj(omega) z_p) / 2
#     through port p (no exp(-2 Im omega t) written) and holds W = (Re k + |omega|^2 Re m) / 4 in the model; K and M lose
#     P_i = Re omega (Im k - |omega|^2 Im m) / 2 (loss factor; PML). Then P_i + sum P_p = 2 Im omega W: exact, at any Q.
#     The near field of the evanescent guide modes outside a port decays with the resonance and gives its energy W_p back
#     through the port, so P_p alone is < 0 at a port that only sees modes below their cut-off. That energy belongs to
#     the resonance: W_p = Re(z_p - omega dz_p/domega) / 4 at Re omega (propagating modes add nothing), and
#       rate_p = (P_p + 2 Im omega W_p) / (W + sum W_q),   rate_i = P_i / (W + sum W_q),
#     whose sum is still exactly 2 Im omega = omega / Q. rate_p is the power radiated at the real frequency Re omega over
#     the total energy up to terms of relative order (Im omega / Re omega)^2: that difference is the least uncertainty of
#     a split of a decay so fast, and a warning above RATE_SPLIT_TOLERANCE. Mirror planes: z_p, k and m are all those of
#     the drawn part, so no factor 2 enters (the power_factor of the port powers is for the unfolded guide's watts).
# Accuracy: the linear seed alone is off by O(|dZ/domega| |omega - omega_t|); the refined omega solves the semi-discrete
# problem with the exact strip DtN at its own complex frequency. A resonance near a port mode's cut-off (lambda ~ 0, the
# branch point) may not converge (warning) or take the other branch.
import math
import time

import numpy as np

from ...core.iteration_log import IterationStream, active_log
from ...fem.harmonic_resonances import _pencil_product, _resonance, solve_harmonic_resonances

RESIDUAL_TOLERANCE = 1e-10      # relative residual of a converged resonance
STALL_TOLERANCE = 1e-7          # a residual stalling below this with omega settled also counts as converged
OMEGA_TOLERANCE = 1e-13         # |delta omega| / |omega| of a settled omega
MAX_ITERATIONS = 40             # residual inverse iterations per resonance
REFACTOR_RATIO = 0.5            # residual ratio per iteration above which the factor is renewed at the current omega
MAX_REFACTORIZATIONS = 3        # renewals per resonance
SECANT_STEPS = 30               # secant steps of the Rayleigh functional
SECANT_TOLERANCE = 1e-14        # relative omega change of a converged secant
DUPLICATE_RTOL = 1e-8           # two refined resonances closer than this x |omega| are one
RATE_CLOSURE_TOLERANCE = 1e-3   # |sum of the loss rates - 2 Im omega| / (2 Im omega) above which a warning says so
RATE_ROUND_OFF = 1e-11          # the same difference / Re omega that counts as round-off (lossless resonances)
RATE_SPLIT_TOLERANCE = 0.05     # share of the total rate by which a port's rate may differ from its real-frequency value
RATE_DERIVATIVE_STEP = 1e-4     # relative frequency step of dz_p / domega (central difference)


class PortPencil:
    """T(omega) = K + Z(omega) - omega^2 M on the free dofs of a MembraneTriangleSystem with ports: K, M from its eigen
    pencil, the port blocks (guide_modes.StripPortTerms.impedance_block) on their free positions."""

    def __init__(self, system):
        self.system = system
        self.eigen = system.eigen_pencil()
        pencil = system.pencil
        index = np.full(pencil.shape[0], -1, dtype=np.int64)
        index[pencil.free] = np.arange(pencil.free.size)
        self.ports = []   # (port, kept rows of its block, their free indices)
        for port in system.ports:
            free = index[port.positions]
            kept = np.flatnonzero(free >= 0)
            self.ports.append((port, kept, free[kept]))
        self.size = int(pencil.free.size)

    def blocks(self, omega) -> list:
        """[(dense block on the kept free positions, free indices)] of every port at omega [rad/s] (complex)."""
        return [(port.impedance_block(omega)[np.ix_(kept, kept)], free) for port, kept, free in self.ports]

    def impedance(self, omega):
        """Complex CSR (n_free, n_free) of the summed port blocks at omega."""
        import scipy.sparse
        rows, cols, values = [], [], []
        for block, free in self.blocks(omega):
            rows.append(np.repeat(free, free.size))
            cols.append(np.tile(free, free.size))
            values.append(block.ravel())
        return scipy.sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                                       shape=(self.size, self.size))

    def port_form(self, omega, vector) -> complex:
        """u^T Z(omega) u (unconjugated) of a free vector."""
        return complex(sum(vector[free] @ (block @ vector[free]) for block, free in self.blocks(omega)))

    def apply(self, omega, vector, stiffness_vector=None, mass_vector=None) -> np.ndarray:
        """T(omega) u of a free vector (K u and M u reused when given)."""
        stiffness_vector = (_pencil_product(self.eigen.stiffness, vector) if stiffness_vector is None
                            else stiffness_vector)
        mass_vector = _pencil_product(self.eigen.mass, vector) if mass_vector is None else mass_vector
        result = (stiffness_vector - (omega * omega) * mass_vector).astype(np.complex128, copy=False)
        for block, free in self.blocks(omega):
            result[free] += block @ vector[free]
        return result

    def matrix(self, omega):
        """Complex CSR T(omega) on the free dofs."""
        stiffness = self.eigen.stiffness.astype(np.complex128)
        return (stiffness - (omega * omega) * self.eigen.mass + self.impedance(omega)).tocsr()


def _rayleigh_functional(pencil, vector, omega, stiffness_vector, mass_vector) -> complex:
    """omega near `omega` with u^T T(omega) u = 0 (secant on g(omega) = omega^2 - (u^T K u + u^T Z u) / u^T M u);
    ValueError when u^T M u vanishes or the secant does not settle."""
    stiffness_form = complex(vector @ stiffness_vector)
    mass_form = complex(vector @ mass_vector)
    if abs(mass_form) <= 1e-14 * float(np.abs(vector) @ np.abs(mass_vector)):
        raise ValueError('port resonance: the mode is self-orthogonal (u^T M u ~ 0): no Rayleigh functional')

    def residual(value):
        return value * value - (stiffness_form + pencil.port_form(value, vector)) / mass_form
    previous, current = complex(omega), complex(omega) * (1.0 + 1e-6)
    g_previous, g_current = residual(previous), residual(current)
    for _ in range(SECANT_STEPS):
        if g_current == g_previous:
            break
        step = g_current * (current - previous) / (g_current - g_previous)
        previous, g_previous = current, g_current
        current = current - step
        g_current = residual(current)
        if abs(step) <= SECANT_TOLERANCE * abs(current):
            return current
    if abs(g_current) <= 1e-12 * abs(current) ** 2:
        return current
    raise ValueError(f'port resonance: the Rayleigh functional did not settle near omega = {complex(omega):.6g} rad/s')


def _scaled(vector) -> np.ndarray:
    peak = vector[int(np.argmax(np.abs(vector)))]
    return vector / peak if peak != 0 else vector


def _refine(pencil, omega, vector, stream, log) -> tuple:
    """(omega, free vector, iterations, factorisations, relative residual, converged) of one seed (module header)."""
    from ...solvers.sparse_direct import factorize_host
    vector = _scaled(np.asarray(vector, dtype=np.complex128))
    sigma = complex(omega)
    factor = factorize_host(pencil.matrix(sigma))
    factorizations, residual_norm, previous_norm = 1, math.inf, math.inf
    for iteration in range(1, MAX_ITERATIONS + 1):
        stiffness_vector = _pencil_product(pencil.eigen.stiffness, vector)
        mass_vector = _pencil_product(pencil.eigen.mass, vector)
        new_omega = _rayleigh_functional(pencil, vector, omega, stiffness_vector, mass_vector)
        settled = abs(new_omega - omega) <= OMEGA_TOLERANCE * abs(new_omega)
        omega = new_omega
        residual = pencil.apply(omega, vector, stiffness_vector, mass_vector)
        scale = float(np.linalg.norm(stiffness_vector)) + abs(omega) ** 2 * float(np.linalg.norm(mass_vector))
        residual_norm = float(np.linalg.norm(residual)) / max(scale, 1e-300)
        if log is not None:
            log.add(stream, iteration, residual_norm)
        if residual_norm <= RESIDUAL_TOLERANCE or (settled and residual_norm <= STALL_TOLERANCE):
            return omega, vector, iteration, factorizations, residual_norm, True
        if (residual_norm > REFACTOR_RATIO * previous_norm and factorizations <= MAX_REFACTORIZATIONS
                and abs(omega - sigma) > OMEGA_TOLERANCE * abs(omega)):
            sigma = omega
            factor = factorize_host(pencil.matrix(sigma))
            factorizations += 1
        previous_norm = residual_norm
        vector = _scaled(vector - factor.solve_host(residual))
    return omega, vector, MAX_ITERATIONS, factorizations, residual_norm, False


def port_loss_rates(pencil, omega, vector) -> tuple:
    """(rates [rad/s] (n_ports + 1,) of the energy decay through each port (all its guide modes) and, last, inside the
    film (loss factor, PML), warnings) of a refined resonance: header step 4; the rates sum to 2 Im omega."""
    omega = complex(omega)
    vector = np.asarray(vector, dtype=np.complex128)
    conjugate = np.conj(vector)
    eigen = pencil.eigen

    def form(matrix) -> complex:
        value = complex(conjugate @ _pencil_product(matrix, vector))   # symmetric: a real matrix gives a real form
        return value if np.iscomplexobj(matrix.data) else complex(value.real)

    def port_forms(at) -> np.ndarray:
        return np.array([conjugate[free] @ (block @ vector[free]) for block, free in pencil.blocks(at)])
    stiffness, mass = form(eigen.stiffness), form(eigen.mass)
    step = RATE_DERIVATIVE_STEP * omega.real
    below, above = port_forms(omega.real - step), port_forms(omega.real + step)
    forms = port_forms(omega)   # last: the ports keep their modes at omega
    outside = 0.25 * np.real(0.5 * (above + below) - omega.real * (above - below) / (2.0 * step))
    energy = 0.25 * (stiffness.real + abs(omega) ** 2 * mass.real) + float(np.sum(outside))
    if not energy > 0.0:
        raise ValueError(f'port resonance at omega = {omega:.6g} rad/s: its energy is {energy:.3g} J, so no loss rate '
                         'is defined (most of it in a PML?)')
    decay = 2.0 * omega.imag
    powers = 0.5 * np.imag(np.conj(omega) * forms) + decay * outside
    internal = 0.5 * omega.real * (stiffness.imag - abs(omega) ** 2 * mass.imag)
    rates = np.append(powers, internal) / energy
    warnings = []
    frequency = omega.real / (2.0 * math.pi)
    defect = abs(float(np.sum(rates)) - decay)
    if not defect <= RATE_CLOSURE_TOLERANCE * abs(decay) + RATE_ROUND_OFF * abs(omega.real):
        warnings.append(f'port resonance f = {frequency:.6g} Hz: its loss rates add up to {float(np.sum(rates)):.6g} '
                        f'rad/s, not to 2 Im omega = {decay:.6g} rad/s: the resonance is not converged, do not trust '
                        'the loss_rate columns')
    radiated = 0.25 * omega.real * np.imag(above + below) / energy   # at the real frequency
    change = np.abs(rates[:-1] - radiated)
    worst = int(np.argmax(change)) if change.size else 0
    if change.size and change[worst] > RATE_SPLIT_TOLERANCE * abs(decay) + RATE_ROUND_OFF * abs(omega.real):
        warnings.append(f"port resonance f = {frequency:.6g} Hz: the split of its loss between the ports is known only "
                        f'to about {change[worst] / abs(decay):.0%} (loss_rate_{pencil.ports[worst][0].name}): it '
                        'decays within few periods, or a guide mode of a port is close to its cut-off')
    return rates, warnings


def solve_port_resonances(system, target_frequency, n_resonances, *, eigen_solver=None, label='', physics='',
                          buckling_cause=None):
    """HarmonicResonanceSolve of the n_resonances resonances nearest target_frequency [Hz] > 0 of a system with ports
    (module header); info: the seed solve's plus nonlinear_iterations, nonlinear_factorizations, seed_omegas ([Re,
    Im] rad/s), port_loss_rates ({'ports': names, 'rates': per resonance the rates of port_loss_rates}) and warnings for
    dropped seeds."""
    from ...fem.harmonic_resonances import HarmonicResonanceSolve
    target_frequency = float(target_frequency)
    if not (math.isfinite(target_frequency) and target_frequency > 0.0):
        raise ValueError(f'{system.label()}: an eigenfrequency study with ports needs target_frequency > 0 Hz (the '
                         f'port terms are evaluated there first), got {target_frequency!r}')
    started = time.perf_counter()
    pencil = PortPencil(system)
    eigen = pencil.eigen
    omega_target = 2.0 * math.pi * target_frequency
    frozen = (eigen.stiffness.astype(np.complex128) + pencil.impedance(omega_target)).tocsr()
    if not np.any(frozen.data.imag):   # lossless, every port mode evanescent at the target: a real pencil (eigsh)
        frozen = frozen.real.tocsr()
    seed = solve_harmonic_resonances(frozen, eigen.mass, target_frequency, n_resonances, eigen_solver=eigen_solver,
                                     in_window=eigen.in_window,
                                     energy_weights=eigen.energy_weights(), field_of=eigen.spread, label=label,
                                     strain=eigen.stiffness, buckling_cause=buckling_cause)
    log = active_log()
    stream = IterationStream(f'{physics or "membrane"}/port_resonances', physics,
                             'refining each resonance with the frequency-dependent port terms',
                             'residual inverse iteration', 'relative residual |T(omega) w| / (|K w| + |omega|^2 |M w|)',
                             tolerance=RESIDUAL_TOLERANCE, solve_label='resonance')
    weights = eigen.energy_weights()
    warnings = list(seed.info.get('warnings', ()))
    found, iterations, factorizations = [], 0, 0
    for resonance in seed.resonances:
        vector = np.asarray(resonance.field)[eigen.full_ids]
        try:
            omega, vector, count, factors, residual, converged = _refine(pencil, resonance.omega, vector, stream, log)
        except ValueError as exc:
            warnings.append(f'port resonance seeded at f = {resonance.frequency:.6g} Hz dropped: {exc}')
            continue
        iterations += count
        factorizations += factors
        if not converged:
            warnings.append(f'port resonance seeded at f = {resonance.frequency:.6g} Hz dropped: residual '
                            f'{residual:.3g} after {count} iterations (not converged; near a port mode cut-off?)')
            continue
        if any(abs(omega - other) <= DUPLICATE_RTOL * abs(omega) for other, _ in found):
            warnings.append(f'port resonance seeded at f = {resonance.frequency:.6g} Hz converged onto f = '
                            f'{omega.real / (2.0 * math.pi):.6g} Hz, found already: dropped')
            continue
        found.append((omega, vector))
    resonances, rates = [], []
    for omega, vector in sorted(found, key=lambda pair: abs(pair[0] - omega_target)):
        energy = np.abs(vector) ** 2 * weights
        total = float(np.sum(energy))
        pml_fraction = 1.0 - float(np.sum(energy[eigen.in_window])) / total if total > 0.0 else 1.0
        resonances.append(_resonance(omega, pml_fraction, math.nan, eigen.spread(vector)))
        row, notes = port_loss_rates(pencil, omega, vector)
        rates.append(row.tolist())
        warnings.extend(notes)
    info = dict(seed.info, warnings=warnings, nonlinear_iterations=iterations,
                nonlinear_factorizations=factorizations,
                port_loss_rates={'ports': [port.name for port, _, _ in pencil.ports], 'rates': rates},
                seed_omegas=[[seeded.omega.real, seeded.omega.imag] for seeded in seed.resonances],
                nonlinear_seconds=time.perf_counter() - started - seed.info.get('eigen_seconds', 0.0)
                - seed.info.get('factor_seconds', 0.0),
                label=f"{label + ' ' if label else ''}(ports: {iterations} residual inverse iterations, "
                      f'{factorizations} factorisations)')
    return HarmonicResonanceSolve(resonances=resonances, info=info)
