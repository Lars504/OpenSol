"""How the frequency of a film wave changes with its height, to second order in the amplitude: ModeNonlinearity solves the
static and the second-harmonic response a mode drives and gives the shift per squared amplitude and per phonon. Host numpy,
scipy inside functions."""
# Energy of the film (nonlinear.py) about rest, m1 = d(rho_s h)/dh, m2 its derivative (0 for a constant fraction),
# g = grad phi:
#   H2 = the linear film,   H3 = int [m1 eta |g|^2 / 2 + rho U''' eta^3 / 6] dA,
#   H4 = int [m2 eta^2 |g|^2 / 4 + rho U'''' eta^4 / 24] dA
# (both with rho g'' and rho g''' of convex_edges at the points of convex edges)
# x = eps x1 + eps^2 x2, x1 = Re(x^ e^{j omega t}) a mode with largest |eta^| = 1, so eps [m] = peak thickness change of the
# fundamental. x2 answers to the products of x1 with itself, sources of the linear film (F_phi, F_eta of linear.py)
#   F_phi = -load(m1 [|g|^2] / 2 + rho U''' [eta^2] / 2),   F_eta = gradient_load(m1 [eta g]),
# once at frequency 0 ([a b] = Re(a b*) / 2; the volume of each film part stays) and once at 2 omega ([a b] = a b / 2). The
# averaged Lagrangian (Lindstedt-Poincare, Whitham) then gives, < > the average over a period,
#   omega(eps) - omega = 2 eps^2 omega G / E1,   G = <H4[x1]> + <H3'[x1] . x2> / 2,   E1 = <H2[x1]> = mode.total_energy
#   <H3' . x2> = -F_phi0 . eta20 + F_eta0 . phi20 + Re(-F_phi2^H eta22 + F_eta2^H (j phi^22)) / 2
# (Duffing oscillator: 3 beta omega eps^2 / (8 k), as it must). One phonon: E1 eps^2 = hbar omega, eps^2 = 4 x_zpf^2.
#
# A 1D strip with free ends, eta = eps cos k x cos omega t, s = sigma k^2 / (rho f), no retardation, constant fraction:
#   omega2 / omega = [27 + s - (5 + s)^2 / (1 + 4 s) - (1 - 3 s)(1 - 9 s) / (6 s)] / (32 d^2 (1 + s))          (strip_shift)
#   eta2 = (eps^2 / d) cos 2 k x [(5 + s) / (8 (1 + 4 s)) + (1 - 3 s) / (24 s) cos 2 omega t]
# From: U''' = -4 f / d, U'''' = 20 f / d^2; source pair of cos 2 k x at 2 omega; checked against the solvability condition
# at third order. s -> 0 diverges: without surface tension omega(2 k) = 2 omega(k) exactly, the mode feeds its overtone in
# step and has no amplitude-dependent frequency at all (the wave steepens instead). second_harmonic says how near that is.
#
# Which wave. A wave of finite height is one pattern: standing (eta^ real) or travelling. For an outline of order m >= 1 both
# are made from one mode: exp(-j m phi) drives order 0 (static) and 2 m (2 omega); cos(m phi) drives order 0 and 2 m at both
# frequencies. With e = eta^, p_s = d phi^ / ds, p_a = (m / r) phi^, on the spaces of order 0 | 2 m (cos -> exp(-j 2 m phi)):
#   cos, static:  [eta^2] = e^2 / 4 | e^2 / 4,   [|g|^2] = (p_s^2 + p_a^2) / 4 | (p_s^2 - p_a^2) / 4
#   cos, 2 omega: [eta^2] = e^2 / 4 | e^2 / 4,   [|g|^2] = -(p_s^2 + p_a^2) / 4 | (p_a^2 - p_s^2) / 4,
#                 [eta g] = e (j p_s, 0) / 4 | e (j p_s, p_a) / 4;     integrals over cos^2 on order 2 m: half of the space's
# On a plane or a 3D surface a real mode is a standing wave. Two modes of one frequency a, b (energy-orthogonal) also give
# the wave running around, eta^ = a + j b at equal energies; it is computed for a pair, and the standing shift is that of
# the mode as listed (in a round film every rotation of it has the same).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import HBAR
from .linear import DrivenFilm, _expanded, film_about
from .vortices import mobile_fractions

PAIR_TOLERANCE = 1e-3          # relative distance of two modes that count as one degenerate pair
STRONG_HARMONIC = 30.0         # second_harmonic above which the overtone is near resonance: a warning
LOST_HARMONIC = 1e3            # above: no amplitude-dependent frequency, the shift is left out (nan)
USABLE_SHARE = 0.1             # second-order part / fundamental at the largest amplitude the shift is meant for
STANDING, TRAVELLING = 'standing', 'travelling'


@dataclass(frozen=True)
class FrequencyShift:
    """Shift of one wave: per_square [Hz/m^2] (x peak thickness change squared), relative = per_square d^2 / f, kerr [Hz] per
    phonon (also the difference of the first two transitions), second_harmonic = largest 2 omega thickness change x d /
    amplitude^2, amplitude_limit [m] where the second-order part reaches USABLE_SHARE of the wave. nan: no such number."""
    wave: str
    per_square: float
    relative: float
    kerr: float
    second_harmonic: float
    amplitude_limit: float


def strip_shift(wavenumber, thickness, law, surface_tension, density) -> float:
    """omega2 / omega [1/m^2] of the standing wave cos k x (module header), alpha / h^3 law and constant rho_s."""
    s = surface_tension * wavenumber ** 2 / (density * float(np.asarray(law.restoring(thickness)).flat[0]))
    return ((27.0 + s - (5.0 + s) ** 2 / (1.0 + 4.0 * s) - (1.0 - 3.0 * s) * (1.0 - 9.0 * s) / (6.0 * s))
            / (32.0 * thickness ** 2 * (1.0 + s)))


@dataclass(eq=False)
class _Products:
    """Products of the first-order wave at the quadrature points on one space: eta^2, |grad phi|^2, eta grad phi (None: its
    load vanishes) at frequency 0 or 2 omega; share: the integral of the pattern's square on that space."""
    order: int
    harmonic: bool
    squared: np.ndarray
    speed: np.ndarray
    flux: np.ndarray | None
    share: float = 1.0
    at_edges: object = 0.0        # eta^2 at the points of convex edges


class ModeNonlinearity:
    """Shifts of the resonances of a SuperfluidFilmBase after an eigenfrequency study of a film without damping or flow."""

    def __init__(self, solver):
        if solver.linear_term_names:
            raise ValueError(f"{solver.label}: the frequency shift with amplitude is computed for a film without damping and "
                             f"flow; disable {', '.join(map(repr, solver.linear_term_names))} (weak damping does not change "
                             'it)')
        if solver._held:
            raise ValueError(f'{solver.label}: a held edge leaves open what the second-order motion does there (a mirror '
                             'line of odd waves or a reservoir): draw the whole film without held_edge')
        self.solver, self.space = solver, solver.space
        self.thickness = solver.profile.thickness
        local = self.space.values_at_quadrature(self.thickness)
        density = solver.helium.density
        self.mean_thickness = float(solver.profile.volume.sum()) / solver.static_space.area
        slope, bend = mobile_fractions(solver.helium, local)
        self.mobile_slope = density * slope                          # m1
        self.mobile_bend = density * bend / local                    # m2
        self.third = density * np.broadcast_to(solver.law.third_derivative(local), local.shape)
        self.fourth = density * np.broadcast_to(solver.law.fourth_derivative(local), local.shape)
        self.edges = solver.edges_at_rest()
        self._films, self._driven = {}, {}

    def release(self) -> None:
        for driven in self._driven.values():
            driven.release()
        self._driven = {}

    # ---- waves ----
    def shifts(self, solve) -> tuple:
        """([[FrequencyShift of the standing wave, of the travelling one or None] per resonance], notes) of a
        FilmResonanceSolve."""
        modes, notes, rows = solve.modes, [], []
        for number, mode in enumerate(modes, 1):
            row = [self._outline_wave(mode, STANDING), self._outline_wave(mode, TRAVELLING)] if self.solver.azimuthal_order \
                else [self._wave(STANDING, mode.omega.real, mode.eta, mode.phi_amplitude, mode.total_energy),
                      self._running(modes, number - 1, notes)]
            for shift in row:
                if shift is not None and not shift.second_harmonic <= STRONG_HARMONIC:
                    notes.append(self._resonant_text(number, shift))
            rows.append(row)
        return rows, notes

    def _resonant_text(self, number, shift) -> str:
        if math.isnan(shift.per_square):
            return (f'resonance {number} ({shift.wave}): twice its frequency is a resonance too, so the wave feeds its '
                    'overtone in step. It has no frequency that shifts with the squared amplitude; follow it with a '
                    'time_dependent study')
        return (f'resonance {number} ({shift.wave}): twice its frequency lies near another resonance, the shift is large and '
                f'holds only below an amplitude of {shift.amplitude_limit:.2g} m')

    def _running(self, modes, index, notes):
        """The wave that runs around, from this mode and its partner of the same frequency; None without one."""
        mode = modes[index]
        partners = [other for place, other in enumerate(modes) if place != index
                    and abs(other.omega.real / mode.omega.real - 1.0) <= PAIR_TOLERANCE]
        if len(partners) != 1:
            if len(partners) > 1:
                notes.append(f'resonance {index + 1}: more than two waves have this frequency, the shift of one that runs '
                             'around is not computed')
            return None
        first, second = 1.0 / math.sqrt(mode.total_energy), 1.0 / math.sqrt(partners[0].total_energy)
        eta = first * mode.eta + 1j * second * partners[0].eta
        phi = first * mode.phi_amplitude + 1j * second * partners[0].phi_amplitude
        scale = 1.0 / float(np.abs(eta).max())
        omega = 0.5 * (mode.omega.real + partners[0].omega.real)
        return self._wave(TRAVELLING, omega, scale * eta, scale * phi, 2.0 * scale ** 2)

    def _wave(self, wave, omega, eta, phi_amplitude, energy) -> FrequencyShift:
        """Any phasor pattern on a space of order 0."""
        a = self.space.values_at_quadrature(eta)
        g = self.space.gradients_at_quadrature(1j * np.asarray(phi_amplitude))
        still = a.real[..., None] * g.real + a.imag[..., None] * g.imag
        b = self._at_edges(eta)
        products = [_Products(0, False, 0.5 * np.abs(a) ** 2, 0.5 * (np.abs(g) ** 2).sum(axis=-1),
                              0.5 * still if wave == TRAVELLING else None, at_edges=0.5 * np.abs(b) ** 2),
                    _Products(0, True, 0.5 * a ** 2, 0.5 * (g ** 2).sum(axis=-1), 0.5 * a[..., None] * g,
                              at_edges=0.5 * b ** 2)]
        fourth = 0.375 * np.abs(a) ** 4, 0.375 * np.abs(b) ** 4
        mixed = (0.25 * np.abs(a[..., None] * g) ** 2 + 0.125 * (a[..., None] ** 2 * g.conj() ** 2).real).sum(axis=-1)
        return self._shift(wave, omega, energy, fourth, mixed, products)

    def _outline_wave(self, mode, wave) -> FrequencyShift:
        """Order m >= 1 of an outline (module header); eta^ and phi^ real."""
        order, omega = self.solver.azimuthal_order, mode.omega.real
        e = np.real(self.space.values_at_quadrature(mode.eta))
        g = self.space.gradients_at_quadrature(1j * np.asarray(mode.phi_amplitude))             # (j p_s, p_a)
        along, around = g[..., 0].imag, g[..., 1].real
        squared, sum_speed, difference = e ** 2, along ** 2 + around ** 2, along ** 2 - around ** 2
        edged = np.real(self._at_edges(mode.eta)) ** 2
        flux = e[..., None] * g
        if wave == TRAVELLING:
            products = [_Products(0, False, 0.5 * squared, 0.5 * sum_speed, None, at_edges=0.5 * edged),
                        _Products(2 * order, True, 0.5 * squared, -0.5 * difference, 0.5 * flux, at_edges=0.5 * edged)]
            mixed = 0.125 * squared * (along ** 2 + 3.0 * around ** 2)
            return self._shift(wave, omega, mode.total_energy, (0.375 * squared ** 2, 0.375 * edged ** 2), mixed,
                               products)
        axial = flux * np.array([1.0, 0.0])
        products = [_Products(0, False, 0.25 * squared, 0.25 * sum_speed, None, 1.0, 0.25 * edged),
                    _Products(2 * order, False, 0.25 * squared, 0.25 * difference, None, 0.5, 0.25 * edged),
                    _Products(0, True, 0.25 * squared, -0.25 * sum_speed, 0.25 * axial, 1.0, 0.25 * edged),
                    _Products(2 * order, True, 0.25 * squared, -0.25 * difference, 0.25 * flux, 0.5, 0.25 * edged)]
        mixed = squared * (3.0 * along ** 2 + around ** 2) / 64.0
        fourth = 9.0 / 64.0 * squared ** 2, 9.0 / 64.0 * edged ** 2
        return self._shift(wave, omega, 0.5 * mode.total_energy, fourth, mixed, products)

    def _at_edges(self, field) -> np.ndarray:
        """Values at the points of convex edges (none: an empty array)."""
        return np.zeros(0) if self.edges is None else self.edges.points.values(field)

    # ---- second order ----
    def _film(self, order):
        """LinearFilm at rest on the space of that order."""
        if order not in self._films:
            solver, helium = self.solver, self.solver.helium
            space = solver.static_space if order == 0 else solver._new_space(order)
            local = space.values_at_quadrature(self.thickness)
            self._films[order] = film_about(
                space, self.thickness, solver.law, density=helium.density, surface_tension=helium.surface_tension,
                superfluid_density=helium.density * np.asarray(helium.superfluid_fraction(local)), name=solver.label)
            if self.edges is not None:
                self._films[order].add_restoring_matrix(self.edges.matrix(space))
        return self._films[order]

    def _still_flow(self, film, source) -> np.ndarray:
        """phi20 of the steady flow that carries the mean mass flux of the wave away: L phi20 = -F_eta0, one dof of every
        film part at 0."""
        from ...solvers.cudss_factor import release_factor
        from ...solvers.sparse_direct import SparseDirectSolver
        free = np.ones(film.space.n_dofs, dtype=bool)
        free[np.unique(film.space.component_of_dof, return_index=True)[1]] = False
        solver = self.solver.linear_solver or SparseDirectSolver(backend='cpu')
        factor = solver.factorize_host(film.flux_stiffness[free][:, free], real=True, symmetric=True)
        try:
            return _expanded(np.asarray(factor.solve_host(-source[free])).reshape(-1), free)
        finally:
            release_factor(factor)

    def _shift(self, wave, omega, energy, fourth, mixed, products) -> FrequencyShift:
        """fourth: averages of eta^4 at the quadrature points and at convex edges, mixed: of eta^2 |g|^2."""
        space, thickness = self.space, self.mean_thickness
        total = space.integral(self.fourth * fourth[0]) / 24.0 + space.integral(self.mobile_bend * mixed) / 4.0
        edges, bent = self.edges, None
        if edges is not None:
            bent = edges.density * edges.points.second_slope(edges.thickness)
            total += edges.density * edges.points.integral(edges.points.third_slope(edges.thickness) * fourth[1]) / 24.0
        response, harmonic = 0.0, 0.0                             # largest second-order thickness changes per amplitude^2
        for product in products:
            film = self._film(product.order)
            pull = -film.space.load(0.5 * (self.mobile_slope * product.speed + self.third * product.squared))
            if bent is not None:
                pull = pull - edges.points.load(0.5 * bent * product.at_edges)
            push = None if product.flux is None else film.space.gradient_load(self.mobile_slope[..., None] * product.flux)
            if not product.harmonic:
                eta, _ = film.static_response(pull, solver=self.solver.linear_solver)
                part = -float(np.vdot(pull, eta).real)
                if push is not None:
                    part += float(push @ self._still_flow(film, push))
                response = max(response, float(np.abs(eta).max()))
            else:
                if product.order not in self._driven:
                    self._driven[product.order] = DrivenFilm(film, self.solver.linear_solver)
                try:
                    found = self._driven[product.order].solve(2.0 * omega, {'phi': pull, 'eta': push})
                except ValueError:                                # exactly on an undamped resonance
                    return self._none(wave)
                part = 0.5 * float((np.vdot(push, found.velocity_potential) - np.vdot(pull, found.eta)).real)
                harmonic += float(np.abs(found.eta).max())
            total += 0.5 * product.share * part
        if not harmonic * thickness <= LOST_HARMONIC:
            return self._none(wave)
        frequency = omega / (2.0 * math.pi)
        per_square = 2.0 * frequency * total / energy
        zero_point_square = HBAR * omega / (4.0 * energy * self.solver.mirror_factor)
        return FrequencyShift(wave, per_square, per_square * thickness ** 2 / frequency, 4.0 * zero_point_square * per_square,
                              harmonic * thickness, USABLE_SHARE / max(response, harmonic))

    @staticmethod
    def _none(wave) -> FrequencyShift:
        return FrequencyShift(wave, math.nan, math.nan, math.nan, math.inf, 0.0)
