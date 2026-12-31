"""Third-sound modes of a LinearFilm: shift-invert eigen solve of its pencil at a target frequency, complete to
degenerate partners, and the mode data (effective mass, zero-point thickness, energies, equipartition). Host numpy,
scipy inside functions."""
# Pencil K z = omega B z (linear.py), T = (K - sigma B)^-1 B with one factorisation, theta = 1 / (omega - sigma).
# sigma = 2 pi target x (1 + SHIFT_OFFSET), so a target that is a mode is no singular shift.
#
# Constants. For a film part of right_null, x0 = (c, 0) has K x0 = 0: T x0 = -x0 / sigma. For volume_conserved parts
# c^T rho M eta is 0 for every mode with omega != 0, and T keeps that. With Q = "take the mean of phi^ off every such
# part by a multiple of x0, the mean of eta by a multiple of e", T_Q = Q T Q has the modes' theta unchanged and 0 for
# the constants (their omega = 0 pair, x0 and e0 of K e0 = B x0, is a 2 x 2 Jordan block: never handed to the Krylov
# space). Afterwards the mean of phi^ follows from the 'phi' rows summed over the part:
# c^T K_phi x = omega c^T rho M (phi^ + a c).
# sigma > 0: any e does, a mode has no mean of eta to take off; e is a uniform thickness.
# sigma = 0 (allowed when every constant is taken off both sides): K + one diagonal entry per such part is regular, and
# solves K x = b exactly for the b of T_Q (c^T b_eta = 0 forces the added term to 0). Taking a mean phi^ off a mode v
# changes T v by a multiple of e0, so e must be e0 (_lifted): the thickness change that raises the chemical potential of
# the part evenly, A^-1 rho M c at rest, uniform only where the restoring force is; with a background flow it has a phi^
# too. One solve gives e0 of all parts, as no term couples two of them (else refused). +omega and -omega are equally far
# there, so twice as many pairs are asked for. Further fields need sigma > 0.
#
# Completeness. A Krylov space from one start vector sees one vector of an exactly degenerate pair (x / y modes of a
# disk, equal separate films). After the first solve the span P of all vectors found is locked, (1 - P P^H) T_Q is
# searched again (its other theta are unchanged), and whatever lies nearer to the target than the last mode wanted
# (or beside it: cut_multiplet) is added to the span, until nothing is.
# The modes come from the span at the end: Hermitian K, positive on the span: Rayleigh-Ritz in the energy, K-orthonormal
# vectors w, (w^H B w) y = (1 / omega) y: real omega, second-order accurate, degenerate modes K-orthogonal, real vectors
# for a real pencil. Else the eigenvalues of P^H T_Q P (one more product per vector).
#
# Further fields (LinearFilm.add_field, a temperature) bring as many relaxations as they have dofs, omega = j x rate or
# 0, all at a distance >= sigma from the target. Weakly coupled and without conduction (cold helium) they have nearly
# one rate, and ARPACK cannot tell the members of such a cluster apart: a search that asks for one of them never
# converges, though every wave is found. The operator is therefore, with the same factor and the same vectors,
#   S = 1 + (m + 1) sigma T_Q,   psi = (omega + m sigma) / (omega - sigma),   m >= 1 (mirror).
# m = 1: |psi| > 1 for Re omega > 0, = 1 on the whole imaginary axis, < 1 for Re omega < 0: the largest pairs are waves
# as long as there are any. |psi| does not order them by distance; completeness needs its least value over |omega -
# sigma| <= D, Re omega >= 0 (_least_size):
#   (m + 1) sigma / D - 1 for D <= sigma (at sigma - D),   sqrt(1 + (m^2 - 1) sigma^2 / D^2) above (at Re omega = 0).
# Everything known above this bound is locked, S searched again: once its largest pair lies below, no wave within D is
# missing. m = 1 serves up to D = CLOSE sigma. Farther out m must be > 1 (1 + 2 D / sigma at first), and relaxations
# count again: single ones within D are locked like waves, those of a cluster farther than D lie below the bound, but
# the pair searched must not be one of them. If it does not converge soon, m is halved towards 1, which lifts waves over
# relaxations. Below LEAST_MIRROR the relaxations are as near as the farthest wave wanted: crowded. Then the search with
# m = 1 goes on down to the |psi| of the waves listed, at least to that of CLOSE: no wave is missing but for those near
# 0 Hz (below seen_from) and those damped within about a period, and a warning says so.
#
# Filled volumes (LinearFilm.extend_potential) make the field 'phi' longer, not the list of fields: everything above
# holds with c = 1 on the interior dofs of the part too. Their weights in the means are 0 (no capacity), the mean of the
# surface values is taken off film and interior alike.
#
# Moving wall (LinearFilm.add_wall_motion). x0 has v = 0, what is conserved is c^T (rho M eta + B a): the amplitudes a count in
# the mean of eta, only eta is shifted. The amplitudes couple the film parts, so sigma > 0.
#
# Mode data for eta scaled so that its largest dof value is 1 m (real there). E = (1/4) x^H K x is the total energy of the
# peak amplitude 1 m (= (1/2) eta^H A eta at rest) = (1/2) m_eff omega^2 |eta_ref|^2, so
#   m_eff = x^H K x / (2 omega^2 |eta_ref|^2) [kg]   (not int rho d eta^2: the helium moves sideways),
#   x_zpf = sqrt(hbar / (2 m_eff omega)): <0| eta_ref^2 |0> = x_zpf^2.
# With a background flow both hold its energy and the shifted omega, as they must: E / omega = (1/4) x^H B x is the
# action of the wave, hbar per quantum, so x_zpf^2 = hbar |eta_ref|^2 / (x^H B x) with or without a flow.
# Outline of order m >= 1: the travelling wave exp(-j m phi); a standing cos(m phi) has half its energy, so half its m_eff.
# With a moving wall the larger of max |eta| and max |u| of the wall (its displacement at the film's dofs) is 1 m, and
# the energies are those of helium and solid; a flow v0 adds its part Re(j eta^H N phi^ + j a^H G phi^) / 2 to the
# total (its other terms, E and W of wall_flow.py, do no work).
import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from ...core.constants import HBAR

SHIFT_OFFSET = 1e-4            # relative offset of the shift from the target
EXTRA_PAIRS = 4                # pairs asked for beyond the wanted modes
RANK_TOLERANCE = 1e-12         # energy of a direction of the span against the largest: below, it is no direction
POSITIVE_FRACTION = 1e-6       # |Re omega| above this x |omega|: a wave (else a relaxation, not listed)
FIELD_FRACTION = 1e-2          # the same with further fields (a temperature): Q above 0.005 is a wave
ZERO_FRACTION = 1e-6           # and x the target: smaller Re omega is a standstill known to roundoff (further fields)
CLOSE = 0.8                    # D / sigma up to which m = 1 is used (header "Further fields", also the next three)
LEAST_MIRROR = 2.0             # m > 1 is not taken below this
MOST_RELAXATIONS = 8           # so many are locked one by one with m > 1
FEW_RESTARTS = 20              # of a search with m > 1: more mean a cluster of relaxations
MULTIPLET_TOLERANCE = 1e-3     # relative distance of the first mode left out to the last kept: a cut multiplet
MAX_COMPLETENESS_ROUNDS = 60
TRUSTED_WIDTH = 0.9            # of a complete circle around the shift, taken on the real axis for damped waves
WHOLE = 10 ** 9                # `beyond` of solve_film_modes: every further mode met
# operator applications of a search and its completeness rounds per basis vector, by the number of fields, for estimates
# and progress (seen: 5 to 10; 5 to 40, most where waves far above the target are asked for)
APPLICATIONS_PER_BASIS = {2: 8.0, 3: 18.0}
REPORT_SECONDS = 0.5           # between two reports of a search
ZERO_LEVEL = 1e-12             # mean of e0 (header) against its absolute mean: below, none


@dataclass(frozen=True, eq=False)
class FilmMode:
    """One third-sound mode (module header; peak amplitudes for max |eta| = 1 m at a dof; with a moving wall: for the larger
    of max |eta| and the largest displacement of the wall)."""
    omega: complex                 # [rad/s]; Im > 0: damped
    eta: np.ndarray                # (n_dofs,) thickness change [m]
    phi_amplitude: np.ndarray      # (n_dofs,) phi^ [m^2/s]: the potential's phasor is j phi^ (velocity_potential)
    surface_energy: float          # [J] (1/2) eta^H A eta
    kinetic_energy: float          # [J] (1/2) phi^H L phi^ (+ filled volumes), equal to surface_energy at rest
    total_energy: float            # [J] (1/4) x^H K x
    residual: float                # |K x - omega B x| / (|K x| + |omega B x|), scaled pencil
    extra: dict = field(default_factory=dict)      # added fields; 'bulk': phi^ at the interior dofs of filled volumes;
                                   # 'solid', 'solid_rate' (k,): amplitudes a and v^ (rate j v^) of a moving wall's
                                   # modes; 'corner' (k,): change of the cross-section of the helium in inner corners
                                   # [m^2]
    solid_share: float = 0.0       # energy of the solid itself / total (0: wall at rest)

    @property
    def frequency(self) -> float:
        """[Hz], real part."""
        return self.omega.real / (2.0 * math.pi)

    @property
    def q_factor(self) -> float:
        """Re omega / (2 Im omega); inf without damping, < 0 for a growing mode."""
        return math.inf if self.omega.imag == 0.0 else self.omega.real / (2.0 * self.omega.imag)

    @property
    def velocity_potential(self) -> np.ndarray:
        """Phasor of phi [m^2/s] belonging to eta (exp(+j omega t))."""
        return 1j * self.phi_amplitude

    @property
    def equipartition_error(self) -> float:
        """|kinetic - surface| / (kinetic + surface): 0 for a film at rest without damping (a check of the solve)."""
        return abs(self.kinetic_energy - self.surface_energy) / (self.kinetic_energy + self.surface_energy)

    def effective_mass(self, reference=1.0) -> float:
        """m_eff [kg] for the amplitude at a point: reference = eta there (this mode's scaling; 1: the largest dof
        value). inf at a node."""
        size = abs(complex(reference)) ** 2
        return math.inf if size == 0.0 else 2.0 * self.total_energy / (self.omega.real ** 2 * size)

    def zero_point_thickness(self, reference=1.0) -> float:
        """x_zpf [m] at that point."""
        return math.sqrt(HBAR / (2.0 * self.omega.real * self.effective_mass(1.0))) * abs(complex(reference))


@dataclass(frozen=True, eq=False)
class FilmModes:
    """Modes nearest a target, ascending in frequency."""
    modes: tuple                   # FilmMode
    target_frequency: float        # [Hz]
    cut_multiplet: bool            # the next mode lies within MULTIPLET_TOLERANCE of one kept: ask for one more
    converged: bool                # the completeness search ended with nothing nearer
    n_unknowns: int
    operator_applications: int
    crowded: bool = False          # relaxations of a further field lie as near to the target as the farthest waves:
                                   # converged leaves out waves near 0 Hz and strongly damped ones (header)
    beyond: tuple = ()             # FilmModes behind the wanted ones, nearest first (solve_film_modes)
    shift: float = 0.0             # [rad/s] sigma of the search
    reach: float = 0.0             # [rad/s] |omega - shift| up to which every wave is in modes or beyond (beyond kept
                                   # whole); 0: the search did not converge
    seen_from: float = 0.0         # [rad/s] waves below it may be missing all the same (crowded)

    @property
    def frequencies(self) -> np.ndarray:
        """(k,) [Hz]."""
        return np.array([mode.frequency for mode in self.modes])

    @property
    def damped(self) -> bool:
        return any(mode.omega.imag != 0.0 for mode in (*self.modes, *self.beyond))

    def window(self, reach=None) -> tuple:
        """(low, high) [rad/s] of the real axis within `reach` (None: all) of the shift, where nothing is missing;
        damped waves, a circle in the complex plane: TRUSTED_WIDTH of it, for Q above least_quality()."""
        width = (self.reach if reach is None else min(reach, self.reach)) * (TRUSTED_WIDTH if self.damped else 1.0)
        return max(self.shift - width, self.seen_from), self.shift + width

    def least_quality(self) -> float:
        """Q above which window() is complete; 0 without damping."""
        if not (self.damped and 0.0 < self.reach < math.inf):
            return 0.0
        return self.shift / (2.0 * self.reach * math.sqrt(1.0 - TRUSTED_WIDTH ** 2))

    def listed_window(self) -> tuple:
        """((low, high) [Hz] or None in which `modes` alone miss nothing, [Hz] of the nearest wave left out, if any)."""
        left = [abs(mode.omega - self.shift) for mode in self.beyond[:1]]
        low, high = self.window(min(left, default=None))
        return (None if self.reach <= 0.0 else (low / (2.0 * math.pi), high / (2.0 * math.pi)),
                [mode.frequency for mode in self.beyond[:1]])


class SearchReport:
    """Progress of the mode searches of one eigen solve: callback(fraction, text), which may raise to stop the solve;
    searches: how many calls of solve_film_modes are to come."""

    def __init__(self, callback, searches=1):
        self.callback, self.searches = callback, max(int(searches), 1)
        self.done, self.what, self._last = -1, '', -math.inf

    def start(self, what) -> None:
        self.done, self.what, self._last = self.done + 1, what, -math.inf

    def at(self, share, text, always=False) -> None:
        """share: done of the present search, 0 to 1."""
        now = time.perf_counter()
        if always or now - self._last >= REPORT_SECONDS:
            self._last = now
            self.callback(min((self.done + share) / self.searches, 0.99), f'{self.what}: {text}')


def solve_film_modes(film, target_frequency, n_modes=6, *, eigen_solver=None, report=None, what='waves',
                     beyond=0) -> FilmModes:
    """FilmModes: the n_modes modes of a LinearFilm nearest target_frequency [Hz] >= 0 (0: the lowest ones; > 0 needed with
    damping or a reservoir). eigen_solver: an ArpackShiftInvertSolver runtime (None: a host one); report: a
    SearchReport, what: the name of this search in it. beyond: keep up to so many of the further modes that the search
    met anyway (EXTRA_PAIRS); each is solved as well as the others, but nearer ones may be missing between them."""
    from ...solvers.arpack_shift_invert import ArpackShiftInvertSolver
    from ...solvers.cudss_factor import release_factor
    target_frequency, n_modes = float(target_frequency), int(n_modes)
    if not (math.isfinite(target_frequency) and target_frequency >= 0.0 and n_modes >= 1):
        raise ValueError(f'{film.name}: need a target frequency >= 0 and at least one mode, got {target_frequency!r} Hz, '
                         f'{n_modes!r}')
    system = film.system
    eigen_solver = ArpackShiftInvertSolver() if eigen_solver is None else eigen_solver
    if report is not None:
        report.start(what)
        report.at(0.0, f'factorisation of {system.size:,} unknowns')
    search = _Search(system, 2.0 * math.pi * target_frequency * (1.0 + SHIFT_OFFSET), n_modes, eigen_solver, report)
    before = eigen_solver.operator_applications
    try:
        omegas, vectors, cut, converged = search.run()
        further = search.further if beyond else (omegas[:0], vectors[:, :0])
        modes, more = ([_mode(system, omega, search.gauged(omega, vector)) for omega, vector in zip(values[:most], states.T)]
                       for values, states, most in ((omegas, vectors, n_modes), (*further, beyond)))
    finally:
        release_factor(search.factor)
    if not converged:
        warnings.warn(f'{film.name}: the mode search near {target_frequency:.6g} Hz did not converge; a mode may be missing '
                      'from the list (move the target frequency or ask for fewer modes)', RuntimeWarning, stacklevel=2)
    if search.crowded:
        found = (f'only {len(modes)} of {n_modes} waves can be told from relaxations of the film temperature near '
                 f'{target_frequency:.6g} Hz' if len(modes) < n_modes else
                 f'relaxations of the film temperature lie as near to {target_frequency:.6g} Hz as the farthest waves '
                 f'asked for: waves below {search.seen_from / (2.0 * math.pi):.3g} Hz or damped within about a period '
                 'may be missing')
        warnings.warn(f'{film.name}: {found}. Put target_frequency among the wanted ones or ask for fewer',
                      RuntimeWarning, stacklevel=2)
    return FilmModes(modes=tuple(modes), target_frequency=target_frequency, cut_multiplet=cut, converged=converged,
                     crowded=search.crowded, beyond=tuple(more), shift=search.sigma,
                     reach=search.reach if converged else 0.0, seen_from=search.seen_from if search.crowded else 0.0,
                     n_unknowns=system.size, operator_applications=eigen_solver.operator_applications - before)


@dataclass(frozen=True, eq=False)
class _BandMode:
    """A FilmMode as fem.resonance_search merges the modes of several shifts."""
    mode: FilmMode

    @property
    def omega(self) -> complex:
        return self.mode.omega

    @property
    def field(self) -> np.ndarray:
        return np.concatenate([self.mode.eta, self.mode.phi_amplitude])


def solve_film_band(film, f_lo, f_hi, n_per_shift, max_modes, *, eigen_solver=None, report=None):
    """(FilmModes, info) of every wave of a LinearFilm with f_lo <= f < f_hi [Hz], at most the lowest max_modes,
    ascending: shifts whose complete windows (solve_film_modes, n_per_shift waves each) cover the band without a gap;
    info of fem.resonance_search.solve_resonances_in_band: warnings, shifts, and searched [(low, high)] [Hz], in which
    no wave is missing, least_quality, the Q above which that holds (0: undamped)."""
    from ...fem.harmonic_resonances import HarmonicResonanceSolve
    from ...fem.resonance_search import solve_resonances_in_band
    searches = []

    def solve_at(frequency, count):
        found = solve_film_modes(film, frequency, count, eigen_solver=eigen_solver, report=report, beyond=WHOLE,
                                 what=f'waves near {frequency:.4g} Hz')
        searches.append(found)
        inside = [_BandMode(mode) for mode in (*found.modes, *found.beyond)
                  if abs(mode.omega - found.shift) <= found.reach]
        return HarmonicResonanceSolve(inside, {'warnings': [], 'covered': found.window(),
                                               'operator_applications': found.operator_applications})
    solve = solve_resonances_in_band(solve_at, f_lo, f_hi, n_per_shift, max_modes,
                                     covered=lambda solve: solve.info['covered'])
    end = f_hi if len(solve.resonances) < max_modes else solve.resonances[-1].mode.frequency
    edges, searched = [f_lo, *(edge for part in sorted(solve.info['unsearched']) for edge in part), end], []
    for low, high in zip(edges[::2], edges[1::2]):
        if min(high, end) > low:
            searched.append((low, min(high, end)))
    info = {**solve.info, 'searched': searched, 'least_quality': max(found.least_quality() for found in searches)}
    return FilmModes(modes=tuple(resonance.mode for resonance in solve.resonances), target_frequency=math.nan,
                     cut_multiplet=False, converged=not info['unsearched'], n_unknowns=searches[0].n_unknowns,
                     operator_applications=info['operator_applications'],
                     crowded=any(found.crowded for found in searches)), info


class _Search:
    """The Krylov side of solve_film_modes: factor, projected operator, span, reduction (module header)."""

    def __init__(self, system, sigma, n_modes, eigen_solver, report=None):
        self.system, self.sigma, self.n_modes, self.eigen_solver = system, sigma, n_modes, eigen_solver
        self.label, self.report = system.film.name, report
        self.applications, self.stage = 0, f'looking for {n_modes}'
        self.random, self.further = np.random.default_rng(0), None      # (omega, vectors) behind the wanted ones
        more = len(system.slices) > 2          # header "Further fields"
        self.positive, self.floor = (FIELD_FRACTION, ZERO_FRACTION * sigma) if more else (POSITIVE_FRACTION, 0.0)
        self.more_fields, self.crowded, self.seen_from = more, False, 0.0
        self.reach = 0.0                       # |omega - sigma| within which the last round found nothing new
        # further fields: relaxations bar m > 1 (header); the largest m that may be tried, the pairs asked for with it
        self._behind, self._mirror, self._asked = False, np.inf, 1
        phi, eta = system.slices['phi'], system.slices['eta']
        self._projections = [self._projection(phi, system.phi_parts, system.phi_weights, system.right_null),
                             self._projection(eta, system.eta_parts, system.eta_weights, system.volume_conserved)]
        self._solid_means = None               # (parts, k): what the amplitudes of the solid add to the means of eta
        if system.solid_slices:
            active = self._projections[1][3]
            totals = np.where(active, np.bincount(system.eta_parts, system.eta_weights, minlength=len(active)), 1.0)
            self._solid_means = np.where(active[:, None], system.solid_weights / totals[:, None], 0.0)
        self.factor = self._factorized(eigen_solver)
        self.lift = self._lifted() if sigma == 0.0 and system.volume_conserved.any() else None

    def _lifted(self) -> tuple:
        """(part of every dof, e0 of all volume_conserved parts together, mean thickness 1 on each) at sigma = 0
        (header)."""
        system = self.system
        phi, eta = system.slices['phi'], system.slices['eta']
        labels = np.concatenate([system.phi_parts, system.eta_parts])
        entries = system.stiffness.tocoo()
        if (labels[entries.row] != labels[entries.col])[entries.data != 0.0].any():
            raise ValueError(f'{self.label}: a term couples film parts that share no helium: the modes need a target '
                             'frequency > 0')
        constant = np.zeros(system.size)
        constant[phi] = system.volume_conserved[system.phi_parts]
        response = self.factor.solve_host(system.capacity @ constant)
        _, parts, weights, active = self._projections[1]
        products = weights * response[eta].real
        means = np.bincount(parts, products, minlength=len(active))
        if (np.abs(means) <= ZERO_LEVEL * np.bincount(parts, np.abs(products), minlength=len(active)))[active].any():
            raise ValueError(f'{self.label}: raising the level of a film part takes no helium (attractive terms cancel '
                             'its restoring force): the modes need a target frequency > 0')
        return labels, response / np.where(active, means, 1.0)[labels]

    @staticmethod
    def _projection(block, parts, weights, flags) -> tuple:
        """(slice, dofs' part, weights normalised to sum 1 per part, 1 on the parts to treat)."""
        totals = np.bincount(parts, weights, minlength=len(flags))
        active = flags & (totals != 0.0)
        normalised = np.where(active, 1.0, 0.0)[parts] * weights / np.where(active, totals, 1.0)[parts]
        return block, parts, normalised, active

    def _factorized(self, eigen_solver):
        import scipy.sparse
        from ...solvers.arpack_shift_invert import pattern_combination
        system = self.system
        matrices, coefficients = [system.stiffness, system.capacity], [1.0, -self.sigma]
        if self.sigma == 0.0:
            if system.solid_slices:
                raise ValueError(f'{self.label}: on a vibrating solid the modes need a target frequency > 0')
            if ((system.right_null & ~system.volume_conserved).any() or self.more_fields
                    or not (system.hermitian or system.real)):
                raise ValueError(f'{self.label}: with damping, a film temperature or a helium reservoir the modes need a '
                                 'target frequency > 0')
            if system.unrestored.any():
                raise ValueError(f'{self.label}: nothing restores the level of a film part (its restoring force '
                                 'vanishes, e.g. the free surface of a filled volume without gravity): the modes need '
                                 'a target frequency > 0')
            pins = np.array([system.slices['phi'].start + int(np.argmax(system.phi_parts == part))
                             for part in np.flatnonzero(system.right_null)], dtype=np.int64)      # empty at order m >= 1
            entries = np.full(len(pins), float(np.abs(system.stiffness.diagonal()).mean()))
            matrices.append(scipy.sparse.csr_matrix((entries, (pins, pins)), shape=system.stiffness.shape))
            coefficients.append(1.0)
        operator = pattern_combination(matrices, coefficients)
        try:
            return eigen_solver.factorize_host(operator, real=system.real, symmetric=system.symmetric)
        except RuntimeError as error:
            raise ValueError(f'{self.label}: the film operator is singular at the target frequency ({error}); move the '
                             'target slightly') from error

    def project(self, vector) -> np.ndarray:
        """Q vector (a new array)."""
        result = np.array(vector)
        if self.lift is not None:                      # eta by e0, before phi^: e0 may hold a potential (a flow)
            labels, response = self.lift
            result = result - self._means(result, self._projections[1])[labels] * response
        for projection in self._projections[:1 if self.lift is not None else 2]:
            block, parts, _, active = projection
            if active.any():
                means = self._means(result, projection)
                if self._solid_means is not None and projection is self._projections[1]:
                    means = means + self._solid_means @ result[self.system.solid_slices['solid']]
                result[block] = result[block] - means[parts]
        return result

    @staticmethod
    def _means(vector, projection) -> np.ndarray:
        """Weighted mean of one block of the vector over each part to treat (0 on the others)."""
        block, parts, weights, active = projection
        product = weights * vector[block]
        means = np.bincount(parts, product.real, minlength=len(active))
        if np.iscomplexobj(product):
            means = means + 1j * np.bincount(parts, product.imag, minlength=len(active))
        return means

    def apply(self, vector, mirror=None) -> np.ndarray:
        """T_Q vector; mirror (m of the header): S vector."""
        self.applications += 1
        if self.report is not None:
            self.report.at(min(self.applications / self.expected, 0.95), f'{self.stage} ({self.applications} steps)')
        projected = self.project(np.asarray(vector).reshape(-1))
        result = self.project(self.factor.solve_host(self.system.capacity @ projected))
        return result if mirror is None else projected + (mirror + 1.0) * self.sigma * result

    def _eigs(self, count, mirror=None, locked=None, max_restarts=None) -> tuple:
        """(omega, vectors) of the `count` largest pairs of T_Q (S with a mirror) outside the orthonormal `locked`,
        infinite omega left out; whether ARPACK converged."""
        from ...solvers.arpack_shift_invert import MAX_RESTARTS

        def operator(vector):
            image = self.apply(vector, mirror)
            return image if locked is None else self._outside(locked, image)
        start = self.project(self.random.standard_normal(self.system.size))
        theta, vectors, _, converged = self.eigen_solver.eigs(operator, self.system.size, count, start,
                                                              real=self.system.real,
                                                              max_restarts=max_restarts or MAX_RESTARTS)
        theta = np.asarray(theta)
        kept = np.abs(theta) > 1e-14 * max(float(np.abs(theta).max()) if theta.size else 0.0, 1e-300)
        if mirror is not None:
            theta = (theta - 1.0) / ((mirror + 1.0) * self.sigma)
            kept &= np.abs(theta) * self.sigma > 1e-14
        return self.sigma + 1.0 / theta[kept], np.asarray(vectors)[:, kept], converged

    def run(self) -> tuple:
        """(omega (k,), projected vectors (n, k), cut multiplet, complete) of the wanted modes, ascending in Re omega."""
        from ...solvers.arpack_shift_invert import arnoldi_basis_size
        limit = self.system.size - 2
        if limit < 1:
            raise ValueError(f'{self.label}: too few free dofs for a mode ({self.system.size}); refine the mesh')
        count = min((2 if self.sigma == 0.0 else 1) * self.n_modes + EXTRA_PAIRS, limit)
        mirror = 1.0 if self.more_fields else None
        self.expected = (APPLICATIONS_PER_BASIS[len(self.system.slices)]
                         * arnoldi_basis_size(count, self.system.size, getattr(self.eigen_solver, 'subspace_size', 0)))
        while True:
            omega, vectors, converged = self._eigs(count, mirror)
            if int(self._waves(omega).sum()) >= self.n_modes or count == limit or not converged:
                break
            if self.more_fields and (self._sizes(omega, mirror) <= 1.0 + ZERO_FRACTION).any():       # no wave is left
                break
            count = min(2 * count, limit)
        if not omega.size:
            raise RuntimeError(f'{self.label}: the eigen solve found no mode; move the target frequency')

        span, complete = self._basis(vectors), False
        for _ in range(MAX_COMPLETENESS_ROUNDS):
            omega, modes = self._reduced(span)
            order = self._wanted(omega)
            self.stage = f'{min(len(order), self.n_modes)} of {self.n_modes} found, looking for any nearer the target'
            reach = np.inf                     # distance from the shift within which every mode must be in the span
            if len(order) >= self.n_modes:
                last = omega[order[self.n_modes - 1]]
                reach = abs(last - self.sigma) + MULTIPLET_TOLERANCE * abs(last)
            self.reach = reach
            if span.shape[1] >= limit:
                complete = True
                break
            if self.more_fields and not len(order):
                break
            vectors, found_all = (self._missing_waves(omega, modes, order, reach, limit) if self.more_fields else
                                  self._missing(span, reach, limit))
            if not vectors.shape[1]:
                complete = found_all
                break
            grown = self._basis(np.column_stack([span, vectors]))
            if grown.shape[1] == span.shape[1]:
                complete = found_all
                break
            span = grown
        if not len(order):
            raise RuntimeError(f'{self.label}: no oscillating mode near the target frequency (only relaxations): move '
                               'target_frequency to a wave')
        kept, rest = order[:self.n_modes], order[self.n_modes:]
        self.crowded = self.more_fields and (self._behind or len(kept) < self.n_modes)
        cut = bool(len(rest)) and bool((np.abs(omega[rest[:1]] - omega[kept])
                                        < MULTIPLET_TOLERANCE * np.abs(omega[kept])).any())
        self.further = omega[rest], modes[:, rest]
        kept = kept[np.argsort(omega[kept].real)]
        return omega[kept], modes[:, kept], cut, complete

    def _missing(self, span, reach, limit) -> tuple:
        """(vectors of modes outside the span within reach (n, k), whether k = 0 means that there is none)."""
        omega, vectors, converged = self._eigs(min(max(2, self.n_modes // 2), limit - span.shape[1]), locked=span)
        return vectors[:, self._sizes(omega) * reach > 1.0], converged

    # ---- further fields: a search that relaxations cannot disturb (header) ----
    def _missing_waves(self, omega, modes, order, reach, limit) -> tuple:
        """_missing with further fields, omega and modes those of the span: relaxations come along when m > 1."""
        if np.isfinite(reach) and reach > CLOSE * self.sigma and not self._behind:
            mirror = min(1.0 + 2.0 * reach / self.sigma, self._mirror)
            while mirror >= LEAST_MIRROR and int(self._relaxing(omega).sum()) <= MOST_RELAXATIONS:
                vectors, converged = self._above(omega, modes, mirror, self._least_size(mirror, reach), self._asked,
                                                 limit, FEW_RESTARTS)
                self._asked = 2 * self._asked if converged else 1
                if converged or vectors.shape[1]:
                    return vectors, converged
                mirror = self._mirror = 0.5 * (mirror + 1.0)
            self._behind = True
        if self._behind or not np.isfinite(reach):                 # crowded, or fewer waves than wanted
            smallest = float(self._sizes(omega[order[:self.n_modes]], 1.0).min())
            bound = min((1.0 - 2.0 * MULTIPLET_TOLERANCE) * smallest, self._least_size(1.0, CLOSE * self.sigma))
            bound = max(bound, 1.0 + ZERO_FRACTION)
            self.seen_from = self.sigma * (bound - 1.0) / (bound + 1.0)
        else:
            bound = self._least_size(1.0, reach)
        return self._above(omega, modes, 1.0, bound, max(2, self.n_modes // 2), limit)

    def _above(self, omega, modes, mirror, bound, pairs, limit, max_restarts=None) -> tuple:
        """(vectors of up to `pairs` pairs with |psi| > bound besides the modes given, whether ARPACK converged)."""
        locked = modes[:, self._sizes(omega, mirror) > bound]
        if locked.shape[1]:
            locked = self._basis(locked)
        found, vectors, converged = self._eigs(min(pairs, limit - locked.shape[1]), mirror, locked, max_restarts)
        return vectors[:, self._sizes(found, mirror) > bound], converged

    def _sizes(self, omega, mirror=None) -> np.ndarray:
        """|theta| of T_Q, with a mirror |psi| of S, that belongs to omega."""
        distance = np.abs(omega - self.sigma)
        return 1.0 / distance if mirror is None else np.abs(omega + mirror * self.sigma) / distance

    def _least_size(self, mirror, reach) -> float:
        """Least |psi| of a wave within reach (header)."""
        ratio = self.sigma / reach
        return (mirror + 1.0) * ratio - 1.0 if ratio >= 1.0 else math.sqrt(1.0 + (mirror ** 2 - 1.0) * ratio ** 2)

    @staticmethod
    def _outside(span, vector) -> np.ndarray:
        """(1 - P P^H) vector, twice for orthogonality to roundoff."""
        for _ in range(2):
            vector = vector - span @ (span.conj().T @ vector)
        return vector

    def _basis(self, vectors) -> np.ndarray:
        """Orthonormal (n, r) basis of the span of eigenvectors; a real pencil: of their real and imaginary parts."""
        vectors = vectors / np.linalg.norm(vectors, axis=0)
        if self.system.real and np.iscomplexobj(vectors):
            vectors = np.column_stack([vectors.real, vectors.imag])
        left, sizes, _ = np.linalg.svd(vectors, full_matrices=False)
        return left[:, sizes > math.sqrt(RANK_TOLERANCE) * sizes[0]]

    def _reduced(self, span) -> tuple:
        """(omega (r,), vectors (n, r)) of the pencil on an invariant span (module header)."""
        import scipy.linalg
        system = self.system
        if system.hermitian:
            energy = span.conj().T @ (system.stiffness @ span)
            sizes, rotation = np.linalg.eigh(0.5 * (energy + energy.conj().T))
            if sizes[0] > RANK_TOLERANCE * sizes[-1]:
                basis = span @ (rotation / np.sqrt(sizes))
                action = basis.conj().T @ (system.capacity @ basis)
                inverse, mixing = np.linalg.eigh(0.5 * (action + action.conj().T))
                kept = np.abs(inverse) > 1e-14 * np.abs(inverse).max()
                return 1.0 / inverse[kept], basis @ mixing[:, kept]
        image = np.column_stack([self.apply(column) for column in span.T])
        theta, mixing = scipy.linalg.eig(span.conj().T @ image)
        kept = np.abs(theta) > 1e-14 * np.abs(theta).max()
        return self.sigma + 1.0 / theta[kept], span @ mixing[:, kept]

    def _waves(self, omega) -> np.ndarray:
        return np.real(omega) > np.maximum(self.positive * np.abs(omega), self.floor)

    def _relaxing(self, omega) -> np.ndarray:
        return np.abs(np.real(omega)) <= np.maximum(self.positive * np.abs(omega), self.floor)

    def _wanted(self, omega) -> np.ndarray:
        """Indices of the waves (Re omega > 0), nearest the target first."""
        waves = np.flatnonzero(self._waves(omega))
        return waves[np.argsort(np.abs(omega[waves] - self.sigma), kind='stable')]

    def gauged(self, omega, vector) -> np.ndarray:
        """The vector with the mean potential of its film parts that the 'phi' rows demand."""
        block, parts, _, active = self._projections[0]
        if not active.any():
            return vector
        system, eta = self.system, self.system.slices['eta']
        demanded = (system.stiffness @ vector)[eta] / omega - (system.capacity @ vector)[eta]
        sums = np.zeros(len(active), dtype=np.result_type(demanded.dtype, np.float64))
        np.add.at(sums, system.eta_parts, demanded)
        totals = np.bincount(parts, system.phi_weights, minlength=len(active))
        shift = np.where(active, sums, 0.0) / np.where(active, totals, 1.0)
        result = np.array(vector, dtype=np.result_type(np.asarray(vector).dtype, shift.dtype))
        result[block] += shift[parts]
        return result


def _mode(system, omega, vector) -> FilmMode:
    """FilmMode of a scaled eigenvector."""
    film = system.film
    left, right = system.stiffness @ vector, omega * (system.capacity @ vector)
    size = np.linalg.norm(left) + np.linalg.norm(right)
    values = system.to_fields(vector)
    wall, peak = film.wall, int(np.argmax(np.abs(values['eta'])))
    largest = values['eta'][peak]
    if wall is not None:
        moved = wall.shapes @ values['solid']                            # (n_dofs, components)
        sizes = np.linalg.norm(moved, axis=1)
        point = int(np.argmax(sizes))
        if sizes[point] > abs(largest):                                  # real in its largest component there
            along = moved[point, np.argmax(np.abs(moved[point]))]
            largest = sizes[point] * along / abs(along)
    if largest == 0.0:
        raise RuntimeError(f'{film.name}: a mode at {complex(omega).real / (2.0 * math.pi):.6g} Hz does not move the film '
                           'surface')
    factor = 1.0 / largest
    values = {name: factor * array for name, array in values.items()}
    eta, phi = values.pop('eta'), values.pop('phi')
    surface = 0.5 * float(np.vdot(eta, film.restoring_matrix @ eta).real)
    flow = np.concatenate([phi, values['bulk']]) if film.extended else phi
    kinetic, share, flowing = 0.5 * float(np.vdot(flow, film.potential_stiffness @ flow).real), 0.0, 0.0
    if film.corners is not None:
        surface += 0.5 * float(np.vdot(values['corner'], film.corners.restoring @ values['corner']).real)
    if wall is not None:
        amplitude, rate = values['solid'], values['solid_rate']
        elastic = 0.5 * float(np.vdot(amplitude, wall.stiffness @ amplitude).real)
        moving = 0.5 * float(np.vdot(rate, wall.solid_mass @ rate).real)
        surface += elastic + float(np.vdot(eta, wall.lifted @ amplitude).real)
        if film.corners is not None:
            surface += float(np.vdot(values['corner'], wall.lifted_corners @ amplitude).real)
        kinetic += 0.5 * float(np.vdot(rate, wall.mass @ rate).real)
        if film.flow is not None:
            flowing = -float((np.vdot(eta, film.flow @ phi) + np.vdot(amplitude, film.wall_flow.stretched @ phi)).imag)
        share = (elastic + moving) / (surface + kinetic + flowing)
    own = np.asarray(vector) * factor
    own[system.own_size:] = 0.0                         # without the added fields: the film's (and the solid's) own energy
    total = (0.25 * float(np.vdot(own, system.stiffness @ own).real) if wall is None else
             0.5 * (surface + kinetic + flowing))       # the same without damping, whose terms are no energy
    return FilmMode(omega=complex(omega), eta=eta, phi_amplitude=phi, surface_energy=surface, kinetic_energy=kinetic,
                    total_energy=total, residual=float(np.linalg.norm(left - right) / size), extra=values,
                    solid_share=share)
