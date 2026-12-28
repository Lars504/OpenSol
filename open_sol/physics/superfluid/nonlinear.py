"""FilmTimeStepper, the superfluid film at any amplitude in time: thickness h and velocity potential phi of the full film
energy, advanced by an implicit step that keeps the energy and the volume, with its drives, initial states and records;
its temperature is that of heating.py.
Host numpy, scipy inside functions."""
# Energy (rho_s h = m(h) the mobile mass per area, v0 a steady background flow, V every static potential):
#   H = int [m(h) |v0 + grad phi|^2 / 2 + rho U(h) + sigma |grad h|^2 / 2 + rho h V] dA
#   rho h_t = dH/dphi = -div(m (v0 + grad phi)),    rho phi_t = -dH/dh - Gamma rho phi  (Gamma: linear_damping)
# About the film at rest d (static_profile): eta = h - d and only differences from rest enter, so a film at rest stays at
# rest to the last digit whatever V and the substrate do. With m_d = m(d), g = grad phi, R = law.energy_remainder(d, eta):
#   E = int [m |g|^2 / 2 + (m - m_d) v0.g + (m - m_d - m_d' eta) |v0|^2 / 2 + rho R + sigma |grad eta|^2 / 2] dA
# is the energy above rest (int m_d v0.g = 0: the background flow has no divergence and leaves nowhere; its pressure
# m_d' |v0|^2 / 2 belongs to the static potential of the feature that sets it, solver.py header).
#
# One step a, from (eta0, phi0), unknowns delta = eta1 - eta0 and p = (phi0 + phi1) / 2; bars: means of both ends,
# [m] = (m1 - m0) / (h1 - h0), K = v0.g + |g|^2 / 2, D = (R1 - R0) / delta (law.mean_potential_change),
#   w: test functions, V_dr: potential of the drives
#   rho M delta         = a int [mbar grad p + (mbar - m_d) v0] . grad w
#   2 rho M (p - phi0)  = -a {int [[m] Kbar + ([m] - m_d') |v0|^2 / 2 + rho D + rho V_dr] w + sigma S etabar + Gamma rho M p}
# Testing the first line with 2 (p - phi0), the second with delta gives, for any step length,
#   E1 - E0 = -int rho V_dr delta - Gamma p^T rho M delta      (work of the drives - loss),   int delta = 0:
# both hold to the tolerance of the Newton iteration, not to an order of a. Linear waves turn at (2 / a) atan(omega a / 2):
# late by (omega a)^2 / 12, no damping.
#
# With heat (set_heat: heating.TypedHeat or SolvedHeat), J(mu', ..) the mass that evaporates per area, taken at
#   mu' = -2 (p - phi0) / a - Gamma p - V_p   (V_dr = V_p of the pressures + V_T of the warmth, which belongs to the liquid),
# the first line gains -a int J w. Tested as above:
#   E1 - E0 = -int V_dr (rho delta + a J) - Gamma int p (rho delta + a J) - a int J (mu' - V_T),   int rho delta = -a int J:
# work of the drives on the flow (-div of it is rho delta + a J), loss, and what the helium that left had in energy. A
# typed temperature gives V_T as a drive, a solved one with J from the iterate. Light (set_light) adds a potential to
# V_dr that follows delta (light_in_time.LightInTime). The mobile mass is then `share` x m(h),
# share = rho_s(T) / rho_s(T0), one value per point and step; where it changes, m |v0 + grad phi|^2 / 2 turns to heat.
#
# Why implicit. The kinetic energy m(h) |grad phi|^2 / 2 couples h and phi, so H does not split into parts with explicit
# flows; ripples have omega ~ k^2, which ties an explicit step to the square of the smallest element; the quadratic mass
# matrix cannot be lumped. The implicit step follows the waves of interest and costs a few banded solves on a line.
#
# Newton: the matrix of an earlier iterate is kept while the corrections shrink fast enough (_Band.slow, _Sparse.slow)
# and the step length stays; start value: the last two mean rates, extrapolated. Scaling: phi in units of `ratio` = sqrt(A /
# L) x eta (mean diagonals of the linear film), the two equations by the mass diagonal. Lines and outlines: LAPACK band
# solver after a reverse Cuthill-McKee numbering, both fields of a point side by side; else the film's 'linear' solver.
# Held dofs keep eta = 0 and phi = 0 (a large reservoir at rest): the energy still balances, the volume does not.
#
# A vibrating solid under a flat film (set_solid): wall_in_time.WallInTime; its unknowns are a border of the matrix.
import math
from dataclasses import dataclass, replace

import numpy as np

from ...fem.fixed_pattern import FixedPatternCsr
from .convex_edges import typical_thickness
from .laws import atomic_layers, dispersion_omega
from .solver import MIN_ATOMIC_LAYERS, ShownWave

NEWTON_TOLERANCE = 1e-11          # error left in a step / the largest thickness change so far
AMPLITUDE_FLOOR = 1e-6            # x the film thickness: the least that counts as the largest change
MAX_ITERATIONS = 30
FIRST_CONTRACTION = 0.3           # assumed shrinking of the corrections before two of them are known
LOST_CONTRACTION = 0.9            # corrections that shrink less than this with a new matrix: the step failed
MAX_LEVEL = 12                    # a step is halved up to 2^-12 of its length
CALM_STEPS = 16                   # steps of one length before a longer one is tried
CALM_ERROR = 1.0 / 16.0           # x time_tolerance: a step twice as long (error x 8) then still passes
THINNEST = 0.02                   # x the film at rest: below it a film counts as ruptured
DRY_LAYERS = 2.0                  # atomic layers below which a film that evaporates counts as dry: they are solid
BAND_LIMIT = 12                   # half bandwidth of one field up to which the band solver is used
STEPS_PER_PERIOD = 20             # of the automatic time step
WAVE_ELEMENTS = {1: 16.0, 2: 8.0}  # elements per wavelength of the wave it resolves, by element order
_SLOPE_STEP = 1e-4                # relative thickness step of the derivatives of a thickness-dependent rho_s
_FRACTION_PROBES = np.array([0.5, 0.8, 1.0, 1.25, 2.0])    # x the thickness: does rho_s / rho depend on it?


@dataclass(frozen=True, eq=False)
class FilmState:
    """The film at one time, what time participants receive: thickness h [m], velocity potential phi [m^2/s] and eta = h -
    film at rest [m], read-only (n_dofs,) dof arrays of solver.space."""
    time: float
    thickness: np.ndarray
    phi: np.ndarray
    eta: np.ndarray


def signal_step(signal) -> float:
    """[s] 1/20 of the shortest period with a noticeable share of an acoustics.signals.Signal (about 1 % of the peak of
    its spectrum)."""
    highest = {'gaussian_pulse': lambda: 0.7 / signal.width, 'ricker': lambda: 2.8 * signal.frequency,
               'sine': lambda: signal.frequency,
               'tone_burst': lambda: signal.frequency * (1.0 + 2.0 / signal.cycles)}[signal.kind]()
    return 1.0 / (20.0 * highest)


class SignalPattern:
    """A field on the film times a time signal, still or moving: what a source gives FilmTimeStepper.add_drive.
    signal: acoustics.signals.Signal; field(solver, points (m, q, d)) -> (m, q) at rest; mask: grid elements it acts on;
    speeds [m/s] per axis of the drawing."""

    def __init__(self, signal, field, mask, speeds):
        self.signal, self.field, self.mask = signal, field, mask
        self.speeds = np.asarray(speeds, dtype=np.float64)
        self.still = not self.speeds.any()
        self._space = self._here = self._profile = None

    def _take(self, solver, space) -> None:
        """The pattern at rest of a film space, once."""
        if self._space is not space:
            here = solver.elements_in(self.mask)[:, None]
            self._space, self._here, self._profile = space, here, here * self.field(solver, space.points)

    def _moved(self, points, time) -> np.ndarray:
        return points - self.speeds[:points.shape[-1]] * time

    def __call__(self, solver, space, time):
        """(m, q) values at a time [s], None while the signal is 0."""
        strength = float(self.signal.value(time))
        if strength == 0.0:
            return None
        self._take(solver, space)
        if self.still:
            return strength * self._profile
        return strength * (self._here * self.field(solver, self._moved(space.points, time)))

    def mean(self, solver, space, time, span):
        """(m, q) mean over [time, time + span]: Gauss points on parts of half the shortest period; None for 0."""
        steps = span / signal_step(self.signal)
        parts = max(1, math.ceil(steps / 10.0))
        nodes, weights = np.polynomial.legendre.leggauss(3 if steps <= 2.0 else 6)
        times = time + span * (np.arange(parts)[:, None] + 0.5 * (nodes + 1.0)) / parts
        strengths = np.asarray(self.signal.value(times)) * (0.5 * weights / parts)
        if not strengths.any():
            return None
        self._take(solver, space)
        if self.still:
            return float(strengths.sum()) * self._profile
        return sum(strength * (self._here * self.field(solver, self._moved(space.points, moment)))
                   for moment, strength in zip(times.ravel(), strengths.ravel()) if strength)

    def extremes(self, solver, space) -> np.ndarray:
        """Flat indices of the quadrature points where the pattern at rest is largest and smallest."""
        self._take(solver, space)
        return np.array([self._profile.argmax(), self._profile.argmin()])

    def at_places(self, solver, space, times, places) -> np.ndarray:
        """(times, places) values at flat indices of quadrature points."""
        self._take(solver, space)
        strengths = np.asarray(self.signal.value(times))
        if self.still:
            return strengths[:, None] * self._profile.ravel()[places]
        points = space.points.reshape(1, -1, space.points.shape[-1])[:, places]
        here = self._here[places // space.weights.shape[1], 0]
        return np.array([strength * here * self.field(solver, self._moved(points, time))[0]
                         for time, strength in zip(times, strengths)])


# ---- linear systems of one step ----
def _numbering(space) -> tuple:
    """(place of every dof in a reverse Cuthill-McKee order, half bandwidth) of the film's pattern."""
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    order = reverse_cuthill_mckee(space.from_data(np.ones(space.pattern.nnz)), symmetric_mode=True)
    place = np.empty(space.n_dofs, dtype=np.int64)
    place[order] = np.arange(space.n_dofs)
    placed = place[space.element_dofs]
    return place, int((placed.max(axis=1) - placed.min(axis=1)).max())


class _Band:
    """Factor of the step matrix by LAPACK's band LU; blocks (m, 2n, 2n) with the local unknowns 2 i + field."""
    slow = 0.1                    # corrections that shrink less than this ask for a new matrix

    def __init__(self, space, place, width):
        from scipy.linalg.lapack import dgbtrf, dgbtrs
        self._factorize, self._substitute = dgbtrf, dgbtrs
        self.side = 2 * width + 1                                       # sub- and super-diagonals
        self.rows = 3 * self.side + 1                                   # of LAPACK's band array, fill rows included
        self.size = 2 * space.n_dofs
        self.order = (2 * place[:, None] + np.arange(2)).ravel()        # place of unknown 2 i + field
        own = self.order.reshape(-1, 2)[space.element_dofs].reshape(space.n_elements, -1)               # (m, 2n)
        self._slots = 2 * self.side + own[:, :, None] - own[:, None, :] + self.rows * own[:, None, :]
        held = np.repeat(space.held, 2)
        self._kept = self._held_slots = None
        if held.any():
            local = held.reshape(-1, 2)[space.element_dofs].reshape(space.n_elements, -1)
            self._kept = ~(local[:, :, None] | local[:, None, :])
            self._held_slots = 2 * self.side + self.rows * self.order[held]
        self._factor = None

    def factorize(self, blocks) -> None:
        if self._kept is not None:
            blocks = blocks * self._kept
        band = np.bincount(self._slots.ravel(), weights=blocks.ravel(), minlength=self.rows * self.size)
        if self._held_slots is not None:
            band[self._held_slots] = 1.0
        factor, pivots, info = self._factorize(band.reshape((self.rows, self.size), order='F'), self.side, self.side,
                                               overwrite_ab=1)
        if info != 0:
            raise RuntimeError(f'the band matrix of a step is singular (LAPACK dgbtrf: {info})')
        self._factor = factor, pivots

    def solve(self, right_side) -> np.ndarray:
        """(n_dofs, 2) solution; right side (n_dofs, 2), 0 on held dofs."""
        ordered = np.empty(self.size)
        ordered[self.order] = right_side.ravel()
        factor, pivots = self._factor
        solution, info = self._substitute(factor, self.side, self.side, ordered, pivots, overwrite_b=1)
        if info != 0:
            raise RuntimeError(f'the band solve of a step failed (LAPACK dgbtrs: {info})')
        return solution.reshape(-1)[self.order].reshape(-1, 2)


class _Sparse:
    """The same through a SparseDirectSolver on a fixed pattern, held dofs left out."""
    slow = 0.3                    # a factorisation costs as much as some twenty solves

    def __init__(self, space, linear_solver):
        if linear_solver is None:
            from ...solvers.sparse_direct import SparseDirectSolver
            linear_solver = SparseDirectSolver(backend='cpu')
        self.solver = linear_solver
        self.free = np.repeat(~space.held, 2)
        self.pattern = FixedPatternCsr(2 * space.n_dofs, [space.element_dofs], free=self.free, block=2)
        self._factor = None

    def factorize(self, blocks) -> None:
        data = self.pattern.zeros()
        self.pattern.add(data, 0, blocks)
        previous, self._factor = self._factor, None
        self._factor = self.solver.factorize_host(self.pattern.reduced(data), real=True, previous=previous)

    def solve(self, right_side) -> np.ndarray:
        solution = np.zeros(self.free.size)
        solution[self.free] = np.asarray(self._factor.solve_host(right_side.ravel()[self.free])).reshape(-1)
        return solution.reshape(-1, 2)


# ---- what a step works with ----
class _Mobile:
    """m(h) = rho_s h [kg/m^2] with its slope and divided difference; fast when rho_s does not depend on h."""

    def __init__(self, helium, thickness):
        self.density, self.fraction = helium.density, helium.superfluid_fraction
        found = np.asarray(self.fraction(_FRACTION_PROBES * float(thickness)), dtype=np.float64)
        self.constant = float(found.flat[0]) * self.density if np.ptp(found) <= 1e-12 else None

    def _of(self, h):
        return self.density * np.asarray(self.fraction(h), dtype=np.float64) * h

    def values(self, h) -> tuple:
        """(m, dm/dh)."""
        if self.constant is not None:
            return self.constant * h, self.constant
        step = _SLOPE_STEP * h
        return self._of(h), (self._of(h + step) - self._of(h - step)) / (2.0 * step)

    def quotient(self, first, last, mobile_first, mobile_last) -> tuple:
        """((m1 - m0) / (h1 - h0), its derivative by h1)."""
        if self.constant is not None:
            return self.constant, 0.0
        middle, change = 0.5 * (first + last), last - first
        step = _SLOPE_STEP * middle
        low, centre, high = self._of(middle - step), self._of(middle), self._of(middle + step)
        near = np.abs(change) < step                       # there the slope at the middle, off by ~ (change / h)^2 / 24
        quotient = np.where(near, (high - low) / (2.0 * step),
                            (mobile_last - mobile_first) / np.where(near, 1.0, change))
        return quotient, 0.5 * (high - 2.0 * centre + low) / step ** 2


class _Rest:
    """The film at rest and the background flow v0 (None: none) at the quadrature points: what E is measured from. dry [m]:
    the thickness at which a film that evaporates counts as dry, 0 without evaporation."""

    def __init__(self, space, mobile, profile, velocity, edges, dry=0.0):
        self.profile, self.velocity, self.edges = profile, velocity, edges     # edges: convex_edges.EdgesAtRest or None
        self.thickness = profile.thickness                                                      # (n_dofs,)
        self.local = space.values_at_quadrature(profile.thickness)                              # (m, q)
        self.mobile, self.mobile_slope = mobile.values(self.local)
        self.half_square = None if velocity is None else 0.5 * (velocity ** 2).sum(axis=-1)
        self.least, self.least_local = ((THINNEST - 1.0) * h if not dry else                    # smallest eta
                                        np.maximum(THINNEST * h, np.minimum(dry, 0.5 * h)) - h
                                        for h in (self.thickness, self.local))


@dataclass(eq=False)
class _Now:
    """(eta, phi) with the quadrature values a step starts from."""
    eta: np.ndarray               # (n_dofs,)
    phi: np.ndarray
    local: np.ndarray             # (m, q) eta
    slope: np.ndarray             # (m, q, c) grad phi
    thickness: np.ndarray         # (m, q) h
    mobile: np.ndarray            # (m, q) m(h)


@dataclass(eq=False)
class _Point:
    """Residual of an iterate and the coefficients of its matrix."""
    first: np.ndarray             # residual of the thickness equation (n_dofs,)
    second: np.ndarray            # of the potential equation
    middle: np.ndarray            # mbar
    half_mobile_slope: object     # m'(h1) / 2
    flow: np.ndarray              # v0 + grad p
    end_flow: np.ndarray          # v0 + grad phi1
    quotient: object              # [m]
    stiffness: np.ndarray         # d(potential equation) / d(eta1) at the quadrature points
    edges: object                 # its element blocks at convex edges, None without them
    mass_terms: tuple             # what heat adds to the blocks (0, 0), (0, 1), (1, 0), (1, 1) of _blocks: coefficients of
                                  # mass matrices at the quadrature points by delta, p, None: nothing


# ---- the stepper ----
class FilmTimeStepper:
    """Time stepper of a SuperfluidFilmBase at order 0 (module header). time_step [s]: the longest step, None: automatic
    (automatic_step); time_tolerance: None keeps the steps, else they are halved until the estimated error of one step is
    below it (relative to the largest wave so far).

    Registration before the first step: add_drive, add_initial, add_record, include. solver.time_participants move after
    every step."""

    still = False                                # still_film.StillFilm: the film stays at rest

    def __init__(self, solver, *, time_step=None, time_tolerance=None):
        if solver.azimuthal_order:
            raise ValueError(f'{solver.label}: a time-dependent run needs azimuthal_order 0 (waves of finite height mix the '
                             'orders around the axis)')
        for value, what in ((time_step, 'time_step'), (time_tolerance, 'time_tolerance')):
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise ValueError(f'{solver.label}: {what} must be > 0, got {value!r}')
        self.solver = solver
        self.time_step, self.time_tolerance = time_step, time_tolerance
        self.records = []                     # .sample(stepper, time)
        self._drives, self._initial = {}, {}  # name -> f
        self._drive_steps = {}                # name -> longest step [s] that follows the drive
        self._make_heat = self._heat = self._share = None
        self.light = None                     # light_in_time.LightInTime of a light_drive
        self._make_wall = self.wall = None    # wall_in_time.WallInTime of a vibrating solid
        self.temperature_change = None        # (n_dofs,) T - T0 [K] now, averaged around every film point; None: no heat
        self.largest_warming = 0.0            # [K] now
        self._included = set()
        self._longest = None
        self._system = self._rest = self._now = None
        self._factored, self._contraction = None, FIRST_CONTRACTION
        self._pushing = None                  # rho V [Pa] with the light of the last iterate
        self.steps = 0
        solver.counters.update(film_steps=0, step_iterations=0, step_factorizations=0, steps_repeated=0)

    # ---- registration ----
    def add_drive(self, name, potential, longest_step=math.inf) -> None:
        """potential(solver, space, time) -> (m, q) potential per mass [m^2/s^2] on the film surface at that time, None for
        none; longest_step [s]: the longest one that still follows it."""
        self._register(self._drives, name, potential)
        self._drive_steps[name] = float(longest_step)

    def set_heat(self, make) -> None:
        """make(solver, space) -> heating.TypedHeat or SolvedHeat, called once at the start."""
        if self._make_heat is not None:
            raise ValueError(f'{self.solver.label}: a film has one temperature')
        self._make_heat = make

    def set_light(self, name, light, make_heat) -> None:
        """light: light_in_time.LightInTime; make_heat: as in set_heat, for a film with a temperature that nothing but
        the light heats."""
        if self.light is not None:
            raise ValueError(f'{self.solver.label}: a film has one light_drive')
        self.light, self._light_heat = light, make_heat
        self._drive_steps[name] = light.power.longest_step
        self.add_record(light)

    def set_solid(self, make) -> None:
        """make(stepper) -> wall_in_time.WallInTime, called once at the start: the solid that moves with the film."""
        if self._make_wall is not None:
            raise ValueError(f'{self.solver.label}: one vibrating solid under a film')
        self._make_wall = make

    def add_initial(self, name, state) -> None:
        """state(solver, space) -> (eta [m], phi [m^2/s]) dof arrays added to the film at rest at the start; with a
        vibrating solid it may add the amplitudes and rates of its modes."""
        self._register(self._initial, name, state)

    def add_record(self, record):
        self.records.append(record)
        return record

    def include(self, name) -> None:
        """The linear term `name` of the solver has its counterpart in a time-dependent run (every other one but
        linear_damping and the background flow is refused at the start)."""
        self._included.add(name)

    def _register(self, table, name, entry) -> None:
        if name in table:
            raise ValueError(f"{self.solver.label}: '{name}' is registered twice")
        table[name] = entry

    # ---- step length ----
    def automatic_step(self) -> float:
        """[s] 1 / STEPS_PER_PERIOD of the period of a wave WAVE_ELEMENTS (mean) elements long, the shortest the mesh
        resolves well, where it is fastest."""
        solver = self.solver
        space, helium = solver.static_space, solver.helium
        size = float((space.element_areas * solver.element_sizes).sum()) / space.area
        local = space.values_at_quadrature(solver.profile.thickness)
        if solver.edge_force is not None:                             # no wave fits on the thin strip at an edge
            local = np.maximum(local, typical_thickness(space, local))
        omega = dispersion_omega(2.0 * math.pi / (WAVE_ELEMENTS[solver.order] * size), local, solver.law,
                                 np.asarray(helium.superfluid_fraction(local)), helium.surface_tension, helium.density)
        return 2.0 * math.pi / (STEPS_PER_PERIOD * float(np.max(omega)))

    def longest_step(self) -> float:
        """The longest step [s]: time_step, or the automatic one and what the drives ask for."""
        if self._longest is None:
            follow = min(self._drive_steps.values(), default=math.inf)
            if self.time_step is None:
                self._longest = min(self.automatic_step(), follow)
            else:
                self._longest = self.time_step
                if self.time_step > follow * (1.0 + 1e-9):
                    self.solver.warn_once('coarse steps', f'time_step {self.time_step:.3g} s is long for the drives of '
                                                          f'this run ({follow:.3g} s follows them well)')
        return self._longest

    def dt_limit(self) -> float:
        limits = [self.longest_step()]
        for name, participant in self.solver.time_participants.items():
            limits.append(float(participant.dt_limit()))
            if not limits[-1] > 0.0:
                raise ValueError(f"{self.solver.label}: the longest step of '{name}' must be > 0, got {limits[-1]!r}")
        return min(limits)

    # ---- start ----
    def _build(self) -> None:
        """Fixed matrices and the linear system, once."""
        solver = self.solver
        space, helium = solver.space, solver.helium
        self.space, self.density = space, helium.density
        self.damping = float(sum(solver.damping_rates.values()))
        known = self._included | set(solver.damping_rates) | {solver.background_name}
        unknown = [name for name in solver.linear_term_names if name not in known]
        if unknown:
            raise ValueError(f"{solver.label}: a time-dependent run does not contain what {', '.join(map(repr, unknown))} "
                             'does to the waves: disable the feature, or solve an eigenfrequency or frequency response '
                             'study with it')
        if space.held.any():
            solver.warn_once('held in time', 'a held edge in a time-dependent run acts as a large reservoir at rest: helium '
                                             'enters and leaves there. It is no mirror line, waves of finite height have no '
                                             'odd symmetry')
        self._mass_blocks = self.density * space.mass_blocks(1.0)
        self._tension_blocks = space.stiffness_blocks(helium.surface_tension)
        self.inertia, self.tension = space.mass(self.density), space.stiffness(helium.surface_tension)
        self.areas = np.asarray(self.inertia @ np.ones(space.n_dofs)) / self.density             # int N_i dA
        self._row = 1.0 / float(self.inertia.diagonal().mean())
        profile = solver.profile
        if solver.film_heat is not None and solver.film_heat.surface_temperature is not None:
            raise ValueError(f'{solver.label}: a run in time starts from a film at rest of one temperature, that of '
                             'the setting: disable steady_photons and the coupling heat_superfluid_temperature')
        self._mobile = _Mobile(helium, profile.volume.sum() / space.area)
        local = space.values_at_quadrature(profile.thickness)
        restoring = space.mass(self.density * solver.law.restoring(local)).diagonal() + self.tension.diagonal()
        flux = space.stiffness(self._mobile.values(local)[0]).diagonal()
        self._ratio = math.sqrt(float(restoring.mean()) / float(flux.mean()))                    # phi per eta
        self._floor = AMPLITUDE_FLOOR * profile.minimum
        make_heat = self._make_heat
        if self._make_wall is not None:
            self.wall = self._make_wall(self)
        if self.light is not None:
            self.light.build(self)
            if make_heat is None and solver.film_heat is not None and solver.film_heat.name is not None:
                make_heat = self._light_heat
        if make_heat is not None:
            self._heat = make_heat(solver, space)
        if self.light is not None:
            self.light.expect()
        self._layer = 1.0 / float(atomic_layers(1.0, self.density))
        place, width = _numbering(space)
        self._system = _Band(space, place, width) if width <= BAND_LIMIT else _Sparse(space, solver.linear_solver)

    def start(self, time=0.0) -> None:
        """Set the state at `time` unless it is set; again when the film at rest changed before the first step."""
        if self._system is None:
            self._build()
        solver, space = self.solver, self.space
        if self._now is not None and (self.steps or self._rest.profile is solver.profile):
            return
        self._share = None                    # rho_s(T) / rho_s(T0) (m, q) of the last step, None: 1
        self._rest = self._at_rest(solver.background_velocity(space))
        if self.wall is not None:
            self.wall.start(time, self._rest.velocity)
        eta, phi = np.zeros(space.n_dofs), np.zeros(space.n_dofs)
        for name, state in self._initial.items():
            parts = [np.asarray(part, dtype=np.float64) for part in state(solver, space)]
            for part, what in zip(parts, ('thickness change', 'velocity potential')):
                if part.shape != eta.shape or not np.isfinite(part).all():
                    raise ValueError(f"{solver.label}: '{name}' gives an initial {what} that is not finite or not one value "
                                     'per film point')
            eta, phi = eta + parts[0], phi + parts[1]
            if self.wall is not None and len(parts) > 2:
                self.wall.add(*parts[2:])
        eta[space.held], phi[space.held] = 0.0, 0.0
        if self._too_thin(eta, space.values_at_quadrature(eta)):
            raise ValueError(f'{solver.label}: the initial thickness change leaves less than {THINNEST:.0%} of the film '
                             f'somewhere (down to {float((self._rest.thickness + eta).min()):.3g} m): use a smaller one')
        self._now = self._state(eta, phi)
        if self.wall is not None:
            self.wall.carry(self._rest.velocity, self._now.mobile)
        self._rates = []                      # (middle time, d eta / dt, d phi / dt) of the last two steps
        self._factored = None                 # step length of the kept factor
        self._contraction = FIRST_CONTRACTION
        self._level = self._calm = 0
        self._peak = float(np.abs(eta).max())
        self._spreads = (self._spread(eta), self._spread(phi))                                   # largest RMS so far
        self._start_thickness = self._rest.thickness + eta
        self._start_amplitude = None if self.wall is None else self.wall.amplitude.copy()
        if self.light is not None:
            self.light.begin(self._rest)
        self.energy = self._energies()
        self.start_energy = self._energy_scale = self.energy['total']
        self.work = self.loss = 0.0           # [J] done by the drives and moving rest states, lost to damping; so far
        self.evaporated = self.evaporation_energy = self.evaporation_heat = 0.0      # [kg], [J], [J]; so far
        self._carried = 0.0                   # [J] V_T of the helium that evaporated
        self.converted = self.fountain_work = 0.0          # [J] flow energy of superfluid that turned normal; work of V_T
        self._gone = 0.0                      # [kg/m^2] evaporated so far at the quadrature points
        self._moved = float(self.areas @ np.abs(eta))
        self.time = float(time)
        self._show()

    @property
    def _gas(self):
        """evaporation.GasExchange, None without evaporation."""
        return None if self._heat is None else self._heat.gas

    def _at_rest(self, velocity) -> _Rest:
        profile, gas = self.solver.profile, self._gas
        if gas is not None:
            gas.follow(profile.chemical_potential)
        return _Rest(self.space, self._mobile, profile, velocity, self.solver.edges_at_rest(),
                     0.0 if gas is None else DRY_LAYERS * self._layer)

    def _state(self, eta, phi) -> _Now:
        space, rest = self.space, self._rest
        eta.setflags(write=False)
        phi.setflags(write=False)
        local = space.values_at_quadrature(eta)
        thickness = rest.local + local
        mobile = self._mobile.values(thickness)[0]
        return _Now(eta, phi, local, space.gradients_at_quadrature(phi), thickness,
                    mobile if self._share is None else self._share * mobile)

    def _with_share(self, share) -> tuple:
        """(the present state with another share of superfluid, the flow energy [J/m^2] that this sets free or None)."""
        now, before = self._now, self._share
        if share is None and before is None:
            return now, None
        whole = self._mobile.values(now.thickness)[0]
        mobile = whole if share is None else share * whole
        return replace(now, mobile=mobile), 0.5 * (now.mobile - mobile) * (self._flow(now) ** 2).sum(axis=-1)

    def _flow(self, now) -> np.ndarray:
        """(m, q, c) v0 + grad phi [m/s] of a _Now."""
        return now.slope if self._rest.velocity is None else now.slope + self._rest.velocity

    def _too_thin(self, eta, local) -> bool:
        rest = self._rest
        return bool((local < rest.least_local).any() or (eta < rest.least).any())

    def _spread(self, field) -> float:
        """RMS of a dof field about its mean on every film part (a constant potential moves nothing)."""
        labels = self.space.component_of_dof
        means = np.bincount(labels, field) / np.bincount(labels)
        return float(np.sqrt(np.mean((field - means[labels]) ** 2)))

    # ---- energy ----
    def _energies(self) -> dict:
        """Energy above rest [J] (a line: per metre across): kinetic, attraction, tension, total."""
        space, rest, now, velocity = self.space, self._rest, self._now, self._rest.velocity
        kinetic = 0.5 * now.mobile * (now.slope ** 2).sum(axis=-1)
        if velocity is not None:
            extra = now.mobile - rest.mobile
            kinetic = kinetic + extra * (velocity * now.slope).sum(axis=-1)
            if self._mobile.constant is None or self._share is not None:
                kinetic = kinetic + (extra - rest.mobile_slope * now.local) * rest.half_square
        energies = {'kinetic': float(space.integral(kinetic)),
                    'attraction': self.density * float(space.integral(
                        self.solver.law.energy_remainder(rest.local, now.local))),
                    'tension': 0.5 * float(now.eta @ (self.tension @ now.eta))}
        if rest.edges is not None:
            energies['tension'] += rest.edges.energy(now.eta)
        if self.wall is not None:
            energies['solid'] = self.wall.energy(now.eta, now.phi)
        energies['total'] = sum(energies.values())
        return energies

    def _follow_rest(self) -> None:
        """Take over a film at rest or background flow that changed since the last step (couplings, vortices): the film
        keeps its thickness and potential, the jump of the energy counts as work."""
        profile, velocity = self.solver.profile, self.solver.background_velocity(self.space)
        rest = self._rest
        still = velocity is rest.velocity or (velocity is not None and rest.velocity is not None
                                              and np.array_equal(velocity, rest.velocity))
        if profile is rest.profile and still:
            return
        before = self._energies()['total']
        if self.wall is not None and not still:
            self.wall.follow_flow(velocity, self._now.mobile)
        thickness, phi = rest.thickness + self._now.eta, self._now.phi
        self._rest = self._at_rest(velocity)
        self._now = self._state(thickness - profile.thickness, phi)
        self.work += self._energies()['total'] - before

    # ---- steps ----
    def step(self, solver, t, dt) -> None:
        """Advance over [t, t + dt] in equal parts no longer than dt_limit(), each halved as needed."""
        self.start(t)
        if dt is None or not (math.isfinite(dt) and dt > 0.0):
            return                                         # a flush at the end of a run
        if not self.steps:
            self.time = float(t)
            self._record()
        parts = max(1, math.ceil(dt / self.dt_limit() * (1.0 - 1e-9)))
        for part in range(parts):
            self._advance(t + part * dt / parts, dt / parts)
        self.time = float(t + dt)
        self.energy = self._energies()
        self._energy_scale = max(self._energy_scale, self.energy['total'], abs(self.work), abs(self.loss),
                                 abs(self.evaporation_energy))
        self._show()
        self._record()

    def _advance(self, time, span) -> None:
        """One part, in 2^level equal steps; the level follows failures and the error estimate."""
        whole, done = 1 << MAX_LEVEL, 0
        while done < whole:
            level = self._level
            while done % (whole >> level):                 # end on the grid of the longer step
                level += 1
            size = whole >> level
            begin, step = time + span * (done / whole), span * (size / whole)
            self._follow_rest()
            problem, error = self._try_step(begin, step)
            if problem:
                if level == MAX_LEVEL:
                    raise RuntimeError(f'{self.solver.label}: no step at t = {begin:.6g} s, down to {step:.3g} s: {problem}')
                self._level, self._calm = level + 1, 0
                self.solver.counters['steps_repeated'] += 1
                continue
            done += size
            self._calm += 1
            calm = not self.time_tolerance or (error is not None and error < CALM_ERROR * self.time_tolerance)
            if self._level and self._calm >= CALM_STEPS and calm:
                self._level, self._calm = self._level - 1, 0
            self._move_participants(begin, step)

    def _move_participants(self, time, span) -> None:
        if not self.solver.time_participants:
            return
        thickness = self.thickness
        thickness.setflags(write=False)
        state = FilmState(time + span, thickness, self._now.phi, self._now.eta)
        for participant in self.solver.time_participants.values():
            participant.advance(self.solver, state, time, span)

    def _predicted(self, time, span) -> tuple:
        """Start values (delta, p) from the last two mean rates."""
        now = self._now
        if not self._rates:
            return np.zeros_like(now.eta), now.phi.copy()
        middle, eta_rate, phi_rate = self._rates[-1]
        if len(self._rates) == 2:
            before, eta_before, phi_before = self._rates[0]
            reach = (time + 0.5 * span - middle) / (middle - before)
            eta_rate = eta_rate + reach * (eta_rate - eta_before)
            phi_rate = phi_rate + reach * (phi_rate - phi_before)
        return span * eta_rate, now.phi + 0.5 * span * phi_rate

    def _error(self, time, span, eta_miss, phi_miss):
        """Estimated error of a step relative to the largest wave so far; None without two earlier steps. The implicit
        midpoint step errs by a^3 x''' / 12, its start value by a (t - t1) (t - t2) / 2 x''' (t: middles of the steps)."""
        if len(self._rates) < 2 or not min(self._spreads) > 0.0:
            return None
        middle = time + 0.5 * span
        reach = (middle - self._rates[1][0]) * (middle - self._rates[0][0])
        return span ** 2 / (6.0 * reach) * math.hypot(self._spread(eta_miss) / self._spreads[0],
                                                      self._spread(phi_miss) / self._spreads[1])

    def _drive(self, time):
        """rho V_drive [Pa] at the quadrature points, None without a drive at that time."""
        total = None
        for potential in self._drives.values():
            part = potential(self.solver, self.space, time)
            if part is not None:
                total = part if total is None else total + part
        return None if total is None else self.density * total

    def _with_light(self, drive, start, delta):
        """rho V [Pa] of the drives and of the light for a change delta of the thickness."""
        if self.light is None:
            return drive
        by_wall = () if self.wall is None else self.wall.light_shift()
        push = self.density * self.light.photons_for(start.eta, delta, *by_wall) * self.light.potential
        return push if drive is None else drive + push

    def _try_step(self, time, span) -> tuple:
        """Solve one step and take it: ('', error estimate or None), or (what went wrong, None) with nothing changed."""
        start, drive, heat = self._now, self._drive(time + 0.5 * span), self._heat
        share = converted = None
        wall = self.wall
        if wall is not None:
            wall.begin(time, span)
        if heat is not None:
            share = heat.prepare(time, span)
            start, converted = self._with_share(share)
            if wall is not None and converted is not None:
                converted = converted - wall.slow_down(self._now.mobile - start.mobile, self._flow(start))
            heat.begin(start.thickness, converted)
        if self.light is not None:
            self.light.prepare(time, span, self._rest)
        delta, mean = self._predicted(time, span)
        guess = (delta.copy(), mean.copy()) if self.time_tolerance else None
        limit = NEWTON_TOLERANCE * max(self._peak, self._floor)
        counters, system = self.solver.counters, self._system
        same = self._factored is not None and abs(span - self._factored) <= 1e-9 * span
        fresh, rate, last = False, self._contraction if same else FIRST_CONTRACTION, math.inf
        for count in range(MAX_ITERATIONS):
            try:
                point = self._evaluate(start, delta, mean, span, drive, share)
            except RuntimeError as error:                  # the temperature of the film
                self._factored = None
                return str(error), None
            if point is None:
                self._factored = None                      # an outdated matrix can cause this too
                return self._rupture_text(start.eta + delta), None
            if not same:
                self._factored = None
                try:
                    system.factorize(self._blocks(point, span))
                except RuntimeError as error:
                    return str(error), None
                counters['step_factorizations'] += 1
                if wall is not None:
                    wall.factorize(system, self._row, self._ratio)
                self._factored, same, fresh = span, True, True
            change = system.solve(self._row * np.stack([point.first, point.second / self._ratio], axis=1))
            counters['step_iterations'] += 1
            size = float(np.abs(change).max())
            if wall is not None:
                change, own = wall.correct(change, max(self._peak, self._floor))
                size = max(float(np.abs(change).max()), own)
            if not math.isfinite(size):
                self._factored = None
                return 'the correction is not finite', None
            delta -= change[:, 0]
            mean -= self._ratio * change[:, 1]
            if count:
                rate = size / last if last > 0.0 else 0.0
            roundoff = 64.0 * np.finfo(np.float64).eps * float(np.abs(mean).max()) / self._ratio
            if wall is not None:                           # it may move the film far in one step
                roundoff = max(roundoff, 64.0 * np.finfo(np.float64).eps * float(np.abs(delta).max()))
            if size <= roundoff or (rate < LOST_CONTRACTION and size * rate / (1.0 - rate) <= limit):
                if count and size > roundoff:
                    self._contraction = max(rate, 0.02)
                return self._accept(start, time, span, delta, mean, drive, guess, (share, converted))
            if count and rate > system.slow:               # take a matrix of the present iterate
                if rate >= LOST_CONTRACTION and fresh:
                    self._factored = None
                    return ('the Newton iteration diverges (waves too steep for the step or the mesh: shorten time_step, '
                            'refine the mesh, or lower the amplitude)'), None
                same = False
            last = size
        self._factored = None
        return f'the Newton iteration did not converge in {MAX_ITERATIONS} rounds', None

    def _potential_change(self, start, mean, span, drive) -> np.ndarray:
        """mu' [m^2/s^2] of the header at the quadrature points."""
        slip = mean if self.wall is None else self.wall.slip(mean)
        change = self.space.values_at_quadrature((2.0 / span) * (start.phi - mean) - self.damping * slip)
        return change if drive is None else change - (drive / self.density - self._heat.fountain)

    def _evaluate(self, start, delta, mean, span, drive, share=None):
        """_Point of an iterate; None where the film would be ruptured."""
        space, rest, velocity = self.space, self._rest, self._rest.velocity
        local = start.local + space.values_at_quadrature(delta)
        if self._too_thin(start.eta + delta, local):
            return None
        thickness, drive = rest.local + local, self._with_light(drive, start, delta)
        self._pushing = drive
        slope = space.gradients_at_quadrature(mean)
        end_slope = 2.0 * slope - start.slope
        mobile, mobile_slope = self._mobile.values(thickness)
        if share is None:
            quotient, quotient_slope = self._mobile.quotient(start.thickness, thickness, start.mobile, mobile)
        else:
            quotient, quotient_slope = (share * value for value in self._mobile.quotient(
                start.thickness, thickness, self._mobile.values(start.thickness)[0], mobile))
            mobile, mobile_slope = share * mobile, share * mobile_slope
        middle = 0.5 * (start.mobile + mobile)
        flux = middle[..., None] * slope
        speed = 0.25 * ((start.slope ** 2).sum(axis=-1) + (end_slope ** 2).sum(axis=-1))         # Kbar
        flow, end_flow = slope, end_slope
        if velocity is not None:
            flux = flux + (middle - rest.mobile)[..., None] * velocity
            speed = speed + (velocity * slope).sum(axis=-1)
            flow, end_flow = slope + velocity, end_slope + velocity
        wall, against = self.wall, (flow, end_flow)                         # the flow against the moving wall
        if wall is not None:
            moving = wall.along()
            flux = flux - middle[..., None] * moving
            speed = speed - (flow * moving).sum(axis=-1)
            against = flow - moving, end_flow - moving
        force, force_slope = self.solver.law.mean_potential_change(rest.local, start.local, local)
        pressure = quotient * speed + self.density * force
        stiffness = self.density * force_slope
        if self._mobile.constant is None or share is not None:
            stiffness = stiffness + quotient_slope * speed
            if velocity is not None:
                pressure = pressure + (quotient - rest.mobile_slope) * rest.half_square
                stiffness = stiffness + quotient_slope * rest.half_square
        if drive is not None:
            pressure = pressure + drive
        first, mass_terms, reaction = self.inertia @ delta - span * space.gradient_load(flux), (None,) * 4, None
        if self._heat is not None:
            reaction = self._react(thickness, self._potential_change(start, mean, span, drive))
            if reaction.push is not None:
                pressure = pressure + self.density * reaction.push
            if reaction.flux is not None:
                first += span * space.load(reaction.flux)
            by_mean = -(2.0 + span * self.damping)                                               # a d mu' / dp
            mass_terms = tuple(None if value is None else factor * value for value, factor in (
                (reaction.flux_by_height, span), (reaction.flux_by_potential, by_mean),
                (reaction.push_by_height, span * self.density), (reaction.push_by_potential, by_mean * self.density)))
        second = (self.inertia @ (2.0 * (mean - start.phi) + span * self.damping * mean)
                  + span * (space.load(pressure) + self.tension @ (start.eta + 0.5 * delta)))
        edges = None
        if rest.edges is not None:
            pushed, edges = rest.edges.step_force(start.eta, start.eta + delta)
            second += span * pushed
        if wall is not None:
            wall.balance(start, delta, mean, middle, mobile, mobile_slope, quotient, flow, end_flow)
            if reaction is not None:
                wall.feel(reaction, self._heat.fountain)
            carried, pressed = wall.press(mean)
            first += carried
            second += pressed
        first[space.held], second[space.held] = 0.0, 0.0
        return _Point(first, second, middle, 0.5 * mobile_slope, *against, quotient, stiffness, edges, mass_terms)

    def _react(self, thickness, change):
        """heating.Reaction of this iterate: thickness (m, q) at the end, mu'."""
        if self.wall is not None and self._heat.solved:
            self._heat.stretched = self.wall.gathered()
        return self._heat.react(thickness, change)

    def _blocks(self, point, span) -> np.ndarray:
        """(m, 2n, 2n) scaled element blocks of the Newton matrix, local unknowns 2 i + (0: delta, 1: p / ratio)."""
        space = self.space
        count = space.element_dofs.shape[1]

        def square(blocks):
            return blocks.reshape(-1, count, count)
        carried = square(space.advection_blocks(np.asarray(point.half_mobile_slope)[..., None] * point.flow))
        turned = square(space.advection_blocks(np.asarray(point.quotient)[..., None] * point.end_flow))
        mass = square(self._mass_blocks)
        blocks = np.empty((space.n_elements, 2 * count, 2 * count))
        blocks[:, 0::2, 0::2] = self._row * (mass - span * carried.transpose(0, 2, 1))
        blocks[:, 0::2, 1::2] = (-self._row * self._ratio * span) * square(space.stiffness_blocks(point.middle))
        blocks[:, 1::2, 0::2] = (self._row / self._ratio * span) * (square(space.mass_blocks(point.stiffness))
                                                                    + 0.5 * square(self._tension_blocks))
        if point.edges is not None:
            blocks[:, 1::2, 0::2] += (self._row / self._ratio * span) * square(point.edges)
        blocks[:, 1::2, 1::2] = self._row * ((2.0 + span * self.damping) * mass + span * turned)
        for term, row, column, scale in zip(point.mass_terms, (0, 0, 1, 1), (0, 1, 0, 1),
                                            (1.0, self._ratio, 1.0 / self._ratio, 1.0)):
            if term is not None:
                blocks[:, row::2, column::2] += (self._row * scale) * square(space.mass_blocks(term))
        return blocks

    def _accept(self, start, time, span, delta, mean, drive, guess, turned) -> tuple:
        """Take a step from `start` = _with_share(..); turned: (its share, the energy set free)."""
        error = None
        eta, phi_change = start.eta + delta, 2.0 * (mean - start.phi)
        if self._too_thin(eta, start.local + self.space.values_at_quadrature(delta)):
            return self._rupture_text(eta), None
        if guess is not None:
            error = self._error(time, span, delta - guess[0], 2.0 * (mean - guess[1]))
            if error is not None and error > self.time_tolerance:
                return (f'the error of a step stays above time_tolerance ({error:.2g} against {self.time_tolerance:.2g}): '
                        'raise time_tolerance, or refine the mesh if the wave front is steep'), None
        gathered, slip = self.inertia @ delta, mean
        if self.wall is not None:
            if self.wall.held:                             # their push is what is left over
                self._evaluate(start, delta, mean, span, drive, turned[0])
            gathered, slip = self.wall.against(gathered, mean)
        # over a moving solid that of the last round, which the step has solved: a new one closes the energy only to the
        # last correction
        drive = self._with_light(drive, start, delta) if self.wall is None else self._pushing
        if self.wall is not None:
            work, loss = self.wall.take()
            self.work, self.loss = self.work + work, self.loss + loss
        if self.light is not None:
            self.light.book(span)
        self._share, converted = turned
        self._now = self._state(eta, start.phi + phi_change)
        self._rates = self._rates[-1:] + [(time + 0.5 * span, delta / span, phi_change / span)]
        if self.damping:
            self.loss += self.damping * float(slip @ gathered)
        if drive is not None:
            self.work -= float(self.space.integral(drive * (self._now.local - start.local)))
        if converted is not None:
            self.converted += float(self.space.integral(converted))
        if self._heat is not None:
            self._book_heat(start, mean, span, drive, slip)
        self._peak = max(self._peak, float(np.abs(eta).max()))
        self._moved = max(self._moved, float(self.areas @ np.abs(eta)))
        if self.time_tolerance:
            self._spreads = (max(self._spreads[0], self._spread(eta)), max(self._spreads[1], self._spread(self._now.phi)))
        self.steps += 1
        self.solver.counters['film_steps'] += 1
        return '', error

    def _book_heat(self, start, mean, span, drive, slip) -> None:
        """The ledgers of a taken step (header); slip: p against the wall."""
        space, heat, now = self.space, self._heat, self._now
        change = self._potential_change(start, mean, span, drive)
        reaction, risen = self._react(now.thickness, change), now.local - start.local
        self.evaporation_heat += heat.book(reaction, now.thickness, change, span * space.weights)
        flux, fountain = reaction.flux, heat.fountain if reaction.push is None else reaction.push
        gathered = self.density * risen if flux is None else self.density * risen + span * flux
        work = -float(space.integral(fountain * gathered))
        if self.wall is not None and np.ndim(fountain):    # what the stretching wall takes up comes too
            stretched = -float(space.integral(fountain * self.wall.gathered()))
            work += stretched
            if reaction.push is None:
                self.work += stretched
        self.fountain_work += work
        if reaction.push is not None:                      # else among the drives
            self.work += work
        if flux is None:
            return
        self._gone = self._gone + span * flux
        self.evaporated += span * float(space.integral(flux))
        self.evaporation_energy += span * float(space.integral(flux * (change - fountain)))
        self._carried += span * float(space.integral(flux * fountain))
        if drive is not None:
            self.work -= span / self.density * float(space.integral(drive * flux))
        if self.damping:
            self.loss += span * self.damping * float(space.integral(flux * space.values_at_quadrature(slip)))
        height, thin = self.thickness, MIN_ATOMIC_LAYERS * self._layer
        if height.min() < thin <= self._rest.profile.minimum:
            self.solver.warn_once('drying film', f'{heat.names}: evaporation thins the film to less than '
                                                 f'{MIN_ATOMIC_LAYERS:g} atomic layers ({thin:.2g} m), first near '
                                                 f'({self._where(height)}) m. So thin a film is hardly superfluid, but the run '
                                                 'still lets helium flow in there as in a thick one. Less heat or a '
                                                 'shorter signal leaves more')

    def _where(self, values) -> str:
        """Coordinates of the film point with the smallest of (n_dofs,) values."""
        return ', '.join(f'{value:.4g}' for value in self.space.dof_points[int(np.argmin(values))])

    def _rupture_text(self, eta) -> str:
        part = eta / self._rest.thickness
        where = self._where(part)
        if self._gas is not None and self.steps:
            element = int(np.argmax((self.space.element_dofs == int(np.argmin(part))).any(axis=1)))
            gone = float((self._gone / (self.density * self._rest.local))[element].max())
            if gone > 0.5:
                left = float((self._rest.thickness + self._rest.least)[int(np.argmin(part))])
                return (f'the film dries out: less than {left:.2g} m ({DRY_LAYERS:g} atomic layers, or {THINNEST:.0%} of the '
                        f'film at rest where that is more) is left near ({where}) m, where '
                        f'{gone:.2g} x the helium it had has evaporated, faster than the superflow brings more. Use '
                        'less heat, a shorter signal, a smaller warm spot or a colder film')
        return (f'the film ruptures: less than {THINNEST:.0%} of its thickness is left near ({where}) m. Lower the '
                'amplitude of the drive or of the initial state, refine the mesh where the film gets thin (steep fronts '
                'undershoot), or shorten time_step')

    # ---- what the solver shows, records and checks ----
    @property
    def thickness_change(self) -> np.ndarray:
        """(n_dofs,) eta = h - film at rest [m] now."""
        return self._now.eta

    @property
    def velocity_potential(self) -> np.ndarray:
        """(n_dofs,) phi [m^2/s] now."""
        return self._now.phi

    @property
    def thickness(self) -> np.ndarray:
        """(n_dofs,) h [m] now."""
        return self._rest.thickness + self._now.eta

    def mobile_change(self) -> np.ndarray:
        """(n_dofs,) ln of the mobile mass now / that of the film at rest."""
        change = np.log(self._mobile.values(self.thickness)[0] / self._mobile.values(self._rest.thickness)[0])
        return change if self._share is None else change + np.log(self.space.nodal_average(self._share))

    def warmth(self, time) -> tuple | None:
        """(temperature at rest [K], (n_dofs,) change of the film temperature [K] now), None without heat."""
        if self._heat is None:
            return None
        return self._heat.start, self.space.nodal_average(self._heat.change(self.solver, self.space, time))

    def add_heat(self, energies) -> None:
        """Heat (m,) [J] that vortices left in the film elements in the last step: it warms the film in the next one.
        Without a solved temperature there is none to warm."""
        if self._heat is not None and self._heat.solved and energies.any():
            self._heat.waiting = self._heat.waiting + (energies / self.space.element_areas)[:, None]

    @property
    def background_velocity(self):
        """(m, q, c) v0 [m/s] of the last step (None: no such flow), also of a restored snapshot."""
        return self._rest.velocity

    @property
    def heat_ledger(self) -> tuple:
        """[J] since the start: absorbed, passed on to the solid, stored in the film; 0 for a typed temperature."""
        return (0.0, 0.0, 0.0) if self._heat is None else (self._heat.absorbed, self._heat.to_solid, self._heat.stored)

    @property
    def volume_change(self) -> float:
        """[m^3] since the start (0 up to roundoff without a held edge and evaporation)."""
        change = float(self.areas @ (self.thickness - self._start_thickness))
        return change if self.wall is None else change + self.wall.stretched_volume(self._start_amplitude)

    def _show(self) -> None:
        if self._heat is not None:
            warmth = self._heat.change(self.solver, self.space, self.time)
            self.temperature_change, self.largest_warming = self.space.nodal_average(warmth), float(warmth.max())
        self.solver.show_later(ShownWave(self._now.eta, -1j * self._now.phi, f't = {self.time:.6g} s',
                                         temperature=self.temperature_change))
        if self.wall is not None:
            self.wall.publish(self.time)

    def _record(self) -> None:
        if self.wall is not None:
            self.wall.history.sample(self, self.time)
        for record in self.records:
            record.sample(self, self.time)

    def scalars(self, solver) -> dict:
        """The names of definition_nonlinear.SCALARS, empty before the start."""
        if self._now is None:
            return {}
        return {'wave_energy': self.energy['total'], 'wave_kinetic_energy': self.energy['kinetic'],
                'largest_rise': float(self._now.eta.max()), 'largest_dip': float(self._now.eta.min()),
                'drive_work': self.work, 'damping_loss': self.loss, 'evaporated_mass': self.evaporated,
                'evaporation_energy': self.evaporation_energy, 'evaporation_heat': self.evaporation_heat,
                'converted_energy': self.converted, 'largest_warming': self.largest_warming,
                **dict(zip(('absorbed_heat', 'heat_to_solid', 'stored_heat'), self.heat_ledger)),
                **dict(zip(('solid_energy', 'solid_displacement'), (0.0, 0.0) if self.wall is None else
                           (self.wall.own_energy(), self.wall.largest_displacement())))}

    def conservation_records(self) -> list:
        """solver_hooks.ConservationSolver: energy above rest and film volume since the start."""
        if not self.steps:
            return [{'check': 'film_energy_balance', 'skipped': 'no time step was taken'}]
        change, scale, gas = self.energy['total'] - self.start_energy, self._energy_scale, self._gas is not None
        missing = change - self.work + self.loss + self.evaporation_energy + self.converted
        records = [{'check': 'film_energy_balance', 'residual': abs(missing) / scale if scale > 0.0 else 0.0,
                    'terms': {'change': change, 'work': self.work, 'loss': self.loss,
                              **({'evaporation': self.evaporation_energy} if gas else {}),
                              **({'converted': self.converted} if self.converted else {})}}]
        if self._heat is not None and self._peak < self._floor:                # even heat: the flow is roundoff
            records = [{'check': 'film_energy_balance',
                        'skipped': f'the thickness changed by less than {AMPLITUDE_FLOOR:g} of it, too little for the steps'}]
        absorbed, to_solid, stored = self.heat_ledger
        if self._heat is not None and self._heat.turned_over > 0.0:
            terms = {'absorbed': absorbed, 'converted': self.converted, 'to_solid': -to_solid, 'stored': -stored,
                     'evaporation': -self.evaporation_heat, 'work_on_flow': -self.fountain_work,
                     'carried_off': -self._carried}
            if self._heat.from_vortices:
                terms['vortex_friction'] = self._heat.from_vortices
            records.append({'check': 'film_heat_balance', 'terms': terms,
                            'residual': abs(sum(terms.values())) / self._heat.turned_over})
            records += self._heat.conservation_records()
        if self.space.held.any():
            return records + [{'check': 'film_volume_balance', 'skipped': 'helium passes the held edge'}]
        moved, gone = max(self._moved, self._floor * self.space.area), self.evaporated / self.density
        return records + [{'check': 'film_volume_balance', 'residual': abs(self.volume_change + gone) / moved,
                           'terms': {'change': self.volume_change, 'moved': self._moved,
                                     **({'evaporated': gone} if gas else {})}}]

    # ---- snapshot solutions ----
    _LEDGER = ('time', 'steps', 'work', 'loss', 'energy', 'start_energy', '_energy_scale', '_moved', '_peak', '_spreads',
               '_start_thickness', '_start_amplitude', '_level', '_calm', 'evaporated', 'evaporation_energy',
               'evaporation_heat', '_gone',
               'converted', 'fountain_work', '_carried', '_share',
               'temperature_change', 'largest_warming')

    def solution_state(self):
        """What restore_solution needs to go on from here (None before the start)."""
        if self._now is None:
            return None
        return {'rest': self._rest, 'now': (self._now.eta, self._now.phi), 'rates': list(self._rates),
                'ledger': {name: getattr(self, name) for name in self._LEDGER},
                'heat': None if self._heat is None else self._heat.state(),
                'light': None if self.light is None else self.light.state(),
                'wall': None if self.wall is None else self.wall.state()}

    def restore_solution(self, state) -> None:
        if state is None:
            self._now, self.steps = None, 0
            return
        self._rest, self._rates = state['rest'], list(state['rates'])
        for name, value in state['ledger'].items():
            setattr(self, name, value)
        self._now = self._state(*state['now'])
        if self._heat is not None:
            self._heat.restore(state['heat'])
        if self.wall is not None:
            self.wall.restore(state['wall'])
        if self.light is not None:
            self.light.restore(state['light'])


# ---- records ----
class PointHistory:
    """Thickness and its change at one film point after every step; row: f(solver) -> (dofs, weights)."""

    def __init__(self, row):
        self.row = row
        self.times, self.changes, self.heights, self.warmth = [], [], [], []

    def sample(self, stepper, time) -> None:
        dofs, weights = self.row(stepper.solver)
        self.times.append(time)
        self.changes.append(float(stepper.thickness_change[dofs] @ weights))
        self.heights.append(float(stepper.thickness[dofs] @ weights))
        warmth = stepper.temperature_change
        if warmth is not None:
            self.warmth.append(float(warmth[dofs] @ weights))

    def result(self) -> dict:
        return {'kind': 'timeseries', 't': np.array(self.times), 'values': np.array(self.changes),
                'component': 'thickness_change', 'unit': 'm', 'thickness': np.array(self.heights),
                **({'temperature_change': np.array(self.warmth)} if self.warmth else {})}


class EnergyHistory:
    """Energies above rest, work, loss, volume change and what evaporated after every step."""
    names = ('total', 'kinetic', 'attraction', 'tension', 'work', 'loss', 'volume_change', 'evaporated_mass',
             'evaporation_energy', 'evaporation_heat', 'converted_energy', 'largest_warming', 'absorbed_heat',
             'heat_to_solid', 'stored_heat')

    def __init__(self, unit='J'):
        self.unit = unit
        self.times, self.rows = [], []

    def sample(self, stepper, time) -> None:
        energy = stepper.energy
        self.times.append(time)
        self.rows.append((energy['total'], energy['kinetic'], energy['attraction'], energy['tension'], stepper.work,
                          stepper.loss, stepper.volume_change, stepper.evaporated, stepper.evaporation_energy,
                          stepper.evaporation_heat, stepper.converted, stepper.largest_warming, *stepper.heat_ledger))

    def result(self) -> dict:
        columns = np.array(self.rows, dtype=np.float64).reshape(-1, len(self.names)).T
        return {'kind': 'timeseries', 't': np.array(self.times), 'values': columns[0], 'component': 'energy',
                'unit': self.unit, **dict(zip(self.names[1:], columns[1:]))}


class ProfileHistory:
    """Thickness change along one film part of a curve at the start and `count` further times spread evenly over a run of
    `duration` [s]: the step nearest to each of them."""

    def __init__(self, part, count, duration):
        self.part = int(part)
        self.wanted = np.linspace(0.0, float(duration), int(count) + 1)
        self._first = self._last = self._dofs = self.arc_length = None
        self.times, self.profiles = [], []

    def sample(self, stepper, time) -> None:
        if self._dofs is None:
            self._first = self._last = time
            chain = stepper.solver.film_chain(self.part)
            self._dofs, self.arc_length = chain.dofs, chain.arc_length
        half, self._last = 0.5 * (time - self._last), time
        if len(self.times) < len(self.wanted) and time - self._first + half >= self.wanted[len(self.times)]:
            self.times.append(time)
            self.profiles.append(stepper.thickness_change[self._dofs])

    def result(self) -> dict:
        series = {f't = {time:.6g} s': profile for time, profile in zip(self.times, self.profiles)}
        return {'kind': 'xy', 'x': self.arc_length, 'x_label': 'Distance along the film', 'x_unit': 'm',
                'y_label': 'thickness change', 'series': series, 'series_units': dict.fromkeys(series, 'm'),
                'times': np.array(self.times), 'part': self.part}


def install(solver, **settings) -> FilmTimeStepper:
    """A FilmTimeStepper set on the solver."""
    stepper = FilmTimeStepper(solver, **settings)
    solver.set_time_stepper(stepper)
    return stepper
