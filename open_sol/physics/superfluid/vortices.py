"""FilmVortices: the vortices and persistent currents of one superfluid film solver. It gives the film its background flow
(waves and thickness at rest), moves the vortices and holds them on pins, and compares waves with and against the flow
(splitting of the +-m pairs, first-order theory and full solve; for rho_s / rho = 1 the first order equals eq. (11) of
S. Forstner et al., New J. Phys. 21, 053029 (2019)). Host numpy, scipy inside functions."""
# Coupling to the film. With v0 the flow of the vortices at rest (vortex_flow.py), w = d(rho_s h)/dh and v_s = v0 + grad
# phi, the film equations about d(x) gain
#   rho eta_t += -div(w eta v0),   rho phi_t += -w v0 . grad phi - (1/2) w' v0^2 eta          (LinearFilm.add_background_flow)
#   U'(d) + V + (w / rho) v0^2 / 2 - (sigma / rho) lap d = mu_0                               (a static potential)
# (energy density rho_s h |v_s|^2 / 2, so its derivative by h at fixed v_s is w |v_s|^2 / 2; w' = 0 for a superfluid
# fraction that does not depend on the thickness). The dent of the static film is v0^2 / (2 c3^2) of the thickness: 0.05 %
# 0.2 um away from a single vortex in a 10 nm film, second order in the flow, the same for both senses of a wave. Its volume
# grows with the logarithm of the core: `_missing_square` adds what the points miss of the pressure down to a0
# (vortex_dent.py). The flow
# itself is found on the film without that dent (its effect on v0 is of third order). On a film that heat warms rho_s is
# that at the temperature of each place (vortex_light.local_helium), for the waves that of their one temperature. For
# them v0 then has a small divergence, which costs no energy (the two terms of w v0 above are each other's adjoint for
# any v0), and the splitting is off by less than the largest relative difference of the two rho_s.
# The vortices do not follow the motion of the wave (they stay put or move by vortex_motion), and the sound that a moving
# vortex sends out is left out: both are of the order (v0 / c3)^2 too. In a time-dependent run the film at rest, and with
# it the dent, stays that of the first arrangement; only v0 itself follows the vortices.
#
# Cores. |v0| = kappa |n| / (2 pi r) exceeds the sound speed c3 near a vortex, where small waves on a still film make no
# sense (and the wave energy is no longer positive). Inside r_c = max(a0, CORE_ELEMENTS x element size, kappa |n| / (2
# pi CORE_SPEED c3)) the liquid turns as a solid body in the wave equation, c3 that of the element of the vortex: far away
# it may vanish. Not so for the film at rest, which surface tension holds together: light sees the whole volume of the
# dent, half of which or more comes from inside r_c. A wave longer than r_c hardly sees this. A vortex in the middle
# of a disk with an open edge loses of the splitting of J_m(k r) the share int_0^(r_c) J_m^2 (1 / r - r / r_c^2) dr /
# int_0^R J_m^2 dr / r, for m = 1 about (k r_c)^2 / 16 / that integral: slowest wave (k R = 1.84) 3.0 % at r_c = 0.2 R
# (a warning), 11.5 % at 0.4 R (coated disks 2 to 3 % and 11 to 13 %), but the next ones 15 and 31 % at 0.2 R; the
# slowest of m = 2 0.1 % and 2 %. Refused from R on.
#
# How fast. Where v0 exceeds c3 the film is not stable, if long waves exist there. On a sharply bent
# wall the surface pulls against it (laws.py: f <= 0, c3 = 0), over a few nm that surface tension bridges. With tension
# the energy of the waves, least over phi, is int (rho f - w^2 v0^2 / (rho_s d)) eta^2 + sigma |grad eta|^2 dA >= 0: the
# flow may grow by the factor 1 / M, M^2 = the largest eigenvalue of mass(w^2 v0^2 / (rho_s d)) against A
# (static_profile). M <= max |v0| / c3, equal for sigma = 0 and w = rho_s. On bent walls M replaces the |v0| / c3 above
# FAST_FLOW.
#
# Splitting. Modes x = (phi^, eta) of the film at rest, K0 x = omega B x, energy-orthogonal; the flow adds K1 = [[0, -j N^H],
# [j N, 0]], N = advection(w v0). In the basis scaled to x^H K0 x = 1 the frequencies of the film with flow are, to first
# order in v0 and between all modes in hand, the eigenvalues of
#   H_ab = omega_a delta_ab + sqrt(omega_a omega_b) x_a^H K1 x_b,   x_a^H K1 x_b = j (P - P^H)_ab,  P_ab = eta_a^H N phi_b.
# On a pair of real modes of equal frequency (cos m phi, sin m phi) H is omega + W sigma_y: two waves running around in
# opposite senses, omega +- |W|. H is linear in v0, so the contributions of single vortices add up (with sign). For a round
# film of uniform thickness phi^ = omega rho eta / (rho_s d k^2) gives, for a wave eta(r) exp(-j m phi),
#   delta omega = m (rho_s / rho) < v_phi / r >,   < f > = int f |eta|^2 dA / int |eta|^2 dA,
# v_phi averaged around the axis = kappa x (enclosed quanta) / (2 pi r): a vortex of n quanta at radius r_v of a disk splits
# the pair J_m(k r) by
#   omega_+ - omega_- = (m kappa n / pi) (rho_s / rho) int_(r_v)^R J_m^2(k r) dr / r / int_0^R J_m^2(k r) r dr     (disk_splitting)
# (derived here; for rho_s / rho = 1 the same as eq. (11) of S. Forstner et al., New J. Phys. 21, 053029 (2019), checked: it
# depends on the profile of the mode and on r_v, vanishes for a vortex at the edge, falls as 1 / area, and adds up over the
# vortices).
#
# Splitting on an outline. All modes have one order m, the waves of order -m see the opposite flow: frequencies of
# diag(omega) + W and diag(omega) - W, W_ab = H_ab - omega_a delta_ab. A wave far from the others is split by 2 W_aa:
# the second order |W_ab|^2 / (omega_a - omega_b) is the same in both senses. Waves closer than |W_ab| / MIXING (top
# and underside of a disk, whose modes at rest are any mixture of the two) are found together, as eigenvectors u and v
# of the two; u belongs to the v it looks like, not to the one of the same place in frequency: a wave on the underside
# alone, where the flow is, lies above the one on top in one sense and below it in the other. Each source: u^H P u +
# v^H P v.
#
# On a vibrating wall the modes are the joint ones, x = ((phi^, v^), (eta, a)), K0 and the scaling those of
# film and solid, and the flow changes K and the capacity B (wall_flow.py): x_a^H (K1 - omega B1) x_b with P = eta^H N
# phi^ + a^H G phi^ and x_a^H B1 x_b = j (T - T^H), T_ab = eta_a^H E a_b - a_a^H W a_b / 2.
#
# Helium in inner corners (corners.py; outlines): eta grows by a, N by N_c for the flow along the ring, K0 by K_aa.
#
# Pairs (planar films). Resonances of high order crowd: near order 24 of a disk the pairs lie 0.2 to 0.7 % apart, a
# strong flow splits them by more. Frequencies alone do not tell them apart, a rigid turn does: its H_ab (1 rad/s) is
# +-j m rho_s / rho within a pair of a round film and 0 between pairs, whatever the mesh (1 % at three P2 elements per
# wavelength). Two modes within PAIR_TOLERANCE are a pair where each has PAIR_SHARE of its couplings with the other. On
# a film that is not round the turn couples many modes, there the coupling over the distance in frequency decides.
# Modes closer than SAME_FREQUENCY may come out of the solver as any mixture; what neither rule pairs is untangled by
# the eigenvectors u of that weighted turn, +-mu for u and conj(u): Re u and Im u span a pair. The flow itself, as a
# tiny addition, separates equal pairs (films of the same shape). First order: between ALL modes in hand, so pairs that
# crowd are treated together; the 2 x 2 answer of one pair misses about |H_ab|^2 / (distance to the other pair), and
# where the flow makes waves of two pairs into one (no two states hold MATCH_WEIGHT in the pair) the 2 x 2 answer is
# given with a warning. EXTRA_MODES at rest are there for that and for the partner of the last mode; those that their search
# met behind them come along where the flow couples them to a wave asked for (_worth_keeping). A total that is still
# SOLVED_SPLITTING off the solved one brings a warning. Two waves held farther apart than PAIR_TOLERANCE (a film that is
# not round, dents of strong vortices) stand and get no row, unless 2 |H_ab| of the flow exceeds their distance. With flow the partner
# may lie behind other waves: it is looked for among those that the search met behind the requested ones
# (solver.partner_modes, no extra cost; four mostly, near 0 Hz two). A wave found there is solved to the end (_settled)
# only if it is needed, has no number and is in no table. A pair of extra modes alone has a row only where the study holds
# one of its waves.
# Single sources: H of the pair alone, 2 x 2, because it is linear in v0: their parts add up to the splitting of the pair
# without all other waves, `total` holds those too, in second order |H_ab|^2 / distance, which can even turn the pair
# around (its sign is that of the mixed states, never of the flow in the pair). No other parts would do: taken
# at the full flow, <+|H_s|+> - <-|H_s|-> of the mixed waves leaves out how much of diag(omega) they took over. Where the
# two differ by more than MIXED_SPLITTING a warning names pair and neighbour (_mixing_text).
#
# Pins (vortex_pinning.py) hold vortices in place; for the waves a held vortex is one like any other. A site may be given by
# its critical velocity or by a change of the thickness: both become a depth [J] with the film at rest at the site. What a
# wave loses by shaking a held vortex is reported, not taken from it.
import math
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from ...core.constants import K_B
from ...model.definition_quantum import noticed_heating
from ...solvers.arpack_shift_invert import arpack_start
from .crests import mode_crests
from .laws import CIRCULATION_QUANTUM, NoFiniteFilm, third_sound_speed
from .modes import EXTRA_PAIRS, MULTIPLET_TOLERANCE, solve_film_modes
from .space import on_wall
from .static_profile import solve_static_profile
from .vortex_dent import DRAWN, core_growth, missing_on_faces
from .vortex_drift import FilmNow, FlowDivergence, PlaceFit
from .vortex_flow import FilmEdges, FilmFlow, RingFlow, turned
from .vortex_light import film_mass, film_temperature, is_warmed, local_helium
from .vortex_light_path import sources_along
from .vortex_motion import VortexArray, VortexHistory
from .vortex_orbits import OrbitLog
from .vortex_pinning import FREE, PIN_FORCE, Pinning, PinSites, SurfacePinning, step_depth, wall_barrier
from .vortex_signal import (LEAST_SPLITTING, MATCH_WEIGHT, MIXED_SPLITTING, REAL_JOINT_MODE, REAL_MODE,
                            SOLVED_SPLITTING, SplittingResponse, level_shift, lone_waves, most_real, pair_sizes,
                            strongest_neighbour)
from .vortex_start import film_mismatch, film_note, held_states, left_text, place_start
from .wall_flow import WallWaves, wall_flow

CORE_RADIUS = 1e-10            # [m] "approximately 1 A": G. W. Rayfield, F. Reif, Phys. Rev. 136 (1964) A1194 (vortex rings
                               # in superfluid helium-4)
CORE_ELEMENTS = 0.2            # solid-body radius x the size of the element that holds the vortex
CORE_SPEED = 0.5               # x c3: fastest flow a single vortex gives the waves
WIDE_CORE = 0.2                # r_c / radius of the film above which a warning follows (1: refused)
FAST_FLOW = 0.5                # |v0| / c3 above which a warning follows (1: refused)
MIN_EDGE_CORES = 10.0          # a vortex starts at least this x the core radius away from an edge or another vortex
PAIR_TOLERANCE = 0.02          # relative distance up to which two modes at rest can be one +-m pair
PAIR_SHARE = 0.9               # share of the (squared) coupling of a mode that its partner has alone (header "Pairs")
SAME_FREQUENCY = 1e-4          # relative distance below which the mesh decides how modes at rest are mixed
MIXED_FREQUENCY = 1e-3         # relative coupling that untangled pairs may keep to the other modes
PARTNER_TURN = 0.7             # the same for two waves far apart; waves of different order on an uneven film: up to 0.6
LEAST_TURN = 0.1               # x rho_s / rho: a rigid turn couples a pair of order m by m, waves of order 0 by 0
MOST_NAMED = 4                 # pairs that a note names
EXTRA_MODES = 2                # modes at rest beyond the wanted ones (the partner of the last)
WORTH_SHIFT = 2e-3             # x the largest |H_ab| of a wave asked for: least shift by the modes behind those that keeps them
MIXING = 0.03                  # outlines: |H_ab| / distance in frequency above which two waves are treated together
HELD_SHARE = 0.97              # share of a solved wave that the modes at rest in hand hold: below, a note. Planar and 3D
                               # films: share of a pair in the solved waves above which more of them bring nothing
NAMED_SHARE = 0.1              # share of a pair in a solved wave from which a note names the wave
CLUSTER_TRIES = 2000           # random places per vortex before a cluster counts as impossible
_FRACTION_STEP = 1e-3          # relative thickness step of d(rho_s h)/dh
AT_REST = 'waves without the flow'     # name of a search in progress reports
_STRENGTH = CIRCULATION_QUANTUM ** 2 / (4.0 * math.pi)
_NAME = 'vortex flow'          # registration name (no feature can have one with a space)


def mobile_fractions(helium, thickness) -> tuple:
    """(w / rho, w' h / rho) at thickness h: w = d(rho_s h)/dh, w' its derivative (central differences of the superfluid
    fraction; exactly rho_s / rho and 0 when that does not depend on h)."""
    h = np.asarray(thickness, dtype=np.float64)
    step = _FRACTION_STEP
    middle, above, below = (np.asarray(helium.superfluid_fraction(h * factor), dtype=np.float64)
                            for factor in (1.0, 1.0 + step, 1.0 - step))
    slope, bend = (above - below) / (2.0 * step), (above - 2.0 * middle + below) / step ** 2     # h r', h^2 r''
    return middle + slope, 2.0 * slope + bend


def disk_splitting(order, wavenumber, radius, vortex_radius, quanta=1.0, density_ratio=1.0) -> float:
    """f_+ - f_- [Hz] of the waves J_m(k r) exp(-+j m phi) of a uniform disk by a vortex at vortex_radius [m] (module
    header; > 0: the wave running with the vortex is faster)."""
    from scipy.special import jv
    from ...fem.quadrature import gauss_line
    t, weights = gauss_line(79)
    m = int(order)
    span = float(radius) - float(vortex_radius)
    r = float(vortex_radius) + span * t
    above = span * float(weights @ (jv(m, wavenumber * r) ** 2 / r))
    r = float(radius) * t
    below = float(radius) * float(weights @ (jv(m, wavenumber * r) ** 2 * r))
    return m * CIRCULATION_QUANTUM * quanta / math.pi * density_ratio * above / below / (2.0 * math.pi)


@dataclass(frozen=True, eq=False)
class _Site:
    """One pinning site as given: place (2,) [m], radius [m], strength ('depth' [J] | 'thickness_change' [m] |
    'critical_velocity' [m/s], value), capture radius [m], quanta of the vortex it holds at the start (0: none)."""
    feature: str
    position: np.ndarray
    radius: float
    strength: tuple
    capture_radius: float
    quanta: int

    @property
    def text(self) -> str:
        return f"the site of pin_site '{self.feature}' at ({self.position[0]:.6g}, {self.position[1]:.6g}) m"


def film_vortices(solver) -> 'FilmVortices':
    """The solver's FilmVortices, made and registered on first use."""
    found = solver.vortices
    if found is None:
        from .solver_outline import AxisymmetricFilmPhysics
        from .solver_surface import SurfaceFilmPhysics
        from .vortices_outline import OutlineVortices
        from .vortices_surface import SurfaceVortices
        found = solver.vortices = (SurfaceVortices if isinstance(solver, SurfaceFilmPhysics) else
                                   OutlineVortices if isinstance(solver, AxisymmetricFilmPhysics) else FilmVortices)(solver)
    return found


def _listed(frequencies) -> str:
    more = ' ..' if len(frequencies) > MOST_NAMED else ''
    return ', '.join(f'{value:.6g}' for value in frequencies[:MOST_NAMED]) + more


class FilmVortices:
    """Module header. Features add sources before the first solve; positions change through `motion` only."""
    one_session = True             # core.solver_base.drop_attributes

    no_place = (None, None)        # coordinates of what has no place, in the rows of the splitting

    def __init__(self, solver):
        self.solver = solver
        self._points, self._clusters = [], []      # (feature, positions, quanta), (feature, cluster dict)
        self._holes = []                           # (feature, element mask, quanta)
        self._marked_holes = []                    # (feature, points in holes, quanta)
        self._sites, self._surface = [], None      # _Site, SurfacePinning: what vortex_pinning.Pinning is made of
        self._start = None                         # (feature, vortex_start.VortexStart): instead of all others
        self._where = {}                           # where on a round or 3D body its film lies (set_start)
        self.start_notes, self.start_holes = [], {}          # what differs here; number there of every hole
        self.start_warnings = []
        self._start_face = None                    # film elements on which it lies (None: all)
        self._film_note = None                     # what the earlier film has otherwise, on a planar one
        self._rings = []                           # (feature, quanta, radii | None, part)
        self.edges = self.flow = self.rings = None
        self.present = None                        # VortexArray now; `initial` as placed
        self.initial = None
        self.motion, self.history = None, None     # VortexMotion of a vortex_motion feature
        self._capture, self._seed = True, 1        # its settings for the pins
        self._place_fit = self._divergence = None  # (edges, PlaceFit), (flow, FlowDivergence) of runs in time
        self._pin_sites = None                     # PinSites of the film at rest now (None: no sites)
        self._resting = False                      # inside the static solve without the flow
        self._sense = 1.0                          # -1 while the waves of the reversed flow are solved
        self.response = None                     # SplittingResponse of the last `splitting`: planar films
        self.path = None                         # history(solver) of a vortex_motion feature
        self.swing = None                        # swing.Swing of a swing feature
        self._solution = self._velocity = None     # FlowSolution of `present` and its velocity
        self._rest_thickness = self._rest_edges = None
        solver.set_background_velocity(_NAME, lambda owner, space: self.velocity(space))
        solver.add_static_potential(_NAME, lambda owner, space: self._flow_potential(space))
        solver.add_linear_term(_NAME, lambda owner, film: self._couple(film))

    @property
    def label(self) -> str:
        return self.solver.label

    # ---- sources ----
    def add_vortices(self, name, positions, quanta) -> None:
        self._points.append((name, np.asarray(positions, dtype=np.float64).reshape(-1, 2), np.asarray(quanta, dtype=np.int64)))

    def add_cluster(self, name, *, count, sign, centre, radius, spacing, seed) -> None:
        """count vortices of one quantum at random places of a disk (centre, radius [m]) on the film, at least `spacing`
        [m] from each other and from every edge; sign +1, -1, or 0 for as many of each."""
        self._clusters.append((name, dict(count=int(count), sign=int(sign), centre=np.asarray(centre, dtype=np.float64),
                                          radius=float(radius), spacing=float(spacing), seed=int(seed))))

    def add_hole_current(self, name, mask, quanta) -> None:
        """Circulation of `quanta` around the hole of the film that holds the masked mesh elements."""
        self._holes.append((name, np.asarray(self.solver._window_values(mask), dtype=bool), int(quanta)))

    def add_hole_currents_at(self, name, points, quanta) -> None:
        """Circulations of quanta (n,) around the holes that hold the points (n, 2) [m], one point per hole."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        if len(points) != len(quanta):
            raise ValueError(f"{self.label}: persistent_current '{name}' has {len(quanta)} quantum numbers for {len(points)} "
                             'positions')
        self._marked_holes.append((name, points, [int(own) for own in quanta]))

    def add_pins(self, name, places, *, radius, strength, capture_radius=None, quanta=0) -> None:
        """Pinning sites at places (n, 2) [m] (fields: _Site; capture_radius None: the radius)."""
        reach = float(radius) if capture_radius is None else float(capture_radius)
        self._sites += [_Site(name, place, float(radius), tuple(strength), reach, int(quanta))
                        for place in np.asarray(places, dtype=np.float64).reshape(-1, 2)]

    def set_surface_pinning(self, name, critical_velocity, mean_free_path=None) -> None:
        if self._surface is not None:
            raise ValueError(f"{self.label}: only one surface_pinning feature per film; disable '{name}' or the other one")
        self._surface = SurfacePinning(critical_velocity, mean_free_path)

    def set_start(self, name, start, **where) -> None:
        """Begin with the vortices and hole currents of a vortex_start.VortexStart instead of placed ones. where, on a
        body: axis_position (x, y) [m] in the flat drawing, face_height [m] of the face, edge_distance [m] (3D); None:
        the rules of the subclass."""
        if self._start is not None:
            raise ValueError(f"{self.label}: only one earlier_vortices feature per film; disable '{name}' or the other "
                             'one')
        self._start, self._where = (name, start), where

    @property
    def has_pins(self) -> bool:
        return bool(self._sites) or self._surface is not None

    def add_ring(self, name, quanta, part, radii=None) -> None:
        """Outline: a current through film part `part` around the axis, or vortices of `quanta` in all spread between two
        radii [m] on its top face."""
        self._rings.append((name, int(quanta), radii, int(part)))

    @property
    def outline(self) -> bool:
        return self.solver.static_space.kind == 'outline'

    # ---- set-up on the finished film ----
    def _place(self) -> None:
        """Edge lines, holes and vortex positions, once."""
        if self.edges is not None or self.rings is not None:
            return
        space = self.solver.static_space
        if self.outline:
            rings = RingFlow(space, self.label)
            for name, _, radii, part in self._rings:
                try:
                    if radii is None:
                        rings.add_current(part)
                    else:
                        rings.add_vortices(*radii, part)
                except ValueError as error:
                    raise ValueError(f"{error} (feature '{name}')") from error
            rings.require_balance([quanta for _, quanta, _, _ in self._rings])
            self.rings = rings
            return
        edges = FilmEdges(space, self.label)
        hole_quanta, users = np.zeros(len(edges.holes), dtype=np.int64), {}
        film = np.zeros(self.solver.n_grid_elements, dtype=bool)
        film[space.element_entities] = True
        centroids = space.mesh.centroids()
        for name, mask, quanta in self._holes:
            what = f"the object of persistent_current '{name}'"
            if not mask.any():
                raise ValueError(f'{self.label}: {what} holds no mesh element')
            if (mask & film).any():
                raise ValueError(f'{self.label}: {what} carries film itself; select an object that lies in the '
                                 'hole and is not coated')
            hole = edges.hole_around(centroids[mask], what)
            self._give_hole(users, hole_quanta, hole, what, quanta)
        for name, points, quanta in self._marked_holes:
            on_film = edges.locate(points)[0] >= 0
            for index, (point, own) in enumerate(zip(points, quanta)):
                what = f"position {index + 1} of persistent_current '{name}', ({point[0]:.6g}, {point[1]:.6g}) m,"
                if on_film[index]:
                    raise ValueError(f'{self.label}: {what} lies on the film: it must lie in the hole that the current flows '
                                     'around')
                self._give_hole(users, hole_quanta, edges.hole_around(point[None], what), what, own)
        self._check_sites(edges)
        if self._start is not None:
            self._continue(edges)
            return
        positions = [np.empty((0, 2))] + [own for _, own, _ in self._points]
        quanta = [np.empty(0, dtype=np.int64)] + [own for _, _, own in self._points]
        for name, own, _ in self._points:
            self._require_on_film(edges, own, name)
        occupied = [index for index, site in enumerate(self._sites) if site.quanta]
        for index in occupied:
            self._require_on_film(edges, self._sites[index].position[None], self._sites[index].feature)
        on_sites = sum(map(len, positions)) + np.arange(len(occupied))
        positions += [self._sites[index].position[None] for index in occupied]
        quanta += [np.array([self._sites[index].quanta], dtype=np.int64) for index in occupied]
        for name, cluster in self._clusters:
            placed = self._random_places(edges, name, cluster, np.concatenate(positions))
            positions.append(placed)
            signs = np.full(len(placed), cluster['sign'] or 1, dtype=np.int64)
            if cluster['sign'] == 0:
                signs[1::2] = -1
            quanta.append(signs)
        initial = VortexArray(np.concatenate(positions), np.concatenate(quanta), hole_quanta)
        initial.held[on_sites] = occupied
        self._begin(edges, initial)

    def _continue(self, edges) -> None:
        """Begin with the state that an earlier run left (vortex_start.py)."""
        name, start = self._start
        given = [*(own[0] for own in (*self._points, *self._clusters, *self._holes, *self._marked_holes)),
                 *(site.feature for site in self._sites if site.quanta)]
        if given:
            raise ValueError(f"{self.label}: '{name}' brings the vortices and hole currents of an earlier run, "
                             f"'{given[0]}' "
                             'places some too, which may be the same ones: keep one of the two')
        what = f"{self.label}: '{name}'"
        hole_quanta, places = place_start(start, edges, what)
        initial = VortexArray(start.positions, start.quanta, hole_quanta)
        initial.held, self.start_notes = held_states(start, self._sites, self._surface is not None, what,
                                                     self.motion is not None)
        self.start_holes = {int(edges.hole_of_loop[loop]): line['number']
                            for line, loop in zip(start.state['edges'], places) if line['kind'] == 'hole'}
        origins = [row['edge'] for row in start.state['vortices']]
        initial.origins = np.array([-1 if own is None else places[own] for own in origins], dtype=np.int64)
        self._begin(edges, initial)

    def _begin(self, edges, initial) -> None:
        if len(initial) > 1:
            apart = initial.separations()
            first, second = np.unravel_index(int(np.argmin(apart)), apart.shape)
            if apart[first, second] < MIN_EDGE_CORES * CORE_RADIUS:
                raise ValueError(f'{self.label}: vortices {first + 1} and {second + 1} lie {apart[first, second]:.3g} m apart, '
                                 'within a few core radii: their flow cannot be told apart; place one vortex with the sum '
                                 'of their quantum numbers, or move them')
        self.edges, self.initial, self.present = edges, initial, initial.copy()
        self.history = VortexHistory(len(initial))

    def _give_hole(self, users, hole_quanta, hole, what, quanta) -> None:
        """Book the quanta of hole `hole`; users: hole -> what gave it before."""
        if hole in users:
            raise ValueError(f'{self.label}: {users[hole]} and {what} give the circulation of the same hole: keep one of them')
        users[hole], hole_quanta[hole] = what, quanta

    def _check_sites(self, edges) -> None:
        """The pinning sites lie on the film and clear of its edges (PinSites refuses those that overlap)."""
        if not self._sites:
            return
        positions = np.array([site.position for site in self._sites])
        elements, away = edges.locate(positions)[0], edges.nearest(positions)[0]
        for site, element, distance in zip(self._sites, elements, away):
            if element < 0:
                raise ValueError(f'{self.label}: {site.text} does not lie on the film: move it (a hole of the film holds '
                                 'vortices as a persistent_current)')
            if distance < site.radius:
                raise ValueError(f'{self.label}: {site.text} reaches over the edge of the film ({distance:.3g} m away, radius '
                                 f'{site.radius:.3g} m): move it inwards or make it smaller')
            if site.radius <= self._pin_core:
                raise ValueError(f'{self.label}: {site.text} has a radius of {site.radius:.3g} m, not more than the vortex core '
                                 f'({self._pin_core:.3g} m): enlarge it')

    @property
    def _pin_core(self) -> float:
        """Core radius a0 [m] of the pins and the motion."""
        return CORE_RADIUS if self.motion is None else self.motion.core_radius

    def _require_on_film(self, edges, positions, name) -> None:
        elements, _ = edges.locate(positions)
        away = edges.nearest(positions)[0]
        for (x, y), element, distance in zip(positions, elements, away):
            if element < 0:
                raise ValueError(f"{self.label}: the vortex of '{name}' at ({x:.6g}, {y:.6g}) m does not lie on the film (the "
                                 'flow of a vortex pinned in a hole is a persistent_current around that hole)')
            if distance < MIN_EDGE_CORES * CORE_RADIUS:
                raise ValueError(f"{self.label}: the vortex of '{name}' at ({x:.6g}, {y:.6g}) m lies on the edge of the film, "
                                 'where it has left the film: move it inwards')

    def _random_places(self, edges, name, cluster, taken) -> np.ndarray:
        random, spacing = np.random.default_rng(cluster['seed']), max(cluster['spacing'], MIN_EDGE_CORES * CORE_RADIUS)
        placed = np.empty((0, 2))
        wanted = cluster['count']
        for _ in range(CLUSTER_TRIES):
            draw = max(4 * (wanted - len(placed)), 16)
            r = cluster['radius'] * np.sqrt(random.random(draw))
            angle = 2.0 * math.pi * random.random(draw)
            points = cluster['centre'] + np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)
            points = points[edges.locate(points)[0] >= 0]
            points = points[edges.nearest(points)[0] >= spacing] if len(points) else points
            for point in points:
                others = np.concatenate([taken, placed])
                if not len(others) or np.linalg.norm(others - point, axis=1).min() >= spacing:
                    placed = np.concatenate([placed, point[None]])
                    if len(placed) == wanted:
                        return placed
        raise ValueError(f"{self.label}: only {len(placed)} of the {wanted} vortices of '{name}' find room on the film: enlarge "
                         'the radius, or lower the count or the smallest distance')

    # ---- flow ----
    def _solve_rest(self, space) -> None:
        """Thickness of the film without the flow and the flow solver on it."""
        solver, helium = self.solver, self.solver.helium
        self._place()
        self._resting = True
        try:
            edges = solver.edge_force
            if solver.corner_turn is None:
                amount = solver._held_amount(solver.static_potential(space))
                try:
                    profile = solve_static_profile(space, solver.law, helium.density, helium.surface_tension,
                                                   start=self._rest_thickness, solver=solver.linear_solver,
                                                   name=f'{self.label} (without flow)', edges=edges, **amount)
                except (NoFiniteFilm, RuntimeError) as error:
                    hot = solver.heat_to_blame(error, amount)
                    if hot:
                        raise type(error)(f'{error}{hot}') from error
                    raise
                potential = amount['potential']
            else:                                              # a given volume is shared with the corners
                profile, _, potential = solver.rest_state(start=self._rest_thickness, warn=False)
        finally:
            self._resting = False
        thickness = profile.thickness
        self._rest_thickness, self._solution, self._velocity = thickness, None, None
        self._rest_edges = None if edges is None else edges.at_rest(thickness, profile.chemical_potential,
                                                                    potential, helium.density)
        local = space.values_at_quadrature(thickness)
        fraction = np.broadcast_to(local_helium(solver, quadrature=True).superfluid_fraction(local), local.shape)
        self._speeds = third_sound_speed(local, solver.law, fraction)
        self.mass_at_quadrature = helium.density * fraction * local                             # D (m, q)
        self._compare_films()
        for name, speed in () if self.motion is None else self.motion.making_speeds():
            if speed >= self._speeds.max():
                raise ValueError(f'{self.label}: {name} {speed:.3g} m/s of vortex_motion is not below the speed of '
                                 f'third sound ({self._speeds.max():.3g} m/s), which no flow of a stable film reaches: '
                                 'lower it, or leave it empty: then no vortices appear')
        if self.outline:
            return
        density = film_mass(solver, thickness)
        if self.flow is not None:
            if np.allclose(density, self._density, rtol=1e-12, atol=0.0):
                return
            self.flow.release()
        self._density = density
        self.flow = self._new_flow(density)
        if self.has_pins:
            self._set_pins()

    def mean_thickness(self, elements=None) -> float:
        """[m] over the film, or some of its elements, at rest without the flow."""
        space, chosen = self.solver.static_space, slice(None) if elements is None else elements
        weights = space.weights[chosen]
        return float((weights * space.values_at_quadrature(self._rest_thickness)[chosen]).sum() / weights.sum())

    def _compare_films(self) -> None:
        """Helium and thickness against the earlier run: a note on a planar film, else ValueError."""
        if self._start is None:
            return
        name, start = self._start
        text = film_mismatch(start, float(self.solver.helium.temperature), self.mean_thickness(self._start_face),
                             None if self._start_face is None else self.mean_thickness())
        if text and self.solver.static_space.kind != 'planar':
            raise ValueError(f"{self.label}: '{name}' brings vortices of another film than '{start.state['title']}': "
                             f'{text}. Give both models the same temperature and helium')
        self._film_note = [f'this film is not as that of the earlier run: {text}'] if text else film_note(start)

    @property
    def start_texts(self) -> list:
        """Notes on what the earlier run brings."""
        return [*self.start_notes, *(self._film_note or ())]

    def _new_flow(self, density):
        """Flow solver of the present film; density: D at its dofs."""
        return FilmFlow(self.edges, density, solver=self.solver.linear_solver, name=self.label)

    # ---- pins ----
    def _set_pins(self) -> None:
        """The pins of the film at rest as it is now. What they did so far stays when only the film changed."""
        self._pin_sites = self._sites_on_film() if self._sites else None
        motion = self.motion
        if motion is not None and motion.pinning is not None:
            motion.pinning.sites, motion.pinning.temperature = self._pin_sites, self.solver.helium.temperature
            return
        if motion is not None:
            motion.pinning = Pinning(self._pin_sites, self._surface, capture=self._capture,
                                     temperature=self.solver.helium.temperature, seed=self._seed)
        held = np.flatnonzero(self.present.held >= 0)
        if not len(held):
            return
        solution, sites = self.solution, self.present.held[held]
        speeds = np.linalg.norm(solution.vortex_velocities(self._pin_core)[held], axis=1)
        limits = self._pin_sites.critical_speed(sites, self.present.quanta[held], self._mass_at(self.present.positions[held]))
        for number, site, speed, limit in zip(self.present.numbers[held], sites, speeds, limits):
            if speed > limit:
                self.solver.warn_once(f'pin {site}', f'{self._sites[site].text} cannot hold its vortex (number {number}): the '
                                      f'flow of the others passes it at {speed:.3g} m/s, its critical velocity is '
                                      f'{limit:.3g} m/s. What is drawn is no state of rest, a vortex_motion releases it at once')

    def _mass_at(self, points) -> np.ndarray:
        """(n,) D = rho_s d [kg/m^2] of the film at rest at points (n, 2) on it."""
        return self.flow.at_points(*self.edges.locate(points))[0]

    def _sites_on_film(self):
        """PinSites with every strength as a depth U [J]."""
        sites = self._sites
        positions = np.array([site.position for site in sites])
        elements, reference = self.edges.locate(positions)
        mass = self.flow.at_points(elements, reference)[0]
        thickness = self.flow.interpolate(self._rest_thickness, elements, reference)
        depths = self._site_depths(sites, mass, thickness, self._speeds[elements].mean(axis=1))
        return PinSites(positions, [site.radius for site in sites], depths, [site.capture_radius for site in sites],
                        [f'{index + 1} ({site.feature})' for index, site in enumerate(sites)])

    def _site_depths(self, sites, mass, thickness, speeds) -> np.ndarray:
        """(n,) U [J] of sites where the film at rest has the mass D (n,) [kg/m^2], the thickness (n,) [m] and the third
        sound the speed (n,) [m/s]."""
        depths = np.empty(len(sites))
        for index, site in enumerate(sites):
            kind, value = site.strength
            if kind == 'thickness_change':
                if value <= -thickness[index]:
                    raise ValueError(f'{self.label}: {site.text} takes away {-value:.3g} m of a film that is '
                                     f'{thickness[index]:.3g} m thick there: a place without film is a hole, draw it as one')
                depths[index] = step_depth(mass[index] / thickness[index], value, site.radius, self._pin_core)
            elif kind == 'critical_velocity':
                depths[index] = value * CIRCULATION_QUANTUM * mass[index] * site.radius / PIN_FORCE
            elif kind == 'depth':
                depths[index] = value
            else:
                raise ValueError(f'{self.label}: {site.text} has a strength of the unknown kind {kind!r}')
        radii = np.array([site.radius for site in sites])
        limits = PIN_FORCE * depths / (CIRCULATION_QUANTUM * mass * radii)
        strongest = int(np.argmax(limits / speeds))
        if limits[strongest] >= speeds[strongest]:
            self.solver.warn_once('strong pins', f'{sites[strongest].text} holds a vortex up to {limits[strongest]:.3g} m/s, '
                                                 f'above the speed of third sound there ({speeds[strongest]:.3g} m/s): no '
                                                 'flow that the film stands tears a single quantum off')
        return depths

    def _require_flow(self) -> None:
        """The flow of the present film (after a solver.invalidate() the static solve makes it anew)."""
        self.solver.profile
        if self._rest_thickness is None:                       # a profile that was restored, not solved
            self._solve_rest(self.solver.static_space)

    @property
    def solution(self):
        """FlowSolution of the vortices as they are now (planar films)."""
        if self._solution is None:
            self._solution = self.present.solve(self.flow)
            if self._solution is None:
                raise RuntimeError(f'{self.label}: a vortex lies off the film')
        return self._solution

    def _cores(self, elements, quanta) -> np.ndarray:
        """(n,) solid-body radius [m] of vortices in film elements (module header)."""
        turning, slowest = CIRCULATION_QUANTUM * np.abs(quanta) / (2.0 * math.pi), self._speeds[elements].min(axis=1)
        still = (slowest <= 0.0) & (turning > 0.0)
        if still.any():
            middle = self.solver.static_space.points[elements[still][0]].mean(axis=0)
            raise ValueError(f"{self.label}: the film at ({', '.join(f'{value:.6g}' for value in middle)}) m, where a "
                             'vortex sits, carries no long waves: on a wall bent this sharply surface tension '
                             'outweighs the attraction of the wall. The size of the vortex core for the waves is not '
                             'known there: take less helium, a wider body, or move the vortex')
        sonic = np.divide(turning, CORE_SPEED * slowest, out=np.zeros(len(slowest)), where=turning > 0.0)
        return np.maximum(self._mesh_cores(elements), sonic)

    def _mesh_cores(self, elements) -> np.ndarray:
        """(n,) [m] the smallest that film elements tell apart."""
        return np.maximum(CORE_RADIUS, CORE_ELEMENTS * self.solver.element_sizes[elements])

    def _axis_cores(self, quanta) -> np.ndarray:
        """(m, 1) solid-body radius [m] around the axis: 0 on a film part that does not reach it."""
        rings = self.rings
        poles = rings.axis_elements()
        around = np.abs(rings.circulation(quanta)[poles]).max(axis=1) / CIRCULATION_QUANTUM
        cores = np.zeros(rings.space.n_components)
        np.maximum.at(cores, rings.part[poles], self._cores(poles, around))
        return cores[rings.part][:, None]

    def _present_velocity(self) -> np.ndarray:
        """(m, q, 2) v0 [m/s] of the vortices where they are, kept (read-only) until they move or the film changes."""
        if self._velocity is None:
            if self.outline:
                quanta = np.array([own for _, own, _, _ in self._rings])
                velocity = self.rings.velocity(self.rings.circulation(quanta), self._axis_cores(quanta))
            else:
                velocity = self.solution.velocity(self._cores(self.solution.elements, self.solution.quanta))
            velocity.setflags(write=False)
            self._velocity = velocity
        return self._velocity

    def velocity(self, space) -> np.ndarray:
        """(m, q, 2) v0 [m/s] at the film's quadrature points now (the same points on every space of the film)."""
        self._require_flow()
        return self._present_velocity()

    def single_flows(self):
        """((kind, number, x, y, quanta), (m, q, 2) velocity) of every vortex, hole current and ring alone, one after the
        other; the velocities add up to `velocity`."""
        self._require_flow()
        if self.outline:
            cores = self._axis_cores([quanta for _, quanta, _, _ in self._rings])
            for index, (_, quanta, radii, _) in enumerate(self._rings):
                own = np.zeros(len(self._rings))
                own[index] = quanta
                source = (('current', index + 1, None, None, quanta) if radii is None else
                          ('vortices', index + 1, self.rings.radii[index], None, quanta))
                yield source, self.rings.velocity(self.rings.circulation(own), cores)
            return
        present, still = self.present, np.zeros(len(self.present.hole_quanta))
        for index in range(len(present)):
            alone = self.flow.solve(present.positions[index:index + 1], present.quanta[index:index + 1], still)
            yield (('vortex', int(present.numbers[index]), *map(float, present.positions[index]),
                    int(present.quanta[index])), alone.velocity(self._cores(alone.elements, alone.quanta)))
        for hole in np.flatnonzero(present.hole_quanta):
            own = still.copy()
            own[hole] = CIRCULATION_QUANTUM * present.hole_quanta[hole]
            yield (('current', int(hole) + 1, None, None, int(present.hole_quanta[hole])),
                   self.flow.solve(np.empty((0, 2)), np.empty(0), own).velocity(np.empty(0)))

    # ---- what the film feels ----
    def _flow_potential(self, space):
        """(w / rho) v0^2 / 2 [m^2/s^2]; inside a static solve of the film the film without flow is solved first."""
        if self._resting:
            return 0.0
        if self._rest_thickness is None or self.solver._profile is None:
            self._solve_rest(space)
        self._check_cores(space)
        velocity = self._present_velocity()
        square, mach = (velocity ** 2).sum(axis=-1), self._mach(velocity)
        if mach >= 1.0:
            raise ValueError(f'{self.label}: the vortices and currents move the helium at {mach:.3g} times the speed of third '
                             'sound: such a film is not stable and has no waves about a rest state. Take fewer quanta, a '
                             'wider hole, or a thinner film (its third sound is faster)')
        if mach > FAST_FLOW * (1.0 + 1e-6):
            self.solver.warn_once('fast flow', f'the background flow reaches {mach:.2g} of the speed of third sound: the '
                                               'film is thinner there and first-order splittings are rough')
        local = space.values_at_quadrature(self._rest_thickness)
        return 0.5 * mobile_fractions(local_helium(self.solver, quadrature=True), local)[0] * (
            square + self._missing_square(space, velocity))

    def _sources(self) -> tuple:
        """(places, film elements, quanta (n,), D [kg/m^2] there, FlowSolution of the currents alone or None: there are
        none) of the vortices that move the film at rest."""
        solution, present = self.solution, self.present
        currents = None
        if present.hole_quanta.any() and len(present):
            currents = self.flow.solve(np.empty((0, 2)), np.empty(0), CIRCULATION_QUANTUM * present.hole_quanta)
        return (present.positions, solution.elements, solution.quanta,
                self.flow.at_points(solution.elements, solution.reference)[0], currents)

    def _dent_cores(self, elements, quanta, on_mesh=True) -> np.ndarray:
        """(n,) [m] core of the pressure of vortices in film elements; on_mesh: less what the elements flatten."""
        solver, helium = self.solver, self.solver.helium
        local = solver.static_space.values_at_quadrature(self._rest_thickness)[elements].mean(axis=1)
        mobile = self.mass_at_quadrature[elements].mean(axis=1) / (helium.density * local)
        return self._pin_core * np.exp(core_growth(
            self._pin_core, quanta, local, self._speeds[elements].mean(axis=1), mobile, helium.density,
            helium.surface_tension, solver.element_sizes[elements] if on_mesh else None))

    def _drawn(self, elements) -> np.ndarray:
        """(n,) [m^2/s^2] the square of a speed whose pressure is DRAWN x rho f d in film elements."""
        local = self.solver.static_space.values_at_quadrature(self._rest_thickness)[elements].mean(axis=1)
        mobile = self.mass_at_quadrature[elements].mean(axis=1) / (self.solver.helium.density * local)
        return 2.0 * DRAWN * (self._speeds[elements].mean(axis=1) / mobile) ** 2

    def _missing_square(self, space, velocity):
        """(m, q) [m^2/s^2] what v0^2 at the quadrature points lacks of the flow down to the cores (vortex_dent)."""
        places, elements, quanta, mass, currents = self._sources()
        if not np.any(quanta):
            return 0.0
        cores, seen, square = self._dent_cores(elements, quanta), self._cores(elements, quanta), (velocity ** 2).sum(axis=-1)
        resolved, slower = self._mesh_cores(elements), 0.0
        if (resolved < seen).any():                             # what the waves must not see, the film at rest does
            seen = np.minimum(seen, resolved)
            whole = (self.solution.velocity(seen) ** 2).sum(axis=-1)
            slower, square = whole - square, whole
        energy = self.solution.energy(self._pin_core)
        if currents is not None:
            energy -= currents.energy(self._pin_core)
            square = square - (currents.velocity(seen[:len(currents.quanta)]) ** 2).sum(axis=-1)
        energy -= _STRENGTH * float((mass * np.square(quanta) * np.log(cores / self._pin_core)).sum())
        return slower + missing_on_faces(space, places, elements, quanta, seen, cores, mass,
                                energy - 0.5 * float(space.integral(self.mass_at_quadrature * square)),
                                self._drawn(elements))

    def _check_cores(self, space) -> None:
        """The solid-body cores are small against the film."""
        if self.outline:
            cores, radius = self._axis_cores([quanta for _, quanta, _, _ in self._rings]), space.radius.max()
        else:
            cores, radius = self._cores(self.solution.elements, self.solution.quanta), math.sqrt(space.area / math.pi)
        widest = float(cores.max(initial=0.0) / radius)
        if widest <= WIDE_CORE:
            return
        text = (f'around a vortex the flow is faster than {CORE_SPEED:g} of the speed of third sound up to '
                f'{widest * radius:.3g} m, {widest:.2g} of the radius of the film')
        if widest >= 1.0:
            raise ValueError(f'{self.label}: {text}: such a flow leaves no film with waves about a rest state. Take '
                             'fewer quanta, a wider film, or a thinner one (its third sound is faster)')
        self.solver.warn_once('wide core', f'{text}. The model lets the helium turn like a solid body there: '
                                           'splittings by a vortex in the middle come out too small. The slowest wave '
                                           'with one crest around a disk loses about 3 % at 0.2 of the radius and '
                                           '12 % at 0.4, shorter ones with one crest several times as much, those with '
                                           'more crests less. Take fewer quanta, a wider film or a thinner one')

    def _mach(self, velocity) -> float:
        """Largest |v0| / c3 of a flow (m, q, 2), on bent walls with surface tension (header "How fast")."""
        square = (velocity ** 2).sum(axis=-1)
        ratios = np.divide(square, self._speeds ** 2, out=np.where(square > 0.0, np.inf, 0.0), where=self._speeds > 0.0)
        solver, slow = self.solver, ratios <= (FAST_FLOW * (1.0 + 1e-6)) ** 2
        if slow.all() or not solver.law.bends:
            return math.sqrt(ratios.max())
        from scipy.sparse.linalg import eigsh
        space, helium = solver.static_space, solver.helium
        local = space.values_at_quadrature(self._rest_thickness)
        restoring = space.combine((helium.density, space.mass(solver.law.restoring(local))),
                                  (helium.surface_tension, space.stiffness()))
        if self._rest_edges is not None:
            restoring = space.combine((1.0, restoring), (1.0, self._rest_edges.matrix()))
        mobile = helium.density * mobile_fractions(local_helium(solver, quadrature=True), local)[0]
        softened = space.mass(mobile ** 2 * square / self.mass_at_quadrature)
        largest = eigsh(softened.tocsc(), k=1, M=restoring.tocsc(), which='LA',
                        return_eigenvectors=False, **arpack_start(space.n_dofs, np.ones(space.n_dofs)))
        return math.sqrt(max(largest[0], ratios[slow].max(initial=0.0)))

    def _couple(self, film) -> None:
        """The terms of the flow in a LinearFilm."""
        velocity = self._sense * self._present_velocity()
        mobile, bend = mobile_fractions(self.solver.helium, film.thickness)
        film.add_background_flow(velocity, film.density * mobile, self._corner_speed(film, velocity))
        if bend.any():
            film.add_restoring(0.5 * film.density * bend / film.thickness * (velocity ** 2).sum(axis=-1))

    def _corner_speed(self, film, velocity) -> np.ndarray | None:
        """v0 along the corner lines (None: no helium in corners), checked against the waves along them."""
        if film.corners is None:
            return None
        lines, held = film.corners.lines, self.solver.corner_helium()
        speed = lines.along(film.space, velocity)
        ratios = held.flow_ratio(speed, self.solver.bulk_fraction)
        worst = int(np.argmax(ratios))
        text = (f'the vortices and currents move the helium in the inner corner near {lines.place(worst)} at '
                f'{ratios[worst]:.2g} times the speed of the waves along this corner (slower than those of the film)')
        if ratios[worst] >= 1.0:
            raise ValueError(f'{self.label}: {text}: short waves along it would grow. Take fewer quanta, a corner '
                             'further from the axis or a thinner film')
        if ratios[worst] > FAST_FLOW * (1.0 + 1e-6):
            self.solver.warn_once('fast corner', f'{text}: first-order splittings are rough there. Fewer quanta or a '
                                                 'thinner film slow it down')
        return speed

    def _coupling_matrix(self, film, velocity):
        """N = advection(w v0) of the module header, with the rows N_c of corners below."""
        mobile = film.density * mobile_fractions(self.solver.helium, film.thickness)[0]
        carried = film.space.advection(mobile[..., None] * velocity)
        if film.corners is None:
            return carried
        import scipy.sparse
        return scipy.sparse.vstack([carried, film.corners.carried(film.corners.lines.along(film.space, velocity))],
                                   format='csr')

    # ---- totals ----
    def totals(self, core_radius) -> dict:
        """Kinetic energy [J], angular momentum [kg m^2/s] and circulation [m^2/s] of the present flow. Planar: along the
        outer edges, all film parts together; outline: along the outermost ring."""
        self._require_flow()
        if self.outline:
            quanta = np.array([own for _, own, _, _ in self._rings])
            circulation = self.rings.circulation(quanta)
            outermost = np.unravel_index(int(np.argmax(self.rings.space.radius)), circulation.shape)
            held, energy, momentum = self.solver.corner_helium(), 0.0, 0.0
            if held is not None:
                lines, speed = held.lines, held.lines.along(self.rings.space, self._present_velocity())
                flux = lines.weights * self.solver.helium.density * self.solver.bulk_fraction * held.fillet.area * speed
                energy, momentum = 0.5 * float((flux * speed).sum()), float((flux * lines.radius[:, None]).sum())
            return {'kinetic_energy': energy + self.rings.energy(circulation, self.mass_at_quadrature, core_radius),
                    'angular_momentum': momentum + self.rings.angular_momentum(circulation, self.mass_at_quadrature),
                    'circulation': float(circulation[outermost])}
        present = self.present
        return {'kinetic_energy': self.solution.energy(core_radius),
                'angular_momentum': self.solution.angular_momentum(),
                'circulation': CIRCULATION_QUANTUM * float(present.quanta.sum() + present.hole_quanta.sum())}

    def fastest(self) -> tuple:
        """(largest |v0| [m/s] at the quadrature points, `_mach`)."""
        self._require_flow()
        velocity = self._present_velocity()
        return float(np.sqrt((velocity ** 2).sum(axis=-1).max())), self._mach(velocity)

    def rows(self, core_radius) -> list:
        """(kind, number, x, y, quanta, speed x, speed y, distance to the nearest edge) of every vortex, hole current or
        ring; None where a value has no meaning."""
        self._require_flow()
        if self.outline:
            return [('current' if radii is None else 'vortices', index + 1, None if radii is None else self.rings.radii[index],
                     None, quanta, None, None, None) for index, (_, quanta, radii, _) in enumerate(self._rings)]
        present, rows = self.present, []
        if len(present):
            velocities = self.solution.vortex_velocities(core_radius)
            away = self.edges.nearest(present.positions)[0]
            rows = [('vortex', int(number), *map(float, place), int(quanta), *map(float, speed), float(distance))
                    for number, place, quanta, speed, distance in zip(present.numbers, present.positions, present.quanta,
                                                                      velocities, away)]
        return rows + [('current', hole + 1, None, None, int(quanta), None, None, None)
                       for hole, quanta in enumerate(present.hole_quanta)]

    def states(self) -> list:
        """'pinned' or 'free' of every vortex, None for the currents, in the order of `rows`."""
        self._require_flow()
        return ['free' if held == FREE else 'pinned' for held in self.present.held] + [None] * len(self.present.hole_quanta)

    def pin_rows(self, core_radius) -> list:
        """(place, number, feature, x, y, radius, depth [J], depth / k_B T, critical velocity, orbit frequency [Hz], vortex
        held, quanta, speed of the steady flow, load, displacement, barrier [J], barrier / k_B T) of every site, then of every
        edge line; None where a value has no meaning. Sites without a vortex: as one quantum would find them."""
        self._require_flow()
        if self.outline:
            raise ValueError(f'{self.label}: pins exist on flat films and films of round bodies only')
        present, solution, rows = self.present, self.solution, []
        warm = film_temperature(self.solver)

        def over_heat(energy, temperature):
            heat = K_B * float(temperature)
            return None if heat == 0.0 else float(energy) / heat
        if self._sites:
            pins, numbers = self._pin_sites, np.arange(len(self._sites))
            holder = np.full(len(self._sites), -1, dtype=np.int64)
            on_site = np.flatnonzero(present.held >= 0)
            holder[present.held[on_site]] = on_site
            taken = holder >= 0
            quanta = np.ones(len(self._sites), dtype=np.int64)
            quanta[taken] = present.quanta[holder[taken]]
            velocity = np.zeros((len(self._sites), 2))
            if taken.any():
                velocity[taken] = solution.vortex_velocities(core_radius)[holder[taken]]
            mass = self._mass_at(np.array([site.position for site in self._sites]))
            speeds = np.linalg.norm(velocity, axis=1)
            limits, orbits = pins.critical_speed(numbers, quanta, mass), pins.orbit_rate(numbers, quanta, mass)
            offsets = np.linalg.norm(pins.rest_offset(numbers, quanta, mass, velocity), axis=1)
            barriers = pins.barrier(numbers, quanta, mass, speeds)
            hot = np.full(len(self._sites), self.solver.helium.temperature)
            if is_warmed(self.solver):
                hot = self.flow.interpolate(warm, *self.edges.locate(np.array([site.position for site in self._sites])))
            for index, site in enumerate(self._sites):
                own, attracts = bool(taken[index]), pins.depths[index] > 0.0
                rows.append(('site', index + 1, site.feature, *map(float, site.position), site.radius,
                             float(pins.depths[index]), over_heat(pins.depths[index], hot[index]),
                             float(limits[index]) if attracts else None,
                             float(orbits[index]) / (2.0 * math.pi) if attracts else None,
                             int(present.numbers[holder[index]]) if own else None, int(quanta[index]) if own else 0,
                             float(speeds[index]) if own else None,
                             float(speeds[index] / limits[index]) if own else None, float(offsets[index]) if own else None,
                             float(barriers[index]) if attracts else None,
                             over_heat(barriers[index], hot[index]) if attracts else None))
        edges, space = self.edges, self.edges.space
        speeds, points, _ = solution.rim_speeds()
        part = space.component_of_dof[space.element_dofs[solution.elements, 0]]                 # of every vortex
        for loop in range(edges.n_loops):
            hole, own = int(edges.hole_of_loop[loop]), edges.part_of_loop[loop]
            dofs = edges.dofs[loop]
            nearest = dofs[np.argmin(((space.dof_points[dofs] - points[loop]) ** 2).sum(axis=1))]
            quanta = (present.hole_quanta[hole] if hole >= 0 else
                      present.quanta[part == own].sum() + present.hole_quanta[edges.part_of_loop[edges.holes] == own].sum())
            barrier = wall_barrier(self.flow.mass_thickness[nearest], speeds[loop], core_radius)
            rows.append(('hole' if hole >= 0 else 'outer_edge', (hole if hole >= 0 else int(own)) + 1, None,
                         *map(float, points[loop]), None, None, None, None, None, None, int(quanta), float(speeds[loop]),
                         None, None, float(barrier), over_heat(barrier, warm[nearest])))
        return rows

    # ---- motion ----
    def set_motion(self, motion, capture=True, seed=1) -> None:
        """The mover; capture: sites hold what comes close, seed: of the random ways on a rough surface."""
        if self.motion is not None:
            raise ValueError(f'{self.label}: only one vortex_motion feature per film')
        self.motion, self._capture, self._seed = motion, bool(capture), int(seed)

    def _film_now(self, stepper, state):
        """FilmNow of a run in time after a step. stepper None: `state` holds only a potential, on the film at rest."""
        if stepper is None:
            slope = self.flow.nodal_slope(np.asarray(state.phi, dtype=np.float64))
            return lambda elements, reference: self.flow.interpolate(slope, elements, reference)
        motion, drag, warmth, present = self.motion, None, stepper.warmth(state.time), self.present
        if warmth is not None:
            start, theta = warmth
            if motion.friction_law is not None:
                drag = np.broadcast_to(motion.friction_law(start + theta) / motion.friction_law(np.float64(start)),
                                       theta.shape)
                if not (np.isfinite(drag).all() and (drag >= 0.0).all()):
                    raise ValueError(f'{self.label}: friction_law of vortex_motion gives no friction >= 0 between '
                                     f'{start + theta.min():.4g} and {start + theta.max():.4g} K: use a law that holds '
                                     'there, or heat the film less')
            fixed = [name for name, value in (
                ('friction', motion.friction if motion.friction_law is None else 0.0),
                ('transverse_friction', motion.transverse), *motion.making_speeds()) if value]
            if fixed and len(present) and float(theta.max()) > noticed_heating(start):
                self.solver.warn_once('vortices warm', (
                    f'{self.label}: the film gets more than {noticed_heating(start):.2g} K warmer, first at t = '
                    f"{state.time:.3g} s, but {', '.join(fixed)} of vortex_motion stay(s) as typed for {start:.4g} K. "
                    'Friction can follow with a friction_law; the others only by typing them for the warm film'))
        if self._place_fit is None or self._place_fit[0] is not self.edges:
            self._place_fit = self.edges, PlaceFit(self.edges, self.solver.element_sizes, stepper.space.held)
        space, uneven = self.flow.space, None
        if len(present):
            if self._divergence is None or self._divergence[0] is not self.flow:
                self._divergence = self.flow, FlowDivergence(space, self.mass_at_quadrature)
            uneven = self._divergence[1].slope(stepper.background_velocity)
        return FilmNow(self.flow, state.phi, stepper.mobile_change(), self._place_fit[1],
                       (present.positions.copy(), present.quanta.copy(), present.numbers.copy()),
                       np.zeros(space.weights.shape + (2,)) if uneven is None else uneven, motion.core_radius, drag,
                       None if stepper.wall is None else stepper.wall.velocity())

    # ---- for the shift of light along a path (vortex_light_path.py) ----
    def flow_energies(self, history, density, core) -> np.ndarray:
        """(t,) [J] energy of the flow at every record of a history, were D = rho_s d the `density` (n_dofs,)."""
        flow, found = self._new_flow(density), []
        for (places, quanta), holes in zip(sources_along(history), history.hole_quanta):
            solution = flow.solve(places, quanta, CIRCULATION_QUANTUM * holes)
            if solution is None:
                raise RuntimeError(f'{self.label}: a recorded place of a vortex lies off the film')
            found.append(solution.energy(core))
        flow.release()
        return np.array(found)

    def read_at(self, field, places) -> np.ndarray:
        """(n,) a film field (n_dofs,) at places of a history."""
        return self.flow.interpolate(field, *self.edges.locate(places))

    def resting_shift(self, response) -> float:
        """[rad/s] of the flow that flow_energies leaves out."""
        return 0.0

    def trajectories(self, duration, samples) -> VortexHistory:
        """History of the vortices over duration [s] on the film at rest, from their initial places."""
        self._require_flow()
        motion, vortices, history = self.motion, self.initial.copy(), VortexHistory(len(self.initial))
        orbits = OrbitLog(self.edges, self.solver.element_sizes)
        core, times = motion.core_radius, np.linspace(0.0, float(duration), int(samples) + 1)
        motion.reset()
        if motion.watch is not None:
            motion.watch.begin(vortices, 0.0)
        history.record(0.0, vortices, self.flow, core, motion=motion, turned=orbits.turned)
        for start, end in zip(times[:-1], times[1:]):
            motion.advance(vortices, self.flow, start, end - start, orbits=orbits)
            history.record(end, vortices, self.flow, core, motion=motion, turned=orbits.turned)
        history.holds, history.smooth = orbits.finish(vortices, float(duration)), orbits.still
        history.left = vortices
        if motion.watch is not None:
            history.areas = motion.watch.rows(vortices.numbers, float(duration))
        return history

    def left_text(self, vortices, time, **run) -> str:
        """Text of the file (vortex_start.py) for a VortexArray of this film at a time [s]."""
        return left_text(vortices, self.edges, self._pin_sites, time, thickness=self.mean_thickness(),
                         temperature=float(self.solver.helium.temperature), **run)

    # time participant of the film's time stepper (solver header)
    def advance(self, solver, state, t, dt) -> None:
        """Move the vortices over the step [t, t + dt] in their own flow and that of the waves (state at t + dt)."""
        if self.flow is None:
            self._require_flow()
        times = self.history.times
        if times and t < times[-1] - 0.5 * dt:                   # the run starts again
            self.present, self.history, self._solution = self.initial.copy(), VortexHistory(len(self.initial)), None
            self.motion.reset()
        if not self.history.times:
            if self.motion.watch is not None:
                self.motion.watch.begin(self.present, t)
            self.history.record(t, self.present, self.flow, self.motion.core_radius, motion=self.motion)
        stepper = solver.time_stepper
        if stepper is not None and self.motion.friction:
            self.motion.heat = np.zeros(self.flow.space.n_elements)
        self.motion.advance(self.present, self.flow, t, dt, self._film_now(stepper, state))
        if self.motion.heat is not None:
            stepper.add_heat(self.motion.heat)
        self._solution = self._velocity = None
        if self.motion.pairs is not None:
            for key, text in self.motion.pairs.doubts.items():
                solver.warn_once(key, text)
        self.history.record(t + dt, self.present, self.flow, self.motion.core_radius, motion=self.motion)

    def dt_limit(self) -> float:
        """Time in which the fastest vortex crosses its solid-body core: the waves see the flow of the last step."""
        if self.flow is None or not len(self.present):
            return math.inf
        solution, present = self.solution, self.present
        velocities, cores = solution.vortex_velocities(self.motion.core_radius), self._cores(solution.elements, solution.quanta)
        if self._pin_sites is not None:                 # circles in a site inside the core do not show in the flow
            wide = self._pin_sites.radii[self._pin_sites.nearest(present.positions)[0]] > cores
            mass = self.flow.at_points(solution.elements, solution.reference)[0]
            velocities = velocities + wide[:, None] * self.motion.pinning.pin_velocity(present, mass)
        speeds = np.where(present.held == FREE, np.linalg.norm(velocities, axis=1), 0.0)
        room = self.edges.nearest(present.positions)[0]
        if len(present) > 1:
            room = np.minimum(room, present.separations().min(axis=1))
        seen = (speeds > 0.0) & (room > cores)          # a pair closer than its cores has almost no flow far away
        return float((cores[seen] / speeds[seen]).min()) if seen.any() else math.inf

    # ---- snapshots ----
    def solution_state(self) -> dict | None:
        """What restore_solution needs to go on from here (None: nothing placed yet, or a ring flow, which never changes).
        Copies: the mover works in place."""
        if self.present is None:
            return None
        return {'present': self.present.copy(), 'history': self.history.copy(),
                'motion': None if self.motion is None else self.motion.solution_state()}

    def restore_solution(self, state) -> None:
        if self.present is None:
            if state is None:
                return
            self._require_flow()                        # a solver that has not solved yet: places, flow and pins
        if state is None:                               # taken before the vortices were placed
            self.present, self.history = self.initial.copy(), VortexHistory(len(self.initial))
            if self.motion is not None:
                self.motion.reset()
        else:
            self.present, self.history = state['present'].copy(), state['history'].copy()
            if self.motion is not None:
                self.motion.restore_solution(state['motion'])
        self._solution = self._velocity = None

    # ---- splitting ----
    def splitting(self, eigen_solve) -> tuple:
        """(rows, notes) for the resonances of a film with this flow: one row per +-m pair and source ('total' first):
        (resonance at rest, frequency at rest [Hz], source kind, number, x, y, quanta, splitting at rest [Hz], first-order
        splitting [Hz], solved splitting [Hz] (total only)[, solid_share on a vibrating wall]). Signs: > 0 when the
        counter-clockwise wave is the faster one. solved_pairs: {number of the resonance at rest: numbers of the
        counter-clockwise and the clockwise wave in eigen_solve, None: not in it}; solved_waves: {that number: their two
        FilmModes, also where one has no number}, planar and 3D films; pair_crests: {that number: (crests around or nan,
        share of the strongest order)}. Resonances at rest are counted like those of the study."""
        solver, self.solved_pairs, self.pair_crests, self.response = self.solver, {}, {}, None
        self.solved_waves = {}
        if self.outline and not solver.azimuthal_order:
            return [], ['waves of azimuthal order 0 have no partner running the other way: set azimuthal_order >= 1']
        rest = solver.new_film(terms=False)
        found = self._modes_at_rest(rest, int(eigen_solve.info['requested']))
        modes = [mode for part in (found.modes, found.beyond) for mode in
                 sorted(part, key=lambda mode: abs(mode.frequency - solver.target_frequency))]
        phi, eta, omega, weights, scale, scaled, coupling = self._waves_at_rest(rest, modes)
        total = coupling(self.velocity(rest.space))
        away = np.abs(omega - 2.0 * math.pi * solver.target_frequency)
        asked = np.argsort(away, kind='stable')[:int(eigen_solve.info['requested'])]
        count = len(found.modes)
        if count < len(modes) and not self._worth_keeping(omega, total, asked, count):
            modes, total, away = modes[:count], total[:count, :count], away[:count]
            phi, eta, omega, weights, scale, scaled, coupling = self._waves_at_rest(rest, modes)
        sources, parts = [], []
        for source, velocity in self.single_flows():
            sources.append(source)
            parts.append(coupling(velocity))
        energies = self._stiffness_images(rest, phi, eta)
        if self.outline:
            return self._ring_rows(eigen_solve, rest, modes, weights, energies, sources, parts, total)
        rows, notes, running_pairs = [], [], []
        turns = self._turns(rest, modes, scaled, phi, eta)
        fraction = float(mobile_fractions(solver.helium, rest.thickness)[0].mean())
        least = LEAST_TURN * fraction
        def shares(mode):
            return self._shares(mode, rest, energies, weights)
        numbers = [*range(1, len(eigen_solve.modes) + 1), *[None] * len(eigen_solve.beyond)]
        solved = [(mode, shares(mode), number) for mode, number in zip((*eigen_solve.modes, *eigen_solve.beyond),
                                                                       numbers)]
        changed, tangled, missing, differing = [], [], [], []             # what the notes behind the loop name
        levels, states = np.linalg.eigh(np.diag(omega) + total[None])      # between all modes in hand
        pairs = self._find_pairs(omega, turns, total, least, notes, asked)
        paired = sum(((basis ** 2).sum(axis=1) for _, basis in pairs), np.zeros(len(omega)))
        apart = self._far_partners(omega, *self._partner_coupling(omega, turns, total, fraction), paired >= 0.5,
                                   np.arange(len(omega)))
        running = [(a, b) for a, b in apart if 2.0 * abs(total[a, b]) > abs(omega[a] - omega[b])]
        if running:                                        # the flow is stronger than what holds them apart
            pairs = sorted([*pairs, *((a, np.eye(len(omega))[:, [a, b]]) for a, b in running)], key=lambda pair: pair[0])
            paired[np.array(running)] = 1.0
        apart = [entry for entry in apart if entry not in running and np.isin(entry, asked).all()]
        for first, basis in pairs:
            def within(matrix):
                return basis.T @ matrix @ basis
            own, (turn, *axis) = within(total)[0, 1].imag, self._sense_of(within, turns, least, sources, parts)
            if rest.wall is not None:
                axis.append(float((basis ** 2).sum(axis=1) @ [mode.solid_share for mode in modes]) / 2.0)
            sense = math.copysign(1.0, turn[0, 1].imag)
            inside = [float((np.abs(basis.T @ state) ** 2).sum()) for _, state, _ in solved]
            matches = [solved[place] for place in np.argsort(-np.array(inside), kind='stable')[:2]]
            found_both = len(matches) == 2 and sorted(inside)[-2] >= MATCH_WEIGHT
            if (basis[asked] ** 2).sum() < 0.5 and not (                     # of extra modes alone
                    found_both and any(number for *_, number in matches)):
                continue
            lower, upper = np.linalg.eigvalsh(within(np.diag(omega)))
            frequency, still = (lower + upper) / (4.0 * math.pi), (upper - lower) / (2.0 * math.pi)
            (size,), (mixed,) = pair_sizes(omega, total[None], basis, (levels, states))
            alone = float(np.ptp(np.linalg.eigvalsh(within(np.diag(omega) + total))))
            strongest = max((2.0 * abs(within(part)[0, 1].imag) for part in parts), default=0.0)
            gap = upper - lower                                              # at rest
            change = (abs(abs(size) - alone) if size * own > 0.0 else        # else they turn the pair around
                      sum(math.sqrt(max(value ** 2 - gap ** 2, 0.0)) for value in (size, alone)))
            if len(omega) > 2 and change > max(MIXED_SPLITTING * max(abs(size), alone, strongest),
                                               LEAST_SPLITTING * 2.0 * math.pi * frequency):
                others = [other for number, other in pairs if number != first]
                others += list(lone_waves(omega, [basis, *others]).T[..., None])
                nearest = others[strongest_neighbour(omega, total, basis, others)]
                changed.append([frequency, size * sense / (2.0 * math.pi), own * sense / math.pi, still,
                                float((nearest ** 2).sum(axis=1) @ omega) / (2.0 * math.pi * nearest.shape[1]), None])
            full, held = None, sum(inside) >= 2.0 * HELD_SHARE
            if found_both:
                modes_there = self._settled(matches, shares)
                (above, state, faster), (below, _, slower) = sorted(
                    zip(modes_there, (state for _, state, _ in matches), (number for *_, number in matches)),
                    key=lambda entry: -entry[0].frequency)
                state = basis.T @ state
                full = math.copysign(above.frequency - below.frequency, float((state.conj() @ turn @ state).real) or 1.0)
                sign = 1 if full > 0.0 else -1
                self.solved_pairs[first + 1] = (faster, slower)[::sign]
                self.solved_waves[first + 1] = (above, below)[::sign]
                numbers = size * sense / (2.0 * math.pi), full
                if not mixed and self._differ(*numbers, frequency):
                    if changed and changed[-1][0] == frequency:
                        changed[-1][-1] = full
                    else:
                        differing.append((frequency, *numbers, min(float((np.abs(state) ** 2).sum())
                                                                   for _, state, _ in matches)))
            elif not held:
                missing.append(frequency)
            if mixed or held and not found_both:
                tangled.append((frequency, mixed, found_both, [
                    number for share, (*_, number) in zip(inside, solved) if share > NAMED_SHARE and number]))
            running_pairs.append((first + 1, basis, sense))
            rows.append((first + 1, frequency, 'total', 0, *self.no_place, None, still,
                         float(size * sense / (2.0 * math.pi)), full, *axis))
            for source, part in zip(sources, parts):
                rows.append((first + 1, frequency, *source, still, within(part)[0, 1].imag * sense / math.pi, None,
                             *axis))
        if changed:
            notes.append(self._mixing_text(changed))
        if differing:
            notes.append(self._differing_text(differing))
        if tangled:
            notes.append(self._tangled_text(tangled))
        if missing:
            notes.append(f"the pair{'s' if len(missing) > 1 else ''} at {_listed(missing)} Hz "
                         f"{'were' if len(missing) > 1 else 'was'} not found complete in the solve with flow: ask the "
                         'study for more resonances')
        if rows:                               # of the running waves: the sum of a pair, one a quarter turn behind
            numbers = sorted({row[0] for row in rows})
            running = np.stack([basis @ (1.0, 1j) for first, basis in pairs if first + 1 in numbers], axis=1)
            crests = mode_crests(solver, eta[:rest.space.n_dofs] * np.sqrt(weights) @ running)
            self.pair_crests = {number: (math.nan if order is None else order, share)
                                for number, order, share in zip(numbers, crests.orders, crests.shares)}
            if isinstance(self.flow, FilmFlow):
                self._set_response(rest, phi, eta, scale, omega, running_pairs, notes)
        if apart:
            named = '; '.join(f'{omega[a] / (2.0 * math.pi):.6g} and {omega[b] / (2.0 * math.pi):.6g} Hz '
                              f'({100.0 * abs(omega[b] / omega[a] - 1.0):.2g} %)' for a, b in apart[:MOST_NAMED])
            more = f' and {len(apart) - MOST_NAMED} more' if len(apart) > MOST_NAMED else ''
            notes.append(f'no row for the pairs of waves at {named}{more}: the shape of the film holds them more than '
                         f'{100.0 * PAIR_TOLERANCE:g} % apart, so they stand instead of running around, and a flow '
                         'shifts them in second order only: compare the frequencies with and without flow')
            paired[np.array(apart)] = 1.0
        elif not rows:
            notes.append(f'no row: none of the {len(asked)} resonances asked for belongs to a pair of waves that run '
                         'in opposite senses at nearly the same frequency (waves without crests around the film have no '
                         'partner, a film that is not round can hold the two apart)')
        if rows and rest.wall is not None and (paired[asked] < 0.5).any():
            alone = np.sort(omega[asked][paired[asked] < 0.5]) / (2.0 * math.pi)
            notes.append(f"no row for the joint waves at {', '.join(f'{value:.6g}' for value in alone)} Hz: they have "
                         'no partner, or the flow turns them hardly at all beside the others here (modes of the solid '
                         'that do not move the film much)')
        last = (away >= away.max() - MULTIPLET_TOLERANCE * omega) & (paired < 0.5)
        if found.cut_multiplet and last[np.argsort(away, kind='stable')[:len(eigen_solve.modes)]].any():
            notes.append('a resonance at the end of the list may have its partner beyond it, such a pair has no row: '
                         'ask the study for one more resonance')
        return rows, notes

    @staticmethod
    def _worth_keeping(omega, total, asked, count) -> bool:
        """Whether the modes at rest from place `count` on move a wave asked for by the flow `total` (level_shift)."""
        coupling = np.abs(total[asked]) ** 2
        shifts = np.abs(level_shift(omega[asked][:, None] - omega[count:], coupling[:, count:]))
        return bool((shifts.sum(axis=1) > WORTH_SHIFT * np.sqrt(coupling.max(axis=1))).any())

    def _settled(self, matches, shares) -> list:
        """The FilmModes of a pair [(mode, state, number)] at their own frequency (solver.solve_eigenfrequencies): those
        beyond the study, which have no number, are not solved to the end yet. Both together, two at one frequency can
        only be told from each other so; shares(mode): its state on the waves at rest."""
        modes, solver = [mode for mode, *_ in matches], self.solver
        if all(number for *_, number in matches) or solver.film_heat is None:
            return modes
        with solver.film_heat.aside():
            fresh = self._own_frequencies(tuple(modes))
        if all(any(mode is other for other in modes) for mode in fresh):
            return modes
        states = [shares(mode) for mode in fresh]
        return [mode if number else fresh[int(np.argmax([abs(np.vdot(state, other)) for other in states]))]
                for mode, state, number in matches]

    def _own_frequencies(self, modes) -> tuple:
        """FilmModes found at the target with the film's terms at their own frequency."""
        modes = self.solver.film_heat.own_frequencies(self.solver, modes)
        return modes if self.solver.warm_solid is None else self.solver.warm_solid.settled(self.solver, modes)

    def _mixing_text(self, changed) -> str:
        """The warning about waves [(frequency at rest, first-order splitting, sum of its single sources, splitting at
        rest, frequency at rest of the wave that mixes in, solved splitting where it is far from the first-order one or
        None), all in Hz] whose `total` holds what other waves do."""
        named = '; '.join(
            f'{frequency:.6g} Hz: total {total:.4g} Hz, single sources together {alone:.4g} Hz'
            + (f' ({math.copysign(math.hypot(alone, still), alone):.4g} Hz with the {still:.4g} Hz at rest)'
               if math.hypot(alone, still) - abs(alone) > 0.5 * MIXED_SPLITTING * abs(alone) else '')
            + f', from the wave at {other:.6g} Hz, {abs(other - frequency):.4g} Hz away'
            + ('' if solved is None else f', solved_splitting {solved:.4g} Hz')
            for frequency, total, alone, still, other, solved in changed[:MOST_NAMED])
        more = f'; and {len(changed) - MOST_NAMED} more' if len(changed) > MOST_NAMED else ''
        return (f'the flow mixes other waves into some pairs, so that first_order_splitting of source total differs from '
                f'what its single sources add up to: {named}{more}. total holds the other waves'
                + (': take it or, better, solved_splitting' if all(entry[-1] is None for entry in changed) else
                   ', but only in first order between those in hand: take solved_splitting') + '. The rows of single sources leave that out'
                + (', and so do the field vortex_signal and the signals of a vortex_count'
                   if isinstance(self.flow, FilmFlow) else ''))

    @staticmethod
    def _differ(total, solved, frequency) -> bool:
        """Whether a first-order splitting is far from the solved one, all in Hz."""
        return abs(total - solved) > max(SOLVED_SPLITTING * max(abs(total), abs(solved)), LEAST_SPLITTING * frequency)

    @staticmethod
    def _differing_text(differing) -> str:
        """The warning about waves [(frequency at rest, first-order splitting, solved one, all in Hz, least share of a
        solved wave that the waves at rest in hand hold)] whose two splittings differ."""
        named = '; '.join(f'{frequency:.6g} Hz: total {total:.4g} Hz, solved {solved:.4g} Hz'
                          for frequency, total, solved, _ in differing[:MOST_NAMED])
        more = f'; and {len(differing) - MOST_NAMED} more' if len(differing) > MOST_NAMED else ''
        held = min(share for *_, share in differing)
        return (f'first_order_splitting of source total is more than {100.0 * SOLVED_SPLITTING:g} % off solved_splitting: '
                f'{named}{more}. Take solved_splitting. ' + (
                    f'The waves at rest compared here hold only {100.0 * held:.3g} % of a solved one: with more resonances '
                    'the first order may come closer' if held < HELD_SHARE else
                    'The flow is too strong for the first order here'))

    @staticmethod
    def _tangled_text(tangled) -> str:
        """The warning about pairs [(frequency at rest, whether no two first-order waves belong to it, whether two solved
        ones do, [numbers of the solved waves that hold it])] that are pairs no longer."""
        text = (f"the flow mixes the waves at {_listed([frequency for frequency, *_ in tangled])} Hz so strongly with "
                'others close by that they are no pairs any more')
        alone = [frequency for frequency, mixed, *_ in tangled if mixed]
        if alone:
            text += f'. first_order_splitting at {_listed(alone)} Hz is that of the pair alone'
        empty = [(frequency, numbers) for frequency, _, both, numbers in tangled if not both]
        if empty:
            numbers = sorted({number for _, own in empty for number in own})
            text += (f'. solved_splitting at {_listed([frequency for frequency, _ in empty])} Hz is empty, more resonances '
                     f"do not help: resonance{'s' if len(numbers) > 1 else ''} {', '.join(map(str, numbers))} of the study "
                     'share these waves')
        return text + '. Compare the frequencies of the study (resonance_table) with frequency_at_rest'

    def _waves_at_rest(self, rest, modes) -> tuple:
        """(phi^, eta, omega, weights 1 / x^H K0 x, scale, scaled(product), coupling(velocity)) of modes at rest (header
        "Splitting")."""
        phi, eta = (np.stack(parts, axis=1) for parts in zip(*(self._halves(mode) for mode in modes)))
        omega = np.array([mode.omega.real for mode in modes])
        weights = 1.0 / np.array([4.0 * mode.total_energy for mode in modes])
        scale = np.sqrt(omega * weights)

        def scaled(product):
            """sqrt(omega_a omega_b) x_a^H K1 x_b in the scaled basis [rad/s]."""
            return 1j * (product - product.conj().T) * scale[:, None] * scale

        def coupling(velocity):
            return scaled(self._film_coupling(rest, velocity, phi, eta) if rest.wall is None else
                          self._wall_coupling(rest, velocity, phi, eta, omega))
        return phi, eta, omega, weights, scale, scaled, coupling

    def _turns(self, rest, modes, scaled, phi, eta) -> list:
        """H_ab of the rigid rotations."""
        turns = [scaled(self._film_coupling(rest, flow, phi, eta)) for flow in self._rigid_rotations(rest.space)]
        if rest.wall is not None:
            turns = [turn + part for turn, part in zip(turns, self._solid_turns(rest, modes))]
        return turns

    def present_flows(self, response) -> np.ndarray:
        """(1, k, k) H_ab [rad/s] of the flow for the vortices where they are now."""
        self._require_flow()
        present = self.present
        return response.matrices(present.positions[None], present.quanta[None],
                                 present.hole_quanta[None].astype(np.float64))

    def response_at(self, frequency, count) -> tuple:
        """(SplittingResponse or None, [solid_share of each of its pairs], notes) of the `count` waves at rest nearest a
        frequency [Hz], on a plane: for a study that solves no modes."""
        self._require_flow()
        solver, kept, notes = self.solver, self.response, []
        rest = solver.new_film(terms=False)
        modes = sorted(solve_film_modes(rest, frequency, count, eigen_solver=solver.eigen_solver, what=AT_REST).modes,
                       key=lambda mode: abs(mode.frequency - frequency))
        phi, eta, omega, _, scale, scaled, coupling = self._waves_at_rest(rest, modes)
        turns, total = self._turns(rest, modes, scaled, phi, eta), coupling(self.velocity(rest.space))
        least = LEAST_TURN * float(mobile_fractions(solver.helium, rest.thickness)[0].mean())
        pairs = [(first + 1, basis, math.copysign(1.0, (basis.T @ turns[0] @ basis)[0, 1].imag))
                 for first, basis in self._find_pairs(omega, turns, total, least, notes, slice(None))]
        self.response = None
        self._set_response(rest, phi, eta, scale, omega, pairs, notes)
        found, self.response = self.response, kept
        shares = [float((basis ** 2).sum(axis=1) @ [mode.solid_share for mode in modes]) / 2.0 for _, basis, _ in pairs]
        return found, shares, notes

    def _set_response(self, rest, phi, eta, scale, omega, pairs, notes) -> None:
        """`response` of these modes at rest."""
        phi, eta, left = most_real(phi, eta)
        if left > (REAL_MODE if rest.wall is None else REAL_JOINT_MODE):
            notes.append('no vortex_signal and no splitting along a path: ' + (
                f'the waves at rest are not real ({left:.2g})' if rest.wall is None else
                f'with these losses of the solid the joint waves do not stand still in phase ({left:.2g} of them lies '
                f'a quarter period off, up to {REAL_JOINT_MODE:g} is allowed): it takes a smaller '
                'mechanical_loss_factor'))
            return
        mobile = rest.density * mobile_fractions(self.solver.helium, rest.thickness)[0]
        self.response = SplittingResponse(self.flow, mobile / self.flow.root ** 2, phi, eta, scale, omega, pairs,
                                          self._cores, None if rest.wall is None else WallWaves(rest, mobile))

    @staticmethod
    def _partner_coupling(omega, turns, total, fraction) -> tuple:
        """(H_ab by which `_far_partners` knows two waves that would be a pair, the least that counts); fraction:
        rho_s / rho."""
        return turns[0], PARTNER_TURN * fraction

    @staticmethod
    def _far_partners(omega, coupling, least, paired, asked) -> list:
        """[(a, b)] modes at rest, both asked for, that are no pair (bool paired) because they lie more than
        PAIR_TOLERANCE apart: each couples to the other more than to all the rest."""
        square = np.where(np.abs(coupling) >= least, np.abs(coupling) ** 2, 0.0)
        partner, share = square.argmax(axis=1), square.max(axis=1) > 0.5 * square.sum(axis=1)
        found = [(a, int(b)) for a, b in enumerate(partner) if a < b and partner[b] == a and share[a] and share[b]]
        return [(a, b) for a, b in found if not paired[a] and not paired[b] and np.isin([a, b], asked).all()
                and abs(omega[b] - omega[a]) >= PAIR_TOLERANCE * max(omega[a], omega[b])]

    @staticmethod
    def _halves(mode) -> tuple:
        """(phi^, eta) of a FilmMode; on a vibrating wall with v^ behind phi^ and a behind eta, else with the change of
        the helium in corners behind eta."""
        if 'solid' not in mode.extra:
            corner = mode.extra.get('corner')
            return mode.phi_amplitude, mode.eta if corner is None else np.concatenate([mode.eta, corner])
        return (np.concatenate([mode.phi_amplitude, mode.extra['solid_rate']]),
                np.concatenate([mode.eta, mode.extra['solid']]))

    @staticmethod
    def _stiffness_images(rest, phi, eta) -> tuple:
        """K0 x of the film at rest, as (phi half, eta half); the wall without its loss factor."""
        if rest.wall is None:
            force = rest.restoring_matrix @ eta[:rest.space.n_dofs]
            return rest.flux_stiffness @ phi, force if rest.corners is None else np.concatenate(
                [force, rest.corners.restoring @ eta[rest.space.n_dofs:]])
        wall, count = rest.wall, rest.space.n_dofs
        level, moved = eta[:count], eta[count:]
        return (np.concatenate([rest.film_flux() @ phi[:count], wall.mass @ phi[count:]]),
                np.concatenate([rest.restoring_matrix @ level + wall.lifted @ moved,
                                wall.lifted.T @ level + wall.stiffness.real @ moved]))

    def _film_coupling(self, rest, velocity, phi, eta) -> np.ndarray:
        """eta^H N phi^, the part of P (header "Splitting") without a wall, with the helium in corners."""
        carried = self._coupling_matrix(rest, velocity)
        return eta[:carried.shape[0]].conj().T @ (carried @ phi[:rest.space.n_dofs])

    def _solid_turns(self, rest, modes) -> list:
        """The part of the vibrating solid in H_ab of the rigid rotation: that of faces in 3D, about z."""
        from .vortices_surface import SurfaceVortices
        lifted = SimpleNamespace(space=on_wall(rest.space)[0], wall=rest.wall)
        return SurfaceVortices._solid_turns(self, lifted, modes)[2:]

    def _wall_coupling(self, rest, velocity, phi, eta, omega) -> np.ndarray:
        """P - T omega (header "Splitting") on a vibrating wall."""
        mobile = rest.density * mobile_fractions(self.solver.helium, rest.thickness)[0]
        own, count = wall_flow(rest, velocity, mobile[..., None] * velocity), rest.space.n_dofs
        level, moved, potential = eta[:count], eta[count:], phi[:count]
        product = self._film_coupling(rest, velocity, phi, eta) + moved.conj().T @ (own.stretched @ potential)
        rates = level.conj().T @ (own.carried @ moved) - 0.5 * moved.conj().T @ (own.turning @ moved)
        return product - rates * omega

    def _shares(self, mode, rest, energies, weights) -> np.ndarray:
        """(k,) coefficient of a solved mode of energy 1 on the scaled modes at rest, |.|^2 its share of the energy;
        energies: K0 x of those as (phi part, eta part)."""
        halves = self._halves(mode)
        overlap = (energies[0].conj().T @ halves[0] + energies[1].conj().T @ halves[1]) * np.sqrt(weights)
        images = self._stiffness_images(rest, *halves)
        own = (np.vdot(halves[0], images[0]) + np.vdot(halves[1], images[1])).real
        return overlap / math.sqrt(own)

    def _rigid_rotation(self, space) -> np.ndarray:
        """(m, q, 2) flow 1 rad/s x (z x (x - centre)): the sense of a wave."""
        points = space.points
        centre = np.array([space.integral(points[..., axis]) for axis in (0, 1)]) / space.area
        return turned(points - centre)

    def _modes_at_rest(self, rest, asked):
        solver = self.solver
        return solve_film_modes(rest, solver.target_frequency, asked + EXTRA_MODES, eigen_solver=solver.eigen_solver,
                                report=solver.search_report, what=AT_REST, beyond=EXTRA_PAIRS)

    def _rigid_rotations(self, space) -> list:
        """Flows of 1 rad/s that give the waves their sense."""
        return [self._rigid_rotation(space)]

    def _find_pairs(self, omega, turns, total, least, notes, asked) -> list:
        """`_pairs`; turns: H_ab of the rigid rotations, total: of the flow."""
        return self._pairs(omega, turns[0], total, least, notes, asked)

    @staticmethod
    def _sense_of(within, turns, least, sources, parts) -> tuple:
        """(2 x 2 H of the rotation that counts as positive, further columns of the rows of the pair); within(H): on the
        pair; turns, parts: H of the rigid rotations and of the sources."""
        return (within(turns[0]),)

    @staticmethod
    def _pairs(omega, turning, flow, least, notes, asked=slice(None)) -> list:
        """(number of the first mode, (k, 2) real orthonormal combinations of the k modes at rest) of every +-m pair, by
        the first (header "Pairs"); turning, flow: H_ab of a rigid turn and of the flow; least: |H_ab| of a pair in the
        turn; asked: the modes whose pairs are worth a note."""
        distance = np.abs(omega[:, None] - omega) / np.maximum(omega[:, None], omega)
        near = np.where((distance < PAIR_TOLERANCE) & (np.abs(turning) >= least), turning, 0.0)
        weighted = near / (distance + SAME_FREQUENCY)
        free, unit, pairs = np.ones(len(omega), dtype=bool), np.eye(len(omega)), []
        for matrix in (near, weighted):
            square = np.where(free[:, None] & free, np.abs(matrix) ** 2, 0.0)
            total = square.sum(axis=1)
            for first, second in np.argwhere(np.triu(square >= PAIR_SHARE * np.maximum(total[:, None], total))
                                             & np.triu(square > 0.0)):
                pairs.append((int(first), unit[:, [first, second]]))
                free[[first, second]] = False
        rest = np.flatnonzero(free)
        block, push = weighted[np.ix_(rest, rest)], flow[np.ix_(rest, rest)]
        if np.any(block):
            scale = float(np.abs(push).max()) or 1.0
            sizes, vectors = np.linalg.eigh(block + 1e-6 * float(np.abs(block).max()) / scale * push)
            found, tangled = [], 0
            for vector in vectors.T[sizes > 0.0]:
                basis = unit[:, rest] @ (math.sqrt(2.0) * np.stack([vector.real, vector.imag], axis=1))
                if abs((basis.T @ turning @ basis)[0, 1]) >= least:
                    image = omega[:, None] * basis
                    square = basis.T @ image
                    if np.abs(image - basis @ square).max() <= MIXED_FREQUENCY * omega[rest].mean():
                        found.append(basis)
                    elif (basis[asked] ** 2).sum() >= 0.5:
                        tangled += 1
            found.sort(key=lambda basis: float((basis ** 2).sum(axis=1) @ np.arange(len(omega))))
            pairs += [(int(number), basis) for number, basis in zip(rest[::2], found)]
            if tangled:
                notes.append(f'{len(rest)} resonances at rest between {omega[rest].min() / (2.0 * math.pi):.6g} and '
                             f'{omega[rest].max() / (2.0 * math.pi):.6g} Hz do not sort into pairs of waves running in '
                             f'opposite senses ({tangled} left out)')
        return sorted(pairs, key=lambda pair: pair[0])

    def reversed_modes(self, count) -> tuple:
        """Modes of the film with every flow turned around: those of order -m in the present flow, each solved like its
        partner (solver.solve_eigenfrequencies): with the terms of the film at its own frequency."""
        solver, heat = self.solver, self.solver.film_heat
        with self.reversed(), nullcontext() if heat is None else heat.aside():
            modes = solve_film_modes(solver.new_film(), solver.target_frequency, count,
                                     eigen_solver=solver.eigen_solver, report=solver.search_report,
                                     what='waves against the flow').modes
            return modes if heat is None else self._own_frequencies(modes)

    @contextmanager
    def reversed(self):
        """Films made inside have every flow turned around."""
        self._sense = -1.0
        try:
            yield
        finally:
            self._sense = 1.0

    def opposite_waves(self, eigen_solve) -> list:
        """Outline: (FilmMode, share) per resonance of the film with this flow: the wave of order -m, which runs around
        the other way, and how much of its energy has the shape of the resonance (1: the flow leaves the shapes
        alone)."""
        from scipy.optimize import linear_sum_assignment
        found, solved = self.reversed_modes(len(eigen_solve.modes) + EXTRA_MODES), eigen_solve.modes
        if len(found) < len(solved):
            raise ValueError(f'{self.label}: {len(solved)} waves run with the flow, '
                             f'but only {len(found)} against it were found')
        rest = self.solver.new_film(terms=False)
        (phi, eta), (phi_back, eta_back) = (
            [np.stack(parts, axis=1) for parts in zip(*(self._halves(mode) for mode in modes))]
            for modes in (solved, found))
        images = self._stiffness_images(rest, phi_back, eta_back)
        overlap = phi.conj().T @ images[0] + eta.conj().T @ images[1]

        def norms(phi, eta, images):
            return np.sqrt([(np.vdot(phi[:, k], images[0][:, k]) + np.vdot(eta[:, k], images[1][:, k])).real
                            for k in range(eta.shape[1])])
        shares = np.abs(overlap / norms(phi, eta, self._stiffness_images(rest, phi, eta))[:, None]
                        / norms(phi_back, eta_back, images)) ** 2
        return [(found[there], float(shares[here, there])) for here, there in zip(*linear_sum_assignment(-shares))]

    def carrying(self, film, sense) -> tuple:
        """(v0 [m/s], w v0 [kg/(m^2 s)]) that _couple gave a LinearFilm made with that sense."""
        velocity = sense * self._present_velocity()
        return velocity, (film.density * mobile_fractions(self.solver.helium, film.thickness)[0])[..., None] * velocity

    def _ring_rows(self, eigen_solve, rest, modes, weights, energies, sources, parts, total) -> tuple:
        """Splitting on an outline: +m against -m, which is +m in the opposite flow; modes: those at rest. On a
        vibrating wall every row ends with the solid_share of its mode at rest."""
        omega, notes, mixed = np.array([mode.omega.real for mode in modes]), [], []
        splittings, along, against = self._ring_waves(omega, total, mixed)

        def matched(solved, states):
            """Per state (columns) the place of the solved mode with the largest share in it, None below MATCH_WEIGHT;
            and the share of its energy that the modes at rest hold."""
            if not solved:
                return [None] * len(omega), np.ones(len(omega))
            shares = np.array([self._shares(mode, rest, energies, weights) for mode in solved])
            table, held = np.abs(shares @ states.conj()) ** 2, (np.abs(shares) ** 2).sum(axis=1)
            best = table.argmax(axis=0)
            return [int(index) if table[index, k] >= MATCH_WEIGHT else None for k, index in enumerate(best)], held[best]
        solved, reverse = eigen_solve.modes, self.reversed_modes(len(eigen_solve.modes) + EXTRA_MODES)
        (same, held), (other, held_back) = matched(solved, along), matched(reverse, against)
        # the waves of the study; one at rest that no solved wave resembles only where the study has one left over
        away = np.argsort(np.abs(omega - 2.0 * math.pi * self.solver.target_frequency), kind='stable')
        shown = {number for number in away if same[number] is not None}
        shown |= set([number for number in away if number not in shown][:max(len(solved) - len(shown), 0)])
        notes += [text for group, text in mixed if shown.intersection(group)]
        rows, alone, changed, differing = [], (np.abs(np.diag(along)) == 1.0), [], []
        told = {number for group, _ in mixed for number in group}
        for number, (mode, frequency) in enumerate(zip(modes, omega / (2.0 * math.pi))):
            if number not in shown:
                continue
            here, there = same[number], other[number]
            self.solved_pairs[number + 1] = (None if here is None else here + 1, None)
            self.pair_crests[number + 1] = (self.solver.azimuthal_order, 1.0)
            full = None if here is None or there is None else solved[here].frequency - reverse[there].frequency
            if full is None:
                notes.append(f'the wave at {frequency:.6g} Hz was not found in both senses: ask the study for more '
                             'resonances')
            elif (least := min(held[number], held_back[number])) < HELD_SHARE:
                notes.append(f'the flow mixes the wave at {frequency:.6g} Hz with waves that are not among the '
                             'resonances here, first_order_splitting leaves them out: ask the study for more '
                             'resonances')
            behind = () if rest.wall is None else (mode.solid_share,)
            rows.append((number + 1, float(frequency), 'total', 0, None, None, None, 0.0,
                         float(splittings[number] / (2.0 * math.pi)), full, *behind))
            owns = [float(part[number, number].real / math.pi if alone[number] else
                          sum(np.vdot(state[:, number], part @ state[:, number]).real for state in (along, against))
                          / (2.0 * math.pi)) for part in parts]
            rows += [(number + 1, float(frequency), *source, 0.0, own, None, *behind) for source, own in zip(sources, owns)]
            size, together = rows[-1 - len(owns)][8], sum(owns)
            if number not in told and abs(size - together) > max(
                    MIXED_SPLITTING * max(map(abs, (size, together, *owns))), LEAST_SPLITTING * frequency):
                share = np.abs(along[:, number]) ** 2 + np.abs(against[:, number]) ** 2
                share[number] = 0.0
                changed.append((float(frequency), size, together, 0.0, float(omega[share.argmax()] / (2.0 * math.pi)),
                                full if full is not None and self._differ(size, full, frequency) else None))
            elif full is not None and number not in told and self._differ(size, full, frequency):
                differing.append((float(frequency), size, full, least))
        if changed:
            notes.append(self._mixing_text(changed))
        if differing:
            notes.append(self._differing_text(differing))
        return rows, notes

    @staticmethod
    def _ring_waves(omega, flow, notes) -> tuple:
        """(splitting (k,) [rad/s], states with the flow and against it (k, k)): column a is the wave with most of mode
        a at rest, on the modes at rest (header "Splitting on an outline"); flow: H_ab of the flow; notes gets (waves,
        text) entries."""
        from scipy.optimize import linear_sum_assignment
        from scipy.sparse.csgraph import connected_components
        splittings = 2.0 * np.diag(flow).real
        along, against = np.eye(len(omega), dtype=flow.dtype), np.eye(len(omega), dtype=flow.dtype)
        groups = connected_components(np.abs(flow) > MIXING * np.abs(omega[:, None] - omega), directed=False)[1]
        for group in np.flatnonzero(np.bincount(groups) > 1):
            own = np.flatnonzero(groups == group)
            block, middle = np.ix_(own, own), omega[own].mean()
            (above, there), (below, back) = (np.linalg.eigh(np.diag(omega[own] - middle) + sense * flow[block])
                                             for sense in (1.0, -1.0))
            alike = np.abs(there.conj().T @ back) ** 2
            partner = linear_sum_assignment(-alike)[1]
            share = np.abs(there) ** 2 + np.abs(back[:, partner]) ** 2
            place = linear_sum_assignment(-share)[1]
            splittings[own] = (above - below[partner])[place]
            along[block], against[block] = there[:, place], back[:, partner[place]]
            mixed = share[np.arange(len(own)), place] < 2.0 * MATCH_WEIGHT
            if not mixed.any():
                continue
            named = ', '.join(f'{value / (2.0 * math.pi):.6g}' for value in omega[own])
            text = (f'the flow mixes the waves at {named} Hz: '
                    'their rows are those of the mixed waves, in the order of the resonances they resemble most; the '
                    'parts of single sources need not add up there')
            if alike[place, partner[place]].min() < MATCH_WEIGHT:
                text += ('. A wave with the flow has no clear partner against it here: compare the frequencies with '
                         'and without flow')
            notes.append((own.tolist(), text))
        return splittings, along, against
