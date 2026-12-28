"""Light in a run in time of a superfluid film (light_drive in a time_dependent study): the resonance follows the film,
the number of photons follows the resonance at once, its pressure and heat move the film; the solid that warms under
it; and what the linear film expects of the run (host numpy)."""
# The laser stands still, Delta = omega_L - omega_c of the film at rest without light. The film shifts the resonance by
#   s = w . (h - h at rest at the start),   w: load of optics.pull_density,
# and photons that live much shorter than any wave (1 / kappa) follow it without delay:
#   n(t) = n_max P(t) / (1 + x^2),   x = (s - Delta) / (kappa / 2),   P: laser power over its steady value.
# Left out by that: the damping by the delay of the light itself, chi(omega) / chi(0) = 1 - 2 j omega (kappa / 2) /
# ((kappa / 2)^2 + Delta^2) + ..; heat lags by the thermal time instead, which is what usually feeds or damps a wave.
#
# One step a. The number of photons n' that pushes and heats during a step is the mean of P x the mean of the
# Lorentzian along the straight way from s0 to s1:
#   n' = n_max P' [atan x1 - atan x0] / (x1 - x0),   the difference as atan2(x1 - x0, 1 + x0 x1),
# taken at the s1 of the present iterate, so light, heat and film are solved together and nothing lags by a step. The
# push is the potential V_l = n' mu, mu = hbar w-density / (rho f) (f: whole body / drawn part), and its work is
#   -int rho V_l delta = -hbar n' (s1 - s0) / f = -(hbar / f) n_max P' [N(s1) - N(s0)],   N: integral of the Lorentzian:
# radiation pressure of constant light is a potential energy of the film to the last digit, at any step length, as it
# is in nature. It cannot damp or feed a wave. A number of photons taken from the last step instead would turn the
# force by omega a / 2 and feed or damp every wave by that share of its optical spring, more than the heat does.
#
# Order. Film, film heat (heating.py) and solid (below) are all implicit midpoint rules: small waves behave as in exact
# time at the frequency (2 / a) tan(omega a / 2). Of a wave in light with 1 = n chi H(omega) every imaginary part,
# damping as growth, comes out smaller by the factor 1 - (omega a)^2 / 4 and the frequency by 1 - (omega a)^2 / 12,
# never with the other sign: 2.5 % and 0.8 % at 20 steps per period. An implicit Euler step of the solid would turn the
# phase of the heat by omega a / 2 instead (first order).
#
# Solid. C Theta' = -K Theta + n' q_s + P^T int phi q_b, q_b = G (T^4 - T_s^4) / (4 T0^3) the heat from the film
# (heating.py, T_s = T0 + P Theta at the middle of the step): the same number leaves the film and enters the solid.
# With m = mean of both ends:
#   R = C (Theta1 - Theta0) + a (K Theta_m - n' q_s - P^T load(q_b)) = 0
# is solved together with theta1 of every point: theta1 is eliminated (d theta1 = -(miss - a g_s dTheta / 2) / slope,
# g_m, g_s: slopes of q_b), what is left is
#   [C + a K / 2 + (a / 2) P^T M(g_s (1 - a g_m r / slope)) P] dTheta = -R - a P^T load(g_m r miss / slope),
#   r = dT_m / dtheta1.
# A plain exchange of heat film -> solid -> film would diverge: a film holds more heat than a micrometre of cold glass.
# One temperature: a number, new in every round. A heat physics: one factor per step length, taken again when the
# rounds shrink too slowly. A stiff solid rings after a sudden start of the light (its fast parts change sign every
# step); the film feels Theta_m only, where that cancels.
#
# The Newton matrix of the film (nonlinear.py) does not know the light nor the solid: that slows the rounds by about
# (omega a / 2)^2 x 2 |d omega| / omega, d omega the shift of the wave by the light, and changes no result.
#
# Flow. Vortices and currents: v0 of the moment is in the film equations of every step (nonlinear.py), vortices ride on
# the film as light and heat move it (vortex_drift.FilmNow) and leave their friction heat in it. The film at rest, from
# which s counts, has the dent P = rho_s v0^2 / 2 of the first arrangement in it, so nothing is counted twice; the film
# equations keep that dent where it was. Its way with moving vortices is in s alone, as the slow film has it
# (FlowShift): with F y = w - (its mean by area), F the restoring forces of the film, a pressure P moves the resonance by
#   s = -y . int P N dA,   and P = rho_s v0^2 / 2 by   s_v = -dE/de of the flow energy E at the thickness d + e y,
# which has the cores right (hollow, a0). A vortex that moves with u_i adds P = -rho u_i . v0i, from
# the phase of its flow that moves along (Bernoulli's equation beside a moving vortex), with its images:
#   s_u = -sum_i kappa n_i D_i (z x u_i) . grad zeta(x_i),   int D grad zeta . grad N dA = int rho y N dA for every N.
# Of order (v0 / c3)^2. Waves are too fast for that dent (their part in u_i is left out), and that it moves makes no
# waves here. hbar n s_v is also the energy of the vortex in the light.
#
# What the heating changes: the film has its temperature in entropy, heat capacity, evaporation and superfluid share
# (heating.py). C, K and the law of G stay those at T0, density and surface tension of helium too.
#
# Expected. H(omega), shift of the resonance per photon, is that of the linear film with its solid (light_heating.py).
# The steady light moves the resonance by s* = n(s*) H(0) (smallest root; with evaporation it drifts slowly instead,
# which is told and not estimated); a wave of the film alone is a zero of 1 / H, in the light it is 1 / H = n* chi. Im
# 1 / H = 0 on the real axis is the onset, quantum_seam.oscillation_in_prompt_light the steady height.
import math
import warnings

import numpy as np

from ...core.constants import HBAR
from ...core.model_check import model_check_of
from ...model.definition_quantum import noticed_heating
from ..acoustics.signals import Signal
from ..heat.harmonic_heat import LumpedSolid
from .heating import _NOTHING, _SETTLED, SolvedHeat
from .laws import CIRCULATION_QUANTUM
from .nonlinear import STEPS_PER_PERIOD, signal_step
from .vortex_flow import turned

AT_ONCE = 20.0                 # linewidth [Hz] / fastest frequency of the run from which light follows at once
RAMP_STEPS = 20                # steps in rise_time, and in fall_time
_TWO_PI = 2.0 * math.pi
_SOLVED = 1e-12                # error left in theta and Theta / the largest of them
_REFRESH = 0.1                 # rounds that shrink less than this ask for a new factor of the solid
_LOST, _STUCK = 0.9, 0.3       # rounds that shrink less: no convergence; at a correction below _LEAST: roundoff
_LEAST = 1e-10
_ROUNDS = 60
_EXPECTED_POINTS = 5000        # film points up to which the linear film is asked what to expect
_EXPECTED_WAVES = 4            # it looks at
_ROOT_STEPS = 40
_DARK = 1e-6                   # pull of a wave / the largest up to which light does not see it
_SLOW = 1e-3                   # frequency / the slowest wave at which H stands for H(0): after some 1000 periods
_SAME_WAVE = 0.2               # x its frequency: further off the root is another wave
_TRIED = 1e-2                  # largest relative change of the thickness from which FlowShift takes its slope
FLOW_SERIES = ('vortex_shift', 'Hz')
SERIES = (('photon_number', '1'), ('resonance_shift', 'Hz'), ('absorbed_power', 'W'), ('solid_heating', 'K'))


def mean_photons(first, change) -> float:
    """Mean of 1 / (1 + x^2) along x = first .. first + change."""
    across = 1.0 + first * (first + change)
    return math.atan2(change, across) / change if change else 1.0 / across


class LaserPower:
    """P(t) of the header: 0 before `start` [s], up in `rise` [s] as sin^2, times 1 + modulation sin(2 pi frequency (t -
    start)) (frequency None: constant); from `end` [s] on (None: never) down to 0 in `fall` [s] as cos^2."""

    def __init__(self, start=0.0, rise=0.0, modulation=0.0, frequency=None, end=None, fall=0.0):
        self.start, self.rise = float(start), float(rise)
        self.end, self.fall = math.inf if end is None else float(end), float(fall)
        text = pulse_text(self.start, self.rise, end, self.fall)
        if text:
            raise ValueError(f'laser power in time: {text}')
        if not (self.start >= 0.0 and self.rise >= 0.0 and 0.0 <= modulation <= 1.0):
            raise ValueError('laser power in time: start and rise must be >= 0, the modulation between 0 and 1, got '
                             f'{start!r} s, {rise!r} s, {modulation!r}')
        if modulation and frequency is None:
            raise ValueError('laser power in time: a modulation needs its frequency')
        self._signal = Signal('sine', float(modulation), float(frequency)) if modulation else None

    @property
    def constant(self) -> bool:
        return not (self.start or self.rise or self._signal or self.end < math.inf)

    @property
    def longest_step(self) -> float:
        """[s] a step that still follows it."""
        return min(*(ramp / RAMP_STEPS if ramp else math.inf for ramp in (self.rise, self.fall)),
                   math.inf if self._signal is None else signal_step(self._signal))

    def __call__(self, time):
        """P at times [s]."""
        since = np.asarray(time, dtype=np.float64) - self.start
        power = (since >= 0.0) * 1.0
        if self.rise:
            power = np.sin(0.5 * math.pi * np.clip(since / self.rise, 0.0, 1.0)) ** 2
        if self.end < math.inf:
            over = np.asarray(time, dtype=np.float64) - self.end
            falling = np.cos(0.5 * math.pi * np.clip(over / self.fall, 0.0, 1.0)) ** 2 if self.fall else 1.0
            power = power * falling * (over < self.fall)
        return power if self._signal is None else power * (1.0 + self._signal.value(since))

    def mean(self, time, span) -> float:
        """Over [time, time + span]: Gauss points on both sides of the ends of the rise and of the fall."""
        if self.constant:
            return 1.0
        ends = sorted({time, time + span, *(moment for moment in (self.start, self.start + self.rise, self.end,
                                                                   self.end + self.fall)
                                            if time < moment < time + span)})
        nodes, weights = np.polynomial.legendre.leggauss(4)
        return float(sum((last - first) * (0.5 * weights @ self(0.5 * (first + last) + 0.5 * (last - first) * nodes))
                         for first, last in zip(ends[:-1], ends[1:]))) / span


class FlowShift:
    """Shift [rad/s] of the resonance by the dent that vortices and currents make in the film (header "Flow"). pull
    (n_dofs,): load of the shift by a change of the thickness."""

    def __init__(self, solver, pull):
        import scipy.sparse
        from ...solvers.sparse_direct import SparseDirectSolver
        self.vortices, helium = solver.vortices, solver.helium
        self.vortices._require_flow()
        space, thickness = self.vortices.edges.space, self.vortices._rest_thickness
        areas, linear = np.asarray(space.mass() @ np.ones(space.n_dofs)), SparseDirectSolver(backend='cpu')
        parts = [space.component_of_dof == part for part in range(space.n_components)]
        kept = scipy.sparse.csr_matrix([areas * part for part in parts if not (part & space.held).any()])
        free = np.concatenate([~space.held, np.ones(kept.shape[0], dtype=bool)])
        matrix = scipy.sparse.bmat([[solver.new_film(terms=False).restoring_matrix, kept.T], [kept, None]],
                                   format='csr')[free][:, free]
        found = np.zeros(len(free))
        found[free] = linear.factorize_host(matrix, real=True).solve_host(
            np.concatenate([pull, np.zeros(kept.shape[0])])[free])
        answer = found[:space.n_dofs]                                                                           # y
        self._size = _TRIED * float(thickness.min()) / float(np.abs(answer).max())

        def mobile(height):
            return helium.density * np.asarray(helium.superfluid_fraction(height)) * height
        self._flows = [self.vortices._new_flow(mobile(thickness + side * self._size * answer)) for side in (1.0, -1.0)]
        local, dofs = space.values_at_quadrature(thickness), np.arange(space.n_dofs)
        load = helium.density * space.load(space.values_at_quadrature(answer))
        first = np.array([dofs[part][0] for part in parts])                    # zeta is known up to a constant
        inside = np.setdiff1d(dofs, first)
        self._zeta = np.zeros(space.n_dofs)
        stiffness = space.stiffness(mobile(local))[inside][:, inside].tocsr()
        self._zeta[inside] = linear.factorize_host(stiffness, real=True, symmetric=True).solve_host(load[inside])

    def __call__(self, present) -> float:
        """Of a VortexArray."""
        motion, flow = self.vortices.motion, self.vortices.flow
        more, less = (present.solve(own).energy(motion.core_radius) for own in self._flows)
        shift = (less - more) / (2.0 * self._size)
        if len(present):
            now = motion.at_rest(present, flow)
            slope = flow.slope_at(self._zeta, now.solution.elements, now.solution.reference)
            shift -= CIRCULATION_QUANTUM * float((present.quanta * now.mass
                                                  * (turned(now.velocity) * slope).sum(axis=1)).sum())
        return shift


class LightInTime:
    """The light of a light_drive in a run in time (header). drive: light_heating.LightDrive (photon_number at
    `detuning` from the film at rest without light), heating: function that gives the LightHeating, power: LaserPower.
    The stepper calls build once, begin at the start, prepare and photons_for in a step, book for one it takes."""

    def __init__(self, drive, heating, power):
        self.drive, self._heating, self.power = drive, heating, power
        self.notes, self.warnings = [], []
        self.times, self.rows = [], []
        self.photons = 0.0                     # n' of the last iterate
        self.shift = 0.0                       # [rad/s] now
        self.absorbed = 0.0                    # [J] in the whole body since the start
        self.heat = None                       # LightHeat, None without a film temperature
        self._origin = self._rest = self._flow = None
        self._offset = self.flow_shift = self._dented = 0.0         # [rad/s]: without waves, of the moved dent, its start

    @property
    def label(self) -> str:
        return self.drive.label

    @property
    def heats(self) -> bool:
        return self._heating().heats

    # ---- start ----
    def build(self, stepper) -> None:
        """The light on this film, with every refusal."""
        solver, heating, drive = stepper.solver, self._heating(), self.drive
        heating.refuse(solver)
        if solver.corner_helium() is not None:
            raise ValueError(f'{self.label}: the light on helium in inner corners is not known here: leave '
                             'corner_helium out')
        if stepper.wall is not None and stepper.wall.shift is None:
            raise ValueError(f'{self.label}: {WALL_IN_LIGHT}')
        if heating.turned:
            raise ValueError(f'{self.label}: {TURNED_LIGHT}')
        if heating.heats and heating.rest is not None:
            raise ValueError(f'{heating.label}: {RESTS_COLD}')
        coupling = heating.coupling
        if coupling.typed_light is None:
            raise ValueError(f'{self.label}: {NO_LIGHT_MODEL}')
        from .optomechanics import film_samples
        optical, density = coupling.typed_light, solver.helium.density
        samples = film_samples(solver, optical, coupling.optical_mode, coupling.eps_helium, coupling.eps_ambient)
        self.light = light = heating.light(solver, optical, samples)
        self.solver, self.space, self.kappa = solver, stepper.space, samples.kappa
        self.detuning = drive.detuning * self.kappa
        self.peak = drive.photon_number * (1.0 + (2.0 * drive.detuning) ** 2)
        from .optics import optical_chemical_potential
        self.potential = optical_chemical_potential(samples, density, photon_number=1.0)    # (m, q): the film's points
        if self.potential.shape != self.space.weights.shape:
            raise ValueError(f'{self.label}: light on {self.potential.shape} points of a film of '
                             f'{self.space.weights.shape}')
        self.power_per_photon = HBAR * samples.omega * light.rate                             # [W], whole body
        self.film_heat = 0.0                   # [W/m^2] per photon that the film takes at once
        if light.film_heat.any():
            from .absorbed_light import absorbed_light
            absorbed = absorbed_light(optical, coupling.optical_mode, heating.surface_share, heating.absorption_rate,
                                      samples=samples)
            self.film_heat = self.power_per_photon * absorbed.surface / self.space.weights
        self.solid = light.solid
        self._check_speed(stepper)
        if solver.vortices is not None and solver.vortices.motion is not None:
            self._flow = FlowShift(solver, light.pull)
        self.notes = [*(text for level, text in light.messages if level != 'warning'), light.source_text]
        if stepper.wall is not None and heating.heats:
            self.notes.append('the heat acts on the film alone: that it expands the vibrating solid is left out')
        self.warnings = [text for level, text in light.messages if level == 'warning']

    def _check_speed(self, stepper) -> None:
        """Refuse where the light would lag behind the fastest wave that the run follows (header)."""
        automatic, step = stepper.automatic_step(), stepper.longest_step()
        fastest = 1.0 / (STEPS_PER_PERIOD * max(automatic, step))
        linewidth = self.kappa / _TWO_PI
        text = slow_light_text(linewidth, fastest)
        if text:
            model_check_of(getattr(self.solver, 'domain', None)).refuse(f'{self.label}: {text}', SLOW_LIGHT)

    def begin(self, rest) -> None:
        self._origin, self._rest, self._offset = rest.thickness, None, 0.0
        self.times, self.rows = [], []
        self.photons = self.absorbed = self.flow_shift = 0.0
        self._follow(rest)

    def _follow(self, rest) -> None:
        """The film at rest and the flow of the moment: where the resonance is without waves."""
        if rest is self._rest:
            return
        known, self._rest = self._rest, rest
        still = float(self.light.pull @ (rest.thickness - self._origin))
        if self._flow is not None:
            present = self._flow.vortices.present
            if known is None or known.profile is not rest.profile:                  # this one has their dent in it
                self._dented = self._flow(present)
            self.flow_shift = self._flow(present) - self._dented
        self._offset = still + self.flow_shift

    # ---- a step ----
    def prepare(self, time, span, rest) -> None:
        self._follow(rest)
        self._strength = self.peak * self.power.mean(time, span)

    def photons_for(self, eta, delta, wall=0.0, wall_change=0.0) -> float:
        """n' of a step from eta to eta + delta [m] (n_dofs,); wall, wall_change: shift [rad/s] by a moving solid and
        its change in the step."""
        half = 0.5 * self.kappa
        first = (self._offset + float(self.light.pull @ eta) + wall - self.detuning) / half
        self.photons = self._strength * mean_photons(first, (float(self.light.pull @ delta) + wall_change) / half)
        return self.photons

    def push_per_shift(self) -> float:
        """[J s] of a step: this times d(shift) / d(amplitude) is the force of the light against that amplitude."""
        return HBAR * self.photons / self.light.mirror_factor

    def book(self, span) -> None:
        self.absorbed += span * self.power_per_photon * self.photons

    # ---- what the user sees ----
    def now(self, eta, time, wall=0.0) -> tuple:
        """SERIES at a time."""
        self.shift = self._offset + float(self.light.pull @ eta) + wall
        photons = self.peak * float(self.power(time)) / (1.0 + ((self.shift - self.detuning) / (0.5 * self.kappa)) ** 2)
        warmest = 0.0 if self.heat is None or self.heat.solid is None else float(self.heat.solid_rise.max())
        found = photons, self.shift / _TWO_PI, photons * self.power_per_photon, warmest
        return found if self._flow is None else (*found, self.flow_shift / _TWO_PI)

    def sample(self, stepper, time) -> None:
        """A record of the stepper."""
        self.times.append(time)
        by_wall = () if stepper.wall is None else (float(stepper.wall.pull @ stepper.wall.amplitude),)
        self.rows.append(self.now(stepper.thickness_change, time, *by_wall))
        self._watch()

    def _watch(self) -> None:
        """A run warning once film or solid is noticeably warmer than the setting."""
        if self.heat is None:
            return
        start, warmest = self.heat.start, max(float(self.heat.change(None, None, None).max()), self.rows[-1][3])
        if warmest > noticed_heating(start):
            self.solver.warn_once('light in time', (
                f'{self.label}: the light warms film or solid by more than {noticed_heating(start):.2g} K, first at '
                f't = {self.times[-1]:.3g} s. The film follows its temperature, but the heat capacity and conductance '
                f'of the solid, substrate_conductance, density and surface tension stay those at {start:.4g} K. Take '
                'less light, or raise the setting temperature by about the mean heating'))

    def scalars(self) -> dict:
        return dict(zip((name for name, _ in SERIES), self.rows[-1])) if self.rows else {}

    def result(self) -> dict:
        """'xy' result vs time [s]."""
        columns, named = np.array(self.rows).T, SERIES if self._flow is None else (*SERIES, FLOW_SERIES)
        return {'kind': 'xy', 'x': np.array(self.times), 'x_label': 'Time', 'x_unit': 's', 'y_label': 'light',
                'y_labels': {'1': 'photons', 'Hz': 'shift of the resonance'},
                'series': {name: column for (name, _), column in zip(named, columns)}, 'series_units': dict(named),
                'photon_number': self.drive.photon_number, 'detuning_linewidths': self.drive.detuning,
                'warnings': list(self.warnings), 'notes': [*self.notes, IN_THE_RUN if self.heats else NO_HEAT]}

    def state(self):
        return (self._origin, self._offset, self._rest, self.absorbed, self.photons, self.flow_shift, self._dented)

    def restore(self, state) -> None:
        (self._origin, self._offset, self._rest, self.absorbed, self.photons, self.flow_shift, self._dented) = state

    # ---- what to expect ----
    def expect(self) -> None:
        """Onset and steady height of the oscillation from the linear film into `notes` (header); a film on a surface
        with many points: where to find them."""
        solver = self.solver
        if self.space.n_dofs > _EXPECTED_POINTS or self.space.kind not in ('line', 'outline'):
            self.notes.append('what to expect was not calculated, it would take long here: an optomechanics study of '
                              'the same film has onset_photon_number of every wave')
            return
        try:
            self.notes.append(expected_text(self, solver))
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as error:
            self.notes.append(f'no estimate of what to expect ({error}); an optomechanics study has the onset of every '
                              'wave')


RESTS_COLD = ('a run in time starts from the film at rest without light and warms film and solid step by step, so '
              'steady_photons would count their heat twice: leave it empty. The photons are those of the light_drive; '
              'an optomechanics study with steady_photons has the waves of the warm film')
TURNED_LIGHT = ('a run in time does not know light that runs both ways around the axis: set scattering of the coupling '
                'to forward, or take an optomechanics study')
NO_LIGHT_MODEL = ('this study does not solve light: give the resonance by its numbers, a typed_optical_resonance named '
                  "in 'typed_resonance' of the coupling. An optomechanics study with the light model has them: "
                  'linewidth, and uniform_g_om / (2 pi) as shift_per_thickness')
WALL_IN_LIGHT = ('how far the vibration of the solid shifts the light is not typed: give shift_per_displacement in the '
                 'coupling solid_superfluid_motion (0: not at all, as for an even ring of light on a body that swings '
                 'sideways or tilts)')
SLOW_LIGHT = 'light follows at once in the run, so the damping or growth by its delay is missing'
IN_THE_RUN = ('the steady heating by the light is part of this run: temperature, entropy, heat capacity, evaporation '
              'and superfluid share of the film follow it. The solid, substrate_conductance, density and surface '
              'tension stay as at the temperature of the setting')
NO_HEAT = ('no light turns into heat (absorption_rate 0): light that follows at once then only shifts the frequencies, '
           'it can neither damp a wave nor let it grow')


def pulse_text(start, rise, end, fall) -> str:
    """What is wrong with a laser that is on from `start` to `end` [s] (None: for ever); '' where nothing is."""
    if end is None:
        return 'fall_time needs switch_off, the time at which the laser starts to go off' if fall else ''
    if not (fall >= 0.0 and end > start and end >= start + rise):
        return (f'it goes off at switch_off {end:.4g} s (fall_time {fall:.4g} s, >= 0), before it is fully on at '
                f'switch_on + rise_time = {start + rise:.4g} s')
    return ''


def slow_light_text(linewidth, fastest) -> str:
    """Why light of this linewidth [Hz] does not follow waves of `fastest` [Hz] at once; '' where it does."""
    if linewidth >= AT_ONCE * fastest:
        return ''
    return (f'the run follows waves up to about {fastest:.3g} Hz (20 steps per period), faster than 1/{AT_ONCE:.0f} of '
            f'the linewidth of the light, {linewidth:.3g} Hz: light would lag behind them, but a run in time lets it '
            'follow at once. If only slower waves matter, type time_step = 1/40 of the period of the wave of interest; '
            'else use a frequency_response study, which knows the delay')


# ---- film and solid ----
class LightHeat(SolvedHeat):
    """heating.SolvedHeat with the heat of the light and a solid that warms (header). light: LightInTime."""

    def __init__(self, solver, space, power, gas, conductance, light):
        super().__init__(solver, space, power, gas, conductance)
        self.light, self.solid = light, light.solid
        light.heat = self
        self._cold = 0.0                       # P Theta_m [K] at the quadrature points
        self.solid_absorbed = self.solid_stored = self.solid_sink = self.solid_turned = 0.0            # [J], drawn part
        self.solid_rise = None                 # Theta [K]
        if self.solid is None:
            return
        self.solid_rise = np.zeros(self.solid.size)
        self._transfer = light.light.transfer.tocsr()
        self._back = self._transfer.T.tocsr()
        self._solid_load = light.power_per_photon * light.light.solid_heat                             # [W] per photon
        factor = light.light.mirror_factor
        film_part = float(np.sum(space.weights * light.film_heat)) if np.ndim(light.film_heat) else 0.0
        self._solid_power = light.power_per_photon / factor - film_part         # with what held places take
        self._solid_rate = np.zeros(self.solid.size)
        self._kept = None                      # (step length, factor) of a heat physics
        self._linear = None

    @property
    def names(self) -> str:
        return ' and '.join((*map(repr, self.power.changes), self.light.label))

    remedy = ('Take less light (photon_number, absorption_rate), or give the heat a better way out: '
              'substrate_conductance, solid_conductance, evaporation')

    # ---- one step ----
    def prepare(self, time, span):
        self._time, self._span = time, span
        self._signals = self.power.mean(self.solver, self.space, time, span) if self.power.changes else 0.0
        return self._share(self._theta)

    def begin(self, thickness, converted) -> None:
        self._power = self._signals
        super().begin(thickness, converted)
        self._others = self._heat              # what heats the film beside the light
        if self.solid is not None:
            self._solid_guess = self.solid_rise + self._span * self._solid_rate

    def _loss(self, mean) -> tuple:
        if self.solid is None:
            return super()._loss(mean)
        warm, cold, start = self.start + mean, self.start + self._cold, self.start
        return (self.conductance * (mean - self._cold) * (warm + cold) * (warm ** 2 + cold ** 2) / (4.0 * start ** 3),
                self.conductance * (warm / start) ** 3)

    def _settle(self, thickness, change) -> tuple:
        lit = self.light.photons * self.light.film_heat
        self._power, self._heat = self._signals + lit, self._others + lit
        if self.solid is None:
            return super()._settle(thickness, change)
        space, span, solid, start = self.space, self._span, self.solid, self.start
        theta, end = self._guess, self._solid_guess
        lumped, last, rate, fresh = isinstance(solid, LumpedSolid), math.inf, math.inf, False
        given = self.light.photons * self._solid_load
        for count in range(_ROUNDS):
            middle = 0.5 * (self.solid_rise + end)
            self._cold = space.values_at_quadrature(self._transfer @ middle)
            with np.errstate(over='ignore', invalid='ignore'):
                point = self._balance(theta, thickness, change)
                slope, missing = point['slope'], point['miss']
                by_theta = self.conductance * ((start + point['mean']) / start) ** 3 * point['mean_slope']
                by_cold = self.conductance * (np.maximum(start + self._cold, 0.0) / start) ** 3
                rest = (solid.capacity @ (end - self.solid_rise)
                        + span * (solid.stiffness @ middle - given - self._back @ space.load(point['loss'])))
                rest += span * (self._back @ space.load(by_theta * missing / slope))
                stiffness = by_cold * (1.0 - span * by_theta / slope)
            if not (np.isfinite(rest).all() and np.isfinite(stiffness).all()):
                break
            if not lumped and (self._kept is None or abs(self._kept[0] - span) > 1e-9 * span
                               or rate > _REFRESH and not fresh and count > 1):
                self._factorize(stiffness, span)
                fresh = True
            step = -rest / (solid.capacity[0, 0] + 0.5 * span * (solid.stiffness[0, 0] + float(
                np.sum(space.weights * stiffness)))) if lumped else -self._kept[1].solve_host(rest)
            here = space.values_at_quadrature(self._transfer @ step)
            change_theta = -(missing - 0.5 * span * by_cold * here) / slope
            size = max(float(np.abs(change_theta).max()), float(np.abs(step).max()))
            scale = max(float(np.abs(theta).max()), float(np.abs(end).max()))
            if not math.isfinite(size):
                break
            rate = size / last if last < math.inf and last > 0.0 else rate
            theta, end = np.clip(theta + change_theta, self._least, self._most), np.maximum(end + step, self._least)
            if (size <= _SOLVED * scale + _NOTHING or lumped and size <= _SETTLED * scale       # Newton: squared next
                    or rate < _LOST and size * rate <= 0.1 * _SOLVED * scale
                    or rate > _STUCK and size <= _LEAST * scale):                             # roundoff
                self._solid_end = self._solid_guess = end
                self._cold = space.values_at_quadrature(self._transfer @ (0.5 * (self.solid_rise + end)))
                return theta, self._balance(theta, thickness, change)
            last = size
        self._kept = None
        raise RuntimeError('the temperatures of film and solid do not converge')

    def _factorize(self, stiffness, span) -> None:
        if self._linear is None:
            from ...solvers.sparse_direct import SparseDirectSolver
            self._linear = SparseDirectSolver('auto', label=lambda: f'{self.light.label} (heat of the solid in time)',
                                              backend='cpu')
        boundary = self._back @ self.space.mass(stiffness) @ self._transfer
        matrix = (self.solid.capacity + 0.5 * span * (self.solid.stiffness + boundary)).tocsr()
        previous = None if self._kept is None else self._kept[1]
        self._kept = span, self._linear.factorize_host(matrix, real=True, symmetric=True, previous=previous)
        self.solver.counters['solid_factorizations'] = self.solver.counters.get('solid_factorizations', 0) + 1

    def book(self, reaction, thickness, change, weights) -> float:
        taken = super().book(reaction, thickness, change, weights)
        if self.solid is None:
            return taken
        span, solid, risen = self._span, self.solid, self._solid_end - self.solid_rise
        middle, photons = 0.5 * (self._solid_end + self.solid_rise), self.light.photons
        from_film, loss = float((weights * self._point['loss']).sum()), self._point['loss']
        absorbed, stored = span * photons * self._solid_power, float(solid.content @ risen)
        # held places: what goes into them directly, and through the elements beside them (HarmonicSolid.balance)
        passed = span * (photons * float(self._solid_load.sum()) + float((self._back @ self.space.load(loss)).sum()))
        into_held = absorbed + from_film - passed - (stored - float((solid.capacity @ risen).sum()))
        self.solid_absorbed += absorbed
        self.solid_stored += stored
        self.solid_sink += span * float((solid.stiffness @ middle).sum()) + into_held
        self.solid_turned += abs(absorbed) + abs(from_film) + abs(stored)
        self._solid_rate, self.solid_rise = risen / span, self._solid_end
        return taken

    # ---- ledgers ----
    def conservation_records(self) -> list:
        """The heat of the solid: absorbed + from the film = stored + sink."""
        if self.solid is None or not self.solid_turned > 0.0:
            return []
        terms = {'absorbed': self.solid_absorbed, 'from_film': self.to_solid, 'stored': -self.solid_stored,
                 'sink': -self.solid_sink}
        return [{'check': 'solid_heat_balance', 'terms': terms,
                 'residual': abs(sum(terms.values())) / self.solid_turned}]

    def state(self):
        mine = None if self.solid is None else (self.solid_rise, self._solid_rate, self.solid_absorbed,
                                                self.solid_stored, self.solid_sink, self.solid_turned)
        return super().state(), mine

    def restore(self, state) -> None:
        super().restore(state[0])
        if state[1] is not None:
            (self.solid_rise, self._solid_rate, self.solid_absorbed, self.solid_stored, self.solid_sink,
             self.solid_turned) = state[1]


# ---- what the linear film expects ----
class ShiftPerPhoton:
    """H(omega) [rad/s] of the linear film with its solid (header), exp(+j omega t), complex omega allowed."""

    def __init__(self, light, solver):
        from ...solvers.sparse_direct import SparseDirectSolver
        heating = light._heating()
        self.light = light.light
        heating._warm = heating.warms_solid(solver)            # as LightHeating.settled: for this film alone
        try:
            with solver.film_heat.aside():
                self.film = solver.new_film()
                self._sources = self.light.photon_sources(solver.film_heat.heat)
        finally:
            heating._warm = False
        self._linear, self._factor, self._found = SparseDirectSolver(backend='cpu'), None, {}

    def _solve(self, omega) -> tuple:
        """(H, largest thickness change per photon [m])."""
        from ...solvers.arpack_shift_invert import pattern_combination
        omega = complex(omega)
        if omega not in self._found:
            system = self.film.system
            matrix = pattern_combination((system.stiffness, system.capacity), (1.0, -omega))
            self._factor = self._linear.factorize_host(matrix, previous=self._factor)
            eta = system.to_fields(self._factor.solve_host(system.right_hand_side(self._sources)))['eta']
            self._found[omega] = complex(self.light.pull @ eta), float(np.abs(eta).max())
        return self._found[omega]

    def __call__(self, omega) -> complex:
        return self._solve(omega)[0]

    def height(self, omega) -> float:
        """[m] of the wave per rad/s of the shift."""
        shift, height = self._solve(omega)
        return height / abs(shift)


def _root(function, first, second):
    """Zero of a nearly linear function by secants."""
    before, now = function(first), function(second)
    for _ in range(_ROOT_STEPS):
        if now == before:
            return second
        step = now * (second - first) / (now - before)
        first, before, second = second, now, second - step
        if abs(step) <= 1e-10 * abs(second):
            return second
        now = function(second)
    raise RuntimeError('the frequency of a wave in the light did not settle')


def steady_shift(lasting, peak, kappa, detuning) -> float:
    """[rad/s] s of least size with s = lasting x peak / (1 + ((detuning - s) / (kappa / 2))^2)."""
    half = 0.5 * kappa
    roots = np.roots([1.0, -2.0 * detuning, half ** 2 + detuning ** 2, -lasting * peak * half ** 2])
    return float(min(roots[np.abs(roots.imag) <= 1e-9 * (np.abs(roots) + 1e-9 * half)].real, key=abs))


def expected(light, solver) -> dict:
    """What a constant light does in the end (header): 'shift' s* [Hz], 'evaporates' (then s* is 0), 'photons' n*,
    'detuning' [linewidths] there, and of the wave that needs the fewest photons 'frequency' [Hz], 'onset' (inf: none
    grows), 'growth' [1/s] at first, with 'amplitude' [Hz] of the resonance, 'height' [m] of the wave and
    'mean_photons' of the steady oscillation (0: none; 'no_amplitude': why it was not found). {}: no wave to look at."""
    from ...model.quantum_seam import oscillation_in_prompt_light
    from .modes import solve_film_modes
    response, kappa = ShiftPerPhoton(light, solver), light.kappa
    target = solver.target_frequency or solve_film_modes(solver.new_film(terms=False), 0.0, 1).modes[0].frequency
    with solver.film_heat.aside(), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)                # of waves it may miss: this is a hint, no table
        modes = solve_film_modes(solver.new_film(), target, _EXPECTED_WAVES).modes                 # the solid at T0
    modes = [mode for mode in modes if mode.omega.real > 2.0 * mode.omega.imag]
    if not modes or not light.heats:
        return {}
    evaporates = solver.film_heat.vapour is not None           # that moves the resonance slowly: told, not estimated
    lasting = 0.0 if evaporates else response(_SLOW * min(mode.omega.real for mode in modes)).real
    shift = steady_shift(lasting, light.peak, kappa, light.detuning)
    detuning = light.detuning - shift
    photons = light.peak / (1.0 + (2.0 * detuning / kappa) ** 2)
    slope = 2.0 * detuning / ((0.5 * kappa) ** 2 + detuning ** 2)                             # chi of light at once
    found = {'shift': shift / _TWO_PI, 'evaporates': evaporates, 'photons': photons, 'detuning': detuning / kappa,
             'onset': math.inf, 'frequency': 0.0, 'amplitude': 0.0, 'height': 0.0, 'mean_photons': photons,
             'growth': 0.0}
    seen = [abs(mode.eta @ light.light.pull) / np.abs(mode.eta).max() for mode in modes]
    start = None
    for mode, visible in zip(modes, seen):
        if visible <= _DARK * max(seen) or slope == 0.0:
            continue
        free = _root(lambda value: 1.0 / response(value), mode.omega, mode.omega * (1.0 + 1e-6))
        omega = free.real
        crossing = _root(lambda value: (1.0 / response(value)).imag, omega, omega * (1.0 + 1e-6))
        onset = (1.0 / response(crossing)).real / slope
        if abs(free - mode.omega) < _SAME_WAVE * omega and abs(crossing - omega) < _SAME_WAVE * omega and (
                0.0 < onset < found['onset']):
            found.update(onset=onset, frequency=crossing / _TWO_PI)
            start = crossing
    if start is None or photons <= found['onset']:
        return found
    grown = _root(lambda value: 1.0 / response(value) - photons * slope, complex(start), complex(start) * (1.0 + 1e-6))
    found.update(growth=-grown.imag, frequency=grown.real / _TWO_PI)
    if grown.imag < 0.0:
        try:
            amplitude, omega, mean = oscillation_in_prompt_light(response, kappa, detuning, photons, grown, lasting)
        except RuntimeError as error:                      # far above the onset
            found['no_amplitude'] = str(error)
            return found
        found.update(amplitude=amplitude / _TWO_PI, height=amplitude * response.height(omega), mean_photons=mean,
                     frequency=omega / _TWO_PI)
    return found


def expected_text(light, solver) -> str:
    """`expected` as a note."""
    found = expected(light, solver)
    if not found:
        return ('expected: no wave grows by itself' + ('' if light.heats else ', nothing lags behind the film'))
    text = 'expected of the linear film with this laser at constant power: '
    if found['evaporates']:
        text += (f"with the {found['photons']:.4g} photons at {found['detuning']:.3g} linewidths (evaporation of the "
                 'warm film slowly moves the resonance besides, which is not estimated)')
    else:
        text += (f"the steady light moves the resonance by {found['shift']:.3g} Hz, which leaves "
                 f"{found['photons']:.4g} photons at a detuning of {found['detuning']:.3g} linewidths")
    if not math.isfinite(found['onset']):
        return text + '; no wave near target_frequency grows by itself before light changes its frequency by a fifth'
    text += f"; the wave at {found['frequency']:.5g} Hz grows by itself from {found['onset']:.4g} photons on"
    if 'no_amplitude' in found:
        return text + f", first by {found['growth']:.3g} 1/s; its steady swing is not known ({found['no_amplitude']})"
    if not found['amplitude']:
        return text + ': it is damped here'
    return text + (f", first by {found['growth']:.3g} 1/s, until the resonance swings by "
                   f"+-{found['amplitude']:.4g} Hz and the film by +-{found['height']:.3g} m, with "
                   f"{found['mean_photons']:.4g} photons on average (waves of small height; the run also has what "
                   'steep waves and the warmer film change)')
