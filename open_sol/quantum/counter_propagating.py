"""Light scattered backwards by running waves, from plain numbers (host numpy): CounterPropagatingLight, the two light
waves of one ring resonance, pumped in one direction or both, with the sound waves that turn them around: optical
damping, occupations, sidebands, spectra of the light leaving in each direction and the threshold of
self-oscillation."""
# Two light waves of one resonance, a_+ ("forward", the way of the laser) and a_- ("backward"), and sound waves with
# twice their number of crests around the ring, b with the forward light, b' against it. In the frame of the laser
# (package conventions of gaussian.py, Delta = w_L - w_c, red < 0), J the scattering by a fixed roughness, g the
# vacuum rate:
#   H = -Delta (a_+^+ a_+ + a_-^+ a_-) + Om b^+ b + Om' b'^+ b'
#       + [J a_+^+ a_- + a_+^+ a_- (g b + g' b'^+) + h.c.]
# (the momentum around the ring allows no other terms). The phases of g, g' are phases of b, b'; that of J shifts the
# relative phase of a_+ and a_-, which matters only with light from both sides: J and a backward power exclude each
# other.
#
# Steady state, chi_0 = 1 / (kappa / 2 - i Delta), s = sqrt(kappa_in P / (hbar w_L)),
# D = sum g^2 / (Om - i Gamma / 2) + sum g'^2 / (Om' + i Gamma' / 2):
#   al_+ = chi_0 (s_+ - i (J + S) al_-),   al_- = chi_0 (s_- - i (J + S^*) al_+),   S = -D al_+ al_-^*
# S is the resting grating that both light waves press into the wave medium, a shift -D |al_other|^2 of each of them,
# absent with one pump and J = 0. It is found by iteration; it is small at powers near the threshold of one pump
# (D n ~ kappa / 2 Q).
#
# Linearised, a wave b with the light: da_+ ~ -i g al_- b, da_- ~ -i g al_+ b^+; b' against it: da_+ ~ -i g' al_- b'^+,
# da_- ~ -i g' al_+ b'. With R(W) the 2 x 2 optical resolvent and e(W) = g R(W) source, source = (0, al_+) at the
# lower (red, W = -Om) and (al_-, 0) at the upper sideband (blue, W = +Om) of b, exchanged for b':
#   photons leaving in direction c through a port:  kappa_port int |e_c(W)|^2 N(W) dW / 2 pi [1/s], exactly (the light
#   enters in vacuum), N the spectrum of <b b^+> red, <b^+ b> blue with all it does with the light: an integral that
#   `_line_photons` takes from the covariance (first order: kappa_port |e_c|^2 (n + 1) and kappa_port |e_c|^2 n; one
#   pump, J = 0 and one wave: Gamma |n - n_th| kappa_port / kappa, whose difference loses the digits of a weak drive),
#   optical damping Gamma_opt = kappa (|e_blue|^2 - |e_red|^2)   (first order in g^2 n / kappa).
# One pump, J = 0, G = g sqrt(n_+): the light amplifies the wave that runs with it (Gamma - A, only a red sideband,
# every red photon leaves a quantum) and damps the one against it (Gamma' + A', only a blue sideband), at every
# detuning:
#   A = G^2 kappa / (kappa^2 / 4 + (Delta - Om)^2),   A' = G'^2 kappa / (kappa^2 / 4 + (Delta + Om')^2),
#   n_b = (Gamma n_th + A) / (Gamma - A),   n_b' = Gamma' n_th' / (Gamma' + A')   (no back-action limit of the cooling),
#   threshold A = Gamma:
#   P = hbar w_L Gamma (kappa^2 / 4 + (Delta - Om)^2) (kappa^2 / 4 + Delta^2) / (g^2 kappa kappa_in).
# The numbers below come from the whole linear system (drift eigenvalues, covariance), only the start of the search for
# the threshold from the first-order formulas.
#
# Uneven rim: a height that varies around the ring turns b into b', + K (b^+ b' + h.c.) for a pair of the same crests.
# Without light the pair runs at the mean of Om and Om' +- sqrt((Om - Om')^2 / 4 + K^2) (Om = Om': two standing
# patterns, 2 K apart). The phase of K is one of g / g'^*, so again the relative phase of a_+ and a_-: free with one
# pump and J = 0, else refused. (With several pairs one free phase is too little: it matters where lines of two pairs
# overlap.) Every sum above holds with the drift that contains K; the light of one wave leaves in two lines, its photons
# are shared by height x width (exact while the lines are apart). K << Om only: K (b b' + h.c.) is left out, a relative
# error K / 2 Om of K.
#
# Baths: b is a complex amplitude, (b + b^+) / sqrt(2) no displacement (that is b + b'^+), so a friction on the
# momentum of one running wave means nothing: every bath is a rotating-wave channel (error 1 / Q), and the output
# commutators hold.
#
# Heat of the absorbed light: laser and scattered light heat in a pattern with the crests of the wave, whose force
# follows the one of the light with the factor zeta (`photothermal`: numbers, sign, noise of the absorption):
#   db/dt += -i G conj(zeta) [A_-^+ + A_3] / sqrt(kappa_abs),
#   db'/dt += -i G' conj(zeta') [A_- + A_3^+] / sqrt(kappa_abs),
# A_- the backward light that the absorption takes out, A_3 the vacuum of the light with three times the crests. zeta at
# the frequency of the wave alone (a rotating wave needs no more). With one laser on a smooth resonance only: else a
# resting pattern heats too, whose zeta at rest is not known. The noise is that of a pattern as strong as the light
# itself; the share of the field along the ring, which weakens the pattern by o < 1, would raise it by 1 / o^2.
#
# Detuning from the resonance as the light holds it: the even shift by the stored light belongs to waves that are not
# here. Left out: the pump lost to the scattered light (`turned_share` tells it), noise of the laser, all above
# threshold.
import cmath
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import HBAR
from ..core.model_check import STRICT
from .gaussian import (GaussianSystem, UnstableSystemError, nonnegative, positive, thermal_input, total_kappa,
                       unique_channels)
from .measures import occupation, symplectic_form, thermal_occupation
from .photothermal import ABSORPTION_CHANNEL, heat_gain, heat_number

FORWARD, BACKWARD = 'forward', 'backward'
DIRECTIONS = (FORWARD, BACKWARD)
RED, BLUE = 'red', 'blue'
SEVERAL_STATES = 0.1          # shift by the resting grating / kappa above which other steady states may exist
WIDEST_SPLIT = 0.1            # 2 K / Om above which the coupling by an uneven rim is no small one (header)
FAINT = 1e-6                  # x the strongest sideband of a wave: weaker ones are not listed
_TWO_PI = 2.0 * math.pi
_GRATING_STEPS, _GRATING_TOLERANCE = 500, 1e-13
_THRESHOLD_STEPS = 80         # doublings of the power in the search for the threshold
_THRESHOLD_TOLERANCE = 1e-10
_LINE_OFFSETS = np.concatenate([[0.0], np.geomspace(1e-2, 1e3, 71)])      # half widths around a line


@dataclass(frozen=True, eq=False)
class RunningWave:
    """One sound wave running around the ring: name, frequency Om / (2 pi) [Hz], quality factor, vacuum scattering rate
    g / (2 pi) [Hz] (header), bath temperature [K], whether it runs with the forward light, and the force of the
    absorbed light / that of the light itself, in phase and delayed (`photothermal`)."""
    name: str
    frequency: float
    quality_factor: float
    rate: float
    temperature: float
    with_light: bool
    heat_in_phase: float = 0.0
    heat_delayed: float = 0.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or self.name in DIRECTIONS:
            raise ValueError(f'a running wave needs a name other than {DIRECTIONS}, got {self.name!r}')
        positive(f"frequency of wave '{self.name}'", self.frequency)
        positive(f"quality_factor of wave '{self.name}'", self.quality_factor)
        nonnegative(f"rate of wave '{self.name}'", self.rate)
        nonnegative(f"temperature of wave '{self.name}'", self.temperature)
        heat_number(self.heat_in_phase, self.heat_delayed)

    @property
    def zeta(self) -> complex:
        """Force of the absorbed light / of the light, exp(+j omega t)."""
        return heat_number(self.heat_in_phase, self.heat_delayed)

    @property
    def omega(self):
        """Om [rad/s]."""
        return _TWO_PI * float(self.frequency)

    @property
    def gamma(self):
        """Om / Q [rad/s] (energy damping rate)."""
        return self.omega / float(self.quality_factor)

    @property
    def rate_angular(self):
        """g [rad/s]."""
        return _TWO_PI * float(self.rate)

    @property
    def n_thermal(self):
        return thermal_occupation(self.omega, self.temperature)


class CounterPropagatingLight:
    """Header. optical_frequency [Hz] of both light waves, channels: DecayChannels of either (linewidths [Hz]), waves:
    RunningWaves; the laser enters by channel `port` with power [W] forwards and backward_power [W] the other way,
    detuning [Hz]; splitting [Hz]: distance of the two peaks that a fixed roughness makes of the resonance (2 J / 2 pi);
    uneven: (name of a wave with the light, of its partner against it, 2 K / 2 pi [Hz]) per pair that the rim couples;
    absorption: name of the channel whose light heats (needed where a wave has a heat force).
    ValueError without a steady state; a system above threshold can be built, `stable` tells it, and its spectra raise
    UnstableSystemError."""

    def __init__(self, optical_frequency, channels, waves, port, power, detuning, backward_power=0.0, splitting=0.0,
                 uneven=(), model_check=STRICT, absorption=ABSORPTION_CHANNEL):
        self.omega_optical = _TWO_PI * positive('optical_frequency', optical_frequency)
        self.channels, self.waves = unique_channels(channels), tuple(waves)
        self.kappa = total_kappa(self.channels)
        names = [wave.name for wave in self.waves]
        if not names or len(set(names)) != len(names):
            raise ValueError(f'the running waves need unique names, got {names}')
        if port not in [channel.name for channel in self.channels]:
            raise ValueError(f'port {port!r} is no channel of the resonance')
        self.port = port
        self.kappa_port = next(channel.kappa for channel in self.channels if channel.name == port)
        positive('linewidth of the port', self.kappa_port)
        self.powers = (positive('power', power), nonnegative('backward_power', backward_power))
        self.delta = _TWO_PI * float(detuning)
        self.scatter = 0.5 * _TWO_PI * nonnegative('splitting', splitting)
        if not math.isfinite(self.delta) or self.omega_optical + self.delta <= 0.0:
            raise ValueError(f'detuning {detuning!r} Hz must be finite and leave a laser frequency > 0')
        if self.scatter and self.powers[1]:
            raise ValueError('light from both sides on a split resonance: the result depends on the phase between the '
                             'two lasers and the roughness, which is not known. Give backward_power or splitting, '
                             'not both')
        self.absorption, self.heated = absorption, any(wave.zeta for wave in self.waves)
        self.kappa_absorption = next((channel.kappa for channel in self.channels if channel.name == absorption), 0.0)
        if self.heated and not self.kappa_absorption > 0.0:
            raise ValueError(f"heat of the absorbed light needs a channel '{absorption}' with a linewidth > 0")
        if self.heated and (self.scatter or self.powers[1]):
            raise ValueError('heat of the absorbed light together with light from both sides or a split resonance: the '
                             'light then also heats in a pattern at rest, which is not modelled')
        self.uneven = {}
        for name, partner, distance in uneven:
            self._couple(name, partner, 0.5 * _TWO_PI * nonnegative('splitting of the waves', distance))
        self.model_check = model_check
        self.pull = sum(wave.rate_angular ** 2 / complex(wave.omega, (-0.5 if wave.with_light else 0.5) * wave.gamma)
                        for wave in self.waves)                                                           # D
        self.alpha, self.grating = self._steady(1.0)
        self.system = self._system(self.alpha, self.grating)
        self.model = self.system.model()
        self.model.model_check = model_check
        # the waves as they run on an even ring: numbers of each by itself (the eigenmodes of a coupled pair are of
        # both)
        self.even = self._system(self.alpha, self.grating, False).model() if self.uneven else self.model
        self.cold = self._system(self.alpha, self.grating, False, False).model() if self.heated else self.even
        self._covariance = self._stable = None

    def _couple(self, name, partner, rate):
        """Take K = `rate` [rad/s] between two waves that run opposite ways."""
        pair = self._wave(name), self._wave(partner)
        if not rate:
            return
        taken = {key for both in self.uneven for key in both}
        if not pair[0].with_light or pair[1].with_light or {name, partner} & taken:
            raise ValueError('an uneven rim couples a wave that runs with the light to its one partner against it, got '
                             f"'{name}' and '{partner}'")
        if self.scatter or self.powers[1]:
            raise ValueError('waves split by an uneven rim, and light from both sides or a split resonance: the result '
                             'depends on the phase between the two, which is not known. Give only one of them')
        slowest = min(wave.omega for wave in pair)
        if 2.0 * rate > WIDEST_SPLIT * slowest:
            raise ValueError(f"waves split by {2.0 * rate / _TWO_PI:.4g} Hz at {slowest / _TWO_PI:.4g} Hz: above "
                             f'{WIDEST_SPLIT:.0%} the rim is no small disturbance any more and changes their shapes')
        self.uneven[name, partner] = rate

    # ---- steady state and linear system ----
    def _optical_drift(self, grating):
        """(2, 2) complex drift of (a_+, a_-) [rad/s]."""
        own, turn = 1j * self.delta - 0.5 * self.kappa, self.scatter + grating
        return np.array([[own, -1j * turn], [-1j * np.conj(turn), own]])

    def _steady(self, scale) -> tuple:
        """((al_+, al_-) with al_+ > 0, S [rad/s]) at `scale` x the powers."""
        laser = HBAR * (self.omega_optical + self.delta)
        source = np.sqrt(self.kappa_port * scale * np.array(self.powers) / laser).astype(np.complex128)
        grating = strongest = 0.0
        for _ in range(_GRATING_STEPS):
            alpha = np.linalg.solve(-self._optical_drift(grating), source)
            strongest = max(strongest, abs(self.pull) * float((np.abs(alpha) ** 2).max()))
            found = -self.pull * alpha[0] * np.conj(alpha[1])
            if abs(found - grating) <= _GRATING_TOLERANCE * self.kappa:
                return alpha * cmath.exp(-1j * cmath.phase(alpha[0])), complex(found)
            grating = found
        raise ValueError('no steady state found: the grating that the two light waves press into the sound waves '
                         f'shifts the resonance by up to {strongest / _TWO_PI:.3g} Hz, against a linewidth of '
                         f'{self.kappa / _TWO_PI:.3g} Hz: lower the power')

    def _system(self, alpha, grating, rim=True, heat=True) -> GaussianSystem:
        system = GaussianSystem((*DIRECTIONS, *(wave.name for wave in self.waves)))
        for direction in DIRECTIONS:
            system.add_frequency(direction, -self.delta)
            for channel in self.channels:
                system.add_port(f'{direction}:{channel.name}', direction, channel.kappa, channel.input_covariance)
        turn = self.scatter + grating
        system.add_beam_splitter(FORWARD, BACKWARD, abs(turn), cmath.phase(turn))
        for wave in self.waves:
            system.add_frequency(wave.name, wave.omega)
            system.add_port(f'{wave.name}_bath', wave.name, wave.gamma, thermal_input(wave.n_thermal))
            gains, swaps = (BACKWARD, FORWARD) if wave.with_light else (FORWARD, BACKWARD)
            pump, other = alpha if wave.with_light else alpha[::-1]
            # rate (exp(i phase) a^+ b^+ + h.c.): add_two_mode_squeezing at phase - pi / 2
            system.add_two_mode_squeezing(gains, wave.name, wave.rate_angular * abs(pump),
                                            cmath.phase(pump) - 0.5 * math.pi)
            system.add_beam_splitter(swaps, wave.name, wave.rate_angular * abs(other), cmath.phase(other))
        for (name, partner), rate in self.uneven.items() if rim else ():
            system.add_beam_splitter(name, partner, rate)
        if self.heated and heat:
            self._add_heat(system, abs(alpha[0]))
        return system

    def _add_heat(self, system, pump) -> None:
        """The force of the light absorbed in the pattern of laser and scattered light (header)."""
        pattern = 'heat_pattern'                                                  # A_3 passes by: no mode of its own
        system.add_channel(pattern, np.zeros(system.dimension))
        for wave in self.waves:
            force = -1j * wave.rate_angular * pump * np.conj(wave.zeta) / math.sqrt(self.kappa_absorption)
            plain = np.array([[force.real, -force.imag], [force.imag, force.real]])       # d b = force x light
            turned = plain * np.array([1.0, -1.0])                                        # d b = force x light^+
            slot = 2 * system.index(wave.name)
            for channel, block in ((f'{BACKWARD}:{self.absorption}', turned if wave.with_light else plain),
                                   (pattern, plain if wave.with_light else turned)):
                columns = np.zeros((system.dimension, 2))
                columns[slot:slot + 2] = block
                system.feed_output(channel, columns)

    # ---- numbers ----
    @property
    def photon_numbers(self) -> tuple:
        """(forward, backward) mean photon numbers of the light at the laser frequency."""
        return tuple(float(value) for value in np.abs(self.alpha) ** 2)

    @property
    def grating_shift(self) -> float:
        """Shift of the light waves by the resting grating / kappa (header: D n), n the geometric mean: 0 for one pump
        on a smooth ring."""
        return abs(self.pull) * math.sqrt(self.photon_numbers[0] * self.photon_numbers[1]) / self.kappa

    @property
    def stable(self) -> bool:
        if self._stable is None:
            try:
                self.model.check_stable()
                self._stable = True
            except UnstableSystemError:
                self._stable = False
        return self._stable

    @property
    def covariance(self):
        """Steady covariance; UnstableSystemError above threshold."""
        if self._covariance is None:
            self._covariance = self.model.steady_covariance()
        return self._covariance

    def _wave(self, name) -> RunningWave:
        wave = next((wave for wave in self.waves if wave.name == name), None)
        if wave is None:
            raise ValueError(f'unknown wave {name!r}; waves: {[wave.name for wave in self.waves]}')
        return wave

    def _source(self, wave, side):
        """(2,) what a unit of the wave turns into light per direction [rad/s]: g x source of the header."""
        first = (side == RED) != wave.with_light                    # which light the sideband is made of
        return wave.rate_angular * np.array([self.alpha[1], 0.0] if first else [0.0, self.alpha[0]])

    def _line_photons(self, wave, side):
        """(2,) photons in the resonator per direction that the wave has put on that side of the laser (header)."""
        from scipy.linalg import solve_sylvester
        # d(y)/dt = O y + s x, x = b^+ (red) or b (blue): light that only this wave feeds. First <y^+ r^T>, then <y^+ y>
        optics, source = self._optical_drift(self.grating), self._source(wave, side)
        wave_row = np.zeros(self.model.dimension, dtype=np.complex128)
        wave_row[list(self.model.mode_slots(wave.name))] = np.array([1.0, -1j if side == RED else 1j]) / math.sqrt(2.0)
        ordered = self.covariance + 0.5j * symplectic_form(len(self.model.mode_names))                    # <r r^T>
        mixed = solve_sylvester(optics.conj(), self.model.drift.T.astype(np.complex128),
                                -np.outer(source.conj(), wave_row.conj() @ ordered))
        fed = np.outer(mixed @ wave_row, source)
        return np.diag(solve_sylvester(optics.conj(), optics.T, -(fed + fed.conj().T))).real

    def rate_damping(self, name) -> float:
        """First-order optical damping [rad/s] (header)."""
        wave = self._wave(name)
        if self.heated:
            return -heat_gain(wave.rate_angular, self.photon_numbers[0], self.kappa, self.delta, wave.omega, wave.zeta,
                              wave.with_light)
        blue, red = (float((np.abs(np.linalg.solve(-1j * shift * np.eye(2) - self._optical_drift(self.grating),
                                                   self._source(wave, side))) ** 2).sum())
                     for side, shift in ((BLUE, wave.omega), (RED, -wave.omega)))
        return self.kappa * (blue - red)

    def wave_numbers(self, name) -> dict:
        """'coupling_rate' g sqrt(n) of the forward light, 'optical_damping', 'optical_spring' (drift eigenvalue minus
        the bare one; damping < 0: amplified) [Hz], 'frequency' and 'linewidth' [Hz] with the light, 'occupation' (nan
        above threshold) and 'thermal_occupation'. On an uneven rim all but the occupation are those of the wave on an
        even one; `lines` has what is seen. 'heat_damping' and 'heat_spring' [Hz]: what the heat of the absorbed light
        adds to the damping and the spring."""
        wave = self._wave(name)
        value = self.even.mode_eigenvalue(name)
        cold = self.cold.mode_eigenvalue(name) if self.heated else value
        return {'coupling_rate': float(wave.rate) * abs(self.alpha[0]),
                'optical_damping': (-2.0 * value.real - wave.gamma) / _TWO_PI,
                'optical_spring': (value.imag - wave.omega) / _TWO_PI, 'frequency': value.imag / _TWO_PI,
                'linewidth': -2.0 * value.real / _TWO_PI,
                'occupation': (float(occupation(self.covariance, self.model.mode_names.index(name))) if self.stable
                               else math.nan),
                'thermal_occupation': wave.n_thermal,
                'heat_damping': -2.0 * (value.real - cold.real) / _TWO_PI,
                'heat_spring': (value.imag - cold.imag) / _TWO_PI}

    def lines(self, name) -> list:
        """[(frequency, linewidth)] [Hz] with the light of this wave, slowest first: two where an uneven rim couples it to
        its partner."""
        pair = next((pair for pair in self.uneven if name in pair), None)
        if pair is None:
            values = [self.model.mode_eigenvalue(name)]
        else:
            slots = [slot for each in pair for slot in self.model.mode_slots(each)]
            values, vectors = np.linalg.eig(self.model.drift)
            weights = np.where(values.imag > 0.0, (np.abs(vectors[slots]) ** 2).sum(axis=0), -1.0)
            values = sorted(values[np.argsort(weights)[-2:]], key=lambda value: value.imag)
        return [(float(value.imag) / _TWO_PI, -2.0 * float(value.real) / _TWO_PI) for value in values]

    def sidebands(self, name) -> list:
        """The lines this wave gives the outgoing light: dicts of 'direction', 'side' (red: below the laser), 'distance'
        and 'linewidth' [Hz], 'rate' [photons / s through the port, at any strength of the coupling], 'height'
        [photons / s / Hz: the whole spectrum there], those below FAINT left out. Lines of waves less than a linewidth
        apart on one side also interfere: their rates then do not add up to the light there. Two lines of a coupled pair
        share the rate of the wave (header)."""
        wave, found, lines = self._wave(name), self.lines(name), []
        at, widths = (np.array(values) for values in zip(*found))
        for side in (RED, BLUE):
            for direction, photons in zip(DIRECTIONS, self._line_photons(wave, side)):
                heights = self.output_flux(at * (-1.0 if side == RED else 1.0), direction)
                shares = heights * widths / max(float(heights @ widths), 1e-300) if len(at) > 1 else [1.0]
                lines += [{'direction': direction, 'side': side, 'distance': distance, 'linewidth': width,
                           'rate': self.kappa_port * float(photons) * float(share), 'height': float(height)}
                          for (distance, width), share, height in zip(found, shares, heights)]
        strongest = max(line['rate'] for line in lines)
        return [line for line in lines if line['rate'] > FAINT * strongest]

    @property
    def turned_share(self) -> float:
        """Photons in the sidebands inside the resonator / photons at the laser frequency: the part of the pump that
        this linear theory does not take from it."""
        index = [self.model.mode_names.index(direction) for direction in DIRECTIONS]
        found = sum(max(float(occupation(self.covariance, place)), 0.0) for place in index)
        return found / sum(self.photon_numbers)

    def output_flux(self, frequencies, direction):
        """Photons / s / Hz (n_f,) leaving through the port in `direction` at laser + f [Hz] (f < 0: below the laser),
        without the line of the laser itself; vacuum gives 0."""
        if direction not in DIRECTIONS:
            raise ValueError(f'direction must be one of {DIRECTIONS}, got {direction!r}')
        return self.model.output_flux(frequencies, f'{direction}:{self.port}')

    def line_frequencies(self):
        """Ascending frequencies > 0 [Hz] that resolve the line of every wave."""
        lines = []
        for wave in self.waves:
            lines += [frequency + 0.5 * sign * linewidth * _LINE_OFFSETS
                      for frequency, linewidth in self.lines(wave.name) for sign in (-1.0, 1.0)]
        grid = np.unique(np.concatenate(lines))
        return grid[grid > 0.0]

    # ---- threshold ----
    def _growth_at(self, scale) -> float:
        return float(np.linalg.eigvals(self._system(*self._steady(scale)).drift()).real.max())

    def threshold_factor(self) -> float:
        """Factor on the power (on both powers) at which a wave starts to oscillate by itself; inf when the light
        amplifies none, nan when no steady state leads up to it. Searched from the first-order estimate."""
        from scipy.optimize import brentq
        estimates = [wave.gamma / -damping for wave, damping in
                     ((wave, self.rate_damping(wave.name)) for wave in self.waves) if damping < 0.0]
        if not estimates:
            return math.inf
        low = high = min(estimates)
        try:
            for _ in range(_THRESHOLD_STEPS):
                if self._growth_at(high) >= 0.0:
                    break
                low, high = high, 1.5 * high
            else:
                return math.inf
            while self._growth_at(low) >= 0.0:
                low /= 1.5
            return float(math.exp(brentq(lambda power: self._growth_at(math.exp(power)), math.log(low), math.log(high),
                                         xtol=_THRESHOLD_TOLERANCE, rtol=4.0 * np.finfo(float).eps)))
        except ValueError:                                        # _steady: no steady state at that power
            return math.nan
