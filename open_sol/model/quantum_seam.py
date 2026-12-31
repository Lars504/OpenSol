"""Plain-number records of solved optical and mechanical modes and the calls that turn them into quantum figures of
merit through open_sol.quantum (the only module of the package that calls it).

Unit rule at the seam: rates and frequencies in rad/s (decay rates are ENERGY rates: kappa = omega / Q = 2 Im omega =
4 pi frequency_imag of a resonance table), temperatures in K, powers in W, masses in kg, lengths in m. The Hz <-> rad/s
conversions of user values happen before the records are built (model.definition_quantum.hz_to_rad), never here.
Detuning Delta = omega_laser - omega_cavity (negative = red = cooling). Only real numbers cross: the quantum package
works in a(t) ~ exp(-i omega t), open_sol phasors in exp(+j omega t); a complex coupling would be conjugated here.
Every seam function returns plain float64 numbers / numpy arrays and raises ValueError (never a NaN) for an unstable
linearisation (naming the detuning and the largest growth rate) or a source above threshold. model_check (the build's
core.model_check.ModelCheck) decides on an inaccurate covariance (quantum.gaussian.RESIDUAL_LIMIT)."""
# Unit table of the cavity optomechanics calls (cooling / readout_spectra / feedback): each conversion happens once,
# in the line named.
#   quantity                      record (in)        open_sol.quantum call             seam result (out)
#   optical omega                 rad/s              optomechanics(f = omega / 2 pi Hz) -
#   kappa, port rates             rad/s              DecayChannel(linewidth = / 2 pi)  -
#   detuning Delta                rad/s              Drive(detuning = / 2 pi Hz)       detuning_effective rad/s
#   mechanical Omega, g0          rad/s              MechanicalMode(Hz = / 2 pi)       -
#   g, damping, spring, rates     -                  mode_results Hz (x 2 pi here)     rad/s
#   feedback damping, filter      rad/s              cold_damping (rad/s, unchanged)   rad/s
#   heat of the absorbed light    1, W per photon    PhotothermalSystem (1, Hz)        rad/s (x 2 pi here)
#   analysis frequency f          Hz                 spectra (Hz, unchanged)           -
#   output noise                  -                  SNU (vacuum 1)                    SNU
#   displacement spectra          -                  m^2/Hz one-sided                  m^2/Hz one-sided
#   angles (readout, squeezing)   rad                rad (frame shifted here)          rad
# Heat of the absorbed light (quantum.photothermal): zeta = force of the heat / of radiation pressure at the frequency
# of the mode, in exp(+j omega t) of the field solvers, crosses as the real numbers heat_in_phase = Re zeta and
# heat_delayed = -Im zeta (> 0: late), which mean the same in either convention.
# Frames: the drive's input covariance is given in the frame of the INPUT carrier (angle 0 = its amplitude
# quadrature) and turned into the intracavity frame by its carrier phase arg(i Delta_eff - kappa / 2); a readout angle
# is measured from the amplitude quadrature of the OUTPUT carrier of its port (carrier_phases; a port with no carrier
# keeps the intracavity frame).
# Unit table of the squeezed-light sources (parametric_squeezing / kerr_squeezing; quantum.parametric takes Hz):
#   quantity                      record (in)        open_sol.quantum call             seam result (out)
#   signal / idler kappa, ports   rad/s              DecayChannel(linewidth = / 2 pi)  escape_efficiency 1
#   signal detuning Delta_s       rad/s              *_oscillator(detuning = / 2 pi)   -
#   chi2 gain eps (deg.), g|a_p|  rad/s (here)       *_oscillator(gain = / 2 pi Hz)    pump_parameter 1
#   Kerr shift K, Kerr detuning   rad/s (per photon) kerr_squeezer(/ 2 pi Hz)          photon_number 1
#   pump power, thresholds        W                  -                                 threshold_power W
#   analysis frequency f          Hz                 spectra (Hz, unchanged)           -
#   noise                         -                  SNU (vacuum 1)                    SNU (and dB = 10 log10)
#   angles                        rad                rad                               rad
# Pump chain (chi2, PumpData; WP5a H = hbar g (a_p a_s^dag^2 + h.c.), |g| [rad/s] the coupling table's rate): the pump
# laser omega_L = omega_p + Delta_p [rad/s] brings P / (hbar omega_L) photons/s to the pump port, so |alpha_p|^2 =
# kappa_pe P / (hbar omega_L (kappa_p^2 / 4 + Delta_p^2)) [photons] (W / (J s) x s^-1 / s^-2 = 1); the signal gain
# rate is eps = 2 |g| |alpha_p| [rad/s] (degenerate; non-degenerate g |alpha_p|), the pump parameter sigma = eps /
# (kappa_s / 2) (non-degenerate: 2 g |alpha_p| / sqrt(kappa_s kappa_i)) [1]. sigma = 1 at P_1 = hbar omega_L
# (kappa_p^2 / 4 + Delta_p^2) kappa_s^2 / (16 g^2 kappa_pe) (non-degenerate kappa_s kappa_i / (4 g^2)), which at
# Delta_p = 0 is the table's P_th = hbar omega_p kappa_p^2 kappa_s^2 / (64 g^2 kappa_pe): sigma = sqrt(P / P_1)
# exactly (|alpha_p|^2 is linear in P), so P = P_1 gives sigma = 1. A detuned signal oscillates only at sigma_th =
# sqrt(1 + (2 Delta_s / kappa_s)^2) (the source's threshold_pump_parameter): threshold_power = P_1 sigma_th^2.
# Quadratures of a chi2 source: no carrier at the signal, so angles are in the gain frame (the coupling phase only
# rotates it): angle 0 = the amplified quadrature, pi / 2 = the squeezed one at zero signal detuning. Kerr source: the
# driven mode's carrier (alpha real), angles from the output carrier amplitude quadrature of the port as above.
import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from .. import quantum
from ..core.constants import HBAR, K_B
from ..core.model_check import STRICT
from .definition_quantum import BARE_WITH_HEAT, HEAT_LEFT_OUT, SQUEEZED_WITH_HEAT

BATH_MODELS = ('brownian', 'rotating_wave')   # MechanicalModeData.bath_model
READOUT_KINDS = ('homodyne',)                  # ReadoutData.kind (heterodyne: not modelled)
DETUNING_REFERENCES = ('effective', 'bare')    # DriveData.detuning_reference
INPUT_STATES = ('coherent', 'squeezed', 'thermal')   # drive_input_covariance
EXTERNAL_PORT = 'external'                     # OpticalModeData.port default (= definition_quantum.DRIVE_EXTERNAL_PORT)
INTERNAL_CHANNEL = '(internal loss)'           # the undetected rest kappa - sum(ports): absorption and radiation
ABSORBED_CHANNEL, OTHER_LOSS_CHANNEL = '(absorbed light)', '(other loss)'   # its two parts where absorbed light heats
FEEDBACK_SCAN_POINTS = 41                      # default feedback damping scan (log-spaced)
CHI2_SOURCE_PROCESSES = ('degenerate', 'nondegenerate')   # parametric_squeezing (= definition_quantum PARAMETRIC_*)
SIGNAL_PREFIX, IDLER_PREFIX = 'signal', 'idler'           # channel names of a pair: '<prefix>:<channel>'
_TWO_PI = 2.0 * math.pi
_OPTICAL = 'optical'                           # = quantum.optomechanics.OPTICAL_MODE
_BATHS = {'brownian': 'brownian', 'rotating_wave': 'lindblad'}   # MechanicalModeData -> quantum.MechanicalMode bath
_ROUNDOFF = 1e-12                              # relative slack of a rate sum (ports within kappa)
_PROMPT = 1e4                                  # oscillation_in_prompt_light
_BUDGET_SLACK = 1e-3                           # x kappa, = resonance_budget.LOSS_BUDGET_TOLERANCE


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value) -> bool:
    return isinstance(value, (int, float, np.floating, np.integer)) and math.isfinite(float(value))


@dataclass(frozen=True, eq=False)
class OpticalModeData:
    """One solved optical resonance (or em_modes ring mode) as the quantum stage uses it, every override applied.
    kappa_absorption / kappa_radiation are NaN without a loss budget and those of the solve beside an overridden kappa
    (absorption_rate); kappa_ports ((port name, rad/s), ...) the other open ports (an entry named `port` is the drive
    port and must equal kappa_external); sources (('kappa', 'solve' | 'override'), ('kappa_external', 'port' |
    'override'), ...). The quantum channels are channel_rates(): the drive port, the other ports and INTERNAL_CHANNEL =
    the undetected rest of kappa."""
    physics: str
    mode: int                    # 1-based resonance / mode number
    omega: float                 # rad/s, Re omega of the resonance (em_modes ring: 2 pi C0 / wavelength)
    kappa: float                 # rad/s, total energy decay rate used
    kappa_external: float        # rad/s, decay rate into the drive / detection port
    kappa_absorption: float = math.nan   # rad/s
    kappa_radiation: float = math.nan    # rad/s
    kappa_ports: tuple = ()
    sources: tuple = ()
    port: str = EXTERNAL_PORT    # name of the drive port

    def __post_init__(self):
        label = f"optical mode {self.mode} of '{self.physics}'"
        _require(_finite(self.omega) and self.omega > 0.0, f'{label}: omega {self.omega!r} rad/s must be finite > 0')
        _require(_finite(self.kappa) and self.kappa > 0.0, f'{label}: kappa {self.kappa!r} rad/s must be finite > 0')
        _require(_finite(self.kappa_external) and 0.0 < self.kappa_external <= self.kappa * (1.0 + 1e-12),
                 f'{label}: kappa_external {self.kappa_external!r} rad/s must lie in (0, kappa = {self.kappa!r}]')
        _require(isinstance(self.port, str) and self.port and self.port != INTERNAL_CHANNEL,
                 f'{label}: drive port name {self.port!r} must be a non-empty name other than {INTERNAL_CHANNEL!r}')
        self.channel_rates()   # raises for inconsistent ports

    def channel_rates(self) -> tuple:
        """((name, rate [rad/s], kind), ...): the drive port (kappa_external, 'port'), every other port of kappa_ports
        ('port'), then INTERNAL_CHANNEL = kappa - their sum ('absorption': absorption and radiation, undetected; left
        out when it is 0 within round-off). ValueError for a non-finite / negative port rate, a repeated name, a
        drive-port entry that is not kappa_external or ports summing above kappa."""
        label = f"optical mode {self.mode} of '{self.physics}'"
        names = [str(name) for name, _rate in self.kappa_ports]
        _require(len(set(names)) == len(names), f'{label}: port names repeat: {names}')
        channels = [(self.port, float(self.kappa_external), 'port')]
        for name, rate in self.kappa_ports:
            rate = float(rate)
            _require(_finite(rate) and rate >= 0.0, f"{label}: port '{name}' rate {rate!r} rad/s must be finite >= 0")
            if name == self.port:
                _require(abs(rate - self.kappa_external) <= _ROUNDOFF * self.kappa,
                         f"{label}: the drive port '{name}' is listed at {rate!r} rad/s, kappa_external is "
                         f'{self.kappa_external!r} rad/s')
                continue
            _require(name != INTERNAL_CHANNEL, f'{label}: a port may not be named {INTERNAL_CHANNEL!r}')
            channels.append((str(name), rate, 'port'))
        internal = self.kappa - sum(rate for _name, rate, _kind in channels)
        _require(internal >= -_ROUNDOFF * self.kappa,
                 f'{label}: the port rates sum to {self.kappa - internal!r} rad/s, above kappa = {self.kappa!r} rad/s '
                 f"({', '.join(f'{name} {rate:.6g}' for name, rate, _kind in channels)}): lower the external linewidth "
                 'or raise the linewidth override')
        if internal > _ROUNDOFF * self.kappa:
            channels.append((INTERNAL_CHANNEL, internal, 'absorption'))
        return tuple(channels)

    def absorption_rate(self) -> tuple:
        """(rate [rad/s] at which the materials absorb the stored light, '') or (None, why it is not known): the loss
        budget splits the solved kappa, not one that was typed in."""
        internal = sum(rate for name, rate, _kind in self.channel_rates() if name == INTERNAL_CHANNEL)
        if dict(self.sources).get('kappa') == 'override' or not math.isfinite(self.kappa_absorption):
            if internal == 0.0:
                return 0.0, ''
            return None, 'the linewidth was typed in, not solved: its loss may be absorption or scattering'
        if self.kappa_absorption < -_ROUNDOFF * self.kappa:
            return None, 'the materials amplify the light'
        if self.kappa_absorption > internal + _BUDGET_SLACK * self.kappa:
            return None, 'the loss budget finds more absorption than the linewidth leaves beside the ports'
        return max(self.kappa_absorption, 0.0), ''


def _check_heat(label, wave) -> None:
    for name in ('heat_in_phase', 'heat_delayed', 'absorbed_power_per_photon'):
        value = getattr(wave, name)
        _require(_finite(value) and (value >= 0.0 or name != 'absorbed_power_per_photon'),
                 f'{label}: {name} {value!r} must be finite' + ' >= 0' * (name == 'absorbed_power_per_photon'))


@dataclass(frozen=True, eq=False)
class MechanicalModeData:
    """One solved vibration mode coupled to the driven optical mode (optomechanics g0 table row + Q + bath).
    sources (('quality_factor', 'override' | 'thermoelastic' | 'damped' | 'coupling'), ('bath_temperature', 'value' |
    '<heat physics>')). heat_in_phase and heat_delayed: force of the heat of the absorbed light on the mode at its
    frequency / radiation pressure force (header), 0 without; absorbed_power_per_photon: hbar omega kappa_abs [W] of the
    light behind them, 0 = the absorption of the optical mode's loss budget. heat_stated: the model says what this heat
    does, also where that is nothing (else the drive warns that it is left out); a heat force states it by itself."""
    physics: str
    mode: int                    # 1-based vibration mode number
    omega: float                 # rad/s
    gamma: float                 # rad/s, Omega_m / Q_m (energy damping rate)
    quality_factor: float
    effective_mass: float        # kg (optomechanics table effective_mass)
    zero_point_motion: float     # m, x_zpf = sqrt(hbar / (2 m_eff Omega_m)) (table zero_point_motion)
    g0: float                    # rad/s, signed: 2 pi x the table's g0 column (g0 / (2 pi) in Hz)
    bath_temperature: float      # K
    bath_model: str = 'brownian'
    sources: tuple = ()
    heat_in_phase: float = 0.0   # 1
    heat_delayed: float = 0.0    # 1, > 0: the force lags behind the light
    absorbed_power_per_photon: float = 0.0   # W
    heat_stated: bool = False
    heating_per_photon: float = 0.0          # K, steady rise at the hottest place, nan: not known; for warnings only
    steady_photons: float = 0.0              # photons whose steady heat the mode already has; for warnings only
    photon_bath: tuple = ()      # rows (photon number, bath occupation, added linewidth [Hz]): _in_light

    def __post_init__(self):
        label = f"mechanical mode {self.mode} of '{self.physics}'"
        for name in ('omega', 'gamma', 'quality_factor', 'effective_mass', 'zero_point_motion'):
            value = getattr(self, name)
            _require(_finite(value) and value > 0.0, f'{label}: {name} {value!r} must be finite > 0')
        _require(_finite(self.g0), f'{label}: g0 {self.g0!r} rad/s must be finite')
        _require(_finite(self.bath_temperature) and self.bath_temperature >= 0.0,
                 f'{label}: bath_temperature {self.bath_temperature!r} K must be finite >= 0')
        _require(self.bath_model in BATH_MODELS,
                 f"{label}: bath_model {self.bath_model!r}; valid: {', '.join(BATH_MODELS)}")
        _check_heat(label, self)

    @property
    def heated(self) -> bool:
        """The absorbed light heats and pushes this mode."""
        return self.heat_in_phase != 0.0 or self.heat_delayed != 0.0


@dataclass(frozen=True, eq=False)
class DriveData:
    """The laser driving one optical mode through its port: power at the port, the detunings scanned (main detuning
    first) from the 'effective' (radiation-pressure shifted) or 'bare' resonance, and the symmetrised 2 x 2 covariance
    of the light entering the port in the frame of its own carrier (angle 0 = amplitude quadrature; vacuum I / 2;
    drive_input_covariance)."""
    power: float                 # W at the input port (2D models: real power, no per-length)
    detunings: np.ndarray        # (n_det,) float64 rad/s, Delta = omega_L - omega_c, main detuning first
    input_covariance: np.ndarray   # (2, 2) float64, symmetric
    detuning_reference: str = 'effective'

    def __post_init__(self):
        _require(_finite(self.power) and self.power > 0.0, f'drive power {self.power!r} W must be finite > 0')
        _require(self.detuning_reference in DETUNING_REFERENCES,
                 f"drive detuning_reference {self.detuning_reference!r}; valid: {', '.join(DETUNING_REFERENCES)}")
        detunings = np.asarray(self.detunings)
        _require(detunings.ndim == 1 and detunings.size >= 1 and np.all(np.isfinite(detunings)),
                 f'drive detunings must be a non-empty 1D finite array (rad/s), got shape {detunings.shape}')
        covariance = np.asarray(self.input_covariance)
        _require(covariance.shape == (2, 2) and np.all(np.isfinite(covariance))
                 and np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12 * max(np.abs(covariance).max(), 1.0)),
                 f'drive input_covariance must be a finite symmetric (2, 2) array, got {covariance!r}')


@dataclass(frozen=True, eq=False)
class ReadoutData:
    """Homodyne detection of the light leaving port `port` ('' = the drive port) at quadrature angle theta from the
    amplitude quadrature of that port's output carrier (0 = amplitude, pi / 2 = phase; a port without carrier: the
    intracavity frame), overall efficiency eta; reference_mode = the coupled mechanical mode (1-based position in the
    MechanicalModeData list) the displacement spectra refer to. Heterodyne is not modelled (refused)."""
    kind: str
    angle: float                 # rad
    efficiency: float            # (0, 1]
    reference_mode: int = 1
    port: str = ''

    def __post_init__(self):
        _require(self.kind in READOUT_KINDS, f"readout kind {self.kind!r}; valid: {', '.join(READOUT_KINDS)}")
        _require(isinstance(self.port, str), f'readout port {self.port!r} must be a name (empty = the drive port)')
        _require(_finite(self.angle), f'readout angle {self.angle!r} rad must be finite')
        _require(_finite(self.efficiency) and 0.0 < self.efficiency <= 1.0,
                 f'readout efficiency {self.efficiency!r} must lie in (0, 1]')
        _require(isinstance(self.reference_mode, (int, np.integer)) and self.reference_mode >= 1,
                 f'readout reference_mode {self.reference_mode!r} must be an int >= 1')


@dataclass(frozen=True, eq=False)
class PumpData:
    """The pump of a chi2 source (header 'Pump chain'): its resonance omega [rad/s] (Re omega), kappa and
    kappa_external [rad/s] (the port the pump enters), the chi2 coupling |g| [rad/s] of the coupling table, the pump
    power [W] at its port and the detuning Delta_p = omega_laser - omega_p [rad/s]."""
    omega: float
    kappa: float
    kappa_external: float
    coupling_rate: float
    power: float
    detuning: float = 0.0

    def __post_init__(self):
        for name in ('omega', 'kappa', 'kappa_external', 'coupling_rate', 'power'):
            value = getattr(self, name)
            _require(_finite(value) and value > 0.0, f'pump {name} {value!r} must be finite > 0 (rad/s, W)')
        _require(self.kappa_external <= self.kappa * (1.0 + _ROUNDOFF),
                 f'pump kappa_external {self.kappa_external!r} rad/s exceeds kappa {self.kappa!r} rad/s')
        _require(_finite(self.detuning) and self.omega + self.detuning > 0.0,
                 f'pump detuning {self.detuning!r} rad/s must be finite with a positive laser frequency')

    def photon_number(self) -> float:
        """|alpha_p|^2 = kappa_pe P / (hbar omega_L (kappa_p^2 / 4 + Delta_p^2)), omega_L = omega_p + Delta_p."""
        return (self.kappa_external * self.power
                / (HBAR * (self.omega + self.detuning) * (0.25 * self.kappa ** 2 + self.detuning ** 2)))


# ---- seam functions (bodies: WP4 cooling / readout_spectra / feedback / thermal_occupation / fdt_quantum_weight,
# WP5b parametric_squeezing / kerr_squeezing / squeezing_transfer, WP6 levitated) ----
def drive_input_covariance(state, squeezing_db=0.0, antisqueezing_db=0.0, angle=0.0, excess_noise=0.0):
    """2 x 2 symmetrised covariance (vacuum I / 2) of the light entering the drive port, in the frame of its carrier
    (DriveData.input_covariance): state 'coherent' (I / 2), 'squeezed' (squeezing_db >= 0 below shot noise in the
    quadrature at `angle` [rad] from the input amplitude quadrature, antisqueezing_db above it in the orthogonal one; 0
    = squeezing_db, a pure state) or 'thermal' ((1 + excess_noise) I / 2: excess_noise shot-noise units added to both
    quadratures). ValueError for an unknown state or unphysical numbers."""
    _require(state in INPUT_STATES, f"drive input state {state!r}; valid: {', '.join(INPUT_STATES)}")
    if state == 'coherent':
        return quantum.vacuum_input()
    if state == 'squeezed':
        _require(_finite(angle), f'squeezing angle {angle!r} rad must be finite')
        return quantum.squeezed_input(squeezing_db, float(angle), float(antisqueezing_db) or None)
    _require(_finite(excess_noise) and excess_noise >= 0.0,
             f'excess_noise {excess_noise!r} shot-noise units must be finite >= 0')
    return quantum.thermal_input(0.5 * float(excess_noise))


def _mode_name(mode) -> str:
    """Name of a MechanicalModeData in the quantum system: '<physics>:<mode>' (never 'optical')."""
    return f'{mode.physics}:{mode.mode}'


def photon_bath_problem(rows) -> str:
    """What is wrong with the rows of a bath against the light ('' nothing): quantum.PhotonBath."""
    try:
        quantum.PhotonBath(rows)
    except ValueError as error:
        return str(error)
    return ''


def _in_light(mechanical, photon_numbers, model_check) -> list:
    """[the MechanicalModeData `mechanical` with the bath each has at photon number n] per n of photon_numbers: a mode
    with a photon_bath gets its occupation (as the temperature of the same number of quanta) and gamma + the added
    linewidth, the others stay as they are. Photon numbers outside a table: refused (model_check 'warning': the value
    of the nearest row)."""
    numbers = [float(number) for number in np.asarray(photon_numbers, dtype=np.float64).reshape(-1)]
    baths = [quantum.PhotonBath(mode.photon_bath) if mode.photon_bath else None for mode in mechanical]
    for mode, bath in zip(mechanical, baths):
        if bath is not None and not bath.covers(numbers):
            low, high = bath.photon_numbers[0], bath.photon_numbers[-1]
            here = ' to '.join(dict.fromkeys(f'{number:.6g}' for number in (min(numbers), max(numbers))))
            model_check.refuse(
                f"the bath of vibration mode {mode.mode} of '{mode.physics}' is given for {low:.6g} to {high:.6g} "
                f'photons, but the light here has {here}: measure further, or change '
                'power and detunings', 'the bath of the nearest row is used there',
                key=('photon bath', mode.physics, mode.mode))
    lit = []
    for number in numbers:
        modes = []
        for mode, bath in zip(mechanical, baths):
            if bath is not None:
                occupation, added = bath.at(number)
                gamma = mode.gamma + _TWO_PI * added
                mode = dataclasses.replace(mode, gamma=gamma, quality_factor=mode.omega / gamma,
                                           bath_temperature=quantum.occupation_temperature(mode.omega, occupation))
            modes.append(mode)
        lit.append(modes)
    return lit


def _lit_modes(optical, mechanical, drive, model_check) -> list:
    """_in_light at the photon number of every detuning of the drive, so that a table too short for a scan is refused
    before the first of them is solved."""
    detunings = np.asarray(drive.detunings, dtype=np.float64)
    if not any(mode.photon_bath for mode in mechanical):
        return [mechanical] * detunings.size
    pull = quantum.static_pull(_mechanical_modes(mechanical))
    return _in_light(mechanical, [quantum.classical_steady_state(
        optical.omega / _TWO_PI, optical.kappa, optical.kappa_external, drive.power, float(detuning) / _TWO_PI, pull,
        drive.detuning_reference, 'lowest')['n_cav'] for detuning in detunings], model_check)


def _bath_in_light(mechanical, lit) -> dict:
    """{'bath_occupation', 'bath_linewidth' [rad/s]}: (n_det, n_mech) of the modes `lit` per detuning; {} where no mode
    has a photon_bath."""
    if not any(mode.photon_bath for mode in mechanical):
        return {}
    return {'bath_occupation': np.array([[float(quantum.thermal_occupation(mode.omega, mode.bath_temperature))
                                          for mode in modes] for modes in lit]),
            'bath_linewidth': np.array([[mode.gamma for mode in modes] for modes in lit])}


def _mechanical_modes(mechanical) -> tuple:
    """quantum.MechanicalMode per MechanicalModeData: Omega, g0 rad/s -> Hz (the one conversion), Q, T, x_zpf (the
    table's; the effective mass is not passed: one source, no consistency refusal), bath brownian / lindblad.
    ValueError when gamma != Omega / Q (the record must carry one damping)."""
    modes = []
    for mode in mechanical:
        _require(isinstance(mode, MechanicalModeData), f'mechanical modes must be MechanicalModeData, got {mode!r}')
        expected = mode.omega / mode.quality_factor
        _require(abs(mode.gamma - expected) <= 1e-9 * expected,
                 f"mechanical mode {mode.mode} of '{mode.physics}': gamma {mode.gamma!r} rad/s differs from omega / Q "
                 f'= {expected!r} rad/s')
        modes.append(quantum.MechanicalMode(_mode_name(mode), mode.omega / _TWO_PI, mode.quality_factor,
                                            mode.g0 / _TWO_PI, mode.bath_temperature,
                                            zero_point_motion=mode.zero_point_motion, bath=_BATHS[mode.bath_model]))
    names = [mode.name for mode in modes]
    _require(len(set(names)) == len(names), f'mechanical modes repeat: {names}')
    return tuple(modes)


def _channels(optical) -> tuple:
    """quantum.DecayChannel per OpticalModeData.channel_rates entry: rad/s -> linewidth Hz (the one conversion)."""
    _require(isinstance(optical, OpticalModeData), f'optical must be OpticalModeData, got {optical!r}')
    return tuple(quantum.DecayChannel(name, rate / _TWO_PI, kind) for name, rate, kind in optical.channel_rates())


def _carrier_phases(n_cav, delta, kappa, channels, port) -> dict:
    """{channel: phase [rad]} of each output carrier in the intracavity frame and 'input' (the driven port's input
    carrier): the formula of quantum.OptomechanicalSystem.carrier_phases for the optical-only system."""
    alpha, half = math.sqrt(n_cav), 0.5 * kappa
    phases = {}
    for channel in channels:
        carrier = math.sqrt(channel.kappa) * alpha + 0j
        if channel.name == port and channel.kappa > 0.0:
            carrier = alpha * (1j * delta - half + channel.kappa) / math.sqrt(channel.kappa)
        phases[channel.name] = math.atan2(carrier.imag, carrier.real)
    phases['input'] = math.atan2(delta, -half)
    return phases


def _unstable_text(detuning, reference, error) -> str:
    return (f'the cavity drive at detuning {detuning / _TWO_PI:.6g} Hz (from the {reference} resonance) has no '
            f'stable steady state: {error}. Remove this detuning from the detuning scan (blue detunings above the '
            'parametric instability), move it to the red side or lower the power')


def _linearise(optical, mechanical, channels, drive, detuning, model_check) -> dict:
    """The linearised system at one detuning [rad/s] with the vibrations in their baths at its photon number: {'modes'
    (quantum.MechanicalMode), 'system' (quantum.OptomechanicalSystem; None without
    mechanical modes), 'gaussian' (its GaussianSystem), 'model' (LinearModel), 'n_cav', 'detuning_effective',
    'laser_frequency' [rad/s], 'phases' {port: output carrier phase, 'input': input carrier phase} [rad]}. The input
    covariance is rotated from the input carrier frame into the intracavity frame here; model_check:
    LinearModel.model_check. ValueError naming the detuning when it is unstable."""
    frequency, hz = optical.omega / _TWO_PI, float(detuning) / _TWO_PI
    modes = _mechanical_modes(mechanical)
    pull = quantum.static_pull(modes) if modes else 0.0           # the bath does not change it
    state = quantum.classical_steady_state(frequency, optical.kappa, optical.kappa_external, drive.power, hz, pull,
                                           drive.detuning_reference, 'lowest')
    modes = _mechanical_modes(_in_light(mechanical, [state['n_cav']], model_check)[0])
    covariance = quantum.rotated_input(drive.input_covariance,
                                       math.atan2(state['detuning_effective'], -0.5 * optical.kappa))
    try:
        if modes:
            system = quantum.optomechanics(frequency, channels, modes,
                                           quantum.Drive(optical.port, drive.power, hz, drive.detuning_reference,
                                                         'lowest', covariance))
            system.model.model_check = model_check
            return {'modes': modes, 'system': system, 'gaussian': system.system, 'model': system.model,
                    'n_cav': system.n_cav, 'detuning_effective': system.detuning_effective,
                    'laser_frequency': state['omega_laser'],
                    'phases': system.carrier_phases()}
        gaussian = quantum.GaussianSystem((_OPTICAL,))
        gaussian.add_frequency(_OPTICAL, -state['detuning_effective'])
        for channel in channels:
            gaussian.add_port(channel.name, _OPTICAL, channel.kappa,
                              covariance if channel.name == optical.port else None)
        model = gaussian.model()
        model.model_check = model_check
        model.check_stable()
    except quantum.UnstableSystemError as error:
        raise ValueError(_unstable_text(detuning, drive.detuning_reference, error)) from None
    kappa = sum(channel.kappa for channel in channels)
    return {'modes': modes, 'system': None, 'gaussian': gaussian, 'model': model, 'n_cav': state['n_cav'],
            'detuning_effective': state['detuning_effective'], 'laser_frequency': state['omega_laser'],
            'phases': _carrier_phases(state['n_cav'], state['detuning_effective'], kappa, channels, optical.port)}


def power_split(optical, photons, laser_frequency, power) -> tuple:
    """({name: W per detuning}, why the absorbed power is missing or '') of a laser of `power` [W] (every direction
    together) at laser_frequency [rad/s] that keeps `photons` in the resonance: a channel of rate kappa_j takes hbar
    omega_L kappa_j n. 'power_lost' (absorbed and radiated), 'power_other_ports', 'power_returned' = the rest, which
    leaves by the drive port; 'power_absorbed' only where OpticalModeData.absorption_rate knows it. Light at the laser
    frequency only: the share that vibrations shift or keep is left out."""
    flux = HBAR * np.asarray(laser_frequency, dtype=np.float64) * np.asarray(photons, dtype=np.float64)   # W s
    rates = optical.channel_rates()
    lost = flux * sum(rate for name, rate, _kind in rates if name == INTERNAL_CHANNEL)
    others = flux * sum(rate for name, rate, kind in rates[1:] if kind == 'port')
    split = {'power_returned': float(power) - lost - others, 'power_other_ports': others, 'power_lost': lost}
    absorbed, unknown = optical.absorption_rate()
    if absorbed is not None:
        split['power_absorbed'] = flux * absorbed
    return split, unknown


def _uncertainty_margin(covariance) -> float:
    """Least symplectic eigenvalue - 1/2 of a quantum covariance (>= 0 for a physical state)."""
    return float(quantum.symplectic_eigenvalues(covariance)[0]) - 0.5


# cooling(): per detuning and mode, (result key, mode_results key, x 2 pi: a rate in Hz -> rad/s)
_COOLING_KEYS = (('coupling_rate', 'g', True), ('optical_damping', 'optical_damping_exact', True),
                 ('optical_damping_rates', 'optical_damping', True), ('optical_spring', 'optical_spring_exact', True),
                 ('optical_spring_rates', 'optical_spring', True), ('cooperativity', 'cooperativity', False),
                 ('quantum_cooperativity', 'quantum_cooperativity', False), ('occupation', 'occupation', False),
                 ('occupation_rates', 'occupation_weak', False),
                 ('occupation_limit', 'backaction_occupation_weak', False),
                 ('occupation_thermal', 'occupation_thermal', False),
                 ('occupation_backaction', 'occupation_backaction', False),
                 ('anti_stokes_rate', 'anti_stokes_rate', True), ('stokes_rate', 'stokes_rate', True))


def cooling(optical, mechanical, drive, model_check=STRICT) -> dict:
    """Linearised cavity optomechanics of one driven optical mode (OpticalModeData) and its coupled vibration modes
    (list of MechanicalModeData, one multimode linear system; [] = the optical mode alone) at every drive detuning
    (DriveData), looping over the detunings only -> dict of float64 arrays: 'photon_number', 'detuning_effective' and
    'laser_frequency' [rad/s] (n_det,); per detuning and mode (n_det, n_mech): 'coupling_rate' g = g0 sqrt(n) [rad/s],
    'optical_damping' / 'optical_spring' [rad/s] (exact: the drift eigenvalue of the mode minus the bare one; the weak-
    coupling closed forms as 'optical_damping_rates' / 'optical_spring_rates'), 'cooperativity' 4 g^2 / (kappa
    Gamma_m), 'quantum_cooperativity' (/ n_th; inf at n_th = 0), 'occupation' (steady Lyapunov covariance) split into
    'occupation_thermal' + 'occupation_backaction', 'occupation_rates' (rate equation (Gamma_m n_th + A_+) / (Gamma_m +
    A_- - A_+); inf without positive total damping), 'occupation_limit' (back-action limit A_+ / (A_- - A_+); inf where
    the light heats), 'anti_stokes_rate' A_- / 'stokes_rate' A_+ [1/s], 'sideband_asymmetry' n / (n + 1);
    'thermal_occupation' (n_mech,) at the main detuning; with a photon_bath 'bath_occupation' and 'bath_linewidth'
    [rad/s] (n_det, n_mech); floats 'uncertainty_margin' (least symplectic eigenvalue - 1/2 over every detuning)
    and 'commutator_residual' (largest relative drift / input commutator defect of the Lindblad part); 'mode_names'.
    ValueError naming the detuning and the largest growth rate when one detuning is unstable. With heat of the absorbed
    light (MechanicalModeData.heated): _heated_cooling."""
    if any(mode.heated for mode in mechanical):
        return _heated_cooling(optical, mechanical, drive, model_check)
    modes, channels = _mechanical_modes(mechanical), _channels(optical)
    detunings = np.asarray(drive.detunings, dtype=np.float64)
    n_det, n_mech = detunings.size, len(modes)
    per_mode = {key: np.full((n_det, n_mech), math.nan) for key, _name, _rate in _COOLING_KEYS}
    photons, effective, laser = np.empty(n_det), np.empty(n_det), np.empty(n_det)
    margin, commutator = math.inf, 0.0
    lit = _lit_modes(optical, mechanical, drive, model_check)
    for index, detuning in enumerate(detunings):
        point = _linearise(optical, mechanical, channels, drive, detuning, model_check)
        photons[index], effective[index] = point['n_cav'], point['detuning_effective']
        laser[index] = point['laser_frequency']
        system = point['system']
        covariance = system.covariance if system is not None else point['model'].steady_covariance()
        margin = min(margin, _uncertainty_margin(covariance))
        commutator = max(commutator, point['gaussian'].commutator_residual())
        for column, mode in enumerate(modes):
            numbers = system.mode_results(mode.name)
            for key, name, rate in _COOLING_KEYS:
                per_mode[key][index, column] = _TWO_PI * numbers[name] if rate else numbers[name]
    occupation = per_mode['occupation']
    return {'photon_number': photons, 'detuning_effective': effective, 'laser_frequency': laser, **per_mode,
            'sideband_asymmetry': occupation / (occupation + 1.0),
            'thermal_occupation': np.array([mode.n_thermal for mode in _mechanical_modes(lit[0])], dtype=np.float64),
            **_bath_in_light(mechanical, lit), 'uncertainty_margin': margin, 'commutator_residual': commutator,
            'mode_names': [mode.name for mode in modes]}


# ---- absorbed light that heats and pushes (quantum.photothermal: its header) ----
_HEAT_KEYS = (('heat_damping', 'heat_damping', True), ('heat_spring', 'heat_spring', True),
              ('absorption_noise_occupation', 'absorption_noise_occupation', False))


def heat_onset(kappa, omega, gamma, g0, heat_in_phase, heat_delayed) -> float:
    """Photons in the resonator at which a mode starts to oscillate by itself with the laser half a linewidth beside the
    resonance, > 0 on the blue side (laser above it), < 0 on the red one, inf where the light has no effect (rates and
    frequencies in rad/s; first order in the light)."""
    return quantum.signed_onset_photon_number(g0, kappa, omega, gamma, quantum.heat_number(heat_in_phase, heat_delayed))


def oscillation_in_prompt_light(response, kappa, detuning, photons, start, static=0.0) -> tuple:
    """(amplitude of the resonance, omega of the wave [rad/s], mean photon number) of the steady self-oscillation where
    the light follows the vibration without delay, as in a run in time; amplitude 0: it does not grow. Arguments as in
    quantum.oscillation, response in exp(+j omega t). RuntimeError where the balance is not found."""
    # every number of the light (kappa, detuning, shifts) times _PROMPT takes its delay out: omega / kappa -> 0
    steady = quantum.oscillation(lambda omega: _PROMPT * response(omega), _PROMPT * kappa, _PROMPT * detuning, photons,
                                 start, static=_PROMPT * static)
    return steady.amplitude / _PROMPT, steady.omega, steady.photons


def heat_absorption_rate(optical, waves) -> float:
    """kappa_abs [rad/s] of the light behind the heat forces of `waves` (MechanicalModeData or RunningWaveData), from
    their absorbed_power_per_photon, else from the loss budget; ValueError where it is unknown, differs between waves or
    is more than the loss beside the ports."""
    label = f"optical mode {optical.mode} of '{optical.physics}'"
    powers = [wave.absorbed_power_per_photon for wave in waves if wave.heated and wave.absorbed_power_per_photon > 0.0]
    if powers:
        _require(max(powers) - min(powers) <= 1e-6 * max(powers),
                 f'{label}: the heat forces belong to different absorbed powers per photon, {min(powers):.6g} to '
                 f'{max(powers):.6g} W: one resonance absorbs at one rate. Give every heat force the same absorption '
                 'rate')
        rate, unknown = powers[0] / (HBAR * optical.omega), ''
    else:
        rate, unknown = optical.absorption_rate()
    _require(rate, f'{label}: the absorbed light heats, but how fast the light is absorbed is not known'
                   + (f' ({unknown})' if unknown else ' (the loss budget finds none)') + ': give the absorption rate')
    internal = sum(value for name, value, _kind in optical.channel_rates() if name == INTERNAL_CHANNEL)
    _require(rate <= internal + _BUDGET_SLACK * optical.kappa,
             f'{label}: the absorption {rate / _TWO_PI:.4g} Hz behind the heat is more than the loss beside the ports, '
             f'{internal / _TWO_PI:.4g} Hz: raise the linewidth, or lower the absorption rate or the external '
             'linewidth')
    return min(rate, internal)


def _heated_channels(optical, waves) -> tuple:
    """_channels with the internal loss split into ABSORBED_CHANNEL and OTHER_LOSS_CHANNEL."""
    rate = heat_absorption_rate(optical, waves)
    channels = []
    for channel in _channels(optical):
        if channel.name != INTERNAL_CHANNEL:
            channels.append(channel)
            continue
        channels.append(quantum.DecayChannel(ABSORBED_CHANNEL, rate / _TWO_PI, 'absorption'))
        if channel.kappa - rate > _ROUNDOFF * optical.kappa:
            channels.append(quantum.DecayChannel(OTHER_LOSS_CHANNEL, (channel.kappa - rate) / _TWO_PI, 'radiation'))
    return tuple(channels)


def _refuse_heat(mechanical, what, model_check) -> None:
    """Refusal of a calculation that knows radiation pressure alone."""
    names = [f"{mode.mode} of '{mode.physics}'" for mode in mechanical if mode.heated]
    if names:
        model_check.refuse(f'{what} leaves out the heat of the absorbed light, which also pushes vibration mode '
                           f"{', '.join(names)}. Read cooling and damping from the drive, or switch the heating off",
                           HEAT_LEFT_OUT, key=('heat left out', what))


def _heated_cooling(optical, mechanical, drive, model_check) -> dict:
    """cooling with the force of the heat (quantum.PhotothermalSystem): the same keys, 'optical_damping',
    'optical_spring', their '_rates' and the occupations now of radiation pressure and heat together (anti_stokes_rate
    and stokes_rate stay those of radiation pressure), and per detuning and mode 'heat_damping', 'heat_spring' [rad/s]
    (the part the heat adds), 'absorption_noise_occupation' (part of occupation_backaction from the randomness of the
    absorption), 'oscillation_shift' [rad/s] (peak shift of the resonance in the steady oscillation of a mode that grows
    by itself, the laser held at its detuning from the mean resonance; 0: it does not), 'onset_photon_number' and
    'onset_power' [W] (first order; inf: the light damps it); 'absorption_rate' [rad/s], 'notes' (texts). A detuning
    with a growing mode keeps its row without occupations (nan); more than one growing mode, or a jump:
    oscillation_shift nan too. 'uncertainty_margin' is then that of the other detunings, nan without any."""
    if drive.detuning_reference != 'effective':
        model_check.refuse(*BARE_WITH_HEAT)
    if float(np.linalg.eigvalsh(drive.input_covariance)[0]) < 0.5 - 1e-9:
        model_check.refuse(*SQUEEZED_WITH_HEAT)
    modes, channels = _mechanical_modes(mechanical), _heated_channels(optical, mechanical)
    heat = {name.name: (mode.heat_in_phase, mode.heat_delayed) for name, mode in zip(modes, mechanical)}
    absorbed = next(channel.kappa for channel in channels if channel.name == ABSORBED_CHANNEL)
    detunings = np.asarray(drive.detunings, dtype=np.float64)
    keys = _COOLING_KEYS + _HEAT_KEYS
    per_mode = {key: np.full((detunings.size, len(modes)), math.nan) for key in (
        *(key for key, _, _ in keys), 'oscillation_shift', 'onset_photon_number', 'onset_power')}
    points = {key: np.empty(detunings.size) for key in ('photon_number', 'detuning_effective', 'laser_frequency')}
    margins, commutator, notes = [], 0.0, []
    lit = _lit_modes(optical, mechanical, drive, model_check)
    for index, detuning in enumerate(detunings):
        state = quantum.classical_steady_state(optical.omega / _TWO_PI, optical.kappa, optical.kappa_external,
                                               drive.power, float(detuning) / _TWO_PI, quantum.static_pull(modes),
                                               drive.detuning_reference, 'lowest')
        delta, photons = state['detuning_effective'], state['n_cav']
        points['photon_number'][index], points['detuning_effective'][index] = photons, delta
        points['laser_frequency'][index] = state['omega_laser']
        modes = _mechanical_modes(lit[index])
        covariance = quantum.rotated_input(drive.input_covariance, math.atan2(delta, -0.5 * optical.kappa))
        system = quantum.PhotothermalSystem(
            [dataclasses.replace(channel, input_covariance=covariance) if channel.name == optical.port else channel
             for channel in channels], modes, heat, photons, delta / _TWO_PI, ABSORBED_CHANNEL, model_check)
        commutator = max(commutator, system.commutator_residual())
        for column, (mode, zeta) in enumerate(zip(modes, system.zeta.values())):
            numbers = system.mode_results(mode.name)
            for key, name, rate in keys:
                per_mode[key][index, column] = _TWO_PI * numbers[name] if rate else numbers[name]
            onset = quantum.onset_photon_number(mode.g0_angular, optical.kappa, delta, mode.omega, mode.gamma, zeta)
            per_mode['onset_photon_number'][index, column] = onset
            per_mode['onset_power'][index, column] = drive.power * onset / photons
        if system.growing or system.lost:
            swing, note = _oscillation(system, modes, mechanical)
            onset = min((per_mode['onset_power'][index, column] for column, mode in enumerate(modes)
                         if mode.name in system.growing), default=math.inf)
            notes.append(f'at a detuning of {detuning / _TWO_PI:.6g} Hz {note}'
                         + (f'. Onset at about {onset:.3g} W' if onset < drive.power else ''))
            per_mode['oscillation_shift'][index] = swing
        else:
            per_mode['oscillation_shift'][index] = 0.0
            margins.append(system.uncertainty_margin())
    occupation = per_mode['occupation']
    return {**points, **per_mode, 'sideband_asymmetry': occupation / (occupation + 1.0),
            'thermal_occupation': np.array([mode.n_thermal for mode in _mechanical_modes(lit[0])], dtype=np.float64),
            **_bath_in_light(mechanical, lit),
            'uncertainty_margin': min(margins, default=math.nan), 'commutator_residual': commutator,
            'mode_names': [mode.name for mode in modes], 'absorption_rate': absorbed, 'notes': notes}


def _oscillation(system, modes, mechanical) -> tuple:
    """(peak shift of the resonance per mode [rad/s], text of what grows) of a PhotothermalSystem without a state of
    rest."""
    lost = np.full(len(modes), math.nan)
    names = {mode.name: f"vibration mode {data.mode} of '{data.physics}'" for mode, data in zip(modes, mechanical)}
    growing = ' and '.join(names[name] for name in system.growing)
    if system.lost:
        return lost, 'the light has no steady state (its own push or heat makes it jump): no occupations'
    if len(system.growing) > 1:
        return lost, (f'{growing} grow by themselves: no occupations, and no amplitude, because which of them wins is '
                      'not calculated')
    try:
        found = system.oscillation()
    except (quantum.UnstableSystemError, RuntimeError) as error:
        return lost, f'{growing} grows by itself: no occupations, and its amplitude was not found ({error})'
    swing = np.array([found.amplitude if mode.name in system.growing else 0.0 for mode in modes])
    return swing, (f'{growing} grows by itself until it moves the resonance by +-{found.amplitude / _TWO_PI:.4g} Hz '
                   f'({found.amplitude / system.kappa:.3g} linewidths): no occupations')


# ---- light scattered into the counter-propagating wave (quantum.counter_propagating: its header) ----
@dataclass(frozen=True, eq=False)
class RunningWaveData:
    """One wave running around the axis that turns the driven light around: mode = number of the solved wave, with_light
    = it runs with the forward light (False: its partner that runs the other way), rate = the vacuum scattering rate
    g."""
    physics: str
    mode: int
    with_light: bool
    omega: float                 # rad/s
    quality_factor: float
    rate: float                  # rad/s, >= 0
    bath_temperature: float      # K
    heat_in_phase: float = 0.0   # MechanicalModeData: force of the absorbed light / of the light itself
    heat_delayed: float = 0.0
    absorbed_power_per_photon: float = 0.0   # W
    heat_stated: bool = False
    heating_per_photon: float = 0.0          # K (MechanicalModeData)
    steady_photons: float = 0.0              # (MechanicalModeData)

    def __post_init__(self):
        _check_heat(f"wave {self.mode} of '{self.physics}'", self)

    @property
    def heated(self) -> bool:
        """The absorbed light heats and pushes this wave."""
        return self.heat_in_phase != 0.0 or self.heat_delayed != 0.0

    @property
    def name(self) -> str:
        """Unique name: '<physics>:<mode>:with' / ':against'."""
        return f"{self.physics}:{self.mode}:{'with' if self.with_light else 'against'}"


@dataclass(frozen=True, eq=False)
class ScatteringDriveData:
    """A laser on a resonance whose light the waves turn around: power and backward_power [W] at the port, detunings
    (n_det,) [rad/s] (main detuning first) from the resonance as the light holds it, mode_splitting [rad/s] = the
    distance of the two peaks that a fixed roughness makes of the resonance, wave_splitting [rad/s] that of the two an
    uneven rim makes of each pair of waves without a flow."""
    power: float
    detunings: np.ndarray
    backward_power: float = 0.0
    mode_splitting: float = 0.0
    wave_splitting: float = 0.0


def _scattering_system(optical, waves, drive, detuning, model_check):
    """quantum.CounterPropagatingLight at one detuning [rad/s]: rad/s -> Hz here."""
    behind = {(wave.physics, wave.mode): wave.name for wave in waves if not wave.with_light}
    uneven = [(wave.name, behind[wave.physics, wave.mode], float(drive.wave_splitting) / _TWO_PI)
              for wave in waves if wave.with_light] if drive.wave_splitting else ()
    heated = any(wave.heated for wave in waves)
    return quantum.CounterPropagatingLight(
        optical.omega / _TWO_PI, _heated_channels(optical, waves) if heated else _channels(optical),
        [quantum.RunningWave(wave.name, wave.omega / _TWO_PI, wave.quality_factor, wave.rate / _TWO_PI,
                             wave.bath_temperature, wave.with_light, wave.heat_in_phase, wave.heat_delayed)
         for wave in waves],
        optical.port, float(drive.power), float(detuning) / _TWO_PI, float(drive.backward_power),
        float(drive.mode_splitting) / _TWO_PI, uneven, model_check, ABSORBED_CHANNEL)


# scattering(): per detuning and wave, (result key, wave_numbers key, x 2 pi)
_WAVE_KEYS = (('coupling_rate', 'coupling_rate', True), ('optical_damping', 'optical_damping', True),
              ('optical_spring', 'optical_spring', True), ('occupation', 'occupation', False),
              ('heat_damping', 'heat_damping', True), ('heat_spring', 'heat_spring', True))


def scattering(optical, waves, drive, model_check=STRICT) -> dict:
    """The driven light and the running waves (list of RunningWaveData) that turn it around, at every detuning of
    `drive` (ScatteringDriveData): (n_det,) 'photon_number', 'photon_number_backward', 'threshold_power' [W, of the
    forward laser, the backward one in proportion; inf: no wave is amplified, nan: not found], 'turned_share' (photons
    in the sidebands / photons of the laser, inside the resonator), 'grating_shift' (/ kappa); (n_det, n_waves)
    'coupling_rate' g sqrt(n), 'optical_damping' (< 0: amplified), 'optical_spring' [rad/s], 'occupation',
    'sideband_rate' [photons / s leaving backwards through the port in the sidebands of that wave], 'heat_damping' and
    'heat_spring' [rad/s] (the part that the heat of the absorbed light adds, 0 without); floats
    'uncertainty_margin' (nan: every point above threshold) and 'commutator_residual'; 'lines' {wave name: [(frequency,
    linewidth)] [Hz]} at the main detuning, two where drive.wave_splitting couples the pair (damping and spring are then
    those of the wave on an even rim). Above threshold turned_share,
    occupation and sideband_rate are nan."""
    detunings = np.asarray(drive.detunings, dtype=np.float64)
    per_wave = {key: np.full((detunings.size, len(waves)), math.nan)
                for key in (*(name for name, _, _ in _WAVE_KEYS), 'sideband_rate')}
    points = {key: np.full(detunings.size, math.nan) for key in (
        'photon_number', 'photon_number_backward', 'threshold_power', 'turned_share', 'grating_shift')}
    margins, commutator = [], 0.0
    for index, detuning in enumerate(detunings):
        system = _scattering_system(optical, waves, drive, detuning, model_check)
        if index == 0:
            lines = {wave.name: system.lines(wave.name) for wave in waves}
        points['photon_number'][index], points['photon_number_backward'][index] = system.photon_numbers
        points['threshold_power'][index] = float(drive.power) * system.threshold_factor()
        points['grating_shift'][index] = system.grating_shift
        commutator = max(commutator, system.system.commutator_residual())
        if system.stable:
            points['turned_share'][index] = system.turned_share
            margins.append(_uncertainty_margin(system.covariance))
        for column, wave in enumerate(waves):
            numbers = system.wave_numbers(wave.name)
            for key, name, rate in _WAVE_KEYS:
                per_wave[key][index, column] = _TWO_PI * numbers[name] if rate else numbers[name]
            if system.stable:
                per_wave['sideband_rate'][index, column] = sum(
                    line['rate'] for line in system.sidebands(wave.name) if line['direction'] == 'backward')
    return {**points, **per_wave, 'lines': lines, 'uncertainty_margin': min(margins, default=math.nan),
            'commutator_residual': commutator}


def scattered_spectra(optical, waves, drive, frequencies, resolve_lines, model_check=STRICT) -> dict:
    """Light leaving the port at the main detuning of `drive` (below threshold): 'frequencies' [Hz] > 0, the distance
    from the laser (`frequencies`; resolve_lines: with further ones inside their range that resolve the line of each
    wave), 'flux' {(direction, side): (n_f,) photons / s / Hz without the laser's own line}, side 'red' (below the
    laser) or 'blue'; 'lines' (quantum.CounterPropagatingLight.sidebands of every wave, with its 'physics', 'mode',
    'wave'), 'photon_number', 'uncertainty_margin', 'commutator_residual', 'output_commutator_error'."""
    system = _scattering_system(optical, waves, drive, np.asarray(drive.detunings)[0], model_check)
    system.model.check_stable()
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if resolve_lines:
        found = system.line_frequencies()
        frequencies = np.union1d(frequencies, found[(found >= frequencies[0]) & (found <= frequencies[-1])])
    flux = {(direction, side): system.output_flux(sign * frequencies, direction)
            for direction in ('backward', 'forward') for side, sign in (('red', -1.0), ('blue', 1.0))}
    lines = [{'physics': wave.physics, 'mode': wave.mode, 'wave': 'with' if wave.with_light else 'against', **line}
             for wave in waves for line in system.sidebands(wave.name)]
    both_sides = np.concatenate([-frequencies, frequencies])
    return {'frequencies': frequencies, 'flux': flux, 'lines': lines, 'photon_number': system.photon_numbers[0],
            'uncertainty_margin': _uncertainty_margin(system.covariance),
            'commutator_residual': system.system.commutator_residual(),
            'output_commutator_error': system.model.output_commutator_error(both_sides)}


def _wrap_half_turn(angle):
    """Angle(s) [rad] folded into (-pi/2, pi/2] (a quadrature and its negative are one quadrature)."""
    return angle - math.pi * np.ceil(angle / math.pi - 0.5)


def _readout_port(optical, channels, readout) -> str:
    """The detected port name ('' = the drive port); ValueError for a port that is no channel."""
    port = readout.port or optical.port
    names = [channel.name for channel in channels if channel.name != INTERNAL_CHANNEL]
    _require(port in names, f"readout port '{port}' is not an open port of optical mode {optical.mode} of "
                            f"'{optical.physics}'; ports: {', '.join(names)}")
    return port


def readout_spectra(optical, mechanical, drive_index, drive, readout, frequencies, model_check=STRICT) -> dict:
    """Homodyne noise of the light leaving readout.port ('' = the drive port) at detuning drive.detunings[drive_index]
    (ReadoutData: angle from that port's output carrier amplitude quadrature, efficiency eta), at the analysis
    frequencies f [Hz] ((n_f,) float64 >= 0, W = 2 pi f), one cross-spectrum evaluation over every f -> dict of (n_f,)
    float64 arrays: 'output_noise' at the readout angle, 'output_noise_min' / 'output_noise_max' over the angle and
    'optimal_angle' [rad, (-pi/2, pi/2], output carrier frame] of the minimum [shot-noise units, vacuum 1: eta 2 u^T S
    u + 1 - eta]; with mechanical modes the displacement budget of readout.reference_mode at the readout angle (the
    other modes left out; ValueError for a quadrature blind to the motion): 'displacement_imprecision',
    'displacement_backaction', 'displacement_thermal', 'displacement_zero_point', 'displacement_cross',
    'displacement_total' (= the measured noise referred to motion), 'displacement_sql' (2 hbar |chi_eff|)
    [m^2/Hz, one-sided, symmetrised], 'susceptibility' [m/N]; floats 'photon_number', 'detuning_effective' [rad/s],
    'carrier_phase' [rad], 'uncertainty_margin', 'commutator_residual' (drift / input commutator of the Lindblad
    part) and 'output_commutator_error' (max |T J T^dag - J| over f; None with a Brownian bath, which has no white
    commutator)."""
    modes, channels = _mechanical_modes(mechanical), _channels(optical)
    frequencies = np.asarray(frequencies, dtype=np.float64).reshape(-1)
    _require(frequencies.size >= 1 and np.all(np.isfinite(frequencies)) and np.all(frequencies >= 0.0),
             f'readout analysis frequencies must be a non-empty finite array >= 0 Hz, got {frequencies!r}')
    _refuse_heat(mechanical, 'the readout', model_check)
    detunings = np.asarray(drive.detunings, dtype=np.float64)
    _require(0 <= int(drive_index) < detunings.size, f'drive_index {drive_index!r} outside the {detunings.size} '
                                                     'drive detunings')
    port = _readout_port(optical, channels, readout)
    point = _linearise(optical, mechanical, channels, drive, detunings[int(drive_index)], model_check)
    model, phase = point['model'], point['phases'][port]
    angle, efficiency = float(readout.angle) + phase, float(readout.efficiency)
    spectrum = 2.0 * model.output_spectrum(frequencies, [port])   # (n_f, 2, 2) shot-noise units
    u = np.array([math.cos(angle), math.sin(angle)])
    extremes = quantum.extremes_over_angle(spectrum)
    result = {'output_noise': efficiency * np.einsum('i,fij,j->f', u, spectrum, u).real + 1.0 - efficiency,
              'output_noise_min': efficiency * extremes['min'] + 1.0 - efficiency,
              'output_noise_max': efficiency * extremes['max'] + 1.0 - efficiency,
              'optimal_angle': _wrap_half_turn(np.asarray(extremes['min_angle'], dtype=np.float64) - phase),
              'photon_number': point['n_cav'], 'detuning_effective': point['detuning_effective'],
              'carrier_phase': phase}
    system = point['system']
    covariance = system.covariance if system is not None else model.steady_covariance()
    result['uncertainty_margin'] = _uncertainty_margin(covariance)
    result['commutator_residual'] = point['gaussian'].commutator_residual()
    lindblad = all(mode.bath == 'lindblad' for mode in modes)
    result['output_commutator_error'] = model.output_commutator_error(frequencies) if lindblad else None
    if modes:
        _require(1 <= int(readout.reference_mode) <= len(modes),
                 f'readout reference_mode {readout.reference_mode!r} outside the {len(modes)} coupled mode(s)')
        try:
            budget = system.noise_budget(modes[int(readout.reference_mode) - 1].name, port, frequencies, angle,
                                         efficiency)
        except ValueError as error:
            raise ValueError(f'displacement budget at the readout quadrature {math.degrees(readout.angle):.6g} deg of '
                             f"port '{port}': {error}") from None
        for key, name in (('displacement_imprecision', 'imprecision'), ('displacement_backaction', 'backaction'),
                          ('displacement_thermal', 'thermal'), ('displacement_zero_point', 'zero_point'),
                          ('displacement_cross', 'cross'), ('displacement_total', 'measured'),
                          ('displacement_sql', 'sql'), ('susceptibility', 'susceptibility')):
            result[key] = np.asarray(budget[name], dtype=np.float64)
    return result


def default_feedback_dampings(mechanical_mode) -> np.ndarray:
    """FEEDBACK_SCAN_POINTS log-spaced feedback dampings [rad/s] of a MechanicalModeData: 0.01 Gamma_m up to the smaller
    of 1e6 Gamma_m and 0.1 Omega_m (ValueError when that leaves no range: Q below 0.1)."""
    low, high = 1e-2 * mechanical_mode.gamma, min(1e6 * mechanical_mode.gamma, 0.1 * mechanical_mode.omega)
    _require(high > low, f"vibration mode {mechanical_mode.mode} of '{mechanical_mode.physics}': no feedback damping "
                         f'range (Q = {mechanical_mode.quality_factor!r}): give the dampings')
    return np.geomspace(low, high, FEEDBACK_SCAN_POINTS)


def feedback(optical, mechanical, drive, readout, mode_index, dampings, filter_bandwidth,
             model_check=STRICT) -> dict:
    """Cold-damping feedback on mechanical mode mechanical[mode_index] (0-based) from the homodyne photocurrent of the
    readout (ReadoutData: port, angle, efficiency) at the main detuning drive.detunings[0], through a derivative
    low-pass filter of bandwidth filter_bandwidth [rad/s] (0 = 30 x the mechanical frequency), at the feedback dampings
    Gamma_fb [rad/s] ((n_g,) float64 > 0; empty = default_feedback_dampings) -> dict: 'dampings' (n_g,) [rad/s] used,
    'occupation' (closed loop, Lyapunov), 'realised_damping' and 'oscillator_frequency' [rad/s] (closed-loop
    eigenvalue of the mode), 'occupation_rotating_wave' (the rotating-wave closed form with the optical damping folded
    into Gamma_m, backaction rate A_+ and efficiency eta kappa_port / kappa: exact at zero detuning), all (n_g,);
    floats 'conditional_occupation' (Riccati: the best estimate any filter of the same record gives) and its
    'conditional_occupation_rotating_wave', 'optimal_damping' [rad/s] and 'minimum_occupation' (bounded search in log
    Gamma_fb between the smallest and largest damping, or the best scan point), 'optimum_at_edge' (bool),
    'optimal_damping_rotating_wave', 'minimum_occupation_rotating_wave', 'measurement_limit' ((1 / sqrt(eta_eff) - 1) /
    2), 'efficiency' (eta_eff), 'backaction_rate' A_+ [1/s], 'filter_bandwidth' [rad/s], 'uncertainty_margin' (over
    every closed loop and the conditional state). 'warnings' (texts: a readout carrying the motion more than 60
    degrees out of phase, the same for every damping). ValueError for a readout without any motion or an unstable
    closed loop (naming the damping)."""
    from scipy.optimize import minimize_scalar
    modes, channels = _mechanical_modes(mechanical), _channels(optical)
    _require(0 <= int(mode_index) < len(modes), f'feedback mode_index {mode_index!r} outside the {len(modes)} coupled '
                                                'mechanical mode(s)')
    _refuse_heat(mechanical, 'feedback cooling', model_check)
    port = _readout_port(optical, channels, readout)
    point = _linearise(optical, mechanical, channels, drive, float(np.asarray(drive.detunings, dtype=np.float64)[0]),
                       model_check)
    record, mode = mechanical[int(mode_index)], point['modes'][int(mode_index)]
    dampings = np.asarray(dampings if dampings is not None else (), dtype=np.float64).reshape(-1)
    if dampings.size == 0:
        dampings = default_feedback_dampings(_in_light([record], [point['n_cav']], model_check)[0][0])
    _require(np.all(np.isfinite(dampings)) and np.all(dampings > 0.0),
             f'feedback dampings must be finite > 0 rad/s, got {dampings!r}')
    _require(_finite(filter_bandwidth) and filter_bandwidth >= 0.0,
             f'feedback filter_bandwidth {filter_bandwidth!r} rad/s must be finite >= 0 (0 = 30 x Omega_m)')
    model, system = point['model'], point['system']
    angle, efficiency = float(readout.angle) + point['phases'][port], float(readout.efficiency)
    bandwidth = float(filter_bandwidth) or None

    def closed_loop(damping):
        try:
            return quantum.cold_damping(model, mode.name, port, float(damping), angle, efficiency, bandwidth)
        except ValueError as error:   # UnstableSystemError included
            raise ValueError(f"feedback_cooling of vibration mode {record.mode} of '{record.physics}' at feedback "
                             f'damping {damping / _TWO_PI:.6g} Hz (readout {math.degrees(readout.angle):.6g} deg of '
                             f"port '{port}'): {error}") from None

    loops = [closed_loop(damping) for damping in dampings]
    occupations = np.array([loop['occupation'] for loop in loops], dtype=np.float64)
    margin = min(_uncertainty_margin(loop['covariance'][:loop['model'].n_quantum, :loop['model'].n_quantum])
                 for loop in loops)
    conditional = quantum.conditional_state(model, mode.name, [(port, angle, efficiency)])
    margin = min(margin, _uncertainty_margin(conditional['covariance']))
    best = int(np.argmin(occupations))
    optimal, minimum = float(dampings[best]), float(occupations[best])
    low, high = math.log(float(dampings.min())), math.log(float(dampings.max()))
    if high > low:
        search = minimize_scalar(lambda value: closed_loop(math.exp(value))['occupation'], bounds=(low, high),
                                 method='bounded', options={'xatol': 1e-4})
        if float(search.fun) < minimum:
            optimal, minimum = math.exp(float(search.x)), float(search.fun)
    at_edge = optimal <= float(dampings.min()) * (1.0 + 1e-3) or optimal >= float(dampings.max()) * (1.0 - 1e-3)
    numbers = system.mode_results(mode.name)
    backaction, optical_damping = _TWO_PI * numbers['stokes_rate'], _TWO_PI * numbers['optical_damping']
    port_rate = next(channel.kappa for channel in channels if channel.name == port)
    effective = efficiency * port_rate / sum(channel.kappa for channel in channels)
    damping = mode.gamma + optical_damping
    nan_scan = np.full(dampings.size, math.nan)
    result = {'dampings': dampings, 'occupation': occupations,
              'realised_damping': np.array([loop['damping'] for loop in loops], dtype=np.float64),
              'oscillator_frequency': np.array([loop['frequency'] for loop in loops], dtype=np.float64),
              'conditional_occupation': float(conditional['occupation']), 'optimal_damping': optimal,
              'minimum_occupation': minimum, 'optimum_at_edge': bool(at_edge),
              'measurement_limit': quantum.minimum_occupation(effective), 'efficiency': effective,
              'backaction_rate': backaction, 'filter_bandwidth': float(loops[0]['filter_bandwidth']),
              'warnings': loops[0]['warnings'], 'uncertainty_margin': margin, 'occupation_rotating_wave': nan_scan,
              'conditional_occupation_rotating_wave': math.nan, 'optimal_damping_rotating_wave': math.nan,
              'minimum_occupation_rotating_wave': math.nan}
    if backaction > 0.0 and damping > 0.0:   # no reference without light on the mode or without net damping
        thermal = mode.gamma * mode.n_thermal / damping
        reference = quantum.optimal_feedback_damping_rwa(damping, thermal, backaction, effective)
        result.update(
            occupation_rotating_wave=np.array([quantum.cold_damping_occupation_rwa(damping, thermal, backaction, value,
                                                                                   effective)
                                               for value in dampings], dtype=np.float64),
            conditional_occupation_rotating_wave=quantum.conditional_occupation_rwa(damping, thermal, backaction,
                                                                                    effective),
            optimal_damping_rotating_wave=reference,
            minimum_occupation_rotating_wave=quantum.cold_damping_occupation_rwa(damping, thermal, backaction,
                                                                                 reference, effective))
    return result


def _analysis_frequencies(frequencies, label) -> np.ndarray:
    frequencies = np.asarray(frequencies, dtype=np.float64).reshape(-1)
    _require(frequencies.size >= 1 and np.all(np.isfinite(frequencies)) and np.all(frequencies >= 0.0),
             f'{label}: analysis frequencies must be a non-empty finite array >= 0 Hz, got {frequencies!r}')
    return frequencies


def _prefixed(prefix, channels) -> tuple:
    """The DecayChannels renamed '<prefix>:<name>' (the signal and idler channels of a pair must differ)."""
    return tuple(quantum.DecayChannel(f'{prefix}:{channel.name}', channel.linewidth, channel.kind)
                 for channel in channels)


def _noise_db(values, name, label) -> np.ndarray:
    """10 log10 of a detected noise (n_f,) [SNU]; RuntimeError for a value that is not finite > 0 (no physical state
    gives one)."""
    values = np.asarray(values, dtype=np.float64)
    if not (np.all(np.isfinite(values)) and np.all(values > 0.0)):
        raise RuntimeError(f'{label}: {name} not finite > 0 (min {float(np.min(values))!r} shot-noise units)')
    return np.atleast_1d(quantum.to_db(values)).astype(np.float64)


def _source_spectra(source, port, frequencies, readout, phase, label, model_check) -> dict:
    """Detected spectra of output `port` of a quantum.LightSource with readout.efficiency: 'squeezed_noise' /
    'antisqueezed_noise' (min / max over the angle) and 'optimal_angle' [rad, (-pi/2, pi/2], the readout frame: the
    model angle minus phase], 'output_noise' at readout.angle (+ phase into the model frame), their '_db', the
    efficiencies and the conservation numbers (uncertainty_margin, commutator_residual, output_commutator_error)."""
    source.model.model_check = model_check   # before its covariance is solved
    efficiency = float(readout.efficiency)
    extremes = source.optimal(port, frequencies, efficiency)
    result = {'squeezed_noise': np.asarray(extremes['min'], dtype=np.float64),
              'antisqueezed_noise': np.asarray(extremes['max'], dtype=np.float64),
              'optimal_angle': _wrap_half_turn(np.asarray(extremes['min_angle'], dtype=np.float64) - phase),
              'output_noise': np.asarray(source.spectrum(port, frequencies, float(readout.angle) + phase, efficiency),
                                         dtype=np.float64)}
    for name in ('squeezed', 'antisqueezed', 'output'):
        result[f'{name}_db'] = _noise_db(result[f'{name}_noise'], f'{name} noise', label)
    escape = float(source.escape_efficiency(port))
    result.update(escape_efficiency=escape, total_efficiency=escape * efficiency, carrier_phase=float(phase),
                  uncertainty_margin=_uncertainty_margin(source.covariance),
                  commutator_residual=float(source.system.commutator_residual()),
                  output_commutator_error=float(source.model.output_commutator_error(frequencies)),
                  gain_rate=float(source.gain_rate), pump_parameter=float(source.pump_parameter))
    return result


def parametric_squeezing(signal, readout, frequencies, process, pump_parameter=None, pump=None, idler=None,
                         signal_detuning=0.0, model_check=STRICT) -> dict:
    """chi2 squeezed light below threshold (header 'Pump chain'): process 'degenerate' (signal OpticalModeData) or
    'nondegenerate' (signal and idler OpticalModeData, the same port name; channels named 'signal:<channel>' /
    'idler:<channel>'), driven by exactly one of pump_parameter sigma (>= 0) and pump (PumpData), signal_detuning
    Delta_s [rad/s] (frame: half the pump laser; non-degenerate: Delta_s = Delta_i), detected at readout.port ('' = the
    signal port) with readout.efficiency, readout.angle in the gain frame, analysis frequencies f [Hz] -> dict:
    (n_f,) float64 'squeezed_noise', 'antisqueezed_noise', 'output_noise' (at readout.angle) [SNU] with their '_db',
    'optimal_angle' [rad]; non-degenerate also 'joint_squeezed_noise' / 'joint_antisqueezed_noise' ((X_s -+ X_i) /
    sqrt 2 at gain-frame angle 0) with 'joint_squeezed_db' and 'duan_sum' (S(X_s - X_i) + S(P_s + P_i), < 2:
    entangled), float 'log_negativity' (intracavity); floats 'pump_parameter', 'threshold_pump_parameter' (sigma_th),
    'threshold_power' [W] (P_1 sigma_th^2; None with pump_parameter), 'pump_photon_number' (None likewise),
    'gain_rate' [rad/s], 'escape_efficiency', 'total_efficiency', 'carrier_phase' (0), 'uncertainty_margin',
    'commutator_residual', 'output_commutator_error'. ValueError at or above threshold (naming the pump power and the
    threshold power, or the pump parameter and its threshold)."""
    label = f'{process} parametric source'
    _require(process in CHI2_SOURCE_PROCESSES, f"parametric source process {process!r}; valid: "
                                               f"{', '.join(CHI2_SOURCE_PROCESSES)} (kerr: kerr_squeezing)")
    _require((pump_parameter is None) != (pump is None), f'{label}: give exactly one of pump_parameter and pump')
    _require(isinstance(readout, ReadoutData), f'{label}: readout must be ReadoutData, got {readout!r}')
    _require(_finite(signal_detuning), f'{label}: signal detuning {signal_detuning!r} rad/s must be finite')
    frequencies = _analysis_frequencies(frequencies, label)
    channels = _channels(signal)
    port = _readout_port(signal, channels, readout)
    kappa_s = sum(channel.kappa for channel in channels)
    pair = process == 'nondegenerate'
    if pair:
        idler_channels = _channels(idler)
        _require(idler.port == signal.port, f"{label}: the idler port '{idler.port}' differs from the signal port "
                                            f"'{signal.port}'")
        _readout_port(idler, idler_channels, readout)
        kappa_i = sum(channel.kappa for channel in idler_channels)
        scale = 0.5 * math.sqrt(kappa_s * kappa_i)
        threshold = quantum.nondegenerate_threshold(kappa_s, kappa_i, signal_detuning, signal_detuning)
    else:
        _require(idler is None, f'{label}: a degenerate source has no idler, got {idler!r}')
        scale = 0.5 * kappa_s
        threshold = math.sqrt(1.0 + (2.0 * signal_detuning / kappa_s) ** 2)
    gain = threshold_power = photons = None
    if pump is not None:
        _require(isinstance(pump, PumpData), f'{label}: pump must be PumpData, got {pump!r}')
        photons = pump.photon_number()
        rate = (1.0 if pair else 2.0) * pump.coupling_rate * math.sqrt(photons)   # rad/s: g |alpha_p| / eps
        sigma = rate / scale
        threshold_power = pump.power / sigma ** 2 * threshold ** 2   # P_1 sigma_th^2 (sigma^2 linear in P)
        _require(sigma < threshold, f'{label}: pump power {pump.power!r} W is at or above the oscillation threshold '
                                    f'{threshold_power!r} W (pump parameter {sigma:.6g}, threshold {threshold:.6g}): '
                                    'the below-threshold model does not apply; lower the pump power')
        gain = rate / _TWO_PI
    else:
        _require(_finite(pump_parameter) and pump_parameter >= 0.0,
                 f'{label}: pump_parameter {pump_parameter!r} must be finite >= 0')
        _require(pump_parameter < threshold, f'{label}: pump parameter {pump_parameter!r} is at or above the '
                                             f'threshold {threshold!r} (sqrt(P / P_th) = 1 at zero signal detuning): '
                                             'the below-threshold model does not apply; lower it')
        pump_parameter = float(pump_parameter)
    detuning = signal_detuning / _TWO_PI
    try:
        if pair:
            source = quantum.nondegenerate_parametric_oscillator(
                _prefixed(SIGNAL_PREFIX, channels), _prefixed(IDLER_PREFIX, idler_channels), pump_parameter, gain,
                detuning, detuning)
        else:
            source = quantum.degenerate_parametric_oscillator(channels, pump_parameter, gain, detuning)
    except quantum.UnstableSystemError as error:
        raise ValueError(f'{label}: {error}') from None
    detected = f'{SIGNAL_PREFIX}:{port}' if pair else port
    result = _source_spectra(source, detected, frequencies, readout, 0.0, label, model_check)
    result.update(threshold_pump_parameter=float(threshold), threshold_power=threshold_power,
                  pump_photon_number=photons)
    if pair:
        efficiency, partner = float(readout.efficiency), f'{IDLER_PREFIX}:{port}'
        result['joint_squeezed_noise'] = np.asarray(
            source.joint_spectrum(detected, partner, frequencies, 0.0, 0.0, -1.0, efficiency), dtype=np.float64)
        result['joint_antisqueezed_noise'] = np.asarray(
            source.joint_spectrum(detected, partner, frequencies, 0.0, 0.0, 1.0, efficiency), dtype=np.float64)
        result['joint_squeezed_db'] = _noise_db(result['joint_squeezed_noise'], 'joint squeezed noise', label)
        result['duan_sum'] = np.asarray(source.duan(detected, partner, frequencies, efficiency), dtype=np.float64)
        result['log_negativity'] = float(source.log_negativity())
    return result


def kerr_onset_power(optical, kerr_shift) -> float:
    """Pump power [W] at the drive port above which a Kerr mode can be bistable: hbar omega kappa^3 / (3 sqrt 3 |K|
    kappa_ex) (reached at a cold detuning of sqrt 3 kappa / 2 on the side the Kerr shift moves the resonance)."""
    return HBAR * optical.omega * optical.kappa ** 3 / (3.0 * math.sqrt(3.0) * abs(kerr_shift) * optical.kappa_external)


def kerr_squeezing(optical, kerr_shift, power, detuning, readout, frequencies, model_check=STRICT) -> dict:
    """Kerr squeezing of one mode (OpticalModeData) pumped through its port (optical.port) with power [W] at detuning
    Delta [rad/s] from the Kerr-shifted resonance (omega_L = omega_c + K n + Delta), kerr_shift K [rad/s per photon,
    signed; negative for n2 > 0], detected at readout.port ('' = the pump port) with readout.efficiency, readout.angle
    from that port's output carrier amplitude quadrature, analysis frequencies f [Hz] -> dict as parametric_squeezing
    for one mode ('optimal_angle' in the output carrier frame, 'carrier_phase' [rad] of the detected port,
    'pump_parameter' |K n| / (kappa / 2), 'threshold_pump_parameter' None, 'threshold_power' = the bistability onset
    kerr_onset_power) plus 'photon_number' n (n omega_L = kappa_ex P / (hbar (Delta^2 + kappa^2 / 4)), the positive
    root) and 'detuning_bare' Delta + K n [rad/s] (from the cold resonance). ValueError on the unstable middle branch
    (Delta (2 K n - Delta) >= kappa^2 / 4), naming the power and the onset."""
    label = 'Kerr source'
    _require(isinstance(readout, ReadoutData), f'{label}: readout must be ReadoutData, got {readout!r}')
    _require(_finite(kerr_shift) and kerr_shift != 0.0,
             f'{label}: Kerr shift {kerr_shift!r} rad/s per photon must be finite and non-zero (the n2 of the '
             'coupling)')
    _require(_finite(power) and power > 0.0, f'{label}: pump power {power!r} W must be finite > 0')
    _require(_finite(detuning), f'{label}: detuning {detuning!r} rad/s must be finite')
    frequencies = _analysis_frequencies(frequencies, label)
    channels = _channels(optical)
    port = _readout_port(optical, channels, readout)
    kappa = sum(channel.kappa for channel in channels)
    drive = optical.kappa_external * power / (HBAR * (detuning ** 2 + 0.25 * kappa ** 2))   # = n omega_L [1/s]
    base = optical.omega + detuning
    discriminant = base ** 2 + 4.0 * kerr_shift * drive
    _require(base > 0.0 and discriminant > 0.0, f'{label}: no steady state at pump power {power!r} W (the Kerr shift '
                                                'would exceed the optical frequency)')
    photons = 2.0 * drive / (base + math.sqrt(discriminant))   # K n^2 + (omega_c + Delta) n - drive = 0
    shift, onset = kerr_shift * photons, kerr_onset_power(optical, kerr_shift)
    unstable = (f'{label}: at pump power {power!r} W and detuning {detuning / _TWO_PI:.6g} Hz from the shifted '
                f'resonance the {photons:.6g} intracavity photons sit on the unstable middle branch of the bistable '
                f'response (the bistability sets in from {onset:.6g} W): lower the pump power or move the detuning')
    _require(detuning * (2.0 * shift - detuning) < 0.25 * kappa ** 2, unstable)
    try:
        source = quantum.kerr_squeezer(channels, kerr_shift / _TWO_PI, photons, detuning / _TWO_PI)
    except quantum.UnstableSystemError as error:
        raise ValueError(f'{unstable} ({error})') from None
    phase = _carrier_phases(photons, detuning, kappa, channels, optical.port)[port]
    result = _source_spectra(source, port, frequencies, readout, phase, label, model_check)
    result.update(threshold_pump_parameter=None, threshold_power=onset, pump_photon_number=None,
                  photon_number=photons, detuning_bare=detuning + shift)
    return result


def squeezing_transfer(transmission, squeezing_db, antisqueezing_db, detector_efficiency) -> dict:
    """Single-mode broadband squeezing through a lossy structure: transmission ((n,) float64 power fraction into the
    detected mode), input squeezing_db / antisqueezing_db (positive dB below / above shot noise; antisqueezing 0 = pure
    state), detector_efficiency (0, 1] -> dict of (n,) arrays: 'squeezing_db', 'antisqueezing_db' (out; negative =
    below shot noise), 'efficiency' (transmission x detector_efficiency). Each quadrature passes the pure loss channel
    V -> eta V + (1 - eta) (quantum.after_loss, vacuum in the lost port). ValueError for a transmission outside (0, 1]
    or not 1D, negative or non-finite dB values, antisqueezing below squeezing (uncertainty) or an efficiency outside
    (0, 1]."""
    transmission = np.asarray(transmission, dtype=np.float64)
    _require(transmission.ndim == 1 and transmission.size >= 1 and np.all(np.isfinite(transmission)),
             f'squeezing_transfer: transmission must be a non-empty finite 1D array, got shape {transmission.shape}')
    _require(bool(np.all(transmission > 0.0)) and bool(np.all(transmission <= 1.0)),
             f'squeezing_transfer: transmission must lie in (0, 1] (a passive path that reaches the detector), got '
             f'{float(np.min(transmission))!r} .. {float(np.max(transmission))!r}')
    for name, value in (('squeezing_db', squeezing_db), ('antisqueezing_db', antisqueezing_db)):
        _require(_finite(value) and value >= 0.0, f'squeezing_transfer: {name} {value!r} dB must be finite >= 0')
    _require(_finite(detector_efficiency) and 0.0 < detector_efficiency <= 1.0,
             f'squeezing_transfer: detector_efficiency {detector_efficiency!r} must lie in (0, 1]')
    antisqueezing = float(antisqueezing_db) if antisqueezing_db > 0.0 else float(squeezing_db)   # 0: pure state
    _require(antisqueezing >= squeezing_db, f'squeezing_transfer: antisqueezing {antisqueezing!r} dB below squeezing '
                                            f'{squeezing_db!r} dB violates the uncertainty relation')
    efficiency = np.array([quantum.total_efficiency(float(value), float(detector_efficiency))
                           for value in transmission], dtype=np.float64)
    squeezed_in, antisqueezed_in = quantum.from_db(-float(squeezing_db)), quantum.from_db(antisqueezing)
    squeezed = np.array([quantum.after_loss(squeezed_in, eta) for eta in efficiency], dtype=np.float64)
    antisqueezed = np.array([quantum.after_loss(antisqueezed_in, eta) for eta in efficiency], dtype=np.float64)
    return {'squeezing_db': np.atleast_1d(quantum.to_db(squeezed)).astype(np.float64),
            'antisqueezing_db': np.atleast_1d(quantum.to_db(antisqueezed)).astype(np.float64),
            'efficiency': efficiency}


LEVITATED_AXES = ('x', 'y', 'z')   # levitated(): x along the trap's polarisation, z along its beam


def _axis_values(values, name, allow_zero=False) -> np.ndarray:
    array = np.asarray(values[name], dtype=np.float64)
    _require(array.shape == (3,) and np.all(np.isfinite(array))
             and np.all(array >= 0.0 if allow_zero else array > 0.0),
             f"levitated: {name} must be three finite {'non-negative' if allow_zero else 'positive'} values (x, y, z), "
             f'got {array!r}')
    return array


def levitated(axes, gas, detection, dampings, model_check=STRICT) -> dict:
    """Levitated particle, one quantum.LevitatedAxis per centre-of-mass axis (x, y, z; LEVITATED_AXES): axes
    {'trap_frequency' (3,) rad/s, 'mass' kg, 'recoil_heating' (3,) quanta/s (photon recoil = the measurement
    backaction), 'detection_efficiency' (3,) the share of each axis's position information the collection optics
    gather}, gas {'damping' rad/s (Epstein: the caller's classical number), 'temperature' K}, detection
    {'detector_efficiency' (0, 1] after the collection optics}, feedback dampings Gamma_fb [rad/s] ((n_g,), may be
    empty) -> dict of float64 (3,) arrays: 'efficiency' (detection_efficiency x detector_efficiency: the efficiency of
    the homodyne position record), 'thermal_occupation' (gas n_th at the trap frequency), 'gas_heating' (Gamma_gas
    n_th) and 'total_heating' (+ recoil) [quanta/s], 'measurement_rate' (eta Gamma_rec) [1/s], 'imprecision_noise'
    [m^2/Hz] and 'backaction_noise' [N^2/Hz] (one-sided white spectra: hbar / (4 eta m Omega Gamma_rec) and 4 hbar m
    Omega Gamma_rec, product hbar^2 / eta), 'equilibrium_occupation' (no feedback: n_th + Gamma_rec / Gamma_gas, inf
    without gas), 'conditional_occupation' (state conditioned on the record, Riccati), 'optimal_damping' [rad/s] (the
    closed-loop optimum of cold damping, also beyond the rotating wave) and 'feedback_occupation' there (closed loop
    through the derivative filter, Lyapunov), 'optimal_damping_rotating_wave' [rad/s] (the rotating-wave closed form,
    meaningless once it nears the trap frequency), 'minimum_occupation' (1 / sqrt(eta) - 1) / 2;
    'occupation_scan' (3, n_g) the cold-damping occupation at
    each given damping. ValueError for an axis with no detected information (efficiency 0) or invalid numbers."""
    frequency = _axis_values(axes, 'trap_frequency')
    recoil = _axis_values(axes, 'recoil_heating')
    efficiency = _axis_values(axes, 'detection_efficiency', allow_zero=True) * float(detection['detector_efficiency'])
    mass = axes['mass']
    _require(_finite(mass) and mass > 0.0, f'levitated: mass {mass!r} kg must be finite > 0')
    gas_damping, temperature = gas['damping'], gas['temperature']
    _require(_finite(gas_damping) and gas_damping >= 0.0 and _finite(temperature) and temperature >= 0.0,
             f'levitated: gas damping {gas_damping!r} rad/s and temperature {temperature!r} K must be finite >= 0')
    for axis, value in zip(LEVITATED_AXES, efficiency):
        _require(0.0 < value <= 1.0, f'levitated: axis {axis} is detected with efficiency {value!r}: it must lie in '
                                     '(0, 1] (no position information reaches the detector otherwise; widen the '
                                     'aperture, change the detection side or scheme)')
    dampings = np.asarray(dampings, dtype=np.float64).reshape(-1)
    _require(np.all(np.isfinite(dampings)) and np.all(dampings > 0.0),
             f'levitated: feedback dampings must be finite > 0 rad/s, got {dampings!r}')
    results, scans = [], []
    for index in range(3):
        motion = quantum.LevitatedAxis(float(mass), float(gas_damping), float(temperature), float(recoil[index]),
                                       float(efficiency[index]), frequency=float(frequency[index]) / (2.0 * math.pi))
        motion.model.model_check = model_check
        results.append(motion.results())
        scans.append(motion.cold_damping_occupations(dampings) if dampings.size else np.zeros(0))

    def per_axis(key):
        return np.array([float(result[key]) for result in results], dtype=np.float64)

    thermal = per_axis('thermal_occupation')
    return {'efficiency': efficiency, 'thermal_occupation': thermal, 'gas_heating': gas_damping * thermal,
            'total_heating': gas_damping * thermal + recoil, 'measurement_rate': per_axis('measurement_rate'),
            'imprecision_noise': HBAR / (4.0 * efficiency * mass * frequency * recoil),
            'backaction_noise': 4.0 * HBAR * mass * frequency * recoil,
            'equilibrium_occupation': per_axis('equilibrium_occupation'),
            'conditional_occupation': per_axis('conditional_occupation'),
            'optimal_damping': per_axis('optimal_feedback_damping'),
            'optimal_damping_rotating_wave': per_axis('optimal_feedback_damping_rwa'),
            'feedback_occupation': per_axis('feedback_occupation'),
            'minimum_occupation': per_axis('minimum_occupation'),
            'occupation_scan': np.array(scans, dtype=np.float64).reshape(3, dampings.size)}


def thermal_occupation(omega, temperature):
    """Bose occupation n = 1 / (exp(hbar omega / (k_B T)) - 1) (expm1; T = 0 gives 0) of omega [rad/s, > 0] at T [K];
    float or float64 array (broadcast). ValueError for omega <= 0, T < 0 or non-finite values."""
    return quantum.thermal_occupation(omega, temperature)


def fdt_quantum_weight(omega, temperature):
    """x coth x, x = hbar |omega| / (2 k_B T): the factor turning a classical k_B T fluctuation-dissipation spectrum into
    the symmetrised quantum one (zero-point part included) at omega [rad/s] and T [K] (1 at omega = 0, 1 + x^2 / 3 for
    k_B T >> hbar omega); float or float64 array (broadcast). ValueError for T <= 0: the classical weight k_B T is 0
    there, so no factor exists (the quantum energy hbar |omega| / 2 replaces k_B T absolutely, a caller whose classical
    spectrum vanishes at T = 0 refuses that case), and for non-finite values or a k_B T so small that x overflows."""
    omega = np.asarray(omega, dtype=np.float64)
    temperature = np.asarray(temperature, dtype=np.float64)
    if not (np.all(np.isfinite(omega)) and np.all(np.isfinite(temperature))):
        raise ValueError('fdt_quantum_weight: angular frequency and temperature must be finite')
    if np.any(temperature <= 0.0):
        raise ValueError(f'fdt_quantum_weight needs T > 0 K, got min {float(np.min(temperature))!r} K: the classical '
                         'k_B T weight is 0 there, so the quantum spectrum is no multiple of it')
    with np.errstate(over='ignore', divide='ignore'):
        overflow = ~np.isfinite(HBAR * np.abs(omega) / (K_B * temperature))
    if np.any(overflow):
        raise ValueError(f'fdt_quantum_weight: hbar omega / (k_B T) overflows (T down to '
                         f'{float(np.min(temperature))!r} K)')
    weight = quantum.fdt_energy(omega, temperature) / (2.0 * K_B * temperature)
    return float(weight) if np.ndim(weight) == 0 else weight


# ---- piezo-optomechanical transducer (quantum.transducer; Hz there, rad/s here; circuit quantities in SI) ----
@dataclass(frozen=True, eq=False)
class ElectromechanicalModeData:
    """One vibration mode seen by an electrode, with that electrode and every other voltage electrode at 0 V: omega
    [rad/s], charge [C/m] on the electrode and mass [kg] per unit (squared) amplitude of the same mode shape."""
    physics: str
    mode: int                    # 1-based vibration mode number
    omega: float                 # rad/s
    charge: float                # C/m, signed
    mass: float                  # kg

    def __post_init__(self):
        label = f"vibration mode {self.mode} of '{self.physics}'"
        _require(_finite(self.omega) and self.omega > 0.0, f'{label}: omega {self.omega!r} rad/s must be finite > 0 (a '
                                                           'rigid or static mode has no coupling rate)')
        _require(_finite(self.charge), f'{label}: electrode charge {self.charge!r} C/m must be finite')
        _require(_finite(self.mass) and self.mass > 0.0, f'{label}: mass {self.mass!r} kg must be finite > 0')


@dataclass(frozen=True, eq=False)
class ElectrodeCircuitData:
    """What hangs on the electrode: its clamped capacitance [F] (from the solve), total_capacitance [F] of the
    microwave resonator there (the clamped one included) or its impedance sqrt(L / C) [Ohm] (both None: no resonator),
    its omega [rad/s] (None: in tune with the mode asked for), line_impedance [Ohm] of a line on the electrode."""
    clamped_capacitance: float
    total_capacitance: float | None = None
    impedance: float | None = None
    omega: float | None = None
    line_impedance: float = 50.0

    def __post_init__(self):
        _require(_finite(self.clamped_capacitance) and self.clamped_capacitance > 0.0,
                 f'clamped capacitance {self.clamped_capacitance!r} F of the electrode must be finite > 0 (is another '
                 'electrode held at 0 V, and eps_dc set between them?)')
        _require(self.total_capacitance is None or self.impedance is None,
                 'give the total capacitance or the impedance of the microwave resonator, not both')

    @property
    def has_resonator(self) -> bool:
        return self.total_capacitance is not None or self.impedance is not None

    def resonator(self, mode) -> tuple:
        """(omega_a [rad/s], total capacitance [F]) of the resonator, in tune with the ElectromechanicalModeData mode
        beside it when omega is None; ValueError when the total capacitance is below the electrode's own."""
        _require(self.has_resonator, 'no microwave resonator: give its total_capacitance or impedance')
        omega, total = self.omega, self.total_capacitance
        motional = quantum.motional_capacitance(mode.charge, mode.mass, mode.omega / _TWO_PI)
        if omega is None and total is None:   # w^2 = w_s^2 (1 + C_m / C) with C = 1 / (w Z)
            half = 0.5 * mode.omega ** 2 * motional * self.impedance
            omega = half + math.sqrt(half * half + mode.omega ** 2)
        elif omega is None:
            omega = mode.omega * math.sqrt(1.0 + motional / total)
        if total is None:
            total = quantum.resonator_capacitance(omega / _TWO_PI, self.impedance)
        _require(total >= self.clamped_capacitance * (1.0 - 1e-9),
                 f'the microwave resonator has a total capacitance of {total:.6g} F, less than the '
                 f'{self.clamped_capacitance:.6g} F of the electrode itself, which is part of it: raise '
                 'total_capacitance (or lower impedance)')
        return float(omega), float(total)


def electromechanical_numbers(mode, circuit, tuned_to=None) -> dict:
    """Coupling of one ElectromechanicalModeData to its ElectrodeCircuitData: 'motional_capacitance' [F],
    'k_eff_squared' = C_m / (C_0 + C_m) (one mode), 'line_rate' [rad/s] into the line on the electrode, 'line_shift'
    [rad/s], 'capacitive_load' w C_0 Z; with a resonator (NaN without): 'omega_loaded' [rad/s] of the vibration beside
    it, 'coupling' g_em [rad/s, sign of the charge], 'omega_resonator' [rad/s], 'total_capacitance' [F]. tuned_to: the
    mode an untuned resonator follows (None: this one)."""
    frequency = mode.omega / _TWO_PI
    motional = quantum.motional_capacitance(mode.charge, mode.mass, frequency)
    line = quantum.line_coupling(motional, frequency, circuit.clamped_capacitance, circuit.line_impedance)
    numbers = {'motional_capacitance': motional,
               'k_eff_squared': motional / (circuit.clamped_capacitance + motional),
               'line_rate': _TWO_PI * line['linewidth'], 'line_shift': _TWO_PI * line['frequency_shift'],
               'capacitive_load': line['capacitive_load'], 'omega_loaded': math.nan, 'coupling': math.nan,
               'omega_resonator': math.nan, 'total_capacitance': math.nan}
    if circuit.has_resonator:
        omega, total = circuit.resonator(mode if tuned_to is None else tuned_to)
        point = quantum.electromechanical_coupling(mode.charge, mode.mass, frequency, total, omega / _TWO_PI)
        numbers.update(omega_loaded=_TWO_PI * point['loaded_frequency'], coupling=_TWO_PI * point['coupling'],
                       omega_resonator=omega, total_capacitance=total)
    return numbers


@dataclass(frozen=True, eq=False)
class MicrowaveData:
    """The microwave side of a transducer: a resonator (omega, kappa_external, kappa_internal [rad/s], temperature [K]
    of its loss) or, omega None, a line on the electrode (capacitive_load w C_0 Z); line_temperature [K] of the photons
    on the line."""
    omega: float | None
    kappa_external: float = 0.0
    kappa_internal: float = 0.0
    temperature: float = 0.0
    line_temperature: float = 0.0
    capacitive_load: float = 0.0


def transducer(optical, mechanical, electric, microwave, photon_number, detuning, input_covariance, reference=0,
               optical_port='', span=0.0, n_points=401, model_check=STRICT) -> dict:
    """Microwave - vibration - light conversion (quantum.transducer) at one operating point: OpticalModeData, its
    coupled MechanicalModeData with electric = [(omega in the circuit, signed rate) [rad/s]] per mode (g_em with a
    resonator, the decay into the line with a line), MicrowaveData, photon_number and effective detuning [rad/s] of the
    drive, the 2 x 2 covariance of the light entering the drive port (phase-insensitive: ValueError for squeezed
    light). -> {'frequencies' (n_points,) [Hz] around the largest conversion (span [Hz], 0 = 10 x its bandwidth; around
    mode `reference` without conversion), 'spectra' (Transducer.scattering, (n_points,) arrays), 'summary'
    (Transducer.summary; frequencies and widths in Hz), 'mode_numbers' (closed forms of mode `reference` (0-based)),
    'uncertainty_margin', 'commutator_residual', 'output_commutator_error' (at the peak)}. The vibration baths are taken
    rotating-wave, those with a photon_bath at photon_number. ValueError for an unstable system."""
    _refuse_heat(mechanical, 'the transducer', model_check)
    mechanical = _in_light(mechanical, [photon_number], model_check)[0]
    channels = [quantum.DecayChannel(channel.name, channel.linewidth, channel.kind,
                                     input_covariance if channel.name == optical.port else None)
                for channel in _channels(optical)]
    resonant = microwave.omega is not None
    root = math.sqrt(photon_number)
    modes = []
    for mode, (omega, rate) in zip(mechanical, electric, strict=True):
        temperature = mode.bath_temperature
        if mode.photon_bath:          # its quanta were counted: the same number at the frequency in the circuit
            temperature = quantum.occupation_temperature(omega, quantum.thermal_occupation(mode.omega, temperature))
        modes.append(quantum.TransducerMode(
            _mode_name(mode), omega / _TWO_PI, mode.gamma / _TWO_PI, temperature, mode.g0 * root / _TWO_PI,
            **{'microwave_coupling' if resonant else 'line_linewidth': rate / _TWO_PI}))
    side = (quantum.MicrowaveResonator(microwave.omega / _TWO_PI, microwave.kappa_external / _TWO_PI,
                                       microwave.kappa_internal / _TWO_PI, microwave.temperature,
                                       microwave.line_temperature) if resonant
            else quantum.TransmissionLine(microwave.line_temperature, microwave.capacitive_load))
    try:
        system = quantum.Transducer(side, modes, channels, detuning / _TWO_PI, optical_port or optical.port,
                                    model_check)
    except quantum.UnstableSystemError as error:
        raise ValueError(f'the transducer has no stable steady state at detuning {detuning / _TWO_PI:.6g} Hz: {error}. '
                         'Tune the laser to the red side or lower its power') from None
    summary, numbers = system.summary(), system.mode_numbers(_mode_name(mechanical[reference]))
    if system.connected:
        centre = summary['peak_frequency']
        width = float(span) or 10.0 * summary['bandwidth']
        _require(_finite(width), 'the conversion does not fall to half its peak on both sides: give span')
    else:
        centre = float(modes[reference].frequency)
        width = float(span) or 10.0 * numbers['bandwidth_resolved']
    frequencies = np.linspace(max(centre - 0.5 * width, 1e-6 * centre), centre + 0.5 * width, int(n_points))
    return {'frequencies': frequencies, 'spectra': system.scattering(frequencies), 'summary': summary,
            'mode_numbers': numbers, 'connected': system.connected,
            'uncertainty_margin': _uncertainty_margin(system.model.steady_covariance()),
            'commutator_residual': system.system.commutator_residual(),
            'output_commutator_error': system.model.output_commutator_error([centre])}
