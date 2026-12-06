"""Plain-number records of solved optical and mechanical modes and the calls that turn them into quantum figures of
merit through open_sol.quantum (the only module of the package that calls it).

Unit rule at the seam: rates and frequencies in rad/s (decay rates are ENERGY rates: kappa = omega / Q = 2 Im omega =
4 pi frequency_imag of a resonance table), temperatures in K, powers in W, masses in kg, lengths in m. The Hz <-> rad/s
conversions of user values happen before the records are built (model.definition_quantum.hz_to_rad), never here.
Detuning Delta = omega_laser - omega_cavity (negative = red = cooling). Only real numbers cross: the quantum package
works in a(t) ~ exp(-i omega t), open_sol phasors in exp(+j omega t); a complex coupling would be conjugated here.
Every seam function returns plain float64 numbers / numpy arrays and raises ValueError (never a NaN) for an unstable
linearisation (naming the detuning and the largest growth rate) or a source above threshold."""
import math
from dataclasses import dataclass

import numpy as np

# open_sol.quantum is imported at module level by WP4 (seam bodies), once the numerics package is complete

BATH_MODELS = ('brownian', 'rotating_wave')   # MechanicalModeData.bath_model
READOUT_KINDS = ('homodyne', 'heterodyne')    # ReadoutData.kind
_NOT_WIRED = 'quantum package call not wired yet (model.quantum_seam.{} is filled by work package {})'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value) -> bool:
    return isinstance(value, (int, float, np.floating, np.integer)) and math.isfinite(float(value))


@dataclass(frozen=True, eq=False)
class OpticalModeData:
    """One solved optical resonance (or em_modes ring mode) as the quantum stage uses it, every override applied.
    kappa_absorption / kappa_radiation are NaN without a loss budget; kappa_ports ((port name, rad/s), ...);
    sources (('kappa', 'solve' | 'override'), ('kappa_external', 'port' | 'override'), ...)."""
    physics: str
    mode: int                    # 1-based resonance / mode number
    omega: float                 # rad/s, Re omega of the resonance (em_modes ring: 2 pi C0 / wavelength)
    kappa: float                 # rad/s, total energy decay rate used
    kappa_external: float        # rad/s, decay rate into the drive / detection port
    kappa_absorption: float = math.nan   # rad/s
    kappa_radiation: float = math.nan    # rad/s
    kappa_ports: tuple = ()
    sources: tuple = ()

    def __post_init__(self):
        label = f"optical mode {self.mode} of '{self.physics}'"
        _require(_finite(self.omega) and self.omega > 0.0, f'{label}: omega {self.omega!r} rad/s must be finite > 0')
        _require(_finite(self.kappa) and self.kappa > 0.0, f'{label}: kappa {self.kappa!r} rad/s must be finite > 0')
        _require(_finite(self.kappa_external) and 0.0 < self.kappa_external <= self.kappa * (1.0 + 1e-12),
                 f'{label}: kappa_external {self.kappa_external!r} rad/s must lie in (0, kappa = {self.kappa!r}]')


@dataclass(frozen=True, eq=False)
class MechanicalModeData:
    """One solved vibration mode coupled to the driven optical mode (optomechanics g0 table row + Q + bath).
    sources (('quality_factor', 'override' | 'thermoelastic' | 'damped' | 'coupling'), ('bath_temperature', 'value' |
    '<heat physics>'))."""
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


@dataclass(frozen=True, eq=False)
class DriveData:
    """The laser driving one optical mode through its port: power at the port, the detunings scanned (main detuning
    first) and the symmetrised 2 x 2 covariance of the light entering the port (vacuum I / 2; coherent + excess
    classical noise / squeezing applied, shot-noise units / 2)."""
    power: float                 # W at the input port (2D models: real power, no per-length)
    detunings: np.ndarray        # (n_det,) float64 rad/s, Delta = omega_L - omega_c, main detuning first
    input_covariance: np.ndarray   # (2, 2) float64, symmetric

    def __post_init__(self):
        _require(_finite(self.power) and self.power > 0.0, f'drive power {self.power!r} W must be finite > 0')
        detunings = np.asarray(self.detunings)
        _require(detunings.ndim == 1 and detunings.size >= 1 and np.all(np.isfinite(detunings)),
                 f'drive detunings must be a non-empty 1D finite array (rad/s), got shape {detunings.shape}')
        covariance = np.asarray(self.input_covariance)
        _require(covariance.shape == (2, 2) and np.all(np.isfinite(covariance))
                 and np.allclose(covariance, covariance.T, rtol=0.0, atol=1e-12 * max(np.abs(covariance).max(), 1.0)),
                 f'drive input_covariance must be a finite symmetric (2, 2) array, got {covariance!r}')


@dataclass(frozen=True, eq=False)
class ReadoutData:
    """Detection of the light leaving the drive port: homodyne at quadrature angle theta (0 = amplitude, pi / 2 = phase)
    or heterodyne, overall efficiency eta; reference_mode = the coupled mechanical mode (1-based position in the
    MechanicalModeData list) the displacement spectra refer to."""
    kind: str
    angle: float                 # rad
    efficiency: float            # (0, 1]
    reference_mode: int = 1

    def __post_init__(self):
        _require(self.kind in READOUT_KINDS, f"readout kind {self.kind!r}; valid: {', '.join(READOUT_KINDS)}")
        _require(_finite(self.angle), f'readout angle {self.angle!r} rad must be finite')
        _require(_finite(self.efficiency) and 0.0 < self.efficiency <= 1.0,
                 f'readout efficiency {self.efficiency!r} must lie in (0, 1]')
        _require(isinstance(self.reference_mode, (int, np.integer)) and self.reference_mode >= 1,
                 f'readout reference_mode {self.reference_mode!r} must be an int >= 1')


# ---- seam functions (bodies: WP4 cooling / readout_spectra / feedback / thermal_occupation / fdt_quantum_weight,
# WP5b parametric_squeezing / kerr_squeezing / squeezing_transfer, WP6 levitated) ----
def cooling(optical, mechanical, drive) -> dict:
    """Linearised cavity optomechanics of one driven optical mode (OpticalModeData) and its coupled vibration modes
    (list of MechanicalModeData, one multimode linear system) at every drive detuning (DriveData) -> dict of float64
    arrays: 'photon_number' (n_det,) intracavity photons; per detuning and mode (n_det, n_mech): 'coupling_rate' g =
    g0 sqrt(n) [rad/s], 'optical_damping', 'optical_spring' [rad/s], 'cooperativity', 'quantum_cooperativity',
    'occupation' (steady Lyapunov covariance), 'occupation_rates' (rate-equation form), 'occupation_limit' (quantum
    back-action limit), 'sideband_asymmetry'; 'uncertainty_margin' (float: least symplectic eigenvalue - 1/2 over every
    detuning). ValueError naming the detuning and the largest growth rate when one detuning is unstable."""
    raise NotImplementedError(_NOT_WIRED.format('cooling', 'WP4'))


def readout_spectra(optical, mechanical, drive_index, drive, readout, frequencies) -> dict:
    """Output and displacement noise spectra of the light leaving the drive port at detuning
    drive.detunings[drive_index] (ReadoutData), at the analysis frequencies f [Hz] ((n_f,) float64, W = 2 pi f) ->
    dict of (n_f,) float64 arrays:
    'output_noise' [shot-noise units, vacuum 1] (heterodyne: 'output_noise_x', 'output_noise_p'),
    'displacement_imprecision', 'displacement_backaction', 'displacement_thermal', 'displacement_zero_point',
    'displacement_total', 'displacement_sql' [m^2/Hz, one-sided, symmetrised] of readout.reference_mode; floats
    'commutator_residual' (Lindblad part; None for a Brownian-only system) and 'uncertainty_margin'."""
    raise NotImplementedError(_NOT_WIRED.format('readout_spectra', 'WP4'))


def feedback(optical, mechanical, drive, readout, mode_index, dampings, filter_bandwidth) -> dict:
    """Cold-damping feedback on mechanical mode mechanical[mode_index] (0-based) driven by the readout's photocurrent,
    feedback dampings Gamma_fb [rad/s] ((n_g,) float64), filter_bandwidth [rad/s] (0 = ideal derivative) -> dict:
    'occupation' (n_g,), 'conditional_occupation' (float, Riccati bound of the same measurement), 'optimal_damping'
    [rad/s], 'minimum_occupation'. ValueError for an unstable closed loop (naming the damping)."""
    raise NotImplementedError(_NOT_WIRED.format('feedback', 'WP4'))


def parametric_squeezing(signal, pump, coupling_rate, pump_power, process, readout, frequencies, idler=None) -> dict:
    """chi2 parametric squeezing below threshold: signal / idler / pump OpticalModeData, |g| coupling_rate [rad/s],
    pump_power [W], process 'chi2_degenerate' | 'chi2_nondegenerate', ReadoutData, analysis frequencies f [Hz] ->
    dict: 'squeezed_noise', 'antisqueezed_noise' (n_f,) [shot-noise units], 'threshold_power' [W],
    'pump_parameter' (P / P_th), 'escape_efficiency'. ValueError at or above threshold (naming P / P_th)."""
    raise NotImplementedError(_NOT_WIRED.format('parametric_squeezing', 'WP5b'))


def kerr_squeezing(optical, kerr_shift, drive, readout, frequencies) -> dict:
    """Kerr squeezing of the driven mode: kerr_shift [rad/s per photon, signed], DriveData, ReadoutData, analysis
    frequencies f [Hz] -> dict as parametric_squeezing ('threshold_power' = the Kerr bistability onset [W]).
    ValueError in the bistable range."""
    raise NotImplementedError(_NOT_WIRED.format('kerr_squeezing', 'WP5b'))


def squeezing_transfer(transmission, squeezing_db, antisqueezing_db, detector_efficiency) -> dict:
    """Single-mode broadband squeezing through a lossy structure: transmission ((n,) float64 power fraction into the
    detected mode), input squeezing_db / antisqueezing_db (positive dB below / above shot noise; antisqueezing 0 = pure
    state), detector_efficiency (0, 1] -> dict of (n,) arrays: 'squeezing_db', 'antisqueezing_db' (out; negative =
    below shot noise), 'efficiency' (transmission x detector_efficiency)."""
    raise NotImplementedError(_NOT_WIRED.format('squeezing_transfer', 'WP5b'))


def levitated(axes, gas, detection, dampings) -> dict:
    """Levitated particle per trap axis: axes {'trap_frequency' (3,) rad/s, 'mass' kg, 'recoil_heating' (3,)
    phonons/s, 'detection_efficiency' (3,)}, gas {'pressure' Pa, 'temperature' K, 'molecular_mass' kg,
    'accommodation'}, detection {'detector_efficiency'}, feedback dampings Gamma_fb [rad/s] ((n_g,), may be empty) ->
    dict of (3,) arrays 'gas_damping' [rad/s], 'gas_heating', 'recoil_heating', 'measurement_rate' [1/s],
    'imprecision_noise' [m^2/Hz], 'backaction_noise' [N^2/Hz], 'conditional_occupation', 'optimal_damping' [rad/s],
    and 'feedback_occupation' (3, n_g)."""
    raise NotImplementedError(_NOT_WIRED.format('levitated', 'WP6'))


def thermal_occupation(omega, temperature):
    """Bose occupation n = 1 / (exp(hbar omega / (k_B T)) - 1) (expm1; T = 0 gives 0) of omega [rad/s, > 0] at T [K];
    float or float64 array."""
    raise NotImplementedError(_NOT_WIRED.format('thermal_occupation', 'WP4'))


def fdt_quantum_weight(omega, temperature):
    """x coth x, x = hbar omega / (2 k_B T): the factor turning a classical k_B T fluctuation-dissipation spectrum into
    the symmetrised quantum one at omega [rad/s] and T [K] (-> 1 for k_B T >> hbar omega); float or float64 array."""
    raise NotImplementedError(_NOT_WIRED.format('fdt_quantum_weight', 'WP4 / WP7'))
