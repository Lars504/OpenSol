"""Shared feature records, feature names, unit conversions and result columns of the quantum features (the
quantum_noise study and the classical extractions it reads: loss budget, mechanical bath, nonlinear mode coupling,
levitated bead); plain data and helpers below the model runtime, imported by physics definitions and the study.

Units: every rate and frequency handed to model.quantum_seam is in rad/s; user-facing values (linewidths kappa / (2 pi),
detunings Delta / (2 pi), g0 / (2 pi) table columns, feedback damping Gamma_fb / (2 pi)) are in Hz and cross only
through hz_to_rad / rad_to_hz. A user value 0 (or empty) means 'from the solve', a positive value replaces the solved
number."""
import math
from dataclasses import dataclass, field

import numpy as np

from ..core.constants import HBAR, K_B
from .definition_helpers import evaluates_to, merged_materials
from .schema import QUANTUM_NOISE_STUDY, Param
from .solver_hooks import MechanicalBathSolver, QuantumFeatureSolver

QUANTUM_FEATURES_ATTRIBUTE = 'quantum_features'   # the solver list of solver_hooks.QuantumFeatureSolver

# feature type names (registered by the physics definitions of the later work packages)
LOSS_BUDGET_FEATURE = 'loss_budget'
STORED_PHOTONS_FEATURE = 'stored_photons'
CAVITY_DRIVE_FEATURE = 'cavity_drive'
QUANTUM_READOUT_FEATURE = 'quantum_readout'
NONLINEAR_COUPLING_FEATURE = 'nonlinear_mode_coupling'
PARAMETRIC_SOURCE_FEATURE = 'parametric_source'
MECHANICAL_BATH_FEATURE = 'mechanical_bath'
FEEDBACK_COOLING_FEATURE = 'feedback_cooling'
TRANSDUCER_FEATURE = 'microwave_optical_transducer'
SIDEBAND_SPECTRUM_FEATURE = 'sideband_spectrum'
LIGHT_HEATING_FEATURE = 'light_heating'      # on a vibrating physics: its coupling table then has HEAT_FIELDS columns
# features on an optical physics: the quantum_noise study eigen- (or mode-) solves every physics carrying an enabled one
# and every physics a nonlinear_mode_coupling names as its partner (quantum_optical_physics / record_optical_physics:
# the one rule of validation, estimates and run)
OPTICAL_QUANTUM_FEATURES = (LOSS_BUDGET_FEATURE, CAVITY_DRIVE_FEATURE, QUANTUM_READOUT_FEATURE,
                            NONLINEAR_COUPLING_FEATURE, PARAMETRIC_SOURCE_FEATURE, SIDEBAND_SPECTRUM_FEATURE)
PARTNER_PHYSICS_PARAM = 'partner_physics'   # nonlinear_mode_coupling: the second optical physics it reads
# the resonance (mode) number, 1-based, an optical quantum feature uses on its own physics / on partner_physics; the
# quantum_noise study selects it for display unless an optomechanical_coupling names that physics (its optical_mode)
OPTICAL_MODE_PARAM = 'optical_mode'
PARTNER_MODE_PARAM = 'partner_mode'
QUANTUM_FEATURES = OPTICAL_QUANTUM_FEATURES + (MECHANICAL_BATH_FEATURE, FEEDBACK_COOLING_FEATURE, TRANSDUCER_FEATURE)
# the shared Param tuples of the features (detuning, input state, bath, readout) are defined here by the work packages
# that add the features (WP3 bath, WP4 drive / readout), not before: a Param nobody reads would only drift

# result tables: column names and their units, aligned (dynamic columns are appended after these by the feature)
LOSS_BUDGET_COLUMNS = ('resonance_number', 'frequency', 'linewidth', 'linewidth_absorption', 'linewidth_out',
                       'linewidth_ports', 'linewidth_radiation', 'q_factor', 'q_absorption', 'q_radiation',
                       'q_external', 'escape_efficiency', 'photons_per_watt', 'budget_residual')
LOSS_BUDGET_UNITS = ('1', 'Hz', 'Hz', 'Hz', 'Hz', 'Hz', 'Hz', '1', '1', '1', '1', '1', '1/W', '1')
BATH_COLUMNS = ('mechanical_mode', 'frequency', 'quality_factor', 'damping_rate', 'bath_temperature',
                'thermal_occupation', 'thermal_decoherence_rate', 'qf_product')
BATH_UNITS = ('1', 'Hz', '1', 'Hz', 'K', '1', 'Hz', 'Hz')
COOLING_COLUMNS = ('g0', 'coupling_rate', 'cooperativity', 'quantum_cooperativity', 'optical_damping',
                   'optical_spring', 'occupation', 'occupation_rates', 'occupation_limit', 'sideband_asymmetry')
COOLING_UNITS = ('Hz', 'Hz', '1', '1', 'Hz', 'Hz', '1', '1', '1', '1')
NONLINEAR_COUPLING_COLUMNS = ('mode', 'partner_mode', 'idler_mode', 'frequency', 'partner_frequency',
                              'frequency_mismatch', 'coupling_rate', 'coupling_phase', 'self_kerr', 'partner_self_kerr',
                              'cross_kerr', 'threshold_power', 'shg_efficiency')
NONLINEAR_COUPLING_UNITS = ('1', '1', '1', 'Hz', 'Hz', 'Hz', 'Hz', 'deg', 'Hz', 'Hz', 'Hz', 'W', '1/W')
LEVITATED_COLUMNS = ('axis', 'trap_frequency', 'stiffness', 'zero_point_motion', 'recoil_heating', 'gas_damping',
                     'gas_heating', 'total_heating', 'detection_efficiency', 'measurement_rate', 'imprecision_noise',
                     'backaction_noise', 'feedback_occupation', 'optimal_feedback_damping', 'conditional_occupation')
LEVITATED_UNITS = ('1', 'Hz', 'N/m', 'm', '1/s', 'Hz', '1/s', '1/s', '1', '1/s', 'm^2/Hz', 'N^2/Hz', '1', 'Hz', '1')
# xy series names (GUI combos and sweep plots read them: never rename) and their units
# cavity_drive (x = detuning [Hz]): DRIVE_SERIES, then DRIVE_MODE_SERIES per coupled vibration mode (mode_series_name)
DRIVE_SERIES = (('photon_number', '1'), ('detuning_effective', 'Hz'))
DRIVE_MODE_SERIES = (('coupling_rate', 'Hz'), ('optical_damping', 'Hz'), ('optical_spring', 'Hz'),
                     ('cooperativity', '1'), ('quantum_cooperativity', '1'), ('occupation', '1'),
                     ('occupation_rates', '1'), ('occupation_limit', '1'))
# behind all others where the heat of the absorbed light pushes a vibration: per mode of cavity_drive HEAT_SERIES (waves
# that turn the light around: SCATTERING_HEAT_SERIES), of the mechanical_bath tables HEAT_COLUMNS
HEAT_SERIES = (('heat_damping', 'Hz'), ('heat_spring', 'Hz'), ('absorption_noise_occupation', '1'),
               ('oscillation_shift', 'Hz'))
HEAT_COLUMNS = HEAT_SERIES[:3]
# behind those where a mechanical_bath has a photon_bath: per mode of cavity_drive and in the mechanical_bath tables
LIT_BATH_SERIES = (('bath_occupation', '1'), ('bath_linewidth', 'Hz'))
SCATTERING_HEAT_SERIES = HEAT_SERIES[:2]
# (refusal, what the numbers are with model_check 'warning'), one text for validation and run
HEAT_LEFT_OUT = 'the numbers are those of radiation pressure alone, which can be far from the truth'
BARE_WITH_HEAT = ('detuning_reference bare: the steady heat of the light also shifts the resonance, by an amount that '
                  'is not known here. Use effective: the detuning from the resonance as it is under this light',
                  'the shift by the steady heat is left out, so the detuning is not the one of the experiment')
SQUEEZED_WITH_HEAT = ('squeezed light together with the heat of the absorbed light is not tested. Use input_state '
                      'coherent, or switch the heating off',
                      'the occupation takes the squeezed light into account, occupation_rates and occupation_limit are '
                      'those of an ideal laser')
# cavity_drive, behind all others: where the laser power goes (power_absorbed only where the split of the loss is
# known); at the main detuning also as the extra 'main_<name>'
POWER_SERIES = (('power_returned', 'W'), ('power_other_ports', 'W'), ('power_lost', 'W'), ('power_absorbed', 'W'))
# quantum_readout (x = analysis frequency [Hz]): OUTPUT_NOISE_SERIES (output_noise_max / optimal_angle with quadrature
# 'optimal' only), DISPLACEMENT_SERIES when a vibration mode is coupled
OUTPUT_NOISE_SERIES = (('output_noise', '1'), ('output_noise_db', 'dB'), ('output_noise_max', '1'),
                       ('optimal_angle', 'deg'))
DISPLACEMENT_SERIES = (('displacement_imprecision', 'm^2/Hz'), ('displacement_backaction', 'm^2/Hz'),
                       ('displacement_thermal', 'm^2/Hz'), ('displacement_zero_point', 'm^2/Hz'),
                       ('displacement_cross', 'm^2/Hz'), ('displacement_total', 'm^2/Hz'),
                       ('displacement_sql', 'm^2/Hz'))
# cavity_drive whose light the waves turn around (scattering counter_propagating): DRIVE_SERIES, SCATTERING_SERIES, then
# SCATTERING_WAVE_SERIES per wave with _with (it runs with the laser) and _against behind the name; the mechanical_bath
# tables get SCATTERING_COLUMNS, the same two by two
WAVE_SENSES = ('with', 'against')
SCATTERING_SERIES = (('photon_number_backward', '1'), ('threshold_power', 'W'), ('turned_share', '1'))
SCATTERING_WAVE_SERIES = (('coupling_rate', 'Hz'), ('optical_damping', 'Hz'), ('optical_spring', 'Hz'),
                          ('occupation', '1'), ('sideband_rate', '1/s'))
SCATTERING_COLUMNS = tuple((f'{name}_{sense}', unit) for sense in WAVE_SENSES for name, unit in (
    ('frequency', 'Hz'), ('quality_factor', '1'), ('scattering_rate', 'Hz'), *SCATTERING_WAVE_SERIES))
SCATTERING_HEAT_COLUMNS = tuple((f'{name}_{sense}', unit) for sense in WAVE_SENSES
                                for name, unit in SCATTERING_HEAT_SERIES)
# sideband_spectrum (x = distance from the laser [Hz]): per direction of the light and side of the laser (red: below)
SIDEBAND_SERIES = (('', '1'), ('_power', 'W/Hz'), ('_noise', '1'))
# feedback_cooling (x = feedback damping [Hz])
FEEDBACK_SERIES = (('occupation', '1'), ('occupation_rotating_wave', '1'), ('realised_damping', 'Hz'),
                   ('conditional_occupation', '1'))
# microwave_optical_transducer (x = microwave frequency [Hz]); up = microwave to light, down = light to microwave
TRANSDUCER_SERIES = (('conversion_efficiency', '1'), ('added_noise_up', '1'), ('added_noise_down', '1'),
                     ('amplification_noise_up', '1'), ('amplification_noise_down', '1'),
                     ('microwave_reflection', '1'), ('optical_reflection', '1'))
# parametric_source (x = analysis frequency [Hz]): PARAMETRIC_SERIES (output_noise / output_noise_db with a fixed-
# quadrature readout only), PARAMETRIC_PAIR_SERIES for a signal / idler pair
PARAMETRIC_SERIES = (('squeezed_noise', '1'), ('squeezed_db', 'dB'), ('antisqueezed_noise', '1'),
                     ('antisqueezed_db', 'dB'), ('optimal_angle', 'deg'), ('output_noise', '1'),
                     ('output_noise_db', 'dB'))
PARAMETRIC_PAIR_SERIES = (('joint_squeezed_noise', '1'), ('joint_squeezed_db', 'dB'),
                          ('joint_antisqueezed_noise', '1'), ('duan_sum', '1'))


def mode_series_name(name, physics, mode) -> str:
    """Series name of one coupled vibration mode in a cavity_drive result: '<name>:<physics>:<mode number>'."""
    return f'{name}:{physics}:{int(mode)}'


@dataclass
class QuantumFeatureRecord:
    """One quantum feature as its apply attached it to its solver (QUANTUM_FEATURES_ATTRIBUTE): the study (or the
    solver) fills `result` (a 'table' / 'xy' result dict); the feature's result callback returns it through
    record_result."""
    feature: str             # feature name (FeatureSpec.name)
    kind: str                # feature type name, e.g. 'cavity_drive'
    physics: str             # owning physics name
    values: dict             # resolved Param values (plain floats / lists / str)
    result: dict | None = None
    notes: list = field(default_factory=list)   # run notes (where numbers came from, skipped items)


def attach(solver, record) -> QuantumFeatureRecord:
    """Append record to the solver's quantum_features list (feature apply) -> record; TypeError when the solver has
    none (a solver type the feature is registered on lacks solver_hooks.QuantumFeatureSolver)."""
    if not isinstance(solver, QuantumFeatureSolver):
        raise TypeError(f"{record.kind} '{record.feature}': the solver {type(solver).__name__} of physics "
                        f"'{record.physics}' has no {QUANTUM_FEATURES_ATTRIBUTE} list (solver_hooks."
                        'QuantumFeatureSolver)')
    solver.quantum_features.append(record)
    return record


def record_result(record, label) -> dict:
    """The record's filled result; ValueError 'not solved yet: <label> ...' while the study has not filled it (label
    says what fills it, e.g. 'the cavity drive needs a quantum_noise study')."""
    if record.result is None:
        raise ValueError(f"not solved yet: {label} ({record.kind} '{record.feature}' of physics '{record.physics}')")
    return record.result


def add_power_split(result, summary, split, unknown, order) -> str:
    """Add quantum_seam.power_split's (split, unknown), whose first entry is the main detuning, to a cavity_drive 'xy'
    result in `order` (POWER_SERIES, main_<name>, absorbed_power_unknown = why there is no absorbed power) and to the
    summary 'drive' -> the words of the run log."""
    for name, unit in POWER_SERIES:
        if name in split:
            result['series'][name], result['series_units'][name] = split[name][order], unit
            result[f'main_{name}'] = float(split[name][0])
    result['absorbed_power_unknown'] = unknown
    summary.update({name: float(split[name][0]) for name in ('power_lost', 'power_absorbed') if name in split})
    absorbed = f'absorbed share not known: {unknown}' if unknown else f"{split['power_absorbed'][0]:.4g} W absorbed"
    return f"{split['power_lost'][0]:.4g} W lost in the resonator ({absorbed})"


def feature_records(physics_by_name, kind=None) -> list:
    """Every QuantumFeatureRecord of the solvers of physics_by_name (runner order, apply order within a solver); with
    kind, those of that feature type only."""
    return [record for solver in physics_by_name.values() if isinstance(solver, QuantumFeatureSolver)
            for record in solver.quantum_features if kind is None or record.kind == kind]


def quantum_optical_physics(spec) -> tuple:
    """Names (spec order) of the physics a quantum_noise study solves as optical physics through its quantum features:
    the owner of an enabled OPTICAL_QUANTUM_FEATURES feature, and the partner_physics an enabled one names; () in any
    other study. The spec-side twin of record_optical_physics (validation, estimates, eigen_solved)."""
    if spec.study.type != QUANTUM_NOISE_STUDY:
        return ()
    names = set()
    for physics in spec.physics:
        for feature in physics.features:
            if not (feature.enabled and feature.type in OPTICAL_QUANTUM_FEATURES):
                continue
            names.add(physics.name)
            partner = feature.params.get(PARTNER_PHYSICS_PARAM) if isinstance(feature.params, dict) else None
            if isinstance(partner, str) and partner:
                names.add(partner)
    return tuple(physics.name for physics in spec.physics if physics.name in names)


def record_optical_physics(records) -> set:
    """Physics names the quantum records solve as optical physics (the run-side twin of quantum_optical_physics: the
    built records are the enabled features)."""
    names = set()
    for record in records:
        if record.kind in OPTICAL_QUANTUM_FEATURES:
            names.add(record.physics)
            partner = record.values.get(PARTNER_PHYSICS_PARAM)
            if isinstance(partner, str) and partner:
                names.add(partner)
    return names


def hz_to_rad(value):
    """2 pi value: a user frequency or rate in Hz (linewidth kappa / (2 pi), detuning, g0 / (2 pi), damping) as rad/s
    for the seam; float or float64 array; ValueError for a non-finite value."""
    converted = 2.0 * math.pi * np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(converted)):
        raise ValueError(f'hz_to_rad: non-finite frequency {value!r} Hz')
    return float(converted) if converted.ndim == 0 else converted


def rad_to_hz(value):
    """value / (2 pi): a seam rate or frequency in rad/s as the Hz a result column reports; float or float64 array;
    ValueError for a non-finite value."""
    converted = np.asarray(value, dtype=np.float64) / (2.0 * math.pi)
    if not np.all(np.isfinite(converted)):
        raise ValueError(f'rad_to_hz: non-finite rate {value!r} rad/s')
    return float(converted) if converted.ndim == 0 else converted


# ---- mechanical_bath: Q and bath temperature of the vibration modes of a solid (the classical bath table) ----
BATH_WEIGHTINGS = ('dissipation', 'strain', 'kinetic')   # solver_hooks.MechanicalBathSolver.mode_weights
# = model.quantum_seam.BATH_MODELS (not imported: the seam imports open_sol.quantum, this module stays light)
BATH_MODEL_CHOICES = ('brownian', 'rotating_wave')
TEMPERATURE_FIELD = 'T'                # absolute temperature output field [K] of the heat physics a bath reads
TEMPERATURE_PHYSICS_PARAM = 'temperature_physics'
TEMPERATURE_VALUE_SOURCE = 'value'     # bath_temperature source of a fixed value (else the heat physics name)
# quality_factor sources in priority order (mode_quality; MechanicalModeData.sources)
QUALITY_SOURCES = ('override', 'thermoelastic', 'damped', 'coupling')

PHOTON_BATH_PARAM = 'photon_bath'
BATH_PARAMS = (
    Param('first_mode', 'int', 1, label='First mode', min=1,
          help='First vibration mode (1-based, in the order of the eigen-solve) of the bath table.',
          tip='Number of the first vibration mode listed (1 = the first one found).'),
    Param('n_modes', 'int', 1, label='Number of modes', min=1, max=20,
          help='Modes first_mode .. first_mode + n_modes - 1; the eigen-solve must find them all (study '
               'n_resonances / n_mechanical_modes), else the run fails naming the count.',
          tip='How many vibration modes, from the first one, get a bath.'),
    Param('bath_temperature', 'float', 300.0, label='Bath temperature', unit='K', min=0.0,
          help='Temperature [K] of the bath of every listed mode when temperature_physics is empty (ignored '
               'otherwise). 0 = no thermal phonons.',
          tip='Temperature of the surroundings the vibration exchanges heat with, in kelvin. Used when no heat '
              'physics is named below.'),
    Param(TEMPERATURE_PHYSICS_PARAM, 'ref', '', label='Temperature from heat physics', ref_kind='physics',
          optional=True,
          help="A heat physics on the same mesh, solved as a background (stationary) physics: each mode's bath "
               'temperature is the mean of its absolute temperature T weighted by the mode energy density '
               "(weighting). Empty: bath_temperature. A point outside that physics' mesh fails the run.",
          tip='Takes the bath temperature from a solved temperature field (for example a laser-heated resonator), '
              'averaged over where the vibration lives. Leave empty to use the fixed temperature above.'),
    Param('weighting', 'choice', 'dissipation', label='Temperature weighting', choices=BATH_WEIGHTINGS,
          choice_labels=(('dissipation', 'Where the vibration loses energy'),
                         ('strain', 'Where the vibration strains the solid'),
                         ('kinetic', 'Where the vibration moves')),
          help='Weight of the temperature mean (temperature_physics only): dissipation = mechanical_loss_factor x '
               'the strain energy density (the strain energy density where no solid sets a loss factor), strain = '
               '1/2 eps : C eps, kinetic = 1/2 rho omega^2 |u|^2. The bath is where the mode dissipates '
               '(fluctuation-dissipation), so dissipation is the physical choice; the others bracket it.',
          tip='Which parts of the resonator count most in the averaged temperature.\n\n- Where the vibration loses '
              'energy: the physical choice.\n- Where it strains / moves: for comparison.'),
    Param('quality_factor', 'float', 0.0, label='Quality factor override', unit='1', min=0.0,
          help='Q_m of every listed mode; 0 = from the solve, in this order: the q_total of the thermoelastic_damping '
               "feature an optomechanical_coupling of this solid names (quality_from), the damped pencil's Q "
               '(mechanical_loss_factor, elastic PML; tensor meshes and piezoelectric solids: the material losses '
               'to first order; tetrahedra: + squeeze films), the mechanical_quality_factor of an '
               'optomechanical_coupling; none of them fails the '
               'run naming the mode.',
          tip='Fixed quality factor of the listed vibrations; 0 takes it from the damping the model computes.'),
    Param('bath_model', 'choice', 'brownian', label='Bath model', choices=BATH_MODEL_CHOICES,
          choice_labels=(('brownian', 'Brownian (velocity damping)'),
                         ('rotating_wave', 'Rotating wave (high Q)')),
          help='Bath of the quantum_noise study: brownian = quantum Brownian motion (velocity damping, exact at any '
               'Q), rotating_wave = the amplitude-damping master equation (Q >> 1). The classical table does not '
               'depend on it.',
          tip='How the quantum noise study models the heat bath. Brownian suits any quality factor.'),
    Param(PHOTON_BATH_PARAM, 'table', None, label='Bath against light', optional=True, min=0.0,
          columns=(('photon number', '1'), ('bath occupation', '1'), ('added linewidth', 'Hz')),
          help='Measured bath of the mode in a lit resonator, for the heating by absorbed light, which no field solver '
               'here predicts; one row per photon number inside the resonator, increasing. bath occupation: the '
               'thermal '
               'quanta the vibration itself settles at, with the direct action of the light (optical damping and '
               'back-action) taken out, as the ratio of the two motional sidebands gives it at weak cooperativity. '
               'added '
               'linewidth: the energy damping rate / (2 pi) beside omega / Q, again without the optical damping; 0 in '
               'every row: none. A paper that gives a hot bath (n_p, G_p) beside a cold one (n_0, G_0): occupation '
               '(G_0 n_0 + G_p n_p) / (G_0 + G_p), added linewidth G_p. Between the rows both follow a power law '
               '(straight on logarithmic axes; two rows give one exactly). A photon number outside the rows is refused '
               "(model_check 'warning': the nearest row). The quantum_noise study reads it at the photon number of "
               "each "
               'detuning, in place of the bath temperature: cooling, readout, feedback and transducer. It holds for '
               'one '
               'mode, n_modes 1. Empty: the bath does not depend on the light.',
          tip='Light that is absorbed warms the vibration, usually far more than its surroundings.\n\nMeasured phonon '
              'numbers (and extra damping) against the number of photons in the resonator go here.\n\nEmpty: the '
              'light does not change the bath.'),
)


def thermal_occupation(omega, temperature) -> float:
    """Bose-Einstein n_th = 1 / expm1(hbar omega / (k_B T)) of a mode at omega [rad/s] in a bath at T [K] (0 at T = 0),
    written as exp(-x) / (-expm1(-x)) (no overflow). A local closed form of the classical table columns (no
    open_sol.quantum import); ValueError for omega <= 0 or a non-finite / negative T."""
    omega, temperature = float(omega), float(temperature)
    if not (math.isfinite(omega) and omega > 0.0):
        raise ValueError(f'thermal_occupation: omega {omega!r} rad/s must be finite > 0')
    if not (math.isfinite(temperature) and temperature >= 0.0):
        raise ValueError(f'thermal_occupation: temperature {temperature!r} K must be finite >= 0')
    if temperature == 0.0:
        return 0.0
    ratio = HBAR * omega / (K_B * temperature)
    return math.exp(-ratio) / -math.expm1(-ratio)


def _bath_label(physics, number) -> str:
    return f"mechanical bath of vibration mode {number} of '{physics}'"


def mode_bath_temperature(session, solver, physics, number, values) -> tuple:
    """(T [K], source) of vibration mode `number`: values['bath_temperature'] (source TEMPERATURE_VALUE_SOURCE) without
    a temperature_physics, else the mean of its TEMPERATURE_FIELD over solver.mode_weights(number, weighting) (source
    = that physics; session.values_at reads it on its mesh). ValueError for weighted points it cannot read (outside its
    mesh: NaN) or a negative T; TypeError when the solver has no mode_weights."""
    label = _bath_label(physics, number)
    source = values.get(TEMPERATURE_PHYSICS_PARAM)
    if not source:
        temperature = float(values['bath_temperature'])
        if not (math.isfinite(temperature) and temperature >= 0.0):
            raise ValueError(f'{label}: bath_temperature {temperature!r} K must be finite >= 0')
        return temperature, TEMPERATURE_VALUE_SOURCE
    if not isinstance(solver, MechanicalBathSolver):
        raise TypeError(f'{label}: the solver {type(solver).__name__} has no mode_weights / resonance_quality '
                        '(solver_hooks.MechanicalBathSolver) to weigh a temperature field')
    points, weights = solver.mode_weights(number, values['weighting'])
    weights = np.asarray(weights, dtype=np.float64)
    temperatures = np.asarray(session.values_at(source, TEMPERATURE_FIELD, points), dtype=np.float64)
    if temperatures.shape != weights.shape:
        raise ValueError(f"{label}: '{source}.{TEMPERATURE_FIELD}' gave {temperatures.shape} values for "
                         f'{weights.shape[0]} mode points')
    weighted = weights > 0.0
    unread = weighted & ~np.isfinite(temperatures)
    if unread.any():
        raise ValueError(f"{label}: {int(unread.sum())} of {int(weighted.sum())} weighted mode points read no "
                         f"temperature from '{source}' (outside its mesh or not solved): the heat physics must cover "
                         'the whole solid')
    if np.any(temperatures[weighted] < 0.0):
        coldest = float(temperatures[weighted].min())
        raise ValueError(f"{label}: '{source}' gives a negative absolute temperature {coldest:.4g} K on the mode")
    temperature = float(np.sum(weights[weighted] * temperatures[weighted]) / np.sum(weights[weighted]))
    return temperature, source


def _quality_from_couplings(solver, number, label):
    """(Q, 'thermoelastic') of the first optomechanical_coupling naming a thermoelastic_damping feature (quality_from)
    when its q_total of the mode is finite; None otherwise."""
    for coupling in getattr(solver, 'optomechanical_couplings', ()):
        name = getattr(coupling, 'quality_from', None)
        if not name:
            continue
        damping = getattr(solver, 'thermoelastic_dampings', {}).get(name)
        if damping is None:
            raise ValueError(f"{label}: optomechanical_coupling '{coupling.name}' names quality_from '{name}', which "
                             'is no built thermoelastic_damping feature of the solid')
        quality = float(damping.rows(solver)[number - 1][-1])   # q_total: thermoelastic.TABLE_COLUMNS[-1]
        if math.isfinite(quality) and quality > 0.0:
            return quality, QUALITY_SOURCES[1]
        return None
    return None


def mode_quality(solver, physics, number, values) -> tuple:
    """(Q, source) of vibration mode `number` in QUALITY_SOURCES order: the feature's quality_factor override (> 0),
    the thermoelastic q_total an optomechanical_coupling names (quality_from), the damped pencil
    (solver.resonance_quality, finite), the coupling's mechanical_quality_factor; ValueError naming the mode and the
    four ways when none gives a finite Q > 0."""
    label = _bath_label(physics, number)
    override = values.get('quality_factor') or 0.0
    if override > 0.0:
        return float(override), QUALITY_SOURCES[0]
    found = _quality_from_couplings(solver, number, label)
    if found is not None:
        return found
    if isinstance(solver, MechanicalBathSolver):
        quality = float(solver.resonance_quality(number))
        if math.isfinite(quality) and quality > 0.0:
            return quality, QUALITY_SOURCES[2]
    for coupling in getattr(solver, 'optomechanical_couplings', ()):
        quality = getattr(coupling, 'quality_factor', None)
        if quality is not None and math.isfinite(float(quality)) and float(quality) > 0.0:
            return float(quality), QUALITY_SOURCES[3]
    raise ValueError(f'{label}: no quality factor: the mode is undamped. Set the quality_factor of the bath, a '
                     'mechanical_loss_factor of the solid material (or an elastic PML; a superfluid film: a damping '
                     'feature), a thermoelastic_damping feature named by an optomechanical_coupling (quality_from), or the '
                     'mechanical_quality_factor of an optomechanical_coupling')


def bath_table(session, solver, record) -> dict:
    """The 'table' result of a mechanical_bath record from the solid's last eigen-solve (BATH_COLUMNS, one row per
    mode first_mode .. first_mode + n_modes - 1: Q, damping rate Omega / (2 pi Q), bath T, n_th, the thermal decoherence
    rate Gamma n_th / (2 pi), Q f) with extras quality_sources / temperature_sources (per row), bath_model, weighting,
    temperature_physics; ValueError before a solve, for a mode the solve did not find or one at omega <= 0."""
    values = record.values
    solve = getattr(solver, 'eigen_solve', None)
    if solve is None:
        raise ValueError(f"not solved yet: the mechanical bath needs an eigenfrequency (or quantum_noise) solve of "
                         f"'{record.physics}' ({record.kind} '{record.feature}')")
    first, count = int(values['first_mode']), int(values['n_modes'])
    last = first + count - 1
    available = len(solve.resonances)
    if last > available:
        raise ValueError(f"{record.kind} '{record.feature}' of '{record.physics}': modes {first}..{last} asked, the "
                         f'eigen-solve found {available}: raise the number of resonances (n_resonances / '
                         'n_mechanical_modes) or lower first_mode / n_modes')
    rows, quality_sources, temperature_sources = [], [], []
    for number in range(first, last + 1):
        resonance = solve.resonances[number - 1]
        omega = float(resonance.omega)
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'{_bath_label(record.physics, number)}: omega {omega!r} rad/s (a rigid or static mode '
                             'has no bath)')
        quality, quality_source = mode_quality(solver, record.physics, number, values)
        temperature, temperature_source = mode_bath_temperature(session, solver, record.physics, number, values)
        occupation = thermal_occupation(omega, temperature)
        gamma = omega / quality
        frequency = float(resonance.frequency)
        rows.append([number, frequency, quality, rad_to_hz(gamma), temperature, occupation,
                     rad_to_hz(gamma * occupation), quality * frequency])
        quality_sources.append(quality_source)
        temperature_sources.append(temperature_source)
    return {'kind': 'table', 'columns': list(BATH_COLUMNS), 'units': list(BATH_UNITS), 'rows': rows,
            'quality_sources': quality_sources, 'temperature_sources': temperature_sources,
            'bath_model': values['bath_model'], 'weighting': values['weighting'],
            'temperature_physics': values.get(TEMPERATURE_PHYSICS_PARAM) or None}


_COUPLING_COLUMNS = ('mechanical_mode', 'effective_mass', 'zero_point_motion', 'g0')   # optomechanics table columns
# further ones where absorbed light heats (quantum_seam.MechanicalModeData): force of that heat / of radiation pressure
# at the frequency of the mode in phase and late [1], absorbed power of one photon [W]
HEAT_FIELDS = ('heat_in_phase', 'heat_delayed', 'absorbed_power_per_photon')
HEATING_FIELD = 'heating_per_photon'      # [K] steady rise by one photon at the hottest place, nan without a cold place
# (column, unit) that light_heating puts behind a coupling table, of a solid and of a film alike; the last: photons half
# a linewidth beside the resonance from which the wave grows by itself, > 0 blue, < 0 red
LIGHT_HEATING_COLUMNS = (*zip(HEAT_FIELDS, ('1', '1', 'W')), (HEATING_FIELD, 'K'), ('onset_photon_number', '1'))
_NOTICED_HEATING = 0.01, 1.0              # steady rise above which a result warns: share of the temperature, K
# key of such a table: True = the model says what this heat does, also that it does nothing (the drive warns otherwise)
HEAT_STATED = 'heat_stated'
SAME_PHOTONS = 0.01                       # relative: photon numbers of one light that differ by more are told
STEADY_PHOTONS = 'steady_photons'         # key of such a table: photons whose steady heat the modes already have


def noticed_heating(temperature) -> float:
    """[K] steady rise by absorbed light above which a result at `temperature` [K] warns: 1 % of it, at most 1 K."""
    share, kelvin = _NOTICED_HEATING
    return min(share * temperature, kelvin)


def heating_warning(photons, name, rise, temperature) -> str:
    """The warning about `photons` (text) that heat `name` steadily by `rise` [K]."""
    return (f'{photons} heat {name} steadily by up to {rise:.3g} K, more than {noticed_heating(temperature):.2g} K. '
            'Frequencies, index and size of the resonator at that power are not those calculated here')


def onset_heating(onsets, rises, name, wave, temperature) -> list:
    """[] or [('warning', text)] where the light warms `name` noticeably before the first vibration grows by itself:
    onset_photon_number and heating_per_photon [K] per row, wave: texts that name the rows."""
    first = min(range(len(onsets)), key=lambda row: abs(onsets[row]) if math.isfinite(onsets[row]) else math.inf,
                default=None)
    if first is None or not math.isfinite(onsets[first]):
        return []
    rise = abs(onsets[first]) * rises[first]
    if not rise > noticed_heating(temperature):            # also nan: no cold place
        return []
    photons = f'the {abs(onsets[first]):.3g} photons at which {wave[first]} starts to oscillate, the first of all,'
    return [('warning', f'{heating_warning(photons, name, rise, temperature)}: onset_photon_number is a rough number')]


def light_is_absorbed(vctx) -> bool:
    """Whether something of a model may absorb light: a conductivity, a pole or a lossy wall (also a value not known
    before the run)."""
    return (any(properties is None or poles or any(
                    evaluates_to(properties.get(name), vctx.parameters, lambda number: number != 0.0)
                    for name in ('sigma_e', 'sigma_m'))
                for _, properties, poles in merged_materials(vctx))
            or any(feature.enabled and feature.type == 'surface_impedance'
                   for physics in vctx.spec.physics for feature in physics.features))


def _coupling_rows(solver, physics, wanted) -> dict:
    """{mechanical mode: (m_eff [kg], x_zpf [m], g0 [Hz], {name: value of the HEAT_FIELDS and HEATING_FIELD columns and
    HEAT_STATED, STEADY_PHOTONS it has})} of the solid's optomechanical_coupling named `wanted` (None: the first whose
    light was found); {} without one. ValueError for a named coupling that is missing or not solved."""
    couplings = list(getattr(solver, 'optomechanical_couplings', ()))
    if wanted is not None:
        coupling = next((coupling for coupling in couplings if coupling.name == wanted), None)
        if coupling is None or coupling.table is None:
            raise ValueError(f"physics '{physics}' has no evaluated optomechanical_coupling '{wanted}'")
        if coupling.table.get('absent'):
            raise ValueError(f"physics '{physics}', optomechanical_coupling '{wanted}': {coupling.table['notes'][0]}")
    else:
        coupling = next((coupling for coupling in couplings
                         if coupling.table is not None and not coupling.table.get('absent')), None)
        if coupling is None:
            return {}
    columns = list(coupling.table['columns'])
    index = [columns.index(name) for name in _COUPLING_COLUMNS]
    heat = {name: columns.index(name) for name in (*HEAT_FIELDS, HEATING_FIELD) if name in columns}
    stated = {name: coupling.table[name] for name in (HEAT_STATED, STEADY_PHOTONS) if coupling.table.get(name)}
    return {int(row[index[0]]): (*(float(row[position]) for position in index[1:]),
                                 {**{name: float(row[position]) for name, position in heat.items()}, **stated})
            for row in coupling.table['rows']}


def bath_modes(session, records, couplings=None) -> list:
    """One dict per mode of the filled mechanical_bath records (record order, row order) with exactly the
    model.quantum_seam.MechanicalModeData fields: physics, mode, omega [rad/s], gamma = omega / Q [rad/s],
    quality_factor, effective_mass [kg], zero_point_motion [m], g0 [rad/s] (2 pi x the coupling table's g0 [Hz]),
    bath_temperature [K], bath_model, sources ((quality_factor, source), (bath_temperature, source)); HEAT_FIELDS,
    HEATING_FIELD, HEAT_STATED and STEADY_PHOTONS only where the coupling table has them, PHOTON_BATH_PARAM only where
    the bath has that table. The coupling row
    comes from couplings {physics: optomechanical_coupling name} or the solid's first evaluated coupling, matched by
    mechanical_mode; without one effective_mass, zero_point_motion and g0 are NaN (MechanicalModeData refuses them).
    ValueError for an unfilled record or a mode two baths list."""
    couplings = couplings or {}
    modes, seen = [], set()
    for record in records:
        if record.kind != MECHANICAL_BATH_FEATURE:
            continue
        table = record_result(record, 'the mechanical bath table needs the quantum_noise bath stage')
        rows = _coupling_rows(session.physics[record.physics], record.physics, couplings.get(record.physics))
        measured = record.values.get(PHOTON_BATH_PARAM)
        lit = {PHOTON_BATH_PARAM: tuple(measured)} if measured else {}
        for row, quality_source, temperature_source in zip(table['rows'], table['quality_sources'],
                                                           table['temperature_sources']):
            number = int(row[0])
            if (record.physics, number) in seen:
                raise ValueError(f"vibration mode {number} of '{record.physics}' is listed by two mechanical_bath "
                                 'features: give each mode one bath')
            seen.add((record.physics, number))
            omega, quality = hz_to_rad(row[1]), float(row[2])
            effective_mass, zero_point_motion, g0_hz, heat = rows.get(number, (math.nan, math.nan, math.nan, {}))
            modes.append({'physics': record.physics, 'mode': number, 'omega': omega, 'gamma': omega / quality,
                          'quality_factor': quality, 'effective_mass': effective_mass,
                          'zero_point_motion': zero_point_motion,
                          'g0': hz_to_rad(g0_hz) if math.isfinite(g0_hz) else math.nan,
                          'bath_temperature': float(row[4]), 'bath_model': table['bath_model'],
                          'sources': (('quality_factor', quality_source), ('bath_temperature', temperature_source)),
                          **heat, **lit})
    return modes


# ---- cavity_drive / quantum_readout (optical physics) and feedback_cooling (solid): their shared Params ----
# = physics.em.resonance_budget.EXTERNAL_PORT (not imported: this module stays below physics): the port of an
# external_linewidth without a solved port (em_modes rings, em_fdfd_bor, an em_fdfd port left empty)
DRIVE_EXTERNAL_PORT = 'external'
DRIVE_PORT_PARAM = 'port'
DETUNING_UNITS = ('linewidth', 'mechanical', 'hz')
DETUNING_REFERENCES = ('effective', 'bare')   # = open_sol.quantum.optomechanics.DETUNING_REFERENCES
INPUT_STATES = ('coherent', 'squeezed', 'thermal')
QUADRATURE_CHOICES = ('fixed', 'optimal')
READOUT_PARAM = 'readout'                     # feedback_cooling: the quantum_readout feature it feeds back from

DRIVE_PARAMS = (
    Param(OPTICAL_MODE_PARAM, 'int', 1, label='Optical resonance', min=1,
          help='Resonance (em_modes: mode) number, 1-based in the order of the optical solve, that the laser drives. '
               'An optomechanical_coupling naming this physics must name the same optical_mode (validation error '
               'otherwise): its g0 table is the coupling of this mode.',
          tip='Which light resonance the laser drives (1 = the first one found).'),
    Param('linewidth', 'float', 0.0, label='Linewidth override', unit='Hz', min=0.0,
          help='Total energy decay rate kappa / (2 pi) [Hz] (full width at half maximum) of the driven mode; 0 = '
               'from the solve (loss budget: the solved rate with the drive port taken at external_linewidth when '
               'that is given). A value replaces the total; the part not in a port is internal loss (absorption and '
               'radiation, undetected).',
          tip='Width of the resonance in hertz. Leave 0 to use the width the simulation computes; enter a measured '
              'value to replace it.'),
    Param('external_linewidth', 'float', 0.0, label='Coupling linewidth override', unit='Hz', min=0.0,
          help='Decay rate into the drive port, kappa_ex / (2 pi) [Hz]; 0 = the solved rate of the port. Required '
               f"(> 0) without a solved port (em_fdfd_bor, em_modes without a loss_budget external_linewidth, an "
               f"em_fdfd drive with port empty): the port is then named '{DRIVE_EXTERNAL_PORT}' and added to the "
               'solved linewidth. Must not exceed the linewidth.',
          tip='How strongly the resonance is coupled to the waveguide or fibre that brings the laser in, as a '
              'linewidth in hertz. 0 uses the computed value of the port.'),
    Param('power', 'float', 1e-6, label='Laser power', unit='W', min=0.0, min_exclusive=True,
          help='Laser power [W] arriving at the drive port (2D models: real watts of a device of the solved '
               'cross-section; the decay rates do not depend on the length).',
          tip='Power of the laser arriving at the resonator, in watts.'),
    Param('detuning', 'float', -0.5, label='Detuning',
          help='Main detuning Delta = omega_laser - omega_cavity in detuning_unit (negative = red = cooling): '
               'linewidth = multiples of kappa / (2 pi), mechanical = multiples of the first coupled vibration '
               'frequency (-1 = the red sideband), hz = Hz. The bath table columns, the readout and the feedback use it.',
          tip='How far the laser is tuned from the resonance, in the unit chosen below. Negative values (laser below '
              'the resonance, red side) cool the vibration; positive values heat it.'),
    Param('detuning_unit', 'choice', 'linewidth', label='Detuning unit', choices=DETUNING_UNITS,
          choice_labels=(('linewidth', 'Resonance widths'), ('mechanical', 'Vibration frequencies'),
                         ('hz', 'Hertz')),
          help='Unit of detuning and detuning_scan: linewidth (the kappa / (2 pi) used), mechanical (the frequency of '
               'the first coupled vibration mode; needs one) or hz.',
          tip='Unit of the detuning values.\n\n- Resonance widths: -0.5 is half a width below the resonance.\n- '
              'Vibration frequencies: -1 puts the laser one vibration frequency below the resonance.\n- Hertz.'),
    Param('detuning_reference', 'choice', 'effective', label='Detuning measured from', choices=DETUNING_REFERENCES,
          choice_labels=(('effective', 'Resonance shifted by the light'), ('bare', 'Resonance without light')),
          help='effective: from the resonance pulled by the static radiation-pressure shift (one steady state); bare: '
               'from the unshifted resonance (the lowest-photon branch of a bistable drive).',
          tip='Whether the detuning counts from the resonance as shifted by the light pushing on the structure, or '
              'from the resonance without light.'),
    Param('detuning_scan', 'float_list', (), label='Detuning scan',
          help='Further detunings (detuning_unit) of the result curve; the main detuning is always included. An '
               'unstable detuning (blue side above the parametric instability) fails the run naming it; with '
               f'{LIGHT_HEATING_FEATURE} it stays, without occupation, with the amplitude of the oscillation.',
          tip='Extra detunings at which the cooling is computed, to draw it as a curve.'),
    Param('input_state', 'choice', 'coherent', label='Laser noise', choices=INPUT_STATES,
          choice_labels=(('coherent', 'Ideal laser (shot noise)'), ('squeezed', 'Squeezed light'),
                         ('thermal', 'Extra classical noise')),
          help='Noise of the light entering the drive port: coherent = vacuum fluctuations (shot noise), squeezed '
               '(squeezing_db, antisqueezing_db, squeezing_angle), thermal = excess_noise added to both quadratures.',
          tip='Noise of the incoming laser light: ideal, squeezed (quieter than ideal in one quadrature) or with extra '
              'noise.'),
    Param('squeezing_db', 'float', 0.0, label='Squeezing', unit='dB', min=0.0,
          visible_if=(('input_state', ('squeezed',)),),
          help='Noise reduction below shot noise [dB, >= 0] of the squeezed quadrature of the input light.',
          tip='How far the noise of the squeezed quadrature lies below the ideal laser, in decibels.'),
    Param('antisqueezing_db', 'float', 0.0, label='Anti-squeezing', unit='dB', min=0.0,
          visible_if=(('input_state', ('squeezed',)),),
          help='Noise above shot noise [dB] of the orthogonal quadrature; 0 = squeezing_db (a pure state); below '
               'squeezing_db is unphysical (run error).',
          tip='How far the noise of the other quadrature lies above the ideal laser. 0 means as much as the '
              'squeezing (the purest state).'),
    Param('squeezing_angle', 'float', 0.0, label='Squeezed quadrature', unit='deg',
          visible_if=(('input_state', ('squeezed',)),),
          help='Quadrature angle [deg] of the squeezed quadrature, from the amplitude quadrature of the input laser '
               '(0 = amplitude squeezed, 90 = phase squeezed).',
          tip='Which quadrature is squeezed: 0 degrees is the amplitude (intensity) of the laser, 90 degrees its '
              'phase.'),
    Param('excess_noise', 'float', 0.0, label='Extra noise', unit='1', min=0.0,
          visible_if=(('input_state', ('thermal',)),),
          help='Classical noise added to both quadratures of the input light, in shot-noise units (0 = coherent).',
          tip='Extra noise of the laser in both quadratures, in units of the ideal laser noise.'),
)
BACKWARD_POWER_PARAM, MODE_SPLITTING_PARAM, WAVE_SPLITTING_PARAM = 'backward_power', 'mode_splitting', 'wave_splitting'
# cavity_drive on em_fdfd_bor alone: light that film waves turn around
SCATTERING_DRIVE_PARAMS = (
    Param(BACKWARD_POWER_PARAM, 'float', 0.0, label='Power from the other side', unit='W', min=0.0,
          help='Only with an optomechanical_coupling of scattering counter_propagating: power [W] of light of the same '
               'laser that enters the port the other way round and drives the wave that travels against the first one. '
               'Not together with mode_splitting (the phase between the two would matter).',
          tip='Laser power sent around the resonator in the opposite direction, for light that waves turn around. 0: '
              'the laser enters from one side only.'),
    Param(MODE_SPLITTING_PARAM, 'float', 0.0, label='Splitting by roughness', unit='Hz', min=0.0,
          help='Only with an optomechanical_coupling of scattering counter_propagating: distance [Hz] of the two peaks '
               'into which a fixed roughness splits the resonance (it scatters light backwards at half that rate). The '
               'detuning then counts from the middle between the peaks. 0 = a smooth resonator.',
          tip='Distance between the two peaks of a split resonance, in hertz. Real resonators often show two peaks '
              'because roughness reflects a little light. 0: one peak.'),
    Param(WAVE_SPLITTING_PARAM, 'float', 0.0, label='Splitting of the waves by an uneven rim', unit='Hz', min=0.0,
          help='Only with an optomechanical_coupling of scattering counter_propagating: a rim that is not quite round '
               'couples the '
               'wave with the light to the one against it at half this rate, the same for every wave listed in the '
               'mechanical_bath. Without a flow their one frequency f becomes f -+ half of it (two standing waves); '
               'with a flow '
               'that sets the two apart by D: mean -+ sqrt(D^2 + wave_splitting^2) / 2. A number you give (e.g. '
               'measured), not '
               'computed from a shape; up to 10 % of f. Not together with backward_power or mode_splitting (the phase '
               'between '
               'the rim and the light from behind would matter). Several waves: their lines must not overlap, for the '
               'same reason. '
               '0 = an even rim.',
          tip='Distance in hertz between the two peaks that a slightly uneven rim makes of a pair of waves running '
              'opposite ways, '
              'without vortices. 0: a perfectly round rim.'),
)
SIDEBAND_PARAMS = (
    Param('detection_efficiency', 'float', 1.0, label='Detection efficiency', unit='1', min=0.0, min_exclusive=True,
          max=1.0,
          help='Efficiency eta in (0, 1] of the detector behind the port, in the _noise series alone: beaten with a '
               'strong second laser the light gives 1 + eta x flux, in units of the shot noise.',
          tip='Fraction of the outgoing light that the detector measures (1 = perfect).'),
)
READOUT_PARAMS = (
    Param('detection_efficiency', 'float', 1.0, label='Detection efficiency', unit='1', min=0.0, min_exclusive=True,
          max=1.0,
          help='Overall efficiency eta in (0, 1] after the port (transmission to the detector x photodiode quantum '
               'efficiency x homodyne visibility^2); loss before the port is in the resonance linewidths.',
          tip='Fraction of the light leaving the resonator that the detector actually measures (1 = perfect).'),
    Param('quadrature', 'choice', 'fixed', label='Measured quadrature', choices=QUADRATURE_CHOICES,
          choice_labels=(('fixed', 'At the angle below'), ('optimal', 'Quietest at each frequency')),
          help="fixed: homodyne at quadrature_angle; optimal: output_noise is the minimum over the angle at each "
               "analysis frequency (series output_noise_max and optimal_angle added). The displacement budget and "
               'feedback_cooling always use quadrature_angle.',
          tip='Measure one fixed quadrature of the light, or show the quietest quadrature at every frequency.'),
    Param('quadrature_angle', 'float', 90.0, label='Quadrature angle', unit='deg',
          help='Homodyne angle [deg] from the amplitude quadrature of the light leaving the port (90 = phase: the '
               'position readout; with no light leaving the port, from the intracavity amplitude). 0 is blind to the '
               'motion at zero detuning (the displacement budget then fails naming it).',
          tip='Which quadrature of the outgoing light is measured: 90 degrees (the phase) carries the motion of the '
              'structure, 0 degrees (the intensity) does not on resonance.'),
    Param('mechanical_physics', 'ref', '', label='Vibration of', ref_kind='physics', optional=True,
          help='Solid whose vibration mode the displacement budget refers to; empty = the first coupled solid.',
          tip='The solid whose motion the measurement is referred to. Leave empty for the first one.'),
    Param('mechanical_mode', 'int', 0, label='Vibration mode', min=0,
          help='Vibration mode number (as in the mechanical_bath table) of the displacement budget; 0 = the first '
               'coupled mode of that solid.',
          tip='Which vibration the displacement noise refers to; 0 takes the first one.'),
)
FEEDBACK_PARAMS = (
    Param(READOUT_PARAM, 'str', '', label='Measurement',
          help='Name of the quantum_readout feature (on the driven optical physics) whose photocurrent drives the '
               'feedback, at its quadrature_angle and detection_efficiency; empty = the only one of the cavity_drive '
               '(a readout a parametric_source names does not count).',
          tip='Name of the measurement feature whose signal is fed back. Leave empty when there is only one.'),
    Param('mechanical_mode', 'int', 1, label='Vibration mode', min=1,
          help='Vibration mode number of this solid that is cold-damped (it needs a mechanical_bath row and a g0 '
               'row of the coupling to the driven resonance).',
          tip='Which vibration of this solid is cooled by the feedback.'),
    Param('feedback_damping', 'float_list', (), label='Feedback damping values', unit='Hz', min=0.0,
          min_exclusive=True,
          help='Feedback damping rates Gamma_fb / (2 pi) [Hz] of the result curve; empty = 41 log-spaced values from '
               '0.01 x the mechanical damping to the smaller of 1e6 x it and 0.1 x the mechanical frequency. The '
               'optimum is searched between the smallest and the largest value.',
          tip='Strengths of the feedback, as extra damping in hertz. Leave empty for an automatic range.'),
    Param('filter_bandwidth', 'float', 0.0, label='Filter bandwidth', unit='Hz', min=0.0,
          help='Low-pass corner f_f [Hz] of the derivative filter that turns the position signal into a velocity; 0 '
               '= 30 x the mechanical frequency. Lower values shift the frequency and inject less broadband noise.',
          tip='Bandwidth of the electronic filter of the feedback loop, in hertz. 0 chooses a value well above the '
              'vibration frequency.'),
)

TRANSDUCER_CIRCUIT_RESONATOR, TRANSDUCER_CIRCUIT_LINE = 'resonator', 'line'
TRANSDUCER_CIRCUITS = (TRANSDUCER_CIRCUIT_RESONATOR, TRANSDUCER_CIRCUIT_LINE)
ELECTROMECHANICAL_PARAM = 'electromechanical_coupling'   # microwave_optical_transducer: the coupling feature it reads
_RESONATOR_ONLY = (('circuit', (TRANSDUCER_CIRCUIT_RESONATOR,)),)
TRANSDUCER_PARAMS = (
    Param(ELECTROMECHANICAL_PARAM, 'str', '', label='Electromechanical coupling',
          help='Name of the electromechanical_coupling feature of this solid (the electrode, the circuit capacitance '
               'or impedance and the line impedance); empty = the only one.',
          tip='Name of the feature that describes the electrode and its circuit. Leave empty when there is only one.'),
    Param('circuit', 'choice', TRANSDUCER_CIRCUIT_RESONATOR, label='Microwave side', choices=TRANSDUCER_CIRCUITS,
          choice_labels=((TRANSDUCER_CIRCUIT_RESONATOR, 'Microwave resonator'),
                         (TRANSDUCER_CIRCUIT_LINE, 'Line on the electrode')),
          help='resonator: an LC mode on the electrode (total_capacitance or impedance of the coupling feature), read '
               'through external_linewidth; line: the transmission line (line_impedance) on the electrode itself.',
          tip='Whether the electrode is part of a microwave resonator, or connected directly to a microwave cable.'),
    Param('mechanical_mode', 'int', 1, label='Vibration mode', min=1,
          help='Vibration mode number that carries the conversion: an empty microwave_frequency of the coupling '
               'feature tunes the resonator to it, and the closed-form numbers are of this mode alone. Every bathed '
               'vibration mode coupled to the driven resonance takes part in the solution.',
          tip='The vibration that passes the signal on.'),
    Param('external_linewidth', 'float', 0.0, label='Microwave coupling linewidth', unit='Hz', min=0.0,
          visible_if=_RESONATOR_ONLY,
          help='Energy decay rate / (2 pi) [Hz] of the microwave resonator into the signal line; > 0 required.',
          tip='How strongly the microwave resonator is connected to its cable, as a linewidth in hertz.'),
    Param('internal_linewidth', 'float', 0.0, label='Microwave loss linewidth', unit='Hz', min=0.0,
          visible_if=_RESONATOR_ONLY,
          help='Energy decay rate / (2 pi) [Hz] of the microwave resonator into its own losses.',
          tip='Losses of the microwave resonator itself, as a linewidth in hertz.'),
    Param('temperature', 'float', 0.0, label='Microwave temperature', unit='K', min=0.0,
          help='Temperature [K] of the microwave resonator loss and of the photons arriving on the line.',
          tip='Temperature of the microwave circuit and its cable, in kelvin.'),
    Param('line_temperature', 'float', None, label='Line temperature', unit='K', min=0.0, optional=True,
          help='Temperature [K] of the photons arriving on the line when it differs from temperature.',
          tip='Temperature of the cable, when it is not that of the resonator.'),
    Param('optical_port', 'str', '', label='Optical port',
          help='Port of the driven optical resonance that the light signal uses; empty = the port of the cavity_drive.',
          tip='Port through which the converted light leaves. Leave empty for the port of the laser.'),
    Param('span', 'float', 0.0, label='Frequency span', unit='Hz', min=0.0,
          help='Width [Hz] of the frequency axis, centred on the largest conversion; 0 = 10 x the bandwidth.',
          tip='Width of the plotted frequency range. 0 chooses ten times the bandwidth.'),
    Param('n_points', 'int', 401, label='Number of frequencies', min=3, max=100001,
          help='Points of the frequency axis (a small matrix product each; an odd number has one on the peak).',
          tip='Number of points of the plotted curve.'),
)


# ---- parametric_source (optical physics): processes, pump inputs and the coupling process each one reads ----
PARAMETRIC_DEGENERATE, PARAMETRIC_NONDEGENERATE, PARAMETRIC_KERR, PARAMETRIC_KERR_PAIR = (
    'degenerate', 'nondegenerate', 'kerr', 'kerr_pair')
PARAMETRIC_PROCESSES = (PARAMETRIC_DEGENERATE, PARAMETRIC_NONDEGENERATE, PARAMETRIC_KERR, PARAMETRIC_KERR_PAIR)
PARAMETRIC_PAIR_PROCESSES = (PARAMETRIC_NONDEGENERATE, PARAMETRIC_KERR_PAIR)   # signal and idler modes
PUMP_PARAMETER_INPUT, PUMP_POWER_INPUT = 'pump_parameter', 'pump_power'
PUMP_INPUTS = (PUMP_PARAMETER_INPUT, PUMP_POWER_INPUT)
COUPLING_PARAM = 'coupling'                   # parametric_source: the nonlinear_mode_coupling it reads (pump_power)
# the nonlinear_mode_coupling process a source reads (= physics.em.nonlinear_coupling CHI2_DEGENERATE /
# CHI2_NONDEGENERATE / KERR; not imported: this module stays below physics)
PARAMETRIC_COUPLING_PROCESS = {PARAMETRIC_DEGENERATE: 'chi2_degenerate', PARAMETRIC_NONDEGENERATE: 'chi2_nondegenerate',
                               PARAMETRIC_KERR: 'kerr', PARAMETRIC_KERR_PAIR: 'kerr'}
