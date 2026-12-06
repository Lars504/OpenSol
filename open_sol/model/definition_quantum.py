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
# features on an optical physics: the quantum_noise study eigen- (or mode-) solves every physics carrying an enabled one
# and every physics a nonlinear_mode_coupling names as its partner (quantum_optical_physics / record_optical_physics:
# the one rule of validation, estimates and run)
OPTICAL_QUANTUM_FEATURES = (LOSS_BUDGET_FEATURE, CAVITY_DRIVE_FEATURE, QUANTUM_READOUT_FEATURE,
                            NONLINEAR_COUPLING_FEATURE, PARAMETRIC_SOURCE_FEATURE)
PARTNER_PHYSICS_PARAM = 'partner_physics'   # nonlinear_mode_coupling: the second optical physics it reads
# the resonance (mode) number, 1-based, an optical quantum feature uses on its own physics / on partner_physics; the
# quantum_noise study selects it for display unless an optomechanical_coupling names that physics (its optical_mode)
OPTICAL_MODE_PARAM = 'optical_mode'
PARTNER_MODE_PARAM = 'partner_mode'
QUANTUM_FEATURES = OPTICAL_QUANTUM_FEATURES + (MECHANICAL_BATH_FEATURE, FEEDBACK_COOLING_FEATURE)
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
OUTPUT_NOISE_SERIES = (('output_noise', '1'), ('output_noise_db', 'dB'), ('output_noise_x', '1'),
                       ('output_noise_p', '1'))
DISPLACEMENT_SERIES = (('displacement_imprecision', 'm^2/Hz'), ('displacement_backaction', 'm^2/Hz'),
                       ('displacement_thermal', 'm^2/Hz'), ('displacement_zero_point', 'm^2/Hz'),
                       ('displacement_total', 'm^2/Hz'), ('displacement_sql', 'm^2/Hz'))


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
               '(mechanical_loss_factor, elastic PML; tensor meshes: the loss factor perturbatively; tetrahedra: + '
               'squeeze films), the mechanical_quality_factor of an optomechanical_coupling; none of them fails the '
               'run naming the mode.',
          tip='Fixed quality factor of the listed vibrations; 0 takes it from the damping the model computes.'),
    Param('bath_model', 'choice', 'brownian', label='Bath model', choices=BATH_MODEL_CHOICES,
          choice_labels=(('brownian', 'Brownian (velocity damping)'),
                         ('rotating_wave', 'Rotating wave (high Q)')),
          help='Bath of the quantum_noise study: brownian = quantum Brownian motion (velocity damping, exact at any '
               'Q), rotating_wave = the amplitude-damping master equation (Q >> 1). The classical table does not '
               'depend on it.',
          tip='How the quantum noise study models the heat bath. Brownian suits any quality factor.'),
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
                     'mechanical_loss_factor of the solid material (or an elastic PML), a thermoelastic_damping '
                     'feature named by an optomechanical_coupling (quality_from), or the mechanical_quality_factor of '
                     'an optomechanical_coupling')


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


def _coupling_rows(solver, physics, wanted) -> dict:
    """{mechanical mode: (m_eff [kg], x_zpf [m], g0 [Hz])} of the solid's optomechanical_coupling named `wanted` (None:
    the first with a table); {} without one. ValueError for a named coupling that is missing or has no table."""
    couplings = list(getattr(solver, 'optomechanical_couplings', ()))
    if wanted is not None:
        coupling = next((coupling for coupling in couplings if coupling.name == wanted), None)
        if coupling is None or coupling.table is None:
            raise ValueError(f"physics '{physics}' has no evaluated optomechanical_coupling '{wanted}'")
    else:
        coupling = next((coupling for coupling in couplings if coupling.table is not None), None)
        if coupling is None:
            return {}
    columns = list(coupling.table['columns'])
    index = [columns.index(name) for name in _COUPLING_COLUMNS]
    return {int(row[index[0]]): tuple(float(row[position]) for position in index[1:])
            for row in coupling.table['rows']}


def bath_modes(session, records, couplings=None) -> list:
    """One dict per mode of the filled mechanical_bath records (record order, row order) with exactly the
    model.quantum_seam.MechanicalModeData fields: physics, mode, omega [rad/s], gamma = omega / Q [rad/s],
    quality_factor, effective_mass [kg], zero_point_motion [m], g0 [rad/s] (2 pi x the coupling table's g0 [Hz]),
    bath_temperature [K], bath_model, sources ((quality_factor, source), (bath_temperature, source)). The coupling row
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
        for row, quality_source, temperature_source in zip(table['rows'], table['quality_sources'],
                                                           table['temperature_sources']):
            number = int(row[0])
            if (record.physics, number) in seen:
                raise ValueError(f"vibration mode {number} of '{record.physics}' is listed by two mechanical_bath "
                                 'features: give each mode one bath')
            seen.add((record.physics, number))
            omega, quality = hz_to_rad(row[1]), float(row[2])
            effective_mass, zero_point_motion, g0_hz = rows.get(number, (math.nan, math.nan, math.nan))
            modes.append({'physics': record.physics, 'mode': number, 'omega': omega, 'gamma': omega / quality,
                          'quality_factor': quality, 'effective_mass': effective_mass,
                          'zero_point_motion': zero_point_motion,
                          'g0': hz_to_rad(g0_hz) if math.isfinite(g0_hz) else math.nan,
                          'bath_temperature': float(row[4]), 'bath_model': table['bath_model'],
                          'sources': (('quality_factor', quality_source), ('bath_temperature', temperature_source))})
    return modes
