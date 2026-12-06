"""The quantum_noise study: optical and mechanical modes at the classical operating point, then Gaussian quantum noise
(cooling, readout spectra, feedback, squeezing) over the analysis frequencies. The first stages are those of the
optomechanics study (model.study_optomechanics helpers); the quantum stages are the handlers of _QUANTUM_STAGES, one
per quantum feature kind (model.definition_quantum records), added by the work packages that add the features."""
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .definition_helpers import study_frequencies
from .definition_quantum import (CAVITY_DRIVE_FEATURE, LOSS_BUDGET_FEATURE, MECHANICAL_BATH_FEATURE,
                                 NONLINEAR_COUPLING_FEATURE, OPTICAL_MODE_PARAM, OPTICAL_QUANTUM_FEATURES,
                                 PARTNER_MODE_PARAM, PARTNER_PHYSICS_PARAM, QUANTUM_FEATURES, bath_modes, bath_table,
                                 feature_records, rad_to_hz, record_optical_physics, thermal_occupation)
from .definition_quantum import (COOLING_COLUMNS, COOLING_UNITS, DISPLACEMENT_SERIES, DRIVE_EXTERNAL_PORT,
                                 DRIVE_MODE_SERIES, DRIVE_PORT_PARAM, DRIVE_SERIES, FEEDBACK_COOLING_FEATURE,
                                 FEEDBACK_SERIES, OUTPUT_NOISE_SERIES, QUANTUM_READOUT_FEATURE, READOUT_PARAM,
                                 hz_to_rad, mode_series_name)
from .schema import QUANTUM_NOISE_STUDY, STATIONARY_STUDY, Issue, Param, StudyType, feature_path
from .solver_hooks import EigenfrequencySolver, ModeCouplingSolver, ModeSolver
from .study import (Cancelled, LogEvent, _background_fixed_point_params, _background_stage, _count_progress,
                    _frequency_range_issues, _scipy_issues, _selected_physics, _solve_static_states)
from .study_optomechanics import (MECHANICAL_STAGE, MODE_COUNT_PARAMS, OPTICAL_STAGE, coupled_optical_modes,
                                  optomechanical_roles, solve_mechanical_stage, solve_optical_stage)

STUDY_NAME = QUANTUM_NOISE_STUDY
QUANTUM_STAGE = 'Quantum noise'   # progress stage of the quantum stage handlers (only with records they handle)
_COUPLING_FEATURE = 'optomechanical_coupling'


@dataclass
class QuantumRun:
    """What a quantum stage handler reads and writes (one per run, built after the mode stages): the solved optical and
    mechanical physics, the records and the run's emit / cancel. The g0 rows are each mechanical solver's
    optomechanical_couplings[i].table (filled by the mechanical stage); the shown optical mode is
    optical_modes[name]."""
    session: object
    values: dict                  # the resolved study settings
    frequencies: np.ndarray       # analysis frequencies [Hz], ascending (study_frequencies), float64
    optical: list                 # optical physics names, runner order
    optical_modes: dict           # optical physics -> its selected mode / resonance number (1-based)
    mechanical: list              # solid physics with optomechanical couplings, runner order ([] = optical only)
    records: list                 # every QuantumFeatureRecord of the run (definition_quantum.feature_records order)
    emit: object                  # the QUANTUM_STAGE emit (Progress / LogEvent)
    control: object
    service: object
    summary: dict = field(default_factory=dict)   # the run summary 'quantum' (JSON-able; non-finite floats survive io)
    # the bath stage's definition_quantum.bath_modes dicts (MechanicalModeData fields; g0 rad/s, NaN without a coupling
    # row), one per bathed mode; [] before it or without a mechanical_bath
    mechanical_modes: list = field(default_factory=list)
    # the drive stage's operating point: {'record', 'optical' (quantum_seam.OpticalModeData), 'mechanical' ([the
    # coupled MechanicalModeData]), 'drive' (DriveData, main detuning first), 'cooling' (the seam's cooling dict)};
    # None before it or without a cavity_drive
    drive: dict | None = None
    # the readout stage's quantum_seam.ReadoutData per quantum_readout feature name (feedback / later stages reuse it)
    readouts: dict = field(default_factory=dict)

    def solver(self, name):
        """The solver of physics `name`."""
        return self.session.runner.physics[name]

    def records_of(self, kind) -> list:
        """The run's records of one feature kind (apply order)."""
        return [record for record in self.records if record.kind == kind]

    def checkpoint(self):
        """Cancel check between records: raises study.Cancelled (the run then reports 'cancelled')."""
        self.control.checkpoint(self.service)


def _solve_mechanical_bath(run, records):
    """Quantum stage of MECHANICAL_BATH_FEATURE: each record's bath table (definition_quantum.bath_table: Q, the
    mode-weighted bath temperature, n_th) on its solid's modes of the mechanical stage, then run.mechanical_modes (the
    MechanicalModeData dicts with the g0 of the solid's first evaluated optomechanical_coupling) and the summary
    'mechanical' entries per bathed mode; ValueError for a bath on a solid the mechanical stage did not solve."""
    for record in records:
        run.checkpoint()
        if record.physics not in run.mechanical:
            raise ValueError(f"{MECHANICAL_BATH_FEATURE} '{record.feature}': physics '{record.physics}' was not "
                             f'eigen-solved by the mechanical stage (it needs an enabled {_COUPLING_FEATURE} in the '
                             f'{STUDY_NAME} study)')
        record.result = bath_table(run.session, run.solver(record.physics), record)
        table = record.result
        run.emit(LogEvent('info', f"{record.physics}: mechanical bath '{record.feature}': "
                                  + '; '.join(f'mode {row[0]} Q = {row[2]:.4g} ({quality}), T = {row[4]:.4g} K '
                                              f'({temperature}), n_th = {row[5]:.4g}'
                                              for row, quality, temperature in zip(table['rows'],
                                                                                   table['quality_sources'],
                                                                                   table['temperature_sources']))))
    run.mechanical_modes = bath_modes(run.session, records)
    bathed = {mode['physics'] for mode in run.mechanical_modes}
    run.summary['mechanical'] = (
        [{'physics': name} for name in run.mechanical if name not in bathed]
        + [{'physics': mode['physics'], 'mode': mode['mode'], 'frequency': rad_to_hz(mode['omega']),
            'quality_factor': mode['quality_factor'], 'bath_temperature': mode['bath_temperature'],
            'thermal_occupation': thermal_occupation(mode['omega'], mode['bath_temperature']),
            'g0': rad_to_hz(mode['g0']) if np.isfinite(mode['g0']) else float('nan')}
           for mode in run.mechanical_modes])


# --- cavity drive, readout and feedback stages (model.quantum_seam: rad/s in, rad/s out; Hz only at the results) ---
def _hz(value):
    """value / (2 pi) for a reference number that may be NaN / inf by design (rad_to_hz refuses those)."""
    return float(value) / (2.0 * math.pi)


def _drive_optical_mode(run, record, number=None, linewidth='linewidth', external_linewidth='external_linewidth'):
    """quantum_seam.OpticalModeData of the driven resonance (number None: the record's optical_mode; a parametric
    source passes its idler with the idler_* value names) from the solver's loss budget (rad/s) and the overrides:
    kappa_ex = record.values[external_linewidth] or the solved rate of the port; kappa = the solved total with the port
    taken at kappa_ex, or the record.values[linewidth] override; the other solved ports stay open channels. ValueError
    without a port rate."""
    from .quantum_seam import OpticalModeData
    values = record.values
    number = int(values[OPTICAL_MODE_PARAM] if number is None else number)
    budget = run.solver(record.physics).loss_budget(number)
    port = values.get(DRIVE_PORT_PARAM) or DRIVE_EXTERNAL_PORT
    ports = {str(name): float(rate) for name, rate in budget['kappa_ports'].items()}
    if values[external_linewidth] > 0.0:
        kappa_external, external_source = hz_to_rad(values[external_linewidth]), 'override'
    elif ports.get(port, 0.0) > 0.0:
        kappa_external, external_source = ports[port], 'port'
    else:
        raise ValueError(f"{record.kind} '{record.feature}': the port '{port}' of resonance {number} of "
                         f"'{record.physics}' has no solved decay rate (ports: {', '.join(ports) or 'none'}): set "
                         f'{external_linewidth}')
    kappa, kappa_source = float(budget['kappa']) - ports.get(port, 0.0) + kappa_external, 'solve'
    if values[linewidth] > 0.0:
        kappa, kappa_source = hz_to_rad(values[linewidth]), 'override'
    return OpticalModeData(record.physics, number, float(np.real(budget['omega'])), kappa, kappa_external,
                           float(budget['kappa_absorption']), float(budget['kappa_radiation']),
                           tuple((name, rate) for name, rate in ports.items() if name != port),
                           (('kappa', kappa_source), ('kappa_external', external_source)), port)


def _drive_couplings(run, record) -> dict:
    """{solid: name of its first evaluated optomechanical_coupling naming the driven physics and optical_mode}."""
    number = int(record.values[OPTICAL_MODE_PARAM])
    couplings = {}
    for name in run.mechanical:
        for coupling in getattr(run.solver(name), 'optomechanical_couplings', ()):
            if (coupling.optical_physics == record.physics and int(coupling.optical_mode) == number
                    and coupling.table is not None):
                couplings.setdefault(name, coupling.name)
    return couplings


def _drive_mechanical_modes(run, record) -> tuple:
    """([quantum_seam.MechanicalModeData] of the bathed modes of every solid coupled to the driven resonance, notes);
    ValueError for a coupled solid without a mechanical_bath. A bathed mode without a g0 row is left out (noted)."""
    from .quantum_seam import MechanicalModeData
    couplings = _drive_couplings(run, record)
    baths = [bath for bath in run.records_of(MECHANICAL_BATH_FEATURE) if bath.physics in couplings]
    missing = [name for name in couplings if name not in {bath.physics for bath in baths}]
    if missing:
        raise ValueError(f"{CAVITY_DRIVE_FEATURE} '{record.feature}': solid(s) {', '.join(missing)} couple to the "
                         f"driven resonance of '{record.physics}' but have no {MECHANICAL_BATH_FEATURE} (quality "
                         'factor and bath temperature of the modes): add one')
    modes, notes = [], []
    for row in bath_modes(run.session, baths, couplings):
        if not math.isfinite(row['g0']):
            notes.append(f"vibration mode {row['mode']} of '{row['physics']}' has no row in its coupling "
                         f"'{couplings[row['physics']]}' (n_mechanical_modes): left out of the drive")
            continue
        modes.append(MechanicalModeData(**row))
    return modes, notes


def _drive_detunings(record, optical, mechanical) -> np.ndarray:
    """Main detuning then detuning_scan [rad/s] (repeats dropped) from detuning_unit: linewidth x kappa, mechanical x
    the first coupled Omega_m, hz x 2 pi; ValueError for 'mechanical' without a coupled mode."""
    values = record.values
    unit = values['detuning_unit']
    if unit == 'mechanical':
        if not mechanical:
            raise ValueError(f"{CAVITY_DRIVE_FEATURE} '{record.feature}': detuning_unit 'mechanical' needs a coupled "
                             'vibration mode (none couples to the driven resonance)')
        scale = mechanical[0].omega
    else:
        scale = optical.kappa if unit == 'linewidth' else 2.0 * math.pi
    detunings = []
    for value in [values['detuning'], *(values['detuning_scan'] or ())]:
        detuning = float(value) * scale
        if not any(abs(detuning - other) <= 1e-12 * max(abs(other), scale) for other in detunings):
            detunings.append(detuning)
    return np.array(detunings, dtype=np.float64)


def _mode_label(mode) -> str:
    return f"vibration mode {mode.mode} of '{mode.physics}'"


def _cooling_rows(run, mechanical, numbers, notes):
    """Append COOLING_COLUMNS at the main detuning to every mechanical_bath table (NaN for a mode the drive does not
    couple, with a note)."""
    index = {(mode.physics, mode.mode): column for column, mode in enumerate(mechanical)}
    for bath in run.records_of(MECHANICAL_BATH_FEATURE):
        table = bath.result
        table['columns'] = list(table['columns']) + list(COOLING_COLUMNS)
        table['units'] = list(table['units']) + list(COOLING_UNITS)
        table.setdefault('notes', [])
        for row in table['rows']:
            column = index.get((bath.physics, int(row[0])))
            if column is None:
                row.extend([math.nan] * len(COOLING_COLUMNS))
                table['notes'].append(f'mode {row[0]}: not coupled to the driven resonance (quantum columns NaN)')
                continue
            mode = mechanical[column]
            occupation = float(numbers['occupation'][0, column])
            row.extend([rad_to_hz(mode.g0), rad_to_hz(numbers['coupling_rate'][0, column]),
                        float(numbers['cooperativity'][0, column]),
                        float(numbers['quantum_cooperativity'][0, column]),
                        rad_to_hz(numbers['optical_damping'][0, column]),
                        rad_to_hz(numbers['optical_spring'][0, column]),
                        occupation, float(numbers['occupation_rates'][0, column]),
                        float(numbers['occupation_limit'][0, column]), occupation / (occupation + 1.0)])
        table['notes'].extend(notes)


def _solve_cavity_drive(run, records):
    """Quantum stage of CAVITY_DRIVE_FEATURE (one record: validation): OpticalModeData from the loss budget and the
    overrides, the coupled bathed vibration modes, the detunings, model.quantum_seam.cooling; fills the 'xy' result,
    the mechanical_bath quantum columns, run.drive and the summary 'drive'."""
    from .quantum_seam import DriveData, cooling, drive_input_covariance
    if len(records) != 1:
        raise ValueError(f"{len(records)} {CAVITY_DRIVE_FEATURE} features "
                         f"({', '.join(record.feature for record in records)}): the {STUDY_NAME} study drives one")
    record = records[0]
    run.checkpoint()
    values = record.values
    if record.physics not in run.optical:
        raise ValueError(f"{CAVITY_DRIVE_FEATURE} '{record.feature}': physics '{record.physics}' was not solved as "
                         'optical physics')
    optical = _drive_optical_mode(run, record)
    mechanical, notes = _drive_mechanical_modes(run, record)
    detunings = _drive_detunings(record, optical, mechanical)
    covariance = drive_input_covariance(values['input_state'], values['squeezing_db'], values['antisqueezing_db'],
                                        math.radians(values['squeezing_angle']), values['excess_noise'])
    drive = DriveData(float(values['power']), detunings, covariance, values['detuning_reference'])
    numbers = cooling(optical, mechanical, drive)
    run.drive = {'record': record, 'optical': optical, 'mechanical': mechanical, 'drive': drive, 'cooling': numbers}
    order = np.argsort(detunings, kind='stable')
    series = {'photon_number': numbers['photon_number'][order],
              'detuning_effective': rad_to_hz(numbers['detuning_effective'][order])}
    units = dict(DRIVE_SERIES)
    for column, mode in enumerate(mechanical):
        for name, unit in DRIVE_MODE_SERIES:
            key = mode_series_name(name, mode.physics, mode.mode)
            data = numbers[name][order, column]
            series[key], units[key] = (rad_to_hz(data) if unit == 'Hz' else data), unit
    if not mechanical:
        notes.append('no vibration mode couples to the driven resonance: the optical mode alone')
    record.result = {
        'kind': 'xy', 'x': rad_to_hz(detunings[order]), 'x_label': 'Detuning', 'x_unit': 'Hz',
        'y_label': 'Drive', 'series': series, 'series_units': units, 'main_detuning': rad_to_hz(detunings[0]),
        'frequency': rad_to_hz(optical.omega), 'linewidth': rad_to_hz(optical.kappa),
        'external_linewidth': rad_to_hz(optical.kappa_external),
        'escape_efficiency': optical.kappa_external / optical.kappa, 'power': float(values['power']),
        'port': optical.port,
        'detuning_reference': values['detuning_reference'], 'detuning_unit': values['detuning_unit'],
        'input_state': values['input_state'], 'sources': [list(item) for item in optical.sources],
        'mechanical_modes': [{'physics': mode.physics, 'mode': mode.mode, 'frequency': rad_to_hz(mode.omega),
                              'g0': rad_to_hz(mode.g0), 'quality_factor': mode.quality_factor}
                             for mode in mechanical],
        'uncertainty_margin': float(numbers['uncertainty_margin']),
        'commutator_residual': float(numbers['commutator_residual']), 'notes': notes}
    _cooling_rows(run, mechanical, numbers, notes)
    run.summary['drive'] = {
        'feature': record.feature, 'physics': record.physics, 'optical_mode': optical.mode,
        'frequency': rad_to_hz(optical.omega), 'linewidth': rad_to_hz(optical.kappa),
        'external_linewidth': rad_to_hz(optical.kappa_external), 'power': float(values['power']),
        'main_detuning': rad_to_hz(detunings[0]), 'photon_number': float(numbers['photon_number'][0]),
        'modes': [{'physics': mode.physics, 'mode': mode.mode,
                   'cooperativity': float(numbers['cooperativity'][0, column]),
                   'optical_damping': rad_to_hz(numbers['optical_damping'][0, column]),
                   'occupation': float(numbers['occupation'][0, column])}
                  for column, mode in enumerate(mechanical)]}
    run.emit(LogEvent('info', f"{record.physics}: cavity drive '{record.feature}': resonance {optical.mode}, "
                              f'kappa / 2 pi = {rad_to_hz(optical.kappa):.4g} Hz ({optical.sources[0][1]}), kappa_ex / '
                              f'2 pi = {rad_to_hz(optical.kappa_external):.4g} Hz ({optical.sources[1][1]}), P = '
                              f"{values['power']:.4g} W, {detunings.size} detuning(s); at Delta / 2 pi = "
                              f"{rad_to_hz(detunings[0]):.4g} Hz: n_cav = {numbers['photon_number'][0]:.4g}"
                              + ''.join(f"; {_mode_label(mode)}: C = {numbers['cooperativity'][0, column]:.4g}, "
                                        f"n = {numbers['occupation'][0, column]:.4g}"
                                        for column, mode in enumerate(mechanical))))
    for note in notes:
        run.emit(LogEvent('warning', f"{record.physics}: cavity drive '{record.feature}': {note}"))


def _readout_reference(record, mechanical) -> int:
    """1-based position in the coupled modes of the readout's mechanical_physics / mechanical_mode (0 / empty = the
    first coupled mode, of that solid); 1 without coupled modes; ValueError when none matches."""
    physics, number = record.values.get('mechanical_physics') or None, int(record.values['mechanical_mode'])
    if not mechanical:
        return 1
    for position, mode in enumerate(mechanical, start=1):
        if (physics is None or mode.physics == physics) and (number == 0 or mode.mode == number):
            return position
    raise ValueError(f"{QUANTUM_READOUT_FEATURE} '{record.feature}': no coupled vibration mode "
                     f"{number or 'any'} of '{physics or 'any solid'}'; coupled: "
                     f"{', '.join(f'{mode.physics} {mode.mode}' for mode in mechanical)}")


def _solve_quantum_readout(run, records):
    """Quantum stage of QUANTUM_READOUT_FEATURE: per record model.quantum_seam.readout_spectra at the main detuning over
    the analysis frequencies; fills the 'xy' result, run.readouts and the summary 'readouts'."""
    from .quantum_seam import ReadoutData, readout_spectra
    entries = []
    for record in records:
        run.checkpoint()
        if run.drive is None or run.drive['record'].physics != record.physics:
            raise ValueError(f"{QUANTUM_READOUT_FEATURE} '{record.feature}': no enabled {CAVITY_DRIVE_FEATURE} on "
                             f"'{record.physics}' (the readout detects the driven resonance)")
        values, drive = record.values, run.drive
        mechanical = drive['mechanical']
        readout = ReadoutData('homodyne', math.radians(values['quadrature_angle']),
                              float(values['detection_efficiency']), _readout_reference(record, mechanical),
                              values.get(DRIVE_PORT_PARAM) or '')
        numbers = readout_spectra(drive['optical'], mechanical, 0, drive['drive'], readout, run.frequencies)
        run.readouts[record.feature] = readout
        optimal = values['quadrature'] == 'optimal'
        noise = numbers['output_noise_min'] if optimal else numbers['output_noise']
        if not np.all(np.isfinite(noise)) or np.any(noise <= 0.0):
            raise RuntimeError(f"{QUANTUM_READOUT_FEATURE} '{record.feature}': output noise not finite > 0 (min "
                               f'{float(np.min(noise))!r} shot-noise units)')
        series = {'output_noise': noise, 'output_noise_db': 10.0 * np.log10(noise)}
        if optimal:
            series['output_noise_max'] = numbers['output_noise_max']
            series['optimal_angle'] = np.degrees(numbers['optimal_angle'])
        if mechanical:
            series.update({name: numbers[name] for name, _unit in DISPLACEMENT_SERIES})
        units = {name: unit for name, unit in OUTPUT_NOISE_SERIES + DISPLACEMENT_SERIES if name in series}
        reference = mechanical[readout.reference_mode - 1] if mechanical else None
        commutator = numbers['output_commutator_error']
        port = readout.port or drive['optical'].port
        record.result = {
            'kind': 'xy', 'x': run.frequencies.copy(), 'x_label': 'Analysis frequency', 'x_unit': 'Hz',
            'y_label': 'Noise', 'series': series, 'series_units': units,
            'log_x': bool(run.frequencies[0] > 0.0 and run.values.get('log_spacing', True)),
            'quadrature': values['quadrature'], 'quadrature_angle': float(values['quadrature_angle']),
            'detection_efficiency': float(values['detection_efficiency']), 'port': port,
            'detuning': rad_to_hz(drive['drive'].detunings[0]), 'photon_number': float(numbers['photon_number']),
            'carrier_phase': math.degrees(numbers['carrier_phase']),
            'mechanical_mode': None if reference is None else {'physics': reference.physics, 'mode': reference.mode},
            'uncertainty_margin': float(numbers['uncertainty_margin']),
            'commutator_residual': float(numbers['commutator_residual']),
            'output_commutator_error': None if commutator is None else float(commutator),
            'notes': [] if commutator is not None else ['output_commutator_error not evaluated: a Brownian bath has no '
                                                        'white commutator (rotating_wave baths allow the check)']}
        best = int(np.argmin(noise))
        entries.append({'feature': record.feature, 'port': port,
                        'min_output_noise_db': float(series['output_noise_db'][best]),
                        'frequency_of_min': float(run.frequencies[best])})
        run.emit(LogEvent('info', f"{record.physics}: quantum readout '{record.feature}' (port '{port}', "
                                  f"{values['quadrature']} quadrature, eta = {values['detection_efficiency']:.4g}): "
                                  f"least noise {entries[-1]['min_output_noise_db']:.4g} dB re shot noise at "
                                  f"{entries[-1]['frequency_of_min']:.4g} Hz"))
    run.summary['readouts'] = entries


def _solve_feedback_cooling(run, records):
    """Quantum stage of FEEDBACK_COOLING_FEATURE: per record model.quantum_seam.feedback of its vibration mode from
    the named readout at the main detuning; fills the 'xy' result and the summary 'feedback'."""
    from .quantum_seam import feedback
    entries = []
    for record in records:
        run.checkpoint()
        values, drive = record.values, run.drive
        label = f"{FEEDBACK_COOLING_FEATURE} '{record.feature}'"
        if drive is None or not run.readouts:
            raise ValueError(f'{label}: needs an enabled {CAVITY_DRIVE_FEATURE} and {QUANTUM_READOUT_FEATURE}')
        name = values[READOUT_PARAM] or (next(iter(run.readouts)) if len(run.readouts) == 1 else '')
        if name not in run.readouts:
            raise ValueError(f"{label}: readout '{values[READOUT_PARAM]}' is not one solved quantum_readout "
                             f"({', '.join(run.readouts)}): name one")
        mechanical = drive['mechanical']
        index = next((position for position, mode in enumerate(mechanical)
                      if mode.physics == record.physics and mode.mode == int(values['mechanical_mode'])), None)
        if index is None:
            raise ValueError(f"{label}: vibration mode {values['mechanical_mode']} of '{record.physics}' is not "
                             'coupled to the driven resonance (it needs a mechanical_bath row and a g0 row)')
        dampings = hz_to_rad(values['feedback_damping']) if values['feedback_damping'] else None
        numbers = feedback(drive['optical'], mechanical, drive['drive'], run.readouts[name], index, dampings,
                           hz_to_rad(values['filter_bandwidth']))
        conditional = float(numbers['conditional_occupation'])
        series = {'occupation': numbers['occupation'], 'occupation_rotating_wave': numbers['occupation_rotating_wave'],
                  'realised_damping': rad_to_hz(numbers['realised_damping']),
                  'conditional_occupation': np.full(numbers['dampings'].size, conditional)}
        notes = []
        if numbers['optimum_at_edge']:
            notes.append('the optimum lies at an end of the feedback damping range: widen it')
        if not math.isfinite(numbers['minimum_occupation_rotating_wave']):
            notes.append('no rotating-wave reference (no backaction heating or no net mechanical damping)')
        record.result = {
            'kind': 'xy', 'x': rad_to_hz(numbers['dampings']), 'x_label': 'Feedback damping', 'x_unit': 'Hz',
            'y_label': 'Occupation', 'series': series, 'series_units': dict(FEEDBACK_SERIES), 'log_x': True,
            'log_y': True, 'readout': name, 'mechanical_mode': {'physics': record.physics,
                                                                'mode': int(values['mechanical_mode'])},
            'optimal_damping': rad_to_hz(numbers['optimal_damping']),
            'minimum_occupation': float(numbers['minimum_occupation']),
            'optimum_at_edge': bool(numbers['optimum_at_edge']), 'conditional_occupation': conditional,
            'conditional_occupation_rotating_wave': float(numbers['conditional_occupation_rotating_wave']),
            'optimal_damping_rotating_wave': _hz(numbers['optimal_damping_rotating_wave']),
            'minimum_occupation_rotating_wave': float(numbers['minimum_occupation_rotating_wave']),
            'measurement_limit': float(numbers['measurement_limit']), 'efficiency': float(numbers['efficiency']),
            'backaction_rate': float(numbers['backaction_rate']),
            'filter_bandwidth': rad_to_hz(numbers['filter_bandwidth']),
            'uncertainty_margin': float(numbers['uncertainty_margin']), 'notes': notes}
        entries.append({'feature': record.feature, 'physics': record.physics, 'mode': int(values['mechanical_mode']),
                        'optimal_damping': record.result['optimal_damping'],
                        'minimum_occupation': record.result['minimum_occupation'],
                        'conditional_occupation': conditional})
        run.emit(LogEvent('info', f"{record.physics}: feedback cooling '{record.feature}' of mode "
                                  f"{values['mechanical_mode']} from '{name}': least occupation "
                                  f"{record.result['minimum_occupation']:.4g} at Gamma_fb / 2 pi = "
                                  f"{record.result['optimal_damping']:.4g} Hz (conditional state "
                                  f'{conditional:.4g}, measurement limit {numbers["measurement_limit"]:.4g})'))
        for note in notes:
            run.emit(LogEvent('warning', f"{record.physics}: feedback cooling '{record.feature}': {note}"))
    run.summary['feedback'] = entries


# --- extension points ------------------------------------------------------------------------------------------------
# Quantum stages in run order: (feature kind, handler(run: QuantumRun, records: its QuantumFeatureRecords)) -> None. A
# handler fills record.result of every record it gets (the run raises RuntimeError otherwise), may add notes and
# entries to run.summary, raises ValueError for a run-time impossibility (unstable detuning, missing Q: integration
# design B4.2) and calls run.checkpoint() between records. Order: the bath first (the bath numbers every later stage
# reads), then the drive (run.drive: the operating point; it appends the quantum columns to the bath tables), the
# readout (run.readouts), the feedback (reads both); WP5b adds (PARAMETRIC_SOURCE_FEATURE, ...) after them. The handlers
# call model.quantum_seam (imported inside them: classical runs never load open_sol.quantum).
_QUANTUM_STAGES = ((MECHANICAL_BATH_FEATURE, _solve_mechanical_bath), (CAVITY_DRIVE_FEATURE, _solve_cavity_drive),
                   (QUANTUM_READOUT_FEATURE, _solve_quantum_readout),
                   (FEEDBACK_COOLING_FEATURE, _solve_feedback_cooling))
# Kinds whose records the solver (or the feature's result callback) fills without a quantum stage: WP2
# LOSS_BUDGET_FEATURE (LossBudgetSolver after the optical eigen-solve), WP5a NONLINEAR_COUPLING_FEATURE
# (ModeCouplingSolver.evaluate_mode_couplings, called by this run after the optical stage).
SOLVER_FILLED_KINDS = (LOSS_BUDGET_FEATURE, NONLINEAR_COUPLING_FEATURE)


def handled_kinds() -> frozenset:
    """Quantum feature kinds this study solves (a quantum stage or the solver): any other enabled quantum feature is a
    validation error and a refusal of the run."""
    return frozenset(kind for kind, _handler in _QUANTUM_STAGES) | frozenset(SOLVER_FILLED_KINDS)


def _run_quantum_noise(session, values, emit, control, service):
    """Background fixed point, background couplings once, the optical solves (mode chosen by _optical_modes), the
    nonlinear mode couplings, the vibration modes with the g0 tables and one snapshot per mechanical mode (as
    optomechanics), then the quantum stages of the records present; an optical-only run keeps one final snapshot."""
    runner = session.runner
    frequencies = np.asarray(study_frequencies(values, ascending=True), dtype=np.float64)
    records = feature_records(runner.physics)
    _refuse_unhandled(records)
    named = record_optical_physics(records)
    mechanical, optical, background = optomechanical_roles(runner.physics, _selected_physics(session), STUDY_NAME,
                                                           [name for name in runner.physics if name in named])
    for name in optical:
        if not isinstance(runner.physics[name], (ModeSolver, EigenfrequencySolver)):
            raise TypeError(f"the {STUDY_NAME} study solves physics '{name}' as optical physics, but its solver "
                            f'{type(runner.physics[name]).__name__} has no mode or eigen-solve (ModeSolver / '
                            'EigenfrequencySolver)')
    modes = _optical_modes(runner.physics, mechanical, optical, records)
    staged = [(kind, handler, [record for record in records if record.kind == kind])
              for kind, handler in _QUANTUM_STAGES]
    staged = [entry for entry in staged if entry[2]]
    for _kind, _handler, stage_records in staged:   # an earlier run's result must not survive a failure of this one
        for record in stage_records:
            record.result = None
            record.notes.clear()
    stage = _background_stage(
        session, background, mechanical + optical, values, emit, control, service,
        ('quantum noise', 'a quantum noise study feeds no optical or mechanical mode back into other physics'),
        f'Quantum noise study: {len(frequencies)} analysis frequencies, {frequencies[0]:.4g}-{frequencies[-1]:.4g} '
        f"Hz; optical physics {', '.join(optical)}; mechanical physics {', '.join(mechanical) or 'none'}; quantum "
        f"features {', '.join(record.feature for record in records) or 'none'}; background physics "
        f"{', '.join(background) or 'none'}",
        [OPTICAL_STAGE] + [MECHANICAL_STAGE] * bool(mechanical) + [QUANTUM_STAGE] * bool(staged))
    status, n_found = stage.status, 0
    if status == 'completed':
        _solve_static_states(runner, mechanical, True, emit)
        status = solve_optical_stage(session, optical, modes, values, stage.stages.stage_emit(OPTICAL_STAGE), control,
                                     service)
        stage.recorder.fixed_physics |= frozenset(optical)   # their selected mode stays shown through the snapshots
    if status == 'completed':
        _evaluate_mode_couplings(runner.physics, records, emit)
    if status == 'completed' and mechanical:
        status, n_found = solve_mechanical_stage(session, mechanical, values, stage.recorder, stage.live,
                                                 stage.stages.stage_emit(MECHANICAL_STAGE), control, service)
    run = QuantumRun(session, values, frequencies, optical, modes, mechanical, records,
                     stage.stages.stage_emit(QUANTUM_STAGE) if staged else emit, control, service,
                     {'features': [{'feature': record.feature, 'kind': record.kind, 'physics': record.physics}
                                   for record in records],
                      'optical': [{'physics': name, 'mode': modes[name]} for name in optical],
                      'mechanical': [{'physics': name} for name in mechanical]})
    if status == 'completed' and staged:
        status = _solve_quantum_stages(run, staged)
    if not mechanical:   # no mechanical snapshots: one of the optical state (the quantum stages change no field)
        stage.recorder.record(final=True, label='quantum noise' if status == 'completed' else None)
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_found, 'tick_unit': 'resonance', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_resonances': n_found,
            'noise_frequencies': frequencies.tolist() if status == 'completed' else [], 'quantum': run.summary}


def _refuse_unhandled(records):
    """ValueError naming every record whose kind this study does not solve (validation reports them first)."""
    handled = handled_kinds()
    unhandled = [f"{record.kind} '{record.physics}.{record.feature}'" for record in records
                 if record.kind not in handled]
    if unhandled:
        raise ValueError(f"the {STUDY_NAME} study does not solve the quantum feature(s) {', '.join(unhandled)}: no "
                         'quantum stage handles their kind yet (study_quantum_noise._QUANTUM_STAGES)')


def _optical_modes(physics, mechanical, optical, records) -> dict:
    """{optical physics: mode number its solve selects}: the first optomechanical_coupling's optical_mode naming it
    (coupled_optical_modes), else the optical_mode of the first optical quantum record on it, else the partner_mode of
    a record naming it as partner_physics, else 1."""
    modes = coupled_optical_modes(physics, mechanical)
    for record in records:
        number = record.values.get(OPTICAL_MODE_PARAM)
        if record.kind in OPTICAL_QUANTUM_FEATURES and number:
            modes.setdefault(record.physics, int(number))
    for record in records:
        partner, number = record.values.get(PARTNER_PHYSICS_PARAM), record.values.get(PARTNER_MODE_PARAM)
        if record.kind in OPTICAL_QUANTUM_FEATURES and partner and number:
            modes.setdefault(partner, int(number))
    return {name: modes.get(name, 1) for name in optical}


def _evaluate_mode_couplings(physics, records, emit):
    """ModeCouplingSolver.evaluate_mode_couplings(physics) of every physics owning a nonlinear_mode_coupling record
    (after the optical stage: both partners solved); TypeError when its solver lacks the hook."""
    owners = []
    for record in records:
        if record.kind == NONLINEAR_COUPLING_FEATURE and record.physics not in owners:
            owners.append(record.physics)
    for name in owners:
        solver = physics[name]
        if not isinstance(solver, ModeCouplingSolver):
            raise TypeError(f"physics '{name}' has a {NONLINEAR_COUPLING_FEATURE} feature, but its solver "
                            f'{type(solver).__name__} has no evaluate_mode_couplings (solver_hooks.ModeCouplingSolver)')
        solver.evaluate_mode_couplings(physics)
        emit(LogEvent('info', f'{name}: nonlinear mode couplings evaluated'))


def _solve_quantum_stages(run, staged) -> str:
    """Every (kind, handler, records) of staged in order with progress per kind and cancel checks -> status;
    RuntimeError when a handler leaves a record without result."""
    runner = run.session.runner
    total = sum(len(records) for _kind, _handler, records in staged)
    wall_start, done = time.perf_counter(), 0
    try:
        for kind, handler, records in staged:
            run.checkpoint()
            run.emit(_count_progress(runner, done / total, done, wall_start,
                                     f"quantum: {kind} ({', '.join(record.feature for record in records)})",
                                     'feature'))
            handler(run, records)
            missing = [record.feature for record in records if record.result is None]
            if missing:
                raise RuntimeError(f"the {kind} quantum stage left no result for {', '.join(missing)}")
            done += len(records)
    except Cancelled:
        return 'cancelled'
    run.emit(_count_progress(runner, 1.0, done, wall_start, f'{done} quantum feature(s) solved', 'feature'))
    return 'completed'


def _validate_quantum_noise(vctx, values):
    """Errors without scipy, for a frequency range that does not increase, without an optomechanical_coupling or optical
    quantum feature, for an enabled quantum feature no stage handles yet and for more than one cavity_drive; info for
    none (the run then gives the optomechanics stages only)."""
    issues = _scipy_issues(STUDY_NAME, 'host shift-invert eigensolvers') + _frequency_range_issues(values)
    enabled = [(physics, feature) for physics in vctx.spec.physics for feature in physics.features if feature.enabled]
    if not any(feature.type == _COUPLING_FEATURE or feature.type in OPTICAL_QUANTUM_FEATURES
               for _physics, feature in enabled):
        features = ', '.join(OPTICAL_QUANTUM_FEATURES)
        issues.append(Issue('error', ('study',), f'the {STUDY_NAME} study needs an {_COUPLING_FEATURE} feature on a '
                                                 'solid_mechanics physics (it names the optical physics) or a quantum '
                                                 f'feature on an optical physics ({features})'))
    handled = handled_kinds()
    for physics, feature in enabled:
        if feature.type in QUANTUM_FEATURES and feature.type not in handled:
            issues.append(Issue('error', feature_path(physics, feature),
                                f'{feature.type} is not solved by the {STUDY_NAME} study yet (no quantum stage '
                                'handles it): disable it'))
    drives = [(physics, feature) for physics, feature in enabled if feature.type == CAVITY_DRIVE_FEATURE]
    for physics, feature in drives[1:]:
        first = f'{drives[0][0].name}.{drives[0][1].name}'
        issues.append(Issue('error', feature_path(physics, feature),
                            f"a second {CAVITY_DRIVE_FEATURE} (the first is '{first}'): the {STUDY_NAME} study drives "
                            'one optical mode per model'))
    if not drives:
        issues.append(Issue('info', ('study',), f'no enabled {CAVITY_DRIVE_FEATURE}: the {STUDY_NAME} study solves the '
                                                'optical and mechanical modes and the g0 tables (as optomechanics) '
                                                'and no driven quantum noise figure'))
    return issues + _drive_relation_issues(vctx, enabled, drives[0] if drives else None)


def _feature_values(vctx, physics, feature):
    """Resolved values of an enabled feature (None when its type is unknown or a value does not resolve: reported
    at the feature)."""
    try:
        feature_type = vctx.registry.physics_type(physics.type).feature_type(feature.type)
    except KeyError:
        return None
    return vctx.values(feature_type.params, feature.params if isinstance(feature.params, dict) else {})


def _drive_relation_issues(vctx, enabled, drive) -> list:
    """Errors for a quantum_readout / feedback_cooling without a cavity_drive, a readout on another physics, a
    feedback naming no (or an ambiguous) readout or a solid not coupled to the drive; for a solid coupled to the
    driven physics through another optical_mode or without a mechanical_bath; for detuning_unit 'mechanical' or a
    readout mechanical_physics without a coupled solid."""
    readouts = [(physics, feature) for physics, feature in enabled if feature.type == QUANTUM_READOUT_FEATURE]
    feedbacks = [(physics, feature) for physics, feature in enabled if feature.type == FEEDBACK_COOLING_FEATURE]
    issues = []
    if drive is None:
        for physics, feature in readouts + feedbacks:
            issues.append(Issue('error', feature_path(physics, feature), f'{feature.type} needs an enabled '
                                                                          f'{CAVITY_DRIVE_FEATURE} (the driven '
                                                                          'resonance it reads)'))
        return issues
    drive_physics, drive_feature = drive
    drive_values = _feature_values(vctx, drive_physics, drive_feature) or {}
    drive_mode = drive_values.get(OPTICAL_MODE_PARAM)
    coupled = []
    for physics, feature in enabled:
        if feature.type != _COUPLING_FEATURE:
            continue
        values = _feature_values(vctx, physics, feature) or {}
        if values.get('optical_physics') != drive_physics.name:
            continue
        coupled.append(physics.name)
        if drive_mode is not None and values.get(OPTICAL_MODE_PARAM) not in (None, drive_mode):
            issues.append(Issue('error', feature_path(physics, feature),
                                f"optical_mode {values[OPTICAL_MODE_PARAM]} differs from the {CAVITY_DRIVE_FEATURE} "
                                f"'{drive_feature.name}' (resonance {drive_mode}): the drive needs the g0 of the "
                                'driven resonance'))
    bathed = {physics.name for physics, feature in enabled if feature.type == MECHANICAL_BATH_FEATURE}
    for name in dict.fromkeys(coupled):
        if name not in bathed:
            issues.append(Issue('error', ('physics', name), f"'{name}' couples to the driven resonance of "
                                                            f"'{drive_physics.name}' but has no enabled "
                                                            f'{MECHANICAL_BATH_FEATURE} (the quality factor and bath '
                                                            'temperature of its modes): add one'))
    if drive_values.get('detuning_unit') == 'mechanical' and not coupled:
        issues.append(Issue('error', feature_path(drive_physics, drive_feature),
                            "detuning_unit 'mechanical' needs a solid coupled to the driven resonance"))
    readout_names = [feature.name for physics, feature in readouts]
    for physics, feature in readouts:
        path = feature_path(physics, feature)
        if physics.name != drive_physics.name:
            issues.append(Issue('error', path, f"the {CAVITY_DRIVE_FEATURE} is on '{drive_physics.name}': a readout "
                                               'detects the driven resonance (put it on that physics)'))
        values = _feature_values(vctx, physics, feature) or {}
        solid = values.get('mechanical_physics')
        if solid and solid not in coupled:
            issues.append(Issue('error', path, f"mechanical_physics '{solid}' is no solid coupled to the driven "
                                               'resonance'))
    for physics, feature in feedbacks:
        path = feature_path(physics, feature)
        values = _feature_values(vctx, physics, feature) or {}
        name = values.get(READOUT_PARAM)
        if not readout_names:
            issues.append(Issue('error', path, f'feedback_cooling needs an enabled {QUANTUM_READOUT_FEATURE} (its '
                                               'measurement)'))
        elif name and name not in readout_names:
            issues.append(Issue('error', path, f"readout '{name}' is no enabled {QUANTUM_READOUT_FEATURE} (enabled: "
                                               f"{', '.join(readout_names)})"))
        elif not name and len(readout_names) > 1:
            issues.append(Issue('error', path, f"readout is empty and there are {len(readout_names)} quantum_readout "
                                               f"features ({', '.join(readout_names)}): name one"))
        if physics.name not in coupled:
            issues.append(Issue('error', path, f"'{physics.name}' is not coupled to the driven resonance of "
                                               f"'{drive_physics.name}' (no {_COUPLING_FEATURE} naming it)"))
    return issues


_PARAMS = (
    Param('frequency_start', 'float', 1e5, label='Start analysis frequency', unit='Hz', min=0.0, min_exclusive=True,
          help='Lowest analysis (sideband) frequency Omega / (2 pi) of the noise spectra, used when frequencies is '
               'empty. Typical: a decade below the lowest mechanical frequency.',
          tip='Lowest frequency of the noise spectra, in hertz. Noise is measured at frequencies offset from the '
              'laser (sidebands), not at the light frequency itself.'),
    Param('frequency_stop', 'float', 1e9, label='Stop analysis frequency', unit='Hz', min=0.0, min_exclusive=True,
          help='Must exceed frequency_start. Typical: a decade above the highest mechanical frequency or the optical '
               'linewidth kappa / (2 pi), whichever is larger.',
          tip="Highest frequency of the noise spectra, in hertz. Must be larger than 'Start analysis frequency'."),
    Param('n_frequencies', 'int', 401, label='Number of analysis frequencies', min=1, max=100000,
          help='Both ends included, spaced as log_spacing selects (1 = the geometric or arithmetic mean). Each is one '
               'small linear solve of the mode equations (no field solve): thousands are cheap.',
          tip='Number of points of the noise spectra between the start and stop frequency. More points resolve '
              'narrow mechanical peaks better and cost almost nothing.'),
    Param('log_spacing', 'bool', True, label='Logarithmic spacing',
          help='true: evenly in log f (spectra spanning decades); false: evenly in f.',
          tip='On: frequencies spaced evenly on a logarithmic scale, suited to a range spanning several decades.'
              '\n\nOff: frequencies spaced evenly (equal steps in hertz), suited to zooming into one peak.'),
    Param('frequencies', 'float_list', None, label='Analysis frequency list', unit='Hz', min=0.0, min_exclusive=True,
          optional=True,
          help='Solved and reported in ascending order; a non-empty list overrides the range.',
          tip='Analysis frequencies in hertz; when filled, it replaces the range above.'),
    *MODE_COUNT_PARAMS,
    *_background_fixed_point_params('the modes are computed'),
)
_DESCRIPTION = (
    'Quantum noise of coupled optical and mechanical modes (linearised, Gaussian states): the optical and mechanical '
    'eigenmodes of the optomechanics study, then the quantum features turn them into figures of merit over the '
    'analysis frequencies. Roles: every solid_mechanics (or solid_mechanics_3d) physics with an '
    'optomechanical_coupling feature is mechanical; the physics those features name, and every physics carrying an '
    f"optical quantum feature ({', '.join(OPTICAL_QUANTUM_FEATURES)}) or named by one as partner_physics, are optical (em_modes: cross-section "
    'modes; em_fdfd_ez / _hz / _bor: n_optical_resonances resonances near the wavelength setting); every other physics '
    'runs as a stationary background physics first, its couplings into the solved physics applied once; couplings or '
    'material properties reading a solved physics are a validation error. Order: background, optical solves (shown '
    "mode: the first coupling's optical_mode, else the optical_mode of the physics' quantum feature, else 1), "
    'nonlinear mode couplings, the vibration modes and g0 table of every coupling with one snapshot per mechanical '
    'mode (labels as optomechanics: "mechanical mode k: f = <Hz> Hz, g0 / 2 pi = <Hz> Hz"; without a mechanical '
    'physics one final snapshot "quantum noise"), then the quantum stages of the features present (bath, drive, '
    'readout, feedback, squeezing; each fills its feature result table / xy). Units: rates and linewidths in result '
    'columns are X / (2 pi) in Hz (kappa / (2 pi) full width at half maximum of the energy decay), occupations in '
    'quanta, noise in shot-noise units (SNU) or dB. Without quantum features the run equals an optomechanics run '
    '(same g0 tables). One cavity_drive per model. ticks = the mechanical snapshots; summary n_resonances, '
    'noise_frequencies [Hz] and quantum {features, optical [{physics, mode}], mechanical [{physics}; a '
    'mechanical_bath replaces its solid\'s entry by one per bathed mode {physics, mode, frequency [Hz], '
    'quality_factor, bath_temperature [K], thermal_occupation, g0 [Hz] (NaN without a coupling row)}], drive '
    '{feature, physics, optical_mode, frequency, linewidth, external_linewidth [Hz], power [W], main_detuning [Hz], '
    'photon_number, modes [{physics, mode, cooperativity, optical_damping [Hz], occupation}]}, readouts [{feature, '
    'port, min_output_noise_db, frequency_of_min [Hz]}], feedback [{feature, physics, mode, optimal_damping [Hz], '
    'minimum_occupation, conditional_occupation}]}. Quantum stages: cavity_drive (one; every solid coupled to the '
    'driven resonance needs a mechanical_bath; an unstable detuning fails the run naming it), quantum_readout (on the '
    'driven physics, at the main detuning) and feedback_cooling (on a coupled solid, from a named readout) need the '
    'drive; their results are cleared at the start of each run.')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): those of optomechanics (the solid's eigenpairs, the optical
    eigenpairs, the background iteration limit) and the analysis frequencies (solve flow text only: the quantum
    numerics are below the time-recipe resolution; never 'harmonic_points', which harmonic-solve recipes read)."""
    listed = values['frequencies']
    return {'eigenpairs': int(values['n_mechanical_modes']), 'optical_eigenpairs': int(values['n_optical_resonances']),
            'fixed_point_limit': int(values['max_iterations']),
            'analysis_frequencies': len(listed) if listed else int(values['n_frequencies'])}


def register(registry):
    """Register the 'quantum_noise' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Quantum noise',
        summary='Computes the light and vibration modes of a structure as in an optomechanics study, then the quantum '
                'noise of the coupled modes: laser cooling of the vibration, the noise of the measured light and '
                'squeezed light. Heat or current physics are first solved to a steady state.',
        description=_DESCRIPTION, params=_PARAMS, background_study=STATIONARY_STUDY, run=_run_quantum_noise,
        validate=_validate_quantum_noise, supports_solved_physics=True,
        feedback_alternative='the optical and mechanical modes and the quantum noise are only tabulated, not fed back',
        time_counts=_time_counts, solver_protocols=(ModeSolver, EigenfrequencySolver)))
