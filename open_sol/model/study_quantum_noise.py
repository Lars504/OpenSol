"""The quantum_noise study: optical and mechanical modes at the classical operating point, then Gaussian quantum noise
(cooling, readout spectra, feedback, squeezing) over the analysis frequencies. The first stages are those of the
optomechanics study (model.study_optomechanics helpers); the quantum stages are the handlers of _QUANTUM_STAGES, one
per quantum feature kind (model.definition_quantum records), added by the work packages that add the features."""
import math
from dataclasses import dataclass, field

import numpy as np

from ..core import run_times
from ..core.model_check import model_check_of
from .definition_helpers import around_resonance, study_frequencies
from .definition_quantum import (CAVITY_DRIVE_FEATURE, LOSS_BUDGET_FEATURE, MECHANICAL_BATH_FEATURE,
                                 NONLINEAR_COUPLING_FEATURE, OPTICAL_MODE_PARAM, OPTICAL_QUANTUM_FEATURES,
                                 PARTNER_MODE_PARAM, PARTNER_PHYSICS_PARAM, QUANTUM_FEATURES, bath_modes, bath_table,
                                 feature_records, rad_to_hz, record_optical_physics, thermal_occupation)
from .definition_quantum import (COOLING_COLUMNS, COOLING_UNITS, DISPLACEMENT_SERIES, DRIVE_EXTERNAL_PORT,
                                 DRIVE_MODE_SERIES, DRIVE_PORT_PARAM, DRIVE_SERIES, FEEDBACK_COOLING_FEATURE,
                                 FEEDBACK_SERIES, OUTPUT_NOISE_SERIES, QUANTUM_READOUT_FEATURE, READOUT_PARAM,
                                 add_power_split, hz_to_rad, mode_series_name)
from .definition_quantum import (BARE_WITH_HEAT, HEAT_COLUMNS, HEAT_LEFT_OUT, HEAT_SERIES, LIGHT_HEATING_FEATURE,
                                 LIT_BATH_SERIES, SQUEEZED_WITH_HEAT)
from .definition_quantum import (ELECTROMECHANICAL_PARAM, TRANSDUCER_CIRCUIT_RESONATOR, TRANSDUCER_FEATURE,
                                 TRANSDUCER_SERIES, WAVE_SENSES)
from .definition_quantum import (COUPLING_PARAM, PARAMETRIC_COUPLING_PROCESS, PARAMETRIC_KERR, PARAMETRIC_KERR_PAIR,
                                 PARAMETRIC_PAIR_PROCESSES, PARAMETRIC_PAIR_SERIES, PARAMETRIC_SERIES,
                                 PARAMETRIC_SOURCE_FEATURE, PUMP_POWER_INPUT, SIDEBAND_SPECTRUM_FEATURE)
from .resonance_window import (FIXED_ONLY, RESONANCE_SOURCE, judge_lines, open_window, range_param, window_issues,
                               window_params)
from .schema import QUANTUM_NOISE_STUDY, STATIONARY_STUDY, Issue, Param, StudyType, feature_path, refusal_issue
from .solver_hooks import (EigenfrequencySolver, MechanicalBathSolver, ModeCouplingSolver, ModeShapeSolver,
                           ModeSolver)
from .study import (Cancelled, LogEvent, _background_fixed_point_params, _background_stage, _count_progress,
                    _frequency_range_issues, _scipy_issues, _selected_physics, _solve_static_states, joint_order,
                    joint_sources, run_clock)
from .study_eigenfrequency import most_resonances
from .study_optomechanics import (MECHANICAL_STAGE, MODE_COUNT_PARAMS, OPTICAL_STAGE, VIBRATION_SEARCH_PARAMS,
                                  coupled_optical_modes, mode_counts, optomechanical_roles, solve_mechanical_stage,
                                  solve_optical_stage, vibration_search_issues)
from .study_quantum_scattering import (COUNTER_PROPAGATING, heat_left_out, held_light_notes, mean_heating_notes,
                                       scattering_couplings, scattering_relation_issues, solve_scattering_drive,
                                       solve_sideband_spectrum, standing_text, steady_photon_notes,
                                       unscattered_drive_problems)

STUDY_NAME = QUANTUM_NOISE_STUDY
QUANTUM_STAGE = 'Quantum noise'   # progress stage of the quantum stage handlers (only with records they handle)
_COUPLING_FEATURE = 'optomechanical_coupling'
_UNCOUPLED_G0_SHARE = 1e-3   # |g0| of a driven bathed mode / the table's largest |g0| below which the drive warns
# = physics.mechanics.optomechanics_open.DISSIPATIVE_SHARE / LOW_Q (not imported: the model layer stays below physics)
_DISSIPATIVE_SHARE = 0.05    # |g_kappa| / (2 |g0|) above which the drive notes that the linewidth is not constant
_LOW_Q = 1e3                 # optical Q below which an unknown linewidth change is noted


@dataclass
class QuantumRun:
    """What a quantum stage handler reads and writes (one per run, built after the mode stages): the solved optical and
    mechanical physics, the records and the run's emit / cancel. The g0 rows are each mechanical solver's
    optomechanical_couplings[i].table (filled by the mechanical stage); the shown optical mode is
    optical_modes[name]."""
    session: object
    values: dict                  # the resolved study settings
    frequencies: np.ndarray       # analysis frequencies [Hz], ascending (study_frequencies), float64; empty until
                                  # _lay_window has laid a window around a resonance (after the bath stage)
    optical: list                 # optical physics names, runner order
    optical_modes: dict           # optical physics -> its selected mode / resonance number (1-based)
    mechanical: list              # solid physics with optomechanical couplings, runner order ([] = optical only), without
                                  # solids whose modes are part of a film's (study.joint_sources): each mode counts once
    records: list                 # every QuantumFeatureRecord of the run (definition_quantum.feature_records order)
    emit: object                  # the QUANTUM_STAGE emit (Progress / LogEvent)
    control: object
    service: object
    summary: dict = field(default_factory=dict)   # the run summary 'quantum' (JSON-able; non-finite floats survive io)
    # the bath stage's definition_quantum.bath_modes dicts (MechanicalModeData fields; g0 rad/s, NaN without a coupling
    # row), one per bathed mode; [] before it or without a mechanical_bath
    mechanical_modes: list = field(default_factory=list)
    # the drive stage's operating point: {'record', 'optical' (quantum_seam.OpticalModeData), 'mechanical' ([the
    # coupled MechanicalModeData]), 'drive' (DriveData, main detuning first), 'cooling' (the seam's cooling dict)}, or
    # for light that waves turn around {'record', 'optical', 'waves' ([RunningWaveData]), 'scattering'
    # (ScatteringDriveData)}; None before it or without a cavity_drive
    drive: dict | None = None
    # the readout stage's quantum_seam.ReadoutData per quantum_readout feature name (feedback / later stages reuse it);
    # a readout named by a parametric_source is not in it (it detects no driven resonance)
    readouts: dict = field(default_factory=dict)
    # _parametric_numbers per parametric_source feature name (computed once: its readout and its own stage read it)
    parametric: dict = field(default_factory=dict)
    window: object = None         # resonance_window.ResonanceWindow of a window around a vibration mode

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
        if record.physics in joint_sources(run.session.runner.couplings):
            raise ValueError(f"{MECHANICAL_BATH_FEATURE} '{record.feature}': the vibrations of '{record.physics}' are part of the "
                             'joint modes of the film it is coupled to: put the bath on that film')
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
    elif 'q_limit' in budget and external_source == 'port':
        raise ValueError(f"{record.kind} '{record.feature}': the decay rate of resonance {number} of "
                         f"'{record.physics}' is smaller than the error of the solve (Q > {budget['q_limit']:.2g}), so "
                         f'its linewidth is not known: set {linewidth} and {external_linewidth}')
    return OpticalModeData(record.physics, number, float(np.real(budget['omega'])), kappa, kappa_external,
                           float(budget['kappa_absorption']), float(budget['kappa_radiation']),
                           tuple((name, rate) for name, rate in ports.items() if name != port),
                           (('kappa', kappa_source), ('kappa_external', external_source)), port)


def _drive_couplings(run, record) -> dict:
    """{solid: name of its first evaluated optomechanical_coupling naming the driven physics and optical_mode},
    dispersive ones: counter-propagating light took solve_scattering_drive."""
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
    return modes, (notes + _uncoupled_mode_notes(run, couplings, modes)
                   + _linewidth_coupling_notes(run, couplings, modes))


def _linewidth_coupling_notes(run, couplings, modes) -> list:
    """A note per coupled bathed mode whose dissipative coupling (table column g_kappa, d kappa / dx x_zpf) is not small
    against 2 |g0|, or not known: the noise model here keeps kappa constant (the split of d kappa / dx over the ports
    and the absorption, which quantum.MechanicalMode.linewidth_g0 needs, does not follow from the resonance)."""
    notes = []
    for name, coupling_name in couplings.items():
        table = next(item for item in run.solver(name).optomechanical_couplings if item.name == coupling_name).table
        columns = list(table['columns'])
        number_column, g_kappa_column = columns.index('mechanical_mode'), columns.index('g_kappa')
        g_kappa = {int(row[number_column]): float(row[g_kappa_column]) for row in table['rows']}
        for mode in modes:
            if mode.physics != name:
                continue
            rate, g0_hz = g_kappa[int(mode.mode)], _hz(mode.g0)
            if math.isfinite(rate) and abs(rate) > 2.0 * _DISSIPATIVE_SHARE * abs(g0_hz):
                notes.append(f'{_mode_label(mode)} also changes the optical linewidth: g_kappa / 2 pi = {rate:.3g} Hz '
                             f"against g0 / 2 pi = {g0_hz:.3g} Hz ('{coupling_name}'). The cooling, readout and "
                             'feedback numbers here take a constant linewidth, so they are approximate; '
                             'open_sol.quantum.optomechanics takes the change per port (linewidth_g0) once you know '
                             'which loss channel the motion changes')
            elif math.isnan(rate) and table['optical_q_factor'] < _LOW_Q:
                notes.append(f'the change of the optical linewidth with {_mode_label(mode)} is not known '
                             f"('{coupling_name}', column g_kappa): the noise numbers take a constant linewidth")
    return notes


def _uncoupled_mode_notes(run, couplings, modes) -> list:
    """A note per coupled bathed mode whose |g0| is below _UNCOUPLED_G0_SHARE x the largest |g0| of its coupling table
    (often exactly 0 by symmetry: a wine-glass mode under a standing whispering-gallery wave), naming the best mode."""
    notes = []
    for name, coupling_name in couplings.items():
        coupling = next(item for item in run.solver(name).optomechanical_couplings if item.name == coupling_name)
        columns = list(coupling.table['columns'])
        number_column, g0_column = columns.index('mechanical_mode'), columns.index('g0')
        table = [(int(row[number_column]), abs(float(row[g0_column]))) for row in coupling.table['rows']
                 if math.isfinite(float(row[g0_column]))]
        if not table:
            continue
        best_mode, best_g0 = max(table, key=lambda item: item[1])
        for mode in modes:
            g0_hz = abs(_hz(mode.g0))
            if mode.physics == name and g0_hz < _UNCOUPLED_G0_SHARE * best_g0:
                notes.append(f"{_mode_label(mode)} hardly couples to the driven resonance: |g0| / 2 pi = {g0_hz:.3g} "
                             f"Hz against {best_g0:.3g} Hz of mode {best_mode} in '{coupling_name}', so its cooling, "
                             'readout and feedback numbers carry almost no optomechanics. Bath mode '
                             f"{best_mode} instead (mechanical_bath first_mode) or move the solid's target_frequency "
                             'to it')
    return notes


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


HEAT_NOTE = ('the heat of the absorbed light ({:.4g} Hz of the linewidth) also pushes the vibrations: optical_damping, '
             'optical_spring and the occupations are those of radiation pressure and heat together, heat_damping and '
             'heat_spring are the part of the heat. {} the detuning counts from the resonance as it is under this '
             'light')
_HEATLESS = 'The steady heating is not in the working point:'


def _cooling_rows(run, mechanical, numbers, notes):
    """Append COOLING_COLUMNS, HEAT_COLUMNS where absorbed light heats and LIT_BATH_SERIES where a bath follows the
    photon number, at the main detuning to every mechanical_bath table (NaN for a mode the drive does not couple, with a
    note)."""
    heat = (HEAT_COLUMNS if 'heat_damping' in numbers else ()) + (LIT_BATH_SERIES if 'bath_occupation' in numbers
                                                                   else ())
    index = {(mode.physics, mode.mode): column for column, mode in enumerate(mechanical)}
    for bath in run.records_of(MECHANICAL_BATH_FEATURE):
        table = bath.result
        table['columns'] = list(table['columns']) + list(COOLING_COLUMNS) + [name for name, _ in heat]
        table['units'] = list(table['units']) + list(COOLING_UNITS) + [unit for _, unit in heat]
        table.setdefault('notes', [])
        for row in table['rows']:
            column = index.get((bath.physics, int(row[0])))
            if column is None:
                row.extend([math.nan] * (len(COOLING_COLUMNS) + len(heat)))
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
            row.extend(rad_to_hz(numbers[name][0, column]) if unit == 'Hz' else float(numbers[name][0, column])
                       for name, unit in heat)
        table['notes'].extend(notes)


def _solve_cavity_drive(run, records):
    """Quantum stage of CAVITY_DRIVE_FEATURE (one record: validation): OpticalModeData from the loss budget and the
    overrides, the coupled bathed vibration modes, the detunings, model.quantum_seam.cooling; fills the 'xy' result,
    the mechanical_bath quantum columns, run.drive and the summary 'drive'. Light that film waves turn around:
    study_quantum_scattering."""
    from .quantum_seam import DriveData, cooling, drive_input_covariance, power_split
    if len(records) != 1:
        raise ValueError(f"{len(records)} {CAVITY_DRIVE_FEATURE} features "
                         f"({', '.join(record.feature for record in records)}): the {STUDY_NAME} study drives one")
    record = records[0]
    run.checkpoint()
    values = record.values
    if record.physics not in run.optical:
        raise ValueError(f"{CAVITY_DRIVE_FEATURE} '{record.feature}': physics '{record.physics}' was not solved as "
                         'optical physics')
    optical, scattering = _drive_optical_mode(run, record), scattering_couplings(run, record)
    if scattering:
        solve_scattering_drive(run, record, optical, scattering, lambda waves: _drive_detunings(record, optical, waves))
        return
    problems = unscattered_drive_problems(values)
    if problems:
        raise ValueError(f"{CAVITY_DRIVE_FEATURE} '{record.feature}': {'; '.join(problems)}")
    mechanical, notes = _drive_mechanical_modes(run, record)
    detunings = _drive_detunings(record, optical, mechanical)
    covariance = drive_input_covariance(values['input_state'], values['squeezing_db'], values['antisqueezing_db'],
                                        math.radians(values['squeezing_angle']), values['excess_noise'])
    drive = DriveData(float(values['power']), detunings, covariance, values['detuning_reference'])
    numbers = cooling(optical, mechanical, drive, model_check_of(run.session.domain))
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
    heated = 'heat_damping' in numbers
    if heated:
        steady = max(mode.steady_photons for mode in mechanical)
        notes += [HEAT_NOTE.format(rad_to_hz(numbers['absorption_rate']), _HEATLESS if not steady else (
            f'The vibrations are those under the steady heat of {steady:.4g} photons;')), *numbers['notes']]
    left_out, infos = heat_left_out(run, optical, mechanical)
    notes += left_out + mean_heating_notes(mechanical, numbers['photon_number'], detunings)
    notes += held_light_notes(run, optical, numbers['photon_number'])
    for found, texts in zip((notes, infos), steady_photon_notes(mechanical, numbers['photon_number'])):
        found += texts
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
        'commutator_residual': float(numbers['commutator_residual']), 'notes': notes + infos}
    if heated and math.isnan(numbers['uncertainty_margin']):
        record.result['uncertainty_margin_absent'] = 'a vibration grows by itself at every detuning: no steady state'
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
    powers = add_power_split(record.result, run.summary['drive'], *power_split(
        optical, numbers['photon_number'], numbers['laser_frequency'], drive.power), order)
    further = (HEAT_SERIES if heated else ()) + (LIT_BATH_SERIES if 'bath_occupation' in numbers else ())
    for column, mode in enumerate(mechanical):
        for name, unit in further:                        # nan where a wave grows: no rad_to_hz, which refuses it
            key = mode_series_name(name, mode.physics, mode.mode)
            series[key], units[key] = numbers[name][order, column] / (2.0 * math.pi if unit == 'Hz' else 1.0), unit
    run.emit(LogEvent('info', f"{record.physics}: cavity drive '{record.feature}': resonance {optical.mode}, "
                              f'kappa / 2 pi = {rad_to_hz(optical.kappa):.4g} Hz ({optical.sources[0][1]}), kappa_ex / '
                              f'2 pi = {rad_to_hz(optical.kappa_external):.4g} Hz ({optical.sources[1][1]}), P = '
                              f"{values['power']:.4g} W, {detunings.size} detuning(s); at Delta / 2 pi = "
                              f"{rad_to_hz(detunings[0]):.4g} Hz: n_cav = {numbers['photon_number'][0]:.4g}, {powers}"
                              + ''.join(f"; {_mode_label(mode)}: C = {numbers['cooperativity'][0, column]:.4g}, "
                                        f"n = {numbers['occupation'][0, column]:.4g}"
                                        for column, mode in enumerate(mechanical))))
    for level, texts in (('warning', notes), ('info', infos)):
        for note in texts:
            run.emit(LogEvent(level, f"{record.physics}: cavity drive '{record.feature}': {note}"))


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
    the analysis frequencies (a readout named by a parametric_source: that source's numbers, _sourced_readout); fills
    the 'xy' result, run.readouts and the summary 'readouts'."""
    from .quantum_seam import ReadoutData, readout_spectra
    entries = []
    for record in records:
        run.checkpoint()
        source = _readout_source(run, record)
        if source is not None:
            entries.append(_sourced_readout(run, record, source))
            continue
        if run.drive is None or run.drive['record'].physics != record.physics:
            raise ValueError(f"{QUANTUM_READOUT_FEATURE} '{record.feature}': no enabled {CAVITY_DRIVE_FEATURE} on "
                             f"'{record.physics}' (the readout detects the driven resonance)")
        values, drive = record.values, run.drive
        mechanical = drive['mechanical']
        readout = ReadoutData('homodyne', math.radians(values['quadrature_angle']),
                              float(values['detection_efficiency']), _readout_reference(record, mechanical),
                              values.get(DRIVE_PORT_PARAM) or '')
        numbers = readout_spectra(drive['optical'], mechanical, 0, drive['drive'], readout, run.frequencies,
                                  model_check_of(run.session.domain))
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
                           hz_to_rad(values['filter_bandwidth']), model_check_of(run.session.domain))
        conditional = float(numbers['conditional_occupation'])
        series = {'occupation': numbers['occupation'], 'occupation_rotating_wave': numbers['occupation_rotating_wave'],
                  'realised_damping': rad_to_hz(numbers['realised_damping']),
                  'conditional_occupation': np.full(numbers['dampings'].size, conditional)}
        notes = list(numbers['warnings'])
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


# --- transducer stage (quantum_seam.transducer) ---
def _electromechanical_modes(run, record, label):
    """physics.mechanics.electromechanical.ElectrodeModes of the electromechanical_coupling the record names ('' = the
    only one of its solid)."""
    name = record.values[ELECTROMECHANICAL_PARAM]
    solver = run.solver(record.physics)
    couplings = [coupling for coupling in getattr(solver, 'electromechanical_couplings', ())
                 if not name or coupling.name == name]
    if len(couplings) != 1:
        raise ValueError(f"{label}: needs {'the' if name else 'one'} {ELECTROMECHANICAL_PARAM} "
                         f"{repr(name) + ' ' if name else ''}of '{record.physics}' (found {len(couplings)})")
    return couplings[0].evaluate(solver)


def _transducer_circuit(record, electrode, mechanical, label) -> tuple:
    """(quantum_seam.MicrowaveData, [(omega in the circuit, signed rate)] [rad/s] per coupled vibration mode; other
    solids: no microwave coupling) of one transducer record."""
    from .quantum_seam import MicrowaveData, electromechanical_numbers
    values, number = record.values, int(record.values['mechanical_mode'])
    resonant = values['circuit'] == TRANSDUCER_CIRCUIT_RESONATOR
    if resonant and not electrode.circuit.has_resonator:
        raise ValueError(f'{label}: circuit resonator needs total_capacitance or impedance of the '
                         f'{ELECTROMECHANICAL_PARAM}')
    if resonant and not values['external_linewidth'] > 0.0:
        raise ValueError(f'{label}: circuit resonator needs external_linewidth > 0')
    rigid = [mode.mode for mode in mechanical if mode.physics == record.physics and mode.mode not in electrode.modes]
    if rigid:
        raise ValueError(f"{label}: mode(s) {rigid} of '{record.physics}' are rigid motions: leave them out of the "
                         f'{MECHANICAL_BATH_FEATURE}')
    tuned_to = electrode.modes[number]
    electric = []
    for mode in mechanical:
        if mode.physics != record.physics:
            electric.append((mode.omega, 0.0))
            continue
        numbers = electromechanical_numbers(electrode.modes[mode.mode], electrode.circuit, tuned_to)
        electric.append((numbers['omega_loaded'], numbers['coupling']) if resonant else
                        (mode.omega + numbers['line_shift'],
                         math.copysign(numbers['line_rate'], electrode.modes[mode.mode].charge)))
    reference = electromechanical_numbers(tuned_to, electrode.circuit, tuned_to)
    temperature = float(values['temperature'])
    line = values['line_temperature']
    return MicrowaveData(reference['omega_resonator'] if resonant else None, hz_to_rad(values['external_linewidth']),
                         hz_to_rad(values['internal_linewidth']), temperature,
                         temperature if line is None else float(line), reference['capacitive_load']), electric


def _solve_transducer(run, records):
    """Quantum stage of TRANSDUCER_FEATURE: per record model.quantum_seam.transducer of the driven resonance, its bathed
    vibration modes and the circuit of the solid's electromechanical_coupling at the main detuning; fills the 'xy'
    result and the summary 'transducers'."""
    from .quantum_seam import transducer
    entries = []
    for record in records:
        run.checkpoint()
        values, drive = record.values, run.drive
        label = f"{TRANSDUCER_FEATURE} '{record.feature}'"
        if drive is None:
            raise ValueError(f'{label}: needs an enabled {CAVITY_DRIVE_FEATURE}')
        mechanical, number = drive['mechanical'], int(values['mechanical_mode'])
        index = next((position for position, mode in enumerate(mechanical)
                      if mode.physics == record.physics and mode.mode == number), None)
        if index is None:
            raise ValueError(f"{label}: vibration mode {number} of '{record.physics}' is not coupled to the driven "
                             'resonance (it needs a mechanical_bath row and a g0 row)')
        microwave, electric = _transducer_circuit(record, _electromechanical_modes(run, record, label), mechanical,
                                                  label)
        photons = float(drive['cooling']['photon_number'][0])
        detuning = float(drive['cooling']['detuning_effective'][0])
        numbers = transducer(drive['optical'], mechanical, electric, microwave, photons, detuning,
                             drive['drive'].input_covariance, index, values['optical_port'], float(values['span']),
                             int(values['n_points']), model_check_of(run.session.domain))
        spectra, peak, alone = numbers['spectra'], numbers['summary'], numbers['mode_numbers']
        notes = []
        if not numbers['connected']:
            notes.append('nothing is converted: no vibration mode couples to both the light and the electrode (the '
                         'added noise is infinite)')
        if detuning > 0.0:
            notes.append('the laser is above the resonance: conversion_efficiency counts the light at laser + '
                         'microwave frequency; what the opposite sideband does is amplification noise here')
        resonant = microwave.omega is not None
        rate = _hz(electric[index][1])
        spectra['conversion_efficiency'] = spectra['efficiency_up']   # = efficiency_down
        record.result = {
            'kind': 'xy', 'x': numbers['frequencies'], 'x_label': 'Microwave frequency', 'x_unit': 'Hz',
            'y_label': 'Conversion', 'series': {name: spectra[name] for name, _unit in TRANSDUCER_SERIES},
            'series_units': dict(TRANSDUCER_SERIES), 'circuit': values['circuit'],
            'microwave_frequency': _hz(microwave.omega) if resonant else None,
            'mechanical_mode': {'physics': record.physics, 'mode': number, 'frequency': _hz(electric[index][0])},
            'optical_port': values['optical_port'] or drive['optical'].port, 'detuning': _hz(detuning),
            'photon_number': photons, 'peak_frequency': peak['peak_frequency'],
            'peak_efficiency': peak['peak_efficiency'], 'bandwidth': peak['bandwidth'],
            'added_noise_up': peak['added_noise_up'], 'added_noise_down': peak['added_noise_down'],
            'noise_by_input_up': peak.get('noise_by_input_up'), 'noise_by_input_down': peak.get('noise_by_input_down'),
            'electromechanical_coupling_rate': rate if resonant else None,
            'line_linewidth': None if resonant else abs(rate),
            'optomechanical_coupling_rate': _hz(mechanical[index].g0 * math.sqrt(photons)), **alone,
            'uncertainty_margin': float(numbers['uncertainty_margin']),
            'commutator_residual': float(numbers['commutator_residual']),
            'output_commutator_error': float(numbers['output_commutator_error']), 'notes': notes}
        entries.append({'feature': record.feature, 'physics': record.physics, 'mode': number,
                        **{key: record.result[key] for key in ('peak_efficiency', 'peak_frequency', 'bandwidth',
                                                               'added_noise_up', 'added_noise_down')}})
        run.emit(LogEvent('info', f"{record.physics}: transducer '{record.feature}': conversion efficiency "
                                  f"{peak['peak_efficiency']:.4g} at {peak['peak_frequency']:.6g} Hz, bandwidth "
                                  f"{peak['bandwidth']:.4g} Hz, added noise {peak['added_noise_up']:.4g} (to light) / "
                                  f"{peak['added_noise_down']:.4g} (to microwave) photons; C_em = "
                                  f"{alone['cooperativity_microwave']:.4g}, C_om = "
                                  f"{alone['cooperativity_optical']:.4g}"))
        for note in notes:
            run.emit(LogEvent('warning', f"{record.physics}: transducer '{record.feature}': {note}"))
    run.summary['transducers'] = entries


# --- parametric source stage (squeezed light; quantum_seam.parametric_squeezing / kerr_squeezing) ---
def _source_label(record) -> str:
    return f"{PARAMETRIC_SOURCE_FEATURE} '{record.feature}'"


def _readout_source(run, readout) -> object:
    """The parametric_source record on the readout's physics naming it in its readout value, None without one;
    ValueError when two name it."""
    sources = [record for record in run.records_of(PARAMETRIC_SOURCE_FEATURE)
               if record.physics == readout.physics and record.values.get(READOUT_PARAM) == readout.feature]
    if len(sources) > 1:
        raise ValueError(f"{QUANTUM_READOUT_FEATURE} '{readout.feature}' is named by {len(sources)} parametric "
                         f"sources ({', '.join(record.feature for record in sources)}): one detector per source")
    return sources[0] if sources else None


def _source_readout(run, record) -> object:
    """The quantum_readout record a parametric_source names (None for '' = ideal detection); ValueError when no
    readout of its physics has that name."""
    name = record.values.get(READOUT_PARAM) or ''
    if not name:
        return None
    for readout in run.records_of(QUANTUM_READOUT_FEATURE):
        if readout.physics == record.physics and readout.feature == name:
            return readout
    raise ValueError(f"{_source_label(record)}: readout '{name}' is no enabled {QUANTUM_READOUT_FEATURE} of "
                     f"'{record.physics}'")


def _source_coupling(run, record) -> object:
    """The evaluated nonlinear_mode_coupling record a pump_power source reads (its coupling value, or the only one of
    the matching process on its physics) with its modes checked; ValueError otherwise."""
    values, label = record.values, _source_label(record)
    wanted, name = PARAMETRIC_COUPLING_PROCESS[values['process']], values.get(COUPLING_PARAM) or ''
    couplings = [coupling for coupling in run.records_of(NONLINEAR_COUPLING_FEATURE)
                 if coupling.physics == record.physics and coupling.values.get('process') == wanted
                 and (not name or coupling.feature == name)]
    if len(couplings) != 1:
        raise ValueError(f"{label}: pump_power needs {'the' if name else 'one'} {wanted} {NONLINEAR_COUPLING_FEATURE} "
                         f"{repr(name) + ' ' if name else ''}of '{record.physics}' (found {len(couplings)})")
    coupling = couplings[0]
    if coupling.result is None or 'rates' not in coupling.result:
        raise RuntimeError(f"{label}: the {NONLINEAR_COUPLING_FEATURE} '{coupling.feature}' was not evaluated before "
                           'the quantum stages')
    rates = coupling.result['rates']
    pairs = [(OPTICAL_MODE_PARAM, 'mode')]
    if values['process'] in PARAMETRIC_PAIR_PROCESSES:
        pairs.append(('idler_mode', 'idler_mode'))
    for own, theirs in pairs:
        if int(rates.get(theirs, 0)) != int(values[own]):
            raise ValueError(f"{label}: the coupling '{coupling.feature}' reads {own} {rates.get(theirs, 0)}, the "
                             f'source {values[own]}: they must be the same resonance')
    return coupling


def _pump_data(record, coupling):
    """quantum_seam.PumpData of a chi2 pump_power source from its coupling's rates (rad/s); ValueError naming what to
    set when the pump decay rates are unknown."""
    from .quantum_seam import PumpData
    rates, values = coupling.result['rates'], record.values
    missing = [key for key in ('partner_omega', 'partner_kappa', 'partner_kappa_external', 'coupling_rate')
               if key not in rates]
    if missing:
        raise ValueError(f"{_source_label(record)}: the coupling '{coupling.feature}' has no {', '.join(missing)}: set "
                         'its partner_linewidth / partner_external_linewidth, or add a loss_budget with a port on the '
                         f"pump physics '{rates.get('partner_physics')}'")
    return PumpData(float(rates['partner_omega']), float(rates['partner_kappa']),
                    float(rates['partner_kappa_external']), float(rates['coupling_rate']),
                    float(values[PUMP_POWER_INPUT]), hz_to_rad(values['pump_detuning']))


def _coupling_notes(record, coupling, signal, numbers) -> list:
    """chi2 pump_power: a solved frequency mismatch above the signal linewidth (reported, not applied) and a table
    threshold differing from the source's (other signal / idler linewidths in the coupling) at zero detunings."""
    rates, values, notes = coupling.result['rates'], record.values, []
    if abs(rates['frequency_mismatch']) > signal.kappa:
        notes.append(f"the solved frequency mismatch of '{coupling.feature}' ({_hz(rates['frequency_mismatch']):.6g} "
                     f"Hz) exceeds the signal linewidth and is not applied: the signal detuning is "
                     f"{values['signal_detuning']:.6g} Hz (a real device is tuned to the double resonance)")
    table = rates.get('threshold_power')
    if (table is not None and values['pump_detuning'] == 0.0 and values['signal_detuning'] == 0.0
            and abs(numbers['threshold_power'] / table - 1.0) > 1e-9):
        notes.append(f"the threshold of '{coupling.feature}' ({table:.6g} W) differs from this source's "
                     f"({numbers['threshold_power']:.6g} W): the coupling uses its own signal linewidth "
                     f"({_hz(rates.get('kappa', math.nan)):.6g} Hz against {rad_to_hz(signal.kappa):.6g} Hz here) or "
                     'idler linewidth; the source uses its own')
    return notes


def _parametric_numbers(run, record) -> dict:
    """The seam numbers of one parametric_source record, computed once per run (run.parametric): {'numbers' (the
    quantum_seam dict), 'signal' / 'idler' (OpticalModeData, idler None), 'readout' (the named quantum_readout record or
    None), 'detection' (ReadoutData), 'coupling' (record or None), 'notes'}."""
    if record.feature in run.parametric:
        return run.parametric[record.feature]
    from .quantum_seam import ReadoutData, kerr_squeezing, parametric_squeezing
    values, label = record.values, _source_label(record)
    process = values['process']
    if record.physics not in run.optical:
        raise ValueError(f"{label}: physics '{record.physics}' was not solved as optical physics")
    if process == PARAMETRIC_KERR_PAIR:
        raise ValueError(f'{label}: kerr_pair is not supported (no pump-idler cross-Kerr in the coupling table)')
    readout_record = _source_readout(run, record)
    if readout_record is None:
        detection = ReadoutData('homodyne', 0.0, 1.0)
    else:
        readout_values = readout_record.values
        detection = ReadoutData('homodyne', math.radians(readout_values['quadrature_angle']),
                                float(readout_values['detection_efficiency']), 1,
                                readout_values.get(DRIVE_PORT_PARAM) or '')
    signal = _drive_optical_mode(run, record)
    idler = (_drive_optical_mode(run, record, values['idler_mode'], 'idler_linewidth', 'idler_external_linewidth')
             if process in PARAMETRIC_PAIR_PROCESSES else None)
    coupling = _source_coupling(run, record) if values['pump'] == PUMP_POWER_INPUT else None
    notes = []
    if process == PARAMETRIC_KERR:
        if coupling is None:
            raise ValueError(f'{label}: kerr needs pump = pump_power with a kerr {NONLINEAR_COUPLING_FEATURE}')
        numbers = kerr_squeezing(signal, float(coupling.result['rates']['self_kerr']), float(values[PUMP_POWER_INPUT]),
                                 hz_to_rad(values['pump_detuning']), detection, run.frequencies,
                                 model_check_of(run.session.domain))
    else:
        pump = None if coupling is None else _pump_data(record, coupling)
        numbers = parametric_squeezing(signal, detection, run.frequencies, process,
                                       None if pump is not None else float(values['pump_parameter']), pump, idler,
                                       hz_to_rad(values['signal_detuning']), model_check_of(run.session.domain))
        if coupling is not None:
            notes += _coupling_notes(record, coupling, signal, numbers)
    run.parametric[record.feature] = point = {'numbers': numbers, 'signal': signal, 'idler': idler,
                                              'readout': readout_record, 'detection': detection, 'coupling': coupling,
                                              'notes': notes}
    return point


def _sourced_readout(run, record, source) -> dict:
    """Fill the 'xy' result of a quantum_readout named by a parametric_source from the source's numbers (as a driven
    readout: output_noise at the angle or the minimum, with optimal output_noise_max and optimal_angle) -> its summary
    'readouts' entry."""
    point = _parametric_numbers(run, source)
    numbers, values = point['numbers'], record.values
    optimal = values['quadrature'] == 'optimal'
    if optimal:
        series = {'output_noise': numbers['squeezed_noise'], 'output_noise_db': numbers['squeezed_db'],
                  'output_noise_max': numbers['antisqueezed_noise'],
                  'optimal_angle': np.degrees(numbers['optimal_angle'])}
    else:
        series = {'output_noise': numbers['output_noise'], 'output_noise_db': numbers['output_noise_db']}
    port = point['detection'].port or point['signal'].port
    kerr = source.values['process'] == PARAMETRIC_KERR
    record.result = {
        'kind': 'xy', 'x': run.frequencies.copy(), 'x_label': 'Analysis frequency', 'x_unit': 'Hz',
        'y_label': 'Noise', 'series': series,
        'series_units': {name: unit for name, unit in OUTPUT_NOISE_SERIES if name in series},
        'log_x': bool(run.frequencies[0] > 0.0 and run.values.get('log_spacing', True)),
        'quadrature': values['quadrature'], 'quadrature_angle': float(values['quadrature_angle']),
        'detection_efficiency': float(values['detection_efficiency']), 'port': port, 'source': source.feature,
        'detuning': float(source.values['pump_detuning'] if kerr else source.values['signal_detuning']),
        'photon_number': float(numbers['photon_number']) if kerr else 0.0,
        'carrier_phase': math.degrees(numbers['carrier_phase']), 'mechanical_mode': None,
        'uncertainty_margin': float(numbers['uncertainty_margin']),
        'commutator_residual': float(numbers['commutator_residual']),
        'output_commutator_error': float(numbers['output_commutator_error']),
        'notes': [f"detects the parametric source '{source.feature}' ("
                  + ('angles from the output carrier amplitude quadrature' if kerr else
                     'no carrier: angles in the gain frame, 0 = amplified, 90 deg = squeezed') + ')']}
    best = int(np.argmin(series['output_noise']))
    entry = {'feature': record.feature, 'port': port, 'min_output_noise_db': float(series['output_noise_db'][best]),
             'frequency_of_min': float(run.frequencies[best])}
    run.emit(LogEvent('info', f"{record.physics}: quantum readout '{record.feature}' of source '{source.feature}' "
                              f"(port '{port}', {values['quadrature']} quadrature, eta = "
                              f"{values['detection_efficiency']:.4g}): least noise "
                              f"{entry['min_output_noise_db']:.4g} dB re shot noise at {entry['frequency_of_min']:.4g} "
                              'Hz'))
    return entry


def _solve_parametric_source(run, records):
    """Quantum stage of PARAMETRIC_SOURCE_FEATURE: per record _parametric_numbers (signal / idler from the loss budget
    and the overrides, pump from pump_parameter or pump_power and the coupling's rates, detection from the named
    readout or ideal); fills the 'xy' result and the summary 'parametric'."""
    entries = []
    for record in records:
        run.checkpoint()
        point = _parametric_numbers(run, record)
        numbers, signal, idler, values = point['numbers'], point['signal'], point['idler'], record.values
        process, readout, coupling = values['process'], point['readout'], point['coupling']
        series = {name: numbers[name] for name in ('squeezed_noise', 'squeezed_db', 'antisqueezed_noise',
                                                   'antisqueezed_db')}
        series['optimal_angle'] = np.degrees(numbers['optimal_angle'])
        if readout is not None and readout.values['quadrature'] == 'fixed':
            series.update(output_noise=numbers['output_noise'], output_noise_db=numbers['output_noise_db'])
        pair, kerr, power = (process in PARAMETRIC_PAIR_PROCESSES, process == PARAMETRIC_KERR,
                             values['pump'] == PUMP_POWER_INPUT)
        if pair:
            series.update({name: numbers[name] for name, _unit in PARAMETRIC_PAIR_SERIES})
        best = int(np.argmin(numbers['squeezed_noise']))
        notes = list(point['notes'])
        record.result = {
            'kind': 'xy', 'x': run.frequencies.copy(), 'x_label': 'Analysis frequency', 'x_unit': 'Hz',
            'y_label': 'Noise', 'series': series,
            'series_units': {name: unit for name, unit in PARAMETRIC_SERIES + PARAMETRIC_PAIR_SERIES if name in series},
            'log_x': bool(run.frequencies[0] > 0.0 and run.values.get('log_spacing', True)),
            'process': process, 'pump': values['pump'], 'pump_parameter': float(numbers['pump_parameter']),
            'threshold_pump_parameter': numbers['threshold_pump_parameter'],
            'threshold_power': numbers['threshold_power'],
            'pump_power': float(values[PUMP_POWER_INPUT]) if power else None,
            'pump_detuning': float(values['pump_detuning']) if power else None,
            'escape_efficiency': float(numbers['escape_efficiency']),
            'detection_efficiency': float(point['detection'].efficiency),
            'total_efficiency': float(numbers['total_efficiency']),
            'best_squeezing_db': float(numbers['squeezed_db'][best]), 'frequency_of_best': float(run.frequencies[best]),
            'frequency': rad_to_hz(signal.omega), 'linewidth': rad_to_hz(signal.kappa),
            'external_linewidth': rad_to_hz(signal.kappa_external),
            'signal_detuning': None if kerr else float(values['signal_detuning']),
            'port': point['detection'].port or signal.port, 'readout': '' if readout is None else readout.feature,
            'coupling': '' if coupling is None else coupling.feature,
            'angle_reference': ('output carrier amplitude quadrature' if kerr else
                                'gain frame: 0 = amplified quadrature, 90 deg = squeezed at zero signal detuning'),
            'sources': [list(item) for item in signal.sources],
            'uncertainty_margin': float(numbers['uncertainty_margin']),
            'commutator_residual': float(numbers['commutator_residual']),
            'output_commutator_error': float(numbers['output_commutator_error']), 'notes': notes}
        if pair:
            record.result['idler'] = {'mode': idler.mode, 'frequency': rad_to_hz(idler.omega),
                                      'linewidth': rad_to_hz(idler.kappa),
                                      'external_linewidth': rad_to_hz(idler.kappa_external),
                                      'sources': [list(item) for item in idler.sources]}
            record.result['log_negativity'] = float(numbers['log_negativity'])
        if kerr:
            record.result.update(photon_number=float(numbers['photon_number']),
                                 detuning_bare=rad_to_hz(numbers['detuning_bare']))
        entries.append({'feature': record.feature, 'physics': record.physics, 'process': process,
                        'pump_parameter': record.result['pump_parameter'],
                        'threshold_power': record.result['threshold_power'],
                        'best_squeezing_db': record.result['best_squeezing_db'],
                        'frequency_of_best': record.result['frequency_of_best']})
        threshold = numbers['threshold_power']
        run.emit(LogEvent('info', f"{record.physics}: parametric source '{record.feature}' ({process}, resonance "
                                  f"{signal.mode}): pump parameter {numbers['pump_parameter']:.4g}"
                                  + ('' if threshold is None else f', threshold {threshold:.4g} W')
                                  + f", escape efficiency {numbers['escape_efficiency']:.4g}; best squeezing "
                                  f"{record.result['best_squeezing_db']:.4g} dB at "
                                  f"{record.result['frequency_of_best']:.4g} Hz"))
        for note in notes:
            run.emit(LogEvent('warning', f"{record.physics}: parametric source '{record.feature}': {note}"))
    run.summary['parametric'] = entries


# --- extension points ------------------------------------------------------------------------------------------------
# Quantum stages in run order: (feature kind, handler(run: QuantumRun, records: its QuantumFeatureRecords)) -> None. A
# handler fills record.result of every record it gets (the run raises RuntimeError otherwise), may add notes and
# entries to run.summary, raises ValueError for a run-time impossibility (unstable detuning, missing Q: integration
# design B4.2) and calls run.checkpoint() between records. Order: the bath first (the bath numbers every later stage
# reads), then the drive (run.drive: the operating point; it appends the quantum columns to the bath tables), the
# sidebands (light that waves turn around), the readout (run.readouts), the feedback (reads both), the transducer (reads
# the drive), then the parametric sources (run.parametric: computed once, by the readout stage first when a readout
# detects a source). The handlers call model.quantum_seam (imported inside them: classical runs never load
# open_sol.quantum).
_QUANTUM_STAGES = ((MECHANICAL_BATH_FEATURE, _solve_mechanical_bath), (CAVITY_DRIVE_FEATURE, _solve_cavity_drive),
                   (SIDEBAND_SPECTRUM_FEATURE, solve_sideband_spectrum),
                   (QUANTUM_READOUT_FEATURE, _solve_quantum_readout),
                   (FEEDBACK_COOLING_FEATURE, _solve_feedback_cooling),
                   (TRANSDUCER_FEATURE, _solve_transducer),
                   (PARAMETRIC_SOURCE_FEATURE, _solve_parametric_source))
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
    mechanical = joint_order(runner.couplings, mechanical)
    joined = joint_sources(runner.couplings)              # solids whose modes are part of the joint ones of their film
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
        'Quantum noise study: '
        + (f"{values['n_frequencies']} analysis frequencies around a vibration mode" if around_resonance(values) else
           f'{len(frequencies)} analysis frequencies, {frequencies[0]:.4g}-{frequencies[-1]:.4g} Hz')
        + f"; optical physics {', '.join(optical)}; mechanical physics {', '.join(mechanical) or 'none'}; quantum "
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
    counted = [name for name in mechanical if name not in joined]
    run = QuantumRun(session, values, frequencies, optical, modes, counted, records,
                     stage.stages.stage_emit(QUANTUM_STAGE) if staged else emit, control, service,
                     {'features': [{'feature': record.feature, 'kind': record.kind, 'physics': record.physics}
                                   for record in records],
                      'optical': [{'physics': name, 'mode': modes[name]} for name in optical],
                      'mechanical': [{'physics': name} for name in counted]})
    if status == 'completed' and staged:
        status = _solve_quantum_stages(run, staged)
    if status == 'completed' and around_resonance(values) and run.window is None:   # no stage that reads the range
        _lay_window(run)
    if not mechanical:   # no mechanical snapshots: one of the optical state (the quantum stages change no field)
        stage.recorder.record(final=True, label='quantum noise' if status == 'completed' else None)
    stage.live.update(final=True)
    return {'status': status, 'ticks': n_found, 'tick_unit': 'resonance', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_resonances': n_found,
            'noise_frequencies': run.frequencies.tolist() if status == 'completed' else [], 'quantum': run.summary,
            **({'resonance_window': run.window.record} if run.window is not None else {})}


def _lay_window(run) -> None:
    """run.window around the vibration mode the settings name (linewidth from its mechanical_bath, else from the
    resonance) and run.frequencies over it."""
    name = run.values['window_physics'] or (run.mechanical[0] if len(run.mechanical) == 1 else None)
    if name not in run.mechanical:
        raise ValueError(f"window_physics '{run.values['window_physics'] or ''}': the frequency window needs one of "
                         f"the physics whose vibration modes are solved ({', '.join(run.mechanical) or 'none here'})")
    solver = run.solver(name)
    solve = solver.eigen_solve
    bathed = {mode['mode']: mode['quality_factor'] for mode in run.mechanical_modes if mode['physics'] == name}

    def quality(number):
        if number in bathed:
            return bathed[number], 'mechanical bath'
        return (solver.resonance_quality(number) if isinstance(solver, MechanicalBathSolver)
                else solve.resonances[number - 1].q_factor), RESONANCE_SOURCE
    shapes = ([solver.mode_shape(resonance) for resonance in solve.resonances] if isinstance(solver, ModeShapeSolver)
              else None)
    run.window = open_window(run.session, run.values, name, solve, shapes, run.emit, quality)
    run.frequencies = np.asarray(study_frequencies(run.window.values(run.values), ascending=True), dtype=np.float64)


def _judge_window(run) -> None:
    """Compare the line of the followed mode under the driven light at the main detuning with the window."""
    followed, drive = (run.window.record['physics'], run.window.record['mode']), run.drive
    if 'cooling' in drive:
        lines = [(rad_to_hz(mode.omega + drive['cooling']['optical_spring'][0, column]),
                  rad_to_hz(mode.gamma + drive['cooling']['optical_damping'][0, column]))
                 for column, mode in enumerate(drive['mechanical']) if (mode.physics, mode.mode) == followed]
    else:   # light turned around: the wave that runs with it
        lines = [line for entry in drive['record'].result['mechanical_modes'] for line in entry['lines']
                 if (entry['physics'], entry['mode']) == followed and entry['wave'] == WAVE_SENSES[0]]
    judge_lines(run.window, lines, run.emit)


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
        with run_times.work(name, 'mode couplings'):
            solver.evaluate_mode_couplings(physics)
        emit(LogEvent('info', f'{name}: nonlinear mode couplings evaluated'))


def _solve_quantum_stages(run, staged) -> str:
    """Every (kind, handler, records) of staged in order with progress per kind and cancel checks -> status;
    RuntimeError when a handler leaves a record without result."""
    runner = run.session.runner
    total = sum(len(records) for _kind, _handler, records in staged)
    wall_start, done = run_clock(), 0
    try:
        for kind, handler, records in staged:
            run.checkpoint()
            run.emit(_count_progress(runner, done / total, done, wall_start,
                                     f"quantum: {kind} ({', '.join(record.feature for record in records)})",
                                     'feature'))
            if run.window is None and around_resonance(run.values) and kind != MECHANICAL_BATH_FEATURE:
                _lay_window(run)
            with run_times.work(records[0].physics, f'quantum: {kind}'):
                handler(run, records)
            if run.window is not None and kind == CAVITY_DRIVE_FEATURE:
                _judge_window(run)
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
                                                 'solid_mechanics physics or a superfluid film (it names the optical '
                                                 f'physics) or a quantum feature on an optical physics ({features})'))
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
    sources = [(physics, feature) for physics, feature in enabled if feature.type == PARAMETRIC_SOURCE_FEATURE]
    if not drives and not sources:
        issues.append(Issue('info', ('study',), f'no enabled {CAVITY_DRIVE_FEATURE}: the {STUDY_NAME} study solves the '
                                                'optical and mechanical modes and the g0 tables (as optomechanics) '
                                                'and no driven quantum noise figure'))
    sourced = _sourced_readouts(vctx, sources)
    joined = _joined(vctx)
    issues += window_issues(vctx, values, {
        physics.name: physics for physics, feature in enabled if feature.type == _COUPLING_FEATURE
        and physics.name not in joined and vctx.spec.study.solves(physics.name)}, {
            name: 'its vibrations are part of the joint modes of the film it is coupled to' for name in joined},
        most_resonances(values, values['n_mechanical_modes']))
    issues += vibration_search_issues(vctx, values, STUDY_NAME)
    return (issues + _drive_relation_issues(vctx, enabled, drives[0] if drives else None, sourced)
            + _parametric_relation_issues(vctx, enabled, sources, drives, sourced))


def _feature_values(vctx, physics, feature):
    """Resolved values of an enabled feature (None when its type is unknown or a value does not resolve: reported
    at the feature)."""
    try:
        feature_type = vctx.registry.physics_type(physics.type).feature_type(feature.type)
    except KeyError:
        return None
    return vctx.values(feature_type.params, feature.params if isinstance(feature.params, dict) else {})


def _joined(vctx) -> set:
    """joint_sources of the spec: solids whose modes are part of a film's; they need no bath, nor may anything count them."""
    names = set()
    for coupling in vctx.spec.couplings:
        try:
            if coupling.enabled and vctx.registry.coupling_type(coupling.type).joint_modes:
                names.add(coupling.source)
        except KeyError:                                     # an unknown type: reported at the coupling
            continue
    return names


def _drive_relation_issues(vctx, enabled, drive, sourced=None) -> list:
    """Errors for a quantum_readout / feedback_cooling / microwave_optical_transducer without a cavity_drive, a
    transducer on a solid not coupled to it or under squeezed light, a readout on another physics, a
    feedback naming no (or an ambiguous) readout or a solid not coupled to the drive; for a solid coupled to the
    driven physics through another optical_mode or without a mechanical_bath; for detuning_unit 'mechanical' or a
    readout mechanical_physics without a coupled solid. A readout in sourced (_sourced_readouts: it detects a
    parametric_source) has no drive rule and is no feedback readout: an empty feedback readout is the only readout of
    the drive, as _solve_feedback_cooling resolves it from run.readouts."""
    sourced = sourced or {}
    readouts = [(physics, feature) for physics, feature in enabled if feature.type == QUANTUM_READOUT_FEATURE]
    all_names = [feature.name for physics, feature in readouts]
    readouts = [(physics, feature) for physics, feature in readouts if (physics.name, feature.name) not in sourced]
    # the drive's readouts: what _solve_feedback_cooling resolves from (run.readouts never holds a source's readout)
    readout_names = [feature.name for physics, feature in readouts]
    feedbacks = [(physics, feature) for physics, feature in enabled if feature.type == FEEDBACK_COOLING_FEATURE]
    transducers = [(physics, feature) for physics, feature in enabled if feature.type == TRANSDUCER_FEATURE]
    issues = []
    if drive is None:
        spectra = [(physics, feature) for physics, feature in enabled if feature.type == SIDEBAND_SPECTRUM_FEATURE]
        for physics, feature in readouts + feedbacks + transducers + spectra:
            issues.append(Issue('error', feature_path(physics, feature), f'{feature.type} needs an enabled '
                                                                          f'{CAVITY_DRIVE_FEATURE} (the driven '
                                                                          'resonance it reads)'))
        return issues
    drive_physics, drive_feature = drive
    drive_values = _feature_values(vctx, drive_physics, drive_feature) or {}
    drive_mode = drive_values.get(OPTICAL_MODE_PARAM)
    coupled, joined = [], _joined(vctx)
    scattering, dispersive = [], []                       # (physics, feature) of the couplings to the driven resonance
    for physics, feature in enabled:
        if feature.type != _COUPLING_FEATURE:
            continue
        values = _feature_values(vctx, physics, feature) or {}
        if values.get('optical_physics') != drive_physics.name:
            continue
        if drive_mode in (None, values.get(OPTICAL_MODE_PARAM)):
            turned = values.get('scattering') == COUNTER_PROPAGATING
            (scattering if turned else dispersive).append((physics, feature))
            if turned and values.get('film_wave') == 'standing':
                issues.append(Issue('error', feature_path(physics, feature), standing_text(physics.name, feature.name)))
        if physics.name not in joined:
            coupled.append(physics.name)
        if drive_mode is not None and values.get(OPTICAL_MODE_PARAM) not in (None, drive_mode):
            issues.append(Issue('error', feature_path(physics, feature),
                                f"optical_mode {values[OPTICAL_MODE_PARAM]} differs from the {CAVITY_DRIVE_FEATURE} "
                                f"'{drive_feature.name}' (resonance {drive_mode}): the drive needs the g0 of the "
                                'driven resonance'))
    # an absorption_rate of 0 states that nothing heats: nothing is left out then
    acting = [(physics, feature) for physics, feature in enabled if feature.type != LIGHT_HEATING_FEATURE
              or (_feature_values(vctx, physics, feature) or {}).get('absorption_rate') != 0.0]
    issues += scattering_relation_issues(acting, scattering, dispersive, drive, drive_values)
    issues += _heat_issues(vctx.spec, acting, {physics.name for physics, _feature in dispersive}, drive, drive_values)
    if scattering:                                        # the detectors of one resonance are refused there
        readouts, feedbacks, transducers = [], [], []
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
    for physics, feature in transducers:
        path = feature_path(physics, feature)
        if physics.name not in coupled:
            issues.append(Issue('error', path, f"'{physics.name}' is not coupled to the driven resonance of "
                                               f"'{drive_physics.name}' (no {_COUPLING_FEATURE} naming it)"))
        if drive_values.get('input_state') == 'squeezed':
            issues.append(Issue('error', path, f"the {CAVITY_DRIVE_FEATURE} '{drive_feature.name}' sends squeezed "
                                               'light: the added noise of a transducer is defined for '
                                               'phase-insensitive light (input_state coherent or thermal)'))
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
        if not all_names:
            issues.append(Issue('error', path, f'feedback_cooling needs an enabled {QUANTUM_READOUT_FEATURE} (its '
                                               'measurement)'))
        elif name and name not in all_names:
            issues.append(Issue('error', path, f"readout '{name}' is no enabled {QUANTUM_READOUT_FEATURE} (enabled: "
                                               f"{', '.join(all_names)})"))
        elif name and name not in readout_names:
            pass   # a parametric_source's readout: _parametric_relation_issues
        elif not readout_names:
            issues.append(Issue('error', path, f'feedback_cooling needs a {QUANTUM_READOUT_FEATURE} of the '
                                               f"{CAVITY_DRIVE_FEATURE} (every enabled one, {', '.join(all_names)}, "
                                               f'detects a {PARAMETRIC_SOURCE_FEATURE})'))
        elif not name and len(readout_names) > 1:
            issues.append(Issue('error', path, f"readout is empty and the {CAVITY_DRIVE_FEATURE} has "
                                               f"{len(readout_names)} quantum_readout features "
                                               f"({', '.join(readout_names)}): name one"))
        if physics.name not in coupled:
            issues.append(Issue('error', path, f"'{physics.name}' is not coupled to the driven resonance of "
                                               f"'{drive_physics.name}' (no {_COUPLING_FEATURE} naming it)"))
    return issues


def _heat_issues(spec, enabled, coupled, drive, drive_values) -> list:
    """Refusals of what leaves out or does not know the heat of the absorbed light, where a physics in `coupled` (names,
    coupled to the driven resonance) has a LIGHT_HEATING_FEATURE."""
    heated = next((f'{physics.name}.{feature.name}' for physics, feature in enabled
                   if feature.type == LIGHT_HEATING_FEATURE and physics.name in coupled), None)
    if heated is None:
        return []
    path = feature_path(*drive)
    issues = [refusal_issue(spec, path, *texts) for wrong, texts in (
        (drive_values.get('detuning_reference') == 'bare', BARE_WITH_HEAT),
        (drive_values.get('input_state') == 'squeezed', SQUEEZED_WITH_HEAT)) if wrong]
    for physics, feature in enabled:
        if feature.type in (QUANTUM_READOUT_FEATURE, FEEDBACK_COOLING_FEATURE, TRANSDUCER_FEATURE):
            issues.append(refusal_issue(spec, feature_path(physics, feature),
                                        f"{feature.type} leaves out the heat of the absorbed light, which '{heated}' "
                                        f"lets push the vibrations. Disable one of the two; '{drive[1].name}' has the "
                                        'cooling with the heat', HEAT_LEFT_OUT))
    return issues


def _sourced_readouts(vctx, sources) -> dict:
    """{(physics name, readout name): [names of the parametric_sources naming it]} of the enabled sources."""
    sourced = {}
    for physics, feature in sources:
        name = (_feature_values(vctx, physics, feature) or {}).get(READOUT_PARAM)
        if name:
            sourced.setdefault((physics.name, name), []).append(feature.name)
    return sourced


def _source_coupling_spec(vctx, physics, values):
    """Resolved values of the enabled nonlinear_mode_coupling a pump_power source of `physics` reads (named, or the
    only one of its process), None when it does not resolve (the feature validation reports that)."""
    wanted, name = PARAMETRIC_COUPLING_PROCESS.get(values.get('process')), values.get(COUPLING_PARAM) or ''
    found = []
    for feature in physics.features:
        if feature.enabled and feature.type == NONLINEAR_COUPLING_FEATURE and (not name or feature.name == name):
            coupling = _feature_values(vctx, physics, feature)
            if coupling is not None and coupling.get('process') == wanted:
                found.append(coupling)
    return found[0] if len(found) == 1 else None


def _parametric_relation_issues(vctx, enabled, sources, drives, sourced) -> list:
    """Errors for a parametric_source whose resonance a cavity_drive also drives (a kerr source is its own drive; a
    seeded chi2 oscillator is not modelled), a cavity_drive on the pump resonance of the coupling a chi2 pump_power
    source reads (the source's pump_power is that pump: never entered twice), a readout named by two sources, and a
    feedback_cooling measuring with a source's readout (no driven resonance, no motion in it)."""
    issues = []
    driven = []
    for physics, feature in drives:
        values = _feature_values(vctx, physics, feature) or {}
        driven.append((physics.name, values.get(OPTICAL_MODE_PARAM), feature.name))
    for physics, feature in sources:
        path = feature_path(physics, feature)
        values = _feature_values(vctx, physics, feature)
        if values is None:
            continue
        kerr = values['process'] == PARAMETRIC_KERR
        for name, mode, drive in driven:
            if name == physics.name and mode == values[OPTICAL_MODE_PARAM]:
                issues.append(Issue('error', path, f"the {CAVITY_DRIVE_FEATURE} '{drive}' drives the same resonance "
                                                   f'{mode}: '
                                                   + ('a kerr source is its own drive (pump_power, pump_detuning): '
                                                      'disable the cavity_drive' if kerr else
                                                      'a seeded parametric oscillator is not modelled')))
        if values['pump'] == PUMP_POWER_INPUT and not kerr:
            coupling = _source_coupling_spec(vctx, physics, values) or {}
            pump = (coupling.get(PARTNER_PHYSICS_PARAM), coupling.get(PARTNER_MODE_PARAM))
            for name, mode, drive in driven:
                if (name, mode) == pump:
                    issues.append(Issue('error', path, f"the {CAVITY_DRIVE_FEATURE} '{drive}' drives the pump "
                                                       f"resonance {mode} of '{name}': this source's pump_power is "
                                                       'that pump (enter it once, here)'))
        names = sourced.get((physics.name, values.get(READOUT_PARAM)), [])
        if len(names) > 1:
            issues.append(Issue('error', path, f"readout '{values[READOUT_PARAM]}' is also named by "
                                               f"{', '.join(name for name in names if name != feature.name)}: one "
                                               'detector per source'))
    readouts = [(physics, feature) for physics, feature in enabled if feature.type == QUANTUM_READOUT_FEATURE]
    for physics, feature in enabled:
        if feature.type != FEEDBACK_COOLING_FEATURE:
            continue
        # an empty readout is the only readout of the drive, never a source's (_drive_relation_issues)
        name = (_feature_values(vctx, physics, feature) or {}).get(READOUT_PARAM) or ''
        hits = [f'{owner.name}.{readout.name}' for owner, readout in readouts
                if readout.name == name and (owner.name, readout.name) in sourced]
        if hits:
            issues.append(Issue('error', feature_path(physics, feature),
                                f"readout '{name}' detects a {PARAMETRIC_SOURCE_FEATURE} ({', '.join(hits)}), not "
                                'the driven resonance: feedback_cooling needs a readout of the '
                                f'{CAVITY_DRIVE_FEATURE}'))
    return issues


_PARAMS = (
    range_param('analysis frequencies'),
    Param('frequency_start', 'float', 1e5, label='Start analysis frequency', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=FIXED_ONLY,
          help='Lowest analysis (sideband) frequency Omega / (2 pi) of the noise spectra, used when frequencies is '
               'empty. Typical: a decade below the lowest mechanical frequency.',
          tip='Lowest frequency of the noise spectra, in hertz. Noise is measured at frequencies offset from the '
              'laser (sidebands), not at the light frequency itself.'),
    Param('frequency_stop', 'float', 1e9, label='Stop analysis frequency', unit='Hz', min=0.0, min_exclusive=True,
          visible_if=FIXED_ONLY,
          help='Must exceed frequency_start. Typical: a decade above the highest mechanical frequency or the optical '
               'linewidth kappa / (2 pi), whichever is larger.',
          tip="Highest frequency of the noise spectra, in hertz. Must be larger than 'Start analysis frequency'."),
    *window_params(),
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
    *VIBRATION_SEARCH_PARAMS,
)
_DESCRIPTION = (
    'Quantum noise of coupled optical and mechanical modes (linearised, Gaussian states): the optical and mechanical '
    'eigenmodes of the optomechanics study, then the quantum features turn them into figures of merit over the '
    'analysis frequencies. Roles: every solid_mechanics (or solid_mechanics_3d) physics with an '
    'optomechanical_coupling feature is mechanical (a superfluid_film_axisymmetric with one too); the physics '
    'those features name, and every physics carrying an '
    f"optical quantum feature ({', '.join(OPTICAL_QUANTUM_FEATURES)}) or named by one as partner_physics, are optical (em_modes: cross-section "
    'modes; em_fdfd_ez / _hz / _bor: n_optical_resonances resonances near the wavelength setting); every other physics '
    'runs as a stationary background physics first, its couplings into the solved physics applied once; couplings or '
    'material properties reading a solved physics are a validation error. Order: background, optical solves (shown '
    "mode: the first coupling's optical_mode, else the optical_mode of the physics' quantum feature, else 1), "
    'nonlinear mode couplings, the vibration modes and g0 table of every coupling with one snapshot per mechanical '
    'mode (labels as optomechanics: "mechanical mode k: f = <Hz> Hz, g0 / 2 pi = <Hz> Hz"; without a mechanical '
    'physics one final snapshot "quantum noise"), then the quantum stages of the features present (bath, drive, '
    'readout, feedback, transducer, squeezing; each fills its feature result table / xy). Units: rates and linewidths '
    'in result '
    'columns are X / (2 pi) in Hz (kappa / (2 pi) full width at half maximum of the energy decay), occupations in '
    'quanta, noise in shot-noise units (SNU) or dB. Without quantum features the run equals an optomechanics run '
    '(same g0 tables). One cavity_drive per model. ticks = the mechanical snapshots; summary n_resonances, '
    'noise_frequencies [Hz] and quantum {features, optical [{physics, mode}], mechanical [{physics}; a '
    'mechanical_bath replaces its solid\'s entry by one per bathed mode {physics, mode, frequency [Hz], '
    'quality_factor, bath_temperature [K], thermal_occupation, g0 [Hz] (NaN without a coupling row)}], drive '
    '{feature, physics, optical_mode, frequency, linewidth, external_linewidth [Hz], power [W], main_detuning [Hz], '
    'photon_number, modes [{physics, mode, cooperativity, optical_damping [Hz], occupation}]}, readouts [{feature, '
    'port, min_output_noise_db, frequency_of_min [Hz]}], feedback [{feature, physics, mode, optimal_damping [Hz], '
    'minimum_occupation, conditional_occupation}], transducers [{feature, physics, mode, peak_efficiency, '
    'peak_frequency, bandwidth [Hz], added_noise_up, added_noise_down [photons]}], parametric '
    '[{feature, physics, process, pump_parameter, '
    'threshold_power [W] (None without a pump power), best_squeezing_db, frequency_of_best [Hz]}]}. With scattering '
    'counter_propagating (film waves that turn the light around) the drive describes the light both ways around the '
    'axis with the wave that runs with the laser and the one against it (cavity_drive); its summary has '
    'threshold_power and modes [{physics, mode, wave (with / against), optical_damping, occupation}], '
    'sideband_spectrum gives the light that leaves (summary sidebands), readout, feedback and transducer are errors. '
    'Quantum stages: '
    'cavity_drive (one; every solid coupled to the driven resonance needs a mechanical_bath; an unstable detuning '
    'fails the run naming it), quantum_readout (on the driven physics, at the main detuning) and feedback_cooling (on '
    'a coupled solid, from a named readout) need the drive, microwave_optical_transducer (on a coupled piezoelectric '
    'solid with an electromechanical_coupling) too; parametric_source (any number, optical only: no drive '
    'needed) squeezes its own resonance, a quantum_readout it names detects it instead of a drive (no feedback from '
    'it), a cavity_drive on its resonance or on the pump resonance of its coupling is an error, at or above threshold '
    'fails the run; results are cleared at the start of each run. frequency_range resonance lays the analysis '
    'frequencies around one of the vibration modes (numbers and frequencies without the light; linewidth from its '
    'mechanical_bath, else from the resonance), then compares the line that the light has shifted and widened '
    '(optical spring, optical damping, at the main detuning) with the window and warns when it is not inside.')


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): those of optomechanics (the solid's eigenpairs, the optical
    eigenpairs, the background iteration limit) and the analysis frequencies (solve flow text only: the quantum
    numerics are below the time-recipe resolution; never 'harmonic_points', which harmonic-solve recipes read)."""
    listed = values['frequencies']
    return {**mode_counts(values),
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
