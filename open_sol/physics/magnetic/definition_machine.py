"""Model-layer vocabulary of the rotating-machine post-processing shared by magnetic_fields_transient (with a
moving_band, time-dependent and periodic steady state) and magnetic_fields_transient_3d (with a sliding_interface):
the 'machine_outputs' feature (phases of coils, dq transform, torque statistics, power balance, k_e / k_t: a table
result and <feature>_<name> scalars) and the 'machine_series' feature (one of its series as a 'timeseries' result);
params, apply, results, validation, scalar names, memory and run-time items. The numerics: machine_outputs.py.
Imports no cupy."""
import math
from dataclasses import dataclass

from ...core import time_estimate as te
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.definition_helpers import numpy_calls, plain_number
from ...model.expressions import is_identifier
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, FeatureType, Issue, Param, feature_path
from ...model.time_stages import step_duration
from .machine_outputs import (ALIGNMENTS, CONNECTIONS, DQ_MIN_PHASES, MachineOutputs, allowed_pole_pairs,
                              no_fundamental_text, output_names, parse_phases, record_columns, series_names)
from .periodic import PERIODIC_FEATURE

MACHINE_FEATURE = 'machine_outputs'
MACHINE_SERIES_FEATURE = 'machine_series'
_RECORDS_ITEM = 'machine outputs: per-step records (growing buffer)'
_UNKNOWN_STEPS = 100000       # steps booked when the study duration or time_step is no plain number
_RECORD_NUMPY_CALLS = 12      # MachineOutputs.record: the row writes, the dot product, the energy reads
_RECORD_CALLS_PER_COIL = 6    # per coil: the Python reads of current / voltage / linkage and the copper term
_ANALYSIS_NUMPY_CALLS = 250   # MachineOutputs.evaluate: interpolations per column, the Fourier sums, dq, statistics

_TEXT_PHASES = (
    "Phases of the winding: 'A: coil_a1 coil_a2; B: coil_b; C: -coil_c' (phases separated by ';', name ':' then the "
    "coil features of this physics in series, a leading '-' reverses a coil (its return side); each coil in one "
    'phase). List the phases in sequence (A, B, C: phase k has its axis at 360 k / m electrical degrees and lags A by '
    'that for positive rotation). Phase flux linkage / voltage = (copies / parallel_paths) x the signed sum of the '
    'DRAWN coil values, copies = the window factor (2 per mirror plane, x the sector copies): every image or copy of a '
    'drawn coil is taken in series in the same phase; phase current = parallel_paths x the signed current of its '
    'first coil (a warning when its coils carry different currents).')


def _params() -> tuple:
    return (
        Param('phases', 'str', 'A: coil_a; B: coil_b; C: coil_c', label='Phases', help=_TEXT_PHASES,
              tip='Which coils form each phase, e.g. "A: coil_a; B: coil_b; C: -coil_c" (a minus sign reverses a '
                  'coil). List the phases in their order around the machine.'),
        Param('pole_pairs', 'int', 1, label='Pole pairs', unit='1', min=1,
              help='Pole pairs p of the machine: electrical angle theta_e = p theta_m + offset, electrical frequency '
                   'p f_m. In a sector model p must be an order the sector keeps (periodic: a multiple of the copies, '
                   'antiperiodic: an odd multiple of copies / 2), else a warning and NaN dq values, phase '
                   'fundamentals, k_e and k_t.',
              tip='Number of magnetic north-south pole pairs of the rotor.'),
        Param('alignment', 'choice', 'flux', label='d-axis alignment', choices=ALIGNMENTS,
              choice_labels=(('flux', 'Automatic (along the flux of the run)'), ('offset', 'Given offset')),
              help="'flux': the offset puts the d-axis on the window-mean flux-linkage space vector (psi_q mean 0, "
                   'psi_d > 0): the magnet (rotor) d-axis in an open-circuit run (zero phase currents), a flux-'
                   'oriented frame under load (warning); its value is reported as <feature>_electrical_offset, to be '
                   "copied into a loaded run with alignment 'offset'. 'offset': theta_e = p theta_m + "
                   'electrical_offset, theta_m the rotor angle (initial angle included). Needs >= 3 phases (else '
                   'NaN).',
              tip='How the direct axis is found: from the magnet flux of this run, or from a given angle.'),
        Param('electrical_offset', 'float', 0.0, label='Electrical offset', unit='deg',
              visible_if=(('alignment', ('offset',)),),
              help="theta_e = p theta_m + electrical_offset with alignment 'offset' (the electrical angle of the "
                   'd-axis seen from phase A at rotor angle 0).',
              tip='Electrical angle between the rotor direct axis and the phase A axis at rotor angle zero.'),
        Param('connection', 'choice', 'star', label='Connection', choices=CONNECTIONS,
              choice_labels=(('star', 'Star (wye)'), ('delta', 'Delta')),
              help='Phase connection for the line quantities only (>= 3 phases): star: line voltage v_k - v_k+1, line '
                   'current = phase current; delta: line voltage = phase voltage, line current i_k - i_k-1.',
              tip='How the phases are connected to the supply lines (only changes the line voltage and current).'),
        Param('parallel_paths', 'int', 1, label='Parallel paths', unit='1', min=1,
              help='Parallel paths a per phase: phase current a x coil current, phase voltage and flux linkage / a.',
              tip='Number of parallel branches each phase winding is split into.'),
        Param('period', 'float', 0.0, label='Analysis period', unit='s', min=0.0,
              help='Window of the statistics, the latest one ending at the last step: 0 = one electrical period 2 pi '
                   '/ (p |omega_m|) at the prescribed speed (the phase quantities repeat after it; the torque period '
                   'divides it); required for a dynamic rotor (its last `period` seconds) and at standstill. Samples: '
                   'the recorded steps linearly interpolated onto a uniform grid of as many points as steps in the '
                   'window (identical to the steps when the window is a whole number of fixed steps; adaptive or '
                   "uneven steps are resampled: result 'resampled'). Periodic steady state: the solved period (a "
                   'nonzero value that is no whole multiple of it is ignored with a warning). Run at least two '
                   'periods so the start-up has passed; NaN until the records span one window.',
              tip='Length of the time window the averages, ripple and spectra are taken over; 0 means one '
                  'electrical period.'),
        Param('n_harmonics', 'int', 20, label='Torque harmonics', unit='1', min=1,
              help='Orders of the torque spectrum (of 1 / period, below half the samples) in the table result.',
              tip='How many torque harmonics the result lists.'),
        Param('torque_tolerance', 'float', 0.05, label='Torque check tolerance', unit='1', min=0.0,
              min_exclusive=True,
              help='Relative mismatch |mean dq torque - mean Maxwell torque| / max(|means|, ripple) above which the '
                   'result warns (>= 3 phases; NaN with zero phase currents).',
              tip='How far the torque from the phase fluxes and currents may differ from the computed torque before '
                  'a warning.'))


def _apply(ctx, solver, feature_spec, values, selection):
    machine = MachineOutputs(feature_spec.name, values['phases'], values['pole_pairs'], values['alignment'],
                             values['electrical_offset'], values['connection'], values['parallel_paths'],
                             values['period'], values['n_harmonics'], values['torque_tolerance'])
    return solver.add_step_recorder(machine)


def _result(session, solver, machine, feature_spec, options):
    """machine_outputs.MachineOutputs.result: 'table' rows [quantity, value, unit] and the torque spectrum."""
    return machine.result(solver)


def _feature_values(feature) -> dict:
    return feature.params if isinstance(feature.params, dict) else {}


def _sector(physics_spec, parameters):
    """(copies, sign) of the enabled rotational periodic_condition (plain values), None without one."""
    for feature in physics_spec.features:
        params = _feature_values(feature)
        if not (feature.enabled and feature.type == PERIODIC_FEATURE
                and params.get('transform', 'translation') == 'rotation'):
            continue
        angle = plain_number(params.get('sector_angle', 90.0), parameters)
        if not angle:
            return None
        return int(round(360.0 / angle)), -1.0 if params.get('periodicity', 'periodic') == 'antiperiodic' else 1.0
    return None


def _validator(motion_type):
    def validate(vctx, physics_spec, feature_spec, values):
        """The rotor feature (moving_band / sliding_interface; their linear counterparts are refused) enabled, the
        phases parse and name enabled coils, an identifier feature name, period 0 only at a prescribed nonzero speed; a
        p that is no order of the sector warns (MachineOutputs leaves its dq values NaN)."""
        path = feature_path(physics_spec, feature_spec)
        issues = []
        if not is_identifier(feature_spec.name):
            issues.append(Issue('error', path, f"'{feature_spec.name}' is no identifier: its scalars are "
                                               '<feature>_<quantity>'))
        motions = [feature for feature in physics_spec.features if feature.enabled and feature.type == motion_type]
        linear = [feature for feature in physics_spec.features
                  if feature.enabled and feature.type in ('linear_moving_band', 'linear_sliding_interface')]
        if linear:
            issues.append(Issue('error', path, f"'{linear[0].name}' is a {linear[0].type}: the machine outputs "
                                               'are those of a turning rotor (electrical angle from a rotor angle, '
                                               'torque in '
                                               "N m, speed in rpm); read its force and the coils' values"))
        elif not motions:
            issues.append(Issue('error', path, f'needs an enabled {motion_type} in this physics (the turning rotor '
                                               'whose torque and angle it reads)'))
        try:
            phases = parse_phases(values.get('phases', ''))
        except ValueError as error:
            issues.append(Issue('error', path, f'phases: {error}'))
            phases = ()
        coils = {feature.name for feature in physics_spec.features if feature.enabled and feature.type == 'coil'}
        missing = sorted({coil for _, members in phases for coil, _ in members} - coils)
        if missing:
            issues.append(Issue('error', path, f"phases name {', '.join(missing)}: no enabled coil of this physics "
                                               f"(coils: {', '.join(sorted(coils)) or 'none'})"))
        if phases and len(phases) < DQ_MIN_PHASES and values.get('alignment') == 'flux':
            issues.append(Issue('info', path, f'{len(phases)} phase(s): no dq transform (it needs >= {DQ_MIN_PHASES} '
                                              'phases); the electrical offset of alignment flux is NaN'))
        if motions and values.get('period') == 0.0:
            params = _feature_values(motions[0])
            if params.get('motion', 'prescribed') == 'dynamic':
                issues.append(Issue('error', path, f"period 0 (one electrical period) needs a prescribed speed; "
                                                   f"'{motions[0].name}' turns dynamically: set the period (its last "
                                                   'period seconds are analysed)'))
            elif plain_number(params.get('speed', 0.0), vctx.parameters) == 0.0:
                issues.append(Issue('error', path, f"period 0 (one electrical period) at standstill ('{motions[0].name}' "
                                                   'speed 0): set the period'))
        sector = _sector(physics_spec, vctx.parameters)
        pole_pairs = values.get('pole_pairs')
        if sector is not None and isinstance(pole_pairs, int) and not allowed_pole_pairs(pole_pairs, *sector):
            issues.append(Issue('warning', path, no_fundamental_text(pole_pairs, *sector)))
        return issues
    return validate


def _memory_estimate(values, n_selected_cells, mesh, context):
    """Host: the per-step record buffer (time-dependent study; at most twice the rows it holds), none in the periodic
    steady state (its window is synthesised on demand)."""
    if context.spec.study.type == PERIODIC_STEADY_STATE_STUDY:
        return MemoryEstimate()
    try:
        phases = len(parse_phases(values.get('phases', '')))
    except ValueError:
        return MemoryEstimate()
    duration = step_duration(context.spec, context.registry, context.parameters)
    time_step = plain_number(context.physics_spec.settings.get('time_step'), context.parameters)
    steps = (math.ceil(duration / time_step) if duration and time_step and duration > 0.0 and time_step > 0.0
             else _UNKNOWN_STEPS)
    return MemoryEstimate.from_items(host_items=(
        (_RECORDS_ITEM, 2 * steps * record_columns(phases) * FLOAT64_BYTES),))


def machine_feature(grids, motion_type, periodic_study) -> FeatureType:
    """The machine_outputs FeatureType of a type whose rotor is the `motion_type` feature (moving_band /
    sliding_interface); periodic_study: the type also has the periodic_steady_state study (texts)."""
    periodic = (' Periodic steady state (harmonic balance): the solved period at the moving band\'s samples, phase '
                'quantities from the exact harmonics, losses: copper (litz: Re of the exact strand skin impedance per '
                'harmonic), eddy, surface, homogenized (laminated cores, litz proximity) (the period means).'
                if periodic_study else '')
    description = (
        f'Rotating-machine outputs of the turning rotor ({motion_type}; no selection): coils grouped into phases, the '
        'phase flux linkage, back-EMF e = -dlambda/dt (Faraday: v = R i - e in the motor convention of the terminals), '
        'current and voltage per step; the Park transform at theta_e = p theta_m + offset (space vector (2 / m) sum '
        'x_k exp(j 2 pi k / m), d + j q = it x exp(-j theta_e), amplitude invariant, q leading d; >= 3 phases); over '
        'the analysis window (period): torque mean, peak-to-peak ripple and ripple % (of |mean|), the torque spectrum '
        '(table key torque_harmonics: order of 1 / period, frequency, amplitude, phase in the sine convention of '
        'absolute time), cogging torque (the ripple when every phase current stays below 1e-9 A, else NaN), psi_d / '
        'psi_q / i_d / i_q means and the dq torque (m / 2) p (psi_d i_q - psi_q i_d) against the Maxwell-stress '
        'torque (warning above torque_tolerance), line voltage / current rms (connection), the power balance: '
        'mechanical_power = the field\'s work on the rotor over the window / period (> 0 motoring; 2D the band\'s '
        'frozen-flux work, 3D the tie reaction work), electrical_power = mean sum v i of the phases, '
        'other_electrical_power = the other coils and solid conductors, copper_loss (R_dc i^2; litz: the strand '
        'ladder), eddy / hysteresis / surface / homogenized losses and numerical_loss (the time scheme\'s dissipation) '
        'as the change of the cumulative energies over the window / period, stored_power the change of the stored '
        'energy / period, power_balance_error = P_in - P_mech - the losses - stored_power, core_loss (the sum of '
        "the physics' core_loss features over their latest closed windows, 0 without any (efficiency then without "
        'iron loss) or before their first window closes: a post-process the field does not see), efficiency = '
        '(P_mech - P_core) / P_in motoring (P_mech > 0), -P_in / (-P_mech + P_core) generating (P_mech < 0; P_in = '
        'electrical + other), NaN otherwise; k_e = phase back-EMF fundamental peak / |omega_m| [V s/rad] (exact from the flux-linkage '
        'fundamental; an open-circuit run gives the magnet constant), k_t = mean torque / phase current fundamental '
        'peak [N m/A] (NaN at zero current). Whole-machine values (see phases). Result \'table\': rows [quantity, '
        'value, unit] (also values {quantity: value}, window [t_start, t_end], samples, resampled, mode, warnings); '
        'scalars <feature>_<quantity>, per phase <feature>_<phase>_flux_linkage (fundamental peak), _back_emf '
        '(fundamental peak), _current_rms, _voltage_rms. The series: feature machine_series.' + periodic)
    return FeatureType(
        MACHINE_FEATURE, 'Machine outputs (motor / generator)', 'monitor', None, result_kind='table',
        params=_params(),
        summary='Groups coils into phases and reports what a motor designer reads: phase flux and back-EMF, d- and '
                'q-axis values, torque ripple, power, losses, efficiency and the motor constants.',
        description=description, apply=_apply, result=_result, validate=_validator(motion_type),
        memory_estimate=_memory_estimate, memory_estimate_context=True, grids=tuple(grids))


# ---- machine_series ----
@dataclass(eq=False)
class MachineSeriesRequest:
    """Runtime object of a machine_series feature: the machine_outputs feature's name and the series."""
    machine: str
    quantity: str


def _apply_series(ctx, solver, feature_spec, values, selection):
    return MachineSeriesRequest(str(values['machine']), str(values['quantity']))


def _series_result(session, solver, request, feature_spec, options):
    """'timeseries' t [s] and values of the quantity (MachineOutputs.series), component = the quantity, its unit."""
    machine = next((recorder for recorder in getattr(solver, 'step_recorders', ())
                    if isinstance(recorder, MachineOutputs) and recorder.name == request.machine), None)
    if machine is None:
        raise ValueError(f"machine_series '{feature_spec.name}': no built machine_outputs '{request.machine}' in this "
                         'physics')
    times, values, unit = machine.series(solver, request.quantity)
    return {'kind': 'timeseries', 't': times, 'values': values, 'component': request.quantity, 'unit': unit}


def _validate_series(vctx, physics_spec, feature_spec, values):
    """machine names an enabled machine_outputs of this physics; quantity one of its series."""
    path = feature_path(physics_spec, feature_spec)
    machine = next((feature for feature in physics_spec.features if feature.enabled
                    and feature.type == MACHINE_FEATURE and feature.name == values.get('machine')), None)
    if machine is None:
        return [Issue('error', path, f"machine {values.get('machine')!r} is no enabled machine_outputs feature of "
                                     'this physics')]
    try:
        phases = parse_phases(_feature_values(machine).get('phases', ''))
    except ValueError:
        return []   # reported by the machine_outputs feature
    names = series_names([phase for phase, _ in phases])
    if values.get('quantity') not in names:
        return [Issue('error', path, f"quantity {values.get('quantity')!r} is no series of '{machine.name}'; valid: "
                                     f"{', '.join(names)}")]
    return []


def machine_series_feature(grids, periodic_study) -> FeatureType:
    """The machine_series FeatureType ('timeseries' of one machine_outputs series)."""
    periodic = (' Periodic steady state: one period synthesised at the band samples, t = 0 .. T (both ends).'
                if periodic_study else '')
    return FeatureType(
        MACHINE_SERIES_FEATURE, 'Machine series', 'probe', None, result_kind='timeseries',
        params=(Param('machine', 'str', 'machine', label='Machine outputs feature',
                      help='Name of the machine_outputs feature of this physics whose series is recorded.',
                      tip='Which machine outputs feature to read.'),
                Param('quantity', 'str', 'torque', label='Quantity',
                      help='torque [N m], angle [deg] (rotor, unwrapped), speed [rpm], electrical_angle [deg] (p '
                           'theta_m + offset), electrical_power [W] (sum v i of the phases), mechanical_power [W] '
                           '(torque x speed, instantaneous), psi_d / psi_q [Wb], i_d / i_q [A], torque_dq [N m] (>= 3 '
                           'phases), <phase>_flux_linkage [Wb], <phase>_back_emf [V] (-dlambda/dt: the backward '
                           'difference of the steps; periodic: exact), <phase>_current [A], <phase>_voltage [V].',
                      tip='Which machine quantity to record over time, e.g. torque or A_back_emf.')),
        summary='Records one machine quantity (torque, phase flux, back-EMF, d- and q-axis values) over time.',
        description=('Result \'timeseries\': t [s] and values of one series of a machine_outputs feature at every '
                     'accepted step (sub-steps included), component = the quantity, unit; dq series and the '
                     "electrical angle at the machine's offset (alignment flux: that of its latest window, NaN before "
                     'one). Derived values read it with source \'<physics>.<this feature>\'.' + periodic),
        apply=_apply_series, result=_series_result, validate=_validate_series, grids=tuple(grids))


# ---- scalars and run time ----
def machine_scalar_names(physics_spec) -> list:
    """<feature>_<quantity> of every enabled machine_outputs with an identifier name and parsable phases
    (machine_outputs.output_names)."""
    names = []
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type == MACHINE_FEATURE and is_identifier(feature.name)):
            continue
        try:
            phases = parse_phases(_feature_values(feature).get('phases', ''))
        except ValueError:
            continue
        names += [f'{feature.name}_{suffix}' for suffix, _ in output_names([phase for phase, _ in phases])]
    return names


MACHINE_SCALARS_HELP = (
    'per enabled machine_outputs <feature>_period [s], _electrical_frequency [Hz], _electrical_offset [deg], _speed '
    '[rpm] (window mean), _torque_mean, _torque_ripple (peak-to-peak), _cogging_torque [N m], _torque_ripple_percent, '
    '_mechanical_power, _electrical_power, _other_electrical_power, _copper_loss, _eddy_loss, _hysteresis_loss, '
    '_surface_loss, _homogenized_loss, _core_loss, _numerical_loss, _stored_power, _power_balance_error [W], '
    '_efficiency [1], _k_e [V s/rad], _k_t [N m/A]; with >= 3 phases _psi_d, _psi_q [Wb], _i_d, _i_q [A] (window '
    'means), _torque_dq [N m], _torque_mismatch [1], _line_voltage_rms [V], _line_current_rms [A]; per phase '
    '<feature>_<phase>_flux_linkage [Wb] and _back_emf [V] (fundamental peaks), _current_rms [A], _voltage_rms [V] '
    '(whole machine, over the latest analysis window; NaN until the records span one)')


def machine_time_items(physics_spec) -> list:
    """Per step and enabled machine_outputs: its record (Python reads per coil, a few numpy calls); once: one window
    analysis (a guess: every scalar read after a new step repeats it)."""
    machines = [feature for feature in physics_spec.features if feature.enabled and feature.type == MACHINE_FEATURE]
    if not machines:
        return []
    coils = sum(1 for feature in physics_spec.features if feature.enabled and feature.type == 'coil')
    count = float(len(machines))
    return [te.TimeItem('machine outputs: step records', 'step', count, 'exact',
                        (numpy_calls(_RECORD_NUMPY_CALLS + _RECORD_CALLS_PER_COIL * coils),), per_step=True),
            te.TimeItem('machine outputs: window analysis', 'evaluation', count, 'guess',
                        (numpy_calls(_ANALYSIS_NUMPY_CALLS),))]
