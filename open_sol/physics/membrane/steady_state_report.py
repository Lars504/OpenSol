"""The nonlinear_vibration study of a membrane solver: solve_study(physics, options, progress) runs steady_states.py with
the study's settings -> SteadyStateReport (rows, folds, labels, texts, the 'steady_states' table; the free-dof solutions
for the pictures). Powers and energies are those of the whole film (x 2 per mirror plane)."""
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.model_check import model_check_of
from .steady_states import DRIVE, FREQUENCY, THIRD_HARMONIC_LIMIT, SteadyState, solve_steady_states

_TWO_PI = 2.0 * math.pi
_NO_POWER = 1e-9       # share of the largest port power below which a mode below its cut-off has no column
HIGHER_ORDER_LIMIT = 0.05       # share of the nonlinear force left out above which to warn (film about a rest shape)
CROWDING_WARN, CROWDING_REFUSE = 0.05, 0.5     # error from a resonance near twice the drive frequency
_ROUND_SHARE = 60.0   # progress calls after which 63 % of the bar is filled (their number is not known ahead)


@dataclass(eq=False)
class SteadyStateReport:
    """The states in table order: rows (columns / units), their folds, solutions (free dofs, one column each) and
    angular frequencies; extras of the table; summary texts."""
    columns: list
    units: list
    rows: list
    folds: np.ndarray            # +1 / -1 / 0 per row
    stable: np.ndarray
    solutions: np.ndarray
    omegas: np.ndarray
    extras: dict
    text: str
    level_unit: str
    notes: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    stretching_losses: tuple = ()   # [W] per row (SteadyState.stretching_loss)
    without_power: tuple = ()    # columns of port modes below their cut-off in the whole run

    def summary(self) -> str:
        return self.text

    def labels(self) -> list:
        """One text per row: drive, frequency, largest displacement, stability."""
        column = {name: index for index, name in enumerate(self.columns)}
        texts = []
        for row, fold, stable in zip(self.rows, self.folds, self.stable):
            level = row[column['drive_level']]
            kind = 'switching point' if fold else 'stable' if stable else 'unstable'
            texts.append(f'drive {level:.6g}{" " + self.level_unit if self.level_unit else ""}, f = '
                         f'{row[column["frequency"]]:.8g} Hz, |w| = {row[column["largest_displacement"]]:.4g} m, {kind}')
        return texts

    def pick(self, which) -> list:
        """Rows (1-based) of a snapshots choice; the last state where the choice is empty."""
        numbers = np.arange(1, len(self.rows) + 1)
        chosen = {'all': numbers, 'stable': numbers[self.stable], 'folds': numbers[self.folds != 0],
                  'last': numbers[:0]}[which]
        if not chosen.size:
            plain = numbers[self.folds == 0]
            chosen = plain[-1:] if plain.size else numbers[-1:]
        return [int(number) for number in chosen]

    def table(self, all_modes=False) -> dict:
        """The 'table' result; all_modes: with the port modes that carry no power."""
        kept = [index for index, name in enumerate(self.columns) if all_modes or name not in self.without_power]
        return {'kind': 'table', 'columns': [self.columns[index] for index in kept],
                'units': [self.units[index] for index in kept],
                'rows': [[row[index] for index in kept] for row in self.rows], **self.extras}


def _incident_power(system, omega) -> float:
    """Power [W] of every incident port mode at drive factor 1 (0 without ports)."""
    ports = getattr(system, 'ports', ())
    if not ports:
        return 0.0
    silent = np.zeros(system.pencil.shape[0], dtype=np.complex128)
    return sum(port.outputs(omega, silent)['incident_power'] for port in ports)


def _factor_of_power(physics, system, power):
    """omega -> the factor on every load at which the incident power is `power` [W]."""
    known = {}

    def factor(omega):
        if omega not in known:
            unit = _incident_power(system, omega)
            if not unit > 0.0:
                raise ValueError(f'{physics._label()}: no power comes in at {omega / _TWO_PI:.6g} Hz: the drive is given '
                                 'as incident power (level_kind power), which needs an incident port mode above its '
                                 'cut-off')
            known[omega] = math.sqrt(power / unit)
        return known[omega]
    return factor


def solve_study(physics, options, progress=None) -> SteadyStateReport:
    """All steady states the study asks for (options: its params); progress(fraction, label) may raise to cancel."""
    over_drive, in_watts = options['sweep'] == 'drive', options['level_kind'] == 'power'
    if over_drive:
        middle = float(options['frequency'])
        levels = options['drive_levels']
        high = max(levels) if levels else float(options['drive_max'])
        at_rest = bool(levels) and min(levels) == 0.0
        levels = [level for level in levels or () if level > 0.0]
        if not high > 0.0:
            raise ValueError(f'{physics._label()}: drive_levels holds only 0: there is one state, at rest')
    else:
        levels = options['frequencies']
        low, high = ((min(levels), max(levels)) if levels
                     else (float(options['frequency_start']), float(options['frequency_stop'])))
        middle = 0.5 * (low + high)
    system = physics._ready_system(_TWO_PI * (physics.pml_frequency or middle))
    stretching = physics.stretching(system)   # refuses a Bloch cell
    rest = physics.vibration_rest()
    if stretching is None and rest is None:
        raise ValueError(f'{physics._label()}: no film that stretches: a nonlinear_vibration study needs a material with '
                         'sheet_youngs_modulus > 0 (Young modulus x thickness) and plate_poisson_ratio')
    free = system.global_ids[system.pencil.free]
    images = physics._mirror_images(system)
    film = free if rest is None else system.film_ids[rest.free]      # the dofs of w
    run_options = {
        'n_points': int(options['n_points']), 'follow_beyond': float(options['follow_beyond']),
        'largest_amplitude': float(options['largest_displacement']), 'tolerance': float(options['state_tolerance']),
        'max_steps': int(options['max_steps']), 'search_isolated': bool(options['search_isolated']),
        'third_harmonic': bool(options['third_harmonic']), 'images': None if images is None else images[film]}
    if rest is not None and physics.electrodes:
        run_options['electrode_volts'] = np.array([electrode.ac for electrode in physics.electrodes])
    if over_drive:
        def as_factor(level):   # the level is a power: factor = sqrt(level / power at factor 1)
            return _factor_of_power(physics, system, level)(_TWO_PI * middle) if in_watts else float(level)
        factors = sorted({as_factor(level) for level in levels}) if levels else None
        run_options.update(parameter=DRIVE, omega=_TWO_PI * middle, low=0.0, high=as_factor(high), levels=factors,
                           smallest_drive=factors[0] if factors else as_factor(high))
    else:
        level = float(options['drive_level'])
        run_options.update(parameter=FREQUENCY, low=_TWO_PI * low, high=_TWO_PI * high,
                           levels=sorted({_TWO_PI * value for value in levels}) if levels else None,
                           drive=1.0 if in_watts else level, smallest_drive=1.0 if in_watts else level,
                           drive_scale=_factor_of_power(physics, system, level) if in_watts else None)
    sizes = np.abs(np.asarray(system._spread(free_vector=np.ones(free.size, dtype=np.complex128))))
    sizes[_slopes(physics, sizes.size)] = 0.0   # Hermite slope dofs are no displacements
    sizes = sizes[free]
    calls = [0]

    def checkpoint(text):
        calls[0] += 1
        if progress is not None:
            progress(1.0 - math.exp(-calls[0] / _ROUND_SHARE), text)
    shown = sizes[:film.size]
    result = solve_steady_states(system, stretching, run_options, lambda vector: float(np.max(np.abs(vector) * shown)),
                                 checkpoint, physics._label(), rest)
    physics.n_frequency_solves += result.info['factorizations']
    if over_drive and at_rest:
        silent = np.zeros((free.size, 1), dtype=np.complex128)
        result.states.append(SteadyState(0.0, _TWO_PI * middle, 0.0, None, 1, 1, rate=result.rest_rate, energy=0.0))
        result.solutions = np.concatenate((result.solutions, silent), axis=1)
    _judge_order(physics, result)
    return _report(physics, system, result, options, sizes)


def _judge_order(physics, result) -> None:
    """Of a film about a rest shape: refuse what the equation to the third order cannot describe, warn where its next order
    counts."""
    judged = result.neglected
    if not judged:
        return
    check, label = model_check_of(physics.domain), physics._label()
    key = (physics.name, 'steady states', physics._reruns)
    if judged['gap'] <= 0.0:
        check.refuse(f'{label}: the largest of the steady states swings into an electrode', 'the contact is not modelled, and the '
                     'field is taken to the third order in the deflection: take a smaller drive, or set largest_displacement to '
                     'stop the curve (an error then names the deflection)', key=(*key, 'contact'))
    if judged['crowding'] > CROWDING_REFUSE:
        check.refuse(f"{label}: a resonance lies {judged['double_distance']:.4g} Hz from twice the drive frequency",
                     'the vibration feeds it: both then exchange energy, and the shift and the stability of the states are wrong. '
                     'Change the bias or the frequency, or run a time_dependent study', key=(*key, 'double frequency'))
    elif judged['crowding'] > CROWDING_WARN:
        result.warnings.append(f"a resonance near twice the drive frequency ({judged['double_distance']:.4g} Hz off) answers "
                               f"strongly: the shift of the largest state is uncertain by about {100.0 * judged['crowding']:.2g} %")
    for name, text in (('higher_order', 'terms beyond the third order in the deflection, and the motion at three times the '
                                        'drive frequency, change the force of the largest state by about'),
                       ('alternating', 'the drive of the alternating voltage changes with the motion and with its square; '
                                       'left out, this changes the force by about')):
        if judged.get(name, 0.0) > HIGHER_ORDER_LIMIT:
            share = judged[name]
            size = f'{100.0 * share:.2g} %' if math.isfinite(share) else 'so much that the film touches the electrode'
            if name == 'higher_order' and math.isfinite(share):     # of order W^2
                size += (f' (less than {100.0 * HIGHER_ORDER_LIMIT:.2g} % below |w| = '
                         f"{judged['largest'] * math.sqrt(HIGHER_ORDER_LIMIT / share):.2g} m)")
            result.warnings.append(f'{text} {size}: such states are only approximate; check one with a time_dependent study')


def _slopes(physics, size) -> np.ndarray:
    """Bool per full dof: not a displacement."""
    slopes = np.ones(size, dtype=bool)
    slopes[physics._displacement_dofs()] = False
    return slopes


def _report(physics, system, result, options, sizes) -> SteadyStateReport:
    over_drive, in_watts = options['sweep'] == 'drive', options['level_kind'] == 'power'
    ports = list(getattr(system, 'ports', ()))
    level_unit = 'W' if in_watts else ''
    columns = ['state', 'curve', 'branch', 'fold', 'frequency', 'drive_level', 'incident_power', 'stable', 'growth_rate',
               'growth_offset', 'largest_displacement', 'energy']
    units = ['', '', '', '', 'Hz', level_unit or '1', 'W', '', '1/s', 'Hz', 'm', 'J']
    for probe in physics.probes:
        columns += [f'{probe.name}_abs', f'{probe.name}_phase']
        units += ['m', 'rad']
    for port in ports:
        for number in range(1, port.mode_count + 1):
            columns += [f'{port.name}_power_{number}', f'{port.name}_phase_{number}']
            units += ['W', 'rad']
    currents = None
    if physics.electrodes:
        currents = (1j * np.array([state.omega for state in result.states]) * physics.motional_charges(result.solutions)).T
        for electrode in physics.electrodes:
            columns += [f'{electrode.name}_motional_current', f'{electrode.name}_motional_phase']
            units += [physics.current_unit(), 'rad']
    resonance = options.get('resonance_window')
    if resonance is not None:
        columns.append('detuning')
        units.append('linewidths')
    guided = [np.zeros(port.mode_count, dtype=bool) for port in ports]
    unit_powers = {}
    rows = []
    for index, state in enumerate(result.states):
        vector, omega = result.solutions[:, index], state.omega
        if omega not in unit_powers:
            unit_powers[omega] = _incident_power(system, omega) if ports else math.nan
        factor = state.drive if over_drive or not in_watts else state.drive * math.sqrt(
            options['drive_level'] / unit_powers[omega])
        power = factor ** 2 * unit_powers[omega]
        frequency = float(options['frequency']) if over_drive else _as_listed(omega / _TWO_PI, options['frequencies'])
        level = (_as_listed(power if in_watts else factor, options['drive_levels']) if over_drive
                 else float(options['drive_level']))
        row = [index, state.curve, state.branch, state.fold, frequency, level, power,
               int(state.stable), 0.0 if state.fold else state.rate.real, abs(state.rate.imag) / _TWO_PI,
               float(np.max(np.abs(vector) * sizes)), state.energy]
        if physics.probes:
            values = system._spread(free_vector=vector)
            for probe in physics.probes:
                value = physics._probe_value(probe, values)
                row += [abs(value), float(np.angle(value)) if value else math.nan]
        if ports:
            row += _port_values(system, ports, omega, vector, factor, guided)
        if currents is not None:
            for value in currents[index]:
                row += [abs(value), float(np.angle(value)) if value else math.nan]
        if resonance is not None:
            row.append((frequency - resonance['frequency']) / resonance['linewidth'])
        rows.append(row)
    order = _table_order(rows, options)
    rows = [[number, *rows[index][1:]] for number, index in enumerate(order, start=1)]
    states = [result.states[index] for index in order]
    solutions = result.solutions[:, order] if order != list(range(len(order))) else result.solutions
    report = SteadyStateReport(columns, units, rows, np.array([state.fold for state in states]),
                               np.array([state.stable for state in states], dtype=bool), solutions,
                               np.array([state.omega for state in states]), {}, '', level_unit)
    report.stretching_losses = tuple(state.stretching_loss for state in states)
    report.without_power = _silent_modes(report, ports, guided)
    _add_texts(report, result, over_drive, in_watts, unit_powers, options)
    return report


def _silent_modes(report, ports, guided) -> tuple:
    """Column names of the port modes below their cut-off in every row; one that still carries power (loss) stays."""
    column = {name: index for index, name in enumerate(report.columns)}
    powers = {(port.name, number): max(abs(row[column[f'{port.name}_power_{number}']]) for row in report.rows)
              for port in ports for number in range(1, port.mode_count + 1)}
    least = _NO_POWER * max(powers.values(), default=0.0)
    return tuple(f'{port.name}_{kind}_{number}' for port, known in zip(ports, guided)
                 for number in range(1, port.mode_count + 1)
                 if not known[number - 1] and powers[port.name, number] <= least for kind in ('power', 'phase'))


def _as_listed(value, listed) -> float:
    """The listed value that `value` is up to the round-off of the conversions, else itself."""
    for item in listed or ():
        if math.isclose(value, item, rel_tol=1e-12):
            return float(item)
    return value


def _port_values(system, ports, omega, vector, factor, guided) -> list:
    """Outgoing power [W] and phase [rad] of every reported mode (at rest 0 and nan); guided (bool per mode of each port)
    |= above its cut-off here (Re beta^2 > 0). The ports take their incident waves off at factor 1:
    the solution is scaled to it and the powers back."""
    values = []
    solution = np.zeros(system.pencil.shape[0], dtype=np.complex128)
    solution[system.pencil.free] = vector / factor if factor else 0.0
    for port, known in zip(ports, guided):
        output = port.outputs(omega, solution)
        known |= (np.asarray(output['beta'], dtype=np.complex128) ** 2).real > 0.0
        if not factor:
            values += [0.0, math.nan] * port.mode_count
            continue
        for power, amplitude in zip(output['power'], output['outgoing']):
            values += [factor ** 2 * float(power), float(np.angle(amplitude))]
    return values


def _table_order(rows, options) -> list:
    """A curve: along the path. A list of levels: by level, then by displacement; the folds last, along the path."""
    if not (options['drive_levels'] if options['sweep'] == 'drive' else options['frequencies']):
        return list(range(len(rows)))
    swept = 5 if options['sweep'] == 'drive' else 4
    plain = [index for index, row in enumerate(rows) if not row[3]]
    return (sorted(plain, key=lambda index: (rows[index][swept], rows[index][10]))
            + [index for index, row in enumerate(rows) if row[3]])


def _beyond_note(extras, result, shown, unit, high, options) -> str:
    """Where the film switches above the largest drive level, or why it is not known; '' when nothing is missing."""
    found = {fold: shown(parameter) for fold, parameter in reversed(result.beyond)}   # the first of each kind
    missing = [f'{text} near {found[fold]:.5g}{unit}' for fold, name, text in (
        (1, 'switch_on', 'on (raised from rest)'), (-1, 'switch_off', 'off (lowered again)'))
        if fold in found and math.isnan(extras[f'{name}_level'])]
    if missing:
        return (f"the film switches {' and '.join(missing)}, above the largest drive level {high:.5g}{unit}: not in the "
                'table (estimate, not checked on the mesh). Raise drive_max or add a level of drive_levels above it to '
                'get the switching point')
    if not result.beyond and 1 not in extras['fold_curves']:
        apart = ('; the other curves found may join it above, where the film then switches on (their switching points are '
                 'in fold_levels, not in switch_off)' if result.n_curves > 1 else
                 '; states apart from it are searched for, but can be missed')
        return (f"the curve from rest does not turn back up to {options['follow_beyond']:.4g} times the largest drive "
                f'power{apart}. Raise follow_beyond, or the largest drive level, where a switching point is expected')
    return ''


def _add_texts(report, result, over_drive, in_watts, unit_powers, options) -> None:
    """Extras, summary, notes and warnings."""
    column = {name: index for index, name in enumerate(report.columns)}
    folds = [row for row, fold in zip(report.rows, report.folds) if fold]

    def values(name, rows=folds):
        return [row[column[name]] for row in rows]

    def shown(value):   # value of the swept parameter of a crossing / pulsing in the table's unit
        if not over_drive:
            return value / _TWO_PI
        return value ** 2 * next(iter(unit_powers.values())) if in_watts else value
    extras = {'fold_kinds': values('fold'), 'fold_curves': values('curve'), 'fold_frequencies': values('frequency'),
              'fold_levels': values('drive_level'), 'fold_powers': values('incident_power'),
              'n_curves': result.n_curves, 'third_harmonic_ratio': result.third_harmonic,
              'pulsing_starts': [shown(value) for _, value in result.pulsings],
              'branch_points': [shown(value) for _, value in result.crossings],
              'largest_field_error': result.info['field_error'], 'largest_drive_error': result.info['drive_error']}
    unit = 'Hz' if not over_drive else report.level_unit
    unit = f' {unit}' if unit else ''
    if over_drive:   # the first folds of the curve from rest (its first branch may end beyond the range)
        ahead = sorted((row for row in folds if row[column['curve']] == 1), key=lambda row: row[column['branch']])
        on = ahead[0] if ahead and ahead[0][column['fold']] > 0 else None
        off = next((row for row in ahead if row[column['fold']] < 0), None)
        for name, row in (('switch_on', on), ('switch_off', off)):
            for kind, source in (('level', 'drive_level'), ('power', 'incident_power')):
                extras[f'{name}_{kind}'] = math.nan if row is None else row[column[source]]
        note = _beyond_note(extras, result, shown, unit, max(options['drive_levels'] or (options['drive_max'],)), options)
        if note:
            report.notes.append(note)
    silent = [name.replace('_power_', ' mode ') for name in report.without_power if '_power_' in name]
    extras['modes_without_power'] = silent
    if silent:
        report.notes.append(f"port modes below their cut-off, without power and not listed: {', '.join(silent)} "
                            '(setting all_port_modes of steady_states lists them)')
    resonance = options.get('resonance_window')
    if resonance is not None:
        extras.update({f'resonance_{name}': resonance[key] for name, key in (
            ('frequency', 'frequency'), ('linewidth', 'linewidth'), ('q', 'q_factor'), ('number', 'mode'))})
    if result.neglected:
        extras.update(higher_order_share=result.neglected.get('higher_order', math.nan),
                      alternating_share=result.neglected.get('alternating', math.nan),
                      double_resonance_share=result.neglected['crowding'], smallest_gap_share=result.neglected['gap'])
    report.extras = extras
    info = result.info
    n_plain = int(np.count_nonzero(report.folds == 0))
    where = values('drive_level' if over_drive else 'frequency')
    report.text = (f'{n_plain} steady states ({int(report.stable.sum())} stable) on {result.n_curves} curve(s), '
                   f'{len(folds)} switching point(s)'
                   + (f" at {', '.join(f'{value:.6g}' for value in where[:6])}{unit}{', ...' if len(where) > 6 else ''}"
                      if where else '')
                   + f"; {info['factorizations']} factorisation(s), {info['solves']} solves, {info['in_plane_solves']} "
                     f"in-plane solves, {info['shapes']} shapes, {info['steps']} curve steps, {info['seconds']:.2f} s")
    if math.isfinite(result.third_harmonic):
        report.notes.append(f'vibration at three times the drive frequency (left out): {result.third_harmonic:.2g} of the '
                            'displacement at the largest state')
        if result.third_harmonic > THIRD_HARMONIC_LIMIT:
            report.warnings.append(f'the third harmonic reaches {result.third_harmonic:.2g} of the displacement: the '
                                   'states of one harmonic are then only approximate; check one with a time_dependent '
                                   'study')
    if result.pulsings:
        report.warnings.append('a state starts to pulse by itself near '
                               f"{', '.join(f'{value:.6g}' for value in extras['pulsing_starts'][:6])}{unit}: beyond it "
                               'the film settles into no steady state of that branch (a time_dependent study shows the '
                               'pulsing)')
    if result.crossings:
        report.warnings.append('another curve of states crosses near '
                               f"{', '.join(f'{value:.6g}' for value in extras['branch_points'][:6])}{unit} (a film that "
                               'loses its symmetry): its states are listed only where the search for separate curves '
                               'finds them')
    report.warnings += result.warnings
