"""Per-run conservation residuals for summary.json: EM power balance, S-parameter reciprocity and passivity, terminal
currents summing to zero, heat balance and passive resonances with Q > 0, each against a warning and a failure
threshold."""
# Two sources of residuals, both cheap (reductions over arrays the run already holds, no extra solve):
#  * solver hooks: a solver satisfying solver_hooks.ConservationSolver returns its own records (em_fdfd_ez / _hz on
#    tensor meshes: the worst power balance over its driven solves; heat on tensor meshes: the balance of its last
#    solve); the record names the check, the residual and the terms it came from.
#  * result tables: the host feature-result dicts of the run (every sweep value, else the final ones): EME port S-matrix
#    (reciprocity, passivity), mode-monitor power fractions (passivity), terminal / contact currents (Kirchhoff) and
#    resonance tables (Q > 0 of a passive model).
# Every residual is relative (dimensionless, >= 0). A balance (power, heat, terminal sum) divides what should be zero
# by the gross throughput, the sum of the magnitudes of the per-cell / per-face / per-carrier pieces its totals are made
# of (so it is <= 1): net totals are no scale, since a flow through the model (held walls on both sides, TFSF without a
# scatterer, opposed carrier currents) has totals that cancel to roundoff. Above warn_above it is a run warning, above
# fail_above (None: never) the run status is 'failed' (api.run_pipeline). A check that cannot judge a configuration is
# listed under 'skipped' with its reason, never a guessed residual.
import math

import numpy as np

from ..core.mirror import mirror_faces
from .schema import STATIONARY_STUDY
from .solver_hooks import ConservationSolver

# check name -> (warn_above, fail_above or None, what it balances). Thresholds sit far above solver precision
# (float64 direct solves ~1e-10, PCG tolerance ~1e-8, float32 arrays ~1e-7) and below a discretisation bug.
CHECKS = {
    'em_power_balance': (1e-3, 5e-2, 'source power = power out through the window edge + absorbed power'),
    's_reciprocity': (1e-3, 1e-1, 'max |S_21 - S_12^T| / max |S| of the port S-matrix'),
    's_passivity': (1e-3, 5e-2, 'power reflected + transmitted per excitation <= 1 (excess above 1)'),
    # a monitor inside a resonator legitimately sees more than the injected power (and FDTD fractions are noisy
    # where the source spectrum is weak): a warning, never a failure
    'mode_fraction_passivity': (2e-2, None, 'mode monitor power fraction <= 1 (excess above 1; not inside a '
                                            'resonator)'),
    'terminal_current_sum': (1e-3, 5e-2, 'sum of the terminal / contact currents = 0'),
    'heat_balance': (1e-3, 5e-2, 'heat input = net boundary outflow + losses + stored heat rate'),
    'acoustic_energy_balance': (1e-6, 1e-3, 'discrete acoustic energy change = load + held-value work - damping '
                                            'losses (time-stepped pressure acoustics)'),
    'film_energy_balance': (1e-6, 1e-3, 'change of the wave energy of a superfluid film = work of the pressures - damping '
                                        'losses - what evaporation takes and what turns to heat '
                                        '(time_dependent study)'),
    # its residual measures the mesh of the film: a warning, never a failure
    'vortex_energy_balance': (1e-2, None, 'energy of vortices that move over a 3D film + what friction, capture and loss took '
                                          '- what releases gave = as at the start, with the share of it that the mesh gets '
                                          'wrong along the ways and that is taken back (time_dependent study)'),
    'film_volume_balance': (1e-8, 1e-5, 'the volume of a superfluid film stays but for what evaporated (the difference over '
                                        'the largest volume that moved)'),
    'film_heat_balance': (1e-6, 1e-3, 'heat absorbed by a superfluid film = stored + passed on to the solid + taken by '
                                      'evaporation + turned into flow (time_dependent study with absorbed_power)'),
    'solid_heat_balance': (1e-6, 1e-3, 'heat absorbed by the solid under a superfluid film + heat from the film = '
                                       'stored + passed on to its cold places (time_dependent study with light)'),
    'ray_energy_balance': (1e-9, 1e-6, 'emitted ray energy = wall + air absorption + escaped + leaked + remaining + '
                                       'dropped (ray acoustics)'),
    'species_balance': (1e-6, 1e-3, 'change of the dissolved and surface-bound amount = inflow + production (species '
                                    'transport; steady: the rates)'),
    # over the apparent power of the loads: what the solver's error leaves, grows with Q on a resonance (there the
    # response itself is off by as much)
    'driven_power_balance': (1e-3, 5e-2, 'work of the loads + power the ports bring in = power they take out (every '
                                         'mode) + absorbed power (frequency_response, nonlinear_vibration)'),
    # PML artefacts give growing modes in passive structures too: a warning, never a failure
    'resonance_q_positive': (1e-6, None, 'passive resonances decay: max over rows of -1/Q (0 when every Q > 0)'),
    # loss_budget tables (physics/em/resonance_budget; warn_above = its LOSS_BUDGET_TOLERANCE): the identity is exact,
    # its residual measures the eigenvector accuracy (~ vector error x 2 Q; above 0.1 the run already raised), ports
    # over-counting the out-flow by more than the table's port_overcount_tolerance add their excess
    'resonance_loss_budget': (1e-3, None, 'decay rate = absorption + out-flow per resonance (max budget_residual), '
                                          'ports <= out-flow (excess of -radiation / out-flow over the tolerance)'),
    # quantum_noise results (cavity_drive / quantum_readout / feedback_cooling 'xy' with uncertainty_margin): a steady
    # covariance below the uncertainty bound (least symplectic eigenvalue < 1/2: residual 2 x the shortfall) is a
    # broken model or an inaccurate Lyapunov solve (~1e-8 relative); the commutator identities hold to round-off
    'quantum_uncertainty': (1e-6, 1e-3, 'steady quantum state obeys the uncertainty relation: 2 x max(0, 1/2 - least '
                                        'symplectic eigenvalue)'),
    'quantum_commutator': (1e-8, 1e-4, 'drift and noise inputs keep the commutators (Lindblad part, relative), and the '
                                       'output field commutators per analysis frequency where every input is white'),
}

GAIN_FEATURES = frozenset({'gain_medium'})   # feature types that make an EM physics active (negative Q allowed)
# electric_currents / electrostatics: the held currents (charges) sum to zero only without injections, i.e. when every
# enabled feature is one of these (a floating / charge / current-driven voltage or terminal is a held region too: its
# flux is in the sum; the terminal matrices only read the solve)
_POTENTIAL_TYPES = frozenset({'electric_currents', 'electrostatics'})
_NON_INJECTING_POTENTIAL_FEATURES = frozenset({'voltage', 'terminal', 'electrode_reaction', 'potential_probe',
                                               'symmetry', 'capacitance_matrix', 'conductance_matrix'})
_POTENTIAL_TERMINAL_FEATURES = frozenset({'voltage', 'terminal', 'electrode_reaction'})
_CONTACT_FEATURES = frozenset({'ohmic_contact', 'schottky_contact'})   # drift_diffusion: gates carry no steady current
_TERMINAL_COLUMNS = ('current', 'charge')
_CARRIER_COLUMNS = ('electron_current', 'hole_current')   # drift_diffusion contact parts of 'current'
_UNRESOLVED = 1e-2   # estimated error / contact currents above which drift_diffusion warns (terminal_currents.UNRESOLVED)
_RAISED_REASON = 'check raised '   # start of the skipped reason of a check that raised (conservation_messages warns)
_BROKEN_REASON = 'broken record: '   # the same of a record that cannot be judged (an error: a bug of the program)


def conservation_record(session, spec, results, sweep_results=()) -> dict:
    """summary.json 'conservation' {status: ok | warning | failed | error | none, checks [record], skipped [{check,
    physics, source, reason}]} of a run: the solver hooks of the live session (None: none), the result dicts `results`
    ({'physics.feature': host result}) and `sweep_results` ([{key: result} per sweep value]). A check that raises is
    a skipped entry with its error text (one broken check must not cost the report); so is a record that cannot be
    judged, such as one of an unknown name, and the status is then 'error' unless a check failed."""
    records, skipped = [], []
    if session is not None and not session.closed:
        for name, solver in session.physics.items():
            if isinstance(solver, ConservationSolver):
                _collect(records, skipped, 'solver', name, 'solver', solver.conservation_records)
    if spec is not None:
        # a sweep's final results are its last value's: checked once, per value
        value_results = ([(f'sweep value {index + 1}', entries) for index, entries in enumerate(sweep_results)]
                         if sweep_results else [('', results)])
        for label, entries in value_results:
            if entries:
                _collect(records, skipped, 'results', label, 'results',
                         lambda entries=entries, label=label: _result_records(spec, entries, label))
    judged, broken = [], False
    for record in records:
        try:
            judged.append(_judged(record))
        except (KeyError, TypeError, ValueError) as exc:           # that one only: the others stay checked
            broken = True
            skipped.append({'check': str(record.get('check')), 'physics': record['physics'], 'source': record['source'],
                            'reason': f'{_BROKEN_REASON}{type(exc).__name__}: {exc}'})
    statuses = {record['status'] for record in judged}
    status = ('failed' if 'failed' in statuses else 'error' if broken else 'warning' if 'warning' in statuses
              else 'ok' if judged else 'none')
    return {'status': status, 'checks': judged, 'skipped': skipped}


def conservation_messages(record):
    """(warning texts, failure texts, error texts) of a conservation_record: one line per check above its threshold, a
    warning per check that raised, an error per record that cannot be judged (a broken check is never a quiet skip; an
    error says nothing about the results); a negative Q is left to the line of the study (growing_modes)."""
    warnings = [f"conservation checks of {'.'.join(part for part in (entry['physics'], entry['source']) if part)} did "
                f"not run: {entry['reason']}" for entry in record['skipped']
                if entry['reason'].startswith(_RAISED_REASON)]
    errors = [f"conservation check {entry['check']} ({entry['physics']}.{entry['source']}) could not be judged, the "
              f"others were: {entry['reason'][len(_BROKEN_REASON):]}" for entry in record['skipped']
              if entry['reason'].startswith(_BROKEN_REASON)]
    failures = []
    for check in record['checks']:
        if check['status'] == 'ok' or check['check'] == 'resonance_q_positive':   # the study says it: growing_modes
            continue
        where = '.'.join(part for part in (check['physics'], check['source']) if part)
        residual = check['residual']
        judged = (f"relative residual {residual:.3g} above "
                  f"{check['fail_above'] if check['status'] == 'failed' else check['warn_above']:g}"
                  if residual is not None and math.isfinite(residual)
                  else f'relative residual {residual} (not finite: the checked results are not finite)')
        text = (f"conservation check {check['check']} ({where}{', ' + check['label'] if check.get('label') else ''}): "
                f"{judged} ({CHECKS[check['check']][2]}); terms {_terms_text(check['terms'])}")
        (failures if check['status'] == 'failed' else warnings).append(text)
    return warnings, failures, errors


def _collect(records, skipped, kind, physics, source, produce):
    """Append the records (and skipped entries: those with a 'skipped' reason) of produce(); an exception becomes a
    skipped entry naming it."""
    try:
        produced = list(produce())
    except Exception as exc:   # text only: the run report must not fail on its own check
        skipped.append({'check': kind, 'physics': physics, 'source': source,
                        'reason': f'{_RAISED_REASON}{type(exc).__name__}: {exc}'})
        return
    for entry in produced:
        entry.setdefault('physics', physics)
        entry.setdefault('source', source)
        if 'skipped' in entry:
            skipped.append({'check': entry['check'], 'physics': entry['physics'], 'source': entry['source'],
                            'reason': str(entry['skipped'])})
        else:
            records.append(entry)


def _judged(entry):
    """A residual record with its thresholds and status; a NaN / inf residual (non-finite results) is above every
    threshold: failed (a warning-only check: warning); ValueError for an unknown check or a negative residual (a broken
    check fails loudly instead of passing)."""
    name = entry['check']
    if name not in CHECKS:
        raise ValueError(f'unknown conservation check {name!r}; expected one of {sorted(CHECKS)}')
    residual = float(entry['residual'])
    if residual < 0.0:
        raise ValueError(f'conservation check {name}: residual must be >= 0, got {residual!r}')
    warn_above, fail_above, _ = CHECKS[name]
    if not math.isfinite(residual):
        status = 'failed' if fail_above is not None else 'warning'
    else:
        status = ('failed' if fail_above is not None and residual > fail_above
                  else 'warning' if residual > warn_above else 'ok')
    terms = {key: _plain(value) for key, value in (entry.get('terms') or {}).items()}
    return {'check': name, 'physics': entry['physics'], 'source': entry['source'], 'label': entry.get('label', ''),
            'residual': residual, 'warn_above': warn_above, 'fail_above': fail_above, 'status': status,
            'terms': terms, 'note': entry.get('note', '')}


def _plain(value):
    """JSON-plain value of a term: float (None when not finite), int, bool or text."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return str(value)


def _terms_text(terms):
    return ', '.join(f'{key} {value:.6g}' if isinstance(value, float) else f'{key} {value}'
                     for key, value in terms.items())


# ---- checks on the result dicts ----
def _result_records(spec, results, label):
    """Records of the result-table checks over one set of results {'physics.feature': result}."""
    entries = []
    by_physics = {}
    for key, result in results.items():
        physics, _, feature = key.partition('.')
        by_physics.setdefault(physics, []).append((feature, result))
    for physics_name, features in by_physics.items():
        physics_spec = spec.physics_by_name(physics_name)   # KeyError for a result of no physics: fails loudly
        for feature_name, result in features:
            if not isinstance(result, dict):
                continue
            produced = []
            if 's_matrix_real' in result:
                produced += _eme_port_records(result)
            if result.get('kind') == 'xy' and result.get('normalized'):
                produced += _mode_fraction_records(result)
            if result.get('kind') == 'xy' and 'uncertainty_margin' in result:
                produced += _quantum_records(result)
            if result.get('kind') == 'table' and 'budget_residual' in (result.get('columns') or ()):
                produced += _loss_budget_records(result)   # its q_factor rows repeat the resonance table's
            elif result.get('kind') == 'table' and 'q_factor' in (result.get('columns') or ()):
                produced += _resonance_records(physics_spec, result)
            for entry in produced:
                entry['physics'], entry['source'] = physics_name, feature_name
                if label:
                    entry['label'] = ', '.join(filter(None, (label, entry.get('label', ''))))
            entries += produced
        terminal = _terminal_record(spec, physics_spec, dict(features))
        if terminal is not None:
            terminal['physics'], terminal['source'] = physics_name, 'terminals'
            if label:
                terminal['label'] = label
            entries.append(terminal)
    return entries


def _eme_port_records(result):
    """s_reciprocity (transmission blocks: S_21 vs S_12^T, valid on the bilinear amplitudes, lossy guides too) and
    s_passivity (power fractions |S_ij|^2 p_i / p_j summed per propagating excitation) of an eme_ports result."""
    matrix = np.asarray(result['s_matrix_real'], dtype=np.float64) + 1j * np.asarray(result['s_matrix_imag'],
                                                                                      dtype=np.float64)
    counts = result['s_matrix_modes']
    n_lo, n_hi = int(counts['lo']), int(counts['hi'])
    if matrix.shape != (n_lo + n_hi, n_lo + n_hi):
        raise ValueError(f'eme_ports S-matrix shape {matrix.shape} does not match its mode counts ({n_lo}, {n_hi})')
    non_finite = int(np.count_nonzero(~np.isfinite(matrix)))
    if non_finite:   # NaN would compare False everywhere below (max(0, nan - 1) == 0): fail both checks instead
        terms = {'non_finite_entries': non_finite, 'entries': int(matrix.size)}
        return [{'check': 's_reciprocity', 'residual': math.nan, 'terms': terms},
                {'check': 's_passivity', 'residual': math.nan, 'terms': terms}]
    largest = float(np.max(np.abs(matrix))) if matrix.size else 0.0
    entries = []
    if largest > 0.0 and n_lo and n_hi:
        s12, s21 = matrix[:n_lo, n_lo:], matrix[n_lo:, :n_lo]
        defect = float(np.max(np.abs(s12 - s21.T)))
        entries.append({'check': 's_reciprocity', 'residual': defect / largest,
                        'terms': {'max_abs_s12_minus_s21t': defect, 'max_abs_s': largest}})
    powers = result.get('s_matrix_power')
    propagating = result.get('s_matrix_propagating')
    if powers is None or propagating is None:
        entries.append({'check': 's_passivity', 'skipped': 'the result carries no port mode powers'})
        return entries
    powers = np.asarray(powers, dtype=np.float64)
    propagating = np.asarray(propagating, dtype=bool) & (powers > 0.0)
    if not propagating.any():
        entries.append({'check': 's_passivity', 'skipped': 'no propagating port mode'})
        return entries
    kept = np.flatnonzero(propagating)
    block = matrix[np.ix_(kept, kept)]
    fractions = np.abs(block) ** 2 * powers[kept][:, None] / powers[kept][None, :]
    totals = fractions.sum(axis=0)   # per excitation (column): reflected + transmitted power fraction
    worst = int(np.argmax(totals))   # the first NaN when there is one (non-finite mode powers)
    excess = float(totals[worst]) - 1.0 if math.isnan(totals[worst]) else max(0.0, float(totals[worst]) - 1.0)
    entries.append({'check': 's_passivity', 'residual': excess,
                    'terms': {'worst_output_fraction': float(totals[worst]), 'excitation_port_mode': int(kept[worst]),
                              'propagating_port_modes': int(kept.size)}})
    return entries


def _mode_fraction_records(result):
    """mode_fraction_passivity of a normalised mode-monitor result: the largest finite fraction_* (modes carrying
    unit power, one mode source) must not exceed 1; skipped when an evanescent or lossy selected mode makes the
    fraction no power fraction."""
    series = result.get('series') or {}
    fractions = [np.asarray(values, dtype=np.float64) for name, values in series.items()
                 if str(name).startswith('fraction_')]
    if not fractions:
        return []
    n_eff_imag = np.asarray(result.get('n_eff_imag', 0.0), dtype=np.float64)
    if np.any(np.abs(n_eff_imag) > 1e-6 * np.maximum(1.0, np.abs(np.asarray(result.get('n_eff', 1.0))))):
        return [{'check': 'mode_fraction_passivity',
                 'skipped': 'the monitored mode is lossy or evanescent: its fraction is no power fraction'}]
    finite = np.concatenate([values[np.isfinite(values)] for values in fractions])
    if finite.size == 0:
        return [{'check': 'mode_fraction_passivity', 'skipped': 'no finite fraction (spectrum too weak)'}]
    largest = float(np.max(finite))
    return [{'check': 'mode_fraction_passivity', 'residual': max(0.0, largest - 1.0),
             'terms': {'max_fraction': largest, 'n_samples': int(finite.size)}}]


def _resonance_records(physics_spec, result):
    """resonance_q_positive of a resonance table: the largest -1/Q over its rows (frequency_imag < 0 also counts where
    q_factor is inf / missing); skipped for an active physics (gain media)."""
    if any(feature.enabled and feature.type in GAIN_FEATURES for feature in physics_spec.features):
        return [{'check': 'resonance_q_positive', 'skipped': 'the physics has gain media: growing modes allowed'}]
    columns = list(result['columns'])
    rows = result.get('rows') or []
    if not rows:
        return []
    q_index = columns.index('q_factor')
    frequency_index = columns.index('frequency') if 'frequency' in columns else None
    imag_index = columns.index('frequency_imag') if 'frequency_imag' in columns else None
    worst, worst_row = 0.0, None
    for row_number, row in enumerate(rows):
        growth = 0.0
        q_factor = _float_cell(row[q_index])
        if q_factor is not None and q_factor < 0.0:
            growth = -1.0 / q_factor if math.isfinite(q_factor) else 0.0
        if imag_index is not None and frequency_index is not None:
            imag, frequency = _float_cell(row[imag_index]), _float_cell(row[frequency_index])
            if imag is not None and frequency and imag < 0.0:
                growth = max(growth, -2.0 * imag / abs(frequency))   # -1/Q = 2 Im f / Re f of a growing mode
        if growth > worst:
            worst, worst_row = growth, row_number
    terms = {'n_resonances': len(rows)}
    if worst_row is not None:
        terms['worst_resonance_row'] = worst_row + 1
        terms['worst_q_factor'] = _float_cell(rows[worst_row][q_index])
    return [{'check': 'resonance_q_positive', 'residual': worst, 'terms': terms}]


def _loss_budget_records(result):
    """resonance_loss_budget of a loss_budget table: the largest budget_residual over its rows, raised to the largest
    excess of -linewidth_radiation / |linewidth_out| over port_overcount_tolerance (ports over-counting); a
    non-numeric cell is a NaN residual (failed loudly, never skipped). Rows whose decay rate is lost in the error of the
    solve (lower_bounds) have no sum to compare: left out, counted in terms n_unresolved."""
    columns = list(result['columns'])
    rows = result.get('rows') or []
    if not rows:
        return []
    tolerance = float(result.get('port_overcount_tolerance', 0.02))
    residual_index = columns.index('budget_residual')
    radiation_index, out_index = columns.index('linewidth_radiation'), columns.index('linewidth_out')
    worst_budget, worst_overcount, worst_row = 0.0, 0.0, None
    unresolved = set((result.get('lower_bounds') or {}).get('q_factor') or ())
    for row_number, row in enumerate(rows):
        if row_number in unresolved:
            continue
        budget, radiation, out = (_float_cell(row[index]) for index in (residual_index, radiation_index, out_index))
        if budget is None or radiation is None or out is None:
            return [{'check': 'resonance_loss_budget', 'residual': math.nan,
                     'terms': {'non_numeric_row': row_number + 1, 'n_resonances': len(rows)}}]
        overcount = max(0.0, -radiation / abs(out) - tolerance) if out != 0.0 else 0.0
        if max(budget, overcount) > max(worst_budget, worst_overcount):
            worst_row = row_number
        worst_budget, worst_overcount = max(worst_budget, budget), max(worst_overcount, overcount)
    terms = {'n_resonances': len(rows), 'max_budget_residual': worst_budget, 'max_port_overcount': worst_overcount}
    if unresolved:
        terms['n_unresolved'] = len(unresolved)
    if worst_row is not None:
        terms['worst_resonance_row'] = worst_row + 1
    return [{'check': 'resonance_loss_budget', 'residual': max(worst_budget, worst_overcount), 'terms': terms}]


def _quantum_records(result):
    """quantum_uncertainty (2 x max(0, -uncertainty_margin)) and quantum_commutator (the larger of commutator_residual
    and output_commutator_error; skipped without either) of a quantum_noise 'xy' result; a non-numeric margin is a
    NaN residual (failed loudly), unless 'uncertainty_margin_absent' says why there is none (no steady state)."""
    margin, absent = _float_cell(result.get('uncertainty_margin')), result.get('uncertainty_margin_absent')
    records = [{'check': 'quantum_uncertainty', 'residual': math.nan if margin is None else max(0.0, -2.0 * margin),
                'terms': {'uncertainty_margin': margin if margin is not None else math.nan}}]
    if absent:
        records = [{'check': 'quantum_uncertainty', 'skipped': absent}]
    terms = {key: _float_cell(result.get(key)) for key in ('commutator_residual', 'output_commutator_error')
             if result.get(key) is not None}
    if not terms:
        records.append({'check': 'quantum_commutator', 'skipped': 'the result carries no commutator residual'})
    elif any(value is None for value in terms.values()):
        records.append({'check': 'quantum_commutator', 'residual': math.nan, 'terms': {key: str(result.get(key))
                                                                                       for key in terms}})
    else:
        records.append({'check': 'quantum_commutator', 'residual': max(terms.values()), 'terms': terms})
    return records


def _float_cell(value):
    """A table cell as a float, None when it is not numeric or not a number ('nan' strings of a loaded run too)."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(value) else value


def _terminal_record(spec, physics_spec, features):
    """terminal_current_sum of one physics: |sum of the terminal currents (charges)| / their gross (electron + hole
    parts, else |value|), or None / skipped where it does not apply: stationary
    studies, no mirror planes, electric_currents / electrostatics without injecting features or couplings.
    drift_diffusion: its weighted sums add up to 0 by themselves, so the largest current_error counts as the sum; contacts
    at one voltage: over current_gross (the currents are numerical error)."""
    if physics_spec.type in _POTENTIAL_TYPES:
        terminal_types = _POTENTIAL_TERMINAL_FEATURES
    elif physics_spec.type == 'drift_diffusion':
        terminal_types = _CONTACT_FEATURES
    else:
        return None
    terminal_names = [feature.name for feature in physics_spec.features
                      if feature.enabled and feature.type in terminal_types]
    if len(terminal_names) < 2:
        return None
    check = 'terminal_current_sum'
    if spec.study.type != STATIONARY_STUDY:
        return {'check': check, 'skipped': f'{spec.study.type} study: only stationary currents sum to zero'}
    if mirror_faces(spec, physics_spec.name):
        return {'check': check, 'skipped': 'mirror planes scale each terminal by its own mirror factor'}
    if physics_spec.type in _POTENTIAL_TYPES:
        injecting = sorted({feature.type for feature in physics_spec.features
                            if feature.enabled and feature.type not in _NON_INJECTING_POTENTIAL_FEATURES})
        if injecting:
            return {'check': check, 'skipped': f"features {', '.join(injecting)} inject current / charge"}
        if any(coupling.enabled and coupling.target == physics_spec.name for coupling in spec.couplings):
            return {'check': check, 'skipped': 'a coupling writes into this physics'}
    voltages = {_float_cell(features[name].get('voltage')) if isinstance(features.get(name), dict) else None
                for name in terminal_names}
    reactions = any(feature.enabled and feature.type == 'electrode_reaction' for feature in physics_spec.features)
    if physics_spec.type in _POTENTIAL_TYPES and len(voltages) == 1 and None not in voltages and not reactions:
        # no injection and one potential: no current flows, and the roundoff currents would judge as a residual ~1
        return {'check': check, 'skipped': 'every terminal holds the same voltage: no current to balance'}
    currents, gross_parts, errors = [], [], []
    for name in terminal_names:
        result = features.get(name)
        if result is None:
            return {'check': check, 'skipped': f"terminal {name!r} has no result in this run"}
        columns = list(result.get('columns') or ())
        column = next((column for column in _TERMINAL_COLUMNS if column in columns), None)
        if column is None or not result.get('rows'):
            return {'check': check, 'skipped': f"terminal {name!r} result has no current / charge column"}
        row = result['rows'][0]
        value = _float_cell(row[columns.index(column)])
        if value is None:
            return {'check': check, 'skipped': f"terminal {name!r} has no finite {column}"}
        currents.append(value)
        error = _float_cell(result.get('current_error'))
        if error is not None:
            errors.append(error)
        gross = _float_cell(result.get('current_gross')) if len(voltages) == 1 else None
        if gross is None:
            carriers = [_float_cell(row[columns.index(part)]) for part in _CARRIER_COLUMNS if part in columns]
            gross = sum(abs(part) for part in carriers if part is not None) or abs(value)
        gross_parts.append(gross)
    total = float(sum(currents))
    gross = float(sum(gross_parts))
    terms = {f'{name}': value for name, value in zip(terminal_names, currents)}
    terms['sum'] = total
    terms['gross_current'] = gross
    if errors:
        terms['error'] = max(errors)
    if gross == 0.0:
        return {'check': check, 'skipped': 'every terminal current is 0'}
    if errors and len(voltages) > 1 and max(errors) > _UNRESOLVED * gross:
        return {'check': check, 'skipped': 'the currents are below their numerical error (a run warning says so)'}
    return {'check': check, 'residual': max([abs(total), *errors]) / gross, 'terms': terms}
