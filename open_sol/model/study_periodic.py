"""The 'periodic_steady_state' StudyType: background physics to a stationary fixed point, then per solver with
solve_periodic_steady_state (magnetic_fields_transient, 2D: physics/magnetic/periodic_fem.py;
magnetic_fields_transient_3d: periodic_fem3d.py) the periodic steady state of its periodic drives directly, by harmonic
balance (no start-up transient is stepped), one labelled snapshot per stored sample of the period (the period's end
stays shown)."""
from .schema import PERIODIC_STEADY_STATE_STUDY, STATIONARY_STUDY, Issue, Param, StudyType
from .solver_hooks import PeriodicSteadyStateSolver
from .study import (LogEvent, _background_fixed_point_params, _background_stage, _numbered_snapshots, _scipy_issues,
                    _selected_physics, _solver_roles)

STUDY_NAME = PERIODIC_STEADY_STATE_STUDY
_PERIODIC_STAGE = 'Periodic steady-state solve'
_SOLVED_TYPES_TEXT = 'magnetic_fields_transient (2D, planar or axisymmetric) or magnetic_fields_transient_3d'
HARMONIC_CHOICES = ('auto', 'all', 'odd')   # physics/magnetic/harmonic_balance.HARMONIC_SETS (keep in step)
# the params handed to solve_periodic_steady_state (periodic_fem.PERIODIC_OPTIONS, keep in step)
SOLVER_OPTIONS = ('period', 'highest_order', 'harmonics', 'time_points', 'n_samples', 'newton_tolerance',
                  'newton_max_iterations')


def _run_periodic(session, values, emit, control, service):
    """Background physics to a stationary fixed point, background -> solved couplings once, then the periodic steady
    state of every solved physics and one snapshot per stored sample; the last sample (t = period) stays shown."""
    runner = session.runner
    solved, background = _solver_roles(runner.physics, PeriodicSteadyStateSolver, STUDY_NAME,
                                       f'add a {_SOLVED_TYPES_TEXT} physics', selected=_selected_physics(session))
    stage = _background_stage(
        session, background, solved, values, emit, control, service,
        (STUDY_NAME, 'a periodic steady-state study feeds no periodic field back into other physics (use a '
                     'time-dependent study for two-way coupling)'),
        f"Periodic steady-state study (harmonic balance, orders up to {values['highest_order']}, "
        f"{values['harmonics']}) of {', '.join(solved)}; background physics {', '.join(background) or 'none'}",
        [_PERIODIC_STAGE])
    status, count = stage.status, 0
    if status == 'completed':
        status, count = _solve_periodic_snapshots(session, solved, values, stage.recorder, stage.live,
                                                  stage.stages.stage_emit(_PERIODIC_STAGE), control, service)
    stage.live.update(final=True)
    return {'status': status, 'ticks': count, 'tick_unit': 'periodic sample', 't_end': runner.t,
            'fixed_point': stage.fixed_point, 'n_periodic_samples': count}


def _reselect_last_sample(solver, count):
    """_numbered_snapshots reselect: the period's end (sample count) live again (None without any)."""
    if count:
        solver.select_periodic_sample(count)
        return count
    return None


def _solve_periodic_snapshots(session, solved, values, recorder, live, emit, control, service):
    """study._numbered_snapshots of the period samples, labelled 'sample k: t = ... s (k / n of the period)' ->
    (status, largest count)."""
    options = {name: values[name] for name in SOLVER_OPTIONS}

    def solve(name, solver):
        outcome = solver.solve_periodic_steady_state(dict(options))
        emit(LogEvent('info', f'{name}: {outcome.summary}'))
        return list(outcome.labels)

    return _numbered_snapshots(session, solved, solve, lambda solver, number: solver.select_periodic_sample(number),
                               _reselect_last_sample, 'sample', 'periodic sample', recorder, live, emit, control,
                               service)


def _validate_periodic(vctx, values):
    """scipy (host factorisation); time_points 0 or > 2 highest_order (Nyquist)."""
    issues = _scipy_issues(STUDY_NAME, 'host factorisation of the harmonic blocks')
    points, highest = int(values['time_points']), int(values['highest_order'])
    if points and points <= 2 * highest:
        issues.append(Issue('error', ('study',), f'time_points {points} must exceed twice highest_order {highest} '
                                                 '(the Nyquist limit of the frequency-time transform), or be 0'))
    return issues


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): the Newton limit, the background iteration limit."""
    return {'iterations': int(values['newton_max_iterations']), 'fixed_point_limit': int(values['max_iterations'])}


_PERIODIC_PARAMS = (
    Param('period', 'float', 0.0, label='Period', unit='s', min=0.0,
          help='Period T of the steady state [s]; 0 = automatic: 1 / the largest base frequency f0 of which every '
               'drive tone (sine and sum_of_sines terms of coils, conductors, applied fields; the fundamentals of '
               'an external circuit\'s SIN / PULSE / PWM sources; a turning moving band\'s lowest order x its '
               'mechanical frequency) is a whole multiple of order <= 1000 (50 and 60 Hz: f0 = 10 Hz; a full model '
               'of a p-pole-pair machine: f0 = f_m, the electrical fundamental is order p). Incommensurate tones are refused (a quasi-periodic drive needs a multi-time harmonic '
               'balance, not implemented).',
          tip='Length of one period of the drives, in seconds.\n\n0 finds it from the drive frequencies.'),
    Param('highest_order', 'int', 15, label='Highest harmonic', min=1, max=500,
          help='Highest harmonic order of f0 kept in the unknowns; every drive tone must be at or below it (a '
               'circuit PULSE / PWM source\'s spectrum is cut here: its harmonics above are dropped). Odd harmonics '
               'only (see harmonics) halve the cost. The memory grows with one sparse factor per kept order.',
          tip='Highest multiple of the base frequency that is resolved.\n\n'
              '9 to 21 is typical for saturating iron at one frequency; more for deep saturation.'),
    Param('harmonics', 'choice', 'auto', label='Harmonic set', choices=HARMONIC_CHOICES,
          choice_labels=(('auto', 'Automatic'), ('all', 'All orders (with DC)'), ('odd', 'Odd orders only')),
          help="Orders solved: 'all' 0..highest_order, 'odd' the odd ones (half-wave symmetry: valid when every "
               "drive is at odd orders of f0 and nothing is constant or remanent), 'auto' odd when that holds, else "
               'all.',
          tip='Which multiples of the base frequency are solved.\n\nAutomatic picks odd orders when the drives allow.'),
    Param('time_points', 'int', 0, label='Time samples per period', min=0,
          help='Samples of one period at which the B-H laws are evaluated (alternating frequency-time transform); 0 '
               '= automatic: the power of two >= max(16, 4 x highest_order), at least 64 beside Jiles-Atherton '
               'hysteresis (its loops follow straight paths between the samples: more samples, sharper turning '
               'points). Must exceed 2 x highest_order.',
          tip='Points per period at which the material law is evaluated.\n\n0 chooses automatically.'),
    Param('n_samples', 'int', 8, label='Stored samples', min=1, max=1000,
          help='Snapshots stored over the period, at t = k T / n_samples, k = 1..n_samples (the last one, t = T, stays '
               'shown); each shows B, H, J (3D: |H|), the instantaneous q_eddy and the coil / conductor values of that '
               'time.',
          tip='How many field snapshots are stored over one period.'),
    Param('newton_tolerance', 'float', 1e-8, label='Newton tolerance', min=0.0, min_exclusive=True,
          help='Converged when the harmonic residual norm <= this x the norm of its terms (forces, eddy and surface '
               'terms, loads, conductor currents; an external circuit\'s rows relative to their own terms, the two '
               'combined), or at its rounding floor.',
          tip='Relative residual at which the harmonic-balance Newton loop stops.\n\n1e-8 is typical.'),
    Param('newton_max_iterations', 'int', 50, label='Newton iterations', min=1,
          help='Largest number of Newton steps; not converging is an error.',
          tip='Largest number of Newton steps of the harmonic balance.'),
    *_background_fixed_point_params('the periodic steady state is computed'),
)
_DESCRIPTION = (
    f'Periodic steady state of every physics with a periodic steady-state solve ({_SOLVED_TYPES_TEXT}; '
    'StudySpec.solved_physics restricts them, the others run as stationary background physics whose couplings apply '
    'once), found directly by harmonic balance instead of stepping through the start-up transient: the unknowns are '
    'the harmonics A_k of the vector potential (orders k of the base frequency f0 = 1 / period), eddy currents enter '
    'exactly as j k omega0 sigma A_k, the saturating B-H laws through the alternating frequency-time transform (the '
    'time-dependent solver\'s own laws at time_points samples of the period), solved by Newton-Krylov (GMRES on the '
    'harmonic Jacobian, preconditioned by one sparse direct factor per kept order of the period-mean tangent). A '
    'linear model reduces to magnetic_fields_ac (3D: magnetic_fields_ac_3d) order by order. Two-tone drives: '
    'commensurate tones share the base frequency (their sum and difference products are orders of it); '
    'incommensurate ones are refused. '
    'magnetic_fields_transient_3d solves in this study: linear and saturating materials (saturation_polarization, '
    'bh_curve), Jiles-Atherton hysteresis (closed loops, as described below: x, y and z separately, per element at '
    'linear, per rule point at quadratic order), eddy currents in conducting objects, linear remanence and magnets '
    'with irreversible demagnetisation (magnet_coercivity, as described below), stranded coils and solid conductors '
    'with terminals driven by a current or voltage waveform or an external circuit (linear or with D / S / M / Q / J, '
    'as described below; a circuit with devices sees a solid conductor above highest_order as a constant R + L), '
    'applied-field faces, a uniform external field held at the insulation faces, open space by infinite_elements or a '
    'bem_exterior (as described below: the external field then applied at infinity; the dense block of a bem_exterior '
    'is in the factor of every kept order), symmetry / antisymmetry planes, '
    'periodic / antiperiodic conditions (cells or sectors; not beside an external field or a bem_exterior) and '
    'core_loss (every model, from all three components of the element-mean flux density over its closed period, dc '
    'offset, minor loops and rotation included; give it the period of the drives); its stored-energy scalar is '
    'named energy. It refuses: beside ja_ms the vector hysteresis model and an initial magnetisation (ja_initial_m_*), '
    'moving conductors, sliding interfaces, thin layers, thin gaps, '
    'impedance boundaries, laminated cores, litz windings, displacement_current, machine outputs and '
    'expression waveforms. One complex 3D factor per kept order dominates its memory and time: prefer odd orders and a '
    'low highest_order. '
    'The rest of this text is magnetic_fields_transient. Also solved: '
    'periodic / sector conditions (each order on the tied unknowns, totals x the copies), thin layers, thin gaps and '
    'impedance boundaries (their exact frequency-domain terms at every harmonic, as magnetic_fields_ac, the '
    'impedance boundary 0 at dc; not the low-order / fitted terms of a time-dependent run), open space by '
    'infinite_elements or a bem_exterior (the same block at every harmonic; an external_field beside it is applied at '
    'infinity with its waveform) and an external '
    'circuit (SIN / PULSE / PWM / dc sources; circuit_probe and its table hold one period): a linear one (R L C K V I '
    'E F G H T X) is solved with the field order by order; one with diodes, switches or transistors (D / S / M / Q / '
    'J; no transmission line T beside them) in time over the period, '
    'exchanging the coil currents and voltages with the field as harmonics up to highest_order '
    '(every order from the dc up: harmonics odd is refused; its table adds the period-mean powers; a warning names '
    'highest_order when current ripple above it matters) and a moving band at a '
    'prescribed speed (full turn or sector: its lowest band order x the mechanical frequency must be a whole multiple '
    'm of f0 and joins the f0 search; band order n couples a stator-frame order k to the rotor-frame orders k -+ m n / '
    'n_min exactly, rotor-side orders above highest_order dropped; the torque waveform over the period, its mean and '
    'the mechanical power mean torque x omega_m) and magnets with irreversible demagnetisation (material property '
    'magnet_coercivity): after enough cycles every point of such a magnet moves on one recoil line, the one through '
    'the lowest H along its easy axis over the period, and the solve finds the cycle and these lines together (the '
    'lowest point is located between the time samples too, so only the truncation at highest_order limits it). No '
    'point then has lost more than the steady cycle itself demands: this is the state after switching the drives on '
    'without overshoot, and for one uniform magnet without eddy currents the least demagnetised state the cycle '
    'allows. A start-up transient (a dc offset current, a rotor run up through a worse load) can demagnetise more: '
    'run the time-dependent study for it. A magnet starts virgin with each build and keeps what earlier solves of the '
    'same build cost it; the log gives the lost remanence, hysteresis_energy stays 0 (the loss belongs to the '
    'start-up, not to the cycle). Jiles-Atherton hysteresis (ja_ms; hysteresis_model component): H of every element is '
    'the closed loop of its own B waveform, found inside the Newton loop: the loop that the repeated waveform ends on '
    'whatever its start, so a dc-biased minor loop is the accommodated one, which a time-dependent run reaches only '
    'after many cycles. hysteresis_energy is then the loss per period and w_hyst its density. '
    'Refused: beside ja_ms the vector hysteresis model and an initial Jiles-Atherton magnetisation, '
    'superconductors, dynamic moving bands, circuit sources or switch gates without a periodic '
    'steady state (PWL, damped SIN, PULSE with ncycles), expression waveforms; ramps and initial conditions (IC=) are '
    'ignored. Results: one snapshot per stored sample '
    '"sample k: t = ..."; a harmonic_analysis feature (its period a whole multiple of the steady state\'s) holds the '
    'harmonic tables of the coil / conductor / probe signals and its field maps; the scalars are period means '
    '(eddy_loss [W], eddy_energy, hysteresis_energy and input_energy per period [J], a surface feature\'s '
    '<feature>_loss [W] and surface_loss_energy [J], a band\'s <band>_torque [N m] and _mechanical_power [W], '
    'energy_balance_error = input - '
    'eddy - hysteresis - surface loss - mechanical work per period [J], magnetic_energy the mean stored energy [J]).')


def register(registry):
    """Register the 'periodic_steady_state' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Periodic steady state',
        summary='Finds the periodic steady state of eddy-current magnetics with saturating or hysteretic iron directly '
                '(harmonic balance), without stepping through the start-up transient.',
        description=_DESCRIPTION,
        params=_PERIODIC_PARAMS, background_study=STATIONARY_STUDY, run=_run_periodic, validate=_validate_periodic,
        supports_solved_physics=True, time_counts=_time_counts, solver_protocols=(PeriodicSteadyStateSolver,),
        final_state_settings={'n_samples': 1}))
