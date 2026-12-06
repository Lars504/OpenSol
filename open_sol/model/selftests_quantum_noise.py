"""Self-tests of the quantum_noise study (model.study_quantum_noise): without quantum features it reproduces an
optomechanics run (same g0 table, same snapshots) and adds the analysis frequencies and the 'quantum' summary;
validation refuses a model without optical / mechanical roles and a decreasing frequency range, and validates the
optomechanics templates as the optomechanics study does; the cavity drive, quantum readout and feedback cooling of the
disk against closed forms and a direct open_sol.quantum build; the seam's sign, frame, stability and optical-only
paths; the drive / readout / feedback validation. CPU only; the template specs are built inside the cases."""
import copy
import math

from ..core.constants import HBAR, K_B
from .schema import OPTOMECHANICS_STUDY, QUANTUM_NOISE_STUDY, SelfTestCase
from .selftest_helpers import SubChecks, no_runs, relative_difference
from .spec import FeatureSpec, SolverDefaultsSpec

_DISK_TEMPLATE = 'silicon_disk_wgm_g0'          # em_fdfd_hz + solid_mechanics, optomechanics study
_RING_TEMPLATE = 'silicon_ring_breathing_g0'    # em_modes + solid_mechanics, optomechanics study
_PARITY_CELL = 46e-9           # m: 50 cells across the 2.3 um quarter domain (coarse: both runs share it)
_PARITY_MODES = 2              # n_mechanical_modes = n_optical_resonances of both runs
_PARITY_TOLERANCE = 1e-4       # relative: two runs of the same eigen-solves (ARPACK start vectors differ)
_TABLE_COLUMNS = ('frequency', 'effective_mass', 'zero_point_motion', 'g0')   # compared as |value|
_N_FREQUENCIES = 401           # the quantum_noise default n_frequencies
_NO_DRIVE_TEXT = 'no enabled cavity_drive'      # the info of a quantum_noise model without a drive


def _template(key):
    from .templates import make_template
    return make_template(key)


def _with_study(spec, study_type, **settings):
    """Deep copy of spec running study_type, its settings updated."""
    spec = copy.deepcopy(spec)
    spec.study.type = study_type
    spec.study.settings = {**(spec.study.settings or {}), **settings}
    return spec


def _parity_specs():
    """The silicon disk template on a coarse CPU mesh, run under optomechanics and under quantum_noise."""
    spec = _template(_DISK_TEMPLATE)
    spec.mesh.dx = _PARITY_CELL
    spec.solver_defaults = SolverDefaultsSpec(backend='cpu')
    settings = {'n_mechanical_modes': _PARITY_MODES, 'n_optical_resonances': _PARITY_MODES}
    return {'optomechanics': _with_study(spec, OPTOMECHANICS_STUDY, **settings),
            'quantum_noise': _with_study(spec, QUANTUM_NOISE_STUDY, **settings)}


def _check_parity(results_by_name):
    """Same g0 table rows (frequency, m_eff, x_zpf, |g0|), resonance count and snapshot count; quantum_noise adds the
    analysis frequencies and the quantum summary of a run without quantum features."""
    checks = SubChecks()
    reference, quantum = results_by_name['optomechanics'], results_by_name['quantum_noise']
    reference_table, table = reference.result('solid', 'g0'), quantum.result('solid', 'g0')
    checks.add('same_columns', list(table['columns']) == list(reference_table['columns']))
    checks.add('same_row_count', len(table['rows']) == len(reference_table['rows']) > 0, value=len(table['rows']),
               expected=len(reference_table['rows']))
    for name in _TABLE_COLUMNS:
        column = list(reference_table['columns']).index(name)
        worst = max((relative_difference(abs(float(row[column])), abs(float(reference_row[column])))
                     for row, reference_row in zip(table['rows'], reference_table['rows'])), default=float('inf'))
        checks.add_error(f'{name}_parity', worst, _PARITY_TOLERANCE)
    summary, reference_summary = quantum.summary(), reference.summary()
    checks.add('n_resonances', summary.get('n_resonances') == reference_summary.get('n_resonances'),
               value=summary.get('n_resonances'), expected=reference_summary.get('n_resonances'))
    n_snapshots = len(summary.get('snapshot_labels') or [])
    n_reference = len(reference_summary.get('snapshot_labels') or [])
    checks.add('snapshot_count', n_snapshots == n_reference > 0, value=n_snapshots, expected=n_reference)
    checks.add('noise_frequencies', len(summary.get('noise_frequencies') or []) == _N_FREQUENCIES,
               value=len(summary.get('noise_frequencies') or []), expected=_N_FREQUENCIES)
    expected_quantum = {'features': [], 'optical': [{'physics': 'em', 'mode': 1}], 'mechanical': [{'physics': 'solid'}]}
    checks.add('quantum_summary', summary.get('quantum') == expected_quantum, value=summary.get('quantum'),
               expected=expected_quantum)
    checks.add('optomechanics_has_no_quantum', 'quantum' not in reference_summary)
    return checks.result()


def _issue_keys(issues, levels=('error', 'warning')) -> list:
    """Sorted (level, path) of the issues of these levels."""
    return sorted((issue.level, tuple(issue.path)) for issue in issues if issue.level in levels)


def _check_validation(results_by_name):
    """quantum_noise validates the optomechanics templates with the same errors / warnings (plus the no-drive info),
    and refuses a model without coupling or optical quantum feature and a decreasing analysis range."""
    from .schema import get_registry
    from .validate import validate

    registry = get_registry()
    checks = SubChecks()
    checks.add('registered', registry.study_type(QUANTUM_NOISE_STUDY).name == QUANTUM_NOISE_STUDY)
    for key in (_DISK_TEMPLATE, _RING_TEMPLATE):
        spec = _template(key)
        reference = validate(spec, registry)
        issues = validate(_with_study(spec, QUANTUM_NOISE_STUDY), registry)
        checks.add(f'{key}_same_issues', _issue_keys(issues) == _issue_keys(reference),
                   value=[list(item) for item in _issue_keys(issues)],
                   expected=[list(item) for item in _issue_keys(reference)])
        checks.add(f'{key}_no_errors', not _issue_keys(issues, ('error',)),
                   value=[issue.message for issue in issues if issue.level == 'error'])
        checks.add(f'{key}_no_drive_info', any(issue.level == 'info' and tuple(issue.path) == ('study',)
                                               and _NO_DRIVE_TEXT in issue.message for issue in issues))
    uncoupled = _with_study(_template(_DISK_TEMPLATE), QUANTUM_NOISE_STUDY)
    for physics in uncoupled.physics:
        physics.features = [feature for feature in physics.features if feature.type != 'optomechanical_coupling']
    checks.add('needs_roles', any(issue.level == 'error' and tuple(issue.path) == ('study',)
                                  and f'{QUANTUM_NOISE_STUDY} study needs' in issue.message
                                  for issue in validate(uncoupled, registry)))
    decreasing = _with_study(_template(_DISK_TEMPLATE), QUANTUM_NOISE_STUDY, frequency_start=1e9, frequency_stop=1e6)
    checks.add('decreasing_range', any(issue.level == 'error' and tuple(issue.path) == ('study',)
                                       and 'frequency_stop' in issue.message
                                       for issue in validate(decreasing, registry)))
    return checks.result()


# ---- cavity drive, quantum readout, feedback cooling ----
_DRIVE_LINEWIDTH = 2e8        # Hz, kappa / (2 pi) = kappa_ex / (2 pi): a lossless one-port cavity (resolved sidebands)
_DRIVE_POWER = 1e-7           # W: tens of photons on the red sideband, weak coupling (g << kappa)
_BATH_QUALITY = 1e7
_BATH_TEMPERATURE = 1.0       # K
_SQUEEZE_EFFICIENCY = 0.8     # the optimal-quadrature readout that also feeds the feedback
_PHOTON_TOLERANCE = 1e-6      # n_cav vs 4 kappa_ex P / (hbar omega kappa^2) (the static pull shifts the laser ~1e-9)
_RATE_TOLERANCE = 2e-2        # Lyapunov occupation vs the weak-coupling rate equation (g^2 / kappa^2, Gamma / Omega)
_SQL_TOLERANCE = 1e-6         # 2 sqrt(S_imp S_ba) / S_sql = 1 for a lossless phase readout at zero detuning
_DIRECT_TOLERANCE = 1e-8      # the study's readout vs open_sol.quantum.optomechanics built from the result numbers
_FEEDBACK_TOLERANCE = 5e-2    # cold-damping minimum vs the rotating-wave optimum (filter, broadband imprecision)
_CONDITIONAL_TOLERANCE = 2e-2   # Riccati conditional occupation vs its rotating-wave closed form
_MARGIN_FLOOR = -1e-9         # uncertainty_margin: >= this (round-off of a pure state)
_DRIVE_FEATURES = {'em': (FeatureSpec('drive', 'cavity_drive',
                                      params={'optical_mode': 1, 'linewidth': _DRIVE_LINEWIDTH,
                                              'external_linewidth': _DRIVE_LINEWIDTH, 'power': _DRIVE_POWER,
                                              'detuning': 0.0, 'detuning_unit': 'mechanical',
                                              'detuning_scan': [-1.0]}),
                          FeatureSpec('phase_readout', 'quantum_readout',
                                      params={'detection_efficiency': 1.0, 'quadrature': 'fixed',
                                              'quadrature_angle': 90.0}),
                          FeatureSpec('optimal_readout', 'quantum_readout',
                                      params={'detection_efficiency': _SQUEEZE_EFFICIENCY, 'quadrature': 'optimal',
                                              'quadrature_angle': 90.0})),
                   'solid': (FeatureSpec('bath', 'mechanical_bath',
                                         params={'first_mode': 1, 'n_modes': 1, 'bath_temperature': _BATH_TEMPERATURE,
                                                 'quality_factor': _BATH_QUALITY}),
                             FeatureSpec('cold', 'feedback_cooling', params={'readout': 'optimal_readout',
                                                                              'mechanical_mode': 1}))}


def _drive_spec():
    """The parity disk under quantum_noise with a lossless one-port drive (main detuning 0, scan the red sideband),
    two readouts, a 1 K bath of mode 1 and feedback cooling; analysis frequencies around the 1.6 GHz mode."""
    spec = _parity_specs()[QUANTUM_NOISE_STUDY]
    spec.study.settings.update(frequency_start=1e8, frequency_stop=1e10, n_frequencies=201)
    for physics in spec.physics:
        physics.features = list(physics.features) + [copy.deepcopy(feature)
                                                     for feature in _DRIVE_FEATURES.get(physics.name, ())]
    return spec


def _drive_specs():
    return {'drive': _drive_spec()}


def _column(table, name):
    return [row[list(table['columns']).index(name)] for row in table['rows']]


def _check_drive(results_by_name):
    """Photon number, red-sideband occupation, SQL product, the readout against a direct open_sol.quantum build and
    the feedback against its rotating-wave closed forms."""
    import numpy as np

    from .. import quantum
    results = results_by_name['drive']
    checks = SubChecks()
    drive, bath = results.result('em', 'drive'), results.result('solid', 'bath')
    phase, squeezing, cold = (results.result(*key) for key in (('em', 'phase_readout'), ('em', 'optimal_readout'),
                                                               ('solid', 'cold')))
    frequency, linewidth, external = drive['frequency'], drive['linewidth'], drive['external_linewidth']
    kappa, kappa_ex, omega = 2.0 * math.pi * linewidth, 2.0 * math.pi * external, 2.0 * math.pi * frequency
    x = np.asarray(drive['x'], dtype=np.float64)
    photons = np.asarray(drive['series']['photon_number'], dtype=np.float64)
    zero, red = int(np.argmin(np.abs(x))), int(np.argmin(x))
    checks.add('detunings', x.size == 2 and x[zero] == 0.0 and x[red] < 0.0, value=x.tolist())
    checks.add_relative('photon_number_on_resonance', photons[zero],
                        4.0 * kappa_ex * _DRIVE_POWER / (HBAR * omega * kappa ** 2), _PHOTON_TOLERANCE)
    mechanical_frequency, quality, temperature, g0 = (float(_column(bath, name)[0]) for name in
                                                      ('frequency', 'quality_factor', 'bath_temperature', 'g0'))
    checks.add_relative('red_sideband_at_minus_omega', -x[red], mechanical_frequency, 1e-12)
    big_omega, delta = 2.0 * math.pi * mechanical_frequency, 2.0 * math.pi * x[red]
    gamma = big_omega / quality
    thermal = 1.0 / math.expm1(HBAR * big_omega / (K_B * temperature))
    g_squared = (2.0 * math.pi * g0) ** 2 * photons[red]
    cooling = g_squared * kappa / (0.25 * kappa ** 2 + (delta + big_omega) ** 2)
    heating = g_squared * kappa / (0.25 * kappa ** 2 + (delta - big_omega) ** 2)
    occupation = np.asarray(drive['series']['occupation:solid:1'], dtype=np.float64)
    damping = np.asarray(drive['series']['optical_damping:solid:1'], dtype=np.float64)
    checks.add('red_detuning_cools', damping[red] > 0.0 and occupation[red] < thermal,
               value=[float(damping[red]), float(occupation[red]), thermal])
    checks.add_relative('red_sideband_rate_equation', occupation[red],
                        (gamma * thermal + heating) / (gamma + cooling - heating), _RATE_TOLERANCE)
    series = phase['series']
    ratio = 2.0 * np.sqrt(np.asarray(series['displacement_imprecision']) * np.asarray(series['displacement_backaction'])
                          ) / np.asarray(series['displacement_sql'])
    checks.add_error('sql_product', float(np.max(np.abs(ratio - 1.0))), _SQL_TOLERANCE)
    zero_point = float(_column(results.result('solid', 'g0'), 'zero_point_motion')[0])
    system = quantum.optomechanics(frequency, [quantum.DecayChannel('external', external)],
                                   [quantum.MechanicalMode('m', mechanical_frequency, quality, g0, temperature,
                                                           zero_point_motion=zero_point)],
                                   quantum.Drive('external', _DRIVE_POWER, 0.0))
    direct = system.optimal_output_spectrum('external', np.asarray(squeezing['x']), _SQUEEZE_EFFICIENCY)['min']
    checks.add_error('readout_vs_direct_build', float(np.max(np.abs(np.asarray(squeezing['series']['output_noise'])
                                                                     / direct - 1.0))), _DIRECT_TOLERANCE)
    checks.add_relative('feedback_minimum_vs_rotating_wave', cold['minimum_occupation'],
                        cold['minimum_occupation_rotating_wave'], _FEEDBACK_TOLERANCE)
    checks.add_relative('conditional_vs_rotating_wave', cold['conditional_occupation'],
                        cold['conditional_occupation_rotating_wave'], _CONDITIONAL_TOLERANCE)
    checks.add_bound('feedback_above_conditional', cold['minimum_occupation'],
                     cold['conditional_occupation'] * (1.0 - 1e-6), at_least=True)
    for name, result in (('drive', drive), ('phase', phase), ('squeezing', squeezing), ('cold', cold)):
        checks.add_bound(f'{name}_uncertainty_margin', result['uncertainty_margin'], _MARGIN_FLOOR, at_least=True)
    checks.add('bath_quantum_columns', 'occupation' in bath['columns'] and len(bath['rows'][0]) == len(bath['columns']),
               value=list(bath['columns']))
    return checks.result()


def _seam_records(detuning_factor, power, **readout):
    """Seam records of a resolved-sideband toy (f_c 190 THz, kappa / 2 pi 1 MHz one-port, Omega / 2 pi 10 MHz, Q 1e5,
    g0 / 2 pi 1 kHz, 10 mK) at Delta = detuning_factor x Omega: (optical, [mechanical], drive)."""
    from .quantum_seam import DriveData, MechanicalModeData, OpticalModeData, drive_input_covariance
    kappa, big_omega = 2.0 * math.pi * 1e6, 2.0 * math.pi * 1e7
    optical = OpticalModeData('em', 1, 2.0 * math.pi * 1.9e14, kappa, kappa)
    zero_point = 1e-15
    mechanical = MechanicalModeData('solid', 1, big_omega, big_omega / 1e5, 1e5,
                                    HBAR / (2.0 * big_omega * zero_point ** 2), zero_point, 2.0 * math.pi * 1e3, 1e-2)
    return optical, [mechanical], DriveData(power, [detuning_factor * big_omega],
                                            drive_input_covariance(readout.get('state', 'coherent'),
                                                                   readout.get('squeezing_db', 0.0)))


def _check_seam(results_by_name):
    """Without a run: red detuning cools and blue at high power is refused naming Hz and the scan; an optical-only
    coherent drive gives shot noise, a 10 dB amplitude-squeezed one through a lossless one-port cavity keeps 10 dB in
    the amplitude quadrature of the output carrier; heterodyne and ports above kappa are refused."""
    import numpy as np

    from .quantum_seam import OpticalModeData, ReadoutData, cooling, readout_spectra
    checks = SubChecks()
    optical, mechanical, drive = _seam_records(-1.0, 1e-9)
    red = cooling(optical, mechanical, drive)
    thermal = float(red['thermal_occupation'][0])
    checks.add('red_cools', red['optical_damping'][0, 0] > 0.0 and red['occupation'][0, 0] < thermal,
               value=[float(red['optical_damping'][0, 0]), float(red['occupation'][0, 0]), thermal])
    checks.add_relative('red_exact_vs_weak_damping', red['optical_damping'][0, 0], red['optical_damping_rates'][0, 0],
                        1e-2)
    blue = _seam_records(1.0, 1e-6)

    def unstable():
        try:
            cooling(*blue)
        except ValueError as error:
            text = str(error)
            if 'Hz' in text and 'Remove this detuning' in text:
                raise
            raise RuntimeError(f'unstable detuning refused without the detuning / remedy: {text}') from None
    checks.add_raises('blue_unstable_refused', unstable)
    frequencies = np.geomspace(1e3, 1e8, 41)
    optical_only = readout_spectra(optical, [], 0, drive, ReadoutData('homodyne', 0.5 * math.pi, 1.0), frequencies)
    checks.add_error('coherent_shot_noise', float(np.max(np.abs(optical_only['output_noise'] - 1.0))), 1e-12)
    squeezed_optical, _mechanical, squeezed = _seam_records(0.0, 1e-9, state='squeezed', squeezing_db=10.0)
    filtered = readout_spectra(squeezed_optical, [], 0, squeezed, ReadoutData('homodyne', 0.0, 1.0), frequencies)
    checks.add_error('lossless_squeezing_kept', float(np.max(np.abs(filtered['output_noise_min'] - 0.1))), 1e-9)
    checks.add_error('amplitude_squeezing_in_carrier_frame', float(np.max(np.abs(filtered['optimal_angle']))), 1e-9)
    checks.add_error('output_commutator', float(filtered['output_commutator_error']), 1e-10)
    checks.add_raises('heterodyne_refused', lambda: ReadoutData('heterodyne', 0.0, 1.0))
    checks.add_raises('ports_above_kappa_refused',
                      lambda: OpticalModeData('em', 1, 1e15, 1e9, 6e8, kappa_ports=(('drop', 6e8),), port='bus'))
    return checks.result()


def _drive_issue(issues, path, text):
    return any(issue.level == 'error' and tuple(issue.path) == path and text in issue.message for issue in issues)


def _check_drive_validation(results_by_name):
    """The drive self-test spec validates without errors; a readout or feedback without a drive, a feedback without a
    readout, a coupled solid without a bath, a coupling on another optical_mode and a port-less drive without
    external_linewidth are errors."""
    from .schema import get_registry
    from .validate import validate

    registry = get_registry()
    checks = SubChecks()
    spec = _drive_spec()
    checks.add('drive_spec_valid', not _issue_keys(validate(spec, registry), ('error',)),
               value=[issue.message for issue in validate(spec, registry) if issue.level == 'error'])

    def variant(change):
        copied = copy.deepcopy(spec)
        physics = {item.name: item for item in copied.physics}
        change(physics)
        return validate(copied, registry)

    def without(physics, name, *features):
        physics[name].features = [feature for feature in physics[name].features if feature.name not in features]

    def params(physics, name, feature, **values):
        next(item for item in physics[name].features if item.name == feature).params.update(values)

    issues = variant(lambda physics: without(physics, 'em', 'drive'))
    checks.add('readout_needs_drive', _drive_issue(issues, ('feature', 'em', 'phase_readout'),
                                                   'needs an enabled cavity_drive'))
    checks.add('feedback_needs_drive', _drive_issue(issues, ('feature', 'solid', 'cold'),
                                                    'needs an enabled cavity_drive'))
    issues = variant(lambda physics: without(physics, 'em', 'phase_readout', 'optimal_readout'))
    checks.add('feedback_needs_readout', _drive_issue(issues, ('feature', 'solid', 'cold'),
                                                      'needs an enabled quantum_readout'))
    issues = variant(lambda physics: without(physics, 'solid', 'bath', 'cold'))
    checks.add('coupled_solid_needs_bath', _drive_issue(issues, ('physics', 'solid'), 'mechanical_bath'))
    issues = variant(lambda physics: params(physics, 'solid', 'g0', optical_mode=2))
    checks.add('coupling_mode_matches_drive', _drive_issue(issues, ('feature', 'solid', 'g0'), 'differs from'))
    issues = variant(lambda physics: params(physics, 'em', 'drive', external_linewidth=0.0))
    checks.add('portless_drive_needs_external', _drive_issue(issues, ('feature', 'em', 'drive'),
                                                             'set external_linewidth'))
    return checks.result()


QUANTUM_NOISE_SELFTEST_CASES = (
    SelfTestCase(
        name='quantum_noise_optomechanics_parity',
        label='Quantum noise study without quantum features equals optomechanics',
        description=f'CPU: the {_DISK_TEMPLATE} template (em_fdfd_hz disk resonance + plane-strain solid, '
                    f'{_PARITY_CELL * 1e9:g} nm cells, {_PARITY_MODES} optical resonances and vibration modes) run '
                    'under the optomechanics and the quantum_noise study: the g0 table rows (frequency, effective '
                    'mass, zero-point motion, |g0|) agree within relative '
                    f'{_PARITY_TOLERANCE:g} (same eigen-solves, other start vectors), as do n_resonances and the '
                    f'snapshot count; quantum_noise adds noise_frequencies ({_N_FREQUENCIES}, the default) and the '
                    "summary 'quantum' of a run without quantum features (optical em mode 1, mechanical solid). "
                    'error = number of failed sub-checks, tolerance 0.',
        specs=_parity_specs,
        check=_check_parity,
        heavy=True),
    SelfTestCase(
        name='quantum_noise_validation',
        label='Quantum noise study validation',
        description=f'CPU validation only: the {_DISK_TEMPLATE} and {_RING_TEMPLATE} templates under the '
                    'quantum_noise study give the same errors and warnings (level and path) as under optomechanics, '
                    'none of them an error, plus the info that no cavity_drive is enabled; the disk without its '
                    'optomechanical_coupling (no optical or mechanical role) and a frequency_stop below '
                    'frequency_start are errors at the study. error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_validation),
    SelfTestCase(
        name='quantum_noise_drive_readout_feedback',
        label='Quantum noise: cavity drive, readout and feedback cooling of the disk',
        description=f'CPU: the parity disk under quantum_noise with a lossless one-port cavity_drive (linewidth = '
                    f'external_linewidth = {_DRIVE_LINEWIDTH:g} Hz, {_DRIVE_POWER:g} W, main detuning 0, scan -1 '
                    f'mechanical frequency), a {_BATH_TEMPERATURE:g} K bath of vibration mode 1 (Q '
                    f'{_BATH_QUALITY:g}), a phase readout (eta 1) and an optimal-quadrature readout (eta '
                    f'{_SQUEEZE_EFFICIENCY:g}) feeding feedback_cooling of mode 1, analysis 1e8-1e10 Hz. Checks: '
                    'photon number on resonance vs 4 kappa_ex P / (hbar omega kappa^2) (relative '
                    f'{_PHOTON_TOLERANCE:g}); '
                    'on the red sideband optical damping > 0, occupation below n_th and equal to the rate equation '
                    f'(Gamma_m n_th + A_+) / (Gamma_m + A_- - A_+) from the table g0, kappa, Omega, Q, T (relative '
                    f'{_RATE_TOLERANCE:g}); 2 sqrt(imprecision x backaction) / sql = 1 (max |. - 1| '
                    f'{_SQL_TOLERANCE:g}); '
                    'the optimal readout noise vs open_sol.quantum.optomechanics built directly from the result '
                    f'numbers (relative {_DIRECT_TOLERANCE:g}: the unit chain); the feedback minimum vs the '
                    f'rotating-wave optimum ({_FEEDBACK_TOLERANCE:g}), the conditional occupation vs its closed form '
                    f'({_CONDITIONAL_TOLERANCE:g}), minimum >= conditional; uncertainty margins >= '
                    f'{_MARGIN_FLOOR:g}; the bath table carries the quantum columns. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=_drive_specs,
        check=_check_drive,
        heavy=True),
    SelfTestCase(
        name='quantum_noise_seam_cavity',
        label='Quantum noise seam: detuning sign, stability, optical-only readout',
        description='No run: model.quantum_seam on a resolved-sideband toy (190 THz, kappa / 2 pi 1 MHz one-port, '
                    'Omega / 2 pi 10 MHz, Q 1e5, g0 / 2 pi 1 kHz, 10 mK): the red sideband cools (optical damping > 0, '
                    'occupation below n_th; exact vs weak-coupling damping within 1e-2), the blue sideband at 1 uW is '
                    'refused naming the detuning in Hz and the remedy; optical only, a coherent drive gives shot noise '
                    '(1e-12) and a 10 dB amplitude-squeezed drive through the lossless one-port cavity keeps 0.1 '
                    'shot-noise units (1e-9) in the amplitude quadrature of the output carrier (optimal angle 0, 1e-9) '
                    'with output commutators exact (1e-10); heterodyne and ports summing above kappa are refused. '
                    'error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_seam),
    SelfTestCase(
        name='quantum_noise_drive_validation',
        label='Quantum noise: drive, readout and feedback validation',
        description='CPU validation only: the drive self-test spec has no error; without the cavity_drive the '
                    'readouts and the feedback are errors, without readouts the feedback, without the bath the '
                    'coupled solid, a coupling naming optical_mode 2 against the drive\'s 1, and the port-less drive '
                    'without external_linewidth. error = number of failed sub-checks, tolerance 0.',
        specs=no_runs,
        check=_check_drive_validation),
)
