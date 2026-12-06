"""Self-tests of the quantum_noise study skeleton (model.study_quantum_noise): without quantum features it reproduces an
optomechanics run (same g0 table, same snapshots) and adds the analysis frequencies and the 'quantum' summary;
validation refuses a model without optical / mechanical roles and a decreasing frequency range, and validates the
optomechanics templates as the optomechanics study does. CPU only; the template specs are built inside the cases."""
import copy

from .schema import OPTOMECHANICS_STUDY, QUANTUM_NOISE_STUDY, SelfTestCase
from .selftest_helpers import SubChecks, no_runs, relative_difference
from .spec import SolverDefaultsSpec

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
)
