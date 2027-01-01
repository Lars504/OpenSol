"""em_modes beside a model that evolves (stationary and time_dependent studies, SOLVED_ONCE_STUDIES): the index_shift
feature, the first-order index change of a mode by the couplings' permittivity changes, and the rules of such a run."""
import numpy as np

from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import BOTH_GRIDS, object_result

SOLVED_ONCE_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY)
INDEX_SHIFT_FEATURE = 'index_shift'


def _index_couplings(spec, physics_spec) -> list:
    """Enabled couplings into em_modes (all its source slots are permittivities)."""
    return [coupling.name for coupling in spec.couplings if coupling.enabled and coupling.target == physics_spec.name]


def _apply(ctx, solver, feature_spec, values, selection):
    return solver.add_index_shift(values['mode_number'])


def _result(monitor):
    times, values = np.array(monitor.times), np.array(monitor.values)
    return {'kind': 'timeseries', 't': times, 'values': values, 'component': 'index shift', 'unit': '1',
            'mode_number': monitor.mode_number}


def _validate(vctx, physics_spec, feature_spec, values):
    """Errors: a mode beyond n_modes, a bend; warnings: a study that solves the modes anew, no index coupling."""
    path, issues = feature_path(physics_spec, feature_spec), []
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings)
    if settings is not None:
        if values['mode_number'] > settings['n_modes']:
            issues.append(Issue('error', path, f"mode_number {values['mode_number']} exceeds n_modes "
                                               f"{settings['n_modes']}"))
        if settings['bend_radius'] != 0.0:
            issues.append(Issue('error', path, 'index_shift needs a straight guide (bend_radius 0): the first-order '
                                               'sum has no bend metric'))
    if vctx.study_type not in SOLVED_ONCE_STUDIES:
        issues.append(Issue('warning', path, f'a {vctx.study_type} study solves the modes with the changed index '
                                             'itself (read n_eff): index_shift records nothing there; it is for '
                                             'stationary and time_dependent studies'))
    elif not _index_couplings(vctx.spec, physics_spec):
        issues.append(Issue('warning', path, f"no enabled coupling changes the index of '{physics_spec.name}': the "
                                             'shift is 0'))
    return issues


INDEX_SHIFT = FeatureType(
    INDEX_SHIFT_FEATURE, 'Index shift in time', 'monitor', None, result_kind='timeseries',
    params=(Param('mode_number', 'int', 1, label='Mode', min=1, help='Mode k of the mode table (1 = highest Re n_eff).',
                  tip='Which mode to follow: 1 is the most strongly guided one.'),),
    summary='Records how much a slow change of the materials (an electric field, heat) shifts the effective index of a '
            'mode, without solving the modes again.',
    description="Result 'timeseries': t [s] and values = delta n_eff [1] of mode k, a point per step of em_modes in a "
                'time_dependent study, one point in a stationary one. First order in the permittivity change that the '
                'index couplings (heat_em_thermo_optic, electrostatics_em_pockels, ...) wrote since the modes were '
                'solved (once, at the start): delta n_eff = (eps0 c / (4 P)) int sum_i delta eps_ii |E_i|^2 dA, one '
                'sum over the cells instead of an eigenvalue solve. The error is of second order: about (delta n / '
                '(n_core - n_cladding)) of the shift. Changes of eps_xy and of the loss are not counted; the '
                'permittivities are single precision, so a shift below about 1e-7 is round-off. Phase over a length L: '
                '2 pi L delta n_eff / lambda; resonance shift of a ring: delta lambda = lambda delta n_eff / n_group. '
                'For larger changes solve the modes in a mode_analysis study.',
    apply=_apply, result=object_result(_result), validate=_validate, grids=BOTH_GRIDS)


def solved_once_issues(vctx, physics_spec, path) -> list:
    """Rules of a study in which em_modes is solved once: no reused sweep build under an index coupling (its arrays
    hold the last run's change); an info on what the modes show."""
    if vctx.study_type not in SOLVED_ONCE_STUDIES:
        return []
    issues = []
    study = vctx.spec.study
    if _index_couplings(vctx.spec, physics_spec):
        if any(getattr(varied, 'reuse_build', False) is True for varied in (study.sweep, study.parameter_study)):
            issues.append(Issue('error', path, f"reuse_build: couplings change the index of '{physics_spec.name}', and "
                                               'a later value would solve its modes with the change of the one before; '
                                               'switch reuse_build off'))
        issues.append(Issue('info', path, f'a {vctx.study_type} study solves the modes once, with the index at its '
                                          f'start: later index changes show only in the {INDEX_SHIFT_FEATURE} feature, '
                                          'to first order'))
    return issues
