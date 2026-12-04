"""Parameter estimation node texts and switch (StudySpec.estimation): the switch-on blocker, the on / off edit, the tree
label and overview: Qt-free, shared by both GUIs (gui.estimation_form re-exports them)."""
from ..model.spec import EstimatedParameterSpec, EstimationSpec, EstimationTargetSpec

ESTIMATION_METHOD_LABELS = {'least_squares': 'Least squares (finite-difference derivatives)',
                            'nelder_mead': 'Nelder-Mead (no derivatives, for noisy results)'}
ESTIMATION_TIP = ('Adjusts model parameters until the results match measured values and curves (industry-standard '
                  'parameter estimation). Each try is a full build and run of the study; the search ends with a run at '
                  'the best parameters, whose results stay shown.\n\n'
                  'The fitted values, their standard errors and the misfit of every run are in the Estimation tab of '
                  'Results.')


def estimation_blocker(spec) -> str:
    """Why a parameter estimation cannot be switched on for spec (validation's rules), '' when it can."""
    if spec.study.sweep is not None:
        return 'Not available together with a parameter sweep.'
    if spec.study.adaptation is not None:
        return 'Not available together with mesh refinement.'
    if not spec.parameters:
        return 'Add a parameter first: the estimation adjusts model parameters.'
    return ''


def estimation_toggle(enabled):
    """apply(spec) of the study edit switching StudySpec.estimation on (a new_estimation; ValueError with the
    estimation_blocker reason) or off: the tree menus and the estimation form share it."""
    def apply(spec):
        if not enabled:
            spec.study.estimation = None
        elif spec.study.estimation is None:
            blocker = estimation_blocker(spec)
            if blocker:
                raise ValueError(blocker)
            spec.study.estimation = new_estimation(spec)
    return apply


def estimation_entries(estimation, kind) -> list:
    """The list estimation.<kind> ([] for a malformed value)."""
    items = getattr(estimation, kind, None)
    return items if isinstance(items, list) else []


def estimated_parameter_names(estimation) -> list:
    """Names of the estimated parameters (malformed entries skipped)."""
    return [item.name for item in estimation_entries(estimation, 'parameters')
            if isinstance(item, EstimatedParameterSpec)]


def count_text(count, noun):
    """'1 measured value' / '3 measured values'."""
    return f"{count} {noun}{'' if count == 1 else 's'}"


def estimation_overview_text(estimation) -> str:
    """'Estimates k, h from 1 measured value and 1 measured curve; least squares, at most 50 runs.'"""
    names = estimated_parameter_names(estimation)
    method = ESTIMATION_METHOD_LABELS.get(estimation.method, str(estimation.method)).split(' (')[0].lower()
    return (f"Estimates {', '.join(names) or 'no parameter yet'} from "
            f"{count_text(len(estimation_entries(estimation, 'targets')), 'measured value')} and "
            f"{count_text(len(estimation_entries(estimation, 'curves')), 'measured curve')}; {method}, at most "
            f"{estimation.max_evaluations} runs.")


def estimation_tree_label(estimation) -> str:
    """Model tree label of ESTIMATION_NODE: 'Parameter estimation (k, h)'."""
    names = estimated_parameter_names(estimation)
    return f"Parameter estimation ({', '.join(names)})" if names else 'Parameter estimation'


def new_estimation(spec) -> EstimationSpec:
    """EstimationSpec of a newly switched-on estimation: the first parameter, and the first derived value as a measured
    value (its reference, else 0) when there is one."""
    targets = [new_target(spec)] if spec.derived_values else []
    return EstimationSpec(parameters=[EstimatedParameterSpec(name=spec.parameters[0].name)], targets=targets)


def new_target(spec, taken=()):
    """Measured value of the first derived value not in taken (else the first), value = its reference or 0."""
    derived = next((item for item in spec.derived_values if item.name not in taken), spec.derived_values[0])
    return EstimationTargetSpec(derived=derived.name, value=derived.reference if derived.reference is not None else 0.0)
