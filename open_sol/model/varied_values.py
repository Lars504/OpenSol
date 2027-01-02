"""The values a study gives to parameters beside those in the model (sweep, parameter study, estimation, shape
optimization), for warnings that a value of 0 or two equal values make something idle: `stays_idle`, `stays_equal`."""
# 0 is often just the first value of a sweep. A validate callback that finds its feature idle at the model's own values
# asks here before it says so. Where the study lists values each is tried; where it chooses them itself (random
# samples, corners, an estimation, an optimization), and for a threshold switch, an expression that depends on such a
# name counts as not idle.
import itertools
from dataclasses import dataclass

from .expressions import ExpressionError, evaluate_scalar
from .reference_parameters import model_parameters
from .schema import OPTIMIZATION_STUDY
from .sweep_reuse import live_parameter_names, value_names
from .switches import switches_of

MAX_TRIED = 50   # listed runs of a study that are tried; of a longer list the parameters count as chosen by the study

SIGMA_DC_ENTRIES = ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz')   # names for stays_idle of a conductor


@dataclass(frozen=True)
class VariedValues:
    """chosen: names of the parameters whose values the study chooses itself; runs: {parameter: number} of every listed
    run."""
    chosen: frozenset = frozenset()
    runs: tuple = ()

    @property
    def names(self) -> frozenset:
        return self.chosen.union(*self.runs)


def varied_values(spec) -> VariedValues:
    """VariedValues of the study of spec, with those of the study whose run it is (StudySpec.varied)."""
    study, outer = spec.study, spec.study.varied or VariedValues()
    chosen, listed = {getattr(item, 'name', None) for item in getattr(study.estimation, 'parameters', None) or ()}, []
    if study.sweep is not None:
        listed = [{study.sweep.parameter: value} for value in study.sweep.point_values()]
    if study.parameter_study is not None:
        runs = _listed_runs(study.parameter_study)
        chosen.update(() if runs else study.parameter_study.varied_names())
        listed += runs
    if study.type == OPTIMIZATION_STUDY:
        chosen.update(_shape_parameters(spec))
    if len(listed) > MAX_TRIED:
        chosen, listed = chosen.union(*listed), []
    parameters = model_parameters(spec, errors={}) if listed else {}
    runs = [{name: _number(value, parameters) for name, value in run.items()} for run in listed]
    return VariedValues(frozenset(name for name in chosen if isinstance(name, str)) | outer.chosen,
                        outer.runs + tuple(run for run in runs if None not in run.values()))


def _listed_runs(study) -> list:
    """The runs {parameter: raw value} of a parameter study of listed values, [] for one that chooses them itself (or
    lists more than MAX_TRIED)."""
    items = study.parameters if study.method in ('grid', 'list') else []
    if not items or len(study.varied_names()) < len(items) or not 0 < study.run_count() <= MAX_TRIED:
        return []
    rows = (itertools.product if study.method == 'grid' else zip)(*(item.values for item in items))
    return [dict(zip((item.name for item in items), row)) for row in rows]


def _shape_parameters(spec) -> set:
    """The parameters that the shape regions of an optimization move (first column of their table 'variables')."""
    tables = [feature.params.get('variables') for physics in spec.physics for feature in physics.features
              if feature.enabled and isinstance(feature.params, dict)]
    return {row[0].strip() for table in tables if isinstance(table, list) for row in table
            if isinstance(row, (list, tuple)) and row and isinstance(row[0], str)}


def _number(raw, parameters):
    try:
        return evaluate_scalar(raw, parameters)
    except ExpressionError:
        return None


def _raw_entries(raw_values, names) -> list:
    """The set raw values of `names`, lists as their entries."""
    raws = [raw_values.get(name) for name in names] if isinstance(raw_values, dict) else []
    return [item for raw in raws if raw is not None for item in (raw if isinstance(raw, (list, tuple)) else (raw,))]


def stays_idle(vctx, raw_values, names) -> bool:
    """False when one of the entries `names` of raw_values (the params of a feature, the properties of a material) that
    is 0 or unset in the model takes another value in the study: a warning that they do nothing would be wrong."""
    return _holds(vctx, _raw_entries(raw_values, names), lambda numbers: not any(numbers))


def stays_equal(vctx, raw_values, names) -> bool:
    """stays_idle for values that are equal in the model: False when the study makes them differ."""
    return _holds(vctx, _raw_entries(raw_values, names), lambda numbers: len(set(numbers)) < 2, together=True)


def _holds(vctx, raws, test, together=False) -> bool:
    """Whether test holds for the numbers of the raw values that depend on a varied parameter (together: of all) at
    every value of the study; the caller has judged the values of the model."""
    varied, used = varied_values(vctx.spec), [value_names(raw) for raw in raws]
    switches = frozenset(switches_of(vctx.parameters))
    if not varied.names and not switches:
        return True
    live = live_parameter_names(vctx.spec, *varied.names) | switches
    moving = [raw for raw, names in zip(raws, used) if not names.isdisjoint(live)]
    if not moving:
        return True
    chosen = live_parameter_names(vctx.spec, *varied.chosen) | switches
    if any(not names.isdisjoint(chosen) for names in used):
        return False
    for run in varied.runs:
        parameters = {**vctx.parameters, **model_parameters(vctx.spec, errors={}, changed=run)}
        numbers = [_number(raw, parameters) for raw in (raws if together else moving)]
        if None in numbers or not test(numbers):   # None: depends on the place, the time or a field
            return False
    return True
