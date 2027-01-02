"""Random chips, corners and plain sweeps of a photonic circuit (document.VariationSpec): the spread of its measures,
their yield within limits, and which varied value causes it; or the measures over a grid or list of values.

    result = run_variation(circuit)              # or a file path; the section 'variation' of the file says what varies
    result.report['yield'], ['statistics'], ['sensitivity'], ['table']
    result.envelope('out', 'in')                 # percentiles of a spectrum over the runs
    result.circuit(17)                           # the circuit of one run, to look at it alone

The methods 'grid' (every combination of the listed values, the last parameter fastest) and 'list' (one run per row of
them) are those of a parameter study of a model: no spread is used, no nominal run is added. A corner asks for a spread
only where it says 'k sigma'.

With random samples each run is one chip. A parameter of the circuit has its own value in every component that uses it,
    p_i = nominal + shared + field(x_i, y_i) + local_i,
with the covariance between components i and j
    <dp_i dp_j> = spread^2 + spatial_spread^2 rho(d_ij) + local_spread^2 delta_ij,
rho = exp(-d^2 / (2 l^2)) ('gaussian') or exp(-d / l) ('exponential'), d_ij the distance of their chip_positions: the
usual split of variation between wafers and chips, across a chip and from part to part. Only the difference of two
parts matters where light interferes; its variance is 2 spatial_spread^2 (1 - rho(d)) + 2 local_spread^2. The field is
stationary, so the place of the chip on the wafer does not enter and one run says nothing about its neighbours: the
statistics hold for a chip taken at random, not for one wafer. A component is a point: a difference inside it (the arms
of a Mach-Zehnder modulator) is a value of its own.

The chip temperature varies with a parameter in its expression ('300 + dT'), alike for the whole chip; heater powers,
thermal resistances and changes per kelvin vary as any value. Temperatures follow in every run (temperature).

The spectrum of all runs is solved together (batch), run by run equal to `run` of that circuit. The link runs once per
chip. With a ring that its light warms (self_heating) the spectrum is solved run by run too, each with the temperatures
it finds, and the report has them in 'self_heating'; random samples of such a circuit are refused. A run whose values
leave the range of a component, or that a component refuses, is counted as failed and named; no value is cut to its
range. The report has the form of a parameter study (model.parameter_study), so
model.surrogate_study.surrogate_from_report takes it. Its columns: '<name>', the shared value, and
'<name>@<component>', field + local there; 'k sigma' of a corner counts the whole spread of a value and moves all
components alike.

Paths of the issues: ('variation',), ('variation', 'parameters' | 'measures', name), ('variation', setting) and those of
validation."""
import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..core.constants import C0
from ..core.model_check import ModelCheck
from ..model.expressions import ExpressionError, compile_expression, error_message, evaluate_scalar, referenced_names
from ..model.parameter_study import (CORNERS, GRID, LIST, RUN_STATES, missed_limits_text, report_message,
                                     resolve_parameter_study, sigma_count, study_report)
from ..model.sampling import (DISTRIBUTIONS, PERCENTILES, SAMPLING_METHODS, Marginal, correlation_factor,
                              normal_scores)
from ..model.schema import fill_defaults, param_visible
from ..model.spec import (DerivedValueSpec, ModelSpec, ParameterSpec, ParameterStudySpec, ResultLimitSpec, StudySpec,
                          VariedParameterSpec)
from . import batch
from .components import CHIP_TEMPERATURE, COMPONENT_TYPES, SETTINGS
from .document import LINK, SPECTRUM, as_circuit
from .link import run_link
from .measures import (AT_A_WAVELENGTH, LASER_FEEDBACK, LEAST_SEARCHED, MEASURES, SpectrumMeasure, link_measure)
from .parts import BuildContext
from .spectrum import run_spectrum
from .temperature import chip_place, self_heated, thermal_network
from .validation import OVERRIDE, CircuitError, check_circuit, issue_dict

METHODS = (*SAMPLING_METHODS, CORNERS, GRID, LIST)
CORRELATIONS = ('gaussian', 'exponential')
_COMPLETED, _, _FAILED = RUN_STATES
_MOST_SINGLE_RUNS = 1000                 # solved one by one: a link takes about 0.1 s to minutes
_MOST_NUMBERS = 20_000_000               # runs x columns of the table
_BLOCK_BYTES = 128 * 1024 ** 2           # S matrices of the runs solved together
_SPECTRA_BYTES = 256 * 1024 ** 2         # spectra of all runs, kept for the envelopes (fewer wavelengths beyond it)
_SAME_FREQUENCY = 1e-12                  # relative: a wavelength of a measure that is a point of the spectrum
_NUMERIC = ('float', 'int', 'table')     # kinds of component values that may hold expressions


# ---- what varies ----
@dataclass(frozen=True, eq=False)
class _Varied:
    """A varied value with its absolute spreads; users: the components with a value of their own (none without field and
    local part), positions (users, 2) [m] with a field."""
    name: str
    nominal: float
    shared: float
    spatial: float
    local: float
    length: float
    spec: object
    users: tuple = ()
    positions: np.ndarray = None

    @property
    def total(self) -> float:
        """Standard deviation in one component (half width of a uniform distribution)."""
        return math.sqrt(self.shared ** 2 + self.spatial ** 2 + self.local ** 2)

    @property
    def own(self) -> float:
        return math.hypot(self.spatial, self.local)

    def correlation(self, shape) -> np.ndarray:
        """(users, users) correlation of the field."""
        distance = np.linalg.norm(self.positions[:, None] - self.positions[None], axis=-1) / self.length
        return np.exp(-0.5 * distance ** 2 if shape == 'gaussian' else -distance)


@dataclass(eq=False)
class VariationPlan:
    """The runs before any is solved. Of random samples and corners row 0 of everything is the nominal circuit; a grid or
    list has the runs it lists only (first)."""
    checked: object
    study: object                        # model.parameter_study.ResolvedParameterStudy; names, values: the report's
    values: dict                         # {component: {value: (runs,)}}: what differs from run to run, as given
    messages: list                       # per run: why it cannot run, '' for a good one
    failures: dict                       # {(component, value or ''): [runs, first message]}
    measures: list                       # MeasureSpec, those of the analysis
    numbers: dict                        # {measure: {'wavelength', 'start', 'stop': [m] or None}}
    chip_temperature: np.ndarray = None  # (runs,) [K] where it varies
    thermal: object = None               # temperature.ThermalNetwork, None where the temperature does nothing
    one_by_one: bool = False             # light warms a ring: every run finds its own temperatures (thermal: None)
    temperatures: dict = field(default_factory=dict)         # {run: TemperatureReport} of the runs solved one by one

    @property
    def runs(self) -> int:
        return len(self.messages)

    @property
    def first(self) -> int:
        """Row of the first run that counts: 1 behind a nominal run, else 0."""
        return int(self.study.kinds[0] == 'nominal')

    def fail(self, run, place, message):
        """Leave a run out; place: (component, value or '')."""
        if not self.messages[run]:
            self.messages[run] = f'{".".join(part for part in place if part) or "circuit"}: {message}'
        entry = self.failures.setdefault(place, [0, f'{self.study.labels[run]}: {message}'])
        entry[0] += 1

    def report_failures(self):
        """A warning per place for the runs left out so far."""
        for (component, value), (count, message) in self.failures.items():
            path = (('instances', component, value) if value else ('instances', component) if component
                    else ('variation',))
            self.checked.add('warning', path, f'{count} of {self.runs - self.first} runs left out, first {message}')

    def circuit(self, run):
        """CircuitSpec of one run, its varied values as numbers."""
        circuit = self.checked.circuit.copy()
        circuit.variation = None
        circuit.analysis.type = self.checked.analysis
        for name, columns in self.values.items():
            circuit.instance(name).parameters.update({param: float(column[run]) for param, column in columns.items()})
        if self.chip_temperature is not None:
            circuit.analysis.common[CHIP_TEMPERATURE] = float(self.chip_temperature[run])
        return circuit


def check_variation(circuit, analysis=None) -> tuple:
    """(CheckedCircuit with every problem of the circuit or, without one, of its variation; VariationPlan, None with an
    error). Nothing is solved."""
    checked = check_circuit(as_circuit(circuit), analysis)
    if checked.circuit.variation is None:
        checked.add('error', ('variation',), "the circuit has no 'variation': it says what varies and what to "
                                              'measure')
    if checked.errors:
        return checked, None
    plan = _Planner(checked).plan()
    return checked, None if checked.errors else plan


class _Planner:
    def __init__(self, checked):
        self.checked, self.spec = checked, checked.circuit.variation
        self.expressions = {item.name: item.expression for item in checked.circuit.parameters}
        self.params = {item.name: {param.name: param for param in COMPONENT_TYPES[item.type].params}
                       for item in checked.circuit.instances}
        self.varied, self.behind = {}, {}
        self.behind_chip = frozenset()                       # varied parameters the chip temperature follows
        self.sampled = self.spec.method in SAMPLING_METHODS
        self.one_by_one = False

    def error(self, path, message):
        self.checked.add('error', ('variation', *path), message)

    def plan(self):
        if self.spec.method not in METHODS:
            self.error(('method',), f"{self.spec.method!r} is not one of {', '.join(METHODS)}")
        if self.spec.correlation not in CORRELATIONS:
            self.error(('correlation',), f"{self.spec.correlation!r} is not one of {', '.join(CORRELATIONS)}")
        if not self.spec.parameters:
            self.error(('parameters',), 'list at least one value that varies')
        for item in self.spec.parameters:
            varied = self._varied(item)
            if varied is not None:
                self.varied[item.name] = varied
        measures, numbers = self._measures()
        if self.checked.errors:
            return None
        users = self._users()
        self._places(users)
        if self.checked.errors:
            return None
        study = self._study(measures)
        if self.checked.errors:
            return None
        shared, own, study = self._samples(study)
        if self.checked.errors:
            return None
        plan = VariationPlan(self.checked, study, {}, [''] * len(study.labels), {}, measures, numbers,
                             one_by_one=self.one_by_one)
        for name, params in users.items():
            self._component(plan, name, params, shared, own)
        if self.behind_chip:
            self._chip(plan, shared)
        if self.one_by_one:                                  # check_circuit of every run looks at its temperatures
            return plan
        plan.thermal = thermal_network(self.checked, plan.values)
        if self.behind_chip and (plan.thermal is None or not plan.thermal.responding):
            message = 'varies, but no component has a change per kelvin'
            self.checked.add('warning' if users else 'error', ('analysis', 'common', CHIP_TEMPERATURE), message)
        return plan

    # ---- the values and their spreads ----
    def _number(self, raw, path, what):
        try:
            return evaluate_scalar(raw, self.checked.parameters)
        except ExpressionError as error:
            self.error(path, f'{what}: {error_message(error)}')
            return None

    def _nominal(self, name, path):
        """Value of a varied name in the circuit, None after an error."""
        if name in self.checked.parameters:
            return self.checked.parameters[name]
        instance, dot, value = name.partition('.')
        param = self.params.get(instance, {}).get(value)
        if param is None:
            self.error(path, "is neither a parameter of the circuit nor '<component>.<value>'")
        elif param.kind != 'float' or self.checked.values[instance][value] is None:
            self.error(path, 'is no number that can vary')
        elif not param_visible(param, self._raw(instance)):
            self.error(path, 'is not used with the other settings of the component')
        else:
            return float(self.checked.values[instance][value])
        return None

    def _uses_spread(self, name) -> bool:
        """Whether a run takes the spread of a varied value: a random sample, or a corner in units of sigma."""
        return self.sampled or self.spec.method == CORNERS and (self.spec.corner_sigma is not None or any(
            sigma_count(corner.values.get(name)) is not None for corner in self.spec.corners))

    def _varied(self, item):
        path = ('parameters', item.name)
        if item.name in self.varied:
            self.error(path, 'is listed twice')
            return None
        nominal = self._nominal(item.name, path)
        if not self._uses_spread(item.name):
            return None if nominal is None else _Varied(item.name, nominal, 0.0, 0.0, 0.0, None, item)
        spreads = [self._number(getattr(item, name), path, name) for name in ('spread', 'spatial_spread',
                                                                              'local_spread')]
        length = None if item.correlation_length is None else self._number(item.correlation_length, path,
                                                                           'correlation_length')
        if nominal is None or None in spreads:
            return None
        if item.distribution not in DISTRIBUTIONS:
            self.error(path, f"distribution {item.distribution!r} is not one of {', '.join(DISTRIBUTIONS)}")
        if min(spreads) < 0.0 or max(spreads) == 0.0:
            self.error(path, 'needs a spread, spatial_spread or local_spread above 0, none below (for plain values '
                             "without a spread: method 'grid' or 'list' with its values)")
        if item.relative:
            if nominal == 0.0:
                self.error(path, 'a relative spread needs a nominal value other than 0')
            spreads = [spread * abs(nominal) for spread in spreads]
        shared, spatial, local = spreads
        if spatial > 0.0 or local > 0.0:
            if '.' in item.name:
                self.error(path, 'is one value of one component: give it a spread only. To vary several components '
                                 'with some correlation, vary a parameter of the circuit that their values use')
            elif item.distribution != 'normal':
                self.error(path, f"a {item.distribution} distribution stands alone: spatial_spread and local_spread go "
                                 "with 'normal'")
        if spatial > 0.0 and (length is None or not length > 0.0):
            self.error(path, 'spatial_spread needs a correlation_length above 0 m')
        return _Varied(item.name, nominal, shared, spatial, local, length, item)

    # ---- which component values follow ----
    def _raw(self, instance) -> dict:
        item = self.checked.circuit.instance(instance)
        return fill_defaults(COMPONENT_TYPES[item.type].params, item.parameters)

    def _varied_behind(self, raw) -> frozenset:
        """Varied parameters a raw value depends on, through other parameters too."""
        if isinstance(raw, (list, tuple)):
            return frozenset().union(*map(self._varied_behind, raw))
        names = referenced_names(raw) if isinstance(raw, str) else ()
        return frozenset().union(*(self._parameter_behind(name) for name in names))

    def _parameter_behind(self, name) -> frozenset:
        if name in self.varied:
            return frozenset((name,))
        if name not in self.behind:
            self.behind[name] = self._varied_behind(self.expressions.get(name, 0.0))
        return self.behind[name]

    def _users(self) -> dict:
        """{component: {value: names behind it, None for one that varies itself}}, and errors for what cannot follow."""
        for name in self.varied:
            raw = (self.expressions[name] if '.' not in name
                   else self._raw(name.partition('.')[0])[name.partition('.')[2]])
            sources = self._varied_behind(raw)
            if sources:
                self.error(('parameters', name), f"follows from {', '.join(sorted(sources))}, which varies too: vary "
                                                 'that one alone, or give the deviation of this one a parameter of its '
                                                 'own')
        groups = self.checked.circuit.analysis
        for group in ('common', self.checked.analysis):
            for param in SETTINGS[group]:
                raw = getattr(groups, group).get(param.name)
                behind = self._varied_behind(raw) if param.kind in _NUMERIC and raw is not None else ()
                if behind and param.name == CHIP_TEMPERATURE:
                    self.behind_chip = behind
                elif behind:
                    self.checked.add('error', ('analysis', group, param.name),
                                     'depends on a varied parameter: a setting is the same in every run')
        for name in self.behind_chip:
            if self.varied[name].own > 0.0 and self.sampled:
                self.error(('parameters', name), 'changes the chip temperature, which is one number per chip: give it '
                                                 'a spread only')
        for item in self.checked.circuit.thermal_resistances or ():
            if self._varied_behind(item.resistance):
                self.checked.add('error', ('instances', item.first), f'the thermal resistance to {item.second!r} '
                                 'depends on a varied parameter: it is the same in every run')
        users, reached = {}, set(self.behind_chip)
        for item in self.checked.circuit.instances:
            raw, found = self._raw(item.name), {}
            for name, param in self.params[item.name].items():
                if f'{item.name}.{name}' in self.varied:
                    found[name] = None
                    reached.add(f'{item.name}.{name}')
                elif param.kind in _NUMERIC and param_visible(param, raw):
                    behind = self._varied_behind(raw[name])
                    if behind and param.kind != 'float':
                        self.checked.add('error', ('instances', item.name, name),
                                         f"depends on the varied {', '.join(sorted(behind))}: only single numbers can "
                                         'vary, no table and no count')
                    elif behind:
                        found[name] = behind
                        reached |= behind
            if found:
                users[item.name] = found
        warmed = self_heated(self.checked) or any('absorbed_share' in found for found in users.values())
        self.one_by_one = bool(warmed) and not self.sampled
        if self.checked.analysis == SPECTRUM and not self.one_by_one:            # the light of a laser counts for heat
            users = {name: found for name, found in users.items()
                     if self.checked.parts[name].component is not None}
        for name in self.varied:
            if name not in reached:
                self.checked.add('warning', ('variation', 'parameters', name), 'changes no value of a component')
        if not users and not self.behind_chip:
            self.error((), f'nothing that varies reaches a part of the {self.checked.analysis}')
        return users

    def _places(self, users):
        """Fill in users and positions of the values with a part of their own in every component."""
        for name, varied in self.varied.items():
            if varied.own == 0.0 or not self.sampled:
                continue
            own = tuple(component for component, params in users.items()
                        if any(behind and name in behind for behind in params.values()))
            positions = [self._position(component, name) for component in own] if varied.spatial > 0.0 else []
            if None not in positions:
                self.varied[name] = replace(varied, users=own, positions=np.array(positions).reshape(-1, 2))

    def _position(self, component, name):
        return chip_place(self.checked, component, f'the spatial_spread of {name} needs the distance to the other '
                                                   'components')

    # ---- measures ----
    def _measures(self) -> tuple:
        """(MeasureSpecs of this analysis, their numbers)."""
        checked, used, numbers = self.checked, [], {}
        ports = [*checked.external, *checked.of_kind('light'), *checked.of_kind('detector')]
        for item in self.spec.measures:
            path = ('measures', item.name)
            if not item.name.strip() or any(item.name == other.name for other in self.spec.measures
                                            if other is not item):
                self.error(path, 'every measure needs a name of its own')
            analysis = MEASURES.get(item.type, (None,))[0]
            if analysis is None:
                self.error(path, f"unknown type {item.type!r}; there are {', '.join(MEASURES)}")
            if analysis != checked.analysis:
                continue
            if analysis == SPECTRUM:
                for end in ('output', 'source'):
                    if getattr(item, end) not in ports:
                        self.error(path, f"{end} {getattr(item, end)!r} is no port of the spectrum; there are "
                                         f"{', '.join(ports)}")
            else:
                kind, word = ('light', 'laser') if item.type == LASER_FEEDBACK else ('detector', 'receiver')
                if item.output not in checked.of_kind(kind):
                    self.error(path, f"output {item.output!r} is no {word} of the circuit; there are "
                                     f"{', '.join(checked.of_kind(kind)) or 'none'}")
            taken = () if analysis == LINK else (('wavelength',) if item.type in AT_A_WAVELENGTH else ('start', 'stop'))
            unused = [name for name in ('source', 'wavelength', 'start', 'stop')
                      if getattr(item, name) not in (None, '') and name not in taken
                      and (name != 'source' or analysis == LINK)]
            if unused:
                self.error(path, f"{item.type} takes no {', '.join(unused)}")
            numbers[item.name] = {name: None if getattr(item, name) is None or name not in taken else
                                  self._number(getattr(item, name), path, name)
                                  for name in ('wavelength', 'start', 'stop')}
            if any(value is not None and not value > 0.0 for value in numbers[item.name].values()):
                self.error(path, 'a wavelength must lie above 0 m')
            used.append(item)
        if not used:
            self.error(('measures',), f"list at least one measure of the {checked.analysis}: "
                                      + ', '.join(name for name, (kind, _, _) in MEASURES.items()
                                                  if kind == checked.analysis))
        return used, numbers

    # ---- runs ----
    def _study(self, measures):
        """The runs over the whole spread or the listed values, by the rules of a parameter study of a model."""
        spec, nominal = self.spec, {name: varied.nominal for name, varied in self.varied.items()}
        study = ParameterStudySpec(
            [VariedParameterSpec(name, varied.spec.distribution, varied.total, False, varied.spec.lower,
                                 varied.spec.upper, varied.spec.values or []) for name, varied in
             self.varied.items()],
            spec.method, spec.samples, spec.seed, [], spec.corners, spec.corner_sigma,
            [ResultLimitSpec(item.name, item.lower, item.upper) for item in measures
             if item.lower is not None or item.upper is not None])
        model = ModelSpec(parameters=[ParameterSpec(name, value) for name, value in nominal.items()],
                          derived_values=[DerivedValueSpec(item.name, '0') for item in measures],
                          study=StudySpec(parameter_study=study))
        resolved, errors, warnings, refusals = resolve_parameter_study(model, {**self.checked.parameters, **nominal})
        for text in errors:
            self.error((), text)
        for text in warnings:
            self.checked.add('warning', ('variation',), text)
        runs = 0 if resolved is None else len(resolved.labels) - resolved.kinds.count('nominal')
        if (self.checked.analysis == LINK or self.one_by_one) and runs > _MOST_SINGLE_RUNS:
            fewer = 'samples' if self.sampled else 'number of values' if spec.method in (GRID, LIST) else 'corners'
            refusals = [*refusals, (f'{runs:,} runs of the {self.checked.analysis}, each a calculation of '
                                    f'its own (at most {_MOST_SINGLE_RUNS:,}): lower the {fewer}', 'all of them run')]
        for text, consequence in refusals:
            try:
                self.checked.model_check(('variation',)).refuse(text, consequence)
            except ValueError as error:
                self.error((), str(error))
        return resolved

    def _samples(self, study) -> tuple:
        """({name: shared value (runs,)}, {name: {component: deviation (runs,)}}, the study with the columns of the
        report)."""
        runs, sampled = len(study.labels), study.sampled
        shared, own = {}, {name: {} for name in self.varied}
        for index, (name, varied) in enumerate(self.varied.items()):
            column = study.values[:, index]
            if sampled and varied.own > 0.0:                                   # normal: the same scores, less spread
                column = varied.nominal + varied.shared / varied.total * (column - varied.nominal)
            shared[name] = column
        fields = [varied for varied in self.varied.values() if varied.users]
        parts = sum(len(varied.users) * ((varied.spatial > 0.0) + (varied.local > 0.0)) for varied in fields)
        columns = len(self.varied) + sum(len(varied.users) for varied in fields)
        if runs * max(columns, parts) > _MOST_NUMBERS:
            self.error(('samples',), f'{runs:,} runs with {columns:,} varied numbers each are more than this holds '
                                     f'({_MOST_NUMBERS:,} numbers)')
            return shared, own, study
        if sampled and parts:
            scores = np.zeros((runs, parts))
            scores[1:] = normal_scores(self.spec.method, runs - 1, np.eye(parts), [self.spec.seed, 1])
            start = 0
            for varied in fields:
                size, deviation = len(varied.users), np.zeros((runs, len(varied.users)))
                if varied.spatial > 0.0:
                    factor = correlation_factor(varied.correlation(self.spec.correlation))
                    deviation += varied.spatial * scores[:, start:start + size] @ factor.T
                    start += size
                if varied.local > 0.0:
                    deviation += varied.local * scores[:, start:start + size]
                    start += size
                own[varied.name] = dict(zip(varied.users, deviation.T))
        return shared, own, self._reported(study, shared, own)

    def _reported(self, study, shared, own):
        """The study with one column per varied number and their distributions and correlations."""
        names, nominal, values, marginals, correlations = [], {}, [], {}, []
        for name, varied in self.varied.items():
            if varied.shared > 0.0 or not study.sampled:
                names.append(name)
                nominal[name] = varied.nominal
                values.append(shared[name])
                if name in study.marginals:
                    marginals[name] = (replace(study.marginals[name], spread=varied.shared) if study.sampled
                                       else study.marginals[name])
            columns = [f'{name}@{component}' for component in own[name]]
            names.extend(columns)
            values.extend(own[name].values())
            nominal.update(dict.fromkeys(columns, 0.0))
            marginals.update(dict.fromkeys(columns, Marginal('normal', 0.0, varied.own)))
            if varied.spatial > 0.0 and columns:
                matrix = varied.correlation(self.spec.correlation) * (varied.spatial / varied.own) ** 2
                correlations.extend([columns[i], columns[j], float(matrix[i, j])]
                                    for i in range(len(columns)) for j in range(i) if matrix[i, j] > 1e-6)
        return replace(study, names=names, nominal=nominal, values=np.column_stack(values), marginals=marginals,
                       correlations=correlations)

    def _component(self, plan, name, params, shared, own):
        """The varied values of one component in every run, and the runs in which one leaves its range."""
        scope = {varied: column + own[varied][name] if name in own[varied] else column
                 for varied, column in shared.items()}
        raw, plan.values[name] = self._raw(name), {}
        for value, behind in params.items():
            column = (shared[f'{name}.{value}'] if behind is None
                      else self._evaluated(raw[value], scope, plan.runs))
            plan.values[name][value] = column
            param = self.params[name][value]
            low = np.zeros(plan.runs, dtype=bool)
            if param.min is not None:
                low = column <= param.min if param.min_exclusive else column < param.min
            high = column > param.max if param.max is not None else np.zeros(plan.runs, dtype=bool)
            for run in np.flatnonzero(low | high | ~np.isfinite(column)):
                bound = ('is no finite number' if not math.isfinite(column[run]) else
                         f"must be {'>' if param.min_exclusive else '>='} {param.min:g}" if low[run]
                         else f'must be <= {param.max:g}')
                plan.fail(int(run), (name, value), f'{column[run]:.6g} {bound}')

    def _chip(self, plan, shared):
        """The chip temperature of every run."""
        raw = self.checked.circuit.analysis.common[CHIP_TEMPERATURE]
        plan.chip_temperature = self._evaluated(raw, dict(shared), plan.runs)
        for run in np.flatnonzero(~(np.isfinite(plan.chip_temperature) & (plan.chip_temperature > 0.0))):
            plan.fail(int(run), ('', ''), f'{CHIP_TEMPERATURE} is {plan.chip_temperature[run]:.6g} K')

    def _evaluated(self, raw, scope, runs) -> np.ndarray:
        """(runs,) values of an expression; scope {parameter: (runs,)} of this component, extended by those that follow
        from varied ones. A run without a value gives nan."""
        expression = compile_expression(raw)
        for name in expression.names:
            if name not in scope:
                scope[name] = (self._evaluated(self.expressions[name], scope, runs) if self._parameter_behind(name)
                               else self.checked.parameters[name])
        try:
            values = expression.evaluate(scope)
        except ExpressionError:                              # a function of single numbers, or a value it has none for
            values = np.full(runs, math.nan)
            for run in range(runs):
                try:
                    values[run] = evaluate_scalar(expression, {
                        name: float(scope[name][run]) if isinstance(scope[name], np.ndarray) else scope[name]
                        for name in expression.names})
                except ExpressionError:
                    pass
        return np.broadcast_to(np.asarray(values, dtype=np.float64), (runs,))


# ---- results ----
@dataclass(frozen=True, eq=False)
class VariationResult:
    """report: names, nominal, distributions, statistics, yield, sensitivity, counts and table, as in a parameter study;
    also analysis, units {measure: unit}, correlation and failures [{place, runs, message}]; where light warms rings
    'self_heating' {'states', 'stable': steady states found per run, 'temperature': {ring: [K] of the state used}}, None
    for a run without. spectra {(output, source):
    power transmission (runs, w) float32} of the measured pairs at wavelength (w,) [m], a row per run of the table, nan
    for a failed run; empty for the link."""
    report: dict
    plan: VariationPlan
    wavelength: np.ndarray
    spectra: dict
    issues: list
    analysis = 'variation'

    def circuit(self, run):
        """CircuitSpec of row `run` of the table, its varied values as numbers."""
        return self.plan.circuit(run)

    def envelope(self, output, source) -> dict:
        """{'wavelength', 'nominal', 'lowest', '5', '50', '95' (percentiles), 'highest'}: power transmission (w,) over
        the runs that did not fail; percentiles of random samples only, no nominal curve of a grid or list."""
        power, first = self.spectra[output, source], self.plan.first
        used = power[first:][np.isfinite(power[first:, 0])]
        result = {'wavelength': self.wavelength, **({'nominal': power[0]} if first else {}),
                  'lowest': used.min(axis=0), 'highest': used.max(axis=0)}
        if self.plan.study.sampled:
            result.update(zip(map(str, PERCENTILES), np.percentile(used, PERCENTILES, axis=0)))
        return result

    def arrays(self) -> dict:
        """{name: array} for a file: the varied numbers and measures of every run, the envelopes 'envelope/<output> from
        <source>/<curve>' and, but for random samples, the spectrum of every run 'runs/<output> from <source>'."""
        table = self.report['table']
        result = {f'{group}/{name}': np.asarray(column) for group in ('parameters', 'derived')
                  for name, column in table[group].items()}
        heated = self.report.get('self_heating')
        if heated:
            result.update({f'self_heating/{name}': np.asarray(heated[name], dtype=np.float64)
                           for name in ('states', 'stable')})
            result.update({f'self_heating/temperature/{name}': np.asarray(column, dtype=np.float64)
                           for name, column in heated['temperature'].items()})
        if self.spectra:
            result['wavelength'] = self.wavelength
        for (output, source), power in self.spectra.items():
            result.update({f'envelope/{output} from {source}/{name}': curve
                           for name, curve in self.envelope(output, source).items() if name != 'wavelength'})
            if not self.plan.study.sampled:
                result[f'runs/{output} from {source}'] = power
        return result

    def to_dict(self) -> dict:
        """{'analysis': 'variation', 'issues', 'variation': report}."""
        return {'analysis': self.analysis, 'issues': [issue_dict(issue) for issue in self.issues],
                'variation': self.report}


def run_variation(circuit, analysis=None, progress=None) -> VariationResult:
    """Every run of the variation of a circuit (CircuitSpec, dict or file path), blocking, on the CPU. progress(done,
    total) is called now and then. CircuitError (.issues) for a circuit or variation that cannot run and when every run
    failed; single failed runs are in the table, and an issue counts them."""
    checked, plan = check_variation(circuit, analysis)
    checked.raise_errors()
    notes, progress = _Notes(), progress or (lambda done, total: None)
    results = {item.name: np.full(plan.runs, math.nan) for item in plan.measures}
    wavelength, spectra = None, {}
    if checked.analysis == SPECTRUM:
        solve = _solve_single_spectra if plan.one_by_one else _solve_spectra
        wavelength, spectra = solve(plan, results, notes, progress)
    else:
        _solve_links(plan, results, notes, progress)
    status = [_FAILED if message else _COMPLETED for message in plan.messages]
    nominal_failed = plan.first == 1 and status[0] == _FAILED
    if nominal_failed or _COMPLETED not in status[plan.first:]:
        which = 'nominal circuit' if nominal_failed else 'every run'
        checked.add('error', ('variation',), f'{which} failed; {plan.messages[0] or plan.messages[plan.first]}')
        checked.raise_errors()
    plan.report_failures()
    notes.report(checked)
    report = _report(plan, results, status)
    missed = missed_limits_text(report)
    if missed:
        checked.add('warning', ('variation',), missed)
    return VariationResult(report, plan, wavelength, spectra, checked.issues)


def _report(plan, results, status) -> dict:
    study, checked = plan.study, plan.checked
    messages = list(plan.messages)
    for run in np.flatnonzero(~np.all(np.isfinite(np.stack(list(results.values()))), axis=0)):
        if not messages[run]:
            missing = [name for name, column in results.items() if not math.isfinite(column[run])]
            messages[run] = f"has no {', '.join(missing)}"
    table = {'label': list(study.labels), 'kind': list(study.kinds), 'status': status, 'message': messages,
             'parameters': {name: study.values[:, index].tolist() for index, name in enumerate(study.names)},
             'derived': {name: column.tolist() for name, column in results.items()}, 'reference': {}, 'error': {}}
    report = {'method': study.method, 'seed': study.seed, 'names': list(study.names), 'nominal': dict(study.nominal),
              'planned_runs': plan.runs - plan.first, 'distributions': {
                  name: {'distribution': marginal.distribution, 'spread': marginal.spread,
                         'lower': marginal.lower if math.isfinite(marginal.lower) else None,
                         'upper': marginal.upper if math.isfinite(marginal.upper) else None}
                  for name, marginal in study.marginals.items()},
              'correlations': study.correlations, 'correlation': checked.circuit.variation.correlation,
              'analysis': checked.analysis, 'units': {item.name: MEASURES[item.type][1] for item in plan.measures},
              'failures': [{'place': '.'.join(part for part in place if part) or 'circuit', 'runs': count,
                            'message': message} for place, (count, message) in plan.failures.items()],
              **study_report(study, table, False), 'table': table, **_self_heating(plan)}
    report['message'] = report_message(report)
    return report


def _self_heating(plan) -> dict:
    """{'self_heating': ...} of the report, {} where light warms nothing."""
    found = {run: report.self_heating for run, report in plan.temperatures.items()
             if report is not None and report.self_heating is not None}
    if not found:
        return {}
    rings = list(dict.fromkeys(ring for heating in found.values() for state in heating.states
                               for ring in state.temperature))
    parts = [getattr(plan.temperatures.get(run), 'parts', {}) for run in range(plan.runs)]
    return {'self_heating': {
        'states': [len(found[run].states) if run in found else None for run in range(plan.runs)],
        'stable': [sum(state.stable for state in found[run].states) if run in found else None
                   for run in range(plan.runs)],
        'temperature': {ring: [part[ring].temperature if ring in part else None for part in parts]
                        for ring in rings}}}


class _Notes:
    """Warnings of parts over many runs: per place the first text and how many runs had one."""

    def __init__(self):
        self.places = {}

    def add(self, run, path, text):
        entry = self.places.setdefault(path, [0, text, None])
        if entry[2] != run:
            entry[0], entry[2] = entry[0] + 1, run

    def report(self, checked):
        for path, (count, text, _) in self.places.items():
            checked.add('warning', path, f'in {count} runs of the variation, first: {text}')


# ---- spectrum ----
def _operating(plan, notes) -> dict:
    """{component: {value: (runs,)}}: what differs from run to run in the values at the temperature of each run (of all
    others: checked.operating). A run whose temperatures cannot be is left out."""
    checked = plan.checked
    result = {name: dict(columns) for name, columns in plan.values.items()}
    if plan.thermal is None:
        return result
    state, level = plan.thermal.state(plan.values, plan.chip_temperature), checked.model_check(()).level
    known = {(issue.path, issue.message) for issue in checked.issues}

    def note(run, path, text):
        if (path, text) not in known:                        # alike in all runs: check_circuit has said it
            notes.add(run, path, text)
    for problem in state.problems:
        place, path = (problem.name, problem.value), ('instances', problem.name, *filter(None, (problem.value,)))
        for run in range(plan.runs) if problem.alike else map(int, problem.runs):
            if not plan.messages[run]:
                problem.report(ModelCheck(level, lambda text, run=run, path=path: note(run, path, text),
                                          override=OVERRIDE),
                               lambda text, run=run, place=place: plan.fail(run, place, text), run)
    for name, columns in state.values.items():
        for param, column in columns.items():
            if name in plan.values or np.any(column != column[0]):
                result.setdefault(name, {})[param] = np.broadcast_to(column, (plan.runs,))
    return result


def _solve_spectra(plan, results, notes, progress) -> tuple:
    """Fill results {measure: (runs,)}; (wavelengths, spectra) of VariationResult."""
    checked = plan.checked
    settings = checked.settings
    grid = np.sort(C0 / np.linspace(settings['start'], settings['stop'], settings['points']))      # as run_spectrum
    frequency, measures = _measured_points(plan, grid)
    varied = _operating(plan, notes)
    outputs, sources = (list(dict.fromkeys(getattr(item, end) for item in measures)) for end in ('output', 'source'))
    try:
        reduced = batch.ReducedCircuit(checked, list(varied), frequency, outputs, sources)
    except CircuitError:
        raise
    except ValueError as error:                                                                    # a loop without loss
        checked.add('error', ('analysis',), str(error))
        raise CircuitError(checked.issues) from error
    kept, spectra = _empty_spectra(plan, measures, frequency, grid)
    ports = sum(len(checked.parts[name].component.ports) ** 2 for name in varied) + len(outputs) * len(sources)
    size = max(1, _BLOCK_BYTES // (16 * frequency.size * ports))
    good = np.array([run for run in range(plan.runs) if not plan.messages[run]], dtype=np.intp)
    types = {item.name: item.type for item in checked.circuit.instances}
    for start in range(0, good.size, size):
        runs = good[start:start + size]
        matrices = {}
        for name, columns in varied.items():
            matrices[name], refused = batch.component_matrices(
                types[name], checked.operating[name], {param: column[runs] for param, column in columns.items()},
                frequency, _contexts(checked, name, runs, notes))
            for index, message in refused.items():
                plan.fail(int(runs[index]), (name, ''), message)
        s, condition = reduced.solve(matrices, runs.size)
        for index in np.flatnonzero(batch.undamped(condition)):
            if not plan.messages[runs[index]]:
                plan.fail(int(runs[index]), ('', ''), 'light circulates without any loss at one of the wavelengths')
        done = np.array([not plan.messages[run] for run in runs], dtype=bool)
        power = s[done].real ** 2 + s[done].imag ** 2
        for item in measures:
            results[item.name][runs[done]] = item.read(power[:, :, outputs.index(item.output),
                                                             sources.index(item.source)])
        for output, source in spectra:
            spectra[output, source][runs[done]] = power[:, kept, outputs.index(output), sources.index(source)]
        progress(start + runs.size, good.size)
    return C0 / frequency[kept], spectra


def _empty_spectra(plan, measures, frequency, grid) -> tuple:
    """(places in `frequency` of the kept wavelengths, rising; {(output, source): (runs, kept) nan})."""
    pairs = list(dict.fromkeys((item.output, item.source) for item in measures))
    kept = np.searchsorted(frequency, grid)
    thinned = max(1, math.ceil(4 * plan.runs * len(pairs) * kept.size / _SPECTRA_BYTES))
    kept = kept[::-1][::thinned]
    if thinned > 1:
        plan.checked.add('info', ('variation',), f'the envelopes keep every {thinned}th wavelength ({kept.size})')
    return kept, {pair: np.full((plan.runs, kept.size), math.nan, dtype=np.float32) for pair in pairs}


def _solve_single_spectra(plan, results, notes, progress) -> tuple:
    """As _solve_spectra, every run by itself."""
    settings = plan.checked.settings
    grid = np.sort(C0 / np.linspace(settings['start'], settings['stop'], settings['points']))
    frequency, measures = _measured_points(plan, grid)
    kept, spectra = _empty_spectra(plan, measures, frequency, grid)

    def solve(checked, run):
        result = run_spectrum(checked, frequency)
        power = {pair: result.transmission(*pair) for pair in spectra}
        for item in measures:
            results[item.name][run] = item.read(power[item.output, item.source][None])[0]
        for pair, values in power.items():
            spectra[pair][run] = values[kept]
        return result
    _solve_one_by_one(plan, solve, notes, progress)
    return C0 / frequency[kept], spectra


def _contexts(checked, name, runs, notes):
    """context(run) of batch.component_matrices: warnings of a part go to the notes."""
    level = checked.model_check(()).level

    def context(index):
        check = ModelCheck(level, lambda text: notes.add(int(runs[index]), ('instances', name), text),
                           override=OVERRIDE)
        return BuildContext(checked.frequency, checked.circuit.source_folder, math.inf, check)
    return context


def _measured_points(plan, grid) -> tuple:
    """(frequencies (f,): the grid and the wavelengths of single measures, [SpectrumMeasure])."""
    checked, single, frequency = plan.checked, {}, grid
    for item in plan.measures:
        if item.type in AT_A_WAVELENGTH:
            wanted = C0 / (plan.numbers[item.name]['wavelength'] or checked.settings['wavelength'])
            single[item.name] = frequency[np.argmin(np.abs(frequency - wanted))]
            if abs(single[item.name] - wanted) > _SAME_FREQUENCY * wanted:
                single[item.name], frequency = wanted, np.sort(np.append(frequency, wanted))
    on_grid = np.searchsorted(frequency, grid)
    measures = []
    for item in plan.measures:
        if item.name in single:
            points = np.array([np.searchsorted(frequency, single[item.name])])
        else:
            start, stop = plan.numbers[item.name]['start'], plan.numbers[item.name]['stop']
            wavelength, slack = C0 / frequency[on_grid], 1e-12
            points = on_grid[(wavelength >= (0.0 if start is None else start * (1.0 - slack)))
                             & (wavelength <= (math.inf if stop is None else stop * (1.0 + slack)))]
            least = LEAST_SEARCHED.get(item.type, 1)
            if points.size < least:
                checked.add('error', ('variation', 'measures', item.name),
                            f'the spectrum has {points.size} points between start and stop, {least} are needed')
        measures.append(SpectrumMeasure(item.name, item.type, item.output, item.source, points, C0 / frequency[points]))
    checked.raise_errors()
    return frequency, measures


# ---- run by run ----
def _solve_links(plan, results, notes, progress):
    """One link per run, without the noisy repeats (no measure counts errors)."""
    def solve(checked, run):
        result = run_link(checked)
        for item in plan.measures:
            results[item.name][run] = link_measure(result, item.type, item.output)
        return result
    _solve_one_by_one(plan, solve, notes, progress)


def _solve_one_by_one(plan, solve, notes, progress):
    """solve(CheckedCircuit, run) -> result of every run that can run; fills plan.temperatures."""
    known = {(issue.path, issue.message) for issue in plan.checked.issues}
    for run in range(plan.runs):
        if not plan.messages[run]:
            circuit = plan.circuit(run)
            if plan.checked.analysis == LINK:
                circuit.analysis.link['noise_repeats'] = 0
            checked = check_circuit(circuit, plan.checked.analysis)
            try:
                checked.raise_errors()
                plan.temperatures[run] = solve(checked, run).temperature
            except CircuitError as error:
                worst = next(issue for issue in error.issues if issue.level == 'error')
                place = worst.path[1:] if worst.path[0] == 'instances' else ()
                plan.fail(run, (*place, '', '')[:2], worst.message)
            else:
                for issue in checked.issues:
                    if issue.level == 'warning' and (issue.path, issue.message) not in known:
                        notes.add(run, issue.path, issue.message)
        progress(run + 1, plan.runs)
