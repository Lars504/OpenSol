"""Units of the derived values, for tables, curves and the summary (no run reads them): `derived_units` and, of those
in kelvin, `derived_temperatures`, the ones that are a temperature itself and may be shown in degrees C."""
from .expressions import PASSAGES, SWEEP_SOURCE
from .mode_scale import mode_scale
from .schema import (FREQUENCY_DOMAIN_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                     get_registry, known_physics, output_field_names)

_SAME_UNIT_OPERATIONS = ('mean', 'max', 'min', 'last', 'at', 'at_max', 'at_min')   # a value of what they reduce
_X_UNITS = {'timeseries': 's', 'flux_spectrum': 'm', 'far_field': 'rad'}   # of the samples; an 'xy' names its own
# studies that leave no mode shape
_AMPLITUDE_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FREQUENCY_DOMAIN_STUDY, FREQUENCY_RESPONSE_STUDY)
UNIT_LENGTH = 24               # characters of a unit at most (DerivedValueSpec.unit)


def derived_units(spec, summary) -> dict:
    """{derived value: unit} where it is known: DerivedValueSpec.unit, an output of the app, or the unit of the field,
    result or derived curve whose value it is unchanged, or of the time or x axis where a level is reached (PASSAGES).
    summary: a run's summary.json content, of which 'fields' and 'results' are read (the digests, or results
    themselves); {}: what the model alone says. A value of unknown unit is not in it, nor a dimensionless one
    ('1') or one of a mode shape."""
    if spec is None:
        return {}
    units = {name: unit for name, (unit, _temperature) in _unchanged(spec, summary).items() if unit}
    for output in spec.app.outputs if spec.app is not None else ():
        if output.kind == 'value' and output.unit:
            units[output.source] = output.unit
    units.update({derived.name: derived.unit.strip() for derived in spec.derived_values if derived.unit.strip()})
    return {name: unit for name, unit in units.items() if unit != '1'}


def derived_temperatures(spec, summary) -> set:
    """Names of the derived values that are an absolute temperature in K, unchanged by expression and operation: of a
    field with FieldInfo.temperature or of a result with 'temperature' (no rise, no difference)."""
    if spec is None:
        return set()
    units = derived_units(spec, summary)
    return {name for name, (_unit, temperature) in _unchanged(spec, summary).items()
            if temperature and units.get(name) == 'K'}


def _unchanged(spec, summary) -> dict:
    """{derived value: (unit, is a temperature)} of those that are a value of one field, result or derived curve, or the
    time or abscissa where one reaches a level."""
    found = {}
    fields = output_field_names(spec, get_registry()) if spec.derived_values else {}
    infos, scaled = {}, set()   # scaled: fields of a study that may leave a mode shape, scaled to no amplitude
    for physics, physics_type in known_physics(spec, get_registry()):
        scale = None if spec.study.type in _AMPLITUDE_STUDIES else mode_scale(physics.type)
        for info in (*physics_type.state_fields, *physics_type.output_fields):
            infos[physics.name, info.name] = info
            if scale is not None and scale.reference_of(info.name):
                scaled.add((physics.name, info.name))
    curves = {curve.name: curve.unit for curve in spec.derived_curves}
    points = {derived.name: derived.unit for derived in spec.run_values()}
    for derived in (*spec.run_values(), *spec.across_values()):
        expression = str(derived.expression).strip()
        if derived.over_time in PASSAGES:
            found[derived.name] = 's', False
            continue
        if derived.operation in PASSAGES:
            digest = (summary.get('results') or {}).get(derived.source) or {}
            found[derived.name] = _X_UNITS.get(digest.get('kind'), digest.get('x_unit')), False
            continue
        if derived.operation not in _SAME_UNIT_OPERATIONS:
            continue
        if not derived.source and expression in fields:
            digest = (summary.get('fields') or {}).get('.'.join(fields[expression])) or {}
            if not (digest.get('normalised') if 'unit' in digest else fields[expression] in scaled):
                info = infos[fields[expression]]
                found[derived.name] = digest.get('unit', info.unit), info.temperature
        elif derived.source == SWEEP_SOURCE:   # a value of one that every point has
            if expression in points:
                found[derived.name] = points[expression].strip() or found.get(expression, (None, False))[0], \
                    found.get(expression, (None, False))[1]
        elif derived.source in curves:
            if expression == derived.source:
                found[derived.name] = curves[derived.source], False
        elif derived.source:
            digest = (summary.get('results') or {}).get(derived.source) or {}
            found[derived.name] = _result_unit(digest, expression), bool(digest.get('temperature'))
    return {name: ('' if unit in (None, '1') else unit, temperature and unit == 'K')
            for name, (unit, temperature) in found.items()}


def _result_unit(digest, name):
    """Unit of the samples `name` of a result or of its summary digest, None when it has no such samples."""
    kind = digest.get('kind')
    if kind == 'timeseries' and name == 'values' or kind in ('flux_spectrum', 'far_field') and name == 'power':
        return digest.get('unit')
    if kind == 'xy' and 'series_units' in digest:
        return digest['series_units'].get(name)
    if kind == 'xy':
        series = (digest.get('series') or {}).get(name)
        return series.get('unit') if isinstance(series, dict) else None
    if kind == 'table' and name in (digest.get('columns') or ()):
        return dict(zip(digest['columns'], digest.get('units') or ())).get(name)
    return None
