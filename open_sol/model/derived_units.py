"""Units of the derived values, for tables, curves and the summary (no run reads them): `derived_units` and, of those
in kelvin, `derived_temperatures`, the ones that are a temperature itself and may be shown in degrees C."""
from .schema import get_registry, known_physics, output_field_names

_SAME_UNIT_OPERATIONS = ('mean', 'max', 'min', 'last', 'at', 'at_max', 'at_min')   # a value of what they reduce
UNIT_LENGTH = 24               # characters of a unit at most (DerivedValueSpec.unit)


def derived_units(spec, summary) -> dict:
    """{derived value: unit} where it is known: DerivedValueSpec.unit, an output of the app, or the unit of the field,
    result or derived curve whose value it is unchanged. summary: a run's summary.json content, of which 'fields' and
    'results' are read (the digests, or results themselves). A value of unknown unit is not in it."""
    if spec is None:
        return {}
    units = {name: unit for name, (unit, _temperature) in _unchanged(spec, summary).items() if unit}
    for output in spec.app.outputs if spec.app is not None else ():
        if output.kind == 'value' and output.unit:
            units[output.source] = output.unit
    units.update({derived.name: derived.unit.strip() for derived in spec.derived_values if derived.unit.strip()})
    return units


def derived_temperatures(spec, summary) -> set:
    """Names of the derived values that are an absolute temperature in K, unchanged by expression and operation: of a
    field with FieldInfo.temperature or of a result with 'temperature' (no rise, no difference)."""
    if spec is None:
        return set()
    units = derived_units(spec, summary)
    return {name for name, (_unit, temperature) in _unchanged(spec, summary).items()
            if temperature and units.get(name) == 'K'}


def _unchanged(spec, summary) -> dict:
    """{derived value: (unit, is a temperature)} of those that are a value of one field, result or derived curve."""
    found = {}
    fields = output_field_names(spec, get_registry()) if spec.derived_values else {}
    infos = {(physics.name, info.name): info for physics, physics_type in known_physics(spec, get_registry())
             for info in (*physics_type.state_fields, *physics_type.output_fields)}
    curves = {curve.name: curve.unit for curve in spec.derived_curves}
    for derived in spec.derived_values:
        expression = str(derived.expression).strip()
        if derived.operation not in _SAME_UNIT_OPERATIONS or derived.over_time not in ('', 'max', 'min'):
            continue
        if not derived.source and expression in fields:
            digest = (summary.get('fields') or {}).get('.'.join(fields[expression])) or {}
            if not digest.get('normalised'):
                info = infos[fields[expression]]
                found[derived.name] = digest.get('unit', info.unit), info.temperature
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
