"""Model feature 'sparameters' of the mode-port EM types (em_fdfd_ez / _hz, em_fdtd_ez / _hz, em_fdfd_bor,
em_fdtd_bor): the S-matrix column of the one mode_source over the named mode_monitor ports in the shared
core.sparameters format, with a Touchstone export when the matrix is complete; also the Touchstone export params the
EME ports S-parameter feature shares."""
from ...core.constants import TENSOR_MESH
from ...model.definition_helpers import EXPORT_CLASH_NOTE
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values

SPARAMETERS = 'sparameters'
DIRECTIONS = ('positive', 'negative')
_MODE_SOURCE, _MODE_MONITOR = 'mode_source', 'mode_monitor'

EXPORT_PARAMS = (
    Param('export', 'bool', True, label='Write a Touchstone file',
          tip='Writes the scattering parameters to a Touchstone (.sNp) file in the run folder when every column is '
              'known.',
          help="True: '<feature>.s<n>p' in the run directory (summary.json files.exports; "
               f'{EXPORT_CLASH_NOTE}) when every column of the S matrix is measured; else the result carries '
               'export_note instead (a port sweep: one run per excited port, joined by '
               'core.sparameters.merge_columns).'),
    Param('version', 'choice', '2.0', label='Touchstone version', choices=('1.0', '2.0'),
          visible_if=(('export', (True,)),),
          tip='Version of the Touchstone file format; 2.0 also records the number of ports and frequencies.',
          help="1.0 or 2.0; optical (power-normalised) data are written at the nominal reference 50 ohm, which a "
               'comment line states (never renormalise them).'),
    Param('data_format', 'choice', 'RI', label='Number format', choices=('RI', 'MA', 'DB'),
          choice_labels=(('RI', 'Real / imaginary'), ('MA', 'Magnitude / angle'), ('DB', 'dB / angle')),
          visible_if=(('export', (True,)),), tip='How the complex S parameters are written.',
          help='RI, MA (angle in deg) or DB (20 log10 |S|).'),
    Param('frequency_unit', 'choice', 'GHz', label='Frequency unit', choices=('Hz', 'kHz', 'MHz', 'GHz'),
          visible_if=(('export', (True,)),), tip='Unit of the frequency column of the file.',
          help='Frequency unit of the file (optical frequencies are written with 16 significant digits).'),
)
_PARAMS = (
    Param('ports', 'str', '', label='Ports',
          tip='The mode monitors that are the ports, each with the direction pointing out of the device, for '
              'example: input:negative, output:positive',
          help="Comma-separated '<mode_monitor feature>:<outward direction>' items (direction positive / negative: "
               'toward +axis / -axis of the monitor line normal, pointing away from the device); port i = item i, '
               "named by its monitor, mode = that monitor's mode_number, reference plane = its line. S_ij = a_out,i / "
               'a_inc,j with a_out,i the amplitude in the outward direction at monitor i.'),
    Param('source_port', 'str', '', label='Excited port',
          tip='The port that the mode source feeds. Its monitor sits between the source and the device edge so it '
              'measures the reflection.',
          help='Name of the port the single enabled mode_source excites (the column j measured); the source must '
               "launch opposite to that port's outward direction, with the same mode_number as its monitor."),
) + EXPORT_PARAMS
_DESCRIPTION = (
    'S-parameters of mode ports in the shared core.sparameters format (power-normalised mode amplitudes: |S_ij|^2 = '
    'power transfer, exp(+j omega t)). Each run measures the column of the excited port: S_ij = sqrt(fraction) '
    'exp(j phase) of mode_monitor i in its outward direction, relative to the incident mode of the one mode_source '
    "(the monitors' fraction_* / phase_*), so phases are referred to the source line and each monitor's mode profile "
    'phase rule, not de-embedded to the monitor planes. A full matrix is a port sweep: one run per excited port, '
    'joined by core.sparameters.merge_columns (api Results.sparameters gives each run\'s part). Result \'table\', one '
    'row per frequency (ascending; FDTD frequencies outside the source spectrum are dropped and counted in '
    "sparameter_source): frequency [Hz], S<i>_<j>_re / _im (NaN in unmeasured columns); arrays frequency, wavelength, "
    's_re / s_im (f, n, n); labels (port names), port_modes, reference_planes, normalization (power), references '
    '(nominal 50 ohm), measured_ports, phase_reference; export_file / export_text (complete matrices, export on: a '
    "one-port device) or export_note. Every monitor needs the same spectrum (FDTD: the same wavelength settings).")


def parse_ports(text) -> list:
    """[(name, outward direction)] of a ports text; ValueError naming the bad item."""
    items = []
    for raw in str(text).split(','):
        raw = raw.strip()
        if not raw:
            continue
        name, separator, direction = raw.rpartition(':')
        name, direction = name.strip(), direction.strip()
        if not separator or not name or direction not in DIRECTIONS:
            raise ValueError(f"port item {raw!r}: write '<mode_monitor>:positive' or '<mode_monitor>:negative'")
        items.append((name, direction))
    names = [name for name, _ in items]
    if not items or len(set(names)) != len(names):
        raise ValueError(f'ports {text!r}: give at least one port and each monitor once')
    return items


def _apply(ctx, solver, feature_spec, values, selection):
    return dict(values)   # the result reads the monitors' results


def _physics_name(session, solver) -> str:
    for name, item in session.physics.items():
        if item is solver:
            return name
    raise ValueError('sparameters: the physics of this feature is not in the session')


def _result(session, solver, values, feature_spec, options) -> dict:
    """sparameter_result of the excited column over the port monitors (_DESCRIPTION)."""
    import numpy as np

    from ...core.sparameters import mode_monitor_column, sparameter_result
    physics = _physics_name(session, solver)
    physics_spec = session.spec.physics_by_name(physics)
    ports = parse_ports(values['ports'])
    names = [name for name, _ in ports]
    if values['source_port'] not in names:
        raise ValueError(f"sparameters '{feature_spec.name}': source_port {values['source_port']!r} is not a port")
    results = [session.feature_result(physics, name) for name in names]
    frequency = np.asarray(results[0]['frequency'], dtype=np.float64)
    for name, result in zip(names, results):
        if not result.get('normalized'):
            raise ValueError(f"sparameters '{feature_spec.name}': mode_monitor '{name}' has no fractions (exactly one "
                             'enabled mode_source must drive the physics)')
        other = np.asarray(result['frequency'], dtype=np.float64)
        if other.shape != frequency.shape or not np.allclose(other, frequency, rtol=1e-12, atol=0.0):
            raise ValueError(f"sparameters '{feature_spec.name}': mode_monitor '{name}' has other frequencies than "
                             f"'{names[0]}' (give every port monitor the same spectrum settings)")
    planes = [f"mode_monitor {name} line {', '.join(physics_spec.feature(name).selection)}" for name in names]
    column = mode_monitor_column(
        frequency, [result['series'] for result in results], [direction for _, direction in ports],
        names.index(values['source_port']), names, [int(result['mode_number']) for result in results], planes,
        phase_reference='a / a_inc: each monitor amplitude against the incident mode of the mode_source at its own '
                        "line (not de-embedded); mode profiles phased by the monitor's profile rule",
        source=f'{physics_spec.type} {feature_spec.name}')
    return sparameter_result(column, feature_spec.name if values['export'] else None, version=values['version'],
                             data_format=values['data_format'], frequency_unit=values['frequency_unit'])


def _feature_values(vctx, physics_spec, feature):
    """Resolved params of another feature of the physics (None when they fail: reported by its own checks)."""
    try:
        feature_type = vctx.registry.physics_type(physics_spec.type).feature_type(feature.type)
        return resolve_values(feature_type.params, feature.params or {}, vctx.parameters)
    except (ValueError, KeyError, TypeError):
        return None


def _validate(vctx, physics_spec, feature_spec, values):
    """Twins of the result's refusals: ports text, monitors, one mode_source feeding source_port inward with its
    monitor's mode."""
    path = feature_path(physics_spec, feature_spec)
    try:
        ports = parse_ports(values['ports'])
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    enabled = {feature.name: feature for feature in physics_spec.features if feature.enabled}
    issues = []
    for name, _ in ports:
        if name not in enabled or enabled[name].type != _MODE_MONITOR:
            issues.append(Issue('error', path, f"port '{name}' is not an enabled mode_monitor of this physics"))
    sources = [feature for feature in enabled.values() if feature.type == _MODE_SOURCE]
    if len(sources) != 1:
        issues.append(Issue('error', path, f'S-parameters need exactly one enabled mode_source (found '
                                           f'{len(sources)}): its column is the one measured'))
    directions = dict(ports)
    if values['source_port'] not in directions:
        issues.append(Issue('error', path, f"source_port {values['source_port']!r} is not one of the ports "
                                           f"({', '.join(directions)})"))
    if issues:
        return issues
    source_values = _feature_values(vctx, physics_spec, sources[0])
    monitor_values = _feature_values(vctx, physics_spec, enabled[values['source_port']])
    if source_values is None or monitor_values is None:
        return issues
    if source_values.get('direction') == directions[values['source_port']]:
        issues.append(Issue('error', path, f"mode_source '{sources[0].name}' launches {source_values['direction']}, "
                                           f"the outward direction of port '{values['source_port']}': it must launch "
                                           'into the device (the opposite direction)'))
    if source_values.get('mode_number') != monitor_values.get('mode_number'):
        issues.append(Issue('error', path, f"mode_source '{sources[0].name}' launches mode "
                                           f"{source_values.get('mode_number')}, the monitor of port "
                                           f"'{values['source_port']}' measures mode "
                                           f"{monitor_values.get('mode_number')}: the excited port is one mode"))
    if len(ports) > 1 and values['export']:
        issues.append(Issue('info', path, 'one run measures one column: the Touchstone file needs every column (a port '
                                          'sweep joined by core.sparameters.merge_columns); this run writes none'))
    return issues


def sparameters_feature(grids=(TENSOR_MESH,)) -> FeatureType:
    """The 'sparameters' FeatureType of a mode-port EM type (its mode monitors run on `grids`)."""
    return FeatureType(SPARAMETERS, 'S-parameters', 'monitor', None, params=_PARAMS, result_kind='table',
                       description=_DESCRIPTION,
                       summary='Collects the transmission and reflection of the mode source into the mode monitors '
                               'as scattering parameters, and writes them to a Touchstone file when the matrix is '
                               'complete.',
                       apply=_apply, result=_result, validate=_validate, grids=tuple(grids))
