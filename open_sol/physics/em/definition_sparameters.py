"""Model feature 'sparameters' of the mode-port EM types (em_fdfd_ez / _hz, em_fdtd_ez / _hz, em_fdfd_bor,
em_fdtd_bor): the S-matrix column of the one mode_source over the named mode_monitor ports, or (the 2D Cartesian types,
no source_port) the complete matrix of a port sweep (port_sweep2d), in the shared core.sparameters format with a
Touchstone export. Also what the em_fdtd_3d feature and the EME ports feature share of it."""
import math
from dataclasses import replace
from functools import partial

import numpy as np

from ...core.constants import C0, TENSOR_MESH
from ...model.definition_helpers import EXPORT_CLASH_NOTE
from ...model.schema import (FREQUENCY_DOMAIN_STUDY, PORT_SWEEP_STUDY, STATIONARY_STUDY, FeatureType, Issue, Param,
                             feature_path, refusal_issue, resolve_values)
from .definition_bloch import bloch_active_axes
from .definition_common import _monitor_wavelengths, _window_axes, raw_settings, state_arrays_read
from .definition_feature_validation import _line_cells, _outside_message, _selected_shapes, _shape_corners
from .port_sweep import DEFAULT_SOURCE_CELLS, SPARAMETERS, PortSweep, source_cell, sweeps_all_ports
from .port_sweep2d import HarmonicPortSweep, PulsedPortSweep2D
from .solvers.harmonic_shell import harmonic_state_names

DIRECTIONS = ('positive', 'negative')
MODE_MONITOR = 'mode_monitor'
_MODE_SOURCE = 'mode_source'
_MIRRORS = ('symmetric', 'antisymmetric')
# how a type runs all its ports (sparameters_feature): a pulse each (port_sweep study) or a right-hand side each
PULSE_SWEEP, HARMONIC_SWEEP = 'pulse', 'harmonic'
_SWEEP_STUDIES = {PULSE_SWEEP: (PORT_SWEEP_STUDY,), HARMONIC_SWEEP: (FREQUENCY_DOMAIN_STUDY, STATIONARY_STUDY)}
_NONLINEAR_MEDIA = ('nonlinear_medium', 'gain_medium')

EXPORT_PARAMS = (
    Param('export', 'bool', True, label='Write a Touchstone file',
          tip='Writes the scattering parameters to a Touchstone (.sNp) file in the run folder when every column is '
              'known.',
          help="True: '<feature>.s<n>p' in the run directory (summary.json files.exports; "
               f'{EXPORT_CLASH_NOTE}) when every column of the S matrix is measured; else the result carries '
               'export_note instead (columns of separate runs: core.sparameters.merge_columns).'),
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
_COLUMN_PARAMS = (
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
)
_ALL_PORTS = (('source_port', ('',)),)
_SWEPT_SOURCE_PORT = Param(
    'source_port', 'str', '', label='Excited port',
    tip='Leave empty to excite every port in turn and get the complete matrix; the sources are then made for you. Or '
        'name the one port that your own mode source feeds.',
    help="'' (default): every port in turn, by sources this feature makes just outside the port monitors (the model "
         'has no source of its own). A name: only the column of the port the single enabled mode_source excites; its '
         "monitor sits between the source and the device, the source launches opposite to that port's outward "
         'direction with the same mode_number.')
SOURCE_CELLS_PARAM = Param(
    'source_cells', 'int', DEFAULT_SOURCE_CELLS, label='Source distance', unit='cells', min=1,
    tip='How many cells outside each monitor its source sits. The default suits nearly every model.',
    help='Cells between a port monitor and the interface of its source further out; fewer where the window edge '
         'is closer (at least 1, else an error). S does not depend on it in a straight guide.')
PULSE_PARAMS = (
    Param('waveform', 'choice', 'gaussian', label='Waveform', choices=('gaussian',),
          choice_labels=(('gaussian', 'Gaussian pulse'),),
          tip='Every port is excited by one short pulse, which gives all wavelengths at once.',
          help='gaussian (sin carrier, gaussian envelope), the same pulse of 1 W modal peak power at every port.'),
    Param('wavelength', 'float', 1.55e-6, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          tip='Centre wavelength of the pulses, entered in metres (1.55e-6 for 1550 nm); use the middle of the monitor '
              'range.',
          help='Vacuum carrier wavelength of the port sources; the launched mode is exact there and leaks a little '
               'elsewhere, which does not enter S (both waves are measured at the monitors).'),
    Param('bandwidth', 'float', 0.2, label='Relative bandwidth', unit='1', min=0.0, min_exclusive=True,
          tip='Spectral width of the pulses as a fraction of the centre frequency; it must cover the monitor range.',
          help='Spectral width / f0. Wavelengths where the pulse carries less than 1e-6 of its peak power are dropped '
               'from every column.'),
)
_PULSE_PARAMS_2D = tuple(replace(param, visible_if=_ALL_PORTS, help=param.help.replace('1 W modal', '1 W/m modal'))
                         for param in PULSE_PARAMS)
_PARAMS = {
    None: _COLUMN_PARAMS + EXPORT_PARAMS,
    PULSE_SWEEP: (_COLUMN_PARAMS[0], _SWEPT_SOURCE_PORT, *_PULSE_PARAMS_2D,
                  replace(SOURCE_CELLS_PARAM, visible_if=_ALL_PORTS), *EXPORT_PARAMS),
    HARMONIC_SWEEP: (_COLUMN_PARAMS[0], _SWEPT_SOURCE_PORT, replace(SOURCE_CELLS_PARAM, visible_if=_ALL_PORTS),
                     *EXPORT_PARAMS),
}
_FORMAT_TEXT = ('S-parameters of mode ports in the shared core.sparameters format (power-normalised mode amplitudes: '
                '|S_ij|^2 = power transfer, exp(+j omega t)). ')
_COLUMN_TEXT = (
    'Each run measures the column of the excited port: S_ij = sqrt(fraction) '
    'exp(j phase) of mode_monitor i in its outward direction, relative to the incident mode of the one mode_source '
    "(the monitors' fraction_* / phase_*), so phases are referred to the source line and each monitor's mode profile "
    'phase rule, not de-embedded to the monitor planes; columns of several runs join by core.sparameters.merge_columns '
    "(api Results.sparameters gives each run's part). ")
_SWEEP_TEXT = (
    "Without a source_port: the complete S matrix, {how}. This feature makes the port sources itself just outside the "
    'port monitors (same mode, same line, launched inward), so the model has no mode_source and no other source. S_ij '
    '= a_out,i / a_in,j: both waves are read at the monitors, S = B A^-1 of all excitations per wavelength, phases '
    "referred to each port's own monitor line (centre of its line cells; transverse E of its mode; a straight guide "
    'gives exp(-j beta d) between two lines), independent of the source position. Two modes of one guide are two '
    "monitors on one line. The guide of a port must run straight along the axis from its monitor through the absorbing "
    'layer; a changing cross-section and two modes of equal beta are refused. With mirror faces only modes of the '
    "mirror's parity exist. Other monitors, probes and field plots show the last port. Checks in the result: power_sum "
    '(f, n) = sum_i |S_ij|^2 (<= 1 for a passive device, the rest is radiated or absorbed), reciprocity_residual (f,) '
    '= max |S - S^T| / max |S|, termination_residual (f,) = largest incoming wave at a port not excited / the excited '
    'one{checks}. With a source_port: one column. ')
_SWEEP_HOW = {
    PULSE_SWEEP: ('measured by the port_sweep study (another study is an error): one pulse per port on one build, so '
                  'the run time grows with the number of ports and one run gives every wavelength',
                  ', dropped_wavelengths (outside the pulse), excitation_steps / excitation_stop / '
                  'excitation_energy_ratio per port'),
    HARMONIC_SWEEP: ("solved by the frequency_domain study at each of its wavelengths, or by a stationary study at the "
                     "physics' wavelength (another study is an error): each wavelength is assembled and factorised "
                     'once and every port is one more solve on that factor, so more ports cost little time and no '
                     'memory',
                     ''),
}
_RESULT_TEXT = (
    "Result 'table', one row per frequency (ascending; FDTD frequencies outside the source spectrum are dropped and "
    'counted in '
    "sparameter_source): frequency [Hz], S<i>_<j>_re / _im (NaN in unmeasured columns); arrays frequency, wavelength, "
    's_re / s_im (f, n, n); labels (port names), port_modes, reference_planes, normalization (power), references '
    '(nominal 50 ohm), measured_ports, phase_reference; export_file / export_text (complete matrices, export on: a '
    "one-port device, a port sweep) or export_note. Every monitor needs the same spectrum (FDTD: the same wavelength "
    'settings).')


def _description(sweep) -> str:
    """FeatureType description of a type whose ports run by `sweep` (None: one column per run only)."""
    if sweep is None:
        return _FORMAT_TEXT + _COLUMN_TEXT + _RESULT_TEXT
    how, checks = _SWEEP_HOW[sweep]
    return _FORMAT_TEXT + _SWEEP_TEXT.format(how=how, checks=checks) + _COLUMN_TEXT + _RESULT_TEXT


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


# ---- shared by every port sweep (2D and em_fdtd_3d) ----
def port_monitors(physics_spec, values) -> tuple:
    """([(name, outward, mode_monitor FeatureSpec)] of the ports text, [problem texts])."""
    try:
        ports = parse_ports(values['ports'])
    except ValueError as exc:
        return [], [str(exc)]
    monitors = {feature.name: feature for feature in physics_spec.features
                if feature.enabled and feature.type == MODE_MONITOR}
    problems = [f"port '{name}' is not an enabled mode_monitor of this physics" for name, _ in ports
                if name not in monitors]
    return [(name, outward, monitors[name]) for name, outward in ports if name in monitors], problems


def n_swept_ports(context) -> int:
    """Ports of the physics' enabled sparameters feature that excites them all (0 without a readable one):
    excitations of a port sweep."""
    for feature in context.physics_spec.features:
        if sweeps_all_ports(feature):
            try:
                return len(parse_ports((feature.params or {}).get('ports', '')))
            except ValueError:   # reported by validate
                return 0
    return 0


def port_sweep_study_issues(vctx, physics_spec, path) -> list:
    """A port_sweep study solving this physics without an enabled sparameters feature (nothing to excite)."""
    if vctx.study_type != PORT_SWEEP_STUDY or not vctx.spec.study.solves(physics_spec.name) or any(
            feature.enabled and feature.type == SPARAMETERS for feature in physics_spec.features):
        return []
    return [Issue('error', path, f"the {PORT_SWEEP_STUDY} study excites the ports of an 'sparameters' feature: add one "
                                 'to this physics, with a mode_monitor per port')]


def competing_feature_issues(vctx, physics_spec, feature_spec, path) -> list:
    """A second sparameters feature, user sources and monitors that keep one excitation only."""
    issues, others = [], []
    physics_type = vctx.registry.physics_type(physics_spec.type)
    for feature in physics_spec.features:
        if not feature.enabled or feature is feature_spec or feature.name == feature_spec.name:
            continue
        try:
            category = physics_type.feature_type(feature.type).category
        except KeyError:   # reported at the feature
            continue
        if feature.type == SPARAMETERS:
            issues.append(Issue('error', path, f"'{feature.name}' is a second enabled sparameters feature: one per "
                                               'physics (it names every port)'))
        elif category == 'source':
            issues.append(Issue('error', path, f"source '{feature.name}' would fire during every excitation and add to "
                                               'each column: disable it (this feature makes the port sources)'))
        elif feature.type != MODE_MONITOR and category in ('monitor', 'probe'):
            others.append(feature.name)
    if others:
        issues.append(Issue('info', path, f"{', '.join(others)}: records start over with every excitation, so the "
                                          'results show the last port of the list only'))
    return issues


def port_wavelength_issues(path, ports) -> list:
    """Ports [(name, outward, mode_monitor values)] whose wavelengths differ from the first one's."""
    issues, first = [], _monitor_wavelengths(ports[0][2]) if ports else None
    for name, _, values in ports[1:]:
        other = _monitor_wavelengths(values)
        if other.shape != first.shape or not np.allclose(other, first, rtol=1e-12, atol=0.0):
            issues.append(Issue('error', path, f"port '{name}' has other wavelengths than '{ports[0][0]}': give "
                                               'every port monitor the same range and number of wavelengths'))
    return issues


def mirror_info(path, mirrors) -> Issue:
    return Issue('info', path, f"mirror faces {', '.join(mirrors)}: the matrix holds only modes of the mirrors' "
                               'parity (mode numbers count those alone); conversion into the other parity cannot '
                               'occur in the mirrored model')


def beside_mirror_issue(vctx, path, names, mirrors) -> Issue:
    """Refusal of ports that do not reach every mirror (their images are excited along)."""
    return refusal_issue(
        vctx.spec, path, f"port(s) {', '.join(names)} do not reach the mirror plane ({', '.join(mirrors)}): the "
        'mirrored model excites such a port together with its image, so its column is not that of one port (model '
        'the whole device)',
        'entries of these ports are those of the pair excited together: power sums and reciprocity between them '
        'and ports on the mirror plane do not hold')


def closed_port_issue(vctx, path, name, face, kind) -> Issue:
    """Refusal of a port whose guide runs into the face `face` of kind `kind`, no absorbing layer."""
    return refusal_issue(
        vctx.spec, path, f"port '{name}' points toward {face}, a {kind} face: the guide behind a port "
        'must end in an absorbing layer (cpml)',
        'outgoing waves come back into the device; the matrix corrects for them, but the pulses decay slowly '
        'and errors grow')


def source_room_issue(path, name, outward, plane_word) -> Issue:
    return Issue('error', path, f"no room for the source outside port '{name}': its {plane_word} needs at "
                                f"least two cells to the domain edge on the {outward} side; move the "
                                'monitor inward')


def same_port_issue(path, first, second, plane_word) -> Issue:
    return Issue('error', path, f"ports '{first}' and '{second}' are the same mode on the same {plane_word}: "
                                'a port is one mode of one guide, listed once')


def port_sweep_result(sweep, settings, name) -> dict:
    """sparameter_result of a port_sweep.PortSweep with its checks; settings = the feature's resolved params;
    ValueError before the first finished excitation."""
    from ...core.sparameters import sparameter_result
    sp, checks = sweep.sparameters()
    result = sparameter_result(sp, name if settings['export'] else None, version=settings['version'],
                               data_format=settings['data_format'], frequency_unit=settings['frequency_unit'])
    if 'export_note' in result:
        missing = [port for port, flag in zip(sp.ports, sp.measured) if not flag]
        result['export_note'] = (f"no Touchstone file: the excitation of {', '.join(missing)} did not run (the study "
                                 'was cancelled)')
    result.update(power_sum=checks['power_sum'], termination_residual=checks['termination_residual'])
    if sweep.pulse_records is not None:
        result.update(dropped_wavelengths=C0 / checks['dropped'],
                      excitation_steps=[int(record['steps']) for record in sweep.pulse_records],
                      excitation_stop=[record['stop_reason'] for record in sweep.pulse_records],
                      excitation_energy_ratio=[float(record['final_energy_ratio']) for record in sweep.pulse_records])
    if checks['reciprocity_residual'] is not None:
        result['reciprocity_residual'] = checks['reciprocity_residual']
    return result


def pulse_totals_estimate(estimate, context):
    """A per-step estimate as totals over the pulses of a port_sweep study, one per port (each a guess below
    max_duration, as the harmonic FDTD pulse of model.time_estimate); unchanged in another study."""
    max_duration = context.count('max_duration')
    if context.study.type != PORT_SWEEP_STUDY or not max_duration or not math.isfinite(estimate.dt_limit):
        return estimate
    from ...model.time_estimate import HARMONIC_PULSE_FRACTION_GUESS
    limit = max(n_swept_ports(context), 1) * max_duration / estimate.dt_limit
    return estimate.with_steps(HARMONIC_PULSE_FRACTION_GUESS * limit, 'guess', steps_limit=limit)


# ---- 2D run ----
def _solution_readers(spec, registry, physics_spec) -> list:
    """What reads the solution of an FDFD physics back into the model: enabled couplings out of it, material values of
    its fields."""
    readers = [f"coupling '{coupling.name}'" for coupling in spec.couplings
               if coupling.enabled and coupling.source == physics_spec.name]
    fields = state_arrays_read(spec, registry, physics_spec.name,
                               harmonic_state_names(physics_spec.type.rpartition('_')[2]))
    return readers + [f"the model's use of {field}" for field in sorted(fields)]


_READERS_TEXT = (' the solution of this physics, which holds one excited port at a time: a matrix is the linear '
                 'response of fixed materials')


def _apply(ctx, solver, feature_spec, values, selection, sweep):
    if sweep is None or values['source_port'].strip():
        if ctx.study_type == PORT_SWEEP_STUDY:
            raise ValueError(f"sparameters '{feature_spec.name}': the {PORT_SWEEP_STUDY} study excites every port: "
                             f"leave source_port empty (got {values['source_port']!r})")
        return dict(values)   # the result reads the monitors' results
    studies = _SWEEP_STUDIES[sweep]
    if ctx.study_type not in studies:
        raise ValueError(f"sparameters '{feature_spec.name}': only the {' / '.join(studies)} study excites the ports "
                         'one at a time; use it, or name the source_port of your own mode_source')
    if solver.port_sweep is not None:
        raise ValueError(f"sparameters '{feature_spec.name}': one sparameters feature per physics")
    ports = parse_ports(values['ports'])
    if sweep == PULSE_SWEEP:
        solver.port_sweep = PulsedPortSweep2D(solver, ports, C0 / values['wavelength'], values['bandwidth'],
                                              values['source_cells'], feature_spec.name)
        return solver.port_sweep
    physics_spec = next(physics for physics in ctx.spec.physics
                        if any(feature is feature_spec for feature in physics.features))
    readers = _solution_readers(ctx.spec, ctx.registry, physics_spec)
    if readers:
        raise ValueError(f"sparameters '{feature_spec.name}': {', '.join(readers)} read(s){_READERS_TEXT}")
    solver.port_sweep = HarmonicPortSweep(solver, ports, values['source_cells'], feature_spec.name)
    return solver.port_sweep


def _physics_name(session, solver) -> str:
    for name, item in session.physics.items():
        if item is solver:
            return name
    raise ValueError('sparameters: the physics of this feature is not in the session')


def _result(session, solver, values, feature_spec, options, params) -> dict:
    """sparameter_result of the port sweep, or of the excited column over the port monitors (_description)."""
    if isinstance(values, PortSweep):
        return port_sweep_result(values, resolve_values(params, feature_spec.params or {}, session.parameters),
                                 feature_spec.name)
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


def _sweep_ports(vctx, physics_spec, monitors) -> list:
    """[(name, outward, monitor values, (normal axis, line cell, span cells) | None)] of the port monitors that resolve;
    the line None without a mesh or for a line reported at its monitor."""
    ports, size = [], vctx.domain_size
    for name, outward, monitor in monitors:
        values = _feature_values(vctx, physics_spec, monitor)
        if values is None:   # reported at the monitor
            continue
        shapes, line = _selected_shapes(vctx, monitor, 'line'), None
        if (len(shapes) == 1 and size is not None and vctx.mesh is not None and vctx.mesh.kind == TENSOR_MESH
                and _outside_message(_shape_corners(shapes[0]), size) is None):
            line = _line_cells(vctx.mesh, shapes[0].values, size)
        ports.append((name, outward, values, line))
    return ports


def _sweep_line_issues(vctx, physics_spec, path, ports, source_cells) -> list:
    """Mirrors, the face behind each port, room for its source, distinct ports (needs the mesh)."""
    physics_type = vctx.registry.physics_type(physics_spec.type)
    settings = vctx.values(physics_type.settings, raw_settings(physics_spec))
    if settings is None:   # reported at the settings
        return []
    issues, beside, seen = [], [], {}
    mirrors = [face for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi') if settings[f'bc_{face}'] in _MIRRORS]
    if mirrors:
        issues.append(mirror_info(path, mirrors))
    if bloch_active_axes(settings):
        issues.append(Issue('info', path, 'with Bloch k != 0 every period image of a port is excited along with the '
                                          'Bloch phase: the matrix is that of the periodic array at this k, and '
                                          'reciprocity reads S(k) = S(-k)^T instead of S = S^T'))
    for name, outward, values, line in ports:
        if line is None:
            continue
        normal, cell, span = line
        along = 'y' if normal == 'x' else 'x'
        axes = dict(zip('xy', _window_axes(vctx.mesh)))
        face = f"{normal}_{'lo' if outward == 'negative' else 'hi'}"
        kind = settings[f'bc_{face}']
        if kind == 'periodic':
            issues.append(Issue('error', path, f"port '{name}' is normal to the periodic axis {normal}: its guide has "
                                               'no end to feed; put cpml faces there'))
            continue
        if kind != 'cpml':
            issues.append(closed_port_issue(vctx, path, name, face, kind))
        _, _, first, last = axes[normal]
        edge = cell if outward == 'negative' else cell + 1   # as port_sweep2d._source_line
        if source_cell(edge, outward, (first, last + 1), source_cells) is None:
            issues.append(source_room_issue(path, name, outward, 'line'))
        reached = {f'{along}_lo'} if span[0] <= axes[along][2] else set()
        reached |= {f'{along}_hi'} if span[1] >= axes[along][3] + 1 else set()
        if not set(mirrors) <= reached:
            beside.append(name)
        key = (normal, cell, span, values['mode_number'])
        if key in seen:
            issues.append(same_port_issue(path, seen[key], name, 'line'))
        seen.setdefault(key, name)
    if beside:
        issues.append(beside_mirror_issue(vctx, path, beside, mirrors))
    return issues


def _validate_sweep(vctx, physics_spec, feature_spec, values, sweep) -> list:
    """The port sweep of a 2D type: study, ports, competing features, media, readers of the solution, lines."""
    path, issues = feature_path(physics_spec, feature_spec), []
    studies = _SWEEP_STUDIES[sweep]
    if vctx.study_type not in studies:
        issues.append(Issue('error', path, f"without a source_port every port is excited in turn, by the "
                                           f"{' / '.join(studies)} study only; this model has a {vctx.study_type} "
                                           'study: change the study, or name the source_port your own mode_source '
                                           'feeds'))
    issues += competing_feature_issues(vctx, physics_spec, feature_spec, path)
    monitors, problems = port_monitors(physics_spec, values)
    issues += [Issue('error', path, problem) for problem in problems]
    ports = _sweep_ports(vctx, physics_spec, monitors)
    if sweep == PULSE_SWEEP:
        issues += port_wavelength_issues(path, [port[:3] for port in ports])
        media = [feature.name for feature in physics_spec.features
                 if feature.enabled and feature.type in _NONLINEAR_MEDIA]
        if media:
            issues.append(Issue('error', path, f"{', '.join(media)}: an S matrix describes a linear passive device; "
                                               'the response of a nonlinear or gain medium depends on the pulse '
                                               '(disable it)'))
    else:
        readers = _solution_readers(vctx.spec, vctx.registry, physics_spec)
        if readers:
            issues.append(Issue('error', path, f"{', '.join(readers)} read(s){_READERS_TEXT}"))
    return issues + _sweep_line_issues(vctx, physics_spec, path, ports, values['source_cells'])


def _validate(vctx, physics_spec, feature_spec, values, sweep):
    """Twins of the result's refusals: ports text, monitors, one mode_source feeding source_port inward with its
    monitor's mode; without a source_port _validate_sweep."""
    if sweep is not None and not values['source_port'].strip():
        return _validate_sweep(vctx, physics_spec, feature_spec, values, sweep)
    path = feature_path(physics_spec, feature_spec)
    if vctx.study_type == PORT_SWEEP_STUDY:
        return [Issue('error', path, f'the {PORT_SWEEP_STUDY} study excites every port in turn'
                                     + (': leave source_port empty' if sweep == PULSE_SWEEP else
                                        ', which this physics type does not do there'))]
    try:
        ports = parse_ports(values['ports'])
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    enabled = {feature.name: feature for feature in physics_spec.features if feature.enabled}
    issues = []
    for name, _ in ports:
        if name not in enabled or enabled[name].type != MODE_MONITOR:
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
        remedy = ('leave source_port empty for all of them in one study' if sweep is not None else
                  'one run per port, joined by core.sparameters.merge_columns')
        issues.append(Issue('info', path, 'one run measures one column: the Touchstone file needs every column '
                                          f'({remedy}); this run writes none'))
    return issues


def sparameters_feature(grids=(TENSOR_MESH,), sweep=None) -> FeatureType:
    """The 'sparameters' FeatureType of a mode-port EM type (its mode monitors run on `grids`); sweep: how it runs all
    ports without a source_port (PULSE_SWEEP, HARMONIC_SWEEP), None = one column of the user's mode_source only."""
    params = _PARAMS[sweep]
    summary = ('Collects the transmission and reflection of the mode source into the mode monitors as scattering '
               'parameters, and writes them to a Touchstone file when the matrix is complete.' if sweep is None else
               'Excites every port (guide and mode) of the device in turn and collects the complete scattering matrix, '
               'also as a Touchstone file; or only the column of your own mode source.')
    return FeatureType(SPARAMETERS, 'S-parameters', 'monitor', None, params=params, result_kind='table',
                       description=_description(sweep), summary=summary, apply=partial(_apply, sweep=sweep),
                       result=partial(_result, params=params), validate=partial(_validate, sweep=sweep),
                       grids=tuple(grids))
