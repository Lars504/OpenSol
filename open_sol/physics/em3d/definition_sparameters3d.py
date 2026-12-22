"""Model feature 'sparameters' of em_fdtd_3d: the ports of a port_sweep study (mode monitors and their outward
directions), its pulse, and the complete S matrix in the shared core.sparameters format with its Touchstone file. The
run side is port_sweep3d.PortSweep3D."""
import numpy as np

from ...core.constants import C0
from ...core.memory_estimate import FLOAT32_BYTES, MemoryEstimate, host_lu_bytes
from ...model.definition_helpers import EXPORT_CLASH_NOTE
from ...model.schema import (PORT_SWEEP_STUDY, FeatureType, Issue, Param, feature_path, refusal_issue,
                             resolve_values)
from ..em.definition_common import _monitor_wavelengths
from ..em.definition_sparameters import EXPORT_PARAMS, SPARAMETERS, _feature_values, parse_ports
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .definition_sources3d import (_FLOAT32_FIELDS, face_types, nearest_window_edge, port_cell_counts, range_edges,
                                   transverse_ranges, window_axes)
from .port_sweep3d import DEFAULT_SOURCE_CELLS, PortSweep3D, source_cell

_MODE_MONITOR = 'mode_monitor'
_PARAMS = (
    Param('ports', 'str', '', label='Ports',
          tip='The mode monitors that are the ports, each with the direction pointing out of the device, for example: '
              'input:negative, output:positive. For a second mode of the same guide add a second monitor with that '
              'mode number at the same place.',
          help="Comma-separated '<mode_monitor feature>:<outward direction>' items (positive / negative: toward +axis "
               '/ -axis of the monitor normal, pointing away from the device); port i = item i, named by its monitor, '
               "mode = that monitor's mode_number, cross-section = its ranges, reference plane = its plane. Several "
               'modes of one guide = several monitors on one plane. Every monitor needs the same wavelengths.'),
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
    Param('source_cells', 'int', DEFAULT_SOURCE_CELLS, label='Source distance', unit='cells', min=1,
          tip='How many cells outside each monitor its source sits. The default suits nearly every model.',
          help='Cells between a port monitor and the interface of its source further out; fewer where the window edge '
               'is closer (at least 1, else an error). S does not depend on it in a straight guide.'),
    Param('export', 'bool', True, label='Write a Touchstone file',
          tip='Writes the complete matrix to a Touchstone (.sNp) file in the run folder.',
          help="True: '<feature>.s<n>p' in the run directory (summary.json files.exports; "
               f'{EXPORT_CLASH_NOTE}); a cancelled run has no complete matrix and carries export_note instead.'),
) + EXPORT_PARAMS[1:]
_DESCRIPTION = (
    'Complete S matrix of the mode ports of one device, measured by the port_sweep study (another study is an error): '
    'every port is excited in turn, by a source this feature makes itself on a plane just outside the port monitor '
    '(same mode, same cross-section, launched inward), so the model has no mode_source and no other source. S_ij = '
    'a_out,i / a_in,j in power-normalised mode amplitudes (|S_ij|^2 = power transfer, exp(+j omega t)). Both waves are '
    "read at the monitors: S = B A^-1 of all runs per wavelength, phases referred to each port's own monitor plane "
    '(transverse E of its mode; a straight guide gives exp(-j beta d) between two planes), independent of the source '
    'position and spectrum. The guide of a port must run straight along the axis from its monitor through the '
    'absorbing layer; the study start refuses a changing cross-section and two modes of equal beta. Several guides on '
    "one plane: give each monitor its transverse range. With mirror faces only modes of the mirror's parity exist. "
    "Result 'table', one row per frequency (ascending): frequency [Hz], S<i>_<j>_re / _im; arrays frequency, "
    'wavelength, s_re / s_im (f, n, n); labels, port_modes, reference_planes, normalization (power), references '
    '(nominal 50 ohm), measured_ports, phase_reference; checks: power_sum (f, n) = sum_i |S_ij|^2 (<= 1 for a passive '
    'device, the rest is radiated or absorbed), reciprocity_residual (f,) = max |S - S^T| / max |S|, '
    'termination_residual (f,) = largest incoming wave at a port not excited / the excited one, dropped_wavelengths '
    '(outside the pulse), excitation_steps / excitation_stop / excitation_energy_ratio per port; export_file / '
    'export_text or export_note.')


def _port_monitors(physics_spec, values) -> tuple:
    """([(name, outward, mode_monitor FeatureSpec)] of the ports text, [problem texts])."""
    try:
        ports = parse_ports(values['ports'])
    except ValueError as exc:
        return [], [str(exc)]
    monitors = {feature.name: feature for feature in physics_spec.features
                if feature.enabled and feature.type == _MODE_MONITOR}
    problems = [f"port '{name}' is not an enabled mode_monitor of this physics" for name, _ in ports
                if name not in monitors]
    return [(name, outward, monitors[name]) for name, outward in ports if name in monitors], problems


# ---- run ----
def _apply(ctx, solver, feature_spec, values, selection):
    if ctx.study_type != PORT_SWEEP_STUDY:
        raise ValueError(f"sparameters '{feature_spec.name}': only the {PORT_SWEEP_STUDY} study excites its ports one "
                         'at a time (another study would fire all of them together); use that study or disable the '
                         'feature')
    if solver.port_sweep is not None:
        raise ValueError(f"sparameters '{feature_spec.name}': one sparameters feature per physics")
    solver.port_sweep = PortSweep3D(solver, parse_ports(values['ports']), C0 / values['wavelength'],
                                    values['bandwidth'], values['source_cells'], feature_spec.name)
    return solver.port_sweep


def _result(session, solver, sweep, feature_spec, options) -> dict:
    """sparameter_result of the PortSweep3D with its checks (_DESCRIPTION); ValueError before the first finished
    excitation."""
    from ...core.sparameters import sparameter_result
    settings = resolve_values(_PARAMS, feature_spec.params or {}, session.parameters)
    sp, checks = sweep.sparameters()
    result = sparameter_result(sp, feature_spec.name if settings['export'] else None, version=settings['version'],
                               data_format=settings['data_format'], frequency_unit=settings['frequency_unit'])
    if 'export_note' in result:
        missing = [name for name, flag in zip(sp.ports, sp.measured) if not flag]
        result['export_note'] = (f"no Touchstone file: the excitation of {', '.join(missing)} did not run (the study "
                                 'was cancelled)')
    result.update(power_sum=checks['power_sum'], termination_residual=checks['termination_residual'],
                  dropped_wavelengths=C0 / checks['dropped'],
                  excitation_steps=[int(record['steps']) for record in sweep.pulse_records],
                  excitation_stop=[record['stop_reason'] for record in sweep.pulse_records],
                  excitation_energy_ratio=[float(record['final_energy_ratio']) for record in sweep.pulse_records])
    if checks['reciprocity_residual'] is not None:
        result['reciprocity_residual'] = checks['reciprocity_residual']
    return result


# ---- validation (CPU) ----
def _model_issues(vctx, physics_spec, feature_spec, path) -> list:
    """The study, a second sparameters feature, user sources and monitors that keep one excitation only."""
    issues = []
    if vctx.study_type != PORT_SWEEP_STUDY:
        issues.append(Issue('error', path, f'the ports are excited one after the other by the {PORT_SWEEP_STUDY} study '
                                           f'only; this model has a {vctx.study_type} study: change the study or '
                                           'disable this feature'))
    physics_type = vctx.registry.physics_type(physics_spec.type)
    others = []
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
        elif feature.type != _MODE_MONITOR and category in ('monitor', 'probe'):
            others.append(feature.name)
    if others:
        issues.append(Issue('info', path, f"{', '.join(others)}: records start over with every excitation, so the "
                                          'results show the last port of the list only'))
    return issues


def _mirror_issues(vctx, physics_spec, path, ports) -> list:
    """A mirrored model and ports whose plane does not reach the mirror: their images are excited along."""
    mirrors = [face for face, kind in face_types(physics_spec).items() if kind in MIRROR_TYPES_3D]
    if not mirrors:
        return []
    issues = [Issue('info', path, f"mirror faces {', '.join(mirrors)}: the matrix holds only modes of the mirrors' "
                                  'parity (mode numbers count those alone); conversion into the other parity cannot '
                                  'occur in the mirrored model')]
    axes = window_axes(vctx.mesh)
    if axes is None:
        return issues
    beside = []
    for name, _, values in ports:
        reached = set()
        for axis, limits in transverse_ranges(values).items():
            edges, first, last = axis_data = axes[AXES.index(axis)]
            low, high = range_edges(axis_data, limits)
            reached |= {f'{axis}_lo'} if low <= first else set()
            reached |= {f'{axis}_hi'} if high >= last + 1 else set()
        if not set(mirrors) <= reached:
            beside.append(name)
    if beside:
        issues.append(refusal_issue(
            vctx.spec, path, f"port(s) {', '.join(beside)} do not reach the mirror plane ({', '.join(mirrors)}): the "
            'mirrored model excites such a port together with its image, so its column is not that of one port (model '
            'the whole device)',
            'entries of these ports are those of the pair excited together: power sums and reciprocity between them '
            'and ports on the mirror plane do not hold'))
    return issues


def _placement_issues(vctx, physics_spec, path, ports, source_cells) -> list:
    """Distinct ports, room for each source, an absorbing face behind each port (needs the mesh)."""
    issues, faces = [], face_types(physics_spec)
    axes, seen = window_axes(vctx.mesh), {}
    for name, outward, values in ports:
        face = f"{values['normal']}_{'lo' if outward == 'negative' else 'hi'}"
        if faces[face] not in ('cpml', 'periodic'):   # periodic: an error of the monitor itself
            issues.append(refusal_issue(
                vctx.spec, path, f"port '{name}' points toward {face}, a {faces[face]} face: the guide behind a port "
                'must end in an absorbing layer (cpml)',
                'outgoing waves come back into the device; the matrix corrects for them, but the pulses decay slowly '
                'and errors grow'))
        if axes is None:
            continue
        axis_data = axes[AXES.index(values['normal'])]
        edges, first, last = axis_data
        if not edges[first] <= values['position'] <= edges[last + 1]:
            continue   # outside the domain: reported at the monitor
        edge = nearest_window_edge(axis_data, values['position'])
        if source_cell(edge, outward, (first, last + 1), source_cells) is None:
            issues.append(Issue('error', path, f"no room for the source outside port '{name}': its plane needs at "
                                               f"least two cells to the domain edge on the {outward} side; move the "
                                               'monitor inward'))
        key = (values['normal'], edge, values['mode_number'],
               tuple(range_edges(axes[AXES.index(axis)], limits) for axis, limits in transverse_ranges(values).items()))
        if key in seen:
            issues.append(Issue('error', path, f"ports '{seen[key]}' and '{name}' are the same mode on the same plane: "
                                               'a port is one mode of one guide, listed once'))
        seen.setdefault(key, name)
    return issues


def _validate(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _model_issues(vctx, physics_spec, feature_spec, path)
    monitors, problems = _port_monitors(physics_spec, values)
    issues += [Issue('error', path, problem) for problem in problems]
    ports = [(name, outward, _feature_values(vctx, physics_spec, monitor)) for name, outward, monitor in monitors]
    if any(monitor_values is None or any(limits is not None and len(limits) != 2
                                         for limits in transverse_ranges(monitor_values).values())
           for _, _, monitor_values in ports):
        return issues   # reported at the monitor
    if ports:
        first = _monitor_wavelengths(ports[0][2])
        for name, _, monitor_values in ports[1:]:
            other = _monitor_wavelengths(monitor_values)
            if other.shape != first.shape or not np.allclose(other, first, rtol=1e-12, atol=0.0):
                issues.append(Issue('error', path, f"port '{name}' has other wavelengths than '{ports[0][0]}': give "
                                                   'every port monitor the same range and number of wavelengths'))
    issues += _mirror_issues(vctx, physics_spec, path, ports)
    return issues + _placement_issues(vctx, physics_spec, path, ports, values['source_cells'])


# ---- estimates (E8) ----
def n_swept_ports(context) -> int:
    """Ports of the physics' enabled sparameters feature (0 without a readable one): excitations of a port sweep."""
    feature_type = context.registry.physics_type(context.physics_spec.type).feature_type(SPARAMETERS)
    for feature in context.physics_spec.features:
        if feature.enabled and feature.type == SPARAMETERS:
            try:
                return len(parse_ports((feature.params or {}).get('ports', feature_type.params[0].default)))
            except ValueError:   # reported by validate
                return 0
    return 0


def _memory(values, n_selected_cells, mesh, context):
    """Per port the planes of its source (as mode_source); the mode solves run one at a time."""
    monitors, _ = _port_monitors(context.physics_spec, values)
    cells = []
    for _, _, monitor in monitors:
        monitor_values = _feature_values(context, context.physics_spec, monitor)
        if monitor_values is not None:
            n_u, n_v = port_cell_counts(monitor_values, mesh)
            cells.append(n_u * n_v)
    if not cells:
        return MemoryEstimate()
    return MemoryEstimate.from_items(
        ((f'port source planes ({len(cells)} x 11 x float32)', 11 * FLOAT32_BYTES * sum(cells)),),
        build_extra=4 * FLOAT32_BYTES * max(cells),
        host_items=(('cross-section mode solve (SuperLU factor)', host_lu_bytes(2 * max(cells))),))


SPARAMETER_FEATURE = FeatureType(
    SPARAMETERS, 'S-parameters (all ports)', 'source', None, params=_PARAMS, result_kind='table',
    description=_DESCRIPTION,
    summary='Excites every port (guide and mode) of the device in turn and collects the complete scattering matrix, '
            'also as a Touchstone file. Needs the Port sweep study.',
    apply=_apply, result=_result, validate=_validate, memory_estimate=_memory, memory_estimate_context=True,
    precisions=_FLOAT32_FIELDS)
