"""Model feature 'sparameters' of em_fdtd_3d: the ports of a port_sweep study (mode monitors and their outward
directions), its pulse, and the complete S matrix in the shared core.sparameters format with its Touchstone file. What
the 2D types share of it: em.definition_sparameters. The run side is port_sweep3d.PortSweep3D."""
from ...core.constants import C0
from ...core.memory_estimate import FLOAT32_BYTES, MemoryEstimate, host_lu_bytes
from ...model.definition_helpers import EXPORT_CLASH_NOTE
from ...model.schema import PORT_SWEEP_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from ..em.definition_sparameters import (EXPORT_PARAMS, PULSE_PARAMS, SOURCE_CELLS_PARAM, SPARAMETERS, _feature_values,
                                         beside_mirror_issue, closed_port_issue, competing_feature_issues, mirror_info,
                                         parse_ports, port_monitors, port_sweep_result, port_wavelength_issues,
                                         same_port_issue, source_room_issue)
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .definition_sources3d import (_FLOAT32_FIELDS, face_types, nearest_window_edge, port_cell_counts, range_edges,
                                   transverse_ranges, window_axes)
from .port_sweep3d import PortSweep3D, source_cell

_PARAMS = (
    Param('ports', 'str', '', label='Ports',
          tip='The mode monitors that are the ports, each with the direction pointing out of the device, for example: '
              'input:negative, output:positive. For a second mode of the same guide add a second monitor with that '
              'mode number at the same place.',
          help="Comma-separated '<mode_monitor feature>:<outward direction>' items (positive / negative: toward +axis "
               '/ -axis of the monitor normal, pointing away from the device); port i = item i, named by its monitor, '
               "mode = that monitor's mode_number, cross-section = its ranges, reference plane = its plane. Several "
               'modes of one guide = several monitors on one plane. Every monitor needs the same wavelengths.'),
    *PULSE_PARAMS,
    SOURCE_CELLS_PARAM,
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
    """port_sweep_result of the PortSweep3D (_DESCRIPTION); ValueError before the first finished excitation."""
    settings = resolve_values(_PARAMS, feature_spec.params or {}, session.parameters)
    return port_sweep_result(sweep, settings, feature_spec.name)


# ---- validation (CPU) ----
def _model_issues(vctx, physics_spec, feature_spec, path) -> list:
    """The study, then competing_feature_issues."""
    issues = []
    if vctx.study_type != PORT_SWEEP_STUDY:
        issues.append(Issue('error', path, f'the ports are excited one after the other by the {PORT_SWEEP_STUDY} study '
                                           f'only; this model has a {vctx.study_type} study: change the study or '
                                           'disable this feature'))
    return issues + competing_feature_issues(vctx, physics_spec, feature_spec, path)


def _mirror_issues(vctx, physics_spec, path, ports) -> list:
    """A mirrored model and ports whose plane does not reach the mirror: their images are excited along."""
    mirrors = [face for face, kind in face_types(physics_spec).items() if kind in MIRROR_TYPES_3D]
    if not mirrors:
        return []
    issues = [mirror_info(path, mirrors)]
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
        issues.append(beside_mirror_issue(vctx, path, beside, mirrors))
    return issues


def _placement_issues(vctx, physics_spec, path, ports, source_cells) -> list:
    """Distinct ports, room for each source, an absorbing face behind each port (needs the mesh)."""
    issues, faces = [], face_types(physics_spec)
    axes, seen = window_axes(vctx.mesh), {}
    for name, outward, values in ports:
        face = f"{values['normal']}_{'lo' if outward == 'negative' else 'hi'}"
        if faces[face] not in ('cpml', 'periodic'):   # periodic: an error of the monitor itself
            issues.append(closed_port_issue(vctx, path, name, face, faces[face]))
        if axes is None:
            continue
        axis_data = axes[AXES.index(values['normal'])]
        edges, first, last = axis_data
        if not edges[first] <= values['position'] <= edges[last + 1]:
            continue   # outside the domain: reported at the monitor
        edge = nearest_window_edge(axis_data, values['position'])
        if source_cell(edge, outward, (first, last + 1), source_cells) is None:
            issues.append(source_room_issue(path, name, outward, 'plane'))
        key = (values['normal'], edge, values['mode_number'],
               tuple(range_edges(axes[AXES.index(axis)], limits) for axis, limits in transverse_ranges(values).items()))
        if key in seen:
            issues.append(same_port_issue(path, seen[key], name, 'plane'))
        seen.setdefault(key, name)
    return issues


def _validate(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _model_issues(vctx, physics_spec, feature_spec, path)
    monitors, problems = port_monitors(physics_spec, values)
    issues += [Issue('error', path, problem) for problem in problems]
    ports = [(name, outward, _feature_values(vctx, physics_spec, monitor)) for name, outward, monitor in monitors]
    if any(monitor_values is None or any(limits is not None and len(limits) != 2
                                         for limits in transverse_ranges(monitor_values).values())
           for _, _, monitor_values in ports):
        return issues   # reported at the monitor
    issues += port_wavelength_issues(path, ports)
    issues += _mirror_issues(vctx, physics_spec, path, ports)
    return issues + _placement_issues(vctx, physics_spec, path, ports, values['source_cells'])


# ---- estimates (E8) ----
def _memory(values, n_selected_cells, mesh, context):
    """Per port the planes of its source (as mode_source); the mode solves run one at a time."""
    monitors, _ = port_monitors(context.physics_spec, values)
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
        host_items=(('cross-section mode solve (SuperLU factor)', host_lu_bytes(2 * max(cells), components=2)),))


SPARAMETER_FEATURE = FeatureType(
    SPARAMETERS, 'S-parameters (all ports)', 'source', None, params=_PARAMS, result_kind='table',
    description=_DESCRIPTION,
    summary='Excites every port (guide and mode) of the device in turn and collects the complete scattering matrix, '
            'also as a Touchstone file. Needs the Port sweep study.',
    apply=_apply, result=_result, validate=_validate, memory_estimate=_memory, memory_estimate_context=True,
    precisions=_FLOAT32_FIELDS)
