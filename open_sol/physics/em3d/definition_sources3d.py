"""Model features of em_fdtd_3d for plane waves, mode ports and far fields (B2 part 2): params, apply, results,
validation and memory estimates, plus the mesh placement checks definition.py shares; it appends SOURCE_FEATURES."""
import math

import numpy as np

from ...core.constants import FACES_3D
from ...core.domain import containing_cell
from ...core.memory_estimate import COMPLEX64_BYTES, COMPLEX128_BYTES, FLOAT32_BYTES, MemoryEstimate, host_lu_bytes
from ...core.mirror import MIRROR_SIGNS, plane_wave_mirror_issue
from ...model.definition_helpers import wavelength_range_issues
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values, solver_backend
from ..em.cross_section_modes import size_issue_for
from ..em.definition_common import (_monitor_wavelengths, object_result, single_object, source_time_kwargs,
                                    spectral_params, waveform_params)
from ...solvers.sparse_direct import scipy_available
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .definition_layered_far_field3d import (EXTENDED_VISIBLE, EXTERIOR_RESULT_TEXT, EXTERIOR_TEXT,
                                            exterior_from_values, exterior_issues, exterior_params)
from .layered_near_to_far3d import LayeredNearToFar3D, layered_far_field_result_3d, mirror_gap_text
from .mode_ports3d import MODE_DIRECTIONS, mode_monitor_result_3d, mode_source_result_3d
from .near_to_far3d import CUT_PLANES, FAR_FIELD_QUANTITY, far_field_result_3d
from .tfsf3d import PLANE_WAVE_DIRECTIONS

_EDGE_TOLERANCE = 1e-9   # relative to the domain size: a coordinate this close to an edge lies on it
# stepper precisions of the TFSF / mode-port features: their kernels add float32 corrections in physical units
_FLOAT32_FIELDS = ('single',)
_CUT_MARGIN_CELLS = 1   # cells a cut side of a mode port keeps beyond its edge (mode_ports3d.port_span)
# label part of the complex64 device blocks of spectrum_precision mixed (spectra_memory; definition._time_estimate
# prices their folds from these memory items)
SPECTRUM_BLOCK_ITEM = 'spectrum blocks'

# ---- params ----
_PLANE_WAVE_PARAMS = (
    Param('direction', 'choice', '+z', label='Direction', choices=PLANE_WAVE_DIRECTIONS,
          choice_labels=tuple((name, f'Toward {name}') for name in PLANE_WAVE_DIRECTIONS),
          tip='Direction in which the plane wave travels.',
          help='Along one axis (normal incidence on the box faces); not along a periodic axis.'),
    Param('polarization', 'choice', 'x', label='Electric field direction', choices=AXES,
          choice_labels=(('x', 'Along x'), ('y', 'Along y'), ('z', 'Along z')),
          tip='Direction of the electric field of the wave. It must be across the direction of travel.',
          help='Axis of the incident E (linear), perpendicular to the propagation axis; H = k x E / eta along the '
               'third axis.'),
    *waveform_params(),
    Param('amplitude', 'float', 1.0, label='Amplitude', unit='V/m',
          tip='Peak electric field of the incident wave. Fields scale linearly with it; 1 is typical.',
          help='Peak incident E of the envelope in the background medium (exact at the centre wavelength, where the 1D '
               'incident line is calibrated); cw intensity amplitude^2 / (2 eta), eta = eta0 sqrt(mu_r / eps_r) of '
               'the background.'),
)

_NORMAL_PARAM = Param('normal', 'choice', 'z', label='Propagation axis', choices=AXES,
                      choice_labels=(('x', 'Along x'), ('y', 'Along y'), ('z', 'Along z')),
                      tip='Axis along which the guide runs; the port plane is perpendicular to it.',
                      help='Normal of the port plane (the waveguide axis); the plane spans the whole grid '
                           'cross-section (PML included) unless range_x / range_y / range_z cut it, and must cut a '
                           'straight guide.')
_POSITION_PARAM = Param('position', 'float', 0.0, label='Plane position', unit='m',
                        tip='Coordinate of the port plane along its axis, from the lower domain edge.',
                        help='Plane coordinate along the normal: a source takes the containing cell (its first '
                             'total-field layer), a monitor the nearest cell edge.')
# optional transverse part of a port plane (one guide of several on it): three axes, the normal's own hidden
TRANSVERSE_RANGE_PARAMS = tuple(
    Param(f'range_{axis}', 'float_list', None, label=f'Extent along {axis}', unit='m', optional=True,
          visible_if=(('normal', tuple(other for other in AXES if other != axis)),),
          tip=f'Start and end of the port plane along {axis}. Leave empty for the whole cross-section; give it when '
              'several guides cross the plane, so that the port sees only its own guide.',
          help=f'[start, stop] [m] along {axis} (each at its nearest cell edge; null: the whole cross-section): the '
               'mode is solved, launched and measured on this part of the plane only. A cut side is a natural end of '
               'the mode solve: the mode must have decayed there (the build warns above 1 % of the peak E) and '
               'neighbouring guides must lie outside. Ignored along the normal.')
    for axis in AXES)
_MODE_NUMBER_HELP = ('Mode rank in descending Re(beta^2) of the cross-section solve: 1 = fundamental; near-degenerate '
                     'pairs of symmetric guides (square cores, fibres) come back as arbitrary mixtures: make the '
                     'cross-section asymmetric to select one.')
_MODE_SOURCE_PARAMS = (
    _NORMAL_PARAM,
    _POSITION_PARAM,
    Param('mode_number', 'int', 1, label='Mode number', min=1,
          tip='Which guided mode to launch: 1 is the fundamental, most strongly guided mode, 2 the next, and so on.',
          help=f'{_MODE_NUMBER_HELP} The result table lists the first max(mode_number + 2, 4) modes.'),
    Param('direction', 'choice', 'positive', label='Direction', choices=MODE_DIRECTIONS,
          choice_labels=(('positive', 'Toward + along the axis'), ('negative', 'Toward - along the axis')),
          tip='Direction in which the mode travels away from the plane. Practically nothing goes the other way.',
          help='positive launches toward +normal, negative toward -normal; one-sided at the source wavelength.'),
    Param('waveform', 'choice', 'gaussian', label='Waveform', choices=('gaussian', 'cw'),
          choice_labels=(('gaussian', 'Gaussian pulse'), ('cw', 'Continuous wave')),
          tip='Time shape of the source: a short pulse for spectra, or one steady wavelength.',
          help='gaussian (sin carrier, gaussian envelope) or cw; the complex profile is driven by the carrier and its '
               'cos quadrature, so no ricker.'),
    Param('wavelength', 'float', 1.55e-6, label='Wavelength', unit='m', min=0.0, min_exclusive=True,
          tip='Vacuum wavelength of the source, entered in metres (1.55e-6 for 1550 nm). The mode is computed at '
              'this wavelength only.',
          help='Vacuum carrier wavelength C0 / f0, the only one at which the mode (profile, n_eff) is solved: the '
               'launch is exact and one-sided there.'),
    Param('bandwidth', 'float', 0.3, label='Relative bandwidth', unit='1', min=0.0, min_exclusive=True,
          visible_if=(('waveform', ('gaussian',)),),
          tip='Spectral width of the pulse as a fraction of the centre frequency; 0.1 to 0.3 is typical.',
          help='Spectral width / f0; away from f0 the dispersing guide makes the launch leak backward and into '
               'radiation; above 0.6 the build warns (quadrature partner, DC part).'),
    Param('power', 'float', 1.0, label='Mode power', unit='W', min=0.0, min_exclusive=True,
          tip='Power carried by the launched mode. Fields grow with its square root, so 1 is the usual choice.',
          help='Mode power as a flux plane on the guide reads it at the source wavelength (discrete Yee flux; cw: '
               'time average after the ramp, gaussian: at the envelope peak).'),
) + TRANSVERSE_RANGE_PARAMS
_MODE_MONITOR_PARAMS = (
    _NORMAL_PARAM,
    _POSITION_PARAM,
    Param('mode_number', 'int', 1, label='Mode number', min=1,
          tip='Which guided mode to measure: 1 is the fundamental, most strongly guided mode.',
          help=f'{_MODE_NUMBER_HELP} Picked at the middle wavelength and followed to the others by overlap (the '
               f'build warns where the overlap stays below 0.9).'),
) + spectral_params(5, 'Each wavelength costs a cross-section mode solve at build (host scipy) and four complex128 '
                       'window planes (stepper spectrum_precision mixed: complex64 on the device, totals in host '
                       'RAM); 3-11 typical.',
                    'Each wavelength adds a mode calculation at the start; 3 to 11 is typical.'
                    ) + TRANSVERSE_RANGE_PARAMS
_FAR_FIELD_PARAMS = spectral_params(5, 'Each wavelength stores four complex128 spectra on the six box faces (64 B '
                                       'per face cell; stepper spectrum_precision mixed: 32 B of complex64 on the '
                                       'device, totals in host RAM).',
                                    'A few wavelengths are typical; each one adds memory on the box faces.') + (
    Param('cut_plane', 'choice', 'xz', label='Cut plane', choices=tuple(CUT_PLANES),
          choice_labels=(('xz', 'x-z plane'), ('yz', 'y-z plane'), ('xy', 'x-y plane')),
          tip='Plane through the box centre in which the radiation pattern is shown.',
          help='Angles run counter-clockwise from its first axis (+x for xz and xy, +y for yz) toward its second (+z, '
               '+z, +y).'),
    Param('n_angles', 'int', 360, label='Number of angles', min=1,
          tip='Number of directions, evenly spaced over the full circle of the cut plane; 360 gives 1-degree steps.',
          help='Evenly spaced over 360 degrees in the cut plane.'),
    *exterior_params('Vacuum everywhere', 'vacuum outside the surface (not checked on a closed box without a cone).'),
    Param('n_theta', 'int', 61, label='Polar angles', min=3, visible_if=EXTENDED_VISIBLE,
          tip='Number of polar angles from 0 to 180 degrees (61 gives 3-degree steps) used to add up the radiated '
              'power. Wide emitters have narrow lobes and need more.',
          help='Polar angles theta in [0, pi] of the pattern grid behind radiated_power and directivity (layers, '
               'planes or a cone); the run warns when the lobes of so wide a surface could fall between them.'),
    Param('n_phi', 'int', 120, label='Azimuth angles', min=4, visible_if=EXTENDED_VISIBLE,
          tip='Number of azimuth angles around the z axis (120 gives 3-degree steps).',
          help='Azimuths phi in [0, 2 pi) from +x toward +y of the same grid.'),
)

# ---- descriptions ----
_PLANE_WAVE_TEXT = ('Total-field / scattered-field plane wave along one axis on a box object: total field inside '
                    '(incident + scattered), scattered only outside, fed by a 1D incident line in the background medium '
                    "(read from the cell before the upstream face) on the grid's own cell widths, so graded meshes leak "
                    'nothing. Every box face needs one scattered-field cell inside the domain, except: on a periodic '
                    'axis the box spans the whole period (its extent ignored); with both transverse axes periodic a '
                    'downstream face on the domain edge opens the box into the CPML (one-sided source: everything '
                    'downstream is total field); a transverse face may reach a mirror face about which the incident '
                    'wave is even (symmetric when the plane is normal to the third axis, antisymmetric when normal to '
                    'the polarization; the other parity is an error): the box opens there and its image completes it. '
                    'Keep the box faces in one uniform lossless medium (the build warns otherwise).')
_MODE_SOURCE_TEXT = ('Guided cross-section mode (full-vector solve with scipy at build, on the whole grid layer '
                     'containing position, PML included, at the FDTD numerical frequency) injected as a one-sided '
                     'total-field / scattered-field plane: total field from that layer downstream. Solved once before '
                     'the first step; later material changes keep it. pec / pmc domain faces are approximate for modes '
                     'reaching them. A crystal turned in the plane (one principal axis along the normal) is solved '
                     'with its off-diagonal permittivity as the time stepping has it; one tilted against the normal is '
                     "refused. Result 'table' at the source wavelength: mode_number, n_eff, n_eff_imag, "
                     'loss_db_per_cm, te_fraction, effective_area [m^2], pml_fraction, selected; extras wavelength, '
                     'power, direction, mode_number.')
_MODE_MONITOR_TEXT = ('Mode decomposition on a plane across the physical window: running DFTs of the tangential E '
                      '(averaged across the plane) and H, projected on the cross-section mode solved per wavelength '
                      '(crystals turned in the plane included, as for mode_source) at '
                      "build. Result 'xy' versus wavelength: power_positive / power_negative (a.u., flux-plane "
                      'convention), power_per_cw_* [W] when every source shares one waveform, fraction_* = mode power '
                      '/ source power with exactly one mode source (downstream transmission, upstream reflection; NaN '
                      'where its spectrum is below 1e-6 of the peak); extras n_eff (real part), n_eff_imag, '
                      'mode_number, normalized.')
_FAR_FIELD_TEXT = ('Near-to-far-field transform of the tangential E and H on the six faces of a closed box object '
                   '(each snapped to the nearest cell edge; the box must enclose every source and scatterer, vacuum '
                   "outside; periodic axes are refused). Result 'far_field' in one cut plane: angles [rad] from its "
                   'first axis, power (n_f, n_angles) = radiated power per steradian of the dt-weighted spectra (a.u., '
                   'no 1/2), power_per_cw [W/sr] when every source shares one waveform (its sphere integral = flux box '
                   "power_per_cw / cos(omega dt / 2), ~0.3 % at 25 cells per wavelength), quantity '"
                   + FAR_FIELD_QUANTITY + "', extras cut_plane, angle_axes. Mirror faces: the pattern of the unfolded "
                   'structure (box-current images added, a box face on a mirror plane dropped, so box plus images must '
                   'enclose the unfolded sources; at most one mirror per axis).'
                   + EXTERIOR_TEXT + EXTERIOR_RESULT_TEXT +
                   ' Also theta, phi, power_sphere (n_f, n_theta, n_phi), directivity (4 pi power / radiated_power), '
                   'and every power as *_per_cw [W] when every source shares one waveform (divide by the source or '
                   'mode power for an efficiency). Planes: the z faces of the box object, its x and y '
                   'extent is their size.')


# ---- apply ----
def box_corners(ctx, selection, feature_spec):
    """(lo, hi) corners [m] of the selected box object (definition.py flux boxes too)."""
    shape = ctx.resolved_geometry[single_object(selection, feature_spec, 'box')].values
    return (shape['x0'], shape['y0'], shape['z0']), (shape['x1'], shape['y1'], shape['z1'])


def _apply_plane_wave(ctx, solver, feature_spec, values, selection):
    lo, hi = box_corners(ctx, selection, feature_spec)
    return solver.add_plane_wave(lo, hi, direction=values['direction'], polarization=values['polarization'],
                                 amplitude=values['amplitude'], **source_time_kwargs(values))


def transverse_ranges(values) -> dict:
    """{axis: [start, stop] [m] or None} of the two axes across a mode feature's normal."""
    return {axis: values[f'range_{axis}'] or None for axis in AXES if axis != values['normal']}


def _apply_mode_source(ctx, solver, feature_spec, values, selection):
    return solver.add_mode_source(values['normal'], values['position'], direction=values['direction'],
                                  mode_number=values['mode_number'], power=values['power'],
                                  transverse_ranges=transverse_ranges(values), **source_time_kwargs(values))


def _apply_mode_monitor(ctx, solver, feature_spec, values, selection):
    monitor = solver.add_mode_monitor(values['normal'], values['position'], mode_number=values['mode_number'],
                                      wavelengths=_monitor_wavelengths(values),
                                      transverse_ranges=transverse_ranges(values))
    monitor.feature_name = feature_spec.name   # an sparameters feature names its ports by their monitors
    return monitor


def _apply_far_field(ctx, solver, feature_spec, values, selection):
    lo, hi = box_corners(ctx, selection, feature_spec)
    return solver.add_near_to_far(lo, hi, wavelengths=_monitor_wavelengths(values),
                                  exterior=exterior_from_values(values))


def _far_field_result(session, solver, monitor, feature_spec, options):
    values = resolve_values(_FAR_FIELD_PARAMS, feature_spec.params, session.parameters)
    if isinstance(monitor, LayeredNearToFar3D):
        return layered_far_field_result_3d(monitor, solver, values['cut_plane'], values['n_angles'],
                                           values['n_theta'], values['n_phi'])
    return far_field_result_3d(monitor, solver, values['cut_plane'], values['n_angles'])


# ---- validation (CPU) ----
def domain_sizes(vctx):
    """(size_x, size_y, size_z) [m] or None."""
    if vctx.domain_size is None or vctx.size_z is None:
        return None
    return (*vctx.domain_size, vctx.size_z)


def face_types(physics_spec):
    """{face: bc type} of the six faces from the raw settings ('cpml' when unset or the settings are malformed)."""
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    return {face: settings.get(f'bc_{face}', 'cpml') for face in FACES_3D}


def _periodic_axes(physics_spec):
    faces = face_types(physics_spec)
    return {axis: faces[f'{axis}_lo'] == 'periodic' for axis in AXES}


def window_axes(mesh):
    """Per axis x, y, z: (full-grid cell edges [m] in the physical frame as Domain3D.cell_edges, first and last window
    cell); None without a 3D mesh estimate."""
    if mesh is None or getattr(mesh, 'z_edges', None) is None:
        return None
    axes = []
    for axis, edges in zip(AXES, (mesh.x_edges, mesh.y_edges, mesh.z_edges)):
        edges = np.asarray(edges, dtype=np.float64)
        axes.append((edges, int(mesh.npml_sides.get(f'{axis}_lo', 0)),
                     edges.size - 2 - int(mesh.npml_sides.get(f'{axis}_hi', 0))))
    return axes


def nearest_window_edge(axis_data, coordinate):
    """Grid edge index nearest `coordinate` [m] among the window's cell edges (as EMPhysics3D._nearest_edge)."""
    edges, first, last = axis_data
    return first + int(np.argmin(np.abs(edges[first:last + 2] - float(coordinate))))


def plane_edge_message(axis_data, edge, axis):
    """Problem text when a PlaneFlux3D at grid edge `edge` has no cell on one side (a face without CPML), else None."""
    edges, first, last = axis_data
    if 1 <= edge <= edges.size - 2:
        return None
    inside = edges[first + 1] if edge == 0 else edges[last]
    return (f'snaps to the domain edge {axis} = {edges[edge]:.4g} m of a face without CPML, where it has no cell on the '
            f'outer side; move it at least one cell inside (to {axis} = {inside:.4g} m)')


def box_edge_issues(vctx, path, feature_spec, label, normals=AXES):
    """Errors of the selected boxes whose faces snap to one cell edge or, of the faces normal to `normals`, onto a face
    without CPML (FluxBox3D)."""
    axes = window_axes(vctx.mesh)
    if axes is None:
        return []
    issues = []
    for name in vctx.objects(feature_spec.selection):
        shape = vctx.shapes.get(name)
        if shape is None:
            continue
        for axis, axis_data in zip(AXES, axes):
            low, high = sorted((shape.values[f'{axis}0'], shape.values[f'{axis}1']))
            first, last = nearest_window_edge(axis_data, low), nearest_window_edge(axis_data, high)
            if last <= first:
                issues.append(Issue('error', path, f"{label} box '{name}' spans no cell along {axis}: both faces snap "
                                                   f'to the same cell edge'))
                continue
            for edge in (first, last) if axis in normals else ():
                message = plane_edge_message(axis_data, edge, axis)
                if message is not None:
                    issues.append(Issue('error', path, f"{label} box '{name}': a face {message}"))
    return issues


def _plane_wave_edge_issues(vctx, path, name, shape, axis_d, sign, periodic, faces, polarization):
    """EMPhysics3D.add_plane_wave's box rules on the mesh: every closed face one scattered-field cell inside the
    window, a downstream face on the window edge only when one-sided (both transverse axes periodic), a face on a
    mirror plane only of the wave's parity (core.mirror.plane_wave_mirror_issue; the box opens there)."""
    axes = window_axes(vctx.mesh)
    one_sided = all(periodic[axis] for axis in AXES if axis != axis_d)
    issues = []
    for axis, axis_data in zip(AXES, axes):
        if periodic[axis]:
            continue
        _, start, last_cell = axis_data
        stop = last_cell + 1
        low, high = sorted((shape.values[f'{axis}0'], shape.values[f'{axis}1']))
        first, last = nearest_window_edge(axis_data, low), nearest_window_edge(axis_data, high)
        if last <= first:
            issues.append(Issue('error', path, f"box '{name}' spans no cell along {axis}: both faces snap to the same "
                                               f'cell edge'))
            continue
        open_first = axis == axis_d and one_sided and sign < 0 and first == start
        open_last = axis == axis_d and one_sided and sign > 0 and last == stop
        for side, edge, window_edge in (('lo', first, start), ('hi', last, stop)):
            face = f'{axis}_{side}'
            mirror_sign = MIRROR_SIGNS.get(faces[face])
            if edge != window_edge or mirror_sign is None or (open_first if side == 'lo' else open_last):
                continue
            problem = plane_wave_mirror_issue(face, mirror_sign, axis_d, polarization)
            if problem is not None:
                issues.append(Issue('error', path, f"box '{name}' {problem}"))
                return issues
            issues.append(Issue('info', path, f"box '{name}' opens onto the {face} mirror plane: its image completes "
                                              'the box there'))
            open_first, open_last = (True, open_last) if side == 'lo' else (open_first, True)
        if (not open_first and first < start + 1) or (not open_last and last > stop - 1):
            issues.append(Issue('error', path, f"box '{name}' has a face along {axis} on the outermost window cell "
                                               f'edge: every box face needs one scattered-field cell inside the domain '
                                               f'(a downstream face may reach the edge only with both transverse axes '
                                               f"periodic, a transverse face a mirror plane of the wave's parity)"))
    return issues


def _validate_plane_wave(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    axis_d = values['direction'][1]
    sign = 1 if values['direction'][0] == '+' else -1
    issues = []
    if values['polarization'] == axis_d:
        issues.append(Issue('error', path, f"polarization {axis_d} lies along the propagation direction: the field of "
                                           f"a plane wave is transverse, pick another axis"))
    periodic = _periodic_axes(physics_spec)
    if periodic[axis_d]:
        issues.append(Issue('error', path, f'the plane wave travels along the periodic axis {axis_d}; it needs '
                                           f'absorbing (or wall) faces along its direction'))
        return issues
    sizes = domain_sizes(vctx)
    one_sided = all(periodic[axis] for axis in AXES if axis != axis_d)
    for name in vctx.objects(feature_spec.selection):
        shape = vctx.shapes.get(name)
        if shape is None or sizes is None:
            continue
        if window_axes(vctx.mesh) is not None:   # the build's cell-edge snapping
            issues.extend(_plane_wave_edge_issues(vctx, path, name, shape, axis_d, sign, periodic,
                                                  face_types(physics_spec), values['polarization']))
            continue
        faces = face_types(physics_spec)
        for axis, size in zip(AXES, sizes):
            if periodic[axis]:
                continue
            low, high = sorted((shape.values[f'{axis}0'], shape.values[f'{axis}1']))
            tolerance = _EDGE_TOLERANCE * size
            downstream_face = (f'{axis}_hi' if sign > 0 else f'{axis}_lo') if axis == axis_d and one_sided else None
            for face, on_edge in ((f'{axis}_lo', low <= tolerance), (f'{axis}_hi', high >= size - tolerance)):
                mirror_sign = MIRROR_SIGNS.get(faces[face])
                if not on_edge or face == downstream_face or (
                        mirror_sign is not None
                        and plane_wave_mirror_issue(face, mirror_sign, axis_d, values['polarization']) is None):
                    continue
                issues.append(Issue('error', path, f"box '{name}' reaches the domain edge {face}: every box face "
                                                   f'needs one scattered-field cell inside the domain (a downstream '
                                                   f'face may reach it only with both transverse axes periodic, a '
                                                   f"transverse face a mirror plane of the wave's parity)"))
    return issues


def range_edges(axis_data, limits):
    """(first, last) grid cell edge of a transverse range [start, stop] [m] (None: the whole window), as
    EMPhysics3D.port_ranges."""
    edges, first, last = axis_data
    if limits is None:
        return first, last + 1
    return tuple(nearest_window_edge(axis_data, limit) for limit in limits)


def _range_issues(values, path, sizes, axes) -> list:
    """Errors of a mode feature's transverse ranges: two ascending values [m] in the domain spanning >= 3 cells."""
    issues = []
    for name, limits in transverse_ranges(values).items():
        if limits is None:
            continue
        axis = AXES.index(name)
        if len(limits) != 2 or not limits[0] < limits[1]:
            issues.append(Issue('error', path, f'range_{name} must be [start, stop] [m] with start < stop, got '
                                               f'{list(limits)}'))
        elif sizes is not None and not (limits[0] >= -_EDGE_TOLERANCE * sizes[axis]
                                        and limits[1] <= (1.0 + _EDGE_TOLERANCE) * sizes[axis]):
            issues.append(Issue('error', path, f'range_{name} = [{limits[0]:.6g}, {limits[1]:.6g}] m reaches outside '
                                               f'the domain [0, {sizes[axis]:.6g}] m'))
        elif axes is not None:
            first, last = range_edges(axes[axis], limits)
            if last - first < 3:
                issues.append(Issue('error', path, f'range_{name} spans {last - first} cells: a mode needs its guide '
                                                   'and the field around it in the range (at least 3 cells)'))
    return issues


def port_cell_counts(values, mesh) -> tuple:
    """(n_u, n_v) cells of a mode feature's port solve: the whole grid plane, less its transverse ranges (each about
    its share of the axis: exact counts need the built edges)."""
    axis = AXES.index(values['normal'])
    counts = [int(mesh.nx), int(mesh.ny), int(mesh.nz)]
    axes = window_axes(mesh)
    if axes is not None:
        for name, limits in transverse_ranges(values).items():
            if limits is not None and len(limits) == 2:
                index = AXES.index(name)
                first, last = range_edges(axes[index], limits)
                counts[index] = min(max(last - first, 1) + 2 * _CUT_MARGIN_CELLS + sum(
                    mesh.npml_sides.get(f'{name}_{side}', 0) for side in ('lo', 'hi')), counts[index])
    return counts[(axis + 1) % 3], counts[(axis + 2) % 3]


def _validate_mode_feature(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = wavelength_range_issues(values, path) if 'wavelength_start' in values else []
    if not scipy_available():
        issues.append(Issue('error', path, 'mode ports solve the cross-section modes with scipy on the host: pip '
                                           'install scipy'))
    axis = AXES.index(values['normal'])
    if _periodic_axes(physics_spec)[values['normal']]:
        issues.append(Issue('error', path, f"the port normal {values['normal']} is a periodic axis: a mode port needs "
                                           f'a guide ending in absorbing faces'))
    sizes = domain_sizes(vctx)
    issues += _range_issues(values, path, sizes, window_axes(vctx.mesh))
    if sizes is not None and not 0.0 <= values['position'] <= sizes[axis]:
        issues.append(Issue('error', path, f"position {values['position']:.6g} m lies outside the domain along "
                                           f"{values['normal']} [0, {sizes[axis]:.6g}] m"))
    elif window_axes(vctx.mesh) is not None:   # the build's placement rules
        axis_data = window_axes(vctx.mesh)[axis]
        if 'direction' in values:   # mode source: its interface face needs a scattered-field cell upstream
            edges, first, last = axis_data
            cell = containing_cell(values['position'], edges, first, last)
            if (values['direction'] == 'positive' and cell <= first) or (values['direction'] == 'negative'
                                                                         and cell >= last):
                issues.append(Issue('error', path, f"position {values['position']:.6g} m lies in the outermost window "
                                                   f"cell along {values['normal']}: the interface face of a "
                                                   f"{values['direction']} mode source would sit on the window edge "
                                                   f'(in the CPML or on the wall); move it at least one cell inside'))
        else:
            message = plane_edge_message(axis_data, nearest_window_edge(axis_data, values['position']),
                                         values['normal'])
            if message is not None:
                issues.append(Issue('error', path, f'the monitor plane {message}'))
    if vctx.mesh is not None:
        issue = size_issue_for(*port_cell_counts(values, vctx.mesh))
        if issue is not None:
            issues.append(Issue(issue[0], path, issue[1]))
    return issues


def _validate_far_field(vctx, physics_spec, feature_spec, values):
    """Wavelength range, box faces (FluxBox3D snapping) and mirrors on both faces of one axis (the image unfolding of
    NearToFar3D needs at most one per axis)."""
    path = feature_path(physics_spec, feature_spec)
    planes = values['surface'] == 'planes'
    issues = wavelength_range_issues(values, path) + box_edge_issues(vctx, path, feature_spec, 'far-field',
                                                                     ('z',) if planes else AXES)
    kinds = face_types(physics_spec)
    mirrors = [face for face, kind in kinds.items() if kind in MIRROR_TYPES_3D]
    # periodic faces: below, as for the closed box in vacuum
    issues += exterior_issues(values, path, {face: kind for face, kind in kinds.items() if kind != 'periodic'},
                              closed_walls=True, homogeneous_index=1.0)[1]
    if planes:
        issues += _mirror_gap_issues(vctx, path, feature_spec, mirrors)
    for axis in AXES:
        if f'{axis}_lo' in mirrors and f'{axis}_hi' in mirrors:
            issues.append(Issue('error', path, f'mirror faces {axis}_lo and {axis}_hi: the far field unfolds a mirror '
                                               'by its image, and two parallel mirrors have infinitely many; make one '
                                               'of them cpml'))
    periodic = [axis for axis, flag in _periodic_axes(physics_spec).items() if flag]
    if periodic:
        issues.append(Issue('error', path, f"axis {', '.join(periodic)} is periodic: the far field transforms the box "
                                           'currents into free space, but on a periodic axis they include the '
                                           'neighbour cells (no array factor, no Floquet orders); make the faces cpml'))
    return issues


def _mirror_gap_issues(vctx, path, feature_spec, mirrors) -> list:
    """Open far-field planes that end before an x / y mirror plane (LayeredNearToFar3D's refusal)."""
    axes, issues = window_axes(vctx.mesh), []
    for name in vctx.objects(feature_spec.selection) if axes is not None else ():
        shape = vctx.shapes.get(name)
        for face in mirrors if shape is not None else ():
            axis = face[0]
            if axis == 'z':
                continue
            _, first, last = axis_data = axes[AXES.index(axis)]
            ends = {nearest_window_edge(axis_data, shape.values[f'{axis}{side}']) for side in (0, 1)}
            if (first if face.endswith('lo') else last + 1) not in ends:
                issues.append(Issue('error', path, mirror_gap_text(axis)))
    return issues


# ---- memory (E8) ----
def plane_cells(mesh, normal_axis, window):
    """Cells of a plane normal to normal_axis: the physical window's (window=True) or the whole grid's."""
    counts = [int(mesh.nx), int(mesh.ny), int(mesh.nz)]
    if window:
        sides = mesh.npml_sides
        for index, axis in enumerate(AXES):
            counts[index] -= sides.get(f'{axis}_lo', 0) + sides.get(f'{axis}_hi', 0)
    return counts[(normal_axis + 1) % 3] * counts[(normal_axis + 2) % 3]


def _plane_wave_memory(values, n_selected_cells, mesh):
    cells = max(int(mesh.nx), int(mesh.ny), int(mesh.nz)) + 40
    return MemoryEstimate.from_items((('incident line (fields + per-node coefficients, 4 x float32)',
                                       4 * FLOAT32_BYTES * cells),))


def _mode_source_memory(values, n_selected_cells, mesh):
    """8 incident planes (re / im of 4 corrections) + 3 live coefficient planes; the host factor of the solve."""
    cells = math.prod(port_cell_counts(values, mesh))
    return MemoryEstimate.from_items((('mode source planes (11 x float32)', 11 * FLOAT32_BYTES * cells),),
                                     build_extra=4 * FLOAT32_BYTES * cells,
                                     host_items=(('cross-section mode solve (SuperLU factor)',
                                                  host_lu_bytes(2 * cells, components=2)),))


def resolved_spectrum_precision(solvers) -> str:
    """spectrum_precision of the resolved 'stepper' solver ({role: ResolvedSolver} of a MemoryContext /
    ValidationContext, or None), 'double' without one."""
    resolved = (solvers or {}).get('stepper')
    return 'double' if resolved is None else resolved.values['spectrum_precision']


def spectra_memory(what, n_wavelengths, cells, context, approximate=False, host_items=()):
    """MemoryEstimate of the 4 x n_wavelengths running DFTs per plane cell (E and H of both tangential pairs) of `cells`
    plane cells (monitors3d.SpectrumStore) by the stepper's spectrum_precision: 'double' one complex128 device item;
    'mixed' a complex64 device block (label SPECTRUM_BLOCK_ITEM: the time recipe folds it), complex128 host totals
    and on the gpu backend the pinned complex64 staging copy. host_items: the feature's other host items."""
    note = ', approximate' if approximate else ''
    if resolved_spectrum_precision(context.solvers) == 'double':
        return MemoryEstimate.from_items(
            ((f'{what} spectra (4 x {n_wavelengths} wavelengths x complex128{note})',
              int(4 * n_wavelengths * COMPLEX128_BYTES * cells)),), host_items=tuple(host_items))
    blocks = ((f'{what} {SPECTRUM_BLOCK_ITEM} (4 x {n_wavelengths} wavelengths x complex64, mixed{note})',
               int(4 * n_wavelengths * COMPLEX64_BYTES * cells)),)
    host = [(f'{what} spectrum totals (4 x {n_wavelengths} wavelengths x complex128, mixed{note})',
             int(4 * n_wavelengths * COMPLEX128_BYTES * cells))]
    if solver_backend(context.spec) == 'gpu':
        host.append((f'{what} spectrum staging (pinned complex64, mixed{note})',
                     int(4 * n_wavelengths * COMPLEX64_BYTES * cells)))
    return MemoryEstimate.from_items(blocks, host_items=tuple(host) + tuple(host_items))


def _mode_monitor_memory(values, n_selected_cells, mesh, context):
    n_wavelengths = int(values['n_wavelengths'])
    full = math.prod(port_cell_counts(values, mesh))
    window = min(plane_cells(mesh, AXES.index(values['normal']), window=True), full)
    return spectra_memory('plane', n_wavelengths, window, context, host_items=(
        ('cross-section mode solves (SuperLU factor, one at a time)', host_lu_bytes(2 * full, components=2)),
        (f'followed modes ({n_wavelengths} x 8 complex128 planes)', n_wavelengths * 8 * COMPLEX128_BYTES * full)))


def open_planes(values) -> bool:
    """Whether resolved flux_box / far_field params step only the two z faces of their box (surface 'planes')."""
    return values.get('surface') == 'planes'


FLUX_BOX_FEATURES = ('flux_box', 'far_field')   # feature types stepped through EMPhysics3D._shared_flux_box


def flux_box_features(context) -> list:
    """[(FeatureSpec, resolved params, shares)] of the physics' enabled FLUX_BOX_FEATURES in build order (context: a
    MemoryContext / TimeContext). shares: an earlier one selects the same box object with the same monitor
    wavelengths and faces, so EMPhysics3D._shared_flux_box (keyed by the faces and the frequencies) hands the
    feature that one's FluxBox3D: no spectra, kernel launches or folds of its own. Two objects whose faces snap to the
    same cell edges share too, which only the built grid shows: they count apart here (booked twice, never too
    little). Left out (never sharing): a feature whose params are no dict or whose selection does not expand
    (validate reports both)."""
    feature_type = context.registry.physics_type(context.physics_spec.type).feature_type
    found, keys = [], set()
    for feature in context.physics_spec.features:
        if feature.type not in FLUX_BOX_FEATURES or not feature.enabled or not isinstance(feature.params, dict):
            continue
        try:
            box = tuple(expand_entities(context.spec, feature.selection))
        except (ValueError, KeyError, TypeError):   # reported by validate
            continue
        values = resolve_values(feature_type(feature.type).params, feature.params, context.parameters)
        key = (box, tuple(_monitor_wavelengths(values).tolist()), open_planes(values))
        found.append((feature, values, key in keys))
        keys.add(key)
    return found


def flux_box_sharers(context) -> frozenset:
    """Names of the features sharing an earlier feature's FluxBox3D (flux_box_features)."""
    return frozenset(feature.name for feature, _, shares in flux_box_features(context) if shares)


def open_plane_features(context) -> frozenset:
    """Names of the far fields that step two planes instead of six box faces (open_planes)."""
    return frozenset(feature.name for feature, values, _ in flux_box_features(context) if open_planes(values))


def box_face_spectra_memory(values, n_selected_cells, mesh, context):
    """Six faces of 4 spectra (flux box, far field; spectra_memory); the face cells of a cube with the selection's 3D
    box cell count. Nothing for a feature sharing an earlier one's FluxBox3D (flux_box_features: device spectra, host
    totals and staging are held once). The estimator knows its feature only by the resolved params: several features
    of one type with equal params book nothing only when all of them share."""
    twins = [shares for _, feature_values, shares in flux_box_features(context) if feature_values == values]
    if twins and all(twins):
        return MemoryEstimate()
    n_wavelengths = int(values['n_wavelengths'])
    if open_planes(values):   # two planes, each at most the window's cross-section: an upper bound
        cells = 2 * min(plane_cells(mesh, 2, window=True), max(int(n_selected_cells), 1))
        return spectra_memory('plane pair', n_wavelengths, cells, context, approximate=True)
    side = max(int(n_selected_cells), 1) ** (1.0 / 3.0)
    cells = 6 * side * side
    return spectra_memory('box face', n_wavelengths, cells, context, approximate=True)


SOURCE_FEATURES = (
    FeatureType('plane_wave_source', 'Plane wave', 'source', 'domain', params=_PLANE_WAVE_PARAMS, object_kinds=('box',),
                max_entities=1, description=_PLANE_WAVE_TEXT,
                summary='A plane wave filling a box, for scattering by objects inside it or reflection from a '
                        'layer.',
                apply=_apply_plane_wave, validate=_validate_plane_wave, memory_estimate=_plane_wave_memory,
                precisions=_FLOAT32_FIELDS),
    FeatureType('mode_source', 'Mode source', 'source', None, params=_MODE_SOURCE_PARAMS, result_kind='table',
                description=_MODE_SOURCE_TEXT,
                summary='Launches a guided mode of a waveguide from a plane across it.',
                apply=_apply_mode_source, result=object_result(mode_source_result_3d),
                validate=_validate_mode_feature, memory_estimate=_mode_source_memory, precisions=_FLOAT32_FIELDS),
    FeatureType('mode_monitor', 'Mode monitor', 'monitor', None, params=_MODE_MONITOR_PARAMS, result_kind='xy',
                description=_MODE_MONITOR_TEXT,
                summary='Measures how much power travels in one guided mode, in each direction, per wavelength.',
                apply=_apply_mode_monitor, result=object_result(mode_monitor_result_3d, with_solver=True),
                validate=_validate_mode_feature, memory_estimate=_mode_monitor_memory, memory_estimate_context=True,
                precisions=_FLOAT32_FIELDS),
    FeatureType('far_field', 'Far-field pattern', 'monitor', 'domain', params=_FAR_FIELD_PARAMS, object_kinds=('box',),
                max_entities=1, result_kind='far_field', description=_FAR_FIELD_TEXT,
                summary='Computes the power radiated in each direction from the fields on a box around the source, in '
                        'vacuum or into flat layers such as a substrate and a cladding.',
                apply=_apply_far_field, result=_far_field_result, validate=_validate_far_field,
                memory_estimate=box_face_spectra_memory, memory_estimate_context=True),
)
