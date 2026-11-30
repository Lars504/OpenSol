"""Model feature 'wave_port' of em_fdfd_3d on tetrahedra (fem_ports3d.WavePort3D in the frequency_domain study):
params, apply, the S-parameter / mode result per frequency, validation (twins of the build refusals) and the memory
estimate; definition_fdfd3d appends WAVE_PORT_FEATURES."""
import math

import numpy as np

from ...core.constants import C0, FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, MemoryEstimate
from ...model.definition_helpers import element_order
from ...model.schema import FREQUENCY_DOMAIN_STUDY, FeatureType, Issue, Param, feature_path, resolve_values
from ...solvers.sparse_direct import scipy_available
from ..em.definition_common import object_result
from .boundaries3d import AXES, MIRROR_TYPES_3D
from .fem_ports3d import (IMPEDANCE_DEFINITIONS, MAX_PORT_DOFS, PORT_FACE_TYPE, WavePort3D, column_impedances,
                          renormalize_scattering)

WAVE_PORT = 'wave_port'
EXTENTS = ('whole_face', 'rectangle')
LOCATIONS = ('outer_face', 'interior_plane')
DIRECTIONS = ('positive', 'negative')
_OUTER = (('location', ('outer_face',)),)
_INTERIOR = (('location', ('interior_plane',)),)
_EDGE_RTOL = 1e-9          # x the domain size: a rectangle side this close to a node plane / domain edge lies on it
_PORT_WARN_SHARE = 0.5     # estimated port unknowns above this share of MAX_PORT_DOFS warn
_LINE_PARAMS = ('line_u0', 'line_v0', 'line_u1', 'line_v1')
_RECTANGLE_PARAMS = ('u_min', 'v_min', 'u_max', 'v_max')
_WITH_LINE = (('impedance', ('power_voltage', 'power_current')),)
_PLANE_HELP = ('(u, v) are the port-plane axes in cyclic order after the face axis: x faces (y, z), y faces (z, x), z '
               'faces (x, y), in model coordinates [m].')

_PARAMS = (
    Param('location', 'choice', 'outer_face', label='Port location', choices=LOCATIONS,
          choice_labels=(('outer_face', 'Outer face of the domain'),
                         ('interior_plane', 'Plane inside, backed by metal')),
          tip='On an outer face of the domain, or on a plane inside it with a perfect-conductor block directly behind '
              'the port.',
          help='outer_face: the port is (a rectangle of) face; interior_plane: the plane normal = position inside the '
               'window, a mesh plane (builtin: a node plane such as a box object face; gmsh: a face of a geometry '
               'object), with a pec_domain block behind every port triangle on the side opposite to direction (the '
               "port frees its plane from that block's PEC pinning; the build refuses an open back or a plane the "
               'mesh does not follow).'),
    Param('face', 'choice', 'x_lo', label='Port face', choices=FACES_3D, visible_if=_OUTER,
          choice_labels=tuple((face, f'Domain face {face}') for face in FACES_3D),
          tip='Outer face of the domain the port lies on. Its boundary setting must be "Perfect magnetic conductor"; '
              'the port replaces it.',
          help=f'Outer face carrying the port; its bc_<face> must be {PORT_FACE_TYPE} (the port condition replaces '
               'that natural one: pec would pin the port, cpml absorb it). The mode travels into the domain.'),
    Param('normal', 'choice', 'x', label='Plane normal', choices=AXES, visible_if=_INTERIOR,
          choice_labels=(('x', 'Along x'), ('y', 'Along y'), ('z', 'Along z')),
          tip='Axis perpendicular to the interior port plane (the guide axis).',
          help='Normal axis of the interior port plane.'),
    Param('position', 'float', 0.0, label='Plane position', unit='m', visible_if=_INTERIOR,
          tip='Coordinate of the interior port plane along its normal, in metres from the lower domain edge.',
          help='Plane coordinate, strictly inside the window along the normal (outer faces: location outer_face).'),
    Param('direction', 'choice', 'positive', label='Launch direction', choices=DIRECTIONS, visible_if=_INTERIOR,
          choice_labels=(('positive', 'Toward + along the normal'), ('negative', 'Toward - along the normal')),
          tip='Side into which the port launches its mode; the metal block must sit on the other side.',
          help='positive: the model lies at larger normal coordinates and the PEC block behind at smaller ones; '
               'negative the reverse.'),
    Param('extent', 'choice', 'whole_face', label='Port area', choices=EXTENTS,
          choice_labels=(('whole_face', 'Whole face'), ('rectangle', 'Rectangle on the face')),
          tip='The whole face, or a rectangle on it. Outside the guide, make the face area metal (a perfect conductor '
              'object) rather than shrinking the port where possible.',
          help='whole_face: every mesh face on the plane (a PML shell beyond a neighbouring cpml face included: the '
               'mode solve then has the matching PML ring); rectangle: u_min..u_max x v_min..v_max, whose outline must '
               "follow mesh edges (mesher 'builtin' without swept layers: node planes of the graded grid, e.g. the "
               "flat faces of a box object; gmsh meshes do not mesh a rectangle on the face: use whole_face with "
               'pec_domain objects around the guide). ' + _PLANE_HELP),
    *(Param(name, 'float', 0.0, label=label, unit='m', visible_if=(('extent', ('rectangle',)),),
            tip='Corner of the port rectangle on the face, in metres along the in-plane axis.',
            help=f'Port rectangle bound. {_PLANE_HELP} A side not on a domain edge is a PEC wall of the mode solve: '
                 'put the outline on conductors.')
      for name, label in zip(_RECTANGLE_PARAMS, ('Rectangle lower u', 'Rectangle lower v', 'Rectangle upper u',
                                                 'Rectangle upper v'))),
    Param('n_modes', 'int', 1, label='Number of modes', min=1,
          tip='How many guided modes the port carries, strongest first. Each mode is one row and column of the '
              'scattering matrix.',
          help='Modes of the port (descending Re beta^2 of the cross-section solve: propagating first, then the least '
               'decaying evanescent ones); each is one S column (labels <port> / <port>:1, :2 ...). Unmodelled modes '
               'see a natural (PMC-like) condition: place ports where they have decayed.'),
    Param('n_eff_guess', 'float', 0.0, label='Effective index guess', unit='1', min=0.0,
          tip='Effective index near which the modes are searched; 0 picks the largest refractive index on the port.',
          help='Shift of the port mode solve (k0 n_eff_guess)^2; 0 = the largest Re sqrt(eps mu) on the port face '
               '(fem_modes default). Below cutoff modes have n_eff^2 < 0.'),
    Param('reference_shift', 'float', 0.0, label='Reference plane shift', unit='m',
          tip='Moves the reference plane of this port into the model (positive) to remove feed length, or outward '
              '(negative).',
          help='De-embedding distance d: a > 0 moves the reference plane into the model (S_ij x e^{j beta_i d_i + j '
               'beta_j d_j}, beta complex: lossy and evanescent modes are amplified accordingly).'),
    Param('impedance', 'choice', 'none', label='Impedance definition', choices=IMPEDANCE_DEFINITIONS,
          choice_labels=(('none', 'None (modal power waves)'), ('power_voltage', 'Power and voltage line'),
                         ('power_current', 'Power and current loop')),
          tip='How the port impedance is defined: from the voltage along a line, or from the current around a loop. '
              'The line also fixes the sign of the mode.',
          help='none: S of power-normalised modes (1 W), no impedance; power_voltage: Z = |V|^2 / (2 P), V = int E . '
               'dl from (line_u0, line_v0) to (line_u1, line_v1); power_current: Z = 2 P / |I|^2, I = closed int H . '
               'dl around the rectangle with corners (line_u0, line_v0), (line_u1, line_v1). P = 1 W; the line '
               'integral is made real positive (fixes the mode sign / phase); evanescent modes: NaN.'),
    *(Param(name, 'float', 0.0, label=label, unit='m', visible_if=_WITH_LINE,
            tip='End point (voltage line) or corner (current loop) on the port face, in metres along the in-plane '
                'axis.',
            help=f'Impedance line / loop coordinate. {_PLANE_HELP}')
      for name, label in zip(_LINE_PARAMS, ('Line start u', 'Line start v', 'Line end u', 'Line end v'))),
    Param('reference_impedance', 'float', 0.0, label='Reference impedance', unit='ohm', min=0.0, visible_if=_WITH_LINE,
          tip='Impedance the scattering parameters are renormalised to, for example 50 ohms; 0 keeps the port '
              'impedance.',
          help='0: S on the port impedances; > 0 (single-mode ports, every wave port of the physics with one): S '
               'renormalised to it in the result (power waves of real impedances).'),
)

_DESCRIPTION = (
    'Modal wave port of em_fdfd_3d on a tetrahedra mesh (frequency_domain study) on an outer pmc face or on an '
    'interior mesh plane backed by a PEC block: per wavelength the cross-section modes of the port face (quadratic / '
    'linear like the volume, materials of the adjacent elements, PEC on conductor elements and on an outline not on a '
    'domain face) are solved and normalised to 1 W, and the modal condition B = j omega mu0 sum_m u_m u_m^T / N_m '
    "(dense on the port unknowns) closes the face; each mode is one excitation. Result 'xy' versus wavelength "
    "(ascending, as every feature result): s_<i>_<j>_abs / _phase [deg] / _re / _im for this port's rows i of the S "
    'matrix (1-based over the labels list of every port mode) and every column j, n_eff_<m>, n_eff_imag_<m>, beta_<m> '
    '[1/m], beta_imag_<m>, impedance_<m> [ohm] per mode m; extras labels, rows, frequency, wavelength, renormalized, '
    'reference_impedance, warnings. S_ij = outgoing power wave of mode i for a 1 W incident mode j (|S| <= 1 for '
    'passive models; evanescent modes: field amplitudes). Mode signs follow the impedance line, else a fixed trace '
    'coefficient at the first wavelength and overlap continuity after it: modes are tracked across wavelengths by '
    'the overlap of their fields (solve the wavelengths in order; tracking warnings in the warnings extra).')


def _apply_wave_port(ctx, solver, feature_spec, values, selection):
    """WavePort3D attached to the tetrahedral em_fdfd_3d solver (FEMResonancePhysics3D.add_boundary_term)."""
    bounds = None if values['extent'] == 'whole_face' else tuple(values[name] for name in _RECTANGLE_PARAMS)
    line = None
    if values['impedance'] != 'none':
        line = ((values['line_u0'], values['line_v0']), (values['line_u1'], values['line_v1']))
    if values['location'] == 'outer_face':
        placement = {'face': values['face']}
    else:
        placement = {'axis': AXES.index(values['normal']), 'position': values['position'],
                     'inside': 1 if values['direction'] == 'positive' else -1}
    port = WavePort3D(feature_spec.name, bounds=bounds, n_modes=int(values['n_modes']),
                      n_eff_guess=values['n_eff_guess'] or None, reference_shift=values['reference_shift'],
                      impedance=values['impedance'], line=line,
                      reference_impedance=values['reference_impedance'] or None, **placement)
    return solver.add_boundary_term(port)


# ---- result ----
def wave_port_result(port, solver) -> dict:
    """'xy' versus wavelength (feature description): this port's S rows over every column (renormalised when every
    excitation is a single-mode WavePort3D with a reference impedance), mode n_eff / beta / impedance; ValueError
    before a driven solve."""
    records = [record for _, record in solver.driven_record_items()]   # ascending wavelength
    records = [record for record in records if record['scattering'] is not None]
    if not records:
        raise ValueError(f"wave port '{port.label}': no driven solve yet (run the frequency_domain study)")
    labels = records[0]['scattering'].labels
    if any(record['scattering'].labels != labels for record in records):
        raise ValueError('the S-matrix labels changed between frequencies')
    own = port.excitation_labels()
    rows = [labels.index(label) for label in own]
    owners = [term for term in solver.fem.boundary_terms if term.n_excitations]
    renormalized = bool(owners) and all(isinstance(term, WavePort3D) and term.reference_impedance is not None
                                        and term.n_excitations == 1 for term in owners)
    frequency = np.array([record['scattering'].frequency for record in records])
    matrices = []
    for record in records:
        s = np.asarray(record['scattering'].s, dtype=np.complex128)
        if renormalized:
            impedances = column_impedances(owners, record['term_results'])
            if impedances is None:
                raise ValueError(f"wave port '{port.label}': S cannot be renormalised at "
                                 f"{record['scattering'].frequency:.6g} Hz: a port impedance is undefined there (an "
                                 'evanescent mode)')
            s = renormalize_scattering(s, impedances, [term.reference_impedance for term in owners])
        matrices.append(s)
    s = np.stack(matrices)                                                       # (f, n, n)
    series, units = {}, {}
    for row in rows:
        for column in range(len(labels)):
            values = s[:, row, column]
            name = f's_{row + 1}_{column + 1}'
            series.update({f'{name}_abs': np.abs(values), f'{name}_phase': np.degrees(np.angle(values)),
                           f'{name}_re': values.real.copy(), f'{name}_im': values.imag.copy()})
            units.update({f'{name}_abs': '1', f'{name}_phase': 'deg', f'{name}_re': '1', f'{name}_im': '1'})
    extras = [record['term_results'][port.label] for record in records]
    for index in range(port.n_excitations):
        n_eff = np.array([complex(extra['n_eff'][index]) for extra in extras])
        beta = np.array([complex(extra['beta'][index]) for extra in extras])
        series.update({f'n_eff_{index + 1}': n_eff.real, f'n_eff_imag_{index + 1}': n_eff.imag,
                       f'beta_{index + 1}': beta.real, f'beta_imag_{index + 1}': beta.imag,
                       f'impedance_{index + 1}': np.array([float(extra['impedance'][index]) for extra in extras])})
        units.update({f'n_eff_{index + 1}': '1', f'n_eff_imag_{index + 1}': '1', f'beta_{index + 1}': '1/m',
                      f'beta_imag_{index + 1}': '1/m', f'impedance_{index + 1}': 'ohm'})
    wavelength = C0 / frequency
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'S parameter',
            'series': series, 'series_units': units, 'frequency': frequency, 'wavelength': wavelength.copy(),
            'labels': list(labels), 'rows': [row + 1 for row in rows], 'renormalized': renormalized,
            'warnings': list(port.warnings),
            'reference_impedance': port.reference_impedance}


# ---- validation (twins of the build refusals of WavePort3D / port_boundary_config / plane_faces) ----
def _physics_settings(vctx, physics_spec):
    """Resolved settings of the physics, or None when they do not resolve (reported by the physics validate)."""
    try:
        return resolve_values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings or {},
                              vctx.parameters)
    except (ValueError, KeyError, TypeError):
        return None


def _domain_sizes(vctx):
    if vctx.domain_size is None or vctx.size_z is None:
        return None
    return (*vctx.domain_size, vctx.size_z)


def _port_axes(values):
    """(normal axis, (u, v)) indices of the port plane (outer face or interior plane)."""
    axis = AXES.index(values['face'][0] if values['location'] == 'outer_face' else values['normal'])
    return axis, ((axis + 1) % 3, (axis + 2) % 3)


def _wall_issues(path, values, settings, sizes):
    """The port face type, mirror / periodic faces it touches, outlines on a PML window plane."""
    issues = []
    if values['location'] == 'outer_face':
        face = values['face']
        if settings[f'bc_{face}'] != PORT_FACE_TYPE:
            issues.append(Issue('error', path, f"the port face {face} is {settings[f'bc_{face}']}: set bc_{face} to "
                                               f'{PORT_FACE_TYPE} (the port condition replaces that natural one)'))
    _, plane_axes = _port_axes(values)
    rectangle = values['extent'] == 'rectangle'
    for column, axis in enumerate(plane_axes):
        for side in ('lo', 'hi'):
            name = f'{AXES[axis]}_{side}'
            kind = settings[f'bc_{name}']
            touches = True
            if rectangle and sizes is not None:
                bound = values[_RECTANGLE_PARAMS[column + (0 if side == 'lo' else 2)]]
                edge = 0.0 if side == 'lo' else sizes[axis]
                touches = abs(bound - edge) <= _EDGE_RTOL * max(sizes)
            if not touches:
                continue
            if kind in MIRROR_TYPES_3D or kind == 'periodic':
                issues.append(Issue('error', path, f'the port touches the {kind} face {name}: ports on mirror or '
                                                   'periodic faces are not built; model the whole cross-section'))
            elif kind == 'cpml' and rectangle:
                issues.append(Issue('error', path, f'the port rectangle ends on the PML window plane of {name}, where '
                                                   'the field continues into the shell: use extent whole_face (the '
                                                   'mode solve then has the matching PML ring) or keep the outline on '
                                                   'conductors inside the window'))
    return issues


def _rectangle_issues(vctx, path, values, sizes):
    """Rectangle order and range; its sides on mesh node planes (builtin graded axis_edges), refused on gmsh / swept
    meshes."""
    if values['extent'] != 'rectangle':
        return []
    _, plane_axes = _port_axes(values)
    u_name, v_name = (AXES[axis] for axis in plane_axes)
    low = (values['u_min'], values['v_min'])
    high = (values['u_max'], values['v_max'])
    issues = []
    for column, name in enumerate((u_name, v_name)):
        if not high[column] > low[column]:
            issues.append(Issue('error', path, f'the port rectangle needs {name} max > {name} min, got '
                                               f'{low[column]:.6g} .. {high[column]:.6g} m'))
        elif sizes is not None and not (-_EDGE_RTOL * max(sizes) <= low[column]
                                        and high[column] <= sizes[plane_axes[column]] * (1.0 + _EDGE_RTOL)):
            issues.append(Issue('error', path, f'the port rectangle leaves the domain along {name} [0, '
                                               f'{sizes[plane_axes[column]]:.6g}] m'))
    mesh = vctx.mesh
    if issues or mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return issues
    sizing = mesh.sizing
    if sizing.sweep_axis:   # root rule: check the sweep before the mesher
        return [Issue('error', path, "a port rectangle on swept prism layers (sweep_axis 'z'): the in-plane mesh does "
                                     'not follow the rectangle; use extent whole_face with conductor objects around '
                                     "the guide, or sweep_axis 'none' with mesher 'builtin'")]
    if sizing.mesher == 'gmsh':
        return [Issue('error', path, "a port rectangle on a gmsh mesh: the outer face is meshed without the "
                                     'rectangle outline; use extent whole_face with pec_domain objects around the '
                                     "guide (their faces are meshed), or mesher 'builtin'")]
    if not sizing.axis_edges:   # uniform builtin Kuhn edges (not carried by the estimate): the build checks
        return []
    tolerance = _EDGE_RTOL * max(sizes) if sizes is not None else 0.0
    for column, axis in enumerate(plane_axes):
        edges = np.asarray(sizing.axis_edges[axis], dtype=np.float64)
        for bound in (low[column], high[column]):
            if np.min(np.abs(edges - bound)) > tolerance:
                issues.append(Issue('error', path, f'the port rectangle side {AXES[axis]} = {bound:.6g} m is not a '
                                                   'node plane of the builtin mesh, so the outline would cut '
                                                   'elements; put it on a flat face of a box object (snapped into '
                                                   'the grid) or a refinement band edge'))
    return issues


def _line_issues(path, values):
    if values['impedance'] == 'none':
        return []
    issues = []
    start = np.array([values['line_u0'], values['line_v0']])
    end = np.array([values['line_u1'], values['line_v1']])
    if values['impedance'] == 'power_voltage' and not np.linalg.norm(end - start) > 0.0:
        issues.append(Issue('error', path, 'the voltage line has zero length'))
    if values['impedance'] == 'power_current' and not np.all(np.abs(end - start) > 0.0):
        issues.append(Issue('error', path, 'the current loop corners must span a rectangle (different u and v)'))
    if values['extent'] == 'rectangle':
        low = np.array([values['u_min'], values['v_min']])
        high = np.array([values['u_max'], values['v_max']])
        if np.any(np.minimum(start, end) < low) or np.any(np.maximum(start, end) > high):
            issues.append(Issue('error', path, 'the impedance line / loop leaves the port rectangle'))
    return issues


def _renormalisation_issues(vctx, physics_spec, path, values):
    """reference_impedance needs a single-mode port with an impedance definition, and every enabled wave port of the
    physics with one (the S matrix renormalises as a whole)."""
    if not values['reference_impedance']:
        return []
    issues = []
    if values['impedance'] == 'none':
        issues.append(Issue('error', path, 'reference_impedance needs an impedance definition (power_voltage or '
                                           'power_current) and its line'))
    if int(values['n_modes']) != 1:
        issues.append(Issue('error', path, 'reference_impedance renormalises single-mode ports only (n_modes 1)'))
    for feature in physics_spec.features:
        if feature.type != WAVE_PORT or not feature.enabled:
            continue
        try:
            other = resolve_values(_PARAMS, feature.params or {}, vctx.parameters)
        except (ValueError, KeyError, TypeError):   # reported by that feature's own checks
            continue
        if not other['reference_impedance']:
            issues.append(Issue('warning', path, f"wave port '{feature.name}' has no reference_impedance, so the S "
                                                 'matrix is not renormalised (every port needs one)'))
    return issues


def _size_issues(vctx, path, values, settings, sizes):
    """Estimated port unknowns (face area / h_max^2: a lower figure) against MAX_PORT_DOFS (dense port block)."""
    mesh = vctx.mesh
    if mesh is None or mesh.kind != TETRAHEDRON_MESH or sizes is None:
        return []
    count = _port_unknowns(values, mesh, element_order(settings))
    if count > MAX_PORT_DOFS:
        return [Issue('error', path, f'~{count:,} port unknowns (at the maximum element size, a lower figure) exceed '
                                     f'{MAX_PORT_DOFS:,}: the port operator is dense on them; coarsen the mesh on the '
                                     'port, use discretization linear or a smaller port')]
    if count > _PORT_WARN_SHARE * MAX_PORT_DOFS:
        return [Issue('warning', path, f'~{count:,} port unknowns: the dense port block holds ~{count ** 2:,} entries '
                                       f'(the build refuses above {MAX_PORT_DOFS:,} unknowns)')]
    return []


def _port_unknowns(values, mesh, order) -> int:
    """Nedelec unknowns of the port face at h_max: triangles ~ 2 area / h^2, edges ~ 1.5 x triangles; degree 2:
    2 (edges + triangles), degree 1: the edges."""
    _, plane_axes = _port_axes(values)
    if values['extent'] == 'rectangle':
        area = (values['u_max'] - values['u_min']) * (values['v_max'] - values['v_min'])
    else:   # the node extent of the meshed box (a PML shell included)
        extent = mesh.extent
        area = math.prod(extent[2 * axis + 1] - extent[2 * axis] for axis in plane_axes)
    triangles = 2.0 * max(area, 0.0) / float(mesh.sizing.h_max) ** 2
    edges = 1.5 * triangles
    return int(2.0 * (edges + triangles) if order == 2 else edges)


def _interior_issues(vctx, path, values, sizes):
    """Interior plane: strictly inside the window, a node plane of the builtin mesh (graded axis_edges; swept: z
    layers only), a reminder on gmsh meshes and on the PEC backing (both checked at build)."""
    if values['location'] != 'interior_plane':
        return []
    axis = AXES.index(values['normal'])
    position = values['position']
    issues = [Issue('info', path, f"an interior port needs a pec_domain block directly behind the plane (toward "
                                  f"{'-' if values['direction'] == 'positive' else '+'}{values['normal']}); the build "
                                  'checks every port triangle')]
    if sizes is not None:
        tolerance = _EDGE_RTOL * max(sizes)
        if not tolerance < position < sizes[axis] - tolerance:
            return issues + [Issue('error', path, f"the interior plane {values['normal']} = {position:.6g} m must lie "
                                                  f'strictly inside the domain (0, {sizes[axis]:.6g}) m; use location '
                                                  'outer_face on a domain face')]
    mesh = vctx.mesh
    if mesh is None or mesh.kind != TETRAHEDRON_MESH or sizes is None:
        return issues
    sizing = mesh.sizing
    tolerance = _EDGE_RTOL * max(sizes)
    if sizing.sweep_axis:   # root rule: check the sweep before the mesher
        layers = np.asarray(sizing.layer_edges, dtype=np.float64)
        if values['normal'] != 'z' or np.min(np.abs(layers - position)) > tolerance:
            issues.append(Issue('error', path, "on swept prism layers (sweep_axis 'z') an interior port plane must be "
                                               'normal to z on a layer edge'))
        return issues
    if sizing.mesher == 'gmsh':
        return issues + [Issue('warning', path, 'on a gmsh mesh the interior plane must be a face of a geometry '
                                                'object (the PEC block), else the build refuses it')]
    if sizing.axis_edges and np.min(np.abs(np.asarray(sizing.axis_edges[axis]) - position)) > tolerance:
        issues.append(Issue('error', path, f"the interior plane {values['normal']} = {position:.6g} m is not a node "
                                           'plane of the builtin mesh; put it on a box object face (snapped into the '
                                           'grid)'))
    return issues


def _validate_wave_port(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if not scipy_available():
        issues.append(Issue('error', path, 'wave ports solve their modes with scipy on the host: pip install scipy'))
    if vctx.spec.study.type != FREQUENCY_DOMAIN_STUDY:   # as definition_fdfd3d._driven_feature_study_issues
        issues.append(Issue('warning', path, f'{feature_spec.type} acts only in a {FREQUENCY_DOMAIN_STUDY} study '
                                             f'(driven solve); the {vctx.spec.study.type} study ignores it'))
    settings = _physics_settings(vctx, physics_spec)
    sizes = _domain_sizes(vctx)
    if settings is not None:
        issues += _wall_issues(path, values, settings, sizes)
    issues += _rectangle_issues(vctx, path, values, sizes) + _line_issues(path, values)
    issues += _interior_issues(vctx, path, values, sizes)
    issues += _renormalisation_issues(vctx, physics_spec, path, values)
    issues += _size_issues(vctx, path, values, settings, sizes)
    return issues


def _memory_estimate(values, n_selected_cells, mesh):
    """Host: the dense port block (complex128 CSR) and its copy in the summed operator, mode vectors (degree 2: the
    physics settings are not passed here, so an upper figure for linear elements)."""
    if mesh is None or mesh.kind != TETRAHEDRON_MESH:
        return MemoryEstimate.from_items(())
    count = _port_unknowns(values, mesh, 2)
    modes = int(values['n_modes'])
    return MemoryEstimate.from_items((), host_items=(
        (f'wave port block (~{count:,}^2 complex128 CSR entries, and its copy in the summed operator)',
         2 * count * count * COMPLEX128_CSR_ENTRY_BYTES),
        (f'wave port mode vectors ({modes} x 2 x complex128 per port unknown)', 2 * modes * count * COMPLEX128_BYTES)))


WAVE_PORT_FEATURES = (
    FeatureType(WAVE_PORT, 'Wave port', 'source', None, params=_PARAMS, result_kind='xy', description=_DESCRIPTION,
                summary='A waveguide port on an outer face: launches its guided modes into the model and measures the '
                        'scattering parameters, per frequency.',
                apply=_apply_wave_port, result=object_result(wave_port_result, with_solver=True),
                validate=_validate_wave_port, memory_estimate=_memory_estimate, grids=(TETRAHEDRON_MESH,)),
)
