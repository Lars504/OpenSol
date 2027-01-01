"""Model-layer definition of the 'frame' physics type (frame.FramePhysics on 2D and 3D Cartesian models): settings
(beam theory, rotary inertia, eigen target, time integration), features (members from drawn lines or a member table,
supports and springs at points, nodal / member / self-weight loads, probes, member force, frame shape, resonance and
buckling tables), validation, estimates and the self-test loader. Registered by definition.register (mechanics)."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH
from ...core.memory_estimate import (FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate,
                                     window_cell_count)
from ...core.monitors import probe_result
from ...model.definition_helpers import merged_materials, validate_points_inside
from ...model.geometry import expand_entities
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, LINEAR_BUCKLING_STUDY, LOAD_PATH_STUDY,
                             STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path)
from .definition_beam import (_RHO_PARAM, _SETTINGS as _BEAM_SETTINGS, LINE_OPTIONAL_SCHEMA, LOSS_FACTOR_PARAM,
                              _time_function, frequency_time_items, line_constant_issues, mode_shapes_feature,
                              resonance_table_feature)
from .definition_buckling import buckling_table_feature
from .definition_common import (background_context, frequency_probe_feature, harmonic_support_result, plain_value,
                                solid_study)
from .definition_constant_loads import (CONSTANT_LOAD, FRAME_CONSTANT_LOAD_PARAM, FRAME_CONSTANT_SUPPORT_PARAM,
                                        constant_memory_items, constant_time_items, with_constant_loads,
                                        with_constant_settings)
from .definition_line_settlement import (SETTLEMENT_TEXT, settlement_issues, settlement_params,
                                         settlement_values)
from .definition_line_thermal import (EXPANSION_PARAM, HEAT_BEAM_THERMAL_STRAIN,
                                      TEMPERATURE_SLOT_DOC, THERMAL_LOAD_FEATURE, thermal_load_feature,
                                      validate_thermal)
from .definition_load_path import (load_path_features, load_path_issues, path_iterations, path_memory_items,
                                   scaled_loads)
from .definition_reaction_history import with_reaction_history
from .definition_shell import _SETTINGS as _SHELL_SETTINGS
from .frame import (DISPLACEMENT_NAMES, DISPLACEMENT_UNITS, FIELD_INFOS, FORCE_NAMES, FORCE_UNITS, MEMBER_KINDS,
                    NEGATIVE_SPRING_CONSEQUENCE, PROBE_COMPONENTS, RELEASES, ROLLER_NORMALS, SECTION_FORCE_NAMES,
                    SECTION_FORCE_UNITS, THEORIES, FrameMarker, FramePhysics, frame_section, rectangle_section)
from .frame_links import GROUND_LINK, NODE_LINK, STOP, STOP_SMOOTHING, TABLE, stop_curve, table_curve
from .definition_unset import FRAME_UNSET_VALUES
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM

FRAME_TYPE_NAME = 'frame'
_MEMBER_TYPES = ('member', 'member_table')
_SUPPORT_TYPES = ('fixed', 'pinned', 'roller', 'guided', 'spring_support')
_STOP, _CURVED_SPRING = 'stop', 'force_travel_spring'
_SCALED_LOADS = ('nodal_load', 'member_load', 'self_weight')
_DYNAMIC = ('newmark', 'generalized_alpha')
_ELEMENT_BLOCKS = 8              # local K, M, K_G, T_c, W and global K, M, K_G (12 x 12 float64) per element
_PYTHON_CALLS_PER_SOLVE = 80     # loads, factor solve, outputs (guess)
_FACTOR_FILL = 4.0               # SuperLU L + U entries per stored K entry of a frame (guess: sparse joint graphs)
_DENSE_EIGEN_DOFS = 600          # frame.DENSE_BUCKLING_DOFS (line_fem.DENSE_EIGEN_DOFS is below it)

_NEWTON_ITERATIONS = 8           # iterations per load step of the time estimate (guess)
# as the shell's
_NEWTON_SETTINGS = ('load_steps', 'newton_tolerance', 'max_iterations', 'max_cuts', 'load_path_scales')

_SETTINGS = (
    Param('theory', 'choice', 'euler_bernoulli', label='Beam theory', choices=THEORIES,
          help='euler_bernoulli: plane sections stay normal to the member axis (Hermite cubic); timoshenko: shear '
               'deformation with the shear areas G A_y, G A_z (exact two-node interdependent interpolation element, no '
               'locking). Mass and geometric stiffness are the Hermite forms with either.',
          tip='Euler-Bernoulli for slender members; Timoshenko adds shear deformation for short, deep members.'),
) + tuple(param for param in _BEAM_SETTINGS
          if param.name not in ('theory', 'area', 'second_moment', 'shear_correction')) + (
    Param('rotary_inertia', 'bool', True, label='Rotary inertia',
          help='Add the rotary inertia rho I_y, rho I_z of the sections to the consistent mass (eigenfrequency, '
               'dynamics); the torsional inertia rho (I_y + I_z) is always there. Off reproduces the classical '
               'Euler-Bernoulli frequencies (the beam type keeps it for Timoshenko only).',
          tip='Includes the turning inertia of the cross-sections in vibrations. Matters only for short, deep '
              'members.'),
    Param('large_rotation', 'bool', False, label='Large rotations',
          help='Equilibrium of the deformed frame with rotations of any size (corotational elements, finite rotations '
               'in space frames, Newton with load steps): P-delta, snap-through up to the limit point (beyond it: '
               'load_path study), members that roll up. Strains stay small, loads keep their direction and size (dead '
               'loads). Stationary, load_path and quasi_static studies; pinned member ends in plane frames only. An '
               'unstable equilibrium is refused (a load_path study shows it).',
          tip='Tick when members turn by more than about 0.1 rad or when axial forces come near the buckling load.\n\n'
              'Use several elements per span: each should bend by less than about 0.3 rad.'),
) + tuple(replace(param, visible_if=(('large_rotation', (True,)),)) for param in _SHELL_SETTINGS
          if param.name in _NEWTON_SETTINGS)


# ---- section and member parameters ----
def _section_param(name, label, unit, default, help_text, tip, optional=False):
    return Param(name, 'float', default, label=label, unit=unit, min=0.0, min_exclusive=True, optional=optional,
                 help=help_text, tip=tip)


_SECTION_PARAMS = (
    Param('kind', 'choice', 'beam', label='Member kind', choices=MEMBER_KINDS,
          choice_labels=(('beam', 'Beam (bending, axial, torsion)'), ('truss', 'Truss bar (axial force only)')),
          help="beam: axial E A, torsion G J and bending in both local planes; truss: E A only, one element, pinned at "
               'both ends (transverse member loads reach the ends as forces, the in-span moment of a simply supported '
               'bar is in the outputs).',
          tip='Beam members carry bending; truss bars carry only a pull or a push.'),
    _section_param('area', 'Cross-section area', 'm^2', 1e-3, 'A of the whole section (E A, rho A).',
                   'Area of the member cross-section.\n\nRectangle b x h: b h.'),
    _section_param('second_moment_y', 'Second moment about local y', 'm^4', 1e-7,
                   'I_y: bending in the plane of the member axis and its local z axis (deflection along local z). '
                   'Space frames only (any value > 0 in 2D).',
                   'Bending stiffness about the local y axis (3D models).'),
    _section_param('second_moment_z', 'Second moment about local z', 'm^4', 1e-6,
                   'I_z: bending in the plane of the member axis and its local y axis (deflection along local y); the '
                   'in-plane bending of a plane frame.',
                   'Bending stiffness about the local z axis; in a 2D model the in-plane bending.\n\nRectangle b x h '
                   '(h in the plane): b h^3 / 12.'),
    _section_param('torsion_constant', 'Torsion constant', 'm^4', 1e-7,
                   'St Venant J of G J (space frames; any value > 0 in 2D). Circle: pi r^4 / 2; thin rectangle b t^3 '
                   '/ 3.',
                   'Twisting stiffness of the section (3D models).'),
    _section_param('shear_area_y', 'Shear area y', 'm^2', None,
                   'A_y of the Timoshenko shear stiffness G A_y in the local x-y plane; null = 5/6 A (rectangle).',
                   'Effective shear area for in-plane shear deformation; empty uses 5/6 of the area.', optional=True),
    _section_param('shear_area_z', 'Shear area z', 'm^2', None,
                   'A_z of the Timoshenko shear stiffness G A_z in the local x-z plane; null = 5/6 A.',
                   'Effective shear area for out-of-plane shear deformation (3D); empty uses 5/6 of the area.',
                   optional=True),
    Param('reference_x', 'float', 0.0, label='Reference vector x', unit='1',
          help='Space frames: the member local y axis lies in the plane of the member and this vector (local z = x '
               'cross y); a member parallel to it takes global z (global x when it lies along z). Plane frames: '
               'unused (local z = global z).',
          tip='Direction that fixes how the cross-section is turned (3D models).'),
    Param('reference_y', 'float', 0.0, label='Reference vector y', unit='1', help='y of the reference vector.',
          tip='Direction that fixes how the cross-section is turned (3D models).'),
    Param('reference_z', 'float', 1.0, label='Reference vector z', unit='1', help='z of the reference vector.',
          tip='Direction that fixes how the cross-section is turned (3D models).'),
    Param('release_start', 'choice', 'rigid', label='Start joint', choices=RELEASES,
          help='rigid: the member is welded to its start node; pinned: the bending moments (about local y and z) are '
               'released there (torsion is still carried in 3D). Beam members only.',
          tip='How the start of the member is joined: rigidly, or by a hinge that carries no bending moment.'),
    Param('release_end', 'choice', 'rigid', label='End joint', choices=RELEASES,
          help='As release_start at the member end.',
          tip='How the end of the member is joined: rigidly, or by a hinge that carries no bending moment.'),
    Param('n_elements', 'int', 1, label='Elements per span', unit='1', min=1.0,
          help='Elements between consecutive nodes of the member (nodal and uniform loads are exact with 1; modes '
               'and buckling converge as h^4: about 10 per span for the first few). Trusses: 1.',
          tip='How many pieces each span of the member is cut into; more give better vibration and buckling results.'),
)
_SECTION_NAMES = tuple(param.name for param in _SECTION_PARAMS)
_MEMBER_TABLE = Param('members', 'table', ((0.0, 0.0, 0.0, 1.0, 0.0, 0.0),), label='Members', unit='m',
                      columns=(('x0', 'm'), ('y0', 'm'), ('z0', 'm'), ('x1', 'm'), ('y1', 'm'), ('z1', 'm')),
                      help='One member per row from (x0, y0, z0) to (x1, y1, z1) [m] in model coordinates (2D models: '
                           'z0 = z1 = 0). Rows are named <feature>[k] (k from 1) in the member_forces table.',
                      tip='Start and end coordinates of each member, one row per member.')
_MEMBER_SECTION_NAMES = ('area', 'second_moment_y', 'second_moment_z', 'torsion_constant')
_MEMBER_SECTIONS = (
    Param('rectangles', 'table', None, label='Rectangular sections', optional=True, min=0.0, min_exclusive=True,
          columns=(('thickness', 'm'), ('depth', 'm')),
          help='Solid rectangles in place of area, second moments and torsion constant: thickness along the local y '
               'axis (2D: in the plane), depth along local z (2D: out of it). One row per member, or one row for all. '
               'A = t d, I_z = d t^3 / 12, I_y = t d^3 / 12, J of the rectangle. In 2D, members wide out of the plane '
               '(plane strain) need E / (1 - nu^2) as youngs_modulus.',
          tip='Thickness and depth of each member, one row per member or one row for all members; the other section '
              'values then follow.'),
    Param('member_sections', 'table', None, label='Sections per member', optional=True, min=0.0, min_exclusive=True,
          columns=tuple((name, 'm^2' if name == 'area' else 'm^4') for name in _MEMBER_SECTION_NAMES),
          help='Section constants of every member in place of the shared ones: one row per member.',
          tip='Cross-section values of each member, one row per member, for members that differ.'))


def _section_of(values):
    return frame_section(values['area'], values['second_moment_y'], values['second_moment_z'],
                         values['torsion_constant'], values['shear_area_y'], values['shear_area_z'])


def _table_sections(values) -> list:
    """The FrameSection of every row of a member_table; ValueError for tables of another length."""
    rectangles, sections, count = values['rectangles'], values['member_sections'], len(values['members'])
    if rectangles is None and sections is None:
        return [_section_of(values)] * count
    if rectangles is not None and sections is not None:
        raise ValueError('set rectangles or member_sections, not both')
    if sections is not None:
        if len(sections) != count:
            raise ValueError(f'member_sections has {len(sections)} row(s) for {count} member(s)')
        return [frame_section(*row) for row in sections]
    if len(rectangles) not in (1, count):
        raise ValueError(f'rectangles has {len(rectangles)} row(s) for {count} member(s): one for all, or one per '
                         'member')
    found = [rectangle_section(*row) for row in rectangles]
    return found * count if len(found) == 1 else found


def _member_options(values) -> dict:
    return {'section': _section_of(values),
            'reference': (values['reference_x'], values['reference_y'], values['reference_z']),
            'kind': values['kind'], 'release_start': values['release_start'], 'release_end': values['release_end'],
            'n_elements': values['n_elements']}


def _position(ctx, name):
    """(x, y, z) [m] of a point object (2D: z = 0)."""
    if ctx.dimensions == 3:
        return ctx.point_position(name)
    return (*ctx.point(name), 0.0)


# ---- applies ----
def _apply_member(ctx, solver, feature_spec, values, selection):
    options = _member_options(values)
    members = []
    for name in selection.objects:
        x0, y0, x1, y1 = ctx.line(name)
        z = ctx.height(name) if ctx.dimensions == 3 else 0.0
        members.append(solver.add_member(name, (x0, y0, z), (x1, y1, z), **options))
    return solver.add_members(feature_spec.name, members)


def _apply_member_table(ctx, solver, feature_spec, values, selection):
    options = _member_options(values)
    members = [solver.add_member(f'{feature_spec.name}[{number}]', row[:3], row[3:], **{**options, 'section': section})
               for number, (row, section) in enumerate(zip(values['members'], _table_sections(values)), start=1)]
    return solver.add_members(feature_spec.name, members)


def _points(ctx, selection):
    return [(name, _position(ctx, name)) for name in selection.objects]


_SETTLEMENTS = {'fixed': DISPLACEMENT_NAMES, 'pinned': DISPLACEMENT_NAMES[:3], 'roller': ('displacement',)}


def _support_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        if kind == 'spring_support':
            return solver.add_spring_support(feature_spec.name, _points(ctx, selection),
                                             [values[name] for name in _SPRING_NAMES])
        if kind == 'guided':
            return solver.add_support(feature_spec.name, _points(ctx, selection), kind, values['axis'])
        return solver.add_support(feature_spec.name, _points(ctx, selection), kind, values.get('normal', 'y'),
                                  settlement_values(ctx, values, _SETTLEMENTS[kind], _time_function),
                                  values[CONSTANT_LOAD])
    return apply


def _stop_of(values):
    gap, smoothing = values['gap'], values['smoothing_travel']
    if smoothing is None:
        if not gap > 0.0:
            raise ValueError('a stop without a gap needs its smoothing_travel')
        smoothing = STOP_SMOOTHING * gap
    return stop_curve(gap, values['stiffness'], smoothing)


_CURVES = {_STOP: _stop_of, _CURVED_SPRING: lambda values: table_curve(values['curve'])}


def _link_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        points = _points(ctx, selection)
        direction = [values[f'direction_{axis}'] for axis in 'xyz']
        if values['between'] == NODE_LINK and len(points) == 2:
            first, second = (point[1] for point in points)
            sign = 1.0 if kind == _STOP else -1.0   # a stop closes, a spring lengthens
            direction = [sign * (b - a) for a, b in zip(first, second)]
        return solver.add_link(feature_spec.name, STOP if kind == _STOP else TABLE, values['between'], points,
                               direction, _CURVES[kind](values))
    return apply


def _link_result(session, solver, link, feature_spec, options):
    rows = solver.link_rows(link)
    return {'kind': 'table', 'columns': ['feature', 'point', 'travel', 'F_along'], 'units': ['', '', 'm', 'N'],
            'rows': rows, 'travel': max(row[2] for row in rows), 'F_along': float(sum(row[3] for row in rows))}


def _validate_link(vctx, physics_spec, feature_spec, values):
    issues = list(validate_points_inside(vctx, physics_spec, feature_spec, values))
    path = feature_path(physics_spec, feature_spec)
    if not (physics_spec.settings or {}).get('large_rotation'):
        issues.append(Issue('error', path, 'its force is not proportional to its travel: switch large_rotation on (the '
                                           'solve then iterates; stationary, load_path and quasi_static '
                                           'time_dependent studies)'))
    count = len(vctx.objects(feature_spec.selection))
    if values['between'] == NODE_LINK and count != 2:
        issues.append(Issue('error', path, f'between nodes: select two points, got {count}'))
    if values['between'] == GROUND_LINK:
        direction = [values[f'direction_{axis}'] for axis in 'xyz']
        if vctx.spec.dimensions == 2 and direction[2] != 0.0:
            issues.append(Issue('error', path, 'direction_z must be 0 in a 2D plane frame'))
        elif not any(direction):
            issues.append(Issue('error', path, 'between ground: the direction has no length'))
    try:
        _CURVES[feature_spec.type](values)
    except ValueError as exc:
        issues.append(Issue('error', path, str(exc)))
    return issues


def _validate_member_table(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    try:
        _table_sections(values)
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    given = feature_spec.params if isinstance(feature_spec.params, dict) else {}
    table = next((name for name in ('rectangles', 'member_sections') if values[name] is not None), None)
    unread = [name for name in (*_MEMBER_SECTION_NAMES, 'shear_area_y', 'shear_area_z')
              if table and given.get(name) is not None]
    if unread:
        return [Issue('error', path, f"{', '.join(unread)}: not read beside {table} (shear areas are then 5/6 A); "
                                     'remove the one or the other')]
    return []


def _support_result(session, solver, support, feature_spec, options):
    table = harmonic_support_result(solver, support)
    if table is not None:
        return table
    rows = solver.support_rows(support)
    axes = ['x', 'y', 'z'] if solver.space else ['x', 'y']
    columns = ['feature', *axes, *solver.force_columns]
    units = ['', *(['m'] * len(axes)), *(FORCE_UNITS[FORCE_NAMES.index(name)] for name in solver.force_columns)]
    totals = {name: float(sum(row[1 + len(axes) + index] for row in rows))
              for index, name in enumerate(solver.force_columns)}
    return {'kind': 'table', 'columns': columns, 'units': units, 'rows': rows, **totals}


def _apply_nodal_load(ctx, solver, feature_spec, values, selection):
    solver.add_nodal_load(feature_spec.name, _points(ctx, selection),
                          [_time_function(ctx, values[name]) for name in FORCE_NAMES], values['constant_load'])


def _named_members(values, selection):
    """Drawn members and member features a load selects; None = every member."""
    return list(selection.objects) + list(values['member_features']) or None


def _apply_thermal_load(ctx, solver, feature_spec, values, selection):
    solver.add_thermal_load(_named_members(values, selection), *(
        values[name] for name in ('temperature_change', 'temperature_gradient_y', 'temperature_gradient_z')),
        _time_function(ctx, values['time_factor']))


def _apply_member_load(ctx, solver, feature_spec, values, selection):
    solver.add_member_load(_named_members(values, selection), [values[name] for name in ('q_x', 'q_y', 'q_z')],
                           _time_function(ctx, values['time_factor']), values['constant_load'])


def _apply_self_weight(ctx, solver, feature_spec, values, selection):
    solver.add_self_weight([values[name] for name in ('g_x', 'g_y', 'g_z')],
                           _time_function(ctx, values['time_factor']), values['constant_load'])


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"frame_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    name = selection.objects[0]
    return solver.add_probe(name, _position(ctx, name), values['component'], feature_spec.name)


def _probe_result(session, solver, probe, feature_spec, options):
    unit = 'm' if probe.field_component == 'u_abs' else DISPLACEMENT_UNITS[
        DISPLACEMENT_NAMES.index(probe.field_component)]
    return probe_result(probe, unit=unit)


def _apply_frequency_probe(ctx, solver, feature_spec, values, selection):
    name = selection.objects[0]
    return solver.add_frequency_probe((name, _position(ctx, name)), DISPLACEMENT_NAMES[:ctx.dimensions])


def _apply_marker(ctx, solver, feature_spec, values, selection):
    return FrameMarker()


def _member_forces_result(session, solver, marker, feature_spec, options):
    columns = solver.section_columns
    return {'kind': 'table', 'columns': ['member', 'element', 'end', 'position', *columns],
            'units': ['', '', '', 'm', *(SECTION_FORCE_UNITS[SECTION_FORCE_NAMES.index(name)] for name in columns)],
            'rows': solver.member_force_rows()}


def _frame_shape_result(session, solver, marker, feature_spec, options):
    import numpy as np
    displacement = solver.nodal_displacements()
    rows = [[node + 1, *(float(value) for value in solver.node_xyz[node]), *(float(value) for value in values)]
            for node, values in enumerate(displacement)]
    return {'kind': 'table', 'columns': ['node', 'x', 'y', 'z', *DISPLACEMENT_NAMES],
            'units': ['', 'm', 'm', 'm', *DISPLACEMENT_UNITS], 'rows': rows, 'figure': 'frame',
            'nodes': np.array(solver.node_xyz, dtype=np.float64),
            'segments': np.array(solver.element_nodes, dtype=np.int32),
            'displacement': np.array(displacement, dtype=np.float64),
            'local_axes': np.array(solver.axes, dtype=np.float64),
            'truss': np.array(solver.element_truss, dtype=bool), **solver.large_shape(),
            'section_forces': np.array(solver.element_section_forces(), dtype=np.float64),
            'space': int(solver.space), 'state_label': solver.time_label() or 'static state'}


def _time_param(name, label, unit, help_text, tip, default=0.0):
    return Param(name, 'float', default, label=label, unit=unit, time_dependent=True, help=help_text, tip=tip)


_LOAD_PARAMS = (
    _time_param('F_x', 'Force x', 'N', 'Force along global +x (may use t).', 'Force along x.'),
    _time_param('F_y', 'Force y', 'N', 'Force along global +y (may use t).', 'Force along y.'),
    _time_param('F_z', 'Force z', 'N', 'Force along global +z (may use t); 0 in 2D models.', 'Force along z (3D).'),
    _time_param('M_x', 'Moment x', 'N*m', 'Moment about global x (may use t); 0 in 2D models.',
                'Moment about x (3D).'),
    _time_param('M_y', 'Moment y', 'N*m', 'Moment about global y (may use t); 0 in 2D models.',
                'Moment about y (3D).'),
    _time_param('M_z', 'Moment z', 'N*m', 'Counterclockwise moment about global z (may use t).', 'Moment about z.'),
    FRAME_CONSTANT_LOAD_PARAM,
)
_SPRING_NAMES = ('k_x', 'k_y', 'k_z', 'k_rotation_x', 'k_rotation_y', 'k_rotation_z')
_SPRING_PARAMS = tuple(
    Param(name, 'float', 0.0, label=label, unit=unit, soft_min=0.0, soft_consequence=NEGATIVE_SPRING_CONSEQUENCE,
          help=f'{text} (0 = none); 2D models: {zero}.',
          tip=f'{text}.')
    for name, label, unit, text, zero in (
        ('k_x', 'Spring x', 'N/m', 'Translational spring to ground along x', 'any'),
        ('k_y', 'Spring y', 'N/m', 'Translational spring to ground along y', 'any'),
        ('k_z', 'Spring z', 'N/m', 'Translational spring to ground along z', '0'),
        ('k_rotation_x', 'Rotational spring x', 'N*m/rad', 'Rotational spring about x', '0'),
        ('k_rotation_y', 'Rotational spring y', 'N*m/rad', 'Rotational spring about y', '0'),
        ('k_rotation_z', 'Rotational spring z', 'N*m/rad', 'Rotational spring about z', 'any')))
_SUPPORT_TEXT = (" Result 'table' [feature, x, y(, z), forces]: one row per node with the force and moment components "
                 '(2D: F_x, F_y, M_z; 3D: F_x .. M_z, global axes) the support exerts on the frame at the end of the '
                 'last solve (with dynamics the inertia and damping forces too); extras F_x ... the sums over the rows '
                 '(moments summed as they are, not about a common point). frequency_response: those sums as complex '
                 'amplitudes per frequency (F_x_re, F_x_im, ...).')
_POINT_TEXT = ('A point inside a member becomes a node there (an interior support); a point on no member is an '
               'error.')


def _support_feature(kind, label, summary, held_text, params=()):
    if kind in _SETTLEMENTS:
        params = (*params, *settlement_params(_SETTLEMENTS[kind]), FRAME_CONSTANT_SUPPORT_PARAM)
        held_text += SETTLEMENT_TEXT
    return FeatureType(kind, label, 'boundary_condition', 'point', params=params, object_kinds=('point',),
                       result_kind='table', summary=summary,
                       description=f'At the nodes of the selected points: {held_text}. {_POINT_TEXT}{_SUPPORT_TEXT}',
                       apply=_support_apply(kind), result=_support_result, validate=validate_points_inside,
                       grids=(TENSOR_MESH,))


def _link_feature(kind, label, summary, description, direction, params):
    motion = 'the way to the stop' if kind == _STOP else 'the direction in which its travel counts as positive'
    return FeatureType(
        kind, label, 'boundary_condition', 'point', object_kinds=('point',), result_kind='table', summary=summary,
        params=(Param('between', 'choice', GROUND_LINK, label='Between', choices=(GROUND_LINK, NODE_LINK),
                      choice_labels=((GROUND_LINK, 'Each point and the ground'), (NODE_LINK, 'Two points')),
                      help='ground: every selected point against a fixed place, along the direction given here; nodes: '
                           'the two selected points against each other, along the line between them in the drawing.',
                      tip='Whether the points act against something fixed or against each other.'),
                *(Param(f'direction_{axis}', 'float', value, label=f'Direction {axis}', unit='1',
                        visible_if=(('between', (GROUND_LINK,)),),
                        help=f'{axis} of a vector (any length): {motion}. between ground only.',
                        tip=f'The {axis} part of {motion}.') for axis, value in zip('xyz', direction)), *params),
        description=(f'{description} The force keeps its direction while the frame turns: nodes that slide past each '
                     'other carry it as frictionless plates do. Needs large_rotation (stationary, load_path, '
                     f'quasi_static time_dependent). {_POINT_TEXT} '
                     "Result 'table' [feature, point, travel, F_along], one row per point or pair; extras travel "
                     '(the largest) and F_along (the sum). equilibrium_path: column <name>_F_along.'),
        apply=_link_apply(kind), result=_link_result, validate=_validate_link, grids=(TENSOR_MESH,))


_MEMBER_FEATURES_PARAM = Param('member_features', 'names', (), label='Member features',
                               help='Member / member_table features whose members also carry the load.',
                               tip='Member groups loaded besides the selected lines.')

_FEATURES = (
    FeatureType('member', 'Members (drawn lines)', 'domain_condition', 'line', params=_SECTION_PARAMS,
                object_kinds=('line',),
                summary='Makes each selected line a frame member with this cross-section.',
                description='Every selected line object is a straight member (3D models: at its z height) with these '
                            'section constants and joints; member ends that meet are one node. Material (E, nu, rho) '
                            'from the cell at each element midpoint.',
                apply=_apply_member, validate=None, grids=(TENSOR_MESH,)),
    FeatureType('member_table', 'Members (table)', 'domain_condition', None,
                params=(_MEMBER_TABLE, *_SECTION_PARAMS, *_MEMBER_SECTIONS),
                summary='Adds frame members given by their end coordinates, such as columns and braces in 3D.',
                description='One member per table row with these section constants and joints (the way to draw '
                            'columns and inclined members of a space frame: line objects lie at one height). Member '
                            'ends that meet are one node. Members of different sections: rectangles or '
                            'member_sections, one row per member.',
                apply=_apply_member_table, validate=_validate_member_table, grids=(TENSOR_MESH,)),
    _support_feature('fixed', 'Fixed support', 'Clamps the frame at the selected points: no displacement, no rotation.',
                     'Holds every displacement and rotation'),
    _support_feature('pinned', 'Pinned support', 'Holds the frame in place at the selected points but lets it rotate.',
                     'Holds the translations (2D: u_x, u_y; 3D: u_x, u_y, u_z)'),
    _support_feature('roller', 'Roller support', 'Holds the frame against motion along one direction only.',
                     'Holds the translation along normal',
                     params=(Param('normal', 'choice', 'y', label='Held direction', choices=ROLLER_NORMALS,
                                   help='Global axis of the held translation (z: 3D models only).',
                                   tip='The direction in which the support stops the frame.'),)),
    _support_feature('spring_support', 'Spring support', 'Connects the selected points to the ground by springs.',
                     'Springs to ground (global axes)', params=_SPRING_PARAMS),
    _support_feature('guided', 'Guided support',
                     'Lets the frame slide along one axis at the selected points, without turning.',
                     'Holds every rotation and every translation but the one along axis (a slider, or a mirror plane '
                     'parallel to axis)',
                     params=(Param('axis', 'choice', 'y', label='Free direction', choices=ROLLER_NORMALS,
                                   help='Global axis of the free translation (z: 3D models only).',
                                   tip='The direction in which the frame can slide.'),)),
    _link_feature(_STOP, 'Stop', 'Stops the motion of a point after a gap, or two points that come together.',
                  'A one-sided spring: no force until the travel has closed the gap, then a stiff push back.',
                  (0.0, -1.0, 0.0), (
                      Param('gap', 'float', 1e-3, label='Gap', unit='m', min=0.0,
                            help='Travel before the first contact: of the point along the direction, or by which the '
                                 'two points approach each other.',
                            tip='How far the point moves freely before it touches.'),
                      Param('stiffness', 'float', 1e6, label='Contact stiffness', unit='N/m', min=0.0,
                            min_exclusive=True,
                            help='k of the stop: a force F presses it in by F / k + smoothing_travel / 2. Take some '
                                 '100 times the stiffness of the frame there; a much larger one only makes the path '
                                 'follow a sharper corner.',
                            tip='How hard the stop is: the larger, the less it gives way.'),
                      Param('smoothing_travel', 'float', None, label='Smoothing travel', unit='m', optional=True,
                            min=0.0, min_exclusive=True,
                            help='w: behind the gap the force grows as k x^2 / (2 w) over the first w of travel x, '
                                 'then as k (x - w / 2), so that it starts without a kink. null: '
                                 f'{STOP_SMOOTHING:g} x gap (a gap of 0 needs a value).',
                            tip='The travel over which the contact becomes stiff; empty uses '
                                f'{100 * STOP_SMOOTHING:g} % of the gap.'))),
    _link_feature(_CURVED_SPRING, 'Spring with a force curve',
                  'A spring whose force is given by a table of force over travel, for example a measured one.',
                  'A spring on a force-travel curve. Ground: a positive force pushes the point back against the '
                  'direction; two points: the travel is their lengthening, a positive force pulls them together.',
                  (0.0, 1.0, 0.0), (
                      Param('curve', 'table', ((0.0, 0.0), (1e-3, 1.0)), label='Force over travel',
                            columns=(('travel', 'm'), ('force', 'N')),
                            help='Rows with increasing travel that reach over travel 0, where the force must be 0. '
                                 'Smooth monotone cubics between the rows (no overshoot); beyond both ends, so also '
                                 'for negative travel when the first row is travel 0, straight on with the slope at '
                                 'the end: give rows on both sides. Falling forces are allowed.',
                            tip='Travel and force of the spring, one row per point of its curve, starting at or '
                                'before travel 0.'),)),
    FeatureType('nodal_load', 'Nodal load', 'source', 'point', params=_LOAD_PARAMS, object_kinds=('point',),
                summary='Applies a force and a moment at points of the frame.',
                description='Force and moment (global axes, expressions of t evaluated at the end of each step) at the '
                            f'node of each selected point. {_POINT_TEXT} A moment on a node joined only by truss '
                            'members or pinned ends is an error.',
                apply=_apply_nodal_load, validate=validate_points_inside, grids=(TENSOR_MESH,)),
    FeatureType('member_load', 'Member load', 'domain_condition', 'line', object_kinds=('line',), min_entities=0,
                params=(Param('q_x', 'float', 0.0, label='Load x', unit='N/m', help='Load per member length along '
                              'global +x.', tip='Force per length along x.'),
                        Param('q_y', 'float', -1e3, label='Load y', unit='N/m', help='Load per member length along '
                              'global +y.', tip='Force per length along y.'),
                        Param('q_z', 'float', 0.0, label='Load z', unit='N/m', help='Load per member length along '
                              'global +z (0 in 2D models).', tip='Force per length along z (3D).'),
                        _time_param('time_factor', 'Time factor', '1', 'Multiplies q (may use t).',
                                    'Scales the load in time.', default=1.0),
                        FRAME_CONSTANT_LOAD_PARAM, _MEMBER_FEATURES_PARAM),
                summary='Applies a uniform force per length on members.',
                description='Uniform load per length of member (global axes) on the selected drawn members and the '
                            'members of member_features; an empty selection and no member_features: every member. '
                            'Consistent element loads (exact end forces and in-span section forces).',
                apply=_apply_member_load, grids=(TENSOR_MESH,)),
    thermal_load_feature(
        params=(Param('temperature_change', 'float', 0.0, label='Temperature change', unit='K',
                      help='T minus the temperature free of thermal strain, at the centroid of the section.',
                      tip='How much hotter the members are than when they were joined.'),
                Param('temperature_gradient_y', 'float', 0.0, label='Gradient along local y', unit='K/m',
                      help='dT/dy over the section along the local y axis (2D: in the plane, 90 degrees '
                           'counterclockwise from the member direction); free curvature dtheta_z/dx = -alpha dT/dy. '
                           'Truss bars: no effect.',
                      tip='How much hotter the section gets per metre along its local y axis; the member bows '
                          'towards the hot side.'),
                Param('temperature_gradient_z', 'float', 0.0, label='Gradient along local z', unit='K/m',
                      help='dT/dz along the local z axis (space frames; 0 in 2D models); free curvature dtheta_y/dx = '
                           '+alpha dT/dz.',
                      tip='How much hotter the section gets per metre along its local z axis (3D models).')),
        where='on the selected drawn members and the members of member_features (nothing selected: every member)',
        target='line', apply=_apply_thermal_load, extra_params=(_MEMBER_FEATURES_PARAM,), object_kinds=('line',),
        min_entities=0),
    FeatureType('self_weight', 'Self-weight', 'domain_condition', None,
                params=(Param('g_x', 'float', 0.0, label='Gravity x', unit='m/s^2', help='Gravity along x.',
                              tip='Gravity along x.'),
                        Param('g_y', 'float', -9.81, label='Gravity y', unit='m/s^2',
                              help='Gravity along y (2D: usually -9.81; 3D models with z up: 0).',
                              tip='Gravity along y.'),
                        Param('g_z', 'float', 0.0, label='Gravity z', unit='m/s^2',
                              help='Gravity along z (3D models with z up: -9.81; 0 in 2D).', tip='Gravity along z.'),
                        _time_param('time_factor', 'Time factor', '1', 'Multiplies the weight (may use t).',
                                    'Scales the weight in time.', default=1.0), FRAME_CONSTANT_LOAD_PARAM),
                summary='Loads every member with its own weight.',
                description='rho A g per member length on every member (rho of the element midpoint cells; needs rho '
                            '> 0).',
                apply=_apply_self_weight, grids=(TENSOR_MESH,)),
    FeatureType('frame_probe', 'Frame probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'u_abs', label='Quantity', choices=PROBE_COMPONENTS,
                              help='Displacement / rotation component (global axes) of the node at the point.',
                              tip='Which quantity to record.'),),
                result_kind='timeseries',
                summary='Records a displacement or rotation of a frame node at every solve or time step.',
                description=f"Result 'timeseries' of the node at the point. {_POINT_TEXT}",
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=(TENSOR_MESH,)),
    FeatureType('member_forces', 'Member forces', 'monitor', None, result_kind='table',
                summary='Lists the axial force, shear forces and moments at the ends of every member piece.',
                description="Result 'table': one row per element end [member, element (1-based), end (start / end), "
                            'position along the member from its start (m), section forces in local axes]: 2D '
                            'axial_force, shear_force_y, bending_moment_z (the beam type N, V, M); 3D also '
                            'shear_force_z, torsion_moment, bending_moment_y (frame module header signs), of the shown '
                            'state. large_rotation: in the axes turned with each element.',
                apply=_apply_marker, result=_member_forces_result, grids=(TENSOR_MESH,)),
    FeatureType('frame_shape', 'Frame shape', 'monitor', None, result_kind='table',
                summary='The frame drawn in 3D with its deformed shape, and the node displacements.',
                description="Result 'table': one row per node [node, x, y, z, u_x, u_y, u_z, rotation_x, rotation_y, "
                            "rotation_z] of the shown state; extras figure 'frame' (its PNG is the line drawing, 3D "
                            'for space frames: undeformed members grey, the magnified deformed shape (Hermite curves) '
                            'coloured by |u|), nodes (n, 3), segments int32 (m, 2) element node indices, displacement '
                            '(n, 6), local_axes (m, 3, 3) rows e1, e2, e3, truss bool (m,), section_forces (m, 2, 6) '
                            'at the element ends, space, state_label; with large_rotation also deformed_axes (m, 3, 3) '
                            'and end_rotations (m, 2, 3), the turned element frames and the end rotations against the '
                            'chords in them (drawn at true size). Rotations of a space frame are then rotation '
                            'vectors (axis x angle up to pi).',
                apply=_apply_marker, result=_frame_shape_result, grids=(TENSOR_MESH,)),
    frequency_probe_feature(_apply_frequency_probe, DISPLACEMENT_NAMES[:3], (TENSOR_MESH,)),
    resonance_table_feature((TENSOR_MESH,)),
    mode_shapes_feature((TENSOR_MESH,), 'every element a square tube of the section area, its half width clipped to '
                                        '0.2 % - 5 % of the frame size so that slender members stay visible; released '
                                        'ends turn by their own rotation'),
    buckling_table_feature((TENSOR_MESH,)),
    *load_path_features('frame_probe', (TENSOR_MESH,), 'forces [N] and moments [N m], as its own table'),
)
_FEATURES = with_constant_loads(_FEATURES, (*_SCALED_LOADS, 'thermal_load'),
                                supports=tuple(_SETTLEMENTS))
_FEATURES = with_reaction_history(_FEATURES, _support_result, (TENSOR_MESH,), also=(_STOP, _CURVED_SPRING))


# ---- validation ----
def _enabled(physics_spec, types):
    return [feature for feature in physics_spec.features if feature.enabled and feature.type in types]


def _feature_values(vctx, physics_spec, feature):
    feature_type = next(item for item in _FEATURES if item.name == feature.type)
    return vctx.values(feature_type.params, feature.params)


def _plain(raw, vctx):
    try:
        return plain_value(raw, vctx.parameters)
    except (ValueError, TypeError):
        return None


def _moved_supports(vctx, physics_spec) -> list:
    """Names of the supports whose prescribed displacement a load path scales."""
    return [feature.name for feature in _enabled(physics_spec, tuple(_SETTLEMENTS))
            if not (feature.params or {}).get(CONSTANT_LOAD)
            and any(_plain((feature.params or {}).get(name, 0.0), vctx) != 0.0 for name in _SETTLEMENTS[feature.type])]


def _validate(vctx, physics_spec, settings_values):
    """Members and supports present, a drawn line in one member feature only, member ends inside the domain, the plane
    of 2D models, truss elements, member_features names, stiffness and density of the materials."""
    vctx = background_context(vctx, physics_spec)
    path = ('physics', physics_spec.name)
    issues = []
    dimensions = vctx.spec.dimensions
    members = _enabled(physics_spec, _MEMBER_TYPES)
    if not members:
        issues.append(Issue('error', path, 'a frame needs members: add a member feature (drawn line objects) or a '
                                           'member_table feature'))
    if not _enabled(physics_spec, _SUPPORT_TYPES):
        issues.append(Issue('error', path, 'a frame needs a support (fixed, pinned, roller, guided or spring_support '
                                           'at points on it)'))
    owner = {}
    size = vctx.domain_size
    for feature in members:
        fpath = feature_path(physics_spec, feature)
        values = _feature_values(vctx, physics_spec, feature)
        if values is not None and values['kind'] == 'truss' and values['n_elements'] != 1:
            issues.append(Issue('error', fpath, f"truss members are one element: set n_elements 1 (got "
                                                f"{values['n_elements']})"))
        ends = []
        if feature.type == 'member':
            for name in vctx.objects(feature.selection):
                if name in owner:
                    issues.append(Issue('error', fpath, f"line '{name}' is already a member of '{owner[name]}' (it "
                                                        'would count twice)'))
                owner[name] = feature.name
                shape = vctx.shapes.get(name)
                if shape is not None and shape.kind == 'line':
                    ends += [(name, shape.values['x0'], shape.values['y0']), (name, shape.values['x1'],
                                                                              shape.values['y1'])]
        elif values is not None:
            for number, row in enumerate(values['members'], start=1):
                label = f'{feature.name}[{number}]'
                ends += [(label, row[0], row[1]), (label, row[3], row[4])]
                if dimensions == 2 and (row[2] != 0.0 or row[5] != 0.0):
                    issues.append(Issue('error', fpath, f'{label}: a 2D model is a plane frame, z0 and z1 must be 0'))
                size_z = vctx.size_z
                if size_z is not None and not all(-1e-9 * size_z <= value <= size_z * (1 + 1e-9)
                                                  for value in (row[2], row[5])):
                    issues.append(Issue('error', fpath, f'{label}: z outside the domain [0, {size_z:.6g}] m'))
        if size is not None:
            slack = 1e-9 * max(size)
            for label, x, y in ends:
                if not (-slack <= x <= size[0] + slack and -slack <= y <= size[1] + slack):
                    issues.append(Issue('error', fpath, f"member '{label}' end ({x:.6g}, {y:.6g}) m lies outside the "
                                                        f'domain [0, {size[0]:.6g}] x [0, {size[1]:.6g}] m'))
    groups = {feature.name for feature in members}
    for feature in _enabled(physics_spec, ('member_load', THERMAL_LOAD_FEATURE)):
        values = _feature_values(vctx, physics_spec, feature)
        if values is not None:
            unknown = [name for name in values['member_features'] if name not in groups]
            if unknown:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"member_features {', '.join(unknown)} name no enabled member / member_table "
                                    f"feature; choose from {', '.join(sorted(groups)) or 'none'}"))
    if dimensions == 2:
        issues += _plane_issues(vctx, physics_spec)
    needs_mass = (vctx.study_type in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)
                  or bool(_enabled(physics_spec, ('self_weight',)))
                  or (vctx.study_type == TIME_DEPENDENT_STUDY and settings_values.get('time_integration') in _DYNAMIC))
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection:
            continue
        youngs = plain_value(properties.get('youngs_modulus'), vctx.parameters)
        if properties.get('youngs_modulus') is None or (youngs is not None and youngs <= 0.0):
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' needs youngs_modulus > 0 for the frame"))
        rho = plain_value(properties.get('rho'), vctx.parameters)
        if needs_mass and (properties.get('rho') is None or (rho is not None and rho <= 0.0)):
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' has no density rho > 0: the frame's {vctx.study_type} "
                                'study or self_weight needs the member mass'))
    if settings_values.get('large_rotation'):
        issues += _large_rotation_issues(vctx, physics_spec, settings_values, members)
    issues += load_path_issues(vctx, physics_spec, settings_values, 'large_rotation', 'frame_probe',
                               scaled_loads(vctx, physics_spec, _SCALED_LOADS)
                               + _moved_supports(vctx, physics_spec))
    issues += settlement_issues(vctx, physics_spec, settings_values, tuple(_SETTLEMENTS),
                                lambda raw: _plain(raw, vctx))
    issues += line_constant_issues(vctx, physics_spec, settings_values, _SETTLEMENTS, _SCALED_LOADS,
                                   {LOAD_PATH_STUDY: (*_SCALED_LOADS, *_SETTLEMENTS)})
    return issues + validate_thermal(vctx, physics_spec, settings_values)


def _large_rotation_issues(vctx, physics_spec, settings_values, members):
    """large_rotation: a static study, rigid beam ends in a space frame."""
    path = ('physics', physics_spec.name, 'settings', 'large_rotation')
    issues = []
    if vctx.study_type not in (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, LOAD_PATH_STUDY):
        issues.append(Issue('error', path, f'the {vctx.study_type} study is linear about the undeformed frame: switch '
                                           'large_rotation off (stationary, load_path and quasi_static '
                                           'time_dependent studies have it)'))
    elif vctx.study_type == TIME_DEPENDENT_STUDY and settings_values.get('time_integration') in _DYNAMIC:
        issues.append(Issue('error', path, 'large_rotation is static: set time_integration quasi_static (inertia of '
                                           'large rotations is not built)'))
    if vctx.spec.dimensions == 3:
        for feature in members:
            values = _feature_values(vctx, physics_spec, feature)
            if values is not None and values['kind'] == 'beam' and 'pinned' in (values['release_start'],
                                                                                values['release_end']):
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    'large_rotation with pinned member ends is built for plane frames only: use '
                                    'truss members or rigid ends'))
    return issues


def _plane_issues(vctx, physics_spec):
    """2D models: out-of-plane load, spring, gravity and roller values must be 0 / unused."""
    out_of_plane = {'nodal_load': ('F_z', 'M_x', 'M_y'), 'spring_support': ('k_z', 'k_rotation_x', 'k_rotation_y'),
                    'member_load': ('q_z',), 'self_weight': ('g_z',),
                    THERMAL_LOAD_FEATURE: ('temperature_gradient_z',), 'fixed': ('u_z', 'rotation_x', 'rotation_y'),
                    'pinned': ('u_z',)}
    issues = []
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        fpath = feature_path(physics_spec, feature)
        raw = feature.params if isinstance(feature.params, dict) else {}
        for name in out_of_plane.get(feature.type, ()):
            value = _plain(raw.get(name), vctx)
            if raw.get(name) is not None and (value is None or value != 0.0):
                issues.append(Issue('error', fpath, f'{name} = {raw.get(name)!r} acts out of the plane of a 2D plane '
                                                    'frame: set it to 0 (use a 3D model for a space frame)'))
        if feature.type == 'roller' and raw.get('normal') == 'z':
            issues.append(Issue('error', fpath, "roller normal 'z' holds nothing in a 2D plane frame: use x or y"))
        if feature.type == 'guided' and raw.get('axis') == 'z':
            issues.append(Issue('error', fpath, "guided axis 'z' leaves no motion in a 2D plane frame: use x or y"))
    return issues


# ---- factory ----
def _create(ctx, physics_spec, values):
    stepping = solid_study(ctx.spec, physics_spec.name) == TIME_DEPENDENT_STUDY
    return FramePhysics(ctx.domain, theory=values['theory'], rotary_inertia=values['rotary_inertia'],
                        stepping=stepping, time_integration=values['time_integration'], time_step=values['time_step'],
                        rho_infinity=values['rho_infinity'], rayleigh_alpha=values['rayleigh_alpha'],
                        rayleigh_beta=values['rayleigh_beta'], target_frequency=values['target_frequency'],
                        prestressed_modes=values['prestressed_modes'], large_rotation=values['large_rotation'],
                        **{name: values[name] for name in _NEWTON_SETTINGS})


# ---- estimates ----
def _count_elements(spec, physics_spec) -> tuple:
    """(elements, members) of the enabled member features (raw values; expressions count as 1 element per span)."""
    elements = members = 0
    for feature in _enabled(physics_spec, _MEMBER_TYPES):
        raw = feature.params if isinstance(feature.params, dict) else {}
        per_span = raw.get('n_elements', 1)
        per_span = int(per_span) if isinstance(per_span, (int, float)) and per_span >= 1 else 1
        if feature.type == 'member':
            try:
                count = len(expand_entities(spec, feature.selection))
            except (ValueError, KeyError, TypeError):
                count = 0
        else:
            rows = raw.get('members', _MEMBER_TABLE.default)
            count = len(rows) if isinstance(rows, (list, tuple)) else 0
        members += count
        elements += count * per_span
    return max(elements, 1), max(members, 1)


def _counts(context, mesh):
    """(elements, dofs, stored K entries, window cells) of the frame."""
    elements, members = _count_elements(context.spec, context.physics_spec)
    per_node = 6 if context.spec.dimensions == 3 else 3
    dofs = per_node * (elements + members)
    entries = elements * (2 * per_node) ** 2
    sides = mesh.npml_sides
    layers = max(1, int(getattr(mesh, 'nz', 1)) - sides.get('z_lo', 0) - sides.get('z_hi', 0))
    return elements, dofs, entries, window_cell_count(mesh) * layers


def _memory_estimate(settings_values, mesh, context):
    """Host: element blocks, the global K, M, C, K_G (CSR), the K_ff factor, a dense eigen pencil of a small frame,
    the cached rasterised fields; device: one rasterised field per read."""
    context = background_context(context, context.physics_spec)
    elements, dofs, entries, cells = _counts(context, mesh)
    items = [('frame: element blocks (K, M, K_G, condensation)', _ELEMENT_BLOCKS * 144 * FLOAT64_BYTES * elements),
             ('frame: global K, M, C, K_G (host CSR)', 4 * FLOAT64_CSR_ENTRY_BYTES * entries),
             ('frame: K_ff factor (SuperLU, host)', int(_FACTOR_FILL * FLOAT64_CSR_ENTRY_BYTES * entries)),
             ('frame: rasterised fields (host cache)', FLOAT32_BYTES * cells * sum(
                 info.available_in(context.spec.study.type) for info in FIELD_INFOS.values()))]
    if settings_values.get('large_rotation'):   # 30 working blocks, the tangent with its index maps, one factor
        items.append(('frame: Newton tangent and factor (large rotations, host)',
                      30 * 144 * FLOAT64_BYTES * elements
                      + int((3 + _FACTOR_FILL) * FLOAT64_CSR_ENTRY_BYTES * entries)))
    items += path_memory_items('frame', context, dofs)
    if context.spec.study.type in (EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY):
        dense = min(dofs, _DENSE_EIGEN_DOFS)
        items.append(('frame: dense eigen pencil (small frames)', 2 * FLOAT64_BYTES * dense * dense))
    items += constant_memory_items('frame', context, settings_values, entries)
    if context.spec.study.type == FREQUENCY_RESPONSE_STUDY:   # K_eta, scaled free blocks of K, K_eta, M, C, A(omega)
        items += [('frame: loss and scaled harmonic matrices (host CSR)', 8 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('frame: complex harmonic factor (SuperLU, host)',
                   int(2 * _FACTOR_FILL * FLOAT64_CSR_ENTRY_BYTES * entries))]
    return MemoryEstimate.from_items(host_items=tuple(items),
                                     run_items=(('frame: rasterised field (one per read)', FLOAT32_BYTES * cells),))


def _time_estimate(settings_values, mesh, context):
    """One factor solve per stationary solve or time step (O(n) host work and Python calls), the assembly and
    factorisation once."""
    context = background_context(context, context.physics_spec)
    elements, dofs, entries, _ = _counts(context, mesh)
    stepping = context.spec.study.type == TIME_DEPENDENT_STUDY
    items = [te.TimeItem('frame: assembly and factorisation', 'setup', 1.0, 'guess',
                         (te.HostStream(40 * 144 * FLOAT64_BYTES * elements
                                        + 10 * _FACTOR_FILL * FLOAT64_CSR_ENTRY_BYTES * entries),
                          te.PythonCalls(4 * elements))),
             te.TimeItem('frame: loads, factor solve and outputs', 'solve', 1.0, 'guess',
                         (te.HostStream(4 * _FACTOR_FILL * FLOAT64_CSR_ENTRY_BYTES * entries + 32 * dofs),
                          te.PythonCalls(_PYTHON_CALLS_PER_SOLVE)), per_step=stepping)]
    if settings_values.get('large_rotation'):
        steps = 1 if stepping else int(settings_values.get('load_steps') or 1)
        items.append(te.TimeItem('frame: Newton iterations (large rotations)', 'solve',
                                 _NEWTON_ITERATIONS * steps + path_iterations(context), 'guess',
                                 (te.HostStream(100 * 144 * FLOAT64_BYTES * elements
                                                + 10 * _FACTOR_FILL * FLOAT64_CSR_ENTRY_BYTES * entries),
                                  te.PythonCalls(4 * _PYTHON_CALLS_PER_SOLVE)), per_step=stepping))
    items += frequency_time_items('frame', context, 10 * _FACTOR_FILL * FLOAT64_CSR_ENTRY_BYTES * entries)
    items += constant_time_items('frame', context, settings_values, entries, (   # the factor of K + K_sigma
        te.HostStream(10 * _FACTOR_FILL * FLOAT64_CSR_ENTRY_BYTES * entries), te.PythonCalls(_PYTHON_CALLS_PER_SOLVE)))
    dt_limit = float(settings_values.get('time_step') or math.inf) if stepping else math.inf
    return te.TimeEstimate(tuple(items), dt_limit=dt_limit)


def _steps_in_time(settings_values):
    return True


FRAME = PhysicsType(
    name=FRAME_TYPE_NAME,
    label='Frame (beams and trusses)',
    default_instance_name='frame',
    group='structural',
    summary='Frames and trusses of straight members joined at nodes: displacements, axial forces, shear forces and '
            'bending moments, support forces, natural frequencies, buckling loads and vibrations in time. Plane frames '
            'in 2D models, space frames in 3D models.',
    description='Plane frames (2D models: u_x, u_y and the rotation per node, members drawn as line objects in the '
                'x-y plane) and space frames (3D models: three translations and three rotations per node; members as '
                'line objects at a height or rows of a member table, for columns and inclined members). Two-node '
                'Euler-Bernoulli or Timoshenko frame elements: axial E A, St Venant torsion G J, bending about the '
                'local y and z axes (I_y, I_z, shear areas A_y, A_z), local axes from a reference vector; truss bars '
                '(E A only). Members meeting at ends are one node, a point or member end inside a member splits it; '
                'joints rigid or pinned (end moment releases by static condensation). Supports fixed / pinned / '
                'roller (with prescribed displacements in static states), guided and springs at any point of the '
                'frame (interior supports), with large_rotation stops after a gap and springs of a force-travel table '
                'to ground or between two nodes, nodal loads, uniform member loads and self-weight '
                '(time-dependent factors), temperature changes with gradients over the section '
                '(thermal_load, or heat through heat_beam_thermal_strain). E, nu, rho, alpha from the material of the '
                'cell at each element midpoint. large_rotation: equilibrium of the deformed frame with rotations of '
                'any size (corotational, dead loads, small strains; stationary, quasi_static and load_path). '
                'Studies: stationary, eigenfrequency (consistent mass with torsional and optional rotary inertia; '
                'prestressed_modes: about the loaded state), linear_buckling (geometric stiffness of the static axial '
                'forces, with the torsional term; loads ticked constant_load stay while the load factor multiplies the '
                'others), load_path (equilibria through limit points: snap-through, snap-back), '
                'time_dependent (quasi_static, Newmark, generalized-alpha, Rayleigh damping), frequency_response '
                '(complex amplitudes at every frequency; mechanical_loss_factor and Rayleigh damping). Outputs: '
                'support reaction tables, member end forces (member_forces), node displacements with a 3D line drawing '
                '(frame_shape), probes, and fields rasterised along the members on the cells (displacements, '
                'rotations, N, V_y, V_z, T, M_y, M_z; 0 off the members). Unstable frames fail at the build with '
                'the mechanism nodes named. Not here: inertia and vibrations of largely '
                'rotated frames, loads that turn with the member, warping torsion, '
                'eccentric connections and rigid offsets, moving supports in dynamic steps, members crossing without a '
                'shared node, curved members, frames on polar / spherical domains.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, EXPANSION_PARAM, _RHO_PARAM,
                         LOSS_FACTOR_PARAM),
    unset_values=FRAME_UNSET_VALUES,
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0},
    optional_material_schema=LINE_OPTIONAL_SCHEMA,
    source_slots=TEMPERATURE_SLOT_DOC,
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, TIME_DEPENDENT_STUDY,
                       FREQUENCY_RESPONSE_STUDY, LOAD_PATH_STUDY),
    default_study={'type': STATIONARY_STUDY},
    backends=('gpu', 'cpu'),   # host numpy / scipy on both; the shown fields on the run backend
    create=with_constant_settings(_create),
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=_steps_in_time,
    dimensions=(2, 3),
    grids=(TENSOR_MESH,),
)


def _selftest_cases():
    from .selftests_frame import FRAME_CASES
    from .selftests_frame_large_rotation import FRAME_LARGE_ROTATION_CASES
    return FRAME_CASES + FRAME_LARGE_ROTATION_CASES


def register(registry):
    """The frame type, the heat coupling of beams and frames (after the beam) and the self-test loader."""
    registry.register_physics(FRAME)
    registry.register_coupling(HEAT_BEAM_THERMAL_STRAIN)
    registry.register_selftests(_selftest_cases)
