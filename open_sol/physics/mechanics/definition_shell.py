"""Model-layer definition of the 'shell' physics type (shell.ShellPhysics: flat-facet MITC3 + CST shell on a flat,
cylindrical, spherical or explicit z = f(x, y) surface mapped from the 2D triangle mesh): settings (surface, radius,
height, closed seam, thickness, shear correction, drilling factor, eigen target, time integration), features
(supports, edge, line and point constraints, pressure, surface / edge / line loads, point force, initial values, probe,
energy monitor, resonance and buckling tables), validation, domain requirements (the periodic mesh of a closed seam),
estimates and the self-test loader; patches, joints and ribs: definition_shell_structure, layered sections:
definition_laminate, frequency response: definition_plate_shell_response. Registered by
definition.register (mechanics)."""
import math
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate
from ...core.monitors import probe_result
from ...model.definition_helpers import validate_points_inside, held_face_issues
from ...model.expressions import Expression, compile_expression
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, LINEAR_BUCKLING_STUDY, LOAD_PATH_STUDY,
                             STATIONARY_STUDY, TIME_DEPENDENT_STUDY, DomainRequirements, FeatureType, Issue, Param,
                             PhysicsType, feature_path)
from ...solvers.direct_estimates import mesh_superlu_bytes
from .definition_beam import mode_shapes_feature, resonance_table_feature
from .definition_buckling import buckling_table_feature
from .definition_common import DENSITY_PARAM, background_context, plain_value, solid_study, stiff_material_names
from .definition_constant_loads import (CONSTANT_COUPLED, SHELL_CONSTANT_COUPLED_PARAM, SHELL_CONSTANT_LOAD_PARAM,
                                        constant_load_issues, constant_memory_items, constant_time_items,
                                        coupled_drive_issues, force_couplings, response_constant_issues,
                                        with_constant_settings)
from .definition_laminate import (HEAT_LAYERED_THERMAL_STRAIN, TEMPERATURE_SLOT_DOC, initial_stress_sources,
                                  layer_features, layer_memory_items, layer_time_items, layer_without_load,
                                  layers_carry_mass, stack_issues, stack_kwargs, stack_settings)
from .definition_load_path import (LOAD_PATH_SCALES_PARAM, load_path_features, load_path_issues,
                                   path_iterations, path_memory_items, scaled_loads)
from .definition_plate_shell_response import (LOSS_FACTOR_PARAM, LOSS_SCHEMA, response_features, response_issues,
                                              response_memory_items, response_support_result, response_time_items)
from .definition_reaction_history import with_reaction_history
from .definition_shell_structure import (STRUCTURE_FEATURES, placement, structure_issues, structure_memory_items,
                                         structure_time_items)
from .definition_structural_dynamics import (DYNAMIC_INTEGRATIONS, ENERGY_SCALARS_HELP, TIME_FACTOR_PARAM,
                                             dynamics_kwargs, energy_monitor_feature, energy_scalar_outputs,
                                             initial_values_feature, mass_issues, node_values, selected_nodes,
                                             steps_in_time, time_function, time_param, time_settings, time_step_items)
from .laminate import LAYER_FIELD_INFOS, TEMPERATURE_SLOT
from .definition_unset import PLATE_UNSET_VALUES
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .load_path import SCALE_LOADS
from .plate_shell_response import SWEEP_METHODS
from .shell import CLOSABLE_SURFACES, DOF_NAMES, FIELD_INFOS, RESPONSE_FIELD_INFOS, SURFACES, ShellPhysics

SHELL_TYPE_NAME = 'shell'
_ALL_FIELDS = {**FIELD_INFOS, **LAYER_FIELD_INFOS}
_NEWTON_SETTINGS = ('large_deflection', 'load_steps', 'newton_tolerance', 'max_iterations', 'max_cuts',
                    'prestressed_modes', 'load_path_scales')
_LARGE = (('large_deflection', (True,)),)
_NEWTON_ITERATIONS = 8          # iterations per load step of the time estimate (guess)
_DYNAMIC_ITERATIONS = 3         # the same per time step with inertia, which often keeps its factor (guess)
_ENTRIES_PER_NODE = 252         # 6 dofs x 6 dofs x ~7 neighbouring nodes
_PYTHON_CALLS = 150             # assembly and outputs (guess)
_RADIUS_VISIBLE = (('surface', CLOSABLE_SURFACES),)
_SCALED_LOADS = ('pressure', 'surface_load', 'edge_load', 'line_load', 'point_force', 'base_acceleration')
_HOLDING = ('fixed', 'pinned', 'constraint', 'symmetry', 'line_constraint', 'point_constraint')
_DOF_LABELS = ('u_X', 'u_Y', 'u_Z', 'theta_X', 'theta_Y', 'theta_Z')
_RATE_NAMES = ('v_x', 'v_y', 'v_z', 'omega_x', 'omega_y', 'omega_z')
_RATE_LABELS = ('v_X', 'v_Y', 'v_Z', 'omega_X', 'omega_Y', 'omega_Z')
_SEAM_TOLERANCE = 1e-6
_SLOT_DOCS = {f'coupled_load_{axis}': (
    'Pa', f'Global {axis.upper()} force per area from couplings (currents_sheet_lorentz_force'
          + (', magnetic_shell_maxwell_force' if axis != 'z' else '')
          + '), one value per mesh element and per area of the drawn mesh (= the mid-surface area on a flat sheet or a '
            'cylinder), added to the load features; each transfer replaces it, elements off the shell drop it. Enters '
            'the stationary, load_path, linear_buckling (its static state) and time_dependent solves and the static '
            'state of the eigenfrequency study with prestressed_modes or large_deflection. frequency_response: an '
            'amplitude of the drive, with constant_coupled_loads a part of the static state.') for axis in 'xyz'}
_SLOT_DOCS[TEMPERATURE_SLOT] = TEMPERATURE_SLOT_DOC

_SETTINGS = (
    Param('surface', 'choice', 'flat', label='Surface', choices=SURFACES,
          choice_labels=(('flat', 'Flat (X = x, Y = y, Z = 0)'),
                         ('cylinder', 'Cylinder about the Y axis (x = arc length)'),
                         ('sphere', 'Sphere (x, y = longitude, latitude arcs)'),
                         ('explicit', 'Explicit Z = f(x, y)')),
          help="The 2D mesh is the parameter domain (x, y) of the shell surface: 'flat' X = x, Y = y, Z = 0; "
               "'cylinder' X = R sin(x / R), Y = y, Z = R cos(x / R) (x the arc length from the crown at X = 0); "
               "'sphere' X = R cos(y / R) sin(x / R), Y = R sin(y / R), Z = R cos(y / R) cos(x / R) (x, y the "
               'longitude and latitude arcs from the point (0, 0, R), poles on the Y axis, excluded); \'explicit\' X = '
               'x, Y = y, Z = surface_height (slopes by central differences at the nodes). Normals outward / upward. '
               'Every triangle is a flat facet through its three mapped nodes.',
          tip='Shape of the shell: flat, a cylinder about Y, a sphere, or a height field Z = f(x, y).'),
    Param('radius', 'float', 1.0, label='Radius', unit='m', min=0.0, min_exclusive=True,
          visible_if=_RADIUS_VISIBLE,
          help='R of the cylinder or sphere (mid-surface).',
          tip='Radius of the cylinder or sphere mid-surface.'),
    Param('surface_height', 'float', 0.0, label='Surface height f(x, y)', unit='m', field_dependent=True,
          visible_if=(('surface', ('explicit',)),),
          help="Z = f(x, y) of the 'explicit' surface (an expression of x, y; smooth: its slopes are central "
               'differences of the expression at the nodes).',
          tip='Height of the shell surface above the x, y plane, e.g. sqrt(625 - x**2).'),
    Param('closed_seam', 'bool', False, label='Closed seam (full turn)', visible_if=_RADIUS_VISIBLE,
          help='Join x_lo to x_hi: the mesh spans one turn along x (domain size_x = 2 pi R) and is meshed with '
               'matching side nodes; each x_hi node takes the dofs of its x_lo partner (a closed tube or a full '
               'spherical band). Without it a full turn is refused (overridable: a tube slit along the seam).',
          tip='Tick for a closed cylinder or a full spherical band: the two x ends are joined.'),
    Param('thickness', 'float', 1e-3, label='Shell thickness', unit='m', min=0.0, min_exclusive=True,
          help='h: membrane stiffness E h / (1 - nu^2), bending stiffness E h^3 / (12 (1 - nu^2)), shear stiffness '
               'kappa G h, mass rho h and rotary inertia rho h^3 / 12 per area.',
          tip='Thickness of the shell.'),
    Param('shear_correction', 'float', 5.0 / 6.0, label='Shear correction factor', unit='1', min=0.0,
          min_exclusive=True, help='kappa of the transverse shear stiffness kappa G h (Reissner: 5/6).',
          tip='Shear correction factor, 5/6 for a homogeneous shell.'),
    Param('drilling_factor', 'float', 1e-3, label='Drilling stiffness factor', unit='1', min=0.0, min_exclusive=True,
          help='alpha of the drilling penalty alpha G h int (theta_n - omega)^2 dA that ties the rotation about the '
               'facet normal to the in-plane rotation of the membrane (needed where the shell is flat; 1e-3 to 1e-2 '
               'leaves the results unchanged to plotting accuracy).',
          tip='Small penalty on the rotation about the shell normal; keep the default.'),
    Param('target_frequency', 'float', 0.0, label='Eigenfrequency target', unit='Hz', min=0.0,
          help='Eigenfrequency study: the modes nearest this frequency come first (0: the lowest modes).',
          tip='The eigenfrequency study finds the modes closest to this frequency; 0 gives the lowest ones.'),
    Param('large_deflection', 'bool', False, label='Large deflection',
          help='Geometrically nonlinear (stationary, time_dependent with every time_integration, load_path, the static '
               'state of the eigenfrequency and frequency_response studies): Green-Lagrange membrane strains '
               '(stretching at any rotation) with a curvature linear in the rotations (error about 1 - '
               'cos(rotation): 4.5 % at 0.3 rad, reported there), Newton with the exact tangent. Loads keep their '
               'direction. Beyond a limit point: load_path study, or a time_dependent one with inertia (there '
               'generalized_alpha damps the motions the steps do not resolve; newmark keeps the energy up to an error '
               'of the step squared). Not with linear_buckling.',
          tip='Tick when the deflection is not small against the thickness: the shell then stretches and stiffens as '
              'it bends.\n\nSlower: the equations are solved several times.'),
    Param('load_steps', 'int', 1, label='Load steps', min=1, visible_if=_LARGE,
          help='Equal parts in which the first solve applies loads and initial stresses together (later solves start '
               'from the previous state in one part); a part that fails is halved.',
          tip='In how many parts the load is applied. Raise it when the solve does not converge.'),
    Param('newton_tolerance', 'float', 1e-6, label='Newton tolerance', unit='1', min=0.0, max=1.0, min_exclusive=True,
          visible_if=_LARGE,
          help='Force residual allowed / its value at the start of the load step (stiffness-scaled norms), i.e. '
               'relative to the change of the load.',
          tip='How closely the forces must balance. Smaller is more accurate and slower.'),
    Param('max_iterations', 'int', 30, label='Largest number of iterations', min=1, visible_if=_LARGE,
          help='Newton iterations per load step before the step is halved.',
          tip='Iterations tried before the load step is cut in half.'),
    Param('max_cuts', 'int', 6, label='Largest number of halvings', min=0, visible_if=_LARGE,
          help='Times one load step or time step may be halved; then the run stops and names the load fraction or time '
               'reached (a static solve: a limit point, snap-through or collapse; the load_path study passes it).',
          tip='How often a failing load or time step is cut in half before the run stops.'),
    Param('prestressed_modes', 'bool', False, label='Modes of the loaded shell',
          help='Eigenfrequency study: solve the static state of the loads, film stresses and thermal loads first (at t '
               '= 0) and add the geometric stiffness of its membrane forces, so tension raises and compression lowers '
               'the frequencies. large_deflection always does so, with the tangent stiffness of the deformed shell. '
               'Off: the modes of the unloaded shell. frequency_response: the same stiffness, of the static state of '
               'what does not drive (loads ticked constant_load, film stress, thermal loads, bias voltages, coupled '
               'forces with constant_coupled_loads).',
          tip='Tick to include the tightening effect of loads and film stress on the natural frequencies and on the '
              'frequency response.'),
    SHELL_CONSTANT_COUPLED_PARAM,
    *time_settings('shell'),
    *stack_settings('shell'),
    replace(LOAD_PATH_SCALES_PARAM, visible_if=_LARGE),
)
_RHO_PARAM = replace(DENSITY_PARAM, help='Mass density: rho h per area and rho h^3 / 12 rotary inertia in the '
                                         'eigenfrequency and frequency_response studies and the dynamic time '
                                         'integrations, where every shell '
                                         'element needs rho > 0.',
                     tip='Mass density, used by eigenfrequencies and dynamics.')


# ---- runtime helpers ----
def _components(values):
    return tuple(index for index, name in enumerate(DOF_NAMES) if values[name])


def _support_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        face_edges = {face: ctx.boundary_edges([face]) for face in selection.outer_faces}
        outline = ctx.boundary_edges(selection.objects) if selection.objects else ()
        components = _components(values) if kind in ('constraint', 'line_constraint') else None
        return solver.add_support(feature_spec.name, kind if components is None else 'constraint', face_edges, outline,
                                  components)
    return apply


def _apply_point_constraint(ctx, solver, feature_spec, values, selection):
    nodes = [ctx.point_node(name) for name in selection.objects]
    return solver.add_support(feature_spec.name, 'constraint', {}, (), _components(values), point_nodes=nodes)


def _support_result(session, solver, support, feature_spec, options):
    response = response_support_result(solver, support)
    if response is not None:
        return response
    force = [float(value) for value in solver.reaction(support)]
    return {'kind': 'table', 'columns': ['feature', 'F_x', 'F_y', 'F_z'], 'units': ['', 'N', 'N', 'N'],
            'rows': [[support.name, *force]], 'F_x': force[0], 'F_y': force[1], 'F_z': force[2]}


def _element_field(ctx, value, mask, cells):
    field = np.asarray(to_host(ctx.eval_field(value, mask)), dtype=np.float64)
    field = np.broadcast_to(field.reshape(-1) if field.ndim else field, cells.shape)
    return np.where(cells, field, 0.0)


def _apply_pressure(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    cells = np.asarray(to_host(mask), dtype=bool).reshape(-1)
    solver.add_pressure(_element_field(ctx, values['pressure'], mask, cells),
                        time_function(ctx, values['time_factor']), constant=values['constant_load'])


def _apply_surface_load(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    cells = np.asarray(to_host(mask), dtype=bool).reshape(-1)
    solver.add_surface_load(np.stack([_element_field(ctx, values[name], mask, cells)
                                      for name in ('f_x', 'f_y', 'f_z')], axis=1),
                            time_function(ctx, values['time_factor']), constant=values['constant_load'])


def _apply_edge_load(ctx, solver, feature_spec, values, selection):
    solver.add_edge_load(ctx.boundary_edges(selection.entities), [time_function(ctx, values[name])
                                                                  for name in ('f_x', 'f_y', 'f_z')],
                         constant=values['constant_load'])


def _apply_point_force(ctx, solver, feature_spec, values, selection):
    force = [time_function(ctx, values[name]) for name in ('f_x', 'f_y', 'f_z')]
    for name in selection.objects:
        solver.add_point_force(ctx.point_node(name), force, constant=values['constant_load'])


def _apply_initial_values(ctx, solver, feature_spec, values, selection):
    nodes = selected_nodes(ctx, solver, selection)
    points = np.asarray(to_host(solver.domain.mesh.points), dtype=np.float64)[nodes]
    displacement = np.stack([node_values(ctx, values[name], points) for name in DOF_NAMES], axis=1)
    velocity = np.stack([node_values(ctx, values[name], points) for name in _RATE_NAMES], axis=1)
    solver.set_initial_values(nodes, displacement, velocity)


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"shell_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_probe(ctx.point_node(selection.objects[0]), values['component'], feature_spec.name)


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=_ALL_FIELDS[probe.field_component].unit)


def _height_function(ctx, value):
    """Callable (x, y) -> heights of the resolved surface_height (a number or an expression of x, y)."""
    if isinstance(value, (str, Expression)):
        expression = compile_expression(value)
        namespace = dict(ctx.parameters)

        def height(x, y):
            namespace['x'], namespace['y'] = x, y
            return expression.evaluate(namespace, xp=np)
        return height
    number = float(value)
    return lambda x, y: np.full(np.shape(x), number)


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    if vctx.objects(feature_spec.selection):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"symmetry '{feature_spec.name}' acts on outer faces only (a mirror plane), not on objects")]
    return []


def _validate_constraint(vctx, physics_spec, feature_spec, values):
    if not any(values.get(name) for name in DOF_NAMES):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"{feature_spec.type} '{feature_spec.name}' holds no dof: tick at least one")]
    return []


def _validate_point_constraint(vctx, physics_spec, feature_spec, values):
    return (_validate_constraint(vctx, physics_spec, feature_spec, values)
            + list(validate_points_inside(vctx, physics_spec, feature_spec, values)))


_SUPPORT_TEXT = (" Result 'table' [feature, F_x, F_y, F_z] (extras F_x, F_y, F_z): the global force the support exerts "
                 'on the shell in the last stationary solve or time step (dynamics: inertia and damping included); '
                 'frequency_response: its complex amplitude per frequency.')
_HOLDS = {'fixed': ('Fixed', 'Clamps the selected edges: no displacement, no rotation.',
                    'all six dofs (u_X, u_Y, u_Z, theta_X, theta_Y, theta_Z) on every node of the selected edges.'),
          'pinned': ('Pinned', 'Holds the selected edges in place but lets the shell rotate about them.',
                     'the three displacements u_X, u_Y, u_Z on every node of the selected edges (rotations free).'),
          'symmetry': ('Symmetry', 'Supports the selected outer faces as if the shell went on mirrored beyond them; '
                                   'results stay those of the drawn part.',
                       'the displacement along the mirror-plane normal and the two rotations about axes in the plane, '
                       'on every node of the selected outer faces. The plane contains the face edge and the surface '
                       'normal; its normal must be a global axis X, Y or Z there (flat: x faces X, y faces Y; '
                       'cylinder: y faces Y, the x face at x = 0 X, at x = pi R / 2 Z; sphere: the x face at x = 0 X, '
                       'at x = pi R / 2 Z, the equator y = 0 Y), else the run stops. No model mirror plane: fields do '
                       'not unfold; integrals, support forces and energies are those of the drawn part.'),
          'constraint': ('Prescribed constraint', 'Holds chosen global displacements and rotations on the selected '
                                                  'edges.',
                         'the ticked global dofs at zero on every node of the selected edges (e.g. a rigid diaphragm: '
                         'u_X and u_Z; a hard simple support of a flat shell on an x face: u_X, u_Y, u_Z and '
                         'theta_X).')}


def _dof_params(what):
    return tuple(Param(name, 'bool', False, label=f'Hold {label}', help=f'Hold the global dof {label} at zero.',
                       tip=f'Tick to hold {label} at zero on the selected {what}.')
                 for name, label in zip(DOF_NAMES, _DOF_LABELS))


def _vector_params(what, unit, default_z, field_dependent=False, time_dependent=False):
    if time_dependent:
        return tuple(time_param(name, f'{what} {axis}', unit, f'Global {axis} component of the {what.lower()} (may '
                                'use t).', f'{what} along the global {axis} axis.',
                                default=default_z if axis == 'Z' else 0.0)
                     for name, axis in (('f_x', 'X'), ('f_y', 'Y'), ('f_z', 'Z')))
    return tuple(Param(name, 'float', default_z if axis == 'Z' else 0.0, label=f'{what} {axis}', unit=unit,
                       field_dependent=field_dependent, help=f'Global {axis} component of the {what.lower()}.',
                       tip=f'{what} along the global {axis} axis.')
                 for name, axis in (('f_x', 'X'), ('f_y', 'Y'), ('f_z', 'Z')))


_INITIAL_PARAMS = tuple(
    Param(name, 'float', 0.0, label=label, unit=unit, field_dependent=True, help=f'{label} at t = 0 (may use x, y).',
          tip=f'{label} the run starts from.')
    for names, labels, units in ((DOF_NAMES, _DOF_LABELS, ('m', 'm', 'm', 'rad', 'rad', 'rad')),
                                 (_RATE_NAMES, _RATE_LABELS, ('m/s', 'm/s', 'm/s', 'rad/s', 'rad/s', 'rad/s')))
    for name, label, unit in zip(names, labels, units))
_FEATURES = tuple(
    FeatureType(kind, _HOLDS[kind][0], 'boundary_condition', 'boundary', result_kind='table', summary=_HOLDS[kind][1],
                params=_dof_params('edges') if kind == 'constraint' else (),
                description=f'Holds {_HOLDS[kind][2]}{_SUPPORT_TEXT}',
                apply=_support_apply(kind), result=_support_result,
                validate={'symmetry': _validate_symmetry, 'constraint': _validate_constraint}.get(kind),
                grids=(TRIANGLE_MESH,))
    for kind in ('fixed', 'pinned', 'symmetry', 'constraint')) + (
    FeatureType('line_constraint', 'Line constraint', 'boundary_condition', 'line', object_kinds=('line',),
                params=_dof_params('lines'), result_kind='table',
                summary='Holds chosen global displacements and rotations along drawn lines of the shell, for example '
                        'one edge of a piece.',
                description=('Holds the ticked global dofs at zero on every node of the selected line objects (all '
                             'six: clamped; the three displacements: a hinge line). A line drawn along one edge of a '
                             f'domain holds that edge alone, where an outline takes all its sides.{_SUPPORT_TEXT}'),
                apply=_support_apply('line_constraint'), result=_support_result, validate=_validate_constraint,
                grids=(TRIANGLE_MESH,)),
    FeatureType('point_constraint', 'Point constraint', 'boundary_condition', 'point', object_kinds=('point',),
                params=_dof_params('points'), result_kind='table',
                summary='Holds chosen global displacements and rotations at points of the shell.',
                description=('Holds the ticked global dofs at zero at the mesh node of each selected point (e.g. u_Y '
                             'at one point of a model whose symmetry planes leave a rigid translation).'
                             f'{_SUPPORT_TEXT}'),
                apply=_apply_point_constraint, result=_support_result, validate=_validate_point_constraint,
                grids=(TRIANGLE_MESH,)),
    FeatureType('pressure', 'Pressure', 'domain_condition', 'domain',
                params=(Param('pressure', 'float', 1e3, label='Pressure', unit='Pa', field_dependent=True,
                              help='Load per area along the facet normal (flat: +Z; cylinder, sphere: outward; '
                                   'explicit: upward; may use the parameter coordinates x, y; per element at its '
                                   'centroid).',
                              tip='Force per area pushing the shell along its normal (outward on a cylinder).'),
                        TIME_FACTOR_PARAM, SHELL_CONSTANT_LOAD_PARAM),
                summary='Applies a pressure normal to the selected domains of the shell.',
                description='Pressure p x time_factor(t) [Pa] along the facet normal on the selected elements (p A / 3 '
                            'per node, the undeformed normal). Several add.',
                apply=_apply_pressure, grids=(TRIANGLE_MESH,)),
    FeatureType('surface_load', 'Surface load', 'domain_condition', 'domain',
                params=(*_vector_params('Force per area', 'Pa', -1e3, field_dependent=True), TIME_FACTOR_PARAM,
                        SHELL_CONSTANT_LOAD_PARAM),
                summary='Applies a force per area in a fixed global direction (self-weight, snow) on the shell.',
                description='Global force per area (f_x, f_y, f_z) x time_factor(t) [Pa] on the selected elements '
                            '(per facet area, f A / 3 per node; may use x, y). Several add.',
                apply=_apply_surface_load, grids=(TRIANGLE_MESH,)),
    FeatureType('edge_load', 'Edge load', 'boundary_condition', 'boundary',
                params=(*_vector_params('Force per length', 'N/m', -1e3, time_dependent=True),
                        SHELL_CONSTANT_LOAD_PARAM),
                summary='Applies a force per length on edges of the shell.',
                description='Global force per length (f_x, f_y, f_z) [N/m] on the selected edges (outer faces, object '
                            'outlines; the length measured on the surface, half per edge end; expressions of t '
                            'evaluated at the end of each time step). Several add.',
                apply=_apply_edge_load, grids=(TRIANGLE_MESH,)),
    FeatureType('line_load', 'Line load', 'boundary_condition', 'line', object_kinds=('line',),
                params=(*_vector_params('Force per length', 'N/m', -1e3, time_dependent=True),
                        SHELL_CONSTANT_LOAD_PARAM),
                summary='Applies a force per length along drawn lines of the shell, for example one edge of a piece.',
                description='Global force per length (f_x, f_y, f_z) [N/m] along the selected line objects, an edge of '
                            'a piece or a line inside it (as the edge load otherwise). Several add.',
                apply=_apply_edge_load, grids=(TRIANGLE_MESH,)),
    FeatureType('point_force', 'Point force', 'source', 'point', object_kinds=('point',),
                params=(*_vector_params('Force', 'N', -1.0, time_dependent=True), SHELL_CONSTANT_LOAD_PARAM),
                summary='Applies a force at points of the shell.',
                description='Global force (f_x, f_y, f_z) [N] at the mesh node of each selected point (expressions of '
                            't evaluated at the end of each time step).',
                apply=_apply_point_force, validate=validate_points_inside, grids=(TRIANGLE_MESH,)),
    initial_values_feature(_INITIAL_PARAMS, _apply_initial_values, 'shell',
                           'global u, theta and their rates v, omega'),
    FeatureType('shell_probe', 'Shell probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'u_z', label='Quantity', choices=tuple(_ALL_FIELDS),
                              choice_labels=tuple((name, info.label) for name, info in _ALL_FIELDS.items()),
                              help='Displacements, rotations and velocities: the nodal value (u_normal, v_normal '
                                   'along the exact surface normal); forces, moments and layer stresses (these need '
                                   'layer features): the mean over the elements at the node, where the section changes '
                                   'there those of the side of larger magnitude, with a warning (facet frame e1 along '
                                   'the mesh x direction, e2 along mesh y, e3 the normal).',
                              tip='Which quantity to record.'),),
                result_kind='timeseries', summary='Records a shell quantity at a point.',
                description="Result 'timeseries': one sample per stationary solve or time step at the point's mesh "
                            'node.',
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=(TRIANGLE_MESH,)),
    *STRUCTURE_FEATURES,
    *layer_features('shell'),
    energy_monitor_feature('shell'),
    resonance_table_feature((TRIANGLE_MESH,)),
    mode_shapes_feature((TRIANGLE_MESH,), 'a closed slab of the shell thickness around the mapped surface '
                                          '(nodal normals), one per piece; under layers between the underside and the '
                                          'upper side of each stack, with its mean density; ribs as bars of their '
                                          'area between their outer fibres. The rest shape is the unloaded shell'),
    buckling_table_feature((TRIANGLE_MESH,)),
    *load_path_features('shell_probe', (TRIANGLE_MESH,), 'F_x, F_y, F_z [N]'),
    *response_features('shell', ('u_x', 'u_y', 'u_z'), ('x', 'y', 'z'),
                       lambda solver, functions, values: solver.add_base_acceleration(
                           functions, constant=values['constant_load']), (SHELL_CONSTANT_LOAD_PARAM,)),
)
_FEATURES = with_reaction_history(_FEATURES, _support_result, (TRIANGLE_MESH,))


# ---- validation ----
def _validate(vctx, physics_spec, settings_values):
    vctx = background_context(vctx, physics_spec)
    path = ('physics', physics_spec.name)
    issues = []
    issues.extend(held_face_issues(vctx, physics_spec, ('fixed',), ('edge_load',), 'the displacement and the rotation'))
    holding = [feature for feature in physics_spec.features if feature.enabled and feature.type in _HOLDING]
    if not holding:
        issues.append(Issue('error', path, 'no fixed, pinned, constraint or symmetry edge, line or point: the '
                                           'shell can move as a rigid body'))
    elif not any(feature.type == 'symmetry' for feature in holding):   # a symmetry face's held axis needs the mesh
        held = set()
        for feature in holding:
            held.update(range(3) if feature.type in ('fixed', 'pinned') else
                        (index for index, name in enumerate(DOF_NAMES[:3]) if feature.params.get(name)))
        missing = [_DOF_LABELS[index] for index in range(3) if index not in held]
        if missing:
            issues.append(Issue('error', path, f"no support holds {' or '.join(missing)}: the shell can slide along "
                                               f"{' and '.join(name[-1] for name in missing)} as a rigid body (a "
                                               'singular stiffness); add a support or point constraint holding it'))
    surface = settings_values.get('surface')
    if settings_values.get('closed_seam'):
        if surface not in CLOSABLE_SURFACES:
            issues.append(Issue('error', path, f"closed_seam joins x_lo to x_hi of a {' or '.join(CLOSABLE_SURFACES)} "
                                               f'surface, not {surface!r}'))
        else:
            size_x = plain_value(vctx.spec.domain.size_x, vctx.parameters)
            radius = settings_values.get('radius')
            if size_x is not None and radius and abs(size_x / (2.0 * math.pi * radius) - 1.0) > _SEAM_TOLERANCE:
                issues.append(Issue('error', path, f'closed_seam needs the domain size_x = 2 pi R = '
                                                   f'{2.0 * math.pi * radius:.6g} m (one turn), got {size_x:.6g} m'))
    if not layers_carry_mass(physics_spec):
        issues.extend(mass_issues(vctx, settings_values, 'shell'))
    issues.extend(stack_issues(vctx, physics_spec, settings_values, 'shell_probe'))
    issues.extend(structure_issues(vctx, physics_spec, settings_values))
    issues.extend(_nonlinear_issues(vctx, physics_spec, settings_values, path))
    issues.extend(response_issues(vctx, physics_spec, ('shell_probe', 'energy_monitor')))
    driven = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == 'layer'
              and (feature.params or {}).get('voltage')]
    constant_coupled = bool(settings_values.get(CONSTANT_COUPLED))
    issues.extend(load_path_issues(vctx, physics_spec, settings_values, 'large_deflection', 'shell_probe',
                                   scaled_loads(vctx, physics_spec, _SCALED_LOADS, constant_coupled) + driven))
    heats = settings_values.get('load_path_scales') != SCALE_LOADS
    path_read = (*_SCALED_LOADS, 'thermal_load') if heats else _SCALED_LOADS
    issues.extend(constant_load_issues(vctx, physics_spec, settings_values, constant_settings=(CONSTANT_COUPLED,),
                                       no_load=layer_without_load, read_by={
                                           FREQUENCY_RESPONSE_STUDY: _SCALED_LOADS, LOAD_PATH_STUDY: path_read},
                                       settings_read_by=(FREQUENCY_RESPONSE_STUDY, LOAD_PATH_STUDY)))
    issues.extend(response_constant_issues(vctx, physics_spec, settings_values.get('prestressed_modes')
                                           or settings_values.get('large_deflection'), _SCALED_LOADS,
                                           force_couplings(vctx, physics_spec) if constant_coupled else ()))
    if not constant_coupled:
        issues.extend(coupled_drive_issues(
            vctx, physics_spec, f'tick {CONSTANT_COUPLED} (with prestressed_modes or large_deflection): it then only '
                                'prestresses the shell'))
    return issues


def _nonlinear_issues(vctx, physics_spec, settings_values, path) -> list:
    """Studies large_deflection does not have; a prestress the modes would leave out."""
    issues = []
    large = settings_values.get('large_deflection')
    if large and vctx.study_type == LINEAR_BUCKLING_STUDY:
        issues.append(Issue('error', path, f'{LINEAR_BUCKLING_STUDY} is a small-deflection analysis: switch '
                                           'large_deflection off, or ramp the load in a quasi-static time-dependent '
                                           'study'))
    if (vctx.study_type in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY) and not large
            and not settings_values.get('prestressed_modes')):
        what = 'modes' if vctx.study_type == EIGENFREQUENCY_STUDY else 'frequency response'
        sources = initial_stress_sources(vctx, physics_spec)
        if sources:
            issues.append(Issue('warning', path, f"the initial stress of {', '.join(sources)} does not enter the "
                                                 f'{what}: tick prestressed_modes to include its stiffening'))
    return issues


def _domain_requirements(settings_values):
    """A closed seam meshes x periodic (matching x_lo / x_hi nodes)."""
    closed = settings_values.get('closed_seam') and settings_values.get('surface') in CLOSABLE_SURFACES
    return DomainRequirements(periodic_axes=('x',) if closed else ())


# ---- factory ----
def _create(ctx, physics_spec, values):
    stepping = solid_study(ctx.spec, physics_spec.name) == TIME_DEPENDENT_STUDY
    height = _height_function(ctx, values['surface_height']) if values['surface'] == 'explicit' else None
    return ShellPhysics(ctx.domain, surface=values['surface'], radius=values['radius'], thickness=values['thickness'],
                        shear_correction=values['shear_correction'], drilling_factor=values['drilling_factor'],
                        target_frequency=values['target_frequency'], height=height,
                        closed_seam=values['closed_seam'], stepping=stepping, **dynamics_kwargs(values),
                        **stack_kwargs(values), **placement(ctx, physics_spec),
                        **{name: values[name] for name in _NEWTON_SETTINGS})


# ---- estimates ----
def _unknowns(mesh) -> int:
    return 6 * int(mesh.n_nodes)


def _memory_estimate(settings_values, mesh, context):
    """Host: K and M (or K_sigma; C and the effective matrix in dynamics) CSR with the free-dof copies, and the
    SuperLU factors (counted, 6 dofs per node; the dynamics keep up to two)."""
    context = background_context(context, context.physics_spec)
    unknowns = _unknowns(mesh)
    entries = _ENTRIES_PER_NODE * int(mesh.n_nodes)
    stepping = context.spec.study.type == TIME_DEPENDENT_STUDY
    factor = mesh_superlu_bytes(mesh, 1, unknowns, entries, components=6)
    items = (('shell: K, M / K_sigma (C, effective) and their free-dof copies (host CSR)',
              (6 if stepping else 4) * FLOAT64_CSR_ENTRY_BYTES * entries),
             ('shell: SuperLU factors (host, counted fill)', (2 if stepping else 1) * factor),
             *layer_memory_items('shell', context.physics_spec, mesh),
             *structure_memory_items(context.physics_spec, mesh, entries),
             *constant_memory_items('shell', context, settings_values, entries),
             *response_memory_items('shell', context, settings_values, mesh, unknowns, entries, 6),
             *path_memory_items('shell', context, unknowns))
    if settings_values.get('large_deflection'):   # rest, operator, tangent blocks and their slots per element
        items += (('shell: large-deflection element arrays (host)',
                   2 * int(mesh.n_nodes) * 8 * (4 * 18 * 18 + 3 * 6 * 18)),)
        if stepping and settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS:
            items += (('shell: large-deflection dynamics, inertia matrix and its free-dof copy (host CSR)',
                       2 * FLOAT64_CSR_ENTRY_BYTES * entries),)
    return MemoryEstimate.from_items(host_items=items)


def _time_estimate(settings_values, mesh, context):
    """One host LU and solve (stationary) or the factor of the eigen / buckling solve, plus the assembly; per time
    step one solve on the kept factor."""
    context = background_context(context, context.physics_spec)
    unknowns = _unknowns(mesh)
    items = (te.TimeItem('shell: assembly', 'setup', 1.0, 'guess',
                         (te.HostStream(40 * FLOAT64_CSR_ENTRY_BYTES * _ENTRIES_PER_NODE * int(mesh.n_nodes)),
                          te.PythonCalls(_PYTHON_CALLS))),
             *layer_time_items('shell', context.physics_spec, mesh),
             *structure_time_items(context.physics_spec, _ENTRIES_PER_NODE * int(mesh.n_nodes)),
             *constant_time_items('shell', context, settings_values, _ENTRIES_PER_NODE * int(mesh.n_nodes),
                                  (te.HostSolve(unknowns, dimensions=2, scale=6.0),)))
    if context.spec.study.type == TIME_DEPENDENT_STUDY:
        step_items, dt_limit = time_step_items('shell', unknowns, 6.0, settings_values, True)
        if settings_values.get('large_deflection'):
            dynamic = settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS
            step_items += (_newton_item(unknowns, _DYNAMIC_ITERATIONS if dynamic else _NEWTON_ITERATIONS, True),)
        return te.TimeEstimate(items + step_items, dt_limit=dt_limit)
    response = response_time_items('shell', context, settings_values, unknowns, _ENTRIES_PER_NODE * int(mesh.n_nodes),
                                   6.0)
    items += response
    if response and not (settings_values.get('prestressed_modes') or settings_values.get('large_deflection')):
        return te.TimeEstimate(items)   # no static state
    items += (te.TimeItem('shell: sparse LU and solve', 'solve', 1.0, 'guess',
                          (te.HostLU(unknowns, dimensions=2, scale=6.0), te.HostSolve(unknowns, dimensions=2,
                                                                                      scale=6.0))),)
    if settings_values.get('large_deflection'):
        iterations = _NEWTON_ITERATIONS * int(settings_values.get('load_steps') or 1) + path_iterations(context)
        items += (_newton_item(unknowns, iterations, False),)
    return te.TimeEstimate(items)


def _newton_item(unknowns, iterations, per_step):
    """Newton iterations: tangent assembly, one LU and solve each."""
    return te.TimeItem('shell: Newton iterations (large deflection)', 'step' if per_step else 'solve', iterations,
                       'guess', (te.HostLU(unknowns, dimensions=2, scale=6.0),
                                 te.HostSolve(unknowns, dimensions=2, scale=6.0),
                                 te.HostStream(20 * FLOAT64_CSR_ENTRY_BYTES * _ENTRIES_PER_NODE * (unknowns // 6)),
                                 te.PythonCalls(60)), per_step=per_step)


SHELL = PhysicsType(
    name=SHELL_TYPE_NAME,
    label='Shell (flat facets on flat, cylindrical, spherical or explicit surfaces, joined pieces, ribs)',
    default_instance_name='shell',
    group='structural',
    summary='Thin and thick shells: a flat sheet, a cylindrical or spherical panel or tube, a height field, or several '
            'plates joined to a box, a bracket or a ribbed panel, drawn as unrolled 2D outlines; displacements, '
            'rotations, membrane forces, moments, natural frequencies, buckling loads, vibrations in time and at given '
            'frequencies.',
    description='Reissner-Mindlin shell of flat triangular facets: the 2D triangle mesh is the parameter domain of a '
                'flat surface, a cylinder about the Y axis (x = arc length), a sphere (x, y = longitude and latitude '
                'arcs, poles excluded) or an explicit height field Z = f(x, y) (slopes by central differences); a '
                'cylinder or spherical band may close its seam (x span 2 pi R, periodic mesh). Structures of several '
                'pieces: patch features place drawn domains in space (flat or cylindrical), joint features weld the '
                'lines on which they meet (L, T, cross joints, closed boxes), rib features add beams along lines. Six '
                'global dofs per node (u_X, u_Y, u_Z, theta_X, theta_Y, theta_Z); per facet a CST membrane, MITC3 '
                'bending + transverse shear and a small drilling penalty in the facet frame. Thickness, shear '
                'correction and radius as settings, E, nu, rho per element. Supports fixed, pinned, prescribed '
                'constraint (chosen global dofs on edges or points), symmetry (axis-aligned mirror planes); normal '
                'pressure, global surface loads (self-weight), edge loads and point forces (time-dependent). Studies: '
                'stationary, eigenfrequency (consistent mass with rotary inertia), linear_buckling (geometric '
                'stiffness of the membrane forces; loads ticked constant_load stay while the load factor multiplies '
                'the others), time_dependent (quasi_static, Newmark, generalized-alpha, Rayleigh '
                'damping; initial values, energy monitors) and frequency_response (loads, base acceleration and layer '
                'voltages as amplitudes about the unloaded, prestressed or deformed shell; loss factors, Rayleigh '
                'damping) and load_path (large_deflection: equilibria through limit points, snap-through and '
                'snap-back). Outputs per element: u_X, u_Y, u_Z, |u|, u . n, rotations, '
                'velocities, membrane forces N_11, N_22, N_12 (N/m), moments M_11, M_22, M_12 (N m / m) and shear '
                'forces Q_1, Q_2 in the facet frame (1: mesh x, hoop on the cylinder), position X, Y, Z; scalars '
                'kinetic, strain and total energy. Flat with pinned edges and theta held along them it is exactly the '
                'plate type. Not here: joints of a shell with a 3D solid, hinges, shells meshed in 3D, surfaces '
                "through a pole of the sphere parameterisation (use 'explicit' or a hole), curved / higher-order "
                'elements (the CST membrane locks in bending-dominated curved shells: refine), strips that roll up. '
                'Layered sections (layer features: films, plies, piezoelectric sheets) with full membrane-bending '
                'coupling, film stress, thermal expansion, voltages and stresses per layer. large_deflection: '
                'stretching of plates and films, stress stiffening, buckled shapes; prestressed_modes: natural '
                'frequencies of the loaded shell.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, _RHO_PARAM, LOSS_FACTOR_PARAM),
    unset_values=PLATE_UNSET_VALUES,
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0},
    optional_material_schema=LOSS_SCHEMA,
    # the layer stresses only with layer features (renderer)
    output_fields=(*_ALL_FIELDS.values(), *RESPONSE_FIELD_INFOS.values()),
    source_slots=_SLOT_DOCS,
    supported_studies=(STATIONARY_STUDY, EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, TIME_DEPENDENT_STUDY,
                       FREQUENCY_RESPONSE_STUDY, LOAD_PATH_STUDY),
    frequency_sweep_methods=SWEEP_METHODS,
    default_study={'type': STATIONARY_STUDY},
    backends=('gpu', 'cpu'),   # host numpy / scipy on both
    create=with_constant_settings(_create),
    domain_requirements=_domain_requirements,
    solved_materials=stiff_material_names,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=steps_in_time,
    scalar_outputs=energy_scalar_outputs,
    scalar_outputs_help=ENERGY_SCALARS_HELP,
    grids=(TRIANGLE_MESH,),
)


def _selftest_cases():
    from .selftests_buckling_loads import CONSTANT_PLATE_CASES   # plate and shell
    from .selftests_laminate import LAMINATE_CASES   # layered plates and shells, large deflection
    from .selftests_load_path import LOAD_PATH_CASES   # stability check, load path beyond limit points
    from .selftests_shell import SHELL_CASES
    from .selftests_shell_dynamics import SHELL_DYNAMICS_CASES   # large deflection with inertia
    from .selftests_shell_structure import SHELL_STRUCTURE_CASES   # patches, joints, ribs
    return (SHELL_CASES + LAMINATE_CASES + SHELL_STRUCTURE_CASES + LOAD_PATH_CASES + SHELL_DYNAMICS_CASES
            + CONSTANT_PLATE_CASES)


def register(registry):
    """The shell type, the heat coupling of layered plates and shells (after the plate) and the self-test loader."""
    registry.register_physics(SHELL)
    registry.register_coupling(HEAT_LAYERED_THERMAL_STRAIN)
    registry.register_selftests(_selftest_cases)
