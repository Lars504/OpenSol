"""Model-layer definition of the 'shell' physics type (shell.ShellPhysics: flat-facet MITC3 + CST shell on a flat or
cylindrical surface mapped from the 2D triangle mesh): settings (surface, radius, thickness, shear correction,
drilling factor, eigen target), features (supports, constraint, pressure, surface / edge loads, point force, probe,
resonance and buckling tables), validation, estimates and the self-test loader. Registered by definition.register
(mechanics)."""
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, host_real_lu_bytes
from ...core.monitors import probe_result
from ...model.definition_helpers import merged_materials, validate_points_inside
from ...model.schema import (EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, STATIONARY_STUDY, FeatureType, Issue, Param,
                             PhysicsType, feature_path)
from .definition_beam import resonance_table_feature
from .definition_buckling import buckling_table_feature
from .definition_common import DENSITY_PARAM, plain_value
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .shell import DOF_NAMES, FIELD_INFOS, SURFACES, ShellPhysics

SHELL_TYPE_NAME = 'shell'
_ENTRIES_PER_NODE = 252         # 6 dofs x 6 dofs x ~7 neighbouring nodes
_PYTHON_CALLS = 150             # assembly and outputs (guess)
_CYLINDER_VISIBLE = (('surface', ('cylinder',)),)
_HOLDING = ('fixed', 'pinned', 'constraint', 'symmetry')
_DOF_LABELS = ('u_X', 'u_Y', 'u_Z', 'theta_X', 'theta_Y', 'theta_Z')

_SETTINGS = (
    Param('surface', 'choice', 'flat', label='Surface', choices=SURFACES,
          choice_labels=(('flat', 'Flat (X = x, Y = y, Z = 0)'),
                         ('cylinder', 'Cylinder about the Y axis (x = arc length)')),
          help="The 2D mesh is the parameter domain (x, y) of the shell surface: 'flat' X = x, Y = y, Z = 0; "
               "'cylinder' X = R sin(x / R), Y = y, Z = R cos(x / R) (x the arc length from the crown at X = 0, "
               'normal outward). Every triangle is a flat facet through its three mapped nodes.',
          tip='Shape of the shell: flat, or bent into a cylinder about the Y axis.'),
    Param('radius', 'float', 1.0, label='Cylinder radius', unit='m', min=0.0, min_exclusive=True,
          visible_if=_CYLINDER_VISIBLE,
          help='R of the cylinder (mid-surface); the mesh may span less than 2 pi R along x (no closed seam).',
          tip='Radius of the cylinder mid-surface.'),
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
)
_RHO_PARAM = replace(DENSITY_PARAM, help='Mass density: rho h per area and rho h^3 / 12 rotary inertia in the '
                                         'eigenfrequency study, where every shell element needs rho > 0.',
                     tip='Mass density, used by the eigenfrequency study.')


# ---- runtime helpers ----
def _support_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        face_edges = {face: ctx.boundary_edges([face]) for face in selection.outer_faces}
        outline = ctx.boundary_edges(selection.objects) if selection.objects else ()
        components = (tuple(index for index, name in enumerate(DOF_NAMES) if values[name])
                      if kind == 'constraint' else None)
        return solver.add_support(feature_spec.name, kind, face_edges, outline, components)
    return apply


def _support_result(session, solver, support, feature_spec, options):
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
    solver.add_pressure(_element_field(ctx, values['pressure'], mask, cells))


def _apply_surface_load(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    cells = np.asarray(to_host(mask), dtype=bool).reshape(-1)
    solver.add_surface_load(np.stack([_element_field(ctx, values[name], mask, cells)
                                      for name in ('f_x', 'f_y', 'f_z')], axis=1))


def _apply_edge_load(ctx, solver, feature_spec, values, selection):
    solver.add_edge_load(ctx.boundary_edges(selection.entities), [ctx.eval_scalar(values[name])
                                                                  for name in ('f_x', 'f_y', 'f_z')])


def _apply_point_force(ctx, solver, feature_spec, values, selection):
    force = [ctx.eval_scalar(values[name]) for name in ('f_x', 'f_y', 'f_z')]
    for name in selection.objects:
        solver.add_point_force(ctx.point_node(name), force)


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"shell_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_probe(ctx.point_node(selection.objects[0]), values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=FIELD_INFOS[probe.field_component].unit)


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    if vctx.objects(feature_spec.selection):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"symmetry '{feature_spec.name}' acts on outer faces only (a mirror plane), not on objects")]
    return []


def _validate_constraint(vctx, physics_spec, feature_spec, values):
    if not any(values.get(name) for name in DOF_NAMES):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"constraint '{feature_spec.name}' holds no dof: tick at least one")]
    return []


_SUPPORT_TEXT = (" Result 'table' [feature, F_x, F_y, F_z] (extras F_x, F_y, F_z): the global force the support exerts "
                 'on the shell in the last stationary solve.')
_HOLDS = {'fixed': ('Fixed', 'Clamps the selected edges: no displacement, no rotation.',
                    'all six dofs (u_X, u_Y, u_Z, theta_X, theta_Y, theta_Z) on every node of the selected edges.'),
          'pinned': ('Pinned', 'Holds the selected edges in place but lets the shell rotate about them.',
                     'the three displacements u_X, u_Y, u_Z on every node of the selected edges (rotations free).'),
          'symmetry': ('Symmetry', 'Makes the selected outer faces mirror planes of the shell.',
                       'the displacement along the mirror-plane normal and the two rotations about axes in the plane, '
                       'on every node of the selected outer faces. The plane contains the face edge and the surface '
                       'normal; its normal must be a global axis X, Y or Z there (flat: x faces X, y faces Y; '
                       'cylinder: y faces Y, the x face at x = 0 X, at x = pi R / 2 Z), else the run stops.'),
          'constraint': ('Prescribed constraint', 'Holds chosen global displacements and rotations on the selected '
                                                  'edges.',
                         'the ticked global dofs at zero on every node of the selected edges (e.g. a rigid diaphragm: '
                         'u_X and u_Z; a hard simple support of a flat shell on an x face: u_X, u_Y, u_Z and '
                         'theta_X).')}


def _support_params(kind):
    if kind != 'constraint':
        return ()
    return tuple(Param(name, 'bool', False, label=f'Hold {label}', help=f'Hold the global dof {label} at zero.',
                       tip=f'Tick to hold {label} at zero on the selected edges.')
                 for name, label in zip(DOF_NAMES, _DOF_LABELS))


def _vector_params(what, unit, default_z, field_dependent):
    return tuple(Param(name, 'float', default_z if axis == 'Z' else 0.0, label=f'{what} {axis}', unit=unit,
                       field_dependent=field_dependent, help=f'Global {axis} component of the {what.lower()}.',
                       tip=f'{what} along the global {axis} axis.')
                 for name, axis in (('f_x', 'X'), ('f_y', 'Y'), ('f_z', 'Z')))


_FEATURES = tuple(
    FeatureType(kind, _HOLDS[kind][0], 'boundary_condition', 'boundary', result_kind='table', summary=_HOLDS[kind][1],
                params=_support_params(kind), description=f'Holds {_HOLDS[kind][2]}{_SUPPORT_TEXT}',
                apply=_support_apply(kind), result=_support_result,
                validate={'symmetry': _validate_symmetry, 'constraint': _validate_constraint}.get(kind),
                grids=(TRIANGLE_MESH,))
    for kind in ('fixed', 'pinned', 'symmetry', 'constraint')) + (
    FeatureType('pressure', 'Pressure', 'domain_condition', 'domain',
                params=(Param('pressure', 'float', 1e3, label='Pressure', unit='Pa', field_dependent=True,
                              help='Load per area along the facet normal (flat: +Z, cylinder: outward; may use the '
                                   'parameter coordinates x, y; per element at its centroid).',
                              tip='Force per area pushing the shell along its normal (outward on a cylinder).'),),
                summary='Applies a pressure normal to the selected domains of the shell.',
                description='Pressure p [Pa] along the facet normal on the selected elements (p A / 3 per node, the '
                            'undeformed normal). Several add.',
                apply=_apply_pressure, grids=(TRIANGLE_MESH,)),
    FeatureType('surface_load', 'Surface load', 'domain_condition', 'domain',
                params=_vector_params('Force per area', 'Pa', -1e3, True),
                summary='Applies a force per area in a fixed global direction (self-weight, snow) on the shell.',
                description='Global force per area (f_x, f_y, f_z) [Pa] on the selected elements (per facet area, '
                            'f A / 3 per node; may use x, y). Several add.',
                apply=_apply_surface_load, grids=(TRIANGLE_MESH,)),
    FeatureType('edge_load', 'Edge load', 'boundary_condition', 'boundary',
                params=_vector_params('Force per length', 'N/m', -1e3, False),
                summary='Applies a force per length on edges of the shell.',
                description='Global force per length (f_x, f_y, f_z) [N/m] on the selected edges (outer faces, object '
                            'outlines, lines; the length measured on the surface, half per edge end). Several add.',
                apply=_apply_edge_load, grids=(TRIANGLE_MESH,)),
    FeatureType('point_force', 'Point force', 'source', 'point', object_kinds=('point',),
                params=_vector_params('Force', 'N', -1.0, False),
                summary='Applies a force at points of the shell.',
                description='Global force (f_x, f_y, f_z) [N] at the mesh node of each selected point.',
                apply=_apply_point_force, validate=validate_points_inside, grids=(TRIANGLE_MESH,)),
    FeatureType('shell_probe', 'Shell probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'u_z', label='Quantity', choices=tuple(FIELD_INFOS),
                              choice_labels=tuple((name, info.label) for name, info in FIELD_INFOS.items()),
                              help='Displacements and rotations: the nodal value (u_normal along the exact surface '
                                   'normal); forces and moments: the mean over the elements at the node (facet '
                                   'frame e1 along the mesh x direction, e2 along mesh y, e3 the normal).',
                              tip='Which quantity to record.'),),
                result_kind='timeseries', summary='Records a shell quantity at a point.',
                description="Result 'timeseries': one sample per stationary solve at the point's mesh node.",
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=(TRIANGLE_MESH,)),
    resonance_table_feature((TRIANGLE_MESH,)),
    buckling_table_feature((TRIANGLE_MESH,)),
)


# ---- validation ----
def _validate(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    issues = []
    if not any(feature.enabled and feature.type in _HOLDING for feature in physics_spec.features):
        issues.append(Issue('error', path, 'no fixed, pinned, constraint or symmetry edge: the shell can move as a '
                                           'rigid body'))
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection:
            continue
        rho = plain_value(properties.get('rho'), vctx.parameters)
        if vctx.study_type == EIGENFREQUENCY_STUDY and (properties.get('rho') is None or (rho is not None
                                                                                          and rho <= 0.0)):
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' has no density rho > 0: the eigenfrequency study needs "
                                'the shell mass'))
    return issues


# ---- factory ----
def _create(ctx, physics_spec, values):
    return ShellPhysics(ctx.domain, surface=values['surface'], radius=values['radius'], thickness=values['thickness'],
                        shear_correction=values['shear_correction'], drilling_factor=values['drilling_factor'],
                        target_frequency=values['target_frequency'])


# ---- estimates ----
def _unknowns(mesh) -> int:
    return 6 * int(mesh.n_nodes)


def _memory_estimate(settings_values, mesh, context):
    """Host: K and M (or K_sigma) CSR with the free-dof copies, and the SuperLU factor (2D heuristic x 6 dofs per
    node)."""
    unknowns = _unknowns(mesh)
    entries = _ENTRIES_PER_NODE * int(mesh.n_nodes)
    items = (('shell: K, M / K_sigma and their free-dof copies (host CSR)', 4 * FLOAT64_CSR_ENTRY_BYTES * entries),
             ('shell: SuperLU factor (host heuristic)', 6 * host_real_lu_bytes(unknowns, 2)))
    return MemoryEstimate.from_items(host_items=items)


def _time_estimate(settings_values, mesh, context):
    """One host LU and solve (stationary) or the factor of the eigen / buckling solve, plus the assembly."""
    unknowns = _unknowns(mesh)
    items = (te.TimeItem('shell: assembly', 'setup', 1.0, 'guess',
                         (te.HostStream(40 * FLOAT64_CSR_ENTRY_BYTES * _ENTRIES_PER_NODE * int(mesh.n_nodes)),
                          te.PythonCalls(_PYTHON_CALLS))),
             te.TimeItem('shell: sparse LU and solve', 'solve', 1.0, 'guess',
                         (te.HostLU(unknowns, dimensions=2, scale=6.0), te.HostSolve(unknowns, dimensions=2,
                                                                                     scale=6.0))))
    return te.TimeEstimate(items)


SHELL = PhysicsType(
    name=SHELL_TYPE_NAME,
    label='Shell (flat facets, flat or cylindrical)',
    default_instance_name='shell',
    group='structural',
    summary='Thin and thick shells: a flat sheet or a cylindrical panel drawn as its unrolled 2D outline; '
            'displacements, rotations, membrane forces, moments, natural frequencies and buckling loads.',
    description='Reissner-Mindlin shell of flat triangular facets: the 2D triangle mesh is the parameter domain of a '
                "flat surface or a cylinder about the Y axis (x = arc length), six global dofs per node (u_X, u_Y, "
                'u_Z, theta_X, theta_Y, theta_Z); per facet a CST membrane, MITC3 bending + transverse shear and a '
                'small drilling penalty in the facet frame. Thickness, shear correction and radius as settings, E, '
                'nu, rho per element. Supports fixed, pinned, prescribed constraint (chosen global dofs), symmetry '
                '(axis-aligned mirror planes); normal pressure, global surface loads (self-weight), edge loads and '
                'point forces. Studies: stationary, eigenfrequency (consistent mass with rotary inertia) and '
                'linear_buckling (geometric stiffness of the membrane forces). Outputs per element: u_X, u_Y, u_Z, '
                '|u|, u . n, rotations, membrane forces N_11, N_22, N_12 (N/m), moments M_11, M_22, M_12 (N m / m) '
                'and shear forces Q_1, Q_2 in the facet frame (1: mesh x, hoop on the cylinder). Flat with pinned '
                'edges and theta held along them it is exactly the plate type. Not here: shells meshed in 3D '
                '(tetrahedral-model sheets), doubly curved or general surfaces, closed cylinders (a sector with '
                'symmetry instead), geometric nonlinearity, time dependence, layered shells.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, _RHO_PARAM),
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0},
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY),
    default_study={'type': STATIONARY_STUDY},
    backends=('gpu', 'cpu'),   # host numpy / scipy on both
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    grids=(TRIANGLE_MESH,),
)


def _selftest_cases():
    from .selftests_shell import SHELL_CASES
    return SHELL_CASES


def register(registry):
    """The shell type and its self-test loader."""
    registry.register_physics(SHELL)
    registry.register_selftests(_selftest_cases)
