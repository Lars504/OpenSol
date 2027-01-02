"""Model-layer definition of 'moving_mesh' (ALE mesh displacement, moving mesh / deformed geometry; triangles and
tetrahedra):
settings, features (prescribed deformation of domains, prescribed boundary displacement, mesh slip, probe), validation,
memory estimate and the selftest loader (the cases live in coupling/selftests_ale.py, with the couplings that use the
mesh). Loaded lazily by the registry (physics/ale/__init__.py must not import it)."""
import numpy as np

from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, solver_item
from ...core.monitors import probe_result
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof, window_face_edges
from ...fem.diffusion3d import FEM_FILL_FACTOR_3D
from ...fem.mesh3d import window_faces
from ...model.definition_helpers import (coupling_target, face_conflicts, linear_solver_cudss, numpy_calls,
                                         validate_points_inside)
from ...model.expressions import ExpressionError, compile_expression, error_message
from ...model.geometry import resolve_geometry
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.direct_estimates import mesh_superlu_bytes
from ...solvers.host_direct import HOST_DIRECT_DOUBLE_BACK_ENDS
from ...solvers.roles import SolverRole
from .fields import COUPLED_NAMES, COUPLED_NAMES_3D, FIELD_INFOS, NODAL_FIELDS_3D, THREE_D_FIELD_INFOS
from .solver import SMOOTHINGS, MovingMeshPhysics

TYPE_NAME = 'moving_mesh'
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
MESH_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                              setting_choices={'back_end': ('auto', 'scipy_splu', 'cudss') + HOST_DIRECT_DOUBLE_BACK_ENDS})

_SETTINGS = (
    Param('smoothing', 'choice', 'laplace', label='Mesh smoothing', choices=SMOOTHINGS,
          choice_labels=(('laplace', 'Laplace'), ('pseudo_elastic', 'Pseudo-elastic (linear solid)')),
          help='laplace: each displacement component solves -div(w grad d) = 0; pseudo_elastic: -div(w sigma(d)) = 0 '
               'of a plane-strain solid (E = 1, poisson_ratio), which keeps elements better shaped under shear.',
          tip='How the prescribed motion spreads into the free part of the mesh.'),
    Param('poisson_ratio', 'float', 0.3, label='Pseudo-elastic Poisson ratio', min=-0.99, max=0.49,
          visible_if=(('smoothing', ('pseudo_elastic',)),),
          help='Poisson ratio of the pseudo-elastic smoothing solid (no physical meaning).',
          tip='Poisson ratio of the fictitious solid that smooths the mesh.'),
    Param('stiffening', 'bool', True, label='Stiffen small elements',
          help='Weight w = mean element area / element area: small elements (narrow gaps, refined corners) move almost '
               'rigidly and the large ones absorb the deformation. Off: w = 1.',
          tip='Makes small elements stiffer so they keep their shape.'),
)

_NAMES_TEXT = ('parameters, x, y (z) (reference position), t, coupled_x, coupled_y (coupled_z) (the coupled '
               'displacement; z names in 3D only)')
# dz texts a 2D model accepts: 0, or prescribed_deformation's default coupled_z (no 2D coupling writes a z
# displacement, so it is 0 there too); the applies hand the solver '0' for each
_PLANAR_DZ = ('', '0', COUPLED_NAMES_3D[2])


def _displacement_params(default_x, default_y, default_z, what):
    return (Param('dx', 'str', default_x, label='Displacement x', unit='m',
                  help=f'x displacement of {what}: expression of {_NAMES_TEXT}.',
                  tip='Displacement along x; may use x, y, t, coupled_x and parameters.'),
            Param('dy', 'str', default_y, label='Displacement y', unit='m',
                  help=f'y displacement of {what}: expression of {_NAMES_TEXT}.',
                  tip='Displacement along y; may use x, y, t, coupled_y and parameters.'),
            Param('dz', 'str', default_z, label='Displacement z', unit='m',
                  help=f'z displacement of {what} (3D models only; in 2D it must stay 0 or coupled_z, which is 0 '
                       f'there): expression of {_NAMES_TEXT}.',
                  tip='Displacement along z in a 3D model; may use x, y, z, t, coupled_z and parameters.'))


def _three_d(ctx) -> bool:
    return ctx.domain.grid_kind == TETRAHEDRON_MESH


def _dz(ctx, values) -> str:
    """dz for the solver: as given in 3D; in 2D a _PLANAR_DZ text becomes '0' (any other is passed on: the solver
    refuses it)."""
    if _three_d(ctx) or str(values['dz']).strip() not in _PLANAR_DZ:
        return values['dz']
    return '0'


def _apply_domain(ctx, solver, feature_spec, values, selection):
    solver.add_prescribed_domain(feature_spec.name, ctx.domain_mask(selection.entities), values['dx'], values['dy'],
                                 _dz(ctx, values))


def _boundary_facets(ctx, selection):
    """Mesh edges (triangles: the window edge of outer faces + object outlines) or faces (tetrahedra)."""
    if _three_d(ctx):
        return ctx.boundary_faces(selection.entities)
    parts = [window_face_edges(ctx.domain.mesh, face) for face in selection.outer_faces]
    if selection.objects:
        parts.append(ctx.boundary_edges(selection.objects))
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)


def _apply_boundary(ctx, solver, feature_spec, values, selection):
    solver.add_prescribed_boundary(feature_spec.name, _boundary_facets(ctx, selection), values['dx'], values['dy'],
                                   _dz(ctx, values))


def _apply_slip(ctx, solver, feature_spec, values, selection):
    if selection.objects:
        raise ValueError(f"mesh_slip '{feature_spec.name}': outer faces only (an object outline has no fixed "
                         'normal direction)')
    mesh = ctx.domain.mesh
    for face in selection.outer_faces:
        facets = window_faces(mesh, face) if _three_d(ctx) else window_face_edges(mesh, face)
        solver.add_slip(f'{feature_spec.name}.{face}', facets, 'xyz'.index(face[0]))


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"mesh_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    if _three_d(ctx):
        return solver.add_probe_at(values['field'], ctx.point_position(selection.objects[0]))
    return solver.add_probe_node(values['field'], ctx.point_node(selection.objects[0]))


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit='m')


# ---- validation (CPU only) ----
_BOTH_ON_A_FACE = {frozenset({'prescribed_mesh_displacement', 'mesh_slip'}):   # definition_helpers.face_conflicts
                   'a prescribed_mesh_displacement holds every component, 0 across the face included'}


def _validate_displacement(vctx, physics_spec, feature_spec, values):
    """Expression names per dimension; dz stays 0 (or the default coupled_z, also 0) in 2D."""
    three_d = vctx.spec.dimensions == 3
    allowed = set(vctx.parameters) | {'x', 'y', 't'} | set(COUPLED_NAMES_3D if three_d else COUPLED_NAMES)
    if three_d:
        allowed.add('z')
    issues = []
    path = feature_path(physics_spec, feature_spec)
    for name in ('dx', 'dy', 'dz') if three_d else ('dx', 'dy'):
        try:
            compile_expression(str(values[name])).check_names(allowed, f'a mesh displacement may use {_NAMES_TEXT}')
        except ExpressionError as error:
            issues.append(Issue('error', path, f'{name}: {error_message(error)}'))
    if not three_d and str(values['dz']).strip() not in _PLANAR_DZ:
        issues.append(Issue('error', path, f"dz = {values['dz']!r}: a 2D model has no z displacement (set it to 0)"))
    return issues


def _validate_probe(vctx, physics_spec, feature_spec, values):
    issues = validate_points_inside(vctx, physics_spec, feature_spec, values)
    if vctx.spec.dimensions != 3 and values['field'] == 'mesh_displacement_z':
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            'mesh_displacement_z exists in 3D models only'))
    return issues


def _validate(vctx, physics_spec, settings_values):
    """Mesh kind (triangles / tetrahedra); parameters named like the coupled displacement."""
    issues = []
    path = ('physics', physics_spec.name)
    mesh_spec = vctx.spec.find_mesh(physics_spec)
    if mesh_spec is not None and mesh_spec.kind not in _GRIDS:
        issues.append(Issue('error', path, f"{TYPE_NAME} needs a triangle or tetrahedron mesh; mesh '{mesh_spec.name}' "
                                           f'is a {mesh_spec.kind} mesh (tensor meshes are not supported)'))
    issues += face_conflicts(vctx, physics_spec, ('prescribed_mesh_displacement', 'mesh_slip'), path,
                             holds=lambda feature: True, both=_BOTH_ON_A_FACE)
    clashes = sorted(set(COUPLED_NAMES_3D) & set(vctx.parameters))
    if clashes:
        issues.append(Issue('error', path, f"parameters {', '.join(clashes)} clash with the {TYPE_NAME} names of the "
                                           'coupled displacement: rename them'))
    return issues


# ---- memory estimate ----
def _memory_estimate(settings_values, mesh, context):
    """Host: the P1 d-component smoothing CSR (assembly, its free block, the coupling block) and its SuperLU factor;
    displacement vectors; device: the float32 per-element state."""
    three_d = mesh.kind == TETRAHEDRON_MESH
    dimensions = 3 if three_d else 2
    unknowns = dimensions * int(mesh.n_nodes)
    entries = int(lagrange_entries_per_dof(mesh, 1) * unknowns * dimensions)
    n_fields = dimensions + 2   # components, magnitude, measure ratio
    host_items = [('smoothing CSR (assembly, free block, coupling block)', 3 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('displacement and coupled vectors (6 x float64)', 6 * FLOAT64_BYTES * unknowns),
                  (solver_item('linear', 'host SuperLU factor L + U (float64, counted fill)'),
                   mesh_superlu_bytes(mesh, 1, unknowns, entries, components=dimensions))]
    items = [(f'element state ({n_fields} x float32)', n_fields * FLOAT32_BYTES * int(mesh.n_elements))]
    return MemoryEstimate.from_items(items, host_items=host_items)


# ---- run-time estimate ----
MESH_STATE_ITEM = 'displacement update, inverted-element check and element state'
# float64 values moved per element of one solve, counted from solver.py: _measure_ratio (node ids, moved corners, spans,
# determinants) and _publish (corner gathers, means, the float32 copies) on triangles / tetrahedra; per node the fixed
# values, the coupling product, the scatters and the displacement norm
_VALUES_PER_ELEMENT = {2: 90, 3: 160}
_VALUES_PER_NODE = {2: 40, 3: 60}
_SOLVE_NUMPY_CALLS = 60


def _free_unknowns(mesh, context, dimensions) -> float:
    """Smoothing unknowns: the nodes off the held outline (2E - 3T edges, or half of the 2F - 4T faces) and outside the
    prescribed_deformation domains (the tangential unknowns of a mesh_slip face are not added back)."""
    elements = int(mesh.n_elements)
    outline = (2 * int(mesh.n_edges) - 3 * elements if dimensions == 2
               else 0.5 * (2 * int(mesh.n_faces) - 4 * elements))
    selected = [entity for feature in context.physics_spec.features
                if feature.enabled and feature.type == 'prescribed_deformation' for entity in feature.selection]
    moved = 0.0
    if selected:
        shapes = resolve_geometry(context.spec, context.parameters, errors={})
        moved = min(context.selection_cells(selected, shapes) / max(elements, 1), 1.0)
    return max(dimensions * (int(mesh.n_nodes) - max(outline, 0)) * (1.0 - moved), 1.0)


def _time_estimate(settings_values, mesh, context):
    """One factorisation of the smoothing operator (at build), then per change of the coupled displacement or of t a back
    substitution and the displacement update."""
    dimensions = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    unknowns = _free_unknowns(mesh, context, dimensions)
    texts = [feature.params.get(name) for feature in context.physics_spec.features if feature.enabled
             for name in ('dx', 'dy', 'dz') if feature.params.get(name) not in (None, '')]
    driven = coupling_target(context)
    if context.time_dependent and (driven or any('t' in compile_expression(str(text)).names for text in texts)):
        solves, kind, limit, per_step = 1.0, 'bounded', None, True
    else:
        solves, kind, limit = context.static_solves() if driven else (1.0, 'exact', None)
        per_step = False
    n_fields = dimensions + 2
    update_ops = (te.HostStream(FLOAT64_BYTES * (_VALUES_PER_ELEMENT[dimensions] * float(mesh.n_elements)
                                                 + _VALUES_PER_NODE[dimensions] * float(mesh.n_nodes))),
                  te.Transfer(n_fields * FLOAT32_BYTES * float(mesh.n_elements)), numpy_calls(_SOLVE_NUMPY_CALLS))
    fill = FEM_FILL_FACTOR_3D[1] if dimensions == 3 else FEM_FILL_FACTOR
    host = {} if linear_solver_cudss(context.solvers) else {'backend': 'cpu'}
    return te.combine((
        te.TimeEstimate((te.TimeItem(MESH_STATE_ITEM, 'solve', solves, kind, update_ops, limit=limit, per_step=per_step,
                                     counter=('solvers', context.name, 'counters', 'linear_solves')),)),
        context.solver_work('linear', unknowns=unknowns,
                            nnz=lagrange_entries_per_dof(mesh, 1) * unknowns * dimensions, value_bytes=FLOAT64_BYTES,
                            dimensions=dimensions, solves=solves, solves_kind=kind, per_step=per_step,
                            factorizations=1.0, factorizations_per_step=False, factor_scale=fill, solve_scale=fill,
                            **host)))


def _create(ctx, physics_spec, values):
    if ctx.domain.grid_kind not in _GRIDS:
        raise ValueError(f"{TYPE_NAME} '{physics_spec.name}' needs a triangle or tetrahedron mesh")
    return MovingMeshPhysics(ctx.domain, values['smoothing'], values['poisson_ratio'], values['stiffening'],
                             parameters=ctx.parameters, linear_solver=ctx.solvers(physics_spec.name).get('linear'))


_FEATURES = (
    FeatureType('prescribed_deformation', 'Prescribed deformation', 'domain_condition', 'domain',
                params=_displacement_params('coupled_x', 'coupled_y', 'coupled_z',
                                            'every node of the selected domains'),
                summary='Moves every node of the selected domains by a given displacement, by default the coupled '
                        'displacement of a solid.',
                description='Every node of the selected window elements moves by (dx, dy[, dz]); the defaults '
                            'coupled_x / coupled_y / coupled_z follow the displacement a solid_moving_mesh coupling '
                            'writes (0 without one), so the mesh of a deforming structure moves with it. Later '
                            'features win on shared nodes.',
                apply=_apply_domain, validate=_validate_displacement, grids=_GRIDS),
    FeatureType('prescribed_mesh_displacement', 'Prescribed mesh displacement', 'boundary_condition', 'boundary',
                params=_displacement_params('0', '0', '0', 'the selected boundaries'),
                summary='Moves the nodes of the selected boundaries by a given displacement.',
                description='The nodes of the selected outer faces and object outlines (3D: interface faces) move by '
                            '(dx, dy[, dz]) (expressions; x, y, z = the reference node position). Later features win '
                            'on shared nodes.',
                apply=_apply_boundary, validate=_validate_displacement, grids=_GRIDS),
    FeatureType('mesh_slip', 'Mesh slip', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Lets the mesh slide along the selected outer faces.',
                description='Outer faces only: the normal displacement component (x on x_lo / x_hi, y on y_lo / y_hi, '
                            'z on z_lo / z_hi) is held at 0 and the tangential ones are free (unless an earlier '
                            'feature holds them). Every other outer face is fixed by default.',
                apply=_apply_slip, grids=_GRIDS),
    FeatureType('mesh_probe', 'Mesh displacement probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('field', 'choice', 'mesh_displacement_y', label='Quantity', choices=NODAL_FIELDS_3D,
                              help='Recorded mesh displacement component (or magnitude) [m]; mesh_displacement_z in '
                                   '3D only.',
                              tip='Which displacement is recorded.'),),
                result_kind='timeseries',
                summary='Records the mesh displacement at a point after every solve.',
                description='Value at the mesh node of the point (3D: P1 interpolation at the point), one sample per '
                            'solve (float32).',
                apply=_apply_probe, result=_probe_result, validate=_validate_probe, grids=_GRIDS),
)

_DESCRIPTION = (
    'Moving / deforming mesh (ALE, 2D triangles and 3D tetrahedra): solves a nodal P1 mesh displacement d that carries '
    'prescribed motion into the rest of the mesh by Laplace or pseudo-elastic smoothing (stiffened small elements), '
    'with the outer boundary fixed by default, mesh_slip faces sliding, prescribed_deformation domains and '
    'prescribed_mesh_displacement boundaries moving by expressions of parameters, x, y (z), t and the coupled solid '
    'displacement coupled_x / coupled_y (/ coupled_z) (coupling solid_moving_mesh from solid_mechanics or '
    'solid_mechanics_3d). The coupling moving_mesh_deformation hands the deformed mesh to a coefficient_form_pde, '
    'general_form_pde, weak_form_pde, electrostatics, electric_currents, electric_currents_ac, '
    'electric_currents_transient or heat on the same mesh, which then assembles on the deformed elements (e.g. '
    'electrostatics in a closing gap; electrostatic_solid_force or pde_solid_electrostatic_force closes the MEMS '
    'loop). Quasi-static: the mesh follows its inputs at every solve or time step; a time-dependent '
    'coefficient / general / weak form PDE takes the mesh velocity (ALE convection of its rate terms), transient heat refuses a moving '
    'mesh after its first step. Every solve raises on an inverted element. Fields: the displacement components and '
    'magnitude (nodal) and the deformed / reference area (3D: volume) ratio per element, shown on the reference mesh. '
    'Not here: pressure_acoustics on a deformed mesh; curved P2 geometry does not follow the motion (P2 edge nodes '
    'move with the mean of their ends).')

MOVING_MESH = PhysicsType(
    name=TYPE_NAME,
    label='Moving mesh',
    default_instance_name='mesh',
    description=_DESCRIPTION,
    summary='Deforms the mesh to follow a moving boundary or a deforming structure, so another physics can be solved '
            'on the changed geometry.',
    settings=_SETTINGS,
    features=_FEATURES,
    state_fields=tuple(FIELD_INFOS.values()),
    output_fields=tuple(FIELD_INFOS.values()) + tuple(THREE_D_FIELD_INFOS.values()),   # z, volume_ratio: 3D only
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=lambda settings_values: False,
    dimensions=(2, 3),
    solver_roles={'linear': MESH_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host numpy assembly and factor; state arrays on the Domain's xp
    grids=_GRIDS,
)


def register(registry):
    """The moving_mesh type (its selftests are registered with the couplings in coupling/definitions_ale.py)."""
    registry.register_physics(MOVING_MESH)
