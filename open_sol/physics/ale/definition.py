"""Model-layer definition of 'moving_mesh' (ALE mesh displacement, COMSOL's Moving Mesh / Deformed Geometry):
settings, features (prescribed deformation of domains, prescribed boundary displacement, mesh slip, probe), validation,
memory estimate and the selftest loader (the cases live in coupling/selftests_ale.py, with the couplings that use the
mesh). Loaded lazily by the registry (physics/ale/__init__.py must not import it)."""
import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import (FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate,
                                     host_real_lu_bytes, solver_item)
from ...core.monitors import probe_result
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof, window_face_edges
from ...model.definition_helpers import validate_points_inside
from ...model.expressions import ExpressionError, compile_expression, error_message
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...solvers.host_direct import HOST_DIRECT_DOUBLE_BACK_ENDS
from ...solvers.roles import SolverRole
from .fields import COUPLED_NAMES, FIELD_INFOS, NODAL_FIELDS
from .solver import SMOOTHINGS, MovingMeshPhysics

TYPE_NAME = 'moving_mesh'
_GRIDS = (TRIANGLE_MESH,)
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

_NAMES_TEXT = 'parameters, x, y (reference position), t, coupled_x and coupled_y (the coupled displacement)'


def _displacement_params(default_x, default_y, what):
    return (Param('dx', 'str', default_x, label='Displacement x', unit='m',
                  help=f'x displacement of {what}: expression of {_NAMES_TEXT}.',
                  tip='Displacement along x; may use x, y, t, coupled_x and parameters.'),
            Param('dy', 'str', default_y, label='Displacement y', unit='m',
                  help=f'y displacement of {what}: expression of {_NAMES_TEXT}.',
                  tip='Displacement along y; may use x, y, t, coupled_y and parameters.'))


def _apply_domain(ctx, solver, feature_spec, values, selection):
    solver.add_prescribed_domain(feature_spec.name, ctx.domain_mask(selection.entities), values['dx'], values['dy'])


def _boundary_edges(ctx, selection):
    parts = [window_face_edges(ctx.domain.mesh, face) for face in selection.outer_faces]
    if selection.objects:
        parts.append(ctx.boundary_edges(selection.objects))
    return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)


def _apply_boundary(ctx, solver, feature_spec, values, selection):
    solver.add_prescribed_boundary(feature_spec.name, _boundary_edges(ctx, selection), values['dx'], values['dy'])


def _apply_slip(ctx, solver, feature_spec, values, selection):
    if selection.objects:
        raise ValueError(f"mesh_slip '{feature_spec.name}': outer faces only (an object outline has no fixed "
                         'normal direction)')
    for face in selection.outer_faces:
        solver.add_slip(f'{feature_spec.name}.{face}', window_face_edges(ctx.domain.mesh, face),
                        0 if face.startswith('x') else 1)


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"mesh_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_probe_node(values['field'], ctx.point_node(selection.objects[0]))


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit='m')


# ---- validation (CPU only) ----
def _validate_displacement(vctx, physics_spec, feature_spec, values):
    allowed = set(vctx.parameters) | {'x', 'y', 't'} | set(COUPLED_NAMES)
    issues = []
    for name in ('dx', 'dy'):
        try:
            compile_expression(str(values[name])).check_names(allowed, f'a mesh displacement may use {_NAMES_TEXT}')
        except ExpressionError as error:
            issues.append(Issue('error', feature_path(physics_spec, feature_spec), f'{name}: {error_message(error)}'))
    return issues


def _validate(vctx, physics_spec, settings_values):
    """Mesh kind and 2D; parameters named like the coupled displacement; a study that solves it."""
    issues = []
    path = ('physics', physics_spec.name)
    mesh_spec = vctx.spec.find_mesh(physics_spec)
    if mesh_spec is not None and mesh_spec.kind != TRIANGLE_MESH:
        issues.append(Issue('error', path, f"{TYPE_NAME} needs a triangle mesh; mesh '{mesh_spec.name}' is a "
                                           f"{mesh_spec.kind} mesh (tensor and tetrahedron meshes are not supported)"))
    clashes = sorted(set(COUPLED_NAMES) & set(vctx.parameters))
    if clashes:
        issues.append(Issue('error', path, f"parameters {', '.join(clashes)} clash with the {TYPE_NAME} names of the "
                                           'coupled displacement: rename them'))
    return issues


# ---- memory estimate ----
def _memory_estimate(settings_values, mesh, context):
    """Host: the P1 two-component smoothing CSR (assembly, its free block, the coupling block) and its SuperLU factor;
    displacement vectors; device: the float32 per-element state."""
    unknowns = 2 * int(mesh.n_nodes)
    entries = int(lagrange_entries_per_dof(mesh, 1) * unknowns * 2)
    host_items = [('smoothing CSR (assembly, free block, coupling block)', 3 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('displacement and coupled vectors (6 x float64)', 6 * FLOAT64_BYTES * unknowns),
                  (solver_item('linear', 'host SuperLU factor L + U (float64, FEM fill heuristic)'),
                   int(FEM_FILL_FACTOR * host_real_lu_bytes(unknowns, dimensions=2)))]
    items = [(f'element state ({len(FIELD_INFOS)} x float32)', len(FIELD_INFOS) * FLOAT32_BYTES * int(mesh.n_elements))]
    return MemoryEstimate.from_items(items, host_items=host_items)


def _create(ctx, physics_spec, values):
    if ctx.domain.grid_kind != TRIANGLE_MESH:
        raise ValueError(f"{TYPE_NAME} '{physics_spec.name}' needs a triangle mesh")
    return MovingMeshPhysics(ctx.domain, values['smoothing'], values['poisson_ratio'], values['stiffening'],
                             parameters=ctx.parameters, linear_solver=ctx.solvers(physics_spec.name).get('linear'))


_FEATURES = (
    FeatureType('prescribed_deformation', 'Prescribed deformation', 'domain_condition', 'domain',
                params=_displacement_params('coupled_x', 'coupled_y', 'every node of the selected domains'),
                summary='Moves every node of the selected domains by a given displacement, by default the coupled '
                        'displacement of a solid.',
                description='Every node of the selected window elements moves by (dx, dy); the defaults coupled_x / '
                            'coupled_y follow the displacement a solid_moving_mesh coupling writes (0 without one), so '
                            'the mesh of a deforming structure moves with it. Later features win on shared nodes.',
                apply=_apply_domain, validate=_validate_displacement, grids=_GRIDS),
    FeatureType('prescribed_mesh_displacement', 'Prescribed mesh displacement', 'boundary_condition', 'boundary',
                params=_displacement_params('0', '0', 'the selected boundaries'),
                summary='Moves the nodes of the selected boundaries by a given displacement.',
                description='The nodes of the selected outer faces and object outlines move by (dx, dy) (expressions; '
                            'x, y = the reference node position). Later features win on shared nodes.',
                apply=_apply_boundary, validate=_validate_displacement, grids=_GRIDS),
    FeatureType('mesh_slip', 'Mesh slip', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Lets the mesh slide along the selected outer faces.',
                description='Outer faces only: the normal displacement component (x on x_lo / x_hi, y on y_lo / y_hi) '
                            'is held at 0 and the tangential one is free (unless an earlier feature holds it). Every '
                            'other outer face is fixed by default.',
                apply=_apply_slip, grids=_GRIDS),
    FeatureType('mesh_probe', 'Mesh displacement probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('field', 'choice', 'mesh_displacement_y', label='Quantity', choices=NODAL_FIELDS,
                              help='Recorded mesh displacement component (or magnitude) [m].',
                              tip='Which displacement is recorded.'),),
                result_kind='timeseries',
                summary='Records the mesh displacement at a point after every solve.',
                description='Value at the mesh node of the point, one sample per solve (float32).',
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=_GRIDS),
)

_DESCRIPTION = (
    'Moving / deforming mesh (ALE, 2D triangles): solves a nodal P1 mesh displacement d that carries prescribed motion '
    'into the rest of the mesh by Laplace or pseudo-elastic smoothing (stiffened small elements), with the outer '
    'boundary fixed by default, mesh_slip faces sliding, prescribed_deformation domains and '
    'prescribed_mesh_displacement boundaries moving by expressions of parameters, x, y, t and the coupled solid '
    'displacement coupled_x / coupled_y (coupling solid_moving_mesh). The coupling moving_mesh_deformation hands the '
    'deformed mesh to a coefficient_form_pde on the same mesh, which then assembles on the deformed elements (e.g. '
    'electrostatics in a closing gap; pde_solid_electrostatic_force closes the MEMS loop). Quasi-static: the mesh '
    'follows its inputs at every solve or time step (no mesh-velocity term in the PDE time derivatives). Every solve '
    'raises on an inverted element. Fields: the displacement components and magnitude (nodal) and the deformed / '
    'reference area ratio per element, shown on the reference mesh.')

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
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    steps_in_time=lambda settings_values: False,
    dimensions=(2,),
    solver_roles={'linear': MESH_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host numpy assembly and factor; state arrays on the Domain's xp
    grids=_GRIDS,
)


def register(registry):
    """The moving_mesh type (its selftests are registered with the couplings in coupling/definitions_ale.py)."""
    registry.register_physics(MOVING_MESH)
