"""Model-layer definition of the 'plate' physics type (plate.MindlinPlatePhysics: Reissner-Mindlin MITC3 on 2D triangle
meshes): settings (thickness, shear correction, eigen target, in-plane prestress, time integration), features
(supports, pressure, point force, initial values, probe, energy monitor, resonance and buckling tables), validation,
estimates and the self-test loader; layered sections: definition_laminate, frequency response:
definition_plate_shell_response. Registered by definition.register
(mechanics)."""
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import FACES, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate
from ...core.monitors import probe_result
from ...model.definition_helpers import validate_points_inside
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, LINEAR_BUCKLING_STUDY,
                             STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path)
from ...solvers.direct_estimates import mesh_superlu_bytes
from .definition_beam import mode_shapes_feature, resonance_table_feature
from .definition_buckling import buckling_table_feature
from .definition_common import DENSITY_PARAM, background_context, solid_study
from .definition_constant_loads import constant_memory_items, coupled_drive_issues
from .definition_laminate import (TEMPERATURE_SLOT_DOC, in_plane_note, layer_features, layer_memory_items,
                                  layer_time_items, layers_carry_mass, stack_issues, stack_kwargs, stack_settings)
from .definition_plate_film import FILM_FEATURE_TYPES, film_issues, film_memory_items, film_time_items
from .definition_plate_shell_response import (LOSS_FACTOR_PARAM, LOSS_SCHEMA, response_features, response_issues,
                                              response_memory_items, response_support_result, response_time_items)
from .definition_reaction_history import with_reaction_history
from .definition_structural_dynamics import (ENERGY_SCALARS_HELP, TIME_FACTOR_PARAM, dynamics_kwargs,
                                             energy_monitor_feature, energy_scalar_outputs, initial_values_feature,
                                             mass_issues, node_values, selected_nodes, steps_in_time, time_function,
                                             time_param, time_settings, time_step_items)
from .laminate import LAYER_FIELD_INFOS, TEMPERATURE_SLOT
from .definition_unset import PLATE_UNSET_VALUES
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .plate import FIELD_INFOS, RESPONSE_FIELD_INFOS, SUPPORT_KINDS, MindlinPlatePhysics
from .plate_film import FILM_FIELD_INFOS
from .plate_shell_response import SWEEP_METHODS

PLATE_TYPE_NAME = 'plate'
_ALL_FIELDS = {**FIELD_INFOS, **LAYER_FIELD_INFOS, **FILM_FIELD_INFOS}
_ENTRIES_PER_NODE = 63          # 3 dofs x 3 dofs x ~7 neighbouring nodes
_PYTHON_CALLS = 120             # assembly and outputs (guess)
_PRESTRESS = ('prestress_n_xx', 'prestress_n_yy', 'prestress_n_xy')
_CONSTANT_PRESTRESS = ('constant_n_xx', 'constant_n_yy', 'constant_n_xy')   # not scaled by linear_buckling
_SLOT_DOCS = {
    'coupled_pressure': ('Pa', 'Force per area along +z from couplings (currents_sheet_lorentz_force), one value per '
                               'mesh element, added to the pressure features; each transfer replaces it, elements '
                               'off the plate drop it. Enters the stationary and time_dependent solves and, always '
                               'as an amplitude of the drive (there is no setting that keeps it constant), the '
                               'frequency_response, not the eigenfrequency and buckling ones.'),
    TEMPERATURE_SLOT: TEMPERATURE_SLOT_DOC}
_INITIAL_DOFS = (('w', 'Deflection w', 'm'), ('rotation_x', 'Rotation beta_x', 'rad'),
                 ('rotation_y', 'Rotation beta_y', 'rad'))

_SETTINGS = (
    Param('thickness', 'float', 1e-3, label='Plate thickness', unit='m', min=0.0, min_exclusive=True,
          help='h: bending stiffness D = E h^3 / (12 (1 - nu^2)), shear stiffness kappa G h, mass rho h and rotary '
               'inertia rho h^3 / 12 per area.',
          tip='Thickness of the plate.'),
    Param('shear_correction', 'float', 5.0 / 6.0, label='Shear correction factor', unit='1', min=0.0,
          min_exclusive=True, help='kappa of the transverse shear stiffness kappa G h (Reissner: 5/6).',
          tip='Shear correction factor, 5/6 for a homogeneous plate.'),
    Param('target_frequency', 'float', 0.0, label='Eigenfrequency target', unit='Hz', min=0.0,
          help='Eigenfrequency study: the modes nearest this frequency come first (0: the lowest modes).',
          tip='The eigenfrequency study finds the modes closest to this frequency; 0 gives the lowest ones.'),
    *(Param(name, 'float', 0.0, label=label, unit='N/m',
            help=f'{symbol} of the uniform in-plane membrane force (tension > 0): its geometric stiffness '
                 'int grad(w)^T N grad(w) dA stiffens (tension) or softens (compression) every study; '
                 'linear_buckling multiplies it by the load factor.',
            tip=f'{tip} (N/m, tension positive); the load the buckling study scales.')
      for name, label, symbol, tip in (('prestress_n_xx', 'Prestress N_xx', 'N_xx', 'In-plane force along x'),
                                       ('prestress_n_yy', 'Prestress N_yy', 'N_yy', 'In-plane force along y'),
                                       ('prestress_n_xy', 'Prestress N_xy', 'N_xy', 'In-plane shear force'))),
    *(Param(name, 'float', 0.0, label=label, unit='N/m',
            help=f'{symbol} of a second uniform in-plane force (tension > 0) that adds to the prestress in every '
                 'study; linear_buckling keeps it constant while the load factor multiplies the prestress alone.',
            tip=f'{tip} that is always there (N/m, tension positive), while the buckling study raises the prestress '
                'above it.')
      for name, label, symbol, tip in (
          ('constant_n_xx', 'Constant prestress N_xx', 'N_xx', 'In-plane force along x'),
          ('constant_n_yy', 'Constant prestress N_yy', 'N_yy', 'In-plane force along y'),
          ('constant_n_xy', 'Constant prestress N_xy', 'N_xy', 'In-plane shear force'))),
    *time_settings('plate'),
    *stack_settings('plate'),
)
_RHO_PARAM = replace(DENSITY_PARAM, help='Mass density: rho h per area and rho h^3 / 12 rotary inertia in the '
                                         'eigenfrequency and frequency_response studies and the dynamic time '
                                         'integrations, where every plate '
                                         'element needs rho > 0.',
                     tip='Mass density, used by eigenfrequencies and dynamics.')


# ---- runtime helpers ----
def _support_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        face_edges = {face: ctx.boundary_edges([face]) for face in selection.outer_faces}
        outline = ctx.boundary_edges(selection.objects) if selection.objects else ()
        return solver.add_support(feature_spec.name, kind, face_edges, outline)
    return apply


def _support_result(session, solver, support, feature_spec, options):
    response = response_support_result(solver, support)
    if response is not None:
        return response
    force = solver.reaction(support)
    return {'kind': 'table', 'columns': ['feature', 'F_z'], 'units': ['', 'N'], 'rows': [[support.name, force]],
            'F_z': force}


def _apply_pressure(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    cells = np.asarray(to_host(mask), dtype=bool).reshape(-1)
    pressure = np.asarray(to_host(ctx.eval_field(values['pressure'], mask)), dtype=np.float64)
    pressure = np.broadcast_to(pressure.reshape(-1) if pressure.ndim else pressure, cells.shape)
    solver.add_pressure(np.where(cells, pressure, 0.0), time_function(ctx, values['time_factor']))


def _apply_point_force(ctx, solver, feature_spec, values, selection):
    force = time_function(ctx, values['force'])
    for name in selection.objects:
        solver.add_point_force(ctx.point_node(name), force)


def _apply_initial_values(ctx, solver, feature_spec, values, selection):
    nodes = selected_nodes(ctx, solver, selection)
    points = np.asarray(to_host(solver.domain.mesh.points), dtype=np.float64)[nodes]
    displacement = np.stack([node_values(ctx, values[name], points) for name, _, _ in _INITIAL_DOFS], axis=1)
    velocity = np.stack([node_values(ctx, values[f'velocity_{name}'], points) for name, _, _ in _INITIAL_DOFS], axis=1)
    solver.set_initial_values(nodes, displacement, velocity)


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"plate_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_probe(ctx.point_node(selection.objects[0]), values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=_ALL_FIELDS[probe.field_component].unit)


def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    if vctx.objects(feature_spec.selection):
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      f"symmetry '{feature_spec.name}' acts on outer faces only (a mirror plane), not on objects")]
    return []


_SUPPORT_TEXT = (" Result 'table' [feature, F_z] (extra F_z): the transverse force the support exerts on the plate in "
                 'the last stationary solve or time step (dynamics: inertia and damping forces included); '
                 'frequency_response: its complex amplitude per frequency.')
_HOLDS = {'clamped': ('Clamped', 'Holds the selected edges: no deflection, no rotation.',
                      'w, beta_x and beta_y on every node of the selected edges.'),
          'simply_supported': ('Simply supported', 'Holds the selected edges in place but lets the plate rotate '
                                                   'about them.',
                               "w and, on outer faces, the rotation along the face ('hard' support: beta_y on x faces, "
                               'beta_x on y faces); object outlines hold w only.'),
          'symmetry': ('Symmetry', 'Supports the selected outer faces as if the plate went on mirrored beyond them; '
                                   'results stay those of the drawn part.',
                       'the rotation across the face (beta_x on x faces, beta_y on y faces); outer faces only. No '
                       'model mirror plane: fields do not unfold; integrals, support forces and energies are those of '
                       'the drawn part.')}
_INITIAL_PARAMS = tuple(
    Param(f'{prefix}{name}', 'float', 0.0, label=f'{what}{label}', unit=f'{unit}{per}', field_dependent=True,
          help=f'{what}{label} at t = 0 (may use x, y).', tip=f'{what}{label} the run starts from.')
    for prefix, what, per in (('', '', ''), ('velocity_', 'Rate of ', '/s'))
    for name, label, unit in _INITIAL_DOFS)
_FEATURES = tuple(
    FeatureType(kind, _HOLDS[kind][0], 'boundary_condition', 'boundary', result_kind='table', summary=_HOLDS[kind][1],
                description=f'Holds {_HOLDS[kind][2]}{_SUPPORT_TEXT}', apply=_support_apply(kind),
                result=_support_result, validate=_validate_symmetry if kind == 'symmetry' else None,
                grids=(TRIANGLE_MESH,))
    for kind in SUPPORT_KINDS) + (
    FeatureType('pressure', 'Pressure', 'domain_condition', 'domain',
                params=(Param('pressure', 'float', -1e3, label='Pressure', unit='Pa', field_dependent=True,
                              help='Load per area along +z (may use x, y; per element at its centroid).',
                              tip='Force per area pushing the plate along +z.'),
                        TIME_FACTOR_PARAM),
                summary='Applies a pressure on the selected domains of the plate.',
                description='Pressure p x time_factor(t) [Pa] along +z on the selected elements (consistent P1 loads). '
                            'Several add.',
                apply=_apply_pressure, grids=(TRIANGLE_MESH,)),
    FeatureType('point_force', 'Point force', 'source', 'point', object_kinds=('point',),
                params=(time_param('force', 'Force', 'N', 'Force along +z at the point node (may use t).',
                                   'Force pushing the plate along +z at the point.', default=-1.0),),
                summary='Applies a force at points of the plate.',
                description='Force F [N] along +z at the mesh node of each selected point (an expression of t is '
                            'evaluated at the end of each time step).',
                apply=_apply_point_force, validate=validate_points_inside, grids=(TRIANGLE_MESH,)),
    initial_values_feature(_INITIAL_PARAMS, _apply_initial_values, 'plate', 'w, beta_x, beta_y and their rates'),
    FeatureType('plate_probe', 'Plate probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'w', label='Quantity', choices=tuple(_ALL_FIELDS),
                              choice_labels=tuple((name, info.label) for name, info in _ALL_FIELDS.items()),
                              help='w, rotations and velocity: the nodal value; moments, shear and layer stresses '
                                   '(these need layer features): the mean over the elements at the node, where the '
                                   'section changes there those of the side of larger magnitude, with a warning. '
                                   'film_*: need a fluid_film; the pressure is the nodal value.',
                              tip='Which quantity to record.'),),
                result_kind='timeseries', summary='Records a plate quantity at a point.',
                description="Result 'timeseries': one sample per stationary solve or time step at the point's mesh "
                            'node.',
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=(TRIANGLE_MESH,)),
    *FILM_FEATURE_TYPES,
    *layer_features('plate'),
    energy_monitor_feature('plate'),
    resonance_table_feature((TRIANGLE_MESH,)),
    mode_shapes_feature((TRIANGLE_MESH,), 'a closed slab of the plate thickness; under layers between the '
                                          'underside and the upper side of each stack, with its mean density'),
    buckling_table_feature((TRIANGLE_MESH,)),
    *response_features('plate', ('w',), ('z',), lambda solver, functions, values: solver.add_base_acceleration(
        functions[0])),
)
_FEATURES = with_reaction_history(_FEATURES, _support_result, (TRIANGLE_MESH,))


# ---- validation ----
def _hinge_issues(path, holding, physics_spec) -> list:
    """Error when the only holds are simply supported on one straight outer face: w on a line, the rotation about it
    free (a symmetry face of the same axis holds that rotation: beta_x on x faces, beta_y on y faces)."""
    faces = {face for feature in holding for face in feature.selection}
    if any(feature.type == 'clamped' for feature in holding) or len(faces) != 1 or not faces <= set(FACES):
        return []
    face = next(iter(faces))
    if any(feature.enabled and feature.type == 'symmetry' and any(name[0] == face[0] for name in feature.selection)
           for feature in physics_spec.features):
        return []
    return [Issue('error', path, f'the only support is simply_supported on {face}: the plate can rotate about that '
                                 'edge as a rigid body (a singular stiffness); clamp it or support a second edge or '
                                 'line')]


def _validate(vctx, physics_spec, settings_values):
    vctx = background_context(vctx, physics_spec)
    path = ('physics', physics_spec.name)
    issues = []
    holding = [feature for feature in physics_spec.features
               if feature.enabled and feature.type in ('clamped', 'simply_supported')]
    if not holding:
        issues.append(Issue('error', path, 'no clamped or simply_supported edge: the plate can move as a rigid body'))
    else:
        issues.extend(_hinge_issues(path, holding, physics_spec))
    if vctx.study_type == LINEAR_BUCKLING_STUDY and not any(settings_values.get(name) for name in _PRESTRESS):
        issues.append(Issue('error', path, f'the {LINEAR_BUCKLING_STUDY} study of the plate scales its in-plane '
                                           'prestress: set prestress_n_xx, prestress_n_yy or prestress_n_xy (the '
                                           'transverse loads and the constant prestress are not scaled)'))
    if not layers_carry_mass(physics_spec):
        issues.extend(mass_issues(vctx, settings_values, 'plate'))
    issues.extend(stack_issues(vctx, physics_spec, settings_values, 'plate_probe'))
    issues.extend(in_plane_note(vctx, physics_spec))
    issues.extend(film_issues(vctx, physics_spec, settings_values))
    issues.extend(response_issues(vctx, physics_spec, ('plate_probe', 'energy_monitor')))
    issues.extend(coupled_drive_issues(
        vctx, physics_spec, 'switch the coupling off: the plate has no setting for it, as a constant transverse force '
                            'does not change its small vibrations (type shell has constant_coupled_loads)'))
    return issues


# ---- factory ----
def _create(ctx, physics_spec, values):
    stepping = solid_study(ctx.spec, physics_spec.name) == TIME_DEPENDENT_STUDY
    return MindlinPlatePhysics(ctx.domain, thickness=values['thickness'], shear_correction=values['shear_correction'],
                               target_frequency=values['target_frequency'], stepping=stepping,
                               prestress=tuple(values[name] for name in _PRESTRESS),
                               constant_prestress=tuple(values[name] for name in _CONSTANT_PRESTRESS),
                               **stack_kwargs(values), **dynamics_kwargs(values))


# ---- estimates ----
def _unknowns(mesh) -> int:
    return 3 * int(mesh.n_nodes)


def _memory_estimate(settings_values, mesh, context):
    """Host: K, M (+ K_sigma, C and the effective matrix) CSR with the free-dof copies, and the SuperLU factor
    (counted, 3 dofs per node; the dynamics keep up to two)."""
    context = background_context(context, context.physics_spec)
    unknowns = _unknowns(mesh)
    entries = _ENTRIES_PER_NODE * int(mesh.n_nodes)
    stepping = context.spec.study.type == TIME_DEPENDENT_STUDY
    matrices = 7 if stepping else 5
    items = (('plate: K, M, K_sigma (C, effective) and their free-dof copies (host CSR)',
              matrices * FLOAT64_CSR_ENTRY_BYTES * entries),
             ('plate: SuperLU factors (host, counted fill)',
              (2 if stepping else 1) * mesh_superlu_bytes(mesh, 1, unknowns, entries, components=3)),
             *constant_memory_items('plate', context, settings_values, entries, _CONSTANT_PRESTRESS),
             *film_memory_items(context.physics_spec, mesh), *layer_memory_items('plate', context.physics_spec, mesh),
             *response_memory_items('plate', context, settings_values, mesh, unknowns, entries, 3))
    return MemoryEstimate.from_items(host_items=items)


def _time_estimate(settings_values, mesh, context):
    """One host LU and solve (stationary) or the factor of the eigen / buckling solve, plus the assembly; per time
    step one solve on the kept factor."""
    context = background_context(context, context.physics_spec)
    unknowns = _unknowns(mesh)
    stepping = context.spec.study.type == TIME_DEPENDENT_STUDY
    items = (te.TimeItem('plate: assembly', 'setup', 1.0, 'guess',
                         (te.HostStream(40 * FLOAT64_CSR_ENTRY_BYTES * _ENTRIES_PER_NODE * int(mesh.n_nodes)),
                          te.PythonCalls(_PYTHON_CALLS))),
             *film_time_items(context.physics_spec, mesh, stepping),
             *layer_time_items('plate', context.physics_spec, mesh))
    if stepping:
        step_items, dt_limit = time_step_items('plate', unknowns, 3.0, settings_values, True)
        return te.TimeEstimate(items + step_items, dt_limit=dt_limit)
    response = response_time_items('plate', context, settings_values, unknowns, _ENTRIES_PER_NODE * int(mesh.n_nodes),
                                   3.0)
    if response:
        return te.TimeEstimate(items + response)
    items += (te.TimeItem('plate: sparse LU and solve', 'solve', 1.0, 'guess',
                          (te.HostLU(unknowns, dimensions=2, scale=3.0), te.HostSolve(unknowns, dimensions=2,
                                                                                      scale=3.0))),)
    return te.TimeEstimate(items)


PLATE = PhysicsType(
    name=PLATE_TYPE_NAME,
    label='Plate (Reissner-Mindlin, 2D)',
    default_instance_name='plate',
    group='structural',
    summary='Bending of a flat plate of any thickness drawn in the x, y plane: deflection, moments, shear forces, '
            'natural frequencies, buckling under in-plane forces, vibrations in time and at given frequencies.',
    description='Reissner-Mindlin plate on a triangle mesh: deflection w along z and the normal rotations beta_x, '
                'beta_y per node, MITC3 elements (transverse shear interpolated by its edge tangential values: no '
                'shear locking for thin plates), the thickness and shear correction as settings, E, nu, rho per '
                'element. Supports clamped, simply supported (hard on outer faces), symmetry; pressure and point '
                'forces (time-dependent), a uniform in-plane prestress N_xx, N_yy, N_xy (settings; its geometric '
                'stiffness enters every study), with a part constant_n_* that the load factor of linear_buckling '
                'leaves alone. Studies: stationary, eigenfrequency (consistent mass with rotary '
                'inertia), linear_buckling (the prestress times the load factor) and time_dependent (quasi_static, '
                'Newmark average acceleration, generalized-alpha, Rayleigh damping; initial values, energy '
                'monitors) and frequency_response (loads, base acceleration and layer voltages as amplitudes; loss '
                'factors and Rayleigh damping; film stress, temperature and bias voltages do not drive). Outputs per '
                'element: w, rotations, dw/dt, moments M_xx, M_yy, M_xy (N m / m) and shear '
                'forces Q_x, Q_y (N / m); scalars kinetic, strain and total energy. Layered '
                'sections (layer features: films, plies, piezoelectric sheets with film stress and thermal expansion) '
                'bend the plate as a stack whose edges move freely in the plane, with the stiffness D - B A^-1 B '
                '(exact for symmetric stacks and for layers of one Poisson ratio) and stresses per layer. A fluid_film '
                'between the plate and a fixed wall couples the plate to a flowing liquid (micropumps, valves, flow '
                'sensors). Not here: '
                'membrane (in-plane) '
                'action and curved shells (the shell type), a prestress solved from in-plane loads, elastic '
                'foundations, higher-order elements.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, _RHO_PARAM, LOSS_FACTOR_PARAM),
    unset_values=PLATE_UNSET_VALUES,
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0},
    optional_material_schema=LOSS_SCHEMA,
    # layer stresses, film fields: only with their features (renderer)
    output_fields=(*_ALL_FIELDS.values(), *RESPONSE_FIELD_INFOS.values()),
    source_slots=_SLOT_DOCS,
    supported_studies=(STATIONARY_STUDY, EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, TIME_DEPENDENT_STUDY,
                       FREQUENCY_RESPONSE_STUDY),
    frequency_sweep_methods=SWEEP_METHODS,
    default_study={'type': STATIONARY_STUDY},
    backends=('gpu', 'cpu'),   # host numpy / scipy on both
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=steps_in_time,
    scalar_outputs=energy_scalar_outputs,
    scalar_outputs_help=ENERGY_SCALARS_HELP,
    grids=(TRIANGLE_MESH,),
)


def _selftest_cases():
    from .selftests_plate import PLATE_CASES
    from .selftests_plate_film import PLATE_FILM_CASES
    from .selftests_plate_shell_response import PLATE_SHELL_RESPONSE_CASES
    return PLATE_CASES + PLATE_FILM_CASES + PLATE_SHELL_RESPONSE_CASES


def register(registry):
    """The plate type and its self-test loader."""
    registry.register_physics(PLATE)
    registry.register_selftests(_selftest_cases)
