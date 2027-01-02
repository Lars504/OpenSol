"""Feature rigid_connector of the linear FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra):
the selected surfaces or bodies move as one rigid body about a reference point: params, apply, result, validation,
memory estimate (runtime: rigid_connector.py)."""
import numpy as np

from ...core.backend import to_host
from ...core.memory_estimate import FLOAT64_BYTES, INT32_BYTES, MemoryEstimate
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY,
                             FeatureType, Issue, Param, feature_path)
from ...model.varied_values import stays_idle
from .definition_common import RIGID_CONNECTOR_FEATURE, SUPPORT_FEATURES
from .definition_fracture import CRACK_FEATURE
from .definition_interface_layer import LAYER_FEATURE
from .definition_process_steps import _ENTRIES_PER_UNKNOWN, _enabled, _names, _refers_to, _refused_settings
from .definition_rotating_frame import displacement_dofs

_AXES = 'xyz'
_SURFACE, _BODY = 'surface', 'body'
_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)
_COUPLINGS = ('heat_solid_thermal_strain', 'moisture_solid_swelling')
# what works on (or beside) nodes that are eliminated from the unknowns; every other feature refuses the connector
_COMPATIBLE = SUPPORT_FEATURES | {
    RIGID_CONNECTOR_FEATURE, 'boundary_load', 'segment_load', 'body_force', 'temperature_change', 'acceleration_load',
    'centrifugal_load', 'solid_probe', 'frequency_probe', 'resonance_table', 'mode_shapes', 'safety_factor',
    LAYER_FEATURE, CRACK_FEATURE}
_SMALL_ROTATION = 0.05   # [rad] above: a warning (cos 0.05 = 1 - 1.2e-3)


def _turns(dimensions) -> str:
    return _AXES if dimensions == 3 else 'z'


def _params(dimensions) -> tuple:
    axes, turns = _AXES[:dimensions], _turns(dimensions)
    force, moment, mass, inertia = (('N', 'N m', 'kg', 'kg m^2') if dimensions == 3 else
                                    ('N/m', 'N', 'kg/m', 'kg m'))
    depth = '' if dimensions == 3 else (' Per metre of depth; with the setting thickness the value of the whole body '
                                        '(N, N m, kg, kg m^2).')
    default = 'empty = the centre of the box around the connected nodes'
    return (
        Param('part', 'choice', _SURFACE, label='What is rigid', choices=(_SURFACE, _BODY),
              choice_labels=((_SURFACE, 'Selected surfaces'), (_BODY, 'Whole selected bodies')),
              help='surface: the nodes of the selected faces and outlines. body: every node of the selected domains '
                   '(no outer faces): nothing in them strains.',
              tip='Whether only the surfaces are rigid or the whole bodies. A body much stiffer than the rest is well '
                  'replaced by a rigid one.'),
        *(Param(f'reference_{axis}', 'float', None, label=f'Reference point {axis}', unit='m', optional=True,
                help=f'Point the displacement, rotation, force and moment refer to; {default}.',
                tip='Where the motion is measured and the force acts. Empty: the middle of the selection.')
          for axis in axes),
        *(Param(f'u_{axis}', 'float', None, label=f'Displacement {axis}', unit='m', optional=True,
                help='Prescribed displacement of the reference point (frequency_response: amplitude at phase 0; '
                     'eigenfrequency: held at 0); empty = free.',
                tip=f'Moves the reference point along {axis}. Empty: it moves as the forces make it.')
          for axis in axes),
        *(Param(f'rotation_{axis}', 'float', None, label=f'Rotation about {axis}', unit='rad', optional=True,
                help='Prescribed small rotation about the reference point, u = rotation x (r - r_ref) (as u_*); '
                     'empty = free.',
                tip=f'Turns the connected part about {axis}. Only small angles; 0 keeps it from turning.')
          for axis in turns),
        *(Param(f'force_{axis}', 'float', 0.0, label=f'Force {axis}', unit=force,
                help=f'Force on the reference point (frequency_response: amplitude at phase 0).{depth} Not with a '
                     f'prescribed u_{axis}.',
                tip=f'Total force along {axis}, acting at the reference point.') for axis in axes),
        *(Param(f'moment_{axis}', 'float', 0.0, label=f'Moment about {axis}', unit=moment,
                help=f'Moment about the reference point.{depth} Not with a prescribed rotation_{axis}.',
                tip=f'Twisting moment about {axis}.') for axis in turns),
        Param('mass', 'float', 0.0, label='Added mass', unit=mass, min=0.0,
              help='Mass of a rigid body fixed to the connector, on top of the mass of the drawn elements; in modes, '
                   f'the frequency response and acceleration_load.{depth}',
              tip='Mass of a part that is not drawn, such as a component on a spring.'),
        *(Param(f'mass_centre_{axis}', 'float', None, label=f'Centre of mass {axis}', unit='m', optional=True,
                help='Centre of mass of that body; empty = the reference point.',
                tip='Where the added mass sits. Empty: at the reference point.') for axis in axes),
        *(Param(f'inertia_{axis}', 'float', 0.0, label=f'Moment of inertia {axis}', unit=inertia, min=0.0,
                help=f'Moment of inertia of that body about the axis along {axis} through its centre of mass (its '
                     f'principal axes along the model axes).{depth}',
                tip=f'How hard the added body is to spin about {axis}.') for axis in turns),
    )


# ---- apply and result ----
def _apply(dimensions):
    def apply(ctx, solver, feature_spec, values, selection):
        from .rigid_connector import RigidConnector, load_names, motion_names
        from .solver_fem import SolidMechanicsFEMPhysics
        from .solver_fem3d import SolidMechanicsFEMPhysics3D
        label = f"rigid_connector '{feature_spec.name}'"
        if not isinstance(solver, (SolidMechanicsFEMPhysics, SolidMechanicsFEMPhysics3D)):
            raise ValueError(f'{label} needs a linear solid on a triangle or tetrahedron mesh')
        system, three_d = solver.system, dimensions == 3
        if values['part'] == _BODY:
            if selection.outer_faces or not selection.objects:
                raise ValueError(f'{label}: part body takes domains only, no outer faces')
            elements = np.asarray(to_host(ctx.domain_mask(selection.objects)), dtype=bool).reshape(-1)
            nodes = (np.unique(system.full.element_dofs[elements]) if three_d
                     else system.global_ids_of_elements(elements))
        else:
            window = system.face_faces if three_d else system.face_edges
            facets = [np.asarray(window(face), dtype=np.int64) for face in selection.outer_faces]
            if selection.objects:
                facets.append(np.asarray((ctx.boundary_faces if three_d else ctx.boundary_edges)(selection.objects),
                                         dtype=np.int64))
            facets = np.unique(np.concatenate(facets))
            nodes = system.dofs_of_faces(facets) if three_d else system.global_ids_of_edges(facets)
        axes = _AXES[:dimensions]
        thickness = getattr(solver, 'thickness', None)
        return solver.add_rigid_connector(RigidConnector(
            feature_spec.name, nodes, dimensions, reference=[values[f'reference_{axis}'] for axis in axes],
            prescribed={name: values[name] for name in motion_names(dimensions)},
            load={name: values[name] for name in load_names(dimensions)}, mass=values['mass'],
            centre_of_mass=[values[f'mass_centre_{axis}'] for axis in axes],
            inertia=[values[f'inertia_{axis}'] for axis in _turns(dimensions)],
            depth=1.0 if thickness is None else thickness))
    return apply


def _result(session, solver, connector, feature_spec, options):
    if connector.dimensions == 3 or solver.thickness is not None:
        return connector.result(solver, ('N', 'N m'))
    return connector.result(solver, ('N/m', 'N'))


# ---- validation ----
def connector_held(vctx, physics_type, feature, axes) -> list:
    """[('domain', axis)] whose displacement the connector prescribes (support_holders' keys; the build counts the
    rotations left free)."""
    values = vctx.values(physics_type.feature_type(RIGID_CONNECTOR_FEATURE).params, feature.params)
    return [] if values is None else [('domain', axis) for axis in axes if values[f'u_{axis}'] is not None]


def _validate(dimensions):
    def validate(vctx, physics_spec, feature_spec, values):
        path, issues = feature_path(physics_spec, feature_spec), []
        pairs = [(f'u_{axis}', f'force_{axis}') for axis in _AXES[:dimensions]]
        pairs += [(f'rotation_{axis}', f'moment_{axis}') for axis in _turns(dimensions)]
        for motion, load in pairs:
            if values[motion] is not None and values[load]:
                issues.append(Issue('error', path, f'rigid_connector: {load} acts on the prescribed {motion}: it would '
                                                   'go straight into the reaction; empty one of them'))
        for axis in _turns(dimensions):
            turn = values[f'rotation_{axis}']
            if turn is not None and abs(turn) > _SMALL_ROTATION:
                issues.append(Issue('warning', path, f'rotation_{axis} = {turn:g} rad: only small rotations are '
                                                     'modelled (the part grows by about the square of the angle / 2)'))
        inertia = [values[f'inertia_{axis}'] for axis in _turns(dimensions)]
        if dimensions == 3 and 2.0 * max(inertia) > sum(inertia) * (1.0 + 1e-9):
            issues.append(Issue('error', path, 'rigid_connector: no body has one moment of inertia larger than the '
                                               'other two together'))
        if (any(values[f'mass_centre_{axis}'] is not None for axis in _AXES[:dimensions]) and not values['mass']
                and stays_idle(vctx, feature_spec.params, ('mass',))):
            issues.append(Issue('warning', path, 'mass_centre_* is set but mass is 0'))
        return issues
    return validate


def _overlap_issues(vctx, physics_spec, connectors) -> list:
    """The same face or object in a connector and in a support or another connector (parts that only touch: the
    build)."""
    issues, users = [], {}
    for feature in physics_spec.features:
        if feature.enabled and (feature in connectors or feature.type in SUPPORT_FEATURES - {'spring_support'}):
            for name in _names(vctx, feature):
                users.setdefault(name, []).append(feature)
    for name, features in users.items():
        others = [feature.name for feature in features]
        for feature in features:
            if feature in connectors and len(features) > 1:
                rest = ', '.join(other for other in others if other != feature.name)
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    f"rigid_connector on '{name}', which {rest}"
                                    ' holds or moves too: a node can follow one of them only (prescribe the motion of '
                                    'the connector instead)'))
    return issues


def connector_issues(vctx, physics_spec, settings_values, path, fem) -> list:
    """Physics-level rules of a solid with rigid connectors (fem: it runs on its triangle / tetrahedron mesh)."""
    connectors = _enabled(physics_spec, RIGID_CONNECTOR_FEATURE)
    if not (connectors and fem):
        return []   # another mesh: refused by the grids of the feature
    issues = _overlap_issues(vctx, physics_spec, connectors)
    if vctx.study_type not in _STUDIES:
        issues.append(Issue('error', path, f"rigid connectors are solved in {', '.join(_STUDIES)} studies, not in "
                                           f'{vctx.study_type}'))
    refused = _refused_settings(settings_values)
    if settings_values.get('geometry') == 'axisymmetric':
        refused.append('an axisymmetric geometry')
    if settings_values.get('stress_stiffening'):   # a rotating body turns its forces: a term K_sigma does not hold
        refused.append('stress_stiffening')
    if (vctx.study_type == TIME_DEPENDENT_STUDY
            and settings_values.get('time_integration', 'quasi_static') != 'quasi_static'):
        refused.append('time_integration newmark / generalized_alpha')
    masses = any((feature.params or {}).get('mass') for feature in connectors)
    refused += sorted({feature.type for feature in physics_spec.features if feature.enabled
                       and (feature.type not in _COMPATIBLE or (masses and feature.type == 'centrifugal_load'))})
    refused += [f"the coupling '{coupling.name}'" for coupling in vctx.spec.couplings
                if coupling.enabled and physics_spec.name in (coupling.source, coupling.target)
                and coupling.type not in _COUPLINGS]
    refused += [f'the feature {name}' for name in _refers_to(vctx, physics_spec)]
    study = vctx.spec.study
    if study.adaptation is not None:
        refused.append('mesh adaptation')
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY and (study.settings or {}).get('sweep_method') == 'modal':
        refused.append("sweep_method 'modal' (use 'adaptive' or 'direct')")
    if refused:
        issues.append(Issue('error', path, f"rigid connectors are not available with {', '.join(refused)}"))
    return issues


# ---- estimate and feature ----
def _memory(dimensions):
    def memory_estimate(values, n_selected_cells, mesh, context):
        nodes, order = displacement_dofs(mesh, context)
        entries = _ENTRIES_PER_UNKNOWN[dimensions, order] * dimensions * nodes
        return MemoryEstimate.from_items(host_items=(
            ('rigid connector: reduced stiffness and its product (guess)',
             int(2 * (FLOAT64_BYTES + INT32_BYTES) * entries)),))
    return memory_estimate


def rigid_connector_feature(grid, dimensions) -> FeatureType:
    """The rigid_connector FeatureType of a 2D / 3D solid on its mesh kind `grid`."""
    turns = 'three rotations' if dimensions == 3 else 'the rotation about z'
    return FeatureType(
        RIGID_CONNECTOR_FEATURE, 'Rigid connector', 'boundary_condition', 'boundary', params=_params(dimensions),
        result_kind='table', grids=(grid,),
        summary='Makes the selected surfaces or bodies move as one rigid part, to hold, push, twist or weigh down a '
                'structure at a point.',
        description=('The connected nodes follow u = t + rotation x (r - r_ref) exactly (they leave the unknowns, no '
                     f'penalty); the displacement t of the reference point and {turns} are solved, or prescribed per '
                     'component. Force and moment act on the reference point. Several faces or bodies in one connector '
                     'are joined to each other, across a gap too; a void body grips the solid around it. A connected '
                     'surface cannot strain: right beside something much stiffer, too stiff elsewhere (stress peaks at '
                     'its rim). Small rotations. It may not touch a held face, a symmetry plane or another '
                     'connector, not even along an edge. Prescribed '
                     'components count as supports. stationary, quasi-static time_dependent, eigenfrequency and '
                     "frequency_response (sweep_method direct or adaptive). Result 'table' per component: motion, "
                     'applied load, reaction (what holds the prescribed components, on the solid, about the reference '
                     'point; round-off for free ones); a shown mode: its motion only; after a frequency response: '
                     'complex motion and reactions of the prescribed components per frequency. Extras connector_u_x '
                     '.., reaction_force_x .., reference_point. No averaging variant (a load spread over a face that '
                     'stays soft: use boundary_load). Not with an axisymmetric geometry, geometric_nonlinearity, '
                     'stress_stiffening, piezoelectric, periodic axes, a PML, time integration with inertia, buckling '
                     'or an iterative linear solver. An interface layer or crack that ends on the connected surface '
                     'cannot open there.'),
        apply=_apply(dimensions), result=_result, validate=_validate(dimensions), memory_estimate=_memory(dimensions),
        memory_estimate_context=True)
