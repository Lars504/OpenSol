"""The physics type 'superfluid_film_axisymmetric': a superfluid film on the outline of solids of revolution drawn in the
(r, z) plane, at one azimuthal order (solver_outline)."""
from ...core.constants import TRIANGLE_MESH
from ...model.definition_helpers import (AXISYMMETRIC, AXISYMMETRIC_SPACE_SETTINGS, GEOMETRY_SETTING,
                                         axisymmetric_issues, enabled_feature_entities, on_triangles)
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, FeatureType, Issue, Param,
                             PhysicsType, feature_path)
from .definition_common import (AXISYMMETRIC_TYPE_NAME, AZIMUTHAL_ORDER, COMMON_SETTINGS, FILM_FEATURE, FILM_SEARCHES,
                                LOAD_FEATURES, MATERIAL_PROPERTIES, PROFILE_FEATURE, RESULT_FEATURES, SOLVER_ROLES,
                                UNCOATED_FEATURE, contact_issues, film_feature, film_validation, held_edge_feature,
                                scalar_names, scalars_help, solver_settings, substrate_masks, typed_alpha)
from .definition_estimates import memory_estimate, time_estimate
from .definition_topics import (AUTOMATIC_RESULTS, set_up_topics, topic_features, topic_issues, topic_scalars,
                                topic_settings, topic_slots, topic_studies)
from .renderer import STATE_FIELD_NAMES, film_field_infos
from .solver import ALPHA_ARRAY

_GEOMETRY = Param(
    GEOMETRY_SETTING, 'choice', AXISYMMETRIC, label='Geometry', choices=(AXISYMMETRIC,),
    choice_labels=((AXISYMMETRIC, 'Axisymmetric (r, z)'),),
    help='Always axisymmetric: (r, z) half plane about the x_lo edge (x = r >= 0, y = z). Exists so that coupled physics '
         'and views see an axisymmetric partner.',
    tip='The drawing is half of a cut through a round object, rotated about the left edge of the domain.')
_COATED_FACES = ('coat_top', 'coat_side', 'coat_underside')
_FACE_TEXTS = {'coat_top': ('Top faces', 'facing up (within 45 degrees of +z)'),
               'coat_side': ('Side walls', 'facing outwards or inwards (steeper than 45 degrees)'),
               'coat_underside': ('Undersides', 'facing down (within 45 degrees of -z)')}
_FACE_PARAMS = tuple(
    Param(name, 'bool', True, label=label,
          help=f'Coats the free faces of the selected objects {text}. Faces that touch share their film at the edge '
               'between them.', tip=f'Whether the faces {text} carry the film.')
    for name, (label, text) in _FACE_TEXTS.items())


def _apply_film(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_region(feature_spec.name, mask, typed_alpha(ctx, values['alpha_vdw'], mask),
                      faces=tuple(values[name] for name in _COATED_FACES))
    return None


def _apply_uncoated(ctx, solver, feature_spec, values, selection):
    solver.add_uncoated(ctx.domain_mask(selection.entities))
    return None


def _validate_uncoated(vctx, physics_spec, feature_spec, values):
    """An object cannot be coated and uncoated."""
    bare = next((set(entities) for feature, entities in enabled_feature_entities(vctx, physics_spec, (UNCOATED_FEATURE,))
                 if feature.name == feature_spec.name), set())
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"{', '.join(sorted(both))} is also selected by the film feature '{feature.name}': choose one")
            for feature, entities in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,))
            if (both := bare & set(entities))]


UNCOATED_SOLID = FeatureType(
    UNCOATED_FEATURE, 'Uncoated solid', 'domain_condition', 'domain',
    summary='Marks objects as solids without a film, so that no film is placed where a coated object touches them. Needed '
            'only for materials the model cannot recognise as solids.',
    description='Faces between a film object and these objects are covered. Objects with elastic data or a van der Waals '
                'coefficient in their material are found without it.',
    apply=_apply_uncoated, validate=_validate_uncoated, grids=(TRIANGLE_MESH,))
FEATURES = (
    film_feature(
        _FACE_PARAMS, _apply_film,
        summary='Coats the selected solid objects with a helium film on the faces you choose.',
        description='The film lies on the outline of the selected objects where the other side is empty: not against '
                    'another selected object, an object whose material is a solid (it has elastic data or a van der Waals '
                    'coefficient) or one named by an uncoated_solid feature, and not on the sides of the drawing. '
                    'Where an object with the material vacuum, air or helium_4 cuts into a selected object (a hole), '
                    'the wall of the hole is coated too. Objects of one feature or of several join into one film where '
                    'they touch.'),
    UNCOATED_SOLID, held_edge_feature(allow_interior=False), *LOAD_FEATURES, *RESULT_FEATURES, PROFILE_FEATURE,
    *topic_features(AXISYMMETRIC_TYPE_NAME))


def _create(ctx, physics_spec, values):
    from .solver_outline import AxisymmetricFilmPhysics
    if ctx.domain.grid_kind != TRIANGLE_MESH:
        raise ValueError(f"{AXISYMMETRIC_TYPE_NAME} '{physics_spec.name}' needs a triangles mesh")
    solids, empty, others = substrate_masks(ctx, physics_spec)
    solver = AxisymmetricFilmPhysics(ctx.domain, azimuthal_order=values['azimuthal_order'], solids=solids,
                                     empty=empty, others=others, **solver_settings(ctx, physics_spec, values))
    return set_up_topics(ctx, solver, physics_spec, values)


def _validate(vctx, physics_spec, values):
    path = ('physics', physics_spec.name)
    if not on_triangles(vctx, physics_spec):
        return [Issue('error', path, 'an axisymmetric film runs on a triangle mesh (MeshSpec kind triangles) of the '
                                     '(r, z) plane')]
    issues = film_validation(vctx, physics_spec, values, int(values['azimuthal_order']))
    for feature, entities in enabled_feature_entities(vctx, physics_spec, (FILM_FEATURE,)):
        if not any(feature.params.get(name, True) for name in _COATED_FACES):
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                'coats no face: switch on the top, the side walls or the underside'))
        if 'all' in entities:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                "selects 'all', which leaves no free face: select the coated objects"))
    issues += contact_issues(vctx, physics_spec)
    return issues + topic_issues(vctx, physics_spec, values) + axisymmetric_issues(
        vctx, physics_spec, path, 'superfluid film', axis_severity='error',
        axis_consequence='waves of order m >= 1 already vanish there and an m = 0 wave needs no condition')


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    if mesh_kind == TRIANGLE_MESH:
        return ('Finite elements on the mesh edges along the coated outline: only the element size on that outline '
                'counts, the triangles behind it just carry the picture. Refine the mesh on the coated objects until a '
                'wavelength holds at least 4 quadratic elements.', [])
    return ('Rectangular cells are not supported.', ['An axisymmetric film needs a triangle mesh.'])


_FIELDS = film_field_infos(('s', 'phi'))
AXISYMMETRIC_FILM = PhysicsType(
    name=AXISYMMETRIC_TYPE_NAME,
    label='Superfluid film (axisymmetric)',
    default_instance_name='film',
    description='A film of superfluid helium-4 on the outline of solids of revolution (disks, toroids, spheres, posts), '
                'x = r and y = z of the drawing. Unknowns on the outline: thickness h(s) at rest from -alpha / h^3 + g z + '
                'V - (sigma / rho) lap h = mu_0, and waves eta, phi ~ exp(j omega t - j m phi) with rho eta_t = -div(rho_s '
                'h grad phi), phi_t = -(3 alpha / h^4) eta + (sigma / rho) lap eta; all integrals 2 pi r ds. Edges '
                'where the film ends let no helium through. The normal fluid stands still. The waves keep their temperature '
                'unless a film_temperature feature is added (evaporation, heat into the solid). Fields are shown on the '
                'elements beside the outline (velocity along the outline s and around the axis phi); the film_profile '
                'feature gives them against the distance along the film. With em_fdfd_bor light: vacuum coupling of the '
                'waves, deformation by light (optomechanics, quantum_noise). Vortices act on the waves by their mean flow around '
                'the axis (vortex, spread_vortices, persistent_current); single ones move over the whole body and are held by its '
                'rims (vortex_motion, trap_table, vortex_energy_curve). '
                'A time_dependent study solves the full film with waves of any height, symmetric about the axis; '
                'mode_nonlinearity gives the frequency shift with the height. Ring slots and holes full of helium are '
                "drawn and selected in a filled_volume feature, or found by the run (hole_filling 'automatic': they fill and "
                'empty with the amount of helium); otherwise one that closes by itself is refused with that hint. The '
                'curvature energy of the liquid on bent walls is included (wall_curvature). Helium that gathers in '
                'inner corners: corner_helium, also with such flows. Not modelled: large waves of azimuthal order '
                '>= 1 in time.',
    summary='A superfluid helium film on a round object such as a disk, toroid or sphere: its thickness, and the '
            'third-sound waves on it by their number of crests around the axis, with frequency and effective mass. Draw the '
            'cross-section on a triangle mesh.',
    group='fluid',
    settings=(_GEOMETRY, AZIMUTHAL_ORDER, *COMMON_SETTINGS, *topic_settings(AXISYMMETRIC_TYPE_NAME)),
    features=FEATURES,
    automatic_results=AUTOMATIC_RESULTS,
    material_properties=MATERIAL_PROPERTIES,
    material_schema={ALPHA_ARRAY: 0.0},
    state_fields=tuple(_FIELDS[name] for name in STATE_FIELD_NAMES),
    output_fields=tuple(_FIELDS.values()),
    source_slots=topic_slots(),
    eigen_searches=FILM_SEARCHES,
    supported_studies=(EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY,
                       *topic_studies(AXISYMMETRIC_TYPE_NAME)),
    default_study={'type': EIGENFREQUENCY_STUDY},
    create=_create,
    validate=_validate,
    steps_in_time=lambda settings_values: True,
    fixed_time_step='its step follows the fastest waves of the film',
    memory_estimate=memory_estimate,
    time_estimate=time_estimate,
    dimensions=(2,),
    spaces_2d=(AXISYMMETRIC,),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    scalar_outputs=lambda settings_values, physics_spec: scalar_names(topic_scalars(AXISYMMETRIC_TYPE_NAME),
                                                                       settings_values),
    scalar_outputs_help=scalars_help(topic_scalars(AXISYMMETRIC_TYPE_NAME)),
    solver_roles=SOLVER_ROLES,
    backends=('gpu', 'cpu'),
    grids=(TRIANGLE_MESH,),
    resonance_window_grids=(TRIANGLE_MESH,),
    mesh_method=_mesh_method,
)
