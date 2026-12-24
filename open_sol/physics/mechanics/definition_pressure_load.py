"""pressure_load, the feature of the nonlinear solids (nonlinear_solid, nonlinear_solid_3d) that pushes along the
surface normal, on the deformed or the undeformed surface (pressure_load.PressureLoad): params, apply, result and
validation."""
from ...core.constants import TETRAHEDRON_MESH
from ...fem.object_surfaces import selected_facets
from ...model.schema import FeatureType, Param, feature_path, refusal_issue
from .constitutive import HYPERELASTIC
from .definition_common import _solid_settings
from .definition_material_laws import used_laws
from .definition_object_surfaces import CUT_TEXT
from .pressure_load import SMALL_STRAIN_CONSEQUENCE

PRESSURE_FEATURE = 'pressure_load'
_DEFORMED, _UNDEFORMED = 'deformed', 'undeformed'

_PARAMS = (
    Param('pressure', 'float', 1e5, label='Pressure', unit='Pa', time_dependent=True,
          help='Pressure p on the surface: > 0 pushes on the solid along the inward normal, < 0 pulls (may use t; '
               'evaluated at the end of each step, stationary: ramped over load_steps). The default is a placeholder.',
          tip='Pressure of the gas or liquid on the surface. Positive pushes on the solid, negative pulls on it.'),
    Param('surface', 'choice', _DEFORMED, label='Acts on', choices=(_DEFORMED, _UNDEFORMED),
          choice_labels=((_DEFORMED, 'Deformed surface (turns with it)'), (_UNDEFORMED, 'Undeformed surface')),
          help='deformed: along the normal and on the area of the deformed surface (a follower load, the true pressure '
               'of a fluid at large displacements); needs a hyperelastic law (neo_hookean, mooney_rivlin) beside the '
               'surface. undeformed: along the normal and on the area of the drawn surface, constant while the body '
               'moves (a dead load): the form that fits the small-strain laws (linear_elastic, plasticity, creep, '
               'viscoelastic).',
          tip='Whether the pressure turns and grows with the moving surface. Use the undeformed surface for materials '
              'with a small-strain law, such as linear elastic, plasticity or creep.'),
)


def _apply(ctx, solver, feature_spec, values, selection):
    from .definition_nonlinear_solid import _time_function   # definition_nonlinear_solid imports this module
    return solver.add_pressure_load(feature_spec.name, selected_facets(ctx, solver, selection),
                                    _time_function(ctx, values['pressure']), follows=values['surface'] == _DEFORMED)


def _result(session, solver, load, feature_spec, options):
    return solver.pressure_table(load)


def _validate(vctx, physics_spec, feature_spec, values):
    """A follower load in a solid of small-strain laws alone (several laws: the build checks the loaded elements)."""
    settings = _solid_settings(vctx, physics_spec)
    if values['surface'] != _DEFORMED or not settings:
        return []
    models = sorted({model for model, _, _ in used_laws(physics_spec, settings)})
    if any(model in HYPERELASTIC for model in models):
        return []
    return [refusal_issue(vctx.spec, feature_path(physics_spec, feature_spec),
                          f"surface 'deformed' needs a hyperelastic law ({', '.join(HYPERELASTIC)}), but the solid has "
                          f"{', '.join(models)} (small strain): set surface to 'undeformed'", SMALL_STRAIN_CONSEQUENCE)]


def pressure_load_feature(grid) -> FeatureType:
    """The pressure_load FeatureType on mesh kind `grid`."""
    volumetric = grid == TETRAHEDRON_MESH
    forces = 'F_x, F_y, F_z' if volumetric else 'F_x, F_y'
    units = ('N, m^2, m^3' if volumetric else 'N/m, m and m^2 per m of depth; axisymmetric N, m^2 and m^3 of the whole '
                                              'ring, F_x the sum of the radial forces')
    return FeatureType(
        PRESSURE_FEATURE, 'Pressure (follows the surface)', 'boundary_condition', 'boundary', params=_PARAMS,
        result_kind='table', grids=(grid,),
        summary='Applies a pressure that keeps pushing at right angles to the surface as it bends, turns and '
                'stretches, such as gas in an inflating part.',
        description='Traction -p n on the surface facets of the selection: outer faces beside the solid, object '
                    'outlines (an object with youngs_modulus 0 that stands for a cavity works too); facets between two '
                    'solid elements are skipped with a warning. '
                    f'{CUT_TEXT} On the deformed surface the load stiffness enters '
                    'Newton; its unsymmetric part, which vanishes unless the rim of the loaded surface is free to '
                    'move, costs a few extra back substitutions per iteration. The load is applied by its value: a '
                    'solve at a pressure beyond the buckling or ballooning point of the body fails or jumps to '
                    'another equilibrium. An oscillating instability of a body with a free rim (flutter) shows only '
                    'with inertia. Several add. '
                    f"Result 'table' [feature, applied_pressure, {forces}, area, volume_change] of the last solve: "
                    'the resultant force on the solid, the loaded area and the volume the surface swept in the '
                    'direction of the push (the growth of a cavity whose whole wall is loaded, symmetry planes '
                    f'aside); units {units}.',
        apply=_apply, result=_result, validate=_validate)
