"""The crack feature of solid_mechanics on triangle meshes: params, the mesh edges of the drawn lines (with_interface_
layers doubles them), apply, result and validation. Integrals, axes and signs: fracture.py."""
import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.definition_helpers import is_axisymmetric
from ...model.expressions import Expression, compile_expression
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import _solid_settings, background_context
from .definition_interface_layer import _common_issues, two_displacement_issues
from .structural_dynamics import DYNAMIC_SCHEMES

CRACK_FEATURE = 'crack'
# couplings that give one strain per element: they need no displacement of the crack line, the integrals know the strain
_STRAIN_COUPLINGS = ('heat_solid_thermal_strain', 'moisture_solid_swelling')
_K, _J, _SLIT = 'stress_intensity', 'energy_release_rate', 'none'   # = fracture.RESULTS
_TIP_VISIBLE = (('results', (_K, _J)),)

_PARAMS = (
    Param('results', 'choice', _K, label='Crack-tip results', choices=(_K, _J, _SLIT),
          choice_labels=((_K, 'Energy release rate and stress intensity factors'),
                         (_J, 'Energy release rate only'), (_SLIT, 'None (slit only)')),
          help='stress_intensity: J, K_I and K_II (planar, one isotropic material around the tip). '
               'energy_release_rate: J alone, also for anisotropic solids, axisymmetric ones and a crack along the '
               'boundary of two materials (its K is not defined: the near field oscillates). none: the slit and its '
               'opening, also without a tip.',
          tip='What to compute at the ends of the crack that lie inside the solid.\n\n'
              'Stress intensity factors need a single isotropic material around the tip. For crystals, axisymmetric '
              'models or a crack between two materials take the energy release rate.'),
    Param('pressure', 'float', 0.0, label='Pressure on the faces', unit='Pa', field_dependent=True,
          help='Pressure p on both crack faces, > 0 pushes them apart; an expression of x and y varies along the '
               'crack.',
          tip='Pressure inside the crack, for example of a gas or liquid. 0: free faces.'),
    Param('radius', 'float', None, label='Largest contour radius', unit='m', optional=True, min=0.0,
          min_exclusive=True, visible_if=_TIP_VISIBLE,
          help='Radius of the largest integration ring around each tip; the smallest has 0.4 of it. Empty: 0.9 of the '
               'distance to the nearest surface, bend, other tip, material boundary, support or line load, which no '
               'ring may reach.',
          tip='Size of the region around the tip that is evaluated. Leave empty for the largest one that fits.'),
    Param('rings', 'int', 4, label='Number of rings', min=2, max=50, visible_if=_TIP_VISIBLE,
          help='Integration rings per tip. The results are their mean, J_spread their largest difference in J over the '
               'mean: exact fields give 0.',
          tip='The results are computed on several rings. How well these agree shows whether the mesh is fine enough.'),
    Param('critical_energy', 'float', None, label='Critical energy release rate (G_c)', unit='J/m^2', optional=True,
          min=0.0, min_exclusive=True, visible_if=_TIP_VISIBLE,
          help='Fracture energy G_c of the material or interface; adds J_to_critical = J / G_c (>= 1: the crack would '
               "grow, by the criterion of Griffith). Needs a measured value: G_c = K_Ic^2 / E' for an isotropic "
               'solid.',
          tip='Energy per area the material needs to crack. With it the table shows how close the crack is to '
              'growing: at 1 it grows.'),
    Param('report', 'choice', 'summary', label='Result table', choices=('summary', 'rings'),
          choice_labels=(('summary', 'One row per tip'), ('rings', 'One row per tip and ring')),
          visible_if=_TIP_VISIBLE,
          help='summary: one row per tip; rings: J, K_I and K_II on every ring.', tip='What the result table lists.'),
)


# ---- build ----
def crack_facets(ctx, solver, feature_spec) -> np.ndarray:
    """Mesh edges of the selected lines between two solid elements; ValueError without any, or where a line runs along
    the surface of the solid."""
    from .interface_solids import stiff_elements
    label = f"crack '{feature_spec.name}'"
    edges = np.asarray(ctx.boundary_edges(ctx.selection(feature_spec.selection, 'line').objects), dtype=np.int64)
    pairs = ctx.domain.mesh.edge_elements[edges].astype(np.int64)
    solid = stiff_elements(ctx.domain, solver._stiffness_arrays)
    sides = ((pairs >= 0) & solid[np.maximum(pairs, 0)]).sum(axis=1)
    if (sides == 1).any():
        raise ValueError(f'{label}: a part of the line lies on the surface of the solid, where there is nothing to '
                         'separate. A crack on a symmetry plane needs the whole model: draw both halves, or cut the '
                         'model by another plane that crosses the crack')
    if not (sides == 2).any():
        raise ValueError(f'{label}: no mesh edge of the selected lines lies inside the solid')
    return edges[sides == 2]


def _pressure(ctx, value):
    """A number, or a callable of points (n, 2) for an expression of x, y."""
    if not isinstance(value, (Expression, str)):
        return float(value)
    expression = compile_expression(value)
    parameters = dict(ctx.parameters)

    def at_points(points):
        return expression.evaluate({**parameters, 'x': points[:, 0], 'y': points[:, 1]}, xp=np)
    return at_points


def _apply(ctx, solver, feature_spec, values, selection):
    from .fracture import Crack
    crack = Crack(feature_spec.name, crack_facets(ctx, solver, feature_spec), _pressure(ctx, values['pressure']),
                  results=values['results'], radius=values['radius'], rings=values['rings'],
                  critical=values['critical_energy'])
    return solver.add_crack(crack), values['report']


def _result(session, solver, runtime, feature_spec, options):
    crack, report = runtime
    return crack.result(solver, report)


# ---- validation ----
def _validate(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = _common_issues(vctx, physics_spec, feature_spec)
    issues += two_displacement_issues(vctx, physics_spec, feature_spec, 'along the crack', _STRAIN_COUPLINGS)
    if values['results'] == _SLIT:
        return issues
    settings = _solid_settings(vctx, physics_spec)
    study = background_context(vctx, physics_spec).study_type
    if values['results'] == _K and is_axisymmetric(settings):
        issues.append(Issue('error', path, 'stress intensity factors are planar only: use results '
                                           "'energy_release_rate' in an axisymmetric solid"))
    if study == TIME_DEPENDENT_STUDY and settings.get('time_integration') in DYNAMIC_SCHEMES:
        issues.append(Issue('error', path, 'crack-tip results have no inertia term: use time_integration quasi_static, '
                                           "or results 'none'"))
    elif study not in (STATIONARY_STUDY, TIME_DEPENDENT_STUDY):
        issues.append(Issue('info', path, f'crack-tip results need a static solution: this {study} study sees the slit '
                                          "only (results 'none')"))
    return issues


def crack_feature() -> FeatureType:
    """The crack FeatureType (triangle meshes, linear 2D solid)."""
    return FeatureType(
        CRACK_FEATURE, 'Crack', 'boundary_condition', 'line', object_kinds=('line',), params=_PARAMS,
        result_kind='table', grids=(TRIANGLE_MESH,),
        summary='Cuts the solid along drawn lines and computes how strongly the crack is driven to grow: energy '
                'release rate and stress intensity factors at its tips.',
        description='The displacement may jump across the selected lines (connected lines are one crack): the faces'
                    ' are free of traction or under the pressure. An end inside the solid is a tip, an end on a '
                    'surface is the mouth. Contact is not modelled: overlapping faces give a warning and wrong tip '
                    'values. The crack does not grow. Other physics on the mesh do not see it (heat flows across). '
                    'J [J/m^2] is the energy released per area of new crack straight ahead, by a domain integral '
                    'over rings around the tip; it includes thermal, swelling and initial strain or stress, body '
                    'and frame loads and the pressure. K_I > 0 opens the crack, K_II > 0 means shear stress '
                    'sigma_12 > 0 ahead of the tip (axis 1 along the crack out of its end, axis 2 turned from it by'
                    " +90 deg). Result 'table' summary, one row per tip: x, y, angle of axis 1 to x, J (mean of the"
                    " rings), J_spread, K_I, K_II, mode_angle = atan2(K_II, K_I), K_to_J = (K_I^2 + K_II^2) / (E' "
                    'J) (1 when both agree), J_to_critical; extras: these of the tip with the largest J, tips, '
                    'length, opening_min, opening_max, slip_max of the whole crack, warnings; results none: one row'
                    ' length and openings. No result while a mode is shown. Mesh: quadratic elements, refined at '
                    'the tip by a point object there with a mesh refinement (mode nonuniform) of about a twentieth '
                    'of the crack length or finer; the rings need several elements. A crack on a symmetry plane '
                    'needs the whole model; one crossing the plane does not. Axisymmetric: a ring-shaped crack, J '
                    'per area of its front.',
        apply=_apply, result=_result, validate=_validate)
