"""Model definition of the FDFD 'adjoint_objective' feature (em_fdfd_ez / em_fdfd_hz): one weighted flux or mode-power
term of the objective J whose gradient the output field eps_sensitivity shows (adjoint.py)."""
from dataclasses import replace

from ...core.design_density import DESIGN_FEATURE_TYPES, OBJECTIVE_FEATURE_TYPES, POLING_FEATURE
from ...model.schema import OPTIMIZATION_STUDY, FeatureType, Issue, Param, feature_path
from .adjoint import OBJECTIVE_QUANTITIES, objective_result
from .definition_common import MODE_NUMBER_TIP_START, SPAN_CELLS, mode_line, mode_number_param, object_result
from .definition_feature_validation import mode_line_issues, monitor_line_interface_issues, validate_line_feature
from .memory_estimates import adjoint_objective_memory_estimate

_MODE_QUANTITIES = tuple(quantity for quantity in OBJECTIVE_QUANTITIES if quantity != 'flux')
_PARAMS = (
    Param('quantity', 'choice', 'flux', label='Quantity', choices=OBJECTIVE_QUANTITIES,
          help='W/m: flux = time-averaged Poynting power through the line (as flux_monitor, > 0 toward +x / +y); '
               'mode_power_positive / _negative = |a|^2 of mode mode_number toward +normal / -normal (as mode_monitor '
               'power_positive / _negative).',
          tip='What this objective measures on its line.\n\n'
              '- Power through the line: all light crossing it, positive toward +x or +y.\n'
              '- Mode power forward or backward: the power of one guided mode travelling toward +x / +y or the other '
              'way.',
          choice_labels=(('flux', 'Power through the line'), ('mode_power_positive', 'Mode power, forward'),
                         ('mode_power_negative', 'Mode power, backward'))),
    replace(mode_number_param('Used by the mode_power quantities only; picked at the first solved wavelength and '
                              'followed by overlap, as mode_monitor.',
                              tip=MODE_NUMBER_TIP_START.format(verb='measure')),
            visible_if=(('quantity', _MODE_QUANTITIES),)),
    Param('weight', 'float', 1.0, label='Weight', unit='1',
          help='Factor in J = sum of weight * quantity over the enabled objectives of the physics: 1 maximises the '
               'quantity, -1 minimises it, 0 only records it.',
          tip='How much this measurement counts in the total objective: 1 to increase it, -1 to decrease it, 0 to only '
              'record it.'),
)
_DESCRIPTION = (
    'Objective term for the adjoint sensitivity: a flux_monitor or mode_monitor quantity on an axis-aligned line '
    'times weight. Output field eps_sensitivity = dJ/d eps_r per unit area [W/m^3] from one extra transposed solve on '
    'the forward factorisation, computed when read (snapshot, derived value): d eps over a region R changes J by the '
    'integral of eps_sensitivity d eps over R. em_fdfd_hz: the sum of the eps_xx and eps_yy terms (eps_xy fixed), plus '
    'eps_xy_sensitivity = dJ/d eps_xy per unit area (0 where the solve drops eps_xy: PEC cells, the outer two rows of '
    'a wall or mirror face). Line source calibrations and port / monitor modes are held fixed, so the gradient is '
    'exact only off every line source, port and mode monitor line and the cells past their hi faces. sigma_e counts '
    'in a design_region with sigma_e_min / sigma_e_max, sigma_e and poles in one between two named materials '
    '(void_material / solid_material); mu_r is not differentiated. An '
    'optimization study maximises J, summed over every physics, over the '
    "design_region densities and shape_region parameters. Result 'xy' versus vacuum wavelength: series value (the "
    'quantity, W/m) and weighted (weight * value); extras frequency, wavelength, quantity, weight. Keep the line off '
    f'a TFSF outline and a mode_source interface face. The line covers {SPAN_CELLS}.')
_INTENSITY_PARAMS = (next(param for param in _PARAMS if param.name == 'weight'),)
_INTENSITY_DESCRIPTION = (
    'Objective term weight * integral of |E|^2 dA [V^2] over the selected domains (window cells, no PML; a selection '
    'touching a mirror plane counts twice, with its image): |E_z|^2 at the cell centres, or |E_x|^2 + |E_y|^2 as the '
    'mean of the two faces of each cell. For field enhancement, Purcell-type or sensing designs and the pump in a '
    'nonlinear film; for a point, select a small object of several cells. May overlap a design_region: the gradient is '
    'exact there too. Use one kind of objective in a model, or choose weights that bring W/m and V^2 to one scale '
    '(J then has no unit). em_fdfd_ez / _hz: '
    "eps_sensitivity is then in V^2 per m^2 and unit eps. Result as adjoint_objective: 'xy' versus vacuum wavelength, "
    'series value [V^2] and weighted, extras frequency, wavelength, quantity, weight.')
_INTENSITY_SUMMARY = ('Marks the strength of the electric field in an area (its square, added up over the area) as a '
                      'goal. Use it to concentrate light somewhere, for example in a gap or a nonlinear film.')
_SUMMARY = ('Marks a power measurement on a line as a goal, so the solver also maps where a small change of the '
            'material would raise or lower it (the objective sensitivity field). Use it to guide device design.')


def _undesigned_objective_issues(vctx, physics_spec, feature_spec):
    """Optimization study: warning when no enabled design region (density, shape, poling) of an em_fdfd type of this
    physics' polarisation exists, since no design then writes the permittivity it reads (ez eps_r, hz eps_xx / eps_yy):
    a constant J term."""
    if vctx.study_type != OPTIMIZATION_STUDY:
        return []
    if any(feature.enabled and feature.type in (*DESIGN_FEATURE_TYPES, POLING_FEATURE)
           for physics in vctx.spec.physics if physics.type == physics_spec.type for feature in physics.features):
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f'no enabled design_region or shape_region on an {physics_spec.type} physics writes the '
                  'permittivity this objective reads (em_fdfd_ez regions write eps_r, em_fdfd_hz '
                  'regions eps_xx / eps_yy): unless a region of another physics type writes it on the same mesh, '
                  'the design does not change this objective, which adds a constant to J and no gradient (one solve '
                  'per evaluation for nothing); add a design_region '
                  f'to an {physics_spec.type} physics or disable this objective')]


def _make_validate(polarization):
    """validate callback: line checks; mode quantities add the mode_monitor line checks; an optimization study needs
    a design_region of this polarisation."""
    def validate_objective(vctx, physics_spec, feature_spec, values):
        if values.get('quantity') in _MODE_QUANTITIES:
            issues = mode_line_issues(vctx, physics_spec, feature_spec, polarization, 'monitor', 'hi')
        else:
            issues = validate_line_feature(vctx, physics_spec, feature_spec, values)
        return (issues + monitor_line_interface_issues(vctx, physics_spec, feature_spec, time_domain=False)
                + _undesigned_objective_issues(vctx, physics_spec, feature_spec))
    return validate_objective


def _apply_objective(ctx, solver, feature_spec, values, selection):
    axis, position, span = mode_line(ctx, selection, feature_spec)
    return solver.add_objective(axis, position, span, quantity=values['quantity'],
                                mode_number=values['mode_number'], weight=values['weight'])


def _apply_intensity(ctx, solver, feature_spec, values, selection):
    return solver.add_intensity_objective(ctx.domain_mask(selection.entities), weight=values['weight'],
                                          label=f"intensity_objective '{feature_spec.name}'")


def intensity_objective_feature(polarization):
    """FeatureType 'intensity_objective' of em_fdfd_<polarization>."""
    return FeatureType(OBJECTIVE_FEATURE_TYPES[1], 'Field intensity objective', 'monitor', 'domain',
                       params=_INTENSITY_PARAMS, result_kind='xy', description=_INTENSITY_DESCRIPTION,
                       summary=_INTENSITY_SUMMARY, apply=_apply_intensity, result=object_result(objective_result),
                       validate=lambda vctx, physics_spec, feature_spec, values: _undesigned_objective_issues(
                           vctx, physics_spec, feature_spec),
                       memory_estimate=adjoint_objective_memory_estimate(polarization),
                       memory_estimate_context=True)


def adjoint_objective_feature(polarization):
    """FeatureType 'adjoint_objective' of em_fdfd_<polarization>."""
    return FeatureType('adjoint_objective', 'Optimization objective', 'monitor', 'line', params=_PARAMS,
                       object_kinds=('line',), max_entities=1, result_kind='xy', description=_DESCRIPTION,
                       summary=_SUMMARY, apply=_apply_objective, result=object_result(objective_result),
                       validate=_make_validate(polarization),
                       memory_estimate=adjoint_objective_memory_estimate(polarization),
                       memory_estimate_context=True)
