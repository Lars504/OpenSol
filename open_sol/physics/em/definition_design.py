"""Model definition of the FDFD 'design_region' and 'shape_region' features (em_fdfd_ez / em_fdfd_hz): the density- or
outline-parametrised permittivity an optimization study (model.study_optimization) varies; core.design_density and
core.shape_map hold the maps and their chain rules, model.definition_shape the params of the outline."""
from ...model.definition_helpers import evaluates_to, plain_number, preview_selection_mask, selected_material_data
from ...model.definition_shape import (SHAPE_DESCRIPTION, SHAPE_PARAMS, SHAPE_REGION, SHAPE_SUMMARY, model_reach,
                                       shape_outline, validate_shape)
from ...model.geometry import expand_entities
from ...model.schema import (GYRATION_PROPERTY_NAMES, OPTIMIZATION_STUDY, FeatureType, Issue, Param, feature_path,
                             known_physics, permittivity_arrays)
from ...model.varied_values import stays_equal
from ...core.design_density import DESIGN_FEATURE_TYPES, design_region_result
from ...core.shape_map import shape_region_result
from .definition_common import (_effective_material, axis_pole_refusal, background_permittivity,
                                component_permittivities, make_pole, object_result)
from .definition_feature_validation import _line_axes, _selected_shapes, preview_pixel
from .design_mixture import DesignMaterial
from .materials import AxisPole
from .memory_estimates import design_region_memory_estimate

# line features whose cells the adjoint gradient holds fixed (sources, ports, objectives)
_FIXED_LINE_FEATURES = ('line_source', 'gaussian_beam', 'mode_source', 'mode_monitor', 'adjoint_objective')
_MIXTURE_TYPES = ('em_fdfd_ez', 'em_fdfd_hz', 'em_fdfd_nonlinear')   # their solvers adopt_design_poles
EXTRUDE_AXES = ('none', 'x', 'y')

_PARAMS = (
    Param('eps_min', 'float', 2.085, label='Permittivity at density 0', unit='1', min=1.0,
          help='Void or cladding, e.g. silica 2.085 at 1.55 um.',
          tip='Permittivity of the design area where the design is empty, usually the cladding: 2.085 for glass '
              'at 1550 nm.'),
    Param('eps_max', 'float', 12.08, label='Permittivity at density 1', unit='1', min=1.0,
          help="Solid, e.g. silicon 12.08 at 1.55 um. Poles, mu_r and (without sigma_e_min / sigma_e_max, where "
               "offered) sigma_e of design cells stay the painted material's whatever the density, empty parts "
               'included: paint a lossless, non-dispersive material.',
          tip='Permittivity of the design area where the design is filled, usually the core material: 12.08 for '
              'silicon at 1550 nm.'),
    Param('initial_density', 'float', 0.5, label='Initial density', unit='1', min=0.0, max=1.0,
          help='rho of every design cell before the first iteration (the fixed design outside an optimization '
               'study); 0.5 leaves the optimiser free both ways.',
          tip='Starting fill of the design area, from 0 (empty) to 1 (filled). 0.5 is a neutral start.'),
    Param('filter_radius', 'float', 1e-7, label='Filter radius', unit='m', min=0.0,
          help='Radius R of the conic filter rho_tilde_a = sum_b w_ab A_b rho_b / sum_b w_ab A_b, w_ab = max(0, R - '
               '|c_a - c_b|) (A cell area, c cell centre): smallest feature ~R, no checkerboards; 0 = none. Use >= 2 '
               'cells; typical 50-150 nm. Host memory ~ cells x (R / dx)^2.',
          tip='Smallest feature the design can form, roughly. Larger gives smoother, easier to make shapes; 0 turns '
              'smoothing off. Use at least two mesh cells.'),
    Param('projection_beta', 'float', 0.0, label='Projection sharpness', unit='1', min=0.0,
          help='beta of rho_bar = (tanh(beta eta) + tanh(beta (rho_tilde - eta))) / (tanh(beta eta) + tanh(beta (1 - '
               'eta))); 0 = none. Larger: more binary, stiffer, more local optima; typical 0-8, or 8-32 as the final '
               'value of the optimization study continuation_stages.',
          tip='How strongly intermediate fills are pushed to empty or filled: 0 keeps them, 4 to 8 makes the design '
              'nearly black and white but harder to optimise.'),
    Param('projection_eta', 'float', 0.5, label='Projection threshold', unit='1', min=0.0, max=1.0,
          help='eta of the projection: filtered densities above it move toward 1; 0.5 neutral, lower dilates.',
          tip='Fill level that separates empty from filled when sharpening is on. 0.5 is neutral.'),
)
# of the types whose adjoint differentiates sigma_e (em_fdfd_ez, em_fdfd_hz, em_fdfd_nonlinear)
_LOSS_HELP = ('sigma_e [S/m] of the design cells: sigma_e_min + rho_bar (sigma_e_max - sigma_e_min), its gradient '
              'included. Set both or neither (empty: the loss of the painted material in every design cell, filled or '
              "not). From an absorption coefficient alpha [1/m]: sigma_e = alpha n eps0 c; from eps = eps' - j eps'': "
              "sigma_e = omega eps0 eps''.")
_LOSS_PARAMS = (
    Param('sigma_e_min', 'float', None, label='Conductivity at density 0', unit='S/m', min=0.0, optional=True,
          help=_LOSS_HELP, tip='Optical loss of the design area where it is empty, as a conductivity; 0 for a clear '
                               'cladding. Fill in both loss values or leave both empty.'),
    Param('sigma_e_max', 'float', None, label='Conductivity at density 1', unit='S/m', min=0.0, optional=True,
          help='See sigma_e_min.', tip='Optical loss of the design area where it is filled, as a conductivity. '
                                       'Needed when the core material absorbs.'),
)
# of the types on a 2D tensor mesh (the 3D ones have an extrude_axis of their own)
_EXTRUDE_PARAMS = (
    Param('extrude_axis', 'choice', 'none', label='Same shape along', choices=EXTRUDE_AXES,
          choice_labels=(('none', 'Nothing (free cells)'), ('x', 'x (one etched shape along x)'),
                         ('y', 'y (one etched shape along y)')),
          help="One density per column of cells along this axis through the region: 'y' in a cross-section with "
               'the film in the xz plane, where an etch step gives every position x the same material over the whole '
               'film height (no floating islands). The filter and the minimum_width / minimum_gap of the study then '
               'act along the other axis alone, and the gradient sums over each column. Draw the region as high as the '
               'etched layer: the etch depth itself is no variable of a density design (compare depths in a '
               "parameter_study, or move the outline of a 'shape_region'). 'none': one density per cell.",
          tip='In a side view of a chip, choose the vertical axis: the design then only decides where the film is '
              'etched away, as one etch step does. With nothing chosen, every cell is free, which suits a view from '
              'above.'),)
# of the types that take the dispersion and the loss of both materials into the design (design_mixture)
_MATERIAL_HELP = (
    "Name of a material of the model (a library entry too: add it with 'library'; it needs no domain) that fills the "
    "design where the density is {end}, in place of {bound} and sigma_e_{side}: its eps_r or the components the solver "
    'reads, its sigma_e and its poles, each at the frequency of the channel or solve, so a second-harmonic design has '
    'the right index at both wavelengths and the gradient takes the contrast eps_1(omega) - eps_0(omega) of each. '
    'A half-filled cell mixes the two permittivities linearly. Set both materials or neither. They replace the '
    'painted material of the design cells, poles included. Constants only; refused: eps_xy or a gyration an H_z field '
    'would see, different mu_r or sigma_m.')
_MATERIAL_PARAMS = (
    Param('void_material', 'ref', None, label='Material at density 0', ref_kind='material', optional=True,
          help=_MATERIAL_HELP.format(end='0', bound='eps_min', side='min'),
          tip='The material where the design is empty, for example the glass cladding. With a material the design has '
              'the right index at every wavelength; the typed permittivities are then not used.'),
    Param('solid_material', 'ref', None, label='Material at density 1', ref_kind='material', optional=True,
          help=_MATERIAL_HELP.format(end='1', bound='eps_max', side='max'),
          tip='The material where the design is filled, for example silicon or lithium niobate.'),
)
_DESCRIPTION = (
    'Density design region on the selected domains (window cells only): each cell has a density rho in [0, 1], '
    'filtered and projected to rho_bar, and gets eps = eps_min + rho_bar (eps_max - eps_min) (em_fdfd_ez: eps_r; '
    'em_fdfd_hz: eps_xx and eps_yy), overwriting the material permittivity (sigma_e_min / sigma_e_max: sigma_e the '
    'same way; void_material / solid_material: the permittivity, loss and dispersion of two materials of the model; '
    'extrude_axis: one density per column of cells). The optimization study varies rho to '
    'maximise the adjoint_objective sum J; other studies solve the initial_density design. Regions of one physics '
    'must not share cells; keep them off source, port and objective lines and the cells past their hi faces (inexact '
    "gradient there). Output field design_density = rho_bar (0 outside). Result 'xy' versus iteration (0 = initial, "
    'one point per accepted L-BFGS-B iteration): series objective (J of the model, W/m) and grayness (mean 4 rho_bar '
    '(1 - rho_bar), 0 = binary); extras n_cells, eps_min, eps_max, mean_density, final_grayness, fill_fraction (area-'
    'weighted mean rho_bar), n_variables (densities: cells or columns), design_materials with permittivities at '
    'permittivity_omega [rad/s] (named materials; eps_min, eps_max = their real parts), eta_sensitivity (dJ/d '
    'projection_eta of the whole region at the last evaluated design, W/m; NaN outside an optimization study or '
    'without a projection: J changes by about eta_sensitivity x d eta when the fabricated design erodes, d eta > 0, '
    'or dilates, d eta < 0) and note (non-empty outside an optimization study: iteration 0, objective NaN).')
_SUMMARY = ('Marks an area whose material an optimization study may change cell by cell, between two permittivities, '
            "to improve the 'Optimization objective' features.")


def _line_in_mask(vctx, shape, mask, extent):
    """True when an axis-aligned line shape passes through a pixel of the preview mask (not axis-aligned: False)."""
    line_axes = _line_axes(shape.values, vctx.domain_size)
    if line_axes is None:
        return False
    along_axis, _, position, span = line_axes
    along_index = 'xy'.index(along_axis)
    across_index = 1 - along_index
    first, last = (preview_pixel(coord, extent[2 * along_index], extent[2 * along_index + 1], mask.shape[along_index])
                   for coord in span)
    row = preview_pixel(position, extent[2 * across_index], extent[2 * across_index + 1], mask.shape[across_index])
    pixels = slice(first, last + 1)
    return bool((mask[pixels, row] if along_index == 0 else mask[row, pixels]).any())


def _earlier_design_regions(vctx, physics_spec, feature_spec):
    """[(physics, feature)] of the enabled design / shape regions before this one in spec order (each overlapping
    pair is reported once, at its later region)."""
    earlier = []
    for physics in vctx.spec.physics:
        for feature in physics.features:
            if physics.name == physics_spec.name and feature.name == feature_spec.name:
                return earlier
            if feature.enabled and feature.type in DESIGN_FEATURE_TYPES:
                earlier.append((physics, feature))
    return earlier


def _optimization_overlap_issues(vctx, physics_spec, feature_spec, path):
    """Optimization study: errors for an earlier enabled design / shape region sharing preview pixels with this one, and
    warnings for source / port / objective lines of a physics of this type crossing it."""
    mask = preview_selection_mask(vctx, feature_spec.selection)
    if mask is None or not mask.any() or vctx.domain_size is None:
        return []
    extent = vctx.material_map()[2]
    issues = []
    for physics, feature in _earlier_design_regions(vctx, physics_spec, feature_spec):
        other_mask = preview_selection_mask(vctx, feature.selection)
        if other_mask is None or not (mask & other_mask).any():
            continue
        if physics.name == physics_spec.name:
            consequence = 'design regions of one physics must not share cells (the build refuses them)'
        elif physics.type == physics_spec.type:
            consequence = ('both write the same permittivity array there (the study refuses them); one region serves '
                           'both physics')
        else:
            consequence = (f'{physics.type} and {physics_spec.type} regions write different permittivity arrays '
                           '(eps_r vs eps_xx / eps_yy), so the cells get two independently optimised designs')
        issues.append(Issue('error', path, f"shares cells with {feature.type} '{feature.name}' of '{physics.name}': "
                                           f'{consequence}; give them disjoint domains'))
    for physics in vctx.spec.physics:
        if physics.type != physics_spec.type:
            continue
        for feature in physics.features:
            if not feature.enabled or feature.type not in _FIXED_LINE_FEATURES:
                continue
            if any(_line_in_mask(vctx, shape, mask, extent) for shape in _selected_shapes(vctx, feature, 'line')):
                issues.append(Issue('warning', path, f"{feature.type} '{feature.name}' of '{physics.name}' crosses "
                                                     'the design region: the adjoint gradient holds its calibration, '
                                                     'port mode or line cells fixed, so the gradient there is not '
                                                     'exact; keep the region off source, port and objective lines '
                                                     '(em_fdfd_hz differentiates the face fields and face currents, '
                                                     'not the calibrations or modes)'))
    return issues


def design_object_materials(vctx, names):
    """(name, material, its properties, its dispersion) of the last material drawn on each named object (those without
    one left out)."""
    for name in names:
        owner = None
        for material, properties, dispersion in selected_material_data(vctx.spec):
            try:
                entities = expand_entities(vctx.spec, material.selection)
            except (ValueError, KeyError, TypeError):   # reported at the material
                continue
            if name in entities or 'all' in entities:
                owner = material, properties, dispersion
        if owner is not None:
            yield name, *owner


def design_loss(values):
    """(sigma_e at density 0, at density 1) of resolved design_region params, None when empty or not offered."""
    loss = values.get('sigma_e_min'), values.get('sigma_e_max')
    return None if loss == (None, None) else loss


def design_materials(spec, parameters, physics_type, values):
    """(DesignMaterial at density 0, at density 1) of the materials a design_region names, None without; ValueError when
    one is missing or cannot be used by this physics type."""
    names = values.get('void_material') or None, values.get('solid_material') or None
    if names == (None, None):
        return None
    if None in names:
        raise ValueError('set both void_material and solid_material, or neither')
    return tuple(_design_material(spec, parameters, physics_type, name) for name in names)


def _design_material(spec, parameters, physics_type, name):
    material = next((material for material in spec.materials if material.name == name), None)
    if material is None:
        raise ValueError(f'unknown material {name!r}')
    properties, dispersion = _effective_material(material)
    property_params = physics_type.material_properties

    def number(label, value):
        plain = plain_number(value, parameters)
        if plain is None:
            raise ValueError(f'{label} of material {name!r} is no constant: a design region mixes constant materials '
                             'only')
        return plain
    arrays = permittivity_arrays(property_params)
    unread = ['eps_xy', *GYRATION_PROPERTY_NAMES] if 'eps_xx' in arrays else []
    for label in unread:
        if evaluates_to(properties.get(label), parameters, lambda value: value != 0.0):
            raise ValueError(f'material {name!r} has {label}, which a density design cannot vary: use its diagonal '
                             'permittivity in the axes of the model')
    poles = []
    for pole in dispersion:
        built = make_pole(pole, lambda value: number('a pole value', value))
        if isinstance(built, AxisPole) and not component_permittivities(property_params):
            raise ValueError(axis_pole_refusal(physics_type.name, built.axis))
        poles.append(built)
    return DesignMaterial(
        name, {array: number(array, background_permittivity(properties, dispersion, property_params, array))
               for array in arrays},
        number('sigma_e', properties.get('sigma_e', 0.0)), tuple(poles),
        {label: number(label, properties.get(label, neutral)) for label, neutral in (('mu_r', 1.0), ('sigma_m', 0.0))})


def _design_material_issues(vctx, physics_spec, feature_spec, values) -> list:
    """Errors of a design_region that names its materials."""
    path = feature_path(physics_spec, feature_spec)
    try:
        ends = design_materials(vctx.spec, vctx.parameters, vctx.registry.physics_type(physics_spec.type), values)
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    if ends is None:
        return []
    issues = []
    if design_loss(values) is not None:
        issues.append(Issue('error', path, 'void_material / solid_material bring their own loss: leave sigma_e_min and '
                                           'sigma_e_max empty'))
    if ends[0].magnetic != ends[1].magnetic:
        issues.append(Issue('error', path, 'void_material and solid_material differ in mu_r or sigma_m, which a '
                                           'density design does not vary'))
    if ends[0].name == ends[1].name:
        issues.append(Issue('error', path, 'void_material and solid_material are the same: there is nothing to design'))
    for physics, physics_type in known_physics(vctx.spec, vctx.registry):
        if physics.name == physics_spec.name or physics_type.family != 'em' or not _same_mesh(vctx, physics,
                                                                                            physics_spec):
            continue
        unwritten = set(permittivity_arrays(physics_type.material_properties)) - set(ends[0].permittivity)
        if physics.type not in _MIXTURE_TYPES or unwritten:
            issues.append(Issue('error', path, f"physics '{physics.name}' ({physics.type}) lies on the same mesh and "
                                               'would not see these design materials correctly: give it a mesh of its '
                                               'own, or type eps_min and eps_max'))
    if 'eps_xx' in ends[0].permittivity:
        try:
            names = expand_entities(vctx.spec, feature_spec.selection)
        except (ValueError, KeyError, TypeError):   # reported by the selection checks
            return issues
        for _, material, properties, _ in design_object_materials(vctx, names):
            if any(evaluates_to(properties.get(label), vctx.parameters, lambda value: value != 0.0)
                   for label in ('eps_xy', *GYRATION_PROPERTY_NAMES)):
                issues.append(Issue('error', path, f"the painted material '{material.name}' has an eps_xy or a "
                                                   'gyration, which would stay in the design cells: paint another '
                                                   'material there'))
    return issues


def _same_mesh(vctx, first, second) -> bool:
    try:
        return vctx.spec.mesh_of(first) is vctx.spec.mesh_of(second)
    except KeyError:   # reported at the physics
        return False


def painted_loss_issues(vctx, physics_spec, feature_spec, values, follows) -> list:
    """Warnings for the absorption and the poles of the material painted on the design objects: they stay in every
    design cell whatever the density. follows: the type offers sigma_e_min / sigma_e_max."""
    if vctx.study_type != OPTIMIZATION_STUDY or values.get('void_material') or values.get('solid_material'):
        return []
    try:
        names = expand_entities(vctx.spec, feature_spec.selection)
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []
    lossy, dispersive = {}, {}
    for name, material, properties, poles in design_object_materials(vctx, names):
        if poles:
            dispersive.setdefault(material.name)
        if design_loss(values) is None and evaluates_to(properties.get('sigma_e'), vctx.parameters,
                                                         lambda value: value != 0.0):
            lossy.setdefault(material.name)
    issues, path = [], feature_path(physics_spec, feature_spec)
    advice = ('set sigma_e_min and sigma_e_max, or void_material and solid_material' if follows else
              'this physics type cannot let the loss follow the design, so paint a lossless material (sigma_e 0) '
              'unless both materials absorb alike')
    for found, what, remedy in ((lossy, 'the loss (sigma_e)', advice),
                                (dispersive, 'the pole dispersion', 'name void_material and solid_material' if follows
                                 else 'paint a material without poles')):
        if found:
            issues.append(Issue('warning', path, f"{what} of {', '.join(map(repr, found))} stays in every design cell "
                                                 f'whatever its density, empty parts included: {remedy}'))
    return issues


def _validate_design_region(vctx, physics_spec, feature_spec, values):
    """Info outside an optimization study; warning for equal permittivities (nothing to optimise); in an optimization
    study errors for overlapping design regions and warnings for fixed lines crossing the region."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type != OPTIMIZATION_STUDY:
        issues.append(Issue('info', path, f'design_region keeps its initial_density design in a {vctx.study_type} '
                                          f'study; only an {OPTIMIZATION_STUDY} study changes it and records its '
                                          'objective history'))
    else:
        issues += _optimization_overlap_issues(vctx, physics_spec, feature_spec, path)
    issues += _design_material_issues(vctx, physics_spec, feature_spec, values) if 'void_material' in values else []
    named, loss = bool(values.get('void_material') or values.get('solid_material')), design_loss(values)
    if (values.get('eps_min') == values.get('eps_max') and not named and (loss is None or loss[0] == loss[1])
            and stays_equal(vctx, feature_spec.params, ('eps_min', 'eps_max'))):
        issues.append(Issue('warning', path, f"eps_min equals eps_max ({values.get('eps_min')!r}): the density does "
                                             'not change the permittivity, so there is nothing to optimise'))
    if loss is not None and None in loss:
        issues.append(Issue('error', path, 'set both sigma_e_min and sigma_e_max (the loss follows the density) or '
                                           'neither (it stays that of the painted material)'))
    return issues + painted_loss_issues(vctx, physics_spec, feature_spec, values, follows='sigma_e_min' in values)


def _apply_design_region(ctx, solver, feature_spec, values, selection):
    options = {}   # settings the type does not offer stay out of the call
    if design_loss(values) is not None:
        options['loss'] = design_loss(values)
    if values['extrude_axis'] != 'none':
        options['extrude_axis'] = values['extrude_axis']
    if values.get('void_material') or values.get('solid_material'):
        owner = next(physics for physics in ctx.spec.physics if any(item is feature_spec for item in physics.features))
        options['materials'] = design_materials(ctx.spec, ctx.parameters, ctx.registry.physics_type(owner.type), values)
    return solver.add_design_region(ctx.domain_mask(selection.entities), values['eps_min'], values['eps_max'],
                                    initial_density=values['initial_density'], filter_radius=values['filter_radius'],
                                    projection_beta=values['projection_beta'],
                                    projection_eta=values['projection_eta'],
                                    **options)


def _validate_shape_region(vctx, physics_spec, feature_spec, values):
    issues = validate_shape(vctx, physics_spec, feature_spec, values)
    if vctx.study_type == OPTIMIZATION_STUDY:
        issues += _optimization_overlap_issues(vctx, physics_spec, feature_spec,
                                               feature_path(physics_spec, feature_spec))
    return issues + painted_loss_issues(vctx, physics_spec, feature_spec, values, follows=False)


def _apply_shape_region(ctx, solver, feature_spec, values, selection):
    outline = shape_outline(ctx.spec.parameters, feature_spec.params, values,
                            model_reach(ctx.domain.physical_extent()))
    return solver.add_shape_region(ctx.domain_mask(selection.entities), outline, values['eps_min'], values['eps_max'])


def shape_region_feature():
    """FeatureType 'shape_region' of em_fdfd_ez / em_fdfd_hz."""
    return FeatureType(SHAPE_REGION, 'Shape region', 'domain_condition', 'domain', params=SHAPE_PARAMS,
                       result_kind='xy', writes_materials=True, description=SHAPE_DESCRIPTION, summary=SHAPE_SUMMARY,
                       apply=_apply_shape_region, result=object_result(shape_region_result),
                       validate=_validate_shape_region, memory_estimate=design_region_memory_estimate)


def design_region_feature(loss=True):
    """FeatureType 'design_region' of the em_fdfd_* types; loss: with the params of a loss that follows the density and
    of two named materials (the solver's add_design_region takes them)."""
    return FeatureType('design_region', 'Design region', 'domain_condition', 'domain',
                       params=_PARAMS + (_LOSS_PARAMS if loss else ()) + _EXTRUDE_PARAMS
                       + (_MATERIAL_PARAMS if loss else ()),
                       result_kind='xy', writes_materials=True, description=_DESCRIPTION, summary=_SUMMARY,
                       apply=_apply_design_region,
                       result=object_result(design_region_result), validate=_validate_design_region,
                       memory_estimate=design_region_memory_estimate)
