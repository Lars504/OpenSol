"""Feature types 'design_region' and 'adjoint_objective' of the DiffusionSystem physics (heat, electric_currents,
electrostatics: core.fv_adjoint) for the optimization study, and their run-time count rule."""
import math

from ..core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate
from .definition_helpers import optimization_evaluations, preview_selection_mask
from .schema import OPTIMIZATION_STUDY, FeatureType, Issue, Param, feature_path
from .varied_values import stays_equal

DESIGN_FEATURE = 'design_region'       # the feature type names the optimization study looks for (as the EM ones)
OBJECTIVE_FEATURE = 'adjoint_objective'
OBJECTIVE_QUANTITIES = ('mean', 'p_norm')   # = core.fv_adjoint.OBJECTIVE_QUANTITIES (core imports no model module)
_ADJOINT_PHASE = 'adjoint solve'
# core.fv_adjoint.eps_sensitivity temporaries per window cell (float64): unknown, cotangent, adjoint, two gradients,
# two full-grid gradients and the link products / shares of coefficient_gradients
_ADJOINT_FLOAT64_ARRAYS = 12
_ADJOINT_BUFFERS = 2   # kept rhs / solution of the adjoint solve (solve dtype, counted as float64)


def density_params():
    """The Params of the density itself (start, filter, projection) of a design_region: diffusion physics and solids."""
    return (
        Param('initial_density', 'float', 0.5, label='Initial density', unit='1', min=0.0, max=1.0,
              help='rho of every design cell before the first iteration (the fixed design outside an optimization '
                   'study).',
              tip='Starting fill of the design area, from 0 (empty) to 1 (filled).'),
        Param('filter_radius', 'float', 0.0, label='Filter radius', unit='m', min=0.0,
              help='Radius R of the area-weighted conic density filter (as the em_fdfd_* design_region): smallest '
                   'feature ~R, no checkerboards; 0 = none. Use >= 2 cells. Host memory ~ cells x (R / dx)^2.',
              tip='Smallest feature the design can form, roughly; at least two mesh cells, 0 turns smoothing off.'),
        Param('projection_beta', 'float', 0.0, label='Projection sharpness', unit='1', min=0.0,
              help='beta of the tanh projection (as the em_fdfd_* design_region); 0 = none, typical final 8-32 with '
                   'the optimization study continuation_stages.',
              tip='How strongly intermediate fills are pushed to empty or filled: 0 keeps them.'),
        Param('projection_eta', 'float', 0.5, label='Projection threshold', unit='1', min=0.0, max=1.0,
              help='eta of the projection: filtered densities above it move toward 1.',
              tip='Fill level that separates empty from filled when sharpening is on. 0.5 is neutral.'),
    )


def _design_params(value_label, value_unit, typical_min, typical_max, objective_unit):
    return (
        Param('value_min', 'float', typical_min, label=f'{value_label} at density 0', unit=value_unit, min=0.0,
              min_exclusive=True,
              help=f'{value_label} of empty design cells (> 0: a zero coefficient has no gradient and would change '
                   'which cells conduct); typically 1e-3 to 1e-2 of value_max.',
              tip=f'{value_label} where the design is empty. Keep it small but above zero.'),
        Param('value_max', 'float', typical_max, label=f'{value_label} at density 1', unit=value_unit, min=0.0,
              min_exclusive=True,
              help=f'{value_label} of filled design cells; both in-plane components (xx, yy) get the interpolated '
                   'value, the xy component stays the material one.',
              tip=f'{value_label} where the design is filled.'),
        Param('penalty', 'float', 3.0, label='Penalty exponent', unit='1', min=1.0,
              help='SIMP exponent p of value = value_min + rho_bar^p (value_max - value_min): p > 1 makes intermediate '
                   'densities poor value for their cost, so designs turn binary; 1 = linear. Typical 3.',
              tip='How strongly half-filled cells are discouraged: 3 is usual, 1 treats them as a fair mix.'),
        *density_params(),
        Param('material_cost', 'float', 0.0, label='Material cost', unit=objective_unit, min=0.0,
              help=f'The optimization study maximises J - material_cost x fill fraction (the area-weighted mean '
                   f'rho_bar of the region): a smooth material budget, since an objective alone (minimise the mean '
                   f'temperature) fills every cell; 0 = free material. Choose it near the J change a full fill brings '
                   f'(for weight -1 objectives: the {objective_unit} a fully filled region would save) and tune the '
                   'fill from there.',
              tip='Charges the objective for every filled cell, so the design uses material only where it pays. 0 '
                  'lets the design fill everything.'),
    )


def _objective_params(quantity_label, unit):
    return (
        Param('quantity', 'choice', 'mean', label='Quantity', choices=OBJECTIVE_QUANTITIES,
              choice_labels=(('mean', f'Mean {quantity_label}'), ('p_norm', f'Smooth maximum of the {quantity_label} '
                                                                            'rise')),
              help=f"{unit}: mean = the volume-weighted mean {quantity_label} over the selected domains (axisymmetric: "
                   f"ring volumes); p_norm = (mean |u|^p)^(1/p) of u = the {quantity_label} minus the physics' "
                   'reference (heat T - T0, potentials V), a smooth maximum over the selection approaching max |u| as '
                   'the exponent grows (weight -1 minimises the hot spot).',
              tip=f'What this objective measures over its domains: the average {quantity_label}, or a smooth version '
                  f'of its largest rise (use it to reduce hot spots).'),
        Param('exponent', 'float', 8.0, label='Exponent', unit='1', min=1.0, visible_if=(('quantity', ('p_norm',)),),
              help='p of the p_norm quantity: larger follows the true maximum more closely (within a factor n^(1/p) '
                   'for n equal cells) but makes the objective stiffer; typical 6-16.',
              tip='Larger values follow the largest value more closely; 8 is a good start.'),
        Param('weight', 'float', 1.0, label='Weight', unit='1',
              help='Factor in J = sum of weight * quantity over the enabled objectives of the physics: 1 maximises, -1 '
                   'minimises, 0 only records it.',
              tip='How much this measurement counts: 1 to increase it, -1 to decrease it, 0 to only record it.'),
    )


def earlier_design_masks(vctx, physics_spec, feature_spec):
    """Preview masks of the enabled design_region features of this physics before this one."""
    masks = []
    for feature in physics_spec.features:
        if feature.name == feature_spec.name:
            break
        if feature.enabled and feature.type == DESIGN_FEATURE:
            masks.append((feature.name, preview_selection_mask(vctx, feature.selection)))
    return masks


def _window_issues(vctx, physics_spec, path):
    """Errors for the cases the diffusion adjoint does not cover: 3D, polar domains, an azimuthal order m != 0."""
    issues = []
    if vctx.spec.dimensions == 3:
        issues.append(Issue('error', path, 'the diffusion adjoint covers 1D and 2D models only'))
    if getattr(vctx.spec.domain, 'coordinates', 'cartesian') != 'cartesian':
        issues.append(Issue('error', path, 'the diffusion adjoint does not cover polar / spherical domains (the density '
                                           'filter measures Cartesian distances)'))
    order = physics_spec.settings.get('azimuthal_order', 0) if isinstance(physics_spec.settings, dict) else 0
    if order not in (0, None, 0.0):
        issues.append(Issue('error', path, 'the diffusion adjoint needs azimuthal_order 0'))
    return issues


def _make_validate_design(refusal):
    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        if vctx.study_type != OPTIMIZATION_STUDY:
            return [Issue('info', path, f'design_region keeps its initial_density design in a {vctx.study_type} '
                                        f'study; only an {OPTIMIZATION_STUDY} study changes it')]
        issues = _window_issues(vctx, physics_spec, path)
        if (values.get('value_min') == values.get('value_max')
                and stays_equal(vctx, feature_spec.params, ('value_min', 'value_max'))):
            issues.append(Issue('warning', path, 'value_min equals value_max: the density changes nothing'))
        for feature in physics_spec.features:
            reason = refusal(feature) if feature.enabled and refusal is not None else None
            if reason:
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}': {reason}, which the diffusion "
                                                   'adjoint does not cover: disable it'))
        mask = preview_selection_mask(vctx, feature_spec.selection)
        if mask is not None:
            for name, other in earlier_design_masks(vctx, physics_spec, feature_spec):
                if other is not None and (mask & other).any():
                    issues.append(Issue('error', path, f"shares cells with design_region '{name}': design regions of "
                                                       'one physics must not share cells'))
        return issues
    return validate


def _validate_objective(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if vctx.study_type != OPTIMIZATION_STUDY:
        return []
    issues = _window_issues(vctx, physics_spec, path)
    if not any(feature.enabled and feature.type == DESIGN_FEATURE for feature in physics_spec.features):
        issues.append(Issue('error', path, f"no enabled design_region on '{physics_spec.name}': nothing the "
                                           'optimization changes reaches this objective (no couplings in an '
                                           'optimization study); add a design_region to this physics'))
    return issues


def _apply_design(ctx, solver, feature_spec, values, selection):
    return solver.add_design_region(ctx.domain_mask(selection.entities), values['value_min'], values['value_max'],
                                    initial_density=values['initial_density'], filter_radius=values['filter_radius'],
                                    projection_beta=values['projection_beta'],
                                    projection_eta=values['projection_eta'], penalty=values['penalty'],
                                    material_cost=values['material_cost'])


def _apply_objective(ctx, solver, feature_spec, values, selection):
    return solver.add_design_objective(ctx.domain_mask(selection.entities), values['quantity'],
                                       weight=values['weight'], exponent=values['exponent'])


def design_result(session, solver, region, feature_spec, options):
    from ..core.design_density import design_region_result
    return design_region_result(region)


def objective_result(session, solver, objective, feature_spec, options):
    from ..core.fv_adjoint import design_objective_result
    return design_objective_result(objective)


def _design_memory_estimate(values, n_selected_cells, mesh):
    """DesignRegion: the cropped bool box mask kept; the fresh full-grid domain mask and the float32 box values as the
    build extra (the host densities and filter rows are not device memory)."""
    box_cells = int(n_selected_cells)
    return MemoryEstimate.from_items((('design region mask (bool, box)', BOOL_BYTES * box_cells),),
                                     build_extra=BOOL_BYTES * int(mesh.n_cells) + FLOAT32_BYTES * box_cells)


def _objective_memory_estimate(values, n_selected_cells, mesh):
    """CellObjective: its float64 window weights kept; the adjoint buffers (kept after the first solve) and the
    eps_sensitivity temporaries in the shared adjoint phase."""
    n_cells = int(mesh.n_cells)
    return MemoryEstimate.from_items(
        (('objective weights (float64, window)', FLOAT64_BYTES * n_cells),),
        run_items=(('adjoint rhs / solution buffers (solve dtype)', _ADJOINT_BUFFERS * FLOAT64_BYTES * n_cells),),
        transient_items=((_ADJOINT_PHASE, f'adjoint gradient temporaries ({_ADJOINT_FLOAT64_ARRAYS} x float64)',
                          _ADJOINT_FLOAT64_ARRAYS * FLOAT64_BYTES * n_cells),))


def diffusion_design_features(value_label, value_unit, typical_min, typical_max, quantity_label, objective_unit,
                              refusal=None):
    """(design_region, adjoint_objective) FeatureTypes of a diffusion physics whose coefficient is value_label
    [value_unit] and whose unknown is quantity_label [objective_unit]; refusal(feature_spec) -> why an enabled feature
    leaves the linear steady solve (a validation error in an optimization study) or None."""
    design = FeatureType(
        DESIGN_FEATURE, 'Design region', 'domain_condition', 'domain',
        params=_design_params(value_label, value_unit, typical_min, typical_max, objective_unit), result_kind='xy',
        description=(
            f'Density design region on the selected domains (window cells, 1D / 2D tensor meshes, Cartesian planar or '
            f'(r, z) axisymmetric at azimuthal_order 0): each cell has a density rho in [0, 1], filtered and projected '
            f'to rho_bar (as the em_fdfd_* design_region), and gets {value_label} = value_min + rho_bar^penalty '
            f'(value_max - value_min) on its xx and yy components, overwriting the material value. The optimization '
            f'study varies rho to maximise the adjoint_objective sum J (core.fv_adjoint: one adjoint solve on the '
            f'forward operator per evaluation, exact for the discrete linear model); other studies solve the '
            f'initial_density design; material_cost charges J for the area-weighted fill. Regions of one physics must '
            f'not share cells. Output field design_density = rho_bar (optimization study). Result \'xy\' versus '
            f'iteration: series objective (J incl. the material charge, {objective_unit}) and grayness; extras '
            f'n_cells, value_min, value_max, mean_density, final_grayness, eta_sensitivity (dJ/d projection_eta, the '
            f'material charge excluded), fill_fraction, note.'),
        summary=f'Marks an area whose {value_label.lower()} an optimization study may change cell by cell, between two '
                'values, to improve the optimisation objectives.',
        apply=_apply_design, result=design_result, validate=_make_validate_design(refusal),
        memory_estimate=_design_memory_estimate)
    objective = FeatureType(
        OBJECTIVE_FEATURE, 'Optimization objective', 'monitor', 'domain',
        params=_objective_params(quantity_label, objective_unit), result_kind='xy',
        description=(
            f'Objective term of the diffusion adjoint over the selected domains: weight times the mean '
            f'{quantity_label} or its p-norm rise (smooth maximum). An optimization study maximises J = the sum of '
            f'weight * quantity over the enabled objectives by the design_region densities of this physics. Result '
            f"'xy' versus solve (every solved design: line-search trials and robust scenarios included): series value "
            f"({objective_unit}) and weighted; "
            f'extras quantity, weight, exponent, note (outside an optimization study: one NaN point).'),
        summary=f'Marks the average or the hottest {quantity_label} of an area as a goal for an optimization study.',
        apply=_apply_objective, result=objective_result, validate=_validate_objective,
        memory_estimate=_objective_memory_estimate)
    return design, objective


def diffusion_optimization_iterations(context):
    """iterations = (guess, limit) of core.time_estimate.diffusion_time_estimate for an optimization study: per design
    evaluation the forward and the adjoint solve; None in any other study."""
    if context.study.type != OPTIMIZATION_STUDY:
        return None
    evaluations, _, limit = optimization_evaluations(context)
    return 2.0 * evaluations, (2.0 * limit if math.isfinite(limit) else None)
