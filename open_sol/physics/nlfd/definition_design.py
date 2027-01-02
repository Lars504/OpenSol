"""Model side of the design variables of the nonlinear media (design.py): the design_response params of chi2_medium /
chi3_medium with their checks and estimates, the design_region checks of nonlinear sheets on design cells, and the
feature poling_design (imported by definition.py)."""
from dataclasses import replace

from ...core.design_density import DESIGN_FEATURE_TYPES, POLING_FEATURE
from ...core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, FLOAT64_BYTES, MemoryEstimate, combine
from ...model.definition_helpers import preview_selection_mask
from ...model.schema import OPTIMIZATION_STUDY, FeatureType, Issue, Param, feature_path
from ...model.varied_values import stays_idle
from ..em.definition_common import object_result
from ..em.definition_design import _line_in_mask
from ..em.definition_feature_validation import _selected_shapes
from .definition_sheets import LINE_FEATURE, SURFACE_FEATURE
from .design import DOMAIN_WALLS, POLING_PATTERNS, poling_region_result
from .media import DESIGN_CARRIERS, DesignResponse

_CHI2_FEATURE = 'chi2_medium'
_DESIGN_REGION_FEATURE = DESIGN_FEATURE_TYPES[0]
_UNDECIDED, _FULL = 'undecided', 'full'
_FOLLOWING = (('design_response', DESIGN_CARRIERS),)

# ---- chi follows the density (params of chi2_medium / chi3_medium) ----
DESIGN_RESPONSE_PARAMS = (
    Param('design_response', 'choice', _UNDECIDED, label='In design regions',
          choices=(_UNDECIDED, _FULL, *DESIGN_CARRIERS),
          choice_labels=((_UNDECIDED, 'Not chosen (full strength, with a warning)'),
                         (_FULL, 'Full strength everywhere'),
                         ('solid', 'Follows the density (filled = nonlinear)'),
                         ('void', 'Follows the density (empty = nonlinear)')),
          help='chi on the cells a design_region of this physics covers. solid: the density 1 (eps_max) material holds '
               'chi, factor rho_bar^p, p = design_exponent; void: the density 0 (eps_min) one, (1 - rho_bar)^p; the '
               'optimization gradient includes it exactly. n0 of n2 / tpa_beta and of the free carriers and chi1 of '
               "Miller's rule are then those of that material there. full: the tensor stays at full strength whatever "
               'the density (a nonlinear film below or a cladding above the pattern, seen in plan). undecided: as '
               'full, with a validation warning where the medium overlaps a design region. solid / void without a '
               'design_region on any cell of the medium: error.',
          tip='What happens to the nonlinearity where a design region changes the material.\n\n- Filled = nonlinear: '
              'the filled part of the pattern is the nonlinear crystal, the empty part is not. The usual choice when '
              'you etch the crystal itself.\n- Empty = nonlinear: the material around the pattern is the nonlinear '
              'one.\n- Full strength: the pattern does not touch the nonlinear layer.\n\nNo effect outside design '
              'regions.'),
    Param('design_exponent', 'float', 1.0, label='Density exponent', unit='1', min=1.0, visible_if=_FOLLOWING,
          help='p of the chi factor rho_bar^p. 1 = linear mixing, as eps; 2 to 3 make half-filled cells poor nonlinear '
               'material, which drives a design to filled / empty (with projection_beta).',
          tip='How a half-filled cell counts: 1 gives half the nonlinearity, larger values less, which pushes the '
              'design to fully filled or empty cells. 1 to 3 is typical.'),
)


def design_response(values, index_omega=None, index_scaled=False):
    """media.DesignResponse of resolved medium values (None: full strength); index_omega / index_scaled: the per-cell n0
    the medium read from the material."""
    if values['design_response'] not in DESIGN_CARRIERS:
        return None
    return DesignResponse(values['design_response'], float(values['design_exponent']),
                          None if index_omega is None else float(index_omega), bool(index_scaled))


def _raw(feature, name, default):
    """A param of a feature as written."""
    return feature.params.get(name, default) if isinstance(feature.params, dict) else default


def follows_design(physics_spec) -> bool:
    """Whether an optimization of this physics needs dJ/d cell_factor of a medium (estimates)."""
    return any(feature.enabled and (feature.type == POLING_FEATURE
                                    or _raw(feature, 'design_response', _UNDECIDED) in DESIGN_CARRIERS)
               for feature in physics_spec.features)


def _overlapping_designs(vctx, physics_spec, mask, own):
    """Names of the enabled design features that write a permittivity on cells of the preview mask: of this physics
    (own) or of the other EM physics on its mesh."""
    names = []
    for physics in vctx.spec.physics:
        if (physics.name == physics_spec.name) != own or not physics.type.startswith('em_') or not _same_mesh(
                vctx.spec, physics, physics_spec):
            continue
        for feature in physics.features:
            if feature.enabled and feature.type in DESIGN_FEATURE_TYPES:
                other = preview_selection_mask(vctx, feature.selection)
                if other is not None and (mask & other).any():
                    names.append(feature.name if own else f'{physics.name}.{feature.name}')
    return names


def _same_mesh(spec, first, second) -> bool:
    try:
        return spec.mesh_of(first) is spec.mesh_of(second)
    except KeyError:   # an unknown mesh name: reported at the physics
        return False


def _response_issues(vctx, physics_spec, feature_spec, values):
    """Issues of design_response against the design regions covering the medium (preview pixels)."""
    path, response = feature_path(physics_spec, feature_spec), values['design_response']
    mask = preview_selection_mask(vctx, feature_spec.selection)
    if response == _FULL or mask is None or not mask.any():
        return []
    own = _overlapping_designs(vctx, physics_spec, mask, True)
    foreign = _overlapping_designs(vctx, physics_spec, mask, False)
    if response == _UNDECIDED:
        if not own and not foreign:
            return []
        return [Issue('warning', path, f"the medium lies on design cells ({', '.join(own + foreign)}) and keeps its "
                                       'full nonlinearity there whatever the density, the empty parts included. Choose '
                                       "design_response: 'solid' (the eps_max material is the nonlinear one), 'void' "
                                       "(the eps_min one) or 'full' (the pattern leaves this medium untouched)")]
    issues = []
    if foreign:
        issues.append(Issue('error', path, f"design_response '{response}' cannot follow {', '.join(foreign)}: a medium "
                                           'follows the design regions of its own physics only. Move the design_region '
                                           'to this physics (it writes the shared permittivity for both)'))
    elif not own and not _covered_by_small_region(vctx, physics_spec, feature_spec):
        issues.append(Issue('error', path, f"design_response '{response}' follows the density of a design_region, but "
                                           "none of this physics covers the medium: set 'full'"))
    return issues


def _covered_by_small_region(vctx, physics_spec, feature_spec) -> bool:
    """Whether a design region of this physics may still share cells the preview pixels miss (the shapes overlap): the
    build decides."""
    from .definition import _overlap_reason, _selection_regions   # definition imports this module
    region = _selection_regions(vctx, feature_spec.selection)
    return any(feature.enabled and feature.type == _DESIGN_REGION_FEATURE
               and _overlap_reason(vctx, region, _selection_regions(vctx, feature.selection)) is not None
               for feature in physics_spec.features)


def _linked_memory(cells, label):
    """design.MediumDesign of one medium: drawn factor, strength or scale, the float32 factor in place of the int8 one,
    two selection masks; dJ/d factor of a gradient."""
    return MemoryEstimate.from_items(
        ((f'{label}: factors (3 x float32 + 2 x bool, box)', (3 * FLOAT32_BYTES + 2 * BOOL_BYTES) * cells),),
        run_items=((f'{label}: dJ/d factor (float64, box)', FLOAT64_BYTES * cells),))


def with_design_response(feature_type):
    """The chi2_medium / chi3_medium FeatureType with the design_response params, their checks and memory (its apply
    passes design_response(values) on)."""
    validate, estimate = feature_type.validate, feature_type.memory_estimate

    def validate_with_design(vctx, physics_spec, feature_spec, values):
        return (validate(vctx, physics_spec, feature_spec, values)
                + _response_issues(vctx, physics_spec, feature_spec, values))

    def estimate_with_design(values, n_selected_cells, mesh):
        own = estimate(values, n_selected_cells, mesh)
        return own if values['design_response'] not in DESIGN_CARRIERS else combine(
            (own, _linked_memory(int(n_selected_cells), 'chi following the density')))

    return replace(feature_type, validate=validate_with_design, memory_estimate=estimate_with_design)


# ---- design_region on nonlinear sheets ----
def _grown(mask):
    """mask or a side neighbour of it."""
    grown = mask.copy()
    grown[1:] |= mask[:-1]
    grown[:-1] |= mask[1:]
    grown[:, 1:] |= mask[:, :-1]
    grown[:, :-1] |= mask[:, 1:]
    return grown


def _sheet_issues(vctx, physics_spec, feature_spec):
    """Warnings for surface_chi2 / sheet_nonlinearity sites on or beside design cells (they never follow a density)."""
    mask = preview_selection_mask(vctx, feature_spec.selection)
    if mask is None or not mask.any() or vctx.domain_size is None:
        return []
    extent, issues = vctx.material_map()[2], []
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        if feature.type == SURFACE_FEATURE:
            surface = preview_selection_mask(vctx, feature.selection)
            # cells on either side of the surface
            on_design = surface is not None and bool((mask & ((surface & _grown(~surface))
                                                              | (~surface & _grown(surface)))).any())
        elif feature.type == LINE_FEATURE:
            on_design = any(_line_in_mask(vctx, shape, mask, extent)
                            for shape in _selected_shapes(vctx, feature, 'line'))
        else:
            continue
        if on_design:
            issues.append(Issue('warning', feature_path(physics_spec, feature_spec),
                                f"{feature.type} '{feature.name}' touches the design cells: its sites stay where they "
                                'are drawn at full strength whatever the density, and the design makes no surface of '
                                'its own. Keep the design region off it unless the sheet really survives there'))
    return issues


def with_sheet_checks(feature_type):
    """The design_region FeatureType with the warnings for nonlinear sheets on its cells."""
    validate = feature_type.validate

    def validate_with_sheets(vctx, physics_spec, feature_spec, values):
        return validate(vctx, physics_spec, feature_spec, values) + _sheet_issues(vctx, physics_spec, feature_spec)
    return replace(feature_type, validate=validate_with_sheets)


# ---- poling_design ----
_PERIODIC = (('pattern', ('periodic',)),)
POLING_DESIGN_PARAMS = (
    Param('media', 'names', (), label='Crystals',
          help='Names of the chi2_medium features whose domain sign the design sets; empty = every chi2_medium with a '
               'cell in the region.',
          tip='The second-order nonlinear media whose domains are designed. Empty takes all of them in the region.'),
    Param('domain_walls', 'choice', 'along_y', label='Domain shape', choices=DOMAIN_WALLS,
          choice_labels=(('along_y', 'Strips with walls along y'), ('along_x', 'Strips with walls along x'),
                         ('free', 'Free shapes')),
          help='along_y: one density per grid column over the whole height of the region (domains follow one another '
               'along x), what stripe electrodes pole; along_x: one per row; free: one per cell.',
          tip='Real poling uses long stripe electrodes, so the domains are strips.\n\n- Walls along y: for light that '
              'travels along x.\n- Walls along x: for light that travels along y.\n- Free shapes: every cell on its '
              'own, mostly of theoretical interest.'),
    Param('pattern', 'choice', 'uniform', label='Starting pattern', choices=POLING_PATTERNS,
          choice_labels=(('uniform', 'One orientation'), ('periodic', 'Periodic'),
                         ('medium', 'The poling drawn in the medium')),
          help='d before the first iteration (and the fixed poling in other studies), times initial_scale: uniform +1; '
               "periodic +1 / -1 (period, duty_cycle, offset); medium the sign of the medium's own poling (strips: "
               'its mean over the strip). The drawn poling is replaced on the cells of the region.',
          tip='The poling the optimisation starts from.'),
    Param('initial_scale', 'float', 0.5, label='Starting strength', unit='1', min=-1.0, max=1.0,
          help='Factor on the starting pattern: 1 = fully poled domains, smaller leaves the optimiser freer to flip '
               'them. 0 has no nonlinearity, so a harmonic-power objective has a zero gradient there (warning).',
          tip='How strongly the starting pattern is poled: 1 is a finished pattern; with 0.5 the optimiser changes it '
              'more easily. Do not use 0.'),
    Param('period', 'float', None, label='Period', unit='m', min=0.0, min_exclusive=True, optional=True,
          visible_if=_PERIODIC,
          help='Poling period of the starting pattern (one + and one - domain); quasi phase matching: lambda / (2 |n(2 '
               'omega) - n(omega)|) of the pump.',
          tip='Length of one up and one down domain together.'),
    Param('duty_cycle', 'float', 0.5, label='Duty cycle', unit='1', min=0.0, min_exclusive=True, max=1.0,
          visible_if=_PERIODIC, help='Share of the + domain in a period, below 1.',
          tip='Share of the period taken by the domain that keeps the crystal orientation. 0.5 makes both equal.'),
    Param('offset', 'float', None, label='Start of a domain', unit='m', optional=True, visible_if=_PERIODIC,
          help='x (domain_walls along_x: y) where a + domain starts; empty = the lower edge of the region.',
          tip='Position where one of the domains starts; empty means the edge of the region.'),
    Param('filter_radius', 'float', 1e-6, label='Filter radius', unit='m', min=0.0,
          help='Radius of the conic filter of the densities (design_region), for strips along the domain axis only: '
               'about the narrowest domain the projected design forms. 0 = none. The minimum_width / minimum_gap of '
               'the study do not act on poling.',
          tip='Roughly the narrowest domain the design can form. Use the smallest domain your poling process can '
              'make; 0 turns the limit off.'),
    Param('projection_beta', 'float', 0.0, label='Projection sharpness', unit='1', min=0.0,
          help='beta of the tanh projection (design_region): pushes d to -1 / +1; 0 = none. The optimum of a '
               'harmonic-power objective is often fully poled without it, but not always.',
          tip='How strongly half-poled strips are pushed to a clear up or down orientation: 0 leaves them, 4 to 8 '
              'makes clean domains.'),
    Param('projection_eta', 'float', 0.5, label='Projection threshold', unit='1', min=0.0, max=1.0,
          help='eta of the projection. Robust runs shift it: domains of one sign all wider (over-poling), then all '
               'narrower.',
          tip='Level that separates the two orientations when sharpening is on. 0.5 is neutral.'),
)
_POLING_DESCRIPTION = (
    'The poling of chi2 media as a design variable of an optimization study: densities rho in [0, 1], one per strip '
    '(domain_walls along_y / along_x) or per cell (free), are filtered and projected to rho_bar as in design_region, '
    'and the chi2 tensor of the media takes the factor d = -1 + 2 rho_bar on the cells of the region: +1 the '
    'orientation of the tensor, -1 the inverted domain, between them the average over domains too fine to resolve '
    '(0: none left). The permittivity does not change. It replaces the poling drawn there, and multiplies the density '
    'factor of a medium whose design_response follows a design_region (both may cover the same cells and are '
    'optimised together). The gradient is exact (undepleted and pump_depleted), and P stays linear in d, so the power '
    'exchange identity holds. Regions of one physics must not share cells. Output field poling = the sum of the '
    "factors of the chi2 media. Result 'xy' versus iteration as design_region (objective J, grayness), extras "
    'd_scale_min = -1, d_scale_max = 1, fill_fraction (share of + domains), domain_walls [m] and wall_axis (strips: '
    'where d changes sign), layout (the + domains as a mask; export_layout(design=...) draws it as a layer of its own '
    'over the crystal). Other studies solve the starting pattern.')
_POLING_SUMMARY = ('Lets an optimization study choose the poling: which strips of a nonlinear crystal are turned '
                   'upside down, for quasi phase matching, chirped or free gratings.')


def _validate_poling_design(vctx, physics_spec, feature_spec, values):
    path, issues = feature_path(physics_spec, feature_spec), []
    if vctx.study_type != OPTIMIZATION_STUDY:
        issues.append(Issue('info', path, f'poling_design keeps its starting pattern in a {vctx.study_type} study; '
                                          f'only an {OPTIMIZATION_STUDY} study changes it'))
    elif values['initial_scale'] == 0.0 and stays_idle(vctx, feature_spec.params, ('initial_scale',)):
        issues.append(Issue('warning', path, 'initial_scale 0 starts without any chi2: a harmonic-power objective '
                                             'grows with d^2, so its gradient is zero there and nothing moves; start '
                                             'from e.g. 0.5'))
    if values['pattern'] == 'periodic':
        issues += _periodic_issues(values, path)
    media = {feature.name: feature for feature in physics_spec.features
             if feature.enabled and feature.type == _CHI2_FEATURE}
    unknown = [name for name in values['media'] if name not in media]
    if unknown or not media:
        issues.append(Issue('error', path, (f"no enabled chi2_medium named {', '.join(map(repr, unknown))}; " if unknown
                                            else 'poling_design needs an enabled chi2_medium; ')
                            + f"chi2 media: {', '.join(media) or 'none'}"))
        return issues
    mask = preview_selection_mask(vctx, feature_spec.selection)
    if mask is None or not mask.any():
        return issues
    issues += _poling_overlap_issues(vctx, physics_spec, feature_spec, path, mask)
    covered = {name: preview_selection_mask(vctx, feature.selection) for name, feature in media.items()
               if not values['media'] or name in values['media']}
    missed = [name for name, medium in covered.items() if medium is not None and not (mask & medium).any()]
    if missed and (values['media'] or len(missed) == len(covered)):
        issues.append(Issue('error', path, f"the region covers no cell of {', '.join(missed)}: the poling of cells "
                                           'without a chi2 medium does nothing'))
    return issues


def _periodic_issues(values, path):
    period = values['period']
    if period is None:
        return [Issue('error', path, "pattern 'periodic' needs a period")]
    if not values['duty_cycle'] < 1.0:
        return [Issue('error', path, "duty_cycle must lie below 1 (pattern 'uniform' has no walls)")]
    narrowest = period * min(values['duty_cycle'], 1.0 - values['duty_cycle'])
    if narrowest < values['filter_radius']:
        return [Issue('warning', path, f"the filter_radius {values['filter_radius']:g} m is wider than the narrowest "
                                       f'domain of the starting pattern ({narrowest:g} m): the filter washes it out')]
    return []


def _poling_overlap_issues(vctx, physics_spec, feature_spec, path, mask):
    """Errors for an earlier enabled poling_design of this physics on the same preview pixels."""
    issues = []
    for feature in physics_spec.features:
        if feature.name == feature_spec.name:
            break
        if feature.enabled and feature.type == POLING_FEATURE:
            other = preview_selection_mask(vctx, feature.selection)
            if other is not None and (mask & other).any():
                issues.append(Issue('error', path, f"shares cells with poling_design '{feature.name}': the poling "
                                                   'designs of one physics must not overlap (the build refuses them)'))
    return issues


def _apply_poling_design(ctx, solver, feature_spec, values, selection):
    return solver.add_poling_region(
        ctx.domain_mask(selection.entities), media=tuple(values['media']), walls=values['domain_walls'],
        filter_radius=values['filter_radius'], projection_beta=values['projection_beta'],
        projection_eta=values['projection_eta'], pattern=values['pattern'], initial_scale=values['initial_scale'],
        period=values['period'], duty_cycle=values['duty_cycle'], offset=values['offset'])


def _poling_memory_estimate(values, n_selected_cells, mesh):
    """The cropped region mask and the factors of one linked medium (about the region's cells); a fresh domain mask."""
    cells = int(n_selected_cells)
    return combine((MemoryEstimate.from_items((('poling design mask (bool, box)', BOOL_BYTES * cells),),
                                              build_extra=BOOL_BYTES * int(mesh.n_cells) + FLOAT32_BYTES * cells),
                    _linked_memory(cells, 'poling design')))


POLING_DESIGN = FeatureType(
    POLING_FEATURE, 'Poling design', 'domain_condition', 'domain', params=POLING_DESIGN_PARAMS, result_kind='xy',
    description=_POLING_DESCRIPTION, summary=_POLING_SUMMARY, apply=_apply_poling_design,
    result=object_result(poling_region_result), validate=_validate_poling_design,
    memory_estimate=_poling_memory_estimate)
