"""Feature types design_region and adjoint_objective of the FEM solids (solid_mechanics on triangles,
solid_mechanics_3d on tetrahedra) for the optimization study: params, apply, the allow-list validation, memory
estimates and solve counts (runtime: solid_design.py)."""
import math

from ...core.constants import AXISYMMETRIC, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces, touch_factor
from ...model.definition_diffusion_design import (DESIGN_FEATURE, OBJECTIVE_FEATURE, density_params, design_result,
                                                  earlier_design_masks, objective_result)
from ...model.definition_helpers import dynamic_material_values, optimization_evaluations, preview_selection_mask
from ...model.geometry import GEOMETRY_KINDS
from ...model.schema import (OPTIMIZATION_STUDY, STATIONARY_STUDY, FeatureType, Issue, Param, feature_path,
                             fill_defaults, param_visible)
from .definition_common import SYMMETRY_FEATURE, plain_value
from .definition_interface_layer import SPRING_FEATURE
from .definition_rotating_frame import ACCELERATION_LOAD, CENTRIFUGAL_LOAD, displacement_dofs

_AXES = 'xyz'
_MESH_WORD = {2: 'triangle', 3: 'tetrahedron'}
# What an optimization of a solid may hold beside its design: the features and settings whose effect on the linear
# static state the gradient of solid_design.py covers. Everything else is refused, so that a feature added later cannot
# give a wrong gradient silently: add it here together with its term in SolidDesign._design_gradient.
_COMPATIBLE = frozenset({DESIGN_FEATURE, OBJECTIVE_FEATURE, 'fixed', 'roller', SYMMETRY_FEATURE, 'displacement',
                         'fixed_domain', 'prescribed_displacement_domain', 'boundary_load', 'segment_load',
                         'body_force', 'temperature_change', ACCELERATION_LOAD, CENTRIFUGAL_LOAD, SPRING_FEATURE,
                         'solid_probe'})
_COMPATIBLE_SETTINGS = frozenset({'geometry', 'out_of_plane', 'thickness', 'discretization', 'target_frequency',
                                  'axial_wavenumber'})   # the last two: read by the modal studies only
_MASS_LOADS = frozenset({'body_force', ACCELERATION_LOAD, CENTRIFUGAL_LOAD})
_COMPLIANCE, _DISPLACEMENT, _VON_MISES = 'compliance', 'displacement', 'von_mises'   # = solid_design.QUANTITIES


def _design_params(dimensions):
    extrude = () if dimensions == 2 else (
        Param('extrude_axis', 'choice', 'none', label='Same shape along', choices=('none', 'z'),
              choice_labels=(('none', 'Nothing (free 3D material)'), ('z', 'z (one etched mask)')),
              help="'z': one density per column of a planar grid (pitch about the element size) for all elements over "
                   'one another: one mask etched straight down; filter_radius is then a planar radius. Needed for the '
                   "study's minimum_width / minimum_gap and for export_layout(design=...). 'none': one density per "
                   'element.',
              tip='z gives the design the same outline at every height, which one etched mask can make; it is needed '
                  'for minimum widths and for exporting the design as a mask.'),)
    return (
        Param('interpolation', 'choice', 'simp', label='Stiffness of partly filled cells', choices=('simp', 'ramp'),
              choice_labels=(('simp', 'Power law (SIMP)'), ('ramp', 'Rational (RAMP)')),
              help='E = E0 (s_min + (1 - s_min) g(rho_bar)): simp g = rho_bar^penalty (modified SIMP), ramp g = '
                   'rho_bar / (1 + ramp_penalty (1 - rho_bar)). With the weight of the design itself as a load '
                   '(body_force, acceleration_load, centrifugal_load) take ramp: under simp nearly empty elements keep '
                   'far more weight than stiffness and sag on their own.',
              tip='How the stiffness falls with the fill. The power law is the usual choice; the rational one behaves '
                  'better when the structure has to carry its own weight.'),
        Param('penalty', 'float', 3.0, label='Penalty exponent', unit='1', min=1.0,
              visible_if=(('interpolation', ('simp',)),),
              help='SIMP exponent p of the stiffness: p > 1 makes intermediate densities poor stiffness for their '
                   'volume, so designs turn binary under a volume limit; 1 = linear (a plate of variable thickness in '
                   'plane stress). Typical 3.',
              tip='How strongly half-filled cells are discouraged: 3 is usual, 1 treats them as a fair mix.'),
        Param('ramp_penalty', 'float', 5.0, label='Rational penalty', unit='1', min=0.0,
              visible_if=(('interpolation', ('ramp',)),),
              help='q of RAMP; the stiffness at small density is rho_bar / (1 + q), so the ratio of weight to '
                   'stiffness stays below 1 + q. 0 = linear; typical 3-8.',
              tip='How strongly half-filled cells are discouraged: 5 is a good start, 0 treats them as a fair mix.'),
        Param('void_stiffness', 'float', 1e-6, label='Stiffness of empty cells', unit='1', min=1e-9, max=0.1,
              help='s_min: stiffness of an element of density 0 over that of the drawn material. It keeps the matrix '
                   'regular when parts of the design empty; typical 1e-9 to 1e-3 (1e-6: the load an empty region '
                   'carries is negligible, and a double-precision factor stays accurate).',
              tip='Empty cells keep this tiny share of the stiffness, so that the calculation still works. Leave it '
                  'unless told otherwise.'),
        *density_params(), *extrude,
        Param('material_cost', 'float', 0.0, label='Material cost', unit='1', min=0.0,
              help='In the unit of J: the study maximises J - material_cost x fill fraction (volume-weighted mean '
                   'rho_bar of the region): a soft material budget; 0 = free material. A hard limit is the parameter '
                   'volume_limit of the study, the usual choice for compliance.',
              tip='Charges the objective for every filled cell. For a fixed amount of material use the volume limit of '
                  'the study instead.'),
    )


def _objective_params(dimensions):
    displaced, stressed = (('quantity', (_DISPLACEMENT,)),), (('quantity', (_VON_MISES,)),)
    axes = tuple(_AXES[:dimensions])
    places = 'points, lines or domain objects' if dimensions == 2 else 'points or domain objects'
    compliance_unit = 'J (planar without a thickness: J per m of depth)' if dimensions == 2 else 'J'
    return (
        Param('quantity', 'choice', _COMPLIANCE, label='Quantity', choices=(_COMPLIANCE, _DISPLACEMENT, _VON_MISES),
              choice_labels=((_COMPLIANCE, 'Compliance (1 / stiffness)'), (_DISPLACEMENT, 'Mean displacement'),
                             (_VON_MISES, 'Largest von Mises stress (smooth)')),
              help=f'compliance [{compliance_unit}]: C = F . u - R . u_D of the whole solid (F: every load, the '
                   'thermal one included; R . u_D: work of the reactions on prescribed displacements) = -2 x '
                   'potential energy, times 2 per mirror plane; weight -1 stiffens the solid, whether it is loaded by '
                   'forces or by prescribed displacements (then C = -(reaction . displacement) < 0). displacement [m]: '
                   f'mean of one component over `where`. von_mises [Pa]: volume p-mean (mean (rho_bar^0.5 '
                   'sigma)^P)^(1/P) over `where`, sigma the von Mises stress of the filled material at the element '
                   'centres.',
              tip='What this objective measures. Compliance with weight -1 gives the stiffest structure; a '
                  'displacement with weight 1 gives a mechanism that moves as far as possible; the stress '
                  'lowers stress peaks.'),
        Param('component', 'choice', 'x', label='Direction', choices=axes, visible_if=displaced,
              help='Displacement component along the model axis' + (' (axisymmetric: x = r, y = z).'
                                                                    if dimensions == 2 else '.'),
              tip='Direction of the displacement to measure.'),
        Param('where', 'names', (), label='Place', ref_kind='geometry', visible_if=displaced + stressed,
              help=f'Geometry objects of one kind. displacement: {places}'
                   + (' (length mean; axisymmetric: weighted with r)' if dimensions == 2 else
                      ' (a point must lie in the solid)')
                   + ', at least one. von_mises: domain objects; empty = the whole solid (leave out elements at point '
                     'supports and loads, where the stress has no limit under refinement).',
              tip='Where to measure: the name of a drawn point, line or area. For the stress, empty takes the whole '
                  'part.'),
        Param('exponent', 'float', 8.0, label='Exponent', unit='1', min=3.0, visible_if=stressed,
              help='P of the p-mean: it lies below the largest stress by about (volume share of the peak)^(1/P); '
                   'larger follows the peak more closely but makes the problem stiffer. Typical 6-12.',
              tip='Larger values follow the largest stress more closely; 8 is a good start.'),
        Param('weight', 'float', -1.0, label='Weight', unit='1',
              help='Factor in J = sum of weight * quantity over the enabled objectives: -1 minimises, 1 maximises, 0 '
                   'only records it. Quantities of different units are added as numbers: choose the weights so that '
                   'the terms are comparable.',
              tip='-1 makes the quantity small (compliance, stress), 1 makes it large (the output of a mechanism), 0 '
                  'only records it.'),
    )


# ---- validation ----
def _has(physics_spec, feature_type) -> bool:
    return any(feature.enabled and feature.type == feature_type for feature in physics_spec.features)


def design_issues(vctx, physics_spec, settings_values, path, on_elements, settings_params, dimensions) -> list:
    """Physics-level errors of an optimization study: the mesh, a second solid, no design region, every enabled feature
    and visible setting outside the allow-lists; a warning for a compliance without a material limit."""
    if vctx.study_type != OPTIMIZATION_STUDY:
        return []
    if not on_elements:
        return [Issue('error', path, f'the {OPTIMIZATION_STUDY} study of a solid needs a {_MESH_WORD[dimensions]} '
                                     'mesh')]
    issues = []
    if any(other.name != physics_spec.name and other.type == physics_spec.type for other in vctx.spec.physics):
        issues.append(Issue('error', path, f'the {OPTIMIZATION_STUDY} study takes one {physics_spec.type}: the design '
                                           'of one would change the other without entering its gradient'))
    values = fill_defaults(settings_params, settings_values)
    changed = [param.name for param in settings_params
               if param.name not in _COMPATIBLE_SETTINGS and param_visible(param, values)
               and values[param.name] != param.default]
    if values.get('out_of_plane') == 'generalized_plane_strain' and values.get('geometry') != AXISYMMETRIC:
        changed.append('out_of_plane generalized_plane_strain')
    if changed:
        issues.append(Issue('error', path, f"the {OPTIMIZATION_STUDY} study of a solid is linear static: "
                                           f"{', '.join(changed)} {'is' if len(changed) == 1 else 'are'} not in its "
                                           'gradient; set the default'))
    for feature in physics_spec.features:
        if feature.enabled and feature.type not in _COMPATIBLE:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'{feature.type} is not in the gradient of the {OPTIMIZATION_STUDY} study of a solid: '
                                f"disable it (allowed: {', '.join(sorted(_COMPATIBLE))})"))
    settings = vctx.spec.study.settings or {}
    compliance = [feature for feature in physics_spec.features
                  if feature.enabled and feature.type == OBJECTIVE_FEATURE
                  and (feature.params or {}).get('quantity', _COMPLIANCE) == _COMPLIANCE]
    costs = [(feature.params or {}).get('material_cost', 0.0) for feature in physics_spec.features
             if feature.enabled and feature.type == DESIGN_FEATURE]
    if compliance and settings.get('volume_limit', 0.0) in (0, 0.0, None) and not any(cost not in (0, 0.0)
                                                                                      for cost in costs):
        issues.append(Issue('warning', path, 'a compliance is optimised without a material limit: the stiffest design '
                                             'is the full one. Set volume_limit of the study (or material_cost of the '
                                             'design_region)'))
    return issues


def _validate_design(dimensions):
    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        if vctx.study_type == STATIONARY_STUDY:
            return [Issue('info', path, f'design_region keeps its initial_density design in a {vctx.study_type} study; '
                                        f'only an {OPTIMIZATION_STUDY} study changes it')]
        if vctx.study_type != OPTIMIZATION_STUDY:
            return [Issue('error', path, f'design_region of a solid works in the {OPTIMIZATION_STUDY} and '
                                         f'{STATIONARY_STUDY} studies only: disable it in a {vctx.study_type} study')]
        issues = []
        if values.get('interpolation') == 'simp' and any(feature.enabled and feature.type in _MASS_LOADS
                                                         for feature in physics_spec.features):
            issues.append(Issue('info', path, 'forces per volume scale with the density of the design; if they reach '
                                              'it (own weight), interpolation ramp is safer than simp: nearly empty '
                                              'elements keep weight but hardly any stiffness'))
        study = vctx.spec.study.settings or {}
        lengths = [plain_value(study.get(name), vctx.parameters) for name in ('minimum_width', 'minimum_gap')]
        if dimensions == 2:
            if any(lengths):
                issues.append(Issue('error', path, 'minimum_width / minimum_gap (study) are measured on designs of '
                                                   'rectangular cells and columns, which a triangle mesh has not: set '
                                                   'both to 0; filter_radius sets the smallest member'))
            mask = preview_selection_mask(vctx, feature_spec.selection)
            for name, other in earlier_design_masks(vctx, physics_spec, feature_spec) if mask is not None else ():
                if other is not None and (mask & other).any():
                    issues.append(Issue('error', path, f"shares cells with design_region '{name}': design regions of "
                                                       'one physics must not share cells'))
        return issues
    return validate


def _place_kinds(vctx, names) -> set:
    return {GEOMETRY_KINDS[vctx.shapes[name].kind].entity_kind for name in names if name in vctx.shapes}


def _validate_objective(dimensions):
    allowed = {_DISPLACEMENT: ('point', 'line', 'domain') if dimensions == 2 else ('point', 'domain'),
               _VON_MISES: ('domain',)}

    def validate(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        if vctx.study_type != OPTIMIZATION_STUDY:
            return []
        issues = []
        if not _has(physics_spec, DESIGN_FEATURE):
            issues.append(Issue('error', path, f"no enabled design_region on '{physics_spec.name}': nothing the "
                                               'optimization changes reaches this objective; add one to this physics'))
        quantity, names = values.get('quantity'), tuple(values.get('where') or ())
        if quantity == _DISPLACEMENT and not names:
            issues.append(Issue('error', path, 'a displacement objective needs a place: name points, '
                                + ('lines ' if dimensions == 2 else '') + 'or domain objects in where'))
        if quantity in allowed and names:
            kinds = _place_kinds(vctx, names)
            if len(kinds) > 1 or not kinds <= set(allowed[quantity]):
                found, wanted = ', '.join(sorted(kinds)), ' or '.join(allowed[quantity])
                issues.append(Issue('error', path, f'where holds {found} objects: a {quantity} objective takes objects '
                                                   f'of one kind ({wanted})'))
        return issues
    return validate


# ---- apply ----
def _refuse_changing_material(ctx, mask) -> None:
    """ValueError for a youngs_modulus or rho of a state field or t under the design: every update would write the full
    material over the values scaled by the density."""
    from .solid_design import SolidDesignRegion   # lazy: numpy solver module
    regions = {region.name: region for region in ctx.material_regions}
    for material, name in dynamic_material_values(ctx.spec, ctx.registry, SolidDesignRegion.kept_arrays):
        region = regions.get(material.name)
        if region is not None and bool((region.mask & mask).any()):
            raise ValueError(f"design_region: material '{material.name}' has a {name} that changes during the run "
                             f'({material.properties[name]!r}), but a design scales the {name} of its material once: '
                             'give it a number there, or draw the changing material outside the design (poisson_ratio '
                             'and alpha may change)')


def _apply_design(ctx, solver, feature_spec, values, selection):
    _refuse_changing_material(ctx, ctx.domain_mask(selection.entities))
    ramp = values['interpolation'] == 'ramp'
    return solver.add_design_region(
        ctx.domain_mask(selection.entities), interpolation=values['interpolation'],
        penalty=values['ramp_penalty'] if ramp else values['penalty'], void_stiffness=values['void_stiffness'],
        initial_density=values['initial_density'], filter_radius=values['filter_radius'],
        projection_beta=values['projection_beta'], projection_eta=values['projection_eta'],
        material_cost=values['material_cost'], extruded=values.get('extrude_axis') == 'z')


def _place(ctx, names):
    """SolidObjective.where of the named geometry objects (None: no name)."""
    names = list(names)
    if not names:
        return None
    kinds = {GEOMETRY_KINDS[ctx._shape(name).kind].entity_kind for name in names}
    if len(kinds) > 1:
        raise ValueError(f"adjoint_objective: where mixes {', '.join(sorted(kinds))} objects; name objects of one kind")
    kind = kinds.pop()
    if kind == 'domain':
        return 'elements', _host_mask(ctx, names)
    if ctx.domain.grid_kind == TRIANGLE_MESH:
        return ('nodes', [ctx.point_node(name) for name in names]) if kind == 'point' else (
            'edges', ctx.boundary_edges(names))
    if kind != 'point':
        raise ValueError(f'adjoint_objective: a {kind} object is no place of a 3D objective; use points or domain '
                         'objects')
    elements, reference = ctx.domain.locate([ctx.point_position(name) for name in names])
    if min(elements) < 0:
        raise ValueError('adjoint_objective: a selected point lies outside the mesh')
    return 'points', (elements, reference)


def _host_mask(ctx, names):
    from ...core.backend import to_host
    return to_host(ctx.domain_mask(names)).reshape(-1).astype(bool)


def _apply_objective(ctx, solver, feature_spec, values, selection):
    from .solid_design import SolidObjective   # lazy: numpy solver module
    quantity = values['quantity']
    faces = mirror_faces(ctx.spec, solver.name)
    return solver.add_design_objective(SolidObjective(
        feature_spec.name, quantity, weight=values['weight'],
        component=_AXES.index(values['component']) if quantity == _DISPLACEMENT else 0,
        where=None if quantity == _COMPLIANCE else _place(ctx, values['where']),
        exponent=values['exponent'] if quantity == _VON_MISES else 8.0, copies=int(touch_factor(faces, faces))))


# ---- estimates ----
def _elements_within(values, mesh, dimensions) -> float:
    """Design elements (columns) inside one filter radius, itself included."""
    radius = float(values['filter_radius'])
    sides = [float(mesh.extent[2 * axis + 1] - mesh.extent[2 * axis]) for axis in range(dimensions)]
    mean = math.prod(sides) / max(int(mesh.n_elements), 1)
    if dimensions == 2:
        return 1.0 + math.pi * radius ** 2 / mean
    if values.get('extrude_axis') == 'z':   # the columns: core.design_density.column_edges pitch
        return 1.0 + math.pi * radius ** 2 / (6.0 * mean) ** (2.0 / 3.0)
    return 1.0 + (4.0 / 3.0) * math.pi * radius ** 3 / mean


def _design_memory(dimensions):
    def estimate(values, n_selected_cells, mesh):
        """Host: the filter entries (24 B each) and per design element the drawn values, densities and chain-rule
        vectors."""
        if mesh is None or getattr(mesh, 'kind', None) not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
            return MemoryEstimate.from_items()
        design = max(int(n_selected_cells), 1)
        neighbours = min(float(design), _elements_within(values, mesh, dimensions))
        return MemoryEstimate.from_items(host_items=(
            (f'design filter entries (~{neighbours:.3g} per element, 24 B each)', int(24 * design * neighbours)),
            ('drawn values, densities and chain-rule vectors (8 x float64 per design element)',
             8 * FLOAT64_BYTES * design)))
    return estimate


def _objective_memory(dimensions):
    def estimate(values, n_selected_cells, mesh, context):
        """Host: the adjoint vectors (4 per displacement unknown) and the per-element gradient arrays; the element
        passes run in chunks."""
        if mesh is None or getattr(mesh, 'kind', None) not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
            return MemoryEstimate.from_items()
        elements = int(mesh.n_elements)
        nodes, _ = displacement_dofs(mesh, context)
        rows = 4 if dimensions == 2 else 6
        stress = 4 * rows * FLOAT64_BYTES * elements if values['quantity'] == _VON_MISES else 0
        return MemoryEstimate.from_items(host_items=(
            ('design gradient: adjoint vectors (4 x float64 per unknown)',
             4 * FLOAT64_BYTES * dimensions * nodes),
            ('design gradient: element works and strains (float64)',
             (10 + rows) * FLOAT64_BYTES * elements + stress)))
    return estimate


def design_solve_counts(context) -> tuple:
    """(evaluations, kind, linear solves) of the static solid in an optimization study: every evaluation assembles and
    factorises K once and solves the state, plus one adjoint solve for objectives other than the compliance."""
    evaluations, kind, _ = optimization_evaluations(context)
    adjoint = any(feature.enabled and feature.type == OBJECTIVE_FEATURE
                  and (feature.params or {}).get('quantity', _COMPLIANCE) != _COMPLIANCE
                  for feature in context.physics_spec.features)
    return evaluations, kind, evaluations * (2.0 if adjoint else 1.0)


# ---- feature types ----
def solid_design_features(grid, dimensions) -> tuple:
    """The design_region and adjoint_objective FeatureTypes of a 2D / 3D solid on its triangle / tetrahedron mesh kind
    `grid`."""
    word = _MESH_WORD[dimensions]
    layout = (" extrude_axis z: one density per column, the layout of export_layout(design=...) and minimum widths."
              if dimensions == 3 else ' No layout export and no minimum widths (filter_radius sets the smallest '
                                      'member): the design is one density per triangle; read the field design_density.')
    design = FeatureType(
        DESIGN_FEATURE, 'Design region', 'domain_condition', 'domain', params=_design_params(dimensions),
        result_kind='xy', grids=(grid,),
        description=(
            f'Density design region on the selected domains of a linear static solid ({word} mesh): each element has a '
            'density rho in [0, 1], filtered (conic, over the element centroids) and projected (tanh) to rho_bar. Its '
            'material is the drawn one with youngs_modulus x s(rho_bar), s from void_stiffness (empty) to 1 (filled) '
            'by SIMP or RAMP, and rho and applied body forces x rho_bar; poisson_ratio and expansion stay, so thermal '
            'loads scale with the stiffness. Draw the whole design area as the solid material: elements without '
            'youngs_modulus (voids) are refused, as are c_ij, shear_modulus / bulk_modulus and viscoelastic materials '
            'there. Tractions stay where they are drawn: keep a solid strip under a loaded edge, or the design thins '
            'out below it. The optimization study varies rho to maximise the adjoint_objective sum; a stationary '
            f'study solves the initial_density design.{layout} Regions must not share elements. Output field '
            "design_density = rho_bar. Result 'xy' versus iteration: series objective (J incl. the material charge) "
            'and grayness; extras n_cells, void_stiffness, solid_stiffness, mean_density, final_grayness, '
            'eta_sensitivity, fill_fraction, note.'),
        summary='Marks an area where an optimization study may add and remove material cell by cell, for example to '
                'find the stiffest shape for a given weight.',
        apply=_apply_design, result=design_result, validate=_validate_design(dimensions),
        memory_estimate=_design_memory(dimensions))
    objective = FeatureType(
        OBJECTIVE_FEATURE, 'Optimization objective', 'monitor', None, params=_objective_params(dimensions),
        result_kind='xy', grids=(grid,),
        description=(
            'Objective term of a linear static solid: weight times the compliance, a mean displacement or a smooth '
            'largest von Mises stress. An optimization study maximises J = the sum of weight * quantity, so the '
            'compliance and the stress take weight -1 and the output of a compliant mechanism 1 (with a spring_support '
            'at the output for the stiffness of the work piece, else the design disconnects it, and a volume limit). '
            'The gradient is that of the discrete model: none more than the static solve for the compliance, one '
            'adjoint solve on the same factor for all other objectives together. Loads: tractions, body forces, '
            'weight and spin, temperature, prescribed displacements, springs. Mirror planes: the compliance counts '
            "the unfolded solid, a displacement that of the drawn part. Result 'xy' versus solve (every solved "
            'design): series value and weighted; extras quantity, weight, exponent, note (outside an optimization '
            'study: one NaN point).'),
        summary='Sets the goal of an optimization study of a solid: the stiffest structure, the largest motion of an '
                'output point, or low stress peaks.',
        apply=_apply_objective, result=objective_result, validate=_validate_objective(dimensions),
        memory_estimate=_objective_memory(dimensions), memory_estimate_context=True)
    return design, objective
