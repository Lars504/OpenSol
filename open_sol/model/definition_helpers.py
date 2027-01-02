"""Validate / apply helpers shared by the physics definition.py modules (point features, outer-face and
held-object conflicts, parameter-evaluable predicates, the xy-tensor bound, the study duration, the wavelength-range
check, the solver roles and the CG iteration-limit warning (numbers from solvers.pcg), plus the material Params, flux /
probe callbacks and conductor checks of the DiffusionSystem types, the matrix-feature marker, and the shared
'geometry' setting (planar / axisymmetric) with its (r, z) validation)."""
import math

import numpy as np

from ..core.circuit_export import rename_subckt, spice_name
from ..core.constants import (AXISYMMETRIC, AZIMUTHAL_ORDER_SETTING, FACES_3D, GEOMETRY_SETTING, TENSOR_MESH,
                              TETRAHEDRON_MESH, TRIANGLE_MESH)
from ..core.fv_diffusion import BCSide
from ..core.mirror import AXIS_UNFOLD_TYPES, MIRROR_SIGNS, mirror_faces
from ..core.model_check import ERROR
from ..core.monitors import probe_result
from ..fem.squeeze_film import SLIP_MODELS
from ..solvers.host_direct import HOST_DIRECT_BACK_ENDS, HOST_DIRECT_DOUBLE_BACK_ENDS, HOST_DIRECT_MIXED_BACK_ENDS
from ..solvers.pcg import CG_ITERATIONS_PER_AXIS_CELL, SOLVER_DTYPE_NAMES, auto_max_iterations
from ..solvers.roles import SolverRole, resolved_precision
from .expressions import (FIELD_COORDINATE_NAMES, TIME_NAMES, Expression, ExpressionError, evaluate_scalar,
                          referenced_names)
from .geometry import (domain_object_rasterizer, domain_size_z, expand_entities, material_selections,
                       perimeter_weights, point_z, preview_pixel_centers)
from .schema import (EIGENFREQUENCY_STUDY, FREE_MESH_KINDS, FREQUENCY_RESPONSE_STUDY, PERMITTIVITY_PROPERTY_NAMES,
                     TIME_DEPENDENT_STUDY, Issue, Param, feature_path, known_physics, model_check_level, refusal_issue,
                     resolve_values, solver_backend, state_field_names)

GAS_DENSITY = 20.0   # kg/m^3: a material up to it counts as a gas (is_gas_or_vacuum)


def evaluates_to(value, parameters, predicate):
    """predicate(number) for a value that evaluates over the parameters; True for field/state-dependent values
    (unknown at validation); False when the value is unset."""
    if value is None:
        return False
    try:
        return predicate(evaluate_scalar(value, parameters))
    except ExpressionError:
        return True


def plain_number(value, parameters):
    """Float of a value that evaluates over the parameters; None when unset or field- / state-dependent."""
    if value is None:
        return None
    try:
        return float(evaluate_scalar(value, parameters))
    except ExpressionError:
        return None


def count_value(value, parameters, default, least=1) -> int:
    """A count setting (int parameter) for the estimates, at least `least`: a number, parameter name or expression,
    evaluated; the default when it is unset or gives no number (validate reports that)."""
    number = plain_number(value, parameters)
    return default if number is None or not math.isfinite(number) else max(int(round(number)), least)


def indefinite_cross_term_issue(material_name, properties, parameters, prefix, unset_value):
    """Error at the material when <prefix>_xy^2 >= xx * yy with all three plain numbers and xx, yy > 0 (an indefinite
    operator: CG stalls); xx / yy fall back to the isotropic <prefix>, else unset_value. None otherwise."""
    isotropic = properties.get(prefix, unset_value)
    try:
        cross = evaluate_scalar(properties.get(f'{prefix}_xy', 0.0), parameters)
        along_x = evaluate_scalar(properties.get(f'{prefix}_xx', isotropic), parameters)
        along_y = evaluate_scalar(properties.get(f'{prefix}_yy', isotropic), parameters)
    except ExpressionError:   # field/state-dependent (unknown at validation) or malformed (reported elsewhere)
        return None
    # cells with xx or yy <= 0 drop the cross term (the 2x2-block rule), so only conducting cells can go indefinite
    if cross == 0.0 or along_x <= 0.0 or along_y <= 0.0 or cross * cross < along_x * along_y:
        return None
    return Issue('error', ('material', material_name),
                 f"material '{material_name}': {prefix}_xy^2 >= {prefix}_xx * {prefix}_yy ({cross:.4g}^2 >= "
                 f"{along_x:.4g} * {along_y:.4g}) makes the {prefix} tensor indefinite, so the CG solve stalls; keep "
                 f"{prefix}_xy^2 < {prefix}_xx * {prefix}_yy")


def validate_points_inside(vctx, physics_spec, feature_spec, values):
    """Error for every selected point object outside the physical domain (a polar / spherical one: its sector; 3D:
    also z outside [0, size_z])."""
    window_map = vctx.domain_map
    if window_map is None:
        return []
    x_min, x_max, y_min, y_max = window_map.extent()
    edge_tolerance = 1e-9 * max(x_max - x_min, y_max - y_min)   # a sum of lengths can overshoot an edge by an ulp
    try:
        size_z = domain_size_z(vctx.spec, vctx.parameters)   # None in 2D
    except (ValueError, TypeError, ExpressionError):   # reported at the domain
        size_z = None
    where = (f"the {window_map.grid_text} domain ({'on y = 0, ' if window_map.line else ''}r "
             f'{window_map.radius_min:.10g} to {window_map.radius_max:.10g} m)'
             if window_map.mapped else f'the physical domain [0, {x_max:.10g}] x [0, {y_max:.10g}] m')
    issues = []
    for name in vctx.objects(feature_spec.selection):
        shape = vctx.shapes.get(name)
        if shape is None or shape.kind != 'point':
            continue
        x, y = shape.values['x'], shape.values['y']
        if not window_map.contains(x, y, edge_tolerance):
            issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                                f"point '{name}' at ({x:.10g}, {y:.10g}) m lies outside {where}"))
        elif size_z is not None:
            z = point_z(shape.values, size_z)
            z_tolerance = 1e-9 * max(x_max - x_min, y_max - y_min, size_z)
            if not -z_tolerance <= z <= size_z + z_tolerance:
                issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                                    f"point '{name}' at z = {z:.10g} m lies outside the domain height [0, "
                                    f"{size_z:.10g}] m"))
    return issues


def enabled_feature_entities(vctx, physics_spec, feature_types=None):
    """Yield (feature, expanded entities) of the physics' enabled features (of feature_types, None = all); a
    selection that does not expand is skipped (the selection checks report it)."""
    for feature in physics_spec.features:
        if not feature.enabled or (feature_types is not None and feature.type not in feature_types):
            continue
        try:
            entities = expand_entities(vctx.spec, feature.selection)
        except (ValueError, TypeError):   # geometry.expand_entities raises only these
            continue
        yield feature, entities


def face_conflicts(vctx, physics_spec, boundary_feature_types, path, holds=None, both=None):
    """Refusal (refusal_issue) per group of enabled features of the given types that set the condition of the same outer
    faces, of which only the last would act. Types whose conditions add up on a face stay out of boundary_feature_types.
    holds(feature): the feature replaces the others on the outline of a drawn object too (it holds a value there); then
    a named object selected by several counts as well, None: objects are not judged (the conditions add up there).
    both {frozenset of the type names of a pair, one name for a repeated type: how the model gets both}. Repeating a
    feature without settings, or the same held values, loses nothing."""
    owners = {}   # face or object name -> features in their order
    type_info = vctx.registry.physics_type(physics_spec.type)
    for feature, entities in enabled_feature_entities(vctx, physics_spec, boundary_feature_types):
        for entity in entities:
            if entity in FACES_3D or (holds is not None and entity in vctx.shapes):
                owners.setdefault(entity, []).append(feature)
    places = {}   # (kept feature name, dropped names) -> [kept, dropped, entities]
    for entity, features in owners.items():
        kept = features[-1]
        if entity not in FACES_3D:   # an object outline: loads add up there, a held value replaces everything
            kept = next((feature for feature in reversed(features) if holds(feature)), None)
        dropped = [] if kept is None else [
            feature for feature in features if feature is not kept and not (
                feature.type == kept.type and feature.params == kept.params
                and (not type_info.feature_type(kept.type).params or (holds is not None and holds(kept))))]
        if dropped:
            key = (kept.name, tuple(feature.name for feature in dropped))
            places.setdefault(key, [kept, dropped, []])[2].append(entity)
    issues = []
    for kept, dropped, entities in places.values():
        where = ', '.join(f"{'outer face' if entity in FACES_3D else 'the outline of'} {entity}"
                          for entity in sorted(entities))
        lost = ', '.join(f"'{feature.name}' ({feature.type})" for feature in dropped)
        cure = next((both[frozenset((feature.type, kept.type))] for feature in dropped
                     if both and frozenset((feature.type, kept.type)) in both), None)
        issues.append(refusal_issue(
            vctx.spec, path, f"{lost} and '{kept.name}' ({kept.type}) set the condition of {where}, which takes "
                             f"one: {lost} would be dropped there. Select different places or disable all but one"
                             + (f'. For both: {cure}' if cure else ''),
            f"only '{kept.name}' acts on {where}"))
    return issues


def held_face_issues(vctx, physics_spec, holding_types, acting_types, what, same=None):
    """Warning per enabled feature of acting_types (a load, flux, impedance, spring) on an outer face that a feature of
    holding_types holds: the held value takes it up, so it does nothing. what: the held quantity ('the displacement');
    same(holder, acting) False: the two act on different unknowns. Where the later feature replaces the earlier one:
    face_conflicts; a port, whose results would be wrong rather than idle, is refused by its own physics."""
    holders = [(feature, set(entities) & set(FACES_3D))
               for feature, entities in enabled_feature_entities(vctx, physics_spec, holding_types)]
    issues = []
    for feature, entities in enabled_feature_entities(vctx, physics_spec, acting_types):
        for holder, faces in holders:
            shared = sorted(faces & set(entities))
            if shared and (same is None or same(holder, feature)):
                issues.append(Issue('warning', feature_path(physics_spec, feature),
                                    f"{feature.type} '{feature.name}' does nothing on {', '.join(shared)}: "
                                    f"{holder.type} '{holder.name}' holds {what} there. Keep one of the two on a face"))
    return issues


def mirror_face_issues(vctx, physics_spec, boundary_feature_types, path, consequence, severity='warning',
                       faces=None):
    """One issue per enabled boundary feature of physics_spec setting a face that is a model mirror plane (core.mirror
    mirror_faces, or the given `faces`: a physics' bc_<face> symmetric / antisymmetric, a mirror feature of another
    physics): only the default zero-flux face there is the even mirror image of the unfolded model; consequence = the
    type's sentence on what the feature models instead."""
    faces = mirror_faces(vctx.spec) if faces is None else faces
    issues = []
    for feature, entities in enabled_feature_entities(vctx, physics_spec, boundary_feature_types) if faces else ():
        on_plane = [face for face in faces if face in entities]
        if on_plane:
            issues.append(Issue(severity, feature_path(physics_spec, feature),
                                f"{', '.join(on_plane)} lies on a mirror plane of the model, where the mirrored (unfolded) "
                                f"model needs this physics' default (natural, zero-flux) face there (no boundary feature): {consequence}"))
    return issues


def own_mirror_face_conflicts(vctx, physics_spec, face_feature_types, own_mirrors):
    """Error per enabled face feature (of the given types) of physics_spec on one of its own mirror-feature faces
    (`own_mirrors`: core.mirror.feature_mirror_faces of that physics): the mirror plane and a face condition cannot
    both hold. Callers pass mirror_face_issues the model mirror faces without their own (those are reported here)."""
    if not own_mirrors:
        return []
    issues = []
    for feature, entities in enabled_feature_entities(vctx, physics_spec, face_feature_types):
        on_plane = [face for face in own_mirrors if face in entities]
        if on_plane:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{', '.join(on_plane)} is a mirror (symmetry) face of '{physics_spec.name}', so "
                                f'this {feature.type} feature cannot act there: remove it from the face, or remove '
                                'the face from the symmetry feature (a full model across it)'))
    return issues


def mirror_feature_issues(vctx, physics_spec, feature_spec, settings_params, axis_rule=True):
    """Rules of a core.mirror.MIRROR_FEATURES face feature (heat, potential, ... symmetry): a Cartesian domain (or 1D
    slab), never the x_lo rotation axis or the x_hi cylinder of geometry 'axisymmetric' (settings_params: the type's settings, read through
    vctx.values), and every other physics of the model with mirror bc settings (EM bc_<face> symmetric /
    antisymmetric) mirrors the face itself (else its fields unfold and its integrals double with a sign it never
    solved). Parity sectors of a type without features of both signs are refused by study validation. axis_rule
    False: the type's own axis rule already refuses a face feature on the axisymmetric x_lo (magnetic)."""
    path = feature_path(physics_spec, feature_spec)
    try:
        faces = [name for name in expand_entities(vctx.spec, feature_spec.selection) if name in FACES_3D]
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []
    issues = []
    domain_map = vctx.domain_map
    if domain_map is not None and domain_map.mapped and not (domain_map.line and domain_map.kind == 'cartesian'):
        issues.append(Issue('error', path, f'a {feature_spec.type} face needs a Cartesian domain (a 1D slab too), not the '
                                           f'{vctx.domain_map.grid_text} grid (the unfolding mirrors the window, not '
                                           'the drawn sector): remove the feature'))
    if axis_rule and 'x_lo' in faces and not vctx.spec.is_3d and is_axisymmetric(vctx.values(settings_params,
                                                                                physics_spec.settings)):
        unfold = (' Unfold mirror planes (Results.field(unfold=True)) shows the r < 0 side of the axisymmetric '
                  'field without it' if physics_spec.type in AXIS_UNFOLD_TYPES else '')
        issues.append(Issue('error', path, "x_lo is the rotation axis (r = 0) of geometry 'axisymmetric', not a mirror "
                                           'plane: the ring weights already count the whole revolution (a mirror '
                                           'would double integrals reaching it), and the axis condition holds by '
                                           f'construction. Remove x_lo from the selection.{unfold}'))
    if 'x_hi' in faces and not vctx.spec.is_3d and is_axisymmetric(vctx.values(settings_params,
                                                                                physics_spec.settings)):
        issues.append(Issue('error', path, "x_hi is the cylinder r = r_max of geometry 'axisymmetric', which has no "
                                           'mirror image in a body of revolution (the ring weights and 1 / r terms are '
                                           'not symmetric about it): remove x_hi from the selection'))
    for other, other_type in known_physics(vctx.spec, vctx.registry):
        if other.name == physics_spec.name:
            continue
        bc_params = {param.name for param in other_type.settings
                     if param.name.startswith('bc_') and set(MIRROR_SIGNS) <= set(param.choices or ())}
        # EM types whose faces have no mirror choices (em_fdfd_bor / em_fdtd_bor walls): only a pec / pmc wall on
        # the plane is a mirror of their fields
        wall_params = {param.name for param in other_type.settings
                       if other_type.family == 'em' and param.name.startswith('bc_')
                       and not set(MIRROR_SIGNS) & set(param.choices or ())}
        mirrored_faces = [face for face in faces if f'bc_{face}' in bc_params]
        walled_faces = [face for face in faces if f'bc_{face}' in wall_params]
        if not mirrored_faces and not walled_faces:
            continue
        other_values = vctx.values(other_type.settings, other.settings)
        if not other_values:   # reported at that physics
            continue
        for face in walled_faces:
            value = other_values.get(f'bc_{face}')
            if value not in ('pec', 'pmc'):
                issues.append(refusal_issue(
                    vctx.spec, path, f"{face} is a model mirror plane through this {feature_spec.type} face, but "
                                     f"'{other.name}' ({other.type}) sets bc_{face} = {value!r}, which is no mirror "
                                     'of its fields: set it to pec or pmc (the wall of the mirror parity) or remove '
                                     'the face from this feature', _unmirrored_consequence(other.name)))
        for face in mirrored_faces:
            value = other_values.get(f'bc_{face}')
            if value not in MIRROR_SIGNS:
                issues.append(refusal_issue(
                    vctx.spec, path, f"{face} is a model mirror plane through this {feature_spec.type} face, but "
                                     f"'{other.name}' sets bc_{face} = {value!r}: its fields would unfold (and its "
                                     'integrals reaching the face double) as a mirror it does not solve. Set its '
                                     f'bc_{face} to symmetric or antisymmetric, or remove the face from this feature',
                    _unmirrored_consequence(other.name)))
    return issues


def _unmirrored_consequence(name) -> str:
    return (f"'{name}' is solved with the condition it sets, but its unfolded fields and its totals reaching the face "
            '(x 2) count a mirror image it does not have, and so do the sources it hands to other physics')


def held_object_conflicts(vctx, physics_spec, held_types, perimeter_types, path):
    """Issue per pair of enabled features, at least one of held_types, whose objects may share cells: a refusal
    (refusal_issue) for two held features that name the same object, else a warning: 'all', or (two held features)
    shapes that overlap (shape_contact: the later one is drawn over the earlier one). Held cells ignore
    perimeter_types."""
    from .shape_contact import contact_of
    regions = []   # (feature, object names, selects 'all')
    for feature, entities in enabled_feature_entities(vctx, physics_spec, held_types | perimeter_types):
        object_names = [name for name in entities if name in vctx.shapes]
        selects_all = 'all' in entities
        if object_names or selects_all:
            regions.append((feature, set(object_names), selects_all))
    issues = []
    for index, (first, first_names, first_all) in enumerate(regions):
        for second, second_names, second_all in regions[index + 1:]:
            first_held, second_held = first.type in held_types, second.type in held_types
            if not (first_held or second_held):
                continue
            shared_names = first_names & second_names
            if shared_names:
                reason = f"both select {', '.join(sorted(shared_names))}"
            elif first_all or second_all:
                reason = "one selects 'all'"
            else:
                met = contact_of(vctx, first_names, second_names) if first_held and second_held else None
                if met is None or met.kind == 'touch':
                    continue
                reason = met.text
            if first_held and second_held:
                consequence = f"the later one ('{second.name}') holds the shared cells"
                if shared_names and (first.type, first.params) != (second.type, second.params):
                    issues.append(refusal_issue(
                        vctx.spec, path, f"'{first.name}' ({first.type}) and '{second.name}' ({second.type}) both hold "
                                         f"{', '.join(sorted(shared_names))}, which takes one value: "
                                         f"'{first.name}' would be dropped there. Select different objects or disable "
                                         'one of the two', consequence))
                    continue
            else:
                held, other = (first, second) if first_held else (second, first)
                consequence = f"cells held by '{held.name}' leave the solve, so '{other.name}' does nothing there"
            issues.append(Issue('warning', path,
                                f"features '{first.name}' and '{second.name}' may overlap ({reason}); {consequence}"))
    return issues


def study_duration(vctx):
    """Resolved study 'duration' [s], or None when the study has none or it does not resolve."""
    try:
        study_type = vctx.registry.study_type(vctx.spec.study.type)
    except KeyError:
        return None
    if not any(param.name == 'duration' for param in study_type.params):
        return None
    values = vctx.values(study_type.params, vctx.spec.study.settings)
    return None if values is None else values.get('duration')


RANGE_PARAM = 'frequency_range'                            # study setting (model.resonance_window)
START_STOP, AROUND_RESONANCE = 'start_stop', 'resonance'


def around_resonance(values) -> bool:
    """The study's resolved settings ask for a window around a resonance (its range is known only in the run)."""
    return values.get(RANGE_PARAM, START_STOP) == AROUND_RESONANCE


def study_frequencies(values, ascending=False) -> list:
    """Frequencies [Hz] of a frequency sweep study's resolved settings, in solve order: the explicit list (sorted with
    ascending), else n_frequencies from frequency_start to frequency_stop, linear or (log_spacing) geometric; 1 = the
    arithmetic / geometric mean. [] for a window around a resonance (ResonanceWindow.values types its range in). The
    one spacing rule (frequency_response / thermal_noise, physics PML references)."""
    if around_resonance(values):
        return []
    if values['frequencies']:
        frequencies = [float(frequency) for frequency in values['frequencies']]
        return sorted(frequencies) if ascending else frequencies
    start, stop, count = values['frequency_start'], values['frequency_stop'], values['n_frequencies']
    if count == 1:
        return [math.sqrt(start * stop) if values['log_spacing'] else 0.5 * (start + stop)]
    spaced = np.geomspace(start, stop, count) if values['log_spacing'] else np.linspace(start, stop, count)
    return [float(frequency) for frequency in spaced]


def frequency_response_values(spec, registry, parameters):
    """Resolved settings of the model's frequency_response study; None for another study or settings that do not
    resolve (validate reports them)."""
    study = spec.study
    if study.type != FREQUENCY_RESPONSE_STUDY:
        return None
    try:
        return resolve_values(registry.study_type(study.type).params, study.settings or {}, parameters)
    except (KeyError, ValueError, TypeError):
        return None


def study_frequency_band(spec, registry, parameters):
    """(lowest, highest) frequency [Hz] of a frequency_response study (study_frequencies of
    frequency_response_values), None for another study, a window around a resonance or values that do not resolve."""
    values = frequency_response_values(spec, registry, parameters)
    if values is None:
        return None
    frequencies = study_frequencies(values)
    return (min(frequencies), max(frequencies)) if frequencies else None


def wavelength_range_issues(values, path):
    """[] or the one error for a wavelength_start / wavelength_stop range that does not increase (equal ends only
    with n_wavelengths = 1)."""
    start, stop, count = values['wavelength_start'], values['wavelength_stop'], values['n_wavelengths']
    if stop > start or (count == 1 and stop == start):
        return []
    if count == 1:
        return [Issue('error', path, f'wavelength_stop ({stop:.6g} m) must be >= wavelength_start ({start:.6g} m)')]
    return [Issue('error', path, f'wavelength_stop ({stop:.6g} m) must be > wavelength_start ({start:.6g} m) for '
                                 f'n_wavelengths = {count}; swap them, or set n_wavelengths = 1 for one wavelength')]


def point_cells(ctx, feature_spec, selection):
    """Full-grid cells (ix, iy) of the selected point objects (3D models: (ix, iy, iz) at the point's height);
    ValueError for a point outside the physical domain."""
    cells = []
    for name in selection.objects:
        position = ctx.point(name) + ((ctx.height(name),) if ctx.dimensions == 3 else ())
        ctx.domain.validate_physical_pos(*position, f"feature '{feature_spec.name}' point '{name}'")
        cells.append(ctx.domain.pos_to_cell(*position))
    return cells


def cg_iteration_issues(vctx, solver_values, path, all_cell_sink=False):
    """[] or one warning for an explicit pcg max_iterations below the cold-start estimate of the meshed window
    (skipped with a volumetric sink on every cell, which bounds the condition number)."""
    max_iterations = (solver_values or {}).get('max_iterations')
    mesh = vctx.mesh
    if not max_iterations or mesh is None or all_cell_sink or mesh.kind != TENSOR_MESH:   # triangles: no cell axes
        return []
    longest_window_axis = max(mesh.window_axis_cells)
    cold_start_iterations = CG_ITERATIONS_PER_AXIS_CELL * longest_window_axis
    if max_iterations >= cold_start_iterations:
        return []
    return [Issue('warning', path,
                  f'max_iterations {max_iterations} is below the ~{cold_start_iterations} Jacobi-PCG iterations a '
                  f'cold-start solve needs on this window ({longest_window_axis} cells along its longest axis): solves '
                  'may stop unconverged and keep a biased result; use 0 (auto = '
                  f'{auto_max_iterations(longest_window_axis)}) or at least {cold_start_iterations}')]


# sparse_direct back_end values of the SPD 'linear' roles (below, and solid_mechanics' own
# physics.mechanics.definition.SOLID_LINEAR_ROLE), whose direct solves go through DiffusionDirectSolver (host
# SuperLU, the real cuDSS Cholesky of the opt-in cuDSS back ends or the host MUMPS / PARDISO Cholesky of the opt-in
# host direct ones, solvers.host_direct; never cusolver_qr)
DIFFUSION_DIRECT_BACK_ENDS = ('auto', 'scipy_splu', 'cudss', 'cudss_mixed') + HOST_DIRECT_BACK_ENDS
# The 'linear' SolverRole of solid_mechanics_3d: pcg single / double / 'mixed' (float32 inner CG on float32 copies of
# the matrix-free brick operator and its block inverses); Automatic on the gpu backend (tensor mesh)
# = pcg mixed (the float64 brick product runs at the FP64 rate of consumer cards, slower than a 10-thread
# CPU; mixed reached the same 1e-12 answer 17x faster at 2e5 nodes; a pcg node setting no precision takes it too,
# schema.with_node_precision); on a tetrahedron mesh (FEM) Automatic =
# sparse_direct, one host SuperLU per assembly through DiffusionDirectSolver (a new sparse_direct back end belongs in
# DIFFUSION_DIRECT_BACK_ENDS); back_end 'auto' = cudss_mixed there on the gpu backend (B1a: the 3D factor dominates and
# double runs ~12x the mixed factor time; a failing float32 factor is rejected early and remembered per pattern, H4).
# preconditioner 'multigrid' (any precision, mixed included): the geometric V-cycle of physics.mechanics.multigrid3d on
# the brick operator, opt-in until void / bilayer / graded cases pass with it; on tetrahedra a pcg node runs static
# states only, with 'multigrid' and 'double' (solvers.elastic_multigrid; physics.mechanics.definition_iterative_solid)
CG_ELASTIC_3D_LINEAR_ROLE = SolverRole('spd', 'pcg', precisions=('single', 'double', 'mixed'),
                                       setting_choices={'preconditioner': ('jacobi', 'multigrid'),
                                                        'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                       mixed_preconditioners=('jacobi', 'multigrid'),
                                       backend_defaults={'gpu': ('pcg', {'precision': 'mixed'})},
                                       grid_defaults={TETRAHEDRON_MESH: ('sparse_direct', {})},
                                       auto_back_ends={TETRAHEDRON_MESH: 'cudss_mixed'})
# ... of the DiffusionSystem types (heat, electric_currents, electrostatics, magnetostatics): an assembled scalar CSR,
# so a pcg node may also run 'mixed' or the multigrid preconditioner (2D solid mechanics: block Jacobi only); Automatic
# on the gpu backend: pcg with multigrid (with solver_defaults.precision 'mixed'
# schema.resolved_solvers falls back to jacobi); on the cpu backend: host SuperLU in 2D (a 2D direct
# solve beats Jacobi-PCG on a CPU up to ~1e6 cells; 700 x 700: 4.2 s for a factor + 20 steps vs 7.1 s multigrid PCG),
# but pcg with multigrid on a 3D tensor mesh on both backends (grid 'tensor_3d': SuperLU fill ~ n^(4/3); 60^3 cells:
# 38.6 s for one SuperLU solve vs 1.0 s multigrid PCG); in a 1D model (grid 'line', symmetry 2.20) on both backends:
# the banded host Cholesky; on a triangle / tetrahedron mesh (FEM) on both backends: sparse_direct (host
# SuperLU; a pcg node is opt-in there; back_end 'auto' = cudss on the gpu backend, B1a: double, since magnetostatics'
# mu_r makes cond(E) pass the float32 limit and one factor serves few solves). A time_dependent study on a 2D tensor
# mesh: sparse_direct on both backends (study_defaults; heat_2d spent 5.0 of 5.6 s in 1000 multigrid
# PCG solves, while a fixed dt keeps one factor, DiffusionSystem.refresh_capacity), back_end 'auto' = cudss on the gpu;
# steady studies and 3D stay multigrid
CG_DIFFUSION_LINEAR_ROLE = SolverRole('spd', 'pcg', default_settings={'preconditioner': 'multigrid'},
                                      precisions=('single', 'double', 'mixed'),
                                      setting_choices={'back_end': DIFFUSION_DIRECT_BACK_ENDS},
                                      backend_defaults={'cpu': ('sparse_direct', {})},
                                      grid_defaults={'line': ('banded', {}),
                                                     'tensor_3d': ('pcg', {'preconditioner': 'multigrid'}),
                                                     TRIANGLE_MESH: ('sparse_direct', {}),
                                                     TETRAHEDRON_MESH: ('sparse_direct', {})},
                                      study_defaults={(TIME_DEPENDENT_STUDY, TENSOR_MESH): ('sparse_direct', {})},
                                      auto_back_ends={TENSOR_MESH: 'cudss', TRIANGLE_MESH: 'cudss',
                                                      TETRAHEDRON_MESH: 'cudss'})


def _linear_dtype_name(solvers) -> str:
    """dtype name ('float64' / 'float32') of the resolved 'linear' solver in {role: ResolvedSolver} (or None);
    'float64' (the pcg default) when it does not resolve."""
    resolved = (solvers or {}).get('linear')
    if resolved is None:
        return 'float64'
    return SOLVER_DTYPE_NAMES[resolved_precision(resolved.solver_type, resolved.values)]


def linear_solver_precision(context):
    """dtype name ('float64' / 'float32') of the physics' resolved 'linear' solver (memory estimators: MemoryContext
    solvers)."""
    return _linear_dtype_name(context.solvers)


def linear_solver_mixed(context) -> bool:
    """Whether the physics' resolved 'linear' solver runs mixed precision (its estimator adds the float32 copies)."""
    resolved = context.solvers.get('linear')
    return resolved is not None and resolved_precision(resolved.solver_type, resolved.values) == 'mixed'


def linear_solver_direct(context) -> str:
    """Back end name (truthy) when the physics' resolved 'linear' solver is sparse_direct with a host factor, else ''
    (the cpu Automatic of the diffusion types: 'scipy_splu', its estimator adds the host SuperLU factor; a host direct
    name, `host_direct_back_end`: the MUMPS / PARDISO factor; a cuDSS back end's device factor lies outside the cupy
    pool: an external item, direct_estimates.factor_device_bytes). The cpu 'auto' stays 'auto': the run decides it by
    the size of its operator, so an estimator does too (sized_direct). Callers use it as a bool or pass it on as
    direct=."""
    resolved = context.solvers.get('linear')
    if resolved is None or resolved.solver_type.name != 'sparse_direct' or linear_solver_cudss(context.solvers):
        return ''
    if resolved.values.get('back_end') == 'auto' and solver_backend(context.spec) == 'cpu':
        return 'auto'
    return resolved_back_end(context.solvers) or 'scipy_splu'


def window_factor_entries(context, mesh):
    """factor_entries of core.memory_estimate.diffusion_system_estimate: the counted nested dissection of the window
    cells (core.factor_count.box_dissection_entries), None without a sparse_direct host 'linear' solver."""
    if not linear_solver_direct(context):
        return None
    from ..core.factor_count import box_dissection_entries
    return box_dissection_entries(mesh.window_axis_cells)


def linear_back_end_at(context, unknowns):
    """The back end the 'linear' sparse_direct solver of a MemoryContext runs an operator of `unknowns` rows on (an
    'auto' as the run decides it: sparse_direct.expected_back_end); None without a back_end setting."""
    from ..solvers.sparse_direct import expected_back_end   # numpy only at module level
    resolved = (context.solvers or {}).get('linear')
    if resolved is None or resolved.values.get('back_end') is None:
        return None
    return expected_back_end(resolved.values, solver_backend(context.spec), int(unknowns))


def linear_host_direct_at(context, unknowns):
    """linear_back_end_at when it is a MUMPS / PARDISO back end (HOST_DIRECT_BACK_ENDS), else None."""
    name = linear_back_end_at(context, unknowns)
    return name if name in HOST_DIRECT_BACK_ENDS else None


def host_direct_back_end(solvers, role='linear'):
    """The host direct back end (solvers.host_direct.HOST_DIRECT_BACK_ENDS: MUMPS / PARDISO, + _mixed) the resolved
    `role` solver ({role: ResolvedSolver} of MemoryContext / ValidationContext, or None) uses: its sparse_direct
    back_end, for role 'eigen' its arpack_shift_invert factorization; None for any other solver or value."""
    resolved = (solvers or {}).get(role)
    if resolved is None:
        return None
    name = resolved.values.get('factorization' if role == 'eigen' else 'back_end')
    return name if name in HOST_DIRECT_BACK_ENDS else None


def linear_solver_cudss(solvers) -> bool:
    """Whether the resolved 'linear' solver ({role: ResolvedSolver} of MemoryContext / ValidationContext, or None) is
    sparse_direct on a cuDSS back end (cudss / cudss_mixed)."""
    from ..solvers.sparse_direct import CUDSS_BACK_ENDS   # numpy only at module level
    resolved = (solvers or {}).get('linear')
    return (resolved is not None and resolved.solver_type.name == 'sparse_direct'
            and resolved.values.get('back_end') in CUDSS_BACK_ENDS)


def linear_solver_multigrid(context) -> bool:
    """Whether the physics' resolved 'linear' solver uses the multigrid preconditioner (its estimator adds the
    hierarchy)."""
    resolved = context.solvers.get('linear')
    return resolved is not None and resolved.values.get('preconditioner') == 'multigrid'


def coupling_target(context) -> bool:
    """Whether an enabled coupling writes into the physics (run-time recipes of re-solve-on-change physics: a pure
    coupling source solves once)."""
    return any(coupling.enabled and coupling.target == context.name for coupling in context.spec.couplings)


def optimization_evaluations(context) -> tuple:
    """(count, kind, limit) of the design solves of an optimization study (run-time recipes): about one evaluation per
    L-BFGS-B iteration + the initial design of each start, and the best start solved again after several ('guess'), at
    most the study's 'evaluations' count (maxfun per stage), each solving its 'scenarios' designs (robust runs: 3)."""
    limit = float(context.count('evaluations', 1))
    scenarios = float(context.count('scenarios', 1))
    starts = float(context.count('starts', 1))
    firsts = starts + 1.0 if starts > 1.0 else 1.0
    return min(float(context.count('iterations', 1)) + firsts, limit) * scenarios, 'guess', limit * scenarios


def dynamic_material_values(spec, registry, property_names=None):
    """(material, property name) of every spec material value (of property_names; None: any) that references a
    physics state field or time t: the builder makes each a DynamicMaterialUpdate (builder._is_dynamic), re-written
    during the run. The one CPU rule for "is this property dynamic" (estimates, validate, refactorisation choices)."""
    state_names = frozenset(state_field_names(spec, registry)) | TIME_NAMES
    for material in spec.materials:
        if not isinstance(material.properties, dict):
            continue
        for name, value in material.properties.items():
            if not isinstance(value, str) or (property_names is not None and name not in property_names):
                continue
            try:
                if not referenced_names(value).isdisjoint(state_names):
                    yield material, name
            except ExpressionError:   # reported by validate
                continue


def material_follows_state(context, property_names) -> bool:
    """Whether a spec material sets one of property_names to an expression of a physics state field or time t (a
    DynamicMaterialUpdate re-writes it during the run), or an enabled coupling into the physics rewrites its material
    arrays during the run (CouplingType.rewrites_materials: the Curie law)."""
    if next(dynamic_material_values(context.spec, context.registry, property_names), None) is not None:
        return True
    name = context.physics_spec.name
    for coupling in context.spec.couplings:
        if coupling.enabled and coupling.target == name:
            try:
                if context.registry.coupling_type(coupling.type).rewrites_materials:
                    return True
            except KeyError:   # an unknown coupling type: reported by validate
                continue
    return False


def reused_sweep(spec):
    """The reuse_build SweepSpec / ParameterStudySpec of a whole-sweep spec or of one value's build
    (StudySpec.reused_sweep: the build sees only the value spec), else None."""
    study = spec.study
    sweep = study.sweep if study.sweep is not None else study.parameter_study
    if sweep is None:
        sweep = getattr(study, 'reused_sweep', None)
    return sweep if sweep is not None and sweep.reuse_build is True else None


BLOCH_K_SETTINGS = frozenset({'bloch_kx', 'bloch_ky', 'bloch_kz'})


def static_state_kept(context) -> bool:
    """Time estimate of a later value of a reused sweep that changes the Bloch wave vector only: solids and films keep
    their static state and assembled matrices (mechanics sweep_state, MembraneFEMPhysics.set_bloch_k)."""
    if not (context.continues_previous and context.live_parameters):
        return False
    from .sweep_reuse import reaches_only   # reused sweeps only
    return reaches_only(context.spec, context.registry, context.live_parameters, BLOCH_K_SETTINGS)


def bloch_memory_settings(settings_values, context) -> dict:
    """settings_values of a memory estimate: a reused sweep of the Bloch wave vector is built (and its memory checked)
    at its first k alone, and k = 0 has a real pencil: a moving bloch_k that is 0 there counts as one that is not."""
    if reused_sweep(context.spec) is None:
        return settings_values
    raw = context.physics_spec.settings
    moving = {name: 1.0 for name in BLOCH_K_SETTINGS   # any value != 0: the estimates read only that
              if settings_values.get(f'periodic_{name[-1]}') and not settings_values.get(name)
              and isinstance(raw.get(name), str) and referenced_names(raw[name])}
    return {**settings_values, **moving}


def material_follows_sweep(context, property_names) -> bool:
    """Whether a reused sweep build (SweepSpec.reuse_build) repaints one of property_names per sweep value: a spec
    material sets it to an expression of the swept parameter (or one depending on it), so the run re-assembles the
    operator and sets its solver up again (memory estimates: their run re-assembly / re-setup phases)."""
    sweep = reused_sweep(context.spec)
    if sweep is None:
        return False
    from .sweep_reuse import live_parameter_names, value_names
    live = live_parameter_names(context.spec, *sweep.varied_names())
    return any(name in property_names and not value_names(value).isdisjoint(live)
               for material in context.spec.materials if isinstance(material.properties, dict)
               for name, value in material.properties.items())


def resolved_stepper_precision(solvers) -> str:
    """Precision of the resolved 'stepper' solver ({role: ResolvedSolver} of MemoryContext / ValidationContext, or
    None), 'single' without one."""
    resolved = (solvers or {}).get('stepper')
    return 'single' if resolved is None else resolved_precision(resolved.solver_type, resolved.values)


def validated_linear_precision(vctx, physics_spec):
    """linear_solver_precision at validation (ValidationContext.solvers; 'float64' when they do not resolve)."""
    return _linear_dtype_name(vctx.solvers(physics_spec))


def cg_solver_issues(vctx, physics_spec, path, all_cell_sink=False):
    """Iteration-limit warning of the physics' assigned pcg 'linear' node (Automatic = pcg defaults: none; the node's
    precision warning is at the node: pcg SolverType validate); the host SuperLU size rule of a sparse_direct one that
    runs SuperLU (superlu_sized)."""
    solvers = vctx.solvers(physics_spec)
    resolved = (solvers or {}).get('linear')
    if resolved is not None and resolved.solver_type.name == 'sparse_direct':
        role = vctx.registry.physics_type(physics_spec.type).solver_roles.get('linear')
        components = role.direct_components if role is not None else 1
        return _direct_diffusion_size_issues(vctx, physics_spec, path, components)
    if resolved is None or resolved.node is None or resolved.solver_type.name != 'pcg':
        return []
    return [Issue(issue.level, issue.path, f"linear solver '{resolved.node}': {issue.message}")
            for issue in cg_iteration_issues(vctx, resolved.values, path, all_cell_sink=all_cell_sink)]


# coefficient contrast from which a 'single' (float32) CG answer drifts: magnetostatics with iron at mu_dc 100 came out
# ~8 % off (measured); single_precision_contrast_issues warns from here
SINGLE_PRECISION_CONTRAST = 100.0


def single_precision_contrast_issues(vctx, physics_spec, path, property_names, label):
    """Warning when the physics' resolved 'linear' solver runs 'single' and the constant property_names of the selected
    materials span max / min >= SINGLE_PRECISION_CONTRAST, unset cells counting 1 (expression values are skipped)."""
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is None or resolved_precision(resolved.solver_type, resolved.values) != 'single':
        return []
    values = [1.0]
    for _, properties, _ in selected_material_data(vctx.spec):
        for name in property_names:
            value = plain_number(properties.get(name), vctx.parameters)
            if value is not None and value > 0.0:
                values.append(value)
    contrast = max(values) / min(values)
    if contrast < SINGLE_PRECISION_CONTRAST:
        return []
    solver = (f"linear solver '{resolved.node}'" if resolved.node is not None
              else "the Automatic linear solver (solver_defaults.precision 'single')")
    return [Issue('warning', path, f'{solver} runs single precision on a {label} contrast of {contrast:.3g} (>= '
                                   f'{SINGLE_PRECISION_CONTRAST:g}): float32 CG stops at a biased answer there (mu_dc '
                                   "100 iron: ~8 % error); use precision 'double' or 'mixed'")]


def direct_unknowns(mesh, components=1) -> int:
    """Unknowns of a direct 'linear' operator on a MeshEstimate (SolverRole.direct_components): element meshes
    components x (nodes + edges) (P2, an upper figure for P1); tensor meshes the window cells (components 1, cell-centred)
    or components x the window nodes (2D solid Q1)."""
    if mesh.kind in FREE_MESH_KINDS:
        return components * (int(mesh.n_nodes) + int(mesh.n_edges))
    if components == 1:
        return math.prod(mesh.window_axis_cells)
    return components * math.prod(count + 1 for count in mesh.window_axis_cells)


def superlu_sized(vctx, physics_spec, unknowns, role='linear', symmetric=True) -> bool:
    """Whether a SuperLU size rule (direct_estimates, the physics' own) holds for the factor of `unknowns` rows of the
    resolved `role` solver ('linear' / 'eigen'; also without one): not where it runs on cuDSS, MUMPS or PARDISO, which
    judge their own estimate (direct_estimates.SELF_GUARDED_BACK_ENDS). An 'auto' counts as the back end the run
    decides at this size (symmetric: of the eigen operator, as in eigen_factorization)."""
    from ..solvers.direct_estimates import SELF_GUARDED_BACK_ENDS   # numpy only at module level
    from ..solvers.sparse_direct import expected_back_end
    solvers = vctx.solvers(physics_spec) or {}
    if role == 'eigen':
        return eigen_factorization(solvers, unknowns, symmetric) not in SELF_GUARDED_BACK_ENDS
    resolved = solvers.get(role)
    if resolved is None or 'back_end' not in resolved.values:
        return True
    return (expected_back_end(resolved.values, solver_backend(vctx.spec), unknowns)
            not in SELF_GUARDED_BACK_ENDS)


def superlu_size_issues(vctx, physics_spec, issue, unknowns, path, role='linear', symmetric=True) -> list:
    """[Issue at path] of a SuperLU size rule's `issue` ((level, text) or None), [] where superlu_sized is False."""
    if issue is None or not superlu_sized(vctx, physics_spec, unknowns, role, symmetric):
        return []
    return [Issue(issue[0], path, issue[1])]


def _direct_diffusion_size_issues(vctx, physics_spec, path, components=1):
    """[] or the direct_estimates.diffusion_size_issue of direct_unknowns on the physics' mesh (3D: its voxels) as an
    Issue at path (superlu_size_issues)."""
    from ..solvers.direct_estimates import diffusion_size_issue   # numpy only at module level
    mesh = vctx.mesh
    if mesh is None:
        return []
    label = None if components == 1 else f'unknowns ({components} per node)'
    unknowns = direct_unknowns(mesh, components)
    issue = diffusion_size_issue(unknowns, dimensions=3 if vctx.spec.is_3d else 2, unknowns_label=label)
    return superlu_size_issues(vctx, physics_spec, issue, unknowns, path)


# ---- direct / eigen / stepper solver roles (solvers.sparse_direct, arpack_shift_invert, explicit_kernels) ----
# The host direct back ends (solvers.host_direct: MUMPS / PARDISO; 'auto' takes one by size on the cpu) join every role
# whose consumers hold a generic factor (solve / solve_host, transposed solves, recycling, inertia: all supported);
# tuples derive from host_direct.HOST_DIRECT_* only, so dropping a value there needs no edit here.
# 'linear' of magnetic_fields_ac: host SuperLU, MUMPS / PARDISO or a cuDSS LDL^T of the complex symmetric bordered system
# (circuit.RecycledFactor, plan reused across operator changes); back_end 'auto' = cudss on triangles on the gpu
# backend (B1a: double, mu contrasts and circuit rows make complex64 doubtful, so no mixed back end; 1.7e5 P2 unknowns
# took 7 s per SuperLU factor)
MAGNETIC_AC_DIRECT_BACK_ENDS = ('auto', 'scipy_splu', 'cudss') + HOST_DIRECT_DOUBLE_BACK_ENDS
MAGNETIC_AC_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                     setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                     auto_back_ends={TRIANGLE_MESH: 'cudss'})
# ... of em_fdfd_ez / _hz: also a line_block node (Automatic stays sparse_direct) and the
# opt-in cuDSS back ends (tensor: LDL^T of the symmetrised D A, plan reused across wavelengths and material changes;
# triangles: LDL^T of the FEM pencil; physics/em sub file FDFD) and the host direct ones (the same LDL^T on the host);
# back_end 'auto' = cudss on the gpu backend (B1a: double, one factor serves many source / port / adjoint solves and
# mixed solves run ~2x slower)
FDFD_DIRECT_BACK_ENDS = ('auto', 'scipy_splu', 'cusolver_qr', 'cudss', 'cudss_mixed') + HOST_DIRECT_BACK_ENDS
FDFD_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double', 'mixed'), opt_in_types=('line_block',),
                              setting_choices={'back_end': FDFD_DIRECT_BACK_ENDS},
                              auto_back_ends={TENSOR_MESH: 'cudss', TRIANGLE_MESH: 'cudss'})
# ... of drift_diffusion, em_fdfd_bor and em_fdfd_conical: the same back ends, double only (cuDSS: drift_diffusion a
# real LU of every Newton Jacobian, BOR an LDL^T of its complex symmetric operator, conical of D A; plan reused while
# the pattern holds; physics/semiconductor and physics/em sub files); back_end 'auto' = cudss on the gpu backend (B1a;
# BOR / conical drive on tensor meshes only, drift_diffusion also on triangles and tetrahedra)
CUDSS_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                               setting_choices={'back_end': FDFD_DIRECT_BACK_ENDS},
                               auto_back_ends={TENSOR_MESH: 'cudss', TRIANGLE_MESH: 'cudss',
                                               TETRAHEDRON_MESH: 'cudss'})
# ... of em_fdfd_nonlinear: the FDFD back ends, but no auto_back_ends: 'auto' stays host SuperLU (each channel keeps
# its factor, recycled by GMRES across picard Kerr / carrier sweeps; ~1e4-unknown strips: a SuperLU solve ~0.2 ms beats
# cuDSS's per-solve overhead and ~15 ms plan per channel). cudss / cudss_mixed are opt-in for large grids (a device
# factor pays from ~1e5 cells, unmeasured): no recycling, so picard Kerr channels refactorise per sweep
DIRECT_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                setting_choices={'back_end': FDFD_DIRECT_BACK_ENDS})
# 'stepper' of the explicit time-stepping engines: em_fdtd_ez / _hz single or double (float64 fields); em_fdtd_3d,
# elastic_waves and laminar_flow single or fp16 field storage
STEPPER_ROLE = SolverRole('general', 'explicit_kernels', precisions=('single', 'double'))
HALF_STORAGE_STEPPER_ROLE = SolverRole('general', 'explicit_kernels', precisions=('single', 'half_storage'))


def eigen_role(studies=(), mixed_factorization=False, auto_factorizations=None, block_eigen=False,
               flat_operator=False):
    """'eigen' SolverRole (arpack_shift_invert by default) used in `studies` (() = every study); block_eigen: a real
    symmetric pencil whose physics also runs the factor-free 'block_eigen' solver (opt-in, precisions double / mixed:
    operator class 'spd'; solid_mechanics_3d on brick meshes); factorization
    cudss_mixed only with mixed_factorization (callers of solve_resonances with a symmetrizer: em_fdfd_3d, em_fdfd,
    em_fdfd_bor, em_fdfd_conical; the real symmetric eigsh_shifted pencils of solid_mechanics (2D) and
    solid_mechanics_3d on tetrahedra, refined to full accuracy; em_modes, whose triangle pencil is Rayleigh-polished:
    its validation refuses tensor meshes); the host direct factorizations (MUMPS / PARDISO) always, their mixed ones
    likewise only with mixed_factorization. auto_factorizations: {grid kind: cuDSS factorization} an 'auto'
    factorization becomes on the gpu with nvmath-python (the runtime falls back to superlu, B1b); other grids: superlu.
    flat_operator: SolverRole's."""
    factorizations = (('auto', 'superlu', 'cudss') + HOST_DIRECT_DOUBLE_BACK_ENDS
                      + ((('cudss_mixed',) + HOST_DIRECT_MIXED_BACK_ENDS) if mixed_factorization else ()))
    return SolverRole('spd' if block_eigen else 'general', 'arpack_shift_invert', studies=tuple(studies),
                      precisions=('double', 'mixed') if block_eigen else ('double',),
                      setting_choices={'factorization': factorizations},
                      auto_back_ends=dict(auto_factorizations or {}),
                      opt_in_types=('block_eigen',) if block_eigen else (),
                      # block_eigen mixed runs the physics' own float32 multigrid (solver_misfit / resolved_solvers
                      # would else refuse it or drop it to jacobi); arpack has no preconditioner setting
                      mixed_preconditioners=('jacobi', 'multigrid') if block_eigen else ('jacobi',),
                      flat_operator=flat_operator)


def resolved_back_end(solvers):
    """Back end (sparse_direct.BACK_ENDS) the resolved 'linear' sparse_direct solver uses on this machine, None
    without one (CPU: MemoryContext.solvers or ValidationContext.solvers)."""
    from ..solvers.sparse_direct import expected_back_end
    resolved = (solvers or {}).get('linear')
    if resolved is None or 'back_end' not in resolved.values:
        return None
    return expected_back_end(resolved.values['back_end'])


def eigen_subspace_size(solvers):
    """subspace_size of the resolved 'eigen' solver (0 = scipy's default; also without one)."""
    resolved = (solvers or {}).get('eigen')
    return 0 if resolved is None else int(resolved.values.get('subspace_size', 0))


def eigen_search_rows(solvers, n_wanted, unknowns, default_basis=0, kind='general') -> int:
    """Vectors of `unknowns` numbers that a search of the resolved 'eigen' solver on a processor factor holds at most
    (block_krylov.search_rows: its basis, with the working vectors of a search that solves several together);
    kind: block_krylov.SEARCH_VECTORS."""
    from ..solvers.block_krylov import search_rows
    from ..solvers.sparse_direct import AUTO_DIMENSIONS_KEY
    resolved = (solvers or {}).get('eigen')
    values = {} if resolved is None else resolved.values
    return search_rows(n_wanted, unknowns, eigen_factorization(solvers, unknowns), int(values.get('subspace_size', 0)),
                       default_basis, int(values.get('block_size', 0)), kind, values.get(AUTO_DIMENSIONS_KEY, 2))


def eigen_factorization(solvers, unknowns=None, symmetric=True):
    """factorization of the resolved 'eigen' solver (arpack_shift_invert.FACTORIZATIONS; 'superlu' also without one).
    With the rows of the shifted operator, and whether it is symmetric (an LDL^T of it or of D A), an 'auto' as the run
    decides it (arpack_shift_invert.expected_factorization): the estimates and size rules of the factor. Without them
    'auto' stays 'auto' (is it a cuDSS factorization?)."""
    resolved = (solvers or {}).get('eigen')
    if resolved is None:
        return 'superlu'
    if unknowns is None:
        return resolved.values.get('factorization', 'superlu')
    from ..solvers.arpack_shift_invert import expected_factorization   # numpy only at module level
    return expected_factorization(resolved.values, unknowns, symmetric)


def eigen_search(spec) -> str:
    """The eigenfrequency study's search setting of a ModelSpec ('nearest' unset, or in any other study)."""
    study = spec.study
    if study.type != EIGENFREQUENCY_STUDY:
        return 'nearest'
    search = (study.settings if isinstance(study.settings, dict) else {}).get('search', 'nearest')
    return search if isinstance(search, str) else 'nearest'


# run-time estimate of a band without a mode density (optics has one, em.definition_common.over_shifts): a band chosen
# to hold a few times n_resonances, searched in half-overlapping trusted windows (B1 march), a guess
_BAND_SLICES = 3
_BAND_SHIFTS_PER_SLICE = 2.0
_BAND_COUNT_FACTORIZATIONS = 2      # inertia counts at the band edges (symmetric pencils)


def search_counts(values, n_resonances) -> dict:
    """The run-time counts (StudyType.time_counts, read by eigen_search_counts) of a vibration study's search setting
    for n_resonances per shift; the memory estimates take its number of shifts."""
    counts = {'eigen_shifts': 1, 'resonances': n_resonances}
    search = values['search']
    if search == 'targets':
        shifts = max(len(values.get('target_frequencies') or ()), 1)
        counts.update(eigen_shifts=shifts, resonances=n_resonances * shifts)
    elif search == 'band':
        bound = int(values['max_resonances'])
        found = min(_BAND_SLICES * n_resonances, bound)
        counts.update(eigen_shifts=int(math.ceil(_BAND_SHIFTS_PER_SLICE * found / n_resonances)),
                      eigen_count_factorizations=_BAND_COUNT_FACTORIZATIONS, eigen_band=1, resonances=found,
                      resonances_limit=bound)
    return counts


def eigen_search_counts(context) -> tuple:
    """(SolverWork kwargs solves / factorizations / factorizations_kind of the 'eigen' role, resonances) from the study
    time counts eigen_shifts / eigen_count_factorizations / eigen_band / resonances (absent: one shift, eigenpairs)."""
    shifts = float(context.count('eigen_shifts', 1) or 1)
    factorizations = shifts + float(context.count('eigen_count_factorizations', 0) or 0)
    kind = 'guess' if context.count('eigen_band') else 'exact'
    resonances = float(context.count('resonances') or context.count('eigenpairs', 1) or 1)
    return {'solves': shifts, 'factorizations': factorizations, 'factorizations_kind': kind}, resonances


def kept_resonance_count(context, each=1.0) -> dict:
    """TimeItem count / count_kind / limit of `each` units of work per kept resonance: at most the resonances asked
    for; a band: a guess below max_resonances."""
    count, limit = each * eigen_search_counts(context)[1], context.count('resonances_limit')
    if limit is None:
        return {'count': count, 'count_kind': 'bounded'}
    return {'count': count, 'count_kind': 'guess', 'limit': each * float(limit)}


# reduced frequency sweeps (fem.reduced_harmonic): complex128 bytes per unknown and basis vector of building the model
# (orthogonalisation twice, one product per pencil term, sketch) and of one V y of a published field; uncalibrated
_REDUCED_BUILD_PASSES = 8
_COMPLEX_BYTES = 16
_REDUCED_SKETCH_BYTES_PER_UNKNOWN = 40   # fem.reduced_harmonic sketch: 8 int32 targets + 8 int8 signs per unknown


# fields a study and its report keep (model.study, Session.field on triangle meshes)
SNAPSHOT_PIXELS = 250_000   # per stored snapshot field
SNAPSHOT_BYTE_LIMIT = 1 << 30   # intermediate snapshots stop above 1 GB (the final state is always stored)
TRIANGLE_FIELD_PIXELS = (65_536, 4_000_000)   # field(): raster pixels, 4 per element within these bounds
# kept point location and P2 sampling operator of a raster; point locator and display triangulation (measured)
_SAMPLING_BYTES_PER_PIXEL, _SAMPLING_BYTES_PER_ELEMENT = 250, 500


def shown_field_items(context, mesh, order, n_states) -> list:
    """Host (label, bytes) items of the fields of one physics on a triangle mesh that a run keeps for its report and
    snapshots: per output field (all, or its StudySpec.stored_fields) the float32 raster, node and element values, once
    for the report and per stored state (n_states; the study keeps SNAPSHOT_BYTE_LIMIT + the last one), and the
    sampling of one raster. context: a MemoryContext; order: of the nodal fields."""
    study, name = context.spec.study, context.physics_spec.name
    stored = sum(str(key).partition('.')[0] == name for key in study.stored_fields)
    if not study.stored_fields:
        stored = sum(info.available_in(study.type) and not info.on_request
                     for info in context.registry.physics_type(context.physics_spec.type).output_fields)
    low, high = TRIANGLE_FIELD_PIXELS
    elements, nodes = int(mesh.n_elements), int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    raster = min(high, max(low, 4 * elements))
    report = stored * 4 * (raster + nodes + elements)   # float32
    state = report if elements <= SNAPSHOT_PIXELS else stored * 4 * (2 * SNAPSHOT_PIXELS + nodes + elements)
    return [('fields of the stored states (float32 rasters, node and element values)',
             min(n_states * state, SNAPSHOT_BYTE_LIMIT + 2 * state)),
            ('fields of the report (float32 rasters, node and element values) and the raster sampling',
             report + (_SAMPLING_BYTES_PER_PIXEL * raster + _SAMPLING_BYTES_PER_ELEMENT * elements if stored else 0))]


def frequency_sweep_counts(context, expansions=None) -> dict:
    """Run-time counts of a frequency_response study for a physics' time recipe (StudyType.time_counts + settings):
    method, points, factorizations (+ _kind), back substitutions solves (+ _kind), field_points (frequencies whose fields
    are built, fem.reduced_outputs.wants_fields: every one with snapshots 'all', else the last, direct sweeps too),
    eigenpairs of the modal basis (0 otherwise) and basis (reduced basis bound, 0 direct). expansions: the most of an
    adaptive sweep when the physics allows fewer than rom_max_points."""
    values = context.study.values or {}
    points = float(context.count('harmonic_points', 1) or 1)
    factorizations = float(context.count('harmonic_factorizations', points) or points)
    method = values.get('sweep_method', 'direct')
    if method == 'adaptive':   # moments + 1 vectors per expansion, the verification one solve
        if expansions is not None:
            factorizations = min(factorizations, expansions + 1.0)
        basis = max(factorizations - 1.0, 1.0) * (int(values.get('rom_moments', 4)) + 1)
        solves, kind, eigenpairs = basis + 1.0, 'bounded', 0
    elif method == 'modal':    # the modes, the static correction per load (up to 3) and the verification
        eigenpairs = int(values.get('modal_count', 20))
        basis, solves, kind = eigenpairs + 3.0, 4.0, 'bounded'
    else:
        basis, solves, kind, eigenpairs = 0.0, points, 'exact', 0
        if _joined_to_a_film(context):
            factorizations, solves, kind = 2.0, 4.0 * points, 'guess'
    fields_all = values.get('snapshots', 'all') == 'all'
    return {'method': method, 'points': points, 'factorizations': factorizations,
            'factorizations_kind': 'bounded' if method == 'adaptive' else 'guess' if kind == 'guess' else 'exact',
            'solves': solves, 'solves_kind': kind,
            'field_points': points if fields_all else 1.0, 'eigenpairs': eigenpairs, 'basis': basis}


def _joined_to_a_film(context) -> bool:
    """The physics is the solid of a film (moves_with_a_film): driven in modes and corrections (superfluid.driven_wall),
    with one factor for each and some back substitutions per frequency."""
    return moves_with_a_film(context, context.physics_spec)


def moves_with_a_film(context, physics_spec) -> bool:
    """The physics is the solid of an enabled CouplingType.joint_modes coupling; context: anything with spec and
    registry."""
    joint = {kind.name for kind in context.registry.coupling_types() if kind.joint_modes}
    return any(coupling.enabled and coupling.type in joint and coupling.source == physics_spec.name
               for coupling in context.spec.couplings)


def reduced_sweep_memory_items(context, unknowns, csr_entries, expansions=None) -> list:
    """Host (label, bytes) items of a frequency_response reduced sweep (sweep_method adaptive / modal) on `unknowns`
    unknowns and `csr_entries` pencil entries (MemoryContext: spec, registry, parameters): the basis at its largest
    (x 2: orthogonalisation temporaries), the adjoint term copies, the residual sketch and a modal search basis.
    expansions: as in frequency_sweep_counts."""
    from ..solvers.arpack_shift_invert import arnoldi_basis_size
    from .schema import resolve_values
    study = context.spec.study
    if study.type != FREQUENCY_RESPONSE_STUDY:
        return []
    try:
        values = resolve_values(context.registry.study_type(study.type).params,
                                study.settings if isinstance(study.settings, dict) else {}, context.parameters)
    except (KeyError, ValueError, TypeError):   # reported by validate
        return []
    method = values.get('sweep_method', 'direct')
    if method == 'adaptive':
        points = int(values.get('rom_max_points', 40))
        basis = (points if expansions is None else min(points, expansions)) * (int(values.get('rom_moments', 4)) + 1)
    elif method == 'modal':
        basis = int(values.get('modal_count', 20)) + 4
    else:
        return []
    unknowns, csr_entry_bytes = int(unknowns), _COMPLEX_BYTES + 4
    items = [(f'reduced sweep basis (up to {basis} complex128 vectors + temporaries)',
              2 * basis * _COMPLEX_BYTES * unknowns),
             ('reduced sweep adjoint term copies (complex128)', 3 * csr_entry_bytes * int(csr_entries)),
             ('reduced sweep residual sketch', _REDUCED_SKETCH_BYTES_PER_UNKNOWN * unknowns)]
    if method == 'modal':
        wanted = 2 * int(values.get('modal_count', 20)) + 4
        items.append(('modal sweep search basis (complex128)',
                      arnoldi_basis_size(wanted, unknowns) * _COMPLEX_BYTES * unknowns))
    return items


def cudss_external(factors, one_at_a_time=False, phases=None) -> dict:
    """MemoryEstimate.from_items kwargs external_items / external_transient_items / external_extra of cuDSS factors
    outside the cupy pool, factors = ((label, n_unknowns, entries, value_bytes, dimensions, mixed[, symmetric]), ...)
    by direct_estimates.factor_device_bytes; phases {label: run phase or tuple of phases}: a factor alive only in those
    transient phases (paired with their pool items in device_peak); one_at_a_time: each of the others is released
    before the next is planned (largest booked)."""
    from ..solvers.direct_estimates import factor_device_bytes
    phases = phases or {}
    sized = [(factor[0], *factor_device_bytes(*factor[1:6], symmetric=factor[6] if len(factor) > 6 else True))
             for factor in factors]
    run_long = [entry for entry in sized if entry[0] not in phases]
    if one_at_a_time and run_long:
        run_long = [max(run_long, key=lambda entry: entry[1])]
    phased = tuple((phase, label, permanent) for label, permanent, _ in sized if label in phases
                   for phase in ((phases[label],) if isinstance(phases[label], str) else phases[label]))
    return {'external_items': tuple((label, permanent) for label, permanent, _ in run_long),
            'external_transient_items': phased,
            'external_extra': max((extra for _, _, extra in sized), default=0)}


def reduced_sweep_time_items(sweep, unknowns) -> tuple:
    """core.time_estimate TimeItems of a reduced sweep (frequency_sweep_counts) on `unknowns` free unknowns: building
    the basis products once and V y per field frequency; () for 'direct'."""
    from ..core.time_estimate import HostStream, PythonCalls, TimeItem
    from ..solvers.solve_steps import REDUCED_BASIS_ITEM, REDUCED_FIELDS_ITEM
    if sweep['method'] == 'direct':
        return ()
    vector_bytes = _COMPLEX_BYTES * float(unknowns) * sweep['basis']
    return (TimeItem(REDUCED_BASIS_ITEM, 'solve', 1.0, 'bounded',
                     (HostStream(_REDUCED_BUILD_PASSES * vector_bytes), PythonCalls(200))),
            TimeItem(REDUCED_FIELDS_ITEM, 'frequency', sweep['field_points'], 'bounded',
                     (HostStream(vector_bytes), PythonCalls(20))))


# ---- scalar harmonic FEM on triangles (fem.harmonic ScalarHarmonicSystem / HarmonicSystemBase): op counts of the host
# build (lagrange_dofs, fem.assembly element blocks and COO -> CSR, pattern_sum, HarmonicPencil.of), the DevicePencil
# set-up and the per-frequency solve bookkeeping, counted from the code; nothing is fitted to seconds. Host bytes are
# read + written (host_stream passes); a numpy call on small arrays costs the host_stream latency (its smallest copy); a
# stacked small matmul makes one BLAS call per matrix, priced at python_call (a lower bound: the profile has no
# small-matrix gemm curve).
# element_geometry + weights per element and rule point, float64 values (elementwise since profiler S2): points sum_k
# L_k x_k (3 products + 2 adds over 2 components, 2 operands + 1 out each: 30), the per-element affine J / det /
# inverse copied to the point (4 + 1 + 4), folded check 1, weights 2 (axisymmetric x r: + 3)
_GEOMETRY_VALUES_PER_POINT = 42
# _tensor_blocks per rule point and local dof (profiler S2: no per-point matmul): physical gradients and tensor @ trial
# written per component, 2 columns x (product, product, add) ~ 7 values each, both passes; complex doubles the bytes
_COMPONENT_BYTES_PER_LOCAL = 2 * 2 * 7 * 8
_AXISYMMETRIC_WEIGHT_VALUES = 3
# fem.pml coefficient at the rule points, bytes per point: stretches, 1 / s, J = s_x s_y, the (2, 2) tensor factor and
# its product with the coefficient (stiffness); J and the product (mass); an axisymmetric layer's r~ / r on top
_PML_TENSOR_BYTES_PER_POINT = 600
_PML_VOLUME_BYTES_PER_POINT = 170
_PML_RADIAL_BYTES_PER_POINT = 230
# one sort pass per key: numpy's quicksort argsort (vectorised) streams key + permutation (a stable argsort would read
# the key through the permutation, a 64-byte cache line per random read)
SORT_PASS_BYTES = 24
_CHUNK_NUMPY_CALLS = 40      # one element-block chunk: geometry, basis, blocks, rows / columns
_PML_CHUNK_NUMPY_CALLS = 30  # the stretch layers, factors and products of a PML coefficient per chunk
_CSR_NUMPY_CALLS = 12        # _to_csr / pattern_sum: concatenations, coo checks, tocsr, sum_duplicates
_DOF_MAP_NUMPY_CALLS = 15
_PENCIL_NUMPY_CALLS = 40     # HarmonicPencil.of: canonical checks, aligned copies, the free / coupling blocks
_SOLVE_NUMPY_CALLS = 30      # HarmonicSystemBase.solve around the factor: loads, rhs, scatters, store
_SOLVE_BYTES_PER_DOF = 256   # load_vector (zeros, frequency load gather, boundary sum), rhs gather, solution and values scatters
_HOST_REDUCED_BYTES = 128    # HarmonicPencil._data per stored entry beside its term gathers: K + j omega C - omega^2 M
_INT32 = 4
# R6: a direct cuDSS solve of HarmonicSystemBase keeps its solution in the pool for _publish: complex128 full-numbering
# values + the int32 full ids of its free / fixed system dofs (harmonic._keep_device_values; at most one per full dof),
# bytes per full-numbering dof (a memory run item of the physics)
KEPT_SOLUTION_BYTES_PER_DOF = 16 + 4


def numpy_calls(count) -> tuple:
    """(multiplicity, op) of `count` numpy calls on small arrays, each at the host_stream latency."""
    from ..core.time_estimate import HostStream
    return float(count), HostStream(1.0)


def dof_map_bytes(local_ids, order) -> float:
    """Host bytes of one fem.dofs.lagrange_dofs over `local_ids` element-local ids: the P1 / P2 id gathers, np.unique
    with its inverse (a sort of log2(ids) passes, run mask, cumsum, inverse scatter) and the int64 element_dofs copy."""
    ids = max(float(local_ids), 2.0)
    return ids * ({0: 0.0, 1: 20.0, 2: 36.0}[order] + 132.0 + SORT_PASS_BYTES * math.log2(ids))


def csr_build_bytes(coo_entries, value_bytes, entries_per_row) -> float:
    """Host bytes of fem.assembly._to_csr of `coo_entries` COO entries (int64 rows / columns), entries_per_row of them
    per CSR row: concatenation, scipy's index check and int32 copy, coo_tocsr, the per-row index sort (2 + log2 passes
    over index + value) and the duplicate sum."""
    sort_and_sum_passes = 3.0 + math.log2(max(float(entries_per_row), 2.0))
    return float(coo_entries) * (2.0 * (value_bytes + 16.0) + 48.0 + 16.0 + 2.0 * value_bytes + 4.0
                                 + 2.0 * (_INT32 + value_bytes) * sort_and_sum_passes)


def _pattern_sum_bytes(stored_entries, value_bytes, parts) -> float:
    """Host bytes of HarmonicSystemBase.assemble's `summed` of `parts` canonical CSR terms of stored_entries each: one
    term is a CSR copy (values + indices; HarmonicPencil.of's canonical check reads the indices); several go through
    fem.assembly.pattern_sum: tocoo row expansion, concatenation, coo checks, coo_tocsr, the row sort and duplicate sum."""
    if parts <= 1:
        return float(stored_entries) * (2.0 * (value_bytes + _INT32) + _INT32)
    per_entry = 4.0 * value_bytes + 48.0 + 2.0 * (_INT32 + value_bytes) * (3.0 + math.log2(parts))
    return float(stored_entries) * parts * per_entry


def element_term_ops(elements, dofs, order, degree, kind, value_bytes, pml, axisymmetric) -> tuple:
    """Ops of one fem.assembly assemble_stiffness / assemble_mass (kind) on `elements` P1 / P2 triangles at a rule of
    `degree`: geometry, the PML coefficient, the element blocks, rows / columns and COO -> CSR (notes above)."""
    from ..core.time_estimate import DenseFlops, HostStream, PythonCalls
    from ..fem.assembly import CHUNK_ELEMENTS
    from ..fem.quadrature import TRIANGLE_DEGREES, triangle_rule
    elements = float(elements)
    local = 3.0 if order == 1 else 6.0
    points = elements * len(triangle_rule(min(max(int(degree), 2), TRIANGLE_DEGREES[-1])).weights)
    coo = elements * local * local
    complex_values = value_bytes >= 16
    stream = 8.0 * (_GEOMETRY_VALUES_PER_POINT + (_AXISYMMETRIC_WEIGHT_VALUES if axisymmetric else 0)) * points
    if pml:
        stream += points * ((_PML_TENSOR_BYTES_PER_POINT if kind == 'stiffness' else _PML_VOLUME_BYTES_PER_POINT)
                            + (_PML_RADIAL_BYTES_PER_POINT if axisymmetric else 0.0))
    complex_flops = 4.0 if complex_values else 1.0
    if kind == 'stiffness':   # _tensor_blocks: gradients, complex casts, tensor products, weighted test, block matmul
        stream += points * ((272.0 * local + 104.0) if complex_values else (112.0 * local + 72.0))
        stream += points * local * _COMPONENT_BYTES_PER_LOCAL * (2.0 if complex_values else 1.0)
        blas_calls = elements   # the block matmul per element (gradients / tensor products are elementwise passes)
        flops = complex_flops * 4.0 * local * local * points
    else:   # (m, q) weights @ (q, n n) basis products: one gemm per chunk
        stream += points * (8.0 + 3.0 * value_bytes)
        blas_calls = 0.0
        flops = complex_flops * 2.0 * local * local * points
    stream += coo * (value_bytes + 32.0) + elements * local * 32.0   # blocks out, rows / columns, element dof gathers
    stream += csr_build_bytes(coo, value_bytes, coo / max(float(dofs), 1.0))
    chunks = math.ceil(elements / CHUNK_ELEMENTS)
    calls = chunks * (_CHUNK_NUMPY_CALLS + (_PML_CHUNK_NUMPY_CALLS if pml else 0)) + _CSR_NUMPY_CALLS
    return HostStream(stream), PythonCalls(blas_calls), DenseFlops(flops, host=True), numpy_calls(calls)


def scalar_harmonic_build_items(mesh, order, *, elements, dofs, stored_entries, axisymmetric=False, pml=False,
                                complex_stiffness=False, complex_mass=False, mass_terms=1, extra_stiffness_parts=0,
                                counter=(), seconds_counter=()) -> tuple:
    """TimeItems of one fem.harmonic ScalarHarmonicSystem build on triangles (its __init__ dof maps + assemble) of
    `elements` active elements, `dofs` system dofs and stored_entries CSR entries: lagrange_dofs (full P1 / P2, P0, the
    active set), stiffness and mass_terms mass assemblies at the _assemble_terms rules (+ PML_EXTRA_DEGREE with a PML),
    the pattern sums (extra parts: edge / plate / port terms in K) and HarmonicPencil.of (notes above)."""
    from ..core.time_estimate import HostStream, TimeItem
    from ..fem.harmonic import PML_EXTRA_DEGREE
    axis, extra = int(axisymmetric), (PML_EXTRA_DEGREE if pml else 0)
    local = 3 if order == 1 else 6
    stiffness_bytes, mass_bytes = 16 if complex_stiffness or pml else 8, 16 if complex_mass or pml else 8
    maps = (dof_map_bytes(int(mesh.n_elements) * local, order) + dof_map_bytes(int(mesh.n_elements), 0)
            + dof_map_bytes(float(elements) * local, order))
    term = dict(elements=elements, dofs=dofs, order=order, pml=pml, axisymmetric=axisymmetric)
    pencil = (_pattern_sum_bytes(stored_entries, stiffness_bytes, 1 + int(extra_stiffness_parts))
              + mass_terms * _pattern_sum_bytes(stored_entries, mass_bytes, 1)
              + float(stored_entries) * (124.0 + 2.0 * (stiffness_bytes + mass_terms * mass_bytes) + 8.0 * mass_terms))
    items = [TimeItem('harmonic dof maps', 'setup', 1.0, 'exact',
                      (HostStream(maps), numpy_calls(3 * _DOF_MAP_NUMPY_CALLS)), seconds_counter=seconds_counter),
             TimeItem('stiffness element assembly', 'assembly', 1.0, 'exact',
                      element_term_ops(degree=max(2 * order - 2 + axis, 2) + extra, kind='stiffness',
                                       value_bytes=stiffness_bytes, **term),
                      counter=counter, seconds_counter=seconds_counter)]
    if mass_terms:
        items.append(TimeItem('mass element assembly', 'assembly', float(mass_terms), 'exact',
                              element_term_ops(degree=2 * order + axis + extra, kind='mass', value_bytes=mass_bytes,
                                               **term), seconds_counter=seconds_counter))
    items.append(TimeItem('pattern sums and harmonic pencil', 'assembly', 1.0, 'exact',
                          (HostStream(pencil), numpy_calls((2 + mass_terms) * _CSR_NUMPY_CALLS + _PENCIL_NUMPY_CALLS)),
                          seconds_counter=seconds_counter))
    return tuple(items)


# ---- scalar harmonic FEM on tetrahedra (fem.harmonic3d ScalarHarmonicSystem3D, S4): element-constant coefficients by
# fem.assembly3d's affine reference forms (geometry once per element, the 3 x 3 congruence |det J| J^-1 C J^-T, one
# (m, 9) @ (9, n n) gemm; mass c |det J| x the reference mass), the PML shell elements by quadrature at the symmetric
# rules (P2 stiffness 14, mass 24 points), COO -> CSR per term, the restriction of each term to the active dofs, then
# the 2D pattern sums / HarmonicPencil.of. Counted from the code like the triangle items; constants UNCALIBRATED.
_GEOMETRY_3D_BYTES_PER_ELEMENT = 900   # tetrahedron_geometry: corners, Jacobian, det / inv (stacked LAPACK), check
_CONGRUENCE_3D_FLOPS = 162             # |det J| J^-1 C J^-T: 81 multiply-adds per element
_PML_TENSOR_3D_BYTES_PER_POINT = 900   # stretches, 1 / s, J, the (3, 3) factor and its product with the coefficient
_PML_VOLUME_3D_BYTES_PER_POINT = 250   # J and its product with the coefficient (mass)
_RESTRICT_PASSES = 2                   # ScalarHarmonicSystem3D restrict: scipy row, then column fancy indexing


def shell_element_fraction(mesh, faces, thickness) -> float:
    """Share of a tetrahedra mesh estimate's elements in a PML shell of `thickness` [m] on `faces` (1 - the window's
    share of the meshed extent's volume, shell included in the extent)."""
    extent = getattr(mesh, 'extent', None)
    if not faces or extent is None or len(extent) != 6:
        return 0.0
    inner = 1.0
    for axis, name in enumerate('xyz'):
        length = float(extent[2 * axis + 1]) - float(extent[2 * axis])
        if length <= 0.0:
            return 0.0
        layers = sum(float(thickness) for side in ('lo', 'hi') if f'{name}_{side}' in faces)
        inner *= max(length - layers, 0.0) / length
    return min(max(1.0 - inner, 0.0), 1.0)


def tetrahedron_term_ops(elements, stretched, dofs, order, degree, kind, value_bytes) -> tuple:
    """Ops of one fem.assembly3d Lagrange stiffness / mass (kind) over `elements` P1 / P2 tetrahedra: `stretched` of
    them (the PML shell) by quadrature at tetrahedron_rule(degree), the rest by the affine reference forms; the blocks'
    concatenation (and reorder of a split), rows / columns and COO -> CSR (notes above)."""
    from ..core.time_estimate import DenseFlops, HostStream, PythonCalls
    from ..fem.assembly3d import CHUNK_ELEMENTS
    from ..fem.quadrature3d import TETRAHEDRON_MAX_DEGREE, tetrahedron_rule
    elements = float(elements)
    stretched = min(max(float(stretched), 0.0), elements)
    affine = elements - stretched
    local = 4.0 if order == 1 else 10.0
    square = local * local
    complex_values = value_bytes >= 16
    complex_flops = 4.0 if complex_values else 1.0
    points = stretched * len(tetrahedron_rule(min(max(int(degree), 1), TETRAHEDRON_MAX_DEGREE)).weights)
    stream = _GEOMETRY_3D_BYTES_PER_ELEMENT * elements + 24.0 * points   # + the shell's rule points
    if kind == 'stiffness':   # affine: tensor, congruence, (m, 9) values; shell: as element_term_ops with 3 components
        stream += affine * (72.0 + 3.0 * 9.0 * value_bytes)
        stream += points * (_PML_TENSOR_3D_BYTES_PER_POINT
                            + ((408.0 * local + 156.0) if complex_values else (168.0 * local + 108.0)))
        blas_calls = 2.0 * points + stretched
        flops = complex_flops * ((_CONGRUENCE_3D_FLOPS + 18.0 * square) * affine + 6.0 * square * points)
    else:   # affine: c |det J| x the reference mass; shell: (m, q) weights @ (q, n n)
        stream += affine * 16.0 + points * (_PML_VOLUME_3D_BYTES_PER_POINT + 8.0 + 3.0 * value_bytes)
        blas_calls = 0.0
        flops = complex_flops * (square * affine + 2.0 * square * points)
    coo = elements * square
    stream += coo * value_bytes * (3.0 if stretched else 2.0)   # blocks written and concatenated (+ the split reorder)
    stream += coo * 32.0 + csr_build_bytes(coo, value_bytes, coo / max(float(dofs), 1.0))   # rows / columns, CSR
    chunks = math.ceil(affine / CHUNK_ELEMENTS) + math.ceil(stretched / CHUNK_ELEMENTS)
    calls = chunks * _CHUNK_NUMPY_CALLS + math.ceil(stretched / CHUNK_ELEMENTS) * _PML_CHUNK_NUMPY_CALLS
    return HostStream(stream), PythonCalls(blas_calls), DenseFlops(flops, host=True), numpy_calls(calls + _CSR_NUMPY_CALLS)


def scalar_harmonic_build_items_3d(mesh, order, *, elements, dofs, stored_entries, pml_elements=0.0, mass_terms=1,
                                   extra_stiffness_parts=0, counter=(), seconds_counter=()) -> tuple:
    """TimeItems of one fem.harmonic3d ScalarHarmonicSystem3D build (the full-mesh dof map + assemble) of `elements`
    active tetrahedra, pml_elements of them in a PML shell, `dofs` system dofs and stored_entries CSR entries: the dof
    maps, stiffness and mass_terms mass assemblies (tetrahedron_term_ops at the _assemble_terms rules, + the PML extra
    degree with a shell), the restriction of every term, the pattern sums and HarmonicPencil.of (notes above)."""
    from ..core.time_estimate import HostStream, TimeItem
    from ..fem.harmonic3d import PML_EXTRA_DEGREE_3D
    pml = float(pml_elements) > 0.0
    extra = PML_EXTRA_DEGREE_3D if pml else 0
    local = 4 if order == 1 else 10
    value_bytes = 16 if pml else 8
    maps = dof_map_bytes(float(elements) * local, order) + 24.0 * float(elements) * local
    term = dict(elements=elements, stretched=pml_elements, dofs=dofs, order=order, value_bytes=value_bytes)
    terms = 1 + int(mass_terms) + int(extra_stiffness_parts)
    restricted = terms * _RESTRICT_PASSES * float(stored_entries) * (2.0 * (value_bytes + _INT32) + _INT32)
    pencil = (_pattern_sum_bytes(stored_entries, value_bytes, 1 + int(extra_stiffness_parts))
              + mass_terms * _pattern_sum_bytes(stored_entries, value_bytes, 1)
              + float(stored_entries) * (124.0 + 2.0 * (1 + mass_terms) * value_bytes + 8.0 * mass_terms))
    items = [TimeItem('harmonic dof maps (tetrahedra)', 'setup', 1.0, 'exact',
                      (HostStream(maps), numpy_calls(2 * _DOF_MAP_NUMPY_CALLS)), seconds_counter=seconds_counter),
             TimeItem('stiffness element assembly (tetrahedra)', 'assembly', 1.0, 'exact',
                      tetrahedron_term_ops(degree=max(2 * order - 2, 1) + extra, kind='stiffness', **term),
                      counter=counter, seconds_counter=seconds_counter)]
    if mass_terms:
        items.append(TimeItem('mass element assembly (tetrahedra)', 'assembly', float(mass_terms), 'exact',
                              tetrahedron_term_ops(degree=2 * order + extra, kind='mass', **term),
                              seconds_counter=seconds_counter))
    items.append(TimeItem('term restriction, pattern sums and harmonic pencil (tetrahedra)', 'assembly', 1.0, 'exact',
                          (HostStream(restricted + pencil),
                           numpy_calls((2 + mass_terms) * _CSR_NUMPY_CALLS + _PENCIL_NUMPY_CALLS)),
                          seconds_counter=seconds_counter))
    return tuple(items)


def harmonic_frequency_items(dofs, stored_entries, sweep, *, device_pencil, term_value_bytes,
                             frequency_terms=False) -> tuple:
    """Host work of fem.harmonic HarmonicSystemBase around the 'linear' role of a frequency_response study (sweep =
    frequency_sweep_counts): on a direct sweep per frequency the loads, rhs and solution scatters of solve; on a cuDSS
    back end (device_pencil) the DevicePencil set-up once (term gathers and nonzero checks, the upload, the device
    symmetry check: transposed-key argsort, gathers, max reductions), else HarmonicPencil.reduced per factorisation
    (frequency_terms: + the pattern_sum with the per-frequency block). term_value_bytes = value bytes of the stored
    pencil terms (K, mass; the zero damping is not uploaded)."""
    from ..core.time_estimate import Elementwise, HostStream, PythonCalls, Sync, TimeItem, Transfer
    stored = float(stored_entries)
    factorizations, kind = sweep['factorizations'], sweep['factorizations_kind']
    items = []
    if sweep['method'] == 'direct':
        items.append(TimeItem('harmonic solve bookkeeping (per frequency)', 'solve', sweep['solves'],
                              sweep['solves_kind'],
                              (HostStream(_SOLVE_BYTES_PER_DOF * float(dofs)), numpy_calls(_SOLVE_NUMPY_CALLS))))
    terms = len(term_value_bytes)
    if device_pencil:
        host = stored * (sum(8.0 + 2.0 * size for size in term_value_bytes) + 18.0 + 20.0)
        device_reads = stored * (160.0 + sum(3.0 * size + 8.0 for size in term_value_bytes))
        device_writes = stored * (136.0 + sum(term_value_bytes))
        items.append(TimeItem('device pencil set-up (term upload, symmetry check)', 'setup', 1.0, 'exact',
                              (HostStream(host), Transfer(stored * (sum(term_value_bytes) + 16.0)),
                               Elementwise(device_reads, device_writes, launches=20 + 6 * terms),
                               Sync(2 + 2 * terms), PythonCalls(30), numpy_calls(10))))
    else:   # damping gathered too (zeros)
        reduced = stored * (sum(8.0 + 2.0 * size for size in term_value_bytes) + 24.0 + _HOST_REDUCED_BYTES)
        if frequency_terms:
            reduced += _pattern_sum_bytes(stored, 16, 2) / 2.0   # the frequency block's own entries are few
        items.append(TimeItem('reduced operator K + j omega C - omega^2 M (per factorisation)', 'solve',
                              factorizations, kind, (HostStream(reduced), numpy_calls(12))))
    return tuple(items)


def optional_material_param(name, label, unit, expands_to, minimum=None, help_text='', tip=''):
    """Field- / state-dependent material property Param (default None: unset properties are never written)."""
    return Param(name, 'float', None, label=label, unit=unit, min=minimum, help=help_text, tip=tip, optional=True,
                 field_dependent=True, state_dependent=True, expands_to=expands_to)


# Every reader solves an elliptic or implicit system that is well posed for any eps_dc > 0 (transient steps too: the
# capacitance / displacement mass stays positive definite), so only the physics is in question below 1
STATIC_PERMITTIVITY_CONSEQUENCE = (
    'the value is used as given and the solves stay stable, but no passive medium has a static permittivity below that '
    'of vacuum: fields, charges and forces are those of an artificial medium')


def static_permittivity_param(name, label, expands_to, help_text='', tip=''):
    """The material property eps_dc or a diagonal component of it (the same bounds in every physics: registry rule):
    > 0, below 1 refused unless overridden (core.model_check)."""
    return Param(name, 'float', None, label=label, unit='1', min=0.0, min_exclusive=True, soft_min=1.0,
                 soft_consequence=STATIC_PERMITTIVITY_CONSEQUENCE, help=help_text, tip=tip, optional=True,
                 field_dependent=True, state_dependent=True, expands_to=expands_to)


_PYROELECTRIC_HELP = (
    'Pyroelectric coefficient, component of P = p dT with dT = T - T_ref: the electric polarisation a temperature '
    'change adds to D = eps0 eps_dc E + P. Components in the model axes (axisymmetric: x is r, y is z; a 2D model has '
    'no effect of the out-of-plane one). dT comes from a heat physics (coupling heat_electric_pyroelectric; T_ref its '
    'initial temperature) or a temperature_change feature; in drift_diffusion from the lattice temperature and the '
    'feature pyroelectric_polarization; in a piezoelectric solid from the temperature change of its '
    'thermal expansion. A coefficient depending on temperature is the mean (secant) value between T_ref and T. Which '
    'measured value: electrostatics and electric_currents_transient solve no strain, so give the value of the actual '
    'mounting: the constant-stress p^T (tables; primary plus secondary) for a free crystal, the constant-strain p^S '
    '(primary) for a rigidly held one. A piezoelectric solid solves the strain: give the constant-strain p^S there, '
    'its piezoelectric coefficients and thermal expansion add the secondary part by themselves (p^T = p^S + e : '
    'alpha); with p^T that part would count twice. One material used by both kinds of physics cannot serve both '
    'meanings unless the difference is negligible. Typical p^T along the polar axis: triglycine sulphate -2.7e-4, '
    'lithium tantalate -1.8e-4, lithium niobate -8e-5, PZT about -3e-4, PVDF about -3e-5. The heat a changing field '
    'releases (electrocaloric effect, T p dE/dt) is not modelled.')


def pyroelectric_params() -> tuple:
    """The material properties pyroelectric_x, _y, _z [C/(m^2 K)] (the same Params for every physics reading them:
    electrostatics, electric_currents_transient, drift_diffusion, piezoelectric solids; registry rule)."""
    return tuple(optional_material_param(
        f'pyroelectric_{axis}', f'Pyroelectric coefficient along {axis}', 'C/(m^2 K)', (f'pyroelectric_{axis}',),
        help_text=_PYROELECTRIC_HELP,
        tip=f'Electric polarisation along {axis} that appears per degree of heating, in crystals such as lithium '
            'tantalate or PZT. It makes a heated plate charge up (pyroelectric infrared detectors). The sign follows '
            'the direction of the crystal\'s polar axis. Empty means none.') for axis in 'xyz')


def uses_time(value) -> bool:
    """True for a resolved feature value that is an expression of time t or of a threshold switch (a time_dependent
    param; BuildContext follow_time re-sets it before every step, when a switch acts)."""
    return isinstance(value, Expression) and bool(value.switch_names or not value.names.isdisjoint(TIME_NAMES))


def time_following_values(physics_spec, feature_types=None) -> int:
    """Feature param values of an enabled feature (of feature_types, None = any) that are text expressions of time t:
    the values follow_time re-sets before every step (run-time estimates; bad expressions are not counted)."""
    count = 0
    for feature in getattr(physics_spec, 'features', ()):
        if not feature.enabled or (feature_types is not None and feature.type not in feature_types):
            continue
        for value in feature.params.values():
            if not isinstance(value, str):
                continue
            try:
                names = referenced_names(value)
            except ExpressionError:
                continue
            count += not names.isdisjoint(TIME_NAMES)
    return count


def make_apply_inward_flux(param_name):
    """apply of an inward-flux boundary feature: Neumann on outer faces; object perimeters get value * perimeter
    length / cell area (with solver_defaults.conformal_boundaries the drawn outline length of each cut cell). A
    time_dependent value of t is re-set per step (ctx.follow_time: face values in place, perimeters by the change).
    On a triangle mesh the object outlines carry the flux as an edge (line) source (solver.add_edge_flux), on a
    tetrahedron mesh the object interfaces as a face (sheet) source (solver.add_surface_flux), each its surface part
    only (fem.object_surfaces; rectangular cells: on no window side)."""
    def apply_inward_flux(ctx, solver, feature_spec, values, selection):
        faces = list(selection.outer_faces)
        if ctx.domain.grid_kind in FREE_MESH_KINDS:
            return _apply_inward_flux_elements(ctx, solver, feature_spec, values[param_name], selection)
        perimeter = None   # (weights, outline) of the selected object perimeters
        if selection.objects:
            outline = outline_pieces_of(ctx, solver, selection.objects)
            if outline is None:
                perimeter = (perimeter_flux_weights(ctx, solver, selection.objects), False)
            else:
                pieces, scale = outline
                perimeter = (outline_full_grid(solver.system, pieces, pieces.length * scale, per_volume=True), True)
        applied = [0.0]   # perimeter flux already in the applied source (a later value adds the difference)

        def set_inward_flux(inward_flux):
            for face in faces:
                solver.set_face_value(face, BCSide('neumann', value=inward_flux))
            if perimeter is not None and inward_flux != applied[0]:
                weights, outline = perimeter
                solver.add_boundary_flux(weights, inward_flux - applied[0], outline=outline)
                applied[0] = inward_flux

        ctx.follow_time(values[param_name], set_inward_flux, solver, f"feature '{feature_spec.name}' {param_name}")
        return None
    return apply_inward_flux


def _apply_inward_flux_elements(ctx, solver, feature_spec, value, selection):
    """Triangle / tetrahedron-mesh inward flux: Neumann on the window faces, an edge / face source on the object
    outlines / interfaces (both re-set per step for a value of t), the part that is surface."""
    from ..fem.object_surfaces import object_facets   # lazy: definitions share this module, builds use the mesh
    handle = []   # the outline condition, made at the first value
    tetrahedra = ctx.domain.grid_kind == TETRAHEDRON_MESH

    def set_inward_flux(inward_flux):
        for face in selection.outer_faces:
            solver.set_face_value(face, BCSide('neumann', value=inward_flux))
        if not selection.objects:
            return
        if handle:
            (solver.set_surface_flux if tetrahedra else solver.set_edge_flux)(handle[0], inward_flux)
        elif tetrahedra:
            handle.append(solver.add_surface_flux(object_facets(ctx, solver, selection.objects), inward_flux))
        else:
            handle.append(solver.add_edge_flux(object_facets(ctx, solver, selection.objects), inward_flux))

    ctx.follow_time(value, set_inward_flux, solver, f"feature '{feature_spec.name}' inward flux")
    return None


# help text of a surface condition or record of a physics without a hold of its own on a cut (heat, moisture)
OUTLINE_CUT_TEXT = ('Triangles and tetrahedra: of an object only the surface counts. Where its outline lies on a '
                    'mirror plane of the model or on the axis r = 0 the body is only cut and nothing acts; on every '
                    'other window edge it counts as surface, also where the face has no condition of its own')


def held_outline(solver, entities) -> dict:
    """{'inside': drawn outline test of the entities} when solver_defaults.conformal_boundaries reached the solver (its
    conformal_locator: cut-cell held edges), else {}: the keywords of a held-value add (heat, potential)."""
    locator = getattr(solver, 'conformal_locator', None)
    return {} if locator is None else {'inside': locator.inside(entities)}


def outline_pieces_of(ctx, solver, objects):
    """(core.cut_cells OutlinePieces of the objects' drawn outline, per-piece length factor: ring_angle x the piece's
    distance to the rotation axis on an axisymmetric (r, z) or spherical system, else 1) when
    solver_defaults.conformal_boundaries reached the solver (its conformal_locator, which takes the Domain's logical
    coordinates) on a 2D DiffusionSystem (Cartesian, polar or spherical); None otherwise (staircased perimeter weights)."""
    locator = getattr(solver, 'conformal_locator', None)
    system = solver.system
    if locator is None or system.metric is None:
        return None
    from ..core.backend import to_host
    from ..core.cut_cells import outline_pieces
    coordinates = system.metric.coordinates
    region = np.asarray(to_host(ctx.domain_mask(objects)[system.window]), dtype=bool)
    x_edges, y_edges = (np.asarray(edges, dtype=np.float64)[window.start:window.stop + 1]
                        for edges, window in zip(system.domain.cell_edges(), system.window))
    inside, radius_min = locator.inside(objects), coordinates.radius_min if coordinates.polar else None
    pieces = (_wrapped_outline_pieces(region, x_edges, y_edges, inside, radius_min) if system.wrap_sign
              else outline_pieces(region, x_edges, y_edges, inside, radius_min=radius_min))
    if not system.axisymmetric:
        factor = np.ones(pieces.length.size)
    elif coordinates.polar:   # spherical (r, theta): rho = r sin theta
        factor = system.ring_angle * ((coordinates.radius_min + pieces.point_x)
                                      * np.sin(coordinates.angle_min + pieces.point_y))
    else:   # (r, z): r from the x_lo window edge
        factor = system.ring_angle * (pieces.point_x - x_edges[0])
    return pieces, factor


def _wrapped_outline_pieces(region, x_edges, y_edges, inside, radius_min):
    """core.cut_cells.outline_pieces of a region on joined y edges (angle_wrap): with 3 cells of the other side beyond
    each edge (a piece, its owner beside it, the change that marks it), keeping the pieces the window's cells own."""
    from ..core.cut_cells import OutlinePieces, outline_pieces
    halo, n_y = 3, region.shape[1]
    lo, hi = y_edges[0], y_edges[-1]

    def wrapped_inside(x, y):
        return inside(x, np.where(y < lo, y + (hi - lo), np.where(y >= hi, y - (hi - lo), y)))
    padded_edges = np.concatenate((y_edges[-1 - halo:-1] - (hi - lo), y_edges, y_edges[1:1 + halo] + (hi - lo)))
    pieces = outline_pieces(np.pad(region, ((0, 0), (halo, halo)), mode='wrap'), x_edges, padded_edges, wrapped_inside,
                            radius_min=radius_min)
    own = (pieces.owner_j >= halo) & (pieces.owner_j < halo + n_y)
    kept = {name: values[own] for name, values in vars(pieces).items()}
    return OutlinePieces(**{**kept, 'owner_j': kept['owner_j'] - halo})


def outline_full_grid(system, pieces, per_piece, per_volume=False):
    """Full-grid float32 run-backend array of per-piece values summed into their owner cells (0 elsewhere), divided by
    the geometric cell volumes (metric) with per_volume (outline flux weights [1/m])."""
    from ..core.cut_cells import outline_cell_sums
    sums = outline_cell_sums(pieces, per_piece, system.window_shape)
    if per_volume:
        sums = sums / system.metric.volume.full()
    full = system.xp.zeros(system.grid_shape, dtype=np.float32)
    full[system.window] = system.xp.asarray(sums, dtype=np.float32)
    return full


def perimeter_flux_weights(ctx, solver, objects):
    """Perimeter face area / cell volume [1/m] of the objects' union (ctx.perimeter_weights on the plain (x, y) grid);
    on another metric each exposed face is weighted by its area over the cell volume (the solver multiplies by the
    metric volume: (r, z) x faces r_face / r_c; polar / spherical (symmetry 2.16 item 3) also the y faces ~1 / r_c and
    the normal estimate on the physical widths r_c d_angle)."""
    system = solver.system
    metric = system.metric   # None in 3D
    if metric is None or metric.cartesian_planar:
        return ctx.perimeter_weights(objects)
    xp = system.xp   # the run backend's array module
    polar = metric.coordinates.polar
    weights = xp.zeros(system.grid_shape, dtype=np.float32)
    weights[system.window] = perimeter_weights(
        ctx.domain_mask(objects)[system.window], system.dx_window, system.dy_window, xp,
        x_face_scales=metric.x_face_volume_ratios(),
        y_face_scales=metric.y_face_volume_ratios(system.dy_window) if polar else None,
        y_width_scales=metric.y_length.along_x if polar else None, wrap_y=metric.wrap_sign != 0)
    return weights


def make_point_probe(quantity, unit):
    """(apply, result) callbacks of a one-point DiffusionSystem probe feature reading `quantity` in `unit` (a triangle
    mesh: the point's mesh node; tetrahedra: the field evaluated at the point)."""
    def apply_probe(ctx, solver, feature_spec, values, selection):
        if ctx.domain.grid_kind in FREE_MESH_KINDS:
            if len(selection.objects) != 1:
                raise ValueError(f"{quantity} probe '{feature_spec.name}' needs exactly one point object, "
                                 f"got {len(selection.objects)}")
            if ctx.domain.grid_kind == TETRAHEDRON_MESH:
                return solver.add_probe_at(ctx.point_position(selection.objects[0]))
            return solver.add_probe_node(ctx.point_node(selection.objects[0]))
        cells = point_cells(ctx, feature_spec, selection)
        if len(cells) != 1:
            raise ValueError(f"{quantity} probe '{feature_spec.name}' needs exactly one point object, "
                             f"got {len(cells)}")
        return solver.add_probe(*cells[0])   # (ix, iy), 3D (ix, iy, iz)

    def probe_result_callback(session, solver, probe, feature_spec, options):
        return probe_result(probe, unit=unit, temperature=quantity == 'temperature')
    return apply_probe, probe_result_callback


class MatrixMarker:
    """Runtime object of a matrix feature (inductance / impedance / terminal matrices): apply only records the feature
    name and its resolved values (e.g. a subcircuit length), the result callback computes the matrix from the solver
    at request time."""

    def __init__(self, name, values=None):
        self.name = name
        self.values = dict(values or {})


def apply_matrix_marker(ctx, solver, feature_spec, values, selection):
    """FeatureType apply of a matrix feature: a MatrixMarker of the feature name and values."""
    return MatrixMarker(feature_spec.name, values)


SUBCKT_EXTENSION = '.sub'   # export_file of a matrix feature's subcircuit: '<feature>.sub' in the run directory
# help-text phrase of the run-directory clash rule (run_export), shared by every feature with an export_file
EXPORT_CLASH_NOTE = ("'<physics>.<feature><ext>' instead when another physics of the run has a feature of the same "
                     "name (a SPICE .sub then also names its subckt <physics>_<feature>)")
# export Params of every 'sparameters' feature (core.sparameters.sparameter_result)
SPARAMETER_EXPORT_PARAMS = (
    Param('export', 'bool', True, label='Write a Touchstone file',
          tip='Writes the scattering parameters to a Touchstone (.sNp) file in the run folder when every column is '
              'known.',
          help="True: '<feature>.s<n>p' in the run directory (summary.json files.exports; "
               f'{EXPORT_CLASH_NOTE}) when every column of the S matrix is measured; else the result carries '
               'export_note instead (columns of separate runs: core.sparameters.merge_columns).'),
    Param('version', 'choice', '2.0', label='Touchstone version', choices=('1.0', '2.0'),
          visible_if=(('export', (True,)),),
          tip='Version of the Touchstone file format; 2.0 also records the number of ports and frequencies.',
          help="1.0 or 2.0; power-normalised (mode port) data are written at the nominal reference 50 ohm, which a "
               'comment line states (never renormalise them).'),
    Param('data_format', 'choice', 'RI', label='Number format', choices=('RI', 'MA', 'DB'),
          choice_labels=(('RI', 'Real / imaginary'), ('MA', 'Magnitude / angle'), ('DB', 'dB / angle')),
          visible_if=(('export', (True,)),), tip='How the complex S parameters are written.',
          help='RI, MA (angle in deg) or DB (20 log10 |S|).'),
    Param('frequency_unit', 'choice', 'GHz', label='Frequency unit', choices=('Hz', 'kHz', 'MHz', 'GHz'),
          visible_if=(('export', (True,)),), tip='Unit of the frequency column of the file.',
          help='Frequency unit of the file (the frequencies are written with 16 significant digits).'),
)


def run_export_file(physics, feature, export_file, built_features) -> str:
    """Run-directory name of a feature result's export_file (Session.feature_result; io sub file "Exports"): the
    feature's own '<feature><ext>' unless another physics of the run has a built feature of the same name, then
    '<physics>.<feature><ext>' for every such claimant (physics and feature names are identifiers, so a dotted name
    is unique and never meets a plain one); built_features: the session's (physics, feature) keys."""
    if any(name == feature and owner != physics for owner, name in built_features):
        return f'{physics}.{export_file}'
    return export_file


def run_export(physics, feature, result, built_features) -> dict:
    """The feature result with its 'export_file' made unique across the run (run_export_file; a copy when renamed: a
    callback may return a kept dict). A renamed SPICE subcircuit (SUBCKT_EXTENSION) also takes the new stem as its
    .subckt name (core.circuit_export.rename_subckt: spice_name, '.' -> '_'), so file and subckt agree and two
    physics' files can sit in one netlist (a plain feature literally named '<physics>_<feature>' would still meet
    it)."""
    export_file = run_export_file(physics, feature, str(result['export_file']), built_features)
    if export_file == result['export_file']:
        return result
    renamed = {**result, 'export_file': export_file}
    if export_file.endswith(SUBCKT_EXTENSION):
        renamed['export_text'] = rename_subckt(result['export_text'], export_file[:-len(SUBCKT_EXTENSION)])
    return renamed


def subckt_export(feature_name, text_fn) -> dict:
    """Result keys of a matrix feature's SPICE subcircuit (io sub file "Exports"): export_file '<feature>.sub' +
    export_text = text_fn() (a core.circuit_export.lumped_subckt call), or export_note 'no subcircuit export: <reason>'
    when text_fn raises ValueError (a non-reciprocal, indefinite or non-passive matrix, names that do not fit SPICE);
    the result's matrices stay either way."""
    try:
        text = text_fn()
    except ValueError as error:
        return {'export_note': f'no subcircuit export: {error}'}
    return {'export_file': spice_name(feature_name, 'feature name') + SUBCKT_EXTENSION, 'export_text': text}


def subckt_name_issues(path, names, what) -> list:
    """Warning per name the subcircuit export cannot take as a port (no SPICE name, or the same SPICE name as an
    earlier one after sanitising to [A-Za-z0-9_], case-insensitive): the export is skipped, the matrices stay. what:
    the port noun of the message ('coil', ...)."""
    issues, seen = [], {}
    for name in names:
        try:
            token = spice_name(name).lower()
        except ValueError:
            issues.append(Issue('warning', path, f"{what} '{name}' gives no SPICE name: the subcircuit export is "
                                                 f'skipped; rename the {what}'))
            continue
        if token in seen:
            issues.append(Issue('warning', path, f"{what} '{name}' gives the same SPICE name as '{seen[token]}' "
                                                 f'(names map to [A-Za-z0-9_], case-insensitive): the subcircuit '
                                                 f'export is skipped; rename the {what}'))
        seen.setdefault(token, name)
    return issues


def reports_model_checks(vctx, physics_spec, type_name):
    """True when physics_spec is the first physics of type_name: it reports the model-wide material checks."""
    same_type = [physics for physics in vctx.spec.physics if physics.type == type_name]
    return not same_type or same_type[0].name == physics_spec.name


def build_refusal_issues(spec, path, message) -> list:
    """[the error] of a refusal (core.model_check) that the build judges too; [] once solver_defaults.model_check
    overrides it: the build then reports it once, with what the run computes instead (summary()['warnings'])."""
    return [refusal_issue(spec, path, message, '')] if model_check_level(spec) == ERROR else []


def conducts(properties, parameters, prefix):
    """True when <prefix>_xx or <prefix>_yy (component, else isotropic <prefix>) may be > 0."""
    isotropic = properties.get(prefix)
    return any(evaluates_to(properties.get(component, isotropic), parameters, lambda value: value > 0.0)
               for component in (f'{prefix}_xx', f'{prefix}_yy'))


def conducting_fraction(vctx, conducting):
    """Area fraction of the preview pixels inside the window whose material conducts (conducting: one bool per spec
    material); polar / spherical: pixels inside the sector only. None without a preview or inside pixel."""
    preview = vctx.material_map()
    if preview is None or not preview[0].size:
        return None
    index_image, _, extent = preview
    conducts_by_index = np.array([False] + list(conducting), dtype=bool)   # index 0 = no material
    conducting_pixels = conducts_by_index[index_image]
    window_map = vctx.domain_map
    if window_map is not None and window_map.mapped:   # the image covers the sector's drawing-plane box
        x_centres, y_centres = preview_pixel_centers(extent, index_image.shape)
        conducting_pixels = conducting_pixels[window_map.contains(x_centres[:, None], y_centres[None, :])]
    return float(conducting_pixels.mean()) if conducting_pixels.size else None


def preview_selection_mask(vctx, selection, max_cells=None):
    """bool (mx, my) mask of a domain selection on the pixels of vctx.material_map(max_cells) (None: its default
    size): the pixel centres inside its domain objects, rasterised as the preview paints them; None when the preview
    or the selection does not resolve."""
    material_map = vctx.material_map() if max_cells is None else vctx.material_map(max_cells)
    if material_map is None:
        return None
    image, _, extent = material_map
    try:
        entities = expand_entities(vctx.spec, selection)
    except (ValueError, KeyError, TypeError):
        return None
    if 'all' in entities:
        return np.ones(image.shape, dtype=bool)
    x_centres, y_centres = preview_pixel_centers(extent, image.shape)
    object_mask = domain_object_rasterizer(vctx.shapes, x_centres, y_centres, np)
    mask = np.zeros(image.shape, dtype=bool)
    for entity in entities:
        try:
            window_mask = object_mask(entity)
        except (ValueError, KeyError, TypeError):   # a failed part of a composite: reported at the geometry
            continue
        if window_mask is not None:
            window, cropped = window_mask
            mask[window] |= cropped
    return mask


# ---- spec materials merged as the builder merges them ----
# What materials.effective_material_data raises for a material the model got wrong: ValueError (unknown library, wrong
# property / dispersion types, malformed crystal or nk_fit entry) and TypeError (an unhashable value of a hand-edited
# file, e.g. a list as crystal name: model.validate's crystal check catches the same). model.validate reports both at
# the material, so the helpers below list that material as unresolved; any other exception is a bug and raises.
MATERIAL_MERGE_ERRORS = (ValueError, TypeError)


def spec_merged_materials(spec) -> list:
    """[(MaterialSpec, merged properties, poles)] of every spec material in spec order, merged as the builder does
    (materials.effective_material_data: library, crystal entry, nk_fit); properties and poles None when the merge
    refuses the material (MATERIAL_MERGE_ERRORS, reported at the material). Uncached (estimators: a frozen TimeContext
    keeps nothing); validate callbacks take merged_materials."""
    from ..materials import effective_material_data   # lazy: materials imports physics.em
    merged = []
    for material in spec.materials:
        try:
            properties, poles = effective_material_data(material.library, material.properties, material.dispersion)
        except MATERIAL_MERGE_ERRORS:
            properties = poles = None
        merged.append((material, properties, poles))
    return merged


def coupled_optical_name(feature) -> str:
    """Name of the optical physics an optomechanical_coupling FeatureSpec reads by its raw params; '' without one, also
    with light from a file (light_source 'file', whatever optical_physics still says)."""
    params = feature.params if isinstance(feature.params, dict) else {}
    return '' if params.get('light_source') == 'file' else str(params.get('optical_physics') or '')


def merged_materials(vctx) -> list:
    """spec_merged_materials(vctx.spec) kept on the ValidationContext, so the validate callbacks of every type merge
    once per validation (renewed when spec.materials is another list; the merge reads nothing else). The entries are
    shared between callers: read-only."""
    kept = getattr(vctx, '_merged_materials', None)
    if kept is None or kept[0] is not vctx.spec.materials:
        kept = (vctx.spec.materials, spec_merged_materials(vctx.spec))
        vctx._merged_materials = kept   # a plain attribute of this context (not a dataclass field)
    return kept[1]


def is_gas_or_vacuum(vctx, properties) -> bool:
    """True for merged properties of a gas or of empty space: a density up to GAS_DENSITY, or without one a permittivity
    set to 1 (within 1 %) and no stiffness. A material that says neither counts as a solid or liquid."""
    density = plain_number(properties.get('rho'), vctx.parameters)
    if properties.get('rho') is not None:
        return density is not None and density <= GAS_DENSITY
    if properties.get('youngs_modulus') is not None:
        return False
    values = [plain_number(properties[name], vctx.parameters) for name in (*PERMITTIVITY_PROPERTY_NAMES, 'eps_dc')
              if properties.get(name) is not None]
    return bool(values) and all(value is not None and abs(value - 1.0) <= 0.01 for value in values)


def possible_material_names(spec, predicate) -> list:
    """Names of the spec materials whose merged properties satisfy predicate(properties), plus every material the merge
    refuses (reported at the material: it may), e.g. the materials joining a FEM system for
    fem.diffusion.painted_fraction."""
    return [material.name for material, properties, _ in spec_merged_materials(spec)
            if properties is None or predicate(properties)]


def material_part(spec, names, ring=False):
    """part= of direct_estimates.mesh_factor_entries: the elements of a mesh that the named spec materials win (ring:
    an absorbing ring of triangles too); None (the whole mesh) without a material. Names the selections alone, so a mesh
    counts a part once whatever the materials' values are."""
    names = set(names)
    painted = tuple((tuple(entities), material.name in names)
                    for material, entities in zip(spec.materials, material_selections(spec, failed=())))
    return (painted, bool(ring)) if painted else None


def entity_part(spec, selections):
    """material_part of the elements of the entities in `selections` (e.g. those of features); None without any."""
    entities = tuple(dict.fromkeys(name for selection in selections for name in expand_entities(spec, selection)))
    return (((entities, True),), False) if entities else None


def selected_material_data(spec, unresolved=False) -> list:
    """[(MaterialSpec, merged properties, poles)] of the spec materials with a selection (spec_merged_materials); a
    material whose data does not resolve (reported at the material) is left out, or listed with properties and poles
    None when `unresolved`."""
    return [entry for entry in spec_merged_materials(spec)
            if entry[0].selection and (unresolved or entry[1] is not None)]


def selected_material_sets(vctx, names) -> bool:
    """True when a selected material may set a non-zero value of one of `names` (field-dependent values and materials
    whose data does not resolve count)."""
    return any(properties is None or any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
                                         for name in names)
               for _, properties, _ in selected_material_data(vctx.spec, unresolved=True))


def cross_term_materials(vctx, prefix, components=('xy',)):
    """Names of the selected spec materials whose <prefix>_<component> may be != 0 for one of `components` (as the
    builder merges them; 3D: xy, yz, xz); vctx: anything with .spec and .parameters (a BuildContext too)."""
    return [material.name for material, properties, _ in selected_material_data(vctx.spec)
            if any(evaluates_to(properties.get(f'{prefix}_{component}'), vctx.parameters, lambda value: value != 0.0)
                   for component in components)]



def parkable_material_arrays(spec, registry, physics_spec, parameters, own_properties, arrays,
                             read_by_couplings_out=(), slot_couplings_in=None) -> tuple:
    """The MaterialGrid arrays of `arrays` a time-stepping solver may move to the host once its coefficients are built
    (MaterialGrid.park; PhysicsType.parked_material_arrays, the one rule every parking type shares): on the gpu backend
    when nothing rewrites them during the run (no enabled coupling into the physics, except one of a type in
    `slot_couplings_in`; every property of own_properties of every material a constant or an x / y / z expression of
    the parameters, so no DynamicMaterialUpdate), minus the arrays another physics on the same mesh registers
    (material_schema, optional_material_schema), when an enabled coupling reads the physics, `read_by_couplings_out`
    (arrays its transforms read), and per enabled coupling into the physics, `slot_couplings_in[its type]` ({coupling
    type name: arrays the physics reads on the device for the source slots that type writes}: types that write only
    source slots, never material arrays, nor trigger a coefficient rebuild); () otherwise (also for model errors,
    which validate reports)."""
    try:
        if solver_backend(spec) != 'gpu':
            return ()
        name = physics_spec.name
        slot_couplings_in = slot_couplings_in or {}
        kept_for_slots = set()
        for coupling in spec.couplings:
            if coupling.enabled and coupling.target == name:
                if coupling.type not in slot_couplings_in:
                    return ()
                kept_for_slots.update(slot_couplings_in[coupling.type])
        from ..materials import effective_material_data   # lazy: materials imports physics.em
        static_names = set(parameters) | FIELD_COORDINATE_NAMES
        for material in spec.materials:
            properties, _ = effective_material_data(material.library, material.properties, material.dispersion)
            for property_name, value in properties.items():
                if property_name in own_properties and value is not None \
                        and not referenced_names(value) <= static_names:
                    return ()
        mesh_name = spec.mesh_of(physics_spec).name
        shared = kept_for_slots
        for other in spec.physics:
            if other.name == name or spec.mesh_of(other).name != mesh_name:
                continue
            other_type = registry.physics_type(other.type)
            shared.update(other_type.material_schema)
            shared.update(other_type.optional_material_schema)
        if any(coupling.enabled and coupling.source == name for coupling in spec.couplings):
            shared.update(read_by_couplings_out)
        return tuple(array for array in arrays if array not in shared)
    except (ValueError, KeyError, TypeError, ExpressionError):
        return ()

# ---- 'geometry' setting: planar or axisymmetric (r, z) (heat, potential, magnetic; names in core.constants) ----
AXISYMMETRIC_SPACE_SETTINGS = {AXISYMMETRIC: {GEOMETRY_SETTING: AXISYMMETRIC}}   # PhysicsType.space_settings
_AXIS_CONSEQUENCE = 'it has no area, so this feature does nothing there'


_NO_AXIS_CONDITION_TIP = 'Do not put a boundary condition on the left edge in axisymmetric mode: it is the axis.'


def geometry_param(planar_help, axisymmetric_help, planar_tip, axisymmetric_tip,
                   axis_text='any feature there does nothing; validation warns', axis_tip=_NO_AXIS_CONDITION_TIP):
    """The 'geometry' choice setting (planar / axisymmetric) of a 2D type: the shared (r, z) rules around the type's own
    help / tip sentences (planar_help: what planar solves; axisymmetric_help: its weights, units, refused terms;
    axis_tip: the closing tip sentence on the axis edge, '' when axisymmetric_tip says it)."""
    return Param(
        GEOMETRY_SETTING, 'choice', 'planar', label='Geometry', choices=('planar', AXISYMMETRIC),
        choice_labels=(('planar', 'Planar (per metre of depth)'), (AXISYMMETRIC, 'Axisymmetric (r, z)')),
        tip=('How the drawing extends into 3D.\n\n'
             f'- Planar: the drawing is a cut through a long object; {planar_tip}\n'
             '- Axisymmetric: the drawing is a half cross-section of a round object, rotated about the left domain '
             f'edge. x is the distance from that axis, y the height. {axisymmetric_tip}'
             + (f'\n\n{axis_tip}' if axis_tip else '')),
        help=(f'planar: {planar_help}. axisymmetric (x = r, y = z; spec notes): {axisymmetric_help}. x_lo is the axis '
              f'({axis_text}).'))


def is_axisymmetric(settings_values):
    """True when resolved settings (or None) set geometry 'axisymmetric'."""
    return bool(settings_values) and settings_values.get(GEOMETRY_SETTING) == AXISYMMETRIC


# ---- 'discretization' setting of the types that run on 'triangles' meshes (FEM) ----
DISCRETIZATION_SETTING = 'discretization'
DISCRETIZATION_PARAM = Param(
    DISCRETIZATION_SETTING, 'choice', 'quadratic', label='Discretization', choices=('quadratic', 'linear'),
    choice_labels=(('quadratic', 'Quadratic elements'), ('linear', 'Linear elements')),
    tip=('Order of the finite elements on a triangle or tetrahedron mesh; ignored on a rectangular-cell mesh.\n\n'
         '- Quadratic: more accurate for the same mesh, the usual choice.\n'
         '- Linear: cheaper per element, needs a finer mesh.'),
    help=('Lagrange order on a triangles / tetrahedra mesh (ignored on tensor meshes): quadratic (P2) or linear (P1). '
          'Quadratic triangles with an edge on a circle / ellipse are curved (isoparametric), linear ones straight; '
          'tetrahedra are always straight.'))


def element_order(settings_values) -> int:
    """Lagrange order of resolved settings' discretization: 1 linear, else 2 (quadratic, the default)."""
    return 1 if settings_values and settings_values.get(DISCRETIZATION_SETTING) == 'linear' else 2


def mesh_kind_of(vctx, physics_spec):
    """MeshSpec kind the physics runs on ('tensor', 'triangles', 'tetrahedra'), None for an unknown mesh name."""
    mesh_spec = vctx.spec.find_mesh(physics_spec)
    return None if mesh_spec is None else mesh_spec.kind


def on_triangles(vctx, physics_spec) -> bool:
    """True when the physics runs on a MeshSpec kind 'triangles' (False for an unknown mesh name)."""
    return mesh_kind_of(vctx, physics_spec) == TRIANGLE_MESH


def on_tetrahedra(vctx, physics_spec) -> bool:
    """True when the physics runs on a MeshSpec kind 'tetrahedra' (False for an unknown mesh name)."""
    return mesh_kind_of(vctx, physics_spec) == TETRAHEDRON_MESH


# ---- 'azimuthal_order' setting of the axisymmetric DiffusionSystem types (symmetry 2.14; heat, potential) ----
# one Param object shared by every type that has it (azimuthal_order_issues finds the partners by identity)
AZIMUTHAL_ORDER_PARAM = Param(
    AZIMUTHAL_ORDER_SETTING, 'int', 0, label='Azimuthal order', min=0,
    visible_if=((GEOMETRY_SETTING, (AXISYMMETRIC,)),),
    tip=('How the solution varies around the axis.\n\n'
         '- 0: the same at every angle (a rotationally symmetric load).\n'
         '- 1 or more: the solution is this part of a load that varies around the axis, varying as the cosine of '
         'this number times the angle, for example 1 for a uniform field across the axis.\n\n'
         'With an order above 0 every value you enter and every result is the size of that cosine part, and '
         'totals over the rings take half the weight of order 0.'),
    help=('Azimuthal order m of an axisymmetric (r, z) solve. 0: rotationally symmetric. m >= 1: the order-m part '
          'u_m(r, z) cos(m phi) of a load (m = 1: a uniform transverse field, V = -E0 r cos(phi)); the operator gains '
          'c_xx m^2 / r_c^2 per cell volume, so u_m vanishes on the axis. Every field, source density, boundary, held '
          'and initial value is then a cos(m phi) amplitude (heat: of T - T0), field components the r / z amplitudes, '
          'and ring totals carry pi instead of 2 pi: held currents / charges, scalar outputs and field integrals are '
          'cos(m phi) moments, a point source P is the order-m part of P at phi = 0, a dissipation density (q_joule) '
          "is twice its phi mean (its integral = the total power). Needs geometry 'axisymmetric' on a Cartesian "
          'domain; every physics with this setting shares one m (field derived values weight the rings of a model by '
          'one angle), except two physics that each read the same optical physics through a brillouin_scattering '
          'feature and share no coupling (the solid_mechanics orders 0 and 2 of one em_fdfd_bor beam: one-way reads, '
          'no field passes between the orders; a field derived value then reads the fields of one of them only); '
          'couplings of an order-m physics warn (products such as Joule heating are no single order). '
          'solid_mechanics: U_r, U_z ~ cos(m phi), U_phi ~ sin(m phi).'))

# physics-drive features: bound through solver_hooks.PhysicsDriveSolver by the frequency_response study after its
# background stage (the solve flow lists its drive step for them: solve_flow._has_physics_drives); a new drive feature
# joins it
PHYSICS_DRIVE_FEATURES = ('brillouin_scattering',)
# features through which a physics reads another physics' solved field one way at study time, feature type -> the param
# naming that physics: two axisymmetric physics that each hold an enabled one reading the same physics and share no
# coupling may differ in azimuthal_order (azimuthal_order_issues; brillouin_scattering: the solid orders 0 and 2 of one
# em_fdfd_bor beam, no field passes between them)
ORDER_SPLIT_READERS = {PHYSICS_DRIVE_FEATURES[0]: 'optical_physics'}
# features solved through solver_hooks.ModalNonlinearitySolver by the eigenfrequency study after its resonance
# snapshots (the solve flow lists their step: solve_flow._has_modal_nonlinearity); a new such feature joins it
MODAL_NONLINEARITY_FEATURES = ('duffing_coefficients',)
# features solved through solver_hooks.DispersionSweepSolver by the eigenfrequency study, likewise
# (solve_flow._has_dispersion_sweeps)
DISPERSION_SWEEP_FEATURES = ('bloch_bands',)


def azimuthal_order_of(settings_values):
    """azimuthal_order of resolved settings (0 when absent or unresolved)."""
    return int(settings_values.get(AZIMUTHAL_ORDER_SETTING, 0)) if settings_values else 0


def azimuthal_order_issues(vctx, physics_spec, path, settings_values):
    """Rules of an azimuthal_order m != 0 (symmetry 2.14): geometry axisymmetric on a Cartesian domain (errors), one m
    shared by every physics with the setting (a refusal; an info for a pair that reads one physics through
    ORDER_SPLIT_READERS features and shares no coupling; nothing for the heat_physics of a film), a
    warning naming the coupled partners, those of couplings with CouplingType.joint_modes left out (linear in the
    amplitudes of one order: exact)."""
    order = azimuthal_order_of(settings_values)
    if not order:
        return []
    issues = []
    if not is_axisymmetric(settings_values):
        issues.append(Issue('error', path, f"azimuthal_order {order} needs geometry 'axisymmetric' (an order of the "
                                           'angle about the rotation axis); set it to 0 for a planar solve'))
    if vctx.domain_map is not None and vctx.domain_map.mapped:
        issues.append(Issue('error', path, f'azimuthal_order {order} needs a Cartesian (r, z) domain, not the '
                                           f'{vctx.domain_map.grid_text} grid: set it to 0'))
    partners = sorted(_coupled_partner_names(vctx, physics_spec))
    read = {(feature.params or {}).get('heat_physics') for physics in vctx.spec.physics for feature in physics.features
            if feature.enabled and feature.type in ('light_heating', 'substrate_conductance')
            and isinstance(feature.params or {}, dict)}
    for other, other_type in known_physics(vctx.spec, vctx.registry):
        if other.name == physics_spec.name:
            continue
        if not holds_azimuthal_order(other_type):
            continue
        other_values = vctx.values(other_type.settings, other.settings)
        if other_values is None or not is_axisymmetric(other_values) or azimuthal_order_of(other_values) == order:
            continue
        other_order = azimuthal_order_of(other_values)
        if other.name in read and not other_order and other.name not in partners:
            continue                               # the film takes its matrices and adds the order itself
        shared = sorted(order_split_reads(physics_spec) & order_split_reads(other))
        if shared and other.name not in partners:
            issues.append(Issue('info', path, f"azimuthal_order {order} differs from that of '{other.name}' "
                                              f"({other_order}): allowed, both read '{shared[0]}' through "
                                              f"{' / '.join(sorted(ORDER_SPLIT_READERS))} and share no coupling (no "
                                              'field passes between the orders); a field derived value must read the '
                                              'fields of one of them (one reading both, or no field on their shared '
                                              'mesh, is refused: its ring angle would be ambiguous)'))
            continue
        issues.append(refusal_issue(
            vctx.spec, path, f"azimuthal_order {order} differs from that of '{other.name}' ({other_order}): field "
                             'derived values weight the rings of a model by one angle (pi at m != 0, 2 pi at m = 0); '
                             'only two physics that each read the same optical physics through '
                             f"{' / '.join(sorted(ORDER_SPLIT_READERS))} and share no coupling may differ",
            'every physics solves its own order and couplings hand amplitudes over as they are, without their angular '
            'patterns, so coupled results are unreliable; a derived value reading fields of both is still an error'))
    partners = sorted(_coupled_partner_names(vctx, physics_spec, joint_modes=False))
    if partners:
        issues.append(Issue('warning', path, f"azimuthal_order {order}: the coupling(s) to "
                                             f"{', '.join(repr(name) for name in partners)} exchange order-{order} "
                                             'amplitudes as they are; a product such as Joule heating or a '
                                             'temperature-dependent coefficient is no single azimuthal order'))
    return issues


def order_split_reads(physics_spec) -> set:
    """Names of the physics an axisymmetric physics reads through its enabled ORDER_SPLIT_READERS features."""
    names = set()
    for feature in physics_spec.features:
        param = ORDER_SPLIT_READERS.get(feature.type)
        if param is None or not feature.enabled or not isinstance(feature.params, dict):
            continue
        name = feature.params.get(param)
        if isinstance(name, str) and name:
            names.add(name)
    return names


def holds_azimuthal_order(physics_type) -> bool:
    """True when the type has the shared azimuthal_order setting (AZIMUTHAL_ORDER_PARAM, found by identity; the BOR EM
    types carry an order of their own and count 2 pi ring angles)."""
    return any(param is AZIMUTHAL_ORDER_PARAM for param in physics_type.settings)


# field derived-value operations that weight the (r, z) rings by ring_angle r_c (the field_access reductions; 'at',
# 'max' and 'min' read values only): ring_angle_conflict applies to these
RING_WEIGHTED_OPERATIONS = ('mean', 'integral', 'mode_volume', 'exceeded_level')


def ring_angle_conflict(ordered_angles, reads_fields, mesh_name) -> str:
    """'' when the axisymmetric physics holding the azimuthal_order setting whose rings one field derived value weighs
    ({physics: ring angle [rad]}: those whose fields the expression reads; reads_fields False: every one on mesh
    mesh_name, where an expression reading no field is evaluated) weigh alike, else the error text. They differ only
    for an ORDER_SPLIT_READERS pair (azimuthal_order_issues), and such a value must read the fields of one of them.
    The one rule of Session._ring_angle (raises the text) and validate (reports it at the derived value)."""
    if len(set(ordered_angles.values())) < 2:
        return ''
    listed = ', '.join(f"'{physics}' ({angle / math.pi:g} pi)" for physics, angle in ordered_angles.items())
    if reads_fields:
        return ('the expression reads the fields of axisymmetric physics whose azimuthal orders weigh the (r, z) rings '
                f'differently (ring angle 2 pi at m = 0, pi at m != 0): {listed}; read the fields of one of them per '
                'derived value')
    return (f"the expression reads no field, and the axisymmetric physics on mesh '{mesh_name}' weigh the (r, z) "
            f'rings differently (ring angle 2 pi at m = 0, pi at m != 0): {listed}; name a field of the physics '
            'whose rings it should weigh (e.g. add 0 * one of its fields)')


def _coupled_partner_names(vctx, physics_spec, joint_modes=True) -> set:
    """Names of the physics joined to physics_spec by an enabled coupling (either direction); joint_modes False: without
    couplings whose type has CouplingType.joint_modes."""
    left_out = set() if joint_modes else {kind.name for kind in vctx.registry.coupling_types() if kind.joint_modes}
    return {coupling.source if coupling.target == physics_spec.name else coupling.target
            for coupling in vctx.spec.couplings
            if coupling.enabled and coupling.type not in left_out
            and physics_spec.name in (coupling.source, coupling.target)}


def coupled_planar_partners(vctx, physics_spec):
    """Sorted names of the physics coupled to physics_spec by enabled couplings that are planar: their type has no
    'geometry' setting or it resolves to 'planar' (unknown partners and unresolvable settings are skipped)."""
    partner_names = _coupled_partner_names(vctx, physics_spec, joint_modes=False)      # joint modes: no field per cell
    physics_by_name = {physics.name: physics for physics in vctx.spec.physics}
    planar = []
    for name in sorted(partner_names):
        partner = physics_by_name.get(name)
        if partner is None:   # reported by the coupling checks
            continue
        try:
            partner_type = vctx.registry.physics_type(partner.type)
        except KeyError:
            continue
        if any(param.name == GEOMETRY_SETTING for param in partner_type.settings):
            partner_values = vctx.values(partner_type.settings, partner.settings)
            if partner_values is None or is_axisymmetric(partner_values):   # None: reported at that physics
                continue
        planar.append(name)
    return planar


def axisymmetric_issues(vctx, physics_spec, path, type_text, cross_prefix=None, axis_severity='warning',
                        axis_consequence=_AXIS_CONSEQUENCE):
    """(r, z) rules of a physics with geometry 'axisymmetric': features selecting x_lo (the axis), selected materials
    with <cross_prefix>_xy != 0 (error), and one warning naming the coupled planar partners. On a spherical domain
    only the partner warning (mapped_domain_issues has the axis faces and cross terms)."""
    issues = []
    mapped = vctx.domain_map is not None and vctx.domain_map.mapped
    for feature, entities in enabled_feature_entities(vctx, physics_spec) if not mapped else ():
        if 'x_lo' in entities or any(name in vctx.shapes and vctx.shapes[name].kind == 'line'
                                     and vctx.shapes[name].values['x0'] == vctx.shapes[name].values['x1'] == 0.0
                                     for name in entities):
            issues.append(Issue(axis_severity, feature_path(physics_spec, feature),
                                f'x_lo is the symmetry axis (r = 0) in axisymmetric geometry: {axis_consequence}'))
    if cross_prefix is not None and not mapped:
        for material_name in cross_term_materials(vctx, cross_prefix):
            issues.append(Issue('error', ('material', material_name),
                                f"material '{material_name}' sets {cross_prefix}_xy, which axisymmetric {type_text} "
                                f"'{physics_spec.name}' does not support (no cross term in (r, z)): remove it"))
    planar = coupled_planar_partners(vctx, physics_spec)
    if planar:
        issues.append(Issue('warning', path,
                            f"axisymmetric {type_text} is coupled to {', '.join(repr(name) for name in planar)}, which "
                            "solve(s) the drawing as a planar cut (no geometry 'axisymmetric'): their fields are applied "
                            'per cell as if they were rotationally symmetric too'))
    return issues


def antiperiodic_wrap(vctx) -> bool:
    """True on a polar domain with angle_wrap 'antiperiodic': the sign-flipping loop anchors a DiffusionSystem physics
    (its _has_anchor counts it; the build's anchor check confirms it per conducting region)."""
    window_map = vctx.domain_map
    return window_map is not None and window_map.angle_wrap == 'antiperiodic'


def mapped_domain_issues(vctx, physics_spec, perimeter_flux_types, cross_prefix):
    """Polar / spherical (and 1D) domain rules of a DiffusionSystem physics: no object-perimeter flux features
    (perimeter_flux_types) on 1D models and 3D sectors (2D polar / spherical grids weight them by the metric:
    perimeter_flux_weights, outline_pieces_of), no <cross_prefix>_xy materials, a warning per feature on a face
    without area (the origin, a spherical axis), an error per feature on a phi-wrapped face."""
    window_map = vctx.domain_map
    if window_map is None or not window_map.mapped:
        return []
    grid_text = (f'{window_map.grid_text} model' if window_map.line
                 else 'cylindrical (r, phi, z) sector' if vctx.spec.is_3d
                 else f"{window_map.kind} {'(r, theta)' if window_map.axisymmetric else '(r, phi)'} grid")
    issues = []
    zero_area_faces = window_map.zero_area_faces()
    wrapped_faces = window_map.wrapped_faces()
    for feature, selected in enabled_feature_entities(vctx, physics_spec):   # a bad selection: reported elsewhere
        if ((window_map.line or vctx.spec.is_3d) and feature.type in perimeter_flux_types
                and vctx.objects(feature.selection)):
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'object-perimeter fluxes are not available on the {grid_text} yet: select outer '
                                'faces only (a Temperature / Voltage on an object or a domain feature still works)'))
        on_wrap = [face for face in wrapped_faces if face in selected]
        if on_wrap:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"{' / '.join(on_wrap)} {'is' if len(on_wrap) == 1 else 'are'} joined by the domain's "
                                f"angle_wrap {window_map.angle_wrap!r} (the y_hi rays continue at y_lo): no boundary "
                                "there, so remove the face from the selection or set angle_wrap 'none'"))
        on_faces = [face for face in zero_area_faces if face in selected]
        if on_faces:
            issues.append(Issue('warning', feature_path(physics_spec, feature),
                                f"{', '.join(on_faces)} {'has' if len(on_faces) == 1 else 'have'} no area on the "
                                f'{grid_text} (the origin r = 0 or the rotation axis): {_AXIS_CONSEQUENCE}'))
    for material_name in cross_term_materials(vctx, cross_prefix):
        issues.append(Issue('error', ('material', material_name),
                            f"material '{material_name}' sets {cross_prefix}_xy, which the {grid_text} does not "
                            f"support (no cross term; {cross_prefix}_xx / _yy are the radial / angular components "
                            'there): remove it'))
    return issues


# ---- gas Params of the gas-film features (fem.squeeze_film; the rest and the checks: definition_gas_film) ----
FILM_GAP_PARAM = Param(
    'gap', 'float', 2e-6, label='Gap height', unit='m', min=0.0, min_exclusive=True,
    help='Uniform gas gap H to the fixed facing wall, << the footprint (MEMS 0.5-10 um); damping ~ 1 / H^3.',
    tip='Thickness of the thin gas layer between the vibrating surface and the fixed wall below or above it.\n\n'
        'Typical 1 to 10 micrometres.')
GAS_VISCOSITY_PARAM = Param(
    'viscosity', 'float', 1.81e-5, label='Gas viscosity', unit='Pa s', min=0.0, min_exclusive=True,
    help='Dynamic viscosity mu (air at 20 C: 1.81e-5), pressure-independent; slip reduces it to mu_eff.',
    tip='How viscous the gas is. Air at room temperature: 1.81e-5 Pa s.')
AMBIENT_PRESSURE_PARAM = Param(
    'ambient_pressure', 'float', 101325.0, label='Ambient pressure', unit='Pa', min=0.0,
    help='p_a, sets the film compressibility H / p_a; 0 = incompressible (pure damping, needs vents). From squeeze '
         'number sigma = 12 mu omega L^2 / (p_a H^2) ~ 1 (L = distance to a vent) damping falls and a gas spring '
         'appears. mean_free_path follows it only with mean_free_path_source pressure.',
    tip='Pressure of the surrounding gas.\n\n0 treats the gas as incompressible (damping only, no spring).')
GAS_SLIP_PARAM = Param(
    'slip', 'choice', 'veijola', label='Gas slip', choices=SLIP_MODELS,
    choice_labels=(('veijola', 'Rarefied gas (Veijola slip)'), ('none', 'No slip')),
    help='veijola: mu_eff = mu / (1 + 9.638 Kn^1.159), Kn = mean_free_path / gap (Veijola 1995, Kn <= 880, ~5 %); '
         'none: mu_eff = mu (continuum, Kn << 0.01).',
    tip='Rarefied gas: the gas slips on the walls of a narrow gap or at low pressure, which lowers the damping.\n\n'
        'No slip: the continuum gas of a wide gap.')
MEAN_FREE_PATH_PARAM = Param(
    'mean_free_path', 'float', 68e-9, label='Mean free path', unit='m', min=0.0, visible_if=(('slip', ('veijola',)),),
    help='At the ambient pressure, ~1 / p_a (air: 68e-9 at 101325 Pa, 6.8e-6 at 1013 Pa).',
    tip='Average distance a gas molecule travels between collisions; about 68 nanometres for air at 1 atm, longer at '
        'lower pressure.')
