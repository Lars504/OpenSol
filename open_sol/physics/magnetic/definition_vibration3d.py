"""Model-layer definition of the 'magnetostrictive_vibration_3d' physics type (solver_vibration3d.
MagnetostrictiveVibrationPhysics3D: small vibrations of a magnetostrictive structure about a static magnetic bias, one
monolithic (u, A) system on tetrahedra): settings, features, validation, estimates and the self-test loader. Settings,
materials and coil drive Params are those of the 2D type (definition_vibration). Registered by definition.register
(magnetic)."""
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.constants import FACES_3D, TETRAHEDRON_MESH
from ...core.harmonic_probe import harmonic_probe_result
from ...core.memory_estimate import (BOOL_BYTES, COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES, MemoryEstimate)
from ...core.mirror import mirror_faces
from ...model.definition_bem_exterior import selected_entities
from ...model.definition_helpers import (DISCRETIZATION_PARAM, DISCRETIZATION_SETTING, element_order,
                                         enabled_feature_entities, evaluates_to, face_conflicts, held_face_issues,
                                         linear_solver_cudss, merged_materials, mirror_feature_issues, superlu_sized,
                                         validate_points_inside)
from ...model.definition_infinite import infinite_elements_feature_type
from ...model.geometry import material_paint_order, material_selections
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, STATIONARY_STUDY, FeatureType, Issue,
                             Param, PhysicsType, feature_path)
from ...solvers.arpack_shift_invert import LANCZOS_APPLICATIONS_PER_BASIS, arnoldi_basis_size
from ...solvers.direct_estimates import SPLU_VECTOR_3D_WARN_UNKNOWNS, joined_entries, mesh_factor_entries
from ...solvers.host_direct import host_library_remedy
from ..harmonic_direct import cudss_ldlt_estimate_items, host_ldlt_factor_items
from ..mechanics.definition_beam import resonance_table_feature
from ..mechanics.definition_common import modal_resonance_count
from ..mechanics.definition_unset import VIBRATION_UNSET_VALUES
from .coils_general3d import coil_path, coil_path_params
from .definition3d import MAGNETOSTATICS_3D_MATERIAL_PROPERTIES
from .definition_ac3d import (MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES, MAGNETIC_AC_3D_LINEAR_ROLE, NEDELEC_FACE_FEATURES,
                              coil_memory_3d, nedelec_coil_terminal_issues, nedelec_mirror_issues,
                              validate_external_field_3d)
from .definition_curie import IGNORED_CURIE
from .definition_magnets import IGNORED_MAGNET_LAW_NO_REMANENCE
from .definition_vibration import (COIL_DRIVE_PARAMS, PHASE_PARAM, TONE_PARAM, VIBRATION_MATERIAL_PROPERTIES,
                                   VIBRATION_SETTINGS, ignored_curve_issues, open_coil_issues, small_signal_params,
                                   two_tone_mixing_feature, vibration_coil_result)
from .infinite_elements import (INFINITE_CENTRE_NOTE, INFINITE_MIRROR_REASON, NEDELEC_DOFS_PER_ELEMENT,
                                has_external_field, has_infinite_elements, nedelec_layer_issues)
from .materials import SATURATION_ARRAY
from .vibration_common import MAGNETOSTRICTION_ARRAYS, MIXING_PRODUCTS, TONES
from .vibration_fields3d import FIELD_INFOS, MATERIAL_SCHEMA, PROBE_UNITS, TYPE_NAME

_TYPE_2D = 'magnetostrictive_vibration'
_GRIDS = (TETRAHEDRON_MESH,)
_AXES = 'xyz'
_MECHANICAL_HOLDS = frozenset({'fixed', 'roller', 'symmetry', 'antisymmetry'})
_BIAS_UNITS = {**{f'u_{axis}': 'm' for axis in _AXES}, **{f'B_{axis}': 'T' for axis in _AXES}}
# stored entries per row of the coupled operator where every element is solid (uncalibrated: neighbour counts of a
# typical tetrahedron mesh, linear / quadratic) and the local width of a solid element (3 u + A dofs)
_ROW_ENTRIES = {1: 56.0, 2: 110.0}
_LOCAL_DOFS = {1: 18, 2: 50}
_CHUNK_ELEMENTS = 1000          # fem.assembly3d.CHUNK_ELEMENTS: elements per assembly block
_NEWTON_GUESS = 5               # bias iterations
_MIXING_SOLVES = 2 + len(MIXING_PRODUCTS)   # factorisations of a two_tone_mixing: both tones and every product

# ---- settings ----
_SHARED_SETTINGS = {param.name: param for param in VIBRATION_SETTINGS}
_SETTINGS = (
    DISCRETIZATION_PARAM,
    Param('gauge_regularization', 'float', 1e-6, label='Gauge regularisation', unit='1', min=0.0, min_exclusive=True,
          max=1e-2,
          help='A in non-conducting regions is fixed only up to a gradient: the bias and the small-signal operator add '
               'alpha int A . W dV everywhere, alpha = this x nu0 / L^2 (L the window diagonal), a relative change of '
               'the magnetic part of order this value x the relative permeability. The loads are orthogonal to '
               'gradients and the material law sees curl A only, so B, u and the impedances do not depend on the '
               'gauge. Raise it (1e-4) only when the factorisation reports a singular matrix.',
          tip='Small number that makes the vector potential unique in insulators. Keep the default.'),
    _SHARED_SETTINGS['frequency'], _SHARED_SETTINGS['target_frequency'], _SHARED_SETTINGS['rayleigh_alpha'],
    _SHARED_SETTINGS['rayleigh_beta'],
    replace(_SHARED_SETTINGS['nonlinear_tolerance'], default=1e-8,
            help='Bias Newton loop: converged when the steps of the displacement and of the flux density (int |curl '
                 'A|^2) are each <= this x their state, or the diagonally scaled residual <= this x its first value.'),
    _SHARED_SETTINGS['nonlinear_max_iterations'], _SHARED_SETTINGS['blocked_impedance'],
)

# ---- material vocabulary: the 2D type's, with the three axes of mu_dc and sigma_dc ----
_STATIC_3D = tuple(param for param in MAGNETOSTATICS_3D_MATERIAL_PROPERTIES
                   if param.name in ('mu_dc', 'mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz', SATURATION_ARRAY,
                                     'use_library_curve'))
_ELECTROMAGNETIC = _STATIC_3D + MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES
_ELECTROMAGNETIC_NAMES = frozenset(param.name for param in _ELECTROMAGNETIC)
_MATERIAL_PROPERTIES = (*(param for param in VIBRATION_MATERIAL_PROPERTIES if param.name not in _ELECTROMAGNETIC_NAMES),
                        *_ELECTROMAGNETIC)
_OPERATOR_PROPERTY_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES)


# ---- feature callbacks ----
def _triple(values, prefix, suffix='') -> tuple:
    return tuple(values[f'{prefix}_{axis}{suffix}'] for axis in _AXES)


def _apply_coil(ctx, solver, feature_spec, values, selection):
    return solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), values['axis'], values['turns'],
                           values['current_bias'], values['current'], values['phase'], drive=values['drive'],
                           voltage=values['voltage'], resistance=values['resistance'], path=coil_path(values),
                           tone=values['tone'])


def _validate_coil(vctx, physics_spec, feature_spec, values):
    return [*nedelec_coil_terminal_issues(vctx, physics_spec, feature_spec, values),
            *open_coil_issues(vctx, physics_spec, feature_spec, values)]


def _face_setter(kind):
    def apply_faces(ctx, solver, feature_spec, values, selection):
        solver.set_boundary(ctx.boundary_faces(selection.entities), kind)
    return apply_faces


def _apply_magnetic_field(ctx, solver, feature_spec, values, selection):
    solver.set_boundary(ctx.boundary_faces(selection.entities), 'magnetic_field', _triple(values, 'H', '_bias'),
                        _triple(values, 'H'), values['phase'], values['tone'])


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    solver.set_external_field(_triple(values, 'B', '_bias'), _triple(values, 'B'), values['phase'], values['tone'])


def _validate_external_field(vctx, physics_spec, feature_spec, values):
    """validate_external_field_3d of the bias field and of the small-signal field (its problems once each)."""
    issues = []
    bias = {f'B_{axis}': values.get(f'B_{axis}_bias', 0.0) for axis in _AXES}
    for field in (values, bias):
        issues += [issue for issue in validate_external_field_3d(vctx, physics_spec, feature_spec, field)
                   if issue not in issues]
    return issues


# ---- infinite elements ----
_INFINITE_DESCRIPTION = (
    'Infinite-element domain (3D edge elements): the selected domain objects form a layer around the modelled '
    "region (a frame of boxes for 'cartesian', a spherical or cylindrical shell for the others, e.g. a difference "
    'of two spheres) whose coordinates are stretched onto the unbounded exterior, so the magnetic field around the '
    'solid and its coils is that of open space without a large air box. Map: depth s into the layer from its inner '
    'surface -> s P / (P - s), P = pole_distance (0 = the layer thickness: the outer surface at infinity, the '
    "default; a larger P puts it at the finite distance w P / (P - w)). 'cartesian' stretches each axis beyond the "
    "inner box (faces without a layer, e.g. mirror planes, are not stretched); 'cylindrical' radially about the "
    "line through the centre along `axis` plus the end caps; 'spherical' radially about the centre. The inner "
    'surface of a radial layer must be a sphere / cylinder about the centre (else refused at build, overridable by '
    "model_check); three elements across the layer or more. In the layer A is the covariant pullback F^T A' (F = "
    "dx'/dx), B' = F curl A / det F, dV' = det F dV, at a rule 2 degrees higher; the tangential A of the outer "
    'surface is held at 0 and the elements beyond it leave the solve. The layer joins the coupled system, so the '
    'bias, the small-signal response at every frequency (no displacement current: the exterior is static), the '
    'impedances and the eigenfrequencies all see the open space. It is source-free, non-conducting linear air '
    'without a solid: mu_dc = 1 (up to 1e-3 off it a warning; further off refused, overridable by model_check '
    'without an applied field), no youngs_modulus, no sigma_dc, no coil (winding or its opening), no '
    'magnetic_field face; window faces on its outer surface stay magnetic insulation. With external_field the '
    'field is applied at infinity, bias and small signal: the unknown is the total A in the modelled region and '
    'the reduced one (total minus A0 = B x (r - c) / 2, c = the layer centre) in the layer; insulation faces the '
    'layer does not reach hold A0, a natural face of the layer must be crossed normally by the field (build error) '
    'and the centre lies on every mirror plane. bias_energy includes the exterior (with external_field the energy '
    'of the reduced field there). B in the layer reads curl A of the drawn coordinates (equal to the field at the '
    'inner surface, not the physical field deeper in; with external_field the reduced one), H reads 0; a B probe '
    'there warns. One per physics.')
_LAYER_FORBIDDEN = ('youngs_modulus', *(param.name for param in MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES))


def _infinite_issues(vctx, physics_spec, feature_spec, values, path) -> list:
    """The edge-element rules (coils sharing objects with the layer) and a solid or conducting material painting a layer
    object (errors: the build refuses them); warnings: a magnetic_field face, and beside an external field a perfect
    magnetic conductor face it runs along, which the build refuses where the layer reaches them."""
    issues = nedelec_layer_issues(vctx, physics_spec, feature_spec, values, path, domain_features=('vibration_coil',))
    layer = selected_entities(vctx.spec, feature_spec.selection) - {'all'}
    selections = material_selections(vctx.spec)
    painted = {}   # layer object -> index of the material selected last for it
    for index in material_paint_order(selections):
        for name in layer if 'all' in selections[index] else layer & set(selections[index]):
            painted[name] = index
    materials = merged_materials(vctx)
    for index in sorted(set(painted.values())):
        material, properties, _ = materials[index]
        found = [name for name in _LAYER_FORBIDDEN if evaluates_to((properties or {}).get(name), vctx.parameters,
                                                                   lambda value: value != 0.0)]
        if found:
            names = ', '.join(sorted(name for name, winner in painted.items() if winner == index))
            issues.append(Issue('error', path, f"material '{material.name}' ({', '.join(found)}) fills {names} of the "
                                               'infinite-element layer, which must be air (no solid, no conductor): '
                                               'give those objects an air material and keep the solid inside'))
    external = vctx.registry.physics_type(physics_spec.type).feature_type('external_field').params
    applied = [vctx.values(external, feature.params) or {}   # None: reported by the parameter checks
               for feature in physics_spec.features if feature.enabled and feature.type == 'external_field']
    for feature, faces in enabled_feature_entities(vctx, physics_spec, {'magnetic_field',
                                                                        'perfect_magnetic_conductor'}):
        if feature.type == 'magnetic_field':
            text = 'its load is not built on the stretched layer'
        else:
            along = {face for face in FACES_3D if face in faces for field in applied for axis in _AXES
                     if axis != face[0] and (field.get(f'B_{axis}') or field.get(f'B_{axis}_bias'))}
            if not along:
                continue
            text = f"the external field runs along {', '.join(sorted(along))}"
        issues.append(Issue('warning', path, f"{feature.type} '{feature.name}': {text}, so the build refuses the model "
                                             'if the infinite-element layer reaches that face (the drawn shell ends '
                                             'on it); keep the face clear of the layer or make it magnetic '
                                             'insulation'))
    return issues


def _infinite_memory(values, n_selected_cells, mesh):
    """Host bool masks of the layer, its inner region and outside (per element) and, an upper figure, the vectors of an
    external field applied at infinity: bias lift and layer force (float64), small-signal lift per tone
    (complex128), per Nedelec dof. The layer's blocks are chunks of the assembly (24 rule points x 20 dofs: below a
    solid chunk)."""
    elements = int(getattr(mesh, 'n_elements', 0))
    return MemoryEstimate.from_items(host_items=(
        ('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements),
        ('infinite-element applied-field lifts and layer force (host)',
         (2 * FLOAT64_BYTES + len(TONES) * COMPLEX128_BYTES) * NEDELEC_DOFS_PER_ELEMENT * elements)))


_INFINITE_ELEMENTS = infinite_elements_feature_type(
    three_d=True,
    summary='Turns the selected outer layer of the model into open space reaching to infinity, so the magnetic field '
            'around the vibrating part and its coils spreads out freely and little air has to be drawn.',
    description=_INFINITE_DESCRIPTION, centre_note=INFINITE_CENTRE_NOTE, mirror_reason=INFINITE_MIRROR_REASON,
    centred_on_mirrors=has_external_field, validate=_infinite_issues, memory_estimate=_infinite_memory)


def _apply_fixed(ctx, solver, feature_spec, values, selection):
    solver.add_fixed(feature_spec.name, ctx.boundary_faces(selection.entities))


def _apply_roller(ctx, solver, feature_spec, values, selection):
    for face in selection.outer_faces:
        solver.add_roller(feature_spec.name, face)


def _mirror_setter(sign):
    def apply_plane(ctx, solver, feature_spec, values, selection):
        for face in selection.outer_faces:
            solver.add_mirror_plane(feature_spec.name, face, sign)
    return apply_plane


def _validate_mirror(vctx, physics_spec, feature_spec, values):
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS)


def _apply_boundary_load(ctx, solver, feature_spec, values, selection):
    solver.add_boundary_load(feature_spec.name, ctx.boundary_faces(selection.entities), _triple(values, 't', '_bias'),
                             _triple(values, 't'), values['phase'], values['tone'])


def _point(ctx, feature_spec, selection) -> tuple:
    if len(selection.objects) != 1:
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return ctx.point_position(selection.objects[0])


def _apply_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_probe(feature_spec.name, _point(ctx, feature_spec, selection), values['quantity'])


def _probe_result(session, solver, probe, feature_spec, options):
    return harmonic_probe_result(probe.record)


def _apply_bias_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_bias_probe(feature_spec.name, _point(ctx, feature_spec, selection))


def _bias_probe_result(session, solver, probe, feature_spec, options):
    values = solver.bias_values(probe)
    rows = [[name, values[name], unit] for name, unit in _BIAS_UNITS.items()]
    return {'kind': 'table', 'columns': ['quantity', 'value', 'unit'], 'units': ['', '', ''], 'rows': rows, **values}


def _apply_mixing(ctx, solver, feature_spec, values, selection):
    return solver.add_mixing(feature_spec.name, _point(ctx, feature_spec, selection), values['frequency_1'],
                             values['frequency_2'])


_FEATURES = (
    FeatureType('vibration_coil', 'Coil', 'source', 'domain', result_kind='xy',
                params=(Param('axis', 'choice', 'z', label='Coil axis', choices=tuple(_AXES),
                              help='Axis the winding circles (currents > 0 counter-clockwise seen from +axis).',
                              tip='Direction of the coil axis.'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1,
                              help='Stranded turns, spread over the winding; no eddy current flows in it.',
                              tip='Number of wire turns in the winding.'),
                        *COIL_DRIVE_PARAMS, PHASE_PARAM, TONE_PARAM, *coil_path_params()),
                summary='A stranded winding with a DC bias current and a small AC part driven by a current or a '
                        'voltage.',
                description='Winding objects closed around a hole in every section normal to the axis inside the '
                            'window, or any shape with a computed path (as the magnetic_fields_ac_3d coil). A winding '
                            'reaching a mirror plane joins its image in series (mirror_factor). '
                            "Result 'xy' versus frequency: impedance (induced voltage / I of the unfolded coil, "
                            'without any resistance), impedance_blocked (u held at 0 at the same coil currents, '
                            'setting blocked_impedance), motional_impedance (their difference) and admittance = 1 / '
                            'impedance, each _re / _im / _abs / _phase [Ohm, S]. Voltage-driven also the solved '
                            'current (series current_re / _im / _abs / _phase [A]). Extras bias_flux_linkage [Wb], '
                            'mirror_factor, turns and the given drive. Impedances are NaN for a coil whose own drive '
                            'is 0.',
                apply=_apply_coil, result=vibration_coil_result, memory_estimate=coil_memory_3d,
                validate=_validate_coil, grids=_GRIDS),
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the magnetic field run along the selected domain faces, as on a far boundary. Every '
                        'face without another condition has it.',
                description='n x A = 0 on the selected outer faces (with an external_field: n x A = n x A0 of the '
                            'applied field), bias and small signal: B . n = 0. The default of every outer face no '
                            f'other magnetic feature sets (unlike the 2D {_TYPE_2D}, whose unset faces are natural). '
                            'The displacement stays free.',
                apply=_face_setter('insulation'), grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected domain faces at right angles.',
                description='n x H = 0 on the selected outer faces (natural condition), e.g. a face against ideal '
                            'iron. The displacement stays free. Not a mirror plane (symmetry is).',
                apply=_face_setter('perfect_magnetic_conductor'), grids=_GRIDS),
    FeatureType('magnetic_field', 'Applied magnetic field', 'boundary_condition', 'boundary', allow_interior=False,
                params=small_signal_params(tuple((f'H_{axis}', 'A/m', f'H {axis}') for axis in _AXES),
                                           'tangential field H') + (PHASE_PARAM, TONE_PARAM),
                summary='Applies a tangential magnetic field on outer faces.',
                description='Natural load n x H = n x H_applied on the selected outer faces (only the tangential '
                            'component acts); not on a mirror plane. Features of different `tone` add up on a shared '
                            'face, bias included; of one tone the last one wins there.',
                apply=_apply_magnetic_field, grids=_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=small_signal_params(tuple((f'B_{axis}', 'T', f'B {axis}') for axis in _AXES),
                                           'uniform applied flux density') + (PHASE_PARAM, TONE_PARAM),
                summary='Applies a uniform magnetic field, held at the domain faces.',
                description="Uniform applied flux density, bias and small signal, selection 'all' only, one per `tone` "
                            '(they add up, bias included): every insulation face holds n x A0, A0 = B x (r - c) / 2, '
                            'c the window centre. '
                            'Beside mirror planes both parts must fit each plane: normal to a symmetry plane, along an '
                            'antisymmetry plane. Beside infinite_elements the field is applied at infinity instead (c '
                            'the layer centre), so the solid distorts it as in open space.',
                apply=_apply_external_field, validate=_validate_external_field, grids=_GRIDS),
    _INFINITE_ELEMENTS,
    FeatureType('fixed', 'Fixed', 'boundary_condition', 'boundary',
                summary='Holds the solid in place (u = 0).',
                description='u = 0 on the selected outer or object faces, bias and small signal.',
                apply=_apply_fixed, grids=_GRIDS),
    FeatureType('roller', 'Roller', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Holds the normal displacement of an outer face (the solid slides along it).',
                description='u_n = 0 on the selected outer faces (u_x on x faces, u_y on y faces, u_z on z faces); the '
                            'magnetic condition of the face is unchanged.',
                apply=_apply_roller, grids=_GRIDS),
    FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Mirror plane where the magnetic field crosses at right angles: only one side needs to be '
                        'drawn; totals count both.',
                description='u_n = 0 and n x H = 0 on the selected outer faces, which become model mirror planes '
                            '(tangential A and J even, B normal to the face), e.g. the midplane of a coil normal to '
                            'its axis. Coils reaching it add their image in series, the bias energy doubles.',
                apply=_mirror_setter(1), validate=_validate_mirror, grids=_GRIDS),
    FeatureType('antisymmetry', 'Antisymmetry (field tangential)', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Mirror plane where the magnetic field runs along the face: only one side needs to be drawn; '
                        'totals count both.',
                description='u_n = 0 and n x A = 0 on the selected outer faces, which become model mirror planes '
                            '(tangential A and J odd, B along the face), e.g. a plane through the axis of a rod and '
                            'its coil. The strain does not change sign with B, so the solid mirrors as on a symmetry '
                            'plane. Coils reaching it add their image in series, the bias energy doubles.',
                apply=_mirror_setter(-1), validate=_validate_mirror, grids=_GRIDS),
    FeatureType('boundary_load', 'Boundary load', 'boundary_condition', 'boundary',
                params=small_signal_params(tuple((f't_{axis}', 'Pa', f'Traction {axis}') for axis in _AXES),
                                           'traction') + (PHASE_PARAM, TONE_PARAM),
                summary='Applies a static and a small-signal force per area on faces of the solid.',
                description='Traction t [Pa] on the selected outer or object faces; every one must bound a solid '
                            'element (youngs_modulus > 0).',
                apply=_apply_boundary_load, grids=_GRIDS),
    FeatureType('vibration_probe', 'Vibration probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('quantity', 'choice', 'u_z', label='Quantity', choices=tuple(PROBE_UNITS),
                              help='Small-signal phasor at the point: u, velocity j omega u (the point must lie on the '
                                   'solid) or B in the element holding the point.',
                              tip='Which small-signal quantity to record.'),),
                result_kind='xy', summary='Records a small-signal phasor at a point versus frequency.',
                description="Result 'xy' versus frequency: <quantity>_re / _im / _abs / _phase.",
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=_GRIDS),
    FeatureType('bias_probe', 'Bias probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='table', summary='Reports the static bias at a point.',
                description="Result 'table' [quantity, value, unit] of u_x, u_y, u_z (NaN off the solid), B_x, B_y, "
                            'B_z of the bias (extras by name).',
                apply=_apply_bias_probe, result=_bias_probe_result, validate=validate_points_inside, grids=_GRIDS),
    two_tone_mixing_feature(_apply_mixing, 'u_x, u_y, u_z (NaN off the solid), B_x, B_y, B_z', _GRIDS),
    resonance_table_feature(_GRIDS),
)


# ---- validation ----
def _unheld_axes(vctx, physics_spec) -> list:
    """Axes along which no enabled mechanical hold stops the solid (fixed: all three; the others: the face normal)."""
    held = set()
    for feature, entities in enabled_feature_entities(vctx, physics_spec, _MECHANICAL_HOLDS):
        held.update(_AXES if feature.type == 'fixed' else (face[0] for face in FACES_3D if face in entities))
    return [axis for axis in _AXES if axis not in held]


def _tone(feature) -> str:
    return str(feature.params.get('tone', TONES[0])) if isinstance(feature.params, dict) else TONES[0]


def _face_conflicts(vctx, physics_spec, path) -> list:
    """face_conflicts among the features that replace each other: magnetic_field features of different tones add up."""
    fields = [feature for feature in physics_spec.features if feature.enabled and feature.type == 'magnetic_field']
    issues = []
    for tone in dict.fromkeys(map(_tone, fields)) or (TONES[0],):
        kept = [feature for feature in physics_spec.features
                if feature.type != 'magnetic_field' or _tone(feature) == tone]
        issues += [issue for issue in face_conflicts(vctx, replace(physics_spec, features=kept),
                                                     NEDELEC_FACE_FEATURES, path) if issue not in issues]
    return issues


def _validate(vctx, physics_spec, settings_values):
    """Supports (every axis in an eigenfrequency study), mirror planes, one external field per tone, face conflicts,
    ignored B-H tables, the solver node and the size on a host factor."""
    path = ('physics', physics_spec.name)
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    issues = nedelec_mirror_issues(vctx, physics_spec, TYPE_NAME)
    issues.extend(held_face_issues(vctx, physics_spec, ('fixed',), ('boundary_load',), 'the displacement'))
    if not any(feature.type in _MECHANICAL_HOLDS for feature in enabled):
        issues.append(Issue('error', path, 'no fixed, roller, symmetry or antisymmetry feature: the solid can move as '
                                           'a rigid body (a singular stiffness)'))
    elif vctx.study_type == EIGENFREQUENCY_STUDY and (unheld := _unheld_axes(vctx, physics_spec)):
        issues.append(Issue('error', path, f"nothing holds the solid along {', '.join(unheld)}: it slides as a rigid "
                                           'body, a mode at 0 Hz about a bias that is not unique. Add a fixed face, or '
                                           'rollers / mirror planes on outer faces normal to every axis (a free part '
                                           'is solved from its mirror planes)'))
    tones = {}   # tone -> the external_field that has it
    for feature in enabled:
        if feature.type == 'external_field' and tones.setdefault(_tone(feature), feature) is not feature:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"external_field '{feature.name}' has tone '{_tone(feature)}' like "
                                f"'{tones[_tone(feature)].name}': at most one external field per tone"))
    issues.extend(_face_conflicts(vctx, physics_spec, path))
    issues.extend(ignored_curve_issues(vctx, physics_spec, TYPE_NAME))
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {TYPE_NAME} factorises host matrices: "
                                           'use a host direct or cuDSS back end, or Automatic'))
    mesh = vctx.mesh
    if (mesh is not None and mesh.kind == TETRAHEDRON_MESH and settings_values
            and superlu_sized(vctx, physics_spec, _unknowns(settings_values, mesh))):
        unknowns = _unknowns(settings_values, mesh)   # an upper figure: the build refuses on the free ones
        if unknowns > SPLU_VECTOR_3D_WARN_UNKNOWNS:
            issues.append(Issue('warning', path, f'up to {unknowns:,} complex unknowns: the host direct factor needs '
                                                 'many GB and minutes (refused beyond its limit); use linear elements, '
                                                 'a coarser mesh or cuDSS on the gpu backend, '
                                                 f'or {host_library_remedy()}'))
    return issues


# ---- factory ----
def _create(ctx, physics_spec, values):
    from .solver_vibration3d import MagnetostrictiveVibrationPhysics3D   # lazy: no solver code at definition import
    solver = MagnetostrictiveVibrationPhysics3D(
        ctx.domain, discretization=values[DISCRETIZATION_SETTING], gauge_regularization=values['gauge_regularization'],
        frequency=values['frequency'], target_frequency=values['target_frequency'],
        rayleigh_alpha=values['rayleigh_alpha'], rayleigh_beta=values['rayleigh_beta'],
        nonlinear_tolerance=values['nonlinear_tolerance'],
        nonlinear_max_iterations=values['nonlinear_max_iterations'], blocked_impedance=values['blocked_impedance'],
        linear_solver=ctx.solvers(physics_spec.name)['linear'])
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))   # before the coils: their image factors
    return solver


# ---- estimates ----
def _unknowns(settings_values, mesh) -> int:
    """3 u per Lagrange dof and the Nedelec dofs of the whole mesh (an upper figure: held ones and u off the solid
    leave the solve); faces by Euler when the estimate has none."""
    nodes, edges = int(mesh.n_nodes), int(mesh.n_edges)
    if element_order(settings_values) == 1:
        return 3 * nodes + edges
    faces = int(getattr(mesh, 'n_faces', 0)) or edges + int(mesh.n_elements) - nodes + 1
    return 3 * (nodes + edges) + 2 * (edges + faces)


def _voltage_driven_coils(context) -> int:
    return sum(feature.enabled and feature.type == 'vibration_coil' and isinstance(feature.params, dict)
               and feature.params.get('drive') == 'voltage' for feature in context.physics_spec.features)


def _mixings(context) -> int:
    """two_tone_mixing features this study solves (stationary only)."""
    if context.spec.study.type != STATIONARY_STUDY:
        return 0
    return sum(feature.enabled and feature.type == 'two_tone_mixing' for feature in context.physics_spec.features)


def _eigen_basis(unknowns, context) -> tuple:
    """(modes, Lanczos vectors) of an eigenfrequency study (from its settings: the memory estimate has no counts)."""
    modes = modal_resonance_count(context)
    return modes, arnoldi_basis_size(modes, unknowns)


def _memory_estimate(settings_values, mesh, context):
    """Host: the six operator parts on the full and on the free pattern with the summed operator, one assembly chunk,
    the dof maps, the complex factor (a second one with blocked_impedance; eigenfrequency: one real factor, the inertia
    and the Lanczos and mode vectors); cuDSS: its device groups (uncalibrated)."""
    order = element_order(settings_values)
    unknowns = _unknowns(settings_values, mesh)
    entries = int(_ROW_ENTRIES[order] * unknowns)
    eigen = context.spec.study.type == EIGENFREQUENCY_STUDY
    factors = 2 if settings_values.get('blocked_impedance', True) and not eigen else 1
    columns = 0 if eigen else _voltage_driven_coils(context)   # every coil is open in the modes
    local = _LOCAL_DOFS[order]
    built = (('magnetostrictive_vibration_3d: operator parts, pattern and complex sums (host CSR)',
              (2 * 6 * FLOAT64_BYTES + 4 * INT64_BYTES + 2 * COMPLEX128_CSR_ENTRY_BYTES) * entries),
             ('magnetostrictive_vibration_3d: assembly blocks of one element chunk (host)',
              10 * local * local * FLOAT64_BYTES * min(_CHUNK_ELEMENTS, int(mesh.n_elements))),
             ('magnetostrictive_vibration_3d: dof maps and vectors (host)',
              2 * local * INT64_BYTES * int(mesh.n_elements)
              + (8 + 3 * (len(TONES) - 1)) * COMPLEX128_BYTES * unknowns))   # held, load, traction per tone
    if _mixings(context):   # two tones, six bilinear sources, their five loads, solution, right-hand side
        built += (('magnetostrictive_vibration_3d: two-tone mixing states and sources (host)',
                   (2 + 6 + len(MIXING_PRODUCTS) + 2) * COMPLEX128_BYTES * unknowns),)
    if columns:   # block, its solver copy, solutions
        built += (('magnetostrictive_vibration_3d: voltage-driven coil solves (host)',
                   3 * (1 + columns) * COMPLEX128_BYTES * unknowns),)
    if eigen:
        modes, basis = _eigen_basis(unknowns, context)
        built += (('magnetostrictive_vibration_3d: eigen solve (inertia, Lanczos basis and mode vectors, host)',
                   FLOAT64_CSR_ENTRY_BYTES * entries + FLOAT64_BYTES * (basis + 2 * modes) * unknowns),)
    value_bytes, value_text = (FLOAT64_BYTES, 'float64') if eigen else (COMPLEX128_BYTES, 'complex128')
    moving = 3 * (int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0))
    fill = joined_entries(mesh_factor_entries(mesh, order, moving, 3),
                          mesh_factor_entries(mesh, order, unknowns - moving, element='nedelec'))
    factor_items = tuple((label, factors * size) for label, size in host_ldlt_factor_items(
        context, f'magnetostrictive_vibration_3d: LU factors ({value_text}, counted fill)', fill, unknowns, entries,
        value_bytes=value_bytes))
    return MemoryEstimate.from_items(host_items=built + factor_items, **cudss_ldlt_estimate_items(
        context, unknowns, entries, _OPERATOR_PROPERTY_NAMES, value_bytes=value_bytes, dimensions=3))


def _time_estimate(settings_values, mesh, context):
    """Assembly of the bias iterations (host numpy over the element chunks) and the factors and solves of the bias and
    of every frequency (with blocked_impedance two each), of the two tones and five products of each two_tone_mixing
    or of the eigen solve (one real factor); post-processing is not estimated."""
    order = element_order(settings_values)
    unknowns = float(_unknowns(settings_values, mesh))
    eigen = context.spec.study.type == EIGENFREQUENCY_STUDY
    if context.spec.study.type == FREQUENCY_RESPONSE_STUDY:
        frequencies = float(context.count('harmonic_points', 1) or 1)
    else:
        frequencies = 1.0 if settings_values.get('frequency', 0.0) else 0.0
    mixings = _mixings(context)
    factors = (_NEWTON_GUESS + frequencies * (2.0 if settings_values.get('blocked_impedance', True) else 1.0)
               + float(_MIXING_SOLVES * mixings))
    solves, columns = factors, _voltage_driven_coils(context)
    if eigen:
        modes, basis = _eigen_basis(int(unknowns), context)
        factors, columns = _NEWTON_GUESS + 1.0, 0
        solves = _NEWTON_GUESS + LANCZOS_APPLICATIONS_PER_BASIS * basis + modes
    local = _LOCAL_DOFS[order]
    points = 14 if order == 2 else 4
    # K = S^T (C S) over 9 strain / flux rows per rule point: about local x 9 x points x local reads per element
    stream = local * local * 9 * points * FLOAT64_BYTES * int(mesh.n_elements)
    # (an infinite-element layer's elements, 20 x 20 x 3 x 24, stay below that figure)
    assembly = te.TimeEstimate((te.TimeItem(
        'magnetostrictive_vibration_3d: element assembly of the bias iterations', 'solve',
        _NEWTON_GUESS + 1.0 + mixings,   # a pass of the mixing sources at the figure of a tangent pass
        'guess', (te.HostStream(stream), te.PythonCalls(100 * np.ceil(int(mesh.n_elements) / _CHUNK_ELEMENTS)))),),
        not_estimated=('element fields and law means of the shown state',) + (
            ('coordinate map of the infinite-element layer at its rule points (every assembly pass)',)
            if has_infinite_elements(context.physics_spec) else ()))
    on_host = {} if linear_solver_cudss(context.solvers) else {'backend': 'cpu'}
    linear = context.solver_work('linear', unknowns=unknowns, nnz=_ROW_ENTRIES[order] * unknowns,
                                 value_bytes=FLOAT64_BYTES if eigen else COMPLEX128_BYTES, dimensions=3,
                                 solves=solves, solves_kind='guess', factorizations=factors,
                                 factorizations_kind='guess', rhs=1.0 + columns, **on_host)
    return te.combine((assembly, linear))


def _scalar_outputs(settings_values, physics_spec):
    return ('bias_energy',)


MAGNETOSTRICTIVE_VIBRATION_3D = PhysicsType(
    name=TYPE_NAME,
    label='Magnetostrictive vibration (3D)',
    default_instance_name='magnetostrictive',
    group='electrical',
    summary='Small vibrations of a magnetostrictive part about a DC magnetic bias in 3D: frequency response, coil '
            'impedance with its motional part, bias-dependent resonances (Delta-E effect) and two-tone mixing.',
    description='One monolithic system of the displacement u (P1 / P2) and the magnetic vector potential A (edge '
                'elements, degree 1 / 2) on tetrahedra, coupled through the magneto-elastic energy of '
                f'{_TYPE_2D} (magnetoelastic_law.py: isotropic or cubic magnetostriction along the model axes with '
                'tanh saturation and the Villari effect; linear materials where magnetostriction is 0). Elements '
                'without youngs_modulus (air, coils) carry A only. Stationary: Newton on the static coupled bias (DC '
                'coil currents, applied fields, tractions), then (frequency > 0) the linearised response at frequency '
                'with eddy currents j omega sigma A, inertia, the mechanical loss factor and Rayleigh damping, and '
                'two_tone_mixing products. '
                'frequency_response: one coupled solve per frequency (coil impedance, blocked and motional impedance, '
                'probes). eigenfrequency: the undamped coupled modes nearest target_frequency about the bias, with the '
                'magnetic dofs condensed exactly: no eddy currents, no loss factor or Rayleigh damping, every drive 0 '
                'and every coil open, also a voltage-driven one (run a frequency_response for damped or closed-coil '
                'resonances). With mirror planes only the modes that mirror there (u_n = 0) are found; every axis '
                'needs a hold. Shown modes have peak |u| = 1 m. Outer faces are magnetic insulation unless a feature '
                'sets them; an infinite_elements layer makes them open space (bias, response, modes and mixing '
                'products). Not here: a boundary element exterior, periodic or sector conditions, solid conductors, '
                'geometric nonlinearity, Maxwell stress in air, magnetic hysteresis.',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=VIBRATION_UNSET_VALUES,
    ignored_material_properties={**IGNORED_MAGNET_LAW_NO_REMANENCE, **IGNORED_CURIE},
    material_schema=dict(MATERIAL_SCHEMA),
    optional_material_schema={name: (0.0, (name,)) for name in (SATURATION_ARRAY, *MAGNETOSTRICTION_ARRAYS)},
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, FREQUENCY_RESPONSE_STUDY, EIGENFREQUENCY_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help='bias_energy [J; x mirror images]: int psi dV of the bias (without the gauge term).',
    dimensions=(3,),
    solver_roles={'linear': MAGNETIC_AC_3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host numpy / scipy on both
    grids=_GRIDS,
)


def _selftest_cases():
    from .selftests_vibration3d import VIBRATION_3D_CASES
    return VIBRATION_3D_CASES


def register(registry):
    """The magnetostrictive_vibration_3d type and its self-test loader."""
    registry.register_physics(MAGNETOSTRICTIVE_VIBRATION_3D)
    registry.register_selftests(_selftest_cases)
