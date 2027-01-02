"""Model-layer definition of the 'magnetic_fields_ac_3d' physics type (3D time-harmonic eddy currents by the vector
potential A on Nedelec edge elements, tetrahedra only: settings, faces, mirror planes, applied fields, stranded coils,
solid conductors, material vocabulary, validation, estimates, scalars) and its selftest loader; registered through
definition.py. The create builds MagneticACFEMPhysics3D (solver_ac_fem3d.py). Also the pieces magnetic_fields_
transient_3d shares (the symmetry / antisymmetry feature types, the mirror and solid-conductor validation). Imports no
cupy at module level."""
import math
from dataclasses import replace

import numpy as np

from .definition_homogenization import impedance_matrix_feature, laminated_core_feature, litz_coil_params
from ...core import time_estimate as te
from ...core.constants import C0, FACES_3D, TETRAHEDRON_MESH
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT32_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES, MemoryEstimate, superlu_host_bytes)
from ...core.solve_method import MethodStep
from ...core.mirror import mirror_faces
from ...fem.assembly3d import nedelec_stream_bytes
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import (DISCRETIZATION_PARAM, MAGNETIC_AC_DIRECT_BACK_ENDS, build_refusal_issues,
                                         conducts, coupling_target, element_order, enabled_feature_entities,
                                         face_conflicts, linear_solver_cudss, material_follows_state,
                                         mirror_feature_issues, optional_material_param, plain_number,
                                         reports_model_checks, selected_material_data, static_permittivity_param,
                                         superlu_sized, validate_points_inside)
from ...model.definition_force import force_scalars_help, with_force_scalars
from ...model.definition_periodic import closed_axes, enabled_periodic
from ...model.geometry import SHEET_KIND
from ...model.schema import STATIONARY_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path
from ...model.varied_values import SIGMA_DC_ENTRIES, stays_idle
from ...solvers.direct_estimates import (SPLU_VECTOR_3D_LIMIT_UNKNOWNS, SPLU_VECTOR_3D_WARN_UNKNOWNS,
                                         mesh_factor_entries, size_factor_entries)
from ...solvers.host_direct import host_library_remedy
from ...solvers.roles import SolverRole
from ...solvers.sparse_direct import scipy_available
from ..circuit_feature import circuit_port_count, external_circuit_feature, validate_circuit_drive
from ..harmonic_direct import cudss_ldlt_items, harmonic_direct_method, host_ldlt_factor_items
from .coils_general3d import coil_path, coil_path_params
from .circuit import COIL_RESULT_KEYS
from .definition3d import MAGNETOSTATICS_3D_MATERIAL_PROPERTIES, computed_coil_terminal_issues
from .ac_nonlinear import NO_NONLINEARITY, SMALL_SIGNAL
from .definition_ac import (AC_NONLINEAR_SETTINGS, DISPLACEMENT_PARAM, EPS_DC_HELP_VALUES, FREQUENCY_PARAM,
                            MAGNETIC_AC_MATERIAL_PROPERTIES, add_effective_curves, displacement_issues,
                            displacement_memory_items, displacement_scalar_names, nonlinear_arguments,
                            nonlinear_material_issues, nonlinear_memory_items, nonlinear_setting_issues,
                            nonlinear_time_estimate, saturating_material_names)
from .definition_core_loss import CORE_LOSS_SCALARS_HELP, core_loss_feature, core_loss_scalar_names
from .definition_motion2d import lu_factor_scale, lu_not_estimated, motion_term_features, moving_features
from .definition_motion3d import MOVING_CONDUCTOR_AC_3D, moving_memory_items_3d, moving_scalar_names_3d
from .definition_magnets import IGNORED_MAGNET_LAW_NO_REMANENCE
from .definition_magnetostatics import external_field_mirror_issues, mirror_plane_issues, validate_whole_window
from .fields import AC_3D_FIELD_NAMES, AC_3D_PROBE_COMPONENTS
from .definition_curie import CURIE_PARAMS, curie_issues
from .definition_tuning import TUNED_SCALARS_HELP, tuned_scalar_names, tuning_issues
from .definition_unset import AC_UNSET_VALUES
from .definition_windings import winding_feature, winding_loss_scalar_names
from .definition_winding_capacitance import (WINDING_CAPACITANCE, WINDING_CAPACITANCE_FEATURE,
                                             WINDING_CAPACITANCE_MATRIX, WINDING_CAPACITANCE_MATRIX_FEATURE,
                                             WINDING_CAPACITANCE_SCALARS_HELP, winding_capacitance_scalar_names)
from .definition_london import (LAYER_HINT_2D, LONDON_MATERIAL_PARAM, SUPERCONDUCTIVITY_PARAM, kinetic_scalar_names,
                                london_issues, london_memory_items, sets_london_depth)
from .displacement import (BREAKDOWN_LIMIT, CONDUCTORS_ONLY, DIAGONAL_RATIO, DISPLACEMENT_REGION_SETTING,
                           DISPLACEMENT_REGIONS, DISPLACEMENT_SETTING, EVERYWHERE, displaced_everywhere)
from .london import LONDON_ARRAY, SUPERCONDUCTIVITY_SETTING
from .materials import (BH_CURVE_PROPERTY, MAGNETIC_AC_3D_PROPERTY_ARRAYS, MAGNETIC_AC_3D_SCHEMA, OPTIONAL_CURIE_SCHEMA,
                        OPTIONAL_MAGNETIC_3D_SCHEMA, OPTIONAL_PERMITTIVITY_3D_SCHEMA, SATURATION_ARRAY,
                        USE_LIBRARY_CURVE_PROPERTY)
from .body_force import magnetic_force_feature
from .bem_exterior import (BEM_EXTERIOR_AC_3D, BEM_EXTERIOR_FEATURE, enabled_exterior, exterior_build_time,
                           exterior_faces, exterior_solve_text)
from .infinite_elements import INFINITE_ELEMENTS_AC_3D, has_infinite_elements
from .periodic import apply_periodic_conditions, periodic_feature_type, periodic_mesh_axes
from .renderer import MAGNETIC_AC_3D_FIELD_INFOS

MAGNETIC_AC_3D_TYPE_NAME = 'magnetic_fields_ac_3d'   # = selftests_ac_fem3d.MAGNETIC_AC_3D_TYPE_NAME (not imported)
_GRIDS = (TETRAHEDRON_MESH,)
# public: the mirror features of both 3D vector-potential types (core.mirror.MIRROR_FEATURES) and their face features
NEDELEC_MIRROR_FEATURES = frozenset({'symmetry', 'antisymmetry'})
NEDELEC_FACE_FEATURES = frozenset({'magnetic_insulation', 'perfect_magnetic_conductor', 'magnetic_field',
                                   *NEDELEC_MIRROR_FEATURES})
_FACE_FEATURES = NEDELEC_FACE_FEATURES
_DEVICE_FEATURES = ('coil', 'solid_conductor')
_ELECTRODE_FEATURES = frozenset({'magnetic_insulation', 'antisymmetry'})   # n x A = 0 faces (terminals)
# face features a 'window_face' coil terminal side is judged by: the outer faces of a surface term (impedance boundary,
# thin layer) are perfect_magnetic_conductor numerics (nedelec_common3d._claim_surface_faces), so no terminal side
_TERMINAL_SIDE_FEATURES = NEDELEC_FACE_FEATURES | {'impedance_boundary', 'thin_layer'}
# The 'linear' job: one complex symmetric factor per operator (circuit.RecycledFactor: LDL^T; an LU with a moving
# conductor's motion term); Automatic on the gpu backend with nvmath-python a double cuDSS factor, else host SuperLU (or
# the host direct back ends of the 2D type).
MAGNETIC_AC_3D_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                                        setting_choices={'back_end': MAGNETIC_AC_DIRECT_BACK_ENDS},
                                        auto_back_ends={TETRAHEDRON_MESH: 'cudss'})
# Stored entries per row of the Nedelec curl-curl + mass operator on a tetrahedron mesh (each dof and the dofs sharing
# an element with it; uncalibrated, typical Delaunay / Kuhn meshes): degree 1 (edges), degree 2 (2 per edge and face)
_ROW_ENTRIES = {1: 16.0, 2: 45.0}
_LOCAL_DOFS = {1: 6, 2: 20}


# ---- settings ----
_GAUGE_PARAM = Param(
    'gauge_regularization', 'float', 1e-6, label='Gauge regularisation', unit='1', min=0.0, min_exclusive=True,
    max=1e-2,
    help='A in non-conducting regions is fixed only up to a gradient: the operator adds alpha int A . W dV everywhere, '
         'alpha = this x nu0 / L^2 (L the window diagonal), a relative change of the curl part of order this value. '
         'The coil and face loads are orthogonal to gradients, so the solution is the discretely divergence-free A. '
         'Raise it (1e-4) only when the factorisation reports a singular matrix; lower values cost no accuracy.',
    tip='Small number that makes the vector potential unique in insulators. Keep the default.')
_DISPLACEMENT_REGION_PARAM = Param(
    DISPLACEMENT_REGION_SETTING, 'choice', CONDUCTORS_ONLY, label='Displacement current in',
    choices=DISPLACEMENT_REGIONS, choice_labels=((CONDUCTORS_ONLY, 'Conducting materials only'),
                                                 (EVERYWHERE, 'Everywhere (capacitance between conductors)')),
    visible_if=((DISPLACEMENT_SETTING, (True,)),),
    help="With displacement_current: 'conductors' (default) adds j omega eps0 eps_dc on the element axes with sigma_dc "
         "> 0 only (insulators quasi-static). 'everywhere': in every element, air and dielectrics (eps_dc) included: "
         'curl(nu curl A) + j omega (sigma_dc + j omega eps0 eps_dc) A = J_s, the wave equation of the closed window. '
         'Charges on conductors, the capacitance between them and the self-resonance of open rings, plates joined by a '
         'loop or parallel bars then come out of the field solve. The gauge term is dropped (gauge_regularization '
         'unused): -omega^2 eps fixes A instead, so low frequencies break down: the gradient part of A keeps ~ 5e-15 / '
         '(k h)^2 relative accuracy (k = omega / c, h the smallest elements); the build estimates it from the matrix '
         'diagonals, warns above 1e-4 and refuses above 1e-2 (overridable). Outer faces: magnetic_insulation is a '
         'perfect electric conductor wall, perfect_magnetic_conductor / symmetry an open-circuit wall; both reflect, '
         'nothing radiates. Refused: infinite_elements, bem_exterior (quasi-static space), moving_conductor; '
         'overridable: laminated_core (electrically an insulator), an applied H whose current sheet ends on an '
         'insulator, a solid conductor lying on an insulation face beside its terminals. impedance_boundary and '
         "thin_layer hold (tangential E on the metal). Stranded coils carry the prescribed current uniformly along the "
         'wire, so no charge: their winding is an insulator of its eps_dc for the electric field, their '
         'self-capacitance stays the feature winding_capacitance (its field of charges is orthogonal to the induced '
         'one: nothing is counted twice). A solid conductor is fed at a gap one element wide around its plus terminal '
         'in the insulation wall (the minus one when the plus terminal lies on a mirror plane): its current includes '
         'the displacement current into the surroundings, and the stray capacitance of that gap (~ eps0 x the '
         'terminal perimeter, growing with the logarithm of a finer mesh) lies across the terminals. An '
         'external_field drives E_t = -j omega A0 on the insulation faces: circular about the window centre, uniform '
         'B for a window small against the wavelength. Dielectric loss: sigma_dc = omega eps0 eps_dc tan(delta) '
         '(eps_dc itself is real and not dispersive). V I* / 2 = losses + 2 j omega (energy - electric_energy). Every '
         'new operator is factorised (no GMRES re-solve on an old factor) and solved with one refinement step.',
    tip='Where the current of a changing electric field flows.\n\nChoose everywhere to get the capacitance between '
        'conductors and their self-resonance, for example of a split ring or two plates joined by a loop. The model is '
        'then a closed box whose walls reflect waves, and it needs a frequency that is not too low for the mesh.')
_SETTINGS = (FREQUENCY_PARAM, DISCRETIZATION_PARAM, _GAUGE_PARAM, *AC_NONLINEAR_SETTINGS,
             replace(DISPLACEMENT_PARAM, help=DISPLACEMENT_PARAM.help.rstrip() + ' A winding_capacitance feature reads '
                                              'eps_dc whatever this setting; the capacitance between the turns of a '
                                              'coil is that feature, not this setting. The 3D rules above (insulators '
                                              "carry none) are displacement_region 'conductors'."),
             _DISPLACEMENT_REGION_PARAM,
             replace(SUPERCONDUCTIVITY_PARAM, help=SUPERCONDUCTIVITY_PARAM.help.replace(LAYER_HINT_2D, '')))


# ---- material vocabulary (the magnetostatics_3d mu_dc Params, the 2D AC mu_dc_loss, sigma_dc per axis) ----
def _conductivity(name, label, help_text, tip):
    return optional_material_param(name, label, 'S/m', MAGNETIC_AC_3D_PROPERTY_ARRAYS[name], 0.0, help_text, tip)


_EPS_DC_3D_HELP = (
    'Read by a winding_capacitance feature (its electrostatic solve: the bobbin, the potting, core coatings) and with '
    'the setting displacement_current; the latter only on the axes where sigma_dc > 0 (then j omega eps0 eps_dc joins '
    'sigma_dc in the eddy term): with it, eps_dc must stay unset = 1 elsewhere (validation / run error), unless '
    "displacement_region is 'everywhere' (magnetic_fields_ac_3d), which reads it in every material. The "
    'electrostatics eps_dc: sets eps_dc_xx, _yy and _zz. ' + EPS_DC_HELP_VALUES)
_EPS_DC_3D_TIP = ('Relative permittivity of the material, used by a winding capacitance and, in conductors, when '
                  'Displacement current is on; empty means vacuum, 1.\n\nTypical: water 80, ferrites 10000 or more, '
                  'insulation 2 to 5.')
_STATIC_BY_NAME = {param.name: param for param in MAGNETOSTATICS_3D_MATERIAL_PROPERTIES}
_MATERIAL_PROPERTIES = (
    *MAGNETOSTATICS_3D_MATERIAL_PROPERTIES[:4],   # mu_dc, mu_dc_xx, mu_dc_yy, mu_dc_zz
    # the curves, read with ac_nonlinearity 'effective_curve' (the magnetostatics_3d Params)
    _STATIC_BY_NAME[SATURATION_ARRAY], _STATIC_BY_NAME[BH_CURVE_PROPERTY],
    _STATIC_BY_NAME[USE_LIBRARY_CURVE_PROPERTY],
    next(param for param in MAGNETIC_AC_MATERIAL_PROPERTIES if param.name == 'mu_dc_loss'),
    _conductivity('sigma_dc', 'Static conductivity',
                  'Sets sigma_dc_xx, _yy and _zz (component entries override it); unset = 0: no induced current. '
                  'Carries the eddy currents; in stranded coil windings only the wire conductivity of the coil '
                  'resistance. The electric_currents arrays: a sigma_dc(heat_T) expression reaches both. Copper 5.8e7, '
                  'aluminium 3.8e7, stainless steel 1.4e6.',
                  'Electrical conductivity of the material, where alternating fields induce eddy currents; empty means '
                  'an insulator.\n\nTypical: copper 5.8e7, aluminium 3.8e7, steel about 1e6 to 2e6.'),
    *(_conductivity(f'sigma_dc_{axis}{axis}', f'Static conductivity along {axis}', 'Overrides sigma_dc for this axis.',
                    f"Static conductivity along {axis}; replaces 'Static conductivity' there.") for axis in 'xyz'),
    # 3D: only where sigma_dc > 0 on that axis
    static_permittivity_param('eps_dc', 'Static relative permittivity', MAGNETIC_AC_3D_PROPERTY_ARRAYS['eps_dc'],
                              _EPS_DC_3D_HELP, _EPS_DC_3D_TIP),
    LONDON_MATERIAL_PARAM,
    *CURIE_PARAMS,   # the Curie law (definition_curie; with the heat_magnetic_curie coupling)
)
_OPERATOR_PROPERTY_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES)
# public: magnetic_fields_transient_3d reuses these Param objects (sigma_dc, sigma_dc_xx / _yy / _zz)
MAGNETIC_AC_3D_CONDUCTIVITY_PROPERTIES = tuple(param for param in _MATERIAL_PROPERTIES
                                               if param.name.startswith('sigma_dc'))


# ---- feature callbacks ----
def _face_setter(kind):
    def apply_faces(ctx, solver, feature_spec, values, selection):
        field = (values['H_x'], values['H_y'], values['H_z']) if kind == 'magnetic_field' else (0.0, 0.0, 0.0)
        solver.set_boundary(ctx.boundary_faces(selection.entities), kind, field)
        return None
    return apply_faces


def _apply_external_field(ctx, solver, feature_spec, values, selection):
    solver.set_external_field(values['B_x'], values['B_y'], values['B_z'])
    return None


def _apply_coil(ctx, solver, feature_spec, values, selection):
    return solver.add_coil(feature_spec.name, ctx.domain_mask(selection.entities), values['axis'], values['turns'],
                           values['current'], values['phase'], values['fill_factor'], values['drive'],
                           path=coil_path(values), winding=values['winding'], strands=values['strands'],
                           strand_diameter=values['strand_diameter'])


def nedelec_coil_terminal_issues(vctx, physics_spec, feature_spec, values):
    """definition3d.computed_coil_terminal_issues of a coil of both 3D vector-potential types: a 'window_face'
    terminal side needs n x A = 0 (magnetic_insulation or antisymmetry), as nedelec_common3d._check_coil_terminals;
    an outer impedance_boundary / thin_layer on it is refused too (perfect_magnetic_conductor numerics)."""
    return computed_coil_terminal_issues(vctx, physics_spec, feature_spec, values, _TERMINAL_SIDE_FEATURES,
                                         _ELECTRODE_FEATURES, 'n x A = 0: magnetic_insulation (the default) or '
                                                              'antisymmetry')


def _validate_coil(vctx, physics_spec, feature_spec, values):
    """validate_circuit_drive and nedelec_coil_terminal_issues; a litz winding computes its fill factor (fill_factor
    must stay 1)."""
    issues = (list(validate_circuit_drive(vctx, physics_spec, feature_spec, values))
              + nedelec_coil_terminal_issues(vctx, physics_spec, feature_spec, values))
    if values.get('winding') == 'litz' and float(values.get('fill_factor', 1.0)) != 1.0:
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            "winding 'litz' computes its fill factor from turns, strands and the strand diameter: "
                            'leave fill_factor at 1'))
    return issues


_COIL_UNITS = ('A', 'A', 'V', 'V', 'Ohm', 'H', 'W')


def _coil_result(session, solver, coil, feature_spec, options):
    """One table row [feature, COIL_RESULT_KEYS...] of the latest solve, plus energy, the flux linkage and the
    fill_factor (a litz winding's computed one)."""
    result = solver.coil_results(coil)
    return {'kind': 'table', 'columns': ['feature', *COIL_RESULT_KEYS], 'units': ['', *_COIL_UNITS],
            'rows': [[coil.name, *(result[key] for key in COIL_RESULT_KEYS)]], 'energy': solver.field_energy(),
            'fill_factor': coil.fill_factor, **result}


def _apply_solid_conductor(ctx, solver, feature_spec, values, selection):
    return solver.add_solid_conductor(feature_spec.name, ctx.domain_mask(selection.entities), values['plus_face'],
                                      values['minus_face'], values['drive'], values['voltage'], values['current'],
                                      values['phase'])


_CONDUCTOR_COLUMNS = (*COIL_RESULT_KEYS, 'loss')
_CONDUCTOR_UNITS = (*_COIL_UNITS, 'W')


def _conductor_result(session, solver, conductor, feature_spec, options):
    """One table row [feature, COIL_RESULT_KEYS..., loss] of the latest solve (unfolded conductor)."""
    result = solver.conductor_results(conductor)
    return {'kind': 'table', 'columns': ['feature', *_CONDUCTOR_COLUMNS], 'units': ['', *_CONDUCTOR_UNITS],
            'rows': [[conductor.name, *(result[key] for key in _CONDUCTOR_COLUMNS)]], 'energy': solver.field_energy(),
            **result}


# ---- shared with magnetic_fields_transient_3d: mirror features, solid-conductor and mirror validation ----
def _mirror_setter(kind):
    """apply of a mirror feature: the plane's face kind ('perfect_magnetic_conductor' even, 'insulation' odd); the
    create gave the solver the plane itself (set_mirror_faces)."""
    def apply_faces(ctx, solver, feature_spec, values, selection):
        solver.set_boundary(ctx.boundary_faces(selection.entities), kind)
        return None
    return apply_faces


_SYMMETRY_DESCRIPTION = (
    'n x H = 0 on the selected outer faces, which become model mirror planes with tangential A and J even (B normal to '
    'the face even): a plane containing the current paths, e.g. the midplane of a coil normal to its axis or the '
    'plane along a bar through the middle of its cross-section. Only one side is drawn: fields unfold across the face, '
    'energy and losses count every image (x 2 per plane), a coil winding reaching the plane joins its image in series '
    '(voltage, flux linkage, inductance x 2) and a solid conductor reaching it joins its image in parallel (current x '
    '2, impedance / 2). A solid-conductor terminal cannot lie on it (an electrode needs n x A = 0). An external_field '
    'beside it must be normal to it. Errors: another face feature on the face, an applied magnetic_field on it, '
    'parity sectors.')
_ANTISYMMETRY_DESCRIPTION = (
    'n x A = 0 on the selected outer faces, which become model mirror planes with tangential A and J odd (current '
    'crosses at right angles, B along the face): e.g. the cross-section through the middle of a straight bar. A solid '
    'conductor may reach it only with a terminal there: the plane is then the equipotential middle of the unfolded '
    'conductor, whose image joins in series (voltage x 2, impedance x 2); reaching it elsewhere is an error (its image '
    'would carry the opposite current). A coil winding reaching it joins its oppositely wound image in series. Energy '
    'and losses count every image. An external_field beside it must lie along it (normal component 0; the reference '
    'point of A0 lies on the plane). Errors as for symmetry.')


def mirror_feature_types(settings, grids) -> tuple:
    """The symmetry (+1, n x H = 0) and antisymmetry (-1, n x A = 0) FeatureTypes of a 3D vector-potential type
    (settings: its settings Params for definition_helpers.mirror_feature_issues)."""
    def validate(vctx, physics_spec, feature_spec, values):
        return mirror_feature_issues(vctx, physics_spec, feature_spec, settings)
    return (FeatureType('symmetry', 'Symmetry (field normal)', 'boundary_condition', 'boundary', allow_interior=False,
                        summary='Mirror plane where the magnetic field crosses at right angles and currents run '
                                'along the face: only one side needs to be drawn; totals count both.',
                        description=_SYMMETRY_DESCRIPTION, apply=_mirror_setter('perfect_magnetic_conductor'),
                        validate=validate, grids=grids),
            FeatureType('antisymmetry', 'Antisymmetry (field tangential)', 'boundary_condition', 'boundary',
                        allow_interior=False,
                        summary='Mirror plane where the magnetic field runs along the face and currents cross it at '
                                'right angles: only one side needs to be drawn; totals count both.',
                        description=_ANTISYMMETRY_DESCRIPTION, apply=_mirror_setter('insulation'), validate=validate,
                        grids=grids))


def _face_kinds(vctx, physics_spec) -> dict:
    """Window side -> the face feature type setting it last (unset: magnetic_insulation, the default); the faces of a
    bem_exterior (magnetic_fields_ac_3d) -> BEM_EXTERIOR_FEATURE."""
    kinds = dict.fromkeys(FACES_3D, 'magnetic_insulation')
    for feature, entities in enabled_feature_entities(vctx, physics_spec, NEDELEC_FACE_FEATURES):
        for face in FACES_3D:
            if face in entities:
                kinds[face] = feature.type
    for feature in enabled_exterior(physics_spec):
        kinds.update(dict.fromkeys(exterior_faces(vctx.spec, physics_spec, feature)[0], BEM_EXTERIOR_FEATURE))
    return kinds


def validate_solid_conductor(vctx, physics_spec, feature_spec, values):
    """solid_conductor of both 3D vector-potential types: validate_circuit_drive, two different terminal sides, each an
    n x A = 0 face (magnetic_insulation or antisymmetry), at most one on a model mirror plane, no object shared with a
    coil or another conductor (errors; literal values)."""
    path = feature_path(physics_spec, feature_spec)
    issues = list(validate_circuit_drive(vctx, physics_spec, feature_spec, values))
    plus, minus = values.get('plus_face'), values.get('minus_face')
    if plus == minus:
        issues.append(Issue('error', path, f"plus_face and minus_face are both '{plus}': give two different window "
                                           'sides'))
        return issues
    kinds = _face_kinds(vctx, physics_spec)
    for side in (plus, minus):
        if side in kinds and kinds[side] not in _ELECTRODE_FEATURES:
            issues.append(Issue('error', path, f"terminal side {side} is set by a {kinds[side]} feature, but a terminal "
                                               'needs n x A = 0 (an electrode): magnetic_insulation (the default) or '
                                               'antisymmetry there'))
    planes = mirror_faces(vctx.spec, physics_spec.name)
    if plus in planes and minus in planes:
        issues.append(Issue('error', path, f'both terminals ({plus}, {minus}) lie on model mirror planes: the unfolded '
                                           'conductor would be an endless chain of images. Put one terminal on a '
                                           'window side that is no mirror plane'))
    entities = {feature.name: set(selected) for feature, selected in
                enabled_feature_entities(vctx, physics_spec, frozenset(_DEVICE_FEATURES))}
    mine = entities.pop(feature_spec.name, set()) - set(FACES_3D)
    for name, selected in entities.items():
        shared = mine & (selected - set(FACES_3D))
        if shared or (mine and 'all' in selected) or 'all' in mine:
            issues.append(Issue('error', path, f"shares {', '.join(sorted(shared)) or 'all'} with '{name}': a solid "
                                               'conductor may not overlap a coil winding or another conductor'))
    if not any(conducts(properties, vctx.parameters, 'sigma_dc') or sets_london_depth(properties, vctx.parameters)
               for _, properties, _ in selected_material_data(vctx.spec)):
        issues.append(Issue('error', path, 'no selected material sets sigma_dc > 0: a solid conductor needs a '
                                           'conducting material on every axis'))
    return issues


def _parity_sectors_on(vctx) -> bool:
    """True when the study setting parity_sectors resolves on."""
    study = vctx.spec.study
    try:
        params = vctx.registry.study_type(study.type).params
    except (KeyError, ValueError):   # reported at the study
        return False
    values = vctx.values(params, study.settings or {})
    return bool(values and values.get('parity_sectors'))


def nedelec_mirror_issues(vctx, physics_spec, type_name) -> list:
    """Model mirror planes seen by a 3D vector-potential type (definition_magnetostatics.mirror_plane_issues with the
    symmetry / antisymmetry features; an applied magnetic_field on a plane is an error; an external_field checks its
    own parity: validate_external_field_3d) and parity sectors (error: coil and conductor results have no sector
    rule)."""
    issues = mirror_plane_issues(vctx, physics_spec, NEDELEC_FACE_FEATURES,
                                 mirror_feature_types=NEDELEC_MIRROR_FEATURES,
                                 refused_face_types=frozenset({'magnetic_field'}),
                                 choose_text='Set a magnetic_insulation (odd: tangential A = 0) or '
                                             'perfect_magnetic_conductor (even: n x H = 0) feature there to choose '
                                             'the image parity explicitly')
    if mirror_faces(vctx.spec) and _parity_sectors_on(vctx):
        issues.append(Issue('error', ('physics', physics_spec.name),
                            f'{type_name} does not run parity sectors (its coil and conductor results have no sector '
                            'combination): switch parity_sectors off; the mirror planes keep the parity their face '
                            'features give'))
    return issues


def validate_external_field_3d(vctx, physics_spec, feature_spec, values):
    """external_field of the 3D vector-potential types: selection 'all' only, the applied field fitting every model
    mirror plane (definition_magnetostatics.external_field_mirror_issues, potential 'vector_3d': normal to a symmetry
    plane, along an antisymmetry / insulation plane)."""
    return (validate_whole_window(vctx, physics_spec, feature_spec, values)
            + external_field_mirror_issues(vctx, physics_spec, feature_spec, values, 'vector_3d', 'xyz'))


def outer_mesh_faces(ctx, selection):
    """Mesh faces of the selected outer window faces (empty without any)."""
    if not selection.outer_faces:
        return np.zeros(0, dtype=np.int64)
    return ctx.boundary_faces(list(selection.outer_faces))


def _apply_impedance_boundary(ctx, solver, feature_spec, values, selection):
    """Selected objects: conductors left out of the solve (impedance on their surface); outer faces: one-sided."""
    mask = ctx.domain_mask(list(selection.objects)) if selection.objects else None
    return solver.add_impedance_boundary(feature_spec.name, conductor_mask=mask, faces=outer_mesh_faces(ctx, selection),
                                         sigma=values['conductivity'], mu_r=values['relative_permeability'])


def apply_thin_layer_3d(ctx, solver, feature_spec, values, selection):
    """One-sided sheet on the selected outer faces; interior sheet (doubled dofs) on the interface faces of the
    selected objects between two window elements (their faces on the window boundary are dropped by the solver)."""
    interior = (ctx.boundary_faces(list(selection.objects)) if selection.objects
                else np.zeros(0, dtype=np.int64))
    return solver.add_thin_layer(feature_spec.name, outer_mesh_faces(ctx, selection), values['thickness'],
                                 values['conductivity'], values['relative_permeability'], values['backing'],
                                 interior_faces=interior)


# features an interior sheet may not touch (the solver refuses them at build: NedelecMagnetics3D._interior_sheet_part)
_SHEET_CONFLICTS = frozenset({'coil', 'solid_conductor', 'impedance_boundary', 'infinite_elements'})


def validate_thin_layer_3d(vctx, physics_spec, feature_spec, values):
    """An interior sheet (selected objects) on an object a coil, solid conductor, impedance boundary or the
    infinite-element layer of this physics also selects touches it: error (the build refuses it)."""
    path = feature_path(physics_spec, feature_spec)
    mine, others = set(), []
    for feature, entities in enabled_feature_entities(vctx, physics_spec):
        selected = set(entities) - set(FACES_3D)
        if feature.name == feature_spec.name:
            mine = selected
        elif feature.type in _SHEET_CONFLICTS:
            others.append((feature, selected))
    issues = []
    for feature, selected in others if mine else ():
        shared = mine & selected
        if shared or 'all' in selected:
            issues.append(Issue('error', path, f"interior sheet on {', '.join(sorted(shared)) or 'all'}, which "
                                               f"{feature.type} '{feature.name}' also selects: an interior thin layer "
                                               'may not touch coils (winding or opening), solid conductors, '
                                               'impedance-boundary conductors or the infinite-element layer'))
    return issues


# Interior sheets (model guess): faces of a selection = the surface of a compact one (6 cells^(2/3), as heat's
# contact layers), each with 3 edges shared by 2 faces (1.5 edge copies per face) and, degree 2, its own 2 dofs
_SHEET_EDGES_PER_FACE = 1.5
SHEET_TRACE_DOFS = {1: 3, 2: 8}   # tangential trace dofs of a face (nedelec_faces3d.TRACE_COUNTS)


def sheet_faces_guess(n_selected_cells) -> int:
    """Interior sheet faces of an object selection of n_selected_cells elements (the surface of a compact one)."""
    return int(math.ceil(6.0 * max(int(n_selected_cells), 1) ** (2.0 / 3.0))) if n_selected_cells else 0


def sheet_copy_dofs(faces, order) -> int:
    """Doubled Nedelec dofs of `faces` interior sheet faces (an upper figure: no rim edge stays shared)."""
    return int(round(faces * _SHEET_EDGES_PER_FACE * order + (2 * faces if order == 2 else 0)))


def _thin_layer_memory(values, n_selected_cells, mesh, context):
    """Host items of an interior sheet (object selections; none on outer faces only): the two-port blocks of its faces
    ((2 n)^2 complex128 per face, n trace dofs; with the real face mass and the two FaceSets), its CSR (kept per term
    and again in the summed operator) and the split tables (incidences, copies). The split dof map itself (one per
    physics) is the physics' item (_memory_estimate)."""
    faces = sheet_faces_guess(n_selected_cells)   # 0 cells: outer faces only (no object resolves)
    if not faces:
        return MemoryEstimate()
    settings = context.physics_spec.settings
    trace = SHEET_TRACE_DOFS[element_order(settings if isinstance(settings, dict) else None)]
    entries = faces * (2 * trace) ** 2
    return MemoryEstimate.from_items(host_items=(
        ('interior thin layer: two-port face blocks (complex128), face mass and face sets',
         entries * COMPLEX128_BYTES + faces * (trace * trace + 40) * FLOAT64_BYTES),
        ('interior thin layer: sheet matrix (complex128 CSR, kept and summed)', 2 * entries * COMPLEX128_CSR_ENTRY_BYTES),
        ('interior thin layer: dof split tables (host)', faces * 3 * 8 * INT64_BYTES)))


def _surface_result(session, solver, term, feature_spec, options):
    """One table row [feature, loss, energy] (W, J; unfolded) of the latest solve."""
    result = solver.layer_results(term)
    return {'kind': 'table', 'columns': ['feature', 'loss', 'energy'], 'units': ['', 'W', 'J'],
            'rows': [[term.name, result['loss'], result['energy']]], **result}


# ---- thin gap (both 3D vector-potential types) ----
_SHEET_EDGE_RTOL = 1e-9   # x the largest model size: a sheet plane this close to a model face lies on it
_GAP_FACE_BYTES = 1500    # host bytes per gap face: degree-2 block (float64 8 x 8), its dofs, the FaceSet rows, the CSR
                          # and its eliminated slice (uncalibrated)
_THIN_GAP_3D_DESCRIPTION = (
    'A thin low-permeability gap (thickness d, relative_permeability mu_r; e.g. the air gap between two core halves) '
    'on the faces of a sheet object inside the model, not meshed: the face term d nu int B_n(A) B_n(W) dS (nu = 1 / '
    '(mu0 mu_r)) joins the curl part of the operator; A and so B_n stay continuous through it while the magnetic '
    'potential drops by H_n d. It stores d nu B_n^2 / 2 per area, part of the energy scalar (not of the w_mag field); '
    'no loss. Valid while d is small against the gap faces and the elements beside them (the fringing of the gap '
    'itself is not resolved); the material drawn on either side runs through the sheet (its d / mu_side share is not '
    'removed: draw the parts touching). The sheet: a sheet geometry object of any sheet_kind (these types read only '
    'its faces) inside the model, with solved elements on both sides: not on an outer face or a mirror plane, not on '
    'or beside an impedance-boundary conductor, not in the infinite-element layer, not on an interior thin_layer or a '
    'sliding interface. Mirror planes and periodic cuts may cut it (the images carry their share). Result table '
    '[feature, energy, mean_B_n] of the latest solution: energy [J] of the gap (unfolded over mirror planes), mean_B_n '
    '[T] the area mean of |B_n| over the sheet.')


def _apply_thin_gap(ctx, solver, feature_spec, values, selection):
    mesh = solver.domain.mesh
    sheets = getattr(mesh, 'sheets', None) or {}
    entry = sheets.get(values['sheet'])
    if entry is None:
        raise ValueError(f"thin gap '{feature_spec.name}': the mesh has no sheet {values['sheet']!r} (sheets on it: "
                         f'{sorted(sheets)})')
    return solver.add_thin_gap(feature_spec.name, entry.faces, values['thickness'], values['relative_permeability'])


def _gap_result(session, solver, gap, feature_spec, options):
    """One table row [feature, energy, mean_B_n] (J unfolded, T) of the latest solve / step."""
    result = solver.gap_results(gap)
    return {'kind': 'table', 'columns': ['feature', 'energy', 'mean_B_n'], 'units': ['', 'J', 'T'],
            'rows': [[gap.name, result['energy'], result['mean_B_n']]], **result}


def _validate_thin_gap(vctx, physics_spec, feature_spec, values):
    """The referenced object must be a sheet lying inside the model (not on an outer face)."""
    path = feature_path(physics_spec, feature_spec)
    shape = vctx.shapes.get(values['sheet']) if isinstance(values['sheet'], str) else None
    if shape is None:
        return []   # unknown / failed objects: reported by the ref and geometry checks
    if shape.kind != SHEET_KIND:
        return [Issue('error', path, f"'{values['sheet']}' is a {shape.kind}; a thin gap needs a sheet object")]
    if vctx.domain_size is None or vctx.size_z is None:
        return []
    sizes = (*vctx.domain_size, vctx.size_z)
    axis = 'xyz'.index(shape.values['normal'])
    position = float(shape.values['position'])
    tolerance = _SHEET_EDGE_RTOL * max(sizes)
    if abs(position) <= tolerance or abs(position - sizes[axis]) <= tolerance:
        return [Issue('error', path, f"sheet '{values['sheet']}' lies on an outer face; a thin gap needs interior "
                                     'faces (set the face condition the gap stands for, or mesh it)')]
    return []


def _gap_memory(values, n_selected_cells, mesh):
    """Host: the gap face blocks, their dofs and face rows (a plane through the mesh: ~2 n_faces^(2/3) faces)."""
    if mesh is None or getattr(mesh, 'kind', None) != TETRAHEDRON_MESH:
        return MemoryEstimate()
    faces = 2.0 * float(getattr(mesh, 'n_faces', 0)) ** (2.0 / 3.0)
    return MemoryEstimate.from_items(host_items=(('thin gap: face blocks, dofs and face sets (one sheet plane)',
                                                  int(faces * _GAP_FACE_BYTES)),))


def thin_gap_feature_3d(extra_description) -> FeatureType:
    """The 'thin_gap' FeatureType of the 3D vector-potential types (a sheet object ref, no selection);
    extra_description: the type's own rules, appended to the shared text."""
    return FeatureType(
        'thin_gap', 'Thin air gap', 'boundary_condition', None, result_kind='table',
        params=(Param('sheet', 'ref', None, label='Sheet', ref_kind='geometry',
                      tip='The sheet object where the gap lies.',
                      help='Name of a sheet geometry object inside the model (its sheet_kind is not read).'),
                Param('thickness', 'float', 1e-4, label='Gap thickness', unit='m', min=0.0, min_exclusive=True,
                      help='Gap thickness d, small against the gap faces.',
                      tip='Thickness of the gap; it is not meshed.'),
                Param('relative_permeability', 'float', 1.0, label='Relative permeability', unit='1', min=0.0,
                      min_exclusive=True, help='mu_r of the gap filling (real).',
                      tip='Relative permeability of the gap material; 1 for air.')),
        summary='An air gap too thin to mesh, on a sheet object between two iron parts: adds its magnetic reluctance '
                'and reports its stored energy.',
        description=_THIN_GAP_3D_DESCRIPTION + ' ' + extra_description, apply=_apply_thin_gap, result=_gap_result,
        validate=_validate_thin_gap, memory_estimate=_gap_memory, grids=_GRIDS)


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"magnetic probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_probe_at(ctx.point_position(selection.objects[0]), values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    from ...core.monitors import probe_result   # lazy: core.monitors imports cupy
    return probe_result(probe, unit=MAGNETIC_AC_3D_FIELD_INFOS[probe.field_component].unit)


_LATTICE_POINT_BYTES = 80   # coil lattice per point (coils3d: points, element, reference, flags, ramp; uncalibrated)
_LOCATE_POINT_BYTES = 400   # PointLocator3D candidates and distances per located point


def coil_memory_3d(values, n_selected_cells, mesh):
    """Host only (coils3d: numpy / scipy): T per ampere (float64 edge dofs), its load on the solve map (float64 dofs),
    the winding mask and the winding lattice at its cap with one point-location chunk; a litz winding
    (magnetic_fields_ac_3d) its strand directions and its strand tensor (real and imaginary pairs, factors)."""
    from .coils3d import LATTICE_MAX_POINTS, LOCATE_CHUNK   # lazy: coils3d imports scipy
    litz = ((('litz winding: strand directions and strand tensor (float64, host)',
              (3 + 6 + 6 + 2 + 1) * FLOAT64_BYTES * int(n_selected_cells)),)
            if values.get('winding') == 'litz' else ())
    return MemoryEstimate.from_items(
        host_items=(('coil T per ampere and its load (float64 edge / solve dofs, host)',
                     FLOAT64_BYTES * (int(mesh.n_edges) + _unknowns(mesh, None, order=2))),
                    ('coil winding mask (host)', int(mesh.n_elements)),
                    ('coil loss density per winding element (float32, host)', FLOAT32_BYTES * int(n_selected_cells)),
                    ('coil winding lattice and point location (host, transient; the lattice at its cap)',
                     LATTICE_MAX_POINTS * _LATTICE_POINT_BYTES + LOCATE_CHUNK * _LOCATE_POINT_BYTES), *litz))


_NODES_PER_ELEMENT = {1: 0.2, 2: 1.4}   # Lagrange nodes per tetrahedron of a conductor (vertices; + edge midpoints)


def conductor_memory_3d(values, n_selected_cells, mesh, context):
    """Host factor of a solid conductor of the 3D A types: its terminal potential phi0 is solved once on the conductor's
    Lagrange nodes (degree of the physics' discretization) by a real Cholesky factor of the role's solver, freed
    before the field factor (SuperLU's, counted on a cube of its vertices). On cuDSS nothing: the
    factor leaves the device before the much larger one of the field system (its external item) exists."""
    if linear_solver_cudss(context.solvers):
        return MemoryEstimate()
    order = element_order(context.physics_spec.settings if isinstance(context.physics_spec.settings, dict) else {})
    nodes = max(int(_NODES_PER_ELEMENT[order] * int(n_selected_cells)), 2)
    fill = size_factor_entries(_NODES_PER_ELEMENT[1] * int(n_selected_cells), order, dimensions=3)
    return MemoryEstimate.from_items(host_items=(('terminal potential factor (float64, host, transient)',
                                                  superlu_host_bytes(
                                                      fill, nodes, lagrange_entries_per_dof(mesh, order) * nodes,
                                                      complex_values=False)),))


def conductor_potential_step(conductors, back_end, creates=()) -> MethodStep:
    """The MethodStep of the solid conductors' terminal potentials (both 3D A types, finalize): one real Lagrange
    solve per conductor between its terminal faces, whose gradient is the conductor's applied-field shape, factorised
    by the 'linear' runtime's factorize_host (positive_definite) on its resolved `back_end`: a Cholesky on cuDSS /
    PARDISO, LDL^T on cudss_mixed / MUMPS, host SuperLU LU on any other back end (sparse_direct.factorize_host)."""
    from ...solvers.host_direct import factor_label
    from ...solvers.sparse_direct import CUDSS_BACK_ENDS, HOST_DIRECT_BACK_ENDS
    if back_end in ('cudss', 'pardiso'):
        kind, term, library = 'Cholesky', 'cholesky', factor_label(back_end)
    elif back_end in CUDSS_BACK_ENDS + HOST_DIRECT_BACK_ENDS:
        kind, term, library = 'LDL^T', 'ldlt', factor_label(back_end)
    else:
        kind, term, library = 'LU', 'lu', 'SuperLU'
    return MethodStep(
        'terminals', f'Find the current path of each solid conductor ({kind}, {library})',
        f'For each of the {conductors} solid conductor(s), a static potential is solved once between its two terminal '
        'faces: 1 on the plus face, 0 on the minus face. Its gradient is the shape of the applied electric field, so a '
        'terminal voltage or current needs no further unknown per element. Each factor is freed after its solve.',
        terms=(term, 'galerkin_elements'), creates=tuple(creates),
        equation=(r'\nabla \cdot \left( \sigma \nabla \phi_{0} \right) = 0, \quad \phi_{0} = 1 \text{ on the plus '
                  r'face}, \quad \phi_{0} = 0 \text{ on the minus face} \\ G = \int \sigma \left| \nabla \phi_{0} '
                  r'\right|^{2} dV'),
        symbols=((r'\phi_{0}', 'terminal potential of one conductor, per volt'),
                 (r'\sigma', 'electrical conductivity'),
                 ('G', "the conductor's DC conductance (1 / G its DC resistance)")))


def ac3d_teaching(frequency, conductors, moving=False, everywhere=False) -> dict:
    """Teaching fields of the magnetic_fields_ac_3d solve method ('method', 'fields'): the eddy-current equation of
    the vector potential on edge elements with the gauge term, the solid conductors' applied field, the motion term of
    moving conductors (moving), the losses and the Lorentz force density; everywhere (displacement_region): the
    displacement current in place of the gauge term."""
    last = (r'- \omega^{2} \varepsilon \mathbf{A}' if everywhere else r'+ \alpha \mathbf{A}')
    applied = r' - \sigma V_{k} \nabla \phi_{0, k}' if conductors else ''
    applied += r' + \sigma \mathbf{v} \times \mathbf{B}' if moving else ''
    symbols = ((r'\mathbf{A}', 'complex amplitude of the magnetic vector potential (on the mesh edges)'),
               (r'\nu', 'reluctivity, 1 / (vacuum permeability times relative permeability) per axis; complex with a '
                        'magnetic loss'),
               (r'\sigma', 'electrical conductivity'),
               (r'\omega', f'angular frequency: 2 pi times {frequency:.6g} Hz'),
               (r'\mathrm{j}', 'imaginary unit: the fields are complex amplitudes (peak values) of exp(j omega t)'),
               ((r'\varepsilon', 'permittivity: the displacement current, which also fixes A in insulators')
                if everywhere else
                (r'\alpha', 'small gauge term that fixes A in insulators (setting gauge_regularization)')),
               (r'\mathbf{J}_{c}', 'current density of the stranded coils'),
               (r'\mathbf{B}', 'magnetic flux density'),
               (r'\delta', 'skin depth: the eddy currents push the field out of a conductor, which it reaches only '
                           'about this deep'),
               (r'\mu', 'permeability'))
    if conductors:
        symbols += (('V_{k}', 'terminal voltage of solid conductor k; a set current or a circuit makes it one more '
                              'unknown'),
                    (r'\phi_{0, k}', 'terminal potential of conductor k (1 on its plus face, 0 on its minus face)'))
    if moving:
        symbols += ((r'\mathbf{v}', 'set velocity of a moving conductor (0 elsewhere): crossing the field, it feels an '
                                    'extra electric field v x B; the matrix is then no longer symmetric'),)
    method = dict(equation=(r'\nabla \times \left( \nu \nabla \times \mathbf{A} \right) + \mathrm{j} \omega \sigma '
                            r'\mathbf{A} ' + last + r' &= \mathbf{J}_{c}' + applied + r' \\ \mathbf{B} &= '
                            r'\nabla \times \mathbf{A}, \quad \delta = \sqrt{\frac{2}{\omega \mu \sigma}}'),
                  symbols=symbols, diagram=f'eddy_skin:f={frequency:.6g}')
    fields = dict(equation=(r'\mathbf{J}_{e} = -\mathrm{j} \omega \sigma \mathbf{A}' + applied + r', \quad p = '
                            r'\frac{\left| \mathbf{J}_{e} \right|^{2}}{2 \sigma} + \frac{\omega}{2} '
                            r'\mathrm{Im}\left( \nu \right) \left| \mathbf{B} \right|^{2}, \quad \mathbf{f} = '
                            r'\frac{1}{2} \mathrm{Re}\left( \mathbf{J} \times \bar{\mathbf{B}} \right)'),
                  symbols=((r'\mathbf{J}_{e}', 'eddy current density (with the applied part in solid conductors)'),
                           ('p', 'time-averaged loss per volume, eddy currents plus magnetic loss: the heat a coupled '
                                 'heat physics receives (with the impedance / thin-layer face loss in the elements '
                                 'beside the faces)'),
                           (r'\mathbf{f}', 'time-averaged Lorentz force density on the currents (coils included): '
                                           'what a coupled solid_mechanics_3d receives'),
                           (r'\mathbf{J}', 'total current density: coils, eddy currents and solid conductors'),
                           (r'\bar{\mathbf{B}}', 'complex conjugate of the magnetic flux density')))
    return {'method': method, 'fields': fields}


# ---- validation (CPU only) ----
def _unknowns(mesh, settings_values, order=None) -> int:
    """Nedelec dofs of a TetrahedronMeshEstimate before the held faces drop theirs (an upper figure): the edges
    (degree 1), 2 x (edges + faces) (degree 2); faces by Euler when the estimate has none."""
    order = element_order(settings_values) if order is None else order
    edges = int(mesh.n_edges)
    if order == 1:
        return edges
    faces = int(getattr(mesh, 'n_faces', 0)) or edges + int(mesh.n_elements) - int(mesh.n_nodes) + 1
    return 2 * (edges + faces)


def free_unknowns(mesh, settings_values, context) -> int:
    """_unknowns without the dofs the n x A = 0 outer faces hold: 4 elements = 2 faces - outer faces and 3/2 edges per
    outer face, shared over the window sides by area (0 for a gmsh estimate, whose counts carry no outer faces)."""
    unknowns, order = _unknowns(mesh, settings_values), element_order(settings_values)
    faces = int(getattr(mesh, 'n_faces', 0))
    outer_faces = max(2 * faces - 4 * int(mesh.n_elements), 0)
    sides = np.diff(np.asarray(mesh.extent, dtype=np.float64).reshape(3, 2), axis=1).ravel()
    areas = {face: float(np.prod(sides) / sides['xyz'.index(face[0])]) for face in FACES_3D}
    held_area = sum(areas[face] for face, kind in _face_kinds(context, context.physics_spec).items()
                    if kind in _ELECTRODE_FEATURES)
    held_faces = outer_faces * held_area / sum(areas.values())
    held = 1.5 * held_faces if order == 1 else 2.0 * (1.5 + 1.0) * held_faces
    return max(int(round(unknowns - held)), 1)


def bordered_conductor_rows(physics_spec) -> int:
    """Enabled solid conductors with drive 'current' or 'circuit' (raw params): one border row each (both 3D A
    types)."""
    return sum(1 for feature in physics_spec.features
               if feature.enabled and feature.type == 'solid_conductor' and isinstance(feature.params, dict)
               and feature.params.get('drive') in ('current', 'circuit'))


def periodic_litz_issues(vctx, physics_spec) -> list:
    """Litz windings beside a periodic_condition, both 3D vector-potential types: the build's overridable refusal
    (NedelecMagnetics3D._check_periodic_homogenization)."""
    if not enabled_periodic(physics_spec):
        return []
    issues = []
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil' and feature.params.get('winding', 'uniform') == 'litz':
            issues.extend(build_refusal_issues(
                vctx.spec, feature_path(physics_spec, feature),
                'a litz winding beside a periodic_condition: its strand directions need not repeat under the '
                "periodic map; use winding 'uniform' or model the full geometry"))
    return issues


# displacement_region 'everywhere' (solver_ac_fem3d._check_everywhere): features refused, and refused overridably
_NOT_EVERYWHERE = {
    'infinite_elements': 'it stretches quasi-static space, in which no displacement current can be mapped: remove it '
                         'and keep the outer faces a few structure sizes away',
    'moving_conductor': 'the charge a moving body carries along is not in the motion term'}
_NOT_EVERYWHERE_BY_DEFAULT = {
    'laminated_core': 'its homogenized sheets have no conductivity of their own, so the electric field would pass '
                      'through the core as through an insulator'}


def _everywhere_issues(vctx, physics_spec, settings_values) -> list:
    """displacement_region 'everywhere': the features it refuses (the build again), what it means for solid conductors
    and winding capacitances (info), and a warning when the mean element size already puts the round-off of the charges'
    field above BREAKDOWN_LIMIT (the build judges the matrix itself: _check_low_frequency)."""
    issues = []
    text = f"beside {DISPLACEMENT_REGION_SETTING} '{EVERYWHERE}'"
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        path = feature_path(physics_spec, feature)
        if feature.type in _NOT_EVERYWHERE:
            issues.append(Issue('error', path, f'{feature.type} {text}: {_NOT_EVERYWHERE[feature.type]}'))
        elif feature.type in _NOT_EVERYWHERE_BY_DEFAULT:
            issues.extend(build_refusal_issues(vctx.spec, path, f'{feature.type} {text}: '
                                                                f'{_NOT_EVERYWHERE_BY_DEFAULT[feature.type]}'))
        elif feature.type == 'solid_conductor':
            issues.append(Issue('info', path, f'{text}: fed at a gap one element wide around a terminal in the '
                                              'conducting wall, whose stray capacitance (~ eps0 x the terminal '
                                              'perimeter, mesh dependent) lies across the terminals'))
        elif feature.type == WINDING_CAPACITANCE_FEATURE:
            issues.append(Issue('info', path, f'{text}: the field solve gives this coil no capacitance of its own (its '
                                              'current is uniform along the wire), so nothing is counted twice; '
                                              'conductors beside it are floating equipotentials for this feature'))
    mesh = vctx.mesh
    frequency = plain_number(settings_values.get('frequency'), vctx.parameters)
    if mesh is None or mesh.kind != TETRAHEDRON_MESH or frequency is None or not frequency > 0.0:
        return issues
    volume = float(np.prod(np.diff(np.asarray(mesh.extent, dtype=np.float64).reshape(3, 2), axis=1)))
    edge = (6.0 * math.sqrt(2.0) * volume / max(int(mesh.n_elements), 1)) ** (1.0 / 3.0)   # regular tetrahedra
    phase = 2.0 * math.pi * frequency / C0 * edge
    error = float(np.finfo(np.float64).eps) * DIAGONAL_RATIO[element_order(settings_values)] / phase ** 2
    if error > BREAKDOWN_LIMIT:
        issues.append(Issue('warning', ('physics', physics_spec.name),
                            f"{DISPLACEMENT_REGION_SETTING} '{EVERYWHERE}' at {frequency:.4g} Hz: the elements (mean "
                            f'edge {edge:.3g} m) are so small against the wavelength that round-off reaches about '
                            f"{error:.1g} of the charges' electric field in air; the build then refuses the model. "
                            f"Coarsen the mesh, raise the frequency or use '{CONDUCTORS_ONLY}'"))
    return issues


def _validate_ac_3d(vctx, physics_spec, settings_values):
    """Mirror planes (nedelec_mirror_issues), litz windings beside a periodic_condition (periodic_litz_issues), at
    most one external field, face conflicts, scipy, a cusolver_qr node
    (error), the host direct size limits; once per model an info without conductors."""
    path = ('physics', physics_spec.name)
    issues = nedelec_mirror_issues(vctx, physics_spec, MAGNETIC_AC_3D_TYPE_NAME)
    issues.extend(curie_issues(vctx, physics_spec))
    everywhere = displaced_everywhere(settings_values)
    if not everywhere and settings_values.get(DISPLACEMENT_REGION_SETTING) == EVERYWHERE:
        issues.append(Issue('warning', path, f"{DISPLACEMENT_REGION_SETTING} '{EVERYWHERE}' does nothing: "
                                             f'{DISPLACEMENT_SETTING} is off'))
    issues.extend(displacement_issues(vctx, physics_spec, settings_values, MAGNETIC_AC_3D_TYPE_NAME, True, everywhere))
    issues.extend(london_issues(vctx, physics_spec, settings_values, MAGNETIC_AC_3D_TYPE_NAME))
    if everywhere:
        issues.extend(_everywhere_issues(vctx, physics_spec, settings_values))
    issues.extend(periodic_litz_issues(vctx, physics_spec))
    n_external = sum(1 for feature in physics_spec.features if feature.enabled and feature.type == 'external_field')
    if n_external > 1:
        issues.append(Issue('error', path, f'{n_external} external_field features: at most one per physics'))
    issues.extend(face_conflicts(vctx, physics_spec, _FACE_FEATURES, path))
    if not scipy_available():
        issues.append(Issue('error', path, f'{MAGNETIC_AC_3D_TYPE_NAME} assembles on the host with scipy: pip install '
                                           'scipy'))
        return issues
    resolved = (vctx.solvers(physics_spec) or {}).get('linear')
    if resolved is not None and resolved.values.get('back_end') == 'cusolver_qr':
        issues.append(Issue('error', path, f"linear solver '{resolved.node}': {MAGNETIC_AC_3D_TYPE_NAME} factorises "
                                           'host matrices: use a host direct or cuDSS back end, or Automatic'))
    mesh = vctx.mesh
    if mesh is not None and mesh.kind == TETRAHEDRON_MESH:
        unknowns = _unknowns(mesh, settings_values) + bordered_conductor_rows(physics_spec)
        if not superlu_sized(vctx, physics_spec, unknowns):
            pass   # cuDSS, MUMPS and PARDISO judge their own estimate
        elif unknowns > SPLU_VECTOR_3D_LIMIT_UNKNOWNS:
            issues.append(Issue('error', path, f'{unknowns:,} complex unknowns exceed the {SPLU_VECTOR_3D_LIMIT_UNKNOWNS:,} '
                                               'limit of the host direct solver: coarsen the mesh away from the '
                                               'conductors, use linear elements or run on the gpu with cuDSS, or take '
                                               f'{host_library_remedy()}'))
        elif unknowns > SPLU_VECTOR_3D_WARN_UNKNOWNS:
            issues.append(Issue('warning', path, f'{unknowns:,} complex unknowns: the host direct factor needs many GB '
                                                 'and minutes; consider cuDSS on the gpu backend, '
                                                 f'or {host_library_remedy()}'))
    if not everywhere and reports_model_checks(vctx, physics_spec, MAGNETIC_AC_3D_TYPE_NAME) and not any(
            conducts(properties, vctx.parameters, 'sigma_dc') or sets_london_depth(properties, vctx.parameters)
            or not stays_idle(vctx, properties, SIGMA_DC_ENTRIES)
            for _, properties, _ in selected_material_data(vctx.spec)):
        issues.append(Issue('info', path, 'no selected material sets sigma_dc > 0: the solve is magnetostatics at '
                                          'phase 0 (no eddy currents)'))
    nonlinearity = settings_values.get('ac_nonlinearity', NO_NONLINEARITY)
    if nonlinearity == NO_NONLINEARITY and reports_model_checks(vctx, physics_spec, MAGNETIC_AC_3D_TYPE_NAME):
        for name in saturating_material_names(vctx):
            issues.append(Issue('warning', ('material', name),
                                f"material '{name}' sets {SATURATION_ARRAY} or {BH_CURVE_PROPERTY}, which "
                                f"{MAGNETIC_AC_3D_TYPE_NAME} '{physics_spec.name}' ignores (ac_nonlinearity 'none': "
                                "linear phasors at mu_dc; set 'effective_curve' or 'small_signal' to use the curve)"))
    issues.extend(nonlinear_material_issues(vctx, physics_spec, nonlinearity, MAGNETIC_AC_3D_TYPE_NAME,
                                            ('mu_dc', 'mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz')))
    issues.extend(nonlinear_setting_issues(vctx, physics_spec, settings_values, 'magnetostatics_3d'))
    return issues


# ---- physics factory, estimates ----
def _create(ctx, physics_spec, values):
    """MagneticACFEMPhysics3D with the build's 'linear' runtime and the model mirror planes in this physics' signs
    (before the features: coil and conductor image factors)."""
    from .solver_ac_fem3d import MagneticACFEMPhysics3D   # lazy: the solver imports cupy
    solver = MagneticACFEMPhysics3D(ctx.domain, values['frequency'], discretization=values['discretization'],
                                    gauge_regularization=values['gauge_regularization'],
                                    host_solver=ctx.solvers(physics_spec.name)['linear'],
                                    displacement=bool(values[DISPLACEMENT_SETTING]),
                                    displacement_region=values[DISPLACEMENT_REGION_SETTING],
                                    superconductivity=bool(values[SUPERCONDUCTIVITY_SETTING]),
                                    **nonlinear_arguments(values))
    solver.set_mirror_faces(mirror_faces(ctx.spec, physics_spec.name))
    apply_periodic_conditions(ctx, physics_spec, solver)   # periodic / sector ties and copy factor: before the coils
    add_effective_curves(ctx, solver, values)   # one add_bh_curve per bh_curve region (effective_curve)
    ctx.follow_parameters(physics_spec.settings, values, ('frequency',), solver.set_frequency, solver,
                          f"physics '{physics_spec.name}' frequency")
    return solver


_N_FIELDS = len(AC_3D_FIELD_NAMES)
_POINT_VALUES = 14   # complex128 rule-point values of one post-processing chunk (A, B, E, J, densities; uncalibrated)
_MOTION_POINT_VALUES = 5   # moving conductors: E + v x B, v x B, the current and B of the moving rows, positions, force
_CSR_COPIES = 5      # complex host CSR copies (solver_ac_fem3d._OperatorParts): the full S = K + alpha M and
#                      M(sigma), one's free rows while it is eliminated, the kept free blocks of S and M(sigma) and
#                      the per-frequency sum (the full ones are freed as they are eliminated: an upper figure)
_DISPLACEMENT_CSR_COPIES = 1   # displacement_current: M(eps0 eps_dc) and its kept free block (real; upper figure)
TIE_INDEX_ARRAYS = 5     # int64 per dof of the periodic ties: union-find parents, roots, root slots, P indices / rows
_TANGENT_POINTS = 14   # rule points of a small-signal tangent block (upper figure, degree 4): (q, 3, 3) D and P^T D P


def _memory_estimate(settings_values, mesh, context):
    """Host: the complex CSR copies of one assembly, the streamed assembly (a chunk of blocks, the kept slot map),
    the factor (SuperLU at its counted fill; MUMPS / PARDISO scaled; cuDSS: harmonic_direct.cudss_ldlt_items; the
    unknowns include the conductor border rows), the element results and materials, dof maps, one post-processing
    chunk, with solid conductors their potentials and couplings, the bordered copy of the free block and the kept
    eddy conductivities; device: the float32 element state (uncalibrated)."""
    from .solver_ac_fem3d import POST_CHUNK   # lazy: the solver imports cupy
    order = element_order(settings_values)
    rows = bordered_conductor_rows(context.physics_spec)
    dofs = _unknowns(mesh, settings_values) + rows
    elements = int(mesh.n_elements)
    entries = int(round(_ROW_ENTRIES[order] * dofs))
    local = _LOCAL_DOFS[order]
    moving = bool(motion_term_features(context.physics_spec))   # a motion term: nonsymmetric, an LU
    factor_items = host_ldlt_factor_items(context, 'SuperLU L + U factors (complex128, 3D curl-curl counted fill)',
                                          mesh_factor_entries(mesh, order, dofs, element='nedelec',
                                                              periodic=closed_axes(context.physics_spec, 3)), dofs,
                                                              entries,
                                          symmetric=not moving)
    displacement = bool(settings_values.get(DISPLACEMENT_SETTING))
    london = bool(settings_values.get(SUPERCONDUCTIVITY_SETTING))
    copies = _CSR_COPIES + _DISPLACEMENT_CSR_COPIES * (int(displacement) + int(london))
    built_items = (('host matrices (complex128 CSR copies: the kept frequency-independent parts and their sum)',
                    copies * COMPLEX128_CSR_ENTRY_BYTES * entries),
                   ('streamed assembly: one chunk of curl and mass blocks (complex128) and the kept slot map',
                    nedelec_stream_bytes(elements, local, 2 + int(displacement) + int(london) + int(moving))),
                   ('Nedelec dof maps, A and loads (host)', INT64_BYTES * (local + 6) * elements
                    + 4 * COMPLEX128_BYTES * dofs),
                   ('element results and materials (host float64 / complex128)',
                    (_N_FIELDS + 9) * FLOAT64_BYTES * elements + 3 * COMPLEX128_BYTES * elements))
    conductors = sum(1 for feature in context.physics_spec.features
                     if feature.enabled and feature.type == 'solid_conductor')
    conductor_items = ()
    if conductors:   # phi0, g, c per conductor; the bordered copy of the free block; the kept sigma_eddy (n, 3)
        # displacement_current: c complex (the real one of the binding replaced) and one conductor's complex
        # admittivity mass (CSR, its share of the operator entries; a guess at the whole operator, bounded)
        complex_coupling = (conductors * (COMPLEX128_BYTES - FLOAT64_BYTES) * dofs
                            + COMPLEX128_CSR_ENTRY_BYTES * entries if displacement or london else 0)
        conductor_items = (('solid-conductor potentials, couplings and the bordered matrix (host)',
                            3 * conductors * FLOAT64_BYTES * dofs + complex_coupling
                            + (COMPLEX128_CSR_ENTRY_BYTES * entries if rows else 0) + 3 * FLOAT64_BYTES * elements),)
    point_values = _POINT_VALUES + (_MOTION_POINT_VALUES if moving_features(context.physics_spec) else 0)
    shown_item = ('rule-point values of one post-processing chunk (complex128)',
                  point_values * 3 * 11 * COMPLEX128_BYTES * min(elements, POST_CHUNK))
    fields_item = (f'element fields ({_N_FIELDS} x float32)', _N_FIELDS * FLOAT32_BYTES * elements)
    built_items += nonlinear_memory_items(settings_values, context, elements, 3)
    if enabled_periodic(context.physics_spec):
        # (the reduced blocks: among the CSR copies; quadratic: the second entries of P in cut-face rows not counted)
        built_items += (('periodic tie map: classes, P and the slot map of P^T K P (host)',
                         TIE_INDEX_ARRAYS * INT64_BYTES * dofs + FLOAT64_CSR_ENTRY_BYTES * dofs
                         + (INT64_BYTES + FLOAT64_BYTES) * entries),)
    built_items += displacement_memory_items(settings_values, elements, 3)
    built_items += london_memory_items(settings_values, elements, 3)
    built_items += moving_memory_items_3d(context.physics_spec, elements, entries, order, local)
    if has_interior_sheets(context.physics_spec):   # _split_sheets: the split map's own element dofs (one per physics)
        built_items += (('interior thin layers: split Nedelec dof map (int64 element dofs)',
                         INT64_BYTES * local * elements),)
    litz = any(feature.enabled and feature.type == 'coil' and feature.params.get('winding') == 'litz'
               for feature in context.physics_spec.features)
    if settings_values.get('ac_nonlinearity') == SMALL_SIGNAL or litz:   # nedelec_curl_tangent_blocks_3d, one chunk
        # (litz: real and imaginary calls into complex blocks), the off-diagonal reluctivities nu_cross (n, 3)
        built_items += (('small-signal / litz tensor curl blocks of one chunk (float64 calls, complex128 sum) and '
                         'the cross reluctivities (complex128)',
                         (3 * local * local + 2 * 9 * _TANGENT_POINTS) * FLOAT64_BYTES * min(elements, POST_CHUNK)
                         + 3 * COMPLEX128_BYTES * elements),)
    cudss = cudss_ldlt_items(context, dofs, entries, _OPERATOR_PROPERTY_NAMES, dimensions=3, symmetric=not moving)
    if conductors:
        from ...model.schema import solver_backend
        from ...solvers.sparse_direct import expected_back_end
        linear = context.solvers.get('linear')
        back_end = ('scipy_splu' if linear is None else
                    expected_back_end(linear.values, solver_backend(context.spec),
                                      n_unknowns=dofs))
        before = (conductor_potential_step(conductors, back_end, [label for label, _ in conductor_items]),)
    else:
        before = ()
    method = harmonic_direct_method(settings_values, context,
                                    (dofs - rows, 'mesh edges' + (' and faces (two each)' if order == 2 else '')), rows,
                                    {'assembled': [label for label, _ in built_items],
                                     'factor': [label for label, _ in factor_items] + cudss.pop('factor'),
                                     'solve': cudss.pop('solve'), 'fields': [shown_item[0], fields_item[0]]}, True,
                                    _OPERATOR_PROPERTY_NAMES,
                                    teaching=ac3d_teaching(float(settings_values['frequency']), conductors,
                                                           moving, displaced_everywhere(settings_values)),
                                    before=before, symmetric=not moving)
    exterior = exterior_solve_text(context.physics_spec)
    if exterior:   # in the set-up box: finalize builds the block
        method = replace(method, set_up=method.set_up + exterior)
    return MemoryEstimate.from_items((fields_item,),
                                     host_items=factor_items + built_items + conductor_items + (shown_item,),
                                     methods=(method,), **cudss)


def has_interior_sheets(physics_spec) -> bool:
    """An enabled thin_layer selects anything but outer faces (objects: an interior sheet; raw names, a guess)."""
    return any(feature.enabled and feature.type == 'thin_layer'
               and any(name not in FACES_3D for name in (feature.selection or ()))
               for feature in physics_spec.features)


def nedelec_build_time(settings_values, mesh, context, shapes):
    """A bem_exterior's dense block (exterior_build_time) and interior thin layers: the Nedelec dof split
    of the first host build (fem.interface_layers: host passes over the element edge table and the linking faces, a
    connected-components grouping, the split map's copy) and their two-port blocks (faces guessed as the
    selections' surfaces); later rebuilds re-assemble the blocks with the operator (not estimated, as the volume
    assembly)."""
    layers = [feature for feature in context.physics_spec.features
              if feature.enabled and feature.type == 'thin_layer']
    faces = sum(sheet_faces_guess(context.selection_cells(feature.selection, shapes)) for feature in layers)
    exterior = exterior_build_time(settings_values, mesh, context, shapes, complex_operator=True)
    if not faces:
        return exterior
    order = element_order(settings_values)
    trace = SHEET_TRACE_DOFS[order]
    table_bytes = 6 * int(mesh.n_elements) * (_LOCAL_DOFS[order] + 6) * INT64_BYTES
    block_bytes = faces * (2 * trace) ** 2 * (COMPLEX128_BYTES + 2 * COMPLEX128_CSR_ENTRY_BYTES)
    sheets = te.TimeEstimate((te.TimeItem(
        'interior thin layers: dof split and two-port blocks', 'setup', 1.0, 'guess',
        (te.HostStream(table_bytes + block_bytes), te.PythonCalls(60 * len(layers)))),))
    return te.combine((sheets, exterior))


def _time_estimate(settings_values, mesh, context):
    """The 'linear' factor and solves of the complex Nedelec system (one factorisation; an operator following a state
    refactorises on cuDSS, else recycles by GMRES: counted as a factorisation here); assembly and post-processing are
    not estimated."""
    order = element_order(settings_values)
    unknowns = float(free_unknowns(mesh, settings_values, context) + bordered_conductor_rows(context.physics_spec))
    rebuilds = material_follows_state(context, _OPERATOR_PROPERTY_NAMES)
    driven = coupling_target(context) or rebuilds
    solves, kind, _ = context.static_solves() if driven else (1.0, 'exact', None)
    on_cudss = linear_solver_cudss(context.solvers)
    host = {} if on_cudss else {'backend': 'cpu'}
    # one field solve per circuit port column and operator
    ports = circuit_port_count(context.physics_spec, _DEVICE_FEATURES)
    scale = lu_factor_scale(context.physics_spec, context, unknowns)   # moving conductors: an LU
    host.update({'factor_scale': scale} if scale != 1.0 else {})
    linear = context.solver_work('linear', unknowns=unknowns, nnz=_ROW_ENTRIES[order] * unknowns, value_bytes=16,
                                 dimensions=3,
                                 solves=((2.0 if displaced_everywhere(settings_values) else 1.0)   # one refinement step
                                         * (solves + ports * (solves if rebuilds else 1.0))),
                                 solves_kind=kind, per_step=False,
                                 factorizations=solves if rebuilds else 1.0,
                                 factorizations_kind=kind if rebuilds else 'exact', factorizations_per_step=False,
                                 **host)
    conductors = any(feature.enabled and feature.type == 'solid_conductor' for feature in context.physics_spec.features)
    not_estimated = ('tetrahedron Nedelec assembly and post-processing',) + (
        ('solid-conductor terminal potentials (one more factorisation each, at the first solve)',)
        if conductors else ()) + (
        ('solid-conductor admittivity masses (displacement current, superconductors: one Nedelec mass per conductor '
         'and build)',)
        if conductors and any(settings_values.get(name) for name in (DISPLACEMENT_SETTING, SUPERCONDUCTIVITY_SETTING))
        else ()) + (
        ("infinite-element layer: its blocks at a rule 2 degrees higher, once more for the layer's own matrices",)
        if has_infinite_elements(context.physics_spec) else ()) + (
        ('periodic / sector reduction P^T K P (per operator part and build)',)
        if enabled_periodic(context.physics_spec) else ()) + (
        ('litz windings: the strand directions (one curl T pass at the coil) and their tensor curl blocks (two '
         'tangent-block calls per winding element and build, beside the assembly)',)
        if any(feature.enabled and feature.type == 'coil' and feature.params.get('winding') == 'litz'
               for feature in context.physics_spec.features) else ()) + (
        ("moving conductors: the motion term's blocks (one curl and one vector basis per moving element, beside the "
         'assembly) and the force and power totals of every solve',)
        if moving_features(context.physics_spec) else ()) + (
        ('winding capacitances and their matrices: one real electrostatic factorisation each on the Lagrange nodes '
         '(two with a mirror plane normal to the coil axis), at the first solve',)
        if any(feature.enabled and feature.type in (WINDING_CAPACITANCE_FEATURE, WINDING_CAPACITANCE_MATRIX_FEATURE)
               for feature in context.physics_spec.features) else ()) + lu_not_estimated(context.physics_spec, context)
    nonlinear = nonlinear_time_estimate(settings_values, context, unknowns, _ROW_ENTRIES[order] * unknowns, 3, solves,
                                        kind)
    return te.combine((te.TimeEstimate(not_estimated=not_estimated), linear, nonlinear))


def _scalar_outputs(settings_values, physics_spec):
    """energy, eddy_loss, magnetic_loss (electric_energy with displacement_current; KINETIC_SCALARS with
    superconductivity), then <coil>_<key> per enabled coil feature, <conductor>_<key> and <conductor>_loss per enabled
    solid_conductor, <feature>_loss per impedance_boundary / thin_layer and core_loss, the winding capacitances', their
    matrices' and the moving conductors' (moving_scalar_names_3d), then with coils winding_loss."""
    names = ['energy', 'eddy_loss', 'magnetic_loss', *displacement_scalar_names(settings_values),
             *kinetic_scalar_names(settings_values)]
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'coil':
            names.extend(f'{feature.name}_{key}' for key in COIL_RESULT_KEYS)
        elif feature.enabled and feature.type == 'solid_conductor':
            names.extend(f'{feature.name}_{key}' for key in _CONDUCTOR_COLUMNS)
        elif feature.enabled and feature.type in ('impedance_boundary', 'thin_layer'):
            names.append(f'{feature.name}_loss')
    return tuple(names + winding_capacitance_scalar_names(physics_spec) + core_loss_scalar_names(physics_spec)
                 + tuned_scalar_names(physics_spec)
                 + moving_scalar_names_3d(physics_spec) + winding_loss_scalar_names(physics_spec))


def _mesh_method(spec, physics_spec, settings_values, mesh_kind, parameters):
    order = 'quadratic' if element_order(settings_values) == 2 else 'linear'
    return (f'Edge (Nedelec) finite elements on tetrahedra ({order}) for the complex vector potential, solved directly '
            'once per frequency.', [])


# ---- texts ----
_INSULATION_DESCRIPTION = (
    'n x A = 0 on the selected outer faces (with an external_field: n x A = n x A0 of the applied field): B . n = 0, '
    'field lines run along the face; a distant boundary (open space: infinite_elements or bem_exterior). The default '
    'of every outer face no other feature sets; '
    'solid-conductor terminals lie on such faces. Not a mirror plane of this physics (antisymmetry is); on a mirror '
    "plane of another physics it makes this physics' image odd.")
_PMC_DESCRIPTION = (
    'n x H = 0 on the selected outer faces (natural condition): field lines cross the face at right angles, e.g. a '
    'face next to ideal iron. Not a mirror plane of this physics (symmetry is: the same condition with every total '
    "unfolded); on a mirror plane of another physics it makes this physics' image even.")
_FIELD_DESCRIPTION = (
    'Applied tangential magnetic field n x H = n x H0 on the selected outer faces (phase 0, peak amplitude), the '
    'natural condition with the load -int W . (n x H0) dS: e.g. a uniform field H0 parallel to a slab on the faces '
    'beside it. Normal components of H0 do nothing.')
_EXTERNAL_DESCRIPTION = (
    "Uniform applied flux density amplitude (phase 0), selection 'all' only, one per physics: every insulation face "
    'holds n x A0, A0 = B x (r - c) / 2 (exact in the edge-element space), c the window centre. Keep conductors a few '
    'sizes from the window faces. Beside model mirror planes the field must fit each: normal to a symmetry / perfect '
    'magnetic conductor plane (n x H = 0), along an antisymmetry / insulation plane (n x A = 0; c then lies on it, so '
    'n x A0 = 0 there); a 1/8 model in a uniform field is the full model cut. With a bem_exterior the field is applied '
    'at infinity instead (no face held) and conductors may reach the exterior faces. Two odd planes on one axis with a '
    'field along them are an error (the reference point cannot lie on both).')
_COIL_DESCRIPTION = (
    'Stranded coil around the axis (param axis) on the selected winding objects, e.g. a box minus a smaller one: every '
    'section normal to the axis must close around a hole inside the window (the magnetostatics_3d edge drive T, J = '
    'turns I curl(T per ampere), exactly turns I through the hole). No eddy current flows in the winding. Result '
    "'table': one row [feature, " + ', '.join(COIL_RESULT_KEYS) + '] of the latest solve (also scalars '
    '<feature>_<key>): current, terminal voltage V = R_dc I + j omega flux linkage (flux linkage = int T / I . B dV, '
    'every source included), Z = V / I: resistance Re Z, inductance Im Z / omega, power Re(V I*) / 2; R_dc = int |J|^2 '
    '/ (fill_factor sigma_dc) per A^2 over the winding (0 where sigma_dc is unset). drive circuit: an '
    'external_circuit feature sets the current (the circuit names the coil). A winding reaching model mirror planes '
    'is the unfolded coil (its images in series: voltage, flux linkage and R_dc x 2 per plane; result extra '
    "mirror_factor). winding 'litz' (homogenization.py): turns x strands round strands of strand_diameter, fill = "
    'turns strands pi d^2 / 4 / S with S = turns V / int |curl T| dV the mean winding cross-section (one fill for the '
    'whole winding). Per winding element the strand direction d = curl T / |curl T| (constant per element) sets the '
    'reluctivity tensor nu_t (I - d d^T) + nu_a d d^T: across the strands nu_t = 1 / (mu0 mu_t), mu_t the 2D Maxwell '
    'Garnett proximity permeability (low frequency loss fill a^2 sigma omega^2 B^2 / 8 per volume); along them nu_a = '
    '1 / (mu0 (1 + fill beta)), the exact parallel mix of straight strands (half that loss). The proximity loss is '
    'part of magnetic_loss / q_magnetic; the skin effect and the strands\' local field multiply R_dc by the complex '
    'factor sigma rho_litz(omega) (resistance and voltage; the skin loss is Re(R) |I|^2 / 2 within power). '
    'Approximated: the strands follow curl T exactly (no twist or pitch: a twisted bundle\'s strands lean off the '
    'current direction and mix the two permeabilities), one mean fill and ideal transposition (equal strand '
    'currents); elements with curl T = 0 take nu_t on every axis. Needs mu_dc = 1 (up to 1e-3 off it: computed '
    'as 1, with a warning), no mu_dc_loss and one sigma_dc (the strand metal) on the winding '
    "(solver_defaults.model_check 'warning': mu_dc and its loss ignored, the mean sigma_dc), not inside a "
    'laminated core, effective_curve / small_signal element or another litz winding; straight-sided (affine) '
    'elements only.')
_LITZ = (('winding', ('litz',)),)
_LITZ_PARAMS = tuple(replace(param, visible_if=() if param.name == 'winding' else _LITZ,
                             help=('\'uniform\': R_dc from fill_factor; \'litz\': round strands homogenized at the '
                                   'frequency, the strand-direction tensor permeability of the winding and a complex '
                                   'skin resistance (feature description); leave fill_factor at 1.')
                             if param.name == 'winding' else param.help)
                     for param in litz_coil_params())
_CONDUCTOR_DESCRIPTION = (
    'Solid (massive) conductor on the selected domains between two terminals: its faces on the window sides plus_face '
    'and minus_face (n x A = 0 faces: magnetic_insulation or antisymmetry; electrodes). E = -j omega A - V grad phi0, '
    'phi0 the DC potential (1 on the plus terminal, 0 on the minus one, solved once per build), so the current I = j '
    'omega int sigma A . grad phi0 dV + V G_c enters at plus (G_c = int sigma |grad phi0|^2 dV). drive voltage: the '
    'complex V = voltage e^(j phase); current: I = current e^(j phase) (V a bordered unknown); circuit: an '
    'external_circuit feature naming the conductor. sigma_dc > 0 on every axis (or, with superconductivity, '
    'london_depth > 0) in every element; not on a coil or another conductor. '
    "Result 'table': one row [feature, " + ', '.join(_CONDUCTOR_COLUMNS) + '] of the latest solve '
    '(also scalars <feature>_<key>): Z = V / I -> resistance, inductance Im Z / omega, power Re(V I*) / 2 = loss + '
    'the magnetic loss of its field (exactly; + the loss and mechanical power of moving conductors); loss = int '
    'sigma |E|^2 / 2 dV over the conductor (part of q_eddy and eddy_loss); extras dc_resistance (0 for a '
    'superconductor, nan for a mixed one), current_factor, voltage_factor. Mirror planes: voltage, current and results '
    'belong to the unfolded conductor; reaching a symmetry plane joins its image in parallel (current_factor 2), a '
    'terminal on an antisymmetry plane joins its image in series (voltage_factor 2); reaching an antisymmetry plane '
    'elsewhere, a terminal on a symmetry plane or both terminals on mirror planes are errors.')
_IMPEDANCE_DESCRIPTION = (
    'Leontovich surface impedance of a good conductor (conductivity sigma, relative_permeability mu_r) whose skin '
    'depth delta is small against its size and radius of curvature: E_t = Z_s n x H, Z_s = (1 + j) / (sigma delta), '
    'as the Robin term nu_c gamma int (n x A) . (n x W) dS (gamma = (1 + j) / delta). Selected domain objects: their '
    'cells leave the solve (no field inside; edges only they touch held at 0) and their surface against the solved '
    'region carries the impedance; selected outer faces: the conductor lies beyond the window (the face becomes '
    'natural: no other face condition and no mirror plane there). Loss per area |H_t|^2 / (2 sigma delta), energy '
    'delta mu0 mu_r |H_t|^2 / 8; result table [feature, loss, energy] (W, J, unfolded) and scalar <feature>_loss (not '
    'in eddy_loss; magnetic_3d_heat_induction puts it into the conductor element across each face, its skin, or on an '
    'outer face into the solved element beside it). The conductor may not overlap coils, solid conductors or the '
    'opening of a coil (its drive field T); at a periodic_condition it must continue as its own image on the other '
    'cut.')
_THIN_LAYER_DESCRIPTION = (
    'A conducting / magnetic sheet (thickness d, conductivity sigma, relative_permeability mu_r), unmeshed, exact for '
    'any d / delta through the thickness. On selected outer faces one-sided with backing behind it: insulation (n x A '
    '= 0 behind, e.g. a metal wall on a conducting case) or symmetry (n x H = 0 behind: the half of a sheet of '
    'thickness 2 d on a mirror plane): the Robin term nu gamma coth(gamma d) (insulation) or nu gamma tanh(gamma d) '
    '(symmetry) on the tangential A (the face becomes natural: no other face condition and no mirror plane there). On '
    'the surface of selected domain objects (their faces between two window elements; faces on the window boundary '
    'are dropped): an interior sheet with the tangential A doubled across it (one value per side) and the exact '
    'two-port nu gamma [[coth, -csch], [-csch, coth]](gamma d) between the two sides; where the sheet ends inside the '
    'domain its rim keeps one tangential A (continuous across the rim). It may not touch coils (their winding or '
    'opening), solid or moving conductors, impedance-boundary conductors or infinite elements, reach a periodic cut or '
    'meet another sheet at an edge (three sides). The element fields (B, J, probes) show each element its own side. '
    'Result table [feature, loss, energy] (W, J, unfolded) and scalar <feature>_loss (not in eddy_loss; '
    'magnetic_3d_heat_induction puts it into the element beside each outer face, half into each element beside an '
    'interior face).')
_PROBE_DESCRIPTION = ('|B| or |J| (amplitudes of the complex vectors) evaluated at the point, one sample per solve '
                      'plus one at the end of the run.')
_SCALARS_HELP = (
    'energy [J]: time-averaged magnetic energy (1/4) Re int B* . nu B dV plus that of the thin_gap features '
    'and of the open space beyond a bem_exterior (with an external_field: of the scattered field there); '
    'eddy_loss [W]: time-averaged ohmic loss int sigma_dc |E|^2 / 2 dV of the eddy currents and solid conductors '
    '(windings excluded; E + v x B in moving conductors); winding_loss [W] (with coils): resistive loss of the '
    'windings, the sum of Re R |I|^2 / 2 (R_dc with a litz winding\'s skin effect; its proximity loss is in '
    'magnetic_loss; 0 for windings of sigma_dc 0), which magnetic_3d_heat_induction hands to the heat; '
    'magnetic_loss [W]: (omega / 2) Im int B* . nu B dV '
    '(mu_dc_loss); with displacement_current electric_energy [J]: (1/4) int eps0 eps_dc |E|^2 dV over the conducting '
    "elements, or every element with displacement_region 'everywhere' (not in energy); with superconductivity "
    "kinetic_energy [J]: the supercurrent carriers' time-averaged energy, int mu0 lambda^2 |J_s|^2 / 4 dV (not in "
    'energy), and kinetic_fraction = kinetic_energy / (energy + kinetic_energy); each over the unfolded model (x 2 per '
    'mirror plane); per enabled coil <coil>_'
    + ', <coil>_'.join(COIL_RESULT_KEYS) + ' as its table result; per enabled solid_conductor <conductor>_'
    + ', <conductor>_'.join(_CONDUCTOR_COLUMNS) + ' as its table result; ' + WINDING_CAPACITANCE_SCALARS_HELP
    + 'per enabled impedance_boundary / thin_layer '
    '<feature>_loss [W] (not in eddy_loss, but in the heat of magnetic_3d_heat_induction; its energy is in energy); '
    'with moving_conductor features mechanical_power [W]: the time average of int v . (J x B) dV over them (the '
    "field's work rate on them: negative for a drag), and per feature <feature>_power, _loss, _force_x .. _torque_z "
    '[N, N m] and, rotating, _axis_torque [N m] as its table result; '
    + CORE_LOSS_SCALARS_HELP + ' [W]; ' + TUNED_SCALARS_HELP + '.')
_PHYSICS_DESCRIPTION = (
    '3D quasi-static time-harmonic magnetic fields (eddy currents) by the vector potential: curl(nu curl A) + j omega '
    'sigma_dc A = J_coil, nu = 1 / (mu0 (mu_dc - j mu_dc_loss)) per axis, phasors exp(+j omega t) of peak amplitude, '
    'E = -j omega A (no electric scalar potential: the eddy currents close inside each conductor; a conductor cut by '
    'the window face sees n x A = 0 there), except in solid_conductor features (E = -j omega A - V grad phi0, with '
    'terminals; driven by a voltage, a current or an external circuit) and moving_conductor features (a prescribed '
    'velocity v: J = sigma_dc (E + v x B)). Edge (Nedelec first kind) elements of degree '
    '2 (quadratic) or 1 on affine tetrahedra (setting discretization); in insulators A is fixed by a small '
    'regularisation (setting gauge_regularization). Setting displacement_current: sigma_dc + j omega eps0 eps_dc where '
    "sigma_dc > 0 (lossy dielectric conductors; insulators stay quasi-static, eps_dc != 1 there is refused), or with "
    "displacement_region 'everywhere' in every element: the full wave equation of the closed window, with the "
    'capacitance between conductors and its self-resonance. Setting superconductivity: materials with a London depth '
    'carry a supercurrent (part of J), kinetic inductance included. The capacitance between the turns of a coil: '
    'feature winding_capacitance (a capacitor across its terminals); between several coils: '
    'winding_capacitance_matrix. B, J (conduction plus displacement current), q_eddy, q_magnetic and w_mag are element '
    'means. Iron loss of laminated cores as a post-process: feature core_loss (Steinmetz / Bertotti from the B ellipse '
    'per rule point, field q_core). Outer faces default to magnetic insulation; open space beyond them: bem_exterior '
    '(no air mesh) or infinite_elements; symmetry (n x H = 0) and antisymmetry (n x A = 0) faces are model mirror '
    "planes (totals, coils and conductors unfolded; parity sectors are refused), and so are other physics' mirror "
    "planes, with the parity of this physics' face kind there. Periodic / antiperiodic conditions (periodic_condition) "
    'tie opposite faces or sector cuts; totals count every copy. One complex symmetric LDL^T per operator (an LU with '
    'a moving conductor), bordered by one row per current- or circuit-driven solid conductor, through the linear '
    'solver (Automatic: double cuDSS on the gpu backend with nvmath-python, else host SuperLU); a material change '
    'recycles the old factor by GMRES. Saturating materials (setting ac_nonlinearity): linear at mu_dc by default; '
    'effective_curve gives each one the effective permeability of its curve at the local peak |B| (fixed point; no '
    'harmonics); small_signal linearises about the static field of a magnetostatics_3d physics on the same tetrahedra, '
    'solved first in the same stationary study (full differential permeability tensor).')
_PHYSICS_SUMMARY = ('Alternating magnetic fields with eddy currents in 3D: skin effect, induction losses, coil and '
                    'busbar impedances on tetrahedron meshes.')


# ---- type ----
_H_PARAMS = tuple(Param(f'H_{axis}', 'float', 0.0, label=f'Applied magnetic field {axis}', unit='A/m',
                        help='Peak amplitude at phase 0 (tangential part used).',
                        tip=f'Strength of the applied magnetic field along {axis} at the face.') for axis in 'xyz')
MAGNETIC_AC_3D_FEATURES = (
    FeatureType('magnetic_insulation', 'Magnetic insulation', 'boundary_condition', 'boundary', allow_interior=False,
                summary='Makes the magnetic field run along the selected domain faces, as on a far boundary. Every '
                        'face without another condition has it.',
                description=_INSULATION_DESCRIPTION, apply=_face_setter('insulation'), grids=_GRIDS),
    FeatureType('perfect_magnetic_conductor', 'Perfect magnetic conductor', 'boundary_condition', 'boundary',
                allow_interior=False,
                summary='Makes the magnetic field cross the selected domain faces at right angles.',
                description=_PMC_DESCRIPTION, apply=_face_setter('perfect_magnetic_conductor'), grids=_GRIDS),
    *mirror_feature_types(_SETTINGS, _GRIDS),
    FeatureType('magnetic_field', 'Applied magnetic field', 'boundary_condition', 'boundary', allow_interior=False,
                params=_H_PARAMS,
                summary='Applies a given alternating magnetic field along the selected domain faces.',
                description=_FIELD_DESCRIPTION, apply=_face_setter('magnetic_field'), grids=_GRIDS),
    FeatureType('external_field', 'External magnetic field', 'domain_condition', 'domain', max_entities=1,
                params=tuple(Param(f'B_{axis}', 'float', 1e-3 if axis == 'z' else 0.0,
                                   label=f'Applied flux density {axis}', unit='T',
                                   help='Peak amplitude at phase 0 of the uniform applied flux density.',
                                   tip=f'Strength of the applied alternating field along {axis}.') for axis in 'xyz'),
                summary='Applies a uniform alternating magnetic field, held at the domain faces.',
                description=_EXTERNAL_DESCRIPTION, apply=_apply_external_field, validate=validate_external_field_3d,
                grids=_GRIDS),
    FeatureType('coil', 'Coil', 'domain_condition', 'domain', result_kind='table',
                params=(Param('axis', 'choice', 'z', label='Coil axis', choices=('x', 'y', 'z'),
                              help='Axis the winding circles.', tip='Direction of the coil axis.'),
                        Param('drive', 'choice', 'current', label='Drive', choices=('current', 'circuit'),
                              choice_labels=(('current', 'Current'), ('circuit', 'External circuit')),
                              help="'current': the current below; 'circuit': an external_circuit feature naming this "
                                   'coil sets it.',
                              tip='Whether the current is given or set by an external circuit.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),),
                              help='Peak, per turn, > 0 counter-clockwise seen from +axis.',
                              tip='Peak value of the alternating current in each turn.'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg', visible_if=(('drive', ('current',)),),
                              help='Of the current phasor.', tip='Phase shift of this current in degrees.'),
                        Param('turns', 'int', 1, label='Turns', unit='1', min=1, help='Spread over the winding.',
                              tip='Number of wire turns in the winding.'),
                        Param('fill_factor', 'float', 1.0, label='Copper fill factor', unit='1', min=0.0, max=1.0,
                              min_exclusive=True,
                              help='Conducting share of the winding; R_dc = int |J|^2 / (fill_factor sigma_dc).',
                              tip='Share of the winding cross-section that is wire; sets the coil resistance.'),
                        *_LITZ_PARAMS, *coil_path_params()),
                summary='A winding of many thin turns carrying an alternating current; reports its current, '
                        'voltage, resistance, inductance and loss.',
                description=_COIL_DESCRIPTION, apply=_apply_coil, result=_coil_result, memory_estimate=coil_memory_3d,
                validate=_validate_coil,
                grids=_GRIDS),
    FeatureType('solid_conductor', 'Solid conductor', 'domain_condition', 'domain', result_kind='table',
                params=(Param('plus_face', 'choice', 'x_lo', label='Plus terminal', choices=FACES_3D,
                              help="Window side of the plus terminal (the conductor's faces there; current enters "
                                   'here); a magnetic_insulation or antisymmetry face.',
                              tip='Window side where the current enters the conductor.'),
                        Param('minus_face', 'choice', 'x_hi', label='Minus terminal', choices=FACES_3D,
                              help='Window side of the minus terminal.', tip='Window side where the current leaves.'),
                        Param('drive', 'choice', 'voltage', label='Drive', choices=('voltage', 'current', 'circuit'),
                              choice_labels=(('voltage', 'Voltage'), ('current', 'Current'),
                                             ('circuit', 'External circuit')),
                              help="'voltage': V between the terminals; 'current': the net current I; 'circuit': an "
                                   'external_circuit feature naming this conductor. Values of the unfolded conductor '
                                   '(all its mirror images).',
                              tip='Whether the voltage, the current or a circuit drives the conductor.'),
                        Param('voltage', 'float', 1.0, label='Voltage amplitude', unit='V',
                              visible_if=(('drive', ('voltage',)),), help='Peak, phi plus - phi minus.',
                              tip='Peak voltage between the plus and minus terminals.'),
                        Param('current', 'float', 1.0, label='Current amplitude', unit='A',
                              visible_if=(('drive', ('current',)),), help='Peak, entering at the plus terminal.',
                              tip='Peak net current through the conductor.'),
                        Param('phase', 'float', 0.0, label='Phase', unit='deg',
                              visible_if=(('drive', ('voltage', 'current')),),
                              help='Of the voltage / current phasor.', tip='Phase shift in degrees.')),
                summary='A massive conductor between two terminal faces (a busbar, a plate with leads) with skin and '
                        'proximity effect; reports its current, voltage, impedance and loss.',
                description=_CONDUCTOR_DESCRIPTION, apply=_apply_solid_conductor, result=_conductor_result,
                validate=validate_solid_conductor, memory_estimate=conductor_memory_3d, memory_estimate_context=True,
                grids=_GRIDS),
    FeatureType('impedance_boundary', 'Impedance boundary', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('conductivity', 'float', 5.8e7, label='Conductivity', unit='S/m', min=0.0,
                              min_exclusive=True, help='sigma of the conductor.',
                              tip='Electrical conductivity of the conductor.\n\nCopper 5.8e7, aluminium 3.8e7.'),
                        Param('relative_permeability', 'float', 1.0, label='Relative permeability', unit='1',
                              min=0.0, min_exclusive=True, help='mu_r of the conductor (real).',
                              tip='Relative permeability of the conductor; 1 for copper or aluminium.')),
                summary='Replaces a good conductor by its surface: the field stays out of it apart from a thin skin '
                        'layer, whose loss is reported. Saves meshing the skin depth.',
                description=_IMPEDANCE_DESCRIPTION, apply=_apply_impedance_boundary, result=_surface_result,
                grids=_GRIDS),
    FeatureType('thin_layer', 'Thin conducting layer', 'boundary_condition', 'boundary', result_kind='table',
                params=(Param('thickness', 'float', 1e-4, label='Layer thickness', unit='m', min=0.0,
                              min_exclusive=True, help='Sheet thickness d; any d / delta.',
                              tip='Thickness of the sheet; it is not meshed.'),
                        Param('conductivity', 'float', 5.8e7, label='Conductivity', unit='S/m', min=0.0,
                              help='sigma of the sheet; 0: a purely magnetic sheet.',
                              tip='Electrical conductivity of the sheet.\n\nCopper 5.8e7, aluminium 3.8e7.'),
                        Param('relative_permeability', 'float', 1.0, label='Relative permeability', unit='1',
                              min=0.0, min_exclusive=True, help='mu_r of the sheet (real).',
                              tip='Relative permeability of the sheet; 1 for copper or aluminium.'),
                        Param('backing', 'choice', 'insulation', label='Behind the sheet',
                              choices=('insulation', 'symmetry'),
                              choice_labels=(('insulation', 'Magnetic insulation'), ('symmetry', 'Symmetry plane')),
                              help="Outer faces only: 'insulation' n x A = 0 behind the sheet, 'symmetry' n x H = 0 "
                                   'behind it.',
                              tip='What lies behind the sheet on an outer face (unused inside the domain).')),
                summary='A metal sheet too thin to mesh, on outer faces or on the surface of domain objects: shields '
                        'alternating fields with its eddy currents and reports its loss.',
                description=_THIN_LAYER_DESCRIPTION, apply=apply_thin_layer_3d, result=_surface_result,
                validate=validate_thin_layer_3d, memory_estimate=_thin_layer_memory, memory_estimate_context=True,
                grids=_GRIDS),
    thin_gap_feature_3d('Harmonic: energy is the time average d nu int |B_n|^2 dS / 4 (peak phasors), mean_B_n '
                        'averages the peak |B_n|. Refused inside a moving_conductor (a gap on its surface is '
                        'allowed).'),
    MOVING_CONDUCTOR_AC_3D,
    FeatureType('probe', 'Magnetic probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'B_abs', label='Quantity', choices=AC_3D_PROBE_COMPONENTS,
                              choice_labels=tuple((name, MAGNETIC_AC_3D_FIELD_INFOS[name].label)
                                                  for name in AC_3D_PROBE_COMPONENTS),
                              help='Amplitude sampled at the point.', tip='Quantity recorded at the point.'),),
                result_kind='timeseries',
                summary='Records the flux density or current density amplitude at a point after every solve.',
                description=_PROBE_DESCRIPTION, apply=_apply_probe, result=_probe_result,
                validate=validate_points_inside, grids=_GRIDS),
    external_circuit_feature(_DEVICE_FEATURES, _GRIDS, analyses=('harmonic',), tuning_issues=tuning_issues),
    core_loss_feature(_GRIDS, False, 'W', 'time averages in W'),
    impedance_matrix_feature(_GRIDS, False),
    winding_feature(_GRIDS, False),
    WINDING_CAPACITANCE,
    WINDING_CAPACITANCE_MATRIX,
    laminated_core_feature(_GRIDS, three_d=True),
    periodic_feature_type(three_d=True),
    INFINITE_ELEMENTS_AC_3D,
    BEM_EXTERIOR_AC_3D,
    magnetic_force_feature(3, _GRIDS, ac=True),
)

_FIELD_INFOS = tuple(MAGNETIC_AC_3D_FIELD_INFOS.values())

MAGNETIC_FIELDS_AC_3D = PhysicsType(
    name=MAGNETIC_AC_3D_TYPE_NAME,
    label='Magnetic Fields, AC (3D)',
    default_instance_name='magnetic',
    family='',
    group='electrical',
    dimensions=(3,),
    description=_PHYSICS_DESCRIPTION,
    summary=_PHYSICS_SUMMARY,
    settings=_SETTINGS,
    features=MAGNETIC_AC_3D_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=AC_UNSET_VALUES,
    ignored_material_properties=dict(IGNORED_MAGNET_LAW_NO_REMANENCE),
    material_schema=dict(MAGNETIC_AC_3D_SCHEMA),
    optional_material_schema={**{name: (0.0, (name,)) for name in ('mu_dc_loss', LONDON_ARRAY)},
                              SATURATION_ARRAY: OPTIONAL_MAGNETIC_3D_SCHEMA[SATURATION_ARRAY], **OPTIONAL_CURIE_SCHEMA,
                              **OPTIONAL_PERMITTIVITY_3D_SCHEMA},
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(STATIONARY_STUDY,),
    default_study={'type': STATIONARY_STUDY},
    uses_dispersion=False,
    create=_create,
    validate=_validate_ac_3d,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    build_time_estimate=nedelec_build_time,
    scalar_outputs=with_force_scalars(_scalar_outputs, 3),
    scalar_outputs_help=_SCALARS_HELP + force_scalars_help(3, ' Time averages.'),
    solver_roles={'linear': MAGNETIC_AC_3D_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host-assembled complex system; the float32 element state on the Domain's xp
    grids=_GRIDS,
    mesh_method=_mesh_method,
    mesh_periodic_axes=periodic_mesh_axes,
)


def _selftest_cases():
    """The magnetic_fields_ac_3d SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_ac_fem3d import AC_FEM_3D_SELFTEST_CASES
    from .selftests_ac_nonlinear import AC_NONLINEAR_3D_CASES
    from .selftests_ac_wave3d import AC_WAVE_3D_CASES
    from .selftests_body_force import BODY_FORCE_AC3D_SELFTEST_CASES
    from .selftests_core_loss import CORE_LOSS_AC_3D_CASES
    from .selftests_infinite import INFINITE_AC_3D_CASES
    from .selftests_mirror3d import MIRROR_AC_3D_CASES
    from .selftests_thin_layers import THIN_LAYER_AC_3D_CASES
    from .selftests_winding_capacitance import WINDING_CAPACITANCE_CASES
    return (AC_FEM_3D_SELFTEST_CASES + CORE_LOSS_AC_3D_CASES + MIRROR_AC_3D_CASES + AC_NONLINEAR_3D_CASES
            + THIN_LAYER_AC_3D_CASES + INFINITE_AC_3D_CASES + BODY_FORCE_AC3D_SELFTEST_CASES
            + WINDING_CAPACITANCE_CASES + AC_WAVE_3D_CASES)


def register(registry):
    """The magnetic_fields_ac_3d type, then its selftest loader."""
    registry.register_physics(MAGNETIC_FIELDS_AC_3D)
    registry.register_selftests(_selftest_cases)
