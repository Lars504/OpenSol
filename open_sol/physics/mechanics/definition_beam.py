"""Model-layer definition of the 'beam' physics type (beam.BeamPhysics on 1D models): settings (beam theory, section,
eigen target, time integration), features (end supports, end / point / distributed loads, probes, resonance and
buckling tables), validation, estimates and the self-test loader. Registered by definition.register (mechanics)."""
import math
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import FACES, TENSOR_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, window_cell_count
from ...core.monitors import probe_result
from ...model.definition_helpers import merged_materials, uses_time, validate_points_inside
from ...model.expressions import Expression, evaluate_scalar
from ...model.geometry import expand_entities
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, LINEAR_BUCKLING_STUDY, STATIONARY_STUDY,
                             TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, feature_path)
from .beam import (END_COLUMNS, FIELD_INFOS, PROBE_COMPONENTS, REACTION_COLUMNS, SUPPORT_HOLDS, THEORIES,
                   TIME_INTEGRATIONS, BeamPhysics)
from .definition_buckling import buckling_table_feature
from .definition_common import (DENSITY_PARAM, LOSS_PROPERTIES, background_context, frequency_probe_feature,
                                harmonic_support_result, plain_value, solid_study)
from .definition_constant_loads import (BEAM_CONSTANT_LOAD_PARAM, CONSTANT_COUPLED, CONSTANT_COUPLED_PARAM,
                                        CONSTANT_LOAD, constant_load_issues, constant_time_items,
                                        response_constant_issues, with_constant_loads, with_constant_settings,
                                        without_displacement)
from .definition_line_settlement import (SETTLEMENT_TEXT, settlement_issues, settlement_params,
                                         settlement_values)
from .definition_line_thermal import (EXPANSION_PARAM, EXPANSION_SCHEMA, TEMPERATURE_SLOT_DOC, thermal_load_feature,
                                      validate_thermal)
from .definition_unset import BEAM_UNSET_VALUES
from .material_params import POISSON_RATIO_PARAM, YOUNGS_MODULUS_PARAM
from .materials import LOSS_ARRAYS, OPTIONAL_LOSS_SCHEMA
from .plate_shell_dynamics import RAYLEIGH_CONSEQUENCE

BEAM_TYPE_NAME = 'beam'
_ENDS = FACES[:2]
_DYNAMIC = ('newmark', 'generalized_alpha')
_TIMOSHENKO_VISIBLE = (('theory', ('timoshenko',)),)
_ELEMENT_ENTRIES = 36            # 6 x 6 block per cell (K, M, K_G each)
_PYTHON_CALLS_PER_SOLVE = 60     # loads, banded solve, outputs (guess)

LOSS_FACTOR_PARAM = next(param for param in LOSS_PROPERTIES if param.name == LOSS_ARRAYS[0])
LINE_OPTIONAL_SCHEMA = {**EXPANSION_SCHEMA, LOSS_ARRAYS[0]: OPTIONAL_LOSS_SCHEMA[LOSS_ARRAYS[0]]}   # beam and frame

_SETTINGS = (
    Param('theory', 'choice', 'euler_bernoulli', label='Beam theory', choices=THEORIES,
          help='euler_bernoulli: plane sections stay normal to the axis (Hermite cubic, slender beams); timoshenko: '
               'shear deformation with kappa G A (exact two-node interdependent interpolation element, no shear '
               'locking) and the rotary inertia rho I in the mass.',
          tip='Euler-Bernoulli for slender beams; Timoshenko adds shear deformation for short, deep beams.'),
    Param('area', 'float', 1e-4, label='Cross-section area', unit='m^2', min=0.0, min_exclusive=True,
          help='A of the whole cross-section (axial stiffness E A, mass rho A per length, Timoshenko shear kappa G A).',
          tip='Area of the beam cross-section.\n\nRectangle b x h: b h.'),
    Param('second_moment', 'float', 1e-8, label='Second moment of area', unit='m^4', min=0.0, min_exclusive=True,
          help='I about the out-of-plane axis through the centroid (bending stiffness E I; Timoshenko rotary inertia '
               'rho I).',
          tip='Bending second moment of area about the out-of-plane axis.\n\nRectangle b x h (bending in h): '
              'b h^3 / 12.'),
    Param('shear_correction', 'float', 5.0 / 6.0, label='Shear correction factor', unit='1', min=0.0,
          min_exclusive=True, visible_if=_TIMOSHENKO_VISIBLE,
          help='kappa of the Timoshenko shear stiffness kappa G A, G = E / (2 (1 + nu)).',
          tip='Shear correction factor: 5/6 for a rectangle, about 0.9 for a solid circle.'),
    Param('target_frequency', 'float', 0.0, label='Eigenfrequency target', unit='Hz', min=0.0,
          help='Eigenfrequency study: the modes nearest this frequency come first (0: the lowest modes).',
          tip='The eigenfrequency study finds the modes closest to this frequency; 0 gives the lowest ones.'),
    Param('prestressed_modes', 'bool', False, label='Modes of the loaded structure',
          help='Eigenfrequency study: solve the static state of every load and temperature change first (at t = 0) and '
               'add the geometric stiffness of its axial forces, so tension raises and compression lowers the '
               'frequencies; refused past the buckling load. frequency_response: the same with the axial forces of '
               'what does not drive (temperature changes, displaced supports, loads ticked constant_load). Off: the '
               'unloaded structure.',
          tip='Tick to include how a pull tightens and a push softens the structure, as in a string or a loaded '
              'column.'),
    CONSTANT_COUPLED_PARAM,
    Param('time_integration', 'choice', 'newmark', label='Time integration', choices=TIME_INTEGRATIONS,
          help='time_dependent study: quasi_static (a static solve at the end of every step), newmark (average '
               'acceleration, no numerical damping) or generalized_alpha (Chung-Hulbert, damps the highest modes by '
               'rho_infinity); the consistent mass and Rayleigh damping alpha M + beta K.',
          tip='How time steps are taken: with inertia (newmark, generalized_alpha) or without it (quasi_static).'),
    Param('time_step', 'float', 1e-4, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Step of the time_dependent study (implicit: any size is stable; about 1 / 20 of the shortest period '
               'of interest for accuracy).',
          tip='Time step of the time-dependent study.'),
    Param('rho_infinity', 'float', 0.8, label='Spectral radius at infinity', unit='1', min=0.0, max=1.0,
          visible_if=(('time_integration', ('generalized_alpha',)),),
          help='generalized_alpha: 1 = no numerical damping, 0 = the most (high modes removed in one step).',
          tip='Numerical damping of the generalized-alpha scheme: 1 none, 0 the most.'),
    Param('rayleigh_alpha', 'float', 0.0, label='Rayleigh mass coefficient', unit='1/s',
          soft_min=0.0, soft_consequence=RAYLEIGH_CONSEQUENCE,
          help='alpha of the damping C = alpha M + beta K (modal damping ratio alpha / (2 omega) + beta omega / 2) of '
               'the newmark / generalized_alpha steps and the frequency_response study.',
          tip='Mass-proportional damping (damps low frequencies).'),
    Param('rayleigh_beta', 'float', 0.0, label='Rayleigh stiffness coefficient', unit='s',
          soft_min=0.0, soft_consequence=RAYLEIGH_CONSEQUENCE,
          help='beta of the damping C = alpha M + beta K (time steps and frequency_response).',
          tip='Stiffness-proportional damping (damps high frequencies).'),
)
_RHO_PARAM = replace(
    DENSITY_PARAM,
    help='Mass density: rho A per length (and rho I with Timoshenko) in the eigenfrequency and frequency_response '
         'studies and the dynamic time integrations, where every cell needs rho > 0. Typical: steel 7850, aluminium '
         '2700.',
    tip='Mass density, used by eigenfrequencies and dynamics.')


# ---- runtime helpers ----
def _time_function(ctx, value):
    """None, or a callable t -> float of a resolved time_dependent value (end-of-step values for implicit steps)."""
    if value is None:
        return None
    if uses_time(value):
        namespace = dict(ctx.parameters)

        def at(t):
            namespace['t'] = float(t)
            return evaluate_scalar(value, namespace)
        return at
    number = ctx.eval_scalar(value) if isinstance(value, (str, Expression)) else float(value)
    return lambda t: number


def _ends_of(selection):
    return [face for face in selection.outer_faces if face in _ENDS]


_SETTLEMENTS = {'fixed': ('u_x', 'u_y', 'rotation'), 'pinned': ('u_x', 'u_y'), 'roller': ('u_y',)}


def _support_apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        if selection.objects:
            raise ValueError(f"{kind} '{feature_spec.name}': a beam is supported at its ends x_lo / x_hi only")
        return solver.add_support(feature_spec.name, _ends_of(selection), kind,
                                  settlement_values(ctx, values, _SETTLEMENTS[kind], _time_function))
    return apply


def _support_result(session, solver, support, feature_spec, options):
    table = harmonic_support_result(solver, support)
    if table is not None:
        return table
    forces = solver.reaction(support)
    return {'kind': 'table', 'columns': list(REACTION_COLUMNS), 'units': ['', 'N', 'N', 'N*m'],
            'rows': [[support.name, *forces]], **dict(zip(REACTION_COLUMNS[1:], forces))}


def _apply_end_load(ctx, solver, feature_spec, values, selection):
    ends = _ends_of(selection)
    if selection.objects or len(ends) != 1:
        raise ValueError(f"end_load '{feature_spec.name}': select exactly one end, x_lo or x_hi")
    return solver.add_end_load(feature_spec.name, ends[0], *(_time_function(ctx, values[name])
                                                            for name in ('F_x', 'F_y', 'M_z')),
                               constant=values[CONSTANT_LOAD])


def _end_result(session, solver, end, feature_spec, options):
    values = solver.end_values(end)
    return {'kind': 'table', 'columns': list(END_COLUMNS), 'units': ['', 'm', 'm', 'rad'],
            'rows': [[end.name, *values]], **dict(zip(END_COLUMNS[1:], values))}


def _apply_point_load(ctx, solver, feature_spec, values, selection):
    loads = [_time_function(ctx, values[name]) for name in ('F_x', 'F_y', 'M_z')]
    for name in selection.objects:
        solver.add_point_load(ctx.point(name)[0], *loads, constant=values[CONSTANT_LOAD])


def _apply_distributed_load(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_distributed_load(mask, ctx.eval_field(values['q_x'], mask), ctx.eval_field(values['q_y'], mask),
                                _time_function(ctx, values['time_factor']), constant=values[CONSTANT_LOAD])


def _apply_thermal_load(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_thermal_load(mask, *(ctx.eval_field(values[name], mask)
                                    for name in ('temperature_change', 'temperature_gradient')),
                            _time_function(ctx, values['time_factor']))


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"beam_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_probe(ctx.point(selection.objects[0])[0], values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=FIELD_INFOS[probe.field_component].unit)


def _apply_frequency_probe(ctx, solver, feature_spec, values, selection):
    return solver.add_frequency_probe(ctx.point(selection.objects[0])[0], ('u_x', 'u_y'))


class _ResonanceTable:
    """Marker of a resonance_table / mode_shapes feature: its result reads the solver's eigen_solve."""


def _apply_resonance_table(ctx, solver, feature_spec, values, selection):
    return _ResonanceTable()


def _resonance_table_result(session, solver, table, feature_spec, options):
    from .modal import MODAL_TABLE_COLUMNS, MODAL_TABLE_UNITS
    solve = solver.eigen_solve
    if solve is None:
        raise ValueError(f"resonance_table '{feature_spec.name}': not solved yet (run an eigenfrequency study)")
    rows = [[number, resonance.frequency, resonance.omega]
            for number, resonance in enumerate(solve.resonances, start=1)]
    return {'kind': 'table', 'columns': list(MODAL_TABLE_COLUMNS), 'units': list(MODAL_TABLE_UNITS), 'rows': rows,
            'target_frequency': solve.info['target_frequency'], 'selected_resonance': solver.selected_resonance,
            'warnings': list(solve.info['warnings'])}


def _validate_resonance_table(vctx, physics_spec, feature_spec, values):
    if vctx.study_type == EIGENFREQUENCY_STUDY:
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f'resonance_table is filled only by an {EIGENFREQUENCY_STUDY} study (this model runs '
                  f'{vctx.study_type}): its result will be missing')]


def resonance_table_feature(grids):
    """The resonance_table FeatureType of a physics whose eigen solve lists resonances with frequency and omega (beam,
    plate: info target_frequency, solver.selected_resonance)."""
    return FeatureType('resonance_table', 'Resonance table', 'monitor', None, result_kind='table',
                       summary="Lists the vibration frequencies found by an 'Eigenfrequency' study.",
                       description="Modes of the last eigenfrequency solve, nearest target_frequency first. Result "
                                   "'table': resonance_number, frequency [Hz], angular_frequency [rad/s].",
                       apply=_apply_resonance_table, result=_resonance_table_result,
                       validate=_validate_resonance_table, grids=tuple(grids))


def _mode_shapes_result(session, solver, marker, feature_spec, options):
    from .structural_modes import structural_mode_shapes_result
    return structural_mode_shapes_result(solver, feature_spec.name)


def _validate_mode_shapes(vctx, physics_spec, feature_spec, values):
    """Error outside the study that solves the modes (gui_run_studies of the feature: the same rule)."""
    study = background_context(vctx, physics_spec).study_type
    if study == EIGENFREQUENCY_STUDY:
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f'mode_shapes keeps the vibration modes of an {EIGENFREQUENCY_STUDY} study (this model runs '
                  f'{study}): change the study, or remove the feature')]


def mode_shapes_feature(grids, body_text):
    """The mode_shapes FeatureType of a structural physics whose solver has mode_surface() (structural_modes: beam,
    frame, plate, shell); body_text: what the drawn body is."""
    return FeatureType('mode_shapes', 'Mode shapes', 'monitor', None, result_kind='mode_shapes',
                       summary='Keeps the shape of every vibration mode, so the modes can be animated in a web page.',
                       description=(
                           "Displacement of every mode of the last eigenfrequency solve on the surface of the drawn "
                           f"body: {body_text}. Result 'mode_shapes' in resonance_table order (real modes, no stress), "
                           'one per sweep value; Results.export_html, run --html and show --html animate it. A GUI '
                           'Compute and run --html add one when the model has none.'),
                       apply=_apply_resonance_table, result=_mode_shapes_result, validate=_validate_mode_shapes,
                       grids=tuple(grids), gui_run_studies=(EIGENFREQUENCY_STUDY,))


def _validate_end_feature(vctx, physics_spec, feature_spec, values):
    """Ends only (no object outlines); end_load: exactly one end."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.objects(feature_spec.selection):
        issues.append(Issue('error', path, f"{feature_spec.type} '{feature_spec.name}': a beam takes the ends x_lo / "
                                           'x_hi only, not objects'))
    if feature_spec.type == 'end_load' and len(_selected_ends(vctx, feature_spec)) != 1:
        issues.append(Issue('error', path, f"end_load '{feature_spec.name}': select exactly one end (x_lo or x_hi)"))
    return issues


def _selected_ends(vctx, feature_spec) -> list:
    try:
        return [name for name in expand_entities(vctx.spec, feature_spec.selection) if name in _ENDS]
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []


def _time_param(name, label, unit, help_text, tip, default=0.0):
    return Param(name, 'float', default, label=label, unit=unit, time_dependent=True, help=help_text, tip=tip)


_LOAD_PARAMS = (
    _time_param('F_x', 'Force x', 'N', 'Axial force along +x (may use t).', 'Force along the beam axis.'),
    _time_param('F_y', 'Force y', 'N', 'Transverse force along +y (may use t).', 'Force across the beam.'),
    _time_param('M_z', 'Moment', 'N*m', 'Counterclockwise moment about z (may use t).', 'Bending moment applied here.'),
)
_SUPPORT_TEXT = (" Result 'table' [feature, F_x, F_y, M_z] (extras F_x, F_y, M_z): the force and moment the support "
                 'exerts on the beam at the end of the last solve (with dynamics the inertia and damping forces too). '
                 'frequency_response: the complex amplitudes per frequency (F_x_re, F_x_im, ...).')


def _support_feature(kind, label, summary, held_text):
    return FeatureType(kind, label, 'boundary_condition', 'boundary', result_kind='table', summary=summary,
                       params=settlement_params(_SETTLEMENTS[kind]),
                       description=f'Holds {held_text} at the selected ends (x_lo / x_hi){SETTLEMENT_TEXT}.'
                                   f'{_SUPPORT_TEXT}',
                       apply=_support_apply(kind), result=_support_result, validate=_validate_end_feature,
                       grids=(TENSOR_MESH,))


_FEATURES = (
    _support_feature('fixed', 'Fixed', 'Clamps the selected end: no displacement, no rotation.',
                     'u_x, u_y and the rotation'),
    _support_feature('pinned', 'Pinned', 'Holds the selected end in place but lets it rotate.', 'u_x and u_y'),
    _support_feature('roller', 'Roller', 'Holds the selected end against transverse motion only (slides along the '
                                         'axis, rotates).', 'u_y'),
    FeatureType('end_load', 'End load', 'boundary_condition', 'boundary',
                params=(*_LOAD_PARAMS, BEAM_CONSTANT_LOAD_PARAM), result_kind='table',
                summary='Applies a force and a moment at one end of the beam.',
                description='Force (F_x, F_y) [N] and counterclockwise moment M_z [N m] at the selected end (exactly '
                            'one), expressions of t evaluated at the end of each step. Result \'table\' [feature, u_x, '
                            "u_y, rotation] of that end in the shown state (extras u_x, u_y, rotation).",
                apply=_apply_end_load, result=_end_result, validate=_validate_end_feature, grids=(TENSOR_MESH,)),
    FeatureType('point_load', 'Point load', 'source', 'point', params=(*_LOAD_PARAMS, BEAM_CONSTANT_LOAD_PARAM),
                object_kinds=('point',),
                summary='Applies a force and a moment at points along the beam.',
                description='Force and moment at each selected point x (consistent nodal loads of the element holding '
                            'it, exact for both theories).',
                apply=_apply_point_load, validate=validate_points_inside, grids=(TENSOR_MESH,)),
    FeatureType('distributed_load', 'Distributed load', 'domain_condition', 'domain',
                params=(Param('q_x', 'float', 0.0, label='Load x', unit='N/m', field_dependent=True,
                              help='Axial load per length along +x (may use x; uniform per cell).',
                              tip='Force per length along the axis.'),
                        Param('q_y', 'float', -1e3, label='Load y', unit='N/m', field_dependent=True,
                              help='Transverse load per length along +y (may use x; uniform per cell); gravity is '
                                   '-rho A g.',
                              tip='Force per length across the beam.'),
                        _time_param('time_factor', 'Time factor', '1', 'Multiplies q_x and q_y (may use t).',
                                    'Scales the load in time.', default=1.0), BEAM_CONSTANT_LOAD_PARAM),
                summary='Applies a force per length on the selected cells, such as self-weight.',
                description='(q_x, q_y) x time_factor(t) [N/m] on the selected cells; q uses the cell centre value '
                            '(uniform per cell: the outputs include its exact in-cell bending). Several add.',
                apply=_apply_distributed_load, grids=(TENSOR_MESH,)),
    thermal_load_feature(
        params=(Param('temperature_change', 'float', 0.0, label='Temperature change', unit='K', field_dependent=True,
                      help='T minus the temperature free of thermal strain, at the centroid of the section (may use x; '
                           'uniform per cell).',
                      tip='How much hotter the beam is than when it was fitted between its supports.'),
                Param('temperature_gradient', 'float', 0.0, label='Gradient through the depth', unit='K/m',
                      field_dependent=True,
                      help='dT/dy over the section (may use x; uniform per cell); free curvature -alpha dT/dy.',
                      tip='How much hotter it gets per metre towards the top. A beam that is hotter on top bows up.')),
        where='on the selected cells', target='domain', apply=_apply_thermal_load),
    FeatureType('beam_probe', 'Beam probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(Param('component', 'choice', 'u_y', label='Quantity', choices=PROBE_COMPONENTS,
                              choice_labels=tuple((name, FIELD_INFOS[name].label) for name in PROBE_COMPONENTS),
                              help='Field recorded at the point (exact element interpolation).',
                              tip='Which quantity to record.'),),
                result_kind='timeseries',
                summary='Records a beam quantity at a point at every solve or time step.',
                description="Result 'timeseries' of the chosen field at the point's x: one sample per stationary solve, "
                            'per time step (t = end of the step).',
                apply=_apply_probe, result=_probe_result, validate=validate_points_inside, grids=(TENSOR_MESH,)),
    frequency_probe_feature(_apply_frequency_probe, ('u_x', 'u_y'), (TENSOR_MESH,)),
    resonance_table_feature((TENSOR_MESH,)),
    mode_shapes_feature((TENSOR_MESH,), 'one box per cell with the rectangle of the section constants (depth '
                                        'sqrt(12 I / A)), its half widths clipped to 0.2 % - 5 % of the beam length'),
    buckling_table_feature((TENSOR_MESH,)),
)
_DRIVES = ('end_load', 'point_load', 'distributed_load')   # of a frequency response, unless constant
_FEATURES = with_constant_loads(_FEATURES, (*_DRIVES, 'thermal_load'), supports=tuple(_SETTLEMENTS))


# ---- validation ----
def _held_components(vctx, physics_spec) -> dict:
    """{end: set of held components} of the enabled supports."""
    held = {end: set() for end in _ENDS}
    for feature in physics_spec.features:
        if feature.enabled and feature.type in SUPPORT_HOLDS:
            for end in _selected_ends(vctx, feature):
                held[end].update(SUPPORT_HOLDS[feature.type])
    return held


def _validate(vctx, physics_spec, settings_values):
    """1D model, supports against rigid motion, stiffness and density of the materials."""
    vctx = background_context(vctx, physics_spec)
    path = ('physics', physics_spec.name)
    issues = []
    if vctx.spec.dimensions != 1:
        issues.append(Issue('error', path, 'a beam runs in a 1D model (DomainSpec size_y null)'))
        return issues
    held = _held_components(vctx, physics_spec)
    axial = any(0 in components for components in held.values())
    transverse = (sum(1 in components for components in held.values()) >= 2
                  or any({1, 2} <= components for components in held.values()))
    if not (axial and transverse):
        issues.append(Issue('error', path, 'the supports leave a rigid motion: hold u_x somewhere (fixed / pinned) and '
                                           'u_y at both ends (pinned / roller) or u_y and the rotation at one end '
                                           '(fixed)'))
    needs_mass = (vctx.study_type in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)
                  or (vctx.study_type == TIME_DEPENDENT_STUDY and settings_values.get('time_integration') in _DYNAMIC))
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection:
            continue
        youngs = plain_value(properties.get('youngs_modulus'), vctx.parameters)
        if properties.get('youngs_modulus') is None or (youngs is not None and youngs <= 0.0):
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' needs youngs_modulus > 0 for the beam"))
        rho = plain_value(properties.get('rho'), vctx.parameters)
        if needs_mass and (properties.get('rho') is None or (rho is not None and rho <= 0.0)):
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' has no density rho > 0: the {vctx.study_type} study "
                                'needs the beam mass'))
    issues += settlement_issues(vctx, physics_spec, settings_values, tuple(_SETTLEMENTS),
                                lambda raw: plain_value(raw, vctx.parameters))
    issues += line_constant_issues(vctx, physics_spec, settings_values, _SETTLEMENTS, _DRIVES)
    return issues + validate_thermal(vctx, physics_spec, settings_values)


def line_constant_issues(vctx, physics_spec, settings_values, settlements, drives, read_by=None) -> list:
    """constant_load_issues and response_constant_issues of a line type; settlements {support type: names of its
    prescribed displacements}; drives: feature types that drive a frequency response unless constant."""
    names = tuple(dict.fromkeys(name for held in settlements.values() for name in held))
    return (constant_load_issues(vctx, physics_spec, settings_values, constant_settings=(CONSTANT_COUPLED,),
                                 no_load=without_displacement(tuple(settlements), names, vctx.parameters),
                                 read_by={FREQUENCY_RESPONSE_STUDY: drives, **(read_by or {})})
            + response_constant_issues(vctx, physics_spec, settings_values.get('prestressed_modes'), drives,
                                       remedy='prestressed_modes (the vibration of the loaded structure)'))


# ---- factory ----
def _create(ctx, physics_spec, values):
    stepping = solid_study(ctx.spec, physics_spec.name) == TIME_DEPENDENT_STUDY
    return BeamPhysics(ctx.domain, theory=values['theory'], area=values['area'],
                       second_moment=values['second_moment'], shear_correction=values['shear_correction'],
                       stepping=stepping, time_integration=values['time_integration'], time_step=values['time_step'],
                       rho_infinity=values['rho_infinity'], rayleigh_alpha=values['rayleigh_alpha'],
                       rayleigh_beta=values['rayleigh_beta'], target_frequency=values['target_frequency'],
                       prestressed_modes=values['prestressed_modes'])


# ---- estimates ----
def _stepping(context) -> bool:
    return context.spec.study.type == TIME_DEPENDENT_STUDY


def _memory_estimate(settings_values, mesh, context):
    """Host: element blocks and the global K, M (+ C, K_G) CSR; a dense buckling / eigen pencil of a short line."""
    context = background_context(context, context.physics_spec)
    cells = window_cell_count(mesh)
    entries = _ELEMENT_ENTRIES * cells
    items = [('beam: element blocks (K, M, K_G)', 3 * FLOAT64_BYTES * entries),
             ('beam: global K, M, C, K_G (host CSR)', 4 * FLOAT64_CSR_ENTRY_BYTES * entries)]
    if context.spec.study.type in (EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY):
        dofs = 3 * (cells + 1)
        dense = min(dofs, 600)
        items.append(('beam: dense eigen pencil (short lines)', 2 * FLOAT64_BYTES * dense * dense))
    if context.spec.study.type == FREQUENCY_RESPONSE_STUDY:   # K_eta; A as sum, block and scaled block; 16 bands
        items += [('beam: loss matrix (host CSR)', FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('beam: complex harmonic matrix and its bands', 2 * (3 * FLOAT64_CSR_ENTRY_BYTES * entries
                                                                    + 16 * 3 * FLOAT64_BYTES * (cells + 1)))]
    return MemoryEstimate.from_items(host_items=tuple(items))


def _time_estimate(settings_values, mesh, context):
    """One banded solve per stationary solve or time step (O(n) host work and Python calls), plus the eigen solve."""
    context = background_context(context, context.physics_spec)
    cells = window_cell_count(mesh)
    stepping = _stepping(context)
    stream = 40 * FLOAT64_CSR_ENTRY_BYTES * _ELEMENT_ENTRIES * cells
    items = [te.TimeItem('beam: assembly, loads and banded solve', 'solve', 1.0, 'guess',
                         (te.HostStream(stream), te.PythonCalls(_PYTHON_CALLS_PER_SOLVE)), per_step=stepping)]
    items += frequency_time_items('beam', context, stream)
    items += constant_time_items('beam', context, settings_values, _ELEMENT_ENTRIES * cells)
    dt_limit = float(settings_values.get('time_step') or math.inf) if stepping else math.inf
    return te.TimeEstimate(tuple(items), dt_limit=dt_limit)


def frequency_time_items(what, context, stream_bytes) -> list:
    """One complex factorisation, solve and field update per frequency of a frequency_response study."""
    if context.spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return []
    points = float(context.study.counts.get('harmonic_points', 1))
    return [te.TimeItem(f'{what}: complex factorisation and solve', 'solve', points, 'exact',
                        (te.HostStream(4 * stream_bytes), te.PythonCalls(4 * _PYTHON_CALLS_PER_SOLVE)))]


def _steps_in_time(settings_values):
    return True


BEAM = PhysicsType(
    name=BEAM_TYPE_NAME,
    label='Beam (1D)',
    default_instance_name='beam',
    group='structural',
    summary='Bending and stretching of a straight beam on a 1D model: deflection, bending moment and shear force, '
            'natural frequencies, buckling loads and vibrations in time.',
    description='Straight in-plane beam along x on the cells of a 1D model: axial u_x, deflection u_y and section '
                'rotation per node; Euler-Bernoulli (Hermite cubic) or Timoshenko (exact two-node interdependent '
                'interpolation element, shear kappa G A, rotary inertia rho I) with the section (area, second moment) '
                'as settings and E, nu, rho per cell. Ends supported fixed / pinned / roller, with prescribed '
                'displacements in static states; end, point and distributed loads (time-dependent); temperature '
                'changes with a gradient through the depth (thermal_load, or heat through '
                'heat_beam_thermal_strain). Studies: stationary, eigenfrequency '
                '(consistent mass; prestressed_modes: about the loaded state), '
                'linear_buckling (geometric stiffness of the static axial force; loads ticked constant_load stay while '
                'the load factor multiplies the others), time_dependent (quasi_static, '
                'Newmark average acceleration, generalized-alpha, Rayleigh damping) and frequency_response '
                '(complex amplitudes at every frequency; mechanical_loss_factor and Rayleigh damping). Outputs per '
                'cell centre and at '
                'probes (exact element interpolation with the in-cell bending of uniform loads): u_x, u_y, rotation, '
                'bending moment M = E I dtheta/dx, shear force V = dM/dx, axial force N. Not here: frames (several '
                'members, joints), 3D beams with torsion, interior supports, large rotations (type frame on a 2D or 3D model '
                'has all of these: setting large_rotation).',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=(YOUNGS_MODULUS_PARAM, POISSON_RATIO_PARAM, EXPANSION_PARAM, _RHO_PARAM,
                         LOSS_FACTOR_PARAM),
    unset_values=BEAM_UNSET_VALUES,
    material_schema={'youngs_modulus': 0.0, 'poisson_ratio': 0.0, 'rho': 0.0},
    optional_material_schema=LINE_OPTIONAL_SCHEMA,
    source_slots=TEMPERATURE_SLOT_DOC,
    output_fields=tuple(FIELD_INFOS.values()),
    supported_studies=(STATIONARY_STUDY, EIGENFREQUENCY_STUDY, LINEAR_BUCKLING_STUDY, TIME_DEPENDENT_STUDY,
                       FREQUENCY_RESPONSE_STUDY),
    default_study={'type': STATIONARY_STUDY},
    backends=('gpu', 'cpu'),   # host numpy / scipy on both; the shown fields on the run backend
    create=with_constant_settings(_create),
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=_steps_in_time,
    dimensions=(1,),
    grids=(TENSOR_MESH,),
)


def _selftest_cases():
    from .selftests_beam import BEAM_CASES
    from .selftests_buckling_loads import CONSTANT_LINE_CASES   # beam and frame
    from .selftests_line_dynamics import LINE_DYNAMICS_CASES   # beam and frame
    from .selftests_line_settlement import LINE_SETTLEMENT_CASES
    from .selftests_line_thermal import LINE_THERMAL_CASES
    return BEAM_CASES + LINE_THERMAL_CASES + LINE_DYNAMICS_CASES + LINE_SETTLEMENT_CASES + CONSTANT_LINE_CASES


def register(registry):
    """The beam type and its self-test loader."""
    registry.register_physics(BEAM)
    registry.register_selftests(_selftest_cases)
