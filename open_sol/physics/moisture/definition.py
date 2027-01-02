"""Model-layer definition of 'moisture_transport' (water uptake of polymers in packages: storage, soak, reflow):
settings, material properties, features, validation, memory / time estimates and the self-test loader. Loaded lazily by
the registry (physics/moisture/__init__.py must not import it). The heat and swelling couplings live in
coupling/definitions_moisture.py."""
import math

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate, combine
from ...core.time_estimate import (DIFFUSION_RHS_ITEM, TimeEstimate, TimeItem, combine as combine_time,
                                   diffusion_time_estimate)
from ...fem.diffusion import (active_dofs, cudss_back_end, fem_diffusion_estimate, fem_solve_host_ops, fem_time_system,
                              painted_fraction)
from ...fem.diffusion3d import fem_diffusion_estimate_3d
from ...fem.object_surfaces import selected_facets
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, CG_DIFFUSION_LINEAR_ROLE, OUTLINE_CUT_TEXT,
                                         axisymmetric_issues,
                                         cg_solver_issues, evaluates_to, face_conflicts, geometry_param,
                                         is_axisymmetric, linear_solver_direct, linear_solver_mixed,
                                         linear_solver_multigrid, linear_solver_precision, material_part,
                                         merged_materials, possible_material_names, study_duration,
                                         validate_points_inside)
from ...model.geometry import interface_entities
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path)
from .laws import (CRITICAL_TEMPERATURE, HOLD, RAMP, TRANSITIONS, TRIPLE_TEMPERATURE, ClimateSteps, steps_problem,
                   temperature_problem)
from .records import (CONTENT_QUANTITIES, MASS, MEAN_CONCENTRATION, ContentRecord, PointRecord, SurfaceRecord)
from .renderer import CONCENTRATION, FIELD_INFOS, HUMIDITY, VAPOUR_PRESSURE
from .solver import (COUPLED, STEPS, TEMPERATURE_SLOT, TEMPERATURE_SOURCES, UNIFORM, MoisturePhysics,
                     MoisturePhysics3D)

TYPE_NAME = 'moisture_transport'
TEMPERATURE_COUPLING = 'heat_moisture_temperature'   # = the coupling of coupling/definitions_moisture.py
AMBIENT_FEATURE = 'ambient_humidity'
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_CONSTANT = 'constant'
_RANGE_TEXT = f'{TRIPLE_TEMPERATURE:g} to {CRITICAL_TEMPERATURE:g} K'

# ---- settings ----
_SETTINGS = (
    geometry_param('2D diffusion per metre of depth (water in kg/m)',
                   '(r, z) diffusion, all masses and flows of the whole ring (kg, kg/s)',
                   'masses are per metre of depth.', 'Masses are those of the whole ring.'),
    Param('temperature_source', 'choice', UNIFORM, label='Temperature', choices=TEMPERATURE_SOURCES,
          choice_labels=((UNIFORM, 'Uniform and constant'), (STEPS, 'From the climate steps'),
                         (COUPLED, 'From a heat physics')),
          help='uniform: `temperature` everywhere; steps: the uniform temperature of climate_steps (the part follows '
               f"the oven at once); coupled: element temperatures of a heat physics through '{TEMPERATURE_COUPLING}', "
               'constant over a runner step.',
          tip='Where the temperature of the materials comes from.\n\n'
              '- Uniform and constant: one value.\n'
              '- From the climate steps: the whole part has the temperature of the step table, right for thin parts '
              'and slow changes.\n'
              '- From a heat physics: needs a temperature coupling.'),
    Param('temperature', 'float', 293.15, label='Start temperature', unit='K', min=TRIPLE_TEMPERATURE,
          max=CRITICAL_TEMPERATURE,
          help='Uniform temperature (temperature_source uniform), and in every case the temperature at which the '
               'materials hold initial_humidity before the start.',
          tip='Temperature of the materials. With climate steps or a heat physics: only the temperature at which the '
              'starting water content was reached.'),
    Param('initial_humidity', 'float', 0.0, label='Starting humidity', unit='1', min=0.0, max=1.0,
          help='Relative humidity (0 to 1) of the climate the materials are in equilibrium with at the start, at '
               '`temperature`: p = initial_humidity p_sat(temperature); 0 = dry.',
          tip='How wet the materials are at the start: the relative humidity (0 to 1) they were stored in for a long '
              'time. 0 means dry.'),
    Param('climate_steps', 'table', None, label='Climate steps', optional=True,
          columns=(('duration', 's'), ('temperature', 'K'), ('relative_humidity', '1')), min=0.0,
          help='Rows [duration s, temperature K, relative humidity 0 to 1], one after the other from t = 0, e.g. '
               'drying, soak, reflow; read by ambient_humidity features with climate steps and by '
               'temperature_source steps. Relative humidity refers to the saturation pressure at the temperature '
               'of the row. The last row holds '
               f'after its end. Temperatures {_RANGE_TEXT}. No standard profile is built in: enter the values of your '
               'standard or oven.',
          tip='Storage, soak and reflow conditions, one row per step: how long (s), how hot (K) and how humid '
              '(0 to 1). Enter the values from the standard or oven profile you use.\n\n'
              'Heated room air is dry: air of 60 % humidity at 30 degC has far below 1 % at 250 degC.'),
    Param('step_transition', 'choice', HOLD, label='Between climate steps', choices=TRANSITIONS,
          choice_labels=((HOLD, 'Jump to the values of the row'), (RAMP, 'Ramp to the values of the row')),
          help='hold: each row holds its values over its duration (a jump at its start); ramp: temperature and '
               'relative humidity run linearly from the values of the row before to its own over its duration '
               '(first row constant), e.g. the corner points of a reflow profile.',
          tip='Whether each row is a plateau, or the end point of a ramp that starts at the row before.'),
    Param('steps_per_row', 'int', 20, label='Time steps per climate step', min=1, max=100000,
          help='Least number of time steps in each row of climate_steps; a runner step is cut into parts at the row '
               'ends and where the row needs more. Records take a sample per part.',
          tip='Least number of time steps in every row of the step table, so a short reflow after a long soak is still '
              'resolved.'),
    Param('time_step', 'float', 3600.0, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Longest implicit-Euler step (dt_limit), in time_dependent studies. First order in time, any step is '
               'stable: keep it well below L^2 / D. The study runs whole steps of its shortest dt_limit: choose a '
               'divisor of its duration.',
          tip='Longest time step. Keep it well below the time water needs to cross the part.'),
)

# ---- materials ----
_ENERGY_TEXT = '0 or empty = no temperature dependence.'


def _material_param(name, label, unit, help_text, tip, minimum=0.0):
    return Param(name, 'float', None, label=label, unit=unit, min=minimum, optional=True, expands_to=(name,),
                 help=help_text, tip=tip)


_MATERIAL_PROPERTIES = (
    _material_param('moisture_diffusivity', 'Moisture diffusivity prefactor', 'm^2/s',
                    'D_0 of D = D_0 exp(-E_D / (R T)); with moisture_diffusion_energy 0 the diffusivity itself. Set '
                    'with moisture_solubility; a material with neither takes up no water (metal, silicon) and is an '
                    'impermeable wall. No default: take it from a measurement of the material.',
                    'How fast water spreads in the material. Leave empty for metals, silicon and glass, which take up '
                    'no water.\n\nWith an activation energy this is the prefactor, much larger than the value at '
                    'room temperature.'),
    _material_param('moisture_diffusion_energy', 'Moisture diffusion energy', 'J/mol',
                    f'E_D of D = D_0 exp(-E_D / (R T)); {_ENERGY_TEXT} 1 eV = 96485 J/mol.',
                    'How strongly the diffusivity rises with temperature. Empty: it does not.'),
    _material_param('moisture_solubility', 'Moisture solubility prefactor', 'kg/(m^3 Pa)',
                    'S_0 of S = S_0 exp(+E_S / (R T)), C = S p (Henry); with moisture_solution_energy 0 the solubility '
                    'itself. From a saturated concentration measured at one climate: S = C_sat / (RH p_sat(T)).',
                    'How much water the material holds: water per volume divided by the vapour pressure of the climate '
                    'it was saturated in.'),
    _material_param('moisture_solution_energy', 'Moisture solution energy', 'J/mol',
                    'E_S of S = S_0 exp(+E_S / (R T)): > 0 = the solubility falls with temperature (usual for '
                    'polymers). '
                    f'Many papers write exp(-E / (R T)) and list a negative E: change its sign. {_ENERGY_TEXT}',
                    'How strongly the solubility falls with temperature. Positive: less water per pascal when hot.',
                    minimum=None),
    _material_param('moisture_swelling', 'Moisture swelling coefficient', 'm^3/kg',
                    'beta of the free swelling strain beta C in every direction (C in kg/m^3), read by the '
                    'moisture_solid_swelling coupling. Data per mass fraction w (strain = b w) convert as beta = b / '
                    'density.',
                    'Strain per dissolved water (kg/m^3). Used only when the swelling is coupled to a solid.'),
)
_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES)


def _absorbs(properties):
    return 'moisture_diffusivity' in properties and 'moisture_solubility' in properties


# ---- features ----
_AMBIENT_PARAMS = (
    Param('climate', 'choice', _CONSTANT, label='Climate', choices=(_CONSTANT, STEPS),
          choice_labels=((_CONSTANT, 'Constant'), (STEPS, 'Climate steps of the physics')),
          help='constant: relative_humidity at ambient_temperature; steps: humidity and temperature of climate_steps.',
          tip='A constant climate, or the step table in the settings of the physics.'),
    Param('relative_humidity', 'float', None, label='Relative humidity', unit='1', min=0.0, max=1.0, optional=True,
          visible_if=(('climate', (_CONSTANT,)),),
          help='0 to 1 (not percent), of the ambient at ambient_temperature; required for a constant climate.',
          tip='Relative humidity of the surroundings, 0 to 1.'),
    Param('ambient_temperature', 'float', None, label='Ambient temperature', unit='K', min=TRIPLE_TEMPERATURE,
          max=CRITICAL_TEMPERATURE, optional=True, visible_if=(('climate', (_CONSTANT,)),),
          help='Temperature relative_humidity refers to; empty: the uniform temperature of the physics (required with '
               'any other temperature_source).',
          tip='Air temperature at which the humidity was given. Empty: the temperature of the materials.'),
    Param('transfer_coefficient', 'float', None, label='Surface transfer coefficient', unit='kg/(m^2 s Pa)', min=0.0,
          min_exclusive=True, optional=True,
          help='h of J = h (p_ambient - p); empty: the surface is in equilibrium with the climate (p = p_ambient). '
               'From a mass transfer coefficient h_m [m/s] of vapour in air: h = h_m M_w / (R T).',
          tip='Limits how fast water passes the surface, e.g. in still air. Empty: the surface follows the climate at '
              'once, right for nearly all solid polymers.'),
)


def _apply_ambient(ctx, solver, feature_spec, values, selection):
    body = neighbours = None
    if selection.objects:
        body = ctx.domain_mask(selection.objects)
        others = [name for name in interface_entities(ctx.spec) if name not in selection.objects]
        neighbours = ctx.domain_mask(others) if others else None
    steps = values['climate'] == STEPS
    if not steps and values['relative_humidity'] is None:
        raise ValueError(f"{AMBIENT_FEATURE} '{feature_spec.name}': a constant climate needs relative_humidity")
    temperature = values['ambient_temperature']
    if not steps and temperature is None:
        if solver.temperature_source != UNIFORM:
            raise ValueError(f"{AMBIENT_FEATURE} '{feature_spec.name}': give ambient_temperature, the temperature its "
                             'relative_humidity refers to')
        temperature = solver.temperature
    return solver.add_ambient(feature_spec.name, faces=selection.outer_faces, body=body, neighbours=neighbours,
                              humidity=None if steps else values['relative_humidity'],
                              temperature=None if steps else temperature, transfer=values['transfer_coefficient'])


def _quantity_param(names, text, tip):
    return Param('quantity', 'choice', names[0], label='Quantity', choices=names,
                 choice_labels=tuple((name, FIELD_INFOS[name].label) for name in names if name in FIELD_INFOS)
                 or ((MASS, 'Mass of water'), (MEAN_CONCENTRATION, 'Mean water per volume')), help=text, tip=tip)


_RECORDED_PARAM = _quantity_param(
    (VAPOUR_PRESSURE, HUMIDITY, CONCENTRATION),
    f'{VAPOUR_PRESSURE} p [Pa] and {HUMIDITY} p / p_sat(T) [1] (= C / C_sat, the wetness) are continuous between '
    f'materials at one temperature; {CONCENTRATION} S p [kg/m^3] jumps there.',
    'What to record. The water per volume jumps between two materials; vapour pressure and relative humidity do not.')


def _apply_point(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"moisture_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        element, reference = solver._locate_point(ctx.point_position(selection.objects[0]), 'moisture_probe')
        return solver.add_record(PointRecord(feature_spec.name, values['quantity'], element=element,
                                             reference=reference))
    return solver.add_record(PointRecord(feature_spec.name, values['quantity'],
                                         node=ctx.point_node(selection.objects[0])))


def _apply_surface(ctx, solver, feature_spec, values, selection):
    body = solver.element_mask(ctx.domain_mask(selection.objects)) if selection.objects else None
    return solver.add_record(SurfaceRecord(feature_spec.name, values['quantity'],
                                           selected_facets(ctx, solver, selection), body))


def _apply_content(ctx, solver, feature_spec, values, selection):
    whole = ctx.domain.grid_kind == TETRAHEDRON_MESH or solver.axisymmetric
    return solver.add_record(ContentRecord(feature_spec.name, values['quantity'],
                                           solver.element_mask(ctx.domain_mask(selection.entities)), whole))


def _record_result(session, solver, record, feature_spec, options):
    return record.result()


def _physics_values(vctx, physics_spec):
    return vctx.values(_SETTINGS, physics_spec.settings) or {}


def _validate_ambient(vctx, physics_spec, feature_spec, values):
    issues, path = [], feature_path(physics_spec, feature_spec)
    settings = _physics_values(vctx, physics_spec)
    if values['climate'] == STEPS:
        if settings and not settings['climate_steps']:
            issues.append(Issue('error', path, 'this climate follows the climate steps, but the physics has none: fill '
                                               'climate_steps'))
        return issues
    if values['relative_humidity'] is None:
        issues.append(Issue('error', path, 'a constant climate needs relative_humidity (0 to 1)'))
    if values['ambient_temperature'] is None and settings.get('temperature_source', UNIFORM) != UNIFORM:
        issues.append(Issue('error', path, 'give ambient_temperature: relative_humidity refers to it, and the '
                                           'materials have no constant temperature to take instead'))
    return issues


_FEATURES = (
    FeatureType(AMBIENT_FEATURE, 'Ambient humidity', 'boundary_condition', 'boundary', params=_AMBIENT_PARAMS,
                summary='Opens a surface to humid (or dry) air, constant or following the climate steps. Every other '
                        'surface is sealed.',
                description='Vapour pressure p = RH p_sat(T_ambient) on the surface, or J = h (p_ambient - p) with a '
                            'transfer_coefficient. Outer faces, or the outline of the union of the selected bodies: '
                            'its facets beside a material that takes up water; facets on the window edge need the '
                            'outer face. Select every body of the part that touches another (also chips and metal: '
                            'their contact is then closed); the surroundings are the domain background, without '
                            'moisture properties. A contact with another absorbing body is an error, with another '
                            'drawn body refused (model_check). Without this feature a surface is sealed, which is '
                            'also the condition of a symmetry plane.',
                apply=_apply_ambient, validate=_validate_ambient, grids=_GRIDS),
    FeatureType('moisture_probe', 'Moisture probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                params=(_RECORDED_PARAM,), result_kind='timeseries',
                summary='Records humidity, vapour pressure or water per volume at a point.',
                description='One sample at the start and per time step. The point must lie in a material that takes up '
                            f'water; {CONCENTRATION} where materials of different solubility meet is an error.',
                apply=_apply_point, result=_record_result, validate=validate_points_inside, grids=_GRIDS),
    FeatureType('interface_moisture', 'Moisture at a surface', 'monitor', 'boundary', params=(_RECORDED_PARAM,),
                result_kind='timeseries',
                summary='Records the mean and the largest humidity, vapour pressure or water per volume on a surface, '
                        'for example a chip or lead frame interface.',
                description='values: area-weighted mean over the facets beside a material that takes up water; extra '
                            "key 'largest' (n,): the largest nodal value there, same unit. Concentration on the side "
                            'of the selected bodies, on the other side where they take up no water. No gap opens in '
                            'this model: the vapour pressure is that of the dissolved water in equilibrium, no '
                            'vapour volume and no popcorn failure is modelled. '
                            f'{OUTLINE_CUT_TEXT}. This physics has no symmetry feature of its own: the mirror planes '
                            'are those of the other physics; without one select bodies that stay off the cut.',
                apply=_apply_surface, result=_record_result, grids=_GRIDS),
    FeatureType('moisture_content', 'Water content', 'monitor', 'domain', result_kind='timeseries',
                params=(_quantity_param(CONTENT_QUANTITIES,
                                        f'{MASS}: int C dV [kg; planar kg/m]; {MEAN_CONCENTRATION}: that per volume of '
                                        'the selected material that takes up water [kg/m^3].',
                                        'The whole water of the selection, or its mean per volume.'),),
                summary='Records the water in the selected bodies, as a weighing test does.',
                description="One sample at the start and per time step; extra key 'uptake' (n,): the change since the "
                            'first sample, same unit. Selected materials without water uptake count nothing.',
                apply=_apply_content, result=_record_result, grids=_GRIDS),
)


# ---- scalar outputs ----
def _scalar_outputs(settings_values, physics_spec):
    return ('total_water', 'largest_humidity') + tuple(
        f'{feature.name}_inflow' for feature in physics_spec.features
        if feature.enabled and feature.type == AMBIENT_FEATURE)


# ---- validation (CPU only) ----
def _material_issues(vctx, path, varies):
    issues, absorbing, unresolved = [], False, False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material
            unresolved = True
            continue
        material_path = ('material', material.name)
        given = [name for name in _NAMES[:4:2]
                 if evaluates_to(properties.get(name), vctx.parameters, lambda value: value > 0.0)]
        if len(given) == 1:
            missing = _NAMES[2] if given[0] == _NAMES[0] else _NAMES[0]
            issues.append(Issue('error', material_path,
                                f"material '{material.name}' sets {given[0]} without {missing}: a material that takes "
                                'up water needs both, an impermeable one neither'))
        if not given:
            left = [name for name in _NAMES if properties.get(name) is not None]
            if left:
                issues.append(Issue('warning', material_path,
                                    f"material '{material.name}' sets {', '.join(left)} but no moisture_diffusivity "
                                    'and moisture_solubility: it takes up no water'))
        if len(given) == 2 and material.selection:
            absorbing = True
            fixed = [name for name in (_NAMES[1], _NAMES[3]) if properties.get(name) is None]
            if varies and fixed:
                issues.append(Issue('warning', material_path,
                                    f"material '{material.name}' has no {' and no '.join(fixed)}: its diffusivity or "
                                    'solubility does not change with the temperature of this run'))
    if not absorbing and not unresolved:
        issues.append(Issue('error', path, 'no material takes up water: set moisture_diffusivity and '
                                           'moisture_solubility on at least one material with a selection'))
    return issues


def _step_issues(vctx, settings_values, path, used):
    """Rules of climate_steps: usable rows, a time-dependent study, their length against the study's."""
    issues, rows = [], settings_values['climate_steps']
    if not rows:
        if settings_values['temperature_source'] == STEPS:
            issues.append(Issue('error', path, 'the temperature follows the climate steps, but climate_steps is empty'))
        return issues
    problem = steps_problem(rows)
    if problem:
        return [Issue('error', path, problem)]
    if not used:
        return [Issue('warning', path, 'climate_steps is set, but neither the temperature nor an ambient_humidity '
                                       'boundary follows it: it has no effect')]
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        return [Issue('error', path, 'climate steps need a time_dependent study: a steady state has one climate')]
    duration, total = study_duration(vctx), sum(row[0] for row in rows)
    if duration is not None and not math.isclose(duration, total, rel_tol=1e-6):
        effect = ('the last step holds until the end' if duration > total else 'the run ends before the last step does')
        issues.append(Issue('warning', path,
                            f'the climate steps last {total:g} s and the study {duration:g} s: {effect}'))
    temperatures = {row[1] for row in rows} | {settings_values['temperature']}
    if settings_values['temperature_source'] == UNIFORM and len(temperatures) > 1:
        issues.append(Issue('warning', path, 'the climate steps change the temperature of the air only: the materials '
                                             f"stay at {settings_values['temperature']:g} K (temperature_source "
                                             'uniform)'))
    return issues


def _validate(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    source = settings_values['temperature_source']
    issues = _material_issues(vctx, path, source != UNIFORM)
    problem = temperature_problem(settings_values['temperature'])
    if problem:
        issues.append(Issue('error', path, problem))
    ambients = [vctx.values(_AMBIENT_PARAMS, feature.params) for feature in physics_spec.features
                if feature.enabled and feature.type == AMBIENT_FEATURE]
    follows = source == STEPS or any(values is not None and values['climate'] == STEPS for values in ambients)
    issues += _step_issues(vctx, settings_values, path, follows)
    if vctx.study_type != TIME_DEPENDENT_STUDY and not ambients:
        issues.append(Issue('error', path, 'a steady state needs an ambient_humidity boundary: a closed body keeps '
                                           'whatever water it holds'))
    coupled = any(coupling.enabled and coupling.type == TEMPERATURE_COUPLING and coupling.target == physics_spec.name
                  for coupling in vctx.spec.couplings)
    if source == COUPLED and not coupled:
        issues.append(Issue('error', path, 'the temperature comes from a heat physics, but no '
                                           f"'{TEMPERATURE_COUPLING}' coupling targets this physics: add one"))
    if source != COUPLED and coupled:
        issues.append(Issue('error', path, f"a '{TEMPERATURE_COUPLING}' coupling targets this physics: set "
                                           f"temperature_source to '{COUPLED}'"))
    issues += face_conflicts(vctx, physics_spec, (AMBIENT_FEATURE,), path, holds=lambda feature: True)
    issues += cg_solver_issues(vctx, physics_spec, path)
    if not vctx.spec.is_3d and is_axisymmetric(settings_values):
        issues += axisymmetric_issues(vctx, physics_spec, path, 'moisture transport')
    return issues


# ---- estimates (uncalibrated: the shared FEM diffusion recipes) ----
def _fraction(context, mesh):
    return painted_fraction(mesh, possible_material_names(context.spec, _absorbs))


_HOST_ELEMENT_ARRAYS = 12   # float64 per element: 5 law constants, S, D S, p_sat, T and the temporaries of one solve


def _memory_estimate(settings_values, mesh, context):
    """The linear FEM diffusion system on the absorbing elements, the float32 fields and the host law arrays."""
    estimator = fem_diffusion_estimate_3d if mesh.kind == TETRAHEDRON_MESH else fem_diffusion_estimate
    changes = settings_values['temperature_source'] != UNIFORM or bool(settings_values['climate_steps'])
    system = estimator(mesh, 1, element_fields=len(FIELD_INFOS), nodal_fields=4, direct=linear_solver_direct(context),
                       multigrid=linear_solver_multigrid(context), cudss=cudss_back_end(context.solvers),
                       refactorizes=changes, active_fraction=_fraction(context, mesh),
                       part=material_part(context.spec, possible_material_names(context.spec, _absorbs)),
                       precision=linear_solver_precision(context), mixed=linear_solver_mixed(context))
    laws = MemoryEstimate.from_items(host_items=(
        (f'moisture laws per element ({_HOST_ELEMENT_ARRAYS} x float64)',
         _HOST_ELEMENT_ARRAYS * FLOAT64_BYTES * int(mesh.n_elements)),))
    return combine((system, laws))


def _solves_per_step(settings_values) -> float:
    """Mean number of time steps per runner step of time_step over the climate steps (>= 1)."""
    rows, time_step = settings_values['climate_steps'], settings_values['time_step']
    if not rows or steps_problem(rows):
        return 1.0
    parts = sum(max(settings_values['steps_per_row'], row[0] / time_step) for row in rows)
    return max(parts * time_step / sum(row[0] for row in rows), 1.0)


def _time_estimate(settings_values, mesh, context):
    """diffusion_time_estimate at the absorbing unknowns; with climate steps or a coupled temperature every solve counts
    one assembly and factorisation (an upper bound on plateaus)."""
    unknowns, entries = fem_time_system(mesh, 1)
    changes = settings_values['temperature_source'] != UNIFORM or bool(settings_values['climate_steps'])
    transient = context.time_dependent
    iterations = (_solves_per_step(settings_values), None) if transient and changes else None
    estimate = diffusion_time_estimate(
        context, active_dofs(unknowns, _fraction(context, mesh)), 3 if mesh.kind == TETRAHEDRON_MESH else 2,
        transient=transient, time_step=settings_values['time_step'], entries_per_row=entries,
        operator_changes=changes, iterations=iterations)
    rhs = next(item for item in estimate.items if item.label == DIFFUSION_RHS_ITEM)
    host = TimeItem('moisture: element work per solve (host)', 'solve', rhs.count, rhs.count_kind,
                    fem_solve_host_ops(mesh, 1, transient), limit=rhs.limit, per_step=rhs.per_step, counter=rhs.counter)
    return combine_time((estimate, TimeEstimate((host,))))


# ---- type ----
def _create(ctx, physics_spec, values):
    if ctx.domain.grid_kind not in _GRIDS:
        raise ValueError(f"{TYPE_NAME} '{physics_spec.name}' needs a triangles or tetrahedra mesh")
    transient = ctx.study_type == TIME_DEPENDENT_STUDY
    rows = values['climate_steps']
    follows = values['temperature_source'] == STEPS or any(
        feature.enabled and feature.type == AMBIENT_FEATURE and feature.params.get('climate') == STEPS
        for feature in physics_spec.features)
    options = dict(transient=transient, time_step=values['time_step'] if transient else math.inf,
                   temperature_source=values['temperature_source'], temperature=values['temperature'],
                   climate=ClimateSteps(rows, values['step_transition']) if rows and follows else None,
                   initial_humidity=values['initial_humidity'], steps_per_row=values['steps_per_row'],
                   linear_solver=ctx.solvers(physics_spec.name)['linear'])
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        return MoisturePhysics3D(ctx.domain, **options)
    return MoisturePhysics(ctx.domain, axisymmetric=is_axisymmetric(values), **options)


_DESCRIPTION = (
    'Water dissolved in solids (Fick diffusion, Henry sorption) on linear triangles (planar, axisymmetric) or '
    'tetrahedra. Unknown: p [Pa], the vapour pressure in equilibrium with the dissolved water, continuous between '
    'materials; C = S(T) p jumps. d(S p)/dt = div(D S grad p), D = D_0 exp(-E_D / (R T)), S = S_0 exp(+E_S / (R T)); '
    'implicit Euler on S p, so a closed body keeps its water while the temperature changes (the usual analogy with a '
    'constant saturated concentration does not). Relative humidity = p / p_sat(T) = C / C_sat (wetness), p_sat of '
    f'water after Wagner and Pruss (1993), {_RANGE_TEXT}; other temperatures are refused. Materials without moisture '
    'properties are impermeable walls. Surfaces are sealed unless an ambient_humidity feature opens them. Stationary: '
    'the steady permeation. Limits: no reaction, hysteresis or slow second uptake stage; stress does not act on '
    'diffusion; all water stays dissolved (no condensation, no vapour in pores or a delaminated gap, no popcorning): a '
    'run-time warning tells when the relative humidity passes 1. Couplings: '
    f"'{TEMPERATURE_COUPLING}' (temperature of a heat physics), 'moisture_solid_swelling' (strain beta C).")

MOISTURE_TRANSPORT = PhysicsType(
    name=TYPE_NAME,
    label='Moisture in solids',
    default_instance_name='moisture',
    description=_DESCRIPTION,
    summary='Water that plastics and other solids take up from humid air and lose when heated: storage, soak and '
            'soldering of electronic packages. Works on triangle and tetrahedron meshes.',
    group='heat',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=MoisturePhysics.material_schema,
    state_fields=tuple(FIELD_INFOS.values()),
    output_fields=tuple(FIELD_INFOS.values()),
    source_slots={TEMPERATURE_SLOT: ('K', f'Absolute temperature per element (temperature_source {COUPLED}); each '
                                          f'transfer replaces it. Written by {TEMPERATURE_COUPLING}.')},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 604800.0}},   # one week
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=lambda settings_values: True,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help='total_water: dissolved water (kg; planar kg/m; axisymmetric the whole ring); '
                        'largest_humidity: largest element relative humidity (1); per enabled ambient_humidity '
                        '<feature>_inflow: water entering there over the last time step (kg/s; planar kg/(m s)).',
    dimensions=(2, 3),
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    solver_roles={'linear': CG_DIFFUSION_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host assembly; the linear solver and the fields on the Domain's backend
    grids=_GRIDS,
)


def _selftest_cases():
    from .selftests import MOISTURE_CASES
    return MOISTURE_CASES


def register(registry):
    """The moisture_transport type and its selftest loader."""
    registry.register_physics(MOISTURE_TRANSPORT)
    registry.register_selftests(_selftest_cases)
