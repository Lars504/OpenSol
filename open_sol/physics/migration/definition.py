"""Model-layer definition of 'electromigration' (stress in metal lines from current, temperature gradients and the
relaxation of an initial stress): settings, material properties, features, validation, memory / time estimates and the
self-test loader. Loaded lazily by the registry (physics/migration/__init__.py must not import it). The couplings live
in coupling/definitions_migration.py."""
import math
from dataclasses import replace

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate, combine
from ...core.time_estimate import (DIFFUSION_RHS_ITEM, TimeEstimate, TimeItem, combine as combine_time,
                                   diffusion_time_estimate)
from ...fem.diffusion import (active_dofs, cudss_back_end, fem_diffusion_estimate, fem_solve_host_ops, fem_time_system,
                              painted_fraction)
from ...fem.diffusion3d import fem_diffusion_estimate_3d
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, CG_DIFFUSION_LINEAR_ROLE, axisymmetric_issues,
                                         cg_solver_issues, evaluates_to, face_conflicts, geometry_param,
                                         is_axisymmetric, linear_solver_direct, linear_solver_mixed,
                                         linear_solver_multigrid, linear_solver_precision, material_part,
                                         merged_materials, possible_material_names, validate_points_inside)
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path)
from .laws import (ATOMIC_VOLUME, DIFFUSION_ENERGY, DIFFUSIVITY, EFFECTIVE_CHARGE, HEAT_OF_TRANSPORT, MODULUS, REQUIRED,
                   SIGNED)
from .records import MetalRecord, StressProbe, VoidSurface
from .renderer import FIELD_INFOS
from .solver import (COUPLED, FIELD_SLOT, INITIAL_STRESS_SLOT, NONE, TEMPERATURE_SLOT, UNIFORM, MigrationPhysics,
                     MigrationPhysics3D)

TYPE_NAME = 'electromigration'
# = the couplings of coupling/definitions_migration.py
FIELD_COUPLING, TEMPERATURE_COUPLING = 'currents_migration_wind', 'heat_migration_temperature'
STRESS_COUPLING = 'solid_migration_stress'
VOID_FEATURE = 'void_surface'
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_DENSITIES = ('current_density_x', 'current_density_y', 'current_density_z')
# setting -> (coupling that must target the physics when it is 'coupled', the physics it comes from)
_SOURCES = {'current_source': (FIELD_COUPLING, 'an electric currents physics'),
            'temperature_source': (TEMPERATURE_COUPLING, 'a heat physics'),
            'initial_stress_source': (STRESS_COUPLING, 'a solid mechanics physics')}


# ---- settings ----
def _density_param(name, axis, note=''):
    return Param(name, 'float', 0.0, label=f'Current density {axis}', unit='A/m^2',
                 visible_if=(('current_source', (UNIFORM,)),),
                 help=f'{axis} component of the conventional current density j in every migrating material '
                      f'(current_source uniform); electrons and, for a positive effective charge number, atoms go '
                      f'against it.{note}',
                 tip=f'Current density along {axis}, positive in the direction of the conventional current. The '
                     'electrons, and in most interconnect metals the atoms, go the other way.')


_SETTINGS = (
    geometry_param('2D transport per metre of depth (void volumes in m^2)',
                   '(r, z) transport, void volumes of the whole ring (m^3)',
                   'void volumes are per metre of depth.', 'Void volumes are those of the whole ring.'),
    Param('current_source', 'choice', NONE, label='Current', choices=(NONE, UNIFORM, COUPLED),
          choice_labels=((NONE, 'No current (stress migration)'), (UNIFORM, 'Uniform current density'),
                         (COUPLED, 'From an electric currents physics')),
          help='none: no electron wind; uniform: E = resistivity x current density in every migrating material (a '
               f"straight line); coupled: E per element of an electric_currents physics through '{FIELD_COUPLING}'.",
          tip='Where the current that drags the atoms comes from.\n\n'
              '- No current: atoms move only because of stress and temperature differences.\n'
              '- Uniform: one value, right for a straight line.\n'
              '- From an electric currents physics: any shape; needs a coupling.'),
    _density_param(_DENSITIES[0], 'x', ' Must be 0 in axisymmetric geometry (radial).'),
    _density_param(_DENSITIES[1], 'y'),
    _density_param(_DENSITIES[2], 'z', ' 3D models only.'),
    Param('resistivity', 'float', None, label='Resistivity', unit='Ohm m', min=0.0, min_exclusive=True, optional=True,
          visible_if=(('current_source', (UNIFORM,)),),
          help='rho of E = rho j for the uniform current density, at the temperature of the line; required there.',
          tip='Electrical resistivity of the metal at the temperature of the line. Thin lines have a higher value than '
              'the bulk metal.'),
    Param('temperature_source', 'choice', UNIFORM, label='Temperature', choices=(UNIFORM, COUPLED),
          choice_labels=((UNIFORM, 'Uniform and constant'), (COUPLED, 'From a heat physics')),
          help='uniform: `temperature` everywhere; coupled: temperature and its gradient per element of a heat physics '
               f"through '{TEMPERATURE_COUPLING}' (adds thermomigration, heat_of_transport), constant over a runner "
               'step.',
          tip='Where the temperature of the metal comes from. A heat physics also gives the temperature differences '
              'along the line, which move atoms too.'),
    Param('temperature', 'float', None, label='Temperature', unit='K', min=0.0, min_exclusive=True, optional=True,
          visible_if=(('temperature_source', (UNIFORM,)),),
          help='Uniform temperature of the metal; required with temperature_source uniform.',
          tip='Temperature of the metal in kelvin. Atoms move much faster when it is hot: tests run at 500 to 600 K, '
              'chips near 380 K.'),
    Param('initial_stress_source', 'choice', UNIFORM, label='Stress at the start', choices=(UNIFORM, COUPLED),
          choice_labels=((UNIFORM, 'Uniform'), (COUPLED, 'From a solid mechanics physics')),
          help='uniform: `initial_stress` everywhere; coupled: (stress_xx + stress_yy + stress_zz) / 3 of a solid, '
               f"once at the start through '{STRESS_COUPLING}'. The start value also fixes the number of atoms a "
               'closed piece of metal keeps in a steady state.',
          tip='The stress in the metal before atoms move, for example left over from cooling down after manufacture.'),
    Param('initial_stress', 'float', 0.0, label='Initial stress', unit='Pa',
          visible_if=(('initial_stress_source', (UNIFORM,)),),
          help='Uniform hydrostatic stress at the start, tension > 0 (the mean of the three normal stresses).',
          tip='Stress of the metal at the start, the same in all directions. Positive is tension, which opens voids.'),
    Param('time_step', 'float', 1e5, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Time step (dt_limit) in time_dependent studies; the study runs whole steps of its shortest dt_limit. '
               'Second order in time and stable at any size (two solves per step): take about 1/100 of the time of '
               'interest. The log gives L^2 / kappa, the time in which stress crosses the metal.',
          tip='Length of a time step. Migration takes hours to years: a hundredth of the simulated time is a good '
              'start.'),
)

# ---- materials ----
_SCATTER = ('No default and no library value: published values for copper and aluminium differ widely with the path '
            'the atoms take (grain boundaries, interfaces, bulk) and with the process; take them from a measurement of '
            'your lines.')


def _material_param(name, label, unit, help_text, tip, minimum=0.0):
    return Param(name, 'float', None, label=label, unit=unit, min=minimum, optional=True, expands_to=(name,),
                 help=help_text, tip=tip)


_MATERIAL_PROPERTIES = (
    _material_param(DIFFUSIVITY, 'Atom diffusivity prefactor', 'm^2/s',
                    'D_0 of the effective atomic diffusivity D = D_0 exp(-E_a / (k T)); with atom_diffusion_energy 0 '
                    f'the diffusivity itself. Set with {ATOMIC_VOLUME} and {MODULUS}; a material with none of them is '
                    f'a wall atoms do not cross (dielectric, barrier, refractory via). {_SCATTER}',
                    'How fast atoms move in the metal. Leave empty for insulators and barriers.\n\nWith an activation '
                    'energy this is the prefactor, much larger than the value at the working temperature.'),
    _material_param(DIFFUSION_ENERGY, 'Atom diffusion energy', 'eV',
                    'E_a of D = D_0 exp(-E_a / (k T)); 0 or empty = no temperature dependence.',
                    'How strongly the atoms speed up with temperature. Empty: they do not.'),
    _material_param(ATOMIC_VOLUME, 'Atomic volume', 'm^3',
                    'Omega, the volume of one atom: molar mass / (density x Avogadro constant).',
                    'Volume of one atom of the metal, about 1e-29 m^3: molar mass / (density x Avogadro constant).'),
    _material_param(MODULUS, 'Effective modulus of the confined metal', 'Pa',
                    'B of d sigma = -B dN / N (tension > 0): the stress change per relative change of the number of '
                    'atoms in the metal as its surroundings hold it. It depends on the shape of the line and the '
                    'stiffness of the dielectric, and is not the bulk modulus of the metal.',
                    'How much stress builds up when atoms are added to or taken from the confined metal. A stiff '
                    'dielectric around the line makes it larger. It is not the bulk modulus from a table.'),
    _material_param(EFFECTIVE_CHARGE, 'Effective charge number', '1',
                    'Z* of the electron wind force -e Z* E on an atom: > 0 = towards the electron flow, against the '
                    'current. Papers that write the force as +Z* e E list a negative Z*: change its sign. '
                    'Empty: no electron wind.',
                    'How strongly the electrons drag the atoms. Positive: atoms move with the electrons, against the '
                    'current direction.', minimum=None),
    _material_param(HEAT_OF_TRANSPORT, 'Heat of transport', 'eV',
                    'Q* of the thermal force -(Q* / T) grad T on an atom: > 0 = from hot to cold. Acts with a coupled '
                    'temperature only. Empty: no thermomigration.',
                    'How strongly temperature differences move the atoms. Positive: from hot to cold.', minimum=None),
)
_NAMES = tuple(param.name for param in _MATERIAL_PROPERTIES)


def _migrates(properties):
    return all(name in properties for name in REQUIRED)


# ---- features ----
_CRITICAL_PARAM = Param(
    'critical_stress', 'float', None, label='Critical stress', unit='Pa', optional=True,
    help='Hydrostatic tension at which a void is taken to form; the first time and place it is reached are reported. '
         'Empty: not judged. It depends on flaws and adhesion at the interface: a measured or assumed input.',
    tip='Tension at which you expect a void to form. The result tells when and where it is first reached.')
_VOID_PARAMS = (
    Param('critical_stress', 'float', None, label='Critical stress', unit='Pa', optional=True,
          help='Empty: the surface is open from the start. Set (time_dependent only): it is blocked until the largest '
               'stress on it reaches this value (time interpolated in the step), then held at `stress` from the next '
               'step on. Measured or assumed input; it depends on flaws and adhesion.',
          tip='Tension at which a void forms here. Until then the surface is closed. Empty: the void is there from the '
              'start.'),
    Param('stress', 'float', 0.0, label='Stress at the surface', unit='Pa',
          help='Hydrostatic stress held on the open surface: 0 for a void or any free surface.',
          tip='Stress at the open surface. A free surface carries none: 0.'),
    Param('void_cross_section', 'float', None, label='Cross-section of the line', unit='m^2',
          space_units=(('planar', 'm'),), min=0.0, min_exclusive=True, optional=True,
          help='Area A the void spans; adds void_length = volume / A to the result (planar: the height of the line).',
          tip='Cross-section of the line at the void. Gives the length of a void that fills it.'),
    Param('void_resistance', 'float', None, label='Resistance per void length', unit='Ohm/m', min=0.0, optional=True,
          help='Resistance per length of what still carries the current past the void (liner, barrier), less that of '
               'the metal lost; adds resistance_rise = void_length x this to the result. Needs void_cross_section. Not '
               'fed back to the current.',
          tip='Resistance per metre of the liner that carries the current past the void. Gives the rise of the '
              'resistance of the line.'),
)


def _is_3d(ctx):
    return ctx.domain.grid_kind == TETRAHEDRON_MESH


def _apply_void(ctx, solver, feature_spec, values, selection):
    if values['critical_stress'] is not None and not solver.transient:
        raise ValueError(f"{VOID_FEATURE} '{feature_spec.name}': a critical stress needs a time_dependent study")
    facets = [solver.face_facets(face) for face in selection.outer_faces]
    if selection.objects:
        facets.append((ctx.boundary_faces if _is_3d(ctx) else ctx.boundary_edges)(selection.objects))
    return solver.add_record(VoidSurface(
        feature_spec.name, np.unique(np.concatenate(facets)), 'm^3' if _is_3d(ctx) or solver.axisymmetric else 'm^2',
        stress=values['stress'], critical_stress=values['critical_stress'], cross_section=values['void_cross_section'],
        resistance_per_length=values['void_resistance']))


def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"stress_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    if _is_3d(ctx):
        element, reference = solver._locate_point(ctx.point_position(selection.objects[0]), 'stress_probe')
        return solver.add_record(StressProbe(feature_spec.name, element=element, reference=reference))
    return solver.add_record(StressProbe(feature_spec.name, node=ctx.point_node(selection.objects[0])))


def _apply_metal(ctx, solver, feature_spec, values, selection):
    return solver.add_record(MetalRecord(feature_spec.name, solver.element_mask(ctx.domain_mask(selection.entities)),
                                         'xyz' if _is_3d(ctx) else 'xy', values['critical_stress']))


def _record_result(session, solver, record, feature_spec, options):
    return record.result()


def _validate_void(vctx, physics_spec, feature_spec, values):
    issues, path = [], feature_path(physics_spec, feature_spec)
    critical = values['critical_stress']
    if critical is not None and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('error', path, 'a critical stress needs a time_dependent study: a steady state does not '
                                           'know when the void forms. Leave it empty for a surface that is open'))
    if critical is not None and critical <= values['stress']:
        issues.append(Issue('error', path, f"critical_stress ({critical:g} Pa) must lie above the stress of the open "
                                           f"surface ({values['stress']:g} Pa)"))
    if values['void_resistance'] is not None and values['void_cross_section'] is None:
        issues.append(Issue('error', path, 'void_resistance needs void_cross_section: the rise is counted per length '
                                           'of the void'))
    return issues


_FEATURES = (
    FeatureType(VOID_FEATURE, 'Void or free surface', 'boundary_condition', 'boundary', params=_VOID_PARAMS,
                result_kind='timeseries',
                summary='A surface that can take and give atoms without stress: a void, open from the start or from '
                        'the moment a critical stress is reached there. Every other surface is closed.',
                description='Holds the hydrostatic stress on the surface (outer faces or object outlines with a '
                            'migrating material on exactly one side). Result: void_volume = volume of the atoms that '
                            'went from the surface into the metal since it opened [m^3; planar m^2] (< 0: atoms '
                            "arrived), extra keys 'growth_rate' (volume per s), 'largest_stress' [Pa] on the surface, "
                            "'nucleation_time' [s] (inf: not reached), with void_cross_section 'void_length' [m], with "
                            "void_resistance 'resistance_rise' [Ohm]. The shape of the metal and the current do not "
                            'change: a void that is long against the line, moves or closes again is not modelled.',
                apply=_apply_void, result=_record_result, validate=_validate_void, grids=_GRIDS),
    FeatureType('stress_probe', 'Stress probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='timeseries', summary='Records the hydrostatic stress of the metal at a point.',
                description='One sample at the start and per time step. The point must lie in or on a migrating '
                            'material.',
                apply=_apply_probe, result=_record_result, validate=validate_points_inside, grids=_GRIDS),
    FeatureType('metal_stress', 'Stress in the metal', 'monitor', 'domain', params=(_CRITICAL_PARAM,),
                result_kind='timeseries',
                summary='Records the largest, mean and smallest stress in the selected metal and tells when and where '
                        'a critical stress is first reached.',
                description="values: largest nodal stress [Pa]; extra keys 'mean' (per volume), 'smallest', 'x', 'y' "
                            "(, 'z'): place of the largest stress [m]; with critical_stress 'reached_time' [s] "
                            "(interpolated in the step; inf: not reached) and 'reached_x', 'reached_y' (, "
                            "'reached_z'). Only a judgement: the metal does not change; void_surface opens a surface.",
                apply=_apply_metal, result=_record_result, grids=_GRIDS),
)


# ---- scalar outputs ----
def _scalar_outputs(settings_values, physics_spec):
    return ('largest_stress', 'smallest_stress', 'total_void_volume') + tuple(
        f'{feature.name}_{quantity}' for feature in physics_spec.features
        if feature.enabled and feature.type == VOID_FEATURE for quantity in ('volume', 'nucleation_time'))


# ---- validation (CPU only) ----
def _material_issues(vctx, path, settings_values):
    """Incomplete constants, no migrating material, and constants without which a switched-on drive does nothing."""
    issues, unresolved = [], False
    migrating, charged, transported = False, False, False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material
            unresolved = True
            continue
        material_path = ('material', material.name)
        given = [name for name in REQUIRED
                 if evaluates_to(properties.get(name), vctx.parameters, lambda value: value > 0.0)]
        if not given:
            left = [name for name in _NAMES if properties.get(name) is not None]
            if left:
                issues.append(Issue('warning', material_path,
                                    f"material '{material.name}' sets {', '.join(left)} but not "
                                    f"{', '.join(REQUIRED)}: no atoms move in it"))
            continue
        if len(given) < len(REQUIRED):
            missing = [name for name in REQUIRED if name not in given]
            issues.append(Issue('error', material_path,
                                f"material '{material.name}' sets {', '.join(given)} without {', '.join(missing)}: a "
                                'metal with migration needs all three, any other material none'))
            continue
        if not material.selection:
            continue
        migrating = True
        nonzero = [evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0) for name in SIGNED]
        charged, transported = charged or nonzero[0], transported or nonzero[1]
        if settings_values['temperature_source'] == COUPLED and not evaluates_to(
                properties.get(DIFFUSION_ENERGY), vctx.parameters, lambda value: value > 0.0):
            issues.append(Issue('warning', material_path,
                                f"material '{material.name}' has no {DIFFUSION_ENERGY}: its diffusivity does not "
                                'follow the temperature of the heat physics'))
    if unresolved:
        return issues
    if not migrating:
        issues.append(Issue('error', path, f"no material migrates: set {', '.join(REQUIRED)} on at least one material "
                                           'with a selection'))
        return issues
    if settings_values['current_source'] != NONE and not charged:
        issues.append(Issue('error', path, f'a current is given, but no migrating material sets {EFFECTIVE_CHARGE}: it '
                                           'would move no atoms'))
    if settings_values['temperature_source'] == COUPLED and not transported:
        issues.append(Issue('warning', path, f'no migrating material sets {HEAT_OF_TRANSPORT}: the temperature changes '
                                             'the diffusivity, but its differences move no atoms'))
    return issues


def _current_issues(vctx, settings_values, path):
    if settings_values['current_source'] != UNIFORM:
        return []
    issues = []
    density = [settings_values[name] for name in _DENSITIES]
    if settings_values['resistivity'] is None:
        issues.append(Issue('error', path, 'a uniform current density needs the resistivity of the metal (E = rho j)'))
    if not any(density):
        issues.append(Issue('error', path, 'the uniform current density is 0: give a component, or set current_source '
                                           f"to '{NONE}'"))
    if density[2] and not vctx.spec.is_3d:
        issues.append(Issue('error', path, 'current_density_z needs a 3D model: a current out of the drawing plane '
                                           'moves no atoms in it'))
    if density[0] and not vctx.spec.is_3d and is_axisymmetric(settings_values):
        issues.append(Issue('error', path, 'a uniform radial current (current_density_x) does not exist in '
                                           'axisymmetric geometry: use an electric currents physics'))
    return issues


def _validate(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    issues = _material_issues(vctx, path, settings_values) + _current_issues(vctx, settings_values, path)
    targeting = {coupling.type for coupling in vctx.spec.couplings
                 if coupling.enabled and coupling.target == physics_spec.name}
    for setting, (coupling_type, origin) in _SOURCES.items():
        coupled = settings_values[setting] == COUPLED
        if coupled and coupling_type not in targeting:
            issues.append(Issue('error', path, f"{setting} is '{COUPLED}' ({origin}), but no '{coupling_type}' "
                                               'coupling targets this physics: add one'))
        if not coupled and coupling_type in targeting:
            issues.append(Issue('error', path, f"a '{coupling_type}' coupling targets this physics: set {setting} to "
                                               f"'{COUPLED}'"))
    if settings_values['temperature_source'] == UNIFORM and settings_values['temperature'] is None:
        issues.append(Issue('error', path, 'give the temperature of the metal: it sets how fast the atoms move'))
    voids = any(feature.enabled and feature.type == VOID_FEATURE for feature in physics_spec.features)
    if (settings_values['current_source'] == NONE and settings_values['temperature_source'] == UNIFORM
            and settings_values['initial_stress_source'] == UNIFORM and not voids):
        issues.append(Issue('error', path, 'nothing moves the atoms: no current, no temperature differences, a uniform '
                                           f'start stress and no {VOID_FEATURE}. Add one of them'))
    issues += face_conflicts(vctx, physics_spec, (VOID_FEATURE,), path, holds=lambda feature: True)
    issues += cg_solver_issues(vctx, physics_spec, path)
    if not vctx.spec.is_3d and is_axisymmetric(settings_values):
        issues += axisymmetric_issues(vctx, physics_spec, path, 'electromigration')
    return issues


# ---- estimates (uncalibrated: the shared FEM diffusion recipes) ----
def _fraction(context, mesh):
    return painted_fraction(mesh, possible_material_names(context.spec, _migrates))


_HOST_ELEMENT_ARRAYS = 22   # float64 per element: 6 constants, 1 / B, m, F, E, T, grad T, one solve's temporaries


def _memory_estimate(settings_values, mesh, context):
    """The linear FEM diffusion system on the migrating elements, the float32 fields and the host law arrays."""
    estimator = fem_diffusion_estimate_3d if mesh.kind == TETRAHEDRON_MESH else fem_diffusion_estimate
    system = estimator(mesh, 1, element_fields=len(FIELD_INFOS), nodal_fields=6, direct=linear_solver_direct(context),
                       multigrid=linear_solver_multigrid(context), cudss=cudss_back_end(context.solvers),
                       refactorizes=settings_values['temperature_source'] == COUPLED,
                       active_fraction=_fraction(context, mesh),
                       part=material_part(context.spec, possible_material_names(context.spec, _migrates)),
                       precision=linear_solver_precision(context),
                       mixed=linear_solver_mixed(context))
    laws = MemoryEstimate.from_items(host_items=(
        (f'migration laws per element ({_HOST_ELEMENT_ARRAYS} x float64)',
         _HOST_ELEMENT_ARRAYS * FLOAT64_BYTES * int(mesh.n_elements)),))
    return combine((system, laws))


_PER_OPERATOR_UNITS = ('assembly', 'factorisation')


def _time_estimate(settings_values, mesh, context):
    """diffusion_time_estimate at the migrating unknowns; time-dependent: two solves per step with one operator, which
    is re-assembled every step with a coupled temperature only (an opening void: once more, not counted)."""
    unknowns, entries = fem_time_system(mesh, 1)
    changes = settings_values['temperature_source'] == COUPLED
    transient = context.time_dependent
    estimate = diffusion_time_estimate(
        context, active_dofs(unknowns, _fraction(context, mesh)), 3 if mesh.kind == TETRAHEDRON_MESH else 2,
        transient=transient, time_step=settings_values['time_step'], entries_per_row=entries, operator_changes=changes,
        iterations=(1.0, None) if transient and changes else None)
    rhs = next(item for item in estimate.items if item.label == DIFFUSION_RHS_ITEM)
    host = TimeItem('migration: element work per solve (host)', 'solve', rhs.count, rhs.count_kind,
                    fem_solve_host_ops(mesh, 1, transient), limit=rhs.limit, per_step=rhs.per_step, counter=rhs.counter)
    if transient:
        estimate = replace(estimate, items=tuple(
            item if item.unit in _PER_OPERATOR_UNITS or not item.per_step else replace(
                item, count=2.0 * item.count, limit=None if item.limit is None else 2.0 * item.limit)
            for item in estimate.items))
        host = replace(host, count=2.0 * host.count)
    return combine_time((estimate, TimeEstimate((host,))))


# ---- type ----
def _uniform_field(values, axes, name):
    """E = rho j [V/m] of a uniform current density."""
    if values['resistivity'] is None:
        raise ValueError(f"{TYPE_NAME} '{name}': a uniform current density needs resistivity")
    density = [float(values[component]) for component in _DENSITIES]
    if any(density[axes:]) or (axes == 2 and density[0] and is_axisymmetric(values)):
        raise ValueError(f"{TYPE_NAME} '{name}': the uniform current density has a component this geometry does not "
                         'have (z in 2D, radial in axisymmetric)')
    return float(values['resistivity']) * np.array(density[:axes])


def _create(ctx, physics_spec, values):
    if ctx.domain.grid_kind not in _GRIDS:
        raise ValueError(f"{TYPE_NAME} '{physics_spec.name}' needs a triangles or tetrahedra mesh")
    three_d = _is_3d(ctx)
    transient = ctx.study_type == TIME_DEPENDENT_STUDY
    field = {NONE: None, COUPLED: COUPLED}.get(values['current_source'])
    if values['current_source'] == UNIFORM:
        field = _uniform_field(values, 3 if three_d else 2, physics_spec.name)
    temperature = COUPLED if values['temperature_source'] == COUPLED else values['temperature']
    if temperature is None:
        raise ValueError(f"{TYPE_NAME} '{physics_spec.name}': give the temperature of the metal")
    options = dict(transient=transient, time_step=values['time_step'] if transient else math.inf, electric_field=field,
                   temperature=temperature,
                   initial_stress=COUPLED if values['initial_stress_source'] == COUPLED else values['initial_stress'],
                   linear_solver=ctx.solvers(physics_spec.name)['linear'])
    if three_d:
        return MigrationPhysics3D(ctx.domain, **options)
    return MigrationPhysics(ctx.domain, axisymmetric=is_axisymmetric(values), **options)


_DESCRIPTION = (
    'Hydrostatic stress sigma (tension > 0) of confined metal while its atoms move (Korhonen model, J. Appl. Phys. '
    '73, 3790 (1993)), on linear triangles (planar, axisymmetric) or tetrahedra. (1 / B) d sigma / dt = div(m (grad '
    'sigma - F)), m = D Omega / (k T), F = e Z* E / Omega + Q* grad T / (Omega T), D = D_0 exp(-E_a / (k T)), E = rho '
    'j. Signs: Z* > 0: atoms go with the electrons, against j, so tension builds where the electrons enter the metal '
    '(the cathode end, to which j flows) and compression at the other end, +-e Z* rho j L / (2 Omega) in a closed '
    'line; Q* > 0: atoms go from hot to cold. F is a source, so no upwinding is needed. Every surface is closed '
    'unless a void_surface opens it, the edge of the window too (a line cut off there is a line that ends there). '
    'Materials without migration constants are walls. Time: second-order implicit steps, two solves each; stationary: '
    'the steady state, a closed piece of metal keeps its atoms (int sigma / B dV of the start). Limits: one stress '
    '(no plastic flow, no vacancy concentration, D does not change with stress: at several 100 MPa an error of up to '
    'a factor of 2 in the rates); one kind of atom per piece of metal; the metal keeps its shape and the current its '
    'path when a void grows; a change of temperature during the run adds no thermal stress (only the start stress '
    'holds it). Couplings: '
    f"'{FIELD_COUPLING}', '{TEMPERATURE_COUPLING}', '{STRESS_COUPLING}'.")

ELECTROMIGRATION = PhysicsType(
    name=TYPE_NAME,
    label='Electromigration and stress migration',
    default_instance_name='migration',
    description=_DESCRIPTION,
    summary='Stress and voids in metal lines whose atoms are moved by current, temperature differences and stress, as '
            'in chip wiring. Works on triangle and tetrahedron meshes.',
    group='electrical',
    settings=_SETTINGS,
    features=_FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=MigrationPhysics.material_schema,
    state_fields=tuple(FIELD_INFOS.values()),
    output_fields=tuple(FIELD_INFOS.values()),
    source_slots={
        FIELD_SLOT: ('V/m', f'Electric field per element (current_source {COUPLED}). Written by {FIELD_COUPLING}.'),
        TEMPERATURE_SLOT: ('K', f'Absolute temperature and its gradient [K/m] per element (temperature_source '
                                f'{COUPLED}). Written by {TEMPERATURE_COUPLING}.'),
        INITIAL_STRESS_SLOT: ('Pa', f'Hydrostatic stress per element at the start (initial_stress_source {COUPLED}). '
                                    f'Written by {STRESS_COUPLING}.')},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 1e7}},   # about four months
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=lambda settings_values: True,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help='largest_stress, smallest_stress: over the nodes of the metal (Pa); total_void_volume: volume '
                        'of the atoms the open surfaces gave to the metal since the start (m^3; planar m^2); per '
                        'enabled void_surface <feature>_volume (same unit) and <feature>_nucleation_time (s; inf '
                        'before it opens).',
    dimensions=(2, 3),
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    solver_roles={'linear': CG_DIFFUSION_LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host assembly; the linear solver and the fields on the Domain's backend
    grids=_GRIDS,
)


def _selftest_cases():
    from .selftests import MIGRATION_CASES
    return MIGRATION_CASES


def register(registry):
    """The electromigration type and its selftest loader."""
    registry.register_physics(ELECTROMIGRATION)
    registry.register_selftests(_selftest_cases)
