"""Model-layer definitions of the 'laminar_flow' physics type (settings, features, material vocabulary, validation),
plus the selftests (fluid_heat_convection: coupling/definitions_fluid.py). Loaded lazily by the registry
(physics/fluid/__init__.py must not import it)."""
import math
from dataclasses import replace

from ...core.constants import FACES, TENSOR_MESH
from ...core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, MemoryEstimate, combine, window_cell_count
from ...core.mirror import feature_mirror_faces, mirror_faces
from ...core.model_check import ERROR
from ...core.monitors import probe_result
from ...core.solve_method import MethodStep, SolveMethod
from ...core.time_estimate import HostStream, TimeEstimate, TimeItem, explicit_step_estimate, explicit_step_label
from ...model.definition_helpers import (STEPPER_ROLE, evaluates_to, face_conflicts, is_gas_or_vacuum,
                                         mirror_feature_issues, optional_material_param, own_mirror_face_conflicts,
                                         plain_number, point_cells, reports_model_checks, resolved_stepper_precision,
                                         selected_material_data, uses_time, validate_points_inside)
from ...solvers.explicit_kernels import stepper_precision
from ...model.geometry import expand_entities
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                              UnsetValue, coupling_writes, feature_path, model_check_level, refusal_issue,
                              solver_backend)
from .definition_models import (POROUS_FEATURE_2D, TURBULENCE_SETTINGS_2D, VISCOSITY_MODEL_SETTINGS_2D,
                                model_arguments, model_issues, model_memory_items, uses_models)
from .definition_phase import (INITIAL_PHASE_FEATURE, PHASE_FIELD_SETTINGS, lattice_real, phase_arguments,
                               phase_field_issues, phase_kinematic, phase_memory_items, phase_method_text,
                               uses_phase_field)
from .lattice import N_DIRECTIONS
from .lattice3d import N_DIRECTIONS_3D
from .phase_field import PHASE_FIELD_LAUNCHES
from .rans3d import C_EPS1, C_EPS2, C_MU, PRODUCTION_LIMIT, SIGMA_EPS, SIGMA_K
from .renderer import FluidRenderer
from .solver import (FLUID_PROPERTY_ARRAYS, FLUID_SCHEMA, MACH_LIMIT, MACH_WARNING, MIN_TAU_OFFSET, PROBE_QUANTITIES,
                     RELAXATION_CONSEQUENCE, TAU_OFFSET_WARNING, FluidPhysics, march_steps_estimate, steady_march_steps)
from .solver3d import TURBULENCE_MODELS, VISCOSITY_MODELS
from .solver_models import FluidModelPhysics
from .solver_phase import TwoPhaseFluidPhysics

FLUID_TYPE_NAME = 'laminar_flow'   # = selftests.FLUID_TYPE_NAME (selftests never import the definition)
# the lattice in float32 or float64, or fp16 populations (transient flow without models)
STEPPER_ROLE_2D = replace(STEPPER_ROLE, precisions=('single', 'double', 'half_storage'))
# window temporaries (values of the lattice) beside the lattice of one refresh / dt change, counted from the code (the
# largest of): solver._kinematic_viscosity (float64 window in place + its density divisor: at most 5),
# _update_relaxation's per-cell rates (two float64 windows: 4) and _store_equilibrium (u^2, c.u, the
# previous direction, 3 expression temporaries: 6)
_REFRESH_TEMPORARY_FLOATS = 6
_BOUNDARY_FEATURES = frozenset({'wall', 'slip_wall', 'inlet_velocity', 'pressure', 'periodic'})
# core.mirror.MIRROR_FEATURES['laminar_flow']: the slip face kind (the exact even mirror of the lattice) whose outer
# faces are model mirror planes; another face feature on them is an error (own_mirror_face_conflicts), not the
# face_conflicts refusal of _BOUNDARY_FEATURES
_SYMMETRY_FEATURE = 'symmetry'
# face kinds of the enabled face features (a face without one is a no-slip wall): the mirror-plane checks and the
# run-time estimate of a steady march (a priori, never fitted): the slowest shear mode the faces allow decays as
# exp(-t / tau), the march stops once the remaining change is below tolerance x peak (ln(1 / tolerance) decay times)
# on two checks in a row
_FACE_FEATURE_KINDS = {'wall': 'wall', 'slip_wall': 'slip', _SYMMETRY_FEATURE: 'slip', 'inlet_velocity': 'inlet',
                       'pressure': 'pressure', 'periodic': 'periodic'}
# what a non-slip flow face on a mirror plane of another physics mirrors to (warning text)
_MIRROR_PLANE_FACE_TEXT = {
    'wall': 'a no-slip wall (also every face without a flow condition), so the unfolded flow has a thin no-slip plate '
            'on the plane',
    'inlet': 'a velocity inlet, so the unfolded flow has a sheet injecting fluid to both sides of the plane',
    'pressure': 'a pressure face, so the unfolded flow has a plane held at that pressure feeding both sides',
}

# ---- settings ----
_SETTINGS = (
    Param('time_mode', 'choice', 'stationary', label='Time dependence', choices=('stationary', 'transient'),
          choice_labels=(('stationary', 'Steady state'), ('transient', 'Transient')),
          tip='How the flow is computed.\n\n'
              '- Steady state: the flow reached after a long time.\n'
              '- Transient: the flow evolves in time from rest.\n\n'
              "Only a 'Time dependent' study runs transient flow; every other study solves the steady state.",
          help='stationary: each solve marches the lattice to a steady state (re-solved only when a material, force '
               'or face changed; dt_limit inf); transient: one or more lattice steps per runner step (dt_limit = '
               'dt_lbm), only in a time_dependent study (other studies solve the steady state). Transient flow cannot '
               'share a time_dependent study with an FDTD wave physics (step far below dt_lbm: validation error), nor '
               'with elastic_waves when the acoustic step gives the least viscous fluid tau < 1/2 + 1e-3 (3 nu dt / '
               'dx^2, e.g. water on 10 um cells; validation error, a warning below 1/2 + 0.02).'),
    Param('relaxation_time', 'float', 1.0, label='Lattice relaxation time', unit='1', min=0.5, min_exclusive=True,
          max=5.0,
          tip='Numerical setting that fixes the time step of the flow solver from the viscosity and the cell size.\n\n'
              'Larger values take larger steps and reach a steady state sooner but allow less flow speed; 1 suits '
              'most models.',
          help='TRT tau+ of the most viscous fluid: dt_lbm = (tau - 1/2) dx^2 / (3 nu_max), nu = viscosity / rho; '
               'other fluids get tau = 1/2 + 3 nu dt_lbm / dx^2. The lattice Mach number sqrt(3) u dt_lbm / dx must '
               'stay small (validation warns above 0.2 for numeric inlet velocities; the run warns above 0.2, fails '
               'above 0.7): lower tau for fast flow, raise it (up to ~2) to reach a steady state in fewer steps. '
               'Steady results do not depend on tau (weakly with conformal_boundaries: interpolated walls).'),
    Param('tolerance', 'float', 1e-6, label='Steady-state tolerance', unit='1', min=0.0, min_exclusive=True,
          tip='How close to the final steady flow each steady solve gets, relative to the peak speed.\n\n'
              'Keep 1e-6 in single precision, which cannot get much closer: smaller values stop at its rounding '
              'limit instead. An explicit solver of double precision reaches about 1e-12.',
          help='A steady march stops when the remaining velocity change, extrapolated from the geometric decay between '
               'checks (rate r: change * r / (1 - r)), is <= tolerance * peak lattice speed on two checks in a row, or '
               'when the change stops decreasing at the rounding noise: below 1e-5 of the peak in single precision '
               '(float32 noise ~1e-7..1e-6: a smaller tolerance stops there), below 2e-14 in double (explicit_kernels '
               "precision 'double': set the tolerance to the accuracy wanted). Error ~ tolerance; rounding adds to it "
               'in single precision, more on finer meshes (measured in channels: ~2e-6 of the peak at 16 cells across, '
               '4e-5 at 96).'),
    Param('max_steps', 'int', 0, label='Lattice step limit', min=0,
          tip='Largest number of solver steps per steady solve; 0 picks a limit from the grid size.\n\n'
              'A solve that reaches the limit keeps its unfinished flow and logs a warning.',
          help='Per steady march; 0 = auto: 30 decay times L^2 / (pi^2 nu_lat) of the slowest diffusive mode (L = '
               'longest window axis in cells, doubled on an axis with exactly one slip / pressure face such as a '
               'free-surface film, halved on a periodic axis; nu_lat the smallest lattice viscosity), at least 10 of '
               'the largest check intervals (checks start every max(100, 3.5 L) steps, doubling while one sees < 5 % '
               'of a decay). A march hitting the limit keeps its result and logs a warning.'),
)


# ---- material vocabulary ----
_MATERIAL_PROPERTIES = (
    optional_material_param(
        'viscosity', 'Dynamic viscosity', 'Pa s', FLUID_PROPERTY_ARRAYS['viscosity'], 0.0,
        help_text='Dynamic viscosity mu. Cells with viscosity > 0 are fluid (they also need rho); unset or 0 = a solid '
                  'no-slip obstacle. May follow state fields (e.g. water 2.414e-5 * 10**(247.8 / (heat_T - 140)); a '
                  'stationary study iterates). Typical: water 1.0e-3 (20 C), air 1.81e-5, glycerol 1.4, silicone oil '
                  '1e-2.',
        tip='Viscosity of a liquid or gas; it makes the material a fluid in a flow physics. Empty means a solid that '
            'the flow goes around.\n\nTypical: water 1.0e-3, air 1.81e-5.'),
    optional_material_param(
        'rho', 'Density', 'kg/m^3', FLUID_PROPERTY_ARRAYS['rho'], 0.0,
        help_text='Mass density. Heat: transient heat capacity rho*cp (unset = 0: no heat capacity, those cells follow '
                  'their neighbours; validation warns when heat is transient). Laminar flow: required on fluid '
                  'cells (kinematic viscosity viscosity / rho, inertia, pressure scale). Typical: silica 2200, silicon '
                  '2329, water 998, air 1.2.',
        tip='Mass density. Transient heat uses it with the heat capacity; a flow physics needs it in every fluid.\n\n'
            'Typical: silica 2200, silicon 2329, water 998.'),
)
FLUID_MATERIAL_PROPERTIES = _MATERIAL_PROPERTIES   # shared by the 3D / compressible fluid types (exactly equal Params)


def _fluid_without_viscosity(vctx, material, properties, poles):
    """A gas, or a liquid by its sound speed; anything else without a viscosity is meant as a solid."""
    return properties.get('youngs_modulus') is None and properties.get('rho') is not None and (
        is_gas_or_vacuum(vctx, properties) or properties.get('sound_speed') is not None)


FLUID_UNSET_VALUES = (UnsetValue(
    'viscosity', ('viscosity',), 'the flow treats this gas or liquid as a solid obstacle',
    'Set viscosity (air 1.81e-5, water 1.0e-3 Pa s); viscosity = 0 says that an obstacle is meant.',
    concerns=_fluid_without_viscosity),)


# ---- feature callbacks (worker thread, GPU) ----
def _outer_faces(selection):
    return [face for face in selection.outer_faces if face in FACES]


def _face_value(ctx, solver, feature_spec, faces, value, param_name, set_face):
    """set_face(face, value) on every face: scalars, or full-grid arrays (x, y expressions) whose window boundary row
    the solver takes; a value of t: set_face at t = 0, then solver.set_face_value before every step (follow_time)."""
    if not uses_time(value):
        evaluated = ctx.eval_field(value, dtype=solver.dtype)
        for face in faces:
            set_face(face, evaluated)
        return
    for face in faces:
        set_face(face, 0.0)   # the face kind; follow_time sets the value of t at once

    def set_faces(number):
        for face in faces:
            solver.set_face_value(face, number)

    ctx.follow_time(value, set_faces, solver, f"feature '{feature_spec.name}' {param_name}")


def _apply_wall(ctx, solver, feature_spec, values, selection):
    _face_value(ctx, solver, feature_spec, _outer_faces(selection), values['tangential_velocity'],
                'tangential_velocity', solver.set_wall)
    return None


def _apply_slip(ctx, solver, feature_spec, values, selection):
    for face in _outer_faces(selection):
        solver.set_slip(face)
    return None


def _apply_inlet(ctx, solver, feature_spec, values, selection):
    _face_value(ctx, solver, feature_spec, _outer_faces(selection), values['velocity'], 'velocity',
                lambda face, velocity: solver.set_velocity_inlet(face, velocity, values['profile']))
    return None


def _apply_pressure(ctx, solver, feature_spec, values, selection):
    _face_value(ctx, solver, feature_spec, _outer_faces(selection), values['pressure'], 'pressure',
                solver.set_pressure)
    return None


def _apply_periodic(ctx, solver, feature_spec, values, selection):
    faces = set(_outer_faces(selection))
    for axis in ('x', 'y'):
        if {f'{axis}_lo', f'{axis}_hi'} <= faces:
            solver.set_periodic(axis)
    return None


def _apply_body_force(ctx, solver, feature_spec, values, selection):
    """f_x / f_y on the selected cells; a component of t changes before every step by the difference."""
    mask = ctx.domain_mask(selection.entities)
    constant = {}
    for component in ('x', 'y'):
        value = values[f'f_{component}']
        if not uses_time(value):
            constant[component] = ctx.eval_field(value, mask=mask, dtype=solver.dtype)
            continue
        constant[component] = 0.0
        applied = [0.0]   # this component's force already in body_force_*_ext

        def set_force(number, component=component, applied=applied):
            if number != applied[0]:
                change = number - applied[0]
                solver.add_body_force(mask, change if component == 'x' else 0.0, change if component == 'y' else 0.0)
                applied[0] = number

        ctx.follow_time(value, set_force, solver, f"feature '{feature_spec.name}' f_{component}")
    solver.add_body_force(mask, constant['x'], constant['y'])
    return None


def _apply_initial_velocity(ctx, solver, feature_spec, values, selection):
    """Initial u_x, u_y and pressure on the selected cells (applied by the solver at finalize)."""
    mask = ctx.domain_mask(selection.entities)
    solver.set_initial_flow(mask, *(ctx.eval_field(values[name], mask=mask, dtype=solver.dtype)
                                    for name in ('u_x', 'u_y', 'pressure')))
    return None


def _initial_velocity_memory(values, n_selected_cells, mesh, context):
    """Build peak: the three window input arrays (kept until finalize starts the flow, freed before its equilibrium)
    over the lattice refresh temporaries of finalize beside them (3 + _REFRESH_TEMPORARY_FLOATS lattice values)."""
    return MemoryEstimate.from_items((), build_extra=(3 + _REFRESH_TEMPORARY_FLOATS) * lattice_real(context.solvers)[1]
                                     * window_cell_count(mesh))


def _apply_flow_probe(ctx, solver, feature_spec, values, selection):
    cells = point_cells(ctx, feature_spec, selection)
    if len(cells) != 1:
        raise ValueError(f"flow probe '{feature_spec.name}' needs exactly one point object, got {len(cells)}")
    return solver.add_probe(*cells[0], values['component'])


def _flow_probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=PROBE_QUANTITIES[probe.field_component])


# ---- validation (CPU only) ----
def _validate_symmetry(vctx, physics_spec, feature_spec, values):
    """symmetry: the shared mirror-feature rules (definition_helpers.mirror_feature_issues)."""
    return mirror_feature_issues(vctx, physics_spec, feature_spec, _SETTINGS + PHASE_FIELD_SETTINGS)


def mirror_plane_issues(vctx, physics_spec, kinds, own_mirrors=(), remedy=_SYMMETRY_FEATURE):
    """Flow faces ({face: kind}, _face_kinds_of / definition3d.face_kinds_3d) on the model's mirror planes that this
    physics does not make itself (EM bc symmetric / antisymmetric, the symmetry feature of another physics): the even
    mirror of the flow is a free-slip face there (symmetry or slip_wall; remedy: the feature type the text names); a
    wall / inlet / pressure face mirrors another structure (warning), a periodic pair through the plane none (error)."""
    planes = [face for face in mirror_faces(vctx.spec) if face in kinds and face not in own_mirrors]
    path = ('physics', physics_spec.name)
    name = physics_spec.name
    issues = []
    for face in planes:
        kind = kinds[face]
        if kind == 'slip':
            continue
        if kind == 'periodic':
            issues.append(Issue('error', path, f"{face} is a mirror plane of the model, but '{name}' wraps its flow "
                                               'through that face (periodic pair), and no mirror image has flow '
                                               'through the plane: remove the periodic pair or the mirror plane'))
            continue
        issues.append(Issue('warning', path, f"{face} is a mirror plane of the model, where the mirror image of the "
                                             'flow needs a free-slip face (no flow through it, no shear), but '
                                             f"'{name}' has {_MIRROR_PLANE_FACE_TEXT[kind]}. Add {face} to a "
                                             f"{remedy} feature of '{name}' for the mirror image of the drawn half"))
    return issues


def normal_force_issues(vctx, physics_spec, body_force):
    """Warning per body_force feature (body_force: its FeatureType) and per coupling into body_force_<axis> along the
    normal axis of a model mirror plane: the flow's even mirror images that force component as the opposite one, so a
    force along the normal that is the same on both sides (gravity, buoyancy from an even temperature) has no mirror
    symmetry there."""
    axes = sorted({face[0] for face in mirror_faces(vctx.spec) if vctx.spec.is_3d or face in FACES})
    if not axes:
        return []
    consequence = ('so the unfolded model pushes the mirror image the opposite way (the even mirror of the flow '
                   'needs a force odd about the plane): a normal force that is the same on both sides, such as '
                   'gravity or buoyancy, has no mirror symmetry there. Keep that component zero (odd about the plane), '
                   'or draw the full model across the plane')
    issues = []
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != 'body_force':
            continue
        values = vctx.values(body_force.params, feature.params)
        if values is None:   # reported by the param checks
            continue
        normal = [axis for axis in axes if plain_number(values[f'f_{axis}'], vctx.parameters) != 0.0]
        if normal:
            components = ', '.join(f'f_{axis}' for axis in normal)
            issues.append(Issue('warning', feature_path(physics_spec, feature),
                                f'{components} of this body force is normal to a mirror plane of the model '
                                f'({"/".join(normal)} faces), {consequence}'))
    for coupling in vctx.spec.couplings:
        if not coupling.enabled or coupling.target != physics_spec.name:
            continue
        slots = coupling_writes(vctx, coupling)
        normal = [axis for axis in axes if f'body_force_{axis}' in slots]
        if normal:
            components = ', '.join(f'body_force_{axis}' for axis in normal)
            issues.append(Issue('warning', ('coupling', coupling.name),
                                f"coupling '{coupling.name}' writes {components} of '{physics_spec.name}', normal to a "
                                f'mirror plane of the model ({"/".join(normal)} faces), {consequence}'))
    return issues


def _validate_periodic(vctx, physics_spec, feature_spec, values):
    """The selection must be both faces of one axis."""
    try:
        faces = {name for name in expand_entities(vctx.spec, feature_spec.selection) if name in FACES}
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return []
    if faces in ({'x_lo', 'x_hi'}, {'y_lo', 'y_hi'}):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"a periodic pair selects both faces of one axis: ['x_lo', 'x_hi'] or ['y_lo', 'y_hi'], got "
                  f'{sorted(faces)}')]


def _time_mode(vctx, settings_values):
    """'transient' only in a time-dependent study with time_mode transient, else 'stationary'."""
    if vctx.study_type == TIME_DEPENDENT_STUDY and (settings_values or {}).get('time_mode') == 'transient':
        return 'transient'
    return 'stationary'


def fluid_materials(vctx):
    """[(material name, properties)] of the selected materials whose viscosity may be > 0 (library data merged)."""
    return [(material.name, properties) for material, properties, _ in selected_material_data(vctx.spec)
            if evaluates_to(properties.get('viscosity'), vctx.parameters, lambda value: value > 0.0)]


def _mesh_issues(vctx, path):
    """Error unless the window cells are uniform and square."""
    mesh = vctx.mesh
    if mesh is None:
        return []
    sides = mesh.npml_sides
    dx_window = mesh.dx_cells[sides['x_lo']:mesh.nx - sides['x_hi']]
    dy_window = mesh.dy_cells[sides['y_lo']:mesh.ny - sides['y_hi']]
    widths = list(dx_window) + list(dy_window)
    if mesh.uniform and max(widths) <= min(widths) * (1.0 + 1e-6):
        return []
    return [Issue('error', path, f'laminar flow needs a uniform mesh with square cells (the lattice-Boltzmann grid); '
                                 f'the window cells span {min(widths):.4g} .. {max(widths):.4g} m: set the mesh mode '
                                 'to uniform')]


def _kinematic_viscosities(vctx, fluids):
    """[nu = viscosity / rho] [m^2/s] of the fluids whose viscosity and density are plain numbers."""
    kinematic = []
    for _, properties in fluids:
        viscosity = plain_number(properties.get('viscosity'), vctx.parameters)
        density = plain_number(properties.get('rho'), vctx.parameters)
        if viscosity is not None and density:
            kinematic.append(viscosity / density)
    return kinematic


def _window_dx(mesh):
    return float(mesh.dx_cells[mesh.npml_sides['x_lo']])


def _wave_step_issues(vctx, fluids, path):
    """Transient flow beside a wave physics: an EM FDTD step always fails; an elastic_waves step is refused when its
    estimated dt gives tau+ - 1/2 = 3 nu dt / dx^2 below MIN_TAU_OFFSET in the least viscous fluid (warns below
    TAU_OFFSET_WARNING); the build's acoustic dt is this estimate or smaller."""
    if getattr(vctx.mesh, 'dt', None):
        return [Issue('error', path, 'transient laminar flow cannot step on the femtosecond time step of a wave physics '
                                     "in the same time-dependent study: use time_mode 'stationary'")]
    kinematic = _kinematic_viscosities(vctx, fluids)
    if vctx.mesh is None or not kinematic:
        return []
    from ..acoustics.definition import estimated_time_step   # lazy: the acoustic dt estimate (never the reverse)
    issues = []
    for physics in vctx.spec.physics:
        dt = estimated_time_step(vctx, physics) if physics.type == 'elastic_waves' else None
        if not dt:
            continue
        offset = 3.0 * min(kinematic) * dt / _window_dx(vctx.mesh) ** 2
        if offset < TAU_OFFSET_WARNING:
            fails = offset < MIN_TAU_OFFSET
            text = (f"transient laminar flow steps on the acoustic time step of '{physics.name}' (about {dt:.3g} s): "
                    f'the least viscous fluid gets a lattice relaxation time 0.5 + {offset:.3g} '
                    f'({"needs" if fails else "stable only above about"} 0.5 + '
                    f"{MIN_TAU_OFFSET if fails else TAU_OFFSET_WARNING:g}); use time_mode 'stationary'")
            if not fails:
                issues.append(Issue('warning', path, text))
            elif model_check_level(vctx.spec) == ERROR:   # overridden: the solver reports it (refuse_relaxation)
                issues.append(refusal_issue(vctx.spec, path, text, RELAXATION_CONSEQUENCE))
    return issues


def _mach_issues(vctx, physics_spec, settings_values, fluids, path):
    """Warning when a numeric inlet velocity reaches a lattice Mach number above MACH_WARNING."""
    if vctx.mesh is None or not settings_values:
        return []
    kinematic = _kinematic_viscosities(vctx, fluids)
    if not kinematic:
        return []
    dx = _window_dx(vctx.mesh)
    dt_lbm = (settings_values['relaxation_time'] - 0.5) * dx * dx / (3.0 * max(kinematic))
    issues = []
    inlet_type = LAMINAR_FLOW.feature_type('inlet_velocity')
    for feature in physics_spec.features:
        if not feature.enabled or feature.type != 'inlet_velocity':
            continue
        values = vctx.values(inlet_type.params, feature.params)
        velocity = None if values is None else plain_number(values['velocity'], vctx.parameters)
        if velocity is None:
            continue
        peak = abs(velocity) * (1.5 if values['profile'] == 'parabolic' else 1.0)
        mach = math.sqrt(3.0) * peak * dt_lbm / dx
        if mach > MACH_WARNING:
            issues.append(Issue('warning', feature_path(physics_spec, feature),
                                f'inlet speed {peak:.4g} m/s is lattice Mach {mach:.3g} > {MACH_WARNING:g} (dt_lbm '
                                f'{dt_lbm:.4g} s, dx {dx:.4g} m): compressibility errors grow as Ma^2; lower '
                                'relaxation_time or refine the mesh'))
    return issues


def _validate_flow(vctx, physics_spec, settings_values):
    """Fluid materials (viscosity with rho), uniform square mesh, time mode, inflow balance and the lattice Mach number."""
    path = ('physics', physics_spec.name)
    issues = []
    time_mode = (settings_values or {}).get('time_mode')
    if time_mode == 'transient' and vctx.study_type != TIME_DEPENDENT_STUDY:
        issues.append(Issue('info', path, "time_mode 'transient' is ignored outside a time-dependent study: the flow is "
                                          'solved as a steady state'))
    issues.extend(_mesh_issues(vctx, path))
    issues.extend(face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, path))
    own_mirrors = feature_mirror_faces(vctx.spec, physics_spec)
    issues.extend(own_mirror_face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, own_mirrors))
    issues.extend(mirror_plane_issues(vctx, physics_spec, _face_kinds_of(vctx.spec, physics_spec), own_mirrors))
    issues.extend(normal_force_issues(vctx, physics_spec, LAMINAR_FLOW.feature_type('body_force')))
    fluids = fluid_materials(vctx)
    if _time_mode(vctx, settings_values) == 'transient':
        issues.extend(_wave_step_issues(vctx, fluids, path))
    elif resolved_stepper_precision(vctx.solvers(physics_spec)) == 'half_storage':
        issues.append(Issue('error', path, "half_storage (fp16 populations) runs transient flow only (time_mode "
                                           "'transient' in a time_dependent study): the steady march already sits at "
                                           'the float32 rounding floor; use a stepper solver of precision single '
                                           'or double'))
    if reports_model_checks(vctx, physics_spec, FLUID_TYPE_NAME):
        if not fluids:
            issues.append(Issue('error', path, 'no selected material has a viscosity > 0, so there is no fluid: set '
                                               "viscosity and rho on the flow region's material (library water has "
                                               'both)'))
        for name, properties in fluids:
            if not evaluates_to(properties.get('rho'), vctx.parameters, lambda value: value > 0.0):
                issues.append(Issue('error', ('material', name),
                                    f"material '{name}' has a viscosity but no density rho > 0: every fluid needs rho"))
    enabled = {feature.type for feature in physics_spec.features if feature.enabled}
    if 'inlet_velocity' in enabled and 'pressure' not in enabled:
        issues.append(Issue('warning', path, 'velocity inlets without any pressure face: the inflow must balance the '
                                             'outflow exactly, else mass accumulates (add a pressure outlet)'))
    issues.extend(_mach_issues(vctx, physics_spec, settings_values, fluids, path))
    issues.extend(phase_field_issues(vctx, physics_spec, settings_values, path, len(fluids),
                                     _time_mode(vctx, settings_values)))
    issues.extend(model_issues(vctx, physics_spec, settings_values, path, len(fluids)))
    return issues


# ---- physics factory callbacks ----
def _create_flow(ctx, physics_spec, values):
    """FluidPhysics, TwoPhaseFluidPhysics (multiphase phase_field) or FluidModelPhysics (a turbulence closure,
    viscosity model or porous_medium; model_issues refuses it with the phase field)."""
    common = dict(time_mode=_time_mode(ctx, values), relaxation_time=values['relaxation_time'],
                  tolerance=values['tolerance'], max_steps=values['max_steps'],
                  precision=stepper_precision(ctx.solvers(physics_spec.name)))
    if uses_phase_field(values):   # two fluids: the phase-field subclass (transient, no half_storage: it checks)
        return TwoPhaseFluidPhysics(ctx.domain, **common, **phase_arguments(values))
    if uses_models(values, physics_spec):
        return FluidModelPhysics(ctx.domain, **common, **model_arguments(values))
    return FluidPhysics(ctx.domain, **common)


def _steps_in_time(settings_values):
    return settings_values['time_mode'] == 'transient'


def _face_kinds_of(spec, physics_spec):
    """{outer face: 'wall' | 'slip' | 'inlet' | 'pressure' | 'periodic'} of the enabled face features (later ones win,
    as they apply in order; symmetry is a slip face); a face without one is a no-slip wall."""
    kinds = {face: 'wall' for face in FACES}
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in _FACE_FEATURE_KINDS:
            continue
        try:
            faces = [name for name in expand_entities(spec, feature.selection) if name in FACES]
        except (ValueError, KeyError, TypeError):   # reported by the selection checks
            continue
        kinds.update((face, _FACE_FEATURE_KINDS[feature.type]) for face in faces)
    return kinds


def _face_kinds(context):
    """_face_kinds_of the physics of a time-estimate context."""
    return _face_kinds_of(context.spec, context.physics_spec)


def _shear_free_counts(face_kinds):
    """Faces with a slip_wall / symmetry / pressure feature per axis (x, y), as FluidPhysics._shear_free_counts after
    the build."""
    return tuple(sum(face_kinds[f'{axis}_{side}'] in ('slip', 'pressure') for side in ('lo', 'hi')) for axis in 'xy')


def _slowest_shear_rate(window_shape, face_kinds) -> float:
    """Decay rate / lattice viscosity [1 / cells^2] of the slowest shear mode the faces allow: the flow-rate mode along
    an axis whose faces leave its flux free (periodic / both pressure), diffusing across the other (k = pi / L between
    no-slip / inlet faces, pi / 2L with one, solids inside taken as walls with none), or a circulation (stream function
    0 on every face but pressure ones: pi / L, pi / 2L, periodic 2 pi / L per axis)."""
    lengths = dict(zip('xy', window_shape))

    def faces(axis):
        return face_kinds[f'{axis}_lo'], face_kinds[f'{axis}_hi']
    rates = []
    for along, across in (('x', 'y'), ('y', 'x')):
        if set(faces(along)) not in ({'periodic'}, {'pressure'}):
            continue
        held = sum(kind in ('wall', 'inlet') for kind in faces(across))
        rates.append((math.pi / (lengths[across] * (2.0 if held == 1 else 1.0))) ** 2)
    circulation = 0.0
    for axis in 'xy':
        if set(faces(axis)) == {'periodic'}:
            circulation += (2.0 * math.pi / lengths[axis]) ** 2
            continue
        closed = sum(kind != 'pressure' for kind in faces(axis))
        if closed:
            circulation += (math.pi / (lengths[axis] * (1.0 if closed == 2 else 2.0))) ** 2
    if circulation > 0.0:
        rates.append(circulation)
    return min(rates) if rates else (math.pi / min(window_shape)) ** 2


_LATTICE = 'lattice'   # explicit_step_estimate label of the lattice step
LATTICE_STEP_ITEM = explicit_step_label(_LATTICE)   # its run-time item


def _march_plan(settings_values, mesh, context):
    """Lattice sizes of a time / memory estimate context (spec, physics_spec, parameters): window_shape, dt_lattice [s]
    (relaxation_time on the most viscous fluid), the steady march's first / largest check interval, step limit and
    expected steps (march_steps). None without a fluid with numeric viscosity and density."""
    fluids = fluid_materials(context)
    # a phase field adds the second fluid's kinematic viscosity (dt_lbm follows the larger one)
    kinematic = phase_kinematic(settings_values, context, _kinematic_viscosities(context, fluids), fluids)
    if mesh.kind != TENSOR_MESH or not kinematic:
        return None
    dx = _window_dx(mesh)
    offset = settings_values['relaxation_time'] - 0.5
    window_shape = tuple(max(count, 1) for count in mesh.window_axis_cells[:2])
    face_kinds = _face_kinds(context)
    periodic_axes = tuple(face_kinds[f'{axis}_lo'] == 'periodic' for axis in 'xy')
    first_interval, largest_interval, max_steps = steady_march_steps(
        window_shape, _shear_free_counts(face_kinds), periodic_axes, settings_values['relaxation_time'],
        min(kinematic) / max(kinematic), settings_values['max_steps'])
    # lattice viscosity offset / 3 on the most viscous fluid (dt_lbm); the mean over the fluids: the Rayleigh quotient
    # of a mode spread evenly over them
    mean_lattice_viscosity = offset / 3.0 * (sum(kinematic) / len(kinematic)) / max(kinematic)
    decay_steps = 1.0 / (mean_lattice_viscosity * _slowest_shear_rate(window_shape, face_kinds))
    decay_times = max(math.log(1.0 / min(float(settings_values['tolerance']), 0.5)), 1.0)
    return {'window_shape': window_shape, 'dt_lattice': offset * dx * dx / (3.0 * max(kinematic)),
            'first_interval': first_interval, 'largest_interval': largest_interval, 'max_steps': max_steps,
            'march_steps': march_steps_estimate(decay_steps, decay_times, first_interval, largest_interval,
                                                max_steps)}


# numpy calls of one step of the 2D numpy twins (cells < ~10000: their count sets the cost, not the bytes), counted from
# the code with views, gathers and reductions as one call each: lattice_models._model_step_host and
# lattice_phase._phase_step_host gather per direction (~20), the wall links of 6 directions (~60 each), the moments and
# the four direction pairs (~55 each); rans3d._ke_update_host; phase_field._phase_extend / _derivatives / _advance_host
_MODEL_STEP_NUMPY_CALLS = 920
_PHASE_STEP_NUMPY_CALLS = 960
_PHASE_FIELD_NUMPY_CALLS = 400
KE_UPDATE_NUMPY_CALLS = 560
_TWIN_BYTES_PER_CALL = 8   # per window cell in float32 (double: twice): ~12 of a binary operation, 0 of the views and
                           # wall-link gathers


def numpy_twin_step(context, label, dt_limit, calls, bytes_per_cell, cells, counter):
    """explicit_step_estimate's per-step item for a cpu step made of numpy twins: `calls` numpy calls streaming
    bytes_per_cell of every window cell in all (each at least the host_stream latency)."""
    per_call = HostStream(max(float(bytes_per_cell) * float(cells) / float(calls), 1.0))
    return TimeEstimate((TimeItem(explicit_step_label(label), 'step', 1.0, 'exact', ((float(calls), per_call),),
                                  per_step=True, counter=counter),),
                        dt_limit=float(dt_limit) if dt_limit else math.inf)


def _time_estimate(settings_values, mesh, context):
    """Lattice steps streaming the populations: transient = one per runner step of dt_lbm (the most viscous fluid's
    relaxation time); steady = a march per solve: tau ln(1 / tolerance) of the slowest shear mode (_slowest_shear_rate,
    the mean lattice viscosity of the fluids) on the solver's growing check intervals (solver.march_steps_estimate), +
    one confirming check, at least 3 checks, below the resolved step limit. Counted by the physics' lattice_steps."""
    plan = _march_plan(settings_values, mesh, context)
    if plan is None:
        return TimeEstimate(not_estimated=('no fluid with numeric viscosity and density',))
    counter = ('solvers', context.name, 'counters', 'lattice_steps')
    transient = context.time_dependent and settings_values['time_mode'] == 'transient'
    phase_field = uses_phase_field(settings_values)
    k_epsilon = settings_values.get('turbulence_model', 'none') == 'k_epsilon'

    def step(dt_limit, launches):
        # the model and phase-field steps (solver_models, solver_phase) have no numba twin
        if context.backend == 'cpu' and (phase_field or uses_models(settings_values, context.physics_spec)):
            calls = (_PHASE_STEP_NUMPY_CALLS + _PHASE_FIELD_NUMPY_CALLS if phase_field else
                     _MODEL_STEP_NUMPY_CALLS + (KE_UPDATE_NUMPY_CALLS if k_epsilon else 0))
            real_scale = lattice_real(context.solvers)[1] / FLOAT32_BYTES
            return numpy_twin_step(context, _LATTICE, dt_limit, calls, _TWIN_BYTES_PER_CALL * real_scale * calls,
                                   math.prod(plan['window_shape']), counter)
        return explicit_step_estimate(context, _LATTICE, dt_limit, launches=launches, counter=counter)
    if transient:
        # per runner step: the lattice step (lattice_to_physical fused into it), ring copies, probe samples
        return step(plan['dt_lattice'], 3 + (PHASE_FIELD_LAUNCHES if phase_field else 0) + int(k_epsilon))
    solves, kind, limit = context.static_solves()
    # a march step is one kernel launch (on the gpu fewer: solver.GRAPH_STEPS steps per CUDA graph replay), with
    # k_epsilon two; k_epsilon marches twice (mixing-length start, k-epsilon) and lattice_steps counts both
    marches = solves * (2 if k_epsilon else 1)
    return step(None, 2 if k_epsilon else 1).with_steps(
        marches * float(plan['march_steps']), 'guess', steps_limit=marches * plan['max_steps'],
        measured_by_ticks=False)


def has_porous_medium(physics_spec) -> bool:
    """Whether the physics has an enabled porous_medium feature (laminar_flow, fluid_flow_3d)."""
    return any(feature.enabled and feature.type == 'porous_medium' for feature in physics_spec.features)


def lattice_flow_method(settings_values, context, plan, *, work_label, conformal=False, fields_creates=(),
                        extra_text='', diagram='') -> SolveMethod:
    """SolveMethod of a lattice-Boltzmann flow in the model's study (laminar_flow: FluidPhysics and its model /
    phase-field subclasses; fluid_flow_3d: FluidPhysics3D, a plan of three window axes): a steady march (stationary
    time_mode; repeated in a time_dependent study whenever forces, faces or materials changed; k_epsilon: a
    mixing-length march, then k / eps from its equilibrium and the k-epsilon march, as _march_to_steady) or transient
    lattice steps (k_epsilon: URANS, k / eps sub-steps before each lattice step); the closure, viscosity model, porous
    medium and phase field in the texts and the governing equations (flow_equations). work_label: the lattice step's
    run-time item; fields_creates: the items the fields step makes (2D: the vorticity); extra_text: one more sentence
    of the lattice step."""
    shape = tuple(plan['window_shape'])
    three_d = len(shape) == 3
    directions = N_DIRECTIONS_3D if three_d else N_DIRECTIONS
    porous = has_porous_medium(context.physics_spec)
    model = settings_values.get('turbulence_model', 'none')
    transient = context.spec.study.type == TIME_DEPENDENT_STUDY and settings_values['time_mode'] == 'transient'
    lattice = (f'Every lattice step moves the {directions} populations of each of the {math.prod(shape):,} cells to '
               'its neighbours and relaxes them towards the local flow.'
               + model_method_text(settings_values, porous, transient) + phase_method_text(settings_values)
               + extra_text)
    shown = MethodStep('fields', 'Write the fields back to the mesh',
                       'The lattice velocity and density become the velocity and pressure in SI units on the mesh: '
                       'the result you plot.'
                       + (' In porous cells the velocity is the superficial (Darcy) velocity and the pressure the '
                          'porosity times the pore pressure.' if porous else '')
                       + (' The vorticity is computed when it is first shown.' if fields_creates else ''),
                       creates=tuple(fields_creates), **FIELDS_TEACHING)
    step_teaching = lattice_step_teaching(settings_values, plan)
    k_epsilon = model == 'k_epsilon'
    if transient:
        steps = (
            *((_ke_update_step(transient=True),) if k_epsilon else ()),
            MethodStep('step', 'Advance the flow in lattice steps (lattice Boltzmann)',
                       f"Each study time step is split into lattice steps of {plan['dt_lattice']:.3g} s, set by the "
                       f'relaxation time and the most viscous fluid. {lattice}', terms=('lattice_boltzmann',),
                       work=(work_label,), **step_teaching),
            divergence_check_step(plan, urans=k_epsilon),
            shown)
    else:
        repeat = (' In a time-dependent study the march repeats only when a coupling or a value of t changed the '
                  'forces, faces or materials.' if context.spec.study.type == TIME_DEPENDENT_STUDY else '')
        expected = (f"About {plan['march_steps']:,} steps are expected, at most {plan['max_steps']:,}." if not k_epsilon
                    else f"Each of the two marches is expected to take about {plan['march_steps']:,} steps, at most "
                         f"{plan['max_steps']:,} (both are counted here).")
        start = ()
        if k_epsilon:   # _march_to_steady: mixing-length stage (ke_update mode 0), then initialization and transport
            start = (MethodStep(
                'start', 'Start with the mixing-length model (RANS)',
                'A first march gives each cell the eddy viscosity of the mixing-length model (0.41 times the distance '
                'to the nearest wall) and the wall faces the wall-function shear force, until the flow stops changing '
                '(the check below). Its lattice steps are counted with the march below.', terms=('lattice_boltzmann',),
                **_MIXING_LENGTH_TEACHING),
                _ke_update_step(transient=False))
        steps = (
            *start,
            MethodStep('march', 'March the flow to a steady state (lattice Boltzmann)', f'{lattice} {expected}',
                       terms=('lattice_boltzmann',), work=(work_label,), **step_teaching),
            march_check_step(settings_values, plan, repeat, marches=2 if k_epsilon else 1),
            shown)
    walls = model == 'mixing_length' or (k_epsilon and not transient)
    set_up = (f"The flow lives on the {' x '.join(str(count) for count in shape)} uniform "
              f"{'cubic ' if three_d else ''}cells of the window, {directions} populations per cell. The build marks "
              'the fluid cells and sets the relaxation rates and the lattice time step'
              + (', the distance of every fluid cell to the nearest wall (for the mixing length)' if walls else '')
              + (', the drag coefficients of the porous cells' if porous else '')
              + (', and places walls that cut through cells at their true position' if conformal else '')
              + '; no matrix is built: the flow is stepped, not solved.')
    return SolveMethod(steps, set_up=set_up, diagram=diagram, **flow_equations(settings_values, porous))


def _flow_method(settings_values, context, plan, conformal, vorticity_label) -> SolveMethod:
    """SolveMethod of laminar_flow (lattice_flow_method on the D2Q9 lattice)."""
    return lattice_flow_method(settings_values, context, plan, work_label=LATTICE_STEP_ITEM, conformal=conformal,
                               fields_creates=(vorticity_label,), diagram='lbm_d2q9')


def model_method_text(settings_values, porous, transient) -> str:
    """Sentences of the lattice step for a turbulence closure (LES, mixing length; k_epsilon: its own steps), a
    viscosity model and a porous medium (solver_models / solver3d local relaxation, POROUS step); '' for plain flow."""
    model = settings_values.get('turbulence_model', 'none')
    viscosity = settings_values.get('viscosity_model', 'newtonian')
    text = ''
    if model == 'les_smagorinsky':
        text += (' Each cell relaxes at its own rate: the molecular plus an eddy viscosity from its strain rate '
                 '(Smagorinsky, filter width one cell)'
                 + (', which drains the energy of the eddies smaller than the cells.' if transient else
                    '; a steady march resolves no eddies: it gives the steady flow of this strain-dependent '
                    'viscosity.'))
    elif model == 'mixing_length':
        text += (' Each cell relaxes at its own rate: the molecular plus an eddy viscosity from its strain rate and '
                 'the mixing length (0.41 times the distance to the nearest wall'
                 + (', capped by the largest mixing length' if settings_values.get('mixing_length_max', 0.0) else '')
                 + '): the time-averaged flow of the turbulence (RANS).')
    elif model == 'k_epsilon':
        text += (' Each cell relaxes with the molecular viscosity plus the eddy viscosity of the turbulence update, '
                 'and the wall-function force acts next to the wall faces.')
    if viscosity != 'newtonian':
        law = viscosity.replace('_', ' ')
        text += (f' Each cell relaxes at its own rate: the viscosity follows its shear rate ({law}), from two passes '
                 "per step that start at the previous step's viscosity.")
    if porous:
        text += (' In porous cells the step solves the drag of the porous material (Darcy and Forchheimer) for the '
                 'new velocity directly, so any permeability stays stable.')
    return text


def _ke_update_step(transient) -> MethodStep:
    """The k / eps update before each lattice step (rans3d.ke_update; laminar_flow: on a one-cell-deep box): steady =
    initialization from the mixing-length march and pseudo-time transport (modes 2, 1), transient = URANS sub-steps
    in physical time (mode 3)."""
    if transient:
        text = ('k and epsilon start from the initial turbulence feature. Before each lattice step they advance by the '
                'same time in one or more sub-steps (more when the eddy diffusivity grows: recounted at every check), '
                'moved with the flow, diffused, produced and dissipated; this gives each cell its eddy viscosity and '
                'the wall faces their wall-function shear force (the lattice treats those walls as slip). Priced with '
                'the lattice steps.')
    else:
        text = ('k and epsilon start from the local equilibrium of the first march. Before each lattice step of the '
                'second march they are moved with the flow, diffused, produced and dissipated, each cell with its own '
                'pseudo time step (only the steady state counts); this gives each cell its eddy viscosity and the '
                'wall faces their wall-function shear force (the lattice treats those walls as slip). Priced with the '
                'lattice steps.')
    return MethodStep('turbulence', 'Update the turbulence before each lattice step (k-epsilon'
                      + (', URANS)' if transient else ')'), text, **_K_EPSILON_TEACHING)


def divergence_check_step(plan, urans=False) -> MethodStep:
    """The velocity check of transient lattice steps (every plan['first_interval'] steps; URANS: the sub-step count)."""
    return MethodStep(
        'check', 'Check the flow for divergence',
        f"Every {plan['first_interval']:,} lattice steps the velocity is checked: the run stops on NaN values or a "
        'speed too close to the lattice sound speed.'
        + (' The check also recounts the k-epsilon sub-steps from the largest eddy diffusivity since the last one.'
           if urans else ''),
        equation=(r'\mathrm{Ma} = \sqrt{3} \, \left| \mathbf{u}_{\text{lat}} \right|_{\mathrm{max}} < '
                  f'{MACH_LIMIT:g}'),
        symbols=((r'\mathrm{Ma}', 'lattice Mach number: the fastest flow over the lattice sound speed '
                                 f'(warned above {MACH_WARNING:g}: the error grows as Ma squared)'),
                 (r'\mathbf{u}_{\text{lat}}', 'velocity in lattice units (cells per lattice step)')))


def march_check_step(settings_values, plan, repeat='', marches=1) -> MethodStep:
    """The convergence check of a steady march (solver._march_to_steady's rule; marches 2: k_epsilon's two)."""
    return MethodStep(
        'check', 'Check whether the flow still changes',
        f"Every {plan['first_interval']:,} steps"
        + (f" (later up to {plan['largest_interval']:,})" if plan['largest_interval'] > plan['first_interval'] else '')
        + ' the velocity is compared with the last check. ' + ('Each march' if marches > 1 else 'The march')
        + f" stops when the remaining change is below {float(settings_values['tolerance']):g} of the peak speed on two "
        'checks in a row.' + repeat,
        equation=(r'\Delta_{k} &= \left| \mathbf{u}^{\left( k \right)} - \mathbf{u}^{\left( k-1 \right)} '
                  r'\right|_{\mathrm{max}}, \quad q = \frac{\Delta_{k}}{\Delta_{k-1}} \\ \Delta_{k} \frac{q}{1 - q} '
                  r'&\le ' + _tex_number(float(settings_values['tolerance'])) + r' \left| \mathbf{u} '
                  r'\right|_{\mathrm{max}}'),
        symbols=((r'\mathbf{u}^{\left( k \right)}', 'velocity at check k'),
                 (r'\Delta_{k}', 'largest change of a velocity component since the last check'),
                 ('q', 'how much the change shrinks per check (the slowest decay); corrected when the check interval '
                       'doubles'),
                 (r'\Delta_{k} \frac{q}{1 - q}', 'the change still to come: the sum of q, q^2, ... times the last '
                                                'change')))


# ---- teaching fields of the solve flow (core.solve_method TeX subset): the flow the lattice recovers at low Mach
# number (with the flow models: definition_models, solver3d, rans3d, phase_field3d headers), and the lattice step of
# lattice.py / lattice3d.py (D2Q9 / D3Q19, TRT with the magic 3/16, He-Luo equilibrium, Guo forcing) ----
_STRAIN_SYMBOL = ('S', 'local strain rate, the square root of 2 S_ij S_ij (S_ij: the symmetric velocity gradient)')
_MOMENTUM_SYMBOLS = (
    (r'\mathbf{u}', 'flow velocity'), ('p', 'pressure'), (r'\rho', 'density'),
    (r'\mu', 'dynamic viscosity (kinematic viscosity nu times rho); it may change from cell to cell'),
    (r'\nabla \mathbf{u}^{T}', 'the transposed velocity gradient: with one viscosity everywhere it drops out (its '
                               'divergence is the gradient of div u = 0), between two fluids or where the viscosity '
                               'varies it carries the shear across'),
    (r'\mathbf{f}', 'body force per volume. The lattice recovers these equations up to errors of order Ma^2 (Ma: the '
                    'flow speed over the lattice sound speed): nearly incompressible flow'))
_TURBULENCE_EQUATIONS = {
    'les_smagorinsky': (r'\nu_{t} &= \left( C_{s} \Delta x \right)^{2} S',
                        ((r'C_{s}', 'Smagorinsky constant (setting)'),
                         (r'\Delta x', 'cell size: the filter width of the large-eddy simulation'))),
    'mixing_length': (r'\nu_{t} &= l^{2} S, \quad l = \mathrm{min}\left( \kappa d, l_{\mathrm{max}} \right)',
                      ((r'l, \kappa', 'mixing length and the von Karman constant 0.41'),
                       ('d', 'distance to the nearest no-slip surface (wall faces and solids)'),
                       (r'l_{\mathrm{max}}', 'largest mixing length (setting; 0: no cap)'))),
    'k_epsilon': (r'\nu_{t} &= C_{\mu} \frac{k^{2}}{\varepsilon}',
                  ((r'k, \varepsilon', 'turbulent kinetic energy and its dissipation rate (next steps)'),
                   (r'C_{\mu}', f'model constant {C_MU:g}'))),
}
_VISCOSITY_EQUATIONS = {
    'power_law': (r'\mu\left( S \right) &= \mathrm{min}\left( K_{c} S^{n-1}, \mu_{0} \right)',
                  ((r'K_{c}, n', 'consistency index and flow index (settings)'),
                   (r'\mu_{0}', 'the material viscosity: the largest value'))),
    'carreau': (r'\mu\left( S \right) &= \mu_{\infty} + \left( \mu_{0} - \mu_{\infty} \right) \left( 1 + \lambda^{2} '
                r'S^{2} \right)^{\left( n - 1 \right) / 2}',
                ((r'\mu_{0}, \mu_{\infty}', 'the material viscosity (at rest) and the high-shear viscosity'),
                 (r'\lambda, n', 'Carreau time constant and flow index (settings)'))),
    'bingham': (r'\mu\left( S \right) &= \mu_{0} + \tau_{y} \frac{1 - e^{-m S}}{S}',
                ((r'\mu_{0}', 'the material viscosity: the plastic viscosity above the yield stress'),
                 (r'\tau_{y}, m', 'yield stress and regularisation time (settings; Papanastasiou)'))),
}
_POROUS_SYMBOLS = (
    (r'\varepsilon_{p}', 'porosity: the open fraction of a porous cell (1 outside porous media)'),
    ('K', 'permeability of the porous medium (one per axis when anisotropic; infinite outside porous media)'),
    (r'c_{F}', 'Forchheimer coefficient of the inertial drag (with the geometric mean of the axis permeabilities)'),
    (r'\mathbf{u}', 'flow velocity; in porous cells the superficial (Darcy) velocity'))
_PHASE_EQUATIONS = (
    r'\frac{\partial \phi}{\partial t} + \nabla \cdot \left( \phi \mathbf{u} \right) &= \nabla \cdot \left[ M \left( '
    r'\nabla \phi - \frac{4}{W} \phi \left( 1 - \phi \right) \frac{\nabla \phi}{\left| \nabla \phi \right|} \right) '
    r'\right] \\ \mu_{\phi} &= \frac{48 \sigma}{W} \phi \left( \phi - 1 \right) \left( \phi - \frac{1}{2} \right) - '
    r'\frac{3 \sigma W}{2} \nabla^{2} \phi \\ \rho &= \phi \rho_{1} + \left( 1 - \phi \right) \rho_{2}, \quad \mu = '
    r'\phi \mu_{1} + \left( 1 - \phi \right) \mu_{2}')
_PHASE_SYMBOLS = (
    (r'\phi', 'phase: 1 in the first fluid (the material), 0 in the second, a smooth step across the interface'),
    ('M, W', 'phase mobility and interface width (settings)'),
    (r'\sigma', 'surface tension'),
    (r'\mu_{\phi}', 'chemical potential: mu_phi grad phi is the surface-tension force'),
    (r'\rho_{1}, \rho_{2}, \mu_{1}, \mu_{2}', 'density and viscosity of the two fluids'),
    (r'\mathbf{g}', 'gravity (settings)'))


def flow_equations(settings_values, porous) -> dict:
    """SolveMethod teaching fields (equation, symbols) of the equations a laminar_flow / fluid_flow_3d model solves:
    incompressible Navier-Stokes with the eddy viscosity nu_t of a turbulence closure, the viscosity law mu(S) of a
    viscosity model, the Guo-Zhao porous medium (porous) or the conservative Allen-Cahn phase field of two fluids."""
    model = settings_values.get('turbulence_model', 'none')
    viscosity = settings_values.get('viscosity_model', 'newtonian')
    phase = settings_values.get('multiphase', 'none') == 'phase_field'
    if model not in TURBULENCE_MODELS or viscosity not in VISCOSITY_MODELS:
        raise ValueError(f'unknown turbulence_model {model!r} or viscosity_model {viscosity!r}')
    mu = (r'\left( \mu + \rho \nu_{t} \right)' if model != 'none'
          else r'\mu\left( S \right)' if viscosity != 'newtonian' else r'\mu')
    stress = (r'\nabla \cdot \left[ ' + mu + r' \left( \nabla \mathbf{u} + \nabla \mathbf{u}^{T} \right) \right]')
    if porous:
        momentum = (r'\rho \left( \frac{\partial \mathbf{u}}{\partial t} + \mathbf{u} \cdot \nabla \frac{\mathbf{u}}'
                    r'{\varepsilon_{p}} \right) &= -\nabla \left( \varepsilon_{p} p \right) + ' + stress
                    + r' - \frac{\varepsilon_{p} \mu}{K} \mathbf{u} - \frac{\varepsilon_{p} c_{F} \rho}{\sqrt{K}} '
                      r'\left| \mathbf{u} \right| \mathbf{u} + \varepsilon_{p} \mathbf{f}')
    else:
        momentum = (r'\rho \left( \frac{\partial \mathbf{u}}{\partial t} + \mathbf{u} \cdot \nabla \mathbf{u} \right) '
                    r'&= -\nabla p + ' + stress + r' + \mathbf{f}'
                    + (r' + \mu_{\phi} \nabla \phi + \rho \mathbf{g}' if phase else ''))
    rows = [r'\nabla \cdot \mathbf{u} &= 0', momentum]
    symbols = list(_MOMENTUM_SYMBOLS)
    if porous:
        symbols = [pair for pair in symbols if pair[0] != r'\mathbf{u}'] + list(_POROUS_SYMBOLS)
    if model != 'none':
        row, extra = _TURBULENCE_EQUATIONS[model]
        rows.append(row)
        symbols += [(r'\nu_{t}', 'eddy viscosity of the turbulence model, added to the molecular one in each cell'
                                 + ('' if model == 'les_smagorinsky' else
                                    '; u and p are then the time-averaged flow (RANS)')),
                    *extra, *((_STRAIN_SYMBOL,) if model != 'k_epsilon' else ())]
    if viscosity != 'newtonian':
        row, extra = _VISCOSITY_EQUATIONS[viscosity]
        rows.append(row)
        symbols += [*extra, _STRAIN_SYMBOL]
    if phase:
        rows.append(_PHASE_EQUATIONS)
        symbols += list(_PHASE_SYMBOLS)
    return dict(equation=r' \\ '.join(rows), symbols=tuple(symbols))


_MIXING_LENGTH_TEACHING = dict(equation=_TURBULENCE_EQUATIONS['mixing_length'][0].replace('&', ''),
                               symbols=((r'\nu_{t}', 'eddy viscosity of the first march'),
                                        *_TURBULENCE_EQUATIONS['mixing_length'][1], _STRAIN_SYMBOL))
_K_EPSILON_TEACHING = dict(
    equation=(r'\frac{\partial k}{\partial t} + \mathbf{u} \cdot \nabla k &= \nabla \cdot \left[ \left( \nu + '
              r'\frac{\nu_{t}}{\sigma_{k}} \right) \nabla k \right] + P_{k} - \varepsilon \\ \frac{\partial '
              r'\varepsilon}{\partial t} + \mathbf{u} \cdot \nabla \varepsilon &= \nabla \cdot \left[ \left( \nu + '
              r'\frac{\nu_{t}}{\sigma_{\varepsilon}} \right) \nabla \varepsilon \right] + \frac{\varepsilon}{k} '
              r'\left( C_{1} P_{k} - C_{2} \varepsilon \right) \\ P_{k} &= \mathrm{min}\left( \nu_{t} S^{2}, '
              + f'{PRODUCTION_LIMIT:g}' + r' \varepsilon \right), \quad \nu_{t} = C_{\mu} \frac{k^{2}}{\varepsilon}'),
    symbols=((r'k, \varepsilon', 'turbulent kinetic energy and its dissipation rate'),
             (r'\mathbf{u}', 'flow velocity (time-averaged)'),
             (r'\nu, \nu_{t}', 'molecular and eddy kinematic viscosity'),
             (r'P_{k}', 'production of turbulence by the mean shear (limited in stagnation regions)'), _STRAIN_SYMBOL,
             (r'C_{\mu}, C_{1}, C_{2}, \sigma_{k}, \sigma_{\varepsilon}',
              f'standard model constants {C_MU:g}, {C_EPS1:g}, {C_EPS2:g}, {SIGMA_K:g}, {SIGMA_EPS:g}. Next to wall '
              'faces the log law of the wall sets k, epsilon and the wall shear force from the velocity of the first '
              'cell (wall functions)')))
FIELDS_TEACHING = dict(
    equation=(r'\mathbf{u} &= \frac{\Delta x}{\Delta t} \left( \sum_{q} \mathbf{c}_{q} g_{q} + \frac{1}{2} \mathbf{F} '
              r'\right), \quad p = \frac{\delta \rho}{3} \, \rho \left( \frac{\Delta x}{\Delta t} \right)^{2}, \quad '
              r'\delta \rho = \sum_{q} g_{q}'),
    symbols=((r'g_{q}, \mathbf{c}_{q}', 'stored population (f_q - w_q) and lattice direction q'),
             (r'\mathbf{F}', 'body force in lattice units'),
             (r'\delta \rho', 'lattice density minus 1: the pressure deviation'),
             (r'\frac{\Delta x}{\Delta t}', 'cell size over lattice step: one lattice velocity unit in m/s')))


def _tex_number(value) -> str:
    """`value` in the TeX subset: plain between 1e-3 and 1e4, else mantissa times a power of ten (1e-06 -> 10^{-6})."""
    if value == 0.0 or 1e-3 <= abs(value) < 1e4:
        return f'{value:g}'
    mantissa, exponent = f'{value:.3g}'.split('e') if 'e' in f'{value:.3g}' else (f'{value:.3g}', '0')
    power = rf'10^{{{int(exponent)}}}'
    return power if float(mantissa) == 1.0 else rf'{mantissa} \times {power}'


def lattice_step_teaching(settings_values, plan) -> dict:
    """Teaching fields of the lattice step (lattice.py lbm_trt_step_host; 3D plan: lattice3d's D3Q19 step): stream and
    collide on the shifted populations g = f - w, the He-Luo equilibrium, TRT relaxation (with an eddy viscosity per
    cell under a turbulence closure) and Guo forcing split into even and odd parts."""
    tau = float(settings_values['relaxation_time'])
    three_d = len(plan['window_shape']) == 3
    turbulent = settings_values.get('turbulence_model', 'none') != 'none'
    local = turbulent or settings_values.get('viscosity_model', 'newtonian') != 'newtonian'
    nu = r'\left( \nu + \nu_{t} \right)' if turbulent else r'\nu'
    if three_d:
        directions = (N_DIRECTIONS_3D, 'rest, 6 neighbours along the axes, 12 diagonals in the axis planes',
                      '1/3 at rest, 1/18 along the axes, 1/36 on the diagonals')
    else:
        directions = (N_DIRECTIONS, 'rest, 4 neighbours, 4 diagonals',
                      '4/9 at rest, 1/9 along the axes, 1/36 on the diagonals')
    return dict(
        equation=(r'g_{q}\left( \mathbf{x} + \mathbf{c}_{q} \Delta t, t + \Delta t \right) &= g_{q} - \omega^{+} '
                  r'\left( g_{q}^{+} - g_{q}^{\mathrm{eq}+} \right) - \omega^{-} \left( g_{q}^{-} - '
                  r'g_{q}^{\mathrm{eq}-} \right) + \left( 1 - \frac{\omega^{+}}{2} \right) S_{q}^{+} + \left( 1 - '
                  r'\frac{\omega^{-}}{2} \right) S_{q}^{-} \\ g_{q}^{\mathrm{eq}} &= w_{q} \left( \delta \rho + 3 \, '
                  r'\mathbf{c}_{q} \cdot \mathbf{u} + \frac{9}{2} \left( \mathbf{c}_{q} \cdot \mathbf{u} \right)^{2} - '
                  r'\frac{3}{2} \mathbf{u} \cdot \mathbf{u} \right) \\ S_{q} &= w_{q} \left( 3 \, \mathbf{c}_{q} '
                  r'\cdot \mathbf{F} + 9 \left( \mathbf{c}_{q} \cdot \mathbf{u} \right) \left( \mathbf{c}_{q} \cdot '
                  r'\mathbf{F} \right) - 3 \, \mathbf{u} \cdot \mathbf{F} \right) \\ \tau^{+} &= \frac{1}{2} + '
                  r'\frac{3 ' + nu + r' \Delta t}{\Delta x^{2}}, \quad \left( \tau^{+} - \frac{1}{2} \right) \left( '
                  r'\tau^{-} - \frac{1}{2} \right) = \frac{3}{16}, \quad \omega^{\pm} = \frac{1}{\tau^{\pm}}'),
        symbols=((r'g_{q}', f'population q minus its rest weight (f_q - w_q: small numbers, small rounding): the '
                            f'share of the fluid in a cell moving along direction q ({directions[0]} per cell)'),
                 (r'\mathbf{c}_{q}', f'direction q: {directions[1]} (one cell per lattice step)'),
                 (r'w_{q}', f'weight of direction q: {directions[2]}'),
                 (r'g_{q}^{\pm}, S_{q}^{\pm}', 'even and odd part: (value of q +- that of the opposite direction) / 2'),
                 (r'\delta \rho, \mathbf{u}', 'density deviation and velocity of the cell (see the last step)'),
                 (r'S_{q}', 'body force term (Guo forcing)'), (r'\mathbf{F}', 'body force in lattice units'),
                 (r'\tau^{+}', f'relaxation time of the most viscous fluid: {tau:g} (the setting); it fixes the '
                               f"lattice step, {plan['dt_lattice']:.3g} s"
                               + ('; each cell then relaxes at the rate of its own viscosity' if local else '')),
                 (r'\tau^{-}', 'second relaxation time: the 3/16 rule puts no-slip walls exactly halfway between '
                               'cells'),
                 (r'\nu', 'kinematic viscosity' + (' of the cell, from its shear rate (viscosity model)'
                                                   if local and not turbulent else '')),
                 *(((r'\nu_{t}', 'eddy viscosity of the cell (turbulence model)'),) if turbulent else ()),
                 (r'\Delta x, \Delta t', 'cell size and lattice step')),
        diagram='' if three_d else 'lbm_d2q9')


def _memory_estimate(settings_values, mesh, context):
    """Full-grid SI fields (8 x float32; the 2 applied force arrays in the lattice dtype, lattice_real) plus the
    window lattice in that dtype: 2 x 9 populations (half_storage: float16), lattice macros and mass density (4),
    fluid mask, as FluidPhysics.prepare keeps them: the saved velocity of the steady march (stationary only),
    per-cell relaxation rates (cpu, or fluids of several / unknown kinematic viscosities: the gpu reads 1-element
    rates of one) and lattice forces (cpu, or a body_force feature / a coupling into the flow; a steady force uniform
    on the fluid frees them after its refresh): kept on the cpu (prepare), run items on the gpu (the first step's
    _prepare_lattice allocates them); the Bouzidi wall-row table (conformal boundaries; its (rows, 8) fractions, wall
    cells only, not counted); refresh temporaries (_REFRESH_TEMPORARY_FLOATS lattice values: the float64 kinematic
    viscosity rebuilt in place, never kept, or the per-direction equilibrium of a dt change) in the build (finalize's
    refresh) and in the run (a materials change, a new lattice dt: the dt rescale); the vorticity buffer of the first
    request (run)."""
    window_cells = window_cell_count(mesh)
    half = resolved_stepper_precision(context.solvers) == 'half_storage'
    real_name, real_bytes = real = lattice_real(context.solvers)
    population_bytes = 2 if half else real_bytes
    conformal = getattr(context.spec.solver_defaults, 'conformal_boundaries', False) is True
    host = solver_backend(context.spec) == 'cpu'
    stationary = not (context.spec.study.type == TIME_DEPENDENT_STUDY and settings_values['time_mode'] == 'transient')
    fluids = fluid_materials(context)
    kinematic = _kinematic_viscosities(context, fluids)
    phase_field = uses_phase_field(settings_values)   # the phase step computes its rates per cell (none kept)
    per_cell_rates = not phase_field and (host or len(kinematic) < len(fluids) or len(set(kinematic)) > 1)
    physics_spec = context.physics_spec
    forced = host or any(feature.enabled and feature.type == 'body_force' for feature in physics_spec.features) or any(
        coupling.enabled and coupling.target == physics_spec.name for coupling in context.spec.couplings)
    counts = '8 x float32' if real_bytes == FLOAT32_BYTES else f'6 x float32, 2 x {real_name}'
    fields = MemoryEstimate.from_items(((f'fields u, u_abs, pressure, body forces ({counts})',
                                         (6 * FLOAT32_BYTES + 2 * real_bytes) * int(mesh.n_cells)),))
    pair_bytes = 2 * real_bytes * window_cells
    cell_arrays = ((f'per-cell relaxation rates (2 x {real_name})', pair_bytes if per_cell_rates else 0),
                   (f'per-cell lattice forces (2 x {real_name})', pair_bytes if forced else 0))
    refresh_bytes = _REFRESH_TEMPORARY_FLOATS * real_bytes * window_cells
    vorticity_item = ('vorticity (float32)', FLOAT32_BYTES * window_cells)
    plan = _march_plan(settings_values, mesh, context)
    lattice = MemoryEstimate.from_items(
        ((f"populations (2 x {N_DIRECTIONS} x {'float16' if half else real_name})",
          2 * N_DIRECTIONS * population_bytes * window_cells),
         (f'lattice macros, mass density (4 x {real_name} + bool)', (4 * real_bytes + BOOL_BYTES) * window_cells),
         (f'saved velocity of the steady march (2 x {real_name})', 2 * real_bytes * window_cells if stationary else 0),
         *(cell_arrays if host else ()),
         ('Bouzidi wall rows (int32)', 4 * window_cells if conformal else 0),
         *phase_memory_items(settings_values, window_cells, real),
         *((label, int(bytes_per_cell * window_cells))
           for label, bytes_per_cell in model_memory_items(settings_values, physics_spec, real))),
        build_extra=refresh_bytes,
        run_items=(vorticity_item, *(() if host else cell_arrays)),
        transient_items=(('fluid lattice refresh',
                          f'lattice refresh temporaries ({_REFRESH_TEMPORARY_FLOATS} x {real_name})', refresh_bytes),),
        methods=() if plan is None else (_flow_method(settings_values, context, plan, conformal, vorticity_item[0]),))
    return combine((fields, lattice))


# ---- type ----
_TIME_VALUE_TEXT = ' Stationary flow re-marches to a steady state after each change in t.'


def _velocity_param(name, label, default, help_text, tip):
    return Param(name, 'float', default, label=label, unit='m/s', field_dependent=True, time_dependent=True,
                 help=help_text + _TIME_VALUE_TEXT, tip=tip)


_FACE_ONLY = dict(allow_interior=False, requires_uniform_mesh=True)
_FEATURES = (
    FeatureType('wall', 'Wall', 'boundary_condition', 'boundary', **_FACE_ONLY,
                params=(_velocity_param('tangential_velocity', 'Wall velocity', 0.0,
                                        'Along the wall: +x on y_lo / y_hi, +y on x_lo / x_hi (a lid-driven cavity); '
                                        'x, y at the centres of the face cells.',
                                        'Speed of the wall moving along itself; 0 for a fixed wall.'),),
                summary='No-slip wall on the selected domain edges, fixed or sliding along itself. Edges without a '
                        'flow condition are fixed walls.',
                description='No-slip halfway bounce-back (the wall sits on the face), moving along itself at '
                            'tangential_velocity. Two boundary features on one face are '
                            'refused.',
                apply=_apply_wall),
    FeatureType('slip_wall', 'Slip wall (symmetry)', 'boundary_condition', 'boundary', **_FACE_ONLY,
                summary='Wall without friction on the selected domain edges: no flow through it, free flow along it. '
                        'Use it on a symmetry line.',
                description='Free slip (specular reflection of the populations): zero normal velocity and shear '
                            'stress, a symmetry line of the flow, but no model mirror plane (results do not unfold, '
                            'integrals do not double): the symmetry feature is the same face as one.',
                apply=_apply_slip),
    FeatureType(_SYMMETRY_FEATURE, 'Symmetry', 'boundary_condition', 'boundary', **_FACE_ONLY,
                summary='Makes the selected domain edges mirror planes, so only half (or a quarter) of a flow that '
                        'is the same on both sides of them needs to be drawn.',
                description='Even mirror plane on outer faces (x_lo ... y_hi): the free-slip face of slip_wall '
                            '(specular reflection of the lattice populations, the exact mirror of the lattice: zero '
                            'normal velocity, zero shear stress) that also becomes a model mirror plane '
                            '(core.mirror): fields unfold across it (the velocity along the plane and the pressure '
                            'even, the velocity normal to it and the vorticity odd; Unfold mirror planes, '
                            'Results.field(unfold=True)), field derived values reaching it add the signed image (the '
                            'unfolded structure: even fields integrate x 2, e.g. the flow rate of a half channel, odd '
                            'ones to 0; max / min include the image). '
                            "A parabolic velocity inlet reaching the plane takes the unfolded run's shape (the half "
                            'parabola, as beside a slip_wall). Solid objects may touch the plane (their mirror links '
                            'are halfway bounce-back, also with conformal_boundaries). Warnings: a body force '
                            'component normal to the plane (gravity, a coupled buoyancy: its image is the opposite '
                            'force). Errors: another flow face feature on the same face (also a periodic pair through '
                            'it), a polar / spherical domain, another physics with mirror bc settings (EM) that does '
                            'not set the face symmetric / antisymmetric, parity_sectors (laminar flow has no odd '
                            'mirror feature). A coupled heat physics must be insulated on the plane (heat validation '
                            'warns); fluid_heat_convection carries nothing through it.',
                apply=_apply_slip, validate=_validate_symmetry),
    FeatureType('inlet_velocity', 'Velocity inlet', 'boundary_condition', 'boundary', **_FACE_ONLY,
                params=(_velocity_param('velocity', 'Inflow velocity', 1e-3,
                                        "Normal velocity into the domain (< 0 outflow); with profile 'parabolic' the "
                                        'mean over each run of fluid cells along the face; x, y at the centres of the '
                                        'face cells. Typical microfluidics 1e-4 - 1e-2.',
                                        "Speed of the flow entering through the edge; with a parabolic profile its "
                                        'average.'),
                        Param('profile', 'choice', 'uniform', label='Profile', choices=('uniform', 'parabolic'),
                              choice_labels=(('uniform', 'Uniform'), ('parabolic', 'Parabolic (fully developed)')),
                              help='uniform: the value per cell; parabolic: the value times the discrete Poiseuille '
                                   'shape s (w - s) of each run of fluid cells along the face, mean 1 (peak 1.5 x the '
                                   'value); a run ending on a slip_wall / symmetry face takes the half parabola s (2 w '
                                   '- s) of its mirror image.',
                              tip='Uniform: the same speed across the edge. Parabolic: the fully developed profile of '
                                  'a channel, zero at its walls.')),
                summary='Flow entering through the selected domain edges at a given speed.',
                description='Moving-wall bounce-back with the face-normal velocity (solid cells along the face stay '
                            'solid). Combine with a pressure face elsewhere (validation warns: without one inflow and '
                            'outflow must balance exactly).',
                apply=_apply_inlet),
    FeatureType('pressure', 'Pressure', 'boundary_condition', 'boundary', **_FACE_ONLY,
                params=(Param('pressure', 'float', 0.0, label='Pressure', unit='Pa', field_dependent=True,
                              time_dependent=True,
                              help='Gauge pressure (0 at an open outlet); x, y at the centres of the face cells.'
                                   + _TIME_VALUE_TEXT,
                              tip='Pressure on the edge, relative to the surroundings; 0 for an open outlet.'),),
                summary='Inlet or outlet at a given pressure on the selected domain edges; flow follows the pressure '
                        'difference.',
                description='Anti-bounce-back with the boundary cell velocity: an open inlet or outlet. A model '
                            'without a pressure face keeps a zero mean pressure.',
                apply=_apply_pressure),
    FeatureType('periodic', 'Periodic pair', 'boundary_condition', 'boundary', min_entities=2, max_entities=2,
                **_FACE_ONLY,
                summary='Connects two opposite domain edges: flow leaving one re-enters through the other, as in an '
                        'infinitely long channel.',
                description="Both faces of one axis (['x_lo', 'x_hi'] or ['y_lo', 'y_hi']); the lattice wraps "
                            'around. Drive such a channel with a body_force. Only the flow is periodic (other physics '
                            'keep their own face conditions).',
                apply=_apply_periodic, validate=_validate_periodic),
    FeatureType('body_force', 'Body force', 'domain_condition', 'domain',
                params=(Param('f_x', 'float', 0.0, label='Body force x', unit='N/m^3', field_dependent=True,
                              time_dependent=True,
                              help='Guo forcing; a periodic channel pressure gradient dp/dx is f_x = -dp/dx (an '
                                   'oscillating one, e.g. F cos(omega t), gives Womersley flow).' + _TIME_VALUE_TEXT,
                              tip='Force per volume along x pushing the fluid, for example a pressure gradient.'),
                        Param('f_y', 'float', 0.0, label='Body force y', unit='N/m^3', field_dependent=True,
                              time_dependent=True,
                              help='E.g. gravity -rho g = -9.79e3 for water (a hydrostatic pressure gradient builds up '
                                   'against it).' + _TIME_VALUE_TEXT,
                              tip='Force per volume along y, for example gravity.')),
                summary='Pushes the fluid in the selected domains with a force per volume, such as gravity or a '
                        'pressure gradient.',
                description='Force density on the selected cells (several add; solid cells ignore it), held in the '
                            'solver state body_force_x_ext / _y_ext, separate from the coupled slots body_force_x / _y '
                            '(output fields). The same feature as the solid_mechanics body_force.',
                apply=_apply_body_force),
    FeatureType('initial_velocity', 'Initial values', 'domain_condition', 'domain',
                params=(Param('u_x', 'float', 0.0, label='Initial velocity x', unit='m/s', field_dependent=True,
                              help='At the cell centres, e.g. the Taylor-Green vortex U sin(k x) cos(k y).',
                              tip='Flow velocity along x at the start.'),
                        Param('u_y', 'float', 0.0, label='Initial velocity y', unit='m/s', field_dependent=True,
                              help='At the cell centres.',
                              tip='Flow velocity along y at the start.'),
                        Param('pressure', 'float', 0.0, label='Initial pressure', unit='Pa', field_dependent=True,
                              help='Gauge pressure; 0 is fine for slow flow (an inconsistent start only launches weak '
                                   'sound waves that the viscosity damps).',
                              tip='Pressure at the start, relative to the surroundings.')),
                summary='Starting flow (velocity and pressure) of the selected domains for transient flow.',
                description='Transient flow: the populations of the selected fluid cells start at the equilibrium of '
                            '(u_x, u_y, pressure) instead of rest (a later feature wins its cells; solid cells stay at '
                            'rest). Keep the velocity divergence free: a divergent start relaxes through sound waves. '
                            'Stationary flow only starts its first steady march from it.',
                apply=_apply_initial_velocity, memory_estimate=_initial_velocity_memory,
                memory_estimate_context=True),
    POROUS_FEATURE_2D,
    FeatureType('flow_probe', 'Flow probe', 'probe', 'point', object_kinds=('point',), max_entities=1,
                result_kind='timeseries',
                params=(Param('component', 'choice', 'u_abs', label='Quantity', choices=tuple(PROBE_QUANTITIES),
                              choice_labels=(('u_abs', 'Flow speed'), ('u_x', 'Velocity x'), ('u_y', 'Velocity y'),
                                             ('pressure', 'Pressure')),
                              help='u_abs = |u|, u_x, u_y [m/s] or pressure [Pa].',
                              tip='Which flow quantity is recorded.'),),
                summary='Records the flow speed, a velocity component or the pressure at a point.',
                description='The cell containing the point: stationary flow once per steady solve and every '
                            'stationary iteration (t = 0); transient flow after every runner step, at its end time.',
                apply=_apply_flow_probe, result=_flow_probe_result, validate=validate_points_inside),
)

_FIELD_INFOS = tuple(FluidRenderer.field_infos.values())
_STATE_FIELDS = tuple(FluidRenderer.field_infos[name] for name in ('u_x', 'u_y', 'u_abs', 'pressure'))

LAMINAR_FLOW = PhysicsType(
    name=FLUID_TYPE_NAME,
    label='Laminar Flow (2D)',
    default_instance_name='fluid',
    family='',
    group='fluid',
    summary='Slow, smooth flow of liquids and gases through channels and around obstacles, driven by inlets, '
            'pressures or forces. Materials without viscosity are solid walls.',
    description='2D incompressible laminar flow per unit z length: D2Q9 lattice Boltzmann (TRT collision with the magic '
                'parameter 3/16, He-Luo incompressible equilibrium, Guo forcing) on the window, which needs a uniform '
                'mesh of square cells (no PML; outputs edge-extended into an EM PML ring). Solid cells (no viscosity) '
                'are no-slip halfway bounce-back walls (solver_defaults.conformal_boundaries: interpolated Bouzidi '
                'bounce-back at the drawn wall position); unreferenced outer faces are fixed no-slip walls, symmetry '
                'faces free-slip model mirror planes (a drawn half). On a mirror plane of another physics (EM bc '
                'symmetric / antisymmetric, a heat symmetry face) the flow face must be free slip (validation warns; '
                'a periodic pair there is an error). Steady flow is exact for Poiseuille channels, second-order '
                'otherwise; valid at lattice Mach < 0.2 and laminar Reynolds numbers. A steady solve needs ~ L^2 '
                'lattice steps (L = longest window axis in cells; a 500-cell axis ~1e6), each one GPU kernel (cpu '
                'backend: the numba twin when installed, else the far slower numpy twin; half_storage GPU only). '
                'The lattice runs in float32 or float64 (explicit_kernels precision); the outputs are float32. '
                'pressure is gauge pressure. Heat: fluid_heat_convection (a lagged source into heat) or '
                'fluid_heat_fluid_velocity (the implicit convection of heat_fluid); Boussinesq buoyancy of heat / '
                'heat_fluid T: heat_flow_buoyancy into body_force_x / _y (one fluid only). Two immiscible fluids '
                '(multiphase phase_field, transient only): conservative Allen-Cahn phase field with the '
                'velocity-based phase-field LBM (density ratio, viscosity linear in the phase), surface tension, '
                'gravity and a wetting contact angle on walls and solids (initial_phase places them; output phase); '
                'with it: one fluid material, no pressure faces, no conformal_boundaries, '
                'no half_storage, no turbulence / viscosity model or porous medium, numpy twins on the cpu. Models '
                '(the fluid_flow_3d ones on the D2Q9 lattice; no half_storage, turbulence closures in single '
                'precision only, cpu numpy twin without numba): turbulence_model '
                'les_smagorinsky (LES, constant C_s, no wall damping; 2D has no '
                'vortex stretching), mixing_length (algebraic RANS, wall distance to halfway or interpolated walls, no '
                'van Driest damping), k_epsilon (standard RANS, equilibrium wall functions on the wall faces only, '
                'steady only, walls at rest, no velocity inlets); viscosity_model power_law, carreau, bingham '
                '(Papanastasiou, no rigid plug; one fluid, no closure with it); both relax each cell at its own rate '
                '(effective_viscosity output). porous_medium: Brinkman-Darcy-Forchheimer by the Guo-Zhao model '
                '(implicit drag, superficial velocity, diagonal permeability; no closure or viscosity model with it, '
                "no porous cells within 2 cells of a pressure face unless model_check is 'warning'). Not here: VOF / "
                'level set, phase change, axisymmetric (r, z) flow (laminar_flow is planar), k-omega / SST, '
                'low-Reynolds damping, viscoelasticity, a rotated permeability tensor.',
    settings=_SETTINGS + PHASE_FIELD_SETTINGS + TURBULENCE_SETTINGS_2D + VISCOSITY_MODEL_SETTINGS_2D,
    features=_FEATURES + (INITIAL_PHASE_FEATURE,),
    material_properties=_MATERIAL_PROPERTIES,
    unset_values=FLUID_UNSET_VALUES,
    material_schema=dict(FLUID_SCHEMA),
    state_fields=_STATE_FIELDS,
    output_fields=_FIELD_INFOS,
    source_slots={'body_force_x': ('N/m^3', 'Coupled force density along x (e.g. buoyancy), added to the body_force '
                                            'features; replaced by each transfer.'),
                  'body_force_y': ('N/m^3', 'Coupled force density along y, e.g. Boussinesq buoyancy +rho g beta (T - '
                                            'T0) from heat T by field_transfer (g = 9.81, gravity along -y: warm '
                                            'fluid is pushed along +y); replaced by each transfer.')},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': STATIONARY_STUDY},
    create=_create_flow,
    steps_in_time=_steps_in_time,
    fixed_time_step='the lattice step follows from the cells and the flow speed',
    validate=_validate_flow,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    solver_roles={'stepper': STEPPER_ROLE_2D},
    conformal_boundaries=True,
    backends=('gpu', 'cpu'),   # core.kernels twins on the cpu (numba step); half_storage refused there (explicit_kernels)
    indicator_fields=('u_x', 'u_y'),   # velocity components (u_abs kinks where u passes through 0)
)


def _selftest_cases():
    """The laminar_flow SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests import SELFTEST_CASES
    from .selftests_backend import FLUID_BACKEND_SELFTEST_CASES
    from .selftests_models import MODEL_SELFTEST_CASES
    from .selftests_phase import PHASE_SELFTEST_CASES
    from .selftests_precision import PRECISION_SELFTEST_CASES
    from .selftests_time import TIME_SELFTEST_CASES
    return (*SELFTEST_CASES, *TIME_SELFTEST_CASES, *FLUID_BACKEND_SELFTEST_CASES, *PHASE_SELFTEST_CASES,
            *MODEL_SELFTEST_CASES, *PRECISION_SELFTEST_CASES)


def register(registry):
    """laminar_flow, then the selftest loader (fluid_heat_convection is registered by coupling/definitions_fluid.py);
    fluid_flow_3d (definition3d.register), compressible_flow (definition_compressible.register)."""
    from . import definition3d, definition_compressible   # they import this module (shared material Params)
    registry.register_physics(LAMINAR_FLOW)
    definition3d.register(registry)
    definition_compressible.register(registry)
    registry.register_selftests(_selftest_cases)
