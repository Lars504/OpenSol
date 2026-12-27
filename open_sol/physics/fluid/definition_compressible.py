"""Model-layer definitions of the 'compressible_flow' physics type (finite-volume ideal gas, 2D or 3D): settings,
features, validation, estimates and the selftest loader; registered by definition.register."""
import math

import numpy as np

from ...core.constants import FACES_3D, TENSOR_MESH
from ...core.memory_estimate import BOOL_BYTES, FLOAT32_BYTES, MemoryEstimate
from ...core.monitors import probe_result
from ...core.solve_method import MethodStep, SolveMethod
from ...core.time_estimate import (DIVISION_FLOPS, Elementwise, HostStream, PythonCalls, Sync, TimeEstimate, TimeItem,
                                   explicit_step_label)
from ...model.definition_helpers import (evaluates_to, face_conflicts, optional_material_param, plain_number,
                                         point_cells, selected_material_data, validate_points_inside)
from ...model.expressions import Expression, compile_expression
from ...model.geometry import expand_entities
from ...model.schema import (TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType, SolverRole,
                             feature_path, resolve_values, solver_backend)
from .compressible import (DEFAULT_CFL, GAS_SCHEMA, MAX_CFL, OUTPUT_FIELDS, PROBE_QUANTITIES, SUBSTEP_SLACK,
                           VISCOUS_DT_FACTOR, CompressibleFlow, GasRenderer)
from .definition import FLUID_MATERIAL_PROPERTIES

COMPRESSIBLE_TYPE_NAME = 'compressible_flow'   # = selftests_compressible.COMPRESSIBLE_TYPE_NAME
STEPPER_ROLE_COMPRESSIBLE = SolverRole('general', 'explicit_kernels', precisions=('single',))
LOW_MACH_INFO = 0.3            # below this initial / inflow Mach number validation points to the lattice-Boltzmann flow
_BOUNDARY_FEATURES = frozenset({'wall', 'slip_wall', 'inflow', 'outflow', 'pressure_outlet', 'periodic',
                                'isothermal_wall'})
_AXES = 'xyz'
# temporary floats per window cell of the numpy twins (cpu backend; the gpu kernels allocate nothing), one axis sweep:
# slopes, face states, mirrors, fluxes and viscous gradients
_TRANSIENT_FLOATS_PER_VAR = 10
_TRANSIENT_FLOATS_EXTRA = 20

_SETTINGS = (
    Param('cfl', 'float', DEFAULT_CFL, label='CFL number', unit='1', min=0.0, min_exclusive=True, max=MAX_CFL,
          tip='Fraction of the largest stable time step the solver takes; lower it if a run fails with a negative '
              'pressure or density.',
          help='dt = cfl dx / max(sum over axes of |u_a| + c) of the current state (and the explicit viscous limit '
               'scaled by cfl / 0.9); one-cell periodic axes do not count. The runner step is that of the initial '
               'state; a step more than 5 % over the current dt is split into sub-steps.'),
    Param('prandtl', 'float', 0.71, label='Prandtl number', unit='1', min=0.0, min_exclusive=True,
          tip='Ratio of momentum to heat diffusion of the gas (air 0.71); only used with a viscosity.',
          help='Thermal conductivity k = mu c_p / prandtl, c_p = gamma R / (gamma - 1); ignored without a viscosity '
               '(Euler).'),
    *(Param(f'gravity_{axis}', 'float', 0.0, label=f'Gravity {axis}', unit='m/s^2',
            tip=f'Gravitational acceleration along {axis} (e.g. -9.81 along the vertical axis); 0 = none.',
            help=f'Body force rho g_{axis} on the gas and its work rho u_{axis} g_{axis} in the energy. Well-balanced: '
                 'density and pressure are reconstructed about each cell\'s local isothermal hydrostatic equilibrium, '
                 'and wall / slip faces normal to the gravity hold hydrostatic ghosts, so an isothermal atmosphere at '
                 'rest stays at rest to rounding (other equilibria to second order). Periodic faces normal to it are '
                 'refused; inflow / outflow / pressure faces normal to it are not balanced.'
                 + (' 3D models only.' if axis == 'z' else ''))
      for axis in _AXES),
)

_GAS_PROPERTY_ARRAYS = {'heat_capacity_ratio': ('heat_capacity_ratio',), 'gas_constant': ('gas_constant',)}
_VISCOSITY_PARAM = next(param for param in FLUID_MATERIAL_PROPERTIES if param.name == 'viscosity')
_MATERIAL_PROPERTIES = (
    optional_material_param(
        'heat_capacity_ratio', 'Heat capacity ratio gamma', '1', _GAS_PROPERTY_ARRAYS['heat_capacity_ratio'], 0.0,
        help_text='gamma = c_p / c_v of an ideal gas (> 1 makes the cell gas in compressible_flow, with gas_constant); '
                  'air 1.4, helium 1.667, CO2 1.29. One gas per model.',
        tip='Ratio of the specific heats of the gas; air 1.4. Materials without it are solid walls for compressible '
            'flow.'),
    optional_material_param(
        'gas_constant', 'Specific gas constant', 'J/(kg K)', _GAS_PROPERTY_ARRAYS['gas_constant'], 0.0,
        help_text='R = R_universal / molar mass: p = rho R T; air 287.05, helium 2077, CO2 188.9.',
        tip='Gas constant of the gas per kilogram; air 287.'),
    _VISCOSITY_PARAM,
)


# ---- feature callbacks (worker thread) ----
def _outer_faces(solver, selection):
    return [face for face in selection.outer_faces if face in solver.faces_names]


def _apply_wall(ctx, solver, feature_spec, values, selection):
    for face in _outer_faces(solver, selection):
        solver.set_wall(face)
    return None


def _apply_isothermal_wall(ctx, solver, feature_spec, values, selection):
    for face in _outer_faces(solver, selection):
        solver.set_isothermal_wall(face, values['temperature'],
                                   tuple(values[f'velocity_{axis}'] for axis in _AXES))
    return None


def _apply_slip(ctx, solver, feature_spec, values, selection):
    for face in _outer_faces(solver, selection):
        solver.set_slip(face)
    return None


def _apply_inflow(ctx, solver, feature_spec, values, selection):
    for face in _outer_faces(solver, selection):
        solver.set_inflow(face, *(values[name] for name in ('density', 'velocity_x', 'velocity_y', 'velocity_z',
                                                             'pressure')))
    return None


def _apply_outflow(ctx, solver, feature_spec, values, selection):
    for face in _outer_faces(solver, selection):
        solver.set_outflow(face)
    return None


def _apply_pressure_outlet(ctx, solver, feature_spec, values, selection):
    for face in _outer_faces(solver, selection):
        solver.set_pressure_outlet(face, values['pressure'])
    return None


def _apply_periodic(ctx, solver, feature_spec, values, selection):
    faces = set(_outer_faces(solver, selection))
    for axis in _AXES[:solver.ndim]:
        if {f'{axis}_lo', f'{axis}_hi'} <= faces:
            solver.set_periodic(axis)
    return None


def _apply_initial_state(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.set_initial_state(mask, *(ctx.eval_field(values[name], mask=mask)
                                     for name in ('density', 'velocity_x', 'velocity_y', 'velocity_z', 'pressure')))
    return None


def _apply_probe(ctx, solver, feature_spec, values, selection):
    cells = point_cells(ctx, feature_spec, selection)
    if len(cells) != 1:
        raise ValueError(f"gas probe '{feature_spec.name}' needs exactly one point object, got {len(cells)}")
    return solver.add_probe(*cells[0], component=values['component'])


def _probe_result(session, solver, probe, feature_spec, options):
    return probe_result(probe, unit=PROBE_QUANTITIES[probe.field_component])


# ---- validation (CPU only) ----
def gas_materials(vctx):
    """[(material name, properties)] of the selected materials that may be gas (heat_capacity_ratio > 1)."""
    return [(material.name, properties) for material, properties, _ in selected_material_data(vctx.spec)
            if evaluates_to(properties.get('heat_capacity_ratio'), vctx.parameters, lambda value: value > 1.0)]


def _validate_periodic(vctx, physics_spec, feature_spec, values):
    try:
        faces = {name for name in expand_entities(vctx.spec, feature_spec.selection) if name in FACES_3D}
    except (ValueError, KeyError, TypeError):
        return []
    if faces in tuple({f'{axis}_lo', f'{axis}_hi'} for axis in _AXES):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f'a periodic pair selects both faces of one axis, got {sorted(faces)}')]


def _mesh_issues(vctx, path):
    mesh = vctx.mesh
    if mesh is None or getattr(mesh, 'kind', TENSOR_MESH) != TENSOR_MESH:
        return []
    sides = mesh.npml_sides
    widths = list(mesh.dx_cells[sides['x_lo']:mesh.nx - sides['x_hi']])
    widths += list(mesh.dy_cells[sides['y_lo']:mesh.ny - sides['y_hi']])
    if mesh.dz_cells is not None:
        widths += list(mesh.dz_cells[sides.get('z_lo', 0):mesh.nz - sides.get('z_hi', 0)])
    if mesh.uniform and max(widths) <= min(widths) * (1.0 + 1e-6):
        return []
    return [Issue('error', path, f'compressible_flow needs a uniform mesh of square / cubic cells; the window cells '
                                 f'span {min(widths):.4g} .. {max(widths):.4g} m: set the mesh mode to uniform')]


def _plain_states(vctx, physics_spec):
    """[(density, speed, pressure)] of the enabled initial_state and inflow features whose values are plain numbers."""
    states = []
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in ('initial_state', 'inflow'):
            continue
        feature_type = COMPRESSIBLE_FLOW.feature_type(feature.type)
        values = vctx.values(feature_type.params, feature.params)
        if values is None:
            continue
        numbers = [plain_number(values[name], vctx.parameters)
                   for name in ('density', 'velocity_x', 'velocity_y', 'velocity_z', 'pressure')]
        if any(number is None for number in numbers):
            continue
        states.append((numbers[0], math.sqrt(sum(value * value for value in numbers[1:4])), numbers[4]))
    return states


def _gas_gamma(vctx):
    gammas = [plain_number(properties.get('heat_capacity_ratio'), vctx.parameters)
              for _, properties in gas_materials(vctx)]
    return gammas[0] if gammas and gammas[0] is not None else None


def validate_compressible(vctx, physics_spec, settings_values):
    """Gas materials, one gas, uniform mesh, an initial state, faces; info below Mach LOW_MACH_INFO."""
    path = ('physics', physics_spec.name)
    issues = list(_mesh_issues(vctx, path))
    issues.extend(face_conflicts(vctx, physics_spec, _BOUNDARY_FEATURES, path))
    gases = gas_materials(vctx)
    if not gases:
        issues.append(Issue('error', path, 'no selected material has heat_capacity_ratio > 1, so there is no gas: set '
                                           "heat_capacity_ratio and gas_constant on the flow region's material"))
    elif len(gases) > 1:
        issues.append(Issue('error', path, f'compressible_flow takes one gas, got {len(gases)} gas materials ('
                                           f"{', '.join(name for name, _ in gases)})"))
    for name, properties in gases:
        if not evaluates_to(properties.get('gas_constant'), vctx.parameters, lambda value: value > 0.0):
            issues.append(Issue('error', ('material', name), f"material '{name}' has a heat_capacity_ratio but no "
                                                             'gas_constant > 0'))
    enabled = {feature.type for feature in physics_spec.features if feature.enabled}
    issues.extend(_gravity_wall_issues(vctx, physics_spec, settings_values, path, gases))
    if 'initial_state' not in enabled:
        issues.append(Issue('error', path, 'compressible_flow needs an initial_state feature (density and pressure > 0) '
                                           'on every gas cell'))
    gamma = _gas_gamma(vctx)
    states = _plain_states(vctx, physics_spec)
    if gamma is not None and states and len(states) == sum(1 for feature in physics_spec.features if feature.enabled
                                                             and feature.type in ('initial_state', 'inflow')):
        machs = [speed / math.sqrt(gamma * pressure / density) for density, speed, pressure in states
                 if density > 0.0 and pressure > 0.0]
        if machs and max(machs) < LOW_MACH_INFO:
            issues.append(Issue('info', path, f'the initial and inflow states stay below Mach {LOW_MACH_INFO:g} (largest '
                                              f'{max(machs):.3g}): unless acoustics or compressibility matter, the '
                                              'lattice-Boltzmann flow (laminar_flow, fluid_flow_3d) is far faster and '
                                              'less diffusive there'))
    return issues


def _gravity_wall_issues(vctx, physics_spec, settings_values, path, gases):
    """gravity_z only in 3D, no periodic pair normal to a gravity component; isothermal walls need a gas viscosity (the
    solver refuses a wall velocity normal to its face)."""
    settings_values = settings_values or {}
    issues = []
    dimensions = vctx.spec.dimensions
    gravity = {axis: settings_values.get(f'gravity_{axis}', 0.0) or 0.0 for axis in _AXES}
    if dimensions == 2 and gravity['z'] != 0.0:
        issues.append(Issue('error', path, f"gravity_z = {gravity['z']:g} m/s^2 in a 2D model (no z axis): set it to 0"))
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        if feature.type == 'periodic':
            try:
                faces = {name for name in expand_entities(vctx.spec, feature.selection) if name in FACES_3D}
            except (ValueError, KeyError, TypeError):
                continue
            for axis in _AXES:
                if f'{axis}_lo' in faces and gravity[axis] != 0.0:
                    issues.append(Issue('error', feature_path(physics_spec, feature),
                                        f'periodic {axis} faces with gravity_{axis} = {gravity[axis]:g} m/s^2: the '
                                        'hydrostatic pressure is not periodic (close those faces with walls)'))
        if feature.type == 'isothermal_wall':
            viscous = gases and all(evaluates_to(properties.get('viscosity'), vctx.parameters,
                                                 lambda value: value > 0.0) for _, properties in gases)
            if not viscous:
                issues.append(Issue('error', feature_path(physics_spec, feature),
                                    'an isothermal wall needs a gas viscosity > 0 (heat conduction k = mu c_p / '
                                    'prandtl): without one the gas conducts no heat'))
    return issues


# ---- physics factory callbacks ----
def _create_flow(ctx, physics_spec, values):
    return CompressibleFlow(ctx.domain, cfl=values['cfl'], prandtl=values['prandtl'],
                            **{f'gravity_{axis}': values[f'gravity_{axis}'] for axis in _AXES})


def _steps_in_time(settings_values):
    return True


# ---- estimates ----
COMPRESSIBLE_STEP_ITEM = explicit_step_label('finite volume')
COMPRESSIBLE_OUTPUT_ITEM = 'step limit and output fields'
# numpy calls of the host twins in compressible_kernels.py, views and the HLLC twin's ~130 operations included
_AXIS_CALLS = 265             # fluxes and update of one axis: reconstruction, masks, HLLC flux, divergence
_GRAVITY_CALLS = 50           # per gravity axis: hydrostatic reconstruction and ghosts, the source
_VISCOUS_CALLS = 100          # _subtract_viscous of one axis
_STAGE_CALLS = 85             # one stage without the sweeps: primitives, ghost layers, the Runge-Kutta combination
_LIMIT_CALLS = 45             # the step limit of a runner step
_PUBLISH_CALLS = 65           # the SI fields of one read
_BYTES_PER_CALL = 16          # per window cell: 12 of a float32 binary operation, 12 n_vars on the state arrays
# flops counted from the kernels of compressible_kernels.py (a division or square root DIVISION_FLOPS, exp / sinh ~20)
_HLLC_FLOPS = 9 * DIVISION_FLOPS + 90          # one face: two sound speeds, two energies, S*, the star state
_GRAVITY_FACE_FLOPS = 8 * DIVISION_FLOPS + 60  # one face: hydrostatic face states and slopes of rho and p
_GRAVITY_CELL_FLOPS = DIVISION_FLOPS + 35      # one gravity component: the source and its work
_STAGE_LAUNCHES = 3           # primitives with ghosts, face fluxes, update
_STATE_SAMPLES = {2: 256, 3: 48}   # samples per axis of a position-dependent initial state


def _window_cells(mesh):
    return math.prod(mesh.window_axis_cells)


def _n_vars(mesh):
    return (5 if mesh.dz_cells is not None else 4)


def _viscous_gas(context) -> bool:
    """The gas has a viscosity (it may be > 0: not a plain zero): Navier-Stokes fluxes."""
    gases = gas_materials(context)
    return bool(gases) and all(evaluates_to(properties.get('viscosity'), context.parameters,
                                            lambda value: value > 0.0) for _, properties in gases)


def _memory_estimate(settings_values, mesh, context):
    cells = _window_cells(mesh)
    n_vars = _n_vars(mesh)
    padded = math.prod(count + 4 for count in mesh.window_axis_cells)
    # face-flux scratch of the swept axes (CompressibleFlow._refresh_gas: one unused slot without any)
    faces = max(1, len(_swept_axes(context.spec, context.physics_spec, mesh.window_axis_cells))) * math.prod(
        count + 1 for count in mesh.window_axis_cells)
    # CompressibleFlow.step / _rk2: equal sub-steps at the current CFL limit, two stages each; viscous and conductive
    # fluxes with a gas viscosity, the well-balanced gravity source
    viscous = _viscous_gas(context)
    gravity = any(settings_values.get(f'gravity_{axis}', 0.0) for axis in _AXES)
    fluxes = ('the face fluxes from a Riemann solver plus the viscous and heat-conduction fluxes of the face gradients'
              if viscous else 'the face fluxes from a Riemann solver')
    method = SolveMethod(
        (MethodStep('step', 'Advance the gas in time (finite volume, MUSCL-HLLC, SSP-RK2)',
                    'Each study time step is split into equal steps no longer than the current stable step (the '
                    'fastest wave crossing the CFL fraction of a cell'
                    + ('; with a viscosity also the diffusion limit' if viscous else '') + '), taken anew after each '
                    'study step. Each step runs two stages; each stage reconstructs the gas state at every cell face, '
                    f'computes {fluxes} and updates the cells'
                    + (', with gravity as a source balanced against the hydrostatic pressure' if gravity else '')
                    + '.', work=(COMPRESSIBLE_STEP_ITEM,)),
         MethodStep('fields', 'Write the fields back to the mesh',
                    'Density, velocity, pressure, temperature and Mach number in SI units; the largest wave speed sets '
                    'the next step.', work=(COMPRESSIBLE_OUTPUT_ITEM,))),
        set_up=f'The gas lives on the {cells:,} uniform cells of the window, {n_vars} conserved values per cell; no '
               'matrix is built.')
    transient_items = ()
    if solver_backend(context.spec) == 'cpu':
        transient_items = (('finite-volume step', 'face states, fluxes and gradients of one axis sweep',
                            (_TRANSIENT_FLOATS_PER_VAR * n_vars + _TRANSIENT_FLOATS_EXTRA) * FLOAT32_BYTES * cells),)
    return MemoryEstimate.from_items(
        ((f'fields ({len(OUTPUT_FIELDS)} x float32)', len(OUTPUT_FIELDS) * FLOAT32_BYTES * int(mesh.n_cells)),
         (f'conserved state and RK stage (2 x {n_vars} x float32)', 2 * n_vars * FLOAT32_BYTES * cells),
         (f'padded primitives ({n_vars} x float32, 2 ghost layers)', n_vars * FLOAT32_BYTES * padded),
         (f'face fluxes ({n_vars} x float32 per axis)', n_vars * FLOAT32_BYTES * faces),
         ('gas masks', BOOL_BYTES * (cells + padded))),
        transient_items=transient_items,
        methods=(method,))


def _swept_axes(spec, physics_spec, axis_cells) -> list:
    """Indices of the axes the solver sweeps: all but one-cell periodic ones (= CompressibleFlow._trivial_axes)."""
    periodic = set()
    for feature in physics_spec.features:
        if feature.enabled and feature.type == 'periodic':
            try:
                faces = set(expand_entities(spec, feature.selection))
            except (ValueError, KeyError, TypeError):   # reported by the selection checks
                continue
            periodic.update(axis for axis in _AXES if {f'{axis}_lo', f'{axis}_hi'} <= faces)
    return [index for index, (axis, cells) in enumerate(zip(_AXES, axis_cells))
            if not (int(cells) == 1 and axis in periodic)]


def _sampled_states(context, mesh) -> list:
    """[(density, u_x, u_y, u_z, pressure)] of the enabled initial_state and inflow features, float64 arrays over the
    window cell centres (strided to _STATE_SAMPLES per axis; a feature's region is ignored)."""
    axes = _AXES[:len(mesh.window_axis_cells)]
    centres = []
    for axis in axes:
        edges = np.asarray(mesh.window_edges(axis), dtype=np.float64)
        middle = 0.5 * (edges[:-1] + edges[1:])
        centres.append(middle[::math.ceil(middle.size / _STATE_SAMPLES[len(axes)])])
    namespace = {**context.parameters, **dict(zip(axes, np.meshgrid(*centres, indexing='ij')))}
    shape = tuple(middle.size for middle in centres)

    def sampled(value):
        if isinstance(value, (str, Expression)):
            value = compile_expression(value).evaluate(namespace)
        return np.broadcast_to(np.asarray(value, dtype=np.float64), shape)
    states = []
    for feature in context.physics_spec.features:
        if feature.enabled and feature.type in ('initial_state', 'inflow'):
            values = resolve_values(COMPRESSIBLE_FLOW.feature_type(feature.type).params, feature.params,
                                    context.parameters)
            states.append(tuple(sampled(values[name]) for name in ('density', 'velocity_x', 'velocity_y', 'velocity_z',
                                                                   'pressure')))
    return states


def _wave_rates(state, gamma, axes) -> tuple:
    """(start, peak) largest sum_a |u_a| + c [m/s] over the axes: of the state, and of the star states its jumps between
    neighbouring samples open (two-rarefaction pressure, Toro; density by the isentrope or the shock relation)."""
    density, *velocity, pressure = state
    sound = np.sqrt(gamma * pressure / density)
    start = peak = float((sum(np.abs(velocity[axis]) for axis in axes) + len(axes) * sound).max())
    exponent, shock = (gamma - 1.0) / (2.0 * gamma), (gamma - 1.0) / (gamma + 1.0)
    for axis in axes:
        if density.shape[axis] < 2:
            continue
        left, right = (tuple(np.take(values, np.arange(first, density.shape[axis] - 1 + first), axis=axis)
                             for values in (density, velocity[axis], pressure, sound)) for first in (0, 1))
        spread = np.maximum(left[3] + right[3] - 0.5 * (gamma - 1.0) * (right[1] - left[1]), 0.0)
        star_pressure = (spread / (left[3] / left[2] ** exponent + right[3] / right[2] ** exponent)) ** (1.0 / exponent)
        star_velocity = left[1] - 2.0 * left[3] / (gamma - 1.0) * ((star_pressure / left[2]) ** exponent - 1.0)
        for side_density, _, side_pressure, _ in (left, right):
            ratio = star_pressure / side_pressure
            star_density = side_density * np.where(ratio > 1.0, (ratio + shock) / (shock * ratio + 1.0),
                                                   np.maximum(ratio, 1e-12) ** (1.0 / gamma))
            star_sound = np.sqrt(gamma * star_pressure / star_density)
            peak = max(peak, float((np.abs(star_velocity) + len(axes) * star_sound).max()))
    return start, peak


def _viscous_dt(settings_values, context, gamma, lowest_density, dx, n_axes) -> float:
    """The explicit viscous step limit [s] (CompressibleFlow._stable_dt); inf without a plain viscosity."""
    viscosity = max((plain_number(properties.get('viscosity'), context.parameters) or 0.0
                     for _, properties in gas_materials(context)), default=0.0)
    if viscosity <= 0.0:
        return math.inf
    diffusivity = max(4.0 / 3.0, gamma / settings_values['prandtl']) * viscosity / lowest_density
    return settings_values['cfl'] / MAX_CFL * VISCOUS_DT_FACTOR * dx ** 2 / (2.0 * n_axes * diffusivity)


def _numpy_ops(calls, cells) -> tuple:
    """Ops of `calls` numpy calls on the window cells (cpu backend)."""
    return ((float(calls), HostStream(_BYTES_PER_CALL * cells)),)


def _primitive_flops(ndim) -> int:
    """Flops of one cell's (rho, u_a, p) from its conserved state."""
    return (DIVISION_FLOPS + 2) * ndim + 3


def _step_ops(context, cells, ndim, n_swept, n_gravity, viscous) -> tuple:
    """Ops of one finite-volume step (two stages)."""
    if context.backend == 'cpu':
        stage = _STAGE_CALLS + n_gravity * _GRAVITY_CALLS + n_swept * (_AXIS_CALLS + viscous * _VISCOUS_CALLS)
        return _numpy_ops(2 * stage, cells)
    n_vars = ndim + 2
    state = n_vars * FLOAT32_BYTES                      # bytes of one state per cell
    # primitives read the state, fluxes the primitives and the mask, update the fluxes, the state and the mask (gravity:
    # the primitives), its second stage the stage too
    read = 2 * (state + (state + BOOL_BYTES) + (n_swept * state + state + BOOL_BYTES + bool(n_gravity) * state)) + state
    written = 2 * (state + n_swept * state + state)
    face = 14 * n_vars + _HLLC_FLOPS                    # two limited slopes and face states, the Riemann flux
    if viscous:   # two temperatures, ndim^2 velocity gradients, the stress of each component and its work
        face += 2 * DIVISION_FLOPS + 10 + 10 * ndim + 6 * ndim * (ndim - 1)
    flops = 2 * (_primitive_flops(ndim) + n_swept * (face + 3 * n_vars) + 4 * n_vars
                 + n_gravity * (_GRAVITY_FACE_FLOPS + _GRAVITY_CELL_FLOPS))
    launches = 2 * _STAGE_LAUNCHES
    return PythonCalls(launches), Elementwise(read * cells, written * cells, launches, flops=float(flops) * cells)


def _output_ops(context, cells, ndim, published) -> tuple:
    """Ops of a runner step's step limit (one host read) and, when `published`, its SI fields."""
    if context.backend == 'cpu':
        return _numpy_ops(_LIMIT_CALLS + published * _PUBLISH_CALLS, cells)
    launches = 1 + published
    read = launches * ((ndim + 2) * FLOAT32_BYTES + BOOL_BYTES)
    written = published * (5 + ndim) * FLOAT32_BYTES
    # sound speed; published: also the speed, the temperature and the Mach number
    flops = launches * (_primitive_flops(ndim) + 2 * DIVISION_FLOPS + 2 * ndim + 2) + published * 3 * DIVISION_FLOPS
    return (PythonCalls(launches), Elementwise(read * cells, written * cells, launches, flops=float(flops) * cells),
            Sync())


def _time_estimate(settings_values, mesh, context):
    """Runner steps of the initial / inflow states' CFL and viscous step, each split where the jumps of the initial
    state open faster waves (_wave_rates): two stages per finite-volume step; then the new step limit, and the SI fields
    when a probe reads them (else they are computed at the study's own reads: a frame, a stored output)."""
    if mesh.kind != TENSOR_MESH:
        return TimeEstimate(not_estimated=('compressible_flow runs on a tensor mesh only',))
    gamma = _gas_gamma(context)
    states = _sampled_states(context, mesh)
    if gamma is None or not states or any((state[0] <= 0.0).any() or (state[-1] <= 0.0).any() for state in states):
        return TimeEstimate(not_estimated=('no positive initial state and plain heat_capacity_ratio to estimate the '
                                           'sound speed from',))
    cells = _window_cells(mesh)
    swept = _swept_axes(context.spec, context.physics_spec, mesh.window_axis_cells)
    limiting = swept or list(range(len(mesh.window_axis_cells)))   # no swept axis: the solver counts every axis
    rates = [_wave_rates(state, gamma, limiting) for state in states]
    start, peak = max(rate for rate, _ in rates), max(rate for _, rate in rates)
    dx = float(mesh.dx_cells[mesh.npml_sides['x_lo']])
    viscous_dt = _viscous_dt(settings_values, context, gamma, min(float(state[0].min()) for state in states), dx,
                             len(limiting))
    dt = min(settings_values['cfl'] * dx / start, viscous_dt)
    peak_dt = min(settings_values['cfl'] * dx / peak, viscous_dt)
    substeps = float(max(1, math.ceil(dt / (peak_dt * (1.0 + SUBSTEP_SLACK)))))
    ndim = len(mesh.window_axis_cells)
    n_gravity = sum(1 for axis in swept if settings_values[f'gravity_{_AXES[axis]}'])
    published = any(feature.enabled and feature.type == 'gas_probe' for feature in context.physics_spec.features)
    counters = ('solvers', context.name, 'counters')
    items = (TimeItem(COMPRESSIBLE_STEP_ITEM, 'step', substeps, 'guess' if substeps > 1.0 else 'exact',
                      _step_ops(context, cells, ndim, len(swept), n_gravity, math.isfinite(viscous_dt)), per_step=True,
                      counter=(*counters, 'fv_steps')),
             TimeItem(COMPRESSIBLE_OUTPUT_ITEM, 'step', 1.0, 'exact',
                      _output_ops(context, cells, ndim, published), per_step=True, counter=(*counters, 'runner_steps')))
    return TimeEstimate(items, dt_limit=dt)


# ---- type ----
_FACE_ONLY = dict(allow_interior=False, requires_uniform_mesh=True)


def _state_param(name, label, unit, default, help_text, tip, field_dependent=True):
    return Param(name, 'float', default, label=label, unit=unit, field_dependent=field_dependent, help=help_text,
                 tip=tip)


_STATE_PARAMS = (
    ('density', 'Density', 'kg/m^3', 1.2, 'Mass density (> 0).', 'Density of the gas.'),
    ('velocity_x', 'Velocity x', 'm/s', 0.0, 'x component.', 'Flow velocity along x.'),
    ('velocity_y', 'Velocity y', 'm/s', 0.0, 'y component.', 'Flow velocity along y.'),
    ('velocity_z', 'Velocity z', 'm/s', 0.0, 'z component (3D models only: must be 0 in 2D).',
     'Flow velocity along z (3D only).'),
    ('pressure', 'Pressure', 'Pa', 101325.0, 'Absolute pressure (> 0).', 'Absolute pressure of the gas.'),
)

WALL_FEATURE = FeatureType(
    'wall', 'Wall', 'boundary_condition', 'boundary', **_FACE_ONLY,
    summary='Solid wall on the selected domain faces; faces without a condition are walls.',
    description='Mirrored ghost cells: no flow through the face, adiabatic; no-slip (all velocity components '
                'mirrored) when the gas has a viscosity, slip otherwise.',
    apply=_apply_wall)
ISOTHERMAL_WALL_FEATURE = FeatureType(
    'isothermal_wall', 'Isothermal wall', 'boundary_condition', 'boundary', **_FACE_ONLY,
    params=(Param('temperature', 'float', 293.15, label='Wall temperature', unit='K', min=0.0, min_exclusive=True,
                  help='Fixed temperature of the wall (> 0): the conductive flux through the face takes it (ghost '
                       'temperature 2 T_wall - T of the gas cell).',
                  tip='Temperature the wall holds.'),
            *(Param(f'velocity_{axis}', 'float', 0.0, label=f'Wall velocity {axis}', unit='m/s',
                    help=f'{axis} component of the wall velocity (moving along itself: the component normal to the '
                         'face must be 0' + ('; 3D models only' if axis == 'z' else '') + ').',
                    tip=f'Speed of the wall along {axis}.')
              for axis in _AXES)),
    summary='No-slip wall at a fixed temperature (optionally sliding along itself) on the selected domain faces.',
    description='Needs a gas viscosity (validation error otherwise). The viscous stress and the heat conduction '
                'through the face take the wall velocity and temperature (no-slip ghost 2 U - u, ghost temperature 2 '
                'T_wall - T, i.e. first-order one-sided at dx / 2); the Riemann flux sees the adiabatic mirror of the '
                'gas cell, so no mass passes. A sliding wall does work on the gas (viscous heating, e.g. Couette flow). '
                'Uniform values only.',
    apply=_apply_isothermal_wall)
SLIP_FEATURE = FeatureType(
    'slip_wall', 'Slip wall (symmetry)', 'boundary_condition', 'boundary', **_FACE_ONLY,
    summary='Frictionless wall on the selected domain faces: no flow through it, free flow along it.',
    description='Mirrored ghost cells with the normal velocity negated, adiabatic. Not a model mirror plane (results '
                'do not unfold).',
    apply=_apply_slip)
INFLOW_FEATURE = FeatureType(
    'inflow', 'Inflow (fixed state)', 'boundary_condition', 'boundary', **_FACE_ONLY,
    params=tuple(_state_param(*entry, field_dependent=False) for entry in _STATE_PARAMS),
    summary='Gas entering through the selected domain faces at a given density, velocity and pressure.',
    description='Ghost cells hold the given state: exact for supersonic inflow; a subsonic inflow over-specifies (the '
                'Riemann flux takes what the characteristics carry in, outgoing waves partly reflect). Uniform values '
                'only.',
    apply=_apply_inflow)
OUTFLOW_FEATURE = FeatureType(
    'outflow', 'Outflow (transmissive)', 'boundary_condition', 'boundary', **_FACE_ONLY,
    summary='Lets gas and waves leave through the selected domain faces.',
    description='Zero-gradient ghost cells: exact for supersonic outflow, weakly reflecting for subsonic flow and '
                'waves at oblique incidence.',
    apply=_apply_outflow)
PRESSURE_OUTLET_FEATURE = FeatureType(
    'pressure_outlet', 'Pressure outlet', 'boundary_condition', 'boundary', **_FACE_ONLY,
    params=(Param('pressure', 'float', 101325.0, label='Back pressure', unit='Pa',
                  help='Absolute ghost-cell pressure (> 0); density and velocity extrapolated. Subsonic outlets only '
                       '(a supersonic outflow ignores it: use outflow).',
                  tip='Pressure outside the outlet.'),),
    summary='Subsonic outlet at a given back pressure on the selected domain faces.',
    description='Ghost cells: the gas cell density and velocity with the given pressure.',
    apply=_apply_pressure_outlet)
PERIODIC_FEATURE = FeatureType(
    'periodic', 'Periodic pair', 'boundary_condition', 'boundary', min_entities=2, max_entities=2, **_FACE_ONLY,
    summary='Connects two opposite domain faces: gas leaving one re-enters through the other.',
    description="Both faces of one axis (['x_lo', 'x_hi'], ['y_lo', 'y_hi'] or in 3D ['z_lo', 'z_hi']).",
    apply=_apply_periodic, validate=_validate_periodic)
INITIAL_FEATURE = FeatureType(
    'initial_state', 'Initial state', 'domain_condition', 'domain',
    params=tuple(_state_param(*entry) for entry in _STATE_PARAMS),
    summary='Gas density, velocity and pressure at the start (every gas cell needs one).',
    description='Expressions of x, y, z per cell (a later feature wins its cells), e.g. a shock tube: density '
                "'where(x < 0.5, 1, 0.125)'.",
    apply=_apply_initial_state)
PROBE_FEATURE = FeatureType(
    'gas_probe', 'Gas probe', 'probe', 'point', object_kinds=('point',), max_entities=1, result_kind='timeseries',
    params=(Param('component', 'choice', 'pressure', label='Quantity', choices=tuple(PROBE_QUANTITIES),
                  help='density, pressure (absolute), temperature, velocity components, speed u_abs or Mach number.',
                  tip='Which gas quantity is recorded.'),),
    summary='Records a gas quantity at a point after every time step.',
    description='The cell containing the point.',
    apply=_apply_probe, result=_probe_result, validate=validate_points_inside)
FEATURES = (WALL_FEATURE, ISOTHERMAL_WALL_FEATURE, SLIP_FEATURE, INFLOW_FEATURE, OUTFLOW_FEATURE, PRESSURE_OUTLET_FEATURE, PERIODIC_FEATURE,
            INITIAL_FEATURE, PROBE_FEATURE)

_FIELD_INFOS = tuple(GasRenderer.field_infos.values())

COMPRESSIBLE_FLOW = PhysicsType(
    name=COMPRESSIBLE_TYPE_NAME,
    label='Compressible Flow (finite volume)',
    default_instance_name='gas',
    family='',
    group='fluid',
    dimensions=(2, 3),
    summary='Fast gas flow with shocks and pressure waves (ideal gas, Euler or Navier-Stokes), in time.',
    description='Compressible ideal-gas flow by a finite-volume method on the window (uniform square / cubic cells): '
                'MUSCL reconstruction of the primitive variables with the minmod limiter (first order next to solids '
                'and where it would lose positivity), HLLC Riemann fluxes, SSP-RK2 time steps at cfl. One gas: '
                'heat_capacity_ratio, gas_constant and optionally viscosity (Navier-Stokes with the Stokes hypothesis '
                'and k = mu c_p / prandtl; central viscous fluxes, first-order wall shear in the cross terms next to '
                'interior solids). Cells without a gas are solid walls (slip, or no-slip with a viscosity; adiabatic); '
                'isothermal_wall faces hold a temperature (and may slide along themselves) with a viscosity. Gravity '
                '(gravity_x / _y / _z): the body force in momentum and energy, well-balanced (local isothermal '
                'hydrostatic reconstruction and hydrostatic wall ghosts: an isothermal atmosphere at rest stays at '
                'rest; no periodic faces normal to it, inflow / outflow / pressure faces normal to it not balanced). '
                'Mach range: shock-capturing at any Mach number, accurate above ~0.3; below that the lattice-Boltzmann '
                'physics (laminar_flow, fluid_flow_3d, valid below lattice Mach ~0.2) are faster and less diffusive '
                '(no low-Mach preconditioning here). Time-dependent studies only (no steady solver). Not built: '
                'real-gas equations of state, multi-species / combustion, turbulence models, body forces other than '
                'uniform gravity, isothermal interior solids, '
                'non-uniform meshes, couplings to other physics.',
    settings=_SETTINGS,
    features=FEATURES,
    material_properties=_MATERIAL_PROPERTIES,
    material_schema=dict(GAS_SCHEMA),
    state_fields=_FIELD_INFOS,
    output_fields=_FIELD_INFOS,
    supported_studies=(TIME_DEPENDENT_STUDY,),
    default_study={'type': TIME_DEPENDENT_STUDY},
    create=_create_flow,
    steps_in_time=_steps_in_time,
    validate=validate_compressible,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    solver_roles={'stepper': STEPPER_ROLE_COMPRESSIBLE},
    backends=('gpu', 'cpu'),   # core.kernels twins (compressible_kernels.py; numpy on the cpu)
    indicator_fields=('density', 'pressure'),
)


def _selftest_cases():
    """The compressible_flow SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_compressible import SELFTEST_CASES_COMPRESSIBLE
    return SELFTEST_CASES_COMPRESSIBLE


def register(registry):
    """compressible_flow and its selftest loader (called by definition.register)."""
    registry.register_physics(COMPRESSIBLE_FLOW)
    registry.register_selftests(_selftest_cases)
