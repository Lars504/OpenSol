"""Self-tests of heat_fluid (definition_fluid.py): heat_fluid_advection_diffusion (velocity feature, 1D channels along
+x and -y against the exact exponential profile and the exact discrete upwind solution) and heat_fluid_plug_flow
(laminar_flow plug flow through fluid_heat_fluid_velocity), plus the triangle / tetrahedron cases of
selftests_fluid_fem.py; registered by definition.register."""
import math

import numpy as np

from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)
from .selftests_fluid_fem import FEM_FLUID_SELFTEST_CASES

HEAT_FLUID_TYPE_NAME = 'heat_fluid'   # = definition_fluid.HEAT_FLUID_TYPE_NAME (selftests never import definitions)
FLUID_TYPE_NAME = 'laminar_flow'
VELOCITY_COUPLING = 'fluid_heat_fluid_velocity'
PHYSICS_NAME = 'heat_fluid'
FLUID_NAME = 'fluid'
CELL = 1e-6                    # m, uniform square cells
CELLS = 40                     # along the channel (2 cells across, insulated sides)
CONDUCTIVITY = 0.6             # W/(m K)
DENSITY = 1000.0               # kg/m^3
HEAT_CAPACITY = 4000.0         # J/(kg K)
VISCOSITY = 1e-3               # Pa s (the plug flow run)
INFLOW_T, OUTFLOW_T = 293.15, 303.15   # K, held on the upstream / downstream face
PECLET = 40.0                  # rho cp U L / k: cell Peclet 1 (central differences would sit at their limit 2 / 2)
SPEED = PECLET * CONDUCTIVITY / (DENSITY * HEAT_CAPACITY * CELLS * CELL)   # 0.15 m/s
EXACT_TOLERANCE = 1e-5         # of the rise: float64 solve, float32 T (exponential fitting is nodally exact here)
PLUG_PECLET = 5.0              # the coupled run (slower flow: lattice Mach ~1e-3 at 1 um cells)
PLUG_SPEED = PLUG_PECLET * CONDUCTIVITY / (DENSITY * HEAT_CAPACITY * CELLS * CELL)
PLUG_TOLERANCE = 1e-4          # the float32 lattice velocity (~1e-6 relative) and its steady march floor


def _profile(distance, peclet, length):
    """Exact steady T at `distance` downstream of the inflow face of a channel of `length`, Peclet number `peclet`."""
    shape = np.expm1(peclet * distance / length) / math.expm1(peclet)
    return INFLOW_T + (OUTFLOW_T - INFLOW_T) * shape


def _upwind_profile():
    """Exact solution of the upwind finite-volume rows of the +x channel (per unit face area, flow from x_lo): D =
    k / dx between cells, 2 k / dx to the held faces, the convection F (T_i - T_upstream) with the inflow face as
    the upstream value of cell 0 and nothing at the outflow face."""
    conductance, boundary, flux = CONDUCTIVITY / CELL, 2.0 * CONDUCTIVITY / CELL, DENSITY * HEAT_CAPACITY * SPEED
    matrix = np.zeros((CELLS, CELLS))
    rhs = np.zeros(CELLS)
    for cell in range(CELLS):
        for neighbour in (cell - 1, cell + 1):
            if 0 <= neighbour < CELLS:
                matrix[cell, cell] += conductance
                matrix[cell, neighbour] -= conductance
        matrix[cell, cell] += flux
        if cell:
            matrix[cell, cell - 1] -= flux
        else:
            rhs[cell] += flux * INFLOW_T
    matrix[0, 0] += boundary
    rhs[0] += boundary * INFLOW_T
    matrix[-1, -1] += boundary
    rhs[-1] += boundary * OUTFLOW_T
    return np.linalg.solve(matrix, rhs)


def _material(**extra):
    return MaterialSpec('liquid', properties={'k': CONDUCTIVITY, 'rho': DENSITY, 'cp': HEAT_CAPACITY, **extra},
                        selection=['all'])


def _channel_spec(stabilization, along_y=False):
    """Channel of CELLS x 2 cells (along_y: 2 x CELLS, the flow toward -y) with the velocity feature, T held on the
    inflow and outflow faces, insulated sides."""
    length, width = CELLS * CELL, 2.0 * CELL
    inflow, outflow = ('y_hi', 'y_lo') if along_y else ('x_lo', 'x_hi')
    velocity = {'u_x': 0.0, 'u_y': -SPEED, 'u_z': 0.0} if along_y else {'u_x': SPEED, 'u_y': 0.0, 'u_z': 0.0}
    return ModelSpec(
        title=f'Self-test: heat_fluid advection-diffusion ({stabilization}{", -y" if along_y else ""})',
        domain=DomainSpec(size_x=width if along_y else length, size_y=length if along_y else width),
        materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_FLUID_TYPE_NAME,
                             settings={'T0': INFLOW_T, 'stabilization': stabilization}, features=[
                                 FeatureSpec('flow', 'velocity', ['all'], velocity),
                                 FeatureSpec('inflow', 'temperature', [inflow], {'temperature': INFLOW_T}),
                                 FeatureSpec('outflow', 'temperature', [outflow], {'temperature': OUTFLOW_T})])],
        mesh=MeshSpec(mode='uniform', dx=CELL),
        study=StudySpec(type=STATIONARY_STUDY))


def _channel_runs():
    return {'exponential_x': _channel_spec('exponential_fitting'),
            'exponential_minus_y': _channel_spec('exponential_fitting', along_y=True),
            'upwind_x': _channel_spec('upwind')}


def _temperature(results, along_y=False):
    """Channel T [K] (float64) along the flow (from the inflow face), checked uniform across."""
    values = np.asarray(results.field(f'{PHYSICS_NAME}.T').values, dtype=np.float64)
    expected_shape = (2, CELLS) if along_y else (CELLS, 2)
    if values.shape != expected_shape:
        raise ValueError(f'{PHYSICS_NAME}.T: expected the window shape {expected_shape}, got {values.shape}')
    return values[0, ::-1] if along_y else values[:, 0]


def _check_channels(results_by_name):
    """Largest |T - T_ref| / (T_out - T_in) per run: exponential fitting against the exact exponential profile at the
    cell centres (+x and -y), upwind against its exact discrete solution."""
    centres = (np.arange(CELLS) + 0.5) * CELL
    exact = _profile(centres, PECLET, CELLS * CELL)
    rise = OUTFLOW_T - INFLOW_T
    references = {'exponential_x': (exact, False), 'exponential_minus_y': (exact, True),
                  'upwind_x': (_upwind_profile(), False)}
    errors = {}
    for name, (reference, along_y) in references.items():
        errors[name] = float(np.max(np.abs(_temperature(results_by_name[name], along_y) - reference))) / rise
    worst = max(errors.values())
    middle = CELLS // 2
    return {'measured': float(_temperature(results_by_name['exponential_x'])[middle]),
            'expected': float(exact[middle]), 'error': worst if math.isfinite(worst) else float('inf'),
            'tolerance': EXACT_TOLERANCE,
            'details': {'relative_errors': errors, 'peclet': PECLET, 'cell_peclet': PECLET / CELLS,
                        'upwind_vs_exact_profile': float(np.max(np.abs(_upwind_profile() - exact))) / rise}}


def _plug_spec():
    """laminar_flow plug flow (slip y faces, uniform inlet, pressure outlet, started at the answer) read by heat_fluid
    through fluid_heat_fluid_velocity; T held on x_lo / x_hi."""
    return ModelSpec(
        title='Self-test: plug flow carrying heat (laminar_flow -> heat_fluid)',
        domain=DomainSpec(size_x=CELLS * CELL, size_y=10.0 * CELL),
        materials=[_material(viscosity=VISCOSITY)],
        physics=[PhysicsSpec(FLUID_NAME, FLUID_TYPE_NAME, settings={'tolerance': 1e-6}, features=[
                     FeatureSpec('inlet', 'inlet_velocity', ['x_lo'], {'velocity': PLUG_SPEED}),
                     FeatureSpec('outlet', 'pressure', ['x_hi'], {'pressure': 0.0}),
                     FeatureSpec('symmetry', 'slip_wall', ['y_lo', 'y_hi']),
                     FeatureSpec('start', 'initial_velocity', ['all'],
                                 {'u_x': PLUG_SPEED, 'u_y': 0.0, 'pressure': 0.0})]),
                 PhysicsSpec(PHYSICS_NAME, HEAT_FLUID_TYPE_NAME, settings={'T0': INFLOW_T}, features=[
                     FeatureSpec('inflow', 'temperature', ['x_lo'], {'temperature': INFLOW_T}),
                     FeatureSpec('outflow', 'temperature', ['x_hi'], {'temperature': OUTFLOW_T})])],
        couplings=[CouplingSpec('carried', VELOCITY_COUPLING, FLUID_NAME, PHYSICS_NAME)],
        mesh=MeshSpec(mode='uniform', dx=CELL),
        study=StudySpec(type=STATIONARY_STUDY, settings={'tolerance': 1e-7, 'max_iterations': 20}))


def _check_plug(results_by_name):
    """T across the whole channel against the exact profile at PLUG_PECLET, relative to the rise."""
    values = np.asarray(results_by_name['run'].field(f'{PHYSICS_NAME}.T').values, dtype=np.float64)
    if values.shape != (CELLS, 10):
        raise ValueError(f'{PHYSICS_NAME}.T: expected the window shape {(CELLS, 10)}, got {values.shape}')
    centres = (np.arange(CELLS) + 0.5) * CELL
    expected = _profile(centres, PLUG_PECLET, CELLS * CELL)
    error = float(np.max(np.abs(values - expected[:, None]))) / (OUTFLOW_T - INFLOW_T)
    middle = CELLS // 2
    return {'measured': float(np.mean(values[middle])), 'expected': float(expected[middle]),
            'error': error if math.isfinite(error) else float('inf'), 'tolerance': PLUG_TOLERANCE,
            'details': {'peclet': PLUG_PECLET, 'velocity_m_per_s': PLUG_SPEED}}


FLUID_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_fluid_advection_diffusion', label='Heat in fluids: 1D advection-diffusion, both schemes',
        description=(f'Stationary heat_fluid in a {CELLS} x 2 cell channel ({CELL * 1e6:g} um cells, k = '
                     f'{CONDUCTIVITY:g}, rho cp = {DENSITY * HEAT_CAPACITY:g}) with a uniform velocity feature '
                     f'(Pe = rho cp U L / k = {PECLET:g}, cell Peclet {PECLET / CELLS:g}), T held at {INFLOW_T:g} K '
                     f'on the inflow face and {OUTFLOW_T:g} K on the outflow face. Runs exponential_x (+x) and '
                     'exponential_minus_y (the flow toward -y: the face signs) against T_in + dT (e^(Pe x / L) - 1) / '
                     '(e^Pe - 1) at the cell centres (exponential fitting is exact there, the held faces at half a '
                     'cell included); upwind_x against the exact solution of the upwind rows (numpy). error = the '
                     f'largest |T - T_ref| / dT; tolerance {EXACT_TOLERANCE:g}.'),
        specs=_channel_runs, check=_check_channels),
    SelfTestCase(
        name='heat_fluid_plug_flow', label='Heat in fluids: plug flow from laminar_flow',
        description=(f'Stationary laminar_flow plug flow (slip y faces, inlet U = {PLUG_SPEED:.4g} m/s, started at '
                     f'the answer) in a {CELLS} x 10 cell channel, read by heat_fluid through {VELOCITY_COUPLING} '
                     '(exponential fitting), T held on x_lo / x_hi: T(x) against the exact profile at Pe = '
                     f'{PLUG_PECLET:g} in every cell; tolerance {PLUG_TOLERANCE:g} of the rise (the float32 lattice '
                     'velocity).'),
        specs=lambda: {'run': _plug_spec()}, check=_check_plug),
) + FEM_FLUID_SELFTEST_CASES   # triangles / tetrahedra (selftests_fluid_fem.py)
