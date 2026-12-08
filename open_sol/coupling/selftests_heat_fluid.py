"""Self-tests of fluid_heat_fluid_velocity in 3D (fluid_flow_3d plug flow carrying heat along a duct, heat_fluid on
the flow mesh and on a finer mesh of its own, against the exact exponential profile) and of heat_flow_buoyancy (the
conduction-regime vertical slot: laminar_flow and fluid_flow_3d against the cubic Boussinesq profile, the two-way
stationary loop). Registered by definitions_heat_fluid.register / definitions_buoyancy.register; no physics
imports."""
import math

import numpy as np

from ..model.schema import STATIONARY_STUDY, SelfTestCase
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                          StudySpec)

VELOCITY_COUPLING = 'fluid_heat_fluid_velocity'   # = definitions_heat_fluid.VELOCITY_COUPLING (not imported)
BUOYANCY_COUPLING = 'heat_flow_buoyancy'          # = definitions_buoyancy.BUOYANCY_COUPLING
HEAT_FLUID_TYPE_NAME = 'heat_fluid'
FLUID_TYPE_NAME = 'laminar_flow'
FLUID_3D_TYPE_NAME = 'fluid_flow_3d'
FLUID, HEAT = 'fluid', 'heat_fluid'
RUN, SHARED, TWO_MESHES = 'run', 'shared_mesh', 'two_meshes'
CONDUCTIVITY = 0.6             # W/(m K)
DENSITY = 1000.0               # kg/m^3
HEAT_CAPACITY = 4000.0         # J/(kg K)
VISCOSITY = 1e-3               # Pa s
FLOW_SETTINGS = {'tolerance': 1e-6}

# ---- 3D duct: plug flow between slip faces from a velocity inlet (x_lo) to a pressure outlet (x_hi) ----
DUCT_CELL = 1e-6               # m, flow mesh (lattice Mach ~5e-3 at relaxation_time 1)
DUCT_CELLS = (24, 4, 4)
HEAT_CELL = 0.5e-6             # m, heat_fluid's own mesh in the two-mesh run
INFLOW_T, OUTFLOW_T = 293.15, 303.15   # K, held on x_lo / x_hi
DUCT_PECLET = 5.0              # rho cp U L / k
DUCT_LENGTH = DUCT_CELLS[0] * DUCT_CELL
DUCT_SPEED = DUCT_PECLET * CONDUCTIVITY / (DENSITY * HEAT_CAPACITY * DUCT_LENGTH)   # 0.03125 m/s
# uniform flow is a fixed point of the face rules (float32 lattice velocity ~1e-6 relative) and exponential fitting is
# exact at the cell centres of any uniform heat mesh; the interpolation of a uniform velocity is exact
DUCT_TOLERANCE = 1e-4          # of the rise

# ---- vertical slot: hot x_lo, cold x_hi (no-slip), periodic along y (and z), gravity -y ----
# conduction regime: u_x = 0 and T uniform along y, so T is exactly linear across and v . grad T = 0; the force
# rho beta g (T - T_ref) (T_ref the mean) balances mu v'' with v = 0 on the walls: v = A xi (1 - xi) (1 - 2 xi),
# xi = x / W, A = rho beta g dT W^2 / (12 mu), peak 0.0962 A at xi = 0.2113 (net flow 0: no mean pressure gradient)
SLOT_CELL = 2e-4               # m
SLOT_CELLS = 20                # across (W = 4 mm); 2 along y (and z)
SLOT_WIDTH = SLOT_CELLS * SLOT_CELL
SLOT_HOT, SLOT_COLD = 293.65, 292.65   # K
SLOT_EXPANSION = 2e-4          # 1/K
GRAVITY = 9.81                 # m/s^2, along -y
SLOT_AMPLITUDE = (DENSITY * SLOT_EXPANSION * GRAVITY * (SLOT_HOT - SLOT_COLD) * SLOT_WIDTH ** 2
                  / (12.0 * VISCOSITY))   # A ~2.6e-3 m/s: peak 2.5e-4 m/s, lattice u ~8e-3, Gr ~130
SLOT_PEAK = SLOT_AMPLITUDE * math.sqrt(3.0) / 18.0   # A max of xi (1 - xi) (1 - 2 xi)
# relative to the peak: 3-point central rows are exact for a cubic, halfway walls (TRT) second order; float32 T -
# T_ref (~3e-5 K of 1 K) and the steady march / coupling loop tolerances
SLOT_TOLERANCE = 5e-3
SLOT_STUDY = StudySpec(type=STATIONARY_STUDY, settings={'tolerance': 1e-6, 'max_iterations': 30})


def _material():
    return MaterialSpec('water', properties={'k': CONDUCTIVITY, 'rho': DENSITY, 'cp': HEAT_CAPACITY,
                                             'viscosity': VISCOSITY}, selection=['all'])


def _profile(distance):
    """Exact steady T [K] `distance` downstream of the duct inflow face (Peclet DUCT_PECLET)."""
    return INFLOW_T + (OUTFLOW_T - INFLOW_T) * np.expm1(DUCT_PECLET * distance / DUCT_LENGTH) / math.expm1(DUCT_PECLET)


def _duct_spec(heat_cell):
    """fluid_flow_3d plug flow (started at the answer) read by heat_fluid through fluid_heat_fluid_velocity; heat_fluid
    on the flow mesh (heat_cell None) or on its own uniform mesh of heat_cell."""
    flow_mesh = MeshSpec(name='flow_mesh', mode='uniform', dx=DUCT_CELL)
    meshes = [flow_mesh] if heat_cell is None else [flow_mesh, MeshSpec(name='heat_mesh', mode='uniform',
                                                                        dx=heat_cell)]
    return ModelSpec(
        title=f"Self-test: 3D plug flow carrying heat ({'one mesh' if heat_cell is None else 'two meshes'})",
        domain=DomainSpec(size_x=DUCT_LENGTH, size_y=DUCT_CELLS[1] * DUCT_CELL, size_z=DUCT_CELLS[2] * DUCT_CELL),
        materials=[_material()],
        physics=[PhysicsSpec(FLUID, FLUID_3D_TYPE_NAME, settings=dict(FLOW_SETTINGS), features=[
                     FeatureSpec('inlet', 'inlet_velocity', ['x_lo'], {'velocity': DUCT_SPEED}),
                     FeatureSpec('outlet', 'pressure', ['x_hi'], {'pressure': 0.0}),
                     FeatureSpec('slip', 'slip_wall', ['y_lo', 'y_hi', 'z_lo', 'z_hi']),
                     FeatureSpec('start', 'initial_velocity', ['all'],
                                 {'u_x': DUCT_SPEED, 'u_y': 0.0, 'u_z': 0.0, 'pressure': 0.0})],
                     mesh='flow_mesh'),
                 PhysicsSpec(HEAT, HEAT_FLUID_TYPE_NAME, settings={'T0': INFLOW_T}, features=[
                     FeatureSpec('inflow', 'temperature', ['x_lo'], {'temperature': INFLOW_T}),
                     FeatureSpec('outflow', 'temperature', ['x_hi'], {'temperature': OUTFLOW_T})],
                     mesh='flow_mesh' if heat_cell is None else 'heat_mesh')],
        couplings=[CouplingSpec('carried', VELOCITY_COUPLING, FLUID, HEAT)],
        meshes=meshes,
        study=StudySpec(type=STATIONARY_STUDY, settings={'tolerance': 1e-7, 'max_iterations': 20}))


def _duct_runs():
    return {SHARED: _duct_spec(None), TWO_MESHES: _duct_spec(HEAT_CELL)}


def _volume(results, name):
    data = results.volume(name)
    return np.asarray(data.values, dtype=np.float64), tuple(np.asarray(axis, dtype=np.float64) for axis in data.centres)


def _check_duct(results_by_name):
    """Largest |T - T_exact(x)| / dT over every heat cell, per run (the cell centres the results report)."""
    rise = OUTFLOW_T - INFLOW_T
    errors, shapes = {}, {}
    for name, cell in ((SHARED, DUCT_CELL), (TWO_MESHES, HEAT_CELL)):
        values, (x, _, _) = _volume(results_by_name[name], f'{HEAT}.T')
        expected_cells = tuple(int(round(count * DUCT_CELL / cell)) for count in DUCT_CELLS)
        if values.shape != expected_cells:
            raise ValueError(f'{name}: {HEAT}.T has the window shape {values.shape}, expected {expected_cells}')
        errors[name] = float(np.max(np.abs(values - _profile(x)[:, None, None]))) / rise
        shapes[name] = list(values.shape)
    worst = max(errors.values())
    middle = 0.5 * DUCT_LENGTH
    measured, (x, _, _) = _volume(results_by_name[TWO_MESHES], f'{HEAT}.T')
    index = int(np.argmin(np.abs(x - middle)))
    return {'measured': float(np.mean(measured[index])), 'expected': float(_profile(x[index])),
            'error': worst if math.isfinite(worst) else float('inf'), 'tolerance': DUCT_TOLERANCE,
            'details': {'relative_errors': errors, 'peclet': DUCT_PECLET, 'velocity_m_per_s': DUCT_SPEED,
                        'heat_cells': shapes}}


# ---- natural convection in the vertical slot ----
def _slot_spec(three_d):
    """Two-way natural convection in the slot: the flow (laminar_flow / fluid_flow_3d, walls on x, periodic y (z))
    carries heat_fluid's T (held hot on x_lo, cold on x_hi), whose buoyancy drives it."""
    periodic = [FeatureSpec('periodic_y', 'periodic', ['y_lo', 'y_hi'])]
    if three_d:
        periodic.append(FeatureSpec('periodic_z', 'periodic', ['z_lo', 'z_hi']))
    buoyancy = {'gravity_x': 0.0, 'gravity_y': -GRAVITY, 'expansion': SLOT_EXPANSION,
                'reference_temperature': 0.5 * (SLOT_HOT + SLOT_COLD)}
    if three_d:
        buoyancy['gravity_z'] = 0.0
    return ModelSpec(
        title=f"Self-test: natural convection in a vertical slot ({'3D' if three_d else '2D'})",
        domain=DomainSpec(size_x=SLOT_WIDTH, size_y=2.0 * SLOT_CELL, size_z=2.0 * SLOT_CELL if three_d else None),
        materials=[_material()],
        physics=[PhysicsSpec(FLUID, FLUID_3D_TYPE_NAME if three_d else FLUID_TYPE_NAME,
                             settings=dict(FLOW_SETTINGS), features=periodic),
                 PhysicsSpec(HEAT, HEAT_FLUID_TYPE_NAME, settings={'T0': 0.5 * (SLOT_HOT + SLOT_COLD)}, features=[
                     FeatureSpec('hot', 'temperature', ['x_lo'], {'temperature': SLOT_HOT}),
                     FeatureSpec('cold', 'temperature', ['x_hi'], {'temperature': SLOT_COLD})])],
        couplings=[CouplingSpec('carried', VELOCITY_COUPLING, FLUID, HEAT),
                   CouplingSpec('buoyancy', BUOYANCY_COUPLING, HEAT, FLUID, params=buoyancy)],
        mesh=MeshSpec(mode='uniform', dx=SLOT_CELL),
        study=SLOT_STUDY)


def _slot_profile(x):
    xi = x / SLOT_WIDTH
    return SLOT_AMPLITUDE * xi * (1.0 - xi) * (1.0 - 2.0 * xi)


def _slot_fields(results, three_d):
    """(u_x, u_y, (u_z), T as float64 arrays, x centres) of the slot."""
    if three_d:
        components = {}
        for name in ('u_x', 'u_y', 'u_z'):
            components[name], (x, _, _) = _volume(results, f'{FLUID}.{name}')
        temperature, _ = _volume(results, f'{HEAT}.T')
        return components, temperature, x
    components = {}
    for name in ('u_x', 'u_y'):
        data = results.field(f'{FLUID}.{name}')
        components[name] = np.asarray(data.values, dtype=np.float64)
        x = np.asarray(data.x_centers, dtype=np.float64)
    temperature = np.asarray(results.field(f'{HEAT}.T').values, dtype=np.float64)
    return components, temperature, x


def _slot_check(three_d):
    def check(results_by_name):
        """u_y against the cubic at the cell centres, u_x (and u_z) against 0, relative to the peak; T against the
        linear conduction profile relative to dT."""
        components, temperature, x = _slot_fields(results_by_name[RUN], three_d)
        if x.size != SLOT_CELLS:
            raise ValueError(f'expected {SLOT_CELLS} cells across the slot, got {x.size}')
        expanded = (slice(None),) + (None,) * (temperature.ndim - 1)
        expected = _slot_profile(x)[expanded]
        errors = {'u_y': float(np.max(np.abs(components['u_y'] - expected))) / SLOT_PEAK}
        for name in components:
            if name != 'u_y':
                errors[name] = float(np.max(np.abs(components[name]))) / SLOT_PEAK
        linear = SLOT_HOT + (SLOT_COLD - SLOT_HOT) * x / SLOT_WIDTH
        errors['T'] = float(np.max(np.abs(temperature - linear[expanded]))) / (SLOT_HOT - SLOT_COLD)
        worst = max(errors.values())
        peak_index = int(np.argmax(_slot_profile(x)))
        return {'measured': float(np.mean(components['u_y'][peak_index])),
                'expected': float(_slot_profile(x)[peak_index]),
                'error': worst if math.isfinite(worst) else float('inf'), 'tolerance': SLOT_TOLERANCE,
                'details': {'relative_errors': errors, 'amplitude_m_per_s': SLOT_AMPLITUDE,
                            'grashof': DENSITY ** 2 * SLOT_EXPANSION * GRAVITY * (SLOT_HOT - SLOT_COLD)
                            * SLOT_WIDTH ** 3 / VISCOSITY ** 2}}
    return check


HEAT_FLUID_COUPLING_CASES = (
    SelfTestCase(
        name='heat_fluid_plug_flow_3d', label='Heat in fluids: 3D plug flow from fluid_flow_3d, one and two meshes',
        description=(f'Stationary fluid_flow_3d plug flow (slip y and z faces, inlet U = {DUCT_SPEED:.4g} m/s on '
                     f'x_lo, pressure outlet, started at the answer) in a {DUCT_CELLS[0]} x {DUCT_CELLS[1]} x '
                     f'{DUCT_CELLS[2]} duct of {DUCT_CELL * 1e6:g} um cells, read by heat_fluid through '
                     f'{VELOCITY_COUPLING} (exponential fitting), T held at {INFLOW_T:g} K on x_lo and '
                     f'{OUTFLOW_T:g} K on x_hi: T against T_in + dT (e^(Pe x / L) - 1) / (e^Pe - 1) (Pe = '
                     f'{DUCT_PECLET:g}) in every heat cell. Runs shared_mesh (heat_fluid on the flow mesh) and '
                     f'two_meshes (heat_fluid on its own {HEAT_CELL * 1e6:g} um mesh: velocity interpolated, fluid '
                     'cells from the painted viscosity). error = the largest |T - T_exact| / dT; tolerance '
                     f'{DUCT_TOLERANCE:g} (the float32 lattice velocity; the scheme is exact at the cell centres).'),
        specs=_duct_runs, check=_check_duct),
)

BUOYANCY_CASES = tuple(
    SelfTestCase(
        name=f'natural_convection_slot{suffix}', label=f'Natural convection: conduction-regime vertical slot ({label})',
        description=(f'Stationary two-way natural convection: {flow} (no-slip x faces, periodic {periodic}) and '
                     f'heat_fluid (T held at {SLOT_HOT:g} K on x_lo, {SLOT_COLD:g} K on x_hi) coupled by '
                     f'{VELOCITY_COUPLING} and {BUOYANCY_COUPLING} (beta = {SLOT_EXPANSION:g} 1/K, g = {GRAVITY:g} '
                     f'm/s^2 along -y, T_ref the mean) in a slot of {SLOT_CELLS} cells of {SLOT_CELL * 1e3:g} mm '
                     f'across (water). Conduction regime: T stays linear across and the force rho beta g (T - T_ref) '
                     'balances the viscous term, v = A xi (1 - xi) (1 - 2 xi), A = rho beta g dT W^2 / (12 mu) = '
                     f'{SLOT_AMPLITUDE:.4g} m/s. error = the largest of |u_y - v| and |u_x|, |u_z| over the peak, '
                     f'|T - T_linear| / dT; tolerance {SLOT_TOLERANCE:g} (halfway walls, float32 T - T_ref, the '
                     'steady march and fixed-point tolerances).'),
        specs=(lambda three_d=three_d: {RUN: _slot_spec(three_d)}), check=_slot_check(three_d))
    for suffix, label, flow, periodic, three_d in (
        ('', '2D laminar_flow', FLUID_TYPE_NAME, 'y', False),
        ('_3d', '3D fluid_flow_3d', FLUID_3D_TYPE_NAME, 'y and z', True)))
