"""Self-tests of heat_fluid on triangles and tetrahedra (solver_fluid_fem.py, P1 with edge-based exponential
fitting): the 1D advection-diffusion channel at Peclet 1, 10 and 50 against the exact exponential profile at probe
nodes, and plug flow along an axisymmetric pipe. Feature results (probes) only; appended to
selftests_fluid.FLUID_SELFTEST_CASES."""
import math

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

HEAT_FLUID_TYPE_NAME = 'heat_fluid'   # = definition_fluid.HEAT_FLUID_TYPE_NAME (selftests never import definitions)
PHYSICS_NAME = 'heat_fluid'
UM = 1e-6
CONDUCTIVITY = 0.6             # W/(m K)
DENSITY = 1000.0               # kg/m^3
HEAT_CAPACITY = 4000.0         # J/(kg K)
INFLOW_T, OUTFLOW_T = 293.15, 303.15   # K
LENGTH = 20.0 * UM             # channel along x (pipe: along y)
ELEMENT = 1.0 * UM             # uniform element size (tetrahedra: builtin Kuhn cubes, probes on their nodes)
TRIANGLE_WIDTH = 4.0 * UM
TETRAHEDRON_SIDE = 2.0 * UM    # y and z extent of the tetrahedra channel
PECLETS = (1.0, 10.0, 50.0)    # rho cp U L / k: element Peclet up to 2.5 (central Galerkin would oscillate)
PROBE_FRACTIONS = (0.25, 0.5, 0.75, 0.9, 0.95)   # of LENGTH downstream (multiples of ELEMENT: Kuhn nodes)
# uniform u, constant k, no source, insulated faces parallel to u: every edge term of the edge-based exponential
# fitting vanishes on T = a + b e^(rho cp u . x / k) on any mesh (and the r-weighted stiffness keeps the axial
# divergence 0), so the nodal values are exact; float64 SuperLU, float32 T (~2e-6 of the 10 K rise)
EXACT_TOLERANCE = 1e-5
PIPE_RADIUS = 5.0 * UM         # x = r (axis on x_lo), wall x_hi insulated
PIPE_PECLET = 10.0


def _speed(peclet):
    return peclet * CONDUCTIVITY / (DENSITY * HEAT_CAPACITY * LENGTH)


def _profile(distance, peclet):
    return INFLOW_T + (OUTFLOW_T - INFLOW_T) * math.expm1(peclet * distance / LENGTH) / math.expm1(peclet)


def _probe_name(fraction):
    return f'probe_{int(round(fraction * 100)):02d}'


def _probes(axis, centre):
    """(GeometrySpecs of point probes at PROBE_FRACTIONS along `axis` ('x' | 'y'), the other coordinates `centre`
    {coordinate: value}, their temperature_probe features)."""
    points = [GeometrySpec(f'{_probe_name(fraction)}_point', 'point', {axis: fraction * LENGTH, **centre})
              for fraction in PROBE_FRACTIONS]
    features = [FeatureSpec(_probe_name(fraction), 'temperature_probe', [f'{_probe_name(fraction)}_point'])
                for fraction in PROBE_FRACTIONS]
    return points, features


def _material():
    return MaterialSpec('liquid', properties={'k': CONDUCTIVITY, 'rho': DENSITY, 'cp': HEAT_CAPACITY},
                        selection=['all'])


def _channel_spec(kind, peclet):
    """Channel along x on triangles (L x W) or builtin tetrahedra (L x S x S): uniform velocity feature, T held on
    x_lo / x_hi, insulated sides, probes on the centre line."""
    if kind == TRIANGLE_MESH:
        domain = DomainSpec(size_x=LENGTH, size_y=TRIANGLE_WIDTH)
        centre = {'y': 0.5 * TRIANGLE_WIDTH}
        mesh = MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=ELEMENT)
    else:
        domain = DomainSpec(size_x=LENGTH, size_y=TETRAHEDRON_SIDE, size_z=TETRAHEDRON_SIDE)
        centre = {'y': 0.5 * TETRAHEDRON_SIDE, 'z': 0.5 * TETRAHEDRON_SIDE}
        mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=ELEMENT, mesher='builtin')
    points, probes = _probes('x', centre)
    return ModelSpec(
        title=f'Self-test: heat_fluid advection-diffusion on {kind} (Pe {peclet:g})',
        domain=domain,
        geometry=points,
        materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_FLUID_TYPE_NAME, settings={'T0': INFLOW_T}, features=[
            FeatureSpec('flow', 'velocity', ['all'], {'u_x': _speed(peclet), 'u_y': 0.0, 'u_z': 0.0}),
            FeatureSpec('inflow', 'temperature', ['x_lo'], {'temperature': INFLOW_T}),
            FeatureSpec('outflow', 'temperature', ['x_hi'], {'temperature': OUTFLOW_T}),
            *probes])],
        meshes=[mesh],
        study=StudySpec(type=STATIONARY_STUDY))


def _run_name(peclet):
    return f'peclet_{int(peclet)}'


def _channel_runs(kind):
    return lambda: {_run_name(peclet): _channel_spec(kind, peclet) for peclet in PECLETS}


def _probe_value(results, feature):
    """Last sample of a temperature probe [K] (NaN when empty)."""
    values = np.asarray(results.result(PHYSICS_NAME, feature)['values'], dtype=np.float64)
    return float(values[-1]) if values.size else math.nan


def _probe_errors(results, peclet):
    """{probe: |T - T_exact| / dT}."""
    rise = OUTFLOW_T - INFLOW_T
    return {_probe_name(fraction): abs(_probe_value(results, _probe_name(fraction))
                                       - _profile(fraction * LENGTH, peclet)) / rise
            for fraction in PROBE_FRACTIONS}


def _check_channels(results_by_name):
    """Largest probe error over the Peclet runs, relative to dT."""
    errors = {_run_name(peclet): _probe_errors(results_by_name[_run_name(peclet)], peclet) for peclet in PECLETS}
    values = [value for by_probe in errors.values() for value in by_probe.values()]
    worst = max(values) if all(math.isfinite(value) for value in values) else float('inf')
    middle, run = PROBE_FRACTIONS[1], _run_name(PECLETS[1])
    return {'measured': _probe_value(results_by_name[run], _probe_name(middle)),
            'expected': _profile(middle * LENGTH, PECLETS[1]), 'error': worst, 'tolerance': EXACT_TOLERANCE,
            'details': {'relative_errors': errors, 'element_peclets': [peclet * ELEMENT / LENGTH
                                                                       for peclet in PECLETS]}}


def _pipe_spec():
    """Axisymmetric (r, z) pipe of radius PIPE_RADIUS (x = r from the axis, y along the pipe) on triangles: plug flow
    u_y from the velocity feature, T held on y_lo / y_hi, insulated wall; probes at r = R / 2."""
    points, probes = _probes('y', {'x': 0.5 * PIPE_RADIUS})
    return ModelSpec(
        title='Self-test: heat_fluid plug flow in an axisymmetric pipe',
        domain=DomainSpec(size_x=PIPE_RADIUS, size_y=LENGTH),
        geometry=points,
        materials=[_material()],
        physics=[PhysicsSpec(PHYSICS_NAME, HEAT_FLUID_TYPE_NAME, settings={'T0': INFLOW_T, 'geometry': 'axisymmetric'},
                             features=[
                                 FeatureSpec('flow', 'velocity', ['all'],
                                             {'u_x': 0.0, 'u_y': _speed(PIPE_PECLET), 'u_z': 0.0}),
                                 FeatureSpec('inflow', 'temperature', ['y_lo'], {'temperature': INFLOW_T}),
                                 FeatureSpec('outflow', 'temperature', ['y_hi'], {'temperature': OUTFLOW_T}),
                                 *probes])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=ELEMENT)],
        study=StudySpec(type=STATIONARY_STUDY))


def _check_pipe(results_by_name):
    errors = _probe_errors(results_by_name['run'], PIPE_PECLET)
    worst = max(errors.values()) if all(math.isfinite(value) for value in errors.values()) else float('inf')
    middle = PROBE_FRACTIONS[1]
    return {'measured': _probe_value(results_by_name['run'], _probe_name(middle)),
            'expected': _profile(middle * LENGTH, PIPE_PECLET), 'error': worst, 'tolerance': EXACT_TOLERANCE,
            'details': {'relative_errors': errors, 'peclet': PIPE_PECLET}}


def _channel_description(kind, shape):
    return (f'Stationary heat_fluid on {kind} ({shape}, {ELEMENT / UM:g} um elements, k = {CONDUCTIVITY:g}, rho cp = '
            f'{DENSITY * HEAT_CAPACITY:g}) with a uniform velocity feature along x at Pe = rho cp U L / k in '
            f'{", ".join(f"{peclet:g}" for peclet in PECLETS)} (one run each; element Peclet up to '
            f'{max(PECLETS) * ELEMENT / LENGTH:g}), T held at {INFLOW_T:g} K on x_lo and {OUTFLOW_T:g} K on x_hi: '
            'probe nodes at x / L in ' + ', '.join(f'{fraction:g}' for fraction in PROBE_FRACTIONS)
            + ' against T_in + dT (e^(Pe x / L) - 1) / (e^Pe - 1). Edge-based exponential fitting is exact at the '
            f'nodes for uniform u and k on any mesh. error = the largest |T - T_exact| / dT; tolerance '
            f'{EXACT_TOLERANCE:g} (float32 T).')


FEM_FLUID_SELFTEST_CASES = (
    SelfTestCase(
        name='heat_fluid_fem_triangles', label='Heat in fluids: advection-diffusion on triangles (Pe 1-50)',
        description=_channel_description('triangles', f'{LENGTH / UM:g} x {TRIANGLE_WIDTH / UM:g} um'),
        specs=_channel_runs(TRIANGLE_MESH), check=_check_channels),
    SelfTestCase(
        name='heat_fluid_fem_tetrahedra', label='Heat in fluids: advection-diffusion on tetrahedra (Pe 1-50)',
        description=_channel_description('builtin tetrahedra', f'{LENGTH / UM:g} x {TETRAHEDRON_SIDE / UM:g} x '
                                                               f'{TETRAHEDRON_SIDE / UM:g} um'),
        specs=_channel_runs(TETRAHEDRON_MESH), check=_check_channels),
    SelfTestCase(
        name='heat_fluid_fem_axisymmetric_pipe', label='Heat in fluids: plug flow in an axisymmetric pipe',
        description=(f'Stationary axisymmetric heat_fluid on triangles: a pipe of radius {PIPE_RADIUS / UM:g} um '
                     f'and length {LENGTH / UM:g} um (x = r, the axis on x_lo, insulated wall), plug flow u_y at Pe = '
                     f'{PIPE_PECLET:g} from the velocity feature, T held on y_lo / y_hi: probe nodes at r = R / 2 '
                     'against the exact exponential profile along the axis (the r-weighted edge weights keep the '
                     f'scheme exact for axial flow). error = the largest |T - T_exact| / dT; tolerance '
                     f'{EXACT_TOLERANCE:g}.'),
        specs=lambda: {'run': _pipe_spec()}, check=_check_pipe),
)
