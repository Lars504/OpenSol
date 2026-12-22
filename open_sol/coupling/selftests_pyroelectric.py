"""Self-tests of the pyroelectric effect (physics/potential/pyroelectric.py, coupling heat_electric_pyroelectric and the
piezoelectric solids): a two-layer plate open and shorted in electrostatics (triangles planar and axisymmetric with a
temperature_change feature, tetrahedra with a coupled heat), the current of a shorted and the voltage of an open
detector in electric_currents_transient, and the primary / secondary effect of a clamped and a free piezoelectric plate
(2D and 3D). Every field is uniform per layer, so linear elements are exact and only float32 storage remains. Specs
built fresh; registered by definitions_pyroelectric."""
import math

from ..core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, float32_value
from ..model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                          PhysicsSpec, SolverDefaultsSpec, StudySpec)

PYROELECTRIC = 'heat_electric_pyroelectric'   # = definitions_pyroelectric.PYROELECTRIC_TYPE.name (not imported)
_ELECTRIC, _HEAT, _SOLID = 'electric', 'heat', 'solid'
_T0 = 300.0                                   # K
_TOLERANCE = 1e-6                             # float32 material values and temperature changes (6e-8 each)


def _mesh(three_d, cell):
    if three_d:
        return MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')
    return MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=cell)


# ---- pyroelectric_layered_plate: two layers stacked along `axis` between plates ----
_LAYERS = {'lower': (2.0e-4, -2.0e-4, 40.0),  # thickness [m], p along the stack [C/(m^2 K)], eps_dc
           'upper': (1.0e-4, 5.0e-5, 10.0)}
_PLATE_CELL = 5e-5                            # m
_PLATE_WIDTH = 1e-4                           # m, each transverse side (axisymmetric: the radius)
_PLATE_RISE = 8.0                             # K
_PLATE_RUNS = {   # run -> (stack axis, geometry, plates)
    'triangles_open': ('x', 'planar', 'open'), 'triangles_shorted': ('x', 'planar', 'shorted'),
    'axisymmetric_shorted': ('y', 'axisymmetric', 'shorted'),
    'tetrahedra_open': ('z', '3d', 'open'), 'tetrahedra_shorted': ('z', '3d', 'shorted')}


def _stack_boxes(axis, axes, size):
    """GeometrySpecs of the two layers along `axis`, covering the window."""
    interface = _LAYERS['lower'][0]
    boxes = []
    for name, low, high in (('lower', 0.0, interface), ('upper', interface, size[axis])):
        params = {}
        for other in axes:
            params[f'{other}0'], params[f'{other}1'] = (low, high) if other == axis else (0.0, size[other])
        boxes.append(GeometrySpec(name, 'box' if len(axes) == 3 else 'rectangle', params))
    return boxes


def _plate_spec(run):
    """The stack with its lower plate at 0 V and the upper one floating (open) or at 0 V (shorted); tetrahedra: the
    temperature change comes from heat held at T0 + dT on both plates, else from a temperature_change feature."""
    axis, geometry, plates = _PLATE_RUNS[run]
    axes = 'xyz' if geometry == '3d' else 'xy'
    size = {other: _PLATE_WIDTH for other in axes}
    size[axis] = sum(layer[0] for layer in _LAYERS.values())
    upper = {'drive': 'floating'} if plates == 'open' else {'voltage': 0.0}
    settings = {'discretization': 'linear'}
    if geometry == 'axisymmetric':
        settings['geometry'] = geometry
    features = [FeatureSpec('lower_plate', 'voltage', [f'{axis}_lo'], {'voltage': 0.0}),
                FeatureSpec('upper_plate', 'voltage', [f'{axis}_hi'], upper)]
    electric = PhysicsSpec(_ELECTRIC, 'electrostatics', settings=settings, features=features)
    physics, couplings = [electric], []
    if geometry == '3d':
        physics.insert(0, PhysicsSpec(_HEAT, 'heat', settings={'T0': _T0, 'discretization': 'linear'}, features=[
            FeatureSpec('held', 'temperature', [f'{axis}_lo', f'{axis}_hi'], {'temperature': _T0 + _PLATE_RISE})]))
        couplings.append(CouplingSpec('pyro', PYROELECTRIC, _HEAT, _ELECTRIC))
    else:
        features.append(FeatureSpec('warm', 'temperature_change', ['all'], {'delta_T': _PLATE_RISE}))
    return ModelSpec(
        title=f'Self-test: two-layer pyroelectric plate ({run})',
        domain=DomainSpec(**{f'size_{other}': size[other] for other in axes}),
        geometry=_stack_boxes(axis, axes, size),
        materials=[MaterialSpec(f'{name}_layer', properties={f'pyroelectric_{axis}': coefficient, 'eps_dc': eps,
                                                             **({'k': 5.0} if geometry == '3d' else {})},
                                selection=[name])
                   for name, (_, coefficient, eps) in _LAYERS.items()],
        physics=physics, couplings=couplings, meshes=[_mesh(geometry == '3d', _PLATE_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _check_plate(results_by_name):
    """D uniform along the stack, E_i = (D - p_i dT) / eps_i. Open: D = 0, V(upper) - V(lower) = sum p_i dT d_i / eps_i.
    Shorted: D = sum(p_i dT d_i / eps_i) / sum(d_i / eps_i), the lower plate carries +D and the upper -D per area."""
    checks = SubChecks()
    drive = compliance = 0.0
    for thickness, coefficient, eps in _LAYERS.values():
        permittivity = EPS0 * float32_value(eps)
        drive += float32_value(coefficient) * _PLATE_RISE * thickness / permittivity
        compliance += thickness / permittivity
    for run, (_, geometry, plates) in _PLATE_RUNS.items():
        lower, upper = (results_by_name[run].result(_ELECTRIC, name) for name in ('lower_plate', 'upper_plate'))
        if plates == 'open':
            checks.add_relative(f'{run}_voltage', upper['voltage'], drive, _TOLERANCE)
            continue
        area = {'planar': _PLATE_WIDTH, 'axisymmetric': math.pi * _PLATE_WIDTH ** 2, '3d': _PLATE_WIDTH ** 2}[geometry]
        charge = drive / compliance * area
        checks.add_relative(f'{run}_lower_charge', lower['charge'], charge, _TOLERANCE)
        checks.add_relative(f'{run}_upper_charge', upper['charge'], -charge, _TOLERANCE)
    return checks.result()


# ---- pyroelectric_detector_transient: one insulating plate along x heated in time ----
_DETECTOR_LENGTH, _DETECTOR_CELL = 1e-4, 5e-5      # m
_DETECTOR_P, _DETECTOR_EPS = -2.0e-4, 40.0         # C/(m^2 K), relative permittivity
_DETECTOR_THICKNESS = 1e-3                         # m out of plane (triangles)
_DETECTOR_STEP, _DETECTOR_STEPS = 1e-3, 8          # s, steps
_DETECTOR_RISE = 0.5                               # K at the end of the feature's ramp (half the run), then back to 0
_DETECTOR_HEAT = {'rho': 5000.0, 'cp': 400.0, 'k': 5.0}   # kg/m^3, J/(kg K), W/(m K)
_DETECTOR_POWER = 2.0e6                            # W/m^3: 1 K/s, 1 mK per step
_LAG_ROWS = 3                                      # rows the transferred ramp needs to reach its constant slope
_DETECTOR_TOLERANCE = 1e-6                         # float32 p, eps, rho, cp, Q


def _detector_spec(run):
    """'shorted' / 'open' on triangles with a triangular temperature pulse of the feature; 'coupled' on tetrahedra with
    an insulated heat physics under a uniform source. Backward Euler: the slope of a linear ramp is exact per step."""
    three_d = run == 'coupled'
    size = {'size_x': _DETECTOR_LENGTH, 'size_y': _DETECTOR_CELL}
    if three_d:
        size['size_z'] = _DETECTOR_CELL
    duration = _DETECTOR_STEPS * _DETECTOR_STEP
    drive = {'drive': 'floating'} if run == 'open' else {'drive': 'voltage', 'voltage': 0.0}
    features = [FeatureSpec('front', 'terminal', ['x_lo'], drive), FeatureSpec('back', 'ground', ['x_hi'])]
    settings = {'time_step': _DETECTOR_STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear'}
    physics, couplings = [], []
    if three_d:
        physics.append(PhysicsSpec(_HEAT, 'heat', settings={
            'T0': _T0, 'time_mode': 'transient', 'time_step': _DETECTOR_STEP, 'discretization': 'linear'},
            features=[FeatureSpec('absorbed', 'heat_source', ['all'], {'Q': _DETECTOR_POWER})]))
        couplings.append(CouplingSpec('pyro', PYROELECTRIC, _HEAT, _ELECTRIC))
    else:
        settings['thickness'] = _DETECTOR_THICKNESS
        features.append(FeatureSpec('warm', 'temperature_change', ['all'], {
            'delta_T': _DETECTOR_RISE, 'waveform': f'PWL(0 0 {0.5 * duration!r} 1 {duration!r} 0)'}))
    physics.append(PhysicsSpec(_ELECTRIC, 'electric_currents_transient', settings=settings, features=features))
    return ModelSpec(
        title=f'Self-test: pyroelectric detector in time ({run})', domain=DomainSpec(**size),
        materials=[MaterialSpec('crystal', properties={'pyroelectric_x': _DETECTOR_P, 'eps_dc': _DETECTOR_EPS,
                                                       **(_DETECTOR_HEAT if three_d else {})}, selection=['all'])],
        physics=physics, couplings=couplings, meshes=[_mesh(three_d, _DETECTOR_CELL)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))


def _series(results, column):
    """(times, values) of a column of the 'front' terminal's table."""
    table = results.result(_ELECTRIC, 'front')
    time, index = (list(table['columns']).index(name) for name in ('time', column))
    return [float(row[time]) for row in table['rows']], [float(row[index]) for row in table['rows']]


def _check_detector(results_by_name):
    """Shorted: the current into the front plate (p along +x, into the crystal) is p A dT/dt on both slopes. Open: its
    voltage is -p dT(t) d / eps. Coupled: p A Q / (rho cp) once the transferred ramp is linear."""
    checks = SubChecks()
    p = float32_value(_DETECTOR_P)
    duration = _DETECTOR_STEPS * _DETECTOR_STEP
    slope = _DETECTOR_RISE / (0.5 * duration)
    middle = 0.5 * duration

    times, currents = _series(results_by_name['shorted'], 'current')
    amplitude = p * _DETECTOR_CELL * _DETECTOR_THICKNESS * slope
    checks.add('shorted_steps', len(times) >= _DETECTOR_STEPS, value=len(times))
    errors = [abs(current - (amplitude if time <= middle * (1.0 + 1e-9) else -amplitude)) / abs(amplitude)
              for time, current in zip(times, currents) if time > 0.0]
    checks.add_error('shorted_current', max(errors), _DETECTOR_TOLERANCE, expected=amplitude)

    times, voltages = _series(results_by_name['open'], 'voltage')
    peak = -p * _DETECTOR_RISE * _DETECTOR_LENGTH / (EPS0 * float32_value(_DETECTOR_EPS))
    errors = [abs(voltage - peak * (1.0 - abs(time - middle) / middle)) / abs(peak)
              for time, voltage in zip(times, voltages)]
    checks.add_error('open_voltage', max(errors), _DETECTOR_TOLERANCE, peak=peak)

    times, currents = _series(results_by_name['coupled'], 'current')
    heating = float32_value(_DETECTOR_POWER) / (float32_value(_DETECTOR_HEAT['rho'])
                                                * float32_value(_DETECTOR_HEAT['cp']))   # K/s
    amplitude = p * _DETECTOR_CELL ** 2 * heating
    steady = currents[_LAG_ROWS:]
    checks.add('coupled_steps', len(steady) >= 2, value=len(times))
    if steady:
        checks.add_error('coupled_current', max(abs(current - amplitude) for current in steady) / abs(amplitude),
                         _DETECTOR_TOLERANCE, expected=amplitude)
    return checks.result(shorted_slope=slope, coupled_heating=heating)


# ---- pyroelectric_piezoelectric_plate: the secondary effect of a solid that solves its strain ----
_SOLID_MATERIAL = {'youngs_modulus': 7e10, 'poisson_ratio': 0.25, 'alpha': 1e-5, 'eps_dc': 40.0}
_SOLID_P = -1.0e-4                                 # C/(m^2 K), at constant strain, along the plate normal
_SOLID_PIEZO = {'normal': 4.0, 'transverse': -1.0}  # C/m^2: e_nn and e_n,transverse
_SOLID_RISE = 8.0                                  # K
_SOLID_SIZE, _SOLID_CELL = 1e-4, 5e-5              # m
_SOLID_RUNS = {   # run -> (3D, clamped)
    'plane_strain_clamped': (False, True), 'plane_strain_free': (False, False),
    'tetrahedra_clamped': (True, True), 'tetrahedra_free': (True, False)}


def _piezo_plate_spec(run):
    """A plate polarised along its normal (2D: x; 3D: z), both electrodes at 0 V: rollers on every face (clamped) or on
    the lower ones only (free to expand)."""
    three_d, clamped = _SOLID_RUNS[run]
    axes, normal = ('xyz', 'z') if three_d else ('xy', 'x')
    faces = [f'{axis}_{side}' for axis in axes for side in (('lo', 'hi') if clamped else ('lo',))]
    row = 3 if three_d else 1
    names = {'normal': [f'piezo_e{row}{row}'], 'transverse': ['piezo_e31', 'piezo_e32'] if three_d else ['piezo_e12']}
    properties = {**_SOLID_MATERIAL, f'pyroelectric_{normal}': _SOLID_P,
                  **{name: _SOLID_PIEZO[part] for part, entries in names.items() for name in entries}}
    features = [FeatureSpec('sides', 'roller', faces),
                FeatureSpec('lower', 'electrode', [f'{normal}_lo'], {'connection': 'voltage', 'voltage': 0.0}),
                FeatureSpec('upper', 'electrode', [f'{normal}_hi'], {'connection': 'voltage', 'voltage': 0.0}),
                FeatureSpec('warm', 'temperature_change', ['all'], {'delta_T': _SOLID_RISE})]
    settings = {'piezoelectric': True, **({'discretization': 'linear'} if three_d else {})}
    mesh = _mesh(True, _SOLID_CELL) if three_d else MeshSpec(mode='uniform', dx=_SOLID_CELL)
    return ModelSpec(
        title=f'Self-test: pyroelectric charge of a piezoelectric plate ({run})',
        domain=DomainSpec(**{f'size_{axis}': _SOLID_SIZE for axis in axes}),
        materials=[MaterialSpec('ceramic', properties=properties, selection=['all'])],
        physics=[PhysicsSpec(_SOLID, 'solid_mechanics_3d' if three_d else 'solid_mechanics', settings=settings,
                             features=features)],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _check_piezo_plate(results_by_name):
    """Shorted (E = 0), so the lower electrode's charge per area is D = e S + p dT: clamped S = 0; free (no stress) S =
    alpha dT along every axis in 3D, (1 + nu) alpha dT in the plane of plane strain."""
    checks = SubChecks()
    p, alpha = float32_value(_SOLID_P), float32_value(_SOLID_MATERIAL['alpha'])
    for run, (three_d, clamped) in _SOLID_RUNS.items():
        strain = 0.0 if clamped else alpha * _SOLID_RISE * (1.0 if three_d else 1.0 + _SOLID_MATERIAL['poisson_ratio'])
        coupling = _SOLID_PIEZO['normal'] + (2.0 if three_d else 1.0) * _SOLID_PIEZO['transverse']
        charge = (coupling * strain + p * _SOLID_RISE) * _SOLID_SIZE ** (2 if three_d else 1)
        for name, sign in (('lower', 1.0), ('upper', -1.0)):
            checks.add_relative(f'{run}_{name}_charge', results_by_name[run].result(_SOLID, name)['Q'], sign * charge,
                                _TOLERANCE)
    return checks.result()


PYROELECTRIC_CASES = (
    SelfTestCase(
        name='pyroelectric_layered_plate',
        label='Pyroelectric effect: two-layer plate, open and shorted',
        description=(f'electrostatics of two pyroelectric layers between plates, {_PLATE_RISE:g} K warmer (triangles '
                     'planar and axisymmetric: temperature_change feature; tetrahedra: heat through '
                     'heat_electric_pyroelectric). Open: the voltage sum p_i dT d_i / eps_i of the floating plate; '
                     'shorted: the plate charge sum(p_i dT d_i / eps_i) / sum(d_i / eps_i) per area, + on the plate p '
                     f'points away from. Linear elements are exact; tolerance {_TOLERANCE:g} (float32 storage, not '
                     'calibrated).'),
        specs=lambda: {run: _plate_spec(run) for run in _PLATE_RUNS}, check=_check_plate),
    SelfTestCase(
        name='pyroelectric_detector_transient',
        label='Pyroelectric effect: detector current and voltage in time',
        description=('electric_currents_transient (backward Euler) of an insulating pyroelectric plate. Shorted, dT a '
                     'triangular pulse of a temperature_change feature: the current p A dT/dt on both slopes. Open: '
                     'the voltage p dT(t) d / eps. Shorted under a uniformly heated heat physics (1 mK per step, '
                     'tetrahedra): the current p A Q / (rho cp) after the first intervals. Exact per step; tolerance '
                     f'{_DETECTOR_TOLERANCE:g} (float32 material values, not calibrated).'),
        specs=lambda: {run: _detector_spec(run) for run in ('shorted', 'open', 'coupled')}, check=_check_detector),
    SelfTestCase(
        name='pyroelectric_piezoelectric_plate',
        label='Pyroelectric effect: primary and secondary charge of a piezoelectric plate',
        description=(f'Piezoelectric solid_mechanics (plane strain) and solid_mechanics_3d, {_SOLID_RISE:g} K warmer, '
                     'shorted electrodes: clamped plates carry the constant-strain charge p dT, free ones also the '
                     f'secondary part e : S of their thermal expansion. Exact linear fields; tolerance {_TOLERANCE:g} '
                     '(float32 storage, not calibrated).'),
        specs=lambda: {run: _piezo_plate_spec(run) for run in _SOLID_RUNS}, check=_check_piezo_plate),
)
