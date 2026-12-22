"""Analytic self-tests of the prescribed currents (definition_boundary_currents / boundary_currents.py) of
electric_currents_ac and electric_currents_transient on a handful of elements. A lossy dielectric slab of length L and
area A, sigma + j omega eps0 eps = Y, between a face with the prescribed density J and a grounded one: V = J L / Y on
the fed face, I = J A, S = V I* / 2. AC: planar triangles as the half under a symmetry plane (current and power of the
whole slab), Kuhn tetrahedra (quadratic), axisymmetric triangles (along z: A = pi R^2, the ring-weighted load). The
sheet source on the outline of the object filling 0 < x < L / 2, both y faces symmetry planes (its outline there carries
nothing): J enters at x = 0 and at L / 2, V(L / 2) = J L / Y, V(0) = 3 J L / (2 Y), their mean 5 J L / (4 Y), I = 2 J A;
the loss (J^2 + 4 J^2) L A / 2 Re(1 / Y) / 2 equals Re S. A volume source q beside a terminal at V0: V = V0 (1 - x / L)
+ q x (L - x) / (2 Y), its mean V0 / 2 + q L^2 / (12 Y), the terminal current V0 Y A / L - q L A / 2, and the admittance
matrix Y A / L with the source off. Transient: C dV/dt + G V = J A s(t) stepped by the solver's scheme on the run's own
times (exact: V is linear in x), backward Euler with an ideal-edged PULSE on planar triangles (its numerical
dissipation sum C (V_n+1 - V_n)^2 / 2), BDF2 on tetrahedra, and the stationary start V = J L / sigma, which must stay
flat, on axisymmetric triangles. The same sheet in electric_currents (DC):
the ground current. V lies in the element space in every run, so the checks are round-off tight (uncalibrated: _EXACT of
selftests_ac / selftests_transient). Specs built fresh, cpu backend; registered by
definition_ac and definition_transient."""
import math

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_ac import _EXACT, _PHYSICS, _admittivity, _derived, _ground_current, _matrix_feature, _spec, _terminal
from .selftests_transient import _EXACT as _TRANSIENT_EXACT
from .selftests_transient import _derived as _transient_derived
from .selftests_transient import _spec as _transient_spec
from .selftests_transient import _table

_LENGTH, _WIDTH = 2e-3, 1e-3         # m: along the current, across it (planar half / full width, 3D square, radius R)
_THICKNESS = 5e-3                    # m out of plane (planar)
_ELEMENT = 1e-3                      # m
_SIGMA, _EPS = 1e-3, 10.0            # S/m, 1
_FREQUENCY = 1e6                     # Hz: omega eps0 eps = 0.56 sigma
_DENSITY, _PHASE = 2.0, 30.0         # A/m^2 peak, deg
_VOLUME_DENSITY, _VOLTAGE = 3e3, 1.0   # A/m^3 peak (at _PHASE), V of the terminal beside it
_FEED = 'feed'


def _mesh(three_d):
    return (MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_ELEMENT, mesher='builtin')
            if three_d else MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT))


def _slab(kind) -> tuple:
    """(window size, fed face, grounded face, whole-device area [m^2] of one drawn slab) of 'planar', 'tetrahedra' or
    'axisymmetric' (the current along z)."""
    return {'planar': ((_LENGTH, _WIDTH), 'x_lo', 'x_hi', _WIDTH * _THICKNESS),
            'tetrahedra': ((_LENGTH, _WIDTH, _WIDTH), 'x_lo', 'x_hi', _WIDTH * _WIDTH),
            'axisymmetric': ((_WIDTH, _LENGTH), 'y_lo', 'y_hi', math.pi * _WIDTH ** 2)}[kind]


def _settings(kind, order) -> dict:
    return {'discretization': order,
            **({'geometry': 'axisymmetric'} if kind == 'axisymmetric' else {'thickness': _THICKNESS})}


def _material():
    return [MaterialSpec('lossy', properties={'sigma_dc': _SIGMA, 'eps_dc': _EPS}, selection=['all'])]


# ---- currents_ac_boundary_current ----
_AC_SLABS = {'planar_half': ('planar', 'linear'), 'tetrahedra': ('tetrahedra', 'quadratic'),
             'axisymmetric': ('axisymmetric', 'linear')}


def _ac_specs() -> dict:
    density = {'current_density': _DENSITY, 'phase': _PHASE}
    specs = {}
    for run, (kind, order) in _AC_SLABS.items():
        size, fed, grounded, _ = _slab(kind)
        features = [FeatureSpec(_FEED, 'current_density', [fed], density), FeatureSpec('ground', 'ground', [grounded])]
        if run == 'planar_half':
            features.append(FeatureSpec('mirror', 'symmetry', ['y_lo'], {}))
        specs[run] = _spec(f'AC currents: slab fed by a prescribed current density ({run})', size, features,
                           _mesh(kind == 'tetrahedra'), _material(),
                           settings={'frequency': _FREQUENCY, **_settings(kind, order)})
    size = (_LENGTH, _WIDTH)
    settings = {'frequency': _FREQUENCY, **_settings('planar', 'quadratic')}
    specs['sheet'] = _spec(
        'AC currents: sheet current on an object outline', size,
        [FeatureSpec(_FEED, 'current_density', ['block'], density), FeatureSpec('ground', 'ground', ['x_hi']),
         FeatureSpec('mirror', 'symmetry', ['y_lo', 'y_hi'], {})], _mesh(False), _material(),
        geometry=[GeometrySpec('block', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 0.5 * _LENGTH, 'y1': _WIDTH})],
        settings=settings)
    specs['volume'] = _spec(
        'AC currents: volume current source beside a terminal', size,
        [FeatureSpec(_FEED, 'current_source', ['all'], {'current_density': _VOLUME_DENSITY, 'phase': _PHASE}),
         FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': _VOLTAGE}),
         FeatureSpec('ground', 'ground', ['x_hi']), _matrix_feature()], _mesh(False), _material(), settings=settings)
    return specs


def _phasor(result, key):
    return complex(float(result[f'{key}_re']), float(result[f'{key}_im']))


def _check_source(checks, run, results, voltage, current) -> complex:
    """The source's mean potential, current and S = V I* / 2 against the closed form; returns the expected S."""
    result = results.result(_PHYSICS, _FEED)
    apparent = 0.5 * voltage * current.conjugate()
    for name, measured, expected in (('voltage', _phasor(result, 'voltage'), voltage),
                                     ('current', _phasor(result, 'current'), current),
                                     ('power', complex(float(result['power']), float(result['reactive_power'])),
                                      apparent)):
        checks.add_error(f'{run}_{name}', abs(measured - expected) / abs(expected), _EXACT,
                         measured=[measured.real, measured.imag], expected=[expected.real, expected.imag])
    return apparent


def _check_ac(results_by_name):
    """Module header: V, I, S of the source, the ground current - I, joule_loss = the fed power; the terminal current
    and the admittance matrix beside the volume source."""
    admittivity = _admittivity(_SIGMA, _EPS, _FREQUENCY)
    phasor = complex(math.cos(math.radians(_PHASE)), math.sin(math.radians(_PHASE)))
    density = _DENSITY * phasor
    checks = SubChecks()
    for run, results in results_by_name.items():
        if run == 'volume':
            area, source = _WIDTH * _THICKNESS, _VOLUME_DENSITY * phasor
            fed = source * _LENGTH * area
            power = _check_source(checks, run, results,
                                  0.5 * _VOLTAGE + source * _LENGTH ** 2 / (12.0 * admittivity), fed).real
            admittance = admittivity * area / _LENGTH
            _, current, terminal_power = _terminal(results, 'drive')
            expected = _VOLTAGE * admittance - 0.5 * fed
            checks.add_error(f'{run}_terminal_current', abs(current - expected) / abs(expected), _EXACT)
            matrix = results.result(_PHYSICS, 'matrix')
            measured = complex(float(matrix['conductance'][0][0]),
                               2.0 * math.pi * _FREQUENCY * float(matrix['capacitance'][0][0]))
            checks.add_error(f'{run}_matrix_source_off', abs(measured - admittance) / abs(admittance), _EXACT)
            power += terminal_power
            total = current + fed
        elif run == 'sheet':   # two y mirror planes: the unfolded sheets are 4 drawn ones
            total = 2.0 * density * 4.0 * _WIDTH * _THICKNESS
            power = _check_source(checks, run, results, 1.25 * density * _LENGTH / admittivity, total).real
        else:
            area = _slab(_AC_SLABS[run][0])[3] * (2.0 if run == 'planar_half' else 1.0)
            total = density * area
            power = _check_source(checks, run, results, density * _LENGTH / admittivity, total).real
        checks.add_error(f'{run}_current_balance', abs(_ground_current(results, 'ground') + total) / abs(total), _EXACT)
        checks.add_relative(f'{run}_joule_loss', _derived(results, 'joule_loss'), power, _EXACT)
    return checks.result(voltage=[(density * _LENGTH / admittivity).real, (density * _LENGTH / admittivity).imag])


# ---- currents_transient_boundary_current ----
# run -> (kind, scheme, initial)
_TIME_RUNS = {'pulse_planar': ('planar', 'backward_euler', 'rest'), 'bdf2_tetrahedra': ('tetrahedra', 'bdf2', 'rest'),
              'stationary_axisymmetric': ('axisymmetric', 'backward_euler', 'stationary')}
_STEPS = 5                           # time_step = tau / _STEPS over the duration tau = eps0 eps / sigma
_PULSE = (0.33, 0.41)                # x tau: delay and width of the ideal-edged PULSE (landing steps)


def _tau() -> float:
    return EPS0 * float32_value(_EPS) / float32_value(_SIGMA)


def _pulse_text() -> str:
    delay, width = (fraction * _tau() for fraction in _PULSE)
    return f'PULSE(0 1 {delay:.17g} 0 0 {width:.17g} 1)'


def _time_specs() -> dict:
    specs = {}
    for run, (kind, scheme, initial) in _TIME_RUNS.items():
        size, fed, grounded, _ = _slab(kind)
        waveform = _pulse_text() if run == 'pulse_planar' else ''
        specs[run] = _transient_spec(
            f'Transient currents: slab fed by a prescribed current density ({run})', size,
            [FeatureSpec(_FEED, 'current_density', [fed], {'current_density': _DENSITY, 'waveform': waveform}),
             FeatureSpec('ground', 'ground', [grounded])], _mesh(kind == 'tetrahedra'), _material(), [],
            {'time_step': _tau() / _STEPS, 'time_scheme': scheme, 'initial': initial, **_settings(kind, 'linear')},
            _tau())
    return specs


def _charging(times, currents, scheme, conductance, capacitance) -> list:
    """V per time of C dV/dt + G V = I(t) from rest, stepped as the solver does (BDF2 from the third step on)."""
    from ...core.time_stepping import bdf_coefficients   # lazy: selftests import no numerics at module level
    voltages = [0.0]
    for n in range(1, len(times)):
        dt = times[n] - times[n - 1]
        previous = times[n - 1] - times[n - 2] if scheme == 'bdf2' and n >= 3 else None
        c0, weight, weight_previous = bdf_coefficients(dt, previous, scheme)
        history = weight * voltages[-1] + (weight_previous * voltages[-2] if weight_previous else 0.0)
        voltages.append((currents[n] + capacitance * history / dt) / (conductance + capacitance * c0 / dt))
    return voltages


def _check_time(results_by_name):
    """Module header: the V, I and power series of the source, the ground current - I, the backward-Euler numerical
    dissipation of the pulse run and the pulse edges landed on."""
    from ...core.circuit_sources import parse_source   # lazy: selftests import no numerics at module level
    checks = SubChecks()
    for run, results in results_by_name.items():
        kind, scheme, initial = _TIME_RUNS[run]
        area = _slab(kind)[3]
        conductance = float32_value(_SIGMA) * area / _LENGTH
        capacitance = EPS0 * float32_value(_EPS) * area / _LENGTH
        fed = _DENSITY * area
        times, table = _table(results, _FEED)
        if run == 'pulse_planar':
            source = parse_source(_pulse_text().split(), 'pulse')
            currents = [fed * source.at(time) for time in times]
            corners = [fraction * _tau() for fraction in (_PULSE[0], sum(_PULSE))]
            checks.add(f'{run}_lands_on_edges', all(min(abs(time - corner) for time in times) <= 1e-12 * _tau()
                                                    for corner in corners), value=corners)
        else:
            currents = [fed if initial == 'stationary' else 0.0] + [fed] * (len(times) - 1)
        voltages = ([fed / conductance] * len(times) if initial == 'stationary'
                    else _charging(times, currents, scheme, conductance, capacitance))
        scale = max(abs(voltage) for voltage in voltages)
        _, ground = _table(results, 'ground')
        for name, measured, expected, size in (
                ('voltage', table['voltage'], voltages, scale), ('current', table['current'], currents, fed),
                ('power', table['power'], [v * i for v, i in zip(voltages, currents)], scale * fed),
                ('ground_current', ground['current'], [-current for current in currents], fed)):
            checks.add_error(f'{run}_{name}', max(abs(a - b) for a, b in zip(measured, expected)) / size,
                             _TRANSIENT_EXACT, steps=len(times) - 1)
        if run == 'pulse_planar':
            lost = 0.5 * capacitance * sum((b - a) ** 2 for a, b in zip(voltages, voltages[1:]))
            checks.add_relative(f'{run}_numerical_dissipation', _transient_derived(results, 'numerical_dissipation'),
                                lost, _TRANSIENT_EXACT)
    return checks.result(relaxation_time=_tau())


# ---- currents_dc_outline_symmetry ----
_OUTLINE_TOLERANCE = 1e-9


def _outline_specs():
    specs = {}
    for name, three_d in (('triangles', False), ('tetrahedra', True)):
        depth = {'z0': 0.0, 'z1': _WIDTH} if three_d else {}
        sides = ['y_lo', 'y_hi', *(('z_lo', 'z_hi') if three_d else ())]
        specs[name] = ModelSpec(
            title=f'Self-test: DC current density on an outline between symmetry planes ({name})',
            domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH, **({'size_z': _WIDTH} if three_d else {})),
            geometry=[GeometrySpec('half', 'box' if three_d else 'rectangle', {
                'x0': 0.0, 'x1': 0.5 * _LENGTH, 'y0': 0.0, 'y1': _WIDTH, **depth})],
            materials=[MaterialSpec('metal', properties={'sigma_dc': _SIGMA}, selection=['all'])],
            physics=[PhysicsSpec('electric_currents', 'electric_currents', features=[
                FeatureSpec(_FEED, 'current_density', ['half'], {'current_density': _DENSITY}),
                FeatureSpec('ground', 'voltage', ['x_hi'], {'voltage': 0.0}),
                FeatureSpec('mirrors', 'symmetry', sides)])],
            meshes=[_mesh(three_d)], solver_defaults=SolverDefaultsSpec(backend='cpu'),
            study=StudySpec(type=STATIONARY_STUDY))
    return specs


def _check_outline(results_by_name):
    """The outline feeds at x = 0 and x = L / 2 only: -I(ground) = 2 J A x 2 per plane."""
    checks = SubChecks()
    for name, results in results_by_name.items():
        area = 16.0 * _WIDTH ** 2 if name == 'tetrahedra' else 4.0 * _WIDTH
        checks.add_relative(f'{name}_ground_current', -float(results.result('electric_currents', 'ground')['current']),
                            2.0 * _DENSITY * area, _OUTLINE_TOLERANCE)
    return checks.result()


BOUNDARY_CURRENT_DC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_dc_outline_symmetry',
        label='Electric currents: current density on an object outline that ends on symmetry planes',
        description=('electric_currents on triangles and tetrahedra: current_density on the outline of an object that '
                     'spans the window between symmetry planes. The parts of the outline in the planes carry nothing '
                     '(the object continues there): the ground takes the current of the two other sides, '
                     f'within {_OUTLINE_TOLERANCE:g}. The rule is shared with surface_charge and the heat '
                     'flux (definition_helpers.make_apply_inward_flux).'),
        specs=_outline_specs, check=_check_outline),
)
BOUNDARY_CURRENT_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_boundary_current',
        label='Electric currents AC: prescribed current density and volume source',
        description=(f'electric_currents_ac: a lossy dielectric (sigma_dc {_SIGMA:g} S/m, eps_dc {_EPS:g}) of '
                     f'{_LENGTH * 1e3:g} mm at {_FREQUENCY:g} Hz fed by current_density {_DENSITY:g} A/m^2 at '
                     f'{_PHASE:g} deg against a ground: V = J L / (sigma + j omega eps0 eps), I = J A, '
                     'S = V I* / 2 on planar triangles (the half under a symmetry plane), tetrahedra and axisymmetric '
                     'triangles; as a sheet on an object outline between two symmetry planes (mean V = 5 J L / (4 Y)); '
                     'a volume current_source beside a 1 V terminal, whose admittance_matrix keeps it off. Current '
                     f'balance and joule_loss = the fed power. Exact to {_EXACT:g} (V lies in the element space).'),
        specs=_ac_specs, check=_check_ac),
)
BOUNDARY_CURRENT_TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_transient_boundary_current',
        label='Electric currents in time: prescribed current density',
        description=(f'electric_currents_transient: the same slab fed by current_density {_DENSITY:g} A/m^2 against a '
                     f'ground, {_STEPS} steps per tau = eps0 eps / sigma: C dV/dt + G V = J A s(t) stepped on the '
                     'run\'s own times: backward Euler with an ideal-edged PULSE (planar; its '
                     'numerical dissipation), BDF2 on tetrahedra, and the stationary start J L / sigma that must '
                     f'stay flat (axisymmetric): mean voltage, current and power series and the '
                     f'ground current, exact to {_TRANSIENT_EXACT:g}.'),
        specs=_time_specs, check=_check_time),
)
