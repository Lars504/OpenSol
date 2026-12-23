"""Self-tests of the fluid film under a plate (plate_film; definition_plate registers them): plane Poiseuille flow under
a stiff plate with a given flow, an opening and a flow resistance (exact for P1 pressures); a flexible channel strip,
solved both ways, against a boundary value problem of the beam and lubrication equations in scipy; a diaphragm pump with
two check valves against the recurrence of one compliance and two resistances; the validation errors. The tolerances are
first estimates."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import EIGENFREQUENCY_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, no_runs
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS = 'plate'
_YOUNGS, _POISSON = float32_value(70e9), float32_value(0.3)
_KAPPA = 5.0 / 6.0
_VISCOSITY = 1e-3
_LENGTH = 1e-3
_ROUND_OFF = 1e-5      # converged Newton state (last update <= 1e-6) and float32 probes


def _spec(title, width, cells, thickness, features, study=None, settings=None, geometry=()):
    """A plate _LENGTH x width with elements _LENGTH / cells and a point 'centre'."""
    return ModelSpec(
        title=f'Self-test: {title}', domain=DomainSpec(size_x=_LENGTH, size_y=width),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * _LENGTH, 'y': 0.5 * width}), *geometry],
        materials=[MaterialSpec('metal', properties={'youngs_modulus': _YOUNGS, 'poisson_ratio': _POISSON},
                                selection=['all'])],
        physics=[PhysicsSpec(_PHYSICS, 'plate', settings={'thickness': thickness, 'shear_correction': _KAPPA,
                                                          **(settings or {})}, features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_LENGTH / cells)],
        solver_defaults=cpu_defaults(), study=study or StudySpec(type=STATIONARY_STUDY))


def _strip_supports() -> list:
    return [FeatureSpec('ends', 'clamped', ['x_lo', 'x_hi']), FeatureSpec('sides', 'symmetry', ['y_lo', 'y_hi'])]


def _film(gap, **params):
    return FeatureSpec('film', 'fluid_film', ['all'], {'gap': gap, 'viscosity': _VISCOSITY, **params})


def _result(results, feature) -> dict:
    return results.result(_PHYSICS, feature)


def _last(results, feature) -> float:
    return float(np.asarray(_result(results, feature)['values'], dtype=np.float64)[-1])


# ---- plate_film_poiseuille: plate 0.5 mm thick (deflection ~1e-6 of the gap): volume flow Q in at x_lo; the last
# quarter of the channel is an opening behind a resistance R = R_f = 12 mu (3/4 L) / (g^3 W): P_out = R Q, P_in = 2 R Q.
_WIDTH = _LENGTH / 8.0
_STIFF_GAP = 10e-6
_RESISTANCE = 12.0 * _VISCOSITY * 0.75 * _LENGTH / (_STIFF_GAP ** 3 * _WIDTH)
_FLOW = 500.0 / _RESISTANCE         # P_in = 1 kPa
_POISEUILLE_TOLERANCE = 1e-4


def _poiseuille_specs():
    opening = GeometrySpec('hole', 'rectangle', {'x0': 0.75 * _LENGTH, 'y0': 0.0, 'x1': _LENGTH, 'y1': _WIDTH})
    return {'stiff': _spec('film under a stiff plate', _WIDTH, 32, 0.5e-3, [
        *_strip_supports(), _film(_STIFF_GAP),
        FeatureSpec('inlet', 'film_port', ['x_lo'], {'source': 'flow', 'volume_flow': _FLOW}),
        FeatureSpec('outlet', 'film_opening', ['hole'], {'pressure': 0.0, 'flow_resistance': _RESISTANCE})],
        geometry=[opening])}


def _check_poiseuille(results_by_name):
    results, checks = results_by_name['stiff'], SubChecks()
    inlet, outlet, film = (_result(results, name) for name in ('inlet', 'outlet', 'film'))
    low = _RESISTANCE * _FLOW
    checks.add_relative('inlet pressure', inlet['film_side_pressure'], 2.0 * low, _POISEUILLE_TOLERANCE)
    checks.add_relative('opening pressure', outlet['film_side_pressure'], low, _POISEUILLE_TOLERANCE)
    checks.add_relative('inlet flow', inlet['inflow'], _FLOW, _ROUND_OFF)
    checks.add_relative('outlet flow', outlet['inflow'], -_FLOW, _ROUND_OFF)
    force = _WIDTH * _LENGTH * (0.75 * 1.5 + 0.25) * low
    checks.add_relative('film force', film['F_z'], force, _POISEUILLE_TOLERANCE)
    checks.add_relative('support reaction', _result(results, 'ends')['F_z'], -film['F_z'], _ROUND_OFF)
    return checks.result()


# ---- plate_film_channel_strip: channel under a 20 um plate, clamped at both ends, cylindrical bending; the pressure
# drop lifts the plate by about half of the gap. Reference: scaled Timoshenko strip (plate modulus D, shear stiffness
# kappa G t) with the film, xi = x / L, W = w / g, P = p / dp:  W' = T + sigma S, T' = M, M' = -S, S' = -Lambda P,
# P' = -lambda / (1 + W)^3 with the unknown flow lambda = 12 mu L Q / (g^3 dp W_y).
_STRIP_WIDTH = _LENGTH / 16.0
_STRIP_THICKNESS, _STRIP_GAP = 20e-6, 10e-6
_DROP = 2e5
_STRIP_TOLERANCE = 2e-2


def _strip_specs():
    specs = {}
    for side in ('below', 'above'):
        specs[side] = _spec(f'flexible channel, film {side}', _STRIP_WIDTH, 64, _STRIP_THICKNESS, [
            *_strip_supports(), _film(_STRIP_GAP, side=side),
            FeatureSpec('inlet', 'film_port', ['x_lo'], {'pressure': _DROP}),
            FeatureSpec('outlet', 'film_port', ['x_hi'], {'pressure': 0.0}),
            FeatureSpec('lift', 'plate_probe', ['centre'], {'component': 'w'})])
    return specs


def _strip_reference() -> tuple:
    """(volume flow [m^3/s], w at the centre [m])."""
    from scipy.integrate import solve_bvp
    flexural = _YOUNGS * _STRIP_THICKNESS ** 3 / (12.0 * (1.0 - _POISSON ** 2))
    shear = _KAPPA * _YOUNGS / (2.0 * (1.0 + _POISSON)) * _STRIP_THICKNESS
    load, sigma = _DROP * _LENGTH ** 4 / (flexural * _STRIP_GAP), flexural / (shear * _LENGTH ** 2)

    def slope(_, y, flow):
        w, turn, moment, force, pressure = y
        return np.stack([turn + sigma * force, moment, -force, -load * pressure, -flow[0] / (1.0 + w) ** 3])

    def ends(a, b, _):
        return np.array([a[0], a[1], a[4] - 1.0, b[0], b[1], b[4]])
    x = np.linspace(0.0, 1.0, 101)
    c = load / 48.0       # the strip under half the pressure drop
    guess = np.stack([c * (x * (1.0 - x)) ** 2, c * (2.0 * x - 6.0 * x ** 2 + 4.0 * x ** 3),
                      c * (2.0 - 12.0 * x + 12.0 * x ** 2), c * (12.0 - 24.0 * x), 1.0 - x])
    solution = solve_bvp(slope, ends, x, guess, p=[1.0], tol=1e-7, max_nodes=20000)
    if not solution.success:
        raise ValueError(f'reference of the channel strip: {solution.message}')
    unit = _DROP * _STRIP_GAP ** 3 * _STRIP_WIDTH / (12.0 * _VISCOSITY * _LENGTH)
    return float(solution.p[0]) * unit, float(solution.sol(0.5)[0]) * _STRIP_GAP


def _check_strip(results_by_name):
    checks = SubChecks()
    flow, lift = _strip_reference()
    below, above = results_by_name['below'], results_by_name['above']
    inflow = _result(below, 'inlet')['inflow']
    checks.add_relative('flow', inflow, flow, _STRIP_TOLERANCE)
    checks.add_relative('centre deflection', _last(below, 'lift'), lift, _STRIP_TOLERANCE)
    checks.add_relative('outlet flow', _result(below, 'outlet')['inflow'], -inflow, _ROUND_OFF)
    checks.add_relative('mirrored flow', _result(above, 'inlet')['inflow'], inflow, _ROUND_OFF)
    checks.add_relative('mirrored deflection', _last(above, 'lift'), -_last(below, 'lift'), _ROUND_OFF)
    return checks.result(stiff_flow=_DROP * _STRIP_GAP ** 3 * _STRIP_WIDTH / (12.0 * _VISCOSITY * _LENGTH))


# ---- plate_film_pump: clamped square diaphragm over a chamber 0.2 mm deep (its own flow resistance ~1e-4 of the
# ports'), valves to p = 0 (in) and p_b (out), actuation pressure e(t) = -A (1 - cos(2 pi t / T)) / 2 on the plate. The
# film volume is V0 + C (P + e), so each backward Euler step is C (P1 - P0 + e1 - e0) / dt = Q_in(P1) + Q_out(P1).
_CHAMBER_GAP = 200e-6
_DIAPHRAGM = 20e-6
_ACTUATION, _BACK_PRESSURE = 1e4, 2e3
_VALVE_RESISTANCE, _CLOSED_RATIO = 1e13, 1e3
_PUMP_DT = 2.0 ** -14
_CYCLE_STEPS, _CYCLES = 16, 2
_PUMP_TOLERANCE = 2e-3


def _pump_specs():
    walls = FeatureSpec('rim', 'clamped', ['x_lo', 'x_hi', 'y_lo', 'y_hi'])
    held = FeatureSpec('port', 'film_port', ['x_lo', 'x_hi'], {'pressure': _ACTUATION})
    valve = {'flow_resistance': _VALVE_RESISTANCE, 'closed_ratio': _CLOSED_RATIO}
    period = _CYCLE_STEPS * _PUMP_DT
    pump = [walls, _film(_CHAMBER_GAP),
            FeatureSpec('drive', 'pressure', ['all'], {'pressure': -_ACTUATION,
                                                       'time_factor': f'(1 - cos(2*pi*t/{period!r}))/2'}),
            FeatureSpec('inlet', 'film_port', ['x_lo'], {'pressure': 0.0, 'valve': 'inflow', **valve}),
            FeatureSpec('outlet', 'film_port', ['x_hi'], {'pressure': _BACK_PRESSURE, 'valve': 'outflow', **valve}),
            FeatureSpec('chamber', 'film_monitor', params={'quantity': 'port_pressure', 'port': 'outlet'})]
    study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _CYCLES * _CYCLE_STEPS * _PUMP_DT})
    return {'compliance': _spec('diaphragm compliance', _LENGTH, 8, _DIAPHRAGM, [walls, _film(_CHAMBER_GAP), held]),
            'pump': _spec('diaphragm pump with check valves', _LENGTH, 8, _DIAPHRAGM, pump, study,
                          {'time_integration': 'quasi_static', 'time_step': _PUMP_DT})}


def _pump_reference(compliance) -> tuple:
    """(chamber pressure per step, volume let in by the inlet, by the outlet)."""
    steps = np.arange(_CYCLES * _CYCLE_STEPS + 1)
    drive = -0.5 * _ACTUATION * (1.0 - np.cos(2.0 * math.pi * steps / _CYCLE_STEPS))
    opened = 1.0 / _VALVE_RESISTANCE
    closed = opened / _CLOSED_RATIO
    storage = compliance / _PUMP_DT
    pressures, volumes = [0.0], [0.0, 0.0]
    branches = ((-math.inf, 0.0, opened, closed), (0.0, _BACK_PRESSURE, closed, closed),
                (_BACK_PRESSURE, math.inf, closed, opened))
    for change in np.diff(drive):
        for low, high, inlet, outlet in branches:
            pressure = ((storage * (pressures[-1] - change) + outlet * _BACK_PRESSURE)
                        / (storage + inlet + outlet))
            if low <= pressure <= high:
                break
        else:
            raise ValueError('pump reference: no consistent valve state')
        volumes[0] -= _PUMP_DT * inlet * pressure
        volumes[1] += _PUMP_DT * outlet * (_BACK_PRESSURE - pressure)
        pressures.append(pressure)
    return np.array(pressures[1:]), *volumes


def _check_pump(results_by_name):
    checks = SubChecks()
    drawn = _CHAMBER_GAP * _LENGTH ** 2
    compliance = (_result(results_by_name['compliance'], 'film')['volume'] - drawn) / _ACTUATION
    pressures, let_in, let_out = _pump_reference(compliance)
    pump = results_by_name['pump']
    inlet, outlet = (_result(pump, name)['inflow_volume'] for name in ('inlet', 'outlet'))
    measured = np.asarray(_result(pump, 'chamber')['values'], dtype=np.float64)[-pressures.size:]
    checks.add('samples', measured.size == pressures.size, value=measured.size)
    if measured.size == pressures.size:
        checks.add_error('chamber pressure', np.abs(measured - pressures).max() / np.abs(pressures).max(),
                         _PUMP_TOLERANCE)
    checks.add_relative('inlet volume', inlet, let_in, _PUMP_TOLERANCE)
    checks.add_relative('outlet volume', outlet, let_out, _PUMP_TOLERANCE)
    stored = _result(pump, 'film')['volume'] - drawn
    checks.add_error('volume balance', abs(inlet + outlet - stored) / abs(inlet), _ROUND_OFF)
    return checks.result(compliance=compliance, slow_limit_per_cycle=compliance * (_ACTUATION - _BACK_PRESSURE))


# ---- plate_film_validation ----
def _check_validation(_results):
    """The pump and strip models validate without errors; each wrong variant gives its error."""
    from ...model.schema import get_registry
    from ...model.validate import validate
    registry, checks = get_registry(), SubChecks()

    def errors(spec):
        return [issue.message for issue in validate(spec, registry) if issue.level == 'error']

    def changed(build, **params):
        """The errors of a spec whose features {name: params, or None to switch it off} are changed."""
        spec = build()
        for feature in spec.physics[0].features:
            if feature.name in params:
                values = params[feature.name]
                if values is None:
                    feature.enabled = False
                else:
                    feature.params = {**feature.params, **values}
        return errors(spec)

    def refused(name, text, messages):
        checks.add(name, any(text in message for message in messages), value=messages)

    def pump():
        return _pump_specs()['pump']

    def strip():
        return _strip_specs()['below']
    for name, build in (('pump', pump), ('strip', strip)):
        messages = errors(build())
        checks.add(f'{name} valid', not messages, value=messages)
    refused('no film', 'needs a fluid_film', changed(strip, film=None))
    refused('no pressure', 'no film_port', changed(strip, inlet=None, outlet={'source': 'flow'}))
    refused('valve without resistance', 'needs flow_resistance', changed(pump, inlet={'flow_resistance': 0.0}))
    refused('unknown port', 'is no film_port', changed(pump, chamber={'port': 'drain'}))
    dynamic = pump()
    dynamic.physics[0].settings['time_integration'] = 'newmark'
    refused('plate inertia', 'quasi_static', errors(dynamic))
    modes = strip()
    modes.study = StudySpec(type=EIGENFREQUENCY_STUDY, settings={'n_resonances': 1})
    refused('modes', 'does not include', errors(modes))
    two_sided = strip()
    two_sided.physics[0].features.append(FeatureSpec('second', 'fluid_film', ['all'], {'side': 'above'}))
    refused('both sides', 'both sides', errors(two_sided))
    return checks.result()


PLATE_FILM_CASES = (
    SelfTestCase(
        name='plate_film_poiseuille',
        label='Plate with fluid film: flow in a narrow gap, opening and flow resistance',
        description=('A given volume flow through a 10 um gap under a stiff plate into an opening behind a flow '
                     'resistance equal to that of the gap: both port pressures and the film force against plane '
                     f'Poiseuille flow ({_POISEUILLE_TOLERANCE:g}), flow and force balance ({_ROUND_OFF:g}).'),
        specs=_poiseuille_specs, check=_check_poiseuille),
    SelfTestCase(
        name='plate_film_channel_strip',
        label='Plate with fluid film: channel whose wall is lifted by the flow',
        description=('Pressure-driven flow under a clamped strip that bends by about half of the gap: flow and centre '
                     'deflection against the coupled ordinary differential equations of strip and film '
                     f'({_STRIP_TOLERANCE:g}), and the mirrored model with the film above ({_ROUND_OFF:g}).'),
        specs=_strip_specs, check=_check_strip),
    SelfTestCase(
        name='plate_film_pump',
        label='Plate with fluid film: diaphragm pump with two check valves',
        description=('Two cycles of a square diaphragm over a chamber with an inlet and an outlet valve against a back '
                     'pressure: chamber pressure and pumped volumes against the backward Euler recurrence of one '
                     f'compliance with two valves ({_PUMP_TOLERANCE:g}), and the volume balance ({_ROUND_OFF:g}).'),
        specs=_pump_specs, check=_check_pump),
    SelfTestCase(
        name='plate_film_validation',
        label='Plate with fluid film: refused models',
        description='Missing film or pressure, a valve without resistance, an unknown port, plate inertia, modes and '
                    'films on both sides give their validation errors.',
        specs=no_runs, check=_check_validation),
)
