"""Self-tests of electric_currents_transient and electric_currents_ac on a moving mesh (coupling
moving_mesh_deformation; coupling/definitions_ale.py registers them): parallel plates of a uniform medium whose lid a
moving_mesh lifts by a prescribed displacement (a linear stretch of the gap g, so V stays linear and every element
solution is the lumped capacitor C = eps A / g with G / C = sigma / eps). Charged and left open: the charge stays and V
follows the gap; at a held voltage: the current is V (C_n+1 - C_n) / dt; leaky and open: the charge decays with eps /
sigma whatever the gap does; AC: the admittance of the stretched gap. Specs built fresh."""
import math

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, float32_value, last_value
from ...model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, StudySpec)

_TRANSIENT_TYPE = 'electric_currents_transient'   # = definition_transient.CURRENTS_TRANSIENT_TYPE_NAME
_AC_TYPE = 'electric_currents_ac'                 # = definition_ac.CURRENTS_AC_TYPE_NAME
_PHYSICS = 'currents'
_EXACT = 1e-8          # float64 solves, geometry and sums (reasoned, uncalibrated)
_PROBE_EXACT = 1e-6    # float32 probe samples
_AC_EXACT = 1e-7       # the AC re-solve may recycle the factor of the drawn mesh by GMRES (circuit.RECYCLE_RTOL)

_WIDTH = 1e-3          # m, the plates (square in 3D)
_GAP = 0.5e-3          # m, drawn distance of the plates
_LIFT = 0.2e-3         # m, displacement of the lid
_THICKNESS = 0.01      # m out of the plane (triangles)
_EPS = 4.0
_STEP = 1e-6           # s
_CHARGE_STEPS, _LIFT_STEPS, _STEPS = 3.5, 6.5, 10   # x _STEP: end of the current pulse, the lift, the run
_LEAK_TIME = 5.0       # x _STEP: about eps / sigma of the leaky medium
_HELD_STEPS = 6
_HELD_START = 0.05e-3  # m, the held run's displacement at t = 0 (then a linear lift of _LIFT per run)
_AC = (1e-5, 1e5)      # sigma_dc [S/m], frequency [Hz]: sigma ~ omega eps


def _area(three_d) -> float:
    return _WIDTH * (_WIDTH if three_d else _THICKNESS)


def _permittivity() -> float:
    return EPS0 * float32_value(_EPS)


def _spec(title, physics_type, drive, lift, study, settings, sigma=0.0, three_d=False, features=()):
    """Plates on the lower (ground) and upper (terminal) window face, the lid moved by the expression `lift`."""
    lid, sides = ('z', ['x_lo', 'x_hi', 'y_lo', 'y_hi']) if three_d else ('y', ['x_lo', 'x_hi'])
    size = (_WIDTH, _WIDTH, _GAP) if three_d else (_WIDTH, _GAP)
    moved = {f'd{axis}': lift if axis == lid else '0' for axis in ('xyz' if three_d else 'xy')}
    mesh = PhysicsSpec('mesh', 'moving_mesh', settings={'stiffening': False}, features=[
        FeatureSpec('sides', 'mesh_slip', sides),
        FeatureSpec('lid', 'prescribed_mesh_displacement', [f'{lid}_hi'], moved)])
    currents = PhysicsSpec(
        _PHYSICS, physics_type, settings=dict(settings, **({} if three_d else {'thickness': _THICKNESS})),
        features=[FeatureSpec('drive', 'terminal', [f'{lid}_hi'], drive),
                  FeatureSpec('ground', 'ground', [f'{lid}_lo']), *features])
    properties = {'eps_dc': _EPS, **({'sigma_dc': sigma} if sigma else {})}
    return ModelSpec(
        title=title, domain=DomainSpec(**{f'size_{axis}': value for axis, value in zip('xyz', size)}),
        geometry=[GeometrySpec('middle', 'point', {axis: 0.5 * value for axis, value in zip('xyz', size)})],
        materials=[MaterialSpec('medium', properties=properties, selection=['all'])],
        physics=[mesh, currents], couplings=[CouplingSpec('deform', 'moving_mesh_deformation', 'mesh', _PHYSICS)],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=0.25 * _WIDTH, mesher='builtin')
                if three_d else MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=0.25 * _WIDTH)],
        solver_defaults=cpu_defaults(), study=study,
        derived_values=[DerivedValueSpec('electric_energy', f'{_PHYSICS}_electric_energy', operation='expression')])


# ---- currents_transient_moving_plates ----
def _transient_specs():
    """open / tetrahedra: insulator charged by a current pulse to 1 V at the drawn gap, then no current and the lid
    jumps; leaky: the same with sigma_dc; held: 1 V while the lid rises linearly from _HELD_START."""
    charge = _CHARGE_STEPS * _STEP
    pulse = f'PULSE(1 0 {charge:.17g} 0 0 1 2)'
    jump = f'{_LIFT:.17g}*where(t < {_LIFT_STEPS * _STEP:.17g}, 0, 1)'
    leak = EPS0 * _EPS / (_LEAK_TIME * _STEP)
    runs = {'open': ('bdf2', 'quadratic', 0.0, False), 'leaky': ('backward_euler', 'linear', leak, False),
            'tetrahedra': ('backward_euler', 'linear', 0.0, True)}
    specs = {}
    for run, (scheme, order, sigma, three_d) in runs.items():
        current = _permittivity() * _area(three_d) / _GAP / charge
        specs[run] = _spec(
            f'Transient currents on a moving mesh ({run})', _TRANSIENT_TYPE,
            {'drive': 'current', 'current': current, 'waveform': pulse}, jump,
            StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _STEPS * _STEP}),
            {'time_step': _STEP, 'time_scheme': scheme, 'discretization': order}, sigma, three_d)
    rise = f'{_HELD_START:.17g} + {_LIFT / (_HELD_STEPS * _STEP):.17g}*t'
    specs['held'] = _spec(
        'Transient currents on a moving mesh (held)', _TRANSIENT_TYPE, {'drive': 'voltage', 'voltage': 1.0}, rise,
        StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _HELD_STEPS * _STEP}),
        {'time_step': _STEP, 'time_scheme': 'backward_euler', 'discretization': 'linear', 'initial': 'rest'},
        features=[FeatureSpec('density', 'probe', ['middle'], {'component': 'J_disp_abs'})])
    return specs


def _drive_table(results):
    """{column: list} of the terminal's series table."""
    result = results.result(_PHYSICS, 'drive')
    return {name: [float(row[index]) for row in result['rows']] for index, name in enumerate(result['columns'])}


def _check_transient(results_by_name):
    permittivity = _permittivity()
    checks = SubChecks()
    for run in ('open', 'tetrahedra'):   # Q = C 1 V kept: V = 1 V at the drawn gap, g / g_drawn after the lift
        table = _drive_table(results_by_name[run])
        charged = [value for time, value in zip(table['time'], table['voltage'])
                   if (_CHARGE_STEPS + 0.1) * _STEP < time < (_LIFT_STEPS + 0.1) * _STEP]
        checks.add(f'{run}_charged_steps', len(charged) >= 1, value=len(charged))
        checks.add_error(f'{run}_voltage_before', max((abs(value - 1.0) for value in charged), default=math.inf),
                         _EXACT)
        voltage = (_GAP + _LIFT) / _GAP
        checks.add_relative(f'{run}_voltage_after', table['voltage'][-1], voltage, _EXACT)
        energy = 0.5 * permittivity * _area(run == 'tetrahedra') / _GAP * voltage
        checks.add_relative(f'{run}_electric_energy',
                            results_by_name[run].summary()['derived']['electric_energy'], energy, _EXACT)

    # leaky: q_n = (q_n-1 + dt I_n) / (1 + dt sigma / eps) on the run's own steps, V_n = q_n g / (eps A)
    table = _drive_table(results_by_name['leaky'])
    rate = float32_value(EPS0 * _EPS / (_LEAK_TIME * _STEP)) / permittivity
    charge, gaps = 0.0, []
    for index in range(1, len(table['time'])):
        dt = table['time'][index] - table['time'][index - 1]
        charge = (charge + dt * table['current'][index]) / (1.0 + dt * rate)
        gaps.append(table['voltage'][index] * permittivity * _area(False) / charge)
    checks.add_error('leaky_charge', max(min(abs(gap - level) for level in (_GAP, _GAP + _LIFT))
                                         for gap in gaps) / _GAP, _EXACT)
    checks.add_relative('leaky_gap_before', gaps[0], _GAP, _EXACT)
    checks.add_relative('leaky_gap_after', gaps[-1], _GAP + _LIFT, _EXACT)

    # held from rest: int I dt = C_n V; the first step already on the mesh of t = 0, then one coupling step behind
    table = _drive_table(results_by_name['held'])
    checks.add('held_steps', len(table['current']) == _HELD_STEPS + 1, value=len(table['current']))
    charge, gaps = 0.0, []
    for index in range(1, len(table['time'])):
        charge += (table['time'][index] - table['time'][index - 1]) * table['current'][index]
        gaps.append(permittivity * _area(False) / charge)
    expected = [_GAP + _HELD_START + _LIFT / _HELD_STEPS * max(step - 1, 0) for step in range(len(gaps))]
    checks.add_relative('held_gap_start', gaps[0], expected[0], _EXACT)
    checks.add_error('held_gaps', max(abs(gap - level) for gap, level in zip(gaps, expected)) / _GAP, _EXACT,
                     gaps=gaps, expected=expected)
    checks.add_relative('held_displacement_density', last_value(results_by_name['held'], _PHYSICS, 'density'),
                        abs(table['current'][-1]) / _area(False), _PROBE_EXACT)
    return checks.result()


# ---- currents_ac_moving_plates ----
_AC_RUNS = {'triangles': ('quadratic', False), 'tetrahedra': ('linear', True)}


def _ac_specs():
    sigma, frequency = _AC
    return {run: _spec(f'AC currents on a moving mesh ({run})', _AC_TYPE, {'drive': 'voltage', 'voltage': 1.0},
                       f'{_LIFT:.17g}', StudySpec(type=STATIONARY_STUDY),
                       {'frequency': frequency, 'discretization': order}, sigma, three_d)
            for run, (order, three_d) in _AC_RUNS.items()}


def _check_ac(results_by_name):
    sigma, frequency = _AC
    checks = SubChecks()
    for run, (_, three_d) in _AC_RUNS.items():
        result = results_by_name[run].result(_PHYSICS, 'drive')
        current = complex(float(result['current_re']), float(result['current_im']))
        expected = ((float32_value(sigma) + 2j * math.pi * frequency * _permittivity()) * _area(three_d)
                    / (_GAP + _LIFT))
        checks.add_error(f'{run}_admittance', abs(current - expected) / abs(expected), _AC_EXACT,
                         measured=[current.real, current.imag], expected=[expected.real, expected.imag])
    return checks.result()


MOVING_CURRENTS_CASES = (
    SelfTestCase(
        name='currents_transient_moving_plates',
        label='Electric currents in time: parallel plates that move apart',
        description=(
            f'electric_currents_transient on a mesh that a moving_mesh stretches: plates {_GAP * 1e3:g} mm apart '
            f'(eps_dc {_EPS:g}), the upper one lifted by {_LIFT * 1e3:g} mm. Runs open (quadratic triangles, BDF2) and '
            'tetrahedra (linear, backward Euler): a current pulse charges the plates to 1 V, then no current flows '
            'and the lid jumps: the charge stays, so V rises with the gap and electric_energy = Q V / 2. Run leaky '
            '(backward Euler, sigma_dc > 0): the charge follows q_n = (q_n-1 + dt I_n) / (1 + dt sigma / eps) through '
            'the jump, V = q gap / (eps A). Run held (backward Euler, 1 V, a linear lift): the sum of I dt is C V of '
            'the gap of each step (the first step on the mesh of t = 0, then one coupling step behind), and the '
            f'|J_disp| probe is the current per area. Tolerance {_EXACT:g} (the float32 probe {_PROBE_EXACT:g}).'),
        specs=_transient_specs, check=_check_transient),
    SelfTestCase(
        name='currents_ac_moving_plates',
        label='AC currents: admittance of a stretched gap',
        description=(
            f'electric_currents_ac at {_AC[1]:g} Hz (sigma_dc {_AC[0]:g} S/m, eps_dc {_EPS:g}) between plates drawn '
            f'{_GAP * 1e3:g} mm apart whose upper one a moving_mesh lifts by {_LIFT * 1e3:g} mm, on quadratic '
            'triangles and linear tetrahedra: the terminal current at 1 V against (sigma + j omega eps0 eps) A / '
            f'(gap + lift); tolerance {_AC_EXACT:g} (a recycled factor).'),
        specs=_ac_specs, check=_check_ac),
)
