"""Self-tests of the AC/DC loss -> heat couplings (coupling/definitions_acdc.py): a resistor strip of
electric_currents_ac at 0 Hz and at 50 Hz heating a steady heat physics on the same P2 triangles
(currents_ac_heat_joule: centre rise q L^2 / (8 k), the AC rise half the DC one), the same strip of
electric_currents_transient switched on for half the run (currents_transient_heat_joule over one window: half the DC
rise, the source's integral = dissipated_energy / duration), a two-block series stack with a contact resistance
between the blocks heating steady heat through currents_heat_joule (DC), currents_ac_heat_joule (50 Hz) and
currents_transient_heat_joule (the film's loss in q_joule, half in each block: the integrals of the heat source per
block against the closed form), and a Jiles-Atherton sample in a
uniform sine field heating a steady heat physics through magnetic_transient_heat_loss with a one-period window (the
centre rise of the last period's loop area x frequency), and a copper block in a 3D field step heating a steady heat
physics through magnetic_transient_3d_heat_loss over the whole run (the window integral of the source against the
magnetic eddy_energy / duration), and an impedance-boundary conductor of magnetic_fields_ac_3d heating a steady heat
physics through magnetic_3d_heat_induction (its face loss against the closed form and against the integral of the
source over the conductor), and a DC transport current through a wire of magnetic_fields_h_transient (2D) and a bar of
magnetic_fields_h_transient_3d heating steady heat through magnetic_h_transient_heat_loss / _3d_heat_loss over one
window (the source's integral against loss_energy / duration and I^2 R). Specs built fresh; registered by
definitions_acdc."""
import math

from ..core.constants import MU0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.schema import GLOBAL_DERIVED_OPERATION, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ..model.selftest_helpers import SubChecks, float32_value, last_value
from ..model.spec import (CouplingSpec, DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec,
                          ModelSpec, PhysicsSpec, SolverDefaultsSpec, StudySpec)

CURRENTS_AC_JOULE = 'currents_ac_heat_joule'     # = definitions_acdc.CURRENTS_AC_JOULE_NAME (not imported)
TRANSIENT_LOSS = 'magnetic_transient_heat_loss'  # = definitions_acdc.TRANSIENT_LOSS_NAME (not imported)
CURRENTS_TRANSIENT_JOULE = 'currents_transient_heat_joule'   # = definitions_acdc.CURRENTS_TRANSIENT_JOULE_NAME
_CURRENTS_TRANSIENT_TYPE = 'electric_currents_transient'
_CURRENTS_AC_TYPE = 'electric_currents_ac'
_TRANSIENT_TYPE = 'magnetic_fields_transient'
_HEAT_TYPE = 'heat'
_T0 = 293.15
_RISE_TOLERANCE = 1e-5   # P2 heat holds the parabola exactly; float32 material and probe values

# ---- currents_ac_heat_joule_strip: strip L x W, V (peak / DC) on x_lo, ground on x_hi; heat T0 on both x faces ----
_STRIP_SIZE = (2.1e-3, 0.6e-3)     # m
_STRIP_ELEMENT = 0.1e-3            # m
_STRIP_SIGMA, _STRIP_K = 1e6, 100.0   # S/m, W/(m K)
_STRIP_VOLTAGE = 0.1               # V: DC rise sigma V^2 / (8 k) = 12.5 K
_STRIP_FREQUENCIES = {'dc': 0.0, 'ac': 50.0}   # Hz; at 50 Hz omega eps0 << sigma (no displacement loss either way)


def _strip_spec(frequency):
    length, width = _STRIP_SIZE
    return ModelSpec(
        title=f'Self-test: AC currents Joule heating, {frequency:g} Hz',
        domain=DomainSpec(size_x=length, size_y=width),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * length, 'y': 0.5 * width})],
        materials=[MaterialSpec('resistor', properties={'sigma_dc': _STRIP_SIGMA, 'eps_dc': 1.0, 'k': _STRIP_K},
                                selection=['all'])],
        physics=[PhysicsSpec('currents', _CURRENTS_AC_TYPE,
                             settings={'frequency': frequency, 'discretization': 'quadratic'},
                             features=[FeatureSpec('drive', 'terminal', ['x_lo'],
                                                   {'drive': 'voltage', 'voltage': _STRIP_VOLTAGE}),
                                       FeatureSpec('ground', 'ground', ['x_hi'])]),
                 PhysicsSpec('heat', _HEAT_TYPE, settings={'T0': _T0}, features=[
                     FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi'], {'temperature': _T0}),
                     FeatureSpec('probe', 'temperature_probe', ['centre'])])],
        couplings=[CouplingSpec('joule', CURRENTS_AC_JOULE, 'currents', 'heat')],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_STRIP_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY))


def _check_strip(results_by_name):
    """Centre rise against q L^2 / (8 k): q = sigma (V / L)^2 at 0 Hz, half that (period average of the peak
    phasor) at 50 Hz; the AC / DC ratio 1/2."""
    checks = SubChecks()
    length = _STRIP_SIZE[0]
    sigma, conductivity = float(float32_value(_STRIP_SIGMA)), float(float32_value(_STRIP_K))
    rises = {}
    for run, frequency in _STRIP_FREQUENCIES.items():
        density = sigma * (_STRIP_VOLTAGE / length) ** 2 * (1.0 if frequency == 0.0 else 0.5)
        rises[run] = last_value(results_by_name[run], 'heat', 'probe') - _T0
        checks.add_relative(f'{run}_rise', rises[run], density * length ** 2 / (8.0 * conductivity), _RISE_TOLERANCE)
    checks.add_relative('ac_dc_ratio', rises['ac'] / rises['dc'], 0.5, _RISE_TOLERANCE)
    return checks.result(rises=rises)


# ---- currents_transient_heat_joule_strip: the strip switched on by an ideal-edged PULSE for half the run; steady heat
# with every = the run's steps (one loss window): q = sigma (V / L)^2 / 2 ----
_PULSE_STEP, _PULSE_STEPS = 1e-6, 4     # s, steps (V linear in x and C = tau G: phi_n = level(t_n) x the DC profile)


def _strip_transient_spec():
    length, width = _STRIP_SIZE
    duration = _PULSE_STEPS * _PULSE_STEP
    waveform = f'PULSE(0 1 0 0 0 {0.5 * duration:.17g} {2.0 * duration:.17g})'   # on for (0, T / 2], left-continuous
    return ModelSpec(
        title='Self-test: transient currents Joule heating, switched on for half the run',
        domain=DomainSpec(size_x=length, size_y=width),
        geometry=[GeometrySpec('centre', 'point', {'x': 0.5 * length, 'y': 0.5 * width})],
        materials=[MaterialSpec('resistor', properties={'sigma_dc': _STRIP_SIGMA, 'eps_dc': 1.0, 'k': _STRIP_K},
                                selection=['all'])],
        physics=[PhysicsSpec('currents', _CURRENTS_TRANSIENT_TYPE,
                             settings={'time_step': _PULSE_STEP, 'discretization': 'quadratic'},
                             features=[FeatureSpec('drive', 'terminal', ['x_lo'],
                                                   {'drive': 'voltage', 'voltage': _STRIP_VOLTAGE,
                                                    'waveform': waveform}),
                                       FeatureSpec('ground', 'ground', ['x_hi'])]),
                 PhysicsSpec('heat', _HEAT_TYPE, settings={'T0': _T0}, every=_PULSE_STEPS, features=[
                     FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi'], {'temperature': _T0}),
                     FeatureSpec('probe', 'temperature_probe', ['centre'])])],
        couplings=[CouplingSpec('joule', CURRENTS_TRANSIENT_JOULE, 'currents', 'heat')],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_STRIP_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}),
        derived_values=[DerivedValueSpec('P_heat', 'heat_Q', ['all'], 'integral'),
                        DerivedValueSpec('E_joule', 'currents_dissipated_energy', [], GLOBAL_DERIVED_OPERATION)])


def _check_strip_transient(results_by_name):
    """One window over the run, the strip on for its first half: q = sigma (V / L)^2 / 2, centre rise q L^2 / (8 k);
    the transferred source's integral (per metre of depth, thickness 1 m) = dissipated_energy / duration."""
    results = results_by_name['run']
    length = _STRIP_SIZE[0]
    sigma, conductivity = float(float32_value(_STRIP_SIGMA)), float(float32_value(_STRIP_K))
    density = 0.5 * sigma * (_STRIP_VOLTAGE / length) ** 2
    checks = SubChecks()
    rise = last_value(results, 'heat', 'probe') - _T0
    checks.add_relative('centre_rise', rise, density * length ** 2 / (8.0 * conductivity), _RISE_TOLERANCE)
    derived = results.summary()['derived']
    checks.add_relative('window_power', float(derived['P_heat']),
                        float(derived['E_joule']) / (_PULSE_STEPS * _PULSE_STEP), _RISE_TOLERANCE)
    return checks.result(rise=rise)


# ---- magnetic_transient_heat_loss_ja: uniform sine H_x on a Jiles-Atherton sample, steady heat stride = 1 period ----
_JA_SIZE = (4e-3, 4e-3)            # m: H_x applied on y_lo / y_hi, perfect magnetic conductor on x_lo / x_hi
_JA_ELEMENT = 1e-3                 # m
_JA_FIELD, _JA_FREQUENCY = 5000.0, 50.0          # A/m amplitude, Hz
_JA_STEPS, _JA_PERIODS = 100, 2                  # steps per period (= the heat every: one window per period), periods
_JA_PROPERTIES = {'ja_ms': 1.6e6, 'ja_a': 1100.0, 'ja_k': 400.0, 'ja_c': 0.2, 'ja_alpha': 1.6e-3}
_JA_K = 0.01                       # W/(m K): the centre rise loss x L^2 / (8 k) is some tens of K


def _ja_heat_spec():
    period = 1.0 / _JA_FREQUENCY
    size_x, size_y = _JA_SIZE
    magnetic_features = [
        FeatureSpec('drive', 'magnetic_field', ['y_lo', 'y_hi'],
                    {'H_x': _JA_FIELD, 'waveform': 'sine', 'frequency': _JA_FREQUENCY}),
        FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
        FeatureSpec('loop', 'bh_loop', ['loop_point'], {'axis': 'x'})]
    return ModelSpec(
        title='Self-test: Jiles-Atherton hysteresis loss heating',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[GeometrySpec('loop_point', 'point', {'x': 0.5 * size_x + 0.3e-3, 'y': 0.5 * size_y + 0.2e-3}),
                  GeometrySpec('centre', 'point', {'x': 0.5 * size_x, 'y': 0.5 * size_y})],
        materials=[MaterialSpec('steel', properties={**_JA_PROPERTIES, 'k': _JA_K}, selection=['all'])],
        physics=[PhysicsSpec('magnetic', _TRANSIENT_TYPE, features=magnetic_features,
                             settings={'time_step': period / _JA_STEPS, 'thickness': 0.01,
                                       'nonlinear_tolerance': 1e-11, 'nonlinear_max_iterations': 200}),
                 PhysicsSpec('heat', _HEAT_TYPE, settings={'T0': _T0}, every=_JA_STEPS, features=[
                     FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi'], {'temperature': _T0}),
                     FeatureSpec('probe', 'temperature_probe', ['centre'])])],
        couplings=[CouplingSpec('loss', TRANSIENT_LOSS, 'magnetic', 'heat')],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_JA_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _JA_PERIODS * period}))


def _check_ja_heat(results_by_name):
    """The uniform field makes every element trace the recorded loop: the last window (the last period) transfers q =
    (last-period loop area) x frequency everywhere, so the centre rise is q L^2 / (8 k); the loop has exactly
    _JA_STEPS x _JA_PERIODS points (else the windows would not be whole periods)."""
    checks = SubChecks()
    results = results_by_name['run']
    loop = results.result('magnetic', 'loop')
    H, B = [float(v) for v in loop['x']], [float(v) for v in loop['series']['B_x']]
    checks.add('whole_periods', len(H) == _JA_STEPS * _JA_PERIODS, len(H))
    last = len(H) - _JA_STEPS - 1
    area = sum(0.5 * (H[k] + H[k - 1]) * (B[k] - B[k - 1]) for k in range(last + 1, len(H)))
    checks.add('loss_positive', area > 0.0, area)
    density = area * _JA_FREQUENCY
    rise = last_value(results, 'heat', 'probe') - _T0
    expected = density * _JA_SIZE[0] ** 2 / (8.0 * float(float32_value(_JA_K)))
    checks.add_relative('centre_rise', rise, expected, _RISE_TOLERANCE)
    return checks.result(loss_density_W_m3=density, rise=rise)


# ---- currents_heat_joule_contact_stack: blocks 'left' [0, L1] and 'right' [L1, L] in series along x with a contact
# resistance R_c on their interface (the outline of 'left'; its window-edge parts take no film), V on x_lo, 0 on x_hi;
# steady heat T0 on both x faces. V linear per block: P1 exact. Per metre of depth (thickness 1 m): I' = V W / (L1 / s1
# + R_c + L2 / s2), film loss I'^2 R_c / W, half of it heating each block ----
_STACK_LENGTH, _STACK_SPLIT, _STACK_WIDTH = 2e-3, 1e-3, 1e-3   # m: L, L1, W
_STACK_ELEMENT = 2.5e-4                                         # m (x = L1 a mesh line)
_STACK_SIGMA = {'left': 1e2, 'right': 1e1}                      # S/m (float32-exact)
_STACK_CONTACT = 5e-5                                           # Ohm m^2: about a third of the stack resistance
_STACK_VOLTAGE = 1.0                                            # V (AC: peak)
_STACK_FREQUENCY = 50.0                                         # Hz (omega eps0 << sigma: no displacement loss)
_STACK_STEP, _STACK_STEPS = 1e-6, 2                             # s, steps (transient: one loss window over the run)
_STACK_SCALAR_EXACT = 1e-6                                      # relative: the film scalar (float64 solve)
_STACK_RUNS = ('dc', 'ac', 'transient')


def _stack_spec(run):
    """run 'dc' electric_currents + currents_heat_joule, 'ac' electric_currents_ac at _STACK_FREQUENCY +
    currents_ac_heat_joule, 'transient' electric_currents_transient (initial 'stationary', constant drive) +
    currents_transient_heat_joule with heat every = the run's steps; the contact layer 'contact' on 'left'."""
    contact = FeatureSpec('contact', 'contact_layer', ['left'],
                          {'specify': 'contact_resistance', 'contact_resistance': _STACK_CONTACT})
    extra = {} if run == 'dc' else {'eps_dc': 1.0}
    if run == 'dc':
        currents = PhysicsSpec('currents', 'electric_currents', settings={'discretization': 'linear'}, features=[
            FeatureSpec('anode', 'voltage', ['x_lo'], {'voltage': _STACK_VOLTAGE}),
            FeatureSpec('cathode', 'voltage', ['x_hi'], {'voltage': 0.0}), contact])
        coupling, study, heat_every = 'currents_heat_joule', StudySpec(type=STATIONARY_STUDY), 1
    else:
        terminals = [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': _STACK_VOLTAGE}),
                     FeatureSpec('ground', 'ground', ['x_hi']), contact]
        if run == 'ac':
            currents = PhysicsSpec('currents', _CURRENTS_AC_TYPE, features=terminals,
                                   settings={'frequency': _STACK_FREQUENCY, 'discretization': 'linear'})
            coupling, study, heat_every = CURRENTS_AC_JOULE, StudySpec(type=STATIONARY_STUDY), 1
        else:
            currents = PhysicsSpec('currents', _CURRENTS_TRANSIENT_TYPE, features=terminals,
                                   settings={'time_step': _STACK_STEP, 'initial': 'stationary',
                                             'discretization': 'linear'})
            coupling, heat_every = CURRENTS_TRANSIENT_JOULE, _STACK_STEPS
            study = StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _STACK_STEPS * _STACK_STEP})
    film = 'currents_film_loss_contact' if run == 'dc' else 'currents_contact_loss'
    derived = [DerivedValueSpec('P_film', film, [], GLOBAL_DERIVED_OPERATION),
               *(DerivedValueSpec(f'Q_{name}', 'heat_Q', [name], 'integral') for name in ('all', 'left', 'right'))]
    if run != 'dc':
        derived.append(DerivedValueSpec('P_joule', 'currents_joule_loss', [], GLOBAL_DERIVED_OPERATION))
    return ModelSpec(
        title=f'Self-test: Joule heating of a contact-resistance stack ({run})',
        domain=DomainSpec(size_x=_STACK_LENGTH, size_y=_STACK_WIDTH),
        geometry=[GeometrySpec('left', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _STACK_SPLIT, 'y1': _STACK_WIDTH}),
                  GeometrySpec('right', 'rectangle', {'x0': _STACK_SPLIT, 'y0': 0.0, 'x1': _STACK_LENGTH,
                                                      'y1': _STACK_WIDTH})],
        materials=[MaterialSpec(f'{name}_material', properties={'sigma_dc': sigma, 'k': _STRIP_K, **extra},
                                selection=[name]) for name, sigma in _STACK_SIGMA.items()],
        physics=[currents,
                 PhysicsSpec('heat', _HEAT_TYPE, settings={'T0': _T0}, every=heat_every, features=[
                     FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi'], {'temperature': _T0})])],
        couplings=[CouplingSpec('joule', coupling, 'currents', 'heat')],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_STACK_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=study, derived_values=derived)


def _check_stack(results_by_name):
    """Per run (AC: the period average, x 1/2 of the peak values): the film loss scalar against I'^2 R_c / W, the
    heat source's integral over each block against its bulk loss I'^2 L_i / (s_i W) plus half the film loss, over the
    window against the sum (AC / transient also against joule_loss)."""
    resistances = {'left': _STACK_SPLIT / float32_value(_STACK_SIGMA['left']),
                   'right': (_STACK_LENGTH - _STACK_SPLIT) / float32_value(_STACK_SIGMA['right'])}   # Ohm m^2
    current = _STACK_VOLTAGE * _STACK_WIDTH / (sum(resistances.values()) + _STACK_CONTACT)   # A/m (AC: peak)
    checks = SubChecks()
    for run in _STACK_RUNS:
        derived = {name: float(value) for name, value in results_by_name[run].summary()['derived'].items()}
        scale = current ** 2 / _STACK_WIDTH * (0.5 if run == 'ac' else 1.0)   # W/m per Ohm m^2
        film = scale * _STACK_CONTACT
        blocks = {name: scale * resistance + 0.5 * film for name, resistance in resistances.items()}
        checks.add_relative(f'{run}_film_loss', derived['P_film'], film, _STACK_SCALAR_EXACT)
        for name, expected in blocks.items():
            checks.add_relative(f'{run}_heat_{name}', derived[f'Q_{name}'], expected, _RISE_TOLERANCE)
        checks.add_relative(f'{run}_heat_total', derived['Q_all'], sum(blocks.values()), _RISE_TOLERANCE)
        if run != 'dc':
            checks.add_relative(f'{run}_heat_joule_loss', derived['Q_all'], derived['P_joule'], _RISE_TOLERANCE)
    return checks.result(current_per_metre=current)


CURRENTS_AC_HEAT_CASES = (
    SelfTestCase(
        name='currents_ac_heat_joule_strip', label='AC currents + heat: Joule-heated strip at 0 Hz and 50 Hz',
        description=(f'A resistor strip {_STRIP_SIZE[0] * 1e3:g} x {_STRIP_SIZE[1] * 1e3:g} mm (sigma_dc '
                     f'{_STRIP_SIGMA:g} S/m, k {_STRIP_K:g} W/(m K)) on uniform P2 triangles: electric_currents_ac '
                     f'with a {_STRIP_VOLTAGE:g} V terminal on x_lo and the ground on x_hi, steady heat on the same '
                     'mesh held at T0 on both x faces, currents_ac_heat_joule. Run dc (0 Hz): centre rise sigma (V / '
                     'L)^2 L^2 / (8 k); run ac (50 Hz, peak V): half of it (period average). P2 holds both the linear '
                     f'potential and the parabola; tolerance {_RISE_TOLERANCE:g} (float32 probe and materials).'),
        specs=lambda: {run: _strip_spec(frequency) for run, frequency in _STRIP_FREQUENCIES.items()},
        check=_check_strip),
    SelfTestCase(
        name='currents_heat_joule_contact_stack',
        label='Currents (DC, AC, transient) + heat: contact resistance heat in both blocks',
        description=(f'Two blocks {_STACK_SPLIT * 1e3:g} and {(_STACK_LENGTH - _STACK_SPLIT) * 1e3:g} mm long, '
                     f'{_STACK_WIDTH * 1e3:g} mm wide (sigma_dc {_STACK_SIGMA["left"]:g} / '
                     f'{_STACK_SIGMA["right"]:g} S/m) in series along x on uniform P1 triangles, a contact_layer '
                     f'(contact resistance {_STACK_CONTACT:g} Ohm m^2) on their interface, {_STACK_VOLTAGE:g} V across '
                     'x; steady heat on the same mesh held at T0 on both x faces. Runs dc (electric_currents, '
                     f'currents_heat_joule), ac ({_STACK_FREQUENCY:g} Hz, peak V, currents_ac_heat_joule: period '
                     'averages) and transient (initial stationary, constant drive, '
                     f'{_STACK_STEPS} steps, one currents_transient_heat_joule window). Per run the film loss against '
                     "I'^2 R_c / W (relative "
                     f'{_STACK_SCALAR_EXACT:g}) and the integral of the heat source over each block against its bulk '
                     "loss I'^2 L_i / (sigma_i W) plus half the film loss, over the window against the sum and (ac, "
                     f'transient) joule_loss (relative {_RISE_TOLERANCE:g}: float32 sources).'),
        specs=lambda: {run: _stack_spec(run) for run in _STACK_RUNS}, check=_check_stack),
)

CURRENTS_TRANSIENT_HEAT_CASES = (
    SelfTestCase(
        name='currents_transient_heat_joule_strip',
        label='Transient currents + heat: Joule-heated strip switched on for half the run',
        description=(f'The resistor strip of currents_ac_heat_joule_strip as electric_currents_transient (backward '
                     f'Euler, {_PULSE_STEPS} steps of {_PULSE_STEP:g} s from rest): the {_STRIP_VOLTAGE:g} V terminal '
                     'times an ideal-edged PULSE that is on for the first half of the run (the steps land on its '
                     f'edges); steady heat with every {_PULSE_STEPS}, so one currents_transient_heat_joule window '
                     'spans the run and transfers its mean loss sigma (V / L)^2 / 2: centre rise q L^2 / (8 k) (half '
                     'the DC one) and the integral of the heat source against dissipated_energy / duration; tolerance '
                     f'{_RISE_TOLERANCE:g} (float32 probe, materials and source).'),
        specs=lambda: {'run': _strip_transient_spec()}, check=_check_strip_transient),
)

TRANSIENT_HEAT_CASES = (
    SelfTestCase(
        name='magnetic_transient_heat_loss_ja', label='Transient magnetics + heat: hysteresis loss heating',
        description=(f'A {_JA_SIZE[0] * 1e3:g} mm square Jiles-Atherton sample {_JA_PROPERTIES} in a uniform '
                     f'{_JA_FIELD:g} A/m, {_JA_FREQUENCY:g} Hz sine field (H_x on y_lo / y_hi, perfect magnetic '
                     f'conductor on x_lo / x_hi), {_JA_STEPS} steps per period over {_JA_PERIODS} periods; steady '
                     f'heat (k {_JA_K:g} W/(m K), T0 on both x faces) with every {_JA_STEPS}, so each '
                     'magnetic_transient_heat_loss window is one period. The final heat solve uses the last period: '
                     'q = loop area x frequency in every element, centre rise q L^2 / (8 k) from the recorded loop; '
                     f'tolerance {_RISE_TOLERANCE:g} (float32 probe; the solver sums the same trapezoids).'),
        specs=lambda: {'run': _ja_heat_spec()}, check=_check_ja_heat),
)


# ---- magnetic_transient_3d_heat_loss_block: a 3D field step on a copper block, steady heat stride = the whole run ----
TRANSIENT_3D_LOSS = 'magnetic_transient_3d_heat_loss'   # = definitions_acdc.TRANSIENT_3D_LOSS_NAME (not imported)
_TRANSIENT_3D_TYPE = 'magnetic_fields_transient_3d'
_BLOCK_SIZE = (5e-4, 5e-4, 4e-3)     # m: copper filling the window, H_x stepped on at z_lo / z_hi
_BLOCK_CELL = 2.5e-4                 # m, Kuhn cubes
_BLOCK_FIELD, _BLOCK_SIGMA, _BLOCK_K = 1e3, 5.8e7, 400.0   # A/m, S/m, W/(m K)
_BLOCK_STEP, _BLOCK_STEPS = 2e-6, 20   # s, steps (= the heat every: one transfer window over the whole run)
_BLOCK_TOLERANCE = 1e-5              # float32 q_eddy / heat source per element


def _block_heat_spec():
    magnetic_features = [
        FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
        FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
        FeatureSpec('applied', 'magnetic_field', ['z_lo', 'z_hi'],
                    {'H_x': _BLOCK_FIELD, 'H_y': 0.0, 'H_z': 0.0, 'waveform': 'constant'})]
    return ModelSpec(
        title='Self-test: 3D transient eddy-current loss heating',
        domain=DomainSpec(size_x=_BLOCK_SIZE[0], size_y=_BLOCK_SIZE[1], size_z=_BLOCK_SIZE[2]),
        materials=[MaterialSpec('copper', properties={'sigma_dc': _BLOCK_SIGMA, 'k': _BLOCK_K}, selection=['all'])],
        physics=[PhysicsSpec('magnetic', _TRANSIENT_3D_TYPE, features=magnetic_features,
                             settings={'time_step': _BLOCK_STEP, 'time_scheme': 'bdf2', 'discretization': 'linear'}),
                 PhysicsSpec('heat', _HEAT_TYPE, settings={'T0': _T0}, every=_BLOCK_STEPS, features=[
                     FeatureSpec('base', 'temperature', ['z_lo'], {'temperature': _T0})])],
        couplings=[CouplingSpec('loss', TRANSIENT_3D_LOSS, 'magnetic', 'heat')],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_BLOCK_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _BLOCK_STEPS * _BLOCK_STEP}),
        derived_values=[DerivedValueSpec('P_heat', 'heat_Q', ['all'], 'integral'),
                        DerivedValueSpec('E_eddy', 'magnetic_eddy_energy', [], GLOBAL_DERIVED_OPERATION)])


def _check_block_heat(results_by_name):
    """One window over the whole run: int q dV of the transferred source = eddy_energy / duration."""
    derived = results_by_name['run'].summary()['derived']
    power = float(derived['P_heat'])
    expected = float(derived['E_eddy']) / (_BLOCK_STEPS * _BLOCK_STEP)
    checks = SubChecks()
    checks.add('loss_positive', expected > 0.0, expected)
    checks.add_relative('window_power', power, expected, _BLOCK_TOLERANCE)
    return checks.result()


TRANSIENT_3D_HEAT_CASES = (
    SelfTestCase(
        name='magnetic_transient_3d_heat_loss_block', label='Transient magnetics 3D + heat: eddy-current loss heating',
        description=(f'A copper block {_BLOCK_SIZE[0] * 1e3:g} x {_BLOCK_SIZE[1] * 1e3:g} x {_BLOCK_SIZE[2] * 1e3:g} '
                     f'mm (sigma_dc {_BLOCK_SIGMA:g} S/m) on Kuhn tetrahedra, magnetic_fields_transient_3d (linear, '
                     f'BDF2) with H_x = {_BLOCK_FIELD:g} A/m stepped on at z_lo / z_hi, {_BLOCK_STEPS} steps of '
                     f'{_BLOCK_STEP:g} s; steady heat on the same mesh with every {_BLOCK_STEPS}, so the one '
                     'magnetic_transient_3d_heat_loss window spans the run: the integral of the transferred heat Q '
                     'against the magnetic eddy_energy / duration; tolerance '
                     f'{_BLOCK_TOLERANCE:g} (float32 per-element values).'),
        specs=lambda: {'run': _block_heat_spec()}, check=_check_block_heat),
)


# ---- magnetic_3d_heat_induction_impedance: the face loss of an impedance conductor as heat in its skin elements ----
MAGNETIC_3D_INDUCTION = 'magnetic_3d_heat_induction'   # = definitions_acdc.MAGNETIC_3D_INDUCTION_NAME (not imported)
_AC_3D_TYPE = 'magnetic_fields_ac_3d'
_WALL_SIZE = (5e-4, 5e-4, 2e-3)      # m: 2 x 2 x 8 Kuhn cubes
_WALL_CELL = 2.5e-4                  # m
_WALL_TOP = 5e-4                     # m: the impedance conductor fills z in [0, _WALL_TOP]
_WALL_FREQUENCY, _WALL_FIELD = 1e3, 1e3   # Hz (delta 2.09 mm in copper), A/m applied H_x on z_hi
_WALL_SIGMA, _WALL_K = 5.8e7, 400.0  # S/m (the impedance conductor), W/(m K)
_WALL_LOSS_TOLERANCE = 1e-4          # A linear in z in the air (exact in degree 2) up to the gauge term
_WALL_HEAT_TOLERANCE = 1e-5          # float32 heat source per element


def _wall_heat_spec():
    magnetic_features = [
        FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
        FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
        FeatureSpec('applied', 'magnetic_field', ['z_hi'], {'H_x': _WALL_FIELD, 'H_y': 0.0, 'H_z': 0.0}),
        FeatureSpec('wall', 'impedance_boundary', ['conductor'], {'conductivity': _WALL_SIGMA,
                                                                  'relative_permeability': 1.0})]
    return ModelSpec(
        title='Self-test: impedance-boundary loss heating (magnetic_fields_ac_3d -> heat)',
        domain=DomainSpec(size_x=_WALL_SIZE[0], size_y=_WALL_SIZE[1], size_z=_WALL_SIZE[2]),
        geometry=[GeometrySpec('conductor', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': _WALL_SIZE[0],
                                                    'y1': _WALL_SIZE[1], 'z1': _WALL_TOP})],
        materials=[MaterialSpec('medium', properties={'k': _WALL_K}, selection=['all'])],
        physics=[PhysicsSpec('magnetic', _AC_3D_TYPE, features=magnetic_features,
                             settings={'frequency': _WALL_FREQUENCY, 'discretization': 'quadratic'}),
                 PhysicsSpec('heat', _HEAT_TYPE, settings={'T0': _T0}, features=[
                     FeatureSpec('top', 'temperature', ['z_hi'], {'temperature': _T0})])],
        couplings=[CouplingSpec('induction', MAGNETIC_3D_INDUCTION, 'magnetic', 'heat')],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_WALL_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('P_wall', 'magnetic_wall_loss', [], GLOBAL_DERIVED_OPERATION),
                        DerivedValueSpec('P_eddy', 'magnetic_eddy_loss', [], GLOBAL_DERIVED_OPERATION),
                        DerivedValueSpec('Q_total', 'heat_Q', ['all'], 'integral'),
                        DerivedValueSpec('Q_conductor', 'heat_Q', ['conductor'], 'integral')])


def _check_wall_heat(results_by_name):
    """wall_loss against H0^2 / (2 sigma delta) x area (uniform H_x in the air), eddy_loss 0, and the heat source:
    its integral = wall_loss, all of it inside the conductor (its skin elements)."""
    derived = {name: float(value) for name, value in results_by_name['run'].summary()['derived'].items()}
    depth = math.sqrt(2.0 / (2.0 * math.pi * _WALL_FREQUENCY * MU0 * _WALL_SIGMA))
    expected = _WALL_FIELD ** 2 / (2.0 * _WALL_SIGMA * depth) * _WALL_SIZE[0] * _WALL_SIZE[1]
    checks = SubChecks()
    checks.add_relative('wall_loss', derived['P_wall'], expected, _WALL_LOSS_TOLERANCE)
    checks.add_error('eddy_loss_zero', abs(derived['P_eddy']) / expected, _WALL_LOSS_TOLERANCE)
    checks.add_relative('heat_total', derived['Q_total'], derived['P_wall'], _WALL_HEAT_TOLERANCE)
    checks.add_relative('heat_in_conductor', derived['Q_conductor'], derived['P_wall'], _WALL_HEAT_TOLERANCE)
    return checks.result(expected_loss=expected)


MAGNETIC_3D_INDUCTION_CASES = (
    SelfTestCase(
        name='magnetic_3d_heat_induction_impedance',
        label='Magnetic fields AC 3D + heat: impedance-boundary loss heating',
        description=(f'An air box {_WALL_SIZE[0] * 1e3:g} x {_WALL_SIZE[1] * 1e3:g} x {_WALL_SIZE[2] * 1e3:g} mm '
                     '(builtin Kuhn tetrahedra, degree 2), PMC x faces, insulation y faces, H_x = '
                     f'{_WALL_FIELD:g} A/m applied on z_hi, f = {_WALL_FREQUENCY:g} Hz; the box z < '
                     f'{_WALL_TOP * 1e3:g} mm is a copper impedance_boundary conductor (left out of the solve); steady '
                     f'heat on the same mesh (T0 on z_hi) with {MAGNETIC_3D_INDUCTION}. wall_loss against H0^2 / (2 '
                     f'sigma delta) x area and eddy_loss 0, relative {_WALL_LOSS_TOLERANCE:g} (A linear in z: exact up '
                     'to the gauge term); the integral of the heat source over the window and over the conductor (the '
                     f'face loss heats its skin elements) against wall_loss, relative {_WALL_HEAT_TOLERANCE:g} '
                     '(float32 per-element values).'),
        specs=lambda: {'run': _wall_heat_spec()}, check=_check_wall_heat),
)


# ---- magnetic_h_transient_heat_loss_wire: a square wire of magnetic_fields_h_transient carrying a DC step current,
# steady heat stride = the whole run (one loss window); the held line field closes the outer loops on I, so at DC the
# air carries no current and the wire's J is uniform (E constant in it) ----
H_LOSS = 'magnetic_h_transient_heat_loss'   # = definitions_acdc.H_LOSS_NAME (not imported)
_H_TYPE = 'magnetic_fields_h_transient'
_H_WIRE_HALF, _H_WIRE_SIDE = 2e-3, 1e-3      # m: half window, side of the square wire (centred, its edges mesh lines)
_H_WIRE_ELEMENT = 0.25e-3                    # m: uniform triangles
_H_WIRE_SIGMA, _H_WIRE_K = 1e6, 100.0        # S/m (float32-exact: R = 1 / (sigma side^2) = 1 Ohm per metre), W/(m K)
_H_WIRE_CURRENT = 10.0                       # A per metre of thickness, constant from t = 0+ (a DC step)
# s, backward-Euler steps (= the heat every): the wire's slowest diffusion mode mu0 sigma a^2 / 2 pi^2 ~ 6e-8 s is left
# at ~6e-4 of J after the first step, and its zero-net-current J adds its square (~4e-7) to that step's loss only
_H_WIRE_STEP, _H_WIRE_STEPS = 1e-4, 4


def _h_wire_heat_spec():
    low, high = _H_WIRE_HALF - _H_WIRE_SIDE / 2, _H_WIRE_HALF + _H_WIRE_SIDE / 2
    duration = _H_WIRE_STEPS * _H_WIRE_STEP
    return ModelSpec(
        title='Self-test: H-formulation Joule heating of a wire with a DC transport current',
        domain=DomainSpec(size_x=2 * _H_WIRE_HALF, size_y=2 * _H_WIRE_HALF),
        geometry=[GeometrySpec('wire', 'rectangle', {'x0': low, 'y0': low, 'x1': high, 'y1': high})],
        materials=[MaterialSpec('medium', properties={'k': _H_WIRE_K}, selection=['all']),
                   MaterialSpec('metal', properties={'sigma_dc': _H_WIRE_SIGMA, 'k': _H_WIRE_K}, selection=['wire'])],
        physics=[PhysicsSpec('magnetic', _H_TYPE, settings={'time_step': _H_WIRE_STEP, 'thickness': 1.0},
                             features=[FeatureSpec('transport', 'conductor', ['wire'],
                                                   {'current': _H_WIRE_CURRENT, 'waveform': 'constant'})]),
                 PhysicsSpec('heat', _HEAT_TYPE, settings={'T0': _T0}, every=_H_WIRE_STEPS, features=[
                     FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi'], {'temperature': _T0})])],
        couplings=[CouplingSpec('loss', H_LOSS, 'magnetic', 'heat')],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_H_WIRE_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}),
        derived_values=[DerivedValueSpec('P_heat', 'heat_Q', ['all'], 'integral'),
                        DerivedValueSpec('P_wire', 'heat_Q', ['wire'], 'integral'),
                        DerivedValueSpec('E_loss', 'magnetic_loss_energy', [], GLOBAL_DERIVED_OPERATION)])


def _check_h_wire_heat(results_by_name):
    """One window over the run: the heat source's integral (per metre, thickness 1 m) = loss_energy / duration = I^2 R
    (R = 1 / (sigma side^2) per metre), all of it in the wire (no air current at DC)."""
    derived = {name: float(value) for name, value in results_by_name['run'].summary()['derived'].items()}
    joule = _H_WIRE_CURRENT ** 2 / (float32_value(_H_WIRE_SIGMA) * _H_WIRE_SIDE ** 2)
    checks = SubChecks()
    checks.add_relative('window_power', derived['P_heat'], derived['E_loss'] / (_H_WIRE_STEPS * _H_WIRE_STEP),
                        _RISE_TOLERANCE)
    checks.add_relative('joule_I2R', derived['P_heat'], joule, _RISE_TOLERANCE)
    checks.add_relative('heat_in_wire', derived['P_wire'], derived['P_heat'], _RISE_TOLERANCE)
    return checks.result(joule_W_per_m=joule)


H_HEAT_CASES = (
    SelfTestCase(
        name='magnetic_h_transient_heat_loss_wire',
        label='H-formulation magnetics + heat: Joule heating of a wire with a DC transport current',
        description=(f'magnetic_fields_h_transient on uniform {_H_WIRE_ELEMENT * 1e3:g} mm triangles: a square wire of '
                     f'side {_H_WIRE_SIDE * 1e3:g} mm (sigma_dc {_H_WIRE_SIGMA:g} S/m) centred in a '
                     f'{2 * _H_WIRE_HALF * 1e3:g} mm square, a conductor feature with a constant current '
                     f'{_H_WIRE_CURRENT:g} A (a step at t = 0+; every outer face holds its line field), '
                     f'{_H_WIRE_STEPS} backward-Euler steps of {_H_WIRE_STEP:g} s; steady heat on the same mesh with '
                     f'every {_H_WIRE_STEPS}, so one {H_LOSS} window spans the run. The integral of the transferred '
                     'heat source against loss_energy / duration and against I^2 / (sigma side^2) per metre (the '
                     'diffusion transient decays within the first step), and its integral over the wire against the '
                     f'total (no air current at DC); relative {_RISE_TOLERANCE:g} (float32 per-element values).'),
        specs=lambda: {'run': _h_wire_heat_spec()}, check=_check_h_wire_heat),
)


# ---- magnetic_h_transient_3d_heat_loss_bar: a square bar of magnetic_fields_h_transient_3d crossing the window with a
# DC step current, steady heat stride = the whole run; the air beside it carries its parallel share of the current,
# (A_air / rho_air) / (A_bar / rho_bar) ~ 2.4e-6, which lowers the total loss by as much ----
H_3D_LOSS = 'magnetic_h_transient_3d_heat_loss'   # = definitions_acdc.H_3D_LOSS_NAME (not imported)
_H3D_TYPE = 'magnetic_fields_h_transient_3d'
_H3D_WINDOW = (0.05, 0.05, 0.01)     # m: the bar crosses z_lo -> z_hi
_H3D_CELL = 0.005                    # m: 10 x 10 x 2 Kuhn cubes
_H3D_BAR = (0.02, 0.03)              # m: the bar's range along x and y
_H3D_SIGMA, _H3D_K = 1e7, 400.0      # S/m (float32-exact), W/(m K)
_H3D_CURRENT = 100.0                 # A, constant from t = 0+
# s, backward-Euler steps (= the heat every): the bar's slowest mode ~6e-5 s leaves ~6e-4 of J after the first step
_H3D_STEP, _H3D_STEPS = 0.1, 3


def _h3d_bar_heat_spec():
    low, high = _H3D_BAR
    return ModelSpec(
        title='Self-test: 3D H-formulation Joule heating of a bar with a DC transport current',
        domain=DomainSpec(size_x=_H3D_WINDOW[0], size_y=_H3D_WINDOW[1], size_z=_H3D_WINDOW[2]),
        geometry=[GeometrySpec('bar', 'box', {'x0': low, 'y0': low, 'z0': 0.0, 'x1': high, 'y1': high,
                                              'z1': _H3D_WINDOW[2]})],
        materials=[MaterialSpec('medium', properties={'k': _H3D_K}, selection=['all']),
                   MaterialSpec('metal', properties={'sigma_dc': _H3D_SIGMA, 'k': _H3D_K}, selection=['bar'])],
        physics=[PhysicsSpec('magnetic', _H3D_TYPE, settings={'time_step': _H3D_STEP},
                             features=[FeatureSpec('wire', 'conductor', ['bar'],
                                                   {'current': _H3D_CURRENT, 'waveform': 'constant'})]),
                 PhysicsSpec('heat', _HEAT_TYPE, settings={'T0': _T0}, every=_H3D_STEPS, features=[
                     FeatureSpec('base', 'temperature', ['z_lo'], {'temperature': _T0})])],
        couplings=[CouplingSpec('loss', H_3D_LOSS, 'magnetic', 'heat')],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_H3D_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': _H3D_STEPS * _H3D_STEP}),
        derived_values=[DerivedValueSpec('P_heat', 'heat_Q', ['all'], 'integral'),
                        DerivedValueSpec('E_loss', 'magnetic_loss_energy', [], GLOBAL_DERIVED_OPERATION)])


def _check_h3d_bar_heat(results_by_name):
    """One window over the run: the heat source's integral = loss_energy / duration = I^2 L / (sigma A) (the air's
    parallel share ~2.4e-6 below)."""
    derived = {name: float(value) for name, value in results_by_name['run'].summary()['derived'].items()}
    joule = _H3D_CURRENT ** 2 * _H3D_WINDOW[2] / (float32_value(_H3D_SIGMA) * (_H3D_BAR[1] - _H3D_BAR[0]) ** 2)
    checks = SubChecks()
    checks.add_relative('window_power', derived['P_heat'], derived['E_loss'] / (_H3D_STEPS * _H3D_STEP),
                        _BLOCK_TOLERANCE)
    checks.add_relative('joule_I2R', derived['P_heat'], joule, _BLOCK_TOLERANCE)
    return checks.result(joule_W=joule)


H_3D_HEAT_CASES = (
    SelfTestCase(
        name='magnetic_h_transient_3d_heat_loss_bar',
        label='H-formulation magnetics 3D + heat: Joule heating of a bar with a DC transport current',
        description=(f'magnetic_fields_h_transient_3d on builtin Kuhn tetrahedra ({_H3D_CELL * 1e3:g} mm cubes): a '
                     f'square bar ({(_H3D_BAR[1] - _H3D_BAR[0]) * 1e2:g} cm side, sigma_dc {_H3D_SIGMA:g} S/m) along '
                     f'z through a {_H3D_WINDOW[0] * 1e2:g} x {_H3D_WINDOW[1] * 1e2:g} x {_H3D_WINDOW[2] * 1e2:g} cm '
                     f'window, a conductor feature with a constant current {_H3D_CURRENT:g} A (every outer face holds '
                     f'its line field), {_H3D_STEPS} backward-Euler steps of {_H3D_STEP:g} s; steady heat on the same '
                     f'mesh (T0 on z_lo) with every {_H3D_STEPS}, so one {H_3D_LOSS} window spans the run. The '
                     'integral of the transferred heat source against loss_energy / duration and against I^2 L / '
                     f'(sigma A); relative {_BLOCK_TOLERANCE:g} (float32 per-element values; the air\'s parallel '
                     'share of the current lowers the loss by ~2.4e-6).'),
        specs=lambda: {'run': _h3d_bar_heat_spec()}, check=_check_h3d_bar_heat),
)
