"""Analytic self-tests of the contact_layer feature between the model and an electrode (contact_layers header "Electrode
sides"): a slab along x, driven across it, with a film on the outer faces under its electrodes. V is linear in the slab
and jumps by flux / h at each film, so P1 and P2 hold the series closed forms exactly: electric_currents I = V W / (1 /
G_1 + L / s + 1 / G_2) (voltage and current drive, triangles and tetrahedra, an electrode object outside the solve),
electrostatics Q = V W / (d / (eps0 e_f) + L / (eps0 e)) (equal to the Stern layer of the voltage feature),
electric_currents_ac with G + j omega C, electric_currents_transient the backward-Euler recursion of the film
capacitance charged through the slab. Film currents count from the electrode into the model. One run has no closed form
(two electrodes meeting at a corner, a film under one): current balance, power identity and the film's limit. Specs
built fresh, cpu backend; registered by definition, definition_ac and definition_transient."""
import math

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_ac import _EXACT, _admittivity, _derived, _ground_current, _spec, _terminal
from .selftests_transient import _EXACT as _TRANSIENT_EXACT
from .selftests_transient import _spec as _transient_spec
from .selftests_transient import _table as _transient_table

_LENGTH, _WIDTH = 2e-3, 1e-3        # m: slab along x, its cross-section per metre of depth
_ELEMENT = 2.5e-4                   # m (V linear in the slab: exact on any size)
_VOLTAGE = 1.0                      # V
_DC_EXACT = 1e-6                    # relative (host solve, float64 reactions; q_joule is float32 per element)
# electric_currents: slab, the contact resistance under the anode, the film under the cathode
_SIGMA = 1e2                        # S/m
_CONTACT_RESISTANCE = 5e-5          # Ohm m^2
_FILM_SIGMA, _FILM_THICKNESS = 1e-2, 1e-6   # S/m, m
_CURRENT = 5.0                      # A/m (current-driven anode)
_BODY = 5e-4                        # m: the electrode object [0, _BODY] x W of run 'body'
_BOX = (1e-6, 0.5e-6, 0.5e-6)       # m (builtin Kuhn cubes of _BOX_CELL)
_BOX_CELL = 0.25e-6
_BOX_SIGMA, _BOX_FILM = 1e6, (1e3, 1e-9)    # S/m; film sigma_f [S/m], d [m]
# electrostatics: slab, the oxide under the anode
_EPS, _OXIDE_EPS, _OXIDE_THICKNESS = 4.0, 2.0, 1e-4
# electric_currents_ac: slab (sigma_dc, eps_dc), the film (sigma_f, eps_f, d) under the terminal, R_c at the ground
_AC_SLAB, _AC_FILM, _AC_CONTACT = (1e-2, 40.0), (1e-6, 3.0, 1e-6), 0.1
_AC_FREQUENCY, _AC_THICKNESS = 1e5, 5e-3    # Hz, m out of plane
# electric_currents_transient: slab (float32-exact), film under the terminal
_STEP_SLAB, _STEP_FILM = (0.5, 1.0), (1e-4, 4.0, 1e-6)
_STEP_THICKNESS = 1e-2              # m out of plane
_STEPS, _STEPS_PER_TAU = 4, 2

_CONTACT = {'specify': 'contact_resistance', 'contact_resistance': _CONTACT_RESISTANCE}
_FILM = {'specify': 'film', 'thickness': _FILM_THICKNESS, 'sigma_film': _FILM_SIGMA}
_OXIDE = {'thickness': _OXIDE_THICKNESS, 'eps_film': _OXIDE_EPS}


def _mesh():
    return MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)


def _slab(x0=0.0):
    return GeometrySpec('slab', 'rectangle', {'x0': x0, 'y0': 0.0, 'x1': _LENGTH, 'y1': _WIDTH})


def _film(name, entity, params):
    return FeatureSpec(name, 'contact_layer', [entity], dict(params))


# ---- electric_currents / electrostatics ----
def _dc_model(run, features, order='linear', type_name='electric_currents', geometry=None, box=False):
    """One physics on the 'slab' (a box of tetrahedra with `box`); electric_currents: derived value 'joule', the
    integral of q_joule."""
    currents = type_name == 'electric_currents'
    if box:
        length, width, height = _BOX
        geometry = [GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': length, 'y1': width,
                                                 'z1': height})]
        mesh = MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_BOX_CELL, mesher='builtin')
        domain = DomainSpec(size_x=length, size_y=width, size_z=height)
    else:
        geometry, mesh = geometry or [_slab()], _mesh()
        domain = DomainSpec(size_x=_LENGTH, size_y=_WIDTH)
    properties = {'sigma_dc': _BOX_SIGMA if box else _SIGMA} if currents else {'eps_dc': _EPS}
    return ModelSpec(
        title=f'Self-test: contact layer under an electrode ({run})', domain=domain, geometry=geometry,
        materials=[MaterialSpec('slab_material', properties=properties, selection=['slab'])],
        physics=[PhysicsSpec(type_name, type_name, settings={'discretization': order}, features=features)],
        meshes=[mesh], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[DerivedValueSpec('joule', 'q_joule', [], 'integral')] if currents else [])


def _dc_specs() -> dict:
    """Runs of electric_currents (see the case description) and the two electrostatic runs."""
    anode = FeatureSpec('anode', 'voltage', ['x_lo'], {'voltage': _VOLTAGE})
    cathode = FeatureSpec('cathode', 'voltage', ['x_hi'], {'voltage': 0.0})
    driven = {'drive': 'current', 'current': _CURRENT}
    films = [_film('film_anode', 'x_lo', _CONTACT), _film('film_cathode', 'x_hi', _FILM)]
    sigma, thickness = _BOX_FILM
    stern = {'voltage': _VOLTAGE, 'stern_thickness': _OXIDE_THICKNESS, 'stern_permittivity': _OXIDE_EPS}
    return {
        'voltage': _dc_model('voltage drive', [anode, cathode, *films], 'quadratic'),
        'current': _dc_model('current drive', [FeatureSpec('anode', 'voltage', ['x_lo'], driven), cathode, *films]),
        'body': _dc_model('electrode object', [FeatureSpec('anode', 'terminal', ['plate'], driven), cathode,
                                               _film('film_anode', 'plate', _CONTACT)],
                          geometry=[GeometrySpec('plate', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _BODY,
                                                                        'y1': _WIDTH}), _slab(_BODY)]),
        'box': _dc_model('tetrahedra', [anode, cathode, _film('film_anode', 'x_lo', {
            'specify': 'film', 'thickness': thickness, 'sigma_film': sigma})], box=True),
        'corner': _dc_model('two electrodes at a corner', [
            anode, FeatureSpec('cathode', 'voltage', ['y_lo'], {'voltage': 0.0}),
            _film('film_anode', 'x_lo', _CONTACT)], 'quadratic'),
        'oxide': _dc_model('oxide film', [anode, cathode, _film('film_anode', 'x_lo', _OXIDE)],
                           type_name='electrostatics'),
        'stern': _dc_model('Stern layer', [FeatureSpec('anode', 'voltage', ['x_lo'], stern), cathode],
                           type_name='electrostatics'),
    }


def _series(run) -> tuple:
    """({film: conductance per area}, resistance x area of the whole stack, cross-section) of an electric_currents
    run."""
    films, area = {'film_anode': 1.0 / _CONTACT_RESISTANCE}, _WIDTH
    if run == 'box':
        films, area = {'film_anode': _BOX_FILM[0] / _BOX_FILM[1]}, _BOX[1] * _BOX[2]
        slab = _BOX[0] / float32_value(_BOX_SIGMA)
    elif run == 'body':
        slab = (_LENGTH - _BODY) / float32_value(_SIGMA)
    else:
        films['film_cathode'] = _FILM_SIGMA / _FILM_THICKNESS
        slab = _LENGTH / float32_value(_SIGMA)
    return films, slab + sum(1.0 / value for value in films.values()), area


def _check_currents(checks, run, results):
    """Electrode voltage and currents, each film's current (from its electrode into the model) and loss, and the
    integral of q_joule = V I."""
    films, resistance, area = _series(run)
    fed = run in ('current', 'body')
    current = _CURRENT if fed else _VOLTAGE * area / resistance
    voltage = current * resistance / area
    anode, cathode = (results.result('electric_currents', name) for name in ('anode', 'cathode'))
    checks.add_relative(f'{run}_voltage', anode['voltage'], voltage, _DC_EXACT)
    checks.add_relative(f'{run}_anode', anode['current'], current, _DC_EXACT)
    checks.add_relative(f'{run}_cathode', cathode['current'], -current, _DC_EXACT)
    for name, conductance in films.items():
        film = results.result('electric_currents', name)
        checks.add_relative(f'{run}_{name}_current', film['current'], current if name == 'film_anode' else -current,
                            _DC_EXACT)
        checks.add_relative(f'{run}_{name}_loss', film['loss'], current ** 2 / (conductance * area), _DC_EXACT)
    checks.add_relative(f'{run}_power', results.summary()['derived']['joule'], voltage * current, _DC_EXACT)


def _check_corner(checks, results):
    """No closed form: the film carries the anode's whole current, the currents add up to zero, q_joule integrates to
    V I (discrete identities), and the current stays below G V W, the film alone (no short circuit at the corner)."""
    anode, cathode, film = (float(results.result('electric_currents', name)['current'])
                            for name in ('anode', 'cathode', 'film_anode'))
    checks.add_relative('corner_film_current', film, anode, _DC_EXACT)
    checks.add_error('corner_balance', abs(anode + cathode) / abs(anode), _DC_EXACT)
    checks.add_relative('corner_power', results.summary()['derived']['joule'], _VOLTAGE * anode, _DC_EXACT)
    checks.add_bound('corner_film_limit', anode / (_VOLTAGE * _WIDTH / _CONTACT_RESISTANCE), 1.0)


def _check_dc(results_by_name):
    checks = SubChecks()
    for run in ('voltage', 'current', 'body', 'box'):
        _check_currents(checks, run, results_by_name[run])
    _check_corner(checks, results_by_name['corner'])
    capacitance = EPS0 * _OXIDE_EPS / _OXIDE_THICKNESS
    charge = _VOLTAGE * _WIDTH / (_LENGTH / (EPS0 * float32_value(_EPS)) + 1.0 / capacitance)
    for run in ('oxide', 'stern'):
        for name, sign in (('anode', 1.0), ('cathode', -1.0)):
            checks.add_relative(f'{run}_{name}', results_by_name[run].result('electrostatics', name)['charge'],
                                sign * charge, _DC_EXACT)
    film = results_by_name['oxide'].result('electrostatics', 'film_anode')
    checks.add_relative('oxide_film_charge', film['charge'], charge, _DC_EXACT)
    checks.add_relative('oxide_film_energy', film['energy'], 0.5 * charge ** 2 / (capacitance * _WIDTH), _DC_EXACT)
    return checks.result()


# ---- electric_currents_ac ----
def _ac_specs() -> dict:
    """1 V 'drive' terminal on x_lo under the film (sigma_f, eps_f, d), 'ground' on x_hi under a contact resistance."""
    sigma, eps, thickness = _AC_FILM
    return {'films': _spec(
        'AC currents: films under the terminal and the ground of a lossy slab', (_LENGTH, _WIDTH),
        [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': 1.0}),
         FeatureSpec('ground', 'ground', ['x_hi']),
         _film('film', 'x_lo', {'specify': 'film', 'thickness': thickness, 'sigma_film': sigma, 'eps_film': eps}),
         _film('contact', 'x_hi', {'specify': 'contact_resistance', 'contact_resistance': _AC_CONTACT})],
        _mesh(), [MaterialSpec('slab_material', properties={'sigma_dc': _AC_SLAB[0], 'eps_dc': _AC_SLAB[1]},
                               selection=['slab'])],
        geometry=[_slab()], settings={'frequency': _AC_FREQUENCY, 'discretization': 'linear',
                                      'thickness': _AC_THICKNESS})}


def _check_ac(results_by_name):
    """Y = W t / (1 / y_f + L / y + R_c), y_f = (sigma_f + j omega eps0 eps_f) / d; the film currents (from the
    electrode into the model) = the terminal's and the ground's; losses G |I|^2 / (2 |y_f|^2 W t) and R_c |I|^2 / (2 W
    t); the terminal power = joule_loss (the films included)."""
    results = results_by_name['films']
    sigma, eps, thickness = _AC_FILM
    area = _WIDTH * _AC_THICKNESS
    film_admittivity = (sigma + 2j * math.pi * _AC_FREQUENCY * EPS0 * eps) / thickness
    expected = area / (1.0 / film_admittivity + _LENGTH / _admittivity(*_AC_SLAB, _AC_FREQUENCY) + _AC_CONTACT)
    voltage, current, power = _terminal(results, 'drive')
    admittance = current / voltage
    checks = SubChecks()
    checks.add_error('admittance', abs(admittance - expected) / abs(expected), _EXACT,
                     measured=[admittance.real, admittance.imag], expected=[expected.real, expected.imag])
    ground = _ground_current(results, 'ground')
    checks.add_error('ground_current', abs(ground + expected) / abs(expected), _EXACT)
    losses = {'film': sigma / thickness / abs(film_admittivity) ** 2, 'contact': _AC_CONTACT}   # Ohm m^2
    for name, sign in (('film', 1.0), ('contact', -1.0)):
        film = results.result('currents_ac', name)
        through = complex(float(film['current_re']), float(film['current_im']))
        checks.add_error(f'{name}_current', abs(through - sign * expected) / abs(expected), _EXACT)
        checks.add_relative(f'{name}_loss', film['loss'], 0.5 * losses[name] * abs(expected) ** 2 / area, _EXACT)
    checks.add_relative('power_identity', power, _derived(results, 'joule_loss'), _EXACT)
    return checks.result()


# ---- electric_currents_transient ----
def _step_layers() -> tuple:
    """(film G, film C, slab G, slab C) per area [S/m^2, F/m^2]."""
    sigma, eps, thickness = _STEP_FILM
    return (sigma / thickness, EPS0 * eps / thickness, _STEP_SLAB[0] / _LENGTH, EPS0 * _STEP_SLAB[1] / _LENGTH)


def _step_specs() -> dict:
    """'drive' terminal on x_lo (an ideal step to _VOLTAGE at t = 0) under the film, ground on x_hi, from rest, linear
    elements, backward-Euler steps of tau / _STEPS_PER_TAU, tau = (C_f + C) / (G_f + G)."""
    film_g, film_c, slab_g, slab_c = _step_layers()
    step = (film_c + slab_c) / (film_g + slab_g) / _STEPS_PER_TAU
    sigma, eps, thickness = _STEP_FILM
    return {'step': _transient_spec(
        'Transient currents: film capacitance under the terminal charged through a slab', (_LENGTH, _WIDTH),
        [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': _VOLTAGE}),
         FeatureSpec('ground', 'ground', ['x_hi']),
         _film('film', 'x_lo', {'specify': 'film', 'thickness': thickness, 'sigma_film': sigma, 'eps_film': eps})],
        _mesh(), [MaterialSpec('slab_material', properties={'sigma_dc': _STEP_SLAB[0], 'eps_dc': _STEP_SLAB[1]},
                               selection=['slab'])],
        [_slab()], {'time_step': step, 'time_scheme': 'backward_euler', 'discretization': 'linear',
                    'thickness': _STEP_THICKNESS}, _STEPS * step)}


def _check_step(results_by_name):
    """Film voltage u of every step by the backward-Euler recursion of G_f u + C_f u' = G (V - u) + C (V - u)', V = u =
    0 before the first step: the terminal current (conduction + displacement), -the ground current, the film's current,
    loss G_f u^2 W t and energy C_f u^2 W t / 2."""
    results = results_by_name['step']
    film_g, film_c, slab_g, slab_c = _step_layers()
    area = _WIDTH * _STEP_THICKNESS
    times, drive = _transient_table(results, 'drive')
    _, ground = _transient_table(results, 'ground')
    _, film = _transient_table(results, 'film')
    checks = SubChecks()
    checks.add('steps', len(times) >= _STEPS, len(times))
    worst = dict.fromkeys(('terminal_current', 'ground_current', 'film_current', 'film_loss', 'film_energy'), 0.0)
    u, v = 0.0, 0.0
    for index in range(1, len(times)):
        step = times[index] - times[index - 1]
        jump = ((slab_g + slab_c / step) * _VOLTAGE + film_c / step * u + slab_c / step * (u - v)) \
            / (film_g + slab_g + (film_c + slab_c) / step)
        current = (film_g * jump + film_c * (jump - u) / step) * area
        u, v = jump, _VOLTAGE
        for name, measured, expected in (
                ('terminal_current', drive['current'][index], current),
                ('ground_current', -ground['current'][index], current),
                ('film_current', film['current'][index], current),
                ('film_loss', film['loss'][index], film_g * u ** 2 * area),
                ('film_energy', film['energy'][index], 0.5 * film_c * u ** 2 * area)):
            worst[name] = max(worst[name], abs(measured - expected) / abs(expected))
    for name, error in worst.items():
        checks.add_error(name, error, _TRANSIENT_EXACT)
    return checks.result(film_voltage=u, times=times)


_LAYOUT = (f'a slab of {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm (planar triangles of {_ELEMENT * 1e3:g} mm) driven '
           'along x, a contact_layer on the outer face x_lo between the slab and its electrode')

OUTER_CONTACT_LAYER_SELFTEST_CASES = (
    SelfTestCase(
        name='potential_outer_contact_layer',
        label='Electric currents / electrostatics on triangles and tetrahedra: films under the electrodes of a slab',
        description=(f'{_LAYOUT}. electric_currents ({_SIGMA:g} S/m): a contact resistance ({_CONTACT_RESISTANCE:g} '
                     f'Ohm m^2) under the anode and a film (sigma_f {_FILM_SIGMA:g} S/m, d {_FILM_THICKNESS:g} m) '
                     f'under the cathode, driven by {_VOLTAGE:g} V (quadratic) and by {_CURRENT:g} A/m (linear); an '
                     'electrode object without conductivity as current-driven terminal under a contact resistance; a '
                     f'box of builtin tetrahedra ({_BOX_CELL * 1e6:g} um, linear) with a film under the anode. The '
                     'electrode voltage and currents, the film currents (from the electrode into the model), their '
                     'losses and the integral of q_joule = V I against I = V W / (sum 1 / G + L / s). Electrostatics '
                     f'(eps {_EPS:g}): an oxide (eps_f {_OXIDE_EPS:g}, d {_OXIDE_THICKNESS:g} m) as contact_layer and '
                     'as Stern layer of the voltage feature, both against the series capacitance, with the film charge '
                     'and energy. Two electrodes that meet at a corner, a contact resistance under one: the film '
                     'current against that electrode\'s, the balance, q_joule against V I, and a current below V W / '
                     f'R_c. All relative tolerances {_DC_EXACT:g} (V lies in the element space, or discrete '
                     'identities).'),
        specs=_dc_specs, check=_check_dc),
)

OUTER_CONTACT_LAYER_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_outer_contact_layer',
        label='Electric currents AC on triangles: films under the terminal and the ground of a slab',
        description=(f'{_LAYOUT}; slab (sigma_dc, eps_dc) {_AC_SLAB}, film sigma_f {_AC_FILM[0]:g} S/m, eps_f '
                     f'{_AC_FILM[1]:g}, d {_AC_FILM[2]:g} m under the 1 V terminal, contact resistance {_AC_CONTACT:g} '
                     f'Ohm m^2 at the ground on x_hi, {_AC_FREQUENCY:g} Hz, thickness {_AC_THICKNESS * 1e3:g} mm, '
                     'linear elements. Admittance and ground current against W t / (d / (sigma_f + j omega eps0 eps_f) '
                     '+ L / y + R_c), the film currents and losses, and the terminal power against joule_loss (the '
                     f'films included), exact to {_EXACT:g}.'),
        specs=_ac_specs, check=_check_ac),
)

OUTER_CONTACT_LAYER_TRANSIENT_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_transient_outer_contact_layer',
        label='Electric currents transient on triangles: film under the terminal charged through a slab',
        description=(f'{_LAYOUT}; slab (sigma_dc, eps_dc) {_STEP_SLAB}, film sigma_f {_STEP_FILM[0]:g} S/m, eps_f '
                     f'{_STEP_FILM[1]:g}, d {_STEP_FILM[2]:g} m, thickness {_STEP_THICKNESS * 1e3:g} mm, linear '
                     f'elements; a {_VOLTAGE:g} V terminal switched on at t = 0 from rest, ground on x_hi, {_STEPS} '
                     f'backward-Euler steps of tau / {_STEPS_PER_TAU}, tau = (C_f + C) / (G_f + G). The film voltage '
                     'rises exponentially; per step the terminal, ground and film currents (conduction + '
                     'displacement), the film loss and energy against the backward-Euler recursion of the two lumped '
                     f'layers, exact to {_TRANSIENT_EXACT:g}.'),
        specs=_step_specs, check=_check_step),
)
