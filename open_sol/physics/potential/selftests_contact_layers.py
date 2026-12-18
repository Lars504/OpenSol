"""Analytic self-tests of the contact_layer feature (definition_contact_layers / contact_layers.py) on planar
triangles: two layers in series along x with a film on their interface (the outline of 'left' at x = L1; its window-edge
parts take no film), driven across x. V is linear per layer and jumps by flux / h at the film, so P1 and P2 hold it
exactly: electric_currents I = V W / (L1 / s1 + 1 / G + L2 / s2) (film G = sigma_film / d, quadratic; contact
resistance G = 1 / R_c, linear), electrostatics Q = V W / (L1 / (eps0 e1) + 1 / C + L2 / (eps0 e2)) (C = eps0 e_film /
d, linear), electric_currents_ac Y = W t / (L1 / y1 + 1 / (G + j omega C) + L2 / y2) (linear); the film's own current /
charge equals the electrode's, its loss / energy its share. Specs built fresh, cpu backend; registered by definition
(DC case) and definition_ac (the AC case)."""
import math

from ...core.constants import EPS0, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_ac import _EXACT, _admittivity, _derived, _spec, _terminal

# layout: window L x W, 'left' [0, L1], 'right' [L1, L]; the film on the outline of 'left' (x = L1, a mesh line)
_LENGTH, _SPLIT, _WIDTH = 2e-3, 1e-3, 1e-3   # m: L, L1, W
_ELEMENT = 2.5e-4                             # m (V linear per layer: exact on any size)
_VOLTAGE = 1.0                                # V across the stack
_DC_EXACT = 1e-6                              # relative (host solve, float64 reactions)
# electric_currents: sigma_dc per layer [S/m]; film sigma_f [S/m], d [m]; contact resistance R_c [Ohm m^2]
_SIGMA = {'left': 1e2, 'right': 1e1}
_FILM_SIGMA, _FILM_THICKNESS = 1e-2, 1e-6
_CONTACT_RESISTANCE = 5e-5
# electrostatics: eps_dc per layer; film eps_f, d [m]
_EPS = {'left': 4.0, 'right': 10.0}
_FILM_EPS, _DIELECTRIC_THICKNESS = 2.0, 1e-4
# electric_currents_ac: (sigma_dc, eps_dc) per layer; film sigma_f, eps_f, d; frequency, out-of-plane thickness
_AC_LAYERS = {'left': (1e-2, 4.0), 'right': (1e-4, 40.0)}
_AC_FILM = (1e-6, 3.0, 1e-6)
_AC_FREQUENCY = 1e5                           # Hz
_AC_THICKNESS = 5e-3                          # m

_DC_RUNS = {   # run -> (physics type, discretization, film params)
    'currents_film': ('electric_currents', 'quadratic',
                      {'specify': 'film', 'thickness': _FILM_THICKNESS, 'sigma_film': _FILM_SIGMA}),
    'currents_contact': ('electric_currents', 'linear',
                         {'specify': 'contact_resistance', 'contact_resistance': _CONTACT_RESISTANCE}),
    'electrostatics_film': ('electrostatics', 'linear', {'thickness': _DIELECTRIC_THICKNESS, 'eps_film': _FILM_EPS}),
}


def _geometry():
    return [GeometrySpec('left', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _SPLIT, 'y1': _WIDTH}),
            GeometrySpec('right', 'rectangle', {'x0': _SPLIT, 'y0': 0.0, 'x1': _LENGTH, 'y1': _WIDTH})]


def _mesh():
    return MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)


# ---- electric_currents / electrostatics ----
def _dc_spec(run):
    """'anode' voltage on x_lo at _VOLTAGE, 'cathode' on x_hi at 0 V, the film 'film' on the outline of 'left'."""
    type_name, order, film = _DC_RUNS[run]
    prop, values = ('sigma_dc', _SIGMA) if type_name == 'electric_currents' else ('eps_dc', _EPS)
    return ModelSpec(
        title=f'Self-test: contact layer between two layers ({run})',
        domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH), geometry=_geometry(),
        materials=[MaterialSpec(f'{name}_material', properties={prop: value}, selection=[name])
                   for name, value in values.items()],
        physics=[PhysicsSpec(type_name, type_name, settings={'discretization': order}, features=[
            FeatureSpec('anode', 'voltage', ['x_lo'], {'voltage': _VOLTAGE}),
            FeatureSpec('cathode', 'voltage', ['x_hi'], {'voltage': 0.0}),
            FeatureSpec('film', 'contact_layer', ['left'], dict(film))])],
        meshes=[_mesh()], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _dc_expected(run) -> tuple:
    """(flux per metre [A/m | C/m], film loss [W/m] | energy [J/m]) of the series stack."""
    type_name, _, film = _DC_RUNS[run]
    lengths = {'left': _SPLIT, 'right': _LENGTH - _SPLIT}
    if type_name == 'electric_currents':
        layers = sum(lengths[name] / float32_value(sigma) for name, sigma in _SIGMA.items())
        conductance = (1.0 / _CONTACT_RESISTANCE if film['specify'] == 'contact_resistance'
                       else _FILM_SIGMA / _FILM_THICKNESS)
        flux = _VOLTAGE * _WIDTH / (layers + 1.0 / conductance)
        return flux, flux ** 2 / (conductance * _WIDTH)
    layers = sum(lengths[name] / (EPS0 * float32_value(eps)) for name, eps in _EPS.items())
    capacitance = EPS0 * _FILM_EPS / _DIELECTRIC_THICKNESS
    flux = _VOLTAGE * _WIDTH / (layers + 1.0 / capacitance)
    return flux, 0.5 * flux ** 2 / (capacitance * _WIDTH)


def _check_dc(results_by_name):
    """Per run: the anode's current / charge, the cathode's (-), the film's flux and its loss / energy against the
    series closed form."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        type_name = _DC_RUNS[run][0]
        quantity, power = ('current', 'loss') if type_name == 'electric_currents' else ('charge', 'energy')
        flux, expected_power = _dc_expected(run)
        checks.add_relative(f'{run}_anode', results.result(type_name, 'anode')[quantity], flux, _DC_EXACT)
        checks.add_relative(f'{run}_cathode', -float(results.result(type_name, 'cathode')[quantity]), flux, _DC_EXACT)
        film = results.result(type_name, 'film')
        checks.add_relative(f'{run}_film_{quantity}', film[quantity], flux, _DC_EXACT)
        checks.add_relative(f'{run}_film_{power}', film[power], expected_power, _DC_EXACT)
    return checks.result()


# ---- electric_currents_ac ----
def _ac_spec():
    """Terminal 'drive' on x_lo at 1 V, ground on x_hi, the film 'film' (sigma_f, eps_f, d) on the outline of 'left',
    linear elements."""
    sigma, eps, thickness = _AC_FILM
    return _spec('AC currents: contact layer between two lossy layers (planar triangles)', (_LENGTH, _WIDTH),
                 [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': 1.0}),
                  FeatureSpec('ground', 'ground', ['x_hi']),
                  FeatureSpec('film', 'contact_layer', ['left'],
                              {'specify': 'film', 'thickness': thickness, 'sigma_film': sigma, 'eps_film': eps})],
                 _mesh(), [MaterialSpec(f'{name}_material', properties={'sigma_dc': s, 'eps_dc': e}, selection=[name])
                           for name, (s, e) in _AC_LAYERS.items()],
                 geometry=_geometry(),
                 settings={'frequency': _AC_FREQUENCY, 'discretization': 'linear', 'thickness': _AC_THICKNESS})


def _check_ac(results_by_name):
    """Y = W t / (L1 / y1 + 1 / y_f + L2 / y2), y_f = (sigma_f + j omega eps0 eps_f) / d; the film current = the
    terminal current; film loss = G |I|^2 / (2 |y_f|^2 W t); the terminal power = joule_loss (the film included)."""
    results = results_by_name['film']
    sigma, eps, thickness = _AC_FILM
    lengths = {'left': _SPLIT, 'right': _LENGTH - _SPLIT}
    film_admittivity = (sigma + 2j * math.pi * _AC_FREQUENCY * EPS0 * eps) / thickness
    impedance = (sum(lengths[name] / _admittivity(s, e, _AC_FREQUENCY) for name, (s, e) in _AC_LAYERS.items())
                 + 1.0 / film_admittivity) / (_WIDTH * _AC_THICKNESS)
    voltage, current, power = _terminal(results, 'drive')
    admittance = current / voltage
    expected = 1.0 / impedance
    checks = SubChecks()
    checks.add_error('admittance', abs(admittance - expected) / abs(expected), _EXACT,
                     measured=[admittance.real, admittance.imag], expected=[expected.real, expected.imag])
    film = results.result('currents_ac', 'film')
    film_current = complex(float(film['current_re']), float(film['current_im']))
    checks.add_error('film_current', abs(film_current - current) / abs(current), _EXACT)
    film_loss = 0.5 * (sigma / thickness) * abs(current) ** 2 / (abs(film_admittivity) ** 2 * _WIDTH * _AC_THICKNESS)
    checks.add_relative('film_loss', film['loss'], film_loss, _EXACT)
    checks.add_relative('power_identity', power, _derived(results, 'joule_loss'), _EXACT)
    return checks.result(expected_admittance=[expected.real, expected.imag])


_LAYOUT = (f'two layers along x in a {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm planar window (left [0, '
           f'{_SPLIT * 1e3:g}] mm, right beyond), triangles of {_ELEMENT * 1e3:g} mm, a contact_layer on the outline '
           "of 'left' (the x = L1 interface; its window-edge parts take no film)")

CONTACT_LAYER_SELFTEST_CASES = (
    SelfTestCase(
        name='potential_contact_layer_series',
        label='Electric currents / electrostatics on triangles: contact layer between two layers',
        description=(f'{_LAYOUT}, {_VOLTAGE:g} V on x_lo against 0 V on x_hi. Runs: electric_currents with a film '
                     f'(sigma_f {_FILM_SIGMA:g} S/m, d {_FILM_THICKNESS:g} m, quadratic) and with a contact resistance '
                     f'(R_c {_CONTACT_RESISTANCE:g} Ohm m^2, linear), I = V W / (L1 / s1 + 1 / G + L2 / s2); '
                     f'electrostatics with a film (eps_f {_FILM_EPS:g}, d {_DIELECTRIC_THICKNESS:g} m, linear), Q = V '
                     'W / (L1 / (eps0 e1) + d / (eps0 e_f) + L2 / (eps0 e2)). The electrode currents / charges, the '
                     "film's own and its loss I^2 / (G W) / energy Q^2 / (2 C W), exact to "
                     f'{_DC_EXACT:g} (V is linear per layer).'),
        specs=lambda: {run: _dc_spec(run) for run in _DC_RUNS}, check=_check_dc),
)

CONTACT_LAYER_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_contact_layer_series',
        label='Electric currents AC on triangles: lossy dielectric film between two layers',
        description=(f'{_LAYOUT}; layers (sigma_dc, eps_dc) {_AC_LAYERS["left"]} / {_AC_LAYERS["right"]}, film '
                     f'sigma_f {_AC_FILM[0]:g} S/m, eps_f {_AC_FILM[1]:g}, d {_AC_FILM[2]:g} m, {_AC_FREQUENCY:g} Hz, '
                     f'thickness {_AC_THICKNESS * 1e3:g} mm, linear elements; 1 V terminal on x_lo, ground on x_hi. '
                     'The admittance against W t / (L1 / y1 + d / (sigma_f + j omega eps0 eps_f) + L2 / y2), the film '
                     'current against the terminal current, the film loss against G |I|^2 / (2 |y_f|^2 W t) and the '
                     f'terminal power against joule_loss (the film included), exact to {_EXACT:g}.'),
        specs=lambda: {'film': _ac_spec()}, check=_check_ac),
)
