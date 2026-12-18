"""Analytic self-tests of the current_shell feature (definition_shells / shells.py, fem.surface_stiffness): a shell on
the bottom face of a window driven across x (voltage / terminal on x_lo, 0 V on x_hi). V = V0 (1 - x / L) solves the
bulk and the shell alike (the shell's tangential field equals the bulk's, no current crosses its edge), so P1 and P2
hold it exactly and the shell adds its sheet coefficient in parallel with the bulk: electric_currents (planar
triangles, a conducting top half over an insulating bottom half: the shell carries its current alone over the
insulator, through carrier elements) I = V0 / L (sigma W / 2 + G_s), G_s = sigma_s d, shell loss G_s V0^2 / L;
electrostatics with a two-layer shell Q = V0 / L (eps0 eps W + C_s), C_s = eps0 (d1 e1 + d2 e2), energy C_s V0^2 /
(2 L); tetrahedra (conducting top half, shell on z_lo over the insulating bottom: the Dirichlet faces hold the shell's
dofs there) I = V0 / L (sigma W H / 2 + G_s W); electric_currents_ac Y = t / L (y W + G_s + j omega C_s), the shell
loss G_s |V0|^2 t / (2 L) and energy C_s |V0|^2 t / (4 L). Specs built fresh, cpu backend; registered by definition
(the DC cases) and definition_ac (the AC case)."""
import math

from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, float32_value
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_ac import _EXACT, _admittivity, _derived, _spec, _terminal

_LENGTH, _WIDTH = 2e-3, 1e-3        # m: planar window L x W (the shell on y_lo, along x)
_ELEMENT = 2.5e-4                   # m (V linear: exact on any size; two element rows under the conductor)
_VOLTAGE = 1.0                      # V on x_lo, 0 V on x_hi
_DC_EXACT = 1e-6                    # relative (host solve, float64 reactions)
# electric_currents: the conductor 'top' (y > W / 2) sigma [S/m]; shell sigma_s [S/m], d [m]
_SIGMA = 1e2
_SHELL_SIGMA, _SHELL_THICKNESS = 5e4, 1e-6
# electrostatics: the body eps; the shell's layers [thickness, eps_r]
_EPS = 4.0
_SHELL_LAYERS = ((1e-5, 3.0), (2e-5, 10.0))
# tetrahedra (builtin Kuhn cubes): box L x W x H, conductor z > H / 2, shell on z_lo
_BOX = (1e-6, 0.5e-6, 0.5e-6)
_BOX_CELL = 0.25e-6
_BOX_SIGMA = 1e6
_BOX_SHELL = (1e7, 1e-8)            # sigma_s [S/m], d [m]
# electric_currents_ac: body (sigma, eps), shell (sigma_s, eps_s, d), frequency, out-of-plane thickness
_AC_BODY = (1e-2, 4.0)
_AC_SHELL = (0.1, 1000.0, 1e-4)
_AC_FREQUENCY = 1e6                 # Hz
_AC_THICKNESS = 5e-3                # m

_DC_RUNS = {   # run -> (physics type, discretization)
    'currents_linear': ('electric_currents', 'linear'),
    'currents_quadratic': ('electric_currents', 'quadratic'),
    'electrostatics_layers': ('electrostatics', 'linear'),
}


def _mesh():
    return MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_ELEMENT)


def _electrodes():
    return [FeatureSpec('anode', 'voltage', ['x_lo'], {'voltage': _VOLTAGE}),
            FeatureSpec('cathode', 'voltage', ['x_hi'], {'voltage': 0.0})]


# ---- electric_currents / electrostatics on triangles ----
def _dc_spec(run):
    """electric_currents: 'top' (y > W / 2) conducts, the bottom half insulates, the shell on y_lo; electrostatics:
    'body' fills the window, a two-layer shell on y_lo."""
    type_name, order = _DC_RUNS[run]
    if type_name == 'electric_currents':
        geometry = [GeometrySpec('top', 'rectangle', {'x0': 0.0, 'y0': 0.5 * _WIDTH, 'x1': _LENGTH, 'y1': _WIDTH})]
        materials = [MaterialSpec('conductor', properties={'sigma_dc': _SIGMA}, selection=['top'])]
        shell = {'specify': 'shell', 'thickness': _SHELL_THICKNESS, 'sigma_shell': _SHELL_SIGMA}
    else:
        geometry = [GeometrySpec('body', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _LENGTH, 'y1': _WIDTH})]
        materials = [MaterialSpec('dielectric', properties={'eps_dc': _EPS}, selection=['body'])]
        shell = {'specify': 'layers', 'layers': [list(row) for row in _SHELL_LAYERS]}
    return ModelSpec(
        title=f'Self-test: current shell along the bottom face ({run})',
        domain=DomainSpec(size_x=_LENGTH, size_y=_WIDTH), geometry=geometry, materials=materials,
        physics=[PhysicsSpec(type_name, type_name, settings={'discretization': order}, features=[
            *_electrodes(), FeatureSpec('shell', 'current_shell', ['y_lo'], shell)])],
        meshes=[_mesh()], solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _dc_expected(run) -> tuple:
    """(flux per metre [A/m | C/m], shell loss [W/m] | energy [J/m])."""
    if _DC_RUNS[run][0] == 'electric_currents':
        sheet = _SHELL_SIGMA * _SHELL_THICKNESS
        return _VOLTAGE / _LENGTH * (float32_value(_SIGMA) * 0.5 * _WIDTH + sheet), sheet * _VOLTAGE ** 2 / _LENGTH
    sheet = EPS0 * sum(thickness * eps for thickness, eps in _SHELL_LAYERS)
    flux = _VOLTAGE / _LENGTH * (EPS0 * float32_value(_EPS) * _WIDTH + sheet)
    return flux, 0.5 * sheet * _VOLTAGE ** 2 / _LENGTH


def _box_spec():
    """Tetrahedra: 'top' (z > H / 2) conducts, the shell on z_lo over the insulating bottom, linear elements."""
    length, width, height = _BOX
    sigma, thickness = _BOX_SHELL
    return ModelSpec(
        title='Self-test: current shell on the bottom face of a box (tetrahedra)',
        domain=DomainSpec(size_x=length, size_y=width, size_z=height),
        geometry=[GeometrySpec('top', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': 0.5 * height, 'x1': length, 'y1': width,
                                              'z1': height})],
        materials=[MaterialSpec('conductor', properties={'sigma_dc': _BOX_SIGMA}, selection=['top'])],
        physics=[PhysicsSpec('electric_currents', 'electric_currents', settings={'discretization': 'linear'},
                             features=[*_electrodes(), FeatureSpec('shell', 'current_shell', ['z_lo'], {
                                 'specify': 'shell', 'thickness': thickness, 'sigma_shell': sigma})])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_BOX_CELL, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY))


def _box_expected() -> tuple:
    """(current [A], shell loss [W]) of the box."""
    length, width, height = _BOX
    sheet = _BOX_SHELL[0] * _BOX_SHELL[1]
    return (_VOLTAGE / length * (float32_value(_BOX_SIGMA) * width * 0.5 * height + sheet * width),
            sheet * width * _VOLTAGE ** 2 / length)


def _check_dc(results_by_name):
    """Per run: the anode's current / charge, the cathode's (-) and the shell's loss / energy against the closed
    form."""
    checks = SubChecks()
    for run, results in results_by_name.items():
        type_name = 'electric_currents' if run == 'box_linear' else _DC_RUNS[run][0]
        quantity, power = ('current', 'loss') if type_name == 'electric_currents' else ('charge', 'energy')
        flux, expected_power = _box_expected() if run == 'box_linear' else _dc_expected(run)
        checks.add_relative(f'{run}_anode', results.result(type_name, 'anode')[quantity], flux, _DC_EXACT)
        checks.add_relative(f'{run}_cathode', -float(results.result(type_name, 'cathode')[quantity]), flux, _DC_EXACT)
        checks.add_relative(f'{run}_shell_{power}', results.result(type_name, 'shell')[power], expected_power,
                            _DC_EXACT)
    return checks.result()


# ---- electric_currents_ac ----
def _ac_spec():
    """Terminal 'drive' on x_lo at 1 V, ground on x_hi, the body (sigma, eps) and the shell (sigma_s, eps_s, d) on
    y_lo, linear elements."""
    sigma, eps, thickness = _AC_SHELL
    return _spec('AC currents: current shell along the bottom face (planar triangles)', (_LENGTH, _WIDTH),
                 [FeatureSpec('drive', 'terminal', ['x_lo'], {'drive': 'voltage', 'voltage': 1.0}),
                  FeatureSpec('ground', 'ground', ['x_hi']),
                  FeatureSpec('shell', 'current_shell', ['y_lo'],
                              {'specify': 'shell', 'thickness': thickness, 'sigma_shell': sigma, 'eps_shell': eps})],
                 _mesh(), [MaterialSpec('body_material', properties={'sigma_dc': _AC_BODY[0], 'eps_dc': _AC_BODY[1]},
                                        selection=['body'])],
                 geometry=[GeometrySpec('body', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': _LENGTH, 'y1': _WIDTH})],
                 settings={'frequency': _AC_FREQUENCY, 'discretization': 'linear', 'thickness': _AC_THICKNESS})


def _check_ac(results_by_name):
    """Y = t / L (y W + G_s + j omega C_s); shell loss G_s |V|^2 t / (2 L), energy C_s |V|^2 t / (4 L); the terminal
    power = joule_loss (the shell included)."""
    results = results_by_name['shell']
    sigma, eps, thickness = _AC_SHELL
    conductance, capacitance = sigma * thickness, EPS0 * eps * thickness
    omega = 2.0 * math.pi * _AC_FREQUENCY
    expected = _AC_THICKNESS / _LENGTH * (_admittivity(*_AC_BODY, _AC_FREQUENCY) * _WIDTH + conductance
                                          + 1j * omega * capacitance)
    voltage, current, power = _terminal(results, 'drive')
    admittance = current / voltage
    checks = SubChecks()
    checks.add_error('admittance', abs(admittance - expected) / abs(expected), _EXACT,
                     measured=[admittance.real, admittance.imag], expected=[expected.real, expected.imag])
    shell = results.result('currents_ac', 'shell')
    scale = abs(voltage) ** 2 * _AC_THICKNESS / _LENGTH
    checks.add_relative('shell_loss', shell['loss'], 0.5 * conductance * scale, _EXACT)
    checks.add_relative('shell_energy', shell['energy'], 0.25 * capacitance * scale, _EXACT)
    checks.add_relative('power_identity', power, _derived(results, 'joule_loss'), _EXACT)
    return checks.result(expected_admittance=[expected.real, expected.imag])


_LAYOUT = (f'a {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm planar window, triangles of {_ELEMENT * 1e3:g} mm, a '
           'current_shell on y_lo, driven across x')

CURRENT_SHELL_SELFTEST_CASES = (
    SelfTestCase(
        name='potential_current_shell_parallel',
        label='Electric currents / electrostatics on triangles and tetrahedra: current shell beside the bulk',
        description=(f'{_LAYOUT}, {_VOLTAGE:g} V on x_lo against 0 V on x_hi. electric_currents (P1 and P2): a '
                     f'conductor (sigma {_SIGMA:g} S/m) in y > W / 2, an insulator below, the shell (sigma_s '
                     f'{_SHELL_SIGMA:g} S/m, d {_SHELL_THICKNESS:g} m) on the insulator: I = V / L (sigma W / 2 + '
                     'sigma_s d), shell loss sigma_s d V^2 / L; electrostatics (P1, eps '
                     f'{_EPS:g}) with a layered shell {_SHELL_LAYERS} ([d, eps_r]): Q = V / L (eps0 eps W + eps0 sum '
                     'd_i eps_i), shell energy eps0 sum d_i eps_i V^2 / (2 L); tetrahedra (P1, box '
                     f'{_BOX} m, conductor sigma {_BOX_SIGMA:g} S/m in z > H / 2, shell {_BOX_SHELL} [sigma_s, d] on '
                     'z_lo): I = V / L (sigma W H / 2 + sigma_s d W). Electrode currents / charges and the shell '
                     f'values exact to {_DC_EXACT:g} (V is linear).'),
        specs=lambda: {**{run: _dc_spec(run) for run in _DC_RUNS}, 'box_linear': _box_spec()}, check=_check_dc),
)

CURRENT_SHELL_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='currents_ac_current_shell_parallel',
        label='Electric currents AC on triangles: lossy dielectric shell beside a lossy body',
        description=(f'{_LAYOUT}; body (sigma_dc, eps_dc) {_AC_BODY}, shell sigma_s {_AC_SHELL[0]:g} S/m, eps_s '
                     f'{_AC_SHELL[1]:g}, d {_AC_SHELL[2]:g} m, {_AC_FREQUENCY:g} Hz, thickness '
                     f'{_AC_THICKNESS * 1e3:g} mm, linear elements; 1 V terminal on x_lo, ground on x_hi. The '
                     'admittance against t / L (y W + sigma_s d + j omega eps0 eps_s d), the shell loss / energy '
                     'against G_s |V|^2 t / (2 L) / C_s |V|^2 t / (4 L) and the terminal power against joule_loss, '
                     f'exact to {_EXACT:g}.'),
        specs=lambda: {'shell': _ac_spec()}, check=_check_ac),
)
