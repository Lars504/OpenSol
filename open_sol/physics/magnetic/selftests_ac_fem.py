"""Self-tests of magnetic_fields_ac on triangle meshes (MagneticACFEMPhysics): the planar skin-depth slab and the
axisymmetric skin annulus against their continuous closed forms (sinh / modified Bessel), the current-driven solid strip
against a fine finite-volume reference plus the circuit-row and Poynting identities, the lossy-dielectric slab of
displacement_current (sinh with the complex propagation constant, P1 and P2) and its strip's complex Poynting identity.
The magnetic loss of mu_dc_loss: a lossy core in a held uniform field and a conducting slab of complex mu. Open space by
boundary elements: a voltage-driven bar whose net current returns at return_distance, a bar in an applied field;
axisymmetric a conducting permeable sphere in an axial field at infinity (its complex dipole) and beside a driven ring.
cpu backend, Automatic host SuperLU. Registered by definition_ac."""
import math

import numpy as np

from ...core.constants import EPS0, MU0, TRIANGLE_MESH
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, last_value, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests import (_BAND, _LENGTH, _MAGNETIC, _RUN, _WIDTH, _Y_MIRROR_FACTOR, _band_rectangle, _derived_value,
                        _mirror_y, _scalar_value)
from .selftests_ac import (_COPPER, _DIELECTRIC_FREQUENCY, _DRIVE_POTENTIAL, _FERRITE_EPS, _FERRITE_MU, _FERRITE_SIGMA,
                           _SKIN_FREQUENCY, _STRIP_CURRENT, _STRIP_FREQUENCY, _STRIP_PHASE, MAGNETIC_AC_TYPE_NAME,
                           _skin_depth, _strip_solution)

_ELEMENT = 1e-5                    # m, uniform triangle size (skin depth 100 um / 50 um: 10 / 5 P2 elements per depth)
_DRIVE_STRIP = 1e-5                # m, width of the held strip of the planar slab
_ANNULUS = (0.2e-3, 0.21e-3)       # m, held annulus of the axisymmetric case (copper from its outer radius to x_hi)
_PSI = 2e-10                       # T m^2, held psi = r A_phi of the annulus (A_phi = 1e-6 T m at r = 0.2 mm)
_PROBE_X = {'slab': (0.1e-3, 0.2e-3, 0.3e-3), 'annulus': (0.25e-3, 0.3e-3, 0.4e-3)}   # m, probes at mid height
_FIELD_TOLERANCE = 1e-3            # relative |A| at the probes, loss and energy against the continuous solution
_REFERENCE_TOLERANCE = 1e-3        # relative R / L / loss of the strip against the 1 um finite-volume reference
_IDENTITY_TOLERANCE = 1e-9         # circuit row and Poynting identity (host float64, exact quadrature)
_REFERENCE_CELLS = 1000            # cells of the finite-volume strip reference (error ~(h / delta)^2 / 12 ~ 3e-5)
_GAUSS_INTERVALS = 2000            # composite Gauss-Legendre intervals of the annulus integrals


# ---- specs ----
def _ac_fem_model(title, features, materials, geometry, frequency, derived_values=(), axisymmetric=False,
                  extra_settings=None, size=(_LENGTH, _WIDTH), element=_ELEMENT):
    """Stationary magnetic_fields_ac-only model (P2 unless extra_settings say otherwise) on a uniform 'triangles' mesh,
    cpu backend."""
    settings = {'frequency': frequency, 'discretization': 'quadratic', **(extra_settings or {})}
    if axisymmetric:
        settings['geometry'] = 'axisymmetric'
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_MAGNETIC, MAGNETIC_AC_TYPE_NAME, settings=settings, features=list(features))],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=element)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=list(derived_values))


def _probes(kind):
    """(probe points, probe features) at _PROBE_X[kind], mid height."""
    points = [GeometrySpec(f'p{index}', 'point', {'x': x, 'y': 0.5 * _WIDTH})
              for index, x in enumerate(_PROBE_X[kind])]
    return points, [FeatureSpec(f'probe{index}', 'probe', [point.name]) for index, point in enumerate(points)]


def _scalar_values():
    return [_scalar_value('P', f'{_MAGNETIC}_eddy_loss'), _scalar_value('W', f'{_MAGNETIC}_energy')]


def _skin_slab_specs():
    """'run': copper everywhere, A = 1e-6 T m held on the first 10 um strip, insulation x_hi, symmetry y faces."""
    points, probes = _probes('slab')
    return {_RUN: _ac_fem_model(
        'Self-test: skin-depth slab on triangles (magnetic_fields_ac)',
        [FeatureSpec('drive', 'fixed_potential', ['drive_strip'], {'potential': _DRIVE_POTENTIAL}),
         FeatureSpec('wall', 'magnetic_insulation', ['x_hi']), _mirror_y(), *probes],
        [MaterialSpec('copper', properties={'sigma_dc': _COPPER}, selection=['slab'])],
        [_band_rectangle('slab', 0.0, _LENGTH), _band_rectangle('drive_strip', 0.0, _DRIVE_STRIP), *points],
        _SKIN_FREQUENCY, _scalar_values())}


def _skin_annulus_specs():
    """'run': axisymmetric, psi held on the annulus, copper outside it to x_hi (insulation), air inside, symmetry y."""
    points, probes = _probes('annulus')
    return {_RUN: _ac_fem_model(
        'Self-test: skin-depth annulus on triangles (axisymmetric magnetic_fields_ac)',
        [FeatureSpec('drive', 'fixed_potential', ['ring'], {'potential': _PSI}),
         FeatureSpec('wall', 'magnetic_insulation', ['x_hi']), _mirror_y(), *probes],
        [MaterialSpec('copper', properties={'sigma_dc': _COPPER}, selection=['shell'])],
        [_band_rectangle('ring', *_ANNULUS), _band_rectangle('shell', _ANNULUS[1], _LENGTH), *points],
        _SKIN_FREQUENCY, _scalar_values(), axisymmetric=True)}


def _solid_strip_specs():
    """'run': solid copper strip on the band, current 1 A at 30 deg, insulation x faces (default), symmetry y."""
    return {_RUN: _ac_fem_model(
        'Self-test: current-driven solid strip on triangles (magnetic_fields_ac)',
        [_mirror_y(),
         FeatureSpec('bar', 'coil', ['band'], {'conductor': 'solid', 'drive': 'current', 'current': _STRIP_CURRENT,
                                               'phase': _STRIP_PHASE})],
        [MaterialSpec('copper', properties={'sigma_dc': _COPPER}, selection=['band'])],
        [_band_rectangle('band', *_BAND)], _STRIP_FREQUENCY, [_scalar_value('P', f'{_MAGNETIC}_eddy_loss')])}


# ---- continuous solutions ----
def _slab_solution(positions):
    """|A| at positions, loss and energy per m of depth of the held-driven slab: A = A0 sinh(k (L - x)) / sinh(k S),
    k = (1 + j) / delta, S = L - h."""
    delta = _skin_depth(_SKIN_FREQUENCY)
    omega = 2.0 * math.pi * _SKIN_FREQUENCY
    span = _LENGTH - _DRIVE_STRIP
    k = (1.0 + 1.0j) / delta
    potential = _DRIVE_POTENTIAL * np.sinh(k * (_LENGTH - np.asarray(positions))) / np.sinh(k * span)
    ratio = 2.0 * span / delta
    sinh_squared = 0.5 * (math.cosh(ratio) - math.cos(ratio))   # |sinh(k S)|^2
    loss = (_WIDTH * 0.5 * _COPPER * omega ** 2 * _DRIVE_POTENTIAL ** 2 / sinh_squared
            * 0.25 * delta * (math.sinh(ratio) - math.sin(ratio)))
    energy = (_WIDTH / (4.0 * MU0) * _DRIVE_POTENTIAL ** 2 * (2.0 / delta ** 2) / sinh_squared
              * 0.25 * delta * (math.sinh(ratio) + math.sin(ratio)))
    return np.abs(potential), loss, energy


def _annulus_solution(positions):
    """|A_phi| at positions, loss and energy (whole rings) of the axisymmetric case: copper A = c1 I1(k r) + c2 K1(k r)
    with A(r_h) = psi / r_h, A(R) = 0; the air core B_z = 2 psi / r_a^2 uniform."""
    from scipy.special import iv, kv
    inner, outer = _ANNULUS
    omega = 2.0 * math.pi * _SKIN_FREQUENCY
    k = (1.0 + 1.0j) / _skin_depth(_SKIN_FREQUENCY)
    matrix = np.array([[iv(1, k * outer), kv(1, k * outer)], [iv(1, k * _LENGTH), kv(1, k * _LENGTH)]])
    first, second = np.linalg.solve(matrix, np.array([_PSI / outer, 0.0], dtype=np.complex128))

    def potential(r):
        return first * iv(1, k * r) + second * kv(1, k * r)

    def flux_z(r):   # (1 / r) d(r A) / dr
        return k * (first * iv(0, k * r) - second * kv(0, k * r))

    nodes, weights = np.polynomial.legendre.leggauss(5)
    edges = np.linspace(outer, _LENGTH, _GAUSS_INTERVALS + 1)
    half = 0.5 * np.diff(edges)
    radii = (edges[:-1, None] + half[:, None] * (nodes[None, :] + 1.0)).ravel()
    ring_weights = (half[:, None] * weights[None, :]).ravel() * 2.0 * math.pi * radii * _WIDTH
    loss = float(np.sum(ring_weights * 0.5 * _COPPER * omega ** 2 * np.abs(potential(radii)) ** 2))
    core_flux = 2.0 * _PSI / inner ** 2
    energy = (float(np.sum(ring_weights * np.abs(flux_z(radii)) ** 2)) / (4.0 * MU0)
              + core_flux ** 2 / (4.0 * MU0) * math.pi * inner ** 2 * _WIDTH)
    return np.abs(potential(np.asarray(positions))), loss, energy


# ---- checks ----
def _probe_values(results, count):
    return np.array([last_value(results, _MAGNETIC, f'probe{index}') for index in range(count)])


def _make_field_check(kind, solution):
    """check of a held-driven skin case: |A| at the probes (relative to the largest), eddy_loss and energy (x 4: the
    symmetry y faces are model mirror planes, one image each)."""
    def check(results_by_name):
        results = results_by_name[_RUN]
        expected_potential, expected_loss, expected_energy = solution(_PROBE_X[kind])
        expected_loss, expected_energy = _Y_MIRROR_FACTOR * expected_loss, _Y_MIRROR_FACTOR * expected_energy
        measured = _probe_values(results, len(_PROBE_X[kind]))
        loss, energy = _derived_value(results, 'P'), _derived_value(results, 'W')
        errors = {'A_probes': float(np.max(np.abs(measured - expected_potential)) / np.max(expected_potential)),
                  'eddy_loss': abs(loss / expected_loss - 1.0), 'energy': abs(energy / expected_energy - 1.0)}
        return scaled_worst_result(errors, dict.fromkeys(errors, _FIELD_TOLERANCE),
                                   A_measured=measured.tolist(), A_expected=expected_potential.tolist(),
                                   loss=loss, loss_expected=expected_loss, energy=energy,
                                   energy_expected=expected_energy)
    return check


def _check_solid_strip(results_by_name):
    """R, L and the loss against the fine finite-volume strip; the circuit row and the Poynting identity (eddy_loss =
    Re(V I*) / 2) to _IDENTITY_TOLERANCE. The strip reaches both y mirror planes and joins its images in parallel: the
    reported current is 4 I at the same v, so R and L are 1 / 4 of the drawn slice's and the loss x 4."""
    results = results_by_name[_RUN]
    reference = _strip_solution(np.linspace(0.0, _LENGTH, _REFERENCE_CELLS + 1))
    prescribed = _Y_MIRROR_FACTOR * _STRIP_CURRENT * np.exp(1j * math.radians(_STRIP_PHASE))   # the unfolded strip
    impedance = reference['v'] / prescribed
    omega = 2.0 * math.pi * _STRIP_FREQUENCY
    expected = {'resistance': impedance.real, 'inductance': impedance.imag / omega,
                'loss': _Y_MIRROR_FACTOR * reference['loss']}
    row = results.result(_MAGNETIC, 'bar')
    current = complex(row['current_re'], row['current_im'])
    loss = _derived_value(results, 'P')
    measured = {'resistance': float(row['resistance']), 'inductance': float(row['inductance']), 'loss': loss}
    errors = {name: abs(measured[name] / expected[name] - 1.0) for name in expected}
    errors['current_row'] = abs(current - prescribed) / abs(prescribed)
    errors['poynting'] = abs(loss / float(row['power']) - 1.0)
    tolerances = {name: _IDENTITY_TOLERANCE if name in ('current_row', 'poynting') else _REFERENCE_TOLERANCE
                  for name in errors}
    return scaled_worst_result(errors, tolerances, measured=measured, expected=expected,
                               dc_resistance_ohm_per_m=1.0 / (_COPPER * (_BAND[1] - _BAND[0])
                                                              * _Y_MIRROR_FACTOR * _WIDTH))


# ---- external circuit (solid and stranded conductors) ----
_CIRCUIT_SOURCE = 1e-3                  # V/m AC amplitude (planar circuit values per m of length)
_CIRCUIT_SERIES = 2e-4                  # Ohm/m
_CIRCUIT_NETLIST = f'V1 in 0 AC {_CIRCUIT_SOURCE:g}\nR1 in a {_CIRCUIT_SERIES:g}\nX1 a 0 bar'
# solved at twice the frequency the capacitor is tuned at
_TUNED_NETLIST = (f'V1 in 0 AC {_CIRCUIT_SOURCE:g}\nR1 in b {_CIRCUIT_SERIES:g}\n'
                  f'C1 b a TUNED_AT={_STRIP_FREQUENCY!r} COIL=X1\nX1 a 0 bar')
_TUNED_RUN = 'solid_tuned'
_CIRCUIT_TOLERANCE = 1e-8               # linear field: the circuit Schur complement is exact (float64 round-off only)
_CIRCUIT_TURNS = 5


def _circuit_specs():
    """Per conductor ('solid', 'stranded'): the strip current-driven (the reference impedance) and in the netlist; the
    solid one with a tuned capacitor."""
    specs = {}
    for conductor, drive in (('solid', 'current'), ('solid', 'circuit'), ('solid', 'tuned'), ('stranded', 'current'),
                             ('stranded', 'circuit')):
        features = [_mirror_y(),
                    FeatureSpec('bar', 'coil', ['band'], {'conductor': conductor, 'current': _STRIP_CURRENT,
                                                          'drive': 'current' if drive == 'current' else 'circuit',
                                                          'turns': _CIRCUIT_TURNS})]
        if drive != 'current':
            features.append(FeatureSpec('circuit', 'external_circuit', [],
                                        {'netlist': _TUNED_NETLIST if drive == 'tuned' else _CIRCUIT_NETLIST}))
        specs[f'{conductor}_{drive}'] = _ac_fem_model(
            f'Self-test: {conductor} strip, {drive} drive (magnetic_fields_ac triangles)', features,
            [MaterialSpec('copper', properties={'sigma_dc': _COPPER}, selection=['band'])],
            [_band_rectangle('band', *_BAND)], (2.0 if drive == 'tuned' else 1.0) * _STRIP_FREQUENCY)
    return specs


def _check_circuit(results_by_name):
    """Z = V / I of the current-driven strip; the netlist current V1 / (R1 + Z), the coil's reported current against
    the X1 current and KVL (all unfolded over the y mirror planes, as the coil reports them). Tuned run: the capacitor
    that the circuit holds at 2 f (I / (2 omega V)) is 1 / (omega^2 L) of the current-driven strip at f."""
    errors, tolerances, measured = {}, {}, {}
    for conductor in ('solid', 'stranded'):
        reference = results_by_name[f'{conductor}_current'].result(_MAGNETIC, 'bar')
        impedance = (complex(reference['voltage_re'], reference['voltage_im'])
                     / complex(reference['current_re'], reference['current_im']))
        expected = _CIRCUIT_SOURCE / (_CIRCUIT_SERIES + impedance)
        results = results_by_name[f'{conductor}_circuit']
        rows = {row[0]: row for row in results.result(_MAGNETIC, 'circuit')['rows']}
        current = complex(float(rows['X1'][4]), float(rows['X1'][5]))
        coil = results.result(_MAGNETIC, 'bar')
        coil_current = complex(coil['current_re'], coil['current_im'])
        voltage = complex(float(rows['X1'][2]), float(rows['X1'][3]))
        coil_voltage = complex(coil['voltage_re'], coil['voltage_im'])
        errors[f'{conductor}_current'] = abs(current - expected) / abs(expected)
        errors[f'{conductor}_coil_current'] = abs(coil_current - current) / abs(current)
        errors[f'{conductor}_coil_voltage'] = abs(coil_voltage - voltage) / abs(voltage)
        errors[f'{conductor}_kvl'] = abs(_CIRCUIT_SERIES * current + voltage - _CIRCUIT_SOURCE) / _CIRCUIT_SOURCE
        measured[conductor] = [current.real, current.imag]
    reference = results_by_name['solid_current'].result(_MAGNETIC, 'bar')
    omega = 2.0 * math.pi * _STRIP_FREQUENCY
    row = next(row for row in results_by_name[_TUNED_RUN].result(_MAGNETIC, 'circuit')['rows'] if row[0] == 'C1')
    held = complex(float(row[4]), float(row[5])) / (2j * omega * complex(float(row[2]), float(row[3])))
    errors['tuned_capacitance'] = abs(held * omega ** 2 * float(reference['inductance']) - 1.0)
    measured['tuned_capacitance'] = held.real
    tolerances = {name: _CIRCUIT_TOLERANCE for name in errors}
    return scaled_worst_result(errors, tolerances, measured=measured)


# ---- displacement current: lossy-dielectric (ferrite) slab ----
# The ferrite of selftests_ac (gamma ~ (1301 + 6069j) 1/m; 10 um elements: |gamma| h ~ 0.06). Without the displacement
# current gamma would be (1 + j) 2810 1/m: the run is far from that solution.
_DIELECTRIC_TOLERANCES = {'quadratic': _FIELD_TOLERANCE, 'linear': 5e-3}   # relative: P2 / P1 discretisation error
_DISPLACEMENT_SETTINGS = {'displacement_current': True}


def _ferrite(selection):
    return MaterialSpec('ferrite', properties={'sigma_dc': _FERRITE_SIGMA, 'eps_dc': _FERRITE_EPS,
                                               'mu_dc': _FERRITE_MU}, selection=[selection])


def _dielectric_values():
    return [*_scalar_values(), _scalar_value('We', f'{_MAGNETIC}_electric_energy')]


def _dielectric_specs():
    """'quadratic' / 'linear': the held-driven slab of _skin_slab_specs filled with the ferrite, displacement_current
    on; 'strip': a current-driven solid ferrite strip on the band in air (P2)."""
    points, probes = _probes('slab')
    specs = {order: _ac_fem_model(
        f'Self-test: lossy-dielectric slab on triangles ({order}, magnetic_fields_ac displacement_current)',
        [FeatureSpec('drive', 'fixed_potential', ['drive_strip'], {'potential': _DRIVE_POTENTIAL}),
         FeatureSpec('wall', 'magnetic_insulation', ['x_hi']), _mirror_y(), *probes],
        [_ferrite('slab')], [_band_rectangle('slab', 0.0, _LENGTH), _band_rectangle('drive_strip', 0.0, _DRIVE_STRIP),
                             *points],
        _DIELECTRIC_FREQUENCY, _dielectric_values(),
        extra_settings={**_DISPLACEMENT_SETTINGS, 'discretization': order}) for order in _DIELECTRIC_TOLERANCES}
    specs['strip'] = _ac_fem_model(
        'Self-test: current-driven lossy-dielectric strip on triangles (magnetic_fields_ac displacement_current)',
        [_mirror_y(),
         FeatureSpec('bar', 'coil', ['band'], {'conductor': 'solid', 'drive': 'current', 'current': _STRIP_CURRENT,
                                               'phase': _STRIP_PHASE})],
        [_ferrite('band')], [_band_rectangle('band', *_BAND)], _DIELECTRIC_FREQUENCY, _dielectric_values(),
        extra_settings=_DISPLACEMENT_SETTINGS)
    return specs


def _dielectric_solution(positions):
    """|A| at positions, loss, magnetic and electric energy per m of depth (window height) of the held-driven slab:
    A = A0 sinh(gamma (L - x)) / sinh(gamma S), S = L - h, gamma = a + j b; with y = L - x,
    |sinh(gamma y)|^2 = (cosh 2ay - cos 2by) / 2 and |cosh(gamma y)|^2 = (cosh 2ay + cos 2by) / 2 integrate in closed
    form; q = sigma omega^2 |A|^2 / 2, w_e = eps omega^2 |A|^2 / 4,
    w_m = |gamma|^2 |A0 cosh(gamma y) / sinh(gamma S)|^2 / (4 mu)."""
    omega = 2.0 * math.pi * _DIELECTRIC_FREQUENCY
    permittivity = EPS0 * _FERRITE_EPS
    permeability = MU0 * _FERRITE_MU
    gamma = np.sqrt(1j * omega * permeability * (_FERRITE_SIGMA + 1j * omega * permittivity))
    a, b = gamma.real, gamma.imag
    span = _LENGTH - _DRIVE_STRIP
    potential = _DRIVE_POTENTIAL * np.sinh(gamma * (_LENGTH - np.asarray(positions))) / np.sinh(gamma * span)
    sinh_squared = 0.5 * (math.cosh(2.0 * a * span) - math.cos(2.0 * b * span))   # |sinh(gamma S)|^2
    hyperbolic, trigonometric = math.sinh(2.0 * a * span) / (2.0 * a), math.sin(2.0 * b * span) / (2.0 * b)
    sinh_integral = 0.5 * (hyperbolic - trigonometric)
    cosh_integral = 0.5 * (hyperbolic + trigonometric)
    scale = _WIDTH * _DRIVE_POTENTIAL ** 2 / sinh_squared
    loss = scale * 0.5 * _FERRITE_SIGMA * omega ** 2 * sinh_integral
    electric = scale * 0.25 * permittivity * omega ** 2 * sinh_integral
    magnetic = scale * abs(gamma) ** 2 / (4.0 * permeability) * cosh_integral
    return np.abs(potential), loss, magnetic, electric, gamma


def _check_dielectric(results_by_name):
    """Per order: |A| at the probes (relative to the largest), eddy_loss, energy and electric_energy against
    _dielectric_solution (x 4: the y mirror images). Strip: the complex Poynting identity of the solid row, V I* / 2 =
    eddy_loss + 2 j omega (energy - electric_energy) (the strip and its images: current x 4), relative to |V I*| / 2."""
    expected_potential, loss, magnetic, electric, gamma = _dielectric_solution(_PROBE_X['slab'])
    expected = {'eddy_loss': ('P', _Y_MIRROR_FACTOR * loss), 'energy': ('W', _Y_MIRROR_FACTOR * magnetic),
                'electric_energy': ('We', _Y_MIRROR_FACTOR * electric)}
    checks = SubChecks()
    for order, tolerance in _DIELECTRIC_TOLERANCES.items():
        results = results_by_name[order]
        measured = _probe_values(results, len(_PROBE_X['slab']))
        checks.add_error(f'{order}_A_probes',
                         float(np.max(np.abs(measured - expected_potential)) / np.max(expected_potential)), tolerance,
                         measured=measured.tolist(), expected=expected_potential.tolist())
        for name, (value, reference) in expected.items():
            checks.add_relative(f'{order}_{name}', _derived_value(results, value), reference, tolerance)
    results = results_by_name['strip']
    row = results.result(_MAGNETIC, 'bar')
    voltage = complex(row['voltage_re'], row['voltage_im'])
    power = 0.5 * voltage * complex(row['current_re'], row['current_im']).conjugate()
    omega = 2.0 * math.pi * _DIELECTRIC_FREQUENCY
    balance = complex(_derived_value(results, 'P'),
                      2.0 * omega * (_derived_value(results, 'W') - _derived_value(results, 'We')))
    checks.add_error('strip_complex_poynting', abs(power - balance) / abs(power), _IDENTITY_TOLERANCE,
                     measured=[power.real, power.imag], expected=[balance.real, balance.imag])
    return checks.result(gamma_per_m=[float(gamma.real), float(gamma.imag)])


# ---- magnetic loss (mu_dc_loss): mu = mu_dc - j mu_dc_loss, nu = 1 / (mu0 mu) ----
# 'core': a non-conducting lossy strip across the width of a square air window in a held uniform B_y (external_field):
# normal B is continuous and H_x = 0, so B = B0 everywhere, exact on any mesh; energy = (1/4) B0^2 (Re(nu) A_core +
# A_air / mu0), magnetic_loss = (omega / 2) Im(nu) B0^2 A_core = (omega / 2) mu0 mu'' |H|^2 A_core, eddy_loss 0.
# 'slab': the held-driven slab of magnet_ac_fem_skin_slab filled with a conductor of complex mu: gamma^2 = j omega sigma
# mu0 (mu' - j mu''), A = A0 sinh(gamma (L - x)) / sinh(gamma S); the frequency puts |gamma| at the copper slab's
# 1.43e4 1/m (|gamma| h = 0.14, its P2 error), and magnetic_loss / eddy_loss ~ mu'' / |mu| ~ 0.45.
_LOSS_PERMEABILITY = (100.0, 30.0)      # mu_dc, mu_dc_loss of the core (float32-exact)
_LOSS_CORE_SIZE = 0.4e-3                # m, square window
_LOSS_CORE_ELEMENT = 1e-4               # m: the strip edges on element edges
_LOSS_CORE_BAND = (0.1e-3, 0.3e-3)      # m, y range of the core strip
_LOSS_FIELD = 0.1                       # T, held B_y (peak, phase 0)
_LOSS_SLAB_PERMEABILITY = (2.0, 1.0)    # mu_dc, mu_dc_loss of the conducting slab (sigma_dc copper)
_LOSS_FREQUENCY = 2e5                   # Hz (both runs): |gamma| ~ 1.43e4 1/m in the slab
_LOSS_CORE_TOLERANCE = 1e-8             # uniform field: exact, float64 host solve and sums
_LOSS_SLAB_TOLERANCE = _FIELD_TOLERANCE   # P2 discretisation error at |gamma| h = 0.14 (the skin slab's)


def _loss_values():
    return [*_scalar_values(), _scalar_value('Pm', f'{_MAGNETIC}_magnetic_loss')]


def _complex_reluctivity(permeability):
    """nu = 1 / (mu0 (mu' - j mu'')) of a (mu_dc, mu_dc_loss) pair."""
    real, loss = permeability
    return 1.0 / (MU0 * complex(real, -loss))


def _magnetic_loss_specs():
    """'core': the lossy strip in the held uniform field; 'slab': the held-driven slab of complex mu (P2 both)."""
    lo, hi = _LOSS_CORE_BAND
    core = ModelSpec(
        title='Self-test: lossy non-conducting core in a held uniform field (magnetic_fields_ac mu_dc_loss)',
        domain=DomainSpec(size_x=_LOSS_CORE_SIZE, size_y=_LOSS_CORE_SIZE),
        geometry=[GeometrySpec('core', 'rectangle', {'x0': 0.0, 'y0': lo, 'x1': _LOSS_CORE_SIZE, 'y1': hi})],
        materials=[MaterialSpec('lossy_core', properties=dict(zip(('mu_dc', 'mu_dc_loss'), _LOSS_PERMEABILITY)),
                                selection=['core'])],
        physics=[PhysicsSpec(_MAGNETIC, MAGNETIC_AC_TYPE_NAME,
                             settings={'frequency': _LOSS_FREQUENCY, 'discretization': 'quadratic'},
                             features=[FeatureSpec('applied', 'external_field', ['all'],
                                                   {'B_x': 0.0, 'B_y': _LOSS_FIELD})])],
        meshes=[MeshSpec(name='triangles', kind=TRIANGLE_MESH, mode='uniform', dx=_LOSS_CORE_ELEMENT)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'), study=StudySpec(type=STATIONARY_STUDY),
        derived_values=_loss_values())
    points, probes = _probes('slab')
    properties = {'sigma_dc': _COPPER, **dict(zip(('mu_dc', 'mu_dc_loss'), _LOSS_SLAB_PERMEABILITY))}
    slab = _ac_fem_model(
        'Self-test: skin-depth slab of complex permeability on triangles (magnetic_fields_ac mu_dc_loss)',
        [FeatureSpec('drive', 'fixed_potential', ['drive_strip'], {'potential': _DRIVE_POTENTIAL}),
         FeatureSpec('wall', 'magnetic_insulation', ['x_hi']), _mirror_y(), *probes],
        [MaterialSpec('lossy_metal', properties=properties, selection=['slab'])],
        [_band_rectangle('slab', 0.0, _LENGTH), _band_rectangle('drive_strip', 0.0, _DRIVE_STRIP), *points],
        _LOSS_FREQUENCY, _loss_values())
    return {'core': core, 'slab': slab}


def _loss_core_solution():
    """(energy, magnetic_loss) per m of depth of the core run."""
    nu = _complex_reluctivity(_LOSS_PERMEABILITY)
    omega = 2.0 * math.pi * _LOSS_FREQUENCY
    core_area = _LOSS_CORE_SIZE * (_LOSS_CORE_BAND[1] - _LOSS_CORE_BAND[0])
    air_area = _LOSS_CORE_SIZE ** 2 - core_area
    energy = 0.25 * _LOSS_FIELD ** 2 * (nu.real * core_area + air_area / MU0)
    return energy, 0.5 * omega * nu.imag * _LOSS_FIELD ** 2 * core_area


def _loss_slab_solution(positions):
    """|A| at positions, eddy_loss, energy and magnetic_loss per m of depth (window height) of the slab run: A = A0
    sinh(gamma y) / sinh(gamma S), y = L - x, S = L - h, gamma = a + j b; q_eddy = sigma omega^2 |A|^2 / 2, |B|^2 =
    |gamma|^2 |A0 cosh(gamma y) / sinh(gamma S)|^2, w_m = Re(nu) |B|^2 / 4, q_m = omega Im(nu) |B|^2 / 2 (the
    integrals of |sinh|^2 and |cosh|^2 in closed form as in _dielectric_solution)."""
    omega = 2.0 * math.pi * _LOSS_FREQUENCY
    nu = _complex_reluctivity(_LOSS_SLAB_PERMEABILITY)
    gamma = np.sqrt(1j * omega * _COPPER / nu)   # principal root: a, b > 0
    a, b = gamma.real, gamma.imag
    span = _LENGTH - _DRIVE_STRIP
    potential = _DRIVE_POTENTIAL * np.sinh(gamma * (_LENGTH - np.asarray(positions))) / np.sinh(gamma * span)
    sinh_squared = 0.5 * (math.cosh(2.0 * a * span) - math.cos(2.0 * b * span))   # |sinh(gamma S)|^2
    hyperbolic, trigonometric = math.sinh(2.0 * a * span) / (2.0 * a), math.sin(2.0 * b * span) / (2.0 * b)
    scale = _WIDTH * _DRIVE_POTENTIAL ** 2 / sinh_squared
    eddy = scale * 0.5 * _COPPER * omega ** 2 * 0.5 * (hyperbolic - trigonometric)
    flux = scale * abs(gamma) ** 2 * 0.5 * (hyperbolic + trigonometric)   # int |B|^2 dA
    return np.abs(potential), eddy, 0.25 * nu.real * flux, 0.5 * omega * nu.imag * flux, gamma


def _check_magnetic_loss(results_by_name):
    """core: energy and magnetic_loss against the uniform-field closed forms, eddy_loss 0 (/ magnetic_loss); slab:
    |A| at the probes (relative to the largest), eddy_loss, energy and magnetic_loss against _loss_slab_solution (x 4:
    the y mirror images)."""
    checks = SubChecks()
    core = results_by_name['core']
    energy, loss = _loss_core_solution()
    checks.add_relative('core_energy', _derived_value(core, 'W'), energy, _LOSS_CORE_TOLERANCE)
    checks.add_relative('core_magnetic_loss', _derived_value(core, 'Pm'), loss, _LOSS_CORE_TOLERANCE)
    checks.add_error('core_eddy_loss', abs(_derived_value(core, 'P')) / loss, _LOSS_CORE_TOLERANCE,
                     value=_derived_value(core, 'P'))
    slab = results_by_name['slab']
    expected_potential, eddy, magnetic, magnetic_loss, gamma = _loss_slab_solution(_PROBE_X['slab'])
    measured = _probe_values(slab, len(_PROBE_X['slab']))
    checks.add_error('slab_A_probes', float(np.max(np.abs(measured - expected_potential)) / np.max(expected_potential)),
                     _LOSS_SLAB_TOLERANCE, measured=measured.tolist(), expected=expected_potential.tolist())
    for name, value, reference in (('eddy_loss', 'P', eddy), ('energy', 'W', magnetic),
                                   ('magnetic_loss', 'Pm', magnetic_loss)):
        checks.add_relative(f'slab_{name}', _derived_value(slab, value), _Y_MIRROR_FACTOR * reference,
                            _LOSS_SLAB_TOLERANCE)
    return checks.result(gamma_per_m=[float(gamma.real), float(gamma.imag)])


# ---- open space by boundary elements ----
_OPEN_FREQUENCY = 50.0                  # Hz: skin depth 9.3 mm, the bars carry a uniform current to ~1e-7
_OPEN_SIDE = 0.4e-3                     # m, the square copper bars
_OPEN_ELEMENT = 1e-4                    # m
_OPEN_WINDOW = (0.4e-3, 1.0e-3)         # m, the driven bar's window (x_lo a symmetry plane through its centre)
_OPEN_BAR_Y = (0.2e-3, 0.6e-3)          # m, off the window's mid height
_OPEN_VOLTAGE = 0.1                     # V/m
_OPEN_RETURN = 0.25                     # m, return_distance (not 1 m: the logarithm shows)
_OPEN_APPLIED = (0.03, -0.04)           # T, uniform field at infinity
_OPEN_SQUARE_GMD = 0.447049             # self geometric mean distance / side of a uniform square
_OPEN_TOLERANCES = {'resistance': 1e-5, 'inductance': 1e-3, 'induced': 1e-4}   # relative, uncalibrated
_OPEN_ROUND_OFF = 1e-9                  # identities of the solve (float64), uncalibrated


def _bem_exterior_specs():
    """'driven': the right half of a voltage-driven solid square bar on a symmetry plane, whose net current is an
    outcome and returns at _OPEN_RETURN; 'applied': a solid bar of current 0 filling the whole open window in a field at
    infinity."""
    title = 'Self-test: BEM exterior on triangles (magnetic_fields_ac)'
    copper = {'sigma_dc': _COPPER}
    currents = [_scalar_value(f'I_{part}', f'{_MAGNETIC}_exterior_current_{part}') for part in ('re', 'im')]
    side = _OPEN_SIDE
    return {
        'driven': _ac_fem_model(
            title, [FeatureSpec('mirror', 'symmetry', ['x_lo']),
                    FeatureSpec('open', 'bem_exterior', [], {'return_distance': _OPEN_RETURN}),
                    FeatureSpec('bar', 'coil', ['bar'], {'conductor': 'solid', 'drive': 'voltage',
                                                         'voltage': _OPEN_VOLTAGE})],
            [MaterialSpec('copper', properties=copper, selection=['bar'])],
            [GeometrySpec('bar', 'rectangle', {'x0': 0.0, 'y0': _OPEN_BAR_Y[0], 'x1': 0.5 * side,
                                               'y1': _OPEN_BAR_Y[1]})],
            _OPEN_FREQUENCY, [*_scalar_values(), *currents], size=_OPEN_WINDOW, element=_OPEN_ELEMENT),
        'applied': _ac_fem_model(
            title, [FeatureSpec('open', 'bem_exterior', []),
                    FeatureSpec('field', 'external_field', ['all'],
                                {'B_x': _OPEN_APPLIED[0], 'B_y': _OPEN_APPLIED[1]}),
                    FeatureSpec('bar', 'coil', ['bar'], {'conductor': 'solid', 'current': 0.0})],
            [MaterialSpec('copper', properties=copper, selection=['bar'])],
            [GeometrySpec('bar', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': side, 'y1': side})],
            _OPEN_FREQUENCY, [*_scalar_values(), *currents], size=(side, side), element=_OPEN_ELEMENT)}


def _check_bem_exterior(results_by_name):
    """driven: R = 1 / (sigma s^2) and L = mu0 / (2 pi) ln(R_return / GMD) of the whole bar, the exterior's net current
    = the coil current, V I* / 2 = eddy_loss + 2 j omega energy (the energy outside included); applied: eddy_loss =
    sigma omega^2 B0^2 s^4 / 24 (B uniform, zero net current), exterior current 0 (/ the half bar's eddy current
    sigma omega B0 s^3 / 8)."""
    checks = SubChecks()
    omega = 2.0 * math.pi * _OPEN_FREQUENCY
    driven = results_by_name['driven']
    row = driven.result(_MAGNETIC, 'bar')
    checks.add_relative('resistance', row['resistance'], 1.0 / (_COPPER * _OPEN_SIDE ** 2),
                        _OPEN_TOLERANCES['resistance'])
    checks.add_relative('inductance', row['inductance'],
                        MU0 / (2.0 * math.pi) * math.log(_OPEN_RETURN / (_OPEN_SQUARE_GMD * _OPEN_SIDE)),
                        _OPEN_TOLERANCES['inductance'])
    current = complex(row['current_re'], row['current_im'])
    voltage = complex(row['voltage_re'], row['voltage_im'])
    outside = complex(_derived_value(driven, 'I_re'), _derived_value(driven, 'I_im'))
    checks.add_error('net_current', abs(outside - current) / abs(current), _OPEN_ROUND_OFF)
    power = 0.5 * voltage * current.conjugate()
    checks.add_relative('active_power', _derived_value(driven, 'P'), power.real, _OPEN_ROUND_OFF)
    checks.add_relative('reactive_power', 2.0 * omega * _derived_value(driven, 'W'), power.imag, 1e2 * _OPEN_ROUND_OFF)
    applied = results_by_name['applied']
    field = math.hypot(*_OPEN_APPLIED)
    checks.add_relative('induced_loss', _derived_value(applied, 'P'),
                        _COPPER * (omega * field * _OPEN_SIDE ** 2) ** 2 / 24.0, _OPEN_TOLERANCES['induced'])
    outside = complex(_derived_value(applied, 'I_re'), _derived_value(applied, 'I_im'))
    checks.add_error('zero_net_current', abs(outside) / (_COPPER * omega * field * _OPEN_SIDE ** 3 / 8.0),
                     1e3 * _OPEN_ROUND_OFF)
    return checks.result()


# ---- open space by boundary elements, axisymmetric ----
_BALL_RADIUS = 0.25e-3                  # m
_BALL_WINDOW = 0.35e-3                  # m, r and z size of the window (z = 0 the symmetry plane)
_BALL_ELEMENT = 5e-5                    # m
_BALL_MU, _BALL_SIGMA = 5.0, 1e7        # 1, S/m
_BALL_FREQUENCY = 3e5                   # Hz: skin depth 0.13 mm = half the radius
_BALL_FIELD = 0.01                      # T, axial, at infinity
_BALL_POINTS = ((0.1e-3, 0.1e-3), (0.05e-3, 0.15e-3), (0.3e-3, 0.1e-3))   # m (r, z): two inside, one outside
_BALL_RING = (0.3e-3, 0.0, 0.35e-3, 0.1e-3)   # m: x0, y0, x1, y1 of the driven copper ring, on the face x_hi
_BALL_VOLTAGE = 0.01                    # V around the ring
_BALL_TOLERANCE = 1e-2                  # relative: P2 at ~3 elements per skin depth, P1 traces; uncalibrated


def _ring_exterior_specs():
    """The upper half of a conducting, permeable sphere on the axis and the symmetry plane z = 0, open beyond x_hi and
    y_hi: 'field' in a uniform axial field at infinity, |A| probes; 'ring' beside a voltage-driven solid copper ring on
    the face x_hi."""
    title = 'Self-test: axisymmetric BEM exterior on triangles (magnetic_fields_ac)'
    shared = [FeatureSpec('mirror', 'symmetry', ['y_lo']), FeatureSpec('open', 'bem_exterior', [])]
    ball = MaterialSpec('metal', properties={'mu_dc': _BALL_MU, 'sigma_dc': _BALL_SIGMA}, selection=['ball'])
    sphere = GeometrySpec('ball', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': _BALL_RADIUS})
    points = [GeometrySpec(f'p{index}', 'point', {'x': x, 'y': y}) for index, (x, y) in enumerate(_BALL_POINTS)]
    layout = {'axisymmetric': True, 'size': (_BALL_WINDOW, _BALL_WINDOW), 'element': _BALL_ELEMENT}
    return {
        'field': _ac_fem_model(
            title, [*shared, FeatureSpec('field', 'external_field', ['all'], {'B_x': 0.0, 'B_y': _BALL_FIELD}),
                    *(FeatureSpec(f'probe{index}', 'probe', [point.name]) for index, point in enumerate(points))],
            [ball], [sphere, *points], _BALL_FREQUENCY, _scalar_values(), **layout),
        'ring': _ac_fem_model(
            title, [*shared, FeatureSpec('ring', 'coil', ['ring'], {'conductor': 'solid', 'drive': 'voltage',
                                                                    'voltage': _BALL_VOLTAGE})],
            [ball, MaterialSpec('copper', properties={'sigma_dc': _COPPER}, selection=['ring'])],
            [sphere, GeometrySpec('ring', 'rectangle', dict(zip(('x0', 'y0', 'x1', 'y1'), _BALL_RING)))],
            _BALL_FREQUENCY, _scalar_values(), **layout)}


def _ball_solution():
    """(|A_phi| at _BALL_POINTS, loss of the whole sphere) in B0 at infinity. A_phi = sin(theta) u(R): C j1(k R) inside,
    k^2 = -j omega sigma mu, B0 R / 2 + D / R^2 outside; u and (1 / mu) d(R u)/dR continuous at a, (x j1)' = sin x -
    j1. D is the dipole m = 4 pi D / mu0, which takes the power -(omega / 2) B0 Im(m) from the field (low frequency: pi
    sigma omega^2 B0^2 a^5 / 15 at mu_r = 1)."""
    omega, a = 2.0 * math.pi * _BALL_FREQUENCY, _BALL_RADIUS
    k = np.sqrt(-1j * omega * _BALL_SIGMA * MU0 * _BALL_MU)

    def bessel(z):   # j1
        return np.sin(z) / z ** 2 - np.cos(z) / z
    edge = bessel(k * a)
    inside = 1.5 * _BALL_FIELD * a / (edge + (np.sin(k * a) - edge) / _BALL_MU)
    dipole = a ** 2 * (inside * edge - 0.5 * _BALL_FIELD * a)
    r, z = np.array(_BALL_POINTS).T
    distance = np.hypot(r, z)
    radial = np.where(distance < a, inside * bessel(k * distance),
                      0.5 * _BALL_FIELD * distance + dipole / distance ** 2)
    return np.abs(radial * r / distance), -0.5 * omega * _BALL_FIELD * (4.0 * math.pi * dipole / MU0).imag


def _check_ring_exterior(results_by_name):
    """field: |A| at the probes (relative to the largest) and eddy_loss against _ball_solution; ring: V I* / 2 =
    eddy_loss + 2 j omega energy, whole rings, the energy outside included."""
    checks = SubChecks()
    field = results_by_name['field']
    potential, loss = _ball_solution()
    measured = _probe_values(field, len(_BALL_POINTS))
    checks.add_error('A_probes', float(np.max(np.abs(measured - potential)) / np.max(potential)), _BALL_TOLERANCE,
                     measured=measured.tolist(), expected=potential.tolist())
    checks.add_relative('eddy_loss', _derived_value(field, 'P'), loss, _BALL_TOLERANCE)
    ring = results_by_name['ring']
    row = ring.result(_MAGNETIC, 'ring')
    power = 0.5 * complex(row['voltage_re'], row['voltage_im']) * complex(row['current_re'], -row['current_im'])
    checks.add_relative('active_power', _derived_value(ring, 'P'), power.real, 10.0 * _OPEN_ROUND_OFF)
    checks.add_relative('reactive_power', 4.0 * math.pi * _BALL_FREQUENCY * _derived_value(ring, 'W'), power.imag,
                        10.0 * _OPEN_ROUND_OFF)
    return checks.result()


# ---- cases ----
_LAYOUT_TEXT = (f'P2 on uniform {_ELEMENT * 1e6:g} um triangles of a {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm window '
                '(symmetry y faces: 1D in x / r), copper sigma_dc 5.8e7 S/m, cpu backend, one host SuperLU solve')

AC_FEM_SELFTEST_CASES = (
    SelfTestCase(
        name='magnet_ac_fem_skin_slab', label='Magnetic fields AC on triangles: skin depth in a copper slab',
        description=(f'magnetic_fields_ac {_LAYOUT_TEXT}: copper fills the window, fixed_potential A = '
                     f'{_DRIVE_POTENTIAL:g} T m on the first {_DRIVE_STRIP * 1e6:g} um strip, insulation x_hi, f = '
                     f'{_SKIN_FREQUENCY:g} Hz (skin depth {_skin_depth(_SKIN_FREQUENCY) * 1e6:.4g} um). Continuous: A '
                     '= A0 sinh(k (L - x)) / sinh(k (L - h)), k = (1 + j) / delta; |A| at three probe nodes, the '
                     'eddy_loss and energy scalars (closed-form integrals, x 4: the y mirror images), relative '
                     f'{_FIELD_TOLERANCE:g} each (P2 discretisation error). error = the largest error '
                     'over its tolerance; tolerance 1.'),
        specs=_skin_slab_specs, check=_make_field_check('slab', _slab_solution)),
    SelfTestCase(
        name='magnet_ac_fem_skin_annulus', label='Magnetic fields AC on triangles: axisymmetric skin depth',
        description=(f'Axisymmetric magnetic_fields_ac {_LAYOUT_TEXT}: psi = {_PSI:g} T m^2 held on the annulus r in '
                     f'[{_ANNULUS[0] * 1e3:g}, {_ANNULUS[1] * 1e3:g}] mm, copper from its outer radius to x_hi '
                     '(insulation), air core inside (uniform B_z = 2 psi / r_a^2). Continuous: A_phi = c1 I1(k r) + '
                     'c2 K1(k r) in the copper (scipy.special, complex argument); |A_phi| at three probe nodes, '
                     'eddy_loss and energy (whole rings, composite Gauss-Legendre, x 4: the y mirror images), relative '
                     f'{_FIELD_TOLERANCE:g} each. Pins the r weights of the mass, the A_phi form and '
                     'the held psi / r. error = the largest error over its tolerance; tolerance 1.'),
        specs=_skin_annulus_specs, check=_make_field_check('annulus', _annulus_solution)),
    SelfTestCase(
        name='magnet_ac_fem_solid_strip', label='Magnetic fields AC on triangles: current-driven solid strip',
        description=(f'magnetic_fields_ac {_LAYOUT_TEXT}: a solid copper conductor (current {_STRIP_CURRENT:g} A at '
                     f'{_STRIP_PHASE:g} deg) on the band x in [{_BAND[0] * 1e3:g}, {_BAND[1] * 1e3:g}] mm, insulation x '
                     f'faces, f = {_STRIP_FREQUENCY:g} Hz (skin depth {_skin_depth(_STRIP_FREQUENCY) * 1e6:.3g} um). '
                     'Resistance, inductance and eddy_loss against the finite-volume bordered system on '
                     f'{_REFERENCE_CELLS} cells (selftests_ac._strip_solution, error ~3e-5), relative '
                     f'{_REFERENCE_TOLERANCE:g}; the strip reaches both y mirror planes and joins its images in '
                     'parallel (current x 4 at the same v: R and L / 4, the loss x 4); the circuit row (result '
                     'current = 4 I) and the Poynting identity '
                     f'(eddy_loss = Re(V I*) / 2, exact for the shared quadrature) to {_IDENTITY_TOLERANCE:g}. error = '
                     'the largest error over its tolerance; tolerance 1.'),
        specs=_solid_strip_specs, check=_check_solid_strip),
    SelfTestCase(
        name='magnet_ac_fem_circuit', label='Magnetic fields AC on triangles: strip in an external circuit',
        description=(f'magnetic_fields_ac {_LAYOUT_TEXT}: the copper strip of magnet_ac_fem_solid_strip as a solid '
                     f'conductor and as a {_CIRCUIT_TURNS}-turn stranded coil at f = {_STRIP_FREQUENCY:g} Hz, each '
                     'current-driven (its impedance Z = V / I, unfolded over the y mirror planes) and with drive '
                     f"circuit in '{'; '.join(_CIRCUIT_NETLIST.splitlines())}' (planar: per m): the X1 current "
                     'against V1 / (R1 + Z), the coil result current and voltage against the X1 row and KVL; the '
                     'solid strip also at twice the frequency with a series capacitor TUNED_AT the first one, its value '
                     'against 1 / (omega^2 L) of the current-driven strip; '
                     f'tolerance {_CIRCUIT_TOLERANCE:g} (linear field: the Schur complement is exact). error = the '
                     'largest error over its tolerance; tolerance 1.'),
        specs=_circuit_specs, check=_check_circuit),
    SelfTestCase(
        name='magnet_ac_fem_displacement_slab',
        label='Magnetic fields AC on triangles: displacement current in a lossy-dielectric slab',
        description=(f'magnetic_fields_ac with displacement_current on uniform {_ELEMENT * 1e6:g} um triangles of a '
                     f'{_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm window (symmetry y faces: 1D in x), cpu backend: a '
                     f'ferrite (sigma_dc {_FERRITE_SIGMA:g} S/m, eps_dc {_FERRITE_EPS:g}, mu_dc {_FERRITE_MU:g}) fills '
                     f'the window, A = {_DRIVE_POTENTIAL:g} T m held on the first {_DRIVE_STRIP * 1e6:g} um strip, '
                     f'insulation x_hi, f = {_DIELECTRIC_FREQUENCY:g} Hz (omega eps / sigma ~ 2.2). Continuous: A = '
                     'A0 sinh(gamma (L - x)) / sinh(gamma (L - h)), gamma^2 = j omega mu (sigma + j omega eps0 eps_r); '
                     '|A| at three probe nodes, eddy_loss, energy and electric_energy (closed-form integrals, x 4: the '
                     'y mirror images), relative '
                     + ', '.join(f'{tolerance:g} ({order})' for order, tolerance in _DIELECTRIC_TOLERANCES.items())
                     + '. A current-driven solid ferrite strip on the band in air (P2): the complex Poynting identity '
                     'V I* / 2 = eddy_loss + 2 j omega (energy - electric_energy) (exact for the shared quadrature) to '
                     f'{_IDENTITY_TOLERANCE:g} of |V I*| / 2. error = the largest error over its tolerance; '
                     'tolerance 1.'),
        specs=_dielectric_specs, check=_check_dielectric),
    SelfTestCase(
        name='magnet_ac_fem_magnetic_loss',
        label='Magnetic fields AC on triangles: magnetic loss of a complex permeability (mu_dc_loss)',
        description=('magnetic_fields_ac (P2 triangles, cpu backend, host SuperLU) with mu = mu_dc - j mu_dc_loss, '
                     f'nu = 1 / (mu0 mu), f = {_LOSS_FREQUENCY:g} Hz, two runs. core: a non-conducting strip (mu_dc '
                     f'{_LOSS_PERMEABILITY[0]:g}, mu_dc_loss {_LOSS_PERMEABILITY[1]:g}) across a '
                     f'{_LOSS_CORE_SIZE * 1e3:g} mm square air window ({_LOSS_CORE_ELEMENT * 1e3:g} mm triangles) in a '
                     f'held external_field B_y = {_LOSS_FIELD:g} T: B uniform everywhere (exact on any mesh), energy '
                     "against (1/4) B0^2 (Re(nu) A_core + A_air / mu0), magnetic_loss against (omega / 2) Im(nu) B0^2 "
                     "A_core = (omega / 2) mu0 mu'' |H|^2 A_core, eddy_loss 0, relative "
                     f'{_LOSS_CORE_TOLERANCE:g}. slab: the magnet_ac_fem_skin_slab layout ({_LAYOUT_TEXT}) filled '
                     f'with sigma_dc {_COPPER:g} S/m, mu_dc {_LOSS_SLAB_PERMEABILITY[0]:g}, mu_dc_loss '
                     f'{_LOSS_SLAB_PERMEABILITY[1]:g}: A = A0 sinh(gamma (L - x)) / sinh(gamma (L - h)), gamma^2 = j '
                     "omega sigma mu0 (mu' - j mu'') (|gamma| h = 0.14, as the copper slab); |A| at three probe nodes, "
                     'eddy_loss, energy (Re(nu)) and magnetic_loss (Im(nu)) against the closed-form integrals (x 4: '
                     f'the y mirror images), relative {_LOSS_SLAB_TOLERANCE:g} (P2 discretisation error). error = '
                     'the largest error over its tolerance; tolerance 1.'),
        specs=_magnetic_loss_specs, check=_check_magnetic_loss),
    SelfTestCase(
        name='magnet_ac_fem_bem_exterior',
        label='Magnetic fields AC on triangles: open space by boundary elements',
        description=(f'bem_exterior on ~30 - 100 P2 triangles per run, f = {_OPEN_FREQUENCY:g} Hz, cpu backend, host '
                     f'SuperLU. Driven: the right half of a {_OPEN_SIDE * 1e3:g} mm square solid copper bar on a '
                     f'symmetry plane at {_OPEN_VOLTAGE:g} V/m, open faces 0.2 - 0.4 mm away: its net current is an '
                     f'outcome of the solve and returns at return_distance {_OPEN_RETURN:g} m, so R = 1 / (sigma s^2) '
                     f"({_OPEN_TOLERANCES['resistance']:g}), L = mu0 / (2 pi) ln(return_distance / (0.447049 s)) "
                     f"({_OPEN_TOLERANCES['inductance']:g}), exterior_current = the coil current and V I* / 2 = "
                     'eddy_loss + 2 j omega energy with the energy outside to round-off. Applied: a solid bar of '
                     f'current 0 filling the whole open window in B0 = {math.hypot(*_OPEN_APPLIED):g} T at infinity: '
                     f"eddy_loss = sigma omega^2 B0^2 s^4 / 24 ({_OPEN_TOLERANCES['induced']:g}) and no net current "
                     'outside. Tolerances uncalibrated.'),
        specs=_bem_exterior_specs, check=_check_bem_exterior),
    SelfTestCase(
        name='magnet_ac_fem_bem_exterior_axisymmetric',
        label='Magnetic fields AC on triangles: open space around a conducting sphere (r, z)',
        description=(f'Axisymmetric bem_exterior on ~100 P2 triangles per run, f = {_BALL_FREQUENCY:g} Hz, cpu '
                     f'backend, host SuperLU: the upper half of a sphere (mu_dc {_BALL_MU:g}, sigma_dc {_BALL_SIGMA:g} '
                     f'S/m, radius {_BALL_RADIUS * 1e3:g} mm = two skin depths) on the symmetry plane, open faces '
                     f'{(_BALL_WINDOW - _BALL_RADIUS) * 1e3:g} mm away. Field: a uniform axial external_field '
                     f'{_BALL_FIELD:g} T at infinity: |A_phi| at two points inside and one outside and eddy_loss '
                     'against the closed form (spherical Bessel function j1 inside, the field and a complex dipole '
                     f'outside), relative {_BALL_TOLERANCE:g}. Ring: a voltage-driven solid copper ring on the open '
                     'cylinder x_hi instead: V I* / 2 = eddy_loss + 2 j omega energy with the energy of all space, to '
                     'round-off (whole rings, mirror image). Tolerances uncalibrated.'),
        specs=_ring_exterior_specs, check=_check_ring_exterior),
)
