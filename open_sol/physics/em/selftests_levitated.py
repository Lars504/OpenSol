"""Self-tests of the levitated bead: CPU checks of the information radiation pattern of physics/em/optical_trap in the
dipole limit (scattered power vs Mie, recoil heating and detection efficiencies vs the closed forms of open_sol.quantum,
the exact beam gradient vs finite differences, the beam's photon flux, forward intensity detection at the focus, the
Epstein damping) and a model run of em_fdfd_sphere levitated_bead (classical columns vs exact Mie coefficients, quantum
columns vs quantum.LevitatedAxis); physics and quantum imports inside the checks only."""
import math

import numpy as np

from ...core.constants import C0, ETA0, HBAR
from ...model.schema import FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, float_list, scaled_worst_result
from ...model.spec import (FeatureSpec, GeometrySpec, MaterialSpec, MeshAxisSpec, MeshSegmentSpec, MeshSpec,
                           ModelSpec, PhysicsSpec, StudySpec)
from .selftests_optical_trap import _exact_scatterer
from .selftests_sphere import _half_disc_domain

_PHYSICS = 'em'
_WAVELENGTH = 1.064e-6
_N_SILICA = 1.45
_DENSITY = 2200.0                    # kg/m^3, fused silica

# ---- dipole limit (no run): a 2 nm silica sphere in vacuum, x = k R = 0.012
_DIPOLE_RADIUS = 2e-9
_DIPOLE_ORDERS = 3                   # a_2 / a_1 ~ x^2 / 10 ~ 1e-5; order 3 is far below round-off
_DIPOLE_TILT = 1e-5                  # rad off +z: plane_wave_coefficients refuses theta = 0 (the pole); O(tilt^2) on the
                                     # closed forms (z-axis ones), O(1e-16 / tilt) Legendre-slope round-off at m = 0
_DIPOLE_FREQUENCIES = (1.5e5, 1.7e5, 4.0e4)   # Hz, any positive values: recoil scales as 1 / Omega
_DETECTION_APERTURES = (0.3, 0.6, 0.9, 1.0)
_EFFICIENCY_FLOOR = 0.01             # efficiencies below it are judged in absolute terms (small-NA z fractions)
_GRADIENT_BEAM = {'numerical_aperture': 0.9, 'fill_factor': 1.0, 'power': 1.0}
_GRADIENT_DEPTH = 2e-6
_GRADIENT_ORDER = 4
_GRADIENT_CENTRE = (0.1e-6, -0.05e-6, 2.05e-6)
_GRADIENT_STEP = _WAVELENGTH / 2000.0   # central differences: error (k h)^2 / 6 = 1.6e-6
_INTERFERENCE_BEAM = {'numerical_aperture': 0.1, 'fill_factor': 1.0, 'power': 0.1}
_INTERFERENCE_NA = 0.08              # inside the beam cone: the transmitted beam is the reference everywhere
_INTERFERENCE_LOWEST = 0.99          # 1 - O(theta^2): polarisation mismatch cos theta and the Gouy term at NA 0.08
_BEAM_NODES = (96, 8)                # (cos theta, phi) nodes of the beam flux integral (smooth, phi-independent)
_GAS = (1e-2, 300.0, 4.81e-26)       # Pa, K, kg (air)
# relative unless noted. scattered_power / beam_flux / sums / epstein: the same truncated series with exact quadrature
# (or the same closed form), round-off only. recoil / efficiency: the dipole closed forms leave out the size
# corrections ~ x^2 ~ 1.4e-4 (electric quadrupole, magnetic dipole). gradient: the central differences' (k h)^2 / 6.
# interference_bound: Cauchy-Schwarz caps forward intensity detection at the phase-sensitive share (round-off only).
_DIPOLE_TOLERANCES = {'scattered_power': 1e-10, 'recoil': 1e-3, 'efficiency': 1e-3, 'sum_rule': 1e-12,
                      'gradient': 1e-5, 'beam_flux': 1e-9, 'interference': 1.0 - _INTERFERENCE_LOWEST,
                      'interference_bound': 1e-9, 'epstein': 1e-12}

# ---- model run: a 50 nm silica bead in vacuum, x = 0.30
_MODEL_RADIUS = 50e-9
_MODEL_CELL = 1e-9                   # 50 radial cells in the bead, 100 to the outer end
_MODEL_OUTER = 0.1e-6
_MODEL_ORDERS = 6                    # a_6 ~ x^12: far below the 1 nm discretisation error
_MODEL_TRAP = {'numerical_aperture': 0.9, 'fill_factor': 1.0, 'immersion_index': 1.0, 'power': 0.2,
               'focus_depths': [2e-6], 'lateral_range': 0.3e-6}
# 1e-3 Pa: gas heating Gamma_gas n_th ~ 1e6 quanta/s (paraxial estimate; still above the recoil). The optimal feedback
# damping is the closed-loop cold-damping optimum (quantum.LevitatedAxis); its rotating-wave closed form would exceed
# Omega_z here (2.9e5 against 1.04e5 Hz)
_MODEL_BEAD = {'bead_density': _DENSITY, 'gas_pressure': 1e-3, 'gas_temperature': 300.0, 'gas_molecular_mass': 28.97,
               'detection_direction': 'backward', 'detection_na': 0.9, 'feedback_damping': [1e3, 1e4]}
# classical columns vs the same feature with exact Mie coefficients: the 1 nm radial discretisation (as the optical
# trap's own model self-test); closed forms on the table's own numbers (stiffness, mass, gas, x_zpf) and the quantum
# columns vs quantum.LevitatedAxis on the same inputs: round-off and the Riccati / Lyapunov solves of the package
_MODEL_TOLERANCES = {'mie': 1e-2, 'closed_form': 1e-12, 'trap_table': 1e-12, 'quantum': 1e-9}


def _dipole_pattern():
    """(scatterer, InformationPattern) of the 2 nm silica sphere at the origin in an x-polarised unit plane wave along
    +z (exact Mie coefficients; tilted by _DIPOLE_TILT in the x-z plane, theta^ = x^ there): the plane wave moves with
    the bead as exp(i k k^ . r), so dp_i = i k k^_i p."""
    from .optical_trap import information_pattern, plane_wave_coefficients
    scatterer = _exact_scatterer(_DIPOLE_RADIUS, _N_SILICA, 1.0, _WAVELENGTH, _DIPOLE_ORDERS, 2.0 * _DIPOLE_RADIUS)
    p, q = plane_wave_coefficients(scatterer.max_order, _DIPOLE_TILT, 0.0, 1.0, 0.0)
    k = 2.0 * math.pi / _WAVELENGTH
    direction = np.array([math.sin(_DIPOLE_TILT), 0.0, math.cos(_DIPOLE_TILT)])
    dp = 1j * k * direction[:, None, None] * p[None]
    dq = 1j * k * direction[:, None, None] * q[None]
    return scatterer, information_pattern(scatterer, _WAVELENGTH, (0.0, 0.0, 0.0), p, q, dp, dq)


def _check_dipole_information(results_by_name):
    """Dipole-limit checks of the information radiation pattern (see the case description)."""
    from ... import quantum
    from .optical_trap import (TrapOptics, beam_coefficients, beam_far_field, beam_gradient_coefficients,
                               direction_grid, epstein_damping, trap_information, trap_spectrum)
    errors, details = {}, {}
    scatterer, pattern = _dipole_pattern()
    k = 2.0 * math.pi / _WAVELENGTH
    photon_energy = HBAR * k * C0
    # scattered power vs C_sca I (B&H 4.61), I = |E0|^2 / (2 eta0)
    weights = 2.0 * np.arange(scatterer.a.size) + 1.0
    cross_section = 2.0 * math.pi / k ** 2 * float(np.sum(weights * (np.abs(scatterer.a) ** 2
                                                                     + np.abs(scatterer.b) ** 2)))
    power = pattern.scattered_rate * photon_energy
    errors['scattered_power'] = abs(power / (cross_section / (2.0 * ETA0)) - 1.0)
    # recoil heating vs N hbar k^2 (1/5, 2/5, 7/5) / (2 m Omega)
    mass = _DENSITY * 4.0 * math.pi * _DIPOLE_RADIUS ** 3 / 3.0
    frequencies = np.asarray(_DIPOLE_FREQUENCIES)
    recoil = HBAR / (2.0 * mass * 2.0 * math.pi * frequencies) * pattern.total
    expected = quantum.dipole_recoil_heating(power, _WAVELENGTH, mass, frequencies)
    errors['recoil'] = float(np.max(np.abs(recoil / expected - 1.0)))
    details['recoil'] = {'pattern': float_list(recoil), 'closed_form': float_list(expected)}
    # efficiencies per side and NA vs the dipole closed form; both sides at NA 1 sum to 1
    efficiency_error, efficiencies = 0.0, {}
    for aperture in _DETECTION_APERTURES:
        for direction in ('forward', 'backward'):
            value = pattern.fractions(direction, aperture)
            reference = quantum.dipole_detection_efficiency(aperture, direction)
            efficiency_error = max(efficiency_error, float(np.max(np.abs(value - reference)
                                                                  / np.maximum(reference, _EFFICIENCY_FLOOR))))
            efficiencies[f'{direction}_{aperture:g}'] = [float_list(value), float_list(reference)]
    errors['efficiency'] = efficiency_error
    details['efficiencies'] = efficiencies
    errors['sum_rule'] = float(np.max(np.abs(pattern.fractions('both', 1.0) - 1.0)))
    # exact beam gradient vs central differences (vacuum objective, off-axis centre)
    optics = TrapOptics(immersion_index=1.0, medium_index=1.0, wavelength=_WAVELENGTH, **_GRADIENT_BEAM)
    centre = np.asarray(_GRADIENT_CENTRE)
    spectrum = trap_spectrum(optics, _GRADIENT_DEPTH, _GRADIENT_ORDER, centre[2] + 2.0 * _GRADIENT_STEP,
                             math.hypot(*centre[:2]) + 2.0 * _GRADIENT_STEP)
    _, _, dp, dq = beam_gradient_coefficients(spectrum, centre)
    exact = np.concatenate((dp, dq), axis=1)
    differences = []
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = _GRADIENT_STEP
        plus, minus = beam_coefficients(spectrum, centre + step), beam_coefficients(spectrum, centre - step)
        differences.append(np.concatenate([(plus[part] - minus[part]) / (2.0 * _GRADIENT_STEP) for part in (0, 1)]))
    errors['gradient'] = float(np.max(np.abs(exact - np.stack(differences))) / np.max(np.abs(exact)))
    # the transmitted beam's photon flux through its aperture cone x hbar omega = P
    edge = math.sqrt(1.0 - _GRADIENT_BEAM['numerical_aperture'] ** 2)
    cos_theta, phi, solid = direction_grid(edge, 1.0, *_BEAM_NODES)
    flux = np.sum(np.abs(pattern.flux_scale * beam_far_field(optics, _GRADIENT_DEPTH, cos_theta, phi)) ** 2, axis=0)
    errors['beam_flux'] = abs(float(np.sum(solid * flux)) * photon_energy / optics.power - 1.0)
    # forward intensity detection at the focus of a weak vacuum beam vs the phase-sensitive share of the same cone
    focus = TrapOptics(immersion_index=1.0, medium_index=1.0, wavelength=_WAVELENGTH, **_INTERFERENCE_BEAM)
    focal = trap_information(focus, scatterer, _GRADIENT_DEPTH, _GRADIENT_DEPTH)
    ratio = focal.interference_fractions(_INTERFERENCE_NA) / focal.fractions('forward', _INTERFERENCE_NA)
    errors['interference'] = float(np.max(np.maximum(1.0 - ratio, 0.0)))
    errors['interference_bound'] = float(np.max(np.maximum(ratio - 1.0, 0.0)))
    details['interference_ratio'] = float_list(ratio)
    # Epstein damping vs the quantum package (both reflections)
    radius, pressure = 50e-9, _GAS[0]
    errors['epstein'] = max(abs(epstein_damping(radius, _DENSITY, pressure, _GAS[1], _GAS[2], reflection)
                                / quantum.epstein_damping(radius, _DENSITY, pressure, _GAS[1], _GAS[2], reflection)
                                - 1.0) for reflection in ('diffuse', 'specular'))
    details['scattered_power'] = [power, cross_section / (2.0 * ETA0)]
    return scaled_worst_result(errors, _DIPOLE_TOLERANCES, **details)


def _bead_specs():
    """frequency_domain run of the 50 nm silica bead in vacuum (half disc, 1 nm radial cells) with a plane_wave, an
    optical_trap of an NA 0.9 vacuum objective and a levitated_bead in it."""
    return {'bead': ModelSpec(
        title='Self-test: em_fdfd_sphere levitated bead',
        domain=_half_disc_domain(_MODEL_OUTER),
        geometry=[GeometrySpec('bead', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': _MODEL_RADIUS})],
        materials=[MaterialSpec('vacuum', properties={'eps_r': 1.0}, selection=['all']),
                   MaterialSpec('silica', properties={'eps_r': _N_SILICA ** 2, 'sigma_e': 0.0}, selection=['bead'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_sphere',
                             settings={'multipole_orders': [float(order) for order in range(1, _MODEL_ORDERS + 1)]},
                             features=[FeatureSpec('wave', 'plane_wave', [], {'amplitude': 1.0}),
                                       FeatureSpec('trap', 'optical_trap', [], dict(_MODEL_TRAP)),
                                       FeatureSpec('levitated', 'levitated_bead', [], dict(_MODEL_BEAD))])],
        mesh=MeshSpec(mode='nonuniform', dx=_MODEL_CELL, axes=[MeshAxisSpec('y', segments=[MeshSegmentSpec(16)])]),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [_WAVELENGTH]}))}


def _relative(value, reference) -> float:
    return abs(float(value) / float(reference) - 1.0)


def _check_bead_model(results_by_name):
    """levitated_bead table vs the exact-Mie reference, the closed forms and quantum.LevitatedAxis (see the case
    description)."""
    from ... import quantum
    from .optical_trap import ATOMIC_MASS_UNIT, TrapOptics, analyse_trap, levitated_bead, stress_sphere
    result = results_by_name['bead'].result(_PHYSICS, 'levitated')
    trap_table = results_by_name['bead'].result(_PHYSICS, 'trap')
    rows = [dict(zip(result['columns'], row)) for row in result['rows']]
    trap_row = dict(zip(trap_table['columns'], trap_table['rows'][0]))
    mass, radius = result['mass'][0], result['bead_radius'][0]
    molecular_mass = _MODEL_BEAD['gas_molecular_mass'] * ATOMIC_MASS_UNIT
    optics = TrapOptics(numerical_aperture=_MODEL_TRAP['numerical_aperture'], fill_factor=_MODEL_TRAP['fill_factor'],
                        immersion_index=1.0, medium_index=1.0, wavelength=_WAVELENGTH, power=_MODEL_TRAP['power'])
    scatterer = _exact_scatterer(_MODEL_RADIUS, _N_SILICA, 1.0, _WAVELENGTH, _MODEL_ORDERS, _MODEL_OUTER)
    trap = analyse_trap(optics, scatterer, stress_sphere(scatterer, _WAVELENGTH), _MODEL_TRAP['focus_depths'][0],
                        _MODEL_TRAP['lateral_range'])
    reference = levitated_bead(optics, scatterer, trap, _DENSITY, _MODEL_BEAD['detection_direction'],
                               _MODEL_BEAD['detection_na'], 'phase_sensitive', _MODEL_BEAD['gas_pressure'],
                               _MODEL_BEAD['gas_temperature'], molecular_mass, 'diffuse')
    temperature = _MODEL_BEAD['gas_temperature']
    gas = quantum.epstein_damping(radius, _DENSITY, _MODEL_BEAD['gas_pressure'], temperature, molecular_mass)
    dampings = 2.0 * math.pi * np.asarray(_MODEL_BEAD['feedback_damping'])
    errors = {name: 0.0 for name in _MODEL_TOLERANCES}
    for axis, row in enumerate(rows):
        omega = 2.0 * math.pi * row['trap_frequency']
        mie = (_relative(omega, reference.omega[axis]), _relative(row['stiffness'], reference.stiffness[axis]),
               _relative(row['recoil_heating'], reference.recoil_heating[axis]),
               _relative(row['detection_efficiency'], reference.collected[axis]),
               _relative(row['scattered_power'], reference.scattered_power))
        closed = (_relative(omega, math.sqrt(row['stiffness'] / mass)),
                  _relative(mass, _DENSITY * 4.0 * math.pi * radius ** 3 / 3.0),
                  _relative(row['zero_point_motion'], math.sqrt(HBAR / (2.0 * mass * omega))),
                  _relative(2.0 * math.pi * row['gas_damping'], gas))
        motion = quantum.LevitatedAxis(mass, gas, temperature, row['recoil_heating'], row['detection_efficiency'],
                                       frequency=row['trap_frequency'])
        numbers = motion.results()
        recoil, efficiency = row['recoil_heating'], row['detection_efficiency']
        expected = {'thermal_occupation': numbers['thermal_occupation'],
                    'gas_heating': gas * numbers['thermal_occupation'],
                    'total_heating': gas * numbers['thermal_occupation'] + recoil,
                    'measurement_rate': numbers['measurement_rate'],
                    'imprecision_noise': HBAR / (4.0 * efficiency * mass * omega * recoil),
                    'backaction_noise': 4.0 * HBAR * mass * omega * recoil,
                    'equilibrium_occupation': numbers['equilibrium_occupation'],
                    'conditional_occupation': numbers['conditional_occupation'],
                    'optimal_feedback_damping': numbers['optimal_feedback_damping'] / (2.0 * math.pi),
                    'feedback_occupation': numbers['feedback_occupation'],
                    'minimum_occupation': numbers['minimum_occupation']}
        quantum_errors = [_relative(row[name], value) for name, value in expected.items()]
        quantum_errors += [_relative(value, reference_value) for value, reference_value in
                           zip(result['occupation_scan'][axis], motion.cold_damping_occupations(dampings))]
        errors['mie'] = max(errors['mie'], *mie)
        errors['closed_form'] = max(errors['closed_form'], *closed)
        errors['trap_table'] = max(errors['trap_table'],
                                   _relative(row['stiffness'], trap_row[f'stiffness_{"xyz"[axis]}']))
        errors['quantum'] = max(errors['quantum'], *quantum_errors)
    return scaled_worst_result(errors, _MODEL_TOLERANCES, rows=rows,
                               reference={'trap_frequency': float_list(reference.omega / (2.0 * math.pi)),
                                          'recoil_heating': float_list(reference.recoil_heating),
                                          'detection_efficiency': float_list(reference.collected),
                                          'scattered_power': reference.scattered_power})


LEVITATED_SELFTEST_CASES = (
    SelfTestCase(
        name='em_levitated_dipole_information',
        label='Levitated bead: information radiation pattern in the dipole limit',
        description=(
            'CPU check of the levitated-bead functions of physics/em/optical_trap (no model run): a '
            f'{_DIPOLE_RADIUS * 1e9:g} nm silica sphere (n {_N_SILICA:g}) in vacuum at {_WAVELENGTH * 1e6:g} um, '
            f'exact Mie coefficients, in an x-polarised plane wave along +z (tilted {_DIPOLE_TILT:g} rad: the '
            'expansion refuses the pole). scattered_power: the photon rate x hbar '
            "omega vs C_sca |E0|^2 / (2 eta0) "
            f"({_DIPOLE_TOLERANCES['scattered_power']:g}). recoil: x_zpf^2 int |d beta|^2 vs "
            'quantum.dipole_recoil_heating, the dipole closed form N hbar k^2 (1/5, 2/5, 7/5) / (2 m Omega) '
            f"({_DIPOLE_TOLERANCES['recoil']:g}: size corrections ~ (k R)^2). efficiency: forward and backward "
            f'shares for NA {_DETECTION_APERTURES} vs quantum.dipole_detection_efficiency '
            f"({_DIPOLE_TOLERANCES['efficiency']:g}, absolute below {_EFFICIENCY_FLOOR:g}); sum_rule: both sides at "
            f"NA 1 give 1 ({_DIPOLE_TOLERANCES['sum_rule']:g}). gradient: the exact beam gradient (each wave times i "
            f"k_i) vs central differences of step lambda / 2000 ({_DIPOLE_TOLERANCES['gradient']:g}; NA 0.9 vacuum "
            "objective, off-axis centre). beam_flux: the transmitted beam's photon flux x hbar omega = P "
            f"({_DIPOLE_TOLERANCES['beam_flux']:g}). interference: forward intensity detection of the bead at the "
            f"focus of an NA {_INTERFERENCE_BEAM['numerical_aperture']:g} beam within NA {_INTERFERENCE_NA:g} over "
            f'the phase-sensitive share lies in [{_INTERFERENCE_LOWEST:g}, 1] (the dipole light is in phase with the '
            'beam there). epstein: the classical Epstein damping vs quantum.epstein_damping, diffuse and specular '
            f"({_DIPOLE_TOLERANCES['epstein']:g})."),
        specs=lambda: {},
        check=_check_dipole_information,
        max_wall_time=60.0),
    SelfTestCase(
        name='em_levitated_bead_model',
        label='Levitated bead: em_fdfd_sphere levitated_bead (model run)',
        description=(
            'Model run of em_fdfd_sphere (cpu, frequency_domain at 1.064 um): a silica bead of radius '
            f'{_MODEL_RADIUS * 1e9:g} nm in vacuum ({_MODEL_CELL * 1e9:g} nm radial cells to '
            f'{_MODEL_OUTER * 1e6:g} um), orders 1..{_MODEL_ORDERS}, a plane_wave, an optical_trap of an NA 0.9 '
            f"vacuum objective (0.2 W, focus 2 um) and a levitated_bead ({_MODEL_BEAD['gas_pressure']:g} Pa air, "
            'backward detection NA 0.9, two '
            'feedback dampings). mie: trap frequency, stiffness, recoil heating, detection efficiency and scattered '
            'power vs optical_trap.levitated_bead with exact Mie coefficients '
            f"({_MODEL_TOLERANCES['mie']:g}: the radial discretisation). closed_form: trap frequency = sqrt(k / m), "
            'm = rho 4 pi R^3 / 3, zero-point motion, gas damping vs quantum.epstein_damping '
            f"({_MODEL_TOLERANCES['closed_form']:g}); trap_table: stiffness = the optical_trap table's. quantum: "
            'every quantum column and the occupation scan vs quantum.LevitatedAxis on the row\'s own classical '
            f"numbers ({_MODEL_TOLERANCES['quantum']:g}: pins the seam wiring and the Hz conversions)."),
        specs=_bead_specs,
        check=_check_bead_model,
        max_wall_time=240.0),
)


# ---- template: levitated_silica_bead (registered by physics.em.definition_sphere) ----
# The em_levitated_bead_model run as it is (cpu: em_fdfd_sphere solves on the host either way);
# examples/em/analytic_sphere_levitated_bead_vacuum.json carries its closed-form checks.
LEVITATED_BEAD_LABEL = 'Levitated silica bead'
LEVITATED_BEAD_DESCRIPTION = (
    f'Frequency domain, em_fdfd_sphere: a silica bead of radius {_MODEL_RADIUS * 1e9:g} nm (n {_N_SILICA:g}) in '
    f'vacuum at {_WAVELENGTH * 1e6:g} um, multipole orders 1..{_MODEL_ORDERS}, held by an optical_trap of an NA 0.9 '
    f"vacuum objective ({_MODEL_TRAP['power']:g} W); levitated_bead table per axis: trap frequency, zero-point "
    f"motion, photon recoil and gas heating ({_MODEL_BEAD['gas_pressure']:g} Pa air), backward detection efficiency "
    '(NA 0.9), measurement rate, equilibrium, conditional and cold-damping feedback occupations. Loss left out: '
    'sigma_e of the bead is 0, as no absorption measured at this wavelength was at hand.')


def levitated_silica_bead_spec():
    """Template 'levitated_silica_bead' (em_fdfd_sphere, frequency_domain study)."""
    spec = _bead_specs()['bead']
    spec.title = LEVITATED_BEAD_LABEL
    return spec
