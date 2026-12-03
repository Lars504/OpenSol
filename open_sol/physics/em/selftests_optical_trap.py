"""Self-tests of the optical-trap forces: CPU checks of physics/em/optical_trap (plane-wave radiation pressure vs the Mie
series, the beam's multipole expansion vs its direct angular-spectrum sum, a Rayleigh sphere's gradient force, the
low-NA focal intensity) and model runs (em_fdfd_sphere optical_trap vs the same trap with exact Mie coefficients,
em_fdfd_bor optical_force on a staircased bead vs the multipole force); physics imports inside the checks only."""
import math

import numpy as np

from ...core.constants import EPS0, ETA0
from ...model.schema import FREQUENCY_DOMAIN_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import cell_centre, cpu_defaults, float_list, horizontal_line, scaled_worst_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshAxisSpec, MeshSegmentSpec,
                           MeshSpec, ModelSpec, PhysicsSpec, StudySpec)
from .selftests_sphere import _half_disc_domain, _mie_coefficients

_PHYSICS = 'em'
_WAVELENGTH = 1.064e-6
_N_WATER = 1.33
_N_BEAD = 1.57                       # polystyrene
_N_GLASS = 1.515
_BEAD_RADIUS = 0.5e-6
_MIE_ORDERS = 16                     # x = k a = 3.93: Wiscombe ~12

# ---- plane wave: radiation pressure along k, (1/2) n^2 eps0 |E0|^2 C_pr (Bohren & Huffman 4.62 for g C_sca)
_PLANE_DIRECTION = (0.7, 1.1)        # (theta, phi) of k [rad]
_PLANE_POLARIZATIONS = ((1.0, 0.0), (0.6, 0.8j))   # (e_theta, e_phi), |E0| = 1 V/m
_PLANE_TOLERANCE = 1e-9              # relative: the same truncated series, exact quadrature

# ---- beam expansion (glass -> water, NA 1.2), Rayleigh gradient force, low-NA focal intensity
_EXPANSION_ORDER = 20
_EXPANSION_RADIUS = 0.3e-6           # k2 R = 2.36: the series converges far below round-off at order 20
_EXPANSION_DEPTH = 5e-6
_EXPANSION_CENTRE = (0.2e-6, -0.1e-6, 4.0e-6)
_RAYLEIGH_RADIUS = 10e-9             # x = 0.08: size corrections ~ x^2 / 10
_RAYLEIGH_OFFSET = 150e-9            # lateral offset in the focal plane
_RAYLEIGH_STEP = 2e-9                # finite-difference step of grad |E|^2
_GAUSSIAN_BEAM = (0.2, 0.5)          # (NA, fill factor) in water: effective NA 0.1, paraxial
_EXPANSION_TOLERANCES = {'series': 1e-8, 'gradient': 1e-2, 'gaussian': 2e-2, 'transmission': 1e-12}

# ---- model runs
_MODEL_CELL = 2.5e-9                 # radial cells of the sphere run (200 in the bead)
_MODEL_OUTER = 0.6e-6
_MODEL_TRAP = {'numerical_aperture': 1.2, 'fill_factor': 1.0, 'immersion_index': _N_WATER, 'power': 0.1,
               'focus_depths': [3e-6], 'lateral_range': 0.5e-6}   # water immersion: n1 = n2
_MODEL_TOLERANCE = 1e-2              # relative height and stiffnesses vs exact Mie coefficients
_BOR_CELL = 20e-9
_BOR_CELLS = (80, 130)               # window (r, z) cells; 96 x 162 with the CPML
_BOR_PML = 16
_BOR_LINE_ROW = 16                   # z = 0.33 um
_BOR_FOCUS_ROW = 65                  # z = 1.31 um
_BOR_BEAD_Z = 1.6e-6                 # bead centre on a z edge, 0.29 um past the focus
_BOR_BOX = (0.0, 1.0e-6, 0.7e-6, 2.2e-6)   # (x0, y0, x1, y1) of the force box, in water
_BOR_BEAM = {'numerical_aperture': 0.9, 'fill_factor': 0.7, 'power': 1.0}
_BOR_TOLERANCE = 5e-2                # relative F_z: the 20 nm staircase of the bead


def _exact_scatterer(radius, n_bead, n_medium, wavelength, orders, stress_radius):
    """optical_trap.SphereScatterer of a homogeneous sphere with exact Bohren & Huffman coefficients 1..orders and the
    zero pad of order orders + 1."""
    from .optical_trap import SphereScatterer
    x = 2.0 * math.pi * n_medium / wavelength * radius
    a = np.zeros(orders + 2, dtype=np.complex128)
    b = np.zeros_like(a)
    for order in range(1, orders + 1):
        a[order], b[order] = _mie_coefficients(order, x, n_bead / n_medium)
    return SphereScatterer(bead_radius=radius, stress_radius=stress_radius, medium_eps=n_medium ** 2, medium_mu=1.0,
                           a=a, b=b)


def _pressure_cross_section(scatterer, k):
    """C_pr = C_ext - g C_sca [m^2] of the scatterer's (truncated) series at wavenumber k (Bohren & Huffman 4.62)."""
    a, b = scatterer.a, scatterer.b
    n = np.arange(a.size)
    extinction = 2.0 * math.pi / k ** 2 * float(np.sum((2 * n + 1) * (a + b).real))
    upper = n[1:-1]
    asymmetry = 4.0 * math.pi / k ** 2 * float(
        np.sum(upper * (upper + 2) / (upper + 1) * (a[1:-1] * np.conj(a[2:]) + b[1:-1] * np.conj(b[2:])).real)
        + np.sum((2 * upper + 1) / (upper * (upper + 1)) * (a[1:-1] * np.conj(b[1:-1])).real))
    return extinction - asymmetry


def _check_plane_wave_force(results_by_name):
    """Stress force of a plane wave in an oblique direction (two polarisations) on the polystyrene bead in water vs
    (1/2) n^2 eps0 |E0|^2 C_pr along k."""
    from .optical_trap import plane_wave_coefficients, stress_force, stress_sphere
    scatterer = _exact_scatterer(_BEAD_RADIUS, _N_BEAD, _N_WATER, _WAVELENGTH, _MIE_ORDERS, 0.6e-6)
    sphere = stress_sphere(scatterer, _WAVELENGTH)
    k = 2.0 * math.pi * _N_WATER / _WAVELENGTH
    theta, phi = _PLANE_DIRECTION
    direction = np.array([math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi), math.cos(theta)])
    expected = 0.5 * _N_WATER ** 2 * EPS0 * _pressure_cross_section(scatterer, k) * direction
    errors, forces = {}, {}
    for index, (e_theta, e_phi) in enumerate(_PLANE_POLARIZATIONS):
        p, q = plane_wave_coefficients(scatterer.max_order, theta, phi, e_theta, e_phi)
        force = stress_force(sphere, p, q)
        forces[f'polarization_{index}'] = float_list(force)
        errors[f'polarization_{index}'] = float(np.linalg.norm(force - expected) / np.linalg.norm(expected))
    return scaled_worst_result(errors, {name: _PLANE_TOLERANCE for name in errors}, forces=forces,
                               expected=float_list(expected))


def _check_beam_expansion(results_by_name):
    """(series) the beam's multipole series about an off-axis bead centre vs the direct sum of its quadrature waves on a
    sphere around it (glass -> water, NA 1.2); (gradient) the lateral force on a 10 nm sphere in the focal plane vs
    (1/4) Re(alpha) grad |E|^2; (gaussian) the low-NA focal |E|^2 vs the Gaussian 2 P / (pi w0^2), w0 = lambda0 / (pi
    f0 NA); (transmission) 1 without an interface."""
    from .optical_trap import (SphereScatterer, TrapOptics, beam_coefficients, spectrum_field, sphere_normals,
                               sphere_surface_fields, stress_force, stress_sphere, trap_spectrum)
    errors, details = {}, {}
    # series vs direct sum
    optics = TrapOptics(numerical_aperture=1.2, fill_factor=1.05, immersion_index=_N_GLASS, medium_index=_N_WATER,
                        wavelength=_WAVELENGTH, power=1.0)
    empty = SphereScatterer(bead_radius=0.0, stress_radius=_EXPANSION_RADIUS, medium_eps=_N_WATER ** 2, medium_mu=1.0,
                            a=np.zeros(_EXPANSION_ORDER + 1, complex), b=np.zeros(_EXPANSION_ORDER + 1, complex))
    sphere = stress_sphere(empty, _WAVELENGTH)
    spectrum = trap_spectrum(optics, _EXPANSION_DEPTH, _EXPANSION_ORDER, _EXPANSION_CENTRE[2] + _EXPANSION_RADIUS,
                             math.hypot(*_EXPANSION_CENTRE[:2]) + _EXPANSION_RADIUS)
    e_series = sphere_surface_fields(sphere, *beam_coefficients(spectrum, _EXPANSION_CENTRE))[0]
    points = (np.asarray(_EXPANSION_CENTRE)[:, None, None] + _EXPANSION_RADIUS * sphere_normals(sphere))
    e_direct = spectrum_field(spectrum, points.reshape(3, -1).T).T.reshape(e_series.shape)
    scale = float(np.max(np.abs(e_direct)))
    errors['series'] = float(np.max(np.abs(e_series - e_direct))) / scale
    details['series_peak_field'] = scale
    # Rayleigh gradient force (water immersion: no interface)
    water = TrapOptics(numerical_aperture=1.2, fill_factor=1.0, immersion_index=_N_WATER, medium_index=_N_WATER,
                       wavelength=_WAVELENGTH, power=0.1)
    small = _exact_scatterer(_RAYLEIGH_RADIUS, _N_BEAD, _N_WATER, _WAVELENGTH, 3, 2.0 * _RAYLEIGH_RADIUS)
    small_sphere = stress_sphere(small, _WAVELENGTH)
    depth = 2e-6
    focal = trap_spectrum(water, depth, small.max_order, depth, _RAYLEIGH_OFFSET + _RAYLEIGH_STEP)
    ratio = (_N_BEAD / _N_WATER) ** 2
    polarizability = 4.0 * math.pi * EPS0 * _N_WATER ** 2 * _RAYLEIGH_RADIUS ** 3 * (ratio - 1.0) / (ratio + 2.0)
    gradient_error = 0.0
    for axis in (0, 1):
        centre = np.zeros(3)
        centre[axis], centre[2] = _RAYLEIGH_OFFSET, depth
        force = stress_force(small_sphere, *beam_coefficients(focal, centre))
        step = np.zeros(3)
        step[axis] = _RAYLEIGH_STEP
        intensity = np.sum(np.abs(spectrum_field(focal, np.stack((centre + step, centre - step)))) ** 2, axis=1)
        expected = 0.25 * polarizability * (intensity[0] - intensity[1]) / (2.0 * _RAYLEIGH_STEP)
        gradient_error = max(gradient_error, abs(force[axis] / expected - 1.0))
        details[f'gradient_force_{"xy"[axis]}'] = [float(force[axis]), float(expected)]
    errors['gradient'] = gradient_error
    # low-NA Gaussian focus
    aperture, fill = _GAUSSIAN_BEAM
    gaussian = TrapOptics(numerical_aperture=aperture, fill_factor=fill, immersion_index=_N_WATER,
                          medium_index=_N_WATER, wavelength=_WAVELENGTH, power=1.0)
    paraxial = trap_spectrum(gaussian, 0.0, 1, 0.0, 0.0)
    peak = float(np.sum(np.abs(spectrum_field(paraxial, [[0.0, 0.0, 0.0]])) ** 2))
    waist = _WAVELENGTH / (math.pi * fill * aperture)
    expected_peak = 2.0 * ETA0 / _N_WATER * 2.0 * gaussian.power / (math.pi * waist ** 2)
    errors['gaussian'] = abs(peak / expected_peak - 1.0)
    errors['transmission'] = abs(paraxial.transmission - 1.0)
    details['gaussian_peak'] = [peak, expected_peak]
    return scaled_worst_result(errors, _EXPANSION_TOLERANCES, **details)


def _sphere_trap_specs():
    """frequency_domain run of the polystyrene bead in water (half disc, 2.5 nm radial cells) with a plane_wave and an
    optical_trap of a water-immersion objective."""
    return {'trap': ModelSpec(
        title='Self-test: em_fdfd_sphere optical trap',
        domain=_half_disc_domain(_MODEL_OUTER),
        geometry=[GeometrySpec('bead', 'circle', {'cx': 0.0, 'cy': 0.0, 'r': _BEAD_RADIUS})],
        materials=[MaterialSpec('water', properties={'eps_r': _N_WATER ** 2}, selection=['all']),
                   MaterialSpec('polystyrene', properties={'eps_r': _N_BEAD ** 2}, selection=['bead'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_sphere',
                             settings={'multipole_orders': [float(order) for order in range(1, _MIE_ORDERS + 1)]},
                             features=[FeatureSpec('wave', 'plane_wave', [], {'amplitude': 1.0}),
                                       FeatureSpec('trap', 'optical_trap', [], dict(_MODEL_TRAP))])],
        mesh=MeshSpec(mode='nonuniform', dx=_MODEL_CELL, axes=[MeshAxisSpec('y', segments=[MeshSegmentSpec(16)])]),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': [_WAVELENGTH]}))}


def _check_sphere_trap(results_by_name):
    """Height and stiffnesses of the optical_trap result vs analyse_trap with exact Mie coefficients; the trap lies past
    the paraxial focus (scattering force) and k_z < k_x, k_y."""
    from .optical_trap import TrapOptics, analyse_trap, stress_sphere
    table = results_by_name['trap'].result(_PHYSICS, 'trap')
    row = dict(zip(table['columns'], table['rows'][0]))
    optics = TrapOptics(numerical_aperture=_MODEL_TRAP['numerical_aperture'], fill_factor=_MODEL_TRAP['fill_factor'],
                        immersion_index=_N_WATER, medium_index=_N_WATER, wavelength=_WAVELENGTH,
                        power=_MODEL_TRAP['power'])
    scatterer = _exact_scatterer(_BEAD_RADIUS, _N_BEAD, _N_WATER, _WAVELENGTH, _MIE_ORDERS, _MODEL_OUTER)
    reference = analyse_trap(optics, scatterer, stress_sphere(scatterer, _WAVELENGTH),
                             _MODEL_TRAP['focus_depths'][0], _MODEL_TRAP['lateral_range'])
    errors = {'height': abs(row['height'] / reference.height - 1.0)}
    for axis, name in enumerate(('stiffness_x', 'stiffness_y', 'stiffness_z')):
        errors[name] = abs(row[name] / reference.stiffness[axis] - 1.0)
    trapped = row['height'] > row['paraxial_height'] and 0.0 < row['stiffness_z'] < min(row['stiffness_x'],
                                                                                         row['stiffness_y'])
    errors['ordering'] = 0.0 if trapped else math.inf
    return scaled_worst_result(errors, {name: _MODEL_TOLERANCE for name in errors}, row=row,
                               reference={'height': reference.height,
                                          'stiffness': float_list(reference.stiffness)})


def _bor_force_specs():
    """stationary em_fdfd_bor run (m = 1) in water: a focused_beam toward +z, the polystyrene bead (a staircased
    circle on the axis) past its focus and an optical_force box around it."""
    size_r, size_z = (count * _BOR_CELL for count in _BOR_CELLS)
    x0, y0, x1, y1 = _BOR_BOX
    beam = FeatureSpec('beam', 'focused_beam', ['beam_line'], {
        'power': _BOR_BEAM['power'], 'phase': 0.0, 'numerical_aperture': _BOR_BEAM['numerical_aperture'],
        'fill_factor': _BOR_BEAM['fill_factor'], 'focus_z': cell_centre(_BOR_FOCUS_ROW, _BOR_CELL),
        'direction': 'positive'})
    return {'bor': ModelSpec(
        title='Self-test: em_fdfd_bor optical force on a bead',
        domain=DomainSpec(size_x=size_r, size_y=size_z),
        geometry=[horizontal_line('beam_line', cell_centre(_BOR_LINE_ROW, _BOR_CELL), 0.0, size_r),
                  GeometrySpec('bead', 'circle', {'cx': 0.0, 'cy': _BOR_BEAD_Z, 'r': _BEAD_RADIUS}),
                  GeometrySpec('box', 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})],
        materials=[MaterialSpec('water', properties={'eps_r': _N_WATER ** 2}, selection=['all']),
                   MaterialSpec('polystyrene', properties={'eps_r': _N_BEAD ** 2}, selection=['bead'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_bor', settings={
            'wavelength': _WAVELENGTH, 'azimuthal_order': 1, 'pml_cells': _BOR_PML, 'bc_x_hi': 'cpml',
            'bc_y_lo': 'cpml', 'bc_y_hi': 'cpml'}, features=[beam, FeatureSpec('force', 'optical_force', ['box'])])],
        mesh=MeshSpec(mode='uniform', dx=_BOR_CELL),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY))}


def _check_bor_force(results_by_name):
    """F_z of the BOR optical_force (staircased bead) vs the multipole force of the same Debye beam on the exact
    sphere; q_z consistent with F_z."""
    from ...core.constants import C0
    from .optical_trap import TrapOptics, beam_coefficients, stress_force, stress_sphere, trap_spectrum
    result = results_by_name['bor'].result(_PHYSICS, 'force')
    force = float(result['series']['force_z'][0])
    optics = TrapOptics(numerical_aperture=_BOR_BEAM['numerical_aperture'], fill_factor=_BOR_BEAM['fill_factor'],
                        immersion_index=_N_WATER, medium_index=_N_WATER, wavelength=_WAVELENGTH,
                        power=_BOR_BEAM['power'])
    scatterer = _exact_scatterer(_BEAD_RADIUS, _N_BEAD, _N_WATER, _WAVELENGTH, _MIE_ORDERS, 0.6e-6)
    height = _BOR_BEAD_Z - cell_centre(_BOR_FOCUS_ROW, _BOR_CELL)   # bead past the focus (nominal focus at 0)
    spectrum = trap_spectrum(optics, 0.0, scatterer.max_order, height, 0.0)
    expected = float(stress_force(stress_sphere(scatterer, _WAVELENGTH),
                                  *beam_coefficients(spectrum, (0.0, 0.0, height)))[2])
    efficiency = float(result['series']['q_z'][0])
    errors = {'force_z': abs(force / expected - 1.0),
              'q_z': abs(efficiency / (force * C0 / (_N_WATER * _BOR_BEAM['power'])) - 1.0)}
    return scaled_worst_result(errors, {'force_z': _BOR_TOLERANCE, 'q_z': 1e-6}, force_z=force,
                               expected_force_z=expected, q_z=efficiency)


TRAP_SELFTEST_CASES = (
    SelfTestCase(
        name='em_trap_plane_wave_force',
        label='Optical trap: plane-wave radiation pressure',
        description=(
            'CPU check of physics/em/optical_trap (no model run): a polystyrene bead (n '
            f'{_N_BEAD:g}, radius {_BEAD_RADIUS * 1e6:g} um) in water (n {_N_WATER:g}) at '
            f'{_WAVELENGTH * 1e6:g} um, exact Mie coefficients 1..{_MIE_ORDERS}, lit by a plane wave along theta, phi = '
            f'{_PLANE_DIRECTION} rad (p and elliptical polarisation, expanded by plane_wave_coefficients). The Maxwell '
            'stress force on the sphere vs (1/2) n^2 eps0 |E0|^2 C_pr k^ (C_pr = C_ext - g C_sca, Bohren & Huffman '
            f'4.62) within {_PLANE_TOLERANCE:g} relative: pins the vector spherical waves, the beam coefficients, the '
            'scattered field and the stress quadrature (exact for the truncated series).'),
        specs=lambda: {},
        check=_check_plane_wave_force,
        max_wall_time=30.0),
    SelfTestCase(
        name='em_trap_beam_expansion',
        label='Optical trap: focused beam expansion and normalisation',
        description=(
            'CPU check of the focused beam of physics/em/optical_trap (no model run). series: an NA 1.2 oil objective '
            f'(n1 {_N_GLASS:g}) focusing {_EXPANSION_DEPTH * 1e6:g} um into water, expanded to order '
            f'{_EXPANSION_ORDER} about the off-axis point {tuple(value * 1e6 for value in _EXPANSION_CENTRE)} um: E on '
            f'a sphere of {_EXPANSION_RADIUS * 1e6:g} um vs the direct sum of the same plane waves '
            f"({_EXPANSION_TOLERANCES['series']:g} of the peak). gradient: a {_RAYLEIGH_RADIUS * 1e9:g} nm polystyrene "
            f'sphere {_RAYLEIGH_OFFSET * 1e9:g} nm off axis in the focal plane of an NA 1.2 water objective: F_x, F_y vs '
            f"(1/4) Re(alpha) grad |E|^2 ({_EXPANSION_TOLERANCES['gradient']:g}). gaussian: NA {_GAUSSIAN_BEAM[0]:g}, "
            f'fill {_GAUSSIAN_BEAM[1]:g}: focal |E|^2 vs the paraxial 2 eta0 / n x 2 P / (pi w0^2), w0 = lambda0 / (pi '
            f"f0 NA) ({_EXPANSION_TOLERANCES['gaussian']:g}: pins the power normalisation); transmission 1 without an "
            'interface.'),
        specs=lambda: {},
        check=_check_beam_expansion,
        max_wall_time=60.0),
    SelfTestCase(
        name='em_trap_sphere_model',
        label='Optical trap: em_fdfd_sphere optical_trap (model run)',
        description=(
            'Model run of em_fdfd_sphere (cpu, frequency_domain at 1.064 um): the polystyrene bead in water '
            f'({_MODEL_CELL * 1e9:g} nm radial cells to {_MODEL_OUTER * 1e6:g} um), orders 1..{_MIE_ORDERS}, a '
            'plane_wave and an optical_trap of an NA 1.2 water-immersion objective focused 3 um deep at 0.1 W. Height '
            'and stiffnesses of the result vs optical_trap.analyse_trap with exact Mie coefficients within '
            f'{_MODEL_TOLERANCE:g} relative (pins the conjugated coefficients, the bead and stress radii and the '
            'feature wiring); the trap sits past the paraxial focus and k_z < k_x, k_y.'),
        specs=_sphere_trap_specs,
        check=_check_sphere_trap,
        max_wall_time=180.0),
    SelfTestCase(
        name='em_trap_bor_force',
        label='Optical trap: em_fdfd_bor optical_force vs multipoles (model run)',
        description=(
            'Model run of em_fdfd_bor (cpu, stationary, azimuthal_order 1): a focused_beam (NA '
            f"{_BOR_BEAM['numerical_aperture']:g}, fill {_BOR_BEAM['fill_factor']:g}, {_BOR_BEAM['power']:g} W) in "
            f'water on {_BOR_CELL * 1e9:g} nm cells, the polystyrene bead (radius {_BEAD_RADIUS * 1e6:g} um, '
            'staircased) on the axis 0.29 um past the focus and an optical_force box around it. F_z vs the multipole '
            f'(optical_trap) force of the same Debye beam on the exact sphere within {_BOR_TOLERANCE:g} relative: pins '
            'the stress sampling on the Yee grid and the standing-wave ring weight of the beam; q_z = F_z c / (n P).'),
        specs=_bor_force_specs,
        check=_check_bor_force,
        max_wall_time=180.0),
)
