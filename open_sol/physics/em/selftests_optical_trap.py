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
_EXPANSION_TOLERANCES = {'series': 1e-8, 'gradient': 1e-2, 'gaussian': 1e-2, 'transmission': 1e-12}

# ---- model runs
_MODEL_CELL = 2.5e-9                 # radial cells of the sphere run (200 in the bead)
_MODEL_OUTER = 0.6e-6
_MODEL_TRAP = {'numerical_aperture': 1.2, 'fill_factor': 1.0, 'immersion_index': _N_WATER, 'power': 0.1,
               'focus_depths': [3e-6], 'lateral_range': 0.5e-6}   # water immersion: n1 = n2
_MODEL_TOLERANCE = 1e-2              # relative height and stiffnesses vs exact Mie coefficients
_BOR_CELL = 20e-9
# window (r, z) cells; 216 x 192 with the CPML. The beam line runs to r = 4 um: a line end where the beam still holds
# 5 % of its peak (r 1.8 um) moved q_z 'past' by -0.013, 1.5 % (r 2.7 um) by -0.004; 20 vs 10 nm cells changed it by
# 0.0006 (.temp_scratchpad/bor_force_refinement). ~1.2e5 unknowns: the cpu 'auto' takes PARDISO (~0.5 s), without it
# SuperLU (~2.7 s, 0.3 GiB per factor: host_fdfd.diagonal_pivot_factorization).
_BOR_CELLS = (200, 160)
_BOR_LINE_END_LEVEL = 1e-2           # beam |E| at the line end / its peak on the line: above it the specs refuse
_BOR_PML = 16
_BOR_LINE_ROW = 16                   # z = 0.33 um
_BOR_FOCUS_ROW = 90                  # z = 1.81 um
_BOR_BEAD_OFFSETS = {'below': -0.5e-6, 'past': 0.29e-6}   # bead centre - focus [m]; 'empty': the 'past' box alone
_BOR_BOX_HALF = (0.7e-6, 0.6e-6)     # force box: r out to 0.7 um, z +-0.6 um about the bead centre, in water
_BOR_BEAM = {'numerical_aperture': 0.9, 'fill_factor': 0.7, 'power': 1.0}
# below the focus gradient and scattering force both push up: a large, well-conditioned force (relative, the 20 nm
# staircase; the reference sphere has the staircase's volume); past the focus the bead is near its equilibrium, F_z a
# small difference of large terms, so it and the empty box are judged in units of n P / c (q_z)
_BOR_TOLERANCES = {'below': 5e-2, 'past': 1e-2, 'empty': 2e-3, 'q_z': 1e-6}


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
    truncation = (1.0 - math.exp(-1.0 / fill ** 2)) ** 2   # the aperture cuts the pupil Gaussian at exp(-1 / f0^2)
    expected_peak = truncation * 2.0 * ETA0 / _N_WATER * 2.0 * gaussian.power / (math.pi * waist ** 2)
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


def _bor_focus_z():
    return cell_centre(_BOR_FOCUS_ROW, _BOR_CELL)


def _bor_bead_z(run):
    """Bead centre z [m] of a run ('empty': where the 'past' bead would be)."""
    return _bor_focus_z() + _BOR_BEAD_OFFSETS['past' if run == 'empty' else run]


def _bor_force_spec(run):
    """stationary em_fdfd_bor run (m = 1) in water: a focused_beam toward +z, the polystyrene bead (a staircased
    circle on the axis; none for 'empty') and an optical_force box around it."""
    size_r, size_z = (count * _BOR_CELL for count in _BOR_CELLS)
    bead_z = _bor_bead_z(run)
    box_r, box_z = _BOR_BOX_HALF
    beam = FeatureSpec('beam', 'focused_beam', ['beam_line'], {
        'power': _BOR_BEAM['power'], 'phase': 0.0, 'numerical_aperture': _BOR_BEAM['numerical_aperture'],
        'fill_factor': _BOR_BEAM['fill_factor'], 'focus_z': _bor_focus_z(), 'direction': 'positive'})
    geometry = [horizontal_line('beam_line', cell_centre(_BOR_LINE_ROW, _BOR_CELL), 0.0, size_r),
                GeometrySpec('box', 'rectangle', {'x0': 0.0, 'y0': bead_z - box_z, 'x1': box_r, 'y1': bead_z + box_z})]
    materials = [MaterialSpec('water', properties={'eps_r': _N_WATER ** 2}, selection=['all'])]
    if run != 'empty':
        geometry.append(GeometrySpec('bead', 'circle', {'cx': 0.0, 'cy': bead_z, 'r': _BEAD_RADIUS}))
        materials.append(MaterialSpec('polystyrene', properties={'eps_r': _N_BEAD ** 2}, selection=['bead']))
    return ModelSpec(
        title=f'Self-test: em_fdfd_bor optical force ({run})',
        domain=DomainSpec(size_x=size_r, size_y=size_z),
        geometry=geometry,
        materials=materials,
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_bor', settings={
            'wavelength': _WAVELENGTH, 'azimuthal_order': 1, 'pml_cells': _BOR_PML, 'bc_x_hi': 'cpml',
            'bc_y_lo': 'cpml', 'bc_y_hi': 'cpml'}, features=[beam, FeatureSpec('force', 'optical_force', ['box'])])],
        mesh=MeshSpec(mode='uniform', dx=_BOR_CELL),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY))


def _bor_line_end_level():
    """Beam |E| at the far end of the beam line over its peak on the line (bor_focused_beam.line_end_level)."""
    from ...core.constants import C0
    from .bor_focused_beam import line_end_level
    return line_end_level(2.0 * math.pi * C0 / _WAVELENGTH, _N_WATER, _BOR_BEAM['numerical_aperture'],
                          _BOR_BEAM['fill_factor'], _BOR_CELLS[0] * _BOR_CELL,
                          cell_centre(_BOR_LINE_ROW, _BOR_CELL) - _bor_focus_z(), 1.0)


def _bor_force_specs():
    level = _bor_line_end_level()
    if not level <= _BOR_LINE_END_LEVEL:
        raise ValueError(f'em_trap_bor_force: the beam line ends at r = {_BOR_CELLS[0] * _BOR_CELL * 1e6:g} um where '
                         f'the beam is still {level:.3g} of its peak (above {_BOR_LINE_END_LEVEL:g}); the cut edge '
                         'shifts the force near the equilibrium: widen _BOR_CELLS[0]')
    return {run: _bor_force_spec(run) for run in ('below', 'past', 'empty')}


def _staircase_radius(bead_z):
    """Radius [m] of the sphere with the volume of the staircased bead: the rings of the cells whose centre lies in the
    circle."""
    centres_r = cell_centre(np.arange(_BOR_CELLS[0]), _BOR_CELL)[:, None]
    centres_z = cell_centre(np.arange(_BOR_CELLS[1]), _BOR_CELL)[None, :]
    inside = centres_r ** 2 + (centres_z - bead_z) ** 2 < _BEAD_RADIUS ** 2
    volume = float(np.sum(np.where(inside, 2.0 * math.pi * centres_r * _BOR_CELL ** 2, 0.0)))
    return (3.0 * volume / (4.0 * math.pi)) ** (1.0 / 3.0)


def _check_bor_force(results_by_name):
    """F_z of the BOR optical_force vs the multipole force of the same Debye beam on the sphere of the staircase's
    volume: relative below the focus, in units of n P / c past it (near the equilibrium) and for the empty box; q_z
    consistent with F_z."""
    from ...core.constants import C0
    from .optical_trap import TrapOptics, beam_coefficients, stress_force, stress_sphere, trap_spectrum
    optics = TrapOptics(numerical_aperture=_BOR_BEAM['numerical_aperture'], fill_factor=_BOR_BEAM['fill_factor'],
                        immersion_index=_N_WATER, medium_index=_N_WATER, wavelength=_WAVELENGTH,
                        power=_BOR_BEAM['power'])
    force_unit = _N_WATER * _BOR_BEAM['power'] / C0   # n P / c: F_z of q_z = 1
    errors, details = {}, {}
    for run in ('below', 'past', 'empty'):
        result = results_by_name[run].result(_PHYSICS, 'force')
        force = float(result['series']['force_z'][0])
        efficiency = float(result['series']['q_z'][0])
        if run == 'empty':
            errors['empty'] = abs(force) / force_unit
            details['empty'] = {'q_z': efficiency}
            continue
        errors['q_z'] = max(errors.get('q_z', 0.0), abs(efficiency / (force / force_unit) - 1.0))
        radius = _staircase_radius(_bor_bead_z(run))
        scatterer = _exact_scatterer(radius, _N_BEAD, _N_WATER, _WAVELENGTH, _MIE_ORDERS, 0.6e-6)
        height = _BOR_BEAD_OFFSETS[run]   # bead centre past the focus (nominal focus at 0)
        spectrum = trap_spectrum(optics, 0.0, scatterer.max_order, height, 0.0)
        expected = float(stress_force(stress_sphere(scatterer, _WAVELENGTH),
                                      *beam_coefficients(spectrum, (0.0, 0.0, height)))[2])
        errors[run] = (abs(force / expected - 1.0) if run == 'below'
                       else abs(force - expected) / force_unit)
        details[run] = {'q_z': force / force_unit, 'expected_q_z': expected / force_unit,
                        'relative': force / expected - 1.0, 'staircase_radius': radius}
    details['line_end_level'] = _bor_line_end_level()
    return scaled_worst_result(errors, _BOR_TOLERANCES, **details)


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
            f'fill {_GAUSSIAN_BEAM[1]:g}: focal |E|^2 vs the paraxial (1 - exp(-1 / f0^2))^2 2 eta0 / n x 2 P / (pi '
            'w0^2), w0 = lambda0 / (pi f0 NA), the Gaussian cut at the aperture '
            f"({_EXPANSION_TOLERANCES['gaussian']:g}: pins the power normalisation); transmission 1 without an "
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
            f'water on {_BOR_CELL * 1e9:g} nm cells, an optical_force box around the polystyrene bead (radius '
            f'{_BEAD_RADIUS * 1e6:g} um, staircased) on the axis, three runs. below: the bead 0.5 um before the '
            'focus (gradient and scattering force both push up), F_z vs the multipole (optical_trap) force of the '
            'same Debye beam on the sphere of the staircase volume within '
            f"{_BOR_TOLERANCES['below']:g} relative. past: 0.29 um past the focus, near the equilibrium (a small "
            f"difference of large terms), within {_BOR_TOLERANCES['past']:g} of n P / c. empty: the box without a "
            f"bead, |F_z| below {_BOR_TOLERANCES['empty']:g} n P / c (momentum balance of the beam through the "
            'faces). Pins the stress sampling on the Yee grid and the standing-wave ring weight of the beam; q_z = '
            'F_z c / (n P).'),
        specs=_bor_force_specs,
        check=_check_bor_force,
        max_wall_time=60.0),
)
