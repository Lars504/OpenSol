"""Self-tests of the em_fdtd_3d Gaussian and focused beam sources (gaussian_beam3d): the analytic beam fields on the
CPU (frame, Maxwell residual, Gouy phase, power, paraxial against Debye, mirror rules) and model runs whose power,
backward leakage and field maps are compared with the exact continuum propagation of the injected beam."""
import math

import numpy as np

from ...core.constants import C0, ETA0
from ...model.schema import TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import tolerance_units_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, RefinementSpec,
                           StudySpec)

_PHYSICS_NAME = 'em'
_PHYSICS_TYPE = 'em_fdtd_3d'          # literal (selftests never import the definition)
_WAVELENGTH = 1.0e-6                  # m vacuum carrier of every run (the DFTs read it alone)
_BAND = {'wavelength_start': _WAVELENGTH, 'wavelength_stop': _WAVELENGTH, 'n_wavelengths': 1}

# ---- analytic fields (CPU) ----
_FD_STEP = _WAVELENGTH / 400.0        # m central-difference step: relative error (k h)^2 / 6 ~ 1e-4 at n = 1.5
_RESIDUAL_TOLERANCE = 5e-4            # |FD residual - first-order Lax residual| / k (the residual itself ~6e-3)
_EXACT_TOLERANCE = 1e-10              # frame, Gouy phase, power quadrature
_DEBYE_TOLERANCE = 1e-2               # paraxial vs Debye at effective NA 0.1 (k w0 = 20: ~1 / (k w0)^2 + apodization)

# ---- gaussian beam runs (vacuum, 50 nm cells: 20 per wavelength) ----
_GB_CELL = 50e-9
_GB_HALF = 3.0e-6                     # m half window across the beam (window 6 x 6 um; mirror run: 3 x 3 um quarter)
_GB_LENGTH = 2.8e-6                   # m window along z, + 10 CPML cells per open face
_GB_WAIST = 1.0e-6                    # m: z_R = 3.14 um; the rim keeps < 1e-3 of the peak on the source plane
_GB_SOURCE_Z = 0.3e-6                 # m: on a cell edge, the interface plane
_GB_FOCUS_Z = 1.3e-6
_GB_LAYERS = {'focal_layer': 1.3e-6, 'far_layer': 2.5e-6}      # DFT layers z [m] (containing cells)
_GB_FLUX = {'upstream': 0.15e-6, 'downstream': 2.6e-6}         # flux planes z [m]
_GB_TILT = 10.0                       # deg toward +x in run 'tilted_graded'
_GB_POLARIZATION = 45.0               # deg in run 'tilted_graded': s and p parts (E_x, E_y, H_x, H_y all non-zero)
_GB_FINE = (2.4e-6, 3.6e-6)           # m x band refined to _GB_FINE_CELL in run 'tilted_graded' (across the axis)
_GB_FINE_CELL = 25e-9
_GB_DURATION = 70e-15                 # s: pulse 2 t0 ~32 fs + transit; ~740 steps (tilted_graded ~1480)

# ---- focused beam run (vacuum, 40 nm cells) ----
_FB_CELL = 40e-9
_FB_HALF = 2.5e-6
_FB_LENGTH = 2.4e-6
_FB_SOURCE_Z = 0.32e-6                # on a cell edge
_FB_FOCUS_Z = 1.32e-6
_FB_APERTURE = 0.8                    # NA (theta_max 53 deg), fill 0.5: pupil edge exp(-4), effective NA ~0.4
_FB_FILL = 0.5
_FB_LAYERS = {'focal_layer': 1.32e-6, 'far_layer': 2.12e-6}
_FB_FLUX = {'upstream': 0.16e-6, 'downstream': 2.2e-6}
_FB_DURATION = 70e-15

_POWER_TOLERANCE = 1e-2               # |downstream power_per_cw - 1 W| (hand estimate ~1e-3: leakage, rim, float32)
_LEAKAGE_TOLERANCE = 5e-3             # |upstream power_per_cw| / 1 W (hand estimate ~2e-4)
_PATTERN_TOLERANCE = 3e-2             # relative L2 of the per-cw |E|^2 maps after one scale per run (estimate ~1e-2)
_SCALE_TOLERANCE = 1e-2               # |that scale x cos(k dz / 2) - 1| (cos(omega dt / 2) ~ 0.996 left in)

# exact continuum reference: angular spectrum of the injected (truncated) tangential fields
_REFERENCE_SAMPLES_PER_WAVELENGTH = 16
_REFERENCE_PAD = 2.0e-6               # m zeros around the window (no wrap of the trigonometric interpolation)


# ---- CPU check of the analytic fields ----
def _curl(function, points, step):
    """Central-difference curl (p, 3) of the vector field function(points) -> (p, 3) complex."""
    derivatives = []
    for axis in range(3):
        offset = np.zeros(3)
        offset[axis] = step
        derivatives.append((function(points + offset) - function(points - offset)) / (2.0 * step))
    d = derivatives   # d[axis][:, component]
    return np.stack((d[1][:, 2] - d[2][:, 1], d[2][:, 0] - d[0][:, 2], d[0][:, 1] - d[1][:, 0]), axis=1)


def _frame_errors(beam_frame):
    """Largest deviation of the frame from orthonormal right-handed and from the documented axes conventions."""
    errors = []
    for normal_axis, sign, tilt, azimuth, psi in ((2, 1, 0.0, 0.0, 0.0), (0, -1, 12.0, 30.0, 40.0),
                                                  (1, 1, 60.0, -100.0, 90.0)):
        frame = beam_frame(normal_axis, sign, (0.0, 0.0, 0.0), tilt, azimuth, psi)
        basis = np.stack((frame.pol, frame.e2, frame.k))
        errors.append(float(np.max(np.abs(basis @ basis.T - np.eye(3)))))
        errors.append(abs(float(np.linalg.det(basis)) - 1.0))
        errors.append(abs(float(frame.k[normal_axis]) - sign * math.cos(math.radians(tilt))))
    straight = beam_frame(2, 1, (0.0, 0.0, 0.0))
    turned = beam_frame(2, 1, (0.0, 0.0, 0.0), polarization_deg=90.0)
    errors.append(float(np.max(np.abs(straight.pol - np.array([1.0, 0.0, 0.0])))))   # psi 0: E along +u = +x
    errors.append(float(np.max(np.abs(turned.pol - np.array([0.0, 1.0, 0.0])))))     # psi 90: along +v = +y
    return max(errors)


def _check_beam_fields(results_by_name):
    """Frame, Lax residual, Gouy phase, power, paraxial vs Debye and mirror rules (module constants)."""
    from ...solvers.sparse_direct import scipy_available
    from .gaussian_beam3d import beam_frame, beam_profile, mirror_issue
    errors, tolerances, details = {}, {}, {}
    errors['frame'], tolerances['frame'] = _frame_errors(beam_frame), _EXACT_TOLERANCE

    # Lax residual: the first-order paraxial field leaves curl E + j omega mu H = j k g [x y pol + (y^2 - x^2) / 2 e2]
    # / q^2 and eta (curl H - j omega eps E) = j k g [(y^2 - x^2) / 2 pol - x y e2] / q^2 (beam coordinates)
    index, waist = 1.5, 1.2e-6
    impedance, omega = float(ETA0) / index, 2.0 * math.pi * float(C0) / _WAVELENGTH
    frame = beam_frame(1, -1, (0.3e-6, -0.2e-6, 0.5e-6), 12.0, 30.0, 40.0)
    profile = beam_profile('gaussian', frame, omega, index, impedance, waist=waist)
    k, z_r = profile.wavenumber, profile.rayleigh_range
    transverse = np.linspace(-1.5, 1.5, 7) * waist
    offsets = []
    for zeta in (-z_r, 0.0, 0.5 * z_r):
        for x_b in transverse:
            for y_b in transverse:
                offsets.append(x_b * frame.pol + y_b * frame.e2 + zeta * frame.k)
    points = frame.focus + np.array(offsets)
    x_b, y_b, zeta = frame.coordinates(points)
    q = zeta + 1j * z_r
    g = (1j * z_r / q) * np.exp(-1j * k * (x_b ** 2 + y_b ** 2) / (2.0 * q) - 1j * k * zeta)
    factor = (1j * k * g / q ** 2)[:, None]
    predicted_e = factor * ((x_b * y_b)[:, None] * frame.pol + (0.5 * (y_b ** 2 - x_b ** 2))[:, None] * frame.e2)
    predicted_h = factor * ((0.5 * (y_b ** 2 - x_b ** 2))[:, None] * frame.pol - (x_b * y_b)[:, None] * frame.e2)
    electric, magnetic = profile.fields(points)
    residual_e = _curl(lambda p: profile.fields(p)[0], points, _FD_STEP) + 1j * k * impedance * magnetic
    residual_h = impedance * (_curl(lambda p: profile.fields(p)[1], points, _FD_STEP) - 1j * k / impedance * electric)
    errors['curl_e'] = float(np.max(np.abs(residual_e - predicted_e))) / k
    errors['curl_h'] = float(np.max(np.abs(residual_h - predicted_h))) / k
    tolerances['curl_e'] = tolerances['curl_h'] = _RESIDUAL_TOLERANCE
    details['lax_residual_over_k'] = float(np.max(np.abs(predicted_e))) / k

    # Gouy phase and waist on the axis: E . pol = w0 / w(zeta) exp(-j k zeta + j atan(zeta / z_R))
    zetas = np.linspace(-2.0, 2.0, 9) * z_r
    axis_points = frame.focus + zetas[:, None] * frame.k
    on_axis = profile.fields(axis_points)[0] @ frame.pol
    expected = np.exp(-1j * k * zetas + 1j * np.arctan(zetas / z_r)) / np.sqrt(1.0 + (zetas / z_r) ** 2)
    errors['gouy'], tolerances['gouy'] = float(np.max(np.abs(on_axis - expected))), _EXACT_TOLERANCE

    # power through a beam-normal plane: integral of 1/2 Re(E x H*) . k = pi w0^2 / (4 eta) at every zeta
    width = waist * math.sqrt(1.0 + 0.49)
    grid = np.linspace(-6.0, 6.0, 481) * width
    spacing = grid[1] - grid[0]
    plane = (frame.focus + 0.7 * z_r * frame.k + grid[:, None, None] * frame.pol
             + grid[None, :, None] * frame.e2).reshape(-1, 3)
    electric, magnetic = profile.fields(plane)
    flux = 0.5 * float(np.sum(np.real(np.cross(electric, np.conj(magnetic))) @ frame.k)) * spacing ** 2
    expected_power = math.pi * waist ** 2 / (4.0 * impedance)
    errors['power'], tolerances['power'] = abs(flux / expected_power - 1.0), _EXACT_TOLERANCE

    # paraxial vs Debye: an underfilled pupil (f0 0.4 x NA 0.25) is a gaussian of waist 2 / (k f0 sin_max)
    if scipy_available():
        aperture, fill = 0.25, 0.4
        debye_frame = beam_frame(2, 1, (0.0, 0.0, 0.0), 8.0, 45.0, 20.0)
        focused = beam_profile('focused', debye_frame, omega, 1.0, float(ETA0), numerical_aperture=aperture,
                               fill_factor=fill)
        waist_d = 2.0 / (focused.wavenumber * fill * aperture)
        paraxial = beam_profile('gaussian', debye_frame, omega, 1.0, float(ETA0), waist=waist_d)
        offsets = [np.zeros(3)]
        for zeta in (-0.5 * paraxial.rayleigh_range, 0.0, paraxial.rayleigh_range / 3.0):
            for x_b in np.linspace(-1.5, 1.5, 5) * waist_d:
                for y_b in np.linspace(-1.5, 1.5, 5) * waist_d:
                    offsets.append(x_b * debye_frame.pol + y_b * debye_frame.e2 + zeta * debye_frame.k)
        points = np.array(offsets)
        debye_e, debye_h = focused.fields(points)
        gauss_e, gauss_h = paraxial.fields(points)
        scale = complex(debye_e[0] @ debye_frame.pol)
        difference = max(float(np.max(np.abs(debye_e / scale - gauss_e))),
                         float(np.max(np.abs(debye_h / scale - gauss_h))) * float(ETA0))
        errors['debye_vs_paraxial'], tolerances['debye_vs_paraxial'] = difference, _DEBYE_TOLERANCE
        details['debye_waist'] = waist_d
    else:
        details['debye_vs_paraxial'] = 'skipped: scipy is not installed'

    # mirror rules: E along the normal needs antisymmetric, E in the plane symmetric, a tilt across it is refused
    straight = beam_frame(2, 1, (0.0, 0.0, 1e-6))
    tilted = beam_frame(2, 1, (0.0, 0.0, 1e-6), 5.0, 0.0, 0.0)
    rules = ((straight, 'x_lo', -1, True), (straight, 'x_lo', 1, False), (straight, 'y_lo', 1, True),
             (straight, 'y_lo', -1, False), (tilted, 'x_lo', -1, False), (tilted, 'y_lo', 1, True))
    wrong = [f'{face} sign {sign}' for frame_, face, sign, allowed in rules
             if (mirror_issue(frame_, face, sign, 0.0, 50e-9) is None) != allowed]
    errors['mirror_rules'], tolerances['mirror_rules'] = float(len(wrong)), 0.5
    details['mirror_rule_failures'] = wrong
    return tolerance_units_result(errors, tolerances, details)


# ---- model runs ----
def _beam_spec(title, profile, cell, half, length, source_z, focus_z, layers, fluxes, duration, beam_values,
               mirror=False, refine=None):
    """Vacuum box (CPML, or x_lo antisymmetric / y_lo symmetric mirrors with the focus on their corner line) with a +z
    beam source, flux planes `fluxes` and DFT layers `layers` at the carrier wavelength."""
    width = half if mirror else 2.0 * half
    centre = 0.0 if mirror else half
    settings = {'pml_cells': 10}
    if mirror:
        settings.update(bc_x_lo='antisymmetric', bc_y_lo='symmetric')
    source = {'direction': '+z', 'position': source_z, 'focus_x': centre, 'focus_y': centre, 'focus_z': focus_z,
              'tilt_angle': 0.0, 'tilt_azimuth': 0.0, 'polarization_angle': 0.0, 'waveform': 'gaussian',
              'wavelength': _WAVELENGTH, 'bandwidth': 0.3, 'power': 1.0, **beam_values}
    features = [FeatureSpec('beam', f'{profile}_beam_source', [], source)]
    features += [FeatureSpec(name, 'flux_plane', [], {'normal': 'z', 'position': z, **_BAND})
                 for name, z in fluxes.items()]
    features += [FeatureSpec(name, 'dft_plane', [], {'position': z, **_BAND}) for name, z in layers.items()]
    geometry, mesh = [], MeshSpec(mode='uniform', dx=cell)
    if refine is not None:
        (low, high), fine_cell = refine
        geometry = [GeometrySpec('fine', 'box', {'x0': low, 'y0': 0.0, 'z0': 0.0, 'x1': high, 'y1': width,
                                                 'z1': length})]
        mesh = MeshSpec(mode='nonuniform', dx=cell, refinements=[RefinementSpec('fine', cell, 0.0, dx_x=fine_cell)])
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=width, size_y=width, size_z=length),
        geometry=geometry,
        physics=[PhysicsSpec(_PHYSICS_NAME, _PHYSICS_TYPE, settings=settings, features=features)],
        mesh=mesh,
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}))


_GB_RUNS = {   # run: (beam values beyond the waist, mirror, x refinement)
    # tilt, both polarisations and the x grading share one run (a fault in any shows in its power / pattern items);
    # normal incidence, E_x, uniform cells is the mirror run's (its unfolded reference is the full window's)
    'tilted_graded': ({'tilt_angle': _GB_TILT, 'polarization_angle': _GB_POLARIZATION}, False,
                      (_GB_FINE, _GB_FINE_CELL)),
    'mirror': ({}, True, None),
}


def gaussian_beam_specs():
    """The _GB_RUNS models of em3d_gaussian_beam."""
    return {run: _beam_spec(f'Self-test: 3D Gaussian beam source ({run})', 'gaussian', _GB_CELL, _GB_HALF, _GB_LENGTH,
                            _GB_SOURCE_Z, _GB_FOCUS_Z, _GB_LAYERS, _GB_FLUX, _GB_DURATION,
                            {'waist_radius': _GB_WAIST, **values}, mirror=mirror, refine=refine)
            for run, (values, mirror, refine) in _GB_RUNS.items()}


def focused_beam_specs():
    """The em3d_focused_beam model."""
    return {'run': _beam_spec('Self-test: 3D focused beam source', 'focused', _FB_CELL, _FB_HALF, _FB_LENGTH,
                              _FB_SOURCE_Z, _FB_FOCUS_Z, _FB_LAYERS, _FB_FLUX, _FB_DURATION,
                              {'numerical_aperture': _FB_APERTURE, 'fill_factor': _FB_FILL})}


def _forward_reference(profile, plane_z, bounds, heights, xs, ys):
    """(unit power [W], [(len(xs), len(ys)) |E|^2 per height]) of the exact vacuum continuation of the unit beam's
    tangential E, H on the plane z = plane_z inside bounds ((x_lo, x_hi), (y_lo, y_hi)) [m] (zero outside, as the
    injection): per plane wave K (fields ~ e^{-j K.r}) the forward part E_F = (E_t + M^-1 H_t) / 2, M^-1 = eta /
    (k K_z) [[K_x K_y, K_y^2 + K_z^2], [-(K_x^2 + K_z^2), -K_x K_y]] (the backward wave has H_t = -M E_t), propagated by
    e^{-j K_z dz}, evanescent parts dropped; unit power = the window flux of the injected fields (the source's
    normalisation)."""
    k, eta = profile.wavenumber, profile.impedance
    target = 2.0 * math.pi / k / _REFERENCE_SAMPLES_PER_WAVELENGTH

    def samples(low, high):
        span = high - low + 2.0 * _REFERENCE_PAD
        count = int(math.ceil(span / target))
        count += count % 2
        return low - _REFERENCE_PAD + (np.arange(count) + 0.5) * span / count, span / count

    (x_lo, x_hi), (y_lo, y_hi) = bounds
    sx, hx = samples(x_lo, x_hi)
    sy, hy = samples(y_lo, y_hi)
    points = np.empty((sx.size, sy.size, 3))
    points[..., 0], points[..., 1], points[..., 2] = sx[:, None], sy[None, :], plane_z
    electric, magnetic = profile.fields(points.reshape(-1, 3))
    inside = (((sx >= x_lo) & (sx <= x_hi))[:, None] & ((sy >= y_lo) & (sy <= y_hi))[None, :]).ravel()
    electric, magnetic = electric * inside[:, None], magnetic * inside[:, None]
    ex, ey = (electric[:, axis].reshape(sx.size, sy.size) for axis in (0, 1))
    hx_, hy_ = (magnetic[:, axis].reshape(sx.size, sy.size) for axis in (0, 1))
    unit_power = 0.5 * float(np.sum(np.real(ex * np.conj(hy_) - ey * np.conj(hx_)))) * hx * hy
    kx, ky = 2.0 * np.pi * np.fft.fftfreq(sx.size, hx), 2.0 * np.pi * np.fft.fftfreq(sy.size, hy)
    analysis_x, analysis_y = np.exp(1j * np.outer(kx, sx)), np.exp(1j * np.outer(ky, sy))
    ex, ey, hx_, hy_ = (analysis_x @ values @ analysis_y.T for values in (ex, ey, hx_, hy_))
    grid_x, grid_y = np.meshgrid(kx, ky, indexing='ij')
    transverse = grid_x ** 2 + grid_y ** 2
    propagating = transverse < k * k * (1.0 - 1e-12)
    kz = np.sqrt(np.where(propagating, k * k - transverse, 1.0))
    scale = eta / (k * kz)
    forward_x = 0.5 * (ex + scale * (grid_x * grid_y * hx_ + (grid_y ** 2 + kz ** 2) * hy_)) * propagating
    forward_y = 0.5 * (ey + scale * (-(grid_x ** 2 + kz ** 2) * hx_ - grid_x * grid_y * hy_)) * propagating
    forward_z = -(grid_x * forward_x + grid_y * forward_y) / kz
    synthesis_x = np.exp(-1j * np.outer(np.asarray(xs, dtype=np.float64), kx))
    synthesis_y = np.exp(-1j * np.outer(np.asarray(ys, dtype=np.float64), ky))
    intensities = []
    for height in heights:
        phase = np.exp(-1j * kz * (float(height) - plane_z)) * propagating
        intensities.append(sum(np.abs(synthesis_x @ (component * phase) @ synthesis_y.T) ** 2
                               for component in (forward_x, forward_y, forward_z)) / (sx.size * sy.size) ** 2)
    return unit_power, intensities


def _run_errors(results, profile, frame_values, bounds, plane_z, layers, cell_z):
    """{power, leakage, pattern, scale} errors and details of one run (+z beam of 1 W). The reference maps share one
    least-squares scale s per run (pattern = relative L2 after it); a Yee wave of the flux planes' power holds 1 /
    (cos(k dz / 2) cos(omega dt / 2)) of the continuum |E|^2 (the flux averages E over two layers, the source
    normalises to it), so scale = |s cos(k dz / 2) - 1| (the time factor, ~0.4 %, stays in)."""
    flux = {name: float(np.asarray(results.result(_PHYSICS_NAME, name).get('power_per_cw'), dtype=np.float64)[0])
            for name in ('upstream', 'downstream')}
    maps = {name: results.result(_PHYSICS_NAME, name, freq_index=0) for name in layers}
    first = maps[next(iter(layers))]
    if 'intensity_per_cw_factor' not in first:
        raise ValueError('the DFT layer result has no intensity_per_cw_factor (sources without one shared waveform?)')
    unit_power, references = _forward_reference(profile, plane_z, bounds, [maps[name]['z'] for name in layers],
                                                first['x_centers'], first['y_centers'])
    measured = {name: np.asarray(result['intensity'], dtype=np.float64) * float(result['intensity_per_cw_factor'][0])
                for name, result in maps.items()}
    expected = {name: reference / unit_power for name, reference in zip(layers, references)}   # 1 W
    scale = (sum(float(np.sum(measured[name] * expected[name])) for name in layers)
             / sum(float(np.sum(expected[name] ** 2)) for name in layers))
    patterns = {name: float(np.sqrt(np.sum((measured[name] - scale * expected[name]) ** 2)
                                    / np.sum((scale * expected[name]) ** 2))) for name in layers}
    peaks = {name: (float(measured[name].max()), float(expected[name].max())) for name in layers}
    table = results.result(_PHYSICS_NAME, 'beam')
    errors = {'power': abs(flux['downstream'] - 1.0), 'leakage': abs(flux['upstream']),
              'pattern': max(patterns.values()),
              'scale': abs(scale * math.cos(0.5 * profile.wavenumber * cell_z) - 1.0)}
    details = {'flux_per_cw': flux, 'pattern_errors': patterns, 'intensity_scale': scale,
               'peak_intensity_measured_expected': peaks,
               'source_table': dict(zip(table['columns'], np.asarray(table['rows'][0], dtype=np.float64).tolist())),
               'beam': frame_values}
    return errors, details


_RUN_TOLERANCES = {'power': _POWER_TOLERANCE, 'leakage': _LEAKAGE_TOLERANCE, 'pattern': _PATTERN_TOLERANCE,
                   'scale': _SCALE_TOLERANCE}


def _check_gaussian_beam(results_by_name):
    """Per run: downstream power, upstream leakage and the two DFT layers against the forward reference."""
    from .gaussian_beam3d import beam_frame, beam_profile
    omega = 2.0 * math.pi * float(C0) / _WAVELENGTH
    errors, tolerances, details = {}, {}, {}
    for run, (values, mirror, _) in _GB_RUNS.items():
        centre = 0.0 if mirror else _GB_HALF
        tilt, psi = values.get('tilt_angle', 0.0), values.get('polarization_angle', 0.0)
        frame = beam_frame(2, 1, (centre, centre, _GB_FOCUS_Z), tilt, 0.0, psi)
        profile = beam_profile('gaussian', frame, omega, 1.0, float(ETA0), waist=_GB_WAIST)
        bounds = ((centre - _GB_HALF, centre + _GB_HALF),) * 2   # the unfolded window of the mirror run
        run_errors, details[run] = _run_errors(results_by_name[run], profile, {'tilt': tilt, 'psi': psi}, bounds,
                                               _GB_SOURCE_Z, _GB_LAYERS, _GB_CELL)
        for item, error in run_errors.items():
            errors[f'{run}_{item}'], tolerances[f'{run}_{item}'] = error, _RUN_TOLERANCES[item]
    return tolerance_units_result(errors, tolerances, details)


def _check_focused_beam(results_by_name):
    """Downstream power, upstream leakage and the focal / far DFT layers against the forward Debye reference."""
    from .gaussian_beam3d import beam_frame, beam_profile
    omega = 2.0 * math.pi * float(C0) / _WAVELENGTH
    frame = beam_frame(2, 1, (_FB_HALF, _FB_HALF, _FB_FOCUS_Z))
    profile = beam_profile('focused', frame, omega, 1.0, float(ETA0), numerical_aperture=_FB_APERTURE,
                           fill_factor=_FB_FILL)
    run_errors, details = _run_errors(results_by_name['run'], profile, {'numerical_aperture': _FB_APERTURE,
                                                                        'fill_factor': _FB_FILL},
                                      ((0.0, 2.0 * _FB_HALF),) * 2, _FB_SOURCE_Z, _FB_LAYERS, _FB_CELL)
    return tolerance_units_result(run_errors, dict(_RUN_TOLERANCES), details)


_REFERENCE_TEXT = ('The reference is exact in the continuum: the angular spectrum of the injected tangential E, H on '
                   'the interface plane (unit beam, zero outside the window, unfolded over mirrors), its forward part '
                   'E_F = (E_t + M^-1 H_t) / 2 per plane wave, propagated by e^{-j K_z dz} and scaled to 1 W by the '
                   'window flux of the injected fields (the source normalisation), so neither the paraxial error of '
                   'the Gaussian (~1 / (k w0)^2) nor the truncation enters. The flux the plane carries is P_F - P_B '
                   'exactly, so the downstream power is 1 W plus the (second-order) backward leakage.')
_SCALE_TEXT = ('A Yee wave carrying the power a flux plane reads holds 1 / (cos(k dz / 2) cos(omega dt / 2)) of the '
               'continuum |E|^2 (the flux averages E over two layers and the E / H half step), and the source is '
               'normalised to that flux, so s ~ 1.016 here; the time factor (~0.4 %) stays in the scale item.')

BEAM_3D_CASES = (
    SelfTestCase(
        name='em3d_beam_fields',
        label='EM 3D: analytic Gaussian / focused beam fields (frame, Maxwell residual, Gouy, power, Debye)',
        description=('CPU check of gaussian_beam3d (no model run). Frame: orthonormal right-handed (pol, e2, k) with '
                     'k . n = sigma cos(tilt) for three frames, psi 0 / 90 at tilt 0 along +u / +v. Residual: at 147 '
                     'points (|x_b|, |y_b| <= 1.5 w0, zeta = -z_R, 0, z_R / 2) of a tilted beam (normal -y, tilt 12, '
                     'azimuth 30, psi 40 deg, w0 1.2 um, n 1.5, 1 um) the central-difference curl E + j omega mu H '
                     'and eta (curl H - j omega eps E) (step lambda / 400) must equal the first-order Lax residual j '
                     'k g [x y pol + (y^2 - x^2) / 2 e2] / q^2 and j k g [(y^2 - x^2) / 2 pol - x y e2] / q^2 (~6e-3 '
                     f'k), within {_RESIDUAL_TOLERANCE:g} k (difference error ~1e-4). Gouy: on-axis E . pol = w0 / '
                     'w exp(-j k zeta + j atan(zeta / z_R)) at |zeta| <= 2 z_R; power: the beam-normal plane flux = '
                     f'pi w0^2 / (4 eta) (tolerance {_EXACT_TOLERANCE:g}). Debye (scipy): NA 0.25, fill 0.4 (an '
                     'underfilled pupil: a gaussian of waist 2 / (k f0 sin_max), k w0 = 20) against the paraxial beam '
                     'of that waist at 76 points to 1.5 w0 and z_R / 2, both scaled by the Debye focus field, E and '
                     f'eta H, within {_DEBYE_TOLERANCE:g} (apodization and paraxial error ~3e-3; a wrong phase '
                     'convention, frame or longitudinal sign is O(0.1-1)). Mirror rules: six cases of '
                     'mirror_issue. error = the worst item in its own tolerance units, tolerance 1.'),
        specs=lambda: {},
        check=_check_beam_fields,
        max_wall_time=60.0),
    SelfTestCase(
        name='em3d_gaussian_beam',
        label='EM 3D: Gaussian beam source power, leakage and field maps (tilted and graded, mirrored)',
        description=(f'em_fdtd_3d vacuum box {2 * _GB_HALF * 1e6:g} x {2 * _GB_HALF * 1e6:g} x {_GB_LENGTH * 1e6:g} um '
                     f'({_GB_CELL * 1e9:g} nm cells, 10 CPML cells): gaussian_beam_source +z from z = '
                     f'{_GB_SOURCE_Z * 1e6:g} um, w0 {_GB_WAIST * 1e6:g} um (z_R 3.1 um), focus on the axis at z = '
                     f'{_GB_FOCUS_Z * 1e6:g} um, 1 W, gaussian 1 um, bandwidth 0.3, {_GB_DURATION * 1e15:g} fs. Runs: '
                     f'tilted_graded ({_GB_TILT:g} deg toward +x, polarisation {_GB_POLARIZATION:g} deg: s and p parts, '
                     f'x refined to {_GB_FINE_CELL * 1e9:g} nm in {_GB_FINE[0] * 1e6:g}-{_GB_FINE[1] * 1e6:g} um, '
                     'across the beam on the source plane), mirror (normal incidence, E_x, the quarter x, y >= 0 with '
                     'x_lo antisymmetric and y_lo symmetric, focus on their corner line). At 1 um per run: power_per_cw of a flux plane downstream (z 2.6 um) '
                     f'within {_POWER_TOLERANCE:g} of 1 W, of one upstream in the scattered field (z 0.15 um) below '
                     f'{_LEAKAGE_TOLERANCE:g} W, and the per-cw |E|^2 of DFT layers at the focus and z 2.5 um against '
                     f'the reference within {_PATTERN_TOLERANCE:g} relative L2 after one least-squares scale s per run '
                     '(Yee dispersion and the centre averaging ~1e-2; a wrong waist, focus, tilt direction or '
                     f'correction sign is >= 0.1), |s cos(k dz / 2) - 1| below {_SCALE_TOLERANCE:g}. {_SCALE_TEXT} '
                     f'{_REFERENCE_TEXT} error = the worst item in its own tolerance units, tolerance 1.'),
        specs=gaussian_beam_specs,
        check=_check_gaussian_beam,
        heavy=True),
    SelfTestCase(
        name='em3d_focused_beam',
        label='EM 3D: focused (Debye) beam source power, leakage and focal field map',
        description=(f'em_fdtd_3d vacuum box {2 * _FB_HALF * 1e6:g} x {2 * _FB_HALF * 1e6:g} x {_FB_LENGTH * 1e6:g} um '
                     f'({_FB_CELL * 1e9:g} nm cells, 10 CPML cells): focused_beam_source +z from z = '
                     f'{_FB_SOURCE_Z * 1e6:g} um, NA {_FB_APERTURE:g} (theta_max 53 deg), fill {_FB_FILL:g}, focus at '
                     f'z = {_FB_FOCUS_Z * 1e6:g} um, E along x, 1 W, gaussian 1 um, bandwidth 0.3, '
                     f'{_FB_DURATION * 1e15:g} fs. At 1 um: downstream power_per_cw (z 2.2 um) within '
                     f'{_POWER_TOLERANCE:g} of 1 W, upstream (z 0.16 um) below {_LEAKAGE_TOLERANCE:g} W, per-cw |E|^2 '
                     'of DFT layers at the focus (with its E_z lobes) and z 2.12 um against the reference within '
                     f'{_PATTERN_TOLERANCE:g} relative L2 after one least-squares scale s, |s cos(k dz / 2) - 1| below '
                     f'{_SCALE_TOLERANCE:g}. {_SCALE_TEXT} {_REFERENCE_TEXT} error = the worst item in its own '
                     'tolerance units, tolerance 1.'),
        specs=focused_beam_specs,
        check=_check_focused_beam,
        heavy=True),
)
