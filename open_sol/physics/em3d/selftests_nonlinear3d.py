"""Self-tests of nonlinear_medium and gain_medium in em_fdtd_3d (nonlinear3d, gain3d; CPU): a plane wave through a Kerr
+ two-photon slab for three axes and polarisations against a one-way wave calculation, the absorbed power, the energy
of a closed lossless box, a mirror half against the whole box, a z-uniform field against the 2D engine, the gain line
and the photon count of a pulse, the saturated populations, the model path and the refusals; cpu against gpu kernels
on a machine with a gpu."""
import copy
import math

import numpy as np

from ...core.constants import C0, EPS0, FACES_3D, HBAR, MU0
from ...model.schema import FREQUENCY_DOMAIN_STUDY, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, max_relative_error, skip_result
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from .selftests_tensor3d import _all_faces, _cubic, _dual_volumes

_E, _H = ('ex', 'ey', 'ez'), ('hx', 'hy', 'hz')
_WAVELENGTH = 1e-6

# ---- plane wave through a slab: a periodic 1 x 1 x n column, an E sheet in front, an E sample behind the slab ----
_CELL, _PML, _GAP = 20e-9, 15, 10        # m, cells, cells
_SLAB = 100                              # cells: 2 um
_INDEX = 2.0
_AMPLITUDE = 1e9 / math.sqrt(2.0)        # V/m in the background: I = n0 c eps0 A^2 / 2 = 1.33e15 W/m^2
_N2, _BETA = 3e-18, 7.5e-11              # m^2/W, m/W: beta I L ~ 0.2, k0 n2 I L ~ 0.05
_RAMP, _START, _PERIODS = 8, 15, 10      # periods: source ramp, start and length of the fit window
_WAVES = {   # propagation axis, complex amplitudes of the two transverse components (cyclic order)
    'z_linear': (2, (1.0, 0.0)),
    'x_oblique': (0, (math.cos(math.radians(30.0)), math.sin(math.radians(30.0)))),
    'y_circular': (1, (math.sqrt(0.5), 1j * math.sqrt(0.5))),   # constant |E|^2: 2/3 of a linear wave, no harmonics
}
_HARMONICS, _SAMPLES, _WAVE_STEPS = 9, 64, 200   # kept harmonics, samples per period, RK4 steps of _one_way_wave
_PHASE_RTOL = 0.03        # (k dz)^2 / 8 = 0.8 % of the added phase, the ramp's residue
_LOSS_RTOL = 0.02         # of 1 - T and of the absorbed power

# ---- closed boxes ----
_BOX = ([50e-9, 60e-9, 45e-9, 55e-9, 50e-9, 50e-9, 65e-9, 50e-9], [40e-9, 50e-9, 60e-9, 50e-9, 45e-9, 50e-9, 50e-9],
        [55e-9, 45e-9, 50e-9, 60e-9, 50e-9, 50e-9])   # graded cells [m]
_BOX_STEPS = 3000
_BOX_EPS, _BOX_FIELD, _BOX_STRENGTH = 2.0, 1e8, 0.02   # eps_r, V/m, chi3 E^2 / eps_r at that field
_ENERGY_BAND, _ENERGY_DRIFT = 5e-3, 5e-4   # oscillation ~ strength (omega dt)^2 / 12; no secular part
_MIRROR_STEPS = 150
_MIRROR_RTOL = 2e-4                        # float32 round-off of two runs
_PLANAR_STEPS, _PLANAR_RTOL = 200, 5e-4    # iteration error of both solvers ~ strength^3 omega dt, float32

# ---- gain ----
_LINEWIDTH, _DENSITY, _FRACTION, _TAU_21 = 1e14, 8e22, 0.5, 1e-9
_PULSE_FIELD = 2e6            # V/m: ~0.3 % of the inversion used
_LINE_RTOL, _PHOTON_RTOL = 0.01, 0.02
_SATURATION = {'tau_32': 2e-14, 'tau_21': 5e-14, 'tau_10': 2e-14, 'pump_rate': 1e13}
_SATURATION_FIELD = 2e5       # V/m: stimulated rate ~ 1 / tau_21
_SATURATION_DENSITY = 1e20    # 1/m^3: a pole term far below the time-step margin (the shares do not depend on it)
_SATURATION_RTOL = 0.02       # population pulsation at 2 omega ~ stimulated rate / omega

_MODEL_CELL, _MODEL_SIZE = 50e-9, 0.6e-6


class _Sheet:
    """Source: E of the cells at `index` += amplitude * waveform(t) (a current sheet), per component."""

    def __init__(self, index, drives):
        self.index, self.drives = index, drives   # {component: waveform(t)}

    def calibrate(self, engine):
        return

    def inject(self, fields, t):
        for name, waveform in self.drives.items():
            getattr(fields, name)[self.index] += np.float32(waveform(t))


def _physics(widths, faces, eps, npml=8, courant=None, backend='cpu'):
    """EMPhysics3D on the full-grid cell widths with a uniform eps_r."""
    from ...core.domain3d import Domain3D
    from .boundaries3d import BoundaryConfig3D
    from .physics3d import EMPhysics3D
    config = BoundaryConfig3D(faces, npml=npml)
    sides = config.npml_sides
    sizes = {f'size_{axis}': float(np.sum(cells[sides[f'{axis}_lo']:len(cells) - sides[f'{axis}_hi']]))
             for axis, cells in zip('xyz', widths)}
    domain = Domain3D.from_widths(*(np.asarray(cells) for cells in widths), sides, **sizes, boundary_config=config,
                                  courant=courant, backend=backend)
    domain.materials.add_properties({'eps_r': 1.0, 'sigma_e': 0.0, 'mu_r': 1.0})
    domain.materials.eps_r[...] = eps
    return EMPhysics3D(domain)


def _column(axis, eps):
    """(physics, grid index of cell n of the column, slab cells) of a periodic column along axis."""
    n = 2 * _PML + 3 * _GAP + _SLAB
    widths = [np.full(1, 1e-6) for _ in range(3)]
    widths[axis] = np.full(n, _CELL)
    name = 'xyz'[axis]
    faces = {**_all_faces('periodic'), f'{name}_lo': 'cpml', f'{name}_hi': 'cpml'}
    physics = _physics(widths, faces, eps, npml=_PML)

    def at(cells):
        return tuple(cells if other == axis else (slice(None) if isinstance(cells, slice) else 0)
                     for other in range(3))
    front = _PML + 2 * _GAP
    return physics, at, slice(front, front + _SLAB)


def _slab_mask(physics, at, slab):
    mask = np.zeros(physics.engine.shape, dtype=bool)
    mask[at(slab)] = True
    return mask


# ---- em3d_nonlinear_plane_wave ----
def _transmitted(axis, amplitudes, medium):
    """(complex amplitudes of the two transverse components behind the slab, absorbed power per area [W/m^2] or None,
    time step [s]) of the cw wave, over the fit window."""
    physics, at, slab = _column(axis, _INDEX ** 2)
    engine = physics.engine
    names = [_E[(axis + 1) % 3], _E[(axis + 2) % 3]]
    omega = 2.0 * math.pi * C0 / _WAVELENGTH
    period = _WAVELENGTH / C0
    step_field = 2.0 * _AMPLITUDE * C0 * engine.dt / (_INDEX * _CELL)   # a sheet of J radiates J Z / 2 both ways

    def waveform(amplitude):
        def value(t):
            ramp = min(t / (_RAMP * period), 1.0)
            return step_field * math.sin(0.5 * math.pi * ramp) ** 2 * (amplitude * np.exp(1j * omega * t)).real
        return value
    physics.sources.append(_Sheet(at(_PML + _GAP), {name: waveform(amplitude)
                                                    for name, amplitude in zip(names, amplitudes) if amplitude}))
    if medium:
        physics.add_nonlinear(_slab_mask(physics, at, slab), n2=_N2, tpa_beta=_BETA)
        engine.enable_q_accum = True
    physics.finalize()
    first, count = round(_START * period / engine.dt), round(_PERIODS * period / engine.dt)
    for _ in range(first):
        physics.step()
    if medium:
        engine.reset_q_accum()
    times, samples = np.empty(count), np.empty((2, count))
    probe = at(slab.stop + _GAP // 2)
    for index in range(count):
        physics.step()
        times[index] = engine.time
        samples[:, index] = [getattr(physics.fields, name)[probe] for name in names]
    basis = np.array([part(order * omega * times) for order in (1, 3) for part in (np.cos, np.sin)]
                     + [np.ones(count)]).T
    fit = np.linalg.lstsq(basis, samples.T, rcond=None)[0]
    absorbed = float(physics.take_absorbed_power().sum()) * _CELL if medium else None
    return fit[0] - 1j * fit[1], absorbed, engine.dt


def _one_way_wave(amplitudes, dt):
    """(complex amplitudes behind the slab over those in front, absorbed power per area [W/m^2]) of a forward wave with
    the real-field amplitudes `amplitudes` [V/m]: dE/dz = -(Z / 2) (J + dP/dt) + the grid's dispersion, all harmonics.
    The third harmonic (2 to 5 % here, nearly phase matched without material dispersion) acts back on the fundamental
    by some per cent, which phi = k0 n2 I L and T = 1 / (1 + beta I L) leave out."""
    omega, length = 2.0 * math.pi * C0 / _WAVELENGTH, _SLAB * _CELL
    impedance = 1.0 / (_INDEX * C0 * EPS0)
    chi3 = 4.0 / 3.0 * EPS0 * C0 * _INDEX ** 2 * _N2
    absorption = 2.0 / 3.0 * _BETA / impedance ** 2
    order = np.fft.fftfreq(_SAMPLES, 1.0 / _SAMPLES)
    kept = np.abs(order) <= _HARMONICS
    phases = 2.0 * math.pi * np.arange(_SAMPLES) / _SAMPLES
    grid_k = 2.0 / _CELL * np.arcsin(np.clip(_INDEX * _CELL / (C0 * dt) * np.sin(0.5 * order * omega * dt), -1.0, 1.0))
    mismatch = np.where(kept, grid_k - order * grid_k[1], 0.0)
    amplitudes = np.asarray(amplitudes, dtype=np.complex128)
    spectrum = np.fft.fft((amplitudes[:, None] * np.exp(1j * phases)).real, axis=1)
    response = -0.5 * impedance * (1j * order * omega * EPS0 * chi3 + absorption) * kept
    start = spectrum[:, 1].copy()

    def slope(values, z):
        turn = np.exp(-1j * mismatch * z)
        field = np.fft.ifft(values * turn, axis=1).real
        square = np.sum(field ** 2, axis=0)
        return response * np.fft.fft(square * field, axis=1) / turn, absorption * float(np.mean(square ** 2))
    step, absorbed = length / _WAVE_STEPS, 0.0
    for index in range(_WAVE_STEPS):
        z = index * step
        k1, q1 = slope(spectrum, z)
        k2, q2 = slope(spectrum + 0.5 * step * k1, z + 0.5 * step)
        k3, q3 = slope(spectrum + 0.5 * step * k2, z + 0.5 * step)
        k4, q4 = slope(spectrum + step * k3, z + step)
        spectrum = spectrum + step / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        absorbed += step / 6.0 * (q1 + 2.0 * q2 + 2.0 * q3 + q4)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(start != 0.0, spectrum[:, 1] / start, 0.0), absorbed


def _check_plane_wave(results_by_name):
    checks = SubChecks()
    for name, (axis, amplitudes) in _WAVES.items():
        incident, _, _ = _transmitted(axis, amplitudes, medium=False)
        behind, absorbed, dt = _transmitted(axis, amplitudes, medium=True)
        ratios, expected_absorbed = _one_way_wave(incident, dt)
        power = np.abs(incident) ** 2
        checks.add_relative(f'{name}_transmission_loss', 1.0 - np.sum(np.abs(behind) ** 2) / np.sum(power),
                            1.0 - np.sum(np.abs(ratios) ** 2 * power) / np.sum(power), _LOSS_RTOL,
                            intensity=0.5 * _INDEX * C0 * EPS0 * float(np.sum(power)))
        for part, (value, reference) in enumerate(zip(behind, incident)):
            if abs(reference) > 1e-3 * _AMPLITUDE:
                checks.add_relative(f'{name}_kerr_phase_{part}', -np.angle(value / reference),
                                    -np.angle(ratios[part]), _PHASE_RTOL)
        checks.add_relative(f'{name}_absorbed_power', absorbed, expected_absorbed, _LOSS_RTOL)
    return checks.result()


# ---- em3d_nonlinear_energy ----
def _smooth_field(shape, rng):
    """Smooth random start field of a pmc box: (E_x, E_y, E_z) with the normal component 0 on the walls."""
    fields = []
    for axis in range(3):
        value = rng.uniform(0.6, 1.0)
        for other, count in enumerate(shape):
            rows = np.arange(count)
            profile = (np.sin(math.pi * (rows + 1.0) / count) if other == axis
                       else 1.0 + rng.uniform(-0.3, 0.3) * np.cos(math.pi * (rows + 0.5) / count))
            value = value * profile.reshape([-1 if index == other else 1 for index in range(3)])
        fields.append(_BOX_FIELD * value / math.sqrt(3.0))
    return fields


def _kerr_index(strength):
    """n2 of a medium whose chi3 E^2 / eps_r equals strength at _BOX_FIELD (chi3 = (4/3) eps0 c eps_r n2)."""
    return 0.75 * strength / (EPS0 * C0 * _BOX_FIELD ** 2)


def _start(physics, fields):
    for name, values in zip(_E, fields):
        getattr(physics.fields, name)[...] = physics.domain.xp.asarray(values, dtype=np.float32)
    if physics.engine.nonlinear is not None:
        physics.engine.nonlinear.polarize(physics.engine)


def _check_energy(results_by_name):
    checks, rng = SubChecks(), np.random.default_rng(11)
    shape = tuple(len(cells) for cells in _BOX)
    physics = _physics(_BOX, _all_faces('pmc'), _BOX_EPS)
    mask = np.zeros(shape, dtype=bool)
    mask[2:6, 1:5, 2:5] = True
    mask[2, 1, 2] = False
    n2 = _kerr_index(_BOX_STRENGTH)
    physics.add_nonlinear(mask, n2=n2)
    physics.finalize()
    _start(physics, _smooth_field(shape, rng))
    engine, fields = physics.engine, physics.fields
    chi3 = 4.0 / 3.0 * EPS0 * C0 * n2 * _BOX_EPS * mask
    volumes = np.einsum('i,j,k->ijk', *(np.asarray(cells) for cells in _BOX))
    duals = _dual_volumes(engine)
    # H edges: dual lengths across the edge, the cell width along it (pmc walls: tangential H 0 on the last rows)
    links = [0.5 * (np.asarray(cells) + np.append(cells[1:], cells[-1])) for cells in _BOX]
    edges = np.concatenate([np.einsum('i,j,k->ijk', *(np.asarray(_BOX[other]) if other == axis else links[other]
                                                      for other in range(3))).ravel() for axis in range(3)])

    def stacked(names):
        return np.concatenate([getattr(fields, name).ravel() for name in names]).astype(np.float64)

    def energy():
        """U(E^n) of the nonlinear3d header + mu0 H^{n-1/2} H^{n+1/2} / 2, advancing one step."""
        electric, before = stacked(_E), stacked(_H)
        intensity = np.zeros(shape)
        for axis, name in enumerate(_E):
            square = getattr(fields, name).astype(np.float64) ** 2
            lower = np.zeros(shape)
            lower[tuple(slice(1, None) if other == axis else slice(None) for other in range(3))] = square[
                tuple(slice(0, -1) if other == axis else slice(None) for other in range(3))]
            intensity += 0.5 * (square + lower)
        total = 0.5 * EPS0 * _BOX_EPS * float(duals @ electric ** 2)
        total += 0.25 * EPS0 * float(np.sum(volumes * chi3 * intensity ** 2))
        physics.step()
        return total + 0.5 * MU0 * float(edges @ (before * stacked(_H)))
    energies = np.array([energy() for _ in range(_BOX_STEPS)])
    start, quarter = energies[0], _BOX_STEPS // 4
    checks.add_error('energy_band', np.abs(energies / start - 1.0).max(), _ENERGY_BAND)
    checks.add_error('energy_drift', abs(energies[-quarter:].mean() - energies[:quarter].mean()) / start,
                     _ENERGY_DRIFT)
    checks.add_bound('response_present', float(engine.nonlinear.index.max()) / _BOX_EPS, 0.1 * _BOX_STRENGTH,
                     at_least=True)
    _check_mirrors(checks)
    return checks.result(steps=_BOX_STEPS)


def _media_box(shape, faces, eps, mask, backend='cpu'):
    """A box with Kerr, two-photon and carrier response and a gain line on the same cells, absorption tracked."""
    physics = _physics(_cubic(shape), faces, eps, backend=backend)
    mask = physics.domain.xp.asarray(mask)
    physics.add_nonlinear(mask, n2=_kerr_index(_BOX_STRENGTH), tpa_beta=2e-10, carrier_lifetime=1e-13,
                          fca_cross_section=1e-18, fcd_coefficient=1e-24, pump_wavelength=_WAVELENGTH)
    physics.add_gain(mask, wavelength=_WAVELENGTH, linewidth=_LINEWIDTH, density=1e23, tau_21=1e-10,
                     initial_upper_fraction=0.3)
    physics.engine.enable_q_accum = True
    physics.finalize()
    return physics


def _media_state(physics, window=()):
    """Host arrays compared between two runs of _media_box: E, absorbed energy, carriers, inversion (cells window)."""
    from ...core.backend import to_host
    engine = physics.engine
    grids = {name: getattr(physics.fields, name) for name in _E}
    grids['absorbed'] = engine.q_grid(engine.q_accum)
    for name, box, values in (('carriers', engine.nonlinear.box, engine.nonlinear.density),
                              ('inversion', engine.gain_media[0].region.box, engine.gain_media[0].inversion())):
        grids[name] = physics.domain.xp.zeros(engine.shape)
        grids[name][box] = values
    return {name: np.asarray(to_host(values), dtype=np.float64)[window] for name, values in grids.items()}


def _check_mirrors(checks):
    """The upper half of a box behind a mirror plane against the whole box with an E-even / E-odd field."""
    count = 12   # cells along x of the whole box; its middle face is face 5
    shape, faces = (count, 5, 6), _all_faces('pmc')
    mask = np.zeros(shape, dtype=bool)
    mask[3:9, 1:4, 2:5] = True
    centres, planes = np.arange(count) - 5.5, np.arange(count) - 5.0
    across = np.cos(math.pi * (np.arange(5) + 0.5) / 5)[None, :, None]
    along = 1.0 + 0.5 * np.cos(math.pi * (np.arange(6) + 0.5) / 6)[None, None, :]
    for kind, tangential, normal in (
            ('symmetric', np.cos(2.0 * math.pi * centres / count), np.sin(2.0 * math.pi * planes / count)),
            ('antisymmetric', np.sin(math.pi * centres / count), np.cos(math.pi * planes / count))):
        scale = 0.5 * _BOX_FIELD
        start = [scale * normal[:, None, None] * np.ones(shape) * along,
                 scale * tangential[:, None, None] * np.sin(math.pi * np.arange(1, 6) / 5)[None, :, None] * along,
                 scale * tangential[:, None, None] * across * np.sin(math.pi * np.arange(1, 7) / 6)[None, None, :]]
        whole = _media_box(shape, faces, _BOX_EPS, mask)
        half = _media_box((count // 2 + 1, *shape[1:]), {**faces, 'x_lo': kind}, _BOX_EPS, mask[count // 2 - 1:])
        _start(whole, start)
        _start(half, [values[count // 2 - 1:] for values in start])
        for _ in range(_MIRROR_STEPS):
            whole.step()
            half.step()
        expected = _media_state(whole, slice(count // 2, None))
        measured = _media_state(half, slice(1, None))
        for name, values in expected.items():
            checks.add_error(f'{kind}_half_{name}', max_relative_error(measured[name], values), _MIRROR_RTOL,
                             peak=float(np.abs(values).max()))


# ---- em3d_nonlinear_planar ----
def _check_planar(results_by_name):
    """E_z uniform along z: the 3D engine on one long periodic cell against em_fdtd_ez, both media on the same cells."""
    from ...core.domain import Domain
    from ..em import EMPhysics
    from ..em.boundaries import BoundaryConfig
    checks = SubChecks()
    shape, courant = (14, 11), 0.7
    widths = tuple(np.full(count, 25e-9) for count in shape)
    x, y = np.meshgrid(*(np.arange(count) / count for count in shape), indexing='ij')
    start = 0.7 * _BOX_FIELD * (np.cos(2.0 * math.pi * x) + 0.4 * np.sin(2.0 * math.pi * (x + y)))
    mask = np.zeros(shape, dtype=bool)
    mask[3:14, 2:8] = True
    medium = dict(n2=_kerr_index(_BOX_STRENGTH), tpa_beta=2e-10, carrier_lifetime=1e-13,
                  fca_cross_section=1e-18, fcd_coefficient=1e-24, pump_wavelength=_WAVELENGTH)
    config = BoundaryConfig('periodic', 'periodic', 'periodic', 'periodic')
    planar = EMPhysics(Domain.from_widths(*widths, courant=courant, backend='cpu'), 'ez', boundary_config=config)
    planar.domain.materials.eps_r[...] = _BOX_EPS
    planar.materials_changed(('eps_r',))
    planar.engine.add_nonlinear(mask, **medium)
    planar.finalize()
    planar.fields.ez[...] = start
    solid = _physics((*widths, np.full(1, 1e-3)), _all_faces('periodic'), _BOX_EPS, courant=courant)
    solid.add_nonlinear(mask[:, :, None], **medium)
    solid.finalize()
    _start(solid, [np.zeros((*shape, 1)), np.zeros((*shape, 1)), start[:, :, None]])
    checks.add_relative('same_time_step', solid.engine.dt, float(planar.engine.dt), 1e-6)
    linear = _physics((*widths, np.full(1, 1e-3)), _all_faces('periodic'), _BOX_EPS, courant=courant)
    linear.finalize()
    _start(linear, [np.zeros((*shape, 1)), np.zeros((*shape, 1)), start[:, :, None]])
    for _ in range(_PLANAR_STEPS):
        planar.step()
        solid.step()
        linear.step()
    reference = np.asarray(planar.fields.ez, dtype=np.float64)
    checks.add_error('ez', max_relative_error(solid.fields.ez[:, :, 0].astype(np.float64), reference), _PLANAR_RTOL)
    checks.add_error('carriers', max_relative_error(solid.renderer().device_field('carrier_density')[:, :, 0],
                                                    planar.engine.nonlinear.carrier_density()), _PLANAR_RTOL)
    checks.add_bound('media_matter', max_relative_error(linear.fields.ez[:, :, 0].astype(np.float64), reference),
                     20.0 * _PLANAR_RTOL, at_least=True)
    return checks.result()


# ---- em3d_gain_line ----
def _gain_pulse(axis, component, gain):
    """(dt, times, samples behind the slab, physics) of a weak pulse at the line centre."""
    physics, at, slab = _column(axis, 1.0)
    engine = physics.engine
    omega, width, delay = 2.0 * math.pi * C0 / _WAVELENGTH, 8e-15, 30e-15
    step_field = 2.0 * _PULSE_FIELD * C0 * engine.dt / _CELL
    physics.sources.append(_Sheet(at(_PML + _GAP), {component: lambda t: step_field * math.exp(
        -((t - delay) / width) ** 2) * math.cos(omega * (t - delay))}))
    if gain:
        physics.add_gain(_slab_mask(physics, at, slab), wavelength=_WAVELENGTH, linewidth=_LINEWIDTH, density=_DENSITY,
                         tau_21=_TAU_21, initial_upper_fraction=_FRACTION)
    physics.finalize()
    steps = round(260e-15 / engine.dt)
    samples = np.empty(steps)
    probe = at(slab.stop + _GAP // 2)
    for index in range(steps):
        physics.step()
        samples[index] = getattr(physics.fields, component)[probe]
    return engine.dt, (np.arange(steps) + 1.0) * engine.dt, samples, physics


def _check_gain_line(results_by_name):
    from ..em.solvers.fdtd_gain import gain_coupling
    checks = SubChecks()
    omega_a = 2.0 * math.pi * C0 / _WAVELENGTH
    for axis, component in ((2, 'ex'), (0, 'ez')):
        label = f"{'xyz'[axis]}_{component}"
        dt, times, reference, _ = _gain_pulse(axis, component, gain=False)
        _, _, samples, physics = _gain_pulse(axis, component, gain=True)
        omegas = omega_a + _LINEWIDTH * np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        kernel = np.exp(-1j * np.outer(omegas, times))
        measured = np.log(np.abs((kernel @ samples) / (kernel @ reference)))
        # the leap-frog line: chi of the recursion dP(n+1) = (1 + damping) dP(n) - restoring P(n) + drive E(n), then
        # sin(k d / 2) / d = sqrt(1 + chi) sin(omega dt / 2) / (c dt)
        denominator = 1.0 + 0.5 * _LINEWIDTH * dt
        z = np.exp(1j * omegas * dt)
        drive = -gain_coupling(_WAVELENGTH, _TAU_21) * _DENSITY * _FRACTION * dt ** 2 / denominator / EPS0
        recursion = (z - 1.0) - (1.0 - _LINEWIDTH * dt / denominator) * (1.0 - 1.0 / z)
        chi = drive / (recursion + omega_a ** 2 * dt ** 2 / denominator)
        lattice = _CELL / (C0 * dt) * np.sin(0.5 * omegas * dt)
        wave_numbers = [2.0 / _CELL * np.arcsin(np.sqrt(1.0 + part) * lattice) for part in (chi, 0.0 * chi)]
        expected = np.imag(wave_numbers[0] - wave_numbers[1]) * _SLAB * _CELL
        checks.add_error(f'{label}_line', np.abs(measured - expected).max() / np.abs(expected).max(), _LINE_RTOL,
                         measured=measured.tolist(), expected=expected.tolist())
        checks.add_bound(f'{label}_amplifies', expected[2], 0.1, at_least=True)
        # photons: fluence gained = hbar omega_a x the electrons that left level 2 by stimulated emission
        gained = C0 * EPS0 * dt * float(np.sum(samples ** 2) - np.sum(reference ** 2))
        upper = physics.engine.gain_media[0].populations[2]
        spontaneous = _DENSITY * _FRACTION * math.exp(len(times) * math.log1p(-dt / _TAU_21))
        used = float(np.sum(spontaneous - upper[upper > 0.0])) * _CELL
        checks.add_relative(f'{label}_photons', used * HBAR * omega_a, gained, _PHOTON_RTOL)
    _check_saturation(checks)
    return checks.result()


def _check_saturation(checks):
    """Populations under an imposed cw field (one cell, no Maxwell step) against the steady four-level balance."""
    from ..em.solvers.fdtd_gain import gain_coupling
    omega = 2.0 * math.pi * C0 / _WAVELENGTH
    rate = gain_coupling(_WAVELENGTH, _SATURATION['tau_21']) * _SATURATION_FIELD ** 2 / (
        2.0 * _LINEWIDTH * HBAR * omega)   # line centre: E P' = kappa (N1 - N2) A^2 / (2 gamma)
    for name, amplitudes, share in (('along_x', (1.0, 0.0, 0.0), 1.0),
                                    ('oblique', (math.sqrt(1.0 / 3.0),) * 3, 1.0),
                                    ('circular', (0.0, 1.0, 1j), 2.0)):   # both components drive the same atoms
        physics = _physics(_cubic((1, 1, 1), _CELL), _all_faces('periodic'), 1.0)
        physics.add_gain(np.ones((1, 1, 1), dtype=bool), wavelength=_WAVELENGTH, linewidth=_LINEWIDTH,
                         density=_SATURATION_DENSITY, **_SATURATION)
        physics.finalize()
        engine, gain = physics.engine, physics.engine.gain_media[0]

        def impose(step):
            phase = np.exp(1j * omega * step * engine.dt)
            for field, amplitude in zip(_E, amplitudes):
                getattr(physics.fields, field)[...] = _SATURATION_FIELD * (amplitude * phase).real
        steps, window = round(3e-13 / engine.dt), round(5 * _WAVELENGTH / C0 / engine.dt)
        impose(0)
        mean = 0.0
        for step in range(steps):
            gain.drive(engine)
            impose(step + 1)
            gain.update_populations(engine)
            if step >= steps - window:
                mean += float(gain.inversion()[0, 0, 0]) / window
        pump, stimulated = _SATURATION['pump_rate'], share * rate
        lower = _SATURATION['tau_10'] * pump
        upper = (pump + stimulated * lower) / (1.0 / _SATURATION['tau_21'] + stimulated)
        ground = _SATURATION_DENSITY / (1.0 + lower + upper + _SATURATION['tau_32'] * pump)
        checks.add_relative(f'saturated_inversion_{name}', mean, (upper - lower) * ground, _SATURATION_RTOL,
                            stimulated_rate=stimulated)
        checks.add_relative(f'electrons_kept_{name}', sum(float(level.sum()) for level in gain.populations),
                            _SATURATION_DENSITY, 1e-9)


# ---- em3d_nonlinear_model ----
def _model_spec(feature_type, values, moment):
    return ModelSpec(
        title=f'Self-test: em_fdtd_3d closed box with a {feature_type}',
        domain=DomainSpec(size_x=_MODEL_SIZE, size_y=_MODEL_SIZE, size_z=_MODEL_SIZE),
        geometry=[GeometrySpec('source_point', 'point', {'x': 0.2e-6, 'y': 0.225e-6, 'z': 0.225e-6}),
                  GeometrySpec('block', 'box', {'x0': 0.25e-6, 'y0': 0.1e-6, 'z0': 0.1e-6, 'x1': 0.45e-6,
                                                'y1': 0.5e-6, 'z1': 0.5e-6})],
        materials=[MaterialSpec('glass', properties={'eps_r': 2.1}, selection=['all'])],
        physics=[PhysicsSpec('em', 'em_fdtd_3d', settings={**{f'bc_{face}': 'pec' for face in FACES_3D},
                                                           'track_absorption': True}, features=[
            FeatureSpec('dipole', 'dipole_source', ['source_point'],
                        {'dipole_axis': 'x', 'waveform': 'gaussian', 'wavelength': _WAVELENGTH, 'bandwidth': 1.0,
                         'current_moment': moment}),
            FeatureSpec('medium', feature_type, ['block'], values)])],
        mesh=MeshSpec(mode='uniform', dx=_MODEL_CELL),
        derived_values=[DerivedValueSpec(name, f'em_{name}', [], operation='max')
                        for name in ('carrier_density', 'population_inversion', 'absorbed_power')],
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': 2e-14}))


_KERR_VALUES = {'n2': 1e-18, 'tpa_beta': 5e-11, 'carrier_lifetime': 1e-12, 'fca_cross_section': 1e-21}
_GAIN_VALUES = {'wavelength': _WAVELENGTH, 'linewidth': _LINEWIDTH, 'density': 1e24, 'initial_upper_fraction': 0.5}


def _model_specs():
    return {'nonlinear': _model_spec('nonlinear_medium', _KERR_VALUES, 1e-9),
            'gain': _model_spec('gain_medium', _GAIN_VALUES, 1e-14)}


def _check_model(results_by_name):
    checks = SubChecks()
    derived = {name: {key: float(value) for key, value in run.summary()['derived'].items()}
               for name, run in results_by_name.items()}
    checks.add('carriers_and_absorption', derived['nonlinear']['carrier_density'] > 0.0
               and derived['nonlinear']['absorbed_power'] > 0.0, derived['nonlinear'])
    checks.add_relative('inversion', derived['gain']['population_inversion'], 5e23, 1e-3)
    checks.add('gain_not_absorbed', derived['gain']['absorbed_power'] == 0.0, derived['gain'])
    _check_validation(checks)
    _check_backstops(checks)
    return checks.result()


def _check_validation(checks):
    from ...model.validate import validate

    def errors(feature_type, values, change=None):
        spec = copy.deepcopy(_model_spec(feature_type, values, 1e-12))
        if change is not None:
            change(spec)
        return [issue.message for issue in validate(spec) if issue.level == 'error']

    def bloch(axis):
        def change(spec):
            spec.physics[0].settings.update({f'bc_{axis}_lo': 'periodic', f'bc_{axis}_hi': 'periodic',
                                             f'bloch_k{axis}': 1e6, 'track_absorption': False})
        return change

    def harmonic(spec):
        spec.study = StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelength': _WAVELENGTH})
    for feature_type, values in (('nonlinear_medium', _KERR_VALUES), ('gain_medium', _GAIN_VALUES)):
        messages = errors(feature_type, values)
        checks.add(f'{feature_type}_valid', not messages, messages)
        for name, text, change in (('bloch_x', 'Bloch wave vector', bloch('x')),
                                   ('bloch_z', 'Bloch wave vector', bloch('z')),
                                   ('frequency_domain', 'superposition', harmonic)):
            messages = errors(feature_type, values, change)
            checks.add(f'{feature_type}_refuses_{name}', any(text in message for message in messages), messages)
    messages = errors('gain_medium', {**_GAIN_VALUES, 'linewidth': 0.0})
    checks.add('gain_medium_refuses_zero_linewidth', bool(messages), messages)
    messages = errors('nonlinear_medium', {**_KERR_VALUES, 'd_eff': 1e-12})
    checks.add('nonlinear_medium_has_no_d_eff', bool(messages), messages)


def _check_backstops(checks):
    """The refusals of the build and of the run; n0^2 of a dispersive material."""
    from ..em.materials import LorentzPole
    from .selftests_tensor3d import _domain, _filled
    shape = (6, 6, 6)
    block = np.zeros(shape, dtype=bool)
    block[2:4, 2:4, 2:4] = True

    def refused(name, text, call, exceptions=ValueError):
        try:
            call()
        except exceptions as exc:
            checks.add(f'build_{name}', text in str(exc), str(exc))
        else:
            checks.add(f'build_{name}', False, 'nothing raised')

    def tensor_box(touching, precision='single'):
        from .physics3d import EMPhysics3D
        tensors = _filled(shape, 2.0 * np.eye(3))
        cell = (4, 3, 3) if touching else (5, 5, 5)
        tensors[(*cell, 0, 1)] = tensors[(*cell, 1, 0)] = 0.2 if precision == 'single' else 0.0
        physics = EMPhysics3D(_domain(_cubic(shape), _all_faces('pmc'), tensors, shear=precision == 'single'),
                              precision=precision)
        physics.add_nonlinear(block, n2=1e-18)
        physics.finalize()
    refused('crystal', 'off-diagonal', lambda: tensor_box(touching=True))
    tensor_box(touching=False)
    refused('half_storage', 'single precision', lambda: tensor_box(touching=False, precision='half_storage'))

    def box(eps=2.0):
        return _physics(_cubic(shape), _all_faces('pmc'), eps)
    refused('d_eff', 'second-order', lambda: box().add_nonlinear(block, d_eff=1e-12))
    refused('zero_linewidth', 'linewidth', lambda: box().add_gain(block, wavelength=1e-6, linewidth=0.0, density=1e24))

    def run(n2, strength, eps=1.05):
        physics = box(eps)
        physics.add_nonlinear(np.ones(shape, dtype=bool), n2=math.copysign(_kerr_index(strength), n2))
        physics.finalize()
        _start(physics, [np.full(shape, _BOX_FIELD / math.sqrt(3.0))] * 3)
        for _ in range(70):
            physics.step()
    refused('too_strong', 'third-order', lambda: run(1.0, 0.6))
    # beyond the checked bound (every wave vector) but not that of the waves 6 cells hold: no growth before the check
    refused('time_step', 'time step allows', lambda: run(-1.0, 0.03), RuntimeError)
    dispersive = box()
    pole = LorentzPole(delta_eps=1.5, omega_0=6e15, gamma=1e13)
    window = tuple(slice(0, count) for count in shape)
    dispersive.add_dispersive(pole, window, np.ones(shape, dtype=bool))
    dispersive.add_nonlinear(block, n2=1e-18, pump_wavelength=1.5e-6)
    dispersive.finalize()
    squared = 2.0 + float(np.real(pole.susceptibility(2.0 * math.pi * C0 / 1.5e-6)))
    checks.add_relative('index_of_dispersive_medium', dispersive.engine.nonlinear.chi3.max(),
                        4.0 / 3.0 * EPS0 * C0 * 1e-18 * squared, 1e-5)


# ---- em3d_nonlinear_cpu_gpu ----
def _check_backends(results_by_name):
    from ...core.backend import gpu_available
    if not gpu_available():
        return skip_result('no gpu: the cuda kernels of nonlinear3d and gain3d are not compared')
    checks, rng = SubChecks(), np.random.default_rng(3)
    shape = (9, 7, 8)
    mask = np.zeros(shape, dtype=bool)
    mask[0:6, 1:5, 2:8] = True
    start = _smooth_field(shape, rng)
    faces = {**_all_faces('pmc'), 'x_lo': 'periodic', 'x_hi': 'periodic'}
    states = {}
    for backend in ('cpu', 'gpu'):
        physics = _media_box(shape, faces, _BOX_EPS, mask, backend=backend)
        _start(physics, start)
        for _ in range(100):
            physics.step()
        states[backend] = _media_state(physics)
    for name, values in states['cpu'].items():
        checks.add_error(name, max_relative_error(states['gpu'][name], values), _MIRROR_RTOL)
    return checks.result()


NONLINEAR_3D_CASES = (
    SelfTestCase(
        name='em3d_nonlinear_plane_wave',
        label='EM 3D Kerr effect and two-photon absorption: plane wave',
        description='A cw plane wave through a 2 um slab with n2 and beta in an n0 = 2 background, along z (linear), '
                    'along x (linear, 30 degrees off the axes) and along y (circular): added phase, transmission and '
                    'absorbed power against a one-way wave calculation that keeps the third harmonic (without it: phi '
                    '= (k0 n2 / beta) ln(1 + beta I L), T = 1 / (1 + beta I L), several per cent off for a linear '
                    f'wave). Tolerances {_PHASE_RTOL:g} / {_LOSS_RTOL:g} (25 cells per wavelength in the medium).',
        specs=lambda: {}, check=_check_plane_wave, max_wall_time=120.0),
    SelfTestCase(
        name='em3d_nonlinear_energy',
        label='EM 3D nonlinear media: energy of a closed box, mirror planes',
        description=f'A lossless Kerr block in a graded closed box from a smooth field, {_BOX_STEPS} steps: the '
                    'discrete energy (nonlinear3d header) stays in a narrow band and does not drift. A box with Kerr, '
                    'two-photon, carrier and gain response cut by an E-even and an E-odd mirror plane gives the '
                    'numbers of the whole box.',
        specs=lambda: {}, check=_check_energy, max_wall_time=120.0),
    SelfTestCase(
        name='em3d_nonlinear_planar',
        label='EM 3D nonlinear media: field uniform along z against em_fdtd_ez',
        description='E_z(x, y) with Kerr, two-photon and carrier response on one long periodic cell in z: field and '
                    f'carrier density after {_PLANAR_STEPS} steps equal those of the 2D engine.',
        specs=lambda: {}, check=_check_planar, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_gain_line',
        label='EM 3D gain medium: line, photon count, saturation',
        description='A weak pulse through a 2 um inverted slab: gain at five frequencies across the line against the '
                    'discrete Lorentz line, energy gained = photon energy x electrons that left the upper level. One '
                    'cell under a strong cw field (along x, oblique, circular): inversion of the steady four-level '
                    'balance.',
        specs=lambda: {}, check=_check_gain_line, max_wall_time=180.0),
    SelfTestCase(
        name='em3d_nonlinear_model',
        label='EM 3D nonlinear and gain media: model path and refusals',
        description='Both features on a box object in a closed em_fdtd_3d model: carrier density, inversion and '
                    'absorbed power reach the derived values; validation, build and run refuse what the media cannot '
                    'be combined with; n0^2 of a dispersive material holds its poles.',
        specs=_model_specs, check=_check_model, max_wall_time=60.0),
    SelfTestCase(
        name='em3d_nonlinear_cpu_gpu',
        label='EM 3D nonlinear and gain media: cpu against gpu',
        description='100 steps of a box with Kerr, two-photon, carrier and gain response on both backends: fields, '
                    'absorbed energy, carriers and inversion agree to float32 round-off. Skipped without a gpu.',
        specs=lambda: {}, check=_check_backends, max_wall_time=120.0),
)
