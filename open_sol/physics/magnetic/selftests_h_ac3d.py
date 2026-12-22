"""Self-test of magnetic_fields_h_ac_3d (h_harmonic3d): the time-harmonic 3D H formulation against the 1D skin effect of
a slab that fills the window, a uniform field of three phases in air, the resistance and complex power of driven bars
and rings at low frequency, and bars and rings in an external circuit or on a given voltage against current-driven runs
on the same mesh. Scripted on the CPU (specs() empty), a few hundred edges per solve."""
import cmath
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks

_FREQUENCY = 1e3                       # Hz
_DELTA = 2e-3                          # m: skin depth at _FREQUENCY
_BALANCE = 1e-6                        # power_balance_error: direct solves
# slab: Kuhn cells of a box, the applied field along x held on its z faces (normal to x: perfect magnetic conductor, the
# current along y: insulation); its loss on this mesh: 1 - (h / delta)^2 / 9 of the interpolated current, ~0.4 %
_SLAB_MU, _SLAB_THICKNESS, _SLAB_CELLS = 3.0, 6e-3, (2, 2, 16)
_SLAB_WIDTH = 2e-3                     # m, x and y
_SLAB_FLUX, _SLAB_PHASE = 0.01, 30.0   # T (B = mu0 H of the held field), deg
_SLAB_FREQUENCIES = (1.0, 1.5)         # x _FREQUENCY: the second after set_frequency (a reused sweep)
_SLAB_TOLERANCE = 1e-2
# air: every component of the applied field with its own phase
_AIR_FLUX, _AIR_PHASES = (0.01, 0.02, -0.03), (10.0, 100.0, -70.0)
_AIR_TOLERANCE = 1e-6                  # omega mu0 L^2 / rho_air ~ 1e-9 at _LOW_FREQUENCY
# bars and rings of cubes: skin depths far above the cube, legs of _SIGMA, corners of _CORNER_SIGMA
_CUBE = 0.01                           # m
_LOW_FREQUENCY = 1.0                   # Hz: omega mu0 _CUBE ~ 1e-7 Ohm beside ~1e-3 Ohm
_SIGMA, _CORNER_SIGMA = 1e5, 1e9       # S/m
_CURRENT, _PHASE = 2.0, -40.0          # A, deg
_RESISTANCE_TOLERANCE = 1e-3           # the corners' resistance (~1e-4), the air's parallel path (~1e-5 per area)
_INDUCTANCE_TOLERANCE = 1e-3           # omega L ~ 1e-5 to 1e-4 of R: the balance's 1e-6 would not judge it
_MOMENT_TOLERANCE = 0.2                # the moment against I (2 h)^2: the current's path in the corners
# the same bars and rings in an external circuit, omega L of a ring near its resistance (~4e-3 Ohm; coarse: every
# reference is on the same mesh)
_CIRCUIT_FREQUENCIES = (1e4, 1.5e4)    # Hz: the second after set_frequency (new port responses)
_SOURCE, _SOURCE_PHASE = 1e-2, 30.0    # V (peak), deg
_SERIES_RESISTANCE, _SERIES_INDUCTANCE = 1e-3, 2e-8   # Ohm, H (omega L ~1e-3 Ohm)
_RING_FLUX = 1e-4                      # T, applied B_z: omega B x the ring's area ~ 3e-3 V
_SAME_MESH = 1e-6                      # direct solves; the voltage: round-off x rho_air / |K| over E ~ 1e-8


def _solver(mesh, sigma, frequency, mu=1.0, model_check=None, polarization=0.0):
    """MagneticHACFEMPhysics3D on a TetrahedronMesh: sigma per element, uniform mu and saturation_polarization."""
    from ...fem.domain3d import TetrahedronDomain
    from .h_harmonic3d import MagneticHACFEMPhysics3D
    from .materials import SATURATION_ARRAY
    from .selftests_periodic_symmetry import _assign
    domain = TetrahedronDomain(mesh, backend='cpu')
    domain.model_check = model_check
    physics = MagneticHACFEMPhysics3D(domain, frequency)
    properties = {f'sigma_dc_{axis}': sigma.astype(np.float32) for axis in ('xx', 'yy', 'zz')}
    properties.update({f'mu_dc_{axis}': np.full(mesh.n_elements, mu, dtype=np.float32) for axis in ('xx', 'yy', 'zz')})
    if polarization:
        properties[SATURATION_ARRAY] = np.full(mesh.n_elements, polarization, dtype=np.float32)
    _assign(domain, properties)
    return physics


def _slab(model_check=None, polarization=0.0):
    """The slab solver, built, not yet solved."""
    from ...fem.mesh3d import structured_box_mesh, window_faces
    nx, ny, nz = _SLAB_CELLS
    mesh = structured_box_mesh(np.linspace(0.0, _SLAB_WIDTH, nx + 1), np.linspace(0.0, _SLAB_WIDTH, ny + 1),
                               np.linspace(0.0, _SLAB_THICKNESS, nz + 1))
    sigma = np.full(mesh.n_elements, 1.0 / (math.pi * _FREQUENCY * MU0 * _SLAB_MU * _DELTA ** 2))
    physics = _solver(mesh, sigma, _FREQUENCY, _SLAB_MU, model_check, polarization)
    for side in ('lo', 'hi'):
        physics.set_perfect_magnetic_conductor(window_faces(mesh, f'x_{side}'))
        physics.set_insulation(window_faces(mesh, f'y_{side}'))
    physics.add_external_field('applied', _SLAB_FLUX, 0.0, 0.0, phase_x=_SLAB_PHASE)
    physics.finalize()
    return physics


def _slab_reference(frequency) -> tuple:
    """(mean H_x [A/m, complex] of each cell layer, loss [W]): H_a cosh(gamma z) / cosh(gamma d / 2) about the middle;
    the loss of both faces 2 x (1/2) Re(gamma rho tanh(gamma d / 2)) |H_a|^2 x the area."""
    gamma = (1.0 + 1.0j) / (_DELTA * math.sqrt(_FREQUENCY / frequency))
    half = 0.5 * _SLAB_THICKNESS
    applied = _SLAB_FLUX / MU0 * cmath.exp(1j * math.radians(_SLAB_PHASE))
    levels = np.linspace(-half, half, _SLAB_CELLS[2] + 1)
    layers = applied * np.diff(np.sinh(gamma * levels)) / (gamma * np.diff(levels) * cmath.cosh(gamma * half))
    resistivity = math.pi * _FREQUENCY * MU0 * _SLAB_MU * _DELTA ** 2
    loss = (gamma * resistivity * cmath.tanh(gamma * half)).real * abs(applied) ** 2 * _SLAB_WIDTH ** 2
    return layers, loss


def _driven(plan, mirror=None, frequency=_LOW_FREQUENCY, netlist=None, flux=0.0, **drive):
    """Solver of a window of 5 x 5 x 3 cubes with one conductor 'coil', solved. plan 'bar': one cube column along z
    (mirror 'x_lo', even: against the plane, joined with its image); 'ring': 8 cubes in the middle layer around the z
    axis (mirror 'x_hi', odd: half of it, cut in the middle of two legs). Driven at _CURRENT, with `drive`
    (add_conductor keywords) or by `netlist`; flux: an applied B_z [T] at _PHASE."""
    from ...core.circuit import FieldCircuit
    from ...fem.mesh3d import structured_box_mesh
    x_edges = np.array([0.0, 1.0, 2.0, 2.5]) if plan == 'ring' and mirror else np.arange(6.0)
    mesh = structured_box_mesh(_CUBE * x_edges, _CUBE * np.arange(6.0), _CUBE * np.arange(4.0))
    i, j, k = np.floor(mesh.centroids() / _CUBE).astype(np.int64).T
    if plan == 'bar':
        body = (i == (0 if mirror else 2)) & (j == 2)
        corner = np.zeros(mesh.n_elements, dtype=bool)
    else:
        body = (k == 1) & (i >= 1) & (i <= 3) & (j >= 1) & (j <= 3) & ~((i == 2) & (j == 2))
        corner = body & (i != 2) & (j != 2)
    physics = _solver(mesh, np.where(corner, _CORNER_SIGMA, np.where(body, _SIGMA, 0.0)), frequency)
    if mirror:
        physics.set_mirror_faces({mirror: 1 if plan == 'bar' else -1})
    if flux:
        physics.add_external_field('applied', 0.0, 0.0, flux, phase_z=_PHASE)
    if netlist is not None:
        physics.circuit = FieldCircuit(netlist, 'self-test circuit')
        drive = {'drive': 'circuit'}
    physics.add_conductor('coil', body, **(drive or {'current': _CURRENT, 'phase': _PHASE}))
    physics.finalize()
    physics.step()
    return physics


def _phasor(scalars, name) -> complex:
    return complex(scalars[f'{name}_re'], scalars[f'{name}_im'])


def _check_slab(_):
    """The 1D solution at two frequencies, the uniform field with three phases, the refusals."""
    from ...fem.mesh3d import structured_box_mesh
    from .selftests_periodic_symmetry import _overridable, _raises
    checks = SubChecks()
    physics = _slab()
    layer = np.floor(physics._centroids[:, 2] / _SLAB_THICKNESS * _SLAB_CELLS[2]).astype(np.int64)
    volume = np.bincount(layer, weights=physics._volume)
    applied = _SLAB_FLUX / MU0
    for factor in _SLAB_FREQUENCIES:
        physics.set_frequency(factor * _FREQUENCY)
        physics.step()
        reference, loss = _slab_reference(factor * _FREQUENCY)
        real, imaginary = (np.bincount(layer, weights=physics._volume * physics._element_values[f'H_x_{part}'])
                           for part in ('re', 'im'))
        checks.add_error(f'slab_field_x{factor:g}', np.abs((real + 1j * imaginary) / volume - reference).max()
                         / applied, _SLAB_TOLERANCE)
        scalars = physics.scalars()
        checks.add_relative(f'slab_loss_x{factor:g}', scalars['loss_power'], loss, _SLAB_TOLERANCE)
        checks.add_error(f'slab_power_balance_x{factor:g}', scalars['power_balance_error'], _BALANCE)

    mesh = structured_box_mesh(*(_CUBE * np.arange(3.0),) * 3)
    air = _solver(mesh, np.zeros(mesh.n_elements), _LOW_FREQUENCY)
    air.add_external_field('elliptical', *_AIR_FLUX, *_AIR_PHASES)
    air.finalize()
    air.step()
    for axis, flux, phase in zip('xyz', _AIR_FLUX, _AIR_PHASES):
        expected = flux * cmath.exp(1j * math.radians(phase))
        found = air._element_values[f'B_{axis}_re'] + 1j * air._element_values[f'B_{axis}_im']
        checks.add_error(f'air_B_{axis}', np.abs(found - expected).max() / abs(expected), _AIR_TOLERANCE)

    everything = np.ones(physics.window.size, dtype=bool)
    _raises(checks, 'superconductor_refused', lambda: physics.add_superconductor('tape', everything, 1e8), 'no phasor')
    _raises(checks, 'periodic_refused', lambda: physics.add_periodic_condition(None), 'periodic / sector')
    _raises(checks, 'infinite_elements_refused', lambda: physics.set_infinite_elements(everything, 'cartesian'),
            'infinite elements')
    _overridable(checks, 'saturation', lambda check: _slab(check, polarization=1.0), 'saturation_polarization')
    return checks.result()


def _check_driven(_):
    """R, L, V I* / 2 and the moment of a bar and a ring, whole and beside a mirror plane."""
    checks = SubChecks()
    current = _CURRENT * cmath.exp(1j * math.radians(_PHASE))
    omega = 2.0 * math.pi * _LOW_FREQUENCY
    unit = 1.0 / (_SIGMA * _CUBE)      # Ohm of one cube
    runs = {'bar': ('bar', None, 3.0 * unit), 'joined_bar': ('bar', 'x_lo', 1.5 * unit),
            'ring': ('ring', None, 4.0 * unit), 'half_ring': ('ring', 'x_hi', 4.0 * unit)}
    for name, (plan, mirror, resistance) in runs.items():
        scalars = _driven(plan, mirror).scalars()
        checks.add_relative(f'{name}_resistance', scalars['coil_resistance'], resistance, _RESISTANCE_TOLERANCE)
        checks.add_error(f'{name}_current', abs(_phasor(scalars, 'coil_current') - current) / _CURRENT, _BALANCE)
        fed = 0.5 * _phasor(scalars, 'coil_voltage') * current.conjugate()
        stored = scalars['loss_power'] + 2j * omega * scalars['magnetic_energy']
        checks.add_error(f'{name}_voltage_power', abs(fed - stored) / abs(stored), _BALANCE)
        checks.add_relative(f'{name}_inductance', scalars['coil_inductance'],
                            4.0 * scalars['magnetic_energy'] / _CURRENT ** 2, _INDUCTANCE_TOLERANCE)
        checks.add_error(f'{name}_power_balance', scalars['power_balance_error'], _BALANCE)
        if plan == 'ring':   # positive current: counterclockwise about +z
            moment, expected = _phasor(scalars, 'magnetic_moment_z'), current * (2.0 * _CUBE) ** 2
            checks.add_error(f'{name}_moment', abs(moment - expected) / abs(expected), _MOMENT_TOLERANCE,
                             value=[moment.real, moment.imag])
    return checks.result()


def _check_circuit(_):
    """A bar joined with its image and half a ring in series with R and L (two frequencies), the half ring on a given
    voltage, a ring closed through R in an applied field, the refusals."""
    from .selftests_periodic_symmetry import _raises
    checks = SubChecks()
    source = _SOURCE * cmath.exp(1j * math.radians(_SOURCE_PHASE))
    first = _CIRCUIT_FREQUENCIES[0]
    netlist = (f'V1 in 0 AC {_SOURCE:g} {_SOURCE_PHASE:g}\nR1 in m {_SERIES_RESISTANCE:g}\n'
               f'L1 m a {_SERIES_INDUCTANCE:g}\nX1 a 0 coil')
    for name, plan, mirror in (('bar', 'bar', 'x_lo'), ('ring', 'ring', 'x_hi')):
        given = _driven(plan, mirror, first)
        closed = {'circuit': _driven(plan, mirror, first, netlist)}
        if plan == 'ring':
            closed['voltage'] = _driven(plan, mirror, first, drive='voltage', voltage=_SOURCE, phase=_SOURCE_PHASE)
        for frequency in _CIRCUIT_FREQUENCIES:
            label, omega = f'{name}_{frequency:g}Hz', 2.0 * math.pi * frequency
            for physics in (given, *closed.values()):
                physics.set_frequency(frequency)
                physics.step()
            reference = given.scalars()
            impedance = _phasor(reference, 'coil_voltage') / _phasor(reference, 'coil_current')
            series = {'circuit': _SERIES_RESISTANCE + 1j * omega * _SERIES_INDUCTANCE, 'voltage': 0.0}
            for drive, physics in closed.items():
                scalars, current = physics.scalars(), source / (impedance + series[drive])
                checks.add_error(f'{label}_{drive}_current', abs(_phasor(scalars, 'coil_current') - current)
                                 / abs(current), _SAME_MESH)
                voltage = impedance * current   # of the current-driven run at this current (linear)
                checks.add_error(f'{label}_{drive}_voltage', abs(_phasor(scalars, 'coil_voltage') - voltage)
                                 / abs(voltage), _SAME_MESH)
                checks.add_relative(f'{label}_{drive}_loss', scalars['loss_power'],
                                    reference['loss_power'] * (abs(current) / _CURRENT) ** 2, _SAME_MESH)
                checks.add_error(f'{label}_{drive}_power_balance', scalars['power_balance_error'], _BALANCE)
            voltage, through = closed['circuit'].circuit.last['V1']   # current from n+ through it: minus the loop's
            scalars = closed['circuit'].scalars()
            checks.add_relative(f'{label}_source_power', -0.5 * (voltage * through.conjugate()).real,
                                0.5 * _SERIES_RESISTANCE * abs(through) ** 2 + scalars['loss_power'], _SAME_MESH)

    scalars = _driven('ring', None, first, f'X1 a 0 coil\nR1 a 0 {_SERIES_RESISTANCE:g}', _RING_FLUX).scalars()
    current = _phasor(scalars, 'coil_current')
    reference = _driven('ring', None, first, flux=_RING_FLUX, current=abs(current),
                        phase=math.degrees(cmath.phase(current))).scalars()
    expected = -_SERIES_RESISTANCE * current   # the circuit's equation on the voltage of the current-driven field
    checks.add_error('induced_ring_voltage', abs(_phasor(reference, 'coil_voltage') - expected) / abs(expected),
                     _SAME_MESH, value=[expected.real, expected.imag])
    checks.add_relative('induced_ring_loss', scalars['loss_power'], reference['loss_power'], _SAME_MESH)

    _raises(checks, 'unnamed_conductor_refused', lambda: _driven('bar', drive='circuit'), 'names them')
    _raises(checks, 'bar_voltage_refused', lambda: _driven('bar', drive='voltage', voltage=1.0), 'closed ring')
    return checks.result()


H_AC_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_h_ac_3d_skin_effect',
        label='Magnetic fields, H formulation (AC, 3D): slab, uniform field of three phases',
        description=(f'CPU, scripted, phasors at {_FREQUENCY:g} Hz. A conducting slab (mu {_SLAB_MU:g}, thickness '
                     f'{_SLAB_THICKNESS / _DELTA:g} skin depths) that fills a box of {_SLAB_CELLS} cells, the field '
                     f'held on its two z faces at {_SLAB_PHASE:g} deg: the complex field per cell layer and the loss '
                     'against the 1D cosh solution at two frequencies, the second after set_frequency (tolerance '
                     f'{_SLAB_TOLERANCE:g}), complex power input = loss + 2 j omega energy to {_BALANCE:g}. An air box '
                     'in an applied field with three phases holds that field in every element '
                     f'({_AIR_TOLERANCE:g}). Periodic conditions, infinite elements and a superconductor raise; a '
                     'saturation_polarization is refused, overridden computed linear with one warning. Tolerances '
                     'estimated from the element sizes, uncalibrated.'),
        specs=lambda: {}, check=_check_slab),
    SelfTestCase(
        name='magnetic_h_ac_3d_driven_conductors',
        label='Magnetic fields, H formulation (AC, 3D): driven bar and ring',
        description=(f'CPU, scripted, cubes of {_CUBE:g} m at {_LOW_FREQUENCY:g} Hz (uniform currents). A bar across '
                     'the window, a bar joined with its image at an even mirror plane, a closed ring of cubes and half '
                     'of it at an odd plane, each with a prescribed current phasor: resistance = length / (sigma area) '
                     f'({_RESISTANCE_TOLERANCE:g}), V I* / 2 = loss + 2 j omega energy ({_BALANCE:g}), inductance = 4 '
                     f'energy / |I|^2 ({_INDUCTANCE_TOLERANCE:g}), the moment of the rings about I x their area '
                     f'({_MOMENT_TOLERANCE:g}). Uncalibrated.'),
        specs=lambda: {}, check=_check_driven),
    SelfTestCase(
        name='magnetic_h_ac_3d_external_circuit',
        label='Magnetic fields, H formulation (AC, 3D): bar and ring in an external circuit',
        description=(f'CPU, scripted, cubes of {_CUBE:g} m; every reference is a current-driven run on the same mesh. '
                     'A bar joined with its image at an even mirror plane and half a ring at an odd one, each in '
                     'series with R and L across an AC source at two frequencies (the second after '
                     'set_frequency): current V / (Z + R + j omega L) with Z = V / I of the current-driven run, '
                     'voltage and loss of that run scaled to this current, source power = R |I|^2 / 2 + field loss. '
                     'The half ring with a given voltage around it: current V / Z, voltage, loss. A whole ring '
                     'in an applied field closed through R, run again with its current prescribed: voltage '
                     '-R I, the same loss. A circuit-driven conductor without a circuit and a bar on a voltage raise. '
                     f'Relative {_SAME_MESH:g} (round-off of the voltages, uncalibrated).'),
        specs=lambda: {}, check=_check_circuit),
)
