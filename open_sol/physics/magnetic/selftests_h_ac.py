"""Self-test of magnetic_fields_h_ac (h_harmonic): the time-harmonic 2D H formulation against the 1D skin effect of a
slab in a periodic row, the skin-effect resistance of a round wire and the complex magnetisation of a wire in a rotating
field beside infinite elements. Scripted on the CPU (specs() empty), a few hundred to two thousand edges per solve."""
import cmath
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks

_FREQUENCY = 1e3                       # Hz
_DELTA = 2e-3                          # m: skin depth at _FREQUENCY (the conductivities follow)
_BALANCE = 1e-6                        # power_balance_error: direct solves
# slab: one cell [m] of a row, x periodic, B_y entering by the jump of E across the cut
_SLAB_WIDTH, _SLAB_THICKNESS, _SLAB_CELLS = 9e-3, 6e-3, (24, 2)   # cells of 0.19 skin depths: ~0.3 % of the loss
_SLAB_MU, _SLAB_COPIES = 3.0, 2
_SLAB_FLUX, _SLAB_PHASE = 0.01, 30.0   # T, deg
_SLAB_FREQUENCIES = (1.0, 1.5)         # x _FREQUENCY: the second after set_frequency (a reused sweep)
_SLAB_TOLERANCE = 1e-2
# wire of radius 2 skin depths: the square grid lines (x the radius), rings of them mapped to circles up to the wire and
# back to squares at _WIRE_SQUARE; the last cell row is the infinite-element layer
_WIRE_RADIUS, _WIRE_CELLS = 4e-3, 8
_WIRE_OUTSIDE, _WIRE_SQUARE = (1.15, 1.35, 1.6, 1.95, 2.4, 3.0, 3.6), 3.0
_WIRE_CURRENT, _WIRE_PHASE = 10.0, -40.0   # A, deg
_WIRE_TOLERANCE = 2e-2                 # R: elements of 0.25 skin depths, an inscribed polygon
_WIRE_FLUX = 0.01                      # T per component, the y component 90 deg behind: a rotating field
_MOMENT_TOLERANCE = 4e-2               # the dipole field outside: elements of 0.15 to 0.6 radii, one layer row


def _conductivity(mu) -> float:
    """sigma_dc of skin depth _DELTA at _FREQUENCY."""
    return 1.0 / (math.pi * _FREQUENCY * MU0 * mu * _DELTA ** 2)


def _solver(mesh, sigma, mu, frequency, model_check=None, polarization=None):
    """MagneticHACFEMPhysics on a TriangleMesh: sigma / mu arrays per element, optionally a saturation_polarization."""
    from ...fem.domain import TriangleDomain
    from .h_harmonic import MagneticHACFEMPhysics
    from .materials import SATURATION_ARRAY
    from .selftests_h_formulation import _uniform_properties
    from .selftests_periodic_symmetry import _assign
    domain = TriangleDomain(mesh, backend='cpu')
    domain.model_check = model_check
    physics = MagneticHACFEMPhysics(domain, frequency)
    properties = _uniform_properties(mu.astype(np.float32), sigma.astype(np.float32))
    if polarization is not None:
        properties[SATURATION_ARRAY] = polarization.astype(np.float32)
    _assign(domain, properties)
    return physics


def _slab(model_check=None, saturating=False):
    """(solver not yet solved, host bool slab elements)."""
    from .selftests_h_formulation import _cell
    from .selftests_periodic_symmetry import _grid, _triangle_mesh
    nx, ny = _SLAB_CELLS
    mesh = _triangle_mesh(*_grid(0.0, 0.0, _SLAB_WIDTH, ny * _SLAB_WIDTH / nx, nx, ny))
    slab = np.abs(mesh.centroids()[:, 0] - 0.5 * _SLAB_WIDTH) < 0.5 * _SLAB_THICKNESS
    physics = _solver(mesh, np.where(slab, _conductivity(_SLAB_MU), 0.0), np.where(slab, _SLAB_MU, 1.0),
                      _FREQUENCY, model_check, np.where(slab, 1.0, 0.0) if saturating else None)
    physics.add_periodic_condition(_cell(mesh, _SLAB_COPIES))
    physics.add_external_field('applied', 0.0, _SLAB_FLUX, phase_y=_SLAB_PHASE)
    physics.finalize()
    return physics, slab


def _slab_reference(frequency) -> tuple:
    """(B_y in the air [T, complex], loss per slab face area [W/m^2]): H_a cosh(gamma x) / cosh(gamma d / 2) in the
    slab, H_a from the flux B0 p of the cell; loss 2 x (1/2) Re(gamma rho tanh(gamma d / 2)) |H_a|^2."""
    delta = _DELTA / math.sqrt(frequency / _FREQUENCY)
    gamma = (1.0 + 1.0j) / delta
    argument = 0.5 * gamma * _SLAB_THICKNESS
    tangent = cmath.tanh(argument)
    applied = _SLAB_FLUX * cmath.exp(1j * math.radians(_SLAB_PHASE))
    outside = applied * _SLAB_WIDTH / (_SLAB_WIDTH - _SLAB_THICKNESS
                                       + _SLAB_MU * _SLAB_THICKNESS * tangent / argument)
    strength = abs(outside) / MU0
    return outside, strength ** 2 * (gamma * tangent).real / _conductivity(_SLAB_MU)


def _wire_mesh():
    """(TriangleMesh, bool wire elements, bool elements of the outer cell row): a tensor grid of _WIRE_CELLS cells per
    radius and the lines _WIRE_OUTSIDE, its nested squares drawn as circles up to the wire surface."""
    from .selftests_periodic_symmetry import _triangle_mesh
    half = np.concatenate([np.arange(_WIRE_CELLS + 1) / _WIRE_CELLS, _WIRE_OUTSIDE])
    lines = np.concatenate([-half[:0:-1], half])
    n = lines.size
    x, y = (grid.ravel() for grid in np.meshgrid(lines, lines, indexing='ij'))
    square, radius = np.maximum(np.abs(x), np.abs(y)), np.hypot(x, y)
    blend = np.clip((square - 1.0) / (_WIRE_SQUARE - 1.0), 0.0, 1.0)
    scale = (1.0 - blend) * square / np.where(radius > 0.0, radius, 1.0) + blend
    points = np.column_stack([x * scale, y * scale]) * _WIRE_RADIUS
    i, j = (index.ravel() for index in np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing='ij'))
    a, b = i * n + j, (i + 1) * n + j
    middle_x, middle_y = 0.5 * (lines[i] + lines[i + 1]), 0.5 * (lines[j] + lines[j + 1])
    outwards = (middle_x * middle_y > 0.0)[:, None]   # the diagonal through the corner of the ring: no flat triangle
    first = np.where(outwards, np.column_stack([a, b, b + 1]), np.column_stack([a, b, a + 1]))
    second = np.where(outwards, np.column_stack([a, b + 1, a + 1]), np.column_stack([b, b + 1, a + 1]))
    ring = np.tile(np.maximum(np.abs(middle_x), np.abs(middle_y)), 2)   # both stacks keep their element order
    return _triangle_mesh(points, np.concatenate([first, second])), ring < 1.0, ring > _WIRE_OUTSIDE[-2]


def _check_h_ac(_):
    """The three closed forms (module header) and the refusals."""
    from scipy.special import jv
    from .selftests_periodic_symmetry import _overridable, _raises
    checks = SubChecks()
    physics, slab = _slab()
    height = _SLAB_CELLS[1] * _SLAB_WIDTH / _SLAB_CELLS[0]
    for factor in _SLAB_FREQUENCIES:
        physics.set_frequency(factor * _FREQUENCY)
        physics.step()
        outside, loss = _slab_reference(factor * _FREQUENCY)
        flux = (physics._element_values['B_y_re'] + 1j * physics._element_values['B_y_im'])[~slab]
        scalars = physics.scalars()
        checks.add_error(f'slab_air_field_x{factor:g}', np.abs(flux - outside).max() / abs(outside), _SLAB_TOLERANCE)
        checks.add_relative(f'slab_loss_x{factor:g}', scalars['loss_power'], _SLAB_COPIES * height * loss,
                            _SLAB_TOLERANCE)
        checks.add_error(f'slab_power_balance_x{factor:g}', scalars['power_balance_error'], _BALANCE)
    _raises(checks, 'superconductor_refused', lambda: physics.add_superconductor('tape', slab, 1e8), 'no phasor')
    _overridable(checks, 'saturation', lambda check: _slab(check, saturating=True), 'saturation_polarization')

    mesh, wire, layer = _wire_mesh()
    sigma = _conductivity(1.0)
    omega, area = 2.0 * math.pi * _FREQUENCY, math.pi * _WIRE_RADIUS ** 2
    k = (1.0 - 1.0j) / _DELTA          # k^2 = -j omega mu0 sigma
    argument = k * _WIRE_RADIUS
    physics = _solver(mesh, np.where(wire, sigma, 0.0), np.ones(mesh.n_elements), _FREQUENCY)
    physics.add_conductor('wire', wire, _WIRE_CURRENT, _WIRE_PHASE)
    physics.finalize()
    physics.step()
    scalars = physics.scalars()
    impedance = k / (sigma * 2.0 * math.pi * _WIRE_RADIUS) * jv(0, argument) / jv(1, argument)
    checks.add_relative('wire_resistance', scalars['wire_resistance'], impedance.real, _WIRE_TOLERANCE)
    checks.add_relative('wire_loss', scalars['wire_loss'], 0.5 * impedance.real * _WIRE_CURRENT ** 2, _WIRE_TOLERANCE)
    # the return path is the square window edge, between its inscribed and circumscribed circles
    low, high = (impedance.imag / omega + MU0 / (2.0 * math.pi) * math.log(_WIRE_OUTSIDE[-1] * factor)
                 for factor in (1.0, math.sqrt(2.0)))
    checks.add('wire_inductance', low < scalars['wire_inductance'] < high, scalars['wire_inductance'],
               bounds=[low, high])
    checks.add_error('wire_power_balance', scalars['power_balance_error'], _BALANCE)

    physics = _solver(mesh, np.where(wire, sigma, 0.0), np.ones(mesh.n_elements), _FREQUENCY)
    physics.set_infinite_elements(layer, 'cartesian', (0.0, 0.0))
    physics.add_conductor('wire', wire)
    physics.add_external_field('rotating', _WIRE_FLUX, _WIRE_FLUX, phase_y=-90.0)
    physics.finalize()
    physics.step()
    scalars = physics.scalars()
    susceptibility = 2.0 * jv(2, argument) / jv(0, argument)   # M / H0 of a non-magnetic cylinder across the field
    strength = _WIRE_FLUX / MU0
    for axis, phasor in (('x', strength), ('y', -1j * strength)):
        moment = complex(scalars[f'wire_magnetization_{axis}_re'], scalars[f'wire_magnetization_{axis}_im'])
        checks.add_error(f'wire_magnetization_{axis}', abs(moment - susceptibility * phasor)
                         / abs(susceptibility * phasor), _MOMENT_TOLERANCE, value=[moment.real, moment.imag])
    checks.add_relative('wire_rotating_field_loss', scalars['wire_loss'],
                        -omega * MU0 * susceptibility.imag * strength ** 2 * area, _MOMENT_TOLERANCE)
    checks.add_error('wire_rotating_field_power_balance', scalars['power_balance_error'], _BALANCE)
    return checks.result()


H_AC_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_h_ac_skin_effect',
        label='Magnetic fields, H formulation (AC): slab row, round wire and a wire in a rotating field',
        description=(f'CPU, scripted, phasors at {_FREQUENCY:g} Hz. A row of conducting slabs (mu {_SLAB_MU:g}, '
                     f'thickness {_SLAB_THICKNESS / _DELTA:g} skin depths), one periodic cell, the applied B_y at '
                     f'{_SLAB_PHASE:g} deg entering across the cut: the complex field between the slabs and the loss '
                     'against the 1D cosh solution at two frequencies, the second after set_frequency (tolerance '
                     f'{_SLAB_TOLERANCE:g}). A round wire of radius {_WIRE_RADIUS / _DELTA:g} skin depths with a net '
                     f'current: resistance and loss against k rho J0(ka) / (2 pi a J1(ka)) ({_WIRE_TOLERANCE:g}), its '
                     'inductance between those of the inscribed and circumscribed return circles. The same wire '
                     'isolated in a rotating field (components 90 deg apart) applied at infinity through a cartesian '
                     'infinite-element layer: complex magnetisation 2 H0 J2(ka) / J0(ka) per component and its loss '
                     f'({_MOMENT_TOLERANCE:g}). Complex power input = loss + 2 j omega energy to {_BALANCE:g} in each. '
                     'A superconductor raises; a saturation_polarization is refused, overridden computed linear with '
                     'one warning. Tolerances estimated from the element sizes, uncalibrated.'),
        specs=lambda: {}, check=_check_h_ac),
)
