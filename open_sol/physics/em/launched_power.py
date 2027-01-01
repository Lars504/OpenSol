"""Power that a line source or Gaussian beam of the 2D frequency-domain solvers sends to each side of its line: the flux
of the wave its sheet current radiates into the homogeneous medium of the line, without what the structure
sends back."""
# The sheet carries K(s) = 2 a(s) / eta, a(s) = amplitude x profile [V/m]: normal to it the wave has the amplitude a. A
# component exp(-j q s) of it leaves at the angle sin(theta) = q / k with the tangential E a_q / cos(theta) (E_z; flux
# |a_q|^2 / (2 eta cos(theta))) or a_q (in-plane E: H_z = E_t / (eta cos(theta)), the sheet's own E_t = a_q
# cos(theta); flux |a_q|^2 cos(theta) / (2 eta)). Components with |q| > k carry no power. A periodic axis has the
# components q = bloch k + 2 pi m / period; a wall or mirror plane adds the image of the line (even where the wave keeps
# its sign, else odd); an open line has all q, summed over the angle, where the integrand is smooth. A line that leaves
# the window through the absorbing layer is an endless one: the plane wave through the window, a^2 / (2 eta) per metre.
# On the cells a wave of amplitude a carries cos(kappa / 2) of that flux (yee_grid.sheet_launch_factor; 1 - 1.2e-2 at 20
# cells per wavelength), which flux monitors read too: with it reflection and transmission add up to 1.
import math

import numpy as np

from ...core.constants import C0, ETA0
from ...core.solver_base import ResultNotSolved
from .boundaries import WALL_SIGNS
from .placement import line_mirror_factor
from .yee_grid import sheet_launch_factor

_PROFILE_EDGE = 1e-2       # a / peak below which the profile has ended
_SAME_MEDIUM = 1e-5        # relative spread of eps along the line that counts as one medium
_EXTRA_ANGLES = 32         # above the k x length the angle integral of an open line resolves


def launched_power_result(source, physics) -> dict:
    """Result table (one row) of a SheetCurrentPhasor at its last solved wavelength [m]: refractive index of the line's
    medium, launched_power [W/m] to each side (also an extra; a line on a symmetry plane: of the whole device, as flux
    monitors); NaN with a warning for a line through several media."""
    if source.solved_line is None:
        raise ResultNotSolved(f'{source.label}: no solve yet, so no launched power')
    omega, eps, mu = source.solved_line
    cells, positions, widths = _window_cells(source, physics.domain)
    amplitude = source.cell_amplitudes()[cells]
    eps, mu = np.broadcast_to(eps, cells.shape)[cells], np.broadcast_to(mu, cells.shape)[cells]
    peak = np.abs(amplitude).max(initial=0.0)
    lit = np.flatnonzero(np.abs(amplitude) > _PROFILE_EDGE * peak)
    index, power, warnings = math.nan, math.nan, []
    if not lit.size:
        power = 0.0
    elif max(np.ptp(values[lit].real) + np.ptp(values[lit].imag) for values in (eps, mu)) > (
            _SAME_MEDIUM * abs(eps[lit[0]])):
        warnings.append('its line crosses different media, so it has no launched power of its own: measure it with a '
                        'flux monitor in a run without the device')
    else:
        medium = complex(eps[lit[0]]), complex(mu[lit[0]])
        index = np.sqrt(medium[0] * medium[1]).real
        power = _launched_power(source, physics, amplitude, positions, widths, index * omega / C0)
        power *= np.sqrt(medium[0] / medium[1]).real / (2.0 * ETA0)
        power *= sheet_launch_factor(medium[0] * medium[1], omega, source.normal_spacing).real
        power *= line_mirror_factor(physics.domain, physics.boundary_config, 'y' if source.axis == 'x' else 'x',
                                    source.cells)
    row = [2.0 * math.pi * C0 / omega, float(index), float(power)]
    result = {'kind': 'table', 'columns': ['wavelength', 'refractive_index', 'launched_power'],
              'units': ['m', '1', 'W/m'], 'rows': [row], 'launched_power': row[2]}
    return {**result, 'warnings': warnings} if warnings else result


def _window_cells(source, domain):
    """(bool (n,) line cells inside the physical window, their centres, their widths [m])."""
    along = 0 if source.axis == 'x' else 1
    centres, widths = domain.cell_centers()[along], domain.cell_widths()[along]
    window = domain.physical_window()[along]
    numbers = np.arange(*source.cells)
    cells = (numbers >= window.start) & (numbers < window.stop)
    return cells, centres[numbers[cells]], widths[numbers[cells]]


def _launched_power(source, physics, amplitude, positions, widths, wavenumber) -> float:
    """Sum of |a_q|^2 x (1 / cos(theta) of E_z, cos(theta) of in-plane E) [V^2/m] over the radiating components."""
    config, axis, size = physics.boundary_config, source.axis, getattr(physics.domain, f'size_{source.axis}')
    exponent = -1.0 if source.polarization == 'ez' else 1.0
    drive = amplitude * widths
    if getattr(config, f'periodic_{axis}'):
        return _order_sum(drive, positions, wavenumber, size, exponent,
                          float(getattr(config, f'bloch_k{axis}') if getattr(config, f'bloch_{axis}') else 0.0))
    signs = [WALL_SIGNS[source.polarization].get(getattr(config, f'{axis}_{side}')) for side in ('lo', 'hi')]
    edge = np.abs(amplitude) > _PROFILE_EDGE * np.abs(amplitude).max()
    ends = (positions[0] - 0.5 * widths[0], size - positions[-1] - 0.5 * widths[-1])
    if any(sign is None and lit and end < 1e-6 * size for sign, lit, end in zip(signs, (edge[0], edge[-1]), ends)):
        return float(np.sum(np.abs(amplitude) ** 2 * widths))
    images = 1
    for sign, plane in zip(signs, (0.0, size)):
        if sign is not None and images == 1:   # one image; two planes repeat it with the period 2 x size
            image = drive if sign > 0.0 else -drive
            drive, positions = np.concatenate((drive, image)), np.concatenate((positions, 2.0 * plane - positions))
            images = 2
    if None not in signs:
        shift = 0.0 if (signs[0] > 0.0) == (signs[1] > 0.0) else 0.5 * math.pi / size   # unlike planes: 4 x size
        return 0.5 * _order_sum(drive, positions, wavenumber, 2.0 * size, exponent, shift)
    span = float(np.ptp(positions))
    n_angles = math.ceil(wavenumber * span) + _EXTRA_ANGLES   # midpoints: spectrally accurate for a function of sin
    angles = math.pi * ((np.arange(n_angles) + 0.5) / n_angles - 0.5)
    spectrum = _spectrum(drive, positions, wavenumber * np.sin(angles))
    weight = 1.0 if exponent < 0.0 else np.cos(angles) ** 2
    return float(np.sum(spectrum * weight)) * wavenumber / (2.0 * n_angles) / images


def _order_sum(drive, positions, wavenumber, period, exponent, bloch_k) -> float:
    """The sum over the components q = bloch_k + 2 pi m / period of a line repeated with `period`, per period."""
    step = 2.0 * math.pi / period
    orders = np.arange(math.ceil((-wavenumber - bloch_k) / step), math.floor((wavenumber - bloch_k) / step) + 1)
    components = bloch_k + step * orders
    cosines = np.sqrt(np.maximum(1.0 - (components / wavenumber) ** 2, 0.0))
    radiating = cosines > 0.0
    return float(np.sum(_spectrum(drive, positions, components[radiating]) * cosines[radiating] ** exponent)) / period


def _spectrum(drive, positions, components):
    """|sum_i drive_i exp(j q s_i)|^2 of every component q, in chunks."""
    chunk = max(1, 4_000_000 // positions.size)
    parts = [np.abs(np.exp(1j * np.outer(components[start:start + chunk], positions)) @ drive) ** 2
             for start in range(0, len(components), chunk)]
    return np.concatenate(parts) if parts else np.zeros(0)
