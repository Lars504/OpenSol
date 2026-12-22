"""Edge-emitting laser diode as plain numbers: gain law, recombination, cavity and threshold, shared by the lumped and
the travelling-wave model (host numpy, scipy inside functions), and its construction from a computed gain map.

SI units. N [1/m^3] = carriers per volume of the active layers (the wells), V = active_thickness x width x length;
gain g [1/m] per thickness of the active layers, so the modal gain is Gamma g (Gamma = sum of the confinement factors).
Photon density S [1/m^3] = Gamma x photons / V: the density seen by the active layers. Power P [W] in a guide gives
S = Gamma P / (h nu v_g x width x active_thickness).

    gain:            g(N, S) = g(N) / (1 + epsilon S)                    epsilon = compression [m^3]
    recombination:   R(N) = A N + R_rad(N) + C N^3                       R_rad = B N^2 or a table [1/(s m^3)]
    pump:            eta_i I / (q V) [1/(s m^3)]
    mirrors:         alpha_m = 1 / (2 L) ln(1 / (R_1 R_2)) [1/m] (power), 1 / tau_p = v_g (alpha_i + alpha_m)
    threshold:       Gamma g(N_th) = alpha_i + alpha_m,  I_th = q V R(N_th) / eta_i
    left facet:      (1 - R_1) / ((1 - R_1) + sqrt(R_1 / R_2) (1 - R_2)) of the output power
    frequency:       a rise of the carrier gain by dg shifts the light by +alpha_H v_g Gamma dg / (4 pi) [Hz] (more
                     carriers, lower index, higher frequency; the uncompressed g(N) enters)
    spontaneous:     beta R_rad V photons per second go into one longitudinal mode (spacing v_g / 2 L)

Detailed balance gives beta: the rate into one mode is Gamma v_g g n_sp, and g n_sp follows from the spontaneous
emission r_sp(E) of the gain map: mean gain x n_sp = pi^2 hbar^3 c^2 r_sp / (n^2 E^2), mean = (2 TE + TM) / 3.
The model has one temperature: no self-heating, so no thermal rollover of the light-current curve."""
import math
from dataclasses import dataclass

import numpy as np

from ..core.constants import C0, ELEMENTARY_CHARGE, HBAR, PLANCK

_TABLE_CELLS = 1024                  # cells of the rate table: cubic Hermite, error (cell / N)^4 / 64 of a logarithm
_BISECTIONS = 200                    # at most; the interval is halved down to round-off (about 60)
_MONOTONE_SAMPLES = 50               # per interval of a tabulated gain


# ---- helpers ----
def positive(name, value, unit='') -> float:
    """float(value) if finite and > 0, else ValueError."""
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f'{name} must be finite and > 0{f" [{unit}]" if unit else ""}, got {value!r}')
    return value


def in_range(name, value, low, high) -> float:
    """float(value) if low <= value <= high, else ValueError."""
    value = float(value)
    if not low <= value <= high:
        raise ValueError(f'{name} must lie in [{low:g}, {high:g}], got {value!r}')
    return value


def bisect_increasing(function, low, high, message):
    """Zeros of an increasing vectorised function between arrays low and high; ValueError(message) without one."""
    low, high = np.broadcast_arrays(np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64))
    low, high = low.copy(), high.copy()
    if not (np.all(function(low) <= 0.0) and np.all(function(high) >= 0.0)):
        raise ValueError(message)
    for _ in range(_BISECTIONS):
        middle = 0.5 * (low + high)
        if np.all((middle <= low) | (middle >= high)):
            break
        below = function(middle) < 0.0
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    return 0.5 * (low + high)


def _table(name, densities, values):
    densities, values = np.asarray(densities, dtype=np.float64), np.asarray(values, dtype=np.float64)
    if densities.ndim != 1 or densities.shape != values.shape or densities.size < 4:
        raise ValueError(f'{name} needs 1D densities and values of one length >= 4, got shapes {densities.shape} and '
                         f'{values.shape}')
    if not (np.all(np.isfinite(densities) & np.isfinite(values)) and densities[0] > 0.0
            and np.all(np.diff(densities) > 0.0)):
        raise ValueError(f'{name} needs finite values at ascending densities > 0')
    return densities, values


def _inside(name, density, largest):
    density = np.asarray(density, dtype=np.float64)
    if not (np.all(density >= 0.0) and np.all(density <= largest)):
        raise ValueError(f'{name}: carrier density {np.min(density):.4g} .. {np.max(density):.4g} 1/m^3 outside 0 .. '
                         f'{largest:.4g} (the end of its table)')
    return density


# ---- gain ----
@dataclass(frozen=True)
class LogGain:
    """g(N) = slope ln(N / transparency_density) [1/m] (slope, density: quantum_well's log_fit); below transparency its
    tangent slope (N / transparency_density - 1), so an unpumped active layer absorbs `slope`."""
    slope: float
    transparency_density: float

    max_density = math.inf

    def __post_init__(self):
        positive('slope', self.slope, '1/m')
        positive('transparency_density', self.transparency_density, '1/m^3')

    def gain(self, density):
        ratio = np.asarray(density, dtype=np.float64) / self.transparency_density
        return self.slope * np.where(ratio < 1.0, ratio - 1.0, np.log(np.maximum(ratio, 1.0)))

    def differential(self, density):
        """dg / dN [m^2]."""
        return self.slope / np.maximum(np.asarray(density, dtype=np.float64), self.transparency_density)

    def density(self, gain):
        """Density [1/m^3] of a gain >= 0."""
        return self.transparency_density * math.exp(in_range('gain', gain, 0.0, 700.0 * self.slope) / self.slope)


class TabulatedGain:
    """Gain [1/m] at one wavelength over ascending densities [1/m^3]: cubic spline in ln N, below the table its tangent
    in N. The table must rise monotonically through zero; densities beyond its end raise."""

    def __init__(self, densities, gains):
        from scipy.interpolate import CubicSpline
        densities, gains = _table('TabulatedGain', densities, gains)
        if not gains[0] < 0.0 < gains[-1]:
            raise ValueError(f'TabulatedGain must reach from absorption to gain, got {gains[0]:.4g} .. {gains[-1]:.4g} '
                             '1/m: extend the densities or take a wavelength nearer to the gain peak')
        self.densities, self.gains = densities, gains
        self.max_density = float(densities[-1])
        self._spline = CubicSpline(np.log(densities), gains)
        self._slope = self._spline.derivative()
        logarithm = np.log(densities)
        samples = np.interp(np.linspace(0.0, densities.size - 1.0, _MONOTONE_SAMPLES * (densities.size - 1) + 1),
                            np.arange(densities.size), logarithm)
        if np.min(self._slope(samples)) <= 0.0:
            at = float(np.exp(samples[np.argmin(self._slope(samples))]))
            raise ValueError(f'TabulatedGain: the gain does not grow with the density near {at:.4g} 1/m^3; restrict '
                             'or refine the densities, or take a wavelength nearer to the gain peak')
        self.transparency_density = float(self.density(0.0))

    def gain(self, density):
        density = _inside('gain', density, self.max_density)
        first = self.densities[0]
        inside = np.maximum(density, first)
        return self._spline(np.log(inside)) + (density - inside) * self._slope(math.log(first)) / first

    def differential(self, density):
        """dg / dN [m^2]."""
        inside = np.maximum(_inside('gain', density, self.max_density), self.densities[0])
        return self._slope(np.log(inside)) / inside

    def density(self, gain):
        """Density [1/m^3] of a gain between the ends of the table."""
        gain = float(gain)
        return float(bisect_increasing(
            lambda density: self.gain(density) - gain, self.densities[0], self.densities[-1],
            f'a gain of {gain:.4g} 1/m lies outside the table ({self.gains[0]:.4g} .. {self.gains[-1]:.4g} 1/m)'))


# ---- recombination ----
class Recombination:
    """R(N) = defect N + R_rad(N) + auger N^3 [1/(s m^3)]: defect [1/s], auger [m^6/s] and radiative, a number B [m^3/s]
    (R_rad = B N^2) or a pair (densities, rates) such as a gain map's spontaneous_rate (cubic spline of the
    logarithms, N^2 below the table, an error beyond it)."""

    def __init__(self, radiative, defect=0.0, auger=0.0):
        self.defect, self.auger = in_range('defect', defect, 0.0, 1e300), in_range('auger', auger, 0.0, 1e300)
        self._spline = None
        self.max_density = math.inf
        if np.ndim(radiative) == 0:
            self.coefficient = positive('radiative', radiative, 'm^3/s')
            return
        if len(radiative) != 2:
            raise ValueError('radiative must be a coefficient [m^3/s] or a pair (densities, rates)')
        from scipy.interpolate import CubicSpline
        densities, rates = _table('radiative', *radiative)
        if not (rates[0] > 0.0 and np.all(np.diff(rates) > 0.0)):
            raise ValueError('radiative: the rates must be > 0 and grow with the density')
        self.coefficient = float(rates[0] / densities[0] ** 2)
        self._first = float(densities[0])
        self.max_density = float(densities[-1])
        self._spline = CubicSpline(np.log(densities), np.log(rates))
        self._spline_slope = self._spline.derivative()

    def radiative_rate(self, density):
        density = _inside('recombination', density, self.max_density)
        square = self.coefficient * density ** 2
        if self._spline is None:
            return square
        return np.where(density < self._first, square, np.exp(self._spline(np.log(np.maximum(density, self._first)))))

    def radiative_slope(self, density):
        """dR_rad / dN [1/s]."""
        density = _inside('recombination', density, self.max_density)
        linear = 2.0 * self.coefficient * density
        if self._spline is None:
            return linear
        inside = np.maximum(density, self._first)
        return np.where(density < self._first, linear,
                        self.radiative_rate(inside) * self._spline_slope(np.log(inside)) / inside)

    def rate(self, density):
        density = np.asarray(density, dtype=np.float64)
        return self.radiative_rate(density) + density * (self.defect + self.auger * density ** 2)

    def slope(self, density):
        """dR / dN [1/s]."""
        density = np.asarray(density, dtype=np.float64)
        return self.radiative_slope(density) + self.defect + 3.0 * self.auger * density ** 2


# ---- diode ----
@dataclass(frozen=True)
class LaserDiode:
    """One uniform laser section; equations and definitions in the module header.

    gain: LogGain, TabulatedGain or an object with their gain / differential / density methods, transparency_density
    and max_density. active_thickness: summed thickness of the wells. confinement: summed confinement factor.
    left / right_reflectivity: power reflectivities of the facets at z = 0 and z = length (0 allowed in the
    travelling-wave model). spontaneous_factor: beta, per longitudinal mode. resonator_loss, resonator_left_share: the
    mirror loss [1/m] and left share of the output of a cavity that is not made by the two facets, such as a grating
    laser (travelling_wave.quarter_wave_mirror_loss); the lumped model takes them in place of the facet formulas."""
    length: float
    width: float
    active_thickness: float
    confinement: float
    group_index: float
    wavelength: float
    gain: object
    recombination: Recombination
    spontaneous_factor: float
    internal_loss: float
    left_reflectivity: float = 0.32
    right_reflectivity: float = 0.32
    injection_efficiency: float = 1.0
    compression: float = 0.0
    linewidth_enhancement: float = 0.0
    resonator_loss: float = None
    resonator_left_share: float = None

    def __post_init__(self):
        for name, unit in (('length', 'm'), ('width', 'm'), ('active_thickness', 'm'), ('confinement', ''),
                           ('group_index', ''), ('wavelength', 'm'), ('spontaneous_factor', ''),
                           ('injection_efficiency', '')):
            positive(name, getattr(self, name), unit)
        for name in ('confinement', 'spontaneous_factor', 'injection_efficiency', 'left_reflectivity',
                     'right_reflectivity'):
            in_range(name, getattr(self, name), 0.0, 1.0)
        if max(self.left_reflectivity, self.right_reflectivity) == 1.0:
            raise ValueError('a facet reflectivity of 1 has no output: use a value below 1')
        for name in ('internal_loss', 'compression'):
            in_range(name, getattr(self, name), 0.0, 1e300)
        if not math.isfinite(self.linewidth_enhancement):
            raise ValueError(f'linewidth_enhancement must be finite, got {self.linewidth_enhancement!r}')
        if (self.resonator_loss is None) != (self.resonator_left_share is None):
            raise ValueError('resonator_loss and resonator_left_share are given together or not at all')
        if self.resonator_loss is not None:
            positive('resonator_loss', self.resonator_loss, '1/m')
            in_range('resonator_left_share', self.resonator_left_share, 0.0, 1.0)

    # ---- geometry and light ----
    @property
    def active_area(self):
        """Cross-section of the active layers [m^2]."""
        return self.width * self.active_thickness

    @property
    def active_volume(self):
        return self.active_area * self.length

    @property
    def group_velocity(self):
        return C0 / self.group_index

    @property
    def reference_frequency(self):
        """c / wavelength [Hz]."""
        return C0 / self.wavelength

    @property
    def photon_energy(self):
        """[J]"""
        return PLANCK * self.reference_frequency

    @property
    def max_density(self):
        """End of the gain or recombination table [1/m^3] (inf without tables)."""
        return min(self.gain.max_density, self.recombination.max_density)

    # ---- cavity ----
    @property
    def mirror_loss(self):
        """alpha_m [1/m] (power)."""
        if self.resonator_loss is not None:
            return self.resonator_loss
        if min(self.left_reflectivity, self.right_reflectivity) == 0.0:
            raise ValueError('a facet without reflection makes no cavity: give both reflectivities > 0, or '
                             'resonator_loss and resonator_left_share of the grating')
        return -0.5 / self.length * math.log(self.left_reflectivity * self.right_reflectivity)

    @property
    def left_share(self):
        """Share of the output power that leaves at z = 0."""
        if self.resonator_loss is not None:
            return self.resonator_left_share
        _ = self.mirror_loss                                  # raises without a cavity
        left, right = self.left_reflectivity, self.right_reflectivity
        return (1.0 - left) / ((1.0 - left) + math.sqrt(left / right) * (1.0 - right))

    @property
    def photon_lifetime(self):
        """tau_p [s]."""
        return 1.0 / (self.group_velocity * (self.internal_loss + self.mirror_loss))

    @property
    def threshold_gain(self):
        """Gain of the active layers at threshold [1/m]."""
        return (self.internal_loss + self.mirror_loss) / self.confinement

    @property
    def threshold_density(self):
        """N_th [1/m^3] without compression."""
        return float(self.gain.density(self.threshold_gain))

    @property
    def threshold_current(self):
        """I_th [A], without the spontaneous emission into the mode."""
        return self.current(self.recombination.rate(self.threshold_density))

    # ---- carriers ----
    def pump_density(self, current):
        """Carriers injected per time and volume [1/(s m^3)] by currents >= 0 [A]."""
        current = np.asarray(current, dtype=np.float64)
        if not (np.all(np.isfinite(current)) and np.all(current >= 0.0)):
            raise ValueError('the current must be finite and >= 0 [A]')
        return self.injection_efficiency * current / (ELEMENTARY_CHARGE * self.active_volume)

    def current(self, pump_density):
        """Current [A] of a pump density [1/(s m^3)]."""
        return float(pump_density) * ELEMENTARY_CHARGE * self.active_volume / self.injection_efficiency

    def largest_density(self, pump_density):
        """Upper bound [1/m^3] of the steady carrier densities at pump densities (n,): no stimulated recombination, all
        light of the mode reabsorbed; cut at the end of the tables."""
        pump = np.asarray(pump_density, dtype=np.float64)

        def excess(density):
            return (self.recombination.rate(density)
                    - self.spontaneous_factor * self.recombination.radiative_rate(density))

        high = self.max_density
        if math.isinf(high):
            high = self.gain.transparency_density
            while excess(high) <= np.max(pump):
                high *= 2.0
        reached = np.minimum(pump, excess(high))
        return bisect_increasing(lambda density: excess(density) - reached, np.zeros_like(pump), high,
                                 'the recombination rate does not grow with the density')


# ---- table of the time loops ----
class RateTable:
    """Cubic pieces of g(N), R(N) and R_rad(N) on equal density cells from 0 to `largest` [1/m^3] (or the end of the
    diode's own tables): coefficients (cells, 3, 4) in powers of the position in the cell, for the time loops."""

    def __init__(self, diode, largest):
        largest = float(min(largest, diode.max_density))
        nodes = np.linspace(0.0, largest, _TABLE_CELLS + 1)
        nodes[-1] = largest
        self.spacing = largest / _TABLE_CELLS
        self.largest = largest
        rates = diode.recombination
        pairs = ((diode.gain.gain, diode.gain.differential), (rates.rate, rates.slope),
                 (rates.radiative_rate, rates.radiative_slope))
        self.coefficients = np.empty((_TABLE_CELLS, 3, 4))
        for column, (function, derivative) in enumerate(pairs):
            value, slope = np.asarray(function(nodes)), np.asarray(derivative(nodes)) * self.spacing
            rise = value[1:] - value[:-1]
            self.coefficients[:, column, 0] = value[:-1]
            self.coefficients[:, column, 1] = slope[:-1]
            self.coefficients[:, column, 2] = 3.0 * rise - 2.0 * slope[:-1] - slope[1:]
            self.coefficients[:, column, 3] = slope[:-1] + slope[1:] - 2.0 * rise
        if not np.all(np.isfinite(self.coefficients)):
            raise ValueError('the gain or recombination law is not finite between 0 and '
                             f'{largest:.4g} 1/m^3')

    def out_of_range(self, time) -> RuntimeError:
        """The error of a time loop whose density left the table."""
        return RuntimeError(f'the carrier density left the range 0 .. {self.largest:.4g} 1/m^3 of the gain and '
                            f'recombination laws at t = {time:.4g} s (a table that ends too early, too large a time '
                            'step, or a non-finite drive)')


# ---- from a gain map ----
def diode_from_gain_map(gain_map, *, confinement, length, width, group_index, internal_loss, defect, auger,
                        wavelength=None, wells=1, polarisation='te', spontaneous_factor=None, refractive_index=None,
                        **cavity) -> LaserDiode:
    """LaserDiode from a quantum_well.GainMap (or an object with its attributes wavelengths, densities, gain_te / _tm,
    spontaneous_emission, spontaneous_rate, well_thickness and methods log_fit, peak).

    wavelength None: a Fabry-Perot laser that runs at its gain peak: the logarithmic fit of the peak gain, at the peak
    wavelength of the threshold density. A number [m]: a laser held there by a grating: the gain at that wavelength.
    wells: how many times the mapped stack lies in the waveguide (uncoupled equal wells solved as one), confinement:
    the sum over all of them (an array is summed). defect [1/s] and auger [m^6/s]: the recombination that is not in the
    map (at 1.3 - 1.6 um Auger recombination is a large part of the threshold current). spontaneous_factor None: from
    the map by detailed balance at threshold; needs a cavity and the refractive_index of the wells the map was made
    with. cavity: the other fields of LaserDiode."""
    if polarisation not in ('te', 'tm'):
        raise ValueError(f"polarisation must be 'te' or 'tm', got {polarisation!r}")
    if int(wells) != wells or wells < 1:
        raise ValueError(f'wells must be a whole number >= 1, got {wells!r}')
    if spontaneous_factor is None and refractive_index is None:
        raise ValueError('give spontaneous_factor, or refractive_index to compute it from the gain map')
    from scipy.interpolate import CubicSpline
    order, columns = np.argsort(gain_map.wavelengths), np.argsort(gain_map.densities)
    wavelengths, densities = gain_map.wavelengths[order], gain_map.densities[columns]

    def at_wavelength(spectra, target):
        return CubicSpline(wavelengths, spectra[order][:, columns], axis=0)(target)

    def inside(target):
        if not wavelengths[0] <= target <= wavelengths[-1]:
            raise ValueError(f'wavelength {target:.5g} m lies outside the gain map ({wavelengths[0]:.5g} .. '
                             f'{wavelengths[-1]:.5g} m)')
        return float(target)

    if wavelength is None:
        fit = gain_map.log_fit(polarisation)
        gain, target = LogGain(fit.slope, fit.transparency_density), float(wavelengths[wavelengths.size // 2])
    else:
        target = inside(wavelength)
        gain = TabulatedGain(densities, at_wavelength(getattr(gain_map, f'gain_{polarisation}'), target))
    values = dict(cavity, length=length, width=width, active_thickness=int(wells) * gain_map.well_thickness,
                  confinement=float(np.sum(confinement)), group_index=group_index, wavelength=target, gain=gain,
                  recombination=Recombination((densities, gain_map.spontaneous_rate[columns]), defect, auger),
                  spontaneous_factor=1e-5 if spontaneous_factor is None else spontaneous_factor,
                  internal_loss=internal_loss)
    diode = LaserDiode(**values)
    if wavelength is not None and spontaneous_factor is not None:
        return diode
    threshold = diode.threshold_density
    if threshold > densities[-1]:
        raise ValueError(f'the threshold density {threshold:.4g} 1/m^3 (threshold gain {diode.threshold_gain:.4g} 1/m) '
                         f'lies beyond the gain map ({densities[-1]:.4g} 1/m^3)')
    if wavelength is None:
        peak = gain_map.peak(polarisation)
        used = peak.interior[columns]
        if threshold < densities[used][0]:
            raise ValueError(f'no gain peak inside the wavelength range at the threshold density {threshold:.4g} 1/m^3')
        values['wavelength'] = inside(np.interp(threshold, densities[used], peak.wavelength[columns][used]))
    if spontaneous_factor is None:
        target, index = values['wavelength'], positive('refractive_index', refractive_index)
        energy = PLANCK * C0 / target
        te, tm, emission = (float(CubicSpline(np.log(densities), at_wavelength(spectra, target))(math.log(threshold)))
                            for spectra in (gain_map.gain_te, gain_map.gain_tm, gain_map.spontaneous_emission))
        amplifying, mean = te if polarisation == 'te' else tm, (2.0 * te + tm) / 3.0
        if not (amplifying > 0.0 and mean > 0.0 and emission > 0.0):
            raise ValueError(f'no gain at {target:.5g} m and the threshold density {threshold:.4g} 1/m^3: '
                             'give spontaneous_factor')
        gain_inversion = (math.pi ** 2 * HBAR ** 3 * C0 ** 2 / (index ** 2 * energy ** 2)
                          * emission / ELEMENTARY_CHARGE * amplifying / mean)             # g n_sp [1/m]
        values['spontaneous_factor'] = (
            diode.confinement * diode.group_velocity * gain_inversion
            / (diode.active_volume * float(diode.recombination.radiative_rate(threshold))))
    return LaserDiode(**values)
