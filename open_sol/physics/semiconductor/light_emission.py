"""Light emission in the active region of a drift-diffusion device: spontaneous emission (LED), stimulated emission into
one guided mode of a given optical power (amplifier) or of a power that the carriers and the photons find together
(laser: the photon balance of the cavity is one bordered row of the Newton system). LightEmission is held as
DriftDiffusionCore.light (travelling_light.TravellingLight: light that changes along a 3D device); gain laws and
radiative rates are functions of the carrier density. Host numpy float64."""
# Carriers. The density of the gain law is N = sqrt(n p) of a site: N = n = p in a neutral active layer, and with
# Boltzmann statistics a function of the quasi-Fermi separation dF = q (phi_p - phi_n) alone (n p = n_i^2 e^(dF / kT)),
# so the material is transparent at one separation wherever n and p differ. n and p are the bulk densities of the well
# material in the drift-diffusion (band edges, N_c, N_v): no subbands, no capture between barrier and well states.
#   spontaneous: R_sp = B(N) (n p - n_i^2 gamma) net pairs per m^3 s, B the material's coefficient or R_table(N) / N^2;
#                0 at equilibrium. It replaces the material's radiative recombination in the active region.
#   stimulated:  R_st = v_g g(N) s phi, s photons per metre of the mode, phi [1/m^2] its transverse intensity profile,
#                integral of phi over the whole cross-section = 1; g < 0 absorbs (generates pairs).
# Both are recombination: they enter _recombination, so the residual, the site blocks of the Jacobian, the recombination
# field, the contact currents and the heat hold them.
# Photons. P = h nu v_g s is the guided power. ds / dt = v_g (G - alpha) s + v_g S, modal gain G = integral of g phi,
# alpha = alpha_i + alpha_m, alpha_m = ln(1 / (R_1 R_2)) / (2 L), v_g S = beta x integral of B n p. The steady state is
# solved as
#     F(s, x) = alpha - G(x) - S(x) / s = 0,
# which increases with s and is concave: below threshold s = S / (alpha - G), above it G is clamped just under alpha.
# S has a floor (_SEED x alpha photons per metre) so that s > 0 without spontaneous emission. Newton, sigma = ds / s:
#     [J  b] [dx   ]   [-r]    b = s dr / ds,  c = dF / dx,  d = S / s;
#     [c  d] [sigma] = [-F]    dx = x_0 - w sigma,  J x_0 = -r,  J w = b,  sigma = -(F + c x_0) / (d - c w),
# one more solve on the factor of J per factorisation. The small-signal row is c x + (d + j omega / v_g) sigma = 0.
# Mirror planes: a window of 1 / m of the device holds 1 / m of the mode: site weights m phi_i A_i, and per-metre totals
# are m x the window's.
# Cells that are volumes V_i (3D, (r, z): set_volumes): the light path of the whole device has the length L, s stays the
# mean number of photons per metre of it (s L photons in the cavity) and phi = L x the normalised distribution psi
# [1/m^3] of the photons, so A_i -> V_i / L above and a device that is uniform along the light gives the planar numbers.
# A resonance has no mirrors: alpha_m = omega / (Q v_g) of its quality factor, L drops out of every power. Photon energy
# is where eps |E|^2 is: psi = n^2 |E|^2 / integral, with v_g = c / n_g of the active material.
import math

import numpy as np

from ...core.constants import C0, ELEMENTARY_CHARGE, PLANCK

LED, AMPLIFIER, LASER = 'led', 'amplifier', 'laser'
LIGHT_MODES = (LED, AMPLIFIER, LASER)
_SEED = 1e-15                  # photons per metre a cavity without spontaneous emission holds far below threshold
_COLD_DETUNING = 0.1           # least (alpha - G) / alpha of the photon estimate of a start state
_LARGEST_DECREASE = 5.0        # e-foldings the photon number may fall by in one Newton step ...
_LARGEST_GROWTH = 1e4          # ... and the factor it may rise by
_TRANSPARENCY_TOLERANCE = 2.0  # [kT] between the photon energy and the quasi-Fermi separation at transparency


# ---- gain laws and radiative rates of the density N [1/m^3] ----
class LogarithmicGain:
    """g = g_0 ln(N / N_tr) [1/m], below N_tr its tangent g_0 (N / N_tr - 1) (an unpumped layer absorbs g_0)."""

    last_density = math.inf

    def __init__(self, slope, transparency_density):
        if not (_positive(slope) and _positive(transparency_density)):
            raise ValueError(f'a logarithmic gain needs g_0 > 0 1/m and N_tr > 0 1/m^3, got {slope}, '
                             f'{transparency_density}')
        self.slope, self.transparency_density = float(slope), float(transparency_density)

    def evaluate(self, density):
        """(g, dg / dN) of an array of densities."""
        ratio = density / self.transparency_density
        above = np.maximum(ratio, 1.0)
        return (self.slope * np.where(ratio > 1.0, np.log(above), ratio - 1.0),
                self.slope / (above * self.transparency_density))


class LinearGain:
    """g = a (N - N_tr) [1/m], a [m^2] the differential gain."""

    last_density = math.inf

    def __init__(self, differential_gain, transparency_density):
        if not (_positive(differential_gain) and _positive(transparency_density)):
            raise ValueError(f'a linear gain needs a > 0 m^2 and N_tr > 0 1/m^3, got {differential_gain}, '
                             f'{transparency_density}')
        self.differential_gain = float(differential_gain)
        self.transparency_density = float(transparency_density)

    def evaluate(self, density):
        return (self.differential_gain * (density - self.transparency_density),
                np.full(np.shape(density), self.differential_gain))


class TabulatedGain:
    """g(N) through (densities, gains): monotone cubic (PCHIP) in ln N, below the first density its tangent in N, above
    the last one its tangent in ln N (Newton iterates; a converged state there is refused: check_density).
    transparency_density: the largest density where g rises through 0, None without one in the table."""

    remedy = 'extend the table'   # against a density beyond the last row (check_density)

    def __init__(self, densities, gains):
        from scipy.interpolate import PchipInterpolator
        densities, gains = _table(densities, gains, 'gain table')
        self.first_density, self.last_density = float(densities[0]), float(densities[-1])
        self._curve = PchipInterpolator(np.log(densities), gains)
        self._slope = self._curve.derivative()
        self.transparency_density = None
        rising = np.flatnonzero((gains[:-1] < 0.0) & (gains[1:] >= 0.0))
        if rising.size:
            k = int(rising[-1])
            lower, upper = math.log(densities[k]), math.log(densities[k + 1])
            for _ in range(60):   # bisection: the cubic is monotone between two table points
                middle = 0.5 * (lower + upper)
                lower, upper = (middle, upper) if self._curve(middle) < 0.0 else (lower, middle)
            self.transparency_density = math.exp(upper)

    def evaluate(self, density):
        safe = np.maximum(density, self.first_density)
        logarithm = np.log(safe)
        last = math.log(self.last_density)
        inside = np.minimum(logarithm, last)
        gain, slope = self._curve(inside), self._slope(inside)   # slope = dg / dln N
        offset = (logarithm - inside) + np.minimum(density / self.first_density - 1.0, 0.0)
        return gain + slope * offset, slope / safe


class TabulatedEmission:
    """Radiative coefficient B(N) = R(N) / N^2 [m^3/s] of a table of the spontaneous rate R [1/(m^3 s)]: monotone cubic
    of ln B in ln N, constant below the first density (R ~ N^2), its tangent above the last one."""

    remedy = 'extend the table'

    def __init__(self, densities, rates):
        from scipy.interpolate import PchipInterpolator
        densities, rates = _table(densities, rates, 'spontaneous emission table')
        if not np.all(rates > 0.0):
            raise ValueError('a spontaneous emission table needs rates > 0 1/(m^3 s)')
        self.first_density, self.last_density = float(densities[0]), float(densities[-1])
        logarithm = np.log(densities)
        self._curve = PchipInterpolator(logarithm, np.log(rates) - 2.0 * logarithm)
        self._slope = self._curve.derivative()

    def evaluate(self, density):
        """(B, dB / dN) of an array of densities."""
        safe = np.maximum(density, self.first_density)
        logarithm = np.log(safe)
        inside = np.minimum(logarithm, math.log(self.last_density))
        slope = np.where(density < self.first_density, 0.0, self._slope(inside))
        coefficient = np.exp(self._curve(inside) + slope * (logarithm - inside))
        return coefficient, coefficient * slope / safe


def _positive(value) -> bool:
    return math.isfinite(value) and value > 0.0


def _table(densities, values, what):
    densities = np.asarray(densities, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if (densities.ndim != 1 or densities.size < 2 or values.shape != densities.shape
            or not (np.all(np.isfinite(densities)) and np.all(np.isfinite(values)))
            or not (densities[0] > 0.0 and np.all(np.diff(densities) > 0.0))):
        raise ValueError(f'a {what} needs at least two rows of finite numbers with densities > 0 that increase')
    return densities, values


# ---- mode profiles ----
def mode_axis(edges, centre, half_width, images):
    """Mean of a normalised Gaussian intensity [1/m] over the cells between `edges` [m]: e^-2 half-width half_width [m]
    about `centre`; half_width None: uniform over the window. images: 2 per mirror face on this axis: the profile is
    then normalised over the window and its images; without one the part beyond the window is missing from it."""
    edges = np.asarray(edges, dtype=np.float64)
    if half_width is None:
        return np.full(edges.size - 1, 1.0 / (images * (edges[-1] - edges[0])))
    from scipy.special import erf
    share = 0.5 * np.diff(erf(math.sqrt(2.0) * (edges - centre) / half_width))
    if images > 1.0:
        total = images * float(np.sum(share))
        if not total > 0.0:
            raise ValueError('the mode profile is 0 in the whole window: check the mode centre')
        share = share / total
    return share / np.diff(edges)


# ---- the bordered row of the photon balance ----
class PhotonBorder:
    """Elimination of the photon row (header): row c, response w = J^-1 b and diagonal d. guard: a pivot d -
    c w <= 0 (an absorbing region that bleaches faster than the cavity loses photons: no stable state there) becomes d,
    so the Newton step stays a descent; off for the complex small-signal pivot."""

    def __init__(self, row, response, diagonal, guard=True):
        self.row, self.response = row, response
        pivot = diagonal - row @ response
        self.pivot = diagonal if guard and not pivot > 0.0 else pivot

    def correct(self, solution, residual=0.0):
        """(dx, sigma) from x_0 = J^-1 rhs and the photon residual F."""
        sigma = -(residual + self.row @ solution) / self.pivot
        return solution - sigma * self.response, sigma


class LightEmission:
    """The active region `mask` (flat window cells) of a device and its light (module header). mode: LED (no guided
    mode), AMPLIFIER (guided power `power` [W] given) or LASER. wavelength [m] in vacuum; length [m] of the device along
    the light; extraction: share of the spontaneous photons that leave as light; gain, emission: laws of the density
    (evaluate); emission None: the material's radiative coefficient. AMPLIFIER / LASER: group_index, internal_loss
    alpha_i [1/m], confinement (None: from the profile). LASER: power reflectivities (R_1, R_2) or, instead of them, the
    quality_factor of the empty resonator without the internal loss, spontaneous_factor beta: share of the spontaneous
    photons emitted into the mode.
    intensity (flat window array [1/m^2], None: uniform over the active region, which needs a confinement), multiplicity
    m (2 per mirror plane) and depth [m] (length; 1 where cell volumes are 3D: set_volumes) are set before prepare."""

    travelling = False               # the light has one power all along the device (TravellingLight: a power per plane)

    def __init__(self, label, mode, mask, wavelength, *, length=1.0, extraction=1.0, gain=None, emission=None,
                 group_index=None, internal_loss=0.0, reflectivities=None, spontaneous_factor=0.0, power=0.0,
                 confinement=None, quality_factor=None):
        self.label = label
        if mode not in LIGHT_MODES:
            raise ValueError(f'{label}: mode must be one of {LIGHT_MODES}, got {mode!r}')
        if not (_positive(wavelength) and _positive(length) and 0.0 <= extraction <= 1.0):
            raise ValueError(f'{label}: needs a wavelength > 0 m, a length > 0 m and an extraction efficiency in 0..1, '
                             f'got {wavelength}, {length}, {extraction}')
        self.mode, self.solved, self.guided = mode, mode == LASER, mode != LED
        self.mask = np.asarray(mask, dtype=bool).ravel().copy()
        self.photon_energy = PLANCK * C0 / (wavelength * ELEMENTARY_CHARGE)   # eV
        self.wavelength = float(wavelength)
        self.length = self.depth = float(length)
        self.span = 1.0                  # metres of the light path the cell sizes hold (planar 2D: per metre)
        self.extraction = float(extraction)
        self.gain, self.emission = gain, emission
        self.group_velocity, self.internal_loss, self.mirror_loss = 0.0, 0.0, 0.0
        self.reflectivities, self.spontaneous_factor, self.power = None, 0.0, 0.0
        self.quality_factor = None
        self.confinement = None
        self.intensity, self.multiplicity = None, 1.0
        self.photons = 0.0               # s [1/m] of the state (the last accepted Newton state)
        self._ramp = (0.0, 0.0)          # AMPLIFIER: s at the start and the end of a continuation
        self.sites = None
        self.transparency_separation = None
        if not self.guided:
            return
        if gain is None or not (group_index is not None and _positive(group_index)):
            raise ValueError(f'{label}: a guided mode needs a gain law and a group index > 0')
        if not (math.isfinite(internal_loss) and internal_loss >= 0.0):
            raise ValueError(f'{label}: internal_loss must be >= 0 1/m, got {internal_loss}')
        if confinement is not None and not 0.0 < confinement <= 1.0:
            raise ValueError(f'{label}: confinement must be in 0..1 (> 0), got {confinement}')
        self.group_velocity, self.internal_loss = C0 / float(group_index), float(internal_loss)
        self.confinement = None if confinement is None else float(confinement)
        if mode == AMPLIFIER:
            self.set_power(power)
            return
        if not 0.0 <= spontaneous_factor <= 1.0:
            raise ValueError(f'{label}: spontaneous_factor must be in 0..1, got {spontaneous_factor}')
        self.spontaneous_factor = float(spontaneous_factor)
        if quality_factor is not None:
            if not _positive(quality_factor):
                raise ValueError(f'{label}: quality_factor must be > 0, got {quality_factor}')
            self.quality_factor = float(quality_factor)
        elif reflectivities is None or not all(0.0 < value <= 1.0 for value in reflectivities) \
                or not reflectivities[0] * reflectivities[1] < 1.0:
            raise ValueError(f'{label}: a laser needs two mirror reflectivities in 0..1 (> 0), one of them < 1, '
                             f'got {reflectivities}')
        else:
            self.reflectivities = tuple(float(value) for value in reflectivities)
        self.mirror_loss = self._mirror_loss()

    def _mirror_loss(self) -> float:
        """alpha_m [1/m]: the light that leaves the cavity per metre of travel."""
        if self.quality_factor is not None:
            return 2.0 * math.pi * C0 / (self.wavelength * self.group_velocity * self.quality_factor)
        return -math.log(self.reflectivities[0] * self.reflectivities[1]) / (2.0 * self.length)

    def set_volumes(self, path) -> None:
        """The cell sizes are volumes of the whole device, `path` [m] long along the light (mirror images included)."""
        self.depth, self.span, self.length = 1.0, float(path), float(path)
        if self.mode == LASER:
            self.mirror_loss = self._mirror_loss()

    @property
    def total_loss(self) -> float:
        """alpha = alpha_i + alpha_m [1/m]: the threshold modal gain of a laser."""
        return self.internal_loss + self.mirror_loss

    @property
    def power_per_photon(self) -> float:
        """h nu v_g [W m]: the guided power of one photon per metre."""
        return self.photon_energy * ELEMENTARY_CHARGE * self.group_velocity

    def set_power(self, power) -> None:
        """Guided power [W] of an amplifier; the next solve ramps to it."""
        if self.mode != AMPLIFIER or not (math.isfinite(power) and power >= 0.0):
            raise ValueError(f'{self.label}: the optical power belongs to an amplifier and must be >= 0 W, got {power}')
        self.power = float(power)

    # --- set-up (every set_inputs) --------------------------------------------------------------------------------

    def prepare(self, core) -> None:
        """Active sites and mode weights for the core's current inputs; takes the radiative recombination of the active
        sites over (core.radiative = 0 there)."""
        active = self.mask & core.semiconductor & ~core.contact_cells
        if not active.any():
            raise ValueError(f'{self.label}: the active region holds no free semiconductor cell (n_intrinsic > 0, not '
                             'held by a contact)')
        self.sites = sites = np.flatnonzero(active)
        self.area, self.scale = core.cell_area[sites], core.scale
        self.material_coefficient = core.radiative[sites].copy()
        core.radiative[sites] = 0.0
        if self.emission is None and not np.any(self.material_coefficient > 0.0) and not self.guided:
            raise ValueError(f'{self.label}: the active region emits nothing: give the material a '
                             'radiative_recombination or the feature a spontaneous_table')
        if self.guided:
            self._prepare_mode(core)
            self._check_transparency(core)

    def _prepare_mode(self, core) -> None:
        sites, images = self.sites, self.multiplicity
        if self.intensity is None:
            if self.confinement is None:
                raise ValueError(f'{self.label}: a mode profile that is uniform over the active region needs its '
                                 'confinement')
            self.profile = np.full(sites.size, self.confinement * self.span / (images * float(np.sum(self.area))))
            spread = np.zeros(core.n_cells)
            spread[sites] = self.area
        else:
            intensity = np.asarray(self.intensity, dtype=np.float64)
            self.profile = intensity[sites]
            overlap = images * float(np.sum(self.profile * self.area)) / self.span
            if not overlap > 0.0:
                raise ValueError(f'{self.label}: the mode profile is 0 in the whole active region')
            if self.confinement is not None:
                self.profile = self.profile * (self.confinement / overlap)
            spread = intensity * core.cell_area
        self.weights = images * self.profile * self.area / self.span   # sum = the confinement factor
        self.loss_share = spread / float(np.sum(spread))   # where the internal loss heats (sum 1 over the window)

    def _check_transparency(self, core) -> None:
        """Quasi-Fermi separation [eV] of the well material at the gain law's transparency density against the photon
        energy (Bernard-Duraffourg: equal where the light sees no net gain)."""
        density = self.gain.transparency_density
        if core.site_temperature is not None:
            core.model_check.warn(f'{self.label}: the gain law does not follow the coupled lattice temperature',
                                  'the threshold current rises with temperature only through the carriers '
                                  '(recombination, leakage), not through the gain', key=(self.label, 'temperature'))
        if density is None:
            return
        scaled = np.full(core.n_cells, density / core.scale)
        terms = core._carrier_terms(scaled, scaled)
        degeneracy = None if terms is None else terms.degeneracy_product()
        tau = 1.0 if core.statistics.tau is None else core.statistics.tau[self.sites]
        logarithm = 2.0 * np.log(density / core.n_intrinsic[self.sites])
        if degeneracy is not None:
            logarithm = logarithm - np.log(degeneracy[self.sites])
        separation = float(np.average(core.vt * tau * logarithm, weights=self.area))
        self.transparency_separation = separation
        if abs(separation - self.photon_energy) > _TRANSPARENCY_TOLERANCE * core.vt:
            core.model_check.warn(
                f'{self.label}: at the transparency density {density:.3g} 1/m^3 the active material has a quasi-Fermi '
                f'separation of {separation:.4g} eV, but the photon energy is {self.photon_energy:.4g} eV: at '
                'transparency the two are equal',
                f'the voltage is off by about {separation - self.photon_energy:+.2g} V and the heat of each emitted '
                'photon by as much; set the band gap or the densities of states of the active material so that they '
                'agree (quantum_well.well_material)', key=(self.label, 'transparency'))

    # --- photons beside the solve ---------------------------------------------------------------------------------

    border = PhotonBorder            # elimination of the photon rows beside the Jacobian (its photon_system)

    @property
    def lit(self) -> bool:
        return self.photons > 0.0

    def site_photons(self):
        """Photons per metre of the light path at the active sites (one number: the same everywhere)."""
        return self.photons

    def restore(self, photons) -> None:
        """Photons of a kept state (converged_state 'photons'; None: dark)."""
        self.photons = 0.0 if photons is None or np.ndim(photons) else float(photons)

    def start(self, core, state, photons=None) -> None:
        """Photons beside the scaled start `state` of a continuation: `photons` of an earlier solve, else of a dark
        cavity; an amplifier ramps from them to its power."""
        if np.ndim(photons):   # kept by light that travels along the device
            photons = None
        if self.mode == AMPLIFIER:
            first = 0.0 if photons is None else float(photons)
            self._ramp = (first, self.power / self.power_per_photon)
            self.photons = first
        elif self.solved:
            if photons is None or not _positive(float(photons)):
                electrons, holes = self._carriers(state)
                gain = float(self.weights @ self.gain.evaluate(np.sqrt(electrons * holes))[0])
                source = self._mode_source(electrons, holes)[0]
                photons = source / max(self.total_loss - gain, _COLD_DETUNING * self.total_loss)
            self.photons = float(photons)

    def follow(self, position) -> None:
        """An amplifier's photons at `position` (0..1) of a continuation."""
        if self.mode == AMPLIFIER:
            first, last = self._ramp
            self.photons = last if position >= 1.0 else first + position * (last - first)

    def advance(self, sigma) -> None:
        """Newton update sigma = ds / s of a laser's photons (an exponential decrease: s > 0)."""
        self.photons *= (1.0 + min(sigma, _LARGEST_GROWTH) if sigma >= 0.0
                         else math.exp(max(sigma, -_LARGEST_DECREASE)))

    # --- terms of the solve ---------------------------------------------------------------------------------------

    def _carriers(self, state):
        """(n, p) [1/m^3] of the active sites of a scaled state."""
        return state[self.sites, 1] * self.scale, state[self.sites, 2] * self.scale

    def _coefficient(self, density):
        """(B, dB / dN) of the active sites."""
        if self.emission is None:
            return self.material_coefficient, 0.0
        return self.emission.evaluate(density)

    def add_recombination(self, electrons, holes, excess, slopes, recombination, dr_dn, dr_dp, weight) -> None:
        """Add the net spontaneous and stimulated rates and their derivatives (per site, physical) to the core's sums in
        place: excess = n p - n_i^2 gamma and its derivatives `slopes`; weight as in _recombination."""
        sites = self.sites
        n, p = electrons[sites], holes[sites]
        density = np.sqrt(n * p)
        dn, dp = 0.5 * density / n, 0.5 * density / p   # dN / dn, dN / dp
        weight = np.broadcast_to(weight, electrons.shape)[sites]
        coefficient, slope = self._coefficient(density)
        rate = coefficient * excess[sites]
        rate_dn = coefficient * slopes[0][sites] + slope * dn * excess[sites]
        rate_dp = coefficient * slopes[1][sites] + slope * dp * excess[sites]
        if self.guided and self.lit:
            gain, gain_slope = self.gain.evaluate(density)
            flux = self.group_velocity * self.site_photons() * self.profile
            rate = rate + flux * gain
            rate_dn = rate_dn + flux * gain_slope * dn
            rate_dp = rate_dp + flux * gain_slope * dp
        recombination[sites] += weight * rate
        dr_dn[sites] += weight * rate_dn
        dr_dp[sites] += weight * rate_dp

    def _mode_source(self, n, p):
        """(S, B, dB / dN, n p): S = the spontaneous photons per metre and metre of travel into the mode, with the
        floor."""
        product = n * p
        coefficient, slope = self._coefficient(np.sqrt(product))
        source = (self.spontaneous_factor * self.multiplicity / self.group_velocity
                  * float(np.sum(self.area * coefficient * product)) / self.span)
        return source + _SEED * self.total_loss, coefficient, slope, product

    def photon_residual(self, state) -> float:
        """F = alpha - G - S / s of a scaled state and the current photons."""
        n, p = self._carriers(state)
        gain, _ = self.gain.evaluate(np.sqrt(n * p))
        return self.total_loss - float(self.weights @ gain) - self._mode_source(n, p)[0] / self.photons

    def photon_system(self, state):
        """(F, c, b, d) of the bordered row of a scaled state (flat vectors c = dF / dx, b = s dr / ds; d = S
        / s)."""
        n, p = self._carriers(state)
        density = np.sqrt(n * p)
        gain, gain_slope = self.gain.evaluate(density)
        source, coefficient, slope, product = self._mode_source(n, p)
        photons, size = self.photons, state.size
        columns = state.shape[1]
        into_mode = (self.spontaneous_factor * self.multiplicity * self.area
                     / (self.group_velocity * photons * self.span))
        # dF per dn / n: d ln N = dn / (2 n), n p and B n p follow
        per_log = -(0.5 * density * (self.weights * gain_slope + into_mode * slope * product)
                    + into_mode * coefficient * product)
        row, column = np.zeros(size), np.zeros(size)
        electron, hole = columns * self.sites + 1, columns * self.sites + 2
        row[electron], row[hole] = per_log / state[self.sites, 1], per_log / state[self.sites, 2]
        column[electron] = column[hole] = (self.area * self.group_velocity * photons * self.profile * gain
                                           / self.scale)
        residual = self.total_loss - float(self.weights @ gain) - source / photons
        return residual, row, column, source / photons

    # --- results --------------------------------------------------------------------------------------------------

    def check_density(self, core, state) -> None:
        """Refuse a converged state whose density lies beyond the last row of a table (overridable: extrapolated)."""
        n, p = self._carriers(state)
        density = float(np.max(np.sqrt(n * p)))
        for law, name in ((self.gain, 'gain'), (self.emission, 'spontaneous emission')):
            if law is not None and density > law.last_density * (1.0 + 1e-9):
                core.model_check.refuse(
                    f'{self.label}: the density in the active region reaches {density:.4g} 1/m^3, beyond the last row '
                    f'({law.last_density:.4g} 1/m^3) of the {name} table: {law.remedy}',
                    f'the {name} is extrapolated linearly in the logarithm of the density',
                    key=(self.label, name, 'table end'))

    def _photon_rates(self, core, state, terms):
        """Per active site and second (drawn window): (net spontaneous pairs, photons spontaneously emitted into the
        mode, net stimulated pairs, gain [1/m])."""
        n, p = self._carriers(state)
        density = np.sqrt(n * p)
        coefficient, _ = self._coefficient(density)
        equilibrium = core.n_intrinsic[self.sites] ** 2
        degeneracy = None if terms is None else terms.degeneracy_product()
        if degeneracy is not None:
            equilibrium = equilibrium * degeneracy[self.sites]
        spontaneous = self.area * coefficient * (n * p - equilibrium)
        if not self.guided:
            return spontaneous, np.zeros(n.size), np.zeros(n.size), np.zeros(n.size)
        gain, _ = self.gain.evaluate(density)
        return (spontaneous, self.spontaneous_factor * self.area * coefficient * n * p,
                self.area * self.group_velocity * self.site_photons() * self.profile * gain, gain)

    def light_leaving(self, core, state, terms):
        """Photon energy per second that leaves each site as light [eV / s per metre, in 3D and (r, z) eV / s] in the
        drawn window: photons into the mode (stimulated, and the spontaneous share beta) minus the internal loss where
        the mode heats, plus the extracted share of the other spontaneous photons. Sum x q x multiplicity = the power
        through the mirrors of a laser, the net power an amplifier adds to its mode, plus the extracted light."""
        spontaneous, into_mode, stimulated, _ = self._photon_rates(core, state, terms)
        leaving = np.zeros(core.n_cells)
        leaving[self.sites] = stimulated + into_mode + self.extraction * (spontaneous - into_mode)
        if self.guided and self.internal_loss > 0.0:
            leaving -= self._absorbed()
        return self.photon_energy * leaving

    def _absorbed(self):
        """Photons per second the internal loss takes from the mode, per window cell (drawn window)."""
        return (self.group_velocity * self.internal_loss * self.photons * self.span / self.multiplicity
                * self.loss_share)

    def report(self, core, state) -> dict:
        """Totals of the whole device (mirror images included) for a converged scaled state: rates [1/s] over the depth,
        powers [W], gains [1/m], densities [1/m^3], separations [eV]."""
        terms = core._carrier_terms(state[:, 1], state[:, 2])
        spontaneous, into_mode, stimulated, _ = self._photon_rates(core, state, terms)
        total, _, _ = core._recombination(state[:, 1], state[:, 2], terms=terms)
        images = self.multiplicity * self.depth
        energy = self.photon_energy * ELEMENTARY_CHARGE
        n, p = self._carriers(state)
        density = np.sqrt(n * p)
        phi_n, phi_p = core.statistics.quasi_fermi(state[:, 0], core.statistics.terms(state[:, 1], state[:, 2]))
        separation = (phi_p - phi_n)[self.sites] * core.vt
        spontaneous_rate = images * float(np.sum(spontaneous))
        extracted = energy * self.extraction * images * float(np.sum(spontaneous - into_mode))
        values = {'photon_energy': self.photon_energy,
                  'density_mean': float(np.average(density, weights=self.area)), 'density_max': float(np.max(density)),
                  'quasi_fermi_separation': float(np.average(separation, weights=self.area)),
                  'spontaneous_rate': spontaneous_rate,
                  'stimulated_rate': images * float(np.sum(stimulated)),
                  'active_recombination_rate': images * core.scale * float(np.sum(self.area * total[self.sites])),
                  'spontaneous_power': extracted}
        if not self.guided:
            return {**values, 'output_power': extracted}
        gain, _ = self.gain.evaluate(density)
        modal = float(self.weights @ gain)
        values.update(confinement=float(np.sum(self.weights)), modal_gain=modal)
        return {**values, **self._mode_report(modal)}

    def _mode_report(self, modal) -> dict:
        """report()'s photons and powers of the guided mode at the modal gain [1/m]."""
        values = {'photons_per_length': self.photons, 'mode_power': self.power_per_photon * self.photons}
        if self.mode == AMPLIFIER:
            net = modal - self.internal_loss
            return {**values, 'net_gain': net, 'added_power': net * values['mode_power'] * self.length}
        output = self.power_per_photon * self.mirror_loss * self.photons * self.length
        values.update(threshold_gain=self.total_loss, output_power=output)
        if self.reflectivities is None:   # a resonator: its light leaves in every direction
            return values
        left, right = self.facet_shares()
        return {**values, 'output_power_left': left * output, 'output_power_right': right * output}

    def facet_shares(self):
        """Shares of the output power through the facets of R_1 and R_2 (two counter-running waves in the cavity):
        (1 - R_1) / ((1 - R_1) + sqrt(R_1 / R_2) (1 - R_2)) and the rest."""
        first, second = self.reflectivities
        left = (1.0 - first) / ((1.0 - first) + math.sqrt(first / second) * (1.0 - second))
        return left, 1.0 - left

    def output_gradient(self, state, terms, equilibrium):
        """d(output power [W]) / d(scaled state) of an LED, flat (3 n_cells); equilibrium = n_i^2 per active site."""
        n, p = self._carriers(state)
        density = np.sqrt(n * p)
        coefficient, slope = self._coefficient(density)
        dexcess_dn, dexcess_dp = p, n
        excess = n * p - equilibrium
        degeneracy = None if terms is None else terms.degeneracy_product()
        if degeneracy is not None:
            occupied = equilibrium * degeneracy[self.sites]
            excess = n * p - occupied
            dexcess_dn = p - occupied * terms.lam_n[self.sites] / self.scale
            dexcess_dp = n - occupied * terms.lam_p[self.sites] / self.scale
        factor = (self.photon_energy * ELEMENTARY_CHARGE * self.extraction * self.multiplicity * self.depth * self.scale
                  * self.area)
        gradient = np.zeros(state.shape)
        gradient[self.sites, 1] = factor * (coefficient * dexcess_dn + slope * 0.5 * density / n * excess)
        gradient[self.sites, 2] = factor * (coefficient * dexcess_dp + slope * 0.5 * density / p * excess)
        return gradient.ravel()
