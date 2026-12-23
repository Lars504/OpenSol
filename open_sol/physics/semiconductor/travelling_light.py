"""Light that changes along a 3D drift-diffusion device: TravellingLight, a light_emission.LightEmission whose guided
mode is a forward and a backward wave over the cell planes across the light axis (optical amplifier with an input power,
laser with two facets): longitudinal hole burning and gain saturation along the device. The waves are unknowns of the
Newton system beside the carriers (several bordered rows, WaveBorder). Host numpy float64."""
# Plane k of width h_k (k = 0 .. K - 1 along the light): q+ and q- are the photons per metre (power / (h nu v_g)) of the
# two waves on its faces, G_k = m sum of g_i phi_i A_i its modal gain (A_i = V_i / h_k, phi [1/m^2] the transverse
# profile with integral 1 over each plane, m the mirror images across the light) and S_k = beta m / v_g sum of A_i B n p
# the spontaneous photons per metre and metre of travel, half to each wave. In steady state, incoherent (powers add),
#     dq+ / dz = (G - alpha_i) q+ + S / 2,     -dq- / dz = (G - alpha_i) q- + S / 2.
# With gain and source constant in a plane, x = (G_k - alpha_i) h_k, e = S_k h_k / 2 and the functions
# f_1 = (e^x - 1) / x, f_2 = (f_1 - 1) / x, f_3 = (f_2 - 1/2) / x the solution is exact:
#     q+_(k+1) = q+_k e^x + e f_1,     q-_k = q-_(k+1) e^x + e f_1,
#     mean of q+ + q- over the plane:  s_k = (q+_k + q-_(k+1)) f_1 + 2 e f_2,
# so x s_k + 2 e = the photons (per metre) the two waves gain in the plane. The carriers of the plane see s_k:
# R_st = v_g g s_k phi; summed over the plane that is the same number, so photons and pairs balance exactly.
# Ends: q+_0 = R_1 q-_0 + input, q-_K = R_2 q+_K. Around the cavity ln(R_1 R_2) + 2 sum of x_k = 0 at threshold without
# spontaneous emission: the mean gain is alpha_i + ln(1 / (R_1 R_2)) / (2 L), as with one power along the device.
#
# Unknowns y = ln(s_k), ln(q+ on K + 1 faces), ln(q- on K + 1 faces); each equation F = ln(left side) - ln(right side).
# s_k is an unknown of its own, or every cell of a plane would couple to every other one in J. Newton:
#     [J  B] [dx]   [-r]    B (K columns): s_k dr / ds_k,  C = dF / dG dG / dx + dF / dS dS / dx,  D = dF / dy;
#     [C  D] [dy] = [-F]    W = J^-1 B,  (D - C W) dy = -(F + C x_0),  dx = x_0 - W dy:
# K more solves per factorisation. det D = 1 - (what one round trip at the gains of the iterate keeps of the waves) > 0;
# a pivot with a determinant <= 0 is replaced by D, the rule of PhotonBorder.
# Mirror plane across the light (symmetric laser): the drawn half ends there with R = 1 and no input; the output counts
# twice.
import math

import numpy as np

from .light_emission import (_COLD_DETUNING, _LARGEST_DECREASE, _LARGEST_GROWTH, _SEED, AMPLIFIER, LASER,
                             LightEmission)

_AMPLIFIER_GROWTH = 2.0      # e-foldings an amplifier's waves may rise by in one Newton step
_SERIES_TERMS = 18           # of f_3 for |x| < 1: 1 / 21! = 2e-20
_GEOMETRIC_RAMP = 1e-6       # an input that starts above this share of its end value is ramped in its logarithm
_COARSE_PLANE = 0.7          # |ln of the change of a wave| in one plane: a factor of 2
_BRIGHT = 0.05               # ... checked where the light is above this share of its maximum


def growth_functions(x):
    """(f_1, f_2, f_3) of the header: f_1 = (e^x - 1) / x, f_2 = (f_1 - 1) / x, f_3 = (f_2 - 1/2) / x (1, 1/2, 1/6 at
    0)."""
    x = np.asarray(x, dtype=np.float64)
    small = np.abs(x) < 1.0
    near, far = np.where(small, x, 0.0), np.where(small, 1.0, x)
    series = np.ones_like(x)
    for n in range(_SERIES_TERMS, 0, -1):   # sum of x^n / (n + 3)! as a nested product
        series = 1.0 + near * series / (n + 3)
    third = series / 6.0
    second = 0.5 + near * third
    first = 1.0 + near * second
    far_first = np.expm1(far) / far
    far_second = (far_first - 1.0) / far
    return (np.where(small, first, far_first), np.where(small, second, far_second),
            np.where(small, third, (far_second - 0.5) / far))


class WaveRows:
    """C of the header, as an operator `rows @ x` on vectors (N,) or columns (N, m): gain, source = sparse d x_k / dx
    and d e_k / dx (K, N); by_gain, by_source = dF / dx_k and dF / de_k of the rows (mean, forward, backward) of plane
    k."""

    def __init__(self, gain, source, by_gain, by_source):
        self.gain, self.source, self.by_gain, self.by_source = gain, source, by_gain, by_source

    def __matmul__(self, solution):
        gain, source = self.gain @ solution, self.source @ solution
        column = (-1,) + (1,) * (gain.ndim - 1)
        mean, forward, backward = (slope.reshape(column) * gain + emitted.reshape(column) * source
                                   for slope, emitted in zip(self.by_gain, self.by_source))
        end = np.zeros((1,) + gain.shape[1:])   # the end conditions hold no gain
        return np.concatenate([mean, end, forward, backward, end])


class WaveBorder:
    """Elimination of the wave rows (header): rows C (WaveRows), response W = J^-1 B (N, K) and diagonal D."""

    def __init__(self, rows, response, diagonal):
        self.rows, self.response = rows, response
        pivot = diagonal.copy()
        pivot[:, :response.shape[1]] -= rows @ response
        sign, _ = np.linalg.slogdet(pivot)
        try:
            self.inverse = np.linalg.inv(pivot if sign > 0.0 else diagonal)
        except np.linalg.LinAlgError:   # Newton takes a step that is not finite as not converged
            self.inverse = np.full(pivot.shape, np.nan)

    def correct(self, solution, residual=0.0):
        """(dx, dy) from x_0 = J^-1 rhs and the residual F."""
        change = -self.inverse @ (residual + self.rows @ solution)
        return solution - self.response @ change[:self.response.shape[1]], change


class TravellingLight(LightEmission):
    """LightEmission of an AMPLIFIER (power: the power that enters the guide at the low end of the light axis;
    residual_reflectivity: of both facets) or a LASER (reflectivities at the low and the high end). photons: the vector
    (s_k, q+, q-) of the header; an array of a state is replaced, never written into. set_planes, then intensity (flat
    window array, normalised in every plane) and multiplicity before prepare."""

    travelling = True

    def __init__(self, label, mode, mask, wavelength, *, residual_reflectivity=0.0, **options):
        if mode not in (AMPLIFIER, LASER):
            raise ValueError(f'{label}: light along the device needs mode {AMPLIFIER!r} or {LASER!r}, got {mode!r}')
        if options.get('quality_factor') is not None:
            raise ValueError(f'{label}: light that travels along the device leaves through its facets: give '
                             'reflectivities, not a quality_factor')
        super().__init__(label, mode, mask, wavelength, **options)
        self.solved = True
        if mode == AMPLIFIER:
            if not 0.0 <= residual_reflectivity < 1.0:
                raise ValueError(f'{label}: residual_reflectivity must be in 0..1 (< 1), got {residual_reflectivity}')
            self.reflectivities = (float(residual_reflectivity),) * 2
        self.cell_plane = self.widths = None
        self._input = 0.0            # q+ [1/m] that enters at the low end, of the current photons

    def set_planes(self, cell_plane, widths, mirrored=(False, False)) -> None:
        """Plane index per flat window cell, plane widths [m] along the light and whether a mirror plane of the model
        lies at the low / high end."""
        self.cell_plane = np.asarray(cell_plane, dtype=np.int64)
        self.widths = np.asarray(widths, dtype=np.float64)
        if all(mirrored):
            raise ValueError(f'{self.label}: mirror planes at both ends of the light path leave no facet')
        if any(mirrored) and (self.mode == AMPLIFIER or self.reflectivities[0] != self.reflectivities[1]):
            raise ValueError(f'{self.label}: a mirror plane across the light path needs a device that is the same from '
                             'both ends: a laser with two equal reflectivities, no amplifier')
        self.mirrored = tuple(bool(value) for value in mirrored)
        self.lengthwise = 2.0 if any(mirrored) else 1.0
        self.ends = tuple(1.0 if image else value for image, value in zip(self.mirrored, self.reflectivities))
        self.set_volumes(self.lengthwise * float(np.sum(self.widths)))

    def _prepare_mode(self, core) -> None:
        sites, count, widths = self.sites, self.widths.size, self.widths
        self.plane = plane = self.cell_plane[sites]
        self.images = images = self.multiplicity / self.lengthwise   # mirror images across the light
        section = self.area / widths[plane]
        spread = np.zeros(core.n_cells)
        if self.intensity is None:
            if self.confinement is None:
                raise ValueError(f'{self.label}: a mode profile that is uniform over the active region needs its '
                                 'confinement')
            self.profile = self.confinement / (images * np.bincount(plane, section, count)[plane])
            spread[sites] = self.area
        else:
            intensity = np.asarray(self.intensity, dtype=np.float64)
            self.profile = intensity[sites]
            overlap = images * np.bincount(plane, self.profile * section, count)
            if not np.any(overlap > 0.0):
                raise ValueError(f'{self.label}: the mode profile is 0 in the whole active region')
            if self.confinement is not None:
                self.profile = self.profile * (self.confinement / np.where(overlap > 0.0, overlap, 1.0))[plane]
            spread[:] = intensity * core.cell_area
        self.plane_weights = images * self.profile * section   # sum over a plane = its confinement factor
        self.weights = self.plane_weights * widths[plane] / float(np.sum(widths))   # gain averaged along the device
        self.source_weights = self.spontaneous_factor * images * self.area / (2.0 * self.group_velocity)
        total = np.bincount(self.cell_plane, spread, count)
        dark = total[self.cell_plane] == 0.0   # a plane without active cells: its loss heats the whole plane
        spread[dark] = core.cell_area[dark]
        self.loss_share = spread / np.bincount(self.cell_plane, spread, count)[self.cell_plane]   # sum 1 per plane

    # --- waves ----------------------------------------------------------------------------------------------------

    @property
    def lit(self) -> bool:
        return np.ndim(self.photons) > 0

    def _waves(self):
        """(s, q+, q-): plane means and the face values of the two waves."""
        count = self.widths.size
        return self.photons[:count], self.photons[count:2 * count + 1], self.photons[2 * count + 1:]

    def site_photons(self):
        return self.photons[self.plane]

    def _site_terms(self, state):
        """(x, e) per plane and (gain, dg / dN, N, B, dB / dN, n p) per site of a scaled state."""
        n, p = self._carriers(state)
        product = n * p
        density = np.sqrt(product)
        gain, slope = self.gain.evaluate(density)
        coefficient, coefficient_slope = self._coefficient(density)
        count = self.widths.size
        growth = self.widths * (np.bincount(self.plane, self.plane_weights * gain, count) - self.internal_loss)
        emitted = (np.bincount(self.plane, self.source_weights * coefficient * product, count)
                   + 0.5 * _SEED / self.length * self.widths)
        return growth, emitted, (gain, slope, density, coefficient, coefficient_slope, product)

    def _steady_waves(self, growth, emitted, entering):
        """The photon vector at fixed plane gains and sources, `entering` photons per metre at the low end; a cavity
        that gains light in a round trip is taken as _COLD_DETUNING below threshold (a start value)."""
        first, second, _ = growth_functions(growth)
        factor, source, count = np.exp(growth), emitted * first, growth.size
        left, right = self.ends
        total, forward_end, backward_end = float(np.exp(np.sum(growth))), 0.0, 0.0
        for k in range(count):
            forward_end = forward_end * factor[k] + source[k]
        for k in range(count - 1, -1, -1):
            backward_end = backward_end * factor[k] + source[k]
        kept = max(1.0 - left * right * total * total, _COLD_DETUNING)
        forward, backward = np.empty(count + 1), np.empty(count + 1)
        forward[0] = (entering + _SEED + left * (total * (_SEED + right * forward_end) + backward_end)) / kept
        for k in range(count):
            forward[k + 1] = forward[k] * factor[k] + source[k]
        backward[-1] = _SEED + right * forward[-1]
        for k in range(count - 1, -1, -1):
            backward[k] = backward[k + 1] * factor[k] + source[k]
        mean = (forward[:-1] + backward[1:]) * first + 2.0 * emitted * second
        return np.concatenate([mean, forward, backward])

    # --- photons beside the solve ---------------------------------------------------------------------------------

    border = WaveBorder

    def restore(self, photons) -> None:
        if photons is None or np.shape(photons) != (3 * self.widths.size + 2,):
            self.photons, self._input = 0.0, 0.0
            return
        self.photons = np.array(photons, dtype=np.float64)
        _, forward, backward = self._waves()
        self._input = (max(float(forward[0] - self.ends[0] * backward[0]) - _SEED, 0.0) if self.mode == AMPLIFIER
                       else 0.0)

    def start(self, core, state, photons=None) -> None:
        self.restore(photons)
        end = self.power / self.power_per_photon
        first = self._input
        if not self.lit:   # the waves of the end input at the carriers of the start state; follow scales them down
            growth, emitted, _ = self._site_terms(state)
            self.photons, self._input = self._steady_waves(growth, emitted, end), end
        self._ramp = (first, end)

    def follow(self, position) -> None:
        """An amplifier's input at `position` (0..1) of a continuation; the waves keep their shape and rise with it."""
        if self.mode != AMPLIFIER:
            return
        first, last = self._ramp
        if position >= 1.0:
            entering = last
        elif first > _GEOMETRIC_RAMP * last and last > 0.0:
            entering = first * (last / first) ** position
        else:
            entering = first + position * (last - first)
        self.photons = self.photons * ((entering + _SEED) / (self._input + _SEED))
        self._input = entering

    def advance(self, sigma) -> None:
        """Newton update of the logarithms, limited in size."""
        fall = np.exp(np.minimum(np.maximum(sigma, -_LARGEST_DECREASE), _AMPLIFIER_GROWTH))
        rise = fall if self.mode == AMPLIFIER else 1.0 + np.minimum(sigma, _LARGEST_GROWTH)
        self.photons = self.photons * np.where(sigma >= 0.0, rise, fall)

    # --- terms of the solve ---------------------------------------------------------------------------------------

    def _right_sides(self, growth, emitted):
        """(functions f_1..f_3, e^x, right sides of the plane means, q+ and q-) at the current photons."""
        functions = growth_functions(growth)
        first, second, _ = functions
        factor = np.exp(growth)
        _, forward, backward = self._waves()
        left, right = self.ends
        mean = (forward[:-1] + backward[1:]) * first + 2.0 * emitted * second
        onward = np.append(left * backward[0] + self._input + _SEED, forward[:-1] * factor + emitted * first)
        back = np.append(backward[1:] * factor + emitted * first, right * forward[-1] + _SEED)
        return functions, factor, mean, onward, back

    def photon_residual(self, state):
        """F (3 K + 2,) of a scaled state and the current photons."""
        growth, emitted, _ = self._site_terms(state)
        _, _, mean, onward, back = self._right_sides(growth, emitted)
        return np.log(self.photons) - np.log(np.concatenate([mean, onward, back]))

    def photon_system(self, state):
        """(F, C, B, D) of the header at a scaled state."""
        import scipy.sparse
        growth, emitted, (gain, slope, density, coefficient, coefficient_slope, product) = self._site_terms(state)
        (first, second, third), factor, mean, onward, back = self._right_sides(growth, emitted)
        count, plane, size = self.widths.size, self.plane, state.size
        photons, forward, backward = self._waves()
        residual = np.log(self.photons) - np.log(np.concatenate([mean, onward, back]))
        # dF / dx_k and dF / de_k at fixed waves: f_1' = f_1 - f_2, f_2' = f_2 - 2 f_3
        entering, ending, step = forward[:-1], backward[1:], first - second
        by_gain = (-((entering + ending) * step + 2.0 * emitted * (second - 2.0 * third)) / mean,
                   -(entering * factor + emitted * step) / onward[1:],
                   -(ending * factor + emitted * step) / back[:-1])
        by_source = (-2.0 * second / mean, -first / onward[1:], -first / back[:-1])
        # d x_k and d e_k per dn / n of a site (dp / p alike): d ln N = dn / (2 n), n p and B n p follow
        gain_log = 0.5 * self.widths[plane] * self.plane_weights * slope * density
        source_log = self.source_weights * product * (coefficient + 0.5 * density * coefficient_slope)
        columns = state.shape[1]
        electron, hole = columns * self.sites + 1, columns * self.sites + 2
        rows, unknowns = np.concatenate([plane, plane]), np.concatenate([electron, hole])
        carriers = np.concatenate([state[self.sites, 1], state[self.sites, 2]])

        def operator(per_log):
            return scipy.sparse.csr_matrix((np.tile(per_log, 2) / carriers, (rows, unknowns)), shape=(count, size))

        column = np.zeros((size, count), order='F')
        stimulated = self.area * self.group_velocity * photons[plane] * self.profile * gain / self.scale
        column[electron, plane] = column[hole, plane] = stimulated
        return residual, WaveRows(operator(gain_log), operator(source_log), by_gain, by_source), column, self._shares(
            first, factor, mean, onward, back)

    def _shares(self, first, factor, mean, onward, back):
        """D = dF / dy (3 K + 2, 3 K + 2): 1 on the diagonal, minus the share of each wave in the right side it
        feeds."""
        count = self.widths.size
        _, forward, backward = self._waves()
        left, right = self.ends
        planes = np.arange(count)
        ahead, behind = count, 2 * count + 1   # first row of q+ and of q-
        shares = np.eye(3 * count + 2)
        shares[planes, ahead + planes] = -forward[:-1] * first / mean
        shares[planes, behind + planes + 1] = -backward[1:] * first / mean
        shares[ahead + planes + 1, ahead + planes] = -forward[:-1] * factor / onward[1:]
        shares[behind + planes, behind + planes + 1] = -backward[1:] * factor / back[:-1]
        shares[ahead, behind] = -left * backward[0] / onward[0]
        shares[behind + count, ahead + count] = -right * forward[-1] / back[-1]
        return shares

    # --- results --------------------------------------------------------------------------------------------------

    def check_density(self, core, state) -> None:
        super().check_density(core, state)
        growth, _, _ = self._site_terms(state)
        photons = self._waves()[0]
        largest = float(np.max(np.abs(growth[photons > _BRIGHT * float(np.max(photons))])))
        if largest > _COARSE_PLANE:
            core.model_check.warn(
                f'{self.label}: a wave changes by a factor of {math.exp(largest):.3g} within one plane of cells along '
                'the light', 'the carriers of a plane see its mean power, so saturation along the device is resolved '
                             'roughly: use more cells along the light axis', key=(self.label, 'planes'))

    def _absorbed(self):
        per_plane = self.group_velocity * self.internal_loss * self._waves()[0] * self.widths / self.images
        return per_plane[self.cell_plane] * self.loss_share

    def _outputs(self):
        """(left, right) photons per metre that leave through the facets of the whole device."""
        _, forward, backward = self._waves()
        left, right = (1.0 - self.ends[0]) * float(backward[0]), (1.0 - self.ends[1]) * float(forward[-1])
        if self.mirrored[0]:
            left = right
        elif self.mirrored[1]:
            right = left
        return left, right

    def _mode_report(self, modal) -> dict:
        unit = self.power_per_photon
        mean = float(np.average(self._waves()[0], weights=self.widths))
        left, right = self._outputs()
        values = {'photons_per_length': mean, 'mode_power': unit * mean, 'output_power_left': unit * left,
                  'output_power_right': unit * right}
        if self.mode == LASER:
            return {**values, 'threshold_gain': self.total_loss, 'output_power': unit * (left + right)}
        return {**values, 'net_gain': modal - self.internal_loss, 'input_power': unit * self._input,
                'output_power': unit * right, 'added_power': unit * (left + right - self._input),
                'amplifier_gain': right / self._input if self._input > 0.0 else 0.0}

    def along(self, state) -> dict:
        """Per plane of the drawn device: width [m], forward_power, backward_power (plane means [W]), modal_gain [1/m]
        and density = the volume mean of sqrt(n p) over its active cells [1/m^3] (nan without any)."""
        growth, emitted, terms = self._site_terms(state)
        first, second, _ = growth_functions(growth)
        _, forward, backward = self._waves()
        count = self.widths.size
        volume = np.bincount(self.plane, self.area, count)
        density = np.bincount(self.plane, self.area * terms[2], count)
        unit = self.power_per_photon
        return {'width': self.widths, 'forward_power': unit * (forward[:-1] * first + emitted * second),
                'backward_power': unit * (backward[1:] * first + emitted * second),
                'modal_gain': growth / self.widths + self.internal_loss,
                'density': np.where(volume > 0.0, density / np.where(volume > 0.0, volume, 1.0), np.nan)}
