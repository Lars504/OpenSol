"""Four-level gain media of em_fdtd_3d (time domain): a Lorentz polarisation on the E faces driven by the population
difference of the cells (Chang and Taflove, Opt. Express 12, 3827 (2004); parameters and coupling: the 2D
em.solvers.fdtd_gain); kernels (core.kernels twins) and GainRegion3D."""
# d2P/dt2 + gamma dP/dt + omega_a^2 P = kappa (N1 - N2) E, kappa = 6 pi eps0 c^3 / (omega_a^2 tau_21), per E face in
# the velocity form of the Lorentz pole (kernels3d pole_drive_3d): dP = P^{n+1} - P^n, E^{n+1} -= (cb / dt) dP.
#   dN3/dt = W_p N0 - N3 / tau_32,   dN2/dt = N3 / tau_32 - N2 / tau_21 + S,
#   dN1/dt = N2 / tau_21 - N1 / tau_10 - S,   dN0/dt = N1 / tau_10 - W_p N0,   S = (E . dP/dt) / (hbar omega_a).
# The populations are cell values (all three components work on the same atoms: gain saturates for every polarisation
# together, unlike the 2D hz faces with their own populations). A face takes the volume shares of its two cells,
# drive = kappa dt^2 / (1 + gamma dt / 2) (w_a (N1 - N2)_a + w_b (N1 - N2)_b); drive_per_n ~ 1e-39 lies below the
# float32 range, so it meets N1 - N2 in float64. The work E . dP of a face goes to its cells by their share of the
# face weight w = w_a m_a + w_b m_b (m = 1 in the region), W / w each, as deposit_pole_work: summed over the cells it is
# exactly the work of the faces, so every photon taken from the field lifts one electron. Time-centred: half with E^n
# (work launch after the drive), half with E^{n+1} (rates launch at the end of the step). Rate flows are explicit from
# the old populations (N0 + N1 + N2 + N3 kept up to float64 rounding; dt << every lifetime).
# Gain line: an inversion N2 - N1 gives Im chi of a Lorentz line of full width gamma: finite for gamma > 0. gamma = 0
# has an unbounded gain at omega_a and is refused. The work on P is stored energy of the atoms: not absorbed power.
import math

import numpy as np

from ...core.backend import cp
from ...core.constants import C0, DTYPE, EPS0, HBAR
from ...core.kernels import raw_twin
from ..em.solvers.fdtd_gain import gain_coupling
from .kernels3d import _box_of, _host_cached, _row_shape, pole_correct_3d, pole_face_weights
from .nonlinear3d import (_BOX_PREAMBLE, _host_box, check_crystal, check_medium, crop_mask, lower_values,
                          mirror_cell_rows, upper_values)

GAIN_BYTES_PER_CELL = 61   # P, dP (6 x float32), four float64 populations, the work (float32), the membership byte
GAIN_LAUNCHES = 4          # drive, work, correction, rates

_DRIVE_SOURCE = _BOX_PREAMBLE + r"""
extern "C" __global__
void gain_drive_3d(
    float* __restrict__ p0, float* __restrict__ p1, float* __restrict__ p2,
    float* __restrict__ d0, float* __restrict__ d1, float* __restrict__ d2,
    const float* __restrict__ ex, const float* __restrict__ ey, const float* __restrict__ ez,
    const double* __restrict__ n1, const double* __restrict__ n2,
    const float* __restrict__ wlx, const float* __restrict__ wux,
    const float* __restrict__ wly, const float* __restrict__ wuy,
    const float* __restrict__ wlz, const float* __restrict__ wuz, BOX_PARAMS,
    double drive_per_n, float damping, float restoring)
{
    BOX_INDICES
    const float* e[3] = {ex, ey, ez};
    float* p[3] = {p0, p1, p2};
    float* d[3] = {d0, d1, d2};
    const float* wl[3] = {wlx, wly, wlz};
    const float* wu[3] = {wux, wuy, wuz};
    double own = n1[b] - n2[b];
    for (int c = 0; c < 3; ++c) {
        idx_t steps;
        double difference = (double)wl[c][origin[c] + at[c]] * own;
        if (upper_step(at[c], extent[c], wraps[c], open_end[c], &steps)) {
            idx_t partner = b + steps * bs[c];
            difference += (double)wu[c][origin[c] + at[c]] * (n1[partner] - n2[partner]);
        }
        float step = d[c][b], state = p[c][b];
        step += damping * step - restoring * state + (float)(drive_per_n * difference) * e[c][g];
        d[c][b] = step;
        p[c][b] = state + step;
    }
}
"""

# work += half of E . dP of the cell (per volume of the medium); finish: then the rate equations over dt and work = 0
_RATES_SOURCE = _BOX_PREAMBLE + r"""
extern "C" __global__
void gain_rates_3d(
    float* __restrict__ work, double* __restrict__ n0, double* __restrict__ n1, double* __restrict__ n2,
    double* __restrict__ n3, const float* __restrict__ ex, const float* __restrict__ ey, const float* __restrict__ ez,
    const float* __restrict__ d0, const float* __restrict__ d1, const float* __restrict__ d2,
    const unsigned char* __restrict__ mem,
    const float* __restrict__ wlx, const float* __restrict__ wux,
    const float* __restrict__ wly, const float* __restrict__ wuy,
    const float* __restrict__ wlz, const float* __restrict__ wuz, BOX_PARAMS,
    double inv_hbar_omega, double dt, double pump, double inv_tau32, double inv_tau21, double inv_tau10, int finish)
{
    BOX_INDICES
    idx_t ms[3] = {(idx_t)(by + 1) * (bz + 1), (idx_t)(bz + 1), (idx_t)1};
    idx_t m = (idx_t)i * ms[0] + (idx_t)j * ms[1] + k;
    if (!mem[m]) return;
    const float* e[3] = {ex, ey, ez};
    const float* d[3] = {d0, d1, d2};
    const float* wl[3] = {wlx, wly, wlz};
    const float* wu[3] = {wux, wuy, wuz};
    float total = 0.0f;
    for (int c = 0; c < 3; ++c) {
        int row = origin[c] + at[c];
        total += e[c][g] * d[c][b] / (wl[c][row] + wu[c][row] * (float)mem[m + ms[c]]);
        idx_t steps;
        if (lower_step(at[c], extent[c], wraps[c], &steps)) {
            int below = row + (int)steps;
            total += e[c][g + steps * gs[c]] * d[c][b + steps * bs[c]]
                     / (wl[c][below] * (float)mem[m + steps * ms[c]] + wu[c][below]);
        }
    }
    float sum = work[b] + 0.25f * total;
    if (!finish) { work[b] = sum; return; }
    work[b] = 0.0f;
    double stimulated = (double)sum * inv_hbar_omega;
    double pumped = dt * pump * n0[b];
    double decay32 = dt * inv_tau32 * n3[b];
    double decay21 = dt * inv_tau21 * n2[b];
    double decay10 = dt * inv_tau10 * n1[b];
    n3[b] += pumped - decay32;
    n2[b] += decay32 - decay21 + stimulated;
    n1[b] += decay21 - decay10 - stimulated;
    n0[b] += decay10 - pumped;
}
"""


def _share_rows(shares, origin, extents):
    """[(wl, wu)] broadcastable float32 rows of the box per axis."""
    return [tuple(share[start:start + count].reshape(_row_shape(axis)) for share in shares[2 * axis:2 * axis + 2])
            for axis, (start, count) in enumerate(zip(origin, extents))]


def _drive_host(p0, p1, p2, d0, d1, d2, ex, ey, ez, n1, n2, *rest):
    shares, box_ints, (drive_per_n, damping, restoring) = rest[:6], rest[6:18], rest[18:]
    origin, extents, counts, wraps, periodic = _host_box(box_ints)
    box, difference = _box_of(origin, extents), n1 - n2
    rows = _share_rows(shares, origin, extents)
    for axis, (state, step, field) in enumerate(zip((p0, p1, p2), (d0, d1, d2), (ex, ey, ez))):
        open_end = box[axis].stop == counts[axis] and not periodic[axis]
        on_face = rows[axis][0] * difference + rows[axis][1] * upper_values(difference, axis, wraps[axis], open_end)
        step += damping * step - restoring * state + (drive_per_n * on_face).astype(np.float32) * field[box]
        state += step


def _inverse_weights(mem, shares, origin, extents):
    """1 / w of the face weights (0 where w = 0)."""
    pairs = tuple(shares[2 * axis:2 * axis + 2] for axis in range(3))
    weights = pole_face_weights(mem, pairs, origin, extents)
    return [np.divide(1.0, weight, out=np.zeros_like(weight), where=weight > 0) for weight in weights]


def _rates_host(work, n0, n1, n2, n3, ex, ey, ez, d0, d1, d2, mem, *rest):
    shares, box_ints = rest[:6], rest[6:18]
    inv_hbar_omega, dt, pump, inv_tau32, inv_tau21, inv_tau10, finish = rest[18:]
    origin, extents, _, wraps, _ = _host_box(box_ints)
    box = _box_of(origin, extents)
    inverse = _host_cached((mem, *shares), ('gain weights', tuple(origin), tuple(extents)),
                           lambda: _inverse_weights(mem, shares, origin, extents))
    total = np.zeros(work.shape, dtype=np.float32)
    for axis, (field, step) in enumerate(zip((ex, ey, ez), (d0, d1, d2))):
        per_weight = field[box] * step * inverse[axis]
        total += per_weight + lower_values(per_weight, axis, wraps[axis])
    work += np.float32(0.25) * total * mem[tuple(slice(0, count) for count in extents)]
    if not int(finish):
        return
    stimulated = work.astype(np.float64) * inv_hbar_omega
    work.fill(0)
    pumped = dt * pump * n0
    decay32 = dt * inv_tau32 * n3
    decay21 = dt * inv_tau21 * n2
    decay10 = dt * inv_tau10 * n1
    n3 += pumped - decay32
    n2 += decay32 - decay21 + stimulated
    n1 += decay21 - decay10 - stimulated
    n0 += decay10 - pumped


gain_drive_3d = raw_twin('em3d.gain_drive', cp.RawKernel(_DRIVE_SOURCE, 'gain_drive_3d'), _drive_host)
gain_rates_3d = raw_twin('em3d.gain_rates', cp.RawKernel(_RATES_SOURCE, 'gain_rates_3d'), _rates_host)


class GainRegion3D:
    """One four-level gain medium (two overlapping regions are two species) on the box of engine3d._pole_region: P and
    dP [C/m^2] on the box faces, the level populations [1/m^3] and the pending work [J/m^3] in the box cells."""

    def __init__(self, engine, mask, wavelength, linewidth, density, pump_rate=0.0, tau_32=1e-13, tau_21=1e-9,
                 tau_10=1e-13, initial_upper_fraction=0.0):
        """mask: full-grid bool cells; SI parameters (definition_nonlinear3d)."""
        check_medium(engine, mask, 'gain medium')
        values = {'wavelength': wavelength, 'linewidth': linewidth, 'density': density, 'tau_32': tau_32,
                  'tau_21': tau_21, 'tau_10': tau_10}
        if not all(math.isfinite(float(value)) and value > 0 for value in values.values()):
            raise ValueError('em_fdtd_3d: gain medium wavelength, linewidth, density and the three lifetimes must be '
                             f'finite and > 0 (a linewidth of 0 has no bounded gain at the line centre), got {values}')
        if not (math.isfinite(float(pump_rate)) and pump_rate >= 0):
            raise ValueError(f'em_fdtd_3d: gain medium pump_rate must be finite and >= 0, got {pump_rate}')
        if not 0.0 <= initial_upper_fraction <= 1.0:
            raise ValueError('em_fdtd_3d: gain medium initial_upper_fraction must lie in [0, 1], got '
                             f'{initial_upper_fraction}')
        dt = float(engine.dt)
        if dt * max(pump_rate, 1.0 / tau_32, 1.0 / tau_21, 1.0 / tau_10) > 1.0:
            raise ValueError(f'em_fdtd_3d: the time step ({dt:.3g} s) is longer than a level lifetime of a gain medium '
                             '(or 1 / pump_rate): an explicit rate step would empty a level below zero')
        omega = 2.0 * math.pi * C0 / wavelength
        if not omega * dt < 2.0:
            raise ValueError(f'em_fdtd_3d: a gain line at {wavelength:.4g} m needs a time step below 2 / omega_a, got '
                             f'{dt:.3g} s')
        denominator = 1.0 + linewidth * dt / 2.0
        coupling = gain_coupling(wavelength, tau_21)
        self._drive_per_n = np.float64(coupling * dt ** 2 / denominator)
        self._damping = DTYPE(-linewidth * dt / denominator)
        self._restoring = DTYPE(omega ** 2 * dt ** 2 / denominator)
        self._rates = tuple(np.float64(value) for value in (1.0 / (HBAR * omega), dt, pump_rate, 1.0 / tau_32,
                                                            1.0 / tau_21, 1.0 / tau_10))
        # leap-frog pole term (engine.stability_issue) of the whole density in one level
        strength = coupling * density / (EPS0 * omega ** 2)
        self.pole_term = strength * (omega * dt) ** 2 / (4.0 - (omega * dt) ** 2)
        self._density, self._upper = float(density), float(initial_upper_fraction)
        self.region = None
        cropped = crop_mask(mask, engine.xp)
        if cropped is None:
            return
        self.region = region = engine._pole_region(*cropped)
        xp = engine.xp
        self.polarization = [xp.zeros(region.shape, dtype=DTYPE) for _ in range(3)]
        self.steps = [xp.zeros(region.shape, dtype=DTYPE) for _ in range(3)]
        self.work = xp.zeros(region.shape, dtype=DTYPE)
        self.populations = [xp.zeros(region.shape, dtype=np.float64) for _ in range(4)]
        self._mirror_rows = mirror_cell_rows(engine, region.box)
        self._geometry = (*engine.shares[0], *engine.shares[1], *engine.shares[2], *region.box_ints, *engine._ints,
                          *engine._periodic_ints)
        self.reset()

    def refresh(self, engine):
        """After an index build: the crystal check (the correction reads the live index itself)."""
        check_crystal(engine, self.region.window, self.region.mask, 'gain medium')

    def _work(self, engine, finish):
        grid, block = self.region.launch
        fields = engine.fields
        gain_rates_3d(grid, block, (self.work, *self.populations, fields.ex, fields.ey, fields.ez, *self.steps,
                                    self.region.membership, *self._geometry, *self._rates, np.int32(finish)))

    def drive(self, engine):
        """P^{n+1} from E^n and N1 - N2, and the E^n half of its work (before the E update)."""
        grid, block = self.region.launch
        fields = engine.fields
        gain_drive_3d(grid, block, (*self.polarization, *self.steps, fields.ex, fields.ey, fields.ez,
                                    self.populations[1], self.populations[2], *self._geometry, self._drive_per_n,
                                    self._damping, self._restoring))
        self._work(engine, False)

    def correct(self, engine):
        """E^{n+1} -= (cb / dt) (P^{n+1} - P^n), with the dispersive poles."""
        grid, block = self.region.launch
        fields = engine.fields
        pole_correct_3d(grid, block, (fields.ex, fields.ey, fields.ez, *self.steps,
                                      *engine.pole_correct_arguments(self.region), DTYPE(1.0 / engine.dt)))

    def update_populations(self, engine):
        """The E^{n+1} half of the work and the rate equations (E final)."""
        self._work(engine, True)
        for ghost, inner in self._mirror_rows:
            for level in self.populations:
                level[ghost] = level[inner]

    def inversion(self):
        """float32 N2 - N1 [1/m^3] of the box cells."""
        return (self.populations[2] - self.populations[1]).astype(DTYPE)

    def reset(self):
        """The state before the first step: P = 0, the initial populations in the region's cells."""
        for array in (*self.polarization, *self.steps, self.work):
            array.fill(0)
        members = self.region.membership[tuple(slice(0, count) for count in self.region.shape)]
        for level, share in enumerate((1.0 - self._upper, 0.0, self._upper, 0.0)):
            self.populations[level][...] = members * (share * self._density)
