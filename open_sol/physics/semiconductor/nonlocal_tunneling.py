"""Non-local tunnelling evaluators of drift_diffusion over a tensor-mesh DriftDiffusionCore (host numpy float64): straight
paths along a grid axis gathered from the window shape as (n_start, K) cell lines, band profiles piecewise linear per
half cell (face potentials from the eps-weighted series weights, band offsets stepping at faces), and on them the
non-local band-to-band tunnelling sources (NonlocalBandToBand) and the image-force / thermionic-field factors of the
Schottky contact faces (SchottkyBarriers). Both are lagged terms of DriftDiffusionCore.solve (no Jacobian)."""
import math

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE
from .tunneling import kappa_prefactor, transmission_factor, two_band_integrals, two_band_rate

# path entries (start cells x half segments) per evaluated chunk: bounds the transient float64 arrays (~16 of them)
PATH_CHUNK_ENTRIES = 1 << 19
PATH_ARRAYS = 16
TRUNCATION_SHARE = 1e-3   # thermionic-field integrand at the Fermi-level cut-off over its largest: warned above


def axis_widths(core):
    """Per-axis widths of the window cells [m] (the core's dx, dy[, dz] 1D arrays)."""
    return tuple(getattr(core, name) for name in ('dx', 'dy', 'dz')[:len(core.shape)])


def cell_widths(core, axis):
    """Width along `axis` of every window cell (flat C order) [m]."""
    shape = core.shape
    width = np.asarray(axis_widths(core)[axis], dtype=np.float64)
    return np.broadcast_to(width.reshape([-1 if other == axis else 1 for other in range(len(shape))]), shape).ravel()


def path_steps(core, axis, max_length):
    """Cells K a path may cross beyond its start along `axis`: ceil(max_length / the smallest width there), at most the
    cells along the axis - 1; ValueError when the axis has a single cell."""
    count = core.shape[axis]
    if count < 2:
        raise ValueError(f'{core.label()}: a tunnelling path along axis {"xyz"[axis]} needs more than one cell along it')
    smallest = float(np.min(axis_widths(core)[axis]))
    return int(min(count - 1, max(1, math.ceil(float(max_length) / smallest))))


def axis_lines(shape, starts, axis, direction, steps):
    """(cells (n, steps + 1), inside (n, steps + 1)) of the lines from each flat start cell along `axis` in `direction`
    (+1 / -1): cell j of a line is start + direction j stride (cells outside the window hold the start index)."""
    strides = np.cumprod((1,) + tuple(shape[:0:-1]))[::-1]
    stride = int(strides[axis])
    coordinate = (starts // stride) % shape[axis]
    offset = direction * np.arange(steps + 1)
    position = coordinate[:, None] + offset[None, :]
    inside = (position >= 0) & (position < shape[axis])
    cells = np.where(inside, starts[:, None] + offset[None, :] * stride, starts[:, None])
    return cells, inside


def segment_profile(cells, psi, offset, sign, width, permittivity):
    """(start, end, length) (n, 2 K) of the band profile sign psi + offset [eV] along lines of cells (n, K + 1): per
    cell pair a segment from the first centre to the face and one from the face to the second centre (half widths), the
    face potential the eps / (w / 2) weighted mean of the two centres (continuous D), each half with its cell's offset."""
    psi_c, off, w = psi[cells], offset[cells], width[cells]
    weight = permittivity[cells] / w
    face = (weight[:, :-1] * psi_c[:, :-1] + weight[:, 1:] * psi_c[:, 1:]) / (weight[:, :-1] + weight[:, 1:])
    n = cells.shape[0]
    start = np.stack([sign * psi_c[:, :-1] + off[:, :-1], sign * face + off[:, 1:]], axis=2).reshape(n, -1)
    end = np.stack([sign * face + off[:, :-1], sign * psi_c[:, 1:] + off[:, 1:]], axis=2).reshape(n, -1)
    length = 0.5 * np.stack([w[:, :-1], w[:, 1:]], axis=2).reshape(n, -1)
    return start, end, length


def occupation_difference(a, b):
    """f(a) - f(b), f(x) = 1 / (1 + e^x), as f(a) (1 - f(b)) (-expm1(a - b)) where a and b are close (exactly 0 at a =
    b), the plain difference elsewhere (no cancellation there)."""
    occupied = np.exp(-np.logaddexp(0.0, a))
    close = np.abs(a - b) < 1.0
    empty = np.exp(-np.logaddexp(0.0, -b))
    return np.where(close, occupied * empty * -np.expm1(np.where(close, a - b, 0.0)),
                    occupied - np.exp(-np.logaddexp(0.0, b)))


def _chunks(count, steps):
    """Slices of at most PATH_CHUNK_ENTRIES / (2 steps) start cells."""
    size = max(1, PATH_CHUNK_ENTRIES // (2 * steps))
    return [slice(start, min(count, start + size)) for start in range(0, count, size)]


class NonlocalBandToBand:
    """Non-local (two-band Kane WKB) band-to-band tunnelling of nonlocal_band_to_band_tunneling features: from every
    free semiconductor start cell i (a later feature takes shared cells) a path at E = E_v(x_i) along the feature axis in
    both directions through the feature's semiconductor cells to the first point x_c where E_c(x_c) = E (within K
    cells). Rate G_i = s (g pi / 36 h) |dE_v / dx|_i exp(-2 I_kappa) / I_1 (f(eta_p,i) - f(b)), b = (E - E_Fn(x_c)) / kT,
    the holes at i, the electrons split linearly between the two cell centres around x_c (phi_n interpolated with the
    same weights)."""

    def __init__(self, core, features):
        owner = np.full(core.n_cells, -1, dtype=np.int64)
        for index, (mask, *_rest) in enumerate(features):
            owner[np.asarray(mask, dtype=bool)] = index
        free = core.semiconductor & ~core.contact_cells
        self.groups = []   # (starts, path cells (bool per site), axis, steps, m_r / m_0, prefactor scale)
        for index, (mask, axis, mass, scale, max_length) in enumerate(features):
            starts = np.flatnonzero((owner == index) & free)
            if not starts.size:
                continue
            if axis >= len(core.shape):
                raise ValueError(f'{core.label()}: nonlocal_band_to_band_tunneling axis {"xyz"[axis]} is not an axis '
                                 f'of this {len(core.shape)}D mesh')
            path = np.asarray(mask, dtype=bool) & core.semiconductor
            self.groups.append((starts, path, int(axis), path_steps(core, axis, max_length), float(mass),
                                float(scale)))
        if not self.groups:
            raise ValueError(f'{core.label()}: nonlocal_band_to_band_tunneling selects no free semiconductor cell')
        self.start_cells = np.zeros(core.n_cells, dtype=bool)
        for starts, *_rest in self.groups:
            self.start_cells[starts] = True

    def sources(self, core, state):
        """(n_cells, 2) scaled area-integrated pair generation (electrons, holes) [per s / C_s] of scaled `state`."""
        u = state[:, 0]
        vt = core.vt
        psi = u * vt
        statistics = core.statistics
        terms = statistics.terms(state[:, 1], state[:, 2])
        phi_n, _ = statistics.quasi_fermi(u, terms)   # / V_T
        theta_n, theta_p = statistics.band_n, statistics.band_p
        valence = vt * theta_p                           # E_v = -psi + V_T theta_p [eV]
        gap = -vt * (theta_n + theta_p)
        electrons, holes = np.zeros(core.n_cells), np.zeros(core.n_cells)
        for starts_all, path, axis, steps, mass, scale in self.groups:
            width = cell_widths(core, axis)
            permittivity = core.site_permittivity[axis]
            for direction in (1, -1):
                for part in _chunks(starts_all.size, steps):
                    starts = starts_all[part]
                    cells, inside = axis_lines(core.shape, starts, axis, direction, steps)
                    reach = np.logical_and.accumulate(inside & path[cells], axis=1)
                    start, end, length = segment_profile(cells, psi, valence, -1.0, width, permittivity)
                    segment_gap = np.stack([gap[cells[:, :-1]], gap[cells[:, 1:]]], axis=2).reshape(starts.size, -1)
                    valid = np.repeat(reach[:, 1:], 2, axis=1)
                    energy = (-psi[starts] + valence[starts])[:, None]
                    y_start, y_end = energy - start, energy - end
                    closes = valid & (np.maximum(y_start, y_end) >= segment_gap)
                    first = np.argmax(closes, axis=1)
                    exits = np.any(closes, axis=1)
                    keep = valid & (np.arange(start.shape[1])[None, :] <= first[:, None]) & exits[:, None]
                    action, inverse = two_band_integrals(start, end, length, segment_gap, energy)
                    slope = np.abs(end[:, 0] - start[:, 0]) / length[:, 0]
                    rate = scale * two_band_rate(slope, np.sum(np.where(keep, action, 0.0), axis=1),
                                                 np.sum(np.where(keep, inverse, 0.0), axis=1), mass)
                    rows = np.arange(starts.size)
                    # x_c inside the first closing half segment: y = gap there (t = 0 when a band step closes it)
                    lower_y, upper_y, closing_gap = y_start[rows, first], y_end[rows, first], segment_gap[rows, first]
                    span = upper_y - lower_y
                    t = np.where(span != 0.0, np.clip((closing_gap - lower_y) / np.where(span != 0.0, span, 1.0),
                                                      0.0, 1.0), 0.0)
                    pair = first // 2
                    cell_lo, cell_hi = cells[rows, pair], cells[rows, pair + 1]
                    half_lo, half_hi = 0.5 * width[cell_lo], 0.5 * width[cell_hi]
                    position = np.where(first % 2 == 0, t * half_lo, half_lo + t * half_hi)
                    weight = position / (half_lo + half_hi)
                    quasi_fermi = (1.0 - weight) * phi_n[cell_lo] + weight * phi_n[cell_hi]
                    difference = occupation_difference(terms.eta_p[starts],
                                                       -u[starts] + theta_p[starts] + quasi_fermi)
                    pairs = np.where(exits, rate * difference, 0.0) * core.cell_area[starts] / core.scale
                    holes += np.bincount(starts, pairs, core.n_cells)
                    electrons += (np.bincount(cell_lo, (1.0 - weight) * pairs, core.n_cells)
                                  + np.bincount(cell_hi, weight * pairs, core.n_cells))
        return np.stack([electrons, holes], axis=1)


class SchottkyBarriers:
    """Lagged factors exp(dPhi / V_T) (1 + delta) of the Schottky contact faces (per carrier, multiplying the
    thermionic coefficient of both flux directions: detailed balance holds; V_T = k T / q of the held cell, also with a
    local temperature): image-force lowering dPhi = sqrt(q E /
    (4 pi eps)) of the barrier-supporting face field E (electrons: psi rising into the semiconductor; holes falling), eps
    = poisson_conductance face_distance / face_length; thermionic-field emission delta (tunnelling.transmission_factor)
    through the band edge from the held cell centre along the face axis into the free semiconductor (at most
    tunnelling_length), between the barrier top and the lowest band edge on the path or the metal Fermi level."""

    def __init__(self, core, faces, held, free, barrier, image, mass, length):
        self.faces, self.held, self.free = faces, held, free
        self.barrier, self.image = barrier, image
        self.groups = []   # (face positions, axis, direction, steps, kappa prefactors)
        tunnelling = np.flatnonzero(np.isfinite(mass))
        self.lagged = bool(np.any(image) or tunnelling.size)   # plain thermionic emission: no lagged factor
        if not tunnelling.size:
            return
        axis = core.face_axis[faces]
        direction = np.where(free > held, 1, -1)
        for key in sorted({(int(axis[k]), int(direction[k]), float(length[k])) for k in tunnelling}):
            selected = tunnelling[(axis[tunnelling] == key[0]) & (direction[tunnelling] == key[1])
                                  & (length[tunnelling] == key[2])]
            prefactor = np.array([kappa_prefactor(value) for value in mass[selected]])
            self.groups.append((selected, key[0], key[1], path_steps(core, key[0], key[2]), prefactor))

    def factors(self, core, state):
        """((2, m) factors (electrons, holes) per Schottky face, warning texts) of scaled `state`."""
        u = state[:, 0]
        vt = core.vt   # scaling voltage of u; `thermal` = k T / q of each face's metal side
        tau = core.statistics.tau
        thermal = np.full(self.held.size, vt) if tau is None else vt * tau[self.held]
        faces = self.faces
        factor = np.ones((2, faces.size))
        rise = u[self.free] - u[self.held]
        distance = core.face_distance[faces]
        permittivity = core.poisson_conductance[faces] * distance / core.face_length[faces]
        for carrier, sign in ((0, 1.0), (1, -1.0)):
            field = vt * np.maximum(sign * rise, 0.0) / distance
            lowering = np.sqrt(ELEMENTARY_CHARGE * field / (4.0 * math.pi * permittivity))
            factor[carrier] = np.where(self.image, np.exp(lowering / thermal), 1.0)
        warnings = []
        if not self.groups:
            return factor, warnings
        psi = u * vt
        edge_n, edge_p = core.statistics.edge_shifts()
        free_cells = core.semiconductor & ~core.contact_cells
        gap = -vt * (edge_n + edge_p)
        for selected, axis, direction, steps, prefactor in self.groups:
            held = self.held[selected]
            cells, inside = axis_lines(core.shape, held, axis, direction, steps)
            usable = inside & free_cells[cells]
            usable[:, 0] = True
            valid = np.repeat(np.logical_and.accumulate(usable, axis=1)[:, 1:], 2, axis=1)
            width = cell_widths(core, axis)
            permittivity = core.site_permittivity[axis]
            # electrons: E_c = -psi - V_T edge_n, barrier Phi_B; holes: -E_v = psi - V_T edge_p, barrier E_g - Phi_B
            for carrier, sign, offset, height in ((0, -1.0, -vt * edge_n, self.barrier[selected]),
                                                  (1, 1.0, -vt * edge_p, gap[held] - self.barrier[selected])):
                start, end, length = segment_profile(cells, psi, offset, sign, width, permittivity)
                top = start[:, 0]
                lowest = np.min(np.where(valid, end, np.inf), axis=1)
                lowest = np.minimum(top, np.where(np.isfinite(lowest), lowest, top))
                fermi = top - height
                bottom = np.maximum(lowest, fermi)
                delta, share = transmission_factor(start, end, length, valid, top, bottom, thermal[selected],
                                                   prefactor)
                factor[carrier, selected] *= 1.0 + delta
                if np.any((fermi > lowest) & (share > TRUNCATION_SHARE)):
                    warnings.append(f"{core.label()}: schottky_contact thermionic-field emission of the "
                                    f"{('electrons', 'holes')[carrier]} is cut off at the metal Fermi level with a "
                                    'non-negligible tunnelling integrand (field emission below it is not modelled)')
        return factor, warnings
