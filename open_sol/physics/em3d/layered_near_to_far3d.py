"""Layered exterior of the em_fdtd_3d far field: LayeredNearToFar3D (FluxBox3D spectra in a layer stack, separable
phase sums), the background stack read from or checked against the engine's materials, and the 'far_field' result with
half-space powers and a collecting cone. Method, signs and limits: layered_far_field3d."""
# Sums per face, frequency, half space and block of directions: the horizontal phases factorise as in near_to_far3d.
# On a z face the stack profile is one number per direction and leaves the sum; on an x / y face it multiplies the z
# samples after the matrix product over the horizontal axis. E_z / H_xy pairs (a current J_z) sit on z edges: an edge
# on an interface takes the mean of 1 / eps_r over its two half cells inside the box, the trapezoid rule of the jump
# of e_z.
# Amplitudes as near_to_far3d: r E_far / sqrt(eta of the half space) of the dt-weighted spectra (no 1/2), so that
# |amplitude|^2 is the power per steradian and power / (2 |S|^2) the W/sr of a cw source.
# Media: the engine's material index with the pole masks as extra bits is one integer code per cell, so the comparison
# with the border column (the most common code of every z layer on the window's rim) is an integer test of the grid; the
# complex eps_r(omega) of the few codes that differ decides (LAYER_RTOL). A cpml side is looked at one cell into the
# absorber, which extrudes the window's last layer: a guide that runs into it is seen also for a surface at the window.
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0, EPS0, ETA0, MU0
from ...core.model_check import model_check_of
from ..em.materials import POLE_AXES, AxisPole, poles_along
from ..em.results import _per_cw, shared_waveform_spectrum
from .boundaries3d import AXES
from .fem_far_field3d import theta_phi_grid
from .layered_far_field3d import (LAYER_RTOL, PEC_PERMITTIVITY, check_stack_mirrors, grid_issue, half_space_field,
                                  layer_stack, pattern_powers, rim_level, rim_warning, stack_result_keys,
                                  unfolded_field)
from .monitors3d import mirror_factor
from .near_to_far3d import NearToFar3D, far_field_result_3d

DIRECTION_BLOCK = 4096     # directions per separable phase block
_SCAN_CELLS = 1 << 22      # cells per block of the material comparison (int64 codes: 32 MB)
_POLE_SHIFT = 16           # first pole bit above the uint16 material id
_WHAT = 'far field'


class _GridMedia:
    """Material codes of an EMPhysics3D grid (module header) and their media at a frequency."""

    def __init__(self, physics):
        engine = physics.engine
        self.engine, self.xp = engine, engine.xp
        masks = {}
        for pole, window, mask in physics.dispersive_regions:
            masks.setdefault(id(mask), (window, mask, []))[2].append(pole)
        self.masks = list(masks.values())
        if len(self.masks) > 63 - _POLE_SHIFT:
            raise ValueError(f'{_WHAT}: {len(self.masks)} separate dispersive regions are more than the layer check '
                             f'can tell apart ({63 - _POLE_SHIFT})')

        def host(table):
            return to_host(table).astype(np.float64)
        self._eps = np.stack([host(table) for table in (engine.table_eps_x, engine.table_eps_y, engine.table_eps_z)],
                             axis=1)
        self._sigma, self._mu, self._sigma_m = (host(table) for table in (engine.table_sigma, engine.table_mu,
                                                                          engine.table_sigma_m))

    def codes(self, ranges):
        """int64 codes (engine module) of the cells ranges = ((start, stop), ...) of the full grid."""
        codes = self.engine.material_id[tuple(slice(*limits) for limits in ranges)].astype(self.xp.int64)
        for bit, (window, mask, _) in enumerate(self.masks):
            target, source = [], []
            for limits, cells, size in zip(ranges, window, self.engine.material_id.shape):
                start, stop = cells.start or 0, size if cells.stop is None else cells.stop
                lower, upper = max(limits[0], start), min(limits[1], stop)
                if lower >= upper:
                    break
                target.append(slice(lower - limits[0], upper - limits[0]))
                source.append(slice(lower - start, upper - start))
            else:
                codes[tuple(target)] += self.xp.asarray(mask[tuple(source)]).astype(self.xp.int64) << (_POLE_SHIFT
                                                                                                       + bit)
        return codes

    def media(self, codes, omega) -> tuple:
        """(eps_r (n, 3), mu_r (n,)) complex of host codes (n,) at omega; perfect conductors as PEC_PERMITTIVITY."""
        codes = np.asarray(codes, dtype=np.int64)
        ids = codes & ((1 << _POLE_SHIFT) - 1)
        eps = self._eps[ids] - 1j * (self._sigma[ids] / (omega * EPS0))[:, None]
        mu = self._mu[ids] - 1j * self._sigma_m[ids] / (omega * MU0)
        for bit, (_, _, poles) in enumerate(self.masks):
            inside = (codes >> (_POLE_SHIFT + bit)) & 1 == 1
            if any(isinstance(pole, AxisPole) for pole in poles):
                for column, axis in enumerate(POLE_AXES):
                    eps[inside, column] += sum(complex(pole.susceptibility(omega))
                                               for pole, in poles_along([(pole,) for pole in poles], axis))
                continue
            eps[inside] += sum(complex(pole.susceptibility(omega)) for pole in poles)
        metal = self._eps[ids, 2] < 0.0
        eps[metal], mu[metal] = PEC_PERMITTIVITY, 1.0
        return eps, mu


def _differs(eps, mu, eps_layer, mu_layer) -> np.ndarray:
    """Whether media (eps (n, 3), mu (n,)) are off isotropic layers (eps_layer, mu_layer (n,)) by over LAYER_RTOL."""
    return ((np.max(np.abs(eps - eps_layer[:, None]), axis=1) > LAYER_RTOL * np.abs(eps_layer))
            | (np.abs(mu - mu_layer) > LAYER_RTOL * np.abs(mu_layer)))


def grid_stacks(physics, edge_bounds, frequencies, exterior) -> list:
    """The LayerStack of every frequency around the surface edge_bounds ((first, last) cell edges per axis) of an
    EMPhysics3D after rebuild_materials: read from the materials at the window's rim, or the exterior's own layers
    ('homogeneous': vacuum), checked against every cell outside the surface (beyond the two planes for an open one).
    A mismatch is refused (overridable; 'homogeneous' on a closed box only warns, as that path never looked)."""
    check = model_check_of(physics.domain)
    config, window = physics.boundary_config, physics.domain.physical_window()
    kinds = [[getattr(config, f'{axis}_{side}') for side in ('lo', 'hi')] for axis in AXES]
    ranges = [(cells.start - (low == 'cpml'), cells.stop + (high == 'cpml'))
              for cells, (low, high) in zip(window, kinds)]
    z_edges = np.asarray(physics.domain.cell_edges()[2], dtype=np.float64)
    z_first, z_last = ranges[2]
    centers = 0.5 * (z_edges[z_first:z_last] + z_edges[z_first + 1:z_last + 1])
    media = _GridMedia(physics)
    closed = exterior.surface == 'box'
    planes = None if closed else (z_edges[edge_bounds[2][0]], z_edges[edge_bounds[2][1]])
    # layers that matter: all of them around a closed box, those beyond the planes for an open surface
    layers = np.arange(z_first, z_last)
    wanted = np.ones(layers.size, dtype=bool) if closed else ((layers < edge_bounds[2][0])
                                                              | (layers >= edge_bounds[2][1]))
    column = _rim_column(media, ranges, kinds)
    omegas = 2.0 * np.pi * np.asarray(frequencies, dtype=np.float64)
    explicit = {'layers': exterior.explicit, 'homogeneous': lambda: (np.zeros(0), np.ones(1, dtype=np.complex128)),
                'materials': lambda: None}[exterior.background]()
    stacks, columns = [], []
    for omega in omegas:
        eps, mu = media.media(column, omega)
        mean = np.mean(eps, axis=1)
        if explicit is None:
            skew = wanted & (np.max(np.abs(eps - mean[:, None]), axis=1) > LAYER_RTOL * np.abs(mean))
            if skew.any():
                check.refuse(f'{_WHAT}: the layer at z = {centers[skew][0]:.4g} m at the edge of the model has an '
                             'anisotropic permittivity; the layered far field knows isotropic layers only',
                             'the mean of its three permittivities is used, so waves crossing it are off by about the '
                             'relative difference', key='far field layer anisotropy')
            change = np.flatnonzero(np.diff(column) != 0) + 1
            starts = np.concatenate(([0], change))
            stack = layer_stack(z_edges[z_first + change], mean[starts], mu[starts], check, _WHAT, planes)
            expected = mean, mu
        else:
            stack = layer_stack(*explicit, None, check, _WHAT, planes)
            position = np.searchsorted(explicit[0], centers, side='right')
            expected = explicit[1][position], np.ones(centers.size, dtype=np.complex128)
        stacks.append(stack)
        columns.append(expected)
    problem = _outside_problem(media, ranges, edge_bounds, closed, wanted, centers, column, omegas, columns)
    if problem:
        _report_mismatch(check, exterior, problem)
    return stacks


def _report_mismatch(check, exterior, problem) -> None:
    advice = {'homogeneous': 'vacuum is assumed there; set background to materials (or give the layers)',
              'materials': 'the layers read at the edge of the model must fill everything outside the surface',
              'layers': 'the given layers must be the ones of the model'}[exterior.background]
    if exterior.surface == 'box':
        advice += "; a guide that leaves the box needs surface 'planes'"
    consequence = ('the currents radiate through the assumed stack all the same: what differs outside the surface is '
                   'ignored, so the pattern and the powers are unreliable')
    message = f'{_WHAT}: {problem}; {advice}'
    if exterior.background == 'homogeneous' and exterior.surface == 'box':
        check.warn(message, consequence, key='far field exterior')
    else:
        check.refuse(message, consequence, key='far field exterior')


def _rim_column(media, ranges, kinds) -> np.ndarray:
    """(n_z,) int64 host codes: the most common one of every z layer on the outermost cells of the x / y sides that are
    no mirror."""
    rows = []
    for axis in (0, 1):
        for side in (0, 1):
            if kinds[axis][side] != 'cpml':
                continue
            limits = list(ranges)
            edge = ranges[axis][0] if side == 0 else ranges[axis][1] - 1
            limits[axis] = (edge, edge + 1)
            codes = to_host(media.codes(limits))
            rows.append(codes.reshape(-1, codes.shape[2]))
    if not rows:
        raise ValueError(f'{_WHAT}: a layered exterior needs at least one absorbing (cpml) face normal to x or y')
    rows = np.concatenate(rows)
    column = np.empty(rows.shape[1], dtype=np.int64)
    for layer in range(rows.shape[1]):
        values, counts = np.unique(rows[:, layer], return_counts=True)
        column[layer] = values[np.argmax(counts)]
    return column


def _outside_problem(media, ranges, edge_bounds, closed, wanted, centers, column, omegas, columns) -> str:
    """'' or what differs from the stack (columns: per frequency (eps, mu) of every z layer) outside the surface."""
    xp = media.xp
    n_z = column.size
    reference = xp.asarray(column)
    inner = [slice(max(first - start, 0), last - start) for (first, last), (start, _) in zip(edge_bounds, ranges)]
    judged = xp.asarray(wanted)
    found = {}   # code * n_z + layer -> [cells, first cell (i, j)]
    # the rim column itself against the stack (given layers), then the cells that differ from the rim
    for layer in np.flatnonzero(wanted):
        found[int(column[layer]) * n_z + int(layer)] = [0, None]
    plane_cells = (ranges[1][1] - ranges[1][0]) * n_z
    block = max(1, _SCAN_CELLS // plane_cells)
    for start in range(ranges[0][0], ranges[0][1], block):
        stop = min(start + block, ranges[0][1])
        codes = media.codes(((start, stop), ranges[1], ranges[2]))
        bad = codes != reference[None, None, :]
        if closed:
            low = max(edge_bounds[0][0] - start, 0)
            high = max(min(edge_bounds[0][1], stop) - start, low)
            bad[low:high, inner[1], inner[2]] = False
        else:
            bad &= judged[None, None, :]
        if not bool(bad.any()):
            continue
        rows = xp.nonzero(bad)
        # code * n_z would overflow with many pole bits: number the few codes first
        values, position = xp.unique(codes[bad], return_inverse=True)
        keys, first, counts = xp.unique(position.ravel() * n_z + rows[2], return_index=True, return_counts=True)
        values, keys, counts = to_host(values), to_host(keys), to_host(counts)
        cells = np.stack([to_host(rows[0][first]) + start, to_host(rows[1][first]) + ranges[1][0]], axis=1)
        for key, count, cell in zip(keys, counts, cells):
            code, layer = int(values[key // n_z]), int(key % n_z)
            entry = found.setdefault(code * n_z + layer, [0, None])   # Python integers: no overflow
            entry[0] += int(count)
            entry[1] = tuple(int(index) for index in cell) if entry[1] is None else entry[1]
    codes = np.array([key // n_z for key in found], dtype=np.int64)
    layers = np.array([key % n_z for key in found], dtype=np.int64)
    different = np.zeros(codes.size, dtype=bool)
    for omega, (eps_layer, mu_layer) in zip(omegas, columns):
        different |= _differs(*media.media(codes, omega), eps_layer[layers], mu_layer[layers])
    if not different.any():
        return ''
    index = int(np.flatnonzero(different)[0])
    entry = list(found.values())[index]
    eps = np.mean(media.media(codes[index:index + 1], omegas[0])[0])
    outside = sum(cells[0] for cells, bad_one in zip(found.values(), different) if bad_one)
    where = f'z = {centers[layers[index]]:.4g} m'
    if entry[1] is not None:
        x_edges, y_edges = (np.asarray(edges, dtype=np.float64) for edges in media.engine.domain.cell_edges()[:2])
        i, j = entry[1]
        x, y = 0.5 * (x_edges[i] + x_edges[i + 1]), 0.5 * (y_edges[j] + y_edges[j + 1])
        where = f'(x, y, z) = ({x:.4g}, {y:.4g}, {centers[layers[index]]:.4g}) m'
    text = 'most of the border' if not outside else f'{outside} cells outside the surface'
    return (f'the material at {where} (eps_r {eps:.4g}) is not that of its layer (eps_r '
            f'{columns[0][0][layers[index]]:.4g}; {text})')


def mirror_gap_text(axis) -> str:
    """Refusal of open planes that end before a mirror plane normal to `axis`."""
    return (f'{_WHAT}: the planes must reach the mirror face normal to {axis}, or a strip between them and their image '
            'would be missing; extend the box object to it')


class LayeredNearToFar3D(NearToFar3D):
    """Far field of a FluxBox3D's spectra in a layer stack (module header): box with all six faces, or its two z faces
    only (exterior.surface 'planes'). calibrate(engine) (EMPhysics3D material refresh, before the first step) reads
    `stacks`, one LayerStack per frequency; scripts may set them."""

    def __init__(self, box, cell_edges, cell_centers, exterior, mirrors=(), physics=None, stacks=None):
        super().__init__(box, cell_edges, cell_centers, mirrors=mirrors)
        self.exterior, self.physics, self.stacks = exterior, physics, stacks
        self._closed = exterior.surface == 'box'
        self._planes = tuple((axis, float(self._edges[axis][edge]), sign) for axis, edge, sign in self.mirrors)
        check_stack_mirrors(self._planes, exterior.background == 'homogeneous')
        for axis, edge, _ in self.mirrors:
            if not self._closed and axis != 2 and edge not in box.edge_bounds[axis]:
                raise ValueError(mirror_gap_text(AXES[axis]))

    def calibrate(self, engine) -> None:
        """Read / check the stack of every frequency until the first step (later material changes keep it)."""
        if self.stacks is None or engine.n_step == 0:
            self.stacks = grid_stacks(self.physics, self.box.edge_bounds, self.frequencies, self.exterior)
            for stack in self.stacks:   # a cone that does not fit fails before the run
                self.exterior.cone_half_angle(stack)

    def require_stacks(self) -> list:
        if self.stacks is None:
            raise ValueError(f'{_WHAT}: the layer stack is not read yet (EMPhysics3D.finalize)')
        return self.stacks

    @property
    def extent(self) -> float:
        """Diagonal [m] of the horizontal extent of the unfolded surface."""
        sides = []
        for axis in (0, 1):
            first, last = (float(self._edges[axis][edge]) for edge in self.box.edge_bounds[axis])
            for mirror_axis, plane, _ in self._planes:
                if mirror_axis == axis:
                    reach = max(abs(first - plane), abs(last - plane))
                    first, last = plane - reach, plane + reach
            sides.append(last - first)
        return math.hypot(*sides)

    def host_faces(self) -> list:
        """[(outward, plane, host_pairs)] of the faces off the mirror planes (one transfer each)."""
        on_planes = {(axis, edge) for axis, edge, _ in self.mirrors}
        return [(outward, plane, plane.host_pairs()) for outward, plane in self.box.faces
                if (plane.normal_axis, plane.edge) not in on_planes]

    def amplitude(self, index, directions, faces=None) -> np.ndarray:
        """Complex (n, 3) r E_far / sqrt(eta) (a.u.) of frequency `index` toward unit directions (module header)."""
        directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        stack = self.require_stacks()[index]
        omega = 2.0 * math.pi * float(self.frequencies[index])
        faces = self.host_faces() if faces is None else faces

        def accumulate(waves, moments, up):
            for outward, plane, host_pairs in faces:
                if not self._closed and (outward > 0) != up:   # an open plane radiates into its own half space
                    continue
                for pair, e_spectrum, h_spectrum in host_pairs:
                    self._add_pair(waves, moments, outward, plane, pair, e_spectrum[index], h_spectrum[index])
        field = unfolded_field(lambda wanted: half_space_field(stack, omega, wanted, accumulate), stack, omega,
                               directions, self._planes)
        return field / np.sqrt(self._impedances(stack, directions))[:, None]

    @staticmethod
    def _impedances(stack, directions) -> np.ndarray:
        """(n,) impedance of each direction's half space (eta0 where nothing radiates: the field is 0 there)."""
        values = np.nan_to_num(np.array([stack.half_space(up)[1] for up in (False, True)]), nan=float(ETA0))
        return values[(directions[:, 2] >= 0.0).astype(np.int64)]

    def _add_pair(self, waves, moments, outward, plane, pair, e_values, h_values) -> None:
        """Add one (E, H) sample pair of a face to the moments toward the directions of `waves`."""
        normal, face_axis, cell_axis = plane.normal_axis, pair['face_axis'], pair['cell_axis']
        face_slice = pair['face_slice']
        coordinates = {face_axis: self._edges[face_axis][face_slice.start + 1:face_slice.stop + 1],
                       cell_axis: self._centers[cell_axis][pair['cell_slice']]}
        low, high = sorted((face_axis, cell_axis))
        unit = np.eye(3)
        current_j = outward * np.cross(unit[normal], unit[pair['h_axis']])    # J = n x H
        current_m = -outward * np.cross(unit[normal], unit[pair['e_axis']])   # M = -n x E
        j_axis, m_axis = int(np.argmax(np.abs(current_j))), int(np.argmax(np.abs(current_m)))
        j_values = h_values * pair['area'] * current_j[j_axis]
        m_values = e_values * pair['area'] * current_m[m_axis]
        normal_coordinate = float(self._edges[normal][plane.edge])
        wavevectors = waves.transverse_wavevectors
        for start in range(0, len(wavevectors), DIRECTION_BLOCK):
            block = slice(start, start + DIRECTION_BLOCK)
            phase_low = np.exp(1j * wavevectors[block, low:low + 1] * coordinates[low][None, :])
            if normal == 2:   # J, M horizontal; one profile value per direction
                phase_high = np.exp(1j * wavevectors[block, high:high + 1] * coordinates[high][None, :])
                electric = np.sum((phase_low @ j_values) * phase_high, axis=1)
                magnetic = np.sum((phase_low @ m_values) * phase_high, axis=1)
                v, h_t, i, e_t = (values[:, 0] for values in waves.profiles([normal_coordinate], block))
                moments.j_s[block, j_axis] += v * electric
                moments.j_p[block, j_axis] += e_t * electric
                moments.m_s[block, m_axis] += h_t * magnetic
                moments.m_p[block, m_axis] += i * magnetic
                continue
            phase_normal = np.exp(1j * wavevectors[block, normal] * normal_coordinate)
            electric, magnetic = phase_low @ j_values, phase_low @ m_values   # (block, n_z)
            v, h_t, i, e_t = waves.profiles(coordinates[2], block)
            if j_axis == 2:   # E_z and a horizontal H on z edges
                weight = self._inverse_eps_at_edges(waves.stack, np.arange(face_slice.start + 1, face_slice.stop + 1))
                moments.jz[block] += phase_normal * np.sum(i * electric * weight, axis=1)
                moments.m_s[block, m_axis] += phase_normal * np.sum(h_t * magnetic, axis=1)
                moments.m_p[block, m_axis] += phase_normal * np.sum(i * magnetic, axis=1)
            else:             # a horizontal E and H_z on z cell centres
                weight = 1.0 / waves.stack.mu_r[waves.stack.medium(coordinates[2])]
                moments.mz[block] += phase_normal * np.sum(v * magnetic * weight, axis=1)
                moments.j_s[block, j_axis] += phase_normal * np.sum(v * electric, axis=1)
                moments.j_p[block, j_axis] += phase_normal * np.sum(e_t * electric, axis=1)

    def _inverse_eps_at_edges(self, stack, index) -> np.ndarray:
        """1 / eps_r at the z edges `index`: the mean over the half cells of each edge that lie inside the box."""
        edges = self._edges[2]
        first, last = self.box.edge_bounds[2]
        below = np.where(index > first, edges[index] - edges[np.maximum(index - 1, 0)], 0.0)
        above = np.where(index < last, edges[np.minimum(index + 1, edges.size - 1)] - edges[index], 0.0)
        lower, upper = (1.0 / stack.eps_r[stack.medium(edges[index] + shift)] for shift in (-0.25 * below,
                                                                                             0.25 * above))
        return (below * lower + above * upper) / (below + above)

    def far_field_amplitude(self, directions):
        """Complex (n_f, n_dir, 3), as NearToFar3D.far_field_amplitude with the impedance of each half space."""
        faces = self.host_faces()
        return np.stack([self.amplitude(index, directions, faces) for index in range(self.frequencies.size)])

    def rim_levels(self) -> dict:
        """{'lower' / 'upper': largest tangential |E| at the open rim of that plane over its peak}, over the wavelengths
        ({} for a closed box); a mirror plane is no rim."""
        levels = {}
        if self._closed:
            return levels
        for outward, plane in self.box.faces:
            bounds = {}
            for axis in (0, 1):
                first, last = self.box.edge_bounds[axis]
                on_mirror = {edge for mirror_axis, edge, _ in self.mirrors if mirror_axis == axis}
                bounds[axis] = (self._edges[axis][first], self._edges[axis][last], first not in on_mirror,
                                last not in on_mirror)
            pairs = plane.host_pairs()
            for index in range(self.frequencies.size):
                peaks, rims = [], []
                for pair, e_spectrum, _ in pairs:
                    face_axis, cell_axis = pair['face_axis'], pair['cell_axis']
                    samples = {face_axis: self._edges[face_axis][pair['face_slice'].start + 1:
                                                                 pair['face_slice'].stop + 1],
                               cell_axis: self._centers[cell_axis][pair['cell_slice']]}
                    grid = np.meshgrid(samples[0], samples[1], indexing='ij')
                    magnitude = np.abs(e_spectrum[index])
                    peaks.append(float(np.max(magnitude)))
                    rims.append(rim_level(grid, magnitude, (bounds[0], bounds[1])) * peaks[-1])
                side = 'upper' if outward > 0 else 'lower'
                level = max(rims) / max(peaks) if max(peaks) > 0.0 else 0.0
                levels[side] = max(levels.get(side, 0.0), level)
        return levels


def layered_far_field_result_3d(monitor, physics, cut_plane='xz', n_angles=360, n_theta=61, n_phi=120) -> dict:
    """far_field_result_3d plus, per wavelength, the pattern on a (theta, phi) grid ('power_sphere' a.u. per steradian
    in the medium of each direction, 'directivity' 4 pi U / radiated_power), radiated_power_up / _down / radiated_power
    and surface_power (a.u., of the unfolded structure), cone_power with a cone, the same as *_per_cw [W] when every
    source shares one waveform, and the stack (stack_result_keys)."""
    exterior, stacks = monitor.exterior, monitor.require_stacks()
    result = far_field_result_3d(monitor, physics, cut_plane, n_angles)
    theta, phi, directions, weights = theta_phi_grid(n_theta, n_phi)
    check = model_check_of(physics.domain)
    faces = monitor.host_faces()
    frequencies = np.asarray(monitor.frequencies, dtype=np.float64)
    extent = monitor.extent
    records, spheres, texts = [], [], []
    for index, (frequency, stack) in enumerate(zip(frequencies, stacks)):
        omega = 2.0 * math.pi * float(frequency)

        def intensity(wanted, index=index):
            return np.sum(np.abs(monitor.amplitude(index, wanted, faces)) ** 2, axis=1)
        sphere = intensity(directions.reshape(-1, 3)).reshape(weights.shape)
        record = pattern_powers(sphere, stack, directions, weights)
        texts.append(grid_issue(extent, C0 / float(frequency), stack, n_theta, n_phi))
        if exterior.cone_na > 0.0:
            record['cone_power'], record['cone_half_angle'], text = exterior.cone_power(stack, omega, extent, intensity)
            texts.append(text)
        spheres.append(sphere)
        records.append(record)
    texts += [rim_warning(side, level) for side, level in monitor.rim_levels().items()]
    for text in dict.fromkeys(text for text in texts if text):
        check.warn(f'{_WHAT}: {text}')
    powers = {name: np.array([record[name] for record in records]) for name in records[0]}
    # the flux spectra carry cos(omega dt / 2), the far field does not (near_to_far3d)
    dt = monitor.box.faces[0][1].dt
    powers['surface_power'] = (mirror_factor(monitor.box, physics) * monitor.box.flux()
                               / np.cos(np.pi * frequencies * dt))
    half_angle = powers.pop('cone_half_angle', None)
    sphere = np.stack(spheres)
    radiated = powers['radiated_power']
    scale = np.where(radiated > 0.0, 4.0 * math.pi / np.where(radiated > 0.0, radiated, 1.0), np.nan)
    result.update(powers, theta=theta, phi=phi, power_sphere=sphere, directivity=sphere * scale[:, None, None],
                  surface=exterior.surface, **stack_result_keys(stacks))
    if half_angle is not None:
        result['cone_half_angle'] = half_angle
    shared = shared_waveform_spectrum(physics, frequencies, monitor.sample_interval)
    if shared is not None:
        result.update({f'{name}_per_cw': _per_cw(values, *shared, factor=2.0) for name, values in powers.items()})
    return result
