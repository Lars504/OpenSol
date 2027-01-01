"""First-order sensitivities of the effective indices of em_modes to the permittivity of the selected domains and to the
position of their walls, from the solved modes (em_modes feature 'index_sensitivity'); host numpy."""
# Perturbation of a mode exp(-j beta z) in media with symmetric tensors, in the form without conjugates, which holds
# with loss too (the reciprocal mode of (E_t, E_z) is (E_t, -E_z)):
#   d beta = omega eps0 int d_eps (E_t . E_t - E_z^2) dA / N,   N = 2 int (E x H)_z dA   (lossless: 4 x the power)
# A wall moved by h along its normal out of the selected domains changes eps in a shell where E_t and D_n are
# continuous (Johnson et al., PRE 65 066611, 2002):
#   d beta = omega eps0 int h [(eps_in - eps_out) (E_s^2 - E_z^2) + (1 / eps_out - 1 / eps_in) (D_n / eps0)^2] dl / N
# with E_s along the outline in the cross-section. A move of the walls that look toward +x by dx is h = n_x dx there.
# The permittivities of a wall at an angle are those along its normal and its tangent (exact when isotropic, or for
# walls along x and y).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, EPS0
from .roughness_loss import wall_faces, wall_fields

SENSITIVITY_COLUMNS = ('mode_number', 'n_eff', 'dn_deps', 'dn_dindex', 'dn_dx_lo', 'dn_dx_hi', 'dn_dy_lo',
                       'dn_dy_hi', 'dn_dwidth', 'dn_dgrow')
SENSITIVITY_UNITS = ('1', '1', '1', '1', '1/m', '1/m', '1/m', '1/m', '1/m', '1/m')


@dataclass(frozen=True, eq=False)
class WallTrace:
    """One mode on the walls of the selected domains at n points: outward normals (n, 2), lengths (n,) [m] (mirror
    images counted), E_s and E_z there, D_n / eps0, and (n, 3) permittivities (xx, yy, zz) of both sides."""
    normals: np.ndarray
    lengths: np.ndarray
    e_s: np.ndarray
    e_z: np.ndarray
    d_n: np.ndarray
    eps_in: np.ndarray
    eps_out: np.ndarray

    def density(self) -> np.ndarray:
        """Complex (n,): the integrand of the wall formula per unit h (module header)."""
        along_normal = np.column_stack([self.normals ** 2, np.zeros(len(self.normals))])
        along_wall = np.column_stack([self.normals[:, ::-1] ** 2, np.zeros(len(self.normals))])
        normal_in, normal_out = ((eps * along_normal).sum(axis=1) for eps in (self.eps_in, self.eps_out))
        wall_in, wall_out = ((eps * along_wall).sum(axis=1) for eps in (self.eps_in, self.eps_out))
        return ((wall_in - wall_out) * self.e_s ** 2 - (self.eps_in[:, 2] - self.eps_out[:, 2]) * self.e_z ** 2
                + (1.0 / normal_out - 1.0 / normal_in) * self.d_n ** 2)


class IndexSensitivityMonitor:
    """Sensitivities of every mode of the last solve (SENSITIVITY_COLUMNS) to a host bool mask of cells or elements."""

    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)
        self.rows = None
        self.omega = None

    def record(self, physics):
        """ValueError with a bend, a Bloch phase, or a wall next to a conductor."""
        if physics.bend is not None:
            raise ValueError('index_sensitivity is computed for straight guides only: set bend_radius 0')
        if physics.boundary_config.has_bloch_phase:
            raise ValueError('index_sensitivity needs Bloch k = 0')
        points, omega = physics.mode_points(), physics.solved_omega
        on, k0 = points.on(self.mask), omega / C0
        root = np.sqrt(points.material(omega)[0][:, on])
        weights = points.weights[on]
        trace_of = physics.wall_traces(self.mask)
        rows = []
        for number, mode in enumerate(physics.modes, start=1):
            index = complex(mode.n_eff).real
            if points._no_energy(mode):   # no power, or a share in the absorbing layer: N is not in the window
                rows.append([number, index] + [math.nan] * (len(SENSITIVITY_COLUMNS) - 2))
                continue
            fields = points.read(mode)
            norm = 2.0 * np.sum(points.weights * (fields['ex'] * fields['hy'] - fields['ey'] * fields['hx']))
            scale = omega * EPS0 / (norm * k0)   # of d n_eff
            squares = np.stack([fields['ex'][on] ** 2, fields['ey'][on] ** 2, -fields['ez'][on] ** 2])
            values = [np.sum(squares * weights), np.sum(2.0 * root * squares * weights)]
            trace = trace_of(mode)
            density, (n_x, n_y) = trace.density() * trace.lengths, trace.normals.T
            sides = [np.sum(np.maximum(out, 0.0) * density) for out in (-n_x, n_x, -n_y, n_y)]
            values += sides + [0.5 * (sides[0] + sides[1]), np.sum(density)]
            rows.append([number, index] + [float((scale * value).real) for value in values])
        self.omega, self.rows = omega, rows


def grid_wall_traces(physics, mask):
    """wall_traces of a tensor grid: mode -> WallTrace on the Yee faces between selected and other cells."""
    bc, domain = physics.boundary_config, physics.domain
    periodic = (bool(bc.periodic_x), bool(bc.periodic_y))
    pec = None if physics.pec_cells is None else np.asarray(_host(physics.pec_cells))
    walls = wall_faces(mask, domain.cell_edges(), domain.cell_centers(), domain.cell_widths(),
                       domain.physical_window(), periodic, 'all', pec, 'index_sensitivity')
    materials = physics.point_materials()
    mirror = float(materials.layout.mirror_factor)

    def trace(mode):
        parts = []
        for wall in walls:
            d_n, e_s, e_z, eps_in, eps_out = wall_fields(wall, mode, materials, periodic, physics.wrap_factors,
                                                           extrapolated=True)
            normals = np.zeros((wall.cells.size, 2))
            normals[:, wall.normal_axis] = 1.0 if wall.inner_lo else -1.0
            parts.append((normals, mirror * wall.lengths, e_s, e_z, d_n, eps_in, eps_out))
        return _joined(parts)
    return trace


def triangle_wall_traces(physics, mask):
    """wall_traces of a triangles mesh: mode -> WallTrace at Gauss points of the edges between selected and other
    elements (fields: the mean of both sides)."""
    from ...fem.indicators import edge_sides, lagrange_at, nedelec_at
    layout, materials = physics._solve_layout, physics._solved_materials
    mesh = layout.mesh
    if materials.eps_xy is not None:
        raise ValueError('index_sensitivity: a crystal turned in the cross-section (eps_xy) is not covered')
    inside = mesh.pml_faces == 0
    pairs = mesh.edge_elements
    inner = np.flatnonzero((pairs[:, 1] >= 0) & (mask[pairs[:, 0]] != mask[np.maximum(pairs[:, 1], 0)]))
    inner = inner[inside[pairs[inner]].all(axis=1)]
    if np.any(np.asarray(materials.pec)[pairs[inner]]):
        raise ValueError(_CONDUCTOR.format('index_sensitivity'))
    sides = edge_sides(mesh, inner, inside, layout.order)
    outward = np.where(mask[sides.elements[:, 0]], 1.0, -1.0)[:, None, None]   # normals leave side 0
    normals = (outward * sides.normals).reshape(-1, 2)
    tangent = np.stack([-sides.normals[..., 1], sides.normals[..., 0]], axis=-1)
    eps = np.column_stack([materials.eps_xx, materials.eps_yy, materials.eps_zz])
    selected = np.where(mask[sides.elements[:, 0]], sides.elements[:, 0], sides.elements[:, 1])
    other = sides.elements.sum(axis=1) - selected
    per = sides.weights.shape[1]
    references = [sides.reference_points(side) for side in (0, 1)]
    split = layout.nedelec.n_dofs

    def trace(mode):
        e_s, e_z, d_n = (np.zeros(sides.weights.shape, dtype=np.complex128) for _ in range(3))
        for side in (0, 1):
            elements = sides.elements[:, side]
            e_t = nedelec_at(layout.nedelec, mode.coefficients[:split], elements, references[side])[0]
            e_z += 0.5 * lagrange_at(layout.lagrange, mode.coefficients[split:], elements, references[side])[0]
            e_s += 0.5 * np.sum(e_t * tangent, axis=-1)
            d_n += 0.5 * np.sum(eps[elements][:, None, :2] * e_t * sides.normals, axis=-1)
        return WallTrace(normals, float(layout.mirror_factor) * sides.weights.ravel(), e_s.ravel(), e_z.ravel(),
                         d_n.ravel(), np.repeat(eps[selected], per, axis=0), np.repeat(eps[other], per, axis=0))
    return trace


_CONDUCTOR = ('{}: a wall of the selected domains borders a conductor (pec_domain); select only domains between '
              'dielectrics')


def _joined(parts) -> WallTrace:
    if not parts:
        empty, none = np.zeros(0, dtype=np.complex128), np.zeros((0, 3), dtype=np.complex128)
        return WallTrace(np.zeros((0, 2)), np.zeros(0), empty, empty, empty, none, none)
    return WallTrace(*(np.concatenate(columns) for columns in zip(*parts)))


def _host(array):
    from ...core.backend import to_host
    return to_host(array)


def index_sensitivity_result(monitor) -> dict:
    """'table' of an IndexSensitivityMonitor (one row per mode); extra wavelength [m]; ValueError before the first
    solve."""
    if monitor.rows is None:
        raise ValueError('not solved yet: index_sensitivity has no solve (run a mode_analysis or frequency_domain study)')
    return {'kind': 'table', 'columns': list(SENSITIVITY_COLUMNS), 'units': list(SENSITIVITY_UNITS),
            'rows': [list(row) for row in monitor.rows], 'wavelength': float(2.0 * math.pi * C0 / monitor.omega)}
