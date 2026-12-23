"""Strain-optic permittivity change of the 3D solid (the solid_em_strain_optic_3d coupling): the elastic strain of
every photoelastic cell of the optical mesh, its impermeability change in model axes (cubic, isotropic or crystal
tensor at any angle), the index and off-diagonal permittivity transforms, the cell map between two 3D meshes and the
conversion between stress-optic and strain-optic coefficients."""
# Law (Voigt order xx, yy, zz, yz, xz, xy; B = eps^-1 relative; model axes)
#   dB_I = p_IJ S_J,  S = elastic strain with engineering shear (S_4 = 2 e_yz, ...),  p_IJ = p_ijkl (no factor)
#   d eps = -eps dB eps, with the diagonal n0^2 of the unstressed material on both sides:
#     dn_ii = -1/2 n0_ii^3 dB_ii      (an 'index' contribution)
#     d eps_ij = -n0_ii^2 n0_jj^2 dB_ij  (i != j; a 'sum' contribution: em_fdfd_3d on tetrahedra, em_fdtd_3d)
#   In a crystal whose own tensor has off-diagonal entries this leaves out terms of the relative size
#   |eps_ij| / eps_ii of the change (own_shear_ratio).
# Cubic p with cube axes a_m (columns m of R, rows = model axes in crystal axes):
#   p_ijkl = p12 d_ij d_kl + p44 (d_ik d_jl + d_il d_jk) + (p11 - p12 - 2 p44) sum_m R_im R_jm R_km R_lm
# Elastic strain e: the strain that carries stress, e = strain - alpha dT + C^-1 sigma_0:
# - minus the free thermal expansion: a dn/dT is measured on a stress-free sample, so it already holds the index change
#   of the free expansion; heat_em_thermo_optic beside this coupling counts nothing twice;
# - plus the strain C^-1 sigma_0 of an initial stress (film stress): the solid's displacement only relaxes it. n0 is
#   then the index of the unstressed material.
# Strain is piecewise constant (one value per element or cell) and is moved cell to cell, never interpolated: a target
# cell takes the source cell that holds its centre and, where that is of another material (staircase edges, two meshes),
# the nearest source cell of its own material. No strain is averaged across a material interface.
import numpy as np

from ...core.backend import array_module_of
from ...core.constants import DTYPE, TENSOR_MESH
from ..em.index_reference import reference_index

VOIGT_ROWS = {'xx': 0, 'yy': 1, 'zz': 2, 'yz': 3, 'xz': 4, 'xy': 5}
_VOIGT_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
# index slot of the permittivity component along model axis x, y, z
AXIS_SLOTS = {'x': 'eps_xx_update', 'y': 'eps_yy_update', 'z': 'eps_r_update'}
PHOTOELASTIC_ARRAYS = ('photoelastic_p11', 'photoelastic_p12', 'photoelastic_p44')
# rms of the dropped off-diagonal changes over the rms of the kept diagonal ones (diagonal-only solvers): the size of
# the error is a judgement, not a bound (a first-order mode shift needs both transverse field components)
DROPPED_SHEAR_WARNING = 0.1
DROPPED_SHEAR_LIMIT = 1.0
OWN_SHEAR_WARNING = 0.05      # |eps_ij| / sqrt(eps_ii eps_jj) of the material itself above which the law is reported
_NEGLIGIBLE_CHANGE = 1e-9     # rms dB below which no share is judged (round-off of an unloaded solid)
_POINT_CHUNK = 1 << 20        # target cells located at a time (float64 (n, 3) centres)


# ---- photoelastic tensors ----
def cubic_photoelastic_basis(rotation) -> np.ndarray:
    """(3, 6, 6) float64 K_k with p_IJ = p11 K_0 + p12 K_1 + p44 K_2 of a cubic crystal in model axes (header);
    rotation: (3, 3), rows = model axes in crystal axes. p44 = (p11 - p12) / 2 (isotropic) does not depend on it."""
    rotation = np.asarray(rotation, dtype=np.float64)
    products = np.array([rotation[i] * rotation[j] for i, j in _VOIGT_PAIRS])   # (6, 3) R_im R_jm
    cube = products @ products.T
    trace = np.zeros((6, 6))
    trace[:3, :3] = 1.0
    shear = np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    return np.stack((cube, trace - cube, shear - 2.0 * cube))


def strain_optic_coefficients(c1, c2, n0, young, poisson) -> tuple:
    """(p11, p12) of an isotropic material from its stress-optic coefficients C1, C2 [1/Pa], defined by n_i = n0 - C1
    sigma_i - C2 (sigma_j + sigma_k) (tension positive; authors differ in sign): sigma = lambda tr(e) + 2 mu e_i in dn_i
    = -n0^3 / 2 (p11 e_i + p12 (e_j + e_k))."""
    lame = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = 0.5 * young / (1.0 + poisson)
    scale = 2.0 / n0 ** 3
    return (scale * (c1 * (lame + 2.0 * shear) + 2.0 * c2 * lame),
            scale * (c1 * lame + 2.0 * c2 * (lame + shear)))


def stress_optic_coefficients(p11, p12, n0, young, poisson) -> tuple:
    """(C1, C2) [1/Pa] of an isotropic material from p11, p12 (the inverse of strain_optic_coefficients)."""
    scale = 0.5 * n0 ** 3 / young
    return scale * (p11 - 2.0 * poisson * p12), scale * (p12 - poisson * (p11 + p12))


# ---- cell map between two 3D meshes ----
def _cell_points(domain, cells) -> np.ndarray:
    """Host float64 (k, 3) centres of the flat cell / element numbers, those of a PML layer moved to the window edge
    (materials and strain continue into it unchanged)."""
    if domain.grid_kind != TENSOR_MESH:
        return domain.mesh.inset_centroids()[cells]
    points = np.empty((len(cells), 3))
    indices = np.unravel_index(cells, domain.materials.shape)
    for axis, (edges, window) in enumerate(zip(domain.cell_edges(), domain.physical_window())):
        index = np.clip(indices[axis], window.start, window.stop - 1)
        points[:, axis] = 0.5 * (edges[index] + edges[index + 1])
    return points


def _holding_cells(domain, points) -> np.ndarray:
    """int64 (k,) flat number of the window cell / element holding each point, -1 where none does."""
    if domain.grid_kind != TENSOR_MESH:
        return domain.point_locator().locate(points)[0]
    indices = [np.clip(np.searchsorted(edges, points[:, axis], side='right') - 1, window.start, window.stop - 1)
               for axis, (edges, window) in enumerate(zip(domain.cell_edges(), domain.physical_window()))]
    return np.ravel_multi_index(indices, domain.materials.shape)


def _window_cells(domain, selected) -> np.ndarray:
    """Flat numbers of the selected (flat bool) cells / elements inside the window."""
    if domain.grid_kind != TENSOR_MESH:
        return np.flatnonzero(selected & domain.mesh.window_elements())
    window = np.zeros(domain.materials.shape, dtype=bool)
    window[tuple(domain.physical_window())] = True
    return np.flatnonzero(selected & window.ravel())


def map_cells(source_domain, source_labels, target_domain, target_labels, cells) -> np.ndarray:
    """int64 (k,) flat source cell / element whose strain each target cell of `cells` (flat numbers) takes: the one that
    holds its centre or, where that is of another material (labels: flat material numbers of every cell), the nearest
    centre of its own material; -1 for a material the source mesh does not hold."""
    wanted = target_labels[cells]
    if source_domain is target_domain and target_domain.grid_kind == TENSOR_MESH:
        return np.array(cells, dtype=np.int64)   # the solid's outputs continue into the PML layers
    source = np.empty(len(cells), dtype=np.int64)
    if source_domain is target_domain:   # one tetrahedron mesh: only the PML shell looks for its window neighbour
        source[:] = cells
        moved = np.flatnonzero(~target_domain.mesh.window_elements()[cells])
    else:
        moved = np.arange(len(cells))
    for start in range(0, len(moved), _POINT_CHUNK):
        chunk = moved[start:start + _POINT_CHUNK]
        source[chunk] = _holding_cells(source_domain, _cell_points(target_domain, cells[chunk]))
    other = np.flatnonzero((source < 0) | (source_labels[np.maximum(source, 0)] != wanted))
    if other.size:
        from scipy.spatial import cKDTree
        for label in np.unique(wanted[other]):
            rows = other[wanted[other] == label]
            candidates = _window_cells(source_domain, source_labels == label)
            if not candidates.size:
                source[rows] = -1
                continue
            nearest = cKDTree(_cell_points(source_domain, candidates)).query(_cell_points(target_domain,
                                                                                          cells[rows]))[1]
            source[rows] = candidates[nearest]
    return source


# ---- the change ----
class StrainOpticChange3D:
    """Impermeability change dB of the photoelastic cells of an optical mesh from the shown strain of a 3D solid; one
    object serves every slot of a coupling. solid: the solver itself (not a transferred view); materials: MaterialGrid
    of the optical mesh (photoelastic_* painted there), xp the run's array module; cells: flat target cells (k,);
    source: their solid cells (k,) (map_cells); rotation: (3, 3) of the cube axes; crystals: [(positions in cells,
    (6, 6) p in model axes)]; keeps_shear: the target takes the off-diagonal changes, else their size is judged
    (check: a ModelCheck; reason: why it takes none); uncoupled: None or a function giving the target's bool cells where
    it takes none although keeps_shear (None: nowhere), whose part is judged alike."""

    def __init__(self, name, solid, materials, xp, cells, source, rotation, crystals, keeps_shear, check,
                 reason='this wave physics holds a diagonal permittivity only', uncoupled=None):
        self.name = name
        self.solid = solid
        self.materials = materials
        self.xp = xp
        self.cells = xp.asarray(cells)
        self._source = xp.asarray(source)
        self._basis = cubic_photoelastic_basis(rotation)
        self._crystals = [(xp.asarray(positions), np.asarray(tensor, dtype=np.float64))
                          for positions, tensor in crystals]
        self._keeps_shear = bool(keeps_shear)
        self._reason = reason
        self._uncoupled = uncoupled
        self._check = check
        self._rows = {}   # {Voigt row: xp float32 (k,)} of the transfer under way not read yet
        self._solves = None   # n_solves of the solid they belong to

    def row(self, row):
        """xp float32 (k,) dB of Voigt row `row` for the shown state, None (no new data) while the solid shows a mode
        shape or a frequency response. The rows of one transfer share one evaluation: every slot reads its row once per
        transfer and takes it out, so a row asked for again belongs to the next one (as does any row after another solve
        of the solid: a slot whose n0 follows the frequency reads its row alone, which leaves the others behind)."""
        solves = getattr(self.solid, 'n_solves', None)
        if row not in self._rows or solves != self._solves:
            self._rows, self._solves = self._evaluate(), solves
        return self._rows.pop(row, None)

    def _evaluate(self):
        solid = self.solid
        if getattr(solid, '_shows_mode', False) or getattr(solid, '_shows_harmonic', False):
            self._check.warn(f"coupling '{self.name}': the solid shows a vibration mode or a frequency response",
                             'its amplitude is no static strain, so the permittivity keeps the last static state '
                             '(none: the unstressed one)', key=('strain optic mode', self.name))
            return {}
        strain = self._elastic_strain()
        coefficients = self._coefficients()
        rows = {}
        for row in range(6):
            change = self._combined(strain, self._basis[:, row], coefficients)
            for positions, tensor in self._crystals:
                own = self.xp.zeros(len(positions), dtype=DTYPE)
                for column in np.flatnonzero(tensor[row]):
                    own += DTYPE(tensor[row, column]) * strain[column][positions]
                change[positions] = own
            rows[row] = change
        if not self._keeps_shear:
            self._judge_dropped(rows, self._reason)
            rows = {row: rows[row] for row in range(3)}
        elif self._uncoupled is not None:
            held = self._uncoupled()
            if held is not None:
                held = held.ravel()[self.cells]
                self._judge_dropped({row: self.xp.where(held, values, DTYPE(0.0)) if row > 2 else values
                                     for row, values in rows.items()},
                                    'it falls in absorbing, dispersive, nonlinear or gain material or in the cells '
                                    'beside such material, where this wave physics keeps the diagonal permittivity')
        return rows

    def _combined(self, strain, basis_rows, coefficients):
        """sum_k p_k sum_J K_kJ S_J of the cubic law (basis_rows: three (6,) rows; zero entries cost nothing)."""
        total = self.xp.zeros(len(self.cells), dtype=DTYPE)
        for coefficient, weights in zip(coefficients, basis_rows):
            for column in np.flatnonzero(np.abs(weights) > 1e-14):
                total += DTYPE(weights[column]) * coefficient * strain[column]
        return total

    def _coefficients(self):
        """(p11, p12, p44) xp float32 (k,) of the cells; an unset p44 (NaN, or no array) is the isotropic one."""
        xp = self.xp
        p11, p12 = (getattr(self.materials, name).ravel()[self.cells] for name in PHOTOELASTIC_ARRAYS[:2])
        isotropic = DTYPE(0.5) * (p11 - p12)
        if PHOTOELASTIC_ARRAYS[2] not in self.materials.property_names():
            return p11, p12, isotropic
        p44 = self.materials.photoelastic_p44.ravel()[self.cells]
        return p11, p12, xp.where(xp.isnan(p44), isotropic, p44)

    def _elastic_strain(self):
        """Six xp float32 (k,) Voigt rows (engineering shear) of the elastic strain (header) of the cells."""
        xp, state = self.xp, self.solid.state()
        strain = [state[f'elastic_strain_{pair}'].ravel()[self._source] for pair in ('xx', 'yy', 'zz')]
        strain += [DTYPE(2.0) * state[f'strain_{pair}'].ravel()[self._source] for pair in ('yz', 'xz', 'xy')]
        initial = getattr(self.solid, 'initial_elastic_strain', None)
        initial = None if initial is None else initial()
        if initial is not None:
            for row in range(6):
                strain[row] += xp.asarray(initial[:, row], dtype=DTYPE)[self._source]
        return strain

    def _judge_dropped(self, rows, reason):
        """Warning / refusal when the off-diagonal rows the target leaves out (reason: why) are a large part of the
        change (cell rms, no volume weights)."""
        xp = self.xp
        if not len(self.cells):
            return

        def rms(indices):
            return float(xp.sqrt(sum(xp.mean(xp.square(rows[row], dtype=np.float64)) for row in indices)))
        kept, dropped = rms((0, 1, 2)), rms((3, 4, 5))
        if dropped <= _NEGLIGIBLE_CHANGE or dropped <= DROPPED_SHEAR_WARNING * kept:
            return
        share = 'more than' if kept <= 0.0 else f'{dropped / kept:.3g} times'
        message = (f"coupling '{self.name}': the shear part of the strain-optic change (Delta(1 / eps)_yz, _xz, "
                   f'_xy) is {share} the diagonal part (rms over the photoelastic cells), and {reason}')
        consequence = ('the shear part is left out: the index changes along x, y, z stay right, but the turn of the '
                       'principal axes and the coupling between the polarisations it causes are missing (em_fdfd_3d on '
                       'a tetrahedra mesh keeps it)')
        if dropped > DROPPED_SHEAR_LIMIT * kept:
            self._check.refuse(message, consequence, key=('strain optic shear', self.name))
        else:
            self._check.warn(message, consequence, key=('strain optic shear', self.name))


# ---- transforms ----
def index_shift_transform(change, slot, axis):
    """CouplingTerm transform -> the full-grid / per-element dn of index slot `slot` (model axis 'x' | 'y' | 'z'):
    -1/2 n0^3 dB_ii in the photoelastic cells, 0 elsewhere."""
    row = VOIGT_ROWS[axis + axis]

    def transform(_, src, tgt):
        inverse = change.row(row)
        if inverse is None:
            return None
        n0 = reference_index(tgt.domain.materials, slot)
        shift = tgt.domain.xp.zeros(n0.size, dtype=DTYPE)
        shift[change.cells] = DTYPE(-0.5) * n0.ravel()[change.cells] ** 3 * inverse
        return shift.reshape(n0.shape)
    return transform


def shear_shift_transform(change, pair):
    """CouplingTerm transform -> the per-element / full-grid d eps_ij of `pair` ('xy' | 'xz' | 'yz'): -n0_ii^2 n0_jj^2
    dB_ij. Runs after the index terms of the same coupling, whose slot sums record the n0 of both axes."""
    row = VOIGT_ROWS[pair]

    def transform(_, src, tgt):
        inverse = change.row(row)
        if inverse is None:
            return None
        materials = tgt.domain.materials
        n0_i, n0_j = (reference_index(materials, AXIS_SLOTS[axis]) for axis in pair)
        shift = tgt.domain.xp.zeros(n0_i.size, dtype=DTYPE)
        shift[change.cells] = -(n0_i.ravel()[change.cells] * n0_j.ravel()[change.cells]) ** 2 * inverse
        return shift.reshape(n0_i.shape)
    return transform


def own_shear_ratio(materials, names, cells) -> float:
    """Largest |eps_ij| / sqrt(eps_ii eps_jj) of the materials' own off-diagonal entries `names` (allocated arrays) in
    the cells: the relative size of what the law leaves out there."""
    allocated = materials.property_names()
    largest = 0.0
    for name in names:
        if name in allocated and len(cells):
            diagonal = [getattr(materials, {'x': 'eps_xx', 'y': 'eps_yy', 'z': 'eps_r'}[axis]).ravel()[cells]
                        for axis in name[-2:]]
            xp = array_module_of(diagonal[0])
            scale = xp.sqrt(xp.maximum(xp.abs(diagonal[0] * diagonal[1]), DTYPE(1e-30)))
            largest = max(largest, float((xp.abs(getattr(materials, name).ravel()[cells]) / scale).max()))
    return largest
