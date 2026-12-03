"""Yee difference operators of the 2D FDTD stencil for frequency-domain solvers (A1) and the FDFD Helmholtz assembly;
numpy / scipy or cupy / cupyx. Flat index i*ny + j; 'e' derivatives land on cell centres, 'h' on hi faces."""
# Inputs: grid_cell_widths(domain.grid) and cpml_grading_cell_size(domain). PML stretch: kappa when omega is None
# (exactly as the FDTD kernels fold it), else s = kappa + sigma/(alpha + j omega eps0) in exp(+j omega t). pec / pmc /
# mirror faces are plain non-periodic edges here (their polarisation-dependent outer rows are the caller's:
# pin_image_cells). Bloch k != 0 (F(x + L) = F(x) e^{-j k L}, L = sum of the cell widths, as the FDTD wraps): the 'h'
# wrap entry (row n-1, col 0) carries e^{-j k L}, the 'e' one (row 0, col n-1) e^{+j k L}, so the FDFD operator is no
# longer complex symmetric (lossless and PML-free: Hermitian up to the row scaling). Assumes cupyx.scipy.sparse (cupy
# 13.3) provides coo_matrix, csr_matrix((data, indices, indptr)), identity, kron, diags, issparse, astype, csr @ csr /
# csr + csr, csr @ vector and tocsr (which sums duplicates). Products with a diagonal are never sparse products here:
# _column_scaled / _kept_entries scale or select the stored entries (cuSPARSE SpGEMM workspaces grow with the rows).
import math
import weakref
from dataclasses import dataclass

import numpy as np

from ...core.backend import array_module_of
from ...core.constants import EPS0
from ...fem.fixed_pattern import scatter_add
from .boundaries import cpml_axis_profiles
from .yee_grid import yee_inverse_spacings


def _sparse_module(xp):
    """scipy.sparse for numpy, cupyx.scipy.sparse for cupy (imported lazily); TypeError for another module."""
    module_name = getattr(xp, '__name__', '')
    if module_name == 'numpy':
        import scipy.sparse
        return scipy.sparse
    if module_name == 'cupy':
        import cupyx.scipy.sparse
        return cupyx.scipy.sparse
    raise TypeError(f"xp must be the numpy or the cupy module, got {xp!r}")


def pml_stretch(sigma, kappa, alpha, omega):
    """Complex128 coordinate stretch s = kappa + sigma/(alpha + j omega eps0) where sigma > 0, exactly kappa where
    sigma = 0 (Im s < 0 in exp(+j omega t)); sigma, alpha [S/m], omega [rad/s] > 0."""
    omega = float(omega)
    if not (math.isfinite(omega) and omega > 0.0):
        raise ValueError(f"pml_stretch needs a finite angular frequency omega > 0 [rad/s], got {omega!r}")
    sigma = np.asarray(sigma, dtype=np.float64)
    kappa = np.asarray(kappa, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    if np.any(sigma < 0.0):
        raise ValueError(f"pml_stretch needs sigma >= 0, got min {float(np.min(sigma))!r}")
    return np.where(sigma > 0.0, kappa + sigma / (alpha + 1j * omega * EPS0), kappa + 0j)


def difference_matrix_1d(inverse_spacing, location, periodic, stretch=None, xp=np, sparse=True, wrap_phase=0.0):
    """(n, n) Yee difference with weights w_i = inverse_spacing[i] / stretch[i]: 'e' = backward onto cell centres, 'h' =
    forward onto hi faces. Non-periodic: 'h' row n-1 is zero, 'e' row 0 reads the missing lo face as 0 (w_0 at (0, 0)).
    Periodic: wrap_phase = k L [rad] of a Bloch axis (wrapped sample times e^{-j k L} across the hi end)."""
    wrap_phase = float(wrap_phase)
    if wrap_phase != 0.0 and not periodic:
        raise ValueError(f"difference_matrix_1d: a Bloch wrap_phase ({wrap_phase!r} rad) needs a periodic axis")
    weights = np.asarray(inverse_spacing, dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError(f"inverse_spacing must be a non-empty 1D array, got shape {weights.shape}")
    n_cells = weights.size
    if stretch is not None:
        stretch = np.asarray(stretch)
        if stretch.shape != weights.shape:
            raise ValueError(f"stretch shape {stretch.shape} does not match inverse_spacing shape {weights.shape}")
        stretch_dtype = np.complex128 if np.iscomplexobj(stretch) else np.float64
        weights = weights / stretch.astype(stretch_dtype)
    if location == 'e':
        rows = np.arange(0 if periodic else 1, n_cells, dtype=np.int32)
        plus_cols, minus_cols = rows, (rows - 1) % n_cells
    elif location == 'h':
        rows = np.arange(n_cells if periodic else n_cells - 1, dtype=np.int32)
        plus_cols, minus_cols = (rows + 1) % n_cells, rows
    else:
        raise ValueError(f"location must be 'e' (cell centres) or 'h' (hi faces), got {location!r}")
    row_index = np.concatenate((rows, rows)).astype(np.int32)
    col_index = np.concatenate((plus_cols, minus_cols)).astype(np.int32)
    data = np.concatenate((weights[rows], -weights[rows]))
    if wrap_phase != 0.0:
        # 'h' row n-1 reads u[0] one period up (u e^{-j k L}); 'e' row 0 reads face n-1 one period down (e^{+j k L})
        data = data.astype(np.complex128)
        if location == 'h':
            data[n_cells - 1] *= np.exp(-1j * wrap_phase)
        else:
            data[n_cells] *= np.exp(1j * wrap_phase)
    if location == 'e' and not periodic:
        # the kernels read the missing lo face of cell 0 as 0 (ez PMC / hz PEC, like the never-updated hi face), so
        # dx_e W dx_h = -W_e dx_h^T W_h^-1 W dx_h: the FDFD operator is complex symmetric up to a diagonal row scaling
        row_index, col_index = np.append(row_index, 0).astype(np.int32), np.append(col_index, 0).astype(np.int32)
        data = np.append(data, weights[0])
    if sparse:
        return _sparse_1d(data, row_index, col_index, n_cells, xp)
    dense = np.zeros(n_cells * n_cells, dtype=data.dtype)   # flat: one periodic cell repeats (0, 0)
    scatter_add(dense, row_index.astype(np.int64) * n_cells + col_index, data)
    return xp.asarray(dense.reshape(n_cells, n_cells))


@dataclass(frozen=True, eq=False)
class YeeOperators2D:
    """2D Yee derivatives (nx*ny, nx*ny) on the flat index i*ny + j: dx_e / dy_e act on hi-face samples and land on cell
    centres, dx_h / dy_h act on centre samples (E_z, H_z) and land on hi faces; omega None = real kappa stretch."""
    nx: int
    ny: int
    omega: float | None
    dx_e: object
    dx_h: object
    dy_e: object
    dy_h: object


def axis_stretch(profile, omega):
    """(stretch at cell centres, stretch at hi faces) of one axis: kappa (omega None) or pml_stretch at omega."""
    if omega is None:
        return profile.kappa_e, profile.kappa_h
    return (pml_stretch(profile.sigma_e, profile.kappa_e, profile.alpha_e, omega),
            pml_stretch(profile.sigma_h, profile.kappa_h, profile.alpha_h, omega))


def _kron_identity(matrix_1d, identity_size, identity_first, xp, sparse):
    """kron(I, D) when identity_first else kron(D, I), in the backend and dtype of the 1D matrix D."""
    if sparse:
        sparse_module = _sparse_module(xp)
        identity = sparse_module.identity(identity_size, dtype=matrix_1d.dtype, format='csr')
        factors = (identity, matrix_1d) if identity_first else (matrix_1d, identity)
        return sparse_module.kron(*factors, format='csr')
    identity = xp.eye(identity_size, dtype=matrix_1d.dtype)
    factors = (identity, matrix_1d) if identity_first else (matrix_1d, identity)
    return xp.kron(*factors)


def check_zero_bloch(boundary_config, label):
    """NotImplementedError for a Bloch face with k != 0 (EME: k = 0 periodic only)."""
    if boundary_config.has_bloch_phase:
        raise NotImplementedError(f"{label}: Bloch k != 0 is not supported (bloch_kx = {boundary_config.bloch_kx}, "
                                  f"bloch_ky = {boundary_config.bloch_ky}); use k = 0 (periodic)")


def bloch_wrap_phases(cell_widths, boundary_config):
    """(k_x L_x, k_y L_y) [rad] of the Bloch axes (0 elsewhere), L = the sum of the (dx_cells, dy_cells) widths [m]."""
    dx_cells, dy_cells = cell_widths
    return boundary_config.bloch_phase_angles(float(np.sum(dx_cells)), float(np.sum(dy_cells)))


def axis_difference_weights(cell_widths, boundary_config, pml_dx, axis, omega=None):
    """Host complex128 (w_e, w_h) = inverse spacing / stretch of axis 'x' | 'y', the entries difference_matrix_1d gives
    the 'e' (cell centres) and 'h' (hi faces) differences of yee_operators at omega (the FDFD TFSF incident line)."""
    spacings = yee_inverse_spacings(*cell_widths)
    inverse_e, inverse_h = ((spacings.inv_dx_e, spacings.inv_dx_h) if axis == 'x'
                            else (spacings.inv_dy_e, spacings.inv_dy_h))
    stretch_e, stretch_h = axis_stretch(cpml_axis_profiles(boundary_config, inverse_e.size, axis, pml_dx), omega)
    return (np.asarray(inverse_e / stretch_e, dtype=np.complex128),
            np.asarray(inverse_h / stretch_h, dtype=np.complex128))


def stretched_radii(dx_cells, stretch_e, radius_min):
    """Host (r~ at the nx + 1 x faces, r~ at the nx centres) of a polar x axis starting at radius_min [m]: running sums
    of the widths times the centre-row stretch (complex in a CPML at omega, so r~ enters every metric factor)."""
    widths = np.asarray(dx_cells, dtype=np.float64) * np.asarray(stretch_e)
    faces = float(radius_min) + np.concatenate((np.zeros(1, dtype=widths.dtype), np.cumsum(widths)))
    return faces, faces[:-1] + 0.5 * widths


def stretched_cell_areas(cell_widths, boundary_config, pml_dx, omega, polar_radius_min=None):
    """Host complex128 flat (nx*ny,) dx s_x dy s_y of the cells (polar: times r~_c): D with D A complex symmetric for a
    Helmholtz operator on yee_operators at omega without a Bloch phase (each axis term is -W_e G^T W W_h G)."""
    dx_cells, dy_cells = (np.asarray(widths, dtype=np.float64) for widths in cell_widths)
    stretch_x_e, _ = axis_stretch(cpml_axis_profiles(boundary_config, dx_cells.size, 'x', pml_dx), omega)
    stretch_y_e, _ = axis_stretch(cpml_axis_profiles(boundary_config, dy_cells.size, 'y', pml_dx), omega)
    along_x = dx_cells * stretch_x_e
    if polar_radius_min is not None:   # dx_e / dy_e / dy_h rows carry 1 / r~_c
        along_x = along_x * stretched_radii(dx_cells, stretch_x_e, polar_radius_min)[1]
    return np.outer(along_x, dy_cells * stretch_y_e).astype(np.complex128).ravel()


def _scaled(matrix, row_scale, column_scale, xp, sparse):
    """diag(row_scale) matrix diag(column_scale) (column_scale None = identity) of flat host scales."""
    dtype = np.result_type(matrix.dtype, row_scale.dtype,
                           row_scale.dtype if column_scale is None else column_scale.dtype)
    if not sparse:
        scaled = matrix.astype(dtype) * xp.asarray(row_scale)[:, None]
        return scaled if column_scale is None else scaled * xp.asarray(column_scale)[None, :]
    scaled = matrix.tocsr().astype(dtype)   # a copy: the radii are never 0, so no entry drops out
    scaled.data *= xp.asarray(row_scale, dtype=dtype)[_entry_rows(scaled, xp)]
    if column_scale is not None:
        scaled.data *= xp.asarray(column_scale, dtype=dtype)[scaled.indices]
    return scaled


def yee_operators(cell_widths, boundary_config, pml_dx, omega=None, xp=np, sparse=True, polar_radius_min=None):
    """YeeOperators2D of cell_widths = (dx_cells, dy_cells) [m] with the CPML profiles of boundary_config (pml_dx =
    grading cell size [m]) and its Bloch wrap phases; omega [rad/s] None -> real kappa stretch, > 0 -> pml_stretch.
    polar_radius_min [m]: x = r - polar_radius_min, y = phi [rad] (symmetry 2.16 / 2.18), physical derivatives below."""
    # Polar (integral-form Yee): dx_e -> (1 / r~_c) dx_e r~_f (flux through the arc faces r_f dphi over the sector area
    # r_c dr dphi), dy_e / dy_h -> (1 / r~_c) dy (arc lengths r_c dphi), dx_h unchanged; r~ = stretched_radii (the
    # complex r of a cylindrical PML on x_hi). Every consumer of the ops (operator, face fields) then sees d/dr and
    # (1 / r) d/dphi; the row scale keeps the operator complex symmetric up to diag(cell areas), as graded grids do.
    if omega is not None:
        omega = float(omega)
    if sparse and xp is not np:
        # cupy: assembled by scipy on the host and uploaded once per operator as canonical CSR (the cupyx coo -> csr
        # and kron chains cost ~50 ms of launches per call, 10 % of the FDFD profiles)
        host = yee_operators(cell_widths, boundary_config, pml_dx, omega, np, True, polar_radius_min)
        upload = _sparse_module(xp).csr_matrix
        return YeeOperators2D(nx=host.nx, ny=host.ny, omega=omega, dx_e=upload(host.dx_e), dx_h=upload(host.dx_h),
                              dy_e=upload(host.dy_e), dy_h=upload(host.dy_h))
    dx_cells, dy_cells = cell_widths
    d1x_e, d1x_h, d1y_e, d1y_h, stretch_x_e = _difference_matrices_1d(cell_widths, boundary_config, pml_dx, omega, xp,
                                                                      sparse)
    nx, ny = d1x_e.shape[0], d1y_e.shape[0]
    dx_e, dx_h = _kron_identity(d1x_e, ny, False, xp, sparse), _kron_identity(d1x_h, ny, False, xp, sparse)
    dy_e, dy_h = _kron_identity(d1y_e, nx, True, xp, sparse), _kron_identity(d1y_h, nx, True, xp, sparse)
    if polar_radius_min is not None:
        if boundary_config.periodic_x:
            raise ValueError('a polar grid has no periodic r axis')
        radius_faces, radius_centres = stretched_radii(dx_cells, stretch_x_e, polar_radius_min)
        inverse_centre_radii = np.repeat(1.0 / radius_centres, ny)   # flat i*ny + j: every cell row of column i
        dx_e = _scaled(dx_e, inverse_centre_radii, np.repeat(radius_faces[1:], ny), xp, sparse)
        dy_e = _scaled(dy_e, inverse_centre_radii, None, xp, sparse)
        dy_h = _scaled(dy_h, inverse_centre_radii, None, xp, sparse)
    return YeeOperators2D(nx=nx, ny=ny, omega=omega, dx_e=dx_e, dx_h=dx_h, dy_e=dy_e, dy_h=dy_h)


class EDifference:
    """Matrix-free dx_e / dy_e of yee_operators (hi-face samples -> cell centres) on the flat index i*ny + j, from O(nx +
    ny) coefficients instead of a full-grid CSR: along `axis` row k = diagonal[k] v[k] + lower[k] v[k-1] (row 0 of a
    periodic axis: + lower[0] v[n-1], the Bloch wrap in it), times other_scale along the other axis (polar dy_e: 1 /
    r~_c; None = 1). The entries are those of the CSR (yee_e_differences; polar dy_e applies its row scale after the
    sum: equal to rounding; checked by em_operators_consistency); `@` takes one flat (nx*ny,) vector and allocates its
    result, `.T` is the transpose. Anything else (a sparse product, .data) fails loudly: such readers take the
    assembled CSR of yee_operators / KeptYeeOperators.at."""

    def __init__(self, axis, grid_shape, diagonal, lower, periodic, other_scale=None, transposed=False):
        if axis not in (0, 1):
            raise ValueError(f'EDifference axis must be 0 (x) or 1 (y), got {axis!r}')
        self.axis = axis
        self.grid_shape = tuple(int(size) for size in grid_shape)
        n_unknowns = self.grid_shape[0] * self.grid_shape[1]
        self.shape = (n_unknowns, n_unknowns)
        if diagonal.shape != (self.grid_shape[axis],) or lower.shape != diagonal.shape:
            raise ValueError(f'EDifference coefficients need shape ({self.grid_shape[axis]},), got {diagonal.shape} / '
                             f'{lower.shape}')
        self.diagonal, self.lower = diagonal, lower
        self.periodic = bool(periodic)
        self.other_scale = other_scale
        self.transposed = bool(transposed)
        self.dtype = np.result_type(diagonal.dtype, lower.dtype,
                                    diagonal.dtype if other_scale is None else other_scale.dtype)

    @property
    def T(self):
        return EDifference(self.axis, self.grid_shape, self.diagonal, self.lower, self.periodic, self.other_scale,
                           not self.transposed)

    def _along(self, start, stop):
        """Index tuple of entries start:stop along the difference axis (all along the other)."""
        index = [slice(None), slice(None)]
        index[self.axis] = slice(start, stop)
        return tuple(index)

    def __matmul__(self, vector):
        if getattr(vector, 'ndim', None) != 1 or vector.shape[0] != self.shape[1]:
            raise TypeError(f'EDifference @ takes one flat ({self.shape[1]},) vector, got '
                            f'{type(vector).__name__} of shape {getattr(vector, "shape", None)}')
        axis, n_cells = self.axis, self.diagonal.size
        coefficient_shape, other_shape = [1, 1], [1, 1]
        coefficient_shape[axis], other_shape[1 - axis] = n_cells, self.grid_shape[1 - axis]
        diagonal, lower = self.diagonal.reshape(coefficient_shape), self.lower.reshape(coefficient_shape)
        other = None if self.other_scale is None else self.other_scale.reshape(other_shape)
        values = vector.reshape(self.grid_shape)
        if self.transposed and other is not None:   # (diag(rho) D)^T = D^T diag(rho)
            values = values * other
        result = values * diagonal
        head, tail = self._along(0, n_cells - 1), self._along(1, n_cells)
        first, last = self._along(0, 1), self._along(n_cells - 1, n_cells)
        if not self.transposed:
            result[tail] += lower[tail] * values[head]
            if self.periodic and n_cells > 1:
                result[first] += lower[first] * values[last]
        else:
            result[head] += lower[tail] * values[tail]
            if self.periodic and n_cells > 1:
                result[last] += lower[first] * values[first]
        if not self.transposed and other is not None:
            result *= other
        return result.ravel()


def _e_difference_coefficients(inverse_spacing, periodic, stretch, wrap_phase):
    """Host (diagonal, lower) of difference_matrix_1d(inverse_spacing, 'e', periodic, stretch, wrap_phase=...): the
    same arithmetic, entry for entry (lower[0] = the periodic wrap entry, 0 otherwise)."""
    weights = np.asarray(inverse_spacing, dtype=np.float64)
    if stretch is not None:
        stretch = np.asarray(stretch)
        weights = weights / stretch.astype(np.complex128 if np.iscomplexobj(stretch) else np.float64)
    n_cells = weights.size
    wrap_phase = float(wrap_phase)
    dtype = np.complex128 if wrap_phase != 0.0 else weights.dtype
    diagonal = weights.astype(dtype)
    lower = (-weights).astype(dtype)
    if not periodic:
        lower[0] = 0.0
    elif n_cells == 1:   # (0, 0) holds both entries (tocsr sums them)
        wrap = lower[0] * np.exp(1j * wrap_phase) if wrap_phase != 0.0 else lower[0]
        diagonal = diagonal + wrap
        lower[0] = 0.0
    elif wrap_phase != 0.0:
        lower[0] *= np.exp(1j * wrap_phase)
    return diagonal, lower


def yee_e_differences(cell_widths, boundary_config, pml_dx, omega=None, xp=np, polar_radius_min=None):
    """(dx_e, dy_e) EDifference of yee_operators(cell_widths, boundary_config, pml_dx, omega, xp,
    polar_radius_min=...) without its full-grid CSR: the systems' e differences between assemblies."""
    if omega is not None:
        omega = float(omega)
    spacings = yee_inverse_spacings(*cell_widths)
    nx, ny = spacings.inv_dx_e.size, spacings.inv_dy_e.size
    stretch_x_e, _ = axis_stretch(cpml_axis_profiles(boundary_config, nx, 'x', pml_dx), omega)
    stretch_y_e, _ = axis_stretch(cpml_axis_profiles(boundary_config, ny, 'y', pml_dx), omega)
    phase_x, phase_y = bloch_wrap_phases(cell_widths, boundary_config)
    x_diagonal, x_lower = _e_difference_coefficients(spacings.inv_dx_e, boundary_config.periodic_x, stretch_x_e,
                                                     phase_x)
    y_diagonal, y_lower = _e_difference_coefficients(spacings.inv_dy_e, boundary_config.periodic_y, stretch_y_e,
                                                     phase_y)
    other_scale = None
    if polar_radius_min is not None:   # yee_operators' _scaled: (entry x 1 / r~_c[row]) x r~_f[column + 1]
        if boundary_config.periodic_x:
            raise ValueError('a polar grid has no periodic r axis')
        radius_faces, radius_centres = stretched_radii(cell_widths[0], stretch_x_e, polar_radius_min)
        inverse_centre_radii = 1.0 / radius_centres
        column_radii = radius_faces[1:]
        dtype = np.result_type(x_diagonal.dtype, inverse_centre_radii.dtype, column_radii.dtype)
        x_diagonal = x_diagonal.astype(dtype) * inverse_centre_radii.astype(dtype) * column_radii.astype(dtype)
        x_lower = x_lower.astype(dtype) * inverse_centre_radii.astype(dtype)
        x_lower[1:] *= column_radii[:-1].astype(dtype)   # the lo neighbour's face; lower[0] = 0 (not periodic)
        other_scale = xp.asarray(inverse_centre_radii)
    return (EDifference(0, (nx, ny), xp.asarray(x_diagonal), xp.asarray(x_lower), boundary_config.periodic_x),
            EDifference(1, (nx, ny), xp.asarray(y_diagonal), xp.asarray(y_lower), boundary_config.periodic_y,
                        other_scale))


class _ParkedInt32:
    """int32 arrays (xp, or numpy built on the host) read only once per assembly: on the gpu parked in one pinned host
    buffer (the device copies dropped) and uploaded array by array per use; on the cpu kept as they are."""
    # Host-to-device copies of ~180 B per cell per assembly (Helmholtz term plan + Yee entry maps; ~20 ms per 1e6 cells
    # over PCIe) beside a factorisation of seconds, for ~180 B per cell less device memory in every other phase.
    # One device array per parked array, never one of the whole buffer: cupy never merges freed blocks of separate
    # chunks, so a single 16 MiB upload grew the pool beside 78 MiB of free 2-12 MiB blocks (directional coupler).

    def __init__(self, arrays, xp):
        arrays = tuple(arrays)
        for array in arrays:
            if array.dtype != np.int32 or array.ndim != 1:
                raise ValueError(f'_ParkedInt32 parks 1D int32 arrays, got {array.dtype} of shape {array.shape}')
        self.xp = xp
        self.sizes = tuple(int(array.size) for array in arrays)
        if xp is np:
            self._arrays, self._host = arrays, None
            return
        import cupyx
        self._arrays = None
        self._host = cupyx.empty_pinned((sum(self.sizes),), dtype=np.int32)
        start = 0
        for array, size in zip(arrays, self.sizes):
            target = self._host[start:start + size]
            if isinstance(array, np.ndarray):   # built on the host: no device round trip
                target[...] = array
            else:
                array.get(out=target)
            start += size

    @property
    def host_bytes(self) -> int:
        """Pinned host bytes (0 on the cpu backend)."""
        return 0 if self._host is None else int(self._host.nbytes)

    def upload(self):
        """The arrays on xp in their order (gpu: one fresh device copy each, so they fit freed pool blocks)."""
        if self._host is None:
            return self._arrays
        parts, start = [], 0
        for size in self.sizes:
            parts.append(self.xp.asarray(self._host[start:start + size]))
            start += size
        return tuple(parts)


def _difference_matrices_1d(cell_widths, boundary_config, pml_dx, omega, xp=np, sparse=True):
    """(d1x_e, d1x_h, d1y_e, d1y_h, stretch_x_e) of yee_operators: the four 1D Yee differences at omega (None = kappa)
    and the x centre stretch (polar radii)."""
    spacings = yee_inverse_spacings(*cell_widths)
    nx, ny = spacings.inv_dx_e.size, spacings.inv_dy_e.size
    stretch_x_e, stretch_x_h = axis_stretch(cpml_axis_profiles(boundary_config, nx, 'x', pml_dx), omega)
    stretch_y_e, stretch_y_h = axis_stretch(cpml_axis_profiles(boundary_config, ny, 'y', pml_dx), omega)
    periodic_x, periodic_y = boundary_config.periodic_x, boundary_config.periodic_y
    phase_x, phase_y = bloch_wrap_phases(cell_widths, boundary_config)
    return (difference_matrix_1d(spacings.inv_dx_e, 'e', periodic_x, stretch_x_e, xp, sparse, phase_x),
            difference_matrix_1d(spacings.inv_dx_h, 'h', periodic_x, stretch_x_h, xp, sparse, phase_x),
            difference_matrix_1d(spacings.inv_dy_e, 'e', periodic_y, stretch_y_e, xp, sparse, phase_y),
            difference_matrix_1d(spacings.inv_dy_h, 'h', periodic_y, stretch_y_h, xp, sparse, phase_y),
            stretch_x_e)


_E_PARTS = (0, 2)   # dx_e, dy_e in the KeptYeeOperators part order (dx_e, dx_h, dy_e, dy_h)


class KeptYeeOperators:
    """Cartesian yee_operators of one grid at any omega on kept kron patterns: per omega only the four host 1D
    differences are rebuilt and gathered into the kept 2D CSR (same pattern and values as yee_operators, no kron)."""
    # Kept per part (dx_e, dx_h, dy_e, dy_h): the 1D (indptr, indices) host pattern and the 2D indices / indptr,
    # shared by the ops of every omega (never modified in place: consumers copy); the int32 maps 2D entry -> 1D entry
    # (read by `at` only) in one _ParkedInt32 (gpu: pinned host, uploaded per call), as the term plan's terms. The e
    # parts' 2D indices / indptr join that park (their xp slots None): only an assembly reads the e CSR, the systems
    # keep EDifference (yee_e_differences), so on the gpu their 24 B per cell wait on the host; the h parts' stay on
    # xp (face curls, adjoint and the eps_xy couplings read dx_h / dy_h every solve).
    # Ops of the current parts are recognised by identity of the YeeOperators2D (_issued_ops), never of their index
    # arrays: scipy's csr constructor re-slices indices (prune), so `ops.dx_e.indices is kept` never holds on the host.

    def __init__(self, cell_widths, boundary_config, pml_dx, xp=np):
        self.cell_widths = tuple(cell_widths)   # as given: yee_operators' inverse spacings follow their dtype
        self.boundary_config = boundary_config
        self.pml_dx = float(pml_dx)
        self.xp = xp
        self.nx, self.ny = (len(widths) for widths in self.cell_widths)
        self._parts = None        # ((1D host pattern, xp 2D indices, xp 2D indptr) per part; e parts: None, None)
        self._entry_maps = None   # _ParkedInt32 of the four int32 entry maps + the e parts' 2D indices / indptr
        self._issued_ops = weakref.WeakSet()   # YeeOperators2D that `at` gathered on the current parts
        self._helmholtz_plan = None   # _HelmholtzPlan of the current parts (first helmholtz call)

    def at(self, omega):
        """YeeOperators2D at omega [rad/s] > 0 (the kept patterns rebuilt when a 1D pattern differs)."""
        omega = float(omega)
        differences = _difference_matrices_1d(self.cell_widths, self.boundary_config, self.pml_dx, omega)[:4]
        if self._parts is None or not all(np.array_equal(matrix.indptr, part[0][0])
                                          and np.array_equal(matrix.indices, part[0][1])
                                          for matrix, part in zip(differences, self._parts)):
            self._parts = self._entry_maps = self._helmholtz_plan = None   # free the old maps and term plan first
            self._issued_ops = weakref.WeakSet()       # ops of the old parts no longer match the plan
            parts = [self._kron_part(matrix, identity_first) for matrix, identity_first in
                     zip(differences, (False, False, True, True))]
            # read here only: parked (the entry maps, then the e parts' indices / indptr)
            self._entry_maps = _ParkedInt32([part[1] for part in parts]
                                            + [array for index in _E_PARTS for array in parts[index][2:]], self.xp)
            self._parts = tuple((pattern, None, None) if index in _E_PARTS
                                else (pattern, self.xp.asarray(indices), self.xp.asarray(indptr))
                                for index, (pattern, _, indices, indptr) in enumerate(parts))
            del parts
        n_unknowns = self.nx * self.ny
        csr_matrix = _sparse_module(self.xp).csr_matrix
        parked = self._entry_maps.upload()   # gpu: device copies; the e patterns live while the e CSR built on them do
        entry_maps, e_patterns = parked[:4], iter(parked[4:])
        patterns = [(next(e_patterns), next(e_patterns)) if index in _E_PARTS else part[1:]
                    for index, part in enumerate(self._parts)]
        matrices = [csr_matrix((self.xp.asarray(matrix.data)[entry_map], indices, indptr),
                               shape=(n_unknowns, n_unknowns))
                    for matrix, entry_map, (indices, indptr) in zip(differences, entry_maps, patterns)]
        del parked, entry_maps, e_patterns, patterns
        ops = YeeOperators2D(self.nx, self.ny, omega, *matrices)
        self._issued_ops.add(ops)
        return ops

    def helmholtz(self, ops, weight_hi_x_faces, weight_hi_y_faces, cell_term):
        """helmholtz_operator of ops from `at` on a kept term plan (one fixed pattern per grid, zero weights kept as
        explicit zeros, no sparse products); ops of another source or older parts: helmholtz_operator itself."""
        parts = self._parts
        if parts is None or ops not in self._issued_ops:
            return helmholtz_operator(ops, weight_hi_x_faces, weight_hi_y_faces, cell_term, xp=self.xp)
        if self._helmholtz_plan is None or self._helmholtz_plan.parts is not parts:
            self._helmholtz_plan = None   # free the old plan first
            self._helmholtz_plan = _HelmholtzPlan(ops, parts, self.xp)
        return self._helmholtz_plan.operator(ops, weight_hi_x_faces, weight_hi_y_faces, cell_term)

    def _kron_part(self, matrix_1d, identity_first):
        """(1D host pattern, host int32 entry map, host int32 indices, indptr) of kron(I, D) / kron(D, I): the kron of
        D's entry numbers + 1 (never 0, so no entry drops) gives the 2D pattern and which D entry each 2D entry
        copies."""
        import scipy.sparse
        numbered = scipy.sparse.csr_matrix((np.arange(1, matrix_1d.nnz + 1, dtype=np.float64), matrix_1d.indices,
                                            matrix_1d.indptr), shape=matrix_1d.shape)
        kron = _kron_identity(numbered, self.nx if identity_first else self.ny, identity_first, np, True)
        entry_map = (kron.data - 1.0).astype(np.int32)
        return ((matrix_1d.indptr.copy(), matrix_1d.indices.copy()), entry_map, kron.indices.astype(np.int32),
                kron.indptr.astype(np.int32))


def _product_terms(left, right, xp):
    """(rows, columns, left entries, faces, right entries) int32 of every term L_ij w_j R_jk of left diag(w) right
    (CSR of int32 indices), in left-entry (so row) order."""
    faces_of_left = left.indices
    counts = right.indptr[faces_of_left + 1] - right.indptr[faces_of_left]
    ends = xp.cumsum(counts, dtype=xp.int64)
    term_index = xp.arange(int(ends[-1]), dtype=xp.int64)
    left_entries = xp.searchsorted(ends, term_index, side='right')
    faces = faces_of_left[left_entries]
    right_entries = right.indptr[faces] + (term_index - ends[left_entries] + counts[left_entries])
    rows = _entry_rows(left, xp)[left_entries]
    return (rows.astype(xp.int32), right.indices[right_entries].astype(xp.int32, copy=False),
            left_entries.astype(xp.int32), faces.astype(xp.int32, copy=False), right_entries.astype(xp.int32))


class _HelmholtzPlan:
    """Fixed CSR pattern of dx_e W_x dx_h + dy_e W_y dy_h + diag(c) on kept Yee patterns: every product term (left
    entry, face, right entry) and the output entry it sums into, built once on the xp backend."""
    # Terms in one flat buffer [x terms, y terms, cell terms]; sorted stably by (row, column), an output entry's terms
    # keep that order: level 0 gathers each entry's first term, level r adds its r-th (unique entries per level:
    # deterministic, no atomics). Kept int32: 3 per term (4 + 4 per cell) + 2 per term after the first, parked
    # (_ParkedInt32: pinned host on the gpu, uploaded per `operator` call), and the pattern (indices + indptr) on xp:
    # every operator of the plan shares it.

    def __init__(self, ops, parts, xp):
        self.parts = parts   # the KeptYeeOperators parts it was built on
        self.xp = xp
        self.n_unknowns = n_unknowns = ops.nx * ops.ny
        x_rows, x_columns, *x_terms = _product_terms(ops.dx_e, ops.dx_h, xp)
        y_rows, y_columns, *y_terms = _product_terms(ops.dy_e, ops.dy_h, xp)
        self.n_x_terms, self.n_y_terms = int(x_rows.size), int(y_rows.size)
        cells = xp.arange(n_unknowns, dtype=xp.int32)
        rows, columns = xp.concatenate((x_rows, y_rows, cells)), xp.concatenate((x_columns, y_columns, cells))
        del x_rows, x_columns, y_rows, y_columns
        order = xp.argsort(columns, kind='stable')   # LSD on int32 keys: by column, then stably by row
        order = order[xp.argsort(rows[order], kind='stable')]
        sorted_rows, sorted_columns = rows[order], columns[order]
        del rows, columns
        first = xp.ones(order.size, dtype=xp.bool_)
        first[1:] = (sorted_rows[1:] != sorted_rows[:-1]) | (sorted_columns[1:] != sorted_columns[:-1])
        entry_of_term = xp.cumsum(first, dtype=xp.int32) - 1   # output entry of each sorted term
        self.indices = sorted_columns[first]
        self.indptr = xp.searchsorted(sorted_rows[first], xp.arange(n_unknowns + 1, dtype=xp.int32)).astype(xp.int32)
        del sorted_rows, sorted_columns
        rank = xp.arange(order.size, dtype=xp.int32) - xp.flatnonzero(first).astype(xp.int32)[entry_of_term]
        first_terms = order[first].astype(xp.int32)
        levels = []   # (output entries, terms) of the 2nd, 3rd, ... term of the entries that have one
        at_level = None
        for level in range(1, int(rank.max()) + 1):
            at_level = rank == level
            levels.append((entry_of_term[at_level], order[at_level].astype(xp.int32)))
        del rank, order, first, entry_of_term, at_level
        self.n_levels = len(levels)
        # [x left entries, faces, right entries, the same of y, first terms, (level entries, level terms) per level]
        self._terms = _ParkedInt32((*x_terms, *y_terms, first_terms,
                                    *(array for pair in levels for array in pair)), xp)
        del x_terms, y_terms, first_terms, levels, cells
        if xp is not np:
            # once per grid: the sort's freed blocks (separate chunks, never merged by cupy) go back to the device, so
            # the first operator's term buffer and uploads (larger than any of them) reuse the memory, not grow the pool
            from ...core.gpu_memory import release_cached_blocks
            release_cached_blocks()

    def operator(self, ops, weight_hi_x_faces, weight_hi_y_faces, cell_term):
        """CSR (scipy / cupyx) of helmholtz_operator's sum at these ops and weights, canonical on the kept pattern."""
        xp = self.xp
        n_unknowns = self.n_unknowns
        weight_x = _flat_values(weight_hi_x_faces, n_unknowns, xp, 'helmholtz_operator weight_hi_x_faces')
        weight_y = _flat_values(weight_hi_y_faces, n_unknowns, xp, 'helmholtz_operator weight_hi_y_faces')
        cell_term = _flat_values(cell_term, n_unknowns, xp, 'helmholtz_operator cell_term')
        dtype = np.result_type(ops.dx_e.dtype, ops.dx_h.dtype, ops.dy_e.dtype, ops.dy_h.dtype, weight_x.dtype,
                               weight_y.dtype, cell_term.dtype)
        parked = self._terms.upload()   # gpu: host-to-device copies of the plan's terms, freed on return
        x_terms, y_terms, first_terms = parked[0:3], parked[3:6], parked[6]
        levels = [(parked[7 + 2 * level], parked[8 + 2 * level]) for level in range(self.n_levels)]
        del parked
        n_product_terms = self.n_x_terms + self.n_y_terms
        terms = xp.empty(n_product_terms + n_unknowns, dtype=dtype)
        start = 0
        for left, right, weight, (left_entries, faces, right_entries) in (
                (ops.dx_e, ops.dx_h, weight_x, x_terms), (ops.dy_e, ops.dy_h, weight_y, y_terms)):
            part = terms[start:start + left_entries.size]   # (L_ij w_j) R_jk: helmholtz_operator's product order
            xp.take(left.data.astype(dtype, copy=False), left_entries, out=part)
            part *= weight[faces]
            part *= right.data[right_entries]
            start += left_entries.size
        terms[n_product_terms:] = cell_term
        data = terms[first_terms]
        for entries, level_terms in levels:
            data[entries] += terms[level_terms]
        del terms, x_terms, y_terms, first_terms, levels
        operator = _sparse_module(xp).csr_matrix((data, self.indices, self.indptr), shape=(n_unknowns, n_unknowns))
        operator.has_canonical_format = True
        return operator


def scalar_laplacian(ops):
    """dx_e dx_h + dy_e dy_h on cell-centre samples; uniform periodic eigenvalue of cos(kx x + a) cos(ky y + b):
    -(2/dx^2)(1 - cos kx dx) - (2/dy^2)(1 - cos ky dy)."""
    return ops.dx_e @ ops.dx_h + ops.dy_e @ ops.dy_h


def _sparse_1d(data, row_index, col_index, n_cells, xp):
    """(n, n) CSR of COO entries (host numpy inputs) in the backend of xp."""
    if xp is not np:
        data, row_index, col_index = xp.asarray(data), xp.asarray(row_index), xp.asarray(col_index)
    return _sparse_module(xp).coo_matrix((data, (row_index, col_index)), shape=(n_cells, n_cells),
                                         dtype=data.dtype).tocsr()


def _centre_mean_matrix_1d(n_cells, periodic, wrap_factor, xp):
    """(n, n) hi faces -> centres: cell k = (face k + face k-1) / 2; cell 0 reads the wrapped last face times wrap_factor
    (periodic) or a missing lo face 0 (the grid-edge wall, as difference_matrix_1d 'e')."""
    rows = np.arange(n_cells, dtype=np.int32)
    lower_rows = rows if periodic else rows[1:]
    row_index = np.concatenate((rows, lower_rows)).astype(np.int32)
    col_index = np.concatenate((rows, (lower_rows - 1) % n_cells)).astype(np.int32)
    data = np.full(row_index.size, 0.5, dtype=np.complex128)
    if periodic:
        data[n_cells] *= wrap_factor   # row 0's lower face, one period below
    return _sparse_1d(data, row_index, col_index, n_cells, xp)


def _face_mean_matrix_1d(widths, periodic, wrap_factor, xp):
    """(n, n) centres -> hi faces: face k = (w_k c_k + w_(k+1) c_(k+1)) / (w_k + w_(k+1)) (the yee_grid.face_average
    weights); the last face takes cell 0 / wrap_factor (periodic) or nothing (non-periodic: never an active face)."""
    widths = np.asarray(widths, dtype=np.float64)
    n_cells = widths.size
    rows = np.arange(n_cells if periodic else n_cells - 1, dtype=np.int32)
    upper = ((rows + 1) % n_cells).astype(np.int32)
    total = widths[rows] + widths[upper]
    row_index = np.concatenate((rows, rows)).astype(np.int32)
    col_index = np.concatenate((rows, upper)).astype(np.int32)
    data = np.concatenate((widths[rows] / total, widths[upper] / total)).astype(np.complex128)
    if periodic:
        data[2 * rows.size - 1] /= wrap_factor   # the last face's upper cell, one period above
    return _sparse_1d(data, row_index, col_index, n_cells, xp)


def off_diagonal_mean_maps(cell_widths, periodic, wrap_factors, xp=np):
    """(centre_x, centre_y, face_x, face_y) CSR complex128 on the flat index: hi faces -> centres and centres -> hi
    faces along x / y, the factors of off_diagonal_face_couplings (the adjoint contracts them per cell)."""
    dx_cells, dy_cells = cell_widths
    nx, ny = len(dx_cells), len(dy_cells)
    periodic_x, periodic_y = periodic
    return (_kron_identity(_centre_mean_matrix_1d(nx, periodic_x, wrap_factors[0], xp), ny, False, xp, True),
            _kron_identity(_centre_mean_matrix_1d(ny, periodic_y, wrap_factors[1], xp), nx, True, xp, True),
            _kron_identity(_face_mean_matrix_1d(dx_cells, periodic_x, wrap_factors[0], xp), ny, False, xp, True),
            _kron_identity(_face_mean_matrix_1d(dy_cells, periodic_y, wrap_factors[1], xp), nx, True, xp, True))


def active_coupling_faces(weight_hi_x_faces, weight_hi_y_faces, periodic_x, periodic_y):
    """(hi-x, hi-y) bool (nx, ny) faces the eps_xy couplings keep: non-zero face weight (not PEC / even wall) and, on a
    non-periodic axis, not the never-updated last face."""
    active_hi_x_faces, active_hi_y_faces = weight_hi_x_faces != 0, weight_hi_y_faces != 0
    if not periodic_x:
        active_hi_x_faces[-1, :] = False
    if not periodic_y:
        active_hi_y_faces[:, -1] = False
    return active_hi_x_faces, active_hi_y_faces


def off_diagonal_face_couplings(cell_widths, periodic, wrap_factors, eta_xy, active_hi_x_faces, active_hi_y_faces,
                                xp=np, eta_yx=None):
    """(hi-x -> hi-y faces: E_x from D_y through eta_xy, hi-y -> hi-x faces: E_y from D_x through eta_yx) CSR
    complex128 of the cell off-diagonal inverse permittivities (nx, ny; eta_yx None = eta_xy, a symmetric tensor), each
    face mean . diag(eta) . centre mean, inactive faces dropped."""
    # face mean = W_f^-1 (centre mean)^T W_c (cell areas W_c, dual face areas W_f; Bloch: the conjugate transpose), so
    # W_f X is the (Hermitian) transpose of the other map's when eta_yx = eta_xy: the H_z operator keeps its symmetric
    # structure. A gyrotropic eta_yx != eta_xy breaks it (non-reciprocal); with eta_yx = conj(eta_xy) (a lossless
    # Hermitian eps) W_f X_xy = (W_f X_yx)^H, so the discrete Poynting balance stays exact.
    n_unknowns = len(cell_widths[0]) * len(cell_widths[1])
    centre_x, centre_y, face_x, face_y = off_diagonal_mean_maps(cell_widths, periodic, wrap_factors, xp)
    eta = _flat_values(eta_xy, n_unknowns, xp, 'off-diagonal eta_xy', np.complex128)
    eta_other = eta if eta_yx is None else _flat_values(eta_yx, n_unknowns, xp, 'off-diagonal eta_yx', np.complex128)
    active_x = _flat_values(active_hi_x_faces, n_unknowns, xp, 'active hi-x faces', np.bool_)
    active_y = _flat_values(active_hi_y_faces, n_unknowns, xp, 'active hi-y faces', np.bool_)

    def coupling(face_mean, active_rows, cell_eta, centre_mean, active_columns):
        """diag(active_rows) face_mean diag(cell_eta) centre_mean diag(active_columns): one sparse product."""
        active_face_mean = _kept_entries(face_mean, active_rows[_entry_rows(face_mean, xp)], xp)
        product = (_column_scaled(active_face_mean, cell_eta, xp) @ centre_mean).tocsr()
        return _kept_entries(product, active_columns[product.indices], xp)

    return (coupling(face_y, active_y, eta, centre_x, active_x),
            coupling(face_x, active_x, eta_other, centre_y, active_y))


def _flat_values(values, n_unknowns, xp, label, dtype=None):
    """Flat (n,) xp array (in `dtype` when given) of an (nx, ny) or flat array on the i*ny + j index; ValueError on a
    wrong size."""
    values = xp.asarray(values)
    if values.size != n_unknowns:
        raise ValueError(f"{label} needs nx*ny = {n_unknowns} values ((nx, ny) or flat on i*ny + j), got shape "
                         f"{tuple(values.shape)}")
    return values.ravel() if dtype is None else values.astype(dtype, copy=False).ravel()


def _diagonal_matrix(values, n_unknowns, dtype, xp, label):
    """CSR diag(values) in `dtype` of an (nx, ny) or flat array on the i*ny + j index; ValueError on a wrong size."""
    values = _flat_values(values, n_unknowns, xp, label)
    return _sparse_module(xp).diags(values, 0, shape=(n_unknowns, n_unknowns), format='csr', dtype=dtype)


def _entry_rows(matrix, xp):
    """Row of every stored entry of a CSR matrix, in stored order."""
    return xp.searchsorted(matrix.indptr[1:], xp.arange(matrix.nnz, dtype=matrix.indptr.dtype), side='right')


def _kept_entries(matrix, keep_entries, xp):
    """New CSR of the stored entries of `matrix` where keep_entries (bool, one per entry) holds: a structural 0 / 1
    diagonal product without a sparse product or eliminate_zeros."""
    index_dtype = matrix.indptr.dtype
    kept_before = xp.concatenate((xp.zeros(1, dtype=index_dtype), xp.cumsum(keep_entries, dtype=index_dtype)))
    return _sparse_module(xp).csr_matrix(
        (matrix.data[keep_entries], matrix.indices[keep_entries], kept_before[matrix.indptr]), shape=matrix.shape)


def _column_scaled(matrix, column_scale, xp):
    """New CSR of matrix diag(column_scale) (CSR matrix, flat scale of its dtype); entries of 0 scale drop out, as in
    the product with a sparse diagonal."""
    entry_scale = column_scale[matrix.indices]
    nonzero = entry_scale != 0
    scaled = _kept_entries(matrix, nonzero, xp)
    scaled.data *= entry_scale[nonzero]
    return scaled


def _as_dtype(matrix, dtype):
    """The sparse matrix itself when it already has `dtype`, else a cast copy (cupyx products want equal dtypes)."""
    return matrix if matrix.dtype == dtype else matrix.astype(dtype)


def helmholtz_operator(ops, weight_hi_x_faces, weight_hi_y_faces, cell_term, xp=np):
    """dx_e diag(w_x) dx_h + dy_e diag(w_y) dy_h + diag(cell_term) as CSR (scipy / cupyx by xp); w_x on the hi-x
    faces, w_y on the hi-y faces, cell_term at the centres, each (nx, ny) or flat on the i*ny + j index."""
    if not _sparse_module(xp).issparse(ops.dx_e):
        raise TypeError("helmholtz_operator needs sparse YeeOperators2D of the same xp (yee_operators(..., "
                        "sparse=True))")
    n_unknowns = ops.nx * ops.ny
    weight_hi_x_faces, weight_hi_y_faces, cell_term = (xp.asarray(values) for values in
                                                       (weight_hi_x_faces, weight_hi_y_faces, cell_term))
    dtype = np.result_type(ops.dx_e.dtype, ops.dx_h.dtype, ops.dy_e.dtype, ops.dy_h.dtype, weight_hi_x_faces.dtype,
                           weight_hi_y_faces.dtype, cell_term.dtype)
    dx_e, dx_h, dy_e, dy_h = (_as_dtype(matrix, dtype) for matrix in (ops.dx_e, ops.dx_h, ops.dy_e, ops.dy_h))
    weight_x = _flat_values(weight_hi_x_faces, n_unknowns, xp, 'helmholtz_operator weight_hi_x_faces', dtype)
    weight_y = _flat_values(weight_hi_y_faces, n_unknowns, xp, 'helmholtz_operator weight_hi_y_faces', dtype)
    operator = _column_scaled(dx_e.tocsr(), weight_x, xp) @ dx_h   # (dx_e W_x) dx_h: the old product order
    operator = operator + _column_scaled(dy_e.tocsr(), weight_y, xp) @ dy_h
    return (operator + _diagonal_matrix(cell_term, n_unknowns, dtype, xp, 'helmholtz_operator cell_term')).tocsr()


def pin_cells(operator, pinned, xp=np):
    """D A D + (I - D) with D = diag(1 - pinned) (pinned bool (nx, ny) or flat): pinned unknowns decouple, row 1."""
    pinned = xp.asarray(pinned)
    if pinned.dtype != np.bool_:
        raise TypeError(f"pin_cells needs a bool mask of the pinned unknowns, got dtype {pinned.dtype}")
    n_unknowns = operator.shape[0]
    keep = ~_flat_values(pinned, n_unknowns, xp, 'pin_cells pinned')
    operator = operator.tocsr()
    kept = _kept_entries(operator, keep[_entry_rows(operator, xp)] & keep[operator.indices], xp)
    return (kept + _diagonal_matrix(pinned, n_unknowns, operator.dtype, xp, 'pin_cells pinned')).tocsr()


def pin_image_cells(operator, pinned, image_signs, xp=np):
    """pin_cells of A + diag(A s): a pinned cell p = s_p u_n of its only unpinned operator neighbour n is folded into
    n's diagonal (s = 0 Dirichlet, +-1 even / odd image; s must be 0 on unpinned cells)."""
    image_signs = xp.asarray(image_signs).ravel().astype(operator.dtype)
    n_unknowns = operator.shape[0]
    folded = _diagonal_matrix(operator @ image_signs, n_unknowns, operator.dtype, xp, 'pin_image_cells image_signs')
    return pin_cells((operator + folded).tocsr(), pinned, xp)


def operator_reach_rows(cells, grid_shape, periodic):
    """Host int64 sorted unique flat indices i*ny + j of the cells within one cell (Chebyshev) of the host flat `cells`,
    wrapped on the periodic (x, y) axes, clipped on the others: every row where A v can be non-zero for a v supported
    on `cells`. Every FDFD operator reaches that far only (5 points, 9 with the eps_xy / gyration couplings;
    pin_image_cells adds diagonals and drops entries; Bloch / periodic wraps are the wrapped neighbours), checked by
    em_operators_consistency; a wider stencil must widen this."""
    nx, ny = (int(size) for size in grid_shape)
    i_cells, j_cells = np.divmod(np.asarray(cells, dtype=np.int64).ravel(), ny)
    rows = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            i_rows, j_rows = i_cells + di, j_cells + dj
            inside = np.ones(i_rows.shape, dtype=bool)
            if periodic[0]:
                i_rows %= nx
            else:
                inside &= (i_rows >= 0) & (i_rows < nx)
            if periodic[1]:
                j_rows %= ny
            else:
                inside &= (j_rows >= 0) & (j_rows < ny)
            rows.append((i_rows * ny + j_rows)[inside])
    return np.unique(np.concatenate(rows))


def csr_row_entries(operator, rows):
    """(columns, values) (n_rows, width) of the stored entries of CSR (scipy / cupyx) rows `rows` (int64 of the
    operator's backend), width = the longest of them, padding value 0 at column 0: a row-sized gather instead of a
    full-grid product (one host sync for the width)."""
    xp = array_module_of(operator.indptr)
    starts = operator.indptr[rows].astype(xp.int64)
    counts = operator.indptr[rows + 1].astype(xp.int64) - starts
    width = int(counts.max()) if rows.size else 0
    rank = xp.arange(width, dtype=xp.int64)
    stored = rank[None, :] < counts[:, None]
    entries = xp.where(stored, starts[:, None] + rank[None, :], 0)
    return operator.indices[entries], xp.where(stored, operator.data[entries], 0)
