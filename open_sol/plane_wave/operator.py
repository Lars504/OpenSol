"""Matrix-free Hermitian operator of the plane-wave band solver: curl (1/eps) curl on the transverse plane waves of one
Bloch vector (batched FFTs on numpy or cupy), its diagonal preconditioner, start vectors and memory. Imports the
backend: `crystal` loads this module inside functions."""
# Waves. Package convention exp(+j omega t), Bloch phase step exp(-j k . R), so with q = k + G
#     H(r) = sum_G h_G exp(-j q . r),    curl H = sum_G -j (q x h_G) exp(-j q . r),    curl E = -j omega mu0 H.
# At the cell centres r_c = sum_a (i_a / N_a) a_a (from the centre of cell 0) and G = sum_a m_a b_a the phase is
# exp(-2 pi j sum_a m_a i_a / N_a): values from coefficients are the FORWARD FFT without a factor, coefficients from
# values the inverse FFT with 1 / N (N cells). That 1 / N sits in the stored tensor, so both transforms are unscaled.
#
# Unknowns. div H = 0 means q . h_G = 0: h_G = x1 e1 + x2 e2 with e1, e2, u = q / |q| right-handed and orthonormal. This
# holds exactly, and the static gradients (lambda = 0) of a curl-curl operator on three components do not exist here.
# With u x e1 = e2 and u x e2 = -e1:
#     q x h = x1 t1 + x2 t2,    t1 = |q| e2,    t2 = -|q| e1    (`_projections`: t[0], t[1], real)
# and the operator is K = T^T A T: c = T x, values, A c per cell, coefficients d, y_p = t_p . d: -j (q x) twice gives
# -q x (A (q x h)), and -e_p . (q x d) = (q x e_p) . d = t_p . d. A real symmetric makes K Hermitian, A positive
# definite makes it positive; the basis is orthonormal, so the mass is the identity and K x = lambda x with
# lambda = (omega / c0)^2. A row of a block is (x1 of every G, x2 of every G), 2 N values, G in FFT order.
#
# Which plane waves. The Nyquist plane of an even axis (m = -N/2) stands for +N/2 as well, so its q is ambiguous:
# masked. At q = 0 (k a reciprocal vector) both amplitudes are constant fields with lambda = 0: masked too, and
# `crystal` puts the two zero bands in front.
#
# Shift. The eigensolver's residual is relative to the eigenvalue and lambda -> 0 for the first two bands at k -> 0, so
# it gets K + s, s = `shift` (a small part of the scale of the first zone); float32 rounding of the residual, about
# eps32 sqrt(lambda lambda_max) (the error of d is spread over all G, then multiplied by |q|), stays small against s.
# The preconditioner is the diagonal 1 / (mean(1/eps) |q|^2 + s), the inverse of K + s without the contrast: the number
# of iterations depends on the contrast, not on the grid.
#
# Speed. A launch takes a power of two of rows (one cuFFT plan each, kept): a block of 13 rows runs as 8 + 4 + 1 without
# idle transforms. Axes of one cell are not transformed.
import numpy as np

from ..core import gpu_memory, host_memory
from ..core.backend import cp, to_host
from ..core.kernels import twin
from ..core.memory_shortage import NotEnoughMemoryError, gpu_shortage, host_shortage
from ..solvers.block_eigen import block_bytes, block_size

GPU_LAUNCH_BYTES = 256 * 2 ** 20   # complex64 grid values of one batched launch: larger ones gain nothing, cost memory
CPU_LAUNCH_BYTES = 8 * 2 ** 20     # cpu: near the size of the last-level cache
FFT_WORK_AREAS = 2                 # cuFFT work areas, per launch buffer: plans of n, n / 2, ... rows (< 2 n in all)
THREADED_FFT_SIZE = 2 ** 15        # cpu: values of a launch from which scipy's threads pay
COARSE_WAVES = 40                  # plane waves of the dense start problem, at least (or 2 per start vector)


def _curl_host(x1, x2, a, b, c):
    np.multiply(x1, a, out=c)
    c += x2 * b


def _tensor_host(xx, yy, zz, xy, xz, yz, x, y, z):
    new_x = xx * x + xy * y + xz * z
    new_y = xy * x + yy * y + yz * z
    z[...] = xz * x + yz * y + zz * z
    x[...] = new_x
    y[...] = new_y


def _project_host(cx, cy, cz, ax, ay, az, bx, by, bz, x1, x2, shift, y1, y2):
    y1[...] = ax * cx + ay * cy + az * cz + shift * x1
    y2[...] = bx * cx + by * cy + bz * cz + shift * x2


# c = q x h of the amplitudes, broadcast (rows, 1, N) x (3, N) -> (rows, 3, N)
_CURL = twin('plane_wave.curl', cp.ElementwiseKernel(
    'T x1, T x2, R a, R b', 'T c', 'c = a * x1 + b * x2;', 'plane_wave_curl'), _curl_host)
# (x, y, z) <- A (x, y, z) per cell, in place
_TENSOR = twin('plane_wave.tensor', cp.ElementwiseKernel(
    'R xx, R yy, R zz, R xy, R xz, R yz', 'T x, T y, T z',
    'T new_x = xx * x + xy * y + xz * z; T new_y = xy * x + yy * y + yz * z; T new_z = xz * x + yz * y + zz * z;'
    ' x = new_x; y = new_y; z = new_z;', 'plane_wave_tensor'), _tensor_host)
# y_p = t_p . c + shift x_p
_PROJECT = twin('plane_wave.project', cp.ElementwiseKernel(
    'T cx, T cy, T cz, R ax, R ay, R az, R bx, R by, R bz, T x1, T x2, R shift', 'T y1, T y2',
    'y1 = ax * cx + ay * cy + az * cz + shift * x1; y2 = bx * cx + by * cy + bz * cz + shift * x2;',
    'plane_wave_project'), _project_host)


# --- memory -----------------------------------------------------------------------------------------------------------

def launch_rows(n_cells, rows, backend) -> int:
    """Rows of the largest launch: the power of two up to `rows` whose grid values stay below the launch bytes."""
    limit = GPU_LAUNCH_BYTES if backend == 'gpu' else CPU_LAUNCH_BYTES
    fitting = min(int(rows), max(1, limit // (3 * 8 * int(n_cells))))
    return 1 << (fitting.bit_length() - 1)


def memory_bytes(shape, n_bands, *, guard_vectors=0, precision='mixed', components=6, backend='gpu',
                 rows_per_launch=None) -> int:
    """Bytes of one `PhotonicCrystal.bands` call on the backend: the eigensolver's stores (block_eigen.block_bytes), the
    tables per precision (projections 6, tensor 1 / 3 / 6 `components`, preconditioner 1 reals per cell), the
    temporaries of a table build, the start vectors and the launch buffer with its FFT work areas (grid sizes with a
    prime factor above 7 need more). A 'mixed' solve that ends in float32 (tolerance
    above 1e-4) takes less: no float64 tables, launch buffer of half the size."""
    n_cells = int(np.prod(shape))
    rows = block_size(n_bands, guard_vectors)
    launch = launch_rows(n_cells, rows, backend) if rows_per_launch is None else int(rows_per_launch)
    stores = block_bytes(2 * n_cells, n_bands, guard_vectors, precision, complex_rows=True)
    tables = (6 + components + 1) * (12 if precision == 'mixed' else 8) * n_cells
    building = 16 * 8 * n_cells      # float64 q, u, e1, e2, |q| and their temporaries (`_basis`), masks
    start = n_bands * 2 * n_cells * 8
    buffers = launch * 3 * n_cells * 16 * (1 + FFT_WORK_AREAS)
    return int(stores + tables + building + start + buffers)


def _room_bytes(backend):
    """Bytes that new arrays can take now; None when the host does not tell."""
    if backend != 'gpu':
        return host_memory.available_bytes()
    room = gpu_memory.pool_room_bytes(release_cached=True)
    if room is None:   # no budget (a script): the free memory and the cached blocks of the pool
        room = (gpu_memory.device_info().free_bytes + gpu_memory.pool_reserved_bytes() - gpu_memory.pool_used_bytes())
    return room


def fitted_launch_rows(shape, n_bands, guard_vectors, precision, components, backend) -> int:
    """Rows per launch that fit into the free memory (halved down to 1); MemoryError when not even one row does."""
    launch = launch_rows(int(np.prod(shape)), block_size(n_bands, guard_vectors), backend)
    room = _room_bytes(backend)

    def needed():
        return memory_bytes(shape, n_bands, guard_vectors=guard_vectors, precision=precision, components=components,
                            backend=backend, rows_per_launch=launch)
    while room is not None and needed() > room:
        if launch == 1:
            place = 'GPU' if backend == 'gpu' else 'host'
            raise NotEnoughMemoryError(
                f"plane_wave: {n_bands} bands on a grid of {' x '.join(map(str, shape))} cells need about "
                f'{gpu_memory.format_bytes(needed())} of {place} memory, {gpu_memory.format_bytes(room)} are free: '
                'take a coarser grid, fewer bands or fewer guard_vectors'
                + (", or backend='cpu'" if backend == 'gpu' else ''),
                (gpu_shortage if backend == 'gpu' else host_shortage)(needed(), room))
        launch //= 2
    return launch


# --- transforms -------------------------------------------------------------------------------------------------------

class _Transforms:
    """Unscaled FFTs over the grid axes with more than one cell, batched over the rows and three components."""

    def __init__(self, shape, xp):
        self.xp = xp
        self.resolved = tuple(int(size) for size in shape if size > 1)
        self.axes = tuple(range(1, 1 + len(self.resolved)))
        self._plans = {}       # transforms per launch -> cuFFT plan of the current dtype
        self._dtype = None

    def _plan(self, block):
        from cupyx.scipy.fft import get_fft_plan
        if block.dtype != self._dtype:   # the work areas of the other precision go before new ones come
            self._plans.clear()
            self._dtype = block.dtype
        if len(block) not in self._plans:
            axes = 1 if len(self.axes) == 1 else self.axes
            self._plans[len(block)] = get_fft_plan(block, axes=axes)   # complex to complex in the block's precision
        return self._plans[len(block)]

    def run(self, values, forward):
        """Transform of (rows, 3, N) contiguous values, which are overwritten; the result (possibly `values` itself)."""
        if not self.resolved:
            return values
        block = values.reshape(-1, *self.resolved)
        norm = 'backward' if forward else 'forward'   # neither divides by N
        if self.xp is np:
            import scipy.fft
            transform = scipy.fft.fftn if forward else scipy.fft.ifftn
            block = transform(block, axes=self.axes, norm=norm, overwrite_x=True,
                              workers=-1 if block.size >= THREADED_FFT_SIZE else None)
        else:
            import cupyx.scipy.fft as device_fft
            plan = self._plan(block)
            if len(self.axes) == 1:
                transform = device_fft.fft if forward else device_fft.ifft
                block = transform(block, axis=1, norm=norm, overwrite_x=True, plan=plan)
            else:
                transform = device_fft.fftn if forward else device_fft.ifftn
                block = transform(block, axes=self.axes, norm=norm, overwrite_x=True, plan=plan)
        return block.reshape(values.shape)


# --- the operator -----------------------------------------------------------------------------------------------------

class PlaneWaveOperator:
    """K + shift at one Bloch vector (`set_k` before every use), in the dimensionless units of `crystal`: reciprocal
    (3, 3) rows b_a, tensor host (1 | 3 | 6, N) inverse eps (scalar, diagonal, [xx, yy, zz, xy, xz, yz]), xp numpy or
    cupy. `stiffness`, `mass` and `precondition` are the callbacks of BlockEigenSolver.lowest, `mask` its unknowns."""

    def __init__(self, reciprocal, shape, tensor, mean_inverse, shift, xp, rows_per_launch):
        self.xp = xp
        self.shape = tuple(int(size) for size in shape)
        self.n_cells = int(np.prod(self.shape))
        self.reciprocal = np.asarray(reciprocal, dtype=np.float64)
        self.mean_inverse, self.shift = float(mean_inverse), float(shift)
        self.rows_per_launch = int(rows_per_launch)
        self._host_tensor = tensor
        self._tensors = {}          # complex dtype -> device tensor / N
        self._projections = {}      # complex dtype -> (t (2, 3, N), preconditioner (N,)) of the current k
        self._transforms = _Transforms(self.shape, xp)
        self._scratch = None
        self._orders = [np.rint(np.fft.fftfreq(size, 1.0 / size)) for size in self.shape]   # m_a in FFT order
        free = np.ones(self.shape, dtype=bool)
        for axis, size in enumerate(self.shape):
            if size % 2 == 0:
                free[(slice(None),) * axis + (size // 2,)] = False
        self._resolved_waves = xp.asarray(free.ravel())
        self.k = None

    # --- Bloch vector ---

    def set_k(self, k) -> None:
        """Take the Bloch vector k (coordinates along b1, b2, b3): mask, zero_index (the flat index of k + G = 0, else
        None), n_free and smallest_squared (the least |k + G|^2 of the free waves)."""
        xp = self.xp
        self.k = np.asarray(k, dtype=np.float64)
        self._projections.clear()
        waves = self._resolved_waves
        self.zero_index = self._zero_wave()
        if self.zero_index is not None:
            waves = waves.copy()
            waves[self.zero_index] = False
        self._waves = waves
        self.mask = xp.concatenate((waves, waves))
        vectors = self._wave_vectors(self.k)
        self.squared = xp.where(waves, vectors[0] ** 2 + vectors[1] ** 2 + vectors[2] ** 2, np.inf)
        self.n_free = 2 * int(waves.sum())
        self.smallest_squared = float(self.squared.min())

    def _zero_wave(self):
        orders = -np.rint(self.k)
        if np.any(self.k != -orders) or any(abs(m) > (size - 1) // 2 for m, size in zip(orders, self.shape)):
            return None
        return int(np.ravel_multi_index([int(m) % size for m, size in zip(orders, self.shape)], self.shape))

    def _wave_vectors(self, k):
        """q = k + G, (3, N) float64."""
        xp = self.xp
        along = []
        for axis, orders in enumerate(self._orders):
            extent = [1, 1, 1]
            extent[axis] = -1
            along.append(xp.asarray(k[axis] + orders).reshape(extent))
        vectors = xp.empty((3, self.n_cells), dtype=np.float64)
        for i in range(3):
            b1, b2, b3 = (float(value) for value in self.reciprocal[:, i])
            vectors[i] = (b1 * along[0] + b2 * along[1] + b3 * along[2]).ravel()
        return vectors

    def basis(self, k):
        """(e1 (3, N), e2 (3, N), |q| (N,)) of any Bloch vector, float64: e1 x e2 = q / |q| (Duff et al. 2017, without a
        branch and exact near the poles); q = 0 takes x and y."""
        xp = self.xp
        q = self._wave_vectors(k)
        length = xp.sqrt(q[0] ** 2 + q[1] ** 2 + q[2] ** 2)
        q /= xp.where(length > 0.0, length, 1.0)
        ux, uy, uz = q
        sign = xp.where(uz >= 0.0, 1.0, -1.0)
        a = -1.0 / (sign + uz)
        b = ux * uy * a
        e1 = xp.stack((1.0 + sign * ux * ux * a, sign * b, -sign * ux))
        e2 = xp.stack((b, sign + uy * uy * a, -uy))
        return e1, e2, length

    def _projection(self, dtype):
        """(t (2, 3, N), preconditioner (N,)) of the current k in the real type of dtype; t is 0 on masked waves."""
        dtype = np.dtype(dtype)
        if dtype not in self._projections:
            real = np.finfo(dtype).dtype
            e1, e2, length = self.basis(self.k)
            preconditioner = (1.0 / (self.mean_inverse * length * length + self.shift)).astype(real)
            length *= self._waves
            t = self.xp.empty((2, 3, self.n_cells), dtype=real)
            t[0] = length * e2
            t[1] = -length * e1
            self._projections[dtype] = (t, preconditioner)
        return self._projections[dtype]

    def _tensor(self, dtype):
        dtype = np.dtype(dtype)
        if dtype not in self._tensors:
            self._tensors[dtype] = self.xp.asarray((self._host_tensor / self.n_cells).astype(np.finfo(dtype).dtype))
        return self._tensors[dtype]

    # --- products ---

    def _launches(self, rows):
        start = 0
        while start < rows:
            count = min(self.rows_per_launch, 1 << ((rows - start).bit_length() - 1))
            yield start, start + count
            start += count

    def _curl_values(self, amplitudes, t):
        """Cell values of T x, (rows, 3, N), of amplitudes (rows, 2, N); in the launch buffer, valid until the next
        call."""
        rows = len(amplitudes)
        if self._scratch is None or self._scratch.dtype != amplitudes.dtype:
            self._scratch = None   # the other precision is freed first
            self._scratch = self.xp.empty((self.rows_per_launch, 3, self.n_cells), dtype=amplitudes.dtype)
        values = self._scratch[:rows]
        _CURL(amplitudes[:, 0:1], amplitudes[:, 1:2], t[0], t[1], values)
        return self._transforms.run(values, forward=True)

    def stiffness(self, rows_in, rows_out) -> None:
        """rows_out = (K + shift) rows_in, (m, 2 N) complex rows."""
        dtype = rows_in.dtype
        t, _ = self._projection(dtype)
        tensor = self._tensor(dtype)
        shift = t.dtype.type(self.shift)
        source = rows_in.reshape(-1, 2, self.n_cells)
        target = rows_out.reshape(-1, 2, self.n_cells)
        for start, stop in self._launches(len(source)):
            part, result = source[start:stop], target[start:stop]
            values = self._curl_values(part, t)
            if len(tensor) == 6:
                # one input of the full shape: older cupy takes the loop shape of the inputs alone
                first = self.xp.broadcast_to(tensor[0], (len(part), self.n_cells))
                _TENSOR(first, *tensor[1:], values[:, 0], values[:, 1], values[:, 2])
            else:   # (1, N) or (3, N) times (rows, 3, N)
                self.xp.multiply(values, tensor, out=values)
            values = self._transforms.run(values, forward=False)
            _PROJECT(values[:, 0], values[:, 1], values[:, 2], *t[0], *t[1], part[:, 0], part[:, 1], shift,
                     result[:, 0], result[:, 1])

    @staticmethod
    def mass(rows_in, rows_out) -> None:
        rows_out[...] = rows_in

    def precondition(self, rows_in, rows_out) -> None:
        """rows_out = rows_in / (mean(1/eps) |k + G|^2 + shift)."""
        _, preconditioner = self._projection(rows_in.dtype)
        extent = (-1, 2, self.n_cells)
        self.xp.multiply(rows_in.reshape(extent), preconditioner, out=rows_out.reshape(extent))

    def curl_values(self, rows, factor):
        """factor x (T x at the cells), (m, 3, *shape) on the backend, of (m, 2 N) rows."""
        rows = self.xp.ascontiguousarray(rows)
        t, _ = self._projection(rows.dtype)
        source = rows.reshape(-1, 2, self.n_cells)
        values = self.xp.empty((len(source), 3, self.n_cells), dtype=rows.dtype)
        for start, stop in self._launches(len(source)):
            self.xp.multiply(self._curl_values(source[start:stop], t), rows.dtype.type(factor),
                             out=values[start:stop])
        return values.reshape(len(source), 3, *self.shape)

    # --- start vectors ---

    def carried(self, rows, k_from):
        """Vectors (m, 2 N) of the Bloch vector k_from as complex64 start rows of the current one: the same h_G (three
        components), its part perpendicular to the new q in the new basis."""
        xp, n = self.xp, self.n_cells
        old_1, old_2, _ = self.basis(np.asarray(k_from, dtype=np.float64))
        new_1, new_2, _ = self.basis(self.k)
        (turn_11, turn_12), (turn_21, turn_22) = [
            [(new[0] * old[0] + new[1] * old[1] + new[2] * old[2]).astype(np.float32) for old in (old_1, old_2)]
            for new in (new_1, new_2)]
        del old_1, old_2, new_1, new_2
        start = xp.empty((len(rows), 2 * n), dtype=np.complex64)
        for index, row in enumerate(rows):
            row = xp.asarray(row, dtype=np.complex64)
            start[index, :n] = turn_11 * row[:n] + turn_12 * row[n:]
            start[index, n:] = turn_21 * row[:n] + turn_22 * row[n:]
        return start

    def coarse_start(self, n_rows, dtype):
        """Host start rows (n_rows, 2 N): the lowest eigenvectors of K on its plane waves of least |k + G| alone, a
        dense block with the elements t_p,G . A(G - G') t_p',G' (A(G): the Fourier coefficients of the tensor)."""
        import scipy.fft
        import scipy.linalg
        squared = to_host(self.squared)
        n_waves = min(max(COARSE_WAVES, 2 * n_rows), self.n_free // 2)
        index = np.argpartition(squared, n_waves - 1)[:n_waves]
        t = to_host(self._projection(dtype)[0][:, :, self.xp.asarray(index)]).astype(np.float64)
        grid_index = np.stack(np.unravel_index(index, self.shape))
        difference = np.ravel_multi_index(
            tuple((grid_index[:, :, None] - grid_index[:, None, :]) % np.array(self.shape)[:, None, None]), self.shape)
        coefficients = [scipy.fft.ifftn(part.reshape(self.shape), workers=-1).ravel()[difference]
                        for part in self._host_tensor]
        if len(coefficients) == 6:
            xx, yy, zz, xy, xz, yz = coefficients
            blocks = ((0, 0, xx), (1, 1, yy), (2, 2, zz), (0, 1, xy), (1, 0, xy), (0, 2, xz), (2, 0, xz), (1, 2, yz),
                      (2, 1, yz))
        else:
            blocks = tuple((i, i, coefficients[i % len(coefficients)]) for i in range(3))
        matrix = np.zeros((2, n_waves, 2, n_waves), dtype=np.complex128)
        for i, j, block in blocks:
            matrix += t[:, i, :, None, None] * block[None, :, None, :] * t[None, None, :, j, :]
        _, vectors = scipy.linalg.eigh(matrix.reshape(2 * n_waves, 2 * n_waves), subset_by_index=(0, n_rows - 1))
        rows = np.zeros((n_rows, 2 * self.n_cells), dtype=np.complex64)
        rows[:, index] = vectors[:n_waves].T
        rows[:, self.n_cells + index] = vectors[n_waves:].T
        return rows
