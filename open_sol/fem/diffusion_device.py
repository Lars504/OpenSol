"""Device arrays and kernels of a transient step of the FEM diffusion systems without re-assembly (gpu backend, float64
vectors): DeviceDiffusionStep holds the field, the capacity and source products, the constant load and the lift of one
assembly and runs load -> reduced solve -> field -> padding dofs on the device; FieldGather evaluates the field at
points. FEMDiffusionSystemCommon.step_on_device binds and drives it and owns the host copies; its `solve` is the
reference form and serves everything _device_step_ready refuses."""
# Per step (launches): element density (elements) -> source product (int phi_i per element, a system dofs x mesh
# elements CSR) -> capacity product (system dofs x full-mesh dofs: it reads the full field) -> load (system dofs) ->
# reduced right-hand side (free dofs, solver dtype) -> the linear solve -> field (free dofs) -> padding dofs (gather,
# scatter). No host read and no allocation. The sums run in another order than the host's bincount and SpMV: results
# agree to round-off, not bit for bit. The CSR rows are summed in a fixed order, so a step is deterministic.
import functools

import numpy as np

from ..core.backend import cp, cupyx_sparse
from ..solvers.pcg import DeviceCsrProduct


@functools.cache
def _density_kernel():
    """Float64 sum of two element arrays."""
    return cp.ElementwiseKernel('float32 first, float32 second', 'float64 density',
                                'density = (double)first + (double)second;', 'open_sol_fem_step_density')


@functools.cache
def _load_kernel():
    return cp.ElementwiseKernel('float64 constant, float64 source, float64 capacity', 'float64 load',
                                'load = constant + source + capacity;', 'open_sol_fem_step_load')


@functools.cache
def _rhs_kernel():
    """load[free] - lift in the solver dtype."""
    return cp.ElementwiseKernel('raw float64 load, int32 free_dof, float64 lift', 'T rhs',
                                'rhs = (T)(load[free_dof] - lift);', 'open_sol_fem_step_rhs')


@functools.cache
def _scatter_kernel():
    """values[dof] = value (unique dofs)."""
    return cp.ElementwiseKernel('T value, int32 dof', 'raw float64 values', 'values[dof] = (double)value;',
                                'open_sol_fem_step_scatter')


@functools.cache
def _gather_kernel():
    """offset + sum_k weights[point, k] values[dofs[point, k]] per point (weight_stride 0: one weight row for all);
    first_dof: dofs[:, 0], which gives the launch its size."""
    return cp.ElementwiseKernel(
        'int32 first_dof, raw float64 values, raw int32 dofs, raw float64 weights, int32 local, int64 weight_stride, '
        'float64 offset', 'T out',
        '''
        const ptrdiff_t first = (ptrdiff_t)i * local;
        const ptrdiff_t weight = (ptrdiff_t)i * weight_stride;
        double sum = weights[weight] * values[first_dof];
        for (int k = 1; k < local; ++k)
            sum += weights[weight + k] * values[dofs[first + k]];
        out = (T)(offset + sum);
        ''', 'open_sol_fem_step_gather')


def load_operator(n_dofs, n_elements, elements, element_dofs, integrals):
    """Scipy CSR (n_dofs, n_elements) whose product with a per-element density is its load: integrals (m, n_local) = int
    phi_i of the mesh elements (m,) with dofs (m, n_local)."""
    from scipy.sparse import coo_matrix
    columns = np.repeat(np.asarray(elements, dtype=np.int64), element_dofs.shape[1])
    return coo_matrix((np.ravel(integrals), (np.ravel(element_dofs), columns)), shape=(n_dofs, n_elements)).tocsr()


def _device_product(matrix) -> DeviceCsrProduct:
    """Device product of a host scipy CSR (float64 values, int32 indices)."""
    if matrix.nnz > np.iinfo(np.int32).max:
        raise ValueError(f'the device step takes int32 CSR offsets, got {matrix.nnz} entries')
    return DeviceCsrProduct(cupyx_sparse.csr_matrix(matrix, dtype=cp.float64))


class FieldGather:
    """Field values at points: sums of weights (p, n_local) or one shared row (n_local,) over the points' full-mesh dofs
    (p, n_local); a call launches one kernel into the caller's (p,) device array."""

    def __init__(self, dofs, weights):
        dofs = np.ascontiguousarray(dofs, dtype=np.int32)
        weights = np.ascontiguousarray(weights, dtype=np.float64)
        shared = weights.ndim == 1
        if dofs.ndim != 2 or weights.shape != (dofs.shape[1:] if shared else dofs.shape):
            raise ValueError(f'gather weights of shape {weights.shape} do not fit dofs of shape {dofs.shape}')
        self.count, local = dofs.shape
        dofs = cp.asarray(dofs)
        self._first_dof = dofs[:, 0]
        self._dofs = dofs.ravel()   # a view
        self._weights = cp.asarray(weights).ravel()
        self._local = np.int32(local)
        self._weight_stride = np.int64(0 if shared else local)

    def __call__(self, values, offset, out) -> None:
        _gather_kernel()(self._first_dof, values, self._dofs, self._weights, self._local, self._weight_stride,
                         np.float64(offset), out)


class _SentVector:
    """Float64 device vector following a host one: send() moves only the entries that differ from the last sent copy
    (held or boundary values of t touch a few), the whole vector when more than half do."""

    def __init__(self, count):
        self.array = cp.zeros(count, dtype=cp.float64)
        self._sent = np.zeros(count)

    def send(self, host) -> None:
        changed = np.flatnonzero(host != self._sent)
        if not changed.size:
            return
        if 2 * changed.size > host.size:
            self.array.set(np.ascontiguousarray(host, dtype=np.float64))
        else:
            self.array[cp.asarray(changed)] = cp.asarray(host[changed])
        self._sent[changed] = host[changed]


class DeviceDiffusionStep:
    """The device side of one assembly (module header). capacity: scipy CSR (C / dt) on the system dofs; system_ids:
    their full-mesh ids; source: load_operator; free: system ids of the reduced unknowns, in their order; element_dofs
    (n_elements, n_local) and centroid_weights (n_local,): T at the centroids; padding: (full ids, dofs, weights) of
    the PML ring / shell dofs or None; dtype: the linear solver's."""

    def __init__(self, *, capacity, system_ids, source, free, element_dofs, centroid_weights, padding, n_values, dtype):
        from scipy.sparse import csr_matrix
        n_system = capacity.shape[0]
        system_ids = np.asarray(system_ids, dtype=np.int64)
        capacity = csr_matrix((capacity.data, system_ids[capacity.indices], capacity.indptr),
                              shape=(n_system, n_values))   # columns: full-mesh dofs (unsorted, as the product allows)
        self.values = cp.empty(n_values, dtype=cp.float64)
        self._capacity = _device_product(capacity)
        self._source = _device_product(source)
        self._density = cp.empty(source.shape[1], dtype=cp.float64)
        self._constant = _SentVector(n_system)
        self._lift = _SentVector(len(free))
        self._load = cp.empty(n_system, dtype=cp.float64)
        self._rhs = cp.empty(len(free), dtype=dtype)
        self._free = cp.asarray(np.asarray(free, dtype=np.int32))
        self._free_ids = cp.asarray(system_ids[free].astype(np.int32))
        self._centroids = FieldGather(element_dofs, centroid_weights)
        self._padding_ids = self._padding = self._padding_values = None
        if padding is not None:
            ids, dofs, weights = padding
            self._padding_ids = cp.asarray(np.asarray(ids, dtype=np.int32))
            self._padding = FieldGather(dofs, weights)
            self._padding_values = cp.empty(len(ids), dtype=cp.float64)

    # ---- host copies (FEMDiffusionSystemCommon only) ----
    def upload_values(self, host) -> None:
        self.values.set(host)

    def read_values(self, out) -> None:
        """Host sync: the full field into the caller's float64 buffer."""
        self.values.get(out=out)

    def read_load(self) -> np.ndarray:
        """Host sync: the load of the last step per system dof."""
        return self._load.get()

    def write_values(self, ids, values) -> None:
        """values[ids] = a number or one value per (unique) id."""
        if len(ids):
            self.values[cp.asarray(ids)] = values if np.ndim(values) == 0 else cp.asarray(values, dtype=cp.float64)

    def set_constants(self, constant, lift) -> None:
        """The load without source and capacity terms per system dof, and the lift per free dof."""
        self._constant.send(constant)
        self._lift.send(lift)

    # ---- the step ----
    def step(self, first_density, second_density, linear_solver, solution) -> None:
        """One implicit-Euler step of `values` with the element source density first + second (float32); solution: the
        solver's kept vector (start and result). The field is written after the solve, so a refused solve leaves it."""
        _density_kernel()(first_density, second_density, self._density)
        _load_kernel()(self._constant.array, self._source(self._density), self._capacity(self.values), self._load)
        _rhs_kernel()(self._load, self._free, self._lift.array, self._rhs)
        linear_solver.solve(self._rhs, solution, 'initial_residual')
        _scatter_kernel()(solution, self._free_ids, self.values)
        if self._padding is not None:
            self._padding(self.values, 0.0, self._padding_values)
            _scatter_kernel()(self._padding_values, self._padding_ids, self.values)

    def centroids(self, offset, out) -> None:
        """out[...] = offset + the field at every element centroid."""
        self._centroids(self.values, offset, out)
