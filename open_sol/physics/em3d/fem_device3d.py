"""Device assembly of the driven tetrahedral Nedelec operator K - k0^2 M + sum B: a CUDA kernel forms every element
block (PML stretch included) and adds it straight into the stored values of one kept sparse_direct.DevicePencil, which
cuDSS refactorises in place; DeviceDrivenAssembly3D (kept by fem3d.FEMPhysics3D across frequencies) and
DeviceDrivenOperator3D (one frequency's operator: factorisation, residual and power products)."""
# Same matrix as the host route (fem3d._assemble + fem_driven3d.driven_operator) to round-off: the kernel evaluates
# tetrahedron_geometry's cofactors, PMLShell3D.stretches and the folded tensors T_ab of assembly3d._mapped_blocks
# against the same reference products and rules (window elements: rule-weighted products of the element-constant
# coefficients; PML elements: rule degree 2 p + 2 point by point). Orientation signs: none (ascending nodes; the dof map
# holds them). Bloch: rows / columns are the free masters and an entry carries conj(phase_i) phase_j, so the kernel
# sums P^H A P directly.
# Element kernel, not an affine split (kept window K and M per material + a re-evaluated PML shell): the shell needs
# the kernel anyway, a window block costs 1/24 (degree 2) of a shell block, and per-element materials (thermo-optic
# maps, conductive or dispersive eps, eps' + sigma / omega) would need one kept matrix per distinct coefficient.
# Pattern: the free-dof couplings of the non-PEC elements united with the entries of the host part (restricted term
# matrices and low-rank borders, _host_part), kept while the PEC mask, the pinned dofs, the Bloch masters, the symmetry
# and the host part's entries fit; a host part inside the kept pattern reuses it. A symmetric operator stores its lower
# triangle: one local pair (i >= j) per entry, doubled where both dofs are one free dof (a period of one element).
# Otherwise (a complex Bloch phase, a nonsymmetric term) every ordered pair of the block has its slot.
# Values: atomicAdd per pair, so repeated runs differ by the round-off of the summation order.
# Syncs per frequency: one read of the diagonal check, which also ends the asynchronous assembly, so assembly_seconds
# holds the kernels (core sub file "Accepted host syncs"); a new pattern adds one check of the slots.
# gpu + cuDSS only (FEMPhysics3D._device_driven): no cpu twin, the host route is its reference (selftests_fem_device3d).
import numpy as np

from ...core.constants import C0, EPS0
from ...fem.assembly3d import element_chunks_3d, nedelec_reference_products
from ...fem.dofs import bloch_prolongation
from ...fem.fixed_pattern import scalar_pattern
from ...fem.quadrature3d import tetrahedron_rule
from ...solvers.cudss_factor import csr_rows
from ...solvers.sparse_direct import DevicePencil

KERNEL_MAX_THREADS = 224   # threads per element block: the 210 local pairs of degree 2 in one pass
SLOT_THREADS = 256         # threads per block of the slot search
_ROW_BYTES = 32            # float64 complex diag K, diag M per free row

_SOURCE = r"""
typedef struct { double x, y; } complex_t;

__device__ __forceinline__ complex_t product(const complex_t a, const complex_t b)
{
    complex_t c;
    c.x = a.x * b.x - a.y * b.y;
    c.y = a.x * b.y + a.y * b.x;
    return c;
}

__device__ __forceinline__ complex_t quotient(const complex_t a, const complex_t b)
{
    const double norm = b.x * b.x + b.y * b.y;
    complex_t c;
    c.x = (a.x * b.x + a.y * b.y) / norm;
    c.y = (a.y * b.x - a.x * b.y) / norm;
    return c;
}

#if PML
// PMLShell3D.stretches of one axis: face = window lo, hi, shell width lo, hi [m], peak conductivity lo, hi [S/m];
// grading = kappa_max, alpha_max [S/m], omega eps0 [S/m]
__device__ complex_t stretch(const double x, const double* face, const double* grading, const int order)
{
    complex_t s;
    s.x = 1.0;
    s.y = 0.0;
    for (int side = 0; side < 2; ++side) {
        const double depth = side ? x - face[1] : face[0] - x;
        const double width = face[2 + side];
        if (!(width > 0.0) || !(depth > 0.0)) continue;
        const double relative = fmin(depth / width, 1.0);
        double graded = 1.0;
        for (int k = 0; k < order; ++k) graded *= relative;
        const double sigma = face[4 + side] * graded;
        const double alpha = grading[1] * (1.0 - relative);
        const double norm = alpha * alpha + grading[2] * grading[2];
        s.x = 1.0 + (grading[0] - 1.0) * graded + sigma * alpha / norm;
        s.y = -sigma * grading[2] / norm;
    }
    return s;
}
#endif

__constant__ int PAIR_A[6] = {__FIRST__};
__constant__ int PAIR_B[6] = {__SECOND__};

// One block per element. T of rule point q (tensors): rows 6 q + k of the curl part, then of the mass part, complex.
extern "C" __global__ void nedelec_driven_3d(
    const double* nodes, const int* corners, const int* free_dofs, const int* slots, const double* eps,
    const double* inverse_mu, const double* rule, const double* products, const int* pair_i, const int* pair_j,
    const double* shell, const int* dofs, const double* phases, double* values, double* diagonal,
    const double k0_squared, const int grading_order)
{
    __shared__ double tensors[24 * NQ];
    const long long e = blockIdx.x;
    for (int q = threadIdx.x; q < NQ; q += blockDim.x) {
        const int* corner = corners + 4 * e;
        double origin[3], jacobian[9], adjugate[9];   // jacobian[3 a + k]: component a of x_(k + 1) - x_0
        for (int a = 0; a < 3; ++a) {
            origin[a] = nodes[3LL * corner[0] + a];
            for (int k = 0; k < 3; ++k) jacobian[3 * a + k] = nodes[3LL * corner[k + 1] + a] - origin[a];
        }
        for (int k = 0; k < 3; ++k) {   // row k = column k1 x column k2
            const int k1 = (k + 1) % 3, k2 = (k + 2) % 3;
            for (int a = 0; a < 3; ++a) {
                const int a1 = (a + 1) % 3, a2 = (a + 2) % 3;
                adjugate[3 * k + a] = jacobian[3 * a1 + k1] * jacobian[3 * a2 + k2]
                                      - jacobian[3 * a2 + k1] * jacobian[3 * a1 + k2];
            }
        }
        const double determinant = jacobian[0] * adjugate[0] + jacobian[3] * adjugate[1] + jacobian[6] * adjugate[2];
        // |det J| w of the point over the det^2 of both maps: P = J / det (curl), adj^T / det (mass)
        const double weight = fabs(determinant) * rule[4 * q + 3] / (determinant * determinant);
        complex_t nu[3], permittivity[3];
        for (int c = 0; c < 3; ++c) {
            nu[c].x = inverse_mu[2 * e];
            nu[c].y = inverse_mu[2 * e + 1];
            permittivity[c].x = eps[6 * e + 2 * c];
            permittivity[c].y = eps[6 * e + 2 * c + 1];
        }
#if PML
        complex_t s[3];
        for (int c = 0; c < 3; ++c) {
            const double x = origin[c] + jacobian[3 * c] * rule[4 * q] + jacobian[3 * c + 1] * rule[4 * q + 1]
                             + jacobian[3 * c + 2] * rule[4 * q + 2];
            s[c] = stretch(x, shell + 6 * c, shell + 18, grading_order);
        }
        for (int c = 0; c < 3; ++c) {   // Lambda_c = s_a s_b / s_c
            const complex_t lambda = quotient(product(s[(c + 1) % 3], s[(c + 2) % 3]), s[c]);
            nu[c] = quotient(nu[c], lambda);
            permittivity[c] = product(permittivity[c], lambda);
        }
#endif
        for (int k = 0; k < 6; ++k) {
            const int a = PAIR_A[k], b = PAIR_B[k];
            double curl_re = 0.0, curl_im = 0.0, mass_re = 0.0, mass_im = 0.0;
            for (int c = 0; c < 3; ++c) {
                const double curl_map = jacobian[3 * c + a] * jacobian[3 * c + b];
                const double mass_map = adjugate[3 * a + c] * adjugate[3 * b + c];
                curl_re += nu[c].x * curl_map;
                curl_im += nu[c].y * curl_map;
                mass_re += permittivity[c].x * mass_map;
                mass_im += permittivity[c].y * mass_map;
            }
            const int curl_row = 6 * q + k, mass_row = 6 * NQ + 6 * q + k;
            tensors[2 * curl_row] = weight * curl_re;
            tensors[2 * curl_row + 1] = weight * curl_im;
            tensors[2 * mass_row] = weight * mass_re;
            tensors[2 * mass_row + 1] = weight * mass_im;
        }
    }
    __syncthreads();
    for (int p = threadIdx.x; p < NPAIRS; p += blockDim.x) {
        const int slot = slots[e * NPAIRS + p];
        if (slot < 0) continue;   // a pinned dof
        const int i = pair_i[p], j = pair_j[p];
        complex_t curl, mass;
        curl.x = curl.y = mass.x = mass.y = 0.0;
        for (int row = 0; row < 6 * NQ; ++row) {
            const double b = products[row * NPAIRS + p];
            curl.x += tensors[2 * row] * b;
            curl.y += tensors[2 * row + 1] * b;
        }
        for (int row = 6 * NQ; row < 12 * NQ; ++row) {
            const double b = products[row * NPAIRS + p];
            mass.x += tensors[2 * row] * b;
            mass.y += tensors[2 * row + 1] * b;
        }
        const int free_i = free_dofs[e * NL + i], free_j = free_dofs[e * NL + j];
#if FULL
        complex_t left, right;
        left.x = phases[2LL * dofs[e * NL + i]];
        left.y = -phases[2LL * dofs[e * NL + i] + 1];
        right.x = phases[2LL * dofs[e * NL + j]];
        right.y = phases[2LL * dofs[e * NL + j] + 1];
        const complex_t phase = product(left, right);
        curl = product(curl, phase);
        mass = product(mass, phase);
#else
        if (i != j && free_i == free_j) {   // both (i, j) and (j, i) of the block fall on this diagonal entry
            curl.x *= 2.0;
            curl.y *= 2.0;
            mass.x *= 2.0;
            mass.y *= 2.0;
        }
#endif
        atomicAdd(values + 2LL * slot, curl.x - k0_squared * mass.x);
        atomicAdd(values + 2LL * slot + 1, curl.y - k0_squared * mass.y);
        if (free_i == free_j) {
            double* row = diagonal + 4LL * free_i;
            atomicAdd(row, curl.x);
            atomicAdd(row + 1, curl.y);
            atomicAdd(row + 2, mass.x);
            atomicAdd(row + 3, mass.y);
        }
    }
}

// Slot of every element pair in the stored CSR rows (sorted columns): -1 = a pinned dof, -2 = not in the pattern.
extern "C" __global__ void nedelec_pair_slots(
    const int* free_dofs, const int* pair_i, const int* pair_j, const int* starts, const int* columns, int* slots,
    const long long count)
{
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const long long e = index / NPAIRS;
    const int p = (int)(index % NPAIRS);
    int row = free_dofs[e * NL + pair_i[p]], column = free_dofs[e * NL + pair_j[p]];
    int slot = -1;
    if (row >= 0 && column >= 0) {
#if !FULL
        if (column > row) {
            const int upper = row;
            row = column;
            column = upper;
        }
#endif
        int low = starts[row], high = starts[row + 1] - 1;
        slot = -2;
        while (low <= high) {
            const int middle = low + (high - low) / 2;
            const int stored = columns[middle];
            if (stored == column) {
                slot = middle;
                break;
            }
            if (stored < column) low = middle + 1;
            else high = middle - 1;
        }
    }
    slots[index] = slot;
}
"""

_KERNELS = {}   # (name, n_local, points, pairs, pml, full) -> cupy RawKernel, compiled on first use


def _kernel(name, n_local, points, pairs, pml, full):
    """RawKernel `name` of _SOURCE for n_local dofs, `points` tensor sets and `pairs` stored local pairs per element."""
    key = (name, int(n_local), int(points), int(pairs), bool(pml), bool(full))
    if key not in _KERNELS:
        import cupy as cp
        first, second, _ = nedelec_reference_products(1, 2)
        source = (_SOURCE.replace('__FIRST__', ', '.join(str(int(a)) for a in first))
                  .replace('__SECOND__', ', '.join(str(int(b)) for b in second)))
        defines = ''.join(f'#define {flag} {int(value)}\n' for flag, value in
                          (('NL', n_local), ('NQ', points), ('NPAIRS', pairs), ('PML', pml), ('FULL', full)))
        _KERNELS[key] = cp.RawKernel(defines + source, name)
    return _KERNELS[key]


def _local_pairs(n_local, symmetric) -> tuple:
    """(i, j) int32 local dof pairs with a slot: the lower triangle (diagonal included) of a symmetric block, else
    every ordered pair."""
    if symmetric:
        i, j = np.tril_indices(n_local)
    else:
        i, j = np.divmod(np.arange(n_local * n_local), n_local)
    return i.astype(np.int32), j.astype(np.int32)


# ---- estimates ----
def device_element_bytes(n_local, symmetric=True) -> int:
    """Pool bytes per element of a DeviceDrivenAssembly3D: int32 slots of the stored pairs, free dofs (and the dofs of
    the phase gather when nonsymmetric), corners, complex128 diagonal eps and 1 / mu."""
    n_local = int(n_local)
    pairs = n_local * (n_local + 1) // 2 if symmetric else n_local * n_local
    return 4 * (pairs + n_local * (1 if symmetric else 2) + 4) + 16 * 4


def device_assembly_bytes(n_elements, n_local, n_nodes, unknowns, entries, symmetric=True) -> int:
    """Pool bytes of a DeviceDrivenAssembly3D beside its pencil (direct_estimates.device_pencil_bytes): the element
    arrays, nodes, diagonals, the stored rows' int32 starts and columns, the reference products (degree-2 shell) and,
    nonsymmetric, the complex128 phase per dof."""
    stored = (int(entries) + int(unknowns)) // 2 if symmetric else int(entries)
    pairs = int(n_local) * (int(n_local) + 1) // 2 if symmetric else int(n_local) ** 2
    return int(n_elements * device_element_bytes(n_local, symmetric) + 24 * int(n_nodes)
               + (_ROW_BYTES + 4 + (0 if symmetric else 16)) * int(unknowns) + 4 * stored + 8 * 12 * 25 * pairs)


def device_assembly_flops(n_elements, n_local, shell_fraction, symmetric=True) -> float:
    """Float64 operations of one frequency's element kernel: per pair 4 per tensor value (12 of a window element, 12 per
    rule point of the shell_fraction of elements in the PML shell) + the scatter."""
    n_local = int(n_local)
    pairs = n_local * (n_local + 1) // 2 if symmetric else n_local * n_local
    points = len(tetrahedron_rule(2 * (1 if n_local == 6 else 2) + 2).weights)
    sets = (1.0 - float(shell_fraction)) + points * float(shell_fraction)
    return float(n_elements) * pairs * (4.0 * 12.0 * sets + 12.0)


# ---- the kept assembly ----
class DeviceDrivenAssembly3D:
    """The device arrays of FEMPhysics3D's driven operator kept across frequencies (module header). Per frequency
    begin(fem, omega) gives the free numbering (the caller restricts its boundary terms with it), then assemble(...)
    the DeviceDrivenOperator3D and its row scale."""

    def __init__(self):
        self.free = None           # (n_free,) int64 free dofs (Bloch: free masters)
        self.prolongation = None   # host CSR u = P u_free with the Bloch phases, None without periodic faces
        self.n_patterns = 0        # patterns built so far (kept across frequencies: 1 in a plain sweep)
        self._pec = self._pinned = self._bloch = None
        self._number = None        # (n_dofs,) int64: free row of every dof, from n_free on for the pinned ones
        self._materials = None     # (eps, inverse_mu) of the last begin
        self._pattern = None       # _DevicePattern, None until the next assemble

    def begin(self, fem, omega) -> tuple:
        """(free, prolongation) at omega [rad/s]: the materials read, the pinned dofs and Bloch masters compared with
        the kept pattern's (dropped when they changed; new phases alone only renew the prolongation)."""
        eps, inverse_mu, pec = fem.element_materials(omega)
        pec = np.asarray(pec, dtype=bool)
        pinned = fem._pinned(pec)
        same = (self._pec is not None and np.array_equal(pec, self._pec) and np.array_equal(pinned, self._pinned)
                and (fem.bloch is None) == (self._bloch is None)
                and (fem.bloch is None or np.array_equal(fem.bloch.master, self._bloch.master)))
        if not same or fem.bloch is not self._bloch:
            unpinned = np.ones(fem.dofs.n_dofs, dtype=bool)
            unpinned[pinned] = False
            if fem.bloch is None:
                self.free, self.prolongation = np.flatnonzero(unpinned), None
            else:   # a master is pinned with any dof it stands for
                self.free, self.prolongation = bloch_prolongation(fem.bloch.master, fem.bloch.phase, unpinned)
        if not same:
            self._pattern = None
            row = np.full(fem.dofs.n_dofs, -1, dtype=np.int64)
            row[self.free] = np.arange(self.free.size)
            if fem.bloch is not None:
                row = row[fem.bloch.master]
            outside = row < 0
            row[outside] = self.free.size + np.arange(int(outside.sum()))
            self._number = row
        self._pec, self._pinned, self._bloch = pec.copy(), pinned, fem.bloch
        self._materials = (np.asarray(eps, dtype=np.complex128), np.asarray(inverse_mu, dtype=np.complex128))
        return self.free, self.prolongation

    def assemble(self, fem, omega, symmetric, restricted, border, term_diagonal) -> tuple:
        """(DeviceDrivenOperator3D, device (n_free + r,) row scale) of K - k0^2 M + the restricted term matrices (host
        CSRs on the free numbering) bordered by the low-rank terms' _Border (None: r = 0). symmetric: the operator is
        complex symmetric by construction. term_diagonal: (n_free,) sum |diag B| of the terms, for the equilibration
        rule of fem_driven3d. ValueError for a free unknown with a zero diagonal. One device sync (the check)."""
        import cupy as cp
        if self._materials is None:
            raise RuntimeError('DeviceDrivenAssembly3D: assemble before begin')
        n_free = int(self.free.size)
        host_part = _host_part(n_free, restricted, border)
        pattern = self._pattern
        if pattern is None or pattern.symmetric != bool(symmetric) or not pattern.fits(host_part):
            self._pattern = pattern = None   # the old arrays go before the new ones are made
            self._pattern = pattern = _DevicePattern(fem, self._number, self._pec, n_free, bool(symmetric), host_part)
            self.n_patterns += 1
        k0_squared = (float(omega) / C0) ** 2
        diagonal = pattern.sum_elements(fem, float(omega), k0_squared, *self._materials,
                                        None if self._bloch is None else self._bloch.phase)
        magnitude = (cp.hypot(diagonal[:, 0], diagonal[:, 1]) + k0_squared * cp.hypot(diagonal[:, 2], diagonal[:, 3])
                     + cp.asarray(term_diagonal, dtype=cp.float64))
        zero = int(cp.count_nonzero(~(magnitude > 0.0)))   # the frequency's one sync: ends the assembly's kernels
        if zero:
            raise ValueError(f'driven solve: {zero} free unknowns have a zero diagonal')
        row_scale = 1.0 / cp.sqrt(magnitude)
        if border is not None:
            row_scale = cp.concatenate([row_scale, cp.asarray(border.row_scale, dtype=cp.float64)])
        return DeviceDrivenOperator3D(pattern, host_part), row_scale


def _host_part(n_free, restricted, border):
    """Canonical host CSR (complex128) of everything the element kernel does not make: the restricted term matrices,
    bordered to n_free + r rows by the low-rank terms ([[sum B, U_f], [U_r, -D^-1]]); None without any."""
    import scipy.sparse

    from ...fem.assembly import pattern_sum
    if not restricted and border is None:
        return None
    if restricted:
        total = pattern_sum([matrix.astype(np.complex128, copy=False) for matrix in restricted])
    else:
        total = scipy.sparse.csr_matrix((n_free, n_free), dtype=np.complex128)
    if border is not None:
        total = border.bordered(total)
    total.sum_duplicates()   # sorted columns, explicit zeros kept (a no-op on a canonical matrix)
    return total


def _free_pattern(number, n_free, element_dofs) -> tuple:
    """Canonical int64 (indptr, indices) of the free-dof couplings of elements (m, n): the pattern of all their dofs
    under `number` (pinned dofs numbered behind the free ones), cut to its leading n_free rows and columns."""
    indptr, indices = scalar_pattern(max(int(number.max()) + 1, n_free), [number[element_dofs]])
    indices = indices[:int(indptr[n_free])]
    kept = indices < n_free
    return np.concatenate([[0], np.cumsum(kept)])[indptr[:n_free + 1]].astype(np.int64), indices[kept]


def _united(indptr, indices, host_part, symmetric) -> tuple:
    """Canonical int64 pattern of the free couplings united with the stored entries of host_part (symmetric: and their
    mirrors), on host_part's rows."""
    import scipy.sparse
    shape = host_part.shape
    starts = np.concatenate([indptr, np.full(shape[0] + 1 - indptr.size, indptr[-1], dtype=np.int64)])
    volume = scipy.sparse.csr_matrix((np.ones(indices.size, dtype=np.float32), indices, starts), shape=shape)
    entries = scipy.sparse.csr_matrix((np.ones(host_part.nnz, dtype=np.float32), host_part.indices, host_part.indptr),
                                      shape=shape)
    if symmetric:
        entries = (entries + entries.T).tocsr()
    union = (volume + entries).tocsr()   # counts >= 1: the sum drops no entry
    union.sum_duplicates()
    return union.indptr.astype(np.int64), union.indices.astype(np.int64)


class _DevicePattern:
    """One pattern's device arrays: the DevicePencil (one complex128 term: the element sum), the element arrays of the
    non-PEC elements (window elements first, then the PML shell), their slots and the products tables."""

    def __init__(self, fem, number, pec, n_free, symmetric, host_part):
        import cupy as cp
        mesh, dofs = fem.mesh, fem.dofs
        in_pml = ~mesh.window_elements() if fem.pml.active else np.zeros(mesh.n_elements, dtype=bool)
        window, shell = np.flatnonzero(~pec & ~in_pml), np.flatnonzero(~pec & in_pml)
        self.elements = np.concatenate([window, shell])
        if not self.elements.size or not n_free:
            raise ValueError('driven solve: no free unknowns (every element is a perfect conductor or pinned)')
        for _ in element_chunks_3d(mesh, self.elements):   # ValueError on a degenerate element
            pass
        self.symmetric, self.n_free = symmetric, n_free
        self.generation = 0        # element sums written into the pencil's term (DeviceDrivenOperator3D checks it)
        element_dofs = dofs.element_dofs[self.elements]
        indptr, indices = _free_pattern(number, n_free, element_dofs)
        if host_part is not None:
            indptr, indices = _united(indptr, indices, host_part, symmetric)
        if indices.size >= 2 ** 31:
            raise ValueError(f'driven solve: {indices.size:,} operator entries exceed the int32 slots of the device '
                             'assembly')
        self.n_rows = int(indptr.size) - 1
        self.pencil = DevicePencil(indptr, indices, [np.zeros(indices.size, dtype=np.complex128)], symmetric=symmetric,
                                   symmetric_known=symmetric)
        self.values = self.pencil.stored_terms[0]
        if symmetric:   # the stored layout: the lower take in CSR order
            lower = indices <= csr_rows(indptr)
            indptr, indices = np.concatenate([[0], np.cumsum(lower)])[indptr], indices[lower]
        if self.values.size != indices.size:
            raise RuntimeError(f'driven device assembly: the pencil stores {self.values.size} values, its layout has '
                               f'{indices.size}')
        self.starts = cp.asarray(indptr.astype(np.int32))
        self.columns = cp.asarray(indices.astype(np.int32))

        self.n_local = dofs.n_local
        pair_i, pair_j = _local_pairs(self.n_local, symmetric)
        self.n_pairs = int(pair_i.size)
        self.threads = min(32 * -(-self.n_pairs // 32), KERNEL_MAX_THREADS)
        self.pair_i, self.pair_j = cp.asarray(pair_i), cp.asarray(pair_j)
        free_dofs = number[element_dofs]
        self.free_dofs = cp.asarray(np.where(free_dofs < n_free, free_dofs, -1).astype(np.int32).ravel())
        self.dofs = cp.asarray(element_dofs.astype(np.int32).ravel()) if not symmetric else cp.zeros(1, dtype=cp.int32)
        self.nodes = cp.asarray(np.ascontiguousarray(mesh.points, dtype=np.float64).ravel())
        self.corners = cp.asarray(np.ascontiguousarray(mesh.tets[self.elements], dtype=np.int32).ravel())
        self.diagonal = cp.empty((n_free, 4), dtype=cp.float64)
        count = self.elements.size * self.n_pairs
        self.slots = cp.empty(count, dtype=cp.int32)
        _kernel('nedelec_pair_slots', self.n_local, 1, self.n_pairs, False, not symmetric)(
            (-(-count // SLOT_THREADS),), (SLOT_THREADS,),
            (self.free_dofs, self.pair_i, self.pair_j, self.starts, self.columns, self.slots, np.int64(count)))
        if int(self.slots.min()) < -1:
            raise RuntimeError('driven device assembly: an element entry is missing from its own pattern')

        # (first element, elements, tensor sets, rule rows (xi, eta, zeta, w), products (12 sets, pairs), pml)
        self.groups = []
        order = dofs.order
        for start, size, pml in ((0, window.size, False), (window.size, shell.size, True)):
            if not size:
                continue
            degree = 2 * order + 2 if pml else 2 * order
            _, _, tables = nedelec_reference_products(order, degree, pointwise=pml)
            products = np.concatenate([table[:, pair_i * self.n_local + pair_j] for table in tables])
            rule = tetrahedron_rule(degree)
            points = np.column_stack([rule.points, rule.weights]) if pml else np.array([[0.0, 0.0, 0.0, 1.0]])
            self.groups.append((int(start), int(size), len(points),
                                cp.asarray(np.ascontiguousarray(points, dtype=np.float64).ravel()),
                                cp.asarray(np.ascontiguousarray(products, dtype=np.float64).ravel()), pml))
        self._phase, self._phases = None, None   # host Bloch phases last uploaded, their device array
        self._host_entries = None   # (indptr, indices) of the last host part, its take and device slots
        if not self.fits(host_part):
            raise RuntimeError('driven device assembly: a term entry is missing from its own pattern')

    def fits(self, host_part) -> bool:
        """Whether the pattern holds every entry of host_part (its slots are then kept for extra())."""
        import cupy as cp
        if host_part is None:
            return self.n_rows == self.n_free
        if host_part.shape[0] != self.n_rows:
            return False
        kept = self._host_entries
        if (kept is not None and np.array_equal(kept[0], host_part.indptr)
                and np.array_equal(kept[1], host_part.indices)):
            return True
        rows, columns = csr_rows(host_part.indptr), host_part.indices.astype(np.int64)
        take = np.flatnonzero(columns <= rows) if self.symmetric else np.arange(columns.size)
        slots = self.pencil.slots(rows[take], columns[take])
        if slots is None:
            return False
        self._host_entries = (host_part.indptr.copy(), host_part.indices.copy(), take, cp.asarray(slots))
        return True

    def extra(self, host_part):
        """factorize_pencil's extra = (device slots, host values) of a host part that fits(), None without entries."""
        if host_part is None or not host_part.nnz:
            return None
        _, _, take, slots = self._host_entries
        return slots, host_part.data[take]

    def sum_elements(self, fem, omega, k0_squared, eps, inverse_mu, phase):
        """Write the element sum K - k0^2 M at omega into the pencil's term; the device (n_free, 4) diagonals (re, im of
        K, then of M) of the free rows. phase: (n_dofs,) complex Bloch phases or None (1), read when nonsymmetric."""
        import cupy as cp
        self.generation += 1
        self.values.fill(0)
        self.diagonal.fill(0.0)
        eps = cp.asarray(np.ascontiguousarray(eps[self.elements]))
        inverse_mu = cp.asarray(np.ascontiguousarray(inverse_mu[self.elements]))
        if self._phases is None or (not self.symmetric and phase is not self._phase):
            if self.symmetric or phase is None:   # symmetric: every phase is 1, the kernel reads none
                phases = np.ones(1 if self.symmetric else fem.dofs.n_dofs)
            else:
                phases = phase
            self._phase, self._phases = phase, cp.asarray(np.ascontiguousarray(phases, dtype=np.complex128))
        shell, pml = np.zeros(21), fem.pml
        for axis, name in enumerate('xyz'):
            low, high = f'{name}_lo', f'{name}_hi'
            shell[6 * axis:6 * axis + 6] = (pml.window[axis], pml.window[3 + axis], pml.widths[low], pml.widths[high],
                                            pml.sigma_max[low], pml.sigma_max[high])
        shell[18:] = pml.kappa_max, pml.alpha_max, omega * EPS0
        shell = cp.asarray(shell)
        for start, size, points, rule, products, in_shell in self.groups:
            kernel = _kernel('nedelec_driven_3d', self.n_local, points, self.n_pairs, in_shell, not self.symmetric)
            local = slice(start * self.n_local, (start + size) * self.n_local)
            kernel((size,), (self.threads,), (
                self.nodes, self.corners[4 * start:4 * (start + size)], self.free_dofs[local],
                self.slots[start * self.n_pairs:(start + size) * self.n_pairs], eps[start:start + size],
                inverse_mu[start:start + size], rule, products, self.pair_i, self.pair_j, shell,
                self.dofs if self.symmetric else self.dofs[local], self._phases, self.values, self.diagonal,
                np.float64(k0_squared), np.int32(pml.grading_order)))
        return self.diagonal

    def volume_product(self, vector):
        """Device (n_rows,) product of the last element sum with a device vector (0 on border rows)."""
        import cupyx.scipy.sparse
        stored = cupyx.scipy.sparse.csr_matrix((self.values, self.columns, self.starts),
                                               shape=(self.n_rows, self.n_rows))
        result = stored @ vector
        if self.symmetric:   # L x + L^T x - diag x: a free row's diagonal is its last lower entry
            result += stored.T @ vector
            ends = self.starts[1:self.n_free + 1] - 1
            result[:self.n_free] -= self.values[ends] * vector[:self.n_free]
        return result


class DeviceDrivenOperator3D:
    """One frequency's operator [[S, U_f], [U_r, -D^-1]], S = K - k0^2 M + sum B, of a DeviceDrivenAssembly3D: the
    element sum on the device, the terms on the host. Valid until the next assemble (RuntimeError afterwards).
    `@` takes and gives host vectors (n_free + r,) (residual checks)."""

    def __init__(self, pattern, host_part):
        self._pattern, self._host_part = pattern, host_part
        self._generation = pattern.generation
        self.shape = (pattern.n_rows, pattern.n_rows)

    def _current(self):
        if self._pattern.generation != self._generation:
            raise RuntimeError('driven device operator: its values were replaced by a later assembly')
        return self._pattern

    def stored_values(self):
        """Device complex128 values (element sum + terms) in the pencil's stored layout (a new array: self-tests)."""
        import cupy as cp
        pattern = self._current()
        values, extra = pattern.values.copy(), pattern.extra(self._host_part)
        if extra is not None:
            values[extra[0]] += cp.asarray(extra[1])
        return values

    @property
    def pencil(self):
        """The kept DevicePencil (pattern and element sum)."""
        return self._current().pencil

    def factorize(self, linear_solver, row_scale, previous=None):
        """The runtime's factor of this operator equilibrated by the device row_scale, refactorised in place when
        `previous` fits; probed at once as the host route's (SparseDirectSolver.factorize_pencil; after a fall back of
        an 'auto' runtime the host SuperLU of R A R)."""
        pattern = self._current()
        return linear_solver.factorize_pencil(pattern.pencil, (1.0,), row_scale=row_scale, previous=previous,
                                              extra=pattern.extra(self._host_part), defer_check=False,
                                              scale_superlu=True)

    def volume_product(self, vector) -> np.ndarray:
        """Host (n_free,) product of K - k0^2 M alone with a host free vector."""
        import cupy as cp
        pattern = self._current()
        padded = np.zeros(pattern.n_rows, dtype=np.complex128)
        padded[:pattern.n_free] = vector
        return cp.asnumpy(pattern.volume_product(cp.asarray(padded))[:pattern.n_free])

    def __matmul__(self, vector) -> np.ndarray:
        import cupy as cp
        pattern = self._current()
        vector = np.ascontiguousarray(vector, dtype=np.complex128)
        if vector.shape != (pattern.n_rows,):
            raise ValueError(f'driven device operator: vector of shape {vector.shape} for {pattern.n_rows} rows')
        result = cp.asnumpy(pattern.volume_product(cp.asarray(vector)))
        return result if self._host_part is None else result + self._host_part @ vector
