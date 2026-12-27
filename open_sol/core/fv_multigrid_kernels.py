"""Kernels of the geometric multigrid preconditioner (solvers.geometric_multigrid) on a DiffusionSystem's 5 / 7-point
operator: the stencil read from the CSR values, series-resistance coarsening, weighted prolongation and its transpose,
Chebyshev smoothing and the fused CG steps (core.kernels twins with numpy twins).

Conventions of every kernel here. Cells are the window cells in C order, c = i n1 n2 + j n2 + k; a 2D window (nx, ny) is
(n0, n1, n2) = (nx, ny, 1) with ndim 2. A level is stored matrix-free in float32: conductance = ndim blocks of n values,
block a holding the conductance [scaled] of the face between cell c and its upper neighbour along axis a (0 on the
window's last layer), excess [scaled] = diagonal - sum of the row's conductances (losses, C/dt, held neighbours, outer
faces), kept apart from the diagonal so that a tiny anchor survives float32. Since the last layer's conductance is 0, a
lower neighbour c - stride of a cell on the first layer of its axis reads that 0 (the previous line's end), so the
stencil kernels need only 0 <= c - stride, no index split. A row without any conductance (held and pinned cells, lone
cells) is isolated: solved exactly by the smoother and left out of the transfers."""
import numpy as np

from .backend import cp
from .kernels import raw_twin, real_raw_twin

BLOCK = 256   # threads per block of every kernel here (the shared arrays of the block reductions have this size)
# prolongation weights are integers / WEIGHT_UNIT packed per fine cell into one uint32: 9 bits per axis (weight of the
# outward coarse neighbour along x, y, z), bit ACTIVE_BIT set on every row that is not isolated; the own coarse cell has
# WEIGHT_UNIT - their sum. Restriction reads the same integers, so R = P^T exactly
WEIGHT_UNIT = 256
ACTIVE_BIT = 27
# half-cell resistance of a pair without conductance between its cells when the other cell still conducts elsewhere: far
# above every real one (scaled conductances lie in ~1e-30 .. 1), its sums stay finite in float32
OPEN_RESISTANCE = 1e30
# fine couplings below this (scaled) are left out of the levels (1 / g must stay finite), their row keeps them as
# excess; coarse ones never get there (1 / OPEN_RESISTANCE)
SMALLEST_CONDUCTANCE = 1e-30
N_SUMMARY = 6   # partials per block of operator_summary: see there

_STENCIL = r'''
#define WEIGHT_UNIT 256
#define ACTIVE (1u << 27)
#define OPEN_RESISTANCE 1e30f
#define GRID_STRIDE(c, n) for (long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x; c < (n); \
                                 c += (long long)blockDim.x * gridDim.x)
#define EACH_CELL(c, n) \
    const long long c = blockIdx.x * (long long)blockDim.x + threadIdx.x; \
    if (c >= (n)) return;

__device__ __forceinline__ float total_conductance(const float* conductance, long long c, long long n, long long s0,
                                                   long long s1, int ndim) {
    float total = conductance[c] + conductance[n + c];
    if (c >= s0) total += conductance[c - s0];
    if (c >= s1) total += conductance[n + c - s1];
    if (ndim == 3) {
        total += conductance[2 * n + c];
        if (c >= 1) total += conductance[2 * n + c - 1];
    }
    return total;
}

// smoother scaling 1 / sum_j |a_ij| (Gershgorin: the scaled operator's eigenvalues lie in (0, 1]); an isolated row gets
// first_root / a_ii, so that the smoothing step of weight 1 / first_root solves it exactly
__device__ __forceinline__ float smoother_scale(float excess, float total, float first_root) {
    if (total > 0.0f) return 1.0f / (excess + 2.0f * total);
    return excess > 0.0f ? first_root / excess : 0.0f;
}
'''

_BLOCK_REDUCTIONS = r'''
template<typename T> __device__ __forceinline__ T larger_or_nan(T a, T b) { return (b > a || b != b) ? b : a; }

template<typename T>
__device__ T block_reduce(T value, bool maximum) {   // blockDim.x == 256
    __shared__ T partial[256];
    partial[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            partial[threadIdx.x] = maximum ? larger_or_nan(partial[threadIdx.x], partial[threadIdx.x + stride])
                                           : partial[threadIdx.x] + partial[threadIdx.x + stride];
        __syncthreads();
    }
    return partial[0];
}

#if REAL_IS_DOUBLE
#define TIMES_POWER_OF_TWO(x, e) ldexp((x), (e))
#define MAGNITUDE(x) fabs(x)
#else
#define TIMES_POWER_OF_TWO(x, e) ldexpf((x), (e))
#define MAGNITUDE(x) fabsf(x)
#endif
'''

# CSR row slots of fv_diffusion_3d._SlotLayout without wrap and corners: -x, -y, [-z,] diagonal, [+z,] +y, +x, each
# present only where the neighbour exists
_ROW = r'''
#define ROW_INDICES(c) \
    const int i = (int)((c) / s0); \
    const int j = (int)(((c) % s0) / s1); \
    const int k = (int)((c) % s1);
'''

_SUMMARY_SOURCE = _STENCIL + _BLOCK_REDUCTIONS + _ROW + r'''
extern "C" __global__ void gmg_operator_summary(const real_t* data, const int* indptr, double* partials, int n_blocks,
                                                int n0, int n1, int n2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    double largest_link = 0.0, largest_diagonal = 0.0, largest_positive = 0.0;
    double sum[3] = {0.0, 0.0, 0.0};
    GRID_STRIDE(c, n) {
        ROW_INDICES(c)
        const int diagonal = indptr[c] + (i > 0) + (j > 0) + (ndim == 3 && k > 0);
        largest_diagonal = larger_or_nan(largest_diagonal, (double)data[diagonal]);
        int position = diagonal + 1;
        if (ndim == 3 && k < n2 - 1) {
            const double link = -(double)data[position++];
            sum[2] += link;
            largest_link = larger_or_nan(largest_link, link);
            largest_positive = larger_or_nan(largest_positive, -link);
        }
        if (j < n1 - 1) {
            const double link = -(double)data[position++];
            sum[1] += link;
            largest_link = larger_or_nan(largest_link, link);
            largest_positive = larger_or_nan(largest_positive, -link);
        }
        if (i < n0 - 1) {
            const double link = -(double)data[position++];
            sum[0] += link;
            largest_link = larger_or_nan(largest_link, link);
            largest_positive = larger_or_nan(largest_positive, -link);
        }
    }
    const double values[6] = {block_reduce(largest_link, true), block_reduce(largest_diagonal, true),
                              block_reduce(largest_positive, true), block_reduce(sum[0], false),
                              block_reduce(sum[1], false), block_reduce(sum[2], false)};
    if (threadIdx.x == 0)
        for (int entry = 0; entry < 6; ++entry) partials[(long long)entry * n_blocks + blockIdx.x] = values[entry];
}
'''

_FINE_STENCIL_SOURCE = _STENCIL + _ROW + r'''
// -a_ij, 0 below smallest / scale: the levels then leave the coupling out on both of its rows (it joins the excess)
__device__ __forceinline__ real_t link_of(real_t coupling, real_t scale, real_t smallest) {
    return -coupling * scale >= smallest ? -coupling : (real_t)0;
}

extern "C" __global__ void gmg_fine_stencil(const real_t* data, const int* indptr, float* conductance, float* excess,
                                            real_t scale, real_t noise, real_t smallest, int n0, int n1, int n2,
                                            int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    EACH_CELL(c, n)
    ROW_INDICES(c)
#define NEXT_LINK link_of(data[position++], scale, smallest)
    int position = indptr[c];
    real_t total = 0;
    if (i > 0) total += NEXT_LINK;
    if (j > 0) total += NEXT_LINK;
    if (ndim == 3 && k > 0) total += NEXT_LINK;
    const real_t diagonal = data[position++];
    if (ndim == 3) {
        const real_t link_z = k < n2 - 1 ? NEXT_LINK : (real_t)0;
        total += link_z;
        conductance[2 * n + c] = (float)(link_z * scale);
    }
    const real_t link_y = j < n1 - 1 ? NEXT_LINK : (real_t)0;
    const real_t link_x = i < n0 - 1 ? NEXT_LINK : (real_t)0;
    total += link_y + link_x;
    conductance[n + c] = (float)(link_y * scale);
    conductance[c] = (float)(link_x * scale);
    const real_t rest = diagonal - total;
    // the round-off of the assembled diagonal is no loss (it would anchor a floating region)
    excess[c] = rest > noise * diagonal ? (float)(rest * scale) : 0.0f;
}
'''

_PATHS = r'''
// resistance from the centre of a merged pair to the centre of one of its cells: half the resistance between the two
// cells (inner = their conductance). inner = 0: 0 when the other cell is isolated (the pair is this cell alone), open
// when it conducts elsewhere (an insulating line between the two)
__device__ __forceinline__ float half_resistance(const float* conductance, float inner, long long other, long long n,
                                                 long long s0, long long s1, int ndim) {
    if (inner > 0.0f) return 0.5f / inner;
    return total_conductance(conductance, other, n, s0, s1, ndim) > 0.0f ? OPEN_RESISTANCE : 0.0f;
}
'''

_TRANSFER_SOURCE = _STENCIL + _ROW + _PATHS + r'''
extern "C" __global__ void gmg_transfer(const float* conductance, const float* excess, const int* parent,
                                        unsigned int* codes, float* coarse_share, int n0, int n1, int n2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    EACH_CELL(c, n)
    if (!(total_conductance(conductance, c, n, s0, s1, ndim) > 0.0f)) {
        codes[c] = 0u;
        coarse_share[c] = 0.0f;
        return;
    }
    ROW_INDICES(c)
    float weight[3] = {0.0f, 0.0f, 0.0f};
    float toward_edge = 0.0f;
#define AXIS_WEIGHT(axis, stride, t, count, group) { \
        const float* link = conductance + axis * n; \
        const bool above = (t) + 1 < (count) && (group)[(t) + 1] == (group)[t]; \
        const bool below = (t) > 0 && (group)[(t) - 1] == (group)[t]; \
        if (above || below) { \
            const float lower = (t) > 0 ? link[c - (stride)] : 0.0f; \
            const float inner = above ? link[c] : lower, outer = above ? lower : link[c]; \
            if (outer > 0.0f) { \
                float beyond = 0.0f; \
                if (above && (t) > 1 && (group)[(t) - 2] == (group)[(t) - 1]) \
                    beyond = half_resistance(conductance, link[c - 2 * (stride)], c - 2 * (stride), n, s0, s1, ndim); \
                if (below && (t) + 2 < (count) && (group)[(t) + 2] == (group)[(t) + 1]) \
                    beyond = half_resistance(conductance, link[c + (stride)], c + 2 * (stride), n, s0, s1, ndim); \
                const float own = half_resistance(conductance, inner, above ? c + (stride) : c - (stride), n, s0, s1, \
                                                  ndim); \
                weight[axis] = own / (own + 1.0f / outer + beyond); \
            } else if (inner > 0.0f) { \
                toward_edge += 2.0f * inner; \
            } \
        } }
    AXIS_WEIGHT(0, s0, i, n0, parent)
    AXIS_WEIGHT(1, s1, j, n1, parent + n0)
    if (ndim == 3) AXIS_WEIGHT(2, 1, k, n2, parent + n0 + n1)
    const float sum = weight[0] + weight[1] + weight[2];
    if (sum > 1.0f) for (int axis = 0; axis < 3; ++axis) weight[axis] /= sum;
    int left = WEIGHT_UNIT;
    unsigned int code = ACTIVE;
    for (int axis = 0; axis < 3; ++axis) {
        int units = (int)(weight[axis] * (float)WEIGHT_UNIT + 0.5f);
        if (units > left) units = left;
        left -= units;
        code |= (unsigned int)units << (9 * axis);
    }
    codes[c] = code;
    const float loss = excess[c];
    coarse_share[c] = toward_edge > 0.0f && loss > 0.0f ? loss * toward_edge / (loss + toward_edge) : loss;
}
'''

_COARSE_FACES_SOURCE = _STENCIL + _PATHS + r'''
extern "C" __global__ void gmg_coarse_faces(const float* conductance, const int* first, float* coarse_conductance,
                                            int n0, int n1, int n2, int m0, int m1, int m2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    const long long t1 = m2, t0 = (long long)m1 * m2, m = t0 * m0;
    EACH_CELL(coarse, m)
    const int index[3] = {(int)(coarse / t0), (int)((coarse % t0) / t1), (int)(coarse % t1)};
    const int* starts[3] = {first, first + m0 + 1, first + m0 + m1 + 2};
    const int counts[3] = {m0, m1, m2};
    const long long strides[3] = {s0, s1, 1};
    for (int axis = 0; axis < ndim; ++axis) {
        float sum = 0.0f;
        if (index[axis] < counts[axis] - 1) {
            const int second = axis == 0 ? 1 : 0, third = axis == 2 ? 1 : 2;   // the two other axes
            const int* along = starts[axis] + index[axis];
            const int top = along[1] - 1;
            const bool merged = along[1] - along[0] == 2, next_merged = along[2] - along[1] == 2;
            const long long stride = strides[axis];
            const float* link = conductance + axis * n;
            for (int a = starts[second][index[second]]; a < starts[second][index[second] + 1]; ++a)
                for (int b = starts[third][index[third]]; b < starts[third][index[third] + 1]; ++b) {
                    const long long c = top * stride + a * strides[second] + b * strides[third];
                    if (!(link[c] > 0.0f)) continue;
                    float path = 1.0f / link[c];
                    if (merged) path += half_resistance(conductance, link[c - stride], c - stride, n, s0, s1, ndim);
                    if (next_merged)
                        path += half_resistance(conductance, link[c + stride], c + 2 * stride, n, s0, s1, ndim);
                    if (path < OPEN_RESISTANCE) sum += 1.0f / path;
                }
        }
        coarse_conductance[axis * m + coarse] = sum;
    }
}
'''

_RESTRICT_SOURCE = _STENCIL + r'''
// coarse_rhs = P^T values; smooth: coarse_solution = weight x scale x coarse_rhs, the first smoothing step from 0
extern "C" __global__ void gmg_restrict(const float* values, const unsigned int* codes, const int* first,
                                        const float* coarse_conductance, const float* coarse_excess, float* coarse_rhs,
                                        float* coarse_solution, float weight, float first_root, int smooth, int n0,
                                        int n1, int n2, int m0, int m1, int m2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2;
    const long long t1 = m2, t0 = (long long)m1 * m2, m = t0 * m0;
    EACH_CELL(coarse, m)
    const int index_i = (int)(coarse / t0), index_j = (int)((coarse % t0) / t1), index_k = (int)(coarse % t1);
    const int* first_j = first + m0 + 1;
    const int* first_k = first_j + m1 + 1;
    const int i0 = first[index_i], i1 = first[index_i + 1];
    const int j0 = first_j[index_j], j1 = first_j[index_j + 1];
    const int k0 = first_k[index_k], k1 = first_k[index_k + 1];
#define CELL(i, j, k) ((i) * s0 + (j) * s1 + (k))
#define UNITS(code, axis) ((float)(((code) >> (9 * (axis))) & 511u))
    float sum = 0.0f;
    for (int i = i0; i < i1; ++i)
        for (int j = j0; j < j1; ++j)
            for (int k = k0; k < k1; ++k) {
                const long long c = CELL(i, j, k);
                const unsigned int code = codes[c];
                if (code & ACTIVE)
                    sum += ((float)WEIGHT_UNIT - UNITS(code, 0) - UNITS(code, 1) - UNITS(code, 2)) * values[c];
            }
    // the neighbouring pairs' cells next to this one: this is their outward coarse cell (single cells: weight 0)
    for (int j = j0; j < j1; ++j)
        for (int k = k0; k < k1; ++k) {
            if (i0 > 0) sum += UNITS(codes[CELL(i0 - 1, j, k)], 0) * values[CELL(i0 - 1, j, k)];
            if (i1 < n0) sum += UNITS(codes[CELL(i1, j, k)], 0) * values[CELL(i1, j, k)];
        }
    for (int i = i0; i < i1; ++i)
        for (int k = k0; k < k1; ++k) {
            if (j0 > 0) sum += UNITS(codes[CELL(i, j0 - 1, k)], 1) * values[CELL(i, j0 - 1, k)];
            if (j1 < n1) sum += UNITS(codes[CELL(i, j1, k)], 1) * values[CELL(i, j1, k)];
        }
    if (ndim == 3)
        for (int i = i0; i < i1; ++i)
            for (int j = j0; j < j1; ++j) {
                if (k0 > 0) sum += UNITS(codes[CELL(i, j, k0 - 1)], 2) * values[CELL(i, j, k0 - 1)];
                if (k1 < n2) sum += UNITS(codes[CELL(i, j, k1)], 2) * values[CELL(i, j, k1)];
            }
    sum /= (float)WEIGHT_UNIT;
    coarse_rhs[coarse] = sum;
    if (smooth)
        coarse_solution[coarse] = weight * sum * smoother_scale(
            coarse_excess[coarse], total_conductance(coarse_conductance, coarse, m, t0, t1, ndim), first_root);
}
'''

_PROLONG_SOURCE = _STENCIL + _ROW + r'''
extern "C" __global__ void gmg_prolong(const float* coarse, const unsigned int* codes, const int* parent,
                                       float* solution, int n0, int n1, int n2, int m0, int m1, int m2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    const long long t1 = m2, t0 = (long long)m1 * m2;
    EACH_CELL(c, n)
    const unsigned int code = codes[c];
    if (!(code & ACTIVE)) return;
    ROW_INDICES(c)
    const int* parent_j = parent + n0;
    const int* parent_k = parent_j + n1;
    const long long own = parent[i] * t0 + parent_j[j] * t1 + parent_k[k];
    const int x = (int)(code & 511u), y = (int)((code >> 9) & 511u), z = (int)((code >> 18) & 511u);
    float sum = (float)(WEIGHT_UNIT - x - y - z) * coarse[own];
    // outward: up for the upper cell of a pair (its lower mate has the same parent), down for the lower one
    if (x) sum += (float)x * coarse[i > 0 && parent[i - 1] == parent[i] ? own + t0 : own - t0];
    if (y) sum += (float)y * coarse[j > 0 && parent_j[j - 1] == parent_j[j] ? own + t1 : own - t1];
    if (z) sum += (float)z * coarse[k > 0 && parent_k[k - 1] == parent_k[k] ? own + 1 : own - 1];
    solution[c] += sum / (float)WEIGHT_UNIT;
}
'''

_SMOOTH_SOURCE = _STENCIL + r'''
// residual = rhs - A solution; out = residual (weight 0) or solution + weight x scale x residual
extern "C" __global__ void gmg_smooth(const float* conductance, const float* excess, const float* rhs,
                                      const float* solution, float* out, float weight, float first_root, int n0, int n1,
                                      int n2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    EACH_CELL(c, n)
    const float centre = solution[c];
    float flux = excess[c] * centre, total = 0.0f;
#define COUPLE(face, neighbour) { \
        const float link = conductance[face]; \
        if (link > 0.0f) { flux += link * (centre - solution[neighbour]); total += link; } }
    COUPLE(c, c + s0)
    COUPLE(n + c, c + s1)
    if (c >= s0) COUPLE(c - s0, c - s0)
    if (c >= s1) COUPLE(n + c - s1, c - s1)
    if (ndim == 3) {
        COUPLE(2 * n + c, c + 1)
        if (c >= 1) COUPLE(2 * n + c - 1, c - 1)
    }
    const float residual = rhs[c] - flux;
    out[c] = weight != 0.0f ? centre + weight * smoother_scale(excess[c], total, first_root) * residual : residual;
}
'''

_DENSE_SOURCE = _STENCIL + r'''
// y = M x of a row-major n x n matrix, one warp per row
extern "C" __global__ void gmg_dense_product(const float* matrix, const float* x, float* y, int n) {
    const long long thread = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    const int row = (int)(thread / 32);
    const int lane = threadIdx.x & 31;
    float sum = 0.0f;
    if (row < n)
        for (int column = lane; column < n; column += 32) sum += matrix[(long long)row * n + column] * x[column];
    for (int offset = 16; offset > 0; offset >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (row < n && lane == 0) y[row] = sum;
}
'''

_START_SOURCE = _STENCIL + _BLOCK_REDUCTIONS + r'''
// rhs = residual 2^-exponent in float32; smooth: solution = weight x scale x rhs, the first smoothing step from 0
extern "C" __global__ void gmg_start(const real_t* residual, const int* exponent, const float* conductance,
                                     const float* excess, float* rhs, float* solution, float weight, float first_root,
                                     int smooth, int n0, int n1, int n2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    EACH_CELL(c, n)
    const float value = (float)TIMES_POWER_OF_TWO(residual[c], -*exponent);
    rhs[c] = value;
    if (smooth)
        solution[c] = weight * value * smoother_scale(excess[c], total_conductance(conductance, c, n, s0, s1, ndim),
                                                      first_root);
}
'''

_FINISH_SOURCE = _STENCIL + _BLOCK_REDUCTIONS + r'''
// preconditioned = solution 2^exponent; partials: residual . preconditioned per block
extern "C" __global__ void gmg_finish(const real_t* residual, const float* solution, const int* exponent,
                                      real_t* preconditioned, real_t* partials, long long n) {
    const int e = *exponent;
    real_t sum = 0;
    GRID_STRIDE(c, n) {
        const real_t value = TIMES_POWER_OF_TWO((real_t)solution[c], e);
        preconditioned[c] = value;
        sum += residual[c] * value;
    }
    sum = block_reduce(sum, false);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}
'''

_UPDATE_SOURCE = _STENCIL + _BLOCK_REDUCTIONS + r'''
// update: solution += alpha direction, residual -= alpha product, alpha = rho / (direction . product) (0 once that
// vanishes: exact convergence); partials: max |residual| per block
extern "C" __global__ void gmg_cg_update(const real_t* direction, const real_t* product, const real_t* rho,
                                         const real_t* direction_dot_product, real_t* solution, real_t* residual,
                                         real_t* partials, int update, long long n) {
    const real_t alpha = update && *direction_dot_product != (real_t)0 ? *rho / *direction_dot_product : (real_t)0;
    real_t largest = 0;
    GRID_STRIDE(c, n) {
        real_t value = residual[c];
        if (update) {
            solution[c] += alpha * direction[c];
            value -= alpha * product[c];
            residual[c] = value;
        }
        const real_t magnitude = MAGNITUDE(value);
        if (magnitude > largest) largest = magnitude;
    }
    largest = block_reduce(largest, true);
    if (threadIdx.x == 0) partials[blockIdx.x] = largest;
}
'''

_EXPONENT_SOURCE = _STENCIL + _BLOCK_REDUCTIONS + r'''
// the frexp exponent e of the largest partial (largest = m 2^e, m in [0.5, 1); 0 for 0)
extern "C" __global__ void gmg_exponent(const real_t* partials, int* exponent, int n_partials) {
    real_t largest = 0;
    for (int index = threadIdx.x; index < n_partials; index += blockDim.x)
        if (partials[index] > largest) largest = partials[index];
    largest = block_reduce(largest, true);
    if (threadIdx.x == 0) {
        int e = 0;
        frexp((double)largest, &e);
        *exponent = e;
    }
}
'''

_SUM_SOURCE = _STENCIL + _BLOCK_REDUCTIONS + r'''
extern "C" __global__ void gmg_sum_partials(const real_t* partials, real_t* total, int n_partials) {
    real_t sum = 0;
    for (int index = threadIdx.x; index < n_partials; index += blockDim.x) sum += partials[index];
    sum = block_reduce(sum, false);
    if (threadIdx.x == 0) *total = sum;
}
'''

# A v of the CSR row of cell c with the column indices implied by the grid, v read by the VALUE macro
_ROW_PRODUCT = _ROW + r'''
#define ROW_PRODUCT(result, c) { \
        ROW_INDICES(c) \
        int position = indptr[c]; \
        real_t row_sum = 0; \
        if (i > 0) row_sum += data[position++] * VALUE((c) - s0); \
        if (j > 0) row_sum += data[position++] * VALUE((c) - s1); \
        if (ndim == 3 && k > 0) row_sum += data[position++] * VALUE((c) - 1); \
        row_sum += data[position++] * VALUE(c); \
        if (ndim == 3 && k < n2 - 1) row_sum += data[position++] * VALUE((c) + 1); \
        if (j < n1 - 1) row_sum += data[position++] * VALUE((c) + s1); \
        if (i < n0 - 1) row_sum += data[position++] * VALUE((c) + s0); \
        result = row_sum; }
'''

_PRODUCT_SOURCE = _STENCIL + _ROW_PRODUCT + r'''
// product = A vector (indices: read by the numpy twin only, the kernel implies the columns)
extern "C" __global__ void gmg_product(const real_t* data, const int* indptr, const int* indices, const real_t* vector,
                                       real_t* product, int n0, int n1, int n2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    EACH_CELL(c, n)
#define VALUE(m) vector[m]
    ROW_PRODUCT(product[c], c)
}
'''

_DIRECTION_SOURCE = _STENCIL + _BLOCK_REDUCTIONS + _ROW_PRODUCT + r'''
// next = preconditioned + beta direction with beta = rho_next / rho (restart: 0), product = A next, partials:
// next . product per block; next must not alias direction (indices as in gmg_product)
extern "C" __global__ void gmg_cg_direction(const real_t* data, const int* indptr, const int* indices,
                                            const real_t* preconditioned, const real_t* direction, const real_t* rho,
                                            const real_t* rho_next, real_t* next, real_t* product, real_t* partials,
                                            int restart, int n0, int n1, int n2, int ndim) {
    const long long s1 = n2, s0 = (long long)n1 * n2, n = s0 * n0;
    const real_t beta = !restart && *rho != (real_t)0 ? *rho_next / *rho : (real_t)0;
    real_t sum = 0;
#define VALUE(m) (preconditioned[m] + beta * direction[m])
    GRID_STRIDE(c, n) {
        const real_t value = VALUE(c);
        real_t applied;
        ROW_PRODUCT(applied, c)
        next[c] = value;
        product[c] = applied;
        sum += value * applied;
    }
    sum = block_reduce(sum, false);
    if (threadIdx.x == 0) partials[blockIdx.x] = sum;
}
'''


# --- numpy twins (same arguments, outputs written in place) ----------------------------------------------------------

def _cut(axis, part):
    return (slice(None),) * axis + (part,)


def _shift(array, axis, step):
    """array read `step` cells further along axis (index t gets t + step), 0 outside."""
    out = np.zeros_like(array)
    count = array.shape[axis]
    if abs(step) < count:
        low, high = slice(None, count - abs(step)), slice(abs(step), None)
        target, source = (low, high) if step > 0 else (high, low)
        out[_cut(axis, target)] = array[_cut(axis, source)]
    return out


def _along(axis, values):
    """1D values broadcastable along axis of a 3D array."""
    shape = [1, 1, 1]
    shape[axis] = values.size
    return values.reshape(shape)


def _shape(*counts):
    return tuple(int(count) for count in counts)


def _host_total(links):
    total = np.zeros(links.shape[1:], dtype=np.float32)
    for axis, link in enumerate(links):
        total += link
        total += _shift(link, axis, -1)
    return total


def _host_smoother_scale(excess, total, first_root):
    scale = np.zeros(total.shape, dtype=np.float32)
    coupled = total > 0
    np.divide(np.float32(1.0), excess + np.float32(2.0) * total, out=scale, where=coupled)
    np.divide(np.float32(first_root), excess, out=scale, where=~coupled & (excess > 0))
    return scale


def _host_slots(data, indptr, shape, ndim):
    """(lower couplings per axis, diagonal, upper couplings per axis) of the CSR rows as window arrays (0 where the
    neighbour does not exist): the slot order of _ROW."""
    position = np.asarray(indptr[:-1], dtype=np.int64).reshape(shape).copy()

    def couplings(axis, present):
        values = np.zeros(shape, dtype=data.dtype)
        cells = _cut(axis, present)
        values[cells] = data[position[cells]]
        position[cells] += 1
        return values
    lower = [couplings(axis, slice(1, None)) for axis in range(ndim)]
    diagonal = data[position]
    position += 1
    upper = [couplings(axis, slice(None, -1)) for axis in reversed(range(ndim))]
    return lower, diagonal, upper[::-1]


def _operator_summary_host(data, indptr, partials, n_blocks, n0, n1, n2, ndim):
    ndim = int(ndim)
    _, diagonal, upper = _host_slots(data, indptr, _shape(n0, n1, n2), ndim)
    values = np.zeros(N_SUMMARY)
    values[0] = max(max(float(np.max(-link)), 0.0) for link in upper) if not any(
        np.isnan(link).any() for link in upper) else np.nan
    values[1] = np.maximum(np.max(diagonal), 0.0)   # NaN propagates
    values[2] = max(max(float(np.max(link)), 0.0) for link in upper)
    for axis, link in enumerate(upper):
        values[3 + axis] = -np.sum(link, dtype=np.float64)
    partials[...] = 0.0
    partials.reshape(N_SUMMARY, int(n_blocks))[:, 0] = values


def _fine_stencil_host(data, indptr, conductance, excess, scale, noise, smallest, n0, n1, n2, ndim):
    shape, ndim = _shape(n0, n1, n2), int(ndim)
    lower, diagonal, upper = _host_slots(data, indptr, shape, ndim)
    for coupling in lower + upper:
        np.negative(coupling, out=coupling)
        coupling[~(coupling * scale >= smallest)] = 0
    total = lower[0] + lower[1]   # the kernel's order: a small excess is what the round-off of these sums leaves
    if ndim == 3:
        total += lower[2]
        total += upper[2]
    total += upper[1] + upper[0]
    links = conductance.reshape((ndim,) + shape)
    for axis, link in enumerate(upper):
        links[axis] = link * scale
    rest = diagonal - total
    excess.reshape(shape)[...] = np.where(rest > noise * diagonal, rest * scale, 0.0)


def _host_mates(parent):
    """(above, below): whether the next / previous cell along an axis has the same coarse index."""
    same = parent[1:] == parent[:-1]
    return np.append(same, False), np.append(False, same)


def _host_half_resistance(inner, other_total, present):
    with np.errstate(divide='ignore'):
        resistance = np.where(inner > 0, np.float32(0.5) / inner,
                              np.where(other_total > 0, np.float32(OPEN_RESISTANCE), np.float32(0.0)))
    return np.where(present, resistance, np.float32(0.0))


def _transfer_host(conductance, excess, parent, codes, coarse_share, n0, n1, n2, ndim):
    shape, ndim = _shape(n0, n1, n2), int(ndim)
    links = conductance.reshape((ndim,) + shape)
    total = _host_total(links)
    parents = np.split(np.asarray(parent), np.cumsum(shape)[:-1])
    weights = np.zeros((3,) + shape, dtype=np.float32)
    toward_edge = np.zeros(shape, dtype=np.float32)
    for axis in range(ndim):
        above_1d, below_1d = _host_mates(parents[axis])
        above, below = _along(axis, above_1d), _along(axis, below_1d)
        upper, lower = links[axis], _shift(links[axis], axis, -1)
        merged = above | below
        inner, outer = np.where(above, upper, lower), np.where(above, lower, upper)
        own = _host_half_resistance(inner, np.where(above, _shift(total, axis, 1), _shift(total, axis, -1)), merged)
        # the outward neighbour's pair: the cells t - 2, t - 1 of a lower cell, t + 1, t + 2 of an upper one
        next_pair = (above & _along(axis, np.append(False, below_1d[:-1]))
                     | below & _along(axis, np.append(above_1d[1:], False)))
        beyond = _host_half_resistance(
            np.where(above, _shift(upper, axis, -2), _shift(upper, axis, 1)),
            np.where(above, _shift(total, axis, -2), _shift(total, axis, 2)), next_pair)
        with np.errstate(divide='ignore', invalid='ignore'):
            weight = own / (own + np.float32(1.0) / outer + beyond)
        weights[axis] = np.where(merged & (outer > 0), weight, np.float32(0.0))
        toward_edge += np.where(merged & ~(outer > 0) & (inner > 0), np.float32(2.0) * inner, np.float32(0.0))
    weights /= np.maximum(weights.sum(axis=0), np.float32(1.0))
    active = total > 0
    left = np.full(shape, WEIGHT_UNIT, dtype=np.int64)
    code = np.full(shape, 1 << ACTIVE_BIT, dtype=np.int64)
    for axis in range(3):
        units = np.minimum((weights[axis] * np.float32(WEIGHT_UNIT) + np.float32(0.5)).astype(np.int64), left)
        left -= units
        code |= units << (9 * axis)
    codes.reshape(shape)[...] = np.where(active, code, 0).astype(np.uint32)
    loss = excess.reshape(shape)
    with np.errstate(divide='ignore', invalid='ignore'):
        series = np.where((toward_edge > 0) & (loss > 0), loss * toward_edge / (loss + toward_edge), loss)
    coarse_share.reshape(shape)[...] = np.where(active, series, np.float32(0.0))


def _host_groups(first, coarse_shape):
    """Per axis the first fine index of every coarse cell (+ the end) from the concatenated array."""
    ends = np.cumsum([count + 1 for count in coarse_shape])
    return np.split(np.asarray(first), ends[:-1])


def _reduce_groups(values, groups):
    """Sums of a fine array over the coarse cells."""
    for axis, starts in enumerate(groups):
        values = np.add.reduceat(values, starts[:-1], axis=axis)
    return values


def _coarse_faces_host(conductance, first, coarse_conductance, n0, n1, n2, m0, m1, m2, ndim):
    shape, coarse_shape, ndim = _shape(n0, n1, n2), _shape(m0, m1, m2), int(ndim)
    links = conductance.reshape((ndim,) + shape)
    coarse_links = coarse_conductance.reshape((ndim,) + coarse_shape)
    total = _host_total(links)
    groups = _host_groups(first, coarse_shape)
    for axis in range(ndim):
        parent = np.repeat(np.arange(coarse_shape[axis]), np.diff(groups[axis]))
        above, below = _host_mates(parent)
        link = links[axis]
        own = _host_half_resistance(_shift(link, axis, -1), _shift(total, axis, -1), _along(axis, below))
        beyond = _host_half_resistance(_shift(link, axis, 1), _shift(total, axis, 2),
                                       _along(axis, np.append(above[1:], False)))
        with np.errstate(divide='ignore', invalid='ignore'):
            path = np.float32(1.0) / link + own + beyond
            faces = np.where((link > 0) & (path < np.float32(OPEN_RESISTANCE)) & ~_along(axis, above),
                             np.float32(1.0) / path, np.float32(0.0))
        coarse_links[axis] = _reduce_groups(faces, groups)


def _host_units(codes, axis):
    return ((codes >> np.uint32(9 * axis)) & np.uint32(511)).astype(np.float32)


def _restrict_host(values, codes, first, coarse_conductance, coarse_excess, coarse_rhs, coarse_solution, weight,
                   first_root, smooth, n0, n1, n2, m0, m1, m2, ndim):
    shape, coarse_shape, ndim = _shape(n0, n1, n2), _shape(m0, m1, m2), int(ndim)
    values, codes = values.reshape(shape), codes.reshape(shape)
    groups = _host_groups(first, coarse_shape)
    units = [_host_units(codes, axis) for axis in range(3)]
    own = np.where(codes >> np.uint32(ACTIVE_BIT) != 0, np.float32(WEIGHT_UNIT) - units[0] - units[1] - units[2],
                   np.float32(0.0))
    total = _reduce_groups(own * values, groups)
    for axis in range(ndim):
        above, below = _host_mates(np.repeat(np.arange(coarse_shape[axis]), np.diff(groups[axis])))
        outward = units[axis] * values
        upward = _reduce_groups(np.where(_along(axis, below), outward, np.float32(0.0)), groups)
        downward = _reduce_groups(np.where(_along(axis, above), outward, np.float32(0.0)), groups)
        total += _shift(upward, axis, -1) + _shift(downward, axis, 1)
    total /= np.float32(WEIGHT_UNIT)
    coarse_rhs.reshape(coarse_shape)[...] = total
    if int(smooth):
        coarse_total = _host_total(coarse_conductance.reshape((ndim,) + coarse_shape))
        coarse_solution.reshape(coarse_shape)[...] = np.float32(weight) * total * _host_smoother_scale(
            coarse_excess.reshape(coarse_shape), coarse_total, first_root)


def _prolong_host(coarse, codes, parent, solution, n0, n1, n2, m0, m1, m2, ndim):
    shape, coarse_shape, ndim = _shape(n0, n1, n2), _shape(m0, m1, m2), int(ndim)
    coarse, codes = coarse.reshape(coarse_shape), codes.reshape(shape)
    parents = np.split(np.asarray(parent), np.cumsum(shape)[:-1])
    spread = np.ix_(*parents)
    units = [_host_units(codes, axis) for axis in range(3)]
    total = (np.float32(WEIGHT_UNIT) - units[0] - units[1] - units[2]) * coarse[spread]
    for axis in range(ndim):
        _, below = _host_mates(parents[axis])
        total += units[axis] * np.where(_along(axis, below), _shift(coarse, axis, 1)[spread],
                                        _shift(coarse, axis, -1)[spread])
    solution.reshape(shape)[...] += np.where(codes >> np.uint32(ACTIVE_BIT) != 0, total / np.float32(WEIGHT_UNIT),
                                             np.float32(0.0))


def _smooth_host(conductance, excess, rhs, solution, out, weight, first_root, n0, n1, n2, ndim):
    shape, ndim = _shape(n0, n1, n2), int(ndim)
    links = conductance.reshape((ndim,) + shape)
    excess, values = excess.reshape(shape), solution.reshape(shape)
    flux = excess * values
    for axis in range(ndim):
        lower, upper = _cut(axis, slice(None, -1)), _cut(axis, slice(1, None))
        flow = links[axis][lower] * (values[lower] - values[upper])
        flux[lower] += flow
        flux[upper] -= flow
    residual = rhs.reshape(shape) - flux
    if weight != 0:
        residual *= np.float32(weight) * _host_smoother_scale(excess, _host_total(links), first_root)
        residual += values
    out.reshape(shape)[...] = residual


def _dense_product_host(matrix, x, y, n):
    np.dot(matrix, x, out=y)


def _start_host(residual, exponent, conductance, excess, rhs, solution, weight, first_root, smooth, n0, n1, n2, ndim):
    shape, ndim = _shape(n0, n1, n2), int(ndim)
    rhs[...] = np.ldexp(residual, -int(exponent[()]))
    if int(smooth):
        scale = _host_smoother_scale(excess.reshape(shape), _host_total(conductance.reshape((ndim,) + shape)),
                                     first_root)
        solution[...] = np.float32(weight) * rhs * scale.ravel()


def _finish_host(residual, solution, exponent, preconditioned, partials, n):
    preconditioned[...] = solution
    np.ldexp(preconditioned, int(exponent[()]), out=preconditioned)
    partials[...] = 0
    partials[0] = np.dot(residual, preconditioned)


def _cg_update_host(direction, product, rho, direction_dot_product, solution, residual, partials, update, n):
    if int(update) and direction_dot_product != 0:
        alpha = residual.dtype.type(rho / direction_dot_product)
        solution += alpha * direction
        residual -= alpha * product
    partials[...] = 0
    partials[0] = np.abs(residual).max()


def _exponent_host(partials, exponent, n_partials):
    exponent[...] = np.frexp(partials.max())[1]


def _sum_partials_host(partials, total, n_partials):
    total[...] = partials.sum()


def _host_csr_product(data, indptr, indices, vector):
    from scipy.sparse import csr_matrix
    return csr_matrix((data, indices, indptr), shape=(vector.size, vector.size)).dot(vector)


def _product_host(data, indptr, indices, vector, product, n0, n1, n2, ndim):
    product[...] = _host_csr_product(data, indptr, indices, vector)


def _cg_direction_host(data, indptr, indices, preconditioned, direction, rho, rho_next, next_direction, product,
                       partials, restart, n0, n1, n2, ndim):
    if int(restart) or rho == 0:
        next_direction[...] = preconditioned
    else:
        np.multiply(direction, data.dtype.type(rho_next / rho), out=next_direction)
        next_direction += preconditioned
    product[...] = _host_csr_product(data, indptr, indices, next_direction)
    partials[...] = 0
    partials[0] = np.dot(next_direction, product)


# --- twins ----------------------------------------------------------------------------------------------------------
# operator (float32 / float64, dispatch on the first argument) ---
# partials (N_SUMMARY, n_blocks) float64: max coupling -a_ij (>= 0), max diagonal (>= 0), max positive a_ij (>= 0; not a
# conductance operator when > 0), then the sum of the couplings per axis; NaN entries survive the maxima
operator_summary = real_raw_twin('core.gmg_operator_summary', _SUMMARY_SOURCE, 'gmg_operator_summary',
                                 _operator_summary_host)
fine_stencil = real_raw_twin('core.gmg_fine_stencil', _FINE_STENCIL_SOURCE, 'gmg_fine_stencil', _fine_stencil_host)
product = real_raw_twin('core.gmg_product', _PRODUCT_SOURCE, 'gmg_product', _product_host)
cg_direction = real_raw_twin('core.gmg_cg_direction', _DIRECTION_SOURCE, 'gmg_cg_direction', _cg_direction_host)
# vectors of the operator's type
cg_update = real_raw_twin('core.gmg_cg_update', _UPDATE_SOURCE, 'gmg_cg_update', _cg_update_host)
exponent_of = real_raw_twin('core.gmg_exponent', _EXPONENT_SOURCE, 'gmg_exponent', _exponent_host)
sum_partials = real_raw_twin('core.gmg_sum_partials', _SUM_SOURCE, 'gmg_sum_partials', _sum_partials_host)
start = real_raw_twin('core.gmg_start', _START_SOURCE, 'gmg_start', _start_host)
finish = real_raw_twin('core.gmg_finish', _FINISH_SOURCE, 'gmg_finish', _finish_host)
# levels (float32)
transfer = raw_twin('core.gmg_transfer', cp.RawKernel(_TRANSFER_SOURCE, 'gmg_transfer'), _transfer_host)
coarse_faces = raw_twin('core.gmg_coarse_faces', cp.RawKernel(_COARSE_FACES_SOURCE, 'gmg_coarse_faces'),
                        _coarse_faces_host)
restrict = raw_twin('core.gmg_restrict', cp.RawKernel(_RESTRICT_SOURCE, 'gmg_restrict'), _restrict_host)
prolong = raw_twin('core.gmg_prolong', cp.RawKernel(_PROLONG_SOURCE, 'gmg_prolong'), _prolong_host)
smooth = raw_twin('core.gmg_smooth', cp.RawKernel(_SMOOTH_SOURCE, 'gmg_smooth'), _smooth_host)
dense_product = raw_twin('core.gmg_dense_product', cp.RawKernel(_DENSE_SOURCE, 'gmg_dense_product'),
                         _dense_product_host)


def cell_grid(n_cells) -> tuple:
    """Grid of a one-thread-per-cell kernel."""
    return (max(1, -(-int(n_cells) // BLOCK)),)


def dense_grid(n_unknowns) -> tuple:
    """Grid of dense_product (32 threads per row)."""
    return (max(1, -(-int(n_unknowns) * 32 // BLOCK)),)
