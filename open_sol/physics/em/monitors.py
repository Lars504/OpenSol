"""Field probes, DFT monitors, flux monitors, and NF2FF for 2D FDTD; the near-to-far transform of the box face phasors
(near_to_far_pattern) is shared with the FDFD HarmonicNearToFar."""

import math
import os
from dataclasses import dataclass

import numpy as np
from ...core.backend import array_module_or_default, cp, to_host
from ...core.kernels import REAL_C_TYPES, twin

from ...core.constants import C0, ETA0
from ...core.mirror import image_sign
from ...core.monitors import FieldProbe
from ...core.step_tables import sample_times
from .yee_grid import lower_face

__all__ = ['FieldProbe', 'DFTMonitor', 'FluxMonitor', 'NearToFarField', 'NearToFarGeometry', 'near_to_far_geometry',
           'near_to_far_pattern']



# Every DFT kernel is a core.kernels twin (also em3d's): the numpy twins follow the cupy sources.
# Device-side DFT phase: ph_k = exp(-1j*omega_k*t) * dt, computed in float64 and stored complex64.
def _dft_phase_host(omega, t, dt, ph):
    phase = -omega * float(t)
    ph[...] = (np.cos(phase) * float(dt)).astype(np.float32) + 1j * (np.sin(phase) * float(dt)).astype(np.float32)


_dft_phase = twin('em.dft_phase', cp.ElementwiseKernel(
    'float64 omega, float64 t, float64 dt',
    'complex64 ph',
    '''
    double p = -omega * t;
    ph = complex<float>((float)(cos(p) * dt), (float)(sin(p) * dt));
    ''',
    'dft_phase'), _dft_phase_host)


def _dft_accum_host(f, ph, acc):
    acc += ph * f


def _dft_accum_pair_host(a, b, ph, acc):
    acc += ph * (np.float32(0.5) * (a + b))


def _dft_accum_line_host(f, ph, acc):
    acc += ph.astype(np.complex128) * f.astype(np.float64)


def _dft_accum_pair_line_host(a, b, ph, acc):
    acc += ph.astype(np.complex128) * (0.5 * (a.astype(np.float64) + b.astype(np.float64)))


def _dft_accum_imag_host(f, ph, acc):
    acc += (1j * ph).astype(np.complex64) * f


def _dft_accum_pair_imag_host(a, b, ph, acc):
    acc += (1j * ph).astype(np.complex64) * (np.float32(0.5) * (a + b))


def _dft_accum_line_imag_host(f, ph, acc):
    acc += 1j * ph.astype(np.complex128) * f.astype(np.float64)


def _dft_accum_pair_line_imag_host(a, b, ph, acc):
    acc += 1j * ph.astype(np.complex128) * (0.5 * (a.astype(np.float64) + b.astype(np.float64)))


# Fused accumulate: acc += field * phase (broadcast), no temporaries. F = the field dtype (float32, float64 for the double
# 2D stepper; em3d float32): box spectra stay complex64 (the sample rounded to float), line spectra complex128.
_dft_accum = twin('em.dft_accumulate', cp.ElementwiseKernel(
    'F f, complex64 ph',
    'complex64 acc',
    'acc += ph * (float)f',
    'dft_accumulate'), _dft_accum_host)

# Fused collocate + accumulate: acc += phase * mean of two face samples (an E face and its lo-side partner).
_dft_accum_pair = twin('em.dft_accumulate_pair', cp.ElementwiseKernel(
    'F a, F b, complex64 ph',
    'complex64 acc',
    'acc += ph * (float)((F)0.5 * (a + b))',
    'dft_accumulate_pair'), _dft_accum_pair_host)

# Line-monitor twins (flux, NF2FF, mode monitor) summing in complex128: (n_freqs, n_cells) is cheap, and float32 running
# sums over 1e5-1e6 steps lose the near-cancelling net fluxes and deep dips. The large DFTMonitor boxes stay complex64.
_dft_accum_line = twin('em.dft_accumulate_line', cp.ElementwiseKernel(
    'F f, complex64 ph',
    'complex128 acc',
    'acc += complex<double>(ph.real(), ph.imag()) * (double)f',
    'dft_accumulate_line'), _dft_accum_line_host)

_dft_accum_pair_line = twin('em.dft_accumulate_pair_line', cp.ElementwiseKernel(
    'F a, F b, complex64 ph',
    'complex128 acc',
    'acc += complex<double>(ph.real(), ph.imag()) * (0.5 * ((double)a + (double)b))',
    'dft_accumulate_pair_line'), _dft_accum_pair_line_host)

# Imaginary field set of a Bloch k != 0 engine (fields.imag): the DFT of F_re + j F_im adds j ph F_im, so the spectrum
# at +omega is the response at the Bloch k (the negative frequencies hold the -k response). Twins of the four above.
_dft_accum_imag = twin('em.dft_accumulate_imag', cp.ElementwiseKernel(
    'F f, complex64 ph',
    'complex64 acc',
    'acc += complex<float>(-ph.imag(), ph.real()) * (float)f',
    'dft_accumulate_imag'), _dft_accum_imag_host)

_dft_accum_pair_imag = twin('em.dft_accumulate_pair_imag', cp.ElementwiseKernel(
    'F a, F b, complex64 ph',
    'complex64 acc',
    'acc += complex<float>(-ph.imag(), ph.real()) * (float)((F)0.5 * (a + b))',
    'dft_accumulate_pair_imag'), _dft_accum_pair_imag_host)

_dft_accum_line_imag = twin('em.dft_accumulate_line_imag', cp.ElementwiseKernel(
    'F f, complex64 ph',
    'complex128 acc',
    'acc += complex<double>(-ph.imag(), ph.real()) * (double)f',
    'dft_accumulate_line_imag'), _dft_accum_line_imag_host)

_dft_accum_pair_line_imag = twin('em.dft_accumulate_pair_line_imag', cp.ElementwiseKernel(
    'F a, F b, complex64 ph',
    'complex128 acc',
    'acc += complex<double>(-ph.imag(), ph.real()) * (0.5 * ((double)a + (double)b))',
    'dft_accumulate_pair_line_imag'), _dft_accum_pair_line_imag_host)


def _dft_accum_pair_block_host(a, b, ph, acc):
    acc += ph * (np.float32(0.5) * (np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32)))


def _dft_accum_pair_block_imag_host(a, b, ph, acc):
    acc += (1j * ph).astype(np.complex64) * (np.float32(0.5) * (np.asarray(a, dtype=np.float32)
                                                                 + np.asarray(b, dtype=np.float32)))


# complex64 block spectra of em_fdtd_3d's spectrum_precision 'mixed' (em3d.monitors3d.SpectrumStore): the face mean in
# float of the converted samples (never float16 arithmetic of half_storage fields: core sub file "Half storage"); the
# single-sample accumulates are _dft_accum / _dft_accum_imag ((float)f).
_dft_accum_pair_block = twin('em.dft_accumulate_pair_block', cp.ElementwiseKernel(
    'F a, F b, complex64 ph',
    'complex64 acc',
    'acc += ph * (0.5f * ((float)a + (float)b))',
    'dft_accumulate_pair_block'), _dft_accum_pair_block_host)

_dft_accum_pair_block_imag = twin('em.dft_accumulate_pair_block_imag', cp.ElementwiseKernel(
    'F a, F b, complex64 ph',
    'complex64 acc',
    'acc += complex<float>(-ph.imag(), ph.real()) * (0.5f * ((float)a + (float)b))',
    'dft_accumulate_pair_block_imag'), _dft_accum_pair_block_imag_host)

# (accumulate, accumulate pair) kernels of the real and of the imaginary field set, box, line and block monitors.
_REAL_KERNELS = (_dft_accum, _dft_accum_pair)
_IMAG_KERNELS = (_dft_accum_imag, _dft_accum_pair_imag)
_REAL_LINE_KERNELS = (_dft_accum_line, _dft_accum_pair_line)
_IMAG_LINE_KERNELS = (_dft_accum_line_imag, _dft_accum_pair_line_imag)
_REAL_BLOCK_KERNELS = (_dft_accum, _dft_accum_pair_block)
_IMAG_BLOCK_KERNELS = (_dft_accum_imag, _dft_accum_pair_block_imag)


def _field_sets(fields, real_kernels, imag_kernels):
    """((fields, kernels), ...) of the real set and, under Bloch k != 0, the imaginary set fields.imag."""
    imaginary = getattr(fields, 'imag', None)
    if imaginary is None:
        return ((fields, real_kernels),)
    return ((fields, real_kernels), (imaginary, imag_kernels))


# Batched box DFTs (_BoxDFTBatch): one sample's float32 values into a ring slot, exactly the values the accumulate
# kernels above multiply ((float)f; the pair mean in F, then rounded: _dft_accum_pair; em3d's float-first mean:
# _dft_accum_pair_block), and the flush's add of the gemm product halves into a complex64 spectrum (view).
def _dft_snapshot_host(f, s):
    s[...] = f


def _dft_snapshot_pair_host(a, b, s):
    s[...] = a.dtype.type(0.5) * (a + b)


def _dft_snapshot_pair_block_host(a, b, s):
    s[...] = np.float32(0.5) * (np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32))


def _dft_batch_add_host(re, im, acc):
    acc.real += re
    acc.imag += im


_dft_snapshot = twin('em.dft_snapshot', cp.ElementwiseKernel(
    'F f', 'float32 s', 's = (float)f', 'dft_snapshot'), _dft_snapshot_host)

_dft_snapshot_pair = twin('em.dft_snapshot_pair', cp.ElementwiseKernel(
    'F a, F b', 'float32 s', 's = (float)((F)0.5 * (a + b))', 'dft_snapshot_pair'), _dft_snapshot_pair_host)

_dft_snapshot_pair_block = twin('em.dft_snapshot_pair_block', cp.ElementwiseKernel(
    'F a, F b', 'float32 s', 's = 0.5f * ((float)a + (float)b)', 'dft_snapshot_pair_block'),
    _dft_snapshot_pair_block_host)

_dft_batch_add = twin('em.dft_batch_add', cp.ElementwiseKernel(
    'float32 re, float32 im', 'complex64 acc', 'acc += complex<float>(re, im)', 'dft_batch_add'),
    _dft_batch_add_host)

_POLARIZATIONS = ('ez', 'hz')

# NF2FF (E, H) components on the left, right, bottom, top faces per polarisation.
_NF2FF_FACE_COMPONENTS = {'ez': (('ez', 'hy'), ('ez', 'hy'), ('ez', 'hx'), ('ez', 'hx')),
                          'hz': (('ey', 'hz'), ('ey', 'hz'), ('ex', 'hz'), ('ex', 'hz'))}


def _check_polarization(polarization, label):
    """`polarization` when it is 'ez' or 'hz'; ValueError naming the monitor otherwise."""
    if polarization not in _POLARIZATIONS:
        raise ValueError(f"{label} polarization must be one of {_POLARIZATIONS}, got {polarization!r}")
    return polarization


def dft_sample_slice(start: int, stop: int, stride: int) -> slice:
    """Cells a DFTMonitor samples along one axis of the box [start, stop): every stride-th cell, offset to the middle of
    the first stride-cell block (min(stride, box cells) // 2), so the samples centre on their blocks."""
    return slice(start + min(stride, stop - start) // 2, stop, stride)


def _centre_pairs(lo: int, hi: int, periodic: bool, stride: int = 1):
    """(face cells, partner face cells, box cells) slice triples averaging the hi faces of the sampled cells
    (dft_sample_slice of [lo, hi)) with their lo faces (cell - 1); cell 0 pairs with yee_grid.lower_face (wrapped last
    face or its own hi face)."""
    samples = dft_sample_slice(lo, hi, stride)
    if samples.start >= 1:
        return ((samples, slice(samples.start - 1, hi - 1, stride), slice(None)),)
    partner = lower_face(0, periodic)   # -1 (last face) or 0
    first_cell = (slice(0, 1), slice(partner, partner + 1 or None), slice(0, 1))
    if hi == 1:
        return (first_cell,)
    return (first_cell, (slice(1, hi), slice(0, hi - 1), slice(1, hi)))


# highest harmonic of the source band a nonlinear medium (chi2 SHG, Kerr / TPA THG) puts into the fields: the DFT
# decimation keeps its alias off the monitor bands (higher cascades are weak)
NONLINEAR_HARMONIC_ORDER = 3


def dft_sample_interval(dt, sources, monitor_frequencies, harmonic_order=1) -> int:
    """Steps m between DFT samples (each weighted m dt): the largest m with 1 / (m dt) >= max monitor frequency +
    harmonic_order x the sources' spectral_limit, so no alias of significant source content (nonlinear media:
    harmonic_order NONLINEAR_HARMONIC_ORDER, their SHG / THG) hits a monitor; 1 without one (cw, no source)."""
    if not sources or not monitor_frequencies:
        return 1
    source_limits = []
    for source in sources:
        spectral_limit = getattr(getattr(source, 'temporal', None), 'spectral_limit', None)
        limit = spectral_limit() if spectral_limit is not None else None
        if limit is None:
            return 1
        source_limits.append(float(limit))
    sample_rate = float(harmonic_order) * max(source_limits) + max(float(np.max(f)) for f in monitor_frequencies)
    return max(1, int(np.floor(1.0 / (sample_rate * float(dt)))))


def _check_frequencies(frequencies, label='frequencies'):
    """Non-empty 1D float64 copy of finite positive values (frequencies [Hz] or wavelengths [m])."""
    frequencies = np.atleast_1d(np.array(frequencies, dtype=np.float64))
    if frequencies.ndim != 1 or frequencies.size == 0 or not np.all(np.isfinite(frequencies) & (frequencies > 0)):
        raise ValueError(f"monitor {label} must be a non-empty 1D list of finite positive values, "
                         f"got {frequencies}")
    return frequencies


# gpu: every spectrum and field set of a _LineSpectra in ONE launch. Block row = frequency (thread 0 forms the phase
# exactly as dft_phase: (float)(cos(-omega t) m dt), (float)(sin(...) m dt)), threads over the concatenated spectrum
# columns; per spectrum the layout row (first column, samples, offset, stride, lower offset or -1, lower stride) in
# elements of the field arrays (pointer table: spectrum s of set k at fields[k n_spectra + s]); the real set adds
# ph F, the imaginary set j ph F_im after it, in complex128 (as the line twins). TABLED: t read from a
# core.step_tables.StepTable row at its device step index, NaN = no sample this step (fixed arguments: capturable).
_LINE_DFT_SOURCE = r'''
#if TABLED
#define TIME_PARAMETERS const double* __restrict__ times, const int* __restrict__ step_index
#define LOAD_TIME const double t = times[step_index[0]]; if (isnan(t)) return;
#else
#define TIME_PARAMETERS const double t
#define LOAD_TIME
#endif
extern "C" __global__
void line_dft(const unsigned long long* __restrict__ fields, const long long* __restrict__ layout,
              const int n_spectra, const int n_columns, const int n_sets, const double* __restrict__ omega,
              const double weight_dt, double* __restrict__ spectra, TIME_PARAMETERS)
{
    LOAD_TIME
    __shared__ double phase[2];
    const int frequency = blockIdx.y;
    if (threadIdx.x == 0) {
        const double p = -omega[frequency] * t;
        phase[0] = (double)(float)(cos(p) * weight_dt);
        phase[1] = (double)(float)(sin(p) * weight_dt);
    }
    __syncthreads();
    const int column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= n_columns) return;
    int s = 0;
    while (s + 1 < n_spectra && layout[6 * (s + 1)] <= column) ++s;
    const long long* entry = layout + 6 * s;
    const long long k = column - entry[0];
    double* target = spectra + 2 * ((long long)frequency * n_columns + column);
    double re = target[0], im = target[1];
    for (int set = 0; set < n_sets; ++set) {
        const real_t* field = (const real_t*)fields[set * n_spectra + s];
        double sample = (double)field[entry[2] + k * entry[3]];
        if (entry[4] >= 0) sample = 0.5 * (sample + (double)field[entry[4] + k * entry[5]]);
        if (set == 0) {
            re += phase[0] * sample;
            im += phase[1] * sample;
        } else {
            re += -phase[1] * sample;
            im += phase[0] * sample;
        }
    }
    target[0] = re;
    target[1] = im;
}
'''
_LINE_DFT_THREADS = 256
_LINE_DFT_KERNELS = {}   # (field dtype, tabled) -> RawKernel (gpu only: the cpu path keeps the line twins)


def _line_dft_kernel(dtype, tabled):
    """line_dft compiled for a float32 / float64 field dtype, scalar-time or TABLED, built at the first use."""
    key = (np.dtype(dtype), bool(tabled))
    kernel = _LINE_DFT_KERNELS.get(key)
    if kernel is None:
        preamble = f'typedef {REAL_C_TYPES[key[0]]} real_t;\n#define TABLED {int(key[1])}\n'
        kernel = _LINE_DFT_KERNELS[key] = cp.RawKernel(preamble + _LINE_DFT_SOURCE, 'line_dft')
    return kernel


def _element_offset(view, field):
    """(offset, stride) in elements of the 1D basic-index view `view` of the C-contiguous cupy `field`."""
    itemsize = field.itemsize
    offset, remainder = divmod(view.data.ptr - field.data.ptr, itemsize)
    stride, stride_remainder = divmod(view.strides[0], itemsize)
    if remainder or stride_remainder or not 0 <= offset < field.size:
        raise ValueError('line DFT: a sample view is not a basic-index view of its field array')
    return offset, stride


class _LineSpectra:
    """complex128 running DFTs (n_freqs, n_samples) of line samples phased at the E sample time t (flux, NF2FF, mode
    monitors); per spectrum (component, cells, lower_cells or None = no face mean onto the centres, n_samples); xp = the
    run backend's array module (None = the default backend). The spectra are column blocks of one buffer: on the gpu
    one line_dft launch updates them all (step_launch: its StepTable form), the cpu runs the line twins per spectrum."""

    def __init__(self, samples, frequencies, dt, xp=None):
        xp = array_module_or_default(xp)
        self.frequencies = frequencies
        self.dt = float(dt)
        self._samples = tuple(samples)
        n_columns = sum(n_samples for *_, n_samples in self._samples)
        self._buffer = xp.zeros((frequencies.size, n_columns), dtype=np.complex128)
        first_columns = np.cumsum([0] + [n_samples for *_, n_samples in self._samples])
        self.spectra = tuple(self._buffer[:, int(first):int(first) + n_samples]
                             for first, (*_, n_samples) in zip(first_columns, self._samples))
        self._first_columns = first_columns[:-1]
        self._omega_dev = xp.asarray(2.0 * np.pi * frequencies)   # float64, on the run backend
        self._phases = xp.empty(frequencies.size, dtype=np.complex64)
        self._launches = None   # (fields, [(kernel, args)]): basic-index views, valid while the arrays live in place
        self._device_launch = None   # gpu: (fields, (grid, block, leading line_dft arguments)) of _line_dft_launch

    def update(self, fields, t, sample_interval):
        if not isinstance(self._buffer, np.ndarray):
            grid, block, arguments = self._line_dft_launch(fields)
            _line_dft_kernel(fields.dtype, False)(grid, block, arguments + (np.float64(self.dt * sample_interval),
                                                                            self._buffer, np.float64(t)))
            return
        _dft_phase(self._omega_dev, t, self.dt * sample_interval, self._phases)
        if self._launches is None or self._launches[0] is not fields:
            self._launches = (fields, self._launch_list(fields))
        for kernel, arguments in self._launches[1]:
            kernel(*arguments)

    def step_launch(self, fields, table, sample_interval):
        """gpu: zero-argument line_dft launch with fixed arguments sampling every sample_interval-th step from a
        StepTable row of sample times (core.step_tables.sample_times); None on the cpu (update samples there)."""
        if isinstance(self._buffer, np.ndarray):
            return None
        interval = int(sample_interval)
        times = table.row(('line_dft', id(self), interval),
                          lambda start_times, steps: sample_times(start_times, steps, interval), np.float64)
        grid, block, arguments = self._line_dft_launch(fields)
        kernel = _line_dft_kernel(fields.dtype, True)
        arguments = arguments + (np.float64(self.dt * interval), self._buffer, times, table.step_index)

        def launch():
            kernel(grid, block, arguments)
        return launch

    def reset(self) -> None:
        """Zero the spectra in place (the launches hold the buffer)."""
        self._buffer.fill(0)

    def _line_dft_launch(self, fields):
        """(grid, block, leading arguments up to omega) of line_dft over the real set and fields.imag (if any), built
        once per fields object (the field arrays live in place: their pointers stay valid)."""
        if self._device_launch is not None and self._device_launch[0] is fields:
            return self._device_launch[1]
        field_sets = [fields] if getattr(fields, 'imag', None) is None else [fields, fields.imag]
        pointers, layout = [], []
        for field_set in field_sets:
            for component, *_ in self._samples:
                field = getattr(field_set, component)
                if not field.flags.c_contiguous:
                    raise ValueError(f'line DFT: field {component} is not C-contiguous')
                pointers.append(field.data.ptr)
        for first, (component, cells, lower_cells, n_samples) in zip(self._first_columns, self._samples):
            field = getattr(fields, component)
            entry = [int(first), int(n_samples)]
            for view_cells in (cells, lower_cells):
                if view_cells is None:
                    entry += [-1, 0]
                    continue
                view = field[view_cells]
                if view.shape != (n_samples,):
                    raise ValueError(f'line DFT: {component} samples have shape {view.shape}, expected ({n_samples},)')
                entry += list(_element_offset(view, field))
            layout.append(entry)
        n_columns = self._buffer.shape[1]
        grid = ((n_columns + _LINE_DFT_THREADS - 1) // _LINE_DFT_THREADS, self.frequencies.size)
        arguments = (cp.asarray(np.array(pointers, dtype=np.uint64)), cp.asarray(np.array(layout, dtype=np.int64)),
                     np.int32(len(self._samples)), np.int32(n_columns), np.int32(len(field_sets)), self._omega_dev)
        self._device_launch = (fields, (grid, (_LINE_DFT_THREADS,), arguments))
        return self._device_launch[1]

    def _launch_list(self, fields):
        """[(accumulate kernel, its arguments)] of every spectrum and field set (views built once per field set)."""
        phases = self._phases[:, None]
        launches = []
        for field_set, (accumulate, accumulate_pair) in _field_sets(fields, _REAL_LINE_KERNELS, _IMAG_LINE_KERNELS):
            for spectrum, (component, cells, lower_cells, _) in zip(self.spectra, self._samples):
                field = getattr(field_set, component)
                if lower_cells is None:
                    launches.append((accumulate, (field[cells][None, :], phases, spectrum)))
                else:
                    launches.append((accumulate_pair, (field[cells][None, :], field[lower_cells][None, :], phases,
                                                       spectrum)))
        return launches

    def host(self, index, retime_h=False):
        """Host copy of spectrum `index`; retime_h moves an H-type sample (taken at t - dt/2) to the E time t."""
        spectrum = np.array(to_host(self.spectra[index]))   # a copy also on the cpu (re-timed in place below)
        if retime_h:
            spectrum *= np.exp(1j * np.pi * self.frequencies * self.dt)[:, None]
        return spectrum


# ---- batched box DFT (DFTMonitor; em3d DFTPlane3D, HarmonicAccumulator3D) ----
# A box DFT adding acc += ph f per sample reads and writes its whole (n_f, M) complex64 spectrum every sample. Batched,
# a sample only copies its float32 values into slot b of a ring of B (and its phases into a phase ring); a full ring,
# and every read of the spectra, adds the B samples at once: acc (n_f, M) += P (n_f, B) @ S (B, M) as ONE real gemm
# [Re P; Im P] (2 n_f, B) @ S per spectrum (BLAS sgemm on the cpu, cuBLAS through cupy matmul on the gpu), then one
# pass adding the product's two halves into the complex64 spectrum. Traffic per sampled value ~12 + 32 n_f / B bytes
# instead of 4 + 16 n_f; measured on the cpu (numpy, 400 x 400 box, 25 frequencies, 64 samples) 1050 ms per sample vs
# 40 ms with B = 16. Same sample values (the snapshot kernels round as the accumulate kernels) and phases (dft_phase
# in float64 rounded to complex64, times the complex64 wrap factor, j for the Bloch imaginary set): only the float32
# summation order differs. The ring is eager host-side state (slot counter): box DFTs never run inside a step graph
# (2D: _block_steps stops at each box DFT sample; em3d: monitors update eagerly), so nothing here is captured.
DFT_BATCH_SAMPLES = 16             # ring slots B: fewer spectrum passes per sample vs more ring memory
DFT_BATCH_MIN_SAMPLES = 4          # below this (memory caps) the per-sample kernels: the ring's own traffic costs more
DFT_BATCH_MAX_BYTES = 512 << 20    # ring cap per monitor (huge em3d windows shrink B or run per sample)
DFT_FLUSH_BYTES = 64 << 20         # per flush chunk: the gemm product (and the copy of a strided chunk, if made)


def dft_batch_samples(n_freqs, slot_values, xp=None, requested=None) -> int:
    """Ring length B of a box DFT with n_freqs frequencies whose one sample holds slot_values float32 values (every
    term, both Bloch field sets): requested (None: DFT_BATCH_SAMPLES), at most 2 n_freqs (the ring within the bytes of
    the complex64 spectra it feeds) and DFT_BATCH_MAX_BYTES; 1 = the per-sample kernels: requested 1, below
    DFT_BATCH_MIN_SAMPLES, or a cupy backend with CUPY_TF32 set (TF32 gemms would keep ~10 mantissa bits)."""
    samples = DFT_BATCH_SAMPLES if requested is None else requested
    if isinstance(samples, bool) or int(samples) != samples or samples < 1:
        raise ValueError(f'DFT batch_samples must be an int >= 1, got {requested!r}')
    if array_module_or_default(xp) is not np and os.environ.get('CUPY_TF32', '0') not in ('', '0'):
        return 1
    samples = min(int(samples), 2 * int(n_freqs), DFT_BATCH_MAX_BYTES // max(4 * int(slot_values), 1))
    return samples if samples >= DFT_BATCH_MIN_SAMPLES else 1


def box_dft_batch_bytes(n_freqs, slot_values) -> int:
    """Device bytes of a box DFT's batch at the default B (dft_batch_samples; 0 when it runs per sample): the float32
    ring, the complex64 phase rings (two time offsets at most) and one flush chunk (memory estimates)."""
    samples = dft_batch_samples(n_freqs, slot_values, np)
    if samples == 1:
        return 0
    flush = min(DFT_FLUSH_BYTES, 4 * (2 * int(n_freqs) + samples) * int(slot_values))
    return 4 * samples * int(slot_values) + 2 * 8 * samples * int(n_freqs) + flush


class _BoxDFTBatch:
    """Snapshot ring of one box DFT monitor (method at DFT_BATCH_SAMPLES). The monitor describes one sample of a fields
    object as terms (group key, complex64 target view (n_f, *shape), snapshot kernel, source views (*shape), time key,
    complex64 phase factor or None, imaginary set): bind() rebuilds the source views per fields object and decides B
    from the term layout (a changed layout is flushed first); add() puts the phases (dft_phase of each time key's
    time) and every term's sample into the next slot, flushing a full ring. The targets miss the ring's samples until
    flush(): every reader of the spectra flushes first (the monitors' spectrum properties do)."""

    def __init__(self, n_freqs, omega, xp, requested=None):
        self._n_freqs = int(n_freqs)
        self._omega = omega   # float64 (n_f,) on xp
        self._xp = xp
        self._requested = requested
        self.samples = 1      # B (1: the monitor runs its per-sample kernels)
        self.pending = 0      # samples in the ring, not yet in the targets
        self._fields = None
        self._layout = None
        # [(target, signature: (time key, factor, imaginary) per term, float32 ring (B, n_terms, *shape))]
        self._groups = []
        self._writes = []     # [(group index, term index, snapshot kernel, source views)]
        self._phase_rings = {}

    def bind(self, fields, build_terms) -> bool:
        """Whether the samples of `fields` go into the ring (False: per-sample kernels); terms built once per fields
        object (build_terms(fields)), a new term layout flushes the ring and re-sizes it."""
        if self._fields is fields:
            return self.samples > 1
        terms = build_terms(fields)
        keys, targets, signatures, writes = [], [], [], []
        for key, target, kernel, sources, time_key, factor, imaginary in terms:
            if key not in keys:
                keys.append(key)
                targets.append(target)
                signatures.append([])
            group = keys.index(key)
            if tuple(target.shape) != tuple(targets[group].shape):
                raise ValueError(f'box DFT batch: group {key!r} has targets of shapes {targets[group].shape} and '
                                 f'{target.shape}')
            for source in sources:
                if tuple(source.shape) != tuple(target.shape[1:]):
                    raise ValueError(f'box DFT batch: a sample of shape {source.shape} for the target {target.shape}')
            writes.append((group, len(signatures[group]), kernel, tuple(sources)))
            signatures[group].append((time_key, None if factor is None else np.complex64(factor), bool(imaginary)))
        signatures = [tuple(signature) for signature in signatures]
        layout = tuple((key, tuple(target.shape), signature) for key, target, signature in zip(keys, targets,
                                                                                                 signatures))
        if layout != self._layout:
            self.flush()
            slot_values = sum(len(signature) * math.prod(target.shape[1:])
                              for target, signature in zip(targets, signatures))
            self.samples = dft_batch_samples(self._n_freqs, slot_values, self._xp, self._requested)
            self._groups, self._phase_rings = [], {}
            if self.samples > 1:
                xp = self._xp
                self._groups = [(target, signature, xp.empty((self.samples, len(signature)) + tuple(target.shape[1:]),
                                                             dtype=np.float32))
                                for target, signature in zip(targets, signatures)]
                time_keys = sorted({time_key for signature in signatures for time_key, _, _ in signature})
                self._phase_rings = {time_key: xp.empty((self.samples, self._n_freqs), dtype=np.complex64)
                                     for time_key in time_keys}
            self._layout = layout
        else:   # same layout: the ring stays, only the source views follow the new fields object
            self._groups = [(target, signature, ring) for target, (_, signature, ring) in zip(targets, self._groups)]
        self._writes = writes
        self._fields = fields
        return self.samples > 1

    def add(self, times, sample_weight) -> None:
        """One sample into the next slot: phases exp(-j omega times[key]) sample_weight per time key, every term's
        float32 values; a full ring flushes."""
        slot = self.pending
        for time_key, phases in self._phase_rings.items():
            _dft_phase(self._omega, float(times[time_key]), float(sample_weight), phases[slot])
        for group, term, kernel, sources in self._writes:
            kernel(*sources, self._groups[group][2][slot, term])
        self.pending = slot + 1
        if self.pending == self.samples:
            self.flush()

    def flush(self) -> None:
        """Add the ring's samples into the targets (one real gemm per group and column chunk) and empty it."""
        count = self.pending
        if count == 0:
            return
        xp, n_freqs = self._xp, self._n_freqs
        matrices = {}   # signature -> [Re P; Im P] (2 n_f, count T), columns in ring order (slot, term)
        for target, signature, ring in self._groups:
            n_terms = len(signature)
            phase_matrix = matrices.get(signature)
            if phase_matrix is None:
                phase_matrix = xp.empty((2, n_freqs, count, n_terms), dtype=np.float32)
                for term, (time_key, factor, imaginary) in enumerate(signature):
                    phases = self._phase_rings[time_key][:count]   # (count, n_f) complex64
                    if factor is not None:
                        phases = phases * factor   # complex64, as the per-sample wrap phases
                    real, imag = (-phases.imag, phases.real) if imaginary else (phases.real, phases.imag)
                    phase_matrix[0, :, :, term] = real.T
                    phase_matrix[1, :, :, term] = imag.T
                phase_matrix = matrices[signature] = phase_matrix.reshape(2 * n_freqs, count * n_terms)
            shape = tuple(target.shape[1:])
            row_values = math.prod(shape[1:])
            rows = max(1, DFT_FLUSH_BYTES // (4 * (2 * n_freqs + count * n_terms) * max(row_values, 1)))
            for first in range(0, shape[0], rows):
                last = min(first + rows, shape[0])
                values = ring[:count, :, first:last].reshape(count * n_terms, (last - first) * row_values)
                product = xp.matmul(phase_matrix, values).reshape((2, n_freqs, last - first) + shape[1:])
                _dft_batch_add(product[0], product[1], target[:, first:last])
        self.pending = 0

    def __getstate__(self):
        self.flush()
        return self.__dict__.copy()


class DFTMonitor:
    """Running DFT over the cell box (x_slice, y_slice) at each monitor frequency: Ez ('ez'), or Hz plus Ex / Ey
    collocated to the cell centres ('hz'; periodic_x / periodic_y wrap the partner face of grid cell 0, times e^{+j k L}
    on a Bloch-phased axis: wrap_angles = (kx Lx, ky Ly), BoundaryConfig.bloch_phase_angles); downsample s > 1 records
    only every s-th cell along x and y (x_samples / y_samples, dft_sample_slice); xp = the run backend's array module
    (None = the default backend). face_samples ('hz', downsample 1): Ex / Ey spectra keep the raw faces instead,
    ex_dft (n, mx, my + 1) / ey_dft (n, mx + 1, my) = the lo face of every box cell, then the last cell's hi face; slot
    0 of cell 0 on a periodic axis is the wrapped last face x e^{+j k L}, on a non-periodic one absent (0, as the Yee
    edge reads it: lo_face_absent); centre_spectrum / face_intensity_mean read them. Samples are batched
    (_BoxDFTBatch; batch_samples = the requested ring length B, None = DFT_BATCH_SAMPLES, 1 = per-sample kernels): the
    spectra ez_dft / hz_dft / ex_dft / ey_dft are properties that flush the ring first, so read them only through these
    (or after flush()), never through the private `_spectra`."""

    def __init__(self, x_slice: slice, y_slice: slice, frequencies, dt: float, polarization: str = 'ez',
                 periodic_x: bool = False, periodic_y: bool = False, downsample: int = 1, xp=None,
                 wrap_angles=(0.0, 0.0), face_samples: bool = False, batch_samples=None):
        xp = array_module_or_default(xp)
        for label, cells in (('x_slice', x_slice), ('y_slice', y_slice)):
            if cells.step not in (None, 1) or cells.stop is None or not (cells.start or 0) < cells.stop:
                raise ValueError(f"DFTMonitor {label} must be a non-empty unit-step slice, got {cells}")
        if isinstance(downsample, bool) or int(downsample) != downsample or downsample < 1:
            raise ValueError(f"DFTMonitor downsample must be an int >= 1, got {downsample!r}")
        self.polarization = _check_polarization(polarization, 'DFTMonitor')
        self.x_slice = x_slice
        self.y_slice = y_slice
        self.downsample = int(downsample)
        self.x_samples = dft_sample_slice(x_slice.start or 0, x_slice.stop, self.downsample)
        self.y_samples = dft_sample_slice(y_slice.start or 0, y_slice.stop, self.downsample)
        self.frequencies = _check_frequencies(frequencies)
        self.dt = float(dt)
        self.n_freqs = len(self.frequencies)

        self.mx = len(range(self.x_samples.start, self.x_samples.stop, self.downsample))
        self.my = len(range(self.y_samples.start, self.y_samples.stop, self.downsample))

        spectrum_shape = (self.n_freqs, self.mx, self.my)
        self._spectra = {}            # component -> complex64 spectrum (read through the flushing properties)
        self._wrap_rows = []
        self.face_samples = bool(face_samples)
        # face mode: (component, face cells, spectrum slots, wrap phase buffer or None, its e^{+j k L} or None)
        self._face_rows = []
        self._face_wrap_phases = []   # face mode: (e^{+j k L}, phase buffer) of each Bloch-phased wrap slot
        self.lo_face_absent = {}
        if self.face_samples and (polarization != 'hz' or self.downsample != 1):
            raise ValueError(f"DFTMonitor face_samples needs polarization 'hz' and downsample 1, got "
                             f"{polarization!r} / {self.downsample}")
        if polarization == 'ez':
            self._spectra['ez'] = xp.zeros(spectrum_shape, dtype=np.complex64)
        elif self.face_samples:
            self._spectra['hz'] = xp.zeros(spectrum_shape, dtype=np.complex64)
            self._spectra['ex'] = xp.zeros((self.n_freqs, self.mx, self.my + 1), dtype=np.complex64)
            self._spectra['ey'] = xp.zeros((self.n_freqs, self.mx + 1, self.my), dtype=np.complex64)
            self._phases_h = xp.empty(self.n_freqs, dtype=np.complex64)   # Hz sample time t - dt/2
            # Ex faces along y, Ey along x: one launch over the box cells' lo faces and the last hi face when the box
            # starts past cell 0, else the cells' own hi faces into slots 1.. plus (periodic) the wrapped last face
            for component, cells, periodic, angle in (('ex', y_slice, periodic_y, wrap_angles[1]),
                                                      ('ey', x_slice, periodic_x, wrap_angles[0])):
                start, stop = cells.start or 0, cells.stop
                self.lo_face_absent[component] = start == 0 and not periodic
                if start >= 1:
                    self._face_rows.append((component, slice(start - 1, stop), slice(None), None, None))
                    continue
                self._face_rows.append((component, slice(0, stop), slice(1, None), None, None))
                if periodic:
                    wrap_phases, factor = None, None
                    if float(angle) != 0.0:
                        wrap_phases = xp.empty(self.n_freqs, dtype=np.complex64)
                        factor = np.complex64(np.exp(1j * float(angle)))
                        self._face_wrap_phases.append((factor, wrap_phases))
                    self._face_rows.append((component, slice(-1, None), slice(0, 1), wrap_phases, factor))
        else:
            self._spectra['hz'] = xp.zeros(spectrum_shape, dtype=np.complex64)
            self._spectra['ex'] = xp.zeros(spectrum_shape, dtype=np.complex64)
            self._spectra['ey'] = xp.zeros(spectrum_shape, dtype=np.complex64)
            self._phases_h = xp.empty(self.n_freqs, dtype=np.complex64)   # Hz sample time t - dt/2
            # Ex (hi-y faces) is averaged along y, Ey (hi-x faces) along x. A Bloch-phased wrap of cell 0 accumulates
            # its own face x ph / 2 and the wrapped last face x e^{+j k L} ph / 2 (the complex field F_re + j F_im
            # obeys F(x - L) = F(x) e^{+j k L}): (component, face, wrapped face, box cells, e^{+j k L} / 2) rows
            self._ex_pairs, self._ey_pairs = (), ()
            for component, cells, periodic, angle in (('ex', y_slice, periodic_y, wrap_angles[1]),
                                                      ('ey', x_slice, periodic_x, wrap_angles[0])):
                pairs = _centre_pairs(cells.start or 0, cells.stop, bool(periodic), self.downsample)
                if periodic and float(angle) != 0.0 and dft_sample_slice(cells.start or 0, cells.stop,
                                                                          self.downsample).start == 0:
                    face, partner, box = pairs[0]
                    pairs = pairs[1:]
                    self._wrap_rows.append((component, face, partner, box,
                                            np.complex64(0.5 * np.exp(1j * float(angle)))))
                setattr(self, f'_{component}_pairs', pairs)
        self._xp = xp
        self._half_phases = xp.empty(self.n_freqs, dtype=np.complex64) if self._wrap_rows else None
        self._wrapped_phases = [xp.empty(self.n_freqs, dtype=np.complex64) for _ in self._wrap_rows]

        self._omega_dev = xp.asarray(2.0 * np.pi * self.frequencies)   # float64, on the run backend
        self._phases = xp.empty(self.n_freqs, dtype=np.complex64)
        self.sample_interval = 1   # engine calls update every sample_interval steps (EMPhysics.finalize sets it)
        self._launches = None   # (fields, [(kernel, args)]): basic-index views, valid while the arrays live in place
        self._batch = _BoxDFTBatch(self.n_freqs, self._omega_dev, xp, batch_samples)

    def update(self, fields, t: float):
        # Phase exp(-i omega t) * m dt from the actual sample time t, computed on the device.
        sample_weight = self.dt * self.sample_interval
        if self._batch.bind(fields, self._batch_terms):   # Hz holds t - dt/2 when the monitors run (Ex, Ey hold t)
            self._batch.add({'e': t, 'h': t - 0.5 * self.dt}, sample_weight)
            return
        _dft_phase(self._omega_dev, t, sample_weight, self._phases)
        if self.polarization == 'hz':   # Hz holds t - dt/2 when the monitors run (Ex, Ey hold t)
            _dft_phase(self._omega_dev, t - 0.5 * self.dt, sample_weight, self._phases_h)
        if self._wrap_rows:   # Bloch-phased cell 0 (rewritten in place: the launch list holds these arrays)
            self._xp.multiply(self._phases, np.complex64(0.5), out=self._half_phases)
            for row, wrapped_phases in zip(self._wrap_rows, self._wrapped_phases):
                self._xp.multiply(self._phases, row[4], out=wrapped_phases)
        for factor, wrap_phases in self._face_wrap_phases:   # face mode: the Bloch-phased wrap slots
            self._xp.multiply(self._phases, factor, out=wrap_phases)
        if self._launches is None or self._launches[0] is not fields:
            self._launches = (fields, self._launch_list(fields))
        for kernel, arguments in self._launches[1]:
            kernel(*arguments)

    def _launch_list(self, fields):
        """[(accumulate kernel, its arguments)] of every spectrum and field set (views built once per field set)."""
        phases = self._phases[:, None, None]
        xs, ys = self.x_samples, self.y_samples
        launches = []
        for field_set, (accumulate, accumulate_pair) in _field_sets(fields, _REAL_KERNELS, _IMAG_KERNELS):
            if self.polarization == 'ez':
                launches.append((accumulate, (field_set.ez[xs, ys][None, :, :], phases, self._spectra['ez'])))
                continue
            launches.append((accumulate, (field_set.hz[xs, ys][None, :, :], self._phases_h[:, None, None],
                                          self._spectra['hz'])))
            if self.face_samples:   # raw faces: one accumulate per face row (centre_spectrum collocates on read)
                for component, faces, slots, wrap_phases, _ in self._face_rows:
                    field = getattr(field_set, component)
                    rows = (xs, faces) if component == 'ex' else (faces, ys)
                    target = (self._spectra['ex'][:, :, slots] if component == 'ex'
                              else self._spectra['ey'][:, slots, :])
                    row_phases = phases if wrap_phases is None else wrap_phases[:, None, None]
                    launches.append((accumulate, (field[rows][None, :, :], row_phases, target)))
                continue
            for faces, partners, box in self._ex_pairs:
                launches.append((accumulate_pair, (field_set.ex[xs, faces][None, :, :],
                                                   field_set.ex[xs, partners][None, :, :], phases,
                                                   self._spectra['ex'][:, :, box])))
            for faces, partners, box in self._ey_pairs:
                launches.append((accumulate_pair, (field_set.ey[faces, ys][None, :, :],
                                                   field_set.ey[partners, ys][None, :, :], phases,
                                                   self._spectra['ey'][:, box, :])))
            for (component, face, partner, box, _), wrapped_phases in zip(self._wrap_rows, self._wrapped_phases):
                field = getattr(field_set, component)
                rows = (xs, face) if component == 'ex' else (face, ys)
                wrapped_rows = (xs, partner) if component == 'ex' else (partner, ys)
                target = self._spectra['ex'][:, :, box] if component == 'ex' else self._spectra['ey'][:, box, :]
                launches.append((accumulate, (field[rows][None, :, :], self._half_phases[:, None, None], target)))
                launches.append((accumulate, (field[wrapped_rows][None, :, :], wrapped_phases[:, None, None],
                                              target)))
        return launches

    def _batch_terms(self, fields):
        """_BoxDFTBatch terms of one sample: the launches of _launch_list (same spectra, sample views and phases: time
        'e' = t, 'h' = t - dt/2, the wrap factors): (group key, target, snapshot kernel, sources, time, factor, j)."""
        xs, ys = self.x_samples, self.y_samples
        spectra = self._spectra
        terms = []
        for set_index, (field_set, _) in enumerate(_field_sets(fields, _REAL_KERNELS, _IMAG_KERNELS)):
            imaginary = set_index == 1
            if self.polarization == 'ez':
                terms.append(('ez', spectra['ez'], _dft_snapshot, (field_set.ez[xs, ys],), 'e', None, imaginary))
                continue
            terms.append(('hz', spectra['hz'], _dft_snapshot, (field_set.hz[xs, ys],), 'h', None, imaginary))
            if self.face_samples:
                for component, faces, slots, _, factor in self._face_rows:
                    field = getattr(field_set, component)
                    rows = (xs, faces) if component == 'ex' else (faces, ys)
                    target = spectra['ex'][:, :, slots] if component == 'ex' else spectra['ey'][:, slots, :]
                    terms.append(((component, repr(slots)), target, _dft_snapshot, (field[rows],), 'e', factor,
                                  imaginary))
                continue
            for faces, partners, box in self._ex_pairs:
                terms.append((('ex', repr(box)), spectra['ex'][:, :, box], _dft_snapshot_pair,
                              (field_set.ex[xs, faces], field_set.ex[xs, partners]), 'e', None, imaginary))
            for faces, partners, box in self._ey_pairs:
                terms.append((('ey', repr(box)), spectra['ey'][:, box, :], _dft_snapshot_pair,
                              (field_set.ey[faces, ys], field_set.ey[partners, ys]), 'e', None, imaginary))
            for component, face, partner, box, factor in self._wrap_rows:
                field = getattr(field_set, component)
                rows = (xs, face) if component == 'ex' else (face, ys)
                wrapped_rows = (xs, partner) if component == 'ex' else (partner, ys)
                target = spectra['ex'][:, :, box] if component == 'ex' else spectra['ey'][:, box, :]
                key = (component, repr(box))
                terms.append((key, target, _dft_snapshot, (field[rows],), 'e', np.complex64(0.5), imaginary))
                terms.append((key, target, _dft_snapshot, (field[wrapped_rows],), 'e', factor, imaginary))
        return terms

    def flush(self) -> None:
        """Add the batched samples into the spectra (every spectrum read does it first)."""
        self._batch.flush()

    def reset(self) -> None:
        """Zero the spectra in place and drop the batched samples (the launches hold the arrays)."""
        self._batch.pending = 0
        for spectrum in self._spectra.values():
            spectrum.fill(0)

    def _spectrum(self, component):
        spectra = self.__dict__.get('_spectra', {})
        if component not in spectra:
            raise AttributeError(f"DFTMonitor ({self.polarization}) has no {component}_dft spectrum")
        self._batch.flush()
        return spectra[component]

    ez_dft = property(lambda self: self._spectrum('ez'), doc='complex64 (n_f, mx, my) E_z spectrum (flushed)')
    hz_dft = property(lambda self: self._spectrum('hz'), doc='complex64 (n_f, mx, my) H_z spectrum (flushed)')
    ex_dft = property(lambda self: self._spectrum('ex'), doc='complex64 E_x spectrum (centres or raw faces, flushed)')
    ey_dft = property(lambda self: self._spectrum('ey'), doc='complex64 E_y spectrum (centres or raw faces, flushed)')

    def __getstate__(self):
        self.flush()
        return self.__dict__.copy()

    def _face_pair(self, component, index):
        """(lo, hi) face views (mx, my) of the raw face spectrum `component` at frequency `index` (face_samples)."""
        if not self.face_samples:
            raise ValueError('DFTMonitor raw face spectra exist only with face_samples=True')
        faces = getattr(self, f'{component}_dft')[index]
        if component == 'ex':
            return faces[:, :-1], faces[:, 1:]
        return faces[:-1], faces[1:]

    def centre_spectrum(self, component, index):
        """New complex64 (mx, my) 'ex' / 'ey' spectrum at the cell centres from the raw faces (face_samples): mean of
        each cell's lo and hi face (non-periodic cell 0 without a lo face: its hi face, as the collocated monitor)."""
        lo, hi = self._face_pair(component, index)
        centre = (lo + hi) * np.complex64(0.5)
        if self.lo_face_absent[component]:
            first = (slice(None), 0) if component == 'ex' else (0, slice(None))
            centre[first] = hi[first]
        return centre

    def face_intensity_mean(self, component, index):
        """New float64 (mx, my) mean of |E_f|^2 over each cell's lo and hi 'ex' / 'ey' face (face_samples; an absent lo
        face counts 0, as the Yee edge): the face-wise loss weight of a cell, unlike |centre mean|^2."""
        lo, hi = self._face_pair(component, index)
        xp = self._xp
        mean = xp.abs(lo).astype(np.float64) ** 2
        mean += xp.abs(hi).astype(np.float64) ** 2
        mean *= 0.5
        return mean


class FluxMonitor:
    """Spectral Poynting flux through the hi face of a cell line (normal 'x' = line at x-cell `position` spanning y), > 0
    toward +x / +y. Ez at the line-cell centres, H on the hi face ('ez'); E on the hi face, Hz at the centres ('hz').
    `normal` is the flux direction, not the line direction (the `axis` of the scripting line features)."""

    def __init__(self, normal: str, position: int, span: tuple,
                 frequencies, dt: float, cell_widths, polarization: str = 'ez', xp=None):
        if normal not in ('x', 'y'):
            raise ValueError(f"FluxMonitor normal must be 'x' or 'y', got {normal!r}")
        axis = normal   # the line cell layout below reads the normal axis
        span = (int(span[0]), int(span[1]))
        if not 0 <= span[0] < span[1]:
            raise ValueError(f"FluxMonitor span must be a half-open cell range lo < hi, got {span}")
        cell_widths = np.asarray(cell_widths, dtype=np.float64)
        if cell_widths.ndim != 1 or cell_widths.size < span[1]:
            raise ValueError(f"FluxMonitor cell_widths (shape {cell_widths.shape}) must cover span {span}")
        self.polarization = _check_polarization(polarization, 'FluxMonitor')
        self.normal = normal
        self.position = int(position)
        self.span = span
        self.frequencies = _check_frequencies(frequencies)
        self.dt = float(dt)
        self.n_freqs = len(self.frequencies)

        n_cells = span[1] - span[0]
        line = (self.position, slice(*span)) if axis == 'x' else (slice(*span), self.position)

        if polarization == 'ez':
            # Ez and the tangential H that carries the normal Poynting flux (Hy for axis 'x', Hx for axis 'y'):
            # S_x = -Ez Hy, S_y = +Ez Hx.
            e_component, h_component = 'ez', ('hy' if axis == 'x' else 'hx')
            self._flux_sign = -1.0 if axis == 'x' else 1.0
        else:
            # The tangential E (Ey on the hi-x face for axis 'x', Ex on the hi-y face for axis 'y') and Hz:
            # S_x = +Ey Hz, S_y = -Ex Hz.
            e_component, h_component = ('ey' if axis == 'x' else 'ex'), 'hz'
            self._flux_sign = 1.0 if axis == 'x' else -1.0
        # Spectra 0 = E, 1 = H, both phased at the E sample time t; H (sampled at t - dt/2) is re-timed in flux().
        self._spectra = _LineSpectra(((e_component, line, None, n_cells), (h_component, line, None, n_cells)),
                                     self.frequencies, self.dt, xp=xp)

        # Widths of the line cells along the line [m] (dy for axis 'x', dx for axis 'y'), host float64.
        self._cell_widths = cell_widths[span[0]:span[1]].copy()
        self.sample_interval = 1   # as DFTMonitor

    def update(self, fields, t: float):
        self._spectra.update(fields, t, self.sample_interval)

    def step_launch(self, fields, table):
        """gpu: fixed zero-argument launch of update from a StepTable row of sample times; None on the cpu."""
        return self._spectra.step_launch(fields, table, self.sample_interval)

    def flux(self):
        """Spectral power per unit z length (n_freqs,) float64: the normal Re(E x H*) summed over the line, E averaged
        over steps n, n+1 to the H time n+1/2. Host float64: the products underflow float32 (~1e-40)."""
        e_spectra = self._spectra.host(0)
        h_spectra = self._spectra.host(1, retime_h=True)
        # The E average 0.5 (1 + e^{-j omega dt}) = cos(omega dt/2) e^{-j omega dt/2}; the phase is conj(H re-timing).
        e_time_average = np.cos(np.pi * self.frequencies * self.dt)
        integrand = self._flux_sign * e_time_average[:, None] * np.real(e_spectra * np.conj(h_spectra))
        return integrand @ self._cell_widths


@dataclass(frozen=True, eq=False)
class NearToFarGeometry:
    """Closed sample contour [m] through the cell centres of a near-to-far box: columns x0, x1 over rows [y0, y1] (left
    / right faces) and rows y0, y1 over columns [x0, x1] (bottom / top faces), trapezoid weights (half at corners)."""
    x_left: float
    x_right: float
    y_bottom: float
    y_top: float
    y_side: np.ndarray       # (y1 - y0 + 1,) row centres of the left / right faces
    dy_side: np.ndarray      # their trapezoid weights
    x_side: np.ndarray       # (x1 - x0 + 1,) column centres of the bottom / top faces
    dx_side: np.ndarray      # their trapezoid weights
    face_cells: tuple        # grid index of the left, right, bottom, top samples
    lower_face_cells: tuple  # the same one cell back along each face normal (x - 1 left / right, y - 1 bottom / top):
                             # the mean of a face-staggered field (hi faces) there and at face_cells sits on the centres
    images: tuple = ()       # mirror planes (face, coordinate [m], E parity sign, touching): the pattern adds the image
                             # contour; a touching box (its face in the first cell off the plane) drops that face


def _trapezoid_weights(centers):
    """Trapezoid weights [m] of samples at `centers` (float64, >= 2 points): half the gap to each neighbour."""
    half_gaps = 0.5 * np.diff(centers)
    weights = np.zeros(centers.size)
    weights[:-1] += half_gaps
    weights[1:] += half_gaps
    return weights


def near_to_far_geometry(x0, x1, y0, y1, cell_centers, label, mirrors=None):
    """NearToFarGeometry of the half-open cell box (Domain.cell_centers); ValueError naming `label` for an empty box, a
    sample column x1 / row y1 outside the grid or x0 / y0 = 0 (no face below them). mirrors = placement.mirror_planes
    {face: (coordinate, sign)}: the pattern unfolds over them (ValueError for mirrors on both faces of an axis)."""
    x0, x1, y0, y1 = int(x0), int(x1), int(y0), int(y1)
    if not (0 <= x0 < x1 and 0 <= y0 < y1):
        raise ValueError(f"{label} box [{x0}, {x1}) x [{y0}, {y1}) must be non-empty")
    x_centers, y_centers = (np.asarray(c, dtype=np.float64) for c in cell_centers)
    if x1 >= x_centers.size or y1 >= y_centers.size:
        raise ValueError(f"{label} samples column {x1} / row {y1} outside the "
                         f"{x_centers.size} x {y_centers.size} grid")
    if x0 < 1 or y0 < 1:
        raise ValueError(f"{label} averages the faces below column {x0} / row {y0}: both must be >= 1")
    images = []
    for face, (coordinate, sign) in sorted((mirrors or {}).items()):
        axis = face[0]
        if f"{axis}_{'hi' if face.endswith('lo') else 'lo'}" in (mirrors or {}):
            raise ValueError(f"{label}: mirror faces on both {axis} sides describe an infinite array of images; the "
                             'far field needs a mirror on one side of an axis at most')
        centers, first, last = (x_centers, x0, x1) if axis == 'x' else (y_centers, y0, y1)
        # touching: no cell centre between the contour face and the plane (the face lies in the first cell off it)
        touching = (coordinate > centers[first - 1] if face.endswith('lo')
                    else last + 1 >= centers.size or coordinate < centers[last + 1])
        images.append((face, float(coordinate), int(sign), bool(touching)))
    side_rows, row_columns = slice(y0, y1 + 1), slice(x0, x1 + 1)
    return NearToFarGeometry(
        x_left=float(x_centers[x0]), x_right=float(x_centers[x1]),
        y_bottom=float(y_centers[y0]), y_top=float(y_centers[y1]),
        y_side=y_centers[side_rows].copy(), dy_side=_trapezoid_weights(y_centers[side_rows]),
        x_side=x_centers[row_columns].copy(), dx_side=_trapezoid_weights(x_centers[row_columns]),
        face_cells=((x0, side_rows), (x1, side_rows), (row_columns, y0), (row_columns, y1)),
        lower_face_cells=((x0 - 1, side_rows), (x1 - 1, side_rows), (row_columns, y0 - 1), (row_columns, y1 - 1)),
        images=tuple(images))


# (E, H) parity (core.mirror) of the contour samples per polarisation and face kind: left / right faces carry the
# y-face pair, bottom / top the x-face pair.
_CONTOUR_PARITIES = {'ez': {'side': ('polar_z', 'axial_y'), 'row': ('polar_z', 'axial_x')},
                     'hz': {'side': ('polar_y', 'axial_z'), 'row': ('polar_x', 'axial_z')}}
_SIDE_KINDS = ('left', 'right')
_MIRRORED_KIND = {'x': {'left': 'right', 'right': 'left'}, 'y': {'bottom': 'top', 'top': 'bottom'}}


def _contour_segments(polarization, geometry, faces):
    """[(kind, fixed coordinate, along coordinates, weights, E, H)] of the box contour plus its mirror images
    (geometry.images, in order): a touching plane drops the face beside it, extends the end weights of the faces
    crossing it by the gap to their image samples, and every segment gains its image (kind, coordinates, signs)."""
    (e_left, h_left), (e_right, h_right), (e_bottom, h_bottom), (e_top, h_top) = faces
    segments = [('left', geometry.x_left, geometry.y_side, geometry.dy_side, e_left, h_left),
                ('right', geometry.x_right, geometry.y_side, geometry.dy_side, e_right, h_right),
                ('bottom', geometry.y_bottom, geometry.x_side, geometry.dx_side, e_bottom, h_bottom),
                ('top', geometry.y_top, geometry.x_side, geometry.dx_side, e_top, h_top)]
    for face, plane, sign, touching in geometry.images:
        axis, lo = face[0], face.endswith('lo')
        normal_kinds = _SIDE_KINDS if axis == 'x' else ('bottom', 'top')
        if touching:
            dropped = normal_kinds[0] if lo else normal_kinds[1]
            kept = []
            for kind, fixed, along, weights, e, h in segments:
                if kind == dropped:
                    continue
                if kind not in normal_kinds:   # crosses the plane: its end sample meets its image half a gap away
                    weights = weights.copy()
                    end = int(np.argmin(along)) if lo else int(np.argmax(along))
                    weights[end] += abs(float(along[end]) - plane)
                kept.append((kind, fixed, along, weights, e, h))
            segments = kept
        images = []
        for kind, fixed, along, weights, e, h in segments:
            e_parity, h_parity = _CONTOUR_PARITIES[polarization]['side' if kind in _SIDE_KINDS else 'row']
            e_sign, h_sign = image_sign(e_parity, axis, sign), image_sign(h_parity, axis, sign)
            if kind in normal_kinds:   # parallel to the plane: the image face sits across it, opposite normal
                images.append((_MIRRORED_KIND[axis][kind], 2.0 * plane - fixed, along, weights, e_sign * e, h_sign * h))
            else:
                images.append((kind, fixed, 2.0 * plane - along, weights, e_sign * e, h_sign * h))
        segments = segments + images
    return segments


def _face_term(polarization, kind, e, h, cos_t, sin_t):
    """Far-field integrand of one face kind (outward normal n): equivalent currents J = n x H, M = -n x E; e, h = E and
    eta0 H. ez: Ez_ff ~ (r x M)_z - eta0 J_z; hz: eta0 Hz_ff ~ -eta0 (r x J)_z - M_z (e.g. the left face, n = -x, has
    J = Hz y and M = Ey z: -cos eta0 Hz - Ey)."""
    if polarization == 'ez':   # J_z and in-plane M
        if kind == 'left':
            return h - cos_t * e
        if kind == 'right':
            return cos_t * e - h
        return -sin_t * e - h if kind == 'bottom' else sin_t * e + h
    if kind == 'left':         # in-plane J and M_z (r x (r x z) = -z)
        return -cos_t * h - e
    if kind == 'right':
        return cos_t * h + e
    return -sin_t * h + e if kind == 'bottom' else sin_t * h - e


def near_to_far_pattern(polarization, frequencies, angles, faces, geometry):
    """Complex far-field pattern sqrt(rho) E_z ('ez') or sqrt(rho) eta0 H_z ('hz') at rho -> inf (phase referred to
    e^{-j k0 rho}), (n_freqs, n_angles) at `angles` [rad from +x], of `faces` = ((E, H) left, right, bottom, top)
    complex (n_freqs, n_side) host phasors at the contour samples, H at the E sample time; vacuum outside the box.
    With geometry.images the pattern is that of the unfolded structure (box contour plus its mirror images)."""
    _check_polarization(polarization, 'near_to_far_pattern')
    frequencies = np.atleast_1d(np.asarray(frequencies, dtype=np.float64))
    angles = np.asarray(angles, dtype=np.float64)
    cos_t = np.cos(angles)[:, None]
    sin_t = np.sin(angles)[:, None]
    eta0 = float(ETA0)
    segments = _contour_segments(polarization, geometry, faces)

    pattern = np.empty((frequencies.size, angles.size), dtype=np.complex128)
    for k, frequency in enumerate(frequencies):
        k0 = 2.0 * np.pi * frequency / C0
        # With N, L the integrals of J, M weighted by exp(j k0 r.r') dl and the asymptotic 2D Green function -j/4
        # H0^(2)(k0 rho), the far field is E = sqrt(k0 / (8 pi rho)) e^{j pi/4} e^{-j k0 rho} [r x L - eta0 N]_t and
        # eta0 H = r x E.
        total = np.zeros(angles.size, dtype=np.complex128)
        for kind, fixed, along, weights, e, h in segments:
            if kind in _SIDE_KINDS:
                phase = np.exp(1j * k0 * (fixed * cos_t + along[None, :] * sin_t))
            else:
                phase = np.exp(1j * k0 * (along[None, :] * cos_t + fixed * sin_t))
            term = _face_term(polarization, kind, e[k][None, :], eta0 * h[k][None, :], cos_t, sin_t)
            total += np.sum(term * phase * weights[None, :], axis=1)
        pattern[k] = np.sqrt(k0 / (8.0 * np.pi)) * np.exp(0.25j * np.pi) * total
    return pattern


class NearToFarField:
    """2D near-to-far-field transform over the closed centre contour of the cell box (NearToFarGeometry): columns x0, x1
    (Ez/Hy for 'ez', Hz/Ey for 'hz') and rows y0, y1 (Ez/Hx, Hz/Ex), the face field averaged onto the centres."""

    def __init__(self, x0, x1, y0, y1, frequencies, dt, cell_centers, polarization='ez', mirrors=None, xp=None):
        self.polarization = _check_polarization(polarization, 'NearToFarField')
        self.geometry = near_to_far_geometry(x0, x1, y0, y1, cell_centers, 'NearToFarField', mirrors)
        x0, x1, y0, y1 = int(x0), int(x1), int(y0), int(y1)
        self.x0, self.x1 = x0, x1
        self.y0, self.y1 = y0, y1
        self.frequencies = _check_frequencies(frequencies)
        self.dt = float(dt)
        self.n_freqs = len(self.frequencies)

        # Spectra 2k = E, 2k + 1 = H of face k (left, right, bottom, top), both phased at the E sample time t; H
        # (sampled at t - dt/2) is re-timed in far_field(). The hi-face field (ez H, hz E) is averaged onto the centres.
        staggered_e = polarization == 'hz'
        samples = []
        for (e_component, h_component), cells, lower_cells, n_samples in zip(
                _NF2FF_FACE_COMPONENTS[polarization], self.geometry.face_cells, self.geometry.lower_face_cells,
                (y1 - y0 + 1,) * 2 + (x1 - x0 + 1,) * 2):
            samples.append((e_component, cells, lower_cells if staggered_e else None, n_samples))
            samples.append((h_component, cells, None if staggered_e else lower_cells, n_samples))
        self._spectra = _LineSpectra(samples, self.frequencies, self.dt, xp=xp)
        self.sample_interval = 1   # as DFTMonitor

    def update(self, fields, t: float):
        self._spectra.update(fields, t, self.sample_interval)

    def step_launch(self, fields, table):
        """gpu: fixed zero-argument launch of update from a StepTable row of sample times; None on the cpu."""
        return self._spectra.step_launch(fields, table, self.sample_interval)

    def far_field(self, angles, freq_index=None):
        """Complex far-field pattern sqrt(rho) E_z ('ez') or sqrt(rho) eta0 H_z ('hz') of the dt-weighted spectra (a.u.)
        at `angles` [rad from +x]: (n_angles,) for one frequency index, (n_freqs, n_angles) for None."""
        indices = np.arange(self.n_freqs) if freq_index is None else [int(freq_index)]
        frequencies = self.frequencies[indices]
        # Host (E, H at the E sample time) face spectra in the order left, right, bottom, top.
        faces = tuple((self._spectra.host(2 * face)[indices], self._spectra.host(2 * face + 1, retime_h=True)[indices])
                      for face in range(4))
        pattern = near_to_far_pattern(self.polarization, frequencies, angles, faces, self.geometry)
        return pattern if freq_index is None else pattern[0]
