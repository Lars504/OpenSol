"""Harmonic FDTD (A4a) of em_fdtd_3d: running DFT of E_x, E_y, E_z over the physical window at the frequency_domain
study wavelengths (complex64, 24 B per window cell and wavelength), normalised by the shared source spectrum. Samples
are batched through em.monitors._BoxDFTBatch: read the spectra only through the flushing `spectra` property."""
import numpy as np
from ...core.backend import array_module_of, cp

from ...core.constants import DTYPE, EPS0, MU0
from ...core.kernels import axis_first_reduce, twin
from ..em.harmonic_fdtd import HarmonicAccumulatorBase, harmonic_frequencies, shared_pulse, spectrum_normalization
from ..em.materials import AxisPole, poles_along
from ..em.yee_grid import lower_face_partner
from ..em.monitors import (_IMAG_KERNELS, _REAL_KERNELS, _BoxDFTBatch, _check_frequencies, _dft_phase,
                           _dft_snapshot, _field_sets, dft_sample_interval)

_CONSTANTS = f'#define EPS0_SI {float(EPS0)!r}\n#define MU0_SI {float(MU0)!r}\n'


# 0.5 sum (eps0 eps E^2 + mu0 mu H^2) dV over the window [J]; raw Yee samples (a decay measure, not a balance).
def _field_energy_3d_host(eps, mu, ex, ey, ez, hx, hy, hz, wx, wy, wz):
    def squares(*components):
        return sum(component.astype(np.float64) ** 2 for component in components)
    density = (float(EPS0) * eps.astype(np.float64) * squares(ex, ey, ez)
               + float(MU0) * mu.astype(np.float64) * squares(hx, hy, hz))
    return np.asarray(0.5 * np.sum(wx * wy * wz * density))


_FIELD_ENERGY_3D = twin('em3d.harmonic_energy', cp.ReductionKernel(
    'float32 eps, float32 mu, float32 ex, float32 ey, float32 ez, float32 hx, float32 hy, float32 hz, '
    'float64 wx, float64 wy, float64 wz',
    'float64 energy',
    'wx * wy * wz * (EPS0_SI * (double)eps * ((double)ex * ex + (double)ey * ey + (double)ez * ez)'
    ' + MU0_SI * (double)mu * ((double)hx * hx + (double)hy * hy + (double)hz * hz))',
    'a + b', 'energy = 0.5 * a', '0', 'em3d_harmonic_energy', preamble=_CONSTANTS), _field_energy_3d_host)
COMPONENTS = ('ex', 'ey', 'ez')
ENERGY_CHUNK_CELLS = 1 << 22   # cells of one x-slab part of field_energy (its eps_r / mu_r uploads; em3d estimate)


class HarmonicAccumulator3D(HarmonicAccumulatorBase):
    """Window DFT of the three E components at their native faces; phasor(c) averages them to the cell centres.
    batch_samples: the requested sample ring length (em.monitors.dft_batch_samples; None = default, 1 = per sample)."""

    def __init__(self, physics, frequencies, batch_samples=None):
        engine = physics.engine
        if engine.n_step != 0:
            raise ValueError(f'attach_harmonic needs an FDTD physics that has not stepped yet (n_step = '
                             f'{engine.n_step}): S(omega) is summed from the first step')
        self.source_end = float(shared_pulse(physics).duration)
        self.window = physics.domain.physical_window()
        self.frequencies = _check_frequencies(harmonic_frequencies(frequencies))
        self.dt = float(engine.dt)
        self.sample_interval = dft_sample_interval(self.dt, physics.sources, [self.frequencies])
        self.xp = xp = physics.domain.xp
        # Per component its accumulated grid box: the window plus the lo face row of window cell 0 along the
        # component's own axis when the window starts inside the grid (padding / mirror ghost: the same lo face the
        # renderer and DFTPlane3D read); a periodic axis spanning the grid wraps to its last face x e^{+j k L} instead.
        self._boxes, self._lo_rows, self._wrap_factors = {}, {}, {}
        for axis, name in enumerate(COMPONENTS):
            cells = self.window[axis]
            box = list(self.window)
            if cells.start > 0:
                box[axis] = slice(cells.start - 1, cells.stop)
            elif engine.periodic[axis] and cells.stop == engine.shape[axis]:
                self._wrap_factors[name] = complex(np.exp(1j * float(engine.bloch_angles[axis])))
            self._boxes[name] = tuple(box)
            self._lo_rows[name] = int(cells.start > 0)
        self._spectra = {name: xp.zeros((self.frequencies.size,) + tuple(cells.stop - cells.start
                                                                         for cells in self._boxes[name]),
                                        dtype=np.complex64) for name in COMPONENTS}
        self._omega_dev = xp.asarray(2.0 * np.pi * self.frequencies)
        self._phases = xp.empty(self.frequencies.size, dtype=np.complex64)
        self._batch = _BoxDFTBatch(self.frequencies.size, self._omega_dev, xp, batch_samples)
        widths = list(physics.domain.cell_widths())
        if engine.polar:   # cylindrical sector: cell volumes r_c dr dphi dz (the r_c factor on the x widths)
            widths[0] = widths[0] * engine.radii.centre
        self._widths = tuple(xp.asarray(axis_widths[cells]).reshape(shape_3d)
                             for axis_widths, cells, shape_3d in zip(widths, self.window,
                                                                     ((-1, 1, 1), (1, -1, 1), (1, 1, -1))))
        self.normalized = False
        self.index = 0

    def update(self, fields, t):
        if self._batch.bind(fields, self._batch_terms):
            self._batch.add({'e': t}, self.dt * self.sample_interval)
            return
        _dft_phase(self._omega_dev, t, self.dt * self.sample_interval, self._phases)
        phases = self._phases[:, None, None, None]
        for field_set, (accumulate, _) in _field_sets(fields, _REAL_KERNELS, _IMAG_KERNELS):   # Bloch: + j F_im
            for name in COMPONENTS:
                accumulate(getattr(field_set, name)[self._boxes[name]][None], phases, self._spectra[name])

    def _batch_terms(self, fields):
        """_BoxDFTBatch terms of one sample: each component's box (both field sets) into its spectrum at time t."""
        return [(name, self._spectra[name], _dft_snapshot, (getattr(field_set, name)[self._boxes[name]],), 'e', None,
                 set_index == 1)
                for set_index, (field_set, _) in enumerate(_field_sets(fields, _REAL_KERNELS, _IMAG_KERNELS))
                for name in COMPONENTS]

    @property
    def spectra(self) -> dict:
        """{component: complex64 (n_f, *box) spectrum} with the batched samples added (flush first)."""
        self._batch.flush()
        return self._spectra

    def flush(self) -> None:
        self._batch.flush()

    def __getstate__(self):
        self.flush()
        return self.__dict__.copy()

    def field_energy(self, physics):
        """Device float64 0-d EM energy [J] in the physical window (Bloch k != 0: of both field sets, |F|^2; axis-first:
        core.kernels.axis_first_reduce), summed over x-slab parts of at most ENERGY_CHUNK_CELLS cells: parked material
        arrays (engine3d park_arrays) upload only one part's eps_r / mu_r at a time beside the fields (the run peak)."""
        materials, (xs, ys, zs) = physics.domain.materials, self.window
        per_part = max(1, ENERGY_CHUNK_CELLS // max((ys.stop - ys.start) * (zs.stop - zs.start), 1))
        wx, wy, wz = self._widths
        energy = None
        for start in range(xs.start, xs.stop, per_part):
            part = (slice(start, min(start + per_part, xs.stop)), ys, zs)
            eps, mu = materials.device_array('eps_r', part), materials.device_array('mu_r', part)
            part_wx = wx[start - xs.start:part[0].stop - xs.start]
            for field_set in (physics.fields, physics.fields.imag):
                if field_set is None:
                    continue
                term = axis_first_reduce(_FIELD_ENERGY_3D, eps, mu,
                                         *(getattr(field_set, name)[part] for name in ('ex', 'ey', 'ez', 'hx', 'hy',
                                                                                       'hz')), part_wx, wy, wz)
                energy = term if energy is None else energy + term
            del eps, mu
        return energy

    def _inverse_spectrum(self, physics):
        return spectrum_normalization(physics, self.frequencies, self.sample_interval)

    def _scale_spectra(self, inverse) -> None:
        scale = self.xp.asarray(inverse.astype(np.complex64))[:, None, None, None]
        for spectra in self.spectra.values():
            spectra *= scale

    def phasor(self, component, cut=None):
        """complex64 normalised phasor of 'ex' / 'ey' / 'ez' at the cell centres (mean of the cell's two faces;
        window cell 0 reads its lo face from the grid, the periodic wrap, or else its own face), whole window or the
        window plane cut = (axis 0 | 1 | 2, window index)."""
        if not self.normalized:
            raise ValueError('harmonic FDTD fields exist only after the pulse of a frequency_domain study')
        spectrum = self.spectra[component][self.index]
        axis = COMPONENTS.index(component)
        lo_row = self._lo_rows[component]
        wrap = self._wrap_factors.get(component)
        if cut is not None:
            cut_axis, index = cut
            if cut_axis == axis:   # the cut crosses the component's own faces: mean of the two
                own = _plane(spectrum, axis, index + lo_row)
                if index + lo_row > 0:
                    return 0.5 * (own + _plane(spectrum, axis, index + lo_row - 1))
                return 0.5 * (own + (own if wrap is None else wrap * _plane(spectrum, axis, -1)))
            spectrum = _plane(spectrum, cut_axis, index)   # other axes: the box is the window
            axis -= int(axis > cut_axis)
        upper = [slice(None)] * spectrum.ndim
        upper[axis] = slice(lo_row, None)
        if lo_row:
            lower = [slice(None)] * spectrum.ndim
            lower[axis] = slice(0, -1)
            return 0.5 * (spectrum[tuple(upper)] + spectrum[tuple(lower)])
        return 0.5 * (spectrum + lower_face_partner(spectrum, axis, wrap is not None, array_module_of(spectrum),
                                                    1.0 if wrap is None else wrap))

    def e_intensity(self, cut=None):
        """float32 |E|^2 of the centre phasors (whole window or one plane, as phasor)."""
        intensity = None
        for component in COMPONENTS:
            term = self.xp.abs(self.phasor(component, cut)) ** 2
            intensity = term if intensity is None else intensity + term
        return intensity.astype(DTYPE, copy=False)

    def absorbed_power(self, physics, cut=None):
        """float32 [W/m^3] time-averaged 1/2 (sigma_e + omega eps0 (-Im chi)) |E|^2 at the selected frequency: the
        engine's (re-quantised) sigma_e table, the continuous chi of the poles, the centre phasors; 0 on PEC cells."""
        if any(isinstance(region[0], AxisPole) for region in physics.dispersive_regions):
            total = None
            for component in COMPONENTS:
                term = (self._loss_conductivity(physics, cut, component[1]) * DTYPE(0.5)
                        * (self.xp.abs(self.phasor(component, cut)) ** 2).astype(DTYPE, copy=False))
                total = term if total is None else total + term
            return total
        return self._loss_conductivity(physics, cut) * DTYPE(0.5) * self.e_intensity(cut)

    def _loss_conductivity(self, physics, cut, axis=None):
        """float32 sigma_e - omega eps0 Im chi [S/m] of the window cells (or one window plane, as phasor); axis: as E
        along it sees them (None: every component alike, no AxisPole)."""
        engine = physics.engine
        selection = list(self.window)
        if cut is not None:
            axis, index = cut
            selection[axis] = self.window[axis].start + int(index)   # an integer drops the axis
        selection = tuple(selection)
        ids = engine.material_id[selection]
        pec = engine.table_eps_z[ids] < 0
        loss = self.xp.where(pec, DTYPE(0.0), engine.table_sigma[ids]).astype(DTYPE)
        omega = self.omega
        grid_shape = engine.material_id.shape
        regions = physics.dispersive_regions if axis is None else poles_along(physics.dispersive_regions, axis)
        for pole, box, mask in regions:
            weight = -omega * EPS0 * complex(pole.susceptibility(omega)).imag
            if weight == 0.0:
                continue
            target, source = [], []
            for index, wanted in enumerate(selection):
                box_start = box[index].start or 0
                box_stop = grid_shape[index] if box[index].stop is None else box[index].stop
                if isinstance(wanted, int):
                    if not box_start <= wanted < box_stop:
                        break
                    source.append(wanted - box_start)
                    continue
                lower, upper = max(wanted.start, box_start), min(wanted.stop, box_stop)
                if lower >= upper:
                    break
                target.append(slice(lower - wanted.start, upper - wanted.start))
                source.append(slice(lower - box_start, upper - box_start))
            else:
                loss[tuple(target)] += DTYPE(weight) * mask[tuple(source)]
        loss[pec] = DTYPE(0.0)   # pole regions overlapping a pec_domain: no loss inside the metal
        return loss


def _plane(array, axis, index):
    """View of one plane of a 3D array: index along axis (the axis dropped)."""
    return array[(slice(None),) * axis + (int(index),)]
