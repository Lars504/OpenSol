"""Adjoint gradient of em_fdtd_3d (inverse design): mode-power objectives at a list of wavelengths, one forward pulse
and one adjoint pulse per objective port and direction whatever the number of wavelengths, dJ/d eps per cell, and
DesignAdjoint3D, the optimization hooks of EMPhysics3D."""
# Model (exp(+j omega t); true phasors: E sampled at n dt, H at (n + 1/2) dt; W = (2 / dt) sin(omega dt / 2), the symbol
# of the leap-frog time difference). Per E face f and H edge e, with sources J, M:
#   j W eps0 eps_f E_f = (C_h H)_f - J_f,      j W mu0 mu_e H_e = -(C_e E)_e - M_e.
# V_f, V_e = cell x dual lengths of the sample (half the dual length on a mirror plane) give V_f (C_h)_fe = V_e
# (C_e)_ef. Rows scaled by V_f and -V_e make the operator A complex symmetric, with the right-hand side
# [-V_f J; +V_e M]; sigma_e, sigma_m (their semi-implicit factor cos(omega dt / 2) is common to a sample) and poles
# stay on its diagonal, and the CPML stretches enter as volumes. A Bloch phase would break the symmetry: refused.
# Objective: the amplitude of a ModeMonitor3D is linear, L = sum_f a_f E_f + sum_e b_e H_e (monitor_weights; the module
# header of mode_ports3d has the overlaps). Solving A lambda = [a; b] is an ordinary run with J_f = -a_f / V_f and M_e =
# +b_e / V_e, i.e. per step (s: the adjoint pulse)
#   E_f += cb_f (a_f / V_f) s(t + dt/2),      H_e -= db_e (b_e / V_e) s(t),
# and dL = -lambda^T dA E = -sum_f lambda_f V_f j W eps0 E_f d eps_f. With the launched spectrum S (sampled_waveform_
# spectrum on the DFT grid), A = L / S and p = ModeMonitor3D.power_factors, the fraction of the source power P is
#   T = p |A|^2 / (2 P),      dT / d eps_f = (p / P) Re[ conj(A) (-j W eps0) V_f lambda_f E_f / S ].
# A face reads the width-weighted mean of its two cells, eps_f = wl_f eps_c + wu_f eps_(c+1): the transposed mean sends
# G_f back to both; the ghost cell behind a mirror plane is the inner cell itself (design_index3d).
# All wavelengths in one adjoint pulse: the port weights w_l = (a, b)(omega_l) differ from wavelength to wavelength, so
# the pulse is a sum over orders p of a fixed profile P_p times the p-th derivative of the gaussian envelope (carriers
# sin and cos: real and imaginary part). Its spectrum relative to order 0 is M_lp = S_p(omega_l) / S_0(omega_l) (close
# to (j (omega_l - omega_0) tau)^p), a polynomial in omega, and P solves sum_p M_lp P_p = g_l w_l in least squares, g_l
# = +-1 the continuous sign of the mode (port_sweep3d.mode_signs), which is divided out again.
# How exact: this is the gradient of the discrete model, not of Maxwell's equations. It misses what the pulses leave out
# (field left at auto_shutoff), DFT decimation, float32 round-off of the fields and the residual of the profile fit
# (PROFILE_RESIDUAL aimed at, PROFILE_WARN reported; 0 up to MAX_ORDERS wavelengths). Held fixed: the port modes, the
# source calibration (so design cells must keep off those layers) and P, which is exact at the carrier wavelength only.
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import C0, DTYPE, EPS0
from ...core.sources import GaussianPulse, sampled_waveform_spectrum
from ..em.adjoint import EpsSensitivity
from ..em.monitors import _REAL_KERNELS, _BoxDFTBatch, _dft_phase, _dft_snapshot, dft_sample_interval
from ..em.results import _normalizing_spectrum
from .boundaries3d import AXES, mirror_planes
from .harmonic3d import COMPONENTS
from .mode_ports3d import (MODE_DIRECTIONS, ModeMonitor3D, ModeSource3D, _mode_port_pair_3d, plane_coefficients,
                           plane_pair_launch, port_axes)
from .port_sweep3d import _WindowEnergy, mode_signs, reset_engine, reset_monitor

MAX_ORDERS = 5                 # envelope derivatives 0 .. 4 of the adjoint pulse
PROFILE_RESIDUAL = 1e-3        # relative misfit of the port profiles that ends the search for the number of orders
PROFILE_WARN = 1e-2            # misfit with every order that is reported
_PULSE_CUT = 4.5               # half length of the adjoint pulse in envelope widths (GaussianPulse t0_factor)
# relative bandwidth of the adjoint pulse unless its wavelengths span more: a wider pulse also charges the port
# statically (~2 exp(-1 / bandwidth^2)), a field that never decays
_MAX_BANDWIDTH = 0.2
_PULSE_CHUNKS = 25             # energy checks over the length of a source pulse
_MIN_CHUNK_STEPS = 20
DEFAULT_AUTO_SHUTOFF = 1e-6
NOT_IN_OPTIMIZATION = 'the adjoint gradient of em_fdtd_3d'


# ---- objective ----
class ModePowerObjective3D:
    """Power fraction T of the source carried by the mode of mode_monitor `port` toward `direction`, at `wavelengths`
    [m] (None: the monitor's): J term sum_l weight T_l, or with a target sum_l -weight (T_l - target)^2."""

    unit = '1'
    quantity = 'mode_power'

    def __init__(self, label, port, direction='positive', weight=1.0, wavelengths=None, target=None):
        self.label, self.port = str(label), str(port)
        if direction not in MODE_DIRECTIONS:
            raise ValueError(f"objective '{label}': direction must be one of {MODE_DIRECTIONS}, got {direction!r}")
        self.direction = direction
        self.weight = float(weight)
        if not math.isfinite(self.weight):
            raise ValueError(f"objective '{label}': weight must be finite, got {weight!r}")
        self.target = None if target is None else float(target)
        if self.target is not None and not 0.0 <= self.target <= 1.0:
            raise ValueError(f"objective '{label}': target must be a power fraction in [0, 1], got {target!r}")
        self.wavelengths = None
        if wavelengths is not None and len(wavelengths):
            values = np.asarray(wavelengths, dtype=np.float64)
            if values.ndim != 1 or not np.all(np.isfinite(values) & (values > 0.0)):
                raise ValueError(f"objective '{label}': wavelengths must be finite values > 0 [m], got {wavelengths!r}")
            if np.unique(values).size != values.size:
                raise ValueError(f"objective '{label}': repeated wavelengths {values.tolist()}")
            self.wavelengths = values
        self.recorded = None   # (frequencies, T) of the last finished evaluation of an optimization

    def term(self, values) -> tuple:
        """(J term per wavelength, its derivative by T) of the power fractions."""
        if self.target is None:
            return self.weight * values, np.full(values.shape, self.weight)
        return -self.weight * (values - self.target) ** 2, -2.0 * self.weight * (values - self.target)


# ---- samples and volumes ----
def dual_lengths(engine, axis) -> np.ndarray:
    """(n,) distance [m] between the two cell centres across each hi face along axis, halved on a mirror plane (the
    model's own half of it): the length of V_f / V_e along the axis a sample is staggered in."""
    widths = np.asarray(engine.widths[axis], dtype=np.float64)
    lengths = 0.5 * (widths + np.roll(widths, -1))
    if not engine.periodic[axis]:
        lengths[-1] = 0.5 * widths[-1]
    for plane_axis, _, _, _, plane_face in mirror_planes(engine.config, engine.domain.physical_window()):
        if plane_axis == axis:
            lengths[plane_face] *= 0.5
    return lengths


def face_box(box, axis) -> tuple:
    """Grid box of the E faces along `axis` that read a cell of `box` (its hi faces and the lo faces of the first
    layer; a box at the grid edge has no lo faces)."""
    faces = list(box)
    faces[axis] = slice(max(box[axis].start - 1, 0), box[axis].stop)
    return tuple(faces)


class BoxSpectra3D:
    """Running DFT (complex64) of the three E components on the faces of grid boxes at `frequencies`; spectra(index) ->
    {component: (n_f, *face box)} of box `index`. sample_interval: set by the owner."""

    def __init__(self, engine, boxes, frequencies):
        xp = self.xp = engine.xp
        self.boxes = [tuple(box) for box in boxes]
        self.frequencies = np.asarray(frequencies, dtype=np.float64)
        self.dt = float(engine.dt)
        self.sample_interval = 1
        self._faces = [{name: face_box(box, axis) for axis, name in enumerate(COMPONENTS)} for box in self.boxes]
        self._spectra = [{name: xp.zeros((self.frequencies.size, *(part.stop - part.start for part in faces)),
                                         dtype=np.complex64) for name, faces in by_name.items()}
                         for by_name in self._faces]
        self._omega = xp.asarray(2.0 * np.pi * self.frequencies)
        self._phases = xp.empty(self.frequencies.size, dtype=np.complex64)
        self._batch = _BoxDFTBatch(self.frequencies.size, self._omega, xp)

    def reset(self):
        self._batch.pending = 0
        for by_name in self._spectra:
            for spectrum in by_name.values():
                spectrum.fill(0)

    def update(self, fields, t):
        weight = self.dt * self.sample_interval
        if self._batch.bind(fields, self._terms):
            self._batch.add({'e': t}, weight)
            return
        _dft_phase(self._omega, t, weight, self._phases)
        phases = self._phases[:, None, None, None]
        for faces, spectra in zip(self._faces, self._spectra):
            for name in COMPONENTS:
                _REAL_KERNELS[0](getattr(fields, name)[faces[name]][None], phases, spectra[name])

    def _terms(self, fields):
        return [((index, name), spectra[name], _dft_snapshot, (getattr(fields, name)[faces[name]],), 'e', None, False)
                for index, (faces, spectra) in enumerate(zip(self._faces, self._spectra)) for name in COMPONENTS]

    def spectra(self, index) -> dict:
        self._batch.flush()
        return self._spectra[index]


def cell_permittivity_gradient(engine, box, forward, adjoint, factors) -> np.ndarray:
    """Host float64 (3, *box): sum over the frequencies l of d J / d eps_xx, d eps_yy, d eps_zz of every cell of a grid
    box, from the E spectra of a forward and an adjoint run on its faces ({component: (n_f, *face_box)}, BoxSpectra3D)
    and the complex factors (n_f,): dJ / d eps_f = Re(factors_l V_f forward_f adjoint_f), then the transposed face mean
    (module header). Any parametrisation of eps chains onto it (densities, moving boundaries). Needs lossless-PEC-free
    neighbours: a face beside a PEC cell reads the other cell alone."""
    window = engine.domain.physical_window()
    gradient = np.empty((3, *(part.stop - part.start for part in box)), dtype=np.float64)
    for axis, name in enumerate(COMPONENTS):
        faces = face_box(box, axis)
        lengths = [(dual_lengths(engine, other) if other == axis else engine.widths[other])[faces[other]]
                   for other in range(3)]
        unit = math.prod(float(np.max(values)) for values in lengths)   # keeps the float32 products in range
        total = engine.xp.zeros(tuple(part.stop - part.start for part in faces), dtype=np.float64)
        for index, factor in enumerate(np.asarray(factors, dtype=np.complex128) * unit):
            if factor != 0.0:
                product = forward[name][index] * adjoint[name][index]
                total += float(factor.real) * product.real - float(factor.imag) * product.imag
        volumes = np.multiply.outer(np.multiply.outer(*lengths[:2]), lengths[2]) / unit
        on_faces = np.moveaxis(np.asarray(to_host(total), dtype=np.float64) * volumes, axis, 0)
        lower, upper = (np.asarray(to_host(share), dtype=np.float64) for share in engine.shares[axis])
        cells, first = box[axis], faces[axis].start
        rows = np.arange(cells.start, cells.stop)
        own = on_faces[rows - first] * lower[rows][:, None, None]
        behind = rows[rows > first] if first == cells.start else rows   # no lo face at the grid edge
        own[behind - cells.start] += on_faces[behind - 1 - first] * upper[behind - 1][:, None, None]
        for plane_axis, _, ghost, inner, plane_face in mirror_planes(engine.config, window):
            if plane_axis == axis and cells.start <= inner < cells.stop:   # the ghost's share is the inner cell's too
                share = lower if ghost < inner else upper
                own[inner - cells.start] += on_faces[plane_face - first] * share[plane_face]
        gradient[axis] = np.moveaxis(own, 0, axis)
    return gradient


# ---- adjoint source ----
class EnvelopePulse:
    """Order p derivative (by u = (t - t0) / tau) of a gaussian pulse envelope on its sin / cos carriers, 0 outside
    |u| <= _PULSE_CUT; its spectrum is close to (j (omega - omega_0) tau)^p that of order 0."""

    def __init__(self, base, order):
        self.f0, self.tau, self.t0 = float(base.f0), float(base.tau), _PULSE_CUT * float(base.tau)
        self.bandwidth, self.order = float(base.bandwidth), int(order)
        polynomial = np.polynomial.Polynomial([1.0])
        for _ in range(self.order):   # (q exp(-u^2))' = (q' - 2 u q) exp(-u^2)
            polynomial = polynomial.deriv() - np.polynomial.Polynomial([0.0, 2.0]) * polynomial
        self._coefficients = [float(value) for value in polynomial.coef[::-1]]

    def _envelope(self, u):
        value = 0.0
        for coefficient in self._coefficients:
            value = value * u + coefficient
        return value

    def __call__(self, times):
        """The sin part at an array of times [s] (spectra: sampled_waveform_spectrum)."""
        u = (np.asarray(times, dtype=np.float64) - self.t0) / self.tau
        inside = np.abs(u) <= _PULSE_CUT
        return np.where(inside, self._envelope(u) * np.exp(-u ** 2), 0.0) * np.sin(2.0 * np.pi * self.f0 * self.tau * u)

    def signals(self, t) -> tuple:
        """(sin part, cos part) at one time [s]."""
        u = (t - self.t0) / self.tau
        if abs(u) > _PULSE_CUT:
            return 0.0, 0.0
        value, phase = self._envelope(u) * math.exp(-u * u), 2.0 * math.pi * self.f0 * self.tau * u
        return value * math.sin(phase), value * math.cos(phase)

    @property
    def duration(self) -> float:
        return 2.0 * self.t0

    def spectral_limit(self) -> float:
        """Frequency [Hz] above which the spectrum stays below ~1e-6 of its peak (GaussianPulse's limit is order 0)."""
        return self.f0 * (1.0 + (3.72 + 0.25 * self.order) * self.bandwidth)


def monitor_weights(monitor, direction) -> tuple:
    """((u0, v0), {component: complex128 (n_f, n_u, n_v)}) of the linear form of ModeMonitor3D.amplitudes()[direction]:
    A = sum a E(layer edge - 1) + sum a E(layer edge) + sum b H(layer edge - 1), true phasors, planes in port order
    from the transverse cells (u0, v0); rows no monitor sample uses are 0."""
    if not monitor.solved:
        raise ValueError(f'{monitor.label}: the port modes are not solved yet')
    u, v = port_axes(monitor.normal_axis)
    pairs = monitor.plane.pairs
    rows = [{pair['face_axis']: pair['face_slice'], pair['cell_axis']: pair['cell_slice']} for pair in pairs]
    start = {axis: min(row[axis].start for row in rows) for axis in (u, v)}
    stop = {axis: max(row[axis].stop for row in rows) for axis in (u, v)}
    shape = (monitor.frequencies.size, stop[u] - start[u], stop[v] - start[v])
    weights = {kind + AXES[axis]: np.zeros(shape, dtype=np.complex128) for kind in 'eh' for axis in (u, v)}
    sign = 1.0 if direction == 'positive' else -1.0
    for index, (mode, test, beta) in enumerate(zip(monitor.modes, monitor.test_modes, monitor.betas)):
        samples, norm_e, norm_h = [], 0j, 0j
        for pair in pairs:
            mode_e, mode_h = monitor._mode_samples(mode, pair)
            test_e, test_h = monitor._mode_samples(test, pair)
            area = pair['sign'] * pair['area']
            norm_e += np.sum(mode_e * test_h * area)
            norm_h += np.sum(test_e * mode_h * area)
            samples.append((test_h * area, test_e * area))
        norm_e *= np.cos(0.5 * beta * monitor.spacing)
        for pair, row, (from_h, from_e) in zip(pairs, rows, samples):
            part = (index, slice(row[u].start - start[u], row[u].stop - start[u]),
                    slice(row[v].start - start[v], row[v].stop - start[v]))
            order = (lambda values: values) if u < v else np.transpose   # samples follow the grid axis order
            weights[pair['e']][part] = order(0.25 * from_h / norm_e)     # half of the sum, mean of the two layers
            weights[pair['h']][part] = order(sign * 0.5 * from_e / norm_h)
    return (start[u], start[v]), weights


class AdjointModeSource3D:
    """The adjoint pulse of one mode monitor and direction (module header) as an engine source; normalisation(f, n_step,
    m) divides its response into lambda per unit of the monitor amplitude. residual: the profile misfit left."""

    def __init__(self, physics, monitor, direction, base):
        engine = physics.engine
        self.physics, self.monitor, self.direction = physics, monitor, direction
        self.label = f'adjoint source of {monitor.label}'
        self.normal_axis = monitor.normal_axis
        self.dt = float(engine.dt)
        self._signs = mode_signs(monitor)
        self._origin, weights = monitor_weights(monitor, direction)
        profiles, orders, self.residual = self._fit(weights, base)
        self.pulses = [EnvelopePulse(base, order) for order in range(orders)]
        self.temporal = self.pulses[-1]    # the widest spectrum (dft_sample_interval)
        u, v = port_axes(self.normal_axis)
        widths = engine.widths[self.normal_axis]
        spans = {axis: slice(first, first + count) for axis, first, count in
                 zip((u, v), self._origin, profiles['e' + AXES[u]].shape[1:])}

        def across(component):
            """(n_u, n_v) transverse part of the sample volumes: staggered along the E component of the pair."""
            staggered = AXES.index(component[1]) if component[0] == 'e' else (v if component[1] == AXES[u] else u)
            return np.outer(*((dual_lengths(engine, axis) if axis == staggered else engine.widths[axis])[spans[axis]]
                              for axis in (u, v)))

        def planes(kind, order, key_of):
            entries = []
            for axis in (u, v):
                values = profiles[kind + AXES[axis]][order] / across(kind + AXES[axis])
                entries.append((kind + AXES[axis], key_of(axis), *(engine.xp.ascontiguousarray(engine.xp.asarray(
                    part, dtype=DTYPE)) for part in (values.real, values.imag))))
            return entries

        extents = profiles['e' + AXES[u]].shape[1:]
        edge, h_layer = monitor.edge, monitor.edge - 1
        coefficients = {layer: plane_coefficients(engine, self.normal_axis, layer, h_layer, self._origin, extents)
                        for layer in (edge - 1, edge)}
        self._launches = {'e': [], 'h': []}   # (order, factor, grid, block, args)
        for order in range(orders):
            electric = planes('e', order, lambda axis: 'cb_u' if axis == u else 'cb_v')
            for layer in (edge - 1, edge):
                self._add(engine, 'e', order, 1.0 / float(widths[layer]), layer, electric, coefficients[layer])
            magnetic = planes('h', order, lambda axis: 'db')
            self._add(engine, 'h', order, -1.0 / float(monitor.spacing), h_layer, magnetic, coefficients[edge])

    def _add(self, engine, kind, order, factor, layer, entries, coefficients):
        incident = [(component, layer, key, real, imag) for component, key, real, imag in entries]
        self._launches[kind].append((order, factor, *plane_pair_launch(
            engine.fields, incident, coefficients, kind, self.normal_axis, self.label, self._origin)))

    def _fit(self, weights, base):
        """({component: (orders, n_u, n_v) profiles}, orders, residual) of the least-squares fit (module header), the E
        and H parts scaled to equal size."""
        frequencies = self.monitor.frequencies
        steps = int(math.ceil(2.0 * _PULSE_CUT * base.tau / self.dt)) + 1
        largest = min(MAX_ORDERS, frequencies.size)
        spectra = np.array([sampled_waveform_spectrum(EnvelopePulse(base, order), self.dt, frequencies, 0, steps)
                            for order in range(largest)]).T   # (n_f, orders)
        ratios = spectra / spectra[:, :1]
        parts, scales = [], []
        for kind in 'eh':
            names = [name for name in weights if name[0] == kind]
            block = np.concatenate([weights[name].reshape(frequencies.size, -1) for name in names], axis=1)
            scales.append(float(np.linalg.norm(block)))
            parts.append(block * self._signs[:, None] / scales[-1])
        for orders in range(1, largest + 1):
            solved = [np.linalg.lstsq(ratios[:, :orders], part, rcond=None)[0] for part in parts]
            residual = max(float(np.max(np.linalg.norm(ratios[:, :orders] @ solution - part, axis=1)
                                        / np.linalg.norm(part, axis=1))) for solution, part in zip(solved, parts))
            if residual <= PROFILE_RESIDUAL:
                break
        profiles = {}
        for kind, scale, solution in zip('eh', scales, solved):
            names = [name for name in weights if name[0] == kind]
            for name, block in zip(names, np.split(solution * scale, len(names), axis=1)):
                profiles[name] = block.reshape((orders, *weights[name].shape[1:]))
        return profiles, orders, residual

    @property
    def duration(self) -> float:
        return self.temporal.duration

    def inject_magnetic(self, fields, t):
        self._inject('h', t)

    def inject(self, fields, t):
        self._inject('e', t)

    def _inject(self, kind, t):
        if t > self.duration:
            return
        signals = [pulse.signals(t) for pulse in self.pulses]
        for order, factor, grid, block, args in self._launches[kind]:
            signal, quadrature = signals[order]
            _mode_port_pair_3d(grid, block, (*args, DTYPE(factor * signal), DTYPE(factor * quadrature)))

    def normalisation(self, n_step, sample_interval) -> np.ndarray:
        """(n_f,) complex128 factors turning the run's E spectra at the monitor frequencies into lambda."""
        spectrum = sampled_waveform_spectrum(self.pulses[0], self.dt, self.monitor.frequencies, 1, n_step,
                                             sample_interval)
        return self._signs / spectrum


# ---- design run ----
class _ObjectivePort:
    """One adjoint run: a mode monitor and direction with every objective reading it."""

    def __init__(self, monitor, direction, members):
        self.monitor, self.direction = monitor, direction
        # [(objective, its indices into monitor.frequencies)]
        self.members = [(objective, np.array([int(np.argmin(np.abs(monitor.frequencies - value)))
                                              for value in frequencies])) for objective, frequencies in members]
        self.source = None


class BoxValues:
    """Values known on grid boxes only: items [(region, host array of its box)]; [box] gives those of one region
    (DesignRegion.gather)."""

    def __init__(self, items):
        self.items = list(items)

    def __getitem__(self, box):
        for region, values in self.items:
            if region.box == box:
                return values
        raise KeyError(f'no design region has the box {box}')

    def painted(self, selection, xp):
        """float32 array of module xp over a grid selection (slices; an integer drops its axis), 0 off the design."""
        shape = tuple(part.stop - part.start for part in selection if isinstance(part, slice))
        result = np.zeros(shape, dtype=DTYPE)
        for region, values in self.items:
            target, source = [], []
            for wanted, cells in zip(selection, region.box):
                if not isinstance(wanted, slice):
                    if not cells.start <= wanted < cells.stop:
                        break
                    source.append(wanted - cells.start)
                    continue
                start, stop = max(wanted.start, cells.start), min(wanted.stop, cells.stop)
                if start >= stop:
                    break
                target.append(slice(start - wanted.start, stop - wanted.start))
                source.append(slice(start - cells.start, stop - cells.start))
            else:
                np.copyto(result[tuple(target)], values[tuple(source)].astype(DTYPE),
                          where=region.host_mask[tuple(source)])
        return xp.asarray(result)


class DesignAdjoint3D:
    """Design regions and objectives of an EMPhysics3D and the pulse runs of an optimization evaluation (solve). Each
    run starts from zero fields; the materials of the other cells, the port modes and the CPML are set up once."""

    def __init__(self, physics):
        self.physics = physics
        self.regions = []
        self.objectives = []
        self.ports = None          # [_ObjectivePort] once bound
        self.auto_shutoff = DEFAULT_AUTO_SHUTOFF
        self.max_duration = None   # s per pulse (None: only the shutoff ends it)
        self.checkpoint = None     # called with a text between chunks of steps; may raise to stop
        self.sensitivity = None    # EpsSensitivity of the last finished evaluation
        self.records = []          # [{'run', 'steps', 'stop_reason', 'energy_ratio'}] of the last evaluation
        self.changed_arrays = set()   # material arrays written since the last evaluation
        self.fields_empty = False  # the Yee fields are 0 after an evaluation (no use in copying them to snapshots)
        self._forward = self._adjoint = self._energy = None
        self._steps = {}           # run -> most steps taken so far: J is then one function of the design
        self._finished = (0, 0.0)  # (step count, time) of the last finished forward run
        self._limit_reported = False

    # ---- build ----
    def add_region(self, region):
        if any(region.overlaps(other) for other in self.regions):
            raise ValueError('design regions of one physics must not share cells')
        self.regions.append(region)

    def add_objective(self, objective):
        if self.ports is not None:
            raise RuntimeError('objectives are added before the physics is finalized')
        if any(other.label == objective.label for other in self.objectives):
            raise ValueError(f"repeated objective label '{objective.label}'")
        self.objectives.append(objective)

    def bind(self) -> None:
        """Find the objectives' mode monitors (once, before the port modes are solved); an objective with other
        wavelengths than its monitor gets one of its own on the same plane."""
        if self.ports is not None:
            return
        physics = self.physics
        by_name = {monitor.feature_name: monitor for monitor in physics.monitors
                   if isinstance(monitor, ModeMonitor3D) and monitor.feature_name is not None}
        groups = {}
        for objective in self.objectives:
            monitor = by_name.get(objective.port)
            if monitor is None:
                raise ValueError(f"objective '{objective.label}': no mode_monitor named {objective.port!r} in this "
                                 f"physics (mode monitors: {', '.join(by_name) or 'none'})")
            frequencies = monitor.frequencies if objective.wavelengths is None else C0 / objective.wavelengths
            key = (monitor.normal_axis, monitor.edge, monitor.span, monitor.mode_number, objective.direction)
            groups.setdefault(key, (monitor, []))[1].append((objective, frequencies))
        self.ports = []
        for (axis, edge, span, number, direction), (monitor, members) in groups.items():
            wanted = np.sort(np.concatenate([frequencies for _, frequencies in members]))
            wanted = wanted[np.concatenate(([True], np.diff(wanted) > 1e-9 * wanted[1:]))]
            own = np.sort(monitor.frequencies)
            if own.shape != wanted.shape or not np.allclose(own, wanted, rtol=1e-9, atol=0.0):
                monitor = ModeMonitor3D(physics, axis, edge, monitor.plane.bounds, wanted, number,
                                        f'design wavelengths of {monitor.label}', span)
                physics.monitors.append(monitor)
            self.ports.append(_ObjectivePort(monitor, direction, members))

    # ---- objective values ----
    def _source(self) -> ModeSource3D:
        sources = list(self.physics.sources)
        if len(sources) != 1 or not isinstance(sources[0], ModeSource3D):
            raise ValueError('the objectives of em_fdtd_3d are fractions of the power of one mode source: the physics '
                             f'needs exactly one source, a mode_source (it has {len(sources)} source(s))')
        return sources[0]

    def _port_powers(self, port) -> tuple:
        """(T (n_f,), dT / d conj-factor (p / P) conj(A) (n_f,), valid) of a port after a forward run."""
        source, monitor = self._source(), port.monitor
        spectrum, valid = _normalizing_spectrum(source, self.physics, monitor.frequencies, monitor.sample_interval)
        safe = np.where(valid, spectrum, 1.0)
        amplitude = dict(zip(MODE_DIRECTIONS, monitor.amplitudes()))[port.direction] / safe
        share = np.asarray(monitor.power_factors(), dtype=np.float64) / source.power
        return 0.5 * share * np.abs(amplitude) ** 2, share * np.conj(amplitude), valid

    def objective_values(self, objective) -> tuple:
        """(frequencies, T) of an objective: the last finished optimization evaluation, else (another study) from its
        monitor's spectra now; NaN outside the pulse spectrum."""
        if objective.recorded is not None:
            return objective.recorded
        if self.ports is None or self.physics.engine.n_step == 0:
            raise ValueError(f"objective '{objective.label}': nothing measured yet (run a study first)")
        port, indices = next((port, indices) for port in self.ports for member, indices in port.members
                             if member is objective)
        values, _, valid = self._port_powers(port)
        return port.monitor.frequencies[indices], np.where(valid, values, np.nan)[indices]

    # ---- evaluation ----
    def solve(self) -> EpsSensitivity:
        """J and dJ/d eps of the regions' current densities: the design entries of the material tables, one forward
        pulse and one adjoint pulse per objective port. A run stopped by the checkpoint leaves the last finished
        sensitivity and objective values."""
        physics, engine = self.physics, self.physics.engine
        self._prepare()
        engine.refresh_design()
        self.changed_arrays.clear()
        physics._materials_dirty = False
        self.records = []
        try:
            objective, gradients, recorded = self._evaluate()
        except BaseException:
            if not self.records:   # inside the forward pulse: its spectra are normalised by the part that ran
                self._finished = (engine.n_step, engine.time)
            physics.runtime_warnings.append('an optimization evaluation stopped inside a pulse: the monitor spectra '
                                            'belong to an unfinished run of a trial design')
            self._clear_fields()
            raise
        for item, values in recorded:
            item.recorded = values
        self._clear_fields()
        self.sensitivity = self._assemble(objective, gradients)
        return self.sensitivity

    def _clear_fields(self):
        """Zero fields (an adjoint run's would mislead), with the forward run's step count for the spectra's source
        normalisation."""
        reset_engine(self.physics.engine)
        self.physics.engine.n_step, self.physics.engine.time = self._finished
        self.fields_empty = True

    def _evaluate(self) -> tuple:
        physics, engine, source = self.physics, self.physics.engine, self._source()
        monitors = [monitor for monitor in physics.monitors if hasattr(monitor, 'update')]
        self._run('forward', [source], [*monitors, self._forward], float(source.temporal.duration))
        self._finished = (engine.n_step, engine.time)
        launched = _normalizing_spectrum(source, physics, self._forward.frequencies, self._forward.sample_interval)[0]
        time_symbol = 2.0 / engine.dt * np.sin(np.pi * self._forward.frequencies * engine.dt)   # W
        objective, recorded, slopes = 0.0, [], []
        for port in self.ports:
            values, share, _ = self._port_powers(port)
            slope = np.zeros(values.size)
            for item, indices in port.members:
                terms, derivative = item.term(values[indices])
                objective += float(np.sum(terms))
                np.add.at(slope, indices, derivative)
                recorded.append((item, (port.monitor.frequencies[indices].copy(), values[indices].copy())))
            slopes.append(slope * share)
        gradients = [np.zeros((3, *region.host_mask.shape)) for region in self.regions]
        for number, (port, slope) in enumerate(zip(self.ports, slopes), start=1):
            if not np.any(slope):
                continue
            self._run(f'adjoint {number}', [port.source], [self._adjoint], port.source.duration)
            position = self._positions(port)
            factors = np.zeros(self._forward.frequencies.size, dtype=np.complex128)
            factors[position] = (slope * port.source.normalisation(engine.n_step, self._adjoint.sample_interval)
                                 * (-1j * EPS0 * time_symbol[position]) / launched[position])
            for index, region in enumerate(self.regions):
                gradients[index] += cell_permittivity_gradient(engine, region.box, self._forward.spectra(index),
                                                               self._adjoint.spectra(index), factors)
        return objective, gradients, recorded

    def _positions(self, port) -> np.ndarray:
        """Indices of a port's frequencies among those of the design spectra."""
        return np.array([int(np.argmin(np.abs(self._forward.frequencies - value)))
                         for value in port.monitor.frequencies])

    def _assemble(self, objective, gradients) -> EpsSensitivity:
        """EpsSensitivity with one BoxValues per allocated permittivity array (eps_r: E_z and the components without an
        array of their own) and their sum per cell volume as density."""
        arrays = self.physics.permittivity_arrays
        owners = {'eps_r': [2]}
        for axis, name in ((0, 'eps_xx'), (1, 'eps_yy')):
            owners.setdefault(name if name in arrays else 'eps_r', []).append(axis)
        cell_gradients = {name: BoxValues([(region, np.sum(gradient[axes], axis=0))
                                           for region, gradient in zip(self.regions, gradients)])
                          for name, axes in owners.items()}
        density = []
        for region, gradient in zip(self.regions, gradients):
            dx, dy, dz = (np.asarray(widths)[part] for widths, part in zip(self.physics.engine.widths, region.box))
            density.append((region, np.sum(gradient, axis=0) / np.multiply.outer(np.multiply.outer(dx, dy), dz)))
        omega = 2.0 * math.pi * float(self._source().temporal.f0)
        return EpsSensitivity(float(objective), omega, cell_gradients, BoxValues(density))

    # ---- pulses ----
    def _run(self, name, sources, monitors, source_end) -> None:
        """One pulse from zero fields and records until the window's field energy fell below auto_shutoff x its peak
        after the source ended, at least as long as the longest earlier run of this name, or max_duration. Chunks of a
        fixed number of steps, so that the same design gives the same J."""
        physics, engine = self.physics, self.physics.engine
        self.fields_empty = False
        reset_engine(engine)
        for monitor in monitors:
            if isinstance(monitor, BoxSpectra3D):
                monitor.reset()
            else:
                reset_monitor(monitor)
        dt = float(engine.dt)
        source_steps = int(math.ceil(source_end / dt))
        chunk = max(_MIN_CHUNK_STEPS, source_steps // _PULSE_CHUNKS)
        limit = math.inf if self.max_duration is None else int(math.ceil(self.max_duration / dt))
        least = max(source_steps, self._steps.get(name, 0))
        peak = ratio = 0.0
        stop = None
        while stop is None:
            if self.checkpoint is not None:
                self.checkpoint(f'{name} pulse, step {engine.n_step}, field energy {ratio:.1e} of its peak')
            for _ in range(int(min(chunk, limit - engine.n_step))):
                engine.advance(sources, monitors)
            energy = float(self._energy.field_energy(physics))   # the one host sync per chunk
            if not math.isfinite(energy):
                raise RuntimeError(f'em_fdtd_3d design: the field energy of the {name} pulse became non-finite after '
                                   f'{engine.n_step} steps (unstable time step or material data)')
            peak = max(peak, energy)
            ratio = energy / peak if peak > 0.0 else 0.0
            if engine.n_step >= least and ratio <= self.auto_shutoff:
                stop = 'decayed'
            elif engine.n_step >= limit:
                stop = 'max_duration'
        if peak == 0.0:
            raise RuntimeError(f'em_fdtd_3d design: the {name} pulse put no energy into the window')
        self._steps[name] = max(self._steps.get(name, 0), engine.n_step)
        self.records.append({'run': name, 'steps': engine.n_step, 'stop_reason': stop, 'energy_ratio': ratio})
        if stop == 'max_duration' and not self._limit_reported:
            self._limit_reported = True
            physics.runtime_warnings.append(
                f'max_duration {self.max_duration:.4g} s ended the {name} pulse at {ratio:.2e} of its peak field '
                f'energy, before auto_shutoff {self.auto_shutoff:.3g}: J and its gradient miss the rest of the '
                'ring-down (raise max_duration; later pulses are not reported)')

    # ---- set-up and checks ----
    def _prepare(self) -> None:
        """First evaluation: the checks, the adjoint sources and the design spectra."""
        physics, engine = self.physics, self.physics.engine
        foreign = self.changed_arrays - set(physics.permittivity_arrays)
        if foreign:
            raise RuntimeError(f"em_fdtd_3d design: {', '.join(sorted(foreign))} changed during an optimization, which "
                               'rewrites the permittivity of the design cells only')
        if self._forward is not None:
            return
        if self.ports is None or engine.table_eps_z is None:
            physics.finalize()
        self._check_model()
        source = self._source()
        frequencies = np.unique(np.concatenate([port.monitor.frequencies for port in self.ports]))
        frequencies = frequencies[np.concatenate(([True], np.diff(frequencies) > 1e-9 * frequencies[1:]))]
        _, valid = self._launch_spectrum(source, frequencies)
        if not np.all(valid):
            outside = ', '.join(f'{C0 / value:.4g}' for value in frequencies[~valid])
            raise ValueError(f'objective wavelength(s) {outside} m lie outside the spectrum of the source pulse '
                             '(carrier wavelength and bandwidth of the mode_source)')
        centre = 0.5 * float(frequencies[0] + frequencies[-1])
        base = GaussianPulse(centre, max(min(float(source.temporal.bandwidth), _MAX_BANDWIDTH),
                                         0.5 * float(frequencies[-1] - frequencies[0]) / centre), _PULSE_CUT)
        for port in self.ports:
            port.source = AdjointModeSource3D(physics, port.monitor, port.direction, base)
            if port.source.residual > PROFILE_WARN:
                physics.runtime_warnings.append(
                    f'{port.source.label}: the mode profiles of its {port.monitor.frequencies.size} wavelengths are '
                    f'matched to {port.source.residual:.1%} only, and so is the gradient (narrow the band or use '
                    f'fewer wavelengths; exact up to {MAX_ORDERS})')
        self._energy = _WindowEnergy(physics.domain)
        boxes = [region.box for region in self.regions]
        forward, adjoint = (BoxSpectra3D(engine, boxes, frequencies) for _ in range(2))
        forward.sample_interval = dft_sample_interval(engine.dt, [source], [frequencies])
        adjoint.sample_interval = dft_sample_interval(engine.dt, [port.source for port in self.ports], [frequencies])
        self._forward, self._adjoint = forward, adjoint

    def _launch_spectrum(self, source, frequencies) -> tuple:
        """(S, valid) of the source over its whole pulse, before any run."""
        steps = int(math.ceil(source.temporal.duration / self.physics.engine.dt)) + 1
        spectrum, carrier = (sampled_waveform_spectrum(source.temporal, self.physics.engine.dt, values, 1, steps)
                             for values in (frequencies, [source.temporal.f0]))
        return spectrum, np.abs(spectrum) ** 2 >= 1e-6 * np.abs(carrier[0]) ** 2

    def _check_model(self) -> None:
        """ValueError for a model whose gradient the adjoint does not give (module header)."""
        physics, engine = self.physics, self.physics.engine
        physics._require_single(NOT_IN_OPTIMIZATION)
        physics._require_cartesian(NOT_IN_OPTIMIZATION)
        if not self.regions or not self.objectives:
            raise ValueError('an em_fdtd_3d design run needs a design_region and an adjoint_objective')
        if engine.fields.imag is not None or physics.boundary_config.has_bloch_phase:
            raise ValueError(f'{NOT_IN_OPTIMIZATION} needs Bloch k = 0 (the operator is symmetric only then)')
        if engine.enable_q_accum:
            raise ValueError('absorbed-power accumulation (track_absorption, q_accum) does not work in an '
                             'optimization: its pulses are probes, and the last one is an adjoint field')
        if engine.subpixel_smoothing is not None or physics._conformal_regions:
            raise ValueError(f'{NOT_IN_OPTIMIZATION} does not follow subpixel smoothing or conformal conductors: '
                             'switch them off')
        source = self._source()
        if not isinstance(source.temporal, GaussianPulse):
            raise ValueError('the mode_source of an em_fdtd_3d design run needs a gaussian waveform')
        planes = {(axis, face) for axis, _, _, _, face in mirror_planes(physics.boundary_config,
                                                                       physics.domain.physical_window())}
        for port in self.ports:
            if (port.monitor.normal_axis, port.monitor.edge - 1) in planes:
                raise ValueError(f'{port.monitor.label} lies on a mirror plane: move it inside')
        for region in self.regions:
            for axis, (cells, count) in enumerate(zip(region.box, engine.shape)):
                if engine.periodic[axis] and (cells.start == 0 or cells.stop == count):
                    raise ValueError(f'a design region reaches the periodic faces along {AXES[axis]}: keep one cell '
                                     'between them')
            self._check_layers(region, source.label, source.normal_axis, (source.cell, source.h_layer), source.span)
            for port in self.ports:
                self._check_layers(region, port.monitor.label, port.monitor.normal_axis,
                                   (port.monitor.edge - 1, port.monitor.edge), port.monitor.span)
            self._check_conductors(region)

    @staticmethod
    def _check_layers(region, label, axis, layers, span) -> None:
        """The cell layers of a source or port must not hold design cells (inside its transverse range and one cell
        around): their mode and calibration are held fixed."""
        ranges = [slice(None)] * 3
        for transverse, cut in zip(port_axes(axis), span or (None, None)):
            if cut is not None:
                start = region.box[transverse].start
                ranges[transverse] = slice(max(cut[0] - 1 - start, 0), max(cut[1] + 1 - start, 0))
        for layer in layers:
            if region.box[axis].start <= layer < region.box[axis].stop:
                part = list(ranges)
                part[axis] = layer - region.box[axis].start
                if region.host_mask[tuple(part)].any():
                    raise ValueError(f'a design region reaches the plane of the {label}: its mode is held fixed by '
                                     'the gradient, so keep the design at least one cell away from it')

    def _check_conductors(self, region) -> None:
        """No PEC cell may share a face with a design cell (such a face ignores the mean the gradient transposes)."""
        engine = self.physics.engine
        grown = tuple(slice(max(part.start - 1, 0), min(part.stop + 1, count))
                      for part, count in zip(region.box, engine.shape))
        pec = np.asarray(to_host(engine.material_id[grown] == engine.pec_id), dtype=bool)
        if not pec.any():
            return
        design = np.zeros(pec.shape, dtype=bool)
        design[tuple(slice(part.start - outer.start, part.stop - outer.start)
                     for part, outer in zip(region.box, grown))] = region.host_mask
        beside = design.copy()
        for axis in range(3):
            lower, upper = [slice(None)] * 3, [slice(None)] * 3
            lower[axis], upper[axis] = slice(None, -1), slice(1, None)
            beside[tuple(lower)] |= design[tuple(upper)]
            beside[tuple(upper)] |= design[tuple(lower)]
        if (beside & pec).any():
            raise ValueError('a design region touches a perfect conductor (pec_domain or pec face): keep one cell '
                             'between them')

    def summary(self) -> str:
        """Log text of the last evaluation ('' before one)."""
        if not self.records:
            return ''
        steps = sum(record['steps'] for record in self.records)
        return (f'{len(self.records)} pulse runs, {steps} time steps ('
                + ', '.join(f"{record['run']} {record['steps']} {record['stop_reason']}" for record in self.records)
                + ')')


def mode_power_result(objective, design) -> dict:
    """'xy' result of a ModePowerObjective3D versus vacuum wavelength: series value (power fraction) and weighted (its
    J term)."""
    frequency, values = design.objective_values(objective)
    order = np.argsort(-frequency)   # ascending wavelength
    frequency, values = frequency[order], values[order]
    wavelength = C0 / frequency
    return {'kind': 'xy', 'x': wavelength, 'x_label': 'Wavelength', 'x_unit': 'm', 'y_label': 'Mode power fraction',
            'series': {'value': values, 'weighted': objective.term(values)[0]},
            'series_units': {'value': '1', 'weighted': '1'}, 'frequency': frequency, 'wavelength': wavelength.copy(),
            'quantity': objective.quantity, 'weight': objective.weight, 'unit': objective.unit,
            **({} if objective.target is None else {'target': objective.target})}
