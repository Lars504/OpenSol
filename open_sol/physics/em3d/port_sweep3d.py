"""PortSweep3D: every mode port of an em_fdtd_3d model excited in turn on one build, and the complete S matrix from the
waves its mode monitors read (hooks of the port_sweep study, model.study_port_sweep.PortSweepSolver)."""
# A port = one ModeMonitor3D (plane, mode number, transverse range) and the direction pointing out of the device. Its
# source is made here, never by the user: the same mode and range on a plane a few cells further out, launched inward,
# so axis, mode and direction cannot disagree with the monitor. Between two runs only the state is zeroed (fields, CPML
# psi, pole currents, spectra, clock) and `physics.sources` is cut to the next source: materials, mode solves and the
# step graphs stay (every reset writes in place: the graphs hold the arrays).
# Waves of port i, run j (exp(+j omega t), solver mode of 1 W, phase of its transverse E at the monitor plane):
#   b_ij = sqrt(p_i) a_i(outward direction), a_ij = sqrt(p_i) a_i(inward direction), p_i = ModeMonitor3D.power_factors
# S = B A^-1 (core.sparameters.sparameters_from_waves). a_jj is read at port j's own plane, so S refers to the monitor
# planes: a straight guide gives S21 = exp(-j beta_d d), d between the planes, whatever the source distance, and the
# source spectrum cancels (it only decides which frequencies have signal). A mode's sign is free: it is followed from
# the middle frequency outward, so that S is smooth; the one sign left per port is that of the mode's own phase rule.
import math

import numpy as np

from ...core.model_check import model_check_of
from ...core.sparameters import sparameters_from_waves
from ..em import _make_temporal
from ..em.results import _normalizing_spectrum
from .boundaries3d import AXES
from .harmonic3d import HarmonicAccumulator3D
from .mode_ports3d import MODE_DIRECTIONS, ModeSource3D, _span_cells, port_axes, port_materials
from .monitors3d import DFTPlane3D

DEFAULT_SOURCE_CELLS = 3
PHASE_REFERENCE = ("transverse E of each port's mode at its own mode_monitor plane, for the incoming and the outgoing "
                   'wave (a straight guide between two planes: S21 = exp(-j beta d))')
_GUIDE_RTOL = 1e-2           # port layers whose permittivity differs by more than this (of the largest) are no guide
_DEGENERATE_RTOL = 1e-5      # two modes of one plane closer than this in beta^2 mix arbitrarily
_RECIPROCITY_WARN = 0.05     # max |S - S^T| / max |S| above this warns
_POWER_WARN = 0.02           # a column's power sum above 1 + this warns
_TERMINATION_WARN = 0.3      # a wave entering at another port above this part of the excited one warns


def opposite(direction) -> str:
    return MODE_DIRECTIONS[1 - MODE_DIRECTIONS.index(direction)]


def source_cell(monitor_edge, outward, window_edges, distance_cells=DEFAULT_SOURCE_CELLS):
    """Cell layer of the source of a port whose monitor lies on cell edge monitor_edge: its interface face lies
    distance_cells edges further out, less where the window edge (first, last) is closer (the interface stays one cell
    inside), at least 1; None without room for that."""
    first, last = window_edges
    if outward == 'negative':   # launched toward +: the interface is the lo face of the source cell
        interface = max(int(monitor_edge) - int(distance_cells), first + 1)
        return interface if interface <= monitor_edge - 1 else None
    interface = min(int(monitor_edge) + int(distance_cells), last - 1)
    return interface - 1 if interface >= monitor_edge + 1 else None


def reset_engine(engine) -> None:
    """The FDTD state of a just built engine: every field, CPML and pole array and the absorption windows zeroed in
    place, time and step count 0; materials, coefficients and step graphs stay."""
    for field_set in (engine.fields, engine.fields.imag):
        if field_set is None:
            continue
        for name in ('ex', 'ey', 'ez', 'hx', 'hy', 'hz'):
            getattr(field_set, name).fill(0)
    for layer in (*engine.cpml, *engine.cpml_imag):
        layer.psi_first.fill(0)
        layer.psi_second.fill(0)
    for region in engine.pole_regions:
        arrays = [array for entry in region.drude for array in entry[-1]]
        arrays += [array for entry in region.lorentz for group in entry[-2:] for array in group]
        arrays += [array for currents in region.imag_drude for array in currents]
        arrays += [array for groups in region.imag_lorentz for group in groups for array in group]
        arrays += list(region.work or ())
        for array in arrays:
            array.fill(0)
    engine.host_last_q_accum()   # nothing in flight into the window dropped next
    engine.last_q_accum, engine.last_q_accum_time = None, 0.0
    if engine.q_accum is not None:
        engine.q_accum.fill(0)
    engine.q_accum_time = 0.0
    engine._pole_work_pending = False
    engine.time, engine.n_step = 0.0, 0


def reset_monitor(monitor) -> None:
    """Zero the records of one monitor of EMPhysics3D.monitors in place."""
    stores = getattr(monitor, 'spectrum_stores', None)
    if stores is not None:
        for store in stores:
            store.reset()
    elif isinstance(monitor, DFTPlane3D):
        monitor.reset()
    elif hasattr(monitor, 'clear'):   # FieldProbe
        monitor.clear()
    else:   # a new kind of monitor must say how it starts over: its record would mix the excitations
        raise TypeError(f'port sweep: {type(monitor).__name__} cannot be reset between two excitations')


class _WindowEnergy:
    """HarmonicAccumulator3D.field_energy without its spectra (the measure of the pulse's end)."""

    def __init__(self, domain):
        self.window = domain.physical_window()
        self._widths = tuple(domain.xp.asarray(widths[cells]).reshape(shape)
                             for widths, cells, shape in zip(domain.cell_widths(), self.window,
                                                             ((-1, 1, 1), (1, -1, 1), (1, 1, -1))))

    field_energy = HarmonicAccumulator3D.field_energy


class PortSweep3D:
    """The ports [(mode monitor feature name, outward direction)] of one sparameters feature on an EMPhysics3D and the
    waves measured so far; bind() (EMPhysics3D.finalize) finds the monitors and makes the sources."""

    def __init__(self, physics, ports, wavelength_frequency, bandwidth, source_cells=DEFAULT_SOURCE_CELLS, label='',
                 planes=None):
        self.physics = physics
        self.ports = tuple((str(name), str(direction)) for name, direction in ports)
        if any(direction not in MODE_DIRECTIONS for _, direction in self.ports):
            raise ValueError(f'port sweep: outward directions must be among {MODE_DIRECTIONS}, got {self.ports}')
        self.label = label
        self.source_cells = int(source_cells)
        if self.source_cells < 1:
            raise ValueError(f'port sweep: source distance must be >= 1 cell, got {source_cells!r}')
        self.temporal = _make_temporal('gaussian', float(wavelength_frequency), float(bandwidth))
        self.planes = planes
        self.port_monitors = []
        self.port_sources = []
        self._energy = None
        self._incoming = self._outgoing = self._valid = None   # (f, port, run), (f, port, run), (f, run)
        self._measured = []
        self._assembled = None   # (SParameters, diagnostics) of the runs done so far
        self.pulse_records = []

    @property
    def names(self) -> list:
        return [name for name, _ in self.ports]

    # ---- build ----
    def bind(self) -> None:
        """Find the port monitors and add one source per port to physics.sources (once)."""
        if self.port_sources:
            return
        physics = self.physics
        if physics.sources:
            raise ValueError('port sweep: the physics already has a source; the sweep makes and excites its own port '
                             'sources one at a time (disable the others)')
        by_name = {monitor.feature_name: monitor for monitor in physics.monitors
                   if getattr(monitor, 'feature_name', None) is not None}
        missing = [name for name in self.names if name not in by_name]
        if missing:
            raise ValueError(f"port sweep: no mode_monitor named {', '.join(missing)} in this physics")
        monitors = [by_name[name] for name in self.names]
        for name, monitor in zip(self.names, monitors):
            if monitor.frequencies.shape != monitors[0].frequencies.shape or not np.allclose(
                    monitor.frequencies, monitors[0].frequencies, rtol=1e-12, atol=0.0):
                raise ValueError(f"port sweep: mode_monitor '{name}' has other frequencies than '{self.names[0]}' "
                                 '(give every port the same spectrum settings)')
        keys = {}
        for (name, _), monitor in zip(self.ports, monitors):
            key = (monitor.normal_axis, monitor.edge, monitor.mode_number, monitor.span)
            if key in keys:
                raise ValueError(f"port sweep: ports '{keys[key]}' and '{name}' are the same mode on the same plane")
            keys[key] = name
        sources = []
        for (name, outward), monitor in zip(self.ports, monitors):
            axis = monitor.normal_axis
            if physics.engine.periodic[axis]:
                raise ValueError(f"port sweep: port '{name}' is normal to the periodic axis {AXES[axis]}")
            cell = source_cell(monitor.edge, outward, physics._window_edges()[axis], self.source_cells)
            if cell is None:
                raise ValueError(f"port sweep: no room for the source outside port '{name}' (its plane needs at least "
                                 'two cells to the window edge on its outward side): move the monitor inward')
            sources.append(ModeSource3D(physics, axis, cell, opposite(outward), monitor.mode_number, self.temporal, 1.0,
                                        f"source of port '{name}'", monitor.span))
        self.port_monitors, self.port_sources = monitors, sources
        physics.sources.extend(sources)
        physics._materials_dirty = True
        if self.planes is None:
            edges = physics.domain.cell_edges()
            self.planes = [f'{AXES[monitor.normal_axis]} = {float(edges[monitor.normal_axis][monitor.edge]):.6g} m'
                           for monitor in monitors]

    # ---- hooks (EMPhysics3D) ----
    def begin(self) -> tuple:
        """Zero state, mode solves of every port on the current materials, checks that the planes cut straight guides
        with distinct modes -> (port names, source end [s])."""
        physics = self.physics
        self.bind()
        self._reset_state()
        physics.sources[:] = self.port_sources
        if physics._materials_dirty:
            physics.runtime_warnings.extend(physics._refresh_materials() + physics._item_warnings(only_new=True))
        check = model_check_of(physics.domain)
        for index, name in enumerate(self.names):
            self._check_guide(index, name, check)
            self._check_degenerate(index, name, check)
        shape = (self.port_monitors[0].frequencies.size, len(self.ports), len(self.ports))
        self._incoming, self._outgoing = np.full(shape, np.nan + 0j), np.full(shape, np.nan + 0j)
        self._valid = np.zeros((shape[0], shape[1]), dtype=bool)
        self._measured = [False] * len(self.ports)
        self._assembled = None
        self.pulse_records = []
        self._energy = _WindowEnergy(physics.domain)
        return tuple(self.names), float(self.temporal.duration)

    def start(self, index) -> None:
        """Zero fields and records, source `index` alone."""
        if self.physics._materials_dirty:
            raise RuntimeError('port sweep: the materials changed between two excitations, so the columns of the S '
                               'matrix would belong to different devices')
        self._reset_state()
        self.physics.sources[:] = [self.port_sources[index]]

    def field_energy(self):
        """Device scalar: EM energy in the window [J]."""
        return self._energy.field_energy(self.physics)

    def finish(self, index, record=None) -> None:
        """Column `index` of the incoming and outgoing waves from the port monitors; record: the pulse's statistics
        (model.study_port_sweep._run_pulse), kept in pulse_records."""
        _, self._valid[:, index] = _normalizing_spectrum(
            self.port_sources[index], self.physics, self.port_monitors[0].frequencies,
            self.port_monitors[0].sample_interval)
        for row, ((name, outward), monitor) in enumerate(zip(self.ports, self.port_monitors)):
            powers = np.asarray(monitor.power_factors(), dtype=np.float64)
            if not np.all(np.isfinite(powers) & (powers > 0.0)):
                raise ValueError(f"port sweep: the mode of port '{name}' carries no forward power at some wavelength "
                                 '(no S-parameter port; narrow the band or pick a guided mode)')
            waves = dict(zip(MODE_DIRECTIONS, monitor.amplitudes()))
            scale = np.sqrt(powers) * mode_signs(monitor)
            self._outgoing[:, row, index] = scale * waves[outward]
            self._incoming[:, row, index] = scale * waves[opposite(outward)]
        self._measured[index] = True
        self._assembled = None
        if record is not None:
            self.pulse_records.append(dict(record))

    def end(self) -> list:
        """Warning texts on the matrix (reciprocity, power sums, terminations, dropped wavelengths); [] before the
        first finished excitation."""
        if not any(self._measured):
            return []
        sp, checks = self.sparameters()
        messages = []
        columns = np.array(sp.measured)
        excess = float(np.max(checks['power_sum'][:, columns])) - 1.0
        if excess > _POWER_WARN:
            messages.append(f'S matrix: the outgoing power of an excitation exceeds the incoming power by {excess:.1%} '
                            '(a passive device cannot: gain media, a pulse stopped too early, or port modes that are '
                            'not orthogonal, e.g. overlapping ranges)')
        if checks['reciprocity_residual'] is not None:
            residual = float(np.max(checks['reciprocity_residual']))
            if residual > _RECIPROCITY_WARN:
                messages.append(f'S matrix: S_ij and S_ji differ by up to {residual:.1%} of the largest entry; a '
                                'reciprocal device should not (magneto-optic or modulated media do): check '
                                'auto_shutoff / max_duration, the mesh at the ports and the pulse bandwidth')
        termination = float(np.max(checks['termination_residual']))
        if termination > _TERMINATION_WARN:
            messages.append(f'S matrix: a port that is not excited receives an incoming wave of {termination:.1%} of '
                            'the excited one (its guide does not end in an absorbing layer, or two ports share a '
                            'guide); the matrix corrects for it, but the correction amplifies every other error')
        if checks['dropped'].size:
            messages.append(f"S matrix: {checks['dropped'].size} wavelength(s) outside the pulse spectrum dropped from "
                            f'every column ({sp.frequency.size} kept); raise the bandwidth of the sparameters feature')
        return messages

    # ---- result ----
    def sparameters(self) -> tuple:
        """(SParameters, diagnostics) of the finished excitations (core.sparameters.sparameters_from_waves);
        ValueError before the first."""
        if not any(self._measured):
            raise ValueError('S-parameters: no excitation finished yet (the port_sweep study measures them)')
        if self._assembled is None:
            self._assembled = sparameters_from_waves(
                self.port_monitors[0].frequencies, self._incoming, self._outgoing, self._valid, self.names,
                [monitor.mode_number for monitor in self.port_monitors], self.planes, self._measured, PHASE_REFERENCE,
                f'em_fdtd_3d port sweep {self.label}'.rstrip())
        return self._assembled

    # ---- parts ----
    def _reset_state(self) -> None:
        reset_engine(self.physics.engine)
        for monitor in self.physics.monitors:
            reset_monitor(monitor)

    def _check_guide(self, index, name, check) -> None:
        """model_check refusal when the guide changes between the source, the monitor and the window edge behind the
        port (at the carrier; layer values of the port's transverse cells)."""
        physics, source, monitor = self.physics, self.port_sources[index], self.port_monitors[index]
        axis = monitor.normal_axis
        first, last = physics._window_edges()[axis]
        outer = first if self.ports[index][1] == 'negative' else last - 1
        near = (monitor.edge - 1, monitor.edge, source.cell, source.h_layer, source.h_layer + 1)
        layers = sorted({*range(min(near), max(near) + 1), outer} - {monitor.edge})
        omega = 2.0 * math.pi * float(self.temporal.f0)
        cells = _span_cells(monitor.span)

        def layer_values(layer):
            materials = port_materials(physics, axis, layer, omega)
            pec = materials.pec[cells]
            return pec, [np.where(pec, 0.0, getattr(materials, key)[cells]) for key in ('eps_xx', 'eps_yy', 'eps_zz')]

        reference_pec, reference = layer_values(monitor.edge)
        largest = max(float(np.max(np.abs(values))) for values in reference)
        worst = 0.0
        for layer in layers:
            pec, values = layer_values(layer)
            if np.any(pec != reference_pec):
                worst = math.inf
                break
            worst = max(worst, max(float(np.max(np.abs(value - other))) for value, other in zip(values, reference))
                        / largest)
        if worst > _GUIDE_RTOL:
            text = 'in its metal' if math.isinf(worst) else f'by up to {worst:.1%} of the largest permittivity'
            check.refuse(f"port '{name}': the cross-section between the monitor plane, its source and the window edge "
                         f'behind it changes {text} (a tilted, tapered or ending guide, or another object behind the '
                         'port); run a straight guide along the port axis into the absorbing layer',
                         'the launched and the measured mode belong to different cross-sections, and reflections '
                         'behind the port enter the device')

    def _check_degenerate(self, index, name, check) -> None:
        """model_check refusal when another mode of the port's plane has the same beta (the solver returns an arbitrary
        mixture of the two)."""
        source = self.port_sources[index]
        squares = [complex(mode.beta) ** 2 for mode in source.modes]
        own = squares[source.mode_number - 1]
        for number, square in enumerate(squares, start=1):
            if number != source.mode_number and abs(square - own) < _DEGENERATE_RTOL * abs(own):
                check.refuse(f"port '{name}': modes {source.mode_number} and {number} of its plane have the same "
                             'propagation constant (two equal guides on one plane, or a square or round core), so each '
                             'is an arbitrary mixture; cut the plane to one guide with the transverse range of its '
                             'mode monitor, or make the core asymmetric',
                             'source, monitor and wavelengths may each pick another mixture, so the entries of this '
                             'port have no fixed meaning')


def mode_signs(monitor) -> np.ndarray:
    """(n_f,) +-1 making the followed mode of a ModeMonitor3D continuous over frequency: the sign of Re int E_t* . E_t
    with the neighbour, outward from the middle frequency (sign +1); a mode profile may flip where its peak moves."""
    order = np.argsort(monitor.frequencies)
    middle = monitor.frequencies.size // 2
    signs = np.ones(monitor.frequencies.size)
    u, v = port_axes(monitor.normal_axis)
    widths = monitor.physics.engine.widths
    cells = _span_cells(monitor.span)
    area = np.outer(np.asarray(widths[u], dtype=np.float64)[cells[0]],
                    np.asarray(widths[v], dtype=np.float64)[cells[1]])
    for path in (order[middle:], order[:middle + 1][::-1]):
        for reference, index in zip(path[:-1], path[1:]):
            first, second = monitor.modes[reference], monitor.modes[index]
            overlap = float(np.sum(np.real(np.conj(first.ex) * second.ex + np.conj(first.ey) * second.ey) * area))
            signs[index] = signs[reference] * (-1.0 if overlap < 0.0 else 1.0)
    return signs
