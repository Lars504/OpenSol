"""What every port sweep shares, whatever the solver: the ports, the waves of all excitations, the S matrix with its
checks, and the pulse per port of the FDTD types. Used by port_sweep2d (2D FDTD and FDFD) and em3d.port_sweep3d."""
# A port = one mode monitor (line or plane, mode number, range) and the direction pointing out of the device. Its source
# is made here, never by the user: the same mode and range a few cells further out, launched inward, so axis, mode and
# direction cannot disagree with the monitor. Waves of port i, run j (exp(+j omega t), solver mode of 1 W or 1 W/m,
# phase of its transverse E at the monitor):
#   b_ij = sqrt(p_i) a_i(outward direction), a_ij = sqrt(p_i) a_i(inward direction), p_i = the mode's discrete flux
# S = B A^-1 (core.sparameters.sparameters_from_waves). a_jj is read at port j's own monitor, so S refers to the
# monitors: a straight guide gives S21 = exp(-j beta_d d), d between them, whatever the source distance, and the source
# spectrum cancels (it only decides which frequencies have signal).
import math

import numpy as np

from ...core.sources import GaussianPulse
from ...core.sparameters import sparameters_from_waves
from .mode_ports import _DIRECTIONS
from .results import _normalizing_spectrum

SPARAMETERS = 'sparameters'   # feature type naming the ports of a sweep
DEFAULT_SOURCE_CELLS = 3
GUIDE_RTOL = 1e-2            # port layers whose permittivity differs by more than this (of the largest) are no guide
DEGENERATE_RTOL = 1e-5       # two modes of one port closer than this in beta^2 mix arbitrarily
_RECIPROCITY_WARN = 0.05     # max |S - S^T| / max |S| above this warns
_POWER_WARN = 0.02           # a column's power sum above 1 + this warns
_TERMINATION_WARN = 0.3      # a wave entering at another port above this part of the excited one warns


def opposite(direction) -> str:
    return _DIRECTIONS[1 - _DIRECTIONS.index(direction)]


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


def sweeps_all_ports(feature) -> bool:
    """Whether an enabled sparameters feature excites every port in turn: always in em_fdtd_3d (no source_port param),
    in 2D with an empty source_port."""
    if not feature.enabled or feature.type != SPARAMETERS:
        return False
    params = feature.params if isinstance(feature.params, dict) else {}
    return not str(params.get('source_port', '')).strip()


def drives_pulse(feature, feature_type) -> bool:
    """Whether a feature launches light: a source, or a 2D FDTD sparameters feature that makes the port sources
    (category monitor; its waveform params hold only then)."""
    return feature_type.category == 'source' or (sweeps_all_ports(feature)
                                                 and any(param.name == 'waveform' for param in feature_type.params))


class PortSweep:
    """The ports [(mode monitor feature name, outward direction)] of one sparameters feature on a physics; bind() (its
    finalize) finds the monitors and makes the sources. A subclass gives _port_key, _make_source, _add_sources,
    _plane_text and _waves(), and the texts below where its ports differ."""
    phase_reference = ("transverse E of each port's mode at its own mode_monitor plane, for the incoming and the "
                       'outgoing wave (a straight guide between two planes: S21 = exp(-j beta d))')
    source_text = 'port sweep'                       # who measured the matrix (SParameters.source)
    reciprocal = True                                # False: S != S^T is expected (no warning)
    plane_word = 'plane'
    power_causes = ('gain media, a pulse stopped too early, or port modes that are not orthogonal, e.g. overlapping '
                    'ranges')
    reciprocity_causes = 'auto_shutoff / max_duration, the mesh at the ports and the pulse bandwidth'
    degenerate_causes = 'two equal guides on one plane, or a square or round core'
    degenerate_remedy = ('cut the plane to one guide with the transverse range of its mode monitor, or make the core '
                         'asymmetric')
    pulse_records = None                             # [statistics] of the finished pulses (FDTD)

    def __init__(self, physics, ports, source_cells=DEFAULT_SOURCE_CELLS, label='', planes=None):
        self.physics = physics
        self.ports = tuple((str(name), str(direction)) for name, direction in ports)
        if any(direction not in _DIRECTIONS for _, direction in self.ports):
            raise ValueError(f'port sweep: outward directions must be among {_DIRECTIONS}, got {self.ports}')
        self.label = label
        self.source_cells = int(source_cells)
        if self.source_cells < 1:
            raise ValueError(f'port sweep: source distance must be >= 1 cell, got {source_cells!r}')
        self.planes = planes
        self.port_monitors = []
        self.port_sources = []
        self._assembled = None   # (SParameters, diagnostics) of the excitations done so far

    @property
    def names(self) -> list:
        return [name for name, _ in self.ports]

    # ---- build ----
    def bind(self) -> None:
        """Find the port monitors and add one source per port to the physics (once)."""
        if self.port_sources:
            return
        monitors = self._named_monitors()
        self.port_sources = [self._make_source(name, outward, monitor)
                             for (name, outward), monitor in zip(self.ports, monitors)]
        self.port_monitors = monitors
        self._add_sources(self.port_sources)
        if self.planes is None:
            self.planes = [self._plane_text(monitor) for monitor in monitors]

    def _named_monitors(self) -> list:
        """The monitor of every port; ValueError for a user source, a missing monitor, other frequencies than the
        first port's and one mode listed twice."""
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
        first = getattr(monitors[0], 'frequencies', None)   # None: FDFD monitors record what is solved
        for name, monitor in zip(self.names, monitors):
            if first is not None and (monitor.frequencies.shape != first.shape
                                      or not np.allclose(monitor.frequencies, first, rtol=1e-12, atol=0.0)):
                raise ValueError(f"port sweep: mode_monitor '{name}' has other frequencies than '{self.names[0]}' "
                                 '(give every port the same spectrum settings)')
        keys = {}
        for name, monitor in zip(self.names, monitors):
            key = self._port_key(monitor)
            if key in keys:
                raise ValueError(f"port sweep: ports '{keys[key]}' and '{name}' are the same mode on the same "
                                 f'{self.plane_word}')
            keys[key] = name
        return monitors

    def _port_key(self, monitor) -> tuple:
        """What makes two ports the same one."""
        raise NotImplementedError

    def _make_source(self, name, outward, monitor):
        """The source of one port, launched inward (ValueError without room for it)."""
        raise NotImplementedError

    def _add_sources(self, sources) -> None:
        raise NotImplementedError

    def _plane_text(self, monitor) -> str:
        """Reference plane '<axis> = <coordinate> m' (model.layout_cell reads it)."""
        raise NotImplementedError

    def _no_room(self, name):
        return ValueError(f"port sweep: no room for the source outside port '{name}' (its {self.plane_word} needs at "
                          'least two cells to the window edge on its outward side): move the monitor inward')

    # ---- checks ----
    def _refuse_guide_change(self, check, name, worst) -> None:
        """model_check refusal for a port whose cells between the source, the monitor and the window edge behind it
        differ by `worst` (relative to the largest value; inf = in the metal)."""
        if not worst > GUIDE_RTOL:
            return
        text = 'in its metal' if math.isinf(worst) else f'by up to {worst:.1%} of the largest permittivity'
        check.refuse(f"port '{name}': the cross-section between the monitor {self.plane_word}, its source and the "
                     f'window edge behind it changes {text} (a tilted, tapered or ending guide, or another object '
                     'behind the port); run a straight guide along the port axis into the absorbing layer',
                     'the launched and the measured mode belong to different cross-sections, and reflections '
                     'behind the port enter the device', key=('port guide', id(self), name))

    def _refuse_degenerate(self, check, name, betas, mode_number) -> None:
        """model_check refusal when another mode of the port has the same beta as mode_number (the solver returns an
        arbitrary mixture of the two)."""
        squares = [complex(beta) ** 2 for beta in betas]
        own = squares[mode_number - 1]
        for number, square in enumerate(squares, start=1):
            if number != mode_number and abs(square - own) < DEGENERATE_RTOL * abs(own):
                check.refuse(f"port '{name}': modes {mode_number} and {number} of its {self.plane_word} have the same "
                             f'propagation constant ({self.degenerate_causes}), so each is an arbitrary mixture; '
                             f'{self.degenerate_remedy}',
                             'source, monitor and wavelengths may each pick another mixture, so the entries of this '
                             'port have no fixed meaning', key=('port degenerate', id(self), name))

    # ---- matrix ----
    def _waves(self) -> tuple:
        """(frequency (f,) [Hz], incoming (f, port, run), outgoing (f, port, run), valid (f, run), measured (run,)) of
        the excitations done; ValueError before the first."""
        raise NotImplementedError

    def sparameters(self) -> tuple:
        """(SParameters, diagnostics) of the finished excitations (core.sparameters.sparameters_from_waves);
        ValueError before the first."""
        if self._assembled is None:
            self._assembled = self._assemble(*self._waves())
        return self._assembled

    def _assemble(self, frequency, incoming, outgoing, valid, measured) -> tuple:
        return sparameters_from_waves(frequency, incoming, outgoing, valid, self.names,
                                      [monitor.mode_number for monitor in self.port_monitors], self.planes, measured,
                                      self.phase_reference, f'{self.source_text} {self.label}'.rstrip())

    def matrix_warnings(self, sp, checks) -> dict:
        """{kind: warning text} on one assembled matrix (power sums, reciprocity, terminations, dropped wavelengths)."""
        messages = {}
        columns = np.array(sp.measured)
        excess = float(np.max(checks['power_sum'][:, columns])) - 1.0
        if excess > _POWER_WARN:
            messages['power'] = (f'S matrix: the outgoing power of an excitation exceeds the incoming power by '
                                 f'{excess:.1%} (a passive device cannot: {self.power_causes})')
        if checks['reciprocity_residual'] is not None and self.reciprocal:
            residual = float(np.max(checks['reciprocity_residual']))
            if residual > _RECIPROCITY_WARN:
                messages['reciprocity'] = (f'S matrix: S_ij and S_ji differ by up to {residual:.1%} of the largest '
                                           'entry; a reciprocal device should not (magneto-optic or modulated media '
                                           f'do): check {self.reciprocity_causes}')
        termination = float(np.max(checks['termination_residual']))
        if termination > _TERMINATION_WARN:
            messages['termination'] = (f'S matrix: a port that is not excited receives an incoming wave of '
                                       f'{termination:.1%} of the excited one (its guide does not end in an absorbing '
                                       'layer, or two ports share a guide); the matrix corrects for it, but the '
                                       'correction amplifies every other error')
        if checks['dropped'].size:
            messages['dropped'] = (f"S matrix: {checks['dropped'].size} wavelength(s) outside the pulse spectrum "
                                   f'dropped from every column ({sp.frequency.size} kept); raise the bandwidth of the '
                                   'sparameters feature')
        return messages


class PulsedPortSweep(PortSweep):
    """One pulse per port on one FDTD build (hooks of the port_sweep study, model.study_port_sweep.PortSweepSolver).
    Between two pulses only the state is zeroed (fields, CPML psi, pole currents, spectra, clock) and `physics.sources`
    is cut to the next source: materials, mode solves and the step graphs stay (every reset writes in place: the graphs
    hold the arrays). A subclass gives _reset_state, _refresh_materials (-> new warnings), _materials_changed,
    _window_energy, _check_port and _port_waves besides PortSweep's hooks."""

    def __init__(self, physics, ports, carrier_frequency, bandwidth, source_cells=DEFAULT_SOURCE_CELLS, label='',
                 planes=None):
        super().__init__(physics, ports, source_cells, label, planes)
        self.temporal = GaussianPulse(float(carrier_frequency), float(bandwidth))
        self._energy = None
        self._incoming = self._outgoing = self._valid = None   # (f, port, run), (f, port, run), (f, run)
        self._measured = []
        self.pulse_records = []

    def begin(self) -> tuple:
        """Zero state, mode solves of every port on the current materials, checks that the ports cut straight guides
        with distinct modes -> (port names, source end [s])."""
        physics = self.physics
        self.bind()
        self._reset_state()
        physics.sources[:] = self.port_sources
        physics.runtime_warnings.extend(self._refresh_materials())
        for index, name in enumerate(self.names):
            self._check_port(index, name)
        shape = (self.port_monitors[0].frequencies.size, len(self.ports), len(self.ports))
        self._incoming, self._outgoing = np.full(shape, np.nan + 0j), np.full(shape, np.nan + 0j)
        self._valid = np.zeros((shape[0], shape[1]), dtype=bool)
        self._measured = [False] * len(self.ports)
        self._assembled = None
        self.pulse_records = []
        self._energy = self._window_energy()
        return tuple(self.names), float(self.temporal.duration)

    def start(self, index) -> None:
        """Zero fields and records, source `index` alone."""
        if self._materials_changed():
            raise RuntimeError('port sweep: the materials changed between two excitations, so the columns of the S '
                               'matrix would belong to different devices')
        self._reset_state()
        self.physics.sources[:] = [self.port_sources[index]]

    def field_energy(self):
        """Device scalar: EM energy in the window (3D [J], 2D [J/m]), the measure of the pulse's end."""
        return self._energy.field_energy(self.physics)

    def finish(self, index, record=None) -> None:
        """Column `index` of the incoming and outgoing waves from the port monitors; record: the pulse's statistics
        (model.study_port_sweep._run_pulse), kept in pulse_records."""
        _, self._valid[:, index] = _normalizing_spectrum(
            self.port_sources[index], self.physics, self.port_monitors[0].frequencies,
            self.port_monitors[0].sample_interval)
        for row, ((name, outward), monitor) in enumerate(zip(self.ports, self.port_monitors)):
            waves = self._port_waves(name, monitor)
            self._outgoing[:, row, index] = waves[outward]
            self._incoming[:, row, index] = waves[opposite(outward)]
        self._measured[index] = True
        self._assembled = None
        if record is not None:
            self.pulse_records.append(dict(record))

    def end(self) -> list:
        """Warning texts on the matrix (matrix_warnings); [] before the first finished excitation."""
        return list(self.matrix_warnings(*self.sparameters()).values()) if any(self._measured) else []

    def _waves(self) -> tuple:
        if not any(self._measured):
            raise ValueError('S-parameters: no excitation finished yet (the port_sweep study measures them)')
        return (self.port_monitors[0].frequencies, self._incoming, self._outgoing, self._valid, self._measured)

    # ---- hooks of the solver ----
    def _reset_state(self) -> None:
        raise NotImplementedError

    def _refresh_materials(self) -> list:
        raise NotImplementedError

    def _materials_changed(self) -> bool:
        raise NotImplementedError

    def _window_energy(self):
        raise NotImplementedError

    def _check_port(self, index, name) -> None:
        raise NotImplementedError

    def _port_waves(self, name, monitor) -> dict:
        """{direction: complex128 (f,) power-normalised wave} at a port monitor after a pulse."""
        raise NotImplementedError


def no_power_error(name):
    return ValueError(f"port sweep: the mode of port '{name}' carries no forward power at some wavelength (no "
                      'S-parameter port; narrow the band or pick a guided mode)')
