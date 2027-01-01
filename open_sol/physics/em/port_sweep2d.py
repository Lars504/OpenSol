"""The port sweeps of the 2D types: PulsedPortSweep2D (em_fdtd_ez / _hz, one pulse per port, port_sweep study) and
HarmonicPortSweep (em_fdfd_ez / _hz, every port as one more right-hand side of each wavelength's factorisation)."""
# Ports, waves, matrix and checks: port_sweep (header). A 2D port is a slab-mode line; its reference is the centre of
# the monitor's line cells (mode_ports). The solver modes are phased by the out-of-plane field u, but S refers to the
# transverse E as in 3D: ez u = E_z is that field for both directions; hz E_t = +-sign_n g u changes sign with the
# direction, so the negative wave takes -1 and both the port's sign_n. The two choices differ by the sign of every hz
# reflection; with this one a metal wall gives S11 = -1 in both polarisations, and S = S^T either way.
import math

import numpy as np

from ...core.constants import C0
from ...core.model_check import model_check_of
from .fdfd_ports import ModeSourcePhasor
from .harmonic_fdtd import HarmonicAccumulator
from .mode_ports import ModePortSetup, ModeSource, PortLine
from .monitors import _LineSpectra
from .port_sweep import PortSweep, PulsedPortSweep, no_power_error, opposite, source_cell
from .slab_modes import align_phase, mode_overlap, track_mode

__all__ = ['HarmonicPortSweep', 'PulsedPortSweep2D']

_SAME_MODE_OVERLAP = 0.5   # |mode_overlap| of a port's launched and measured mode below this: two different modes
_GUIDED_POWER = 0.5        # W/m at unit amplitude: 1 for a propagating mode, less when evanescent (as mode_warnings)


def reset_monitor(monitor) -> None:
    """Zero the records of one monitor of EMPhysics.monitors in place."""
    spectra = getattr(monitor, '_spectra', None)
    if isinstance(spectra, _LineSpectra):   # flux, mode and near-to-far lines
        spectra.reset()
    elif hasattr(monitor, 'reset'):         # DFTMonitor
        monitor.reset()
    elif hasattr(monitor, 'clear'):         # FieldProbe
        monitor.clear()
    else:   # a new kind of monitor must say how it starts over: its record would mix the excitations
        raise TypeError(f'port sweep: {type(monitor).__name__} cannot be reset between two excitations')


class _SlabPorts(PortSweep):
    """The hooks of PortSweep both 2D sweeps share (monitors and sources carry a mode_ports.PortLine)."""
    method = None   # 'fdtd' | 'fdfd'
    phase_reference = ("transverse E of each port's mode at its own mode_monitor line (centre of the line cells), for "
                       'the incoming and the outgoing wave (a straight guide between two lines: S21 = exp(-j beta d))')
    plane_word = 'line'
    degenerate_causes = 'two equal guides on one line, or a line over a whole period'
    degenerate_remedy = 'shorten the line of its mode monitor to one guide, or make the guides differ'

    @property
    def source_text(self):
        return f'em_{self.method}_{self.physics.polarization} port sweep'

    @property
    def reciprocal(self):
        """False with a Bloch phase (S(k) = S(-k)^T, S itself is not symmetric)."""
        return not self.physics.boundary_config.has_bloch_phase

    def _port_key(self, monitor):
        return monitor.axis, monitor.position, monitor.span, monitor.mode_number

    def _plane_text(self, monitor):
        normal = monitor.port.normal
        centers = self.physics.domain.cell_centers()[0 if normal == 'x' else 1]
        return f'{normal} = {float(centers[monitor.position]):.6g} m'

    def _source_line(self, name, outward, monitor) -> int:
        """Line cell of a port's source; ValueError on a periodic normal axis or without room."""
        port, position = monitor.port, monitor.position
        if port._periodic_normal:
            raise ValueError(f"port sweep: port '{name}' is normal to the periodic axis {port.normal}")
        window = self.physics.domain.physical_window()[0 if port.normal == 'x' else 1]
        # the monitor reads u in its line cell and t on that cell's hi face: both stay on the device side of the source
        edge = position if outward == 'negative' else position + 1
        cell = source_cell(edge, outward, (window.start, window.stop), self.source_cells)
        if cell is None:
            raise self._no_room(name)
        return cell

    def _directed_waves(self, name, monitor, a_positive, a_negative, powers) -> dict:
        """{direction: power-normalised wave phased by the transverse E} (header) of a monitor's amplitudes."""
        powers = np.asarray(powers, dtype=np.float64)
        if not np.all(np.isfinite(powers) & (powers > _GUIDED_POWER)):
            raise no_power_error(name)
        scale = np.sqrt(powers)
        if self.physics.polarization == 'ez':
            return {'positive': scale * a_positive, 'negative': scale * a_negative}
        scale = scale * monitor.port.normal_sign
        return {'positive': scale * a_positive, 'negative': -scale * a_negative}

    def _guide_change(self, index, omega) -> float:
        """Largest material change between the monitor's line cells and those of its source, everything between them and
        the window cell behind the port, relative to the largest value on the line; inf when the metal differs."""
        monitor, source = self.port_monitors[index], self.port_sources[index]
        port = monitor.port
        window = self.physics.domain.physical_window()[0 if port.normal == 'x' else 1]
        outer = window.start if self.ports[index][1] == 'negative' else window.stop - 1
        near = (monitor.position, monitor.position + 1, source.interface_face, source.interface_face + 1)
        layers = sorted({*range(min(near), max(near) + 1), outer} - {monitor.position})
        reference_metal, reference = self._line_values(port, monitor.position, omega)
        worst = 0.0
        for layer in layers:
            metal, values = self._line_values(port, layer, omega)
            if np.any(metal != reference_metal):
                return math.inf
            for value, other in zip(values, reference):
                worst = max(worst, float(np.max(np.abs(value - other))) / float(np.max(np.abs(other))))
        return worst

    def _line_values(self, port, layer, omega) -> tuple:
        """(bool metal pattern, [complex rows]) a port's mode solve reads on the line cells `layer`: ez eps mu and mu,
        hz eps_t mu, eps_t and eps_l (metal and unread entries 0)."""
        line = PortLine(self.physics, port.axis, layer, port.span_cells, port.label)
        line.read_materials(self.physics, omega)
        slab = line.slab_line(omega)
        active = np.asarray(slab.active, dtype=bool)
        values = [np.where(active, row, 0.0) for row in (slab.index_term, slab.cell_weight)]
        if port.polarization == 'ez':
            return ~active, values
        weight = np.asarray(slab.face_weight, dtype=np.complex128)   # 1 / eps_l, 0 on metal faces
        open_faces = weight != 0.0
        values.append(np.divide(1.0, weight, out=np.zeros_like(weight), where=open_faces))
        return np.concatenate((~active, ~open_faces)), values


class _WindowEnergy2D:
    """HarmonicAccumulator.field_energy without its spectra (the measure of the pulse's end)."""

    def __init__(self, physics):
        domain = physics.domain
        self.polarization = physics.polarization
        self.window = domain.physical_window()
        widths = [domain.xp.asarray(axis_widths[cells])
                  for axis_widths, cells in zip(domain.cell_widths(), self.window)]
        self._x_widths, self._y_widths = widths[0][:, None], widths[1][None, :]

    field_energy = HarmonicAccumulator.field_energy


class PulsedPortSweep2D(_SlabPorts, PulsedPortSweep):
    """The port sweep of an EMPhysics: ModeSource / ModeMonitor lines, calibrated through ModePortSetup."""
    method = 'fdtd'

    def bind(self) -> None:
        engine = self.physics.engine
        if engine.nonlinear is not None or engine.gain_media:
            raise ValueError('port sweep: an S matrix describes a linear passive device; the physics has a nonlinear '
                             'or gain medium, whose response depends on the pulse')
        super().bind()

    def _make_source(self, name, outward, monitor):
        return ModeSource(self.physics, monitor.axis, self._source_line(name, outward, monitor),
                          monitor.port.span_cells, self.temporal, 1.0, monitor.mode_number, opposite(outward),
                          f"source of port '{name}'")

    def _add_sources(self, sources) -> None:
        for source in sources:
            self.physics._add_calibrated(source, ModePortSetup(self.physics, source))

    # ---- state ----
    def _reset_state(self) -> None:
        self.physics.engine.reset_state()
        for monitor in self.physics.monitors:
            reset_monitor(monitor)

    def _materials_changed(self) -> bool:
        return self.physics._calibration_dirty

    def _refresh_materials(self) -> list:
        physics = self.physics
        ports = (*self.port_sources, *self.port_monitors)
        known = {warning for port in ports for warning in port.warnings}
        physics.engine.refresh_coefficients()
        if physics._calibration_dirty:
            physics._calibrate_sources()
        return [warning for port in ports for warning in port.warnings if warning not in known]

    def _window_energy(self):
        return _WindowEnergy2D(self.physics)

    # ---- ports ----
    def _port_waves(self, name, monitor) -> dict:
        return self._directed_waves(name, monitor, *monitor.amplitudes(), [mode.power for mode in monitor.modes])

    def _check_port(self, index, name) -> None:
        check, source = model_check_of(self.physics.domain), self.port_sources[index]
        monitor = self.port_monitors[index]
        self._refuse_guide_change(check, name, self._guide_change(index, 2.0 * math.pi * float(self.temporal.f0)))
        self._refuse_degenerate(check, name, [mode.k for mode in source.modes], source.tracked_mode_number)
        nearest = int(np.argmin(np.abs(monitor.frequencies - self.temporal.f0)))
        overlap = abs(mode_overlap(monitor.lines[nearest], monitor.modes[nearest], source.mode))
        if overlap < _SAME_MODE_OVERLAP:
            raise ValueError(f"port sweep: the pulse launches another mode at port '{name}' than its monitor measures "
                             f'(overlap {overlap:.2f}): mode {source.mode_number} at the pulse wavelength is not the '
                             'same mode as at the middle of the monitor range; bring the two wavelengths together')


class _PortSourcePhasor(ModeSourcePhasor):
    """ModeSourcePhasor of 1 W/m in the very mode its port's HarmonicModeMonitor follows over the wavelengths, so the
    launched and the measured mode never part at a crossing (FDFDPhysics solves the monitors first)."""

    def __init__(self, physics, monitor, line_cell, direction, label):
        super().__init__(physics, monitor.axis, line_cell, monitor.port.span_cells, 1.0, monitor.mode_number, direction,
                         0.0, label)
        self._monitor = monitor
        self.tracked_mode_number = self.mode_number

    def _select_mode(self, line, modes, omega):
        monitor = self._monitor
        if monitor.solved_omega != omega:
            raise RuntimeError(f'{self.port.label}: its monitor has no mode at omega = {omega:.6g} rad/s yet')
        index = track_mode(line, monitor.mode, modes)
        self.tracked_mode_number = index + 1
        return (align_phase(line, modes[index], monitor.mode),
                self.port.placement_warnings(self.interface_face, 'source'))


class HarmonicPortSweep(_SlabPorts):
    """The port sweep of an FDFDPhysics: _solve hands over the assembled, factorised system of one omega (solve_ports)
    and every port is one more right-hand side, so a wavelength costs one factorisation whatever the port count."""
    method = 'fdfd'
    power_causes = 'gain media, or port modes that are not orthogonal, e.g. overlapping lines'
    reciprocity_causes = 'the mesh and the guides at the ports'

    def __init__(self, physics, ports, source_cells, label='', planes=None):
        super().__init__(physics, ports, source_cells, label, planes)
        self._columns = {}           # omega [rad/s] -> (incoming, outgoing) complex128 (port, run)
        self._checked_materials = None   # physics._material_serial whose port guides passed
        self._reported = set()       # kinds of matrix warnings already in runtime_warnings

    def clear(self):
        """Drop the matrices and the guide check for a rerun of the kept build (its port monitors are cleared with the
        others)."""
        self._columns, self._reported = {}, set()
        self._assembled = self._checked_materials = None

    @property
    def reciprocal(self):
        return super().reciprocal and self.physics.assembly_gyration() is None

    def _make_source(self, name, outward, monitor):
        return _PortSourcePhasor(self.physics, monitor, self._source_line(name, outward, monitor), opposite(outward),
                                 f"source of port '{name}'")

    def _add_sources(self, sources) -> None:
        self.physics.sources.extend(sources)

    def _check_ports(self, omega) -> None:
        """Guides behind the ports (once per materials) and modes of equal beta (every omega)."""
        check, physics = model_check_of(self.physics.domain), self.physics
        if self._checked_materials != physics._material_serial:
            for index, name in enumerate(self.names):
                self._refuse_guide_change(check, name, self._guide_change(index, omega))
            self._checked_materials = physics._material_serial
        for name, source in zip(self.names, self.port_sources):
            self._refuse_degenerate(check, name, [mode.k for mode in source.modes], source.tracked_mode_number)

    def solve_ports(self, system) -> None:
        """One driven solve per port on the factor of `system` (FDFDPhysics._solve) and the column each gives; a
        repeated omega replaces its matrix. The solution, state and other monitors keep the last port."""
        physics, omega = self.physics, float(system.omega)
        self._check_ports(omega)
        count = len(self.ports)
        incoming, outgoing = np.empty((2, count, count), dtype=np.complex128)
        for run, source in enumerate(self.port_sources):
            physics.sources[:] = [source]
            physics.solved_omega = None   # the solution of the previous port is no initial guess of a recycled factor
            physics._solve_excitation(system, True)
            for row, ((name, outward), monitor) in enumerate(zip(self.ports, self.port_monitors)):
                a_positive, a_negative, _ = monitor._records[omega]
                waves = self._directed_waves(name, monitor, a_positive, a_negative, monitor.mode.power)
                outgoing[row, run], incoming[row, run] = waves[outward], waves[opposite(outward)]
        self._columns[omega] = (incoming, outgoing)
        self._assembled = None
        self._warn_matrix(omega, incoming, outgoing)

    def _warn_matrix(self, omega, incoming, outgoing) -> None:
        """matrix_warnings of this omega's matrix into physics.runtime_warnings, each kind once per run."""
        frequency = omega / (2.0 * math.pi)
        matrix = self._assemble([frequency], incoming[None], outgoing[None], np.ones((1, len(self.ports)), dtype=bool),
                                None)
        for kind, text in self.matrix_warnings(*matrix).items():
            if kind not in self._reported:
                self._reported.add(kind)
                self.physics.runtime_warnings.append(f'{text} (first at {C0 / frequency:.6g} m)')

    def _waves(self) -> tuple:
        if not self._columns:
            raise ValueError('S-parameters: no wavelength solved yet')
        omegas = sorted(self._columns)
        incoming, outgoing = (np.stack([self._columns[omega][part] for omega in omegas]) for part in (0, 1))
        return (np.array(omegas) / (2.0 * math.pi), incoming, outgoing,
                np.ones((len(omegas), len(self.ports)), dtype=bool), None)
