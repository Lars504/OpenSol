"""PortSweep3D: every mode port of an em_fdtd_3d model excited in turn on one build, and the complete S matrix from the
waves its mode monitors read (hooks of the port_sweep study, model.study_port_sweep.PortSweepSolver)."""
# Ports, waves, matrix and its checks: em.port_sweep (header); here the 3D state, planes and mode signs. The reference
# is the monitor plane (a cell edge). A mode's sign is free: it is followed from the middle frequency outward, so that
# S is smooth; the one sign left per port is that of the mode's own phase rule.
import math

import numpy as np

from ...core.model_check import model_check_of
from ..em.port_sweep import DEFAULT_SOURCE_CELLS, PulsedPortSweep, no_power_error, opposite, source_cell
from .boundaries3d import AXES
from .harmonic3d import HarmonicAccumulator3D
from .mode_ports3d import (MODE_DIRECTIONS, ModeSource3D, _span_cells, layer_coupling, port_axes,
                           port_materials)
from .monitors3d import DFTPlane3D

__all__ = ['DEFAULT_SOURCE_CELLS', 'PortSweep3D', 'mode_signs', 'reset_engine', 'reset_monitor', 'source_cell']


def reset_engine(engine) -> None:
    """The FDTD state of a just built engine: every field, CPML and pole array and the absorption windows zeroed in
    place, nonlinear and gain media back to their initial state, time and step count 0; materials, coefficients and
    step graphs stay."""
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
        arrays += [array for pole in region.axis_poles for array in pole.arrays()]
        arrays += list(region.work or ())
        for array in arrays:
            array.fill(0)
    for medium in (*(() if engine.nonlinear is None else (engine.nonlinear,)), *engine.gain_media):
        medium.reset()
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


class PortSweep3D(PulsedPortSweep):
    """The port sweep of an EMPhysics3D: planes on cell edges, each port's transverse range, fields in 3D [J]."""
    source_text = 'em_fdtd_3d port sweep'

    # ---- build ----
    def _port_key(self, monitor):
        return monitor.normal_axis, monitor.edge, monitor.mode_number, monitor.span

    def _make_source(self, name, outward, monitor):
        physics, axis = self.physics, monitor.normal_axis
        if physics.engine.periodic[axis]:
            raise ValueError(f"port sweep: port '{name}' is normal to the periodic axis {AXES[axis]}")
        cell = source_cell(monitor.edge, outward, physics._window_edges()[axis], self.source_cells)
        if cell is None:
            raise self._no_room(name)
        return ModeSource3D(physics, axis, cell, opposite(outward), monitor.mode_number, self.temporal, 1.0,
                            f"source of port '{name}'", monitor.span)

    def _add_sources(self, sources) -> None:
        self.physics.sources.extend(sources)
        self.physics._materials_dirty = True

    def _plane_text(self, monitor):
        edges = self.physics.domain.cell_edges()
        return f'{AXES[monitor.normal_axis]} = {float(edges[monitor.normal_axis][monitor.edge]):.6g} m'

    # ---- state ----
    def _reset_state(self) -> None:
        reset_engine(self.physics.engine)
        for monitor in self.physics.monitors:
            reset_monitor(monitor)

    def _materials_changed(self) -> bool:
        return self.physics._materials_dirty

    def _refresh_materials(self) -> list:
        physics = self.physics
        return physics._refresh_materials() + physics._item_warnings(only_new=True) if physics._materials_dirty else []

    def _window_energy(self):
        return _WindowEnergy(self.physics.domain)

    # ---- ports ----
    def _port_waves(self, name, monitor) -> dict:
        powers = np.asarray(monitor.power_factors(), dtype=np.float64)
        if not np.all(np.isfinite(powers) & (powers > 0.0)):
            raise no_power_error(name)
        scale = np.sqrt(powers) * mode_signs(monitor)
        return {direction: scale * wave for direction, wave in zip(MODE_DIRECTIONS, monitor.amplitudes())}

    def _check_port(self, index, name) -> None:
        check, source = model_check_of(self.physics.domain), self.port_sources[index]
        self._refuse_guide_change(check, name, self._guide_change(index))
        self._refuse_degenerate(check, name, [mode.beta for mode in source.modes], source.mode_number)

    def _guide_change(self, index) -> float:
        """Largest permittivity change between the monitor plane and the layers of the source, the monitor and the
        window edge behind the port (at the carrier; the port's transverse cells), relative to the largest value; inf
        when the metal differs. A crystal turned in the plane counts through its layer matrix (mode_ports3d)."""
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
            coupling = layer_coupling(physics.engine, axis, layer, monitor.span)
            return pec, [np.where(pec, 0.0, getattr(materials, key)[cells])
                         for key in ('eps_xx', 'eps_yy', 'eps_zz')], None if coupling is None else coupling[0]

        reference_pec, reference, reference_coupling = layer_values(monitor.edge)
        largest = max(float(np.max(np.abs(values))) for values in reference)
        worst = 0.0
        for layer in layers:
            pec, values, coupling = layer_values(layer)
            if np.any(pec != reference_pec):
                return math.inf
            worst = max(worst, max(float(np.max(np.abs(value - other))) for value, other in zip(values, reference))
                        / largest)
            if coupling is not None or reference_coupling is not None:   # 1 / eps units: x largest = relative
                difference = (coupling if reference_coupling is None else reference_coupling if coupling is None
                              else coupling - reference_coupling)
                worst = max(worst, float(abs(difference).max()) * largest)
        return worst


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
