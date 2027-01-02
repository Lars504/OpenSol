"""Transforms of the loss -> heat couplings of coupling/definitions_acdc.py: the period-averaged eddy + magnetic loss of
magnetic_fields_ac_3d (state fields q_eddy + q_magnetic, plus its impedance / thin-layer face loss put into the
elements beside the faces: surface_loss_density, and its coils' winding loss: add_winding_loss) and the
window-averaged loss of the transient types through their take_loss_power port (magnetic_fields_transient / _3d: eddy +
hysteresis + winding loss, the H-formulation types: E . J,
electric_currents_transient: Joule); per-element float32 buffers on the source's backend, kept between
transfers (a slot that keeps the array by reference sees the next transfer's values)."""
from ...core.backend import array_module_of
from ...core.constants import DTYPE


class StateLossHeatSource:
    """CouplingTerm transform (field, magnetic, heat) -> field + the other named state fields of the source [W/m^3]
    (e.g. q_eddy + q_magnetic of the last AC solve) + with surface_losses its surface_loss_density() (None: no
    surface term), with windings + the resistive loss of its stranded coils (add_winding_loss)."""

    def __init__(self, extra_fields, surface_losses=False, windings=False):
        self.extra_fields = tuple(extra_fields)
        self.surface_losses, self.windings = bool(surface_losses), bool(windings)
        self.buffer = None

    def __call__(self, field, magnetic, heat):
        xp = array_module_of(field)
        if self.buffer is None:
            self.buffer = xp.empty(field.shape, dtype=DTYPE)
        self.buffer[...] = field
        state = magnetic.state()
        for name in self.extra_fields:
            xp.add(self.buffer, state[name], out=self.buffer)
        surface = magnetic.surface_loss_density() if self.surface_losses else None
        if surface is not None:
            xp.add(self.buffer, surface, out=self.buffer)
        if self.windings:
            magnetic.add_winding_loss(self.buffer)
        return self.buffer


class TransientLossHeatSource:
    """CouplingTerm transform (a per-element state field of the source giving shape and backend: q_eddy, q_loss or
    q_joule; the source; heat) -> the mean loss [W/m^3] since the previous transfer (source.take_loss_power, which
    restarts the window); None (the slot keeps its last value) when the source did not step since. watch(), when given,
    is called at every transfer (definition_superconductor.TemperatureWatch). windings: True / False for a source with
    stranded coils (take_loss_power(out, windings): their resistive loss included or not), None for the others."""

    def __init__(self, watch=None, windings=None):
        self.buffer, self.watch = None, watch
        self.options = {} if windings is None else {'windings': bool(windings)}

    def __call__(self, q_eddy, magnetic, heat):
        if self.buffer is None:
            self.buffer = array_module_of(q_eddy).zeros(q_eddy.shape, dtype=DTYPE)
        if self.watch is not None:
            self.watch()
        return self.buffer if magnetic.take_loss_power(self.buffer, **self.options) else None
