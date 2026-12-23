"""Coupled transmission lines from their matrices per length over frequency (numpy only): modes, characteristic
impedances, S parameters of a length and a SPICE subcircuit of it. Convention exp(+j omega t)."""
# n conductors over a common reference, voltages V and currents I along +z:
#   dV/dz = -Z I,  Z = R + j omega L;     dI/dz = -Y V,  Y = G + j omega C      (n, n), symmetric
# Modes: Z Y v = gamma^2 v, gamma = alpha + j beta with alpha >= 0; Gamma = (Z Y)^(1/2) = T diag(gamma) T^-1 on the
# voltages, characteristic impedance matrix Zc = Gamma^-1 Z (V = Zc I of waves in one direction).
# A length l is symmetric about its middle: equal voltages on both ends leave the middle open, opposite ones shorted,
#   Y_even = Y H,  Z_odd = H Z,  H = Gamma^-1 tanh(Gamma l / 2),
#   S_even = (1 - z0 Y_even) (1 + z0 Y_even)^-1,  S_odd = (Z_odd - z0) (Z_odd + z0)^-1,
#   S_near,near = (S_even + S_odd) / 2,  S_far,near = (S_even - S_odd) / 2
# which stays exact for a line that is short, lossless or many wavelengths long.
import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .circuit_export import lumped_subckt, port_tokens, spice_name
from .constants import C0

NEPER_DB = 20.0 / math.log(10.0)
CELLS_PER_WAVELENGTH = 20
MOST_CELLS = 500
_NO_LOSS = 1e-12         # |Re gamma| / |gamma| below which the root's sign follows from beta > 0


@dataclass(frozen=True, eq=False)
class CoupledLines:
    """names (n,), frequency (f,) [Hz] > 0 ascending; resistance [ohm/m], inductance [H/m], conductance [S/m],
    capacitance [F/m]: (f, n, n), Maxwell form (conductance, capacitance: row sums to the reference)."""
    names: tuple
    frequency: np.ndarray
    resistance: np.ndarray
    inductance: np.ndarray
    conductance: np.ndarray
    capacitance: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, 'names', tuple(self.names))
        frequency = np.asarray(self.frequency, dtype=np.float64)
        if frequency.ndim != 1 or not frequency.size or np.any(frequency <= 0.0) or np.any(np.diff(frequency) <= 0.0):
            raise ValueError('CoupledLines: frequencies must be > 0 and ascending')
        object.__setattr__(self, 'frequency', frequency)
        shape = (frequency.size, len(self.names), len(self.names))
        for name in ('resistance', 'inductance', 'conductance', 'capacitance'):
            matrix = np.asarray(getattr(self, name), dtype=np.float64)
            if matrix.shape != shape or not np.all(np.isfinite(matrix)):
                raise ValueError(f'CoupledLines: {name} must be finite and of shape {shape}, got {matrix.shape}')
            object.__setattr__(self, name, matrix)

    @property
    def omega(self) -> np.ndarray:
        return 2.0 * math.pi * self.frequency

    @cached_property
    def series(self) -> np.ndarray:
        """Z [ohm/m]."""
        return self.resistance + 1j * self.omega[:, None, None] * self.inductance

    @cached_property
    def shunt(self) -> np.ndarray:
        """Y [S/m]."""
        return self.conductance + 1j * self.omega[:, None, None] * self.capacitance

    @cached_property
    def modes(self) -> tuple:
        """(gamma (f, n) [1/m], voltages T (f, n, n), a mode per column, largest entry 1), each mode followed over the
        frequencies by its voltages; at the first frequency the slowest wave comes first."""
        squares, vectors = np.linalg.eig(self.series @ self.shunt)
        gamma = np.sqrt(squares.astype(np.complex128))
        gamma = np.where((np.abs(gamma.real) <= _NO_LOSS * np.abs(gamma)) & (gamma.imag < 0.0), -gamma, gamma)
        count = len(self.names)
        for f in range(self.frequency.size):
            if f == 0:
                order = np.argsort(-gamma[0].imag, kind='stable')
            else:
                overlap = np.abs(np.linalg.solve(vectors[f - 1], vectors[f]))
                overlap /= np.linalg.norm(overlap, axis=0)
                order = np.empty(count, dtype=np.int64)
                for _ in range(count):
                    old, new = np.unravel_index(np.argmax(overlap), overlap.shape)
                    order[old] = new
                    overlap[old], overlap[:, new] = -1.0, -1.0
            gamma[f], vectors[f] = gamma[f, order], vectors[f][:, order]
            largest = np.argmax(np.abs(vectors[f]) > (1.0 - 1e-6) * np.abs(vectors[f]).max(axis=0), axis=0)
            vectors[f] = vectors[f] / vectors[f][largest, np.arange(count)]
        return gamma, vectors

    def _function(self, values) -> np.ndarray:
        """T diag(values (f, n)) T^-1."""
        _, vectors = self.modes
        scaled = vectors * values[:, None, :]
        return np.swapaxes(np.linalg.solve(np.swapaxes(vectors, 1, 2), np.swapaxes(scaled, 1, 2)), 1, 2)

    @cached_property
    def characteristic_impedance(self) -> np.ndarray:
        """Zc (f, n, n) [ohm]."""
        return self._function(1.0 / self.modes[0]) @ self.series

    @cached_property
    def mode_impedance(self) -> np.ndarray:
        """(f, n) [ohm]: voltage over current of a mode on the conductor with its largest voltage (one line: Zc; the
        even and odd impedance of two equal ones)."""
        vectors = self.modes[1]
        currents = np.linalg.solve(self.characteristic_impedance, vectors)
        row = np.argmax(np.abs(vectors) > 1.0 - 1e-6, axis=1)[:, None, :]
        return (np.take_along_axis(vectors, row, axis=1) / np.take_along_axis(currents, row, axis=1))[:, 0]

    @property
    def effective_index(self) -> np.ndarray:
        """(f, n) c beta / omega."""
        return C0 * self.modes[0].imag / self.omega[:, None]

    @property
    def loss_db_per_m(self) -> np.ndarray:
        return NEPER_DB * self.modes[0].real

    def s_parameters(self, length, reference=50.0) -> np.ndarray:
        """(f, 2 n, 2 n) of `length` [m] at the real reference impedance [ohm]: ports 1..n the near ends in the order of
        names, n+1..2n the far ends."""
        if not (length > 0.0 and reference > 0.0):
            raise ValueError(f'CoupledLines: length and reference must be > 0, got {length} and {reference}')
        gamma = self.modes[0]
        half = self._function(np.tanh(0.5 * length * gamma) / gamma)
        unit = np.eye(len(self.names))
        admittance, impedance = reference * (self.shunt @ half), (half @ self.series) / reference
        even = np.linalg.solve(unit + admittance, unit - admittance)      # functions of one matrix commute
        odd = np.linalg.solve(impedance + unit, impedance - unit)
        near, far = 0.5 * (even + odd), 0.5 * (even - odd)
        return np.block([[near, far], [far, near]])

    def subckt(self, name, length, index=-1, comment=None, model_check=None) -> str:
        """SPICE subcircuit of `length` [m] with the matrices at one frequency (index): pins the near ends <line>_1, the
        far ends <line>_2 and ref; a ladder of equal cells, series R and L with their mutual parts between shunt C and
        G, CELLS_PER_WAVELENGTH per shortest wavelength. ValueError beyond MOST_CELLS and for matrices no such circuit
        has."""
        label = f"line subcircuit '{name}'"
        subckt = spice_name(name, f'{label} name')
        wires = port_tokens(label, self.names, reference=True)
        cells = max(1, math.ceil(CELLS_PER_WAVELENGTH * length * float(self.modes[0][index].imag.max())
                                 / (2.0 * math.pi)))
        if cells > MOST_CELLS:
            raise ValueError(f'{label}: {cells} cells of a twentieth wavelength at {self.frequency[index]:.4g} Hz, the '
                             f'limit is {MOST_CELLS}: shorten the line or end the frequencies lower')
        step = length / cells
        check = {} if model_check is None else {'model_check': model_check}
        conductance = self.conductance[index]
        lossy = np.max(np.abs(conductance)) > 1e-12 * self.omega[index] * np.max(np.abs(self.capacitance[index]))

        def shunt(which, share):
            return lumped_subckt(f'{subckt}_{which}', wires, 'node', capacitance=self.capacitance[index] * share * step,
                                 conductance=conductance * share * step if lossy else None, **check)

        blocks = [lumped_subckt(f'{subckt}_series', wires, 'pair', resistance=self.resistance[index] * step,
                                inductance=self.inductance[index] * step, **check), shunt('end', 0.5)]
        if cells > 1:
            blocks.append(shunt('shunt', 1.0))
        nodes = [[f'{wire}_1' for wire in wires]] + [[f'_{wire}_{k}' for wire in wires] for k in range(1, cells)] + [
            [f'{wire}_2' for wire in wires]]
        lines = ['* ' + text for text in str(comment).splitlines()] if comment else []
        lines += [f'* coupled lines, length {length:.6g} m, {cells} cells, matrices at {self.frequency[index]:.6g} Hz',
                  *(line for block in blocks for line in block.splitlines()),
                  f".subckt {subckt} {' '.join(nodes[0] + nodes[-1])} ref"]
        for k, ends in enumerate(nodes):
            kind = 'end' if k in (0, cells) else 'shunt'
            lines.append(f"Xshunt{k} {' '.join(ends)} ref {subckt}_{kind}")
            if k < cells:
                pairs = ' '.join(f'{first} {second}' for first, second in zip(ends, nodes[k + 1]))
                lines.append(f'Xseries{k + 1} {pairs} {subckt}_series')
        return '\n'.join(lines + [f'.ends {subckt}']) + '\n'
