"""Passive multiport Foster networks (numpy only): the step response Z(t) = sum_k g_k g_k^T (1 - exp(-t / tau_k)) of a
reduced symmetric diffusion model (thermal impedances between heat sources) and its SPICE subcircuit."""
# Multiport form of the subcircuit: mode k is a node _n<k> with 1 ohm (and tau_k farad) to ref, fed by the port
# currents, tau_k dx_k/dt + x_k = sum_j g_jk I_j, and port i reads V_i = sum_k g_ik x_k: current-controlled current
# sources (F) into the mode nodes, voltage-controlled ones (G) into a 1 ohm summing node _s<i>, buffered to the pin (E)
# behind its 0 V sense source. The power taken from the ports is sum_k x_k (tau_k x_k' + x_k): stored plus dissipated,
# so the network is passive whatever the gains. One port: the plain chain of R_k = g_k^2 parallel to C_k = tau_k / R_k.
import math
from dataclasses import dataclass

import numpy as np

from .circuit_export import REFERENCE_PIN, port_tokens, spice_name


def step_response(time_constants, gains, times) -> np.ndarray:
    """(len(times), n, n) sum_k g_ik g_jk (1 - exp(-t / tau_k)); tau_k = 0 responds at once."""
    times = np.atleast_1d(np.asarray(times, dtype=np.float64))
    slow = time_constants > 0.0
    rise = np.ones((times.size, time_constants.size))
    rise[:, slow] = -np.expm1(-times[:, None] / time_constants[slow])
    return np.einsum('ik,tk,jk->tij', gains, rise, gains)


@dataclass(frozen=True, eq=False)
class FosterNetwork:
    """names of the n ports, gains (n, m) [sqrt(ohm)], time_constants (m,) [s] >= 0 (0: at once)."""
    names: tuple
    gains: np.ndarray
    time_constants: np.ndarray

    def __post_init__(self):
        shape = np.shape(self.gains)
        if len(shape) != 2 or shape != (len(self.names), np.size(self.time_constants)):
            raise ValueError(f'Foster network: gains {shape} for {len(self.names)} ports and '
                             f'{np.size(self.time_constants)} time constants')
        if not np.all(np.isfinite(self.gains)) or not np.all(np.asarray(self.time_constants) >= 0.0):
            raise ValueError('Foster network: gains must be finite and time constants >= 0')

    @property
    def resistance(self) -> np.ndarray:
        """(n, n) Z(t -> inf)."""
        return self.gains @ self.gains.T

    def impedance(self, times) -> np.ndarray:
        """(len(times), n, n) step responses Z_ij(t)."""
        return step_response(self.time_constants, self.gains, times)

    def subckt(self, name, comment=None) -> str:
        """SPICE `.subckt <name> <ports> ref` text of the network (header)."""
        label = f"Foster network '{name}'"
        ports = port_tokens(label, self.names, reference=True)
        lines = ['* ' + text for text in str(comment).splitlines()] if comment else []
        lines.append(f'* {self.time_constants.size} time constants from {_number(np.min(self.time_constants))} s to '
                     f'{_number(np.max(self.time_constants))} s; ports: '
                     + ' '.join(f'{k + 1}={port}' for k, port in enumerate(ports)))
        subckt = spice_name(name, f'{label} name')
        body = self._chain(ports[0]) if len(ports) == 1 else self._modes(ports)
        return '\n'.join(lines + [f".subckt {subckt} {' '.join(ports)} {REFERENCE_PIN}"] + body
                         + [f'.ends {subckt}']) + '\n'

    def _chain(self, port) -> list:
        resistances = self.gains[0] ** 2
        nodes = [port] + [f'_a{k + 1}' for k in range(resistances.size - 1)] + [REFERENCE_PIN]
        lines = []
        for k, (value, tau) in enumerate(zip(resistances, self.time_constants)):
            lines.append(f'R{k + 1} {nodes[k]} {nodes[k + 1]} {_number(value)}')
            if tau > 0.0:
                lines.append(f'C{k + 1} {nodes[k]} {nodes[k + 1]} {_number(tau / value)}')
        return lines

    def _modes(self, ports) -> list:
        lines = []
        for i, port in enumerate(ports):
            lines += [f'V{i + 1} {port} _p{i + 1} 0', f'E{i + 1} _p{i + 1} {REFERENCE_PIN} _s{i + 1} {REFERENCE_PIN} 1',
                      f'Rs{i + 1} _s{i + 1} {REFERENCE_PIN} 1']
        for k, tau in enumerate(self.time_constants):
            node = f'_n{k + 1}'
            lines.append(f'Rn{k + 1} {node} {REFERENCE_PIN} 1')
            if tau > 0.0:
                lines.append(f'Cn{k + 1} {node} {REFERENCE_PIN} {_number(tau)}')
            for i in range(len(ports)):
                gain = _number(self.gains[i, k])
                if float(gain) != 0.0:
                    lines += [f'F{i + 1}_{k + 1} {REFERENCE_PIN} {node} V{i + 1} {gain}',
                              f'G{i + 1}_{k + 1} {REFERENCE_PIN} _s{i + 1} {node} {REFERENCE_PIN} {gain}']
        return lines


def _number(value) -> str:
    if not math.isfinite(value):
        raise ValueError(f'Foster network: non-finite value {value}')
    return '%.12g' % float(value)
