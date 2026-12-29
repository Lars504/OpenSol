"""S-parameters of the membrane ports: every guided mode of every port as one more right-hand side of the factor of a
driven frequency, their outgoing amplitudes, the power normalisation and the shared core.sparameters matrix. Host numpy."""
# exp(+j omega t). Port p absorbs its strip modes by the block Z (guide_modes header); mode j entering with amplitude 1
# has traces t_j^- and weights r_j^-: load Pi^T (Z t_j^- - r_j^-), solution u_j, traces t = Pi u_j on every port, and the
# outgoing amplitudes are b = Phi^-1 (t - t_j^- on port p). Power-normalised S_ij = b_i sqrt(N_i / N_j) with the bilinear
#   N_k = (omega / 4j) (r_k^T t_k^- - r_k^-T t_k)
# (= the mode's power per |amplitude|^2 when lossless, real > 0): Z and K - omega^2 M are complex symmetric, so S = S^T
# holds with losses as well. Reference planes: the port faces. Guided: Re beta^2 > 0 and a power flux above
# GUIDED_FLUX_FRACTION of the apparent power of its traces and weights (0 of a decaying mode, 1 of a lossless
# propagating one, near them with loss; complex mode pairs of a plate have Re beta^2 > 0 and no flux). An S matrix has one
# set of ports for all its frequencies: the modes guided at every solved frequency are kept, the others are counted.
# Mirror walls: a film port's mode k is mode numbers[k] of the unfolded guide with signs[k] (ports.unfolded_modes), and
# every port on every mirror plane doubles all powers alike, so S of the half model is S of the whole device between
# those modes. A port off a mirror plane is driven together with its image (refused: solver_fem).
import numpy as np

from ...core.sparameters import SParameters
from .plate_ports import PlatePort
from .ports import unfolded_modes

GUIDED_FLUX_FRACTION = 0.1    # power flux / apparent power of a mode that counts as guided
LOAD_COLUMNS = 32             # right-hand sides solved at once (memory: complex128 per unknown and column, twice)
PHASE_REFERENCE = ('outgoing and incoming displacement amplitudes at the port faces, each mode real > 0 where it first '
                   'reaches half its peak from the start of the face (a straight guide of length d: exp(-j beta d))')


def beside_mirror_texts(names, mirrors) -> tuple:
    """(message, consequence) of the refusal of ports that do not end on every mirror plane."""
    return (f"S-parameters: port(s) {', '.join(names)} do not end on the mirror plane ({', '.join(mirrors)}): the mirrored "
            'model excites such a port together with its image, so its column is not that of one port (model the whole '
            'device)',
            'entries of these ports are those of the pair excited together: power sums and reciprocity between them and '
            'ports on the mirror plane do not hold')


def guided_modes(modes) -> np.ndarray:
    """Indices (0-based, ascending) of the modes of a guide_modes.GuideModes that carry power outward (header)."""
    apparent = 0.5 * complex(modes.omega).real * np.sum(np.abs(modes.weights) * np.abs(modes.traces), axis=0)
    return np.flatnonzero((modes.squared.real > 0.0) & (modes.flux > GUIDED_FLUX_FRACTION * apparent))


def mode_normalization(modes, indices) -> np.ndarray:
    """N_k (header) [W per |amplitude|^2] of the modes `indices`, complex with loss."""
    traces, weights = modes.traces[:, indices], modes.weights[:, indices]
    cross = np.sum(weights * traces * (modes.trace_signs - modes.weight_signs)[:, None], axis=0)
    return complex(modes.omega) / 4j * cross


class PortScattering:
    """Per solved frequency the S matrix between every guided mode of every port of a MembraneTriangleSystem (record)
    and the shared SParameters over the modes guided at all of them (sparameters)."""

    def __init__(self, name):
        self.name = str(name)
        self._records = {}   # frequency [Hz] -> ([(port name, mode number)], S (n, n))

    def clear(self) -> None:
        self._records.clear()

    def record(self, frequency, system) -> None:
        """S at `frequency` [Hz] from the factor the system's last solve kept (one solve per guided mode; a repeated
        frequency replaces its matrix)."""
        import scipy.linalg
        frequency = float(frequency)
        omega = 2.0 * np.pi * frequency
        waves = []                       # per port: (port, modes, guided indices, first column)
        count = 0
        for port in system.ports:
            modes = port.modes(omega)
            guided = guided_modes(modes)
            waves.append((port, modes, guided, count))
            count += guided.size
        keys, scale = [], np.empty(count, dtype=np.complex128)
        for port, modes, guided, first in waves:
            numbers, signs = port_mode_numbers(port, modes.count)
            keys += [(port.name, int(number)) for number in numbers[guided]]
            scale[first:first + guided.size] = signs[guided] * np.sqrt(mode_normalization(modes, guided))
        matrix = np.zeros((count, count), dtype=np.complex128)
        for start in range(0, count, LOAD_COLUMNS):
            stop = min(start + LOAD_COLUMNS, count)
            loads = np.zeros((system.pencil.shape[0], stop - start), dtype=np.complex128, order='F')
            incoming = []
            for port, modes, guided, first in waves:
                columns = np.arange(max(first, start), min(first + guided.size, stop))
                chosen = guided[columns - first] if columns.size else guided[:0]
                traces = modes.traces[:, chosen] * modes.trace_signs[:, None]
                weights = modes.weights[:, chosen] * modes.weight_signs[:, None]
                if columns.size:
                    loads[np.ix_(port.positions, columns - start)] += (
                        port.trace_map.T @ (modes.impedance @ traces - weights))
                incoming.append((columns - start, traces))
            solutions = system.solve_loads(loads)
            for (port, modes, guided, first), (columns, traces) in zip(waves, incoming):
                total = port.trace_map @ solutions[port.positions]
                total[:, columns] -= traces
                matrix[first:first + guided.size, start:stop] = scipy.linalg.lu_solve(modes.factor, total)[guided]
        self._records[frequency] = (keys, matrix * scale[:, None] / scale[None, :])

    def sparameters(self) -> tuple:
        """(SParameters over the modes guided at every solved frequency, checks {'power_sum' (f, n) = sum_i |S_ij|^2,
        'reciprocity_residual' (f,) = max |S - S^T| / max |S|, 'left_out_modes' ['<port>:<mode>'] guided at some of the
        frequencies only}); ValueError before a solve or without a common guided mode."""
        if not self._records:
            raise ValueError(f"not solved yet: S-parameters '{self.name}' have no recorded frequency")
        frequencies = sorted(self._records)
        found = [self._records[frequency][0] for frequency in frequencies]
        common = set(found[0]).intersection(*found[1:])
        ports = [key for key in found[0] if key in common]
        left_out = sorted(set().union(*found) - common)
        if not ports:
            raise ValueError(f"S-parameters '{self.name}': no port mode is guided at every solved frequency "
                             f'({frequencies[0]:.6g} .. {frequencies[-1]:.6g} Hz): solve above the cut-off of the first '
                             'mode')
        s = np.empty((len(frequencies), len(ports), len(ports)), dtype=np.complex128)
        for index, (frequency, keys) in enumerate(zip(frequencies, found)):
            rows = [keys.index(key) for key in ports]
            s[index] = self._records[frequency][1][np.ix_(rows, rows)]
        source = f'membrane {self.name}: guided modes of the ports'
        if left_out:
            source += (f" ({len(left_out)} modes guided at some of the frequencies only left out: "
                       f"{', '.join(f'{name}:{mode}' for name, mode in left_out)})")
        result = SParameters(np.array(frequencies), s, tuple(f'{name}:{mode}' for name, mode in ports),
                             tuple(mode for _, mode in ports), tuple(f'port face of {name}' for name, _ in ports),
                             'power', phase_reference=PHASE_REFERENCE, source=source)
        difference = np.max(np.abs(s - np.swapaxes(s, 1, 2)), axis=(1, 2))
        largest = np.max(np.abs(s), axis=(1, 2))
        return result, {'power_sum': np.sum(np.abs(s) ** 2, axis=1),
                        'reciprocity_residual': np.divide(difference, largest, out=np.zeros_like(largest),
                                                          where=largest > 0.0),
                        'left_out_modes': [f'{name}:{mode}' for name, mode in left_out]}


def port_mode_numbers(port, count) -> tuple:
    """(mode numbers, signs) (count,) a port's strip modes are reported with: unfolded across a mirror wall of a film
    port, drawn for a plate port (ports.unfolded_modes)."""
    if isinstance(port, PlatePort):
        return np.arange(1, count + 1), np.ones(count, dtype=np.int64)
    return unfolded_modes(port.mirror_walls, count)
