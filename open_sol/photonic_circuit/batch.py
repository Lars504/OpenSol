"""The spectrum of a circuit for many sets of component values at once.

Parts whose values stay the same are joined to one network first, solved once per frequency with all their reflections
(open_sol.circuit). Its ports are the ports e of the spectrum and the ports m that face a varied part. Per run only the
varied parts D (block diagonal) change:
    x = P D x + Q a,   b = T a + R D x,   P = S_mm, Q = S_me, R = S_em, T = S_ee,
x the waves into the varied parts, a into and b out of the circuit. This is the solve of open_sol.circuit with the other
unknowns eliminated beforehand, so its result differs by round-off only; its cost per run and frequency grows with the
third power of the number of ports of the varied parts, whatever else the circuit holds.

Most parts have their S matrix here for arrays of values; the others (a table over voltage, the fibre) are built run by
run by parts, the reference of all of them."""
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..circuit import Circuit, termination
from ..core.constants import C0
from .components import COMPONENT_TYPES
from .parts import OUTSIDE, _fixed, face_sign, ring_modulator_at_bias
from .validation import evaluated

_CONDITION_LIMIT = 1e12                  # as open_sol.circuit: beyond it light goes round without any loss
_TASK_BYTES = 16 * 1024 ** 2             # of the systems one thread solves at once


# ---- S matrices (runs, frequencies, ports, ports) of values that are numbers or columns (runs, 1) ----
def _matrix(ports, entries) -> np.ndarray:
    """entries {(out, in): value}, each broadcast to (runs or 1, frequencies or 1)."""
    shape = np.broadcast_shapes((1, 1), *(np.shape(value) for value in entries.values()))
    s = np.zeros((*shape, ports, ports), dtype=np.complex128)
    for (row, column), value in entries.items():
        s[..., row, column] = value
    return s


def _two_way(transfer) -> np.ndarray:
    return _matrix(2, {(0, 1): transfer, (1, 0): transfer})


def _field(loss_db):
    return 10.0 ** (-np.asarray(loss_db) / 20.0)


def _guide(values, frequency):
    detuning, length = frequency - C0 / values['wavelength'], values['length']
    omega = 2.0 * math.pi * detuning
    phase = length * (2.0 * math.pi * values['effective_index'] / values['wavelength']
                      + values['group_index'] * omega / C0 + 0.5 * values['beta2'] * omega ** 2)
    return _two_way(_field(values['loss_db_per_m'] * length) * np.exp(-1j * phase))


def _coupler(values, frequency):
    kept = np.sqrt(1.0 - np.asarray(values['loss']))
    through, cross = kept * np.sqrt(1.0 - np.asarray(values['coupling'])), -1j * kept * np.sqrt(values['coupling'])
    return _matrix(4, {**{pair: through for pair in ((2, 0), (0, 2), (3, 1), (1, 3))},
                       **{pair: cross for pair in ((3, 0), (0, 3), (2, 1), (1, 2))}})


def _splitter(values, frequency):
    share = np.sqrt(0.5 * (1.0 - np.asarray(values['loss'])))
    return _matrix(3, {pair: share for pair in ((1, 0), (0, 1), (2, 0), (0, 2))})


def _reflector(values, frequency):
    kept, reflectance = 1.0 - np.asarray(values['loss']), np.asarray(values['reflectance'])
    returned, passed = np.sqrt(reflectance * kept), -1j * np.sqrt((1.0 - reflectance) * kept)
    return _matrix(2, {(0, 0): returned, (1, 1): returned, (0, 1): passed, (1, 0): passed})


def _face(values, frequency):
    return _matrix(2, {(0, 0): face_sign(values) * np.sqrt(values['reflectance']), (0, 1): 1.0, (1, 0): 1.0})


def _ring(values, frequency, resonance, loss_db_per_m):
    """parts.ring_component in closed form. `half`: field after half a round trip, but for the sign that the odd number
    of wavelengths round the ring gives it."""
    length = values['length']
    half = _field(0.5 * loss_db_per_m * length) * np.exp(
        -1j * math.pi * values['group_index'] * length / C0 * (frequency - resonance))
    coupling, drop = np.asarray(values['coupling']), values.get('drop_coupling')
    t = np.sqrt(1.0 - coupling)
    if drop is None:
        return _two_way((t - half ** 2) / (1.0 - t * half ** 2))
    u = np.sqrt(1.0 - np.asarray(drop))
    around = 1.0 - t * u * half ** 2
    bus, other, dropped = (t - u * half ** 2) / around, (u - t * half ** 2) / around, np.sqrt(coupling * drop) * half
    dropped = dropped / around
    return _matrix(4, {(1, 0): bus, (0, 1): bus, (3, 2): other, (2, 3): other, (3, 0): dropped, (0, 3): dropped,
                       (1, 2): dropped, (2, 1): dropped})


def _ring_filter(values, frequency):
    return _ring(values, frequency, C0 / values['resonance_wavelength'], values['loss_db_per_m'])


_BATCHED = {
    'waveguide': _guide, 'directional_coupler': _coupler, 'splitter': _splitter, 'reflector': _reflector,
    'laser': _face, 'receiver': _face, 'ring_filter': _ring_filter, 'ring_filter_add_drop': _ring_filter,
    'termination': lambda values, frequency: _matrix(1, {(0, 0): np.sqrt(values['reflectance'])}),
    'phase_shifter': lambda values, frequency: _two_way(_field(values['loss_db'])
                                                        * np.exp(-1j * np.asarray(values['phase']))),
    'attenuator': lambda values, frequency: _two_way(_field(values['attenuation'])),
    'isolator': lambda values, frequency: _matrix(2, {(0, 1): _field(values['isolation']),
                                                      (1, 0): _field(values['loss_db'])})}
_RING_MODULATORS = ('ring_modulator', 'ring_modulator_add_drop')


def component_matrices(kind, values, varied, frequency, context) -> tuple:
    """(S (runs or 1, frequencies or 1, ports, ports), {run: why it has none}) of a component type with the resolved
    values {param: value}, of which `varied` {param: (runs,)} replaces some. context(run): the parts.BuildContext of a
    part that is built run by run. A run without a matrix holds zeros."""
    if kind in _BATCHED:
        return _BATCHED[kind]({**values, **{name: column[:, None] for name, column in varied.items()}}, frequency), {}
    runs, refused, matrices = next(iter(varied.values())).size, {}, None
    laws = np.zeros((2, runs, 1))                                             # of a ring modulator: resonance, loss
    for run in range(runs):
        own = {**values, **{name: float(column[run]) for name, column in varied.items()}}
        try:
            if kind in _RING_MODULATORS:
                laws[:, run, 0] = ring_modulator_at_bias(own, context(run))
                continue
            s = COMPONENT_TYPES[kind].build(own, context(run)).component.s(frequency)
        except ValueError as error:
            refused[run] = str(error)
            continue
        if matrices is None:
            matrices = np.zeros((runs, *s.shape), dtype=np.complex128)
        matrices[run] = s
    if kind in _RING_MODULATORS:
        laws[0, list(refused)] = 1.0                                          # any number: the run is left out
        columns = {**values, **{name: column[:, None] for name, column in varied.items()}}
        return _ring(columns, frequency, *laws), refused
    if matrices is None:                                                      # every run refused
        ports = len(COMPONENT_TYPES[kind].ports)
        matrices = np.zeros((1, 1, ports, ports), dtype=np.complex128)
    return matrices, refused


# ---- the circuit around the varied parts ----
class ReducedCircuit:
    """Everything but the varied parts, solved at frequency (f,), ascending. outputs, sources: names of ports of the
    spectrum. ValueError for a loop without loss, validation.CircuitError for a part that refuses the frequencies."""

    def __init__(self, checked, varied, frequency, outputs, sources):
        faces, self.slices = [], {}
        for name in varied:
            ports = checked.parts[name].component.ports
            self.slices[name] = slice(len(faces), len(faces) + len(ports))
            faces.extend((name, port) for port in ports)
        external = dict(checked.external)
        external.update({name: (name, OUTSIDE) for name in (*checked.of_kind('light'), *checked.of_kind('detector'))})
        own, facing = set(faces), {}                                          # {port of a varied part: what it meets}
        circuit = Circuit(checked.circuit.title or 'circuit')
        constant = {name: part.component for name, part in checked.parts.items()
                    if part.component is not None and name not in varied}
        for name, component in evaluated(checked, constant, frequency).items():
            circuit.add(name, component)

        def joint(name, *faced):                # a part of no length stands where no constant part does
            circuit.add(name, _fixed([[0.0, 1.0], [1.0, 0.0]], ('a', 'b'), 'joint'))
            facing.update(zip(faced, (f'{name}.a', f'{name}.b')))

        for index, (first, second) in enumerate(checked.connections):
            if first in own and second in own:
                joint(f'joint {index}', first, second)
            elif first in own or second in own:
                face, met = (first, second) if first in own else (second, first)
                facing[face] = '.'.join(met)
            else:
                circuit.connect('.'.join(first), '.'.join(second))
        for index, port in enumerate(checked.loose):
            circuit.add(f'end {index}', termination())
            if port in own:
                facing[port] = f'end {index}.in'
            else:
                circuit.connect('.'.join(port), f'end {index}.in')
        for index, (name, port) in enumerate(external.items()):
            if port in own:
                joint(f'opening {index}', port)
                circuit.expose(f'opening {index}.b', name)
            else:
                circuit.expose('.'.join(port), name)
        for index, face in enumerate(faces):
            circuit.expose(facing[face], f'face {index}')
        s = circuit.solve(frequency).s
        order, met = list(external), slice(len(external), None)
        rows, columns = ([order.index(name) for name in names] for names in (outputs, sources))
        self.around = s[:, met, met]
        self.entering, self.leaving = s[:, met][:, :, columns], s[:, rows][:, :, met]
        self.direct = s[:, rows][:, :, columns]

    def solve(self, matrices, runs) -> tuple:
        """(S (runs, f, outputs, sources), condition (runs,)) for {varied part: S as component_matrices}. A run with
        condition that is `undamped`, inf at a singular system, has no meaningful S."""
        count, points = self.around.shape[1], self.around.shape[0]
        room = max(1, _TASK_BYTES // (16 * count * count))
        if room >= points:
            step = room // points
            tasks = [(slice(start, min(start + step, runs)), slice(None)) for start in range(0, runs, step)]
        else:
            tasks = [(slice(run, run + 1), slice(start, start + room)) for run in range(runs)
                     for start in range(0, points, room)]
        s = np.empty((runs, *self.direct.shape), dtype=np.complex128)
        condition = np.zeros((runs, points))

        def work(task):
            s[task], condition[task] = self._solve(matrices, *task)
        if len(tasks) == 1:
            work(tasks[0])
        else:
            with ThreadPoolExecutor(max_workers=min(len(tasks), os.cpu_count() or 1)) as pool:
                list(pool.map(work, tasks))
        return s, condition.max(axis=1)

    def _solve(self, matrices, runs, points):
        parts = [(self.slices[name], s[runs if s.shape[0] > 1 else slice(None),
                                       points if s.shape[1] > 1 else slice(None)]) for name, s in matrices.items()]
        around, count = self.around[points], self.around.shape[1]
        system = np.zeros((runs.stop - runs.start, *around.shape), dtype=np.complex128)
        for ports, s in parts:
            system[..., ports] = -(around[:, :, ports] @ s)
        system[..., np.arange(count), np.arange(count)] += 1.0
        try:
            inverse = np.linalg.inv(system)
            singular = False
        except np.linalg.LinAlgError:
            singular = ~(np.linalg.cond(system, 1) <= _CONDITION_LIMIT)
            system[singular] = np.eye(count)
            inverse = np.linalg.inv(system)
        condition = np.where(singular, math.inf, _norm(system) * _norm(inverse))
        waves = inverse @ self.entering[points]
        out = np.empty_like(waves)
        for ports, s in parts:
            out[..., ports, :] = s @ waves[..., ports, :]
        return self.direct[points] + self.leaving[points] @ out, condition


def _norm(matrices) -> np.ndarray:
    """Largest absolute column sum."""
    return np.abs(matrices).sum(axis=-2).max(axis=-1)


def undamped(condition) -> np.ndarray:
    return ~(condition <= _CONDITION_LIMIT)
