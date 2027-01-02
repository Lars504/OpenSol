"""Data link through a photonic circuit: light in both directions, with every reflection, over one period of a pattern
that repeats for ever.

Method. Parts that do not change in time multiply each spectral line by a number, modulators multiply each moment (a
ring: solve its mode equation). All parts between the modulators are therefore solved first, at every spectral line, as
one circuit with all reflections (open_sol.circuit). What is left are the waves x into the ports of the modulators,
    x = P M x + s,
s the light of the lasers there, P(f) that circuit from the modulators' ports back to them, M(t) the modulators. GMRES
solves this linear system with (1 - P <M>)^-1 as right preconditioner, <M> the modulators at their time average: the
steady field of a resonance is then in the first step, and only what the modulation adds is iterated. It stops at a true
residual of TOLERANCE and never returns an unconverged state. Without a path back to a modulator the iteration is the
one-way chain and ends after as many steps as modulators follow each other.

The state found is the one that repeats with the pattern. Delays longer than the pattern wrap round, as they do for a
pattern that has run for ever. A build-up from darkness and temperatures that change meanwhile (heat is far slower than
the data: temperature) are not in it. Rings that their light warms (absorbed_share) have the temperature that the mean
light over the pattern gives them: self_heating finds it, with solves of this kind for the shortest pattern.

A laser that reacts to light coming back (returning_light 'acts') need not repeat with the pattern. feedback.react
follows it in time together with the same circuit first; its last period is its light in the solve above."""
import math
from dataclasses import dataclass

import numpy as np

from ..circuit import Circuit, termination
from ..core.host_memory import available_bytes
from ..core.memory_shortage import host_shortage
from ..photonic_link.eye import count_errors, estimate_ber, eye_diagram, eye_levels
from ..photonic_link.modulators import continuous_wave, optical_waveform
from .document import LINK
from .feedback import march_bytes, react
from .parts import OUTSIDE
from .self_heating import entering_power, settle
from .spectrum import laser_estimates
from .temperature import self_heated
from .validation import CircuitError, evaluated, issue_dict

TOLERANCE = 1e-10                        # true residual |x - P M x - s| / |s|
_MOST_ITERATIONS = 300
_OUTSIDE_A_TABLE = 1e-4                  # largest fraction of the light at a part outside its tabulated frequencies
_MOST_TRACES = 200_000                   # of an eye diagram
_SHORTEST = 7                            # pattern order of the solves that look for temperatures


# ---- results ----
@dataclass(frozen=True, eq=False)
class LaserReport:
    """returned_power: mean power that arrives at the laser [W]. reaction: feedback.LaserReaction of a laser that the
    returning light acts on, else None."""
    name: str
    emitted_power: float
    returned_power: float
    frequency_offset: float              # used, on a spectral line [Hz]
    reaction: object = None

    @property
    def feedback(self) -> float:
        """Returned over emitted power [dB]; -inf without any."""
        return 10.0 * math.log10(self.returned_power / self.emitted_power) if self.returned_power > 0.0 else -math.inf


@dataclass(frozen=True, eq=False)
class ReceiverReport:
    """power (n,): light that enters [W]; signal, noise (n,): current and standard deviation of its noise [A]. pattern:
    the instance compared with. estimate, optical (levels of the power), count, eye: photonic_link.eye, None without a
    pattern, without an open order of the levels (then an issue says so), count also without noisy repeats. An inverted
    eye (estimate.levels.inverted) is judged as the receiver's `polarity` says; extinction ratio and modulation
    amplitude have no sign."""
    name: str
    power: np.ndarray
    signal: np.ndarray
    noise: np.ndarray
    pattern: str = None
    estimate: object = None
    optical: object = None
    count: object = None
    eye: object = None

    def to_dict(self) -> dict:
        return {'name': self.name, 'pattern': self.pattern, 'mean_power': float(np.mean(self.power)),
                'power': self.power, 'signal': self.signal, 'noise': self.noise,
                'log10_ber': None if self.estimate is None else self.estimate.log10_ber,
                'levels': None if self.estimate is None else _levels_dict(self.estimate.levels),
                'bathtub': None if self.estimate is None else self.estimate.phase_log10_ber,
                'extinction_ratio': None if self.optical is None else self.optical.extinction_ratio,
                'modulation_amplitude': None if self.optical is None else self.optical.modulation_amplitude,
                'counted': None if self.count is None else {
                    'errors': self.count.errors, 'bits': self.count.bits, 'ber': self.count.ber,
                    'lower': self.count.lower, 'upper': self.count.upper},
                'eye': None if self.eye is None else {
                    'times': self.eye.times, 'edges': self.eye.edges, 'histogram': self.eye.histogram}}


def _levels_dict(levels) -> dict:
    return {'delay': int(levels.delay), 'phase': int(levels.phase), 'inverted': bool(levels.inverted),
            'means': levels.means, 'deviations': levels.deviations, 'thresholds': levels.thresholds,
            'q_factors': levels.q_factors, **({'mirrored': True} if levels.mirrored else {})}


@dataclass(frozen=True, eq=False)
class LinkResult:
    """leaving, arriving: {'<instance>.<port>': envelope (n,) [sqrt(W)] around reference_frequency} of the light out of
    and into every optical port. temperature: temperature.TemperatureReport, None where it does nothing."""
    time_step: float
    reference_frequency: float
    symbol_rate: float
    samples_per_symbol: int
    leaving: dict
    arriving: dict
    external: dict                       # {external port name: '<instance>.<port>'}
    connections: list                    # [(index in the circuit, first port, second port)]
    drives: dict                         # {pattern instance: (symbols (m,), voltages (n,) [V])}
    lasers: dict                         # {instance: LaserReport}
    receivers: dict                      # {instance: ReceiverReport}
    iterations: int
    residual: float
    issues: list
    temperature: object = None
    analysis = LINK

    @property
    def time(self) -> np.ndarray:
        """(n,) [s]."""
        return self.time_step * np.arange(next(iter(self.leaving.values())).size)

    def arrays(self) -> dict:
        """{name: array} for a file: every wave, drive and received signal."""
        result = {'time': self.time}
        for kind, waves in (('leaving', self.leaving), ('arriving', self.arriving)):
            result.update({f'{kind}/{port}': wave for port, wave in waves.items()})
        for name, (symbols, voltages) in self.drives.items():
            result.update({f'symbols/{name}': symbols, f'voltage/{name}': voltages})
        for name, report in self.receivers.items():
            result.update({f'signal/{name}': report.signal, f'noise/{name}': report.noise})
            if report.eye is not None:
                result.update({f'eye/{name}/times': report.eye.times, f'eye/{name}/edges': report.eye.edges,
                               f'eye/{name}/histogram': report.eye.histogram})
        return result

    def to_dict(self) -> dict:
        """Numpy arrays (real) and plain values: {'analysis', 'issues', 'time' (n,) [s], 'reference_frequency',
        'symbol_rate', 'samples_per_symbol', 'iterations', 'residual', 'external_ports': [{'name', 'port',
        'mean_power', 'power' (n,) [W], 'phase' (n,) [rad]}], 'connections': [{'index', 'first', 'second',
        'forward_power', 'backward_power'}] (mean [W], forward is first to second), 'drives': [{'name', 'symbols',
        'voltage'}], 'lasers': [{'name', 'emitted_power', 'returned_power', 'feedback' [dB] or None,
        'frequency_offset', of one that reacts also 'reaction' (LaserReaction.to_dict)}], 'receivers':
        [ReceiverReport.to_dict()]}, and 'temperature' (TemperatureReport.to_dict) where there is one."""
        ports = []
        for name, port in self.external.items():
            wave = self.leaving[port]
            ports.append({'name': name, 'port': port, 'mean_power': _mean_power(wave), 'power': np.abs(wave) ** 2,
                          'phase': np.angle(wave)})
        return {
            'analysis': LINK, 'issues': [issue_dict(issue) for issue in self.issues], 'time': self.time,
            'reference_frequency': self.reference_frequency, 'symbol_rate': self.symbol_rate,
            'samples_per_symbol': self.samples_per_symbol, 'iterations': self.iterations, 'residual': self.residual,
            'external_ports': ports,
            'connections': [{'index': index, 'first': first, 'second': second,
                             'forward_power': _mean_power(self.leaving[first]),
                             'backward_power': _mean_power(self.leaving[second])}
                            for index, first, second in self.connections],
            'drives': [{'name': name, 'symbols': symbols, 'voltage': voltages}
                       for name, (symbols, voltages) in self.drives.items()],
            'lasers': [{'name': name, 'emitted_power': report.emitted_power, 'returned_power': report.returned_power,
                        'feedback': report.feedback if report.returned_power > 0.0 else None,
                        'frequency_offset': report.frequency_offset,
                        **({} if report.reaction is None else {'reaction': report.reaction.to_dict()})}
                       for name, report in self.lasers.items()],
            'receivers': [report.to_dict() for report in self.receivers.values()],
            **({} if self.temperature is None else {'temperature': self.temperature.to_dict()})}


def _mean_power(wave) -> float:
    return float(np.vdot(wave, wave).real / wave.size)


# ---- the run ----
@dataclass(frozen=True, eq=False)
class _Solution:
    """The light of one period. drives, lasers: as in LinkResult and _sources; the others: _waves."""
    step: float
    drives: dict
    sources: dict
    offsets: dict
    leaving: dict
    arriving: dict
    iterations: int
    residual: float
    reactions: dict


def _solved(checked, order, light) -> _Solution:
    settings = checked.settings
    samples = settings['samples_per_symbol']
    size, step = (2 ** order - 1) * samples, 1.0 / (settings['symbol_rate'] * samples)
    drives = {name: checked.parts[name].pattern for name in dict.fromkeys(checked.drives.values())}
    for name, pattern in drives.items():
        symbols = pattern.symbols(order)
        drives[name] = symbols, pattern.drive(symbols, samples)
    sources, offsets = _sources(checked, size, step, light)
    return _Solution(step, drives, sources, offsets, *_waves(checked, drives, sources, size, step))


def _warmed(checked, light) -> _Solution:
    """With the rings at the temperature their light gives them; a laser with a given envelope needs its own pattern."""
    order = checked.settings['pattern_order']
    powers = {name: _mean_power(wave) for name, wave in _sources(
        checked, (2 ** order - 1) * checked.settings['samples_per_symbol'],
        1.0 / (checked.settings['symbol_rate'] * checked.settings['samples_per_symbol']), light)[0].items()}

    def lost(order):
        def solve(trial, rings):
            solution = _solved(trial, order, light)
            return {name: sum(_mean_power(solution.arriving[name, port]) - _mean_power(solution.leaving[name, port])
                              for port in trial.parts[name].component.ports) for name in rings}, solution
        return solve
    return settle(checked, entering_power(checked, powers), lost(order if light else _SHORTEST), lost(order))


def run_link(checked, light=None) -> LinkResult:
    """Of a validation.CheckedCircuit without errors. light: {laser instance: envelope (n,) [sqrt(W)] around the
    reference frequency} instead of its steady light, e.g. of laser.LumpedLaser at the time step of the link; its noise
    does not repeat with the pattern (`skip`). Not for a laser that reacts to returning light."""
    settings, light = checked.settings, light or {}
    found = _warmed(checked, light) if self_heated(checked) else _solved(checked, settings['pattern_order'], light)
    step, drives, leaving, arriving = found.step, found.drives, found.leaving, found.arriving
    lasers = {}
    for name, source in checked.of_kind('light').items():
        report = LaserReport(name, _mean_power(found.sources[name]), _mean_power(arriving[name, 'out']),
                             found.offsets[name])
        lasers[name] = report
        if name in found.reactions:
            offset, reaction = found.reactions[name]
            lasers[name] = LaserReport(name, report.emitted_power, report.returned_power, offset, reaction)
            _judge_reaction(checked, lasers[name])
        elif report.feedback > source.feedback_limit:
            checked.add('warning', ('instances', name),
                        f'light at {report.feedback:.1f} dB of its power comes back to the laser (reported above '
                        f'{source.feedback_limit:g} dB). The calculation leaves the laser steady; a real one can '
                        'shift its wavelength and become noisy. Add an isolator or reduce the reflections')
    noise = max((source.intensity_noise for source in checked.of_kind('light').values()), default=0.0)
    receivers = {name: _receive(checked, name, detector, arriving[name, 'in'], step, drives, noise, index)
                 for index, (name, detector) in enumerate(checked.of_kind('detector').items())}
    return LinkResult(
        step, checked.frequency, settings['symbol_rate'], settings['samples_per_symbol'],
        {'.'.join(port): wave for port, wave in leaving.items()},
        {'.'.join(port): wave for port, wave in arriving.items()},
        {name: '.'.join(port) for name, port in checked.external.items()},
        [(index, '.'.join(first), '.'.join(second))
         for index, (first, second) in zip(checked.connection_index, checked.connections)],
        drives, lasers, receivers, found.iterations, found.residual, checked.issues, checked.temperature)


def _judge_reaction(checked, report):
    if report.reaction.settled is False:
        estimate = report.reaction.estimate
        onset = '' if estimate is None or estimate.critical_level is None else (
            f' Instability is expected above about {estimate.critical_level:.0f} dB.')
        checked.add('warning', ('instances', report.name),
                    f'the laser does not settle: the last two periods of the pattern differ by '
                    f'{100.0 * report.reaction.difference:.2g} %. Light at {report.feedback:.1f} dB of its power comes '
                    f'back.{onset} Either this feedback makes it unstable, and then the result shows one stretch of a '
                    'light that keeps changing, or it needs a longer laser run-in. Skip a few symbols: the ends of the '
                    'stretch do not meet')


def _sources(checked, size, step, light):
    """({laser: envelope (n,) it sends out}, {laser: its frequency offset [Hz], on a spectral line}); of a laser that
    reacts to returning light what it sends without any."""
    lasers = checked.of_kind('light')
    unknown = sorted(set(light).difference(lasers))
    if unknown:
        raise ValueError(f'light for {", ".join(unknown)}: no such laser; there are {", ".join(lasers)}')
    envelopes, offsets = {}, {}
    for index, (name, source) in enumerate(lasers.items()):
        line = round(source.frequency_offset * size * step)
        offsets[name] = line / (size * step)
        if name in light and source.dynamics is not None:
            raise ValueError(f"light for {name}: returning light acts on this laser, so the link calculates its light. "
                             "Set its returning_light to 'reported' to give it")
        if name in light:
            envelopes[name] = optical_waveform(light[name])
            if envelopes[name].size != size:
                raise ValueError(f'light for {name}: the link has {size} samples of {step:.6g} s, got '
                                 f'{envelopes[name].size}')
            if not np.any(envelopes[name]):
                raise ValueError(f'light for {name}: the envelope is dark')
            continue
        steady = continuous_wave(source.power, size, step, 0.0 if source.dynamics is not None else source.linewidth,
                                 seed=(checked.settings['seed'], 0, index))
        envelopes[name] = steady * np.exp(2j * math.pi * ((line * np.arange(size)) % size) / size)
    return envelopes, offsets


# ---- waves ----
def _waves(checked, drives, sources, size, step):
    """({port: envelope out of it}, {port: envelope into it}, iterations, residual, {laser: (frequency offset [Hz],
    LaserReaction)} of the lasers that react, whose light in `sources` is replaced)."""
    offsets = np.fft.fftfreq(size, step)
    operators, faces = [], []                    # of the driven modulators; faces: their ports, in the order of x
    for name, pattern in checked.drives.items():
        part = checked.parts[name]
        try:
            operator = part.modulator.operator(drives[pattern][1], step, checked.frequency)
        except ValueError as error:
            checked.add('error', ('instances', name), str(error))
            continue
        operators.append((operator, slice(len(faces), len(faces) + len(part.component.ports))))
        faces.extend((name, port) for port in part.component.ports)
    checked.raise_errors()
    partner = {}
    for first, second in checked.connections:
        partner[first], partner[second] = second, first
    components = {name: part.link_component or part.component for name, part in checked.parts.items()
                  if part.component is not None and name not in checked.drives}

    # the parts between the modulators as one circuit; its external ports: the lasers, then what faces a modulator
    face_index = {face: index for index, face in enumerate(faces)}
    joined = [pair for pair in checked.connections if pair[0] not in face_index and pair[1] not in face_index]
    ends = [port for port in (*checked.loose, *checked.external.values()) if port not in face_index]
    met = [(index, partner[face]) for index, face in enumerate(faces) if partner.get(face, face) not in face_index]
    _check_memory(checked, components, len(joined) + len(ends), len(sources) + len(met), len(faces), size, step)

    def solve(order):
        circuit = Circuit(checked.circuit.title or 'circuit')
        for name, component in evaluated(checked, components, checked.frequency + order).items():
            circuit.add(name, component)
        for first, second in joined:
            circuit.connect('.'.join(first), '.'.join(second))
        for index, port in enumerate(ends):
            circuit.add(f'end {index}', termination())
            circuit.connect('.'.join(port), f'end {index}.in')
        for port in (*((name, OUTSIDE) for name in sources), *(port for _, port in met)):
            circuit.expose('.'.join(port))
        try:
            return circuit.solve_waves(checked.frequency + order)
        except ValueError as error:                                                             # a loop without loss
            _fail(checked, str(error), error)

    solved = solve(np.fft.fftshift(offsets))                                                    # ascending
    rows, inner = np.array([index for index, _ in met], dtype=np.intp), slice(len(sources), None)
    between = [(index, face_index[partner[face]]) for index, face in enumerate(faces)
               if partner.get(face) in face_index]
    reactions = {}
    if checked.reacting_lasers:
        estimates = laser_estimates(checked)
        found = react(checked, sources, operators, len(faces), rows, between, np.fft.ifftshift(solved.s, axes=0),
                      lambda near: solve(near).s, step, estimates)
        for name, (light, offset, reaction) in found.items():
            sources[name], reactions[name] = light, (offset, reaction)
    emitted = np.fft.fft(np.stack(list(sources.values())))
    x = y = np.zeros((0, size), dtype=np.complex128)
    iterations, residual = 0, 0.0
    if faces:
        s = np.fft.ifftshift(solved.s[:, inner], axes=0)
        x, y, iterations, residual = _solve_modulators(checked, operators, s, rows, between, emitted, offsets,
                                                       len(faces))

    # all other waves follow from what lasers and modulators send out
    given = np.fft.fftshift(np.concatenate((emitted, y[rows])), axes=1)
    inside = np.fft.ifftshift(np.einsum('fie,ef->if', solved.incoming, given), axes=1)
    arriving = dict(zip(solved.connected, inside))
    arriving.update(zip(faces, x))
    arriving.update({port: y[index] for index, port in met})
    leaving = {port: arriving[other] for port, other in partner.items()}
    leaving.update({port: arriving.pop((f'end {index}', 'in')) for index, port in enumerate(ends)})
    leaving.update({face: y[index] for index, face in enumerate(faces) if face not in partner})
    _check_tables(checked, arriving, offsets)
    leaving = {port: np.fft.ifft(wave) for port, wave in leaving.items()}
    arriving = {port: leaving[partner[port]] if port in partner else np.zeros(size, dtype=np.complex128)
                for port in leaving}
    return leaving, arriving, iterations, residual, reactions


def _solve_modulators(checked, operators, s, rows, between, emitted, offsets, count):
    """(x, y = M x, iterations, residual): spectra (count, n) of the waves into and out of the modulators' ports. s
    (n, r, l + r): the circuit around them, from the l lasers and the r modulator ports `rows` that face it to those
    ports; between: pairs (i, j) of modulator ports joined to each other."""
    size, lasers = offsets.size, emitted.shape[0]
    first, second = (np.array([pair[k] for pair in between], dtype=np.intp) for k in (0, 1))

    def modulated(x):
        waves, y = np.fft.ifft(x), np.empty_like(x)
        for operator, ports in operators:
            y[ports] = operator.apply(waves[ports])
        return np.fft.fft(y)

    def returned(y):
        x = np.zeros((count, size), dtype=np.complex128)
        x[rows] = np.einsum('fij,jf->if', s[:, :, lasers:], y[rows])
        x[first] = y[second]
        return x

    source = np.zeros((count, size), dtype=np.complex128)
    source[rows] = np.einsum('fij,jf->if', s[:, :, :lasers], emitted)
    path = np.zeros((size, count, count), dtype=np.complex128)                                  # P, then P <M>
    path[:, rows[:, None], rows] = s[:, :, lasers:]
    path[:, first, second] = 1.0
    for operator, ports in operators:
        path[:, :, ports] = path[:, :, ports] @ operator.average(offsets)
    try:
        steady = np.linalg.inv(np.eye(count) - path)
    except np.linalg.LinAlgError as error:
        _fail(checked, 'light circulates through a modulator without any loss: add loss or move the wavelength', error)
    del path

    def conditioned(z):
        return np.einsum('fij,jf->if', steady, z)

    def system(z):
        x = conditioned(z)
        return x - returned(modulated(x))

    room = available_bytes()
    limit = _MOST_ITERATIONS if room is None else max(10, min(_MOST_ITERATIONS, room // (32 * count * size)))
    z, iterations, residual = _gmres(system, source, TOLERANCE, limit)
    if not residual <= TOLERANCE:
        _fail(checked, f'the light between the parts did not settle: residual {residual:.2g} after {iterations} steps '
                       f'(needed {TOLERANCE:g}). Light circulates many times through a modulator that changes a lot; '
                       'more loss, a weaker drive or a shorter path helps' + (
                           '' if limit == _MOST_ITERATIONS else '. Memory allowed no more steps'))
    x = conditioned(z)
    return x, modulated(x), iterations, residual


def _gmres(system, b, tolerance, limit):
    """(z, steps, |b - system(z)| / |b|) of a linear map of complex arrays shaped as b: GMRES with modified
    Gram-Schmidt, started again from the true residual where the updated one drifted from it."""
    scale, solution, steps, residual = float(np.linalg.norm(b)), np.zeros_like(b), 0, b
    if scale == 0.0:
        return solution, 0, 0.0
    while True:
        start = float(np.linalg.norm(residual))
        if start <= tolerance * scale or steps >= limit or not math.isfinite(start):
            return solution, steps, start / scale
        basis, columns, rotations, right = [residual / start], [], [], [complex(start)]
        while steps < limit:
            image, column = system(basis[-1]), []
            for vector in basis:
                column.append(complex(np.vdot(vector, image)))
                image -= column[-1] * vector
            rest = float(np.linalg.norm(image))
            for k, (cosine, sine) in enumerate(rotations):
                column[k], column[k + 1] = (cosine * column[k] + sine * column[k + 1],
                                            cosine.conjugate() * column[k + 1] - sine * column[k])
            length = math.hypot(abs(column[-1]), rest)
            steps += 1
            if length == 0.0:                                                        # a singular system
                break
            cosine, sine = column[-1].conjugate() / length, rest / length
            rotations.append((cosine, sine))
            column[-1] = complex(length)
            columns.append(column)
            right[-1:] = [cosine * right[-1], -sine * right[-1]]
            if abs(right[-1]) <= 0.5 * tolerance * scale or rest <= 1e-14:
                break
            basis.append(image / rest)
        if not columns:
            return solution, steps, start / scale
        weights = np.zeros(len(columns), dtype=np.complex128)
        for k in range(len(columns) - 1, -1, -1):
            known = sum(columns[j][k] * weights[j] for j in range(k + 1, len(columns)))
            weights[k] = (right[k] - known) / columns[k][k]
        solution = solution + sum(weight * vector for weight, vector in zip(weights, basis))
        residual = b - system(solution)


# ---- receivers and checks ----
def _receive(checked, name, detector, arriving, step, drives, intensity_noise, index) -> ReceiverReport:
    settings = checked.settings
    envelope = math.sqrt(1.0 - detector.reflectance) * arriving
    receiver = detector.receiver(settings['symbol_rate'])
    detected = receiver.detect(envelope, step, intensity_noise)
    power = np.abs(envelope) ** 2
    pattern = checked.values[name]['pattern'] or (next(iter(drives)) if len(drives) == 1 else None)
    plain = ReceiverReport(name, power, detected.signal, detected.noise, pattern)
    if pattern is None:
        return plain
    symbols, samples, skip = drives[pattern][0], settings['samples_per_symbol'], settings['skip']
    try:
        optical = eye_levels(power, symbols, samples, skip=skip)
        estimate = estimate_ber(detected.signal, detected.noise, symbols, samples, skip=skip,
                                polarity=checked.values[name]['polarity'])
    except ValueError as error:
        checked.add('warning', ('instances', name), f'no eye diagram and error rate: {error}')
        return plain
    shown, count, repeats = detected.signal, None, settings['noise_repeats']
    if repeats > 0:
        shown = detected.signal + receiver.draw_noise(envelope, step, repeats, intensity_noise,
                                                      seed=(settings['seed'], 1, index))
        count = count_errors(shown, symbols, samples, estimate.levels, skip)
        shown = shown[:max(1, _MOST_TRACES // symbols.size)]
    return ReceiverReport(name, power, detected.signal, detected.noise, pattern, estimate, optical, count,
                          eye_diagram(shown, samples, estimate.levels, skip=skip))


def _check_tables(checked, arriving, offsets):
    """Refuses light at a tabulated part outside its frequencies (it was dropped there)."""
    frequency = checked.frequency + offsets
    for name, part in checked.parts.items():
        if part.table is None:
            continue
        waves = [wave for (instance, _), wave in arriving.items() if instance == name]
        if not waves:                                      # no neighbour that sends it light
            continue
        power = sum(np.abs(wave) ** 2 for wave in waves)
        total = np.sum(power)
        margin = 1e-12 * checked.frequency
        lost = np.sum(power[(frequency < part.table[0] - margin) | (frequency > part.table[1] + margin)])
        if lost > _OUTSIDE_A_TABLE * total:
            try:
                checked.model_check(('instances', name)).refuse(
                    f'{lost / total:.2g} of the light that arrives lies outside the data, which cover '
                    f'{(part.table[0] - checked.frequency) * 1e-9:.6g} .. '
                    f'{(part.table[1] - checked.frequency) * 1e-9:.6g} GHz around the light',
                    'the part drops the light outside its data, which rounds and rings the edges of the signal')
            except ValueError as error:
                checked.add('error', ('instances', name), str(error))
    checked.raise_errors()


def _check_memory(checked, components, connections, external, faces, size, step):
    matrices = sum(len(component.ports) ** 2 for component in components.values())
    inner = 2 * connections
    waves = 16 * size * (matrices + 2 * external ** 2 + inner * external + 2 * (inner + external + 2 * faces)
                         + 3 * faces ** 2 + 12 * faces)
    if checked.reacting_lasers:
        waves += march_bytes(checked, len(checked.of_kind('light')), faces, size, step)
    needed = max(waves, 40 * size * checked.settings['noise_repeats'])
    room = available_bytes()
    if room is not None and needed > 0.8 * room:
        checked.add('error', ('analysis', LINK, 'pattern_order'),
                    f'the link needs about {needed / 1e9:.3g} GB of memory, {room / 1e9:.3g} GB are free: use a '
                    'shorter pattern, fewer samples per symbol or fewer noisy repeats, and a shorter laser run-in',
                    memory=host_shortage(needed, room))
        checked.raise_errors()


def _fail(checked, message, cause=None):
    checked.add('error', ('analysis',), message)
    raise CircuitError(checked.issues) from cause
