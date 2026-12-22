"""Self-test checks of the Verilog-A writer (CPU, no model run, no circuit simulator): the written text is parsed and
solved by a small evaluator of exactly the emitted subset, and the solution compared with the objects it was written
from and with circuit theory. The SelfTestCases live in model.selftests_analytic.

The evaluator (VerilogModule) knows nothing of the writer but its list of reserved words. ddt(x) is s x with a chosen s:
s = 0 is the DC operating point, and the derivatives of the node currents at s = j omega are the small-signal matrix of
the module. An unknown statement, an undeclared or reserved identifier, a wrong argument count, unbalanced begin / end
and a variable read before it is assigned raise."""
import math
import re

import numpy as np

from ..core.constants import C0

# Tolerances and why (reasoned, not calibrated):
_SOLVED = 1e-9           # Newton to round-off, numbers with all digits
_SMALL_SIGNAL = 1e-6     # central differences over 2 uV: round-off 1e-10 of 1 V, curvature below that
_KINK = 1e-3             # a slope 20 uV from the end of a table against the slope at the end: 2e-5 x its curvature
_RING_STEP = 1e-3        # 256 steps per period, second order: (2 pi / 256)^2 / 12 = 5e-5; modulation 1e-4 linewidths
_CARRIER = C0 / 1.55e-6

_TOKEN = re.compile(r'\s*(?:([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)|([A-Za-z_$][A-Za-z0-9_$]*)|("[^"\n]*")|'
                    r'(<\+|<=|>=|==|!=|&&|\|\||[-+*/()<>?:=,;\[\]]))')
_FUNCTIONS = {'min': (2, min), 'max': (2, max), 'exp': (1, math.exp), 'sqrt': (1, math.sqrt), 'cos': (1, math.cos),
              'sin': (1, math.sin)}
_BINARY = ({'||': lambda a, b: a or b}, {'&&': lambda a, b: a and b},
           {'==': lambda a, b: a == b, '!=': lambda a, b: a != b},
           {'<': lambda a, b: a < b, '>': lambda a, b: a > b, '<=': lambda a, b: a <= b, '>=': lambda a, b: a >= b},
           {'+': lambda a, b: a + b, '-': lambda a, b: a - b}, {'*': lambda a, b: a * b, '/': lambda a, b: a / b})


class _State:
    """One evaluation: node voltages, s, variables; collected currents out of the nodes and prescribed potentials."""

    def __init__(self, volts, s, values, nodes):
        self.volts, self.s, self.values = volts, s, dict(values)
        self.flows, self.potentials, self.messages = dict.fromkeys(nodes, 0.0), {}, 0


class VerilogModule:
    """One module of the emitted subset (module docstring)."""

    def __init__(self, text):
        from .verilog_a import RESERVED_WORDS
        lines = [line.split('//')[0].rstrip() for line in text.splitlines()]
        lines = [line for line in lines if line]
        if not text.isascii() or lines[0] != '`include "disciplines.vams"' or any('`' in line for line in lines[1:]):
            raise ValueError('the first statement must include disciplines.vams; ASCII, no other directive')
        source, self._tokens, start = '\n'.join(lines[1:]).rstrip(), [], 0
        while start < len(source):
            match = _TOKEN.match(source, start)
            if match is None:
                raise ValueError(f'unreadable text {source[start:start + 30]!r}')
            self._tokens.append((match.lastindex, match.group(match.lastindex)))
            start = match.end()
        self._tokens.append((0, ''))
        self._at = 0
        self.parameters, self.variables, self.directions, self.nodes = {}, set(), {}, []
        self._take('module')
        self.name = self._identifier()
        self._take('(')
        self.ports = self._names(')')
        self._take(';')
        while not self._next('analog'):
            self._declaration()
        self._take('analog')
        self._body = self._statement()
        self._take('endmodule')
        if self._tokens[self._at][0]:
            raise ValueError(f'text after endmodule: {self._tokens[self._at][1]!r}')
        declared = [self.name, *self.parameters, *self.variables, *self.nodes]
        bad = sorted(set(declared) & RESERVED_WORDS)
        if bad or len(set(declared)) != len(declared) or not set(self.ports) <= set(self.nodes) \
                or list(self.directions) != self.ports:
            raise ValueError(f'declarations: reserved {bad}, or repeated, or a port without direction or discipline')

    # ---- reading ----
    def _next(self, text):
        return self._tokens[self._at][0] != 3 and self._tokens[self._at][1] == text

    def _take(self, text):
        if not self._next(text):
            raise ValueError(f'expected {text!r}, found {self._tokens[self._at][1]!r}')
        self._at += 1

    def _identifier(self):
        kind, text = self._tokens[self._at]
        if kind != 2:
            raise ValueError(f'expected an identifier, found {text!r}')
        self._at += 1
        return text

    def _names(self, end):
        names = [self._identifier()]
        while self._next(','):
            self._take(',')
            names.append(self._identifier())
        self._take(end)
        return names

    def _declaration(self):
        word = self._identifier()
        if word in ('inout', 'input', 'output'):
            self.directions.update(dict.fromkeys(self._names(';'), word))
        elif word == 'electrical':
            self.nodes += self._names(';')
        elif word == 'real':
            self.variables |= set(self._names(';'))
        elif word == 'parameter':
            if self._identifier() not in ('real', 'integer'):
                raise ValueError('a parameter must be real or integer')
            name = self._identifier()
            self._take('=')
            self.parameters[name] = float(self._expression()(_State({}, 0.0, {}, ())))
            self._take('from')
            while not self._next(';'):             # the range: its form is left to the reader
                self._at += 1
            self._take(';')
        else:
            raise ValueError(f'unknown declaration {word!r}')

    def _statement(self):
        word = self._identifier()
        if word == 'begin':
            block = []
            while not self._next('end'):
                block.append(self._statement())
            self._take('end')

            def run_block(state):
                for statement in block:
                    statement(state)
            return run_block
        if word == 'if':
            self._take('(')
            condition = self._expression()
            self._take(')')
            chosen, other = self._statement(), None
            if self._next('else'):
                self._take('else')
                other = self._statement()

            def run_choice(state):
                if condition(state):
                    chosen(state)
                elif other is not None:
                    other(state)
            return run_choice
        if word == '$strobe':
            self._take('(')
            kind, text = self._tokens[self._at]
            self._at += 1
            count = 0
            while self._next(','):
                self._take(',')
                self._expression()
                count += 1
            if kind != 3 or text.count('%') != count:
                raise ValueError('$strobe needs a text with one format per value')
            self._take(')')
            self._take(';')

            def run_message(state):
                state.messages += 1
            return run_message
        if word in ('V', 'I'):
            self._take('(')
            nodes = self._access()
            self._take('<+')
            value = self._expression()
            self._take(';')
            if word == 'V' and len(nodes) > 1:
                raise ValueError('a voltage contribution between two nodes is not in the subset')

            def contribute(state):
                if word == 'V':
                    state.potentials[nodes[0]] = state.potentials.get(nodes[0], 0.0) + value(state)
                else:
                    for node, sign in zip(nodes, (1.0, -1.0)):
                        state.flows[node] += sign * value(state)
            return contribute
        if word not in self.variables:
            raise ValueError(f'assignment to {word!r}, which is no declared variable')
        self._take('=')
        assigned = self._expression()
        self._take(';')

        def assign(state):
            state.values[word] = assigned(state)
        return assign

    def _access(self):
        nodes = self._names(')')
        if len(nodes) > 2 or not set(nodes) <= set(self.nodes):
            raise ValueError(f'access to undeclared nodes {nodes}')
        return nodes

    def _expression(self):
        condition = self._binary(0)
        if not self._next('?'):
            return condition
        self._take('?')
        first = self._expression()
        self._take(':')
        second = self._expression()
        return lambda state: first(state) if condition(state) else second(state)

    def _binary(self, level):
        if level == len(_BINARY):
            return self._unary()
        left = self._binary(level + 1)
        while self._tokens[self._at][0] == 4 and self._tokens[self._at][1] in _BINARY[level]:
            operation = _BINARY[level][self._tokens[self._at][1]]
            self._at += 1
            left = self._joined(operation, left, self._binary(level + 1))
        return left

    @staticmethod
    def _joined(operation, left, right):
        return lambda state: operation(left(state), right(state))

    def _unary(self):
        if self._next('-'):
            self._take('-')
            value = self._unary()
            return lambda state: -value(state)
        kind, text = self._tokens[self._at]
        self._at += 1
        if kind == 1:
            number = float(text)
            return lambda state: number
        if text == '(' and kind == 4:
            value = self._expression()
            self._take(')')
            return value
        if kind != 2:
            raise ValueError(f'expected a value, found {text!r}')
        if not self._next('('):
            if text not in self.parameters and text not in self.variables:
                raise ValueError(f'undeclared identifier {text!r}')
            return lambda state: state.values[text]
        self._take('(')
        if text == 'V':
            nodes = self._access()
            return lambda state: state.volts[nodes[0]] - (state.volts[nodes[1]] if len(nodes) > 1 else 0.0)
        arguments = [self._expression()]
        while self._next(','):
            self._take(',')
            arguments.append(self._expression())
        self._take(')')
        if text == 'ddt' and len(arguments) == 1:
            return lambda state: state.s * arguments[0](state)
        count, function = _FUNCTIONS.get(text, (None, None))
        if count != len(arguments):
            raise ValueError(f'unknown function {text!r} of {len(arguments)} arguments')
        return lambda state: function(*(argument(state) for argument in arguments))

    # ---- solving ----
    def run(self, volts, s=0.0, **parameters) -> _State:
        if not set(parameters) <= set(self.parameters):
            raise ValueError(f'unknown parameters {sorted(parameters)}')
        state = _State(volts, s, {**self.parameters, **parameters}, self.nodes)
        self._body(state)
        return state

    def _equations(self, volts, unknown, s, parameters):
        """Of each unknown node: its potential minus the contributed one, or the sum of the currents leaving it."""
        state = self.run(volts, s, **parameters)
        return np.array([volts[node] - state.potentials[node] if node in state.potentials else state.flows[node]
                         for node in unknown])

    def _derivatives(self, function, volts, nodes):
        """Central differences of function(volts) over the voltages of the nodes, one column each."""
        step, columns = 1e-6, []
        for node in nodes:
            upper, lower = ({**volts, node: volts[node] + shift} for shift in (step, -step))
            columns.append((function(upper) - function(lower)) / (upper[node] - lower[node]))
        return np.stack(columns, axis=1)

    def solve(self, driven, **parameters) -> dict:
        """Node voltages at DC with the voltages of the driven nodes given; the other nodes carry no outer current."""
        unknown = [node for node in self.nodes if node not in driven]
        volts = {**dict.fromkeys(self.nodes, 0.0), **driven}

        def equations(point):
            return self._equations(point, unknown, 0.0, parameters)
        for _ in range(30):
            step = np.linalg.solve(self._derivatives(equations, volts, unknown), -equations(volts))
            volts.update((node, volts[node] + float(change)) for node, change in zip(unknown, step))
            if np.max(np.abs(step)) < 1e-12:
                return volts
        raise ValueError(f'{self.name}: no DC solution, last step {np.max(np.abs(step)):.3g} V')

    def small_signal(self, volts, driven, frequency, **parameters):
        """(voltages of all nodes, current into the driven node) per volt at the driven node, around the DC solution."""
        s = 2j * math.pi * frequency
        unknown = [node for node in self.nodes if node not in self._held(volts, driven)]

        def equations(point):
            return self._equations(point, unknown, s, parameters)

        def current(point):
            return np.array([self.run(point, s, **parameters).flows[driven]])
        response = np.linalg.solve(self._derivatives(equations, volts, unknown),
                                   -self._derivatives(equations, volts, [driven])[:, 0])
        entering = self._derivatives(current, volts, [driven])[0, 0] + self._derivatives(current, volts, unknown)[
            0] @ response
        return {driven: 1.0, **dict(zip(unknown, response))}, complex(entering)

    def _held(self, volts, driven):
        """Nodes at fixed voltage: the inputs and electrical ports."""
        return {node for node, direction in self.directions.items() if direction != 'output'} | {driven}


def _error(value, expected, scale=None):
    value, expected = np.asarray(value), np.asarray(expected)
    return np.max(np.abs(value - expected)) / (np.max(np.abs(expected)) if scale is None else scale)


def _light(volts, port):
    return volts[f'{port}_re'] + 1j * volts[f'{port}_im']


def _inputs(amplitude, port='in'):
    return {f'{port}_re': amplitude.real, f'{port}_im': amplitude.imag}


def check_link_verilog_a_parts(checks):
    """Phase section with tables, junction and series resistance at DC, small signal and beyond its range; polynomial
    laws and a pole; Mach-Zehnder of modules; photodiode; refusals and what the evaluator itself refuses."""
    from .modulators import MachZehnder, PhaseSection, phase_section_from_modes, voltage_table
    from .signals import first_order, second_order
    from .verilog_a import coupler_verilog_a, phase_section_verilog_a, photodiode_verilog_a
    light = 0.02 - 0.03j
    bias = np.array([-4.0, -3.0, -1.5, -0.5, 0.5])
    section = phase_section_from_modes(bias, 2.4 - 6e-5 * np.sqrt(1.0 - bias), 2e-3, 1.55e-6, 400.0 + 60.0 * bias)
    farad = voltage_table(bias, 400e-15 / np.sqrt(1.0 - bias))
    resistance, leakage = 12.0, 1e-5
    text = phase_section_verilog_a('shifter', section, bias, capacitance=farad, series_resistance=resistance,
                                   leakage=(0.0, leakage))
    module = VerilogModule(text)
    checks.add('ports', module.ports == ['p', 'n', 'in_re', 'in_im', 'out_re', 'out_im'], module.ports)
    outer = np.linspace(-4.0, 0.5, 19)
    junction = outer / (1.0 + resistance * leakage)
    points = [module.solve({'p': v + 0.7, 'n': 0.7, **_inputs(light)}) for v in outer]
    checks.add_error('transmission', _error([_light(point, 'out') for point in points],
                                            light * section.transmission(junction)), _SOLVED)
    frequency = 20e9
    omega = 2j * math.pi * frequency
    for k in (3, 9, 16):               # C(V) = dQ/dV through the admittance of R and C || leakage
        admittance = module.small_signal(points[k], 'p', frequency)[1]
        expected = 1.0 / (resistance + 1.0 / (omega * float(farad(junction[k])) + leakage))
        checks.add_error(f'admittance_{k}', _error(admittance, expected), _SMALL_SIGNAL)

    # the ends of the table and beyond: loss of the end, capacitance of the end, slope of the phase without a jump
    direct = VerilogModule(phase_section_verilog_a('direct', section, bias, capacitance=farad))
    for end, inside, outside in ((-4.0, -4.0 + 2e-5, -4.0 - 2e-5), (0.5, 0.5 - 2e-5, 0.5 + 2e-5)):
        slopes = []
        for voltage in (inside, outside):
            driven = {'p': voltage, 'n': 0.0, **_inputs(1.0 + 0.0j)}
            volts = direct.solve(driven)
            change = direct.small_signal(volts, 'p', 0.0)[0]
            slopes.append((_light(change, 'out') / _light(volts, 'out')).imag)
            checks.add(f'range_report_{voltage:.5f}', direct.run(volts).messages == (voltage == outside)
                       and direct.run(volts, range_warning=0).messages == 0)
        checks.add_error(f'slope_at_{end}', _error(slopes[1], slopes[0]), _KINK)
        far = end + math.copysign(1.5, outside - end)
        volts = direct.solve({'p': far, 'n': 0.0, **_inputs(1.0 + 0.0j)})
        expected = section.transmission(end) * np.exp(1j * slopes[1] * (far - end))
        checks.add_error(f'beyond_{end}', _error(_light(volts, 'out'), expected), 1e-4)
        checks.add_error(f'capacitance_beyond_{end}', _error(direct.small_signal(volts, 'p', frequency)[1],
                                                             omega * float(farad(end))), _SMALL_SIGNAL)

    curved = PhaseSection((0.1, 0.5, 0.03), 1.0, first_order(20e9))      # polynomials and the pole of the response
    module = VerilogModule(phase_section_verilog_a('curved', curved, (-2.0, 2.0), capacitance=(50e-15, 2e-15)))
    volts = module.solve({'p': 1.5, 'n': 0.0, **_inputs(light)})
    checks.add_error('polynomial', _error(_light(volts, 'out'), light * curved.transmission(1.5)), _SOLVED)
    change, admittance = module.small_signal(volts, 'p', 20e9)
    checks.add_error('pole', _error(_light(change, 'out'), -1j * (0.5 + 0.06 * 1.5) * _light(volts, 'out')
                                    / (1.0 + 1.0j)), _SMALL_SIGNAL)
    checks.add_error('linear_capacitance', _error(admittance, omega * 53e-15), _SMALL_SIGNAL)
    volts = module.solve({'p': 3.0, 'n': 0.0, **_inputs(light)})
    end = 0.1 + 0.5 * 2.0 + 0.03 * 4.0
    checks.add_error('polynomial_beyond', _error(_light(volts, 'out'), light * 10.0 ** -0.05
                                                 * np.exp(-1j * (end + 0.62))), _SOLVED)

    arm = PhaseSection((0.0, math.pi / 4.0), 0.5)                        # affine laws: no range
    modulator = MachZehnder(arm, arm, bias_phase=0.3, split=0.6, combine=0.45, loss_db=1.2)
    shifter = VerilogModule(phase_section_verilog_a('arm', arm))
    coupler = VerilogModule(coupler_verilog_a('coupler', 0.6))
    split = coupler.solve({**_inputs(light, 'in1'), **_inputs(0j, 'in2')})
    arms = [shifter.solve({'p': voltage, 'n': 0.0, **_inputs(_light(split, port))}, phase_offset=offset)
            for port, voltage, offset in (('out1', 1.3, 0.3), ('out2', -0.8, 0.0))]
    joined = coupler.solve({**_inputs(_light(arms[0], 'out'), 'in1'), **_inputs(_light(arms[1], 'out'), 'in2')},
                           fraction=0.45, loss_db=1.2)
    checks.add_error('mach_zehnder', _error([_light(joined, 'out1'), _light(joined, 'out2')],
                                            light * np.array(modulator.transmission(1.3, -0.8))), _SOLVED)

    diode = VerilogModule(photodiode_verilog_a('diode', 0.8, capacitance=30e-15, series_resistance=25.0,
                                               dark_current=5e-9))
    volts = diode.solve({'cathode': 2.0, 'anode': 0.0, **_inputs(light)})
    current = 0.8 * abs(light) ** 2 + 5e-9
    flows = diode.run(volts).flows
    checks.add_error('photocurrent', _error([flows['cathode'], -flows['anode']], [current, current]), _SOLVED)
    checks.add_error('photodiode_admittance', _error(diode.small_signal(volts, 'cathode', frequency)[1],
                                                     1.0 / (25.0 + 1.0 / (omega * 30e-15))), _SMALL_SIGNAL)

    for name in ('module', 'electrical', '2x', 'a-b', ''):
        checks.add_raises(f'name_{name}', lambda name=name: phase_section_verilog_a(name, arm))
    wave = PhaseSection(np.sin)
    checks.add_raises('coarse_table', lambda: phase_section_verilog_a('a', wave, np.linspace(0.0, 6.0, 4)))
    checks.add_raises('no_voltages', lambda: phase_section_verilog_a('a', wave))
    checks.add_raises('gain', lambda: phase_section_verilog_a('a', PhaseSection(0.0, (0.1, 0.2)), (-1.0, 1.0)))
    checks.add_raises('outside_the_table', lambda: phase_section_verilog_a('a', section, (-5.0, 0.0)))
    checks.add_raises('negative_capacitance', lambda: phase_section_verilog_a('a', arm, capacitance=-1e-15))
    checks.add_raises('other_response', lambda: phase_section_verilog_a(
        'a', PhaseSection((0.0, 1.0), response=second_order(1e10))))
    limit = PhaseSection((0.0, 1.0), response=first_order(1.0 / (2.0 * math.pi * 50.0 * 100e-15)))
    checks.add_raises('limit_twice', lambda: phase_section_verilog_a('a', limit, capacitance=100e-15,
                                                                     series_resistance=50.0))
    for name, old, new in (('unbalanced', 'end\nendmodule', 'endmodule'), ('undeclared', '    real vj, ', '    real '),
                           ('missing_semicolon', 'ddt(charge);', 'ddt(charge)')):
        checks.add(f'evaluator_text_{name}', text.count(old) == 1)
        checks.add_raises(f'evaluator_refuses_{name}', lambda old=old, new=new: VerilogModule(text.replace(old, new)))


def check_link_verilog_a_ring(checks):
    """Ring module: steady through and drop light over voltage, detuning parameter, and the small-signal modulation of
    both ports with the R C of the electrical port against RingModulator in time."""
    from dataclasses import replace

    from .modulators import ring_modulator, voltage_table
    from .signals import first_order
    from .verilog_a import ring_modulator_verilog_a
    light = 0.02 - 0.03j
    bias = np.linspace(-4.0, 0.0, 9)
    ring = ring_modulator(_CARRIER, voltage_table(bias, 6e9 * (np.sqrt(1.0 - bias) - 1.0)), 62e-6, 4.0, 0.05,
                          (2000.0, 100.0), drop_coupling=0.02)
    reference = _CARRIER + 6e9
    resistance, capacitance = 60.0, 50e-15
    module = VerilogModule(ring_modulator_verilog_a('ring', ring, reference, bias, capacitance=capacitance,
                                                    series_resistance=resistance))
    volts = {}
    for voltage in (-4.0, -2.3, -0.6):
        volts[voltage] = module.solve({'p': voltage, 'n': 0.0, **_inputs(light)})
        expected = light * np.array(ring.transmission(voltage, reference))
        checks.add_error(f'steady_{voltage}', _error([_light(volts[voltage], 'out'), _light(volts[voltage], 'drop')],
                                                     expected, abs(light)), 1e-8)      # 200 THz as float64: 0.03 Hz
    tuned = module.solve({'p': -2.3, 'n': 0.0, **_inputs(light)}, resonance_offset=2e9)
    checks.add_error('tuned', _error(_light(tuned, 'out'), light * ring.transmission(-2.3, _CARRIER - 2e9)[0],
                                     abs(light)), 1e-8)

    size, frequency, swing = 256, 20e9, 1e-3           # fields a exp(+j w t) + b exp(-j w t) beside the steady light
    slow = replace(ring, response=first_order(1.0 / (2.0 * math.pi * resistance * capacitance)))
    drive = -2.3 + swing * np.cos(2.0 * math.pi * np.arange(size) / size)
    in_time = slow.outputs(np.full(size, light), drive, 1.0 / (size * frequency), reference)
    change, _ = module.small_signal(volts[-2.3], 'p', frequency)
    for port, field in zip(('out', 'drop'), in_time):
        measured = np.fft.fft(field)[[1, -1]] * 2.0 / (size * swing)
        real, imaginary = change[f'{port}_re'], change[f'{port}_im']
        expected = [real + 1j * imaginary, np.conj(real) + 1j * np.conj(imaginary)]
        checks.add_error(f'small_signal_{port}', _error(expected, measured), _RING_STEP)
    checks.add_bound('modulated', max(abs(change['out_re']), abs(change['out_im'])), 3e-4, at_least=True)
    checks.add_raises('beyond_one_resonance', lambda: ring_modulator_verilog_a('ring', ring, _CARRIER + 400e9, bias))
