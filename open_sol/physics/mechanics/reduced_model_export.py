"""Circuit files of a reduced_model.ReducedModel: a SPICE subcircuit of R, L, C, linear controlled sources and 0 V
ammeters only, and a Verilog-A module with node unknowns only (text; host numpy). Both hold the same equations, checked
by selftests_reduced_model.py with the package's own circuit solver and its small Verilog-A evaluator, not by a
circuit simulator."""
# Pins: p, n (electrode and its ground; with an electrode), one pin per mechanical input (1 V = acceleration_scale
# m/s^2, 1 V = once the solid's loads), one per displacement output (1 V = displacement_scale m), voltages to node 0.
# Mode i in the scaled amplitude y = q_i / X [V], X = displacement_scale:
#     y'' / w^2 + 2 zeta y' / w + y = e,   e = sum_a F_ia s_a / (m_i w_i^2 X)
# SPICE: e (controlled sources in series) - R - L - ammeter - C to node 0 with R = 2 zeta Z, L = Z / w, C = 1 / (Z w):
# V(C) = y and the loop current is y' / (Z w), so the motional current theta q' = theta X Z w I is one
# current-controlled source from p to n. Z is free: with 1e6 Ohm a loop current of the default current tolerance
# (1e-12 A) is 1e-6 V, the default voltage tolerance, and the milliohm that simulators may add to an inductor is far
# below R. At dc the capacitor is open and the loop fixed by its sources: no floating node, no loop of sources and
# inductors. An output is a sum of currents in 1 Ohm behind a buffer; the charge that a mechanical input itself puts on
# the electrode (E_a) is the current of a capacitor behind a buffer, mirrored into the port.
# Verilog-A: two nodes per mode, y' / w = z and z' / w = e - y - 2 zeta z as sums of currents (1 S per V), and the
# charge of the port as one ddt.
import math
import textwrap

from ...core.circuit_export import spice_name
from ...core.verilog_a_text import IDENTIFIER, RESERVED_WORDS, number
from .reduced_model import ACCELERATION, LOADS, SPICE, VERILOG_A, VOLTAGE

MODE_IMPEDANCE = 1e6      # Ohm, of every mode's loop in the SPICE file
INPUT_RESISTANCE = 1e9    # Ohm from an input pin to node 0: an open input is 0
EXTENSIONS = {SPICE: '.sub', VERILOG_A: '.va'}
_LINE = 110


def _header(model, name, displacement_scale, acceleration_scale) -> list:
    """Header paragraphs both files share."""
    frequencies, numbers = model.frequencies, ', '.join(str(int(number)) for number in model.numbers)
    size = 'every value is per metre of depth of the planar solid' if model.per_depth else 'whole device'
    text = [f'{name}: linear reduced model of a vibrating solid, written by OpenSol ({size}).',
            f'Modes {numbers} ({frequencies[0]:.6g} to {frequencies[-1]:.6g} Hz), damping ratios '
            f'{model.damping.min():.4g} to {model.damping.max():.4g}. The other modes answer as at rest.']
    limits = [f'{value:.4g} Hz for {name_}' for name_, value in model.left_out.items() if math.isfinite(value)]
    if limits:
        text.append(f"The left-out modes lie at about {', '.join(limits)}: the error of what they add grows as the "
                    'square of frequency / that frequency.')
    if model.has_port:
        text.append('p, n: electrode and its ground, current into p positive. Give both nodes a dc path outside: '
                    'inside there are only capacitors and current sources between them.')
    if ACCELERATION in model.inputs:
        direction = ', '.join(f'{value:.6g}' for value in model.direction)
        text.append(f'{ACCELERATION}: 1 V to node 0 = {acceleration_scale:g} m/s^2 of the supports along '
                    f'({direction}). Displacements are relative to the supports; the force on the base is not an '
                    'output, so no energy is taken from this input.')
    if LOADS in model.inputs:
        text.append(f'{LOADS}: 1 V to node 0 = once the loads set on the solid, all together.')
    for output, axis, position in model.outputs:
        where = ', '.join(f'{value:.6g}' for value in position)
        text.append(f'{output}: 1 V to node 0 = {displacement_scale:g} m along {axis} at ({where}) m.')
    text += model.notes
    text += [f'Warning: {warning}.' for warning in model.warnings]
    text.append('Small signal only: no pull-in, no change of stiffness with amplitude, no noise. Checked by a small '
                'circuit solver of OpenSol; no circuit simulator has read this file.')
    return text


def _comments(paragraphs, mark) -> list:
    lines = []
    for paragraph in paragraphs:
        lines += textwrap.wrap(paragraph.encode('ascii', 'replace').decode('ascii'), _LINE, initial_indent=mark,
                               subsequent_indent=f'{mark}  ', break_long_words=False, break_on_hyphens=False)
    return lines


class _Scaled:
    """The gains of the header above: drives [(input name, volts of e_i per input volt (m,), output volts per input
    volt (o,), charge per input volt)], the voltage last; readings (o, m) output volts per y; induced (m,) coulombs per
    y."""

    def __init__(self, model, displacement_scale, acceleration_scale):
        if not all(math.isfinite(scale) and scale > 0.0 for scale in (displacement_scale, acceleration_scale)):
            raise ValueError('a reduced model file needs finite scales > 0')
        self.tau, self.damping = 1.0 / model.omega, model.damping
        per_force = 1.0 / (model.stiffnesses * displacement_scale)
        self.readings, self.drives = model.shapes, []
        units = {ACCELERATION: acceleration_scale, LOADS: 1.0}
        for index, name in enumerate(model.inputs):
            charge = units[name] * float(model.residual_charge[index]) if model.has_port else 0.0
            self.drives.append((name, units[name] * model.forces[:, index] * per_force,
                                units[name] * model.residual[:, index] / displacement_scale, charge))
        self.induced = None
        if model.has_port:
            self.induced = model.charges * displacement_scale
            self.drives.append((VOLTAGE, model.charges * per_force, model.residual_voltage / displacement_scale, 0.0))


def _value(value) -> str:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'reduced model file: a coefficient is {value!r}')
    return repr(value)


def spice_subckt(model, name, displacement_scale=1e-9, acceleration_scale=1.0) -> str:
    """`.subckt <name>` text of the model (pins: header above). ValueError for a name without a SPICE token."""
    scaled = _Scaled(model, displacement_scale, acceleration_scale)
    title = spice_name(name)
    outputs = [output for output, _, _ in model.outputs]
    pins = (['p', 'n'] if model.has_port else []) + list(model.inputs) + outputs
    lines = _comments(_header(model, title, displacement_scale, acceleration_scale), '* ')
    lines.append(f'.subckt {title}')
    lines += textwrap.wrap(' '.join(pins), _LINE, initial_indent='+ ', subsequent_indent='+ ',
                           break_long_words=False, break_on_hyphens=False)

    def controls(name_):
        return 'p n' if name_ == VOLTAGE else f'{name_} 0'
    for a, input_name in enumerate(model.inputs, start=1):
        lines.append(f'RI{a} {input_name} 0 {_value(INPUT_RESISTANCE)}')
    for i, tau in enumerate(scaled.tau):
        k = int(model.numbers[i])
        lines.append(f'* mode {k}: {model.frequencies[i]:.9g} Hz')
        node = '0'
        for a, (input_name, gains, _, _) in enumerate(scaled.drives, start=1):
            if gains[i] != 0.0:
                lines.append(f'E{k}_{a} e{k}_{a} {node} {controls(input_name)} {_value(gains[i])}')
                node = f'e{k}_{a}'
        lines += [f'R{k} {node} r{k} {_value(2.0 * scaled.damping[i] * MODE_IMPEDANCE)}',
                  f'L{k} r{k} s{k} {_value(MODE_IMPEDANCE * tau)}', f'V{k} s{k} y{k} 0',
                  f'C{k} y{k} 0 {_value(tau / MODE_IMPEDANCE)}']
        if model.has_port and scaled.induced[i] != 0.0:
            lines.append(f'F{k} p n V{k} {_value(scaled.induced[i] * MODE_IMPEDANCE / tau)}')
    if model.has_port:
        lines += ['* static capacitance of the electrode less that of the modes above',
                  f'CP p n {_value(model.capacitance)}']
        for a, (input_name, _, _, charge) in enumerate(scaled.drives, start=1):
            if charge != 0.0:
                lines += [f'EQ{a} b{a} 0 {input_name} 0 1.0', f'VQ{a} b{a} d{a} 0',
                          f'CQ{a} d{a} 0 {_value(model.capacitance)}',
                          f'FQ{a} p n VQ{a} {_value(charge / model.capacitance)}']
    for o, output in enumerate(outputs, start=1):
        lines.append(f'* {output}')
        lines += [f'GO{o}_{int(model.numbers[i])} 0 o{o} y{int(model.numbers[i])} 0 {_value(gain)}'
                  for i, gain in enumerate(scaled.readings[o - 1]) if gain != 0.0]
        lines += [f'GD{o}_{a} 0 o{o} {controls(input_name)} {_value(direct[o - 1])}'
                  for a, (input_name, _, direct, _) in enumerate(scaled.drives, start=1) if direct[o - 1] != 0.0]
        lines += [f'RO{o} o{o} 0 1.0', f'EO{o} {output} 0 o{o} 0 1.0']
    lines.append(f'.ends {title}')
    return '\n'.join(lines) + '\n'


def _sum(terms) -> list:
    """Lines of a sum, one term each ('0.0' without any)."""
    return [f'{term}{" +" if place < len(terms) - 1 else ";"}' for place, term in enumerate(terms or ['0.0'])]


def verilog_a_module(model, name, displacement_scale=1e-9, acceleration_scale=1.0) -> str:
    """Verilog-A module text of the model (pins: header above). ValueError for a name the language reserves."""
    if not isinstance(name, str) or not IDENTIFIER.fullmatch(name) or name in RESERVED_WORDS:
        raise ValueError(f'reduced_model: {name!r} is no Verilog-A module name (letters, digits and _, no word of the '
                         'language): rename the feature')
    scaled = _Scaled(model, displacement_scale, acceleration_scale)
    outputs = [output for output, _, _ in model.outputs]
    electrical = ['p', 'n'] if model.has_port else []
    groups = [(direction, names) for direction, names in
              (('inout', electrical), ('input', list(model.inputs)), ('output', outputs)) if names]
    ports = [port for _, names in groups for port in names]
    states = [f'{letter}{int(k)}' for k in model.numbers for letter in 'yz']
    if name in ports + states:
        raise ValueError(f'reduced_model: {name!r} is also a node of its Verilog-A module: rename the feature')

    def probe(input_name):
        return 'V(p, n)' if input_name == VOLTAGE else f'V({input_name})'

    def statement(target, terms):
        first, *rest = _sum(terms)
        return [f'        {target} <+ {first}'] + [f'            {line}' for line in rest]
    lines = _comments(_header(model, name, displacement_scale, acceleration_scale), '// ')
    lines += ['`include "disciplines.vams"', '']
    lines += textwrap.wrap(f"module {name}({', '.join(ports)});", _LINE, subsequent_indent='        ',
                           break_long_words=False)
    for direction, names in groups:
        lines += textwrap.wrap(f"{direction} {', '.join(names)};", _LINE, initial_indent='    ',
                               subsequent_indent='        ', break_long_words=False)
    lines += textwrap.wrap(f"electrical {', '.join(ports + states)};", _LINE, initial_indent='    ',
                           subsequent_indent='        ', break_long_words=False)
    lines += ['', '    analog begin']
    for input_name in model.inputs:
        lines += statement(f'I({input_name})', [f'{number(1.0 / INPUT_RESISTANCE)}*V({input_name})'])
    for i, tau in enumerate(scaled.tau):
        k = int(model.numbers[i])
        lines.append(f'        // mode {k}: {model.frequencies[i]:.9g} Hz')
        lines += statement(f'I(y{k})', [f'{number(tau)}*ddt(V(y{k})) - V(z{k})'])
        lines += statement(f'I(z{k})', [f'{number(tau)}*ddt(V(z{k})) + V(y{k})',
                                        f'{number(2.0 * scaled.damping[i])}*V(z{k})']
                           + [f'{number(-gains[i])}*{probe(input_name)}'
                              for input_name, gains, _, _ in scaled.drives if gains[i] != 0.0])
    if model.has_port:
        charge = [f'{number(model.capacitance)}*V(p, n)']
        charge += [f'{number(value)}*V(y{int(k)})' for k, value in zip(model.numbers, scaled.induced) if value != 0.0]
        charge += [f'{number(value)}*V({input_name})' for input_name, _, _, value in scaled.drives if value != 0.0]
        charge[0] = f'ddt({charge[0]}'
        charge[-1] += ')'
        lines += statement('I(p, n)', charge)
    for o, output in enumerate(outputs):
        terms = [f'{number(gain)}*V(y{int(k)})' for k, gain in zip(model.numbers, scaled.readings[o]) if gain != 0.0]
        terms += [f'{number(direct[o])}*{probe(input_name)}' for input_name, _, direct, _ in scaled.drives
                  if direct[o] != 0.0]
        lines += statement(f'V({output})', terms)
    lines += ['    end', 'endmodule']
    return '\n'.join(lines) + '\n'


def circuit_file(model, name, file_format, displacement_scale, acceleration_scale) -> dict:
    """{'export_file', 'export_text'} of a feature result (io sub file "Exports")."""
    write = {SPICE: spice_subckt, VERILOG_A: verilog_a_module}[file_format]
    return {'export_file': spice_name(name, 'feature name') + EXTENSIONS[file_format],
            'export_text': write(model, name, displacement_scale, acceleration_scale)}
