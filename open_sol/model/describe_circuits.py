"""Chapter 'circuits' of the API reference: photonic circuit files, their settings and measures, and one topic per
component ('circuits.ring_modulator') with ports, parameters and equations. Names, limits and texts come from the
tables of photonic_circuit; the equations stand here (a component without some: RuntimeError, as every gap in the
documentation)."""

TOPIC = 'circuits'
# Words of which a search should have one, else circuits rank below the model file (describe_search.Entry.subjects)
SUBJECT_WORDS = ('circuit', 'photonic', 'modulator', 'receiver', 'transmitter', 'link', 'eye', 'bit', 'fibre', 'coupler',
                 'splitter', 'isolator', 'attenuator')
_ABOUT = (
    'A photonic circuit is a file of its own, not a model: components (laser, ring modulator, guide, receiver, ...) '
    'joined at their ports. Two analyses: spectrum, the power from port to port over the wavelength with all '
    'reflections, and link, bit patterns through the circuit to eye diagrams and bit error rates. Sweeps, corners and '
    'random chips are its section variation. Component values come from your own models, a data sheet or a '
    'measurement: em_modes gives effective_index and group_index, an S-parameter file any other part. The result is in '
    'seconds; no field is solved.')
_NOTES = {
    'Commands': (
        'python -m open_sol check FILE.json: every problem at once, as for a model file, with the variation where the '
        'file has one.',
        'python -m open_sol circuit FILE.json --html: runs it and writes the result files and a page of its own: eye '
        'diagrams, error rate over the sampling time, spectra, signals, numbers and warnings. --analysis spectrum | '
        'link takes the other analysis than the file names.',
        'python -m open_sol circuit FILE.json --variation --html: runs its sweep, corners or random chips; one line '
        'per run, and a page of the measures with their limits. All options: describe results.command_line.circuit.',
        'Example to copy: examples/photonic_circuit/ring_modulator_short_link.json. The GUI draws and runs circuits '
        'too. From Python: load_circuit, run_circuit, run_circuit_variation (describe <name>).'),
    'File': (
        '{"format": "open_sol.photonic_circuit", "version": 1, "title", "description", "parameters": [{"name", '
        '"expression", "description"}], "instances": [{"name": "ring_1", "type": "ring_modulator", "parameters": '
        '{"coupling": 0.01}}], "connections": [{"first": "ring_1.out", "second": "guide_1.in"}], "external_ports": '
        '[{"name", "port"}], "analysis": {"type": "link", "common": {}, "spectrum": {}, "link": {}}, "variation": '
        '{...}}.',
        'Whatever is left out has its default. A number may be an expression of the parameters of the file, as in a '
        'model file. Units are SI.',
        'The sign convention is exp(+j omega t): a longer path gives a more negative phase. The power of a wave A is |A|^2 [W]. '
        'One mode and one polarisation per port.',
        'Every optical port is joined to one other port, or is an external port, or stays open without reflection. '
        'Drives come from a pattern; one output may feed several.'),
    'Temperature and heat': (
        'Values hold at reference_temperature. Parts with a change per kelvin follow chip_temperature + '
        'thermal_resistance * heat_power + the heat of other parts (thermal_resistances, thermal_network, or the '
        'setting thermal_crosstalk).',
        'absorbed_share of a ring: this part of the light lost in it warms it. The resonance moves and with it the loss, '
        'so two stable temperatures can exist in the same light. A warning lists all found; the setting thermal_start '
        '(cold | hot) chooses. Result: .temperature.self_heating.states [{temperature, absorbed, stable, used}]. '
        'grid, list and corners solve such a circuit run by run and report self_heating (states, temperature); random '
        'samples and tune_circuit_heaters refuse it.'),
    'Sign of the eye': (
        'A ring sends more light for a higher symbol on one side of its resonance, less on the other: the measure '
        'eye_inverted is 1 then. polarity of the receiver says whether that counts as good (either), or which sign is '
        'expected (normal | inverted): the other one gives a bad error rate. extinction and amplitude have no sign.',),
    'Tuning': (
        'tune_circuit_heaters (Python) finds the heater powers that bring rings and phases to their targets.',),
    'Variation': (
        'variation: {"method", "parameters": [{"name", ...}], "measures": [{"name", "type", "output", "source", '
        '"lower", "upper"}]}. A parameter is one of the file or "<component>.<value>".',
        'grid: every combination of the "values" lists; list: one run per row of them, all lists equally long. Neither '
        'uses a spread. "values" may hold expressions.',
        'corners: the nominal circuit and "corners": [{"name", "values": {name: value or "2 sigma"}}]; corner_sigma '
        'adds each parameter alone at plus and minus that many sigma. A spread is needed only where sigma is used.',
        'monte_carlo, latin_hypercube: "samples" random chips from "spread" (alike on a chip), "spatial_spread" '
        '(correlated over "correlation_length") and "local_spread" (independent from part to part): mean, percentiles, '
        'yield within the limits, sensitivity.',
        'Limits lower and upper stand at the measures; each run that misses one is named.'),
}
# Waves u_<port> into and out of a port; f: optical frequency, f_0 = c / lambda_0 of the given wavelength.
_GUIDE_TEMPERATURE = 'At a temperature rise dT the index is effective_index + index_per_kelvin dT, n_g stays.'
_RING_TEMPERATURE = ('At a temperature rise dT: lambda_r = resonance_wavelength / (1 - index_per_kelvin dT / n_g), so '
                     'd lambda / dT = lambda index_per_kelvin / n_g.')
_ABSORBED_LIGHT = (
    'Its light warms it: dT = thermal_resistance (heat_power + absorbed_share L(dT)) + the heat of other parts, L the '
    'mean power it loses (light in minus light out). With p the warming and d the detuning in half line widths, p = a / '
    '(1 + (d - p)^2): three solutions are possible for a > 8 / (3 sqrt(3)), the middle one unstable.')
_ALL_PASS = ('out / in = (t - a e^(-j phi)) / (1 - t a e^(-j phi)), t = sqrt(1 - coupling), a = 10^(-loss_db_per_m '
             'length / 20), phi = 2 pi m at every resonance, d phi / d f = 2 pi n_g length / c.')
_ADD_DROP = ('through / in = (t1 - t2 a e^(-j phi)) / (1 - t1 t2 a e^(-j phi)), drop / in = -sqrt(coupling '
             'drop_coupling a) e^(-j phi / 2) / (1 - t1 t2 a e^(-j phi)), t1 = sqrt(1 - coupling), t2 = sqrt(1 - '
             'drop_coupling), a and phi as for one round of a guide of this length.')
_RING_LAW = ('Resonance: f_r(V) = c / resonance_wavelength + shift_per_volt V (law shift), or - f_r dn(V) / n_g and the '
             'loss of the table (law table); V = bias + drive behind a first-order low pass of `bandwidth`.')
_RING_DYNAMICS = (
    'da/dt = (j 2 pi (f_r(V) - f) - kappa / 2) a + sqrt(k_e) u_in, {out}; kappa = k_i + k_e{drop}, k_e = -(v_g / '
    'length) ln(1 - coupling), k_i = v_g loss_db_per_m ln(10) / 10, v_g = c / n_g. Line width kappa / (2 pi) [Hz]. '
    'One resonance; its heat follows the mean light over the pattern.')
_REFLECTS = 'The reflected wave is sqrt(reflectance) times the arriving one.'
_LOSS_AND_PHASE = ('out / in = 10^(-loss_db / 20) exp(-j phase), the same both ways and at all frequencies; '
                   'phase + phase_per_kelvin dT at a temperature rise dT.')
_SECTION_LAW = ('law v_pi: pi V / v_pi; law table: 2 pi length dn(V) / lambda, and the loss of the table times length')
EQUATIONS = {
    'laser': (
        'Power `power` [W] at the wavelength of the analysis, frequency + frequency_offset; the phase walks with '
        '<(d phi)^2> = 2 pi linewidth dt.',
        'power (1 + power_per_kelvin dT) and wavelength + wavelength_per_kelvin dT at a temperature rise dT.',
        'returning_light acts: dA/dt = (G - 1 / tau_p) A / 2 + j alpha n A / 2 + k r + noise, dn/dt = -n / tau_n - c (G '
        'P - P0 / tau_p), G = ((1 + eps P0) / tau_p + n) / (1 + eps P), P = |A|^2, r the light that comes back, k = '
        'output_share / tau_p; c and eps follow from relaxation_frequency and damping_factor.'),
    'pattern': (
        'Pseudo-random sequence of 2^pattern_order - 1 symbols that repeats; levels evenly spaced from low to high, '
        'straight edges of `rise` symbol periods centred on the symbol boundaries. Two levels: 1 bit per symbol; four: '
        '2 bits, Gray coded.',),
    'phase_modulator': (
        f'out / in = 10^(-loss_db / 20) exp(-j (phase + phi(V))), V = bias + drive behind a first-order low pass of '
        f'`bandwidth`. phi: {_SECTION_LAW}.',
        'The same factor for light from either side: the part has no length, put its guide beside it.'),
    'mach_zehnder_modulator': (
        'out / in = 10^(-loss_db / 20) (s e^(-j (bias_phase + phi(V1))) + (1 - s) e^(-j phi(V2))), s = (1 + '
        '10^(-extinction_ratio / 20)) / 2, 1/2 without a limit.',
        'push_pull: V1, V2 = bias +- drive / 2; single: bias + drive, bias; behind a first-order low pass of '
        f'`bandwidth`. phi: {_SECTION_LAW}.',
        'Without loss and limit: power = cos^2((bias_phase + phi(V1) - phi(V2)) / 2).'),
    'ring_modulator': (
        _RING_LAW, _RING_DYNAMICS.format(out='u_out = u_in - sqrt(k_e) a', drop=''),
        'Steady light: power out / in = 1 - k_i k_e / ((kappa / 2)^2 + (2 pi (f - f_r))^2); dark at resonance where '
        'k_i = k_e.',
        f'Spectrum, at the bias: {_ALL_PASS}', _RING_TEMPERATURE, _ABSORBED_LIGHT),
    'ring_modulator_add_drop': (
        _RING_LAW, _RING_DYNAMICS.format(out='u_through = u_in - sqrt(k_e) a, u_drop = sqrt(k_d) a',
                                         drop=' + k_d, k_d = -(v_g / length) ln(1 - drop_coupling)'),
        f'Spectrum, at the bias: {_ADD_DROP}', _RING_TEMPERATURE, _ABSORBED_LIGHT),
    'waveguide': (
        'out / in = 10^(-loss_db_per_m length / 20) exp(-j beta length), beta = 2 pi effective_index / lambda_0 + n_g '
        'w / c + beta2 w^2 / 2, w = 2 pi (f - c / lambda_0), lambda_0 = `wavelength`. Delay n_g length / c.',
        _GUIDE_TEMPERATURE),
    'fibre': (
        'out / in = 10^(-loss_db_per_m length / 20) exp(-j (n_g w / c + beta2 w^2 / 2 + beta3 w^3 / 6) length), w = 2 '
        'pi (f - c / lambda_0), beta2 = -dispersion lambda_0^2 / (2 pi c), beta3 = (lambda_0^2 / (2 pi c))^2 '
        '(dispersion_slope + 2 dispersion / lambda_0).',),
    'directional_coupler': (
        'out1 / in1 = out2 / in2 = sqrt((1 - loss) (1 - coupling)), out2 / in1 = out1 / in2 = -j sqrt((1 - loss) '
        'coupling); no reflection.',),
    'splitter': (
        'out1 / in = out2 / in = sqrt((1 - loss) / 2); joined, in = sqrt((1 - loss) / 2) (out1 + out2), the difference '
        'of the two is lost.',),
    'phase_shifter': (_LOSS_AND_PHASE,),
    'attenuator': ('out / in = in / out = 10^(-attenuation / 20).',),
    'isolator': ('out / in = 10^(-loss_db / 20), in / out = 10^(-isolation / 20); no reflection.',),
    'reflector': (
        'Reflected sqrt(reflectance (1 - loss)) from either side, transmitted -j sqrt((1 - reflectance) (1 - loss)).',),
    'ring_filter': (_ALL_PASS, _RING_TEMPERATURE, _ABSORBED_LIGHT),
    'ring_filter_add_drop': (_ADD_DROP, _RING_TEMPERATURE, _ABSORBED_LIGHT),
    'receiver': (
        'Current i + dark_current, i = responsivity (1 - reflectance) P, behind a fourth-order Bessel-Thomson low pass '
        'of `bandwidth`, 0.75 symbol_rate without one. One-sided noise density 2 q (i + dark_current) + RIN i^2 + '
        'noise_current^2 [A^2/Hz], RIN = 10^(intensity_noise / 10) of the laser.',
        'Bit error rate = 1 / (M log2 L) sum over the M symbols and the thresholds t of w Phi(+-(t - i) / sigma), with '
        'the interference of the neighbours in i; the best sampling time and thresholds count. Two levels without '
        'interference: erfc(Q / sqrt(2)) / 2, Q = (i_1 - i_0) / (sigma_1 + sigma_0).',
        'responsivity (1 + responsivity_per_kelvin dT) at a temperature rise dT.'),
    'termination': (_REFLECTS,),
    's_parameter_file': (
        'The S matrix of the file; the ports have the names in the file, with _ for a point, and check --json lists '
        'them. For a link it is interpolated by cubic splines, and light outside its frequencies is dropped.',),
}


def circuits_section() -> dict:
    """{'about', 'notes' {heading: lines}, 'settings' {part of the analysis: params}, 'measures' [{name, analysis, unit,
    meaning}], 'components' {name: entry}}; an entry: name, label, group, description, ports, params, equations."""
    from ..photonic_circuit.components import catalogue
    from ..photonic_circuit.measures import MEASURES
    found = catalogue()
    names = [item['name'] for item in found['components']]
    if sorted(names) != sorted(EQUATIONS):
        raise RuntimeError('EQUATIONS (model/describe_circuits.py) misses or has too many: '
                           + ', '.join(sorted(set(names) ^ set(EQUATIONS))))
    return {
        'about': _ABOUT, 'notes': {heading: list(lines) for heading, lines in _NOTES.items()},
        'settings': {'common': [_param(item) for item in found['common_settings']],
                     **{item['name']: [_param(param) for param in item['params']] for item in found['analyses']}},
        'measures': [{'name': name, 'analysis': analysis, 'unit': unit, 'meaning': meaning}
                     for name, (analysis, unit, meaning) in MEASURES.items()],
        'components': {item['name']: {
            'name': item['name'], 'label': item['label'], 'group': item['group'], 'description': item['summary'],
            'ports': [{key: port[key] for key in ('name', 'label', 'kind', 'direction')} for port in item['ports']],
            'ports_from_file': item['ports_from_file'], 'params': [_param(param) for param in item['params']],
            'equations': list(EQUATIONS[item['name']])} for item in found['components']}}


def component_names() -> list:
    return list(EQUATIONS)


def circuit_uses(circuit) -> str:
    """What a circuit file (dict) is made of, for the list of examples."""
    types = dict.fromkeys(item['type'] for item in circuit['instances'])
    analysis = circuit.get('analysis', {}).get('type', 'spectrum')
    varied = circuit.get('variation')
    return (f"photonic circuit analysis {analysis}" + (f", variation {varied['method']}" if varied else '')
            + f", components {', '.join(types)}")


def _param(item) -> dict:
    """A param of the catalogue with the keys of describe._param_entry; the labels of its choices join the help."""
    named = [f"{choice['value']}: {choice['label']}" for choice in item['choices']
             if str(choice['label']).lower() != str(choice['value']).lower()]
    help_text = ' '.join(line.removeprefix('- ') for line in item['tip'].split('\n') if line)
    if named and '\n- ' not in item['tip']:   # else the tip has a line for each choice
        help_text = f"{help_text} {'; '.join(named)}.".strip()
    return {**{key: item[key] for key in ('name', 'kind', 'label', 'unit', 'default', 'min', 'max', 'min_exclusive',
                                          'optional')},
            'choices': [choice['value'] for choice in item['choices']], 'help': help_text,
            'visible_if': [[entry['param'], entry['values']] for entry in item['visible_if']],
            'columns': [[column['name'], column['unit']] for column in item['columns']], 'increasing': False,
            'field_dependent': False, 'state_dependent': False, 'time_dependent': False, 'space_units': [],
            'expands_to': [], 'ref_kind': item['instance_type']}


# ---- markdown ----
def _component_line(entry):
    return f"- `{entry['name']}` - {entry['label']}: {entry['description']}"


def _ports_text(entry):
    if entry['ports_from_file']:
        return 'Ports: those of the file'
    return 'Ports: ' + ', '.join(f"{port['name']}" + ('' if port['kind'] == 'optical' else ' (voltage)')
                                 for port in entry['ports'])


def _param_lines(params, short):
    from . import describe as reference_text   # it renders with this module
    from .describe_brief import _params
    return _params('', params)[1:] if short else reference_text._params_lines(params)


def component_blocks(entry, short=False, level='##') -> list:
    return [[f"{level} Circuit component `{entry['name']}` - {entry['label']}"], [entry['description']],
            [f"- {_ports_text(entry)}"], ['Equations:', *(f'- {line}' for line in entry['equations'])],
            ['Params:', *_param_lines(entry['params'], short)]]


def circuits_blocks(content, short=False) -> list:
    """Blocks of the chapter, which lists its components (topics of their own), or of one component."""
    if 'equations' in content:
        return component_blocks(content, short)
    groups = {}
    for entry in content['components'].values():
        groups.setdefault(entry['group'], []).append(entry)
    blocks = [['## Photonic circuits'], [content['about']]]
    for heading, lines in content['notes'].items():
        blocks += [[f'### {heading}'], [f'- {line}' for line in lines]]
    blocks += [['### Components'], ['One topic each: describe circuits.<name>.']]
    for group, entries in groups.items():
        blocks.append([f'{group}:', *map(_component_line, entries)])
    for name, params in content['settings'].items():
        blocks += [[f'### Settings: analysis.{name}'], _param_lines(params, short)]
    return blocks + [['### Measures of a variation'], [
        f"- `{item['name']}`" + (f" [{item['unit']}]" if item['unit'] else '') + f" ({item['analysis']}): "
        f"{item['meaning']}" for item in content['measures']]]
