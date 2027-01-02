"""Model-layer pieces of the external circuit of drift_diffusion (circuit_drive.CircuitDrive): the drive choice of the
contacts and gates, the settings thickness and ac_generation_factor, the external_circuit and circuit_probe features,
their validation, memory / run-time estimates and solve-method step; imported by definition.py."""
from ...core.circuit import ic_elements, parse_netlist
from ...core.circuit_netlist import event_switches
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES
from ...core.model_check import reported_elsewhere
from ...core.solve_method import HeldObject, MethodStep
from ...model.definition_helpers import evaluates_to, is_axisymmetric
from ...model.schema import FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY, Issue, Param, feature_path
from ..circuit_feature import (EXTERNAL_CIRCUIT_FEATURE, circuit_port_count, circuit_probe_feature,
                               external_circuit_feature, netlist_text, validate_circuit_drive)
from .definition_transient import is_transient, steps_in_time, validate_waveform

DRIVEN_FEATURES = ('ohmic_contact', 'schottky_contact', 'gate')
CIRCUIT_ROUNDS_GUESS = 5         # rounds of the operating point beyond the voltage ramp (guess)
STAGE_ROUNDS_GUESS = 2           # device solves per transient stage with a circuit (guess)
_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)
VOLTAGE_DRIVEN = (('drive', ('voltage',)),)
_RESPONSES = 'circuit terminal responses'

DRIVE_PARAM = Param(
    'drive', 'choice', 'voltage', label='Drive', choices=('voltage', 'circuit'),
    choice_labels=(('voltage', 'Voltage'), ('circuit', 'External circuit')),
    help="'voltage': held at `voltage` (with its waveform, and ac_voltage in a frequency_response study). "
         "'circuit': the external_circuit of this physics sets the voltage; its netlist names this feature in exactly "
         'one X element (X<name> n+ n- <feature>: v(n+) - v(n-) is the voltage against the 0 V of the device, '
         'the current flows from n+ into the device; every X element has the same n-); voltage, waveform and '
         'ac_voltage are then unused.',
    tip="What sets the terminal's voltage: a value you give, or an external circuit (supply, resistors, amplifier "
        'input) that the device is connected to.')

CIRCUIT_SETTINGS = (
    Param('thickness', 'float', None, label='Device depth for the circuit', unit='m', min=0.0, min_exclusive=True,
          optional=True, visible_if=(('geometry', ('planar',)),),
          help='2D planar models with an external_circuit (required there): depth along z that turns the A/m of the '
               'cross-section into the amperes of the circuit; an area of the device in the circuit = width x this '
               '(parallel cells: their total depth). Contact currents, gate charges, admittances and scalars stay per '
               'metre. Unused without a circuit, when axisymmetric (whole rings) and in 3D.',
          tip='How deep the device is along z. The external circuit needs it to know the real current in amperes; the '
              'contact results stay per metre of depth.'),
    Param('ac_generation_factor', 'float', 0.0, label='AC generation factor', unit='1',
          help='frequency_response study: modulation dG = factor x the coupled generation (slot generation, '
               'em_semiconductor_generation), phase 0, as light of that modulation depth; the generation features have '
               'their own ac_factor. The response is linear in it (small_signal_response).',
          tip='Modulates the light-generated carriers in a frequency response study: 1 means the response to the '
              'full absorbed light, per unit of modulation.'),
)
AC_FACTOR_PARAM = Param(
    'ac_factor', 'float', 0.0, label='AC factor', unit='1',
    help='frequency_response study: modulation dG = ac_factor x rate (phase 0, exp(+j omega t)) about the DC '
         'solution, e.g. modulated light on a photodiode; small_signal_response reports the currents and circuit '
         'voltages it causes, linear in it (1 = per unit modulation of the rate). 0 = constant light.',
    tip='Modulates this generation in a frequency response study, as light whose brightness varies; 0 keeps it '
        'constant.')


def circuit_features() -> tuple:
    """The external_circuit and circuit_probe FeatureTypes."""
    return (external_circuit_feature(
        DRIVEN_FEATURES, _GRIDS, port_form='admittance',
        analyses=lambda settings: ('transient',) if steps_in_time(settings) else ('stationary',)),
        circuit_probe_feature(_GRIDS))


def validate_terminal_drive(vctx, physics_spec, feature_spec, values):
    """Validate of a contact or gate: the waveform's warnings, or with drive 'circuit' an external_circuit in the
    physics and neither a waveform nor an ac_voltage of its own."""
    if values.get('drive') != 'circuit':
        return validate_waveform(vctx, physics_spec, feature_spec, values)
    issues = validate_circuit_drive(vctx, physics_spec, feature_spec, values)
    if (values.get('waveform') or 'constant') != 'constant' or values.get('ac_voltage'):
        issues.append(Issue('error', feature_path(physics_spec, feature_spec),
                            "drive 'circuit' takes its voltage from the netlist: set waveform to constant and "
                            'ac_voltage to 0 (AC values and waveforms belong to the V / I sources there)'))
    return issues


def has_circuit(physics_spec) -> bool:
    """Whether an external_circuit is enabled."""
    return any(feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE for feature in physics_spec.features)


def driven_terminals(physics_spec) -> int:
    """Contacts and gates on an enabled external circuit (0 without one)."""
    return circuit_port_count(physics_spec, DRIVEN_FEATURES) if has_circuit(physics_spec) else 0


def _netlist(physics_spec, parameters):
    """The netlist of the enabled external_circuit parsed at the model's parameters, None without one or when it does
    not parse (reported at the feature)."""
    for feature in physics_spec.features:
        if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE:
            text = (feature.params or {}).get('netlist') if isinstance(feature.params, dict) else None
            if not isinstance(text, str):
                return None   # the default netlist names a coil: the feature reports it
            try:
                return parse_netlist(netlist_text(feature.params, parameters), f"external_circuit '{feature.name}'",
                                     reported_elsewhere())
            except ValueError:
                return None
    return None


def largest_source_voltage(physics_spec, parameters) -> float:
    """Largest |DC value| [V] of the circuit's voltage sources: the guess of the driven voltages in the estimates."""
    netlist = _netlist(physics_spec, parameters)
    if netlist is None:
        return 0.0
    return max((abs(element.source.dc) for element in netlist.elements if element.kind == 'V'), default=0.0)


def circuit_ac_source(physics_spec, parameters) -> bool:
    """Whether a V / I source of the enabled circuit has an AC value."""
    netlist = _netlist(physics_spec, parameters)
    return netlist is not None and any(element.kind in ('V', 'I') and element.source.ac != 0.0
                                       for element in netlist.elements)


def generation_modulated(vctx, physics_spec) -> bool:
    """Whether ac_generation_factor or an enabled generation feature's ac_factor is not 0."""
    values = [(physics_spec.settings or {}).get('ac_generation_factor', 0.0)
              if isinstance(physics_spec.settings, dict) else 0.0]
    values += [feature.params.get('ac_factor', 0.0) for feature in physics_spec.features
               if feature.enabled and feature.type in ('generation', 'illumination') and isinstance(feature.params, dict)]
    return any(evaluates_to(value, vctx.parameters, lambda number: number != 0.0) for value in values)


def circuit_issues(vctx, physics_spec, settings_values, path) -> list:
    """Errors of a device on an external circuit: no depth in a planar 2D model, quasi-static time stepping, terminals
    without an X element, X elements with different second nodes, IC= and voltage-controlled switches in a transient."""
    if not has_circuit(physics_spec):
        return []
    issues = []
    if (not vctx.spec.is_3d and not is_axisymmetric(settings_values) and settings_values.get('thickness') is None):
        issues.append(Issue('error', path, 'the external_circuit of a planar 2D device needs the setting thickness: '
                                           'the depth of the device along z that turns its A/m into amperes'))
    if vctx.study_type == TIME_DEPENDENT_STUDY and not steps_in_time(settings_values):
        issues.append(Issue('error', path, "an external_circuit in a time_dependent study needs time_stepping "
                                           "'transient': quasi_static re-solves steady states, in which capacitors and "
                                           'inductors carry no time-dependent currents'))
    driven = [feature for feature in physics_spec.features
              if feature.enabled and feature.type in DRIVEN_FEATURES and isinstance(feature.params, dict)
              and feature.params.get('drive') == 'circuit']
    if not driven:
        issues.append(Issue('error', path, "the external_circuit drives no contact or gate: set the drive of one to "
                                           "'circuit' and name it in an X element"))
    netlist = _netlist(physics_spec, vctx.parameters)
    if netlist is None:
        return issues
    named = [element.device for element in netlist.devices]
    for feature in driven:
        if named.count(feature.name) != 1:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f"drive 'circuit': {named.count(feature.name)} X elements of the external_circuit name "
                                f'{feature.name!r}, it needs exactly one'))
    references = sorted({element.nodes[1] for element in netlist.devices})
    if len(references) > 1:
        issues.append(Issue('error', path, 'the X elements of the external_circuit have different second nodes: all '
                                           "must have the same one, the device's 0 V reference (e.g. 0)"))
    if is_transient(settings_values, vctx.study_type):
        ic = ic_elements(netlist)
        if ic:
            issues.append(Issue('error', path, f"{', '.join(ic)} set IC=: the transient starts from the operating "
                                               'point of the device with its circuit, which ignores them; drop IC='))
        controlled = event_switches(netlist)
        if controlled:
            issues.append(Issue('error', path, f"{', '.join(controlled)}: only time-controlled switches (S n+ n- model "
                                               'PULSE(...)) run in a transient of a device circuit, none controlled '
                                               'by a voltage or by a threshold switch'))
    return issues


# ---- estimates ----
def circuit_memory_items(physics_spec, study_type, unknowns) -> list:
    """Host items of the device responses per driven terminal (and one for the prescribed change): right-hand side and
    solution, real, and complex in a frequency_response study."""
    ports = driven_terminals(physics_spec)
    if not ports:
        return []
    value_bytes = COMPLEX128_BYTES if study_type == FREQUENCY_RESPONSE_STUDY else FLOAT64_BYTES
    return [(_RESPONSES, 2 * (ports + 1) * value_bytes * int(unknowns))]


def circuit_iterations(ports, steps, iterations, chord_steps, resolved=1.0) -> tuple:
    """(iterations, chord steps) of coupled Newton solves with a circuit: `steps` rounds (device solves) of the given
    iterations x resolved, each with one factorisation and ports + 1 solves for the terminal responses."""
    return resolved * iterations + steps * (ports + 1.0), resolved * chord_steps + steps * float(ports)


def circuit_method_step(ports, labels) -> MethodStep:
    """SolveMethod step of the coupled operating point / time stage; labels: the memory items it creates."""
    return MethodStep(
        'circuit', 'Close the external circuit',
        f'The Newton matrix of the device gives how the currents of its {ports} circuit-driven terminal(s) change with '
        'their voltages (one factorisation, one solve per terminal). The circuit is solved with the device as that '
        'straight line, the device again at the new voltages, until both agree; changes larger than the largest bias '
        'step are taken in parts. A time step repeats this at each of its stages, displacement currents included.',
        terms=('newton', 'continuation'),
        creates=tuple(HeldObject(label) for label in labels),
        equation=(r'\mathbf{I}(\mathbf{V}) &\approx \mathbf{I}_{k} + \mathbf{Y} \left( \mathbf{V} - \mathbf{V}_{k} '
                  r'\right), \quad Y_{ab} = \frac{\partial I_{a}}{\partial V_{b}} \\ \mathbf{f}_{\text{circuit}}\left( '
                  r'\mathbf{V}, \mathbf{I} \right) &= 0'),
        symbols=((r'\mathbf{I}', 'currents from the circuit into the device terminals (x the device depth in 2D)'),
                 (r'\mathbf{V}', 'terminal voltages the circuit sets; k: the last solved ones'),
                 (r'\mathbf{Y}', 'terminal conductances of the device (in a time step with the capacitances over the '
                                 'step length)'),
                 (r'\mathbf{f}_{\text{circuit}}', "the netlist's node and branch equations")))
