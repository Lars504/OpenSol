"""The selection-free 'external_circuit' feature shared by the field physics that couple to core.circuit.FieldCircuit
(electric_currents_ac terminals, also at 0 Hz; magnetic_fields_ac coils on triangles; magnetic_fields_ac_3d and
magnetic_fields_transient(_3d) coils): the netlist Param and its help (grammar of core.circuit_netlist, device
parameters read from core.circuit_devices.MODEL_PARAMETERS), its validation against the physics' circuit-driven
features and analyses, the apply (solver.circuit = FieldCircuit), the table result, validate_circuit_drive of the
device features, the port count of the estimates, the step-control settings circuit_step_params of the transient
physics and their circuit_probe feature (one circuit voltage / current as a 'timeseries' for derived values). A physics
adding it implements the port protocol of core.circuit (circuit_ports / circuit_solve) and calls
circuit.solve_stationary, solve_harmonic or solve_transient in its solve.

Analyses (core.circuit.ANALYSES): every physics declares the circuit analyses it runs (`analyses=` of
external_circuit_feature: a tuple, or a callable of the resolved physics settings for a type whose analysis follows a
setting, e.g. electric_currents_ac: 'stationary' at frequency 0, else 'harmonic'). A harmonic analysis solves the AC
phasors of a LINEAR netlist, so validation refuses D / S / M / Q / J (core.circuit_netlist.NONLINEAR_KINDS) there;
stationary (operating point) and transient analyses take them. The settings are read at their resolved base values: a
parameter sweep that moves electric_currents_ac off 0 Hz with a nonlinear netlist still raises at solve_harmonic.
drift_diffusion declares 'stationary' / 'transient' for its AC analysis too: it linearises the circuit about its own
coupled operating point (FieldCircuit.solve_ports, port_form 'admittance'), so nonlinear netlists are sound there.
Transmission lines (T) enter every analysis; a transient takes steps of a fraction of the shortest delay
(core.sub_steps.start_controller), which validation reports (line_sub_steps) and circuit_substep_item prices."""

from ..core.circuit import (ANALYSES, ELEMENT_KINDS, FLUX_ATOL, NONLINEAR_KINDS, RESULT_COLUMNS, FieldCircuit,
                            circuit_quantity, parse_netlist)
from ..core.circuit_devices import MODEL_PARAMETERS, MODEL_TYPES
from ..core.circuit_lines import MAX_DIVISIONS, STEPS_PER_DELAY, step_divisions
from ..core.circuit_mna import ERROR_CURRENT_ATOL, ERROR_VOLTAGE_ATOL
from ..core.circuit_netlist import SWITCH_ON_LEVEL, line_step_text
from ..core.circuit_sources import SwitchControl
from ..core.model_check import ModelCheck, reported_elsewhere
from ..core.sub_steps import MAX_TIME_TOLERANCE
from ..model.braced_text import with_numbers
from ..model.schema import (PERIODIC_STEADY_STATE_STUDY, FeatureType, Issue, Param, feature_path,
                            model_check_level)
from ..model.switches import model_switches, switches_of

EXTERNAL_CIRCUIT_FEATURE = 'external_circuit'
CIRCUIT_PROBE_FEATURE = 'circuit_probe'
HARMONIC_ANALYSES = ('harmonic',)      # analyses that need a linear netlist (no D / S / M / Q / J)
ADAPTIVE_TIME_STEP_SETTING = 'adaptive_time_step'
TIME_TOLERANCE_SETTING = 'time_tolerance'
DEFAULT_TIME_TOLERANCE = 1e-3
# run-time estimates of a transient physics with an external circuit (circuit_substep_item; stated guesses, not fitted):
# a source / time-controlled switch corner inside a step splits it (the landing step, then a backward-Euler restart):
# one more step per corner; an adaptive run takes this many steps per time_step step (edges refined, rejected steps
# retaken)
SUBSTEPS_PER_BREAKPOINT = 1.0
ADAPTIVE_STEP_FACTOR_GUESS = 2.0
_TUNING_DESCRIPTION = (
    ' Resonant circuits (wireless charging, resonant power transfer, induction heating): a compensation '
    'capacitor written C2 b 0 TUNED_AT={f0} COIL=X2 tunes itself to its coil in every design of a parameter study; its '
    'value is the scalar output C2_capacitance, the inductance used C2_inductance. Coupled coils are each tuned to '
    'their own inductance with the other one open. TUNED_AT is a frequency of its own: in a frequency sweep the '
    'capacitor keeps the value found there (with a reused build for all frequencies, else found again per value; a '
    'solve at another frequency than TUNED_AT factorises the field once more). A change of material, e.g. by heat, '
    'tunes it again. Not with saturating cores (ac_nonlinearity effective_curve), where the inductance follows the '
    'current; a winding_capacitance is not counted in the inductance.')
_DEFAULT_NETLIST = 'V1 in 0 AC 1\nR1 in a 1\nX1 a 0 coil'


def _model_text() -> str:
    """'.model types (device): NAME=default ...' per device of core.circuit_devices (help text)."""
    types = {}
    for model_type, (device, _) in MODEL_TYPES.items():
        types.setdefault(device, []).append(model_type.upper())
    return '; '.join(f"{' / '.join(names)}: " + ' '.join(f'{name}={parameter.default:g}'
                                                          for name, parameter in MODEL_PARAMETERS[device].items())
                     for device, names in types.items())


_NETLIST_HELP = (
    "One element or card per line ('*' comment lines, ';' inline comments, a line starting with '+' continues the "
    "previous one; node 0 or gnd is ground; SPICE suffixes f p n u m k meg g t; names case-insensitive, nodes "
    'case-sensitive). Linear: R<name> n+ n- ohms, L<name> n+ n- henries [IC=i0], C<name> n+ n- farads [IC=v0], '
    'or, in the time-harmonic magnetic types (magnetic_fields_ac on triangles, magnetic_fields_ac_3d), C<name> n+ n- '
    'TUNED_AT=hertz COIL=<X element> [TYPE=SERIES | PARALLEL]: a capacitor whose value the solve finds from the '
    'impedance R + j omega L of that coil at that frequency, every other coil open (eddy currents and linear cores '
    'included): SERIES (default) C = 1 / (omega^2 L) cancels the reactance of the coil, PARALLEL (across the coil) C = '
    'L / (R^2 + omega^2 L^2) leaves a pure resistance and the largest voltage for a voltage induced in the coil; '
    'K<name> L<a> L<b> k (M = k sqrt(La Lb), 0 < |k| <= 1, dots at n+), V<name> / I<name> n+ n- [DC v] [AC mag '
    '[phase_deg]] [SIN(vo va freq [td [theta [phase_deg]]]) | PWL(t1 v1 t2 v2 ...) | PULSE(v1 v2 td tr tf pw per '
    '[ncycles]) | PWM(vlo vhi freq duty [td [tr [tf [fmod [index [phase_deg]]]]]])] (I flows from n+ through the '
    'source to n-; PULSE needs all seven values, ncycles 0 = no end; PWM: one pulse per carrier period 1 / freq, '
    'centred in it, period mean vlo + d (vhi - vlo), fixed d = duty or sinusoidal PWM d = duty + index / 2 sin(2 pi '
    'fmod t + phase) sampled at each period start), E<name> / G<name> n+ n- nc+ nc- gain (voltage / current '
    'controlled by v(nc+) - v(nc-)), H<name> / F<name> n+ n- <branch> gain (controlled by the current of a V, L, X, E '
    'or H element), T<name> a+ a- b+ b- Z0=ohms TD=seconds or Z0=ohms F=hertz [NL=wavelengths, default 0.25] (ideal '
    'lossless transmission line from port a to port b; its two return nodes carry the opposite currents and are not '
    'connected to each other: tie both to ground, or each side floats), X<name> n+ n- <feature>: a {devices} '
    'feature of this physics with drive circuit (current from n+ into the device). Nonlinear (each names a '
    '.model of its device): D<name> anode cathode model; S<name> n+ n- nc+ nc- model '
    '(voltage-controlled: RON above VT + VH, ROFF below VT - VH); S<name> n+ n- model PULSE(...) | PWM(...) '
    '(time-controlled: RON while the waveform > {on_level}); S<name> n+ n- model CONTROL(<switch>) (RON while that '
    'threshold_switch of the model is on: a result of the run opens and closes it; in series with a source it turns '
    'the source on and off); M<name> drain gate source bulk model (level 1); '
    'Q<name> collector base emitter model (Gummel-Poon lite); J<name> drain gate source model (JFET, level 1; VTO < 0 '
    'is a depletion device for NJF and PJF alike). Cards: .model <name> <type>(NAME=value ...) with type: '
    'parameters=defaults (SI units; omitted ones keep the default) {models}; .param NAME=value ... (a value position '
    'takes a number, one of these names or {name}; no expressions of them); .subckt <name> pin ... [PARAMS:] '
    '[NAME=default ...] ... .ends [<name>], used as X<inst> node ... <name> [NAME=value ...] (elements become '
    'X<inst>.<element>, '
    'internal nodes X<inst>.<node>; .param / .model only at the top level); .end (only comments after it); other '
    'cards are errors. Parameters of the model: wherever a number stands, also an expression in braces, e.g. R1 a b '
    '{R_load} or V1 a 0 PULSE(0 {V_high} 0 {t_rise} {t_rise} {duty/f_s} {1/f_s}), with the units of expressions '
    'inside ({5*um}, {2*ms}; there m is no suffix); they can be swept, and {name} of a .param or .subckt parameter of '
    'the netlist itself comes first. Ideal edges (PULSE / PWM tr or tf = 0) are left-continuous jumps: at the jump '
    'time the old level holds, the new one right after. Transient stepping: the steps land on every source corner '
    '(PWL points, '
    'PULSE / PWM edge starts and ends) and switching time and restart by backward Euler after it; a time-controlled '
    'switch flips exactly at its waveform crossings; a voltage-controlled switch flips where its control crosses '
    'VT + VH (on) or VT - VH (off), the step retaken to end there (linear interpolation of the control); a control '
    'that an ideal edge pushes past its threshold (e.g. a gate source through resistors) flips the switch at the '
    'edge (its level right after the edge, charges and coil currents held); VH > 0 keeps a control that hovers at VT '
    'from chattering. A transmission line is solved by its travelling waves: the '
    'steps are at most a quarter of the shortest delay TD (the time step is divided for it) and land on the arrivals '
    'of jumps and their echoes; a delay far below the time step is refused: use L = Z0 TD and C = TD / Z0. '
    'Analyses: frequency-domain physics use the AC phasors of a linear netlist '
    '(no AC = 0, as a SPICE AC analysis; D / S / M / Q / J are refused there, except by drift_diffusion, which '
    'linearises them at its operating point); stationary (0 Hz / DC) solves the DC '
    'operating point with inductors shorted and capacitors open (D / S / M / Q / J by Newton); transient physics use '
    'the SIN / PWL / PULSE / PWM waveforms, else DC, from the IC= values (0 without), as SPICE UIC, or, where the '
    "physics starts from a DC state (electric_currents_transient initial 'stationary', drift_diffusion), from the "
    "operating point of the circuit closed through the field at the sources' start values (IC= refused there).")


def _make_apply(port_form, tunable):
    def apply(ctx, solver, feature_spec, values, selection):
        if getattr(solver, 'circuit', None) is not None:
            raise ValueError(f"external_circuit '{feature_spec.name}': the physics already has an external circuit")
        circuit = FieldCircuit(values['netlist'], f"external_circuit '{feature_spec.name}'",
                               reported_elsewhere(),   # the build's validation refused or reported the netlist
                               port_form=port_form, tunable=tunable)
        solver.circuit = circuit
        names = frozenset(control.name for control in circuit.system.outside_controls)
        if names:
            switches = switches_of(ctx.parameters)   # {name: (off, on) factor}

            def refresh():
                circuit.system.set_controls({name: ctx.parameters[name] == switches[name][1] for name in names})
            refresh()
            ctx.follow_switches(names, (solver.name,), refresh)
        return circuit
    return apply


def _circuit_result(session, solver, circuit, feature_spec, options):
    return circuit.result_table()


def _settings_values(vctx, physics_spec):
    """Resolved settings of the physics (None when they do not resolve: the settings checks report that)."""
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    return vctx.values(vctx.registry.physics_type(physics_spec.type).settings, settings)


def frequency_analyses(settings) -> tuple:
    """`analyses` callable of a physics with a 'frequency' setting whose 0 Hz is a stationary (DC) solve
    (electric_currents_ac): ('stationary',) at frequency 0, else ('harmonic',)."""
    return ('stationary',) if settings['frequency'] == 0.0 else ('harmonic',)


def _checked_analyses(analyses, owner) -> tuple:
    analyses = tuple(analyses)
    if not analyses or not set(analyses) <= set(ANALYSES):
        raise ValueError(f"{owner}: analyses must be a non-empty tuple of {', '.join(ANALYSES)}, got {analyses!r}")
    return analyses


def _make_validate(device_feature_types, analyses, tuning_issues):
    def validate(vctx, physics_spec, feature_spec, values):
        """The netlist parses; every X element names an enabled device feature of this physics with drive
        'circuit'; one external_circuit per physics; no D / S / M / Q / J under a harmonic analysis; TUNED_AT
        capacitors only where the physics tunes them (tuning_issues)."""
        path = feature_path(physics_spec, feature_spec)
        circuits = [feature for feature in physics_spec.features
                    if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE]
        issues = []
        if len(circuits) > 1 and circuits[0].name != feature_spec.name:
            issues.append(Issue('error', path, f'{len(circuits)} external_circuit features: one per physics'))
        try:
            netlist = parse_netlist(values.get('netlist'), f"external_circuit '{feature_spec.name}'",
                                    ModelCheck(model_check_level(vctx.spec),
                                               lambda text: issues.append(Issue('warning', path, text))))
        except ValueError as exc:
            return issues + [Issue('error', path, str(exc))]
        switches = {feature.name for _, feature in model_switches(vctx.spec)}
        for element in netlist.elements:
            if isinstance(element.source, SwitchControl) and element.source.name not in switches:
                issues.append(Issue('error', path, f'{element.name} is controlled by {element.source.name!r}, which '
                                                   'is no enabled threshold_switch feature of the model'))
        features = {feature.name: feature for feature in physics_spec.features if feature.enabled}
        for element in netlist.devices:
            feature = features.get(element.device)
            params = feature.params if feature is not None and isinstance(feature.params, dict) else {}
            if feature is None or feature.type not in device_feature_types:
                issues.append(Issue('error', path, f'{element.name} names {element.device!r}, which is no enabled '
                                                   f"{' / '.join(device_feature_types)} feature of this physics"))
            elif params.get('drive') != 'circuit':
                issues.append(Issue('error', path, f"{element.name} names {element.device!r}, whose drive is not "
                                                   "'circuit'"))
        if callable(analyses):
            settings = _settings_values(vctx, physics_spec)
            runs = (None if settings is None else
                    _checked_analyses(analyses(settings), f"external_circuit of '{physics_spec.type}'"))
        else:
            runs = analyses
        nonlinear = netlist.nonlinear_elements
        if nonlinear and runs is not None and set(runs) & set(HARMONIC_ANALYSES):
            names = ', '.join(f'{element.name} ({ELEMENT_KINDS[element.kind]})' for element in nonlinear)
            issues.append(Issue('error', path, f'{names}: this physics solves the circuit as AC phasors (harmonic '
                                               f'analysis), which needs a linear netlist; '
                                               f"{' / '.join(NONLINEAR_KINDS)} elements work only in stationary (DC "
                                               'operating point) and transient analyses'))
        if netlist.tuned:
            settings = _settings_values(vctx, physics_spec)
            if tuning_issues is None:
                issues.append(Issue('error', path, f"{', '.join(element.name for element in netlist.tuned)}: TUNED_AT "
                                                   'works only in magnetic_fields_ac on triangles and '
                                                   'magnetic_fields_ac_3d, which solve the inductance of the coil: '
                                                   'give the capacitance as a number'))
            elif settings is not None:
                issues.extend(tuning_issues(vctx, physics_spec, feature_spec, settings, netlist))
        if netlist.lines and runs is not None and 'transient' in runs:
            issues.extend(_line_issues(vctx, path, physics_spec, netlist))
        return issues
    return validate


def line_sub_steps(netlist, settings_values) -> int:
    """Sub-steps per time_step that the transmission lines of a netlist (or None) ask of a transient physics
    (CircuitSystem.capped_step); 1 without any."""
    if netlist is None or not netlist.lines or not settings_values.get('time_step'):
        return 1
    limit = min(line.delay for line in netlist.lines) / STEPS_PER_DELAY
    return step_divisions(float(settings_values['time_step']), limit,
                          halve=bool(settings_values.get(ADAPTIVE_TIME_STEP_SETTING)))


def _line_issues(vctx, path, physics_spec, netlist) -> list:
    """Of the transmission lines of a transient run: an error for a delay too short for the time_step, a warning when
    the time_step is divided for them; none in a periodic steady state (no time steps)."""
    settings = None if vctx.study_type == PERIODIC_STEADY_STATE_STUDY else _settings_values(vctx, physics_spec)
    divisions = 1 if settings is None else line_sub_steps(netlist, settings)
    if divisions == 1:
        return []
    time_step = float(settings['time_step'])
    if divisions > MAX_DIVISIONS:
        return [Issue('error', path, line_step_text(netlist, time_step))]
    line = min(netlist.lines, key=lambda element: element.delay)
    return [Issue('warning', path, f'the transmission line {line.name} (delay {line.delay:.4g} s) divides every '
                                   f'time_step ({time_step:.4g} s) into {divisions} steps, and the run takes about '
                                   'that many times longer; a line much shorter than the time step can be replaced by '
                                   'its lumped L = Z0 TD and C = TD / Z0')]


def circuit_port_count(physics_spec, device_feature_types=('coil',)) -> int:
    """Enabled device features with drive 'circuit' (raw params): FieldCircuit solves the field once per port column
    and operator, on top of the physics' own solves (estimates)."""
    return sum(1 for feature in physics_spec.features
               if feature.enabled and feature.type in device_feature_types and isinstance(feature.params, dict)
               and feature.params.get('drive') == 'circuit')


def netlist_text(params, parameters) -> str:
    """The netlist of raw external_circuit params with the expressions in its braces replaced by numbers (the default
    one without an entry): what every reader of raw params parses; ValueError when one does not evaluate."""
    return with_numbers(params.get('netlist', _DEFAULT_NETLIST), 'netlist', parameters)


def _enabled_netlist(physics_spec, parameters):
    """Parsed netlist of the enabled external_circuit, None without one; ValueError when it does not parse."""
    circuits = [feature for feature in physics_spec.features
                if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE]
    if not circuits:
        return None
    params = circuits[0].params if isinstance(circuits[0].params, dict) else {}
    return parse_netlist(netlist_text(params, parameters), f"external_circuit '{circuits[0].name}'",
                         reported_elsewhere())


def circuit_breakpoint_count(physics_spec, duration, parameters):
    """Distinct corner times in (0, duration] of the enabled external_circuit's sources and time-controlled switches
    (core.circuit_sources.SourceSpec.breakpoints of the netlist parsed at the model's parameters); 0 without an external
    circuit; None when the netlist does not parse (validation reports it) or a waveform spans more periods than
    breakpoints() takes."""
    import numpy as np
    try:
        netlist = _enabled_netlist(physics_spec, parameters)
        if netlist is None:
            return 0
        corners = [element.source.breakpoints(0.0, float(duration)) for element in netlist.elements
                   if element.source is not None]
    except ValueError:
        return None
    return int(np.unique(np.concatenate(corners)).size) if corners else 0


def circuit_substep_item(estimate, physics_spec, settings_values, duration, step_duration, parameters):
    """(TimeItem 'external circuit sub-steps' or None, not-estimated labels) of a transient physics' run-time
    estimate (per-step items at dt_limit = time_step) with an enabled external_circuit (duration, step_duration:
    TimeContext counts, for its corners and its steps; parameters: {name: value} of the model, for the netlist): the
    steps beyond step_duration / time_step, SUBSTEPS_PER_BREAKPOINT per source / switch corner
    (circuit_breakpoint_count) plus n step_duration / time_step with the time_step divided by n for transmission
    lines (line_sub_steps), times ADAPTIVE_STEP_FACTOR_GUESS with
    adaptive_time_step, each priced as one step of the estimate (core.time_estimate.per_step_ops); the switching
    events of D / S / M / Q / J, the landings on the arrivals of a line's echoes, retakes and the refactorisations per
    new c0 / dt (a linear model's factor is per run) stay not estimated. (None, ()) without an external circuit; the
    whole sub-step work not estimated when the duration (a study other than time_dependent) or the corners are
    unknown."""
    from ..core import time_estimate as te
    if not any(feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE for feature in physics_spec.features):
        return None, ()
    events = ('external circuit switching events, line echoes and retakes (D / S / M / Q / J state changes), '
              'refactorisations per new c0 / dt of its sub-steps')
    corners = None if duration is None else circuit_breakpoint_count(physics_spec, duration, parameters)
    if corners is None:
        return None, ('external circuit sub-steps (breakpoints, switching events, retakes, adaptive steps)',)
    steps = SUBSTEPS_PER_BREAKPOINT * corners
    factor = line_sub_steps(_enabled_netlist(physics_spec, parameters), settings_values) * (
        ADAPTIVE_STEP_FACTOR_GUESS if settings_values.get(ADAPTIVE_TIME_STEP_SETTING) else 1.0)
    steps += (factor - 1.0) * float(step_duration) / float(settings_values['time_step'])
    if steps <= 0.0:
        return None, (events,)
    return (te.TimeItem('external circuit sub-steps (breakpoint landings, adaptive steps)', 'step', steps, 'guess',
                        te.per_step_ops(estimate)), (events,))


def validate_circuit_drive(vctx, physics_spec, feature_spec, values):
    """Validate of a device feature (coil, terminal): drive 'circuit' needs an enabled external_circuit feature in the
    same physics (whose validate checks that its netlist names the device)."""
    if values.get('drive') != 'circuit' or any(
            feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE for feature in physics_spec.features):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"drive 'circuit' needs an external_circuit feature in this physics whose netlist names "
                  f"{feature_spec.name!r}")]


# --- circuit probe: one node voltage / element current over time --------------------------------------------------

def _apply_circuit_probe(ctx, solver, feature_spec, values, selection):
    return str(values['quantity'])   # read at result time: the external_circuit may be applied after the probe


def _circuit_probe_result(session, solver, quantity, feature_spec, options):
    circuit = getattr(solver, 'circuit', None)
    if circuit is None:
        raise RuntimeError(f"circuit_probe '{feature_spec.name}': the physics has no external circuit")
    times, values, parsed = circuit.series(quantity)
    return {'kind': 'timeseries', 't': times, 'values': values, 'component': parsed.text, 'unit': parsed.unit}


def _validate_circuit_probe(vctx, physics_spec, feature_spec, values):
    """The quantity names a node / element of the physics' enabled external_circuit (its parse errors are its own
    feature's)."""
    path = feature_path(physics_spec, feature_spec)
    circuits = [feature for feature in physics_spec.features
                if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE]
    if not circuits:
        return [Issue('error', path, 'a circuit_probe needs an enabled external_circuit feature in this physics')]
    params = circuits[0].params if isinstance(circuits[0].params, dict) else {}
    try:
        netlist = parse_netlist(netlist_text(params, vctx.parameters), f"external_circuit '{circuits[0].name}'",
                                reported_elsewhere())
    except ValueError:
        return []
    try:
        circuit_quantity(netlist, values.get('quantity'), f"circuit_probe '{feature_spec.name}'")
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    return []


def circuit_probe_feature(grids) -> FeatureType:
    """The selection-free 'circuit_probe' FeatureType of a transient physics with external_circuit: a 'timeseries'
    result (t, values) of one node voltage or element current (core.circuit.circuit_quantity) per committed circuit
    step, so derived values ('at', 'mean', 'integral', windows, fits) and analytic curves read circuit quantities."""
    return FeatureType(
        CIRCUIT_PROBE_FEATURE, 'Circuit probe', 'probe', None, result_kind='timeseries',
        params=(Param('quantity', 'str', 'V(a)', label='Quantity',
                      help="A node voltage V(node) (to ground), V(node1, node2) (node1 - node2) or an element current "
                           "I(element) (from n+ through the element) of the external_circuit netlist; flattened "
                           "subcircuit names X1.n3 / X1.R2; node names case-sensitive.",
                      tip='Which circuit voltage or current to record, e.g. V(out) or I(L1).'),),
        summary='Records a voltage or current of the external circuit at every circuit time step.',
        description=("Result 'timeseries': t [s] and values [V or A] of one circuit quantity at every committed "
                     'circuit step (the sub-steps between the time_step ends included: switching edges and the '
                     "landings on source corners), 'component' its canonical name, 'unit' V / A; the reset state is "
                     "no sample. Derived values read it with source '<physics>.<this feature>' and expression "
                     "'values' ('at' a time, 'mean' / 'max' / 'min' / 'integral' over a window: 'integral' / window "
                     'length is the time mean on uneven steps); analytic curves overlay it with variable t. In a '
                     'periodic_steady_state study: one period, t = 0 .. T (both ends): synthesised from the harmonic '
                     'solution at its frequency-time samples, with D / S / M / Q / J elements the circuit solution in '
                     'time at its own (uneven) times.'),
        apply=_apply_circuit_probe, result=_circuit_probe_result, validate=_validate_circuit_probe,
        grids=tuple(grids))


def circuit_step_params() -> tuple:
    """Step-control settings of a transient physics with an external circuit (its own time_step / time_scheme stay
    the physics' Params): adaptive_time_step (bool, default False) and time_tolerance (float, default
    DEFAULT_TIME_TOLERANCE, shown when adaptive). Contract of a physics adding them: time_step is the largest step;
    adaptive steps follow core.time_stepping.StepController on FieldCircuit.step_error (circuit charges / fluxes and
    the port flux linkages, rtol = time_tolerance) on the dt ladder time_step / 2^k (core.sub_steps); transmission
    lines divide time_step further; both modes land on FieldCircuit.breakpoints and switch events and restart backward
    Euler after them."""
    return (
        Param(ADAPTIVE_TIME_STEP_SETTING, 'bool', False, label='Adaptive time step',
              help='False: every step is time_step, shortened only to land on the circuit breakpoints (PULSE / PWM / '
                   'PWL corners, switch events; backward Euler restarts after each). True: the step length follows '
                   'the local truncation error of the circuit charges / fluxes and the coil flux linkages against '
                   'time_tolerance (core.time_stepping.StepController: rejected steps are retaken shorter, growth at '
                   'most x2), time_step being the largest step, landing on the same breakpoints; steps other than '
                   'landings are rounded down to time_step / 2^k, so the few step lengths reuse their factors.',
              tip='Let the solver choose shorter steps where the circuit or field changes fast (switching edges) '
                  'and longer ones elsewhere, up to the time step.'),
        Param(TIME_TOLERANCE_SETTING, 'float', DEFAULT_TIME_TOLERANCE, label='Time tolerance', unit='1', min=0.0,
              min_exclusive=True, max=MAX_TIME_TOLERANCE, visible_if=((ADAPTIVE_TIME_STEP_SETTING, (True,)),),
              help=f'Relative local-error tolerance of an adaptive step (absolute floors {ERROR_VOLTAGE_ATOL:g} V, '
                   f'{ERROR_CURRENT_ATOL:g} A and {FLUX_ATOL:g} Wb per coil): a step whose error norm exceeds 1 is '
                   'retaken shorter. Above 0.1 the run warns: the steps are hardly controlled then. Unused with a '
                   'fixed step.',
              tip='Accuracy of each adaptive time step; smaller means more, shorter steps.'),
    )


def external_circuit_feature(device_feature_types, grids, *, analyses, port_form='impedance',
                             tuning_issues=None) -> FeatureType:
    """The external_circuit FeatureType of a physics whose `device_feature_types` (e.g. ('coil',)) take drive
    'circuit', on `grids`. `analyses`: the core.circuit.ANALYSES the physics runs (a tuple, or a callable of the
    resolved physics settings returning one): a harmonic one refuses D / S / M / Q / J at validation (no PULSE / PWM
    resolution warning: every transient stepper lands on each corner). port_form 'admittance': a physics that closes
    the circuit through FieldCircuit.solve_ports (nonlinear devices: the contacts and gates of drift_diffusion).
    tuning_issues(vctx, physics_spec, feature_spec, settings, netlist) -> Issues: the physics finds the values of
    TUNED_AT capacitors (FieldCircuit.tune before its solves) under these rules; None: refused."""
    devices = ' / '.join(device_feature_types)
    owner = f'external_circuit_feature({devices})'
    if not callable(analyses):
        analyses = _checked_analyses(analyses, owner)
    netlist_help = (_NETLIST_HELP.replace('{devices}', devices).replace('{on_level}', f'{SWITCH_ON_LEVEL:g}')
                    .replace('{models}', _model_text()))   # not str.format: the help shows the literal {name}
    return FeatureType(
        EXTERNAL_CIRCUIT_FEATURE, 'External circuit', 'source', None, result_kind='table',
        params=(Param('netlist', 'str', _DEFAULT_NETLIST, label='Netlist', parameter_text='netlist', help=netlist_help,
                      tip=f'SPICE-style circuit text; an X line connects a {devices} with drive "External circuit". '
                          'Diodes, switches and transistors need a .model card. Parameters of the model go in '
                          'braces: R1 a b {R_load}.'),),
        summary=f'Connects {devices} features to a circuit of resistors, inductors, capacitors, sources, diodes, '
                'switches, transistors and transmission lines.',
        description=('A SPICE-like circuit solved together with the field (charge / flux-form modified nodal '
                     'analysis, Newton for D / S / M / Q / J; the field devices enter through their impedance matrix, '
                     'a Schur complement on the field factor). Element kinds: '
                     f"{', '.join(f'{letter} {kind}' for letter, kind in ELEMENT_KINDS.items())}. Result 'table': "
                     f"one row [{', '.join(RESULT_COLUMNS)}] per element of the last solve (voltage n+ - n-; current "
                     "from n+ through the element, of a transmission line at its port a; 'analysis' names the solve); "
                     "transient runs add per committed step 'times', current_<element> and voltage_<node> series "
                     "(flattened subcircuit names X1.R2 / X1.n3) and the 'newton_iterations' (circuit Newton "
                     "iterations of the step) and 'coupled_solves' (field solves coupled to the circuit in the step) "
                     "series; a circuit_probe feature (transient physics) "
                     "gives one of them as a 'timeseries' for derived values and "
                     'analytic curves. In the periodic_steady_state study of magnetic_fields_transient(_3d) (harmonic '
                     'balance with the field) the table holds the values at the end of the period and the series one '
                     'period (t = 0 .. T); with D / S / M / Q / J elements also the period means [W] average_power per '
                     'element row, source_power, resistor_loss, device_loss, field_power (the coils) and '
                     'power_balance_error (no transmission line beside them there). Netlists '
                     'without field devices run in scripts through core.circuit_transient (operating_point, '
                     'ac_sweep, simulate_transient with backward Euler / BDF2 / TR-BDF2 and adaptive steps).'
                     + ('' if tuning_issues is None else _TUNING_DESCRIPTION)),
        apply=_make_apply(port_form, tuning_issues is not None), result=_circuit_result,
        validate=_make_validate(tuple(device_feature_types), analyses, tuning_issues), grids=tuple(grids))
