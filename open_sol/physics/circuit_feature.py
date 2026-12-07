"""The selection-free 'external_circuit' feature shared by the field physics that couple to core.circuit.FieldCircuit
(electric_currents_ac terminals, also at 0 Hz; magnetic_fields_ac coils on triangles; magnetic_fields_ac_3d and
magnetic_fields_transient coils): the netlist Param, its validation against the physics' circuit-driven features, the
apply (solver.circuit = FieldCircuit), the table result, validate_circuit_drive of the device features and the port
count of the estimates. A physics adding it implements the port protocol of core.circuit (circuit_ports /
circuit_solve) and calls circuit.solve_stationary, solve_harmonic or solve_transient in its solve."""
from ..core.circuit import ELEMENT_KINDS, RESULT_COLUMNS, FieldCircuit, parse_netlist
from ..model.schema import FeatureType, Issue, Param, feature_path

EXTERNAL_CIRCUIT_FEATURE = 'external_circuit'
_DEFAULT_NETLIST = 'V1 in 0 AC 1\nR1 in a 1\nX1 a 0 coil'

_NETLIST_HELP = (
    "One element per line ('*' comment lines, ';' inline comments; node 0 or gnd is ground; SPICE suffixes f p n u m k "
    'meg g t): R<name> n+ n- ohms, L<name> n+ n- henries, C<name> n+ n- farads, K<name> L<a> L<b> k (M = k sqrt(La '
    'Lb), 0 < |k| <= 1, dots at n+), V<name> / I<name> n+ n- [DC v] [AC mag [phase_deg]] [SIN(vo va freq [td [theta '
    '[phase_deg]]])] [PWL(t1 v1 t2 v2 ...)] (I flows from n+ through the source to n-), E<name> / G<name> n+ n- nc+ '
    'nc- gain (voltage / current controlled by v(nc+) - v(nc-)), H<name> / F<name> n+ n- <branch> gain (controlled by '
    'the current of a V, L, X, E or H element), X<name> n+ n- <feature>: a {devices} feature of this physics with '
    'drive circuit (current from n+ into the device). Frequency-domain physics use the AC phasors (no AC = 0, as a '
    'SPICE AC analysis); stationary (0 Hz / DC) solves the DC values with inductors shorted and capacitors open; '
    'transient physics use SIN / PWL, else DC, from rest.')


def _apply_circuit(ctx, solver, feature_spec, values, selection):
    if getattr(solver, 'circuit', None) is not None:
        raise ValueError(f"external_circuit '{feature_spec.name}': the physics already has an external circuit")
    circuit = FieldCircuit(values['netlist'], f"external_circuit '{feature_spec.name}'")
    solver.circuit = circuit
    return circuit


def _circuit_result(session, solver, circuit, feature_spec, options):
    return circuit.result_table()


def _make_validate(device_feature_types):
    def validate(vctx, physics_spec, feature_spec, values):
        """The netlist parses; every X element names an enabled device feature of this physics with drive
        'circuit'; one external_circuit per physics."""
        path = feature_path(physics_spec, feature_spec)
        circuits = [feature for feature in physics_spec.features
                    if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE]
        issues = []
        if len(circuits) > 1 and circuits[0].name != feature_spec.name:
            issues.append(Issue('error', path, f'{len(circuits)} external_circuit features: one per physics'))
        try:
            netlist = parse_netlist(values.get('netlist'), f"external_circuit '{feature_spec.name}'")
        except ValueError as exc:
            return issues + [Issue('error', path, str(exc))]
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
        return issues
    return validate


def circuit_port_count(physics_spec, device_feature_types=('coil',)) -> int:
    """Enabled device features with drive 'circuit' (raw params): FieldCircuit solves the field once per port column
    and operator, on top of the physics' own solves (estimates)."""
    return sum(1 for feature in physics_spec.features
               if feature.enabled and feature.type in device_feature_types and isinstance(feature.params, dict)
               and feature.params.get('drive') == 'circuit')


def validate_circuit_drive(vctx, physics_spec, feature_spec, values):
    """Validate of a device feature (coil, terminal): drive 'circuit' needs an enabled external_circuit feature in the
    same physics (whose validate checks that its netlist names the device)."""
    if values.get('drive') != 'circuit' or any(
            feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE for feature in physics_spec.features):
        return []
    return [Issue('error', feature_path(physics_spec, feature_spec),
                  f"drive 'circuit' needs an external_circuit feature in this physics whose netlist names "
                  f"{feature_spec.name!r}")]


def external_circuit_feature(device_feature_types, grids) -> FeatureType:
    """The external_circuit FeatureType of a physics whose `device_feature_types` (e.g. ('coil',)) take drive
    'circuit', on `grids`."""
    devices = ' / '.join(device_feature_types)
    return FeatureType(
        EXTERNAL_CIRCUIT_FEATURE, 'External circuit', 'source', None, result_kind='table',
        params=(Param('netlist', 'str', _DEFAULT_NETLIST, label='Netlist',
                      help=_NETLIST_HELP.format(devices=devices),
                      tip=f'SPICE-style circuit text; an X line connects a {devices} with drive "External circuit".'),),
        summary=f'Connects {devices} features to a circuit of resistors, inductors, capacitors and sources.',
        description=('A SPICE-like circuit solved together with the field (modified nodal analysis; the field '
                     'devices enter through their impedance matrix, a Schur complement on the field factor). Element '
                     f"kinds: {', '.join(f'{letter} {kind}' for letter, kind in ELEMENT_KINDS.items())}. Result "
                     f"'table': one row [{', '.join(RESULT_COLUMNS)}] per element of the last solve (voltage n+ - "
                     'n-; current from n+ through the element); transient runs add times and current_<element> '
                     'series.'),
        apply=_apply_circuit, result=_circuit_result, validate=_make_validate(tuple(device_feature_types)),
        grids=tuple(grids))
