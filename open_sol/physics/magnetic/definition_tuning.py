"""TUNED_AT capacitors of an external circuit (core.circuit_netlist) in both time-harmonic A types: their validation
(tuning_issues), scalar names and help text. The solver side is circuit.tune_circuit."""
from ...core.circuit import TunedValue
from ...core.circuit_netlist import tuned_names
from ...model.schema import Issue, feature_path
from ..circuit_feature import EXTERNAL_CIRCUIT_FEATURE
from .ac_nonlinear import EFFECTIVE_CURVE

_DEVICE_TYPES = ('coil', 'solid_conductor')
TUNED_SCALARS_HELP = ('per TUNED_AT capacitor of the external_circuit <capacitor>_capacitance [F] (the value found; '
                      'planar: F m, as the circuit takes voltages per metre) and <capacitor>_inductance [H; planar '
                      'H/m], that of its coil at the tuned frequency')


def tuning_issues(vctx, physics_spec, feature_spec, settings, netlist) -> list:
    """Error Issues of the netlist's TUNED_AT capacitors: saturating cores (their inductance follows the current that
    the capacitor sets) and voltage-driven conductors (a short circuit beside the coil, not an open device)."""
    tuned = ', '.join(element.name for element in netlist.tuned)
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if settings.get('ac_nonlinearity') == EFFECTIVE_CURVE:
        issues.append(Issue('error', path, f'{tuned} (TUNED_AT) needs linear materials: with ac_nonlinearity '
                                           f"'{EFFECTIVE_CURVE}' the inductance depends on the current, which "
                                           "depends on the capacitor. Use ac_nonlinearity 'none' or "
                                           "'small_signal', or give the capacitance as a number"))
    types = {item.name: item for item in vctx.registry.physics_type(physics_spec.type).features}
    for feature in physics_spec.features:
        if not feature.enabled or feature.type not in _DEVICE_TYPES:
            continue
        values = vctx.values(types[feature.type].params, feature.params if isinstance(feature.params, dict) else {})
        if values is not None and values.get('drive') == 'voltage' and values.get('conductor', 'solid') == 'solid':
            issues.append(Issue('error', path, f"{tuned} (TUNED_AT) takes the inductance of its coil with every other "
                                               f"device open, but the voltage drive of '{feature.name}' acts as a "
                                               'short circuit: drive it by a current or by the circuit'))
    return issues


def tuned_scalar_names(physics_spec) -> list:
    """<capacitor>_capacitance and _inductance per TUNED_AT capacitor of the enabled external_circuit."""
    return [f'{name}_{key}' for feature in physics_spec.features
            if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE and isinstance(feature.params, dict)
            for name in tuned_names(str(feature.params.get('netlist', ''))) for key in TunedValue._fields]
