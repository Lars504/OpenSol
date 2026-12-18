"""Model-layer rules of magnetic_fields_transient under the periodic_steady_state study (harmonic balance,
periodic_fem.py): the refused features (validate) and the memory items of the per-order factors, Krylov basis and
time samples (memory estimate). Imported by definition_transient.py; no solver imports."""
from ...core.memory_estimate import FLOAT64_BYTES
from ...model.definition_helpers import plain_number, selected_material_data
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, Issue, feature_path
from ..circuit_feature import EXTERNAL_CIRCUIT_FEATURE
from .magnet_law import MAGNET_COERCIVITY
from .periodic import PERIODIC_FEATURE
from .superconductor import SUPERCONDUCTOR_FEATURE

_GMRES_VECTORS = 32       # harmonic_balance.GMRES_RESTART + 2 real vectors of the packed unknowns
_SAMPLE_COPIES = 4        # float64 (time_points, dofs) arrays alive in one residual: A, forces, Jacobian samples (2)
_TANGENT_VALUES = 3       # float64 per saturating rule point and sample: the symmetric dH/dB
_HARMONIC_VECTORS = 12    # complex (orders, dofs) arrays: state, trial, residual, F, rates, loads, held, Jacobian terms


def is_periodic_study(spec) -> bool:
    return getattr(spec.study, 'type', None) == PERIODIC_STEADY_STATE_STUDY


def periodic_issues(vctx, physics_spec, enabled) -> list:
    """Errors of features the harmonic balance refuses: a moving band, an external circuit (or a coil with drive
    'circuit'), an expression waveform, Jiles-Atherton hysteresis (a material setting ja_ms), a superconductor
    feature, a demagnetizing magnet (magnet_coercivity), a periodic / sector condition, thin layers, thin gaps and
    impedance boundaries (time-domain surface terms)."""
    issues = []
    for feature in enabled:
        path = feature_path(physics_spec, feature)
        if feature.type == 'moving_band':
            issues.append(Issue('error', path, 'a moving band in a periodic steady-state study (the turning rotor '
                                               'changes the operator through the period): run a time-dependent study'))
        elif feature.type == EXTERNAL_CIRCUIT_FEATURE or (feature.type == 'coil'
                                                          and feature.params.get('drive') == 'circuit'):
            issues.append(Issue('error', path, 'an external circuit in a periodic steady-state study is not '
                                               'supported: drive the coil by a current waveform or run a '
                                               'time-dependent study'))
        elif feature.type == PERIODIC_FEATURE:
            issues.append(Issue('error', path, 'a periodic / sector condition in a periodic steady-state study is not '
                                               'supported: run a time-dependent study'))
        elif feature.type in ('thin_layer', 'impedance_boundary', 'thin_gap'):
            issues.append(Issue('error', path, f'a {feature.type} in a periodic steady-state study is not supported '
                                               '(its time-domain surface terms have no harmonic-balance form here): '
                                               'run a time-dependent study, or magnetic_fields_ac for a sine drive'))
        elif feature.type == SUPERCONDUCTOR_FEATURE:
            issues.append(Issue('error', path, 'a superconductor (E-J power law) in a periodic steady-state study is '
                                               'not supported: harmonic balance treats only the B-H law as nonlinear; '
                                               'run a time-dependent study'))
        elif feature.params.get('waveform') == 'expression':
            issues.append(Issue('error', path, "an 'expression' waveform has no harmonic spectrum: a periodic "
                                               "steady-state study needs 'sine', 'sum_of_sines' or 'constant'"))
    for material, properties, _ in selected_material_data(vctx.spec):
        if properties.get('ja_ms') not in (None, 0, 0.0):
            issues.append(Issue('error', ('physics', physics_spec.name),
                                f"material '{material.name}' sets ja_ms (Jiles-Atherton hysteresis): harmonic balance "
                                'needs single-valued B-H laws; run the time-dependent study with a harmonic_analysis'))
            break
    for material, properties, _ in selected_material_data(vctx.spec):
        if properties.get(MAGNET_COERCIVITY) not in (None, 0, 0.0):
            issues.append(Issue('error', ('physics', physics_spec.name),
                                f"material '{material.name}' sets {MAGNET_COERCIVITY} (magnet with irreversible "
                                'demagnetization): its state depends on the history, which harmonic balance has no '
                                'room for; run the time-dependent study'))
            break
    return issues


def periodic_orders(spec, parameters) -> int:
    """Upper bound of the kept harmonic orders (highest_order + 1, the dc included)."""
    highest = plain_number((spec.study.settings or {}).get('highest_order', 15), parameters)
    return int(highest or 15) + 1


def periodic_time_points(spec, parameters, orders) -> int:
    """AFT samples per period (time_points, else the automatic power of two)."""
    requested = plain_number((spec.study.settings or {}).get('time_points', 0), parameters)
    if requested:
        return int(requested)
    points = 16
    while points < 4 * (orders - 1):
        points *= 2
    return points


def periodic_memory_items(context, dofs, saturating_points, factor_items) -> tuple:
    """Host items of the harmonic balance: one factor per kept order (factor_items: the items of one complex
    factor), the GMRES basis over the packed real unknowns, the time samples of one residual and Jacobian, the
    saturating tangents per sample, the harmonic vectors (uncalibrated)."""
    orders = periodic_orders(context.spec, context.parameters)
    samples = periodic_time_points(context.spec, context.parameters, orders)
    packed = 2 * orders * dofs
    items = tuple((f'{label} x {orders} harmonic orders', int(orders * value)) for label, value in factor_items)
    return items + (
        ('harmonic-balance GMRES basis (host float64)', int(_GMRES_VECTORS * FLOAT64_BYTES * packed)),
        ('harmonic-balance time samples (host float64)', int(_SAMPLE_COPIES * FLOAT64_BYTES * samples * dofs)),
        ('harmonic-balance saturating tangents per sample (host float64)',
         int(2 * _TANGENT_VALUES * FLOAT64_BYTES * samples * saturating_points)),
        ('harmonic-balance harmonic vectors (host complex128)', int(_HARMONIC_VECTORS * 16 * orders * dofs)))
