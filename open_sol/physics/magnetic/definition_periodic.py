"""Model-layer rules of magnetic_fields_transient under the periodic_steady_state study (harmonic balance,
periodic_fem.py): the refused features and the external circuit's netlist checks (validate) and the memory items of
the per-order factors, Krylov basis, time samples, circuit Schur complements, surface blocks and nonlinear magnets'
cycles (memory estimate).
Imported by definition_transient.py; no solver imports (harmonic_balance, periodic_band and the netlist parser are plain
numpy)."""
import math

from ...core.circuit_netlist import ELEMENT_KINDS, parse_netlist
from ...core.model_check import reported_elsewhere
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES
from ...model.definition_helpers import plain_number, selected_material_data
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, Issue, feature_path
from ..circuit_feature import EXTERNAL_CIRCUIT_FEATURE
from .harmonic_balance import base_frequency, source_fundamental
from .periodic_band import WOODBURY_COLUMNS, WOODBURY_LIMIT
from .superconductor import SUPERCONDUCTOR_FEATURE

_GMRES_VECTORS = 32       # harmonic_balance.GMRES_RESTART + 2 real vectors of the packed unknowns
_SAMPLE_COPIES = 4        # float64 (time_points, dofs) arrays alive in one residual: A, forces, Jacobian samples (2)
_TANGENT_VALUES = 3       # float64 per saturating rule point and sample: the symmetric dH/dB
_HARMONIC_VECTORS = 12    # complex (orders, dofs) arrays: state, trial, residual, F, rates, loads, held, Jacobian terms
_SURFACE_COPIES = 3       # complex per surface block entry and order: the blocks, the CSR S_k, its product's scatter
_CIRCUIT_MATRICES = 2     # complex (n_c, n_c) per order: G + j omega_k C and the Schur complement's inverse
_SPECTRUM_COPIES = 6      # complex (2 H + 1, N, columns) arrays of PeriodicBand.cross: two-sided spectra, shifted forces
_DISPERSIVE_COPIES = 3    # complex 3 x 3 per laminated / litz element and order: block D_k, CSR D_k, CSR D_k - D_0
_MAGNET_HARMONICS = 8     # complex per nonlinear-magnet point and order: phasors and recoil tangent of two iterates,
                          # B along the axis, period_minimum's temporaries
_MAGNET_SAMPLES = 2       # float64 per such point and sample beside its tangents: B along it, recoil tangent
_DISPERSIVE_NU = 2        # complex per element and order: the in-plane reluctivities nu_k


def is_periodic_study(spec) -> bool:
    return getattr(spec.study, 'type', None) == PERIODIC_STEADY_STATE_STUDY


def periodic_issues(vctx, physics_spec, enabled) -> list:
    """Errors of features the harmonic balance refuses: a dynamic or a linear moving band, an expression waveform,
    Jiles-Atherton hysteresis (a material setting ja_ms), a superconductor feature; of an external circuit
    (circuit_issues): nonlinear elements and sources without a periodic steady state. Periodic / sector conditions,
    thin layers, gaps and impedance boundaries, laminated cores and litz windings (exact per harmonic; their material
    checks: definition_transient_homogenization), nonlinear magnets (magnet_coercivity: on their recoil lines), linear
    external circuits and a moving band at a prescribed speed are solved (its speed's commensurability with the drives
    is checked at the solve: periodic_band)."""
    issues = []
    for feature in enabled:
        path = feature_path(physics_spec, feature)
        if feature.type == 'moving_band':
            if feature.params.get('motion') == 'dynamic':
                issues.append(Issue('error', path, "a moving band with motion 'dynamic' in a periodic steady-state "
                                                   'study: its speed follows the torque (no periodic drive); prescribe '
                                                   'the steady speed (motion prescribed) or run a time-dependent '
                                                   'study'))
        elif feature.type == 'linear_moving_band':
            issues.append(Issue('error', path, 'a linear_moving_band in a periodic steady-state study is not '
                                               'supported: run a time-dependent study'))
        elif feature.type == EXTERNAL_CIRCUIT_FEATURE:
            issues.extend(circuit_issues(vctx, path, feature))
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
    return issues


def circuit_issues(vctx, path, feature) -> list:
    """Errors of an external circuit in the periodic steady state (its parse errors are its own validate's): D / S /
    M / Q elements (the harmonic balance closes linear netlists only), sources without a periodic steady state (PWL,
    damped SIN, PULSE with ncycles, PWM whose modulation never repeats: harmonic_balance.source_fundamental) and,
    with the study's period set, source frequencies that are no whole multiple of 1 / period."""
    params = feature.params if isinstance(feature.params, dict) else {}
    try:
        netlist = parse_netlist(params.get('netlist'), f"external_circuit '{feature.name}'", reported_elsewhere())
    except (ValueError, TypeError):
        return []
    issues = []
    nonlinear = netlist.nonlinear_elements
    if nonlinear:
        names = ', '.join(f'{element.name} ({ELEMENT_KINDS[element.kind]})' for element in nonlinear)
        issues.append(Issue('error', path, f'{names}: the periodic steady-state study (harmonic balance) closes linear '
                                           'netlists only (R L C K V I E F G H X; a diode, switch or transistor '
                                           'would need its own frequency-time transform): run a time-dependent '
                                           'study'))
    frequencies = []
    for element in netlist.elements:
        if element.kind not in 'VI' or element.source is None:
            continue
        try:
            frequencies.append(source_fundamental(element.source, element.name))
        except ValueError as exc:
            issues.append(Issue('error', path, str(exc)))
    period = plain_number(((getattr(vctx.spec.study, 'settings', None) or {}).get('period', 0.0)), vctx.parameters)
    if period and period > 0.0 and any(frequency > 0.0 for frequency in frequencies):
        try:
            base_frequency(frequencies, period)
        except ValueError as exc:
            issues.append(Issue('error', path, f'circuit sources: {exc}'))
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


def periodic_circuit_size(context) -> int:
    """MNA unknowns (nodes + branch currents) of the enabled external circuit's netlist (0 without one or when it does
    not parse)."""
    for feature in context.physics_spec.features:
        if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE:
            params = feature.params if isinstance(feature.params, dict) else {}
            try:
                return int(parse_netlist(params.get('netlist'), f"external_circuit '{feature.name}'",
                                         reported_elsewhere()).n_unknowns)
            except (ValueError, TypeError):
                return 0
    return 0


def periodic_memory_items(context, dofs, saturating_points, factor_items, ports=0, circuit_size=0,
                          surface_entries=0.0, band=None, homogenized_elements=0.0, magnet_points=0) -> tuple:
    """Host items of the harmonic balance: one factor per kept order (factor_items: the items of one complex
    factor), the GMRES basis over the packed real unknowns (field + circuit), the time samples of one residual and
    Jacobian, the saturating tangents per sample, the harmonic vectors; with an external circuit (ports: its coils,
    circuit_size: its MNA unknowns) the port responses F_k^-1 C per order and its dense per-order matrices; with
    surface terms (surface_entries: their edge-block entries) the per-order blocks and matrices (uncalibrated); with a
    moving band (band: (circle dofs, amplitude_count, harmonics, largest order shift, band elements)) its dense block in
    every order's factor, the Woodbury preconditioner (periodic_band: G per order, the dense I + C G up to
    WOODBURY_LIMIT, a column batch's shifted spectra) and its samples (amplitudes, the band-element fields); with
    laminated cores / litz windings (homogenized_elements: their elements) their per-order blocks, matrices and
    reluctivities (periodic_fem._bind_dispersive; uncalibrated); with nonlinear magnets (magnet_points: their rule
    points) their tangents per sample and their cycle's harmonics and samples (periodic_fem._MagnetCycle)."""
    orders = periodic_orders(context.spec, context.parameters)
    samples = periodic_time_points(context.spec, context.parameters, orders)
    size = dofs + circuit_size
    packed = 2 * orders * size
    items = tuple((f'{label} x {orders} harmonic orders', int(orders * value)) for label, value in factor_items)
    items += (
        ('harmonic-balance GMRES basis (host float64)', int(_GMRES_VECTORS * FLOAT64_BYTES * packed)),
        ('harmonic-balance time samples (host float64)', int(_SAMPLE_COPIES * FLOAT64_BYTES * samples * dofs)),
        ('harmonic-balance saturating tangents per sample (host float64)',
         int(2 * _TANGENT_VALUES * FLOAT64_BYTES * samples * saturating_points)),
        ('harmonic-balance harmonic vectors (host complex128)', int(_HARMONIC_VECTORS * COMPLEX128_BYTES * orders
                                                                    * size)))
    if circuit_size:
        items += (('harmonic-balance circuit port responses and Schur complements (host complex128)',
                   int(COMPLEX128_BYTES * orders * (ports * dofs + _CIRCUIT_MATRICES * circuit_size ** 2))),)
    if surface_entries:
        items += (('harmonic-balance surface blocks per order (host complex128)',
                   int(_SURFACE_COPIES * COMPLEX128_BYTES * orders * surface_entries)),)
    if homogenized_elements:
        items += (('harmonic-balance laminated core / litz blocks and reluctivities per order (host complex128)',
                   int(COMPLEX128_BYTES * orders * homogenized_elements * (9 * _DISPERSIVE_COPIES + _DISPERSIVE_NU))),)
    if magnet_points:
        items += (('harmonic-balance nonlinear magnets: tangents, lowest points and recoil lines (host)',
                   int(magnet_points * ((2 * _TANGENT_VALUES + _MAGNET_SAMPLES) * FLOAT64_BYTES * samples
                                        + _MAGNET_HARMONICS * COMPLEX128_BYTES * orders))),)
    if band is not None:
        circle, amplitudes, harmonics, shift, band_elements = (float(value) for value in band)
        highest = orders - 1
        packed = amplitudes * (2 * orders - 1)
        items += (('harmonic-balance moving-band block in the per-order factors (host complex128, dense, lower bound)',
                   int(COMPLEX128_BYTES * orders * circle ** 2)),)
        if shift and packed <= WOODBURY_LIMIT:
            items += (('harmonic-balance moving-band Woodbury preconditioner: I + C G, G per order, a column batch '
                       '(host)', int(FLOAT64_BYTES * packed ** 2 + COMPLEX128_BYTES * orders * amplitudes ** 2
                                     + COMPLEX128_BYTES * WOODBURY_COLUMNS
                                     * (2 * orders * amplitudes + _SPECTRUM_COPIES * (2 * highest + 1) * harmonics))),)
        band_samples = max(samples, 1 << int(math.ceil(math.log2(3 * highest + shift + 1))))
        items += (('harmonic-balance moving-band samples: amplitudes, band-element fields (host float64)',
                   int(FLOAT64_BYTES * band_samples * (amplitudes + 4 * band_elements))),)
    return items
