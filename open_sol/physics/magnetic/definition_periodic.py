"""Model-layer rules of magnetic_fields_transient under the periodic_steady_state study (harmonic balance,
periodic_fem.py): the refused features and the external circuit's netlist checks (validate) and the memory items of
the per-order factors, Krylov basis, time samples, circuit Schur complements or (diodes, switches, transistors) the
circuit's period, surface blocks, nonlinear magnets' cycles and hysteresis loops (memory estimate).
Imported by definition_transient.py; no solver imports (harmonic_balance, periodic_band, periodic_circuit and the
netlist parser are plain numpy)."""
import math

from ...core.circuit_netlist import parse_netlist
from ...core.model_check import reported_elsewhere
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES, INT32_BYTES, solver_item
from ...fem.diffusion import cudss_back_end
from ...model.definition_helpers import linear_host_direct_at, plain_number, selected_material_data
from ...model.schema import PERIODIC_STEADY_STATE_STUDY, Issue, feature_path
from ..circuit_feature import EXTERNAL_CIRCUIT_FEATURE, netlist_text
from .harmonic_balance import MIN_TIME_POINTS, OVERSAMPLING, base_frequency, source_fundamental
from .materials import JA_INITIAL_ARRAYS
from .periodic_band import WOODBURY_COLUMNS, WOODBURY_LIMIT
from .periodic_circuit import INTERVALS_PER_SAMPLE
from .periodic_hysteresis import HYSTERESIS_TIME_POINTS
from .superconductor import SUPERCONDUCTOR_FEATURE

_GMRES_VECTORS = 32       # harmonic_balance.GMRES_RESTART + 2 real vectors of the packed unknowns
_SAMPLE_COPIES = 4        # float64 (time_points, dofs) arrays alive in one residual: A, forces, Jacobian samples (2)
_TANGENT_VALUES = 3       # float64 per saturating rule point and sample: the symmetric dH/dB
_HARMONIC_VECTORS = 12    # complex (orders, dofs) arrays: state, trial, residual, F, rates, loads, held, Jacobian terms
_SURFACE_COPIES = 3       # complex per surface block entry and order: the blocks, the CSR S_k, its product's scatter
CIRCUIT_MATRICES = 2      # complex (n_c, n_c) per order: G + j omega_k C and the Schur complement's inverse
INTERVAL_MATRICES = 4     # float64 (2 n, 2 n) per interval of a circuit with devices: stage matrices (linear part, the
                          # present one and its LAPACK copy), the devices' Jacobians at its two stages
INTERVAL_COLUMNS = 3      # (2 n, p (2 H + 1)) copies per interval of d currents / d emf (PeriodicCircuit.tangent)
INTERVAL_HARMONICS = 13   # values per interval and packed order: synthesis, projection and its Gauss points
_SPECTRUM_COPIES = 6      # complex (2 H + 1, N, columns) arrays of PeriodicBand.cross: two-sided spectra, shifted forces
_DISPERSIVE_COPIES = 3    # complex 3 x 3 per laminated / litz element and order: block D_k, CSR D_k, CSR D_k - D_0
MAGNET_HARMONICS = 8      # complex per nonlinear-magnet point and order: phasors and recoil tangent of two iterates,
                          # B along the axis, period_minimum's temporaries
MAGNET_SAMPLE_VALUES = 2  # float64 per such point and sample beside its tangents: B along it, recoil tangent
LOOP_CYCLE_VALUES = 34    # float64 per hysteretic element component and sample: the 10 arrays of a LoopCycle, three of
                          # them alive (state, last trial, the next one), waveform and field of the Jacobian
_DISPERSIVE_NU = 2        # complex per element and order: the in-plane reluctivities nu_k


def is_periodic_study(spec) -> bool:
    return getattr(spec.study, 'type', None) == PERIODIC_STEADY_STATE_STUDY


def periodic_issues(vctx, physics_spec, enabled) -> list:
    """Errors of features the harmonic balance refuses: a dynamic or a linear moving band, an expression waveform,
    Jiles-Atherton hysteresis with the vector model or an initial magnetisation (a material setting
    ja_ms; the component model's closed loops are solved: periodic_hysteresis), a superconductor feature; of an external
    circuit (circuit_issues): sources or switch gates without a periodic steady state. Periodic / sector conditions,
    thin layers, gaps and impedance boundaries, laminated cores and litz windings (exact per harmonic; their material
    checks: definition_transient_homogenization), nonlinear magnets (magnet_coercivity: on their recoil lines), external
    circuits (linear per harmonic, with diodes, switches or transistors in time: periodic_circuit), infinite elements or
    a BEM exterior with an external field at infinity (periodic_fem header) and a moving band at
    a prescribed speed are solved (its speed's commensurability with the drives is checked at the solve:
    periodic_band)."""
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
    vector_reported = False
    for material, properties, _ in selected_material_data(vctx.spec):
        if properties.get('ja_ms') in (None, 0, 0.0):
            continue
        if not vector_reported and physics_spec.settings.get('hysteresis_model', 'component') != 'component':
            vector_reported = True
            issues.append(Issue('error', ('physics', physics_spec.name),
                                f"hysteresis_model '{physics_spec.settings['hysteresis_model']}' beside material "
                                f"'{material.name}' (ja_ms) in a periodic steady-state study: its closed loops are "
                                "those of the 'component' model; choose it, or run the time-dependent study with a "
                                'harmonic_analysis'))
        initial = [name for name in JA_INITIAL_ARRAYS if properties.get(name) not in (None, 0, 0.0)]
        if initial:
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' sets {', '.join(initial)} in a periodic steady-state "
                                'study: the steady cycle of a Jiles-Atherton material has forgotten its start state; '
                                'remove it (a magnet: a remanence or magnet_coercivity), or run the time-dependent '
                                'study'))
    return issues


def circuit_issues(vctx, path, feature) -> list:
    """Errors of an external circuit in the periodic steady state (its parse errors are its own validate's): sources and
    the waveforms of time-controlled switches without a periodic steady state (PWL, damped SIN, PULSE with ncycles, PWM
    whose modulation never repeats: harmonic_balance.source_fundamental) or, with the study's period set, whose
    frequency is no whole multiple of 1 / period; harmonics 'odd' or transmission lines beside D / S / M / Q / J
    elements (periodic_circuit has no delay). Tones of the other drives are checked with them at the solve."""
    params = feature.params if isinstance(feature.params, dict) else {}
    try:
        netlist = parse_netlist(netlist_text(params, vctx.parameters), f"external_circuit '{feature.name}'",
                                reported_elsewhere())
    except (ValueError, TypeError):
        return []
    issues = []
    settings = getattr(vctx.spec.study, 'settings', None) or {}
    if netlist.nonlinear_elements and settings.get('harmonics') == 'odd':
        names = ', '.join(element.name for element in netlist.nonlinear_elements)
        issues.append(Issue('error', path, f"{names}: harmonics 'odd' beside diodes, switches or transistors: they "
                                           'break the half-wave symmetry (dc and even orders of the current); set the '
                                           "study's harmonics 'auto' or 'all'"))
    if netlist.nonlinear_elements and netlist.lines:
        issues.append(Issue('error', path, f"{', '.join(line.name for line in netlist.lines)}: transmission lines "
                                           'beside diodes, switches or transistors '
                                           f"({', '.join(element.name for element in netlist.nonlinear_elements)}) are "
                                           'not supported in a periodic steady-state study: run a time-dependent '
                                           'study, or replace the line by its lumped L and C'))
    frequencies = []
    for element in netlist.elements:
        if element.kind not in 'VIS' or element.source is None:
            continue
        try:
            frequencies.append(source_fundamental(element.source, element.name))
        except ValueError as exc:
            issues.append(Issue('error', path, str(exc)))
    period = plain_number(settings.get('period', 0.0), vctx.parameters)
    if period and period > 0.0 and any(frequency > 0.0 for frequency in frequencies):
        try:
            base_frequency(frequencies, period)
        except ValueError as exc:
            issues.append(Issue('error', path, f'circuit sources and switch gates: {exc}'))
    return issues


def periodic_orders(spec, parameters) -> int:
    """Upper bound of the kept harmonic orders (highest_order + 1, the dc included)."""
    highest = plain_number((spec.study.settings or {}).get('highest_order', 15), parameters)
    return int(highest or 15) + 1


def periodic_time_points(spec, parameters, orders, hysteretic=False) -> int:
    """AFT samples per period (time_points, else the automatic power of two; hysteretic: beside Jiles-Atherton)."""
    requested = plain_number((spec.study.settings or {}).get('time_points', 0), parameters)
    if requested:
        return int(requested)
    points = HYSTERESIS_TIME_POINTS if hysteretic else MIN_TIME_POINTS
    while points < OVERSAMPLING * (orders - 1):
        points *= 2
    return points


def periodic_netlist(context):
    """The enabled external circuit's parsed netlist, None without one or when it does not parse."""
    for feature in context.physics_spec.features:
        if feature.enabled and feature.type == EXTERNAL_CIRCUIT_FEATURE:
            params = feature.params if isinstance(feature.params, dict) else {}
            try:
                return parse_netlist(netlist_text(params, context.parameters), f"external_circuit '{feature.name}'",
                                     reported_elsewhere())
            except (ValueError, TypeError):
                return None
    return None


def periodic_circuit_size(context) -> int:
    """MNA unknowns (Netlist.n_unknowns) of the enabled external circuit (0 without one)."""
    netlist = periodic_netlist(context)
    return 0 if netlist is None else int(netlist.n_unknowns)


def periodic_memory_items(context, dofs, saturating_points, factor_items, ports=0, circuit_size=0,
                          surface_entries=0.0, band=None, homogenized_elements=0.0, magnet_points=0,
                          hysteretic_elements=0.0, exterior_dofs=0.0) -> tuple:
    """Host items of the harmonic balance: one factor per kept order (factor_items: the items of one complex
    factor), the GMRES basis over the packed real unknowns (field + circuit), the time samples of one residual and
    Jacobian, the saturating tangents per sample, the harmonic vectors; with an external circuit (ports: its coils,
    circuit_size: its MNA unknowns) the port responses F_k^-1 C per order and its dense per-order matrices, or with
    diodes, switches or transistors the stage matrices, device Jacobians and sensitivities of its period's intervals
    (periodic_circuit; events add a few intervals, not counted); with surface
    terms (surface_entries: their edge-block entries) the per-order blocks and matrices (uncalibrated); with a
    moving band (band: (circle dofs, amplitude_count, harmonics, largest order shift, band elements)) its dense block in
    every order's factor, the Woodbury preconditioner (periodic_band: G per order, the dense I + C G up to
    WOODBURY_LIMIT, a column batch's shifted spectra) and its samples (amplitudes, the band-element fields); with
    laminated cores / litz windings (homogenized_elements: their elements) their per-order blocks, matrices and
    reluctivities (periodic_fem._bind_dispersive; uncalibrated); with nonlinear magnets (magnet_points: their rule
    points) their tangents per sample and their cycle's harmonics and samples (periodic_fem._MagnetCycle); with
    Jiles-Atherton hysteresis (hysteretic_elements) the closed loops' samples (periodic_hysteresis.LoopCycle); beside a
    BEM exterior (exterior_dofs: its trace dofs n) its dense block in every order's factor, n^2 complex values (L + U;
    a MUMPS / PARDISO LDL^T holds half) beyond the one real fill of the feature's own items (bem_exterior; cuDSS:
    periodic_cudss_items)."""
    orders = periodic_orders(context.spec, context.parameters)
    samples = periodic_time_points(context.spec, context.parameters, orders, hysteretic_elements > 0)
    netlist = periodic_netlist(context)
    with_devices = netlist is not None and bool(netlist.nonlinear_elements)
    size = dofs + (ports if with_devices else circuit_size)
    packed = 2 * orders * size
    items = tuple((f'{label} x {orders} harmonic orders', int(orders * value)) for label, value in factor_items)
    items += (
        ('harmonic-balance GMRES basis (host float64)', int(_GMRES_VECTORS * FLOAT64_BYTES * packed)),
        ('harmonic-balance time samples (host float64)', int(_SAMPLE_COPIES * FLOAT64_BYTES * samples * dofs)),
        ('harmonic-balance saturating tangents per sample (host float64)',
         int(2 * _TANGENT_VALUES * FLOAT64_BYTES * samples * saturating_points)),
        ('harmonic-balance harmonic vectors (host complex128)', int(_HARMONIC_VECTORS * COMPLEX128_BYTES * orders
                                                                    * size)))
    if circuit_size and with_devices:
        columns = 2 * orders * ports
        items += (('harmonic-balance circuit period: stage matrices, sensitivities and port responses (host)',
                   int(COMPLEX128_BYTES * orders * ports * dofs + FLOAT64_BYTES * INTERVALS_PER_SAMPLE * samples * (
                       INTERVAL_MATRICES * 4 * circuit_size ** 2 + 4 * circuit_size * (1 + circuit_size + 2 * ports)
                       + INTERVAL_COLUMNS * 2 * circuit_size * columns + INTERVAL_HARMONICS * 2 * orders))),)
    elif circuit_size:
        items += (('harmonic-balance circuit port responses and Schur complements (host complex128)',
                   int(COMPLEX128_BYTES * orders * (ports * dofs + CIRCUIT_MATRICES * circuit_size ** 2))),)
    if surface_entries:
        items += (('harmonic-balance surface blocks per order (host complex128)',
                   int(_SURFACE_COPIES * COMPLEX128_BYTES * orders * surface_entries)),)
    if homogenized_elements:
        items += (('harmonic-balance laminated core / litz blocks and reluctivities per order (host complex128)',
                   int(COMPLEX128_BYTES * orders * homogenized_elements * (9 * _DISPERSIVE_COPIES + _DISPERSIVE_NU))),)
    if magnet_points:
        items += (('harmonic-balance nonlinear magnets: tangents, lowest points and recoil lines (host)',
                   int(magnet_points * ((2 * _TANGENT_VALUES + MAGNET_SAMPLE_VALUES) * FLOAT64_BYTES * samples
                                        + MAGNET_HARMONICS * COMPLEX128_BYTES * orders))),)
    if hysteretic_elements:
        items += (('harmonic-balance hysteresis loops per sample (host float64)',
                   int(2 * LOOP_CYCLE_VALUES * FLOAT64_BYTES * samples * hysteretic_elements)),)
    if exterior_dofs and factor_items:
        share = 1.0 if linear_host_direct_at(context, size) is None else 0.5
        items += (('harmonic-balance BEM exterior block in the per-order factors (host complex128, dense)',
                   int(share * COMPLEX128_BYTES * orders * exterior_dofs ** 2)),)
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


def periodic_cudss_items(context, groups, exterior_dofs=0.0, symmetric=True) -> dict:
    """The from_items groups of one complex cuDSS factor (harmonic_direct.cudss_ldlt_estimate_items) for the harmonic
    balance, which keeps every order's factor, operator copy and buffers on the device: run and external items x the
    kept orders (transient peaks once: the orders solve in turn), plus the dense block of a BEM exterior (exterior_dofs:
    its trace dofs) in each copy and factor (symmetric: lower triangles). Unchanged on another back end."""
    if not groups['external_items']:
        return groups
    orders = periodic_orders(context.spec, context.parameters)
    scaled = dict(groups)
    for group in ('run_items', 'external_items'):
        scaled[group] = [(label, int(orders * size)) for label, size in groups[group]]
    if exterior_dofs:
        add_exterior_cudss_items(context, scaled, orders, exterior_dofs, symmetric)
    return scaled


def add_exterior_cudss_items(context, groups, orders, exterior_dofs, symmetric=True) -> None:
    """Append to the run and external items of `groups` the dense block of a BEM exterior (exterior_dofs trace dofs) in
    the operator copy and the factor of each of `orders` harmonics (symmetric: lower triangles)."""
    entries = orders * exterior_dofs ** 2 * (0.5 if symmetric else 1.0)
    value_bytes = COMPLEX128_BYTES // 2 if cudss_back_end(context.solvers) == 'cudss_mixed' else COMPLEX128_BYTES
    groups['run_items'].append((solver_item('linear', 'cuDSS CSR copies of the BEM exterior block (complex128)'),
                                int((COMPLEX128_BYTES + INT32_BYTES) * entries)))
    groups['external_items'].append((solver_item('linear', 'cuDSS factors: fill of the BEM exterior block'),
                                     int(value_bytes * entries)))
