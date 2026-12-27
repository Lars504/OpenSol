"""Model-layer rules of magnetic_fields_transient_3d under the periodic_steady_state study (harmonic balance,
periodic_fem3d.py): the refused choices (the table periodic_scope3d), the drives' common base frequency and the external
circuit's netlist (validate; definition_periodic.circuit_issues), the memory items and the run time of the per-order
factors, port responses, circuit, Krylov basis, time samples and tangents, open boundaries and core-loss windows, and
the solve method. Imported by definition_transient3d.py, which passes its own per-element constants; no solver
imports."""
import math
from typing import NamedTuple

from ...core import time_estimate as te
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES,
                                     FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES)
from ...core.solve_method import MethodStep, SolveMethod
from ...model.definition_helpers import linear_solver_cudss, numpy_calls, plain_number, selected_material_data
from ...model.schema import Issue, feature_path
from ..circuit_feature import EXTERNAL_CIRCUIT_FEATURE
from .bem_exterior import exterior_solve_text
from .core_loss import core_loss_samples
from .definition_ac3d import conductor_potential_step
from .definition_core_loss import CORE_LOSS_FEATURE, CORE_LOSS_PERIOD
from .definition_periodic import (CIRCUIT_MATRICES, INTERVAL_COLUMNS, INTERVAL_HARMONICS, INTERVAL_MATRICES,
                                  LOOP_CYCLE_VALUES, MAGNET_HARMONICS, MAGNET_SAMPLE_VALUES, circuit_issues,
                                  periodic_circuit_size, periodic_netlist, periodic_orders, periodic_time_points)
from .harmonic_balance import base_frequency, kept_orders, spectrum_orders, waveform_spectrum
from .materials import REMANENCE_3D_ARRAYS
from .periodic_circuit import INTERVALS_PER_SAMPLE
from .periodic_scope3d import PERIODIC_3D_REFUSALS

_GMRES_VECTORS = 32       # harmonic_balance.GMRES_RESTART + 2 real vectors of the packed unknowns
_SAMPLE_COPIES = 4        # float64 (time samples, curve dofs) arrays alive: A and forces, of a residual or a product
_HARMONIC_VECTORS = 12    # complex (orders, dofs) arrays: state, trial, residuals, F, rates, loads, held, product terms
_TANGENT_STATES = 2       # the accepted Newton state's tangents and the line-search trial's
_OPERATOR_COPIES = 3      # complex per stored entry while an order is factorised: its data, the free block, a copy, ...
_BORDERED_COPIES = 2      # ... beside current- or circuit-driven conductors the bordered matrix and its COO form, ...
_TIED_COPIES = 1          # ... beside a periodic condition P^T K P
_PORT_SYSTEMS = 4         # float64 (all orders' ports)^2 beside circuit devices: J, the condensed rows, inverse, work
# guesses (uncalibrated) of a saturating run; a linear one takes 1 Newton step, 1 set-up and 1 GMRES iteration exactly
NEWTON_GUESS = 7
SETUP_GUESS = 3
GMRES_GUESS = 12          # iterations per Newton step
_SAMPLE_ITEM = 'B-H laws and tangents at the time samples of the period'
_PRODUCT_ITEM = 'harmonic Jacobian products and GMRES vectors'
_PRODUCT_NUMPY_CALLS = 60
_SAMPLE_NUMPY_CALLS = 80
# closed Jiles-Atherton loops (periodic_hysteresis; guesses): marches over the period per residual, and per march, time
# sample and row the bytes and numpy calls of about four _advance passes (four parts of some 60 array operations each)
_LOOP_ITEM = 'closed hysteresis loops over the period'
_LOOP_MARCHES = 4
_LOOP_BYTES = 2e4
_LOOP_NUMPY_CALLS = 1000
_EXTERIOR_ITEM = 'BEM exterior: dense triangular solves of the residuals and products'
_EXTERIOR_FACTOR_ITEM = 'BEM exterior block in the per-order factorisations'


# ---- validation ----
def _study_base(spec, parameters, waveforms):
    """(base frequency [Hz], the drives' spectra, highest_order, settings) of the drives' `waveforms`, None when a study
    setting or a drive is no plain value here; ValueError for drives without a common base frequency."""
    if waveforms is None or any(waveform.kind == 'expression' for waveform in waveforms):
        return None
    settings = spec.study.settings if isinstance(spec.study.settings, dict) else {}
    period = plain_number(settings.get('period', 0.0), parameters)
    highest = plain_number(settings.get('highest_order', 15), parameters)
    if period is None or highest is None:
        return None
    spectra = [waveform_spectrum(waveform) for waveform in waveforms]
    base = base_frequency([frequency for _, tones in spectra for frequency, _ in tones], period)
    return base, spectra, int(highest), settings


def _study_orders(spec, parameters, waveforms, even_needed):
    """Sorted kept orders of the drives' `waveforms` (periodic_fem3d._bind_drives), None when a study setting or a drive
    is no plain value here; ValueError for drives without a common base frequency, beyond highest_order or against
    harmonics 'odd'."""
    study = _study_base(spec, parameters, waveforms)
    if study is None:
        return None
    base, spectra, highest, settings = study
    orders = {order for spectrum in spectra for order in spectrum_orders(spectrum, base)}
    return kept_orders(settings.get('harmonics', 'auto'), highest, {order for order in orders if order > 0},
                       even_needed or 0 in orders)


def periodic_issues_3d(vctx, physics_spec, settings_values, waveforms, with_materials) -> list:
    """Errors of everything PERIODIC_3D_REFUSALS names (features, feature settings, physics settings; with_materials:
    material properties too, once per model), of drives without a common period and of an external circuit whose sources
    or switch gates have no periodic steady state or that holds devices beside harmonics 'odd' (circuit_issues; its
    tones beside the other drives' are checked at the solve); warnings of core_loss windows that do not fit the period
    (_core_window_issues)."""
    def sets(properties, name) -> bool:
        return not name or properties.get(name) not in (None, 0, 0.0)

    issues = []
    features = [feature for feature in physics_spec.features if feature.enabled]
    selected = [(material, properties) for material, properties, _ in selected_material_data(vctx.spec)]
    materials = selected if with_materials else []
    for entry in PERIODIC_3D_REFUSALS:
        for feature in features:
            if feature.type not in entry.features:
                continue
            params = feature.params if isinstance(feature.params, dict) else {}
            if entry.param and entry.param[0] == 'waveform' and params.get('drive') == 'circuit':
                continue   # not read
            if not entry.param or params.get(entry.param[0]) == entry.param[1]:
                issues.append(Issue('error', feature_path(physics_spec, feature), entry.message()))
        chosen = settings_values.get(entry.setting) if entry.setting else None
        if (bool(chosen) if entry.value is None else chosen == entry.value) and (
                not entry.beside or any(sets(properties, entry.beside) for _, properties in selected)):
            issues.append(Issue('error', ('physics', physics_spec.name), entry.message()))
        issues.extend(Issue('error', ('material', material.name), entry.message(f" of material '{material.name}'"))
                      for material, properties in materials
                      if sets(properties, entry.beside) and any(sets(properties, name) for name in entry.materials))
    for feature in features:
        if feature.type == EXTERNAL_CIRCUIT_FEATURE:
            issues.extend(circuit_issues(vctx, feature_path(physics_spec, feature), feature))
    remanent = any(properties.get(name) not in (None, 0, 0.0) for _, properties in materials
                   for name in REMANENCE_3D_ARRAYS)
    try:
        _study_orders(vctx.spec, vctx.parameters, waveforms, remanent)
    except ValueError as error:
        issues.append(Issue('error', ('physics', physics_spec.name), f'periodic steady-state study: {error}'))
    else:
        issues.extend(_core_window_issues(vctx, physics_spec, features, waveforms))
    return issues


def _core_window_issues(vctx, physics_spec, features, waveforms) -> list:
    """Warnings of the core_loss features whose period is no whole number of periods of the drives (the loss is then not
    that of whole cycles), without an external circuit (its tones are not known here). The solve checks the waveform of
    each region itself (periodic_fem3d._check_core_windows), Steinmetz' single cycle included."""
    if any(feature.type == EXTERNAL_CIRCUIT_FEATURE for feature in features):
        return []
    study = _study_base(vctx.spec, vctx.parameters, waveforms)
    issues = []
    for feature in features:
        if study is None or feature.type != CORE_LOSS_FEATURE:
            continue
        window = _core_window(feature, vctx.parameters)
        cycles = 0.0 if window is None else window * study[0]
        if cycles > 0.0 and abs(cycles - round(cycles)) > 1e-6 * cycles:
            issues.append(Issue('warning', feature_path(physics_spec, feature),
                                f'the period {window:g} s of this core loss is no whole number of periods '
                                f'({1.0 / study[0]:.6g} s) of the steady state: set it to the period of the drives'))
    return issues


def _core_window(feature, parameters):
    """The period [s] of a core_loss feature, None when it is no plain number."""
    params = feature.params if isinstance(feature.params, dict) else {}
    return plain_number(params.get('period', CORE_LOSS_PERIOD), parameters)


# ---- estimates ----
def kept_order_count(context, waveforms) -> tuple:
    """(number of kept orders, time samples per period) of the study; all orders 0..highest where the drives are not
    plain values here (an upper bound)."""
    bound = periodic_orders(context.spec, context.parameters)
    samples = periodic_time_points(context.spec, context.parameters, bound, context.material_sets('ja_ms'))
    try:
        orders = _study_orders(context.spec, context.parameters, waveforms,
                               any(context.material_sets(name) for name in REMANENCE_3D_ARRAYS))
    except ValueError:   # reported by validate
        orders = None
    return (bound if orders is None else int(orders.size)), samples


def core_loss_steps(context, waveforms, counts) -> tuple:
    """(samples fed to the core-loss windows, spacing of the samples [s]) of the study (periodic_fem3d._core_losses):
    whole periods until the longest window closed; one period when the base frequency is not known here."""
    highest = periodic_orders(context.spec, context.parameters) - 1
    samples = core_loss_samples(highest, counts[1])
    windows = [window for window in (_core_window(feature, context.parameters)
                                     for feature in context.physics_spec.features
                                     if feature.enabled and feature.type == CORE_LOSS_FEATURE) if window]
    longest = max(windows, default=CORE_LOSS_PERIOD)
    try:
        study = _study_base(context.spec, context.parameters, waveforms)
    except ValueError:   # reported by validate
        study = None
    period = longest if study is None else 1.0 / study[0]
    return samples * max(1.0, math.ceil(longest / period * (1.0 - 1e-9))), period / samples


class PeriodicOpenCounts(NamedTuple):
    """What the open boundaries and the core loss add in the estimates: the trace dofs of a BEM exterior (its dense
    block), whether an external field stands beside an infinite-element layer, the core-loss elements."""
    exterior_dofs: float = 0.0
    reduced_layer: bool = False
    core_elements: float = 0.0


class PeriodicLawCounts(NamedTuple):
    """The nonlinear elements with a history in the estimates: Jiles-Atherton elements, their law points in all (one per
    element at degree 1, the rule points at degree 2) and the nonlinear magnets' rule points in all."""
    hysteretic: float = 0.0
    loop_points: float = 0.0
    magnet_points: float = 0.0


class PeriodicCircuitCounts(NamedTuple):
    """The external circuit in the estimates (periodic_circuit_counts): its field ports, MNA unknowns and whether it
    holds diodes, switches or transistors (solved in time; the harmonic unknowns are then one per port)."""
    ports: int = 0
    unknowns: int = 0
    devices: bool = False

    @property
    def rows(self) -> int:
        """Harmonic unknowns per order."""
        return self.ports if self.devices else self.unknowns


def periodic_circuit_counts(context, ports) -> PeriodicCircuitCounts:
    """Counts of the enabled external circuit with `ports` circuit-driven devices (all 0 without one, or when its
    netlist does not parse: reported by validate)."""
    netlist = periodic_netlist(context)
    if netlist is None:
        return PeriodicCircuitCounts()
    return PeriodicCircuitCounts(int(ports), periodic_circuit_size(context), bool(netlist.nonlinear_elements))


def _circuit_memory_item(circuit, orders, samples) -> tuple:
    """Item of an external circuit's own arrays (its port responses apart): per order its complex rows, or with devices
    the interval matrices, tangents and projections of its period (definition_periodic.periodic_memory_items' figures)
    and the condensed port system of all orders."""
    size, packed = circuit.unknowns, 2 * orders * circuit.ports
    if not circuit.devices:
        return (('harmonic-balance circuit rows and their inverses per order (host complex128)',
                 int(CIRCUIT_MATRICES * COMPLEX128_BYTES * orders * size ** 2)),)
    interval = (INTERVAL_MATRICES * 4 * size ** 2 + 4 * size * (1 + size + 2 * circuit.ports)
                + INTERVAL_COLUMNS * 2 * size * packed + INTERVAL_HARMONICS * 2 * orders)
    return (('harmonic-balance circuit period: stage matrices, sensitivities, port system (host float64)',
             int(FLOAT64_BYTES * (INTERVALS_PER_SAMPLE * samples * interval + _PORT_SYSTEMS * packed ** 2))),)


def periodic_memory_items_3d(counts, dofs, entries, elements, nonlinear_elements, tangent_points, local, voltage_coils,
                             analysis, bordered=0, tied=False, circuit=PeriodicCircuitCounts(),
                             laws=PeriodicLawCounts(), opened=PeriodicOpenCounts(), factor_share=1.0) -> tuple:
    """(working items, nonlinear items) of the harmonic balance on the host, beside its factors: counts
    kept_order_count, tangent_points the stored points per nonlinear element (1 at degree 1), analysis: whether a
    harmonic_analysis follows an element field, bordered: the solid conductors with a current or circuit drive, tied:
    periodic ties (their map is an item of the build), circuit: periodic_circuit_counts, laws: the elements on closed
    hysteresis loops, which store those instead of tangents, and the nonlinear magnets, which store their cycle beside
    them, opened: PeriodicOpenCounts, factor_share: the stored share of a dense block in a host factor (1 L + U, 1/2
    LDL^T, 0 on the device) (uncalibrated)."""
    orders, samples = counts
    copies = _OPERATOR_COPIES + (_BORDERED_COPIES if bordered else 0) + (_TIED_COPIES if tied else 0)
    items = (('harmonic-balance GMRES basis (host float64)',
              int(_GMRES_VECTORS * FLOAT64_BYTES * 2 * orders * (dofs + voltage_coils + circuit.rows))),
             ('harmonic-balance harmonic vectors (host complex128)',
              int(_HARMONIC_VECTORS * COMPLEX128_BYTES * orders * dofs)),
             ('harmonic-balance operator of one order while it is factorised (host complex128)',
              int(copies * COMPLEX128_CSR_ENTRY_BYTES * entries)))
    ports = voltage_coils + circuit.ports
    if ports:
        items += (('harmonic-balance port responses per order (host complex128)',
                   int(COMPLEX128_BYTES * orders * ports * dofs)),)
    if circuit.unknowns:
        items += _circuit_memory_item(circuit, orders, samples)
    if opened.exterior_dofs:   # (one unit block and one real fill: the feature's own items)
        block = opened.exterior_dofs ** 2
        items += (('harmonic-balance BEM exterior block: Cholesky factor, bordered matrix of one order (host)',
                   int((FLOAT64_BYTES + FLOAT64_CSR_ENTRY_BYTES + 2 * COMPLEX128_CSR_ENTRY_BYTES) * block)),)
        if factor_share:
            items += (('harmonic-balance BEM exterior block in the per-order factors (host complex128, dense)',
                       int(factor_share * COMPLEX128_BYTES * orders * block)),)
    if opened.reduced_layer:
        items += (("harmonic-balance lift and reduced field of the infinite-element layer (host complex128)",
                   int(2 * COMPLEX128_BYTES * orders * dofs)),)
    if opened.core_elements:   # (the windows themselves: an item of the build)
        items += (('harmonic-balance flux density of the core-loss elements (host complex128)',
                   int(2 * 3 * COMPLEX128_BYTES * orders * opened.core_elements)),)
    if analysis:
        items += (('harmonic-balance analysed element field: harmonics and time samples (host)',
                   int((2 * COMPLEX128_BYTES * orders + FLOAT64_BYTES * samples) * elements)),)
    if not nonlinear_elements:
        return items, ()
    curve_dofs = min(dofs, dofs * nonlinear_elements / max(elements, 1))
    single = max(nonlinear_elements - laws.hysteretic, 0.0)
    nonlinear_items = (
        ('harmonic-balance saturating tangents per time sample (host float64)',
         int(_TANGENT_STATES * 6 * FLOAT64_BYTES * samples * tangent_points * single)),
        ('harmonic-balance time samples of the saturating elements (host float64)',
         int(_SAMPLE_COPIES * FLOAT64_BYTES * samples * curve_dofs)),
        ('harmonic-balance reference maps of the saturating elements (host)',
         int((36 * FLOAT64_BYTES + INT64_BYTES * local) * single)))
    if laws.loop_points:
        nonlinear_items += (
            ('harmonic-balance hysteresis loops per sample and flux map (host float64)',
             int(3 * (LOOP_CYCLE_VALUES * FLOAT64_BYTES * samples + FLOAT64_CSR_ENTRY_BYTES * local)
                 * laws.loop_points)),)
    if laws.magnet_points:
        nonlinear_items += (
            ('harmonic-balance nonlinear magnets: lowest points, recoil lines and flux map (host)',
             int((MAGNET_HARMONICS * COMPLEX128_BYTES * orders + MAGNET_SAMPLE_VALUES * FLOAT64_BYTES * samples
                  + FLOAT64_CSR_ENTRY_BYTES * local) * laws.magnet_points)),)
    return items, nonlinear_items


def periodic_time_estimate_3d(context, counts, unknowns, entries, nonlinear_elements, tangent_points, local,
                              law_bytes, voltage_coils, item_bytes, conductors=0, tied=False,
                              circuit=PeriodicCircuitCounts(), laws=PeriodicLawCounts(), exterior_dofs=0.0,
                              ) -> te.TimeEstimate:
    """Run time of the harmonic balance: per set-up one complex factorisation per kept order (plus one solve per
    voltage-driven coil and circuit port), per GMRES iteration one solve per order and one Jacobian product (the
    constant matrices on every order, the saturating tangents at every time sample), per residual the B-H laws at every
    sample and the marches of the closed hysteresis loops (laws: PeriodicLawCounts). law_bytes: the solver's bytes per
    element of one law pass; item_bytes: of the post-processing of one stored sample; circuit:
    periodic_circuit_counts; exterior_dofs: the trace dofs of a BEM exterior (its dense block in every complex
    factorisation, its Cholesky factor and triangular solves per residual and product). A linear model: one step, one
    set-up. Counts of a saturating run or beside
    circuit devices are guesses. The solid conductors' potentials, the period of a circuit with devices and the
    reduction by periodic ties (tied; the unknowns and factors counted without it: an upper figure) are named, not
    priced."""
    orders, samples = counts
    saturating = nonlinear_elements > 0
    # a linear field beside circuit devices: Newton on the ports, each step solved exactly by the preconditioner
    newton, setups, krylov = ((NEWTON_GUESS, SETUP_GUESS, GMRES_GUESS) if saturating else
                              (NEWTON_GUESS if circuit.devices else 1, 1, 1))
    kind = 'guess' if saturating or circuit.devices else 'exact'
    host = {} if linear_solver_cudss(context.solvers) else {'backend': 'cpu'}
    linear = context.solver_work('linear', unknowns=unknowns, nnz=entries, value_bytes=COMPLEX128_BYTES, dimensions=3,
                                 solves=float(orders * (newton * (krylov + 1)
                                                        + setups * (voltage_coils + circuit.ports))),
                                 solves_kind=kind, per_step=False, factorizations=float(orders * setups),
                                 factorizations_kind=kind, factorizations_per_step=False, **host)
    counters = ('solvers', context.name, 'counters')
    product_bytes = (2.0 * orders * (COMPLEX128_CSR_ENTRY_BYTES + COMPLEX128_BYTES) * entries
                     + 2.0 * krylov * FLOAT64_BYTES * 2.0 * orders * unknowns
                     + samples * nonlinear_elements * tangent_points * (2.0 * 16.0 * 3 * local + 200.0))
    items = [te.TimeItem(_PRODUCT_ITEM, 'iteration', float(newton * krylov), kind,
                         (te.HostStream(product_bytes), numpy_calls(_PRODUCT_NUMPY_CALLS)),
                         counter=(*counters, 'periodic_gmres_iterations')),
             te.TimeItem('element fields of the stored samples', 'sample',
                         float(plain_number((context.spec.study.settings or {}).get('n_samples', 8),
                                            context.parameters) or 8), 'exact',
                         (te.HostStream(item_bytes), numpy_calls(250)))]
    if saturating:
        items.append(te.TimeItem(_SAMPLE_ITEM, 'sample', float(samples * (newton + 1)), 'guess',
                                 (te.HostStream((law_bytes + 700.0 * tangent_points) * nonlinear_elements),
                                  numpy_calls(_SAMPLE_NUMPY_CALLS)),
                                 counter=(*counters, 'periodic_aft_evaluations')))
    if laws.loop_points:
        items.append(te.TimeItem(_LOOP_ITEM, 'cycle', float(_LOOP_MARCHES * (newton + 1)), 'guess',
                                 (te.HostStream(3.0 * _LOOP_BYTES * samples * laws.loop_points),
                                  numpy_calls(_LOOP_NUMPY_CALLS * samples)),
                                 counter=(*counters, 'periodic_hysteresis_marches')))
    if exterior_dofs:   # (the block itself: exterior_build_time)
        items.append(te.TimeItem(_EXTERIOR_FACTOR_ITEM, 'factorisation', float(orders * setups), kind,
                                 (te.DenseFlops(4.0 * exterior_dofs ** 3 / 3.0, host='backend' in host),)))
        items.append(te.TimeItem(_EXTERIOR_ITEM, 'product', float(newton * (krylov + 1) + 1), kind,
                                 (te.DenseFlops(4.0 * orders * exterior_dofs ** 2, host=True), numpy_calls(20))))
        items.append(te.TimeItem('BEM exterior: Cholesky factor of its block', 'solve', 1.0, 'exact',
                                 (te.DenseFlops(exterior_dofs ** 3 / 3.0, host=True),)))
    not_estimated = ()
    if any(feature.enabled and feature.type == 'harmonic_analysis' for feature in context.physics_spec.features):
        not_estimated += ('harmonic tables of probes, coils, conductors and the analysed element field',)
    if conductors:
        not_estimated += ('solid-conductor terminal potentials (one more factorisation each, in the build)',)
    if circuit.devices:
        not_estimated += ("the external circuit's period solved in time (diodes, switches, transistors)",)
    if tied:
        not_estimated += ('periodic / sector reduction P^T K P per factorisation and the P^T / P maps per product',)
    return te.combine((te.TimeEstimate(tuple(items), not_estimated=not_estimated), linear))


# ---- solve method ----
def periodic_method_3d(context, back_end, counts, dofs, voltage_coils, saturating, labels, conductors=0, bordered=0,
                       tied=False, circuit=PeriodicCircuitCounts(), laws=PeriodicLawCounts(),
                       opened=PeriodicOpenCounts()) -> SolveMethod:
    """SolveMethod of the harmonic balance: the constant matrices, the solid conductors' potentials, the per-order
    factors (which dominate memory and time), the Newton-Krylov loop, the fields of the stored samples. labels: the
    memory labels per step ('assembled', 'conductors', 'factor', 'solve', 'working', 'nonlinear', 'fields');
    conductors: the solid conductors, bordered, tied, circuit, laws, opened: as periodic_memory_items_3d."""
    from ...solvers.solve_steps import direct_solve_steps
    orders, samples = counts
    coils = ((f' plus {voltage_coils} coil current(s)' if voltage_coils else '')
             + (f' plus {bordered} voltage(s) of the solid conductors with a set or circuit current' if bordered
                else '')
             + (f' plus {circuit.rows} ' + ('port voltages' if circuit.devices else 'unknowns')
                + ' of the external circuit' if circuit.unknowns else '')
             + (' (values on tied periodic faces are solved once)' if tied else ''))
    applied = r' - \sigma \sum_{c} V_{c} \nabla \phi_{0, c}' if conductors else ''
    assemble = MethodStep(
        'assemble', 'Build the edge-element matrices (finite elements)',
        f'The unknowns are {orders} harmonics of the vector potential, each on the {int(dofs):,} mesh edges'
        + (' (and faces)' if context.physics_spec.settings.get('discretization', 'quadratic') == 'quadratic' else '')
        + f'{coils}. The build assembles the curl matrix, the small gauge mass and the conductivity mass once.',
        terms=('galerkin_elements',), creates=tuple(labels['assembled']))
    factorise, solved = direct_solve_steps(
        'linear', back_end, symmetric=True,
        factorised=(f'once per harmonic ({orders} factors), again when the iterations slow down' if saturating else
                    f'once per harmonic ({orders} factors)'),
        solution='One solve per harmonic turns a residual into a correction of that harmonic'
                 + (' (exact but for the coupling of the harmonics by saturation).' if saturating else
                    ' (exact: linear materials do not couple the harmonics).'),
        factor=tuple(labels['factor']), solve=tuple(labels['solve']))
    newton = MethodStep(
        'harmonic_balance', 'Balance all harmonics of the period together (Newton-Krylov)',
        (f'The B-H curves are evaluated at {samples} times of the period and transformed back to harmonics; Newton '
         'steps repeat until every harmonic of the field equation balances, each step solved iteratively (GMRES) with '
         'the factors of the mean-tangent matrices.' if saturating else
         'All materials are linear, but the external circuit couples the harmonics: Newton steps repeat until they '
         'balance.' if circuit.devices else
         'All materials are linear: the harmonics decouple and one step solves them all.')
        + (' The field of the hysteretic elements is the closed loop their whole flux-density waveform settles on.'
           if laws.loop_points else '')
        + (' Nonlinear magnets stay on the recoil line through the lowest point of their cycle.'
           if laws.magnet_points else '')
        + ('' if not circuit.unknowns else
           ' The external circuit is solved in time over one period in every step (its diodes, switches or transistors '
           'make its voltages jump) and exchanges the harmonics of its port currents with the field.' if circuit.devices
           else ' The equations of the external circuit are solved with the field, harmonic by harmonic.')
        + ' The factors, one per harmonic, take most of the memory and time.',
        terms=('newton_krylov', 'gmres'), creates=tuple(labels['working']) + tuple(labels['nonlinear']),
        work=((_PRODUCT_ITEM,) + ((_SAMPLE_ITEM,) if saturating else ()) + ((_LOOP_ITEM,) if laws.loop_points else ())
              + ((_EXTERIOR_ITEM,) if opened.exterior_dofs else ())),
        equation=(r'\mathbf{F}_{k}\left( \mathbf{a} \right) + \left( \mathbf{K} + j k \omega_{0} \mathbf{M} \right) '
                  r'\mathbf{a}_{k}' + (r' + \sum_{c} V_{c, k} \mathbf{c}_{c}' if conductors else '')
                  + r' = \mathbf{f}_{k}'
                  + (r' \\ I_{c, k} = G_{c} V_{c, k} + j k \omega_{0} \mathbf{c}_{c} \cdot \mathbf{a}_{k}'
                     if conductors else '')),
        symbols=((r'\mathbf{a}_{k}', 'harmonic k of the edge values of A (complex; k = 0: the mean)'),
                 (r'\mathbf{F}_{k}', 'harmonic k of the magnetic force of the saturating elements'),
                 (r'\mathbf{K}', 'curl matrix of the linear elements with the small gauge mass'),
                 (r'\mathbf{M}', 'conductivity mass (eddy currents)'),
                 (r'\omega_{0}', '2 pi / period'),
                 (r'\mathbf{f}_{k}', 'harmonic k of the coil, applied-field and magnet sources'))
        + ((('V_{c, k}', 'harmonic k of the terminal voltage of solid conductor c (an unknown when its current is '
                         'set)'),
            (r'\mathbf{c}_{c}', "coupling of that voltage to the edges: the conductor's current per volt"),
            ('I_{c, k}', 'harmonic k of its net current'),
            ('G_{c}', 'its DC conductance')) if conductors else ()))
    fields = MethodStep(
        'fields', 'Write the fields of the stored samples',
        'The harmonics are summed at each stored time of the period; losses and energies are averaged over the period '
        'from the harmonics.'
        + (' The core loss takes the flux density of whole periods, summed from its harmonics, as the time-dependent '
           'study takes its steps.' if opened.core_elements else ''),
        creates=tuple(labels['fields']), work=('element fields of the stored samples',))
    potentials = (conductor_potential_step(conductors, back_end, labels['conductors']),) if conductors else ()
    return SolveMethod(
        (assemble, *potentials, factorise, solved, newton, fields),
        set_up=('The build assembles the edge-element matrices once; the factorisations follow at the solve.'
                + exterior_solve_text(context.physics_spec)
                + (' The block is the same for every harmonic.' if opened.exterior_dofs else '')),
        equation=(r'\mathbf{A}\left( t \right) &= \mathbf{A}_{0} + \mathrm{Re} \sum_{k > 0} \mathbf{A}_{k} e^{j k '
                  r'\omega_{0} t} \\ \nabla \times \mathbf{H}\left( \nabla \times \mathbf{A} \right) + \sigma '
                  r'\frac{\partial \mathbf{A}}{\partial t} &= \mathbf{J}_{c}' + applied),
        symbols=((r'\mathbf{A}_{k}', 'harmonic k of the magnetic vector potential'),
                 (r'\sigma', 'electrical conductivity'),
                 (r'\mathbf{J}_{c}', 'current density of the stranded coils'))
        + ((('V_{c}', 'terminal voltage of solid conductor c'),
            (r'\phi_{0, c}', 'its terminal potential (1 on its plus face, 0 on its minus face)'))
           if conductors else ()))
