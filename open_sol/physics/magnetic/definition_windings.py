"""FeatureTypes 'winding' (coils in series and in parallel paths, with the current they carry over one period;
magnetic_fields_ac and _3d, read by impedance_matrix and harmonic_losses) and 'harmonic_losses' (the losses of those
currents; magnetic_fields_ac). Physics: windings.py, harmonic_losses.py and the hooks of the 2D AC solvers."""
import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, FLOAT64_BYTES, MemoryEstimate, window_cell_count
from ...core.time_estimate import DenseFlops, HostStream, TimeEstimate, TimeItem, combine
from ...fem.magnetostatics import PLANAR_DEGREES
from ...fem.quadrature import triangle_rule
from ...model.definition_helpers import count_value, element_order, is_axisymmetric, linear_solver_cudss
from ...model.schema import FeatureType, Issue, Param, feature_path
from .ac_nonlinear import EFFECTIVE_CURVE
from .circuit import CIRCUIT_DRIVE
from .displacement import DISPLACEMENT_SETTING
from .harmonic_analysis import periodic_coefficients
from .harmonic_losses import CORE_CHUNK, EXPRESSION_SAMPLES, HIGHEST_ORDER, TIME_SAMPLES, HarmonicLosses
from .london import SUPERCONDUCTIVITY_SETTING
from .windings import PATH_SEPARATOR, Winding, connection_problems, parse_paths

WINDING_FEATURE = 'winding'
HARMONIC_LOSSES_FEATURE = 'harmonic_losses'
_DEVICES = ('coil', 'solid_conductor')   # feature types a winding may list (3D: both)
_POINTER = ('; a model that is not linear or has other sources needs magnetic_fields_transient with its '
            'periodic_steady_state setting')
SOLVES_GUESS = 6   # solved orders of one run (an uncalibrated guess below max_solves)


# ---- winding ----
_WINDING_DESCRIPTION = (
    "Several coil / conductor features connected to one winding, by name: coils in series in the order given, a "
    f"leading '-' for a coil entered at its other end (its current flows against its own positive direction), the "
    f"entry '{PATH_SEPARATOR}' between two parallel paths. A planar go and return conductor of one turn: [P1, -P1b]; a "
    'foil winding of four turns: [S1, S2, S3, S4]; two such halves in parallel: [S1, S2, |, S3, S4]. Every coil is in '
    'at most one winding; coils of no winding stay coils of their own. Algebra on the coils\' results, no solve of its '
    'own: read by impedance_matrix (the matrices, leakage and coupling of the windings; the exported circuit then has '
    'the windings as ports){read}. Parallel paths share the current as their impedances demand, circulating currents '
    'included; end connections outside the model are not.')
_CURRENT_HELP = (' The current is the winding\'s terminal current, the sum of its parallel paths, positive as the '
                 'signs of its coils say; a conductor that reaches a mirror plane counts unfolded (with its image).')


def _has(kind):
    return (('waveform', (kind,)),)


_COILS_PARAM = Param(
    'coils', 'names', (), label='Coils',
    help='Names of coil (3D: also solid_conductor) features of this physics in series; a leading - reverses one; the '
         f"entry {PATH_SEPARATOR} starts a parallel path.",
    tip='The coils that make up this winding, one after the other.\n\n'
        f'Put a minus sign before a coil whose current runs backwards, and {PATH_SEPARATOR} between two groups that '
        'are connected in parallel.')
_CURRENT_PARAMS = (
    Param('waveform', 'choice', 'none', label='Current over a period', choices=('none', 'table', 'expression'),
          choice_labels=(('none', 'Not given'), ('table', 'Table'), ('expression', 'Expression')),
          help="Periodic current for the harmonic_losses feature: 'table' (current_table), 'expression' "
               "(current_expression), 'none': the winding is open there (no terminal current). The single-frequency "
               'solve without harmonic_losses takes the coils\' own currents.',
          tip='How the current of this winding over one period is given. Only the feature Harmonic losses uses it.'),
    Param('current_table', 'table', None, label='Current table', optional=True,
          columns=(('position', '1'), ('current', 'A')), visible_if=_has('table'),
          help='Rows (position in the period 0 to 1, current [A]) joined by straight lines and closed from the last '
               'row to the first one a period later; positions must not decrease, two rows at one position are a jump. '
               'A triangle of +-10 A: [[0, -10], [0.5, 10]]. A mean value is allowed.',
          tip='The current at positions within one period, from 0 (start) to 1 (end), joined by straight lines.'),
    Param('current_expression', 'expression', 'sin(2*pi*tau)', label='Current expression', unit='A',
          variables=('tau',), visible_if=_has('expression'),
          help='Current [A] as an expression of tau, the position in the period (0 to 1), and the model parameters; '
               f'sampled at {EXPRESSION_SAMPLES} points. Give jumps as a table.',
          tip='Formula of the current over one period; tau runs from 0 to 1.'),
)


def _spectrum(values) -> tuple:
    """(complex peak phasors per order, corners) of the winding's current, (None, ()) without one."""
    kind = values.get('waveform', 'none')
    if kind == 'none':
        return None, ()
    if kind == 'table':
        rows = values.get('current_table')
        if rows is None or not len(rows):
            raise ValueError('current_table: give rows of (position in the period, current)')
        position, current = np.asarray(rows, dtype=np.float64).T
        return periodic_coefficients(position, current, HIGHEST_ORDER), position
    tau = np.arange(EXPRESSION_SAMPLES) / EXPRESSION_SAMPLES
    current = np.broadcast_to(np.asarray(values['current_expression'].evaluate({**values['_parameters'], 'tau': tau}),
                                         dtype=np.float64), tau.shape)
    if not np.isfinite(current).all():
        raise ValueError('current_expression is not finite over the whole period')
    spectrum = np.fft.rfft(current)[:HIGHEST_ORDER + 1] * (2.0 / EXPRESSION_SAMPLES)
    spectrum[0] *= 0.5
    return spectrum, ()


def _winding(name, values, parameters) -> Winding:
    spectrum, corners = _spectrum({**values, '_parameters': parameters})
    return Winding(name, parse_paths(values['coils']), spectrum, corners)


def _apply_winding(ctx, solver, feature_spec, values, selection):
    return solver.add_winding(_winding(feature_spec.name, values, ctx.parameters))


def _enabled(physics_spec, kind) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == kind]


def _paths_of(feature):
    """parse_paths of a raw winding feature, () when it cannot be read (its own validate says why)."""
    coils = feature.params.get('coils', ()) if isinstance(feature.params, dict) else ()
    try:
        return parse_paths(coils) if isinstance(coils, (list, tuple)) else ()
    except ValueError:
        return ()


def _validate_winding(vctx, physics_spec, feature_spec, values):
    """Readable coils and current; no unknown coil, none in two windings (said at the later one)."""
    path = feature_path(physics_spec, feature_spec)
    if values.get('coils') is None:
        return []
    try:
        own = Winding(feature_spec.name, parse_paths(values['coils']))
        if values.get('waveform', 'none') == 'table' or values.get('current_expression') is not None:
            _spectrum({**values, '_parameters': vctx.parameters})
    except (ValueError, TypeError, KeyError, ArithmeticError) as error:
        return [Issue('error', path, str(error))]
    names = [feature.name for kind in _DEVICES for feature in _enabled(physics_spec, kind)]
    windings = []
    for feature in _enabled(physics_spec, WINDING_FEATURE):
        if feature.name == feature_spec.name:
            break
        windings.append(Winding(feature.name, _paths_of(feature)))
    earlier, _ = connection_problems(windings, names)
    errors, _ = connection_problems([*windings, own], names)
    issues = [Issue('error', path, text) for text in errors if text not in earlier]
    if not any(_enabled(physics_spec, kind) for kind in ('impedance_matrix', HARMONIC_LOSSES_FEATURE)):
        issues.append(Issue('info', path, 'nothing reads this winding: add an impedance_matrix feature'
                            + (' or harmonic_losses' if 'waveform' in values else '')))
    return issues


def winding_feature(grids, currents) -> FeatureType:
    """'winding' (currents: with the periodic current that harmonic_losses reads)."""
    read = ' and by harmonic_losses (its current over a period)' if currents else ''
    return FeatureType(
        WINDING_FEATURE, 'Winding', 'domain_condition', None,
        params=(_COILS_PARAM, *(_CURRENT_PARAMS if currents else ())),
        summary='Connects several coils in series or in parallel to one winding, for the impedance matrix'
                + (' and the losses of a current of any shape.' if currents else '.'),
        description=_WINDING_DESCRIPTION.format(read=read) + (_CURRENT_HELP if currents else ''),
        apply=_apply_winding, validate=_validate_winding, grids=grids)


# ---- harmonic_losses ----
_HARMONIC_DESCRIPTION = (
    'Losses of periodic winding currents of any shape (converter currents, with a mean value if they have one), in a '
    'linear model. The currents of the winding features over one period 1 / frequency (setting frequency: the '
    f'repetition rate) are split into their Fourier orders up to {HIGHEST_ORDER}; each order is a time-harmonic solve, '
    'and the time averages add up. Only a few orders are solved: seen from the terminals the loss at a fixed current '
    'rises with the square of the frequency along a concave curve, which bounds every order between two solved ones; '
    'orders are added where the bounds are widest until their sum is within the tolerance (error_bound in the result). '
    'A mean current divides by resistance and needs no solve. Solved again in every pass of a coupled loop, so '
    'sigma_dc(T) works; the operator is factorised once per order. '
    'Fields: A, B, J and the coils\' own results show the fundamental; q_eddy, q_magnetic, q_core and the surface '
    'losses are the means over the period of all orders, so magnetic_heat_induction and magnetic_heat_core_loss carry '
    'them into the heat transfer. q_eddy (and the scalar eddy_loss) here also holds the resistive loss of stranded '
    'windings, which a single-frequency solve gives apart (scalar winding_loss). Core loss (core_loss features) '
    'follows the flux density B(t) of all orders along the period at every point, with the loss model of the feature '
    '(igse: the improved generalised Steinmetz equation); a mean flux does not change it, the influence of a bias on '
    'the material is not modelled. mu_dc_loss and mu_dc count as the same at every order. '
    'Coils of no winding and windings without a current carry none; conductors in no coil take part with their eddy '
    'currents. Refused: effective_curve, displacement_current, superconductivity, moving conductors, external '
    'circuits, voltage-driven conductors and every other source of the field' + _POINTER + '. '
    "Result 'table': one row per order that matters (all but 0.1 % of the loss) or was solved: order, frequency, "
    'solved (1: a solve, 0: interpolated), loss without the core_loss features and the part of every coil, thin layer '
    'and of the other lossy bodies by material (rms and mirror images included). Extras: total_loss, field_loss, '
    'core_loss, error_bound, object_totals, rms_currents, mean_currents, solved_orders. Scalars <feature>_loss (total, '
    'core loss included) and <feature>_<coil>_loss.')

_HARMONIC_PARAMS = (
    Param('tolerance', 'float', 0.01, label='Tolerance of the loss', unit='1', min=0.0, max=1.0, min_exclusive=True,
          help='Largest share of the total loss that the interpolated orders may be uncertain by (the sum of their '
               'distances to the bounds); the core loss: the change between linear and nearest-order interpolation of '
               'the flux.',
          tip='How accurately the total loss is found. A smaller value solves more harmonics.'),
    Param('max_solves', 'int', 12, label='Most harmonics solved', min=1,
          help='Upper limit of the solved orders; one that ends the search is said in the result with the bound that '
               'was reached.',
          tip='Largest number of harmonics that are solved; the others are interpolated.'),
)


def _apply_harmonics(ctx, solver, feature_spec, values, selection):
    if solver.harmonics is not None:
        raise ValueError(f"'{feature_spec.name}': this physics already has harmonic_losses '{solver.harmonics.name}'")
    solver.harmonics = HarmonicLosses(feature_spec.name, values['tolerance'], values['max_solves'])
    solver.loss_regions = material_masks(ctx)
    return solver.harmonics


def material_masks(ctx) -> tuple:
    """(name, mask) of the model's materials, later ones over earlier ones (windings.loss_objects)."""
    return tuple((region.name, region.mask) for region in ctx.material_regions)


def _harmonic_result(session, solver, harmonics, feature_spec, options):
    outcome = harmonics.outcome
    if outcome is None:
        raise ValueError(f"'{feature_spec.name}': not solved yet")
    unit = 'W' if solver.axisymmetric else 'W/m'
    rows = [[order, frequency, float(solved), loss, *parts]
            for order, frequency, solved, loss, parts in zip(outcome['orders'], outcome['frequencies'],
                                                             outcome['solved'], outcome['losses'],
                                                             outcome['object_losses'])]
    notes = []
    if outcome['open_coils']:
        notes.append(f"{', '.join(outcome['open_coils'])}: in no winding, so without current")
    keys = ('total_loss', 'field_loss', 'core_loss', 'error_bound', 'unlisted_loss', 'solved_orders', 'object_totals',
            'layer_losses', 'rms_currents', 'mean_currents', 'eddy_loss', 'magnetic_loss', 'warnings')
    return {'kind': 'table', 'columns': ['order', 'frequency', 'solved', 'loss', *outcome['names']],
            'units': ['1', 'Hz', '1', unit, *[unit] * len(outcome['names'])], 'rows': rows,
            **{key: outcome[key] for key in keys}, 'notes': notes}


_REFUSED_FEATURES = {'moving_conductor': 'a moving conductor', 'external_circuit': 'an external circuit',
                     'current_source': 'a current density source', 'external_field': 'an external field'}


def _validate_harmonics(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    twins = [feature.name for feature in _enabled(physics_spec, HARMONIC_LOSSES_FEATURE)]
    if len(twins) > 1 and twins[0] != feature_spec.name:
        issues.append(Issue('error', path, f"this physics already has harmonic_losses '{twins[0]}'"))
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if settings.get('ac_nonlinearity') == EFFECTIVE_CURVE:
        issues.append(Issue('error', path, 'the orders of a current add up in a linear model only: set ac_nonlinearity '
                                           "'none' (constant permeability) or 'small_signal'" + _POINTER))
    for name in (DISPLACEMENT_SETTING, SUPERCONDUCTIVITY_SETTING):
        if settings.get(name):
            issues.append(Issue('error', path, f'{name} is not available with harmonic_losses: the bounds that choose '
                                               'the solved orders hold for resistive and inductive conductors only'))
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _REFUSED_FEATURES:
            issues.append(Issue('error', path, f"'{feature.name}', {_REFUSED_FEATURES[feature.type]}, is not available "
                                               'with harmonic_losses, which sums the losses of the winding currents '
                                               'alone' + _POINTER))
    for coil in _enabled(physics_spec, 'coil'):
        params = coil.params if isinstance(coil.params, dict) else {}
        drive = params.get('drive', 'current')
        if drive == CIRCUIT_DRIVE or drive == 'voltage' and params.get('conductor') == 'solid':
            issues.append(Issue('error', path, f"coil '{coil.name}' has drive '{drive}': harmonic_losses drives every "
                                               "coil by the current of its winding, set drive 'current'"))
    windings = [feature for feature in _enabled(physics_spec, WINDING_FEATURE) if isinstance(feature.params, dict)]
    if not any(feature.params.get('waveform', 'none') != 'none' for feature in windings):
        issues.append(Issue('error', path, 'no winding feature gives a current over the period: add one and set its '
                                           'waveform to a table or an expression'))
    listed = {name for feature in windings for path_ in _paths_of(feature) for name, _ in path_}
    alone = [coil.name for coil in _enabled(physics_spec, 'coil') if coil.name not in listed]
    if alone:
        issues.append(Issue('info', path, f"{', '.join(alone)}: in no winding, so without current here (the coil's own "
                                          'current setting is not used)'))
    return issues


def driven_windings(physics_spec) -> int:
    """Enabled windings with a current curve (at least 1: the estimates)."""
    return max(1, sum(1 for feature in _enabled(physics_spec, WINDING_FEATURE) if isinstance(feature.params, dict)
                      and feature.params.get('waveform', 'none') != 'none'))


def _solved_orders(values) -> int:
    return min(SOLVES_GUESS, int(values.get('max_solves') or SOLVES_GUESS))


def _sizes(physics_spec, mesh) -> tuple:
    """(elements / window cells, unknowns, quadrature points per element / 1 per cell)."""
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    if mesh.kind != TRIANGLE_MESH:
        cells = window_cell_count(mesh)
        return cells, cells, 1
    order = element_order(settings)
    rule = triangle_rule(PLANAR_DEGREES[order] + int(is_axisymmetric(settings)))
    return (int(mesh.n_elements), int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0),
            int(rule.weights.size))


def potential_values(physics_spec, mesh) -> int:
    """Values of one solution of the AC types: _sizes' unknowns, 3D the Nedelec dofs."""
    if mesh.kind != TETRAHEDRON_MESH:
        return _sizes(physics_spec, mesh)[1]
    order = element_order(physics_spec.settings if isinstance(physics_spec.settings, dict) else {})
    edges = int(mesh.n_edges)
    faces = int(getattr(mesh, 'n_faces', 0)) or edges + int(mesh.n_elements) - int(mesh.n_nodes) + 1
    return edges if order == 1 else 2 * (edges + faces)


def _harmonic_memory(values, n_selected_cells, mesh, context):
    """Host arrays kept per solved order and during the sums: per element / cell (all of them counted as lossy) two loss
    forms (m, m) per order, the coil paths' potentials of every order, the core points' phasors and one chunk of
    B(t)."""
    spec = context.physics_spec
    m = driven_windings(spec)
    paths = sum(max(len(_paths_of(feature)), 1) for feature in _enabled(spec, WINDING_FEATURE)) or 1
    orders = int(values.get('max_solves') or SOLVES_GUESS) + 1   # the upper limit and order 0
    items, unknowns, rule_points = _sizes(spec, mesh)
    parts = [(f'harmonic losses: loss forms of {orders} orders (complex128, host)',
              2 * orders * m * m * COMPLEX128_BYTES * items),
             ('harmonic losses: unit potentials of the orders (complex128, host)',
              (orders * m + paths) * COMPLEX128_BYTES * unknowns)]
    if _enabled(spec, 'core_loss'):
        points = items * rule_points
        parts += [('harmonic losses: flux phasors at the core points (complex128, host)',
                   2 * orders * m * COMPLEX128_BYTES * points),
                  ('harmonic losses: B(t) of a chunk of core points (float64, host, transient)',
                   (16 + 8) * CORE_CHUNK * 2 * TIME_SAMPLES * FLOAT64_BYTES)]
    return MemoryEstimate.from_items(host_items=tuple(parts))


def harmonic_time_estimate(physics_spec, mesh, context, unknowns, nnz, static_solves):
    """The further solves of the harmonic_losses feature per pass of the physics (empty without one): SOLVES_GUESS
    orders, each a changed operator (factorised again) with one solve per coil path, and its loss forms; the core loss
    along B(t)."""
    features = _enabled(physics_spec, HARMONIC_LOSSES_FEATURE)
    if not features:
        return TimeEstimate()
    maximum = count_value((features[0].params or {}).get('max_solves'), context.parameters, SOLVES_GUESS)
    orders = _solved_orders({'max_solves': maximum})
    paths = sum(max(len(_paths_of(feature)), 1) for feature in _enabled(physics_spec, WINDING_FEATURE)) or 1
    m = driven_windings(physics_spec)
    host = {} if linear_solver_cudss(context.solvers) else {'backend': 'cpu'}
    solves = context.solver_work('linear', unknowns=unknowns, nnz=nnz, value_bytes=16, dimensions=2,
                                 solves=float(orders * paths) * static_solves, solves_kind='guess', per_step=False,
                                 factorizations=float(orders) * static_solves, factorizations_kind='guess',
                                 factorizations_per_step=False, **host)
    items, _, points = _sizes(physics_spec, mesh)
    items, points = float(items), float(points)
    # point fields (E and two B components of six basis functions) and their products, complex, per element
    point_flops = points * (3 * 8.0 * 6 * m + 3 * 8.0 * m * m)
    parts = [TimeItem('loss forms of the harmonics', 'solve', orders * static_solves, 'guess',
                      (DenseFlops(point_flops * items, host=True), HostStream(3 * points * 16.0 * 6 * m * items)))]
    if _enabled(physics_spec, 'core_loss'):
        times, modes = float(TIME_SAMPLES), 2.0 * orders * m
        parts.append(TimeItem('core loss along B(t)', 'solve', 2.0 * static_solves, 'guess',
                              (DenseFlops(points * items * times * (2 * 2 * modes + 2 * 16 * 2 + 60), host=True),
                               HostStream(points * items * times * 8.0 * 30))))
    return combine((solves, TimeEstimate(tuple(parts))))


def harmonic_loss_scalar_names(physics_spec) -> tuple:
    """<feature>_loss and <feature>_<coil>_loss of the enabled harmonic_losses feature."""
    return tuple(name for feature in _enabled(physics_spec, HARMONIC_LOSSES_FEATURE)
                 for name in (f'{feature.name}_loss', *(f'{feature.name}_{coil.name}_loss'
                                                        for coil in _enabled(physics_spec, 'coil'))))


def winding_loss_scalar_names(physics_spec, cumulative=False) -> list:
    """winding_loss (cumulative: and winding_energy, the transient types) with an enabled coil feature."""
    if not _enabled(physics_spec, 'coil'):
        return []
    return ['winding_loss', 'winding_energy'] if cumulative else ['winding_loss']


def harmonic_losses_feature(grids) -> FeatureType:
    return FeatureType(
        HARMONIC_LOSSES_FEATURE, 'Harmonic losses', 'monitor', None, result_kind='table', params=_HARMONIC_PARAMS,
        summary='Losses of currents of any periodic shape: solves a few harmonics, sums the loss of all of them per '
                'conductor and hands the heat to a coupled heat transfer.',
        description=_HARMONIC_DESCRIPTION, apply=_apply_harmonics, result=_harmonic_result,
        validate=_validate_harmonics, grids=grids, memory_estimate=_harmonic_memory, memory_estimate_context=True)
