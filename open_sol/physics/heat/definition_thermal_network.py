"""Model layer of the heat features that read the model as a thermal network between its heat sources
(thermal_network.py): the FeatureTypes, their validation, results with the SPICE subcircuit, and their estimates. Used
by definition.py; imports no definition module."""
import hashlib
import math

import numpy as np

from ...core.circuit_export import REFERENCE_PIN, lumped_subckt
from ...core.constants import AZIMUTHAL_ORDER_SETTING, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...core.model_check import model_check_of
from ...core.time_estimate import kept_factor_solves
from ...model.definition_helpers import (EXPORT_CLASH_NOTE, conducts, dynamic_material_values, evaluates_to,
                                         is_axisymmetric, selected_material_data, subckt_export, subckt_name_issues)
from ...model.expressions import (FIELD_COORDINATE_NAMES, TIME_NAMES, ExpressionError, compile_expression,
                                  referenced_names)
from ...model.schema import (OPTIMIZATION_STUDY, THERMAL_NOISE_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param,
                             feature_path, refusal_issue)
from .definition_contact_layers import follows_temperature
from .definition_temperature_laws import temperature_law_features
from .solver_fem import PELTIER_COUPLING
from .surface_law import surface_law_coupled
from .thermal_impedance import impedance_network
from .thermal_network import SourceRegion, ThermalSystem, steady_network

RESISTANCE_FEATURE = 'thermal_resistance_matrix'
IMPEDANCE_FEATURE = 'thermal_impedance'
NETWORK_FEATURES = (RESISTANCE_FEATURE, IMPEDANCE_FEATURE)
HEAT_SOURCE_FEATURE = 'heat_source'
_CONDUCTIVITIES = ('k', 'k_xx', 'k_yy', 'k_zz', 'k_xy')
_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)
SAMPLES_PER_DECADE = 20        # of the Z(t) curves, up to CURVE_END x the slowest time constant
CURVE_END = 10.0
_SHIFTS_GUESS = 20            # frequencies of an impedance reduction (estimates): ~3 per decade of time
NONLINEAR_CONSEQUENCE = (
    'the resistances are those of the matrix of the last solve: conductivities and contact resistances frozen at its '
    'temperatures, radiation linearised there (4 eps sigma T^3); they hold for small changes around that state and not '
    'for the heating of the model itself')

PHASE_REFUSAL = "'{}': a phase change stores latent heat, which no linear network holds"
PHASE_CONSEQUENCE = 'the latent heat is left out: the curves are those of the material without a phase change'

# Couplings whose heat is proportional to T but enters as a load of the last T (lagged), not in the matrix: the solve
# loops over them, the network of the matrix would silently be that of the device without them
LAGGED_TRANSPORT = {
    PELTIER_COUPLING: ('the Peltier and Thomson heat of the electric current', 'current'),
    'fluid_heat_convection': ('the heat carried by the flow', 'flow')}   # = coupling.definitions_fluid (not imported)
FIELD_TRANSFER = 'field_transfer'   # = coupling.definitions (not imported); lagged as well: _temperature_returns


class NetworkMarker:
    """Runtime object of a network feature: its values, the SourceRegions of the heat sources and the device measure
    per discrete system (depth x 2 per mirror plane)."""

    def __init__(self, name, values, regions, measure):
        self.name = name
        self.values = dict(values)
        self.regions = regions
        self.measure = float(measure)
        self._kept = None   # (digest of the system, ReducedNetwork): results are asked for more than once

    def kept(self, thermal):
        """ReducedNetwork of the system of `thermal`, reduced again only when its matrices changed."""
        stiffness, capacity = thermal.stiffness(), thermal.capacity()
        digest = hashlib.blake2b(digest_size=16)
        for matrix in (stiffness, capacity):
            digest.update(matrix.data)
        if self._kept is None or self._kept[0] != digest.digest():
            self._kept = (digest.digest(), impedance_network(
                thermal, stiffness, capacity, self.regions, self.measure, self.values['shortest_time'],
                self.values['accuracy']))
        return self._kept[1]


# ---- apply ----
def heat_sources(physics_spec) -> list:
    """The enabled heat_source features: the ports of the network."""
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == HEAT_SOURCE_FEATURE]


def _source_shape(ctx, power_density, mask):
    """Spatial shape of a heat source: its raw Q where that is an expression of x, y, z, else uniform (1)."""
    if isinstance(power_density, str):
        names = compile_expression(power_density).names - set(ctx.parameters)
        if names & FIELD_COORDINATE_NAMES and not names & TIME_NAMES:
            return ctx.eval_field(power_density, mask=mask)
    return 1.0


def _is_planar(spec, settings) -> bool:
    """Whether the discrete system holds the device per metre of depth (1D slab: per m^2)."""
    return not spec.is_3d and not is_axisymmetric(settings if isinstance(settings, dict) else {})


def _transfers_temperature(coupling) -> bool:
    """Whether a coupling is an enabled field_transfer that makes a heat source of the T of its source physics."""
    if not coupling.enabled or coupling.type != FIELD_TRANSFER or not isinstance(coupling.params, dict):
        return False
    if coupling.params.get('source_field') != 'T' or coupling.params.get('target_slot') != 'volumetric_power':
        return False
    try:
        return 'value' in referenced_names(coupling.params.get('expression', 'value'))   # 'value' = the default
    except ExpressionError:   # reported by validate
        return False


def _temperature_returns(spec, physics_name) -> list:
    """The field_transfers that write the heat source of this physics from its own T, directly or over the T of other
    heat physics (two temperatures that exchange heat)."""
    transfers = [coupling for coupling in spec.couplings if _transfers_temperature(coupling)]
    follows, size = {physics_name}, 0   # physics whose T depends on that of this one
    while len(follows) > size:
        size = len(follows)
        follows |= {coupling.target for coupling in transfers if coupling.source in follows}
    return [coupling for coupling in transfers if coupling.target == physics_name and coupling.source in follows]


def _transport_refusals(spec, physics_name) -> list:
    """(message, consequence) per enabled coupling whose heat follows the T of this heat physics as a lagged load:
    LAGGED_TRANSPORT and _temperature_returns."""
    refusals = [(f"a thermal network leaves out the heat source that coupling '{coupling.name}' computes from the "
                 'temperature. Disable the coupling for the network without it; with it, compare two runs of different '
                 'source power', 'the values are those of the device without this coupling')
                for coupling in _temperature_returns(spec, physics_name)]
    for coupling in spec.couplings:
        if coupling.enabled and coupling.target == physics_name and coupling.type in LAGGED_TRANSPORT:
            heat, carrier = LAGGED_TRANSPORT[coupling.type]
            refusals.append((
                f"a thermal network leaves out {heat} (coupling '{coupling.name}'), which depends on the temperature. "
                f'Disable the coupling for the network without {carrier}; with it, compare two runs of different '
                'source power', f'the values are those of the device without {carrier}'))
    return refusals


def apply_network(ctx, solver, feature_spec, values, selection):
    """NetworkMarker with the masks of the physics' heat sources (evaluated at build; the solve is the result's)."""
    for message, consequence in _transport_refusals(ctx.spec, solver.name):   # a build without validation
        model_check_of(ctx.domain).refuse(f"'{feature_spec.name}': {message}", consequence)
    physics_spec = ctx.spec.physics_by_name(solver.name)
    regions = []
    for feature in heat_sources(physics_spec):
        mask = ctx.domain_mask(feature.selection)
        regions.append(SourceRegion(feature.name, mask, _source_shape(ctx, feature.params.get('Q'), mask)))
    if not regions:
        raise ValueError(f"{feature_spec.type} '{feature_spec.name}' needs an enabled heat_source")
    measure = 2.0 ** len(mirror_faces(ctx.spec))
    if _is_planar(ctx.spec, physics_spec.settings):
        if values['depth'] is None:
            raise ValueError(f"{feature_spec.type} '{feature_spec.name}': a planar model needs a depth")
        measure *= values['depth']
    return NetworkMarker(feature_spec.name, values, regions, measure)


# ---- results ----
def _refuse_nonlinear(solver, name) -> None:
    """Build-side twin of the validation rules for scripts: heat and contact resistances that follow T."""
    if solver._s2s_sets:
        raise ValueError(f"'{name}': surface-to-surface radiation has no thermal network (its exchange between the "
                         'surfaces is not part of the matrix)')
    if solver.domain.grid_kind == TENSOR_MESH:
        contacts = any(layer.follows_temperature for layer in solver.system._contact_layers)
    else:
        contacts = any(layer['law'] is not None for layer in solver._contact_layers)
    if solver.state_terms or contacts or getattr(solver, '_surface_law', None) is not None:
        model_check_of(solver.domain).refuse(f"'{name}': a thermal network needs a linear heat model, but this one "
                                             'has radiation, evaporation, an h, a current or a contact resistance '
                                             'that depends on the temperature',
                                             NONLINEAR_CONSEQUENCE)


def network_table(network) -> dict:
    """Result keys of a SteadyNetwork: rows (heated source j varies fastest: T of i per watt in j) and full matrices."""
    names = network.names
    pairs = [(i, j) for i in range(len(names)) for j in range(len(names))]
    return {'kind': 'table', 'columns': ['source_i', 'source_j', 'resistance', 'resistance_max'],
            'units': ['', '', 'K/W', 'K/W'],
            'rows': [[names[i], names[j], float(network.resistance[i, j]), float(network.largest[i, j])]
                     for i, j in pairs],
            'names': list(names), 'resistance': network.resistance.tolist(),
            'resistance_max': network.largest.tolist(), 'reciprocity_error': network.reciprocity}


def _pins_comment(name) -> str:
    return (f'{name}: thermal network of a heat model. Electrical analogue: 1 A into a pin = 1 W in that heat source, '
            f'1 V = 1 K of temperature rise above the pin {REFERENCE_PIN} (the held and convective surroundings)')


def _resistance_result(session, solver, marker, feature_spec, options):
    """SteadyNetwork of the last solve as a table with the resistor network."""
    _refuse_nonlinear(solver, marker.name)
    network = steady_network(ThermalSystem(solver), marker.regions, marker.measure)
    result = network_table(network)
    result.update(subckt_export(feature_spec.name, lambda: lumped_subckt(
        feature_spec.name, network.names, kind='node', resistance=network.resistance,
        comment=_pins_comment(feature_spec.name) + '\nsteady state only (no heat capacity)',
        model_check=model_check_of(solver.domain))))
    return result


def curve_names(names) -> dict:
    """{series name: (i, j)} of the upper triangle: Z_<source> and Z_<source i>_<source j>; ValueError when two
    coincide."""
    curves = {}
    for i, first in enumerate(names):
        for j in range(i, len(names)):
            name = f'Z_{first}' if i == j else f'Z_{first}_{names[j]}'
            if name in curves:
                raise ValueError(f'the heat source names give two curves {name!r}: rename a source')
            curves[name] = (i, j)
    return curves


def _impedance_result(session, solver, marker, feature_spec, options):
    """Z_ij(t) of the reduced model as curves, the model itself and its RC subcircuit."""
    _refuse_nonlinear(solver, marker.name)
    if solver._phase is not None:
        model_check_of(solver.domain).refuse(PHASE_REFUSAL.format(marker.name), PHASE_CONSEQUENCE)
    reduced = marker.kept(ThermalSystem(solver))
    network = reduced.network
    last = CURVE_END * float(network.time_constants.max())
    samples = math.ceil(SAMPLES_PER_DECADE * math.log10(last / reduced.shortest_time)) + 1
    times = np.geomspace(reduced.shortest_time, last, samples)
    impedance = network.impedance(times)
    series = {name: impedance[:, i, j] for name, (i, j) in curve_names(network.names).items()}
    comment = (_pins_comment(feature_spec.name) + f'\nvalid from {reduced.shortest_time:.3g} s on; relative error '
               f'of the reduced model below {reduced.error:.2g}; the steady resistances are exact')
    result = {'kind': 'xy', 'x': times, 'x_label': 't', 'x_unit': 's', 'y_label': 'Thermal impedance',
              'series': series, 'series_units': dict.fromkeys(series, 'K/W'), 'names': list(network.names),
              'resistance': network.resistance.tolist(), 'time_constants': network.time_constants.tolist(),
              'gains': network.gains.tolist(), 'reduction_error': reduced.error,
              'shortest_time': reduced.shortest_time,
              'reciprocity_error': reduced.reciprocity, 'frequency_solves': reduced.solves}
    result.update(subckt_export(feature_spec.name, lambda: network.subckt(feature_spec.name, comment)))
    return result


# ---- validation ----
def validate_network(vctx, physics_spec, feature_spec, values):
    """One feature of its type per physics, heat sources, a depth in planar models, a linear steady heat equation
    that is all in the matrix."""
    path = feature_path(physics_spec, feature_spec)
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    issues = []
    same = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == feature_spec.type]
    if same and same[0] != feature_spec.name:
        issues.append(Issue('error', path, f"one {feature_spec.type} per physics: '{same[0]}' already computes it"))
    sources = [feature.name for feature in heat_sources(physics_spec)]
    if not sources:
        issues.append(Issue('error', path, 'needs at least one enabled heat source: each heat source is one port of '
                                           'the network (its Q may be 0: a region whose temperature is only read)'))
    issues += subckt_name_issues(path, sources + [REFERENCE_PIN], 'heat source')
    if values is not None:
        if _is_planar(vctx.spec, settings) and values['depth'] is None:
            issues.append(Issue('error', path, 'a planar model needs a depth: resistances in K/W hold for a device of '
                                               'a given depth (a 1D slab: of a given area)'))
        elif values['depth'] is not None and not _is_planar(vctx.spec, settings):
            issues.append(Issue('info', path, 'the depth is not used: an axisymmetric or 3D model is the whole device'))
    if vctx.study_type == TIME_DEPENDENT_STUDY and settings.get('time_mode') == 'transient':
        issues.append(Issue('error', path, 'reads the steady heat matrix, which a transient run does not have: use a '
                                           'stationary study'))
    if vctx.study_type in (THERMAL_NOISE_STUDY, OPTIMIZATION_STUDY):
        issues.append(Issue('error', path, f'not available in a {vctx.study_type} study: use a stationary study'))
    if settings.get(AZIMUTHAL_ORDER_SETTING, 0) not in (0, 0.0):
        issues.append(Issue('error', path, 'needs azimuthal_order 0'))
    enabled = {feature.type for feature in physics_spec.features if feature.enabled}
    if 'surface_to_surface_radiation' in enabled:
        issues.append(Issue('error', path, 'surface-to-surface radiation has no thermal network: its exchange between '
                                           'the surfaces is not part of the heat matrix'))
    nonlinear = sorted({name for _, name in dynamic_material_values(vctx.spec, vctx.registry, _CONDUCTIVITIES)})
    if 'radiation' in enabled:
        nonlinear.append('radiation')
    nonlinear += [f"{feature.type} '{feature.name}'" for feature in temperature_law_features(physics_spec)]
    if surface_law_coupled(vctx.spec, physics_spec.name):
        nonlinear.append('evaporation of a coupled film')
    nonlinear += [f"contact layer '{feature.name}'" for feature in physics_spec.features
                  if feature.enabled and feature.type == 'contact_layer'
                  and follows_temperature(feature.params, vctx.parameters)]
    if nonlinear:
        issues.append(refusal_issue(vctx.spec, path, 'a thermal network needs a linear heat model, but '
                                    f"{', '.join(nonlinear)} depend on the temperature", NONLINEAR_CONSEQUENCE))
    issues += [refusal_issue(vctx.spec, path, message, consequence)
               for message, consequence in _transport_refusals(vctx.spec, physics_spec.name)]
    return issues


def _validate_impedance(vctx, physics_spec, feature_spec, values):
    """validate_network plus the heat capacity: rho and cp on every conducting material, independent of T; no phase
    change."""
    issues = validate_network(vctx, physics_spec, feature_spec, values)
    path = feature_path(physics_spec, feature_spec)
    for material, properties, _ in selected_material_data(vctx.spec):
        missing = [name for name in ('rho', 'cp')
                   if not evaluates_to(properties.get(name), vctx.parameters, lambda value: value > 0.0)]
        if missing and conducts(properties, vctx.parameters, 'k'):
            issues.append(refusal_issue(
                vctx.spec, path, f"material '{material.name}' conducts heat but has no {' and '.join(missing)}: a "
                                 'thermal impedance needs its heat capacity',
                'the parts without heat capacity follow at once and store no heat'))
    following = sorted({name for _, name in dynamic_material_values(vctx.spec, vctx.registry, ('rho', 'cp'))})
    if following:
        issues.append(refusal_issue(vctx.spec, path, f"a thermal impedance needs a constant heat capacity, but "
                                    f"{', '.join(following)} depend on the state", 'the values of the last solve are '
                                    'taken: the curves hold for small changes around that state'))
    if any(feature.enabled and feature.type == 'phase_change' for feature in physics_spec.features):
        issues.append(refusal_issue(vctx.spec, path, PHASE_REFUSAL.format(feature_spec.name), PHASE_CONSEQUENCE))
    try:
        curve_names([feature.name for feature in heat_sources(physics_spec)])
    except ValueError as error:
        issues.append(Issue('error', path, str(error)))
    return issues


# ---- estimates ----
def network_memory(physics_spec, unknowns, factor_bytes) -> MemoryEstimate:
    """Host arrays of the enabled network features: loads and solutions (n, m), an impedance's basis and factor
    (factor_bytes(): of one float64 SuperLU of K + s C)."""
    enabled = {feature.type for feature in physics_spec.features if feature.enabled}
    vectors = len(heat_sources(physics_spec)) * FLOAT64_BYTES * int(unknowns)
    items = []
    if enabled & set(NETWORK_FEATURES):
        items.append(('thermal network: loads and unit-power temperatures (host, per result)', 2 * vectors))
    if IMPEDANCE_FEATURE in enabled:
        items += [('thermal impedance: basis of the reduced model (host, per result)', 2 * _SHIFTS_GUESS * vectors),
                  ('thermal impedance: factor at one frequency (host, per result; none with a pcg solver)',
                   factor_bytes())]
    return MemoryEstimate.from_items(host_items=items)


def network_time(context, *, unknowns, entries, stencil_entries, dimensions, held):
    """Unit-power solves on the kept factor, one per heat source and network feature, after the run, and the impedance's
    factorisations and solves at its frequencies; None without a network feature."""
    enabled = {feature.type for feature in context.physics_spec.features if feature.enabled} & set(NETWORK_FEATURES)
    if not enabled:
        return None
    ports = len(heat_sources(context.physics_spec))
    shifts = _SHIFTS_GUESS if IMPEDANCE_FEATURE in enabled else 0
    return kept_factor_solves(context, unknowns, entries, stencil_entries, dimensions, held,
                              ports * (len(enabled) + shifts), 'guess' if shifts else 'exact', factorizations=shifts)


# ---- features ----
_DEPTH = Param('depth', 'float', None, label='Depth', unit='m', min=0.0, min_exclusive=True, optional=True,
               help='Out-of-plane depth of the device in a planar model (required there): the per-metre solution '
                    'divided by it gives K/W. A 1D slab: its area [m^2]. A drawing with mirror planes stands for the '
                    'whole device (x 2 per plane). Not used in axisymmetric and 3D models.',
               tip='How long the device is perpendicular to the drawing. Heat spreading beyond that depth is not '
                   'included, so a short heater on a wide chip needs a 3D model.\n\nFor a one-dimensional slab, '
                   'enter its area in square metres.')
_PORTS_TEXT = (
    'Ports = the enabled heat sources of this physics (heat_source; Q = 0 allowed: a region that is only read, e.g. a '
    'waveguide core above which the heater sits). 1 W is spread over a source with the spatial shape of its Q (a '
    'number or a function of t: uniform), and the temperature is read with the same weight (uniform: the mean), so the '
    'matrix is symmetric (reciprocity). Rise = above the held and external temperatures, whatever their values: the '
    'sources and levels of the solve do not enter. Refused: a field_transfer that brings T back into volumetric_power, '
    'also over the T of another heat physics (a loss a (T - T_ext) belongs in out_of_plane_convection, h sides / '
    'thickness = a, not in 3D). Not in the matrix, and not refused: how the heat of another kind of physics follows T '
    '(Joule heat with sigma of T). '
    'A source and its images behind mirror planes are one port, 1 W in all of them together. '
    'Point sources and boundary fluxes are no ports. A photonic circuit file reads the exported subcircuit under its '
    'key thermal_network. ')

RESISTANCE_FEATURE_TYPE = FeatureType(
    RESISTANCE_FEATURE, 'Thermal resistance matrix', 'monitor', None, params=(_DEPTH,), result_kind='table',
    summary='Temperature rise of every heat source per watt in each of them, and a circuit file of the thermal '
            'resistances.',
    description=_PORTS_TEXT +
                'R_ij [K/W] = rise of source i per watt in source j, from one solve per source on the matrix of the '
                'last steady solve (no re-assembly; the solution is not touched). Table rows (source_i, source_j, '
                'resistance, resistance_max): resistance_max = the largest rise inside source i (cell values; '
                'elements: nodes), not symmetric. Result keys: names, resistance and resistance_max (full matrices), '
                'reciprocity_error (max |R_ij - R_ji| / max R before the symmetrisation; above 1e-3 the result is '
                'refused). SPICE subcircuit (export_file <feature>.sub, written into the run directory, '
                f'{EXPORT_CLASH_NOTE}; export_text): pins = the sources, then ref (the surroundings), 1 A = 1 W, 1 V = '
                '1 K; R_ii in series with one current-controlled source per R_ij. Linear steady heat only; a Peltier '
                'or flow coupling (currents_heat_peltier, fluid_heat_convection) is refused.',
    apply=apply_network, result=_resistance_result, validate=validate_network, grids=_GRIDS)

IMPEDANCE_FEATURE_TYPE = FeatureType(
    IMPEDANCE_FEATURE, 'Thermal impedance over time', 'monitor', None,
    params=(_DEPTH,
            Param('shortest_time', 'float', 0.0, label='Shortest time', unit='s', min=0.0,
                  help='The curves and the network hold from this time on; 0 = 1e-6 of the slowest time constant. The '
                       'mesh limits it as well: heat spreads sqrt(4 D t) in the time t (D = k / (rho cp)), which '
                       'should span a few cells at the source.',
                  tip='Earliest time after switching a heater on that you care about. A smaller value needs a finer '
                      'mesh around the heaters and gives a larger circuit.\n\nZero picks a millionth of the slowest '
                      'time constant.'),
            Param('accuracy', 'float', 1e-3, label='Relative error', unit='1', min=1e-6, max=0.1,
                  help='Largest change of any Z_ij(t) at t >= shortest_time, relative to sqrt(Z_ii(t) Z_jj(t)), that a '
                       'further frequency may still make when the reduced model is accepted. A curve that is far '
                       'smaller than that scale (heat that has hardly arrived yet) has a larger error of its own.',
                  tip='How closely the small circuit follows the full heat model. Smaller values give more time '
                      'constants. The mesh usually sets the larger error.')),
    result_kind='xy',
    summary='Temperature rise of every heat source over time after switching 1 W on in each of them, and an RC circuit '
            'file of it, without time stepping.',
    description=_PORTS_TEXT +
                'Z_ij(t) [K/W] = rise of source i at the time t after 1 W is switched on in source j, from a '
                'stationary study: the heat equation K T + rho cp dT/dt is projected on a few solves at real '
                'frequencies from 1 / (slowest time constant) to beyond 1 / shortest_time, added until a further one '
                'changes no curve by more than accuracy. The modes of the projection give Z_ij(t) = sum_k g_ik g_jk (1 '
                '- exp(-t / tau_k)), passive, with the exact steady resistances. Curves: Z_<source> and Z_<source '
                'i>_<source j> against t. Further keys: names, resistance (n x n), time_constants [s], gains (n x '
                'modes, sqrt(K/W)), reduction_error (the largest change by the last frequencies; the error of the '
                'model is smaller), shortest_time, reciprocity_error, frequency_solves. SPICE subcircuit (export_file '
                f'<feature>.sub, written into the run directory, {EXPORT_CLASH_NOTE}; export_text): pins = the '
                'sources, then ref; 1 A = 1 W, 1 V = 1 K; one source: a chain of parallel R and C, several: one RC '
                'node per time constant with controlled sources. Constant rho and cp on every conducting '
                'material; latent heat, k(T), radiation, flow and a Peltier coupling are refused.',
    apply=apply_network, result=_impedance_result, validate=_validate_impedance, grids=_GRIDS)

NETWORK_FEATURE_TYPES = (RESISTANCE_FEATURE_TYPE, IMPEDANCE_FEATURE_TYPE)
