"""Model layer of the heat features that read the model as a thermal network between its heat sources
(thermal_network.py): the FeatureTypes, their validation, results with the SPICE subcircuit, and their estimates. Used
by definition.py; imports no definition module."""
from ...core.circuit_export import REFERENCE_PIN, lumped_subckt
from ...core.constants import AZIMUTHAL_ORDER_SETTING, FREE_MESH_KINDS, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate, window_cell_count
from ...core.mirror import mirror_faces
from ...core.model_check import model_check_of
from ...core.time_estimate import kept_factor_solves
from ...fem.diffusion import fem_time_system
from ...model.definition_helpers import (EXPORT_CLASH_NOTE, dynamic_material_values, is_axisymmetric,
                                         subckt_export, subckt_name_issues)
from ...model.expressions import FIELD_COORDINATE_NAMES, TIME_NAMES, compile_expression
from ...model.schema import (OPTIMIZATION_STUDY, THERMAL_NOISE_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param,
                             feature_path, refusal_issue)
from .definition_contact_layers import follows_temperature
from .thermal_network import SourceRegion, ThermalSystem, steady_network

RESISTANCE_FEATURE = 'thermal_resistance_matrix'
NETWORK_FEATURES = (RESISTANCE_FEATURE,)
HEAT_SOURCE_FEATURE = 'heat_source'
_CONDUCTIVITIES = ('k', 'k_xx', 'k_yy', 'k_zz', 'k_xy')
_GRIDS = (TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH)
NONLINEAR_CONSEQUENCE = (
    'the resistances are those of the matrix of the last solve: conductivities and contact resistances frozen at its '
    'temperatures, radiation linearised there (4 eps sigma T^3); they hold for small changes around that state and not '
    'for the heating of the model itself')


class NetworkMarker:
    """Runtime object of a network feature: its values, the SourceRegions of the heat sources and the device measure
    per discrete system (depth x 2 per mirror plane)."""

    def __init__(self, name, values, regions, measure):
        self.name = name
        self.values = dict(values)
        self.regions = regions
        self.measure = float(measure)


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


def apply_network(ctx, solver, feature_spec, values, selection):
    """NetworkMarker with the masks of the physics' heat sources (evaluated at build; the solve is the result's)."""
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
    """Build-side twin of the validation rules for scripts: radiation and contact resistances of T."""
    if solver._s2s_sets:
        raise ValueError(f"'{name}': surface-to-surface radiation has no thermal network (its exchange between the "
                         'surfaces is not part of the matrix)')
    if solver.domain.grid_kind == TENSOR_MESH:
        contacts = any(layer.follows_temperature for layer in solver.system._contact_layers)
    else:
        contacts = any(layer['law'] is not None for layer in solver._contact_layers)
    if solver._radiation or contacts:
        model_check_of(solver.domain).refuse(f"'{name}': a thermal network needs a linear heat model, but this one "
                                             'radiates or has a contact resistance that depends on the temperature',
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


# ---- validation ----
def validate_network(vctx, physics_spec, feature_spec, values):
    """One feature of its type per physics, heat sources, a depth in planar models, a linear steady heat equation."""
    path = feature_path(physics_spec, feature_spec)
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    issues = []
    same = [feature.name for feature in physics_spec.features if feature.enabled and feature.type == feature_spec.type]
    if same and same[0] != feature_spec.name:
        issues.append(Issue('error', path, f"one {feature_spec.type} per physics: '{same[0]}' already computes it"))
    sources = [feature.name for feature in heat_sources(physics_spec)]
    if not sources:
        issues.append(Issue('error', path, 'needs at least one enabled heat source: each heat source is one port of the '
                                           'network (its Q may be 0: a region whose temperature is only read)'))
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
    nonlinear += [f"contact layer '{feature.name}'" for feature in physics_spec.features
                  if feature.enabled and feature.type == 'contact_layer'
                  and follows_temperature(feature.params, vctx.parameters)]
    if nonlinear:
        issues.append(refusal_issue(vctx.spec, path, 'a thermal network needs a linear heat model, but '
                                    f"{', '.join(nonlinear)} depend on the temperature", NONLINEAR_CONSEQUENCE))
    return issues


# ---- estimates ----
def _unknowns(settings_values, mesh, order) -> int:
    if mesh.kind in FREE_MESH_KINDS:
        return int(fem_time_system(mesh, order)[0])
    if int(getattr(mesh, 'nz', 1)) > 1:
        cells = 1
        for count in mesh.window_axis_cells:
            cells *= int(count)
        return cells
    return int(window_cell_count(mesh))


def network_memory(physics_spec, unknowns) -> MemoryEstimate:
    """Host arrays of an enabled resistance matrix: loads and solutions (n, m), float64."""
    ports = len(heat_sources(physics_spec))
    if not any(feature.enabled and feature.type == RESISTANCE_FEATURE for feature in physics_spec.features):
        return MemoryEstimate()
    return MemoryEstimate.from_items(host_items=(
        ('thermal network: loads and unit-power temperatures (host, per result)',
         2 * ports * FLOAT64_BYTES * int(unknowns)),))


def network_time(context, *, unknowns, entries, stencil_entries, dimensions, held):
    """Unit-power solves on the kept factor, one per heat source, after the run; None without a network feature."""
    physics_spec = context.physics_spec
    if not any(feature.enabled and feature.type in NETWORK_FEATURES for feature in physics_spec.features):
        return None
    return kept_factor_solves(context, unknowns, entries, stencil_entries, dimensions, held,
                              len(heat_sources(physics_spec)))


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
    'waveguide core above which the heater sits). 1 W is spread over a source with the spatial shape of its Q (a number '
    'or a function of t: uniform), and the temperature is read with the same weight (uniform: the mean), so the matrix '
    'is symmetric (reciprocity). Rise = above the held and external temperatures, whatever their values: the sources '
    'and levels of the solve do not enter. A source and its images behind mirror planes are one port, 1 W in all of '
    'them together. Point sources and boundary fluxes are no ports. ')

RESISTANCE_FEATURE_TYPE = FeatureType(
    RESISTANCE_FEATURE, 'Thermal resistance matrix', 'monitor', None, params=(_DEPTH,), result_kind='table',
    summary='Temperature rise of every heat source per watt in each of them, and a circuit file of the thermal '
            'resistances.',
    description=_PORTS_TEXT +
                'R_ij [K/W] = rise of source i per watt in source j, from one solve per source on the matrix of the '
                'last steady solve (no re-assembly; the solution is not touched). Table rows (source_i, source_j, '
                'resistance, resistance_max): resistance_max = the largest rise inside source i (cell values; elements: '
                'nodes), not symmetric. Result keys: names, resistance and resistance_max (full matrices), '
                'reciprocity_error (max |R_ij - R_ji| / max R before the symmetrisation; above 1e-3 the result is '
                'refused). SPICE subcircuit (export_file <feature>.sub, written into the run directory, '
                f'{EXPORT_CLASH_NOTE}; export_text): pins = the sources, then ref (the surroundings), 1 A = 1 W, 1 V = '
                '1 K; R_ii in series with one current-controlled source per R_ij. Linear steady heat only.',
    apply=apply_network, result=_resistance_result, validate=validate_network, grids=_GRIDS)

NETWORK_FEATURE_TYPES = (RESISTANCE_FEATURE_TYPE,)
