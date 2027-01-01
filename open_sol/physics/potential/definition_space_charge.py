"""Model-layer pieces of the free charge (space_charge.py) shared by the definitions of electrostatics,
electric_currents and electric_currents_transient: the space_charge table and the surface_charge_profile curve, their
texts, validation and memory items, the material parts handed to the solver. Imports no definition module and no
cupy."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, MemoryEstimate
from ...model.definition_helpers import evaluates_to, merged_materials
from ...model.expressions import ExpressionError, referenced_names
from ...model.schema import FeatureType, Issue, state_field_names
from .solver import KINDS
from .space_charge import SPACE_CHARGE_FEATURE, SURFACE_CHARGE_FEATURE

_ELEMENT_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_PERMITTIVITY_NAMES = ('eps_dc', 'eps_dc_xx', 'eps_dc_yy', 'eps_dc_zz', 'eps_dc_xy')
_FEATURES = (SPACE_CHARGE_FEATURE, SURFACE_CHARGE_FEATURE)
# electric_currents: eps_dc is allocated only for these features (its solve reads the conductivity alone)
CURRENTS_SPACE_CHARGE_SCHEMA = {name: (KINDS['electrostatics'].schema[name], _PERMITTIVITY_NAMES, _FEATURES)
                                for name in ('eps_dc_xx', 'eps_dc_yy', 'eps_dc_xy', 'eps_dc_zz')}

_MEANING = (
    'The charge is the free charge rho = div D with D = eps0 eps_dc E + P and P every polarisation the physics solves '
    '(pyroelectric, ferroelectric, dielectric relaxation): carriers piled up by conduction, trapped or injected '
    'charge, applied charge, ions; not the bound charge of the polarisation. P counts from the reference temperature '
    '/ the start of the run, so charge that had compensated it by then is not included. ')
_KIND_TEXTS = {
    'currents': 'Here the charge of the steady state: where the ratio eps_dc / sigma_dc changes, a current needs free '
                'charge to pass. Every material needs eps_dc for it (the solve itself does not read it), and the '
                'charge takes some dielectric relaxation times eps0 eps_dc / sigma_dc to build up '
                '(electric_currents_transient follows that).',
    'electrostatics': 'Without an applied charge or an electrolyte it sits on the electrodes only.',
    'transient': 'Of the latest time step.'}


def space_charge_features(kind) -> tuple:
    """The space_charge and surface_charge_profile FeatureTypes of 'currents', 'electrostatics' or 'transient'."""
    return (
        FeatureType(
            SPACE_CHARGE_FEATURE, 'Space charge', 'monitor', 'domain', min_entities=0, result_kind='table',
            summary='Lists the free electric charge inside each material, at the interfaces between materials and on '
                    'the electrodes, and its sum.',
            description=_MEANING + _KIND_TEXTS[kind] + ' Table: a row per material (charge, volume, mean density), per '
                        'interface between two materials, outer face, electrode, contact layer and shell (charge, '
                        'area, mean charge per area) and the sum; volume_charge, surface_charge, electrode_charge and '
                        'total beside it. Without a selection the whole model: the total is then 0 to rounding, '
                        'because the electrodes carry minus the charge of everything else. With selected domains: '
                        'the charge in them and on the surfaces beside them. Counted for the whole device with its '
                        'mirror images (planar 2D per metre of depth'
                        + (' x thickness' if kind == 'transient' else '') + '). Found from the same weighted balance '
                        'the solver keeps, not from derivatives of the field: a material only one element thick shows '
                        'all its charge at its surfaces. The fields space_charge (C/m^3) and surface_charge (C/m^2, in '
                        'the elements beside a surface) show the same charge. Triangle and tetrahedron meshes.',
            apply=_apply, result=_table_result, validate=_make_validate(kind), memory_estimate=_memory_estimate,
            grids=_ELEMENT_GRIDS),
        FeatureType(
            SURFACE_CHARGE_FEATURE, 'Surface charge along a boundary', 'monitor', 'boundary', result_kind='xy',
            summary='Plots the free charge per area along interfaces, electrodes or outer edges.',
            description=_MEANING + _KIND_TEXTS[kind] + ' Curve: charge per area (C/m^2) of every mesh edge of the '
                        'selected boundaries against the arc length, with the position x, y and the length of each '
                        'edge; 0 on an edge with the same material on both sides and nothing on it. Triangle meshes; '
                        'in 3D see the field surface_charge.',
            apply=_apply_boundary, result=_curve_result, validate=_make_validate(kind), grids=(TRIANGLE_MESH,)))


def hand_material_parts(ctx, physics_spec, solver, needs_feature=False) -> None:
    """set_material_parts of the solver from the build's material regions; needs_feature (electric_currents): the
    space_charge fields exist only with one of the features."""
    regions = [np.asarray(to_host(region.mask), dtype=bool).reshape(-1) for region in ctx.material_regions]
    parts = np.zeros(ctx.domain.mesh.n_elements, dtype=np.int32)
    for index, mask in enumerate(regions):
        parts[mask] = index + 1
    solver.set_material_parts(parts, {0: 'no material',
                                      **{index + 1: region.name for index, region in enumerate(ctx.material_regions)}})
    if needs_feature:
        solver.space_charge_on = _wanted(physics_spec)


def _wanted(physics_spec) -> bool:
    return any(feature.enabled and feature.type in _FEATURES for feature in physics_spec.features)


def reads_permittivity(physics_spec, electric_currents_type) -> bool:
    """Whether a physics reads eps_dc: an electric_currents one only for its space charge features."""
    return physics_spec.type != electric_currents_type or _wanted(physics_spec)


def _apply(ctx, solver, feature_spec, values, selection):
    """Bool per element of the selected domains (None: everything)."""
    if not selection.entities:
        return ()
    return (np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool).reshape(-1),)


def _table_result(session, solver, chosen, feature_spec, options):
    rows = solver.space_charge_rows(*chosen)
    sums = {kind: float(sum(row[2] for row in rows if row[1] in kinds))
            for kind, kinds in (('volume_charge', ('volume',)), ('electrode_charge', ('electrode',)),
                                ('surface_charge', ('interface', 'outer face', 'open boundary')))}
    total = float(sum(row[2] for row in rows))
    charge, volume, area = solver.space_charge_units()
    return {'kind': 'table', 'columns': ['part', 'kind', 'charge', 'volume', 'charge_density', 'area',
                                         'charge_per_area'],
            'units': ['', '', charge, volume, 'C/m^3', area, 'C/m^2'],
            'rows': [list(row) for row in rows] + [['total', 'sum', total, None, None, None, None]],
            'feature': feature_spec.name, **sums, 'total': total, 'charge_unit': charge}


def _apply_boundary(ctx, solver, feature_spec, values, selection):
    return ctx.boundary_edges(selection.entities)


def _chained(pairs) -> np.ndarray:
    """Positions of mesh edges (k, 2) in walking order: each chain from an end (a closed one from its first edge)."""
    beside = {}
    for index, pair in enumerate(pairs.tolist()):
        for node in pair:
            beside.setdefault(node, []).append(index)
    left, order = dict.fromkeys(range(len(pairs))), []
    starts = [edges[0] for edges in beside.values() if len(edges) == 1]
    while left:
        index = next((start for start in starts if start in left), None)
        if index is None:
            index = next(iter(left))
        ends = pairs[index].tolist()
        node = ends[1] if len(beside[ends[0]]) == 1 else ends[0] if len(beside[ends[1]]) == 1 else ends[1]
        while index is not None:
            order.append(index)
            del left[index]
            index = next((other for other in beside[node] if other in left), None)
            if index is not None:
                first, second = pairs[index].tolist()
                node = second if first == node else first
    return np.array(order, dtype=np.int64)


def _curve_result(session, solver, edges, feature_spec, options):
    state, mesh = solver.space_charge(), solver.domain.mesh
    edges = edges[_chained(mesh.edges[edges])]
    position = np.searchsorted(state.map.facets, edges)
    held = (position < state.map.facets.size) & (state.map.facets[np.minimum(position, state.map.facets.size - 1)]
                                                 == edges)
    density = np.zeros(edges.size)
    density[held] = state.facet_density[position[held]]
    points = mesh.points[mesh.edges[edges]]
    length, middle = np.linalg.norm(points[:, 1] - points[:, 0], axis=1), points.mean(axis=1)
    return {'kind': 'xy', 'x': (np.cumsum(length) - 0.5 * length).tolist(), 'x_label': 'Arc length', 'x_unit': 'm',
            'y_label': 'Free charge per area', 'series': {'charge_per_area': density.tolist()},
            'series_units': {'charge_per_area': 'C/m^2'}, 'feature': feature_spec.name,
            'position_x': middle[:, 0].tolist(), 'position_y': middle[:, 1].tolist(), 'length': length.tolist()}


def _names_in(value) -> frozenset:
    try:
        return frozenset(referenced_names(value))
    except ExpressionError:   # reported by validate
        return frozenset()


def _make_validate(kind):
    def validate(vctx, physics_spec, feature_spec, values) -> list:
        """electric_currents: every conducting material needs a permittivity, and none of the physics' own field."""
        if kind != 'currents':
            return []
        own = {name for name, (owner, _) in state_field_names(vctx.spec, vctx.registry).items()
               if owner == physics_spec.name}
        lagging = [material.name for material, properties, _ in merged_materials(vctx)
                   if properties is not None and material.selection
                   and any(isinstance(properties.get(name), str) and not own.isdisjoint(_names_in(properties[name]))
                           for name in _PERMITTIVITY_NAMES)]
        if lagging:
            return [Issue('error', ('feature', physics_spec.name, feature_spec.name),
                          f"{', '.join(lagging)}: eps_dc follows a field of '{physics_spec.name}' itself, which a "
                          'stationary current solve does not iterate for the space charge: use '
                          'electric_currents_transient')]
        missing = [material.name for material, properties, _ in merged_materials(vctx)
                   if properties is not None and material.selection
                   and not any(properties.get(name) is not None for name in _PERMITTIVITY_NAMES)
                   and any(evaluates_to(properties.get(name), vctx.parameters, lambda number: number != 0.0)
                           for name in ('sigma_dc', 'sigma_dc_xx', 'sigma_dc_yy', 'sigma_dc_zz'))]
        if not missing:
            return []
        return [Issue('error', ('feature', physics_spec.name, feature_spec.name),
                      f"{', '.join(missing)}: the space charge is that of D = eps0 eps_dc E, and eps_dc is not set "
                      '(the current alone does not need it): give the static relative permittivity')]
    return validate


def _memory_estimate(values, n_selected_cells, mesh_estimate) -> MemoryEstimate:
    """SpaceChargeMap per element: measure, hat integrals, gradients, rows (d + 1 each), the element density; 2D also
    the element integrals cached on the dof map (quadratic: 1 + 6 + 12 values); its build's corner pairs."""
    elements, d = int(mesh_estimate.n_elements), 3 if mesh_estimate.kind == TETRAHEDRON_MESH else 2
    corners = d + 1
    kept = 2 + corners * (d + 2) + (19 if d == 2 else 0)
    pairs = corners * d * (d + 2) + 2 * corners * corners * d
    return MemoryEstimate.from_items((), host_items=(
        ('space charge sums (host float64, kept)', kept * FLOAT64_BYTES * elements),
        ('space charge: corner pairs while building', pairs * FLOAT64_BYTES * elements)))
