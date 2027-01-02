"""Model-layer definition of the prescribed currents of electric_currents_ac and electric_currents_transient: the
boundary feature 'current_density' of both types (electric_currents' feature of that name: same sign, unit and
selection rules; here an amplitude and phase, or a value scaled by a waveform) and the domain feature 'current_source'
of the AC type (the transient's is definition_transient's own); shared validation, results, scalar names, memory items
and texts. The solver side is boundary_currents.CurrentSourceHost (add_current_density / add_current_source /
set_source_value). Imports no cupy at module level."""
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, INT64_BYTES, MemoryEstimate
from ...model.definition_helpers import is_axisymmetric
from ...model.definition_infinite import INFINITE_ELEMENTS_FEATURE
from ...model.geometry import expand_entities
from ...model.schema import SURFACE_KINDS, FeatureType, Issue, Param, feature_path
from .definition_contact_layers import CONTACT_LAYER_FEATURE, facet_guess
from .fields_ac import SOURCE_RESULT_KEYS, SOURCE_RESULT_UNITS
from .fields_transient import TRANSIENT_SOURCE_KEYS

CURRENT_DENSITY_FEATURE = 'current_density'
CURRENT_SOURCE_FEATURE = 'current_source'
GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
KINDS = ('ac', 'transient')
# description sentences of the boundary features that take FeatureType.surface_kinds (electrodes, boundary charges and
# currents of all potential types)
SURFACE_TEXT = (
    ' An electrode on part of a face (wall, edge): on triangles select a line object lying on it, on tetrahedra a sheet '
    'object (rectangle or polygon) in it; the mesh gets nodes on its ends, the rest of the face keeps its own condition '
    '(insulated without one). Inside the domain such a line or sheet is an electrode or a charge of zero thickness with '
    'both sides counted. At the ends of an electrode part the field is singular (as 1 / sqrt(distance)): its peak grows '
    'with every refinement and means nothing, while charge, current, capacitance and resistance converge; refine the '
    'mesh on the line (or sheet) and at its ends.')
SURFACE_SUMMARY = ' For a part of an edge draw a line (3D: a sheet) on it.'
# a current density on a mirror plane another physics makes (definition_helpers.mirror_face_issues)
MIRROR_SOURCE_CONSEQUENCE = (
    'the unfolded model then holds a sheet current source in the plane that feeds both sides (its current and power x '
    '2 per plane count both), not a current entering through an outer boundary')


# ---- application ----
def _outlines(ctx, objects):
    """Mesh edges (triangles) / faces (tetrahedra) of the objects' outlines / interfaces; () for none."""
    if not objects:
        return ()
    return ctx.boundary_faces(objects) if ctx.domain.grid_kind == TETRAHEDRON_MESH else ctx.boundary_edges(objects)


def _follow(ctx, solver, feature_spec, values, source, *phase):
    """The density follows a reused sweep build (right-hand side only; the phase is fixed at the build)."""
    ctx.follow_parameters(feature_spec.params, values, ('current_density',),
                          lambda value: solver.set_source_value(source, value, *phase), solver,
                          f"feature '{feature_spec.name}'")
    return source


def apply_current_density(ctx, solver, feature_spec, values, selection, *, phase=None, waveform=None):
    """solver.add_current_density on the outer faces and the object outlines of the selection, with the AC phase [deg]
    or the transient waveform text."""
    source = solver.add_current_density(feature_spec.name, solver.outer_facets(selection.outer_faces),
                                        values['current_density'], waveform if phase is None else phase,
                                        outlines=_outlines(ctx, selection.objects))
    return _follow(ctx, solver, feature_spec, values, source, *(() if phase is None else (phase,)))


def _apply_ac_density(ctx, solver, feature_spec, values, selection):
    return apply_current_density(ctx, solver, feature_spec, values, selection, phase=values['phase'])


def _apply_ac_source(ctx, solver, feature_spec, values, selection):
    source = solver.add_current_source(feature_spec.name, ctx.domain_mask(selection.entities),
                                       values['current_density'], values['phase'])
    return _follow(ctx, solver, feature_spec, values, source, values['phase'])


def _ac_result(session, solver, source, feature_spec, options):
    """One table row [feature, SOURCE_RESULT_KEYS...] of the latest solve (whole device)."""
    result = solver.source_results(source)
    return {'kind': 'table', 'columns': ['feature', *SOURCE_RESULT_KEYS], 'units': ['', *SOURCE_RESULT_UNITS],
            'rows': [[source.name, *(result[key] for key in SOURCE_RESULT_KEYS)]], **result}


# ---- validation (CPU only) ----
def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


_SHARED_WHY = {
    'ground': 'an equipotential takes the prescribed current straight up: select another boundary',
    'terminal': "an equipotential takes the prescribed current straight up: use the terminal's current drive, or "
                'select another boundary',
    CONTACT_LAYER_FEATURE: 'the current would enter one side of the film only: put it on a boundary off the film',
    CURRENT_DENSITY_FEATURE: 'one prescribed value per boundary: separate the selections',
}


def current_drive_issues(vctx, physics_spec, feature_spec, values) -> list:
    """validate hook of current_density (and the AC current_source): errors for a current density sharing a face /
    object with a ground, terminal, contact layer or another current density (reported at the later one), on the axis
    r = 0 alone; for either sharing objects with the infinite-element layer, or in a planar 2D model whose layer
    reaches infinity (pole_distance 0: a net line current has no solution). The solver refuses the same per mesh
    facet (boundary_currents)."""
    path = feature_path(physics_spec, feature_spec)
    entities = _entities(vctx.spec, feature_spec.selection)
    boundary = feature_spec.type == CURRENT_DENSITY_FEATURE
    physics_type = vctx.registry.physics_type(physics_spec.type)
    settings = vctx.values(physics_type.settings, physics_spec.settings) or {}
    axisymmetric = is_axisymmetric(settings)
    issues, earlier = [], True
    for feature in physics_spec.features:
        if feature is feature_spec:
            earlier = False
            continue
        if not feature.enabled:
            continue
        if feature.type == INFINITE_ELEMENTS_FEATURE:
            layer_objects = _entities(vctx.spec, feature.selection)
            shared = ['all'] if 'all' in entities else sorted(entities & layer_objects)
            if shared:
                issues.append(Issue('error', path, f"shares {', '.join(shared)} with infinite_elements "
                                                   f"'{feature.name}', which is source-free open space: keep the "
                                                   'source inside the layer'))
            layer = vctx.values(physics_type.feature_type(feature.type).params, feature.params) or {}
            if vctx.spec.dimensions == 2 and not axisymmetric and not float(layer.get('pole_distance') or 0.0) > 0.0:
                issues.append(Issue('error', path, 'a planar 2D layer with the outer surface at infinity '
                                                   f"('{feature.name}', pole_distance 0): a net line current has no "
                                                   'solution (its potential grows like ln r); set pole_distance >= the '
                                                   'layer thickness (a grounded ring at a finite distance)'))
        elif boundary and feature.type in _SHARED_WHY and (feature.type != CURRENT_DENSITY_FEATURE or earlier):
            shared = sorted(entities & _entities(vctx.spec, feature.selection))
            if shared:
                issues.append(Issue('error', path, f"shares {', '.join(shared)} with {feature.type} '{feature.name}': "
                                                   f'{_SHARED_WHY[feature.type]}'))
    if boundary and axisymmetric and entities == {'x_lo'}:
        issues.append(Issue('error', path, 'x_lo is the rotation axis (r = 0) of an axisymmetric model: it has no '
                                           'area, so no current enters there'))
    return issues


# ---- estimates ----
_TRACE_DOFS = {TRIANGLE_MESH: 3, TETRAHEDRON_MESH: 6}    # P2 trace dofs per facet (the upper figure)
_LOCAL_DOFS = {TRIANGLE_MESH: 6, TETRAHEDRON_MESH: 10}   # P2 dofs per element


def _density_memory(values, n_selected_cells, mesh):
    """Host: the facet ids and the load's dofs / weights (P2 upper figures; facets guessed: facet_guess)."""
    facets = facet_guess(n_selected_cells, mesh)
    dofs = _TRACE_DOFS.get(getattr(mesh, 'kind', TRIANGLE_MESH), 3) * facets
    return MemoryEstimate.from_items(host_items=(('current density facets and load (int64 / float64)',
                                                  INT64_BYTES * facets + (INT64_BYTES + FLOAT64_BYTES) * dofs),))


def _source_memory(values, n_selected_cells, mesh):
    """Host: the element mask and the load's dofs / weights (P2 upper figure)."""
    elements = int(getattr(mesh, 'n_elements', 0) or 0)
    dofs = _LOCAL_DOFS.get(getattr(mesh, 'kind', TRIANGLE_MESH), 6) * min(int(n_selected_cells), elements)
    return MemoryEstimate.from_items(host_items=(('current source elements and load (bool, int64 / float64)',
                                                  elements + (INT64_BYTES + FLOAT64_BYTES) * dofs),))


# ---- scalars and texts ----
def current_scalar_names(physics_spec, kind) -> list:
    """Scalars of the enabled prescribed currents: AC <feature>_<SOURCE_RESULT_KEYS> of current_density and
    current_source, transient <feature>_<TRANSIENT_SOURCE_KEYS> of current_density."""
    types, keys = (((CURRENT_DENSITY_FEATURE, CURRENT_SOURCE_FEATURE), SOURCE_RESULT_KEYS) if kind == 'ac'
                   else ((CURRENT_DENSITY_FEATURE,), TRANSIENT_SOURCE_KEYS))
    return [f'{feature.name}_{key}' for feature in physics_spec.features if feature.enabled and feature.type in types
            for key in keys]


SCALARS_HELP = {
    'ac': ' Per enabled current_density / current_source: <feature>_' + ', <feature>_'.join(SOURCE_RESULT_KEYS)
          + ' (the area / volume mean potential [V], the injected current [A] and S = V I* / 2: power [W] > 0 fed into '
            'the domain, reactive_power [var] < 0 capacitive); the terminal and source powers together sum to '
            'joule_loss.',
    'transient': ' Per enabled current_density: <feature>_' + ', <feature>_'.join(TRANSIENT_SOURCE_KEYS)
                 + ' (the area mean potential [V], the injected current [A], the power int V J_n dS [W] > 0 fed into '
                   'the domain) at the latest step.',
}
_DENSITY_HELP = {
    'ac': '> 0 injects current into the domain (outer faces) or from the object outline into both sides (total current '
          'of the sheet), < 0 extracts it; peak value (0 Hz: the DC value). Total current: conduction + displacement.',
    'transient': '> 0 injects current into the domain (outer faces) or from the object outline into both sides (total '
                 'current of the sheet), < 0 extracts it; scaled by the waveform when one is given. Total current: '
                 'conduction + displacement.',
}
_PHASE_PARAM = Param('phase', 'float', 0.0, label='Phase', unit='deg', help='Of the current density phasor.',
                     tip='Phase shift in degrees.')
_DENSITY_DESCRIPTION = (
    'Prescribed normal current density J_n = {level}, the total current (conduction + displacement) entering through '
    'the boundary. Outer faces: a Neumann condition; object outlines / interfaces: a sheet source, V continuous, the '
    'current splits over both sides (the parts of an outline on a symmetry plane or a periodic face carry nothing: the '
    'object continues there). The boundary is no equipotential (that is a terminal with a current drive) and no '
    'reference: the current must leave through a ground, a terminal or infinity, so the physics still needs a ground, '
    'a voltage terminal or infinite_elements. Right-hand side only: no extra factorisation. {result} The reported '
    'voltage is the area mean of V over the boundary, the current the whole device\'s (J_n x area: 2D planar x '
    'thickness, axisymmetric whole ring, x 2 per symmetry plane it reaches), the power int V J_n dS. Errors: a ground, '
    'terminal, contact layer or other current_density on the same boundary (touching at an edge is allowed), a '
    'symmetry or periodic face, the infinite-element layer.')
_DENSITY_LEVEL = {'ac': 'current_density e^(j phase) (peak phasor)', 'transient': 'current_density x waveform(t)'}
_DENSITY_RESULT = {
    'ac': "Result 'table': one row [feature, " + ', '.join(SOURCE_RESULT_KEYS) + '], S = V I* / 2 (0 Hz: V I); also '
          'scalars <feature>_<key>. admittance_matrix has it switched off.',
    'transient': "Result 'table': a row [time, " + ', '.join(TRANSIENT_SOURCE_KEYS) + '] per accepted sub-step and the '
                 'initial state (at rest no current flows yet); also scalars <feature>_<key> of the latest step. Its '
                 'work is part of input_energy.',
}
_AC_SOURCE_DESCRIPTION = (
    'Volume current source q = current_density e^(j phase) [A/m^3] (peak phasor) on the selected domains (-div J = q, '
    'J the total current: it appears there and leaves through the grounds and terminals; no reference). Its share on '
    'terminal / ground nodes is taken out of their currents, so terminals + grounds + sources sum to zero. Result '
    "'table': one row [feature, " + ', '.join(SOURCE_RESULT_KEYS) + '] (also scalars <feature>_<key>): the volume mean '
    'of V, the whole-device current (x 2 per symmetry plane its elements reach) and S = int V q* dV / 2. '
    'admittance_matrix has it switched off.')


# ---- feature types ----
def current_density_feature(kind, drive_param=None, apply=None, result=None, validate=None) -> FeatureType:
    """The boundary 'current_density' FeatureType of electric_currents_ac ('ac': amplitude and phase) or _transient
    ('transient': drive_param the waveform Param, apply / result with the type's waveform text and series table,
    validate its waveform checks, added to current_drive_issues)."""
    if kind not in KINDS:
        raise ValueError(f'current_density_feature: kind must be one of {KINDS}, got {kind!r}')

    def validate_drive(vctx, physics_spec, feature_spec, values):
        issues = current_drive_issues(vctx, physics_spec, feature_spec, values)
        return issues + (validate(vctx, physics_spec, feature_spec, values) if validate is not None else [])

    return FeatureType(
        CURRENT_DENSITY_FEATURE, 'Current density', 'boundary_condition', 'boundary', result_kind='table',
        params=(Param('current_density', 'float', 1e4,
                      label='Inward current density' + (' amplitude' if kind == 'ac' else ''), unit='A/m^2',
                      follows_parameters=True, help=_DENSITY_HELP[kind],
                      tip='Current per area flowing into the domain'
                          + (' (peak value)' if kind == 'ac' else ' (multiplied by the waveform, if any)')
                          + '; negative values draw current out.\n\nIt does not set the voltage level, so a ground or '
                            'a voltage terminal is still needed.'),
                _PHASE_PARAM if kind == 'ac' else drive_param),
        surface_kinds=SURFACE_KINDS,
        summary='Feeds a given current per area in through the selected domain edges or object boundaries. The current '
                'must leave through a ground or terminal.' + SURFACE_SUMMARY,
        description=_DENSITY_DESCRIPTION.format(level=_DENSITY_LEVEL[kind], result=_DENSITY_RESULT[kind]) + SURFACE_TEXT,
        apply=apply or _apply_ac_density, result=result or _ac_result, validate=validate_drive,
        memory_estimate=_density_memory, grids=GRIDS)


def ac_current_source_feature() -> FeatureType:
    """The domain 'current_source' FeatureType of electric_currents_ac."""
    return FeatureType(
        CURRENT_SOURCE_FEATURE, 'Current source', 'source', 'domain', result_kind='table',
        params=(Param('current_density', 'float', 1.0, label='Current density amplitude', unit='A/m^3',
                      follows_parameters=True, help='Volume source density q, peak (0 Hz: the DC value).',
                      tip='Peak current created per unit volume.'), _PHASE_PARAM),
        summary='Creates alternating current inside the selected domains.',
        description=_AC_SOURCE_DESCRIPTION, apply=_apply_ac_source, result=_ac_result, validate=current_drive_issues,
        memory_estimate=_source_memory, grids=GRIDS)
