"""The 'infinite_elements' feature of the magnetic types on element meshes (magnetostatics and magnetic_fields_ac on
triangles, magnetostatics_3d on tetrahedra): its FeatureTypes (2D, 3D), apply, validation and memory estimate; the map
itself is fem.infinite_elements, the solvers apply it in their assembly (system_fem / solver_ac_fem curl blocks,
solver_fem3d stiffness). Imports no cupy at module level."""
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import BOOL_BYTES, FLOAT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...fem.infinite_elements import INFINITE_ELEMENT_KINDS
from ...model.definition_helpers import is_axisymmetric
from ...model.geometry import domain_size, domain_size_z, expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path

INFINITE_ELEMENTS_FEATURE = 'infinite_elements'

_DESCRIPTION = (
    'Infinite-element domain: the selected domain objects form a layer around the modelled region (a frame of '
    "rectangles / boxes for 'cartesian', a ring / spherical or cylindrical shell for the others, e.g. a difference of "
    'two circles / spheres) whose coordinates are stretched onto the unbounded exterior, so the open-space field is '
    'modelled in a small window. Map: depth s into the layer from its inner surface (inner box face, or inner radius r0 '
    "about the centre) -> s' = s P / (P - s), P = pole_distance (0 = the layer thickness: the outer surface lies at "
    "infinity, the default; a larger P puts it at the finite distance w P / (P - w)); slope 1 at the inner surface, so "
    "the metric is continuous there. 'cartesian' stretches each axis beyond the inner box (faces without a layer, e.g. "
    "mirror planes, are not stretched); 'cylindrical': planar 2D radial about (center_x, center_y), axisymmetric r and "
    "z separately (a cylinder shell and its end caps), 3D radial about the line through the centre along `axis` plus "
    "the end caps along it; 'spherical': 3D radial about the centre, axisymmetric radial in the (r, z) plane about a "
    'centre on the axis (center_x = 0; planar 2D: an error). The inner surface of a radial layer must be a circle / '
    'sphere about the centre (checked at build). Elements beyond the outer surface (the corners of a ring inscribed in '
    'the window) are held at the far-field value 0. Weak forms: the mapped Jacobian F enters the element assembly '
    "(2D: B' = F B / det F, dV' = det F dV, axisymmetric the A / r term at the mapped radius; 3D: mu det F F^-1 F^-T) at "
    'a rule 2 degrees higher; the layer must be air (mu_dc = 1, no remanence, saturation, current, conductor, ideal '
    'iron or held potential there: build error). With external_field the field is applied at infinity: the unknown is '
    'the total potential in the modelled region and the reduced one (total minus the applied A = B_x (y - c_y) - B_y '
    '(x - c_x) / axisymmetric B_y r / 2 / 3D phi_m = -B . (x - c) / mu0, c = the centre) in the layer, coupled by a '
    'load on the dofs next to the inner surface; a magnetic insulation face the layer does not reach then holds the '
    'total applied potential, and a symmetry face (2D) or insulation face (3D) the layer does not reach must be crossed '
    'normally / passed tangentially by the applied field (build error; with this feature external_field may be combined '
    'with mirror planes). Totals: energy and losses include the layer (the exterior energy; with external_field the '
    'energy of the scattered field there). Element fields (B, H, w_mag) read 0 in the layer; plots there show the field '
    'in the stretched coordinates, and probes / derived values placed in the layer read those, not the physical field. '
    'Not on tensor meshes; one per physics; no time-dependent conductors in the layer.')
_SUMMARY = ('Turns the selected outer layer of the model into open space reaching to infinity, so the magnetic field '
            'can spread out freely and the drawn region can be kept small.')


def _geometry_param(default):
    return Param('geometry_type', 'choice', default, label='Layer shape', choices=INFINITE_ELEMENT_KINDS,
                 choice_labels=(('cartesian', 'Box frame'), ('cylindrical', 'Ring or cylinder shell'),
                                ('spherical', 'Spherical shell')),
                 help="How the layer is stretched: 'cartesian' per axis beyond the inner box, 'cylindrical' radially "
                      "about the centre in the plane (planar 2D) / about the axis line (3D) / r and z separately "
                      "(axisymmetric), 'spherical' radially about the centre (3D; axisymmetric about a centre on the "
                      'axis). Planar 2D has no spherical layer.',
                 tip='Shape of the drawn outer layer: a frame of boxes, a ring or cylinder shell, or a spherical '
                     'shell.\n\nIt must match what you drew around the model.')


def _center_params(axes):
    return tuple(Param(f'center_{axis}', 'float', 0.0, label=f'Centre {axis}', unit='m',
                       help=f'{axis} of the centre of a ring / shell layer (also the origin of the applied potential of '
                            'an external field); must be the centre of the drawn circles / spheres.',
                       tip=f'Position along {axis} of the centre of the drawn ring or shell.')
                 for axis in axes)


_POLE_PARAM = Param('pole_distance', 'float', 0.0, label='Pole distance', unit='m', min=0.0,
                    help='Depth P of the pole of the map below the inner surface of the layer; 0 = the layer '
                         'thickness (the outer surface at infinity, recommended). A value >= the thickness puts the '
                         'outer surface at the finite distance w P / (P - w) beyond the inner one; a smaller value is '
                         'a build error.',
                    tip='Leave 0: the outer edge of the layer then lies infinitely far away.')

_AXIS_PARAM = Param('axis', 'choice', 'z', label='Cylinder axis', choices=('x', 'y', 'z'),
                    help="Axis of a 'cylindrical' layer (ignored otherwise).",
                    tip='Direction of the cylinder axis, for a cylindrical layer.')


def _apply_2d(ctx, solver, feature_spec, values, selection):
    return solver.set_infinite_elements(ctx.domain_mask(selection.entities), values['geometry_type'],
                                        (values['center_x'], values['center_y']), values['pole_distance'])


def _apply_3d(ctx, solver, feature_spec, values, selection):
    return solver.set_infinite_elements(ctx.domain_mask(selection.entities), values['geometry_type'],
                                        (values['center_x'], values['center_y'], values['center_z']),
                                        axis=values['axis'], pole_distance=values['pole_distance'])


def _validate(vctx, physics_spec, feature_spec, values):
    """One per physics, never 'all'; planar 2D has no spherical layer; an axisymmetric spherical layer is centred on
    the axis; with mirror planes the centre of a radial layer (and of any layer beside an external field: the origin
    of the applied potential) lies on them."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    count = sum(1 for feature in physics_spec.features
                if feature.enabled and feature.type == INFINITE_ELEMENTS_FEATURE)
    if count > 1:
        issues.append(Issue('error', path, f'{count} infinite_elements features: one per physics (select every part '
                                           'of the layer in one feature)'))
    try:
        entities = expand_entities(vctx.spec, feature_spec.selection)
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        entities = []
    if 'all' in entities:
        issues.append(Issue('error', path, "infinite_elements selects 'all': select the drawn outer layer only (the "
                                           'region inside it must stay)'))
    kind = values.get('geometry_type')
    if vctx.spec.dimensions == 2:
        settings = vctx.registry.physics_type(physics_spec.type).settings
        axisymmetric = is_axisymmetric(vctx.values(settings, physics_spec.settings))
        if kind == 'spherical' and not axisymmetric:
            issues.append(Issue('error', path, "a planar 2D model has no spherical layer (a circle in the plane is a "
                                               "cylinder's cross-section): use geometry_type 'cylindrical'"))
        if kind == 'spherical' and axisymmetric and values.get('center_x', 0.0) != 0.0:
            issues.append(Issue('error', path, 'an axisymmetric spherical layer is centred on the axis: set center_x '
                                               '(= r) to 0'))
    try:
        size = (*domain_size(vctx.spec, vctx.parameters), domain_size_z(vctx.spec, vctx.parameters) or 0.0)
    except ValueError:   # reported by the domain checks
        return issues
    window = (0.0, 0.0, 0.0, *size)
    applied = any(feature.enabled and feature.type == 'external_field' for feature in physics_spec.features)
    for face in sorted(mirror_faces(vctx.spec)):
        axis = 'xyz'.index(face[0])
        if axis >= vctx.spec.dimensions or (kind == 'cartesian' and not applied):
            continue
        edge = window[axis] if face.endswith('lo') else window[3 + axis]
        centre = values.get(f'center_{face[0]}', 0.0)
        if abs(centre - edge) > 1e-9 * max(abs(edge), 1e-30):
            issues.append(Issue('error', path, f'{face} is a model mirror plane at {face[0]} = {edge:g} m, but the '
                                               f'{kind} layer is centred at center_{face[0]} = {centre:g} m: a radial '
                                               'layer cut by a mirror plane, or the origin of the applied potential of an '
                                               'external field, is centred on it'))
    return issues


def _memory(values, n_selected_cells, mesh):
    """Host bool masks of the layer, its inner region and outside (per element) and the cached background lift /
    load (float64 per element as a dof bound); the layer's higher-degree quadrature is not booked (a thin shell)."""
    elements = int(getattr(mesh, 'n_elements', 0))
    return MemoryEstimate.from_items(host_items=(
        ('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements),
        ('infinite-element background lift and load (float64)', 2 * FLOAT64_BYTES * elements)))


INFINITE_ELEMENTS_2D = FeatureType(
    INFINITE_ELEMENTS_FEATURE, 'Infinite elements', 'domain_condition', 'domain',
    params=(_geometry_param('cylindrical'), *_center_params('xy'), _POLE_PARAM),
    summary=_SUMMARY, description=_DESCRIPTION, apply=_apply_2d, validate=_validate, memory_estimate=_memory,
    grids=(TRIANGLE_MESH,))

INFINITE_ELEMENTS_3D = FeatureType(
    INFINITE_ELEMENTS_FEATURE, 'Infinite elements', 'domain_condition', 'domain',
    params=(_geometry_param('spherical'), *_center_params('xyz'), _AXIS_PARAM, _POLE_PARAM),
    summary=_SUMMARY, description=_DESCRIPTION, apply=_apply_3d, validate=_validate, memory_estimate=_memory,
    grids=(TETRAHEDRON_MESH,))


def has_infinite_elements(physics_spec) -> bool:
    """An enabled infinite_elements feature on the physics."""
    return any(feature.enabled and feature.type == INFINITE_ELEMENTS_FEATURE for feature in physics_spec.features)
