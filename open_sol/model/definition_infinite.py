"""Physics-neutral 'infinite_elements' feature of the element-mesh types: the FeatureType factory (2D on triangles, 3D
on tetrahedra; a type may add rectangular cells, the 2D 'cartesian' frame of fem.infinite_elements.TensorInfiniteLayer)
with the type's texts, apply, validation and memory hooks, its Params, the shared validation and the layer-mask memory
items; the map itself is fem.infinite_elements, a solver takes the layer by set_infinite_elements.
A type's own module (physics/magnetic/infinite_elements.py) supplies texts and rules. Imports like
model.definition_helpers."""
from functools import partial

from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ..core.memory_estimate import BOOL_BYTES, MemoryEstimate
from ..core.mirror import mirror_faces
from ..fem.infinite_elements import INFINITE_ELEMENT_KINDS
from .definition_helpers import is_axisymmetric
from .geometry import domain_size, domain_size_z, expand_entities
from .schema import FeatureType, Issue, Param, feature_path, refusal_issue

INFINITE_ELEMENTS_FEATURE = 'infinite_elements'
RADIAL_MIRROR_REASON = 'a radial layer cut by a mirror plane is centred on it'   # default end of the centring error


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


def _center_params(axes, centre_note):
    return tuple(Param(f'center_{axis}', 'float', 0.0, label=f'Centre {axis}', unit='m',
                       help=f'{axis} of the centre of a ring / shell layer{centre_note}; must be the centre of the '
                            'drawn circles / spheres.',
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


def infinite_elements_params(three_d, centre_note='') -> tuple:
    """Params of the feature: geometry_type (default 2D 'cylindrical', 3D 'spherical'), center_x / _y (/ _z), 3D the
    cylinder axis, pole_distance; centre_note: text after 'of the centre of a ring / shell layer' in the centre help
    (e.g. ' (also the origin of ...)')."""
    if three_d:
        return (_geometry_param('spherical'), *_center_params('xyz', centre_note), _AXIS_PARAM, _POLE_PARAM)
    return (_geometry_param('cylindrical'), *_center_params('xy', centre_note), _POLE_PARAM)


def apply_infinite_elements_2d(ctx, solver, feature_spec, values, selection):
    """solver.set_infinite_elements(layer element mask, geometry_type, (center_x, center_y), pole_distance)."""
    return solver.set_infinite_elements(ctx.domain_mask(selection.entities), values['geometry_type'],
                                        (values['center_x'], values['center_y']), values['pole_distance'])


def apply_infinite_elements_3d(ctx, solver, feature_spec, values, selection):
    """solver.set_infinite_elements(layer element mask, geometry_type, centre, axis=, pole_distance=)."""
    return solver.set_infinite_elements(ctx.domain_mask(selection.entities), values['geometry_type'],
                                        (values['center_x'], values['center_y'], values['center_z']),
                                        axis=values['axis'], pole_distance=values['pole_distance'])


def tensor_layer_memory(mesh) -> MemoryEstimate:
    """Rectangular cells (fem.infinite_elements.TensorInfiniteLayer): the device bool layer mask over the window and
    its negation (the solver zeroes the layer's cell fields with it), the host bool layer mask of the build; the
    per-axis half-cell ratios, area factors and stretched metric are 1D (not booked). The operator keeps its size and
    pattern (no time item)."""
    cells = 1
    for count in mesh.window_axis_cells:
        cells *= int(count)
    return MemoryEstimate.from_items(
        items=(('infinite-element layer masks (device bool)', 2 * BOOL_BYTES * cells),),
        host_items=(('infinite-element layer mask (host bool, build)', BOOL_BYTES * cells),))


def layer_mask_memory(values, n_selected_cells, mesh):
    """Host bool masks of the layer, its inner region and outside (per element); the layer's higher-degree quadrature
    is not booked (a thin shell). Rectangular cells: tensor_layer_memory."""
    if getattr(mesh, 'kind', None) == TENSOR_MESH:
        return tensor_layer_memory(mesh)
    elements = int(getattr(mesh, 'n_elements', 0))
    return MemoryEstimate.from_items(host_items=(('infinite-element masks (host bool)', 3 * BOOL_BYTES * elements),))


def infinite_elements_feature_type(three_d=False, *, summary, description, centre_note='',
                                   mirror_reason=RADIAL_MIRROR_REASON, centred_on_mirrors=None, apply=None,
                                   validate=None, memory_estimate=layer_mask_memory, grids=None) -> FeatureType:
    """The 'infinite_elements' domain_condition FeatureType of a triangle (2D) or tetrahedron (3D) type (grids: its
    mesh kinds, default the one of the dimension; TENSOR_MESH only for a 2D type whose rectangular-cell solver takes
    the 'cartesian' frame; Params: infinite_elements_params). apply: default apply_infinite_elements_2d / _3d.
    Validation: the shared rules (one per physics, never 'all', planar 2D has no spherical layer, an axisymmetric
    spherical layer centred on the axis, a radial layer centred on every mirror plane with mirror_reason ending the
    error; on rectangular cells a 'cartesian' layer of a planar Cartesian 2D model only), then validate(vctx,
    physics_spec, feature_spec, values, path) -> [Issue].
    centred_on_mirrors(vctx, physics_spec) -> True: every layer kind (also 'cartesian') is centred on the mirror
    planes (e.g. the centre is the origin of an applied potential)."""
    if grids is None:
        grids = (TETRAHEDRON_MESH,) if three_d else (TRIANGLE_MESH,)
    if apply is None:
        apply = apply_infinite_elements_3d if three_d else apply_infinite_elements_2d
    return FeatureType(
        INFINITE_ELEMENTS_FEATURE, 'Infinite elements', 'domain_condition', 'domain',
        params=infinite_elements_params(three_d, centre_note), summary=summary, description=description,
        apply=apply, validate=partial(_validate, mirror_reason=mirror_reason, centred_on_mirrors=centred_on_mirrors,
                                      extra=validate),
        memory_estimate=memory_estimate, grids=tuple(grids))


def _validate(vctx, physics_spec, feature_spec, values, mirror_reason=RADIAL_MIRROR_REASON, centred_on_mirrors=None,
              extra=None):
    """One per physics, never 'all'; planar 2D has no spherical layer; an axisymmetric spherical layer is centred on
    the axis; with mirror planes the centre of a radial layer (of any layer when centred_on_mirrors says so) lies on
    them; then the type's extra rules."""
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
    issues.extend(_mirror_centre_issues(vctx, physics_spec, values, path, kind, mirror_reason, centred_on_mirrors))
    if on_tensor_mesh(vctx, physics_spec):
        issues.extend(_tensor_issues(vctx, physics_spec, kind, path))
    if extra is not None:
        issues.extend(extra(vctx, physics_spec, feature_spec, values, path))
    return issues


def on_tensor_mesh(vctx, physics_spec) -> bool:
    """The physics runs on rectangular cells (its mesh's kind; False when the mesh is unknown)."""
    kind = getattr(vctx.mesh, 'kind', None)
    if kind is None:
        try:
            kind = vctx.spec.mesh_of(physics_spec).kind
        except KeyError:   # reported by the mesh checks
            return False
    return kind == TENSOR_MESH


def _tensor_issues(vctx, physics_spec, kind, path):
    """Rectangular cells (fem.infinite_elements.TensorInfiniteLayer): a 'cartesian' frame of a planar Cartesian 2D
    model only; its shape (the window minus one inner box of cells) is checked at build."""
    issues = []
    if kind != 'cartesian':
        issues.append(Issue('error', path, f"rectangular cells take a 'cartesian' layer (a frame of rectangles around "
                                           f'an inner box) only, got {kind!r}: a ring / shell layer needs a triangle '
                                           'mesh'))
    dimensions = vctx.spec.dimensions
    if dimensions != 2:
        mesh = 'tetrahedron' if dimensions == 3 else 'triangle'
        issues.append(Issue('error', path, f'an infinite-element layer on rectangular cells needs a 2D model, this one '
                                           f'is {dimensions}D: use a {mesh} mesh'))
        return issues
    settings = vctx.registry.physics_type(physics_spec.type).settings
    if is_axisymmetric(vctx.values(settings, physics_spec.settings)):
        issues.append(Issue('error', path, 'an axisymmetric infinite-element layer is not built on rectangular cells: '
                                           'use a triangle mesh'))
    if vctx.spec.domain.coordinates != 'cartesian':
        issues.append(Issue('error', path, f'an infinite-element layer on rectangular cells needs Cartesian '
                                           f"coordinates, the domain is {vctx.spec.domain.coordinates!r}: use a "
                                           'triangle mesh'))
    return issues


def _mirror_centre_issues(vctx, physics_spec, values, path, kind, mirror_reason, centred_on_mirrors):
    """A radial layer (any layer with centred_on_mirrors) cut by a model mirror plane is centred on it: a refusal
    (model_check); an error with centred_on_mirrors, whose applied potential has the same centre as origin."""
    try:
        size = (*domain_size(vctx.spec, vctx.parameters), domain_size_z(vctx.spec, vctx.parameters) or 0.0)
    except ValueError:   # reported by the domain checks
        return []
    window = (0.0, 0.0, 0.0, *size)
    every_kind = centred_on_mirrors is not None and centred_on_mirrors(vctx, physics_spec)
    issues = []
    for face in sorted(mirror_faces(vctx.spec)):
        axis = 'xyz'.index(face[0])
        if axis >= vctx.spec.dimensions or (kind == 'cartesian' and not every_kind):
            continue
        edge = window[axis] if face.endswith('lo') else window[3 + axis]
        centre = values.get(f'center_{face[0]}', 0.0)
        if abs(centre - edge) > 1e-9 * max(abs(edge), 1e-30):
            text = (f'{face} is a model mirror plane at {face[0]} = {edge:g} m, but the {kind} layer is centred at '
                    f'center_{face[0]} = {centre:g} m: {mirror_reason}')
            issues.append(Issue('error', path, text) if every_kind else refusal_issue(
                vctx.spec, path, text,
                'the exterior is stretched about the given centre, so the mirrored half of the model sees another '
                'exterior than one closed shell: the far field bends at the mirror plane and is less accurate'))
    return issues


def has_infinite_elements(physics_spec) -> bool:
    """An enabled infinite_elements feature on the physics."""
    return any(feature.enabled and feature.type == INFINITE_ELEMENTS_FEATURE for feature in physics_spec.features)
