"""Model-layer feature doping_profile of drift_diffusion: implanted and diffused dopants from dose, range and heat
treatment (doping_profiles), with its validation; imported by definition.py."""
import numpy as np

from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...model.definition_helpers import is_axisymmetric
from ...model.expressions import error_message
from ...model.fab_layout import object_region
from ...model.geometry import GEOMETRY_KINDS, bounding_box, domain_size, domain_size_z, primitive_names, z_extent
from ...model.polygon_booleans import boolean, box_ring, loops
from ...model.schema import FeatureType, Issue, Param, feature_path
from .doping_profiles import (CONSTANT_SOURCE, IMPLANT, LIMITED_SOURCE, PROCESSES, Placement, density, merged_intervals,
                              profile_width, required_problems)

DOPING_PROFILE = 'doping_profile'
FOLLOWED = ('dose', 'surface_concentration', 'projected_range', 'straggle', 'lateral_straggle', 'diffusion_length',
            'tail_fraction', 'tail_length')
_DONORS, _ACCEPTORS = DOPANTS = ('donors', 'acceptors')
_TOP = 'top'
_FACES = {'x_lo': (0, -1), 'x_hi': (0, 1), 'y_lo': (1, -1), 'y_hi': (1, 1), 'z_lo': (2, -1), 'z_hi': (2, 1)}
_CURVE_SEGMENT = 1e-3   # of the smaller region side: chord error of curved windows
_IMPLANT = (('process', (IMPLANT,)),)
_DOSED = (('process', (IMPLANT, LIMITED_SOURCE)),)
_CONSTANT = (('process', (CONSTANT_SOURCE,)),)


def _placement(spec, parameters, shapes, entities, values, axisymmetric) -> Placement:
    """Placement of a feature on the selected objects; ValueError for a face or window that does not fit."""
    three_d = spec.is_3d
    size = [*domain_size(spec, parameters), *((domain_size_z(spec, parameters),) if three_d else ())]
    face = values['surface'] if values['surface'] != _TOP else 'z_hi' if three_d else 'y_hi'
    axis, side = _FACES[face]
    if axis >= len(size):
        raise ValueError(f"surface '{face}' exists only in 3D models")
    if axisymmetric and axis == 0:
        raise ValueError(f"surface '{face}' is a cylinder in an axisymmetric model: the profiles are for flat surfaces "
                         '(y_lo, y_hi)')
    lateral = tuple(other for other in range(len(size)) if other != axis)
    bounds = tuple((0.0, float(size[other])) for other in lateral)
    position = values['surface_position']
    if position is None:
        position = _outermost(shapes, entities, axis, side, size)
    window = None
    if values['window'] is not None:
        try:
            window = _clipped(_window(shapes, values['window'], axis, lateral, size), bounds)
        except ValueError as exc:
            raise ValueError(f"window '{values['window']}': {error_message(exc)}") from exc
    return Placement(axis, side, float(position), lateral, bounds, window, axisymmetric)


def _box(shapes, name) -> tuple:
    """(low, high) corners [x, y, z] of a resolved object."""
    x0, y0, x1, y1 = bounding_box(name, shapes)
    z0, z1 = z_extent(name, shapes)
    return (x0, y0, z0), (x1, y1, z1)


def _outermost(shapes, entities, axis, side, size) -> float:
    """The end [m] of the selected objects on that side, at most the face of the region."""
    face = float(size[axis]) if side > 0 else 0.0
    if 'all' in entities:
        return face
    ends = [_box(shapes, name)[side > 0][axis] for name in entities if name in shapes]
    if not ends:
        raise ValueError('no selected object is resolved')
    return min(max(ends), face) if side > 0 else max(min(ends), face)


def _window(shapes, name, axis, lateral, size):
    """The window object seen along the axis: intervals of the lateral coordinate (2D) or loops (3D)."""
    shape = shapes.get(name)
    if shape is None:
        raise ValueError('is not part of the device (a failed object, or a drawing under a printed shape: name the '
                         'printed shape)')
    if GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
        raise ValueError(f'is a {shape.kind}: a window is a domain object')
    if len(lateral) == 1:
        rings = object_region(shapes, name, _CURVE_SEGMENT * min(size))
        return [(ring[:, lateral[0]].min(), ring[:, lateral[0]].max()) for ring in rings]
    if axis == 2:
        return object_region(shapes, name, _CURVE_SEGMENT * min(size[:2]))
    boxes = []
    for item in primitive_names(name, shapes):
        kind, values = shapes[item].kind, shapes[item].values
        if kind not in ('rectangle', 'box') or values.get('sidewall_angle'):
            raise ValueError('a window on a side face must be made of boxes')
        low, high = _box(shapes, item)
        first, second = lateral
        boxes.append([box_ring(low[first], max(low[second], -size[second]), high[first],
                               min(high[second], 2.0 * size[second]))])
    if any(shapes[item].kind in ('difference', 'intersection') for item in _under(name, shapes)):
        raise ValueError('a window on a side face must be a box or a union or array of boxes')
    return loops(boolean(boxes))


def _clipped(window, bounds):
    """The window (intervals or rings) inside the bounds of the region; ValueError when nothing is left."""
    if len(bounds) == 1:
        (low, high), = bounds
        cut = np.clip(np.asarray(merged_intervals(window)), low, high)
        kept = cut[cut[:, 1] > cut[:, 0]]
    else:
        frame = box_ring(bounds[0][0], bounds[1][0], bounds[0][1], bounds[1][1])
        kept = loops(boolean([window, [frame]], mode='all'))
    if not len(kept):
        raise ValueError('the window lies outside the simulated region')
    return kept


def _under(name, shapes) -> list:
    """name and the composites under it."""
    values = shapes[name].values
    below = [*values.get('inputs', ()), *values.get('subtract', ()), *([values['base']] if values.get('base') else ())]
    return [name] + [item for child in below if child in shapes for item in _under(child, shapes)]


# ---- callbacks ----
def _apply(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    placement = _placement(ctx.spec, ctx.parameters, ctx.resolved_geometry, selection.entities, values,
                           solver.axisymmetric)
    coordinates, heights = _coordinates(ctx.domain, placement.axis)
    label = f"drift_diffusion '{solver.name}', feature '{feature_spec.name}'"

    def evaluated(current):
        profile = density(placement, current, coordinates).astype(np.float32)
        return np.broadcast_to(profile, tuple(ctx.domain.materials.shape))

    def parts(profile):
        return (profile, 0.0) if values['dopant'] == _DONORS else (0.0, profile)

    try:
        profile = evaluated(values)
    except ValueError as exc:
        raise ValueError(f'{label}: {error_message(exc)}') from exc
    _check_resolution(ctx, label, profile, heights, profile_width(values))
    handle = solver.add_doping(mask, *parts(profile))
    ctx.follow_parameters(
        feature_spec.params, values, FOLLOWED,
        lambda *new: solver.set_doping_profile(handle, *parts(evaluated({**values, **dict(zip(FOLLOWED, new))}))),
        solver, f"feature '{feature_spec.name}'")


def _coordinates(domain, axis) -> tuple:
    """((x, y[, z]) float64 arrays that broadcast to the grid or per element, thickness of the cells along the axis)."""
    if hasattr(domain, 'host_centres'):   # tensor grid: 1D per axis
        centres = domain.host_centres()
        count = len(centres)

        def along(values, index):
            return np.asarray(values, dtype=np.float64).reshape([-1 if other == index else 1 for other in range(count)])
        return (tuple(along(values, index) for index, values in enumerate(centres)),
                along(domain.cell_widths()[axis], axis))
    mesh = domain.mesh
    corners = mesh.points[mesh.triangles if domain.dimensions == 2 else mesh.tets][:, :, axis]
    return tuple(domain.host_centroids().T), np.ptp(corners, axis=1)


def _check_resolution(ctx, label, profile, heights, width):
    """Warning when cells that hold the profile (above a tenth of its peak) are thicker than it is wide."""
    coarsest = float(np.max(np.where(profile > 0.1 * profile.max(), heights, 0.0)))
    if coarsest > width:
        ctx.log('warning', f'{label}: cells up to {coarsest:g} m thick hold a profile that changes over {width:g} m: '
                           'its dose and junction depth come out wrong. Refine the mesh below the surface')


def _validate(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = [Issue('error', path, text) for text in required_problems(values)]
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    try:
        entities = _expanded(vctx.spec, feature_spec.selection)
        if entities is not None and not vctx.geometry_errors:
            _placement(vctx.spec, vctx.parameters, vctx.shapes, entities, values, is_axisymmetric(settings))
    except ValueError as exc:   # ExpressionError of the domain size included
        issues.append(Issue('error', path, error_message(exc)))
    return issues


def _expanded(spec, selection):
    """The selected objects, None when the selection does not expand or is empty (reported by the selection checks)."""
    from ...model.geometry import domain_entities, expand_entities, object_parts

    try:
        entities = expand_entities(spec, selection)
    except (ValueError, TypeError):
        return None
    return entities if entities and set(entities) <= {*domain_entities(spec), *object_parts(spec)} else None


def _length(name, label, text, tip, default=None, visible_if=(), **options):
    return Param(name, 'float', default, label=label, unit='m', min=0.0, optional=default is None, help=text, tip=tip,
                 visible_if=visible_if, follows_parameters=True, **options)


PROFILE_FEATURE = FeatureType(
    DOPING_PROFILE, 'Implant / diffusion profile', 'domain_condition', 'domain',
    params=(
        Param('dopant', 'choice', _DONORS, choices=DOPANTS, label='Dopant type',
              choice_labels=((_DONORS, 'Donors (n-type)'), (_ACCEPTORS, 'Acceptors (p-type)')),
              help='Which density the profile adds to, N_D or N_A.',
              tip='Donors give electrons (phosphorus or arsenic in silicon), acceptors give holes (boron).'),
        Param('process', 'choice', IMPLANT, choices=PROCESSES, label='Process',
              choice_labels=((IMPLANT, 'Ion implant (with anneal)'), (LIMITED_SOURCE, 'Diffusion of a fixed dose'),
                             (CONSTANT_SOURCE, 'Diffusion from a constant source')),
              help='implant: Gaussian around projected_range, broadened by diffusion_length; limited_source: the dose '
                   'starts at the surface and is driven in (Gaussian); constant_source: the surface is held at '
                   'surface_concentration (erfc).',
              tip='- Ion implant: dopant shot into the surface, then spread by the heat of the anneal\n'
                  '- Fixed dose: a thin deposited layer that is driven in\n'
                  '- Constant source: a gas or glass keeps the surface at one density while the dopant moves in'),
        Param('dose', 'float', None, optional=True, label='Dose', unit='1/m^2', min=0.0, visible_if=_DOSED,
              follows_parameters=True,
              help='Dopant atoms per window area that stay in the semiconductor and are active (1e16 = 1e12 cm^-2); '
                   'the integral of the profile over the depth is this value.',
              tip='Dopant atoms per square metre of window that end up in the semiconductor; 1e16 equals 1e12 per '
                  'square centimetre.'),
        Param('surface_concentration', 'float', None, optional=True, label='Surface density', unit='1/m^3', min=0.0,
              visible_if=_CONSTANT, follows_parameters=True,
              help='N_s held at the surface in the window (at most the solid solubility); the dose per area is '
                   'N_s diffusion_length sqrt(2 / pi).',
              tip='Dopant density at the surface during the diffusion, usually the solubility limit.'),
        _length('projected_range', 'Projected range', 'Mean depth R_p of the implanted ions (from a range table or an '
                'implant simulator for the ion, energy and target).', 'Mean depth of the ions below the surface. It '
                'depends on ion, energy and material: take it from a range table.', visible_if=_IMPLANT),
        _length('straggle', 'Straggle', 'Standard deviation of the depth, delta R_p, as implanted.',
                'Spread of the depth around the projected range, from the same table.', visible_if=_IMPLANT),
        _length('lateral_straggle', 'Lateral straggle', 'Standard deviation sideways under the mask edge; null = '
                'straggle.', 'How far ions scatter sideways under the edge of the mask. Leave empty to use the same '
                'spread as in depth.', visible_if=_IMPLANT),
        _length('diffusion_length', 'Diffusion length', 'sqrt(2 D t) of the heat treatment, D the diffusivity at its '
                'temperature, t its duration; several steps: sqrt(2 (D1 t1 + D2 t2 + ...)). Expressions work: '
                'sqrt(2*D*t). It adds to the straggle in squares.',
                'How far the dopant spreads while hot: the square root of 2 x diffusivity x time. You can type it as '
                'sqrt(2*D*t) with your own parameters.\n\n0 means no heat treatment after an implant.', default=0.0),
        Param('tail_fraction', 'float', 0.0, label='Tail fraction', unit='1', min=0.0, max=1.0, visible_if=_IMPLANT,
              follows_parameters=True,
              help='Share of the dose in an exponential tail exp(-(s - R_p) / tail_length) below the projected range '
                   '(channelled ions); 0 = a plain Gaussian.',
              tip='Part of the dose that runs deeper along crystal channels. 0 switches the tail off.'),
        _length('tail_length', 'Tail length', 'Decay length of the exponential tail.', 'Depth over which the tail '
                'falls to about a third.', visible_if=_IMPLANT, min_exclusive=True),
        Param('lateral_ratio', 'float', 1.0, label='Sideways to downward spread', unit='1', min=0.0, max=1.0,
              min_exclusive=True, visible_if=_CONSTANT,
              help='Under the mask edge the constant-source profile is N_s erfc of the distance with the sideways part '
                   'divided by this ratio (1 = circles around the edge; the exact edge solution is flatter there).',
              tip='How far the dopant spreads under the mask compared with straight down; 1 means equally far.'),
        Param('surface', 'choice', _TOP, choices=(_TOP, *_FACES), label='Surface',
              choice_labels=((_TOP, 'Top (y in 2D, z in 3D)'), *((face, face) for face in _FACES)),
              help="Side of the selected region where the dopant enters: 'top' = y_hi (2D) or z_hi (3D).",
              tip='The side of the selected region the dopant enters from.'),
        Param('surface_position', 'float', None, optional=True, label='Surface position', unit='m',
              help='Coordinate of the surface along its axis; null = the outermost end of the selected objects on that '
                   'side. Selected cells above it get no doping.',
              tip='Leave empty for the edge of the selected region. Give a coordinate when the surface lies deeper, '
                  'for example in a recess.'),
        Param('window', 'ref', None, optional=True, ref_kind='geometry', label='Mask window',
              help='Domain object that marks the opening in the mask, seen along the surface normal (its extent along '
                   'the normal plays no part); null = the whole surface. 3D side faces: boxes only.',
              tip='An object drawn where the mask is open; only its position along the surface counts. Leave empty to '
                  'dope the whole surface.')),
    summary='Dopant from an implant or a diffusion through a mask window: depth profile, spread under the mask edge '
            'and broadening by an anneal.',
    description='Adds a closed-form profile to the donors or acceptors of the selected cells (features add up). '
                'implant: N = dose [G(s - R_p) + G(s + R_p)] W, G a Gaussian of variance straggle^2 + '
                'diffusion_length^2, s the depth; the mirror term keeps the surface tight, so the integral over the '
                'depth is the dose. limited_source: the same from the surface. constant_source: N_s erfc(r / (sqrt(2)'
                ' diffusion_length)). W: the window blurred sideways by lateral_straggle and diffusion_length (error '
                'functions; polygons in 3D, discs when axisymmetric). The faces of the simulated region act as '
                'mirrors. Values are taken at cell centres (triangles, tetrahedra: centroids). Ranges and '
                'diffusivities are inputs: there is no table. Dose, ranges and lengths follow reuse_build (then a '
                'cold start).',
    apply=_apply, validate=_validate, grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))
