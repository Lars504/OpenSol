"""Model-layer side of fem.object_surfaces, shared by the solids on element meshes: the help text on what counts as the
surface of a selected object, and the warning where a load or support on an object reaches a Roller face."""
import numpy as np

from ...core.constants import FACES_3D
from ...core.mirror import mirror_faces
from ...model.definition_helpers import enabled_feature_entities, merged_materials
from ...model.geometry import bounding_box, material_selections, z_extent
from ...model.schema import Issue, feature_path
from .definition_common import _stiff

CUT_TEXT = ('Of an object only the surface counts: the parts of its outline on a mirror plane of the model (Symmetry '
            'feature), on the axis r = 0, on a periodic side or inside an absorbing layer are cuts through the body '
            'and are left out; a Roller face counts as surface (a warning names it).')
OBJECT_SURFACE_FEATURES = ('fixed', 'displacement', 'boundary_load', 'pressure_load', 'spring_support')
_FACE_DEPTH = 1e-7                    # of the object's extent: samples just inside the face (a disc: 1.3e-3 r wide)
_FACE_SAMPLES = {2: 257, 3: 65}       # per direction of the face, over the object's bounding box


def roller_cut_issues(vctx, physics_spec, axisymmetric=False) -> list:
    """Warning per load or support on objects whose solid part lies on an outer face held by a Roller: the outline there
    is loaded or held as surface, which is wrong if the face is a mirror plane. Quiet for an object that only touches
    the face (a tangent disc) or has no stiffness there (a hole cut by the face)."""
    rollers = {}   # face -> name of its Roller
    for feature, entities in enabled_feature_entities(vctx, physics_spec, ('roller',)):
        rollers.update((face, feature.name) for face in entities if face in FACES_3D)
    cuts = {*mirror_faces(vctx.spec), *(('x_lo',) if axisymmetric else ())}   # left out by fem.object_surfaces
    rollers = {face: name for face, name in rollers.items() if face not in cuts}
    grid = vctx.domain_map
    if not rollers or grid is None or grid.mapped or vctx.domain_size is None:
        return []
    size = vctx.domain_size if not vctx.spec.is_3d else (*vctx.domain_size, vctx.size_z)
    if None in size:
        return []
    inside = None
    issues = []
    for feature, entities in enabled_feature_entities(vctx, physics_spec, OBJECT_SURFACE_FEATURES):
        objects = [name for name in entities if name in vctx.shapes]
        if objects and inside is None:
            inside = _solid_test(vctx)
        reached = {}   # face -> objects
        for face in sorted(rollers):
            found = [name for name in objects if _on_face(vctx.shapes, name, face, size, inside)]
            if found:
                reached[face] = found
        if reached:
            names = ', '.join(dict.fromkeys(name for found in reached.values() for name in found))
            faces = ', '.join(reached)
            holders = ', '.join(f"'{name}'" for name in dict.fromkeys(rollers[face] for face in reached))
            issues.append(Issue(
                'warning', feature_path(physics_spec, feature),
                f'the outline of {names} reaches {faces}, held by the roller {holders}. A roller face is a surface of '
                f'the solid, so this {feature.type} acts on that part of the outline too. If {faces} is a mirror plane '
                'of a half model, the body is only cut there: use a symmetry feature instead of the roller, which '
                'leaves the cut out'))
    return issues


def _solid_test(vctx):
    """inside(object name, points) -> bool: in the object, where the winning material has a stiffness."""
    from ...model.boundary_locator import GeometryLocator
    locator = GeometryLocator(vctx.shapes, material_selections(vctx.spec), dimensions=vctx.spec.dimensions)
    stiff = np.array([False] + [properties is not None and bool(_stiff(properties, vctx.parameters, True))
                                for _, properties, _ in merged_materials(vctx)])
    return lambda name, points: locator.inside([name])(*points) & stiff[locator.material_index(*points)]


def _on_face(shapes, name, face, size, inside) -> bool:
    """An object's solid part has a width on the outer face: neighbouring samples just inside it, in every direction of
    the face (one sample alone is a touching point or line)."""
    axis, dimensions = 'xyz'.index(face[0]), len(size)
    try:
        x0, y0, x1, y1 = bounding_box(name, shapes)
        low, high = [x0, y0], [x1, y1]
        if dimensions == 3:
            bottom, top = z_extent(name, shapes)
            low, high = [*low, bottom], [*high, top]
        depth = _FACE_DEPTH * min(high[axis] - low[axis], size[axis])
        at = depth if face.endswith('_lo') else size[axis] - depth
        if not low[axis] <= at <= high[axis]:
            return False
        count = _FACE_SAMPLES[dimensions]
        along = []
        for other in range(dimensions):
            if other == axis:
                along.append(np.array([at]))
                continue
            start, stop = max(low[other], 0.0), min(high[other], size[other])
            if stop <= start:
                return False
            along.append(start + (np.arange(count) + 0.5) * (stop - start) / count)
        hit = inside(name, np.meshgrid(*along, indexing='ij')).squeeze(axis)
    except (KeyError, ValueError):   # a failed part of a composite, a line or point (reported at the geometry)
        return False
    for direction in range(hit.ndim):
        rows = np.moveaxis(hit, direction, 0)
        hit = np.moveaxis(rows[1:] & rows[:-1], 0, direction)
    return bool(hit.any())
