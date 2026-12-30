"""Tetrahedron meshes of 'tetrahedra' MeshSpecs: the model's 3D primitives, sheets and CAD imports as gmsh
inputs (the only reader of shape internals for the 3D mesher), the gmsh mesher or the builtin Kuhn split, element
regions tagged by the builder's 3D inclusion rules (geometry.contains_points_3d at clamped centroids, majority per gmsh
volume: TetrahedronMesh.by_entity_majority, as the builder's object masks; CAD solids by the mesh's cad_volumes),
object interface face tags (mesh.object_faces from element_membership, the builder's mask rule). Host numpy only."""
# gmsh solids (in the user's words: schema.GMSH_SHAPES_TEXT / GMSH_SIZES_TEXT, change them together): spheres,
# boxes, untapered rectangles of any axis (boxes), untapered circles of any axis and z cylinders
# (cylinders), untapered rounded rectangles of any axis (two cross boxes + four corner cylinders, fragmented together
# like any overlap), and as prisms (ruled lofts of lines and quarter arcs) tapered rectangles / circles / rounded
# rectangles and every polygon / ellipse of any axis; composite inputs and array copies included (as
# triangle_meshing's outlines: resolve_geometry lists every copy as a shape), so their surfaces are element faces. Not
# passed (tagged per centroid: a staircase of element size; validate warns): self-crossing polygons (even-odd holes)
# and rounded rectangles whose taper closes the corner radius before the far end (no ruled loft). Sheets go in as
# fem.sheets3d.Sheet (model_sheets: TetrahedronMesh.sheets), cad_solid files as fem.gmsh3d.CadImport (cad_imports: one
# import per (file, scale, offset); a cad_solid's elements are its volumes' columns of mesh.cad_volumes, never a point
# test, also for the region tags, recomputed after gmsh). CAD solids need mesher gmsh, sheets gmsh or the builtin Kuhn
# split with the sheet plane and vertex lines snapped as node planes (meshing._sheet_snap_faces: rectilinear sheets
# only, sheets3d.sheet_faces refuses the rest), neither swept layers (ValueError; validate refuses them first). Open prism ends run SOLID_OVERHANG beyond the meshed box (the fragments
# outside are dropped). Sizes: a plain object's refinement size applies to its solids (a prism's over its bounding
# box, a CAD solid's over its bounding box as a field only), a composite's to the composite only
# (sized_regions: a gmsh3d.SizedRegion field tree, so a hole or the subtracted part stays at h_max; inputs without a gmsh
# solid drop out of the tree), an edge size (a physics' mesh_edge_sizes: electrode edges) to the edges of every
# primitive under the object (hole rims are edges of the difference); the other primitives have no gmsh edges.
# RefinementSpec.where 'edges' sizes join those edge sizes (meshing._element_sizing), 'surface' sizes become
# sized_surfaces (gmsh3d: size + slope x |distance to the object's surface|, plain objects and composites alike).
# MeshSpec.face_sizes (TetrahedronSizing.face_sizes: window faces, object bounding-box faces) and size_points
# [x, y, z, h] act through gmsh fields for any object kind; the builtin Kuhn split takes the sizing's graded axis edges
# (meshing.builtin_axis_edges: refinements, axes options and face_sizes along whole axes, flat object faces snapped).
# MeshSpec.sweep_axis 'z' dispatches to model.swept_meshing (the 2D footprint swept through z layers).
# MeshSpec.geometry_order 2 (gmsh and swept layers): fem.curved3d.curved_mesh moves the edge midpoints onto the spheres,
# cylinder mantles and arc sides of the prisms (ellipses, tapers) of the same Solids (TetrahedronMesh.edge_midpoints),
# after the region tags; swept layers: the vertical walls the footprint conforms to (swept_solids), on a polar grid
# swept_meshing.bent_polar_mesh.
import os
import threading
import time
from collections import OrderedDict
from dataclasses import replace

import numpy as np

from ..core.model_check import ERROR, STRICT, reported_elsewhere
from ..fem.curved3d import curved_mesh, solid_surfaces
from ..fem.gmsh3d import CadImport, Solid, SizedRegion, mesh_solids_with_gmsh
from ..fem.mesh3d import (interface_faces, shell_columns, shell_shares, structured_box_mesh, with_periodic_shift)
from ..fem.sheets3d import Sheet, sheet_faces
from .geometry import (CAD_KIND, GEOMETRY_KINDS, POLYGON_KINDS, PRISM_KINDS, SHEET_KIND, _plane_shape,
                       _polygon_crosses_itself, _taper_tan, composite_inputs, contains_points_3d, domain_size,
                       domain_size_z, plane_axes, primitive_names, resolve_geometry, rounded_corners,
                       rounded_polygon_pieces, sheet_plane,
                       tagged_objects)
from .schema import get_registry, model_check_level

SOLID_OVERHANG = 0.1   # x the longest box side: how far an open prism end reaches beyond the box
_SLIVER = 1e-9         # x a rounded rectangle's longer side: narrower cross boxes / closer corner centres are dropped


def tetrahedralize(spec, parameters, registry=None, mesh=None, *, shapes=None, sizing=None, log=None):
    """fem.mesh3d.TetrahedronMesh of a 'tetrahedra' mesh (its name; None = meshing.default_mesh_name): sizes from
    meshing.tetrahedron_sizing unless given, shapes a strict resolve_geometry unless given; regions = the model's domain
    objects (tagged_objects order; the last holding an element wins), object_faces = each object's interface faces;
    gmsh meshes the sizing's periodic axes with periodic surfaces (the builtin Kuhn split is periodic already).
    log(level, text) gets one info line of the stage times. ValueError on model errors, RuntimeError when gmsh fails."""
    from .meshing import default_mesh_name, sizing_axis_edges, tetrahedron_box, tetrahedron_sizing

    shapes = resolve_geometry(spec, parameters) if shapes is None else shapes
    if sizing is None:
        mesh_spec = spec.mesh_by_name(default_mesh_name(spec) if mesh is None else mesh)
        registry = registry if registry is not None else get_registry()
        sizing = tetrahedron_sizing(spec, mesh_spec, parameters, registry, shapes)
    sizes = (*domain_size(spec, parameters), domain_size_z(spec, parameters))
    window = (0.0, 0.0, 0.0, *(float(size) for size in sizes))
    names = tagged_objects(spec, shapes)
    cad, cad_columns = cad_imports(shapes)
    sheets = model_sheets(shapes)
    swept = bool(getattr(sizing, 'sweep_axis', ''))
    if cad and (swept or sizing.mesher != 'gmsh'):
        raise ValueError("cad_solid objects need mesher 'gmsh' without sweep_axis (the builtin and swept meshers do "
                         'not import CAD files)')
    if sheets and swept:
        raise ValueError("sheet objects need sweep_axis 'none' (mesher gmsh, or builtin with the sheets on node "
                         'planes)')

    if sizing.film_solids:
        started = time.perf_counter()
        built, count = film_mesh(spec, parameters, shapes, sizing, names, cad)
        if log is not None:
            label = default_mesh_name(spec) if mesh is None else mesh
            log('info', f"mesh '{label}': {count:,} triangles on the faces of the solids, no tetrahedra, "
                        f'in {time.perf_counter() - started:.1f} s')
        return built

    def region_of(centroids, cad_volumes=None):   # CAD solids only with the mesh's cad_volumes (none: untagged)
        region = np.full(len(centroids), -1, dtype=np.int32)
        for index, name in enumerate(names):
            if name in cad_columns:
                if cad_volumes is not None:
                    region[cad_volumes[:, cad_columns[name]].any(axis=1)] = index
                continue
            region[contains_points_3d(name, shapes, *np.asarray(centroids, dtype=np.float64).T)] = index
        return region

    widths = sizing.pml_widths
    started = time.perf_counter()
    timings = {}
    if getattr(sizing, 'sweep_axis', ''):   # swept prism layers: the 2D mesher (builtin / gmsh) in-plane
        from .swept_meshing import swept_tetrahedra
        built = swept_tetrahedra(spec, parameters, shapes, sizing, names, region_of, timings)
        if sizing.geometry_order == 2 and not sizing.polar_segments:
            solids = swept_solids(shapes, sizing, *tetrahedron_box(spec, parameters, sizing), window[5])
    elif sizing.mesher == 'gmsh':
        low, high = tetrahedron_box(spec, parameters, sizing)
        solids = model_solids(shapes, sizing, low, high)
        built = mesh_solids_with_gmsh(window, solids, sizing.h_max,
                                      pml_widths=widths, h_min=sizing.h_min, growth=sizing.growth,
                                      curvature_factor=sizing.curvature_factor, region_of=region_of,
                                      region_names=tuple(names), periodic_axes=sizing.periodic_axes,
                                      periodic_shift=sizing.periodic_shift,
                                      sized_faces=sizing.face_sizes, size_points=sizing.size_points,
                                      sized_regions=sized_regions(shapes, sizing, low, high), timings=timings,
                                      sized_surfaces=sized_surfaces(shapes, sizing, low, high), sheets=sheets,
                                      cad_imports=cad)
        if cad:   # gmsh tagged the CAD solids' elements as untagged: the region rule again with their volumes
            built = replace(built, region=built.by_entity_majority(region_of(built.inset_centroids(),
                                                                             built.cad_volumes)))
    else:
        raw = structured_box_mesh(*sizing_axis_edges(sizing, sizes), window=window)   # meshing.builtin_axis_edges
        split = time.perf_counter()
        built = replace(raw, region=region_of(raw.inset_centroids()), region_names=tuple(names))
        timings.update(kuhn_split=split - started, region_tags=time.perf_counter() - split)
        if sheets:   # node planes snapped to the sheets (meshing._sheet_snap_faces); a slanted edge is refused here
            built = replace(built, sheets=sheet_faces(built, sheets))
    built = with_periodic_shift(built, sizing.periodic_shift, sizing.periodic_axes)
    if sizing.geometry_order == 2:   # module header; the builtin Kuhn split is refused by meshing._geometry_order
        curving = time.perf_counter()
        judge = STRICT if model_check_level(spec) == ERROR else reported_elsewhere()   # make_domain: every build
        if getattr(sizing, 'polar_segments', 0):
            from .swept_meshing import bent_polar_mesh
            built = bent_polar_mesh(built, shapes, sizing, judge)
        else:
            built = curved_mesh(built, solid_surfaces(solids), judge)
        timings['curved_geometry'] = time.perf_counter() - curving
    faces_started = time.perf_counter()
    columns, object_faces, shares, sizes = shell_columns(built), {}, {}, {}
    window_volumes = np.where(built.window_elements(), built.volumes(), 0.0)
    for name in names:
        member = element_membership(built, name, shapes)
        sizes[name] = float(window_volumes[member].sum())
        object_faces[name] = interface_faces(built, member).astype(np.int32)
        shares.update({(name, face): share for face, share in shell_shares(columns, member).items()})
    built = replace(built, object_faces=object_faces, shell_shares=shares, object_volumes=sizes)
    timings['object_faces'] = time.perf_counter() - faces_started
    if log is not None:
        label = default_mesh_name(spec) if mesh is None else mesh
        log('info', _timing_text(label, built.n_elements, time.perf_counter() - started, timings))
    return built


_FILM_MESHES = OrderedDict()   # meshing.element_mesh_key -> film_mesh: the check counts it, the run takes it
_FILM_LOCK = threading.Lock()


def film_mesh(spec, parameters, shapes, sizing, names=None, cad=None):
    """(the TetrahedronMesh (film_only: fem.film_skin) of a sizing with film_solids, how many of its triangles lie
    between a solid and what is empty). Round bodies on one axis by turning their outline, else by gmsh. ValueError
    where that is not chosen, RuntimeError when it fails."""
    from ..fem import film_skin
    from .meshing import element_mesh_key, tetrahedron_box
    window = (0.0, 0.0, 0.0, *(float(size) for size in domain_size(spec, parameters)),
              float(domain_size_z(spec, parameters)))
    names = tagged_objects(spec, shapes) if names is None else names
    cad = cad_imports(shapes)[0] if cad is None else cad
    key = element_mesh_key(sizing, window[3:], shapes) + repr(
        [(entry.path, os.stat(entry.path).st_size, os.stat(entry.path).st_mtime_ns) for entry in cad])
    with _FILM_LOCK:
        if key in _FILM_MESHES:
            _FILM_MESHES.move_to_end(key)
            return _FILM_MESHES[key]
    columns = cad_imports(shapes)[1]

    def inside(name, places, cad_volumes):
        if name in columns:
            return cad_volumes[:, columns[name]].any(axis=1)
        return np.asarray(contains_points_3d(name, shapes, *places.T), dtype=bool)

    def solid_volumes(places, cad_volumes):
        found = np.zeros(len(places), dtype=bool)
        for objects, solid in sizing.film_solids:
            for name in objects:
                found[inside(name, places, cad_volumes)] = solid
        return found
    low, high = tetrahedron_box(spec, parameters, sizing)
    solids = model_solids(shapes, sizing, low, high)
    loose = sorted({repr(name) for name in names for part in primitives_without_solids(name, shapes)
                    if shapes[part].kind != CAD_KIND})
    if loose:
        raise ValueError(f"film_only: {', '.join(loose)} cannot be drawn face by face (a polygon that crosses itself, "
                         'or a taper that closes a corner radius): change it, or switch film_only off')
    sized = sizing.face_sizes or len(sizing.size_points) or sizing.edge_sizes or sizing.surface_sizes
    if not cad and not sized and film_skin.round_axis(window, solids) is not None:
        built = film_skin.turned_skin(window, solids, sizing.h_max, sizing.film_edges, solid_volumes)
    elif sizing.mesher != 'gmsh':
        raise ValueError("film_only needs mesher 'gmsh' here: without it only cylinders and spheres on one axis, "
                         'inside the window and without sizes at faces, edges or points, are meshed')
    else:
        built = film_skin.skin_with_gmsh(
            window, solids, sizing.h_max, solid_volumes=solid_volumes, h_min=sizing.h_min, growth=sizing.growth,
            sized_faces=sizing.face_sizes, size_points=sizing.size_points,
            sized_regions=sized_regions(shapes, sizing, low, high),
            sized_surfaces=sized_surfaces(shapes, sizing, low, high), cad_imports=cad,
            edges=sizing.film_edges)
    places, region = built.inset_centroids(), np.full(built.n_elements, -1, dtype=np.int32)
    for index, name in enumerate(names):
        region[inside(name, places, built.cad_volumes)] = index
    region = np.asarray(built.by_entity_majority(region), dtype=np.int32)
    built = replace(built, region=region, region_names=tuple(names))
    faces = {}
    for name in names:                                    # the loose elements' other sides are no faces of an object
        own = interface_faces(built, element_membership(built, name, shapes))
        faces[name] = own[np.isin(own, built.drawn_faces)].astype(np.int32)
    built = replace(built, object_faces=faces, shell_shares={}, object_volumes={})
    solid = np.append(built.by_entity_majority(solid_volumes(places, built.cad_volumes)), False)
    built = built, int(np.count_nonzero(np.diff(solid[built.face_elements[built.film_faces]], axis=1)))
    with _FILM_LOCK:
        _FILM_MESHES[key] = built
        while len(_FILM_MESHES) > 4:
            _FILM_MESHES.popitem(last=False)
    return built


def _timing_text(mesh_name, n_elements, total, timings) -> str:
    """Info line of the tetrahedralize stage times (gmsh or Kuhn split, region tags, mesh tables, object faces)."""
    sources = {'gmsh': '', 'disk': ' (read from the on-disk mesh cache)', 'memory': ' (kept in memory)'}
    parts = []
    if 'gmsh' in timings:
        parts.append(f"gmsh {timings['gmsh']:.1f} s{sources.get(timings.get('source', 'gmsh'), '')}")
    labels = (('kuhn_split', 'Kuhn split'), ('footprint_triangles', 'footprint triangles'),
              ('prism_split', 'prism split'), ('region_tags', 'region tags'), ('mesh_tables', 'mesh tables'),
              ('object_faces', 'object faces'), ('curved_geometry', 'curved geometry'))
    parts += [f'{label} {timings[key]:.1f} s' for key, label in labels if key in timings]
    return f"mesh '{mesh_name}': {n_elements:,} tetrahedra in {total:.1f} s ({', '.join(parts)})"


def element_membership(mesh, name, shapes) -> np.ndarray:
    """Bool per element of a domain object: geometry.contains_points_3d at the inset centroids, majority per mesher
    volume (TetrahedronMesh.by_entity_majority); a CAD solid: its volumes' columns of mesh.cad_volumes (ValueError on
    a mesh without them); the one rule of the builder's masks and the object_faces tags."""
    if shapes[name].kind == CAD_KIND:
        columns = cad_imports(shapes)[1][name]
        if mesh.cad_volumes is None or mesh.cad_volumes.shape[1] <= max(columns):
            raise ValueError(f'cad_solid {name!r}: the tetrahedron mesh carries no matching CAD volumes (mesher gmsh '
                             'with the cad_solid objects of this model)')
        return np.asarray(mesh.cad_volumes[:, columns].any(axis=1), dtype=bool)
    return np.asarray(mesh.by_entity_majority(contains_points_3d(name, shapes, *mesh.inset_centroids().T)), dtype=bool)


def drawn_holders(names, shapes) -> list:
    """fem.object_surfaces.share_off_drawing holders of domain objects: points (n, 3) -> bool inside. CAD solids are
    left out (gmsh conforms to them, no point test)."""
    return [lambda points, name=name: contains_points_3d(name, shapes, *points.T) for name in names
            if shapes[name].kind != CAD_KIND]


def cad_imports(shapes) -> tuple:
    """((fem.gmsh3d.CadImport, ...), {cad_solid name: [columns of TetrahedronMesh.cad_volumes]}): one import per
    distinct (file, scale, offset) in shape order, its volumes' columns after the earlier imports' (n_volumes from the
    resolved values); a cad_solid's columns are its volume (1-based; 0 = every volume of the file)."""
    imports, offsets, columns = [], {}, {}
    total = 0
    for name, shape in shapes.items():
        if shape.kind != CAD_KIND:
            continue
        values = shape.values
        key = (values['path'], float(values['scale']), float(values['x']), float(values['y']), float(values['z']))
        if key not in offsets:
            offsets[key] = total
            imports.append(CadImport(values['path'], key[1], key[2:]))
            total += int(values['n_volumes'])
        first = offsets[key]
        columns[name] = (list(range(first, first + int(values['n_volumes']))) if values['volume'] == 0
                         else [first + int(values['volume']) - 1])
    return tuple(imports), columns


def model_sheets(shapes) -> tuple:
    """fem.sheets3d.Sheet of every sheet object (label = its name, kind = sheet_kind)."""
    sheets = []
    for name, shape in shapes.items():
        if shape.kind == SHEET_KIND:
            normal, _ = sheet_plane(shape.values)
            sheets.append(Sheet(name, shape.values['sheet_kind'], normal, float(shape.values['position']),
                                tuple(tuple(float(value) for value in vertex) for vertex in shape.values['polygon'])))
    return tuple(sheets)


def model_solids(shapes, sizing, low, high) -> list:
    """fem.gmsh3d Solids of the plain 3D domain primitives (module header), composite inputs and array copies
    included; each takes its own refinement size (composites: sized_regions) and the smallest edge size of the objects
    holding it (0: none)."""
    overhang = SOLID_OVERHANG * float(np.max(high - low))
    edge_sizes = _primitive_sizes(shapes, sizing.edge_sizes)
    solids = []
    for name, shape in shapes.items():
        kind = GEOMETRY_KINDS[shape.kind]
        if kind.entity_kind != 'domain' or kind.composite:
            continue
        for solid_kind, solid_values, axis, loops in _solids(shape, low - overhang, high + overhang):
            solids.append(Solid(name, solid_kind, solid_values, float(sizing.object_sizes.get(name, 0.0)),
                                float(edge_sizes.get(name, 0.0)), axis=axis, loops=loops))
    return solids


def swept_solids(shapes, sizing, low, high, size_z) -> list:
    """fem.gmsh3d Solids of the primitives whose vertical walls a swept mesh conforms to (the outlined footprint less
    swept_meshing.unswept_primitives): the surfaces of its curved elements (a polar mesh: bent_polar_mesh)."""
    from .swept_meshing import footprint_shapes, unswept_primitives
    footprint = footprint_shapes(shapes)
    loose = unswept_primitives(shapes, footprint, np.asarray(sizing.layer_edges, dtype=np.float64), size_z)[0]
    overhang = SOLID_OVERHANG * float(np.max(high - low))
    return [Solid(name, kind, values, axis=axis, loops=loops) for name in footprint.outlined if name not in loose
            for kind, values, axis, loops in _solids(shapes[name], low - overhang, high + overhang)]


def sized_regions(shapes, sizing, low, high) -> tuple:
    """fem.gmsh3d SizedRegions of the refined composite domain objects (union, intersection, difference, array): the
    size holds inside the composite only, not over its inputs' whole volumes; refined CAD solids by their bounding box
    (a field only: no solid is fragmented in for them)."""
    boxes = tuple(SizedRegion('solid', float(size), solid=Solid(name, 'box', tuple(
        shapes[name].values[key] for key in ('x0', 'y0', 'z0', 'x1', 'y1', 'z1'))))
        for name, size in sizing.object_sizes.items() if name in shapes and shapes[name].kind == CAD_KIND)
    return _sized_regions(shapes, sizing.object_sizes, low, high, composites_only=True) + boxes


def sized_surfaces(shapes, sizing, low, high) -> tuple:
    """fem.gmsh3d SizedRegions (plain objects too) of sizing.surface_sizes (RefinementSpec.where 'surface'):
    the size holds at the object's surface, growing to both sides; objects without a gmsh solid drop out."""
    return _sized_regions(shapes, sizing.surface_sizes, low, high)


def _sized_regions(shapes, object_sizes, low, high, composites_only=False) -> tuple:
    """_sized_region of each domain object of object_sizes (object -> size; composites_only: composites only), open
    prism ends SOLID_OVERHANG beyond the box low .. high; None regions dropped."""
    overhang = SOLID_OVERHANG * float(np.max(high - low))
    regions = []
    for name, size in object_sizes.items():
        shape = shapes.get(name)
        if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            continue
        if composites_only and not GEOMETRY_KINDS[shape.kind].composite:
            continue
        region = _sized_region(name, shapes, float(size), low - overhang, high + overhang)
        if region is not None:
            regions.append(region)
    return tuple(regions)


def primitives_without_solids(name, shapes, edges=False) -> list:
    """Names of the plain domain primitives under a domain object that gmsh gets no solid of (tagged per element or, a
    CAD solid, by its fragments: no size field of theirs); edges=True also lists those without gmsh edges (spheres,
    prisms). [] for other objects."""
    shape = shapes.get(name)
    if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
        return []
    corner = np.zeros(3)
    return [primitive for primitive in primitive_names(name, shapes)
            if not _solids(shapes[primitive], corner, corner + 1.0)
            or (edges and all(kind in ('sphere', 'prism') for kind, *_ in _solids(shapes[primitive], corner,
                                                                                   corner + 1.0)))]


def _sized_region(name, shapes, size, low, high):
    """SizedRegion of a domain object (array copies as a union), None when no part of it has a gmsh solid; inputs
    without one drop out (a dropped subtracted input leaves its part refined)."""
    shape = shapes.get(name)
    if shape is None:
        return None
    kind = GEOMETRY_KINDS[shape.kind]
    if not kind.composite:
        leaves = [SizedRegion('solid', size, solid=Solid(name, solid_kind, values, axis=axis, loops=loops))
                  for solid_kind, values, axis, loops in _solids(shape, low, high)]
        return _joined_region('union', leaves, size)
    children = [_sized_region(item, shapes, size, low, high) for item in composite_inputs(kind, shape.values)]
    if shape.kind == 'difference':
        if not children or children[0] is None:
            return None
        return _joined_region('difference', [children[0], *(child for child in children[1:] if child is not None)],
                              size)
    joined = 'intersection' if shape.kind == 'intersection' else 'union'
    return _joined_region(joined, [child for child in children if child is not None], size)


def _joined_region(kind, children, size):
    """SizedRegion of kind over children (the child itself when one, None when none)."""
    if not children:
        return None
    return children[0] if len(children) == 1 else SizedRegion(kind, size, children=tuple(children))


def _primitive_sizes(shapes, object_sizes) -> dict:
    """Primitive name -> the smallest size of the domain objects (object_sizes: object -> size) holding it."""
    sizes = {}
    for name, size in object_sizes.items():
        if name in shapes and GEOMETRY_KINDS[shapes[name].kind].entity_kind == 'domain':
            for primitive in primitive_names(name, shapes):
                sizes[primitive] = min(sizes.get(primitive, np.inf), size)
    return sizes


def _solids(shape, low, high) -> list:
    """[(gmsh3d kind, values, axis, loops)] of a primitive gmsh meshes conformally ([] for the others, module header):
    one solid, or for an untapered rounded rectangle (r > 0) of any axis the union of its two cross boxes (zero-width
    ones dropped) and four corner cylinders (coincident ones once); open prism ends at low / high."""
    values = shape.values
    if shape.kind == 'sphere':
        return [('sphere', (values['cx'], values['cy'], values['cz'], values['r']), 2, ())]
    if shape.kind == 'box':
        return [('box', tuple(values[key] for key in ('x0', 'y0', 'z0', 'x1', 'y1', 'z1')), 2, ())]
    if shape.kind == 'cylinder_z':
        return [('cylinder', (values['cx'], values['cy'], values['z0'], values['r'], values['z1'] - values['z0']), 2,
                 ())]
    if shape.kind not in PRISM_KINDS:   # CAD solids: imported, not a solid
        return []
    axis_name = values.get('axis') or 'z'
    axis = 'xyz'.index(axis_name)
    start = values['z0'] if values.get('z0') is not None else float(low[axis])
    end = values['z1'] if values.get('z1') is not None else float(high[axis])
    tapered = bool(_taper_tan(values))
    rounded = shape.kind == 'rounded_rectangle' and values['r'] > 0.0
    if not tapered and (shape.kind == 'rectangle' or (shape.kind == 'rounded_rectangle' and not rounded)):
        return [('box', _frame_box(axis, values['x0'], values['y0'], start, values['x1'], values['y1'], end), 2, ())]
    if not tapered and shape.kind == 'circle':
        return [('cylinder', (values['cx'], values['cy'], start, values['r'], end - start), axis, ())]
    if not tapered and rounded:
        return _rounded_solids(values, axis, start, end)
    if shape.kind in POLYGON_KINDS and _polygon_crosses_itself(np.asarray(values['points'], dtype=np.float64)):
        return []   # even-odd holes: no single loop
    top_offset = (end - start) * _taper_tan(values)
    if rounded and top_offset >= values['r']:
        return []   # the corner radius closes before the far end: a kink, no ruled loft
    loops = tuple(_section_loop(_plane_shape(shape, offset)) for offset in (0.0, top_offset))
    return [('prism', (start, end), axis, loops)]


def _frame_box(axis, first_low, second_low, start, first_high, second_high, end) -> tuple:
    """gmsh3d box values (x0, y0, z0, x1, y1, z1) of a box given in the frame of extrusion axis 0 / 1 / 2 (in-plane
    axes geometry.plane_axes, then the axis)."""
    first, second = ('xyz'.index(name) for name in plane_axes('xyz'[axis]))
    corner_low, corner_high = [0.0] * 3, [0.0] * 3
    corner_low[first], corner_high[first] = first_low, first_high
    corner_low[second], corner_high[second] = second_low, second_high
    corner_low[axis], corner_high[axis] = start, end
    return (*corner_low, *corner_high)


def _rounded_solids(values, axis, start, end) -> list:
    """Two cross boxes (zero-width ones dropped) and four corner cylinders (coincident ones once) of an untapered
    rounded rectangle (r > 0) along axis 0 / 1 / 2 from start to end."""
    x0, y0, x1, y1, radius = values['x0'], values['y0'], values['x1'], values['y1'], values['r']
    sliver = _SLIVER * max(x1 - x0, y1 - y0)   # a stadium's zero-width box / coincident corner centres
    solids = [('box', _frame_box(axis, *box[:2], start, *box[2:], end), 2, ())
              for box in ((x0 + radius, y0, x1 - radius, y1), (x0, y0 + radius, x1, y1 - radius))
              if box[2] - box[0] > sliver and box[3] - box[1] > sliver]
    centres = []
    for cx, cy, _ in rounded_corners(values):
        if all(abs(cx - other_x) > sliver or abs(cy - other_y) > sliver for other_x, other_y in centres):
            centres.append((cx, cy))
            solids.append(('cylinder', (cx, cy, start, radius, end - start), axis, ()))
    return solids


def _section_loop(plane) -> tuple:
    """gmsh3d prism loop ((vertex (u, v), centre | None), ...) of a plain 2D shape in its own plane coordinates
    (geometry._plane_shape at an offset): rectangle / polygon corners (lines), a circle's or ellipse's four quarter
    arcs (from the end of semi-axis a, counter-clockwise), a rounded rectangle's four corner arcs and its non-zero flat
    sides, a polygon's rounded corners as circle arcs of their turning angles; equal structure at
    every offset of one prism (flat sides keep their length under a taper)."""
    values = plane.values
    if plane.kind == 'rectangle' or (plane.kind == 'rounded_rectangle' and not values['r'] > 0.0):
        x0, y0, x1, y1 = values['x0'], values['y0'], values['x1'], values['y1']
        return tuple(((u, v), None) for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))
    if values.get('corner_points'):
        return tuple((start, None if arc is None else arc[0]) for start, arc in rounded_polygon_pieces(values))
    if plane.kind in POLYGON_KINDS:   # a spline: its sampled polygon
        return tuple(((float(u), float(v)), None) for u, v in values['points'])
    if plane.kind in ('circle', 'ellipse'):
        semi_a, semi_b, angle = ((values['r'], values['r'], 0.0) if plane.kind == 'circle'
                                 else (values['a'], values['b'], np.radians(values['angle'])))
        centre = (float(values['cx']), float(values['cy']))
        first = np.array([np.cos(angle), np.sin(angle)])
        second = np.array([-np.sin(angle), np.cos(angle)])
        ends = (semi_a * first, semi_b * second, -semi_a * first, -semi_b * second)
        return tuple(((centre[0] + float(end[0]), centre[1] + float(end[1])), centre) for end in ends)
    radius = values['r']   # rounded rectangle
    width, height = values['x1'] - values['x0'], values['y1'] - values['y0']
    loop = []
    for index, (cx, cy, angle) in enumerate(rounded_corners(values)):
        loop.append(((cx + radius * np.cos(angle), cy + radius * np.sin(angle)), (cx, cy)))
        flat = (height if index % 2 == 0 else width) - 2.0 * radius   # the side after this corner's arc
        if flat > _SLIVER * max(width, height):
            end = angle + 0.5 * np.pi
            loop.append(((cx + radius * np.cos(end), cy + radius * np.sin(end)), None))
    return tuple(((float(u), float(v)), centre if centre is None else (float(centre[0]), float(centre[1])))
                 for (u, v), centre in loop)
