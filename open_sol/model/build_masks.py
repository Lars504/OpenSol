"""MeshMasks: the grid-kind part of a BuildContext (domain-object masks, coordinates of field expressions, boundary
and point lookups), one class per kind: Cartesian / mapped 2D windows, 3D tensor boxes / sectors, triangles,
tetrahedra."""
import numpy as np

from ..core.backend import to_host
from ..core.constants import DTYPE, TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from .geometry import (CAD_KIND, GEOMETRY_KINDS, SHEET_KIND, bounding_box, box_window,
                       perimeter_mask as geometry_perimeter_mask,
                       perimeter_weights as geometry_perimeter_weights, rasterize, rasterize_box, rasterize_mapped,
                       rasterize_mapped_box, rasterize_window)


def mesh_masks(ctx):
    """The MeshMasks of ctx's mesh: by grid kind, a tensor grid also by dimensions and DomainMap (polar / spherical
    windows, 1D lines and cylindrical sectors are mapped)."""
    kind = ctx.domain.grid_kind
    if kind != TENSOR_MESH:
        return ELEMENT_MASKS[kind](ctx)
    if ctx.domain.dimensions == 3:
        return SectorMasks(ctx) if ctx.domain_map.mapped else BoxMasks(ctx)
    return MappedMasks(ctx) if ctx.domain_map.mapped else CartesianMasks(ctx)


class MeshMasks:
    """Grid-kind part of the BuildContext `ctx` of one mesh; BuildContext's public mask / coordinate / boundary methods
    delegate here. A lookup the kind lacks raises ValueError."""
    paints_by_slabs = False   # True on 3D tensor grids: material_index per z-slab, box masks, plane-wise expressions

    def __init__(self, ctx):
        self.ctx = ctx
        self.domain = ctx.domain
        self.xp = ctx.xp
        self._object_masks = {}   # name -> (window slices, cropped mask)
        self.wrap_y = bool(ctx.domain_map.wrapped_faces())   # the angle faces are joined: a perimeter looks across

    def release(self):
        """Drop the cached masks and coordinate grids."""
        self._object_masks.clear()

    def _domain_object(self, name):
        shape = self.ctx._shape(name)
        if GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
            raise ValueError(f'{name!r} is a {shape.kind}, not a domain object')
        return shape

    # ---- domain-object masks ----
    def object_mask(self, name):
        """(window slices, cropped mask) of a domain object as domain_mask unions them (window masks; 3D tensor grids:
        box masks)."""
        return self.object_window_mask(name)

    def object_window_mask(self, name):
        """Cached (window slices, cupy bool mask cropped to it) of a domain object (read-only by convention)."""
        cached = self._object_masks.get(name)
        if cached is None:
            self._domain_object(name)
            cached = self._object_masks[name] = self._window_mask(name)
        return cached

    def _window_mask(self, name):
        raise NotImplementedError

    def object_box_mask(self, name):
        raise ValueError('object_box_mask works on 3D tensor grids only; 2D builds and element meshes use '
                         'object_window_mask')

    def region_window(self, objects, is_all):
        """3D tensor grids: full-grid window slices of a material region (BuildContext.region_window_mask)."""
        raise ValueError('region_window_mask works on 3D tensor grids only')

    # ---- coordinates ----
    def coordinate_grids(self):
        """2D float32 full-grid (x, y) cell centres [m] in the drawing plane (field expressions, masks): the Domain's
        clamped zero-stride grids."""
        return self.domain.coordinate_grids(clamp_to_physical=True)[:2]

    def field_coordinates(self, dtype=DTYPE):
        """{'x', 'y'(, 'z')} of a field expression BuildContext.eval_field evaluates at once (every cell or element);
        another dtype than float32: fresh arrays of the same points that were never rounded to float32."""
        grids = self.coordinate_grids() if dtype == DTYPE else self._fresh_coordinate_grids(dtype)
        return dict(zip(('x', 'y'), grids))

    def _fresh_coordinate_grids(self, dtype):
        """coordinate_grids in `dtype`, from the host's float64 centres (zero-stride views), not kept."""
        x_centres, y_centres = (self.xp.asarray(centres, dtype=dtype) for centres in self.domain.mask_centres()[:2])
        shape = (x_centres.size, y_centres.size)
        return (self.xp.broadcast_to(x_centres[:, None], shape), self.xp.broadcast_to(y_centres[None, :], shape))

    def dynamic_coordinates(self):
        """{'x', 'y'(, 'z')} zero-stride grids a state- / time-dependent expression captures (2D: x, y)."""
        return dict(zip(('x', 'y'), self.coordinate_grids()))

    def plane_coordinates(self, window_x=slice(None), window_y=slice(None), dtype=DTYPE):
        raise ValueError('plane_coordinates works on 3D tensor grids only')

    # ---- boundaries and points ----
    def boundary_edges(self, selection):
        raise ValueError(f'boundary_edges works on triangle meshes only (this mesh is {self.domain.grid_kind})')

    def boundary_faces(self, selection):
        raise ValueError(f'boundary_faces works on tetrahedron meshes only (this mesh is {self.domain.grid_kind})')

    def point_node(self, name):
        raise ValueError(f'point_node works on triangle meshes only (this mesh is {self.domain.grid_kind})')

    def perimeter_mask(self, objects):
        raise ValueError('perimeter_mask works on tensor meshes only; on a triangle mesh use boundary_edges / '
                         'point_node, on tetrahedra boundary_faces')

    def perimeter_weights(self, objects):
        raise ValueError('perimeter_weights works on tensor meshes only; on a triangle mesh use boundary_edges / '
                         'point_node, on tetrahedra boundary_faces')


class CartesianMasks(MeshMasks):
    """2D Cartesian tensor windows: masks on the float32 clamped cell centres (geometry.rasterize_window), perimeter
    masks / weights of object unions."""

    def __init__(self, ctx):
        super().__init__(ctx)
        self._host_centres = None   # numpy float32 clamped (x, y) cell centres of the rasterisation
        self._perimeter_masks = {}
        self._perimeter_weights = {}
        self._window_unions = {}

    def release(self):
        super().release()
        self._host_centres = None
        self._perimeter_masks.clear()
        self._perimeter_weights.clear()
        self._window_unions.clear()

    def _window_mask(self, name):
        if self._host_centres is None:
            X, Y = self.domain.coordinate_grids(clamp_to_physical=True)
            self._host_centres = (np.array(to_host(X[:, 0])), np.array(to_host(Y[0, :])))
        return rasterize_window(name, self.ctx.resolved_geometry, *self._host_centres, self.xp)

    def perimeter_mask(self, objects):
        """Cached cupy bool full-grid mask of the union's perimeter cells, window cells only (computed on the union's
        occupied box plus a 2-cell halo: exact, the stencils reach 2 cells; the crop's own ends stand for an
        angle_wrap: both reach the seam or one is empty)."""
        key = tuple(objects)
        mask = self._perimeter_masks.get(key)
        if mask is None:
            mask = self.xp.zeros((self.domain.grid.nx, self.domain.grid.ny), dtype=np.bool_)
            crop = self._perimeter_crop(objects)
            if crop is not None:
                in_window = mask[self.domain.physical_window()]   # view
                in_window[crop] = geometry_perimeter_mask(self._window_union(objects)[crop], self.xp, self.wrap_y)
            self._perimeter_masks[key] = mask
        return mask

    def perimeter_weights(self, objects):
        """Cached cupy float32 full-grid perimeter length / cell area [1/m] of the union (geometry.perimeter_weights),
        window cells only (on the union's occupied box plus a 2-cell halo, as perimeter_mask)."""
        key = tuple(objects)
        weights = self._perimeter_weights.get(key)
        if weights is None:
            window_x, window_y = self.domain.physical_window()
            dx_cells, dy_cells = self.domain.cell_widths()
            weights = self.xp.zeros((self.domain.grid.nx, self.domain.grid.ny), dtype=DTYPE)
            crop = self._perimeter_crop(objects)
            if crop is not None:
                crop_x, crop_y = crop
                in_window = weights[window_x, window_y]   # view
                in_window[crop] = geometry_perimeter_weights(
                    self._window_union(objects)[crop], dx_cells[window_x][crop_x], dy_cells[window_y][crop_y], self.xp)
            self._perimeter_weights[key] = weights
        return weights

    def _perimeter_crop(self, objects):
        """(slice x, slice y) of the window union's occupied box widened by 2 cells (clipped to the window): outside
        it every cell is False and no perimeter stencil reaches in; None for an empty union (one host sync)."""
        union = self._window_union(objects)
        crop = []
        for axis in (1, 0):   # rows (x): any along y; columns (y): any along x
            occupied = to_host(self.xp.flatnonzero(union.any(axis=axis)))
            if not occupied.size:
                return None
            crop.append(slice(max(int(occupied[0]) - 2, 0), min(int(occupied[-1]) + 3, union.shape[1 - axis])))
        return tuple(crop)

    def _window_union(self, objects):
        """Cached window view of the union of domain objects' masks (shared by perimeter_mask / perimeter_weights)."""
        key = tuple(objects)
        union = self._window_unions.get(key)
        if union is None:
            union = self.xp.zeros((self.domain.grid.nx, self.domain.grid.ny), dtype=np.bool_)
            for name in objects:
                window, cropped = self.object_window_mask(name)
                union[window] |= cropped
            union = union[self.domain.physical_window()]
            self._window_unions[key] = union
        return union


class _MappedGrids:
    """Mixin of the mapped tensor grids (polar / spherical windows, 1D lines, cylindrical sectors): the drawing-plane
    centres of the (nx, ny) cells, cached."""
    _mapped_grids = None

    def release(self):
        super().release()
        self._mapped_grids = None

    def coordinate_grids(self):
        """2D float32 full-grid drawing-plane (x, y) cell centres [m] (DomainMap.to_physical; clamped: PML
        and ghost cells take the nearest window centre, so an object at the window edge continues outward)."""
        if self._mapped_grids is None:
            self._mapped_grids = self._fresh_coordinate_grids(DTYPE)
        return self._mapped_grids

    def _fresh_coordinate_grids(self, dtype):
        x_centres, y_centres = self.domain.mask_centres()[:2]
        mapped = self.ctx.domain_map.to_physical(x_centres[:, None], y_centres[None, :])
        return tuple(self.xp.asarray(values, dtype=dtype) for values in mapped)


class MappedMasks(_MappedGrids, CartesianMasks):
    """2D polar / spherical windows and 1D lines: masks on the drawing-plane centres of the cells
    (geometry.rasterize_mapped)."""

    def _window_mask(self, name):
        """rasterize_mapped tested only on the cells of the object's DomainMap.logical_bounds (an exact upper bound,
        widened by one cell)."""
        shapes = self.ctx.resolved_geometry
        x_mapped, y_mapped = self.coordinate_grids()
        crop = self._logical_crop(name)
        if crop is None:
            return rasterize_mapped(name, shapes, x_mapped, y_mapped, self.xp)
        window, mask = rasterize_mapped(name, shapes, x_mapped[crop], y_mapped[crop], self.xp)
        if not mask.size:
            return window, mask
        shifted = tuple(slice(part.start + offset.start, part.stop + offset.start)
                        for part, offset in zip(window, crop))
        return shifted, mask

    def _logical_crop(self, name):
        """(slice x, slice y) of the cells whose logical centres lie within the logical bounds of the object's
        drawing-plane bounding box, one cell wider; None for a non-finite box."""
        box = bounding_box(name, self.ctx.resolved_geometry)
        if not all(np.isfinite(value) for value in box):
            return None
        x_lo, x_hi, y_lo, y_hi = self.ctx.domain_map.logical_bounds(box)
        crop = []
        for centres, low, high in zip(self.domain.mask_centres()[:2], (x_lo, y_lo), (x_hi, y_hi)):
            start = max(int(np.searchsorted(centres, low, side='left')) - 1, 0)
            stop = min(int(np.searchsorted(centres, high, side='right')) + 1, centres.size)
            crop.append(slice(start, max(start, stop)))
        return tuple(crop)


class BoxMasks(MeshMasks):
    """3D Cartesian tensor grids: box masks per object (geometry.rasterize_box, one 2D raster per cross-section),
    material_index painted per z-slab, x / y expressions as one (nx, ny, 1) layer; perimeter masks / weights of object
    unions on their bounding box (voxel faces, normal-weighted areas)."""
    paints_by_slabs = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self._perimeter_unions = {}   # objects -> (full-grid box slices, bool union on it) or None
        self._perimeter_masks = {}
        self._perimeter_weights = {}

    def release(self):
        super().release()
        self._perimeter_unions.clear()
        self._perimeter_masks.clear()
        self._perimeter_weights.clear()

    def perimeter_mask(self, objects):
        """Cached cupy bool full-grid mask of the union's perimeter cells (a face neighbour outside the union; the
        window edge counts as inside, as in 2D), window cells only, computed on the union's box (bool build mask)."""
        key = tuple(objects)
        mask = self._perimeter_masks.get(key)
        if mask is None:
            mask = self.xp.zeros(tuple(self.domain.materials.shape), dtype=np.bool_)
            part = self._perimeter_union(objects)
            if part is not None:
                box, union = part
                exposed = self.xp.zeros_like(union)
                for low, high in _exposed_sides_3d(union, self.xp, self.wrap_y):
                    exposed |= low | high
                mask[box] = exposed
            self._perimeter_masks[key] = mask
        return mask

    def perimeter_weights(self, objects):
        """Cached core.box_values.BoxValues of the union's perimeter area / cell volume [1/m] on its box (window cells
        only): each exposed voxel face weighted by |normal component| (_perimeter_weights_3d: curved surfaces within a
        few %, boxes on cell faces exact); an empty union gives an empty box."""
        from ..core.box_values import BoxValues
        key = tuple(objects)
        weights = self._perimeter_weights.get(key)
        if weights is None:
            part = self._perimeter_union(objects)
            if part is None:
                window = self.domain.physical_window()
                empty = tuple(slice(axis.start, axis.start) for axis in window)
                weights = BoxValues(empty, self.xp.zeros((0, 0, 0), dtype=DTYPE))
            else:
                box, union = part
                widths = [np.asarray(axis_widths[axis_box], dtype=np.float64)
                          for axis_widths, axis_box in zip(self.domain.cell_widths(), box)]
                weights = BoxValues(box, _perimeter_weights_3d(union, widths, self.xp))
            self._perimeter_weights[key] = weights
        return weights

    def _perimeter_union(self, objects):
        """Cached (full-grid box slices, cupy bool union of the objects on it) over the window cells: the box is the
        union of the objects' bounding boxes widened by one cell (clipped to the window), so a union cell touches the
        box border only at the window edge; None for an empty union (one host sync)."""
        key = tuple(objects)
        if key in self._perimeter_unions:
            return self._perimeter_unions[key]
        window = self.domain.physical_window()
        parts = []
        for name in objects:
            box, cropped = self.object_box_mask(name)
            clipped = tuple(slice(max(part.start, axis.start), min(part.stop, axis.stop))
                            for part, axis in zip(box, window))
            if all(part.start < part.stop for part in clipped):
                parts.append((box, cropped, clipped))
        result = None
        if parts:
            outer = tuple(slice(max(min(clipped[axis].start for _, _, clipped in parts) - 1, window[axis].start),
                                min(max(clipped[axis].stop for _, _, clipped in parts) + 1, window[axis].stop))
                          for axis in range(3))
            union = self.xp.zeros(tuple(part.stop - part.start for part in outer), dtype=np.bool_)
            for box, cropped, clipped in parts:
                target = tuple(slice(part.start - start.start, part.stop - start.start)
                               for part, start in zip(clipped, outer))
                source = tuple(slice(part.start - start.start, part.stop - start.start)
                               for part, start in zip(clipped, box))
                union[target] |= cropped[source]
            if bool(union.any()):
                result = (outer, union)
        self._perimeter_unions[key] = result
        return result

    def object_mask(self, name):
        return self.object_box_mask(name)

    def object_window_mask(self, name):
        raise ValueError('object_window_mask is 2D only; 3D builds use object_box_mask')

    def object_box_mask(self, name):
        """Cached ((slice x, slice y, slice z), cupy bool mask cropped to the object's bounding-box cells; read-only by
        convention) on Domain3D.host_centres."""
        cached = self._object_masks.get(name)
        if cached is None:
            self._domain_object(name)
            cached = self._object_masks[name] = self._box_mask(name)
        return cached

    def _box_mask(self, name):
        return rasterize_box(name, self.ctx.resolved_geometry, *self.domain.host_centres(), self.xp)

    def region_window(self, objects, is_all):
        """The union of the objects' bounding boxes (the full grid for an 'all' material)."""
        if is_all or not objects:
            return tuple(slice(0, count) for count in self.domain.materials.shape)
        centres = self.domain.host_centres()
        boxes = [box_window(name, self.ctx.resolved_geometry, *centres) for name in objects]
        return tuple(slice(min(box[axis].start for box in boxes), max(box[axis].stop for box in boxes))
                     for axis in range(3))

    def field_coordinates(self, dtype=DTYPE):
        """xy centres with a length-1 z axis: the result stays one xy layer."""
        return dict(zip(('x', 'y'), (values[:, :, None] for values in self.plane_coordinates(dtype=dtype))))

    def dynamic_coordinates(self):
        return dict(zip(('x', 'y', 'z'), self.domain.coordinate_grids(clamp_to_physical=True)))

    def plane_coordinates(self, window_x=slice(None), window_y=slice(None), dtype=DTYPE):
        """Device drawing-plane (x, y) [m] in `dtype` of the cells of a full-grid (window x, window y) box,
        broadcastable to (bx, by): the clamped 1D centres."""
        x_centres, y_centres, _ = self.domain.mask_centres()
        return (self.xp.asarray(x_centres[window_x], dtype=dtype)[:, None],
                self.xp.asarray(y_centres[window_y], dtype=dtype)[None, :])


class SectorMasks(_MappedGrids, BoxMasks):
    """3D cylindrical (r, phi, z) sectors: box masks on the drawing-plane centres per cross-section, region windows =
    the whole grid (logical boxes need the mapped rasters)."""

    def _box_mask(self, name):
        return rasterize_mapped_box(name, self.ctx.resolved_geometry, *self.coordinate_grids(),
                                    self.domain.host_centres()[2], self.xp)

    def perimeter_weights(self, objects):
        raise ValueError('perimeter_weights needs a Cartesian 3D grid: the voxel face areas of a cylindrical (r, phi, '
                         'z) sector follow its metric (object-perimeter fluxes are refused there)')

    def region_window(self, objects, is_all):
        return tuple(slice(0, count) for count in self.domain.materials.shape)

    def dynamic_coordinates(self):
        """Drawing-plane (nx, ny, 1) layers and the axial z."""
        coordinates = dict(zip(('x', 'y'), (values[:, :, None] for values in self.coordinate_grids())))
        coordinates['z'] = self.domain.coordinate_grids(clamp_to_physical=True)[2]
        return coordinates

    def plane_coordinates(self, window_x=slice(None), window_y=slice(None), dtype=DTYPE):
        """The cropped mapped centres."""
        x_mapped, y_mapped = self.coordinate_grids() if dtype == DTYPE else self._fresh_coordinate_grids(dtype)
        return x_mapped[window_x, window_y], y_mapped[window_x, window_y]


class TriangleMasks(MeshMasks):
    """Triangle meshes: element masks ((slice of all elements,), mask) by the float64 clamped centroids (the mesh's
    region tag rule), boundary edges and point nodes from the mesh tags."""

    def _window_mask(self, name):
        centroids = self.domain.host_centroids(clamp_to_physical=True)
        inside = np.asarray(rasterize(name, self.ctx.resolved_geometry, centroids[:, 0], centroids[:, 1], np),
                            dtype=np.bool_)
        return (slice(0, len(inside)),), self.xp.asarray(inside)

    def _fresh_coordinate_grids(self, dtype):
        """The clamped element centroids."""
        centroids = self.domain.host_centroids(clamp_to_physical=True)
        return tuple(self.xp.asarray(centroids[:, axis], dtype=dtype) for axis in range(2))

    def boundary_edges(self, selection):
        """Sorted int64 mesh edges of a boundary / line selection (outer faces, domain object outlines, line entities;
        the mesh's edge tags)."""
        tagged = [self.domain.edge_tag(name) for name in selection.outer_faces + selection.objects]
        for name, edges in zip(selection.outer_faces + selection.objects, tagged):
            if not len(edges) and name in self.ctx.resolved_geometry and (
                    self.ctx.resolved_geometry[name].kind == 'line'):
                raise ValueError(f"line '{name}' has no mesh edge: it lies outside the meshed window")
        return np.unique(np.concatenate(tagged).astype(np.int64)) if tagged else np.zeros(0, dtype=np.int64)

    def point_node(self, name):
        """The mesh node of a point object (the mesher puts one there); ValueError for a point outside the window."""
        self.ctx._shape(name, 'point')
        node = self.domain.mesh.point_tags.get(name)
        if node is None:
            raise ValueError(f'point {name!r} lies outside the meshed window: it has no mesh node')
        return int(node)


class TetrahedraMasks(MeshMasks):
    """Tetrahedron meshes: element masks by majority per mesher volume (tetrahedral_meshing.element_membership, faceted
    curved interfaces), x / y / z of the clamped centroids, boundary faces from the window faces and object
    interfaces."""

    def __init__(self, ctx):
        super().__init__(ctx)
        self._judged = set()   # objects whose faces _warn_staircase has compared with the drawing

    def _window_mask(self, name):
        from .tetrahedral_meshing import element_membership
        inside = element_membership(self.domain.mesh, name, self.ctx.resolved_geometry)
        return (slice(0, len(inside)),), self.xp.asarray(inside)

    def field_coordinates(self, dtype=DTYPE):
        """The clamped element centroids."""
        if dtype == DTYPE:
            return dict(zip(('x', 'y', 'z'), self.domain.coordinate_grids(clamp_to_physical=True)))
        centroids = self.domain.host_centroids(clamp_to_physical=True)
        return {name: self.xp.asarray(centroids[:, axis], dtype=dtype) for axis, name in enumerate('xyz')}

    def dynamic_coordinates(self):
        return dict(zip(('x', 'y', 'z'), self.domain.coordinate_grids(clamp_to_physical=True)))

    def boundary_faces(self, selection):
        """Sorted int64 mesh faces of a boundary selection: outer faces = the window faces on that side
        (fem.mesh3d.window_faces), domain objects = their interface faces (mesh.object_faces), sheets = the faces on
        them (mesh.sheets)."""
        from ..fem.mesh3d import window_faces
        mesh = self.domain.mesh
        tagged = [window_faces(mesh, face) for face in selection.outer_faces]
        for name in selection.objects:
            if self.ctx.resolved_geometry[name].kind == SHEET_KIND:
                tagged.append(mesh.sheets[name].faces)
                continue
            faces = (mesh.object_faces or {}).get(name)
            if faces is None:
                raise ValueError(f'{name!r} has no interface faces on this tetrahedron mesh (not a domain object)')
            self._warn_staircase(name, faces)
            tagged.append(faces)
        return np.unique(np.concatenate(tagged).astype(np.int64)) if tagged else np.zeros(0, dtype=np.int64)

    def _warn_staircase(self, name, faces):
        """ModelCheck.warn (once per object) when a noticeable part of an object's faces lies off its drawn surface."""
        from ..core.model_check import model_check_of
        from ..fem.object_surfaces import OFF_DRAWING, STAIRCASE_REMEDY, share_off_drawing
        from .tetrahedral_meshing import drawn_holders
        shapes = self.ctx.resolved_geometry
        if name in self._judged or shapes[name].kind == CAD_KIND:
            return
        self._judged.add(name)
        share, area = share_off_drawing(self.domain.mesh, faces, drawn_holders([name], shapes))
        if share > OFF_DRAWING:
            model_check_of(self.domain).warn(
                f"'{name}': {100.0 * share:.0f} % of its surface on the mesh lies off the drawn one. Its area there, "
                f'{area:.4g} m^2, is wrong, and with it every load or heat flow per area on it. {STAIRCASE_REMEDY}',
                key=('staircase', name))


ELEMENT_MASKS = {TRIANGLE_MESH: TriangleMasks, TETRAHEDRON_MESH: TetrahedraMasks}   # grid kind -> MeshMasks class


# ---- 3D perimeters (BoxMasks): the voxel analogue of geometry.perimeter_mask / perimeter_weights ----
def _axis_slice(array, axis, start, stop):
    """array[..., start:stop, ...] along `axis` (a view)."""
    index = [slice(None)] * array.ndim
    index[axis] = slice(start, stop)
    return array[tuple(index)]


def _exposed_sides_3d(union, xp, wrap_y=False):
    """[(exposed lo, exposed hi) per axis] bool arrays of union cells whose face neighbour on that side lies outside
    the union (the array edge counts as inside; wrap_y: the y edges are joined, as by an angle_wrap)."""
    sides = []
    for axis in range(3):
        padding = [(1, 1) if other == axis else (0, 0) for other in range(3)]
        padded = xp.pad(union, padding, mode='constant', constant_values=True)
        if wrap_y and axis == 1:
            padded[:, 0], padded[:, -1] = union[:, -1], union[:, 0]
        lower = _axis_slice(padded, axis, 0, -2)
        upper = _axis_slice(padded, axis, 2, None)
        sides.append((union & ~lower, union & ~upper))
    return sides


def _keeps_staircase_3d(union, sides, xp):
    """Cells whose exposed faces are exact as voxel faces: thin cells (both sides of an axis exposed) and the
    right-angle edges of axis-aligned faces (two exposed faces each continuing straight past the edge), where the
    smoothed gradient would tilt the normal (geometry._boundary_normal_components' 2D rule per axis pair)."""
    keep = xp.zeros_like(union)
    for low, high in sides:
        keep |= low & high
    padded = xp.pad(union, 1, mode='edge')
    shape = union.shape

    def neighbour(offset):
        return padded[tuple(slice(1 + step, 1 + step + count) for step, count in zip(offset, shape))]

    for axis_a in range(3):
        for axis_b in range(axis_a + 1, 3):
            for side_a, exposed_a in zip((-1, 1), sides[axis_a]):
                for side_b, exposed_b in zip((-1, 1), sides[axis_b]):
                    back_b = [0, 0, 0]
                    back_b[axis_b] = -side_b
                    beyond_a = list(back_b)
                    beyond_a[axis_a] = side_a
                    back_a = [0, 0, 0]
                    back_a[axis_a] = -side_a
                    beyond_b = list(back_a)
                    beyond_b[axis_b] = side_b
                    a_continues = neighbour(back_b) & ~neighbour(beyond_a)
                    b_continues = neighbour(back_a) & ~neighbour(beyond_b)
                    keep |= exposed_a & exposed_b & a_continues & b_continues
    return keep


def _perimeter_weights_3d(union, widths, xp):
    """float32 perimeter area / cell volume [1/m] of union cells: each exposed voxel face (1 / width along its axis)
    times |n_axis| of the face normal (see the comment below); plain voxel faces on _keeps_staircase_3d cells (boxes on
    cell faces exact). widths: three float64 (n,) cell widths [m] matching union's axes."""
    # n of a face = the [1, 2, 1]-smoothed central-difference gradient summed over the 3x3x3 surface cells sharing an
    # exposed side with the cell (geometry._boundary_normal_components' 2D rule), each read half a cell outward across
    # the face (mean of the cell and its outside neighbour). The surface crosses the face's axis line on average at
    # the face, half a cell out of the cell centre; at the centre a curved surface's normal tilts away from the face
    # axis by ~d / R, which shortens a voxel sphere's area by ~0.75 d / R (r = 6 cells: ~6 %).
    sides = _exposed_sides_3d(union, xp)
    padded = xp.pad(union.astype(xp.float64), 1, mode='edge')
    gradients = []
    for axis in range(3):
        value = _axis_slice(padded, axis, 2, None) - _axis_slice(padded, axis, 0, -2)
        for other in range(3):
            if other != axis:
                value = (_axis_slice(value, other, 0, -2) + 2.0 * _axis_slice(value, other, 1, -1)
                         + _axis_slice(value, other, 2, None))
        axis_widths = np.pad(widths[axis], 1, mode='edge')
        span = 0.5 * axis_widths[:-2] + axis_widths[1:-1] + 0.5 * axis_widths[2:]
        shape = [1, 1, 1]
        shape[axis] = span.size
        gradients.append(value / xp.asarray(span.reshape(shape)))
    del padded, value
    keep = _keeps_staircase_3d(union, sides, xp)
    exposed = [side for pair in sides for side in pair]   # x lo, x hi, y lo, y hi, z lo, z hi
    inverse_widths = [xp.asarray(1.0 / np.asarray(axis_widths, dtype=np.float64)) for axis_widths in widths]
    weights = xp.zeros(union.shape, dtype=xp.float64)
    for axis, (low, high) in enumerate(sides):   # plain voxel faces; the smoothed-normal cells are overwritten below
        shape = [1, 1, 1]
        shape[axis] = inverse_widths[axis].size
        weights += (low.astype(xp.float64) + high) * inverse_widths[axis].reshape(shape)
    # the smoothed-normal cells as a flat list in the box padded by 2 (an offset neighbour's outside neighbour)
    margin = 2
    any_exposed = exposed[0] | exposed[1] | exposed[2] | exposed[3] | exposed[4] | exposed[5]
    surface = xp.flatnonzero(any_exposed & ~keep)
    del any_exposed
    coordinates = xp.unravel_index(surface, union.shape)
    padded_shape = [count + 2 * margin for count in union.shape]
    strides = (padded_shape[1] * padded_shape[2], padded_shape[2], 1)
    centres = sum((coordinate + margin) * stride for coordinate, stride in zip(coordinates, strides))
    cell_sides = [side.reshape(-1)[surface] for side in exposed]
    padded_sources = [xp.pad(side & ~keep, margin).reshape(-1) for side in exposed]   # staircase cells lend no gradient
    padded_gradients = [xp.pad(gradient, margin).reshape(-1) for gradient in gradients]
    del gradients
    outward_steps = [(-1 if side_index % 2 == 0 else 1) * strides[side_index // 2] for side_index in range(6)]
    summed = [xp.zeros(surface.size, dtype=xp.float64) for _ in range(3)]          # at the sharing cells
    summed_across = [[xp.zeros(surface.size, dtype=xp.float64) for _ in range(3)]   # one cell out across each side
                     for _ in range(6)]
    for offset in ((a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)):
        neighbours = centres + (offset[0] * strides[0] + offset[1] * strides[1] + offset[2] * strides[2])
        shares_side = xp.zeros(surface.size, dtype=bool)
        for cell_side, padded_source in zip(cell_sides, padded_sources):
            shares_side |= cell_side & padded_source[neighbours]
        for component, padded_gradient in enumerate(padded_gradients):
            summed[component] += xp.where(shares_side, padded_gradient[neighbours], 0.0)
            for side_index, outward_step in enumerate(outward_steps):
                summed_across[side_index][component] += xp.where(shares_side,
                                                                 padded_gradient[neighbours + outward_step], 0.0)
    del padded_gradients, padded_sources
    surface_weights = xp.zeros(surface.size, dtype=xp.float64)
    for side_index, cell_side in enumerate(cell_sides):
        axis = side_index // 2
        face_gradient = [summed[component] + summed_across[side_index][component] for component in range(3)]
        norm = xp.sqrt(face_gradient[0] ** 2 + face_gradient[1] ** 2 + face_gradient[2] ** 2)
        component = xp.where(norm > 0.0, xp.abs(face_gradient[axis]) / xp.where(norm > 0.0, norm, 1.0), 1.0)
        surface_weights += xp.where(cell_side, component, 0.0) * inverse_widths[axis][coordinates[axis]]
    flat_weights = weights.reshape(-1)
    flat_weights[surface] = surface_weights
    return flat_weights.reshape(union.shape).astype(DTYPE)
