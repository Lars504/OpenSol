"""TriangleAccess: the FieldAccess of triangle-mesh Session views (S7.5: renderers provide fem_field; host numpy
rasters, lines at their own points, quadrature-sample derived values)."""
import math
from dataclasses import replace

import numpy as np

from ..core.backend import to_host
from ..core.constants import DTYPE, FACES_3D, TRIANGLE_MESH
from ..fem.line_points import in_window
from ..viz.display_reduce import default_reduction, pixel_reduction, point_bins, reduce_points_into
from .definition_helpers import TRIANGLE_FIELD_PIXELS
from .exceeded_level import level_of
from .field_access import SHARP_TURN, ElementAccess, evaluated_points as _evaluated, mode_volume_ratio, outline_void
from .field_data import ElementValues, FieldData, LineProfile
from .interface_sampling import (SAMPLE_SPACING, check_projection, interface_selection, nearest_outline,
                                 partner_component, projected_info, projected_part, side_points)

KEPT_RASTERS = 4   # raster / window point sets kept per access (oldest dropped)
SIDE_STEP = 1e-4   # interface lines: distance from the outline at which its side is read [smallest element edge]


def _read_only_points(x_centres, y_centres) -> np.ndarray:
    """Read-only float64 (nx ny, 2) points of the (x, y) centre grid, x outer (indexing 'ij')."""
    points = np.empty((len(x_centres), len(y_centres), 2))
    points[..., 0] = np.asarray(x_centres, dtype=np.float64)[:, None]
    points[..., 1] = np.asarray(y_centres, dtype=np.float64)[None, :]
    points = points.reshape(-1, 2)
    points.flags.writeable = False
    return points


class TriangleAccess(ElementAccess):
    """Triangle meshes: fields as FE values at raster pixel centres plus the display triangulation; derived values
    from degree-4 quadrature samples of the window elements."""

    def __init__(self, view):
        super().__init__(view)
        self._display_triangulations = {}   # (id(mesh), order) -> read-only (nodes, triangles) shared by every FieldData
        self._active_triangles = {}   # as _display_triangulations -> (element mask, read-only bool per triangle)
        self._element_grids = {}   # (id(mesh), order, elements) -> (elements, dofs rows, weights, centroids, areas)
        self._wall_points = []   # (LocatedPoints, void elements, those of _located_outside), newest last
        self._raster_points = {}   # (n_u, n_v) -> read-only (n_u n_v, 2) pixel centres of field() / display_field()
        self._window_points = {}   # (x centres, y centres bytes) -> read-only window centres of values_on_window
        self._display_bins = {}   # (id(mesh), order, (n_u, n_v)) -> (points, PointBins, point areas) of display_field

    def window_shape(self):
        return (self.window_element_count(),)

    def size_range(self):
        mesh = self.domain.mesh
        lengths = np.linalg.norm(mesh.points[mesh.edges[:, 1]] - mesh.points[mesh.edges[:, 0]], axis=1)
        return float(lengths.min()), float(lengths.max())

    def mesh_arrays(self):
        """{kind, points, triangles, pml_faces}."""
        mesh = self.domain.mesh
        return {'kind': TRIANGLE_MESH, 'points': np.array(mesh.points, dtype=np.float64),
                'triangles': np.array(mesh.triangles, dtype=np.int32),
                'pml_faces': np.array(mesh.pml_faces, dtype=np.uint8)}

    # ---- fields ----
    def field(self, physics, component, plane, native):
        """A raster of 4 pixels per element (within TRIANGLE_FIELD_PIXELS) plus the triangulation."""
        low, high = TRIANGLE_FIELD_PIXELS
        return self._field_data(physics, component, self.view.renderer(physics),
                                int(min(high, max(low, 4 * self.domain.n_elements))), plane)

    def display_field(self, physics, component, max_pixels, plane, mode=None):
        """The raster of field() at max_pixels, each pixel combined with the display nodes inside it by mode
        (display_reduce.reduce_points_into; None = the field's default_reduction)."""
        renderer = self.view.renderer(physics)
        if mode is None:
            mode = default_reduction(self.field_info(physics, component))
        return self._field_data(physics, component, renderer, int(max_pixels), plane, mode)

    def stored_field(self, physics, component, plane, max_pixels, cells):
        """cells: field(); else the raster at max_pixels (FE values at the pixel centres: cell samples, reduction
        'nearest' when a pixel holds several display nodes) with display = display_field's node reduction of the
        same raster (one evaluation)."""
        if cells:
            return self.field(physics, component, plane, False)
        renderer = self.view.renderer(physics)
        return self._field_data(physics, component, renderer, int(max_pixels), plane,
                                default_reduction(self.field_info(physics, component)), samples=True)

    def cut_line_profile(self, physics, component, start, end, plane, interface='', projection='', spec=None):
        """The field (fem_field) at the points of TriangleDomain.line_points by each element's own shape functions; on
        an edge the upper side (line_points.upper_side), beside elements without the field their neighbour. interface:
        the side that this 'interface' selection of spec (None: the session's) names, at the nearest place of its
        outline (NaN at a point that lies on the other side), projection: of the in-plane vector whose x
        component this is."""
        if plane is not None:
            raise ValueError(f'plane={plane!r} needs a 3D model; triangle meshes are 2D')
        check_projection(projection)
        start, end = (tuple(float(value) for value in point) for point in (start, end))
        if start == end:
            raise ValueError(f'the line has zero length (start = end = {start!r}): give distinct points')
        renderer, info = self.view.renderer(physics), self.field_info(physics, component)
        distance, points, _ = self.domain.line_points(start, end)
        if not interface:
            values = self._line_values(renderer, component, start, end)
        else:
            points_read, other_side, normals = self._side_of_line(spec or self.view.spec, interface, distance, points)
            values = self._side_values(renderer, component, points_read)
            if projection:
                partner = self._side_values(renderer, partner_component(component), points_read)
                values, info = projected_part(values, partner, normals, projection), projected_info(info, projection)
            values[other_side] = np.nan
        outside = ~in_window(self.domain.mesh, points)
        values[outside] = np.nan
        centres = np.where(outside[:, None], np.nan, points)
        return LineProfile(physics, component, distance, values, tuple(centres.T.copy()), start, end, info,
                           self.view.time, renderer.time_label(), interface, projection)

    def _line_values(self, renderer, component, start, end):
        """Host float64 (n,) field at the points of line_points, each in its upper element that holds the field."""
        from ..fem.outline_fields import beside_walls
        from ..fem.sampling import Location, evaluate as fem_evaluate
        dofs, coefficients = self.fem_field(renderer, component)
        _, points, location = self.domain.line_points(start, end, dofs.geometry_order)
        if dofs.mesh is not self.domain.mesh:
            return fem_evaluate(dofs, coefficients, points)
        present, _ = self._present_elements(renderer, component, dofs)
        if not present.all():
            location = Location(*beside_walls(dofs.mesh, location.element, location.reference, ~present))
        return fem_evaluate(dofs, coefficients, location=location)

    def _side_values(self, renderer, component, points):
        from ..fem.sampling import evaluate as fem_evaluate
        dofs, coefficients = self.fem_field(renderer, component)
        return fem_evaluate(dofs, coefficients, points)

    def _side_of_line(self, spec, interface, distance, points) -> tuple:
        """(the points moved by SIDE_STEP into the side that an interface selection names, bool: still on the other
        side, outward unit normals) of the points of a line."""
        resolved = self.view.context.resolved_geometry
        side, names, owners, normals = nearest_outline(
            spec, interface, resolved, points, SAMPLE_SPACING * float(distance[1]),
            lambda places: in_window(self.domain.mesh, places))
        moved = side_points(side, normals, points, SIDE_STEP * self.domain.dx)
        elements = self.domain.point_locator().locate(moved).element
        other_side = np.zeros(len(points), dtype=bool)
        for index, name in enumerate(names):
            mine = np.flatnonzero((owners == index) & (elements >= 0))
            members = self._member_elements([name])
            other_side[mine] = members[elements[mine]] != (side == 'inside')
        return moved, other_side, normals

    def fem_field(self, renderer, component, drawn=False):
        """(Lagrange DofMap, host float64 coefficients) of a field of a physics on this triangle mesh, for numbers the
        renderer's one_sided_field (where it has one); drawn: its fem_field, one value per mesh node."""
        if not hasattr(renderer, 'fem_field'):
            raise ValueError(f"field '{component}': a renderer on a triangle mesh must provide fem_field(component) "
                             '-> (Lagrange DofMap, coefficients)')
        read = renderer.fem_field if drawn else getattr(renderer, 'one_sided_field', renderer.fem_field)
        dofs, coefficients = read(component)
        if dofs.family != 'lagrange':
            raise ValueError(f"field '{component}': fem_field must give a Lagrange (P0 / P1 / P2) map, got "
                             f'{dofs.family}')
        coefficients = np.asarray(to_host(coefficients))
        if np.iscomplexobj(coefficients):
            raise ValueError(f"field '{component}': fem_field gave complex coefficients; display fields are real")
        return dofs, coefficients.astype(np.float64, copy=False)

    def _field_data(self, physics, component, renderer, max_pixels, plane, mode=None, samples=False):
        """FieldData of a triangle-mesh field: uniform pixels over the window (at most max_pixels), each the FE value
        at its centre (NaN outside the field's elements), plus the display triangulation with node values (P1 / P2; the
        node means of the drawn field: its nodes stay the same for every field and time);
        with mode each pixel also reduces the display nodes (P0: element centroids) inside it (_node_reduced); with
        samples the centre values stay the values and the reduced raster becomes their display image."""
        if plane is not None:
            raise ValueError(f'plane={plane!r} needs a 3D model; triangle meshes are 2D')
        if max_pixels < 1:
            raise ValueError(f'max_pixels must be >= 1, got {max_pixels}')
        from ..fem.sampling import display_triangulation, evaluate as fem_evaluate, node_values
        dofs, coefficients = self.fem_field(renderer, component)
        x_min, x_max, y_min, y_max = self.domain.physical_extent()
        width, height = x_max - x_min, y_max - y_min
        pixel = math.sqrt(width * height / max_pixels)
        n_u, n_v = max(1, int(width / pixel)), max(1, int(height / pixel))
        if n_u * n_v > max_pixels:   # float rounding guard
            n_u = max(1, max_pixels // n_v)
        points = self._raster_points.get((n_u, n_v))
        if points is None:   # read-only and kept: the domain matches it by identity (no meshgrid, no hash per read)
            x_centres = x_min + (np.arange(n_u) + 0.5) * (width / n_u)
            y_centres = y_min + (np.arange(n_v) + 0.5) * (height / n_v)
            points = _read_only_points(x_centres, y_centres)
            self._raster_points[(n_u, n_v)] = points
            while len(self._raster_points) > KEPT_RASTERS:
                self._raster_points.pop(next(iter(self._raster_points)))
        location = self._located_outside(renderer, component, dofs, points)
        values = fem_evaluate(dofs, coefficients, points, location=location).reshape(n_u, n_v)
        elements = self._element_means(renderer, component, dofs, coefficients)
        triangulation = active = None
        if dofs.order > 0:   # node values = the coefficients: locating the nodes of a graded mesh took seconds
            dofs, coefficients = self.fem_field(renderer, component, drawn=True)
            key = (id(dofs.mesh), dofs.order)
            if key not in self._display_triangulations:   # the mesh lives as long as this access (domain)
                nodes, triangles = display_triangulation(dofs.mesh, dofs.order)
                nodes, triangles = np.array(nodes, dtype=np.float64), np.array(triangles, dtype=np.int32)
                nodes.setflags(write=False)
                triangles.setflags(write=False)
                self._display_triangulations[key] = (nodes, triangles)
            triangulation = (*self._display_triangulations[key],
                             np.asarray(node_values(dofs, coefficients), dtype=np.float32))
            active = self._active_of(renderer, component, dofs, key)
        info = self.field_info(physics, component)
        field_data = FieldData(physics, component, np.ascontiguousarray(values, dtype=np.float32),
                               (x_min, x_max, y_min, y_max), info, self.view.time, renderer.time_label(),
                               mesh=self.domain.mesh_name, triangulation=triangulation, active_triangles=active,
                               elements=elements)
        if mode is None:
            return field_data
        reduced, reduction = self._node_reduced(values, dofs, coefficients, triangulation, (n_u, n_v), mode,
                                                info.signed)
        shown = replace(field_data, values=np.ascontiguousarray(reduced, dtype=np.float32), reduction=reduction)
        if not samples:
            return shown
        if reduction is None:   # no pixel holds several nodes: the samples are the image
            return field_data
        return replace(field_data, reduction=replace(reduction, mode='nearest'), display=shown)

    def _element_values(self, renderer, component, elements):
        dofs, coefficients = self.fem_field(renderer, component)
        rows = np.asarray(dofs.element_position)[elements]
        rows = rows[rows >= 0]
        return coefficients[dofs.element_dofs[rows]], lambda row: dofs.dof_points()[dofs.element_dofs[rows[row]]]

    def _element_means(self, renderer, component, dofs, coefficients):
        """FieldData.elements: the mean of the FE field over each window element that holds it (degree-4 rule, as the
        derived values), from the element's own coefficients."""
        mesh = dofs.mesh
        held, _known = self._present_elements(renderer, component, dofs)
        held = held & (np.asarray(mesh.pml_faces) == 0)
        key = (id(mesh), dofs.order, dofs.geometry_order, np.packbits(held).tobytes())
        grid = self._element_grids.get(key)
        if grid is None:
            from ..fem.elements import element_geometry, lagrange_values
            from ..fem.quadrature import triangle_rule
            rule, elements = triangle_rule(4), np.flatnonzero(held)
            geometry = element_geometry(mesh, elements, rule.points, 2)
            weights = rule.weights[None, :] * geometry.determinant   # (m, points)
            areas = weights.sum(axis=1)
            weights /= areas[:, None]
            centroids = np.einsum('mq,mqc->mc', weights, geometry.points)
            for array in (areas, centroids):
                array.setflags(write=False)
            grid = self._element_grids[key] = (elements, weights @ lagrange_values(dofs.order, rule.points), centroids,
                                               areas)
            while len(self._element_grids) > KEPT_RASTERS:
                self._element_grids.pop(next(iter(self._element_grids)))
        elements, weights, centroids, areas = grid
        local = coefficients[dofs.element_dofs[np.asarray(dofs.element_position)[elements]]]
        return ElementValues(np.einsum('mn,mn->m', weights, local).astype(np.float32), centroids, areas)

    def _present_elements(self, renderer, component, dofs):
        """(bool per element: the field is there, False when nothing tells): the renderer's field_elements within the
        elements of the field's own dof map."""
        read = getattr(renderer, 'field_elements', None)
        elements = None if read is None else read(component)
        covered = np.asarray(dofs.element_position) >= 0
        if elements is None:
            return covered, not covered.all()
        return covered & np.asarray(elements, dtype=bool), True

    def _active_of(self, renderer, component, dofs, key):
        """FieldData.active_triangles of a display triangulation (kept under its key while the elements stay); None:
        not known."""
        elements, known = self._present_elements(renderer, component, dofs)
        if not known:
            return None
        kept = self._active_triangles.get(key)
        if kept is None or not np.array_equal(kept[0], elements):
            active = np.tile(elements, 1 if dofs.order == 1 else 4)   # the order of fem.sampling.display_triangulation
            active.setflags(write=False)
            kept = self._active_triangles[key] = elements, active
        return kept[1]

    def _node_reduced(self, values, dofs, coefficients, triangulation, shape, mode, signed):
        """(raster combined per pixel with the display nodes inside it (P0: the element centroids, their element
        values) by display_reduce.reduce_points_into ('mean': weighted by the area each node stands for, a third of
        its display triangles', P0 the element areas), DisplayReduction when a pixel holds more than one node)."""
        from ..fem.sampling import evaluate as fem_evaluate
        key = (id(dofs.mesh), dofs.order, shape)
        cached = self._display_bins.get(key)
        if cached is None:   # node positions are fixed: bin them once per raster
            mesh_points = np.asarray(dofs.mesh.points, dtype=np.float64)
            if triangulation is not None:
                points, triangles = triangulation[0], np.asarray(triangulation[1])
            else:
                triangles = np.asarray(dofs.mesh.triangles)
                points = mesh_points[triangles].mean(axis=1)
                points.setflags(write=False)   # kept: the domain remembers its location by identity
            corners = (points if triangulation is not None else mesh_points)[triangles]
            areas = 0.5 * np.abs((corners[:, 1, 0] - corners[:, 0, 0]) * (corners[:, 2, 1] - corners[:, 0, 1])
                                 - (corners[:, 2, 0] - corners[:, 0, 0]) * (corners[:, 1, 1] - corners[:, 0, 1]))
            if triangulation is not None:   # lumped: a third of each display triangle to each of its nodes
                areas = np.bincount(triangles.ravel(), weights=np.repeat(areas / 3.0, 3), minlength=len(points))
            cached = self._display_bins[key] = (points, point_bins(points, self.domain.physical_extent(), shape),
                                                areas)
            while len(self._display_bins) > KEPT_RASTERS:
                self._display_bins.pop(next(iter(self._display_bins)))
        points, bins, areas = cached
        if triangulation is not None:
            point_values = triangulation[2]
        else:
            point_values = fem_evaluate(dofs, coefficients, points, location=self._located(dofs, points))
        x_min, x_max, y_min, y_max = self.domain.physical_extent()
        reduced = reduce_points_into(values, point_values, bins, mode, signed, areas,
                                     (x_max - x_min) * (y_max - y_min) / (shape[0] * shape[1]))
        unit = 'nodes' if triangulation is not None else 'elements'
        return reduced, pixel_reduction(mode, (bins.most,), unit, exact=False)

    # ---- derived values ----
    def evaluate(self, compiled, selection, operation, point, earlier, allowed=None):
        """Degree-4 quadrature samples of the window elements (or the selected ones, by centroid as the build masks):
        mean / integral weighted by w det J (axisymmetric: x ring_angle r), max / min over the samples, 'at' the value
        at the point; every reduction but 'at' also over the mirror images of the selection (the unfolded model,
        FieldAccess._mirror_images). Fields that jump at a material outline keep their sides (fem_field). Not yet:
        interface selections."""
        view = self.view
        if interface_selection(view.spec, selection) is not None:
            raise ValueError('interface selections are not evaluated on triangle meshes yet')
        if operation == 'at':
            return self._point_value(compiled, point, operation, earlier)
        elements = self.selected_elements(selection)
        if not elements.any():
            raise ValueError(f'selection {list(selection)} covers no element of the physical window')
        samples, located = self.domain.quadrature_located(4, elements)
        points = np.column_stack([samples.x, samples.y])
        namespace = self._namespace(compiled.names, points, earlier, located)
        images = self._mirror_images(compiled.names, self._touched_faces(elements), operation, earlier)
        drawn_and_images = [_evaluated(compiled, sample_namespace, len(points))
                            for sample_namespace in [namespace] + images.namespaces(namespace)]
        values = drawn_and_images[0]
        if operation in ('max', 'min'):
            pick = np.argmax if operation == 'max' else np.argmin
            places = [int(pick(array)) for array in drawn_and_images]
            extremes = [float(array[place]) for array, place in zip(drawn_and_images, places)]
            best = int(pick(extremes))
            self.extreme_position = points[places[best]].tolist
            return extremes[best]
        weights = samples.weight
        if view._has_axisymmetric_solver(compiled.names):
            weights = weights * view._ring_angle(compiled.names) * samples.x   # (r, z): x = r from the window's x_lo edge
        if operation == 'exceeded_level':
            level, count = level_of(np.concatenate(drawn_and_images), np.concatenate(
                [images.unchanged * weights] + [weights] * (len(drawn_and_images) - 1)), allowed, np)
            self.level_cells = count * np.count_nonzero(elements) / len(points)
            return level
        integral = images.unchanged * float(np.sum(values * weights))   # the unfolded integral
        integral += sum(float(np.sum(array * weights)) for array in drawn_and_images[1:])
        if operation == 'mean':
            return integral / (images.count * float(np.sum(weights)))
        if operation == 'integral':
            return integral
        if point:
            return mode_volume_ratio(integral, self._point_value(compiled, point, operation, earlier))
        self.largest_corner = self._sharp_corner(compiled.names, located.location.element[int(np.argmax(values))])
        return mode_volume_ratio(integral, float(max(array.max() for array in drawn_and_images)))

    def _sharp_corner(self, names, element):
        """(x, y) [m] of the corner of `element` at which an outline where a field of `names` jumps turns by more than
        SHARP_TURN (a chord of a followed curve turns less) or meets another one; None without."""
        view, mesh = self.view, self.domain.mesh
        cut = np.zeros(mesh.n_edges, dtype=bool)
        for physics, field_name in {view._field_names[name] for name in names if name in view._field_names}:
            if view._physics_view(physics) is view:
                outline = getattr(view.renderer(physics), 'outline_cut', lambda component: None)(field_name)
                cut |= False if outline is None else outline
        edges = np.flatnonzero(cut)
        for node in mesh.triangles[element].tolist():
            ends = mesh.edges[edges]
            held = np.any(ends == node, axis=1)
            curves = mesh.edge_curve[edges[held]]
            if np.count_nonzero(held) < 2 or (curves[0] >= 0 and np.all(curves == curves[0])):
                continue
            directions = mesh.points[np.sum(ends[held], axis=1) - node] - mesh.points[node]
            directions /= np.hypot(*directions.T)[:, None]
            if len(directions) > 2 or directions[0] @ directions[1] > -math.cos(SHARP_TURN):
                return tuple(float(value) for value in mesh.points[node])
        return None

    def _point_value(self, compiled, point, operation, earlier) -> float:
        """Value at point object `point`; on an outline where the expression jumps, the side of larger magnitude (a
        warning gives them)."""
        from ..fem.sampling import LocatedPoints
        xy = self._point_xy(point)
        value = float(self._values(compiled, np.array([xy]), earlier)[0])
        holding = self.domain.point_locator().holding(xy)
        sides = self._point_sides(compiled.names, holding.element, self.domain.mesh.element_edges)
        if len(sides) < 2:
            return value
        values = self._values(compiled, np.repeat([xy], len(holding.element), axis=0), earlier, LocatedPoints(holding))
        return self._side_value(values, sides, operation, point, value)

    def _values(self, compiled, points, earlier, location=None):
        """float64 (n,) values of the compiled expression at (n, 2) points [m] of this triangle mesh (location: their
        fem LocatedPoints, reused for this mesh's fields)."""
        return _evaluated(compiled, self._namespace(compiled.names, points, earlier, location), len(points))

    def _namespace(self, names, points, earlier, location=None):
        """Evaluation namespace at (n, 2) points [m]: the mesh-free names, x / y and the fields (host float64)."""
        view = self.view
        namespace = view._plain_namespace(names, earlier)
        for axis, name in enumerate(('x', 'y')):
            if name in names:
                namespace[name] = points[:, axis]
        states = {}
        for name in names:
            if name in namespace or name not in view._field_names:
                continue
            physics, field_name = view._field_names[name]
            source = view._physics_view(physics)
            namespace[name] = source.access.values_at(physics, field_name, points,
                                                      location if source is view else None, states)
        return namespace

    def values_at(self, physics, field_name, points, location, states):
        """FE evaluation (at the quadrature LocatedPoints when given: geometry order 2 fields, and order 1 fields when no
        sample lies in a curved element, where the P2 map is the affine one; else located anew)."""
        from ..fem.elements import curved_elements
        from ..fem.sampling import evaluate as fem_evaluate
        renderer = self.view.renderer(physics)
        dofs, coefficients = self.fem_field(renderer, field_name)
        mesh = self.domain.mesh
        if location is not None and (dofs.geometry_order == 2 or (   # quadrature_located's order 2 map
                dofs.mesh is mesh and not curved_elements(mesh)[location.location.element].any())):
            return fem_evaluate(dofs, coefficients, location=location)
        return fem_evaluate(dofs, coefficients, points,
                            location=self._located_outside(renderer, field_name, dofs, points))

    def values_on_window(self, target, physics, field_name, states):
        """FE evaluation at the window centres of a Cartesian 2D tensor target."""
        from ..fem.sampling import evaluate as fem_evaluate
        x_centres, y_centres = target.cartesian_centres(f"field '{physics}.{field_name}' on a triangle mesh")
        renderer = self.view.renderer(physics)
        dofs, coefficients = self.fem_field(renderer, field_name)
        x_centres = np.ascontiguousarray(x_centres, dtype=np.float64)
        y_centres = np.ascontiguousarray(y_centres, dtype=np.float64)
        key = (x_centres.tobytes(), y_centres.tobytes())   # the 1D centres: cheap to key, unlike the raster
        points = self._window_points.get(key)
        if points is None:
            points = _read_only_points(x_centres, y_centres)
            self._window_points[key] = points
            while len(self._window_points) > KEPT_RASTERS:
                self._window_points.pop(next(iter(self._window_points)))
        values = fem_evaluate(dofs, coefficients, points,
                              location=self._located_outside(renderer, field_name, dofs, points))
        return target.domain.xp.asarray(values.reshape(len(x_centres), len(y_centres)), dtype=DTYPE)

    def _located(self, dofs, points):
        """The domain's remembered LocatedPoints of points (basis shared across fields and reads); None (evaluate
        locates anew) for a dof map on another mesh."""
        return self.domain.located(points, dofs.geometry_order) if dofs.mesh is self.domain.mesh else None

    def _located_outside(self, renderer, component, dofs, points):
        """_located, but a point on the wall of the elements without this field (outline_void) in the element beside
        them: on a wall either one may be found, and the empty one reads 0."""
        located = self._located(dofs, points)
        void = outline_void(renderer, component) if located is not None else None
        if void is None:
            return located
        for held in self._wall_points:
            if held[0] is located and held[1] is void:
                return held[2]
        from ..fem.outline_fields import beside_walls
        from ..fem.sampling import LocatedPoints, Location
        location = located.location
        moved = Location(*beside_walls(dofs.mesh, location.element, location.reference, void))
        result = located if moved.element is location.element else LocatedPoints(moved)
        self._wall_points = [*self._wall_points[1 - KEPT_RASTERS:], (located, void, result)]
        return result

    def _point_xy(self, point):
        """(x, y) [m] of point object `point` (the 'at' and mode_volume point)."""
        if not point:
            raise ValueError("operation 'at' over fields needs a point object (DerivedValueSpec.point)")
        return self.view.context.point(point)

    def _member_elements(self, names):
        """By centroid (triangle_meshing.element_masks, the build-mask rule)."""
        from .triangle_meshing import element_masks
        mesh = self.domain.mesh
        selected = np.zeros(mesh.n_elements, dtype=bool)
        for mask in element_masks(self.view.context.resolved_geometry, names, mesh.window, mesh.centroids()).values():
            selected |= mask
        return selected

    def _touched_faces(self, elements):
        """Outer faces with a tagged boundary edge of a selected element (mirror faces carry no PML ring, so their
        edges are on the window edge)."""
        mesh = self.domain.mesh
        touched = set()
        for face in FACES_3D[:4]:
            owners = mesh.edge_elements[self.domain.edge_tag(face)].ravel()
            owners = owners[owners >= 0]
            if owners.size and bool(elements[owners].any()):
                touched.add(face)
        return touched
