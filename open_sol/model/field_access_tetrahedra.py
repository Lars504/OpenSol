"""TetrahedraAccess: the FieldAccess of tetrahedron-mesh Session views (renderers provide
sample(component, points); host numpy reads on the mesh's sample lattice, quadrature-point derived values). Lines
are read at their own points (TetrahedronDomain.line_points)."""
import math
from dataclasses import replace

import numpy as np

from ..core.constants import FACES_3D, TETRAHEDRON_MESH
from ..fem.domain3d import SAMPLES_PER_LONGEST_SIDE, cut_sample_counts
from .exceeded_level import level_of
from .field_access import ElementAccess, cut_plane, evaluated_points as _evaluated, mode_volume_ratio
from .field_data import COORDINATE_AXES, PLANE_AXES, FieldData, LineProfile, VolumeData
from .interface_sampling import interface_selection

# evaluate(): quadrature degree (27 points per element: exact for |E|^2 of quadratic Nedelec elements) and elements per
# renderer sample call (bounds the (points, 20, 3) basis temporaries of a sample)
TETRAHEDRA_DERIVED_DEGREE = 4
TETRAHEDRA_DERIVED_CHUNK = 2048


class TetrahedraAccess(ElementAccess):
    """Tetrahedron meshes: cuts and volumes sampled by the renderer on the mesh's sample lattice, lines at their own
    points; derived values at quadrature points of the window elements."""

    def window_shape(self):
        """The sample lattice (the cells of its 3D reads)."""
        return tuple(len(centres) for centres in self.domain.sample_centres)

    def size_range(self):
        return self.domain.edge_range

    def mesh_arrays(self):
        """{kind, points, tets}."""
        return {'kind': TETRAHEDRON_MESH, 'points': np.array(self.domain.mesh.points, dtype=np.float64),
                'tets': np.array(self.domain.mesh.tets, dtype=np.int32)}

    # ---- fields ----
    def field(self, physics, component, plane, native):
        return self._field_data(physics, component, self.view.renderer(physics), plane)

    def display_field(self, physics, component, max_pixels, plane, mode=None):
        """The sample-lattice cut (nothing to reduce); never at Session.cut_samples: live frames read it at every
        update."""
        return self._field_data(physics, component, self.view.renderer(physics), plane)

    def stored_field(self, physics, component, plane, max_pixels, cells):
        """The sample-lattice cut, as field(), with its picture at Session.cut_samples as FieldData.display."""
        return self.with_picture(self._field_data(physics, component, self.view.renderer(physics), plane))

    def canvas_field(self, physics, component, plane, max_cells, samples=False):
        """The cut at Session.cut_samples; samples: stored_field."""
        if samples:
            return self.stored_field(physics, component, plane, max_cells, True)
        return self.sampled_cut(physics, component, plane, self.view.cut_samples)

    def sampled_cut(self, physics, component, plane, samples):
        """The cut of field(), in the same plane, at `samples` points along the longest window side; the lattice where
        that has as many (None: the lattice)."""
        renderer = self.view.renderer(physics)
        field_data = self._field_data(physics, component, renderer, plane)
        return field_data if not self._finer(samples) else self._resampled(field_data, renderer, samples)

    def lacks_picture(self, field_data) -> bool:
        samples = self.view.cut_samples
        if not self._finer(samples) or field_data.unfolded:
            return False
        counts = dict(zip(COORDINATE_AXES, cut_sample_counts(self._sizes(), samples)))
        held = field_data.display
        return held is None or any(count < counts[axis] for count, axis in zip(held.values.shape, field_data.axes))

    def with_picture(self, field_data):
        """field_data (the drawn part, on the lattice) with a display image at Session.cut_samples, unless it has one
        of as many points. The plane is that of the values: results and picture show the same cut."""
        if not self.lacks_picture(field_data):
            return field_data
        renderer = self.view.renderer(field_data.physics)
        return replace(field_data, display=self._resampled(field_data, renderer, self.view.cut_samples))

    def _sizes(self) -> tuple:
        return self.domain.size_x, self.domain.size_y, self.domain.size_z

    @staticmethod
    def _finer(samples) -> bool:
        return samples is not None and samples > SAMPLES_PER_LONGEST_SIDE

    def _resampled(self, field_data, renderer, samples):
        """FieldData of the plane of field_data at `samples` points along the longest window side."""
        axis, position = field_data.plane
        axis = COORDINATE_AXES.index(axis)
        index = int(np.argmin(np.abs(self.domain.sample_centres[axis] - position)))
        chunks, shape = self.domain.cut_points(axis, index, samples)
        values = np.empty(shape[0] * shape[1], dtype=np.float32)
        start = 0
        for points in chunks:
            values[start:start + len(points)] = renderer.sample(field_data.component, points)
            start += len(points)
        return replace(field_data, values=values.reshape(shape), display=None)

    def _plane(self, renderer, component, axis, index) -> np.ndarray:
        """Host float32 (n_u, n_v) samples of the lattice plane normal to axis ('x' | 'y' | 'z') at lattice index
        `index` (NaN outside the elements)."""
        if not hasattr(renderer, 'sample'):
            raise ValueError(f"field '{component}': a renderer on a tetrahedron mesh must provide sample(component, "
                             'points)')
        points, shape = self.domain.sample_plane(COORDINATE_AXES.index(axis), index)   # read-only, kept per plane
        values = np.asarray(renderer.sample(component, points), dtype=np.float64)
        return values.reshape(shape).astype(np.float32)

    def _field_data(self, physics, component, renderer, plane):
        """FieldData of a tetrahedron-mesh field: the sample-lattice cut normal to plane[0] at the lattice centre
        nearest plane[1] [m] (None = mid-height z), uniform pixels over the window plane."""
        axis, position = cut_plane(plane, self.domain.size_z)
        centres = self.domain.sample_centres[COORDINATE_AXES.index(axis)]
        index = int(np.argmin(np.abs(centres - float(position))))
        values = self._plane(renderer, component, axis, index)
        extent = self.domain.physical_extent()   # (x0, x1, y0, y1, z0, z1)
        u_index, v_index = (COORDINATE_AXES.index(name) for name in PLANE_AXES[axis])
        return FieldData(physics, component, values, (extent[2 * u_index], extent[2 * u_index + 1],
                                                      extent[2 * v_index], extent[2 * v_index + 1]),
                         self.field_info(physics, component), self.view.time, renderer.time_label(),
                         plane=(axis, float(centres[index])), axes=PLANE_AXES[axis], mesh=self.domain.mesh_name)

    def segment_profile(self, physics, component, start, end, sampling):
        """The solution at the points of TetrahedronDomain.line_points: each element's own shape functions, on a face
        the upper side; NaN outside the window and the mesh. sampling changes nothing here."""
        renderer = self.view.renderer(physics)
        distance, points = self.domain.line_points(start, end)
        values = np.array(renderer.sample(component, points), dtype=np.float64)
        centres = np.where(self.domain.mesh.in_window(points)[:, None], points, np.nan)
        values[np.isnan(centres[:, 0])] = np.nan
        return LineProfile(physics, component, distance, values, tuple(centres.T.copy()), start, end,
                           self.field_info(physics, component), self.view.time, renderer.time_label())

    def cut_line_profile(self, physics, component, start, end, plane, interface='', projection='', spec=None):
        """segment_profile along the line, at exactly the position of the plane (the cuts of field() lie on the nearest
        lattice plane); no interface (2D models only)."""
        if interface:
            self._unsupported('the side of an interface selection along a line')
        axis, position = cut_plane(plane, self.domain.size_z)
        ends = []
        for point in (start, end):
            coordinates = dict(zip(PLANE_AXES[axis], point), **{axis: position})
            ends.append(tuple(float(coordinates[name]) for name in COORDINATE_AXES))
        return self.segment_profile(physics, component, *ends, 'nearest')

    def volume(self, physics, component):
        """The sample lattice, one z plane at a time."""
        renderer = self.view.renderer(physics)
        window_shape = self.window_shape()
        values = np.empty(window_shape, dtype=np.float32)
        for layer in range(window_shape[2]):
            values[:, :, layer] = self._plane(renderer, component, 'z', layer)
        centres = tuple(np.array(axis_centres) for axis_centres in self.domain.sample_centres)
        return VolumeData(physics, component, values, centres, self.field_info(physics, component), self.view.time,
                          renderer.time_label())

    def cut_centers(self, axis):
        return tuple(float(value) for value in self.domain.sample_centres[COORDINATE_AXES.index(axis)])

    def _element_values(self, renderer, component, elements):
        if hasattr(renderer, 'node_values'):
            return renderer.node_values(component, elements)
        centres = self.domain.host_centroids(clamp_to_physical=False)[elements]
        values = np.asarray(renderer.sample(component, centres), dtype=np.float64)
        return values[:, None], lambda row: centres[row:row + 1]

    def _cut_misses(self, held, plane):
        axis, position = cut_plane(plane, self.domain.size_z)
        index = COORDINATE_AXES.index(axis)
        nearest = int(np.argmin(np.abs(self.domain.sample_centres[index] - float(position))))
        elements, _ = self.domain.locate(self.domain.sample_plane(index, nearest)[0])   # as _plane: remembered
        return not held[elements[elements >= 0]].any()

    # ---- derived values ----
    def evaluate(self, compiled, selection, operation, point, earlier, allowed=None):
        """The expression at degree-TETRAHEDRA_DERIVED_DEGREE quadrature points of the window elements (or the
        selected ones, build-mask rule) through the renderers' sample(component, points), in element chunks: mean /
        integral weighted by w |det J| (curved elements: of their P2 map at every point, whatever map the physics
        uses), max / min over the points, 'at' the value at the point; every reduction but 'at' also over the mirror
        images of the selection (the unfolded model, FieldAccess._mirror_images). Not yet: interface selections, fields
        of physics on other meshes."""
        from ..fem.curved3d import curved_geometry
        from ..fem.elements3d import tetrahedron_geometry
        from ..fem.quadrature3d import tetrahedron_rule
        if interface_selection(self.view.spec, selection) is not None:
            raise ValueError('interface selections are not evaluated on tetrahedron meshes yet')
        if operation == 'at':
            return self._point_value(compiled, point, operation, earlier)
        elements = np.flatnonzero(self.selected_elements(selection))
        if elements.size == 0:
            raise ValueError(f'selection {list(selection)} covers no element of the physical window')
        images = self._mirror_images(compiled.names, self._touched_faces(elements), operation, earlier)
        wants_extreme = operation in ('max', 'min') or (operation == 'mode_volume' and not point)
        rule = tetrahedron_rule(TETRAHEDRA_DERIVED_DEGREE)
        curved = self.domain.mesh.curved_elements() if self.domain.mesh.curved else None
        smallest = operation == 'min'
        extreme, integral, volume = (math.inf if smallest else -math.inf), 0.0, 0.0
        place, samples = None, []   # point of the extreme; (values, weights) of exceeded_level
        for start in range(0, elements.size, TETRAHEDRA_DERIVED_CHUNK):
            chunk = elements[start:start + TETRAHEDRA_DERIVED_CHUNK]
            geometry = tetrahedron_geometry(self.domain.mesh, chunk)
            weights = np.abs(geometry.determinant)[:, None] * rule.weights[None, :]
            points = geometry.points(rule.points)
            if curved is not None:
                rows = np.flatnonzero(curved[chunk])
                if rows.size:   # the P2 map (det J is cubic: volumes exact at this degree)
                    bent = curved_geometry(self.domain.mesh, chunk[rows], rule.points)
                    weights[rows] = np.abs(bent.determinant) * rule.weights[None, :]
                    points[rows] = bent.points(rule.points)
            weights, points = weights.ravel(), points.reshape(-1, 3)
            namespace = self._namespace(compiled.names, points, earlier)
            values = _evaluated(compiled, namespace, len(points))
            missing = int(np.isnan(values).sum())
            if missing:
                raise ValueError(f'{missing} quadrature points of the tetrahedron mesh evaluate to NaN (point location '
                                 'missed their element, or the expression is undefined there)')
            image_values = [_evaluated(compiled, image, len(points)) for image in images.namespaces(namespace)]
            if wants_extreme:   # the drawn part and its mirror images (the unfolded extreme)
                for array in [values] + image_values:
                    index = int(array.argmin() if smallest else array.argmax())
                    if (array[index] < extreme) if smallest else (array[index] > extreme):
                        extreme, place = float(array[index]), points[index].tolist()
            if operation == 'exceeded_level':
                samples += [(values, images.unchanged * weights)] + [(array, weights) for array in image_values]
                continue
            integral += images.unchanged * float(np.sum(values * weights))   # the unfolded integral
            integral += sum(float(np.sum(array * weights)) for array in image_values)
            volume += float(np.sum(weights))
        if operation in ('max', 'min'):
            self.extreme_position = lambda: place
            return extreme
        if operation == 'exceeded_level':
            level, count = level_of(*(np.concatenate(part) for part in zip(*samples)), allowed, np)
            self.level_cells = count / len(rule.weights)
            return level
        if operation == 'mean':
            return integral / (images.count * volume)
        if operation == 'integral':
            return integral
        return mode_volume_ratio(integral, self._point_value(compiled, point, operation, earlier) if point else extreme)

    def _point_value(self, compiled, point, operation, earlier) -> float:
        """Value at point object `point`; on an outline where the expression jumps, the side of larger magnitude (a
        warning gives them)."""
        from ..fem.outline_fields import holding_elements
        points = np.array([self._point_xyz(point)])
        value = float(self._values(compiled, points, earlier)[0])
        element, reference = self.domain.locate(points)
        if element[0] < 0:
            return value
        mesh = self.domain.mesh
        _, elements, references = holding_elements(mesh, element, reference)
        sides = self._point_sides(compiled.names, elements, mesh.element_faces) if len(elements) > 1 else []
        if len(sides) < 2:
            return value
        values = self._values(compiled, np.repeat(points, len(elements), axis=0), earlier, (elements, references))
        return self._side_value(values, sides, operation, point, value)

    def _values(self, compiled, points, earlier, located=None):
        """float64 (n,) values of the compiled expression at (n, 3) points [m] of this tetrahedron mesh: x / y / z and
        the fields of its physics by renderer.sample (NaN outside the mesh); located: (elements, reference) to read
        them in."""
        return _evaluated(compiled, self._namespace(compiled.names, points, earlier, located), len(points))

    def _namespace(self, names, points, earlier, located=None):
        """Evaluation namespace at (n, 3) points [m]: the mesh-free names, x / y / z and the fields (host float64)."""
        view = self.view
        namespace = view._plain_namespace(names, earlier)
        for axis, name in enumerate(COORDINATE_AXES):
            if name in names:
                namespace[name] = points[:, axis]
        for name in names:
            if name in namespace or name not in view._field_names:
                continue
            physics, field_name = view._field_names[name]
            if view._physics_view(physics) is not view:
                raise ValueError(f"field '{name}': derived values on a tetrahedron mesh read the fields of its own "
                                 'physics only (no cross-mesh transfers to tetrahedra)')
            renderer = view.renderer(physics)
            sided = {'located': located} if located is not None and hasattr(renderer, 'outline_cut') else {}
            namespace[name] = np.asarray(renderer.sample(field_name, points, **sided), dtype=np.float64)
        return namespace

    def values_at(self, physics, field_name, points, location, states):
        """float64 (n,) renderer.sample values of a field of a physics on this mesh at (n, 3) points [m] (NaN outside
        the mesh); ValueError for 2D points (no cross-mesh transfers from tetrahedra) or a physics on another mesh."""
        view = self.view
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"field '{physics}.{field_name}': a tetrahedron mesh reads (n, 3) points, got "
                             f'{points.shape} (no transfers to other meshes)')
        if view._physics_view(physics) is not view:
            raise ValueError(f"field '{physics}.{field_name}': physics '{physics}' is not on this tetrahedron mesh")
        renderer = view.renderer(physics)
        if not hasattr(renderer, 'sample'):
            raise ValueError(f"field '{physics}.{field_name}': a renderer on a tetrahedron mesh must provide "
                             'sample(component, points)')
        return np.asarray(renderer.sample(field_name, np.ascontiguousarray(points)), dtype=np.float64)

    def _point_xyz(self, point):
        """(x, y, z) [m] of point object `point` in a 3D model (the 'at' and mode_volume point)."""
        if not point:
            raise ValueError("operation 'at' over fields needs a point object (DerivedValueSpec.point)")
        return self.view.context.point_position(point)

    def _member_elements(self, names):
        """Majority per mesher volume (tetrahedral_meshing.element_membership, the build-mask rule)."""
        from .tetrahedral_meshing import element_membership
        mesh = self.domain.mesh
        resolved = self.view.context.resolved_geometry
        selected = np.zeros(mesh.n_elements, dtype=bool)
        for name in names:
            selected |= element_membership(mesh, name, resolved)
        return selected

    def _touched_faces(self, elements):
        """Outer faces holding a boundary face of one of the elements (int indices); mirror faces carry no PML shell,
        so their face tags lie on the window plane."""
        mesh = self.domain.mesh
        selected = np.zeros(mesh.n_elements, dtype=bool)
        selected[elements] = True
        touched = set()
        for face in FACES_3D:
            owners = mesh.face_elements[mesh.face_tags[face], 0]
            if owners.size and bool(selected[owners].any()):
                touched.add(face)
        return touched
