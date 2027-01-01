"""FieldAccess: the grid-kind part of the Session reads of one mesh view (fields, cuts, profiles, volumes, derived-value
reductions), implemented per kind by field_access_tensor, field_access_triangles and field_access_tetrahedra."""
import itertools
import math
from dataclasses import dataclass, replace

import numpy as np

from ..core.backend import array_module_of
from ..core.mirror import field_parity, field_plane_signs, image_sign, mirror_faces
from ..core.model_check import model_check_of
from .field_data import COORDINATE_AXES, PLANE_AXES
from .geometry import GEOMETRY_KINDS, expand_entities, resolve_parts
from .schema import INTERFACE_VARIABLES
from .spec import OUTER_FACES_3D, PART_SEPARATOR, RESERVED_ENTITY_NAMES

DISPLAY_MAX_PIXELS = 250_000   # Session.display_field default (also the canvas fallback)
SHARP_TURN = math.radians(30.0)   # of an outline at a mesh node: a corner, no bend followed by chords
_PHASE_PARITY_PREFIX = 'phase_'   # = core.mirror's FieldInfo.parity prefix of phasor arguments


@dataclass(frozen=True, eq=False)
class MirrorImages:
    """The `count` = 2^k images of an expression over the k mirror planes a selection touches (the drawn part
    included): `unchanged` of them equal the drawn part, `changes` the others as ({field: phase} to negate,
    {name: plane position [m] to reflect about, None = negate})."""
    count: int
    unchanged: int
    changes: tuple

    def namespaces(self, namespace) -> list:
        """Namespaces of the changed images of `namespace` (an array per name, or a 3D plane of them)."""
        images = []
        for negated, reflected in self.changes:
            image = dict(namespace)
            for name, phase in negated.items():
                image[name] = _negated(namespace[name], phase)
            for name, position in reflected.items():
                image[name] = -namespace[name] if position is None else 2.0 * position - namespace[name]
            images.append(image)
        return images


def _negated(value, phase):
    """The odd image of a field value: -value; a phase [rad] gains pi instead (wrapped to (-pi, pi])."""
    if not phase:
        return -value
    if isinstance(value, (int, float, np.number)):
        value = float(value)
        return value - math.pi if value > 0 else value + math.pi
    xp = array_module_of(value)
    return xp.where(value > 0, value - math.pi, value + math.pi)


class FieldAccess:
    """Grid-kind part of the reads of one Session mesh view; `view` (that Session or mesh view) gives renderers,
    solvers, spec, context and the mesh-free namespace. Session checks the arguments and picks the view, then calls
    here; a read the kind lacks raises ValueError."""
    largest_corner = None   # (x, y) [m] of the sharp corner that holds the maximum of the last mode_volume (triangles)
    extreme_position = None   # () -> [x, y(, z)] [m] of the sample that held the last 'max' / 'min', in the drawn part
    level_cells = None   # mesh cells in the allowed part of the last 'exceeded_level' (exceeded_level.FEW_CELLS)

    def __init__(self, view):
        self.view = view
        self.domain = view.domain
        self.domain_map = view.domain_map

    def field_info(self, physics, component):
        """FieldInfo of what is read now: with the scale of a shown mode (Session.show_mode_of)."""
        info = self.view.renderer(physics).field_info(component)
        scale = self.view.shown_modes.get(physics)
        reference = '' if scale is None else scale.reference_of(component)
        return replace(info, normalised=reference) if reference else info

    def _unsupported(self, what):
        raise ValueError(f'{what} is not available on a {self.domain.grid_kind} mesh')

    # ---- description ----
    def window_shape(self) -> tuple:
        """Window cells (wx, wy(, wz)); a triangle mesh: (window elements,); a tetrahedron mesh: its sample lattice."""
        raise NotImplementedError

    def size_range(self) -> tuple:
        """(dx_min, dx_max) [m]: physical cell lengths, on element meshes the element edge lengths."""
        raise NotImplementedError

    def mesh_record(self) -> dict:
        """{kind, shape (cells incl. padding; None on element meshes), elements (element meshes, else None), cells,
        window_cells} of Session.mesh_records."""
        raise NotImplementedError

    def mesh_arrays(self) -> dict:
        """Host arrays of this mesh for meshes.npz (Session.mesh_arrays)."""
        raise NotImplementedError

    # ---- fields ----
    def field(self, physics, component, plane, native):
        """FieldData on the native cells (Session.field)."""
        raise NotImplementedError

    def display_field(self, physics, component, max_pixels, plane, mode=None):
        """FieldData on a uniform display grid of at most max_pixels pixels (Session.display_field; mode: the
        viz.display_reduce reduction, None = the field's default_reduction)."""
        raise NotImplementedError

    def stored_field(self, physics, component, plane, max_pixels, cells):
        """FieldData whose values are cells or cell samples (analysis reads) with, where they differ from what is
        shown, FieldData.display (Session.stored_field): cells = field(), else samples on a uniform grid of at most
        max_pixels pixels."""
        raise NotImplementedError

    def canvas_field(self, physics, component, plane, max_cells, samples=False):
        """FieldData for the GUI canvas: the display field (TensorAccess: native graded cells within max_cells);
        samples: stored_field's samples at DISPLAY_MAX_PIXELS with their display image instead (snapshot reads)."""
        if samples:
            return self.stored_field(physics, component, plane, DISPLAY_MAX_PIXELS, False)
        return self.display_field(physics, component, DISPLAY_MAX_PIXELS, plane)

    def sampled_cut(self, physics, component, plane, samples):
        """FieldData of a cut plane at `samples` points along the longest window side (Session.sampled_cut)."""
        raise ValueError(f"field '{physics}.{component}': a number of points applies to the cut planes of tetrahedron "
                         'meshes only; on this mesh a picture shows its cells or nodes')

    def lacks_picture(self, field_data) -> bool:
        """Whether with_picture would sample a finer picture of field_data."""
        return False

    def with_picture(self, field_data):
        """field_data with its finer picture as FieldData.display where the mesh samples cuts (Session.with_picture)."""
        return field_data

    def segment_profile(self, physics, component, start, end, sampling):
        """LineProfile along a 3D segment (Session.segment_profile checked the arguments)."""
        self._unsupported('segment_profile')

    def cut_line_profile(self, physics, component, start, end, plane):
        """LineProfile of the solution itself along a line in a cut plane (Session.cut_line_profile); None where the
        cut of field() holds the solution's own cells, or a picture with a finite element raster (triangles)."""
        return None

    def volume(self, physics, component):
        """VolumeData of a 3D field (Session.volume checked dimensions and size)."""
        self._unsupported('volume')

    def cut_centers(self, axis) -> tuple:
        """Positions [m] along axis of the cuts field() can show; () where it cuts along no such axis."""
        return ()

    def field_range(self, physics, component, plane):
        """Session.field_range; None: the cells of field() are the whole region of the field."""
        return None

    def cut_outside(self, physics, component, plane):
        """Session.cut_outside; None: not known."""
        return None

    # ---- derived values ----
    def evaluate(self, compiled, selection, operation, point, earlier, allowed=None) -> float:
        """Reduce a compiled expression over the window or a selection (Session.evaluate checked the operation;
        allowed: the exceeded_level.AllowedPart of operation 'exceeded_level'). 'max' / 'min' set extreme_position,
        'exceeded_level' level_cells."""
        raise NotImplementedError

    def _mirror_images(self, names, touched, operation, earlier=None, frame=False) -> MirrorImages:
        """MirrorImages of an expression of `names` over the model mirror faces in `touched` (symmetry 2.5): per subset
        of them each field read takes its image sign (core.mirror.image_sign of its FieldInfo parity / plane_signs; a
        phase gains pi) and x, y, z are reflected about the planes; frame: also the interface normal_* / tangent_*
        (the tangent is the normal turned +90 deg). ValueError for a field of unknown parity, a coordinate on a mapped
        window or a coordinate of an axis mirrored on both faces (the unfolded model repeats without end)."""
        spec = self.view.spec
        faces = mirror_faces(spec)
        touched = [face for face in sorted(faces) if face in touched]
        if not touched:
            return MirrorImages(1, 1, ())
        what = f'{operation} over the mirror images'
        coordinates = [axis for axis in COORDINATE_AXES if axis in names and any(face[0] == axis for face in touched)]
        frame_names = [name for name in INTERFACE_VARIABLES if name in names] if frame else []
        if (coordinates or frame_names) and self.domain_map.mapped:
            raise ValueError(f'{what}: coordinates (x, y, normal_*, tangent_*) on a polar / spherical window are not '
                             'supported')
        for axis in coordinates:
            if f'{axis}_lo' in touched and f'{axis}_hi' in touched:
                raise ValueError(f'{what}: an expression of {axis} with mirror planes on both {axis} faces: the '
                                 'unfolded model repeats without end, so the value is not defined here')
        planes = {face: self._mirror_plane(face) for face in touched if face[0] in coordinates}
        view = self.view
        plain = (set(view.parameters) | set(earlier or ()) | set(view._scalar_names) | {'t'} | set(COORDINATE_AXES)
                 | set(frame_names))   # names the evaluation namespace does not read as fields
        field_signs = {}   # name -> ({face: image sign}, phase)
        for name in names:
            if name in plain or name not in view._field_names:
                continue
            physics, field_name = view._field_names[name]
            info = self._field_info(physics, field_name, what)
            parity = field_parity(info)
            plane_signs = field_plane_signs(mirror_faces(spec, physics), info)
            field_signs[name] = ({face: image_sign(parity, face[0], plane_signs.get(face, 1)) for face in touched},
                                 parity.startswith(_PHASE_PARITY_PREFIX))
        changes, unchanged = [], 0
        for count in range(len(touched) + 1):
            for subset in itertools.combinations(touched, count):
                negated = {name: phase for name, (signs, phase) in field_signs.items()
                           if math.prod(signs[face] for face in subset) < 0}
                reflected = {face[0]: planes[face] for face in subset if face[0] in coordinates}
                for name in frame_names:   # normal_<a> flips across a plane normal to a, tangent_<a> across the other
                    kind, axis = name.split('_')
                    if sum((face[0] == axis) == (kind == 'normal') for face in subset) % 2:
                        reflected[name] = None
                if negated or reflected:
                    changes.append((negated, reflected))
                else:
                    unchanged += 1
        return MirrorImages(2 ** len(touched), unchanged, tuple(changes))

    def _mirror_plane(self, face) -> float:
        """Position [m] of the mirror plane on outer face `face`: its window edge (Domain.physical_extent)."""
        axis = COORDINATE_AXES.index(face[0])
        return float(self.domain.physical_extent()[2 * axis + int(face.endswith('hi'))])

    def _field_info(self, physics, field_name, what):
        """FieldInfo of a field read: the renderer's, else its PhysicsType state_fields entry; ValueError without one."""
        info = self.view.renderer(physics).field_infos.get(field_name)
        if info is None:
            info = next((candidate for candidate in self.view._physics_type(physics).state_fields
                         if candidate.name == field_name), None)
        if info is None:
            raise ValueError(f"{what}: field '{physics}.{field_name}' has no renderer or state-field description, so "
                             'its mirror parity is unknown')
        return info

    def values_at(self, physics, field_name, points, location, states):
        """float64 values of a field of a physics on this mesh at (n, 2) points [m] (triangle-mesh evaluations)."""
        self._unsupported(f"reading field '{physics}.{field_name}' at triangle-mesh points")

    def values_on_window(self, target, physics, field_name, states):
        """A field of a physics on this mesh on the tensor window of TensorAccess `target` (derived values, D3)."""
        self._unsupported(f"reading field '{physics}.{field_name}' on another mesh")

    def selected_objects(self, selection):
        """Domain object names of a derived-value selection (reserved names dropped); None = the whole window (empty
        selection or one containing 'all'). ValueError for outer faces or names that are no built domain object."""
        entities = list(selection or ())
        if not entities:
            return None
        expanded = expand_entities(self.view.spec, entities)
        if 'all' in expanded:
            return None
        faces = [name for name in expanded if name in OUTER_FACES_3D]
        if faces:
            raise ValueError(f'derived values need domain entities; {faces} are outer faces')
        resolved = self.view.context.resolved_geometry
        names = []
        for name in expanded:
            if name in RESERVED_ENTITY_NAMES:
                continue
            if PART_SEPARATOR in name and name not in resolved:   # a derived value added after the build
                resolved.update(resolve_parts(self.view.spec, resolved, [name]))
            shape = resolved.get(name)
            if shape is None or GEOMETRY_KINDS[shape.kind].entity_kind != 'domain':
                raise ValueError(f'{name!r} is not a built domain object')
            names.append(name)
        return names


class ElementAccess(FieldAccess):
    """Triangle / tetrahedron meshes: element counts and element selections (the kind's build-mask rule)."""

    def __init__(self, view):
        super().__init__(view)
        self._memberships = {}   # tuple(object names) -> read-only bool per element (every series point reuses it)

    def window_element_count(self) -> int:
        return int(np.count_nonzero(self.domain.window_elements()))

    def mesh_record(self):
        shape = self.domain.materials.shape
        return {'kind': self.domain.grid_kind, 'shape': None, 'elements': int(shape[0]),
                'cells': int(math.prod(shape)), 'window_cells': self.window_element_count()}

    def selected_elements(self, selection):
        """Bool per element: window elements in the selection's domain objects (_member_elements); every window
        element without a selection."""
        window = self.domain.window_elements()
        names = self.selected_objects(selection)
        if names is None:
            return window
        key = tuple(names)
        if key not in self._memberships:
            members = self._member_elements(names)
            members.setflags(write=False)
            self._memberships[key] = members
        return self._memberships[key] & window

    def field_range(self, physics, component, plane):
        """Over the nodes of the window elements that hold the field (the renderer's field_elements), each element with
        its own values, or the centres of the elements; in 2D only for a field that part of the mesh holds."""
        renderer, held = self.view.renderer(physics), self._held_elements(physics, component)
        if self.domain.dimensions == 2 and (held is None or np.all(held)):
            return None
        window = self.domain.window_elements()
        elements = np.flatnonzero(window if held is None else window & held)
        if not elements.size:
            return None
        values, points = self._element_values(renderer, component, elements)
        size = np.where(np.isfinite(values), np.abs(values), -1.0)
        row, place = np.unravel_index(int(np.argmax(size)), size.shape)
        if size[row, place] < 0.0:
            return None
        finite = values[size >= 0.0]
        return {'min': float(finite.min()), 'max': float(finite.max()), 'abs_max': float(size[row, place]),
                'abs_max_at': [float(value) for value in points(row)[place]],
                'where': 'element nodes' if values.shape[1] > 1 else 'element centres',
                'cut_outside': None if held is None else self._cut_misses(held, plane)}

    def _held_elements(self, physics, component):
        """Bool per element: those that hold the field (the renderer's field_elements); None: not known."""
        read = getattr(self.view.renderer(physics), 'field_elements', None)
        return None if read is None else read(component)

    def cut_outside(self, physics, component, plane):
        held = self._held_elements(physics, component) if self.domain.dimensions == 3 else None
        return None if held is None else bool(self._cut_misses(held, plane))

    def _element_values(self, renderer, component, elements) -> tuple:
        """(values (m, n) of mesh elements (m,) at their nodes or centres, points(row) -> (n, d) [m] of one)."""
        raise NotImplementedError

    def _cut_misses(self, held, plane) -> bool:
        """Whether the cut of field() at `plane` passes through none of the elements `held` (bool per element)."""
        return False

    # ---- points on a material outline ----
    def _point_sides(self, names, elements, facets) -> list:
        """The elements around one point (as positions into `elements`, int64 arrays) per side of the outlines at which
        a field of `names` jumps, without a side that is empty for all of these fields; one entry off every outline.
        facets: mesh.element_edges / element_faces."""
        from ..fem.outline_fields import joined_sides
        view, facets = self.view, facets[elements]
        cut = np.zeros(facets.shape, dtype=bool)
        empty = np.ones(len(elements), dtype=bool)
        for physics, field_name in {view._field_names[name] for name in names if name in view._field_names}:
            if view._physics_view(physics) is view:
                renderer = view.renderer(physics)
                outline = getattr(renderer, 'outline_cut', lambda component: None)(field_name)
                if outline is not None:
                    cut |= outline[facets]
                    void = outline_void(renderer, field_name)
                    empty &= False if void is None else void[elements]
        sides = joined_sides(facets, cut)
        return [members for members in sides if not empty[members].all()] or sides

    def _side_value(self, values, sides, operation, point, value) -> float:
        """The mean of larger magnitude over the sides of an outline of `values` around point object `point` (a warning
        gives them); `value` where they agree."""
        from ..fem.outline_fields import side_value
        largest = side_value(model_check_of(self.domain), [values[side].mean() for side in sides],
                             f"{operation}: point '{point}'", (operation, point))
        return value if largest is None else largest

    def _member_elements(self, names):
        """Bool per element: inside one of the named domain objects (the kind's build-mask rule)."""
        raise NotImplementedError


def outline_void(renderer, component):
    """Bool (n_elements,) elements that hold none of this field (the renderer's outline_void), None without them."""
    read = getattr(renderer, 'outline_void', None)
    return None if read is None else read(component)


def cut_plane(plane, size_z):
    """The cut of a 3D read: None -> mid-height ('z', size_z / 2); ValueError unless (axis 'x' | 'y' | 'z',
    position in m)."""
    if plane is None:
        return 'z', 0.5 * size_z
    if not (isinstance(plane, (tuple, list)) and len(plane) == 2 and plane[0] in PLANE_AXES):
        raise ValueError(f"plane must be (axis 'x' | 'y' | 'z', position in m), got {plane!r}")
    return plane


def evaluated_points(compiled, namespace, count) -> np.ndarray:
    """float64 (count,) host values of a compiled expression on a namespace of `count` points (element meshes)."""
    return np.broadcast_to(np.asarray(compiled.evaluate(namespace, xp=np), dtype=np.float64), (count,))


def sharp_corner_text(corner) -> str:
    """What is wrong with a mode volume or area whose maximum lies at the sharp corner (x, y) [m]."""
    return (f'the largest energy density lies at a sharp corner, near ({corner[0]:.4g}, {corner[1]:.4g}) m, where the '
            'field has no bound: the finer the mesh or the outline there, the smaller the mode volume or area. Divide '
            'by the density at a point object instead (point of a derived value of operation mode_volume), or take '
            '(integral of w)**2 / (integral of w**2) of the density w, which settles, from two derived values')


def mode_volume_ratio(integral, reference) -> float:
    """integral / reference of operation 'mode_volume'; ValueError unless the reference (maximum or value at the
    point) is > 0."""
    if not reference > 0.0:
        raise ValueError(f'mode_volume: the reference value {reference:g} (maximum or value at the point) must be > 0; '
                         'give an energy density such as eps_r * e_intensity')
    return integral / reference
