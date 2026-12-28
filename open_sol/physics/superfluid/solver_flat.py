"""Superfluid film solvers on flat surfaces: PlanarFilmPhysics (the drawing plane of a 2D model, triangles) and
LineFilmPhysics (the line of a 1D model, uniform across; everything per metre across)."""
import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE
from ...fem.renderer import FEMFieldRenderer
from .renderer import FilmLineRenderer, film_field_infos
from .solver import SuperfluidFilmBase
from .space import planar_film_space
from .space_curve import line_film_space

OUT_OF_PLANE = 'out_of_plane'
UP_DIRECTIONS = (OUT_OF_PLANE, 'x', 'y')      # what gravity points against


class FlatFilmPhysics(SuperfluidFilmBase):
    """A flat film; up_direction: out_of_plane (a horizontal surface, one height) or an axis of the drawing (a wall);
    empty: (material name, bool per element) of the vacuum and gases of the model, which do not cut the film (warning);
    beside_solid: on empty space, beside the section of the vibrating solid it lies on (follow_solid)."""

    film_ends_at_edge = False      # the setting of that name

    def __init__(self, domain, *, up_direction=OUT_OF_PLANE, empty=(), beside_solid=False, **settings):
        if up_direction not in UP_DIRECTIONS:
            raise ValueError(f"superfluid film: up_direction must be {', '.join(UP_DIRECTIONS)}, got {up_direction!r}")
        self.up_direction = up_direction
        self._empty, self.beside_solid = () if beside_solid else tuple(empty), bool(beside_solid)
        super().__init__(domain, **settings)

    def _height(self, points):
        if self.up_direction == OUT_OF_PLANE:
            return 0.0
        return points[..., 'xy'.index(self.up_direction)]

    def _warn_empty(self) -> None:
        """One warning where vacuum or a gas is painted over coated objects: the film goes on across that place."""
        coated = np.zeros(self.n_grid_elements, dtype=bool)
        coated[self.static_space.element_entities] = True
        covered = []
        for material, mask in self._empty:
            place = self._window_values(mask).astype(bool) & coated
            covered += [f"'{material}' in the objects of '{name}'" for name, region, _ in self._regions
                        if (region & place).any()]
        if covered:
            self.finalize_warnings.append(
                f"vacuum or gas lies on coated objects (material {', '.join(covered)}), but the film goes on across that "
                'place: a flat film follows the selected objects, not their materials. For a hole, cut it out with a '
                "difference object; for an object without film, leave it out of the film feature's selection; holes full of "
                'helium need the physics type superfluid_film_3d or superfluid_film_axisymmetric')


class PlanarFilmPhysics(FlatFilmPhysics):
    """Film on the selected triangles of the drawing plane; held data: mesh edges of the held film edge."""

    def prepare(self, domain) -> None:
        super().prepare(domain)
        self.mesh = domain.mesh

    @property
    def n_grid_elements(self) -> int:
        return self.mesh.n_elements

    def _new_space(self, azimuthal_order):
        coated = self.region_mask & np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        if not coated.any():
            raise ValueError(f'{self.label}: the film features select no mesh element')
        return planar_film_space(self.mesh, coated, order=self.order)

    def _film_ready(self) -> None:
        self._warn_empty()
        elements = self.static_space.element_entities
        corners = self.mesh.points[self.mesh.triangles[elements]]                               # (m, 3, 2)
        sides = corners - np.roll(corners, 1, axis=1)
        self.element_sizes = np.sqrt((sides ** 2).sum(axis=-1)).max(axis=1)
        self.display = (elements, np.arange(len(elements)))

    def _held_dofs(self, space) -> np.ndarray:
        return held_edge_dofs(self, space, self._held)

    # ---- on a vibrating solid drawn as a section beside it ----
    def follow_solid(self, physics_name, physics=None, face_height=None, axis=None,
                     shift_per_displacement=None) -> None:
        """face_height, axis: as height and axis of face_motion.SolidFace; shift_per_displacement: shift of
        wall_in_time.WallInTime."""
        super().follow_solid(physics_name, physics)
        self.shift_per_displacement = shift_per_displacement
        self._face_place = face_height, axis
        solid = self._checked_solid(self._physics)
        if self.time_stepper is not None:
            from .nonlinear import STEPS_PER_PERIOD
            from .wall_in_time import SolidInTime, SteppedByFilm, WallInTime
            solid.transient_coupling = SteppedByFilm(self)
            self.time_stepper.set_solid(lambda stepper: WallInTime(
                stepper, SolidInTime(self, 1.0 / (STEPS_PER_PERIOD * stepper.longest_step())), shift_per_displacement))

    def _match_solid(self, solid) -> None:
        from .face_motion import SolidFace
        if not getattr(solid, 'axisymmetric', False):
            raise ValueError(f"{self.label}: the solid '{self.solid_name}' under a film seen from above must be "
                             'axisymmetric')
        elements = np.asarray(solid.solid_elements, dtype=bool)
        both = elements[self.static_space.element_entities]
        if both.any():
            raise ValueError(f"{self.label}: {int(both.sum())} mesh elements of the film are part of the solid "
                             f"'{self.solid_name}'. The film is a view from above: draw it beside the section of the "
                             'solid, as an object without a material')
        self.solid_face = SolidFace(self.static_space, self.mesh, elements, solid.azimuthal_order, self.solid_name,
                                    *self._face_place)
        self.law                               # as finalize

    def wall_notes(self) -> list:
        return ([] if self.solid_face is None or self.solid_modes is None else
                self.solid_face.notes(self.solid_modes.squares, self.film_ends_at_edge))

    def gravity_vector(self) -> np.ndarray:
        """(3,): the solid also moves across the plane."""
        axes = (*UP_DIRECTIONS[1:], OUT_OF_PLANE)
        return self.gravity * np.array([axis == self.up_direction for axis in axes], dtype=np.float64)

    def field_dofs(self, name):
        """P0 DofMap of the state arrays (the transfer contract)."""
        if name not in self.fields:
            raise ValueError(f"{self.label} has no element field '{name}'")
        from ...fem.dofs import lagrange_dofs
        return lagrange_dofs(self.mesh, 0)

    def renderer(self):
        return FEMFieldRenderer(self, self.name, film_field_infos(('x', 'y'), *self.field_labels),
                                self.shown_label)

    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients): thickness and wave nodal on the film's own map, velocities per element."""
        if not component.startswith('film_velocity'):
            return self.static_space.dofs, self.nodal_field(component)
        from ...fem.dofs import lagrange_dofs
        elements = self.static_space.element_entities                                           # ascending mesh ids
        return lagrange_dofs(self.mesh, 0, elements), self.element_field(component)


def held_edge_dofs(solver, space, entries) -> np.ndarray:
    """Bool (n_dofs,) dofs of a film space on the mesh edges of held_edge features (entries: (feature, edges)); ValueError
    for a feature whose edges carry no film."""
    held = np.zeros(space.n_dofs, dtype=bool)
    mesh = solver.mesh
    for name, edges in entries:
        entities = np.concatenate([np.unique(mesh.edges[edges]), mesh.n_points + np.asarray(edges)])
        found = np.isin(space.dof_entities, entities)
        if not found.any():
            raise ValueError(f"{solver.label}: held_edge '{name}' does not touch the film")
        held |= found
    return held


class LineFilmPhysics(FlatFilmPhysics):
    """Film on the selected cells of a 1D model; held data: 'x_lo' / 'x_hi'. Areas, volumes and masses per metre
    across."""

    def prepare(self, domain) -> None:
        super().prepare(domain)
        self.window = domain.physical_window()
        x_window = self.window[0]
        self.edges = np.asarray(to_host(domain.cell_edges()[0]), dtype=np.float64)[x_window.start:x_window.stop + 1]

    @property
    def n_grid_elements(self) -> int:
        return len(self.edges) - 1

    def _window_values(self, values) -> np.ndarray:
        values = np.asarray(to_host(values))
        if values.ndim == 1:                   # already window cells
            return super()._window_values(values)
        return super()._window_values(values[self.window])

    def _grid_array(self, values):
        full = self.xp.zeros(self.domain.materials.shape, dtype=DTYPE)
        full[self.window] = self.xp.asarray(values, dtype=DTYPE).reshape(-1, 1)
        return full

    def _new_space(self, azimuthal_order):
        return line_film_space(self.edges, self.region_mask, order=self.order)

    def _film_ready(self) -> None:
        self._warn_empty()
        cells = self.static_space.element_entities
        self.element_sizes = self.static_space.edge_lengths
        self.display = (cells, np.arange(len(cells)))

    def _height(self, points):
        if self.up_direction == 'y':
            raise ValueError(f"{self.label}: a 1D model has no y direction; up_direction is 'out_of_plane' (a "
                             "horizontal surface) or 'x' (a wall)")
        return super()._height(points)

    def _held_dofs(self, space) -> np.ndarray:
        held = np.zeros(space.n_dofs, dtype=bool)
        for name, face in self._held:
            found = space.dof_entities == (0 if face == 'x_lo' else self.n_grid_elements)
            if not found.any():
                raise ValueError(f"{self.label}: held_edge '{name}' does not touch the film: it ends before {face}")
            held |= found
        return held

    def renderer(self):
        return FilmLineRenderer(self, self.name, film_field_infos(('x', 'y'), *self.field_labels))

    def window_field(self, component):
        """float32 (nx, 1) cell means of a component on the backend."""
        values = self.on_grid(self.element_field(component))
        return self.xp.asarray(values, dtype=DTYPE).reshape(-1, 1)
