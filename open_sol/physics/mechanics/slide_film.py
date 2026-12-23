"""Runtime of the feature slide_film_damping of the FEM solids: SlideFilm gives selected faces (tetrahedra) or edges
(triangles) the tangential impedance of a gas film sheared along a parallel wall, in driven solves and per mode."""
# fem.gas_film.slide_impedance gives Z(omega); the gas pulls the face with -Z v_t per area (gas_film header). Any face
# orientation, one gap: the side walls of comb fingers in one feature. area_factor multiplies the wetted area (fingers
# that are not drawn). Pressure in the gap, edge and end flow are not modelled.
import math

import numpy as np

from ...fem.gas_film import slide_impedance
from ...fem.mesh import one_sided
from .gas_film import SLIDE_DRIVEN_COLUMNS, SLIDE_DRIVEN_UNITS, GasFilm, ImpedanceTerm

_ALONG_AXIS = 1.0 - 1e-9   # |n . e_axis| of an entity whose normal lies along an axis


class SlideFilm(GasFilm):
    """One slide_film_damping feature: entities (mesh faces, or edges with triangles True), model
    (fem.gas_film.SLIDE_MODELS), gap [m], viscosity [Pa s], density [kg/m^3] (Stokes models), mean free path [m] (0: no
    slip) and area_factor; planar: per m of depth."""
    driven_columns, driven_units = SLIDE_DRIVEN_COLUMNS, SLIDE_DRIVEN_UNITS

    def __init__(self, name, entities, model, gap, viscosity, *, density=0.0, mean_free_path=0.0, area_factor=1.0,
                 normal_axis=None, triangles=False, planar=False):
        super().__init__(name)
        self.normal_axis = normal_axis   # 0 / 1 / 2: only entities whose normal lies along it
        self.candidates = np.unique(np.asarray(entities, dtype=np.int64).ravel())
        self.model, self.gap, self.viscosity = str(model), float(gap), float(viscosity)
        self.density, self.mean_free_path = float(density), float(mean_free_path)
        self.area_factor = float(area_factor)
        self.triangles, self.planar = bool(triangles), bool(planar)
        if not (self.area_factor > 0.0 and self.viscosity > 0.0):
            raise ValueError(f'{self.label()}: area_factor and viscosity must be > 0')
        self.impedance(1.0)   # fails early on a bad model or density
        self.measure = 0.0    # drawn area [m^2] (planar: length [m]) of the last assembly
        self._parts = None    # (FilmGeometry, ImpedanceTerm)

    def label(self):
        return f"slide film '{self.name}'"

    def impedance(self, omega) -> complex:
        """Z [Pa s/m] at omega [rad/s] per drawn area (area_factor included)."""
        return self.area_factor * slide_impedance(self.model, omega, self.viscosity, self.gap, self.density,
                                                  self.mean_free_path)

    def parts(self, geometry) -> tuple:
        dofs = geometry.dofs
        if self._parts is None or not geometry.same(self._parts[0]):
            from ...fem.film_integrals import edge_component_mass, edge_measure, face_tangential_mass, film_edges
            if self.triangles:
                entities = film_edges(dofs, self.candidates)
            else:
                pairs = geometry.mesh.face_elements[self.candidates]
                entities = self.candidates[one_sided(pairs, np.asarray(geometry.solid, dtype=bool))]
            if entities.size and self.normal_axis is not None:
                entities = entities[np.abs(self._normals(geometry, entities)[:, self.normal_axis]) >= _ALONG_AXIS]
            if not entities.size:
                along = '' if self.normal_axis is None else f" and a normal along {'xyz'[self.normal_axis]}"
                raise ValueError(f'{self.label()}: none of the {self.candidates.size} selected '
                                 f"{'edges' if self.triangles else 'faces'} has the solid on exactly one side{along}")
            if self.triangles:
                matrix = edge_component_mass(dofs, entities, normal=False, axisymmetric=geometry.axisymmetric)
                self.measure = edge_measure(dofs, entities, geometry.axisymmetric)
            else:
                matrix, self.measure = face_tangential_mass(dofs, entities)
            self._parts = (geometry, ImpedanceTerm(self.label(), matrix, self.impedance, self.model == 'couette'))
        return None, self._parts[1]

    def _normals(self, geometry, entities) -> np.ndarray:
        """Unit normals (k, d) of the edges / faces."""
        if self.triangles:
            from ...fem.film_integrals import edge_directions
            return edge_directions(geometry.dofs, entities)
        corners = geometry.mesh.points[geometry.mesh.faces[entities].astype(np.int64)]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        return normals / np.linalg.norm(normals, axis=1)[:, None]

    def record(self, omega, displacement, block, term, pressure) -> None:
        impedance = complex(term.impedance(omega))
        square = term.square(displacement)
        self.driven.append([omega / (2.0 * math.pi), impedance.real, impedance.imag,
                            0.5 * impedance.real * omega * omega * square,
                            omega * math.sqrt(max(square, 0.0) / (2.0 * self.measure))])

    def extras(self) -> dict:
        return {'length' if self.planar else 'area': self.measure, 'gap': self.gap, 'slide_model': self.model,
                'area_factor': self.area_factor, 'mean_free_path': self.mean_free_path}
