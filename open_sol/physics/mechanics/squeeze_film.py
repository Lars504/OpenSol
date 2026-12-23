"""Runtimes of the feature squeeze_film_damping of the FEM solids: SqueezeFilmDamping (tetrahedra) finds the flat
footprint faces on the gap side and builds a fem.surface_mesh footprint with its fem.squeeze_film.SqueezeFilm (vents
from the rim), LineSqueezeFilm (triangles) a film along solid edges; both give the gas damping per resonance and the
film's part of a driven solve (gas_film). FilmGas holds the gas inputs; vent choices and the face filter."""
# The physics-neutral film (equation, slip, SqueezeFilm, mode_gas_damping, gas_damping_totals, the table columns) lives
# in fem/squeeze_film.py (shared with the membrane feature). Candidate tet faces (window faces of an outer face, object
# interface faces) are filtered to the flat faces on the gap side (`film_faces`: normal along the side's axis, the solid
# element behind them, the outermost such plane), then one SurfaceMesh / SqueezeFilm (P2) is built on first evaluation
# from the solid of the last assembly (rebuilt when it changes). Vents: 'all' rim edges, 'none', or the rim minus the
# edges lying on window planes (every in-plane axis: 'window_sealed', one axis: '<axis>_sealed'): sealed rims are mirror
# planes of a half / quarter model; a model mirror plane (mirror_planes: a symmetry face) must be sealed where the rim
# meets it, else _vent_edges raises (p = 0 there is not the even image of the film continuing across). Per resonance:
# w = -u . n_out of the mode (peak |u| 1 m), m_eff = Re(psi^H M psi) over every dof of the pencil (piezoelectric: the
# massless potential adds nothing), omega = Re omega. Coordinates are the mesh's (fem.surface_mesh keeps the tet
# in-plane coordinates); planar integrals (no r weight). Driven solves (gas_film.GasCoupling): the Reynolds film is a
# FilmBlock on the same P2 footprint matrices, so its driven damping is the perturbative one for small damping. The
# free-molecular models (film_model energy_transfer / free_face) are one impedance over the footprint: no pressure
# unknown, no vents. LineSqueezeFilm: p on the solid's own edge dofs, 0 at the vented ends of the edge chain (an end on
# the axis r = 0 is no end of the unfolded film).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import FACES_3D
from ...fem.mesh import side_members
from ...fem.mesh3d import plane_slack
from ...fem.gas_film import energy_transfer_impedance, free_face_impedance
from ...fem.squeeze_film import SqueezeFilm, effective_viscosity, mode_gas_damping
from ...fem.surface_mesh import normal_displacement, surface_triangle_mesh
from .gas_film import FilmBlock, GasFilm, ImpedanceTerm

GAP_SIDES = ('auto',) + tuple(FACES_3D)   # feature gap_side: auto = the selected outer face
VENT_CHOICES = ('all', 'window_sealed', 'x_sealed', 'y_sealed', 'z_sealed', 'none')
LINE_GAP_SIDES = ('auto', 'x_lo', 'x_hi', 'y_lo', 'y_hi')   # triangles: auto = every selected edge
LINE_VENT_CHOICES = ('all', 'window_sealed', 'x_sealed', 'y_sealed', 'none')   # triangles: the chain ends
FILM_MODELS = ('reynolds', 'energy_transfer', 'free_face')
FILM_ORDER = 2                            # Lagrange order of the film pressure (any solid order)
_FLAT_TOLERANCE = 1e-9   # 1 - |n . e_axis| of a face counted as flat on an axis plane


def film_faces(tet_mesh, faces, solid, side) -> np.ndarray:
    """Int64 faces of a candidate set flat on a plane normal to the axis of side ('x_lo' ... 'z_hi'), with exactly one
    solid element (host bool per element) beside them, outward normal towards side, on the outermost such plane."""
    faces = np.unique(np.asarray(faces, dtype=np.int64).ravel())
    if not faces.size:
        return faces
    axis, direction = 'xyz'.index(side[0]), (1.0 if side.endswith('hi') else -1.0)
    solid = np.asarray(solid, dtype=bool)
    pairs = tet_mesh.face_elements[faces].astype(np.int64)
    first, second = side_members(pairs, solid)
    owners = np.where(first, pairs[:, 0], pairs[:, 1])
    corners = tet_mesh.points[tet_mesh.faces[faces].astype(np.int64)]   # (k, 3, 3)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    flat = np.abs(normals[:, axis]) >= (1.0 - _FLAT_TOLERANCE) * lengths
    planes = corners[:, :, axis].mean(axis=1)
    keep = (first != second) & flat
    if keep.any():
        outward = np.sign(planes[keep] - tet_mesh.centroids(owners[keep])[:, axis]) == direction
        keep[np.flatnonzero(keep)[~outward]] = False
    if not keep.any():
        return faces[keep]
    slack = plane_slack(tet_mesh.bounds)
    outermost = planes[keep].max() if direction > 0.0 else planes[keep].min()
    return faces[keep & (np.abs(planes - outermost) <= slack)]


def sealed_rim_axes(vents, normal_axis) -> tuple:
    """Tet axes whose window-plane rim edges a vents choice seals (() for 'all' / 'none'); ValueError for the normal."""
    if vents not in VENT_CHOICES:
        raise ValueError(f"vents must be one of {', '.join(VENT_CHOICES)}, got {vents!r}")
    in_plane = tuple(axis for axis in range(3) if axis != normal_axis)
    if vents == 'window_sealed':
        return in_plane
    if vents.endswith('_sealed'):
        axis = 'xyz'.index(vents[0])
        if axis == normal_axis:
            raise ValueError(f"vents {vents!r} names the film's normal axis {vents[0]}: its rim lies in no "
                             f'{vents[0]} = const window plane; seal an in-plane axis')
        return (axis,)
    return ()


@dataclass(frozen=True)
class FilmGas:
    """Gas inputs of one squeeze film: gap [m], viscosity [Pa s], ambient pressure [Pa] (None: incompressible), mean
    free path [m], slip (fem.squeeze_film.SLIP_MODELS), leak [m / (Pa s)] of a perforated plate, film_model with the gas
    temperature [K] and molar_mass [kg/mol] of the free-molecular ones and the plate perimeter [m] (0: the rim)."""
    gap: float
    viscosity: float
    ambient_pressure: float | None = None
    mean_free_path: float = 0.0
    slip: str = 'veijola'
    leak: float = 0.0
    film_model: str = 'reynolds'
    temperature: float = 293.15
    molar_mass: float = 0.02897
    perimeter: float = 0.0

    def __post_init__(self):
        if self.film_model not in FILM_MODELS:
            raise ValueError(f"film_model must be one of {', '.join(FILM_MODELS)}, got {self.film_model!r}")
        if not self.gap > 0.0:
            raise ValueError(f'the film gap must be > 0 m, got {self.gap!r}')
        if self.film_model != 'reynolds' and (self.ambient_pressure is None or self.leak):
            raise ValueError(f'film_model {self.film_model} needs an ambient pressure > 0 and no perforation')

    def impedance(self, rim_length) -> float:
        """Z [Pa s/m] of a free-molecular film_model; rim_length [m]: the plate perimeter without a given one."""
        state = (self.ambient_pressure, self.temperature, self.molar_mass)
        if self.film_model == 'free_face':
            return free_face_impedance(*state)
        return energy_transfer_impedance(*state, self.perimeter or rim_length, self.gap)


class SqueezeFilmDamping(GasFilm):
    """Runtime of one squeeze_film_damping feature on tetrahedra: candidate tet faces, gap side, FilmGas, vents and the
    model mirror planes (faces); the SurfaceMesh / SqueezeFilm built on first use; rows of the last solve."""

    def __init__(self, name, faces, side, gas, *, vents='all', mirror_planes=()):
        super().__init__(name)
        if side not in FACES_3D:
            raise ValueError(f"squeeze film '{name}': gap side must be one of {', '.join(FACES_3D)}, got {side!r}")
        self.candidate_faces = np.unique(np.asarray(faces, dtype=np.int64).ravel())
        self.side = side
        self.gas = gas
        sealed_rim_axes(vents, 'xyz'.index(side[0]))   # fails early on a bad choice
        self.vents = vents
        self.mirror_planes = tuple(face for face in mirror_planes if face[0] != side[0])   # in-plane axes only
        self.surface = None   # fem.surface_mesh.SurfaceMesh of the footprint
        self.film = None      # SqueezeFilm on it (film_model reynolds)
        self._solid = None    # the solid mask the footprint was built from
        self._parts = None    # (dof map, FilmBlock or None, ImpedanceTerm or None) of the last parts()
        self._opening = None  # (W, int psi dA) of an impedance film: w = W u on the footprint's P2 dofs

    def label(self):
        return f"squeeze film '{self.name}'"

    def build(self, tet_mesh, solid):
        """The SqueezeFilm of the footprint for this solid mask (kept until the mask changes; None: free-molecular)."""
        solid = np.asarray(solid, dtype=bool)
        if self.surface is not None and np.array_equal(solid, self._solid):
            return self.film
        faces = film_faces(tet_mesh, self.candidate_faces, solid, self.side)
        if not faces.size:
            raise ValueError(f'{self.label()}: none of the {self.candidate_faces.size} selected faces is a flat face '
                             f'of the solid whose outward normal points to {self.side} (gap side); select the face '
                             'beside the gap or set gap_side')
        axis = 'xyz'.index(self.side[0])
        try:
            surface = surface_triangle_mesh(tet_mesh, faces, solid, axis=axis)
        except ValueError as exc:
            raise ValueError(f'{self.label()}: {exc}') from None
        gas = self.gas
        if gas.film_model == 'reynolds':
            self.film = SqueezeFilm(surface.mesh, gas.gap, gas.viscosity, gas.ambient_pressure,
                                    mean_free_path=gas.mean_free_path, slip=gas.slip,
                                    vent_edges=self._vent_edges(surface, tet_mesh), order=FILM_ORDER, leak=gas.leak,
                                    label=self.label)
        self.surface, self._solid, self._parts = surface, solid.copy(), None
        return self.film

    def _vent_edges(self, surface, tet_mesh):
        """Vented rim edges of the footprint (None = every rim edge); ValueError when one lies on a mirror plane."""
        if self.vents == 'all' and not self.mirror_planes:
            return None
        mesh = surface.mesh
        rim = mesh.boundary_edges().astype(np.int64)
        if self.vents == 'none':
            return rim[:0]
        window = np.asarray(tet_mesh.window, dtype=np.float64)
        slack = plane_slack(window)
        ends = tet_mesh.points[surface.nodes[mesh.edges[rim].astype(np.int64)]]   # (k, 2, 3)

        def on_plane(axis, plane):
            return (np.abs(ends[:, :, axis] - plane) <= slack).all(axis=1)
        sealed = np.zeros(len(rim), dtype=bool)
        for axis in sealed_rim_axes(self.vents, surface.axis):
            for plane in (window[axis], window[axis + 3]):
                sealed |= on_plane(axis, plane)
        for face in self.mirror_planes:
            axis = 'xyz'.index(face[0])
            if (on_plane(axis, window[axis + (3 if face.endswith('hi') else 0)]) & ~sealed).any():
                raise ValueError(f"{self.label()}: its rim on the mirror plane {face} is vented (vents "
                                 f"{self.vents!r}), but the unfolded film continues across the plane (no flow "
                                 f"through it): set vents 'window_sealed', '{face[0]}_sealed' or 'none'")
        return None if self.vents == 'all' else rim[~sealed]

    def _rim_length(self, tet_mesh) -> float:
        """Length [m] of the footprint's rim, the plate perimeter of energy_transfer; ValueError on a mirror plane."""
        mesh = self.surface.mesh
        rim = mesh.edges[mesh.boundary_edges().astype(np.int64)].astype(np.int64)
        window = np.asarray(tet_mesh.window, dtype=np.float64)
        ends = tet_mesh.points[self.surface.nodes[rim]]   # (k, 2, 3)
        for face in self.mirror_planes:
            axis = 'xyz'.index(face[0])
            plane = window[axis + (3 if face.endswith('hi') else 0)]
            if (np.abs(ends[:, :, axis] - plane) <= plane_slack(window)).all(axis=1).any():
                raise ValueError(f'{self.label()}: the footprint reaches the mirror plane {face}, so its rim is not '
                                 'the perimeter of the whole plate: give perimeter')
        return float(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1).sum())

    @property
    def area(self) -> float:
        """Footprint area [m^2] (0 before the first build)."""
        return 0.0 if self.surface is None else float(np.abs(self.surface.mesh.areas()).sum())

    def evaluate(self, geometry, resonances, mass, n_vector) -> list:
        """GasFilm.evaluate; a Reynolds film by its own per-mode solve (fem.squeeze_film)."""
        film = self.build(geometry.mesh, geometry.solid)
        if film is None:
            return super().evaluate(geometry, resonances, mass, n_vector)
        shapes, omegas, masses = [], [], []
        for resonance in resonances:
            mode = np.asarray(resonance.displacement)
            shapes.append(normal_displacement(self.surface, mode[:n_vector]))
            omegas.append(float(resonance.omega))
            masses.append(float(np.real(np.vdot(mode, mass @ mode))))
        self.rows, self.driven = mode_gas_damping(film, shapes, omegas, masses), []
        return self.rows

    def _opening_map(self, dofs):
        """CSR W (P2 footprint dofs, 3 n_dofs): the opening w = -u . n_out of the solid's P1 / P2 displacement."""
        import scipy.sparse
        surface = self.surface
        tet = surface.tet_dofs(dofs.order)
        select = scipy.sparse.csr_matrix(
            (np.full(tet.size, -surface.outward_sign), (np.arange(tet.size), 3 * tet + surface.axis)),
            shape=(tet.size, 3 * dofs.n_dofs))
        if dofs.order == FILM_ORDER:
            return select
        mesh = surface.mesh   # P1 solid: the edge dofs of w are the means of their ends
        edges = np.arange(mesh.n_edges, dtype=np.int64)
        ends = mesh.edges.astype(np.int64)
        means = scipy.sparse.csr_matrix((np.full(2 * edges.size, 0.5), (np.repeat(edges, 2), ends.ravel())),
                                        shape=(edges.size, mesh.n_points))
        return (scipy.sparse.vstack([scipy.sparse.identity(mesh.n_points), means]) @ select).tocsr()

    def parts(self, geometry) -> tuple:
        film = self.build(geometry.mesh, geometry.solid)
        if self._parts is None or self._parts[0] is not geometry.dofs:
            opening = self._opening_map(geometry.dofs)
            if film is not None:
                conductance, compressibility, mass, free = film.pressure_blocks()
                rows = mass[free]
                block = FilmBlock(self.label(), (rows @ opening[film.system.global_ids]).tocsr(), conductance,
                                  compressibility, np.asarray(rows.sum(axis=1)).ravel())
                self._parts = (geometry.dofs, block, None)
            else:
                from ...fem.assembly import assemble_mass
                from ...fem.dofs import lagrange_dofs
                mass = assemble_mass(lagrange_dofs(self.surface.mesh, FILM_ORDER), 1.0).tocsr()
                impedance = self.gas.impedance(self._rim_length(geometry.mesh)
                                               if self.gas.film_model == 'energy_transfer' and not self.gas.perimeter
                                               else 0.0)
                self._opening = (opening, np.asarray(mass.sum(axis=1)).ravel())
                term = ImpedanceTerm(self.label(), (opening.T @ mass @ opening).tocsr(), lambda omega: impedance, True)
                self._parts = (geometry.dofs, None, term)
        return self._parts[1:]

    def opening(self, displacement) -> np.ndarray:
        """w [m] on the footprint's P2 dofs of the displacement dofs (free-molecular films)."""
        matrix = self._opening[0]
        return matrix @ np.asarray(displacement)[:matrix.shape[1]]

    def opening_measure(self) -> np.ndarray:
        """int psi_i dA of the footprint's P2 dofs."""
        return self._opening[1]

    def extras(self) -> dict:
        extras = dict(area=self.area, gap=self.gas.gap, surface_elements=int(self.surface.mesh.n_elements),
                      vent_edges=0 if self.film is None else int(len(self.film.vent_edges)))
        return {**extras, **gas_extras(self.gas)}


def gas_extras(gas) -> dict:
    """Table extras of the gas: film_model, mean_free_path [m], knudsen_number and leak [m / (Pa s)]."""
    return dict(film_model=gas.film_model, mean_free_path=gas.mean_free_path,
                knudsen_number=gas.mean_free_path / gas.gap, leak=gas.leak)


class LineSqueezeFilm(GasFilm):
    """Runtime of squeeze_film_damping on a triangle solid (module header): candidate mesh edges, FilmGas (film_model
    energy_transfer refused: its perimeter has no 2D meaning), vents of the chain ends, side (LINE_GAP_SIDES: only edges
    whose outward normal points there)."""

    def __init__(self, name, edges, gas, *, side='auto', vents='all', mirror_planes=(), window=None, planar=True):
        super().__init__(name)
        if side not in LINE_GAP_SIDES:
            raise ValueError(f"squeeze film '{name}': gap_side must be one of {', '.join(LINE_GAP_SIDES)}, got "
                             f'{side!r}')
        self.side = side
        if gas.film_model == 'energy_transfer':
            raise ValueError(f"squeeze film '{name}': film_model energy_transfer needs the perimeter of a plate; a 2D "
                             'solid takes reynolds or free_face')
        if vents not in LINE_VENT_CHOICES:
            raise ValueError(f"vents must be one of {', '.join(LINE_VENT_CHOICES)}, got {vents!r}")
        self.candidate_edges = np.unique(np.asarray(edges, dtype=np.int64).ravel())
        self.gas, self.vents, self.mirror_planes = gas, vents, tuple(mirror_planes)
        self.window = np.asarray(window, dtype=np.float64)
        self.planar = planar
        self._parts = None      # (dof map, FilmBlock or None, ImpedanceTerm or None)
        self._sizes = None      # (length or ring area, edges, vented ends)
        self._opening = None    # (edge mass factor, coupling rows, int psi ds) of a free_face film

    def label(self):
        return f"squeeze film '{self.name}'"

    def _on_plane(self, points, axis, high):
        return np.abs(points[:, axis] - self.window[axis + (2 if high else 0)]) <= plane_slack(self.window)

    def _vented_nodes(self, geometry, edges) -> np.ndarray:
        """Mesh nodes of the vented chain ends."""
        from ...fem.film_integrals import film_end_nodes
        nodes = film_end_nodes(geometry.mesh, edges)
        points = geometry.mesh.points[nodes]
        sealed = np.zeros(nodes.size, dtype=bool)
        if self.vents == 'none':
            sealed[:] = True
        for axis in ({'window_sealed': (0, 1), 'x_sealed': (0,), 'y_sealed': (1,)}.get(self.vents, ())):
            sealed |= self._on_plane(points, axis, False) | self._on_plane(points, axis, True)
        for face in self.mirror_planes:
            if (self._on_plane(points, 'xy'.index(face[0]), face.endswith('hi')) & ~sealed).any():
                raise ValueError(f"{self.label()}: its end on the mirror plane {face} is vented (vents "
                                 f'{self.vents!r}), but the unfolded film continues across the plane: set vents '
                                 f"'window_sealed', '{face[0]}_sealed' or 'none'")
        if geometry.axisymmetric:   # an end on the axis: the disc continues there
            sealed |= np.abs(points[:, 0]) <= plane_slack(self.window)
        return nodes[~sealed]

    def parts(self, geometry) -> tuple:
        dofs = geometry.dofs
        if self._parts is not None and self._parts[0] is dofs:
            return self._parts[1:]
        from ...fem.film_integrals import (edge_component_mass, edge_directions, edge_measure, film_edges,
                                           line_film_blocks)
        edges = film_edges(dofs, self.candidate_edges)
        if edges.size and self.side != 'auto':
            normals = edge_directions(dofs, edges)[:, 'xy'.index(self.side[0])]
            edges = edges[normals * (1.0 if self.side.endswith('hi') else -1.0) >= 1.0 - _FLAT_TOLERANCE]
        if not edges.size:
            raise ValueError(f'{self.label()}: none of the {self.candidate_edges.size} selected edges has the solid on '
                             f'exactly one side with the gap on the other (gap_side {self.side})')
        gas, ring = self.gas, geometry.axisymmetric
        size = edge_measure(dofs, edges, ring)
        if gas.film_model == 'free_face':
            from scipy.sparse.linalg import splu
            impedance = gas.impedance(0.0)
            matrix = edge_component_mass(dofs, edges, normal=True, axisymmetric=ring)
            _, mass, coupling = line_film_blocks(dofs, edges, 1.0, 1.0, axisymmetric=ring)
            rows = dofs.edge_dofs(edges)
            self._opening = (splu(mass[rows][:, rows].tocsc()), coupling[rows].tocsr(),
                             self._edge_load(dofs, edges, ring)[rows])
            self._parts = (dofs, None, ImpedanceTerm(self.label(), matrix, lambda omega: impedance, True))
            self._sizes = (size, int(edges.size), 0)
            return self._parts[1:]
        viscosity = effective_viscosity(gas.viscosity, gas.gap, gas.mean_free_path, gas.slip)
        compressibility = 0.0 if gas.ambient_pressure is None else gas.gap / gas.ambient_pressure
        vented = self._vented_nodes(geometry, edges)
        if not vented.size and not compressibility and not gas.leak:
            raise ValueError(f'{self.label()}: a closed incompressible film (no vent, no ambient pressure) cannot move '
                             'gas: vent an end or set the ambient pressure')
        conductance, storage, coupling = line_film_blocks(dofs, edges, gas.gap ** 3 / (12.0 * viscosity),
                                                          compressibility, gas.leak, axisymmetric=ring)
        free = np.setdiff1d(dofs.edge_dofs(edges), dofs.node_dofs(vented))
        measure = self._edge_load(dofs, edges, ring)[free]
        block = FilmBlock(self.label(), coupling[free].tocsr(), conductance[free][:, free].tocsr(),
                          None if storage is None else storage[free][:, free].tocsr(), measure)
        self._parts, self._sizes = (dofs, block, None), (size, int(edges.size), int(vented.size))
        return self._parts[1:]

    @staticmethod
    def _edge_load(dofs, edges, ring) -> np.ndarray:
        from ...fem.assembly import assemble_edge_load
        return assemble_edge_load(dofs, edges, 1.0, axisymmetric=ring) * (2.0 * math.pi if ring else 1.0)

    def opening(self, displacement) -> np.ndarray:
        """w [m] on the edge dofs (free_face): the edge projection of -u . n."""
        factor, coupling, _ = self._opening
        load = coupling @ np.asarray(displacement)[:coupling.shape[1]]
        return factor.solve(np.ascontiguousarray(load.real)) + 1j * factor.solve(np.ascontiguousarray(load.imag))

    def opening_measure(self) -> np.ndarray:
        """int psi_i ds of the edge dofs."""
        return self._opening[2]

    def extras(self) -> dict:
        size, edges, vented = self._sizes
        return {'area' if not self.planar else 'length': size, 'gap': self.gas.gap, 'edges': edges,
                'vented_ends': vented, **gas_extras(self.gas)}
