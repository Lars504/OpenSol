"""Surface terms of the element-mesh solids (solid_mechanics and nonlinear_solid on triangles, their 3D types on
tetrahedra): SpringSupport, a distributed spring (and viscous) support to ground on the solid's surface, and
InterfaceLayer, an elastic layer of zero thickness between two touching bodies across which the displacement jumps.
Both give a constant symmetric matrix on facet traces: the linear solids add matrix() to their stiffness operator, the
nonlinear solids sum the same blocks through the contact protocol (contact.py header). cohesive.CohesiveInterface is a
layer with damage. FacetRule is the one quadrature of every facet integral here. Host numpy; scipy inside functions."""
# Spring: traction on the solid t = -T u - C v per reference area, T = k_n n n^T + k_t (I - n n^T) (n the outward
# normal) or diag(k_x, k_y[, k_z]); K_s = int N^T T N dS, C_s alike. It acts on facets beside exactly one solid element
# (an outline piece touching another solid body is no surface: skipped).
# Layer: jump d = u_1 - u_0 across the facet, n from side 0 to side 1, traction on side 0 t = T (d - d_th n) and -t on
# side 1: K_l = [[M, -M], [-M, M]], M = int N^T T N dS; the free thermal opening d_th gives the load -+ int N^T T n
# d_th dS (side 0 pushed back, side 1 pushed out). A film of thickness t, E, nu bonded to stiffer bodies cannot strain
# in its plane (constrained film): k_n = E (1 - nu) / ((1 + nu) (1 - 2 nu)) / t, k_t = G / t, and heated by dT it
# opens freely by d_th = t alpha dT (1 + nu) / (1 - nu). Dropped: the in-plane strain of the bodies (its Poisson part
# nu / (1 - nu) eps_in-plane t), the membrane stiffness and stress of the film, its mass and its free-edge zone (width
# ~ t). Normals and areas are those of the undeformed facets in every solid (small rotation of the interface).
# Axisymmetric integrals run over whole rings (x 2 pi r), planar ones are per m of depth.
import math

import numpy as np

from ...fem.assembly import _to_csr, append_blocks
from ...fem.elasticity import RING, component_dofs
from ...fem.fixed_pattern import scatter_add
from ...fem.interface_layers import facet_trace_dofs, trace_basis
from ...fem.mesh import side_members
from .crack_fronts import CrackFronts

AXES = ('x', 'y', 'z')


# ---- laws ----
def film_stiffness(thickness, youngs_modulus, poisson_ratio) -> tuple:
    """(k_n, k_t) [Pa/m] of a constrained film (module header)."""
    thickness, youngs, poisson = float(thickness), float(youngs_modulus), float(poisson_ratio)
    if not (thickness > 0.0 and youngs > 0.0 and -1.0 < poisson < 0.5):
        raise ValueError(f'a film needs thickness > 0, youngs_modulus > 0 and poisson_ratio in (-1, 0.5), got '
                         f'{thickness:g} m, {youngs:g} Pa, {poisson:g} (an incompressible film has no finite k_n)')
    normal = youngs * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson)) / thickness
    return normal, youngs / (2.0 * (1.0 + poisson)) / thickness


def film_expansion(thickness, expansion, poisson_ratio) -> float:
    """Free opening per kelvin [m/K] of a heated constrained film (module header)."""
    return float(thickness) * float(expansion) * (1.0 + float(poisson_ratio)) / (1.0 - float(poisson_ratio))


def normal_tangential(normals, normal, tangential) -> np.ndarray:
    """(k, q, d, d) tensor k_n n n^T + k_t (I - n n^T) of unit normals (k, q, d)."""
    outer = normals[..., :, None] * normals[..., None, :]
    return tangential * np.eye(normals.shape[-1]) + (normal - tangential) * outer


def _tensor(values, normals, what) -> np.ndarray:
    """(k, q, d, d) of ('normal', (k_n, k_t)) or ('axes', (k_x, k_y[, k_z])); ValueError for a negative value."""
    kind, numbers = values
    numbers = tuple(float(number) for number in numbers)
    if any(not (math.isfinite(number) and number >= 0.0) for number in numbers):
        raise ValueError(f'{what}: the values per area must be finite and >= 0, got {numbers}')
    dimension = normals.shape[-1]
    if kind == 'normal':
        return normal_tangential(normals, *numbers)
    if kind != 'axes' or len(numbers) != dimension:
        raise ValueError(f'{what}: expected normal / tangential values or one per axis ({dimension}), got {values!r}')
    return np.broadcast_to(np.diag(numbers), normals.shape + (dimension,))


# ---- quadrature ----
class FacetRule:
    """Quadrature of mesh facets (2D edges, 3D faces) on the Lagrange map `dofs`: basis (q, n) of the facet trace in
    trace order (interface_layers.facet_trace_dofs), weights (k, q) including the area element (axisymmetric: x 2 pi
    r), measure (k, q) without the ring, points (k, q, d) and unit normals (k, q, d) out of `elements` (k,). nodal: the
    points are the trace nodes (Lobatto edges; P1 faces), which decouples a stiff layer's nodes; P2 faces keep the
    Gauss rule (their corner nodes have weight 0)."""

    def __init__(self, dofs, facets, elements, axisymmetric=False, nodal=False):
        mesh = dofs.mesh
        self.facets = np.asarray(facets, dtype=np.int64)
        self.dimension = mesh.points.shape[1]
        build = self._faces if self.dimension == 3 else self._edges
        normals, chord_normals, centres = build(dofs, nodal)
        corners = mesh.points[(mesh.tets if self.dimension == 3 else mesh.triangles)[elements]]
        outward = np.einsum('kd,kd->k', chord_normals, centres - corners.mean(axis=1))
        self.normals = normals * np.where(outward < 0.0, -1.0, 1.0)[:, None, None]
        self.weights = self.measure * (RING * self.points[..., 0]) if axisymmetric else self.measure
        if np.any(self.weights < -1e-9 * float(np.abs(self.weights).max(initial=0.0))):
            raise ValueError('a surface term of an axisymmetric solid reaches r < 0')

    def _edges(self, dofs, nodal) -> tuple:
        from ...fem.elements import edge_geometry
        from ...fem.quadrature import gauss_line
        if nodal:   # Lobatto: exact for degree 1 (P1) / 3 (P2)
            t, rule = ((np.array([0.0, 1.0]), np.array([0.5, 0.5])) if dofs.order == 1 else
                       (np.array([0.0, 1.0, 0.5]), np.array([1.0, 1.0, 4.0]) / 6.0))
        else:       # mass (degree 2 order) x r, + 2 on curved edges
            t, rule = gauss_line(2 * dofs.order + 1 + (2 if dofs.geometry_order == 2 else 0))
        self.points, lengths, tangents = edge_geometry(dofs.mesh, self.facets, t, dofs.geometry_order)
        self.basis = trace_basis(dofs.order, np.asarray(t))[0]
        self.measure = lengths * rule[None, :]
        ends = dofs.mesh.points[dofs.mesh.edges[self.facets]]
        chord = ends[:, 1] - ends[:, 0]
        self.sizes = np.hypot(chord[:, 0], chord[:, 1])
        return (np.stack([tangents[..., 1], -tangents[..., 0]], axis=-1),
                np.stack([chord[:, 1], -chord[:, 0]], axis=-1), ends.mean(axis=1))

    def _faces(self, dofs, nodal) -> tuple:
        from ...fem.assembly3d import CURVED_EXTRA_DEGREE, _face_basis, curved_face_geometry, curved_faces
        from ...fem.quadrature3d import triangle_face_rule
        mesh = dofs.mesh
        corners = mesh.points[mesh.faces[self.facets]]   # ascending nodes a, b, c
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        doubled = np.linalg.norm(cross, axis=1)
        self.sizes = np.sqrt(2.0 / math.sqrt(3.0) * doubled)   # side of the equilateral triangle of that area
        degree = 2 * dofs.order
        if curved_faces(dofs, self.facets):
            barycentric, rule = triangle_face_rule(degree + CURVED_EXTRA_DEGREE)
            self.points, areas, normals = curved_face_geometry(dofs, self.facets, barycentric)
            self.measure = areas * rule[None, :]
        else:
            if nodal and dofs.order == 1:
                barycentric, rule = np.eye(3), np.full(3, 1.0 / 3.0)
            else:
                barycentric, rule = triangle_face_rule(degree)
            self.points = np.einsum('qi,kic->kqc', barycentric, corners)
            self.measure = 0.5 * doubled[:, None] * rule[None, :]
            normals = np.broadcast_to((cross / doubled[:, None])[:, None, :], self.points.shape)
        self.basis = _face_basis(dofs.order, barycentric)
        return normals, cross, corners.mean(axis=1)

    def values(self, nodal) -> np.ndarray:
        """(k, q, d) values at the points of trace node vectors (k, n, d)."""
        return np.einsum('qi,kid->kqd', self.basis, nodal)

    def mass_blocks(self, tensor) -> np.ndarray:
        """(k, n d, n d) int phi_i phi_j T_ab dS of a point tensor (k, q, d, d), interleaved."""
        k, n = len(self.facets), self.basis.shape[1]
        products = np.einsum('qi,qj->qij', self.basis, self.basis)
        blocks = np.einsum('kqab,qij->kiajb', tensor * self.weights[..., None, None], products, optimize=True)
        return blocks.reshape(k, n * self.dimension, n * self.dimension)

    def load_blocks(self, values) -> np.ndarray:
        """(k, n, d) int phi_i t_a dS of a point vector (k, q, d)."""
        return np.einsum('kqa,qi->kia', values * self.weights[..., None], self.basis, optimize=True)


def _facet_elements(mesh) -> np.ndarray:
    return mesh.face_elements if mesh.points.shape[1] == 3 else mesh.edge_elements


# ---- terms ----
class SurfaceTerm:
    """Constant symmetric facet blocks `blocks` (k, w, w) on the scalar trace dofs `local` (k, w / d) of the last
    attach(dofs, solid, axisymmetric), shared by the linear solids (matrix, damping_matrix, thermal_load) and the
    nonlinear ones (contact protocol of contact.py: a term without rounds, multipliers or candidates)."""

    needs_rounds = False
    curved = False          # the tangent stays positive semidefinite
    couples = False         # True: blocks join dofs that share no element (their own pattern entries)
    damping_blocks = None
    kind = 'surface term'

    def __init__(self, name, facets):
        self.name = str(name)
        self.requested = np.unique(np.asarray(facets, dtype=np.int64))
        if not self.requested.size:
            raise ValueError(f"{self.kind} '{self.name}': no mesh facet is selected")

    # ---- layout ----
    def attach(self, dofs, solid, axisymmetric) -> None:
        raise NotImplementedError

    def _place(self, local, blocks) -> None:
        self.local, self.blocks = local, blocks
        self.vector_local = component_dofs(local, self.rule.dimension)

    @property
    def groups(self) -> list:
        """Dof groups of the nonlinear solids' tangent pattern (contact protocol): vector dofs in 2D, scalar dofs in 3D
        (its pattern has blocks of 3)."""
        return [self.vector_local if self.rule.dimension == 2 else self.local]

    def _csr(self, blocks):
        rows, columns, values = [], [], []
        append_blocks(rows, columns, values, self.vector_local, blocks)
        return _to_csr(rows, columns, values, (self.n_vector, self.n_vector))

    def matrix(self):
        """Host CSR stiffness over the vector dofs of the attached map."""
        return self._csr(self.blocks)

    def damping_matrix(self):
        """Host CSR viscous matrix C [N s/m], None without damping."""
        return None if self.damping_blocks is None else self._csr(self.damping_blocks)

    def joined_dofs(self) -> tuple:
        """Scalar dof pairs that move together in the rigid-motion check (first (n,), second (n,))."""
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty

    def support_rows(self):
        """(anchor scalar dof (n,), points (n, d), directions (n, d)) in which the term holds the body to ground, None:
        it does not."""
        return None

    def rows(self) -> np.ndarray:
        """Vector dofs its results read."""
        return np.unique(self.vector_local)

    def _nodal(self, displacement) -> np.ndarray:
        """(k, w / d, d) trace values of a flat or (n, d) displacement."""
        return np.asarray(displacement).reshape(-1, self.rule.dimension)[self.local]

    # ---- contact protocol ----
    def bind(self, *_) -> None:
        """The facets were placed by attach (the owner's system assembles first); subclasses reset their history."""

    def save(self):
        return None

    def restore(self, state) -> None:
        pass

    def refresh_candidates(self, displacement) -> bool:
        return False

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        local = -np.einsum('kab,kb->ka', self.blocks, np.asarray(displacement)[self.vector_local])
        force = np.zeros(n_vector)
        scatter_add(force, self.vector_local, local)
        extra = self._constant_force(t, motion_scale)
        if extra is not None:
            scatter_add(force, self.vector_local, extra)
        return force, lambda: [(None, self.blocks)], {}

    def _constant_force(self, t, motion_scale):
        return None

    def accept(self, record) -> None:
        """No history: the owner keeps the converged displacement its results read."""


class SpringSupport(SurfaceTerm):
    """Springs per area from the solid's surface facets to ground: stiffness ('normal', (k_n, k_t)) or ('axes', (k_x,
    k_y[, k_z])) [Pa/m], damping alike [Pa s/m] or None (module header)."""

    kind = 'spring support'
    columns = ('area', 'u_max', 'energy')

    def __init__(self, name, facets, stiffness, damping=None):
        super().__init__(name, facets)
        self.stiffness, self.damping = stiffness, damping
        numbers = tuple(stiffness[1]) + (() if damping is None else tuple(damping[1]))
        if not any(float(number) > 0.0 for number in numbers):
            raise ValueError(f"{self.kind} '{self.name}': every stiffness and damping is 0")

    def attach(self, dofs, solid, axisymmetric) -> None:
        pairs = _facet_elements(dofs.mesh)[self.requested].astype(np.int64)
        first, second = side_members(pairs, solid)
        kept = first != second
        if not kept.any():
            raise ValueError(f"{self.kind} '{self.name}': none of its {self.requested.size} facets lies on the surface "
                             'of the solid (a facet between two solid elements is no surface)')
        self.facets = self.requested[kept]
        elements = np.where(first, pairs[:, 0], pairs[:, 1])[kept]
        self.rule = FacetRule(dofs, self.facets, elements, axisymmetric)
        self.n_vector = self.rule.dimension * dofs.n_dofs
        what = f"{self.kind} '{self.name}'"
        self.tensor = _tensor(self.stiffness, self.rule.normals, what)
        self._place(facet_trace_dofs(dofs, self.facets, elements), self.rule.mass_blocks(self.tensor))
        self.damping_tensor = self.damping_blocks = None
        if self.damping is not None and any(float(value) > 0.0 for value in self.damping[1]):
            self.damping_tensor = _tensor(self.damping, self.rule.normals, what)
            self.damping_blocks = self.rule.mass_blocks(self.damping_tensor)

    def support_rows(self):
        largest = float(np.abs(self.tensor).max())
        if not largest > 0.0:
            return None
        values, vectors = np.linalg.eigh(self.tensor / largest)
        directions = np.sqrt(np.maximum(values, 0.0))[..., None] * np.swapaxes(vectors, -1, -2)   # (k, q, a, d)
        k, q, d, _ = directions.shape
        inside = np.repeat(self.rule.weights.reshape(-1) > 0.0, d)
        anchors = np.broadcast_to(self.local[:, 0][:, None, None], (k, q, d)).reshape(-1)
        points = np.broadcast_to(self.rule.points[:, :, None, :], (k, q, d, d)).reshape(-1, d)
        return anchors[inside], points[inside], directions.reshape(-1, d)[inside]

    def force(self, displacement, velocity=None) -> np.ndarray:
        """(d,) force of the springs (and dampers) on the solid."""
        moved = self.rule.values(self._nodal(displacement))
        traction = -np.einsum('kqab,kqb->kqa', self.tensor, moved)
        if velocity is not None and self.damping_tensor is not None:
            traction = traction - np.einsum('kqab,kqb->kqa', self.damping_tensor,
                                            self.rule.values(self._nodal(velocity)))
        return np.einsum('kq,kqa->a', self.rule.weights, traction)

    def result(self, displacement, velocity=None) -> dict:
        """{'force' (d,), 'values' of `columns`} of a real displacement."""
        moved = self.rule.values(self._nodal(displacement))
        energy = 0.5 * float(np.einsum('kq,kqa,kqab,kqb->', self.rule.weights, moved, self.tensor, moved,
                                       optimize=True))
        return {'force': self.force(displacement, velocity),
                'values': (float(self.rule.weights.sum()), float(np.linalg.norm(moved, axis=-1).max()), energy)}


class InterfaceLayer(SurfaceTerm):
    """Elastic layer on interior facets with doubled dofs (system.split_interfaces): side 0 is the element beside each
    facet named by `elements` (k,) mesh indices aligned with `facets`, the normal points from it to side 1. stiffness as
    SpringSupport; opening [m/K]: the free thermal opening per kelvin of the mean of the two elements' temperature
    changes (needs normal / tangential stiffness); thermal(t) -> dT per element or None is the nonlinear solids' input,
    the linear ones pass theirs to thermal_load. debonded: bool per facet or None, the part cracked from the start: no
    traction (matrix), and in the nonlinear solids, which call evaluate, pressure where its faces close. critical
    [J/m^2] or None: the energy release rate the fronts are compared with (crack_fronts)."""

    kind = 'interface layer'
    couples = True
    columns = ('area', 'opening_min', 'opening_max', 'slip_max', 'traction_n_max', 'traction_t_max', 'energy')
    nodal = False           # points at the trace nodes; with a crack always (Gauss points ripple at its front)
    fronts = None           # crack_fronts.CrackFronts of an attached layer with a crack

    def __init__(self, name, facets, elements, stiffness, opening=0.0, thermal=None, debonded=None, critical=None):
        facets, elements = np.asarray(facets, dtype=np.int64), np.asarray(elements, dtype=np.int64)
        super().__init__(name, facets)
        if self.requested.size != facets.size or elements.shape != facets.shape:
            raise ValueError(f"{self.kind} '{self.name}': one side-0 element per distinct facet is needed")
        self.side_elements = elements[np.argsort(facets, kind='stable')]
        self.stiffness = stiffness
        self.opening = float(opening)
        if self.opening and stiffness[0] != 'normal':
            raise ValueError(f"{self.kind} '{self.name}': a thermal opening needs normal / tangential stiffness")
        if not any(float(number) > 0.0 for number in stiffness[1]):
            raise ValueError(f"{self.kind} '{self.name}': every stiffness is 0")
        self.thermal = thermal
        count = self.requested.size
        debonded = np.zeros(count, dtype=bool) if debonded is None else np.asarray(debonded, dtype=bool)
        if debonded.shape != (count,):
            raise ValueError(f"{self.kind} '{self.name}': the initial crack needs one flag per facet")
        self.debonded = debonded[np.argsort(facets, kind='stable')]
        if self.debonded.all():
            raise ValueError(f"{self.kind} '{self.name}': the initial crack covers the whole interface")
        if self.debonded.any() and stiffness[0] != 'normal':
            raise ValueError(f"{self.kind} '{self.name}': a crack needs normal / tangential stiffness")
        self.critical = critical
        self.front_history = []

    def attach(self, dofs, solid, axisymmetric) -> None:
        pairs = _facet_elements(dofs.mesh)[self.requested].astype(np.int64)
        first, second = side_members(pairs, solid)
        if not (first & second).all():
            raise ValueError(f"{self.kind} '{self.name}': {int((~(first & second)).sum())} of its facets have no solid "
                             'element on one side')
        self.facets = self.requested
        side0 = self.side_elements
        if not np.all((pairs[:, 0] == side0) | (pairs[:, 1] == side0)):
            raise ValueError(f"{self.kind} '{self.name}': a side-0 element is not beside its facet")
        side1 = np.where(pairs[:, 0] == side0, pairs[:, 1], pairs[:, 0])
        self.pairs = np.stack([side0, side1], axis=1)
        self.rule = FacetRule(dofs, self.facets, side0, axisymmetric, nodal=self.nodal or self.debonded.any())
        self.n_vector = self.rule.dimension * dofs.n_dofs
        self.tensor = (_tensor(self.stiffness, self.rule.normals, f"{self.kind} '{self.name}'")
                       * self._bonded_facets()[:, None, None, None])
        traces = [facet_trace_dofs(dofs, self.facets, side) for side in (side0, side1)]
        if np.all(traces[0] == traces[1]):
            raise RuntimeError(f"{self.kind} '{self.name}': its dofs are not doubled (split_interfaces first)")
        self._place(np.concatenate(traces, axis=1), self._jump_blocks(self.rule.mass_blocks(self.tensor)))
        self.fronts = CrackFronts(dofs, self) if self.debonded.any() else None
        self.front_history = []

    @staticmethod
    def _jump_blocks(mass) -> np.ndarray:
        return np.concatenate([np.concatenate([mass, -mass], axis=2), np.concatenate([-mass, mass], axis=2)], axis=1)

    def joined_dofs(self) -> tuple:
        """Facets bonded in every direction join their two bodies (a layer without shear stiffness does not)."""
        smallest = np.linalg.eigvalsh(self.tensor).min(axis=(1, 2)) > 0.0
        bonded = np.flatnonzero(smallest & self._bonded_facets())
        return self.local[bonded, 0], self.local[bonded, self.local.shape[1] // 2]

    def _bonded_facets(self) -> np.ndarray:
        return ~self.debonded

    # ---- thermal opening ----
    def _facet_change(self, temperature_change) -> np.ndarray:
        """(k,) mean temperature change [K] of the elements on both sides."""
        return np.asarray(temperature_change, dtype=np.float64)[self.pairs].mean(axis=1)

    def _free_opening(self, temperature_change):
        """(k, 1) free opening [m], None without."""
        if temperature_change is None or not self.opening:
            return None
        return (self.opening * self._facet_change(temperature_change))[:, None]

    def _opening_load(self, free_opening) -> np.ndarray:
        """(k, w) nodal loads of a free opening (k, 1): -int N^T k_n d_th n on side 0, + on side 1 (none of it on a
        cracked facet)."""
        push = self.rule.load_blocks(self._opening_traction(free_opening))
        push = push.reshape(len(push), -1)
        return np.concatenate([-push, push], axis=1)

    def _opening_traction(self, free_opening) -> np.ndarray:
        bonded = self._bonded_facets()[:, None, None]
        return float(self.stiffness[1][0]) * free_opening[..., None] * bonded * self.rule.normals

    def thermal_load(self, temperature_change):
        """Flat load vector of the free opening at element temperature changes [K], None without one."""
        free_opening = self._free_opening(temperature_change)
        if free_opening is None or not np.any(free_opening):
            return None
        load = np.zeros(self.n_vector)
        scatter_add(load, self.vector_local, self._opening_load(free_opening))
        return load

    def _temperature_change(self, t, motion_scale):
        rise = None if self.thermal is None else self.thermal(t)
        return None if rise is None else motion_scale * np.asarray(rise, dtype=np.float64)

    def _constant_force(self, t, motion_scale):
        free_opening = self._free_opening(self._temperature_change(t, motion_scale))
        return None if free_opening is None else self._opening_load(free_opening)

    # ---- results ----
    def jump(self, displacement) -> np.ndarray:
        """(k, q, d) displacement jump u_1 - u_0 at the points."""
        nodal = self._nodal(displacement)
        half = nodal.shape[1] // 2
        return self.rule.values(nodal[:, half:] - nodal[:, :half])

    def force(self, displacement, temperature_change=None) -> np.ndarray:
        """(d,) force of the layer on side 0."""
        return np.einsum('kq,kqa->a', self.rule.weights, self._traction(self.jump(displacement), temperature_change))

    def _traction(self, jump, temperature_change) -> np.ndarray:
        traction = np.einsum('kqab,kqb->kqa', self.tensor, jump)
        free_opening = self._free_opening(temperature_change)
        if free_opening is not None:
            traction = traction - self._opening_traction(free_opening)
        if self.closes:
            closed = self._closed(jump, free_opening)[0]
            traction = traction + closed[..., None] * self.rule.normals
        return traction

    # ---- crack ----
    closes = False   # True: the cracked facets press on each other (bind of the nonlinear solids)

    def _closed(self, jump, free_opening) -> tuple:
        """(normal traction (k, q) <= 0 of cracked facets that touch, its slope over the opening)."""
        opening = np.einsum('kqa,kqa->kq', jump, self.rule.normals)
        if free_opening is not None:
            opening = opening - free_opening
        slope = float(self.stiffness[1][0]) * ((opening < 0.0) & self.debonded[:, None])
        return slope * opening, slope

    def bind(self, *_) -> None:
        self.closes = bool(self.debonded.any())
        self.front_history = []

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        force, tangent, record = super().evaluate(displacement, t, n_vector, motion_scale)
        if not self.closes:
            return force, tangent, record
        free_opening = self._free_opening(self._temperature_change(t, motion_scale))
        traction, slope = self._closed(self.jump(displacement), free_opening)
        blocks = self.blocks
        if slope.any():
            push = self.rule.load_blocks(traction[..., None] * self.rule.normals).reshape(len(slope), -1)
            scatter_add(force, self.vector_local, np.concatenate([push, -push], axis=1))
            outer = self.rule.normals[..., :, None] * self.rule.normals[..., None, :]
            blocks = blocks + self._jump_blocks(self.rule.mass_blocks(slope[..., None, None] * outer))
        fronts = self.fronts.jump(displacement)
        return force, lambda: [(None, blocks)], {'time': float(t), 'scale': float(motion_scale), 'fronts': fronts,
                                                 'free_opening': free_opening}

    def accept(self, record) -> None:
        """One row per crack front (front_history)."""
        if record:
            self._add_front_rows(record['time'], record['scale'], record['fronts'], record['free_opening'])

    def record_fronts(self, t, replace_same_time, displacement, temperature_change) -> None:
        """Linear solids: the fronts of the solved state at t."""
        if self.fronts is None or not self.fronts.count:
            return
        if replace_same_time and self.front_history and self.front_history[-1][0] == t:
            del self.front_history[-self.fronts.count:]
        self._add_front_rows(t, 1.0, self.fronts.jump(displacement), self._free_opening(temperature_change))

    def _add_front_rows(self, t, scale, jump, free_opening) -> None:
        opening, slip = self.fronts.parts(jump)
        if free_opening is not None:
            opening = opening - free_opening[self.fronts.rows, 0]
        normal, tangential = (0.5 * float(value) for value in self.stiffness[1])
        energies = np.column_stack([normal * np.maximum(opening, 0.0) ** 2, tangential * slip])
        self.front_history += self.fronts.rows_at(t, scale, energies, self.critical)

    @property
    def front_columns(self) -> tuple:
        """(names, units) of front_history."""
        return self.fronts.columns(self.critical is not None)


    def _point_values(self, jump, traction) -> tuple:
        """(opening, slip, normal traction, shear traction) (k, q) each."""
        normals = self.rule.normals
        opening, normal = (np.einsum('kqa,kqa->kq', field, normals) for field in (jump, traction))
        slip = np.linalg.norm(jump - opening[..., None] * normals, axis=-1)
        return opening, slip, normal, np.linalg.norm(traction - normal[..., None] * normals, axis=-1)

    def result(self, displacement, temperature_change=None) -> dict:
        """{'force' (d,) on side 0, 'values' of `columns`} of a real displacement."""
        jump = self.jump(displacement)
        traction = self._traction(jump, temperature_change)
        opening, slip, normal, shear = self._point_values(jump, traction)
        free_opening = self._free_opening(temperature_change)
        elastic = jump if free_opening is None else jump - free_opening[..., None] * self.rule.normals
        weights = self.rule.weights
        energy = 0.5 * float(np.einsum('kq,kqa,kqa->', weights, traction, elastic))
        return {'force': np.einsum('kq,kqa->a', weights, traction),
                'values': (float(weights.sum()), float(opening.min()), float(opening.max()), float(slip.max()),
                           float(normal.max()), float(shear.max()), energy)}

    def points(self, displacement, temperature_change=None) -> list:
        """Rows (x, y[, z], opening, slip, normal traction, shear traction) of every point, sorted by position."""
        jump = self.jump(displacement)
        columns = self._point_values(jump, self._traction(jump, temperature_change))
        return self._sorted_rows(columns)

    def _sorted_rows(self, columns) -> list:
        points = self.rule.points.reshape(-1, self.rule.dimension)
        table = np.column_stack([points, *(column.reshape(-1) for column in columns)])
        order = np.lexsort(tuple(np.round(points[:, axis] / max(float(np.abs(points).max()), 1e-300), 9)
                                 for axis in reversed(range(self.rule.dimension))))
        return [[float(value) for value in row] for row in table[order]]
