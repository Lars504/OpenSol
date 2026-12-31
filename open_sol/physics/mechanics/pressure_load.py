"""Pressure on the surface of the nonlinear solids (nonlinear_solid.py on triangles, nonlinear_solid3d.py on
tetrahedra): PressureLoad, a pressure p(t) that pushes along the normal of the deformed surface on its deformed area (a
follower load) or, `follows` False, along the normal and on the area of the undeformed one (a dead load); the kernels
on P1 / P2 edges and faces; NonlinearPressureLoads, the solids' part (adding loads, the build checks, the unsymmetric
part of the load stiffness in Newton, the result table). Host numpy; scipy inside functions."""
# f . v = -p int n . v da over the loaded surface, n the unit normal out of the solid, positions x = X + u in the P1 /
# P2 trace basis (isoparametric, curved 2D edges included), per facet with s = +-1 the side of the solid:
#   planar (plane strain, per m of depth)  f_ai = -p s int N_a (J x')_i dxi,             J = [[0, 1], [-1, 0]]
#   axisymmetric (whole ring, deformed r)  f_ai = -p s int 2 pi r N_a (J x')_i dxi
#   3D                                     f_ai = -p s int N_a (x,1 x x,2)_i d(b1, b2)   over the reference triangle
# Load stiffness K_p = -df / du (added to the tangent of f_int):
#   planar        p s int N_a N_b' J_ij dxi;   axisymmetric adds p s int 2 pi N_a N_b (J x')_i delta_j0
#   3D            p s int N_a eps_ijk (N_b,1 x,2 - N_b,2 x,1)_k
# The rules integrate these polynomials exactly, so a closed surface has no resultant force and moment, and the
# unsymmetric part of K_p cancels between neighbouring facets under one pressure (the load is then the gradient of p x
# the enclosed volume). It survives on the rim of the loaded surface only and there on free displacements: nothing is
# left where the rim is held, lies on a symmetry plane or on the axis. A free rim, or a jump of p, makes the load
# non-conservative.
# Newton: the 'linear' role factorises symmetric tangents, so tangent() returns the symmetric part of K_p, and `_newton`
# completes the step with the unsymmetric part S by GMRES on K + S preconditioned by that factor
# (pcg.kept_factor_krylov): S has a few rows (the rim), so a few back substitutions keep the convergence quadratic. When
# GMRES misses its target the symmetric step is taken (linear convergence, at worst a cut increment); the residual is
# exact in every case. K_p can make the tangent indefinite (`curved`: LDL^T instead of Cholesky). A pressure at which a
# body buckles or balloons is a limit point: load control cannot follow the path beyond it, the increments are cut until
# the solve fails, or Newton lands on another equilibrium. Instability by oscillation (flutter of a body with a free
# rim) shows in a dynamic study only.
# A small-strain law writes equilibrium on the undeformed body (int sigma : grad du dV), so a load on the deformed
# surface adds terms of an order the rest of its equations drops: such solids take the dead form (follows False).
# volume_change = int_0^1 int -n . u da ds along X + s u: the volume the surface swept in the direction of the push,
# exact for the polynomials (two Gauss points in s); on a closed cavity, or one closed by symmetry planes, its growth.
from functools import lru_cache

import numpy as np

from ...core.model_check import model_check_of
from ...core.solver_base import ResultNotSolved
from ...fem.elasticity import RING, component_dofs
from ...fem.fixed_pattern import scatter_add
from ...fem.interface_layers import facet_trace_dofs, trace_basis
from ...fem.mesh import side_members
from .interface_terms import AXES, SurfaceTerm, _facet_elements

KRYLOV_TOLERANCE = 1e-6     # error of a Newton step completed by GMRES, relative to the step
KRYLOV_ITERATIONS = 40      # back substitutions at most per Newton step for the unsymmetric part
CANCELLED = 1e-9            # entries of S below this fraction of its largest facet entry are round-off
SMALL_STRAIN_CONSEQUENCE = ('the law ignores the rotation and the change of area that the load follows, so terms of '
                            'that order are included on one side of the balance only')
_TURN = np.array([[0.0, 1.0], [-1.0, 0.0]])
_LEVI = np.zeros((3, 3, 3))
for _i, _j, _k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _LEVI[_i, _j, _k], _LEVI[_i, _k, _j] = 1.0, -1.0
_CONTACT_FACETS = {2: ('edges', 'slave_edges', 'master_edges'), 3: ('edges', 'slave_faces', 'master_faces')}


# ---- kernels: unit pressure, positions (k, n, d) of the trace nodes, sides (k,) +-1 ----
@lru_cache(maxsize=None)
def _edge_rule(order, axisymmetric) -> tuple:
    """(basis (q, n), its derivatives (q, n), weights (q,)) on an edge in trace order."""
    from ...fem.quadrature import gauss_line
    t, weights = gauss_line(order + (order - 1) + (order if axisymmetric else 0))
    return (*trace_basis(order, np.asarray(t)), np.asarray(weights))


@lru_cache(maxsize=None)
def _face_rule(order) -> tuple:
    """(basis (q, n), its derivatives (q, n, 2) along the first two edges, weights (q,) summing to 1/2) on a face."""
    from ...fem.assembly3d import _face_basis, _face_basis_derivatives
    from ...fem.quadrature3d import triangle_face_rule
    barycentric, weights = triangle_face_rule(order + 2 * (order - 1))
    return _face_basis(order, barycentric), _face_basis_derivatives(order, barycentric), 0.5 * np.asarray(weights)


def _edge_normals(order, positions, sides, axisymmetric) -> tuple:
    """(outward normals x |dx / dxi| (k, q, 2), weights (k, q) incl. the ring)."""
    values, slopes, weights = _edge_rule(order, axisymmetric)
    tangents = np.einsum('qn,knd->kqd', slopes, positions)
    ring = RING * (positions[..., 0] @ values.T) if axisymmetric else np.ones((len(positions), len(weights)))
    return sides[:, None, None] * (tangents @ _TURN.T), weights * ring


def edge_forces(order, positions, sides, axisymmetric=False) -> tuple:
    """(nodal forces (k, n, 2), deformed length or ring area) of unit pressure on edges."""
    normals, weights = _edge_normals(order, positions, sides, axisymmetric)
    values = _edge_rule(order, axisymmetric)[0]
    forces = -np.einsum('kq,kqd,qn->knd', weights, normals, values, optimize=True)
    return forces, float(np.sum(weights * np.hypot(normals[..., 0], normals[..., 1])))


def edge_stiffness(order, positions, sides, axisymmetric=False) -> np.ndarray:
    """(k, 2 n, 2 n) load stiffness -df / du of unit pressure on edges, interleaved (unsymmetric)."""
    values, slopes, rule = _edge_rule(order, axisymmetric)
    normals, weights = _edge_normals(order, positions, sides, axisymmetric)
    blocks = np.einsum('kq,qa,qb,ij->kaibj', sides[:, None] * weights, values, slopes, _TURN, optimize=True)
    if axisymmetric:
        blocks[..., 0] += RING * np.einsum('q,kqi,qa,qb->kaib', rule, normals, values, values, optimize=True)
    width = 2 * positions.shape[1]
    return blocks.reshape(len(positions), width, width)


def face_forces(order, positions, sides, axisymmetric=False) -> tuple:
    """(nodal forces (k, n, 3), deformed area) of unit pressure on faces (never axisymmetric)."""
    values, derivatives, weights = _face_rule(order)
    along = np.einsum('qnm,knd->kqmd', derivatives, positions)
    normals = sides[:, None, None] * np.cross(along[:, :, 0], along[:, :, 1])
    forces = -np.einsum('q,kqd,qn->knd', weights, normals, values, optimize=True)
    return forces, float(np.sum(weights * np.linalg.norm(normals, axis=-1)))


def face_stiffness(order, positions, sides, axisymmetric=False) -> np.ndarray:
    """(k, 3 n, 3 n) load stiffness -df / du of unit pressure on faces, interleaved (unsymmetric)."""
    values, derivatives, weights = _face_rule(order)
    along = np.einsum('qnm,knd->kqmd', derivatives, positions)
    products = np.einsum('q,qa,qbm->mqab', weights, values, derivatives)
    vectors = (np.einsum('qab,kqd->kabd', products[0], along[:, :, 1], optimize=True)
               - np.einsum('qab,kqd->kabd', products[1], along[:, :, 0], optimize=True))
    blocks = np.einsum('k,kabc,ijc->kaibj', sides, vectors, _LEVI, optimize=True)
    width = 3 * positions.shape[1]
    return blocks.reshape(len(positions), width, width)


def outward_sides(mesh, facets, elements) -> np.ndarray:
    """(k,) +1 where the normal of a mesh facet (2D: J x (end 1 - end 0); 3D: the cross product of its first two
    edges) points out of its element, else -1."""
    points = mesh.points
    if points.shape[1] == 3:
        corners, cells = points[mesh.faces[facets]], mesh.tets
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    else:
        corners, cells = points[mesh.edges[facets]], mesh.triangles
        normals = (corners[:, 1] - corners[:, 0]) @ _TURN.T
    outward = corners.mean(axis=1) - points[cells[elements]].mean(axis=1)
    return np.where(np.einsum('kd,kd->k', normals, outward) < 0.0, -1.0, 1.0)


class PressureLoad(SurfaceTerm):
    """Pressure `pressure` (callable of t) [Pa] on the solid's surface facets (module header): > 0 pushes on the solid,
    < 0 pulls. It runs through the contact protocol (contact.py header) without rounds, history or candidates: `curved`
    and tangent blocks only when it follows the surface. bind() keeps the facets beside exactly one solid element;
    n_interior counts the dropped ones between two."""

    kind = 'pressure load'

    def __init__(self, name, facets, pressure, follows=True):
        super().__init__(name, facets)
        self.pressure = pressure
        self.follows = bool(follows)
        self.curved = self.follows
        self.n_interior = 0
        self.state = None

    def bind(self, dofs, *layout) -> None:
        """The surface facets on the solid's map; layout: the rest of the owner's bind arguments, 2D (full_dofs,
        n_global, axisymmetric, youngs_max), 3D (solid (n_elements,), youngs_max)."""
        mesh = dofs.mesh
        self.dimension = mesh.points.shape[1]
        solid, self.axisymmetric = ((layout[0], False) if self.dimension == 3
                                    else (dofs.element_position >= 0, bool(layout[2])))
        pairs = _facet_elements(mesh)[self.requested].astype(np.int64)
        first, second = side_members(pairs, solid)
        kept = first != second
        self.n_interior = int(np.count_nonzero(first & second))
        if not kept.any():
            raise ValueError(f"{self.kind} '{self.name}': none of its {self.requested.size} facets lies on the surface "
                             'of the solid (between two solid elements, or beside none with youngs_modulus > 0)')
        self.facets = self.requested[kept]
        self.elements = np.where(first, pairs[:, 0], pairs[:, 1])[kept]
        self.sides = outward_sides(mesh, self.facets, self.elements)
        self.order = dofs.order
        self.trace = facet_trace_dofs(dofs, self.facets, self.elements)   # not `local`: ends of an interface may load
        self.vector_local = component_dofs(self.trace, self.dimension)
        self.reference = np.asarray(dofs.dof_points(), dtype=np.float64)[self.trace]   # (k, n, d)
        self._forces, self._stiffness = ((face_forces, face_stiffness) if self.dimension == 3
                                         else (edge_forces, edge_stiffness))
        self._undeformed = None if self.follows else self._unit_forces(self.reference)
        self.state = None

    @property
    def groups(self) -> list:
        """Pattern groups (2D vector dofs, 3D scalar dofs); a dead load adds no block."""
        if not self.follows:
            return []
        return [self.vector_local if self.dimension == 2 else self.trace]

    def _unit_forces(self, positions) -> tuple:
        return self._forces(self.order, positions, self.sides, self.axisymmetric)

    def evaluate(self, displacement, t, n_vector, motion_scale=1.0) -> tuple:
        pressure = motion_scale * float(self.pressure(t))
        if not np.isfinite(pressure):
            raise ValueError(f"{self.kind} '{self.name}': the pressure at t = {t:.6g} s is not finite")
        moved = np.asarray(displacement, dtype=np.float64).reshape(-1, self.dimension)[self.trace]
        unit, area = self._unit_forces(self.reference + moved) if self.follows else self._undeformed
        local = pressure * unit
        force = np.zeros(n_vector)
        scatter_add(force, self.vector_local, local)
        record = {'pressure': pressure, 'force': local.sum(axis=(0, 1)), 'area': area, 'displacement': moved}

        def tangent():
            if not self.follows:
                return []
            blocks = self._load_stiffness(record)
            return [(None, 0.5 * (blocks + blocks.transpose(0, 2, 1)))]

        return force, tangent, record

    def _load_stiffness(self, record) -> np.ndarray:
        return record['pressure'] * self._stiffness(self.order, self.reference + record['displacement'], self.sides,
                                                    self.axisymmetric)

    def skew_blocks(self, record) -> np.ndarray:
        """(k, w, w) unsymmetric part (K_p - K_p^T) / 2 at an evaluated state."""
        blocks = self._load_stiffness(record)
        return 0.5 * (blocks - blocks.transpose(0, 2, 1))

    def accept(self, record) -> None:
        self.state = record

    def volume_change(self) -> float:
        """Volume swept by the surface in the direction of the push up to the last converged state (module header)."""
        moved = self.state['displacement']
        if not self.follows:   # small displacements: the undeformed surface
            return float(np.sum(self._undeformed[0] * moved))
        offset = 0.5 / np.sqrt(3.0)
        return 0.5 * sum(float(np.sum(self._unit_forces(self.reference + share * moved)[0] * moved))
                         for share in (0.5 - offset, 0.5 + offset))


def skew_operator(loads, free, weight=1.0):
    """Host CSR (free x free dofs) of weight x the unsymmetric part of the load stiffness of `loads` ((PressureLoad,
    record) pairs); None when it cancels (module header)."""
    from scipy.sparse import coo_matrix
    number = np.cumsum(free) - 1
    n_free = int(np.count_nonzero(free))
    rows, columns, values, largest = [], [], [], 0.0
    for load, record in loads:
        blocks = weight * load.skew_blocks(record)
        largest = max(largest, float(np.abs(blocks).max(initial=0.0)))
        dofs = load.vector_local
        first = np.broadcast_to(dofs[:, :, None], blocks.shape)
        second = np.broadcast_to(dofs[:, None, :], blocks.shape)
        kept = free[first] & free[second]
        rows.append(number[first[kept]])
        columns.append(number[second[kept]])
        values.append(blocks[kept])
    matrix = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                        shape=(n_free, n_free)).tocsr()
    matrix.data[np.abs(matrix.data) <= CANCELLED * largest] = 0.0
    matrix.eliminate_zeros()
    return matrix if matrix.nnz else None


class NonlinearPressureLoads:
    """NonlinearSolidPhysics's part of the pressure loads (2D and 3D): they join `contacts`."""

    n_load_stiffness_solves = 0   # back substitutions spent on the unsymmetric part of load stiffnesses

    def add_pressure_load(self, name, facets, pressure, follows=True) -> PressureLoad:
        """Pressure [Pa] (a number or a callable of t; > 0 pushes on the solid) on mesh facets (2D edges, 3D faces) of
        the solid's surface; follows: along the normal and on the area of the deformed surface, else the undeformed."""
        if not callable(pressure):
            constant = float(pressure)

            def pressure(t):
                return constant
        load = PressureLoad(name, facets, pressure, follows)
        self.contacts.append(load)
        self._dirty = True
        return load

    def _check_pressure_loads(self) -> None:
        """At assembly, laws and loads placed: a follower load beside a small-strain law is refused (override), facets
        inside the solid or shared with a contact are reported."""
        loads = [contact for contact in self.contacts if isinstance(contact, PressureLoad)]
        if not loads:
            return
        check = model_check_of(self.domain)
        finite = np.zeros(self.domain.n_elements, dtype=bool)
        for group in self._points.groups:
            if group.law.finite:
                finite[group.elements] = True
        touching = [np.asarray(getattr(contact, name)) for contact in self.contacts
                    if not isinstance(contact, PressureLoad) for name in _CONTACT_FACETS[loads[0].dimension]
                    if getattr(contact, name, None) is not None]
        for load in loads:
            what = f"{self._label()}: {load.kind} '{load.name}'"
            small = int(np.count_nonzero(~finite[load.elements]))
            if load.follows and small:
                check.refuse(f'{what}: {small} of its {load.facets.size} facets follow the deformed surface beside a '
                             'small-strain material law; let the pressure act on the undeformed surface there, or '
                             'give that body a hyperelastic law', SMALL_STRAIN_CONSEQUENCE,
                             key=(self.name, load.name, 'small strain'))
            if load.n_interior:
                check.warn(f'{what}: {load.n_interior} of its facets lie between two solid elements',
                           'no pressure acts there; only the surface of the solid is loaded',
                           key=(self.name, load.name, 'interior'))
            shared = sum(int(np.isin(load.facets, facets).sum()) for facets in touching)
            if shared:
                check.warn(f'{what}: {shared} of its facets also belong to a contact',
                           'where that contact closes the pressure stays on and adds to the contact pressure (as if '
                           'the fluid reached between the bodies)', key=(self.name, load.name, 'contact'))

    def _with_load_stiffness(self, update, reduced, rhs, weight, records):
        """The Newton update with the unsymmetric part of the load stiffnesses (module header): update = K^-1 rhs on the
        held factor of the symmetric tangent K = reduced; unchanged where that part cancels or GMRES fails."""
        loads = [(contact, record) for contact, record in zip(self.contacts, records)
                 if isinstance(contact, PressureLoad) and contact.follows and record['pressure'] != 0.0]
        skew = skew_operator(loads, self.system.free, weight) if loads else None
        self._unsymmetric_load = skew is not None
        if skew is None:
            return update
        from ...solvers.pcg import kept_factor_krylov
        solution, iterations = kept_factor_krylov(self.system.solve_last_tangent, reduced + skew, rhs, KRYLOV_TOLERANCE,
                                                  KRYLOV_ITERATIONS, initial=update, positive_definite=False)
        self.n_load_stiffness_solves += iterations
        return update if solution is None else solution

    def pressure_table(self, load) -> dict:
        """Result 'table' of a load at the last converged state: the pressure [Pa], its resultant force on the solid
        (axisymmetric: F_x the sum of the radial ring forces), the loaded area and the swept volume."""
        if load.state is None:
            raise ResultNotSolved(f"{self._label()}: {load.kind} '{load.name}' needs a solve first")
        ring = load.dimension == 3 or load.axisymmetric
        names = [f'F_{axis}' for axis in AXES[:load.dimension]]
        columns = ['applied_pressure', *names, 'area', 'volume_change']
        values = [load.state['pressure'], *(float(value) for value in load.state['force']), load.state['area'],
                  load.volume_change()]
        return {'kind': 'table', 'columns': ['feature', *columns],
                'units': ['', 'Pa', *(self.force_unit for _ in names), 'm^2' if ring else 'm',
                          'm^3' if ring else 'm^2'],
                'rows': [[load.name, *values]], **dict(zip(columns, values))}
