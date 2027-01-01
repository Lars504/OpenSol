"""Kelly error indicator of the element-mesh solids: eta^2 per element from the traction jumps over element edges and
faces (triangles and tetrahedra alike), and KnownTractions, what acts on the solid's surface: dead tractions,
pressures, springs, interface layers, crack faces and contact. The solids (solver_fem, solver_fem3d, nonlinear_solid,
nonlinear_solid3d) hand in their element tractions. Host numpy."""
# eta_K^2 = sum over its facets of share h_F / c_K int_F |r|^2 dS, r = T_0 - T_1 - t between two solid elements (T_s =
# the traction of side s's own stress on the normal out of side 0; share 1/2 to each), r = T - t on the surface (share
# 1), t the known traction there (0: free). Not node averages: those hide the jump. h_F: edge length, 3D the side of
# the equilateral triangle of the face's area; c_K: the element's longitudinal stiffness, so eta^2 is an energy (per
# depth in planar 2D). Volume forces enter only through the jumps they cause.
# Held components: r_i = 0 on a surface facet whose trace dofs are all held in u_i (the support takes that traction: a
# clamp, a mirror plane's normal component, a prescribed displacement). A mirror plane keeps its shear components: they
# must vanish there.
# Facets whose dofs are doubled (interface layers, cohesive interfaces, cracks) are two surfaces, each with the
# traction its layer (or crack pressure) puts on it, never a jump between continuous material. The end facets of a
# layer inside the body share their tip node but are ordinary interior facets.
# Periodic sides (2D cells with a periodic displacement): T_hi + T_lo of the two partner edges, each on its own outward
# normal, half of it to each element.
# Everything is per reference area (nominal): a pressure that follows the surface is pulled back by Nanson's formula, t
# dS = -p n ds. Contact with a rigid obstacle: the nodal contact tractions of the last converged state interpolated by
# the facet's trace (P2 faces: linearly from the corner tractions recovered from the nodal forces, contact3d). Left
# out (r = 0, listed in KnownTractions.left_out): the facets of mortar pairs, whose traction lives on a cut mesh, and
# cohesive interfaces on P2 faces; the elements there are judged by their other facets.
import math

import numpy as np

from ...core.model_check import model_check_of
from ...fem.assembly3d import _face_basis_derivatives
from ...fem.fixed_pattern import scatter_rows
from ...fem.indicators import CHUNK_ITEMS, EDGE_DEGREE, add_edge_terms, edge_sides, split_sides
from ...fem.indicators3d import face_sides
from ...fem.interface_layers import facet_trace_dofs, trace_basis
from .cohesive import CohesiveInterface
from .interface_terms import InterfaceLayer, SpringSupport, _tensor
from .pressure_load import _TURN


def _dimension(dofs) -> int:
    return dofs.mesh.points.shape[1]


def _n_facets(mesh) -> int:
    return len(mesh.faces) if mesh.points.shape[1] == 3 else len(mesh.edges)


class KnownTractions:
    """The surface tractions [Pa, per reference area] of one shown state on the facets of a solid Lagrange map `dofs`
    (2D: the solid's, 3D: the full mesh's), added one by one; residual() takes them from the element tractions."""

    def __init__(self, dofs, displacement=None, velocity=None):
        self.dofs, self.dimension = dofs, _dimension(dofs)
        shape = (dofs.n_dofs, self.dimension)
        self.displacement = None if displacement is None else np.asarray(displacement).reshape(shape)
        self.velocity = None if velocity is None else np.asarray(velocity).reshape(shape)
        self.applied = np.zeros((_n_facets(dofs.mesh), self.dimension))
        self.skipped = np.zeros(_n_facets(dofs.mesh), dtype=bool)
        self.left_out = []   # names of the features whose traction is not known
        self._terms = []     # (sorted facets, function(positions in them, one-sided sides) -> (k, q, d) traction)

    def add_traction(self, facets, traction) -> None:
        """A dead traction: (d,) numbers on every listed facet (listed twice: counts twice), or (n_facets, d)."""
        facets = np.asarray(facets, dtype=np.int64)
        traction = np.asarray(traction, dtype=np.float64)
        rows = traction[facets] if traction.ndim == 2 else np.broadcast_to(traction, (facets.size, self.dimension))
        self.applied += scatter_rows(len(self.applied), facets, rows)

    def add_pressure(self, facets, pressure) -> None:
        """A dead pressure > 0 pushing on the undeformed surface: a number or a function of points (..., d)."""
        def traction(_, sides):
            values = pressure(sides.points) if callable(pressure) else float(pressure)
            return -np.asarray(values)[..., None] * sides.normals
        self._add(np.unique(facets), traction)

    def add_surface_term(self, term, temperature_change=None) -> None:
        """A spring support, interface layer or cohesive interface (interface_terms, cohesive) at the displacement of
        the state; temperature_change: dT per element of a layer's thermal opening."""
        if isinstance(term, SpringSupport):
            self._add(term.facets, lambda at, sides: self._spring_traction(term, at, sides))
        elif isinstance(term, CohesiveInterface):
            if self.dimension == 3 and self.dofs.order == 2:
                self._leave_out(term.name, term.facets)
            else:
                self._add(term.facets, lambda at, sides: self._side_sign(term, at, sides)[:, None, None]
                          * sides.trace_values(self.dofs.order, term.state['traction'][at]))
        elif isinstance(term, InterfaceLayer):
            opening = term._free_opening(temperature_change)
            self._add(term.facets, lambda at, sides: self._layer_traction(term, opening, at, sides))
        else:
            raise ValueError(f"{term.kind} '{term.name}': the error indicator does not know its traction")

    def add_pressure_load(self, load) -> None:
        """The nominal traction of a pressure_load.PressureLoad at its last converged state."""
        self._add(load.facets, lambda at, sides: self._followed_pressure(load, at, sides))

    def add_contact(self, contact, t) -> None:
        """A contact feature of the nonlinear solids at its last converged state; t [s]: the time of its obstacle's
        motion. Contact pairs are left out."""
        from .contact import RigidPlaneContact
        from .contact_pair import MortarContactPair
        from .contact_pair3d import MortarContactPair3D
        if isinstance(contact, MortarContactPair):
            self._leave_out(contact.name, np.concatenate([contact.slave_edges, contact.master_edges]))
        elif isinstance(contact, MortarContactPair3D):
            self._leave_out(contact.name, np.concatenate([contact.slave_faces, contact.master_faces]))
        elif isinstance(contact, RigidPlaneContact):
            facets = self._contact_facets(contact)
            nodal = self._contact_nodal(contact, t)
            self._add(facets, lambda at, sides: self._contact_traction(nodal[at], sides))
        else:
            raise ValueError(f"contact '{contact.name}' ({type(contact).__name__}): the error indicator does not know "
                             'its traction')

    def report_left_out(self, solver) -> None:
        """Warn once per solver which surfaces the indicator does not judge (after traction_indicator)."""
        if self.left_out:
            model_check_of(solver.domain).warn(
                f"{solver._label()}: the error indicator leaves out the surfaces of {', '.join(self.left_out)}",
                'the traction there is not known on the mesh facets: the elements beside them are judged by their '
                'other edges or faces; give that surface its own mesh size', key=(solver.name, 'error indicator'))

    def residual(self, jump, sides) -> np.ndarray:
        """jump (k, q, d) minus the known tractions at the points of `sides` (EdgeSides / FaceSides after split_sides),
        in place; 0 on the facets left out."""
        jump -= self.applied[sides.facets][:, None, :]
        for facets, traction in self._terms:
            position = np.minimum(np.searchsorted(facets, sides.facets), facets.size - 1)
            rows = np.flatnonzero((facets[position] == sides.facets) & ~sides.two_sided)
            if rows.size:
                jump[rows] -= traction(position[rows], sides.select(rows))
        if self.skipped.any():
            jump[self.skipped[sides.facets]] = 0.0
        return jump

    # ---- the terms ----
    def _add(self, facets, traction) -> None:
        self._terms.append((np.asarray(facets, dtype=np.int64), traction))

    def _leave_out(self, name, facets) -> None:
        self.skipped[facets] = True
        self.left_out.append(name)

    def _spring_traction(self, term, at, sides) -> np.ndarray:
        what = f"{term.kind} '{term.name}'"
        result = np.zeros(sides.points.shape)
        for values, field in ((term.stiffness, self.displacement), (term.damping, self.velocity)):
            if values is not None and field is not None:
                moved = sides.trace_values(self.dofs.order, field[term.local[at]])
                result -= np.einsum('kqab,kqb->kqa', _tensor(values, sides.normals, what), moved)
        return result

    @staticmethod
    def _side_sign(term, at, sides) -> np.ndarray:
        """+1 on side 0 of a layer, -1 on side 1."""
        return np.where(sides.elements[:, 0] == term.pairs[at, 0], 1.0, -1.0)

    def _layer_traction(self, term, opening, at, sides) -> np.ndarray:
        half = term.local.shape[1] // 2
        nodal = self.displacement[term.local[at]]
        jump = (nodal[:, half:] - nodal[:, :half]) * self._side_sign(term, at, sides)[:, None, None]
        tensor = _tensor(term.stiffness, sides.normals, f"{term.kind} '{term.name}'")
        cracked = term.debonded[at]
        traction = np.einsum('kqab,kqb->kqa', tensor, sides.trace_values(self.dofs.order, jump))
        if opening is not None:
            traction = traction - float(term.stiffness[1][0]) * opening[at][..., None] * sides.normals
        if cracked.any():   # free faces, or pressed together (nonlinear solids)
            pressure = np.minimum(np.einsum('kqa,kqa->kq', traction, sides.normals), 0.0) if term.closes else 0.0
            closed = np.asarray(pressure)[..., None] * sides.normals
            traction = np.where(cracked[:, None, None], closed, traction)
        return traction

    def _followed_pressure(self, load, at, sides) -> np.ndarray:
        pressure = load.state['pressure']
        if not load.follows:
            return -pressure * sides.normals
        reference = load.reference[at]
        moved = reference + load.state['displacement'][at]
        if self.dimension == 3:
            slopes = _face_basis_derivatives(load.order, sides.barycentric)
            (first, second), (old_first, old_second) = (
                np.moveaxis(np.einsum('qnm,knd->kqmd', slopes, nodes), 2, 0) for nodes in (moved, reference))
            normals, size = np.cross(first, second), np.linalg.norm(np.cross(old_first, old_second), axis=-1)
        else:
            basis, slopes = trace_basis(load.order, np.asarray(sides.t))
            tangents, old = (np.einsum('qn,knd->kqd', slopes, nodes) for nodes in (moved, reference))
            normals, size = tangents @ _TURN.T, np.hypot(old[..., 0], old[..., 1])
            if load.axisymmetric:   # the ring grows with r / R
                size = size * (reference[..., 0] @ basis.T) / (moved[..., 0] @ basis.T)
        return -pressure * load.sides[at][:, None, None] * normals / size[..., None]

    def _contact_facets(self, contact) -> np.ndarray:
        """The facets of the contact's points, as its bind keeps them."""
        if self.dimension == 3:
            return contact.bound_faces
        mesh, edges = self.dofs.mesh, contact.edges
        present = np.zeros(max(int(self.dofs.global_ids.max()) + 1, mesh.n_points + mesh.n_edges), dtype=bool)
        present[self.dofs.global_ids] = True
        kept = present[mesh.edges[edges]].all(axis=1)
        if self.dofs.order == 2:
            kept &= present[mesh.n_points + edges]
        if np.count_nonzero(kept) != len(contact.local):
            raise RuntimeError(f"contact '{contact.name}': the error indicator found {np.count_nonzero(kept)} edges "
                               f'for {len(contact.local)} contact edges (a bug)')
        return edges[kept]

    def _contact_nodal(self, contact, t) -> np.ndarray:
        """(k, r, d) nominal contact tractions at the trace nodes (P2 faces: at the corners)."""
        pressure, friction = contact.state['pressure'], contact.state['traction']
        if self.dimension == 3:
            nodal = pressure[..., None] * contact.surface_normals(self.displacement, t)
            if contact.friction > 0.0:   # round shapes keep 'traction' in slip coordinates, 'friction' in space
                nodal = nodal + (contact.state['friction'] if contact.curved else friction)
            if self.dofs.order == 1:
                return nodal
            corners = contact.local[:, :3]
            return np.stack([contact._corner_pressures(nodal[..., axis])[corners] for axis in range(3)], axis=-1)
        _, grad_gap, _, _, grad_slip, _ = contact._kernel(contact._current(self.displacement), t, 1.0)
        return pressure[..., None] * grad_gap + friction[..., None] * grad_slip

    def _contact_traction(self, nodal, sides) -> np.ndarray:
        return sides.trace_values(1 if self.dimension == 3 else self.dofs.order, nodal)


def traction_indicator(dofs, solid, compliance, traction, known, held, split=None, axisymmetric=False,
                       periodic_axes=()) -> np.ndarray:
    """eta^2 per mesh element (float64 (n_elements,), 0 off `solid`; module header). dofs: the solid's Lagrange map (3D:
    the full mesh's); compliance (n_elements,) 1 / c_K; traction(sides, side, rows) -> (k, q, d) of the elements on
    `side` on the normals out of side 0; known: KnownTractions; held (n_dofs, d) bool on the map; split: the system's
    interface_split (None without); axisymmetric: ring weights 2 pi r; periodic_axes (2D): axes whose
    sides move alike."""
    mesh, volumetric = dofs.mesh, _dimension(dofs) == 3
    solid = np.asarray(solid, dtype=bool)
    eta_squared = np.zeros(mesh.n_elements)
    torn = np.zeros(_n_facets(mesh), dtype=bool)
    if split is not None:
        torn[np.asarray(split.facets, dtype=np.int64)] = True
        unclear = torn & np.any(known.applied != 0.0, axis=1)   # a load on a doubled facet: on which side?
        if unclear.any():
            known._leave_out('a traction on an interface', np.flatnonzero(unclear))

    def sample(facets):
        if volumetric:
            return face_sides(dofs, facets, solid, 2 * dofs.order)
        return edge_sides(mesh, facets, solid, dofs.geometry_order, EDGE_DEGREE)

    def terms(sides, jump):
        """(k,) int |residual|^2 of the element traction (difference) `jump`."""
        jump = known.residual(jump, sides)
        trace = facet_trace_dofs(dofs, sides.facets, sides.elements[:, 0])
        jump *= ~(held[trace].all(axis=1) & ~sides.two_sided[:, None])[:, None, :]
        weights = sides.weights * (2.0 * math.pi * sides.points[..., 0] if axisymmetric else 1.0)
        return np.sum(np.sum(jump ** 2, axis=-1) * weights, axis=1)

    candidates = np.unique((mesh.element_faces if volumetric else mesh.element_edges)[solid])
    pairs = [] if volumetric else [_periodic_edges(mesh, solid, axis) for axis in periodic_axes]
    for high, low, _ in pairs:
        candidates = np.setdiff1d(candidates, np.concatenate([high, low]), assume_unique=False)
    for start in range(0, candidates.size, CHUNK_ITEMS):
        sides = sample(candidates[start:start + CHUNK_ITEMS])
        sides = split_sides(sides, torn[sides.facets])
        jump = traction(sides, 0, np.arange(len(sides.facets)))
        two_sided = np.flatnonzero(sides.two_sided)
        if two_sided.size:
            jump[two_sided] -= traction(sides, 1, two_sided)
        add_edge_terms(eta_squared, sides, terms(sides, jump), compliance)
    for high, low, flipped in pairs:
        if not high.size:
            continue
        sides, partners = sample(high), sample(low)
        rows = np.arange(high.size)
        across = traction(partners, 0, rows)
        across = np.where(flipped[:, None, None], across[:, ::-1], across)   # the Gauss points run the other way
        shared = 0.5 * terms(sides, traction(sides, 0, rows) + across)
        for ends in (sides, partners):
            add_edge_terms(eta_squared, ends, shared, compliance)
    return eta_squared


def _periodic_edges(mesh, solid, axis) -> tuple:
    """(edges on the high side (k,), their partners on the low side, bool: the partner's nodes run the other way) of a
    periodic axis, pairs with a solid element on both sides only (else each stays a surface of its own)."""
    from ...fem.mesh import pair_entities, periodic_node_partners, wrapped_node_partners
    boundary = mesh.boundary_edges()
    ends = mesh.edges[boundary].astype(np.int64)
    rows, images, _ = pair_entities(ends, periodic_node_partners(mesh, axis), wrapped_node_partners(mesh, axis))
    high = boundary[rows]
    n_points = mesh.n_points
    keys = np.min(ends, axis=1) * n_points + np.max(ends, axis=1)
    order = np.argsort(keys)
    wanted = images.min(axis=1) * n_points + images.max(axis=1)
    position = np.minimum(np.searchsorted(keys[order], wanted), order.size - 1)
    if np.any(keys[order][position] != wanted):
        raise ValueError(f'periodic {"xy"[axis]}: an edge of the high side has no partner on the low side')
    low = boundary[order[position]]
    both = solid[mesh.edge_elements[high, 0]] & solid[mesh.edge_elements[low, 0]]
    flipped = images[:, 0] != mesh.edges[low, 0]
    return high[both], low[both], flipped[both]
