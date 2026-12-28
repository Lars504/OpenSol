"""DrivenWall: a vibrating solid and the superfluid film on it, driven together at one frequency after another (a
frequency_response study with the coupling solid_superfluid_motion), and ResponseTensor: how far the body moves along
one direction per force along another. Host numpy, scipy inside functions."""
# Notation of linear.py ("Moving wall"), wall_motion.py and wall_flow.py; exp(+j omega t), phi = j p, u the displacement
# of every node of the solid, A_s = K + j L - omega^2 M its own matrix (L: loss factors). With the loads f on the solid
#   A_s u = f + F / turns,   F = omega^2 Ma u + omega B^T p - C^T eta - j omega E^H eta - j G p - j omega W u
#                                - j Gamma B_s^T (p - omega P u) + s B_s^T theta - int p_d n . U dA.
# F: force of the helium on a test displacement U of the wall (Ma: mass of the helium alone, p_d: pressure of a
# pressure_drive: it acts on the free surface, the incompressible film hands it on to the wall; theta: temperature
# change of the film, s its entropy per mass, thermal.py). turns = 2 for waves
# of order m >= 1, which travel around the axis, while the solver of the solid counts one standing wave; else 1.
#
# u = sum of real basis vectors with unknown amplitudes: vibration modes in and around the band, the response to each
# drive at one frequency in the middle of it (static correction), plus the given motion of the held faces. The film
# takes them for the modes of its wall: one sparse system per frequency with the film's unknowns, whatever the size of
# the solid; every further drive is one more back substitution.
# What the basis leaves out is known: F at every node (WallForce) gives the residual r = f + F / turns - A_s u, one
# solve with the factor of the middle frequency the missing part of u. More than BASIS_TOLERANCE of u: it joins the
# basis and the frequency is solved again. The modes in the band are in the basis, so r excites far ones only and no
# resonance amplifies it. Projected on the basis r is 0, unless the matrices of the film and WallForce disagree:
# checked at every solve (CONSISTENT).
#
# Tensor. chi_ij: motion along i per force along j. In 3D two directions are driven one after the other.
# Order m = 1: S_x = (U_r cos, U_phi sin, U_z cos) moves along x, S_y is S_x turned by 90 degrees; u ~ exp(-j phi) of
# the solver is S_x - j S_y, which turns towards +phi. The opposite wave in the flow v0 is the mirror image of this one
# in -v0. A force along x is half the sum of both, with chi_+ and chi_- their responses:
#   chi_xx = chi_yy = (chi_+ + chi_-) / 2,   chi_xy = -chi_yx = j (chi_+ - chi_-) / 2.
# Mean motion along x over a volume: L(U) = int (U_r - U_phi) dV / (2 V); a force of 1 N spread over it is the load L^T.
# Flow: chi_ij(v0) = chi_ji(-v0) for a read-out where the force acts (Onsager), so that (chi_xy - chi_yx) / 2 is odd in
# v0 for a body of any shape. Another read-out or a shaken support: chi_xy and chi_yx also differ without a flow,
# chi_odd = [(chi_xy - chi_yx)(v0) - (chi_xy - chi_yx)(-v0)] / 4 from a second film with the flow turned around: the
# same number in the first case.
# Rigid ring on springs that tilts, moment of inertia I, angular momentum L_z of the flow:
#   chi_+- = 1 / (I (w0^2 - w^2) +- w L_z): on resonance |chi_odd / chi_xx| = splitting / line width while it is < 1.
import math
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from .space import on_wall
from .thermal import SOLID_TEMPERATURE, TEMPERATURE
from .wall_flow import _outline_terms as _outline_flow
from .wall_flow import surface_densities
from .wall_motion import SolidModes, _outline_terms, _surface_terms, solid_dofs

BASIS_TOLERANCE = 1e-6         # part of the motion (root mean square over the mass) that the basis may leave out
CONSISTENT = 1e-6              # largest projected residual against the force of the springs of the solid
_FIRST_MODES, _MOST_MODES = 8, 64
_MARGIN = 0.25                 # of the largest frequency: how far beyond the band modes are taken
_ROUNDS, _MOST_ADDED = 10, 60  # corrections at one frequency, and vectors they may add in all
_NEAR_MODE = 1e-3              # relative distance of omega^2 the middle frequency keeps from every mode
FORCE, SHAKING = 'force', 'shaking'
PLANES = ('xy', 'yz', 'zx')


# ---- force of the helium on the wall ----
class _UnitSpace:
    """A film space on which every shape is 0 but for one component, or one derivative of one component, that is 1."""

    def __init__(self, space, component, axis=None):
        self._space, self._unit = space, (component, axis)
        self.weights = np.ones_like(space.weights)
        self._axes = 2 if space.kind == 'outline' else 3

    def __getattr__(self, name):
        return getattr(self._space, name)

    def values_at_quadrature(self, component):
        return np.full(self.weights.shape, float((component, None) == self._unit))

    def gradients_at_quadrature(self, component):
        result = np.zeros(self.weights.shape + (self._axes,))
        if self._unit[1] is not None and self._unit[0] == component:
            result[..., self._unit[1]] = 1.0
        return result


class _Components:
    """Stands for a shape (n_dofs, 3): shape[:, c] is the number c (_UnitSpace)."""
    def __getitem__(self, key):
        return key[1]


class WallForce:
    """F of the module header for a linear.LinearFilm with a MovingWall and maybe a flow, friction and a temperature
    (entropy [J/(kg K)]: that of its FilmHeat), on nodal test functions: the terms of wall_motion.py and wall_flow.py
    are linear in the value and slope of U at each point, so they are read off for unit values."""

    def __init__(self, film, velocity=None, mobile_flux=None, entropy=0.0):
        space, *flow = on_wall(film.space, *(() if velocity is None else (velocity, mobile_flux)))
        if film.corners is not None or film.extended or space.free_surface.any() or SOLID_TEMPERATURE in film.fields:
            raise ValueError(f'{film.name}: the force on a driven solid is not known with helium in corners or filled '
                             'volumes and with a solid that warms by a heat physics')
        if space.kind not in ('outline', 'surface'):
            raise ValueError(f'{film.name}: the force on a driven solid is not known under a film along a line')
        if (film.wall_flow is None) != (velocity is None):
            raise ValueError(f'{film.name}: the flow of the film and that of the force on its wall must be one')
        self.film, self.space, self.entropy = film, space, entropy
        self.velocity, self.mobile_flux = flow or (None, None)
        self.round = space.kind == 'outline'
        self._terms = _outline_terms if self.round else _surface_terms
        self._phase = 1j if self.round else 1.0
        self.moving = film.superfluid_density * film.thickness                                # R
        self.mass = film.density * film.thickness
        self.lean = 0.5 * film.density * film.thickness ** 2
        self.still = np.maximum(self.mass - self.moving, 0.0)

    def _flow_terms(self, space, shape) -> tuple:
        """(F, number that goes with it, w v0 . U, U, Y) of wall_flow.py, without their phase."""
        if self.round:
            along, around, crossed, motion, push = _outline_flow(space, shape, self.moving, self.velocity,
                                                                 self.mobile_flux)
            return along, around, crossed, np.moveaxis(motion, 0, -1), np.moveaxis(push / space.weights, 0, -1)
        along, crossed, motion, push = surface_densities(space, shape, self.moving, self.velocity, self.mobile_flux)
        return along, 0.0, crossed, motion, push

    def _of_motion(self, terms, moved):
        """terms(real shape) of a complex one."""
        real, imaginary = terms(moved.real), terms(moved.imag)
        return [np.asarray(a) + 1j * np.asarray(b) for a, b in zip(real, imaginary)]

    def loads(self, omega, states, gravity=None) -> list:
        """Per state (linear.FilmResponse) the force on every dof of the film space: complex (n_dofs, 3) [N, or per turn
        of an outline]. gravity: as moving_wall."""
        film, space = self.film, self.space
        found = [self._state(omega, state) for state in states]
        result = [np.zeros((space.n_dofs, 3), dtype=np.complex128) for _ in states]
        axes = 1 if self.round else 3
        for component in range(3):
            for axis in (None, *range(axes)):
                unit, shape = _UnitSpace(space, component, axis), _Components()
                terms = self._terms(unit, shape)
                flow = None if self.velocity is None else self._flow_terms(unit, shape)
                weight = 0.0 if gravity is None or axis is not None or component >= len(gravity) else gravity[component]
                for state, target in zip(found, result):
                    density = self._density(omega, state, terms, flow) - film.density * weight * state['eta']
                    if axis is None:
                        target[:, component] += space.load(density)
                    else:
                        vector = np.zeros(space.weights.shape + (2 if self.round else 3,), dtype=np.complex128)
                        vector[..., axis] = density
                        target[:, component] += space.gradient_load(vector)
        return result

    def _state(self, omega, response) -> dict:
        """What the force needs of a FilmResponse at the quadrature points."""
        space, film = self.space, self.film
        amplitude = response.extra['solid']
        moved = film.wall.shapes @ amplitude
        state = {'p': space.values_at_quadrature(response.phi_amplitude),
                 'eta': space.values_at_quadrature(response.eta),
                 'dp': self._along(response.phi_amplitude), 'deta': self._along(response.eta),
                 'wall': self._wall_parts(moved)}
        if self.velocity is not None:
            _, _, _, state['u'], state['push'] = self._of_motion(lambda shape: self._flow_terms(space, shape), moved)
        if film.friction is not None:
            slip = response.phi_amplitude - omega * (film.friction[1] @ amplitude)
            state['slip'], state['dslip'] = space.values_at_quadrature(slip), self._along(slip)
        if TEMPERATURE in response.extra:
            state['theta'] = space.values_at_quadrature(response.extra[TEMPERATURE])
            state['dtheta'] = self._along(response.extra[TEMPERATURE])
        return state

    def _wall_parts(self, moved) -> tuple:
        """(w, tangent components) of a complex motion."""
        parts = [self._terms(self.space, part) for part in (moved.real, moved.imag)]
        return (parts[0][3] + 1j * parts[1][3], [a + 1j * b for a, b in zip(parts[0][5], parts[1][5])])

    def _along(self, field):
        """Gradient at the quadrature points; on an outline only its part along the line (the rest: _outline_terms)."""
        slope = np.array(self.space.gradients_at_quadrature(field), dtype=np.complex128)
        if self.round:
            slope[..., 1] = 0.0
        return slope

    def _density(self, omega, state, terms, flow):
        """Force density on one unit motion (its terms)."""
        film, sigma = self.film, self.film.surface_tension
        div, along, tilt, normal, bend, squares, turn, turned = terms
        stretch, lean = self.mass * div + self.lean * turned, self.lean[..., None] * tilt
        density = omega ** 2 * (self.mass * normal * state['wall'][0]
                                + self.still * sum(own * other for own, other in zip(squares, state['wall'][1])))
        density = density + omega * (state['p'] * (self.moving * turn + stretch)
                                     + (state['dp'] * (self.moving[..., None] * along + lean)).sum(axis=-1))
        density -= sigma * ((turned - bend) * state['eta'] + (tilt * state['deta']).sum(axis=-1))
        if film.friction is not None:
            density -= 1j * film.friction[0] * (state['slip'] * stretch + (state['dslip'] * lean).sum(axis=-1))
        if 'theta' in state:
            density += self.entropy * (state['theta'] * stretch + (state['dtheta'] * lean).sum(axis=-1))
        if flow is not None:
            pushed, around, crossed, motion, push = flow
            back = np.conj(self._phase)
            density -= 1j * omega * back * crossed * state['eta']
            density -= 1j * self._phase * ((pushed * state['dp']).sum(axis=-1) - around * state['p'])
            density -= 1j * omega * (back * (motion * state['push']).sum(axis=-1)
                                     - self._phase * (push * state['u']).sum(axis=-1))
        return density


def wall_pressure(space, pressure) -> np.ndarray:
    """(n_dofs, 3) force of a pressure (m, q) [Pa] on the free surface of a film, handed on to its wall."""
    space = on_wall(space)[0]
    normals = space.normals
    return np.stack([-space.load(pressure * normals[..., c]) if c < normals.shape[-1] else np.zeros(space.n_dofs)
                     for c in range(3)], axis=1)


# ---- the solid ----
class DrivenSolid:
    """A solid_mechanics (axisymmetric) or solid_mechanics_3d solver as the basis of the module header, for angular
    frequencies [lowest, highest]."""
    partners = 1               # equal standing vibrations that count apart

    def __init__(self, solid, name, lowest, highest):
        self.solver, self.name = solid, name
        load, operators, held, stiffness = solid.harmonic_parts()
        system = solid.system
        refused = {'is mixed (formulation mixed): use displacement': operators.pressure is not None,
                   'has moduli or springs that depend on the frequency (viscoelastic material, damped support): use '
                   'mechanical_loss_factor': bool(operators.terms or operators.scale_terms),
                   'has absorbing layers (PML)': bool(getattr(solid, 'pml_faces', None)),
                   'can move as a whole (no support holds it): add a fixed or a soft spring support':
                       system.n_rigid_motions}
        for text, wrong in refused.items():
            if wrong:
                raise ValueError(f"superfluid film: the solid '{name}' {text}. Such a solid is not known in a driven "
                                 'response with its film')
        import scipy.sparse
        self.components = int(system.components)
        self.dofs = getattr(system, 'full', None) or system.dofs
        self.order = int(getattr(solid, 'azimuthal_order', 0) or 0)
        self.turns = 2.0 if self.travelling else 1.0
        self.load, self.held = load, np.asarray(held, dtype=np.float64)
        self.stiffness, self.loss, self.mass = stiffness.tocsr(), operators.loss, operators.mass.tocsr()
        select = (scipy.sparse.identity(len(load), format='csr') if operators.column_map is None else
                  operators.column_map)
        self.select = select.tocsc()[:, np.flatnonzero(np.asarray(operators.free, dtype=bool))].tocsr()
        self.holds = np.asarray(abs(self.select).sum(axis=1)).ravel() == 0.0          # displacements that are given
        self.elements = np.asarray(solid.solid_elements, dtype=bool)
        self.used, self.entities = solid_dofs(self.dofs, self.elements)
        modes = self._modes(operators, lowest, highest)
        self.middle = self._between(np.array([mode.omega for mode in modes.resonances]), 0.5 * (lowest + highest))
        self.factor = solid.system.runtime.factorize_host(
            (self.select.T @ (self.stiffness - self.middle ** 2 * self.mass) @ self.select).tocsr(), real=True,
            symmetric=True)
        self.basis, self.given, self.n_modes = np.zeros((len(load), 0)), np.zeros((len(load), 0)), 0
        self.extend([np.asarray(mode.displacement).reshape(-1) for mode in modes.resonances])
        self.n_modes = self.basis.shape[1]

    @property
    def travelling(self) -> bool:
        """The film counts one wave that runs around the axis, not two that stand."""
        return bool(self.order)

    def own(self, values) -> np.ndarray:
        """The part of a motion or force that the solver of the solid itself holds."""
        return values

    def _modes(self, operators, lowest, highest):
        """All vibration modes in the band and _MARGIN around it, _MOST_MODES at most."""
        from ..mechanics.modal import ModalPencil
        system, centre = self.solver.system, 0.5 * (lowest + highest)
        reach = highest - centre + _MARGIN * highest
        pencil = ModalPencil(self.stiffness, self.mass, system.free, self.components, self.solver.eigen_solver,
                             prolongation=system.prolongation)
        count = _FIRST_MODES
        try:
            while True:
                solve = pencil.solve_at(centre, min(count, max(self.select.shape[1] - 2, 1)))
                farthest = max(abs(mode.omega - centre) for mode in solve.resonances)
                if farthest >= reach or count >= _MOST_MODES or len(solve.resonances) < count:
                    return solve
                count *= 2
        finally:
            pencil.release()

    @staticmethod
    def _between(modes, omega) -> float:
        """The frequency, moved off a mode."""
        while (np.abs(modes ** 2 - omega ** 2) < _NEAR_MODE * omega ** 2).any():
            omega *= 1.0 + _NEAR_MODE
        return float(omega)

    def norm(self, motion) -> float:
        return math.sqrt(self.turns * float(np.vdot(motion, self.mass @ motion).real))

    def extend(self, vectors) -> int:
        """Add real motions to the basis, orthonormal in the mass -> how many were new. The given motions (nothing in
        the basis moves a held face) lose their part in it, else they are nearly the same near a mode."""
        before = self.basis.shape[1]
        for vector in vectors:
            size = self.norm(vector)
            if not size > 0.0:
                continue
            vector = vector / size
            for _ in range(2):
                vector = self.beyond(vector)
            size = self.norm(vector)
            if size > 1e-8:
                self.basis = np.column_stack([self.basis, vector / size])
        self.given = self.beyond(self.given)
        return self.basis.shape[1] - before

    def beyond(self, vector) -> np.ndarray:
        """The motion without its part in the basis."""
        return vector - self.basis @ (self.turns * (self.basis.T @ (self.mass @ vector)))

    def correction(self, force) -> np.ndarray:
        """Motion of the free nodes under a force at the middle frequency."""
        reduced = self.select.T @ force
        solved = np.asarray(self.factor.solve_host(np.asarray(reduced.real, dtype=np.float64)))
        if np.iscomplexobj(reduced) and reduced.imag.any():
            solved = solved + 1j * np.asarray(self.factor.solve_host(np.array(reduced.imag)))
        return self.select @ solved

    def add_given(self, held) -> np.ndarray:
        """Amplitudes of the given motions for these displacements on the held faces; with a new motion if
        needed."""
        rows = np.flatnonzero(self.holds)
        if self.given.shape[1]:
            amplitudes = np.linalg.lstsq(self.given[rows], held[rows], rcond=None)[0]
            if np.abs(self.given[rows] @ amplitudes - held[rows]).max() <= 1e-9 * np.abs(held).max():
                return amplitudes
        moved = self.beyond(held - self.correction(self.stiffness @ held - self.middle ** 2 * (self.mass @ held)))
        size = self.norm(moved)
        self.given = np.column_stack([self.given, moved / size])
        return np.append(np.zeros(self.given.shape[1] - 1), size)

    def product(self, omega, motion) -> tuple:
        """(A_s u, K u)."""
        elastic = self.stiffness @ motion
        product = elastic - omega ** 2 * (self.mass @ motion)
        if self.loss is not None:
            product = product + 1j * (self.loss @ motion)
        return product, elastic

    @property
    def vectors(self) -> np.ndarray:
        """(n, k): the basis, then the given motions."""
        return np.column_stack([self.basis, self.given])

    def as_modes(self) -> SolidModes:
        """The vectors as the wall's modes of the film."""
        vectors = self.vectors

        def projected(matrix):
            values = self.turns * (vectors.T @ (matrix @ vectors))
            return 0.5 * (values + values.T)
        stiffness, mass = projected(self.stiffness), projected(self.mass)
        if self.loss is not None:
            stiffness = stiffness + 1j * projected(self.loss)
        entities, shapes, order, elements = self.on_film(vectors)
        return SolidModes(self.name, np.arange(1, vectors.shape[1] + 1), stiffness.diagonal() / mass.diagonal(),
                          np.linalg.norm(shapes, axis=1).max(axis=0), mass, entities, shapes, order, elements,
                          stiffness)

    def _profiles(self, vectors) -> np.ndarray:
        """(n, 3, k) of motions (.., k) at the used entities."""
        shapes = np.zeros((len(self.used), 3, vectors.shape[1]))
        shapes[:, :self.components] = vectors.reshape(-1, self.components, vectors.shape[1])[self.used]
        return shapes

    def on_film(self, vectors) -> tuple:
        """entities, shapes, order and elements of the SolidModes of these motions."""
        return self.entities, self._profiles(vectors), self.dofs.order, self.elements

    def trace(self, space):
        """Sparse (film dofs, used dofs): motion of the film's dofs from that of the solid (SolidModes.at_entities)."""
        import scipy.sparse
        mesh, entities = space.mesh, np.asarray(space.dof_entities, dtype=np.int64)
        rows, columns, weights = [], [], []

        def add(places, wanted, weight):
            spots = np.minimum(np.searchsorted(self.entities, wanted), len(self.entities) - 1)
            found = self.entities[spots] == wanted
            rows.append(places[found])
            columns.append(spots[found])
            weights.append(np.full(int(found.sum()), weight))
        middles = np.flatnonzero(entities >= mesh.n_points) if self.dofs.order == 1 else np.zeros(0, dtype=np.int64)
        whole = np.setdiff1d(np.arange(len(entities)), middles)
        add(whole, entities[whole], 1.0)
        if middles.size:
            ends = mesh.edges[entities[middles] - mesh.n_points].astype(np.int64)
            both = np.isin(ends, self.entities).all(axis=1)
            for end in ends[both].T:
                add(middles[both], end, 0.5)
        return scipy.sparse.csr_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(columns))),
                                       shape=(len(entities), len(self.entities)))

    def nodal(self, trace, force) -> np.ndarray:
        """(n,) force on the solid's unknowns from one at the film's dofs (n_dofs, 3); a solid of order 0 does not
        turn."""
        result = np.zeros((self.dofs.n_dofs, self.components), dtype=np.complex128)
        result[self.used] = trace.T @ force[:, :self.components]
        return result.reshape(-1)

    def release(self) -> None:
        from ...solvers.cudss_factor import release_factor
        release_factor(self.factor)
        self.factor = None

    # ---- directions ----
    def mean(self, where, direction, label) -> np.ndarray:
        """(n,) weights of the mean displacement along a direction (0, 1, 2; outline: 0) over elements (bool mask) or at
        a point (element or node, reference place): also the load of a force of 1 N spread over them."""
        if self.order:
            from ...fem.assembly import assemble_load
            if where['elements'] is None:
                places = np.flatnonzero(self.entities == where['node'])
                weights = np.zeros(self.dofs.n_dofs)
                weights[self.used[places]] = 1.0
            else:
                weights = assemble_load(self.dofs, axisymmetric=True, elements=where['elements'][self.dofs.elements])
            parts = {0: 0.5, 2: -0.5}                                         # L of the header: (U_r - U_phi) / 2
        else:
            from ...fem.assembly3d import assemble_lagrange_load_3d, assemble_point_load_3d
            if where['elements'] is None:
                weights = assemble_point_load_3d(self.dofs, where['element'], where['reference'], np.ones(1))
            else:
                weights = assemble_lagrange_load_3d(self.dofs, elements=np.flatnonzero(where['elements']))
            parts = {direction: 1.0}
        on_solid = float(weights[self.used].sum())
        if not on_solid > 0.0 or abs(weights.sum() - on_solid) > 1e-6 * on_solid:
            raise ValueError(f"{label}: '{where['name']}' does not lie in the solid '{self.name}'")
        result = np.zeros((self.dofs.n_dofs, self.components))
        for component, factor in parts.items():
            result[:, component] = factor * weights / on_solid
        return result.reshape(-1)

    def shift(self, direction, label) -> np.ndarray:
        """(n,) displacements of the held faces when they move by 1 m along a direction, all together."""
        own = np.zeros((self.dofs.n_dofs, self.components), dtype=bool)
        own[self.used] = True
        held = own & self.holds[:own.size].reshape(own.shape)            # a solid of two partners holds both alike
        result = np.zeros(held.shape)
        for component, factor in ({0: 1.0, 2: -1.0} if self.order else {direction: 1.0}).items():
            result[held[:, component], component] = factor
        if not result.any():
            raise ValueError(f"{label}: no support holds the solid '{self.name}' along the direction in which it is "
                             'to be shaken')
        return result.reshape(-1)


# ---- the tensor ----
class ResponseTensor:
    """One response_tensor feature: its places and its record. place, read: {'name', 'elements' (bool per mesh
    element) or None, 'node' or 'element' and 'reference' of a point}."""
    def __init__(self, label, drive, place, read=None, plane='xy'):
        from ...core.harmonic_probe import HarmonicProbeRecord
        self.label, self.drive, self.place, self.read = label, drive, place, place if read is None else read
        self.directions = tuple('xyz'.index(axis) for axis in plane)
        x, y = plane
        names = (f'chi_{x}{x}', f'chi_{x}{y}', f'chi_{y}{x}', f'chi_{y}{y}', 'chi_odd')
        self.record = HarmonicProbeRecord(names, unit='m/N' if drive == FORCE else '1', label=label)
        self.same = drive == FORCE and read is None              # read-out where the force acts: Onsager holds
        self.cases, self.readers = {}, []

    def reset(self) -> None:
        self.record.clear()

    def prepare(self, joint) -> None:
        """Register the drives with a DrivenWall."""
        solid, flowing = joint.solid, joint.flowing
        self.round = solid.travelling
        directions = self.directions[:1] if self.round else self.directions
        self.readers = [solid.mean(self.read, direction, self.label) for direction in directions]
        self.cases = {}
        for direction in directions:
            motion = (joint.case(load=solid.mean(self.place, direction, self.label)) if self.drive == FORCE else
                      joint.case(held=solid.shift(direction, self.label)))
            self.cases[direction, 1] = motion
            if flowing and (self.round or not self.same):
                self.cases[direction, -1] = joint.turned(motion)

    def sample(self, omega, motions) -> None:
        """Record chi from the motions {case: (n,)}."""
        directions = dict.fromkeys(direction for direction, _ in self.cases)

        def table(sense):
            return np.array([[reader @ motions[self.cases.get((direction, sense), self.cases[direction, 1])]
                              for direction in directions] for reader in self.readers])
        ahead, back = table(1), table(-1)
        if self.round:
            mean, odd = 0.5 * (ahead + back)[0, 0], 0.5j * (ahead - back)[0, 0]
            values = (mean, odd, -odd, mean, odd)
        else:
            odd = 0.5 * (ahead[0, 1] - ahead[1, 0])
            if not self.same:
                odd = 0.5 * (odd - 0.5 * (back[0, 1] - back[1, 0]))
            values = (*ahead.ravel(), odd)
        self.record.record(omega / (2.0 * math.pi), dict(zip(self.record.components, map(complex, values))))


# ---- the joint solve ----
@dataclass(frozen=True, eq=False)
class _Case:
    """One drive: load on the solid (n,), amplitudes of the given motions of the held faces (as many as there were),
    flow (sense 1 as it is, -1 turned around), own: the drives of the model itself (of the film too)."""
    load: np.ndarray
    amplitudes: np.ndarray
    sense: int = 1
    own: bool = False


class DrivenWall:
    """The joint response of the module header for a superfluid film solver and the solid it follows: harmonic_coupling
    of the solid (solid_solution), film_response for the film; whichever is asked first at a frequency has it solved."""

    def __init__(self, film_solver, solid, frequencies):
        self.solver, self.solid_solver = film_solver, solid
        self.band = 2.0 * math.pi * min(frequencies), 2.0 * math.pi * max(frequencies)
        self.solid, self.cases = None, []
        self._driven, self._forces, self._trace = {}, {}, None
        self._last = None
        self.largest_error, self.n_solves, self.n_builds = 0.0, 0, 0

    @property
    def flowing(self) -> bool:
        return self.solver.vortices is not None and self.solver.film.wall_flow is not None

    def _label(self) -> str:
        return self.solver.label

    # ---- cases ----
    def case(self, load=None, held=None, own=False) -> int:
        """Register a drive -> its number."""
        load = np.zeros_like(self.solid.load) if load is None else load
        amplitudes = np.zeros(0) if held is None or not held.any() else self.solid.add_given(held)
        if load.any():
            self.solid.extend([self.solid.correction(load)])
        return self._numbered(_Case(load, amplitudes, own=own))

    def _numbered(self, case) -> int:
        """Number of the case, that of an equal one before it if there is one."""
        for number, other in enumerate(self.cases):
            if (other.sense, other.own) == (case.sense, case.own) and np.array_equal(other.load, case.load) and (
                    np.array_equal(other.amplitudes, case.amplitudes)):
                return number
        self.cases.append(case)
        return len(self.cases) - 1

    def turned(self, number) -> int:
        """The same drive with the flow turned around."""
        case = self.cases[number]
        return self._numbered(_Case(case.load, case.amplitudes, -1))

    def _prepare(self) -> None:
        solver = self.solver
        entry = self.solid_solver, solver.solid_name, *self.band
        if solver.solid_face is None:
            self.solid = solid = DrivenSolid(*entry)
        else:
            from .face_motion import FaceSolid
            self.solid = solid = FaceSolid(solver.solid_face, *entry)
        self._to_film()
        if solver._drives or solid.load.any() or solid.held.any():
            self.case(solid.load, solid.held, own=True)
        elif not solver.response_tensors:
            raise ValueError(f"{self._label()}: nothing drives the film and the solid '{solver.solid_name}': add a "
                             'response_tensor, a pressure_drive, or a load or a displacement to the solid')
        for tensor in solver.response_tensors:
            tensor.prepare(self)
        self._to_film()
        self._trace = solid.trace(solver.space)

    def _to_film(self) -> None:
        """Hand the present basis to the film: its linear system is made anew."""
        self.release_film()
        self.solver.solid_modes, self.solver.wall_motion, self.solver._film = self.solid.as_modes(), None, None
        self.n_builds += 1

    def release_film(self) -> None:
        for driven in self._driven.values():
            driven.release()
        self._driven, self._forces = {}, {}

    def release(self) -> None:
        self.release_film()
        if self.solid is not None:
            self.solid.release()
        self._last = None

    # ---- the solve ----
    def _film(self, sense):
        """(DrivenFilm, WallForce) of the film with its flow as it is or turned around."""
        from .linear import DrivenFilm
        solver = self.solver
        kept = self._driven.get(1)
        if kept is not None and kept.film is not solver.film:       # a new film at rest
            self.release_film()
        if sense not in self._driven:
            flow, heat = solver.vortices, solver.film_heat
            if sense == 1:
                film = solver.film
            else:
                with flow.reversed(), nullcontext() if heat is None else heat.aside():
                    film = solver.new_film()
            solid = self.solid
            shaken = solid.basis.shape[1] + np.arange(solid.given.shape[1])
            self._driven[sense] = DrivenFilm(film, solver.linear_solver, shaken)
            velocity, flux = (None, None) if film.wall_flow is None else flow.carrying(film, sense)
            self._forces[sense] = WallForce(film, velocity, flux, 0.0 if heat is None else heat.entropy)
        return self._driven[sense], self._forces[sense]

    def _solve(self, omega) -> dict:
        solver = self.solver
        if solver.film_heat is not None and solver.film_heat.at_frequency(omega):      # its terms depend on omega
            solver.drop_film()
        if self.solid is None:
            self._prepare()
        solid, added = self.solid, 0
        for _ in range(_ROUNDS):
            found = self._solve_cases(omega)
            errors = np.array([entry['error'] for entry in found])
            wrong = np.flatnonzero(errors > BASIS_TOLERANCE)
            if not wrong.size or solid.basis.shape[1] >= solid.n_modes + _MOST_ADDED + len(self.cases):
                break
            parts = [part for k in wrong for part in (found[k]['missing'].real, found[k]['missing'].imag)]
            added = solid.extend(parts)
            if not added:
                break
            self._to_film()
        self.largest_error = max(self.largest_error, float(errors.max()))
        if errors.max() > BASIS_TOLERANCE:
            solver.warn_once('driven basis', f'the motion of the solid at {omega / (2.0 * math.pi):.6g} Hz is known to '
                                             f'a part of {errors.max():.1g} only ({solid.basis.shape[1]} shapes in '
                                             'use): split the frequency range into shorter ones')
        self.n_solves += 1
        for tensor in solver.response_tensors:
            tensor.sample(omega, [entry['motion'] for entry in found])
        shown, case = found[0], self.cases[0]            # the model's own drives, or the first direction of a tensor
        solution = tuple(solid.own(values) for values in (
            shown['motion'], shown['product'] - shown['force'] - case.load + solid.load))
        return {'omega': omega, 'solid': solution, 'film': shown['response']}

    def _solve_cases(self, omega) -> list:
        """Per case {'response', 'motion' u, 'product' A_s u, 'force' F / turns, 'missing' part of u and its share
        'error'}."""
        solid, solver, found = self.solid, self.solver, [None] * len(self.cases)
        vectors, gravity = solid.vectors, solver.gravity_vector()
        stiffest, weight = solid.stiffness.diagonal().max(), np.abs(solid.basis).sum(axis=0).max()
        for sense in dict.fromkeys(case.sense for case in self.cases):
            driven, force = self._film(sense)
            numbers = [k for k, case in enumerate(self.cases) if case.sense == sense]
            pushes, responses = [], []
            for k in numbers:
                case = self.cases[k]
                sources, push = solver.drive_sources(driven.film, omega) if case.own else ({}, None)
                load = solid.turns * (vectors.T @ case.load)
                if push is not None:
                    load = load + np.einsum('nc,nck->k', push, driven.film.wall.shapes)
                amplitudes = np.zeros(solid.given.shape[1])
                amplitudes[:len(case.amplitudes)] = case.amplitudes
                pushes.append(push)
                responses.append(driven.solve(omega, {**sources, 'solid_rate': load}, amplitudes))
            for k, push, response, nodal in zip(numbers, pushes, responses, force.loads(omega, responses, gravity)):
                case = self.cases[k]
                motion = vectors @ response.extra['solid']
                product, elastic = solid.product(omega, motion)
                helium = solid.nodal(self._trace, nodal if push is None else nodal + push) / solid.turns
                left = case.load + helium - product
                known = np.abs(solid.basis.T @ left).max()
                size = (np.abs(solid.basis.T @ elastic).max() + np.abs(solid.basis.T @ helium).max()
                        + np.abs(solid.basis.T @ case.load).max())
                roundoff = np.finfo(np.float64).eps * stiffest * np.abs(motion).max() * weight       # at low frequency
                if known > CONSISTENT * size + roundoff:
                    raise RuntimeError(f'{self._label()}: the force of the helium on the solid and the linear system '
                                       f'of the film disagree ({known / size:.2g}): a term of the film is not known on '
                                       'a driven solid')
                missing = solid.beyond(solid.correction(left))      # in the basis: roundoff, large near a mode
                found[k] = {'response': response, 'motion': motion, 'product': product, 'force': helium,
                            'missing': missing, 'error': solid.norm(missing) / max(solid.norm(motion), 1e-300)}
        return found

    def _at(self, omega) -> dict:
        omega = float(omega)
        if self._last is None or self._last['omega'] != omega:
            self._last = None
            self._last = self._solve(omega)
        return self._last

    def solid_solution(self, omega, load=None, operators=None) -> tuple:
        """Hook harmonic_coupling of the solid: (u over all its unknowns, A_s u - F / turns), so that its probes and
        support reactions hold the joint motion."""
        return self._at(omega)['solid']

    def film_response(self, omega):
        """linear.FilmResponse of the joint motion."""
        return self._at(omega)['film']

    def text(self) -> str:
        solid = self.solid
        twice = f' ({solid.partners} equal ones of each)' if solid.partners > 1 else ''
        return (f"'{self.solver.solid_name}' moves in {solid.n_modes} vibration modes{twice} and "
                f'{solid.basis.shape[1] - solid.n_modes} corrections; at most {self.largest_error:.1g} of '
                'its motion is left out')
