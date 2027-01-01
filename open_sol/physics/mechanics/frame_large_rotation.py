"""Large rotations of plane and space frames (frame.py, setting large_rotation): a corotational two-node element with
finite nodal rotations, its exact tangent, and the load-stepped Newton iteration of shell_large_deflection.py. Host
numpy / scipy."""
# Unknowns. u (n,): the translations [m] and one rotation per node, the total angle of a plane frame, the rotation
# vector (axis x angle, |angle| <= pi) of the finite rotation R of a space frame. A Newton update holds spins w (small
# rotations about the fixed global axes): R <- exp(w) R, never a sum of vectors (LargeRotation._moved). A pinned member
# end of a plane frame has its own rotation, one unknown behind those of the nodes.
# Element frame E (rows r1, r2, r3): r1 along the deformed chord (length l); space: r3 = r1 x p / |r1 x p| with p the
# mean of the two end sections' e2 (Rankin and Nour-Omid's choice); plane: r3 = global z; truss bars: e2 turned by the
# smallest rotation from e1 to r1 (it only names their outputs).
# What deforms: the elongation l - h = (2 X . U + U . U) / (l + h), X the undeformed chord, U the difference of the end
# translations (no cancellation), and the end rotations against the chord, t = log(E R R_0^T) per end. With K_t and G_t
# the rotational blocks of the small-displacement stiffness and of the geometric stiffness per unit N (frame.py),
#   N = (E A / h) (l - h + t . G_t t / 2) - N_th,   m = K_t t + N G_t t - f_t,
# f_t the fixed-end moments of the member load in the turned frame and of the thermal moments. The quadratic term is the
# shortening of a bowed member: one element already has the geometric stiffness of linear_buckling, and N, m derive from
# a potential.
# Loads are dead: forces keep their direction and their size per undeformed length. Applied moments keep their axis: in
# a space frame such a moment has no potential, and the tangent is unsymmetric where one acts.
# Forces on the ends in the element frame, L = d t / d spin (inverse left Jacobian of the rotation vector), G^T the spin
# of the element frame per end displacement (local axes, 3 x 12), P_i the rotation columns of end i:
#   g = (-N, .., N, ..) + sum_i P_i^T L_i^T m_i - G S,   S = sum_i L_i^T m_i - q x v,   v = the area of the deflection
# (h^2 / 12) (0, t1_z - t2_z, t2_y - t1_y) that carries the load q. The tangent is its exact derivative, with E turning.
# Between the ends of an element the shown moments leave out N x deflection from the chord (it goes with h^2).
# Stability: pivot signs of the tangent as in shell_large_deflection.py. For the unsymmetric tangent of a moment-loaded
# space frame an odd number of negative ones still tells a passed limit point (det K < 0).
from dataclasses import dataclass

import numpy as np

from ...core.model_check import STRICT
from ...fem.assembly import scatter_local
from ...fem.fixed_pattern import FixedPatternCsr
from .frame import _to_global
from .shell_large_deflection import LargeDeflection, _NotConverged

LOCAL_ROTATION_WARNING = 0.3     # rad: end rotation against the chord above which more elements are advised
LOCAL_ROTATION_LIMIT = 1.5       # rad: ... above which an iterate is given up (the element frame degenerates)
_SMALL_ANGLE = 0.1               # rad: series of the log-map coefficients below
_CROSS_AXIS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])   # e1 x


@dataclass(frozen=True, eq=False)
class FrameElements:
    """Element data of an assembled frame (m elements): chords X (m, 3) and lengths h, axes (m, 3, 3) rows e1, e2, e3,
    the uncondensed local stiffness and geometric stiffness per unit N (m, 12, 12), truss (m,) bool, dofs (m, 2
    per_node) into the unknowns, selected: the 12 local components those are, space."""
    chords: np.ndarray
    lengths: np.ndarray
    axes: np.ndarray
    stiffness: np.ndarray
    geometric: np.ndarray
    truss: np.ndarray
    dofs: np.ndarray
    selected: np.ndarray
    space: bool


# ---- finite rotations, vectorised over the leading axes ----
def skew(vector) -> np.ndarray:
    """(..., 3, 3) matrix of vector x."""
    matrix = np.zeros((*vector.shape[:-1], 3, 3))
    matrix[..., 0, 1], matrix[..., 0, 2], matrix[..., 1, 2] = -vector[..., 2], vector[..., 1], -vector[..., 0]
    matrix[..., 1, 0], matrix[..., 2, 0], matrix[..., 2, 1] = vector[..., 2], -vector[..., 1], vector[..., 0]
    return matrix


def quaternion(vector) -> tuple:
    """(scalar (...,), vector (..., 3)) unit quaternion of rotation vectors."""
    half = 0.5 * np.linalg.norm(vector, axis=-1)
    return np.cos(half), 0.5 * np.sinc(half / np.pi)[..., None] * vector


def rotation_matrix(vector) -> np.ndarray:
    """(..., 3, 3) exp(skew(vector))."""
    scalar, part = quaternion(vector)
    cross = skew(part)
    return np.eye(3) + 2.0 * (scalar[..., None, None] * cross + cross @ cross)


def composed(second, first) -> np.ndarray:
    """Rotation vector (|angle| <= pi) of the rotation `first` followed by `second` (both rotation vectors)."""
    s2, v2 = quaternion(second)
    s1, v1 = quaternion(first)
    scalar = s2 * s1 - np.sum(v2 * v1, axis=-1)
    part = s2[..., None] * v1 + s1[..., None] * v2 + np.cross(v2, v1)
    part = np.where(scalar[..., None] < 0.0, -part, part)
    size = np.linalg.norm(part, axis=-1)
    angle = 2.0 * np.arctan2(size, np.abs(scalar))
    return np.where(size > 1e-150, angle / np.where(size > 1e-150, size, 1.0), 2.0)[..., None] * part


def rotation_vector(matrix) -> np.ndarray:
    """Rotation vector of rotation matrices turned by clearly less than pi (element frames; near pi use composed)."""
    part = 0.5 * np.stack([matrix[..., 2, 1] - matrix[..., 1, 2], matrix[..., 0, 2] - matrix[..., 2, 0],
                           matrix[..., 1, 0] - matrix[..., 0, 1]], axis=-1)
    sine = np.linalg.norm(part, axis=-1)
    angle = np.arctan2(sine, 0.5 * (np.trace(matrix, axis1=-2, axis2=-1) - 1.0))
    return np.where(sine > 1e-150, angle / np.where(sine > 1e-150, sine, 1.0), 1.0)[..., None] * part


def _log_coefficients(square) -> tuple:
    """(c, (dc / d angle) / angle) of L = I - skew / 2 + c skew^2 at angle^2 = square."""
    small = square < _SMALL_ANGLE ** 2
    angle = np.sqrt(np.where(small, 1.0, square))
    half = 0.5 * angle
    cotangent = 1.0 / np.tan(half)
    c = (1.0 - half * cotangent) / angle ** 2
    slope = ((half / np.sin(half) ** 2 - cotangent) / (2.0 * angle ** 2) - 2.0 * c / angle) / angle
    series = 1.0 / 12.0 + square * (1.0 / 720.0 + square * (1.0 / 30240.0 + square / 1209600.0))
    series_slope = 1.0 / 360.0 + square * (4.0 / 30240.0 + square * 6.0 / 1209600.0)
    return np.where(small, series, c), np.where(small, series_slope, slope)


def log_derivative(vector) -> np.ndarray:
    """L (..., 3, 3): change of the rotation vector per spin applied after the rotation."""
    c, _ = _log_coefficients(np.sum(vector * vector, axis=-1))
    cross = skew(vector)
    return np.eye(3) - 0.5 * cross + c[..., None, None] * (cross @ cross)


def spin_moment_derivative(vector, moment) -> np.ndarray:
    """(..., 3, 3) derivative of L(vector)^T moment by the vector at a fixed moment."""
    square = np.sum(vector * vector, axis=-1)
    c, slope = _log_coefficients(square)
    along = np.sum(vector * moment, axis=-1)
    outer = vector[..., :, None] * moment[..., None, :]
    double = along[..., None] * vector - square[..., None] * moment
    return (-0.5 * skew(moment) + c[..., None, None] * (along[..., None, None] * np.eye(3) + outer
                                                        - 2.0 * np.swapaxes(outer, -1, -2))
            + slope[..., None, None] * (double[..., :, None] * vector[..., None, :]))


class _Kinematics:
    """Element frames and deformations at one u (LargeRotation.tangent_operator) and, once asked, their forces."""
    __slots__ = ('u', 'length', 'elongation', 'frame', 'turns', 'gradient', 'sections', 'ratios', 'loads', 'forces')


class LargeRotation(LargeDeflection):
    """Newton solver of one assembled frame: solve(external, element loads[, held values (n_dofs,)]) -> the unknowns u;
    the load steps, halvings, limit point and stability messages are those of LargeDeflection. springs: (nodes' dofs
    (k, per_node), stiffness (k, 6)); links: frame_links.LinkSet; diagonal and free as there, over the unknowns."""
    topic = 'large rotation'
    unstable_advice = 'Add a small load or a slight crookedness that selects the buckled shape'

    def __init__(self, label, elements, springs, links, diagonal, free, load_steps=1, tolerance=1e-6,
                 max_iterations=30, max_cuts=6, model_check=STRICT):
        self.label, self.model_check = label, model_check
        self.load_steps, self.tolerance = int(load_steps), float(tolerance)
        self.max_iterations, self.max_cuts = int(max_iterations), int(max_cuts)
        self.elements = elements
        self.m, self.n_dofs = len(elements.lengths), len(diagonal)
        self.dofs, self.space = elements.dofs, bool(elements.space)
        self.width = elements.dofs.shape[1] // 2
        rotations = [3, 4, 5, 9, 10, 11]
        self.axial = elements.stiffness[:, 6, 6]
        self.bending = elements.stiffness[:, rotations][:, :, rotations]
        self.bowing = elements.geometric[:, rotations][:, :, rotations]
        self.load_moment = np.where(elements.truss, 0.0, elements.lengths ** 2 / 12.0)
        self.spring_dofs, self.spring_stiffness = springs
        self.links = links
        self.free_mask = np.asarray(free, dtype=bool)
        self.free = np.flatnonzero(self.free_mask)
        self.pattern = FixedPatternCsr(self.n_dofs, [self.dofs, self.spring_dofs, links.dofs], free=self.free_mask)
        self.scale = np.zeros(self.n_dofs)
        positive = diagonal > 0.0
        self.scale[positive] = 1.0 / np.sqrt(diagonal[positive])
        self.n_factorizations = self.n_iterations = self.n_cuts = 0
        self.accepted = None      # (u, nodal loads, element loads[, held values]) of the last converged state
        self.shown_only = False
        self._factor, self._last_change, self._first_update = None, 0.0, 0.0
        self._rates, self._jumps = [], []

    # --- unknowns -----------------------------------------------------------------

    def _spread(self, values) -> np.ndarray:
        """(k, 6) global components of the per-node unknowns (k, per_node)."""
        if self.space:
            return values
        full = np.zeros((len(values), 6))
        full[:, [0, 1, 5]] = values
        return full

    def _moved(self, u, update) -> np.ndarray:
        """u after an update (translations added, spins applied after the rotations)."""
        if not self.space:
            return u + update
        moved = (u + update).reshape(-1, 6)
        moved[:, 3:] = composed(update.reshape(-1, 6)[:, 3:], u.reshape(-1, 6)[:, 3:])
        return moved.reshape(-1)

    def between(self, u, other) -> np.ndarray:
        if not self.space:
            return other - u
        update = (other - u).reshape(-1, 6)
        update[:, 3:] = composed(other.reshape(-1, 6)[:, 3:], -u.reshape(-1, 6)[:, 3:])
        return update.reshape(-1)

    def _turned_nodes(self) -> np.ndarray:
        """Nodes of a space frame whose rotation is held (a support or a node without rotation holds all three)."""
        return np.flatnonzero(~self.free_mask.reshape(-1, 6)[:, 3])

    def _held_motion(self, u, held):
        """The update (n_dofs,) that takes the held unknowns of u to their values; None where they are there."""
        motion = np.where(self.free_mask, 0.0, held - u)
        if not np.any(motion):
            return None
        return np.where(self.free_mask, 0.0, self.between(u, self.placed(u, held)))

    def held_rate(self, held, rate) -> np.ndarray:
        """The update of the held unknowns per unit s where their values are `held` and change at `rate`."""
        motion = np.where(self.free_mask, 0.0, rate)
        if self.space:   # spins of a changing rotation vector
            nodes = self._turned_nodes()
            rows, values = motion.reshape(-1, 6), held.reshape(-1, 6)
            rows[nodes, 3:] = np.linalg.solve(log_derivative(values[nodes, 3:]), rows[nodes, 3:, None])[..., 0]
        return motion

    def placed(self, u, held) -> np.ndarray:
        """u with the held unknowns at their values."""
        return np.where(self.free_mask, u, held)

    # --- element state --------------------------------------------------------------

    def tangent_operator(self, u) -> _Kinematics:
        elements, m = self.elements, self.m
        ends = self._spread(u[self.dofs].reshape(2 * m, self.width)).reshape(m, 2, 6)
        state = _Kinematics()
        state.u, state.loads = u, None
        difference = ends[:, 1, :3] - ends[:, 0, :3]
        chord = elements.chords + difference
        state.length = length = np.linalg.norm(chord, axis=1)
        if not np.all(length > 1e-3 * elements.lengths):   # also NaN
            raise _NotConverged('an element shrank to nothing')
        state.elongation = np.sum((2.0 * elements.chords + difference) * difference, axis=1) / (
            length + elements.lengths)
        r1 = chord / length[:, None]
        triads = rotation_matrix(ends[:, :, 3:]) @ np.swapaxes(elements.axes, 1, 2)[:, None]   # columns: e1, e2, e3
        turning = ~elements.truss if self.space else np.zeros(m, dtype=bool)   # frames that follow the end sections
        if self.space:
            e1, e2 = elements.axes[:, 0], elements.axes[:, 1]
            lean = 1.0 + np.sum(e1 * r1, axis=1)
            tilt = np.where(lean > 1e-9, np.sum(e2 * r1, axis=1) / np.maximum(lean, 1e-9), 0.0)
            direction = np.where(turning[:, None], 0.5 * (triads[:, 0, :, 1] + triads[:, 1, :, 1]),
                                 e2 - tilt[:, None] * (e1 + r1))
            r3 = np.cross(r1, direction)
            r3 /= np.linalg.norm(r3, axis=1)[:, None]
        else:
            r3 = np.broadcast_to(np.array([0.0, 0.0, 1.0]), r1.shape)
        state.frame = frame = np.stack([r1, np.cross(r3, r1), r3], axis=1)
        local = frame[:, None] @ triads
        state.turns = np.where(elements.truss[:, None, None], 0.0, rotation_vector(local))
        if not np.all(np.sum(state.turns ** 2, axis=2) < LOCAL_ROTATION_LIMIT ** 2):
            raise _NotConverged(f'an element end turned by more than {LOCAL_ROTATION_LIMIT:g} rad against its chord: '
                                'raise n_elements')
        # G^T, and the ratios it holds of the end sections' e2 (q_i1, q_i2) and of their mean (q_1, q_2): ratios[:, i] =
        # (q_i1, q_i2) / q_2, slope = q_1 / q_2
        state.sections = np.where(turning[:, None, None], local[:, :, :, 1], np.array([0.0, 1.0, 0.0]))
        middle = 0.5 * (state.sections[:, 0] + state.sections[:, 1])
        state.ratios = np.where(turning[:, None, None], state.sections[:, :, :2] / middle[:, 1, None, None], 0.0)
        slope = np.where(turning, middle[:, 0] / middle[:, 1], 0.0)
        gradient = state.gradient = np.zeros((m, 3, 12))
        gradient[:, 0, 2], gradient[:, 0, 8] = slope / length, -slope / length
        for end, first in ((0, 3), (1, 9)):
            gradient[:, 0, first] = 0.5 * state.ratios[:, end, 1]
            gradient[:, 0, first + 1] = -0.5 * state.ratios[:, end, 0]
        gradient[:, 1, 2], gradient[:, 1, 8] = 1.0 / length, -1.0 / length
        gradient[:, 2, 1], gradient[:, 2, 7] = -1.0 / length, 1.0 / length
        return state

    def resultants(self, u, loads):
        """The element loads (m, 6), q global [N/m] and N_th, M_y,th, M_z,th: what LargeDeflection hands to the forces
        and the tangent."""
        return loads

    def _element_forces(self, state, loads) -> dict:
        """N, the end moments and the end forces of the elements (module header), kept on the state."""
        if state.loads is loads:
            return state.forces
        q = np.einsum('mai,mi->ma', state.frame, loads[:, :3])
        turns = state.turns.reshape(self.m, 6)
        bow = np.einsum('mij,mj->mi', self.bowing, turns)
        axial = self.axial * (state.elongation + 0.5 * np.sum(turns * bow, axis=1)) - loads[:, 3]
        fixed_end = self.load_moment[:, None] * np.einsum('ab,mb->ma', _CROSS_AXIS, q)
        thermal = np.zeros((self.m, 3))
        thermal[:, 1:] = loads[:, 4:]
        moments = np.einsum('mij,mj->mi', self.bending, turns) + axial[:, None] * bow
        moments = moments.reshape(self.m, 2, 3)
        moments[:, 0] += thermal - fixed_end
        moments[:, 1] += fixed_end - thermal
        log = log_derivative(state.turns)
        spin_moments = np.einsum('meai,mea->mei', log, moments)
        area = self.load_moment[:, None] * np.einsum('ba,mb->ma', _CROSS_AXIS, state.turns[:, 0] - state.turns[:, 1])
        total = spin_moments.sum(axis=1) - np.cross(q, area)
        ends = -np.einsum('mai,ma->mi', state.gradient, total)
        ends[:, 0] -= axial
        ends[:, 6] += axial
        ends[:, 3:6] += spin_moments[:, 0]
        ends[:, 9:12] += spin_moments[:, 1]
        state.loads = loads
        state.forces = {'q': q, 'bow': bow, 'axial': axial, 'moments': moments, 'log': log, 'area': area,
                        'total': total, 'ends': ends}
        return state.forces

    def _forces(self, u, state, loads) -> np.ndarray:
        """Internal forces over every unknown: elements less the member loads, plus the springs and links."""
        ends = self._element_forces(state, loads)['ends'].reshape(self.m, 4, 3)
        ends = np.einsum('mai,mpa->mpi', state.frame, ends)
        ends[:, 0::2] -= (0.5 * self.elements.lengths[:, None] * loads[:, :3])[:, None]
        total = scatter_local(self.n_dofs, self.dofs, ends.reshape(self.m, 12)[:, self.elements.selected])
        if len(self.spring_dofs):
            total += scatter_local(self.n_dofs, self.spring_dofs,
                                   self.spring_forces(self.spring_stiffness, u[self.spring_dofs]))
        if len(self.links):
            total += scatter_local(self.n_dofs, self.links.dofs, self.links.nodal_forces(u))
        return total

    def spring_forces(self, stiffness, displacement) -> np.ndarray:
        """(k, per_node) forces of springs (k, 6) at node unknowns (k, per_node): k u, and the moments of the energy k .
        rotation vector^2 / 2."""
        if not self.space:
            return stiffness[:, [0, 1, 5]] * displacement
        forces = stiffness * displacement
        forces[:, 3:] = np.einsum('kai,ka->ki', log_derivative(displacement[:, 3:]), forces[:, 3:])
        return forces

    def _spring_blocks(self, u) -> np.ndarray:
        stiffness = self.spring_stiffness
        if not self.space:
            return stiffness[:, [0, 1, 5], None] * np.eye(3)
        moved = u[self.spring_dofs]
        blocks = np.zeros((len(moved), 6, 6))
        blocks[:, range(3), range(3)] = stiffness[:, :3]
        log = log_derivative(moved[:, 3:])
        blocks[:, 3:, 3:] = (np.swapaxes(log, 1, 2) * stiffness[:, None, 3:]
                             + spin_moment_derivative(moved[:, 3:], stiffness[:, 3:] * moved[:, 3:])) @ log
        return blocks

    def tangent_data(self, state, loads) -> np.ndarray:
        """Exact derivative of the internal forces by the translations and spins, on the pattern."""
        m, forces = self.m, self._element_forces(state, loads)
        gradient, axial, q = state.gradient, forces['axial'], forces['q']
        relative = np.broadcast_to(-gradient[:, None], (m, 2, 3, 12)).copy()       # spins of the ends in the frame
        relative[:, 0, range(3), range(3, 6)] += 1.0
        relative[:, 1, range(3), range(9, 12)] += 1.0
        turns = forces['log'] @ relative                                             # d t
        flat = turns.reshape(m, 6, 12)
        d_axial = np.einsum('mi,mij->mj', forces['bow'], flat)
        d_axial[:, 0] -= 1.0
        d_axial[:, 6] += 1.0
        d_axial *= self.axial[:, None]
        d_q = skew(q) @ gradient
        d_moments = ((self.bending + axial[:, None, None] * self.bowing) @ flat
                     + forces['bow'][:, :, None] * d_axial[:, None]).reshape(m, 2, 3, 12)
        d_fixed = self.load_moment[:, None, None] * (_CROSS_AXIS @ d_q)
        d_moments[:, 0] -= d_fixed
        d_moments[:, 1] += d_fixed
        d_spin = (np.swapaxes(forces['log'], 2, 3) @ d_moments
                  + spin_moment_derivative(state.turns, forces['moments']) @ turns)
        d_area = self.load_moment[:, None, None] * (_CROSS_AXIS.T @ (turns[:, 0] - turns[:, 1]))
        d_total = d_spin.sum(axis=1) + skew(forces['area']) @ d_q - skew(q) @ d_area
        blocks = -np.swapaxes(gradient, 1, 2) @ d_total
        blocks[:, 0] -= d_axial
        blocks[:, 6] += d_axial
        blocks[:, 3:6] += d_spin[:, 0]
        blocks[:, 9:12] += d_spin[:, 1]
        blocks -= self._gradient_change(state, forces['total'], relative)
        blocks -= skew(forces['ends'].reshape(m, 4, 3)).reshape(m, 12, 3) @ gradient   # the frame turns
        selected = self.elements.selected
        data = self.pattern.summed(0, _to_global(blocks, state.frame)[:, selected][:, :, selected])
        if len(self.spring_dofs):
            self.pattern.add(data, 1, self._spring_blocks(u=state.u))
        if len(self.links):
            self.pattern.add(data, 2, self.links.blocks(state.u))
        return data

    def _gradient_change(self, state, total, relative) -> np.ndarray:
        """(m, 12, 12) derivative of G S at a fixed S = total."""
        change = np.zeros((self.m, 12, 12))
        inverse = np.zeros((self.m, 12))                                             # d(1 / l)
        inverse[:, 0], inverse[:, 6] = 1.0 / state.length ** 2, -1.0 / state.length ** 2
        across = total[:, 1, None] * inverse
        change[:, 1], change[:, 7] = -total[:, 2, None] * inverse, total[:, 2, None] * inverse
        if self.space:
            middle = 0.5 * (state.sections[:, 0] + state.sections[:, 1])
            follows = np.where(self.elements.truss, 0.0, 1.0)[:, None]
            slope = follows * (middle[:, 0] / middle[:, 1])[:, None]
            d_sections = -skew(state.sections) @ relative                              # (m, 2, 3, 12)
            d_middle = 0.5 * d_sections.sum(axis=1)
            over = follows / middle[:, 1, None]
            d_slope = over * (d_middle[:, 0] - slope * d_middle[:, 1])
            across = across + total[:, 0, None] * (d_slope / state.length[:, None] + slope * inverse)
            for end, first in ((0, 3), (1, 9)):
                d_ratios = over[:, None] * (d_sections[:, end, :2]
                                            - state.ratios[:, end, :, None] * d_middle[:, 1, None])
                change[:, first] = 0.5 * total[:, 0, None] * d_ratios[:, 1]
                change[:, first + 1] = -0.5 * total[:, 0, None] * d_ratios[:, 0]
        change[:, 2], change[:, 8] = across, -across
        return change

    # --- hooks of LargeDeflection ------------------------------------------------------

    def _initial_forces(self, loads) -> np.ndarray:
        """Size of the member and thermal loads: their forces on the undeformed frame."""
        start = np.zeros(self.n_dofs)
        return self._forces(start, self.tangent_operator(start), loads)

    def element_load_forces(self, u, state, loads) -> np.ndarray:
        """Change of the internal forces by the member and thermal loads (they enter linearly), so their nodal loads
        with the opposite sign, on the frame turned to u."""
        return self._forces(u, state, loads) - self._forces(u, state, np.zeros_like(loads))

    def _line_search(self, u, update, state, loads, residual) -> float:
        """Full steps; an update against its own force ends the increment (the tangent is not positive)."""
        if not float(residual @ update) >= 0.0:   # 0: a support that moves without a force on the free unknowns
            raise _NotConverged('the tangent stiffness is indefinite: a limit or bifurcation point')
        return 1.0

    def _translations(self, u) -> np.ndarray:
        return self._spread(u[self.dofs].reshape(2 * self.m, self.width))[:, :3]

    def _note_rotation(self, u):
        largest = float(np.sqrt(np.sum(self.tangent_operator(u).turns ** 2, axis=2).max()))
        if largest > LOCAL_ROTATION_WARNING:
            self.model_check.warn(
                f'{self.label}: large rotation: an element bends by {largest:.2g} rad against its chord',
                'each element takes this part as small: raise n_elements of the strongly bent members (the error '
                'falls with its fourth power)', key=(self.label, 'rotation'))

    # --- outputs ------------------------------------------------------------------------

    def state_forces(self, u, external, loads, held=None) -> tuple:
        """Of a state as in `accepted`: (start-end forces (m, 12) in the turned element frames and q (m, 3) in them, as
        frame.section_forces takes them; internal - external (n_dofs,): the reactions at the held unknowns)."""
        state = self.tangent_operator(u)
        reaction = self._forces(u, state, loads) - external
        forces = state.forces
        ends = forces['ends'].copy()
        half = 0.5 * self.elements.lengths[:, None] * forces['q']
        ends[:, :3] -= half
        ends[:, 6:9] -= half
        return ends, forces['q'], reaction

    def shape(self, u) -> tuple:
        """(axes (m, 3, 3) of the turned element frames, end rotations (m, 2, 3) against the chords) for drawing."""
        state = self.tangent_operator(u)
        return state.frame, state.turns
