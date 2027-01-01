"""Large deflection of the flat-facet shell (shell.py, setting large_deflection): Green-Lagrange membrane strain of
every facet in its undeformed frame, linear bending, transverse shear and drilling, Newton with the consistent symmetric
tangent, an exact line search and load steps that are halved when an increment fails. Host numpy / scipy."""
# Kinematics (total Lagrangian, all dofs global). h_a = d u / d x_a (a = 1, 2: the facet axes; u the global translation
# vector, constant on a CST facet), e_lin the linear membrane strain of shell.py:
#   E_11 = e_11 + |h_1|^2 / 2,  E_22 = e_22 + |h_2|^2 / 2,  2 E_12 = 2 e_12 + h_1 . h_2,  kappa linear in the rotations.
# E vanishes for every rigid motion of a facet, however large. The curvature uses the rotation components theta as small
# ones: a rolled strip has theta = sin(phi) instead of phi, so its curvature is low by the factor cos(phi) (2 % at a
# slope angle of 0.2 rad, 4.5 % at 0.3, 12 % at 0.5; the largest facet rotation above ROTATION_WARNING is reported).
# Inertia: shell_large_dynamics.py. This covers stretching of plates and membranes at deflections of many thicknesses,
# stress stiffening, buckled films and shallow snap-through states, not strips that roll up.
# Section: (N, M) = S (E, kappa) + s0, S = [[A, B], [B, D]], s0 = (N0, M0) (laminate.py; one homogeneous thickness:
# B = 0, s0 = 0). With the operator C(u) = d(E, kappa) / du_e (6 x 18):
#   f_int = int C^T (N, M) dA + K_r u,   K_T = int (C^T S C + G^T N G) dA + K_r,
# K_r the linear shear and drilling stiffness, G^T N G the geometric stiffness on the translations (exact second
# derivative of E, so K_T is the exact and symmetric derivative of f_int). Loads are dead (fixed direction and area).
# Along an update d the strains are quadratic, so the slope of the potential g(a) = d . (f_int(u + a d) - f_ext) is a
# cubic whose coefficients one element pass gives: a step that overshoots (g(1) > LINE_SEARCH_SLOPE |g(0)|) stops at its
# first root. An update along which the potential rises (g(0) >= 0: K_T is indefinite) ends the increment.
# Increments: external load vector and s0 run together in a straight line from the last converged ones to the new ones,
# load_steps equal parts on the first solve, one afterwards (time steps, coupled re-solves), halved up to max_cuts
# times.
# Convergence: |S_0 r| <= tolerance x its value at the start of the increment (S_0 = 1 / sqrt(K_ii) of the undeformed
# shell), i.e. relative to the change of load: measured against all forces, the reactions of a strong film tension would
# hide a small pressure. Backstops at round-off: ROUND_OFF x the largest of the applied, initial-stress and internal
# forces, or a full update below UPDATE_FLOOR of the solution (the error left is of its square).
# Stability: the pivot signs of the tangent (Sylvester) at the converged state; a negative one is refused (model_check):
# an equilibrium beyond a bifurcation, e.g. a flat film under compression, which a real one leaves. The factor of the
# last iteration, one update old, stands in for it only when that update was below STALE_UPDATE of the solution and it
# has no negative pivot: a straight sheet in compression converges in one iteration, whose tangent is that of the
# unloaded shell. A path that jumps to a far stable branch within one increment is
# found by bisecting an increment that went much further than its first update (_find_jump, snap_through.py) and told.
from dataclasses import dataclass

import numpy as np

from ...core.model_check import STRICT
from ...fem.assembly import scatter_local
from ...fem.fixed_pattern import FixedPatternCsr
from .plate_shell_dynamics import equilibrated_superlu
from .snap_through import JUMP_RATIO, SMALLEST_JUMP, locate_jump

LINE_SEARCH_SLOPE = 0.5       # |slope of the potential after / before| a full Newton step may leave
UPDATE_FLOOR = 1e-8           # scaled update / scaled solution that counts as converged
ROUND_OFF = 1e-13             # scaled residual / scaled forces that counts as zero
STALE_UPDATE = 1e-3           # last update / solution up to which its tangent's pivot signs count for the solution
LIMIT_RATE = 1.0 / 0.3        # first update per load against the first increment's: at a limit point
ROTATION_WARNING = 0.3        # rad: largest bending rotation of a node before the curvature error (~4.5 %) is reported
_ELEMENT_NODES = 3
_COMPONENTS = 6


class _NotConverged(Exception):
    pass


@dataclass(frozen=True, eq=False)
class ShellElements:
    """Element data of the assembled shell (m facets, local dofs of shell.py): area (m,), gradients (m, 3, 2), rotation
    (m, 3, 3), membrane and bending operators (m, 3, 18), the section S (m, 6, 6), rest: shear + drilling stiffness
    (m, 18, 18) in local dofs, owners (m, 3) the dof-owning nodes."""
    area: np.ndarray
    gradients: np.ndarray
    rotation: np.ndarray
    membrane: np.ndarray
    bending: np.ndarray
    section: np.ndarray
    rest: np.ndarray
    owners: np.ndarray


def _quadratic(gradient) -> np.ndarray:
    """(m, 6) part of (E, kappa) quadratic in the displacement gradients h (m, 2, 3)."""
    strain = np.zeros((len(gradient), 6))
    strain[:, 0] = 0.5 * np.einsum('mi,mi->m', gradient[:, 0], gradient[:, 0])
    strain[:, 1] = 0.5 * np.einsum('mi,mi->m', gradient[:, 1], gradient[:, 1])
    strain[:, 2] = np.einsum('mi,mi->m', gradient[:, 0], gradient[:, 1])
    return strain


class LargeDeflection:
    """Newton solver of one assembled shell; keeps the last converged displacement and its loads (accepted) to start the
    next solve from. diagonal: that of the linear stiffness (n_dofs,); free: bool (n_dofs,). Base class of the frames'
    LargeRotation (frame_large_rotation.py), which replaces the element quantities and the hooks below."""
    topic = 'large deflection'
    unstable_advice = ('Add a small imperfection that selects the buckled shape (a transverse pressure, or an explicit '
                       'surface with a slight height)')

    def __init__(self, label, elements, diagonal, free, load_steps=1, tolerance=1e-6, max_iterations=30, max_cuts=6,
                 model_check=STRICT):
        self.label, self.model_check = label, model_check
        self.load_steps, self.tolerance = int(load_steps), float(tolerance)
        self.max_iterations, self.max_cuts = int(max_iterations), int(max_cuts)
        self.area, self.gradients, self.section = elements.area, elements.gradients, elements.section
        m = len(self.area)
        self.m, self.n_dofs = m, len(diagonal)
        rotation = self.rotation = elements.rotation
        operator = np.concatenate([elements.membrane, elements.bending], axis=1).reshape(m, 6, _COMPONENTS, 3)
        self.operator = np.einsum('mabj,mji->mabi', operator, rotation).reshape(m, 6, 18)
        self.rest = np.einsum('mpi,mapbq,mqj->maibj', rotation, elements.rest.reshape(m, 6, 3, 6, 3), rotation,
                              optimize=True).reshape(m, 18, 18)
        self.dofs = (_COMPONENTS * elements.owners[:, :, None] + np.arange(_COMPONENTS)).reshape(m, 18)
        self.free_mask = np.asarray(free, dtype=bool)
        self.free = np.flatnonzero(self.free_mask)
        self.pattern = FixedPatternCsr(self.n_dofs, [elements.owners], free=self.free_mask, block=_COMPONENTS)
        self.scale = np.zeros(self.n_dofs)
        positive = diagonal > 0.0
        self.scale[positive] = 1.0 / np.sqrt(diagonal[positive])
        self.n_factorizations = self.n_iterations = self.n_cuts = 0
        self.accepted = None      # (u, *loads) of the last converged state, loads as `solve` takes them
        self.shown_only = False   # it is a point of a load path (load_path.py): no start for the next solve
        self._factor = None       # HostFactor of the last Newton iteration of the running solve
        self._last_change = 0.0   # weighted size of its update / of the state it gave
        self._first_update = 0.0  # weighted size of the first update of the last increment
        self._rates = []          # first update per load of every increment of the running solve
        self._jumps = []          # (low, high, size [m], left) of the running solve (_find_jump)

    # --- element quantities -------------------------------------------------------

    def _gradient(self, element_dofs):
        """h (m, 2, 3) of element dofs (m, 18)."""
        translations = element_dofs.reshape(self.m, 6, 3)[:, 0::2]
        return np.einsum('mka,mki->mai', self.gradients, translations)

    def strains(self, u) -> np.ndarray:
        """(m, 6) Green-Lagrange membrane strain and curvature."""
        element_dofs = u[self.dofs]
        strain = np.einsum('mai,mi->ma', self.operator, element_dofs)
        return strain + _quadratic(self._gradient(element_dofs))

    def tangent_operator(self, u) -> np.ndarray:
        """C(u) (m, 6, 18)."""
        h = self._gradient(u[self.dofs])
        operator = self.operator.copy()
        for node in range(_ELEMENT_NODES):
            columns = slice(_COMPONENTS * node, _COMPONENTS * node + 3)
            along_1, along_2 = self.gradients[:, node, 0, None], self.gradients[:, node, 1, None]
            operator[:, 0, columns] += along_1 * h[:, 0]
            operator[:, 1, columns] += along_2 * h[:, 1]
            operator[:, 2, columns] += along_1 * h[:, 1] + along_2 * h[:, 0]
        return operator

    def resultants(self, u, initial) -> np.ndarray:
        """(m, 6): N_11, N_22, N_12, M_11, M_22, M_12 (second Piola-Kirchhoff, facet frame); initial (m, 6) s0."""
        return np.einsum('mab,mb->ma', self.section, self.strains(u)) + initial

    def _forces(self, u, operator, resultants) -> np.ndarray:
        """f_int over every dof."""
        local = self.area[:, None] * np.einsum('mai,ma->mi', operator, resultants)
        local += np.einsum('mij,mj->mi', self.rest, u[self.dofs])
        return scatter_local(self.n_dofs, self.dofs, local)

    def internal_forces(self, u, initial) -> np.ndarray:
        return self._forces(u, self.tangent_operator(u), self.resultants(u, initial))

    def tangent_data(self, operator, resultants) -> np.ndarray:
        """K_T on the pattern."""
        blocks = np.swapaxes(operator, 1, 2) @ (self.area[:, None, None] * (self.section @ operator))
        blocks += self.rest
        force = np.stack([resultants[:, [0, 2]], resultants[:, [2, 1]]], axis=1)
        pair = self.area[:, None, None] * (self.gradients @ force @ np.swapaxes(self.gradients, 1, 2))
        for component in range(3):
            blocks[:, component::_COMPONENTS, component::_COMPONENTS] += pair
        return self.pattern.summed(0, blocks)

    def tangent(self, u, initial):
        """K_T (n_dofs, n_dofs) host CSR at u."""
        return self.pattern.full(self.tangent_data(self.tangent_operator(u), self.resultants(u, initial)))

    def strain_energy(self, u, initial) -> float:
        """Stored energy [J] relative to u = 0 (the initial stress works on the strains)."""
        strain, element_dofs = self.strains(u), u[self.dofs]
        density = np.einsum('ma,mab,mb->m', strain, self.section, strain, optimize=True) * 0.5
        density += np.einsum('ma,ma->m', strain, initial)
        rest = 0.5 * np.einsum('mi,mij,mj->', element_dofs, self.rest, element_dofs, optimize=True)
        return float(density @ self.area) + float(rest)

    # --- Newton ---------------------------------------------------------------------

    def solve(self, *loads) -> np.ndarray:
        """The displacement (n_dofs,) in equilibrium with loads = (external load vector, initial resultants (m, 6)), for
        LargeRotation also (n_dofs,) the values of the held unknowns; ValueError naming the load fraction reached when
        the smallest increment fails. The accepted state changes only on success."""
        first = self.accepted is None or self.shown_only
        start = (np.zeros(self.n_dofs), *(np.zeros_like(part) for part in loads)) if first else self.accepted
        steps = self.load_steps if first else 1
        self._factor, self._reached, self._jumps, self._rates = None, 0.0, [], []
        u = start[0]
        try:
            for index in range(steps):
                u = self._march(u, start, loads, index / steps, (index + 1) / steps, 0)
        except _NotConverged as exc:
            origin = 'zero load' if first else 'the last converged state'
            failed = self._first_update / 0.5 ** self.max_cuts * steps   # rate of the smallest increment
            if self._rates and failed > LIMIT_RATE * self._rates[0] > 0.0:
                advice = ('The structure gives way much faster there than at first: it snaps, buckles or collapses at '
                          'about this load, where no nearby static state exists and smaller load steps cannot help. A '
                          'load_path study follows the equilibria beyond the limit point, a prescribed displacement in '
                          'place of the load holds the structure there, a time_dependent study with inertia computes '
                          'the jump')
            else:
                advice = ('Either the load passes a limit point (snap-through, buckling collapse), where no nearby '
                          'static state exists, or the increments are too coarse: raise load_steps or max_iterations, '
                          'or load it gradually in a quasi-static time-dependent study; a load_path study follows the '
                          'equilibria beyond a limit point')
            raise ValueError(
                f'{self.label}: {self.topic}: no equilibrium found beyond {100.0 * self._reached:.4g} % of the '
                f'load from {origin} after {self.max_cuts} halvings of the load step ({exc}). {advice}') from None
        finally:
            factor, self._factor = self._factor, None
        self._check_stable(u, loads[1], factor)
        self._tell_jumps('zero load' if first else 'the last converged state')
        self.accepted, self.shown_only = (u, *(part.copy() for part in loads)), False
        self._note_rotation(u)
        return u

    def show(self, u, *loads) -> None:
        """An equilibrium found elsewhere as the accepted state; the next solve starts from the unloaded structure."""
        self.accepted, self.shown_only = (u, *loads), True

    @staticmethod
    def _blended(start, target, share) -> tuple:
        """Loads at the share of the way from those of the state `start` to target."""
        return tuple((1.0 - share) * old + share * new for old, new in zip(start[1:], target, strict=True))

    def _march(self, u, start, target, low, high, depth):
        before = u
        try:
            u = self._increment(u, *self._blended(start, target, high))
            first = self._first_update
            rate = first / (high - low)
            if first > 0.0 and (self._weight(u - before) > JUMP_RATIO * first
                                or self._rates and rate > JUMP_RATIO * self._rates[-1]):
                self._find_jump(before, u, start, target, low, high)
            if first > 0.0:
                self._rates.append(rate)
        except _NotConverged:
            if depth >= self.max_cuts:
                raise
            self.n_cuts += 1
            middle = 0.5 * (low + high)
            u = self._march(u, start, target, low, middle, depth + 1)
            return self._march(u, start, target, middle, high, depth + 1)
        self._reached = high
        return u

    def _find_jump(self, before, after, start, target, low, high) -> None:
        """Bisect the increment [low, high], which went much further than its first Newton update or started at a
        near limit point (snap_through.locate_jump), and keep a jump for _tell_jumps."""
        factor, change = self._factor, self._last_change

        def advance(u, first, last):
            try:
                return self._increment(u, *self._blended(start, target, low + last * (high - low)))
            except _NotConverged:
                return None
        translations = self._translations
        jump = locate_jump(advance, before, after,
                           lambda a, b: float(np.abs(translations(a) - translations(b)).max(initial=0.0)))
        self._factor, self._last_change = factor, change
        if jump is not None:
            size = float(np.linalg.norm(translations(jump.after - jump.before), axis=1).max())
            if size >= SMALLEST_JUMP * float(np.abs(translations(jump.after)).max()):
                self._jumps.append((low + jump.low * (high - low), low + jump.high * (high - low), size, jump.left))

    def _translations(self, u) -> np.ndarray:
        """(nodes, 3) displacements [m] of the unknowns."""
        return u.reshape(-1, _COMPONENTS)[:, :3]

    def _tell_jumps(self, origin) -> None:
        for low, high, size, left in self._jumps:
            place = f'{100.0 * low:.5g} and {100.0 * high:.5g} % of the load from {origin}'
            told = f'{self.label}: {self.topic}'
            if left:
                self.model_check.warn(f'{told}: between {place} the load step left the equilibrium it came from and '
                                      f'landed on another one, up to {size:.3g} m away; the first one still exists '
                                      'there: raise load_steps')
            else:
                self.model_check.warn(f'{told}: snap-through: between {place} the equilibrium ends and the structure '
                                      f'jumps by up to {size:.3g} m to another one. The result is a static '
                                      'equilibrium too, but the motion in between is not computed; a load_path study '
                                      'follows the whole path with its unstable part')

    def _norm(self, vector) -> float:
        return float(np.linalg.norm(self.scale * vector))

    def _increment(self, u, external, initial, held=None):
        """Newton iterations from u (not modified) at fixed loads; held (LargeRotation): the values the held unknowns
        move to in the first iteration, along its tangent."""
        motion = None if held is None else self._held_motion(u, held)
        if motion is None and not (np.any(external) or np.any(initial) or np.any(u)):
            return u   # unloaded and undeformed: its internal forces are round-off, with no load to measure them by
        self._first_update = 0.0
        applied = max(self._norm(external), self._norm(self._initial_forces(initial)))
        for iteration in range(self.max_iterations + 1):
            operator, resultants = self.tangent_operator(u), self.resultants(u, initial)
            internal = self._forces(u, operator, resultants)
            if not np.all(np.isfinite(internal)):
                raise _NotConverged('non-finite internal forces')
            residual = external - internal
            moving = motion is not None and iteration == 0
            if moving:
                residual -= self.pattern.full(self.tangent_data(operator, resultants)) @ motion
            residual[~self.free_mask] = 0.0
            error = self._norm(residual)
            if iteration == 0:
                start = error
            if not moving and error <= max(self.tolerance * start if iteration else 0.0,
                            ROUND_OFF * max(applied, self._norm(internal))):
                return u
            if iteration == self.max_iterations:
                raise _NotConverged(f'residual still {error / start:.2g} of its start after {iteration} iterations')
            update = self._solve_tangent(operator, resultants, residual)
            fraction = self._line_search(u, update, operator, resultants, residual)
            if moving:
                update = update + motion
            u = self._moved(u, fraction * update)
            self.n_iterations += 1
            size, moved = self._weight(update), self._weight(u)
            self._first_update = self._first_update or size
            self._last_change = fraction * size / moved if moved > 0.0 else 1.0
            if fraction == 1.0 and size <= UPDATE_FLOOR * moved:
                return u

    def _moved(self, u, update) -> np.ndarray:
        return u + update

    def between(self, u, other) -> np.ndarray:
        """The update that takes the state u to another one."""
        return other - u

    def _weight(self, vector) -> float:
        """Stiffness-weighted size of a displacement (its energy scale)."""
        used = self.scale > 0.0
        return float(np.linalg.norm(vector[used] / self.scale[used]))

    def _initial_forces(self, initial) -> np.ndarray:
        local = self.area[:, None] * np.einsum('mai,ma->mi', self.operator, initial)
        return scatter_local(self.n_dofs, self.dofs, local)

    def stress_forces(self, u, resultants) -> np.ndarray:
        """Nodal forces int C(u)^T (N, M) dA of resultants (m, 6) alone on the shell deformed to u."""
        return self.element_load_forces(u, self.tangent_operator(u), resultants)

    def element_load_forces(self, u, operator, loads) -> np.ndarray:
        """Internal forces of element loads (m, 6) (here: initial resultants) alone, at the tangent_operator of u."""
        local = self.area[:, None] * np.einsum('mai,ma->mi', operator, loads)
        return scatter_local(self.n_dofs, self.dofs, local)

    def _solve_tangent(self, operator, resultants, residual) -> np.ndarray:
        matrix = self.pattern.reduced(self.tangent_data(operator, resultants))
        try:
            self._factor = equilibrated_superlu(matrix)
        except RuntimeError as exc:   # 'Factor is exactly singular'
            raise _NotConverged(f'singular tangent ({exc}): a limit or bifurcation point') from None
        self.n_factorizations += 1
        update = np.zeros(self.n_dofs)
        update[self.free] = self._factor.solve(residual[self.free])
        if not np.all(np.isfinite(update)):
            raise _NotConverged('non-finite update: a limit or bifurcation point')
        return update

    def _line_search(self, u, update, operator, resultants, residual) -> float:
        """Fraction in (0, 1] of the update (module header)."""
        slope = -float(residual @ update)
        if not slope < 0.0:
            raise _NotConverged('the tangent stiffness is indefinite: a limit or bifurcation point')
        return self._first_root(*self._slope_terms(update, operator, resultants), slope)

    def _slope_terms(self, update, operator, resultants) -> tuple:
        """(cubic, square, linear) coefficients in a of d . f_int(u + a d) - d . f_int(u), d the update."""
        element_update = update[self.dofs]
        linear = np.einsum('mai,mi->ma', operator, element_update)      # d(strain) = a linear + a^2 bend
        bend = _quadratic(self._gradient(element_update))
        stress_linear = np.einsum('mab,mb->ma', self.section, linear)
        stress_bend = np.einsum('mab,mb->ma', self.section, bend)

        def total(left, right):
            return float(np.einsum('ma,ma,m->', left, right, self.area, optimize=True))
        rest = float(np.einsum('mi,mij,mj->', element_update, self.rest, element_update, optimize=True))
        cubic = 2.0 * total(stress_bend, bend)
        square = 3.0 * total(stress_linear, bend)
        first = total(stress_linear, linear) + 2.0 * total(resultants, bend) + rest
        return cubic, square, first

    @staticmethod
    def _first_root(cubic, square, first, slope) -> float:
        """Smallest root in (0, 1) of slope + first a + square a^2 + cubic a^3 when the full step overshoots, else 1."""
        if cubic + square + first + slope <= LINE_SEARCH_SLOPE * abs(slope):
            return 1.0
        roots = np.roots([cubic, square, first, slope]) if cubic > 0.0 else np.zeros(0)
        real = roots[np.abs(roots.imag) <= 1e-9 * (1.0 + np.abs(roots.real))].real
        inside = real[(real > 0.0) & (real < 1.0)]
        return float(inside.min()) if inside.size else 1.0

    # --- checks -------------------------------------------------------------------------

    def _check_stable(self, u, initial, factor):
        """Refuse a converged state whose tangent has negative pivots (module header); factor: of the last iteration,
        None without one."""
        from ...fem.line_fem import _equilibration, _scaled
        from ...solvers.sparse_direct import superlu_counting_inertia, superlu_inertia
        recent = factor is not None and self._last_change <= STALE_UPDATE
        inertia = superlu_inertia(factor.lu) if recent else None
        if inertia is not None and inertia[1] == 0:
            return
        matrix = self.pattern.reduced(self.tangent_data(self.tangent_operator(u), self.resultants(u, initial)))
        try:
            inertia = superlu_counting_inertia(_scaled(matrix, _equilibration(matrix)))
            self.n_factorizations += 1
        except RuntimeError:
            inertia = (0, 1)
        if inertia is None:
            self.model_check.warn(f'{self.label}: the stability of the deformed state could not be decided',
                                  'its tangent stiffness needed row exchanges, so its pivot signs do not count the '
                                  'unstable motions', key=(self.label, 'stability'))
        elif inertia[1]:
            self.model_check.refuse(
                f'{self.label}: the computed equilibrium is unstable ({inertia[1]} motion(s) with a negative '
                f'stiffness): the load is beyond a buckling point. {self.unstable_advice}',
                'the unbuckled state is returned, which a real structure leaves at the smallest disturbance',
                key=(self.label, 'unstable'))

    def _note_rotation(self, u):
        local = np.einsum('mij,mkj->mki', self.rotation, u[self.dofs].reshape(self.m, 6, 3)[:, 1::2])
        largest = float(np.sqrt((local[..., :2] ** 2).sum(axis=-1).max()))   # without the drilling rotation
        if largest > ROTATION_WARNING:
            self.model_check.warn(
                f'{self.label}: large deflection: rotations up to {largest:.2g} rad',
                'the stretching is computed for any rotation, but the bending curvature is too small by about 1 - '
                'cos(rotation) (4.5 % at 0.3 rad, 12 % at 0.5)', key=(self.label, 'rotation'))
