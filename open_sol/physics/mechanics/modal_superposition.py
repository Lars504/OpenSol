"""Superposition of the vibration modes a FEM solid found last: participation factors, effective masses and Coriolis
coupling (ModalBasis), the combination of modal amplitudes given by a covariance (or by absolute values) into nodal
displacement and stress fields (combined_fields), and what the random_vibration and shock_response features share
(ModalResult: caching per eigenfrequency solve, points, fields, warnings). Host numpy."""
# Modes: phi_i real, peak node 1 m, m_i = phi_i . M phi_i. The supports move with the base acceleration a(t) along the
# unit vector r and u is relative to them: q_i'' + 2 zeta w_i q_i' + w_i^2 q_i = -Gamma_i a, u = sum_i phi_i q_i,
# participation factor Gamma_i = phi_i . M r / m_i, effective mass (phi_i . M r)^2 / m_i. Over all modes the effective
# masses sum to the mass whose motion is not prescribed, a little below r . M r (the consistent mass of the held nodes).
# Combination: any second moment E[q q^T] = R = L L^T turns a field s = sum_i s_i q_i into the squares
# sum_k (sum_i s_i L_ik)^2, one linear stress evaluation per column of L, cross terms included. The von Mises stress is
# a quadratic form of the stress, so its mean square is sum_k vM(s_k)^2 (Segalman et al., J. Sound Vib. 230 (2000)
# 393), not the von Mises stress of the RMS components. Nodal stresses are averaged over the elements first (linear),
# then squared, as the static stress display. The elements at an outline between two bodies keep their own node stresses
# (fem.outline_fields) through the same sums: their entries follow those of the nodes (ModalBasis.outlines).
import math
import weakref

import numpy as np

from ...core.model_check import model_check_of
from ...core.renderer import FieldInfo
from ...core.solver_base import ResultNotSolved
from ...fem.outline_fields import side_value
from .stress_measures import equivalent_stress, stress_components

AXES = ('x', 'y', 'z')
RANDOM_PREFIX, SHOCK_PREFIX = 'random', 'shock'
RANDOM_RATE = 'random_rate'
_EIGENFREQUENCY = 'eigenfrequency'   # = schema.EIGENFREQUENCY_STUDY
LOW_MASS_FRACTION = 0.9   # summed effective mass of the used modes below which the results warn
_ZERO_EIGENVALUE = 1e-15  # of the largest: dropped columns of a covariance factor


# ---- fields ----
def quantity_names(dimensions) -> tuple:
    """Field names of a combined response without their prefix."""
    return (*(f'u_{axis}' for axis in AXES[:dimensions]), 'u_abs', *stress_components(dimensions), 'von_mises')


def _field_infos(prefix, word, dimensions) -> dict:
    infos = {}
    for name in quantity_names(dimensions):
        displacement = name.startswith('u_')
        what = ('displacement' + ('' if name == 'u_abs' else f' {name[2:]}') if displacement else
                'von Mises stress' if name == 'von_mises' else f'stress {name[len("stress_"):]}')
        infos[f'{prefix}_{name}'] = FieldInfo(
            f'{prefix}_{name}', f'{word} {what}', unit='m' if displacement else 'Pa',
            cmap='viridis' if displacement else 'inferno', parity='even', requires_study=_EIGENFREQUENCY,
            on_request=True)
    return infos


def modal_field_infos(dimensions) -> dict:
    """{name: FieldInfo} of the random_vibration and shock_response fields of a 2D / 3D solid, all on_request."""
    rate = FieldInfo(RANDOM_RATE, 'Mean frequency of the random von Mises stress', unit='Hz', cmap='viridis',
                     parity='even', requires_study=_EIGENFREQUENCY, on_request=True)
    return {**_field_infos(RANDOM_PREFIX, 'RMS', dimensions), RANDOM_RATE: rate,
            **_field_infos(SHOCK_PREFIX, 'Peak shock', dimensions)}


MODAL_FIELD_INFOS = {2: modal_field_infos(2), 3: modal_field_infos(3)}
MODAL_FIELDS = frozenset(MODAL_FIELD_INFOS[2]) | frozenset(MODAL_FIELD_INFOS[3])


def shown_modal_fields(physics, dimensions) -> dict:
    """The MODAL_FIELD_INFOS a renderer of `physics` lists: those of its random_vibration / shock_response features."""
    prefixes = tuple(f'{result.prefix}_' for result in physics.modal_results)
    if not prefixes:
        return {}
    return {name: info for name, info in MODAL_FIELD_INFOS[dimensions].items() if name.startswith(prefixes)}


def _result_of(physics, name):
    for result in physics.modal_results:
        if name.startswith(f'{result.prefix}_'):
            return result
    needed = 'random_vibration' if name.startswith(RANDOM_PREFIX) else 'shock_response'
    raise ValueError(f"field '{name}' needs a {needed} feature on the solid")


def modal_field(physics, name) -> np.ndarray:
    """(n,) nodal values of a MODAL_FIELDS name over the full-mesh dof map (0 off the solid)."""
    return _result_of(physics, name).field(physics, name)


def modal_own_rows(physics, name) -> tuple:
    """(OutlineSides, elements int64 (k,) at the outlines between bodies, own node values (k, n_local)) of a
    MODAL_FIELDS name."""
    basis, values = _result_of(physics, name).extended(physics, name)
    sides, elements, nodes = basis.outlines(physics)
    own = values[len(basis.layout.points):]
    return sides, elements, own.reshape(len(elements), -1) if elements.size else np.zeros((0, 1))


# ---- the solid's side ----
class SolidLayout:
    """Where the unknowns of a FEM solid sit: points (n, d) and active (n,) of the scalar dofs of its displacement
    vector, to_full(values) from these dofs to the full-mesh map."""

    def __init__(self, physics):
        self.dimensions = 3 if physics.domain.mesh.points.shape[1] == 3 else 2
        system = physics.system
        if self.dimensions == 3:
            self._dofs, self._solid = system.full, physics.solid_elements
            self.points, self.active = system.full.dof_points(), np.asarray(system.active, dtype=bool)
            self._index = None
        else:
            self._dofs = system.dofs
            self.points = system.dofs.dof_points()
            self.active = np.ones(len(self.points), dtype=bool)
            self._index = np.searchsorted(system.full_dofs.global_ids, system.dofs.global_ids)
            self._n_full = system.n_global

    def nodes_of(self, elements) -> np.ndarray:
        """(m, n_local) scalar dofs of solid mesh elements."""
        if self._index is None:
            return self._dofs.element_dofs[elements]
        return self._dofs.element_dofs[np.searchsorted(self._dofs.elements, elements)]

    def elements_at(self, dof) -> np.ndarray:
        """Solid mesh elements with the scalar dof."""
        found = np.flatnonzero((self._dofs.element_dofs == dof).any(axis=1))
        return found[self._solid[found]] if self._index is None else np.asarray(self._dofs.elements)[found]

    def to_full(self, values) -> np.ndarray:
        if self._index is None:
            return np.where(self.active, values, 0.0)
        full = np.zeros(self._n_full)
        full[self._index] = values
        return full

    def nearest(self, point) -> int:
        """The solid dof nearest to `point` [m]."""
        distance = np.sum((self.points - np.asarray(point, dtype=np.float64)) ** 2, axis=1)
        return int(np.argmin(np.where(self.active, distance, np.inf)))


def nodal_stresses(physics, displacement, own) -> np.ndarray:
    """(n + k n_local, 4 or 6) elastic stress components (stress_measures order) of a nodal displacement (n, d) of the
    solid: averaged over the elements at each dof, then of the solid elements `own` (k,) alone at their nodes; no
    thermal or initial stress."""
    if displacement.shape[1] == 3:
        from ...fem.elasticity3d import element_strains_3d, local_dof_points_3d, nodal_average_3d
        dofs, solid = physics.system.full, np.flatnonzero(physics.solid_elements)
        strains = element_strains_3d(dofs, displacement, local_dof_points_3d(physics.order), elements=solid)[1]
        values = physics._point_outputs(solid, strains, False)
        local = np.stack([values[name] for name in stress_components(3)], axis=-1)
        return _with_own(nodal_average_3d(dofs, local, elements=solid), local, solid, own)
    from ...fem.assembly import nodal_average
    from ...fem.elasticity import element_strains, local_dof_points
    dofs = physics.system.dofs
    strains = element_strains(dofs, displacement, local_dof_points(physics.order),
                              axisymmetric=physics.system.axisymmetric)[1]
    values = physics._point_outputs(dofs.elements, strains, False)
    local = np.stack([values[name] for name in stress_components(2)], axis=-1)
    return _with_own(nodal_average(dofs, local), local, dofs.elements, own)


def _with_own(nodal, local, elements, own) -> np.ndarray:
    if not own.size:
        return nodal
    rows = local[np.searchsorted(elements, own)]
    return np.concatenate([nodal, rows.reshape(-1, rows.shape[-1])])


def superposition_refusal(physics) -> str:
    """Why the real modes of the solid carry no superposition ('' when they do)."""
    if physics.piezoelectric:
        return 'a piezoelectric solid'
    if any(physics.periodic):
        return 'periodic axes'
    if physics.pml_faces:
        return 'an elastic PML'
    if getattr(getattr(physics, 'system', None), 'connectors', ()):
        return 'a rigid connector'
    if getattr(physics, 'azimuthal_order', 0):
        return f'azimuthal order {physics.azimuthal_order}'
    if getattr(physics, 'guided', False):
        return 'guided modes (axial_wavenumber)'
    if getattr(physics, 'out_of_plane', '') == 'generalized_plane_strain':
        return 'out_of_plane generalized_plane_strain'
    return ''


class ModalBasis:
    """The modes of the solid's last eigenfrequency solve: omega (m,) [rad/s], modal masses (m,) (planar: per m of
    depth unless the solid has a thickness; axisymmetric: whole rings) and products with the consistent mass."""

    def __init__(self, physics, label):
        solve = physics.eigen_solve
        if solve is None or physics.modal_mass is None or not solve.resonances:
            raise ResultNotSolved(f'{label}: needs the vibration modes of an eigenfrequency study')
        refused = superposition_refusal(physics)
        if refused:
            raise ValueError(f'{label}: not available with {refused}')
        if any(np.iscomplexobj(mode.displacement) for mode in solve.resonances):
            raise ValueError(f'{label}: the modes are damped (complex); remove mechanical_loss_factor and set the '
                             'damping ratio of this feature instead')
        if physics.system.n_rigid_motions:
            raise ValueError(f'{label}: the solid has {physics.system.n_rigid_motions} free rigid motion(s), which are '
                             'not among the modes: add supports (they are what moves with the base)')
        self.layout = SolidLayout(physics)
        self.dimensions = self.layout.dimensions
        self.depth, self.per_depth = physics._duffing_depth()
        self._mass = physics.modal_mass
        self.modes = [np.asarray(mode.displacement, dtype=np.float64).reshape(-1) for mode in solve.resonances]
        self.omega = np.array([mode.omega for mode in solve.resonances], dtype=np.float64)
        if not np.all(self.omega > 0.0):
            raise ValueError(f'{label}: a mode has frequency 0')
        self.masses = self.depth * np.array([mode @ (self._mass @ mode) for mode in self.modes])

    _outlines = None

    def outlines(self, physics) -> tuple:
        """(OutlineSides, elements int64 (k,) that keep their own stresses, node of every entry of combined_fields: the
        n nodes, then those of these elements), of the stiffness of the modes."""
        if self._outlines is None:
            sides, names = physics.modal_outlines()
            elements = sides.held({names})
            self._outlines = sides, elements, np.concatenate([np.arange(len(self.layout.points)),
                                                              self.layout.nodes_of(elements).ravel()])
        return self._outlines

    @property
    def frequencies(self) -> np.ndarray:
        return self.omega / (2.0 * math.pi)

    @property
    def mass_unit(self) -> str:
        return 'kg/m' if self.per_depth else 'kg'

    def participation(self, direction) -> tuple:
        """(participation factors (m,), effective masses (m,), total mass) of a base motion along the unit vector
        `direction` (d,)."""
        motion = np.tile(np.asarray(direction, dtype=np.float64), len(self.layout.points))
        inertia = self._mass @ motion
        coupling = self.depth * np.array([mode @ inertia for mode in self.modes])
        return coupling / self.masses, coupling ** 2 / self.masses, self.depth * float(motion @ inertia)

    def modal_loads(self, load) -> np.ndarray:
        """phi_i . load / m_i of a nodal load (n d,) per metre of depth."""
        return self.depth * np.array([mode @ load for mode in self.modes]) / self.masses

    def coriolis(self, numbers=None) -> tuple:
        """(axes, gamma (len(axes), k, k)) of the 0-based modes `numbers` (None: all): gamma[a, i, j] = int rho phi_i .
        (e_a x phi_j) dV, antisymmetric; a planar solid turns about z only."""
        numbers = range(len(self.modes)) if numbers is None else numbers
        axes = AXES if self.dimensions == 3 else ('z',)
        shapes = [self.modes[number].reshape(-1, self.dimensions) for number in numbers]
        gamma = np.zeros((len(axes), len(shapes), len(shapes)))
        for position, axis in enumerate(axes):
            for column, shape in enumerate(shapes[1:], start=1):
                turned = self.depth * (self._mass @ rotated(axis, shape).reshape(-1))
                for row in range(column):
                    value = shapes[row].reshape(-1) @ turned
                    gamma[position, row, column], gamma[position, column, row] = value, -value
        return axes, gamma

    def turned_mass(self, velocity) -> np.ndarray:
        """(m, m) int rho (W x phi_i) . (W x phi_j) dV of the angular velocity vector W (3,) [rad/s]."""
        turned = [cross(velocity, mode.reshape(-1, self.dimensions)).reshape(-1) for mode in self.modes]
        matrix = np.empty((len(turned), len(turned)))
        for column, right in enumerate(turned):
            inertia = self.depth * (self._mass @ right)
            for row in range(column + 1):
                matrix[row, column] = matrix[column, row] = turned[row] @ inertia
        return matrix

    def combined(self, amplitudes) -> np.ndarray:
        """(n, d) displacement sum_i amplitudes[i] phi_i."""
        total = np.zeros_like(self.modes[0])
        for amplitude, mode in zip(amplitudes, self.modes):
            if amplitude != 0.0:
                total += amplitude * mode
        return total.reshape(-1, self.dimensions)


def cross(vector, values) -> np.ndarray:
    """(n, d) components of vector (3,) x values (n, d); a planar problem keeps its in-plane part."""
    padded = np.zeros((len(values), 3))
    padded[:, :values.shape[1]] = values
    return np.cross(np.asarray(vector, dtype=np.float64), padded)[:, :values.shape[1]]


def rotated(axis, values) -> np.ndarray:
    return cross(np.eye(3)[AXES.index(axis)], values)


# ---- combination ----
def covariance_columns(covariance, omega) -> np.ndarray:
    """(m, k) L with L L^T = covariance (m, m), positive semidefinite up to round-off; factored after scaling with the
    frequencies, so that stiff modes of small amplitude and large stress keep their digits."""
    scaled = covariance * np.outer(omega, omega)
    values, vectors = np.linalg.eigh(0.5 * (scaled + scaled.T))
    kept = values > _ZERO_EIGENVALUE * max(float(values[-1]), 0.0)
    return vectors[:, kept] * np.sqrt(values[kept]) / omega[:, None]


def combined_fields(physics, basis, columns, absolute=False) -> dict:
    """{quantity_names: values over the solid's dofs, then at the nodes of the elements at outlines (basis.outlines)} of
    the amplitudes columns (m, k): the root of the sum of squares over k, or with absolute the sum of the absolute
    values (von Mises and |u|: an upper bound)."""
    dimensions = basis.dimensions
    names = quantity_names(dimensions)
    _, own, nodes = basis.outlines(physics)
    sums = {name: np.zeros(len(nodes)) for name in names}
    for amplitudes in columns.T:
        displacement = basis.combined(amplitudes)
        stresses = nodal_stresses(physics, displacement, own).T
        displacement = displacement[nodes]
        parts = {**{f'u_{axis}': displacement[:, index] for index, axis in enumerate(AXES[:dimensions])},
                 'u_abs': np.sqrt(np.sum(displacement ** 2, axis=1)),
                 **dict(zip(stress_components(dimensions), stresses)),
                 'von_mises': equivalent_stress('von_mises', list(stresses))}
        for name in names:
            sums[name] += np.abs(parts[name]) if absolute else parts[name] ** 2
    return sums if absolute else {name: np.sqrt(values) for name, values in sums.items()}


# ---- shared by the two features ----
class ModalResult:
    """Base of a feature that combines the modes: `evaluate(physics, basis)` of the subclass gives its state, kept
    until the solid solves its modes again. direction: unit base motion (d,), None for another excitation; points:
    [(x, y[, z])] [m] the table reports."""
    prefix = ''

    def __init__(self, name, direction, damping_ratio, points=()):
        self.name = name
        if direction is not None:
            direction = np.asarray(direction, dtype=np.float64)
            length = float(np.linalg.norm(direction))
            if not (math.isfinite(length) and length > 0.0):
                raise ValueError(f'{self.label}: the direction of the base motion is zero')
            direction = direction / length
        if not 0.0 < damping_ratio < 1.0:
            raise ValueError(f'{self.label}: damping_ratio must lie between 0 and 1, got {damping_ratio!r}')
        self.direction, self.damping_ratio = direction, float(damping_ratio)
        self.points = [tuple(float(value) for value in point) for point in points]
        self._solve, self._basis, self._state = None, None, None

    @property
    def label(self) -> str:
        return f"{self.prefix} response '{self.name}'"

    def current(self, physics) -> tuple:
        """(ModalBasis, state) of the solid's last modes."""
        solve = physics.eigen_solve
        if solve is None or self._solve is None or self._solve() is not solve:
            self._solve = self._basis = self._state = None   # frees the fields of the old modes first
            if physics.geometric_nonlinearity:   # the stress of a mode would need the strains about the bent state
                raise ValueError(f'{self.label}: not available with geometric_nonlinearity (stress_stiffening keeps '
                                 'the effect of a static load on the modes)')
            basis = ModalBasis(physics, self.label)
            state = self.evaluate(physics, basis)
            self._solve, self._basis, self._state = weakref.ref(solve), basis, state
        return self._basis, self._state

    def evaluate(self, physics, basis):
        raise NotImplementedError

    def nodal(self, physics, basis, state) -> dict:
        """{quantity: values as combined_fields gives them}, computed on the first request."""
        raise NotImplementedError

    def extended(self, physics, name) -> tuple:
        """(ModalBasis, values of a MODAL_FIELDS name as combined_fields gives them)."""
        basis, state = self.current(physics)
        return basis, self.nodal(physics, basis, state)[name[len(self.prefix) + 1:]]

    def field(self, physics, name) -> np.ndarray:
        basis, values = self.extended(physics, name)
        return basis.layout.to_full(values[:len(basis.layout.points)])

    def places(self, physics, basis, fields) -> list:
        """[(location text, dof, entries of `fields` (int64) whose mean is the value there)]: the points, then where the
        displacement and the von Mises stress are largest. A point on an outline between bodies: the side with the
        larger von Mises stress (one warning)."""
        nodes = basis.outlines(physics)[2]
        found = []
        for number, point in enumerate(self.points, start=1):
            dof = basis.layout.nearest(point)
            found.append((f'point {number}', dof, self._point_entries(physics, basis, fields, number, dof)))
        for text, name in (('largest displacement', 'u_abs'), ('largest von Mises stress', 'von_mises')):
            entry = int(np.argmax(fields[name]))
            found.append((text, int(nodes[entry]), np.array([entry])))
        return found

    def _point_entries(self, physics, basis, fields, number, dof) -> np.ndarray:
        sides, own, nodes = basis.outlines(physics)
        elements = basis.layout.elements_at(dof) if own.size else own
        around = sides.joined(physics.modal_outlines()[1], elements) if elements.size else []
        if len(around) < 2:
            return np.array([dof])
        n_points, mises = len(basis.layout.points), fields['von_mises']
        at_dof = nodes[n_points:].reshape(len(own), -1) == dof
        entries = [n_points + np.flatnonzero(at_dof & np.isin(own, elements[side])[:, None]) for side in around]
        means = [float(mises[side].mean()) for side in entries]
        largest = side_value(model_check_of(physics.domain), means, f'{self.label}: point {number} (von Mises stress)',
                             (self.label, number))
        return np.array([dof]) if largest is None else entries[means.index(largest)]


def mass_warnings(basis, direction) -> tuple:
    """(share of the mass the modes carry along direction, warnings)."""
    _, effective, total = basis.participation(direction)
    fraction = float(effective.sum() / total)
    if fraction >= LOW_MASS_FRACTION:
        return fraction, []
    return fraction, [f'the {len(basis.modes)} modes used carry {100.0 * fraction:.3g} % of the mass along the base '
                      f'motion (aim at {100.0 * LOW_MASS_FRACTION:g} % or more): stresses near the supports and '
                      'reaction forces are too low; solve more modes from the lowest one on']


def position_columns(dimensions) -> tuple:
    return AXES[:dimensions], ['m'] * dimensions
