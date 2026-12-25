"""Rigid connectors of the linear FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra): nodes
that move as one rigid body u(x) = t + theta x (x - x_ref) with a reference point, eliminated exactly: x = P x_r, where
the connector's nodes leave the free set and the components of (t, theta) that are not prescribed become columns of P
(system_fem / system_fem3d `prolongation`: static P^T K P, modal pencil and harmonic system alike). Forces and moments,
point mass and inertia, reactions and motions about the reference point. numpy at module level, scipy in functions."""
import math

import numpy as np

from ...core.solver_base import ResultNotSolved
from .craig_bampton import rigid_motions

_AXES = 'xyz'
_FLAT = 1e-10                     # smallest / largest second moment of nodes that count as lying on one line (point)
_KIND = 'rigid connector'


def motion_names(dimensions) -> tuple:
    """Displacement [m] and rotation [rad] components of a connector, in the order of its unknowns."""
    turns = _AXES if dimensions == 3 else 'z'
    return tuple(f'u_{axis}' for axis in _AXES[:dimensions]) + tuple(f'rotation_{axis}' for axis in turns)


def load_names(dimensions) -> tuple:
    """Force and moment components conjugate to motion_names."""
    turns = _AXES if dimensions == 3 else 'z'
    return tuple(f'force_{axis}' for axis in _AXES[:dimensions]) + tuple(f'moment_{axis}' for axis in turns)


class RigidConnector:
    """Nodes (global scalar dof ids of the solid's map; those off the solid are dropped) that move as one rigid body.
    reference (d,), None = the centre of the box around the nodes; prescribed {motion name: value} (missing or
    None = free); load {load name: value} about the reference point; mass, centre_of_mass (d,) (None: the reference
    point) and inertia (3,) / (1,) about the axes through the centre of mass. depth: loads and masses are of a body of
    this thickness, the system's of 1 m (planar)."""

    def __init__(self, name, nodes, dimensions, reference=None, prescribed=None, load=None, mass=0.0,
                 centre_of_mass=None, inertia=None, depth=1.0):
        d = self.dimensions = int(dimensions)
        self.name = name
        self.nodes = np.unique(np.asarray(nodes, dtype=np.int64))
        self.names, self.load_names = motion_names(d), load_names(d)
        self.depth = float(depth)

        def vector(values, names, missing):
            values = dict(values or {})
            unknown = sorted(set(values) - set(names))
            if unknown:
                raise ValueError(f"{self.label}: unknown component(s) {', '.join(unknown)}")
            return np.array([missing if values.get(key) is None else float(values[key]) for key in names])
        self.prescribed = vector(prescribed, self.names, math.nan)
        self.load = vector(load, self.load_names, 0.0)
        self._reference = self._point(reference)
        self._centre_of_mass = self._point(centre_of_mass)
        self.mass = float(mass)
        self.inertia = np.zeros(len(self.names) - d) if inertia is None else np.array(inertia, dtype=np.float64)
        if self.inertia.shape != (len(self.names) - d,):
            raise ValueError(f'{self.label}: {len(self.names) - d} moment(s) of inertia, got {self.inertia.size}')
        if not (np.isfinite(self.load).all() and math.isfinite(self.mass) and self.mass >= 0.0
                and np.isfinite(self.inertia).all() and (self.inertia >= 0.0).all()
                and not np.isinf(self.prescribed).any()):
            raise ValueError(f'{self.label}: motions, loads, mass (>= 0) and inertia (>= 0) must be finite')
        blocked = [name for name, value, force in zip(self.load_names, self.prescribed, self.load)
                   if force and not math.isnan(value)]
        if blocked:
            raise ValueError(f"{self.label}: {', '.join(blocked)} acts on a prescribed component: it would go straight "
                             'into the reaction')
        self.reference = self.rows = self.basis = self.scale = None   # attach
        self._gram = self._mass_block = None
        self.clear()

    def _point(self, point) -> np.ndarray:
        values = (None,) * self.dimensions if point is None else tuple(point)
        if len(values) != self.dimensions:
            raise ValueError(f'{self.label}: a point needs {self.dimensions} coordinates')
        return np.array([math.nan if value is None else float(value) for value in values])

    @property
    def label(self) -> str:
        return f"{_KIND} '{self.name}'"

    @property
    def free(self) -> np.ndarray:
        """Bool per motion component: solved, not prescribed."""
        return np.isnan(self.prescribed)

    @property
    def has_mass(self) -> bool:
        return bool(self.mass or self.inertia.any())

    # ---- placement on an assembly ----
    def attach(self, numbers, points, held, label) -> np.ndarray:
        """Place the connector on a dof map: numbers (n_ids,) the map row of each global id (-1: off the solid), points
        and held (bool) per map row; returns its map rows. basis (n d, r) = nodal displacement per scaled unknown y
        (motion z = scale y: rotations scaled by the rms distance to the reference point, for the conditioning)."""
        d = self.dimensions
        nodes = numbers[self.nodes]
        nodes = nodes[nodes >= 0]
        if not nodes.size:
            raise ValueError(f'{label}: {self.label} has no node on the solid')
        if held[nodes].any():
            raise ValueError(f'{label}: {self.label} contains nodes that a support, symmetry plane or prescribed '
                             'displacement holds: prescribe the motion of the connector instead, or select faces that '
                             'do not touch the held ones')
        at = points[nodes]
        spread = at - at.mean(axis=0)
        moments = np.linalg.eigvalsh(spread.T @ spread)
        if not (moments[-1] > 0.0 and moments[1 - d] > _FLAT * moments[-1]):
            raise ValueError(f"{label}: the nodes of {self.label} lie on one {'line' if d == 3 else 'point'}: its "
                             'rotation is not defined')
        centre = 0.5 * (at.min(axis=0) + at.max(axis=0))
        self.reference = np.where(np.isnan(self._reference), centre, self._reference)
        radius = math.sqrt(float(np.mean(np.sum((at - self.reference) ** 2, axis=1))))
        self.scale = np.ones(len(self.names))
        self.scale[d:] = 1.0 / radius
        self.basis = rigid_motions(at, self.reference)[1] * self.scale
        self.rows = (d * nodes[:, None] + np.arange(d)).ravel()
        self._gram = self.basis.T @ self.basis
        self._mass_block = None
        return nodes

    def joined_dofs(self) -> tuple:
        """Pairs of map rows of the nodes it joins (regions of the rigid-motion check)."""
        nodes = self.rows[::self.dimensions] // self.dimensions
        return np.broadcast_to(nodes[:1], nodes.shape), nodes

    @property
    def anchor(self) -> int:
        """Map row of one of its nodes (names its region)."""
        return int(self.rows[0]) // self.dimensions

    def guide_rows(self, centre, scale) -> np.ndarray:
        """(k, r) rows of the prescribed components on a rigid motion (t, omega scale) about `centre` of the region: a
        translation e_a . (t + omega x (x_ref - c)), a rotation omega_a."""
        rows = np.zeros((len(self.names), len(self.names)))
        rows[:self.dimensions] = rigid_motions(((self.reference - centre) / scale)[None, :],
                                               np.zeros(self.dimensions))[1]
        rows[self.dimensions:, self.dimensions:] = np.eye(len(self.names) - self.dimensions)
        return rows[~self.free]

    # ---- motions, loads, mass ----
    def add_prescribed(self, vector) -> None:
        """Write the displacement of the prescribed components (free ones 0) on its rows of a flat (c n,) vector."""
        motion = np.where(self.free, 0.0, self.prescribed)
        vector[self.rows] = self.basis @ (motion / self.scale)

    def add_load(self, load) -> None:
        """load += nodal forces with the resultant force and moment about the reference point exactly (the least-norm
        ones; on a rigid motion only the resultant works)."""
        if self.load.any():
            load[self.rows] += self.basis @ np.linalg.solve(self._gram, self.scale * self.load / self.depth)

    def motion(self, vector) -> np.ndarray:
        """(r,) displacement and rotations of the reference point from a flat displacement (real or complex)."""
        return self.scale * np.linalg.solve(self._gram, self.basis.T @ vector[self.rows])

    def resultant(self, residual) -> np.ndarray:
        """(r,) force and moment about the reference point of nodal forces (flat K u - f): what holds the prescribed
        components (round-off for the free ones)."""
        return self.depth * (self.basis.T @ residual[self.rows]) / self.scale

    def mass_matrix(self, size):
        """CSR (size, size) mass on r of its displacement dofs (pivoted QR picks them) that gives every rigid motion of
        the connector the kinetic energy of the body: R^T M R = m T^T T + diag(0, I), T the motion of the centre of
        mass."""
        import scipy.linalg
        import scipy.sparse
        if self._mass_block is None:
            r, d = len(self.names), self.dimensions
            centre = np.where(np.isnan(self._centre_of_mass), self.reference, self._centre_of_mass)
            motion = rigid_motions(centre[None, :], self.reference)[1]
            body = self.mass * motion.T @ motion
            body[np.arange(d, r), np.arange(d, r)] += self.inertia
            body *= np.outer(self.scale, self.scale) / self.depth
            chosen = scipy.linalg.qr(self.basis.T, mode='r', pivoting=True)[1][:r]
            inverse = np.linalg.inv(self.basis[chosen])
            block = inverse.T @ body @ inverse
            self._mass_block = self.rows[chosen], 0.5 * (block + block.T)
        rows, block = self._mass_block
        return scipy.sparse.csr_matrix((block.ravel(), (np.repeat(rows, rows.size), np.tile(rows, rows.size))),
                                       shape=(size, size))

    # ---- records and results ----
    def clear(self) -> None:
        self.frequencies, self.motions, self.reactions = [], [], []

    def record(self, frequency, displacement, residual) -> None:
        self.frequencies.append(float(frequency))
        self.motions.append(self.motion(displacement))
        self.reactions.append(self.resultant(residual))

    def result(self, solver, units) -> dict:
        """'table' of the shown state (units: force, moment): static one row per component, a mode without loads, a
        frequency response one row per frequency."""
        if solver._shows_harmonic:
            return self._harmonic_table(solver, units)
        system = solver.system
        if self.basis is None or (system.load is None and not solver._shows_mode):
            raise ResultNotSolved(f'{solver._label()}: {self.label} needs a solve first')
        motion = self.motion(system.unknown.reshape(-1))
        if solver._shows_mode:
            reaction = np.full(motion.size, math.nan)
        else:
            residual = (system._static_matrix() @ system.unknown.reshape(-1) - system.load
                        if system.residual is None else system.residual)
            reaction = self.resultant(residual)
        load_units = self._load_units(units)
        rows = [[name, 'free' if free else 'prescribed', float(value), 'm' if name.startswith('u_') else 'rad',
                 float(applied), float(held), unit]
                for name, free, value, applied, held, unit in zip(self.names, self.free, motion, self.load, reaction,
                                                                  load_units)]
        extras = {f'connector_{name}': float(value) for name, value in zip(self.names, motion)}
        if not solver._shows_mode:
            extras.update({f'reaction_{name}': float(value) for name, value in zip(self.load_names, reaction)})
        return {'kind': 'table', 'columns': ['component', 'condition', 'motion', 'motion_unit', 'applied_load',
                                             'reaction', 'load_unit'],
                'units': [''] * 7, 'rows': rows, 'reference_point': self.reference.tolist(),
                'nodes': int(self.rows.size // self.dimensions), **extras}

    def _load_units(self, units) -> list:
        return [units[0]] * self.dimensions + [units[1]] * (len(self.names) - self.dimensions)

    def _harmonic_table(self, solver, units) -> dict:
        if not self.frequencies:
            raise ResultNotSolved(f'{solver._label()}: {self.label}: no frequency solved yet')
        held = np.flatnonzero(~self.free)
        names = [*self.names, *(f'reaction_{self.load_names[index]}' for index in held)]
        load_units = self._load_units(units)
        column_units = ['m' if name.startswith('u_') else 'rad' for name in self.names]
        column_units += [load_units[index] for index in held]
        values = np.hstack([np.array(self.motions), np.array(self.reactions)[:, held]])
        rows = [[frequency] + [float(part) for value in line for part in (value.real, value.imag)]
                for frequency, line in zip(self.frequencies, values.tolist())]
        return {'kind': 'table', 'columns': ['frequency'] + [f'{name}_{part}' for name in names
                                                             for part in ('re', 'im')],
                'units': ['Hz'] + [unit for unit in column_units for _ in range(2)], 'rows': rows,
                'frequency': list(self.frequencies), 'reference_point': self.reference.tolist()}


# ---- on a system (system_fem.ElasticFEMSystem, system_fem3d.ElasticFEMSystem3D) ----
def attach_connectors(connectors, numbers, points, held, label) -> None:
    """Place every connector on the dof map of an assembly (RigidConnector.attach); ValueError for a node that two of
    them share."""
    owner = np.full(len(points), -1, dtype=np.int64)
    for index, connector in enumerate(connectors):
        nodes = connector.attach(numbers, points, held, label)
        other = owner[nodes].max()
        if other >= 0:
            raise ValueError(f"{label}: {connector.label} shares nodes with '{connectors[other].name}': a node can "
                             'follow one rigid body only (leave a gap or select both in one connector)')
        owner[nodes] = index


def connector_prolongation(connectors, free) -> tuple:
    """(free without the connector nodes, CSR P (n, n_free + unknowns)): x = P x_r + the prescribed motions."""
    from scipy.sparse import csr_matrix
    free = np.array(free, dtype=bool)
    for connector in connectors:
        free[connector.rows] = False
    kept = np.flatnonzero(free)
    rows, columns, values, count = [kept], [np.arange(kept.size)], [np.ones(kept.size)], int(kept.size)
    for connector in connectors:
        basis = connector.basis[:, connector.free]
        row, column = np.nonzero(basis)
        rows.append(connector.rows[row])
        columns.append(count + column)
        values.append(basis[row, column])
        count += basis.shape[1]
    prolongation = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                              shape=(free.size, count))
    return free, prolongation


def with_connector_masses(mass, connectors):
    """The mass matrix plus the masses the connectors carry (the pattern grows by r x r entries each)."""
    from ...fem.assembly import pattern_sum
    added = [connector.mass_matrix(mass.shape[0]) for connector in connectors if connector.has_mass]
    return pattern_sum([mass.tocsr(), *added]) if added else mass


def planar_guided_rank(points, held_x, held_y, springs, connectors, centre, scale, tolerance) -> int:
    """Rank of the planar rigid motions (1, 0), (0, 1), (-y, x) seen by the held dofs, the springs' (points, directions)
    and the prescribed components of the connectors."""
    where = np.concatenate([points[held_x], points[held_y], *(at for at, _ in springs)])
    along = np.concatenate([np.tile([1.0, 0.0], (held_x.size, 1)), np.tile([0.0, 1.0], (held_y.size, 1)),
                            *(direction for _, direction in springs)])
    arm = (where - centre) / scale
    rows = np.concatenate([np.column_stack([along, along[:, 1] * arm[:, 0] - along[:, 0] * arm[:, 1]]),
                           *(connector.guide_rows(centre, scale) for connector in connectors)])
    singular = np.linalg.svd(rows, compute_uv=False)
    return int(np.count_nonzero(singular > tolerance * singular[0])) if singular.size and singular[0] > 0.0 else 0


# ---- on a solver (solver_common.FEMSolidCommon) ----
def refused_by_solid(solver) -> list:
    """What this solid has that a rigid connector does not carry (the build backstop of the validation)."""
    system = solver.system
    named = (
        ('an axisymmetric geometry', getattr(solver, 'axisymmetric', False)),
        ('azimuthal_order > 0', getattr(solver, 'azimuthal_order', 0)),
        ('axial_wavenumber (guided modes)', getattr(solver, 'guided', False)),
        ('out_of_plane generalized_plane_strain', getattr(solver, 'out_of_plane', '') == 'generalized_plane_strain'),
        ('piezoelectric', getattr(solver, 'piezoelectric', False)),
        ('formulation mixed', solver.formulation == 'mixed'),
        ('geometric_nonlinearity', solver.geometric_nonlinearity), ('stress_stiffening', solver.stress_stiffening),
        ('time integration with inertia', solver.dynamic), ('periodic axes', any(solver.periodic)),
        ('an elastic PML', bool(solver.pml_faces)), ('an iterative linear solver', getattr(system, 'iterative', False)),
        ('interface layers or cracks', system.interface_split is not None or bool(solver.cracks)),
        ('an electrostatic_transducer', solver.electrostatic_bias is not None),
        ('process steps', solver.process_steps is not None), ('squeeze films', bool(solver.squeeze_films)),
        ('waveguide ports', bool(getattr(solver, 'boundary_terms', ()))),
        ('a coupling to sound or to a helium film', getattr(solver, 'harmonic_coupling', None) is not None
         or getattr(solver, 'transient_coupling', None) is not None))
    refused = [text for text, flag in named if flag]
    frame = solver.inertial_loads
    if frame is not None and 'centrifugal_load' in frame.loads and any(
            connector.has_mass for connector in system.connectors):
        refused.append('a centrifugal_load on the mass of a connector')
    return refused
