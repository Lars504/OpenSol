"""Craig-Bampton reduction of a FEM solid (triangles, tetrahedra): its stiffness and mass on the rigid motions of a few
interface faces plus the lowest vibration modes with these faces held, small dense matrices for a system model.
CraigBamptonModel holds them, CraigBamptonFeature is the runtime of the feature component_reduction. Host numpy."""
# Partition of the free dofs: b the nodes of the interfaces, i the rest. Each interface moves as a rigid body,
# u_b = R z (3D: x, y, z and rotations about its centre; plane: x, y and the rotation about z; axisymmetric: along the
# axis), which makes the real part too stiff near a soft interface: it is right for faces bolted or glued to something
# much stiffer. Basis
#     constraint modes        Psi = [R; -K_ii^-1 K_ib R]      static shape per unit motion of one interface dof
#     fixed-interface modes   Phi: K_ii Phi = w^2 M_ii Phi    scaled to modal mass 1
#     u = Psi z + Phi p,  K_r = diag(Psi^T K Psi, w^2),  M_r = [[Psi^T M Psi, Psi^T M Phi], [., 1]]
# K_ib . Phi vanishes in K_r because the constraint modes are static. The stiffness between the interfaces is exact (for
# rigid ones); frequencies converge from above with the number of modes. Both use one factorisation: the shift at 0 of
# the fixed-interface eigen solve is K_ii.
import json
import math
import weakref
from dataclasses import dataclass, field

import numpy as np

from ...core.solver_base import ResultNotSolved
from .modal_superposition import AXES, SolidLayout, superposition_refusal

TABLE_COLUMNS = ('resonance_number', 'frequency', 'reduced_frequency', 'relative_difference', 'shape_match')
FREQUENCY_MARGIN = 1.5     # rule of thumb: fixed-interface modes up to this times the highest frequency of interest
_RESIDUAL = 1e-6           # of the static solves on the eigen solver's factor
_FLAT = 1e-9               # squared relative extent below which nodes lie on one point or line
_PAIR = 1e-3               # relative frequency distance of modes compared together
_EXTENSION = '.json'


def rigid_motions(points, centre, axisymmetric=False) -> tuple:
    """(names, (n d, r) displacements of unit translations [m] and rotations [rad] about `centre`) of points (n, d)."""
    n, d = points.shape
    if axisymmetric:
        motion = np.zeros((n, 2, 1))
        motion[:, 1, 0] = 1.0
        return ('y',), motion.reshape(2 * n, 1)
    offset = points - centre
    translations = np.broadcast_to(np.eye(d), (n, d, d))
    if d == 2:
        turns = np.stack([-offset[:, 1], offset[:, 0]], axis=1)[:, :, None]
        names = ('x', 'y', 'rz')
    else:
        turns = np.stack([np.cross(axis, offset) for axis in np.eye(3)], axis=2)
        names = ('x', 'y', 'z', 'rx', 'ry', 'rz')
    return names, np.concatenate([translations, turns], axis=2).reshape(n * d, len(names))


@dataclass(eq=False)
class CraigBamptonModel:
    """Reduced matrices over `dofs`: the interface motions (<interface>_x .. [m], _rz .. [rad]), then mode_1 .. (their
    amplitude times sqrt(kg)). Whole body, or per metre of depth. load: the solid's loads on these dofs (None without
    any); outputs [(name, axis, node position)] with recovery (o, n): displacement = recovery . dofs."""
    dofs: list
    n_interface: int
    stiffness: np.ndarray
    mass: np.ndarray
    fixed_frequencies: np.ndarray
    interfaces: list                  # [{'name', 'centre', 'nodes'}]
    outputs: list
    recovery: np.ndarray
    load: np.ndarray = None
    per_depth: bool = False
    basis: np.ndarray = field(default=None, repr=False)   # (n d, n) nodal displacement per dof

    def modes(self) -> tuple:
        """(frequencies [Hz], shapes (n, n) as columns, reduced mass 1) with every interface free."""
        from scipy.linalg import eigh
        squares, shapes = eigh(self.stiffness, self.mass)
        return np.sqrt(np.maximum(squares, 0.0)) / (2.0 * math.pi), shapes

    def text(self) -> str:
        """The model as JSON, SI units."""
        data = {'model': 'Craig-Bampton', 'units': 'SI' + (', per metre of depth' if self.per_depth else ''),
                'interfaces': self.interfaces, 'dofs': self.dofs, 'interface_dofs': self.n_interface,
                'fixed_interface_frequencies': self.fixed_frequencies.tolist(), 'stiffness': self.stiffness.tolist(),
                'mass': self.mass.tolist(), 'load': None if self.load is None else self.load.tolist(),
                'outputs': [{'name': name, 'axis': axis, 'position': list(position)}
                            for name, axis, position in self.outputs], 'recovery': self.recovery.tolist()}
        return json.dumps(data, indent=1, allow_nan=False) + '\n'


def _refuse(physics, label) -> None:
    refused = superposition_refusal(physics)
    if not refused and getattr(physics, 'formulation', '') == 'mixed':
        refused = 'the mixed formulation'
    if not refused and physics.electrostatic_bias is not None:
        refused = 'an electrostatic_transducer'
    if refused:
        raise ValueError(f'{label}: not available with {refused}')


def _interface_nodes(physics, facets, layout) -> np.ndarray:
    """Scalar dofs of the solid (its displacement vector) on mesh edges / faces."""
    system = physics.system
    if layout.dimensions == 3:
        nodes = np.asarray(system.dofs_of_faces(facets), dtype=np.int64)
        return nodes[layout.active[nodes]]
    ids, own = np.asarray(system.global_ids_of_edges(facets)), system.dofs.global_ids
    return np.flatnonzero(np.isin(own, ids))


def reduce_component(physics, label, interfaces, n_modes, points=()) -> CraigBamptonModel:
    """CraigBamptonModel of the solid at its last eigenfrequency solve; interfaces: [(name, mesh facets)]."""
    from .modal import ModalPencil
    solve = physics.eigen_solve
    if solve is None or physics.modal_mass is None or not solve.resonances:
        raise ResultNotSolved(f'{label}: needs an eigenfrequency study')
    _refuse(physics, label)
    if any(np.iscomplexobj(mode.displacement) for mode in solve.resonances):
        raise ValueError(f'{label}: the solid has a mechanical_loss_factor, which the reduced matrices would lose; '
                         'remove it and put the damping into the system model')
    layout, d = SolidLayout(physics), 3 if physics.domain.mesh.points.shape[1] == 3 else 2
    axisymmetric = bool(getattr(physics, '_axisymmetric', False))
    stiffness, mass = physics._pencil_stiffness(with_loads=True).tocsr(), physics.modal_mass
    free = np.array(physics.system.free, dtype=bool)
    size = free.size
    owner, names, motions, records = np.zeros(len(layout.points), dtype=bool), [], [], []
    for name, facets in interfaces:
        nodes = _interface_nodes(physics, facets, layout)
        if not nodes.size:
            raise ValueError(f"{label}: interface '{name}' has no node on the solid")
        if owner[nodes].any():
            raise ValueError(f"{label}: interface '{name}' shares nodes with another interface: a node can follow one "
                             'rigid face only (leave a gap or select one outline that covers both)')
        rows = (d * nodes[:, None] + np.arange(d)).ravel()
        if not free[rows].all():
            raise ValueError(f"{label}: interface '{name}' touches nodes that a support or symmetry plane holds: an "
                             'interface must be free to move as a whole (what attaches there is the system model)')
        owner[nodes] = True
        points_ = layout.points[nodes]
        centre = 0.5 * (points_.min(axis=0) + points_.max(axis=0))
        extents = np.linalg.eigvalsh((points_ - centre).T @ (points_ - centre))
        if not axisymmetric and not (extents[-1] > 0.0 and extents[1 - d] > _FLAT * extents[-1]):
            raise ValueError(f"{label}: the nodes of interface '{name}' lie on one {'line' if d == 3 else 'point'}: "
                             'its rotation is not defined')
        axes, motion = rigid_motions(points_, centre, axisymmetric)
        full = np.zeros((size, len(axes)))
        full[rows] = motion
        motions.append(full)
        names += [f'{name}_{axis}' for axis in axes]
        records.append({'name': name, 'centre': [float(value) for value in centre], 'nodes': int(nodes.size)})
    constraint = np.hstack(motions)
    interior = free & ~np.repeat(owner, d)
    if not interior.any():
        raise ValueError(f'{label}: every free node lies on an interface')

    physics.system.expect_order(physics.eigen_solver, free=interior)
    pencil = ModalPencil(stiffness, mass, interior, d, physics.eigen_solver)
    try:
        found = pencil.solve_at(0.0, n_modes)
        if len(found.resonances) < n_modes:
            raise ValueError(f'{label}: only {len(found.resonances)} of {n_modes} fixed-interface modes found: refine '
                             'the mesh or ask for fewer')
        rhs = -(stiffness @ constraint)[pencil.free_dofs]
        for column in range(constraint.shape[1]):
            shape = pencil.factor.solve_host(rhs[:, column])
            error = np.linalg.norm(pencil.stiffness @ shape - rhs[:, column])
            if not error <= _RESIDUAL * np.linalg.norm(rhs[:, column]):
                raise ValueError(f'{label}: the static shape of {names[column]} is solved to a relative residual of '
                                 f'{error / np.linalg.norm(rhs[:, column]):.3g} only: use a double precision eigen '
                                 'factorization')
            constraint[pencil.free_dofs, column] = shape
    finally:
        pencil.release()

    depth, per_depth = physics._duffing_depth()
    resonances = sorted(found.resonances, key=lambda mode: mode.omega)
    omega = np.array([mode.omega for mode in resonances])
    fixed = np.array([np.asarray(mode.displacement, dtype=np.float64).reshape(-1) for mode in resonances]).T
    fixed = fixed / np.sqrt(depth * np.einsum('ij,ij->j', fixed, mass @ fixed))
    basis = np.hstack([constraint, fixed])
    count = constraint.shape[1]
    reduced_mass = depth * (basis.T @ (mass @ basis))
    reduced = np.diag(np.concatenate([np.zeros(count), omega ** 2]))
    reduced[:count, :count] = depth * (constraint.T @ (stiffness @ constraint))
    load = None
    # a prestressed solid or one with process steps: its loads made the static state behind K
    if not physics.prestressed and getattr(physics, 'process_steps', None) is None:
        nodal = physics._external_load()
        load = depth * (basis.T @ nodal) if np.any(nodal) else None
    nodes = [layout.nearest(point) for point in points]
    outputs = [(f'u{number}_{axis}', axis, tuple(float(value) for value in layout.points[node]))
               for number, node in enumerate(nodes, start=1) for axis in AXES[:d]]
    rows = np.array([d * node + axis for node in nodes for axis in range(d)], dtype=np.int64)
    return CraigBamptonModel(
        dofs=names + [f'mode_{number}' for number in range(1, len(omega) + 1)], n_interface=count,
        stiffness=0.5 * (reduced + reduced.T), mass=0.5 * (reduced_mass + reduced_mass.T),
        fixed_frequencies=omega / (2.0 * math.pi), interfaces=records, outputs=outputs, recovery=basis[rows],
        load=load, per_depth=per_depth, basis=basis)


class CraigBamptonFeature:
    """Runtime of the feature component_reduction: the CraigBamptonModel (kept until the solid solves its modes again)
    and its comparison with the modes of the whole FEM model."""

    def __init__(self, name, interfaces, n_modes, points=()):
        self.name, self.interfaces, self.n_modes, self.points = name, list(interfaces), int(n_modes), list(points)
        self._solve = self._model = self._result = None

    @property
    def label(self) -> str:
        return f"component_reduction '{self.name}'"

    def model(self, physics) -> CraigBamptonModel:
        solve = physics.eigen_solve
        if solve is None or self._solve is None or self._solve() is not solve:
            self._solve = self._model = self._result = None
            model = reduce_component(physics, self.label, self.interfaces, self.n_modes, self.points)
            self._solve, self._model = weakref.ref(solve), model
        return self._model

    def result(self, physics) -> dict:
        model = self.model(physics)
        if self._result is None:
            self._result = self._compared(physics, model)
        return self._result

    def _compared(self, physics, model) -> dict:
        """Per mode of the study the reduced mode of the closest shape: shape_match = (psi . M phi)^2 / (its norms),
        summed over the reduced modes of the same frequency (_PAIR: equal bending modes mix freely)."""
        depth, _ = physics._duffing_depth()
        frequencies, shapes = model.modes()
        rows, notes = [], []
        for number, mode in enumerate(physics.eigen_solve.resonances, start=1):
            shape = np.asarray(mode.displacement, dtype=np.float64).reshape(-1)
            inertia = depth * (physics.modal_mass @ shape)
            match = (shapes.T @ (model.basis.T @ inertia)) ** 2 / float(shape @ inertia)
            best = int(np.argmax(match))
            same = np.abs(frequencies - frequencies[best]) <= _PAIR * frequencies[best]
            frequency = float(mode.omega) / (2.0 * math.pi)
            rows.append([number, frequency, float(frequencies[best]), float(frequencies[best]) / frequency - 1.0,
                         float(match[same].sum())])
        highest = max(row[1] for row in rows)
        if highest * FREQUENCY_MARGIN > model.fixed_frequencies[-1]:
            notes.append(f'the fixed-interface modes reach {model.fixed_frequencies[-1]:.4g} Hz, less than '
                         f'{FREQUENCY_MARGIN:g} x the highest mode compared ({highest:.4g} Hz): raise n_modes')
        return {'kind': 'table', 'columns': list(TABLE_COLUMNS), 'units': ['1', 'Hz', 'Hz', '1', '1'], 'rows': rows,
                'dofs': list(model.dofs), 'fixed_interface_frequencies': model.fixed_frequencies.tolist(),
                'warnings': notes, 'export_file': self.name + _EXTENSION, 'export_text': model.text()}
