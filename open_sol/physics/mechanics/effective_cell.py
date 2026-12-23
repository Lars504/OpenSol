"""Effective (homogenised) elastic properties of a periodic cell of solid_mechanics_3d on tetrahedra: EffectiveCell, the
runtime of the feature effective_properties. Host numpy."""
# Cell of volume V (the whole box, voids included), periodic along every axis, or along two with open faces across the
# third. Unit mean strains e_I (Voigt xx, yy, zz, yz, xz, xy; engineering shear): u_I = e_I x + w_I, w_I periodic,
#     a(e_I x + w_I, v) = 0 for every periodic v   =>   K w_I = -f_I,  f_I = int B^T C e_I dV
#     C_IJ = <sigma_I(u_J)> = <C_IJ> + f_I . w_J / V                      (mean stress; reported, symmetrised)
#          = <C_IJ> + (f_I . w_J + w_I . f_J + w_I . K w_J) / V           (strain energy; the check)
# (Hill-Mandel: both agree for periodic w; e.g. Michel, Moulinec, Suquet, Comput. Methods Appl. Mech. Eng. 172 (1999)
# 109). <x> = (1 / V) int x dV; <C_IJ> = f_I . (e_J x) / V, exact on curved elements too.
# Open faces: uniform displacement: w = 0 there (stiff neighbours, stiffer than periodic). Uniform traction: G(w) = mean
# of w over the solid part of the upper face - over the lower one = 0, its multipliers F (3, a uniform traction on both)
# are eliminated with three more right-hand sides K Y = g: w += Y F, F = -(g . Y)^-1 g . w (soft neighbours). As G(w) =
# 0 the two formulas for C hold alike, and every variant lies between the Reuss and Voigt averages.
# Heating by 1 K with no mean strain needs no solve (Levin): the mean stress is -beta, beta_I = <beta_I> + f_th . w_I /
# V, f_th = int B^T C alpha dV, and alpha = C^-1 beta.
import json
import math

import numpy as np

from ...core.solver_base import ResultNotSolved
from ...fem.elasticity3d import assemble_body_load_3d, assemble_face_traction_3d, assemble_stress_load_3d
from .solver_common import host_array

COMPONENT_NAMES = ('xx', 'yy', 'zz', 'yz', 'xz', 'xy')
PERIODIC, UNIFORM_TRACTION, UNIFORM_DISPLACEMENT = 'periodic', 'uniform_traction', 'uniform_displacement'
OPEN_FACES = (UNIFORM_TRACTION, UNIFORM_DISPLACEMENT)
_AXES = 'xyz'
# nodal loads that cancel to this fraction of the largest one (a homogeneous cell) are round-off: w = 0, whose error in
# C is of its square
_BALANCED = 1e-8
_SINGULAR = 1e-9          # smallest / largest eigenvalue of C of a cell that does not hang together
_EXPORT_ZERO = 1e-9       # entries below this fraction of the largest are written as 0
_EXTENSION = '.json'


def unit_strain_displacements(points) -> np.ndarray:
    """(3 n, 6) nodal displacement e_I x of the unit Voigt strains at points (n, 3) (no rotation)."""
    n = len(points)
    fields = np.zeros((n, 3, 6))
    for column, (row, axis) in enumerate(((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))):
        fields[:, row, column] += 0.5 * points[:, axis]
        fields[:, axis, column] += 0.5 * points[:, row]
    return fields.reshape(3 * n, 6)


def engineering_constants(stiffness) -> dict:
    """Young's moduli, Poisson's ratios (nu_ab: contraction along b per stretch along a) and shear moduli of a (6, 6)
    stiffness, from its inverse."""
    compliance = np.linalg.inv(stiffness)
    constants = {f'youngs_modulus_{axis}': 1.0 / compliance[i, i] for i, axis in enumerate(_AXES)}
    constants.update({f'poisson_ratio_{_AXES[i]}{_AXES[j]}': -compliance[j, i] / compliance[i, i]
                      for i, j in ((0, 1), (0, 2), (1, 2))})
    constants.update({f'shear_modulus_{COMPONENT_NAMES[i]}': 1.0 / compliance[i, i] for i in (3, 4, 5)})
    return constants


def isotropy_residual(stiffness) -> float:
    """Distance of a (6, 6) stiffness to the nearest isotropic one, relative to its own size (norm of the fourth-order
    tensor): 0 = isotropic."""
    normal, coupling = np.trace(stiffness[:3, :3]), stiffness[0, 1] + stiffness[0, 2] + stiffness[1, 2]
    bulk = (normal + 2.0 * coupling) / 9.0
    shear = (normal - coupling + 3.0 * np.trace(stiffness[3:, 3:])) / 15.0
    isotropic = np.diag([2.0 * shear] * 3 + [shear] * 3)
    isotropic[:3, :3] += bulk - 2.0 * shear / 3.0
    weight = np.array([1.0] * 3 + [math.sqrt(2.0)] * 3)
    weights = np.outer(weight, weight)
    return float(np.linalg.norm((stiffness - isotropic) * weights) / np.linalg.norm(stiffness * weights))


class EffectiveCell:
    """Runtime of effective_properties on one SolidMechanicsFEMPhysics3D with two or three periodic axes: solve() runs
    the unit strains on the one factor of the periodic cell; open_faces: UNIFORM_TRACTION or UNIFORM_DISPLACEMENT on
    the faces across the axis that is not periodic; the solid then shows the unit strain `shown` times `amount`."""

    def __init__(self, solver, name, open_faces=UNIFORM_TRACTION, shown='xx', amount=1e-3):
        self.solver, self.name = solver, name
        if solver.effective_cell is not None:
            raise ValueError(f"{self.label}: the solid already has '{solver.effective_cell.name}' (one per solid)")
        if open_faces not in OPEN_FACES:
            raise ValueError(f"{self.label}: open_faces must be one of {', '.join(OPEN_FACES)}, got {open_faces!r}")
        axes = [axis for axis, flag in enumerate(solver.periodic) if not flag]
        if len(axes) > 1:
            raise ValueError(f'{self.label}: a cell is periodic along every axis, or along all but one: turn '
                             'periodic_* on')
        self.open_axis = axes[0] if axes else None
        self.condition = PERIODIC if not axes else open_faces
        self.shown, self.amount = COMPONENT_NAMES.index(shown), float(amount)
        system = solver.system
        system.rigid_motions_allowed = True   # the cell's free motions are pinned (system_fem3d._gauge_columns)
        self._hold = np.zeros_like(system.held)
        if self.condition == UNIFORM_DISPLACEMENT:
            faces = np.concatenate([system.face_faces(face) for face in self._open_faces()])
            self._hold = system.hold(system.dofs_of_faces(faces), 0.0, 0.0, 0.0)
        self.stiffness = self._table = None
        solver.effective_cell = self

    @property
    def label(self) -> str:
        return f"{self.solver._label()}: effective_properties '{self.name}'"

    def _open_faces(self) -> tuple:
        axis = _AXES[self.open_axis]
        return f'{axis}_lo', f'{axis}_hi'

    def _refused(self) -> list:
        """What the cell has that its unit strains would not see (the build backstop of the validation)."""
        solver, system = self.solver, self.solver.system
        loads = (solver._tractions or solver._pressures or solver._coupled_traction is not None
                 or solver.inertial_loads is not None or solver._body_force.any())
        return [text for text, flag in (
            ('bloch_k != 0', any(solver.bloch_k)), ('piezoelectric', solver.piezoelectric),
            ('formulation mixed', solver.formulation == 'mixed'),
            ('geometric_nonlinearity', solver.geometric_nonlinearity), ('stress_stiffening', solver.stress_stiffening),
            ('time integration with inertia', solver.dynamic), ('an elastic PML', bool(solver.pml_faces)),
            ('an iterative linear solver', system.iterative), ('process steps', solver.process_steps is not None),
            ('an electrostatic_transducer', solver.electrostatic_bias is not None),
            ('springs or interface layers', bool(system.surface_terms) or system.interface_split is not None),
            ('rigid connectors', bool(system.connectors)),
            ('supports or prescribed displacements', not np.array_equal(system.held, self._hold)),
            ('loads', bool(loads))) if flag]

    # ---- solve ----
    def solve(self) -> None:
        """The unit strains, the table and the shown state (call with the assembled solid)."""
        solver, system = self.solver, self.solver.system
        refused = self._refused()
        if refused:
            raise ValueError(f"{self.label}: not available with {', '.join(refused)}")
        self._check_pieces()
        full, solid = system.full, solver._solid
        window = np.asarray(solver.domain.mesh.window, dtype=np.float64)
        volume = float(np.prod(window[3:] - window[:3]))
        linear = np.where(np.repeat(system.active, 3)[:, None], unit_strain_displacements(full.dof_points()), 0.0)
        material = np.where(solid[:, None, None], solver._stiffness, 0.0)

        def loads_of(columns) -> np.ndarray:
            return np.stack([assemble_stress_load_3d(full, columns[:, :, column], elements=solid)
                             for column in range(6)], axis=1)
        loads = loads_of(material)
        voigt = loads.T @ linear / volume
        fluctuation = self._fluctuations(loads)
        coupling = loads.T @ fluctuation
        mean_stress = voigt + coupling / volume
        energy = voigt + (coupling + coupling.T + fluctuation.T @ (system.operator @ fluctuation)) / volume
        size = float(np.abs(mean_stress).max())
        self.stiffness = 0.5 * (mean_stress + mean_stress.T)
        thermal = assemble_stress_load_3d(full, np.where(solid[:, None], solver._thermal_stress(), 0.0),
                                          elements=solid)
        self.thermal_stress = (thermal @ linear + thermal @ fluctuation) / volume
        ones = np.where(solid, 1.0, 0.0)
        self.solid_fraction = float(assemble_body_load_3d(full, (ones, 0.0, 0.0), elements=solid).sum()) / volume
        rho = np.asarray(host_array(solver.domain.materials.rho), dtype=np.float64).reshape(-1)
        self.density = float(assemble_body_load_3d(full, (np.where(solid, rho, 0.0), 0.0, 0.0),
                                                   elements=solid).sum()) / volume
        self.voigt, self.reuss = voigt, np.zeros((6, 6))   # voids: the lower bound is 0
        if self.solid_fraction > 1.0 - 1e-9:
            compliance = np.zeros_like(material)
            compliance[solid] = np.linalg.inv(material[solid])
            self.reuss = np.linalg.inv(loads_of(compliance).T @ linear / volume)
        self.symmetry_residual = float(np.abs(mean_stress - mean_stress.T).max()) / size
        self.energy_residual = float(np.abs(mean_stress - energy).max()) / size
        self._table = None
        shown = self.amount * (linear[:, self.shown] + fluctuation[:, self.shown])
        system.accept_solution(shown, np.zeros(shown.size), residual=np.zeros(shown.size))
        solver._shows_mode = solver._shows_harmonic = solver._shows_complex = False
        solver.selected_resonance = None
        solver._write_outputs(thermal=False)
        solver._loads_dirty = False

    def _check_pieces(self) -> None:
        """ValueError for a solid that meets a periodic face opposite a void (the assembly would clamp it there) and for
        a piece without support that does not continue into its images along two directions: it can turn, which the
        gauge pins of a periodic cell do not see (bloch3d.rigid_rows)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        system, active = self.solver.system, self.solver.system.active
        master, points = system.bloch.master, system.full.dof_points()
        moved = np.flatnonzero(master != np.arange(master.size))
        opposite = moved[active[moved] != active[master[moved]]]
        if opposite.size:
            where = ', '.join(f'{value:.4g}' for value in points[opposite[0]])
            raise ValueError(f'{self.label}: at ({where}) m the solid touches a periodic face opposite a void: shift '
                             'the cell so that the structure continues across its periodic faces, or keep it off them')
        local = system.full.element_dofs[system.solid]
        first, second = np.broadcast_to(local[:, :1], local.shape).ravel(), local.ravel()
        pieces = connected_components(coo_matrix((np.ones(first.size, dtype=np.int8), (first, second)),
                                                 shape=(master.size, master.size)), directed=False)[1]
        window = np.asarray(self.solver.domain.mesh.window, dtype=np.float64)
        moved = moved[active[moved]]
        steps = np.rint((points[moved] - points[master[moved]]) / (window[3:] - window[:3])).astype(np.int64)
        joints = np.unique(np.column_stack([pieces[moved], pieces[master[moved]], steps]), axis=0)
        neighbours = {}
        for piece, other, *step in joints.tolist():   # `piece` moved by -step continues `other`
            neighbours.setdefault(piece, []).append((other, np.array(step)))
            neighbours.setdefault(other, []).append((piece, -np.array(step)))
        held = set(pieces[system.held.any(axis=1) & active].tolist())
        place = {}   # piece -> periods it is moved by to join its region in one connected body
        for start in np.unique(pieces[active]).tolist():
            if start in place:
                continue
            place[start], queue, loops, supported = np.zeros(3, dtype=np.int64), [start], [np.zeros(3)], False
            while queue:
                piece = queue.pop()
                supported = supported or piece in held
                for other, step in neighbours.get(piece, ()):
                    target = place[piece] + step
                    if other not in place:
                        place[other] = target
                        queue.append(other)
                    elif (target != place[other]).any():
                        loops.append(target - place[other])
            if not supported and np.linalg.matrix_rank(np.unique(np.array(loops), axis=0)) < 2:
                where = ', '.join(f'{value:.4g}' for value in points[pieces == start].mean(axis=0))
                raise ValueError(f'{self.label}: the piece of the solid around ({where}) m does not continue into the '
                                 'neighbouring cells along two directions, so it can turn freely: give the filling '
                                 'around it a (soft) material, remove it, or for a layer of separate pillars choose '
                                 'open_faces uniform_displacement')

    def _fluctuations(self, loads) -> np.ndarray:
        """(3 n, 6) w_I of the unit strains on one factor of the periodic cell (at most 9 back substitutions)."""
        system = self.solver.system
        prolongation = system._periodic_layout()[0]
        reduced = np.abs(prolongation.T @ loads).max(axis=0)
        result = np.zeros_like(loads)
        for column in np.flatnonzero(reduced > _BALANCED * np.abs(loads).max()):
            result[:, column] = system.solve_homogeneous(-loads[:, column]).reshape(-1)
        if self.condition == UNIFORM_TRACTION:
            difference = self._face_difference()
            try:
                answer = np.stack([system.solve_homogeneous(difference[:, axis]).reshape(-1) for axis in range(3)],
                                  axis=1)
            except ValueError as exc:
                raise ValueError(f"{self.label}: the solid does not hang together between "
                                 f"{' and '.join(self._open_faces())}, so a uniform traction on them has no "
                                 f'equilibrium ({exc})') from None
            result -= answer @ np.linalg.solve(difference.T @ answer, difference.T @ result)
        return result

    def _face_difference(self) -> np.ndarray:
        """(3 n, 3) g: g_a . w = mean of w_a over the solid part of the upper open face - over the lower one."""
        solver, system = self.solver, self.solver.system
        pairs = solver.domain.mesh.face_elements
        means = []
        for face in self._open_faces():
            faces = system.face_faces(face)
            first, second = pairs[faces, 0], pairs[faces, 1]
            faces = faces[solver._solid[first] | ((second >= 0) & solver._solid[np.maximum(second, 0)])]
            if not faces.size:
                raise ValueError(f'{self.label}: no solid reaches the open face {face}: fit the box to the layer, or '
                                 'make that axis periodic')
            load = assemble_face_traction_3d(system.full, faces, (1.0, 0.0, 0.0))[::3]
            means.append(load / load.sum())
        result = np.zeros((system.full.n_dofs, 3, 3))
        result[:, range(3), range(3)] = (means[1] - means[0])[:, None]
        return result.reshape(-1, 3)

    # ---- result ----
    def result(self) -> dict:
        if self.stiffness is None:
            raise ResultNotSolved(f'{self.label}: needs a stationary study')
        if self._table is None:
            self._table = self._build_table()
        return self._table

    def _build_table(self) -> dict:
        stiffness, notes = self.stiffness, []
        eigenvalues = np.linalg.eigvalsh(stiffness)
        connected = bool(eigenvalues[0] > _SINGULAR * eigenvalues[-1])
        nan = math.nan
        rows = [[f'c{i + 1}{j + 1}', float(stiffness[i, j]), 'Pa', float(self.reuss[i, j]) if i == j else nan,
                 float(self.voigt[i, j]) if i == j else nan] for i in range(6) for j in range(i, 6)]
        alpha = np.full(6, nan)
        if connected:
            alpha = np.linalg.solve(stiffness, self.thermal_stress)
            constants = engineering_constants(stiffness)
        else:
            constants = {name: nan for name in engineering_constants(np.eye(6))}
            notes.append('the cell has no stiffness against some mean strain (its solid does not hang together across '
                         'the periodic faces): no engineering constants, no expansion, no material file')
        rows += [[f'alpha_{name}', float(value), '1/K', nan, nan] for name, value in zip(COMPONENT_NAMES, alpha)]
        rows.append(['rho', self.density, 'kg/m^3', nan, nan])
        rows += [[name, float(value), '1' if name.startswith('poisson') else 'Pa', nan, nan]
                 for name, value in constants.items()]
        checks = {'solid_fraction': self.solid_fraction, 'isotropy_residual': isotropy_residual(stiffness),
                  'symmetry_residual': self.symmetry_residual, 'energy_residual': self.energy_residual}
        rows += [[name, float(value), '1', nan, nan] for name, value in checks.items()]
        result = {'kind': 'table', 'columns': ['quantity', 'value', 'unit', 'lower_bound', 'upper_bound'],
                  'units': [''] * 5, 'rows': rows, 'condition': self.condition, 'stiffness': stiffness.tolist(),
                  **{row[0]: row[1] for row in rows}}
        if connected:
            normal, shear = np.abs(alpha[:3]).max(), np.abs(alpha[3:]).max()
            if shear > 1e-6 * normal:
                notes.append(f'heating also shears the cell (alpha up to {shear:.3g} 1/K): the materials here take '
                             'alpha_xx, alpha_yy and alpha_zz only, so the file leaves it out')
            result.update(export_file=self.name + _EXTENSION, export_text=self._material_text(alpha))
        return {**result, 'warnings': notes}

    def _material_text(self, alpha) -> str:
        """The cell as a material entry (name, properties) of a model."""
        entries = np.where(np.abs(self.stiffness) > _EXPORT_ZERO * np.abs(self.stiffness).max(), self.stiffness, 0.0)
        properties = {f'c{i + 1}{j + 1}': float(entries[i, j]) for i in range(6) for j in range(i, 6)}
        properties.update({f'alpha_{name}': float(value) for name, value in zip(COMPONENT_NAMES[:3], alpha)})
        if self.density > 0.0:
            properties['rho'] = self.density
        return json.dumps({'name': self.name, 'properties': properties}, indent=1, allow_nan=False) + '\n'
