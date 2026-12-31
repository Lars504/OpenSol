"""Where the vibration modes of a solid store and lose their energy (feature mode_energy): strain, kinetic and electric
energy shares per material or in a selection, and what the losses there bring to 1 / Q. Host numpy, both 2D mesh kinds
and tetrahedra."""
# Per mode, amplitudes u (and phi of a piezoelectric solid), over the elements e of the window (no PML):
#   W_e = 1/2 int eps : C eps,   E_e = 1/2 int grad phi . eps_dc grad phi,   T_e = 1/2 omega^2 int rho |u|^2
# (omega = Re omega; a complex mode: real and imaginary part added). Shares: W_e / (W + E), E_e / (W + E), T_e / T with
# the totals of the whole solid (E: every element that carries the potential, void ones too).
# Loss: u^H times the eigen equation (K (1 + j eta) + K_other) u + K_uphi phi = Omega^2 M u, with K_phiu u = K_phiphi (1
# - j tan delta) phi on the free potential rows, has the imaginary part 2 Re Omega Im Omega u^H M u = sum eta_e u^H K_e
# u + tan delta_e phi^H K_phiphi,e phi + (flux into a PML, resistors), so that exactly
#   1 / Q = 2 Im Omega / Re Omega = sum_e (eta_e W_e + tan delta_e E_e) / T + the rest.
# It holds for every damping (T at Re Omega, not W + E, is the denominator), in a Bloch cell, and in the window beside a
# PML, whose outflow is the rest. T / (W + E) is 1 but for energy held elsewhere: a tension (stress_stiffening: the
# dilution of the loss), springs, layers, the reactive flux into a PML, 1 + 1 / (4 Q^2) of a damped mode.
# The pencil of the element meshes carries eta (no piezoelectric one does), the tensor meshes' never does: there the sum
# is first order in the loss, from the undamped mode, and is added to what the pencil has.
# Shares of a mirror-symmetric mode are those of the unfolded body: both sides of a plane hold the same energy.
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from .materials import LOSS_ARRAYS, PERMITTIVITY_ARRAYS

BY_MATERIAL, BY_SELECTION = 'material', 'selection'
ROW_CHOICES = (BY_MATERIAL, BY_SELECTION)
NO_MATERIAL = '(no material)'
MODE_ENERGY_COLUMNS = ('resonance_number', 'frequency', 'part', 'strain_share', 'electric_share', 'kinetic_share',
                       'inverse_q', 'q_limit')
MODE_ENERGY_UNITS = ('1', 'Hz', '', '1', '1', '1', '1', '1')
CHUNK_POINTS = 200_000   # quadrature points evaluated at once on tetrahedra


class ElementEnergies:
    """Energies of one mode per element of the mesh (tensor: per window cell, flat): strain, electric, kinetic and the
    lost part eta W + tan delta E, all in the units of T."""

    def __init__(self, n_elements):
        self.strain, self.electric, self.kinetic, self.lost = (np.zeros(n_elements) for _ in range(4))

    @property
    def stored(self) -> float:
        return float(self.strain.sum() + self.electric.sum())


def _parts(vector):
    """The real vector, or the real and imaginary parts of a complex one."""
    vector = np.asarray(vector)
    if np.iscomplexobj(vector):
        return np.ascontiguousarray(vector.real), np.ascontiguousarray(vector.imag)
    return (vector.astype(np.float64, copy=False),)


def carrying_elements(solver) -> np.ndarray:
    """Host bool per element (tensor: per window cell, flat) that takes part: the solid, with piezoelectric every
    window element (the potential lives in the void ones too)."""
    solid = np.array(to_host(solver._solid), dtype=bool).ravel()
    if solver.domain.grid_kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
        return np.ones_like(solid) if solver.piezoelectric else solid
    window = np.asarray(solver._window_elements, dtype=bool)
    return window.copy() if solver.piezoelectric else solid & window


# ---- one mode per mesh kind ----
def _tensor_energies(solver, resonance) -> ElementEnergies:
    from .bath import tensor_cells, tensor_kinetic_density, tensor_strain_density
    from .solver import PLANE_STRESS
    system, materials = solver.system, solver.domain.materials
    solid = np.array(to_host(solver._solid), dtype=bool)
    names = set(materials.property_names())
    wavenumber = float(solver.axial_wavenumber) if solver.guided else None
    parts = [part.reshape(solid.shape[0] * solid.shape[1] + sum(solid.shape) + 1, -1)
             for part in _parts(resonance.displacement)]
    vectors = [part[:, :2] for part in parts] if solver.piezoelectric else parts
    cells = tensor_cells(solver, solid)
    result = ElementEnergies(solid.size)
    where = np.ravel_multi_index((cells.i, cells.j), solid.shape)

    def total(taken, density):
        return (taken.weights * density).sum(axis=1)

    def values(name):
        return np.asarray(to_host(getattr(materials, name)[system.window]), dtype=np.float64)

    result.strain[where] = total(cells, tensor_strain_density(solver, cells, vectors,
                                                              solver.out_of_plane == PLANE_STRESS, wavenumber))
    result.kinetic[where] = total(cells, tensor_kinetic_density(solver, cells, vectors, resonance.omega))
    if LOSS_ARRAYS[0] in names:
        result.lost[where] = values(LOSS_ARRAYS[0])[cells.i, cells.j] * result.strain[where]
    if solver.piezoelectric:
        cells = tensor_cells(solver, np.ones_like(solid))
        eps_xx, eps_yy, eps_xy = (EPS0 * values(name).reshape(-1, 1) for name in PERMITTIVITY_ARRAYS)
        for part in parts:
            potential = part[cells.nodes, 2]
            field_x = np.einsum('mqa,ma->mq', cells.grad_x, potential)
            field_y = np.einsum('mqa,ma->mq', cells.grad_y, potential)
            result.electric += total(cells, 0.5 * (eps_xx * field_x ** 2 + eps_yy * field_y ** 2
                                                   + 2.0 * eps_xy * field_x * field_y))
        if LOSS_ARRAYS[1] in names:
            result.lost += values(LOSS_ARRAYS[1]).ravel() * result.electric
    return result


def _triangle_energies(solver, resonance) -> ElementEnergies:
    from .bath import _triangle_parts, _triangle_points
    label = solver._label()
    vector = np.asarray(resonance.displacement)
    potential = None
    if solver.piezoelectric:
        vector, potential = vector[:solver._n_vector], vector[solver._n_vector:]
    dofs, keep, rule, _, weights = _triangle_points(solver, label)
    elements = dofs.elements[keep]
    result = ElementEnergies(solver.domain.n_elements)
    density = np.asarray(solver._density_values(), dtype=np.float64)[elements]
    for values, strains in _triangle_parts(solver, dofs, vector, rule.points):
        energy = solver._point_outputs(elements, strains[keep], False)['strain_energy_density']
        result.strain[elements] += (weights * energy).sum(axis=1)
        result.kinetic[elements] += (0.5 * float(resonance.omega) ** 2 * density
                                     * (weights * np.sum(values[keep] ** 2, axis=-1)).sum(axis=1))
    result.lost += np.asarray(solver._loss_factors()) * result.strain
    if potential is not None:
        from ...fem.elements import element_geometry
        from ...fem.piezo2d import potential_gradients
        full = solver.system.full_dofs
        window = np.flatnonzero(np.asarray(solver._window_elements, dtype=bool))
        geometry = element_geometry(full.mesh, window, rule.points, full.geometry_order)
        weights = rule.weights[None, :] * np.abs(geometry.determinant)
        if solver.axisymmetric:
            weights = weights * solver.ring_angle * geometry.points[..., 0]
        for part in _parts(potential):
            gradient = potential_gradients(full, part, window, rule.points)[1]
            result.electric[window] += (weights * 0.5 * np.einsum('mqi,mij,mqj->mq', gradient,
                                                                  solver._permittivity[window], gradient)).sum(axis=1)
        result.lost += solver._loss_values(LOSS_ARRAYS[1], solver._window_elements) * result.electric
    return result


def _tetrahedra_energies(solver, resonance) -> ElementEnergies:
    from ...fem.elasticity3d import element_gradients_3d, element_strains_3d
    from ...fem.elements3d import tetrahedron_geometry
    from ...fem.quadrature3d import tetrahedron_rule
    mesh, full = solver.domain.mesh, solver.system.full
    n_vector = 3 * solver.system.n_dofs
    parts = [(part[:n_vector].reshape(-1, 3), part[n_vector:] if solver.piezoelectric else None)
             for part in _parts(resonance.displacement)]
    rule = tetrahedron_rule(2 * int(solver.order))
    solid, stiffness = np.asarray(solver._solid, dtype=bool), solver._stiffness
    density = np.asarray(to_host(solver.domain.materials.rho), dtype=np.float64)
    result = ElementEnergies(solver.domain.n_elements)
    listed = np.flatnonzero(carrying_elements(solver))
    step = max(CHUNK_POINTS // len(rule.points), 1)
    for start in range(0, listed.size, step):
        elements = listed[start:start + step]
        weights = rule.weights[None, :] * np.abs(tetrahedron_geometry(mesh, elements).determinant)[:, None]
        if full.isoparametric:
            from ...fem.curved3d import curved_geometry
            rows = np.flatnonzero(mesh.curved_elements()[elements])
            curved = curved_geometry(mesh, elements[rows], rule.points)
            weights[rows] = rule.weights[None, :] * np.abs(curved.determinant)
        taken = solid[elements]
        body, body_weights = elements[taken], weights[taken]
        for vector, potential in parts:
            if body.size:
                values, strains = element_strains_3d(full, vector, rule.points, elements=body)
                result.strain[body] += (body_weights * 0.5 * np.einsum('mqi,mij,mqj->mq', strains, stiffness[body],
                                                                       strains)).sum(axis=1)
                result.kinetic[body] += (0.5 * float(resonance.omega) ** 2 * density[body]
                                         * (body_weights * np.sum(values ** 2, axis=-1)).sum(axis=1))
            if potential is not None:
                gradient = element_gradients_3d(full, potential, rule.points, elements=elements)[1]
                result.electric[elements] += (weights * 0.5 * EPS0 * np.einsum(
                    'mqi,mij,mqj->mq', gradient, solver._permittivity[elements], gradient)).sum(axis=1)
    result.lost += np.asarray(solver._loss_factors()) * result.strain
    if solver.piezoelectric:
        result.lost += solver._loss_values(LOSS_ARRAYS[1], solver._window_elements) * result.electric
    return result


def element_energies(solver, resonance) -> ElementEnergies:
    """ElementEnergies of one MechanicalResonance of the solver's last eigen-solve (module header)."""
    if solver._stiffness is None or solver._solid is None:
        raise ValueError('mode_energy: no assembled stiffness of the eigen-solve')
    evaluate = {TRIANGLE_MESH: _triangle_energies, TETRAHEDRON_MESH: _tetrahedra_energies}.get(
        solver.domain.grid_kind, _tensor_energies)
    return evaluate(solver, resonance)


def material_inverse_q(solver, resonance) -> float:
    """1 / Q that the loss factors of the materials bring to a mode (header; NaN without kinetic energy)."""
    energies = element_energies(solver, resonance)
    kinetic = float(energies.kinetic.sum())
    return float(energies.lost.sum()) / kinetic if kinetic > 0.0 else math.nan


def _pencil_has_loss(solver) -> bool:
    """The eigen pencil itself carries the mechanical_loss_factor."""
    return solver.domain.grid_kind in (TRIANGLE_MESH, TETRAHEDRON_MESH) and not solver.piezoelectric


def _inverse(value) -> float:
    return math.inf if value == 0.0 else 1.0 / value


# ---- the feature ----
class ModeEnergy:
    """Runtime of one mode_energy feature. rows: ROW_CHOICES; labels: host int per element (tensor: full grid) into
    names; selected: host bool of the same shape, None = every element; part: the row name of BY_SELECTION."""

    def __init__(self, name, rows, labels, names, selected=None, part='all'):
        if rows not in ROW_CHOICES:
            raise ValueError(f"mode_energy '{name}': rows {rows!r} is not one of {', '.join(ROW_CHOICES)}")
        self.name, self.rows, self.labels, self.names = name, rows, labels, tuple(names)
        self.selected, self.part = selected, part
        self._kept = None   # (eigen_solve, table)

    def _on_solver(self, solver, values) -> np.ndarray:
        if solver.domain.grid_kind in (TRIANGLE_MESH, TETRAHEDRON_MESH):
            return values
        return values[solver.system.window].ravel()

    def _groups(self, solver) -> list:
        """[(name, bool per element)] of the rows of every mode."""
        carrying = carrying_elements(solver)
        if self.selected is not None:
            carrying &= self._on_solver(solver, self.selected)
        if not carrying.any():
            raise ValueError(f"mode_energy '{self.name}': the selection {self.part} holds no element of the solid")
        if self.rows == BY_SELECTION:
            return [(self.part, carrying)]
        labels = self._on_solver(solver, self.labels)
        return [(self.names[index], carrying & (labels == index)) for index in np.unique(labels[carrying])]

    def table(self, solver) -> dict:
        """The 'table' result: one row per mode and material, or per mode; ValueError before an eigen-solve."""
        solve = getattr(solver, 'eigen_solve', None)
        if solve is None:
            raise ValueError(f"not solved yet: mode_energy '{self.name}' needs the vibration modes of an eigen-solve")
        if self._kept is None or self._kept[0] is not solve:
            self._kept = (solve, self._table(solver, solve))
        return self._kept[1]

    def _table(self, solver, solve) -> dict:
        groups = self._groups(solver)
        rows, quality, material_quality, other, ratio = [], [], [], [], []
        for number, resonance in enumerate(solve.resonances, start=1):
            energies = element_energies(solver, resonance)
            stored, kinetic = energies.stored, float(energies.kinetic.sum())
            moving = stored > 0.0 and kinetic > 0.0
            lost = float(energies.lost.sum()) / kinetic if moving else math.nan
            pencil = 2.0 * resonance.frequency_imag / resonance.frequency if resonance.frequency > 0.0 else math.nan
            rest = pencil - lost if _pencil_has_loss(solver) else pencil
            for name, members in groups:
                shares = [float(values[members].sum()) / total if moving else math.nan for values, total in (
                    (energies.strain, stored), (energies.electric, stored), (energies.kinetic, kinetic),
                    (energies.lost, kinetic))]
                rows.append([number, float(resonance.frequency), name, *shares, _inverse(shares[-1])])
            quality.append(_inverse(lost + rest))
            material_quality.append(_inverse(lost))
            other.append(rest)
            ratio.append(kinetic / stored if moving else math.nan)
        notes = []
        if not _pencil_has_loss(solver) and any(math.isfinite(value) for value in material_quality):
            notes.append('the modes were solved without the loss factors of the materials: inverse_q is their first-'
                         'order effect, and the q_factor of the resonance table does not contain it')
        return {'kind': 'table', 'columns': list(MODE_ENERGY_COLUMNS), 'units': list(MODE_ENERGY_UNITS), 'rows': rows,
                'q_material': material_quality, 'other_inverse_q': other, 'q_total': quality, 'dilution': ratio,
                'selected_resonance': solver.selected_resonance, 'notes': notes}
