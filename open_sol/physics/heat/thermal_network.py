"""Thermal network of a heat model: its symmetric system on unit-power heat sources (thermal_impedance.py takes the
heat capacity too) and the thermal resistances R_ij [K/W] between its heat sources, from the operator of the last
steady solve (one solve per source on the kept factor; the live solution is not touched)."""
# K theta = load per watt, theta = T - T_ambient with every held and external temperature at 0 (the response is linear,
# so the levels and the sources of the live solve do not enter). A source spreads its power with the spatial shape of
# its Q: weight w_i = (cell volume x shape) or the finite-element load int shape phi dV, sum(w_i) = 1. The same weight
# reads the temperature back, so
#   R_ij = w_i . K^-1 w_j / measure
# is symmetric and positive semidefinite for the symmetric K (reciprocity: its error measures the solve). A uniform
# source reads its mean temperature; max_ij is the largest rise inside source i (not symmetric).
# measure: how much of the device the discrete system holds: the depth of a planar model (1D slab: its area), 2 pi on
# (r, z) triangles (assembled per radian), x 2 per mirror plane. 1 W is the power of a source together with its mirror
# images, which are heated alike.
from dataclasses import dataclass

import numpy as np

from ...core.backend import array_module, array_module_of, to_host
from ...core.constants import FREE_MESH_KINDS, TETRAHEDRON_MESH
from ...core.fv_diffusion import restore_solve_record, solve_record
from ...core.model_check import model_check_of
from ...fem.assembly import assemble_load, assemble_mass
from ...fem.assembly3d import assemble_lagrange_load_3d, assemble_lagrange_mass_3d
from ...fem.diffusion import RING_ANGLE

RECIPROCITY_LIMIT = 1e-3   # |R_ij - R_ji| / max R beyond it: an unconverged solve or a nonsymmetric operator


@dataclass(frozen=True, eq=False)
class SourceRegion:
    """One heat source: its cells / elements (bool mask, full-grid tensor array or per mesh element, run backend) and
    the spatial shape of its power density (a number: uniform; else an array of eval_field)."""
    name: str
    mask: object
    shape: object = 1.0


class ThermalSystem:
    """The symmetric system of a heat solver's last steady assembly on its free unknowns: loads of unit power,
    solves on the kept linear solver, temperature reads. Host float64 vectors in the solver's reduced numbering."""

    def __init__(self, solver):
        self.solver = solver
        self.system = solver.system
        self.elements = solver.domain.grid_kind in FREE_MESH_KINDS
        self.tetrahedra = solver.domain.grid_kind == TETRAHEDRON_MESH
        if getattr(solver, 'azimuthal_order', 0):
            raise ValueError(f"heat '{solver.name}': a thermal network needs azimuthal_order 0")
        if self.system.operator_dirty:
            solver.rebuild_operator()
        capacity = self.system._capacity_matrix if self.elements else self.system.capacity_over_dt
        if capacity is not None:
            raise ValueError(f"heat '{solver.name}': a thermal network reads the steady operator; this run is "
                             'transient (use a stationary study)')

    @property
    def size(self) -> int:
        """Unknowns of the solve."""
        return int(self.system._reduced.shape[0] if self.elements else self.system.n_window)

    @property
    def ring_measure(self) -> float:
        """Turns of the discrete system in the whole device: 2 pi per radian of (r, z) elements, else 1."""
        return RING_ANGLE if self.elements and getattr(self.system, 'axisymmetric', False) else 1.0

    def _shape(self, region, values) -> np.ndarray:
        """Host weights shape >= 0 (either sign of Q) of a region on its masked cells `values`; ValueError when Q
        changes sign or is zero there."""
        if not values.size:
            raise ValueError(f"heat '{self.solver.name}': heat source '{region.name}' covers no cell of the mesh")
        if values.min() < 0.0 < values.max() or not values.any():
            raise ValueError(f"heat '{self.solver.name}': the power density of heat source '{region.name}' changes "
                             'sign or is zero throughout: a network port needs heat of one sign')
        return np.abs(values)

    def _refuse_insulated(self, region):
        raise ValueError(f"heat '{self.solver.name}': part of heat source '{region.name}' lies in cells without "
                         'thermal conductivity: its heat goes nowhere (set k there, or select less)')

    def source(self, region) -> tuple:
        """(load of unit power on the free unknowns, positions of the unknowns inside the region) of a SourceRegion,
        host; part of a source on held unknowns drains straight into the held region (it reads 0 there)."""
        load, inside = self._element_source(region) if self.elements else self._cell_source(region)
        if not load.any():
            raise ValueError(f"heat '{self.solver.name}': heat source '{region.name}' lies entirely where the "
                             'temperature is held: it has no thermal resistance')
        return load, inside

    def _cell_source(self, region):
        system = self.system
        mask = to_host(system.window_mask(region.mask, region.name)).ravel()
        cells = np.flatnonzero(mask)
        shape = to_host(system.window_values(region.shape, region.name, np.float64))
        shape = np.broadcast_to(shape, system.window_shape).ravel()[cells]
        weight = self._shape(region, shape) * to_host(system.cell_area).ravel()[cells].astype(np.float64)
        free = to_host(system.free).ravel()[cells] > 0
        if (~free & ~to_host(system.fixed_user).ravel()[cells]).any():
            self._refuse_insulated(region)
        load = np.zeros(system.n_window)
        load[cells[free]] = weight[free] / weight.sum()
        return load, cells[free]

    def _element_source(self, region):
        system = self.system
        elements = self.solver.element_mask(region.mask) & system.window_elements
        density = np.zeros(elements.size)
        shape = np.broadcast_to(np.asarray(to_host(region.shape), dtype=np.float64), elements.shape)[elements]
        density[elements] = self._shape(region, shape)
        if system.stretch is not None and elements[system.stretch.layer].any():
            raise ValueError(f"heat '{self.solver.name}': heat source '{region.name}' reaches into the "
                             'infinite-element layer: keep it in the modelled region')
        if self.tetrahedra:
            dofs = system.full
            if (elements & ~system.active).any():
                self._refuse_insulated(region)
            load = assemble_lagrange_load_3d(dofs, density, elements=elements)
            members = dofs.element_dofs[elements]
        else:
            dofs = system.dofs
            position = dofs.element_position[elements]
            if (position < 0).any():
                self._refuse_insulated(region)
            load = assemble_load(dofs, density, axisymmetric=system.axisymmetric)
            members = dofs.element_dofs[position]
        inside = np.zeros(dofs.n_dofs, dtype=bool)
        inside[members.ravel()] = True
        load = load[system._free] / load.sum()
        if system.reduction is not None:
            load = system.reduction.restrict(load)
        return load, np.flatnonzero(inside[system._free])

    def solve(self, load) -> np.ndarray:
        """K^-1 load on the kept linear solver (its record of the live solve put back); RuntimeError when it does not
        converge."""
        linear = self.system.linear_solver
        if self.elements:
            xp, dtype = array_module(self.system.backend), self.system._solve_dtype()
        else:
            xp, dtype = array_module_of(self.system.A_solve.data), self.system.dtype
        rhs = xp.asarray(load, dtype=dtype)
        solution = xp.zeros_like(rhs)
        record = solve_record(linear)
        try:
            linear.solve(rhs, solution, 'rhs')
            converged = linear.last_converged
        finally:
            restore_solve_record(linear, record)
        if not converged:
            raise RuntimeError(f"heat '{self.solver.name}': a unit-power solve of the thermal network did not "
                               'converge: use the sparse_direct linear solver or more iterations')
        return np.asarray(to_host(solution), dtype=np.float64)

    def stiffness(self):
        """Host float64 CSR K of the free unknowns [W/K per measure] (tensor: rows of held cells are the identity and
        meet no load)."""
        from scipy.sparse import csr_matrix
        if self.elements:
            return self.system._reduced.astype(np.float64)
        operator = self.system.A_solve
        return csr_matrix((to_host(operator.data).astype(np.float64), to_host(operator.indices),
                           to_host(operator.indptr)), shape=operator.shape)

    def capacity(self):
        """Host float64 CSR C of rho cp on the free unknowns [J/K per measure]: cell volumes (a diagonal) or the
        consistent mass matrix, latent heat left out. Conducting cells without heat capacity go to the domain's
        model_check."""
        from scipy.sparse import diags
        materials = self.solver.domain.materials
        system = self.system
        if not self.elements:
            density, heat = (to_host(array[system.window]).astype(np.float64)
                             for array in (materials.rho, materials.cp))
            free = to_host(system.free) > 0
            capacity = np.where(free, density * heat * to_host(system.cell_area).astype(np.float64), 0.0)
            self._check_capacity(capacity[free])
            return diags(capacity.ravel(), format='csr')
        capacity = (np.asarray(to_host(materials.rho), dtype=np.float64)
                    * np.asarray(to_host(materials.cp), dtype=np.float64))
        if system.stretch is not None and capacity[system.stretch.layer].any():
            raise ValueError(f"heat '{self.solver.name}': a thermal impedance has no heat capacity in an "
                             'infinite-element layer: set rho = cp = 0 on the materials there')
        if self.tetrahedra:
            self._check_capacity(capacity[system.active])
            matrix = assemble_lagrange_mass_3d(system.full, capacity, elements=system.active)
        else:
            self._check_capacity(capacity[system.dofs.elements])
            matrix = assemble_mass(system.dofs, capacity, axisymmetric=system.axisymmetric)
        matrix = matrix[system._free][:, system._free]
        return matrix if system.reduction is None else system.reduction.reduce(matrix)

    def _check_capacity(self, values) -> None:
        if not (values > 0.0).all():
            model_check_of(self.solver.domain).refuse(
                f"heat '{self.solver.name}': a thermal impedance needs rho and cp on every conducting material",
                'the parts without them follow at once and store no heat')

    def largest(self, solution, inside) -> float:
        """Largest value of a solution over the unknowns `inside` of a region (nodes and edge midpoints on elements)."""
        if self.elements and self.system.reduction is not None:
            solution = self.system.reduction.prolong(solution)
        return float(solution[inside].max())


@dataclass(frozen=True, eq=False)
class SteadyNetwork:
    """names, resistance (n, n) [K/W] (symmetrised), largest (n, n): the largest rise inside source i per watt in
    source j [K/W], reciprocity: the largest |R_ij - R_ji| / max R before the symmetrisation."""
    names: tuple
    resistance: np.ndarray
    largest: np.ndarray
    reciprocity: float


def unit_solutions(thermal, regions) -> tuple:
    """(loads (n, m), the regions' unknown positions, solutions K^-1 loads (n, m)) of the source regions."""
    loads, insides = zip(*(thermal.source(region) for region in regions))
    loads = np.stack(loads, axis=1)
    return loads, insides, np.stack([thermal.solve(loads[:, j]) for j in range(loads.shape[1])], axis=1)


def steady_network(thermal, regions, measure) -> SteadyNetwork:
    """SteadyNetwork of the SourceRegions; measure: device per discrete system without the ring angle (header)."""
    loads, insides, solutions = unit_solutions(thermal, regions)
    scale = 1.0 / (float(measure) * thermal.ring_measure)
    raw = loads.T @ solutions * scale
    largest = np.array([[thermal.largest(solutions[:, j], inside) for j in range(len(regions))]
                        for inside in insides]) * scale
    resistance, reciprocity = reciprocal(raw, thermal.solver.name)
    return SteadyNetwork(tuple(region.name for region in regions), resistance, largest, reciprocity)


def reciprocal(raw, name) -> tuple:
    """(symmetrised matrix, reciprocity error) of a raw resistance matrix; RuntimeError beyond RECIPROCITY_LIMIT."""
    error = float(np.max(np.abs(raw - raw.T)) / np.max(np.abs(raw)))
    if not error <= RECIPROCITY_LIMIT:
        raise RuntimeError(f"heat '{name}': the thermal resistances break reciprocity by {error:.2g} of the largest "
                           f'one (limit {RECIPROCITY_LIMIT:g}): the linear solver tolerance is too loose or the '
                           'operator is not symmetric')
    return 0.5 * (raw + raw.T), error
