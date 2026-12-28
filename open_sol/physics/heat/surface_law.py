"""A heat loss q(T) [W/m^2] of a surface that another physics gives (SurfaceLawTerm; `law`: superfluid.evaporation.
FilmEvaporation): linearised at the temperature of each solve like the radiation of the element meshes, with scalar
unknowns of the law (a gas closed in the cell) solved together with the temperature. Host numpy."""
# Newton: q(T) ~ q_k + q'_k (T - T_k), a Robin condition h = q'_k, T_ext = T_k - q_k / q'_k per edge or face; on a plate
# drawn in the plane (law.plate_thickness) a volumetric loss h / thickness per element. The unknowns x_i of the law add
# the inflow f_i = -dq/dx_i: with the factor of the solve, T = T_0 + sum x_i R_i, R_i the response to f_i, and law.close
# gives the x_i its own conditions want at that T (block elimination: Newton in (T, x) as a whole).
# The law reads the mean temperature over an entity with the weights of its load, so heat drawn = law at that mean.
#
# A law has: entities (k,) mesh edges / faces / elements, solids (k,) the element of the solid beside each,
# plate_thickness,
#   linearise(T) -> (q, q'), inflows() -> (n, k) or None, close(T, responses (n, k)) -> (n,), settle(T), scalars(),
#   report(), inject(array), solution_state() / restore_solution(state).
import math

import numpy as np

from ...core.iteration_log import IterationStream
from ...fem.diffusion import EdgeCondition, element_means
from .solver import RADIATION_MAX_ITERATIONS, RADIATION_TOLERANCE

SURFACE_LAW_SLOT = 'surface_law_state'                         # what the coupled physics hands to the law
SURFACE_LAW_COUPLINGS = ('superfluid_heat_evaporation',)       # coupling types that attach one (coupling.definitions_*)


def surface_law_coupled(spec, physics_name) -> bool:
    """Whether an enabled coupling gives this heat physics a surface law."""
    return any(coupling.enabled and coupling.type in SURFACE_LAW_COUPLINGS and coupling.target == physics_name
               for coupling in spec.couplings)


def surface_law_stream(name) -> IterationStream:
    return IterationStream(f'{name}/surface_law', name, 'settling the heat a coupled surface takes',
                           'Newton re-linearisation of the surface heat law, one heat solve each',
                           'largest temperature change of the surface / largest temperature',
                           tolerance=RADIATION_TOLERANCE, solve_label='steady solve')


def surface_law_unconverged(name, change) -> str:
    return (f"heat '{name}': the temperature under the coupled surface heat law still changes by {change:.2g} "
            f'(relative) after {RADIATION_MAX_ITERATIONS} solves (wanted: {RADIATION_TOLERANCE:g}); the last solve '
            'is kept')


def entity_temperature(heat) -> np.ndarray:
    """T [K] of a solved heat physics on triangles or tetrahedra, host float64 (n_points + n_edges,): at the mesh nodes,
    then on the mesh edges (the P2 coefficient; of linear elements the mean of the two ends). NaN where nothing conducts
    and on both sides of a contact layer, whose entities have two temperatures."""
    system, mesh = heat.system, heat.system.mesh
    dofs, values = heat.nodal_field(heat.T0)
    elements = np.flatnonzero(system.active) if hasattr(system, 'active') else system.dofs.elements
    solved = np.unique(dofs.element_dofs[elements])
    solved = solved[solved < dofs.entity_count]
    temperature = np.full(mesh.n_points + mesh.n_edges, np.nan)
    temperature[solved] = values[solved]
    if dofs.copy_origin is not None:
        temperature[dofs.copy_origin] = np.nan
    if dofs.order == 1:
        temperature[mesh.n_points:] = temperature[mesh.edges].mean(axis=1)
    return temperature


class SurfaceLawTerm:
    """The law on a FEMHeatMixin physics (steady solves)."""

    def __init__(self, heat, law):
        self.heat, self.law = heat, law
        self.linearised_at = None              # (k,) T [K] of the last linearisation
        self._handle = None                    # entity condition of the heat system
        self._loss = (0.0, 0.0)                # (coefficient, drive) this term has in the losses of the system
        self._traces = None                    # (map, dof ids (k, n), weights (k, n))

    # ---- reads ----
    def _check_solids(self) -> None:
        heat = self.heat
        tensor = heat._coefficient_tensor(heat.domain.materials)
        conducting = (np.einsum('mii->mi', tensor) > 0.0).any(axis=1) & heat.system.window_elements
        cold = int((~conducting[self.law.solids]).sum())
        if cold:
            raise ValueError(f"heat '{heat.name}': {cold} of the {len(self.law.solids)} film elements lie on a solid "
                             'without thermal conductivity (or outside the window): give the coated solid its k')

    def _trace(self) -> tuple:
        from ...fem.interface_layers import facet_trace_dofs, facet_trace_weights
        system = self.heat.system
        full = system.full
        if self._traces is None or self._traces[0] is not full:
            local = facet_trace_dofs(full, self.law.entities, self.law.solids)
            ids = full.global_ids[local] if hasattr(full, 'global_ids') else local
            options = {'axisymmetric': True} if getattr(system, 'axisymmetric', False) else {}
            self._traces = full, ids, facet_trace_weights(full, self.law.entities, **options)
        return self._traces[1:]

    def temperature(self) -> np.ndarray:
        """(k,) mean T [K] over each entity."""
        heat = self.heat
        if self.law.plate_thickness is not None:
            return heat.T0 + element_means(heat.system.element_integrals())[0][self.law.entities]
        ids, weights = self._trace()
        return heat.T0 + (weights * heat.system.values[ids]).sum(axis=1) / weights.sum(axis=1)

    def detach(self) -> None:
        """The heat physics without this term from its next assembly on; its temperature stays."""
        if self._handle is not None:
            self._set_condition(np.zeros(len(self.law.entities)), 0.0)
        if self.law.plate_thickness is not None:
            self._set_loss(0.0, 0.0)
        self.heat.system.operator_dirty = True

    # ---- the solve ----
    def linearise(self, keep_settled=False) -> float:
        """The law at the present temperature; returns the relative change of T since the last call (inf at the first).
        keep_settled: a change within the tolerance is the solution, handed to the law instead."""
        if self.linearised_at is None:
            self._check_solids()
        temperature = self.temperature()
        change = (math.inf if self.linearised_at is None else
                  float(np.abs(temperature - self.linearised_at).max()) / float(np.abs(temperature).max()))
        if keep_settled and change <= RADIATION_TOLERANCE:
            self.law.settle(temperature)
            return change
        heat_flux, slope = self.law.linearise(temperature)
        external = temperature - heat_flux / slope - self.heat.T0                             # as a rise
        if self.law.plate_thickness is None:
            self._set_condition(slope, external)
        else:
            self._set_loss(slope / self.law.plate_thickness, external)
        self.heat._rhs_changed()
        self.linearised_at = temperature
        return change

    def _set_condition(self, slope, external) -> None:
        heat, entities = self.heat, self.law.entities
        h, outside = np.zeros((2, heat._entity_count()))
        h[entities], outside[entities] = slope, external
        condition = EdgeCondition('robin', h=h, external=outside)
        if self._handle is None:
            self._handle = heat._add_entity_condition(entities, condition)
        else:
            heat._set_entity_condition(self._handle, condition)

    def _set_loss(self, coefficient, external) -> None:
        """This term's share of the volumetric losses; those of features stay."""
        system = self.heat.system
        own = np.zeros((2, system.mesh.n_elements))
        own[0, self.law.entities], own[1, self.law.entities] = coefficient, coefficient * external
        system.loss_coefficient = system.loss_coefficient + (own[0] - self._loss[0])
        system.loss_drive = system.loss_drive + (own[1] - self._loss[1])
        self._loss = own[0], own[1]
        system.operator_dirty = True

    def solve(self, source, load) -> None:
        """system.solve(source, load) with the unknowns of the law at the values that fit the temperature. Every later
        solve starts at the first one: a rise can be 1e-6 K where 1 W/m^2 gives 0.1 K, and the rounding of such a start
        stays in the balance."""
        system = self.heat.system
        system.solve(source, load)
        inflows = self.law.inflows()
        if inflows is None:
            return
        alone = self.temperature()
        start = None if system._solution is None else system._solution.copy()                  # None: no free unknown
        responses = []
        for inflow in inflows:
            system.solve(*self._with(source, load, inflow))
            responses.append(self.temperature() - alone)
            if start is not None:
                system._solution[...] = start
        changes = self.law.close(alone, np.array(responses))
        system.solve(*self._with(source, load, changes @ inflows))

    def _with(self, source, load, inflow) -> tuple:
        """(source, load) plus heat [W/m^2] into the solid per entity."""
        if self.law.plate_thickness is not None:
            source = source.copy()
            source[self.law.entities] += inflow / self.law.plate_thickness
            return source, load
        ids, weights = self._trace()
        added = np.bincount(ids.ravel(), (weights * inflow[:, None]).ravel(), minlength=self.heat.system.values.size)
        return source, added if load is None else load + added

    # ---- snapshots ----
    def solution_state(self) -> tuple:
        return self.linearised_at, self.law.solution_state()

    def restore_solution(self, state) -> None:
        self.linearised_at, law = state
        self.law.restore_solution(law)
