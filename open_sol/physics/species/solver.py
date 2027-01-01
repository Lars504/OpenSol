"""SpeciesPhysics: the species_transport solver, up to renderer.MAX_SPECIES dilute species in a liquid or gas on
triangles (planar per metre of depth, axisymmetric (r, z)). For the concentration c_i [mol/m^3] of each species

    d c_i / dt + div N_i = R_i,    N_i = -D_i grad c_i - z_i (D_i / V_T) c_i grad phi + u c_i,    V_T = R T / F

on the elements with a diffusivity (elsewhere impermeable). The space scheme (conservative exponential fitting on the
nodal boxes) and the balance of the velocity u are in transport.py, reactions and surface laws in terms.py."""
# One step, implicit Euler over dt (steady state: no storage term), for the unknown x of node n and species i:
#
#     V_n (x - x_old) / dt + sum over edges of (a x - b x_neighbour) + O_n x - sum of the term gains(x) = 0
#
# O_n: volume flow through outflow boundaries (velocity and, where it leads out, drift). Held nodes keep their value;
# the same expression evaluated there is the amount per time that enters through them, so the balance of the whole
# (`_book`) closes to the residual of the free nodes. Newton on the free unknowns with the exact Jacobian; a linear
# problem takes one solve, and its factor is kept while dt, the transport coefficients and the linear laws stay.
# Row sums of the Jacobian block of a term may be negative (production by another species): no sign guarantee for c
# with second-order reactions beyond that of the converged implicit step.
#
# Signs: gains and inflows > 0 enter the solution. Amounts are per metre of depth, or of the whole ring.
import math

import numpy as np

from ...core.backend import to_host
from ...core.constants import DTYPE, FARADAY, GAS_CONSTANT
from ...core.solver_base import SUB_STEPS, PhysicsSolver, quasi_static_step
from ...fem.diffusion import RING_ANGLE
from ...fem.dofs import lagrange_dofs
from ...fem.fixed_pattern import FixedPatternCsr
from ...fem.renderer import FEMFieldRenderer
from .renderer import CONCENTRATIONS, MAX_SPECIES, VELOCITIES, species_field_infos
from .terms import BOUNDARY, STORAGE, ElectrodeFlux, SurfaceBinding
from .transport import SpeciesDomain, fitted_coefficients

VELOCITY_SLOT, POTENTIAL_SLOT, CURRENT_SLOT = 'velocity', 'potential', 'electrode_current'
_CORRECTION_WARNING = 0.05      # share of the volume flow the balance correction may change without a warning
_NEGATIVE_SHARE = 1e-6          # undershoot below -share x largest concentration that is reported
_EXCHANGE_SHARE = 1e-8          # of the one-way exchange between boxes: added to the scale of the balance, so that the
#                                 round-off of a state without net flow is not judged against itself
_SINGULAR_DEVIATION = 1e-3      # error of a solve with a known answer that marks a steady state as not unique
_NOT_UNIQUE_TEXT = ('the steady state is not unique: some closed part of the domain neither holds a concentration nor '
                    'loses the species (outflow, reaction), so it keeps whatever amount it starts with; hold a '
                    'concentration there or use a time_dependent study')


class _Held:
    """Held concentration on boundary facets."""

    def __init__(self, name, species, facets):
        self.name, self.species, self.facets = name, species, facets
        self.value = 0.0
        self.nodes = None     # the nodes it owns (later features win)


class _Outflow:
    """Boundary the velocity (and the drift, where it leads out) carries species through."""

    def __init__(self, name, species, facets):
        self.name, self.species, self.facets = name, tuple(species), facets
        self.nodes = {}       # species -> nodes it owns


class SpeciesPhysics(PhysicsSolver):
    """Features add species, flows, terms and boundaries before finalize, which builds the boxes and the pattern."""

    name = 'species'
    long_step = SUB_STEPS
    variable_time_step = True

    def __init__(self, domain, n_species=1, *, transient=False, time_step=math.inf, temperature=298.15,
                 axisymmetric=False, tolerance=1e-8, max_iterations=25, linear_solver=None):
        if not 1 <= int(n_species) <= MAX_SPECIES:
            raise ValueError(f'species_transport: n_species must be 1..{MAX_SPECIES}, got {n_species}')
        if transient and not (math.isfinite(time_step) and time_step > 0.0):
            raise ValueError(f'species_transport: a time-dependent run needs a finite time_step > 0, got {time_step}')
        if not temperature > 0.0:
            raise ValueError(f'species_transport: the temperature must be > 0 K, got {temperature}')
        if linear_solver is None:
            raise ValueError("species_transport: a 'linear' sparse_direct solver runtime is required")
        self.n_species = int(n_species)
        self.transient, self.time_step = bool(transient), float(time_step)
        self.temperature, self.axisymmetric = float(temperature), bool(axisymmetric)
        self.tolerance, self.max_iterations = float(tolerance), int(max_iterations)
        self.linear_solver = linear_solver
        self.material_schema = {}
        self.slot_names = (VELOCITY_SLOT, POTENTIAL_SLOT, CURRENT_SLOT)
        self.runtime_warnings = []
        self.records = []
        self.terms = []
        self._species_inputs = []   # (name, species, element mask, diffusivity, charge, initial (n_elements, 3))
        self._held, self._outflows = [], []
        self.domains = None         # SpeciesDomain per species (finalize)
        self.ids = None             # int64 (n_species, n_points) unknown of a species at a node, -1 where it cannot go
        self.time = 0.0
        self.n_solves = 0
        self.counters = {'newton_iterations': 0, 'factorizations': 0, 'linear_solves': 0, 'time_steps': 0,
                         'flow_balances': 0}
        self.inflows = {}           # boundary feature -> {species: amount per time, last step}
        self._dirty = True
        self._factor = self._factor_key = None
        self._transport_revision = 0
        self._transport_stale = True
        self.prepare(domain)

    # --- PhysicsSolver contract ----------------------------------------------
    def prepare(self, domain) -> None:
        if self.domains is not None and domain is not self.domain:
            raise RuntimeError(f'{self.label}: cannot move to another domain after finalize')
        self.domain = domain
        self.mesh = domain.mesh
        self.xp = domain.xp
        count = self.mesh.n_elements
        if self.domains is None:
            self.velocity = np.zeros((count, 2))              # [m/s] per element
            self.potential = np.zeros(self.mesh.n_points)     # [V] per mesh node
            self.element_map = lagrange_dofs(self.mesh, 0)

    def finalize(self) -> None:
        """Species domains, boundary facets, pattern and start values."""
        if self.domains is not None:
            return
        self._build_domains()
        self._place_boundaries()
        self._place_terms()
        self._build_pattern()
        self._write_held()
        self._bound_start = [self._bound(index) for index in range(self.n_species)]
        self._amount_start = [self.amount(index) for index in range(self.n_species)]
        self._entered = np.zeros(self.n_species)     # time integrals per species: inflow, production, magnitudes
        self._produced = np.zeros(self.n_species)
        self._throughput = np.zeros(self.n_species)
        for record in self.records:
            record.bind(self)
        self._publish()

    def step(self, t: float = 0.0, dt: float = math.inf) -> None:
        """Time-dependent: implicit Euler over [t, t + dt] in equal parts of at most time_step; else the steady state
        when an input changed."""
        t = 0.0 if t is None else float(t)
        self._require_built()
        if not self.transient:
            quasi_static_step(t, dt, self._dirty or not self.n_solves, lambda: self._steady(t),
                              lambda time, replace: self._record(time))
            return
        if dt is None or not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f'{self.label}: a time step needs a finite dt > 0, got {dt}')
        if not self.n_solves:
            self._record(t)   # the start state
        parts = max(math.ceil(dt / self.time_step * (1.0 - 1e-9)), 1)
        for part in range(1, parts + 1):
            self._advance(dt / parts)
            self.time = t + dt * part / parts
            self.counters['time_steps'] += 1
            self._record(self.time)

    def dt_limit(self) -> float:
        return self.time_step if self.transient else math.inf

    def state(self) -> dict:
        return dict(self.fields)

    def inject_source(self, name: str, array) -> None:
        """'velocity': (3, n_elements) u per axis and 1 on the flowing elements (coupling FluidVelocity), 'potential':
        (n_points,) nodal potential [V]; each replaces what features set. 'electrode_current': (n_edges,) current
        density [A/m^2] from the electrode into the electrolyte on the mesh edges of electrode reactions, NaN on all
        others, for the coupled electrode_flux features."""
        if name == VELOCITY_SLOT:
            value = np.asarray(to_host(array), dtype=np.float64)
            if value.shape != (3, self.mesh.n_elements):
                raise ValueError(f'{self.label}: the velocity slot takes one (3, {self.mesh.n_elements}) array, got '
                                 f'{value.shape}')
            velocity = np.where(value[2] > 0.5, value[:2], 0.0).T
            if not np.array_equal(velocity, self.velocity):
                self.velocity = velocity
                self._transport_changed()
        elif name == POTENTIAL_SLOT:
            self.set_potential(array)
        elif name == CURRENT_SLOT:
            self._set_electrode_current(np.asarray(to_host(array), dtype=np.float64))
        else:
            raise ValueError(f"{self.label} accepts sources {', '.join(self.slot_names)}; got '{name}'")

    def materials_changed(self, names) -> None:
        """No material arrays: the species features carry the diffusivities."""

    def field_dofs(self, name):
        """P0 DofMap of a state field or element slot (the transfer contract)."""
        if name != VELOCITY_SLOT and name not in self.fields:
            raise ValueError(f"{self.label} has no element field or slot '{name}'")
        return self.element_map

    def renderer(self):
        return FEMFieldRenderer(self, self.name, species_field_infos(self.n_species),
                                lambda: f't = {self.time:.6g} s' if self.transient else None)

    def fem_field(self, component) -> tuple:
        """(DofMap, host coefficients): concentrations nodal on the domain of the species, velocities per element."""
        if component in CONCENTRATIONS[:self.n_species]:
            index = CONCENTRATIONS.index(component)
            dofs = self._maps[index]
            return dofs, self.concentration(index)[dofs.global_ids]
        if component in VELOCITIES:
            return self.element_map, self.velocity[:, VELOCITIES.index(component)].copy()
        raise KeyError(f"{self.label} has no field '{component}'")

    @property
    def label(self) -> str:
        return f"species_transport '{self.name}'"

    @property
    def volume_factor(self) -> float:
        """Whole body over the assembled integrals (axisymmetric: per radian)."""
        return RING_ANGLE if self.axisymmetric else 1.0

    @property
    def velocity_axes(self) -> int:
        return 2

    @property
    def state_revision(self) -> int:
        return self.n_solves

    def work_counters(self) -> dict:
        return dict(self.counters)

    # --- features -------------------------------------------------------------
    def add_species(self, name, species, mask, diffusivity, charge, initial) -> None:
        """Species `species` (0-based) may be in the masked window elements, with its diffusivity [m^2/s] there (a
        number or (n_elements,)), charge number and start concentration (n_elements, 3) at the element corners."""
        self._check_open(name)
        self._species_inputs.append((name, self._species(species), self._mask(mask), diffusivity, float(charge),
                                     np.asarray(initial, dtype=np.float64)))

    def set_velocity(self, mask, components) -> None:
        """Velocity (u_x, u_y) [m/s], numbers or element arrays, in the masked elements."""
        mask = self._mask(mask)
        for axis, value in enumerate(components):
            values = np.broadcast_to(np.asarray(to_host(value), dtype=np.float64), mask.shape)
            self.velocity[mask, axis] = values[mask]
        self._transport_changed()

    def set_potential(self, potential) -> None:
        """Electric potential (n_points,) [V] at the mesh nodes, read by the drift of charged species."""
        values = np.asarray(to_host(potential), dtype=np.float64)
        if values.shape != (self.mesh.n_points,) or not np.isfinite(values).all():
            raise ValueError(f'{self.label}: the potential needs one finite value per mesh node '
                             f'({self.mesh.n_points}), got shape {values.shape}')
        if not np.array_equal(values, self.potential):
            self.potential = values.copy()
            self._transport_changed()

    def add_term(self, term):
        """A terms.NodalTerm; volume terms carry `mask`, surface terms `facets`."""
        self._check_open(term.name)
        for index in term.species:
            self._species(index)
        self.terms.append(term)
        return term

    def add_held(self, name, species, facets) -> _Held:
        """Concentration held on mesh edges; set_held gives the value [mol/m^3]."""
        self._check_open(name)
        held = _Held(name, self._species(species), np.asarray(facets, dtype=np.int64))
        self._held.append(held)
        return held

    def set_held(self, held, value) -> None:
        held.value = float(value)
        self._dirty = True

    def set_rate(self, term, value) -> None:
        """Rate of a ConstantTerm (time-dependent sources and fluxes)."""
        term.rate = float(value)
        self._dirty = True

    def set_electrode_density(self, term, density) -> None:
        """Current density [A/m^2] of an ElectrodeFlux that is not coupled."""
        term.set_density(density)
        self._dirty = True

    def _set_electrode_current(self, density) -> None:
        self._require_built()
        if density.shape != (self.mesh.n_edges,):
            raise ValueError(f'{self.label}: the electrode current needs one value per mesh edge '
                             f'({self.mesh.n_edges}), got shape {density.shape}')
        for term in self.terms:
            if isinstance(term, ElectrodeFlux) and term.coupled:
                domain = self.domains[term.species[0]]
                facets = self.surface_facets(term.name, term.species[0], term.facets)
                if not np.isfinite(density[facets]).all():
                    raise ValueError(f"{self.label}: electrode_flux '{term.name}' selects a surface where the coupled "
                                     'electric currents have no electrode reaction: select the same faces or objects')
                term.set_current(domain.nodal_facet_weights(facets, density[facets])[term.nodes])
        self._dirty = True

    def add_outflow(self, name, species, facets) -> _Outflow:
        """Mesh edges through which the flow leaves, for the species (indices)."""
        self._check_open(name)
        outflow = _Outflow(name, [self._species(index) for index in species], np.asarray(facets, dtype=np.int64))
        self._outflows.append(outflow)
        return outflow

    def add_record(self, record):
        self.records.append(record)
        return record

    def _species(self, species) -> int:
        if not 0 <= int(species) < self.n_species:
            raise ValueError(f'{self.label}: species {int(species) + 1} is not one of 1..{self.n_species}')
        return int(species)

    def _mask(self, mask) -> np.ndarray:
        mask = np.asarray(to_host(mask), dtype=bool).reshape(-1)
        if mask.shape != (self.mesh.n_elements,):
            raise ValueError(f'{self.label}: element mask of {mask.size} entries, expected {self.mesh.n_elements}')
        return mask

    def _check_open(self, what) -> None:
        if self.domains is not None:
            raise RuntimeError(f"{self.label}: '{what}' added after finalize")

    def _require_built(self) -> None:
        if self.domains is None:
            raise RuntimeError(f'{self.label}: not finalized')

    def _transport_changed(self) -> None:
        self._transport_stale = self._dirty = True

    # --- build ----------------------------------------------------------------
    def _build_domains(self) -> None:
        mesh, count = self.mesh, self.mesh.n_elements
        window = np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        diffusivity = np.zeros((self.n_species, count))
        initial = np.zeros((self.n_species, count, 3))
        self.charges = np.zeros(self.n_species)
        for name, index, mask, value, charge, start in self._species_inputs:   # later features win
            mask = mask & window
            values = np.broadcast_to(np.asarray(to_host(value), dtype=np.float64), (count,))
            if not (np.isfinite(values[mask]).all() and (values[mask] > 0.0).all()):
                raise ValueError(f"{self.label}: the diffusivity of '{name}' must be > 0")
            diffusivity[index, mask] = values[mask]
            initial[index, mask] = start[mask]
            self.charges[index] = charge
        for index in range(self.n_species):
            charges = {entry[4] for entry in self._species_inputs if entry[1] == index}
            if len(charges) > 1:
                raise ValueError(f'{self.label}: species {index + 1} has several charge numbers {sorted(charges)}')
            if not diffusivity[index].any():
                raise ValueError(f'{self.label}: species {index + 1} has no element to be in (add a species feature)')
        self.domains = [SpeciesDomain(mesh, values, self.axisymmetric) for values in diffusivity]
        self._maps = [lagrange_dofs(mesh, 1, elements=domain.elements) for domain in self.domains]
        self.ids = np.full((self.n_species, mesh.n_points), -1, dtype=np.int64)
        total = 0
        self._slices = []
        for index, domain in enumerate(self.domains):
            self.ids[index, domain.nodes] = np.arange(total, total + len(domain.nodes))
            self._slices.append(slice(total, total + len(domain.nodes)))
            total += len(domain.nodes)
        self.n_unknowns = total
        self.values = np.concatenate([domain.nodal_mean(initial[index])[domain.nodes]
                                      for index, domain in enumerate(self.domains)])
        self._volumes = np.concatenate([domain.volumes[domain.nodes] for domain in self.domains])
        if (self._volumes <= 0.0).any():
            raise ValueError(f'{self.label}: a mesh node has no volume')

    def surface_facets(self, name, species, facets) -> np.ndarray:
        """The mesh edges of a boundary feature on the surface of the species' domain (exactly one side in it)."""
        sides = self.domains[species].facet_sides(facets).sum(axis=1)
        if (sides == 2).any():
            raise ValueError(f"{self.label}: '{name}' selects a surface inside the domain of species {species + 1} (it "
                             'can go to both sides): select an outer face, or the outline of a body the species is not '
                             'in')
        facets = facets[sides == 1]
        if not facets.size:
            raise ValueError(f"{self.label}: '{name}' selects no surface of the domain of species {species + 1}")
        return facets

    def _place_boundaries(self) -> None:
        """Held and outflow nodes; two of them on one edge, or a surface law on a held or outflow edge, is an error."""
        points = self.mesh.n_points
        self._held_owner = np.full((self.n_species, points), -1, dtype=np.int64)
        self._outflow_owner = np.full((self.n_species, points), -1, dtype=np.int64)
        self._outflow_facets = [np.zeros(0, dtype=np.int64)] * self.n_species
        taken = [dict() for _ in range(self.n_species)]   # species -> {mesh edge: feature}
        for owners, features in ((self._held_owner, self._held), (self._outflow_owner, self._outflows)):
            for position, feature in enumerate(features):
                for species in ((feature.species,) if isinstance(feature, _Held) else feature.species):
                    facets = self.surface_facets(feature.name, species, feature.facets)
                    self._claim(taken[species], feature.name, species, facets)
                    owners[species, np.asarray(self.mesh.edges)[facets].ravel()] = position
                    if isinstance(feature, _Outflow):
                        self._outflow_facets[species] = np.concatenate([self._outflow_facets[species], facets])
        for term in self.terms:
            if getattr(term, 'facets', None) is None:
                continue
            for species in term.species:
                facets = self.surface_facets(term.name, species, term.facets)
                for other in {taken[species].get(int(facet)) for facet in facets} - {None}:
                    raise ValueError(f"{self.label}: '{term.name}' and '{other}' act on the same surface for species "
                                     f'{species + 1}: a held or outflow surface takes no other law')
        for position, held in enumerate(self._held):
            held.nodes = np.flatnonzero(self._held_owner[held.species] == position)
        self._outflow_owner[self._held_owner >= 0] = -1
        for position, outflow in enumerate(self._outflows):
            outflow.nodes = {species: np.flatnonzero(self._outflow_owner[species] == position)
                             for species in outflow.species}

    def _claim(self, taken, name, species, facets) -> None:
        for facet in facets.tolist():
            if facet in taken:
                raise ValueError(f"{self.label}: '{taken[facet]}' and '{name}' both set the same surface for species "
                                 f'{species + 1}')
            taken[facet] = name

    def _place_terms(self) -> None:
        """Nodes and box shares of the terms: a volume term acts where every species it involves can be."""
        for term in self.terms:
            if getattr(term, 'facets', None) is not None:
                facets = self.surface_facets(term.name, term.species[0], term.facets)
                for species in term.species[1:]:
                    if not np.array_equal(facets, self.surface_facets(term.name, species, term.facets)):
                        raise ValueError(f"{self.label}: '{term.name}' needs a surface that species "
                                         f"{' and '.join(str(index + 1) for index in term.species)} both reach")
                weights = self.domains[term.species[0]].nodal_facet_weights(facets)
            else:
                weights = self._common_volumes(term)
            nodes = np.flatnonzero(weights > 0.0)
            term.place(nodes, weights[nodes])
            term.unknowns = self.ids[list(term.species)][:, nodes].T   # (k, q)

    def _common_volumes(self, term) -> np.ndarray:
        """Box volumes of the elements where a volume term acts: its mask where its reactants can be."""
        leading = getattr(term, 'reactants', term.species)
        mask = self._mask(term.mask).copy()
        for species in leading:
            mask &= self.domains[species].active
        if not mask.any():
            raise ValueError(f"{self.label}: '{term.name}' selects no element where species "
                             f"{' and '.join(str(index + 1) for index in leading)} can be")
        for species in term.species:
            if (mask & ~self.domains[species].active).any():
                raise ValueError(f"{self.label}: '{term.name}' changes species {species + 1} in elements where it "
                                 'cannot be: give it a diffusivity there')
        return self.domains[leading[0]].box_volumes(mask)

    def _build_pattern(self) -> None:
        """Unknown pairs of the edges, the free set and the CSR pattern (edges, the diagonal, multi-species terms)."""
        self._first, self._second = (
            np.concatenate([self.ids[index][domain.ends[:, side]] for index, domain in enumerate(self.domains)])
            for side in (0, 1))
        stops = np.cumsum([0] + [len(domain.edges) for domain in self.domains])
        self._edge_slices = [slice(start, stop) for start, stop in zip(stops[:-1], stops[1:])]
        self._held_unknowns = np.concatenate([self.ids[held.species][held.nodes] for held in self._held]
                                             or [np.zeros(0, dtype=np.int64)])
        self.free = np.ones(self.n_unknowns, dtype=bool)
        self.free[self._held_unknowns] = False
        if not self.free.any():
            raise ValueError(f'{self.label}: every node holds a concentration, nothing is left to solve')
        self._coupled_terms = [term for term in self.terms if len(term.species) > 1]
        groups = [np.stack([self._first, self._second], axis=1), np.arange(self.n_unknowns)[:, None]]
        self.pattern = FixedPatternCsr(self.n_unknowns, groups + [term.unknowns for term in self._coupled_terms],
                                       free=self.free)
        self.nonlinear = any(term.nonlinear for term in self.terms)

    # --- transport ------------------------------------------------------------
    def _refresh_transport(self) -> None:
        """Edge coefficients a, b and nodal outflow of every species for the present velocity and potential."""
        if not self._transport_stale:
            return
        forward, backward, outflows = [], [], []
        balances, worst = {}, 0.0
        thermal = GAS_CONSTANT * self.temperature / FARADAY
        self.cell_peclet = max(domain.cell_peclet(self.velocity) for domain in self.domains)
        for index, domain in enumerate(self.domains):
            open_nodes = (self._held_owner[index] >= 0) | (self._outflow_owner[index] >= 0)
            key = (domain.active.tobytes(), open_nodes.tobytes())
            if key not in balances:   # species that share domain and open surfaces share the corrected flow
                balances[key] = domain.balanced_flow(self.velocity, open_nodes, self._factorize_balance)
            balance = balances[key]
            worst = max(worst, balance.correction)
            charge = self.charges[index] / thermal
            drift = charge * domain.edge_differences(self.potential)
            a, b = fitted_coefficients(domain.diffusion, balance.flow, drift)
            leaving = np.where(self._outflow_owner[index] >= 0, balance.outflow, 0.0)
            if charge and self._outflow_facets[index].size:
                led_out = -charge * domain.drift_outflow(self._outflow_facets[index], self.potential)
                leaving += np.where(self._outflow_owner[index] >= 0, np.maximum(led_out, 0.0), 0.0)
            forward.append(a)
            backward.append(b)
            outflows.append(leaving[domain.nodes])
        self._forward, self._backward = np.concatenate(forward), np.concatenate(backward)
        self._outflow = np.concatenate(outflows)
        self.velocity_correction = worst
        self._transport_stale = False
        self._transport_revision += 1
        if worst > _CORRECTION_WARNING:
            self._warn_once('correction', f'the velocity does not conserve volume in the domain of the species: '
                                          f'{100.0 * worst:.3g} % of the flow was changed to balance it. Give every '
                                          'surface the flow passes a held concentration or an outflow, use a finer '
                                          'flow mesh, or correct the prescribed velocity')

    def _factorize_balance(self, matrix):
        self.counters['flow_balances'] += 1
        return self.linear_solver.factorize_host(matrix, real=True)

    # --- solve ----------------------------------------------------------------
    def _write_held(self) -> None:
        for held in self._held:
            self.values[self.ids[held.species][held.nodes]] = held.value

    def _residual(self, values, previous, dt) -> np.ndarray:
        """(n_unknowns,) of the module comment; at held unknowns: the amount per time entering through them."""
        exchange = self._forward * values[self._first] - self._backward * values[self._second]
        result = (np.bincount(self._first, weights=exchange, minlength=self.n_unknowns)
                  - np.bincount(self._second, weights=exchange, minlength=self.n_unknowns))
        result += self._outflow * values
        if math.isfinite(dt):
            result += self._volumes * (values - previous) / dt
        for term in self.terms:
            result -= np.bincount(term.unknowns.ravel(), weights=term.gain(values[term.unknowns], dt).ravel(),
                                  minlength=self.n_unknowns)
        return result

    def _jacobian(self, values, dt):
        """Free-unknown CSR of the derivative of _residual."""
        data = self.pattern.zeros()
        a, b = self._forward, self._backward
        self.pattern.add(data, 0, np.stack([np.stack([a, -b], axis=1), np.stack([-a, b], axis=1)], axis=1))
        diagonal = self._outflow + (self._volumes / dt if math.isfinite(dt) else 0.0)
        coupled = 2
        for term in self.terms:
            slope = term.slope(values[term.unknowns], dt)
            if len(term.species) > 1:
                if slope is not None:
                    self.pattern.add(data, coupled, -slope)
                coupled += 1
            elif slope is not None:
                diagonal = diagonal - np.bincount(term.unknowns[:, 0], weights=slope[:, 0, 0],
                                                  minlength=self.n_unknowns)
        self.pattern.add(data, 1, diagonal[:, None, None])
        return self.pattern.reduced(data)

    def _factorize(self, values, dt) -> None:
        """Factor of the Jacobian, kept for a linear problem while its inputs stay."""
        key = None if self.nonlinear else (dt, self._transport_revision,
                                           tuple(term.matrix_revision for term in self.terms))
        if key is not None and key == self._factor_key:
            return
        matrix = self._jacobian(values, dt)
        previous, self._factor, self._factor_key = self._factor, None, None
        try:
            self._factor = self.linear_solver.factorize_host(matrix, real=True, previous=previous)
        except RuntimeError as error:
            raise RuntimeError(f'{self.label}: the factorisation failed ({error})'
                               + ('' if math.isfinite(dt) else f': {_NOT_UNIQUE_TEXT}')) from error
        self.counters['factorizations'] += 1
        self._factor_key = key
        if not math.isfinite(dt):   # a singular matrix often factorises with a pivot of round-off size
            known = np.ones(matrix.shape[0])
            deviation = np.abs(self._solve(matrix @ known) - known).max()
            if not deviation <= _SINGULAR_DEVIATION:
                raise RuntimeError(f'{self.label}: {_NOT_UNIQUE_TEXT}')

    def _solve(self, right_side) -> np.ndarray:
        self.counters['linear_solves'] += 1
        return np.asarray(self._factor.solve_host(right_side), dtype=np.float64).reshape(-1)

    def _newton(self, previous, dt) -> None:
        for _ in range(self.max_iterations):
            residual = self._residual(self.values, previous, dt)
            self._factorize(self.values, dt)
            change = np.zeros(self.n_unknowns)
            change[self.free] = -self._solve(residual[self.free])
            if not np.isfinite(change).all():
                raise FloatingPointError(f'{self.label}: the linear solve gave values that are not finite at t = '
                                         f'{self.time:.6g} s')
            self.values += change
            self.counters['newton_iterations'] += 1
            if not self.nonlinear or all(
                    np.abs(change[part]).max() <= self.tolerance * np.abs(self.values[part]).max()
                    for part in self._slices):
                return
        raise RuntimeError(f'{self.label}: Newton did not converge in {self.max_iterations} iterations at t = '
                           f'{self.time:.6g} s: '
                           + ('take a shorter time_step' if math.isfinite(dt) else
                              'start nearer the steady state (initial concentrations) or use a time_dependent study'))

    def _advance(self, dt) -> None:
        previous = self.values.copy()
        self._refresh_transport()
        self._write_held()
        self._newton(previous, dt)
        self._book(previous, dt)

    def _steady(self, time) -> None:
        self.time = time
        self._refresh_transport()
        self._write_held()
        self._newton(self.values, math.inf)
        self._book(self.values, math.inf)
        self._dirty = False

    def _book(self, previous, dt) -> None:
        """Accept the solution: term states, inflow per boundary feature, balance per species, warnings, fields."""
        entering = self._residual(self.values, previous, dt)
        inflows, factor = {}, self.volume_factor
        rates = np.zeros((3, self.n_species))   # entering, produced, magnitudes
        for held in self._held:
            unknowns = self.ids[held.species][held.nodes]
            inflows.setdefault(held.name, {})[held.species] = factor * float(entering[unknowns].sum())
            rates[0, held.species] += entering[unknowns].sum()
            rates[2, held.species] += np.abs(entering[unknowns]).sum()
        for outflow in self._outflows:
            for species, nodes in outflow.nodes.items():
                unknowns = self.ids[species][nodes]
                leaving = self._outflow[unknowns] * self.values[unknowns]
                inflows.setdefault(outflow.name, {})[species] = -factor * float(leaving.sum())
                rates[0, species] -= leaving.sum()
                rates[2, species] += np.abs(leaving).sum()
        for term in self.terms:
            values = self.values[term.unknowns]
            term.accept(values, dt)
            for species, gain in zip(term.species, term.last_gain):
                rates[2, species] += abs(gain)
                if term.kind == BOUNDARY:
                    inflows.setdefault(term.name, {})[species] = factor * float(gain)
                    rates[0, species] += gain
                elif term.kind != STORAGE:
                    rates[1, species] += gain
        exchange = np.abs(self._forward * self.values[self._first])
        rates[2] += _EXCHANGE_SHARE * np.array([exchange[part].sum() for part in self._edge_slices])
        span = dt if math.isfinite(dt) else 1.0
        if not math.isfinite(dt):   # a steady state has a balance of rates, not a history
            self._entered[:] = self._produced[:] = self._throughput[:] = 0.0
        self._entered += span * rates[0]
        self._produced += span * rates[1]
        self._throughput += span * rates[2]
        self.inflows = inflows
        self.n_solves += 1
        self._check_signs()
        self._publish()

    def _check_signs(self) -> None:
        for index, part in enumerate(self._slices):
            values = self.values[part]
            lowest = float(values.min())
            if lowest < -_NEGATIVE_SHARE * float(np.abs(values).max()):
                edges = self.domains[index].negative_edges
                self._warn_once(f'negative {index}',
                                f'species {index + 1} falls to {lowest:.4g} mol/m^3 at t = {self.time:.6g} s: a sink '
                                'that does not depend on the concentration takes more than there is'
                                + (f', or the mesh has obtuse triangles at a surface ({edges} edges): refine or '
                                   'smooth it' if edges else ''))

    def _warn_once(self, key, text) -> None:
        if key not in self.__dict__.setdefault('_warned', set()):
            self._warned.add(key)
            self.runtime_warnings.append(f'{self.label}: {text}')

    # --- results --------------------------------------------------------------
    def concentration(self, species) -> np.ndarray:
        """Host (n_points,) nodal concentration [mol/m^3], 0 where the species cannot go."""
        result = np.zeros(self.mesh.n_points)
        result[self.domains[species].nodes] = self.values[self._slices[species]]
        return result

    def amount(self, species) -> float:
        """Dissolved amount [mol; planar mol/m]."""
        part = self._slices[species]
        return float(self._volumes[part] @ self.values[part]) * self.volume_factor

    def _bound(self, species) -> float:
        return self.volume_factor * sum(term.bound_amount(species) for term in self.terms)

    def _publish(self) -> None:
        triangles = self.mesh.triangles
        self.fields = {}
        for index, domain in enumerate(self.domains):
            means = np.where(domain.active, self.concentration(index)[triangles].mean(axis=1), 0.0)
            self.fields[CONCENTRATIONS[index]] = self.xp.asarray(means, dtype=DTYPE)
        for axis, name in enumerate(VELOCITIES):
            self.fields[name] = self.xp.asarray(self.velocity[:, axis], dtype=DTYPE)

    def _record(self, time) -> None:
        for record in self.records:
            record.sample(self, time)

    def scalars(self) -> dict:
        """PhysicsType.scalar_outputs (definition._scalar_outputs)."""
        if self.domains is None or not (self.transient or self.n_solves):
            return {}
        values = {f'amount_{index + 1}': self.amount(index) for index in range(self.n_species)}   # also at the start
        values['smallest_concentration'] = float(self.values.min())
        if self.n_solves:
            values.update(largest_cell_peclet=self.cell_peclet, velocity_correction=self.velocity_correction)
        for name, inflow in self.inflows.items():
            values.update({f'{name}_inflow_{index + 1}': value for index, value in inflow.items()})
        for term in self.terms:
            if isinstance(term, SurfaceBinding):
                bound = term.bound_amount(term.species[0])
                values[f'{term.name}_bound'] = bound * self.volume_factor
                values[f'{term.name}_occupancy'] = bound / (float(term.weights.sum()) * term.sites)
        return values

    def conservation_records(self) -> list:
        """solver_hooks.ConservationSolver: per species, change of the amount (dissolved and bound) since the start =
        inflow + production, over the amounts moved; steady state: the rates."""
        if not self.n_solves:
            return [{'check': 'species_balance', 'skipped': 'not solved'}]
        records, factor = [], self.volume_factor
        for index in range(self.n_species):
            change, scale = 0.0, factor * float(self._throughput[index])
            if self.transient:
                stored = self._amount_start[index] + self._bound_start[index]
                change = self.amount(index) + self._bound(index) - stored
                scale += abs(stored)
            entered, produced = factor * float(self._entered[index]), factor * float(self._produced[index])
            records.append({'check': 'species_balance', 'label': f'species {index + 1}',
                            'residual': abs(change - entered - produced) / scale if scale > 0.0 else 0.0,
                            'terms': {'change': change, 'inflow': entered, 'production': produced}})
        return records

    # --- snapshot solutions (solver_hooks.SolutionStateSolver) ---
    def solution_state(self, materials=False) -> dict:
        return {'values': self.values.copy(), 'velocity': self.velocity.copy(), 'potential': self.potential.copy(),
                'time': self.time, 'terms': [term.solution_state() for term in self.terms]}

    def restore_solution(self, state) -> None:
        """Write a solution_state back (also the start of the next step)."""
        if state['values'].shape != self.values.shape:
            raise ValueError(f'{self.label}: a solution state of another build')
        self.values = state['values'].copy()
        for term, kept in zip(self.terms, state['terms']):
            term.restore_solution(kept)
        self.velocity, self.potential = state['velocity'].copy(), state['potential'].copy()
        self._transport_changed()
        self.time = state['time']
        self._publish()
