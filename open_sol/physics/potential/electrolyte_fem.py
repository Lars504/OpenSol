"""Electrolytes of electrostatics on triangles and tetrahedra (host): ElectrolyteMixin, the ion part of
solver_fem.FEMPotentialMixin (linear media: the loss k (V - V_bulk) of the fem system; add_electrolyte, rho_ion, the
concentrations) and ElectrolyteNewton, the Poisson-Boltzmann solve of the nonlinear media.

Discretisation. The ion charge int rho_ion(V) phi_i is integrated at points of each element:
- P1: the corners with the weights int phi_i (lumped). The ion term of the matrix is diagonal, so it never spoils the
  sign pattern of the stiffness matrix: on meshes without obtuse angles V keeps the maximum principle at any surface
  potential (a consistent mass oscillates in layers thinner than an element), and a uniform charge stays exact.
- P2: the degree-6 rule (12 / 24 inner points, positive weights). P2 has no lumped rule with positive weights (its
  corner weights vanish), so an unresolved layer can still overshoot there.

Iteration. The discrete energy 1/2 V K V - b V + sum w Pi(V), Pi = sum n_i kB T exp(-z_i e (V - V_bulk) / (kB T)), is
strictly convex: one solution. Each round solves (K + sum w k0 phi phi) V = b + sum w (rho0 + k0 V0) phi, rho0 and k0 =
-d rho / dV taken at one potential V0 per point (not necessarily the values of a finite-element function), from the
Debye-Hueckel solve (V0 = V_bulk). The next V0 is V, except where the charge grows away from the bulk value: there
V0 + ln(1 + a |V - V0|) / a (a = |z| e / (kB T) of the growing species), about the potential whose Boltzmann charge is
the linearised one. Plain Newton would take that point to exp(a |V - V0|) times the charge and come back by one thermal
voltage a round. The step differs from Newton's in second order only, so the end is quadratic. Rounds: a gap of G
thermal voltages shrinks by about ln(1 + G) a round, i.e. int_0^P dG / ln(1 + G) = 5, 9, 15 for an electrode at P = 10,
20, 40, plus about 5 for the points that settle after it: far below the default limit of 100, and growing like P / ln P.
The second half of nonlinear_max_iterations, reached only when this fails, is Newton on the potential itself with an
exact line search on the energy, which converges from any start.
nonlinear_tolerance and nonlinear_relaxation mean the same as on rectangular cells: the largest V - V0 in units of the
smallest kB T / (e max |z|), and the fraction of each step taken.

State. V solves the last linearised system, so the charge that balances its reactions to round-off is the linearised
rho0 - k0 (V - V0): it is published as rho_ion (off the Boltzmann value by the square of the tolerance). Not converged:
the last linear solve stays, counted and reported as an unconverged solve."""
import math

import numpy as np

from ...core.constants import DTYPE
from ...core.damped_iteration import DampingSettings
from ...core.iteration_log import IterationStream, active_log
from ...fem.assembly import blocks_csr, scatter_local
from ...fem.diffusion import diagonal_csr
from ...fem.elements import element_geometry, lagrange_basis
from ...fem.elements3d import lagrange_basis_3d, tetrahedron_geometry
from ...fem.quadrature import triangle_rule
from ...fem.quadrature3d import tetrahedron_rule
from .electrolyte import (MAX_BOLTZMANN_EXPONENT, boltzmann_terms, charge_symmetric, species_concentration,
                          thermal_voltage)
from .solver import ionic_medium

LUMPED_DEGREE = 2          # P1 weights int phi_i (x r axisymmetric)
QUADRATIC_DEGREE = 6       # P2 points
WARM_LIMIT = 1.0           # a warm start whose first change exceeds this many thermal voltages starts cold instead
# potential difference over one element [thermal voltages / |z|] above which the layer counts as unresolved, per order:
# at a charged wall |grad V| is about sqrt(2) thermal voltages per local Debye length
RESOLVED_STEP = {1: 1.0, 2: 2.0}
_ANCHOR_LOSS = 1e-300      # loss coefficient marking nonlinear elements: anchors them in the system, adds nothing
_BISECTIONS = 40


class _IonDofs:
    """The dofs of the nonlinear elements in the assembly numbering (kept: fem.assembly keeps the pattern per
    object)."""

    def __init__(self, element_dofs, n_dofs):
        self.element_dofs = element_dofs
        self.n_dofs = n_dofs
        self.rows = np.arange(len(element_dofs))


class ElectrolyteNewton:
    """The nonlinear electrolytes of one FEM potential solver (module docstring). Registers its tangent term as the
    system's extra_operator; `refresh` before each assembly, `solve` instead of the solver's linear solve."""

    def __init__(self, solver, tolerance=1e-6, max_iterations=100, relaxation=1.0):
        system = solver.system
        if system.extra_operator is not None:
            raise RuntimeError(f'{system.label()}: a nonlinear electrolyte needs the extra operator term of the system')
        self.settings = DampingSettings(tolerance, max_iterations, relaxation,
                                        min_relaxation=min(relaxation, DampingSettings.min_relaxation))
        self.solver = solver
        self.system = system
        self.media = []
        self.elements = np.zeros(0, dtype=np.int64)   # nonlinear elements (sorted), no held ones
        self.n_runs = self.n_iterations = self.last_iterations = self.n_unconverged = 0
        self.last_converged = True
        self.last_warning = None
        self.element_charge = None      # int rho_ion per nonlinear element at the last solve [C/m | C, per radian]
        self._rows = []                 # (medium, its rows of `elements`)
        self._basis = None              # (q, n) of the points; None: the points are the P1 corners
        self._products = None           # (q, n n) phi_i phi_j of the points
        self._weights = None            # (m, q)
        self._geometry = None           # the geometry the weights belong to
        self._point = self._charge = self._screening = None   # V0, rho0, k0 (m, q)
        self._growth = (0.0, 0.0)       # |z| e / (kB T) (m, 1) of the species growing with rising / falling V
        self._stale = True              # k0 changed since the last assembly
        self._warm = self._seeded = False
        self._dofs = None
        self._stream = None
        self._warned = set()
        system.extra_operator = self._screening_operator

    def add(self, medium) -> None:
        """Take over a nonlinear IonicMedium (mask_window: host bool per element)."""
        self.media.append(medium)
        self._geometry = self._point = None
        self._warm = False
        self.system.operator_dirty = True

    def seed(self) -> None:
        """Start the next solve from the potential now in system.values."""
        self._seeded = True

    # --- elements and points ---------------------------------------------------------
    def refresh(self) -> None:
        """Elements, points and weights of the present geometry and a linearisation point if there is none (before each
        assembly); raises on what the ion term does not support."""
        solver, system = self.solver, self.system
        label = system.label()
        if solver.infinite is not None:
            raise NotImplementedError(f'{label}: a nonlinear electrolyte beside an infinite-element layer is not '
                                      "supported; use model 'linear' or a BEM exterior")
        if any(condition.sign < 0 for condition, _, _ in solver._periodic):
            for medium in self.media:
                if not charge_symmetric(medium.concentrations, medium.valences, medium.bulk_potential):
                    raise ValueError(f'{label}: an antiperiodic condition with a nonlinear electrolyte needs ions '
                                     'whose charges mirror each other (e.g. 1:1) and bulk_potential 0: otherwise V -> '
                                     '-V does not solve the neighbouring cell')
        blocked = solver._held_elements() | ~system.window_elements
        inside = np.zeros(blocked.size, dtype=bool)
        for medium in self.media:
            inside |= medium.mask_window
        elements = np.flatnonzero(inside & ~blocked)
        if not elements.size:
            raise ValueError(f'{label}: the nonlinear electrolyte covers no free element (only held conductors or '
                             'elements outside the window)')
        geometry = system.geometry if len(solver._axes) == 2 else system.full.mesh
        same = self._point is not None and np.array_equal(elements, self.elements)
        if same and self._geometry is geometry:
            return
        self._rows = []
        for medium in self.media:
            member = medium.mask_window[elements]
            self._rows.append((medium, slice(None) if member.all() else np.flatnonzero(member)))
        self._update_points(geometry, elements)
        self._geometry = geometry
        if not same:
            self.elements = elements
            self._cold_start()

    def _update_points(self, geometry, elements) -> None:
        """Basis values and weights of the points of `elements` (P1: lumped onto the corners)."""
        system = self.system
        degree = LUMPED_DEGREE if system.order == 1 else QUADRATIC_DEGREE
        if len(self.solver._axes) == 3:
            rule = tetrahedron_rule(degree)
            basis = lagrange_basis_3d(system.order, rule.points, gradients=False)[0]
            weights = np.abs(tetrahedron_geometry(geometry, elements).determinant)[:, None] * rule.weights
        else:
            rule = triangle_rule(degree)
            basis = lagrange_basis(system.order, rule.points)[0]
            mapped = element_geometry(geometry, elements, rule.points, system.geometry_order)
            weights = mapped.determinant * rule.weights
            if system.axisymmetric:
                weights = weights * mapped.points[..., 0]
        if system.order == 1:
            self._weights, self._basis, self._products = weights @ basis, None, None
            return
        self._weights, self._basis = weights, np.array(basis)
        self._products = (basis[:, :, None] * basis[:, None, :]).reshape(len(basis), -1)

    def _at_points(self, values) -> np.ndarray:
        """(m, q) values at the points of a full-numbering vector."""
        local = values[self.system.full.element_dofs[self.elements]]
        return local if self._basis is None else local @ self._basis.T

    def _on_dofs(self, density) -> np.ndarray:
        """Full-numbering load int density phi_i of a density at the points."""
        local = self._weights * density
        if self._basis is not None:
            local = local @ self._basis
        return scatter_local(self.system.values.size, self.system.full.element_dofs[self.elements], local)

    # --- ions ----------------------------------------------------------------------------
    def _ions(self, potential) -> tuple:
        """(rho_ion, -d rho_ion / dV) at the points, overlapping media added."""
        charge, screening = np.zeros(potential.shape), np.zeros(potential.shape)
        for medium, rows in self._rows:
            medium_charge, medium_screening = boltzmann_terms(potential[rows], medium.bulk_potential, medium.densities,
                                                              medium.valences, medium.temperature, np)
            charge[rows] += medium_charge
            screening[rows] += medium_screening
        return charge, screening

    def _largest_per_element(self, value) -> np.ndarray:
        """(m, 1) max over the media of each element of value(medium)."""
        result = np.zeros((len(self.elements), 1))
        for medium, rows in self._rows:
            result[rows] = np.maximum(result[rows], value(medium))
        return result

    def _linearise(self, potential) -> None:
        self._point = potential
        self._charge, self._screening = self._ions(potential)
        self._stale = True

    def _cold_start(self) -> None:
        """Linearise at the bulk potential (overlapping media: weighted by their screening): the first solve is the
        Debye-Hueckel one."""
        total, drive = np.zeros((len(self.elements), 1)), np.zeros((len(self.elements), 1))
        for medium, rows in self._rows:
            total[rows] += medium.coefficient
            drive[rows] += medium.coefficient * medium.bulk_potential
        self._warm = False
        self._linearise(np.repeat(drive / total, self._weights.shape[1], axis=1))

    # --- linear solves -------------------------------------------------------------------
    def _screening_operator(self, elements, element_dofs, n_dofs, tensor):
        """FEMDiffusionSystemCommon.extra_operator: sum w k0 phi_i phi_j."""
        positions = np.minimum(np.searchsorted(elements, self.elements), len(elements) - 1)
        if not np.array_equal(elements[positions], self.elements):
            raise RuntimeError(f'{self.system.label()}: an electrolyte element is not in the assembly')
        local = element_dofs[positions]
        weighted = self._weights * self._screening
        self._stale = False
        if self._basis is None:
            return diagonal_csr(scatter_local(n_dofs, local, weighted))
        if self._dofs is None or self._dofs.n_dofs != n_dofs or not np.array_equal(self._dofs.element_dofs, local):
            self._dofs = _IonDofs(local, n_dofs)
        n_local = local.shape[1]
        blocks = (weighted @ self._products).reshape(len(local), n_local, n_local)
        return blocks_csr(self._dofs, self._dofs.rows, blocks)

    def _solve_linear(self) -> np.ndarray:
        """Solve at the present linearisation; returns V - V0 at the points."""
        solver = self.solver
        if self.system.operator_dirty:
            solver.rebuild_operator()
        elif self._stale:
            solver._assemble(solver._tensor)
        solver._linear_solve(self._on_dofs(self._charge + self._screening * self._point))
        return self._at_points(self.system.values) - self._point

    # --- steps ---------------------------------------------------------------------------
    def _limited(self, update) -> np.ndarray:
        """The step of the points for the solved change `update` (module docstring): logarithmic where the Boltzmann
        charge outgrows its tangent, else the change itself."""
        rising, falling = self._growth
        rate = np.where(update > 0.0, rising, falling)
        size = np.abs(update)
        charge, _ = self._ions(self._point + update)
        outgrown = (np.abs(charge - self._charge) > self._screening * size) & (rate > 0.0)
        safe = np.where(outgrown, rate, 1.0)
        return np.where(outgrown, np.sign(update) * np.log1p(safe * size) / safe, update)

    def _line_search(self, difference, update) -> float:
        """Step in (0, 1] minimising the energy along the full-numbering `difference` (`update` at the points) from the
        linearisation point: the root of its derivative, which rises with the step."""
        system = self.system
        assembled = difference[system._full_ids(np.arange(system._matrix.shape[0]))]
        screened = self._screening * update
        quadratic = float(assembled @ (system._matrix @ assembled)) - float((self._weights * screened * update).sum())
        weighted = self._weights * update
        solved = float((weighted * (self._charge - screened)).sum())

        def derivative(step):
            charge, _ = self._ions(self._point + step * update)
            return solved - (1.0 - step) * quadratic - float((weighted * charge).sum())

        if derivative(1.0) <= 0.0:
            return 1.0
        low, high = 0.0, 1.0
        for _ in range(_BISECTIONS):
            middle = 0.5 * (low + high)
            if derivative(middle) <= 0.0:
                low = middle
            else:
                high = middle
        return 0.5 * (low + high)

    # --- solve ---------------------------------------------------------------------------
    def solve(self) -> None:
        """Solve to nonlinear_tolerance; the system then holds V, `element_charge` the ion charge that balances it."""
        system, settings = self.system, self.settings
        if system.operator_dirty:   # new elements / points before anything reads them
            self.solver.rebuild_operator()
        scale = min(thermal_voltage(medium.temperature) / max(abs(valence) for valence in medium.valences)
                    for medium in self.media)
        self._growth = tuple(self._largest_per_element(lambda medium: max(
            (sign * valence for valence, density in zip(medium.valences, medium.densities)
             if density > 0.0 and sign * valence > 0.0), default=0.0) / thermal_voltage(medium.temperature))
            for sign in (-1.0, 1.0))   # species that grow with rising V are the negative ones
        if self._seeded:
            self._linearise(self._at_points(system.values))
            self._warm, self._seeded = True, False
        log = active_log()
        self.n_runs += 1
        self.last_converged = False
        point_rounds = max(int(settings.max_iterations) // 2, 1)
        update = state = None
        change = math.nan
        for iteration in range(1, int(settings.max_iterations) + 1):
            if update is not None:
                if iteration == 2 and self._warm and change > WARM_LIMIT:
                    self._cold_start()
                elif iteration <= point_rounds:
                    self._linearise(self._point + settings.relaxation * self._limited(update))
                elif state is None:   # Newton on V itself from the last solution
                    state = system.values.copy()
                    self._linearise(self._at_points(state))
                else:
                    difference = system.values - state
                    state = state + settings.relaxation * self._line_search(difference, update) * difference
                    self._linearise(self._at_points(state))
            update = self._solve_linear()
            change = float(np.abs(update).max()) / scale
            self.n_iterations += 1
            self.last_iterations = iteration
            if log is not None:
                log.add(self._iteration_stream(), iteration, change)
            if not math.isfinite(change):
                raise FloatingPointError(f'{system.label()}: the solve of the nonlinear electrolyte gave a non-finite '
                                         f'potential in round {iteration}')
            if change <= settings.tolerance:
                self.last_converged = True
                break
        self._warm = self.last_converged
        self.element_charge = (self._weights * (self._charge - self._screening * update)).sum(axis=1)
        if not self.last_converged:
            self.n_unconverged += 1
            self.last_warning = (
                f'{system.label()}: the solve of the nonlinear electrolyte did not converge in {self.last_iterations} '
                f'rounds (last change {change:.2e} of the thermal voltage, tolerance {settings.tolerance:.1e}): the '
                'potential, ion charge and charges shown do NOT satisfy the Boltzmann law. Raise '
                'nonlinear_max_iterations, or nonlinear_tolerance if the change stalls near the accuracy of the '
                'linear solver')
        self._check_clip()
        self._check_resolution()

    def _iteration_stream(self):
        if self._stream is None:
            name = self.solver.name
            self._stream = IterationStream(
                f'{name}/nonlinear', name, 'solving the nonlinear electrolyte (Poisson-Boltzmann) equation',
                'Newton iteration', 'largest potential update (thermal voltages)', tolerance=self.settings.tolerance,
                solve_label='nonlinear solve')
        return self._stream

    # --- checks and output -------------------------------------------------------------------
    def _warn_once(self, kind, text) -> None:
        if kind not in self._warned:
            self._warned.add(kind)
            self.solver.runtime_warnings.append(f"{self.solver.spec.label} '{self.solver.name}': {text}")

    def _check_clip(self) -> None:
        """Warning when a Boltzmann exponent reaches its clip."""
        potential = self._at_points(self.system.values)
        reach = max(float(np.abs(potential[rows] - medium.bulk_potential).max()) / thermal_voltage(medium.temperature)
                    * max(abs(valence) for valence in medium.valences) for medium, rows in self._rows)
        if reach >= MAX_BOLTZMANN_EXPONENT:
            self._warn_once('clip', (
                f'|z (V - V_bulk)| / V_T reaches {reach:.3g} in a nonlinear electrolyte; the Boltzmann factor is '
                f'clipped at exp({MAX_BOLTZMANN_EXPONENT:g}) there, so rho_ion and the ion concentrations are capped '
                '(point ions are unphysical far below this)'))

    def _check_resolution(self) -> None:
        """Warning when V changes by more than RESOLVED_STEP thermal voltages over an element longer than its local
        Debye length sqrt(eps / k(V)) (the layer thickness at a charged surface): boundary-layer elements, thin across
        the layer only, pass."""
        solver, system = self.solver, self.system
        local = system.values[system.full.element_dofs[self.elements]]
        rate = self._largest_per_element(lambda medium: max(abs(valence) for valence in medium.valences)
                                         / thermal_voltage(medium.temperature))[:, 0]
        step = rate * (local.max(axis=1) - local.min(axis=1))
        limit = RESOLVED_STEP[system.order]
        steep = np.flatnonzero(step > limit)
        if not steep.size:
            return
        permittivity = np.trace(solver._tensor[self.elements[steep]], axis1=1, axis2=2) / len(solver._axes)
        layer = np.sqrt(permittivity / self._ions(local)[1][steep].max(axis=1))
        corners = self._geometry.points[solver._element_nodes()[self.elements[steep]]]
        length = np.max([np.linalg.norm(corners - np.roll(corners, shift, axis=1), axis=2).max(axis=1)
                         for shift in (1, 2)], axis=0)
        unresolved = length > layer
        if not unresolved.any():
            return
        worst = int(np.argmax(np.where(unresolved, step[steep], 0.0)))
        where = ', '.join(f'{value:.4g}' for value in corners[worst].mean(axis=0))
        self._warn_once('resolution', (
            f'{int(unresolved.sum()):,} electrolyte elements do not resolve the ion layer: V changes by up to '
            f'{step[steep][worst]:.3g} thermal voltages / |z| over one element (at ({where}) m, {length[worst]:.3g} m '
            f'long, where the layer is only {layer[worst]:.3g} m thick); surface and ion charges are inaccurate '
            f'there. Refine at the charged surfaces until that is below {limit:g} (boundary layers on triangles)'))

    def add_charge_density(self, density, measure) -> None:
        """density [C/m^3] per element += the mean ion charge of the last solve (measure: element_integrals)."""
        density[self.elements] += self.element_charge / measure[self.elements]

    def add_concentration(self, total, medium, species_index) -> None:
        """total [mol/L] per element += the element mean c exp(-z e (V - V_bulk) / (kB T)) of one species."""
        rows = next(rows for kept, rows in self._rows if kept is medium)
        potential = self._at_points(self.system.values)[rows]
        concentration = species_concentration(potential, medium.bulk_potential, medium.concentrations[species_index],
                                              medium.valences[species_index], medium.temperature, medium.model, np)
        weights = self._weights[rows]
        total[self.elements[rows]] += (weights * concentration).sum(axis=1) / weights.sum(axis=1)

    def work_counters(self) -> dict:
        """The counter names of core.damped_iteration (rectangular cells)."""
        return {'nonlinear_runs': self.n_runs, 'nonlinear_iterations': self.n_iterations,
                'nonlinear_unconverged': self.n_unconverged}


class ElectrolyteMixin:
    """Electrolytes of FEMPotentialMixin (electrostatics, both element meshes): ion species on element masks, none on
    held elements, overlapping ones add. Linear media join the system's loss term, nonlinear ones electrolyte_newton.
    The host class gives _solved_elements() and mean_relative_permittivity(mask)."""

    electrolyte_newton = None   # ElectrolyteNewton of the nonlinear media, None without

    def _init_electrolytes(self, nonlinear_tolerance=1e-6, nonlinear_max_iterations=100,
                           nonlinear_relaxation=1.0) -> None:
        """Before prepare(); the settings as solver.PotentialPhysics takes them."""
        self.electrolytes = []   # ElectrolyteRegions of add_electrolyte_region, reported by scalars()
        self.ionic_media = []    # IonicMedium per add_electrolyte, mask_window = host bool per element
        self._mean_potential = None   # element mean V of the last solve (linear media)
        self._nonlinear_settings = (nonlinear_tolerance, nonlinear_max_iterations, nonlinear_relaxation)

    def add_electrolyte(self, mask, concentrations, valences, temperature: float = 298.15,
                        bulk_potential: float = 0.0, model: str = 'linear'):
        """Ion species on the masked elements, none on held ones, overlapping electrolytes add: 'linear' the
        Debye-Hueckel loss k (V - V_bulk), 'nonlinear' the Boltzmann charge (ElectrolyteNewton). Returns the
        IonicMedium."""
        label = f"{self.spec.label} '{self.name}'"
        if not self.spec.with_ions:
            raise ValueError(f'{label} has no electrolytes (electrostatics only)')
        if model not in ('linear', 'nonlinear'):
            raise ValueError(f"{label}: electrolyte model must be 'linear' or 'nonlinear', got {model!r}")
        medium = ionic_medium(self.element_mask(mask).copy(), model, concentrations, valences, temperature,
                              bulk_potential)
        if model == 'nonlinear' and medium.coefficient > 0.0:   # no ions at all: no term
            if self.field_law_newton is not None:
                raise NotImplementedError(f'{label}: a nonlinear electrolyte beside a material whose eps_dc depends on '
                                          'the field is not supported (two nested nonlinear solves)')
            if self.electrolyte_newton is None:
                self.electrolyte_newton = ElectrolyteNewton(self, *self._nonlinear_settings)
            self.electrolyte_newton.add(medium)
        self.ionic_media.append(medium)
        self.system.operator_dirty = True
        return medium

    def add_electrolyte_region(self, region):
        """Keep an electrolyte feature's ElectrolyteRegion for scalars(); returns it."""
        self.electrolytes.append(region)
        return region

    @property
    def nonlinear(self) -> bool:
        """A nonlinear electrolyte is solved (terminal matrices refuse it)."""
        return self.electrolyte_newton is not None

    @property
    def ion_species_count(self) -> int:
        """Longest species list of the electrolytes (0 without one): the renderer lists c_ion_1 .. up to it."""
        return max((len(medium.valences) for medium in self.ionic_media), default=0)

    def _held_elements(self) -> np.ndarray:
        """Host bool per element of every held region and tied electrode (terminals: ion-free conductors)."""
        held = np.zeros(self.system.mesh.n_elements, dtype=bool)
        for mask, _, _ in self.system.held:
            held |= mask
        for region in self.drive_regions:
            if region.elements is not None:
                held |= region.elements
        return held

    def _ionic_loss(self) -> tuple:
        """(k, k V_bulk) per element summed over the linear electrolytes, 0 on held elements."""
        count = self.system.mesh.n_elements
        coefficient, drive = np.zeros(count), np.zeros(count)
        for medium in self.ionic_media:
            if medium.model == 'linear':
                coefficient += np.where(medium.mask_window, medium.coefficient, 0.0)
                drive += np.where(medium.mask_window, medium.coefficient * medium.bulk_potential, 0.0)
        held = self._held_elements()
        coefficient[held] = 0.0
        drive[held] = 0.0
        return coefficient, drive

    def _set_ionic_loss(self) -> None:
        """Before each assembly: the system's whole loss term from the linear media and the current held regions (the
        nonlinear elements marked, so they count as anchored), and the points of the nonlinear ones."""
        if not self.ionic_media:
            return
        coefficient, drive = self._ionic_loss()
        if self.electrolyte_newton is not None:
            self.electrolyte_newton.refresh()
            elements = self.electrolyte_newton.elements
            coefficient[elements] = np.maximum(coefficient[elements], _ANCHOR_LOSS)
        self.system.loss_coefficient = coefficient
        self.system.loss_drive = drive

    def ion_concentration(self, species_index: int) -> np.ndarray:
        """Host float64 concentration [mol/L] per element of species `species_index` (0-based) of every electrolyte
        (element means; linear: at the element mean V, the same); 0 on held and unsolved elements and without ions."""
        total = np.zeros(self.system.mesh.n_elements)
        if self.system.n_solves == 0:
            return total
        for medium in self.ionic_media:
            if species_index >= len(medium.valences):
                continue
            if medium.model == 'nonlinear':
                if medium.coefficient > 0.0:
                    self.electrolyte_newton.add_concentration(total, medium, species_index)
                continue
            concentration = species_concentration(
                self._mean_potential, medium.bulk_potential, medium.concentrations[species_index],
                medium.valences[species_index], medium.temperature, medium.model, np)
            total += np.where(medium.mask_window, concentration, 0.0)
        total[self._held_elements() | ~self._solved_elements()] = 0.0
        return total

    def _ion_charge_density(self, measure, mean_potential) -> np.ndarray:
        """Host float64 rho_ion [C/m^3] per element of the last solve: its integral is minus the sum of every held
        charge, source and boundary flux (the reactions see the same terms)."""
        coefficient, drive = self._ionic_loss()
        density = np.where(measure > 0.0, drive - coefficient * mean_potential, 0.0)
        if self.electrolyte_newton is not None:
            self.electrolyte_newton.add_charge_density(density, measure)
        return density

    def _publish_ions(self, measure, mean_potential) -> None:
        if self.ionic_media:
            self._mean_potential = mean_potential
            self.fields['rho_ion'][...] = self.xp.asarray(self._ion_charge_density(measure, mean_potential),
                                                          dtype=DTYPE)
