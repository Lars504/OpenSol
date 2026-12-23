"""ElectrostaticBias: a solid (triangles, tetrahedra) deflected by the field of an electrode at a bias voltage, solved
without a separate moving mesh or coupling loop: the equilibrium up to and past pull-in, the electrostatic stiffness of
the vibration pencils, the drive and the current of an alternating voltage, the release from a stop, and the force in
time (feature electrostatic_transducer; study electrostatic_pull_in)."""
# Energy: U(X, V) = 1/2 int grad phi . eps grad phi of the electrostatics physics on its mesh with the vertices moved
# by d = S T u: T the trace of the solid's displacement on its vertices (fem.mesh_extension.BodyTrace), S the extension
# into the gap (MeshExtension). The nodal force of the field is the exact derivative of that discrete energy at fixed
# electrode voltages, F = +(S T)^T dU/dX (fem.shape_derivative), so
#   K u = f + F(u, V),   F(u, V) = f_00 + 2 V f_01 + V^2 f_11   (phi = phi_0 + V phi_1, potential.electrode_field).
# Equilibrium at a given deflection q = m . u of a control point: at every iterate the fields are solved on the mesh of
# the current u, the voltage follows from the quadratic m . K^-1 (f + F(V)) = q and u from it. V(q) is single-valued
# through the fold, so pull-in is its first maximum, and the iteration converges there (at a fixed voltage it stalls).
# Small signals about the equilibrium:
#   K_t = K (+ K_sigma, or K_T) - K_e,  K_e = P^T [U_XX - U_Xphi K_phi^-1 U_phiX] P,  P = S T   (constant voltage)
#   K_t + eta eta^T / C_0               (electrode disconnected: constant charge)
#   eta = dF/dV = dQ/du = 2 (f_01 + V f_11);  charge change q = C_0 v + eta . u, current i = j omega q (exp(+j omega t))
# K_e is dense over the vertices that feel the field. A softening gap has K_e > 0 (parallel plates: eps A V^2 / h^3).
import math
from dataclasses import dataclass, field

import numpy as np

from ...core.model_check import model_check_of
from ...fem.fixed_pattern import free_restriction
from ...fem.mesh_extension import BodyTrace, MeshExtension
from ...fem.shape_derivative import FieldElements, InvertedElements

CONSTANT_VOLTAGE, CONSTANT_CHARGE = SMALL_SIGNALS = ('constant_voltage', 'constant_charge')
STATE_TOLERANCE = 1e-7      # largest displacement change of the last iteration / electrostatic displacement
MAX_ITERATIONS = 60
VOLTAGE_TOLERANCE = 1e-7    # relative, of the equilibrium at the bias voltage
MAX_FORCE_DOFS = 6000       # dense K_e block above this: refused (override), 8 n^2 bytes three times over
_INERT_FIELD = 1e-5         # solid elements below this x the largest field carry no force (a conductor's inside)
_FOLD_STEPS = 4             # parabolic refinements of an extremum of the curve
_FOLD_RATIO = 4.0 / 27.0    # largest x (1 - x)^2 of parallel plates, at x = 1/3
_BLOCK_VALUES = 8_000_000   # float64 values of one block of K_e columns
# contact force of the release path / electrostatic force at the first touch
_CONTACT_FORCES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
_CONTACT_SLACK = 1e-8       # x the stop distance: contact conditions
_DYNAMIC_ITERATIONS = 25


class NoEquilibrium(RuntimeError):
    """No equilibrium of the wanted kind (above pull-in, a closed gap, an iteration that does not settle)."""


@dataclass(eq=False)
class BiasPoint:
    """One equilibrium: signed voltage [V], control deflection q [m] from the unbiased state, electrode charge and
    capacitance and the summed force along the control direction (whole device, x the planar thickness), the solid's
    flat displacement, its electrostatic load and the vertex displacements of the mesh."""
    voltage: float
    deflection: float
    charge: float
    capacitance: float
    force: float
    displacement: np.ndarray
    load: np.ndarray
    mesh: np.ndarray
    iterations: int = 0
    transduction: np.ndarray = None   # eta on the solid's dofs (drawn half, per metre in 2D)
    drawn_capacitance: float = 0.0    # C_0 beside it
    contact_force: float = 0.0        # total force of the stop (drawn half) on the release path


@dataclass(eq=False)
class PullInCurve:
    """Equilibrium points in the order of the deflection; fold: the pull-in point (None: none in the range); release:
    voltage at which a solid held against the stop comes free (NaN: no stop, or not found: text in warnings)."""
    points: list
    fold: BiasPoint = None
    release_voltage: float = math.nan
    release_deflection: float = math.nan
    warnings: list = field(default_factory=list)
    moved: tuple = ()                 # physics solved along (the electrostatics)
    unit: str = 'F'

    def summary(self) -> str:
        """Log line of the curve."""
        fold = 'no pull-in in the range' if self.fold is None else (
            f'pull-in at {self.fold.voltage:.6g} V, deflection {self.fold.deflection:.4g} m, C = '
            f'{self.fold.capacitance:.4g} {self.unit}')
        release = '' if math.isnan(self.release_voltage) else f'; release at {self.release_voltage:.6g} V'
        iterations = sum(point.iterations for point in self.points)
        return f'{len(self.points)} equilibria in {iterations} field iterations: {fold}{release}'

    def labels(self) -> list:
        return [f'V = {point.voltage:.6g} V, deflection = {point.deflection * 1e9:.6g} nm'
                + (' (pull-in)' if point is self.fold else '') for point in self.points]


class _Fields:
    """Loads of one mesh position: the electrode solution and the solid loads f_00, f_01, f_11 (flat)."""

    def __init__(self, mesh, solution, loads, forces):
        self.mesh, self.solution, self.loads, self.forces = mesh, solution, loads, forces

    def load(self, voltage) -> np.ndarray:
        return self.loads[0] + 2.0 * voltage * self.loads[1] + voltage * voltage * self.loads[2]

    def transduction(self, voltage) -> np.ndarray:
        return 2.0 * (self.loads[1] + voltage * self.loads[2])


class ElectrostaticBias:
    """The electrostatic_transducer of one solid; attached as solid.electrostatic_bias."""

    def __init__(self, solid, name, electrostatics, electrode, physics, *, small_signal=CONSTANT_VOLTAGE,
                 ac_voltage=1.0, stop_distance=None, voltage_scale=1.0):
        """physics: the simulation's {name: solver} (read at the first solve, after every physics is built)."""
        if small_signal not in SMALL_SIGNALS:
            raise ValueError(f"electrostatic transducer: small_signal must be one of {', '.join(SMALL_SIGNALS)}, got "
                             f'{small_signal!r}')
        if stop_distance is not None and not stop_distance > 0.0:
            raise ValueError(f'electrostatic transducer: stop_distance must be > 0, got {stop_distance!r}')
        self.solid, self.name = solid, name
        self.electrostatics, self.electrode = electrostatics, electrode
        self._physics = physics
        self.small_signal = small_signal
        self.ac_voltage = 0.0 if small_signal == CONSTANT_CHARGE else float(ac_voltage)
        self.stop_distance = stop_distance
        self.voltage_scale = float(voltage_scale)   # a time_dependent run follows voltage_scale(t)
        self.time = 0.0
        self.field = None              # potential.electrode_field.ElectrodeField
        self._key = None               # (free set of the solid's assembly, permittivity) of the mesh maps
        self._release_maps()
        self.reset()

    def reset(self) -> None:
        """Forget solved states and records and put the electrostatics' mesh back to rest (a rerun)."""
        self._forget_states()
        self.records = []              # (frequency, voltage v, charge change q, eta . u) per solved frequency
        self.history = []              # (t, voltage, deflection, charge, capacitance) per static solve / time step
        self._mechanical_load = None
        if self.field is not None:
            self.field.solver.set_mesh_displacement(None)

    def _forget_states(self) -> None:
        self.state = None              # (with_loads, BiasPoint, _Fields at it) of the last bias solve
        self.curve = None

    def _release_maps(self) -> None:
        for item in (getattr(self, 'extension', None), getattr(self, 'trace', None)):
            if item is not None:
                item.release()
        self.extension = self.trace = self.elements = None

    @property
    def label(self) -> str:
        return f"{self.solid._label()}: electrostatic transducer '{self.name}'"

    @property
    def voltage(self) -> float:
        """Bias voltage [V]: the electrode feature's, x voltage_scale(t)."""
        self._bind()
        return self.field.nominal * self.voltage_scale

    # ---- partner and mesh maps ----
    def _bind(self) -> None:
        if self.field is not None:
            return
        partner = self._physics.get(self.electrostatics)
        if partner is None or not hasattr(partner, 'electrode_field'):
            raise ValueError(f"{self.label}: '{self.electrostatics}' is not an electrostatics physics on a triangle or "
                             'tetrahedron mesh')
        if partner.system.mesh is not self.solid.domain.mesh:
            raise ValueError(f"{self.label}: the electrostatics '{self.electrostatics}' and the solid must share one "
                             'mesh')
        self._refuse_solid()
        self.field = partner.electrode_field(self.electrode)

    def _refuse_solid(self) -> None:
        solid = self.solid
        refused = [text for text, flag in (
            ('an axisymmetric solid', bool(getattr(solid, '_axisymmetric', False))),
            ('generalized plane strain', getattr(solid, 'out_of_plane', '') == 'generalized_plane_strain'),
            ('guided modes', bool(getattr(solid, 'guided', False))),
            ('a piezoelectric solid', bool(getattr(solid, 'piezoelectric', False))),
            ('the mixed formulation', solid.formulation != 'displacement'),
            ('an elastic PML', bool(solid.pml_faces)),
            ('periodic axes', any(solid.periodic))) if flag]
        if refused:
            raise ValueError(f"{self.label} is not available with {', '.join(refused)}")

    def _factorize(self, matrix) -> tuple:
        from ...solvers.sparse_direct import release_factor
        factor = self.solid.system.runtime.factorize_host(matrix, real=True, symmetric=True)
        return factor, release_factor

    def _prepare(self) -> None:
        """Mesh maps of the current assembly: the solid's vertices, the gap elements they move, the traces."""
        self._bind()
        solid = self.solid
        system = solid.system
        if system.operator_dirty:
            solid._assemble()
        static = solid._static_refused()
        if static:
            raise ValueError(f'{self.label}: {static} has no equilibrium under a bias voltage: add supports that stop '
                             'every rigid motion')
        tensor = self.field.tensor()
        if self._key is not None and self._key[0] is system.free and np.array_equal(self._key[1], tensor):
            return
        self._release_maps()
        self._forget_states()
        mesh = solid.domain.mesh
        self.tetrahedral = hasattr(mesh, 'tets')
        self.dimension = 3 if self.tetrahedral else 2
        cells = np.asarray(mesh.tets if self.tetrahedral else mesh.triangles, dtype=np.int64)
        self._cells = cells
        body = np.asarray(solid.solid_elements, dtype=bool)
        gap = self.field.gap_elements()
        outside = gap & ~body
        facets = np.asarray(mesh.faces if self.tetrahedral else mesh.edges, dtype=np.int64)
        pairs = np.asarray(mesh.face_elements if self.tetrahedral else mesh.edge_elements)
        partner = np.where(pairs[:, 1] >= 0, pairs[:, 1], pairs[:, 0])
        shared = pairs[:, 1] >= 0
        between = (body[pairs[:, 0]] & outside[partner]) | (outside[pairs[:, 0]] & body[partner])
        surface = np.flatnonzero(shared & between)
        if not surface.size:
            facet = 'face' if self.tetrahedral else 'edge'
            raise ValueError(f'{self.label}: no {facet} between the solid and elements of the electrostatics that '
                             'carry field (the gap needs a permittivity and no stiffness)')
        self._body_nodes = np.unique(cells[body])
        # solid entity -> dof of the solid's map (2D: compressed, 3D: the full map)
        self._planar = not self.tetrahedral
        if self._planar:
            self._entity_ids = np.asarray(system.dofs.global_ids, dtype=np.int64)
        else:
            self._entity_ids = np.arange(system.n_dofs, dtype=np.int64)
        order = system.order
        self._n_entities = mesh.n_points + (mesh.n_edges if order == 2 else 0)
        dofs = self.field.element_dofs()
        equipotential = self.field.equipotential_dofs()
        n_points = mesh.n_points
        rest = equipotential[:n_points].copy()
        rest |= self._material_boundary(cells, outside, tensor, n_points)
        window = np.asarray(solid._window_elements, dtype=bool)
        self.extension = MeshExtension(mesh, self._body_nodes, outside, body, window, rest, self._factorize)
        # the elements whose energy moves: gap elements with a moving vertex, solid elements that carry field
        moving = self.extension.moving_nodes()
        inert = equipotential[dofs].all(axis=1)
        gap_moving = outside & moving[cells].any(axis=1) & ~inert
        solid_field = self._field_in_solid(body & gap & ~inert, cells, dofs, tensor, mesh)
        chosen = np.flatnonzero(gap_moving | solid_field)
        self.elements = FieldElements(cells[chosen], dofs[chosen], tensor[chosen], self.field.system.order, mesh.points,
                                      self.field.system.full.n_dofs)
        acting = np.zeros(n_points, dtype=bool)
        acting[cells[outside].ravel()] = True
        acting &= self._member(self._body_nodes, n_points)
        acting[cells[solid_field].ravel()] = True
        self._acting = np.flatnonzero(acting)
        self._acting_in_body = np.searchsorted(self._body_nodes, self._acting)
        self.trace = BodyTrace(mesh, order, self._acting, surface, self._factorize)
        # no motion, force or stiffness across the outer faces of the window (MeshExtension.walls)
        self._body_walls = self.extension.walls[self._body_nodes]
        self._acting_walls = self.extension.walls[self._acting]
        self._gap_cells = np.flatnonzero(gap_moving)
        self._surface = (surface, facets, pairs, partner, body)
        self._mesh = mesh
        self._key = (system.free, tensor.copy())

    @staticmethod
    def _member(nodes, n_points) -> np.ndarray:
        mask = np.zeros(n_points, dtype=bool)
        mask[nodes] = True
        return mask

    @staticmethod
    def _material_boundary(cells, elements, tensor, n_points) -> np.ndarray:
        """Bool per node: shared by `elements` of different permittivity (dielectric surfaces stay where they are)."""
        chosen = np.flatnonzero(elements)
        _, kind = np.unique(tensor[chosen].reshape(chosen.size, -1), axis=0, return_inverse=True)
        kind = np.asarray(kind).reshape(-1)
        low = np.full(n_points, np.iinfo(np.int64).max)
        high = np.full(n_points, -1, dtype=np.int64)
        nodes = cells[chosen]
        for column in range(nodes.shape[1]):
            np.minimum.at(low, nodes[:, column], kind)
            np.maximum.at(high, nodes[:, column], kind)
        return (high >= 0) & (low != high)

    def _field_in_solid(self, candidates, cells, dofs, tensor, mesh) -> np.ndarray:
        """The candidate solid elements that carry field at rest (a conductor held only on its outline carries none)."""
        if not candidates.any():
            return candidates
        solution = self.field.solve(None)
        chosen = np.flatnonzero(self.field.gap_elements())
        elements = FieldElements(cells[chosen], dofs[chosen], tensor[chosen], self.field.system.order, mesh.points,
                                 self.field.system.full.n_dofs)
        result = candidates.copy()
        carries = np.zeros(chosen.size, dtype=bool)
        for potential in (solution.offset, solution.unit):
            if potential.any():
                magnitude = elements.field_magnitude(potential)
                carries |= magnitude > _INERT_FIELD * magnitude.max()
        quiet = np.zeros(mesh.n_elements, dtype=bool)
        quiet[chosen[~carries]] = True
        return result & ~quiet

    # ---- solid dofs <-> vertices ----
    def _entity_values(self, displacement) -> np.ndarray:
        """(n_entities, d) displacement per mesh entity (0 off the solid) of a flat solid vector."""
        values = np.zeros((self._n_entities, self.dimension))
        values[self._entity_ids] = displacement.reshape(-1, self.dimension)
        return values

    def _solid_load(self, vertex_forces) -> np.ndarray:
        """Flat solid load of forces (n_acting, d) on the acting vertices."""
        return self.trace.transpose(vertex_forces)[self._entity_ids].reshape(-1)

    def _mesh_displacement(self, displacement) -> np.ndarray:
        """(n_points, d) vertex displacements of the whole mesh for a flat solid displacement."""
        entity_values = self._entity_values(displacement)
        body = entity_values[self._body_nodes]
        body[self._acting_in_body] = self.trace.apply(entity_values)
        body[self._body_walls] = 0.0
        return self.extension.extend(body[:, :, None])[:, :, 0]

    def _fields_at(self, displacement) -> _Fields:
        """The electrode solution and the loads on the mesh deformed by the flat solid displacement; NoEquilibrium when
        the gap closed."""
        mesh = self._mesh_displacement(displacement)
        try:
            self.elements.move(self._mesh.points + mesh)
        except InvertedElements as error:
            raise NoEquilibrium(f'{self.label}: the gap closed ({error})') from None
        solution = self.field.solve(mesh)
        elements = self.elements
        unit = elements.force(solution.unit)
        if self.field.other_drives:
            parts = [elements.force(solution.offset), elements.force(solution.offset, solution.unit), unit]
        else:
            parts = [np.zeros_like(unit), np.zeros_like(unit), unit]
        block = self.extension.pull_back(np.stack(parts, axis=2))[self._acting_in_body]
        block[self._acting_walls] = 0.0
        loads = tuple(self._solid_load(block[:, :, k]) if parts[k].any() else np.zeros(self._n_flat)
                      for k in range(3))
        return _Fields(mesh, solution, loads, block)

    @property
    def _n_flat(self) -> int:
        return self.dimension * self._entity_ids.size

    # ---- the structure alone ----
    def _start_structure(self, with_loads) -> None:
        """The unbiased solid: every load (with_loads) or the initial stress and thermal strain alone with the holds at
        0 (a frequency response)."""
        solid, system = self.solid, self.solid.system
        fixed = solid._fixed_stress(thermal=True)
        self._with_loads = bool(with_loads)
        if solid.geometric_nonlinearity:
            if with_loads or fixed is not None:
                rest = solid._nonlinear_state(with_loads=with_loads)[0]
                solid._require_converged_state('the unbiased state of the transducer')
                self._base = np.array(rest, dtype=np.float64).reshape(-1)
            else:
                self._base = np.zeros(self._n_flat)
            self._external = solid._external_load() if with_loads else np.zeros(self._n_flat)
            self._fixed = fixed
        elif with_loads:
            self._external = solid._total_load()
            system.solve(self._external)
            self._base = system.unknown.reshape(-1).copy()
        else:
            self._external = np.zeros(self._n_flat) if fixed is None else solid._total_load(dead_loads=False)
            self._base = system._homogeneous(self._external) if self._external.any() else np.zeros(self._n_flat)

    def _respond(self, displacement, loads) -> tuple:
        """(displacement without the field, [displacement per load]) of the structure linearised at `displacement`."""
        solid, system = self.solid, self.solid.system
        if not solid.geometric_nonlinearity:
            return self._base, [system._homogeneous(load) if load.any() else np.zeros(self._n_flat) for load in loads]
        assembler = solid._newton_assembler()
        free = np.asarray(system.free, dtype=bool)
        residual = self._external - np.asarray(assembler.force(displacement, initial_stress=self._fixed)).reshape(-1)
        reduced = free_restriction(assembler.tangent(displacement.reshape(-1, self.dimension),
                                                     initial_stress=self._fixed), free)
        base = displacement.copy()
        base[free] += system.solve_tangent_reduced(reduced, residual[free])
        responses = []
        for load in loads:
            response = np.zeros(self._n_flat)
            if load.any():
                response[free] = system.solve_last_tangent(load[free])
            responses.append(response)
        return base, responses

    # ---- equilibria ----
    def _travel(self, displacement) -> float:
        """Control deflection of a flat displacement."""
        return float(self._control[1] @ self._control_values(displacement))

    def _control_values(self, displacement) -> np.ndarray:
        return self.trace.apply(self._entity_values(displacement))[self._control[0]]

    def _start(self, with_loads) -> None:
        """Unbiased state, control point (largest response to the field of 1 V at rest) and electrical gap there."""
        self._prepare()
        self._start_structure(with_loads)
        rest, fields = self._base, None
        for iteration in range(MAX_ITERATIONS):   # other electrodes deflect the solid at 0 V too
            fields = self._fields_at(rest)
            if not self.field.other_drives:
                break
            base, parts = self._respond(rest, fields.loads[:1])
            new = base + parts[0]
            change = float(np.abs(new - rest).max())
            rest = new
            if change <= STATE_TOLERANCE * float(np.abs(rest - self._base).max()):
                break
        else:
            raise NoEquilibrium(f'{self.label}: no equilibrium under the other electrodes alone (0 V on '
                                f"'{self.electrode}'; {MAX_ITERATIONS} iterations): they may pull the solid in")
        self._rest = rest
        response = self._respond(rest, [fields.loads[2]])[1][0]
        vertex = self.trace.apply(self._entity_values(response))
        size = np.linalg.norm(vertex, axis=1)
        index = int(np.argmax(size))
        if not size[index] > 0.0:
            raise ValueError(f"{self.label}: the field of electrode '{self.electrode}' puts no force on the solid")
        self._control = (index, vertex[index] / size[index])
        self._q_rest = self._travel(rest)
        self._compliance = float(size[index])       # m per V^2 at rest
        node = self._acting[index]
        chosen = np.flatnonzero((self.elements.cells == node).any(axis=1))
        magnitude = self.elements.field_magnitude(fields.solution.unit)[chosen]
        measure = self.elements.measure_factor[chosen]
        mean = float(magnitude @ measure / measure.sum()) if chosen.size else 0.0
        if not mean > 0.0:
            raise ValueError(f"{self.label}: no field at the point that deflects most (is it beside the gap?)")
        self.gap = 1.0 / mean                       # parallel plates: gap (+ thickness / eps_r of a dielectric)
        self._rest_point = self._point_record(0.0, rest, fields, 0)

    def _point_record(self, voltage, displacement, fields, iterations) -> BiasPoint:
        solution = fields.solution
        whole = self.field.scale * self.solid._duffing_depth()[0]
        vertex_forces = fields.forces @ np.array([1.0, 2.0 * voltage, voltage * voltage])
        return BiasPoint(voltage=voltage, deflection=self._travel(displacement) - self._q_rest,
                         charge=whole * (solution.charge + solution.capacitance * voltage),
                         capacitance=whole * solution.capacitance,
                         force=whole * float((vertex_forces @ self._control[1]).sum()),
                         displacement=displacement, load=fields.load(voltage), mesh=fields.mesh, iterations=iterations,
                         transduction=fields.transduction(voltage), drawn_capacitance=solution.capacitance)

    def _solve_voltage(self, base, responses, target) -> float:
        """The voltage of the electrode's sign at which the control deflection of base + r_00 + 2 V r_01 + V^2 r_11 is
        `target`."""
        first, second, third = (self._travel(response) for response in responses)
        constant = self._travel(base) + first - target
        if not third > 0.0:
            raise NoEquilibrium(f'{self.label}: the field no longer pulls the control point along the deflection')
        discriminant = second * second - third * constant
        if discriminant < 0.0:
            raise NoEquilibrium(f'{self.label}: no voltage holds the control deflection {target - self._q_rest:.4g} m')
        return (-second + self._sign * math.sqrt(discriminant)) / third

    @property
    def _sign(self) -> float:
        return -1.0 if self.voltage < 0.0 else 1.0

    def _point(self, deflection, start, tolerance=STATE_TOLERANCE, max_iterations=MAX_ITERATIONS) -> BiasPoint:
        """The equilibrium at the control deflection [m] from the unbiased state, iterated from the flat displacement
        `start`; NoEquilibrium when it does not settle."""
        target = self._q_rest + deflection
        displacement = start
        for iteration in range(1, max_iterations + 1):
            fields = self._fields_at(displacement)
            base, responses = self._respond(displacement, fields.loads)
            voltage = self._solve_voltage(base, responses, target)
            new = base + responses[0] + 2.0 * voltage * responses[1] + voltage * voltage * responses[2]
            change = float(np.abs(new - displacement).max())
            scale = float(np.abs(new - self._rest).max())
            displacement = new
            if not math.isfinite(change):
                break
            if change <= tolerance * scale:
                return self._point_record(voltage, displacement, fields, iteration)
        raise NoEquilibrium(f'{self.label}: the equilibrium at a deflection of {deflection:.4g} m did not settle in '
                            f'{max_iterations} iterations (last change {change:.3g} m of {scale:.3g} m)')

    def _stretched(self, point, deflection) -> np.ndarray:
        """Start displacement for `deflection` from a solved point (proportional)."""
        ratio = deflection / point.deflection if point.deflection else 0.0
        return self._rest + ratio * (point.displacement - self._rest)

    def _refine(self, points, sign=1.0, evaluate=None, abscissa=None) -> BiasPoint:
        """Extremum (sign +1 a maximum, -1 a minimum) of |V| inside three points (middle one the best): successive
        parabolas through |V|."""
        abscissa = abscissa or (lambda point: point.deflection)
        evaluate = evaluate or (lambda x, near: self._point(x, self._stretched(near, x)))
        points = list(points)
        for _ in range(_FOLD_STEPS):
            x = np.array([abscissa(point) for point in points])
            y = sign * np.array([abs(point.voltage) for point in points])
            first, second = (y[1] - y[0]) / (x[1] - x[0]), (y[2] - y[1]) / (x[2] - x[1])
            curvature = (second - first) / (x[2] - x[0])
            if not curvature < 0.0:
                break
            best = 0.5 * (x[0] + x[1]) - 0.5 * first / curvature
            if not x[0] < best < x[2] or abs(best - x[1]) < 1e-6 * (x[2] - x[0]):
                break
            new = evaluate(best, points[1])
            better = sign * abs(new.voltage) >= y[1]
            if best < x[1]:
                points = [points[0], new, points[1]] if better else [new, points[1], points[2]]
            else:
                points = [points[1], new, points[2]] if better else [points[0], points[1], new]
        return points[1]

    def equilibrium(self, with_loads=True) -> BiasPoint:
        """The stable equilibrium at the bias voltage (self.voltage); NoEquilibrium above pull-in, naming it. Kept with
        its field solution as self.state."""
        self._start(with_loads)
        point = self._at_voltage(self.voltage)
        fields = self._fields_at(point.displacement)      # the fields of exactly this position (K_e, eta)
        point = self._point_record(point.voltage, point.displacement, fields, point.iterations)
        self.state = (self._with_loads, point, fields)
        return point

    def _at_voltage(self, voltage) -> BiasPoint:
        if voltage == 0.0:
            return self._rest_point
        wanted = voltage * voltage
        low, high, before = self._rest_point, None, None
        scale = self.gap / self._compliance               # V^2 = scale x (1 - x)^2 of parallel plates, x = q / gap
        side = 0
        weights = [1.0, 1.0]                              # Illinois weights of the bracket ends
        solved = []
        for _ in range(MAX_ITERATIONS):
            if high is None:
                share = wanted / scale
                x = (2.0 / 3.0 * (1.0 - math.cos(math.acos(1.0 - 2.0 * share / _FOLD_RATIO) / 3.0))
                     if share < _FOLD_RATIO else 1.0 / 3.0)
                trial = x * self.gap
                if not trial > low.deflection * (1.0 + 1e-9):
                    trial = low.deflection + 0.05 * self.gap
            else:
                f_low = weights[0] * (low.voltage ** 2 - wanted)
                f_high = weights[1] * (high.voltage ** 2 - wanted)
                trial = (low.deflection * f_high - high.deflection * f_low) / (f_high - f_low)
                width = high.deflection - low.deflection
                trial = min(max(trial, low.deflection + 1e-3 * width), high.deflection - 1e-3 * width)
            near = low if low.deflection > 0.0 else (high or low)
            try:
                point = self._point(trial, self._stretched(near, trial))
            except NoEquilibrium as error:
                raise NoEquilibrium(f'{error}: no stable equilibrium found at {voltage:.6g} V (past pull-in, or the '
                                    'mesh in the gap is too distorted; an electrostatic_pull_in study gives the '
                                    'pull-in voltage)') from None
            solved.append(point)
            if abs(point.voltage / voltage - 1.0) <= VOLTAGE_TOLERANCE:
                return self._stable(point, solved, voltage)
            if point.voltage ** 2 > wanted:
                high = point
                weights = [weights[0] * (0.5 if side == 1 else 1.0), 1.0]
                side = 1
            elif high is None and point.voltage ** 2 < low.voltage ** 2:   # past the fold
                fold = self._refine((before or self._rest_point, low, point))
                if abs(fold.voltage) < abs(voltage):
                    self._refuse_past(voltage, fold)
                if low.deflection >= fold.deflection:     # low itself lies on the falling branch
                    low = before or self._rest_point
                high, weights, side = fold, [1.0, 1.0], 0
            else:
                before, low = low, point
                weights = [1.0, weights[1] * (0.5 if side == -1 else 1.0)]
                side = -1
            if high is None:
                x = point.deflection / self.gap
                if 0.0 < x < 1.0:
                    scale = point.voltage ** 2 / (x * (1.0 - x) ** 2)
        raise NoEquilibrium(f'{self.label}: the equilibrium at {voltage:.6g} V was not found in {MAX_ITERATIONS} trial '
                            f'deflections (last {trial:.4g} m)')

    def _refuse_past(self, voltage, fold):
        raise NoEquilibrium(f'{self.label}: the bias {voltage:.6g} V lies above the pull-in voltage '
                            f'{abs(fold.voltage):.6g} V (deflection {fold.deflection:.4g} m): the solid has no stable '
                            'equilibrium there and snaps to the electrode. Lower the voltage, or solve the snap with '
                            'time_integration newmark in a time_dependent study')

    def _stable(self, point, solved, voltage) -> BiasPoint:
        """`point`, after checking that the voltage still rises with the deflection there (else the unstable branch)."""
        if point.deflection < 0.05 * self.gap:
            return point
        beyond = [other for other in solved if other.deflection < point.deflection
                  and abs(other.voltage) > abs(point.voltage) * (1.0 + 1e-6)]
        trial = 0.98 * point.deflection
        before = beyond[0] if beyond else self._point(trial, self._stretched(point, trial))
        if abs(before.voltage) <= abs(point.voltage):
            return point
        # on the falling branch: the same voltage once more below the fold
        fold = self._refine((self._rest_point, before, point))
        if abs(fold.voltage) < abs(voltage):
            self._refuse_past(voltage, fold)
        low, high = self._rest_point, fold
        for _ in range(MAX_ITERATIONS):
            middle = 0.5 * (low.deflection + high.deflection)
            trial = self._point(middle, self._stretched(high, middle))
            if abs(trial.voltage / voltage - 1.0) <= VOLTAGE_TOLERANCE:
                return trial
            if abs(trial.voltage) > abs(voltage):
                high = trial
            else:
                low = trial
        return low

    # ---- static state and pencils of the solid ----
    def solve_static(self) -> tuple:
        """(flat displacement, load, residual or None) of the solid's static solve at the bias; the electrostatics is
        left solved and shown at the same position."""
        point = self.equilibrium(with_loads=True)
        self._publish_step(self.state[2], point.voltage, point.displacement)
        return self._shown_solution(point)

    def _shown_solution(self, point) -> tuple:
        solid = self.solid
        load = self._external + point.load
        residual = None
        if solid.geometric_nonlinearity:
            force = solid._newton_assembler().force(point.displacement, initial_stress=self._fixed)
            residual = np.asarray(force).reshape(-1) - load
        return point.displacement.reshape(-1, self.dimension), load, residual

    def solve_static_state(self, with_loads) -> str:
        """PrestressSolver hook of a biased solid: its equilibrium at the bias (with_loads: shown), then the pencil
        terms: K_sigma (stress_stiffening) or K_T (geometric_nonlinearity) minus the electrostatic stiffness."""
        solid = self.solid
        if with_loads:
            solid._static_solve()      # comes back through solve_static
        else:
            self.equilibrium(with_loads=False)
            point = self.state[1]
            self.field.publish(point.mesh, point.voltage, self.time)
        _, point, fields = self.state
        spring = self._electrostatic_stiffness(point, fields)
        geometric, tangent = -spring, None
        shaped = point.displacement.reshape(-1, self.dimension)
        if solid.geometric_nonlinearity:
            geometric = None
            tangent = (solid._newton_assembler().tangent(shaped, initial_stress=self._fixed) - spring).tocsr()
        elif solid.stress_stiffening:
            geometric = (self._geometric_stiffness(shaped) - spring).tocsr()
        drop = getattr(solid, '_drop_harmonic', None)   # tetrahedra: the kept harmonic system is of the old pencil
        if drop is not None:
            drop()
        text = (f"electrostatic bias '{self.name}': {point.voltage:.6g} V deflects the solid by "
                f'{point.deflection:.6g} m at the control point, C = {point.capacitance:.6g} {self.capacitance_unit}; '
                f'the pencil stiffness holds the electrostatic stiffness at {self.small_signal.replace("_", " ")}')
        solid._prestress = (bool(with_loads), geometric, text, tangent)
        solid.system.release_factor()
        return text

    def _geometric_stiffness(self, displacement):
        """K_sigma of the biased linear static state."""
        from ...fem.elasticity import StressField
        solid = self.solid
        fixed = solid._fixed_stress(thermal=True)
        stress = StressField(prescribed=None if fixed is None else fixed.prescribed,
                             material=solid._coefficients if self._planar else solid._stiffness,
                             displacement=displacement, thermal=None if fixed is None else fixed.thermal)
        matrix = solid.system.geometric_stiffness(stress) if self._planar else solid._geometric_stiffness(stress)
        return matrix.tocsr()

    @property
    def capacitance_unit(self) -> str:
        return 'F' if not self.solid._duffing_depth()[1] else 'F/m'

    def _electrostatic_stiffness(self, point, fields):
        """Host CSR K_e (minus eta eta^T / C_0 at constant charge) on the solid's dofs: a dense block over the entities
        the field acts on. The block is one inner solve per vertex component, in column blocks."""
        import scipy.sparse
        d, n_act = self.dimension, self._acting.size
        size = d * n_act
        entities = self.trace.columns()
        coupled = d * entities.size
        if coupled > MAX_FORCE_DOFS:
            gigabytes = 3 * 8 * coupled ** 2 / 1e9
            model_check_of(self.solid.domain).refuse(
                f'{self.label}: the electrostatic stiffness couples {coupled:,} displacements of the solid densely '
                f'(limit {MAX_FORCE_DOFS:,}; about {gigabytes:.1f} GB and {size:,} solves). Coarsen the mesh on '
                'the surface facing the gap, or make the solid a conductor (a terminal) if it need not carry field',
                f'about {gigabytes:.1f} GB of host memory for the block, and a factorisation of the solid with that '
                'block filled in', key=(self.name, 'dense electrostatic stiffness'))
        solution = fields.solution
        potential = solution.potential(point.voltage)
        self.elements.move(self._mesh.points + fields.mesh)
        second, mixed = self.elements.derivatives(potential)
        n_points, n_body = self._mesh.n_points, self._body_nodes.size
        dense = np.zeros((size, size))
        width = int(np.clip(_BLOCK_VALUES // max(d * n_points, 1), 4, 64))
        transposed = mixed.T.tocsr()
        try:
            for start in range(0, size, width):
                columns = np.arange(start, min(start + width, size))
                unit = np.zeros((n_body, d, columns.size))
                node, component = np.divmod(columns, d)
                unit[self._acting_in_body[node], component, np.arange(columns.size)] = 1.0
                motion = self.extension.extend(unit).reshape(d * n_points, -1)
                change = self.field.response(np.asarray(transposed @ motion), self._factorize)
                force = np.asarray(second @ motion) - np.asarray(mixed @ change)
                back = self.extension.pull_back(force.reshape(n_points, d, -1))[self._acting_in_body]
                dense[:, columns] = back.reshape(size, -1)
        finally:
            self.field.release()
        dense = 0.5 * (dense + dense.T)
        walls = self._acting_walls.reshape(-1)
        dense[walls] = 0.0
        dense[:, walls] = 0.0
        # onto the solid's dofs: T^T K T with the trace T of the acting vertices
        trace = self.trace.dense(entities)                      # (n_act, n_e)
        n_e = entities.size
        block = np.tensordot(dense.reshape(n_act, d, n_act, d), trace, axes=(2, 0))   # (n_act, d, d, n_e)
        block = np.tensordot(trace, block, axes=(0, 0))                               # (n_e, d, d, n_e)
        block = np.moveaxis(block, 3, 2).reshape(d * n_e, d * n_e)
        position = np.searchsorted(self._entity_ids, entities)
        rows = (d * position[:, None] + np.arange(d)).ravel()
        if self.small_signal == CONSTANT_CHARGE:
            eta = point.transduction[rows]
            block -= np.outer(eta, eta) / self._checked_capacitance(point)
        order = np.argsort(rows)
        rows, block = rows[order], block[np.ix_(order, order)]
        counts = np.zeros(self._n_flat + 1, dtype=np.int64)
        counts[rows + 1] = rows.size
        return scipy.sparse.csr_matrix((block.ravel(), np.tile(rows, rows.size), np.cumsum(counts)),
                                       shape=(self._n_flat, self._n_flat))

    def _checked_capacitance(self, point) -> float:
        if not point.drawn_capacitance > 0.0:
            raise ValueError(f"{self.label}: electrode '{self.electrode}' has no capacitance > 0")
        return point.drawn_capacitance

    # ---- driven response ----
    def _response_point(self) -> BiasPoint:
        """The bias point of the driven response (solved when none is kept)."""
        solid = self.solid
        if self.state is None or self.state[0] or solid._prestress is None or solid._prestress[0]:
            solid.solve_static_state(with_loads=False)
        return self.state[1]

    def drive_load(self, size) -> np.ndarray:
        """(size,) harmonic load ac_voltage x eta of the small voltage on top of the bias."""
        if getattr(self.solid, 'physics_drives', None):
            raise ValueError(f'{self.label}: not available together with a physics drive (brillouin_scattering)')
        load = np.zeros(size)
        load[:self._size_checked(size)] = self.ac_voltage * self._response_point().transduction
        return load

    def _size_checked(self, size) -> int:
        if size != self._n_flat:
            raise ValueError(f'{self.label}: a harmonic system of {size} unknowns, the solid has {self._n_flat}')
        return size

    def output_rows(self) -> np.ndarray:
        """The rows of the response the motional charge reads."""
        return np.flatnonzero(self._response_point().transduction)

    def record_response(self, frequency, displacement) -> None:
        """Keep the electrode's voltage and charge change of a solved frequency (complex, whole device)."""
        point = self._response_point()
        flat = np.asarray(displacement).reshape(-1)[:self._n_flat]
        rows = self.output_rows()
        motional = complex(point.transduction[rows] @ flat[rows])
        whole = self.field.scale * self.solid._duffing_depth()[0]
        if self.small_signal == CONSTANT_CHARGE:
            voltage, charge = -motional / self._checked_capacitance(point), 0.0
        else:
            voltage, charge = complex(self.ac_voltage), whole * (point.drawn_capacitance * self.ac_voltage + motional)
        self.records.append((float(frequency), voltage, complex(charge), whole * motional))

    def response_table(self) -> dict:
        """{column: array} over the solved frequencies: voltage, current i = j omega q, admittance i / v and its
        motional part j omega eta . u / v (constant voltage)."""
        frequency = np.array([record[0] for record in self.records])
        voltage, charge, motional = (np.array([record[k] for record in self.records], dtype=np.complex128)
                                     for k in (1, 2, 3))
        rate = 2j * math.pi * frequency
        table = {'frequency': frequency, 'voltage': voltage, 'current': rate * charge}
        if self.small_signal == CONSTANT_VOLTAGE and self.ac_voltage:
            table['admittance'] = rate * charge / voltage
            table['motional_admittance'] = rate * motional / voltage
        return table

    def mode_table(self) -> dict:
        """{column: array} of the series branch of every vibration mode of the last eigen solve about the bias:
        frequency, motional_capacitance C_m = eta_m^2 / (omega_V^2 m), motional_inductance L_m = m / eta_m^2, eta_m =
        eta . phi, m = phi^T M phi, and coupling_factor k^2 = C_m / (C_0 + C_m) = 1 - (f_V / f_Q)^2; omega_V the constant
        voltage frequency (constant charge modes: omega_Q^2 - eta_m^2 / (m C_0), one mode on its own)."""
        solve = getattr(self.solid, 'eigen_solve', None)
        if solve is None or self.state is None:
            raise ValueError(f'{self.label}: the motional branches need an eigenfrequency solve about the bias')
        from ...core.backend import to_host
        point = self.state[1]
        whole = self.field.scale * self.solid._duffing_depth()[0]
        electrical = self._checked_capacitance(point)
        mass_matrix = self.solid.modal_mass.real
        rows = []
        for mode in solve.resonances:
            shape = np.real(np.asarray(to_host(mode.displacement), dtype=np.complex128)).reshape(-1)
            omega = float(np.real(mode.omega))
            strength = float(point.transduction @ shape) ** 2 / float(shape @ (mass_matrix @ shape))   # eta_m^2 / m
            square = omega ** 2 - (strength / electrical if self.small_signal == CONSTANT_CHARGE else 0.0)
            motional = strength / square if square > 0.0 else math.nan
            rows.append((omega / (2.0 * math.pi), whole * motional, 1.0 / (whole * strength) if strength else math.inf,
                         motional / (electrical + motional)))
        columns = np.array(rows, dtype=np.float64).reshape(-1, 4)
        return dict(zip(('frequency', 'motional_capacitance', 'motional_inductance', 'coupling_factor'), columns.T))

    # ---- pull-in and release ----
    def solve_pull_in(self, options) -> PullInCurve:
        """V over the deflection up to options deflection_range x the electrical gap in n_points equal steps
        (equilibrium_tolerance / _iterations), the pull-in point and, with a stop, the release voltage; kept as
        self.curve."""
        self.reset()
        self.voltage_scale = 1.0
        self._start(with_loads=True)
        count, reach = int(options['n_points']), float(options['deflection_range']) * self.gap
        settings = dict(tolerance=float(options['equilibrium_tolerance']),
                        max_iterations=int(options['equilibrium_iterations']))
        curve = PullInCurve([self._rest_point], moved=(self.electrostatics,), unit=self.capacitance_unit)
        for number in range(1, count + 1):
            deflection = reach * number / count
            last = curve.points[-1]
            try:
                curve.points.append(self._point(deflection, self._stretched(last, deflection), **settings))
            except NoEquilibrium as error:
                if len(curve.points) < 3:
                    raise
                curve.warnings.append(f'the equilibrium curve ends at a deflection of {last.deflection:.4g} m: {error}')
                break
        size = [abs(point.voltage) for point in curve.points]
        top = next((k for k in range(1, len(size) - 1) if size[k] >= size[k - 1] and size[k] > size[k + 1]), None)
        if top is None:
            curve.warnings.append(f'no pull-in up to a deflection of {curve.points[-1].deflection:.4g} m (the voltage '
                                  f'still rises, {size[-1]:.6g} V): raise deflection_range (now '
                                  f"{options['deflection_range']:g} of the electrical gap {self.gap:.4g} m), or the "
                                  'solid is stable down to the electrode')
        else:
            curve.fold = self._refine(curve.points[top - 1:top + 2],
                                      evaluate=lambda x, near: self._point(x, self._stretched(near, x), **settings))
            if all(point is not curve.fold for point in curve.points):
                curve.points.append(curve.fold)
                curve.points.sort(key=lambda point: point.deflection)
        if self.stop_distance is not None:
            try:
                self._solve_release(curve, settings)
            except NoEquilibrium as error:
                curve.warnings.append(f'no release voltage: {error}')
        self.curve = curve
        return curve

    def select_point(self, number=None) -> int:
        """Show equilibrium `number` (1-based; None: the pull-in point, else the last one) in the solid and the
        electrostatics -> its number."""
        if self.curve is None:
            raise ValueError(f'{self.label}: no electrostatic_pull_in solve yet')
        if number is None:
            shown = next((k for k, point in enumerate(self.curve.points) if point is self.curve.fold), None)
            number = len(self.curve.points) if shown is None else shown + 1
        point = self.curve.points[number - 1]
        solid = self.solid
        solid.system.accept_solution(*self._shown_solution(point))
        for flag in ('_shows_mode', '_shows_harmonic', '_shows_complex'):
            if hasattr(solid, flag):
                setattr(solid, flag, False)
        solid.selected_resonance = None
        solid._write_outputs(green_lagrange=solid.geometric_nonlinearity)
        self.field.publish(point.mesh, point.voltage, self.time)   # solved again: its charges read the live operator
        return number

    def _facing_vertices(self) -> np.ndarray:
        """Positions in the acting vertices of the solid's surface that faces along the deflection (outward normal n .
        e > 1/2): what a stop in front of it can touch."""
        surface, facets, pairs, partner, body = self._surface
        points = self._mesh.points
        corners = points[facets[surface]]
        if self.tetrahedral:
            normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        else:
            edge = corners[:, 1] - corners[:, 0]
            normal = np.stack([edge[:, 1], -edge[:, 0]], axis=1)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        inside = np.where(body[pairs[surface, 0]], pairs[surface, 0], partner[surface])
        outward = np.einsum('fc,fc->f', normal, corners.mean(axis=1) - points[self._cells[inside]].mean(axis=1))
        facing = np.sign(outward) * (normal @ self._control[1]) > 0.5
        nodes = np.unique(facets[surface[facing]])
        if not nodes.size:
            raise NoEquilibrium('no surface of the solid faces the stop')
        return np.searchsorted(self._acting, nodes)

    def _solve_release(self, curve, settings) -> None:
        """Release voltage of the solid against a rigid frictionless plane that stops every facing vertex after the
        travel stop_distance: V over the total contact force, followed down from a firmly closed state; its first
        minimum (the touch itself when V only rises with the force) is where contact is lost without a neighbouring
        equilibrium."""
        solid = self.solid
        if solid.geometric_nonlinearity:
            raise NoEquilibrium('the stop needs a linear solid (geometric_nonlinearity is on)')
        stop = float(self.stop_distance)
        facing = self._facing_vertices()
        axis = self._control[1]

        def travel(vector):
            return self.trace.apply(self._entity_values(vector))[facing] @ axis

        compliance = np.empty((facing.size, facing.size))
        for column, vertex in enumerate(facing):
            force = np.zeros((self._acting.size, self.dimension))
            force[vertex] = axis
            compliance[:, column] = travel(solid.system._homogeneous(self._solid_load(force)))
        compliance = 0.5 * (compliance + compliance.T)
        below = [point for point in curve.points if point.deflection <= stop]
        near = below[-1]
        start = self._stretched(near, min(stop, 1.5 * near.deflection)) if near.deflection else self._rest
        path = []
        unit_force = None

        def held(force, begin):
            return self._contact_point(force, begin, stop, facing, compliance, travel, settings)

        for share in _CONTACT_FORCES:
            point = held(0.0 if unit_force is None else share * unit_force, start)
            if unit_force is None:
                unit_force = point.force / (self.field.scale * solid._duffing_depth()[0])
            path.append(point)
            start = point.displacement
        size = [abs(point.voltage) for point in path]
        k = len(size) - 1
        if size[k - 1] > size[k]:
            raise NoEquilibrium('the voltage still falls with the contact force at the largest force tried '
                                f'({_CONTACT_FORCES[-1]:g} x the force at the first touch)')
        while k > 0 and size[k - 1] <= size[k]:
            k -= 1
        best = path[k]
        if k > 0:
            best = self._refine(path[k - 1:k + 2], sign=-1.0, abscissa=lambda point: point.contact_force,
                                evaluate=lambda force, near: held(force, near.displacement))
        curve.release_voltage, curve.release_deflection = best.voltage, best.deflection
        if curve.fold is not None and stop <= self._q_rest + curve.fold.deflection:
            curve.warnings.append('the stop lies before the pull-in deflection: the solid closes and opens without a '
                                  'snap, the release voltage is that of the first touch')

    def _contact_point(self, force, start, stop, facing, compliance, travel, settings) -> BiasPoint:
        """The equilibrium with the total contact force `force` (drawn half) against the stop; the travel counts from
        the undeformed mesh."""
        displacement = start
        slack = _CONTACT_SLACK * stop
        touching = None
        for iteration in range(1, settings['max_iterations'] + 1):
            fields = self._fields_at(displacement)
            base, responses = self._respond(displacement, fields.loads)
            shift = np.stack([travel(base + responses[0]) - stop, 2.0 * travel(responses[1]), travel(responses[2])],
                             axis=1)      # (n_f, 3): travel past the stop, powers of V
            if touching is None:
                touching = np.zeros(facing.size, dtype=bool)
                touching[int(np.argmax(shift[:, 0] + self._reference_square() * shift[:, 2]))] = True
            for _ in range(4 * facing.size + 20):
                inverse = np.linalg.solve(compliance[np.ix_(touching, touching)], shift[touching])
                total = inverse.sum(axis=0)
                voltage = self._positive_root(total[2], 0.5 * total[1], total[0] - force)
                powers = np.array([1.0, voltage, voltage * voltage])
                pressure = np.zeros(facing.size)
                pressure[touching] = inverse @ powers
                past = shift @ powers - compliance @ pressure
                pull = float(np.abs(fields.forces @ np.array([1.0, 2.0 * voltage, voltage * voltage])).sum())
                floor = -1e-9 * pull      # rounding of the pressures against the electrostatic force
                new = (touching & (pressure >= floor)) | (past > slack)
                if not new.any():
                    new[int(np.argmax(past))] = True
                if np.array_equal(new, touching):
                    break
                touching = new
            else:
                raise NoEquilibrium('the contact with the stop did not settle')
            vertex = np.zeros((self._acting.size, self.dimension))
            vertex[facing] = np.outer(-pressure, self._control[1])
            back = self.solid.system._homogeneous(self._solid_load(vertex)) if pressure.any() else 0.0
            new_state = base + responses[0] + 2.0 * voltage * responses[1] + voltage * voltage * responses[2] + back
            change = float(np.abs(new_state - displacement).max())
            displacement = new_state
            if change <= settings['tolerance'] * float(np.abs(new_state - self._rest).max()):
                point = self._point_record(voltage, displacement, fields, iteration)
                point.contact_force = float(force)
                return point
        raise NoEquilibrium(f'the closed state at a contact force of {force:.4g} did not settle in '
                            f"{settings['max_iterations']} iterations")

    def _reference_square(self) -> float:
        return self.gap / self._compliance * _FOLD_RATIO   # V^2 of the parallel-plate estimate of pull-in

    def _positive_root(self, a, b, c) -> float:
        """The voltage of the electrode's sign with a V^2 + 2 b V + c = 0."""
        discriminant = b * b - a * c
        if not a > 0.0 or discriminant < 0.0:
            raise NoEquilibrium('no voltage holds the solid against the stop')
        return (-b + self._sign * math.sqrt(discriminant)) / a

    # ---- time steps ----
    def set_voltage_scale(self, time, scale) -> None:
        """voltage_scale at `time` (a time follower of the solid); a quasi-static solid solves again when it changed."""
        self.time, scale = float(time), float(scale)
        if not math.isfinite(scale):
            raise ValueError(f'{self.label}: voltage_scale must be finite, got {scale!r}')
        if scale != self.voltage_scale:
            self.voltage_scale = scale
            if self.solid.dynamics is None:
                self.solid._loads_dirty = True

    def start_dynamics(self, t0, displacement, load, static) -> tuple:
        """(displacement, load) of the start state: the electrostatic load at the start voltage added (static: the
        equilibrium at it)."""
        self._prepare()
        self._mechanical_load = np.asarray(load, dtype=np.float64)
        self.time = float(t0)
        if static:
            displacement = self.equilibrium(with_loads=True).displacement.copy()
            self.solid.system.release_factor()
        fields = self._fields_at(displacement)
        voltage = self.voltage
        self._publish_step(fields, voltage, displacement)
        return displacement, self._mechanical_load + fields.load(voltage)

    def step(self, integrator, dt, load, held_values) -> None:
        """One step of a structural_dynamics.LinearDynamics with the electrostatic load of its own end state: the step
        repeated on the kept factor until the end displacement repeats (load: the new mechanical load, None =
        unchanged)."""
        if load is not None:
            self._mechanical_load = np.asarray(load, dtype=np.float64)
        self._prepare()
        names = ('time', 'u', 'v', 'a', 'load', 'dissipated', 'n_steps')
        before = {name: getattr(integrator, name) for name in names}
        end = before['time'] + float(dt)
        voltage = self.voltage
        guess = before['u'] + dt * before['v']
        self.time = end
        for _ in range(_DYNAMIC_ITERATIONS):
            try:
                fields = self._fields_at(guess)
            except NoEquilibrium as error:
                raise RuntimeError(f'{error} at t = {end:.6g} s with {voltage:.6g} V on the electrode: the solid ran '
                                   'into the electrode (dynamic pull-in; there is no contact in time), or the time '
                                   'step is too long') from None
            for name, value in before.items():
                setattr(integrator, name, value)
            integrator.step(dt, self._mechanical_load + fields.load(voltage), held_values)
            change = float(np.abs(integrator.u - guess).max())
            guess = integrator.u
            if change <= STATE_TOLERANCE * float(np.abs(guess).max()):
                self._publish_step(fields, voltage, guess)
                return
        raise RuntimeError(f'{self.label}: the electrostatic force and the motion of the step to t = {end:.6g} s did '
                           f'not agree in {_DYNAMIC_ITERATIONS} iterations: shorten time_step (now {dt:.4g} s)')

    def _publish_step(self, fields, voltage, displacement) -> None:
        """Show the field of a solved position and record it."""
        self.field.publish(fields.mesh, voltage, self.time)
        whole = self.field.scale * self.solid._duffing_depth()[0]
        moved = np.linalg.norm(self.trace.apply(self._entity_values(displacement)), axis=1)
        solution = fields.solution
        entry = (self.time, voltage, float(moved.max()),
                 whole * (solution.charge + solution.capacitance * voltage), whole * solution.capacitance)
        if self.history and self.history[-1][0] == self.time:   # the same time solved again
            self.history.pop()
        self.history.append(entry)
