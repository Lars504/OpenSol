"""Thin incompressible fluid film between a plate (type plate) and a fixed wall, coupled both ways (feature fluid_film,
definition_plate_film.py): the Reynolds lubrication equation with the gap that follows the deflection, solved in one
Newton system with the plate; ports with a held pressure, a flow, a flow resistance or a check valve; volume flow,
pumped volume, film volume, force and gap. Stationary and quasi-static time_dependent studies. Host numpy, scipy
inside functions."""
# Equations. Gap h = g0 + s w (g0 the drawn gap, w the plate deflection along +z; s = +1 film below the plate, -1
# above), pressure p relative to the pressure on the other side of the plate, flow per width q [m^2/s]:
#   dh/dt + div q = 0,  q = -h^3 / (12 mu) grad p            (Reynolds 1886; no slip at both walls, no inertia)
#   K u = f + s int p v_w dA                                  (the fluid pushes the plate away from the wall)
# Wall shear stress on the plate, h |grad p| / 2, is left out: it acts in the plane, which a plate does not resolve, and
# is h / L times the pressure.
# Weak form with P1 p on the corner nodes, test function psi: R_i = int h^3 / (12 mu) grad psi_i . grad p + psi_i dh/dt
# dA = the volume flow [m^3/s] entering the film at node i (0 inside). grad p is constant per triangle and h linear, so
# int h^3 dA is exact: with p_k = sum of the k-th powers of the three corner gaps, mean h^3 = (p_1^3 + 3 p_1 p_2 + 2
# p_3) / 60 and its derivative to corner gap a is (a^2 + a p_1 + p_2 + e_2) / 10, e_2 the sum of the pair products.
# Pressure load and volume change use one mass matrix B, so the work of the pressure on the plate is exactly the volume
# work p dV, and sum over the ports of the inflow = dV/dt to round-off of the converged step.
# Ports. All nodes of a port share one pressure P (an opening much wider than the gap); its inflow is the sum of R_i
# over them (the consistent nodal flux). P is held (source pressure without resistance), or an unknown with inflow Q_in:
#   given (source flow), or (p_ext - P) / R, for a check valve divided by closed_ratio against its direction.
# Q_in falls monotonically with P (piecewise linear), so Newton takes the slope of the current branch.
# Time: backward Euler, dh/dt = s (w1 - w0) / dt with everything else at the end of the step: first order, damps every
# fast mode, and sum Q_in dt = V1 - V0 exactly. The first step starts from the drawn gap (w = 0). Inertia of the liquid
# and of the plate are both left out: the liquid pushed sideways adds a mass of about rho L^2 / (3 h) per area to the
# plate (L the distance to the port), usually more than the plate's own, so plate inertia alone would give wrong
# resonances; Newmark / generalised-alpha with a film are refused.
# Newton on x = [u_free, P], film rows times tau (dt, stationary 1), C = s T^T B on the free w (T: nodes -> P):
#   [[K, -C^T], [C + tau D, tau (A + G)]] [du, dP] = -[R_u, tau R_P]     (stationary: without the C of the film rows)
# A the film conductance, G = -dQ_in/dP >= 0, D = the derivative of A p to w. Without D its symmetric part is positive
# (semi)definite, so the diagonally scaled matrix factors with SuperLU's symmetric ordering. A step that would take away
# more than GAP_CLOSURE of the gap anywhere is shortened. Stationary solves that fail from the last state restart from
# rest and ramp every load. A film that closes has no solution here (no contact): it ends in an error.
import math
from dataclasses import dataclass

import numpy as np

from ...core.backend import to_host
from ...core.iteration_log import IterationStream, active_log
from ...core.model_check import model_check_of
from ...core.monitors import FieldProbe
from ...core.renderer import FieldInfo
from ...core.solver_base import ResultNotSolved
from ...fem.assembly import scatter_local

SIDES = {'below': 1.0, 'above': -1.0}
PORT_SOURCES = ('pressure', 'flow')
VALVES = ('none', 'inflow', 'outflow')
MONITOR_UNITS = {'port_flow': 'm^3/s', 'port_volume': 'm^3', 'port_pressure': 'Pa', 'film_volume': 'm^3',
                 'minimum_gap': 'm', 'film_force': 'N'}
PORT_QUANTITIES = ('port_flow', 'port_volume', 'port_pressure')
FILM_FIELD_INFOS = {info.name: info for info in (
    FieldInfo('film_pressure', 'Film pressure', unit='Pa', signed=True, cmap='RdBu_r'),
    FieldInfo('film_gap', 'Film gap', unit='m'),
    FieldInfo('film_flow_x', 'Film flow per width x', unit='m^2/s', signed=True, cmap='RdBu_r'),
    FieldInfo('film_flow_y', 'Film flow per width y', unit='m^2/s', signed=True, cmap='RdBu_r'))}
FILM_IGNORED = 'the plate is solved as if there were no fluid: its mass, damping and pressure are missing'
_COMPONENTS = 3             # plate dofs per node: w first
_TOLERANCE = 1e-6           # last Newton update: gap change / gap and pressure change / pressure scale (quadratic: the
#                             error left is about its square)
_MAX_ITERATIONS = 40
_DAMPED_AFTER = 20          # iterations before every further step is halved (a cycle between valve states)
GAP_CLOSURE = 0.8           # largest share of a gap one Newton step may take away
_SMALLEST_RAMP = 2.0 ** -7
_NEARLY_CLOSED = 0.05       # gap / drawn gap below which the result is reported
_LAMINAR_REYNOLDS = 2000.0  # 2 rho |q| / mu (hydraulic diameter 2 h)
_INERTIA_SHARE = 0.1        # left-out inertia pressure / largest film pressure that is reported
_DEFLECTION_SHARE = 0.5     # |w| / thickness beyond which the linear plate is reported


class _NotConverged(Exception):
    pass


@dataclass(frozen=True, eq=False)
class FilmZone:
    """One fluid_film feature: bool mask of its mesh elements, gap (n_elements, 3) [m] at their corners (read under the
    mask), viscosity [Pa s], density [kg/m^3] (0: no check of the left-out inertia)."""
    name: str
    mask: np.ndarray
    gap: np.ndarray
    viscosity: float
    density: float


@dataclass(eq=False)
class FilmPort:
    """One port on mesh edges (those beside a film element count) or on whole elements (bool mask); source 'pressure'
    (value(t) [Pa] behind the resistance [Pa s/m^3], valve, closed_ratio) or 'flow' (value(t) [m^3/s] into the film);
    nodes: its mesh nodes (PlateFilm.bind); pressure at the film [Pa], inflow flow [m^3/s] and, in time, the volume
    [m^3] that entered so far."""
    name: str
    source: str
    value: object
    edges: np.ndarray | None = None
    cells: np.ndarray | None = None
    nodes: np.ndarray | None = None
    resistance: float = 0.0
    valve: str = 'none'
    closed_ratio: float = 1.0
    pressure: float = 0.0
    flow: float = 0.0
    volume: float = 0.0

    def find_nodes(self, mesh, film) -> None:
        """nodes of the port on the film (bool per mesh element); ValueError for a port off it."""
        if self.cells is not None:
            if np.any(self.cells & ~film):
                raise ValueError(f"film_opening '{self.name}' reaches beyond the fluid_film: it needs a gap everywhere")
            self.nodes = np.unique(mesh.triangles[self.cells][:, :3].astype(np.int64))
        else:
            beside = np.asarray(mesh.edge_elements)[self.edges]
            touching = np.any((beside >= 0) & film[np.maximum(beside, 0)], axis=1)
            self.nodes = np.unique(np.asarray(mesh.edges)[self.edges[touching]].astype(np.int64))
        if not self.nodes.size:
            raise ValueError(f"film port '{self.name}' does not lie on the fluid_film")

    @property
    def held(self) -> bool:
        return self.source == 'pressure' and self.resistance == 0.0

    def inflow(self, value, pressure) -> tuple:
        """(Q_in [m^3/s], -dQ_in/dP >= 0) of a port that is not held, at the film pressure P."""
        if self.source == 'flow':
            return value, 0.0
        drop = value - pressure
        against = (self.valve == 'inflow' and drop < 0.0) or (self.valve == 'outflow' and drop > 0.0)
        conductance = 1.0 / (self.resistance * (self.closed_ratio if against else 1.0))
        return conductance * drop, conductance


def cubic_mean(gap) -> tuple:
    """(mean of h^3 over the triangle (m,), its derivatives (m, 3)) of the linear gap with corner values (m, 3)."""
    first = gap.sum(axis=1)
    second = (gap ** 2).sum(axis=1)
    third = (gap ** 3).sum(axis=1)
    pairs = 0.5 * (first ** 2 - second)
    mean = (first ** 3 + 3.0 * first * second + 2.0 * third) / 60.0
    return mean, (gap ** 2 + gap * first[:, None] + (second + pairs)[:, None]) / 10.0


class PlateFilm:
    """The film of one plate (module header). Zones, ports and monitors are added before the first solve; bind() takes
    the assembled plate, solve() returns its displacement with the film, load the force of the film on it."""

    def __init__(self, plate):
        self._plate = plate
        self._label = plate._label
        self.domain = domain = plate.domain
        self.zones = []
        self.ports = []
        self.monitors = []        # (FieldProbe, quantity, port name or None)
        self.sign = None
        self.bound = False
        self.n_iterations = self.n_solves = 0
        self.load = None          # (n_dofs,) force of the film on the plate in the last solve
        self.nodal_pressure = np.zeros(domain.mesh.n_points)
        self._deflection = np.zeros(domain.mesh.n_points)   # w of the last solve: the start of the next step
        self._unknowns = None     # pressure unknowns of the last solve (start of the next Newton)
        self._gap = None          # (m, 3) corner gaps of the last solve
        self._flow = None         # (m, 2) mean flow per width
        self._steps = 0
        self._peaks = [0.0, 0.0]  # largest left-out acceleration pressure and film pressure over the steps [Pa]

    # ---- features ----
    def add_zone(self, name, mask, gap, viscosity, density, side) -> FilmZone:
        sign = SIDES[side]
        if self.sign not in (None, sign):
            raise ValueError(f"{self._label()}: fluid_film '{name}' lies on the other side of the plate than the films "
                             'before it: one side only')
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        gap = np.asarray(gap, dtype=np.float64)
        if not mask.any():
            raise ValueError(f"{self._label()}: fluid_film '{name}' covers no mesh element")
        if not (np.isfinite(gap[mask]).all() and (gap[mask] > 0.0).all()):
            raise ValueError(f"{self._label()}: fluid_film '{name}': the gap must be finite and > 0 everywhere")
        viscosity, density = float(viscosity), float(density)
        if not (math.isfinite(viscosity) and viscosity > 0.0 and math.isfinite(density) and density >= 0.0):
            raise ValueError(f"{self._label()}: fluid_film '{name}': viscosity > 0 and density >= 0 needed, got "
                             f'{viscosity!r}, {density!r}')
        self.sign = sign
        zone = FilmZone(name, mask, gap, viscosity, density)
        self.zones.append(zone)
        self.bound = False
        return zone

    def add_port(self, port) -> FilmPort:
        if port.source not in PORT_SOURCES or port.valve not in VALVES:
            raise ValueError(f"{self._label()}: port '{port.name}': unknown source {port.source!r} or valve "
                             f'{port.valve!r}')
        if not (math.isfinite(port.resistance) and port.resistance >= 0.0 and port.closed_ratio >= 1.0):
            raise ValueError(f"{self._label()}: port '{port.name}': flow_resistance >= 0 and closed_ratio >= 1 needed")
        if port.valve != 'none' and (port.source != 'pressure' or port.resistance == 0.0):
            raise ValueError(f"{self._label()}: port '{port.name}': a check valve needs source pressure and "
                             'flow_resistance > 0')
        self.ports.append(port)
        self.bound = False
        return port

    def add_monitor(self, quantity, port_name) -> FieldProbe:
        """Timeseries of one of MONITOR_UNITS per solve or time step; port_name: the port of a PORT_QUANTITIES one."""
        probe = FieldProbe(0, 0, quantity)
        self.monitors.append((probe, quantity, port_name if quantity in PORT_QUANTITIES else None))
        self.bound = False
        return probe

    # ---- numbering and constant matrices ----
    def bind(self, stiffness, free) -> None:
        """Numbering, constant matrices and checks for the assembled plate: K (host CSR over every dof) and its free
        dofs (int64)."""
        import scipy.sparse

        from .plate import triangle_gradients
        from .plate_shell_dynamics import restrict
        if not self.zones:
            raise ValueError(f'{self._label()}: film ports or monitors without a fluid_film')
        self._port_named = {port.name: port for port in self.ports}
        for _, quantity, name in self.monitors:
            if name is not None and name not in self._port_named:
                raise ValueError(f"{self._label()}: a film_monitor of {quantity} names '{name}', which is no port")
        mesh = self.domain.mesh
        window = np.asarray(to_host(self.domain.window_elements()), dtype=bool)
        owner = np.full(mesh.n_elements, -1, dtype=np.int64)
        for index, zone in enumerate(self.zones):
            owner[zone.mask & window] = index
        for index, zone in enumerate(self.zones):
            if not np.any(owner == index):
                raise ValueError(f"{self._label()}: fluid_film '{zone.name}' is covered by later fluid_film features")
        elements = np.flatnonzero(owner >= 0)
        self.elements, self._owner = elements, owner[elements]
        corners = mesh.triangles[elements][:, :3].astype(np.int64)
        self._corners = corners
        points = np.asarray(mesh.points, dtype=np.float64)[corners]
        self._area, self._gradients = triangle_gradients(points, self._label())
        self._laplace = np.einsum('mid,mjd->mij', self._gradients, self._gradients)
        self._drawn_gap = np.empty((len(elements), 3))
        self._viscosity = np.empty(len(elements))
        self._density = np.empty(len(elements))
        for index, zone in enumerate(self.zones):
            mine = self._owner == index
            self._drawn_gap[mine] = zone.gap[elements[mine]]
            self._viscosity[mine], self._density[mine] = zone.viscosity, zone.density
        n_points = int(mesh.n_points)
        pattern = np.array([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
        rows, columns = np.repeat(corners, 3, axis=1).ravel(), np.tile(corners, (1, 3)).ravel()
        self._mass = scipy.sparse.csr_matrix(((self._area[:, None, None] * pattern).ravel(), (rows, columns)),
                                             shape=(n_points, n_points))
        # pressure unknown per node: -1 = no film or held, one per port that is not held
        film_nodes = np.zeros(n_points, dtype=bool)
        film_nodes[corners] = True
        unknown = np.full(n_points, -1, dtype=np.int64)
        taken = np.full(n_points, -1, dtype=np.int64)
        for index, port in enumerate(self.ports):
            port.find_nodes(mesh, owner >= 0)
            shared = taken[port.nodes]
            if np.any(shared >= 0):
                other = self.ports[int(shared[shared >= 0][0])].name
                raise ValueError(f"{self._label()}: ports '{other}' and '{port.name}' touch each other (each port has "
                                 'one pressure): leave a stretch of wall or film between them')
            taken[port.nodes] = index
        inner = np.flatnonzero(film_nodes & (taken < 0))
        unknown[inner] = np.arange(inner.size)
        count = inner.size
        self._port_unknown = []
        for port in self.ports:
            if port.held:
                self._port_unknown.append(-1)
            else:
                unknown[port.nodes] = count
                self._port_unknown.append(count)
                count += 1
        self._n_pressure = int(count)
        if self._unknowns is None or self._unknowns.size != self._n_pressure:
            self._unknowns = np.zeros(self._n_pressure)
        self._node_unknown = unknown
        self._node_numbered = np.flatnonzero(unknown >= 0)
        self._closed_regions = self._regions_without_pressure(np.flatnonzero(film_nodes), corners)
        # the plate: free dofs, K_ff, C = s T^T B on the free deflections
        self._free = np.asarray(free, dtype=np.int64)
        self._stiffness = restrict(stiffness, self._free)
        self._n_dofs = int(stiffness.shape[0])
        free_index = np.full(self._n_dofs, -1, dtype=np.int64)
        free_index[self._free] = np.arange(self._free.size)
        self._deflection_index = free_index[::_COMPONENTS]        # (n_points,) of w, -1 = held
        mass = self._mass.tocoo()
        self._coupling = self._reduced(mass.row, mass.col, self.sign * mass.data)
        diagonal = self._stiffness.diagonal()
        self._plate_scale = 1.0 / np.sqrt(np.where(diagonal > 0.0, diagonal, 1.0))
        # element entries of A (film rows, pressure columns) and D (film rows, deflection columns)
        node_rows, node_columns = np.repeat(corners[:, :, None], 3, axis=2), np.repeat(corners[:, None, :], 3, axis=1)
        self._pattern = (node_rows.ravel(), node_columns.ravel())
        self.bound = True

    def _reduced(self, nodes, columns, values):
        """CSR (pressure unknowns, free plate dofs) of node-node entries (film node, deflection node)."""
        import scipy.sparse
        rows, columns = self._node_unknown[nodes], self._deflection_index[columns]
        kept = (rows >= 0) & (columns >= 0)
        return scipy.sparse.csr_matrix((values[kept], (rows[kept], columns[kept])),
                                       shape=(self._n_pressure, self._free.size))

    def _regions_without_pressure(self, nodes, corners) -> list:
        """A node of every connected film region that no port with source pressure touches."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        n_points = self._node_unknown.size
        first, second = [np.repeat(corners[:, 0], 3)], [corners.ravel()]
        for port in self.ports:   # one port joins the regions it touches
            first.append(np.full(port.nodes.size, port.nodes[0]))
            second.append(port.nodes)
        first, second = np.concatenate(first), np.concatenate(second)
        graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, second)), shape=(n_points, n_points))
        _, labels = connected_components(graph, directed=False)
        fed = {int(labels[port.nodes[0]]) for port in self.ports if port.source == 'pressure'}
        found, index = np.unique(labels[nodes], return_index=True)
        return [int(nodes[position]) for label, position in zip(found, index) if int(label) not in fed]

    # ---- solve ----
    def solve(self, loads, t, dt, guess) -> np.ndarray:
        """Displacement (n_dofs,) of the plate under the loads f(t) and the film: the stationary state (dt None) or the
        end of a step of dt from the last one. guess: a displacement to start Newton from."""
        values = [float(port.value(t)) for port in self.ports]
        if not np.isfinite(values).all():
            raise ValueError(f'{self._label()}: a port pressure or flow is not finite at t = {t:g} s')
        start = np.zeros(self._n_dofs)
        start[self._free] = guess[self._free]
        if np.any(self._gaps(start) <= 0.0):
            start = np.zeros(self._n_dofs)
        if dt is None and self._closed_regions:
            x, y = (float(value) for value in self.domain.mesh.points[self._closed_regions[0]])
            raise ValueError(f'{self._label()}: the film region at x = {x:.4g}, y = {y:.4g} m has no port with source '
                             'pressure, so its stationary pressure is undefined: add one (or solve in time)')
        try:
            state = self._newton(loads, values, dt, start, self._unknowns)
        except _NotConverged as failure:
            if dt is not None:
                raise ValueError(f'{self._label()}: the plate with its film did not converge at t = {t:g} s '
                                 f'({failure}). {self._advice()} A smaller time_step may help') from None
            state = self._ramped(loads, values)
        self._accept(*state, values, dt)
        return state[0]

    def _advice(self) -> str:
        return ('The plate probably touches the wall or snaps towards it: contact is not modelled, so the gap must '
                'stay open.')

    def _ramped(self, loads, values):
        """The stationary state reached from rest by raising every load and port value together."""
        displacement, unknowns = np.zeros(self._n_dofs), np.zeros(self._n_pressure)
        level, step = 0.0, 0.5
        while level < 1.0:
            target = min(1.0, level + step)
            try:
                displacement, unknowns = self._newton(target * loads, [target * value for value in values], None,
                                                      displacement, unknowns)
            except _NotConverged as failure:
                step *= 0.5
                if step < _SMALLEST_RAMP:
                    raise ValueError(f'{self._label()}: no stationary state of the plate with its film found beyond '
                                     f'{100.0 * level:.3g} % of the loads ({failure}). {self._advice()}') from None
                continue
            level, step = target, min(0.5, 1.5 * step)
        return displacement, unknowns

    def _gaps(self, displacement) -> np.ndarray:
        return self._drawn_gap + self.sign * displacement[::_COMPONENTS][self._corners]

    def _node_pressures(self, unknowns, values) -> np.ndarray:
        pressure = np.zeros(self._node_unknown.size)
        pressure[self._node_numbered] = unknowns[self._node_unknown[self._node_numbered]]
        for port, value in zip(self.ports, values):
            if port.held:
                pressure[port.nodes] = value
        return pressure

    def _film_load(self, pressure) -> np.ndarray:
        load = np.zeros(self._n_dofs)
        load[::_COMPONENTS] = self.sign * (self._mass @ pressure)
        return load

    def _node_inflow(self, displacement, gap_mean, slope, dt) -> np.ndarray:
        """R_i [m^3/s]: the flow entering the film at every node (module header); slope (m, 3) = grad psi_i . grad p."""
        conductance = self._area * gap_mean / (12.0 * self._viscosity)
        inflow = scatter_local(self._node_unknown.size, self._corners, conductance[:, None] * slope)
        if dt is not None:
            inflow += self._mass @ (self.sign * (displacement[::_COMPONENTS] - self._deflection)) / dt
        return inflow

    def _newton(self, loads, values, dt, displacement, unknowns):
        """(displacement, pressure unknowns) of the coupled system (module header); _NotConverged."""
        import scipy.sparse

        from ...solvers.sparse_direct import _host_superlu, superlu_solve
        displacement, unknowns = displacement.copy(), unknowns.copy()
        free, corners, n_free = self._free, self._corners, self._free.size
        tau = 1.0 if dt is None else float(dt)
        reference = max((abs(value) for port, value in zip(self.ports, values) if port.source == 'pressure'),
                        default=0.0)
        reference = max(reference, float(np.abs(loads[::_COMPONENTS]).sum() / self._area.sum()))
        if dt is not None:   # a film at rest again (moment loads only) has no pressure but round-off to compare with
            reference = max(reference, self._peaks[1])
        log = active_log()
        stream = None if log is None else self._stream()
        change = math.inf
        for iteration in range(1, _MAX_ITERATIONS + 1):
            gap = self._gaps(displacement)
            pressure = self._node_pressures(unknowns, values)
            gap_mean, gap_slope = cubic_mean(gap)
            slope = np.einsum('mij,mj->mi', self._laplace, pressure[corners])
            inflow = self._node_inflow(displacement, gap_mean, slope, dt)
            film_residual = np.bincount(self._node_unknown[self._node_numbered], weights=inflow[self._node_numbered],
                                        minlength=self._n_pressure)
            port_slope = np.zeros(self._n_pressure)
            for port, value, index in zip(self.ports, values, self._port_unknown):
                if index >= 0:
                    flow, port_slope[index] = port.inflow(value, unknowns[index])
                    film_residual[index] -= flow
            plate_residual = (self._stiffness @ displacement[free]
                              - (loads + self._film_load(pressure))[free])
            factor = self._area / (12.0 * self._viscosity)
            rows, columns = self._pattern
            conduction = ((factor * gap_mean)[:, None, None] * self._laplace).ravel()
            row, column = self._node_unknown[rows], self._node_unknown[columns]
            kept = (row >= 0) & (column >= 0)
            film = scipy.sparse.csr_matrix((conduction[kept], (row[kept], column[kept])),
                                           shape=(self._n_pressure, self._n_pressure))
            film = film + scipy.sparse.diags(port_slope)
            by_gap = (self.sign * factor)[:, None, None] * slope[:, :, None] * gap_slope[:, None, :]
            lower = tau * self._reduced(rows, columns, by_gap.ravel())
            diagonal = tau * film.diagonal()
            if dt is not None:
                lower = lower + self._coupling
                diagonal = diagonal + self._coupling.power(2) @ self._plate_scale ** 2
            scale = np.concatenate([self._plate_scale,
                                    1.0 / np.sqrt(np.where(diagonal > 0.0, diagonal, 1.0))])
            matrix = self._stiffness   # every film node held by ports: their pressures are plain loads
            if self._n_pressure:
                matrix = scipy.sparse.bmat([[matrix, -self._coupling.T], [lower, tau * film]], format='csr')
            scaling = scipy.sparse.diags(scale)
            rhs = -scale * np.concatenate([plate_residual, tau * film_residual])
            try:
                factorised = _host_superlu((scaling @ matrix @ scaling).tocsc())
            except RuntimeError as exc:   # 'Factor is exactly singular'
                raise ValueError(f'{self._label()}: singular system of the plate and its film ({exc}): a film region '
                                 'without a pressure port under a plate that cannot move, or a free rigid motion of '
                                 'the plate') from None
            update = scale * superlu_solve(factorised, rhs)
            self.n_iterations += 1
            if not np.isfinite(update).all():
                raise _NotConverged('a non-finite update')
            step = np.zeros(self._n_dofs)
            step[free] = update[:n_free]
            relative = self.sign * step[::_COMPONENTS][corners] / gap
            pressure_step = float(np.abs(update[n_free:]).max(initial=0.0))
            pressure_scale = max(reference, float(np.abs(pressure).max(initial=0.0)))
            change = max(float(np.abs(relative).max()),
                         pressure_step / pressure_scale if pressure_scale > 0.0 else pressure_step)
            if log is not None:
                log.add(stream, iteration, change)
            closing = float(-relative.min())
            damping = min(1.0, GAP_CLOSURE / closing) if closing > 0.0 else 1.0
            if change > _TOLERANCE and iteration > _DAMPED_AFTER:
                damping *= 0.5
            displacement += damping * step
            unknowns += damping * update[n_free:]
            if change <= _TOLERANCE:
                return displacement, unknowns
        raise _NotConverged(f'relative change {change:.2g} after {_MAX_ITERATIONS} Newton iterations')

    def _stream(self):
        name = self._plate.name
        return IterationStream(f'{name}/film', name, 'solving the plate together with its fluid film',
                               'Newton', 'largest relative change of the gap and the film pressure',
                               tolerance=_TOLERANCE)

    def _accept(self, displacement, unknowns, values, dt):
        """Take the converged state: pressures, port flows and volumes, load on the plate, checks."""
        gap = self._gaps(displacement)
        pressure = self._node_pressures(unknowns, values)
        gap_mean, _ = cubic_mean(gap)
        slope = np.einsum('mij,mj->mi', self._laplace, pressure[self._corners])
        inflow = self._node_inflow(displacement, gap_mean, slope, dt)
        for port in self.ports:
            port.pressure = float(pressure[port.nodes[0]])
            port.flow = float(inflow[port.nodes].sum())
            if dt is not None:
                port.volume += dt * port.flow
        gradient = np.einsum('mid,mi->md', self._gradients, pressure[self._corners])
        flow = -(gap_mean / (12.0 * self._viscosity))[:, None] * gradient
        previous = self._flow if self._steps else None
        self._check_state(gap, pressure, flow, previous, displacement, dt)
        self._gap, self._flow, self._unknowns = gap, flow, unknowns
        self.nodal_pressure = pressure
        self._deflection = displacement[::_COMPONENTS].copy()
        self.load = self._film_load(pressure)
        self.n_solves += 1
        if dt is not None:
            self._steps += 1

    def _check_state(self, gap, pressure, flow, previous, displacement, dt):
        """Report (once each) what lies outside the lubrication film and the linear plate."""
        check, label = model_check_of(self.domain), self._label()
        thickness = 0.0 if self._plate.layers else self._plate.thickness   # layers: no one thickness, no check
        smallest = float((gap / self._drawn_gap).min())
        if smallest < _NEARLY_CLOSED:
            check.warn(f'{label}: the film gap falls to {100.0 * smallest:.2g} % of the drawn one',
                       'contact is not modelled, and a real wall is not flat at this scale', key=(label, 'film closed'))
        deflection = float(np.abs(displacement[::_COMPONENTS]).max())
        if thickness > 0.0 and deflection > _DEFLECTION_SHARE * thickness:
            check.warn(f'{label}: the deflection {deflection:.3g} m exceeds half the plate thickness',
                       'the plate is linear: one held all around also stretches there, which makes it stiffer than '
                       'computed (a plate free to draw in at some edge does not)', key=(label, 'film large deflection'))
        speed = np.linalg.norm(flow, axis=1)
        reynolds = float((2.0 * self._density * speed / self._viscosity).max())
        if reynolds > _LAMINAR_REYNOLDS:
            check.warn(f'{label}: Reynolds number {reynolds:.3g} in the film',
                       'the flow would not stay laminar, so the real flow resistance is higher',
                       key=(label, 'film turbulent'))
        largest = float(np.abs(pressure).max(initial=0.0))
        height = gap.mean(axis=1)
        kinetic = float((self._density * (speed / height) ** 2).max())
        if kinetic > _INERTIA_SHARE * largest > 0.0:
            check.warn(f'{label}: the kinetic pressure rho u^2 = {kinetic:.3g} Pa in the film is not small against its '
                       f'pressure {largest:.3g} Pa', 'inertia of the fluid is left out: losses at entrances, exits and '
                       'steps of the gap are missing', key=(label, 'film kinetic'))
        if dt is not None and previous is not None:
            acceleration = self._density * np.linalg.norm(flow - previous, axis=1) / (height * dt)
            area = float(self._area.sum())
            self._peaks[0] = max(self._peaks[0], float(self._area @ acceleration) / area * math.sqrt(area))
        self._peaks[1] = max(self._peaks[1], largest)
        if self._peaks[0] > _INERTIA_SHARE * self._peaks[1]:
            check.warn(f'{label}: accelerating the fluid would take about {self._peaks[0]:.3g} Pa, not small against '
                       f'the film pressure {self._peaks[1]:.3g} Pa', 'inertia of the fluid is left out, so fast '
                       'changes come out too fast and resonances are missing (after a sudden change this only concerns '
                       'a time of about rho h^2 / (10 mu))', key=(label, 'film acceleration'))

    # ---- results ----
    def _require_solved(self):
        if self._gap is None:
            raise ResultNotSolved(f'{self._label()}: the fluid film was not part of the last solve')

    def volume(self, zone=None) -> float:
        """Fluid volume [m^3] under the plate (of one zone)."""
        self._require_solved()
        volumes = self._area * self._gap.mean(axis=1)
        return float(volumes.sum() if zone is None else volumes[self._owner == self.zones.index(zone)].sum())

    def force(self, zone=None) -> float:
        """Force [N] of the film along +z on the plate (of one zone)."""
        self._require_solved()
        forces = self.sign * self._area * self.nodal_pressure[self._corners].mean(axis=1)
        return float(forces.sum() if zone is None else forces[self._owner == self.zones.index(zone)].sum())

    def zone_result(self, zone) -> dict:
        """{F_z [N], volume [m^3], minimum_gap [m], maximum_pressure, minimum_pressure [Pa]} of one fluid_film."""
        self._require_solved()
        mine = self._owner == self.zones.index(zone)
        pressures = self.nodal_pressure[self._corners[mine]]
        return {'F_z': self.force(zone), 'volume': self.volume(zone), 'minimum_gap': float(self._gap[mine].min()),
                'maximum_pressure': float(pressures.max()), 'minimum_pressure': float(pressures.min())}

    def record(self, t, replace_same_time) -> None:
        """One sample of every monitor at t."""
        for probe, quantity, name in self.monitors:
            if name is not None:
                port = self._port_named[name]
                value = {'port_flow': port.flow, 'port_volume': port.volume, 'port_pressure': port.pressure}[quantity]
            elif quantity == 'film_volume':
                value = self.volume()
            else:
                value = self.force() if quantity == 'film_force' else float(self._gap.min())
            probe.record_value(np.float32(value), t, replace_same_time)

    def _element_values(self, component) -> np.ndarray:
        if component == 'film_pressure':
            return self.nodal_pressure[self._corners].mean(axis=1)
        if component == 'film_gap':
            return self._gap.mean(axis=1)
        return self._flow[:, 0 if component == 'film_flow_x' else 1]

    def element_output(self, component) -> np.ndarray:
        """(n_elements,) values of a FILM_FIELD_INFOS field (element means), 0 off the film and before a solve with it
        (modes that leave it out)."""
        full = np.zeros(self.domain.n_elements)
        if self._gap is not None:
            full[self.elements] = self._element_values(component)
        return full

    def value_at_node(self, node, component) -> float:
        """The nodal pressure; gap and flow: the mean over the film elements at the node."""
        self._require_solved()
        touching = np.flatnonzero(np.any(self._corners == node, axis=1))
        if not touching.size:
            raise ValueError(f'{self._label()}: probe node {node} touches no film element')
        if component == 'film_pressure':
            return float(self.nodal_pressure[node])
        return float(self._element_values(component)[touching].mean())

    # ---- snapshots ----
    def state(self) -> dict:
        """Host copies for a solution_state."""
        copied = {name: None if value is None else value.copy() for name, value in (
            ('load', self.load), ('nodal_pressure', self.nodal_pressure), ('_deflection', self._deflection),
            ('_unknowns', self._unknowns), ('_gap', self._gap), ('_flow', self._flow))}
        return {'arrays': copied, 'steps': self._steps, 'peaks': list(self._peaks),
                'ports': [(port.pressure, port.flow, port.volume) for port in self.ports]}

    def step_back(self, state) -> None:
        """Back to the state() at the start of the last step, which is then solved again; the pressures reached stay the
        start of its Newton iteration."""
        reached = self._unknowns
        self.restore(state)
        self._unknowns = reached

    def restore(self, state) -> None:
        for name, value in state['arrays'].items():
            setattr(self, name, None if value is None else value.copy())
        self._steps, self._peaks = state['steps'], list(state['peaks'])
        for port, values in zip(self.ports, state['ports']):
            port.pressure, port.flow, port.volume = values
