"""Piezoelectric plane strain (setting piezoelectric of solid_mechanics): a nodal Q1 potential
phi on the solid's own nodes, the symmetric coupled operator [[K_uu, K_uphi], [K_phiu, -K_phiphi]], electrodes, the
static host SuperLU solve, the coupled modal pencil and the harmonic solve; host numpy (scipy inside functions).
PiezoSystem and the electrode map work on dof indices, so the 3D tetrahedra solid (piezo_fem3d, block layout) shares
them."""
# 2D unknowns per node (u_x, u_y, phi), dof = 3 node + component (system.ElasticPattern with 3 components). Electric
# enthalpy h = 1/2 S c S + grad(phi) . e S - 1/2 grad(phi) . eps grad(phi), reduced Voigt S = (u_x,x, u_y,y, u_x,y +
# u_y,x), e the in-plane block [[e11, e12, e16], [e21, e22, e26]] [C/m^2] (T = c S - e^T E, D = e S + eps E, E = -grad
# phi), eps = eps0 eps_dc (clamped). Stationarity: K_uu u + K_uphi phi = f (u rows) and K_phiu u - K_phiphi phi = -q (phi
# rows = int grad N . D), so an electrode carries Q = -sum over its nodes of (A x)_phi [C/m] and a support the reaction
# (A x)_u - f. Pyroelectric polarisation P = p^S dT (static solves): D = e S + eps E + P, so the phi rows gain the load
# -int grad N . P and int grad N . D = A x - that load (the product solve_static returns). Element integrals exact on a
# x b rectangles: int N_k,x N_l,x = s_kx s_lx (1 + delta_y) b / (6 a), int N_k,y N_l,y = s_ky s_ly (1 + delta_x) a / (6
# b), int N_k,x N_l,y = s_kx s_ly / 4 (as system.stiffness_stencil).
# Electrodes: 'voltage' holds phi on its nodes (the voltage in a static solve, 0 in a modal one: short circuit),
# 'floating' ties them to one master phi carrying the net charge (static) or 0 (modal: open circuit). The column map G
# (x = G x_r) does the tying and scales every phi by s = sqrt(max K_uu diagonal / max K_phiphi diagonal), so the reduced
# G^T A G has balanced blocks (c ~ 1e11 Pa against eps ~ 1e-10 F/m) for SuperLU's threshold pivoting; G^T M G = M (the
# mass has no phi part, so phi rows of the pencil are massless: ARPACK mode 3 takes a semi-definite M).
# 'resistive_load' (tetrahedra and triangles): tied like a floating electrode, its master row closes through R to
# ground: j omega Q = -V / R, so the reduced master row gains j s^2 / (omega R) x_master (the eigenfrequency study:
# ModalPencil kind 'loaded'; the frequency response: HarmonicSystem's load term); a static solve refuses it.
# Pencil operator (set_pencil): the modal and harmonic solves may use another operator than the static one, of the same
# layout: an elastic PML's stretched blocks and / or K_sigma of a prestress. Free set, scale s and the static solve stay
# those of the real operator. Bloch ties (bloch = (master, phase) over the coupled dofs, piezo_triangles): x = G P x_r
# with P square, x_i = phase_i x_master(i), so a dof index is its own reduced column (charges and loads name dofs); real
# phases (+1, -1) keep the pencil symmetric (HarmonicSystem), others make P^H A P neither symmetric nor (with a loss or
# a PML) Hermitian: BlochHarmonicSystem, a general complex LU per frequency. The charge of an electrode that reaches
# both periodic sides folds the image rows back, sum conj(phase_i) (A x)_i: the charge of one period.
import math
from dataclasses import dataclass, replace

import numpy as np

from ...core.constants import EPS0
from ...fem.assembly import congruence
from ...solvers.sparse_direct import factorize_host
from .gas_film import harmonic_system as film_harmonic_system
from .modal import ModalPencil, ModalSolve
from .piezo_mirror import PotentialPlanes
from .system import LOCAL_NODES, ElasticPattern, mass_stencil, stiffness_stencil

PIEZO_COMPONENTS = 3
DISPLACEMENT_COMPONENTS = 2
ELECTRODE_CONNECTIONS = ('voltage', 'floating')
RESISTIVE_LOAD = 'resistive_load'   # triangles and tetrahedra: PiezoSystem's load term
_SLOPE_SIGN = (-1.0, 1.0)   # derivative sign of the lower / upper 1D linear shape function (as system)


@dataclass(frozen=True, eq=False)
class Electrode:
    """Runtime object of an electrode feature: name, its potential dofs (host int64, coupled numbering), connection
    ('voltage' | 'floating' | 'resistive_load'), voltage [V] (held, static solves), net charge [C/m 2D, C 3D] (floating,
    static solves) and load_resistance [Ohm] to ground (resistive_load); charge and resistance of the whole electrode
    where mirror planes cut it (piezo_mirror)."""
    name: str
    dofs: np.ndarray
    connection: str
    voltage: float = 0.0
    charge: float = 0.0
    load_resistance: float = 50.0


def interleaved_layout(n_nodes):
    """(displacement dofs (2 n,), potential dofs (n,)) int64 of the 2D layout dof = 3 node + component, node-major."""
    nodes = np.arange(int(n_nodes), dtype=np.int64)
    displacement = (PIEZO_COMPONENTS * nodes[:, None] + np.arange(DISPLACEMENT_COMPONENTS)).reshape(-1)
    return displacement, PIEZO_COMPONENTS * nodes + 2


def node_potential_dofs(nodes):
    """Int64 2D potential dofs of a host bool node mask (any shape, C order = node index)."""
    return PIEZO_COMPONENTS * np.flatnonzero(np.asarray(nodes, dtype=bool).ravel()) + 2


def coupled_stencil(elastic, piezo, permittivity, dx_elements, dy_elements):
    """(nx_nodes, ny_nodes, 3, 3, 3, 3) float64 stencil [per m of depth] of the coupled operator from host window element
    arrays: elastic (c11, c12, c22, c66, c16, c26) [Pa], piezo (e11, e12, e16, e21, e22, e26) [C/m^2], relative
    permittivity (eps_xx, eps_yy, eps_xy), widths [m]."""
    c11, c12, c22, c66, c16, c26 = elastic
    n_x, n_y = c11.shape
    stencil = np.zeros((n_x + 1, n_y + 1, PIEZO_COMPONENTS, 3, 3, PIEZO_COMPONENTS), dtype=np.float64)
    stencil[:, :, :2, :, :, :2] = stiffness_stencil(c11, c12, c22, c66, dx_elements, dy_elements, np.float64, xp=np,
                                                    c16=c16, c26=c26)
    e11, e12, e16, e21, e22, e26 = piezo
    eps_xx, eps_yy, eps_xy = (EPS0 * values for values in permittivity)
    ratio_x = dy_elements[None, :] / (6.0 * dx_elements[:, None])   # b / (6 a)
    ratio_y = dx_elements[:, None] / (6.0 * dy_elements[None, :])   # a / (6 b)
    for k_x, k_y in LOCAL_NODES:
        target = stencil[k_x:k_x + n_x, k_y:k_y + n_y]
        for l_x, l_y in LOCAL_NODES:
            s_kx, s_ky, s_lx, s_ly = (_SLOPE_SIGN[index] for index in (k_x, k_y, l_x, l_y))
            mass_x = 2.0 if k_x == l_x else 1.0   # 1D mass factor (1 + delta)
            mass_y = 2.0 if k_y == l_y else 1.0
            di, dj = l_x - k_x + 1, l_y - k_y + 1
            gradient_xx = s_kx * s_lx * mass_y * ratio_x   # int N_k,x N_l,x
            gradient_yy = s_ky * s_ly * mass_x * ratio_y   # int N_k,y N_l,y
            gradient_xy = 0.25 * s_kx * s_ly               # int N_k,x N_l,y
            gradient_yx = 0.25 * s_ky * s_lx               # int N_k,y N_l,x
            # u test k, phi trial l: int grad N_l . e S(N_k e_a); the phi rows are its transpose
            target[:, :, 0, di, dj, 2] += e11 * gradient_xx + e16 * gradient_yx + e21 * gradient_xy + e26 * gradient_yy
            target[:, :, 1, di, dj, 2] += e12 * gradient_yx + e16 * gradient_xx + e22 * gradient_yy + e26 * gradient_xy
            target[:, :, 2, di, dj, 0] += e11 * gradient_xx + e16 * gradient_xy + e21 * gradient_yx + e26 * gradient_yy
            target[:, :, 2, di, dj, 1] += e12 * gradient_xy + e16 * gradient_xx + e22 * gradient_yy + e26 * gradient_yx
            target[:, :, 2, di, dj, 2] -= (eps_xx * gradient_xx + eps_yy * gradient_yy
                                           + eps_xy * (gradient_xy + gradient_yx))
    return stencil


def coupled_operator(elastic, piezo, permittivity, dx_elements, dy_elements):
    """Host scipy CSR over every dof (dof = 3 node + component (u_x, u_y, phi)) of the coupled operator (arguments as
    coupled_stencil). The loss operator of the frequency response is the same call with eta c, zero piezo and -tan_delta
    eps: [[eta K_uu, 0], [0, +tan_delta K_phiphi]]."""
    import scipy.sparse
    n_x, n_y = elastic[0].shape
    pattern = ElasticPattern(n_x + 1, n_y + 1, components=PIEZO_COMPONENTS, xp=np)
    dx_elements = np.asarray(dx_elements, dtype=np.float64)
    dy_elements = np.asarray(dy_elements, dtype=np.float64)
    return pattern.csr(coupled_stencil(elastic, piezo, permittivity, dx_elements, dy_elements), scipy.sparse)


def coupled_mass(density, dx_elements, dy_elements):
    """Host scipy CSR [kg/m per m of depth] over the coupled dofs: the consistent Q1 mass of window element densities
    [kg/m^3] on u, nothing on phi."""
    import scipy.sparse
    n_x, n_y = density.shape
    dx_elements = np.asarray(dx_elements, dtype=np.float64)
    dy_elements = np.asarray(dy_elements, dtype=np.float64)
    stencil = np.zeros((n_x + 1, n_y + 1, PIEZO_COMPONENTS, 3, 3, PIEZO_COMPONENTS), dtype=np.float64)
    stencil[:, :, :2, :, :, :2] = mass_stencil(density, dx_elements, dy_elements, np.float64, xp=np)
    pattern = ElasticPattern(n_x + 1, n_y + 1, components=PIEZO_COMPONENTS, xp=np)
    return pattern.csr(stencil, scipy.sparse)


def polarisation_load(polarisation_x, polarisation_y, dx_elements, dy_elements):
    """(n_nodes,) float64 load of the 2D phi rows [C/m], -int grad N_k . P per m of depth, of a polarisation [C/m^2]
    constant per window element (host (nx, ny) arrays)."""
    half_x = 0.5 * np.asarray(dy_elements, dtype=np.float64)[None, :] * polarisation_x   # |int N_k,x| = b / 2
    half_y = 0.5 * np.asarray(dx_elements, dtype=np.float64)[:, None] * polarisation_y   # |int N_k,y| = a / 2
    n_x, n_y = half_x.shape
    load = np.zeros((n_x + 1, n_y + 1))
    for k_x, k_y in LOCAL_NODES:
        load[k_x:k_x + n_x, k_y:k_y + n_y] -= _SLOPE_SIGN[k_x] * half_x + _SLOPE_SIGN[k_y] * half_y
    return load.reshape(-1)


def _check_ground(masters, label) -> None:
    """ValueError without a voltage electrode (masters of _electrode_map: phi undetermined)."""
    if all(master is not None for master in masters):
        raise ValueError(f'{label()}: a piezoelectric solve needs at least one electrode with connection voltage (0 V = '
                         'ground), else the potential has no reference and the system is singular')


def _electrode_map(electrodes, n_dofs, potential_dofs, scale, label, require_ground=True):
    """(G host CSR, held phi dofs, tied phi dofs, master dof per electrode (None for voltage ones; floating and
    resistive_load ones are tied)) over n_dofs coupled dofs, every potential dof scaled by s; ValueError for an empty
    electrode, two electrodes sharing a potential dof or (require_ground) no voltage electrode (phi undetermined)."""
    import scipy.sparse
    owner = np.full(n_dofs, -1, dtype=np.int64)
    columns = np.arange(n_dofs, dtype=np.int64)
    values = np.ones(n_dofs, dtype=np.float64)
    values[potential_dofs] = scale
    held = np.zeros(n_dofs, dtype=bool)
    tied = np.zeros(n_dofs, dtype=bool)
    masters = []
    for index, electrode in enumerate(electrodes):
        dofs = np.unique(np.asarray(electrode.dofs, dtype=np.int64))
        if dofs.size == 0:
            raise ValueError(f"{label()}: electrode '{electrode.name}' covers no node of the solve window")
        shared = dofs[owner[dofs] >= 0]
        if shared.size:
            raise ValueError(f"{label()}: electrodes '{electrodes[int(owner[shared[0]])].name}' and '{electrode.name}' "
                             f'share {shared.size} node(s) (e.g. where two adjacent faces meet): a node belongs to one '
                             'electrode only, so leave a gap or merge them into one feature')
        owner[dofs] = index
        if electrode.connection == 'voltage':
            held[dofs] = True
            masters.append(None)
        else:
            columns[dofs[1:]] = dofs[0]
            tied[dofs[1:]] = True
            masters.append(int(dofs[0]))
    if require_ground:
        _check_ground(masters, label)
    column_map = scipy.sparse.csr_matrix((values, (np.arange(n_dofs), columns)), shape=(n_dofs, n_dofs))
    return column_map, held, tied, tuple(masters)


class PiezoSystem:
    """Coupled host operator of one assembly over explicit displacement / potential dof indices (2D interleaved, 3D
    block), its electrode reduction G and free dofs (u not held and touching a solid element, active phi neither held nor
    tied); the static solve keeps its factor until the next assembly (runtime: the 'linear' sparse_direct runtime's
    factorize_host, SuperLU or cuDSS LDL^T, counted there; None = a private host SuperLU counted as piezo_*);
    require_ground False: no voltage electrode needed (a Bloch cell whose phase excludes a constant phi). planes: the
    solver's potential_planes() (piezo_mirror: phi = 0 where it is odd, whole electrodes)."""

    def __init__(self, operator, electrodes, displacement_dofs, potential_dofs, held_displacement, label,
                 potential_active=None, runtime=None, previous=None, require_ground=True, components=None, bloch=None,
                 order_sites=None, planes=()):
        operator = operator.tocsr()
        n_dofs = int(operator.shape[0])
        self.displacement_dofs = np.asarray(displacement_dofs, dtype=np.int64)
        self.potential_dofs = np.asarray(potential_dofs, dtype=np.int64)
        # displacement components per node (None: u and phi share their scalar map: 2D 2, 3D 3)
        self.components = (self.displacement_dofs.size // self.potential_dofs.size if components is None
                           else int(components))
        diagonal = operator.diagonal()
        stiffness_diagonal, permittivity_diagonal = diagonal[self.displacement_dofs], -diagonal[self.potential_dofs]
        active = (np.ones(self.potential_dofs.size, dtype=bool) if potential_active is None
                  else np.asarray(potential_active, dtype=bool))
        if not np.all(permittivity_diagonal[active] > 0.0):
            raise ValueError(f'{label()}: {int(np.count_nonzero(~(permittivity_diagonal[active] > 0.0)))} node(s) touch '
                             'no element with a positive permittivity (eps_dc)')
        stiffness_peak = float(stiffness_diagonal.max(initial=0.0))
        if not stiffness_peak > 0.0:
            raise ValueError(f'{label()}: no solid cell (youngs_modulus or c11 > 0) in the solve window')
        self.scale = math.sqrt(stiffness_peak / float(permittivity_diagonal[active].max()))
        self.electrodes = tuple(electrodes)
        self.planes = PotentialPlanes(planes, self.electrodes, label)
        self.column_map, held_potential, tied, self.masters = _electrode_map(
            self.electrodes, n_dofs, self.potential_dofs, self.scale, label,
            require_ground and not self.planes.odd_dofs.size)
        held_potential[self.planes.odd_dofs] = True
        # [(name, master dof, s^2 / R, R)]: the reduced master row gains j s^2 / (omega R) x_master (R x 2 per
        # plane that cuts the electrode: the drawn part carries its share of the current)
        self.loads = tuple((electrode.name, master, self.scale ** 2 / float(electrode.load_resistance)
                            / self.planes.whole_electrode(electrode.name), float(electrode.load_resistance))
                           for electrode, master in zip(self.electrodes, self.masters)
                           if electrode.connection == RESISTIVE_LOAD)
        self._label = label
        self.operator = operator
        self.reduced = congruence(self.column_map, operator)   # G diagonal (no tied electrode): a scaling
        self.held_displacement = np.asarray(held_displacement, dtype=bool).reshape(-1)
        fixed = np.zeros(n_dofs, dtype=bool)
        fixed[self.displacement_dofs] = self.held_displacement | ~(stiffness_diagonal > 0.0)   # held, or not solid
        fixed[self.potential_dofs[~active]] = True
        self.free = ~(fixed | held_potential | tied)
        # the driven solves' map x = T x_r + fixed and its free columns: G, or G P of a Bloch cell (header)
        self._bloch_phase = None
        self._drive_map, self._drive_free = self.column_map, self.free
        self._static_map, self._static_reduced = self.column_map, self.reduced   # a Bloch cell: G P at phase 1
        self._gauge = None          # bloch3d.CellGauge over the coupled dofs of a periodic cell's static solves
        self._dead_load = None      # and the body forces and tractions of its load (set_static_cell)
        if bloch is not None:
            self._tie_bloch(*bloch)
        # (DofMap, its site per coupled dof, bool per element that carries phi) of fem.dissection.expect_order, or None
        self._order_sites = order_sites
        self.pencil_operator = operator   # of the modal and harmonic solves (set_pencil)
        self._runtime = runtime
        self._factor = None
        self._previous = previous   # an earlier factor the runtime may refactorise (cuDSS plan reuse)
        self._harmonic = None       # frequency_response.HarmonicSystem of (mass, loss) = _harmonic_inputs
        self._harmonic_inputs = (None, None)
        self.gas = None             # gas_film.GasCoupling of the solver's films (set before a harmonic solve), or None
        self._harmonic_gas = None   # the one _harmonic holds

    def _tie_bloch(self, master, phase) -> None:
        """The driven solves' map G P of the Bloch ties (master, phase) over the coupled dofs and the static ones' at
        phase 1; ValueError where a periodic pair is held on one side only or a tied electrode reaches a periodic
        side."""
        import scipy.sparse
        master = np.asarray(master, dtype=np.int64)
        phase = np.asarray(phase)
        n_dofs = master.size
        identity = np.arange(n_dofs, dtype=np.int64)
        if np.any(self.free != self.free[master]):
            raise ValueError(f'{self._label()}: {int(np.count_nonzero(self.free != self.free[master]))} dof(s) of a '
                             'periodic side are held while their periodic images are free: let supports and electrodes '
                             'reach both periodic sides alike, or keep them inside the cell')
        paired = master != identity
        on_sides = paired.copy()
        on_sides[master[paired]] = True
        for electrode in self.electrodes:
            if electrode.connection != 'voltage' and on_sides[np.asarray(electrode.dofs, dtype=np.int64)].any():
                raise ValueError(f"{self._label()}: {electrode.connection} electrode '{electrode.name}' touches a "
                                 'periodic side: a tied potential there would contradict its periodic image (keep it '
                                 'inside the cell, or use connection voltage)')
        self._bloch_master = master
        self._tie_phase(phase)
        self._drive_free = self.free & ~paired
        static_ties = scipy.sparse.csr_matrix((np.ones(n_dofs), (identity, master)), shape=(n_dofs, n_dofs))
        self._static_map = (self.column_map @ static_ties).tocsr()
        self._static_reduced = None   # its congruence: made by the first static solve

    def _tie_phase(self, phase) -> None:
        import scipy.sparse
        master = self._bloch_master
        ties = scipy.sparse.csr_matrix((phase, (np.arange(master.size), master)), shape=(master.size, master.size))
        self._bloch_phase = phase
        self._drive_map = (self.column_map @ ties).tocsr()

    def set_bloch_phase(self, phase, require_ground) -> None:
        """New phases of the kept ties (None: a cell tied only in its prolongation) for the modal and driven solves; the
        operator, the static solves (phase 1) and the pairing stay. ValueError without a ground electrode where
        require_ground."""
        if require_ground and not self.planes.odd_dofs.size:
            _check_ground(self.masters, self._label)
        if phase is not None:
            self._tie_phase(np.asarray(phase))
        self._harmonic, self._harmonic_inputs = None, (None, None)   # reduced on the old phases

    def set_static_cell(self, gauge, dead_load, bloch=None) -> None:
        """What the static solves of a periodic cell need: the gauge of its free rigid motions (bloch3d.CellGauge over
        the vector dofs, which come first here, or None), the body forces and tractions of the load on them (its
        balance) and, where they were not given at the start, its ties (master, phase)."""
        self._dead_load = dead_load
        self._gauge = None if gauge is None else gauge.coupled(int(self.operator.shape[0]))
        if bloch is not None and self._bloch_phase is None:
            self._tie_bloch(*bloch)

    def _check_periodic_values(self, fixed, static) -> None:
        """ValueError when held values contradict the phase between the two periodic sides (static: 1)."""
        if self._bloch_phase is None:
            return
        jump = np.abs(fixed - (1.0 if static else self._bloch_phase) * fixed[self._bloch_master])
        # exact pairs up to round-off: a voltage or displacement held at the same value on both sides at phase 1
        if jump.max(initial=0.0) > 1e-9 * np.abs(fixed).max(initial=0.0):
            raise ValueError(f'{self._label()}: a voltage or prescribed displacement on the periodic sides differs '
                             'from its Bloch image (value x exp(-j k L)): with bloch_k != 0 hold 0 there, or keep the '
                             'electrode or support inside the cell')

    def set_pencil(self, operator) -> None:
        """Operator (host CSR of the same layout) of the modal and harmonic solves: an elastic PML's stretched one, a
        prestressed one; the kept HarmonicSystem goes when it is another object."""
        if operator.shape != self.operator.shape:
            raise ValueError(f'{self._label()}: pencil operator of shape {operator.shape}, expected '
                             f'{self.operator.shape}')
        if operator is not self.pencil_operator:
            self.pencil_operator = operator
            self._harmonic, self._harmonic_inputs = None, (None, None)

    def _expect_order(self, runtime, column_map, free, prolongation=None) -> None:
        """The counted elimination order of the operator on the free columns of a map (x = P x_r of them), for the
        SuperLU factorisations of a runtime."""
        if self._order_sites is None or runtime is None:
            return
        from ...fem.dissection import expect_order, free_rows, prolongation_rows
        dofs, sites, elements = self._order_sites
        columns = prolongation_rows(column_map)
        rows = free_rows(free) if prolongation is None else prolongation_rows(prolongation)
        expect_order(runtime, dofs, np.where(columns < 0, -1, rows[columns]), site_of_dof=sites, elements=elements)

    def set_electrode_drive(self, name, voltage=None, charge=None) -> None:
        """New voltage [V] / net charge of electrode `name` (values of time t): the right-hand side only."""
        self.electrodes = tuple(
            electrode if electrode.name != name else
            replace(electrode, voltage=electrode.voltage if voltage is None else float(voltage),
                    charge=electrode.charge if charge is None else float(charge)) for electrode in self.electrodes)
        for electrode in self.electrodes:
            self.planes.check_drive(electrode)

    @property
    def drive_map(self):
        """(T host CSR (n, n), bool free columns) of the driven solves (and of the static ones, at phase 1 in a Bloch
        cell): x = T x_r + fixed."""
        return self._drive_map, self._drive_free

    def fixed_and_load(self, load, held_values) -> tuple:
        """(fixed values, load) host float64 over every dof at the present voltages, the net charges of floating
        electrodes not included (charge_terms)."""
        return self._fixed_and_load(load, held_values)

    def charge_terms(self) -> list:
        """[(master dof, s Q)] subtracted from the reduced right-hand side T^T f (floating electrodes)."""
        return self._charge_terms()

    def release_factor(self) -> None:
        """Free the static factor (a pencil factorisation follows); the next static solve factorises again."""
        factor, self._factor = self._factor, None
        getattr(factor, 'release', lambda: None)()

    @property
    def factor(self):
        """The static factor of the free reduced operator (None before the first static solve)."""
        return self._factor

    def _fixed_and_load(self, load, held_values, static=False):
        """(fixed values, load) host float64 over every dof: held displacements [m] and voltage electrodes at their
        voltage, the load [N/m 2D, N 3D] on the u rows (inputs over displacement_dofs, flattened in their order)."""
        n_dofs = int(self.operator.shape[0])
        fixed = np.zeros(n_dofs, dtype=np.float64)
        fixed[self.displacement_dofs] = np.where(self.held_displacement,
                                                 np.asarray(held_values, dtype=np.float64).reshape(-1), 0.0)
        for electrode in self.electrodes:
            if electrode.connection == 'voltage':
                fixed[np.asarray(electrode.dofs, dtype=np.int64)] = float(electrode.voltage)
        full_load = np.zeros(n_dofs, dtype=np.float64)
        full_load[self.displacement_dofs] = np.asarray(load, dtype=np.float64).reshape(-1)
        self._check_periodic_values(fixed, static)
        return fixed, full_load

    def _charge_terms(self):
        """[(master dof, s Q)] of the floating electrodes: the master row sums the tied phi rows (scaled), so -s Q, Q
        the drawn part's share of the charge."""
        return [(master, self.scale * float(electrode.charge) / self.planes.whole_electrode(electrode.name))
                for electrode, master in zip(self.electrodes, self.masters) if electrode.connection == 'floating']

    def solve_static(self, load, held_values, counters, potential_load=None, homogeneous=False):
        """(x, A x) host float64 over every dof of the static problem: load and held displacements [m] over
        displacement_dofs, voltage electrodes at their voltage, floating ones carrying their charge. potential_load:
        the phi rows' load over potential_dofs (-int grad N . P of a polarisation P), taken out of the returned
        product, whose phi rows then stay int grad N . D (electrode_values). homogeneous: every hold, voltage and
        charge at 0 (the relaxed prestress of a driven solve). A Bloch cell: at phase 1 (bloch3d header)."""
        if self.loads:
            raise ValueError(f"{self._label()}: electrode '{self.loads[0][0]}' has connection resistive_load, which "
                             'only the eigenfrequency and frequency_response studies solve (at DC the resistor grounds '
                             'it: use connection voltage, 0 V, for a static solve)')
        n_dofs = int(self.operator.shape[0])
        fixed, full_load = self._fixed_and_load(load, held_values, static=True)
        if homogeneous:
            fixed = np.zeros(n_dofs, dtype=np.float64)
        if potential_load is not None:
            full_load[self.potential_dofs] = potential_load
        forces = full_load - self.operator @ fixed
        rhs = self._static_map.T @ forces
        for master, value in () if homogeneous else self._charge_terms():
            rhs[master] -= value
        gauge = self._gauge
        if gauge is not None:
            dead = np.zeros(n_dofs)
            dead[:self._dead_load.size] = np.abs(self._dead_load)
            to_masters = abs(self._static_map).T
            rhs = gauge.balanced(rhs, to_masters @ np.abs(forces), to_masters @ dead)
        free_dofs = np.flatnonzero(self._drive_free if gauge is None else gauge.kept(self._drive_free))
        if self._factor is None:
            if self._static_reduced is None:
                self._static_reduced = congruence(self._static_map, self.operator)
            matrix = self._static_reduced[free_dofs][:, free_dofs]
            self._expect_order(self._runtime, self._static_map,
                               self._drive_free if gauge is None else np.isin(np.arange(n_dofs), free_dofs))
            if self._runtime is None:
                self._factor = factorize_host(matrix, real=True)
                counters['piezo_factorizations'] += 1
                counters['piezo_factor_host_bytes'] = int(self._factor.host_bytes or 0)
            else:   # symmetric indefinite: cuDSS LDL^T on its back ends, else host SuperLU
                self._factor = self._runtime.factorize_host(matrix, real=True, symmetric=True, previous=self._previous)
            self._previous = None
        reduced_solution = np.zeros(n_dofs, dtype=np.float64)
        reduced_solution[free_dofs] = self._factor.solve_host(rhs[free_dofs])
        if gauge is not None:
            reduced_solution = gauge.centred(reduced_solution)
        solution = self._static_map @ reduced_solution + fixed
        counters['piezo_solves'] += 1
        product = self.operator @ solution
        if potential_load is not None:
            product[self.potential_dofs] -= potential_load
        return solution, product

    def solve_harmonic(self, omega, mass, loss, load, held_values, counters, fields=True):
        """(x, A x) complex host over every dof of (A + j loss - omega^2 M) x = f at omega [rad/s] (frequency_response):
        loads, held displacements, voltages and floating charges as amplitudes at phase 0; one complex factor of the
        HarmonicSystem kept while mass and loss are the same objects (runtime None: a private SuperLU counted as
        piezo_harmonic_*; else the runtime's complex LDL^T / SuperLU, counted there); resistive_load electrodes close
        through their resistor. After plan_harmonic: the reduced model (fields False: x, A x exact only at the
        electrode rows and the extra rows of plan_harmonic)."""
        harmonic = self.harmonic_system(mass, loss)
        fixed, full_load = self._fixed_and_load(load, held_values)
        before = harmonic.factorizations
        solution, product = harmonic.solve(omega, fixed, full_load, self._charge_terms(), fields=fields)
        self._count_harmonic(harmonic, before, counters)
        return solution, product

    def harmonic_system(self, mass, loss):
        """The frequency_response.HarmonicSystem of (A, loss, M), kept while mass and loss are the same objects; a Bloch
        phase other than +1 / -1: a BlochHarmonicSystem."""
        harmonic = self._harmonic
        if (harmonic is None or self._harmonic_inputs[0] is not mass or self._harmonic_inputs[1] is not loss
                or self._harmonic_gas is not self.gas):
            loads = [(master, value) for _, master, value, _ in self.loads]
            self._expect_order(self._runtime, self._drive_map, self._drive_free)
            if np.iscomplexobj(self._drive_map.data):
                if self.gas is not None:
                    raise ValueError(f'{self._label()}: gas films are not available in a Bloch cell')
                harmonic = BlochHarmonicSystem(self.pencil_operator, loss, mass, self._drive_free, self._drive_map,
                                               self._runtime, loads, self._label)
            else:
                harmonic = film_harmonic_system(self.gas, self.pencil_operator, loss, mass, self._drive_free,
                                                self._drive_map, runtime=self._runtime,
                                                previous=None if harmonic is None else harmonic.factor, loads=loads)
            self._harmonic, self._harmonic_inputs, self._harmonic_gas = harmonic, (mass, loss), self.gas
        return harmonic

    @property
    def last_harmonic(self):
        """The system of the last solve_harmonic, or None."""
        return self._harmonic

    def _count_harmonic(self, harmonic, before, counters) -> None:
        """Private SuperLU factorisations since `before` into piezo_harmonic_* (a runtime counts its own)."""
        if self._runtime is None and harmonic.factorizations > before:
            counters['piezo_harmonic_factorizations'] += harmonic.factorizations - before
            counters['piezo_factor_host_bytes'] = max(counters['piezo_factor_host_bytes'],
                                                      int(getattr(harmonic.factor, 'host_bytes', 0) or 0))

    def clear_harmonic_plan(self) -> None:
        """Drop a plan_harmonic model (solve_harmonic factorises per frequency again)."""
        if self._harmonic is not None:
            self._harmonic.clear_reduced()

    def electrode_rows(self) -> np.ndarray:
        """Int64 dofs of every electrode (the rows electrode_values reads)."""
        rows = [np.asarray(electrode.dofs, dtype=np.int64) for electrode in self.electrodes]
        return np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)

    def plan_harmonic(self, omegas, method, mass, loss, load, held_values, counters, rows=(), **options):
        """Reduced model of solve_harmonic over angular frequencies omegas [rad/s] (HarmonicSystem.plan_reduced;
        options tolerance / moments / max_points / modal_count / eigen_solver / label) with output rows = the
        electrode dofs + rows; returns its info."""
        harmonic = self.harmonic_system(mass, loss)
        fixed, full_load = self._fixed_and_load(load, held_values)
        before = harmonic.factorizations
        info = harmonic.plan_reduced(omegas, method, fixed, full_load, self._charge_terms(), **options)
        harmonic.set_output_rows(np.concatenate((self.electrode_rows(), np.asarray(rows, dtype=np.int64).ravel())))
        self._count_harmonic(harmonic, before, counters)
        return info

    def electrode_values(self, solution, product, static=False, drawn=False):
        """{electrode name: (V [V], Q [C/m 2D, C 3D])} of a solution x and its product A x (Q = -sum of the phi rows);
        complex for a harmonic solution. static: a static solve (phase 1 in a Bloch cell). Q is that of the whole
        electrode where mirror planes cut it; drawn: of its drawn part."""
        scalar = complex if np.iscomplexobj(solution) else float
        if self._bloch_phase is not None and not static:   # the image rows folded back: the charge of one period
            product = product * np.conj(self._bloch_phase)
        values = {}
        for electrode in self.electrodes:
            dofs = np.asarray(electrode.dofs, dtype=np.int64)
            whole = 1.0 if drawn else self.planes.whole_electrode(electrode.name)
            values[electrode.name] = (scalar(solution[dofs[0]]), scalar(-np.sum(product[dofs]) * whole))
        return values

    def clamped_capacitance(self, name):
        """Capacitance [F/m 2D, F 3D] of voltage electrode `name` with every displacement held (the solid's response far
        above its vibrations): the charge of its drawn part at 1 V, the other voltage electrodes at 0 V and the floating
        ones uncharged; one factorisation of the potential block, not kept."""
        electrode = next((item for item in self.electrodes if item.name == name), None)
        if electrode is None or electrode.connection != 'voltage':
            raise ValueError(f"{self._label()}: '{name}' is no electrode with connection voltage")
        if self._bloch_phase is not None:
            raise ValueError(f'{self._label()}: the clamped capacitance of an electrode is not available in a periodic '
                             'cell')
        dofs = np.asarray(electrode.dofs, dtype=np.int64)
        fixed = np.zeros(int(self.operator.shape[0]), dtype=np.float64)
        fixed[dofs] = 1.0
        free = np.zeros(fixed.size, dtype=bool)
        free[self.potential_dofs] = True
        free = np.flatnonzero(free & self.free)
        solution = fixed
        if free.size:
            load = self.column_map.T @ (self.operator @ fixed)   # the phi block is -K_phiphi: factor its negative
            matrix = -self.reduced[free][:, free]
            factor = (factorize_host(matrix, real=True) if self._runtime is None
                      else self._runtime.factorize_host(matrix, real=True, symmetric=True))
            reduced = np.zeros(fixed.size, dtype=np.float64)
            try:
                reduced[free] = factor.solve_host(load[free])
            finally:
                getattr(factor, 'release', lambda: None)()
            solution = self.column_map @ reduced + fixed
        return float(-np.sum((self.operator @ solution)[dofs]))

    def displacement_block(self, mass):
        """{'mass', 'displacement_dofs'} of modal_overlap_data: the displacement block (host CSR) of the coupled mass
        and its dofs; optomechanics.displacement_resonances takes the potential off the modes with them."""
        dofs = self.displacement_dofs
        return {'mass': mass.tocsr()[dofs][:, dofs], 'displacement_dofs': dofs}

    def modal_pencil(self, mass, eigen_solver, prolongation=None, bloch_text='', rigid_motions=0, shell_dofs=None,
                     pml_text=''):
        """modal.ModalPencil of the coupled pencil (G^T A G, G^T M G) on the free dofs (short circuit on voltage
        electrodes, open on floating ones, kind 'loaded' with resistive_load electrodes), or on x_G = P x_r of a Bloch
        prolongation over the free dofs (bloch3d; bloch_text labels it); pass its solves through expanded() (x = G x_G:
        physical phi, tied floating electrodes filled; peak node |u| = 1 m read over displacement_dofs). The pencil
        operator (set_pencil); shell_dofs: bool over the coupled dofs only an elastic PML touches (complex stretched
        pencil, modes mostly there dropped; the share counts u [m] and phi / s)."""
        reduced_mass = congruence(self.column_map, mass)
        if self.loads and prolongation is not None:
            raise ValueError(f'{self._label()}: a resistive_load electrode is not available in a Bloch cell')
        if self.loads and shell_dofs is not None:
            raise ValueError(f'{self._label()}: vibration modes with a resistive_load electrode are not available with '
                             'an elastic PML (the frequency response takes both)')
        reduced = (self.reduced if self.pencil_operator is self.operator
                   else congruence(self.column_map, self.pencil_operator))
        self._expect_order(eigen_solver, self.column_map, self.free, prolongation)
        return ModalPencil(reduced, reduced_mass, self.free, self.components, eigen_solver, prolongation=prolongation,
                           displacement_dofs=self.displacement_dofs, rigid_motions=rigid_motions,
                           loads=self.loads or None, bloch_text=bloch_text, shell_dofs=shell_dofs, pml_text=pml_text)

    def expanded(self, solve):
        """ModalSolve of a coupled-pencil solve with every resonance over every coupled dof (x = G x_G)."""
        resonances = [replace(resonance, displacement=self.column_map @ resonance.displacement)
                      for resonance in solve.resonances]
        return ModalSolve(resonances=resonances, info={**solve.info, 'piezoelectric': True})


class BlochHarmonicSystem:
    """HarmonicSystem's direct solves (solve, factorizations, factor) on a complex Bloch map T: (T^H A(omega) T) x_r =
    T^H (f - A(omega) x_fixed), A(omega) = operator + j loss - omega^2 mass, resistive loads + j b / omega on their
    reduced diagonal; one general complex LU per frequency (no plan, no reduced sweep)."""

    has_output_rows = True   # x and A x are always over every dof

    def __init__(self, operator, loss, mass, free, column_map, runtime, loads, label):
        self.operator, self.loss, self.mass = operator, loss, mass
        self.column_map = column_map.tocsr()
        self.free_dofs = np.flatnonzero(np.asarray(free, dtype=bool))
        self._columns = self.column_map[:, self.free_dofs].tocsr()
        self._adjoint = self._columns.conj().T.tocsr()
        self._reduced = [None if matrix is None else (self._adjoint @ matrix @ self._columns).tocsr()
                         for matrix in (operator, loss, mass)]
        position = np.full(int(column_map.shape[1]), -1, dtype=np.int64)
        position[self.free_dofs] = np.arange(self.free_dofs.size)
        self._position = position
        self._loads = [(int(position[dof]), float(value)) for dof, value in loads]
        if any(row < 0 for row, _ in self._loads):
            raise ValueError('a resistively loaded electrode has no free potential (every node held or inactive)')
        self._runtime, self._label = runtime, label
        self.factor = None
        self.factorizations = 0

    def _applied(self, omega, vector):
        product = self.operator @ vector - (omega * omega) * (self.mass @ vector)
        return product if self.loss is None else product + 1j * (self.loss @ vector)

    def solve(self, omega, fixed, load, extra_rhs=(), fields=True, product_at_rows=False):
        """(x, A(omega) x) complex over every dof (HarmonicSystem.solve)."""
        import scipy.sparse
        fixed = np.asarray(fixed, dtype=np.complex128)
        rhs = self._adjoint @ (np.asarray(load, dtype=np.complex128) - self._applied(omega, fixed))
        for dof, value in extra_rhs:
            rhs[self._position[dof]] -= value
        stiffness, loss, mass = self._reduced
        matrix = stiffness - (omega * omega) * mass
        if loss is not None:
            matrix = matrix + 1j * loss
        if self._loads:
            rows = np.array([row for row, _ in self._loads], dtype=np.int64)
            values = np.array([1j * value / omega for _, value in self._loads])
            matrix = matrix + scipy.sparse.csr_matrix((values, (rows, rows)), shape=matrix.shape)
        matrix = matrix.tocsr().astype(np.complex128)
        getattr(self.factor, 'release', lambda: None)()
        self.factor = None
        self.factor = (factorize_host(matrix) if self._runtime is None else self._runtime.factorize_host(matrix))
        self.factorizations += 1
        solution = self._columns @ self.factor.solve_host(rhs) + fixed
        return solution, self._applied(omega, solution)

    def clear_reduced(self) -> None:
        """No reduced model is ever planned."""

    def plan_reduced(self, *arguments, **options):
        raise ValueError(f"{self._label()}: a reduced frequency sweep needs a symmetric pencil, which a Bloch phase "
                         "other than +1 / -1 (bloch_k L no multiple of pi) does not have: use sweep_method 'direct'")
