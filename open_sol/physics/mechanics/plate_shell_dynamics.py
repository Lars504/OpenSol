"""Implicit linear structural dynamics of the host-assembled plate and shell types: generalised-alpha (Newmark average
acceleration: alpha_m = alpha_f = 0) steps of M a + C v + K u = f(t) on the free dofs with Rayleigh damping C = alpha
M + beta K, one host SuperLU factor of the effective matrix kept per step size, the rest-start acceleration, energies
and end-of-step reactions. Also the coupled force-per-area source slots of the plate and shell types (CoupledLoads),
the equilibrated host SuperLU of the plate, shell and frame types (plate / shell factors refused below PIVOT_FLOOR), the
shift-invert modes, the load of a base acceleration and the rigid-motion check of plates and shells and the checks of
values with a soft range (negative Rayleigh coefficients, poisson_ratio >= 0.5) shared by the mechanics solvers."""
# The scheme is the beam's (beam.BeamPhysics._dynamic_step) with nonlinear_solid.time_parameters: unknown u1, a1 =
# (u1 - u0 - dt v0) / (beta dt^2) - (1 / (2 beta) - 1) a0, v1 = v0 + dt ((1 - gamma) a0 + gamma a1), residual R(u1) =
# M ((1 - am) a1 + am a0) + C ((1 - af) v1 + af v0) + K ((1 - af) u1 + af u0) - ((1 - af) f1 + af f0), linear in u1,
# so u1 = -J^-1 R(0) with J = (1 - am) / (beta dt^2) M + (1 - af) gamma / (beta dt) C + (1 - af) K. Supports are
# homogeneous: every vector is 0 on the held dofs, so products restricted to the free block equal the free rows of the
# full ones. Undamped Newmark conserves 1/2 v.M v + 1/2 u.K u exactly when f = 0 (the trapezoidal rule); generalised-
# alpha damps the modes near the Nyquist step by rho_infinity. Reactions: M a1 + C v1 + K u1 - f1 at the held dofs.
import numpy as np

from ...core.backend import to_host
from ...core.model_check import ERROR, STRICT, model_check_of, reported_elsewhere
from ...fem.assembly import scatter_local
from ...fem.outline_fields import section_sides, side_value
from ...solvers.arpack_shift_invert import arpack_start
from .laminate import LAYER_FIELD_INFOS

TIME_INTEGRATIONS = ('quasi_static', 'newmark', 'generalized_alpha')
DYNAMIC_INTEGRATIONS = ('newmark', 'generalized_alpha')
ENERGY_QUANTITIES = ('kinetic_energy', 'strain_energy', 'total_energy')
KEPT_STEP_FACTORS = 2   # step sizes whose effective-matrix factor is kept (a runner's steps share one size)
STEP_RTOL = 1e-9        # two step sizes closer than this (relative) are the same one (kept_step_size)
# smallest / largest |U_ii| of an equilibrated (unit-diagonal) plate / shell factor below this: singular. Measured:
# one free rigid motion of a closed tube 7e-11 (round-off, so it grows with the mesh: check_rigid_motions is the
# primary test), several 1e-15 .. 7e-13; supported shells and plates >= 1e-3 at dx ~ 3 h, 9e-8 at dx = 300 h (the
# pivots fall as (h / dx)^2: refused beyond dx ~ 3000 h). The frame keeps its own floor (frame.PIVOT_FLOOR).
PIVOT_FLOOR = 1e-9
# shift_invert_modes: relative moves of a shift > 0 tried in turn when it sits on a mode; |omega^2 / shift - 1| of a
# mode below SHIFT_GUARD counts as sitting on it (its factor amplifies that mode ~1 / SHIFT_GUARD times more than the
# others, whose digits are lost at the same rate); largest scaled residual of an accepted mode, relative to the forces
# K x and omega^2 M x + shift M x (its omega^2 is wrong by far less: the error is of second order)
SHIFT_MOVES = (0.0, 1e-4, -2.3e-4, 5.1e-4)
SHIFT_GUARD = 1e-6
MODE_RESIDUAL = 1e-6
INDEFINITE_CONSEQUENCE = ('the listed frequencies are those of the motions with a positive stiffness: a motion that '
                          'grows instead of vibrating is left out unless it is among the modes asked for')
PIVOT_CONSEQUENCE = ('the solution may hold an arbitrary share of a nearly free motion, and about as many digits are '
                     'lost as the pivot ratio has zeros: compare with stiffer supports or other element sizes')
MAX_STRUCTURE_POISSON = 1.0      # plane-stress constants of plates, shells, frames and beams: 1 / (1 - nu^2)
POISSON_CONSEQUENCE = ('plates, shells, frames and beams compute with it (plane-stress stiffness 1 / (1 - nu^2) and '
                       'shear modulus E / (2 (1 + nu)), both stable below 1); a 3D isotropic material is unstable '
                       'there, so it only stands for an effective in-plane ratio (2D / 3D solids and elastic waves '
                       'refuse it)')
RAYLEIGH_CONSEQUENCE = ('the damping C = alpha M + beta K is used as given: modes whose damping ratio '
                        'alpha / (2 omega) + beta omega / 2 is negative grow exponentially in time (with a '
                        'negative beta the finest modes first, so the result depends on the mesh), and a beta below '
                        'about -time_step / 2 can stop the solve')


def validated_check(domain):
    """The ModelCheck of what the model validation has already judged (Param.soft_min / soft_max, refusal_issue): the
    domain's own, but silent when overridden on a model build (domain.mesh_name set), whose validation reported it."""
    check = model_check_of(domain)
    return reported_elsewhere() if check.level != ERROR and getattr(domain, 'mesh_name', '') else check


def checked_rayleigh(domain, label, alpha, beta) -> tuple:
    """(alpha [1/s], beta [s]) of C = alpha M + beta K as floats: finite; a negative one is refused with the
    override."""
    alpha, beta = float(alpha), float(beta)
    for name, value in (('rayleigh_alpha', alpha), ('rayleigh_beta', beta)):
        if not np.isfinite(value):
            raise ValueError(f'{label}: {name} must be finite, got {value!r}')
        if value < 0.0:
            validated_check(domain).refuse(f'{label}: {name} must be >= 0, got {value:g}', RAYLEIGH_CONSEQUENCE)
    return alpha, beta


def check_structure_poisson(domain, label, poisson, where) -> None:
    """poisson_ratio values of a plate, shell, frame or beam: ValueError outside (-1, 1); from 0.5 up refused with the
    override (material_params.POISSON_RATIO_PARAM). where: 'every plate element', ..."""
    if np.any(~((poisson > -1.0) & (poisson < MAX_STRUCTURE_POISSON))):
        raise ValueError(f'{label}: poisson_ratio must lie in (-1, {MAX_STRUCTURE_POISSON:g}) on {where}')
    if np.any(poisson >= 0.5):
        validated_check(domain).refuse(f'{label}: poisson_ratio must lie in (-1, 0.5) on {where}, got up to '
                                       f'{float(np.max(poisson)):g}', POISSON_CONSEQUENCE)


def time_callable(value):
    """A callable of t: `value` itself when callable, else the constant float(value)."""
    if callable(value):
        return value
    number = float(value)
    if not np.isfinite(number):
        raise ValueError(f'a load value must be finite, got {value!r}')
    return lambda t: number


class HostFactor:
    """SuperLU of the symmetrically equilibrated S A S (S = 1 / sqrt|a_ii|, line_fem._equilibration): solve(b) = S
    (S A S)^-1 S b through sparse_direct.superlu_solve; lu and scale for callers working in the scaled space."""
    __slots__ = ('lu', 'scale')

    def __init__(self, lu, scale):
        self.lu, self.scale = lu, scale

    def solve(self, rhs) -> np.ndarray:
        from ...solvers.sparse_direct import superlu_solve
        return self.scale * superlu_solve(self.lu, self.scale * rhs)


def equilibrated_superlu(matrix, scale=None) -> HostFactor:
    """HostFactor of a symmetric host sparse matrix by sparse_direct._host_superlu (symmetric mode, MMD on A^T + A,
    BLAS-limited): unequilibrated, SuperLU's pivot test compares translation rows with rotation rows (other units). A
    zero diagonal keeps scale 1 (scale (n,): the caller's instead); scipy's RuntimeError on an exactly singular factor
    passes through."""
    from ...fem.line_fem import _equilibration, _scaled
    from ...solvers.sparse_direct import _host_superlu
    scale = _equilibration(matrix) if scale is None else scale
    return HostFactor(_host_superlu(_scaled(matrix, scale).tocsc()), scale)


def pivot_ratio(lu) -> float:
    """Smallest / largest |U_ii| of a scipy SuperLU (one U copy, ~10 % of the factorisation time): tiny on an
    equilibrated factor when the matrix is singular to round-off (a free rigid motion or a mechanism)."""
    pivots = np.abs(lu.U.diagonal())
    largest = float(pivots.max()) if pivots.size else 0.0
    return float(pivots.min()) / largest if largest > 0.0 else 0.0


def host_superlu(matrix, label, what, model_check=STRICT) -> HostFactor:
    """Checked HostFactor (equilibrated_superlu) of a host sparse matrix; ValueError naming `what` for a zero diagonal,
    an exactly singular factor or (model_check.refuse) a pivot ratio below PIVOT_FLOOR: SuperLU returns an arbitrary
    null-space part for a singular-to-round-off matrix instead of refusing it."""
    empty = int(np.count_nonzero(~(np.abs(matrix.diagonal()) > 0.0)))
    if empty:
        raise ValueError(f'{label}: singular {what}: {empty} free dof(s) have a zero diagonal')
    try:
        factor = equilibrated_superlu(matrix)
    except RuntimeError as exc:   # 'Factor is exactly singular'
        raise ValueError(f'{label}: singular {what} ({exc}): a free rigid-body motion or a mechanism; add supports or '
                         'point constraints') from None
    ratio = pivot_ratio(factor.lu)
    if not ratio > PIVOT_FLOOR:
        model_check.refuse(f'{label}: singular {what}: the smallest / largest pivot of the equilibrated factor is '
                           f'{ratio:.1e} (< {PIVOT_FLOOR:g}): a free rigid-body motion or a mechanism (add supports or '
                           'point constraints), or elements thousands of times wider than the thickness',
                           PIVOT_CONSEQUENCE, key=(label, what, 'pivot'))
    return factor


def host_solve(factor, rhs, label):
    """HostFactor.solve(rhs); ValueError on a non-finite solution."""
    solution = factor.solve(np.ascontiguousarray(rhs, dtype=np.float64))
    if not np.all(np.isfinite(solution)):
        raise ValueError(f'{label}: non-finite solution (a near-singular system: check the supports)')
    return solution


def shift_invert_modes(stiffness, mass, count, shift, label, cause, model_check=STRICT) -> tuple:
    """(omega^2 [1/s^2] (count,), vectors (n, count)) of K x = omega^2 M x nearest shift (nearest first; host sparse
    matrices of the free dofs, M positive definite, 1 <= count < n): ARPACK shift-invert on an equilibrated host factor
    of K - shift M. Shift 0: a singular K (a free rigid motion, a prestress at the buckling load) or one with negative
    pivots is refused; `cause` names what it may be. Shift > 0: one that sits on a mode is moved slightly, the modes
    ranked about the one asked for. ValueError for a mode with omega^2 <= 0 or a residual above MODE_RESIDUAL."""
    # K - shift M is indefinite above the first mode: the symmetric-mode SuperLU keeps a diagonal pivot down to 0.1 of
    # its column and exchanges rows below that, so its growth is bounded but its pivots prove nothing about the modes:
    # every accepted mode is checked by its residual instead.
    import scipy.sparse.linalg

    from ...solvers.sparse_direct import superlu_inertia
    n = int(stiffness.shape[0])
    start = np.random.default_rng(0).standard_normal(n)   # reproducible modes
    placeholder = scipy.sparse.linalg.LinearOperator((n, n), matvec=_unused_operator, dtype=np.float64)
    mass = mass.tocsc()
    # the scale of |diag K| + shift diag M does not degenerate where the two cancel
    scale = 1.0 / np.sqrt(np.abs(stiffness.diagonal()) + shift * mass.diagonal())
    refused = 'the shift sits on a mode'
    for move in SHIFT_MOVES if shift > 0.0 else (0.0,):
        sigma = shift * (1.0 + move)
        if shift > 0.0:
            try:
                factor = equilibrated_superlu(stiffness - sigma * mass, scale)
            except RuntimeError:   # 'Factor is exactly singular'
                continue
        else:
            factor = host_superlu(stiffness, label, f'stiffness for the modes nearest 0 Hz ({cause}; a '
                                                    'target_frequency > 0 finds the modes of a free structure)',
                                  model_check)
            inertia = superlu_inertia(factor.lu)
            if inertia is not None and inertia[1]:
                model_check.refuse(f'{label}: {inertia[1]} motion(s) with a negative stiffness, omega^2 < 0: {cause}',
                                   INDEFINITE_CONSEQUENCE, key=(label, 'negative stiffness'))
        inverse = scipy.sparse.linalg.LinearOperator((n, n), matvec=factor.solve, dtype=np.float64)
        values, vectors = scipy.sparse.linalg.eigsh(placeholder, k=count, M=mass, sigma=sigma, which='LM',
                                                    OPinv=inverse, **arpack_start(n, start))
        if shift > 0.0 and float(np.min(np.abs(values - sigma))) < SHIFT_GUARD * sigma:
            continue
        if np.any(values <= 0.0):
            raise ValueError(f'{label}: non-positive omega^2 ({values}): {cause}')
        elastic, inertial = scale[:, None] * (stiffness @ vectors), scale[:, None] * (mass @ vectors)
        size = np.linalg.norm(elastic, axis=0) + (values + shift) * np.linalg.norm(inertial, axis=0)
        residual = float(np.max(np.linalg.norm(elastic - values * inertial, axis=0) / size))
        if residual <= MODE_RESIDUAL:
            order = np.argsort(np.abs(values - shift), kind='stable')
            return values[order], vectors[:, order]
        refused = f'the largest relative residual is {residual:.1e} (> {MODE_RESIDUAL:g})'
    raise ValueError(f'{label}: no reliable modes near omega^2 = {shift:.6g} 1/s^2: {refused}; change '
                     'target_frequency, or check for elements thousands of times wider than the thickness')


def _unused_operator(vector):
    raise RuntimeError('shift-invert eigsh applied K (only its inverse and M are used)')


def check_rigid_motions(label, positions, corners, held, motion_rows, embedding, remedy) -> None:
    """ValueError when a connected part (elements joined through their dof-owning nodes corners (m, 3)) has held dofs
    that leave a rigid motion free: the k x k Gram matrix of motion_rows(relative, component) -> (n, k) (the held dofs'
    rows in the motion coordinates, relative = (x - c) / s about the held nodes' centroid c and rms radius s) has an
    eigenvalue below system3d.RIGID_RANK_TOLERANCE x its largest (as ElasticFEMSystem3D). positions (n_nodes, 3) [m],
    held (n_nodes, n_components) bool; embedding (k, 6) maps the motion coordinates to (t, omega s) for
    system3d.rigid_motion_text. Catches what the pivot floor may miss on a large mesh, and names the motion."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .system3d import RIGID_RANK_TOLERANCE, rigid_motion_text
    n_nodes = positions.shape[0]
    first = np.repeat(corners[:, 0], corners.shape[1])
    graph = coo_matrix((np.ones(first.size, dtype=np.int8), (first, corners.ravel())), shape=(n_nodes, n_nodes))
    _, labels = connected_components(graph, directed=False)
    active = np.unique(corners)
    region_of = labels[active]
    order = np.argsort(region_of, kind='stable')
    regions = np.split(active[order], np.flatnonzero(np.diff(region_of[order])) + 1)
    extent = float(np.max(np.ptp(positions[active], axis=0))) or 1.0
    for members in regions:
        node, component = np.nonzero(held[members])
        node = members[node]
        if node.size == 0:
            reason = 'has no support'
        else:
            centroid = positions[node].mean(axis=0)
            relative = positions[node] - centroid
            scale = float(np.sqrt(np.mean(np.sum(relative ** 2, axis=1)))) or 1.0
            rows = motion_rows(relative / scale, component)
            eigenvalues, eigenvectors = np.linalg.eigh(rows.T @ rows)
            threshold = RIGID_RANK_TOLERANCE * eigenvalues[-1]
            if eigenvalues[0] > threshold:
                continue
            null_basis = eigenvectors[:, eigenvalues <= threshold]
            reason = (f'has supports that leave {null_basis.shape[1]} rigid motion(s) free, e.g. '
                      + rigid_motion_text(embedding.T @ null_basis, centroid, scale, extent))
        low, high = positions[members].min(axis=0), positions[members].max(axis=0)
        where = ', '.join(f'{axis} {low[index]:.4g} .. {high[index]:.4g} m' for index, axis in enumerate('XYZ'))
        part = ('the structure' if len(regions) == 1 else
                f'the part at {where} (one of {len(regions)} unconnected parts)')
        raise ValueError(f'{label}: free rigid-body motion, so the stiffness is singular: {part} {reason}. Add '
                         f'supports or point constraints ({remedy})')


def base_acceleration_load(mass, component, components, label) -> np.ndarray:
    """Load vector (n_dofs,) -M r of a unit acceleration [m/s^2] of all supports together along node dof `component`,
    seen from the supports (the displacement is relative to them); ValueError without mass."""
    rigid = np.zeros(mass.shape[0])
    rigid[component::components] = 1.0
    load = -(mass @ rigid)
    if not np.any(load):
        raise ValueError(f'{label}: a base acceleration acts on the mass: set rho > 0')
    return load


def restrict(matrix, free):
    """Free-free block of a host sparse matrix as CSR."""
    return matrix[free][:, free].tocsr()


def kinetic_energy(mass, velocity) -> float:
    """1/2 v . M v [J]."""
    return 0.5 * float(velocity @ (mass @ velocity))


def strain_energy(stiffness, displacement) -> float:
    """1/2 u . K u [J]."""
    return 0.5 * float(displacement @ (stiffness @ displacement))


def energies(stiffness, mass, displacement, velocity, initial_load=None) -> dict:
    """{ENERGY_QUANTITIES: value [J]} of a state (u, v) over every dof; initial_load: the load vector f_i of the initial
    stress of a layered section, whose work -f_i . u belongs to the strain energy (0 at u = 0)."""
    kinetic, strain = kinetic_energy(mass, velocity), strain_energy(stiffness, displacement)
    if initial_load is not None:
        strain -= float(initial_load @ displacement)
    return {'kinetic_energy': kinetic, 'strain_energy': strain, 'total_energy': kinetic + strain}


def energy_monitor(quantity):
    """FieldProbe recording one of ENERGY_QUANTITIES (its 'cell' unused); record_energy_monitors samples it."""
    from ...core.monitors import FieldProbe
    if quantity not in ENERGY_QUANTITIES:
        raise ValueError(f"energy monitor quantity must be one of {', '.join(ENERGY_QUANTITIES)}, got {quantity!r}")
    return FieldProbe(0, 0, quantity)


def record_energy_monitors(monitors, values, t, replace_same_time) -> None:
    """One sample per monitor of `values` (energies()) at t."""
    for monitor in monitors:
        monitor.record_value(np.float32(values[monitor.field_component]), t, replace_same_time)


def section_side_value(solver, component, node, corners, values, touching):
    """A moment, force or layer stress of a plate or shell at a node on a line where the section or its initial stress
    changes: the mean of `values` (k,) over the elements of one side, the one of larger magnitude, with one warning;
    None elsewhere. corners (k, 3): the nodes of the elements at the node, touching: their rows in solver.elements."""
    if not (component.startswith(('moment_', 'shear_', 'membrane_')) or component in LAYER_FIELD_INFOS):
        return None
    sides = section_sides(corners, *([np.reshape(array[touching], (len(touching), -1)) for array in arrays]
                                     for arrays in solver.section_columns()))
    if len(sides) < 2:
        return None
    return side_value(model_check_of(solver.domain), [values[side].mean() for side in sides],
                      f"{solver._label()}: the probe of '{component}' at node {node}", ('probe', component, node))


def checked_nodes(nodes, n_points, label) -> np.ndarray:
    """int64 (k,) mesh nodes of a load, probe or initial value; ValueError for one outside the mesh (a negative number
    would count from the end)."""
    nodes = np.asarray(nodes, dtype=np.int64).reshape(-1)
    if nodes.size and (nodes.min() < 0 or nodes.max() >= n_points):
        raise ValueError(f'{label}: a node lies outside 0 .. {n_points - 1}')
    return nodes


def kept_step_size(dt, kept) -> float:
    """The step size of `kept` that dt equals to round-off (an end - start of accumulated times), else dt: a step then
    runs wholly on the size its kept factor was made for."""
    return next((size for size in kept if abs(dt - size) <= STEP_RTOL * size), float(dt))


class CoupledLoads:
    """Force-per-area source slots of a plate / shell solver, written by couplings: slots {slot: (node dof, global
    axis)}, each one host float64 value [Pa] per mesh element (per area of the drawn mesh), allocated by its first
    injection: without a coupling there is no array, no load and no scalar. The load vector (consistent P1, a third of
    each element's force per corner) is rebuilt lazily after an injection or an assembly (bind); matrices and factors
    stay.
    changed: values injected since the last vector(), so a quasi-static solver must solve again."""

    def __init__(self, slots, components, n_elements):
        self.slots = dict(slots)
        self.components = int(components)
        self.n_elements = int(n_elements)
        self.values = {}
        self.force = {}            # {'coupled_force_<axis>': total [N]} of the vector the last solve took
        self.changed = False
        self._geometry = None
        self._vector = None

    def bind(self, elements, nodes, area, n_dofs) -> None:
        """The assembled structure: its element ids (m,), dof-owning corner nodes (m, 3) and drawn areas (m,)."""
        self._geometry = (elements, nodes, area, int(n_dofs))
        self._vector = None

    def inject(self, label, name, array) -> None:
        if name not in self.slots:
            raise ValueError(f"{label} accepts sources {', '.join(self.slots)}; got '{name}'")
        values = np.array(to_host(array), dtype=np.float64).reshape(-1)
        if values.size != self.n_elements:
            raise ValueError(f"{label}: source '{name}' needs one value per mesh element ({self.n_elements}), got "
                             f'{values.size}')
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{label}: source '{name}' is not finite in every element")
        known = self.values.get(name)
        if known is not None and np.array_equal(known, values):
            return
        self.values[name] = values
        self._vector = None
        self.changed = True

    def vector(self):
        """Load vector (n_dofs,) of the injected slots on the bound structure (elements off it drop theirs); None
        before any injection. Called by a solve: clears `changed`."""
        self.changed = False
        if not self.values:
            return None
        if self._vector is None:
            elements, nodes, area, n_dofs = self._geometry
            loads, force = np.zeros(n_dofs), {}
            for name, (component, axis) in self.slots.items():
                if name in self.values:
                    share = self.values[name][elements] * area / 3.0
                    loads += scatter_local(n_dofs, self.components * nodes + component,
                                           np.repeat(share[:, None], 3, axis=1))
                    force[f'coupled_force_{axis}'] = 3.0 * float(share.sum())
            self._vector, self.force = loads, force
        return self._vector

    def state(self) -> dict:
        """Host copies for a solution_state."""
        return {'values': {name: values.copy() for name, values in self.values.items()}, 'force': dict(self.force)}

    def restore(self, state) -> None:
        self.values = {name: values.copy() for name, values in state['values'].items()}
        self.force = dict(state['force'])
        self._vector = None
        self.changed = False


class LinearDynamics:
    """Newmark / generalised-alpha stepping of one host-assembled linear structure (module header). bind() takes the
    operators of each assembly; step() advances (u, v, a) by dt with the kept factor of that step size. domain: the one
    whose model_check decides on negative Rayleigh coefficients and near-singular factors (None: refused)."""

    def __init__(self, label, time_integration, rho_infinity, rayleigh_alpha=0.0, rayleigh_beta=0.0,
                 domain=None):
        from .nonlinear_solid import time_parameters
        if time_integration not in DYNAMIC_INTEGRATIONS:
            raise ValueError(f"{label}: dynamics needs time_integration {' or '.join(DYNAMIC_INTEGRATIONS)}, got "
                             f'{time_integration!r}')
        if not 0.0 <= float(rho_infinity) <= 1.0:
            raise ValueError(f'{label}: rho_infinity must lie in [0, 1], got {rho_infinity!r}')
        self.rayleigh = checked_rayleigh(domain, label, rayleigh_alpha, rayleigh_beta)
        self.label = label
        self._model_check = model_check_of(domain)
        self.alpha_m, self.alpha_f, self.gamma, self.beta = time_parameters(time_integration, rho_infinity)
        self.n_factorizations = 0
        self.free = None
        self.stiffness = self.mass = self.damping = None
        self._k = self._m = self._c = None
        self._factors = {}

    def bind(self, stiffness, mass, free) -> None:
        """Operators of a new assembly (host CSR over every dof) and the free dofs; drops the kept factors."""
        self.free = np.asarray(free, dtype=np.int64)
        self.stiffness, self.mass = stiffness, mass
        self._k, self._m = restrict(stiffness, self.free), restrict(mass, self.free)
        alpha, beta = self.rayleigh
        if alpha != 0.0 or beta != 0.0:
            self.damping = (alpha * mass + beta * stiffness).tocsr()
            self._c = restrict(self.damping, self.free)
        else:
            self.damping = self._c = None
        self._factors = {}

    def release(self) -> None:
        """Drop the kept factors (host memory)."""
        self._factors = {}

    def initial_acceleration(self, displacement, velocity, loads) -> np.ndarray:
        """a0 over every dof from M_ff a0 = (f0 - K u0 - C v0)_f (held dofs 0); the mass factor is dropped after."""
        free = self.free
        rhs = loads[free] - self._k @ displacement[free]
        if self._c is not None:
            rhs = rhs - self._c @ velocity[free]
        factor = host_superlu(self._m, self.label, 'mass matrix (every element needs rho > 0)', self._model_check)
        self.n_factorizations += 1
        acceleration = np.zeros_like(displacement)
        acceleration[free] = host_solve(factor, rhs, self.label)
        return acceleration

    def _effective_factor(self, dt):
        factor = self._factors.get(dt)
        if factor is None:
            matrix = ((1.0 - self.alpha_m) / (self.beta * dt * dt)) * self._m + (1.0 - self.alpha_f) * self._k
            if self._c is not None:
                matrix = matrix + ((1.0 - self.alpha_f) * self.gamma / (self.beta * dt)) * self._c
            if len(self._factors) >= KEPT_STEP_FACTORS:
                self._factors.pop(next(iter(self._factors)))
            factor = host_superlu(matrix, self.label, 'effective dynamic matrix', self._model_check)
            self._factors[dt] = factor
            self.n_factorizations += 1
        return factor

    def step(self, displacement, velocity, acceleration, loads0, loads1, dt) -> tuple:
        """(u1, v1, a1) over every dof after one step of dt from (u0, v0, a0) under the loads f0 at the start and f1
        at the end (module header)."""
        if not dt > 0.0:
            raise ValueError(f'{self.label}: a time step needs dt > 0, got {dt}')
        dt = kept_step_size(dt, self._factors)
        free = self.free
        alpha_m, alpha_f, gamma, beta = self.alpha_m, self.alpha_f, self.gamma, self.beta
        u0, v0, a0 = displacement[free], velocity[free], acceleration[free]
        # kinematics and residual at u1 = 0
        a_zero = (-u0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
        v_zero = v0 + dt * ((1.0 - gamma) * a0 + gamma * a_zero)
        residual = (self._m @ ((1.0 - alpha_m) * a_zero + alpha_m * a0) + alpha_f * (self._k @ u0)
                    - ((1.0 - alpha_f) * loads1[free] + alpha_f * loads0[free]))
        if self._c is not None:
            residual += self._c @ ((1.0 - alpha_f) * v_zero + alpha_f * v0)
        u1 = -host_solve(self._effective_factor(dt), residual, self.label)
        a1 = (u1 - u0 - dt * v0) / (beta * dt * dt) - (0.5 / beta - 1.0) * a0
        v1 = v0 + dt * ((1.0 - gamma) * a0 + gamma * a1)
        out = []
        for values in (u1, v1, a1):
            full = np.zeros_like(displacement)
            full[free] = values
            out.append(full)
        return tuple(out)

    def reaction(self, displacement, velocity, acceleration, loads) -> np.ndarray:
        """M a + C v + K u - f over every dof (the support forces at the held dofs, inertia and damping included)."""
        value = self.mass @ acceleration + self.stiffness @ displacement - loads
        if self.damping is not None:
            value = value + self.damping @ velocity
        return value
