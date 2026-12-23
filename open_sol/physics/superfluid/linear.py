"""LinearFilm: small waves of a superfluid film about its static thickness as one system K x = omega B x that later
topics extend (background flow, damping, further fields), with the driven response at a frequency and the static
response. Host numpy, scipy inside functions."""
# Linearised about h = d(x) at rest, eta = h - d, v_s = grad phi, normal fluid clamped:
#   rho eta_t = -div(rho_s d grad phi) + F_eta,   rho phi_t = -(rho f eta - sigma lap eta) + F_phi.
# Tested with v* and integrated by parts, no flux and d eta / dn = 0 at every edge:
#   rho M eta_t = L phi + F_eta,   rho M phi_t = -A eta + F_phi,
#   M = mass(1),  L = stiffness(rho_s d),  A = mass(rho f) + stiffness(sigma)   (all symmetric, L >= 0, A > 0).
# rho_s is a coefficient like d: it may vary with the place, the temperature and the thickness.
#
# General form. Every field y_e has one rate equation C_e dy_e/dt = sum_f G_ef y_f + F_e; the fields are 'phi', 'eta'
# (C = rho M) and those of add_field (e.g. a film temperature); the equations are named after the field whose rate they
# give. add_rate_term(e, f, G) adds to the right-hand side: a topic states its time-domain equation, no phases.
# Phase convention: exp(+j omega t) and phi = j phi^ (eta = eta0 cos wt goes with phi = -phi^ sin wt). With y = (j phi^,
# eta, T, ..) and the row factors r = -j ('eta' and added fields), -1 ('phi'), equation 'eta' placed first:
#   K x = omega B x,  x = (phi^, eta, T, ..),   K_ef = r_e G_ef c_f,  c_phi = j, c = 1 else;   B = [[0, rho M, 0],
#   [rho M, 0, 0], [0, 0, C]].   At rest K = diag(L, A): real symmetric, spectrum +-omega.   Driven: (K - omega B) x =
#   -r_e F_e, i.e. +j F_eta, +F_phi, +j F_T.
# Im omega > 0 is damping, Q = Re omega / (2 Im omega). At rest (1/2) x^H K x = (phi^H L phi + eta^H A eta) / 2.
#
# Background flow v0 (tangent, rho_s d v0 divergence-free), w = d(rho_s h)/dh (rho_s when it does not depend on h):
#   rho eta_t += -div(w eta v0),   rho phi_t += -w v0 . grad phi;   N = advection(w v0): G_eta,eta += N^H, G_phi,phi += -N
#   -> K = [[L, -j N^H], [j N, A]], Hermitian: frequencies stay real while K is positive (flow slower than the waves).
#
# Constants. phi = const on a film part is a null vector of K (omega = 0): right_null finds the parts for which that
# holds. If int rho eta over the part is conserved too, the same constant is a left null vector (volume_conserved); a
# reservoir or evaporation breaks this. Neither is a mode (modes.py takes them out).
# Scaling: K entries of phi and eta differ by many orders; x = s z with s_phi = diag(L)^-1/2, s_eta = diag(A)^-1/2 (means),
# added fields by their capacity at the same frequency scale. One number per field keeps every symmetry.
# Fields of azimuthal order m >= 1 or on held dofs are 0 there; their rows and columns are left out (free masks).
import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

SYMMETRY_TOLERANCE = 1e-12     # x the largest entry of a pair of blocks (_mirrored)
NULL_TOLERANCE = 1e-10         # row sums of K against those of |K|, row by row, for a constant to be a null vector
                               # (their roundoff grows as the squared aspect ratio of an element: 1e-12 at 100)
_ROW_FACTORS = {'phi': -1.0}   # r_e of the module header (every other equation: -j)


class LinearFilm:
    """The linear film system (module header) on a FilmSpace. thickness d [m], restoring f [m/s^2] and
    superfluid_density rho_s [kg/m^3] are coefficients of the space (number, per element or per quadrature point);
    density rho [kg/m^3] and surface_tension [N/m] numbers. add_* calls come before the first solve or between solves
    (the assembled system is then rebuilt)."""

    def __init__(self, space, *, thickness, restoring, superfluid_density, density, surface_tension, name='superfluid film'):
        self.space, self.name = space, str(name)
        self.density, self.surface_tension = float(density), float(surface_tension)
        self.thickness = space.at_quadrature(thickness)
        self.superfluid_density = space.at_quadrature(superfluid_density)
        restoring = space.at_quadrature(restoring)
        if not (self.density > 0.0 and self.surface_tension >= 0.0):
            raise ValueError(f'{self.name}: need a density > 0 and a surface tension >= 0, got {density!r}, '
                             f'{surface_tension!r}')
        for values, what in ((self.thickness, 'thickness'), (restoring, 'restoring coefficient U'),
                             (self.superfluid_density, 'superfluid density')):
            if np.iscomplexobj(values) or not (values > 0.0).all():
                raise ValueError(f'{self.name}: the {what} must be real and > 0 on the whole film (no superfluid '
                                 'there: leave that part out of the film)')
        if (self.superfluid_density > self.density * (1.0 + 1e-9)).any():
            raise ValueError(f'{self.name}: the superfluid density exceeds the total density {self.density:g} kg/m^3')
        self.inertia = space.mass(self.density)                                                    # rho M
        self.flux_stiffness = space.stiffness(self.superfluid_density * self.thickness)            # L
        self.restoring_matrix = space.combine((1.0, space.mass(self.density * restoring)),
                                              (1.0, space.stiffness(self.surface_tension)))        # A
        self.capacities = {'phi': self.inertia, 'eta': self.inertia}
        self._held = {'phi': space.held, 'eta': space.held}
        self.flow = None              # N of add_background_flow (header), None at rest: further fields read it
        self._terms = []                                                                           # (equation, field, G)

    # ---- extensions ----
    @property
    def fields(self) -> tuple:
        """Field names in the order of x: 'phi', 'eta', then the added ones."""
        return tuple(self.capacities)

    def add_field(self, name, capacity, held=None) -> None:
        """A further field with the rate equation capacity dy/dt = 0 (terms by add_rate_term); capacity: invertible
        square sparse matrix (n, n), n free to differ from the film's n_dofs; held (n,) bool: dofs fixed at 0 (None:
        the space's held dofs when the size is n_dofs, else none)."""
        if name in self.capacities:
            raise ValueError(f'{self.name}: the linear film already has a field {name!r}')
        if capacity.shape[0] != capacity.shape[1]:
            raise ValueError(f'{self.name}: the capacity matrix of {name!r} must be square, got {capacity.shape}')
        if held is None:
            held = self.space.held if capacity.shape[0] == self.space.n_dofs else np.zeros(capacity.shape[0], dtype=bool)
        held = np.asarray(held, dtype=bool)
        if held.shape != (capacity.shape[0],):
            raise ValueError(f'{self.name}: the held mask of {name!r} has shape {held.shape}, its field '
                             f'{capacity.shape[0]} dofs')
        self.capacities[name] = capacity.tocsr()
        self._held[name] = held
        self._forget()

    def add_rate_term(self, equation, field_name, matrix) -> None:
        """Add matrix @ field to the right-hand side of the rate equation of `equation` (time-domain signs, module
        header); sparse (dofs of equation, dofs of field), real or complex."""
        for name in (equation, field_name):
            if name not in self.capacities:
                raise ValueError(f"{self.name}: no field {name!r} in the linear film (it has {', '.join(self.fields)}; "
                                 'add_field first)')
        shape = (self.capacities[equation].shape[0], self.capacities[field_name].shape[0])
        if matrix.shape != shape:
            raise ValueError(f'{self.name}: the term of {field_name!r} in the rate of {equation!r} must have the shape '
                             f'{shape}, got {matrix.shape}')
        self._terms.append((equation, field_name, matrix.tocsr()))
        self._forget()

    def add_background_flow(self, velocity, mobile_density=None) -> None:
        """Waves on a film that flows at v0 = velocity [m/s] ((m, q, c), components space.gradient_names, or one vector
        (c,)): real, tangent to the surface, rho_s d v0 divergence-free with no flux across the edge. mobile_density:
        d(rho_s h)/dh [kg/m^3] (None: rho_s, a superfluid fraction that does not depend on the thickness; if it does, the
        energy (rho_s h)'' v0^2 / 2 belongs into add_restoring as well)."""
        velocity = np.asarray(velocity)
        if np.iscomplexobj(velocity):
            raise ValueError(f'{self.name}: the background flow must be a real velocity')
        mobile = self.superfluid_density if mobile_density is None else self.space.at_quadrature(mobile_density)
        flux = mobile[..., None] * np.broadcast_to(velocity, mobile.shape + velocity.shape[-1:])
        carried = self.space.advection(flux)
        self.flow = carried if self.flow is None else self.space.combine((1.0, self.flow), (1.0, carried))
        self.add_rate_term('eta', 'eta', carried.conj().T.tocsr())
        self.add_rate_term('phi', 'phi', -carried)

    def add_restoring(self, coef) -> None:
        """Add rho dmu/dh [kg/(m^2 s^2)], a coefficient, to the restoring force A (e.g. the gradient of an optical
        potential across the film); may be negative, or complex for a delayed force at one frequency."""
        self.restoring_matrix = self.space.combine((1.0, self.restoring_matrix), (1.0, self.space.mass(coef)))
        self._forget()

    def _forget(self) -> None:
        self.__dict__.pop('system', None)

    # ---- sources (right-hand sides F_e, dof vectors) ----
    def potential_source(self, potential) -> np.ndarray:
        """F_phi of an oscillating potential per mass [m^2/s^2] (coefficient, complex amplitude): -load(rho potential); a
        pressure p [Pa] pushing the film onto the solid is the potential p / rho."""
        return -self.space.load(self.density * self.space.at_quadrature(potential))

    def mass_source(self, flux) -> np.ndarray:
        """F_eta of an oscillating mass flux [kg/(m^2 s)] INTO the film (condensation; evaporation < 0)."""
        return self.space.load(flux)

    # ---- the assembled pencil ----
    @cached_property
    def system(self):
        """FilmSystem of the present terms."""
        return FilmSystem(self)

    def static_response(self, source, hold_volume=True, solver=None) -> tuple:
        """(eta (n_dofs,) [m], potential shift (n_components,) [m^2/s^2]) under a constant small source F_phi
        (potential_source): A eta = F_phi + rho M c dmu; hold_volume: dmu keeps int eta = 0 on every film part, else 0 (a
        film at a fixed chemical potential). The omega -> 0 limit of a drive is the held one. Film fields at rest only."""
        from ...solvers.cudss_factor import release_factor
        from ...solvers.sparse_direct import SparseDirectSolver
        if len(self.fields) > 2 or self._terms:
            raise ValueError(f'{self.name}: the static response is that of a film at rest without further fields')
        space, free = self.space, ~self.space.held
        matrix = self.restoring_matrix[free][:, free]
        real = not np.iscomplexobj(matrix.data)
        solver = SparseDirectSolver(backend='cpu') if solver is None else solver
        factor = solver.factorize_host(matrix, real=real, symmetric=True)
        shift = np.zeros(space.n_components, dtype=np.result_type(np.asarray(source).dtype, matrix.dtype))
        try:
            eta = _expanded(factor.solve_host(np.asarray(source)[free]), free)
            if hold_volume and not space.azimuthal_order:
                weights = self.inertia @ np.ones(space.n_dofs)
                lifted = _expanded(factor.solve_host(weights[free]), free)
                shift = -space.component_sums(weights * eta) / space.component_sums(weights * lifted)
                shift[space.component_of_dof[space.held]] = 0.0      # odd about a held line: no net volume anyway
                eta = eta + shift[space.component_of_dof] * lifted
        finally:
            release_factor(factor)
        return eta, shift


def film_about(space, thickness, law, *, density, superfluid_density, surface_tension, name='superfluid film') -> LinearFilm:
    """LinearFilm about a static thickness: a number [m] or a film field (n_dofs,) (StaticProfile.thickness), with the
    restoring coefficient of law (laws.VanDerWaals)."""
    thickness = np.asarray(thickness, dtype=np.float64)
    if thickness.shape == (space.n_dofs,):
        thickness = space.values_at_quadrature(thickness)
    elif thickness.ndim:
        raise ValueError(f'{name}: the static thickness must be a number or {space.n_dofs} dof values, got shape '
                         f'{thickness.shape}')
    thickness = space.at_quadrature(thickness)
    if not (thickness > 0.0).all():
        raise ValueError(f'{name}: the film thickness must be > 0 everywhere')
    return LinearFilm(space, thickness=thickness, restoring=law.restoring(thickness), density=density,
                      superfluid_density=superfluid_density, surface_tension=surface_tension, name=name)


def _expanded(values, free) -> np.ndarray:
    result = np.zeros(free.shape + values.shape[1:], dtype=values.dtype)
    result[free] = values
    return result


def _largest(matrix) -> float:
    return float(np.abs(matrix.data).max()) if matrix.nnz else 0.0


def _mirrored(blocks, conjugate) -> bool:
    """Whether a table of blocks (None: zero) equals its transpose (conjugate: its adjoint). Each pair of blocks is judged
    against its own size: damping, however weak beside the stiffness, fills a block whose partner is empty or unlike."""
    for row in range(len(blocks)):
        for column in range(row, len(blocks)):
            block, partner = blocks[row][column], blocks[column][row]
            size = max(0.0 if part is None else _largest(part) for part in (block, partner))
            if size == 0.0:
                continue
            if block is None or partner is None:
                return False
            partner = partner.conj().T if conjugate else partner.T
            if _largest(block - partner) > SYMMETRY_TOLERANCE * size:
                return False
    return True


class FilmSystem:
    """Scaled pencil (K, B) of a LinearFilm on its free dofs, x = scale z: K, B CSR (n, n) (K real when it can be);
    symmetric (K = K^T: one-triangle factors), hermitian (real frequencies while K is positive); right_null,
    volume_conserved: bool per film part (module header "Constants")."""

    def __init__(self, film):
        import scipy.sparse
        from ...solvers.arpack_shift_invert import pattern_combination
        self.film = film
        names = film.fields
        free = [~film._held[name] for name in names]
        self.free = dict(zip(names, free))
        starts = np.concatenate([[0], np.cumsum([int(mask.sum()) for mask in free])])
        self.size = int(starts[-1])
        self.slices = {name: slice(int(starts[k]), int(starts[k + 1])) for k, name in enumerate(names)}
        if not (starts[1] > 0 and starts[2] > starts[1]):
            raise ValueError(f'{film.name}: no free dof is left on the film')

        # row k of the block system: equation 'eta' first, then 'phi', then the added fields; its test functions are
        # those of the field in column k
        equations = ('eta', 'phi') + names[2:]
        blocks = {(row, column): [] for row in range(len(names)) for column in range(len(names))}
        for equation, column_name, matrix in [('eta', 'phi', film.flux_stiffness),
                                              ('phi', 'eta', -film.restoring_matrix)] + film._terms:
            row, column = equations.index(equation), names.index(column_name)
            factor = _ROW_FACTORS.get(equation, -1j) * (1j if column_name == 'phi' else 1.0)
            factor = factor.real if complex(factor).imag == 0.0 else factor
            blocks[row, column].append((factor, matrix[free[row]][:, free[column]]))
        stiffness = [[None] * len(names) for _ in names]
        capacity = [[None] * len(names) for _ in names]
        for (row, column), terms in blocks.items():
            if terms:
                stiffness[row][column] = pattern_combination([matrix for _, matrix in terms],
                                                             [factor for factor, _ in terms])
            elif row == column:                                    # an added field without a term of its own
                stiffness[row][column] = scipy.sparse.csr_matrix((int(free[row].sum()),) * 2)
        capacity[0][1] = film.inertia[free[0]][:, free[1]]
        capacity[1][0] = film.inertia[free[1]][:, free[0]]
        for k in range(2, len(names)):
            capacity[k][k] = film.capacities[names[k]][free[k]][:, free[k]]

        flux, restoring = (float(np.abs(stiffness[k][k].diagonal()).mean()) for k in (0, 1))
        rate = math.sqrt(flux * restoring) / float(film.inertia.diagonal().mean())   # the mesh's own frequency scale
        sizes = np.array([flux, restoring] + [rate * float(np.abs(capacity[k][k].diagonal()).mean())
                                              for k in range(2, len(names))])
        if not (np.isfinite(sizes).all() and (sizes > 0.0).all()):
            raise ValueError(f'{film.name}: a capacity or stiffness matrix of the linear film has no diagonal')
        scales = sizes ** -0.5
        for row in range(len(names)):
            for column in range(len(names)):
                for table in (stiffness, capacity):
                    if table[row][column] is not None:
                        table[row][column] = table[row][column] * (scales[row] * scales[column])
        self.scale = np.repeat(scales, np.diff(starts))
        self.stiffness = scipy.sparse.bmat(stiffness, format='csr')
        self.capacity = scipy.sparse.bmat(capacity, format='csr')
        if np.iscomplexobj(self.stiffness.data) and not self.stiffness.data.imag.any():     # e.g. a flow at order m
            self.stiffness = scipy.sparse.csr_matrix((self.stiffness.data.real.copy(), self.stiffness.indices,
                                                      self.stiffness.indptr), shape=self.stiffness.shape)
        self.stiffness.sort_indices()
        self.capacity.sort_indices()
        self.real = not (np.iscomplexobj(self.stiffness.data) or np.iscomplexobj(self.capacity.data))
        self.symmetric = _mirrored(stiffness, False) and _mirrored(capacity, False)
        self.hermitian = _mirrored(stiffness, True) and _mirrored(capacity, True)
        self._constants(scipy.sparse)

    def _constants(self, sparse) -> None:
        """Null vectors of constant potential: their dofs, weights and flags per film part."""
        space = self.film.space
        phi, eta = self.slices['phi'], self.slices['eta']
        parts = space.component_of_dof[self.free['phi']]
        self.phi_parts, self.eta_parts = parts, space.component_of_dof[self.free['eta']]
        count = len(parts)
        constants = sparse.csr_matrix((np.ones(count), (np.arange(phi.start, phi.stop), parts)),
                                      shape=(self.size, space.n_components))
        whole = np.full(space.n_components, space.azimuthal_order == 0)
        whole[space.component_of_dof[~self.free['phi']]] = False       # a held potential fixes the constant

        def vanishes(matrix):
            excess = abs(matrix @ constants) - NULL_TOLERANCE * (abs(matrix) @ constants)
            return excess.tocsc().max(axis=0).toarray().ravel() <= 0.0

        self.right_null = whole & vanishes(self.stiffness)
        self.volume_conserved = self.right_null & vanishes(self.stiffness.T.tocsr())
        # c^T rho M per dof (up to one scale): the weights of the means of phi^ and eta
        self.phi_weights = np.asarray(self.capacity[eta][:, phi].sum(axis=0)).ravel().real
        self.eta_weights = np.asarray(self.capacity[phi][:, eta].sum(axis=0)).ravel().real

    # ---- conversions ----
    def to_fields(self, vector) -> dict:
        """Dof arrays per field of a scaled solution z (n,): x = scale z, 0 on held dofs."""
        solution = self.scale * vector
        return {name: _expanded(solution[part], self.free[name]) for name, part in self.slices.items()}

    def right_hand_side(self, sources) -> np.ndarray:
        """Scaled complex (n,) right-hand side of (K - omega B) z of time-domain sources {equation: (dofs,)}."""
        equations = dict(zip(('eta', 'phi') + self.film.fields[2:], self.film.fields))    # equation -> its row's field
        result = np.zeros(self.size, dtype=np.complex128)
        for equation, values in sources.items():
            if equation not in equations:
                raise ValueError(f"{self.film.name}: no equation {equation!r} to drive (there are "
                                 f"{', '.join(equations)})")
            row = equations[equation]
            values = np.asarray(values)
            if values.shape != self.free[row].shape:
                raise ValueError(f'{self.film.name}: the source of {equation!r} has shape {values.shape}, expected '
                                 f'{self.free[row].shape}')
            result[self.slices[row]] = -_ROW_FACTORS.get(equation, -1j) * values[self.free[row]]
        return self.scale * result


# ---- driven response ----
@dataclass(frozen=True, eq=False)
class FilmResponse:
    """Peak phasors (exp(+j omega t)) of a driven film: eta [m], velocity_potential = j phi_amplitude [m^2/s] (n_dofs,);
    extra: the added fields."""
    omega: float
    eta: np.ndarray
    phi_amplitude: np.ndarray
    extra: dict = field(default_factory=dict)

    @property
    def velocity_potential(self) -> np.ndarray:
        return 1j * self.phi_amplitude


class DrivenFilm:
    """Driven solves of a LinearFilm, one factorisation per frequency (kept for further sources at that frequency, its
    analysis reused for the next); solver: a SparseDirectSolver (None: a host one). release() frees the factor."""

    def __init__(self, film, solver=None):
        from ...solvers.sparse_direct import SparseDirectSolver
        self.film, self.system = film, film.system
        self.solver = SparseDirectSolver(backend='cpu') if solver is None else solver
        self._factor, self._omega = None, None

    def solve(self, omega, sources) -> FilmResponse:
        """FilmResponse at omega [rad/s] > 0 to sources {equation: complex (dofs,)} (LinearFilm.potential_source for
        'phi', mass_source for 'eta')."""
        omega = float(omega)
        if not (math.isfinite(omega) and omega > 0.0):
            raise ValueError(f'{self.film.name}: the drive frequency must be > 0, got {omega / (2.0 * math.pi)!r} Hz (a '
                             'constant force: LinearFilm.static_response or the static thickness)')
        if self.film.system is not self.system:
            raise ValueError(f'{self.film.name}: terms were added to the linear film after this DrivenFilm was made')
        if omega != self._omega:
            self._factorize(omega)
        rhs = self.system.right_hand_side(sources)
        values = self.system.to_fields(self._factor.solve_host(rhs))
        if not np.isfinite(values['eta']).all():
            raise ValueError(self._singular(omega))
        return FilmResponse(omega=omega, eta=values.pop('eta'), phi_amplitude=values.pop('phi'), extra=values)

    def _factorize(self, omega) -> None:
        from ...solvers.arpack_shift_invert import pattern_combination
        self._omega = None
        matrix = pattern_combination((self.system.stiffness, self.system.capacity), (1.0, -omega))
        try:
            self._factor = self.solver.factorize_host(matrix, real=self.system.real, symmetric=self.system.symmetric,
                                                      previous=self._factor)
        except RuntimeError as error:
            self._factor = None
            raise ValueError(f'{self._singular(omega)} ({error})') from error
        self._omega = omega

    def _singular(self, omega) -> str:
        return (f'{self.film.name}: the film cannot be driven at {omega / (2.0 * math.pi):.6g} Hz, a resonance without '
                'damping lies there: add damping or move the frequency')

    def release(self) -> None:
        from ...solvers.cudss_factor import release_factor
        release_factor(self._factor)
        self._factor, self._omega = None, None
