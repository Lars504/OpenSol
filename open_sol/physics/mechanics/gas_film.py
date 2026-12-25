"""Gas films in the driven response of the FEM solids: GasFilmSystem solves the film pressures together with the
structure (HarmonicSystem with extra unknowns), GasCoupling collects the films of a solver into one system and records
them per frequency, GasFilm is the common base of the film features (modal rows, driven rows, result table)."""
# exp(+j omega t). Film pressure p [Pa] on the free (not vented) film dofs, structure x = [u; ...] with its own pencil
# A:   (K_p + j omega C_p) p = -j omega B u        (Reynolds equation, B u = int psi w dA, w = -u . n the gap opening)
#   A u - B^T p = f                             (the gas pushes the surface along +w)
# The film row times j / omega is symmetric with the structure:
#   [[A, -B^T], [-B, -C_p + (j / omega) K_p]] [u; p] = [f; 0].
# So B enters the constant operator, C_p too, and K_p is a frequency term of power -1 (reduced sweeps keep it). Unknown
# p = s q with one s per film, s^2 (|C_p| + B^2 / |diag K|) = |diag K| on the median row: the film rows then have the
# size of the structure's, which the residual norm of a reduced sweep needs (the factorisations equilibrate by
# themselves: SchurScaleTerm). The time-averaged power the gas takes from the structure is P = p^H K_p p / 2 (its flow
# losses; C_p only stores). Films that are an impedance Z(omega) [Pa s/m] on the surface motion (free-molecular gas,
# sliding films) need no unknown: j omega Z X is a frequency term on the displacement dofs, u^H X u = int |component of
# u|^2 dA, P = Re(Z) omega^2 u^H X u / 2.
# Perturbative modal rows: c = -Re F, k = omega Im F of F = int p conj(w) dA per unit modal velocity (fem.squeeze_film);
# an impedance gives c = Re(Z) psi^H X psi and k = -omega Im(Z) psi^H X psi (gas inertia: a negative stiffness).
import math
from dataclasses import dataclass, replace

import numpy as np

from ...fem.assembly import pattern_sum
from ...fem.mixed_elasticity import embedded
from ...fem.squeeze_film import film_table
from .frequency_response import FrequencyTerm, HarmonicSystem, SchurScaleTerm

SQUEEZE_DRIVEN_COLUMNS = ('frequency', 'force_re', 'force_im', 'power', 'pressure_max')
SQUEEZE_DRIVEN_UNITS = ('Hz', 'N', 'N', 'W', 'Pa')
SLIDE_DRIVEN_COLUMNS = ('frequency', 'impedance_re', 'impedance_im', 'power', 'velocity_rms')
SLIDE_DRIVEN_UNITS = ('Hz', 'Pa s/m', 'Pa s/m', 'W', 'm/s')
_PER_DEPTH_UNITS = {'N': 'N/m', 'W': 'W/m', 'kg': 'kg/m', 'kg/s': 'kg/(s m)', 'N/m': 'N/m^2'}   # planar 2D solids


@dataclass(frozen=True, eq=False)
class FilmGeometry:
    """What a film feature reads of its solid: the mesh, the bool solid elements, the solver's Lagrange dof map (3D: the
    full map; 2D: the solid's) and the 2D ring weight."""
    mesh: object
    solid: np.ndarray
    dofs: object
    axisymmetric: bool = False

    def same(self, other) -> bool:
        """True when `other` (None: False) has this dof map and solid: surface matrices built on it still hold."""
        return other is not None and self.dofs is other.dofs and (
            self.solid is other.solid or np.array_equal(self.solid, other.solid))


@dataclass(frozen=True, eq=False)
class FilmBlock:
    """One pressure film as extra unknowns (module header), rows = its free dofs: coupling B (n_p, n_u) over the
    displacement dofs, conductance K_p, compressibility C_p (None: incompressible), measure int psi_i dA."""
    label: str
    coupling: object
    conductance: object
    compressibility: object
    measure: np.ndarray

    def __post_init__(self):
        if not self.measure.size:
            raise ValueError(f'{self.label}: every pressure dof lies on the vented rim: refine the mesh of the film '
                             'face (at least one inner dof)')

    def modal_force(self, mode, omega) -> complex:
        """F = int p conj(w) dA of the film alone per unit modal velocity of a mode over the displacement dofs."""
        from ...solvers.sparse_direct import factorize_host
        operator = self.conductance.astype(np.complex128)
        if self.compressibility is not None:
            operator = operator + 1j * omega * self.compressibility
        opening = self.coupling @ mode
        return complex(factorize_host(operator).solve_host(-opening) @ np.conj(opening))


class ImpedanceTerm:
    """A film that acts as an impedance on the displacement (module header): X (n_u, n_u) with u^H X u = int
    |component|^2 dA, impedance(omega) -> Z [Pa s/m]; constant: Z does not depend on omega (a term of power 1: reduced
    sweeps)."""

    def __init__(self, label, matrix, impedance, constant):
        self.label, self.impedance, self.constant = label, impedance, constant
        self.matrix = matrix.tocsr()
        self.dofs = np.unique(self.matrix.indices).astype(np.int64)
        self._local = self.matrix[self.dofs][:, self.dofs].tocsr()

    def frequency_term(self) -> FrequencyTerm:
        """j omega Z(omega) X."""
        power = (1j * complex(self.impedance(1.0)), 1) if self.constant else None
        return FrequencyTerm(self.matrix, lambda omega: 1j * omega * complex(self.impedance(omega)), self.label, power)

    def square(self, displacement) -> float:
        """u^H X u [m^2 x area] of a vector over the displacement dofs."""
        values = np.asarray(displacement)[self.dofs]
        return float(np.real(np.vdot(values, self._local @ values)))


class GasFilm:
    """Base of the film feature runtimes registered in solver.squeeze_films: rows (modal, of the last eigen solve) and
    driven (per frequency); a subclass gives parts(geometry) -> (FilmBlock or None, ImpedanceTerm or None), modal_force
    / record and the table extras."""
    driven_columns, driven_units = SQUEEZE_DRIVEN_COLUMNS, SQUEEZE_DRIVEN_UNITS
    planar = False   # True: per m of depth (planar triangles)

    def __init__(self, name):
        self.name = str(name)
        self.rows = None      # fem.squeeze_film.mode_gas_damping rows of the last eigen solve
        self.driven = []      # rows (driven_columns) of the last frequency response, in solve order

    def label(self):
        return f"gas film '{self.name}'"

    def parts(self, geometry) -> tuple:
        """(FilmBlock or None, ImpedanceTerm or None) on the last assembly."""
        raise NotImplementedError

    def extras(self) -> dict:
        """Extra entries of the result table."""
        return {}

    def clear_driven(self) -> None:
        self.driven = []

    def evaluate(self, geometry, resonances, mass, n_vector) -> list:
        """Rows per resonance (displacement over every pencil dof, the first n_vector the interleaved u) with the
        pencil's host mass CSR: the perturbative damping of each mode; kept as rows."""
        block, term = self.parts(geometry)
        rows = []
        for resonance in resonances:
            mode = np.asarray(resonance.displacement)
            omega = float(resonance.omega)
            effective_mass = float(np.real(np.vdot(mode, mass @ mode)))
            if term is None:
                force = block.modal_force(mode[:n_vector], omega)
                damping, stiffness = -force.real, omega * force.imag
            else:
                impedance, square = complex(term.impedance(omega)), term.square(mode[:n_vector])
                damping, stiffness = impedance.real * square, -omega * impedance.imag * square
            rows.append(gas_row(omega, effective_mass, damping, stiffness))
        self.rows, self.driven = rows, []
        return rows

    def record(self, omega, displacement, block, term, pressure) -> None:
        """Append the driven row at omega [rad/s] from the displacement dofs and, with a block, its pressures [Pa]."""
        if term is None:
            force = complex(block.measure @ pressure)
            power = 0.5 * float(np.real(np.vdot(pressure, block.conductance @ pressure)))
            peak = float(np.abs(pressure).max()) if pressure.size else 0.0
        else:
            impedance = complex(term.impedance(omega))
            opening = self.opening(displacement)
            force = -1j * omega * impedance * complex(self.opening_measure() @ opening)
            power = 0.5 * impedance.real * omega * omega * term.square(displacement)
            peak = abs(omega * impedance) * float(np.abs(opening).max())
        self.driven.append([omega / (2.0 * math.pi), force.real, force.imag, power, peak])

    def table(self) -> dict:
        """'table' result: the driven rows of a frequency response, else the modal rows (FILM_TABLE_COLUMNS), plus the
        extras; ValueError before either."""
        if self.driven:
            table = {'kind': 'table', 'columns': list(self.driven_columns), 'units': list(self.driven_units),
                     'rows': sorted(self.driven), **self.extras()}
        elif self.rows is not None:
            table = film_table(self.rows, **self.extras())
        else:
            raise ValueError(f'{self.label()}: not evaluated yet: an eigenfrequency study gives the gas damping per '
                             'resonance, a frequency_response study the film response per frequency')
        if self.planar:
            table['units'] = [_PER_DEPTH_UNITS.get(unit, unit) for unit in table['units']]
        return table


def gas_row(omega, effective_mass, damping, stiffness) -> dict:
    """fem.squeeze_film.mode_gas_damping row of c [kg/s] and k [N/m] at omega [rad/s] for m_eff [kg]."""
    return {'frequency': omega / (2.0 * math.pi), 'effective_mass': effective_mass, 'gas_damping': damping,
            'gas_stiffness': stiffness, 'gamma_gas': damping / effective_mass,
            'q_gas': math.inf if damping == 0.0 else omega * effective_mass / damping}


class GasCoupling:
    """The films of one solver on one assembly: their blocks and impedance terms, the HarmonicSystem that holds them
    (system) and their driven rows per solved frequency (record)."""

    def __init__(self, films, geometry):
        self.entries = [(film, *film.parts(geometry)) for film in films]
        self.blocks = [block for _, block, _ in self.entries if block is not None]
        self.terms = [term for _, _, term in self.entries if term is not None]
        self.current = None   # the system of the last call of system()

    def output_rows(self) -> np.ndarray:
        """Int64 displacement dofs record reads (the impedance films' surfaces)."""
        return np.concatenate([term.dofs for term in self.terms]) if self.terms else np.zeros(0, dtype=np.int64)

    def system(self, operator, loss, mass, free, column_map=None, *, terms=(), scale_terms=(), **options):
        """HarmonicSystem of the structure's pencil with the films (arguments as HarmonicSystem's)."""
        n_dofs = int(operator.shape[0])
        film_terms = [term.frequency_term() for term in self.terms]
        terms = tuple(terms) + tuple(replace(term, matrix=embedded(term.matrix, n_dofs)) for term in film_terms)
        if self.blocks:
            self.current = GasFilmSystem(operator, loss, mass, free, column_map, blocks=self.blocks, terms=terms,
                                         scale_terms=scale_terms, **options)
        else:
            self.current = HarmonicSystem(operator, loss, mass, free, column_map, terms=terms, scale_terms=scale_terms,
                                          **options)
        return self.current

    def record(self, omega, solution) -> None:
        """Append every film's driven row from the last solve of `current` (its film pressures) and its solution."""
        pressures = iter(self.current.film_pressures if self.blocks else ())
        for film, block, term in self.entries:
            film.record(omega, solution, block, term, None if block is None else next(pressures))


def harmonic_system(gas, *arguments, **options):
    """HarmonicSystem of the arguments, through the GasCoupling when there is one (None: exactly HarmonicSystem)."""
    return HarmonicSystem(*arguments, **options) if gas is None else gas.system(*arguments, **options)


class GasFilmSystem(HarmonicSystem):
    """HarmonicSystem of a structure (n unknowns) with the pressures of FilmBlock films behind them (module header).
    Inputs and outputs of every call stay over the structure's n unknowns; film_pressures: the pressures [Pa] of the
    last solve, one array per block."""

    def __init__(self, operator, loss, mass, free, column_map=None, runtime=None, previous=None, loads=(), terms=(),
                 scale_terms=(), blocks=()):
        import scipy.sparse
        self.n_structure = int(operator.shape[0])
        sizes = [int(block.coupling.shape[0]) for block in blocks]
        starts = self.n_structure + np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
        n_total = int(starts[-1])
        self._blocks = [(slice(int(start), int(start) + size), _film_scale(operator, block))
                        for start, size, block in zip(starts, sizes, blocks)]
        parts = [embedded(operator, n_total)]
        terms = [replace(term, matrix=embedded(term.matrix, n_total)) for term in terms]
        scale_terms = [SchurScaleTerm(embedded(term.coupling, n_total)) for term in scale_terms]
        # booked (estimate): the padded copies of the operator, loss and mass, host, and per film B twice, K_p and C_p
        for (rows, scale), block in zip(self._blocks, blocks):
            coupling = (scale * block.coupling).tocsr()
            parts += [embedded(-coupling, n_total, row_offset=rows.start),
                      embedded((-coupling.T).tocsr(), n_total, column_offset=rows.start)]
            if block.compressibility is not None:
                parts.append(embedded(-(scale * scale) * block.compressibility, n_total, rows.start, rows.start))
            terms.append(FrequencyTerm(embedded((scale * scale) * block.conductance, n_total, rows.start, rows.start),
                                       lambda omega: 1j / omega, block.label, (1j, -1)))
            scale_terms.append(SchurScaleTerm(embedded(coupling, n_total, row_offset=rows.start)))
        n_films = n_total - self.n_structure
        if column_map is not None:
            column_map = scipy.sparse.block_diag((column_map, scipy.sparse.identity(n_films)), format='csr')
        self.film_pressures = []
        self._given_functionals = None
        super().__init__(pattern_sum(parts), None if loss is None else embedded(loss, n_total),
                         embedded(mass, n_total), np.concatenate([np.asarray(free, dtype=bool),
                                                                  np.ones(n_films, dtype=bool)]),
                         column_map, runtime=runtime, previous=previous, loads=loads, terms=terms,
                         scale_terms=scale_terms)
        self._n_films = n_films

    def _padded(self, values, axis=-1) -> np.ndarray:
        """values with zeros at the film unknowns along axis."""
        values = np.asarray(values)
        shape = list(values.shape)
        shape[axis] = self._n_films
        return np.concatenate([values, np.zeros(shape, dtype=values.dtype)], axis=axis)

    def solve(self, omega, fixed, load, extra_rhs=(), fields=True, product_at_rows=False):
        solution, product = super().solve(omega, self._padded(fixed), self._padded(load), extra_rhs, fields,
                                          product_at_rows)
        self.film_pressures = [scale * solution[rows] for rows, scale in self._blocks]
        return solution[:self.n_structure], product[:self.n_structure]

    def last_solution(self):
        solution = super().last_solution()
        return None if solution is None else solution[:self.n_structure]

    @property
    def functionals(self):
        return self._given_functionals

    def set_functionals(self, weights) -> None:
        super().set_functionals(None if weights is None else self._padded(weights))
        self._given_functionals = weights   # the caller compares the array it gave

    def solve_columns(self, omega, loads, rows) -> np.ndarray:
        return super().solve_columns(omega, self._padded(loads), rows)

    def solve_block(self, omega, loads) -> np.ndarray:
        return super().solve_block(omega, self._padded(loads, axis=0))[:self.n_structure]

    def plan_reduced(self, omegas, method, fixed, load, extra_rhs=(), **options) -> dict:
        if method == 'modal':
            raise ValueError(f"{options.get('label', 'solid')}: sweep_method 'modal' has no film pressure in its basis "
                             "of structural modes: use sweep_method 'adaptive' or 'direct' with a squeeze film")
        return super().plan_reduced(omegas, method, self._padded(fixed), self._padded(load), extra_rhs, **options)

    def set_output_rows(self, rows) -> None:
        films = np.arange(self.n_structure, self.n_structure + self._n_films, dtype=np.int64)
        super().set_output_rows(np.concatenate([np.asarray(rows, dtype=np.int64).ravel(), films]))


def _film_scale(operator, block) -> float:
    """s of the scaled film unknown (module header) from the median diagonals of the coupled rows; 1 where the constant
    operator has none (a viscoelastic mixed solid: its frequency terms refuse a reduced sweep, the only reader of s)."""
    coupling = block.coupling.tocsr()
    diagonal = np.abs(operator.diagonal())[:coupling.shape[1]]
    coupled = np.unique(coupling.indices)
    typical = float(np.median(diagonal[coupled])) if coupled.size else 0.0
    if not typical > 0.0:
        return 1.0
    squares = coupling.copy()
    squares.data = squares.data ** 2
    own = np.asarray(squares @ np.divide(1.0, diagonal, out=np.zeros_like(diagonal), where=diagonal > 0.0)).ravel()
    if block.compressibility is not None:
        own = own + np.abs(block.compressibility.diagonal())
    return math.sqrt(typical / float(np.median(own)))


class GasFilmSolver:
    """Mixin of the FEM solids: their film features (squeeze_films) in the modal and driven solves. Hooks:
    _film_geometry() -> FilmGeometry of the last assembly, _gas_refused() -> why this solid takes no film ('')."""
    squeeze_films = ()      # GasFilm runtimes; the solvers set a list
    _gas = None             # (FilmGeometry, film count, GasCoupling) of the last assembly

    def _film_geometry(self) -> FilmGeometry:
        raise NotImplementedError

    def _gas_refused(self) -> str:
        return ''

    def add_squeeze_film(self, film):
        """Register a gas_film.GasFilm (evaluated after every eigenfrequency solve, part of the frequency response);
        returns it."""
        self.squeeze_films.append(film)
        return film

    def _refuse_gas_films(self, what='') -> None:
        """ValueError when films are registered but the solid (or `what`) cannot take them."""
        reason = what or self._gas_refused()
        if self.squeeze_films and reason:
            names = ', '.join(film.label() for film in self.squeeze_films)
            raise ValueError(f'{self._label()}: {names} not available with {reason}')

    def _gas_coupling(self):
        """GasCoupling of the films on the current assembly (kept while its geometry holds), None without films."""
        if not self.squeeze_films:
            return None
        geometry = self._film_geometry()
        kept = self._gas
        if kept is None or not geometry.same(kept[0]) or kept[1] != len(self.squeeze_films):
            self._refuse_gas_films()
            kept = self._gas = (geometry, len(self.squeeze_films), GasCoupling(self.squeeze_films, geometry))
        return kept[2]

    def _gas_output_rows(self) -> np.ndarray:
        """Displacement dofs the films' records read."""
        gas = self._gas_coupling()
        return np.zeros(0, dtype=np.int64) if gas is None else gas.output_rows()

    def _record_gas(self, omega, solution) -> None:
        """The films' driven rows of the solve just made at omega [rad/s]."""
        gas = self._gas_coupling()
        if gas is not None:
            gas.record(omega, solution)

    def _clear_gas_records(self) -> None:
        for film in self.squeeze_films:
            film.clear_driven()

    def _evaluated_films(self, solve):
        """The ModalSolve after the gas damping of every film per resonance (perturbative: the modes are unchanged)."""
        if self.squeeze_films:
            self._refuse_gas_films()
            geometry = self._film_geometry()
            n_vector = self.system.components * geometry.dofs.n_dofs
            for film in self.squeeze_films:
                film.evaluate(geometry, solve.resonances, self.modal_mass, n_vector)
        return solve
