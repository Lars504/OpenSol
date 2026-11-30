"""Driven (frequency-domain) solve of the tetrahedral Nedelec EM path: volume current sources (point dipole,
uniform current on elements), DrivenSolve3D (the column solutions, S matrix and source powers of one frequency) and
solve_driven_3d (assembly with the boundary terms, one factorisation, every right-hand side; FEMPhysics3D.solve_driven
calls it)."""
# System (fem_driven_terms3d header): (K - k0^2 M + sum_b B_b) e = sum_b f_b + f_sources on the full Nedelec numbering,
# restricted like the eigen path (fem3d header): rows / columns of the pinned dofs dropped, Bloch P^H S P and P^H f.
# Sources keep the em_fdtd_3d / 2D FDFD amplitude meaning (physics/em harmonic.py header: an FDTD current J_F is minus
# the textbook impressed current), so the load is f_i = +j omega mu0 int W_i . J_F dV (curl nu curl E - k0^2 eps E =
# -j omega mu0 J_std) and a z dipole of moment I l gives E_theta = -j eta0 k (I l) sin(theta) e^{-jkr} / (4 pi r) in the
# far field (textbook sign flipped; moduli and powers agree). The mesh-constant part g = int W . J_F dV [A m] is cached
# per source and dof map, so a frequency only scales it. Power a source delivers: P = 1/2 Re int E . J_F* dV =
# 1/2 Re(e^T conj(g)) (its radiated + absorbed power; dipole in vacuum eta0 k^2 (I l)^2 / (12 pi)).
# Columns: one 'sources' column (the sum of every volume source, when there are any) then one per excitation of every
# term in term order; every column is solved on the one factor by one solve_host_block call (SuperLU, MUMPS / PARDISO:
# one multi-RHS library solve; cuDSS: one upload, the columns on the device). S[i, j] = term_i.wave_amplitudes(omega, e_j, excitation) over the excitation columns. Equilibration of the
# factor: (|diag K| + k0^2 |diag M| + sum |diag B|)^-1/2 (the eigen path's rule plus the terms).
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, MU0
from ...fem.assembly import pattern_sum, scatter_local
from ...fem.elements3d import nedelec_basis_3d, piola_vectors_3d, tetrahedron_geometry
from ...fem.quadrature3d import tetrahedron_rule
from .fem_driven_terms3d import DrivenBoundaryTerm3D, ScatteringResult3D

SOURCES_COLUMN = 'sources'   # label of the summed volume-source column
CURRENT_CHUNK_ELEMENTS = 65_536   # elements per vectorised quadrature chunk of VolumeCurrent3D (bounds (m, q, n, 3))


class DrivenSource3D(ABC):
    """A volume current source of the driven solve: current_moments(fem) = g (n_dofs,) complex128 [A m] with g_i =
    int W_i . J_F dV (FDTD sign, module header), mesh-constant (cached per dof map by `moments`)."""

    label: str = ''

    def __init__(self):
        self._cached = None   # (dofs, g) of the last dof map

    @abstractmethod
    def current_moments(self, fem) -> np.ndarray:
        """(fem.dofs.n_dofs,) complex128 g = int W . J_F dV of this source on fem's Nedelec map."""

    def moments(self, fem) -> np.ndarray:
        """current_moments cached per dof map (read-only)."""
        if self._cached is None or self._cached[0] is not fem.dofs:
            values = np.asarray(self.current_moments(fem), dtype=np.complex128)
            if values.shape != (fem.dofs.n_dofs,) or not np.all(np.isfinite(values)):
                raise ValueError(f"driven source '{self.label}': current moments must be finite ({fem.dofs.n_dofs},), "
                                 f'got shape {values.shape}')
            values.flags.writeable = False
            self._cached = (fem.dofs, values)
        return self._cached[1]


def _phasor(phase, label) -> complex:
    phase = float(phase)
    if not math.isfinite(phase):
        raise ValueError(f"driven source '{label}': phase must be a finite angle [deg], got {phase!r}")
    return complex(np.exp(1j * math.radians(phase)))


class PointDipole3D(DrivenSource3D):
    """Electric point dipole (current element) of moment I l [A m] along a direction (3,) (normalised) at a point (3,)
    [m], phase [deg] (0 = cos): J_F = I l e^{j phase} u delta(x - x0), so g_i = I l e^{j phase} u . W_i(x0) in the
    element holding x0 (the em_fdtd_3d dipole_source amplitude, FDTD sign). ValueError for a point outside the mesh
    or inside a PEC element."""

    def __init__(self, position, direction, moment, phase=0.0, label='dipole'):
        super().__init__()
        self.label = str(label)
        self.position = np.asarray(position, dtype=np.float64).reshape(3)
        direction = np.asarray(direction, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(direction))
        if not (math.isfinite(norm) and norm > 0.0) or not np.all(np.isfinite(self.position)):
            raise ValueError(f"point dipole '{label}': finite position and nonzero direction needed")
        self.direction = direction / norm
        self.moment = float(moment)
        if not math.isfinite(self.moment):
            raise ValueError(f"point dipole '{label}': moment must be finite [A m], got {moment!r}")
        self.phasor = self.moment * _phasor(phase, label)

    def current_moments(self, fem) -> np.ndarray:
        elements, reference = fem.locate(self.position[None, :])
        element = int(elements[0])
        if element < 0:
            raise ValueError(f"point dipole '{self.label}' at {self.position.tolist()} m lies outside the mesh")
        if fem.pec_elements()[element]:
            raise ValueError(f"point dipole '{self.label}' at {self.position.tolist()} m lies inside a perfect "
                             'conductor (its field is pinned to 0 there)')
        geometry = tetrahedron_geometry(fem.mesh, elements[:1])
        reference_vectors, _ = nedelec_basis_3d(fem.dofs.order, reference[:1])   # (1, n, 3)
        vectors = np.einsum('ji,nj->ni', geometry.inverse[0], reference_vectors[0])   # covariant Piola (n, 3)
        moments = np.zeros(fem.dofs.n_dofs, dtype=np.complex128)
        moments[fem.dofs.element_dofs[element]] = self.phasor * (vectors @ self.direction)
        return moments


class VolumeCurrent3D(DrivenSource3D):
    """Uniform current density J (3,) [A/m^2] (complex: phases per component; FDTD sign) on the elements of a bool
    mask (n_elements,): g_i = int W_i . J dV by a rule exact for the degree of W (PEC elements dropped, their dofs
    are pinned anyway)."""

    def __init__(self, elements, current_density, label='current'):
        super().__init__()
        self.label = str(label)
        self.elements = np.asarray(elements, dtype=bool)
        self.current_density = np.asarray(current_density, dtype=np.complex128).reshape(3)
        if not np.all(np.isfinite(self.current_density)):
            raise ValueError(f"volume current '{label}': current density must be finite [A/m^2]")
        if not self.elements.any():
            raise ValueError(f"volume current '{label}': no elements selected")

    def current_moments(self, fem) -> np.ndarray:
        if self.elements.shape != (fem.mesh.n_elements,):
            raise ValueError(f"volume current '{self.label}': mask {self.elements.shape} does not match the "
                             f'{fem.mesh.n_elements} elements')
        selected = np.flatnonzero(self.elements & ~fem.pec_elements())
        if selected.size == 0:
            raise ValueError(f"volume current '{self.label}': every selected element is a perfect conductor")
        rule = tetrahedron_rule(fem.dofs.order)   # W of degree p times a constant J
        reference_vectors, _ = nedelec_basis_3d(fem.dofs.order, rule.points)   # (q, n, 3)
        moments = np.zeros(fem.dofs.n_dofs, dtype=np.complex128)
        for start in range(0, selected.size, CURRENT_CHUNK_ELEMENTS):
            chunk = selected[start:start + CURRENT_CHUNK_ELEMENTS]
            geometry = tetrahedron_geometry(fem.mesh, chunk)
            vectors = piola_vectors_3d(reference_vectors, geometry)   # (m, q, n, 3)
            # int W_n . J = |det J| sum_q w_q W_n(q) . J; J constant: dot first, then the rule sum
            projected = vectors @ self.current_density.real + 1j * (vectors @ self.current_density.imag)   # (m, q, n)
            local = np.abs(geometry.determinant)[:, None] * np.einsum('q,mqn->mn', rule.weights, projected)
            moments += scatter_local(fem.dofs.n_dofs, fem.dofs.element_dofs[chunk], local)
        return moments


@dataclass(frozen=True, eq=False)
class DrivenSolve3D:
    """One frequency of the driven solve: omega [rad/s], column labels (n_c,) (SOURCES_COLUMN, then the excitation
    labels), solutions (n_dofs, n_c) complex128 full-numbering Nedelec coefficients per column, scattering
    (ScatteringResult3D over the excitation columns, None without excitations), source_powers {source label: W}
    delivered in the sources column, outgoing {term label: (n_exc,) complex b} of the sources column (None without
    sources), term_results {term label: term.result(omega)}, info (unknowns, timings, back end, warnings)."""
    omega: float
    labels: tuple
    solutions: np.ndarray
    scattering: object
    source_powers: dict
    outgoing: object
    term_results: dict
    info: dict

    @property
    def frequency(self) -> float:
        return self.omega / (2.0 * math.pi)

    @property
    def wavelength(self) -> float:
        return 2.0 * math.pi * C0 / self.omega


def driven_operator(curl, mass, k0_squared):
    """CSR K - k0^2 M keeping every stored entry (values only when K and M share one canonical pattern, as
    element_blocks_csr makes them; else a pattern-keeping sum, e.g. Bloch P^H K P)."""
    import scipy.sparse
    if (mass.has_canonical_format and curl.has_canonical_format and np.array_equal(mass.indptr, curl.indptr)
            and np.array_equal(mass.indices, curl.indices)):
        operator = scipy.sparse.csr_matrix((curl.data - k0_squared * mass.data, curl.indices.copy(),
                                            curl.indptr.copy()), shape=curl.shape)
        operator.has_canonical_format = True
        return operator
    scaled = mass.copy()
    scaled.data = -k0_squared * scaled.data
    return pattern_sum([curl.tocsr(), scaled.tocsr()])


def restrict_matrix(matrix, free, prolongation):
    """Free-dof CSR of a full-numbering sparse matrix: P^H B P with a Bloch prolongation, else B[free][:, free]."""
    if prolongation is not None:
        return (prolongation.conj().T @ matrix @ prolongation).tocsr()
    return matrix[free][:, free].tocsr()


def restrict_vectors(block, free, prolongation):
    """Free-dof (n_free, k) of a full-numbering (n_dofs, k) block: P^H f with a Bloch prolongation, else f[free]."""
    if prolongation is not None:
        return np.asarray(prolongation.conj().T @ block, dtype=np.complex128)
    return np.ascontiguousarray(block[free], dtype=np.complex128)


def expand_vectors(block, n_dofs, free, prolongation):
    """Full-numbering (n_dofs, k) of free-dof solutions (n_free, k): P x, else zeros with the free rows set; column-major
    (each column a contiguous vector: the shown field, the terms' wave_amplitudes)."""
    if prolongation is not None:
        return np.asfortranarray(prolongation @ block, dtype=np.complex128)
    full = np.zeros((n_dofs, block.shape[1]), dtype=np.complex128, order='F')
    full[free] = block
    return full


def _term_matrix(term, omega, n_dofs):
    """CSR complex128 B_b of a term (None for none); ValueError for a wrong shape / non-sparse / non-finite one."""
    import scipy.sparse
    matrix = term.matrix(omega)
    if matrix is None:
        return None
    if not scipy.sparse.issparse(matrix) or matrix.shape != (n_dofs, n_dofs):
        raise ValueError(f"boundary term '{term.label}': matrix must be a scipy sparse ({n_dofs}, {n_dofs}) matrix, "
                         f'got {type(matrix).__name__} {getattr(matrix, "shape", None)}')
    matrix = matrix.tocsr().astype(np.complex128, copy=False)
    if not np.all(np.isfinite(matrix.data)):
        raise ValueError(f"boundary term '{term.label}': matrix has non-finite entries")
    return matrix


def _term_load(term, omega, excitation, n_dofs):
    load = np.asarray(term.load(omega, excitation), dtype=np.complex128)
    if load.shape != (n_dofs,) or not np.all(np.isfinite(load)):
        raise ValueError(f"boundary term '{term.label}': load of excitation {excitation} must be finite ({n_dofs},), "
                         f'got shape {load.shape}')
    return load


def _amplitudes(term, omega, solution, excitation):
    values = np.asarray(term.wave_amplitudes(omega, solution, excitation), dtype=np.complex128).reshape(-1)
    if values.shape != (int(term.n_excitations),) or not np.all(np.isfinite(values)):
        raise ValueError(f"boundary term '{term.label}': wave_amplitudes must be finite ({term.n_excitations},), got "
                         f'shape {values.shape}')
    return values


def solve_driven_3d(fem, omega, factorize, reduced=None) -> DrivenSolve3D:
    """Driven solve at omega [rad/s] (module header) of a fem3d.FEMPhysics3D with its boundary_terms and sources:
    assemble (fem.driven_system), prepare / restrict every term, one factor by factorize(operator, symmetric,
    row_scale) -> a factor with solve_host_block (the caller owns and keeps it), every column solved on it; ValueError
    when nothing drives the system. reduced: a solvers.reduced_basis.ResidualReducedBasis of a reduced sweep, tried
    first on the free-dof operator and loads (try_reduced_block: every column within its tolerance, then no factor),
    else the exact solutions join it (add_block)."""
    started = time.perf_counter()
    omega = float(omega)
    if not (math.isfinite(omega) and omega > 0.0):
        raise ValueError(f'driven solve: omega must be finite and > 0 [rad/s], got {omega!r}')
    n_dofs = fem.dofs.n_dofs
    terms = list(fem.boundary_terms)
    sources = list(fem.sources)
    if not sources and not any(int(term.n_excitations) > 0 for term in terms):
        raise ValueError('driven solve: nothing drives the system (no volume source and no port excitation)')
    system = fem.driven_system(omega)
    free, prolongation = system.free, system.prolongation
    k0_squared = (omega / C0) ** 2
    for term in terms:
        if not isinstance(term, DrivenBoundaryTerm3D):
            raise TypeError(f'driven solve: boundary terms must be DrivenBoundaryTerm3D, got {type(term).__name__}')
        term.prepare(fem, omega)
    restricted, symmetric = [], system.symmetric
    for term in terms:
        matrix = _term_matrix(term, omega, n_dofs)
        if matrix is not None:
            restricted.append(restrict_matrix(matrix, free, prolongation))
            symmetric = symmetric and bool(term.symmetric)
    operator = driven_operator(system.curl, system.mass, k0_squared)
    diagonal = np.abs(system.curl.diagonal()) + k0_squared * np.abs(system.mass.diagonal())
    if restricted:
        operator = pattern_sum([operator] + restricted)   # every entry kept: cuDSS plan reuse across frequencies
        for matrix in restricted:
            diagonal = diagonal + np.abs(matrix.diagonal())
    if not np.all(diagonal > 0.0):
        raise ValueError(f'driven solve: {int(np.sum(~(diagonal > 0.0)))} free unknowns have a zero diagonal')
    row_scale = 1.0 / np.sqrt(diagonal)
    # right-hand sides, full numbering: the sources column, then every excitation of every term
    labels, loads, owners = [], [], []   # owners: (term index, excitation) per excitation column, None for sources
    source_moments = {}
    if sources:
        total = np.zeros(n_dofs, dtype=np.complex128)
        for source in sources:
            moments = source.moments(fem)
            source_moments[source.label] = moments
            total += moments
        labels.append(SOURCES_COLUMN)
        loads.append(1j * omega * MU0 * total)
        owners.append(None)
    excitation_labels = []
    for index, term in enumerate(terms):
        count = int(term.n_excitations)
        names = tuple(term.excitation_labels())
        if count < 0 or len(names) != count:
            raise ValueError(f"boundary term '{term.label}': n_excitations {count} with labels {names}")
        for excitation in range(count):
            labels.append(names[excitation])
            excitation_labels.append(names[excitation])
            loads.append(_term_load(term, omega, excitation, n_dofs))
            owners.append((index, excitation))
    assembled = time.perf_counter()
    rhs = restrict_vectors(np.stack(loads, axis=1), free, prolongation)
    if not operator.has_canonical_format:
        operator.sum_duplicates()
    factor, free_solutions = None, None
    if reduced is not None:
        free_solutions = reduced.try_reduced_block(operator, rhs)
    if free_solutions is None:
        factor = factorize(operator, symmetric, row_scale)
    factored = time.perf_counter()
    if factor is not None:
        free_solutions = np.asarray(factor.solve_host_block(rhs), dtype=np.complex128)   # every column in one call
        if reduced is not None:
            reduced.add_block(free_solutions)
    solutions = expand_vectors(free_solutions, n_dofs, free, prolongation)
    del free_solutions, rhs
    # outputs: S over the excitation columns, the sources column's powers and outgoing waves
    scattering = None
    if excitation_labels:
        excitation_columns = [column for column, owner in enumerate(owners) if owner is not None]
        s = np.empty((len(excitation_columns), len(excitation_columns)), dtype=np.complex128)
        for j, column in enumerate(excitation_columns):
            driven_term, driven_excitation = owners[column]
            row = 0
            for index, term in enumerate(terms):
                count = int(term.n_excitations)
                if count == 0:
                    continue
                s[row:row + count, j] = _amplitudes(term, omega, solutions[:, column],
                                                    driven_excitation if index == driven_term else None)
                row += count
        scattering = ScatteringResult3D(frequency=omega / (2.0 * math.pi), labels=tuple(excitation_labels), s=s)
    source_powers, outgoing = {}, None
    if sources:
        field = solutions[:, 0]
        source_powers = {label: 0.5 * float(np.real(field @ np.conj(moments)))
                         for label, moments in source_moments.items()}
        outgoing = {term.label: _amplitudes(term, omega, field, None) for term in terms if int(term.n_excitations)}
    term_results = {term.label: dict(term.result(omega)) for term in terms}
    finished = time.perf_counter()
    info = {'unknowns': int(len(free)), 'columns': len(labels), 'symmetric': bool(symmetric),
            'assembly_seconds': assembled - started, 'factor_seconds': factored - assembled,
            'solve_seconds': finished - factored, 'factor_host_bytes': getattr(factor, 'host_bytes', None),
            'reduced': factor is None,
            'reduced_residual': None if reduced is None else float(reduced.last_residual)}
    return DrivenSolve3D(omega=omega, labels=tuple(labels), solutions=solutions, scattering=scattering,
                         source_powers=source_powers, outgoing=outgoing, term_results=term_results, info=info)
