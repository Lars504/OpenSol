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
# factor: (|diag K| + k0^2 |diag M| + sum |diag B|)^-1/2 (the eigen path's rule plus the terms), host SuperLU included
# (scale_superlu). Every direct solve is checked: a column residual above DIRECT_RESIDUAL_RTOL raises.
# Beam envelope (fem_envelope3d header): with a wave vector k the unknowns are the envelope A of E = A e^{-j k.x}; the
# curl blocks gain the envelope terms (fem.envelope3d), loads of terms are scaled by e^{+j k.x0} of their face and
# their wave_amplitudes read e e^{-j k.x0}, volume sources load by envelope_moments; info['wave_vector'] keeps k.
# Low-rank terms (fem_driven_terms3d header): B = U D U^T enters as a border, [[S, U_f], [U_r, -D^-1]] [x; y] = [f; 0]
# with U_f = U[free] / P^H U and U_r = U_f^T / U^T P (Bloch), so y = D U_r x and S x + U_f D U_r x = f; one factor of
# the bordered matrix (symmetric without a Bloch phase), its border rows equilibrated by |diag D^-1|^-1/2. Chosen over
# Woodbury on the factor of S: S alone is singular at the resonances of the structure closed by the natural (PMC)
# port faces, where the Woodbury capacitance matrix cancels to round-off; the bordered matrix is singular only where
# the ported system is. The reduced sweep sees S + U_f D U_r as one operator (_BorderedOperator: only products), so its
# basis stays on the free numbering and the border unknowns are never kept.
import math
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ...core.constants import C0, MU0
from ...fem.assembly import pattern_sum, scatter_local
from ...fem.curved3d import p2_geometry, p2_reference
from ...fem.elements3d import nedelec_basis_3d, piola_vectors_3d, tetrahedron_geometry
from ...fem.quadrature3d import tetrahedron_rule
from .fem_driven_terms3d import DrivenBoundaryTerm3D, ScatteringResult3D, reference_impedances
from .fem_envelope3d import term_support_phase

SOURCES_COLUMN = 'sources'   # label of the summed volume-source column
CURRENT_CHUNK_ELEMENTS = 65_536   # elements per vectorised quadrature chunk of VolumeCurrent3D (bounds (m, q, n, 3))
DIRECT_RESIDUAL_RTOL = 1e-4       # worst column ||A x - b|| / ||b|| of a direct factor's solve (garbage was 3e12)


class DrivenSource3D(ABC):
    """A volume current source of the driven solve: current_moments(fem) = g (n_dofs,) complex128 [A m] with g_i =
    int W_i . J_F dV (FDTD sign, module header), mesh-constant (cached per dof map by `moments`)."""

    label: str = ''

    def __init__(self):
        self._cached = None   # (dofs, g) of the last dof map

    @abstractmethod
    def current_moments(self, fem) -> np.ndarray:
        """(fem.dofs.n_dofs,) complex128 g = int W . J_F dV of this source on fem's Nedelec map."""

    def envelope_moments(self, fem, wave_vector) -> np.ndarray:
        """(n_dofs,) complex128 load moments of the beam-envelope solve (fem_envelope3d header): int W e^{+j k . x} .
        J_F dV for the wave vector (3,) [rad/m]; ValueError for a source kind without an envelope form."""
        raise ValueError(f"driven source '{self.label}' ({type(self).__name__}) cannot drive a beam-envelope solve "
                         '(its envelope load is not built): use a wave port or a point dipole, or no beam_envelope')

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
        if fem.mesh.curved_elements()[element]:   # P2 geometry (fem.curved3d): J^-T at the point itself
            # the locator's coordinates are affine; the P2 coordinates of the same physical point by Newton
            reference = p2_reference(fem.mesh, elements[:1], self.position[None, :], reference[:1])
            inverse = p2_geometry(fem.mesh, elements[:1], reference[:, None, :])[3][0, 0]
        else:
            inverse = tetrahedron_geometry(fem.mesh, elements[:1]).inverse[0]
        reference_vectors, _ = nedelec_basis_3d(fem.dofs.order, reference[:1])   # (1, n, 3)
        vectors = np.einsum('ji,nj->ni', inverse, reference_vectors[0])   # covariant Piola (n, 3)
        moments = np.zeros(fem.dofs.n_dofs, dtype=np.complex128)
        moments[fem.dofs.element_dofs[element]] = self.phasor * (vectors @ self.direction)
        return moments

    def envelope_moments(self, fem, wave_vector) -> np.ndarray:
        """moments x e^{+j k . x0}: exact for the point source."""
        phase = np.exp(1j * float(self.position @ np.asarray(wave_vector, dtype=np.float64).reshape(3)))
        return self.moments(fem) * phase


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
        curved = fem.mesh.curved_elements()
        if curved[selected].any():   # P2 geometry: a rule exact for the straight case, one degree more when curved
            rule = tetrahedron_rule(fem.dofs.order + 2)
            reference_vectors, _ = nedelec_basis_3d(fem.dofs.order, rule.points)
        for part in (selected[~curved[selected]], selected[curved[selected]]):
            for start in range(0, part.size, CURRENT_CHUNK_ELEMENTS):
                chunk = part[start:start + CURRENT_CHUNK_ELEMENTS]
                if curved[chunk[0]]:   # per-point J^-T and |det J| (fem.curved3d)
                    _, _, determinant, inverse = p2_geometry(fem.mesh, chunk, rule.points)
                    vectors = np.einsum('mqji,qnj->mqni', inverse, reference_vectors)
                    weights = np.abs(determinant) * rule.weights[None, :]   # (m, q)
                else:
                    geometry = tetrahedron_geometry(fem.mesh, chunk)
                    vectors = piola_vectors_3d(reference_vectors, geometry)   # (m, q, n, 3)
                    weights = np.abs(geometry.determinant)[:, None] * rule.weights[None, :]
                # int W_n . J = sum_q |det J| w_q W_n(q) . J; J constant: dot first, then the rule sum
                projected = vectors @ self.current_density.real + 1j * (vectors @ self.current_density.imag)
                local = np.einsum('mq,mqn->mn', weights, projected)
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


def _term_low_rank(term, omega, n_dofs):
    """(U CSC complex128 (n_dofs, r), D (r, r) complex128) of a low-rank term, None for none; ValueError for a wrong
    shape, a non-finite entry, an asymmetric or singular D."""
    import scipy.sparse
    factors = term.low_rank(omega)
    if factors is None:
        return None
    vectors, middle = factors
    vectors = (scipy.sparse.csc_matrix(vectors, dtype=np.complex128) if scipy.sparse.issparse(vectors)
               else scipy.sparse.csc_matrix(np.asarray(vectors, dtype=np.complex128)))
    if vectors.ndim != 2 or vectors.shape[0] != n_dofs or vectors.shape[1] < 1:
        raise ValueError(f"boundary term '{term.label}': low_rank U must be ({n_dofs}, r >= 1), got {vectors.shape}")
    middle = np.asarray(middle, dtype=np.complex128)
    rank = vectors.shape[1]
    middle = np.diag(middle) if middle.shape == (rank,) else middle
    if middle.shape != (rank, rank):
        raise ValueError(f"boundary term '{term.label}': low_rank D must be ({rank},) or ({rank}, {rank}), got "
                         f'{middle.shape}')
    if not (np.all(np.isfinite(vectors.data)) and np.all(np.isfinite(middle))):
        raise ValueError(f"boundary term '{term.label}': low_rank has non-finite entries")
    scale = float(np.max(np.abs(middle)))
    if not scale > 0.0 or float(np.max(np.abs(middle - middle.T))) > 1e-12 * scale:
        raise ValueError(f"boundary term '{term.label}': low_rank D must be symmetric and nonzero")
    return vectors, middle


class _Border:
    """The border of the low-rank terms on the free numbering: columns U_f (n, r) CSC, rows U_r (r, n) CSR, D and
    D^-1 (r, r); rank, diagonal() |diag U_f D U_r|, row_scale of the border rows, bordered(S) the CSR matrix,
    operator(S) the product-only operator S + U_f D U_r."""

    def __init__(self, columns, rows, middle):
        self.columns, self.rows, self.middle = columns, rows, middle
        self.rank = int(middle.shape[0])
        try:
            inverse = np.linalg.inv(middle)
        except np.linalg.LinAlgError as exc:
            raise ValueError('driven solve: a low-rank term has a singular D') from exc
        self.inverse = 0.5 * (inverse + inverse.T)   # exactly symmetric: a symmetric factor reads one triangle
        border_diagonal = np.abs(np.diag(self.inverse))
        self.row_scale = 1.0 / np.sqrt(np.where(border_diagonal > 0.0, border_diagonal, 1.0))

    def diagonal(self) -> np.ndarray:
        product = self.columns @ self.middle   # dense (n, r)
        return np.abs(np.asarray(self.rows.T.multiply(product).sum(axis=1)).ravel())

    def bordered(self, operator):
        import scipy.sparse
        matrix = scipy.sparse.bmat([[operator, self.columns], [self.rows, scipy.sparse.csr_matrix(-self.inverse)]],
                                   format='csr').astype(np.complex128)
        matrix.sum_duplicates()
        return matrix

    def operator(self, operator):
        return _BorderedOperator(operator, self.columns, self.middle, self.rows)


class _BorderedOperator:
    """S + U_f D U_r as a product-only operator (solvers.reduced_basis needs only `@` with an (n, k) block)."""

    def __init__(self, operator, columns, middle, rows):
        self.shape = operator.shape
        self._parts = (operator, columns, middle, rows)

    def __matmul__(self, block):
        operator, columns, middle, rows = self._parts
        return operator @ block + columns @ (middle @ (rows @ block))


def _restricted_border(factors, free, prolongation):
    """(U_f CSC (n_free, r), U_r CSR (r, n_free), D) of one low-rank term."""
    vectors, middle = factors
    if prolongation is not None:
        return ((prolongation.conj().T @ vectors).tocsc(), (vectors.T @ prolongation).tocsr(), middle)
    columns = vectors[free].tocsc()
    return columns, columns.T.tocsr(), middle


def _joined_border(borders) -> _Border:
    """One _Border of every low-rank term (columns side by side, D block diagonal)."""
    import scipy.linalg
    import scipy.sparse
    columns = scipy.sparse.hstack([border[0] for border in borders], format='csc')
    rows = scipy.sparse.vstack([border[1] for border in borders], format='csr')
    return _Border(columns, rows, scipy.linalg.block_diag(*[border[2] for border in borders]))


def _check_direct_residual(factor, matrix, solutions, block, omega) -> None:
    """RuntimeError when a direct factor's worst column residual ||A x - b|| / ||b|| exceeds DIRECT_RESIDUAL_RTOL (an
    unstable pivot sequence returns garbage silently); an iterative KrylovSolve checks its own tolerance."""
    from ...solvers.nedelec_krylov import KrylovSolve
    if isinstance(factor, KrylovSolve):
        return
    residuals = []
    for column in range(block.shape[1]):   # one column at a time: no block-sized temporaries
        norm = float(np.linalg.norm(block[:, column]))
        residual = float(np.linalg.norm(matrix @ solutions[:, column] - block[:, column]))
        residuals.append(residual / norm if norm > 0.0 else residual)
    worst = float(np.max(residuals))   # NaN propagates and fails the check below
    if not worst <= DIRECT_RESIDUAL_RTOL:
        raise RuntimeError(f'driven solve at omega {omega:.6g} rad/s: the direct factor left a relative residual '
                           f'{worst:.3g} (> {DIRECT_RESIDUAL_RTOL:g}): an unstable pivot sequence; try another '
                           'linear solver back end')


def _term_load(term, omega, excitation, n_dofs):
    load = np.asarray(term.load(omega, excitation), dtype=np.complex128)
    if load.shape != (n_dofs,) or not np.all(np.isfinite(load)):
        raise ValueError(f"boundary term '{term.label}': load of excitation {excitation} must be finite ({n_dofs},), "
                         f'got shape {load.shape}')
    return load


def _phased(solution, term_phases, index):
    """The column a term reads: the envelope coefficients times e^{-j k . x0} of its face (beam envelope), else as
    solved."""
    phase = term_phases.get(index)
    return solution if phase is None else solution * phase


def _amplitudes(term, omega, solution, excitation):
    values = np.asarray(term.wave_amplitudes(omega, solution, excitation), dtype=np.complex128).reshape(-1)
    if values.shape != (int(term.n_excitations),) or not np.all(np.isfinite(values)):
        raise ValueError(f"boundary term '{term.label}': wave_amplitudes must be finite ({term.n_excitations},), got "
                         f'shape {values.shape}')
    return values


FROM_FEM = object()   # wave_vector default of solve_driven_3d: fem.envelope_wave_vector(omega)


def solve_driven_3d(fem, omega, factorize, reduced=None, terms=None, sources=None, excite=True,
                    wave_vector=FROM_FEM) -> DrivenSolve3D:
    """Driven solve at omega [rad/s] (module header) of a fem3d.FEMPhysics3D with its boundary_terms and sources:
    prepare every term, assemble (fem.driven_system), restrict every term, one factor by factorize(operator,
    symmetric, row_scale) -> a factor with solve_host_block (the caller owns and keeps it), every column solved on it;
    ValueError when nothing drives the system. reduced: a solvers.reduced_basis.ResidualReducedBasis of a reduced
    sweep, tried first on the free-dof operator and loads (try_reduced_block: every column within its tolerance, then
    no factor), else the exact solutions join it (add_block). terms / sources (None: the fem's) and excite=False (no
    excitation columns: the sources column alone) serve the generated-harmonic solves (fem_nonlinear3d); wave_vector:
    the beam-envelope k (3,) [rad/m] or None (full field), default the fem's envelope at omega (fem_envelope3d
    header: term loads / amplitudes phased by e^{-j k . x0} of their face, sources by their envelope_moments)."""
    started = time.perf_counter()
    omega = float(omega)
    if not (math.isfinite(omega) and omega > 0.0):
        raise ValueError(f'driven solve: omega must be finite and > 0 [rad/s], got {omega!r}')
    n_dofs = fem.dofs.n_dofs
    terms = list(fem.boundary_terms if terms is None else terms)
    sources = list(fem.sources if sources is None else sources)
    if not sources and not (excite and any(int(term.n_excitations) > 0 for term in terms)):
        raise ValueError('driven solve: nothing drives the system (no volume source and no port excitation)')
    for term in terms:   # before the assembly: a port-derived envelope wave vector reads the prepared mode
        if not isinstance(term, DrivenBoundaryTerm3D):
            raise TypeError(f'driven solve: boundary terms must be DrivenBoundaryTerm3D, got {type(term).__name__}')
        term.prepare(fem, omega)
    if wave_vector is FROM_FEM:
        wave_vector = fem.envelope_wave_vector(omega)
    if wave_vector is not None:
        wave_vector = np.asarray(wave_vector, dtype=np.float64).reshape(3)
    system = fem.driven_system(omega, wave_vector)
    free, prolongation = system.free, system.prolongation
    k0_squared = (omega / C0) ** 2
    restricted, symmetric, borders = [], system.symmetric, []
    term_phases = {}   # term index -> e^{-j k . x0} of its face (beam envelope; 1 without)
    dof_points = None if wave_vector is None else fem.dofs.dof_points()
    for index, term in enumerate(terms):
        factors = _term_low_rank(term, omega, n_dofs)
        if wave_vector is not None and (factors is not None or int(term.n_excitations) > 0):
            rows = [np.zeros(0, dtype=np.int64)] if factors is None else [factors[0].tocoo().row.astype(np.int64)]
            rows += [np.flatnonzero(_term_load(term, omega, excitation, n_dofs))
                     for excitation in range(int(term.n_excitations))]
            term_phases[index] = term_support_phase(dof_points, wave_vector, np.unique(np.concatenate(rows)),
                                                    term.label)
        if factors is not None:   # matrix() is not called for a low-rank term
            borders.append(_restricted_border(factors, free, prolongation))
            symmetric = symmetric and bool(term.symmetric)
            continue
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
    border = _joined_border(borders) if borders else None
    if border is not None:
        diagonal = diagonal + border.diagonal()
    if not np.all(diagonal > 0.0):
        raise ValueError(f'driven solve: {int(np.sum(~(diagonal > 0.0)))} free unknowns have a zero diagonal')
    row_scale = 1.0 / np.sqrt(diagonal)
    # right-hand sides, full numbering: the sources column, then every excitation of every term
    labels, loads, owners = [], [], []   # owners: (term index, excitation) per excitation column, None for sources
    source_moments = {}
    if sources:
        total = np.zeros(n_dofs, dtype=np.complex128)
        for source in sources:
            moments = source.moments(fem) if wave_vector is None else source.envelope_moments(fem, wave_vector)
            source_moments[source.label] = moments
            total += moments
        labels.append(SOURCES_COLUMN)
        loads.append(1j * omega * MU0 * total)
        owners.append(None)
    excitation_labels = []
    for index, term in enumerate(terms if excite else ()):
        count = int(term.n_excitations)
        names = tuple(term.excitation_labels())
        if count < 0 or len(names) != count:
            raise ValueError(f"boundary term '{term.label}': n_excitations {count} with labels {names}")
        for excitation in range(count):
            labels.append(names[excitation])
            excitation_labels.append(names[excitation])
            load = _term_load(term, omega, excitation, n_dofs)
            loads.append(load if index not in term_phases else load * np.conj(term_phases[index]))
            owners.append((index, excitation))
    assembled = time.perf_counter()
    rhs = restrict_vectors(np.stack(loads, axis=1), free, prolongation)
    if not operator.has_canonical_format:
        operator.sum_duplicates()
    factor, free_solutions = None, None
    if reduced is not None:
        free_solutions = reduced.try_reduced_block(operator if border is None else border.operator(operator), rhs)
    factored_matrix = None
    if free_solutions is None:
        if border is None:
            factored_matrix = operator
            factor = factorize(operator, symmetric, row_scale)
        else:
            factored_matrix = border.bordered(operator)
            factor = factorize(factored_matrix, symmetric, np.concatenate([row_scale, border.row_scale]))
    factored = time.perf_counter()
    if factor is not None:
        block = rhs if border is None else np.concatenate(
            [rhs, np.zeros((border.rank, rhs.shape[1]), dtype=np.complex128)])
        free_solutions = np.asarray(factor.solve_host_block(block), dtype=np.complex128)   # every column in one call
        _check_direct_residual(factor, factored_matrix, free_solutions, block, omega)
        free_solutions = free_solutions[:len(free)]   # drop the border unknowns y = D U_r x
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
                s[row:row + count, j] = _amplitudes(term, omega, _phased(solutions[:, column], term_phases, index),
                                                    driven_excitation if index == driven_term else None)
                row += count
    term_results = {term.label: dict(term.result(omega)) for term in terms}
    if excitation_labels:
        scattering = ScatteringResult3D(frequency=omega / (2.0 * math.pi), labels=tuple(excitation_labels), s=s,
                                        impedances=reference_impedances(terms, term_results))
    source_powers, outgoing = {}, None
    if sources:
        field = solutions[:, 0]
        source_powers = {label: 0.5 * float(np.real(field @ np.conj(moments)))
                         for label, moments in source_moments.items()}
        outgoing = {term.label: _amplitudes(term, omega, _phased(field, term_phases, index), None)
                    for index, term in enumerate(terms) if int(term.n_excitations)}
    term_warnings = [f"{term.label}: {text}" for term in terms for text in term.take_warnings()]
    finished = time.perf_counter()
    info = {'unknowns': int(len(free)), 'columns': len(labels), 'symmetric': bool(symmetric),
            'border_rank': 0 if border is None else int(border.rank), 'term_warnings': tuple(term_warnings),
            'assembly_seconds': assembled - started, 'factor_seconds': factored - assembled,
            'solve_seconds': finished - factored, 'factor_host_bytes': None if factor is None else factor.host_bytes,
            'reduced': factor is None,
            'reduced_residual': None if reduced is None else float(reduced.last_residual),
            'wave_vector': None if wave_vector is None else tuple(float(value) for value in wave_vector)}
    return DrivenSolve3D(omega=omega, labels=tuple(labels), solutions=solutions, scattering=scattering,
                         source_powers=source_powers, outgoing=outgoing, term_results=term_results, info=info)
