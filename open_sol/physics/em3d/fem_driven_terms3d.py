"""Boundary-term contract of the driven 3D Nedelec FEM solve (em_fdfd_3d on tetrahedra, frequency_domain):
DrivenBoundaryTerm3D (ports, surface impedances: matrix, loads, outgoing wave amplitudes, claimed dofs),
DrivenMonitor3D (outputs recorded from each frequency's column solutions: far fields) and ScatteringResult3D (the S
matrix of one frequency)."""
# Driven system (exp(+j omega t), unconjugated Galerkin), written on the FULL Nedelec dof numbering of
# fem.dofs3d.nedelec_dofs_3d (fem.dofs), before the core's restriction to free dofs / Bloch prolongation:
#     (K - k0^2 M + sum_b B_b(omega)) e = sum_b f_b(omega, excitation) + f_sources
# K = int curl W . nu' curl W, M = int W . eps' W as fem3d assembles them (PML stretches included), k0 = omega / C0,
# e = Nedelec coefficients of E [V/m]. A term's B_b / f_b are surface (or lumped) integrals of the test functions W;
# the core (fem3d.FEMPhysics3D.solve_driven) restricts them: rows / columns of pinned dofs (PEC, pec / antisymmetric
# faces, outer side of a PML shell) are dropped, on Bloch meshes B -> P^H B P and f -> P^H f. A term never pins dofs
# and never sees the free numbering.
# Call order per frequency: prepare(fem, omega) once, then matrix(omega), load(omega, j) for every excitation j, and
# after the one factorisation and the multi-column solve wave_amplitudes(omega, e, excitation) once per solved
# column, finally result(omega). All loads of a frequency are stacked into one right-hand-side block (one factor,
# one solve), so load / wave_amplitudes must be stateless between columns.
# Power waves: a load drives the excitation's incident amplitude a = 1 (|a|^2 = 1 W incident power); b is the outgoing
# amplitude with |b|^2 = outgoing power [W] of that excitation. S[i, j] = b_i of the solve driven by a_j = 1 (all
# other incident amplitudes 0), the S of port / lumped-port / Touchstone convention (power-wave, reciprocal media:
# S = S^T). Excitation labels: `excitation_labels` (one excitation: the term label; several: 'label:1', 'label:2'...).
# Materials of the frequency for a term's prepare: fem.element_materials(omega) ((m, 3) complex eps_r, (m,) complex
# 1 / mu_r, (m,) bool pec per element of fem.mesh), the mesh / dofs / BoundaryConfig3D as fem.mesh / fem.dofs /
# fem.boundary_config, the PML shell fem.shell_at(omega) (PMLShell3D: stretches at points).
# Registration: a feature apply of another module attaches its term to the em_fdfd_3d tetrahedral solver with
# `physics.add_boundary_term(term)` (fem_solver3d.FEMResonancePhysics3D; scripts: FEMPhysics3D.add_boundary_term);
# labels are unique per physics (checked there and at finalize). em3d sub file "Driven solve".
# Claimed dofs: a term may return dofs from claimed_dofs(fem) that PEC elements touch but that must stay free (an
# interior port plane backed by a PEC block): fem3d removes them from the PEC-element pinning only (pec / antisymmetric
# faces and the PML outer side still pin them). Monitors: `physics.add_driven_monitor(monitor)`; record(fem, solve)
# runs after every driven solve, the only time the column solutions of that frequency exist.
# Low-rank terms: low_rank(omega) may return (U, D) with B = U D U^T (U (n_dofs, r) full numbering, sparse or dense, D
# (r,) diagonal or (r, r) symmetric, invertible); then matrix(omega) is not called and the core factors the bordered
# system [[A, U], [U^T, -D^-1]] (one factor, symmetric when A is; robust where A alone is singular, e.g. the closed
# PMC cavity behind a port at its resonances, which Woodbury on A's factor is not). A port's dense rank-n_modes block
# so never enters the sparse pattern. The reduced sweep applies U D U^T as an operator (fem_driven3d header). A term
# whose B is not complex symmetric returns (U, D, V) with B = U D V^T (V (n_dofs, r) like U; periodic ports: V =
# conj(U)) and sets symmetric False; on Bloch meshes the border is P^H U and V^T P.
# Bloch wave vector per frequency: bloch_k(fem, omega) may return (kx, ky, kz) [rad/m] the term needs at omega (a
# periodic port at an incidence angle); FEMPhysics3D.solve_driven sets it (set_bloch_k: components of non-periodic axes
# ignored) before the assembly, and terms read the current one as fem.bloch_k. Terms asking for different ones raise.
# Warnings: take_warnings() of terms and monitors (texts raised since the last call, default none) are drained after
# every frequency and logged by the study as runtime warnings of that frequency.
# Losses: element_losses(fem, solutions, omega) books the power a passive term dissipates (surface impedance) on mesh
# elements for the absorbed power (fem_absorption3d: q_abs, the heat source, region totals); a port's power leaves the
# model and is booked nowhere (default None). The em_power_balance record counts a booking term by its booked loss and
# every other term by Im(e^H B e) / (2 omega mu0) of its matrix (fem_driven3d DrivenSolve3D.sources_balance).
# Generated harmonics (fem_nonlinear3d): harmonic_twin() gives the term the solve at n omega uses beside the pump's
# (self for terms whose state is only the prepared omega; a new instance for terms tracking state across frequencies,
# as wave ports' modes); default ValueError. Beam envelope (fem_envelope3d header): monitors read the envelope
# coefficients; only those declaring envelope_safe (a phase-free output) run under it.
# Refusals of terms, monitors and solves that could still be computed go through fem.model_check (core.model_check).
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ..em.wavelength_rerun import PerSolveRecords

SMALL_LOSS = 1e-3   # |Im| / Re of a port / exterior medium up to which its loss only warns (the real parts are used)


def surface_medium(eps, inverse_mu, areas, rtol) -> tuple:
    """(eps_r, mu_r, problem) of the medium behind surface faces (complex eps (k, 3), 1 / mu (k,) of the owner
    elements, areas (k,)): the one covering the largest area, the mean of an anisotropic eps; problem = '' when every
    face has it within rtol and it is isotropic, else a text saying what differs."""
    eps = np.asarray(eps, dtype=np.complex128).reshape(-1, 3)
    table = np.column_stack([eps, np.asarray(inverse_mu, dtype=np.complex128)])
    areas = np.asarray(areas, dtype=np.float64)

    def matches(row):
        return np.all(np.abs(table - row) <= rtol * np.abs(row), axis=1)
    row = table[0]
    if not matches(row).all():
        rows, group = np.unique(table, axis=0, return_inverse=True)
        row = rows[int(np.argmax(np.bincount(np.ravel(group), weights=areas)))]
    share = float(np.sum(areas[matches(row)]) / np.sum(areas))
    value = complex(np.mean(row[:3]))
    anisotropic = float(np.max(np.abs(row[:3] - value))) > rtol * abs(value)
    if not anisotropic:
        value = complex(row[0])
    problems = [f'the materials differ, eps_r {value:.6g} covers {share:.0%} of the area'] if share < 1.0 else []
    if anisotropic:
        problems.append(f'eps_r is anisotropic ({", ".join(f"{part:.6g}" for part in row[:3])})')
    return value, complex(1.0 / row[3]), '; '.join(problems)


class DrivenBoundaryTerm3D(PerSolveRecords, ABC):
    """One boundary term of the driven Nedelec solve (module header): a port (n_excitations > 0: modes or one lumped
    excitation) or a passive term (n_excitations 0: surface impedance). `label` is the feature label (unique per
    physics); `symmetric` False only when B^T != B (the core then factors with a general LU). Records per omega are
    named in `record_names` (PerSolveRecords: dropped before a rerun of a kept build)."""

    label: str = ''
    symmetric: bool = True   # B_b^T == B_b (unconjugated Galerkin: ports, lumped ports and impedances are)

    @abstractmethod
    def prepare(self, fem, omega) -> None:
        """Solve port modes / build caches for omega [rad/s]; fem = fem3d.FEMPhysics3D. Called once per frequency
        before matrix, load, wave_amplitudes and result."""

    @abstractmethod
    def matrix(self, omega):
        """scipy.sparse CSR complex128 (fem.dofs.n_dofs, fem.dofs.n_dofs) B_b, or None (no matrix term)."""

    @property
    @abstractmethod
    def n_excitations(self) -> int:
        """0 for a passive term (surface impedance); the number of modes for a wave port; 1 for a lumped port."""

    @abstractmethod
    def load(self, omega, excitation: int) -> np.ndarray:
        """(n_dofs,) complex128 f_b for unit incident power (1 W, a = 1) of `excitation` (0..n_excitations-1)."""

    @abstractmethod
    def wave_amplitudes(self, omega, e, excitation) -> np.ndarray:
        """(n_excitations,) complex outgoing amplitudes b of the full-numbering solution e ((n_dofs,) complex128),
        |b|^2 = power [W]. excitation: index of this term's excitation driven in e (incident a = 1 there, 0 for the
        others: subtract it), or None when another term or a volume source drives e (all a = 0)."""

    def result(self, omega) -> dict:
        """Optional extras for the study result (n_eff, impedance, ...): {name: float / complex / array}."""
        return {}

    def low_rank(self, omega):
        """None (default: matrix() gives B), or (U, D) with B = U D U^T (module header "Low-rank terms"): U (n_dofs, r)
        scipy sparse or ndarray on the full numbering, D (r,) diagonal or (r, r) symmetric, invertible; or (U, D, V)
        with B = U D V^T (symmetric False)."""
        return None

    def bloch_k(self, fem, omega):
        """None (default), or the (kx, ky, kz) Bloch wave vector [rad/m] this term needs at omega (module header);
        called before prepare."""
        return None

    def take_warnings(self) -> list:
        """Warning texts raised since the last call (mode tracking, degenerate modes, ...), then forgotten; [] default.
        The core drains it after every frequency (study log, one entry per frequency)."""
        return []

    def element_losses(self, fem, solutions, omega):
        """None (default: the term dissipates nothing inside the model, e.g. a port's power leaves it), or (elements
        (k,) int, float64 (k, n_c) [W]) the time-average power the term dissipates per column of the full-numbering
        solutions (n_dofs, n_c), booked on mesh elements (an element may repeat): absorbed power that heats
        (fem_absorption3d header; surface impedances)."""
        return None

    def claimed_dofs(self, fem):
        """None, or int64 full-numbering dofs PEC elements touch that must stay free (module header); called at every
        assembly (before prepare), so it may read fem.pec_elements() but nothing frequency dependent."""
        return None

    def harmonic_twin(self):
        """The term of a generated-harmonic solve (module header "Generated harmonics"); ValueError by default."""
        raise ValueError(f"boundary term '{self.label}' ({type(self).__name__}) has no generated-harmonic twin: "
                         'harmonic generation is not supported with it')

    def excitation_labels(self) -> tuple:
        """Column labels of the S matrix: the label alone for one excitation, 'label:1'.. for several."""
        count = int(self.n_excitations)
        if count == 1:
            return (self.label,)
        return tuple(f'{self.label}:{index + 1}' for index in range(count))


class DrivenMonitor3D(PerSolveRecords, ABC):
    """A read-only output of the driven solve (module header): `label` (the feature label), record(fem, solve) with
    the frequency's fem_driven3d.DrivenSolve3D (column solutions, S, source powers) right after the solve, and
    `record_names` of the records it keeps per omega (PerSolveRecords: dropped before a rerun of a kept build)."""

    label: str = ''
    envelope_safe: bool = False   # record() reads only phase-free quantities of the columns (module header)

    @abstractmethod
    def record(self, fem, solve) -> None:
        """Keep what the monitor reports from this frequency's solve (the solutions are dropped afterwards)."""

    def take_warnings(self) -> list:
        """Warning texts raised since the last call, then forgotten; [] default (drained after every record)."""
        return []


@dataclass(frozen=True, eq=False)
class ScatteringResult3D:
    """S matrix of one frequency: frequency [Hz], labels (n,) of the excitation columns (term order of the physics,
    `DrivenBoundaryTerm3D.excitation_labels`), s (n, n) complex128 with s[i, j] = b_i under a_j = 1 (power waves),
    impedances (n,) complex reference / characteristic impedance [ohm] per column when every term reports one
    (Touchstone renormalisation), else None."""
    frequency: float
    labels: tuple
    s: np.ndarray
    impedances: object = None

    def __post_init__(self):
        n = len(self.labels)
        if self.s.shape != (n, n):
            raise ValueError(f'ScatteringResult3D: s {self.s.shape} does not match {n} labels')
        if self.impedances is not None and len(self.impedances) != n:
            raise ValueError(f'ScatteringResult3D: {len(self.impedances)} impedances for {n} labels')


def reference_impedances(terms, term_results):
    """(n,) complex128 reference impedances [ohm] of the S columns (excitation terms in order) from each term's
    result(omega)['impedance'] ((n_excitations,) values: a wave port's power-voltage / power-current impedance, a lumped
    port's Z0), None when an excitation term reports none or a non-finite one (ScatteringResult3D.impedances)."""
    values = []
    for term in terms:
        count = int(term.n_excitations)
        if count == 0:
            continue
        impedance = term_results.get(term.label, {}).get('impedance')
        if impedance is None:
            return None
        impedance = np.asarray(impedance, dtype=np.complex128).reshape(-1)
        if impedance.shape != (count,) or not np.all(np.isfinite(impedance)):
            return None
        values.append(impedance)
    return np.concatenate(values) if values else None


def scattering_arrays(results) -> tuple:
    """(frequencies (f,) float64 [Hz], s (f, n, n) complex128, labels) of a frequency-ordered sequence of
    ScatteringResult3D; ValueError when the labels differ between frequencies."""
    results = list(results)
    if not results:
        raise ValueError('scattering_arrays: no ScatteringResult3D')
    labels = results[0].labels
    for result in results[1:]:
        if result.labels != labels:
            raise ValueError(f'scattering_arrays: labels {result.labels} differ from {labels}')
    return (np.array([result.frequency for result in results], dtype=np.float64),
            np.stack([np.asarray(result.s, dtype=np.complex128) for result in results]), labels)
