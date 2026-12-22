"""Boundary-term contract of the 3D elastic frequency response (solid_mechanics_3d on tetrahedra): ElasticBoundaryTerm3D
(waveguide ports: excitation loads and incident / outgoing wave amplitudes on the full vector numbering),
ElasticTermInputs (what a term reads from the solid at each frequency), ScatteringRecord3D (the S matrix of one
frequency) and scattering_record (S = B A^-1 of the excitation columns). Host numpy."""
# Driven system (exp(+j omega t), unconjugated Galerkin), written on the FULL vector numbering 3 x full dof + component
# (system_fem3d.ElasticFEMSystem3D.full: every node / edge of the mesh, before the HarmonicSystem's free-dof
# restriction): (K + j L - omega^2 M + sum_k c_k(omega) X_k) u = f_0 (column 0: the ordinary loads) and one more column
# per excitation of every term, f_e = term.load(omega, e). Held / inactive rows of a load are dropped by the solve (a
# term checks that its rows are free). Terms add no matrix yet: matrix(omega) must return None (the solver raises
# otherwise; a future impedance term would join the pencil as a per-frequency summed term).
# Call order per frequency (solver_fem3d.solve_frequency_response, after column 0 is solved on the frequency's one
# factor): prepare(inputs, omega) of every term, matrix(omega) (None), load(omega, e) of every excitation stacked into
# one right-hand-side block, one multi-column solve on that same factor (HarmonicSystem.solve_block), then
# wave_amplitudes(omega, u_j, excitation) of every term for every excitation column j, finally result(omega) and
# take_warnings(). Loads / amplitudes are stateless between columns.
# Channels: a term reports n_channels wave channels (a port: its n_modes propagating modes), labelled
# '<label>:<mode>' (1-based); its excitations are a subset of them (excited_channels, one excitation per entry, 0-based
# channel indices). wave_amplitudes returns (a, b) per channel at the term's reference plane: a the incident amplitude
# (wave travelling into the model), b the outgoing one, power waves (|a|^2, |b|^2 the time-averaged powers [W] of
# lossless propagating modes; a mode of unit amplitude carries 1 W). With every channel's (a, b) of every excitation
# column, A (n_channels, n_excitations) and B alike: S = B A_e^-1 with A_e the rows of A at the excited channels, so
# S[i, j] = b_i of a solve with a_j = 1 at excited channel j and 0 at every other excited channel (the PML's residual
# reflection behind each port is removed, not assumed 0). Incident amplitudes of non-excited channels are not
# controlled: their size relative to the excited ones is the leakage (a warning above LEAKAGE_WARNING: an excite-off
# port's S column is then missing, so its incoming waves bias S). Reciprocal media give S = S^T on the excited block
# (every channel excited), lossless ones a unitary S (up to the discretisation and PML reflection).
# Registration: a feature apply attaches its term with solver.add_boundary_term(term) (solver_fem3d; labels unique per
# physics, frequency_response study only, displacement formulation, piezoelectric off, no reduced sweep).
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from ...core.model_check import STRICT

# cond(A_e) above which the excitation columns are refused (a channel the loads do not launch: S undefined)
MAX_EXCITATION_CONDITION = 1e8
SINGULAR_CONDITION = 1e15       # no correct digit left: refused at every model_check level
# largest |incident amplitude| of a non-excited channel per unit excited incident amplitude without a warning
LEAKAGE_WARNING = 1e-2


@dataclass(frozen=True, eq=False)
class ElasticTermInputs:
    """What a boundary term reads from the solid at prepare (solver_fem3d._boundary_term_inputs, read-only arrays of the
    last assembly): mesh (fem.mesh3d.TetrahedronMesh), dofs (the full Lagrange DofMap3D), solid / window (bool per
    element), stiffness (n_elements, 6, 6) Voigt C [Pa] float64, loss_factor (n_elements,) eta (0 off the solid),
    density (n_elements,) rho [kg/m^3] (0 off the solid), frequency_dependent (bool per element: viscoelastic members
    whose moduli depend on omega; None when there are none), free (3 n_dofs,) bool free vector rows, pml
    (pml3d.ElasticPMLShell3D or None), key (identity tuple of the assembly: a term caches geometry while it holds),
    model_check (core.model_check.ModelCheck of the build)."""
    mesh: object
    dofs: object
    solid: np.ndarray
    window: np.ndarray
    stiffness: np.ndarray
    loss_factor: np.ndarray
    density: np.ndarray
    frequency_dependent: object
    free: np.ndarray
    pml: object
    key: tuple
    model_check: object = STRICT


class ElasticBoundaryTerm3D(ABC):
    """One boundary term of the 3D elastic frequency response (module header): `label` is the feature label (unique
    per physics)."""

    label: str = ''

    @abstractmethod
    def prepare(self, inputs, omega) -> None:
        """Solve port modes / build caches for omega [rad/s] from an ElasticTermInputs; called once per frequency before
        matrix, load, wave_amplitudes and result."""

    def matrix(self, omega):
        """None (no matrix term; the only kind built)."""
        return None

    @property
    @abstractmethod
    def n_channels(self) -> int:
        """Wave channels of the term (a port: its modes)."""

    @abstractmethod
    def channel_labels(self) -> tuple:
        """(n_channels,) labels '<label>:<mode>' (1-based modes)."""

    @abstractmethod
    def excited_channels(self) -> tuple:
        """0-based channel indices, one per excitation (empty: the term is passive in the S matrix)."""

    @property
    def n_excitations(self) -> int:
        return len(self.excited_channels())

    def excitation_labels(self) -> tuple:
        """Labels of the excitation columns (the excited channels' labels)."""
        labels = self.channel_labels()
        return tuple(labels[channel] for channel in self.excited_channels())

    @abstractmethod
    def load(self, omega, excitation: int) -> np.ndarray:
        """(3 n_dofs,) complex128 load on the full vector numbering launching unit incident amplitude (a = 1, 1 W) of
        the excitation's channel and 0 of every other channel of the term (as far as the computed modes resolve)."""

    @abstractmethod
    def wave_amplitudes(self, omega, u, excitation) -> tuple:
        """(a, b): complex (n_channels,) incident / outgoing amplitudes at the reference plane of the full-numbering
        solution u ((3 n_dofs,) complex128); excitation: this term's excitation driven in u, or None."""

    def result(self, omega) -> dict:
        """Extras of the frequency for the result (a port: its mode table rows)."""
        return {}

    def reset(self) -> None:
        """Forget per-sweep state (mode tracking) before a new frequency_response run."""

    def take_warnings(self) -> list:
        """Warning texts raised since the last call, then forgotten ([] default); drained after every frequency."""
        return []


@dataclass(frozen=True, eq=False)
class ScatteringRecord3D:
    """S of one frequency [Hz]: channel_labels (n,) of every channel of every term (term order: the S rows),
    excitation_labels (m,) (the S columns), s (n, m) complex128 with s[i, j] = b_i under a_j = 1 (power waves),
    leakage the largest non-excited incident amplitude per unit excited one (0 when every channel is excited),
    term_results {label: term.result(omega)} and warnings (texts of this frequency)."""
    frequency: float
    channel_labels: tuple
    excitation_labels: tuple
    s: object
    leakage: float
    term_results: dict
    warnings: tuple

    def __post_init__(self):
        if self.s is not None and self.s.shape != (len(self.channel_labels), len(self.excitation_labels)):
            raise ValueError(f'ScatteringRecord3D: s {self.s.shape} does not match {len(self.channel_labels)} '
                             f'channels x {len(self.excitation_labels)} excitations')


def _amplitudes(term, omega, solution, excitation) -> tuple:
    """(a, b) of a term, checked: finite complex (n_channels,) each."""
    pair = term.wave_amplitudes(omega, solution, excitation)
    if not (isinstance(pair, tuple) and len(pair) == 2):
        raise ValueError(f"boundary term '{term.label}': wave_amplitudes must return (a, b)")
    count = int(term.n_channels)
    values = []
    for name, value in zip(('a', 'b'), pair):
        value = np.asarray(value, dtype=np.complex128).reshape(-1)
        if value.shape != (count,) or not np.all(np.isfinite(value)):
            raise ValueError(f"boundary term '{term.label}': wave_amplitudes {name} must be finite ({count},), got "
                             f'shape {value.shape}')
        values.append(value)
    return values[0], values[1]


def scattering_record(terms, omega, solutions, owners, warnings=(), model_check=STRICT) -> ScatteringRecord3D:
    """ScatteringRecord3D at omega [rad/s] of the excitation solutions (3 n_dofs, m) complex (column j driven by
    owners[j] = (term index, excitation)): A, B of every channel per column, S = B A_e^-1 (module header);
    ValueError when A_e is singular (SINGULAR_CONDITION), model_check.refuse when it is worse conditioned than
    MAX_EXCITATION_CONDITION. term results and warnings
    collected after the amplitudes (warnings: texts of the caller to add)."""
    labels = tuple(label for term in terms for label in term.channel_labels())
    offsets = np.cumsum([0] + [int(term.n_channels) for term in terms])
    if offsets[-1] != len(labels):
        raise ValueError('boundary terms: channel_labels and n_channels disagree')
    excitation_labels, rows = [], []
    for index, excitation in owners:
        term = terms[index]
        channel = int(term.excited_channels()[excitation])
        excitation_labels.append(term.channel_labels()[channel])
        rows.append(int(offsets[index]) + channel)
    s, leakage = None, 0.0
    if owners:
        incident = np.empty((len(labels), len(owners)), dtype=np.complex128)
        outgoing = np.empty_like(incident)
        for column, (driven, driven_excitation) in enumerate(owners):
            for index, term in enumerate(terms):
                a, b = _amplitudes(term, omega, solutions[:, column], driven_excitation if index == driven else None)
                incident[offsets[index]:offsets[index + 1], column] = a
                outgoing[offsets[index]:offsets[index + 1], column] = b
        rows = np.asarray(rows, dtype=np.int64)
        if np.unique(rows).size != rows.size:
            raise ValueError('boundary terms: two excitations drive the same channel')
        excited = incident[rows]                                                   # A_e (m, m)
        condition = np.linalg.cond(excited)
        if not (np.isfinite(condition) and condition <= MAX_EXCITATION_CONDITION):
            text = (f'the incident amplitudes of the excitation columns at {omega / (2.0 * np.pi):.6g} Hz are singular '
                    f'(cond {condition:.3g} > {MAX_EXCITATION_CONDITION:g}): a port load does not launch its mode (a '
                    'mode the cross-section mesh cannot carry, or a port plane on held dofs)')
            if not (np.isfinite(condition) and condition <= SINGULAR_CONDITION):
                raise ValueError(text)
            model_check.refuse(text, 'S = B A^-1 loses about as many digits as the condition number has, most in the '
                                     'columns of the mode that is not launched (reported at the first frequency)',
                               key='scattering condition')
        s = np.linalg.solve(excited.T, outgoing.T).T                              # B A_e^-1
        others = np.setdiff1d(np.arange(len(labels)), rows)
        if others.size:
            leakage = float(np.max(np.abs(np.linalg.solve(excited.T, incident[others].T))))
    term_results = {term.label: dict(term.result(omega)) for term in terms}
    texts = list(warnings) + [f'{term.label}: {text}' for term in terms for text in term.take_warnings()]
    if leakage > LEAKAGE_WARNING:
        texts.append(f'{omega / (2.0 * np.pi):.6g} Hz: non-excited channels see incident amplitudes up to '
                     f'{leakage:.3g} per unit excited one (excite off on a port that receives waves reflected back to '
                     'it, or a weak PML behind it): their S columns are not removed from S')
    return ScatteringRecord3D(frequency=omega / (2.0 * np.pi), channel_labels=labels,
                              excitation_labels=tuple(excitation_labels), s=s, leakage=leakage,
                              term_results=term_results, warnings=tuple(texts))
