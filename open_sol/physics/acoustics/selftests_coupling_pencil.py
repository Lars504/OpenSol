"""Self-tests of coupled_pencil.CoupledPencil, the structure_coupling's monolithic matrix as a pencil: its matrix, row
scale and solutions against the host matrix that structure_coupling stacks per frequency for back ends without a pencil,
on small synthetic operators in physical units (lossless, stretched and lossy, viscoelastic with a fluid loss block)."""
import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, available_host_direct, random_complex, skip_without_cudss

_SOLID_SIZE, _FLUID_SIZE = 45, 70     # free solid unknowns, fluid system dofs (5 of them held)
_OMEGAS = (0.6e5, 1.0e5)              # rad/s
_RINGS = {'lossless': 1.0, 'stretched': 2.0 * np.pi, 'viscoelastic': 2.0 * np.pi}   # w: planar or 3D, axisymmetric
# diagonal magnitudes of the operators (off-diagonals 0.1 x: diagonally dominant, so the solves lose no digits): of a
# polymer and of water at the interface scale, omega^2 M about 0.1 K at the top frequency
_SOLID_STIFFNESS, _SOLID_MASS = 1e9, 1e-2
_FLUID_STIFFNESS, _FLUID_MASS, _FLUID_DAMPING = 1e-3, 1e-14, 2e-9
_INTERFACE = 3e-4
_MATRIX_TOLERANCE = 1e-13    # of the equilibrated matrix (unit diagonal): a few roundings per entry (eps 2.2e-16)
_SOLVE_TOLERANCE = 1e-9      # double factors about 1e-14, the mixed ones refine the residual to 1e-12
_HOST_DIRECT = ('mumps', 'pardiso', 'mumps_mixed')


def _banded(rng, size, offsets, diagonal, loss=0.0):
    """Symmetric CSR with entries on `offsets` (and their mirror): the diagonal in diagonal x [1, 1.2], the rest within
    0.1 x diagonal; loss: each entry x (1 + 1j loss x [0, 1])."""
    import scipy.sparse

    def values(count, low, high):
        real = diagonal * rng.uniform(low, high, count)
        return real if loss == 0.0 else real * (1.0 + 1j * loss * rng.uniform(0.0, 1.0, count))
    bands, places = [values(size, 1.0, 1.2)], [0]
    for offset in offsets:
        band = values(size - offset, -0.1, 0.1)
        bands += [band, band]
        places += [offset, -offset]
    matrix = scipy.sparse.diags(bands, places, format='csr')
    matrix.sum_duplicates()
    return matrix


def _frequencies(run):
    """structure_coupling._Frequency of the synthetic `run` at every _OMEGAS (shared operators, as in a sweep)."""
    import scipy.sparse
    from ...fem.harmonic import HarmonicPencil
    from .coupled_pencil import CONSTANT, MASS, TERM, SolidPart
    from .structure_coupling import _Frequency
    rng = np.random.default_rng(7)
    lossy = run != 'lossless'
    stretch = 0.3 if run == 'stretched' else 0.0   # complex K and M of a PML layer
    ring = _RINGS[run]
    parts = [SolidPart(CONSTANT, lambda omega: 1.0, _banded(rng, _SOLID_SIZE, (1, 2, 9), _SOLID_STIFFNESS, stretch),
                       None, None),
             SolidPart(MASS, lambda omega: -omega * omega, _banded(rng, _SOLID_SIZE, (1,), _SOLID_MASS, stretch), None,
                       None)]
    if lossy:
        parts.append(SolidPart(CONSTANT, lambda omega: 1j, _banded(rng, _SOLID_SIZE, (1, 2), 0.05 * _SOLID_STIFFNESS),
                               None, None))
    if run == 'viscoelastic':   # two Maxwell-type groups on different patterns
        for relaxation, offsets in ((1e-5, (1, 2)), (3e-6, (9,))):   # s
            parts.append(SolidPart(TERM, lambda omega, tau=relaxation: 1j * omega * tau / (1.0 + 1j * omega * tau),
                                   _banded(rng, _SOLID_SIZE, offsets, 0.2 * _SOLID_STIFFNESS), None, None))
    held = np.zeros(_FLUID_SIZE, dtype=bool)
    held[[0, 17, 18, 40, _FLUID_SIZE - 1]] = True
    edge = np.arange(_FLUID_SIZE - 12, _FLUID_SIZE)   # an impedance wall on the last dofs
    damping = (scipy.sparse.csr_matrix((np.full(edge.size, _FLUID_DAMPING), (edge, edge)), shape=(_FLUID_SIZE,) * 2)
               if lossy else scipy.sparse.csr_matrix((_FLUID_SIZE, _FLUID_SIZE)))
    fluid = HarmonicPencil.of(_banded(rng, _FLUID_SIZE, (1, 8), _FLUID_STIFFNESS, stretch), damping,
                              _banded(rng, _FLUID_SIZE, (1, 8), _FLUID_MASS, stretch), held)
    loss = _banded(rng, _FLUID_SIZE, (1,), 0.1 * _FLUID_STIFFNESS) if run == 'viscoelastic' else None
    interface = scipy.sparse.random(_SOLID_SIZE, fluid.free.size, density=0.04, format='csr', random_state=11)
    interface.data = ring * _INTERFACE * (2.0 * interface.data - 1.0)
    solid_free = np.arange(_SOLID_SIZE)
    frequencies = []
    for omega in _OMEGAS:
        fluid_loss = (None if loss is None else scipy.sparse.csr_matrix(
            ((0.2 + 0.7j * omega / _OMEGAS[-1]) * loss.data, loss.indices, loss.indptr), shape=loss.shape))
        frequencies.append(_Frequency(
            omega=omega, ring=ring, system=None, pencil=fluid, background=None, parts=parts,
            coefficients=[complex(part.coefficient(omega)) for part in parts], solid_free=solid_free, interface=None,
            coupling_free=interface, coupling_rows=None, fluid_loss=fluid_loss, fluid_load=None, load_s=None,
            held_solid=None, held_full=None, fluid_held=None,
            rhs=random_complex(rng, _SOLID_SIZE + fluid.free.size)))
        frequencies[-1].rhs[_SOLID_SIZE:] *= 1e-11   # the scaled fluid rows are about 1e-11 of the solid's stiffness
    return frequencies


def _coupling(runtime, frequencies, pencil_allowed):
    """A StructureCoupling whose _solution runs on these frequencies with the runtime."""
    from types import SimpleNamespace

    from .structure_coupling import StructureCoupling
    coupling = StructureCoupling('synthetic', 'solid', np.zeros(1, dtype=bool), {})
    coupling._pencil_allowed = pencil_allowed
    for frequency in frequencies:
        frequency.system = SimpleNamespace(linear_solver=runtime)
    return coupling


def _check_matrix(_):
    """Matrix and row scale of every run, the refusals of a changed fluid loss block, installed MUMPS / PARDISO."""
    import scipy.sparse
    from ...solvers.sparse_direct import SparseDirectSolver
    from .coupled_pencil import CoupledPencil, equilibration_scale
    checks = SubChecks()
    for run in _RINGS:
        frequencies = _frequencies(run)
        first = frequencies[0]
        coupled = CoupledPencil(first.parts, first.coupling_free, first.pencil, first.ring, fluid_loss=first.fluid_loss)
        coupling = _coupling(SparseDirectSolver(back_end='scipy_splu', backend='cpu'), frequencies, False)
        checks.add(f'{run}_real_terms', any(np.iscomplexobj(term) for term in coupled.terms) == (run != 'lossless'))
        pattern = scipy.sparse.csr_matrix((np.ones(coupled.nnz), coupled.indices, coupled.indptr),
                                          shape=(coupled.n_rows,) * 2)
        checks.add(f'{run}_canonical_pattern', pattern.has_canonical_format)
        for frequency in frequencies:
            expected = coupling._host_matrix(frequency)
            scale = equilibration_scale(expected.diagonal(), run)
            scaling = scipy.sparse.diags(scale)
            difference = scaling @ (coupled.matrix(frequency.omega, frequency.fluid_loss) - expected) @ scaling
            item = f'{run}_{frequency.omega:g}'
            checks.add_bound(f'{item}_matrix', float(abs(difference).max()), _MATRIX_TOLERANCE)
            extra = coupled.extra_values(frequency.omega, frequency.fluid_loss)
            measured = coupled.row_scale(coupled.coefficients(frequency.omega), extra)
            checks.add_bound(f'{item}_row_scale', float(np.max(np.abs(measured / scale - 1.0))), _MATRIX_TOLERANCE)
        if first.fluid_loss is not None:
            changed = (first.fluid_loss + scipy.sparse.identity(_FLUID_SIZE, format='csr').tocsr()[::-1]).tocsr()
            changed.sum_duplicates()
            checks.add_raises(f'{run}_changed_loss_pattern', lambda: coupled.extra_values(first.omega, changed),
                              RuntimeError)
            checks.add_raises(f'{run}_missing_loss', lambda: coupled.extra_values(first.omega), RuntimeError)
    _compare_solutions(checks, available_host_direct(_HOST_DIRECT), 'cpu')
    return checks.result(host_direct=list(available_host_direct(_HOST_DIRECT)))


def _compare_solutions(checks, back_ends, backend):
    """Every run solved over _OMEGAS on one coupled pencil per back end against host SuperLU of the stacked matrix."""
    from ...solvers.sparse_direct import SparseDirectSolver
    for run in _RINGS:
        frequencies = _frequencies(run)
        reference = _coupling(SparseDirectSolver(back_end='scipy_splu', backend='cpu'), frequencies, True)
        expected = [reference._solution(frequency) for frequency in frequencies]
        checks.add(f'{run}_superlu_takes_the_host_matrix', reference.n_pencil_solves == 0)
        for back_end in back_ends:
            coupling = _coupling(SparseDirectSolver(back_end=back_end, backend=backend), frequencies, True)
            for frequency, exact in zip(frequencies, expected):
                solution = coupling._solution(frequency)
                for side, rows in (('solid', slice(None, _SOLID_SIZE)), ('fluid', slice(_SOLID_SIZE, None))):
                    error = np.max(np.abs(solution[rows] - exact[rows])) / np.max(np.abs(exact[rows]))
                    checks.add_bound(f'{run}_{back_end}_{frequency.omega:g}_{side}', float(error), _SOLVE_TOLERANCE)
            checks.add(f'{run}_{back_end}_one_pencil',
                       (coupling.n_pencil_builds, coupling.n_pencil_solves) == (1, len(frequencies)))
            symmetric = coupling._coupled is not None and coupling._coupled[1].pencil.symmetric
            checks.add(f'{run}_{back_end}_symmetric', symmetric)
            coupling.release()


def _check_cudss(_):
    """The solutions of every run on both cuDSS back ends."""
    skipped = skip_without_cudss()
    if skipped is not None:
        return skipped
    checks = SubChecks()
    _compare_solutions(checks, ('cudss', 'cudss_mixed'), 'gpu')
    return checks.result()


_OPERATORS_TEXT = (
    f'Synthetic banded operators in physical units ({_SOLID_SIZE} free solid unknowns, {_FLUID_SIZE} fluid dofs with 5 '
    'held, a random interface block) at omega = '
    f'{", ".join(f"{omega:g}" for omega in _OMEGAS)} rad/s: lossless (w = 1, real terms), stretched (w = 2 pi, '
    'complex K and M, solid loss, impedance damping) and viscoelastic (w = 2 pi, solid loss, damping, two '
    'frequency-dependent solid terms and a fluid loss block)')

COUPLING_PENCIL_SELFTEST_CASES = (
    SelfTestCase(
        name='pressure_acoustics_coupled_pencil',
        label='Pressure acoustics: the structure coupling pencil vs the matrix stacked per frequency',
        description=(f'{_OPERATORS_TEXT}. coupled_pencil.CoupledPencil.matrix and row_scale against '
                     "structure_coupling's host matrix (sum of the solid parts, HarmonicPencil.reduced, bmat) and its "
                     f'|diag|^-1/2: max |R (A - B) R| and max |R_A / R_B - 1| within {_MATRIX_TOLERANCE:g} (round-off '
                     'of the equilibrated entries); real terms exactly when lossless; a changed or missing fluid loss '
                     f'block raises. On the installed back ends of {", ".join(_HOST_DIRECT)}: both frequencies on one '
                     'HostPencil (symmetric) against host SuperLU, per side max |x - x_SuperLU| / max |x_SuperLU| '
                     f'within {_SOLVE_TOLERANCE:g}. error = number of failed sub-checks, tolerance 0.'),
        specs=dict, check=_check_matrix, backends=('cpu',)),
    SelfTestCase(
        name='pressure_acoustics_coupled_pencil_cudss',
        label='Pressure acoustics: the structure coupling pencil on cuDSS vs host SuperLU',
        description=(f'{_OPERATORS_TEXT}. structure_coupling solves both frequencies on one device pencil (one build, '
                     'symmetric, the second frequency a refactorisation) with cudss and cudss_mixed; per side max |x - '
                     f'x_SuperLU| / max |x_SuperLU| of the host matrix route within {_SOLVE_TOLERANCE:g} (the mixed '
                     'factor refined to a 1e-12 residual). Passes as skipped without nvmath-python. error = number of '
                     'failed sub-checks, tolerance 0.'),
        specs=dict, check=_check_cudss, backends=('gpu',)),
)
