"""Linear buckling (the linear_buckling study, model.study_buckling): the critical load factors lambda of
(K + lambda K_sigma) phi = 0 about the static state of every load (K_sigma its geometric stiffness, linear in the
load), smallest positive first, and their mode shapes; host numpy / scipy on the 'eigen' runtime
(ArpackShiftInvertSolver.eigsh_buckling). Loads that stay constant: (K + K_sigma(constant) + lambda K_sigma(scaled)) phi
= 0 (buckling_loads.py)."""
# Both matrices are restricted to the free dofs (supports homogeneous: a prescribed displacement scales with lambda as
# a load does, its K_sigma part is in K_sigma). -K_sigma phi = mu K phi with K SPD is a symmetric-definite pencil in the
# K inner product, so ARPACK regular mode 2 (OP = K^-1 (-K_sigma)) converges to the largest algebraic mu = 1 / lambda,
# i.e. the smallest positive load factors, without a guessed shift. mu <= MU_FLOOR x max |mu| are no buckling loads
# under this load sign (tension or the load reversed: their lambda < 0 or infinite) and are dropped. Every load,
# prescribed displacement, initial stress and thermal strain scales with lambda together (the standard linear buckling
# pencil) but those marked constant, whose K_sigma joins K.
import math
from dataclasses import dataclass

import numpy as np

from .buckling_loads import SCALED_TEXT, split_pencil, unstable_text

# relative floor of mu = 1 / lambda below which a pair is no positive buckling load (round-off of an all-tension state)
MU_FLOOR = 1e-10
BUCKLING_TABLE_COLUMNS = ('mode', 'load_factor')
BUCKLING_TABLE_UNITS = ('', '1')


@dataclass(frozen=True, eq=False)
class BucklingMode:
    """One buckling mode: the critical load factor (applied loads x load_factor buckle; scaled_only: the scaled loads
    x load_factor on top of the constant ones) and the host float64 mode shape over every dof (0 on held ones), scaled
    to a peak node |u| of 1 m, its largest component there positive."""
    load_factor: float
    displacement: np.ndarray
    scaled_only: bool = False

    def text(self) -> str:
        """'load factor = 12.34' (the snapshot label after 'buckling mode k: ')."""
        return f'load factor = {self.load_factor:.6g}' + (f' ({SCALED_TEXT})' if self.scaled_only else '')


@dataclass(frozen=True, eq=False)
class BucklingSolve:
    """Buckling modes of one solve (smallest positive load factor first) and the solve info (counts, timings,
    warnings; constant_loads True: the load factor multiplies the scaled loads only)."""
    modes: list
    info: dict

    def summary(self) -> str:
        """The result, for the study log: modes found, the lowest load factor."""
        info = self.info
        lowest = f', lowest {self.modes[0].text()}' if info.get('constant_loads') and self.modes else (
            f', lowest load factor {self.modes[0].load_factor:.6g}' if self.modes else '')
        return (f"{len(self.modes)} of {info['n_requested']} buckling modes{lowest}")

    def solver_summary(self) -> str:
        """How it was solved: dofs, factor and Lanczos counts."""
        info = self.info
        return (f"{info['n_free']:,} free dofs (K factor {info['factor_seconds']:.3g} s, "
                f"{info['operator_applications']} K^-1 K_sigma products in "
                f"{info['eigen_seconds']:.3g} s, {info['eigenvalues_converged']} of {info['eigenvalues_requested']} "
                f"eigenvalues, {info['negative']} negative / zero mu dropped)")


def _checked_count(value) -> int:
    if isinstance(value, bool) or int(value) != value or value < 1:
        raise ValueError(f'n_modes must be an integer >= 1, got {value!r}')
    return int(value)


def peak_normalised(vector, components_per_node) -> np.ndarray:
    """vector / s with s the peak node |u|, signed so that the largest component there is positive (ValueError for a
    zero vector)."""
    nodes = vector.reshape(-1, components_per_node)
    magnitude = np.sum(nodes ** 2, axis=1)
    peak_node = int(np.argmax(magnitude))
    if not magnitude[peak_node] > 0.0:
        raise ValueError('buckling mode: a zero eigenvector')
    peak_value = nodes[peak_node, int(np.argmax(np.abs(nodes[peak_node])))]
    return vector / (math.sqrt(float(magnitude[peak_node])) * math.copysign(1.0, peak_value))


def solve_buckling(stiffness, geometric, free, components_per_node, n_modes, eigen_solver, constant=None, label=''):
    """BucklingSolve of up to n_modes smallest positive load factors of host scipy CSR K (SPD on the free dofs) and
    K_sigma over every dof (dof = components_per_node node + component), restricted to the host bool mask `free`; the
    K factor is released before returning. constant: K_sigma of the loads that stay constant (geometric: of every load),
    then the factors multiply the others and K + constant must be positive definite (ValueError). Warnings: ARPACK
    unconverged, fewer positive load factors than asked (a state mostly in tension: the load does not buckle the
    structure, or its reverse does)."""
    import time

    from ...fem.fixed_pattern import free_restriction
    n_modes = _checked_count(n_modes)
    free = np.asarray(free, dtype=bool).reshape(-1)
    n_free = int(free.sum())
    if n_free < 2:
        raise ValueError(f'linear buckling: {n_free} free dof(s), nothing can buckle')
    started = time.perf_counter()
    if constant is not None:
        stiffness, geometric = split_pencil(label, stiffness, geometric, constant)
    stiffness_free = free_restriction(stiffness, free)
    geometric_free = free_restriction(geometric, free)
    if not np.any(geometric_free.data):
        raise ValueError('linear buckling: the static state has no stress (K_sigma = 0): apply a load, a prescribed '
                         'displacement, an initial stress or a thermal strain')
    n_wanted = min(n_modes, n_free - 1)
    unstable = '' if constant is None else unstable_text(label)
    before = (eigen_solver.total_factor_seconds, eigen_solver.total_eigen_seconds)
    mu, vectors, applications, converged, factor = eigen_solver.eigsh_buckling(stiffness_free, geometric_free,
                                                                                n_wanted, unstable=unstable)
    getattr(factor, 'release', lambda: None)()
    warnings = []
    if not converged:
        warnings.append(f'ARPACK did not converge: {len(mu)} of {n_wanted} eigenvalues returned')
    scale = float(np.max(np.abs(mu))) if len(mu) else 0.0
    positive = np.flatnonzero(mu > MU_FLOOR * scale)
    order = positive[np.argsort(-mu[positive])]   # largest mu = smallest load factor first
    modes = []
    for index in order:
        full = np.zeros(free.size, dtype=np.float64)
        full[free] = vectors[:, index]
        modes.append(BucklingMode(load_factor=float(1.0 / mu[index]),
                                  displacement=peak_normalised(full, components_per_node),
                                  scaled_only=constant is not None))
    if len(modes) < n_modes:
        warnings.append(f'{len(modes)} of {n_modes} positive buckling load factors found: the static state is mostly '
                        'in tension (the reversed load may buckle; negative load factors are not reported) or the '
                        'model has fewer free dofs')
    info = {'n_requested': n_modes, 'n_free': n_free, 'eigenvalues_requested': n_wanted,
            'eigenvalues_converged': int(len(mu)), 'negative': int(len(mu) - len(positive)),
            'operator_applications': int(applications),
            'factor_seconds': eigen_solver.total_factor_seconds - before[0],
            'eigen_seconds': eigen_solver.total_eigen_seconds - before[1],
            'wall_seconds': time.perf_counter() - started, 'warnings': warnings,
            **({} if constant is None else {'constant_loads': True})}
    return BucklingSolve(modes, info)


class BucklingTable:
    """Marker object of a buckling_table feature: its result reads the solver's buckling_solve."""


def buckling_table_result(physics) -> dict:
    """'table' of the last buckling solve of `physics` (BUCKLING_TABLE_COLUMNS, smallest positive load factor first);
    extras selected_mode, n_requested and, with constant loads, constant_loads True (the factors multiply the scaled
    loads only); ValueError before such a solve."""
    solve = getattr(physics, 'buckling_solve', None)
    if solve is None:
        raise ValueError('not solved yet: the buckling table needs a linear_buckling study')
    rows = [[number, mode.load_factor] for number, mode in enumerate(solve.modes, start=1)]
    return {'kind': 'table', 'columns': list(BUCKLING_TABLE_COLUMNS), 'units': list(BUCKLING_TABLE_UNITS),
            'rows': rows, 'selected_mode': getattr(physics, 'selected_buckling_mode', None),
            'n_requested': solve.info['n_requested'], 'warnings': list(solve.info['warnings']),
            **({'constant_loads': True} if solve.info.get('constant_loads') else {})}
