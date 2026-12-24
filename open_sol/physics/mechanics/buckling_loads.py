"""Constant and scaled loads of a linear buckling solve, for every type that has the study: the constant part of a
solver's inputs (ConstantLoads), the pencil (K + K_sigma(constant)) phi + lambda K_sigma(scaled) phi = 0 and the check
that the structure stands under the constant loads alone. Host numpy / scipy."""
# The static states are linear, so sigma(all) = sigma(constant) + sigma(scaled): the solvers solve the state of every
# load as without constant loads (it is the one shown, lambda = 1) and that of the constant inputs alone, and the scaled
# part is the difference. Supports carry both states; springs are part of K. The structure buckles under
# constant + lambda x scaled, lambda the smallest positive factor. A = K + K_sigma(constant) is the inner product of the
# eigensolver, so it must be positive definite: its pivot signs are counted (Sylvester) and a negative one is refused.
# Inputs: a load feature ticked constant_load is applied twice (definition_constant_loads), once as always and once with
# the solver's load attributes swapped for the ones kept here, so every load type, coordinate and sweep follower works
# without knowing about it. The shell keeps a `constant` flag per load instead (its frequency response needs it too), the
# plate has a second set of prestress settings.
from contextlib import contextmanager

import numpy as np

# largest entry of K_sigma(scaled) / that of K_sigma(constant) below which nothing is left to scale: the difference of
# two solves of the same loads is round-off (~1e-13)
SCALED_FLOOR = 1e-9
SCALED_TEXT = 'of the scaled loads; the constant ones stay'


class ConstantLoads:
    """The load inputs of one solver that stay constant: {attribute path of the solver ('system.held_values'): value},
    empty lists / zero arrays at first. active() swaps them in, so load methods and solves see them alone."""

    def __init__(self, solver, inputs):
        self._solver, self._inputs = solver, dict(inputs)

    def _owner(self, path) -> tuple:
        *parents, name = path.split('.')
        owner = self._solver
        for parent in parents:
            owner = getattr(owner, parent)
        return owner, name

    def share(self, paths) -> None:
        """Take the solver's present value of these inputs into the constant part (inputs that no feature sets)."""
        for path in paths:
            owner, name = self._owner(path)
            self._inputs[path] = getattr(owner, name)

    def put(self, path, value) -> None:
        self._inputs[path] = value

    @contextmanager
    def active(self):
        """The solver holds the constant inputs only; what is added inside is kept as constant."""
        outside = {}
        try:
            for path, value in self._inputs.items():
                owner, name = self._owner(path)
                outside[path] = getattr(owner, name)
                setattr(owner, name, value)
            yield
        finally:
            for path, value in outside.items():
                owner, name = self._owner(path)
                self._inputs[path] = getattr(owner, name)
                setattr(owner, name, value)


class SplitLoads:
    """Mixin of the solvers whose load features may stay constant in a linear buckling solve; the solver gives
    _empty_loads() -> {attribute path: empty value} of the inputs its load methods write."""
    constant_loads = None            # ConstantLoads, made by the first constant feature
    constant_coupled_loads = False   # setting: the source slots belong to the constant part

    def constant_load_inputs(self) -> ConstantLoads:
        if self.constant_loads is None:
            self.constant_loads = ConstantLoads(self, self._empty_loads())
        return self.constant_loads

    @property
    def splits_loads(self) -> bool:
        return self.constant_loads is not None or self.constant_coupled_loads


def split_pencil(label, stiffness, geometric, constant) -> tuple:
    """(A = K + K_sigma(constant), K_sigma(scaled)) CSR over every dof from K, K_sigma of every load and that of the
    constant ones; ValueError when no scaled load is left."""
    from ...fem.assembly import pattern_sum
    constant = constant.tocsr()
    scaled = pattern_sum([geometric.tocsr(), -constant])
    largest = float(np.max(np.abs(constant.data), initial=0.0))
    if float(np.max(np.abs(scaled.data), initial=0.0)) <= SCALED_FLOOR * largest:
        raise ValueError(f'{label}: every load that stresses the structure is marked constant, so linear buckling has '
                         'nothing to scale: untick constant_load on the load that grows (or, for couplings, initial '
                         'stress and prestress, the settings that keep them constant)')
    return pattern_sum([stiffness.tocsr(), constant]), scaled


def unstable_text(label) -> str:
    return (f'{label}: the constant loads alone already buckle the structure (K + K_sigma of the constant loads is not '
            'positive definite), so there is no load factor of the others: reduce the constant loads, stiffen the '
            'structure or add supports (a linear buckling study with every load scaled gives their critical factor)')


def require_stable(label, matrix, lu=None) -> None:
    """ValueError unless the symmetric matrix A = K + K_sigma(constant) of the free dofs (equilibrated) is positive
    definite. lu: its SuperLU; its pivot signs count if they stayed on the diagonal, else one counting factorisation."""
    from ...solvers.sparse_direct import superlu_counting_inertia, superlu_inertia
    counts = None if lu is None else superlu_inertia(lu)
    if counts is None:
        try:
            counts = superlu_counting_inertia(matrix)
        except RuntimeError:   # exactly singular: at the buckling load
            counts = None
    if counts is None or counts[1]:
        raise ValueError(unstable_text(label))
