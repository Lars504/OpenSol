"""Nodal terms of the species balance beside transport: sources, volume reactions, inward fluxes and first-order surface
reactions. Each acts on the box shares `weights` (volume or surface per node, per radian if axisymmetric) of its
`nodes` and gives the solution `gain(values)` [amount per time] of its species, values (k, q) the concentrations of
its q species there. A volume or surface law is evaluated with the concentrations of its own node only (lumped), so
the Jacobian has one small block per node."""
import numpy as np

PRODUCTION, BOUNDARY, STORAGE = 'production', 'boundary', 'storage'   # where a gain is booked in the amount balance
FIRST_ORDER, SECOND_ORDER, SATURATING = 'first_order', 'second_order', 'saturating'
KINETICS = (FIRST_ORDER, SECOND_ORDER, SATURATING)


class NodalTerm:
    """species: indices (q,) of the columns of `values`; nodes, weights are set by SpeciesPhysics.finalize."""

    kind = BOUNDARY
    nonlinear = False   # its slope depends on the concentrations or on the step

    def __init__(self, name, species):
        self.name = name
        self.species = tuple(int(index) for index in species)
        self.nodes = self.weights = None
        self.matrix_revision = 0        # counts changes of the slope of a linear term
        self.last_gain = np.zeros(len(self.species))   # sums over the nodes at the last accepted solution

    def place(self, nodes, weights) -> None:
        self.nodes, self.weights = nodes, weights

    def gain(self, values, dt) -> np.ndarray:
        raise NotImplementedError

    def slope(self, values, dt):
        """(k, q, q) d gain_p / d value_r, or None (constant gain)."""
        return None

    def accept(self, values, dt) -> None:
        """The solution at the end of a step (dt inf: the steady state)."""
        self.last_gain = self.gain(values, dt).sum(axis=0)

    def bound_amount(self, index) -> float:
        """Amount of species `index` held by the term itself."""
        return 0.0

    def solution_state(self):
        """Host copy of what accept changes and results read."""
        return self.last_gain.copy()

    def restore_solution(self, state) -> None:
        self.last_gain = state.copy()


class ConstantTerm(NodalTerm):
    """gain = rate x weight: a volume source [mol/(m^3 s)] or an inward surface flux [mol/(m^2 s)]."""

    def __init__(self, name, species, kind, facets=None, mask=None):
        super().__init__(name, (species,))
        self.kind, self.facets, self.mask = kind, facets, mask
        self.rate = 0.0

    def gain(self, values, dt) -> np.ndarray:
        return (self.rate * self.weights)[:, None]


class Reaction(NodalTerm):
    """Volume reaction of rate r = k c_A, k c_A c_B or r_max c_A / (K + c_A); species p gains nu_p r."""

    kind = PRODUCTION

    def __init__(self, name, kinetics, reactants, coefficients, constants, mask):
        """reactants: 1 or 2 species indices; coefficients {species: nu}; constants: (k,) or (r_max, K)."""
        others = [index for index in coefficients if index not in reactants]
        super().__init__(name, dict.fromkeys(tuple(reactants) + tuple(others)))
        if kinetics not in KINETICS or len(reactants) != (2 if kinetics == SECOND_ORDER else 1):
            raise ValueError(f"reaction '{name}': {kinetics!r} with {len(reactants)} reactant(s)")
        self.kinetics, self.constants, self.mask = kinetics, tuple(float(value) for value in constants), mask
        self.columns = [self.species.index(index) for index in reactants]
        self.reactants = tuple(reactants)
        self.changes = np.array([float(coefficients.get(index, 0.0)) for index in self.species])
        self.nonlinear = kinetics != FIRST_ORDER

    def _rate(self, values) -> tuple:
        """(r (k,), d r / d values (k, q))."""
        slopes = np.zeros(values.shape)
        first = values[:, self.columns[0]]
        if self.kinetics == FIRST_ORDER:
            slopes[:, self.columns[0]] = self.constants[0]
            return self.constants[0] * first, slopes
        if self.kinetics == SECOND_ORDER:   # A = B: r = k c_A^2, both slopes add
            second = values[:, self.columns[1]]
            slopes[:, self.columns[0]] += self.constants[0] * second
            slopes[:, self.columns[1]] += self.constants[0] * first
            return self.constants[0] * first * second, slopes
        largest, half = self.constants
        size = half + np.abs(first)   # |c|: the odd continuation keeps Newton iterates below 0 regular
        slopes[:, self.columns[0]] = largest * half / size ** 2
        return largest * first / size, slopes

    def gain(self, values, dt) -> np.ndarray:
        return (self._rate(values)[0] * self.weights)[:, None] * self.changes

    def slope(self, values, dt):
        return self._rate(values)[1][:, None, :] * self.weights[:, None, None] * self.changes[:, None]


class SurfaceReaction(NodalTerm):
    """First-order surface reaction A <-> B: J = k_f c_A - k_b c_B [mol/(m^2 s)] leaves A and enters B (without B:
    J = k_f c_A)."""

    def __init__(self, name, reactant, product, facets):
        super().__init__(name, (reactant,) if product is None else (reactant, product))
        self.facets = facets
        self.forward = self.backward = 0.0

    def set_forward(self, value) -> None:
        self.forward = float(value)
        self.matrix_revision += 1

    def set_backward(self, value) -> None:
        self.backward = float(value)
        self.matrix_revision += 1

    def _signs(self) -> tuple:
        if len(self.species) == 1:
            return np.array([-1.0]), np.array([self.forward])
        return np.array([-1.0, 1.0]), np.array([self.forward, -self.backward])

    def gain(self, values, dt) -> np.ndarray:
        signs, constants = self._signs()
        return ((values @ constants) * self.weights)[:, None] * signs

    def slope(self, values, dt):
        signs, constants = self._signs()
        return self.weights[:, None, None] * np.outer(signs, constants)
