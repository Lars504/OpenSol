"""Nodal terms of the species balance beside transport: sources, volume reactions, inward and electrode fluxes,
first-order surface reactions and binding to a limited number of surface sites. Each acts on the box shares `weights`
(volume or surface per node, per radian if axisymmetric) of its `nodes` and gives the solution `gain(values)` [amount
per time] of its species, values (k, q) the concentrations of its q species there. A volume or surface law is evaluated
with the concentrations of its own node only (lumped), so the Jacobian has one small block per node."""
import math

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


class ElectrodeFlux(NodalTerm):
    """Inward flux s i / (n F) [mol/(m^2 s)] of a species that an electrode reaction of n electrons makes or uses up.
    i [A/m^2] is the current density from the electrode into the electrolyte (> 0 anodic), s the molecules set free per
    n electrons in the anodic direction (< 0: taken up). i is one number (set_density), or with `coupled` one value per
    mesh edge that SpeciesPhysics integrates over the box shares (set_current)."""

    kind = BOUNDARY

    def __init__(self, name, species, molar_charge, facets, coupled):
        """molar_charge: s / (n F) [mol/C]."""
        super().__init__(name, (species,))
        self.molar_charge, self.facets, self.coupled = float(molar_charge), facets, bool(coupled)
        self.density = self.current = None   # [A/m^2], or per node int i dS over its box share [A per depth or radian]

    def set_density(self, density) -> None:
        self.density = float(density)

    def set_current(self, current) -> None:
        self.current = current

    def gain(self, values, dt) -> np.ndarray:
        current = self.current if self.coupled else self.density * self.weights
        if current is None:
            raise RuntimeError(f"electrode_flux '{self.name}' has no current density yet: a coupling must give it one "
                               '(list the electric currents before the species physics)')
        return (self.molar_charge * current)[:, None]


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


class SurfaceBinding(NodalTerm):
    """Langmuir binding: the bound density G [mol/m^2] of each node follows

        d G / dt = k_on c (G_max - G) - k_off G

    and the solution loses the same amount. Implicit Euler with the concentration of the end of the step, G eliminated
    node by node: the uptake J = (G_1 - G_0) / dt, G_1 = (G_0 + dt k_on c G_max) / (1 + dt (k_on c + k_off)), rises
    with c, so the step stays free of undershoot and G within [0, G_max]. Steady state: G = G_max c / (c + k_off /
    k_on), no uptake. Below c = 0 (Newton iterates only) J continues with its slope at 0."""

    kind = STORAGE
    nonlinear = True

    def __init__(self, name, species, association, dissociation, sites, occupancy, facets):
        super().__init__(name, (species,))
        if not (association > 0.0 and dissociation >= 0.0 and sites > 0.0 and 0.0 <= occupancy <= 1.0):
            raise ValueError(f"surface_binding '{name}': needs an association rate and a site density > 0, a "
                             'dissociation rate >= 0 and an occupancy from 0 to 1')
        self.association, self.dissociation = float(association), float(dissociation)
        self.sites, self.start = float(sites), float(occupancy)
        self.facets = facets
        self.density = None   # G (k,)

    def place(self, nodes, weights) -> None:
        super().place(nodes, weights)
        self.density = np.full(len(nodes), self.start * self.sites)

    def _uptake(self, concentration, dt) -> tuple:
        """(J, d J / d c) per node, J [mol/(m^2 s)] over the step."""
        positive = np.maximum(concentration, 0.0)
        scale = 1.0 + dt * (self.association * positive + self.dissociation)
        uptake = (self.association * positive * (self.sites - self.density) - self.dissociation * self.density) / scale
        slope = self.association * (self.sites * (1.0 + dt * self.dissociation) - self.density) / scale ** 2
        return uptake + slope * np.minimum(concentration, 0.0), slope

    def gain(self, values, dt) -> np.ndarray:
        if not math.isfinite(dt):
            return np.zeros(values.shape)
        return -(self._uptake(values[:, 0], dt)[0] * self.weights)[:, None]

    def slope(self, values, dt):
        if not math.isfinite(dt):
            return None
        return -(self._uptake(values[:, 0], dt)[1] * self.weights)[:, None, None]

    def accept(self, values, dt) -> None:
        super().accept(values, dt)
        concentration = np.maximum(values[:, 0], 0.0)
        if math.isfinite(dt):
            self.density = self.density + dt * self._uptake(values[:, 0], dt)[0]
        else:
            self.density = self.sites * concentration / (concentration + self.dissociation / self.association)

    def net_rate(self, concentration) -> np.ndarray:
        """d G / dt of the present state per node [mol/(m^2 s)]."""
        return (self.association * concentration * (self.sites - self.density) - self.dissociation * self.density)

    def bound_amount(self, index) -> float:
        return float(self.weights @ self.density) if index == self.species[0] else 0.0

    def solution_state(self):
        return self.last_gain.copy(), self.density.copy()

    def restore_solution(self, state) -> None:
        self.last_gain, self.density = state[0].copy(), state[1].copy()
