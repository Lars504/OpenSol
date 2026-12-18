"""E-J power-law superconductor of magnetic_fields_transient (2D, host numpy): the 'superconductor' feature's law and
its per-step terms in the A formulation.

Formulation: A_z (A_phi) as everywhere in the transient solver, the current density of a superconducting element J =
J(E) with E = -dA/dt (the BDF rate of the step: E = -(c0 A_n+1 - history) / dt, no gradient-potential term, so like
the eddy regions the region carries no imposed net current; a symmetric drive leaves it at 0). It replaces sigma E of
an eddy region in the residual (the term -int phi J(E) dV) with the tangent (c0 / dt) int dJ/dE phi phi dV. The A
formulation reuses the transient machinery unchanged (Newton, line search, held dofs, couplings, energies) and is
exact for in-plane fields with J along z, but carries no imposed net current; the 2D H formulation with transport
currents is the separate type magnetic_fields_h_transient (h_formulation.py, E(J) form of the same law). J(E) is evaluated at a degree-4 rule (6 points) since E is linear over a P1 element while J(E) is not.

Law: J = J_c sign(E) (|E| / E_c)^(1/n) for |E| >= E_0 = REGULARISATION E_c, below it the C1 cubic J = a E + b E^3
matching J and dJ/dE at E_0 (a = J_0 / E_0 (3 - 1/n) / 2, b = J_0 (1/n - 1) / (2 E_0^3), J_0 = J_c (E_0 / E_c)^(1/n);
dJ/dE >= J_0 / (n E_0) > 0: monotone, so the step's residual is the gradient of a convex functional). Kim model J_c(B)
= J_c0 / (1 + |B| / B_0) (B_0 > 0), |B| the element-mean B of the step start (a one-step lag that keeps the tangent
symmetric). Loss: int J . E dV per step (into eddy_energy / eddy_loss), the feature's cumulative energy and the
energy of the last whole drive period (the AC loss per cycle)."""
import math
from dataclasses import dataclass, field

import numpy as np

SUPERCONDUCTOR_FEATURE = 'superconductor'
REGULARISATION = 1e-3        # E_0 / E_c of the cubic below E_0
SUPERCONDUCTOR_RULE_DEGREE = 4
SUPERCONDUCTOR_SCALAR_KEYS = ('loss', 'energy', 'cycle_loss')


def power_law_current(field_strength, critical_current, power_index, critical_field):
    """(J [A/m^2], dJ/dE [S/m]) of the regularised power law at E [V/m] (any shape) for J_c (broadcast), n and E_c
    (scalars)."""
    exponent = 1.0 / power_index
    knee = REGULARISATION * critical_field
    knee_current = critical_current * REGULARISATION ** exponent
    magnitude = np.abs(field_strength)
    above = magnitude >= knee
    safe = np.where(above, magnitude, knee)
    power = critical_current * (safe / critical_field) ** exponent
    linear = knee_current / knee * 0.5 * (3.0 - exponent)
    cubic = knee_current * (exponent - 1.0) / (2.0 * knee ** 3)
    current = np.where(above, np.sign(field_strength) * power, linear * field_strength + cubic * field_strength ** 3)
    slope = np.where(above, exponent * power / safe, linear + 3.0 * cubic * field_strength * field_strength)
    return current, slope


def cycle_energy(times, energies, period) -> float:
    """Growth of a cumulative energy over the last whole period (energies at the accepted step times, 0 at t = 0;
    linear in time between steps); 0 before one period has passed or without a period (None). Also used by the H
    formulation (h_formulation.py)."""
    if period is None or not len(times) or times[-1] < period * (1.0 - 1e-9):
        return 0.0
    times = np.concatenate(([0.0], times))
    energies = np.concatenate(([0.0], energies))
    return float(energies[-1] - np.interp(times[-1] - period, times, energies))


@dataclass(eq=False)
class SuperconductorRegion:
    """One superconductor feature: its law parameters, the FEM element positions it covers (set at the build) and its
    loss records (per depth: x depth at the scalars)."""
    name: str
    mask: np.ndarray                 # host bool (n_elements,)
    critical_current: float          # J_c0 [A/m^2]
    power_index: float               # n
    critical_field: float            # E_c [V/m]
    kim_field: float                 # B_0 [T]; 0: J_c independent of B
    positions: np.ndarray = None     # positions among the solver's FEM elements
    loss: float = 0.0                # int J . E dV of the latest step [W] (x depth)
    energy: float = 0.0              # cumulative loss [J] (x depth)
    times: list = field(default_factory=list)      # accepted step times and the cumulative energy then
    energies: list = field(default_factory=list)

    def __post_init__(self):
        values = (self.critical_current, self.power_index, self.critical_field, self.kim_field)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"superconductor '{self.name}': the parameters must be finite")
        if not (self.critical_current > 0.0 and self.power_index >= 1.0 and self.critical_field > 0.0
                and self.kim_field >= 0.0):
            raise ValueError(f"superconductor '{self.name}': needs critical_current_density > 0, power_index >= 1, "
                             'critical_field > 0 and kim_field >= 0')

    def critical(self, mean_flux) -> np.ndarray:
        """J_c per element [A/m^2] at the element-mean B (s, 2) (Kim model when kim_field > 0)."""
        if self.kim_field <= 0.0:
            return np.full(mean_flux.shape[0], self.critical_current)
        magnitude = np.sqrt(np.einsum('sc,sc->s', mean_flux, mean_flux))
        return self.critical_current / (1.0 + magnitude / self.kim_field)

    def clear(self) -> None:
        self.loss = self.energy = 0.0
        self.times.clear()
        self.energies.clear()

    def record(self, time, loss, energy_step) -> None:
        self.loss = loss
        self.energy += energy_step
        self.times.append(time)
        self.energies.append(self.energy)

    def cycle_loss(self, period) -> float:
        """Energy dissipated over the last whole period [J per depth] (cycle_energy)."""
        return cycle_energy(self.times, self.energies, period)


class SuperconductorTerms:
    """The power-law terms of every superconducting FEM element of the 2D transient solver on its own degree-4 rule:
    built from the element geometry (weights x r axisymmetric, per depth)."""

    def __init__(self, regions, positions, local_dofs, weights, basis_values):
        self.regions = regions
        self.positions = positions                 # (s,) positions among the FEM elements
        self.local_dofs = local_dofs               # (s, 3)
        self.weights = weights                     # (s, q) per depth
        self.basis = basis_values                  # (q, 3)
        owner = np.empty(positions.size, dtype=np.int64)
        for number, region in enumerate(regions):
            owner[np.searchsorted(positions, region.positions)] = number
        self.owner = owner                         # region number per superconducting element
        self.power_index = np.array([region.power_index for region in regions])[owner]
        self.critical_field = np.array([region.critical_field for region in regions])[owner]
        self.critical_current = None               # (s,) J_c of the step (set_step)
        self.rate_history = None                   # (s, 3) history / dt of the step's local dofs (set_step)
        self.scale = None

    def set_step(self, scale, history_rate, last_mean_flux) -> None:
        """The step's c0 / dt, history / dt (n_dofs) and the Kim J_c at the step-start element-mean B (w, 2)."""
        self.scale = float(scale)
        self.rate_history = history_rate[self.local_dofs]
        critical = np.empty(self.positions.size)
        for number, region in enumerate(self.regions):
            rows = self.owner == number
            critical[rows] = region.critical(last_mean_flux[self.positions[rows]])
        self.critical_current = critical

    def clear_step(self) -> None:
        self.scale = self.rate_history = self.critical_current = None

    def evaluate(self, values):
        """(E (s, q), J (s, q), local force -int phi J dV (s, 3), dJ/dE (s, q)) at nodal A for the step context."""
        rate = (self.scale * values[self.local_dofs] - self.rate_history) @ self.basis.T     # (s, q) dA/dt
        strength = -rate
        current, slope = power_law_current(strength, self.critical_current[:, None], self.power_index[:, None],
                                           self.critical_field[:, None])
        local = -np.einsum('sq,sq,qi->si', self.weights, current, self.basis)
        return strength, current, local, slope

    def tangent_blocks(self, slope) -> np.ndarray:
        """(s, 3, 3) c0 / dt int dJ/dE phi_i phi_j dV."""
        return self.scale * np.einsum('sq,sq,qi,qj->sij', self.weights, slope, self.basis, self.basis)

    def element_values(self, strength, current):
        """(mean J (s,) [A/m^2], mean J . E (s,) [W/m^3], total int J . E dV per region (list) [W per depth])."""
        measure = self.weights.sum(axis=1)
        mean_current = np.einsum('sq,sq->s', self.weights, current) / measure
        power = np.einsum('sq,sq,sq->s', self.weights, current, strength)
        totals = [float(power[self.owner == number].sum()) for number in range(len(self.regions))]
        return mean_current, power / measure, totals
