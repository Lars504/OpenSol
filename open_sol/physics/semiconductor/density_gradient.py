"""Density-gradient quantum correction of drift_diffusion (host numpy float64, tensor meshes): the quantum potentials
Lambda_n, Lambda_p of a state, their rows and columns in the coupled Newton system and the equilibrium state with them.
No import of drift_diffusion (it builds a DensityGradient per set_inputs and hands itself over as `core`)."""
# Equations (Ancona and Tiersten, Phys. Rev. B 35, 7959 (1987); Ancona and Iafrate, Phys. Rev. B 39, 9536 (1989)):
#   Lambda = -(gamma hbar^2 / (6 m)) lap(sqrt n) / sqrt n = -(gamma hbar^2 / (12 m)) (lap ln n + |grad ln n|^2 / 2),
# m = m* m_0 the material's quantum_mass. gamma = 1 is the high-temperature (Wigner) limit of a thermal ensemble: in a
# harmonic potential the density then has the exact width to order (hbar omega / kT)^2. gamma = 3 is the Bohm potential
# -(hbar^2 / 2 m) lap(sqrt n) / sqrt n of one quantum state. Lambda adds to the energy of the carrier: electrons see the
# edge E_c + Lambda_n, holes E_v - Lambda_p, so with lambda = Lambda / kT and the signs of carrier_models
#   eta_n = u - phi_n / V_T + theta_n - lambda_n,   eta_p = phi_p / V_T - u + theta_p - lambda_p,   n = N_c F(eta_n):
# lambda enters every place of the Fermi-Dirac degeneracy log g as g - lambda (Scharfetter-Gummel arguments, n p at
# equilibrium = n_i^2 exp(g_n + g_p - lambda_n - lambda_p)). A flat quasi-Fermi level so carries exactly no discrete
# current and no net recombination, with Boltzmann and Fermi-Dirac statistics.
# Discretisation. With s = sqrt n, L^2 = gamma hbar^2 / (6 m kT) [m^2] and the control volume V:
#   lambda_i V_i = - sum_j G_ij (s_j / s_i - 1) + W_i,
# G_ij the conductance of L^2 over the face (half cells in series: div(L^2 grad s), so different masses keep s and its
# flux continuous), W_i that of the faces to an insulator. Only ratios of positive densities enter: no sign problem
# and no small denominator; the form is the derivative of the convex energy sum G_ij (s_i - s_j)^2 + W_i s_i^2.
# Boundaries: hard wall s = 0 on the interface face, W = A L^2 / (w / 2) (default: no further parameter, bounds the
# confinement from above; s = 0 is never a density, only a conductance). Penetration: s decays as exp(-x / x_p) into
# the barrier, x_p = hbar / sqrt(2 m_ox Phi_B), so L^2 ds/dn = -(L_ox^2 / x_p) s on the interface (Robin condition,
# after Jin, Park and Min 2004; L_ox^2 with the barrier's mass m_ox), W = A / (w / (2 L^2) + x_p / L_ox^2). Ohmic
# contacts: the charge-neutral density and lambda = 0; outer edges of the window: no flux of s.
# Solution. lambda is an unknown per site and carrier of the coupled Newton system beside u, n, p (lifted: the row above
# is polynomial-like in lambda and sqrt ratios, and the pattern keeps nearest neighbours), with its exact Jacobian, so
# small-signal, transient and circuit solves see the full response. It is not state: every evaluation outside a Newton
# solve recomputes lambda(n), and a warm start needs u, n, p only. A lagged lambda would diverge or need heavy damping
# here: L^2 / w^2 ~ 100 on 0.1 nm cells amplifies a change of ln n by that factor.
# Equilibrium (a cold start): at given u the profile solves F(s) = K s + W s + V s (eta(s^2) - v) = 0, v = +-u + theta.
# F is convex (s ln s) with M-matrix Jacobians, so Newton from the classical profile jumps to an upper solution in one
# step and then decreases to the positive solution (no damping); u takes a damped Newton on the reduced Poisson
# equation, which is monotone (the free energy is convex in n, p), with the exact derivative of the profiles.
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import ELECTRON_MASS, ELEMENTARY_CHARGE, HBAR
from ...core.iteration_log import active_log

NO_QUANTUM, DENSITY_GRADIENT = 'none', 'density_gradient'
QUANTUM_CHOICES = (NO_QUANTUM, DENSITY_GRADIENT)
BOTH_CARRIERS, ELECTRONS, HOLES = 'both', 'electrons', 'holes'
CARRIER_CHOICES = (BOTH_CARRIERS, ELECTRONS, HOLES)
HARD_WALL, PENETRATION = 'hard_wall', 'penetration'
INTERFACE_CHOICES = (HARD_WALL, PENETRATION)
QUANTUM_MASS_ARRAYS = ('quantum_mass_n', 'quantum_mass_p')   # optional MaterialGrid arrays (m* / m_0; 0: not set)
QUANTUM_FIELDS = ('Lambda_n', 'Lambda_p')                    # result fields [eV] (site_outputs)
# the cell of a carrier next to an insulator should not be wider than L / this (run warning). Second-order scheme: the
# error of the profile falls with (w / L)^2; the value is a judgement, not a measured error bound
_WALL_CELLS = 8.0
_PROFILE_TOLERANCE = 1e-6     # |ds| / s of the last profile iteration (quadratic: the profile is far more accurate)
_PROFILE_ITERATIONS = 100
_PREDICT_BELOW = 1e-2         # |du| below which the profiles follow the linear response of the last Newton step
_LO, _HI, _SITE = 0, 1, 2     # block sides of drift_diffusion's Newton layouts


@dataclass(frozen=True)
class QuantumModel:
    """Settings of the density-gradient correction: the carriers it acts on, gamma per carrier, the condition at
    insulators ('hard_wall' or 'penetration': barrier heights [eV] and effective masses m_ox / m_0 of the insulator per
    carrier)."""
    carriers: str = BOTH_CARRIERS
    gamma_n: float = 1.0
    gamma_p: float = 1.0
    interface: str = HARD_WALL
    barrier_n: float = None
    barrier_p: float = None
    barrier_mass_n: float = None
    barrier_mass_p: float = None

    def __post_init__(self):
        if self.carriers not in CARRIER_CHOICES or self.interface not in INTERFACE_CHOICES:
            raise ValueError(f'QuantumModel: carriers must be one of {CARRIER_CHOICES} and interface one of '
                             f'{INTERFACE_CHOICES}, got {self.carriers!r}, {self.interface!r}')
        for name in self.required_values():
            value = getattr(self, name)
            if value is None or not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"QuantumModel: {name} must be a finite number > 0 (carriers '{self.carriers}', "
                                 f"interface '{self.interface}'), got {value!r}")

    @property
    def suffixes(self) -> tuple:
        """'n' and / or 'p': the carriers with a quantum potential."""
        return {ELECTRONS: ('n',), HOLES: ('p',)}.get(self.carriers, ('n', 'p'))

    def required_values(self) -> tuple:
        """Names of the numbers this model reads (all > 0)."""
        names = ('gamma',) + (('barrier', 'barrier_mass') if self.interface == PENETRATION else ())
        return tuple(f'{name}_{suffix}' for name in names for suffix in self.suffixes)

    def required_arrays(self) -> tuple:
        """Optional material arrays every semiconductor cell must set (m* / m_0 per carrier)."""
        return tuple(f'quantum_mass_{suffix}' for suffix in self.suffixes)


def quantum_length_squared(mass_ratio, gamma, thermal_voltage):
    """L^2 = gamma hbar^2 / (6 m kT) [m^2] of a mass m = mass_ratio m_0 at kT = q thermal_voltage."""
    return gamma * HBAR ** 2 / (6.0 * ELECTRON_MASS * ELEMENTARY_CHARGE * thermal_voltage * mass_ratio)


def penetration_depth(mass_ratio, barrier):
    """x_p = hbar / sqrt(2 m Phi_B) [m] of a barrier height [eV] and mass m = mass_ratio m_0."""
    return HBAR / math.sqrt(2.0 * mass_ratio * ELECTRON_MASS * barrier * ELEMENTARY_CHARGE)


class _Carrier:
    """Geometry and coefficients of one carrier: suffix 'n' / 'p', column 1 / 2 of the state, sign +1 / -1 (v = sign u +
    theta), the conductances G per face (0 off the semiconductor), the wall conductances W and L [m] per site."""

    def __init__(self, core, model, suffix, masses):
        self.suffix = suffix
        self.column = {'n': 1, 'p': 2}[suffix]
        self.sign = {'n': 1.0, 'p': -1.0}[suffix]
        semiconductor = core.semiconductor
        name = f'quantum_mass_{suffix}'
        if masses.get(name) is None:
            raise ValueError(f"{core.label()}: the density-gradient correction needs the material property '{name}' in "
                             'every semiconductor cell; no material sets it')
        mass = np.asarray(masses[name], dtype=np.float64)
        bad = ~(np.isfinite(mass) & (mass > 0.0)) & semiconductor
        if np.any(bad):
            raise ValueError(f"{core.label()}: material property '{name}' must be > 0 in every semiconductor cell (the "
                             f'density-gradient correction reads it); {int(np.count_nonzero(bad))} cell(s) are not')
        gamma = getattr(model, f'gamma_{suffix}')
        squared = quantum_length_squared(np.where(semiconductor, mass, 1.0), gamma, core.vt)
        lo, hi = core.face_lo, core.face_hi
        length, width_lo, width_hi = core.face_length, core.face_width_lo, core.face_width_hi
        both = semiconductor[lo] & semiconductor[hi]
        self.conductance = np.where(both, length / (0.5 * (width_lo / squared[lo] + width_hi / squared[hi])), 0.0)
        extra = 0.0   # x_p / L_ox^2 of the penetration condition
        if model.interface == PENETRATION:
            barrier_mass, barrier = getattr(model, f'barrier_mass_{suffix}'), getattr(model, f'barrier_{suffix}')
            extra = penetration_depth(barrier_mass, barrier) / quantum_length_squared(barrier_mass, gamma, core.vt)
        faces = np.flatnonzero(semiconductor[lo] != semiconductor[hi])
        lower = semiconductor[lo[faces]]
        sites = np.where(lower, lo[faces], hi[faces])
        widths = np.where(lower, width_lo[faces], width_hi[faces])
        self.wall = np.bincount(sites, length[faces] / (0.5 * widths / squared[sites] + extra), core.n_cells)
        free = ~core.contact_cells[sites]
        self.wall_widths, self.wall_lengths = widths[free], np.sqrt(squared[sites[free]])
        statistics = core.statistics
        self.band = getattr(statistics, f'band_{suffix}')
        self.log_dos = getattr(statistics, f'log_dos_{suffix}')

    def ratios(self, core, root):
        """(s_hi / s_lo, s_lo / s_hi) per face of the roots `root` (1 off the semiconductor)."""
        upper = root[core.face_hi] / root[core.face_lo]
        return upper, 1.0 / upper

    def curvature(self, core, ratios):
        """sum_j G_ij (s_j / s_i - 1) - W_i per site: -lambda_i V_i."""
        upper, lower = ratios
        return (np.bincount(core.face_lo, self.conductance * (upper - 1.0), core.n_cells)
                + np.bincount(core.face_hi, self.conductance * (lower - 1.0), core.n_cells) - self.wall)


class DensityGradient:
    """The quantum potentials of `core` (a DriftDiffusionCore on a tensor mesh, inside _finish_inputs) under a
    QuantumModel; masses {'quantum_mass_n': m* / m_0 per site, ...}. ValueError for a term that has no density-gradient
    form here (REFUSED_TERMS), a local lattice temperature or a missing mass."""

    # core attribute -> feature it holds: their rates are written for the classical band edges (the definition refuses
    # the same features: definition_density_gradient)
    REFUSED_TERMS = {'impact_features': 'impact_ionization', 'tunneling_features': 'band_to_band_tunneling',
                     'trap_tunneling_features': 'trap_assisted_tunneling', 'thermionic_features': 'thermionic_emission',
                     'schottky_contacts': 'schottky_contact',
                     'nonlocal_tunneling_features': 'nonlocal_band_to_band_tunneling', 'light': 'light_emission',
                     'surface_recombination_features': 'surface_recombination',
                     'interface_trap_features': 'interface_traps',
                     'bulk_trap_features': 'bulk_traps',
                     'site_temperature': 'a coupled lattice temperature'}

    def __init__(self, core, model, masses):
        self.core, self.model = core, model
        if not core.supports_density_gradient:
            raise ValueError(f'{core.label()}: the density-gradient correction works on tensor meshes only')
        for attribute, name in self.REFUSED_TERMS.items():
            value = getattr(core, attribute)
            if value is not None and (isinstance(value, np.ndarray) or not hasattr(value, '__len__') or len(value)):
                raise ValueError(f'{core.label()}: the density-gradient correction does not combine with {name}')
        self.carriers = tuple(_Carrier(core, model, suffix, masses) for suffix in model.suffixes)
        self.free = core.semiconductor & ~core.contact_cells   # the sites with a quantum potential
        self.columns = [carrier.column for carrier in self.carriers]
        # blocks of the coupled system per carrier: density column c, potential column q (unknown n dlambda); values:
        # blocks(). The equilibrium system (u, d ln s per carrier) and one profile: _equilibrium_step, _profile
        profile_blocks = ((_LO, _LO), (_LO, _HI), (_HI, _HI), (_HI, _LO), (_SITE, _SITE))
        self.profile_layout = tuple((side, 0, other, 0) for side, other in profile_blocks)
        layout, equilibrium = [], list(self.profile_layout)
        for position, column in enumerate(self.columns):
            q, own = 3 + position, 1 + position
            layout += [(_LO, q, _LO, column), (_LO, q, _HI, column), (_HI, q, _HI, column), (_HI, q, _LO, column),
                       (_SITE, q, _SITE, q),
                       (_LO, column, _LO, q), (_LO, column, _HI, q), (_HI, column, _LO, q), (_HI, column, _HI, q),
                       (_SITE, 1, _SITE, q), (_SITE, 2, _SITE, q)]
            equilibrium += [(side, own, other, own) for side, other in profile_blocks]
            equilibrium += [(_SITE, own, _SITE, 0), (_SITE, 0, _SITE, own)]
        self.layout, self.equilibrium_layout = tuple(layout), tuple(equilibrium)
        self._warn_coarse_walls()

    @property
    def count(self) -> int:
        """Quantum potentials per site (1 or 2)."""
        return len(self.carriers)

    def _warn_coarse_walls(self) -> None:
        """One run warning when a semiconductor cell on an insulator is too wide for the confinement length."""
        core = self.core
        for carrier in self.carriers:
            if not carrier.wall_widths.size:
                continue
            ratio = carrier.wall_widths * _WALL_CELLS / carrier.wall_lengths
            worst = int(np.argmax(ratio))
            if ratio[worst] <= 1.0:
                continue
            start = f"density-gradient correction ({'electrons' if carrier.suffix == 'n' else 'holes'}):"
            if any(text.startswith(start) for text in core.runtime_warnings):
                continue
            core.runtime_warnings.append(
                f'{start} a semiconductor cell next to an insulator is {carrier.wall_widths[worst] * 1e9:.3g} nm wide, '
                f'but the density rises from the interface over the length {carrier.wall_lengths[worst] * 1e9:.3g} nm; '
                f'refine the mesh there to {carrier.wall_lengths[worst] * 1e9 / _WALL_CELLS:.2g} nm or less (0.1 nm is '
                'usual), else the confined density and the gate capacitance are wrong')

    # --- a state ----------------------------------------------------------------------------------------------------
    def _root(self, density):
        """sqrt of a scaled density (1 off the semiconductor: only ratios inside it are read)."""
        return np.sqrt(np.where(self.core.semiconductor, density, 1.0))

    def potentials(self, n, p):
        """(N, count) quantum potentials lambda = Lambda / kT of scaled densities (0 at contacts, off the
        semiconductor)."""
        core = self.core
        values = np.zeros((core.n_cells, self.count))
        for position, carrier in enumerate(self.carriers):
            density = n if carrier.suffix == 'n' else p
            curvature = carrier.curvature(core, carrier.ratios(core, self._root(density)))
            values[:, position] = np.where(self.free, -curvature / core.cell_area, 0.0)
        return values

    def attach(self, terms, potentials):
        """carrier_models.CarrierTerms `terms` with the quantum potentials: g -> g - lambda (header), lam = dg / dn at
        fixed lambda (0 for Boltzmann)."""
        zero = np.zeros(self.core.n_cells)
        if terms.g_n is None:
            terms.g_n = terms.g_p = terms.lam_n = terms.lam_p = zero
        terms.potential_n = terms.potential_p = zero
        for position, carrier in enumerate(self.carriers):
            values = potentials[:, position]
            if carrier.suffix == 'n':
                terms.g_n, terms.potential_n = terms.g_n - values, values
            else:
                terms.g_p, terms.potential_p = terms.g_p - values, values
        return terms

    # --- coupled Newton system --------------------------------------------------------------------------------------
    def rows(self, n, p, potentials):
        """(N, count) residual lambda V + sum G (s_j / s_i - 1) - W of the quantum potential rows (0 where lambda is
        held)."""
        core = self.core
        values = np.zeros((core.n_cells, self.count))
        for position, carrier in enumerate(self.carriers):
            density = n if carrier.suffix == 'n' else p
            curvature = carrier.curvature(core, carrier.ratios(core, self._root(density)))
            values[:, position] = np.where(self.free, potentials[:, position] * core.cell_area + curvature, 0.0)
        return values

    def blocks(self, n, p, slope_n, slope_p, equilibrium_rate):
        """Values of `layout`: the rows' derivatives by the densities; the flux derivatives dS / dlambda_hi = K =
        -dS / dlambda_lo of both carriers (slope_n = -dS_n / dd_n, slope_p = dS_p / dd_p); the source's d(V R) /
        dlambda = equilibrium_rate on both continuity rows. Every column of lambda is divided by the density (unknown n
        dlambda), the scale of the density columns: pivots stay on the diagonal scale for minority carriers too."""
        core = self.core
        lo, hi = core.face_lo, core.face_hi
        blocks = ()
        for carrier in self.carriers:
            density, slope = (n, slope_n) if carrier.suffix == 'n' else (p, slope_p)
            density = np.where(core.semiconductor, density, 1.0)
            upper, lower = carrier.ratios(core, np.sqrt(density))
            n_lo, n_hi = density[lo], density[hi]
            half = 0.5 * carrier.conductance
            row_lo, row_hi = half * upper, half * lower
            k_lo, k_hi = slope / n_lo, slope / n_hi
            source = equilibrium_rate / density
            blocks += (-row_lo / n_lo, row_lo / n_hi, -row_hi / n_hi, row_hi / n_lo, core.cell_area / density,
                       -k_lo, k_hi, k_lo, -k_hi, source, source)
        return blocks

    def densities(self, state):
        """(N, count) scaled densities of the quantum carriers (1 off the semiconductor): the column scale of
        blocks()."""
        return np.where(self.core.semiconductor[:, None], state[:, self.columns], 1.0)

    def update_error(self, change, state, error_floor) -> float:
        """Largest |dlambda| weighted by n / (n + n_i) as the carrier updates (error_floor (N, 2): their n_i)."""
        densities = state[:, self.columns]
        reference = densities + error_floor[:, [column - 1 for column in self.columns]]
        return float(np.max(np.abs(change) * densities / np.where(reference > 0.0, reference, 1.0)))

    # --- equilibrium ------------------------------------------------------------------------------------------------
    def _level(self, carrier, u):
        """v = sign u + theta per site: eta of the carrier without its quantum potential (Fermi level 0)."""
        return np.where(self.core.semiconductor, carrier.sign * u + carrier.band, 0.0)

    def _profile_system(self, carrier, root, level):
        """(F / s, 2 rho V, blocks of profile_layout) of the profile equation at s = root: F / s = sum G (1 - s_j /
        s_i) + W + V (eta - v), the Jacobian by d ln s (rho = d eta / d ln n >= 1)."""
        core = self.core
        eta, _, slope = core.statistics._eta_of_density(root * root, carrier.log_dos)
        rise = 2.0 * core.cell_area * (1.0 if slope is None else 1.0 / (1.0 + slope))
        ratios = carrier.ratios(core, root)
        level_term = core.cell_area * (eta - level)
        residual = level_term - carrier.curvature(core, ratios)
        conductance = carrier.conductance
        blocks = (conductance, -conductance * ratios[0], conductance, -conductance * ratios[1],
                  carrier.wall + level_term + rise)
        return residual, rise, blocks

    def _profile(self, carrier, root, level):
        """The roots s > 0 of the profile equation at the levels v (contacts held): Newton in the ratio s_new / s, whose
        right-hand side 2 rho V is positive (M-matrix: s stays positive without damping). RuntimeError without
        convergence."""
        core = self.core
        pinned = ~self.free
        for _ in range(_PROFILE_ITERATIONS):
            _, rise, blocks = self._profile_system(carrier, root, level)
            ratio, _ = core._linear_solve(core._layout_values(self.profile_layout, blocks), self.profile_layout, pinned,
                                          np.where(pinned, 1.0, rise), 1)
            if not (np.all(np.isfinite(ratio)) and np.all(ratio > 0.0)):
                break
            root = root * ratio
            if float(np.max(np.abs(ratio - 1.0))) <= _PROFILE_TOLERANCE:
                return root
        raise RuntimeError(f'{core.label()}: the quantum-confined equilibrium profile of the '
                           f"{'electrons' if carrier.suffix == 'n' else 'holes'} did not converge in "
                           f'{_PROFILE_ITERATIONS} iterations')

    def _equilibrium_densities(self, u, roots):
        """[(n, dn / du), (p, dp / du)] scaled at Fermi level 0: root^2 (derivative None: through the profile) of a
        quantum carrier, the classical density of the other."""
        core, statistics = self.core, self.core.statistics
        quantum = {carrier.suffix: root * root for carrier, root in zip(self.carriers, roots)}
        densities = []
        for suffix, sign in (('n', 1.0), ('p', -1.0)):
            if suffix in quantum:
                densities.append((np.where(core.semiconductor, quantum[suffix], 0.0), None))
                continue
            eta = np.where(core.semiconductor, sign * u + getattr(statistics, f'band_{suffix}'), 0.0)
            density, slope = statistics._density(eta, getattr(statistics, f'dos_{suffix}'))
            densities.append((np.where(core.semiconductor, density, 0.0),
                              np.where(core.semiconductor, sign * slope, 0.0)))
        return densities

    def _equilibrium_step(self, u, roots, levels):
        """(du, d ln s (N, count)) of one Newton step on Poisson + the profile equations."""
        core = self.core
        (n, n_slope), (p, p_slope) = self._equilibrium_densities(u, roots)
        terms = core.statistics.terms(n, p) if core.statistics.ionization else None
        charge_dn, charge_dp = -1.0, 1.0   # d (p - n + N_D+ - N_A-)
        if terms is not None:
            charge_dn, charge_dp = -(1.0 - terms.d_donors_dn), 1.0 - terms.d_acceptors_dp
        fraction, area = core.charge_fraction, core.cell_area
        lo, hi = core.face_lo, core.face_hi
        g = core.poisson_conductance * core.vt / (ELEMENTARY_CHARGE * core.scale)
        flux = g * (u[lo] - u[hi])
        residual = np.zeros((core.n_cells, 1 + self.count))
        residual[:, 0] = ((np.bincount(lo, flux, core.n_cells) - np.bincount(hi, flux, core.n_cells)) / area
                          - fraction * core._charge(n, p, terms))
        if core._bound_density is not None:   # fixed interface charge
            residual[:, 0] -= core._bound_density
        classical = np.zeros(core.n_cells)
        for slope, charge_slope in ((n_slope, charge_dn), (p_slope, charge_dp)):
            if slope is not None:
                classical = classical + charge_slope * slope
        blocks = (g / area[lo], -g / area[lo], g / area[hi], -g / area[hi], -fraction * classical)
        for position, (carrier, root, level) in enumerate(zip(self.carriers, roots, levels)):
            values, _, profile_blocks = self._profile_system(carrier, root, level)
            residual[:, 1 + position] = values
            density, charge_slope = (n, charge_dn) if carrier.suffix == 'n' else (p, charge_dp)
            blocks += (*profile_blocks, -carrier.sign * area, -fraction * charge_slope * 2.0 * density)
        pinned = np.repeat(~self.free[:, None], 1 + self.count, axis=1)
        pinned[:, 0] = core.pinned[:, 0]
        residual[pinned] = 0.0
        delta, _ = core._linear_solve(core._layout_values(self.equilibrium_layout, blocks), self.equilibrium_layout,
                                      pinned.ravel(), -residual.ravel(), 1 + self.count)
        delta = np.where(pinned, 0.0, np.asarray(delta).reshape(residual.shape))
        return delta[:, 0], delta[:, 1:]

    def equilibrium_state(self, state):
        """The scaled equilibrium state (zero applied voltage) with the quantum potentials, from the classical one
        (header). RuntimeError without convergence."""
        core = self.core
        u = state[:, 0].copy()
        roots = [self._root(state[:, column]) for column in self.columns]
        levels = [self._level(carrier, u) for carrier in self.carriers]
        log = active_log()
        stream = core._iteration_stream('equilibrium') if log is not None else None
        try:
            roots = [self._profile(carrier, root, level) for carrier, root, level in zip(self.carriers, roots, levels)]
            for iteration in range(1, core.max_newton_iterations + 1):
                step, response = self._equilibrium_step(u, roots, levels)
                if not (np.all(np.isfinite(step)) and np.all(np.isfinite(response))):
                    break
                error = float(np.max(np.abs(step)))
                if log is not None:
                    log.add(stream, iteration, error)
                u = u + np.sign(step) * np.log1p(np.abs(step))
                for position, carrier in enumerate(self.carriers):
                    level = self._level(carrier, u)
                    root = roots[position]
                    if error <= _PREDICT_BELOW:
                        root = root * np.exp(response[:, position])
                    else:   # an upper solution again where the levels rise by more than the M-matrix margin 2 rho
                        rise = float(np.max(np.where(self.free, level - levels[position], 0.0)))
                        if rise > 1.0:
                            root = np.where(self.free, root * math.exp(0.5 * rise), root)
                    roots[position], levels[position] = self._profile(carrier, root, level), level
                if error <= core.tolerance:
                    (n, _), (p, _) = self._equilibrium_densities(u, roots)
                    return np.stack([u, n, p], axis=1)
        finally:
            core.release_kept_factors()
        raise RuntimeError(f'{core.label()}: the equilibrium with the density-gradient correction did not converge in '
                           f'{core.max_newton_iterations} Newton iterations (try a larger max_iterations or a finer '
                           'mesh at the insulators)')
