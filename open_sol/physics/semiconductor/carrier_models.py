"""Carrier and transport models of drift_diffusion (host numpy float64, no state): the band parameters per site
(effective densities of states, band offsets, dopant ionisation; homojunction or heterostructure band edges), the
Boltzmann / Fermi-Dirac statistics with incomplete ionisation (CarrierStatistics), the doping-dependent (Caughey-Thomas,
Arora, Masetti) and field-dependent (Caughey-Thomas high-field) mobilities, the impact ionisation coefficients
(Chynoweth / van Overstraeten-de Man, Okuto-Crowell) and the band-to-band tunnelling rate (Hurkx)."""
# Conventions. psi (u = psi / V_T) is the potential whose -q psi is the reference level of the bands: the conduction
# band edge is E_c = -q psi - k T theta_n and the valence band edge E_v = -q psi + k T theta_p (per site constants
# theta_n = band_n, theta_p = band_p), so with quasi-Fermi potentials phi_n, phi_p (energies -q phi)
#   eta_n = (E_Fn - E_c) / kT = u - phi_n / V_T + theta_n,   n = N_c F(eta_n),
#   eta_p = (E_v - E_Fp) / kT = phi_p / V_T - u + theta_p,   p = N_v F(eta_p),
# F = exp (Boltzmann) or F_1/2 (Fermi-Dirac, fermi_dirac.py). n_i^2 = N_c N_v exp(theta_n + theta_p) (the Boltzmann value;
# SRH and the D factor use it). Homojunction model ('intrinsic_density'): theta_n = ln(n_i / N_c), theta_p = ln(n_i / N_v),
# i.e. -q psi is the intrinsic level and a varying n_i shifts both bands by +-(k T / 2)-like log offsets (the historical
# drift_diffusion convention); with Boltzmann statistics and full ionisation N_c = N_v = n_i (no density of states
# needed). Band-edge model ('band_edges'): E_c = E_vac - chi, E_v = E_c - E_g with E_vac = -q psi + W_ref, i.e. theta_n =
# (chi - W_ref) / V_T, theta_p = (W_ref - chi - E_g) / V_T (energies in eV = volts): a heterojunction is a step in
# chi / E_g / N_c / N_v between sites, graded over the face (the Scharfetter-Gummel offset: continuous quasi-Fermi
# levels; the thermionic_emission feature replaces it on abrupt faces). With W_ref = the intrinsic work function chi +
# E_g / 2 + (V_T / 2) ln(N_c / N_v) of a material, -q psi is its intrinsic level (the homojunction meaning there).
# Electrons drift in u + theta_n + ln N_c + g_n and holes in u - theta_p - ln N_v - g_p (g = ln of the Fermi-Dirac
# degeneracy factor, 0 for Boltzmann): the Scharfetter-Gummel face term with these effective potentials carries exactly
# no current at a flat quasi-Fermi level, and J_n = -q mu n grad phi_n holds in the continuum (the generalised Einstein
# relation D / mu = V_T n / (N_c F_-1/2) is implied).
# Ionised donors N_D+ = N_D / (1 + g_D exp(dE_D / kT + eta_n)), acceptors N_A- = N_A / (1 + g_A exp(dE_A / kT + eta_p)):
# donor_log = ln g_D + dE_D / V_T, acceptor_log = ln g_A + dE_A / V_T per site.
# Local lattice temperature (bands['tau'] = T / T_ref per site, T_ref the temperature of the one scaling voltage V_T;
# None: uniform): kT is local in every line above, u and the quasi-Fermi potentials still scaled by the uniform V_T:
#   eta_n = (u - phi_n / V_T) / tau + theta_n,   eta_p = (phi_p / V_T - u) / tau + theta_p,   E_c = -q psi - kT theta_n.
# Currents: J_n = mu_n (n grad E_c + grad(n k T) - n k T grad ln N_c300) (N_c300: the 300 K density of states, i.e.
# material steps only) = mu_n n (grad E_Fn + k (5/2 - eta_n) grad T), the energy-independent mobility: thermopowers
# S_n = -(k / q) (5/2 - eta_n), S_p = +(k / q) (5/2 - eta_p) (with Fermi-Dirac statistics the 5/2 lacks its F_3/2 /
# F_1/2 factor). Scharfetter-Gummel form, exact for constant current and linear T along the face (tau_f: log mean):
#   S = c (n_lo tau_lo B(-d_n) - n_hi tau_hi B(d_n)),   d_n = D(u + tau theta_n) / tau_f + D ln N_c300 + D g_n,
#   S = c (p_lo tau_lo B(d_p) - p_hi tau_hi B(-d_p)),   d_p = D(u - tau theta_p) / tau_f - D ln N_v300 - D g_p
# (D: hi - lo), so offset_n / _p hold ln N_c300 / ln N_v300 and shift_n / _p = tau theta.
# Thermionic faces (DriftDiffusionCore._thermionic_sides) take the temperature of the side the carriers leave, electrons
#   S = v(T_lo) n_lo e^min(a_lo, 0) - v(T_hi) n_hi e^min(-a_hi, 0),
#   a_side = D(u + tau theta_n) / tau_side + D ln N_c300 + D g_n,   v(T) = A* T^2 / (q N_c(T)) (N_c of the barrier
# side's material), i.e. A* T_side^2 exp(-(E_top - E_Fn,side) / kT_side) each way; holes with -(E_v). A Schottky metal
# is a site at the equilibrium u = -Phi_B / V_T - tau theta_n of its own T (Phi_B a constant energy).
import math
from dataclasses import dataclass

import numpy as np

from ...core.constants import ELEMENTARY_CHARGE, HBAR, K_B
from .density_gradient import QUANTUM_MASS_ARRAYS
from .fermi_dirac import degeneracy_log, inverse_fermi_half
from .thermal_models import TEMPERATURE_LAW_ARRAYS, TEMPERATURE_LAW_UNSET

BOLTZMANN, FERMI_DIRAC = 'boltzmann', 'fermi_dirac'
STATISTICS_CHOICES = (BOLTZMANN, FERMI_DIRAC)
INTRINSIC_DENSITY, BAND_EDGES = 'intrinsic_density', 'band_edges'
BAND_MODEL_CHOICES = (INTRINSIC_DENSITY, BAND_EDGES)
# optional MaterialGrid arrays (drift_diffusion optional_material_schema): name -> default where a material leaves it
DENSITY_OF_STATES_ARRAYS = ('dos_conduction', 'dos_valence')
BAND_EDGE_ARRAYS = ('electron_affinity', 'band_gap')
IONIZATION_ENERGY_ARRAYS = ('donor_ionization_energy', 'acceptor_ionization_energy')
DEGENERACY_ARRAYS = ('donor_degeneracy', 'acceptor_degeneracy')
DEFAULT_DEGENERACY = {'donor_degeneracy': 2.0, 'acceptor_degeneracy': 4.0}
OPTIONAL_ARRAYS = (DENSITY_OF_STATES_ARRAYS + BAND_EDGE_ARRAYS + IONIZATION_ENERGY_ARRAYS + DEGENERACY_ARRAYS
                   + TEMPERATURE_LAW_ARRAYS + QUANTUM_MASS_ARRAYS)
OPTIONAL_ARRAY_DEFAULTS = {**DEFAULT_DEGENERACY, **TEMPERATURE_LAW_UNSET}   # the others 0
DEFAULT_REFERENCE_WORK_FUNCTION = 4.61   # eV: silicon's intrinsic work function chi + E_g / 2 + (V_T / 2) ln(N_c / N_v)
_EXP_LIMIT = 700.0   # exp argument clip (float64 overflow at 709.8)


@dataclass(frozen=True)
class CarrierModels:
    """Physics-wide carrier models (drift_diffusion settings statistics, incomplete_ionization, band_model,
    reference_work_function [eV])."""
    statistics: str = BOLTZMANN
    incomplete_ionization: bool = False
    band_model: str = INTRINSIC_DENSITY
    reference_work_function: float = DEFAULT_REFERENCE_WORK_FUNCTION

    def __post_init__(self):
        if self.statistics not in STATISTICS_CHOICES or self.band_model not in BAND_MODEL_CHOICES:
            raise ValueError(f'CarrierModels: statistics must be one of {STATISTICS_CHOICES} and band_model one of '
                             f'{BAND_MODEL_CHOICES}, got {self.statistics!r}, {self.band_model!r}')
        if not math.isfinite(self.reference_work_function):
            raise ValueError(f'CarrierModels: reference_work_function must be finite, got '
                             f'{self.reference_work_function!r}')

    @property
    def needs_densities_of_states(self) -> bool:
        """N_c and N_v enter (Fermi-Dirac, incomplete ionisation or band edges); else N_c = N_v = n_i."""
        return self.statistics == FERMI_DIRAC or self.incomplete_ionization or self.band_model == BAND_EDGES

    def required_arrays(self) -> tuple:
        """Optional material arrays every semiconductor cell must set under these models."""
        names = DENSITY_OF_STATES_ARRAYS if self.needs_densities_of_states else ()
        if self.band_model == BAND_EDGES:
            names += BAND_EDGE_ARRAYS
        if self.incomplete_ionization:
            names += IONIZATION_ENERGY_ARRAYS
        return names


def band_parameters(values, semiconductor, models, vt, label, absolute=False):
    """{'n_intrinsic', 'dos_n', 'dos_p', 'band_n', 'band_p', 'donor_log', 'acceptor_log'} per site (float64; the logs
    None without incomplete ionisation; off the semiconductor n_i 0, densities 1, bands 0) from the site values {material
    array: float64 per site, an unallocated optional array absent or None} at the thermal voltage vt [V] (scalar or per
    site); absolute: N_c, N_v also where the models do not need them (eta relative to the true band edges: thermopower,
    Peltier heat). ValueError (label() prefix) for a required array that is missing or not > 0 (energies: finite; band
    gaps > 0) on a semiconductor site."""
    semiconductor = np.asarray(semiconductor, dtype=bool)

    def required(name, positive=True):
        array = values.get(name)
        if array is None:
            raise ValueError(f'{label()}: the carrier models (statistics {models.statistics}, incomplete_ionization '
                             f'{models.incomplete_ionization}, band_model {models.band_model}'
                             f"{', thermoelectric terms' if absolute else ''}) need the material property "
                             f"'{name}' in every semiconductor cell; no material sets it")
        array = np.asarray(array, dtype=np.float64)
        selected = array[semiconductor]
        bad = ~np.isfinite(selected) | ((selected <= 0.0) if positive else False)
        if np.any(bad):
            raise ValueError(f"{label()}: material property '{name}' must be {'> 0' if positive else 'finite'} in every "
                             f'semiconductor cell (the carrier models read it); {int(np.count_nonzero(bad))} cell(s) '
                             'are not')
        return np.where(semiconductor, array, 1.0 if positive else 0.0)

    n_intrinsic = np.where(semiconductor, np.asarray(values['n_intrinsic'], dtype=np.float64), 0.0)
    if models.band_model == BAND_EDGES:
        dos_n, dos_p = required('dos_conduction'), required('dos_valence')
        affinity, gap = required('electron_affinity', positive=False), required('band_gap')
        reference = float(models.reference_work_function)
        band_n = np.where(semiconductor, (affinity - reference) / vt, 0.0)
        band_p = np.where(semiconductor, (reference - affinity - gap) / vt, 0.0)
        n_intrinsic = np.where(semiconductor, np.sqrt(dos_n * dos_p) * np.exp(0.5 * (band_n + band_p)), 0.0)
    elif models.needs_densities_of_states or absolute:
        dos_n, dos_p = required('dos_conduction'), required('dos_valence')
        safe = np.where(semiconductor, n_intrinsic, 1.0)
        band_n = np.where(semiconductor, np.log(safe / dos_n), 0.0)
        band_p = np.where(semiconductor, np.log(safe / dos_p), 0.0)
    else:   # Boltzmann, full ionisation: n = n_i e^u, p = n_i e^-u
        dos_n = dos_p = np.where(semiconductor, n_intrinsic, 1.0)
        band_n = band_p = np.zeros(n_intrinsic.shape)
    donor_log = acceptor_log = None
    if models.incomplete_ionization:
        donor_energy = required('donor_ionization_energy', positive=False)
        acceptor_energy = required('acceptor_ionization_energy', positive=False)
        degeneracy = {name: (np.full(n_intrinsic.shape, default) if values.get(name) is None
                             else np.asarray(values[name], dtype=np.float64))
                      for name, default in DEFAULT_DEGENERACY.items()}
        for name, array in degeneracy.items():
            if np.any(~(array[semiconductor] > 0.0)):
                raise ValueError(f"{label()}: material property '{name}' must be > 0 in every semiconductor cell")
        donor_log = np.where(semiconductor, np.log(degeneracy['donor_degeneracy']) + donor_energy / vt, 0.0)
        acceptor_log = np.where(semiconductor, np.log(degeneracy['acceptor_degeneracy']) + acceptor_energy / vt, 0.0)
    return {'n_intrinsic': n_intrinsic, 'dos_n': dos_n, 'dos_p': dos_p, 'band_n': band_n, 'band_p': band_p,
            'donor_log': donor_log, 'acceptor_log': acceptor_log}


def _logistic(z):
    """(s, s (1 - s)) of s = 1 / (1 + e^z), overflow-free."""
    s = np.exp(-np.logaddexp(0.0, z))
    return s, s * np.exp(-np.logaddexp(0.0, -z))


@dataclass
class CarrierTerms:
    """State-dependent statistics of one carrier state (scaled densities, per site; arrays 0 off the semiconductor):
    eta_n / eta_p, the degeneracy logs g_n / g_p and lam_n / lam_p = d g / d(scaled density) (None for Boltzmann),
    ionised donors / acceptors (scaled) and their derivatives d N_D+ / dn, d N_A- / dp (None with full ionisation). With
    the density-gradient correction (density_gradient.DensityGradient.attach) g_n / g_p hold g - lambda and
    potential_n / _p the quantum potentials lambda = Lambda / kT; eta_n / eta_p are relative to the shifted edges."""
    eta_n: np.ndarray
    eta_p: np.ndarray
    g_n: np.ndarray = None
    g_p: np.ndarray = None
    lam_n: np.ndarray = None
    lam_p: np.ndarray = None
    ionized_donors: np.ndarray = None
    ionized_acceptors: np.ndarray = None
    d_donors_dn: np.ndarray = None
    d_acceptors_dp: np.ndarray = None
    potential_n: np.ndarray = None
    potential_p: np.ndarray = None

    def degeneracy_product(self):
        """gamma_n gamma_p (n p = n_i^2 gamma_n gamma_p at equilibrium; x exp(-lambda_n - lambda_p) with quantum
        potentials), or None for Boltzmann."""
        if self.g_n is None:
            return None
        return np.exp(self.g_n + self.g_p)


class CarrierStatistics:
    """Statistics of one input set (scaled by `scale` [1/m^3]): per-site N_c, N_v, band offsets, dopants and their
    ionisation; evaluates carrier terms of a state, carriers of a potential at equilibrium and the neutral state."""

    def __init__(self, models, bands, donors, acceptors, semiconductor, scale, label):
        self.fermi = models.statistics == FERMI_DIRAC
        self.semiconductor = np.asarray(semiconductor, dtype=bool)
        self.scale = float(scale)
        self.label = label
        self.dos_n = bands['dos_n'] / self.scale
        self.dos_p = bands['dos_p'] / self.scale
        self.log_dos_n, self.log_dos_p = np.log(self.dos_n), np.log(self.dos_p)
        self.band_n, self.band_p = bands['band_n'], bands['band_p']
        self.donor_log, self.acceptor_log = bands['donor_log'], bands['acceptor_log']
        self.ionization = self.donor_log is not None
        self.donors = np.where(self.semiconductor, donors, 0.0) / self.scale
        self.acceptors = np.where(self.semiconductor, acceptors, 0.0) / self.scale
        # electron / hole effective potential offsets per site (the face offsets are their differences)
        self.tau = bands.get('tau')   # T / T_ref per site (1 off the semiconductor), None: uniform temperature
        if self.tau is None:
            self.offset_n = np.where(self.semiconductor, self.band_n + self.log_dos_n, 0.0)
            self.offset_p = np.where(self.semiconductor, self.band_p + self.log_dos_p, 0.0)
            self.shift_n = self.shift_p = None
        else:   # the T^1.5 of N_c, N_v is no material step (header: the thermopower)
            growth = bands['dos_growth_log']
            self.offset_n = np.where(self.semiconductor, self.log_dos_n - growth, 0.0)
            self.offset_p = np.where(self.semiconductor, self.log_dos_p - growth, 0.0)
            self.shift_n, self.shift_p = self.tau * self.band_n, self.tau * self.band_p

    def edge_shifts(self) -> tuple:
        """(E_c, E_v) offsets per site in units of V_T, E_c = -q psi - q V_T s_n, E_v = -q psi + q V_T s_p: theta, or
        tau theta with a local temperature."""
        return (self.band_n, self.band_p) if self.tau is None else (self.shift_n, self.shift_p)

    @property
    def trivial(self) -> bool:
        """Boltzmann with full ionisation: carrier terms are the classic ones (no per-iteration work)."""
        return not (self.fermi or self.ionization)

    def _eta_of_density(self, density, log_dos):
        """(eta, g, g') of a scaled density (semiconductor sites; others get the density of states, eta 0)."""
        semiconductor = self.semiconductor
        safe = np.where(semiconductor & (density > 0.0), density, np.exp(log_dos))
        log_value = np.log(safe) - log_dos
        if not self.fermi:
            return log_value, None, None
        eta = inverse_fermi_half(log_value)
        g, slope = degeneracy_log(eta)
        return eta, g, slope

    def terms(self, n, p) -> CarrierTerms:
        """CarrierTerms of the scaled state densities n, p (> 0 on the semiconductor)."""
        semiconductor = self.semiconductor
        eta_n, g_n, slope_n = self._eta_of_density(n, self.log_dos_n)
        eta_p, g_p, slope_p = self._eta_of_density(p, self.log_dos_p)
        terms = CarrierTerms(np.where(semiconductor, eta_n, 0.0), np.where(semiconductor, eta_p, 0.0))
        # d eta / d density = 1 / (density r), r = 1 + g' (Boltzmann r = 1)
        safe_n = np.where(semiconductor & (n > 0.0), n, 1.0)
        safe_p = np.where(semiconductor & (p > 0.0), p, 1.0)
        ratio_n = 1.0 if slope_n is None else 1.0 + slope_n
        ratio_p = 1.0 if slope_p is None else 1.0 + slope_p
        if self.fermi:
            terms.g_n, terms.g_p = np.where(semiconductor, g_n, 0.0), np.where(semiconductor, g_p, 0.0)
            # lam = d g / d density = g' d eta / d density
            terms.lam_n = np.where(semiconductor, slope_n / (ratio_n * safe_n), 0.0)
            terms.lam_p = np.where(semiconductor, slope_p / (ratio_p * safe_p), 0.0)
        if self.ionization:
            s_d, ds_d = _logistic(np.minimum(self.donor_log + eta_n, _EXP_LIMIT))
            s_a, ds_a = _logistic(np.minimum(self.acceptor_log + eta_p, _EXP_LIMIT))
            terms.ionized_donors = self.donors * s_d
            terms.ionized_acceptors = self.acceptors * s_a
            terms.d_donors_dn = np.where(semiconductor, -self.donors * ds_d / (ratio_n * safe_n), 0.0)
            terms.d_acceptors_dp = np.where(semiconductor, -self.acceptors * ds_a / (ratio_p * safe_p), 0.0)
        return terms

    def _density(self, eta, dos):
        """(density, d density / d eta) of eta: dos F(eta)."""
        if not self.fermi:
            value = dos * np.exp(np.minimum(eta, _EXP_LIMIT))
            return value, value
        g, slope = degeneracy_log(eta)
        value = dos * np.exp(np.minimum(eta + g, _EXP_LIMIT))
        return value, value * (1.0 + slope)

    def equilibrium(self, u):
        """At Fermi level 0 and potential u (scaled, per site): (n, p, charge = p - n + N_D+ - N_A-, d charge / du),
        0 off the semiconductor."""
        if self.tau is None:
            return self._equilibrium(u)
        n, p, charge, slope = self._equilibrium(u / self.tau)
        return n, p, charge, slope / self.tau

    def _equilibrium(self, u):
        """equilibrium of the potential in units of the local thermal voltage, u = psi / (k T / q)."""
        semiconductor = self.semiconductor
        eta_n = np.where(semiconductor, u + self.band_n, 0.0)
        eta_p = np.where(semiconductor, -u + self.band_p, 0.0)
        n, dn = self._density(eta_n, self.dos_n)
        p, dp = self._density(eta_p, self.dos_p)
        charge = p - n
        slope = -dp - dn
        if self.ionization:
            s_d, ds_d = _logistic(np.minimum(self.donor_log + eta_n, _EXP_LIMIT))
            s_a, ds_a = _logistic(np.minimum(self.acceptor_log + eta_p, _EXP_LIMIT))
            charge = charge + self.donors * s_d - self.acceptors * s_a
            slope = slope - self.donors * ds_d - self.acceptors * ds_a
        else:
            charge = charge + self.donors - self.acceptors
        zero = ~semiconductor
        return (np.where(zero, 0.0, n), np.where(zero, 0.0, p), np.where(zero, 0.0, charge),
                np.where(zero, 0.0, slope))

    def neutral(self, max_iterations=200):
        """(u, n, p) of local charge neutrality at Fermi level 0 per site (scaled; 0 off the semiconductor): closed form
        for Boltzmann with full ionisation, else a bracketed Newton on the monotone charge(u) from that guess;
        RuntimeError when it does not converge."""
        u, n, p = self._neutral(max_iterations)   # u in units of the local thermal voltage
        return (u if self.tau is None else u * self.tau), n, p

    def _neutral(self, max_iterations):
        semiconductor = self.semiconductor
        a = np.exp(self.band_n) * self.dos_n   # n = a e^u (Boltzmann)
        b = np.exp(self.band_p) * self.dos_p   # p = b e^-u
        n_i = np.sqrt(a * b)
        half = 0.5 * (self.donors - self.acceptors)
        u = np.arcsinh(half / n_i) + 0.5 * np.log(b / a)
        if self.trivial:
            root = np.sqrt(half * half + n_i * n_i)
            majority = root + np.abs(half)
            minority = n_i * n_i / majority
            n = np.where(half >= 0.0, majority, minority)
            p = np.where(half >= 0.0, minority, majority)
            return (np.where(semiconductor, u, 0.0), np.where(semiconductor, n, 0.0), np.where(semiconductor, p, 0.0))
        low, high = u - 100.0, u + 100.0   # charge(low) > 0 > charge(high): holes / electrons dominate
        for _ in range(max_iterations):
            _, _, charge, slope = self._equilibrium(u)
            high = np.where(charge < 0.0, u, high)
            low = np.where(charge > 0.0, u, low)
            step = np.where(slope < 0.0, -charge / np.where(slope < 0.0, slope, -1.0), 0.0)
            trial = u + step
            bisect = ~np.isfinite(trial) | (trial <= low) | (trial >= high) | (slope >= 0.0)
            new = np.where(bisect, 0.5 * (low + high), trial)
            change = np.abs(new - u)
            u = np.where(semiconductor, new, 0.0)
            if float(np.max(np.where(semiconductor, change / np.maximum(1.0, np.abs(u)), 0.0), initial=0.0)) <= 1e-14:
                n, p, _, _ = self._equilibrium(u)
                return u, n, p
        raise RuntimeError(f'{self.label()}: the charge-neutral equilibrium (incomplete ionisation / Fermi-Dirac '
                           f'statistics) did not converge in {max_iterations} iterations')

    def quasi_fermi(self, u, terms):
        """(phi_n, phi_p) / V_T per site of a state's potential and carrier terms: u - eta_n + theta_n, eta_p + u -
        theta_p (0 off the semiconductor; the eta and theta parts times tau with a local temperature); - lambda_n, +
        lambda_p with quantum potentials (uniform temperature only)."""
        semiconductor = self.semiconductor
        if terms.potential_n is not None:
            return (np.where(semiconductor, u - terms.eta_n + self.band_n - terms.potential_n, 0.0),
                    np.where(semiconductor, terms.eta_p + u - self.band_p + terms.potential_p, 0.0))
        if self.tau is None:
            return (np.where(semiconductor, u - terms.eta_n + self.band_n, 0.0),
                    np.where(semiconductor, terms.eta_p + u - self.band_p, 0.0))
        return (np.where(semiconductor, u - self.tau * (terms.eta_n - self.band_n), 0.0),
                np.where(semiconductor, u + self.tau * (terms.eta_p - self.band_p), 0.0))


# ---- mobility models ----
CAUGHEY_THOMAS, ARORA, MASETTI = 'caughey_thomas', 'arora', 'masetti'
DOPING_MOBILITY_MODELS = (CAUGHEY_THOMAS, ARORA, MASETTI)
# Caughey-Thomas defaults (silicon, 300 K): mu = mu_min + (mu_max - mu_min) / (1 + (N / N_ref)^alpha) [m^2/(V s), 1/m^3]
CAUGHEY_THOMAS_SILICON = {'electron': (0.00685, 0.1414, 9.2e22, 0.711), 'hole': (0.00449, 0.04705, 2.23e23, 0.719)}
# Arora, Hauser and Roulston 1982 (silicon): mu = mu_min tn^b1 + mu_d tn^b2 / (1 + (N / (N_ref tn^b3))^(alpha tn^b4)),
# tn = T / 300 K: (mu_min, mu_d, N_ref, alpha); exponents b1..b4 shared
ARORA_SILICON = {'electron': (0.0088, 0.1252, 1.26e23, 0.88), 'hole': (0.00543, 0.0407, 2.35e23, 0.88)}
ARORA_EXPONENTS = (-0.57, -2.33, 2.4, -0.146)
# Masetti, Severi and Solmi 1983 (silicon; As electrons, B holes): mu = mu_min1 exp(-P_c / N) + (mu_L - mu_min2) / (1 +
# (N / C_r)^alpha) - mu_1 / (1 + (C_s / N)^beta), mu_L = mu_max (T / 300 K)^-zeta: (mu_min1, mu_min2, mu_1, mu_max,
# P_c, C_r, C_s, alpha, beta, zeta)
MASETTI_SILICON = {'electron': (0.00522, 0.00522, 0.00434, 0.1417, 0.0, 9.68e22, 3.43e26, 0.68, 2.0, 2.5),
                   'hole': (0.00449, 0.0, 0.0029, 0.04705, 9.23e22, 2.23e23, 6.1e26, 0.719, 2.0, 2.2)}


def caughey_thomas_mobility(total_doping, mu_min, mu_max, n_ref, alpha):
    """mu_min + (mu_max - mu_min) / (1 + (N / N_ref)^alpha) of the total doping N = N_D + N_A [1/m^3]."""
    ratio = np.maximum(np.asarray(total_doping, dtype=np.float64), 0.0) / n_ref
    return mu_min + (mu_max - mu_min) / (1.0 + ratio ** alpha)


def doping_mobility(model, total_doping, temperature, carrier, coefficients=None):
    """Low-field mobility [m^2/(V s)] of one carrier ('electron' / 'hole') per site of the total doping N_D + N_A
    [1/m^3] at the lattice temperature [K] (scalar or per site): caughey_thomas (coefficients = (mu_min, mu_max, N_ref,
    alpha), 300 K values, no temperature scaling here: temperature_laws applies the material's power law to it), arora
    (silicon, temperature-scaled) or masetti (silicon; lattice term (T / 300 K)^-zeta)."""
    total = np.maximum(np.asarray(total_doping, dtype=np.float64), 0.0)
    if model == CAUGHEY_THOMAS:
        mu_min, mu_max, n_ref, alpha = coefficients or CAUGHEY_THOMAS_SILICON[carrier]
        return caughey_thomas_mobility(total, mu_min, mu_max, n_ref, alpha)
    reduced = (temperature if isinstance(temperature, np.ndarray) else float(temperature)) / 300.0
    if model == ARORA:
        mu_min, mu_d, n_ref, alpha = ARORA_SILICON[carrier]
        b1, b2, b3, b4 = ARORA_EXPONENTS
        return (mu_min * reduced ** b1
                + mu_d * reduced ** b2 / (1.0 + (total / (n_ref * reduced ** b3)) ** (alpha * reduced ** b4)))
    if model == MASETTI:
        mu_min1, mu_min2, mu_1, mu_max, p_c, c_r, c_s, alpha, beta, zeta = MASETTI_SILICON[carrier]
        lattice = mu_max * reduced ** -zeta
        positive = total > 0.0
        safe = np.where(positive, total, 1.0)
        clustering = np.where(positive, np.exp(-p_c / safe), 0.0 if p_c > 0.0 else 1.0)
        high = np.where(positive, mu_1 / (1.0 + (c_s / safe) ** beta), 0.0)
        return mu_min1 * clustering + (lattice - mu_min2) / (1.0 + (total / c_r) ** alpha) - high
    raise ValueError(f'doping_mobility: unknown model {model!r}; valid: {", ".join(DOPING_MOBILITY_MODELS)}')


def saturation_factor(x, beta):
    """(phi, d phi / dx) of the Caughey-Thomas high-field factor phi = (1 + x^beta)^(-1 / beta), x = mu0 E / v_sat >= 0,
    beta >= 1."""
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    power = x ** beta
    base = 1.0 + power
    phi = base ** (-1.0 / beta)
    return phi, -np.where(x > 0.0, power / np.where(x > 0.0, x, 1.0), 0.0) * phi / base


# ---- impact ionisation ----
VAN_OVERSTRAETEN, CHYNOWETH, OKUTO_CROWELL = 'van_overstraeten_de_man', 'chynoweth', 'okuto_crowell'
IMPACT_MODELS = (VAN_OVERSTRAETEN, CHYNOWETH, OKUTO_CROWELL)
# van Overstraeten and de Man 1970, silicon (electrons; holes the low-field branch E < 4e7 V/m): (a [1/m], b [V/m])
VAN_OVERSTRAETEN_SILICON = {'electron': (7.03e7, 1.231e8), 'hole': (1.582e8, 2.036e8)}
OPTICAL_PHONON_ENERGY = 0.063   # eV, the gamma(T) factor of van Overstraeten-de Man
# Okuto and Crowell 1975, silicon: alpha = a (1 + c (T - 300)) E exp(-(b (1 + d (T - 300)) / E)^2): (a [1/V], b
# [V/m], c [1/K], d [1/K])
OKUTO_CROWELL_SILICON = {'electron': (0.426, 4.81e7, 3.05e-4, 6.86e-4), 'hole': (0.243, 6.53e7, 5.35e-4, 5.67e-4)}


def impact_coefficients(model, temperature, carrier, a=None, b=None):
    """(a, b, field exponent k, exponent m) of alpha(E) = a E^k exp(-(b / E)^m) for one carrier at the lattice
    temperature [K]: van_overstraeten_de_man (Chynoweth with gamma(T) = tanh(E_op / 2 k 300 K) / tanh(E_op / 2 k T):
    a gamma, b gamma), chynoweth (a, b as given) or okuto_crowell (silicon, temperature-scaled); a, b None: the silicon
    values of the model (van Overstraeten-de Man for chynoweth). An array of temperatures gives arrays a, b."""
    local = isinstance(temperature, np.ndarray)
    temperature = temperature if local else float(temperature)
    if model in (VAN_OVERSTRAETEN, CHYNOWETH):
        default_a, default_b = VAN_OVERSTRAETEN_SILICON[carrier]
        a = default_a if a is None else float(a)
        b = default_b if b is None else float(b)
        if model == VAN_OVERSTRAETEN:
            thermal = 8.617333262e-5   # k_B [eV/K]
            gamma = (math.tanh(OPTICAL_PHONON_ENERGY / (2.0 * thermal * 300.0))
                     / (np if local else math).tanh(OPTICAL_PHONON_ENERGY / (2.0 * thermal * temperature)))
            a, b = a * gamma, b * gamma
        return a, b, 0.0, 1.0
    if model == OKUTO_CROWELL:
        a0, b0, c, d = OKUTO_CROWELL_SILICON[carrier]
        return a0 * (1.0 + c * (temperature - 300.0)), b0 * (1.0 + d * (temperature - 300.0)), 1.0, 2.0
    raise ValueError(f'impact_coefficients: unknown model {model!r}; valid: {", ".join(IMPACT_MODELS)}')


def ionization_rate(field, a, b, k, m):
    """(alpha, d alpha / dE) [1/m, 1/V] of alpha = a E^k exp(-(b / E)^m) at |E| = field >= 0 (0, derivative 0, where
    E = 0 or (b / E)^m exceeds the exp clip: below float64 there, never inf * 0)."""
    field = np.asarray(field, dtype=np.float64)
    positive = field > 0.0
    safe = np.where(positive, field, 1.0)
    with np.errstate(over='ignore'):
        exponent = (b / safe) ** m
    live = positive & (exponent < _EXP_LIMIT)
    exponent = np.where(live, exponent, 0.0)
    alpha = np.where(live, a * safe ** k * np.exp(-exponent), 0.0)
    return alpha, np.where(live, alpha * (k + m * exponent) / safe, 0.0)


# ---- band-to-band tunnelling ----
# Hurkx et al. 1992 (silicon): R = A D (E / 1 V/m)^P exp(-B / E), D = (n p - n_i^2 gamma) / ((n + n_i)(p + n_i)) (< 0
# under reverse bias: generation), A = 4e14 cm^-3 s^-1 at (E / 1 V/cm)^2.5 = 4e15 1/(m^3 s) at (E / 1 V/m)^2.5
HURKX_SILICON = (4e15, 1.9e9, 2.5)   # (A [1/(m^3 s)], B [V/m], P)


def tunneling_field_factor(field, b, power):
    """(h, dh / dE) of h = E^P exp(-B / E) at |E| = field >= 0 (0, derivative 0, where E = 0 or B / E exceeds the exp
    clip)."""
    field = np.asarray(field, dtype=np.float64)
    positive = field > 0.0
    safe = np.where(positive, field, 1.0)
    exponent = b / safe
    live = positive & (exponent < _EXP_LIMIT)
    exponent = np.where(live, exponent, 0.0)
    value = np.where(live, safe ** power * np.exp(-exponent), 0.0)
    return value, np.where(live, value * (power + exponent) / safe, 0.0)


# Kane local model: R = A D E^2 / sqrt(E_g) exp(-B E_g^1.5 / E) (E_g in eV, E in V/m), silicon A = 3.5e21 eV^0.5 cm^-1
# s^-1 V^-2 = 3.5e23 eV^0.5 m^-1 s^-1 V^-2, B = 2.25e7 V cm^-1 eV^-1.5 = 2.25e9 V m^-1 eV^-1.5, E_g 1.12 eV
HURKX_MODEL, KANE_MODEL = 'hurkx', 'kane'
TUNNELING_MODELS = (HURKX_MODEL, KANE_MODEL)
KANE_SILICON = (3.5e23, 2.25e9, 1.12)   # (A, B, E_g [eV])


def kane_tunneling_parameters(prefactor, field, band_gap):
    """(A', B', P) of the Kane model in the Hurkx form A' D (E / 1 V/m)^P exp(-B' / E): A' = A / sqrt(E_g), B' = B
    E_g^1.5, P = 2 (E_g in eV). ValueError for A < 0, B <= 0 or E_g <= 0."""
    values = (float(prefactor), float(field), float(band_gap))
    if not (all(math.isfinite(value) for value in values) and values[0] >= 0.0 and values[1] > 0.0
            and values[2] > 0.0):
        raise ValueError(f'kane_tunneling_parameters: needs A >= 0, B > 0 and E_g > 0, got {values}')
    return values[0] / math.sqrt(values[2]), values[1] * values[2] ** 1.5, 2.0


# ---- trap-assisted tunnelling ----
# Hurkx, Klaassen and Knuvers 1992: SRH with tau / (1 + Gamma), Gamma = 2 sqrt(3 pi) (E / F) exp((E / F)^2) the field
# enhancement of a mid-gap trap, F = sqrt(24 m* (kT)^3) / (q hbar) (3.7e7 V/m in silicon at 300 K with m* = 0.25 m_0).
# The closed form holds while the optimum tunnelling energy stays above the trap (E below a few F); its exp argument is
# clipped at _TRAP_EXP_LIMIT (derivative of the clipped part 0), far beyond where the model applies.
ELECTRON_MASS = 9.1093837015e-31   # [kg]
HURKX_TUNNELING_MASS = 0.25        # m* / m_0 of electrons and holes (Hurkx et al. 1992)
_TRAP_EXP_LIMIT = 200.0            # (E / F)^2 clip: Gamma ~1e88, tau / (1 + Gamma) stays a normal float64


def trap_tunneling_field(temperature, mass_ratio):
    """F_Gamma = sqrt(24 m* (kT)^3) / (q hbar) [V/m] at `temperature` [K] for m* = mass_ratio m_0 (arrays broadcast)."""
    thermal = K_B * (temperature if isinstance(temperature, np.ndarray) else float(temperature))
    return np.sqrt(24.0 * np.asarray(mass_ratio, dtype=np.float64) * ELECTRON_MASS * thermal ** 3) / (
        ELEMENTARY_CHARGE * HBAR)


def trap_tunneling_factor(field, reference):
    """(Gamma, dGamma / dE) of Gamma = 2 sqrt(3 pi) (E / F) exp((E / F)^2) at |E| = field >= 0, F = reference."""
    ratio = np.asarray(field, dtype=np.float64) / reference
    square = ratio * ratio
    live = square < _TRAP_EXP_LIMIT
    growth = np.exp(np.minimum(square, _TRAP_EXP_LIMIT))
    coefficient = 2.0 * math.sqrt(3.0 * math.pi)
    gamma = coefficient * ratio * growth
    return gamma, coefficient * growth * (1.0 + np.where(live, 2.0 * square, 0.0)) / reference
