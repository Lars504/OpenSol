"""Temperature of a superfluid film: the small temperature change of a wave as a third field of LinearFilm (entropy left
behind by the superflow, evaporation, heat into the substrate), its losses channel by channel, and the thermomechanical
potential of a film at rest on a surface that is not equally warm. Host numpy, scipy inside functions."""
# State. eta = h - d, phi (v_s = grad phi) and theta = T - T0 about a film at rest at one temperature T0 in equilibrium with
# its vapour. Per area the film has the mass rho h and the entropy S = rho h s(T) + S_s(T); the superflow carries mass at
# the chemical potential mu (per mass) and no entropy, the normal fluid stands still. d mu = F eta - s theta, F eta = f eta
# - (sigma / rho) lap eta. J = mass that evaporates per area and time, Q = J_E - mu J what it carries beyond mu J.
#   mass      rho eta_t = -div(j) - J,   j = rho_s d grad phi
#   superflow phi_t = -d mu = -F eta + s theta                                          (fountain term)
#   heat      dE = T dS + mu dm, with S_t = C theta_t / T0 + s rho eta_t:
#             C theta_t = T0 s div(j) - L* J - (G + 2 nu R) theta + div(kappa d grad theta) + q
#             superfluid that leaves takes no entropy along: what stays behind gets warmer.
# C = rho d c + C_s heat capacity per area: c per mass of the liquid, C_s = T0 dS_s/dT of its surface (thermal ripples,
# helium_data.surface_heat_capacity; 5 x the liquid at 0.3 K in 10 nm). S_s does not depend on h, so it enters nothing
# else as long as the wave leaves the area of the surface alone. Left out is T0 S_s x (growth of the area): on a surface
# of radius R it is S_s / (rho s) x 2 / R of the entropy term (S_s / (rho s) about 50 nm at 0.5 K, 120 nm at 0.3 K), on a
# wall that stretches alike. A specific heat typed by the user is all of C: C_s = 0.
# G [W/(m^2 K)] conductance to a substrate held at T0 (Kapitza), kappa conductivity along the film, q heat brought in
# [W/m^2]. No heat goes with the superflow, no viscosity of the clamped normal fluid.
#
# Evaporation (kinetic theory of an ideal, monatomic gas; Hertz-Knudsen). The gas far away stays a Maxwell gas at p0, T0;
# the film emits what it would absorb from a gas in equilibrium with it, p_eq(T, h) (beta: accommodation coefficient, the
# same for mass and energy): J = beta (p_eq / sqrt(2 pi R T) - p0 / sqrt(2 pi R T0)), energy 2 R T per emitted mass.
# With d ln p_eq = (F eta + L theta / T0) / (R T0) and nu = beta p0 / sqrt(2 pi R T0):
#   J = K (F eta + L* theta / T0),   K = nu / (R T0),   L* = L - R T0 / 2
#   Q = (L* + T0 s) J + 2 nu R theta                                                     (T0 s J: entropy of the lost mass)
# R = k_B / m4; L = latent heat of the FILM = bulk value - mu_0; p0 = p_sat(T0) exp(mu_0 / (R T0)) (mu_0 of the film part;
# the height dependence of the gas pressure, 5e-5 per cm at 1 K, is left out). Not in it: any change of pressure or
# temperature of the gas, a gas confined in a small cell, and the drift of the gas near the surface (Schrage):
#   The gas moves off with J, so beta J / 2 less condenses: K -> 2 K / (2 - beta) for a gas at T0. If the drifting gas
#   carries no heat (its temperature follows): J = (16 / 9) K (F eta + L theta / T0) at beta = 1, in general (16 / 9) /
#   (2 - beta). The damping by evaporation can thus be up to 1.8 times stronger where exchange is slow (damping ~ K); it
#   is weaker where exchange is fast (~ 1 / K).
# Onsager. Fluxes (J, Q) against the forces (d mu, theta / T0): J = a11 X1 + a12 X2, Q = a21 X1 + a22
# X2, X1 = F eta - s theta, X2 = theta / T0: a11 = K, a12 = a21 = K q*, a22 = K q*^2 + 2 nu R T0, q* = L* + T0 s:
# symmetric, determinant K 2 nu R T0 > 0.
#
# Second law. E2 = (1/2) int rho_s d v^2 + rho eta F eta + C theta^2 / T0 dA (>= 0) changes by
#   dE2/dt = -int J^2 / K + (G + 2 nu R) theta^2 / T0 + kappa d |grad theta|^2 / T0 dA = -T0 x (entropy produced) <= 0
# (the cross terms s theta div(j) and J L* theta / T0 cancel in pairs, by the symmetry above). exp(+j omega t): every mode
# has Im omega >= 0, and > 0 as soon as one of these terms acts on it. The weak form below keeps this exactly, because one
# mass matrix M serves all three equations: J_h = M^-1 (load of J).
#
# Weak form (linear.py: M = mass(1), L = stiffness(rho_s d), A; rate terms G_equation,field, K, L* per film part):
#   eta:    eta: -K A / rho          theta: -K L* / T0 M
#   phi:    theta: +rho s M
#   theta:  phi: -T0 s L             eta: -L* K A / rho        theta: -L*^2 K / T0 M - mass(G + 2 nu R) - stiffness(kappa d)
#   capacity mass(C). A must hold every other restoring term: this contributor runs last.
# Moving wall (linear.py "Moving wall": amplitudes a and rates v of the modes of the solid, B = B_f + B_s, C). The normal
# fluid and its entropy go with the wall, so only the superflow relative to it leaves heat behind, and the thickness changes
# by stretching without a change of s: S_t + S div u_t = ..
#   theta: v: +T0 s B_f,  a: -L* K C / rho        eta: a: -K C / rho        force on the solid: theta: +s B_s^T
#   (the wetted area that grows draws in entropy: the partner of the first, without which E2 is not conserved).
# With them dE2/dt is the same sum of squares, J / K = F eta + (C a) / rho + L* theta / T0; a loss factor of the solid adds
# (1/2) omega a^H Im(Ka) a (channel 'solid'). J takes no momentum from the solid (second order).
# Background flow v0 (linear.py: N): F eta gains w v0 . grad phi / rho (A eta -> A eta + N phi in J), and j gains w eta v0
# (L phi -> L phi + N^H eta in the entropy term). The change of rho_s with theta, which needs v0 != 0, is left out: at
# most 4e-5 of a half width with one vortex; it grows with the flow and was not tried for clusters.
# Flow over a moving wall (wall_flow.py: G, E, W). With H the energy of film, wall and flow and v = a_t,
#   H_eta = A eta + C a + N phi,   H_phi = L phi + N^H eta + G^H a,   H_a = C^T eta + Ka a + G phi,
#   rho M eta_t + B v = H_phi - J,   rho M phi_t - E v = -H_eta + s rho M theta,
#   Ma v_t + B^T phi_t + E^H eta_t + W v = -H_a + s B_s^T theta,
#   C theta_t = -T0 s (H_phi - B_f v) - L* J - ..,   J / K = (H_eta - E v) / rho + L* theta / T0.
# New are G^H a (superflow that a stretching wall takes from v0, its entropy stays) and -E v: what evaporates goes by
# the potential seen from the wall, d mu - v0 . u_t. The force on the solid has no new term. dE2/dt is again the sum of
# squares above, exactly in this weak form (E and W do no work).
# The system is unsymmetric (T is not scaled to its conjugate), real without any loss, complex with one.
#
# Plane wave exp(j omega t - j k x), F = f + sigma k^2 / rho, r = rho_s / rho:
#   j omega phi = -F eta + s theta
#   j omega rho eta = rho_s d k^2 phi - J
#   j omega C theta = -T0 s rho_s d k^2 phi - L* J - (G + 2 nu R + kappa d k^2) theta
# Limits: substrate or gas fast (theta -> 0): omega^2 = r d k^2 F, third sound. No exchange at all: omega^2 = r d k^2 (F +
# T0 s^2 rho / C); the second part is the speed (squared) of fifth sound. Evaporation so fast that J / K -> 0, heat
# capacity and gas conduction small beside the latent heat: omega^2 = r d k^2 F (1 + T0 s / L*)^2. The gas conducts in
# proportion to K:
# its share g = 2 (R T0 / L*)^2 of L*^2 K / T0 (a few %) stays however large K is, with L* (1 + g) for L* in that formula.
# Literature: K. R. Atkins, Phys. Rev. 113, 962 (1959) introduced third sound with temperature changes and evaporation;
# D. J. Bergman, Phys. Rev. 188, 370 (1969) and Phys. Rev. A 3, 2053 (1971) added the heat flow into substrate and gas,
# the mechanisms above. The forms here are derived, then compared:
#   Fast evaporation: the square (1 + T0 s / L)^2 stands in Donnelly and Barenghi, J. Phys. Chem. Ref. Data 27, 1217
#   (1998), eq. (5.1), and in arXiv:1808.03777, eq. (34). (Exchange driven by the temperature alone, as Atkins is quoted,
#   gives the first power: derived, his paper was not at hand.) They have L where L* stands
#   here: their gas carries no heat, this one stays at T0. No exchange: eq. (36) of the latter, the same.
#   Exchange: Bergman's coefficients, quoted there as eqs. (30), (31) (beta = 1, their J_0 = nu / 2), give the same L* =
#   L - R T0 / 2 and, at J = 0, the same 2 nu R; their mass flux is 2 K instead of K because it holds the drift above.
#
# Solid that warms with the wave (SolidImpedance): half space of conductivity K_s and heat capacity C_s per volume.
# Under theta exp(j omega t - j k x) its temperature goes as exp(-q z), q^2 = k^2 + j omega C_s / K_s, Re q > 0, and it
# takes the heat Y theta_s, Y = K_s q. In series with the boundary: G_eff = 1 / (1 / G + 1 / Y) in place of G, complex.
# |k| delta >> 1 (cold crystals and glasses, delta = sqrt(2 K_s / (omega C_s))): the heat spreads sideways, Y = K_s k;
# << 1: down only, Y = sqrt(j omega K_s C_s). k is that of the isothermal wave (dispersion_wavenumber) at Re omega and
# the local thickness. Re G_eff |theta|^2 / T0 is the loss in the boundary and in the solid; the heat stored in the
# solid is in no energy here. Right for a solid thicker than 1 / Re q in which heat diffuses (phonon mean free path << 1
# / Re q). G_eff depends on omega: a driven film is assembled at every frequency; resonances are found with G_eff at the
# target, then each is solved again with G_eff at its own complex omega until that settles (own_frequencies), exact in
# omega. On a vibrating solid k stays that of the film wave: for a joint mode that is mostly one of the solid the film's
# temperature varies over the longer scale of that vibration, its Y is then smaller (|k| delta >> 1) than the one used.
# A solid of finite size (FilmHeat.add_solid; light_heating): a fourth field Theta with C_s dTheta/dt = -K_s Theta + P^T
# M(G) (theta - P Theta), and G (theta - P Theta) in place of G theta in the film. The boundary then takes G theta*
# (theta - P Theta) / T0 from the wave: with it the loss table still adds up to 2 Im omega x (energy of the film).
# If that solid vibrates (modes U_j of rate v_j, wall_motion.py), b_j = int beta : eps(U_j) phi dV (beta = C : alpha,
# stress per kelvin) joins both: force b_j . Theta on mode j, heat -T0 b_j v_j into Theta (thermoelastic.py). The solid
# takes the power -v . b^T Theta from the wave; it stands in q_solid. Beside it the film feels the wall as before.
#
# Helium in inner corners (corners.py) leaves its heat T0 s rho a_t per length on the corner line, from where the film
# takes it (the surface has the area of the faces, the arc is a little shorter): theta = that heat / Y,
# Y = j omega rho c A + (per face) sqrt(kappa d X), X = G + 2 nu R + K q*^2 / T0 + j
# omega (C + rho T0 s^2 / f): exchange and heat capacity at even mu, which levels out at once over such short ways.
# The width sqrt(kappa d / |X|) is often below an element, 0 for kappa = 0: the elements then take the heat instead,
# with Y_h, that of an endless row of them (condensed to its ends a, b: Y_h^2 = a^2 - b^2). Beside the spring rho /
# (dA/dm) of a the heat is a spring rho x, x = j omega T0 s^2 rho / Y, so the mesh moves the wave by
#   delta omega = omega rho int |a|^2 (x - x_h) (1 + C x_h) / (1 + C x) ds / (4 E),   C = dA/dm, E = mean energy,
# which corner_heat_text judges. Waves around a post, 1.5 um elements, kappa 1e-5 W/(m K): Q 45 and 22643 Hz give 58 and
# 22689, with 0.1 um elements 60 and 22686. A rough number where delta omega / omega is above some %.
#
# Film at rest under a slowly varying temperature T(x) (a heated substrate): mu equal everywhere means -alpha / h^3 + V -
# int_T0^T s dT' = mu_0, the potential fountain_potential: thicker where it is warm. Mass that evaporates there and
# condenses at the cold places returns as superflow without friction; its small potential difference is left out.
# The waves on it have one temperature T_w, the mean of T(x) over the area of the film: T0 above is T_w for them, with the
# helium and the vapour (in equilibrium with the film) of T_w. A typed property is the same at every temperature.
#
# Conductance with T^3 (CUBIC, phonon radiation, heating.py): the flux is G (T^4 - T_s^4) / (4 T0^3), G its slope at the
# setting T0, so waves on a film at T_w have G (T_w / T0)^3. A solid warmer than the film by a little has (T_s / T0)^3 for
# its own part; the waves take that of the film for both, else the solid would not feel what the film feels.
import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from ...model.definition_quantum import noticed_heating
from . import helium_data
from .helium_data import SPECIFIC_GAS_CONSTANT
from .laws import NoFiniteFilm

TEMPERATURE = 'temperature'    # name of the field, its equation and the solver's source slot
SOLID_TEMPERATURE = 'solid_temperature'        # of FilmHeat.add_solid
CONSTANT, CUBIC = 'constant', 'cubic'          # law of a substrate_conductance with temperature
CHANNELS = ('evaporation', 'gas_conduction', 'substrate', 'film_conduction')
FRACTION_CHANGE = 0.01         # relative change of rho_s over the film's temperatures above which a warning follows
_REST = 1e-6                   # share of the loss below which what no channel explains counts as roundoff,
_NO_LOSS = 1e-11               # and the same as a share of omega x energy (1 / Q)
_GROUP = 1e-3                  # modes closer than this (relative) are solved together, with G_eff at their mean
_SETTLED = (1e-3, 1e-10)       # own_frequencies: change of omega against Im omega, against |omega|
_MAX_ROUNDS = 12
_LEFT_SETTLED = 1e-9           # left_vectors: relative change of a vector in a round
_SAME = 1e-9                   # relative: a mean temperature this near to the setting is the setting
CORNER_LOSS, CORNER_SHIFT = 0.05, 1e-3      # part of the loss, of the frequency that hangs on the mesh beside corners:
                                           # above them a warning follows


# ---- exchange with the vapour ----
@dataclass(frozen=True, eq=False)
class VapourExchange:
    """Coefficients of the header, numbers or (film parts,): mobility K [kg s/m^4], heat L* [J/kg], gas_conductance
    2 nu R [W/(m^2 K)]."""
    mobility: object
    heat: object
    gas_conductance: object


def vapour_exchange(temperature, latent_heat, saturated_pressure, accommodation=1.0, chemical_potential=0.0):
    """VapourExchange of a film with chemical potential mu_0 [m^2/s^2] (0: bulk liquid; a number or per film part) and its
    vapour at temperature [K]; latent_heat [J/kg] and saturated_pressure [Pa] of the bulk liquid."""
    for value, what in ((temperature, 'temperature'), (latent_heat, 'latent heat'),
                        (accommodation, 'accommodation coefficient')):
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError(f'superfluid film: evaporation needs a {what} > 0, got {value!r}')
    if not (math.isfinite(saturated_pressure) and saturated_pressure >= 0.0 and accommodation <= 1.0):
        raise ValueError(f'superfluid film: evaporation needs a vapour pressure >= 0 and an accommodation coefficient <= 1, '
                         f'got {saturated_pressure!r} Pa, {accommodation!r}')
    thermal = SPECIFIC_GAS_CONSTANT * temperature                                              # R T0
    potential = np.asarray(chemical_potential, dtype=np.float64)
    pressure = saturated_pressure * np.exp(potential / thermal)
    collisions = accommodation * pressure / math.sqrt(2.0 * math.pi * thermal)                 # nu [kg/(m^2 s)]
    return VapourExchange(mobility=collisions / thermal, heat=latent_heat - potential - 0.5 * thermal,
                          gas_conductance=2.0 * collisions * SPECIFIC_GAS_CONSTANT)


# ---- the solid under the waves ----
@dataclass(frozen=True)
class SolidImpedance:
    """Half space under the film: conductivity [W/(m K)], density [kg/m^3], specific_heat [J/(kg K)], all > 0 and at the
    temperature of the film."""
    conductivity: float
    density: float
    specific_heat: float

    def __post_init__(self):
        for name, value in vars(self).items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f'superfluid film: the solid under the film needs a {name} > 0, got {value!r}')

    def decay(self, omega, wavenumber) -> np.ndarray:
        """q [1/m] of the header at a complex omega [rad/s] and k [rad/m]."""
        diffusion = 1j * omega * self.density * self.specific_heat / self.conductivity
        return np.sqrt(np.asarray(wavenumber, dtype=np.float64) ** 2 + diffusion)

    def in_series(self, conductance, omega, wavenumber) -> np.ndarray:
        """G_eff [W/(m^2 K)] of a boundary conductance G on the solid."""
        admittance = self.conductivity * self.decay(omega, wavenumber)
        return conductance * admittance / (conductance + admittance)


# ---- the third field ----
class FilmHeat:
    """Adds the temperature change theta to a LinearFilm (module header) and splits the losses of its solutions. All
    other restoring terms and the background flow must be on the film already. temperature T0 [K] > 0, entropy s [J/(kg K)]
    and specific_heat c [J/(kg K)] of the liquid, surface_capacity C_s [J/(m^2 K)] of its surface; conductivity kappa
    [W/(m K)] along the film; conductance G [W/(m^2 K)] to the substrate (coefficient of the space, complex for
    SolidImpedance.in_series); exchange: VapourExchange or None (no evaporation)."""

    def __init__(self, film, temperature, *, entropy, specific_heat, surface_capacity=0.0, conductivity=0.0,
                 conductance=0.0, exchange=None):
        space = film.space
        self.film, self.temperature, self.entropy = film, float(temperature), float(entropy)
        self.specific_heat, self.conductivity = float(specific_heat), float(conductivity)
        self.surface_capacity = float(surface_capacity)
        self.conductance = conductance = space.at_quadrature(conductance)
        if not (self.temperature > 0.0 and self.entropy >= 0.0 and specific_heat > 0.0 and conductivity >= 0.0
                and surface_capacity >= 0.0 and (np.real(conductance) >= 0.0).all()):
            raise ValueError(f'{film.name}: a film temperature needs a temperature and a specific heat > 0, and an entropy, '
                             'conductivity, conductance and heat capacity of the surface >= 0')
        self._mass = space.mass(1.0)
        self.capacity = space.mass(film.density * specific_heat * film.thickness + surface_capacity)
        if film.corners is not None:                         # corners.py: as warm as the film beside them
            self.capacity = (self.capacity + film.density * specific_heat * film.corners.contents).tocsr()
        self._mobility = self._heat = np.zeros(space.n_dofs)                                   # K, L* per dof
        self.exchange = exchange
        self._conducting = {}                                                                  # channel -> its matrix
        self.transfer = self.expansion = None  # P, b of add_solid
        if exchange is not None:
            self._mobility, self._heat, gas = (
                np.broadcast_to(np.asarray(value, dtype=np.float64), (space.n_components,))[space.component_of_dof]
                for value in (exchange.mobility, exchange.heat, exchange.gas_conductance))
            self._conducting['gas_conduction'] = self._rows(self._mass, gas)
        if conductance.any():
            self._conducting['substrate'] = space.mass(conductance)
        if conductivity:
            self._conducting['film_conduction'] = space.stiffness(conductivity * film.thickness)
        self._add_terms()

    @property
    def surface_share(self) -> float:
        """Part of the heat capacity of the film at rest that is in its surface."""
        space, surface = self.film.space, self.surface_capacity
        liquid = float(space.integral(self.film.density * self.specific_heat * self.film.thickness))
        return surface * space.area / (liquid + surface * space.area)

    def _rows(self, matrix, factors):
        """matrix with row i x factors[i], on the space's pattern (equal factors over a film part: symmetry stays)."""
        return self.film.space.from_data(matrix.data * np.repeat(factors, np.diff(matrix.indptr)))

    def _add_terms(self) -> None:
        film, start, entropy = self.film, self.temperature, self.entropy
        film.add_field(TEMPERATURE, self.capacity, per_mass=start * entropy)
        film.add_rate_term('phi', TEMPERATURE, film.density * entropy * self._mass if film.corners is None else
                           entropy * film.grown_inertia)
        film.add_rate_term(TEMPERATURE, 'phi', -start * entropy * film.film_flux())
        flow, wall = film.flow, film.wall
        if wall is not None:
            film.add_wall_term(TEMPERATURE, 'solid_rate', start * entropy * wall.flowing)
            film.add_wall_term('solid_rate', TEMPERATURE, entropy * wall.stretched.T)
        if flow is not None:
            film.add_rate_term(TEMPERATURE, 'eta', -start * entropy * film.grown_flow.conj().T.tocsr())
            if wall is not None:
                film.add_wall_term(TEMPERATURE, 'solid', -start * entropy * film.wall_flow.stretched.conj().T)
        if self._mobility.any():
            mobility, heat = self._mobility, self._heat
            for field_name, force in (('eta', film.restoring_matrix), ('phi', flow)):
                if force is not None:
                    film.add_rate_term('eta', field_name, self._rows(force, -mobility / film.density))
                    film.add_rate_term(TEMPERATURE, field_name, self._rows(force, -mobility * heat / film.density))
            if wall is not None:
                lifted = mobility[:, None] / film.density * wall.lifted
                film.add_wall_term('eta', 'solid', -lifted)
                film.add_wall_term(TEMPERATURE, 'solid', -heat[:, None] * lifted)
                if flow is not None:
                    passed = mobility[:, None] / film.density * film.wall_flow.carried
                    film.add_wall_term('eta', 'solid_rate', passed)
                    film.add_wall_term(TEMPERATURE, 'solid_rate', heat[:, None] * passed)
            film.add_rate_term('eta', TEMPERATURE, self._rows(self._mass, -mobility * heat / start))
            film.add_rate_term(TEMPERATURE, TEMPERATURE, self._rows(self._mass, -mobility * heat ** 2 / start))
        for matrix in self._conducting.values():
            film.add_rate_term(TEMPERATURE, TEMPERATURE, -matrix)

    def add_solid(self, solid, transfer, expansion=None) -> None:
        """The solid under the film as a further field of the linear film (header): solid, a heat.harmonic_heat solid on
        the measure of the space; transfer: CSR P (film dofs, unknowns of the solid), P Theta = its temperature under
        each film dof; expansion: b (unknowns of the solid, modes of the wall) [N/K] of a solid that vibrates (None:
        without thermal expansion)."""
        boundary = self._conducting.get('substrate')
        if boundary is None or np.iscomplexobj(self.conductance):
            raise ValueError(f'{self.film.name}: heat between the film and a solid needs a conductance between both '
                             'that does not depend on the frequency')
        film, into = self.film, (transfer.T @ boundary).tocsr()
        film.add_field(SOLID_TEMPERATURE, solid.capacity, solid.held)
        film.add_rate_term(TEMPERATURE, SOLID_TEMPERATURE, (boundary @ transfer).tocsr())
        film.add_rate_term(SOLID_TEMPERATURE, TEMPERATURE, into)
        film.add_rate_term(SOLID_TEMPERATURE, SOLID_TEMPERATURE, -(into @ transfer + solid.stiffness).tocsr())
        self.transfer, self.expansion = transfer, expansion
        if expansion is not None:
            film.add_wall_term('solid_rate', SOLID_TEMPERATURE, expansion.T)
            film.add_wall_term(SOLID_TEMPERATURE, 'solid_rate', -self.temperature * expansion)

    def expansion_power(self, extra) -> complex:
        """[W] complex power that the vibration of a solid gives to its heat (real part: the time mean); 0 without."""
        if self.expansion is None:
            return 0.0
        return -0.5 * complex(np.vdot(1j * extra['solid_rate'], self.expansion.T @ extra[SOLID_TEMPERATURE]))

    def potential_sources(self, load) -> dict:
        """Sources (linear.py) of an oscillating potential mu per mass at the surface of the film, load (n_dofs,) =
        int rho mu N_i: it adds to d mu wherever that stands, in the superflow and in J (the symmetry of
        the coefficients needs both)."""
        condensed = -self._mobility / self.film.density * load
        return {'phi': -load, 'eta': condensed, TEMPERATURE: self._heat * condensed}

    def beneath(self, extra):
        """P Theta of the added fields of a wave; None while the solid stays at T0."""
        return None if self.transfer is None else self.transfer @ extra[SOLID_TEMPERATURE]

    def steady_rise(self, film_load, solid=None, transfer=None, solid_load=None, fed=False) -> tuple:
        """(theta (n_dofs,), Theta or None) [K] of the film at rest under steady heat [W] into film and solid
        (solid, transfer: as in add_solid). What evaporates condenses at the cold places and flows back without
        friction: d mu is the same on a whole film part and no part gains helium, so evaporation carries K q*^2 / T0 (theta -
        its mean over the part). fed: what evaporates comes in from elsewhere at d mu = 0, and it carries K q*^2 / T0
        theta."""
        import scipy.sparse
        from ...solvers.sparse_direct import factorize_host
        space, count = self.film.space, self.film.space.n_dofs
        carried = self._rows(self._mass, self._mobility * (self._heat + self.temperature * self.entropy) ** 2
                             / self.temperature)
        matrix = carried + sum(part for part in self._conducting.values())
        load, free = np.asarray(film_load, dtype=np.float64), ~space.held
        if solid is not None:
            across = self._conducting['substrate'] @ transfer
            matrix = scipy.sparse.bmat([[matrix, -across], [-across.T, transfer.T @ across + solid.stiffness]])
            load, free = np.concatenate([load, solid_load]), np.concatenate([free, ~solid.held])
        matrix = scipy.sparse.csr_matrix(matrix)
        idle = matrix.diagonal() <= 0.0                      # nothing takes heat from there
        if (load[idle] != 0.0).any():
            raise ValueError(f'{self.film.name}: part of the film is heated and nothing takes the heat away: it has no '
                             'steady temperature')
        free &= ~idle
        labels, parts = space.component_of_dof, space.n_components
        ones = np.zeros((count, parts))
        ones[np.arange(count), labels] = 1.0
        weights = self._mass @ ones                          # (dofs, parts): integrals over each part
        pull = np.zeros((len(load), parts))
        pull[:count] = carried @ ones
        levelled = self._mobility.any() and not fed
        factor = factorize_host(matrix[free][:, free].tocsr(), real=True)
        found = np.zeros((len(load), 1 + parts * levelled))
        for column, values in enumerate([load, *(pull.T if levelled else ())]):
            found[free, column] = factor.solve_host(values[free])
        rise = found[:, 0]
        if levelled:
            means = (weights / weights.sum(axis=0)).T @ found[:count]                               # (parts, 1 + parts)
            rise = rise + found[:, 1:] @ np.linalg.solve(np.eye(parts) - means[:, 1:], means[:, 0])
        return rise[:count], None if solid is None else rise[count:]

    # ---- solutions: peak phasors eta [m], phi_amplitude (the potential is j phi_amplitude) [m^2/s], temperature [K]; solid:
    # (a, v^) of a moving wall (FilmMode.extra 'solid', 'solid_rate'); corner: change of the helium in corners
    # ('corner') ----
    def _surface_force(self, eta, phi_amplitude, solid=None) -> np.ndarray:
        """Load of rho F eta, the Bernoulli term of a background flow and the lifted surface of a moving wall included."""
        force = self.film.restoring_matrix @ eta
        if solid is not None:
            force = force + self.film.wall.lifted @ solid[0]
        return force if self.film.flow is None else force + self.film.flow @ (1j * phi_amplitude)

    def _evaporation_force(self, eta, phi_amplitude, temperature, solid=None) -> np.ndarray:
        """Load of J / K = F eta + L* theta / T0, seen from a moving wall."""
        force = self._surface_force(eta, phi_amplitude, solid)
        if solid is not None and self.film.wall_flow is not None:
            force = force - self.film.wall_flow.carried @ (1j * solid[1])
        return (force / self.film.density
                + self._heat / self.temperature * (self._mass @ temperature))

    def evaporation_load(self, eta, phi_amplitude, temperature, solid=None) -> np.ndarray:
        """(n_dofs,) load of the evaporating mass flux J [kg/(m^2 s)]: at order 0 its sum is the mass lost per time."""
        return self._mobility * self._evaporation_force(eta, phi_amplitude, temperature, solid)

    def heat_loss_load(self, eta, phi_amplitude, temperature, solid=None) -> np.ndarray:
        """(n_dofs,) load of the heat [W/m^2] that leaves the film: L* J, gas and substrate."""
        load = self._heat * self.evaporation_load(eta, phi_amplitude, temperature, solid)
        for name in ('gas_conduction', 'substrate'):
            if name in self._conducting:
                load = load + self._conducting[name] @ temperature
        return load

    def energy(self, eta, phi_amplitude, temperature, solid=None, corner=None) -> tuple:
        """(film, thermal): time means of the two parts of E2 [J], flow and surface (with the energy of a vibrating
        solid and of the helium in corners), C theta^2 / T0."""
        if (corner is None) != (self.film.corners is None):
            raise ValueError(f'{self.film.name}: the energy of a wave needs its helium in the corners')
        potential = 1j * np.asarray(phi_amplitude)
        flux = self.film.film_flux() @ potential
        if self.film.flow is not None:
            flux = flux + self.film.flow.conj().T @ eta
            if corner is not None:
                flux = flux + self.film.corner_flow.conj().T @ corner
        film = (np.vdot(potential, flux) + np.vdot(eta, self._surface_force(eta, phi_amplitude, solid))).real
        if corner is not None:
            film += np.vdot(corner, self.film.corners.restoring @ corner).real
            if self.film.flow is not None:
                film += np.vdot(corner, self.film.corner_flow @ potential).real
        if solid is not None:
            wall, (amplitude, rate) = self.film.wall, solid
            film += (np.vdot(amplitude, wall.lifted.T @ eta + wall.stiffness @ amplitude)
                     + np.vdot(rate, wall.mass @ rate)).real
            if corner is not None:
                film += 2.0 * np.vdot(corner, wall.lifted_corners @ amplitude).real
            if self.film.wall_flow is not None:
                film += 2.0 * np.vdot(amplitude, self.film.wall_flow.stretched @ potential).real
        return 0.25 * float(film), 0.25 * float(np.vdot(temperature, self.capacity @ temperature).real) / self.temperature

    @cached_property
    def _mass_factor(self):
        """Factor of M on the free dofs."""
        from ...solvers.sparse_direct import factorize_host
        free = ~self.film.space.held
        return factorize_host(self._mass[free][:, free], real=True)

    def losses(self, eta, phi_amplitude, temperature, solid=None, beneath=None) -> dict:
        """Time mean of T0 x (entropy produced) [W] by channel (CHANNELS), 0.0 for one that is not there; beneath: that
        of the solid (method beneath), then 'substrate' is what the wave loses to it, < 0 where the solid heats the
        film."""
        powers = dict.fromkeys(CHANNELS, 0.0)
        if self._mobility.any():
            free = ~self.film.space.held
            force = self._evaporation_force(eta, phi_amplitude, temperature, solid)[free]
            local = self._mass_factor.solve_host(force)
            powers['evaporation'] = 0.5 * float(np.sum(self._mobility[free] * (np.conj(local) * force).real))
        for name, matrix in self._conducting.items():
            across = temperature if beneath is None or name != 'substrate' else temperature - beneath
            powers[name] = 0.5 * float(np.vdot(temperature, matrix @ across).real) / self.temperature
        return powers

    def solid_loss(self, omega, extra) -> float:
        """[W] time mean that a vibrating solid loses by its loss factor and to the heat of its strain."""
        amplitude = extra['solid']
        return (0.5 * omega * float(np.vdot(amplitude, self.film.wall.stiffness.imag @ amplitude).real)
                + self.expansion_power(extra).real)


# ---- the heat of helium in corners on a mesh ----
def _row_admittance(conduction, exchange, size, order) -> np.ndarray:
    """Y_h [W/(m K)] of the header at the end of an endless row of elements of a size [m]: conduction kappa d [W/K],
    exchange X [W/(m^2 K)]."""
    if order == 1:
        end, across = conduction / size + exchange * size / 3.0, -conduction / size + exchange * size / 6.0
    else:
        stiff, mass = conduction / (3.0 * size), exchange * size / 30.0
        middle, beside = 16.0 * stiff + 16.0 * mass, 2.0 * mass - 8.0 * stiff
        end = 7.0 * stiff + 4.0 * mass - beside ** 2 / middle
        across = stiff - mass - beside ** 2 / middle
    return np.sqrt((end - across) * (end + across))


def corner_mesh_shift(heat, held, restoring, omega, change, energy) -> tuple:
    """(delta omega (e,) [rad/s] of the header, width (e,), element size (e,) [m] beside each corner element of
    corners.CornerHelium) for a wave at omega [rad/s] with a (k,) and the mean energy [J]; restoring f (m, q)."""
    film, lines, start, entropy = heat.film, held.lines, heat.temperature, heat.entropy
    space, faces, density = film.space, lines.faces, film.density
    thickness, force, gone = (np.broadcast_to(values, space.weights.shape)[faces].mean(axis=2)
                              for values in (film.thickness, restoring, heat.conductance))
    if heat.exchange is not None:
        mobility, latent, gas = (np.broadcast_to(value, (space.n_components,))[space.component_of_element[faces]]
                                 for value in (heat.exchange.mobility, heat.exchange.heat,
                                               heat.exchange.gas_conductance))
        gone = gone + gas + mobility * (latent + start * entropy) ** 2 / start
    taken = gone + 1j * omega * (density * (heat.specific_heat * thickness + start * entropy ** 2 / force)
                                 + heat.surface_capacity)
    conduction = heat.conductivity * thickness
    if space.kind == 'outline':
        ends = space.dof_points[space.element_dofs[faces][..., :2]]
        size = np.linalg.norm(ends[:, :, 1] - ends[:, :, 0], axis=2)
    else:
        size = 2.0 * space.element_areas[faces] / lines.lengths[:, None]                   # height of the triangle
    own = 1j * omega * density * heat.specific_heat * held.fillet.area
    spring, on_mesh = (1j * omega * start * entropy ** 2 * density / (own + face.sum(axis=1)[:, None]) for face in (
        np.sqrt(conduction * taken), _row_admittance(conduction, taken, size, space.order)))
    give = held.fillet.compliance
    shift = (np.abs(lines.values(change)) ** 2 * (spring - on_mesh) * (1.0 + give * on_mesh) / (1.0 + give * spring)
             * lines.weights).sum(axis=1)
    widths = np.sqrt(conduction / np.abs(taken))
    worst = np.argmin(widths / size, axis=1)[:, None]
    return (omega * density / (4.0 * energy) * shift,
            *(np.take_along_axis(values, worst, axis=1)[:, 0] for values in (widths, size)))


def corner_heat_text(heat, held, restoring, omega, change, energy, loss_rate, driven=False) -> tuple:
    """(|delta omega| / omega, a warning where the heat of the helium in corners hangs on the mesh, '' else): header.
    loss_rate: Im omega [rad/s] of the wave, of a driven film that by heat alone."""
    if not (heat.entropy > 0.0 and energy > 0.0):
        return 0.0, ''
    shifts, widths, sizes = corner_mesh_shift(heat, held, restoring, omega, change, energy)
    shift, worst = shifts.sum(), int(np.argmax(np.abs(shifts)))
    lost = abs(shift.imag) > max(CORNER_LOSS * abs(loss_rate), _NO_LOSS * omega)
    moved = abs(shift.real) > CORNER_SHIFT * omega
    if not (lost or moved):
        return abs(shift) / omega, ''
    named = (['the loss by heat' if driven else 'its Q'] if lost else []) + (
        [f'{"the frequencies of resonances" if driven else "its frequency"} (by about '
         f'{100.0 * abs(shift.real) / omega:.2g} %)'] if moved else [])
    text = (f'at {omega / (2.0 * math.pi):.6g} Hz the heat of the helium in the inner corner near '
            f'{held.lines.place(worst)} leaves through the film beside it over a width of ')
    if heat.conductivity > 0.0:
        text += (f'{widths[worst]:.2g} m, the elements there measure {sizes[worst]:.2g} m: this wave hangs on the '
                 f'mesh, do not trust {" and ".join(named)}. Elements beside the corner no larger than that width '
                 'help, or a higher thermal_conductivity of film_temperature; more evaporation or '
                 'substrate_conductance does not')
    else:
        text += (f'0 (thermal_conductivity of film_temperature is 0), so over one element, {sizes[worst]:.2g} m: this '
                 f'wave hangs on the mesh, do not trust {" and ".join(named)}. A thermal_conductivity above 0 helps; '
                 'finer elements alone hardly do, more evaporation or substrate_conductance does not')
    return abs(shift) / omega, text


def mode_losses(heat, mode) -> dict:
    """Loss budget of a modes.FilmMode of FilmHeat's film: q_total, q_<channel>, q_other (linear damping and whatever else
    the film loses), thermal_share (part of the mean energy that sits in the heat capacity), temperature_per_thickness
    [K/m], largest against largest change; on a vibrating solid q_solid too (loss factor, heat of its strain).
    1 / q_total = sum of 1 / q_channel, from 2 Im omega x energy = sum of the powers."""
    wall = heat.film.wall
    fields = mode.eta, mode.phi_amplitude, mode.extra[TEMPERATURE]
    if wall is not None:
        fields += ((mode.extra['solid'], mode.extra['solid_rate']),)
    film, thermal = heat.energy(*fields, corner=mode.extra.get('corner'))
    powers = heat.losses(*fields, beneath=heat.beneath(mode.extra))
    if wall is not None:
        powers['solid'] = heat.solid_loss(mode.omega.real, mode.extra)
    total, explained = 2.0 * mode.omega.imag * (film + thermal), sum(powers.values())
    rest, stored = total - explained, mode.omega.real * (film + thermal)
    if abs(rest) <= _REST * (abs(total) + explained) + _NO_LOSS * stored:
        rest = 0.0

    def quality(power):
        return math.inf if power == 0.0 else stored / power
    return {'q_total': mode.q_factor, **{f'q_{name}': quality(power) for name, power in powers.items()},
            'q_other': quality(rest), 'thermal_share': thermal / (film + thermal),
            'temperature_per_thickness': float(np.abs(fields[2]).max())}


# ---- the thermal side of a film solver ----
class FilmHeatModel:
    """What the thermal features and a coupled heat physics give a film solver (`solver.film_heat`): filled when the model
    is built, read when the static thickness and the linear film are. temperature [K]: that of the waves; start [K]: T0
    of the setting, at which the gas and the source of the helium stay. They differ for a film at rest that a heat
    physics (inject) or light (light_rest) warms: rest_on."""

    def __init__(self, temperature):
        self.temperature = self.start = float(temperature)
        self.laws = []                         # f(T) of the features: set their values below to those at T [K]
        self.helium_at = None                  # f(T) -> solver.HeliumState, from the settings
        self.lifted = None                     # (film parts,) [m^2/s^2] mu of the filling - mu of a film that only the
                                               # gas supplies (light_rest); None: the film has that of the filling
        self.name = None                       # the film_temperature feature, None: waves at constant temperature
        self.entropy = self.specific_heat = None                 # of the liquid at T0, for the waves
        self.surface_capacity = 0.0            # [J/(m^2 K)] of its surface, 0 beside a typed specific heat
        self.typed_entropy = None              # an entropy typed in the feature; None: the table, for the film at rest too
        self.conductivity = 0.0
        self.vapour = None                     # (latent heat, saturated pressure, accommodation) of an evaporation feature
        # (bool per grid element, G [W/(m^2 K)] at `start`, SolidImpedance or None: held at T0, CONSTANT or CUBIC)
        self.conductances = []
        self.omega = None                      # [rad/s] G_eff is taken at; None: the target of the solver
        self.surface_temperature = None        # injected T [K] per mesh entity (nodes, then edges)
        self.heat = None                       # FilmHeat of the present linear film
        self.warming = None                    # warming.FilmWarming of the heat_signals of a run in time
        self._mode_heats = {}                  # FilmMode -> FilmHeat at its own omega (own_frequencies)

    def fountain_potential(self, solver, space):
        """-int_T0^T s dT' [m^2/s^2] at the quadrature points: SuperfluidFilmBase.add_static_potential."""
        if self.surface_temperature is None:
            return 0.0
        temperature = space.values_at_quadrature(self.surface_temperature[space.dof_entities])
        potential = -self._entropy_integral(temperature)
        return potential if self.lifted is None else potential + self.lifted[space.component_of_element][:, None]

    def blame(self, solver, error, amount) -> str:
        """'' or the sentence that names the heat where the film at rest was not found (error: laws.NoFiniteFilm or a
        RuntimeError of the iteration) because heat draws in helium without end: over a film part, or at a hot spot.
        amount: what solver._held_amount gives."""
        level = amount.get('chemical_potential')
        if self.surface_temperature is None or level is None:
            return ''
        space, wide = solver.static_space, isinstance(error, NoFiniteFilm)
        left = amount['potential'] - np.broadcast_to(level, (space.n_components,))[space.component_of_element][:, None]
        without = left - self.fountain_potential(solver, space)                      # both must be > 0 for a flat film
        if wide:
            area = space.component_sums(space.load(1.0))
            left, without = (space.component_sums(space.load(own)) / area for own in (left, without))
        if not ((left <= 0.0) & (without > 0.0)).any():
            return ''
        photons = 0.0 if solver.light_heating is None else solver.light_heating.photons_at_rest
        warmest = float(self.surface_temperature[space.dof_entities].max())
        heat, remedy = (f'the {photons:.4g} photons of steady_photons', (
            'fewer photons, or a solid or substrate_conductance that carries the heat off better. A film that no way '
            'along the solid leads to a cold place needs helium_supply gas')) if photons else (
            'the coupled heat physics', 'less heat, or a solid that carries it off better')
        return (f'. The cause is heat: {heat} would make the film {"" if wide else "at its hottest place "}'
                f'{warmest:.4g} K warm, against {self.start:.4g} K where its helium comes from. A film that warm draws '
                f'in helium without end (fountain effect), as this outweighs its height or pressure. Take {remedy}')

    def _entropy_integral(self, temperature):
        """int_T0^T s dT' [m^2/s^2]."""
        if self.typed_entropy is not None:
            return self.typed_entropy * (temperature - self.start)
        return helium_data.entropy_integral(temperature) - helium_data.entropy_integral(self.start)

    def take_rest(self, solver, temperature, surface_temperature=None, lifted=None) -> None:
        """The film at rest at the temperatures surface_temperature [K] (as inject) and its waves with the helium of
        `temperature` [K]; typed properties stay as they are."""
        self.temperature = float(temperature)
        for law in self.laws:
            law(self.temperature)
        if self.helium_at is not None:
            solver.helium = self.helium_at(self.temperature)
        self.surface_temperature, self.lifted = surface_temperature, lifted
        solver.invalidate()

    def rest_on(self, solver, values, lifted=None) -> None:
        """take_rest on the temperatures `values` [K] per mesh entity (as inject): the waves take the helium of their
        mean over the area of the film."""
        space = solver.static_space
        weights = space.load(1.0)
        mean = float(weights @ values[space.dof_entities] / weights.sum())
        self.take_rest(solver, self.start if abs(mean - self.start) <= _SAME * self.start else mean, values, lifted)

    def uneven_text(self, low, high) -> str:
        """What waves of one temperature get wrong on a film that is low to high [K] warm; '' where that is little."""
        mean = self.temperature
        away = max(high - mean, mean - low)
        if away <= noticed_heating(mean):
            return ''
        return (f'the film is {low:.4g} to {high:.4g} K warm, but its waves take the helium of {mean:.4g} K everywhere: '
                f'the entropy differs by up to about {3.0 * away / mean:.0%} from that, and frequency and damping are '
                'uncertain accordingly')

    def rest_messages(self, solver) -> list:
        """[(level, text)] about the waves of a film that a coupled heat physics warms; light_rest tells its own."""
        light = solver.light_heating
        if self.surface_temperature is None or light is not None and light.rest_numbers:
            return []
        local = self.surface_temperature[solver.static_space.dof_entities]
        low, high = float(local.min()), float(local.max())
        if max(abs(low - self.start), abs(high - self.start), abs(self.temperature - self.start)) <= 1e-6 * self.start:
            return []
        found = [('info', f'the heat physics makes the film {span(low, high)} K warm. Its waves have the temperature and '
                          f'the helium of {self.temperature:.6g} K, the mean over the film, not of the setting '
                          f'{self.start:.6g} K; typed properties of the helium stay as typed')]
        text = self.uneven_text(low, high)
        if text:
            found.append(('warning', f'{text}. Less heat, or a better conducting solid, makes it even'))
        return found

    def wave_potential(self, solver):
        """(film parts,) mu [m^2/s^2] of the film at rest against bulk helium at the temperature of the waves: what its
        vapour goes by."""
        potential = solver.profile.chemical_potential
        if self.lifted is not None:
            potential = potential - self.lifted
        return potential if self.temperature == self.start else potential + self._entropy_integral(self.temperature)

    def inject(self, solver, values) -> None:
        """T [K] at the mesh nodes, then the mesh edges, NaN where there is none: the temperature the film takes from its
        substrate (SuperfluidFilmBase.add_source_slot)."""
        values = np.array(values, dtype=np.float64)
        if self.surface_temperature is not None and np.array_equal(values, self.surface_temperature, equal_nan=True):
            return
        entities = solver.static_space.dof_entities
        if values.ndim != 1 or int(entities.max()) >= len(values):
            raise ValueError(f'{solver.label}: the injected temperature needs one value per mesh node and edge, got shape '
                             f'{values.shape}')
        local = values[entities]
        missing = int(np.isnan(local).sum())
        if missing:
            raise ValueError(f'{solver.label}: the heat physics has no single temperature at {missing} of the {len(local)} '
                             'film points (the solid under the film needs a thermal conductivity there, and no contact '
                             'layer on its surface)')
        if not (local.min() >= 0.0 and local.max() <= helium_data.T_MAX):
            raise ValueError(f'{solver.label}: the heat physics gives {local.min():.6g} to {local.max():.6g} K on the film; '
                             f'superfluid helium exists below {helium_data.T_MAX:g} K. Set T0 and the held temperatures of '
                             'the heat physics to those of the cold experiment, or lower the heat')
        self.rest_on(solver, values)

    def check_fraction(self, solver, film) -> None:
        """A run warning where the flow that brings evaporated helium back takes another superfluid fraction than that
        at the temperatures `film` [K]."""
        lowest, highest = float(film.min()), float(film.max())
        fractions = helium_data.superfluid_fraction(np.array([lowest, highest, self.temperature]))
        change = float(np.abs(fractions[:2] / fractions[2] - 1.0).max())
        if change > FRACTION_CHANGE:
            warm = f'{highest:.4g} K' if highest - lowest < 1e-3 else f'between {lowest:.4g} and {highest:.4g} K'
            solver.warn_once('film fraction', f'the film is {warm} warm: its superfluid fraction changes by up to '
                                              f'{change:.2g} (relative), but the return flow uses the value at '
                                              f'{self.temperature:.4g} K everywhere')

    def add_terms(self, solver, film) -> None:
        """The third field on a new linear film: SuperfluidFilmBase.add_linear_term."""
        exchange = None
        if self.vapour is not None:
            exchange = vapour_exchange(self.temperature, *self.vapour, chemical_potential=self.wave_potential(solver))
        conductance = 0.0
        for mask, value, solid, law in self.conductances:
            if law == CUBIC:
                value = value * (self.temperature / self.start) ** 3
            conductance = conductance + (value * solver.elements_in(mask) if solid is None else
                                         self._with_solid(solver, mask, value, solid))
        self.heat = FilmHeat(film, self.temperature, entropy=self.entropy, specific_heat=self.specific_heat,
                             surface_capacity=self.surface_capacity, conductivity=self.conductivity,
                             conductance=conductance, exchange=exchange)
    add_terms.runs_last = True                 # J holds the restoring terms and the flow of all other contributors

    # ---- a solid that warms with the wave ----
    @property
    def follows_frequency(self) -> bool:
        """Whether the terms of the film depend on omega."""
        return any(solid is not None for _, _, solid, _ in self.conductances)

    def at_frequency(self, omega) -> bool:
        """Take G_eff at omega [rad/s] from the next linear film on; True when the present one is out of date."""
        if not self.follows_frequency or omega == self.omega:
            return False
        self.omega = omega
        return True

    @contextmanager
    def aside(self):
        """Linear films built inside belong to somebody else: afterwards `heat` and `heat_of` are those of the
        solver's own film and its waves again."""
        kept = self.omega, self.heat, self._mode_heats
        try:
            yield
        finally:
            self.omega, self.heat, self._mode_heats = kept

    def heat_of(self, mode):
        """FilmHeat a FilmMode was solved with."""
        return self._mode_heats.get(mode, self.heat)

    def _with_solid(self, solver, mask, conductance, solid) -> np.ndarray:
        """(m, q) G_eff on the selected film elements, 0 elsewhere."""
        omega = 2.0 * math.pi * solver.target_frequency if self.omega is None else self.omega
        wavenumber, inside = solver.wavenumber(np.real(omega)), solver.elements_in(mask)
        reach = float((1.0 / solid.decay(omega, wavenumber).real[inside]).max(initial=0.0)) if np.real(omega) else 0.0
        size = _smallest_extent(solver, mask)
        if 2.0 * reach > size:
            solver.warn_once('solid depth', f'the temperature of the wave reaches {reach:.3g} m into the solid at '
                                            f'{np.real(omega) / (2.0 * math.pi):.6g} Hz, but the solid is only '
                                            f'{size:.3g} m '
                                            'thick at its thinnest: it is taken as a half space, so its warming is '
                                            'underestimated')
        return np.where(inside[:, None], solid.in_series(conductance, omega, wavenumber), 0.0)

    def own_frequencies(self, solver, modes) -> tuple:
        """The FilmModes solved with G_eff at the target, each solved again with G_eff at its own omega (header); as
        they are when nothing depends on omega."""
        self._mode_heats = {}
        if not (self.follows_frequency and modes):
            return modes
        return self.settled(solver, mode_groups(modes))

    def settled(self, solver, groups) -> tuple:
        """The FilmModes of `mode_groups`, in their order, each group solved again as an eigenspace of the linear film
        that solver.new_film() now gives (their `extra` holds all its fields)."""
        kept, refined = (self.omega, self.heat), []
        modes = [mode for group in groups for mode in group]
        try:
            for group in groups:
                if solver.search_report is not None:
                    solver.search_report.at(0.95 + 0.05 * len(refined) / len(modes),
                                            f'{len(refined)} of {len(modes)} solved again at their own '
                                            'frequency', always=True)
                found = self._settled(solver, group)
                self._mode_heats.update((mode, self.heat) for mode in found)
                refined += found
        finally:
            self.omega, self.heat = kept
        return tuple(refined)

    def _settled(self, solver, group) -> list:
        """Inverse iteration on the span of modes at almost one frequency, the film rebuilt at their mean omega."""
        from ...solvers.arpack_shift_invert import pattern_combination
        from ...solvers.sparse_direct import factorize_host
        from .modes import _mode
        omegas, vectors, system = np.array([mode.omega for mode in group]), None, None
        for _ in range(_MAX_ROUNDS):
            self.omega = complex(omegas.mean())
            if system is None or self.follows_frequency:
                system = solver.new_film().system
            if vectors is None:
                vectors = np.column_stack([_scaled(system, mode) for mode in group])
            shift = self.omega * (1.0 + 1e-6)                  # beside the eigenvalue: the factor stays regular
            factor = factorize_host(pattern_combination([system.stiffness, system.capacity], [1.0, -shift]))

            def apply(block):
                return np.column_stack([factor.solve_host(column) for column in (system.capacity @ block).T])
            basis, _ = np.linalg.qr(apply(vectors))
            inverse, mixing = np.linalg.eig(basis.conj().T @ apply(basis))
            before, omegas, vectors = omegas, shift + 1.0 / inverse, basis @ mixing
            change = float(np.abs(np.sort_complex(omegas) - np.sort_complex(before)).max())
            if not (omegas.real > 0.0).all():
                break
            if change <= _SETTLED[0] * float(np.abs(omegas.imag).min()) + _SETTLED[1] * abs(self.omega):
                return [_mode(system, omega, vector) for omega, vector in zip(omegas, vectors.T)]
        raise RuntimeError(f'{solver.label}: the wave at {group[0].frequency:.6g} Hz does not settle on a frequency '
                           'with the warming of the solid at that frequency; move target_frequency closer to it')


def left_vectors(system, group) -> np.ndarray:
    """(n, k) scaled left vectors l of the FilmModes z in one of `mode_groups` of a FilmSystem: l_i . (K - omega_i B)
    = 0 and l_i . B z_j = delta_ij (no conjugates). Inverse iteration on the transposed pencil from the conjugate waves,
    which they are without losses."""
    from ...solvers.arpack_shift_invert import pattern_combination
    from ...solvers.sparse_direct import factorize_host
    waves, omegas = np.column_stack([_scaled(system, mode) for mode in group]), [mode.omega for mode in group]
    image, back = system.capacity @ waves, system.capacity.T.tocsr()

    def iterated(shift, chosen):
        """The vectors of the waves `chosen` with one factor beside their frequency; None where that does not settle."""
        # the pencil itself, solved transposed: factors of its transpose fill up ten times more
        factor = factorize_host(pattern_combination([system.stiffness, system.capacity],
                                                    [1.0, -complex(shift) * (1.0 + 1e-6)]))
        vectors, before = np.conj(waves[:, chosen]), None
        for _ in range(_MAX_ROUNDS):
            vectors = factor.solve_host_block(back @ vectors, transpose=True)
            vectors = vectors @ np.linalg.inv(image[:, chosen].T @ vectors)
            if before is not None and (np.linalg.norm(vectors - before, axis=0)
                                       <= _LEFT_SETTLED * np.linalg.norm(vectors, axis=0)).all():
                return vectors
            before = vectors
        return None
    together = iterated(np.mean(omegas), list(range(len(group))))
    if together is not None:
        return together
    single = [iterated(omega, [number]) for number, omega in enumerate(omegas)]
    if any(found is None for found in single):
        raise RuntimeError(f'{system.film.name}: the waves near {group[0].frequency:.6g} Hz lie too close together to '
                           'tell how light pushes each of them in this flow; ask for another target_frequency')
    return np.column_stack(single)


def mode_groups(modes) -> list:
    """Lists of the FilmModes that lie together (_GROUP), ascending in frequency."""
    groups = []
    for mode in sorted(modes, key=lambda entry: entry.omega.real):
        if groups and abs(mode.omega - groups[-1][-1].omega) <= _GROUP * abs(mode.omega):
            groups[-1].append(mode)
        else:
            groups.append([mode])
    return groups


def span(low, high) -> str:
    return f'{low:.6g}' if high - low <= 1e-6 * high else f'{low:.6g} to {high:.6g}'


def _smallest_extent(solver, mask) -> float:
    """[m] shortest side of the box around the selected solid; inf for a film on a plane, whose solid is not drawn."""
    if solver.static_space.kind not in ('outline', 'surface'):
        return math.inf
    mesh = solver.domain.mesh
    corners = mesh.triangles if solver.static_space.kind == 'outline' else mesh.tets
    points = mesh.points[np.unique(corners[solver._window_values(mask).astype(bool)])]
    return float(np.ptp(points, axis=0).min())


def _scaled(system, mode) -> np.ndarray:
    """Scaled vector of a FilmMode in a FilmSystem of the same fields."""
    values, vector = {'phi': mode.phi_amplitude, 'eta': mode.eta, **mode.extra}, np.zeros(system.size, dtype=np.complex128)
    if 'corner' in values:
        values['eta'] = np.concatenate([values['eta'], values['corner']])
    for name, part in {**system.slices, **system.solid_slices}.items():
        vector[part] = values[name][system.free[name]] if name in system.free else values[name]
    return vector / system.scale


class LossRecord:
    """Rows of the loss table: per resonance (a mode observer) or per driven frequency (a solver record)."""

    def __init__(self):
        self.modes, self.driven = [], []       # [(resonance number, frequency, mode_losses)], [(frequency, W, W, powers)]
        self.surface_share = 0.0               # FilmHeat.surface_share of the film

    def observe(self, solver, eigen_solve) -> None:
        model = solver.film_heat
        self.surface_share = model.heat.surface_share
        self.modes = [(resonance.number, resonance.frequency,
                       mode_losses(model.heat_of(resonance.mode), resonance.mode))
                      for resonance in eigen_solve.resonances]

    def reset(self) -> None:
        self.modes, self.driven = [], []

    def sample(self, solver, response) -> None:
        heat, fields = solver.film_heat.heat, (response.eta, response.phi_amplitude, response.extra[TEMPERATURE])
        solid = None if heat.film.wall is None else (response.extra['solid'], response.extra['solid_rate'])
        self.surface_share = heat.surface_share
        powers = heat.losses(*fields, solid, beneath=heat.beneath(response.extra))
        if solid is not None:
            powers['solid'] = heat.solid_loss(response.omega, response.extra)
        self.driven.append((response.omega / (2.0 * math.pi),
                            *heat.energy(*fields, solid, corner=response.extra.get('corner')), powers))
