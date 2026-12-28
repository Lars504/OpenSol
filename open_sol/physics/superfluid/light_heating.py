"""Absorbed light that heats the solid and the film and so pushes the film waves ("photothermal back-action"): the solid
as a further field of the linear film, the force of the heat on every wave against radiation pressure, the onset of
self-oscillation and the closed loop light -> heat -> wave -> light in a driven response (host numpy)."""
# Signs: exp(+j omega t), Im omega > 0 decays; Delta = omega_L - omega_c (red < 0).
#
# Loop. A wave x moves the resonance by d omega_c = w . eta (w: load of optics.pull_density, closed form), which changes
# the photon number by dn = n chi(omega) d omega_c, chi = 2 Delta / ((kappa / 2 + j omega)^2 + Delta^2). A photon pushes
# with b = b_rp + P b_q, P = hbar omega_L kappa_abs [W]: radiation pressure and the heat of 1 W. With the film and the
# solid in one pencil (K - omega B) x = b dn, H(omega) = w . (K - omega B)^-1 b, a wave with light solves 1 = n chi H.
#
# Radiation pressure is the potential mu = hbar pull / rho per photon at the surface of the film, so it adds to d mu
# wherever that stands: in the superflow and in the evaporation J = K (F eta + mu + L* theta / T0). thermal.py has the
# coefficients of J symmetric only together with the second place (relative weight 1 / Q of a wave).
#
# One wave, weak light: d omega_k = n chi g0^2 (1 + zeta_k), zeta = l . P b_q / l . b_rp with l the left vector of the
# wave. The film equations with the solid are symmetric in (eta, j phi, theta / T0) up to signs (Onsager), so l is the
# wave itself, without a complex conjugate, and
#   zeta_k = -j omega_L kappa_abs f (q . theta_k) / (T0 omega_k (w . eta_k)),
# q . theta = int (heat of 1 W) x temperature of the wave in film and solid, f = whole body / drawn part (photons and W
# count the whole body, integrals the drawn part). No further solve.
#
# Flow v0 (vortices, persistent currents). Onsager's symmetry then holds between v0 and -v0: l is the wave of the same
# omega in the reversed flow, on an outline that of order -m. Around an axis both turn at once and v0 grad phi is what
# it was: N is imaginary, K and B stay symmetric at fixed m and l is still the wave itself, exactly. The wave against
# the light is that of order m in -v0, with a zeta of its own (`opposite_waves`). On a plane and on 3D faces N is
# real and the wave itself would be wrong in the first order of v0: l comes from one solve with the transposed pencil
# at the omega known (thermal.left_vectors), waves at one frequency together, and zeta_k = l . P b_q / l . b_rp.
# What heat has to do with v0 is all in thermal.py: the superflow carries mass w eta v0 but no entropy, so the heat of a
# spot stays where the normal fluid is, over the solid at rest (a Doppler shift moves eta and phi, not theta), and J
# feels v0 grad phi. Boundary and solid get no further term. Without friction v0 makes no heat at rest. Left out as
# there: rho_s changes with theta, which pushes by theta (d rho_s / dT) v0^2 / 2 and moves the mass theta d (d rho_s /
# dT) v0. The steady rise per photon is that without v0.
#
# Resonance that moves with the temperature too (index_per_kelvin = dn/dT of the solids): d omega_c = w . eta + o .
# Theta. The wave is then read by both, 1 + zeta -> (1 + zeta) (1 + o . Theta_k / w . eta_k). The answer of Theta to the
# light without any wave, P o . (K - omega B)^-1 b_q far from every wave, is no wave: only the driven response has it.
#
# The solid belongs to the waves, with light or without: they are found with the solid at T0 and then solved again on
# the larger pencil (FilmHeatModel.settled). Their frequency and Q are those of the film on a solid that warms.
# Azimuthal order m >= 1: the solid warms at that order (HarmonicHeat), a solid of one temperature not at all. Light
# that runs one way around the axis gives such waves no net force and no net heat (zeta = 0). Counter-propagating light
# a_+, a_- (optics.py, absorbed_light.py headers) pushes and heats with one pattern 2 Re(conj(a_+) a_- exp(+2 j M phi))
# times
#   hbar pull_density_x / rho   and   hbar omega_L kappa_abs q_x,
# so zeta is the formula above with w_x and q_x (E_phi^2 with a minus sign in both). The wave itself is again the left
# vector: the equations of order m are symmetric in (r, z) at fixed m, in a flow around the axis too. The wave with the
# light is driven by conj(a_-) a_+, the one against it by a_- conj(a_+), each at +omega: without a flow both have this
# one zeta.
#
# Solid that vibrates under the film (joint modes): Theta also pushes the solid by thermal expansion and the strain
# makes heat in it (FilmHeat.add_solid, expansion). Both keep the symmetry, so zeta is the formula above with the Theta
# that the joint mode makes, thermoelastic heat included, and with the pull of film and solid together: w . eta + sum_j
# a_j G_j, the d omega_c behind the joint g0 (optomechanics.py). Limits: no expansion, the film alone; no film, zeta =
# -omega_L kappa_abs b^T (K_T + j omega C_T)^-1 q / g_om of mechanics/photothermal.py. The solid's modes are found
# without heat and heat joins them in this pencil: exact within the span of the modes. Left out is what heat does to
# modes that are not in the list, of the relative order (power between strain and heat) / (omega E) in frequency, 1 / Q
# and zeta (`_strength`, in the notes).
#
# Driven (light_drive): laser power P0 (1 + m cos omega t). x = x0 + dn x1, x0 the answer to the other drives, x1 to one
# photon:
#   dn = n (m T(omega) + chi w . x0) / (1 - n chi H),
#   T = ((kappa / 2) (kappa / 2 + j omega) + Delta^2) / ((kappa / 2 + j omega)^2 + Delta^2),
# both with one factorisation. n chi H is the loop gain; the light holds the wave in a steady response only while no
# zero of 1 - n chi H lies at Im omega < 0.
#
# Mean heating (light of one direction, order 0 for waves of any order). n P b_q also warms film and solid steadily.
# That is reported (FilmHeat.steady_rise); the waves are those at T0. With steady_photons the film at rest is that under
# so many photons (light_rest.py) and every linear quantity above is taken there, the solids of all orders built on the
# warm heat physics, heating_per_photon too: the rise by one photon more. n counts the driven light wave where light
# runs both ways: that against it is only what the waves scatter. A vibrating solid keeps the modes, the stiffness and
# the expansion b it had before this heat; T0 of its heat -T0 b v is that of the film. Its steady expansion is left out
# (`_steady_expansion` says how large it is).
import math
from dataclasses import replace

import numpy as np

from ...core.constants import HBAR
from ...model.definition_quantum import heating_warning, noticed_heating, onset_heating
from ..heat.harmonic_heat import HeatForce, LumpedSolid
from ..em3d.absorbed_light import absorption_rate
from . import helium_data
from .absorbed_light import absorbed_light, index_weight, surface_pattern
from .light_rest import NO_SOLID
from .optics import pull_density
from .thermal import SOLID_TEMPERATURE, TEMPERATURE, left_vectors, mode_groups
from .warm_solid import WAVES, WarmSolid

SOLID, FILM = 'solid', 'film'                  # surface_heat_to
REST, IN_TIME = 'rest', 'time'                 # uses of `refuse` besides WAVES: steady_photons, a run in time
NOT_IN_A_FLOW = {                              # use -> what is not known with vortices or a steady flow
    REST: 'the film at rest under steady_photons',
    IN_TIME: 'a run in time with heat of light'}
_IMAGINARY = 1e-12                             # real part / size of N up to which the wave is its own left vector
_DARK = 1e-6                   # |w . eta| / (|w| . |eta|) up to which light does not see a wave (round-off)
_NO_PUSH = 1e-3                # force of the heat / radiation pressure below which a typed solid does nothing
_NOTICED_STRESS = 0.01         # share of a frequency that heated, held bodies change by, from which it is a warning
CLOSE_WAVES = 0.2              # shift by the light / distance to the next wave above which one wave alone is no model
SPEED_OF_SOUND = 4.0e3         # [m/s] transverse, of glass and silicon within 40 %: only for a free path in a warning
_LITTLE_HEAT = 0.01            # force of the heat / radiation pressure up to which a table without it says nothing
_TWO_PI = 2.0 * math.pi


def photon_response(omega, kappa, detuning) -> complex:
    """chi(omega) [s] of the header (rad/s)."""
    return 2.0 * detuning / ((0.5 * kappa + 1j * omega) ** 2 + detuning ** 2)


def modulation_response(omega, kappa, detuning) -> complex:
    """T(omega): relative change of the photon number / of the laser power (header)."""
    half = 0.5 * kappa
    return (half * (half + 1j * omega) + detuning ** 2) / ((half + 1j * omega) ** 2 + detuning ** 2)


def not_with(solver, use=WAVES) -> str:
    """Why this film cannot have a light_heating for a `use`, as a sentence; '' when it can."""
    if use in NOT_IN_A_FLOW and solver.vortices is not None:
        return f'{NOT_IN_A_FLOW[use]} is not known with vortices or a steady flow, so it is missing here'
    if solver.filled is not None or solver.holes is not None:
        return 'light_heating does not work with holes full of helium, so it is missing here'
    return ''


def heat_left_out(coupling, solver, optical, samples, modes, pulls, rates):
    """[] or [(level, text)] for the table of `coupling` in a film without light_heating: how hard the heat of the
    absorbed light would push the FilmMode with the largest of `rates` [Hz], at most, against radiation pressure. None:
    not estimated.
    pulls: complex w . eta [rad/s/m] per mode in the closed form. zeta of the header with all heat handed to the film
    where the light is; without film_temperature the wave that keeps its heat, theta / T0 = s rho eta / C."""
    if not modes or not np.any(rates) or solver.film_heat is None:
        return None
    number = int(np.argmax(np.abs(rates)))
    mode, start, helium = modes[number], solver.film_heat.temperature, solver.helium
    rate = None if samples.is_typed else absorption_rate(optical, coupling.optical_mode)
    known = rate is not None
    if known and not rate > 0.0:
        return None
    if TEMPERATURE in mode.extra:
        change = mode.extra[TEMPERATURE] / start
    elif start > 0.0:
        capacity = (helium.density * helium_data.specific_heat(start) * float(solver.profile.thickness.mean())
                    + helium_data.surface_heat_capacity(start))
        change = helium_data.entropy(start) * helium.density / capacity * mode.eta
    else:
        return None                            # helium without entropy
    pattern = surface_pattern(samples, coupling.scattering != 'forward')
    met = np.sum(pattern * (solver.static_space.sampling_matrix(samples.facets, samples.reference)
                            @ change).reshape(pattern.shape))
    per_rate = samples.omega * float(abs(met) / abs(mode.omega * pulls[number]))
    ratio = per_rate * (rate if known else samples.kappa)
    if not ratio > _LITTLE_HEAT:
        return []
    if known:
        size = (f'the solid absorbs {rate / _TWO_PI:.4g} Hz of the linewidth of the light. That heat pushes the waves '
                f'too: wave {number + 1} about {ratio:.2g} times as hard as radiation pressure if it goes straight '
                'into the film, some 3 to 20 times less if it comes through the solid')
    else:
        size = (f'how much of this light is absorbed is not known. Its heat pushes the waves too: from about '
                f'{1.0 / (per_rate * _TWO_PI):.2g} Hz of absorption on it can push wave {number + 1} harder than '
                'radiation pressure')
    other = solver.light_heating
    if other is not None:
        remedy = f"{other.label} gives the heat of the light of '{other.coupling.name}' only"
    else:
        remedy = not_with(solver) or ('Add light_heating to the film to get it (absorption_rate 0 there: no light '
                                      'turns into heat)')
    level = 'warning' if known and ratio >= 1.0 else 'info'
    return [(level, f'{size}. This table leaves it out, and so do damping, occupation and onset of a cavity_drive. '
                    f'{remedy}')]


class LightHeating(WarmSolid):
    """Runtime of a light_heating feature (solver.light_heating). coupling: function that gives the
    optomechanics.FilmOptomechanicalCoupling whose light heats; absorption_rate [rad/s] (None: loss budget, 0: no heat);
    surface_share (0..1) absorbed at the coated surface, handed to surface_heat_to; heat_solver: function that gives a
    solved heat physics of the solid, or solid = (heat capacity [J/K], conductance [W/K] to a cold bath) of the whole
    body at one temperature; neither: the solid stays at T0; index_per_kelvin: dn/dT [1/K] of the solids; rest:
    light_rest.LightRest of the photons the film is at rest under, None: at rest without light."""

    def __init__(self, name, coupling, *, absorption_rate=None, surface_share=0.0, surface_heat_to=SOLID,
                 heat_solver=None, solid=None, index_per_kelvin=0.0, rest=None):
        super().__init__(f"light_heating '{name}'", heat_solver)
        self.name, self._coupling = name, coupling
        self.absorption_rate, self.surface_share = absorption_rate, float(surface_share)
        self.surface_heat_to, self.index_per_kelvin = surface_heat_to, float(index_per_kelvin)
        self._typed_solid, self.rest = solid, rest
        if heat_solver is not None and solid is not None:
            raise ValueError(f'{self.label}: the solid is given twice, by heat_physics and by its heat capacity')
        self._light = None                     # (what it was made of, _Light) of the last light
        self.forces = ()                       # HeatForce per resonance of the last coupling table
        self.messages = []                     # (log level, text) of it

    @property
    def coupling(self):
        return self._coupling()

    @property
    def heats(self) -> bool:
        """False: the user says that no light turns into heat."""
        return self.absorption_rate != 0.0

    @property
    def warms_inside(self) -> bool:
        """Part of the light is absorbed in the solid, or handed to it."""
        return self.surface_share < 1.0 or self.surface_heat_to == SOLID

    # ---- the film at rest under the light (light_rest) ----
    @property
    def heat_physics(self):
        """The heat solver of the solid, None without one."""
        return None if self._heat_solver is None else self._heat_solver()

    @property
    def film_first(self) -> bool:
        return self.surface_heat_to == FILM

    @property
    def steady_photons(self) -> float:
        """Photons whose steady heat the film at rest has."""
        return 0.0 if self.rest is None else self.rest.numbers.get('steady_photons', 0.0)

    @property
    def rest_numbers(self) -> dict:
        """Entries of the coupling table about the film at rest under the light; {} without steady_photons."""
        return {} if self.rest is None else self.rest.numbers

    def rest_state(self, solver) -> list:
        """Bring the film to rest under steady_photons -> [(level, text)]; before each solve, nothing without them."""
        if self.rest is None or not self.heats:
            return []
        self.refuse(solver, REST)
        if self.rest.settle(solver, self):
            self._light = None                 # its loads are those of the film before
        return self.rest.messages

    def forget_rest(self, solver) -> None:
        if self.rest is not None:
            self.rest.forget(solver)

    def lumped_solid(self, solver):
        """LumpedSolid, None without the typed one."""
        return None if self._typed_solid is None else self.solid(solver)

    def lumped_share(self, absorbed, mirror_factor) -> float:
        """[W] per W that a solid of one temperature takes inside, of its drawn part: wherever it is absorbed."""
        return ((1.0 - self.surface_share) / mirror_factor if absorbed.element_power is None else
                float(absorbed.element_power.sum()))

    # ---- the solid as a field of the film ----
    def warms_solid(self, solver) -> bool:
        """The waves of this film have the temperature of the solid as a further field."""
        return self.heats and (super().warms_solid(solver)
                               or self._typed_solid is not None and not solver.azimuthal_order)

    def solid(self, solver, even=False):
        """harmonic_heat solid of the present steady state of the heat physics, or the typed one; None: held at T0. It
        has the azimuthal order of the waves, or 0 (even)."""
        if self._typed_solid is None:
            return super().solid(solver, even)
        if not self._solids:
            typed = self.coupling.typed_light
            whole = solver.mirror_factor * (1.0 if typed is None or typed.width_across is None else
                                            typed.width_across)        # 1D: matrices per metre across
            self._solids[0] = LumpedSolid(*self._typed_solid, mirror_factor=whole, name=f'solid of {self.label}')
        return self._solids[0]

    def refuse(self, solver, use=WAVES) -> None:
        """ValueError for a film in which the heat of light is not known; use: WAVES (modes, table, driven response),
        REST or IN_TIME. Validation says the same earlier."""
        if not self.heats:
            return
        if use in NOT_IN_A_FLOW and solver.vortices is not None:
            raise ValueError(f'{self.label}: {NOT_IN_A_FLOW[use]} is not known with vortices or a steady flow. Remove '
                             'one of the two')
        if solver.film_heat is None or solver.film_heat.name is None:
            raise ValueError(f'{self.label}: needs a film_temperature feature: heat acts on the film by its '
                             'temperature')
        if solver.film_heat.follows_frequency:
            raise ValueError(f'{self.label}: leave conductivity, density and specific_heat of substrate_conductance '
                             'empty')
        if solver.filled is not None or solver.holes is not None:
            raise ValueError(f'{self.label}: the push of the heat is not known with holes full of helium. Remove one '
                             'of the two')
        if self._typed_solid is not None and solver.solid_name is not None:
            raise ValueError(f'{self.label}: how a solid of one temperature pushes its own vibration is not known: '
                             'name its heat_physics')

    # ---- the light as loads ----
    def light(self, solver, optical, samples):
        """_Light of the resonance in `samples` (optomechanics.film_samples) on the present film."""
        read = solver.space, self.solid(solver), optical.eigen_solve
        if self._light is None or any(old is not new for old, new in zip(self._light[0], read)):
            self._light = read, _Light(self, solver, optical, samples)
        return self._light[1]

    # ---- the coupling table ----
    def rows(self, solver, optical, samples, pulls, rates, qualities) -> list:
        """Values of LIGHT_HEATING_COLUMNS per resonance of the last eigen solve; pulls: complex w . eta [rad/s/m] per
        unit shape in the closed form, rates: signed g0 [Hz], qualities: Q of the waves. Fills `forces` and
        `messages`."""
        self.refuse(solver)
        self.messages, resonances = [], solver.eigen_solve.resonances
        if not self.heats:
            self.forces = (HeatForce(0.0, 0.0, 0.0),) * len(resonances)
            self.messages.append(('info', f'{self.label}: absorption_rate 0: no light turns into heat'))
        else:
            light = self.light(solver, optical, samples)
            power = HBAR * samples.omega * light.rate
            rise = light.steady_rise(solver) * power
            self.forces = tuple(HeatForce(zeta, rise, power) for zeta in light.force_ratios(
                solver, [resonance.mode for resonance in resonances], pulls))
            self.messages += light.messages + self._messages(solver, light, rise, resonances)
        kappa, onsets = samples.kappa, []
        if self.heats and light.rate > kappa * (1.0 + 1e-9):
            self.messages.append(('warning', (
                f'{light.rate / _TWO_PI:.4g} Hz of the linewidth are absorbed, but the light model loses only '
                f'{kappa / _TWO_PI:.4g} Hz in all: its linewidth is not that of the resonator, so onset_photon_number '
                'is left empty. Give the solid the sigma_e that makes this loss, and leave absorption_rate empty')))
            kappa = 0.0
        for force, resonance, rate, quality in zip(self.forces, resonances, rates, qualities):
            onsets.append(self._onset(kappa, resonance.omega, quality, rate, force.zeta))
        if self.heats:
            self._check_onsets(kappa, resonances, rates, onsets, solver.film_heat.temperature)
        return [[force.zeta.real, 0.0 - force.zeta.imag, force.power_per_photon, force.heating_per_photon, onset]
                for force, onset in zip(self.forces, onsets)]

    def opposite_forces(self, solver, optical, samples, modes, pulls) -> tuple:
        """HeatForce of the partner waves `modes` in the reversed flow around the axis (counter-propagating light);
        pulls as in `rows`."""
        if not self.heats:
            return (HeatForce(0.0, 0.0, 0.0),) * len(modes)
        light, rise = self.light(solver, optical, samples), self.forces[0].heating_per_photon if self.forces else 0.0
        return tuple(HeatForce(zeta, rise, HBAR * samples.omega * light.rate)
                     for zeta in light.force_ratios(solver, modes, pulls))

    @property
    def turned(self) -> bool:
        """The light is turned around the axis by the waves (counter-propagating light)."""
        return self.coupling.scattering != 'forward'

    def _onset(self, kappa, omega, quality, rate, zeta) -> float:
        """Photons at kappa / 2 beside the resonance (> 0 blue, < 0 red); nan without a linewidth or for a growing wave,
        inf for a wave that light does not move. Counter-propagating light: the fewest photons of the driven light wave
        at any detuning D = omega_L - omega - omega_c, with the sign of the best one (a wave with the light grows at
        2 n g^2 Re[(1 + zeta) / (kappa / 2 - j D)], at most 2 n g^2 (|1 + zeta| + Re(1 + zeta)) / kappa)."""
        if not kappa > 0.0 or math.isnan(quality) or math.isnan(rate):
            return math.nan
        if rate == 0.0:
            return math.inf
        if self.turned:
            if self.coupling.film_wave != 'travelling':        # light of one direction leaves no pattern at rest
                return math.nan
            force = 1.0 + zeta
            gain = 2.0 * (_TWO_PI * rate) ** 2 * (abs(force) + force.real) / kappa
            return math.copysign(omega / quality / gain, -zeta.imag or 1.0) if gain else math.inf
        from ...model.quantum_seam import heat_onset
        return float(heat_onset(kappa, omega, omega / quality, _TWO_PI * abs(rate), zeta.real, -zeta.imag))

    def _messages(self, solver, light, rise, resonances) -> list:
        temperature = solver.film_heat.temperature
        found = [('info', f'{self.label}: {light.source_text}. '
                          + (f'dn/dT of the solids {self.index_per_kelvin:.4g} 1/K' if self.index_per_kelvin else
                             'dn/dT of the solids is taken as 0: the resonance follows the thickness of the film '
                             'alone'))]
        if solver.azimuthal_order and not self.turned:
            found.append(('info', f'waves of azimuthal order {solver.azimuthal_order} get no net push from the heat of '
                                  'light that runs around the axis (heat_in_phase and heat_delayed are 0)'))
        if self.turned:
            found.append(('info', 'the two light waves around the axis heat in a pattern with the crests of the film '
                                  'waves; heat_in_phase and heat_delayed compare its push with that of the same light. '
                                  'heating_per_photon and onset_photon_number count photons of the driven light wave '
                                  'alone, the latter for the film wave that runs with it at the best detuning'))
        if solver.azimuthal_order and self._typed_solid is not None:
            found.append(('info', 'a solid of one temperature does not warm with waves that run around the axis: warm '
                                  'and cold places cancel in it. How a real solid follows them says heat_physics'))
        if solver.wall_motion is not None:
            found += self._joint_messages(solver, light, resonances)
        if math.isnan(rise):
            return found
        reach = noticed_heating(temperature) / rise if rise > 0.0 else math.inf
        if self.rest_numbers:
            found += [message for message in self.rest.messages if message[0] == 'info']   # the solve tells the others
            found.append(('info', f'one photon more heats by another {rise:.3g} K where it is largest: within about '
                                  f'{reach:.2g} photons of steady_photons the film stays within '
                                  f'{noticed_heating(temperature):.2g} K'))
        else:
            found.append(('info', f'the light also heats steadily, {rise:.3g} K per photon where it is largest. The '
                                  f'waves are those at {temperature:.4g} K all the same: beyond about {reach:.2g} '
                                  f'photons the film is more than {noticed_heating(temperature):.2g} K warmer, and its '
                                  'entropy changes at least three times as much, relatively. steady_photons takes '
                                  'that heat into the film at rest'))
        waves = [resonance.omega for resonance in resonances if resonance.omega > 0.0]
        if light.solid is not None and waves:
            found += light.solid.messages(max(waves), np.stack(
                [resonance.mode.extra[SOLID_TEMPERATURE] for resonance in resonances], axis=1))
            found += self._free_path(solver, light.solid, max(waves))
            if isinstance(light.solid, LumpedSolid) and max(abs(force.zeta) for force in self.forces) < _NO_PUSH:
                found.append(('warning', 'the heat pushes no wave: a solid of one temperature warms an evenly coated '
                                         'surface evenly, and helium that is as warm everywhere stays where it is. '
                                         'Take heat_physics for the solid, or say in several substrate_conductance '
                                         'features where the film lies on other parts'))
        return found

    @staticmethod
    def _strength(solver, mode) -> float:
        """Power between strain and heat of the solid / (omega x energy) of a joint mode (header)."""
        heat = solver.film_heat.heat_of(mode)
        energy = heat.energy(mode.eta, mode.phi_amplitude, mode.extra[TEMPERATURE],
                             (mode.extra['solid'], mode.extra['solid_rate']), mode.extra.get('corner'))
        return abs(heat.expansion_power(mode.extra)) / (abs(mode.omega) * sum(energy))

    def _joint_messages(self, solver, light, resonances) -> list:
        """What the heat does to the solid that vibrates under the film."""
        if light.solid is None:
            return [('info', f"the heat acts on the film alone: the temperature of '{solver.solid_name}' is not "
                             'solved, so its expansion pushes nothing. Name its heat_physics to have both')]
        if not self.expansion(solver).any():
            return [('warning', f"no material of '{solver.solid_name}' has a thermal expansion alpha: the heat pushes "
                                'the film alone. Type alpha at the temperature of the setting')]
        strongest = max((self._strength(solver, resonance.mode) for resonance in resonances), default=0.0)
        return [('info', f"the heat pushes film and solid together, against the push of the light on both: '"
                         f"{solver.solid_name}' by thermal expansion, whose strain makes heat too. The modes of the "
                         'solid come from a solve without heat; heat then joins those of the list. What it does to the '
                         f'modes that are not in it is left out: a relative error of about {strongest:.1g} by the '
                         'strength of thermoelastic coupling here. How the solid follows a film wave needs enough '
                         'modes in any case: ask for more of them and see that the rows stay')] + (
            self._steady_expansion(solver) if self.rest_numbers else [])

    def _steady_expansion(self, solver) -> list:
        """What steady_photons leave out of a solid that vibrates (header)."""
        from ..mechanics.thermoelastic import largest_expansion
        warmer = self.rest_numbers['solid_temperature_max'] - solver.film_heat.start
        alpha, extents = largest_expansion(solver.solid_physics)
        strain = alpha * warmer
        softer = strain * float(extents.max() / extents.min()) ** 2
        text = (f"the vibrations of '{solver.solid_name}', its stiffness and its thermal expansion are those before "
                f'this light warmed it by up to {warmer:.3g} K; film, conductivity and the heat between both are those '
                f'of the warm state. Its steady expansion, a strain of about {strain:.2g}, is left out')
        if softer > _NOTICED_STRESS:
            return [('warning', f'{text}. In a body this thin that is held at both ends it can move the vibration by '
                                f'a share of about {softer:.2g}: take fewer photons, or trust the frequency no '
                                'better than that')]
        return [('info', text)]

    @staticmethod
    def _free_path(solver, solid, omega) -> list:
        """A warning where the phonons of the solid fly further than its size or the ripple."""
        depths = solid.penetration_depths(omega)
        if not len(depths):
            return []
        path = 3.0 * 0.5 * omega * float(np.max(depths)) ** 2 / SPEED_OF_SOUND        # K / (rho c) = omega depth^2 / 2
        ripple = 1.0 / float(np.max(solver.wavenumber(omega)))
        size = min(ripple, solid.smallest_extent())
        if path <= size:
            return []
        return [('warning', f'heat in the solid is taken to spread by diffusion, but its phonons fly about {path:.2g} '
                            f'm between two collisions, further than {size:.2g} m (the smaller of its thickness and '
                            'the wavelength / 2 pi): the force of the heat is then a rough number. A smaller '
                            'conductivity, as phonons that hit the faces of a thin solid give, comes closer')]

    def _check_onsets(self, kappa, resonances, rates, onsets, temperature) -> None:
        """Warnings where the first-order onset is not to be trusted."""
        if not kappa > 0.0:
            return
        for resonance, rate, onset, force in zip(resonances, rates, onsets, self.forces):
            if not (math.isfinite(onset) and force.zeta):
                continue
            force = 1.0 + force.zeta                       # light turned around: |1 / (kappa / 2 - j D)| at the best D
            answer = (2.0 / kappa * math.sqrt(0.5 * (1.0 + force.real / abs(force))) if self.turned else
                      photon_response(resonance.omega, kappa, math.copysign(0.5 * kappa, onset)))
            moved = abs(onset) * (_TWO_PI * rate) ** 2 * abs(answer * force)
            near = min((abs(resonance.omega - other.omega) for other in resonances if other is not resonance),
                       default=math.inf)
            if moved > CLOSE_WAVES * near:
                self.messages.append(('warning', (
                    f'wave {resonance.number}: at its onset of {abs(onset):.3g} photons the light moves it by '
                    f'{moved / _TWO_PI:.3g} Hz, not little against the {near / _TWO_PI:.3g} Hz to the next wave: the '
                    'two mix and onset_photon_number is a rough number')))
        if self.rest_numbers:
            self._check_steady(resonances, onsets, temperature)
            return
        self.messages += onset_heating(onsets, [force.heating_per_photon for force in self.forces], 'the film',
                                       [f'wave {resonance.number}' for resonance in resonances], temperature)


    def _check_steady(self, resonances, onsets, temperature) -> None:
        """A note where the first onset is at another photon number than the film at rest was solved for."""
        found = [(abs(onset), force.heating_per_photon, resonance.number)
                 for onset, force, resonance in zip(onsets, self.forces, resonances) if math.isfinite(onset)]
        if not found:
            return
        onset, rise, number = min(found)
        apart = abs(onset - self.steady_photons) * rise
        if noticed_heating(temperature) < apart < temperature:     # beyond: no light brings the film there
            self.messages.append(('info', (
                f'wave {number} is the first to grow, at {onset:.3g} photons, where the film is about {apart:.2g} K '
                f'{"warmer" if onset > self.steady_photons else "colder"} than for steady_photons '
                f'{self.steady_photons:.3g}: for that onset type steady_photons {onset:.3g}')))


def _needs_left_vectors(film) -> bool:
    """A flow that is not around the axis of an outline (header "Flow")."""
    values = np.zeros(1) if film.flow is None else film.flow.data
    return bool(np.abs(values.real).max(initial=0.0) > _IMAGINARY * np.abs(values).max(initial=0.0))


class _Light:
    """One resonance as loads on a film and its solid (module header): pull w (n_dofs,) [rad/s per m of a dof], push
    {equation: load} of one photon, heat {field: load of 1 W}, all of the drawn part."""

    def __init__(self, heating, solver, optical, samples):
        coupling, rate, turned = heating.coupling, heating.absorption_rate, heating.turned
        self.solid = heating.solid(solver) if heating.warms_solid(solver) else None
        self.transfer = None if self.solid is None else heating.transfer(solver, solver.film.space)
        self.samples, self.mirror_factor, self.heating, self.optical = samples, samples.mirror_factor, heating, optical
        self._sampling = solver.static_space.sampling_matrix(samples.facets, samples.reference)
        self.pull = self._sampling.T @ (samples.weights * pull_density(samples, counter_propagating=turned,
                                                                   closed=True)).ravel()
        self.push = HBAR * self.pull / self.mirror_factor          # rho x optics.optical_chemical_potential
        self.film_heat, self.solid_heat, self.index = np.zeros(len(self.push)), None, None
        self.rate, self.source_text, self.messages = 0.0, 'no light turns into heat', []
        self.fed = heating.rest is not None and heating.rest.fed(solver)
        if not heating.heats:
            return
        absorbed = absorbed_light(optical, coupling.optical_mode, heating.surface_share, rate, samples=samples,
                                  counter_propagating=turned)
        self.rate, self.source_text, self.messages = absorbed.rate, absorbed.source_text, list(absorbed.messages)
        if (self.solid is None and heating.warms_inside and (turned or not solver.azimuthal_order)
                and heating.solid(solver) is None):
            raise ValueError(f'{heating.label}: {NO_SOLID}')
        self.film_heat, self.solid_heat = self._heats(absorbed, self.solid, self.transfer)
        if self.solid is not None and heating.index_per_kelvin:
            self.index = -samples.omega * heating.index_per_kelvin * self._read_index(optical, coupling)

    def _heats(self, absorbed, solid, transfer) -> tuple:
        """(film (n_dofs,), solid (n,) or None) [W] per W absorbed in the whole body."""
        heating, surface = self.heating, self._sampling.T @ absorbed.surface.ravel()
        to_film = surface if heating.surface_heat_to == FILM else np.zeros(len(surface))
        if solid is None:
            return to_film, None
        inside = self._volume(solid, absorbed) if heating.surface_share < 1.0 else np.zeros(solid.size)
        return to_film, inside + transfer.T @ surface if heating.surface_heat_to == SOLID else inside

    def _volume(self, solid, absorbed) -> np.ndarray:
        """(n,) [W] per W absorbed inside the solid."""
        heating = self.heating
        if isinstance(solid, LumpedSolid):                      # of one temperature: wherever it is absorbed
            return np.array([heating.lumped_share(absorbed, self.mirror_factor)])
        if absorbed.volume is None:
            raise ValueError(f'{heating.label}: typed light does not tell where in the solid it is absorbed, which '
                             'heat_physics needs. Set surface_share to 1 (all of it at the coated surface), give '
                             'solid_heat_capacity and solid_conductance instead, or use a light model')
        return solid.load(absorbed.volume)

    def _read_index(self, optical, coupling) -> np.ndarray:
        if self.samples.is_typed:
            raise ValueError(f"'{coupling.name}': typed light does not tell how much of it is in the solid: "
                             'index_per_kelvin needs a light model')
        weight = index_weight(optical, coupling.optical_mode, self.heating.turned)
        if isinstance(self.solid, LumpedSolid):
            from ..heat.harmonic_heat import element_volumes
            return np.array([weight @ element_volumes(optical.domain, self.samples.azimuthal_order is not None)])
        return self.solid.load(weight)

    def heat_read(self, extra) -> complex:
        """int (heat of 1 W) x temperature [K W] of the added fields of a wave."""
        found = self.film_heat @ extra[TEMPERATURE]
        return found if self.solid is None else found + self.solid_heat @ extra[SOLID_TEMPERATURE]

    def force_ratios(self, solver, modes, pulls) -> list:
        """Complex zeta of every FilmMode with w . eta = pull (header), 0 for one that light does not see."""
        unmoved = solver.azimuthal_order and not self.heating.turned
        seen = {mode: pull for mode, pull in zip(modes, pulls)
                if not unmoved and abs(pull) > _DARK * float(np.abs(self.pull).sum())}
        ratios = {}
        for group in mode_groups(seen) if _needs_left_vectors(solver.film) else ():
            ratios.update(self._ratios_in_flow(solver, group, seen))
        for mode, pull in seen.items():
            zeta = ratios.get(mode)
            if zeta is None:
                zeta = (-1j * self.samples.omega * self.rate * self.mirror_factor * self.heat_read(mode.extra)
                        / (solver.film_heat.temperature * mode.omega * pull))
            if self.index is not None:
                zeta = (1.0 + zeta) * (1.0 + self.index @ mode.extra[SOLID_TEMPERATURE] / pull) - 1.0
            ratios[mode] = complex(zeta)
        return [ratios.get(mode, 0j) for mode in modes]

    def _ratios_in_flow(self, solver, group, pulls) -> dict:
        """{FilmMode: l . P b_q / l . b_rp} of waves at almost one frequency, b_rp that of a pull pulls[mode]."""
        heat = solver.film_heat.heat_of(group[0])
        system = heat.film.system
        push, warmth = (system.right_hand_side(sources) for sources in (
            heat.potential_sources(self.push), self._heat_sources()))
        return {mode: (left @ warmth) / (left @ push) * (self.pull @ mode.eta) / pulls[mode]
                for mode, left in zip(group, left_vectors(system, group).T)}

    def steady_rise(self, solver) -> float:
        """[K] largest steady rise per W absorbed in the whole body, in film or solid, by light of one direction; nan
        where the temperature of the heated solid is not solved."""
        heating, model = self.heating, solver.film_heat
        heat, solid, transfer, film_heat, solid_heat = (model.heat, self.solid, self.transfer, self.film_heat,
                                                        self.solid_heat)
        if solver.azimuthal_order:                         # the steady heat is that of order 0
            solid = heating.solid(solver, even=True)
            if solid is None and heating.warms_inside:
                return math.nan
            transfer = None if solid is None else solid.surface(solver.static_space)
            with model.aside():
                model.add_terms(solver, solver.new_film(terms=False, even=True))
                heat = model.heat
            film_heat, solid_heat = self._heats(absorbed_light(
                self.optical, heating.coupling.optical_mode, heating.surface_share, heating.absorption_rate,
                samples=self.samples), solid, transfer)
        if solid is None:
            return float(heat.steady_rise(film_heat, fed=self.fed)[0].max()) if film_heat.any() else 0.0
        film, solid = heat.steady_rise(film_heat, solid, transfer, solid_heat, fed=self.fed)
        return float(max(film.max(), solid.max()))

    # ---- driven ----
    def _heat_sources(self) -> dict:
        """Sources (LinearFilm) of the heat of one photon."""
        power = HBAR * self.samples.omega * self.rate
        return {TEMPERATURE: power * self.film_heat,
                **({} if self.solid is None else {SOLID_TEMPERATURE: power * self.solid_heat})}

    def photon_sources(self, heat) -> dict:
        """Sources (LinearFilm) of one photon: its push on superflow and evaporation, its heat (header)."""
        if heat is None:                       # waves at constant temperature
            return {'phi': -self.push}
        sources, warmth = heat.potential_sources(self.push), self._heat_sources()
        return {**sources, **warmth, TEMPERATURE: sources[TEMPERATURE] + warmth[TEMPERATURE]}

    def shift(self, response) -> complex:
        """d omega_c [rad/s] of a FilmResponse."""
        found = self.pull @ response.eta
        return found if self.index is None else found + self.index @ response.extra[SOLID_TEMPERATURE]


class LightDrive:
    """Runtime of a light_drive feature (solver.light_drive): a laser that keeps photon_number in the resonance at a
    detuning [linewidths] from it (> 0: laser above), its power modulated by the relative amplitude `modulation`."""

    def __init__(self, name, heating, photon_number, detuning, modulation):
        self.name, self._heating = name, heating
        self.photon_number, self.detuning, self.modulation = float(photon_number), float(detuning), float(modulation)
        self.in_time = None                            # light_in_time.LightInTime of a run in time
        self.reset()

    @property
    def label(self) -> str:
        return f"light_drive '{self.name}'"

    def reset(self) -> None:
        self.frequencies, self.rows = [], []           # [Hz]; (dn / n, d omega_c [rad/s], loop gain, largest Theta [K])
        self._last = None                              # (omega, 1 / loop gain)

    def respond(self, solver, driven, omega, others):
        """FilmResponse of the closed loop at omega [rad/s]; driven: linear.DrivenFilm, others: {equation: load} of the
        other drives."""
        heating = self._heating()
        heating.refuse(solver)
        if solver.corner_helium() is not None:
            raise ValueError(f'{self.label}: the light on helium in inner corners is not known here: leave '
                             'corner_helium out')
        coupling = heating.coupling
        optical = coupling.typed_light
        if optical is None:
            raise ValueError(f'{self.label}: this study does not solve light: give the resonance by its numbers '
                             "(typed_optical_resonance, named in 'typed_resonance' of the coupling)")
        from .optomechanics import film_samples
        samples = film_samples(solver, optical, coupling.optical_mode, coupling.eps_helium, coupling.eps_ambient)
        light = heating.light(solver, optical, samples)
        kappa, photons = samples.kappa, self.photon_number
        response, total, gain, shift = closed_loop(
            light, driven, solver.film_heat.heat, omega, photons, self.detuning * kappa, kappa, self.modulation, others)
        if not self.rows:
            self._tell(solver, light, samples)
        beneath = response.extra.get(SOLID_TEMPERATURE)
        self.frequencies.append(omega / _TWO_PI)
        self.rows.append((total / photons, shift, gain, 0.0 if beneath is None else float(np.abs(beneath).max())))
        self._watch(solver, omega, gain)
        return response

    def _tell(self, solver, light, samples) -> None:
        """Warning about the steady heating of this many photons."""
        steady = self._heating().steady_photons
        rise = light.steady_rise(solver) * HBAR * samples.omega * light.rate * abs(self.photon_number - steady)
        temperature = solver.film_heat.temperature
        if rise > noticed_heating(temperature) and self._heating().rest_numbers:
            solver.warn_once('light heating', f'{self.label}: with {self.photon_number:.4g} photons the film is about '
                                              f'{rise:.2g} K away from that at rest under steady_photons {steady:.4g}: '
                                              'type the same number in both')
        elif rise > noticed_heating(temperature):
            photons = f'{self.label}: the {self.photon_number:.4g} photons'
            solver.warn_once('light heating', heating_warning(photons, 'the film', rise, temperature)
                             + '. Take less light, or type the photons in steady_photons of light_heating')

    def _watch(self, solver, omega, gain) -> None:
        """A run warning where light and wave oscillate by themselves: beside one resonance 1 / gain is linear in omega,
        and where it is 1 lies the frequency of the wave in the light."""
        if gain == 0.0:
            return
        before, self._last = self._last, (omega, 1.0 / gain)
        if before is None or before[0] == omega or before[1] == self._last[1]:
            return
        slope = (self._last[1] - before[1]) / (omega - before[0])
        dressed, step = omega + (1.0 - self._last[1]) / slope, abs(omega - before[0])
        if dressed.imag < 0.0 and min(omega, before[0]) - step <= dressed.real <= max(omega, before[0]) + step:
            solver.warn_once('self-oscillation', (
                f'{self.label}: with {self.photon_number:.4g} photons at a detuning of {self.detuning:.4g} linewidths '
                f'the wave at about {dressed.real / _TWO_PI:.5g} Hz grows by itself: this steady response does not '
                'exist. Take fewer photons, or the other side of the resonance'))

    def scalars(self) -> dict:
        """The loop gain at the last frequency; in time the light now."""
        if self.in_time is not None:
            return self.in_time.scalars()
        gain = self.rows[-1][2] if self.rows else complex(math.nan, math.nan)
        return {'loop_gain_re': gain.real, 'loop_gain_im': gain.imag}

    def result(self) -> dict:
        """'xy' result vs frequency [Hz]."""
        from ...core.harmonic_probe import phasor_series
        order = np.argsort(self.frequencies, kind='stable')
        photons, shift, gain, warmth = (np.array(column)[order] for column in zip(*self.rows))
        series, units = {}, {}
        phasor_series('photon_modulation', photons, '1', series, units)
        phasor_series('resonance_shift', shift / _TWO_PI, 'Hz', series, units)
        series.update(loop_gain_re=gain.real, loop_gain_im=gain.imag, solid_heating=warmth)
        units.update(loop_gain_re='1', loop_gain_im='1', solid_heating='K')
        frequencies = np.array(self.frequencies)[order]
        return {'kind': 'xy', 'x': frequencies, 'x_label': 'Frequency', 'x_unit': 'Hz', 'y_label': self.name,
                'series': series, 'series_units': units, 'photon_number': self.photon_number,
                'detuning_linewidths': self.detuning, **self._heating().rest_numbers}


def closed_loop(light, driven, heat, omega, photons, detuning, kappa, modulation=0.0, others=None) -> tuple:
    """(FilmResponse, change of the photon number, loop gain n chi H, d omega_c [rad/s]) at omega [rad/s] of a film in
    light (header): light: LightHeating.light, driven: linear.DrivenFilm of the film with its solid, heat: its FilmHeat,
    photons: mean number, detuning and kappa [rad/s], others: sources of further drives."""
    alone = driven.solve(omega, light.photon_sources(heat))
    chi = photon_response(omega, kappa, detuning)
    gain = photons * chi * light.shift(alone)
    base = driven.solve(omega, others) if others else None
    moved = 0.0 if base is None else light.shift(base)
    total = photons * (modulation * modulation_response(omega, kappa, detuning) + chi * moved) / (1.0 - gain)

    def joined(one, other):
        return total * one + (0.0 if base is None else other)
    response = replace(alone, eta=joined(alone.eta, base and base.eta),
                       phi_amplitude=joined(alone.phi_amplitude, base and base.phi_amplitude),
                       extra={name: joined(values, base and base.extra[name]) for name, values in alone.extra.items()})
    return response, total, gain, light.shift(response)
