"""The film at rest under the steady heat of absorbed light: temperature of solid and film for a given number of
photons, the thickness that goes with it, and the helium data of the waves on it (host numpy)."""
# N photons leave P = N hbar omega_L kappa_abs [W] in the whole body (absorbed_light: where). Solid and film:
#   solid   div(k grad T_s) + p = 0,  k dT_s/dn = -G (T_s - T) + s        p: heat inside, s: at the surface, solid first
#   film    G (T_s - T) + f = q(T)                                        f: at the surface, film first; q: evaporation
# with q of evaporation.py and G the substrate_conductance. HeldFilm is that law with f and s in it, so the heat physics
# (surface_law.py) solves both together, with k(T) taken along in rounds. Heat along the film (kappa) is left out.
#
# Helium. What a warm film is thick follows from where its helium comes from (ALONG_FILM, FROM_GAS):
#   film  it flows along the film, without friction, from a place at T0 at the mu_0 of the filling. mu is mu_0 wherever
#         the film is connected (thermal.py "film at rest"): -alpha / h^3 + V - int_T0^T s dT' = mu_0, THICKER where
#         warm. Evaporation is fed by that flow, the gas stays at the pressure of the cold film (evaporation.py
#         'reservoir'). Small: d h = s theta / f. With a fixed amount (mean_thickness, volume) the helium only moves
#         inside the film, mu_0 follows from the amount, and the gas is closed.
#   gas   nothing flows in: the film keeps what it takes from the gas at T0. No net evaporation from any film part then
#         fixes mu of that part below mu_0: x nu_0(mu) = nu_0(mu_0), x of the closed gas, so mu_0 - mu = R T0 ln x.
#         THINNER; evenly warm and theta small: -alpha / h^3 + V = mu_0 - (L - R T0 / 2) theta / T0, L at mu_0.
#         The shift enters as a static potential (FilmHeatModel.lifted): the chemical potential of the profile stays
#         that of the filling.
# Waves have one temperature: the helium of the mean T_w of the film over its area. The thickness follows T(x).
#
# The heat physics is solved again here, with the light and the law of the film, and left with that temperature but
# without both, as harmonic_heat needs it: k(T) of the warm solid, the film beside it. Its own Q shows no light.
import math

import numpy as np

from ...core.constants import HBAR
from ...model.definition_quantum import noticed_heating
from ..heat.solver import CAPACITY_MATERIALS
from ..heat.surface_law import entity_temperature
from .absorbed_light import absorbed_light
from .evaporation import CLOSED, RESERVOIR, FilmEvaporation, gas_law
from .helium_data import SPECIFIC_GAS_CONSTANT
from .solver import MEAN_THICKNESS, VOLUME

ALONG_FILM, FROM_GAS = 'film', 'gas'           # helium_supply
FIXED_AMOUNTS = (MEAN_THICKNESS, VOLUME)
_ROUNDS = 60                                   # of heat, k(T) and chemical potential
_SETTLED = 1e-6, 1e-10       # last change of T over the rise (k(T) is single precision) + share of T0
_LEAST_SLOPE = 1e-9                            # x G: slope of a law that does not depend on T_s


class HeldFilm(FilmEvaporation):
    """The heat [W/m^2] a film takes from its solid while light warms it: `direct` [W] per film element goes to the
    film, `below` [W] into the surface of the solid. The gas is that of T0 at the mu_0 injected, evaporation may be
    missing. isolated: no solid gives or takes heat."""

    needs_vapour = False

    def __init__(self, film, gas, direct, below, isolated=False):
        super().__init__(film, gas, plate_thickness=1.0 if film.static_space.kind == 'planar' else None)
        if self.conductance is None and isolated:
            self.conductance = np.zeros(len(self.part))
        self.vapour, self.entropy = film.film_heat.vapour, film.film_heat.entropy              # at T0, kept
        self._direct, self._below = direct / self.areas, below / self.areas
        self._given = self._direct             # per element, or per dof inside film_temperature

    def _coefficients(self) -> tuple:
        if self.vapour is None:
            return np.zeros((2, self.count))
        return gas_law(self.temperature, self.vapour, self.entropy, self._potential)

    def _exchange(self, *arguments) -> tuple:
        emitted, emitted_slope, heat, slope = super()._exchange(*arguments)
        return emitted, emitted_slope, heat - self._given, slope

    def linearise(self, solid) -> tuple:
        heat, slope = super().linearise(solid)
        least = _LEAST_SLOPE * (1.0 if self.conductance is None else np.maximum(self.conductance, 1.0))
        return heat - self._below, np.maximum(slope, least)

    def film_temperature(self, solid) -> np.ndarray:
        self._given = self.film.static_space.nodal_average(self._direct)
        try:
            return super().film_temperature(solid)
        finally:
            self._given = self._direct


class LightRest:
    """What light_heating.LightHeating does for steady_photons (header). coupled_materials: function that gives the
    updates of k(T), cp(T) (apply_now(physics), grid_properties, source_fields) of the model, physics: the solvers by
    name."""

    def __init__(self, photons, supply, physics, coupled_materials):
        if supply not in (ALONG_FILM, FROM_GAS):
            raise ValueError(f'helium_supply is {ALONG_FILM} or {FROM_GAS}, got {supply!r}')
        self.photons, self.supply = float(photons), supply
        self._physics, self._coupled = physics, coupled_materials
        self.messages, self.numbers = [], {}   # (level, text); for the coupling table
        self._made_of = self._left = None      # light and heat solve it belongs to; heat solves when it was done

    def fed(self, solver) -> bool:
        """What evaporates comes in along the film (header)."""
        return self.supply == ALONG_FILM and solver.filling.kind not in FIXED_AMOUNTS

    def forget(self, solver) -> None:
        """The film at rest without the heat."""
        self._made_of, self.messages, self.numbers = None, [], {}
        heat = solver.film_heat
        if heat is not None and (heat.surface_temperature is not None or heat.temperature != heat.start):
            heat.take_rest(solver, heat.start)

    def settle(self, solver, heating) -> bool:
        """Bring the film to rest in this light, unless it is; True where that was new."""
        optical = heating.coupling.typed_light or self._physics()[heating.coupling.optical_physics]
        solve, heat = getattr(optical, 'eigen_solve', None), heating.heat_physics
        if solve is None or heating.coupling.optical_mode > len(solve.resonances):
            self.forget(solver)
            self.messages = [('warning', f'{heating.label}: steady_photons has no effect: this study found no light '
                                         f'for {heating.coupling.label}. The film is at {solver.film_heat.start:.4g} '
                                         'K')]
            return False
        made_of = (solve, *(load.dark_film for load in solver.optical_loads))
        solves = None if heat is None else heat.system.n_solves
        if (self._made_of is not None and len(self._made_of) == len(made_of) and self._left == solves
                and all(old is new for old, new in zip(self._made_of, made_of))):
            return False
        self.forget(solver)
        self._solve(solver, heating, optical, heat)
        self._made_of, self._left = made_of, None if heat is None else heat.system.n_solves
        return True

    # ---- the steady state ----
    def _solve(self, solver, heating, optical, heat) -> None:
        from .optomechanics import film_samples
        if solver.film_heat.name is None:
            raise ValueError(f'{heating.label}: needs a film_temperature feature')
        if solver.filled is not None or solver.holes is not None:
            raise ValueError(f'{heating.label}: steady_photons does not know the temperature of holes full of helium')
        if heat is None and heating.lumped_solid(solver) is None and not (heating.film_first
                                                                          and heating.surface_share == 1.0):
            raise ValueError(f'{heating.label}: {NO_SOLID}')
        gas_supply = self.supply == FROM_GAS
        if gas_supply and (solver.filling.kind in FIXED_AMOUNTS or solver.film_heat.vapour is None):
            raise ValueError(f'{heating.label}: {GAS_NEEDS}')
        coupling, space, model = heating.coupling, solver.static_space, solver.film_heat
        start, before = model.start, solver.profile.thickness.copy()
        for load in solver.optical_loads:
            load.dark_film.keep(solver)
        samples = film_samples(solver, optical, coupling.optical_mode, coupling.eps_helium, coupling.eps_ambient,
                               coupling.optical_normalisation)
        absorbed = absorbed_light(optical, coupling.optical_mode, heating.surface_share, heating.absorption_rate,
                                  samples=samples)
        power = self.photons * HBAR * samples.omega * absorbed.rate
        surface = power * np.bincount(space.positions(samples.facets), absorbed.surface.sum(axis=1),
                                      minlength=space.n_elements)
        to_film = heating.film_first
        lumped = heating.lumped_solid(solver)
        law = HeldFilm(solver, RESERVOIR if self.fed(solver) else CLOSED, surface if to_film else 0.0 * surface,
                       0.0 * surface if to_film else surface, isolated=heat is None and lumped is None)
        given = solver.profile.chemical_potential.copy()                       # mu_0 of the filling
        potential, film, lifted, solid_range = given, np.full(space.n_dofs, start), None, None
        cold = None                            # the film the heat physics gave without this light
        if heat is not None:
            if heat.system.n_solves != self._left:
                cold = self._beneath(solver, heat)
            density = 0.0 if absorbed.volume is None else power * absorbed.volume
            source = heat.Q_ext
            heat.Q_ext = source + heat.xp.asarray(np.broadcast_to(density, source.shape), dtype=source.dtype)
            heat.attach_surface_law(law)
        try:
            for _ in range(_ROUNDS):
                law.inject(potential)
                if heat is not None:
                    heat.step()
                    beneath = self._beneath(solver, heat)
                    self._follow(heat)
                elif lumped is not None:
                    inside = power * heating.lumped_share(absorbed, samples.mirror_factor)
                    beneath = np.full(space.n_dofs, _lumped_temperature(law, lumped, inside, start))
                else:
                    beneath = np.full(space.n_dofs, start)
                    _balance_gas(law, start)
                old, film = film, law.film_temperature(beneath)
                last = potential
                if gas_supply:
                    lifted = SPECIFIC_GAS_CONSTANT * start * np.log(law.gas_ratio)
                    potential = given - lifted
                self._take(solver, film, lifted)
                if not gas_supply:
                    potential = solver.profile.chemical_potential.copy()
                step = float(np.abs(film - old).max())
                moved = float(np.abs(potential - last).max()) / (SPECIFIC_GAS_CONSTANT * start)
                if step <= _SETTLED[0] * float(np.abs(film - start).max()) + _SETTLED[1] * start and moved <= 1e-9:
                    break
            else:
                raise RuntimeError(f'{heating.label}: solid, film and {self.photons:.4g} photons find no steady state '
                                   f'in {_ROUNDS} rounds (the film still changes by '
                                   f'{float(np.abs(film - old).max()):.2g} K). Take fewer photons')
        finally:
            if heat is not None:
                heat.Q_ext = source
                heat.detach_surface_law()
        if heat is not None:
            heat.rebuild_operator()                                           # of the solid alone, at its k(T)
            inside = np.asarray(entity_temperature(heat))
            solid_range = float(np.nanmin(inside)), float(np.nanmax(inside))
        elif lumped is not None:
            solid_range = (float(beneath[0]),) * 2
        change = solver.profile.thickness - before
        self._tell(solver, heating, law, power, film, solid_range, change)
        if cold is not None and float(np.abs(cold - start).max()) > noticed_heating(start):
            self.messages.append(('warning', (
                f"{heating.label}: heat '{heat.name}' has {_span(float(cold.min()), float(cold.max()))} K under the "
                f'film without this light, the temperature setting of the film is {start:.4g} K: hold the clamp of the '
                'solid at the temperature of the setting')))

    def _take(self, solver, film, lifted) -> None:
        space = solver.static_space
        values = np.full(int(space.dof_entities.max()) + 1, np.nan)
        values[space.dof_entities] = film
        weights = space.load(1.0)
        mean = float(weights @ film / weights.sum())
        solver.film_heat.take_rest(solver, mean, values, lifted)

    def _beneath(self, solver, heat) -> np.ndarray:
        found = entity_temperature(heat)[solver.static_space.dof_entities]
        missing = int(np.isnan(found).sum())
        if missing:
            raise ValueError(f"{solver.label}: heat '{heat.name}' has no single temperature at {missing} of the "
                             f'{len(found)} film points (the solid under the film needs a thermal conductivity there, '
                             'and no contact layer on its surface)')
        return found

    def _follow(self, heat) -> None:
        """k(T) and cp(T) of the solid at its present temperature."""
        wanted = heat._operator_materials | CAPACITY_MATERIALS | {'k'}
        for update in self._coupled():
            if wanted & set(update.grid_properties) and any(name == heat.name for name, _ in update.source_fields):
                update.apply_now(self._physics())

    # ---- what the user should know ----
    def _tell(self, solver, heating, law, power, film, solid_range, change) -> None:
        model, start = solver.film_heat, solver.film_heat.start
        mean, low, high = model.temperature, float(film.min()), float(film.max())
        self.numbers = {'steady_photons': self.photons, 'steady_absorbed_power': power, 'film_temperature': mean,
                        'film_temperature_min': low, 'film_temperature_max': high,
                        'solid_temperature_max': math.nan if solid_range is None else solid_range[1],
                        'steady_thickness_change_min': float(change.min()),
                        'steady_thickness_change_max': float(change.max())}
        fixed = solver.filling.kind in FIXED_AMOUNTS
        supply = ('nothing flows in along it: only the gas at the start temperature supplies it, so it is thinner '
                  'where it is warm' if self.supply == FROM_GAS else
                  'its amount of helium is held and moves inside the film to the warm places' if fixed else
                  'helium flows in along it from a cold place at the chemical potential of the filling, so it is '
                  'thicker where it is warm. A film that has no such way needs helium_supply gas')
        text = (f'{heating.label}: film at rest and waves are those under {self.photons:.4g} photons, which leave '
                f'{power:.3g} W as heat: film {_span(low, high)} K (without light {start:.6g} K)'
                + ('' if solid_range is None else f', solid {_span(*solid_range)} K')
                + f'. The waves take the helium of {mean:.6g} K, the mean over the film. The heat changes the '
                  f'thickness by {float(change.min()):+.3g} to {float(change.max()):+.3g} m; {supply}')
        if law.conductance is not None and law.conductance.any():
            text += ('. The substrate_conductance is taken as typed, although a Kapitza conductance grows about as '
                     'T^3: type that of the warm film')
        if heating.turned:
            text += ('. The photons are those of the driven light wave: it heats evenly around the axis. The light '
                     'that the film waves turn around, and the pattern that both make together, are not in this heat')
        if model.conductivity:
            text += '. Heat that flows along the film is left out of this steady state'
        self.messages = [('info', text)]
        away = max(high - mean, mean - low)
        if away > noticed_heating(mean):
            self.messages.append(('warning', (
                f'{heating.label}: the film is {low:.4g} to {high:.4g} K warm, but its waves take the helium of '
                f'{mean:.4g} K everywhere: the entropy differs by up to about {3.0 * away / mean:.0%} from that, and '
                'frequency and damping are uncertain accordingly. Fewer photons, or a better conducting solid, make it '
                'even')))


NO_SOLID = ('light heats the solid, whose temperature is not solved: name its heat_physics, or give '
            'solid_heat_capacity and solid_conductance')
GAS_NEEDS = ('helium_supply gas needs an evaporation feature and a filling that fixes the state of the gas '
             '(pressure_ratio, gas_pressure, helium_dose or reservoir_height): a film with a fixed amount of helium '
             'cannot dry into the gas')


def _span(low, high) -> str:
    return f'{low:.6g}' if high - low <= 1e-6 * high else f'{low:.6g} to {high:.6g}'


def _balance_gas(law, solid) -> None:
    """The closed gas of a law whose solid stays at `solid` [K]."""
    held = np.full(len(law.part), solid)
    for _ in range(_ROUNDS):
        law.linearise(held)
        flows = law.inflows()
        if flows is None:
            return law.settle(held)
        if float(np.abs(law.close(held, np.zeros_like(flows))).max()) <= 1e-13 * float(law.gas_ratio.max()):
            return law.settle(held)
    raise RuntimeError(f'{law.film.label}: the gas over the warm film finds no steady pressure')


def _lumped_temperature(law, solid, inside, start) -> float:
    """T [K] of a harmonic_heat.LumpedSolid that takes `inside` [W] and the heat of the law, with a bath at `start`
    [K]."""
    conductance, temperature, count = float(solid.stiffness[0, 0]), start, len(law.part)
    for _ in range(_ROUNDS):
        heat, slope = law.linearise(np.full(count, temperature))
        whole = conductance + float(law.areas @ slope)
        new = temperature + (inside - conductance * (temperature - start) - float(law.areas @ heat)) / whole
        flows, settled = law.inflows(), 0.0
        if flows is not None:
            responses = flows @ law.areas / whole
            changes = law.close(np.full(count, new), np.repeat(responses[:, None], count, axis=1))
            new += float(changes @ responses)
            settled = float(np.abs(changes).max()) / float(law.gas_ratio.max())
        step, temperature = abs(new - temperature), new
        if max(step / start, settled) <= 1e-12:
            law.settle(np.full(count, temperature))
            return temperature
    raise RuntimeError(f'{law.film.label}: solid and film find no steady temperature')
