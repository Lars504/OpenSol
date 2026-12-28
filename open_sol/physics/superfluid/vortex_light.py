"""What light and heat do to the vortices of a film at rest: rho_s d at the temperature of every place, and how much of
the energy of a vortex comes from the pull of the light, how much from the heat. Host numpy."""
# Energy. W of a vortex goes with D = rho_s d of the film at rest (vortex_traps.py, vortex_outline.py): it seeks small
# D. Light changes D twice, on a wide pattern dW = e0 dD ln(l / a0), l its size; f: restoring force of the film:
#   pull   dh = hbar pull / f > 0 where it is bright: a hill of W
#   heat   dh = s theta / f > 0 where it is warm, whoever supplies the film: helium flows along it without friction. The
#          gas alone (helium_supply gas, light_rest.py) makes the whole film thinner, not its pattern another one.
#          d rho_s < 0 where it is warm, a trap: it wins where s / (f h) < |d ln rho_s / dT|, with f = 3 alpha / h^4
#          on films thinner than some 3 nm at 0.8 to 1.5 K, 1 nm at 0.5 K (alpha 2.6e-24 m^5/s^2), never on thick ones.
# D is local, rho_s(T(x)) d(x), in the flow, in W, on pins and in the pressure of the flow at rest. Waves take rho_s of
# one mean temperature (light_rest.py).
#
# Shares. The film at rest is solved again without the pull and without the heat, everything else as it is, W taken at
# the same places: share = W - W without. The two shares miss the whole change by their product (second order), and by
# density and surface tension of the warm helium, which stay (2e-5 and 3e-3 at 0.14 K more).
#
# Return flow. Evaporation from warm places is fed by a superflow u along the film. It pushes a vortex with kappa D u
# as any flow does, but has sources (div D u = J), so no energy W describes it: only its size is told, against the
# escape_speed of the traps. Its pressure rho_s u^2 / 2 is left out too.
from contextlib import contextmanager
from dataclasses import replace
from functools import partial

import numpy as np

from .light_pattern import LightPattern

SHARE_COLUMNS = (('depth_by_pull', 'J'), ('depth_by_heat', 'J'))       # of a trap_table on a film that heat warms
RETURN_BESIDE = 0.02           # x the speed of the vortices, for ways that leave it out
RETURN_NOTICED = 0.5           # x the escape_speed of a trap: from here on a return flow is a warning


def film_temperature(solver) -> np.ndarray:
    """(n_dofs,) T [K] of the film: that of the solid below when a heat physics is coupled, else the typed one."""
    entities = solver.static_space.dof_entities
    if not is_warmed(solver):
        return np.full(len(entities), float(solver.helium.temperature))
    return np.asarray(solver.film_heat.surface_temperature[entities], dtype=np.float64)


def is_warmed(solver) -> bool:
    """A heat physics or light gives the film at rest a temperature of its own."""
    return solver.film_heat is not None and solver.film_heat.surface_temperature is not None


def local_helium(solver, quadrature=False):
    """solver.HeliumState whose superfluid fraction is that at the temperature of each dof (or quadrature point)."""
    helium = solver.helium
    if not is_warmed(solver):
        return helium
    warm = film_temperature(solver)
    if quadrature:
        warm = solver.static_space.values_at_quadrature(warm)
    return replace(helium, superfluid_fraction=partial(helium.superfluid_fraction, at=warm))


def film_mass(solver, thickness) -> np.ndarray:
    """(n_dofs,) D = rho_s d [kg/m^2]."""
    helium = local_helium(solver)
    return helium.density * np.asarray(helium.superfluid_fraction(thickness)) * thickness


def pulling_light(solver) -> list:
    """Names of the static potentials that are light."""
    return ([name for name, own in solver._static_potentials.items()
             if isinstance(getattr(own, '__self__', None), LightPattern)]
            + [load.name for load in solver.optical_loads if load.values is not None])


@contextmanager
def _left_out(solver, names, heat):
    """The film at rest without the static potentials `names`, or without its heat, and without the pressure of the
    flow of its vortices."""
    model, vortices = solver.film_heat, solver.vortices
    kept = solver._static_potentials, solver.helium, model.surface_temperature, model.lifted
    resting = None if vortices is None else vortices._resting
    try:
        solver._static_potentials = {name: own for name, own in kept[0].items() if name not in names}
        if heat:
            model.surface_temperature = model.lifted = None
            solver.helium = replace(solver.helium,
                                    superfluid_fraction=model.helium_at(model.start).superfluid_fraction)
        if vortices is not None:
            vortices._resting = True
        yield
    finally:
        solver._static_potentials, solver.helium, model.surface_temperature, model.lifted = kept
        if vortices is not None:
            vortices._resting = resting


class LightShares:
    """Module header, for a film at rest that heat warms: thickness and mass (n_dofs,) of the film without the pull of
    the light (`no_pull`, None: nothing pulls) and without the heat (`no_heat`)."""

    def __init__(self, solver, thickness):
        self.thickness, self.mass = thickness, film_mass(solver, thickness)
        names = pulling_light(solver)
        self.no_pull = self._rest(solver, names, False) if names else None
        self.no_heat = self._rest(solver, (), True)

    def _rest(self, solver, names, heat) -> tuple:
        with _left_out(solver, names, heat):
            thickness = solver.rest_state(start=self.thickness, warn=False)[0].thickness
            return thickness, film_mass(solver, thickness)

    def of(self, value, energy) -> tuple:
        """(share of the pull, share of the heat) of energies `value`; energy(film): the same energies with a FilmFlow
        or RoundFilm on `no_pull` or `no_heat`."""
        return (0.0 * value if self.no_pull is None else value - energy(self.no_pull),
                value - energy(self.no_heat))

    @staticmethod
    def _pull_remedy(solver) -> str:
        if solver.vortices is None or not solver.vortices.outline:
            return 'Add light_pattern with as many photons'
        if solver.light_heating.coupling.typed_light is None:
            return 'Add optical_deformation with as many photons'
        return 'optical_deformation adds it, but needs a light model that is solved instead of typed light'

    def note(self, solver) -> str:
        """How much each moves D, and whether the heat works with the pull or against it."""
        weights, cold = solver.static_space.load(1.0), self.no_heat

        def span(values):
            return f'{100.0 * float(values.min()):+.2g} to {100.0 * float(values.max()):+.2g} %'
        fraction = self.mass / self.thickness * cold[0] / cold[1] - 1.0
        text = (f'The heat changes rho_s h, which a vortex wants small, by {span(self.mass / cold[1] - 1.0)} '
                f'(thickness {span(self.thickness / cold[0] - 1.0)}, superfluid fraction {span(fraction)})')
        if self.no_pull is None:
            missing = '' if solver.light_heating is None else (
                ': the film has the heat of the light without its pull. ' + self._pull_remedy(solver))
            return f'{text}. No light pulls on this film{missing}'
        pull, heat = self.mass - self.no_pull[1], self.mass - cold[1]
        pull, heat = (own - float(weights @ own / weights.sum()) for own in (pull, heat))
        along = float(weights @ pull ** 2)
        text += f', the pull of the light by {span(self.mass / self.no_pull[1] - 1.0)}'
        if along > 0.0:
            times = float(weights @ (pull * heat)) / along
            text += (f'. The pattern that the pull makes is in that of the heat {times:+.2g} times (below 0: '
                     'turned over; below -1 hills of the pull become traps)')
        return text + ('. The shares by pull and by heat are the energy less that of the film without the one or the '
                       'other, at the same place')


def return_flow_texts(solver, traps, beside=None) -> tuple:
    """(notes, warnings) about the superflow that feeds the evaporation; traps: (place, pass (2,) [m] on the drawing or
    None: anywhere on the film, escape speed [m/s]) of each; beside: instead, the largest speed [m/s] of
    vortices whose paths leave it out: a warning where it is not small against that."""
    law, light = solver.evaporation, solver.light_heating
    speeds, whole = None if light is None or light.rest is None else light.rest.returning, True
    if speeds is not None:
        speeds, whole = speeds
    elif law is not None and law.evaporating is not None:
        speeds = law.return_speeds()
    if speeds is None or not speeds.any():
        return [], []
    text = (f'What evaporates where the film is warm comes back as superflow along it, up to {speeds.max():.2g} m/s. '
            'It pushes vortices as any flow does, but ')
    if beside is not None:
        text += f'is left out of the ways of the vortices here, which go at up to {beside:.2g} m/s'
        return ([], [text]) if speeds.max() > RETURN_BESIDE * beside else ([text], [])
    text += 'is not in their energy: depths and times held are those without it'
    if not whole:
        text += ('. Helium that comes in from outside to replace a net loss is missing in this speed: a held_edge '
                 'where the film is fed adds it')
    middles = solver.static_space.points.mean(axis=1)
    ratios = [float(speeds[_near(middles, place, outlet)].max(initial=0.0)) / escape for place, outlet, escape in traps]
    if not ratios:
        return [text], []
    worst = int(np.argmax(ratios))
    text += f'. Near trap {worst + 1} it reaches {ratios[worst]:.2g} of the escape_speed'
    return ([], [f'{text}: it can carry vortices out']) if ratios[worst] >= RETURN_NOTICED else ([text], [])


def _near(middles, place, outlet):
    """Which elements lie around a trap up to the distance of its pass."""
    if place is None:
        return slice(None)
    away = np.linalg.norm(middles - place, axis=1)
    return away <= max(float(np.linalg.norm(np.subtract(outlet, place))), float(away.min()))
