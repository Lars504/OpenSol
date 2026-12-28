"""The solid under a film as a further field of the film waves: a heat physics of the same study gives its conduction,
heat capacity and cold places, so it warms and cools with each wave (host numpy). WarmSolid is the runtime of heat_physics
in substrate_conductance; light_heating.LightHeating extends it by the light."""
# The terms are those of FilmHeat.add_solid (thermal.py header): boundary conductance G between film and solid, every place
# of the solid at its own temperature. The waves are found with the solid at T0 and then solved again on the larger
# pencil (FilmHeatModel.settled); a driven film holds the solid at once. Azimuthal order m >= 1: the solid warms at that
# order (HarmonicHeat). On a vibrating solid Theta also pushes the solid by thermal expansion, and the strain makes heat.
# A flow of the film adds no term here: the heat between film and solid is that of the normal fluid, which is at rest.
from dataclasses import replace

import numpy as np

from ...model.definition_quantum import noticed_heating
from ..heat.harmonic_heat import HarmonicHeat
from ..heat.surface_law import entity_temperature
from .thermal import SOLID_TEMPERATURE, mode_groups, span

TEMPERATURE_COUPLING = 'heat_superfluid_temperature'   # = coupling.definitions_superfluid's (not imported)
SAME_WAVE = 0.5                # overlap below which a wave on the warm solid is another one than that found


def apart_text(heat, temperature, start, when='') -> str:
    """'' or what is wrong where the solid of a heat physics has other temperatures [K] under the film than `start`, the
    setting of the film; when: for a state of the solid that is not the present one."""
    temperature = temperature[~np.isnan(temperature)]
    if not (temperature.size and float(np.abs(temperature - start).max()) > noticed_heating(start)):
        return ''
    found = span(float(temperature.min()), float(temperature.max()))
    return (f"heat '{heat.name}' has {found} K under the film{when}, the temperature setting of the film is "
            f'{start:.4g} K: hold the clamp of the solid at the temperature of the setting')


def apart_solids(solver) -> list:
    """[(name, apart_text)] of every heat physics of the model (solver.other_solids) that nothing makes the film
    follow."""
    if solver.film_heat is None or solver.light_heating is not None and solver.light_heating.photons_at_rest:
        return []                              # light_rest tells it of the solid before the light
    found = []
    for heat in solver.other_solids():
        if heat.domain.mesh is solver.domain.mesh:
            text = apart_text(heat, entity_temperature(heat)[solver.static_space.dof_entities], solver.film_heat.start)
            if text:
                follow = '' if solver.time_stepper is not None else (             # refused in time
                    f', or let the film follow with the coupling {TEMPERATURE_COUPLING}')
                found.append((heat.name, f'{text}{follow}. Here the film and its waves are those at the setting all '
                                         'the same'))
    return found


class WarmSolid:
    """label: the feature, for texts; heat_solver() -> the heat physics (None: the solid keeps its temperature)."""

    def __init__(self, label, heat_solver=None):
        self.label, self._heat_solver = label, heat_solver
        self._solids, self._transfer = {}, None    # azimuthal order -> harmonic_heat solid; (film space, its P)
        self._expansion = None                 # (solid, wall_motion.SolidModes, b) of `expansion`
        self._warm = False                     # whether new linear films hold the solid

    def warms_solid(self, solver) -> bool:
        """The waves of this film have the temperature of the solid as a further field."""
        return self._heat_solver is not None

    def solid(self, solver, even=False):
        """HarmonicHeat of the present steady state of the heat physics, None: held at T0. It has the azimuthal order of
        the waves, or 0 (even)."""
        if self._heat_solver is None:
            return None
        heat, order = self._heat_solver(), 0 if even else solver.azimuthal_order
        known = self._solids.get(order)
        if known is None or known.solver is not heat or not known.is_current:
            if known is not None:
                known.release()
            self._solids[order] = known = HarmonicHeat(heat, order)
            if not even:
                self._transfer = None
            if known.regions_without_sink():
                raise ValueError(known.no_sink_text())
        return known

    def add_terms(self, solver, film) -> None:
        """SuperfluidFilmBase.add_linear_term, behind the film temperature."""
        if self._warm:
            solver.film_heat.heat.add_solid(self.solid(solver), self.transfer(solver, film.space),
                                            None if film.wall is None else self.expansion(solver))
    add_terms.runs_last = 2                    # after FilmHeatModel.add_terms

    def transfer(self, solver, space):
        """P of FilmHeat.add_solid."""
        solid = self.solid(solver)             # first: a new solid forgets the old P
        if self._transfer is None or self._transfer[0] is not space:
            self._transfer = space, solid.surface(space)
        return self._transfer[1]

    def expansion(self, solver):
        """b of FilmHeat.add_solid for the modes of the solid that vibrates under the film."""
        from ..mechanics.thermoelastic import thermal_stress
        from .wall_motion import solid_dofs
        solid, modes = self.solid(solver), solver.solid_modes
        if self._expansion is None or self._expansion[0] is not solid or self._expansion[1] is not modes:
            dofs, beta, _ = thermal_stress(solver.solid_physics)
            shape, used = np.zeros((dofs.n_dofs,) + modes.shapes.shape[1:]), solid_dofs(dofs, modes.elements)[0]
            shape[used] = modes.shapes
            self._expansion = solid, modes, np.column_stack([
                solid.strain_load(dofs, shape[..., k], beta) for k in range(shape.shape[-1])])
        return self._expansion[2]

    def take_solid(self, solver, warm) -> None:
        """Linear films made from now on hold the solid (warm) or keep it at T0."""
        warm = warm and self.warms_solid(solver)
        if warm != self._warm:
            self._warm = warm
            solver.drop_film()

    def settled(self, solver, modes) -> tuple:
        """The FilmModes found with the solid at T0, solved again with the solid that warms (header); ValueError for one
        that becomes another wave."""
        self.refuse(solver)
        if not (modes and self.warms_solid(solver)):
            return modes
        size, model = self.solid(solver).size, solver.film_heat
        groups, found = mode_groups(modes), []
        grown = [[replace(mode, extra={**mode.extra, SOLID_TEMPERATURE: np.zeros(size, dtype=np.complex128)})
                  for mode in group] for group in groups]
        self._warm = True                      # for new_film() alone: solver.film stays that of the search
        try:
            for start, group in zip(groups, grown):
                fresh = model.settled(solver, [group])
                self._check_same(solver, start, fresh)
                found += fresh
        finally:
            self._warm = False
        return tuple(found)

    def _check_same(self, solver, before, after) -> None:
        film = solver.film
        def product(first, second):
            return np.array([[np.vdot(one.eta, film.restoring_matrix @ other.eta)
                              + np.vdot(one.phi_amplitude, film.film_flux() @ other.phi_amplitude)
                              + (0.0 if film.wall is None else
                                 np.vdot(one.extra['solid'], film.wall.stiffness.real @ other.extra['solid'])
                                 + np.vdot(one.extra['solid_rate'], film.wall.mass @ other.extra['solid_rate']))
                              for other in second] for one in first])
        across, gram = product(before, after), product(before, before)
        kept = np.einsum('ij,ij->j', across.conj(), np.linalg.solve(gram, across)).real      # onto the span of `before`
        whole = np.array([product([mode], [mode])[0, 0].real for mode in after])
        for mode, overlap in zip(after, np.sqrt(np.maximum(kept / whole, 0.0))):
            if overlap < SAME_WAVE:
                nearest = min(before, key=lambda entry: abs(entry.omega - mode.omega))
                raise ValueError(
                    f'{solver.label}: with the warming of the solid ({self.label}) the wave at {nearest.frequency:.6g} '
                    f'Hz turns into another one at {mode.frequency:.6g} Hz (overlap {overlap:.2g}): film and solid '
                    'exchange heat too strongly for a wave of the film. Check substrate_conductance and the heat '
                    'capacity of the solid')

    def refuse(self, solver) -> None:
        """ValueError for a film whose heat cannot go into this solid (validation says the same earlier)."""
        if solver.film_heat is None or solver.film_heat.name is None:
            raise ValueError(f'{self.label}: needs a film_temperature feature')
        if solver.film_heat.follows_frequency:
            raise ValueError(f'{self.label}: leave conductivity, density and specific_heat of substrate_conductance '
                             'empty')
