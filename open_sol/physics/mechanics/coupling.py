"""Heat -> mechanics transfer: the heat temperature rise T - T0 into the temperature_rise slot of a solid, beam, frame,
plate or shell (T0 of the heat physics is the stress-free temperature), and the term that carries it and the moisture
swelling, with their times in a time_dependent run."""
import math

from ...core.constants import DTYPE
from ...coupling.coupling_term import CouplingTerm
from ...coupling.index_terms import after_source_step
from .final_temperature import FinalTemperature

STRUCTURE_TIMING_TEXT = (   # of the descriptions of the couplings that heat_to_structure creates
    'time_dependent: the initial temperature before the first step, then after each heat step, so every step of the '
    'structure sees the temperature at its start (one coupling interval old); a quasi_static run ends with one more '
    'solve on the final temperature, the steps with inertia keep that lag.')

SOLID_TIMING_TEXT = (   # of heat_solid_thermal_strain and moisture_solid_swelling
    'time_dependent: one transfer before the first step, so the first solve and the start state of a solid with '
    'inertia hold the start value of the source, then one after each step of the source. A linear solid without '
    'inertia is in equilibrium with the value of the same time at every sample (a steady source, solved anew at every '
    'step: with the value of the step before, and at the end with the last one). A nonlinear solid goes over each step '
    'from the value of the step before to the one at the start of the step (one coupling interval old, first order in '
    'the step); a quasi_static run ends with its last step taken again up to the final value. Steps with inertia '
    '(newmark, generalized_alpha) keep that lag to the end.')


def make_temperature_rise_transform(grid_shape, xp):
    """transform(T, heat, solid) of a CouplingTerm: heat.temperature_rise() (solve precision, window) into one
    persistent full-grid float32 buffer of array module xp (the run backend's; PML ring 0: the solid solves on the
    window only); a heat on a triangle / tetrahedron mesh (no window) gives one value per element, copied whole."""
    temperature_rise = xp.zeros(grid_shape, dtype=DTYPE)

    def transform(T, heat, solid=None):
        window = getattr(heat, 'window', None)
        if window is None:
            temperature_rise[...] = heat.temperature_rise()
        else:
            temperature_rise[window] = heat.temperature_rise()
        return temperature_rise
    return transform


class StrainTerm(CouplingTerm):
    """Temperature or swelling -> a solid or structure: transferred once before the first step, and a quasi-static
    target ends the run on the final value. A target that steps in time (final_temperature.FinalTemperature) solves its
    last step again when its steps have reached the end of the run (one whose last window is still open steps over it
    with the final value anyway). A linear solid without inertia (dt_limit inf) solves at every tick with the value of
    that time, the end included; only a source step that the flush itself took (a source of every > 1 stopped inside its
    window, a steady source) comes after its last solve: it solves again here."""

    def __init__(self, runner, *args, **options):
        super().__init__(*args, initial_transfer=True, **options)
        self._runner = runner

    def flush(self, physics_by_name):
        runner, target = self._runner, physics_by_name[self.target]
        late = runner.flushed_last(self) and self._source_changed(physics_by_name)
        super().flush(physics_by_name)
        if isinstance(target, FinalTemperature):
            if runner.t - target.time < 0.5 * runner.dt_sync:
                target.solve_final_temperature()
        elif late and math.isinf(target.dt_limit()):
            target.step(runner.t, math.inf)


def heat_to_structure(ctx, coupling_spec, slot, every) -> StrainTerm:
    """The term of a coupling type heat -> a solid or structure: T - T0 into its source slot."""
    return StrainTerm(ctx.sim.runner, coupling_spec.source, 'T', coupling_spec.target, slot,
                      make_temperature_rise_transform(tuple(ctx.domain.materials.shape), ctx.xp), every=every,
                      name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every))
