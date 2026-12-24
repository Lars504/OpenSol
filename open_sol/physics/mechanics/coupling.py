"""Heat -> solid mechanics transfer: the heat temperature rise T - T0 into the solid's temperature_rise slot (T0 of the
heat physics is the stress-free temperature), and the term that carries it to beam, frame, plate and shell."""
from ...core.constants import DTYPE
from ...coupling.coupling_term import CouplingTerm
from ...coupling.index_terms import after_source_step

STRUCTURE_TIMING_TEXT = (   # of the descriptions of the couplings that heat_to_structure creates
    'time_dependent: the initial temperature before the first step, then after each heat step, so every step of the '
    'structure sees the temperature at its start (one coupling interval old); a quasi_static run ends with one more '
    'solve on the final temperature, the steps with inertia keep that lag.')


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


class HeatToStructure(CouplingTerm):
    """Heat -> beam, frame, plate or shell: after the flush of a run a quasi_static target whose steps have reached its
    end solves once more on the final temperature (final_temperature.FinalTemperature; one whose last window is still
    open steps over it with that temperature anyway)."""

    def __init__(self, runner, *args, **options):
        super().__init__(*args, **options)
        self._runner = runner

    def flush(self, physics_by_name):
        super().flush(physics_by_name)
        target = physics_by_name[self.target]
        if self._runner.t - target.time < 0.5 * self._runner.dt_sync:
            target.solve_final_temperature()


def heat_to_structure(ctx, coupling_spec, slot, every) -> HeatToStructure:
    """The term of a coupling type heat -> a structure with FinalTemperature: T - T0 into its source slot."""
    return HeatToStructure(ctx.sim.runner, coupling_spec.source, 'T', coupling_spec.target, slot,
                           make_temperature_rise_transform(tuple(ctx.domain.materials.shape), ctx.xp), every=every,
                           name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every),
                           initial_transfer=True)
