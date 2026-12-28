"""The feature solid_motion of a flat film: how the solid under it moves in a run in time (wall_in_time.py)."""
from ...core.constants import TRIANGLE_MESH
from ...core.solver_base import ResultNotSolved
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, feature_path
from .definition_common import MOTION_COUPLING, on_vibrating_solid

SOLID_MOTION_FEATURE = 'solid_motion'
_NEEDS = f'needs a {TIME_DEPENDENT_STUDY} study with the coupling {MOTION_COUPLING}'


def _result(session, solver, runtime, feature_spec, options):
    wall = None if solver.time_stepper is None else solver.time_stepper.wall
    if wall is None or not wall.history.times:
        raise ResultNotSolved(f"{SOLID_MOTION_FEATURE} '{feature_spec.name}': {_NEEDS}, and none has run")
    return {**wall.history.result(), 'notes': wall.solid.notes()}


def _validate(vctx, physics_spec, feature_spec, values):
    if vctx.study_type == TIME_DEPENDENT_STUDY and on_vibrating_solid(vctx, physics_spec):
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec), f'{_NEEDS}: its result will be missing')]


SOLID_MOTION = FeatureType(
    SOLID_MOTION_FEATURE, 'Motion of the solid', 'monitor', None, result_kind='timeseries',
    summary='Records how the solid under the film swings, in both directions, after every time step.',
    description='Needs the coupling solid_superfluid_motion in a time_dependent study. a_x, a_y (times, modes) [m]: '
                'displacement of each vibration mode at the place where it moves most, of its two partners: x ~ '
                'cos(m phi), and y, the same turned by 90 degrees / m (m: azimuthal_order of the solid; phi '
                'counter-clockwise from the x axis of the view from above; m = 0: y is 0). For m = 1 (a_x, a_y) is the '
                'direction of the swing; vortices turn it slowly, by pi x splitting x time. Positive: the rim on the '
                '+x side goes outwards, or up if it moves more that way. v_x, v_y [m/s]; energy [J] of the solid '
                'without its helium; frequency [Hz] and loss_rate [1/s] of the modes without helium; values = a_x of '
                'the mode with the most energy (mode). The film moves with it: a series holds the lines of all joint '
                'modes. Steps of length a lower every frequency f to atan(pi f a) / (pi a), 0.8 % at 20 steps per '
                'period, and splittings by three times that share.',
    apply=lambda ctx, solver, feature_spec, values, selection: None,
    result=_result, validate=_validate, grids=(TRIANGLE_MESH,))
