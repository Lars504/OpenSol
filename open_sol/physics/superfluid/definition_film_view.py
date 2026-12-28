"""The automatic result 'film_view' of every film type: what a picture of the solved film needs (film_view.py)."""
from ...core.backend import to_host
from ...core.mirror import mirror_faces
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType
from .definition_common import is_solid

FILM_VIEW = 'film_view'


def set_up(ctx, solver, physics_spec, values) -> None:
    """The drawn materials, the mirror planes and, for a run in time, the record of its states."""
    solver.mirror_sides = tuple(mirror_faces(ctx.spec))
    materials = []
    for region in ctx.material_regions:
        mask = solver._window_values(to_host(region.mask)).astype(bool)
        if mask.any():
            materials.append((region.name, mask, is_solid(region.properties)))
    solver.view_materials = tuple(materials)
    if ctx.study_type == TIME_DEPENDENT_STUDY and not solver.time_stepper.still:
        from .film_view import FilmStates
        solver.view_states = solver.time_stepper.add_record(FilmStates())


def _result(session, solver, runtime, feature_spec, options) -> dict:
    from .definition_light import PATTERN_FEATURE
    from .definition_vortices import MOTION_FEATURE
    from .film_view import film_scene
    name = next(name for name, own in session.physics.items() if own is solver)
    physics_spec = session.spec.physics_by_name(name)
    history, light = None, []
    for feature in physics_spec.features:
        runtime = session.features.get((name, feature.name))
        if feature.type == MOTION_FEATURE and runtime is not None:
            history = runtime.history(solver)
        elif feature.type == PATTERN_FEATURE and runtime is not None:
            light.append(runtime)
    scene = film_scene(solver, title=session.spec.title or name, vortex_history=history, light_patterns=light)
    return {'kind': FILM_VIEW, 'scene': scene.to_arrays()}


AUTOMATIC_RESULTS = (FeatureType(
    FILM_VIEW, 'Picture of the film', 'monitor', None, result_kind=FILM_VIEW, result=_result,
    description='The film as the pictures and the film page show it: its thickness, waves, vortices and currents, the '
                'helium in corners and full holes, and the solid. Always there, no feature needed; after a sweep it '
                'shows the last value.'),)
