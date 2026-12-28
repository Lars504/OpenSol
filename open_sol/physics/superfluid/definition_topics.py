"""The topic modules of the superfluid film types (damping, heat, optics, vortices, ..): one entry in TOPICS adds a
definition_<topic>.py to every film type."""
# A topic module may define, each optional:
#   FEATURES                    FeatureTypes of every film type
#   FLAT_FEATURES, AXISYMMETRIC_FEATURES, SURFACE_FEATURES   those of 'superfluid_film', 'superfluid_film_axisymmetric' or
#                               'superfluid_film_3d' alone (the 3D type puts every feature on tetrahedra itself)
#   NOT_ON_SURFACES             names of its FEATURES that the 3D type leaves out
#   AUTOMATIC_RESULTS           FeatureTypes of results that need no feature, of every film type
#   SETTINGS                    Params of every film type; AXISYMMETRIC_SETTINGS, SURFACE_SETTINGS (.. FLAT_) as FEATURES
#   STUDIES                     study type names it adds to supported_studies of every film type
#   FLAT_STUDIES, AXISYMMETRIC_STUDIES, SURFACE_STUDIES   those of one film type alone
#   SOURCE_SLOTS                {slot: (unit, meaning)}; its apply calls solver.add_source_slot
#   SCALARS                     {scalar name: help text} it adds to solver.scalars(), of every film type;
#                               AXISYMMETRIC_SCALARS, SURFACE_SCALARS (.. FLAT_) as FEATURES
#   validate(vctx, physics_spec, values) -> [Issue], called once per film physics
#   set_up(ctx, solver, physics_spec, values), called once after the solver exists, before the features
# Studies that solve modes also belong into definition_common.EIGEN_STUDIES, features that drive the film in a frequency
# response into definition_common.DRIVE_FEATURES. A topic imports definition_common, never this module.
from . import (definition_corners, definition_driven, definition_film_view, definition_filling, definition_light,
               definition_light_coupling, definition_light_heating, definition_nonlinear, definition_optomechanics,
               definition_swing, definition_thermal, definition_typed_light, definition_vortex_count,
               definition_vortices, definition_vortices_3d, definition_vortices_outline)
from .definition_common import AXISYMMETRIC_TYPE_NAME, FILM_TYPE_NAME, SURFACE_TYPE_NAME

TOPICS = (definition_optomechanics, definition_thermal, definition_vortices, definition_nonlinear, definition_filling,
          definition_corners, definition_film_view, definition_light, definition_vortices_3d, definition_vortices_outline,
          definition_driven, definition_vortex_count, definition_typed_light, definition_light_heating,
          definition_swing, definition_light_coupling)

_OWN_FEATURES = {FILM_TYPE_NAME: 'FLAT_FEATURES', AXISYMMETRIC_TYPE_NAME: 'AXISYMMETRIC_FEATURES',
                 SURFACE_TYPE_NAME: 'SURFACE_FEATURES'}


def _own(type_name, kind) -> str:
    """Attribute of a topic with the STUDIES, SETTINGS or SCALARS of one film type."""
    return _OWN_FEATURES[type_name].replace('FEATURES', kind)


def _collected(name) -> tuple:
    return tuple(entry for topic in TOPICS for entry in getattr(topic, name, ()))


def topic_features(type_name) -> tuple:
    """FeatureTypes the topics add to a film type."""
    own = _OWN_FEATURES[type_name]
    left_out = _collected('NOT_ON_SURFACES') if type_name == SURFACE_TYPE_NAME else ()
    return tuple(feature for feature in _collected('FEATURES') if feature.name not in left_out) + _collected(own)


AUTOMATIC_RESULTS = _collected('AUTOMATIC_RESULTS')


def topic_settings(type_name) -> tuple:
    return _collected('SETTINGS') + _collected(_own(type_name, 'SETTINGS'))


def topic_studies(type_name) -> tuple:
    """Study type names the topics add to a film type."""
    return tuple(dict.fromkeys(_collected('STUDIES') + _collected(_own(type_name, 'STUDIES'))))


def topic_slots() -> dict:
    return {slot: entry for topic in TOPICS for slot, entry in getattr(topic, 'SOURCE_SLOTS', {}).items()}


def topic_scalars(type_name) -> dict:
    return {name: text for kind in ('SCALARS', _own(type_name, 'SCALARS')) for topic in TOPICS
            for name, text in getattr(topic, kind, {}).items()}


def topic_issues(vctx, physics_spec, values) -> list:
    return [issue for topic in TOPICS if hasattr(topic, 'validate')
            for issue in topic.validate(vctx, physics_spec, values)]


def set_up_topics(ctx, solver, physics_spec, values):
    """The solver, after every topic's set_up."""
    for topic in TOPICS:
        if hasattr(topic, 'set_up'):
            topic.set_up(ctx, solver, physics_spec, values)
    return solver
