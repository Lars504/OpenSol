"""The topic modules of the superfluid film types (damping, heat, optics, vortices, ..): one entry in TOPICS adds a
definition_<topic>.py to every film type."""
# A topic module may define, each optional:
#   FEATURES                    FeatureTypes of every film type
#   FLAT_FEATURES, AXISYMMETRIC_FEATURES   those of 'superfluid_film' or 'superfluid_film_axisymmetric' alone
#   SETTINGS                    Params of every film type
#   STUDIES                     study type names it adds to supported_studies
#   SOURCE_SLOTS                {slot: (unit, meaning)}; its apply calls solver.add_source_slot
#   SCALARS                     {scalar name: help text} its time stepper adds to solver.scalars()
#   validate(vctx, physics_spec, values) -> [Issue], called once per film physics
#   set_up(ctx, solver, physics_spec, values), called once after the solver exists, before the features
# Studies that solve modes also belong into definition_common.EIGEN_STUDIES, features that drive the film in a frequency
# response into definition_common.DRIVE_FEATURES. A topic imports definition_common, never this module.
from .definition_common import AXISYMMETRIC_TYPE_NAME

TOPICS = ()


def _collected(name) -> tuple:
    return tuple(entry for topic in TOPICS for entry in getattr(topic, name, ()))


def topic_features(type_name) -> tuple:
    """FeatureTypes the topics add to a film type."""
    own = 'AXISYMMETRIC_FEATURES' if type_name == AXISYMMETRIC_TYPE_NAME else 'FLAT_FEATURES'
    return _collected('FEATURES') + _collected(own)


def topic_settings() -> tuple:
    return _collected('SETTINGS')


def topic_studies() -> tuple:
    return tuple(dict.fromkeys(_collected('STUDIES')))


def topic_slots() -> dict:
    return {slot: entry for topic in TOPICS for slot, entry in getattr(topic, 'SOURCE_SLOTS', {}).items()}


def topic_scalars() -> dict:
    return {name: text for topic in TOPICS for name, text in getattr(topic, 'SCALARS', {}).items()}


def topic_issues(vctx, physics_spec, values) -> list:
    return [issue for topic in TOPICS if hasattr(topic, 'validate')
            for issue in topic.validate(vctx, physics_spec, values)]


def set_up_topics(ctx, solver, physics_spec, values):
    """The solver, after every topic's set_up."""
    for topic in TOPICS:
        if hasattr(topic, 'set_up'):
            topic.set_up(ctx, solver, physics_spec, values)
    return solver
