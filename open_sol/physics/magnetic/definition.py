"""Registry entry of physics/magnetic: magnetostatics, magnetic_fields_ac (it shares the mu_dc Params, so the
magnetostatics ones stay the first per name), magnetostatics_3d, magnetic_fields_ac_3d, then
magnetic_fields_transient. Loaded lazily by the registry (__init__.py never imports it)."""
from .definition3d import register as _register_3d
from .definition_ac import register as _register_ac
from .definition_ac3d import register as _register_ac_3d
from .definition_magnetostatics import register as _register_magnetostatics
from .definition_transient import register as _register_transient


def register(registry):
    """magnetostatics, magnetic_fields_ac, magnetostatics_3d, magnetic_fields_ac_3d, then magnetic_fields_transient
    (type, template, selftests each)."""
    _register_magnetostatics(registry)
    _register_ac(registry)
    _register_3d(registry)
    _register_ac_3d(registry)
    _register_transient(registry)
