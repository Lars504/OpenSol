"""Registry entry of physics/magnetic: magnetostatics, magnetic_fields_ac (it shares the mu_dc Params, so the
magnetostatics ones stay the first per name), magnetostatics_3d, magnetic_fields_ac_3d, magnetic_fields_transient,
then magnetic_fields_transient_3d, magnetic_fields_h_transient, magnetic_fields_h_transient_3d, magnetic_fields_h_ac,
magnetic_fields_h_ac_3d, magnetostrictive_vibration and magnetostrictive_vibration_3d. Loaded lazily by the registry
(__init__.py never imports it)."""
from .definition3d import register as _register_3d
from .definition_ac import register as _register_ac
from .definition_ac3d import register as _register_ac_3d
from .definition_h import register as _register_h
from .definition_h3d import register as _register_h_3d
from .definition_h_ac import register as _register_h_ac
from .definition_magnetostatics import register as _register_magnetostatics
from .definition_transient import register as _register_transient
from .definition_transient3d import register as _register_transient_3d
from .definition_vibration import register as _register_vibration
from .definition_vibration3d import register as _register_vibration_3d


def register(registry):
    """magnetostatics, magnetic_fields_ac, magnetostatics_3d, magnetic_fields_ac_3d, magnetic_fields_transient, then
    magnetic_fields_transient_3d, magnetic_fields_h_transient, magnetic_fields_h_transient_3d, magnetic_fields_h_ac,
    magnetic_fields_h_ac_3d, magnetostrictive_vibration, magnetostrictive_vibration_3d (type, template, selftests
    each)."""
    _register_magnetostatics(registry)
    _register_ac(registry)
    _register_3d(registry)
    _register_ac_3d(registry)
    _register_transient(registry)
    _register_transient_3d(registry)
    _register_h(registry)           # magnetic_fields_h_transient (reuses the magnetostatics / AC material Params)
    _register_h_3d(registry)        # magnetic_fields_h_transient_3d (reuses the magnetostatics_3d / AC 3D Params)
    _register_h_ac(registry)        # magnetic_fields_h_ac and _h_ac_3d (reuse the H transient types' rules and texts)
    _register_vibration(registry)   # magnetostrictive_vibration (after the magnetic and mechanics Params it reuses)
    _register_vibration_3d(registry)   # magnetostrictive_vibration_3d (reuses the 2D vibration and AC 3D Params)
