"""Coupling type heat_electric_pyroelectric: the temperature change T - T_ref of heat as the pyroelectric polarisation
P = p dT of electrostatics or electric_currents_transient on one triangle / tetrahedron mesh; discovered and registered
by definitions.register.

Equations and time handling in physics/potential/pyroelectric.py. The transfer hands over heat's element-centroid T - T0
(host float64 (n_elements,); T_ref = T0, the initial temperature setting) into the 'temperature_rise' slot. One-way: the
electrocaloric heat T p dE/dt is not returned to heat. A piezoelectric solid reads the same material property with the
dT of heat_solid_thermal_strain."""
from ..core.constants import TENSOR_MESH
from ..model.definition_helpers import evaluates_to, is_axisymmetric, merged_materials, mesh_kind_of
from ..model.schema import OPTIMIZATION_STUDY, CouplingType, Issue
from ..physics.potential.pyroelectric import PYROELECTRIC_ARRAYS, PYROELECTRIC_COUPLING, TEMPERATURE_RISE_SLOT
from .coupling_term import CouplingTerm
from .definitions import HEAT_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

ELECTROSTATICS_TYPE_NAME = 'electrostatics'   # = physics.potential's type names (not imported)
CURRENTS_TRANSIENT_TYPE_NAME = 'electric_currents_transient'
_GEOMETRY_SETTING = 'geometry'


def _temperature_rise(temperature, heat, electric):
    """CouplingTerm transform (T, heat, electric) -> heat's T - T0 [K] at the element centroids, host float64 from the
    solved rise: detectors heat by 1e-6 to 1e-3 K, which T in float32 (3e-5 K at 300 K) does not resolve. The solver
    checks shape and values."""
    if getattr(heat, 'window', None) is not None:
        raise TypeError(f"heat '{heat.name}' runs on a rectangular-cell mesh: the pyroelectric coupling needs one "
                        'triangle / tetrahedron mesh for both physics')
    return heat.system.centroid_values()


def _create_pyroelectric(ctx, coupling_spec, values, every):
    """Overwriting term of the electric physics' temperature_rise slot, right after heat steps and once before the first
    step of a time-dependent run (initial_transfer: heat's start state is the screened initial state)."""
    return CouplingTerm(coupling_spec.source, 'T', coupling_spec.target, TEMPERATURE_RISE_SLOT, _temperature_rise,
                        every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every), initial_transfer=True)


def _writes_pyroelectric(vctx, coupling_spec):
    return {TEMPERATURE_RISE_SLOT: ''}


def _validate_pyroelectric(vctx, coupling_spec, values):
    """Errors: a tensor mesh for either physics, an axisymmetric / planar mismatch, an optimization study; warning when
    no material sets a pyroelectric coefficient."""
    path = ('coupling', coupling_spec.name)
    issues, flags = [], []
    for name in (coupling_spec.source, coupling_spec.target):
        physics_spec, physics_type = physics_and_type(vctx, name)
        if physics_type is None:   # reported by the endpoint checks
            return []
        if mesh_kind_of(vctx, physics_spec) == TENSOR_MESH:
            issues.append(Issue('error', path, f"'{name}' runs on a rectangular-cell mesh: the pyroelectric coupling "
                                               'needs one triangle or tetrahedron mesh for both physics'))
        has_geometry = any(param.name == _GEOMETRY_SETTING for param in physics_type.settings)
        settings = vctx.values(physics_type.settings, physics_spec.settings) if has_geometry else {}
        if settings is None:   # reported at that physics
            return issues
        flags.append(is_axisymmetric(settings))
    if flags[0] != flags[1]:
        issues.append(Issue('error', path, f"exactly one of '{coupling_spec.source}' and '{coupling_spec.target}' is "
                                           'axisymmetric: give both physics the same geometry'))
    if vctx.spec.study.type == OPTIMIZATION_STUDY:
        issues.append(Issue('error', path, 'the pyroelectric coupling has no adjoint: not in an optimization study'))
    if not any(properties is None or any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0)
                                         for name in PYROELECTRIC_ARRAYS)
               for _, properties, _ in merged_materials(vctx)):
        issues.append(Issue('warning', path, 'no material sets pyroelectric_x / _y / _z: the temperature change has no '
                                             'electric effect'))
    return issues


PYROELECTRIC_TYPE = CouplingType(
    PYROELECTRIC_COUPLING, 'Pyroelectric effect (heat -> electrostatics / transient currents)', HEAT_TYPE_NAME,
    (ELECTROSTATICS_TYPE_NAME, CURRENTS_TRANSIENT_TYPE_NAME),
    summary='Lets a temperature change charge up a pyroelectric crystal, as in infrared motion and flame detectors. '
            'The materials need a pyroelectric coefficient; the reference temperature is the initial temperature of '
            'the heat physics.',
    description='Each transfer writes dT = T - T0 per element (T0: the T0 setting of heat, at which the crystal '
                'carries no extra polarisation) into the temperature_rise slot; the electric physics adds the '
                'polarisation P = p dT (material pyroelectric_x / _y / _z) to D: the load int P . grad v, bound charge '
                '-div P. electrostatics: the charge of the whole change since T0 with nothing leaked away: an open '
                'plate shows V = p dT d / (eps0 eps_dc), a shorted one the electrode charge p dT per area. '
                'electric_currents_transient: only changes of P drive currents (a shorted detector gives I = p A '
                'dT/dt); the state at the start is taken as compensated by surface charge. There P runs linearly to '
                'each transferred value over the next interval between transfers: the current is one such interval '
                'late, the charge exactly the change of p dT. temperature_change features of the electric physics add '
                'to dT. One element mesh (triangles or tetrahedra) for both physics, planar, axisymmetric or 3D '
                'alike; not in optimization studies. One-way: the heat a changing field releases (electrocaloric '
                'effect, T p dE/dt) is not returned. A piezoelectric solid takes its dT from heat_solid_thermal_strain '
                'instead.',
    create=_create_pyroelectric,
    validate=_validate_pyroelectric,
    writes=_writes_pyroelectric,
    mesh_transfer=None)


def _selftest_cases():
    """The pyroelectric SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_pyroelectric import PYROELECTRIC_CASES
    return PYROELECTRIC_CASES


def register(registry, physics):
    """heat_electric_pyroelectric, then its selftest loader, when heat and electrostatics are registered
    (electric_currents_transient registers with electrostatics, one package)."""
    if HEAT_TYPE_NAME not in physics.names or ELECTROSTATICS_TYPE_NAME not in physics.names:
        return
    registry.register_coupling(PYROELECTRIC_TYPE)
    registry.register_selftests(_selftest_cases)
