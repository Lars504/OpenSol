"""Coupling types of electromigration: currents_migration_wind (electric field of electric_currents),
heat_migration_temperature (temperature and its gradient of heat) and solid_migration_stress (hydrostatic stress of a
solid as the start stress); discovered and registered by definitions.register.

One triangle / tetrahedron mesh for both physics; the values are per element. One-way: a void changes neither the
current nor the temperature, and the migration stress does not load the solid."""
import math

import numpy as np

from ..core.backend import to_host
from ..core.constants import TENSOR_MESH
from ..model.definition_helpers import is_axisymmetric, mesh_kind_of
from ..model.schema import OPTIMIZATION_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue
from .coupling_term import CouplingTerm
from .definitions import CURRENTS_TYPE_NAME, HEAT_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

MIGRATION_TYPE_NAME = 'electromigration'   # = the type names of physics.migration and physics.mechanics (not imported)
SOLID_TYPES = ('solid_mechanics', 'solid_mechanics_3d')
# = the coupling names in physics/migration/definition.py
FIELD_COUPLING, TEMPERATURE_COUPLING = 'currents_migration_wind', 'heat_migration_temperature'
STRESS_COUPLING = 'solid_migration_stress'
_FIELD_SLOT, _TEMPERATURE_SLOT, _STRESS_SLOT = 'electric_field', 'temperature_state', 'initial_stress'
_NORMAL_STRESSES = ('stress_xx', 'stress_yy', 'stress_zz')
_GEOMETRY_SETTING = 'geometry'


def _host(array) -> np.ndarray:
    return np.asarray(to_host(array), dtype=np.float64)


# ---- transforms (CouplingTerm: source value, source solver, target solver) ----
def _electric_field(_, currents, migration):
    """E [V/m], host float64 (d, n_elements)."""
    state = currents.state()
    return np.stack([_host(state[f'E_{axis}']) for axis in 'xyz'[:migration.domain.mesh.points.shape[1]]])


def _temperature_state(_, heat, migration):
    """T [K] at the element centroids and its element-mean gradient [K/m], host float64 (1 + d, n_elements)."""
    if getattr(heat, 'window', None) is not None:
        raise TypeError(f"heat '{heat.name}' runs on a rectangular-cell mesh: electromigration needs one triangle / "
                        'tetrahedron mesh for both physics')
    temperature = heat.T0 + np.asarray(heat.system.centroid_values(), dtype=np.float64)
    return np.concatenate([temperature[None], _host(heat.temperature_gradient())])


def _start_stress(_, solid, migration):
    """Mean of the normal stresses [Pa] per element, host float64; None (no transfer) once the metal has moved on."""
    if migration.started:
        return None
    if math.isfinite(solid.dt_limit()):
        raise ValueError(f"solid '{solid.name}' steps in time (structural dynamics): the start stress of the metal "
                         'must be a static state')
    state = solid.state()
    return sum(_host(state[name]) for name in _NORMAL_STRESSES) / 3.0


# ---- create (worker thread, run backend) ----
def _create(source_field, slot, transform, also_reads=()):
    """CouplingType.create of one slot; also once before the first step, which already needs the value."""
    def create(ctx, coupling_spec, values, every):
        return CouplingTerm(coupling_spec.source, source_field, coupling_spec.target, slot, transform, every=every,
                            name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every),
                            also_reads=tuple((coupling_spec.source, name) for name in also_reads),
                            initial_transfer=True)
    return create


# ---- validation (CPU) ----
def _shared_issues(vctx, coupling_spec):
    """Rules of every coupling here: no rectangular-cell mesh, the same planar / axisymmetric geometry, no optimization
    study; None when an endpoint is unknown (reported there)."""
    path, issues, flags = ('coupling', coupling_spec.name), [], []
    for name in (coupling_spec.source, coupling_spec.target):
        physics_spec, physics_type = physics_and_type(vctx, name)
        if physics_type is None:
            return None
        if mesh_kind_of(vctx, physics_spec) == TENSOR_MESH:
            issues.append(Issue('error', path, f"'{name}' runs on a rectangular-cell mesh: this coupling needs one "
                                               'triangle or tetrahedron mesh for both physics'))
        has_geometry = any(param.name == _GEOMETRY_SETTING for param in physics_type.settings)
        settings = vctx.values(physics_type.settings, physics_spec.settings) if has_geometry else {}
        if settings is None:   # reported at that physics
            return issues
        flags.append(is_axisymmetric(settings))
    if flags[0] != flags[1]:
        issues.append(Issue('error', path, f"exactly one of '{coupling_spec.source}' and '{coupling_spec.target}' is "
                                           'axisymmetric: give both physics the same geometry'))
    if vctx.spec.study.type == OPTIMIZATION_STUDY:
        issues.append(Issue('error', path, 'this coupling has no adjoint: not in an optimization study'))
    return issues


def _feeds(vctx, coupling_spec):
    """Names of the other enabled couplings that change the source physics during a time-dependent run."""
    if vctx.spec.study.type != TIME_DEPENDENT_STUDY:
        return []
    return [other.name for other in vctx.spec.couplings if other.enabled and other.target == coupling_spec.source]


def _validate_driver(vctx, coupling_spec, values):
    """The shared rules; warning when the source is itself coupled in a time-dependent run."""
    issues = _shared_issues(vctx, coupling_spec)
    if issues is None:
        return []
    feeds = _feeds(vctx, coupling_spec)
    if feeds:
        issues.append(Issue('warning', ('coupling', coupling_spec.name),
                            f"'{coupling_spec.source}' is itself coupled ({', '.join(feeds)}): in a time-dependent run "
                            'the first steps of the metal still see it without that coupling (for example before Joule '
                            'heating). Take 100 steps or more, so that they weigh little'))
    return issues


def _validate_stress(vctx, coupling_spec, values):
    """The shared rules; error when the solid would be read before its own couplings acted."""
    issues = _shared_issues(vctx, coupling_spec)
    if issues is None:
        return []
    feeds = _feeds(vctx, coupling_spec)
    if feeds:
        issues.append(Issue('error', ('coupling', coupling_spec.name),
                            f"'{coupling_spec.source}' is itself coupled ({', '.join(feeds)}): in a time-dependent run "
                            'its stress is read before that coupling acts. Give the solid its load directly (for '
                            'example a temperature_change feature)'))
    return issues


# ---- types ----
FIELD_TYPE = CouplingType(
    FIELD_COUPLING, 'Electron wind (electric currents -> electromigration)', CURRENTS_TYPE_NAME,
    (MIGRATION_TYPE_NAME,),
    summary="Lets the current of an electric currents physics drag the atoms of a metal line. Set the migration "
            "physics' current source to 'From an electric currents physics'.",
    description=f'Each transfer writes the electric field E = rho j [V/m] per element into the {_FIELD_SLOT} slot of '
                f'{MIGRATION_TYPE_NAME} (current_source coupled): the wind force on an atom is '
                '-effective_charge_number x e E, constant over a runner step. Also once before the first '
                'step. One triangle or tetrahedron mesh for both physics. One-way: a void changes '
                'neither the current path nor the resistance.',
    create=_create('E_x', _FIELD_SLOT, _electric_field, ('E_y',)),
    validate=_validate_driver,
    writes=lambda vctx, coupling_spec: {_FIELD_SLOT: ''},
    mesh_transfer=None)

TEMPERATURE_TYPE = CouplingType(
    TEMPERATURE_COUPLING, 'Temperature of the metal (heat -> electromigration)', HEAT_TYPE_NAME, (MIGRATION_TYPE_NAME,),
    summary='Gives a metal line the temperature computed by the heat physics: atoms move faster where it is hot, and '
            "from hot to cold places. Set the migration physics' temperature source to 'From a heat physics'.",
    description=f"Each transfer writes heat's absolute temperature and its gradient per element into the "
                f'{_TEMPERATURE_SLOT} slot of {MIGRATION_TYPE_NAME} (temperature_source coupled): D(T) and the thermal '
                'force -(heat_of_transport / T) grad T, constant over a runner step. Also once before the first step. '
                'One triangle or tetrahedron mesh for both physics. A change of temperature adds no thermal stress.',
    create=_create('T', _TEMPERATURE_SLOT, _temperature_state),
    validate=_validate_driver,
    writes=lambda vctx, coupling_spec: {_TEMPERATURE_SLOT: ''},
    mesh_transfer=None)

STRESS_TYPE = CouplingType(
    STRESS_COUPLING, 'Start stress (solid mechanics -> electromigration)', SOLID_TYPES, (MIGRATION_TYPE_NAME,),
    summary='Starts the metal with the stress computed by a solid mechanics physics, for example from cooling down '
            "after manufacture. Set the migration physics' stress at the start to 'From a solid mechanics physics'.",
    description=f'Writes (stress_xx + stress_yy + stress_zz) / 3 per element into the {_STRESS_SLOT} slot of '
                f'{MIGRATION_TYPE_NAME} (initial_stress_source coupled) before the first time step only (stationary: '
                'the state whose atoms a closed piece of metal keeps), averaged to the nodes with the atoms kept. A '
                'static solid; in a time_dependent study one no other coupling acts on. One triangle or tetrahedron '
                'mesh for both physics. One-way: the stress of the solid does not follow the atoms.',
    create=_create('stress_xx', _STRESS_SLOT, _start_stress, _NORMAL_STRESSES[1:]),
    validate=_validate_stress,
    writes=lambda vctx, coupling_spec: {_STRESS_SLOT: ''},
    mesh_transfer=None)


def _selftest_cases():
    """The migration coupling SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_migration import MIGRATION_COUPLING_CASES
    return MIGRATION_COUPLING_CASES


def register(registry, physics):
    """Each coupling whose endpoints are registered, then the selftest loader (which needs all of them)."""
    names = set(physics.names)
    if MIGRATION_TYPE_NAME not in names:
        return
    ready = [(CURRENTS_TYPE_NAME, FIELD_TYPE), (HEAT_TYPE_NAME, TEMPERATURE_TYPE)]
    for source, coupling_type in ready:
        if source in names:
            registry.register_coupling(coupling_type)
    solids = set(SOLID_TYPES) <= names
    if solids:
        registry.register_coupling(STRESS_TYPE)
    if solids and all(source in names for source, _ in ready):
        registry.register_selftests(_selftest_cases)
