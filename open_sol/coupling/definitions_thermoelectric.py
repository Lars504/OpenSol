"""Thermoelectric coupling types between electric_currents / electric_currents_transient and heat on one triangle /
tetrahedron mesh (Seebeck, Peltier, Thomson); discovered and registered by definitions.register.

Constitutive relations (S the Seebeck coefficient [V/K], material property seebeck of electric_currents, isotropic,
a function of heat_T for S(T); Pi = S T the Peltier coefficient, Kelvin's relation):
    J = sigma (E - S grad T),    q = Pi J - k grad T.
Weak forms (v, w the potential / temperature test functions):
    electric_currents (heat_currents_seebeck):  int sigma grad V . grad v = int f v - int sigma S grad T . grad v
    heat (currents_heat_peltier):               int k grad T . grad w = int Q w + int S T J . grad w
with Q = J . E = J^2 / sigma + S J . grad T (q_joule of electric_currents, currents_heat_joule). The heat source this
amounts to is J^2 / sigma - T J . grad S: Joule heat, the Thomson heat inside a material with S(T) and the Peltier heat
(S_1 - S_2) T J . n at a junction. S is per element and Q its element mean. On linear elements grad T, J and the T of
the Peltier load are per element, so for a uniform current the junction heat and the Seebeck EMF are exact. On quadratic
elements grad T and J vary in an element and go over at its corners: with means of them S T J of one S no longer cancels
(at S T of 0.06 V a small error of J heats visibly). The rule behind both: what enters the other physics must be
source-free against the test functions of its own solve (fem.corner_fields.carried_load; linear currents beside
quadratic heat see the linear interpolant of T). Insulated faces are those of zero total flux (J . n = 0, q . n = 0); a
held face's reaction includes the Peltier flux.

heat_currents_seebeck (heat -> electric_currents): grad T of heat into the 'temperature_gradient' slot (float32 (d,
n_elements), both physics quadratic: (d + 1, d, n_elements)); allocates electric_currents' seebeck array.
currents_heat_peltier (electric_currents -> heat): S J into heat's 'thermoelectric_flux' slot; needs
heat_currents_seebeck on the same pair. A stationary study iterates heat and currents to their joint fixed point
(relaxation / Anderson mixing of the loop-back slots; a non-finite slot raises here, a growing change stops the loop
with a warning); in a time-dependent study the Peltier load takes T of the step's start (explicit).
heat_currents_seebeck is an initial transfer (CouplingTerm initial_transfer, coupling sub file "Runner and couplings"):
before the run's first step
heat's start state goes over (its initial condition, or with time_mode stationary its steady solve at t0), so the
currents' initial state ('stationary' too) and first step carry the Seebeck load (no zero EMF for one step). One-way at
t0: heat's start state sees no Joule / Peltier load (the currents have not stepped); a transient heat steps after the
currents, so its first step has both.

electric_currents_transient (time-dependent only; solver side in the physics/potential/solver_transient_fem header):
the Seebeck load of each transfer stays on every currents sub-step until the next one; the Peltier source is the
dt-weighted mean S J_cond over the currents' sub-steps since the previous transfer (take_seebeck_heat_flux, enabled
at create: one reader per source, a validation error otherwise; J_cond = sigma (E - S grad T), the displacement and
polarisation currents carry no heat), the window convention of currents_transient_heat_joule (which carries J_cond .
E). Staggering: explicit, with every 1 the currents' step [t, t + dt] sees heat's grad T at t, then heat's step over
the same interval the S J mean of that currents' step. Refused in
Drude conductors (drude_tau: a run error). Not on tensor meshes, not across meshes, not in optimization studies, not
from electric_currents_ac (a static Seebeck drive has no phasor)."""
from ..core.constants import DTYPE, TENSOR_MESH
from ..model.definition_helpers import element_order, is_axisymmetric, mesh_kind_of, merged_materials
from ..model.schema import OPTIMIZATION_STUDY, CouplingType, Issue
from ..physics.heat.solver_fem import PELTIER_COUPLING, THERMOELECTRIC_SLOT
from ..physics.potential.solver import SEEBECK_ARRAY, SEEBECK_COUPLING, SEEBECK_SLOT
from .coupling_term import CouplingTerm
from .definitions import CURRENTS_TYPE_NAME, HEAT_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

_JOULE_COUPLING = 'currents_heat_joule'   # = definitions._currents_joule_type name
# = definitions_acdc.CURRENTS_TRANSIENT_TYPE_NAME / CURRENTS_TRANSIENT_JOULE_NAME (not imported)
CURRENTS_TRANSIENT_TYPE_NAME = 'electric_currents_transient'
_TRANSIENT_JOULE_COUPLING = 'currents_transient_heat_joule'
CURRENTS_TYPES = (CURRENTS_TYPE_NAME, CURRENTS_TRANSIENT_TYPE_NAME)
_GEOMETRY_SETTING = 'geometry'


# ---- transforms (worker thread, run backend) ----
class _SlotTransform:
    """A transform writing one float32 slot value into a kept buffer (the stationary loop relaxes or mixes it like any
    slot array): per element (d, n_elements), or for quadratic elements, whose gradients are linear in an element, at
    the element corners (d + 1, d, n_elements). Raises on non-finite values (a diverging loop fails loudly here)."""

    def __init__(self, name: str):
        self.name = name
        self.buffer = None
        self.xp = None

    def _buffer(self, solver, corners):
        mesh = solver.domain.mesh
        shape = (int(mesh.points.shape[1]), int(mesh.n_elements))
        if corners:
            shape = (shape[0] + 1, *shape)
        if self.buffer is None or tuple(self.buffer.shape) != shape:
            self.xp = solver.xp
            self.buffer = self.xp.zeros(shape, dtype=DTYPE)
        return self.buffer

    def _checked(self, value, what):
        if not bool(self.xp.isfinite(value).all()):
            raise FloatingPointError(f"coupling '{self.name}': the {what} is not finite (a diverging thermoelectric "
                                     'loop: lower the current or the stationary relaxation)')
        return value


class TemperatureGradient(_SlotTransform):
    """CouplingTerm transform (T, heat, electric_currents) -> heat's grad T [K/m] (FEMHeatMixin.temperature_gradient) in
    the form of _SlotTransform."""

    def __call__(self, temperature, heat, currents):
        if not hasattr(heat, 'temperature_gradient'):
            raise TypeError(f"coupling '{self.name}': heat '{heat.name}' has no element-mean temperature gradient "
                            '(triangle / tetrahedron meshes only)')
        buffer = self._buffer(heat, min(heat.order, currents.order) > 1)
        return self._checked(heat.temperature_gradient(buffer, currents.order), 'temperature gradient')


class SeebeckHeatFlux(_SlotTransform):
    """CouplingTerm transform (J_x, electric_currents, heat) -> S J [W/(m^2 K)] of the last currents solve
    (FEMPotentialMixin.seebeck_heat_flux) in the form of _SlotTransform; electric_currents_transient: the mean S J_cond
    since the previous transfer (take_seebeck_heat_flux, which restarts its window), None (the slot keeps its last
    value) when the currents did not step since."""

    def __call__(self, current_x, currents, heat):
        take = getattr(currents, 'take_seebeck_heat_flux', None)
        if take is not None:
            buffer = self._buffer(currents, currents.order > 1)
            return self._checked(buffer, 'thermoelectric flux S J') if take(buffer) else None
        if not hasattr(currents, 'seebeck_heat_flux'):
            raise TypeError(f"coupling '{self.name}': electric_currents '{currents.name}' has no Seebeck current "
                            '(triangle / tetrahedron meshes only)')
        corners = currents.order > 1
        return self._checked(currents.seebeck_heat_flux(self._buffer(currents, corners), corners),
                             'thermoelectric flux S J')


def _create_seebeck(ctx, coupling_spec, values, every):
    """Overwriting term of electric_currents' temperature_gradient slot, right after heat solves / steps, and once
    before the first step of a time-dependent run (initial_transfer: heat's start state)."""
    return CouplingTerm(coupling_spec.source, 'T', coupling_spec.target, SEEBECK_SLOT,
                        TemperatureGradient(coupling_spec.name), every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every), initial_transfer=True)


def _create_peltier(ctx, coupling_spec, values, every):
    """Overwriting term of heat's thermoelectric_flux slot, right after electric_currents solves; a transient source's
    S J window is enabled here (the solver accumulates none without a reader)."""
    enable = getattr(ctx.sim.physics[coupling_spec.source], 'enable_seebeck_flux_window', None)
    if enable is not None:
        enable()
    return CouplingTerm(coupling_spec.source, 'J_x', coupling_spec.target, THERMOELECTRIC_SLOT,
                        SeebeckHeatFlux(coupling_spec.name), every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every))


def _writes_seebeck(vctx, coupling_spec):
    return {SEEBECK_SLOT: ''}


def _writes_peltier(vctx, coupling_spec):
    return {THERMOELECTRIC_SLOT: ''}


# ---- validation (CPU) ----
def _common_issues(vctx, coupling_spec, heat_name, currents_name):
    """Errors: a tensor mesh (or an unknown mesh kind) for either physics, an axisymmetric / planar mismatch, an
    optimization study."""
    path = ('coupling', coupling_spec.name)
    issues = []
    flags = []
    for name in (heat_name, currents_name):
        physics_spec, physics_type = physics_and_type(vctx, name)
        if physics_type is None:   # reported by the endpoint checks
            return []
        kind = mesh_kind_of(vctx, physics_spec)
        if kind == TENSOR_MESH:
            issues.append(Issue('error', path, f"'{name}' runs on a tensor mesh: the thermoelectric couplings need "
                                               'triangle or tetrahedron meshes (element-mean gradients and weak '
                                               'loads); give both physics one element mesh'))
        has_geometry = any(param.name == _GEOMETRY_SETTING for param in physics_type.settings)
        settings = vctx.values(physics_type.settings, physics_spec.settings) if has_geometry else {}
        if settings is None:   # reported at that physics
            return issues
        flags.append(is_axisymmetric(settings))
    if len(flags) == 2 and flags[0] != flags[1]:
        issues.append(Issue('error', path, f"exactly one of '{heat_name}' and '{currents_name}' is axisymmetric: the "
                                           'thermoelectric loads need one geometry; give both physics the same one'))
    if vctx.spec.study.type == OPTIMIZATION_STUDY:
        issues.append(Issue('error', path, 'the thermoelectric couplings have no adjoint: not in an optimization '
                                           'study'))
    return issues


def _pair_enabled(vctx, coupling_type, heat_name, currents_name, heat_is_source) -> bool:
    source, target = (heat_name, currents_name) if heat_is_source else (currents_name, heat_name)
    return any(coupling.enabled and coupling.type == coupling_type and coupling.source == source
               and coupling.target == target for coupling in vctx.spec.couplings)


def _order(vctx, name):
    """Element order of a physics; None when its settings do not resolve (reported there)."""
    physics_spec, physics_type = physics_and_type(vctx, name)
    settings = None if physics_type is None else vctx.values(physics_type.settings, physics_spec.settings)
    return None if settings is None else element_order(settings)


def _validate_seebeck(vctx, coupling_spec, values):
    """_common_issues; a warning when no merged material sets a seebeck (the coupling then changes nothing)."""
    issues = _common_issues(vctx, coupling_spec, coupling_spec.source, coupling_spec.target)
    if not any(properties is None or properties.get(SEEBECK_ARRAY) is not None
               for _, properties, _ in merged_materials(vctx)):
        issues.append(Issue('warning', ('coupling', coupling_spec.name),
                            'no material sets seebeck: the Seebeck current is 0 everywhere (set the Seebeck '
                            'coefficient of the thermoelectric materials, e.g. library bismuth_telluride_p)'))
    return issues


def _validate_peltier(vctx, coupling_spec, values):
    """_common_issues; error without heat_currents_seebeck on the same pair (Kelvin's relation: the Peltier heat
    without the Seebeck current breaks the energy balance, and S is allocated by that coupling); warning without the
    Joule coupling of the source's type on the pair (currents_heat_joule / currents_transient_heat_joule: J . E carries
    the S J . grad T part of the junction balance); warning for linear currents beside quadratic heat; error for a
    second enabled Peltier coupling reading the same electric_currents_transient (each transfer restarts its S J
    window)."""
    path = ('coupling', coupling_spec.name)
    currents_name, heat_name = coupling_spec.source, coupling_spec.target
    issues = _common_issues(vctx, coupling_spec, heat_name, currents_name)
    _, currents_type = physics_and_type(vctx, currents_name)
    transient = currents_type is not None and currents_type.name == CURRENTS_TRANSIENT_TYPE_NAME
    joule = _TRANSIENT_JOULE_COUPLING if transient else _JOULE_COUPLING
    if transient:
        readers = [coupling.name for coupling in vctx.spec.couplings if coupling.enabled
                   and coupling.type == coupling_spec.type and coupling.source == currents_name]
        if len(readers) > 1 and readers[0] != coupling_spec.name:
            issues.append(Issue('error', path, f"'{readers[0]}' already reads the S J window of '{currents_name}': "
                                               f'each transfer restarts it, so one {PELTIER_COUPLING} per '
                                               'electric_currents_transient'))
    if not _pair_enabled(vctx, SEEBECK_COUPLING, heat_name, currents_name, heat_is_source=True):
        issues.append(Issue('error', path, f"{PELTIER_COUPLING} needs an enabled {SEEBECK_COUPLING} from '{heat_name}' "
                                           f"to '{currents_name}': the Peltier heat S T J and the Seebeck current "
                                           "share S (Kelvin's relation); one without the other breaks the energy "
                                           'balance'))
    if not _pair_enabled(vctx, joule, heat_name, currents_name, heat_is_source=False):
        issues.append(Issue('warning', path, f"no enabled {joule} from '{currents_name}' to '{heat_name}': "
                                             'the Joule heat J . E (which also carries the S J . grad T part of the '
                                             'Peltier and Thomson heat) is missing'))
    if _order(vctx, currents_name) == 1 and _order(vctx, heat_name) == 2:
        issues.append(Issue('warning', path, f"'{currents_name}' has linear and '{heat_name}' quadratic elements: the "
                                             'Peltier heat of a junction enters at the mesh corners only, so T beside '
                                             'it is less accurate than with linear elements in both; set the same '
                                             'discretization in both'))
    return issues


# ---- types ----
_COMMON_TEXT = (
    ' Both physics on one triangle / tetrahedron mesh (not tensor meshes, not across meshes), planar, axisymmetric or '
    '3D alike; J = sigma_dc (E - S grad T), q = S T J - k grad T. A stationary study iterates heat and currents to '
    'their fixed point (relaxed / Anderson-mixed slots; a non-finite value raises); in a time-dependent study the '
    'Peltier load takes T of the step\'s start. electric_currents or electric_currents_transient (time-dependent: the '
    'currents step with the T of the start, then a transient heat with the currents of that step; the Seebeck load of '
    'a transfer stays on every currents sub-step until the next, the Peltier source is the mean S J of the '
    'conduction current over the currents\' sub-steps since the previous transfer, as currents_transient_heat_joule\'s window: one Peltier reader '
    'per transient source; not in Drude conductors, drude_tau). Not in optimization studies; not electric_currents_ac '
    '(a static Seebeck drive has no phasor: the DC thermoelectric state is electric_currents\').')

SEEBECK_TYPE = CouplingType(
    SEEBECK_COUPLING, 'Seebeck effect (heat -> electric currents)', HEAT_TYPE_NAME, CURRENTS_TYPES,
    summary='Lets temperature differences drive currents in thermoelectric materials: the Seebeck coefficient of the '
            'materials (seebeck) times the temperature gradient of the heat physics acts as an extra electric field.',
    description="grad T of heat goes into electric_currents' temperature_gradient slot at each "
                'transfer; the currents add the Seebeck current -sigma_dc S grad T (weak load -int sigma S grad T . '
                'grad v; S = the material property seebeck, allocated by this coupling, a function of heat_T for '
                'S(T)), so J, q_joule and the held currents / voltages include it: an open circuit (a floating '
                'drive) shows the thermocouple EMF (S_a - S_b)(T_h - T_c). Pair it with currents_heat_peltier and '
                'currents_heat_joule (transient: currents_transient_heat_joule) for the heat side (Kelvin: Pi = S '
                'T). Time-dependent: the first transfer happens before the first step (heat\'s initial condition, or '
                'its steady solve at the start with time_mode stationary, without Joule / Peltier heat: one-way at the '
                'start), so the currents\' initial state and first step already carry the Seebeck load.'
                + _COMMON_TEXT,
    create=_create_seebeck,
    validate=_validate_seebeck,
    writes=_writes_seebeck,
    mesh_transfer=None,
    target_material_arrays=(SEEBECK_ARRAY,))

PELTIER_TYPE = CouplingType(
    PELTIER_COUPLING, 'Peltier and Thomson heat (electric currents -> heat)', CURRENTS_TYPES, HEAT_TYPE_NAME,
    summary='Adds the heat a current carries through thermoelectric materials: heat is absorbed or released where the '
            'current crosses between materials of different Seebeck coefficient (Peltier coolers, thermocouples).',
    description="S J of the last electric_currents solve goes into heat's thermoelectric_flux slot at each transfer; "
                'heat adds the Peltier heat flux S T J as the load int S T J . grad w (T of the solve before: '
                'lagged, converged by the stationary loop). With currents_heat_joule (J . E, which '
                'holds the S J . grad T part) the net source is J^2 / sigma - T J . grad S: Peltier heat (S_1 - S_2) '
                'T J . n at junctions, Thomson heat inside S(T) materials. Needs heat_currents_seebeck on the same '
                'pair (validation error); warns without currents_heat_joule (from a transient source '
                'currents_transient_heat_joule). Junction heat and cooling power: the heat feature '
                'thermoelectric_junction.' + _COMMON_TEXT,
    create=_create_peltier,
    validate=_validate_peltier,
    writes=_writes_peltier,
    mesh_transfer=None)


def _selftest_cases():
    """The thermoelectric SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_thermoelectric import THERMOELECTRIC_CASES
    return THERMOELECTRIC_CASES


def register(registry, physics):
    """heat_currents_seebeck and currents_heat_peltier, then their selftest loader, when heat and electric_currents
    are registered (physics: definitions.RegisteredPhysics; electric_currents_transient registers with
    electric_currents, one package)."""
    if HEAT_TYPE_NAME not in physics.names or CURRENTS_TYPE_NAME not in physics.names:
        return
    registry.register_coupling(SEEBECK_TYPE)
    registry.register_coupling(PELTIER_TYPE)
    registry.register_selftests(_selftest_cases)
