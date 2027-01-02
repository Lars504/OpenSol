"""Coupling type heat / heat_fluid -> laminar_flow / fluid_flow_3d: heat_flow_buoyancy, the Boussinesq force density
-rho beta (T - T_ref) g of the temperature into the flow's coupled body_force slots (natural convection; with
fluid_heat_fluid_velocity the two-way loop); discovered and registered by definitions.register."""
from ..core.constants import DTYPE
from ..model.definition_helpers import is_axisymmetric
from ..model.schema import (TIME_DEPENDENT_STUDY, CouplingType, Issue, Param, effective_coupling_every,
                            valid_every)
from ..model.varied_values import stays_idle
from .coupling_term import CouplingGroup, CouplingTerm
from .definitions import HEAT_TYPE_NAME
from .definitions_fluid import FLUID_TYPE_NAME
from .definitions_heat_fluid import FLUID_3D_TYPE_NAME, HEAT_FLUID_TYPE_NAME, VELOCITY_COUPLING
from .index_terms import after_source_step, physics_and_type

BUOYANCY_COUPLING = 'heat_flow_buoyancy'   # = selftests_heat_fluid.BUOYANCY_COUPLING (not imported)
FORCE_SLOTS = ('body_force_x', 'body_force_y', 'body_force_z')
_GRAVITY = ('gravity_x', 'gravity_y', 'gravity_z')
_MULTIPHASE_SETTING = 'multiphase'   # laminar_flow / fluid_flow_3d setting: 'phase_field' carries its own gravity


class BoussinesqForce:
    """CouplingTerm transform (T, heat, flow) -> the float32 force density -rho beta (T - T_ref) g_axis [N/m^3] of one
    axis on the flow's cells (rho: the flow's materials; T interpolated onto the flow mesh when the meshes differ), in
    one kept buffer (the flow's inject_source copies it). The force is set on every cell; the flow applies it to its
    fluid cells only."""

    def __init__(self, name, gravity, expansion, reference_temperature):
        self.name = name
        self.scale = DTYPE(-float(expansion) * float(gravity))
        self.reference = DTYPE(reference_temperature)
        self.buffer = None

    def __call__(self, temperature, heat, flow):
        rho = flow.domain.materials.rho
        xp = flow.domain.xp
        if tuple(temperature.shape) != tuple(rho.shape):
            raise ValueError(f"coupling '{self.name}': temperature of shape {tuple(temperature.shape)} on flow cells "
                             f'of shape {tuple(rho.shape)}')
        if self.buffer is None or self.buffer.shape != rho.shape:
            self.buffer = xp.empty(rho.shape, dtype=DTYPE)
        xp.subtract(temperature, self.reference, out=self.buffer)
        self.buffer *= rho
        self.buffer *= self.scale
        return self.buffer


def _axes(three_d):
    return 3 if three_d else 2


def _create(ctx, coupling_spec, values, every):
    """One overwriting term per force slot of the flow (2D: x, y; 3D: x, y, z), in one group; transfers right after the
    heat step (index_terms.after_source_step)."""
    n_axes = _axes(getattr(ctx.domain, 'dimensions', 2) == 3)
    follow = after_source_step(ctx, coupling_spec, every)
    terms = [CouplingTerm(coupling_spec.source, 'T', coupling_spec.target, FORCE_SLOTS[axis],
                          BoussinesqForce(coupling_spec.name, values[_GRAVITY[axis]], values['expansion'],
                                          values['reference_temperature']),
                          every=every, name=coupling_spec.name, after_source_step=follow)
             for axis in range(n_axes)]
    group = CouplingGroup(terms, every=every, name=coupling_spec.name, after_source_step=follow)
    group.initial_transfer = True   # runner.start: the flow starts under the force of the start temperature
    return group


def _writes(vctx, coupling_spec):
    """Overwrites every force slot of the flow."""
    _, flow_type = physics_and_type(vctx, coupling_spec.target)
    if flow_type is None:
        return {}
    return dict.fromkeys(FORCE_SLOTS[:_axes(flow_type.name == FLUID_3D_TYPE_NAME)], '')


def _validate(vctx, coupling_spec, values):
    """Errors: an axisymmetric heat source (the flows are planar), gravity_z in a 2D model, a phase-field flow (its
    gravity acts through the phase density); warnings: no gravity or no expansion (no force), an every other than the
    heat every in a time-dependent study; info: the stationary loop with fluid_heat_fluid_velocity."""
    path = ('coupling', coupling_spec.name)
    issues = []
    heat_spec, heat_type = physics_and_type(vctx, coupling_spec.source)
    flow_spec, flow_type = physics_and_type(vctx, coupling_spec.target)
    if heat_spec is not None:
        heat_values = vctx.values(heat_type.settings, heat_spec.settings if isinstance(heat_spec.settings, dict)
                                  else {})
        if is_axisymmetric(heat_values):
            issues.append(Issue('error', path, f"'{heat_spec.name}' is axisymmetric, but the flow is planar: its "
                                               'temperature would push a channel, not a pipe; use planar geometry'))
    numbers = {name: value for name, value in (values or {}).items() if isinstance(value, (int, float))}
    if not vctx.spec.is_3d and numbers.get('gravity_z', 0.0) != 0.0:
        issues.append(Issue('error', path, 'gravity_z needs a 3D model: a 2D flow moves in the xy plane (set '
                                           'gravity_z = 0)'))
    if any(all(numbers.get(name) == 0.0 for name in names) and stays_idle(vctx, coupling_spec.params, names)
           for names in (_GRAVITY, ('expansion',))):
        issues.append(Issue('warning', path, 'gravity or expansion coefficient is 0: this coupling pushes nothing'))
    if flow_spec is not None and flow_type is not None and flow_type.name in (FLUID_TYPE_NAME, FLUID_3D_TYPE_NAME):
        flow_values = vctx.values(flow_type.settings, flow_spec.settings if isinstance(flow_spec.settings, dict)
                                  else {})
        if flow_values and flow_values.get(_MULTIPHASE_SETTING, 'none') != 'none':
            issues.append(Issue('error', path, f"'{flow_spec.name}' runs a phase field: its gravity settings act "
                                               'through the phase density; Boussinesq buoyancy needs one fluid'))
    every = (effective_coupling_every(coupling_spec, heat_spec, flow_spec)
             if heat_spec is not None and flow_spec is not None else None)
    if (vctx.study_type == TIME_DEPENDENT_STUDY and every is not None and valid_every(heat_spec.every)
            and every != heat_spec.every):
        issues.append(Issue('warning', path, f"every = {every} differs from the every of "
                                             f"'{heat_spec.name}': the force then lags the temperature (leave every "
                                             'blank)'))
    if any(coupling.enabled and coupling.type == VELOCITY_COUPLING and coupling.source == coupling_spec.target
           and coupling.target == coupling_spec.source for coupling in vctx.spec.couplings):
        issues.append(Issue('info', path, f'two-way with {VELOCITY_COUPLING}: a stationary study iterates flow and '
                                          'heat to a fixed point (set the study relaxation < 1 or anderson_depth for '
                                          'strong buoyancy); a time-dependent study steps both'))
    return issues


def _gravity_param(axis, default):
    return Param(f'gravity_{axis}', 'float', default, label=f'Gravity {axis}', unit='m/s^2',
                 help=f'{axis} component of the gravitational acceleration g (Earth: 9.81 m/s^2 pointing down; 2D '
                      'models: usually gravity_y = -9.81, 3D: gravity_z = -9.81).',
                 tip=f'Gravitational acceleration along {axis}; negative when gravity points toward -{axis}.')


HEAT_FLOW_BUOYANCY_PARAMS = (
    _gravity_param('x', 0.0), _gravity_param('y', -9.81), _gravity_param('z', 0.0),
    Param('expansion', 'float', 2.1e-4, label='Volumetric expansion coefficient', unit='1/K',
          help='Volumetric thermal expansion coefficient beta of the fluid (water at 20 C ~2.1e-4, air ~1 / T '
               '~3.4e-3); one value for the whole flow (rho of each cell from its material).',
          tip='How much the fluid density drops per kelvin of warming.'),
    Param('reference_temperature', 'float', 293.15, label='Reference temperature', unit='K', min=0.0,
          min_exclusive=True,
          help='T_ref at which the force vanishes: rho(T) = rho (1 - beta (T - T_ref)). In a closed cavity a uniform '
               'shift only changes the hydrostatic pressure; with periodic or pressure faces it drives a net flow '
               '(use the mean temperature).',
          tip='Temperature at which the fluid has its material density; typically the mean temperature.'),
)


def register(registry, physics):
    """heat_flow_buoyancy from heat / heat_fluid into laminar_flow / fluid_flow_3d when at least one of each is
    registered (physics: RegisteredPhysics)."""
    sources = tuple(name for name in (HEAT_TYPE_NAME, HEAT_FLUID_TYPE_NAME) if name in physics.names)
    targets = tuple(name for name in (FLUID_TYPE_NAME, FLUID_3D_TYPE_NAME) if name in physics.names)
    if not sources or not targets:
        return
    registry.register_coupling(CouplingType(
        BUOYANCY_COUPLING, 'Buoyancy (heat -> flow, Boussinesq)', sources if len(sources) > 1 else sources[0],
        targets if len(targets) > 1 else targets[0],
        params=HEAT_FLOW_BUOYANCY_PARAMS,
        summary='Lets warm fluid rise: the temperature of a heat physics pushes the flow by buoyancy (natural '
                'convection).',
        description='Boussinesq buoyancy: f = -rho beta (T - T_ref) g [N/m^3] into the coupled body_force_x / _y (3D '
                    'also _z) slots of the flow, replacing them at each transfer (rho of the flow materials, T of '
                    'heat or heat_fluid, interpolated when the meshes differ: tensor and tensor or triangles to a 2D '
                    'tensor flow; the flow applies it on its fluid cells). With fluid_heat_fluid_velocity back into '
                    'heat_fluid it closes the natural-convection loop: a stationary study iterates both physics to '
                    'a fixed point (each sweep re-marches the flow from its last state and refactorises heat_fluid; '
                    'relaxation < 1 or anderson_depth for strong coupling), a time-dependent study transfers right '
                    'after each heat step. Density changes only in the force (incompressible flow, constant '
                    'material rho elsewhere): valid for beta |T - T_ref| << 1. No phase-field flows (their gravity '
                    'acts through the phase density) and no axisymmetric heat (the flows are planar).',
        create=_create, validate=_validate, writes=_writes,
        mesh_transfer='field'))   # T interpolated onto the flow mesh
    registry.register_selftests(_selftest_cases)


def _selftest_cases():
    """The natural-convection SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_heat_fluid import BUOYANCY_CASES
    return BUOYANCY_CASES
