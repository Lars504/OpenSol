"""Structural dynamics of the FEM solids in the model layer (solid_mechanics on triangles, solid_mechanics_3d on
tetrahedra; runtime: structural_dynamics.py): the settings (time_integration, time_step, rho_infinity, Rayleigh
coefficients, initial_state), the DynamicsSettings of create, validation, the initial_values feature, feature values of
time t (time_dependent load / prescribed-displacement Params: evaluated by the solver at the end of each dynamic step,
at t in a quasi-static one), the energy scalar outputs, steps_in_time and the memory / run-time estimate additions.
Light at import (no cupy-importing sibling at module level)."""
from dataclasses import replace

from ...core import time_estimate as te
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, combine, solver_item
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import element_order, merged_materials, uses_time
from ...model.expressions import TIME_NAMES, Expression, ExpressionError, evaluate_scalar, referenced_names
from ...model.schema import TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import mesh_superlu_bytes
from .definition_common import background_context, plain_value, solid_part, solid_scalar_dofs, solid_study
from .definition_methods import dynamics_method
from .materials import SHEAR_BRANCH_ARRAYS, BULK_BRANCH_ARRAYS
from .plate_shell_dynamics import RAYLEIGH_CONSEQUENCE
from .structural_dynamics import (DYNAMIC_FIELD_INFOS_2D, DYNAMIC_FIELD_INFOS_3D, DYNAMIC_SCALARS, DYNAMIC_SCHEMES,
                                  INITIAL_STATES, QUASI_STATIC, DynamicsSettings, DynamicSolid)

TIME_INTEGRATIONS = (QUASI_STATIC,) + DYNAMIC_SCHEMES   # = nonlinear_solid.TIME_INTEGRATIONS
INITIAL_VALUES_FEATURE = 'initial_values'
_DYNAMIC_VISIBLE = (('time_integration', DYNAMIC_SCHEMES),)
# feature params whose values may use time t (load and prescribed-displacement components)
TIME_VALUE_NAMES = frozenset({'t_x', 't_y', 't_z', 'pressure', 'f_x', 'f_y', 'f_z', 'u_x', 'u_y', 'u_z'})
_BRANCH_MODULI = tuple(pair[0] for pair in SHEAR_BRANCH_ARRAYS + BULK_BRANCH_ARRAYS)
_VECTORS = 14            # host float64 vectors of the unknown size an integrator step holds (u, v, a, f, products)
_CSR_COPIES = 4          # host CSR copies: M, the J_FF combination and its free-free restriction, held rows (guess)
_STEP_PRODUCTS = 3       # host CSR products per step over M and K (two; a third with damping) + vector updates
_FILL_FACTOR = 3.0       # direct factor fill / work scale of the P1 / P2 vector operator (as the solids' estimates)
# memory / run-time item labels of the dynamics additions, named by the steps of definition_methods.dynamics_method
COPIES_ITEM = 'structural dynamics: mass, J_FF and held-row copies (host CSR)'
FACTOR_ITEM = solver_item('linear', 'dynamic J_FF factor (host estimate)')
VECTORS_ITEM = 'structural dynamics: state and step vectors (float64)'
STEP_ITEM = 'structural dynamics: CSR products and vector updates'

DYNAMICS_PARAMS = (
    Param('time_integration', 'choice', QUASI_STATIC, label='Time integration', choices=TIME_INTEGRATIONS,
          choice_labels=(('quasi_static', 'Quasi-static (no inertia)'), ('newmark', 'Newmark (average acceleration)'),
                         ('generalized_alpha', 'Generalized-alpha')),
          help='time_dependent study only (other studies ignore it). quasi_static: equilibrium re-solved whenever a '
               'load, support, material or coupled input changes (no inertia). newmark / generalized_alpha (triangle '
               'and tetrahedron meshes): structural dynamics M a + C v + K u = f(t) with the consistent mass of rho '
               '(every solid element needs rho > 0), implicit and unconditionally stable; newmark = average '
               'acceleration (gamma 1/2, beta 1/4: no numerical damping, energy conserving), generalized_alpha = '
               'Chung-Hulbert (second order, damps the highest frequencies by rho_infinity). Linear: one '
               "factorisation per step size on the 'linear' solver, one back substitution per step. Damping C = "
               'rayleigh_alpha M + rayleigh_beta K plus the viscosity / bulk_viscosity of a material (Kelvin-Voigt '
               'dashpot); refused: mechanical_loss_factor (hysteretic, no causal time form), relaxation branches, '
               'piezoelectric (solid_mechanics_3d), stress_stiffening, geometric_nonlinearity (use nonlinear_solid), '
               'formulation mixed, PML, periodic axes, azimuthal order, generalized plane strain, free bodies. '
               'piezoelectric on triangles: the potential has no inertia and is solved with the motion in every step '
               '(rayleigh_beta damps the elastic part only), see electrode_signal. Loads, prescribed displacements '
               'and electrode voltages / charges may be expressions of t (evaluated at the end of each step). Outputs: '
               'v_* / a_* '
               'fields and probes, scalar outputs kinetic_energy, strain_energy, mechanical_energy, '
               'dissipated_energy; reactions M a + C v + K u - f on the supports.',
          tip='Whether inertia counts in a time-dependent study, and which implicit scheme steps it.'),
    Param('time_step', 'float', 1e-6, label='Time step', unit='s', min=0.0, min_exclusive=True,
          visible_if=_DYNAMIC_VISIBLE,
          help='Step of the dynamic schemes (dt_limit; another physics with a smaller one sets the step). Resolve the '
               'shortest period of interest with ~ 20-40 steps: the average-acceleration period error is ~ (pi f '
               'dt)^2 / 3 (the discrete period pi dt / atan(pi f dt)). Changing it refactorises.',
          tip='Time step of the structural dynamics.'),
    Param('rho_infinity', 'float', 0.8, label='Spectral radius at infinity', unit='1', min=0.0, max=1.0,
          visible_if=(('time_integration', ('generalized_alpha',)),),
          help='generalized_alpha rho_infinity: 1 = no numerical damping (the trapezoidal rule), 0 = the highest '
               'frequencies annihilated in one step.',
          tip='Numerical damping of the highest frequencies (1 none, 0 strongest).'),
    Param('rayleigh_alpha', 'float', 0.0, label='Rayleigh mass coefficient', unit='1/s',
          soft_min=0.0, soft_consequence=RAYLEIGH_CONSEQUENCE,
          visible_if=_DYNAMIC_VISIBLE,
          help='alpha_M of C = alpha_M M + beta_K K: damping ratio zeta = alpha_M / (2 omega) + beta_K omega / 2 at '
               'angular frequency omega.',
          tip='Mass-proportional damping (damps low frequencies).'),
    Param('rayleigh_beta', 'float', 0.0, label='Rayleigh stiffness coefficient', unit='s',
          soft_min=0.0, soft_consequence=RAYLEIGH_CONSEQUENCE,
          visible_if=_DYNAMIC_VISIBLE, help='beta_K of C = alpha_M M + beta_K K (see rayleigh_alpha).',
          tip='Stiffness-proportional damping (damps high frequencies).'),
    Param('initial_state', 'choice', INITIAL_STATES[0], label='Initial state', choices=INITIAL_STATES,
          choice_labels=(('initial_values', 'Initial values (rest unless set)'),
                         ('static_equilibrium', 'Static equilibrium of the start loads')),
          visible_if=_DYNAMIC_VISIBLE,
          help='initial_values: u0 and v0 from the initial_values features (0 elsewhere; supports keep their '
               'prescribed values, at rest). static_equilibrium: u0 = the static solve of the loads at the start time '
               '(a release from a loaded state: e.g. a tip load P where(t > 0, 0, 1)), v0 from the features '
               '(no initial displacement then). The start acceleration solves M a0 = f - K u0 - C v0.',
          tip='How the solid starts moving: from given displacements / velocities, or from its loaded equilibrium.'),
)


def timed(params, names=TIME_VALUE_NAMES):
    """params with time_dependent set on the load / prescribed-displacement values (a value may use t, or x, y (z) of a
    field_dependent one, not both)."""
    return tuple(replace(param, time_dependent=True) if param.name in names else param for param in params)


def dynamics_settings(ctx, physics_spec, values):
    """DynamicsSettings of a dynamic solid in a time_dependent study, else None (quasi-static; a background solid of
    StudySpec.solved_physics solves stationary)."""
    if values['time_integration'] == QUASI_STATIC or solid_study(ctx.spec, physics_spec.name) != TIME_DEPENDENT_STUDY:
        return None
    return DynamicsSettings(values['time_integration'], values['time_step'], rho_infinity=values['rho_infinity'],
                            rayleigh_alpha=values['rayleigh_alpha'], rayleigh_beta=values['rayleigh_beta'],
                            initial_state=values['initial_state'])


def steps_in_time(settings_values):
    """The dynamic schemes step a time_dependent study (finite dt_limit = time_step)."""
    return settings_values.get('time_integration') in DYNAMIC_SCHEMES


def scalar_outputs(settings_values, physics_spec):
    """The energies of a dynamic solid (structural_dynamics.DYNAMIC_SCALARS)."""
    return DYNAMIC_SCALARS if settings_values.get('time_integration') in DYNAMIC_SCHEMES else ()


SCALARS_HELP = ('time_integration newmark / generalized_alpha (time_dependent, triangles / tetrahedra): kinetic_energy '
                '1/2 v^T M v, strain_energy 1/2 u^T K u (the whole displacement, thermal / initial-stress loads not '
                'subtracted), mechanical_energy their sum, dissipated_energy the cumulative work of C = rayleigh_alpha '
                'M + rayleigh_beta K + V (midpoint rule: newmark keeps mechanical + dissipated exact), all of the '
                'latest step [J]; planar 2D per m of depth (x thickness when set), axisymmetric whole rings.')


def dynamic_field_infos(dimensions):
    """The rate-field FieldInfos (v_*, a_*) of a 2D / 3D solid type (output_fields, probe choices)."""
    return DYNAMIC_FIELD_INFOS_3D if dimensions == 3 else DYNAMIC_FIELD_INFOS_2D


# ---- feature values of time t (apply helpers) ----
def time_values(ctx, values, names) -> tuple:
    """(build values: `values` itself without a value of t among names, else a copy with each value of t evaluated at
    t = 0; {name: callable of t} of the values of t). The FEM solid re-sets them through follow_time_loads /
    follow_time_held (at the end of each dynamic step), never through BuildContext.follow_time (step start)."""
    functions = {}
    for name in names:
        value = values[name]
        if uses_time(value):
            namespace = dict(ctx.parameters)

            def at(t, value=value, namespace=namespace):
                namespace['t'] = float(t)
                return evaluate_scalar(value, namespace)
            functions[name] = at
    if not functions:
        return values, functions
    return {**values, **{name: at(0.0) for name, at in functions.items()}}, functions


def _require_followers(solver, label):
    if not isinstance(solver, DynamicSolid):
        raise ValueError(f'{label}: a value of time t needs the solid on a triangle or tetrahedron mesh (the '
                         'rectangular-cell solid has no time-dependent loads)')


def follow_time_loads(solver, functions, names, start, add_change, label) -> bool:
    """Register the load values of t (functions) on the FEM solid: add_change(*changes over names) adds each change
    since the last set (incremental, like follow_load); False (nothing registered) without a value of t."""
    if not functions:
        return False
    _require_followers(solver, label)
    timed_names = tuple(name for name in names if name in functions)
    last = {name: float(start[name]) for name in timed_names}

    def values_at(t):
        return tuple(functions[name](t) for name in timed_names)

    def set_loads(*new):
        changes = {name: value - last[name] for name, value in zip(timed_names, new)}
        if any(changes.values()):
            add_change(*(changes.get(name, 0.0) for name in names))
            last.update(zip(timed_names, new))
    solver.add_time_follower(values_at, set_loads)
    return True


def follow_time_held(solver, functions, names, dof_mask, label) -> bool:
    """Register the prescribed displacements of t on the hold's dof_mask (set_held_values when one changed)."""
    if not functions:
        return False
    _require_followers(solver, label)
    timed_names = tuple(name for name in names if name in functions)
    last = {}

    def values_at(t):
        return tuple(functions[name](t) for name in timed_names)

    def set_held(*new):
        changed = {name: value for name, value in zip(timed_names, new) if last.get(name) != value}
        if changed:
            solver.set_held_values(dof_mask, *(changed.get(name) for name in names))
            last.update(changed)
    solver.add_time_follower(values_at, set_held)
    return True


# ---- initial_values feature ----
def _point_value(parameters, value, axes):
    """A number / None as it is; an x, y (z) Expression the callable of the (n, d) dof points."""
    if not isinstance(value, Expression):
        return value

    def at_points(points):
        return value.evaluate({**parameters, **{axis: points[:, index] for index, axis in enumerate(axes)}})
    return at_points


def _apply_initial_values(ctx, solver, feature_spec, values, selection, axes):
    """Initial u / v components on every dof of the selected elements (add_initial_values of the solver)."""
    if not hasattr(solver, 'add_initial_values'):   # DynamicSolid, the nonlinear solids
        raise ValueError(f"initial_values '{feature_spec.name}' needs the solid on a triangle or tetrahedron mesh")
    mask = ctx.domain_mask(selection.entities)
    solver.add_initial_values(mask, tuple(_point_value(ctx.parameters, values[f'u_{axis}'], axes) for axis in axes),
                              tuple(_point_value(ctx.parameters, values[f'v_{axis}'], axes) for axis in axes))
    return None


def _validate_initial_values(vctx, physics_spec, feature_spec, values):
    """Warning when no component is set."""
    if all(value is None for value in values.values()):
        return [Issue('warning', feature_path(physics_spec, feature_spec),
                      'initial_values sets no component (every u_* and v_* empty): it does nothing')]
    return []


def initial_values_feature(grids, axes):
    """The initial_values FeatureType on the FEM grids of a 2D ('xy') / 3D ('xyz') solid."""
    coordinates = ', '.join(axes)
    params = tuple(Param(f'u_{axis}', 'float', None, label=f'Initial displacement {axis}', unit='m', optional=True,
                         field_dependent=True, help=f'u_{axis} at the start (may use {coordinates}); empty: unset.',
                         tip=f'Displacement along {axis} at the start of the time integration; empty leaves it 0.')
                   for axis in axes)
    params += tuple(Param(f'v_{axis}', 'float', None, label=f'Initial velocity {axis}', unit='m/s', optional=True,
                          field_dependent=True, help=f'v_{axis} at the start (may use {coordinates}); empty: unset.',
                          tip=f'Velocity along {axis} at the start of the time integration; empty leaves it 0.')
                    for axis in axes)
    return FeatureType(
        INITIAL_VALUES_FEATURE, 'Initial values', 'domain_condition', 'domain', params=params,
        summary='Sets the displacement and velocity the selected domains start from in a dynamic time-dependent '
                'study, for example a struck or plucked structure.',
        description='time_integration newmark / generalized_alpha only (validation error otherwise): u_* and v_* on '
                    f'every node of the selected elements (values may use {coordinates}, evaluated per node, P2 edge '
                    'nodes included), 0 where no feature sets them; a later feature overwrites the components it '
                    'sets. Supports keep their prescribed values and start at rest. initial_state '
                    'static_equilibrium takes velocities only. The start acceleration follows from M a0 = f - K u0 - '
                    'C v0.',
        apply=lambda ctx, solver, feature_spec, values, selection: _apply_initial_values(
            ctx, solver, feature_spec, values, selection, axes),
        validate=_validate_initial_values, grids=tuple(grids))


# ---- validation ----
def _time_valued_features(physics_spec, value_names=TIME_VALUE_NAMES) -> list:
    """Enabled features with a text value of time t among the params value_names."""
    found = []
    for feature in physics_spec.features:
        if not feature.enabled:
            continue
        for name, value in feature.params.items():
            if name not in value_names or not isinstance(value, str):
                continue
            try:
                names = referenced_names(value)
            except ExpressionError:
                continue
            if not names.isdisjoint(TIME_NAMES):
                found.append(feature)
                break
    return found


def transient_coupling_refusals(vctx, physics_spec) -> list:
    """What an acoustics transient structure_coupling (its own monolithic Newmark step: average acceleration,
    undamped, from rest, no values of t) does not carry in this solid, as texts (empty: none); the validation twin of
    structural_dynamics.DynamicSolid._check_transient_coupling (keep both in step)."""
    physics_type = vctx.registry.physics_type(physics_spec.type)
    settings_values = vctx.values(physics_type.settings, physics_spec.settings) or {}
    refused = []
    scheme = settings_values.get('time_integration', QUASI_STATIC)
    if scheme in DYNAMIC_SCHEMES:
        if scheme != DYNAMIC_SCHEMES[0]:
            refused.append(f'time_integration {scheme}')
        if settings_values.get('rayleigh_alpha') or settings_values.get('rayleigh_beta'):
            refused.append('rayleigh_alpha / rayleigh_beta')
        if settings_values.get('initial_state', INITIAL_STATES[0]) != INITIAL_STATES[0]:
            refused.append(f"initial_state {settings_values.get('initial_state')}")
    if any(feature.enabled and feature.type == INITIAL_VALUES_FEATURE for feature in physics_spec.features):
        refused.append('initial_values features')
    if _time_valued_features(physics_spec):
        refused.append('feature values of time t')
    return refused


def dynamics_issues(vctx, physics_spec, settings_values, path, fem_mesh, mesh_text, dimensions):
    """Errors / infos of the dynamic schemes (in the study the solid takes): a tensor mesh, the refused settings and
    materials (loss factor, relaxation branches, plane stress with a viscosity, rho), initial_values and rate fields
    without dynamics, values of t on a tensor mesh; info for a scheme another study ignores."""
    vctx = background_context(vctx, physics_spec)
    scheme = settings_values.get('time_integration', QUASI_STATIC)
    dynamic = scheme in DYNAMIC_SCHEMES and vctx.study_type == TIME_DEPENDENT_STUDY
    issues = []
    rate_names = tuple(dynamic_field_infos(dimensions))
    for feature in _time_valued_features(physics_spec):
        if not fem_mesh:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'a value of time t needs a {mesh_text} mesh (the rectangular-cell solid has no '
                                'time-dependent loads)'))
    initial = [feature for feature in physics_spec.features
               if feature.enabled and feature.type == INITIAL_VALUES_FEATURE]
    rate_probes = [feature for feature in physics_spec.features if feature.enabled and feature.type == 'solid_probe'
                   and feature.params.get('component') in rate_names]
    stored = [entry for entry in (vctx.spec.study.stored_fields or [])
              if entry.split('.', 1)[0] == physics_spec.name and entry.split('.', 1)[-1] in rate_names]
    if not dynamic:
        if scheme in DYNAMIC_SCHEMES:
            issues.append(Issue('info', path, f'time_integration {scheme} is read only by a {TIME_DEPENDENT_STUDY} '
                                              f'study; the {vctx.study_type} study ignores it'))
        why = (f'needs time_integration newmark or generalized_alpha in a {TIME_DEPENDENT_STUDY} study')
        issues.extend(Issue('error', feature_path(physics_spec, feature), f'initial_values {why}')
                      for feature in initial)
        issues.extend(Issue('error', feature_path(physics_spec, feature),
                            f"probe component {feature.params.get('component')} {why}") for feature in rate_probes)
        issues.extend(Issue('error', path, f"stored field '{entry}' {why}") for entry in stored)
        return issues
    refused = []
    if not fem_mesh:
        refused.append(f'a tensor mesh (use a {mesh_text} mesh)')
    for name, text in (('stress_stiffening', 'stress_stiffening'),
                       ('geometric_nonlinearity', 'geometric_nonlinearity (nonlinear_solid steps large deformations '
                                                  'in time)'),
                       ('piezoelectric', 'piezoelectric')):
        if name == 'piezoelectric' and dimensions == 2:   # piezo_triangles steps it (rules: definition_piezo)
            continue
        if settings_values.get(name):
            refused.append(text)
    if settings_values.get('formulation', 'displacement') != 'displacement':
        refused.append('formulation mixed')
    if settings_values.get('azimuthal_order'):
        refused.append(f"azimuthal order {settings_values.get('azimuthal_order')}")
    if any(value for key, value in settings_values.items() if key.startswith('pml_') and key not in
           ('pml_reflection', 'pml_cells') and isinstance(value, bool)):
        refused.append('an elastic PML')
    if any(value for key, value in settings_values.items() if key.startswith('periodic_') and isinstance(value, bool)):
        refused.append('periodic axes')
    axisymmetric = settings_values.get('geometry') == 'axisymmetric'
    plane_stress = not axisymmetric and settings_values.get('out_of_plane') == 'plane_stress'
    if not axisymmetric and settings_values.get('out_of_plane') == 'generalized_plane_strain':
        refused.append('out_of_plane generalized_plane_strain')
    issues.extend(Issue('error', path, f'time_integration {scheme} is not available with {text}') for text in refused)
    issues.extend(_material_issues(vctx, physics_spec, scheme, plane_stress))
    return issues + equilibrium_start_issues(physics_spec, settings_values)


def equilibrium_start_issues(physics_spec, settings_values) -> list:
    """Errors of initial_values features that set a displacement beside initial_state static_equilibrium."""
    if settings_values.get('initial_state') != 'static_equilibrium':
        return []
    return [Issue('error', feature_path(physics_spec, feature),
                  'initial_state static_equilibrium takes no initial displacement (u_*): its u0 is the static solve; '
                  'set velocities only or use initial_state initial_values')
            for feature in physics_spec.features if feature.enabled and feature.type == INITIAL_VALUES_FEATURE
            and any(feature.params.get(f'u_{axis}') is not None for axis in 'xyz')]


def _material_issues(vctx, physics_spec, scheme, plane_stress) -> list:
    """Per selected material: rho > 0 where it is stiff, no mechanical_loss_factor, no relaxation branch, no viscosity
    in plane stress (values of x, y, z: the run checks)."""
    issues = []
    parameters = vctx.parameters
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection:
            continue
        path = ('material', material.name)
        stiff = any((plain_value(properties.get(name), parameters) or 0.0) > 0.0
                    for name in ('youngs_modulus', 'c11', 'shear_modulus'))
        rho = plain_value(properties.get('rho'), parameters)
        if stiff and (properties.get('rho') is None or (rho is not None and rho <= 0.0)):
            issues.append(Issue('error', path, f"material '{material.name}' has no density rho > 0: {scheme} needs "
                                               f'the mass of every solid element of {physics_spec.name}'))
        loss = plain_value(properties.get('mechanical_loss_factor'), parameters)
        if loss:
            issues.append(Issue('error', path, f"material '{material.name}' sets mechanical_loss_factor: a hysteretic "
                                               f'loss has no causal time-domain form, so {scheme} refuses it; use '
                                               'rayleigh_alpha / rayleigh_beta or a viscosity'))
        if any(plain_value(properties.get(name), parameters) for name in _BRANCH_MODULI):
            issues.append(Issue('error', path, f"material '{material.name}' sets relaxation branches: their time "
                                               f'form needs internal variables, which {scheme} does not carry (a '
                                               'viscosity, Kelvin-Voigt, is taken)'))
        if plane_stress and any(plain_value(properties.get(name), parameters)
                                for name in ('viscosity', 'bulk_viscosity')):
            issues.append(Issue('error', path, f"material '{material.name}' sets a viscosity: its dashpot is not "
                                               'linear in the moduli in plane stress; use plane_strain'))
    return issues


# ---- estimates ----
def _counts(settings_values, mesh, dimensions, spec) -> tuple:
    """(vector unknowns, stored entries of K) of the FEM solid on the mesh estimate (the solid's share:
    solid_scalar_dofs; piezoelectric: + the potential, on every node, void included)."""
    order = element_order(settings_values)
    unknowns = dimensions * solid_scalar_dofs(spec, mesh, settings_values)
    if settings_values.get('piezoelectric'):
        dimensions += 1
        unknowns += int(mesh.n_nodes) + (int(mesh.n_edges) if order == 2 else 0)
    return unknowns, int(round(dimensions * lagrange_entries_per_dof(mesh, order) * unknowns))


def _is_dynamic(settings_values, mesh, fem_kind, context) -> bool:
    return (mesh.kind == fem_kind and settings_values.get('time_integration') in DYNAMIC_SCHEMES
            and context.spec.study.solves(context.physics_spec.name)
            and context.spec.study.type == TIME_DEPENDENT_STUDY)


def with_dynamics_memory(estimate, fem_kind, dimensions):
    """memory_estimate of a solid type: `estimate` + in a dynamic time_dependent run on a fem_kind mesh the mass and
    J_FF copies (host CSR), the J_FF factor of the 'linear' role (host, counted; cuDSS keeps it outside the pool) and
    the integrator vectors; its solve method (definition_methods.dynamics_method) replaces the static one of
    `estimate`, whose steps it reuses."""
    def memory_estimate(settings_values, mesh, context):
        base = estimate(settings_values, mesh, context)
        if not _is_dynamic(settings_values, mesh, fem_kind, context):
            return base
        if len(base.methods) != 1:
            raise ValueError(f'structural dynamics: the wrapped estimate carries {len(base.methods)} solve methods, '
                             'expected the static one')
        unknowns, entries = _counts(settings_values, mesh, dimensions, context.spec)
        extra = MemoryEstimate.from_items(host_items=(
            (COPIES_ITEM, _CSR_COPIES * FLOAT64_CSR_ENTRY_BYTES * entries),
            (FACTOR_ITEM, mesh_superlu_bytes(mesh, element_order(settings_values), unknowns, entries,
                                             dimensions + bool(settings_values.get('piezoelectric')),
                                             part=solid_part(context.spec, mesh, settings_values))),
            (VECTORS_ITEM, _VECTORS * FLOAT64_BYTES * unknowns)))
        method = dynamics_method(base.methods[0], settings_values, context, unknowns=unknowns, copies=(COPIES_ITEM,),
                                 factor=(FACTOR_ITEM,), vectors=(VECTORS_ITEM,), step_work=(STEP_ITEM,))
        return replace(combine((base, extra)), methods=()).with_methods(
            (method,), given=(COPIES_ITEM, FACTOR_ITEM, VECTORS_ITEM) + base.methods[0].labels())
    return memory_estimate


def with_dynamics_time(estimate, fem_kind, dimensions):
    """time_estimate of a solid type: `estimate` + in a dynamic time_dependent run the per-step host products and the
    'linear' role's back substitution per step, its J_FF and start-acceleration factorisations (and the static start),
    dt_limit = time_step."""
    def time_estimate(settings_values, mesh, context):
        base = estimate(settings_values, mesh, context)
        if not _is_dynamic(settings_values, mesh, fem_kind, context):
            return base
        unknowns, entries = _counts(settings_values, mesh, dimensions, context.spec)
        items = (te.TimeItem(STEP_ITEM, 'step', 1.0, 'exact',
                             (te.HostStream(_STEP_PRODUCTS * FLOAT64_CSR_ENTRY_BYTES * entries
                                            + _VECTORS * FLOAT64_BYTES * unknowns),), per_step=True),)
        factorizations = 3.0 if settings_values.get('initial_state') == 'static_equilibrium' else 2.0
        return te.combine((base, te.TimeEstimate(items, dt_limit=float(settings_values['time_step'])),
                           context.solver_work('linear', unknowns=float(unknowns), nnz=float(entries),
                                               value_bytes=FLOAT64_BYTES, dimensions=dimensions, solves=1.0,
                                               per_step=True, factorizations=factorizations,
                                               factorizations_kind='bounded', factorizations_per_step=False,
                                               factor_scale=_FILL_FACTOR, solve_scale=_FILL_FACTOR)))
    return time_estimate
