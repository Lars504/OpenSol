"""Model-layer pieces the plate and shell definitions share for their time_dependent study (plate_shell_dynamics.
LinearDynamics): the time-integration settings, time functions of feature values, initial values at the mesh nodes,
the energy_monitor feature, the energy scalar outputs, the validation of the mass / initial values and the time-step
estimate items."""
import math

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import TRIANGLE_MESH
from ...core.monitors import probe_result
from ...model.definition_helpers import merged_materials, uses_time
from ...model.expressions import Expression, compile_expression, evaluate_scalar
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue,
                             Param, feature_path)
from .definition_common import background_context, plain_value
from .plate_shell_dynamics import (DYNAMIC_INTEGRATIONS, ENERGY_QUANTITIES, RAYLEIGH_CONSEQUENCE,
                                   TIME_INTEGRATIONS)

ENERGY_SCALARS_HELP = ('kinetic_energy [J]: v^T M v / 2 (translation and rotary inertia); strain_energy [J]: '
                       'u^T K u / 2 (K with the prestress stiffness when set; layers: plus the work of their initial '
                       'stress, so 0 in the undeformed state; large deflection: of the nonlinear strains); '
                       'total_energy [J]: their sum '
                       '(constant in a free, undamped Newmark run; at large deflection up to an error that falls with '
                       'the square of the time step); of the shown state '
                       '(zero velocity outside the dynamic integrations; none for a frequency_response).')


def time_settings(what):
    """time_integration, time_step, rho_infinity, rayleigh_alpha, rayleigh_beta settings of `what` (the beam's)."""
    return (
        Param('time_integration', 'choice', 'newmark', label='Time integration', choices=TIME_INTEGRATIONS,
              help='time_dependent study: quasi_static (a static solve at the end of every step), newmark (average '
                   'acceleration, no numerical damping) or generalized_alpha (Chung-Hulbert, damps the highest modes '
                   f'by rho_infinity); the consistent mass of the {what} (rotary inertia included) and Rayleigh '
                   'damping alpha M + beta K. One factorisation per step size.',
              tip='How time steps are taken: with inertia (newmark, generalized_alpha) or without it (quasi_static).'),
        Param('time_step', 'float', 1e-4, label='Time step', unit='s', min=0.0, min_exclusive=True,
              help='Step of the time_dependent study (implicit: any size is stable; about 1 / 20 of the shortest '
                   'period of interest for accuracy).',
              tip='Time step of the time-dependent study.'),
        Param('rho_infinity', 'float', 0.8, label='Spectral radius at infinity', unit='1', min=0.0, max=1.0,
              visible_if=(('time_integration', ('generalized_alpha',)),),
              help='generalized_alpha: 1 = no numerical damping, 0 = the most (high modes removed in one step).',
              tip='Numerical damping of the generalized-alpha scheme: 1 none, 0 the most.'),
        Param('rayleigh_alpha', 'float', 0.0, label='Rayleigh mass coefficient', unit='1/s',
              soft_min=0.0, soft_consequence=RAYLEIGH_CONSEQUENCE,
              help='alpha of the damping C = alpha M + beta K (newmark, generalized_alpha, frequency_response).',
              tip='Mass-proportional damping (damps low frequencies).'),
        Param('rayleigh_beta', 'float', 0.0, label='Rayleigh stiffness coefficient', unit='s',
              soft_min=0.0, soft_consequence=RAYLEIGH_CONSEQUENCE,
              help='beta of the damping C = alpha M + beta K (newmark, generalized_alpha, frequency_response).',
              tip='Stiffness-proportional damping (damps high frequencies).'),
    )


def time_param(name, label, unit, help_text, tip, default=0.0):
    return Param(name, 'float', default, label=label, unit=unit, time_dependent=True, help=help_text, tip=tip)


TIME_FACTOR_PARAM = time_param('time_factor', 'Time factor', '1', 'Multiplies the load (may use t; evaluated at '
                               'the end of each time step).', 'Scales the load in time.', default=1.0)


def dynamics_kwargs(values) -> dict:
    """Solver keyword arguments of the time settings."""
    return {name: values[name] for name in ('time_integration', 'time_step', 'rho_infinity', 'rayleigh_alpha',
                                            'rayleigh_beta')}


def time_function(ctx, value):
    """Callable t -> float of a resolved time_dependent value (end-of-step values for the implicit steps)."""
    if uses_time(value):
        namespace = dict(ctx.parameters)

        def at(t):
            namespace['t'] = float(t)
            return evaluate_scalar(value, namespace)
        return at
    number = ctx.eval_scalar(value) if isinstance(value, (str, Expression)) else float(value)
    return lambda t: number


def node_values(ctx, value, points) -> np.ndarray:
    """Float64 (k,) of a resolved field_dependent value (number or expression of x, y) at node points (k, 2)."""
    points = np.asarray(points, dtype=np.float64)
    if isinstance(value, (str, Expression)):
        namespace = dict(ctx.parameters)
        namespace['x'], namespace['y'] = points[:, 0], points[:, 1]
        result = compile_expression(value).evaluate(namespace, xp=np)
    else:
        result = float(value)
    result = np.array(np.broadcast_to(np.asarray(result, dtype=np.float64), (len(points),)))
    if not np.all(np.isfinite(result)):
        raise ValueError(f'{value!r} is not finite at every node')
    return result


def selected_nodes(ctx, solver, selection) -> np.ndarray:
    """Sorted mesh nodes of the elements of the selected domains."""
    cells = np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool).reshape(-1)
    return np.unique(solver.domain.mesh.triangles[cells][:, :3].astype(np.int64))


def initial_values_feature(params, apply, what, dof_text):
    """The initial_values FeatureType: params evaluated at the nodes of the selected domains."""
    return FeatureType(
        'initial_values', 'Initial values', 'domain_condition', 'domain', params=params,
        summary=f'Starts the {what} from a given displacement and velocity (time-dependent study).',
        description=(f'Displacement and velocity at t = 0 of the nodes of the selected domains ({dof_text}; may use '
                     'x, y; held dofs start at 0) for the newmark / generalized_alpha integrations; read once before '
                     'the first step, the last feature wins on shared nodes. The initial acceleration solves M a = f - '
                     'C v - K u.'),
        apply=apply, validate=_validate_initial_values, grids=(TRIANGLE_MESH,))


def _validate_initial_values(vctx, physics_spec, feature_spec, values):
    vctx = background_context(vctx, physics_spec)
    settings = physics_spec.settings or {}
    if (vctx.study_type == TIME_DEPENDENT_STUDY
            and settings.get('time_integration', 'newmark') in DYNAMIC_INTEGRATIONS):
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f"initial_values '{feature_spec.name}' is read only by a {TIME_DEPENDENT_STUDY} study with "
                  f"time_integration {' / '.join(DYNAMIC_INTEGRATIONS)}: here it changes nothing")]


def _apply_energy_monitor(ctx, solver, feature_spec, values, selection):
    return solver.add_energy_monitor(values['quantity'])


def _energy_monitor_result(session, solver, monitor, feature_spec, options):
    return probe_result(monitor, unit='J')


def energy_monitor_feature(what):
    """The energy_monitor FeatureType (no selection) of a solver with add_energy_monitor."""
    return FeatureType(
        'energy_monitor', 'Energy monitor', 'monitor', None, result_kind='timeseries',
        params=(Param('quantity', 'choice', 'total_energy', label='Quantity', choices=ENERGY_QUANTITIES,
                      help='kinetic_energy v^T M v / 2, strain_energy u^T K u / 2 or their sum total_energy.',
                      tip='Which energy to record.'),),
        summary=f'Records the kinetic, strain or total energy of the {what} at every solve or time step.',
        description="Result 'timeseries' [J]: one sample per stationary solve or time step (t = the end of the step).",
        apply=_apply_energy_monitor, result=_energy_monitor_result, grids=(TRIANGLE_MESH,))


def energy_scalar_outputs(settings_values, physics_spec):
    return ENERGY_QUANTITIES


def steps_in_time(settings_values):
    """True: the type has a finite dt_limit (time_step) in a time_dependent study."""
    return True


def mass_issues(vctx, settings_values, what) -> list:
    """Errors for materials without rho > 0 when the study needs the mass (eigenfrequency, frequency_response, dynamic
    time_dependent)."""
    needs_mass = (vctx.study_type in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)
                  or (vctx.study_type == TIME_DEPENDENT_STUDY
                      and settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS))
    issues = []
    if not needs_mass:
        return issues
    for material, properties, _ in merged_materials(vctx):
        if properties is None or not material.selection:
            continue
        rho = plain_value(properties.get('rho'), vctx.parameters)
        if properties.get('rho') is None or (rho is not None and rho <= 0.0):
            issues.append(Issue('error', ('material', material.name),
                                f"material '{material.name}' has no density rho > 0: the {vctx.study_type} study "
                                f'needs the {what} mass'))
    return issues


def time_step_items(label, unknowns, scale, settings_values, stepping):
    """TimeItems of a time_dependent run: the effective-matrix LU (and the mass LU of the initial acceleration) once,
    one solve and the load / output work per step; (items, dt_limit)."""
    if not stepping:
        return (), math.inf
    dynamic = settings_values.get('time_integration') in DYNAMIC_INTEGRATIONS
    items = (te.TimeItem(f'{label}: time-step factorisation', 'factorisation', 2.0 if dynamic else 1.0, 'guess',
                         (te.HostLU(unknowns, dimensions=2, scale=scale),)),
             te.TimeItem(f'{label}: time step (loads, solve, outputs)', 'step', 1.0, 'guess',
                         (te.HostSolve(unknowns, dimensions=2, scale=scale), te.PythonCalls(40)), per_step=True))
    return items, float(settings_values.get('time_step') or math.inf)
