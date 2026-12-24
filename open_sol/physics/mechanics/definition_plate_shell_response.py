"""Model-layer pieces the plate and shell definitions share for their frequency_response study
(plate_shell_response.FrequencyResponse): the loss factor of the materials, the frequency_probe and base_acceleration
features, the constant_load switch of the shell's loads, validation and estimate items."""
from dataclasses import replace

from ...core import time_estimate as te
from ...core.constants import TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_CSR_ENTRY_BYTES, host_lu_bytes,
                                    host_real_lu_bytes)
from ...model.definition_helpers import frequency_sweep_counts, reduced_sweep_memory_items
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import LOSS_PROPERTIES, frequency_probe_feature
from .definition_structural_dynamics import time_function, time_param
from .materials import OPTIONAL_LOSS_SCHEMA

LOSS_FACTOR_PARAM = replace(
    LOSS_PROPERTIES[0],
    help='Isotropic structural loss factor eta: the elastic stiffness of the element becomes k (1 + j eta) (exp(+j '
         'omega t)), so Q ~ 1 / eta. Read by the frequency_response study only (modes and time steps are undamped by '
         'it); the geometric stiffness of a prestress stays lossless. Unset = 0; typical 1e-4 (quartz) to 1e-2 '
         '(metals; polymers higher).',
    tip='Damping of the vibration as a fraction of the stiffness; the quality factor of a resonance is about 1 divided '
        'by it. Used by the frequency response study.')
LOSS_SCHEMA = {'mechanical_loss_factor': OPTIONAL_LOSS_SCHEMA['mechanical_loss_factor']}
CONSTANT_LOAD_PARAM = Param(
    'constant_load', 'bool', False, label='Constant load',
    help='frequency_response study: the load does not vibrate; it only shapes and prestresses the shell about which '
         'the other loads drive the vibration (needs prestressed_modes or large_deflection). load_path study: the load '
         'acts in full from the start, the load factor scales only the others. The other studies ignore the switch.',
    tip='Tick for a load that stays constant while the others vibrate or grow, such as weight or an overpressure. Only '
        'used by the frequency response and load path studies.')
_RATE_UNIT = 'm/s^2'


# ---- features ----
def _apply_frequency_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"frequency_probe '{feature_spec.name}' needs exactly one point object, got "
                         f'{len(selection.objects)}')
    return solver.add_frequency_probe(ctx.point_node(selection.objects[0]), feature_spec.name)


def base_acceleration_feature(what, axes, apply) -> FeatureType:
    """The base_acceleration FeatureType with a parameter a_<axis> per axis; apply(solver, [callables of t])."""
    def apply_values(ctx, solver, feature_spec, values, selection):
        apply(solver, [time_function(ctx, values[f'a_{axis}']) for axis in axes])
    return FeatureType(
        'base_acceleration', 'Base acceleration', 'domain_condition', None,
        params=tuple(time_param(f'a_{axis}', f'Acceleration along {axis}', _RATE_UNIT,
                                f'Acceleration of all supports together along global {axis} (may use t).',
                                f'How strongly the supports are shaken along {axis}.',
                                default=1.0 if axis == 'z' else 0.0) for axis in axes),
        summary=f'Shakes all supports of the {what} together (shaker table, vibrating housing, seismic mass).',
        description=(f'Every support accelerates with a: the {what} feels the load -M a on its mass and the '
                     'displacements, velocities and probes are relative to the '
                     'supports. frequency_response: the amplitude at phase 0; time_dependent: a(t) at the end of each '
                     'step; stationary: a constant acceleration, e.g. weight for a = 9.81 upwards. Needs rho > 0. '
                     'Damping by rayleigh_alpha acts on the relative velocity. Several add.'),
        apply=apply_values, grids=(TRIANGLE_MESH,))


def response_features(what, components, axes, apply_base) -> tuple:
    return (base_acceleration_feature(what, axes, apply_base),
            frequency_probe_feature(_apply_frequency_probe, components, (TRIANGLE_MESH,)))


def response_support_result(solver, support):
    """The complex reaction table of a support while a frequency response is shown, else None."""
    return None if solver.shown_response is None else solver.response_reactions(support)


# ---- validation ----
def response_issues(vctx, physics_spec, probe_types) -> list:
    """Warnings for result features a frequency_response study never fills (vctx: the background_context)."""
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY:
        return []
    return [Issue('warning', feature_path(physics_spec, feature),
                  f"{feature.type} '{feature.name}' records solves and time steps, not frequencies: its result will be "
                  'missing (use a frequency_probe)')
            for feature in physics_spec.features if feature.enabled and feature.type in probe_types]


def constant_load_issues(vctx, physics_spec, has_static_state) -> list:
    """Errors for constant loads of a frequency response without a static state for them to act on."""
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY or has_static_state:
        return []
    return [Issue('error', feature_path(physics_spec, feature),
                  f"the constant load '{feature.name}' changes nothing here: tick prestressed_modes or "
                  'large_deflection (the vibration of the loaded shell), or switch the feature off')
            for feature in physics_spec.features if feature.enabled and (feature.params or {}).get('constant_load')]


# ---- estimates ----
def _damped(context, settings_values) -> bool:
    """A damping term makes the operator complex; without one HarmonicSystem factors it real."""
    layers = (feature.params or {} for feature in context.physics_spec.features if feature.enabled)
    return bool(settings_values.get('rayleigh_alpha') or settings_values.get('rayleigh_beta')
                or any(params.get('loss_factor') for params in layers)
                or context.material_sets('mechanical_loss_factor'))


def response_memory_items(what, context, settings_values, unknowns, entries, scale) -> tuple:
    """Host items of the harmonic system: the scaled K, L, M, C and the operator (full and free dofs), its SuperLU
    factor (2D heuristic x scale) and a reduced sweep's basis; () for the other studies."""
    if context.spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return ()
    kind, entry_bytes, lu_bytes = (('complex', COMPLEX128_CSR_ENTRY_BYTES, host_lu_bytes)
                                   if _damped(context, settings_values) else
                                   ('real', FLOAT64_CSR_ENTRY_BYTES, host_real_lu_bytes))
    return ((f'{what}: scaled K, loss, M, C and {kind} operator (host CSR)',
             (8 * FLOAT64_CSR_ENTRY_BYTES + 3 * entry_bytes) * entries),
            (f'{what}: {kind} SuperLU factor of a frequency (host heuristic)', scale * lu_bytes(unknowns, 2)),
            *reduced_sweep_memory_items(context, unknowns, entries))


def response_time_items(what, context, settings_values, unknowns, entries, scale) -> tuple:
    """One factor (complex with damping) and solve per frequency (reduced sweeps: per expansion point); () for the other
    studies."""
    if context.spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return ()
    sweep, damped = frequency_sweep_counts(context), _damped(context, settings_values)
    return (te.TimeItem(f'{what}: LU of the driven operator', 'solve', sweep['factorizations'],
                        sweep['factorizations_kind'],
                        (te.HostLU(unknowns, dimensions=2, complex=damped, scale=scale),
                         te.HostStream(10 * COMPLEX128_CSR_ENTRY_BYTES * entries))),
            te.TimeItem(f'{what}: harmonic solves', 'solve', sweep['solves'], sweep['solves_kind'],
                        (te.HostSolve(unknowns, dimensions=2, complex=damped, rhs=1 if damped else 2, scale=scale),
                         te.PythonCalls(60))))
