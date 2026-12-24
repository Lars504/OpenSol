"""Model-layer pieces of the thermal strain of beams and frames (line_thermal.LineTemperature): the feature
thermal_load, the expansion property, their validation and the coupling heat_beam_thermal_strain (heat -> beam / frame;
registered by definition_frame.register)."""
from ...core.constants import TENSOR_MESH
from ...coupling.coupling_term import CouplingTerm
from ...coupling.index_terms import after_source_step, physics_and_type
from ...model.definition_helpers import merged_materials
from ...model.schema import (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, CouplingType, FeatureType, Issue,
                             feature_path)
from .coupling import make_temperature_rise_transform
from .definition_common import MATERIAL_PROPERTIES
from .definition_structural_dynamics import TIME_FACTOR_PARAM
from .line_thermal import EXPANSION_ARRAYS, TEMPERATURE_SLOT

THERMAL_LOAD_FEATURE = 'thermal_load'
HEAT_BEAM_NAME = 'heat_beam_thermal_strain'
_HEAT_TYPE_NAME = 'heat'                     # = physics.heat.definition.HEAT_TYPE_NAME (not imported)
_TARGET_TYPE_NAMES = ('beam', 'frame')       # = BEAM_TYPE_NAME, FRAME_TYPE_NAME (they import this module)
EXPANSION_PARAM = next(param for param in MATERIAL_PROPERTIES if param.name == 'alpha')
EXPANSION_SCHEMA = {name: (0.0, ('alpha',)) for name in EXPANSION_ARRAYS}   # allocated when a material sets alpha
TEMPERATURE_SLOT_DOC = {TEMPERATURE_SLOT: (
    'K', f'Temperature change from {HEAT_BEAM_NAME}, uniform over the section and per element (frame: the cell at the '
         'element midpoint), added to the thermal_load features. Each transfer replaces it.')}


def thermal_load_feature(params, where, target, apply, extra_params=(), **options) -> FeatureType:
    """The thermal_load FeatureType of a line type: its temperature params, then the time factor."""
    return FeatureType(
        THERMAL_LOAD_FEATURE, 'Temperature change', 'domain_condition', target,
        params=(*params, TIME_FACTOR_PARAM, *extra_params),
        summary='Heats or cools the structure: it grows, bends or pushes against its supports.',
        description=f'Temperature change x time_factor(t) {where}: free axial strain alpha dT and, from a gradient '
                    'over the section, a free curvature. Consistent element loads (exact nodal values); the axial force '
                    'and moments shown leave out the free strain, so an unrestrained bar has N = 0 and one held at '
                    'both ends N = -E A alpha dT. Needs the material property alpha. Several add, also to the '
                    f'temperature of a {HEAT_BEAM_NAME} coupling. The loads count in buckling, dynamics and '
                    'prestressed modes as any other.',
        apply=apply, grids=(TENSOR_MESH,), **options)


def _has_expansion(vctx) -> bool:
    """Whether a selected material sets alpha (or its data does not resolve: reported there)."""
    return any(properties is None or properties.get('alpha') is not None
               for material, properties, _ in merged_materials(vctx) if material.selection)


def validate_thermal(vctx, physics_spec, settings_values) -> list:
    """An error per thermal_load of a model without any expansion coefficient; a warning when the modes or
    the frequency response leave the temperature (features or coupling) out."""
    loads = [feature for feature in physics_spec.features
             if feature.enabled and feature.type == THERMAL_LOAD_FEATURE]
    if _has_expansion(vctx):
        sources = [feature.name for feature in loads] + [
            coupling.name for coupling in vctx.spec.couplings
            if coupling.enabled and coupling.type == HEAT_BEAM_NAME and coupling.target == physics_spec.name]
        if (sources and vctx.study_type in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY)
                and not settings_values.get('prestressed_modes')):
            return [Issue('warning', ('physics', physics_spec.name),
                          f"the temperature change of {', '.join(sources)} does not enter "
                          f'the {vctx.study_type} study: tick prestressed_modes to include its axial forces')]
        return []
    return [Issue('error', feature_path(physics_spec, feature),
                  f"thermal_load '{feature.name}' has no effect: no material sets the thermal expansion coefficient "
                  'alpha; set it (steel 1.2e-5 1/K)')
            for feature in loads]


# ---- coupling: heat -> beam, frame ----
class _HeatToLine(CouplingTerm):
    """The heat -> beam / frame term: after the flush of a run a quasi_static target whose steps have reached its end
    solves once more on the final temperature (line_thermal.FinalTemperature; one whose last window is still open
    steps over it with that temperature anyway)."""

    def __init__(self, runner, *args, **options):
        super().__init__(*args, **options)
        self._runner = runner

    def flush(self, physics_by_name):
        super().flush(physics_by_name)
        target = physics_by_name[self.target]
        if self._runner.t - target.time < 0.5 * self._runner.dt_sync:
            target.solve_final_temperature()


def _create_heat(ctx, coupling_spec, values, every):
    return _HeatToLine(ctx.sim.runner, coupling_spec.source, 'T', coupling_spec.target, TEMPERATURE_SLOT,
                       make_temperature_rise_transform(tuple(ctx.domain.materials.shape), ctx.xp), every=every,
                       name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every),
                       initial_transfer=True)


def _validate_heat(vctx, coupling_spec, values):
    target, _ = physics_and_type(vctx, coupling_spec.target)
    if target is None or _has_expansion(vctx):
        return []
    return [Issue('error', ('coupling', coupling_spec.name),
                  f"no material sets the thermal expansion coefficient alpha, so the temperature does nothing to "
                  f"'{target.name}': set alpha (steel 1.2e-5 1/K) or remove the coupling")]


def _writes_heat(vctx, coupling_spec):
    return {TEMPERATURE_SLOT: ''}


HEAT_BEAM_THERMAL_STRAIN = CouplingType(
    HEAT_BEAM_NAME, 'Thermal expansion of beams and frames (heat -> beam, frame)', _HEAT_TYPE_NAME,
    _TARGET_TYPE_NAMES,
    summary='Heats a beam or the members of a frame with the temperature of a heat physics on the same cells: they '
            'grow and push against their supports.',
    description='Each transfer writes dT = T - T0 of the heat physics (T0: the temperature free of thermal strain) '
                f'into the {TEMPERATURE_SLOT} slot: a beam takes the temperature of each of its cells, a frame that of the '
                'cell at each element midpoint (a member crossing a temperature profile needs n_elements enough to '
                'follow it). Uniform over the section: add a thermal_load for a gradient. Stationary: after the heat '
                'solve. time_dependent: the initial temperature before the first step, then after each heat step, so '
                'every step of the structure sees the temperature at its start (one coupling interval old); a '
                'quasi_static run ends with one more solve on the final temperature, the steps with inertia keep that '
                'lag. The modes and the frequency response take the temperature only with prestressed_modes. One-way: '
                'the deformation does not change the heat flow.',
    create=_create_heat, validate=_validate_heat, writes=_writes_heat, mesh_transfer='value',
    value_kind='interpolate')
