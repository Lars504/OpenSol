"""Model-layer definition of the light_heating feature of solid_mechanics (triangles, axisymmetric) and
solid_mechanics_3d (tetrahedra): the heat of the absorbed light pushes the vibrations by thermal expansion and extends
the g0 table (photothermal.add_heat). No cupy at module level."""

from ...core import time_estimate as te
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import MemoryEstimate
from ...fem.object_surfaces import selected_facets
from ...model.definition_helpers import coupled_optical_name, element_order, evaluates_to, merged_materials
from ...model.definition_quantum import LIGHT_HEATING_FEATURE, light_is_absorbed
from ...model.schema import FeatureType, Issue, Param, feature_path, refusal_issue, resolve_values
from ...solvers.direct_estimates import mesh_superlu_bytes
from .definition_common import (OPTOMECHANICAL_STUDIES, _solid_settings, modal_resonance_count, solid_part,
                                solid_scalar_dofs)

_COUPLING_FEATURE = 'optomechanical_coupling'
CLAMP_FEATURES = ('fixed', 'fixed_domain')        # supports that hold every component: attached to something large
_LIGHT_OF_SOLID = {'solid_mechanics': 'em_fdfd_bor', 'solid_mechanics_3d': 'em_fdfd_3d'}
TIME_ITEM = 'heat of the light per vibration mode'
# unknowns of the 5-point / 7-point diffusion curves whose factor costs as much as that of a quadratic element mesh
_FACTOR_SCALE = {TRIANGLE_MESH: 2.0, TETRAHEDRON_MESH: 3.0}
_MESH_ENTRIES = {TRIANGLE_MESH: 15, TETRAHEDRON_MESH: 27}

_PARAMS = (
    Param('coupling', 'ref', None, label='Light', ref_kind='feature', optional=True,
          help=f"'solid.feature' key of the {_COUPLING_FEATURE} whose light heats. Empty: the only one of this solid.",
          tip="The 'Optomechanical coupling' whose light heats.\n\nEmpty: the only one there is."),
    Param('absorption_rate', 'float', None, label='Absorption rate', unit='Hz', min=0.0, optional=True,
          help='kappa_abs / (2 pi) [Hz], the part of the linewidth that turns into heat; heats where the materials of '
               'the light model absorb, or, where none does, like the electric energy in the solids. Empty: from the '
               'losses of the materials (loss budget). 0: the light heats nothing, and the result says so.',
          tip='The part of the width of the light resonance that comes from absorption, in hertz. Leave it empty to '
              'use the losses of the materials; type it when they are not known but the absorption was measured.'),
    Param('index_per_kelvin', 'float', 0.0, label='Index change per kelvin', unit='1/K',
          help='dn / dT of the solid at constant strain (what expansion does to the index is in the photoelastic '
               'part): the temperature that a vibration makes in itself then moves the resonance too, a factor 1 + r '
               'on the optical damping and spring, r = that shift / g_om. 0: left out, and the notes say so.',
          tip='How much the refractive index of the solid changes per kelvin. The vibration warms and cools the solid '
              'a little, and this shifts the light. 0 leaves this small effect out.'),
    Param('T0', 'float', 293.15, label='Temperature of the solid', unit='K', min=0.0, min_exclusive=True,
          help='Absolute temperature: read with index_per_kelvin (the vibration makes -j omega T0 beta : eps of heat), '
               'and below 5 K for a warning about room-temperature library values of k and cp.',
          tip='Temperature of the vibrating solid, in kelvin.\n\nRoom temperature: 293.15 K.'),
    Param('clamps_stay_cold', 'bool', True, label='Fixed supports stay cold',
          help='The nodes of every enabled Fixed and Fixed (domain) support keep their temperature: the solid hangs on '
               'something large there. Off: only the selected faces are cold.',
          tip='The places where the solid is held fast carry the heat away and keep their temperature. Switch it off '
              'when a support insulates.'),
)
_SUMMARY = ('The light absorbed in the solid heats it, and the thermal expansion pushes the vibrations, often much '
            'harder than the light itself.')
_DESCRIPTION = (
    'Heat of the absorbed light on a vibrating solid (photothermal back-action), added to the g0 table of its '
    f'{_COUPLING_FEATURE}: em_fdfd_bor light with an axisymmetric solid_mechanics on the same triangles, or em_fdfd_3d '
    'light with solid_mechanics_3d on the same tetrahedra. Light of n photons absorbs hbar omega_L kappa_abs n [W]; at '
    'the frequency omega of each mode (exp(+j omega t)) the heat spreads by (K_T + j omega C_T) theta = q in the solid '
    'alone and pushes the mode with int beta : eps theta dV, beta = C : alpha. zeta = this force / the radiation '
    'pressure force -hbar g_om n (moving boundary + photoelastic, the force behind g0) = -omega_L kappa_abs b^T (K_T + '
    'j omega C_T)^-1 q / g_om. Columns at the end of the table: heat_in_phase = Re zeta, heat_delayed = -Im zeta (> 0: '
    'the force lags; then light below the resonance cools and light above it amplifies), absorbed_power_per_photon '
    '[W], heating_per_photon [K] (steady rise at the hottest place; nan without a cold place), onset_photon_number '
    '(photons at which the mode starts to oscillate by itself with the laser half a linewidth beside the resonance: > '
    '0 above it, < 0 below; from the Q of the mode without a bath; nan without a loss). Frequencies, Q and g0 do not '
    'change. A cavity_drive of the quantum_noise study then cools or amplifies with this heat, the noise of the '
    'absorption included. Where the light hardly sees a mode (g0 next to nothing by symmetry) zeta is one round-off '
    'number over another. The selected faces (outer faces, or outlines of objects) and, with clamps_stay_cold, the '
    'Fixed supports are held cold; every other surface is insulated. Materials of the solid: alpha, k, cp, rho. Not in '
    'it: the mean heating in the modes and the resonance, absorption at the surface, radiation and gas cooling, '
    'conductivity that changes with temperature. One complex host factor per mode, one real one for the steady rise.')


def _apply(ctx, solver, feature_spec, values, selection):
    from .photothermal import LightHeating
    clamps = [feature.name for physics in ctx.spec.physics if physics.name == solver.name
              for feature in physics.features if feature.enabled and feature.type in CLAMP_FEATURES]
    heating = LightHeating(feature_spec.name, _name_of(values['coupling']), values['absorption_rate'],
                           values['index_per_kelvin'], values['T0'], clamps if values['clamps_stay_cold'] else (),
                           selected_facets(ctx, solver, selection))
    solver.light_heatings.append(heating)
    return heating


# ---- validation ----
def _name_of(key) -> str:
    """Feature name in a 'physics.feature' key, '' for none."""
    return (key or '').rpartition('.')[2]


def _coupling_of(vctx, physics_spec, feature_spec, values, path) -> tuple:
    """(the optomechanical_coupling spec heated by, None when unclear; issues)."""
    enabled = [feature for feature in physics_spec.features if feature.enabled]
    couplings = [feature for feature in enabled if feature.type == _COUPLING_FEATURE]
    listed = ', '.join(feature.name for feature in couplings) or 'none'
    if not couplings:
        return None, [Issue('error', path, f'light_heating needs an {_COUPLING_FEATURE} on the same solid: it names '
                                           'the light that heats')]
    if not values['coupling'] and len(couplings) > 1:
        return None, [Issue('error', path, f"the solid has {len(couplings)} {_COUPLING_FEATURE} features ({listed}): "
                                           "name in 'coupling' the one whose light heats")]
    keys = {feature.name: f'{physics_spec.name}.{feature.name}' for feature in couplings}
    chosen = next((feature for feature in couplings if values['coupling'] in (None, '', keys[feature.name])), None)
    if chosen is None:
        return None, [Issue('error', path, f"coupling '{values['coupling']}' is no enabled {_COUPLING_FEATURE} of this "
                                           f'solid (it has: {listed})')]
    others = [feature.name for feature in enabled if feature.type == LIGHT_HEATING_FEATURE
              and feature is not feature_spec and isinstance(feature.params, dict)
              and feature.params.get('coupling') in (None, '', keys[chosen.name])]
    if others:
        return chosen, [Issue('error', path, f"'{', '.join(others)}' heats with the light of '{chosen.name}' too: keep "
                                             'one light_heating per coupling')]
    return chosen, []


def _light_issues(vctx, physics_spec, coupling, path) -> list:
    """Errors for a light the heat cannot be taken from: another type, another mesh, light that turns around."""
    values = coupling.params if isinstance(coupling.params, dict) else {}
    issues, name = [], coupled_optical_name(coupling)
    if values.get('scattering', 'forward') != 'forward':
        issues.append(Issue('error', path, f"'{coupling.name}' has scattering {values['scattering']}: the heat of "
                                           "light that turns around is not modelled for solids (set 'forward')"))
    if values.get('light_source') == 'file':
        return [Issue('error', path, f"'{coupling.name}' takes its light from a file: the heat is handed over element "
                                     'by element on one mesh of light and solid, which a file has not. Solve the light '
                                     'in this model, or remove light_heating (the coupling then says how hard the heat '
                                     'that is left out pushes)')]
    optical = next((physics for physics in vctx.spec.physics if physics.name == name), None)
    if optical is None:                                    # reported at the coupling
        return issues
    needed = _LIGHT_OF_SOLID[physics_spec.type]
    if optical.type != needed:
        shape = 'an axisymmetric solid' if needed == 'em_fdfd_bor' else 'a 3D solid'
        return [*issues, Issue('error', path, f"the heat of '{name}' ({optical.type}) cannot be handed to this solid: "
                                              f'{shape} takes it from {needed} light on the same mesh')]
    try:
        same = vctx.spec.mesh_of(optical) is vctx.spec.mesh_of(physics_spec)
    except KeyError:                                       # reported by the mesh checks
        return issues
    if not same:
        issues.append(Issue('error', path, f"'{name}' and '{physics_spec.name}' run on different meshes: the heat is "
                                           'handed over element by element. Give both physics the same mesh'))
    return issues


def _material_issues(vctx, path) -> list:
    """What the solid materials do not say: no expansion or no conductivity (overridable), no heat capacity (error)."""
    issues, expands = [], False

    def given(properties, *names):
        return any(evaluates_to(properties.get(name), vctx.parameters, lambda value: value != 0.0) for name in names)
    solids = [(material, properties) for material, properties, _ in merged_materials(vctx)
              if properties is not None and material.selection
              and given(properties, 'youngs_modulus', 'c11', 'shear_modulus')]
    for material, properties in solids:
        expands |= given(properties, 'alpha', 'alpha_xx', 'alpha_yy', 'alpha_zz')
        missing = [name for name in ('rho', 'cp') if not given(properties, name)]
        if missing:
            issues.append(Issue('error', path, f"material '{material.name}' sets no {' / '.join(missing)}: how fast "
                                               'the solid warms needs its heat capacity rho cp. Type what is missing'))
        if not given(properties, 'k', 'k_xx', 'k_yy', 'k_zz'):
            issues.append(refusal_issue(vctx.spec, path, f"material '{material.name}' has no thermal conductivity k: "
                                                         'type it, the heat has to flow to the clamps',
                                        'no heat flows in it'))
    if solids and not expands:
        issues.append(refusal_issue(vctx.spec, path, 'no material of the solid expands with temperature: give it a '
                                                     'thermal expansion alpha', 'the heat pushes nothing'))
    return issues


def _validate(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type not in OPTOMECHANICAL_STUDIES:
        issues.append(Issue('warning', path, 'light_heating is read only by an '
                                             f"{' or '.join(OPTOMECHANICAL_STUDIES)} study (this model runs "
                                             f'{vctx.study_type}): it does nothing here'))
    coupling, found = _coupling_of(vctx, physics_spec, feature_spec, values, path)
    issues += found
    if values['absorption_rate'] == 0.0:                   # says that nothing heats: nothing is solved
        return issues
    if coupling is not None:
        issues += _light_issues(vctx, physics_spec, coupling, path)
    if values['absorption_rate'] is None and not light_is_absorbed(vctx):
        issues.append(Issue('error', path, 'no material absorbs light, so nothing tells how much of it turns into '
                                           'heat: type absorption_rate, the absorbed part of the measured linewidth, '
                                           'or give the solid a sigma_e'))
    settings = _solid_settings(vctx, physics_spec)
    refused = [text for name, text in (('piezoelectric', 'a piezoelectric solid'),
                                       ('axial_wavenumber', 'guided modes (axial_wavenumber)'),
                                       ('azimuthal_order', 'an azimuthal_order other than 0'))
               if settings.get(name) not in (None, False, 0)]
    refused += [f'periodic sides along {axis}' for axis in ('x', 'y', 'z') if settings.get(f'periodic_{axis}')]
    if refused:
        issues.append(Issue('error', path, f"light_heating does not model {', '.join(refused)}"))
    if settings.get('geometric_nonlinearity'):
        issues.append(Issue('warning', path, 'light_heating reads the small strain of the mode: with '
                                             'geometric_nonlinearity the part that the static deformation adds (grad '
                                             'u0 . grad u) is left out of the push, which matters for strongly bent or '
                                             'buckled solids'))
    issues += _material_issues(vctx, path)
    cold = bool(feature_spec.selection) or values['clamps_stay_cold'] and any(
        feature.enabled and feature.type in CLAMP_FEATURES for feature in physics_spec.features)
    if not cold:
        issues.append(Issue('warning', path, 'nothing keeps the solid cold: without a Fixed support (clamps_stay_cold '
                                             'on) or a selected face there is no steady temperature, and '
                                             'heating_per_photon stays empty. The force at the frequency of a '
                                             'vibration is computed all the same'))
    from ..heat.harmonic_heat import cold_library_warning
    text = cold_library_warning(vctx, values['T0'])
    if text:
        issues.append(Issue('warning', path, text))
    return issues


# ---- estimates ----
def _memory(values, n_selected_cells, mesh, context):
    """Host items (uncalibrated): the thermal operators of the solid's scalar dofs and one complex factor (counted)."""
    if values.get('absorption_rate') == 0.0:
        return MemoryEstimate.from_items()
    settings_values = _solid_settings(context, context.physics_spec)
    unknowns = solid_scalar_dofs(context.spec, mesh, settings_values)
    return MemoryEstimate.from_items(host_items=(
        ('heat of the light: thermal operators (conductance, capacity, complex sum)',
         4 * 12 * _MESH_ENTRIES[mesh.kind] * unknowns),
        ('heat of the light: one complex factor (counted fill)', mesh_superlu_bytes(
            mesh, element_order(settings_values), unknowns, _MESH_ENTRIES[mesh.kind] * unknowns,
            part=solid_part(context.spec, mesh, settings_values), complex_values=True))))


def light_heating_time(settings_values, mesh, context):
    """TimeEstimate of the enabled light_heating features of the solid: per feature one complex host factor and solve
    per vibration mode and one real one for the steady rise; None without such features."""
    items, dimensions = [], 3 if mesh.kind == TETRAHEDRON_MESH else 2
    for feature in context.physics_spec.features:
        if not feature.enabled or feature.type != LIGHT_HEATING_FEATURE:
            continue
        try:
            values = resolve_values(_PARAMS, feature.params, context.parameters)
        except (KeyError, ValueError, TypeError):          # reported by validate
            continue
        if values['absorption_rate'] == 0.0:
            continue
        unknowns, scale = solid_scalar_dofs(context.spec, mesh, settings_values), _FACTOR_SCALE[mesh.kind]
        items.append(te.TimeItem(TIME_ITEM, 'factorisation', float(modal_resonance_count(context) + 1), 'exact',
                                 (te.HostLU(unknowns, dimensions=dimensions, complex=True, scale=scale),
                                  te.HostSolve(unknowns, dimensions=dimensions, complex=True, rhs=1, scale=scale))))
    return te.TimeEstimate(tuple(items)) if items else None


def light_heating_feature(grids) -> FeatureType:
    """The light_heating FeatureType on the mesh kinds `grids`."""
    return FeatureType(
        LIGHT_HEATING_FEATURE, 'Heat of the absorbed light', 'boundary_condition', 'boundary', params=_PARAMS,
        min_entities=0, summary=_SUMMARY, description=_DESCRIPTION, apply=_apply, validate=_validate,
        memory_estimate=_memory, memory_estimate_context=True, grids=grids)
