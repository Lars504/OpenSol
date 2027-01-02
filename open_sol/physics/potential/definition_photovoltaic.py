"""Model-layer pieces of impressed currents and light (photovoltaic.py) shared by the definitions of electric_currents
and electric_currents_transient: the material properties, the slot text, the impressed_current and light_intensity
features, the validation, the memory and time items. Imports no definition module and no cupy."""
from ...core import time_estimate as te
from ...core.circuit_sources import parse_source
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES
from ...core.mirror import mirror_faces
from ...core.model_check import ModelCheck
from ...fem.diffusion import gradient_load_estimates
from ...model.definition_helpers import (evaluates_to, merged_materials, mesh_kind_of, model_check_level,
                                         numpy_calls, optional_material_param, spec_merged_materials)
from ...model.schema import FeatureType, Issue, Param, feature_path
from ...model.varied_values import stays_idle
from .photovoltaic import (IMPRESSED_CURRENT_FEATURE, LIGHT_ARRAYS, LIGHT_INTENSITY_FEATURE, LIGHT_INTENSITY_SLOT,
                           MODE_LIGHT_COUPLING, PHOTOCONDUCTIVITY_ARRAY, PHOTOVOLTAIC_ARRAYS)

_ELEMENT_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
_CURRENT_PARAMS = ('current_density_x', 'current_density_y', 'current_density_z')
LIT_HOSTS = 2   # = solver_transient_fem.LIT_HOSTS (not imported: the solver imports cupy)

LIGHT_SLOT_DOC = {LIGHT_INTENSITY_SLOT: (
    'W/m^2', 'Light intensity inside the material, one value >= 0 per element (triangles / tetrahedra only); with the '
             'material photovoltaic_x / _y / _z it drives the current b I, with photoconductivity it adds s I to '
             f'sigma_dc. Written by {MODE_LIGHT_COUPLING}; added to the light_intensity features; each transfer '
             'replaces it.')}

_PHOTOVOLTAIC_HELP = (
    'Bulk photovoltaic current density per light intensity, component of J = b I with I the total intensity inside '
    'the material (I = eps0 c n |E|^2 / 2, which is the power flux of a plane wave there); read by electric_currents '
    'and electric_currents_transient on triangle and tetrahedron meshes, with I from light_intensity features and '
    f'{MODE_LIGHT_COUPLING}. Equal to the Glass constant times the absorption coefficient (kappa alpha), or to the '
    'entry of the photovoltaic tensor for the polarisation of the light: in a crystal of class 3m (lithium niobate) '
    'with its polar axis along this direction beta_33 for light polarised along the axis, beta_31 for light across '
    'it. One value per axis: light of mixed polarisation, and the entries beta_15 and beta_22 (currents across the '
    'axis), are not told apart. Components in the model axes (axisymmetric: x is r, y is z; a 2D model has no effect '
    'of the out-of-plane one). Positive = a current along the positive model axis: turning the crystal over '
    'reverses it (check which way the axis of the source points). Unset = 0. No library material sets it: '
    'measured values differ by orders of magnitude with doping, reduction and wavelength.')
_PHOTOCONDUCTIVITY_HELP = (
    'Conductivity added per light intensity: sigma = sigma_dc + s I, isotropic, I the total intensity inside the '
    'material as for photovoltaic_x; read by electric_currents and electric_currents_transient on triangle and '
    'tetrahedron meshes. Often given as the ratio of photo- to dark conductivity: s = (ratio at I) x sigma_dc / I. It '
    'limits the field that light builds up: an open crystal saturates at b I / (sigma_dc + s I), at strong light '
    'b / s. A conductivity that is not proportional to I: enter it as a light_intensity feature scaled to the same '
    'sigma. Unset = 0. No library material sets it.')


def photovoltaic_params() -> tuple:
    """The material properties photovoltaic_x / _y / _z [A/W] and photoconductivity [S m/W]."""
    return (*(optional_material_param(
        f'photovoltaic_{axis}', f'Photovoltaic coefficient along {axis}', 'A/W', (f'photovoltaic_{axis}',),
        help_text=_PHOTOVOLTAIC_HELP,
        tip=f'Current along {axis} that light drives through a crystal such as lithium niobate, per watt of light per '
            'square metre, with no voltage applied. It charges the crystal up slowly (photorefractive effect). '
            'Literature often gives the Glass constant: multiply it by the absorption coefficient. Empty means none.')
              for axis in 'xyz'),
            optional_material_param(
                PHOTOCONDUCTIVITY_ARRAY, 'Photoconductivity per intensity', 'S m/W', (PHOTOCONDUCTIVITY_ARRAY,),
                minimum=0.0, help_text=_PHOTOCONDUCTIVITY_HELP,
                tip='How much the static conductivity rises per watt of light per square metre. It limits the field '
                    'that light builds up in a photorefractive crystal. Empty means the light does not change the '
                    'conductivity.'))


PHOTOVOLTAIC_MATERIAL_PROPERTIES = photovoltaic_params()   # one set of Params for both types (registry rule)


# ---- features ----
def _current_param(axis) -> Param:
    return Param(f'current_density_{axis}', 'float', 0.0, label=f'Current density along {axis}', unit='A/m^2',
                 field_dependent=True,
                 help=f'{axis} component of J_0, a number or an expression of the coordinates (one value per element; '
                      'axisymmetric: x is r, y is z)' + ('; 3D models only.' if axis == 'z' else '.'),
                 tip=f'Current per area that the source drives along {axis}. It may depend on the position.'
                     + (' Only for 3D models.' if axis == 'z' else ''))


def photovoltaic_features(waveform_param=None, validate_waveform=None) -> tuple:
    """(impressed_current, light_intensity) FeatureTypes: electric_currents (no arguments) or
    electric_currents_transient (its waveform Param and the check of its text)."""
    transient = waveform_param is not None
    waveforms = (waveform_param,) if transient else ()
    scaled = ' x waveform(t)' if transient else ''

    def waveform(values) -> tuple:
        """The solver's waveform argument: the feature's text, None when empty; no argument for electric_currents."""
        return (str(values.get('waveform') or '').strip() or None,) if transient else ()

    def apply_current(ctx, solver, feature_spec, values, selection):
        mask = ctx.domain_mask(selection.entities)
        components = tuple(ctx.eval_field(values[name], mask=mask) for name in _CURRENT_PARAMS[:3 if ctx.spec.is_3d
                                                                                                else 2])
        solver.add_impressed_current(feature_spec.name, mask, components, *waveform(values))

    def apply_light(ctx, solver, feature_spec, values, selection):
        mask = ctx.domain_mask(selection.entities)
        solver.add_light(feature_spec.name, mask, ctx.eval_field(values['intensity'], mask=mask), *waveform(values))

    def checked(vctx, physics_spec, feature_spec, values) -> list:
        return list(validate_waveform(vctx, physics_spec, feature_spec, values)) if transient else []

    def validate_current(vctx, physics_spec, feature_spec, values):
        issues = checked(vctx, physics_spec, feature_spec, values)
        path = feature_path(physics_spec, feature_spec)
        driven = _non_zero(values, _CURRENT_PARAMS, vctx.parameters)
        if not vctx.spec.is_3d and _CURRENT_PARAMS[2] in driven:
            issues.append(Issue('error', path, 'current_density_z acts in 3D models only: a 2D model has no current '
                                               'out of its plane'))
        elif not driven and stays_idle(vctx, feature_spec.params, _CURRENT_PARAMS):
            issues.append(Issue('warning', path, 'every component of the impressed current is 0: the feature does '
                                                 'nothing'))
        return issues

    return (
        FeatureType(
            IMPRESSED_CURRENT_FEATURE, 'Impressed current', 'source', 'domain',
            params=tuple(_current_param(axis) for axis in 'xyz') + waveforms,
            summary='Drives a given current density through the selected domains, whatever the field there: a battery, '
                    'a photovoltaic layer or any other source inside the material.',
            description=f'Impressed current density J_0{scaled} on the selected domains, added to the conduction '
                        'current: J = sigma_dc E + J_0. Between shorted electrodes J_0 flows through them; in an open '
                        'slab the field grows until sigma_dc E = -J_0. Where J_0 ends inside the model charge '
                        'collects. The power it delivers is - int J_0 . E dV; joule_loss stays int sigma_dc E^2 dV. '
                        'Several features add up (a source that changes its shape in time is a sum of them). Not '
                        'inside infinite elements (a run error). Triangle and tetrahedron meshes only.',
            apply=apply_current, validate=validate_current, grids=_ELEMENT_GRIDS),
        FeatureType(
            LIGHT_INTENSITY_FEATURE, 'Light', 'source', 'domain',
            params=(Param('intensity', 'float', 1e7, label='Intensity', unit='W/m^2', min=0.0, field_dependent=True,
                          help='Intensity I >= 0 inside the material, a number or an expression of the coordinates '
                               f'(one value per element){"; scaled by the waveform" if transient else ""}. For a '
                               'standing or strongly confined wave take eps0 c n |E|^2 / 2 (the local field sets the '
                               'absorption), not the power flux. 1 W/cm^2 = 1e4 W/m^2.',
                          tip='Power of the light per area inside the material. It may depend on the position, for '
                              'example a beam profile.'),) + waveforms,
            summary='Illuminates the selected domains. Crystals with a photovoltaic coefficient then drive a current, '
                    'and a photoconductivity makes them conduct better.',
            description=f'Light of intensity I = intensity{scaled} on the selected domains: the bulk photovoltaic '
                        'current b I (material photovoltaic_x / _y / _z) joins J, the photoconductivity s I (material '
                        'photoconductivity) joins sigma_dc. An open slab charges up as E(t) = -(b I / (sigma_dc + s '
                        'I)) (1 - exp(-t (sigma_dc + s I) / (eps0 eps_dc))): seconds to hours in lithium niobate; '
                        'electric_currents gives the steady end. Intensities of several features and of '
                        f'{MODE_LIGHT_COUPLING} add up (no interference between them). No wave is solved and no light '
                        'is absorbed. Triangle and tetrahedron meshes only.',
            apply=apply_light, validate=checked, grids=_ELEMENT_GRIDS))


# ---- validation ----
def source_text_issues(vctx, text, name, path) -> list:
    """Issues at `path` of a SPICE source text (the waveform of `name`): an error when it does not parse, an
    undersampled PWM refused unless overridden (core.circuit_sources)."""
    issues = []
    try:
        parse_source(text.split(), f"waveform of '{name}'",
                     ModelCheck(model_check_level(vctx.spec),
                                lambda message: issues.append(Issue('warning', path, message))))
    except ValueError as exc:
        return [Issue('error', path, str(exc))]
    return issues


def _light_couplings(spec, physics_spec) -> list:
    return [coupling for coupling in spec.couplings if coupling.enabled and coupling.type == MODE_LIGHT_COUPLING
            and coupling.target == physics_spec.name]


def mode_light_waveforms(spec, physics_spec) -> list:
    """[(coupling name, waveform text)] of the coupled lights that have one."""
    texts = ((coupling.name, str((coupling.params or {}).get('waveform') or '').strip())
             for coupling in _light_couplings(spec, physics_spec))
    return [(name, text) for name, text in texts if text]


def _features_of(physics_spec, feature_type) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == feature_type]


def _non_zero(properties, names, parameters) -> list:
    return [name for name in names if evaluates_to(properties.get(name), parameters, lambda number: number != 0.0)]


def photoconducts(properties, parameters) -> bool:
    """Whether the merged material properties may conduct in the light alone."""
    return bool(_non_zero(properties, (PHOTOCONDUCTIVITY_ARRAY,), parameters))


def photovoltaic_issues(vctx, physics_spec, trapped=()) -> list:
    """Warnings on the light's material values: on a tensor mesh, without light, out of the plane of a 2D model only,
    normal to a mirror plane; a photovoltaic coefficient without a photoconductivity and the reverse; light while no
    material sets either. trapped: names of the materials with charge traps, where a photoconductivity alone moves
    charge."""
    path = ('physics', physics_spec.name)
    lights = ([feature.name for feature in _features_of(physics_spec, LIGHT_INTENSITY_FEATURE)]
              + [coupling.name for coupling in _light_couplings(vctx.spec, physics_spec)])
    issues, found, unknown = [], False, False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material
            unknown = True
            continue
        if not material.selection:
            continue
        vector = _non_zero(properties, PHOTOVOLTAIC_ARRAYS, vctx.parameters)
        conductivity = _non_zero(properties, (PHOTOCONDUCTIVITY_ARRAY,), vctx.parameters)
        if not vector and not conductivity:
            continue
        found = True
        names = ', '.join(vector + conductivity)
        if mesh_kind_of(vctx, physics_spec) == TENSOR_MESH:
            issues.append(Issue('warning', path, f"material '{material.name}' sets {names}, which rectangular cells do "
                                                 'not read (light drives no current there): use a triangle or '
                                                 'tetrahedron mesh'))
            continue
        if not lights:
            issues.append(Issue('warning', path, f"material '{material.name}' sets {names}, but no light reaches "
                                                 f"'{physics_spec.name}': add a {LIGHT_INTENSITY_FEATURE} feature or "
                                                 f'an {MODE_LIGHT_COUPLING} coupling (the values have no effect)'))
            continue
        if not vctx.spec.is_3d and vector == [PHOTOVOLTAIC_ARRAYS[2]]:
            issues.append(Issue('warning', path, f"material '{material.name}' sets only {vector[0]}: a current out of "
                                                 'the plane has no effect in a 2D model (give the in-plane components, '
                                                 'the polar axis in the model axes)'))
        elif material.name in trapped:
            pass
        elif not vector and not any(properties.get(name) is not None for name in PHOTOVOLTAIC_ARRAYS):
            issues.append(Issue('warning', path, f"material '{material.name}' sets photoconductivity but no "
                                                 'photovoltaic_x / _y / _z: the light drives no current there and '
                                                 'charges nothing up; photovoltaic_x = 0 says that this is meant'))
        elif vector and properties.get(PHOTOCONDUCTIVITY_ARRAY) is None:
            issues.append(Issue('warning', path, f"material '{material.name}' sets {', '.join(vector)} but no "
                                                 'photoconductivity: only sigma_dc limits the field, which then grows '
                                                 'in proportion to the intensity without saturating; photoconductivity '
                                                 '= 0 says that this is meant'))
        normal = sorted(face for face in mirror_faces(vctx.spec) if f'photovoltaic_{face[0]}' in vector)
        if normal:
            issues.append(Issue('warning', path, f"material '{material.name}' has a photovoltaic coefficient normal to "
                                                 f"the mirror plane {', '.join(normal)}: the image half then has the "
                                                 'reversed polar axis (two domains back to back), not one crystal; '
                                                 'model the whole crystal unless that is meant'))
    if lights and not found and not unknown:
        issues.append(Issue('warning', path, f"{', '.join(lights)}: no material sets photovoltaic_x / _y / _z or "
                                             'photoconductivity, so the light has no effect'))
    return issues


# ---- estimates ----
def drive_counts(context) -> tuple:
    """(impressed_current features, lights, whether a light adds a conductivity) of the context's physics; lights count
    when a material sets a coefficient they act on."""
    spec, physics_spec = context.spec, context.physics_spec
    currents = len(_features_of(physics_spec, IMPRESSED_CURRENT_FEATURE))
    lights = len(_features_of(physics_spec, LIGHT_INTENSITY_FEATURE)) + len(_light_couplings(spec, physics_spec))
    values = [properties for _, properties, _ in spec_merged_materials(spec) if properties is not None]
    if not any(properties.get(name) is not None for properties in values for name in LIGHT_ARRAYS):
        lights = 0
    conducting = lights and any(properties.get(PHOTOCONDUCTIVITY_ARRAY) is not None for properties in values)
    return currents, lights, bool(conducting)


def transferred_photoconductivity(context) -> bool:
    """Whether a coupled light changes the conductivity (each new intensity re-assembles the operator)."""
    return bool(_light_couplings(context.spec, context.physics_spec)) and drive_counts(context)[2]


def drive_memory_items(context, mesh, order, n_dofs=0, entries=0) -> tuple:
    """((label, host bytes), ...) of photovoltaic.ImpressedCurrents: the prescribed current or the intensity and s I of
    a drive, its J_i, the sums of the last solve, the load's temporaries; with n_dofs (the transient solver) the load
    kept per drive and, with a photoconductivity of `entries` stored stiffness entries, the lights' operators and the
    lit hosts (full and reduced each) with their conductivity."""
    currents, lights, conducting = drive_counts(context)
    if not currents and not lights:
        return ()
    axes = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    elements = float(mesh.n_elements)
    drives = currents + lights
    items = (('impressed currents and light (prescribed values, currents, s I; host float64 per element)',
              FLOAT64_BYTES * (elements * ((currents + drives + 2) * axes + 2 * lights + axes + 1)
                               + (drives + 2) * float(n_dofs))),)
    items += gradient_load_estimates(mesh, order, 'impressed current load temporaries (host float64)')[0]
    if conducting and n_dofs:
        items += (('photoconductivity operators (one per light and per kept light level; full and reduced, float64 '
                   'CSR)', 2 * (lights + LIT_HOSTS) * FLOAT64_CSR_ENTRY_BYTES * float(entries)
                   + 2 * LIT_HOSTS * axes * FLOAT64_BYTES * elements),)
    return items


def drive_step_ops(context, mesh, unknowns) -> tuple:
    """Time ops of the drives of one transient sub-step: levels, scaled sums of the kept currents and loads."""
    currents, lights, _ = drive_counts(context)
    axes = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    return (te.HostStream(3 * (currents + lights) * FLOAT64_BYTES * (unknowns + axes * float(mesh.n_elements))),
            numpy_calls(10 + 6 * (currents + lights)))


def light_changes_every_step(context, waveforms) -> bool:
    """Whether a photoconductivity follows a light that changes continuously (waveforms: the lights' SourceSpecs or
    None): a new operator per step."""
    return drive_counts(context)[2] and any(source is not None and source.sin is not None for source in waveforms)
