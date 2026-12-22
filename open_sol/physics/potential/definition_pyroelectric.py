"""Model-layer pieces of the pyroelectric polarisation P = p dT (pyroelectric.py) shared by the definitions of
electrostatics and electric_currents_transient: the slot texts, the temperature_change features, the material
validation, the memory and time items. Imports no definition module and no cupy."""
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES
from ...core.mirror import mirror_faces
from ...fem.diffusion import gradient_load_estimates
from ...model.definition_helpers import evaluates_to, merged_materials, mesh_kind_of, spec_merged_materials
from ...model.schema import FeatureType, Issue, Param
from .pyroelectric import PYROELECTRIC_ARRAYS, PYROELECTRIC_COUPLING, TEMPERATURE_CHANGE_FEATURE, TEMPERATURE_RISE_SLOT

_ELEMENT_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
PYROELECTRIC_SLOT_DOC = {TEMPERATURE_RISE_SLOT: (
    'K', 'Temperature change dT = T - T_ref, one value per element (triangles / tetrahedra only); with the material '
         'pyroelectric_x / _y / _z it adds the polarisation P = p dT to D. Written by ' + PYROELECTRIC_COUPLING
         + '; added to the temperature_change features; each transfer replaces it.')}
PYROELECTRIC_TRANSIENT_SLOT_DOC = {TEMPERATURE_RISE_SLOT: (
    'K', 'Temperature change dT = T - T_ref, one value per element (kept on the host); with the material '
         'pyroelectric_x / _y / _z it gives the polarisation P = p dT, whose change drives the pyroelectric current. '
         'The first transfer is the initial state; P then runs linearly to each new value over the next interval '
         'between transfers. Written by ' + PYROELECTRIC_COUPLING + '; added to the temperature_change features.')}
_DELTA_T = Param(
    'delta_T', 'float', 1.0, label='Temperature change', unit='K', field_dependent=True,
    help='dT = T - T_ref of the selected domains; an expression of the coordinates is taken per element. Several '
         'features and a coupled heat physics add up.',
    tip='How much warmer (positive) or colder (negative) the selected domains are than at the reference temperature, '
        'at which the material carries no extra charge.')


def pyroelectric_feature(waveform_param=None, apply=None, validate=None):
    """The temperature_change FeatureType: electrostatics (no arguments) or electric_currents_transient (its waveform
    Param with the feature callbacks)."""
    transient = waveform_param is not None
    text = ('P = p dT(t) with dT(t) = delta_T x waveform(t) on the selected domains: a shorted plate carries the '
            'current p A d(dT)/dt. Only changes drive currents: at the start P is compensated by surface charge, so a '
            'constant dT (no waveform) does nothing.' if transient else
            'P = p dT on the selected domains, added to D = eps0 eps_dc E + P: bound charge -div P and p dT . n on the '
            'surfaces. The charge is that of a change from T_ref with no charge leaking away since: in an open plate '
            'of thickness d the face p points to is at V = p dT d / (eps0 eps_dc) against the other, a shorted one '
            'takes the electrode charge p dT per area.')
    return FeatureType(
        TEMPERATURE_CHANGE_FEATURE, 'Temperature change', 'domain_condition', 'domain',
        params=(_DELTA_T,) + ((waveform_param,) if transient else ()),
        summary='Heats or cools the selected domains by a given amount, which charges pyroelectric materials (those '
                'with a pyroelectric coefficient).',
        description='Prescribed temperature change of the pyroelectric effect (material pyroelectric_x / _y / _z). '
                    + text + ' No heat is solved; a heat physics sets dT through ' + PYROELECTRIC_COUPLING + '. '
                    'Triangle and tetrahedron meshes only; not inside infinite elements (a run error).',
        apply=apply if transient else _apply_temperature_change, validate=validate, grids=_ELEMENT_GRIDS)


def _apply_temperature_change(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_temperature_change(mask, ctx.eval_field(values['delta_T'], mask=mask))
    return None


def _nonzero(properties, parameters) -> list:
    return [name for name in PYROELECTRIC_ARRAYS
            if evaluates_to(properties.get(name), parameters, lambda number: number != 0.0)]


def _temperature_sources(spec, physics_spec) -> list:
    """Names of the enabled temperature_change features and pyroelectric couplings of a physics."""
    return ([feature.name for feature in physics_spec.features
             if feature.enabled and feature.type == TEMPERATURE_CHANGE_FEATURE]
            + [coupling.name for coupling in spec.couplings if coupling.enabled
               and coupling.type == PYROELECTRIC_COUPLING and coupling.target == physics_spec.name])


def pyroelectric_issues(vctx, physics_spec) -> list:
    """Warnings: a non-zero pyroelectric coefficient on a tensor mesh, without a temperature source or (2D) only out of
    the plane (no effect); one normal to a mirror plane (the image crystal has the reversed polar axis); a temperature
    source while no material sets a coefficient."""
    path = ('physics', physics_spec.name)
    sources = _temperature_sources(vctx.spec, physics_spec)
    issues, found, unknown = [], False, False
    for material, properties, _ in merged_materials(vctx):
        if properties is None:
            unknown = True
            continue
        if not material.selection:
            continue
        names = _nonzero(properties, vctx.parameters)
        if not names:
            continue
        found = True
        if mesh_kind_of(vctx, physics_spec) == TENSOR_MESH:
            issues.append(Issue('warning', path, f"material '{material.name}' sets {', '.join(names)}, which "
                                'rectangular cells do not read (no pyroelectric polarisation there): use a triangle '
                                'or tetrahedron mesh'))
        elif not vctx.spec.is_3d and names == [PYROELECTRIC_ARRAYS[2]]:
            issues.append(Issue('warning', path, f"material '{material.name}' sets only {names[0]}: a polarisation out "
                                'of the plane has no effect in a 2D model (give the in-plane components, the polar '
                                'axis in the model axes)'))
        elif not sources:
            issues.append(Issue('warning', path, f"material '{material.name}' sets {', '.join(names)}, but "
                                f"'{physics_spec.name}' has no temperature change: add a {TEMPERATURE_CHANGE_FEATURE} "
                                f'feature or a {PYROELECTRIC_COUPLING} coupling from a heat physics (the coefficient '
                                'has no effect)'))
        else:
            normal = sorted(face for face in mirror_faces(vctx.spec) if f'pyroelectric_{face[0]}' in names)
            if normal:
                issues.append(Issue('warning', path, f"material '{material.name}' has a pyroelectric coefficient "
                                    f"normal to the mirror plane {', '.join(normal)}: the image half then has the "
                                    'reversed polar axis (two domains back to back), not one crystal; model the whole '
                                    'crystal unless that is meant'))
    if sources and not found and not unknown:
        issues.append(Issue('warning', path, f"{', '.join(sources)}: no material sets pyroelectric_x / _y / _z, so the "
                                             'temperature change has no effect'))
    return issues


def pyroelectric_source_count(context) -> tuple:
    """(temperature_change features, coupled 0 / 1) of the context's physics when a material sets a coefficient, else
    (0, 0) (estimates)."""
    spec, physics_spec = context.spec, context.physics_spec
    if not any(properties is not None and any(properties.get(name) is not None for name in PYROELECTRIC_ARRAYS)
               for _, properties, _ in spec_merged_materials(spec)):
        return 0, 0
    features = sum(feature.enabled and feature.type == TEMPERATURE_CHANGE_FEATURE for feature in physics_spec.features)
    return features, len(_temperature_sources(spec, physics_spec)) > features


def pyroelectric_static_items(mesh, order) -> tuple:
    """((label, host bytes), ...) of the static polarisation: the temperature changes, p and P per element and the
    load's temporaries per solve."""
    axes = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    return ((('pyroelectric temperature change and polarisation (host float64 per element)',
              (2 + 2 * axes) * FLOAT64_BYTES * int(mesh.n_elements)),)
            + gradient_load_estimates(mesh, order, 'pyroelectric load temporaries (host float64, per solve)')[0])


def pyroelectric_point_count(context, past) -> int:
    """Kept polarisations (load and P) of PyroelectricDrive: one per feature, two ramp ends of a coupled temperature,
    the `past` history points with the step's own and its rate; 0 without a source."""
    features, coupled = pyroelectric_source_count(context)
    return features + 2 * int(coupled) + past + 2 if features or coupled else 0
