"""The safety_factor feature of the solids (solid_mechanics, solid_mechanics_3d, nonlinear_solid, nonlinear_solid_3d):
its params, where a strength comes from (typed in, or the library entry's StrengthData), validation, the build of its
safety.SafetyCheck, and the validation of the derived stress fields (stress_measures) a model asks for."""
import numpy as np

from ...model.definition_helpers import merged_materials, plain_number, spec_merged_materials
from ...model.geometry import expand_entities
from ...model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, feature_path
from .definition_common import background_context, solid_study
from .safety import (SAFETY_COLUMNS, SAFETY_FIELDS, SHOWN_SAFETY_LIMIT, SafetyCheck, SafetyEntry, safety_result)
from .stress_measures import CRITERIA

SAFETY_FEATURE = 'safety_factor'
SAFETY_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY)   # a mode shape or a complex amplitude has no strength ratio
TYPED, LIBRARY = 'value', 'material'
# criterion -> StrengthData fields it takes from the library: (tensile or yield, compressive)
_LIBRARY_STRENGTHS = {'von_mises': ('yield_strength', None), 'tresca': ('yield_strength', None),
                      'max_principal': ('tensile_strength', None),
                      'mohr_coulomb': ('tensile_strength', 'compressive_strength')}
_STIFFNESS_NAMES = ('youngs_modulus', 'c11', 'shear_modulus')   # any of them set: the material may carry stress

_CRITERION = Param(
    'criterion', 'choice', 'von_mises', label='Criterion', choices=CRITERIA,
    choice_labels=(('von_mises', 'von Mises (ductile)'), ('tresca', 'Tresca, maximum shear (ductile)'),
                   ('max_principal', 'Maximum principal stress (brittle)'),
                   ('mohr_coulomb', 'Mohr-Coulomb (brittle)')),
    help='Equivalent stress f compared with the strength S: von_mises sqrt(3 J2); tresca s1 - s3; max_principal '
         'max(s1, 0) (tension only: crushing is not seen); mohr_coulomb max(s1, 0) + (St / Sc) max(-s3, 0); '
         's1 >= s2 >= s3 principal stresses, tension > 0.',
    tip='Which stress decides about failure. Metals and solders yield: von Mises or Tresca. Silicon, glass and ceramic '
        'films crack: maximum principal stress, or Mohr-Coulomb when compression matters too.')
_SOURCE = Param(
    'strength', 'choice', TYPED, label='Strength', choices=(TYPED, LIBRARY),
    choice_labels=((TYPED, 'Typed in'), (LIBRARY, 'From the material library')),
    help="value: limit_stress (and compressive_strength) for every selected material. material: per material the "
         "library entry's own strength (MaterialSpec.library; von_mises / tresca its yield strength, max_principal its "
         'tensile strength, mohr_coulomb tensile and compressive); an error for a material without that value.',
    tip='Type the strength in, or take the one stored with each library material. Library strengths hold for one '
        'process and specimen and scatter widely: read the note the check gives.')
_LIMIT = Param(
    'limit_stress', 'float', 100e6, label='Yield or tensile strength', unit='Pa', min=0.0, min_exclusive=True,
    visible_if=(('strength', (TYPED,)),),
    help='Strength S [Pa]: the uniaxial yield strength (von_mises, tresca) or the tensile strength (max_principal, '
         'mohr_coulomb).',
    tip='Uniaxial stress the material may carry: where it yields (ductile) or cracks (brittle).')
_COMPRESSIVE = Param(
    'compressive_strength', 'float', 300e6, label='Compressive strength', unit='Pa', min=0.0, min_exclusive=True,
    visible_if=(('strength', (TYPED,)), ('criterion', ('mohr_coulomb',))),
    help='Compressive strength Sc > 0 [Pa] of the mohr_coulomb criterion.',
    tip='Stress at which the material is crushed in compression, as a positive number; brittle materials take several '
        'times their tensile strength.')


# ---- strengths ----
def _carries_stress(properties, parameters) -> bool:
    """True when merged material properties make a solid (a stiffness that is not the plain number 0)."""
    return any(properties.get(name) is not None and plain_number(properties[name], parameters) != 0.0
               for name in _STIFFNESS_NAMES)


def _library_strength(material, criterion):
    """((tensile, compressive or None) [Pa], StrengthData) of a spec material's library entry; ValueError without."""
    from ...materials import REGISTRY   # materials imports physics.em
    entry = REGISTRY.get(material.library or '')
    data = None if entry is None else entry.strength
    fields = _LIBRARY_STRENGTHS[criterion]
    needed = [name for name in fields if name is not None]
    missing = needed if data is None else [name for name in needed if getattr(data, name) is None]
    if missing:
        have = sorted(name for name, other in REGISTRY.items() if other.strength is not None
                      and all(getattr(other.strength, field) is not None for field in needed))
        source = f"library entry '{material.library}'" if material.library else 'no library entry'
        raise ValueError(f"material '{material.name}' ({source}) has no {' / '.join(missing)} for the criterion "
                         f"{criterion}: type the strength in (strength 'value'), one safety factor per material, or "
                         f"use another criterion (library entries with it: {', '.join(have) or 'none'})")
    return tuple(None if name is None else getattr(data, name) for name in fields), data


def _strengths(values, material):
    """(tensile or yield, compressive or None) [Pa] of a material under the resolved feature values."""
    if values['strength'] == LIBRARY:
        return _library_strength(material, values['criterion'])[0]
    compressive = float(values['compressive_strength']) if values['criterion'] == 'mohr_coulomb' else None
    return float(values['limit_stress']), compressive


def _selected_solids(vctx, entities) -> list:
    """Spec materials that carry stress and may own a cell of a domain selection: of each selected object the last
    material selecting it, else the last background one; 'all': every one."""
    spec = vctx.spec
    solids = {material.name for material, properties, _ in merged_materials(vctx)
              if properties is not None and _carries_stress(properties, vctx.parameters)}
    objects = expand_entities(spec, entities)
    if 'all' in objects:
        return [material for material in spec.materials if material.name in solids and material.selection]
    owners, background = {}, None
    for material in spec.materials:
        selected = expand_entities(spec, material.selection)
        owners.update((name, material) for name in selected)
        background = material if 'all' in selected else background
    found = [owners.get(name, background) for name in objects]
    return [material for material in spec.materials
            if material.name in solids and any(material is other for other in found)]


# ---- feature ----
def _apply(ctx, solver, feature_spec, values, selection):
    study = solid_study(ctx.spec, solver_name(ctx, feature_spec))
    if study not in SAFETY_STUDIES:
        raise ValueError(f"safety factor '{feature_spec.name}': {_study_refusal(study)}")
    # lazy: definitions never load the backend at import
    from ...core.backend import to_host
    from ...core.constants import TENSOR_MESH
    selected = ctx.domain_mask(selection.entities)
    merged = {material.name: properties for material, properties, _ in spec_merged_materials(ctx.spec)}
    library = {material.name: material for material in ctx.spec.materials}
    entries, members = [], ctx.xp.zeros(selected.shape, dtype=np.int16)
    for region in ctx.material_regions:
        if not _carries_stress(merged.get(region.name) or {}, ctx.parameters):
            continue
        mask = (ctx.region_mask(region) if region.mask is None else region.mask) & selected   # regions never overlap
        if not bool(mask.any()):
            continue
        entries.append(SafetyEntry(region.name, *_strengths(values, library[region.name])))
        members[mask] = len(entries)
    if not entries:
        raise ValueError(f"safety factor '{feature_spec.name}': no solid material lies in the selection")
    members = members[solver.window] if ctx.domain.grid_kind == TENSOR_MESH else to_host(members)
    check = SafetyCheck(feature_spec.name, values['criterion'], entries, members)
    solver.safety_checks = (*getattr(solver, 'safety_checks', ()), check)
    return check


def solver_name(ctx, feature_spec) -> str:
    """Name of the physics that owns a feature spec."""
    return next(physics.name for physics in ctx.spec.physics
                if any(feature is feature_spec for feature in physics.features))


def _result(session, solver, check, feature_spec, options):
    return safety_result(solver, check)


def _study_refusal(study) -> str:
    return (f'not available in a {study} study: a mode shape has an arbitrary amplitude and a frequency response a '
            'complex one, so neither has a stress to compare with a strength (use a stationary or time_dependent one)')


def _validate(vctx, physics_spec, feature_spec, values):
    vctx, path = background_context(vctx, physics_spec), feature_path(physics_spec, feature_spec)
    if vctx.study_type not in SAFETY_STUDIES:
        return [Issue('error', path, f'safety_factor is {_study_refusal(vctx.study_type)}')]
    solids = _selected_solids(vctx, feature_spec.selection)
    if not solids:
        return [Issue('error', path, 'safety_factor: no selected object has a material with a stiffness '
                                     '(youngs_modulus or c_ij)')]
    issues = []
    if values.get('strength') == LIBRARY:
        for material in solids:
            try:
                strengths, data = _library_strength(material, values['criterion'])
            except ValueError as exc:
                issues.append(Issue('error', path, f'safety_factor: {exc}'))
                continue
            numbers = ' / '.join(f'{value / 1e6:.4g} MPa' for value in strengths if value is not None)
            issues.append(Issue('info', path, f"strength of '{material.name}' from the library entry "
                                              f"'{material.library}': {numbers} at {data.temperature:.4g} K; "
                                              f'{data.condition}. Uncertainty: {data.uncertainty}. Source: '
                                              f'{data.reference}'))
    elif len(solids) > 1:
        issues.append(Issue('warning', path, f"safety_factor: one typed-in strength is used for "
                                             f"{len(solids)} materials ({', '.join(solid.name for solid in solids)}): "
                                             "give each material its own safety factor, or strength 'material'"))
    if values.get('criterion') in ('max_principal', 'mohr_coulomb') and values.get('strength') == TYPED:
        issues.append(Issue('info', path, 'brittle criterion: limit_stress is read as the tensile strength, a '
                                          'statistical quantity that depends on the flaws and the stressed size'))
    return issues


def safety_factor_feature(grids) -> FeatureType:
    """The safety_factor FeatureType on `grids` (the meshes of the type)."""
    columns = ', '.join(SAFETY_COLUMNS)
    return FeatureType(
        SAFETY_FEATURE, 'Safety factor', 'monitor', 'domain', result_kind='table', grids=tuple(grids),
        params=(_CRITERION, _SOURCE, _LIMIT, _COMPRESSIVE),
        summary='Compares the stress with the strength of the selected materials and shows where and how close to '
                'failure they are.',
        description=('Strength check of the last stationary or time step of the selected domains: utilisation f / S '
                     'and safety factor S / f of the criterion, evaluated with the stress and strength of each element '
                     '(tensor mesh: cell centres; triangles / tetrahedra: the element values at its P1 / P2 nodes, not '
                     'averaged over neighbours; nonlinear solids: integration points). Result '
                     f"'table', one row per material, smallest safety factor first: {columns} (z in 3D; the position "
                     'is that of the largest utilisation), extras safety_factor, utilisation, position, material, '
                     f'criterion. Adds the display fields {" and ".join(SAFETY_FIELDS)} (0 / {SHOWN_SAFETY_LIMIT:g} '
                     f'outside the selection; safety_factor is shown up to {SHOWN_SAFETY_LIMIT:g}), stored in '
                     'snapshots only when stored_fields names them. Re-entrant corners and clamped edges are singular '
                     'in linear elasticity: the largest value there grows with refinement, so exclude them or judge '
                     'away from them. Not in modal or frequency-domain studies.'),
        apply=_apply, result=_result, validate=_validate)


# ---- derived stress fields ----
def derived_field_issues(vctx, physics_spec, measures, shear_reason='') -> list:
    """Errors for a stored field or probe of this physics that its solution cannot give: a stress measure (`measures`)
    when the solid has out-of-plane shears (shear_reason names it), a safety field without a safety_factor feature."""
    stored = set(vctx.spec.study.stored_fields or [])
    issues, path = [], ('physics', physics_spec.name)
    checks = any(feature.enabled and feature.type == SAFETY_FEATURE for feature in physics_spec.features)
    issues += [Issue('error', path, f"stored field '{physics_spec.name}.{name}' needs an enabled safety_factor feature")
               for name in SAFETY_FIELDS if f'{physics_spec.name}.{name}' in stored and not checks]
    if not shear_reason:
        return issues
    reason = f'is not available with {shear_reason}: the stress outputs do not hold its out-of-plane shears'
    issues += [Issue('error', path, f"stored field '{physics_spec.name}.{name}' {reason}")
               for name in measures if f'{physics_spec.name}.{name}' in stored]
    issues += [Issue('error', feature_path(physics_spec, feature), f"probe component {feature.params['component']} "
                                                                   f'{reason}')
               for feature in physics_spec.features
               if feature.enabled and feature.params.get('component') in measures]
    if checks:
        issues.append(Issue('error', path, f'safety_factor {reason}'))
    return issues
