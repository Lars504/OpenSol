"""Materials that leave a property unset which a physics reads (schema.UnsetValue): one Issue per physics and property,
naming the materials, what the run computes with instead and how to set it or to say that it is meant; a material that
an earlier physics of the model named for the same gap is left out (CPU, GUI-thread safe)."""
from .definition_helpers import merged_materials
from .geometry import expand_entities
from .schema import Issue, array_owner, coupling_writes

MAX_NAMES = 6   # materials named in a message; more are counted


def unset_value_issues(vctx, physics_spec, physics_type, settings_values, painted, reported=None) -> list:
    """The Issues of the UnsetValues of a physics type. painted: the names of the materials that paint cells of the
    model (a hidden or unassigned one is reported at the material). reported: {gap of a material: level} of the
    physics checked before in the same model, extended here; a gap told at the same level or a higher one is not told
    again."""
    issues = []
    reported = {} if reported is None else reported
    written = _overwritten_slots(vctx, physics_spec)
    solved = vctx.spec.study.solves(physics_spec.name)
    for entry in physics_type.unset_values:
        if entry.solved_only and not solved:
            continue
        level = 'warning' if entry.level is None else entry.level(vctx, physics_spec, settings_values)
        if not level or written.intersection(entry.slots):
            continue
        arrays = entry.arrays + (entry.arrays_3d if vctx.spec.is_3d else ())
        covered = _covered_entities(vctx, physics_spec, entry.covered_by)
        params = [param for param in physics_type.material_properties if set(param.expands_to) & set(arrays)]
        gaps, held = [], []   # (MaterialSpec, missing arrays; () = all of them); (MaterialSpec, properties, poles) set
        for material, properties, poles in merged_materials(vctx):
            if properties is None or material.name not in painted or _is_covered(vctx, material, covered):
                continue   # properties None: reported at the material
            if any(properties.get(name) is not None for name in entry.instead):
                continue
            missing = [array for array in arrays
                       if array_owner(array, physics_type.material_properties, properties) is None
                       and not (entry.supplied is not None and entry.supplied(poles, array))]
            if not missing:
                held.append((material, properties, poles))
            elif entry.concerns is None or entry.concerns(vctx, material, properties, poles):
                gap = () if len(missing) == len(arrays) else tuple(missing)
                if _is_news(reported, (entry.what, arrays, material.name, gap), level):
                    gaps.append((material, gap))
        if gaps:
            issues.append(Issue(level, ('physics', physics_spec.name),
                                f'no {entry.what} set for {_names_text(gaps)}: {entry.assumed}. {entry.remedy}'
                                f'{_library_hint(gaps, params)}'))
        text = entry.misused(vctx, physics_spec, physics_type, settings_values, held) if entry.misused and held else ''
        if text and _is_news(reported, (entry.what, text), 'warning'):
            issues.append(Issue('warning', ('physics', physics_spec.name), text))
    return issues


def _is_news(reported, key, level) -> bool:
    """Whether nothing at this level or above was told under `key` yet; notes it."""
    if reported.get(key) in (level, 'warning'):
        return False
    reported[key] = level
    return True


def _overwritten_slots(vctx, physics_spec) -> set:
    """Source slots of the physics that an enabled coupling overwrites (a contributor needs the material's value)."""
    return {slot for coupling in vctx.spec.couplings if coupling.enabled and coupling.target == physics_spec.name
            for slot, contribution in coupling_writes(vctx, coupling).items() if contribution == ''}


def _covered_entities(vctx, physics_spec, feature_types) -> set:
    """Entities ('all' included) under the enabled features of these types."""
    covered = set()
    for feature in physics_spec.features:
        if feature.enabled and feature.type in feature_types:
            covered.update(_entities(vctx, feature.selection))
    return covered


def _is_covered(vctx, material, covered) -> bool:
    """True when every entity the material selects lies in `covered`."""
    return bool(covered) and ('all' in covered or set(_entities(vctx, material.selection)) <= covered)


def _entities(vctx, selection) -> list:
    """Expanded entity names of a selection, [] when it does not resolve (reported there)."""
    try:
        return expand_entities(vctx.spec, selection)
    except (ValueError, KeyError, TypeError):
        return []


def _names_text(gaps) -> str:
    """Material names with the arrays only partly missing, the rest counted: "'core' (eps_yy), 'clad'"."""
    shown = [repr(material.name) + (f" ({', '.join(missing)})" if missing else '')
             for material, missing in gaps[:MAX_NAMES]]
    more = len(gaps) - len(shown)
    return ', '.join(shown) + (f' and {more} more' if more else '')


def _library_hint(gaps, params) -> str:
    """Text (with a leading blank) naming the variants in the materials' library families that hold a missing value, a
    property of `params` (the Params writing its arrays), an absorption with the wavelength it holds at; '' without
    one."""
    from ..materials import REGISTRY, variants_with   # lazy: open_sol.materials imports physics.em

    found = dict.fromkeys(
        f"'{entry}'" + (f' (at {REGISTRY[entry].absorption_wavelength * 1e6:.4g} um)'
                        if param.name == 'sigma_e' else '')
        for material, missing in gaps if material.library for param in params
        if not missing or set(param.expands_to) & set(missing)
        for entry in variants_with(material.library, param.name))
    if not found:
        return ''
    return f" The library has it for {', '.join(found)}."
