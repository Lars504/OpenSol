"""Reused sweep builds (SweepSpec.reuse_build): the spec values a swept parameter reaches (what refuses the reuse) and
the ParameterFollower that re-sets a following feature value, physics setting or material value on the kept build
per sweep value."""
import dataclasses

from ..core.circuit_netlist import control_names
from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from .braced_text import text_names
from .expressions import COORDINATE_NAMES, ExpressionError, definition_texts, evaluate_scalar, referenced_names
from .geometry import GEOMETRY_KINDS
from .schema import (OPTIMIZATION_STUDY, PORT_SWEEP_STUDY, TIME_DEPENDENT_STUDY, Issue, known_physics, refusal_issue,
                     state_field_names)
from .solver_hooks import RerunSolver

# _value_uses: a value that would follow, but ...
_KEPT = 'kept'               # a coupling keeps the first one
_SIZES_MESH = 'sizes mesh'   # the auto mesh takes its size from it
# their run state is no rerun of a kept build
REUSE_REFUSED_STUDIES = (TIME_DEPENDENT_STUDY, OPTIMIZATION_STUDY, PORT_SWEEP_STUDY)
# Param kinds whose values are numbers / expressions (the others hold names or choices)
EXPRESSION_KINDS = frozenset({'float', 'int', 'float_list', 'points', 'table', 'expression'})
# keys of free-form spec dicts (meshes, domain, material entries) that hold names or choices, never expressions
_TEXT_KEYS = frozenset({'name', 'kind', 'mode', 'mesher', 'object', 'entity', 'face', 'axis', 'profile', 'where',
                        'model', 'plane', 'library', 'coordinates', 'angle_wrap', 'type', 'inputs', 'selection'})


def value_names(value) -> frozenset:
    """Free names of every expression inside a spec value (lists, dicts minus their text keys); unparsable text and
    non-numeric leaves add none (validation reports them)."""
    if value is None or isinstance(value, bool):
        return frozenset()
    if isinstance(value, (list, tuple)):
        return frozenset().union(*(value_names(item) for item in value))
    if isinstance(value, dict):
        return frozenset().union(*(value_names(item) for key, item in value.items() if key not in _TEXT_KEYS))
    try:
        return referenced_names(value)
    except ExpressionError:
        return frozenset()


def _defined_by(raw) -> frozenset:
    """value_names of the right sides of a 'definitions' text."""
    try:
        return value_names([text for _, text in definition_texts(raw)])
    except ExpressionError:
        return frozenset()


def live_parameter_names(spec, *parameters) -> frozenset:
    """The swept parameters (names) and every parameter depending on one of them, directly or through others."""
    dependencies = {item.name: value_names(item.expression) for item in spec.parameters}
    live = set(parameters)
    grown = True
    while grown:
        grown = False
        for name, used in dependencies.items():
            if name not in live and not used.isdisjoint(live):
                live.add(name)
                grown = True
    return frozenset(live)


def reaches_build(spec, registry, *parameters) -> bool:
    """True when a swept parameter (or one depending on it) reaches a spec value the build reads (_value_uses) or the
    study settings; False: its values change no geometry, mesh or memory estimate (validate skips their re-check)."""
    live = live_parameter_names(spec, *parameters)
    return (not value_names(spec.study.settings).isdisjoint(live)
            or any(not names.isdisjoint(live) for _, _, names, _, _ in _value_uses(spec, registry)))


def varied_study(spec):
    """(StudySpec.sweep or, without one, StudySpec.parameter_study; its name in messages, 'sweep' | 'parameter
    study')."""
    if spec.study.sweep is not None:
        return spec.study.sweep, 'sweep'
    return spec.study.parameter_study, 'parameter study'


def reuse_issues(spec, registry) -> list:
    """Error Issues that refuse the reuse_build of a SweepSpec or ParameterStudySpec (varied_study): a refused study,
    parity sectors, mesh refinement levels and every spec value a swept parameter reaches besides following values of
    parameters only (feature values and physics settings flagged Param.follows_parameters, repaintable material
    values: _material_follows), derived values, curves, references and study settings; a material value a coupling keeps (_kept_by_coupling) through
    refusal_issue (model_check 'warning': a warning, and the sweep builds every value)."""
    varied, word = varied_study(spec)
    issues = []
    if spec.study.type in REUSE_REFUSED_STUDIES:
        issues.append(Issue('error', ('study',), f'{word} reuse_build: the {spec.study.type} study cannot rerun '
                            'a kept build (its state is the run itself); switch reuse_build off'))
    settings = spec.study.settings
    if isinstance(settings, dict) and settings.get('parity_sectors') is True:
        issues.append(Issue('error', ('study',), f'{word} reuse_build: parity sectors build one model per sector; '
                            'switch reuse_build or parity_sectors off'))
    if spec.study.adaptation is not None:
        issues.append(Issue('error', ('study',), f'{word} reuse_build: mesh refinement levels rebuild the model; '
                            'switch reuse_build off or clear adaptation'))
    parameters = varied.varied_names()
    if not {item.name for item in spec.parameters}.issuperset(parameters):
        return issues   # validation names the unknown parameter
    live = live_parameter_names(spec, *parameters)
    over = f"the {word} over {', '.join(map(repr, parameters))}"
    for path, what, names, following, _ in _value_uses(spec, registry):
        reached = sorted(names & live)
        if not reached:
            continue
        uses = ', '.join(repr(name) for name in reached)
        if following == _KEPT:
            issues.append(refusal_issue(
                spec, path, f'{what} uses {uses}, which {over} changes, but an enabled coupling '
                            'reads the material once and would keep the first value '
                            '(CouplingType.kept_material_arrays): a reused build (reuse_build) cannot follow it; '
                            'switch reuse_build off',
                f'every {word} run is built, as without reuse_build: the results are right, only the reuse is lost'))
            continue
        if following == _SIZES_MESH:
            issues.append(Issue('error', path, f'{what} uses {uses}, which {over} changes, and the auto mesh takes its '
                                'cell size from it: a reused build (reuse_build) keeps one mesh, so give that mesh '
                                'wavelength_min, the shortest wavelength of the sweep (then every value is solved on '
                                'the mesh of that one), or switch reuse_build off'))
            continue
        if following and names.isdisjoint(COORDINATE_NAMES):
            continue
        if following:
            issues.append(Issue('error', path, f'{what} uses {uses} (changed by {over}) together '
                                'with x / y / z / t: only values of parameters follow a reused build; switch '
                                'reuse_build off or make the value uniform'))
        else:
            issues.append(Issue('error', path, f'{what} uses {uses}, which {over} changes: a '
                                'reused build (reuse_build) keeps it at the first value; switch reuse_build off'))
    return issues


def reaches_only(spec, registry, live, setting_names) -> bool:
    """Whether the live parameters reach the build through physics settings of these names only (time recipes: what a
    kept build does not solve again)."""
    return all(path[0] == 'physics' and key is not None and key[1] in setting_names
               for path, _, names, _, key in _value_uses(spec, registry) if not names.isdisjoint(live))


def refused_uses(spec, registry, switch) -> tuple:
    """(any value of a feature or material, or a netlist, names the threshold switch, [(node path, text)] of the values
    that do and cannot be switched: everything else the build reads, and the study settings)."""
    used, refused = False, []
    for path, what, names, _, _ in _value_uses(spec, registry):
        if switch in names:
            if path[0] == 'feature' or path[0] == 'material' and not what.endswith(' dispersion'):
                used = True
            else:
                refused.append((path, what))
    if switch in value_names(spec.study.settings):
        refused.append((('study',), 'a study setting'))
    used = used or any(switch in control_names(text) for text in netlist_texts(spec))
    return used, refused


def netlist_texts(spec) -> list:
    """Netlists of the enabled external circuits."""
    texts = (feature.params.get('netlist') for physics in spec.physics for feature in physics.features
             if feature.enabled and isinstance(feature.params, dict))
    return [text for text in texts if isinstance(text, str)]


def reuse_suggestion(spec, registry):
    """Info text for a sweep or parameter study without reuse_build whose parameters reach following physics settings
    only (the Bloch wave vector of a band sweep) of a model on triangle / tetrahedron meshes, which a kept build takes;
    None otherwise."""
    varied, word = varied_study(spec)
    live = live_parameter_names(spec, *varied.varied_names())
    reached = [(path, what) for path, what, names, _, _ in _value_uses(spec, registry) if not names.isdisjoint(live)]
    if (not reached or any(path[0] != 'physics' for path, _ in reached) or reuse_issues(spec, registry)
            or any(mesh_spec.kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH) for mesh_spec in spec.meshes)):
        return None
    return (f"the {word} changes only {', '.join(what for _, what in reached)}: with reuse_build the model is built "
            'and its static state solved once, for the same results')


def _value_uses(spec, registry):
    """Yield (node path, text, names, following, key) of every spec value the build reads (derived values, curves and
    the study settings excluded, except the study settings with an auto mesh sized by solved wavelengths): following =
    a feature value or physics setting flagged Param.follows_parameters (a setting the auto mesh sizes by excluded:
    _auto_wavelength_mesh), or a material value _material_follows (_KEPT: but a coupling keeps it, _kept_by_coupling);
    key = (id of its raw dict, name) for a physics setting or feature value (ParameterFollower.keys), else None."""
    domain = spec.domain
    for item in dataclasses.fields(domain):
        if item.name not in _TEXT_KEYS:
            yield ('geometry',), f'domain {item.name}', value_names(getattr(domain, item.name)), False, None
    for obj in spec.geometry:
        kind = GEOMETRY_KINDS.get(obj.kind)
        for name, names in _param_uses(None if kind is None else kind.params, obj.params):
            yield ('geometry', obj.name), f'geometry object {obj.name!r} {name}', names, False, None
    state_names = state_field_names(spec, registry)
    for material in spec.materials:
        properties = material.properties if isinstance(material.properties, dict) else {}
        for name, raw in properties.items():
            names = value_names(raw)
            following = _material_follows(spec, registry, material, name, names, state_names)
            if following and names and names.isdisjoint(COORDINATE_NAMES) and _kept_by_coupling(
                    spec, registry, material, name):
                following = _KEPT
            yield ('material', material.name), f'material {material.name!r} {name}', names, following, None
        yield ('material', material.name), f'material {material.name!r} dispersion', value_names(
            material.dispersion), False, None
    for mesh_spec in spec.meshes:
        for key, raw in dataclasses.asdict(mesh_spec).items():
            if key not in _TEXT_KEYS:
                yield ('mesh', mesh_spec.name), f'mesh {mesh_spec.name!r} {key}', value_names(raw), False, None
    auto_sized = []   # physics whose auto mesh their solved wavelengths size (frequency_domain: the study's list)
    for physics_spec, physics_type in known_physics(spec, registry):
        sizes_mesh = _auto_wavelength_mesh(spec, physics_spec, physics_type)
        if sizes_mesh:
            auto_sized.append(physics_spec.name)

        # an auto mesh sized by the physics: no setting follows, a wavelength is refused by name
        sized = {'wavelength': _SIZES_MESH} if sizes_mesh else {}
        following = {param.name: sized.get(param.name, not sizes_mesh) for param in physics_type.settings
                     if param.follows_parameters}
        for name, names in _param_uses(physics_type.settings, physics_spec.settings):
            yield ('physics', physics_spec.name), f'physics {physics_spec.name!r} setting {name}', names, \
                following.get(name, False), (id(physics_spec.settings), name)
        for feature_spec in physics_spec.features:
            if not feature_spec.enabled:
                continue
            try:
                params = physics_type.feature_type(feature_spec.type).params
            except KeyError:
                continue
            following = {param.name: sized.get(param.name, True) for param in params if param.follows_parameters}
            path = ('feature', physics_spec.name, feature_spec.name)
            for name, names in _param_uses(params, feature_spec.params):
                yield path, f'feature {physics_spec.name}/{feature_spec.name} {name}', names, \
                    following.get(name, False), (id(feature_spec.params), name)
    for coupling_spec in spec.couplings:
        if not coupling_spec.enabled:
            continue
        try:
            params = registry.coupling_type(coupling_spec.type).params
        except KeyError:
            continue
        for name, names in _param_uses(params, coupling_spec.params):
            yield ('coupling', coupling_spec.name), f'coupling {coupling_spec.name!r} {name}', names, False, None
    for node in spec.solvers:
        try:
            params = registry.solver_type(node.type).params
        except KeyError:
            params = None
        for name, names in _param_uses(params, node.settings):
            yield ('solver', node.name), f'solver {node.name!r} {name}', names, False, None
    if auto_sized:   # the shortest_wavelength hooks read the study settings (frequency_domain wavelengths)
        yield (('study',), f"study settings (they may set the wavelengths that size the auto mesh of "
                           f"{', '.join(repr(name) for name in auto_sized)})", value_names(spec.study.settings), False,
               None)
    yield ('study',), 'stored cut', value_names(spec.study.stored_cuts), False, None


def _kept_by_coupling(spec, registry, material, name) -> bool:
    """True when an enabled coupling that acts on the material reads an array of its property `name` once and keeps it
    (CouplingType.kept_material_arrays; kept_arrays_property unset or 0 in the material: it is left alone): a repaint
    reaches the solvers, not the kept values (the Curie law would scale the first value's reference)."""
    kept, properties = set(), None
    for coupling_spec in spec.couplings:
        if not coupling_spec.enabled:
            continue
        try:
            coupling_type = registry.coupling_type(coupling_spec.type)
        except KeyError:   # reported by validate
            continue
        if coupling_type.kept_arrays_property:
            if properties is None:
                from ..materials import effective_material_data   # lazy: materials imports physics.em
                try:
                    properties, _ = effective_material_data(material.library, material.properties,
                                                            material.dispersion)
                except (TypeError, ValueError):   # reported by validate at the material
                    return False
            if properties.get(coupling_type.kept_arrays_property) in (None, 0):
                continue
        kept.update(coupling_type.kept_material_arrays)
    return bool(kept) and any(param.name == name and not kept.isdisjoint(param.expands_to)
                              for _, physics_type in known_physics(spec, registry)
                              for param in physics_type.material_properties)


def _material_follows(spec, registry, material, name, names, state_names) -> bool:
    """True when a reused build repaints property `name` of the material (builder._follow_material; x / y / z / t in it
    are reported by reuse_issues): no state field in it, no 3D tensor mesh, no feature that reads it, and every type
    reading it declares it state_dependent (materials_changed re-reads the array) and, for an EM type,
    _optics_repaintable."""
    if not names.isdisjoint(state_names):
        return False   # a DynamicMaterialUpdate writes it
    if spec.is_3d and any(mesh_spec.kind != TETRAHEDRON_MESH for mesh_spec in spec.meshes):
        return False   # 3D tensor materials are painted per z-slab run: no region mask is kept
    for physics_spec, physics_type in known_physics(spec, registry):
        if any(name in feature_type.reads_material_properties
               and any(feature.enabled and feature.type == feature_type.name for feature in physics_spec.features)
               for feature_type in physics_type.features):
            return False   # the feature read it at the build
        for param in physics_type.material_properties:
            if param.name == name and not (param.state_dependent and (
                    physics_type.family != 'em' or _optics_repaintable(spec, material, physics_spec, physics_type))):
                return False
    return True


def _optics_repaintable(spec, material, physics_spec, physics_type) -> bool:
    """Whether a repaint of the material leaves an EM physics as a new build has it: a type that reads its permittivity
    at every solve (PhysicsType.rereads_materials), no poles in the material (their background is written at the build),
    no feature that writes the permittivity over the material's, no coupling that acts on the physics (it keeps the
    index of the build as its reference)."""
    if not physics_type.rereads_materials or any(coupling.enabled and coupling.target == physics_spec.name
                                                 for coupling in spec.couplings):
        return False
    for feature_spec in physics_spec.features:
        try:
            if feature_spec.enabled and physics_type.feature_type(feature_spec.type).writes_materials:
                return False
        except KeyError:   # reported by validate
            continue
    from ..materials import effective_material_data   # lazy: materials imports physics.em
    try:
        return not effective_material_data(material.library, material.properties, material.dispersion)[1]
    except (TypeError, ValueError):   # reported by validate at the material
        return False


def _auto_wavelength_mesh(spec, physics_spec, physics_type) -> bool:
    """True when the physics' mesh is an auto mesh sized by the physics' shortest wavelength (its settings shape the
    mesh, so none of them follows a reused build)."""
    try:
        mesh_spec = spec.mesh_of(physics_spec)
    except KeyError:
        return False   # validation reports the unknown mesh
    return (physics_type.shortest_wavelength is not None and mesh_spec.mode == 'auto'
            and mesh_spec.wavelength_min is None)


def _param_uses(params, raw_values):
    """Yield (name, names) of the raw values of a Param-typed dict: expression kinds and texts with parameters
    (Param.parameter_text) by their expressions, a 'ref' to a parameter by its name; params None (unknown type): every
    value as an expression."""
    if not isinstance(raw_values, dict):
        return
    if params is None:
        for name, raw in raw_values.items():
            yield name, value_names(raw)
        return
    for param in params:
        if param.name not in raw_values:
            continue
        raw = raw_values[param.name]
        if param.kind == 'ref' and param.ref_kind == 'parameter':
            yield param.name, frozenset({raw}) if isinstance(raw, str) else frozenset()
        elif param.kind in EXPRESSION_KINDS:
            yield param.name, value_names(raw)
        elif param.kind == 'definitions':
            yield param.name, _defined_by(raw)
        elif param.parameter_text:
            yield param.name, text_names(raw, param.parameter_text)


def unfollowed_values(session, registry, live) -> list:
    """Texts of the following feature values / physics settings (_value_uses) that a live parameter reaches but for
    which the build registered no ParameterFollower (an apply that skips BuildContext.follow_parameters on this grid
    kind, solver or study): a kept build would hold their build value, so the sweep builds every value instead."""
    followed = set().union(*(follower.keys for follower in session.context.parameter_followers))
    return [what for _, what, names, following, key in _value_uses(session.spec, registry)
            if following and key is not None and not names.isdisjoint(live) and names.isdisjoint(COORDINATE_NAMES)
            and key not in followed]


def non_rerun_physics(session) -> list:
    """Names of the session's physics whose solver cannot rerun a kept build (no RerunSolver hook)."""
    return [name for name, solver in session.runner.physics.items() if not isinstance(solver, RerunSolver)]


def refused_reruns(session) -> list:
    """Texts of the physics whose rerun would start from what the last value left in the materials, so the sweep builds
    every value instead: a solver's own rerun_refusal(), and one with rerun_refuses_loops that feeds its own materials
    through couplings (light heats, heat shifts the index: a bistable loop could stay on the last value's branch)."""
    from .study import _coupling_sources, _coupling_targets
    physics, couplings = session.runner.physics, session.runner.couplings
    texts = []
    for name, solver in physics.items():
        refusal = getattr(solver, 'rerun_refusal', None)
        text = refusal() if refusal is not None else ''
        if not text and getattr(solver, 'rerun_refuses_loops', False):
            reached, grown = {name}, True
            while grown:   # the physics its solution reaches through couplings
                targets = [set(_coupling_targets(coupling) or physics) for coupling in couplings
                           if not reached.isdisjoint(_coupling_sources(coupling))]
                grown = not set().union(*targets) <= reached
                reached.update(*targets)
            if any(name in (_coupling_targets(coupling) or physics) and not reached.isdisjoint(
                    _coupling_sources(coupling)) for coupling in couplings):
                text = 'a coupling loop feeds its solution back into its materials'
        if text:
            texts.append(f"physics '{name}': {text}")
    return texts


def design_repaints(session) -> list:
    """Texts of the material values a kept build would repaint over a design region: the design scaled them once at the
    build, so the sweep builds every value instead."""
    painted = [follower for follower in session.context.parameter_followers if follower.painted is not None]
    return [f"{follower.label} (design region of '{name}')" for follower in painted
            for name, solver in session.runner.physics.items()
            if any(region.repainted_by(*follower.painted) for region in getattr(solver, 'design_regions', None) or ())]


class ParameterFollower:
    """Feature values of a reused sweep build: update(parameters) calls setter(*values) when one changed (setters are
    incremental, like BuildContext.follow_time's). followed: per value its raw expression of parameters, or None to
    pass fixed[i] (the build's own value object: a free None, an x / y field) unchanged every time. keys: (id of the
    raw spec dict, name) of the followed values (unfollowed_values; a material repaint has none). painted:
    (MaterialGrid, array names, mask) a material repaint writes (design_repaints), None: a feature value or setting."""

    def __init__(self, label, followed, fixed, setter, parameters, keys=(), painted=None):
        self.label = label
        self.painted = painted
        self.keys = frozenset(keys)
        self._followed = tuple(followed)
        self._fixed = tuple(fixed)
        self._setter = setter
        self._applied = self._values(parameters)   # the values the build applied

    def _values(self, parameters):
        values = []
        for raw, fixed in zip(self._followed, self._fixed):
            if raw is None:
                values.append(fixed)
                continue
            try:
                values.append(evaluate_scalar(raw, parameters))
            except ExpressionError as exc:
                raise ValueError(f'{self.label}: {exc}') from None
        return tuple(values)

    def update(self, parameters):
        """Re-set the values of the new parameters when any changed."""
        values = self._values(parameters)
        if values != self._applied:
            self._setter(*values)
            self._applied = values
