"""The 'contact_layer' feature of electric_currents, electrostatics, electric_currents_ac and
electric_currents_transient on triangles and tetrahedra: a thin resistive / dielectric film or a contact resistance on
the outline of the selected domain objects or on selected outer faces under their electrode, modelled as a jump of V
across their mesh facets (solver side: contact_layers.py). Params, texts, create-time application
(apply_contact_layers: before any feature, the dofs are split along the films and the electrodes' share of them), result
tables, validation, memory and build-time estimates and the scalar names. Rectangular cells take no film (grids)."""
# An outer face takes a film only where the user selects the face by its name: the parts of an object's outline on the
# window edge never do (_film_facets). The electrodes are read off the enabled features at create (_electrode_numbers):
# the last feature on a facet is the one holding it, as when the features are applied.
import math

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import EPS0, FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES,
                                     MemoryEstimate)
from ...core.mirror import mirror_faces
from ...fem.mesh import one_sided
from ...model.definition_helpers import (dof_map_bytes, element_order, enabled_feature_entities, merged_materials,
                                         numpy_calls, plain_number)
from ...model.definition_periodic import periodic_faces
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values
from .contact_layers import (AC_FILM_SCALAR_KEYS, DC_FILM_SCALAR_PREFIXES, TRANSIENT_FILM_SCALAR_KEYS,
                             oriented_facets)

CONTACT_LAYER_FEATURE = 'contact_layer'
GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
KINDS = ('currents', 'electrostatics', 'ac', 'transient')
_SPECIFY = ('film', 'contact_resistance')
_BOUNDARY_ELECTRODES = {   # kind -> feature types holding / tying their boundary selection (the electrode of a film)
    'currents': ('voltage',), 'electrostatics': ('voltage',), 'ac': ('ground', 'terminal'),
    'transient': ('ground', 'terminal'),
}


# ---- params ----
def _params(kind):
    """specify (not electrostatics), thickness, sigma_film (not electrostatics), eps_film (not currents),
    contact_resistance (not electrostatics)."""
    film_only = (('specify', ('film',)),) if kind != 'electrostatics' else ()
    params = []
    if kind != 'electrostatics':
        params.append(Param(
            'specify', 'choice', 'film', label='Specify', choices=_SPECIFY,
            choice_labels=(('film', 'Film (thickness and material)'), ('contact_resistance', 'Contact resistance')),
            help="'film': a layer of the given thickness and material (conductance sigma_film / thickness"
                 + ('' if kind == 'currents' else ', capacitance eps0 eps_film / thickness') + " per area); "
                 "'contact_resistance': a resistance times area R_c (conductance 1 / R_c per area"
                 + ('' if kind == 'currents' else ', no capacitance') + ').',
            tip='Describe the layer by its thickness and material, or by a measured contact resistance.'))
    params.append(Param('thickness', 'float', 1e-6, label='Film thickness', unit='m', min=0.0, min_exclusive=True,
                        visible_if=film_only,
                        help='d of the film; it is not meshed (much thinner than the elements beside it).',
                        tip='Thickness of the thin layer; it is not drawn or meshed.'))
    if kind != 'electrostatics':
        conducting = kind == 'currents'
        params.append(Param('sigma_film', 'float', 1.0, label='Film conductivity', unit='S/m', min=0.0,
                            min_exclusive=conducting, visible_if=film_only,
                            help='Conductivity of the film material' + (' (> 0)' if conducting else
                                                                         '; 0: a purely capacitive film') + '.',
                            tip='Electrical conductivity of the layer material.'))
    if kind != 'currents':
        params.append(Param('eps_film', 'float', 1.0, label='Film relative permittivity', unit='1', min=0.0,
                            min_exclusive=True, visible_if=film_only,
                            help='Relative permittivity of the film material (> 0).',
                            tip='Relative permittivity of the layer material.'))
    if kind != 'electrostatics':
        params.append(Param('contact_resistance', 'float', 1e-8, label='Contact resistance x area', unit='Ohm m^2',
                            min=0.0, min_exclusive=True, visible_if=(('specify', ('contact_resistance',)),),
                            help='Specific contact resistance R_c (resistance x contact area, > 0).',
                            tip='Resistance of one square metre of the contact (smaller: a better contact).'))
    return tuple(params)


def film_coefficients(values, kind) -> tuple:
    """(conductance G [S/m^2], capacitance C [F/m^2]) per area of resolved contact_layer values: a film G = sigma_film /
    d and C = eps0 eps_film / d (each where the kind has it), a contact resistance G = 1 / R_c."""
    if kind == 'electrostatics':
        return 0.0, EPS0 * float(values['eps_film']) / float(values['thickness'])
    if values['specify'] == 'contact_resistance':
        return 1.0 / float(values['contact_resistance']), 0.0
    conductance = float(values['sigma_film']) / float(values['thickness'])
    return conductance, (0.0 if kind == 'currents' else EPS0 * float(values['eps_film']) / float(values['thickness']))


# ---- create-time application ----
def enabled_contact_layers(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == CONTACT_LAYER_FEATURE]


def apply_contact_layers(ctx, physics_spec, solver, kind) -> None:
    """solver.add_contact_layer per enabled contact_layer feature (spec order) at create, after the periodic conditions
    and before every other feature (the dofs are split along the films): _film_facets with the electrode under each
    (_electrode_numbers). ValueError naming the feature on a bad film."""
    features = enabled_contact_layers(physics_spec)
    if not features:
        return
    grid = ctx.domain.grid_kind
    if grid not in GRIDS:
        raise ValueError(f"physics '{physics_spec.name}': {CONTACT_LAYER_FEATURE} needs a triangle or tetrahedron mesh "
                         f'(got {grid})')
    params = ctx.registry.physics_type(physics_spec.type).feature_type(CONTACT_LAYER_FEATURE).params
    numbers = _electrode_numbers(ctx, physics_spec, kind)
    for feature in features:
        label = f"physics '{physics_spec.name}' {CONTACT_LAYER_FEATURE} '{feature.name}'"
        try:
            values = resolve_values(params, feature.params, ctx.parameters)
            selection = ctx.selection(feature.selection, 'boundary')
            planes = sorted(set(selection.outer_faces) & set(solver.mirror_faces))
            if planes:
                raise ValueError(f"{', '.join(planes)} {_MIRROR_REASON}")
            facets, inner, electrodes = _film_facets(ctx, selection, numbers, label)
            conductance, capacitance = film_coefficients(values, kind)
            solver.add_contact_layer(feature.name, facets, inner, conductance=conductance, capacitance=capacitance,
                                     electrodes=electrodes)
        except ValueError as exc:
            if str(exc).startswith(label):
                raise
            raise ValueError(f'{label}: {exc}') from exc


def _facets_of(ctx, entities) -> np.ndarray:
    """Int64 mesh facets of outer faces / object outlines."""
    return ctx.boundary_faces(entities) if ctx.domain.grid_kind == TETRAHEDRON_MESH else ctx.boundary_edges(entities)


def _window_sides(ctx) -> tuple:
    """((n_facets, 2) elements beside every mesh facet, bool per facet: a window element on both sides)."""
    mesh = ctx.domain.mesh
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:
        pairs, window = mesh.face_elements, mesh.window_elements()
    else:
        pairs, window = mesh.edge_elements, mesh.pml_faces == 0
    return pairs, (pairs >= 0).all(axis=1) & np.asarray(window, dtype=bool)[np.maximum(pairs, 0)].all(axis=1)


def _electrode_numbers(ctx, physics_spec, kind) -> np.ndarray:
    """Int64 per mesh facet: the index (in the physics' feature list) of the enabled feature holding or tying it as an
    electrode, the last one where several do, -1 without one: the faces and outlines of _BOUNDARY_ELECTRODES, of a DC
    terminal (an element region) its outline against other window elements. A film takes the number only where one
    element beside it is solved (contact_layers.film_sides)."""
    pairs, inside = _window_sides(ctx)
    numbers = np.full(len(pairs), -1, dtype=np.int64)
    for index, feature in enumerate(physics_spec.features):
        if not feature.enabled:
            continue
        if feature.type in _BOUNDARY_ELECTRODES[kind]:
            numbers[_facets_of(ctx, feature.selection)] = index
        elif feature.type == 'terminal':
            region = np.asarray(to_host(ctx.domain_mask(feature.selection)), dtype=bool).reshape(-1)
            numbers[inside & one_sided(pairs, region)] = index
    return numbers


def _film_facets(ctx, selection, numbers, label) -> tuple:
    """(facets, inner elements, electrode numbers) of a contact_layer selection for add_contact_layer: the outline of
    each selected object, oriented out of the first one holding a facet (contact_layers.oriented_facets), then the
    selected outer faces (inner -1: the electrode; they win facets they share with an outline). An outline's facets on
    the window edge get no electrode: the film there needs the face's own name."""
    parts = [(_facets_of(ctx, [name]), np.asarray(to_host(ctx.domain_mask([name])), dtype=bool).reshape(-1))
             for name in selection.objects]
    facets, inner = oriented_facets(ctx.domain.mesh, parts, label)
    _, inside = _window_sides(ctx)
    electrodes = np.where(inside[facets], numbers[facets], -1)
    if selection.outer_faces:
        named = _facets_of(ctx, list(selection.outer_faces))
        kept = ~np.isin(facets, named)
        facets = np.concatenate([facets[kept], named])
        inner = np.concatenate([inner[kept], np.full(named.size, -1, dtype=np.int64)])
        electrodes = np.concatenate([electrodes[kept], numbers[named]])
    return facets, inner, electrodes


def _apply(ctx, solver, feature_spec, values, selection):
    """The film was added at create (apply_contact_layers): its runtime ContactLayer."""
    lookup = getattr(solver, 'contact_layer', None)
    if lookup is None:
        raise ValueError(f"{CONTACT_LAYER_FEATURE} '{feature_spec.name}' needs a triangle or tetrahedron mesh")
    return lookup(feature_spec.name)


# ---- results ----
def _dc_result(kind):
    flux_name, power_name = ('current', 'loss') if kind == 'currents' else ('charge', 'energy')
    power_units = {'A/m': 'W/m', 'A': 'W'} if kind == 'currents' else {'C/m': 'J/m', 'C': 'J'}

    def result(session, solver, layer, feature_spec, options):
        flux, power = solver.contact_layer_values(layer)
        unit = solver.flux_unit
        return {'kind': 'table', 'columns': ['feature', flux_name, power_name],
                'units': ['', unit, power_units.get(unit, '')], 'rows': [[layer.name, flux, power]],
                flux_name: flux, power_name: power}
    return result


def _ac_result(session, solver, layer, feature_spec, options):
    values = solver.contact_layer_results(layer)
    return {'kind': 'table', 'columns': ['feature', *AC_FILM_SCALAR_KEYS], 'units': ['', 'A', 'A', 'W', 'J'],
            'rows': [[layer.name, *(values[key] for key in AC_FILM_SCALAR_KEYS)]], **values}


# ---- validation ----
_REFUSED = {   # kind -> feature types that may not share entities with a film (they hold / tie / feed its outline); an
    # outer face of the _BOUNDARY_ELECTRODES types is the film's electrode
    'currents': ('voltage', 'current_density', 'infinite_elements'),
    'electrostatics': ('voltage', 'surface_charge', 'infinite_elements'),
    'ac': ('ground', 'terminal', 'infinite_elements'),
    'transient': ('ground', 'terminal', 'infinite_elements'),
}
_REFUSED_WHY = {
    'voltage': 'a voltage on the outline holds both sides of the film (shorted) and a tied outline cannot split',
    'current_density': 'a boundary flux on the film would act on one side only',
    'surface_charge': 'a boundary flux on the film would act on one side only',
    'ground': 'it holds both sides of the film (shorted)',
    'terminal': 'it holds or ties both sides of the film (shorted)',
    'infinite_elements': 'the open-space stretch does not map films',
}
_FACE_REFUSED_WHY = {   # one more feature on an outer face that carries a film (current_density of the AC and
    # transient types reports it itself: definition_boundary_currents)
    'electrode_reaction': "a film on a reacting electrode is that feature's film_resistance",
    'current_shell': 'the film lies between the model and its electrode, a conducting sheet there has no side of its '
                     'own',
}
_MIRROR_REASON = ('is a mirror plane of the model: no current crosses it, so a film there does nothing (the mirrored '
                  'half joins the drawn one without a contact)')


def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def _settings(vctx, physics_spec) -> dict:
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    return vctx.values(vctx.registry.physics_type(physics_spec.type).settings, settings) or {}


def _surely_solved(vctx, objects) -> set:
    """Those of `objects` whose every material sets a plain sigma_dc > 0 (electric_currents: solved, so an electrode on
    their outline holds both sides of a film there); any other is judged at the build."""
    conducting = {}
    for material, properties, _ in merged_materials(vctx):
        value = None if properties is None else plain_number(properties.get('sigma_dc'), vctx.parameters)
        entities = _entities(vctx.spec, material.selection)
        for name in objects if 'all' in entities else entities & objects:
            conducting.setdefault(name, []).append(value is not None and value > 0.0)
    return {name for name, flags in conducting.items() if all(flags)}


def _face_issues(vctx, physics_spec, feature_spec, faces, kind, only_faces) -> list:
    """Issues of the outer faces of a film: no electrode on them (error when nothing can carry the film, warning when
    some part can; an electrode by an object's outline is judged at the build), a Stern layer, a reaction or a shell on
    them, a mirror plane, a periodic face."""
    path = feature_path(physics_spec, feature_spec)
    issues, held, outlines = [], set(), False
    for feature, entities in enabled_feature_entities(vctx, physics_spec, _BOUNDARY_ELECTRODES[kind]):
        held |= faces & set(entities)
        outlines |= bool(set(entities) - set(FACES_3D))
        shared = sorted(faces & set(entities))
        stern = (plain_number(feature.params.get('stern_thickness') or 0.0, vctx.parameters)
                 if isinstance(feature.params, dict) else None)
        if shared and (stern or 0.0) > 0.0:
            issues.append(Issue('error', path, f"voltage '{feature.name}' has a Stern layer on {', '.join(shared)}: it "
                                               'is a film of that thickness and permittivity already; keep one of the '
                                               'two (two layers in series: one film with d / eps summed)'))
    bare = sorted(faces - held)
    if bare and not outlines:
        nothing = only_faces and not held
        issues.append(Issue('error' if nothing else 'warning', path,
                            f"{', '.join(bare)} carries no electrode ({' / '.join(_BOUNDARY_ELECTRODES[kind])} "
                            'feature): an outer face without one is insulated, no current or flux crosses it, so a '
                            'film there does nothing; ' + ('select a face with an electrode, or objects inside the '
                                                           'window' if nothing else 'the film covers the rest')))
    for feature, entities in enabled_feature_entities(vctx, physics_spec, tuple(_FACE_REFUSED_WHY)):
        shared = sorted(faces & set(entities))
        if shared:
            issues.append(Issue('error', path, f"{feature.type} '{feature.name}' shares {', '.join(shared)} with the "
                                               f'film: {_FACE_REFUSED_WHY[feature.type]}'))
    planes = sorted(faces & set(mirror_faces(vctx.spec)))
    if planes:
        issues.append(Issue('error', path, f"{', '.join(planes)} {_MIRROR_REASON}"))
    cuts = sorted(faces & set(periodic_faces(vctx, physics_spec)))
    if cuts:
        issues.append(Issue('error', path, f"{', '.join(cuts)} belongs to a periodic condition: the face continues in "
                                           'its image, it carries no electrode or film'))
    return issues


def _issues(kind):
    """validate hook: features that hold, tie or feed the outline of a film between two regions (_REFUSED; DC terminals
    with a non-voltage drive: their tied elements cannot take a doubled dof; electric_currents: only on objects that
    surely conduct, an unsolved one is the film's electrode), the outer faces (_face_issues), overlapping films, and a
    film without conductance where a DC path is solved (electric_currents_ac at 0 Hz, a stationary transient start)."""
    refused = _REFUSED[kind]
    electrodes = _BOUNDARY_ELECTRODES[kind]

    def issues_of(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        selected = _entities(vctx.spec, feature_spec.selection) - {'all'}
        faces = selected & set(FACES_3D)
        objects = selected - faces
        held_objects = _surely_solved(vctx, objects) if kind == 'currents' else objects
        issues = _face_issues(vctx, physics_spec, feature_spec, faces, kind, not objects) if faces else []
        for feature in physics_spec.features:
            if not feature.enabled or feature is feature_spec:
                continue
            tied_terminal = (kind in ('currents', 'electrostatics') and feature.type == 'terminal'
                             and isinstance(feature.params, dict)
                             and (feature.params.get('drive', 'voltage') or 'voltage') != 'voltage')
            if feature.type not in refused and feature.type != CONTACT_LAYER_FEATURE and not tied_terminal:
                continue
            holds = tied_terminal or feature.type in electrodes
            shared = sorted((held_objects if holds else selected) & _entities(vctx.spec, feature.selection))
            if not shared:
                continue
            if feature.type == CONTACT_LAYER_FEATURE:
                issues.append(Issue('error', path, f"shares {', '.join(shared)} with contact_layer '{feature.name}': "
                                                   'one film per boundary (merge them into one feature)'))
            elif tied_terminal:
                issues.append(Issue('error', path, f"terminal '{feature.name}' (a floating / charge / current drive) "
                                                   f"shares {', '.join(shared)} with the film: a tied electrode "
                                                   'cannot border a doubled dof; drive it by voltage'))
            else:
                issues.append(Issue('error', path, f"{feature.type} '{feature.name}' shares {', '.join(shared)} with "
                                                   f'the film: {_REFUSED_WHY[feature.type]}'))
        insulating = (kind in ('ac', 'transient') and values.get('specify') == 'film'
                      and not float(values.get('sigma_film') or 0.0) > 0.0)
        if insulating:
            settings = _settings(vctx, physics_spec)
            if kind == 'ac' and settings.get('frequency') == 0.0:
                issues.append(Issue('error', path, 'sigma_film = 0 at 0 Hz (DC conduction): the film is an insulating '
                                                   'cut and its sides float; give it a conductivity or a frequency'))
            if kind == 'transient' and settings.get('initial') == 'stationary':
                issues.append(Issue('error', path, "sigma_film = 0 with initial 'stationary' (DC conduction): the film "
                                                   "is an insulating cut; start from 'rest' or give it a conductivity"))
        return issues
    return issues_of


# ---- estimates ----
_TRACE_DOFS = {TRIANGLE_MESH: 3, TETRAHEDRON_MESH: 6}    # P2 trace dofs per facet (the upper figure)
_LOCAL_DOFS = {TRIANGLE_MESH: 6, TETRAHEDRON_MESH: 10}   # P2 dofs per element


def facet_guess(n_selected_cells, mesh) -> int:
    """Facets of a film around a compact selection of n_selected_cells elements: 2D 4 sqrt(n), 3D 6 n^(2/3)."""
    elements = int(getattr(mesh, 'n_elements', 0) or 0)
    cells = max(min(int(n_selected_cells), elements) if elements else int(n_selected_cells), 1)
    three_d = getattr(mesh, 'kind', TRIANGLE_MESH) == TETRAHEDRON_MESH
    return int(math.ceil(6.0 * cells ** (2.0 / 3.0) if three_d else 4.0 * math.sqrt(cells)))


def _outer_facet_guess(mesh) -> int:
    """Facets of one outer face of a compact window: 2D sqrt(n), 3D n^(2/3) (facet_guess of all elements per side)."""
    three_d = getattr(mesh, 'kind', TRIANGLE_MESH) == TETRAHEDRON_MESH
    elements = max(int(getattr(mesh, 'n_elements', 0) or 0), 1)
    return int(math.ceil(facet_guess(elements, mesh) / (6 if three_d else 4)))


def _film_facet_guess(n_selected_cells, mesh) -> int:
    """Facets of a film for the memory estimate, which knows the cells of the selected objects only: facet_guess around
    them, one outer face where no object is selected."""
    return facet_guess(n_selected_cells, mesh) if n_selected_cells > 0 else _outer_facet_guess(mesh)


def _memory(kind):
    """Host: the facets, sides and trace dofs (int64), the per-facet trace masses (float64, G and C), the jump
    matrices (float64 CSR; AC also their entries in the complex operator copies), the split dof map (a new int64 map
    with the copies; P2 upper figures), AC / transient the kept element measures of the film heat."""
    def estimate(values, n_selected_cells, mesh):
        mesh_kind = getattr(mesh, 'kind', TRIANGLE_MESH)
        facets = _film_facet_guess(n_selected_cells, mesh)
        n = _TRACE_DOFS.get(mesh_kind, 3)
        block = (2 * n) ** 2 * facets
        items = [('contact layer facets, sides and trace dofs (int64)', (3 + 2 * n) * INT64_BYTES * facets),
                 ('contact layer trace masses (float64)', 2 * n * n * FLOAT64_BYTES * facets),
                 ('contact layer jump matrices (float64 CSR)', 2 * FLOAT64_CSR_ENTRY_BYTES * block),
                 ('split dof map with the film copies (int64)',
                  INT64_BYTES * _LOCAL_DOFS.get(mesh_kind, 6) * int(getattr(mesh, 'n_elements', 0) or 0))]
        if kind == 'ac':
            items.append(('contact layer entries of the complex operator copies (complex128 CSR)',
                          6 * COMPLEX128_CSR_ENTRY_BYTES * block))
        if kind in ('ac', 'transient'):   # ContactLayerHost._film_measure (one per physics, booked per film)
            items.append(('contact layer heat: element measures (float64 per element)',
                          FLOAT64_BYTES * int(getattr(mesh, 'n_elements', 0) or 0)))
        return MemoryEstimate.from_items(host_items=tuple(items))
    return estimate


_SPLIT_BYTES_PER_FACET_DOF = 400   # incidences, sort keys, the side graph and its components per trace dof
_FILM_NUMPY_CALLS = 80             # per film: orientation, sides, split, trace dofs, masses, blocks


def contact_layer_build_time(settings_values, mesh, context, shapes):
    """build_time_estimate part: the dof split (the side graph over the film entities, a new full dof map) and the
    film matrices (trace masses, jump blocks, COO -> CSR) of every enabled contact_layer; facets guessed from the
    selection (facet_guess, _outer_facet_guess per selected outer face)."""
    features = enabled_contact_layers(context.physics_spec)
    if not features or mesh.kind not in GRIDS:
        return te.TimeEstimate()
    order = element_order(settings_values)
    three_d = mesh.kind == TETRAHEDRON_MESH
    n = (3 if order == 1 else 6) if three_d else order + 1
    local = (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6)
    facets = 0
    for feature in features:
        cells = context.selection_cells(feature.selection, shapes)
        n_faces = len(_entities(context.spec, feature.selection) & set(FACES_3D))
        facets += (facet_guess(cells, mesh) if cells > 0 or not n_faces else 0) + n_faces * _outer_facet_guess(mesh)
    elements = float(mesh.n_elements)
    stream = (dof_map_bytes(elements * local, order) + _SPLIT_BYTES_PER_FACET_DOF * n * facets
              + 6 * (2 * n) ** 2 * FLOAT64_BYTES * facets)
    return te.TimeEstimate((te.TimeItem('contact layers: dof split and film matrices', 'build', 1.0, 'exact',
                                        (te.HostStream(stream), numpy_calls(_FILM_NUMPY_CALLS * len(features)))),))


# ---- scalars ----
def contact_layer_scalar_names(physics_spec, kind) -> list:
    """Scalar names of the enabled contact layers: DC <prefix><feature> (DC_FILM_SCALAR_PREFIXES), AC / transient
    <feature>_<key>."""
    names = []
    for feature in enabled_contact_layers(physics_spec):
        if kind in DC_FILM_SCALAR_PREFIXES:
            names.extend(f'{prefix}{feature.name}' for prefix in DC_FILM_SCALAR_PREFIXES[kind])
        else:
            keys = AC_FILM_SCALAR_KEYS if kind == 'ac' else TRANSIENT_FILM_SCALAR_KEYS
            names.extend(f'{feature.name}_{key}' for key in keys)
    return names


SCALARS_HELP = {
    'currents': ' Per enabled contact_layer: film_current_<feature> (A/m; axisymmetric and 3D: A), the current '
                'through the film out of the selected objects (on an outer face: from its electrode into the model), '
                'and film_loss_<feature> (W/m; W), int G dV^2 dS (part of the dissipation the held currents feed; '
                'also in q_joule, half in each element beside the film, whole in the one element under an electrode).',
    'electrostatics': ' Per enabled contact_layer: film_charge_<feature> (C/m; axisymmetric and 3D: C), int C dV dS '
                      'out of the selected objects (the flux of D through the film; on an outer face: from its '
                      'electrode into the model), and film_energy_<feature> (J/m; J), int C dV^2 / 2 dS.',
    'ac': ' Per enabled contact_layer: <feature>_current_re / _im [A] (the phasor through the film out of the selected '
          'objects; on an outer face: from its electrode into the model), <feature>_loss [W] and <feature>_energy [J] '
          '(time averages; part of joule_loss / electric_energy; the loss also in q_joule, half in each element beside '
          'the film, whole in the one element under an electrode).',
    'transient': ' Per enabled contact_layer: <feature>_current [A] (conduction + displacement through the film out of '
                 'the selected objects; on an outer face: from its electrode into the model), <feature>_loss [W] and '
                 '<feature>_energy [J] at the latest step (part of joule_loss / electric_energy; the loss also in '
                 'q_joule and the heat coupling\'s loss window, half in each element beside the film, whole in the one '
                 'element under an electrode).',
}


# ---- texts and the feature ----
_COEFFICIENT_TEXT = {
    'currents': 'conductance per area G = sigma_film / d (film) or 1 / R_c (contact resistance)',
    'electrostatics': 'capacitance per area C = eps0 eps_film / d',
    'ac': ('admittance per area G + j omega C with G = sigma_film / d, C = eps0 eps_film / d (film) or G = 1 / R_c, '
           'C = 0 (contact resistance)'),
    'transient': ('conductance G = sigma_film / d (film) or 1 / R_c (contact resistance) per area in the conduction '
                  'operator and capacitance C = eps0 eps_film / d (film only) per area in the displacement operator'),
}
_RESULT_TEXT = {
    'currents': ("Result 'table': [feature, current, loss] of the last solve (also scalars film_current_<feature>, "
                 'film_loss_<feature>).'),
    'electrostatics': ("Result 'table': [feature, charge, energy] of the last solve (also scalars "
                       'film_charge_<feature>, film_energy_<feature>).'),
    'ac': ("Result 'table': [feature, current_re, current_im, loss, energy] of the last solve (also scalars "
           '<feature>_<key>; whole device).'),
    'transient': ("Result 'table': a row [time, current, loss, energy] per accepted step (also scalars "
                  '<feature>_<key> at the latest step; whole device).'),
}
_HEAT_TEXT = {
    'currents': ' Its loss G dV^2 is put into q_joule, half in each element beside a film facet (whole in the one '
                'element under an electrode), so a heat coupling reading q_joule heats both sides and the integral of '
                'q_joule stays the sum of V * I.',
    'electrostatics': '',
    'ac': ' Its loss (the conductance part, G |dV|^2 / 2 time-averaged) is put into q_joule, half in each element '
          'beside a film facet (whole in the one element under an electrode), so the integral of q_joule stays '
          'joule_loss.',
    'transient': ' Its loss G dV^2 is put into q_joule and the heat coupling\'s loss window, half in each element '
                 'beside a film facet (whole in the one element under an electrode).',
}
_FACE_REFUSAL_TEXT = ' Errors on an outer face: a face without an electrode, a mirror plane, a periodic face'
_REFUSAL_TEXT = {
    'currents': ('A voltage on the same outline (it holds both sides: the film would be shorted), a terminal with a '
                 'floating / current drive or a current_density there, infinite elements or a periodic face reached '
                 'by the film are errors; a terminal (drive voltage) on the selected or the neighbouring region holds '
                 'its own side only: a contact resistance at an electrode. An electrode object without sigma_dc is '
                 'not solved: a voltage on its outline or a terminal on it (any drive) is then the film\'s other '
                 'side.' + _FACE_REFUSAL_TEXT + ', an electrode_reaction (it has its own film_resistance), a '
                 'current_density or a current_shell on the face.'),
    'electrostatics': ('A voltage on the same outline (it holds both sides: the film would be shorted), a terminal '
                       'with a floating / charge drive or a surface_charge there, infinite elements or a periodic face '
                       'reached by the film are errors; a terminal (drive voltage) holds its own side only.'
                       + _FACE_REFUSAL_TEXT + ', a voltage feature with a Stern layer there (stern_thickness: the '
                       'same film condition), a surface_charge or a current_shell on the face.'),
    'ac': ('Grounds and terminals on a film between two regions, infinite elements touching it and a periodic face '
           'reached by it are errors (a ground / terminal holds both sides: put it on a boundary off the film).'
           + _FACE_REFUSAL_TEXT + ', a current_density or a current_shell on the face.'),
    'transient': ('Grounds and terminals on a film between two regions, infinite elements touching it and a periodic '
                  'face reached by it are errors (a ground / terminal holds both sides: put it on a boundary off the '
                  'film).' + _FACE_REFUSAL_TEXT + ', a current_density or a current_shell on the face.'),
}
_SUMMARY = ('A thin resistive or insulating film, or a contact resistance, on the boundary of the selected objects or '
            'between a domain edge and its electrode: the potential jumps across it without meshing the film.')
_ELECTRODE_TEXT = {
    'currents': 'voltage feature, any drive', 'electrostatics': 'voltage feature, any drive',
    'ac': 'ground or terminal, any drive', 'transient': 'ground or terminal, any drive',
}


def _description(kind) -> str:
    return (
        'Thin layer on the outline of the selected domain objects (triangles: their mesh edges, tetrahedra: their '
        'interface faces) or on selected outer faces under their electrode, not meshed: V jumps across it with the '
        f'{_COEFFICIENT_TEXT[kind]}, the flux through it h (V_in - V_out) (a jump term on doubled dofs, exact for P1 / '
        'P2 in a 1D series stack). Objects: between two regions inside the window; the parts of the outline on the '
        'window edge, or beside an element outside the solve (electric_currents: sigma_dc = 0) that is no electrode, '
        "take no film. Outer faces (select them by name, 'x_lo' ...): between the model and the electrode on the face "
        f'({_ELECTRODE_TEXT[kind]}), a contact resistance or an oxide at that electrode: flux h (V_electrode - V) '
        'into the model; the electrode\'s own current / charge is that of the film. Where the film ends and the same '
        'or another electrode goes on without one, the last mesh point belongs to that electrode (finer elements there '
        'narrow it). The current / charge is counted out of the selected objects (a boundary between two selected '
        'objects: out of the first), on an outer face from the electrode into the model. Applied when the physics is '
        f'built, before every other feature; one film per boundary. {_REFUSAL_TEXT[kind]} {_RESULT_TEXT[kind]}'
        f'{_HEAT_TEXT[kind]} Rectangular cells: not available.')


def contact_layer_feature(kind, result=None) -> FeatureType:
    """The 'contact_layer' FeatureType of a potential kind ('currents', 'electrostatics', 'ac', 'transient') on
    triangles and tetrahedra; result: the transient series table (definition_transient), else the DC / AC tables."""
    if kind not in KINDS:
        raise ValueError(f'contact_layer kind must be one of {KINDS}, got {kind!r}')
    if result is None:
        if kind == 'transient':
            raise ValueError('the transient contact_layer needs its series result callback')
        result = _ac_result if kind == 'ac' else _dc_result(kind)
    return FeatureType(CONTACT_LAYER_FEATURE, 'Contact layer', 'boundary_condition', 'boundary', params=_params(kind),
                       result_kind='table', summary=_SUMMARY, description=_description(kind),
                       apply=_apply, result=result, validate=_issues(kind), memory_estimate=_memory(kind), grids=GRIDS)


__all__ = ('CONTACT_LAYER_FEATURE', 'SCALARS_HELP', 'apply_contact_layers', 'contact_layer_build_time',
           'contact_layer_feature', 'contact_layer_scalar_names', 'enabled_contact_layers', 'facet_guess',
           'film_coefficients')
