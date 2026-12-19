"""The 'contact_layer' feature of electric_currents, electrostatics, electric_currents_ac and
electric_currents_transient on triangles and tetrahedra: a thin resistive / dielectric film or a contact resistance on
the outline of the selected domain objects, modelled as a jump of V across their mesh facets (solver side:
contact_layers.py). Params, texts, create-time application (apply_contact_layers: before any feature, the dofs are
split along the films), result tables, validation, memory and build-time estimates and the scalar names. Rectangular
cells take no film (grids)."""
import math

import numpy as np

from ...core import time_estimate as te
from ...core.backend import to_host
from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES,
                                     MemoryEstimate)
from ...model.definition_helpers import dof_map_bytes, element_order, numpy_calls
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path, resolve_values
from .contact_layers import (AC_FILM_SCALAR_KEYS, DC_FILM_SCALAR_PREFIXES, TRANSIENT_FILM_SCALAR_KEYS,
                             oriented_facets)

CONTACT_LAYER_FEATURE = 'contact_layer'
GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
KINDS = ('currents', 'electrostatics', 'ac', 'transient')
_SPECIFY = ('film', 'contact_resistance')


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
    and before every other feature (the dofs are split along the films): the facets of each selected object's outline
    (triangles: its mesh edges, tetrahedra: its interface faces), oriented out of the first selected object holding
    them (contact_layers.oriented_facets). ValueError naming the feature on a bad film."""
    features = enabled_contact_layers(physics_spec)
    if not features:
        return
    grid = ctx.domain.grid_kind
    if grid not in GRIDS:
        raise ValueError(f"physics '{physics_spec.name}': {CONTACT_LAYER_FEATURE} needs a triangle or tetrahedron mesh "
                         f'(got {grid})')
    params = ctx.registry.physics_type(physics_spec.type).feature_type(CONTACT_LAYER_FEATURE).params
    mesh = ctx.domain.mesh
    for feature in features:
        label = f"physics '{physics_spec.name}' {CONTACT_LAYER_FEATURE} '{feature.name}'"
        try:
            values = resolve_values(params, feature.params, ctx.parameters)
            selection = ctx.selection(feature.selection, 'boundary')
            if selection.outer_faces:
                raise ValueError(f"outer faces ({', '.join(selection.outer_faces)}) take no film: a contact layer "
                                 'joins two regions (select domain objects)')
            parts = []
            for name in selection.objects:
                facets = ctx.boundary_faces([name]) if grid == TETRAHEDRON_MESH else ctx.boundary_edges([name])
                inside = np.asarray(to_host(ctx.domain_mask([name])), dtype=bool).reshape(-1)
                parts.append((facets, inside))
            facets, inner = oriented_facets(mesh, parts, label)
            conductance, capacitance = film_coefficients(values, kind)
            solver.add_contact_layer(feature.name, facets, inner, conductance=conductance, capacitance=capacitance)
        except ValueError as exc:
            if str(exc).startswith(label):
                raise
            raise ValueError(f'{label}: {exc}') from exc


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
_REFUSED = {   # kind -> feature types that may not share objects with a film (they hold / tie / feed its outline)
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


def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def _settings(vctx, physics_spec) -> dict:
    settings = physics_spec.settings if isinstance(physics_spec.settings, dict) else {}
    return vctx.values(vctx.registry.physics_type(physics_spec.type).settings, settings) or {}


def _issues(kind):
    """validate hook: features that hold, tie or feed the film's outline (_REFUSED; DC terminals with a non-voltage
    drive: their tied elements cannot take a doubled dof), overlapping films, and a film without conductance where a
    DC path is solved (electric_currents_ac at 0 Hz, a stationary transient start)."""
    refused = _REFUSED[kind]

    def issues_of(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        objects = _entities(vctx.spec, feature_spec.selection) - {'all'}
        issues = []
        for feature in physics_spec.features:
            if not feature.enabled or feature is feature_spec:
                continue
            tied_terminal = (kind in ('currents', 'electrostatics') and feature.type == 'terminal'
                             and isinstance(feature.params, dict)
                             and (feature.params.get('drive', 'voltage') or 'voltage') != 'voltage')
            if feature.type not in refused and feature.type != CONTACT_LAYER_FEATURE and not tied_terminal:
                continue
            shared = sorted(objects & _entities(vctx.spec, feature.selection))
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


def _memory(kind):
    """Host: the facets, sides and trace dofs (int64), the per-facet trace masses (float64, G and C), the jump
    matrices (float64 CSR; AC also their entries in the complex operator copies), the split dof map (a new int64 map
    with the copies; P2 upper figures), AC / transient the kept element measures of the film heat."""
    def estimate(values, n_selected_cells, mesh):
        mesh_kind = getattr(mesh, 'kind', TRIANGLE_MESH)
        facets = facet_guess(n_selected_cells, mesh)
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
    selection (facet_guess)."""
    features = enabled_contact_layers(context.physics_spec)
    if not features or mesh.kind not in GRIDS:
        return te.TimeEstimate()
    order = element_order(settings_values)
    three_d = mesh.kind == TETRAHEDRON_MESH
    n = (3 if order == 1 else 6) if three_d else order + 1
    local = (4 if order == 1 else 10) if three_d else (3 if order == 1 else 6)
    facets = sum(facet_guess(context.selection_cells(feature.selection, shapes), mesh) for feature in features)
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
                'through the film out of the selected objects, and film_loss_<feature> (W/m; W), int G dV^2 dS (part '
                'of the dissipation the held currents feed; also in q_joule, half in each element beside the film).',
    'electrostatics': ' Per enabled contact_layer: film_charge_<feature> (C/m; axisymmetric and 3D: C), int C dV dS '
                      'out of the selected objects (the flux of D through the film), and film_energy_<feature> '
                      '(J/m; J), int C dV^2 / 2 dS.',
    'ac': ' Per enabled contact_layer: <feature>_current_re / _im [A] (the phasor through the film out of the selected '
          'objects), <feature>_loss [W] and <feature>_energy [J] (time averages; part of joule_loss / '
          'electric_energy; the loss also in q_joule, half in each element beside the film).',
    'transient': ' Per enabled contact_layer: <feature>_current [A] (conduction + displacement through the film out of '
                 'the selected objects), <feature>_loss [W] and <feature>_energy [J] at the latest step (part of '
                 'joule_loss / electric_energy; the loss also in q_joule and the heat coupling\'s loss window, half '
                 'in each element beside the film).',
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
    'currents': ' Its loss G dV^2 is put into q_joule, half in each element beside a film facet, so a heat coupling '
                'reading q_joule heats both sides and the integral of q_joule stays the sum of V * I.',
    'electrostatics': '',
    'ac': ' Its loss (the conductance part, G |dV|^2 / 2 time-averaged) is put into q_joule, half in each element '
          'beside a film facet, so the integral of q_joule stays joule_loss.',
    'transient': ' Its loss G dV^2 is put into q_joule and the heat coupling\'s loss window, half in each element '
                 'beside a film facet.',
}
_REFUSAL_TEXT = {
    'currents': ('A voltage on the same outline (it holds both sides: the film would be shorted), a terminal with a '
                 'floating / current drive or a current_density there, infinite elements or a periodic face reached '
                 'by the film are errors; a terminal (drive voltage) on the selected or the neighbouring region holds '
                 'its own side only: a contact resistance at an electrode (the electrode needs sigma_dc > 0).'),
    'electrostatics': ('A voltage on the same outline (it holds both sides: the film would be shorted), a terminal '
                       'with a floating / charge drive or a surface_charge there, infinite elements or a periodic face '
                       'reached by the film are errors; a terminal (drive voltage) holds its own side only.'),
    'ac': ('Grounds and terminals on the film, infinite elements touching it and a periodic face reached by it are '
           'errors (a ground / terminal holds both sides: put it on a boundary off the film).'),
    'transient': ('Grounds and terminals on the film, infinite elements touching it and a periodic face reached by '
                  'it are errors (a ground / terminal holds both sides: put it on a boundary off the film).'),
}
_SUMMARY = ('A thin resistive or insulating film, or a contact resistance, on the boundary of the selected objects: '
            'the potential jumps across it without meshing the film.')


def _description(kind) -> str:
    return (
        'Thin layer on the outline of the selected domain objects (triangles: their mesh edges, tetrahedra: their '
        f'interface faces), not meshed: V jumps across it with the {_COEFFICIENT_TEXT[kind]}, the flux through it h '
        '(V_in - V_out) (a jump term on doubled dofs, exact for P1 / P2 in a 1D series stack). Between two regions '
        'inside the window: the parts of the outline on the window edge, or beside an element outside the solve '
        '(electric_currents: sigma_dc = 0), take no film. The current / charge is counted out of the selected '
        'objects (a boundary between two selected objects: out of the first). Applied when the physics is built, '
        f'before every other feature; one film per boundary. {_REFUSAL_TEXT[kind]} {_RESULT_TEXT[kind]}'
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
                       allow_outer_faces=False, result_kind='table', summary=_SUMMARY, description=_description(kind),
                       apply=_apply, result=result, validate=_issues(kind), memory_estimate=_memory(kind), grids=GRIDS)


__all__ = ('CONTACT_LAYER_FEATURE', 'SCALARS_HELP', 'apply_contact_layers', 'contact_layer_build_time',
           'contact_layer_feature', 'contact_layer_scalar_names', 'enabled_contact_layers', 'facet_guess',
           'film_coefficients')
