"""The 'current_shell' feature of electric_currents, electrostatics, electric_currents_ac and
electric_currents_transient on triangles and tetrahedra: a thin conducting / dielectric shell (or a stack of layers)
on the selected boundaries (outer faces, object outlines), carrying current along itself without being meshed
(solver side: shells.py). Params, texts, application, result tables, validation, memory and build-time estimates and
the scalar names. Rectangular cells take no shell (grids)."""
import math

from ...core import time_estimate as te
from ...core.constants import EPS0, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import (COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES,
                                     MemoryEstimate)
from ...model.definition_helpers import element_order, numpy_calls
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_contact_layers import facet_guess
from .shells import DC_SHELL_SCALAR_PREFIXES, SHELL_SCALAR_KEYS

CURRENT_SHELL_FEATURE = 'current_shell'
GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
KINDS = ('currents', 'electrostatics', 'ac', 'transient')
_SPECIFY = ('shell', 'layers')
# layer table columns per kind (what the kind reads)
_LAYER_COLUMNS = {
    'currents': (('thickness', 'm'), ('sigma', 'S/m')),
    'electrostatics': (('thickness', 'm'), ('eps_r', '1')),
    'ac': (('thickness', 'm'), ('sigma', 'S/m'), ('eps_r', '1')),
    'transient': (('thickness', 'm'), ('sigma', 'S/m'), ('eps_r', '1')),
}
_LAYER_DEFAULT = {'currents': ((1e-6, 1e6),), 'electrostatics': ((1e-6, 4.0),),
                  'ac': ((1e-6, 1e6, 1.0),), 'transient': ((1e-6, 1e6, 1.0),)}


# ---- params ----
def _params(kind):
    """specify, thickness, sigma_shell (not electrostatics), eps_shell (not currents), layers."""
    one = (('specify', ('shell',)),)
    columns = ', '.join(name for name, _ in _LAYER_COLUMNS[kind])
    params = [Param(
        'specify', 'choice', 'shell', label='Specify', choices=_SPECIFY,
        choice_labels=(('shell', 'Shell (thickness and material)'), ('layers', 'Layered shell (a table of layers)')),
        help="'shell': one layer of the given thickness and material; 'layers': a stack of layers [" + columns + '], '
             'whose tangential conductances add (sum d_i sigma_i' + (', sum d_i eps_i' if kind != 'currents' else '')
             + ').',
        tip='Describe the shell by one thickness and material, or by a stack of layers.')]
    params.append(Param('thickness', 'float', 1e-6, label='Shell thickness', unit='m', min=0.0, min_exclusive=True,
                        visible_if=one,
                        help='d of the shell; it is not meshed (much thinner than the elements beside it).',
                        tip='Thickness of the thin shell; it is not drawn or meshed.'))
    if kind != 'electrostatics':
        conducting = kind == 'currents'
        params.append(Param('sigma_shell', 'float', 1e6, label='Shell conductivity', unit='S/m', min=0.0,
                            min_exclusive=conducting, visible_if=one,
                            help='Conductivity of the shell material' + (' (> 0)' if conducting else
                                                                          '; 0: a purely dielectric shell') + '.',
                            tip='Electrical conductivity of the shell material.'))
    if kind != 'currents':
        params.append(Param('eps_shell', 'float', 1.0, label='Shell relative permittivity', unit='1', min=0.0,
                            min_exclusive=True, visible_if=one,
                            help='Relative permittivity of the shell material (> 0).',
                            tip='Relative permittivity of the shell material.'))
    params.append(Param('layers', 'table', _LAYER_DEFAULT[kind], label='Layers', min=0.0,
                        columns=_LAYER_COLUMNS[kind], visible_if=(('specify', ('layers',)),),
                        help=f'One row [{columns}] per layer of the stack: thickness > 0'
                             + (', sigma >= 0' if kind != 'electrostatics' else '')
                             + (', eps_r > 0' if kind != 'currents' else '') + '. The layers conduct side by side '
                             'along the shell (their sheet conductances add).',
                        tip='The layers of the shell, one per line: thickness and material.'))
    return tuple(params)


def shell_coefficients(values, kind) -> tuple:
    """(sheet conductance G_s [S], sheet capacitance C_s [F]) of resolved current_shell values: G_s = sum d_i sigma_i,
    C_s = eps0 sum d_i eps_i (each where the kind has it). ValueError for a layer with thickness <= 0 or eps_r <= 0,
    or no conductance where electric_currents needs it."""
    if values['specify'] == 'layers':
        names = [name for name, _ in _LAYER_COLUMNS[kind]]
        rows = [dict(zip(names, row)) for row in values['layers']]
    else:
        rows = [{'thickness': values['thickness'], 'sigma': values.get('sigma_shell', 0.0),
                 'eps_r': values.get('eps_shell', 0.0)}]
    if not rows:
        raise ValueError('a layered shell needs at least one layer')
    for index, row in enumerate(rows):
        if not float(row['thickness']) > 0.0:
            raise ValueError(f'layer {index + 1}: thickness must be > 0')
        if 'eps_r' in row and kind != 'currents' and not float(row['eps_r']) > 0.0:
            raise ValueError(f'layer {index + 1}: eps_r must be > 0')
    conductance = (0.0 if kind == 'electrostatics'
                   else math.fsum(float(row['thickness']) * float(row['sigma']) for row in rows))
    capacitance = (0.0 if kind == 'currents'
                   else EPS0 * math.fsum(float(row['thickness']) * float(row['eps_r']) for row in rows))
    if kind == 'currents' and not conductance > 0.0:
        raise ValueError('electric_currents needs a shell conductance sum d_i sigma_i > 0')
    return conductance, capacitance


# ---- application ----
def enabled_current_shells(physics_spec) -> list:
    return [feature for feature in physics_spec.features if feature.enabled and feature.type == CURRENT_SHELL_FEATURE]


def _apply(kind):
    def apply(ctx, solver, feature_spec, values, selection):
        """solver.add_current_shell on the mesh facets of the boundary selection (triangles: edges of outer faces and
        object outlines, tetrahedra: faces) with the kind's coefficients (shell_coefficients)."""
        add = getattr(solver, 'add_current_shell', None)
        if add is None or ctx.domain.grid_kind not in GRIDS:
            raise ValueError(f"{CURRENT_SHELL_FEATURE} '{feature_spec.name}' needs a triangle or tetrahedron mesh")
        try:
            conductance, capacitance = shell_coefficients(values, kind)
        except ValueError as exc:
            raise ValueError(f"{CURRENT_SHELL_FEATURE} '{feature_spec.name}': {exc}") from exc
        if ctx.domain.grid_kind == TETRAHEDRON_MESH:
            facets = ctx.boundary_faces(selection.entities)
        else:
            facets = ctx.boundary_edges(selection.entities)
        return add(feature_spec.name, facets, conductance=conductance, capacitance=capacitance)
    return apply


# ---- results ----
def _dc_result(kind):
    key = 'loss' if kind == 'currents' else 'energy'
    power_units = ({'A/m': 'W/m', 'A': 'W'} if kind == 'currents' else {'C/m': 'J/m', 'C': 'J'})

    def result(session, solver, shell, feature_spec, options):
        value = solver.current_shell_value(shell)
        return {'kind': 'table', 'columns': ['feature', key], 'units': ['', power_units.get(solver.flux_unit, '')],
                'rows': [[shell.name, value]], key: value}
    return result


def _ac_result(session, solver, shell, feature_spec, options):
    loss, energy = solver.current_shell_results(shell)
    return {'kind': 'table', 'columns': ['feature', *SHELL_SCALAR_KEYS], 'units': ['', 'W', 'J'],
            'rows': [[shell.name, loss, energy]], 'loss': loss, 'energy': energy}


# ---- validation ----
def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def _issues(kind):
    """validate hook: a shell on the outline of an infinite-element layer (the stretch does not map shells), layer
    rows with thickness <= 0 / eps_r <= 0, electric_currents without conductance."""
    def issues_of(vctx, physics_spec, feature_spec, values):
        path = feature_path(physics_spec, feature_spec)
        issues = []
        objects = _entities(vctx.spec, feature_spec.selection) - {'all'}
        for feature in physics_spec.features:
            if feature.enabled and feature.type == 'infinite_elements':
                shared = sorted(objects & _entities(vctx.spec, feature.selection))
                if shared:
                    issues.append(Issue('error', path, f"shares {', '.join(shared)} with infinite_elements "
                                                       f"'{feature.name}': the open-space stretch does not map "
                                                       'shells'))
        if values:
            try:
                shell_coefficients(values, kind)
            except (ValueError, KeyError, TypeError) as exc:
                issues.append(Issue('error', path, str(exc)))
        return issues
    return issues_of


# ---- estimates ----
_TRACE_DOFS = {TRIANGLE_MESH: 3, TETRAHEDRON_MESH: 6}    # P2 trace dofs per facet (the upper figure)
_RULE_POINTS = {TRIANGLE_MESH: 3, TETRAHEDRON_MESH: 6}   # facet rule points of P2 (slopes / metric work)


def _memory(kind):
    """Host: the facets, sides, trace elements and dofs (int64), the per-facet blocks (float64; AC / transient G and
    C), the shell matrices (float64 CSR; AC also their entries in the complex operator copies; P2 upper figures,
    facets guessed: definition_contact_layers.facet_guess)."""
    def estimate(values, n_selected_cells, mesh):
        mesh_kind = getattr(mesh, 'kind', TRIANGLE_MESH)
        facets = facet_guess(n_selected_cells, mesh)
        n = _TRACE_DOFS.get(mesh_kind, 3)
        terms = 1 if kind in ('currents', 'electrostatics') else 2
        block = (2 * n) ** 2 * facets   # the film form on doubled dofs is the upper figure
        items = [('current shell facets, sides and trace dofs (int64)', (5 + 2 * n) * INT64_BYTES * facets),
                 ('current shell facet blocks (float64)', terms * n * n * FLOAT64_BYTES * facets),
                 ('current shell matrices (float64 CSR)', terms * FLOAT64_CSR_ENTRY_BYTES * block)]
        if kind == 'ac':
            items.append(('current shell entries of the complex operator copies (complex128 CSR)',
                          6 * COMPLEX128_CSR_ENTRY_BYTES * block))
        return MemoryEstimate.from_items(host_items=tuple(items))
    return estimate


_SHELL_NUMPY_CALLS = 60   # per shell: sides, carriers, trace dofs, rule, blocks, COO -> CSR, its pattern sum


def current_shell_build_time(settings_values, mesh, context, shapes):
    """build_time_estimate part: the trace dofs, facet blocks and matrices (COO -> CSR, pattern sum) of every enabled
    current_shell; facets guessed from the selection (facet_guess)."""
    features = enabled_current_shells(context.physics_spec)
    if not features or mesh.kind not in GRIDS:
        return te.TimeEstimate()
    order = element_order(settings_values)
    three_d = mesh.kind == TETRAHEDRON_MESH
    n = (3 if order == 1 else 6) if three_d else order + 1
    points = _RULE_POINTS[mesh.kind]
    facets = sum(facet_guess(context.selection_cells(feature.selection, shapes), mesh) for feature in features)
    stream = facets * (points * (n * 3 + 9) * FLOAT64_BYTES + 8 * (2 * n) ** 2 * FLOAT64_BYTES)
    return te.TimeEstimate((te.TimeItem('current shells: trace dofs, facet blocks and matrices', 'build', 1.0, 'exact',
                                        (te.HostStream(stream), numpy_calls(_SHELL_NUMPY_CALLS * len(features)))),))


def with_shell_build_time(build_time):
    """A build_time_estimate summing `build_time` (the contact layers') and current_shell_build_time."""
    def estimate(settings_values, mesh, context, shapes):
        return te.combine((build_time(settings_values, mesh, context, shapes),
                           current_shell_build_time(settings_values, mesh, context, shapes)))
    return estimate


# ---- scalars ----
def current_shell_scalar_names(physics_spec, kind) -> list:
    """Scalar names of the enabled current shells: DC <prefix><feature> (DC_SHELL_SCALAR_PREFIXES), AC / transient
    <feature>_<key> (SHELL_SCALAR_KEYS)."""
    names = []
    for feature in enabled_current_shells(physics_spec):
        if kind in DC_SHELL_SCALAR_PREFIXES:
            names.append(f'{DC_SHELL_SCALAR_PREFIXES[kind]}{feature.name}')
        else:
            names.extend(f'{feature.name}_{key}' for key in SHELL_SCALAR_KEYS)
    return names


SCALARS_HELP = {
    'currents': ' Per enabled current_shell: shell_loss_<feature> (W/m; axisymmetric and 3D: W), int G_s |grad_t V|^2 '
                'dS (also in q_joule of the elements beside the shell).',
    'electrostatics': ' Per enabled current_shell: shell_energy_<feature> (J/m; axisymmetric and 3D: J), int C_s '
                      '|grad_t V|^2 / 2 dS.',
    'ac': ' Per enabled current_shell: <feature>_loss [W] and <feature>_energy [J] (time averages; part of joule_loss '
          '/ electric_energy).',
    'transient': ' Per enabled current_shell: <feature>_loss [W] and <feature>_energy [J] at the latest step (part of '
                 'joule_loss / electric_energy).',
}


# ---- texts and the feature ----
_COEFFICIENT_TEXT = {
    'currents': 'sheet conductance G_s = sigma_shell d (a stack: sum d_i sigma_i) [S]',
    'electrostatics': 'sheet capacitance C_s = eps0 eps_shell d (a stack: eps0 sum d_i eps_i) [F]',
    'ac': 'sheet admittance G_s + j omega C_s, G_s = sigma_shell d, C_s = eps0 eps_shell d (a stack: the sums)',
    'transient': ('sheet conductance G_s = sigma_shell d in the conduction and capacitance C_s = eps0 eps_shell d in '
                  'the displacement operator (a stack: the sums)'),
}
_RESULT_TEXT = {
    'currents': "Result 'table': [feature, loss] of the last solve (also the scalar shell_loss_<feature>).",
    'electrostatics': "Result 'table': [feature, energy] of the last solve (also the scalar shell_energy_<feature>).",
    'ac': "Result 'table': [feature, loss, energy] of the last solve (also scalars <feature>_<key>; whole device).",
    'transient': ("Result 'table': a row [time, loss, energy] per accepted step (also scalars <feature>_<key> at the "
                  'latest step; whole device).'),
}
_HEAT_TEXT = {
    'currents': ' Its loss is put into q_joule of the elements beside it (half to each side of an interior boundary), '
                'so a heat coupling reading q_joule heats them.',
    'electrostatics': '',
    'ac': ' Its loss is put into q_joule of the elements beside it (half to each side of an interior boundary).',
    'transient': ' Its loss is put into q_joule and the heat coupling\'s loss window in the elements beside it (half '
                 'to each side of an interior boundary).',
}
_SUMMARY = ('A thin conducting or dielectric shell (or a stack of layers) on the selected boundaries: it carries '
            'current along itself without being meshed.')


def _description(kind) -> str:
    insulator = (' On an insulator (sigma_dc = 0, not solved) the shell carries the current alone.'
                 if kind == 'currents' else '')
    return (
        'Thin shell on the selected boundaries (outer faces and object outlines; triangles: mesh edges, tetrahedra: '
        f'faces), not meshed: the tangential term int_S h grad_t V . grad_t v dS with the {_COEFFICIENT_TEXT[kind]} '
        '(2D planar per unit depth like the bulk, axisymmetric x r). V is continuous across it (a contact_layer on the '
        'same boundary adds a jump: the shell then reads both sides, its potential linear across it). Its edges are '
        'insulated; a terminal / voltage on a boundary it touches feeds it.' + insulator + _HEAT_TEXT[kind]
        + ' Shells add where they overlap. Infinite elements touching it and a shell in a model mirror plane are '
        f'errors (one reaching a plane counts its image: x 2 per plane). {_RESULT_TEXT[kind]} Rectangular cells: not '
        'available.')


def current_shell_feature(kind, result=None) -> FeatureType:
    """The 'current_shell' FeatureType of a potential kind ('currents', 'electrostatics', 'ac', 'transient') on
    triangles and tetrahedra; result: the transient series table (definition_transient), else the DC / AC tables."""
    if kind not in KINDS:
        raise ValueError(f'current_shell kind must be one of {KINDS}, got {kind!r}')
    if result is None:
        if kind == 'transient':
            raise ValueError('the transient current_shell needs its series result callback')
        result = _ac_result if kind == 'ac' else _dc_result(kind)
    return FeatureType(CURRENT_SHELL_FEATURE, 'Current shell', 'boundary_condition', 'boundary', params=_params(kind),
                       result_kind='table', summary=_SUMMARY, description=_description(kind), apply=_apply(kind),
                       result=result, validate=_issues(kind), memory_estimate=_memory(kind), grids=GRIDS)


__all__ = ('CURRENT_SHELL_FEATURE', 'SCALARS_HELP', 'current_shell_build_time', 'current_shell_feature',
           'current_shell_scalar_names', 'enabled_current_shells', 'shell_coefficients', 'with_shell_build_time')
