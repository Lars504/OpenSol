"""The 'electrode_reaction' feature of electric_currents on triangles and tetrahedra: an electrode whose current into
the electrolyte follows the kinetics of the reaction on its surface (secondary current distribution; solver side:
electrode_reactions.py). Params, iteration settings, texts, application, result table, validation, memory estimate,
solve-method text and the scalar names. Rectangular cells take none (grids)."""
import math

from ...core.constants import FACES_3D, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, INT64_BYTES, MemoryEstimate
from ...core.mirror import mirror_faces
from ...model.definition_helpers import enabled_feature_entities, validated_linear_precision
from ...model.definition_infinite import has_infinite_elements
from ...model.field_laws import field_laws
from ...model.geometry import expand_entities
from ...model.schema import FeatureType, Issue, Param, feature_path
from .definition_contact_layers import facet_guess
from .definition_terminals import MATRIX_FEATURES
from .electrode_reactions import (BRANCHES, DRIVES, KINETICS, REACTION_SCALAR_PREFIXES, RESULT_KEYS, ElectrodeReaction,
                                  ReactionKinetics)
from .open_boundaries import antiperiodic_cut
from .solver import DRIVE_VOLTAGE_PREFIX, HELD_SCALAR_PREFIXES

ELECTRODE_REACTION_FEATURE = 'electrode_reaction'
GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)
# features setting the same outer face / object as an electrode_reaction (a floating or driven voltage included)
_FACE_FEATURES = frozenset({'voltage', 'current_density', 'periodic_condition', 'bem_exterior', 'symmetry'})
_OBJECT_FEATURES = frozenset({'voltage', 'terminal', 'current_density', 'contact_layer'})


# ---- settings (iteration) and params ----
REACTION_SETTINGS = (
    Param('reaction_tolerance', 'float', 1e-6, label='Electrode reaction tolerance', unit='1', min=0.0,
          min_exclusive=True,
          help='Newton iteration of electrode_reaction features (triangles / tetrahedra): converged when a round '
               'changes every overpotential by at most this times R T / (alpha F) (51 mV at alpha 0.5, 298.15 K). Keep '
               'it above the accuracy of the linear solver in V. Ignored without an electrode_reaction.',
          tip='How accurately the overpotential of the electrode reactions is converged, as a fraction of about 50 '
              'millivolts.\n\nKeep 1e-6. Only used by electrode reactions.'),
    Param('reaction_max_iterations', 'int', 100, label='Electrode reaction iteration limit', min=1,
          help='Rounds per solve of the electrode reactions, one assembly and factorisation each (usually about 10, '
               'little more at overpotentials of 1 to 2 V); the second half of the limit is a slower line search that '
               'converges from any start. An unconverged loop keeps its last V and logs a warning.',
          tip='Largest number of rounds for the electrode reactions; each one is a full solve. About 10 are usual.\n\n'
              'A loop that reaches the limit keeps its unfinished result and logs a warning.'),
)
_PARAMS = (
    Param('kinetics', 'choice', 'butler_volmer', label='Kinetics', choices=KINETICS,
          choice_labels=(('butler_volmer', 'Butler-Volmer'), ('tafel', 'Tafel (one direction)'),
                         ('linear', 'Linear (small overpotential)')),
          help='Current density i into the electrolyte at the activation overpotential s, f = F / (R T): butler_volmer '
               'i0 (exp(alpha_a f s) - exp(-alpha_c f s)); tafel one branch (tafel_branch): anodic i0 exp(alpha_a f s) '
               'or cathodic -i0 exp(-alpha_c f s), never 0 and never reversed (use it for |s| well above R T / (alpha '
               'F)); linear i0 (alpha_a + alpha_c) f s (a polarisation resistance, |s| well below it).',
          tip='How the current grows with the overpotential.\n\n- Butler-Volmer: both directions, the usual choice.\n'
              '- Tafel: one direction only, for large overpotentials.\n- Linear: proportional, for overpotentials well '
              'below 50 millivolts.'),
    Param('tafel_branch', 'choice', 'anodic', label='Tafel direction', choices=BRANCHES,
          choice_labels=(('anodic', 'Anodic (current into the electrolyte)'),
                         ('cathodic', 'Cathodic (current out of the electrolyte)')),
          visible_if=(('kinetics', ('tafel',)),),
          help='tafel only: anodic i = +i0 exp(alpha_a f s) > 0 (oxidation: current from the metal into the '
               'electrolyte), cathodic i = -i0 exp(-alpha_c f s) < 0 (reduction, deposition).',
          tip='Direction of the current: anodic flows from the metal into the electrolyte (dissolution), cathodic from '
              'the electrolyte into the metal (deposition).'),
    Param('drive', 'choice', 'voltage', label='Drive', choices=DRIVES,
          choice_labels=(('voltage', 'Voltage (potentiostatic)'), ('current', 'Total current (galvanostatic)')),
          help="voltage: the metal potential V_m is 'voltage'. current: the total current into the electrolyte is "
               "'current' and V_m is solved (scalar voltage_<feature>); then another electrode_reaction, a voltage or "
               'a terminal must fix the potential level.',
          tip='Give the potential of the electrode, or the total current it carries. With a current, its potential is '
              'a result, and another electrode needs a voltage.'),
    Param('voltage', 'float', 0.0, label='Electrode voltage', unit='V', follows_parameters=True,
          visible_if=(('drive', ('voltage',)),),
          help='Potential V_m of the metal (an ideal conductor). Follows reuse_build (solved again from the last '
               'result).',
          tip='Electric potential of the metal of the electrode.'),
    Param('current', 'float', 1.0, label='Total current', unit='A/m', space_units=(('axisymmetric', 'A'), ('3d', 'A')),
          follows_parameters=True, visible_if=(('drive', ('current',)),),
          help='Total current from the electrode into the electrolyte (drive current; > 0 anodic, < 0 cathodic: '
               'plating onto it): planar 2D per m of depth (A/m), axisymmetric the whole ring and 3D the whole '
               'electrode (A); under model mirror planes that of the unfolded electrode (x 2 per plane it touches). '
               'Below limiting_current_density times the area. Follows reuse_build.',
          tip='Total current from the electrode into the electrolyte; negative for an electrode that metal is '
              'deposited on. Planar models: per metre of depth.'),
    Param('equilibrium_potential', 'float', 0.0, label='Equilibrium potential', unit='V', follows_parameters=True,
          help='E_eq: the overpotential is eta = V_m - V - E_eq, V the electrolyte potential at the surface; no '
               'current flows at eta = 0. All electrodes against one reference electrode. Follows reuse_build.',
          tip='Potential of the electrode against the electrolyte beside it when no current flows. Give all electrodes '
              'against the same reference electrode.\n\nExample: copper in copper sulphate 0.34 volt against the '
              'standard hydrogen electrode.'),
    Param('exchange_current_density', 'float', 1.0, label='Exchange current density', unit='A/m^2', min=0.0,
          min_exclusive=True,
          help='i0 of the kinetics: large = fast reaction (small overpotential, the current distribution of the '
               'electrolyte alone), small = slow reaction (even current). Orders of magnitude [A/m^2]: copper '
               'deposition 1 to 100, hydrogen on platinum 10, oxygen evolution 1e-6 to 1e-2.',
          tip='How fast the reaction runs in both directions at equilibrium. A small value needs a large overpotential '
              'and gives an even current; a large value concentrates it at edges.\n\nTypical: copper deposition 1 to '
              '100.'),
    Param('alpha_a', 'float', 0.5, label='Anodic transfer coefficient', unit='1', min=0.0, min_exclusive=True,
          help='alpha_a in exp(alpha_a F s / (R T)), the electrons of the reaction included (two-electron copper: '
               'about 1.5 anodic, 0.5 cathodic). Tafel slope ln(10) R T / (alpha F): 118 mV per decade at 0.5.',
          tip='How strongly the overpotential speeds up the anodic direction, usually 0.5 to 2 (number of electrons '
              'included). A value of 0.5 gives ten times the current per 118 millivolts.'),
    Param('alpha_c', 'float', 0.5, label='Cathodic transfer coefficient', unit='1', min=0.0, min_exclusive=True,
          help='alpha_c in exp(-alpha_c F s / (R T)), the electrons of the reaction included.',
          tip='How strongly the overpotential speeds up the cathodic direction (deposition), usually 0.5 to 2.'),
    Param('temperature', 'float', 298.15, label='Temperature', unit='K', min=0.0, min_exclusive=True,
          help='T of the kinetics, a constant (not read from a heat physics; sigma_dc of the electrolyte may follow '
               'one).',
          tip='Temperature of the reaction, 298.15 kelvin for room temperature.'),
    Param('limiting_current_density', 'float', 0.0, label='Limiting current density', unit='A/m^2', min=0.0,
          help='i_lim > 0: i = k / (1 + |k| / i_lim) of the kinetics k, so |i| stays below it (a rising curve; a '
               'constant limit for the supply of ions, no concentration field). 0: none.',
          tip='Largest current per area the supply of ions to the surface allows; 0 for no limit.'),
    Param('film_resistance', 'float', 0.0, label='Film resistance', unit='Ohm m^2', min=0.0,
          help='R_f of a film on the electrode in series with the reaction: eta = s + R_f i. 0: none.',
          tip='Resistance times area of a film on the electrode, for example an oxide; 0 for none.'),
)
_KINETICS_PARAMS = ('exchange_current_density', 'alpha_a', 'alpha_c', 'temperature', 'limiting_current_density',
                    'film_resistance')


def enabled_reactions(physics_spec) -> list:
    return [feature for feature in physics_spec.features
            if feature.enabled and feature.type == ELECTRODE_REACTION_FEATURE]


def _drive(feature) -> str:
    return (feature.params.get('drive') if isinstance(feature.params, dict) else None) or 'voltage'


def reaction_anchors(feature) -> bool:
    """An enabled electrode_reaction with drive voltage: it fixes the potential level."""
    return feature.enabled and feature.type == ELECTRODE_REACTION_FEATURE and _drive(feature) == 'voltage'


# ---- application (worker thread) and result ----
def _apply(ctx, solver, feature_spec, values, selection):
    """solver.add_electrode_reaction on the outer faces and the outlines of the selected objects (solid electrodes:
    their elements leave the solve); voltage / current / equilibrium_potential follow a reused sweep build."""
    add = getattr(solver, 'add_electrode_reaction', None)
    label = f"{ELECTRODE_REACTION_FEATURE} '{feature_spec.name}'"
    if add is None or ctx.domain.grid_kind not in GRIDS:
        raise ValueError(f'{label} needs a triangle or tetrahedron mesh')
    facets = body = None
    if selection.objects:
        outline = ctx.boundary_edges if ctx.domain.grid_kind == TRIANGLE_MESH else ctx.boundary_faces
        facets, body = outline(selection.objects), ctx.domain_mask(selection.objects)
    reaction = add(ElectrodeReaction(
        feature_spec.name,
        ReactionKinetics(values['kinetics'], branch=values['tafel_branch'],
                         **{name: float(values[name]) for name in _KINETICS_PARAMS}),
        drive=values['drive'], voltage=values['voltage'], target=values['current'],
        equilibrium_potential=values['equilibrium_potential'], faces=tuple(selection.outer_faces), facets=facets,
        body=body))

    def follow(voltage, current, equilibrium_potential):
        solver.set_electrode_values(reaction, voltage, current, equilibrium_potential)

    ctx.follow_parameters(feature_spec.params, values, ('voltage', 'current', 'equilibrium_potential'), follow, solver,
                          label)
    return reaction


def _result(session, solver, reaction, feature_spec, options):
    """The electrode totals of the last solve as a one-row table."""
    results = solver.electrode_results(reaction)
    units = (solver.flux_unit, 'V', 'V', 'A/m^2', 'A/m^2', 'W/m' if solver.flux_unit == 'A/m' else 'W')
    return {'kind': 'table', 'columns': ['feature', *RESULT_KEYS], 'units': ['', *units],
            'rows': [[reaction.name, *(results[key] for key in RESULT_KEYS)]], **results}


# ---- validation ----
def _entities(spec, selection) -> set:
    try:
        return set(expand_entities(spec, selection))
    except (ValueError, KeyError, TypeError):   # reported by the selection checks
        return set()


def _issues(vctx, physics_spec, feature_spec, values):
    """validate hook: another condition on the same face / object, mirror planes, infinite elements, an antiperiodic
    cut, a field-dependent sigma_dc, a conductance matrix, a prescribed current the kinetics cannot carry in sign, a
    single-precision linear solver (warning). Backstops: electrode_reactions.ElectrodeNewton."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    entities = _entities(vctx.spec, feature_spec.selection)
    faces = entities & set(FACES_3D)
    objects = entities - faces
    for feature, others in enabled_feature_entities(vctx, physics_spec, _FACE_FEATURES | _OBJECT_FEATURES
                                                    | {ELECTRODE_REACTION_FEATURE}):
        if feature.name == feature_spec.name:
            continue
        both = feature.type == ELECTRODE_REACTION_FEATURE
        shared = ((faces if both or feature.type in _FACE_FEATURES else set())
                  | (objects if both or feature.type in _OBJECT_FEATURES else set())) & set(others)
        if shared:
            hint = ' (a film on an electrode is its film_resistance)' if feature.type == 'contact_layer' else ''
            issues.append(Issue('error', path, f"{', '.join(sorted(shared))} also belongs to {feature.type} "
                                               f"'{feature.name}': an electrode surface takes one condition{hint}"))
    planes = sorted(faces & set(mirror_faces(vctx.spec)))
    if planes:
        issues.append(Issue('error', path, f"{', '.join(planes)} is a mirror plane of the model: no current crosses "
                                           'it, so it is no electrode surface'))
    if has_infinite_elements(physics_spec):
        issues.append(Issue('error', path, 'an electrode reaction beside infinite_elements is not supported (its '
                                           'surface term is not mapped with the layer): use a bem_exterior feature or '
                                           'a larger domain'))
    if antiperiodic_cut(vctx, physics_spec):
        issues.append(Issue('error', path, 'an electrode reaction with an antiperiodic condition is not supported: V '
                                           '-> -V does not solve the neighbouring cell'))
    laws = [material.name for material, law in field_laws(vctx.spec, vctx.registry, physics_spec.name) if law.solved]
    if laws:
        issues.append(Issue('error', path, 'an electrode reaction beside a material whose sigma_dc depends on the '
                                           f"field ({', '.join(laws)}) is not supported (two nested nonlinear solves): "
                                           'use a constant sigma_dc'))
    if physics_spec.features and enabled_reactions(physics_spec)[:1] == [feature_spec]:   # once per physics
        matrix = MATRIX_FEATURES['currents']
        issues.extend(Issue('error', feature_path(physics_spec, feature),
                            f'a {matrix.replace("_", " ")} needs electrodes without a reaction ({feature_spec.name} '
                            'has one): current and voltage are not proportional')
                      for feature in physics_spec.features if feature.enabled and feature.type == matrix)
        if validated_linear_precision(vctx, physics_spec) == 'float32':
            issues.append(Issue('warning', path, 'electrode reactions with a single-precision linear solver: the '
                                                 'iteration stalls near 1e-7 of the largest potential, above the '
                                                 'default reaction_tolerance; use double precision'))
    if values and values['drive'] == 'current' and values['kinetics'] == 'tafel':
        sign = 1.0 if values['tafel_branch'] == 'anodic' else -1.0
        current = values['current']
        if isinstance(current, (int, float)) and math.isfinite(current) and not sign * current > 0.0:
            issues.append(Issue('error', path, f"the {values['tafel_branch']} Tafel branch carries only currents "
                                               f"{'> 0' if sign > 0.0 else '< 0'}, not {current:.6g}: change the "
                                               'direction or use butler_volmer'))
    return issues


# ---- estimates ----
_TRACE_DOFS = {TRIANGLE_MESH: 3, TETRAHEDRON_MESH: 6}    # P2 trace dofs per facet (the upper figure)
_POINTS = {TRIANGLE_MESH: 4, TETRAHEDRON_MESH: 12}       # P2 points per facet
_POINT_ARRAYS = 16   # float64 per point: weights, linearisation (4), density and the temporaries of one round


def _memory_estimate(values, n_selected_cells, mesh):
    """Host: the facets and trace dofs (int64), the point arrays and blocks of a round (float64), the tangent matrix
    (CSR); P2 upper figures, facets guessed (definition_contact_layers.facet_guess)."""
    mesh_kind = getattr(mesh, 'kind', TRIANGLE_MESH)
    facets = facet_guess(n_selected_cells, mesh)
    n, points = _TRACE_DOFS.get(mesh_kind, 3), _POINTS.get(mesh_kind, 4)
    return MemoryEstimate.from_items(host_items=(
        ('electrode facets and trace dofs (int64)', (4 + 2 * n) * INT64_BYTES * facets),
        ('electrode reaction points and tangent blocks (float64)',
         (_POINT_ARRAYS * points + n * n) * FLOAT64_BYTES * facets),
        ('electrode reaction matrix (float64 CSR)', FLOAT64_CSR_ENTRY_BYTES * n * n * facets)))


def reaction_time_gap(physics_spec) -> str:
    """The not-estimated entry of the time estimate ('' without a reaction)."""
    if not enabled_reactions(physics_spec):
        return ''
    driven = sum(1 for feature in enabled_reactions(physics_spec) if _drive(feature) == 'current')
    extra = f' and {driven + 1} more solves' if driven else ''
    return f'electrode reaction Newton iterations (one assembly, factorisation and solve{extra} each; priced as one)'


# ---- scalars ----
def reaction_scalar_names(physics_spec) -> list:
    """Scalar names of the enabled reactions (ElectrodeReactionMixin._electrode_scalars)."""
    names = []
    for feature in enabled_reactions(physics_spec):
        voltage = (DRIVE_VOLTAGE_PREFIX,) if _drive(feature) == 'current' else ()
        prefixes = (HELD_SCALAR_PREFIXES['currents'], *voltage, *REACTION_SCALAR_PREFIXES)
        names.extend(f'{prefix}{feature.name}' for prefix in prefixes)
    return names


SCALARS_HELP = (
    ' Per enabled electrode_reaction: current_<feature> (A/m; axisymmetric and 3D: A; > 0 into the electrolyte; the '
    'currents of all electrodes, voltages and terminals add up to minus the injected sources), overpotential_<feature> '
    '(V, area mean of V_m - V - E_eq), mean_current_density_<feature> and max_current_density_<feature> (A/m^2, signed '
    'area mean and largest magnitude), activation_loss_<feature> (W/m; axisymmetric and 3D: W; int i eta dS, the heat '
    'of the reaction and its film, not in q_joule), and voltage_<feature> (V) with drive current.')


# ---- solve method ----
_LAW_EQUATION = (r' \\ \sigma \frac{\partial V}{\partial n} &= i\left( \eta \right), \quad \eta = V_{\text{met}} - V - '
                 r'E_{\text{eq}}')
_LAW_SYMBOLS = (('i', 'current density from an electrode into the electrolyte, given by the kinetics of its reaction'),
                (r'\eta', 'overpotential, which drives the reaction'),
                (r'V_{\text{met}}', 'potential of the metal of the electrode'),
                (r'E_{\text{eq}}', 'equilibrium potential of the reaction'))


def reaction_method_words(words) -> tuple:
    """(equation, symbols) of `words` (fem.diffusion.DiffusionWords) with the law of the electrodes."""
    return words.equation + _LAW_EQUATION, words.symbols + _LAW_SYMBOLS


def reaction_repeat(physics_spec, settings_values) -> tuple:
    """The 'repeat' step (title, text, teaching fields) of the Newton iteration."""
    driven = any(_drive(feature) == 'current' for feature in enabled_reactions(physics_spec))
    text = ('The current of an electrode grows exponentially with its overpotential: each round replaces the curve by '
            'its tangent at the last overpotential, rebuilds the matrix and solves again, until a round changes every '
            f"overpotential by less than {float(settings_values['reaction_tolerance']):.3g} of its thermal voltage (at "
            f"most {int(settings_values['reaction_max_iterations'])} rounds). Where the exponential outgrows its "
            'tangent, the next overpotential is the one that carries the solved current: a logarithmic step.')
    if driven:
        text += (' The potential of an electrode with a given total current is solved with every round (one more solve '
                 'per such electrode).')
    return ('Repeat until the electrode reactions settle (damped Newton)', text, dict(
        equation=(r'\sigma \frac{\partial V}{\partial n} &= i\left( \eta_{k} \right) + g_{k} \left( \eta - \eta_{k} '
                  r'\right), \quad g_{k} = \frac{\partial i}{\partial \eta}\left( \eta_{k} \right)'),
        symbols=((r'\eta_{k}', 'overpotential after round k'),
                 ('g_{k}', 'slope of the current density at that overpotential: it is added to the matrix'),
                 (r'\eta', 'overpotential of the present round')),
        diagram='newton'))


# ---- the feature ----
_SUMMARY = ('An electrode in an electrolyte: the current through its surface follows the speed of the reaction there '
            '(Butler-Volmer, Tafel or linear). Give the electrode a voltage or a total current.')
_DESCRIPTION = (
    'Electrode surface of an electrolyte (secondary current distribution): the electrolyte is an ohmic conductor '
    '(sigma_dc) and the current density from the electrode into it is i(eta) at the overpotential eta = V_m - V - E_eq '
    '(V_m metal potential, V the solved electrolyte potential at the surface, E_eq equilibrium potential); i > 0 is '
    'anodic (current into the electrolyte), i < 0 cathodic. i follows the kinetics, an optional limiting current '
    'density and an optional series film resistance; it always rises with eta, so the solution is unique. Outer faces: '
    'the electrolyte inside the window touches the electrode there. Objects: solid electrodes: their outline toward '
    'the conducting elements is the surface, their own elements leave the solve (an ideal conductor whatever its '
    'material: V = V_m, E = J = 0 there). Every enabled reaction with drive voltage fixes the potential level. '
    'Triangles and tetrahedra, linear and quadratic elements; Newton iteration (settings reaction_tolerance, '
    'reaction_max_iterations; counters nonlinear_iterations). The mesh must resolve the electrode edges, where i '
    'concentrates over about the length sigma_dc d(eta)/di. '
    "Result 'table': [feature, current, voltage, overpotential, mean_current_density, max_current_density, "
    'activation_loss] of the last solve (also scalar outputs); scripts read the profile along the surface from '
    'solver.electrode_profile(name) -> (facet centres, current density per facet). Deposition speed = |i| M / (z F '
    'rho) (molar mass M, z electrons per ion, density rho). The activation loss is not part of q_joule. Not included: '
    'transport and depletion of species (concentration-dependent kinetics, the tertiary distribution; '
    'limiting_current_density is a constant), double-layer capacitance (electric_currents_ac / _transient have no '
    'reaction), porous electrodes, reaction entropy heat. Errors: rectangular cells, a face or object that already '
    'has a voltage, terminal, current_density, contact_layer, periodic_condition or bem_exterior, mirror planes as '
    'electrode (an electrode crossing one is fine: totals x 2 per plane), infinite_elements, antiperiodic conditions, '
    'a field-dependent sigma_dc, a conductance_matrix, optimization studies.')


def electrode_reaction_feature() -> FeatureType:
    """The 'electrode_reaction' FeatureType of electric_currents."""
    return FeatureType(ELECTRODE_REACTION_FEATURE, 'Electrode reaction', 'boundary_condition', 'boundary',
                       params=_PARAMS, result_kind='table', summary=_SUMMARY, description=_DESCRIPTION, apply=_apply,
                       result=_result, validate=_issues, memory_estimate=_memory_estimate, grids=GRIDS)


__all__ = ('ELECTRODE_REACTION_FEATURE', 'REACTION_SETTINGS', 'SCALARS_HELP', 'electrode_reaction_feature',
           'enabled_reactions', 'reaction_anchors', 'reaction_method_words', 'reaction_repeat',
           'reaction_scalar_names', 'reaction_time_gap')
