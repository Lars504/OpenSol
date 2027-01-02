"""Model-layer definition of 'species_transport' (dissolved molecules and ions: diffusion, flow, drift, reactions):
settings, features, validation, memory / time estimates and the self-test loader. Loaded lazily by the registry
(physics/species/__init__.py must not import it)."""
import math

import numpy as np

from ...core import time_estimate as te
from ...core.constants import FACES, FARADAY, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT32_BYTES, FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, solver_item
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof, window_face_edges
from ...model.definition_helpers import (AXISYMMETRIC_SPACE_SETTINGS, axisymmetric_issues, coupling_target,
                                         enabled_feature_entities, geometry_param, is_axisymmetric,
                                         linear_solver_cudss, numpy_calls, time_following_values,
                                         validate_points_inside)
from ...model.expressions import Expression, ExpressionError, compile_expression, evaluate_scalar
from ...model.schema import (STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param, PhysicsType,
                             feature_path)
from ...model.varied_values import stays_idle
from ...solvers.direct_estimates import mesh_superlu_bytes
from ...solvers.host_direct import HOST_DIRECT_DOUBLE_BACK_ENDS
from ...solvers.roles import SolverRole
from .records import (AMOUNT, BINDING_UNITS, MEAN_CONCENTRATION, OCCUPANCY, AmountRecord, BindingRecord,
                      InflowRecord, PointRecord)
from .renderer import ALL_FIELD_INFOS, MAX_SPECIES
from .solver import CURRENT_SLOT, POTENTIAL_SLOT, VELOCITY_SLOT, SpeciesPhysics
from .terms import (BOUNDARY, FIRST_ORDER, KINETICS, PRODUCTION, SATURATING, SECOND_ORDER, ConstantTerm,
                    ElectrodeFlux, Reaction, SurfaceBinding, SurfaceReaction)

TYPE_NAME = 'species_transport'
SPECIES_FEATURE, CONCENTRATION_FEATURE, OUTFLOW_FEATURE = 'species', 'concentration', 'outflow'
VELOCITY_FEATURE, POTENTIAL_FEATURE = 'velocity', 'electric_potential'
REACTION_FEATURE, SURFACE_REACTION_FEATURE = 'reaction', 'surface_reaction'
BINDING_FEATURE, ELECTRODE_FEATURE = 'surface_binding', 'electrode_flux'
COUPLED, GIVEN = 'coupled', 'given'   # current_source of electrode_flux
ELECTRODE_COUPLING = 'currents_species_electrode'   # = coupling.definitions_species
_GRIDS = (TRIANGLE_MESH,)
_LINEAR_ROLE = SolverRole('general', 'sparse_direct', precisions=('double',),
                          setting_choices={'back_end': ('auto', 'scipy_splu', 'cudss') + HOST_DIRECT_DOUBLE_BACK_ENDS})

# ---- settings ----
_SETTINGS = (
    geometry_param('2D transport per metre of depth (amounts in mol/m)',
                   '(r, z) transport, all amounts and flows of the whole ring (mol, mol/s); u_x is the radial and u_y '
                   'the axial velocity',
                   'amounts are per metre of depth.', 'Amounts are those of the whole ring.'),
    Param('n_species', 'int', 1, label='Number of species', min=1, max=MAX_SPECIES,
          help='Dilute species solved together, numbered from 1; each needs a species feature.',
          tip='How many different molecules or ions are dissolved. They only meet through reactions.'),
    Param('temperature', 'float', 298.15, label='Temperature', unit='K', min=0.0, min_exclusive=True,
          help='Uniform T of V_T = R T / F in the drift z D / V_T grad phi; read by charged species only.',
          tip='Temperature of the liquid or gas. It only matters for ions in an electric potential.'),
    Param('time_step', 'float', 1.0, label='Time step', unit='s', min=0.0, min_exclusive=True,
          help='Longest implicit-Euler step (dt_limit) in time_dependent studies: first order in time, stable at any '
               'length. The study runs whole steps of its shortest dt_limit: choose a divisor of its duration.',
          tip='Longest time step. Halve it to see whether the result still changes.'),
    Param('tolerance', 'float', 1e-8, label='Newton tolerance', min=0.0, min_exclusive=True, max=1e-2,
          help='Largest change of the last Newton step relative to the largest concentration of each species; used '
               'with second-order or saturating reactions and surface binding, else one linear solve is exact.',
          tip='When the repeated solves of a nonlinear step stop. Rarely needs a change.'),
    Param('max_iterations', 'int', 25, label='Newton iterations', min=1, max=1000,
          help='Newton iterations per step above which the run stops with an error.',
          tip='Most repeated solves per time step before the run gives up.'),
)


def _species_param(name='species', label='Species', default=1, optional=False, help_text='Number of the species.',
                   tip='Which species, by its number.'):
    return Param(name, 'int', default, label=label, min=1, max=MAX_SPECIES, optional=optional, help=help_text, tip=tip)


_SPECIES_PARAM = _species_param()

# ---- values at mesh nodes ----


def _at_mesh_points(ctx, value, mask, what) -> np.ndarray:
    """(n_points,) values of a number or an expression of x, y at the mesh nodes; those of the masked elements must be
    finite."""
    points = ctx.domain.mesh.points
    if not isinstance(value, (str, Expression)):
        return np.full(len(points), float(evaluate_scalar(value, ctx.parameters)))
    names = {**ctx.parameters, 'x': points[:, 0], 'y': points[:, 1]}
    values = np.broadcast_to(np.asarray(compile_expression(value).evaluate(names), dtype=np.float64), (len(points),))
    if not np.isfinite(values[np.unique(ctx.domain.mesh.triangles[mask])]).all():
        raise ExpressionError(f'{what}: not finite at every mesh node of its region')
    return np.array(values)


def _facets(ctx, selection) -> np.ndarray:
    """Sorted mesh edges of outer faces and object outlines."""
    edges = [window_face_edges(ctx.domain.mesh, face) for face in selection.outer_faces]
    if selection.objects:
        edges.append(ctx.boundary_edges(selection.objects))
    return np.unique(np.concatenate(edges)).astype(np.int64)


def _host_mask(ctx, selection) -> np.ndarray:
    from ...core.backend import to_host
    return np.asarray(to_host(ctx.domain_mask(selection.entities)), dtype=bool)


def _whole(solver) -> bool:
    return solver.axisymmetric


def _follow(ctx, solver, feature_spec, value, setter, param=None) -> None:
    ctx.follow_time(value, setter, solver, f"{feature_spec.type} '{feature_spec.name}'", bounds_param=param)


# ---- domain features ----
def _apply_species(ctx, solver, feature_spec, values, selection):
    mask = _host_mask(ctx, selection)
    initial = _at_mesh_points(ctx, values['initial_concentration'], mask,
                              f"'{feature_spec.name}' initial_concentration")
    corners = initial[ctx.domain.mesh.triangles]
    if (corners[mask] < 0.0).any():
        raise ValueError(f"species '{feature_spec.name}': the start concentration must be >= 0")
    solver.add_species(feature_spec.name, values['species'] - 1, mask,
                       ctx.eval_field(values['diffusivity'], mask=ctx.domain_mask(selection.entities)),
                       values['charge_number'], corners)


def _apply_velocity(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.set_velocity(mask, [ctx.eval_field(values[name], mask=mask) for name in ('u_x', 'u_y')])


def _apply_potential(ctx, solver, feature_spec, values, selection):
    mask = _host_mask(ctx, selection)
    potential = _at_mesh_points(ctx, values['potential'], mask, f"'{feature_spec.name}' potential")
    nodes = np.unique(ctx.domain.mesh.triangles[mask])
    total = solver.potential.copy()
    total[nodes] = potential[nodes]
    solver.set_potential(total)


def _apply_source(ctx, solver, feature_spec, values, selection):
    term = solver.add_term(ConstantTerm(feature_spec.name, values['species'] - 1, PRODUCTION,
                                        mask=_host_mask(ctx, selection)))
    _follow(ctx, solver, feature_spec, values['rate'], lambda rate: solver.set_rate(term, rate))


def _reaction_parts(values) -> tuple:
    """(reactant species indices, {species index: number made (> 0) or used (< 0) per event}, rate constants) of a
    reaction feature; ValueError for an incomplete one."""
    kinetics = values['kinetics']
    reactants = [values['reactant'] - 1]
    if kinetics == SECOND_ORDER:
        if values['second_reactant'] is None:
            raise ValueError('a second-order reaction needs second_reactant (the same number for 2 A)')
        reactants.append(values['second_reactant'] - 1)
    changes = {index: values[f'change_{index + 1}'] for index in range(MAX_SPECIES)}
    for index in changes:
        if changes[index] is None:
            changes[index] = -float(reactants.count(index))
    changes = {index: change for index, change in changes.items() if change != 0.0}
    if not changes:
        raise ValueError('the reaction changes no species: set a change')
    names = {FIRST_ORDER: ('rate_first',), SECOND_ORDER: ('rate_second',),
             SATURATING: ('largest_rate', 'half_concentration')}[kinetics]
    missing = [name for name in names if values[name] is None]
    if missing:
        raise ValueError(f"{kinetics} kinetics need {' and '.join(missing)}")
    return reactants, changes, tuple(values[name] for name in names)


def _apply_reaction(ctx, solver, feature_spec, values, selection):
    reactants, changes, constants = _reaction_parts(values)
    solver.add_term(Reaction(feature_spec.name, values['kinetics'], reactants, changes, constants,
                             _host_mask(ctx, selection)))


# ---- boundary features ----
def _apply_concentration(ctx, solver, feature_spec, values, selection):
    held = solver.add_held(feature_spec.name, values['species'] - 1, _facets(ctx, selection))
    _follow(ctx, solver, feature_spec, values['concentration'], lambda value: solver.set_held(held, value),
            _CONCENTRATION_PARAM)
    return solver.add_record(InflowRecord(feature_spec.name, (held.species,), _whole(solver)))


def _apply_outflow(ctx, solver, feature_spec, values, selection):
    species = range(solver.n_species) if values['species'] is None else (values['species'] - 1,)
    outflow = solver.add_outflow(feature_spec.name, species, _facets(ctx, selection))
    return solver.add_record(InflowRecord(feature_spec.name, outflow.species, _whole(solver)))


def _apply_flux(ctx, solver, feature_spec, values, selection):
    term = solver.add_term(ConstantTerm(feature_spec.name, values['species'] - 1, BOUNDARY,
                                        facets=_facets(ctx, selection)))
    _follow(ctx, solver, feature_spec, values['inward_flux'], lambda rate: solver.set_rate(term, rate))
    return solver.add_record(InflowRecord(feature_spec.name, term.species, _whole(solver)))


def _apply_electrode_flux(ctx, solver, feature_spec, values, selection):
    coupled = values['current_source'] == COUPLED
    term = solver.add_term(ElectrodeFlux(feature_spec.name, values['species'] - 1,
                                         values['molecules'] / (values['electrons'] * FARADAY),
                                         _facets(ctx, selection), coupled))
    if not coupled:
        _follow(ctx, solver, feature_spec, values['current_density'],
                lambda density: solver.set_electrode_density(term, density))
    return solver.add_record(InflowRecord(feature_spec.name, term.species, _whole(solver)))


def _apply_surface_reaction(ctx, solver, feature_spec, values, selection):
    product = None if values['product'] is None else values['product'] - 1
    term = solver.add_term(SurfaceReaction(feature_spec.name, values['species'] - 1, product, _facets(ctx, selection)))
    _follow(ctx, solver, feature_spec, values['forward_rate'], term.set_forward, _FORWARD_PARAM)
    if product is not None:
        _follow(ctx, solver, feature_spec, values['backward_rate'], term.set_backward, _BACKWARD_PARAM)
    return solver.add_record(InflowRecord(feature_spec.name, term.species, _whole(solver)))


def _apply_binding(ctx, solver, feature_spec, values, selection):
    term = solver.add_term(SurfaceBinding(feature_spec.name, values['species'] - 1, values['association_rate'],
                                          values['dissociation_rate'], values['site_density'],
                                          values['initial_occupancy'], _facets(ctx, selection)))
    return solver.add_record(BindingRecord(feature_spec.name, term, values['quantity'], _whole(solver)))


# ---- records ----
def _apply_probe(ctx, solver, feature_spec, values, selection):
    if len(selection.objects) != 1:
        raise ValueError(f"concentration_probe '{feature_spec.name}' needs exactly one point object")
    return solver.add_record(PointRecord(feature_spec.name, values['species'] - 1,
                                         ctx.point_node(selection.objects[0])))


def _apply_amount(ctx, solver, feature_spec, values, selection):
    return solver.add_record(AmountRecord(feature_spec.name, values['species'] - 1, _host_mask(ctx, selection),
                                          values['quantity'], _whole(solver)))


def _record_result(session, solver, record, feature_spec, options):
    return record.result()


# ---- feature validation ----
def _validate_reaction(vctx, physics_spec, feature_spec, values):
    try:
        _reaction_parts(values)
    except ValueError as error:
        return [Issue('error', feature_path(physics_spec, feature_spec), str(error))]
    return []


def _validate_surface_reaction(vctx, physics_spec, feature_spec, values):
    path, issues = feature_path(physics_spec, feature_spec), []
    if values['product'] == values['species']:
        issues.append(Issue('error', path, 'the product must be another species than the one used up (leave it empty '
                                           'when no product is followed)'))
    if values['product'] is None and values['backward_rate'] != 0.0:
        issues.append(Issue('error', path, 'a backward rate needs a product: it is the rate at which the product turns '
                                           'back'))
    return issues


def _validate_electrode_flux(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    if values['molecules'] == 0.0:
        return [Issue('error', path, 'molecules is 0: the electrode reaction neither makes nor uses up the species')]
    if values['current_source'] == GIVEN:
        return [] if values['current_density'] is not None else [
            Issue('error', path, 'give the current density at the electrode, or take it from an electric currents '
                                 'physics (current_source)')]
    if CURRENT_SLOT not in _written_slots(vctx, physics_spec):
        return [Issue('error', path, 'the current density comes from an electric currents physics, but no coupling '
                                     f'brings it: add {ELECTRODE_COUPLING}')]
    return []


def _validate_binding(vctx, physics_spec, feature_spec, values):
    if vctx.study_type != TIME_DEPENDENT_STUDY and values['dissociation_rate'] == 0.0:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      'without dissociation the surface fills up completely: there is no other steady state. Give a '
                      'dissociation_rate or use a time_dependent study')]
    return []


# ---- params ----
_CONCENTRATION_PARAM = Param(
    'concentration', 'float', None, label='Concentration', unit='mol/m^3', min=0.0, time_dependent=True,
    help='Held value c [mol/m^3] (1 mol/m^3 = 1 mmol/L); may use the time t: the value at the start of a time step '
         'holds over it.',
    tip='Concentration at this surface. 1 mol/m^3 is 1 millimole per litre. It may change with the time t, for example '
        'an injected pulse.')
_FORWARD_PARAM = Param(
    'forward_rate', 'float', None, label='Forward rate', unit='m/s', min=0.0, time_dependent=True,
    help='k_f of J = k_f c - k_b c_product [mol/(m^2 s)]; may use t.',
    tip='How fast molecules at the surface react, as a speed: flux divided by the concentration at the surface.')
_BACKWARD_PARAM = Param(
    'backward_rate', 'float', 0.0, label='Backward rate', unit='m/s', min=0.0, time_dependent=True,
    help='k_b of J = k_f c - k_b c_product; needs a product; may use t.',
    tip='How fast the product turns back. 0: the reaction goes one way.')
_FLUX_RESULT = ("Result: amount per time entering the solution there ('values' = inflow of the first species; < 0 "
                'leaving), the mean over the last time step; one extra key inflow_k per further species.')
_CHANGE_PARAMS = tuple(
    Param(f'change_{number}', 'float', None, label=f'Change of species {number}', optional=True,
          help=f'Molecules of species {number} made (> 0) or used up (< 0) per reaction event; empty: -1 for every '
               'time it is a reactant, else 0.',
          tip='Molecules made per reaction event, negative when used up. Empty: each reactant loses one, nothing else '
              'changes.')
    for number in range(1, MAX_SPECIES + 1))

_FEATURES = (
    FeatureType(SPECIES_FEATURE, 'Species in a material', 'domain_condition', 'domain',
                params=(_SPECIES_PARAM,
                        Param('diffusivity', 'float', None, label='Diffusivity', unit='m^2/s', min=0.0,
                              min_exclusive=True, field_dependent=True,
                              help='D [m^2/s] in the selected bodies, isotropic; may use x, y.',
                              tip='How fast the species spreads by diffusion. Small molecules in water: about 1e-9 '
                                  'm^2/s, proteins about ten times less.'),
                        Param('charge_number', 'float', 0.0, label='Charge number',
                              help='z of the drift -z D / V_T c grad phi (Einstein relation); one value per species.',
                              tip='Charge in units of the elementary charge, e.g. +1 for sodium ions, -1 for '
                                  'chloride. 0 for neutral molecules.'),
                        Param('initial_concentration', 'float', 0.0, label='Start concentration', unit='mol/m^3',
                              field_dependent=True,
                              help='c at t = 0 [mol/m^3], may use x, y; where two bodies meet a node takes their '
                                   'volume mean. Stationary: only the start of a nonlinear solve.',
                              tip='Concentration before the run starts. 1 mol/m^3 is 1 millimole per litre.')),
                summary='Lets a species into the selected bodies, with its diffusivity, charge and start '
                        'concentration. Bodies without it are impermeable walls.',
                description='Defines where a species can be. Several features of one species give bodies their own '
                            'diffusivity (the later one wins where they overlap); the concentration is continuous '
                            'between them (no partition coefficient). Every surface of that region is sealed until a '
                            'boundary feature opens it, which is also the condition of a symmetry plane.',
                apply=_apply_species, grids=_GRIDS),
    FeatureType(VELOCITY_FEATURE, 'Flow velocity', 'domain_condition', 'domain',
                params=(Param('u_x', 'float', 0.0, label='Velocity along x (r)', unit='m/s', field_dependent=True,
                              help='Velocity component along x (axisymmetric: r) [m/s], may use x, y; taken at the '
                                   'element centroids.',
                              tip='Speed of the liquid or gas to the right. May depend on x and y.'),
                        Param('u_y', 'float', 0.0, label='Velocity along y (z)', unit='m/s', field_dependent=True,
                              help='Velocity component along y (axisymmetric: z) [m/s], may use x, y; taken at the '
                                   'element centroids.',
                              tip='Upward speed of the liquid or gas. May depend on x and y.')),
                summary='Prescribes the velocity of the liquid or gas that carries the species.',
                description='One velocity for all species; elements without it stand still. The flow must conserve '
                            'volume and may leave or enter only through surfaces with a held concentration or an '
                            'outflow: the smallest correction that makes it so in every node box is applied and '
                            'reported (scalar velocity_correction, a warning above 5 %).',
                apply=_apply_velocity, grids=_GRIDS),
    FeatureType(POTENTIAL_FEATURE, 'Electric potential', 'domain_condition', 'domain',
                params=(Param('potential', 'float', 0.0, label='Electric potential', unit='V', field_dependent=True,
                              help='phi [V] at the mesh nodes of the selected bodies, may use x, y.',
                              tip='Voltage in the liquid that pulls on ions. Usually an expression of x and y.'),),
                summary='Prescribes the electric potential that moves charged species.',
                description='Nodal values phi of the drift -z D / V_T c grad phi; later features win; nodes without '
                            'one are at 0 V. The charge of the species does not change the potential.',
                apply=_apply_potential, grids=_GRIDS),
    FeatureType('source', 'Source', 'source', 'domain',
                params=(_SPECIES_PARAM,
                        Param('rate', 'float', None, label='Production rate', unit='mol/(m^3 s)', time_dependent=True,
                              help='R [mol/(m^3 s)] that does not depend on the concentration; < 0 a sink, which can '
                                   'drive the concentration below 0 (reported); may use t.',
                              tip='Amount made per volume and time. For something that is used up, use a reaction: a '
                                  'fixed sink can take more than there is.')),
                summary='Makes (or removes) a species at a fixed rate in the selected bodies.',
                description='Zero-order source R.', apply=_apply_source, grids=_GRIDS),
    FeatureType(REACTION_FEATURE, 'Reaction', 'source', 'domain',
                params=(Param('kinetics', 'choice', FIRST_ORDER, label='Rate law', choices=KINETICS,
                              choice_labels=((FIRST_ORDER, 'First order: k c'),
                                             (SECOND_ORDER, 'Second order: k c1 c2'),
                                             (SATURATING, 'Saturating (enzyme): r_max c / (K + c)')),
                              help='Rate r [mol/(m^3 s)]: first_order k c_A; second_order k c_A c_B; saturating '
                                   '(Michaelis-Menten) r_max c_A / (K + c_A).',
                              tip='How the reaction rate depends on the concentrations.'),
                        _species_param('reactant', 'Reactant', help_text='Species A of the rate law.',
                                       tip='Species whose concentration sets the rate.'),
                        Param('second_reactant', 'int', None, label='Second reactant', min=1, max=MAX_SPECIES,
                              optional=True, visible_if=(('kinetics', (SECOND_ORDER,)),),
                              help='Species B of the second-order rate; the same number as A for 2 A.',
                              tip='The other reactant.'),
                        Param('rate_first', 'float', None, label='Rate constant', unit='1/s', min=0.0, optional=True,
                              visible_if=(('kinetics', (FIRST_ORDER,)),), help='k of r = k c_A.',
                              tip='Share of the molecules that react per second.'),
                        Param('rate_second', 'float', None, label='Rate constant', unit='m^3/(mol s)', min=0.0,
                              optional=True, visible_if=(('kinetics', (SECOND_ORDER,)),),
                              help='k of r = k c_A c_B; 1 L/(mol s) = 1e-3 m^3/(mol s).',
                              tip='Rate constant per concentration. A value in L/(mol s) is divided by 1000.'),
                        Param('largest_rate', 'float', None, label='Largest rate', unit='mol/(m^3 s)', min=0.0,
                              optional=True, visible_if=(('kinetics', (SATURATING,)),),
                              help='r_max = k_cat x enzyme concentration.',
                              tip='Rate at high concentration, when every enzyme molecule is busy.'),
                        Param('half_concentration', 'float', None, label='Half-rate concentration', unit='mol/m^3',
                              min=0.0, min_exclusive=True, optional=True, visible_if=(('kinetics', (SATURATING,)),),
                              help='K (Michaelis constant) [mol/m^3]: r = r_max / 2 at c = K.',
                              tip='Concentration at which the reaction runs at half its largest rate.'),
                        *_CHANGE_PARAMS),
                summary='A chemical reaction in the selected bodies that uses up and makes species.',
                description='Species k gains change_k x r. It runs in the selected bodies where its reactants can be; '
                            'every species it changes must have a diffusivity there. A reversible reaction is two '
                            'features. No heat of reaction, no volume change.',
                apply=_apply_reaction, validate=_validate_reaction, grids=_GRIDS),
    FeatureType(CONCENTRATION_FEATURE, 'Held concentration', 'boundary_condition', 'boundary',
                params=(_SPECIES_PARAM, _CONCENTRATION_PARAM), result_kind='timeseries',
                summary='Holds the concentration on a surface: an inlet, a large reservoir, or 0 at a surface that '
                        'takes up every molecule.',
                description='Outer faces, or the outline of a body the species is not in. The flow may enter and leave '
                            f'through it. {_FLUX_RESULT} With 0 and n electrons per molecule the current of a '
                            'transport-limited electrode is n F times the amount leaving.',
                apply=_apply_concentration, result=_record_result, grids=_GRIDS),
    FeatureType(OUTFLOW_FEATURE, 'Outflow', 'boundary_condition', 'boundary',
                params=(_species_param(default=None, optional=True, help_text='Number of the species; empty: all.',
                                       tip='Which species leaves here. Empty: every species.'),),
                result_kind='timeseries',
                summary='Surface through which the flow leaves and carries the species with it.',
                description='No diffusion across the surface; the flow takes the local concentration out, and ions '
                            'also leave where the electric field drives them out (none are pulled in). Flow that '
                            f'comes back in carries the local concentration. {_FLUX_RESULT}',
                apply=_apply_outflow, result=_record_result, grids=_GRIDS),
    FeatureType('flux', 'Inward flux', 'boundary_condition', 'boundary',
                params=(_SPECIES_PARAM,
                        Param('inward_flux', 'float', None, label='Inward flux', unit='mol/(m^2 s)',
                              time_dependent=True,
                              help='Total flux into the domain of the species [mol/(m^2 s)], < 0 out of it (can drive '
                                   'the concentration below 0, reported); may use t.',
                              tip='Amount entering per area and time. Negative: leaving.')),
                result_kind='timeseries',
                summary='Lets a given amount per area and time through a surface.',
                description=f'n . N = -inward_flux (n outward). {_FLUX_RESULT}',
                apply=_apply_flux, result=_record_result, grids=_GRIDS),
    FeatureType(SURFACE_REACTION_FEATURE, 'Surface reaction', 'boundary_condition', 'boundary',
                params=(_species_param(label='Species used up', help_text='Species A of the surface rate.',
                                       tip='Species that reacts at the surface.'),
                        Param('product', 'int', None, label='Product', min=1, max=MAX_SPECIES, optional=True,
                              help='Species B made there, one per A; empty: not followed.',
                              tip='Species made at the surface, one molecule for each one used up. Empty: it is not '
                                  'followed.'),
                        _FORWARD_PARAM, _BACKWARD_PARAM),
                result_kind='timeseries',
                summary='A surface that turns one species into another: a catalyst or an electrode with a finite '
                        'reaction speed.',
                description='J = k_f c_A - k_b c_B [mol/(m^2 s)] leaves A and enters B. An electrode with '
                            'Butler-Volmer kinetics has k_f, k_b = k_0 exp(-+ alpha n F (E - E_0) / (R T)); with E a '
                            f'function of t this gives a voltammogram, current = n F x the inflow. {_FLUX_RESULT}',
                apply=_apply_surface_reaction, result=_record_result, validate=_validate_surface_reaction,
                grids=_GRIDS),
    FeatureType(ELECTRODE_FEATURE, 'Electrode reaction flux', 'boundary_condition', 'boundary',
                params=(_SPECIES_PARAM,
                        Param('current_source', 'choice', GIVEN, label='Current density', choices=(GIVEN, COUPLED),
                              choice_labels=((GIVEN, 'Given value'), (COUPLED, 'From an electric currents physics')),
                              help='coupled: i per mesh edge of the electrode_reaction of electric_currents on the '
                                   f'same surface, by the coupling {ELECTRODE_COUPLING}.',
                              tip='Type the current density, or take it from the electrode reactions of an electric '
                                  'currents physics.'),
                        Param('current_density', 'float', None, label='Current density', unit='A/m^2', optional=True,
                              time_dependent=True, visible_if=(('current_source', (GIVEN,)),),
                              help='i from the electrode into the solution [A/m^2], > 0 anodic (oxidation), < 0 '
                                   'cathodic (reduction); may use t.',
                              tip='Current per area that flows from the electrode into the liquid. Negative at a '
                                  'cathode.'),
                        Param('electrons', 'float', 1.0, label='Electrons per reaction', min=0.0, min_exclusive=True,
                              help='n of N = s i / (n F).', tip='Electrons exchanged each time the reaction happens.'),
                        Param('molecules', 'float', 1.0, label='Molecules set free by oxidation',
                              help='s of N = s i / (n F): molecules of the species released per n electrons in the '
                                   'anodic direction; < 0: consumed by oxidation (released by reduction).',
                              tip='1 for the product of the oxidation, for example the metal ion of a dissolving '
                                  'electrode; -1 for the molecule that is oxidised. With a cathodic current both '
                                  'turn round.')),
                result_kind='timeseries',
                summary='Makes or uses up a species at an electrode in proportion to the electric current (Faraday).',
                description='N = s i / (n F) [mol/(m^2 s)] into the solution. The current does not depend on the '
                            'concentration here: one above the transport limit drives the concentration below 0 '
                            '(reported). For a rate that follows the concentration use a surface reaction, for the '
                            f'transport limit a held concentration of 0. {_FLUX_RESULT}',
                apply=_apply_electrode_flux, result=_record_result, validate=_validate_electrode_flux, grids=_GRIDS),
    FeatureType(BINDING_FEATURE, 'Surface binding', 'boundary_condition', 'boundary',
                params=(_SPECIES_PARAM,
                        Param('association_rate', 'float', None, label='Association rate constant',
                              unit='m^3/(mol s)', min=0.0, min_exclusive=True,
                              help='k_on of dG/dt = k_on c (G_max - G) - k_off G; 1 L/(mol s) = 1e-3 m^3/(mol s).',
                              tip='How fast molecules bind to free sites. A value in L/(mol s) (1/(M s)) is divided by '
                                  '1000.'),
                        Param('dissociation_rate', 'float', None, label='Dissociation rate constant', unit='1/s',
                              min=0.0, help='k_off [1/s]; the affinity (K_D) is k_off / k_on [mol/m^3].',
                              tip='Share of the bound molecules that come off per second. 0: they never do.'),
                        Param('site_density', 'float', None, label='Density of binding sites', unit='mol/m^2',
                              min=0.0, min_exclusive=True,
                              help='G_max [mol/m^2]; 1e12 sites per cm^2 = 1.66e-8 mol/m^2.',
                              tip='How many molecules a full surface holds. 1e12 per square centimetre are 1.66e-8 '
                                  'mol/m^2.'),
                        Param('initial_occupancy', 'float', 0.0, label='Start occupancy', min=0.0, max=1.0,
                              help='G / G_max at t = 0; no effect in a stationary study.',
                              tip='Share of the sites that is taken at the start, 0 to 1.'),
                        Param('quantity', 'choice', OCCUPANCY, label='Recorded quantity', choices=tuple(BINDING_UNITS),
                              choice_labels=tuple(zip(BINDING_UNITS, (
                                  'Occupied share of the sites', 'Bound molecules per area', 'Bound amount',
                                  'Net binding rate per area', 'Concentration at the surface'))),
                              help="The result's 'values': area means [1, mol/m^2, mol/(m^2 s), mol/m^3] or the whole "
                                   'bound amount [mol; planar mol/m]; the others are extra keys.',
                              tip='What the result curve of this surface shows.')),
                result_kind='timeseries',
                summary='Binds molecules to a limited number of sites on a surface, as the receptors of a biosensor '
                        'do, and lets them go again.',
                description='Langmuir kinetics dG/dt = k_on c (G_max - G) - k_off G at every surface node, solved '
                            'together with the solution, which loses exactly what is bound (depletion and rebinding '
                            'included). Steady state: G = G_max c / (c + k_off / k_on). One molecule per site, '
                            'independent sites, no movement along the surface; two species do not compete for the '
                            'sites (each binding feature has its own). Result: one sample at the start and per time '
                            f"step, keys {', '.join(BINDING_UNITS)}, the chosen one as 'values'.",
                apply=_apply_binding, result=_record_result, validate=_validate_binding, grids=_GRIDS),
    FeatureType('concentration_probe', 'Concentration probe', 'probe', 'point', object_kinds=('point',),
                max_entities=1, params=(_SPECIES_PARAM,), result_kind='timeseries',
                summary='Records the concentration of a species at a point.',
                description='One sample at the start and per time step, at the mesh node of the point.',
                apply=_apply_probe, result=_record_result, validate=validate_points_inside, grids=_GRIDS),
    FeatureType('species_amount', 'Dissolved amount', 'monitor', 'domain',
                params=(_SPECIES_PARAM,
                        Param('quantity', 'choice', AMOUNT, label='Quantity', choices=(AMOUNT, MEAN_CONCENTRATION),
                              choice_labels=((AMOUNT, 'Amount'), (MEAN_CONCENTRATION, 'Mean concentration')),
                              help='amount: int c dV [mol; planar mol/m]; mean_concentration: that per volume '
                                   '[mol/m^3].',
                              tip='The whole amount in the selection, or its mean concentration.')),
                result_kind='timeseries',
                summary='Records how much of a species is dissolved in the selected bodies.',
                description='One sample at the start and per time step.',
                apply=_apply_amount, result=_record_result, grids=_GRIDS),
)

# features that take a species out of a closed domain or fix its level, and the param with the species
_ANCHORS = {CONCENTRATION_FEATURE: 'species', OUTFLOW_FEATURE: 'species', SURFACE_REACTION_FEATURE: 'species',
            REACTION_FEATURE: 'reactant'}
_SPECIES_NAMES = ('species', 'reactant', 'second_reactant', 'product')
_PARAMS = {feature.name: feature.params for feature in _FEATURES}
_FLUX_FEATURES = (CONCENTRATION_FEATURE, OUTFLOW_FEATURE, 'flux', SURFACE_REACTION_FEATURE, ELECTRODE_FEATURE)


# ---- scalar outputs ----
def _feature_numbers(feature, count) -> list:
    """Numbers of the species a boundary feature reports (every one when its params do not say)."""
    names = ('species', 'product') if feature.type == SURFACE_REACTION_FEATURE else ('species',)
    default = None if feature.type == OUTFLOW_FEATURE else 1
    given = [feature.params.get(name, default if name == 'species' else None) for name in names]
    if given[0] is None or not all(value is None or isinstance(value, int) for value in given):
        return list(range(1, count + 1))
    return [value for value in given if value is not None]


def _scalar_outputs(settings_values, physics_spec):
    numbers = range(1, settings_values['n_species'] + 1)
    return (tuple(f'amount_{number}' for number in numbers)
            + ('smallest_concentration', 'largest_cell_peclet', 'velocity_correction')
            + tuple(f'{feature.name}_inflow_{number}' for feature in physics_spec.features
                    if feature.enabled and feature.type in _FLUX_FEATURES
                    for number in _feature_numbers(feature, settings_values['n_species']))
            + tuple(f'{feature.name}_{quantity}' for feature in physics_spec.features
                    if feature.enabled and feature.type == BINDING_FEATURE for quantity in ('bound', 'occupancy')))


# ---- validation (CPU only) ----
def _enabled(vctx, physics_spec) -> list:
    """(FeatureSpec, resolved values) of the enabled features whose values resolve."""
    found = []
    for feature in physics_spec.features:
        if feature.enabled and feature.type in _PARAMS:
            values = vctx.values(_PARAMS[feature.type], feature.params)
            if values is not None:
                found.append((feature, values))
    return found


def _number_issues(physics_spec, features, count) -> list:
    """Species numbers above n_species and species without a species feature or with two charge numbers."""
    issues, charges = [], {}
    for feature, values in features:
        numbers = [values[name] for name in _SPECIES_NAMES if values.get(name) is not None]
        if feature.type == REACTION_FEATURE:
            numbers += [number for number in range(1, MAX_SPECIES + 1) if values[f'change_{number}'] not in (None, 0.0)]
        wrong = sorted({number for number in numbers if number > count})
        if wrong:
            issues.append(Issue('error', feature_path(physics_spec, feature),
                                f'species {wrong[0]} does not exist: the physics has {count} (n_species)'))
        if feature.type == SPECIES_FEATURE:
            charges.setdefault(values['species'], set()).add(values['charge_number'])
    path = ('physics', physics_spec.name)
    for number in range(1, count + 1):
        if number not in charges:
            issues.append(Issue('error', path, f'species {number} has no species feature: add one with its '
                                               'diffusivity, on the bodies it can be in'))
        elif len(charges[number]) > 1:
            issues.append(Issue('error', path, f'the species features of species {number} give different charge '
                                               'numbers'))
    return issues


def _surface_issues(vctx, physics_spec, values_of, count) -> list:
    """Error per outer face or named object with two laws of which one holds the concentration or is an outflow (for
    one species); the solver refuses the rest (surfaces shared by two objects)."""
    owners = {}
    for feature, entities in enabled_feature_entities(vctx, physics_spec, _SURFACE_FEATURES):
        values = values_of.get(feature.name)
        if values is None:
            continue
        numbers = {values[name] for name in ('species', 'product') if values.get(name) is not None}
        for number in numbers or range(1, count + 1):
            for place in entities:
                if place in FACES or place in vctx.shapes:
                    owners.setdefault((place, number), []).append(feature)
    issues = []
    for (place, number), features in owners.items():
        exclusive = [feature for feature in features if feature.type in (CONCENTRATION_FEATURE, OUTFLOW_FEATURE)]
        if exclusive and len(features) > 1:
            issues.append(Issue('error', feature_path(physics_spec, features[-1]),
                                f"{'outer face' if place in FACES else 'the outline of'} {place} has several features for "
                                f"species {number} ({', '.join(feature.name for feature in features)}): a held concentration or an "
                                'outflow must be alone there'))
    return issues


def _drive_issues(vctx, physics_spec, features) -> list:
    """Charge without a potential, a potential without charge, velocity features a coupling replaces."""
    path, issues = ('physics', physics_spec.name), []
    written = _written_slots(vctx, physics_spec)
    charged = any(feature.type == SPECIES_FEATURE and values['charge_number'] for feature, values in features)
    given = any(feature.type == POTENTIAL_FEATURE for feature, _ in features)
    if charged and not (given or POTENTIAL_SLOT in written):
        issues.append(Issue('warning', path, 'a species is charged but nothing gives the electric potential: its '
                                             'charge has no effect'))
    if not charged and (given or POTENTIAL_SLOT in written) and all(
            stays_idle(vctx, feature.params, ('charge_number',)) for feature, _ in features):
        issues.append(Issue('warning', path, 'an electric potential is given, but every species has charge number 0: '
                                             'it has no effect'))
    for slot, kind in ((VELOCITY_SLOT, VELOCITY_FEATURE), (POTENTIAL_SLOT, POTENTIAL_FEATURE)):
        if slot in written and any(feature.type == kind for feature, _ in features):
            issues.append(Issue('warning', path, f"a coupling writes the {slot}: it replaces the '{kind}' features"))
    return issues


def _written_slots(vctx, physics_spec) -> set:
    """Slots of this physics that enabled couplings write."""
    written = set()
    for coupling in vctx.spec.couplings:
        if coupling.enabled and coupling.target == physics_spec.name:
            try:
                written.update(vctx.registry.coupling_type(coupling.type).writes(vctx, coupling) or ())
            except (KeyError, TypeError):   # reported at the coupling
                continue
    return written


def _validate(vctx, physics_spec, settings_values):
    path = ('physics', physics_spec.name)
    features, count = _enabled(vctx, physics_spec), settings_values['n_species']
    issues = _number_issues(physics_spec, features, count)
    issues += _surface_issues(vctx, physics_spec, {feature.name: values for feature, values in features}, count)
    issues += _drive_issues(vctx, physics_spec, features)
    if vctx.study_type != TIME_DEPENDENT_STUDY:
        for number in range(1, count + 1):
            anchors = [feature for feature, values in features if feature.type in _ANCHORS
                       and (values[_ANCHORS[feature.type]] in (number, None)
                            or feature.type == REACTION_FEATURE and values['second_reactant'] == number)]
            if not anchors:
                issues.append(Issue('error', path,
                                    f'species {number} has no steady state: nothing holds its concentration or takes '
                                    'it away (held concentration, outflow, reaction); a closed body keeps whatever '
                                    'amount it starts with. Use a time_dependent study or open a surface'))
    if is_axisymmetric(settings_values):
        issues += axisymmetric_issues(vctx, physics_spec, path, 'species transport')
    return issues


_SURFACE_FEATURES = _FLUX_FEATURES + (BINDING_FEATURE,)


# ---- estimates (counted from solver.py, uncalibrated) ----
_NEWTON_ITERATIONS_GUESS = 4
_EDGE_BLOCK_BYTES = 250       # per edge and species: coefficients read, 2 x 2 block built and added to the pattern
_RESIDUAL_EDGE_BYTES = 100    # per edge and species: exchange, two weighted bincounts
_NODE_BYTES = 200             # per unknown: storage, diagonal, free gathers, fields
_NUMPY_CALLS = 150


def _system_size(settings_values, mesh) -> tuple:
    """(unknowns, stored entries) with every element open to every species (an upper bound)."""
    count = settings_values['n_species']
    unknowns = count * int(mesh.n_nodes)
    return unknowns, int(lagrange_entries_per_dof(mesh, 1) * unknowns)


def _nonlinear(context) -> bool:
    return any(feature.enabled and (feature.type == BINDING_FEATURE or feature.type == REACTION_FEATURE
                                    and feature.params.get('kinetics', FIRST_ORDER) != FIRST_ORDER)
               for feature in context.physics_spec.features)


def _memory_estimate(settings_values, mesh, context):
    """Host: box geometry per species, the Jacobian with its pattern and the factor; device: the element fields."""
    count = settings_values['n_species']
    unknowns, entries = _system_size(settings_values, mesh)
    edges, elements = int(mesh.n_edges), int(mesh.n_elements)
    host_items = [('species box geometry (weights, edge vectors, edge coefficients)',
                   count * FLOAT64_BYTES * (14 * elements + 10 * edges)),
                  ('Jacobian CSR (pattern data, free restriction, factor input)',
                   3 * FLOAT64_CSR_ENTRY_BYTES * entries),
                  ('edge block slots of the pattern (int32) and edge blocks', count * edges * (16 + 32)),
                  ('species vectors (10 x float64 per unknown)', 10 * FLOAT64_BYTES * unknowns),
                  (solver_item('linear', 'host SuperLU factor L + U (float64, counted fill)'),
                   mesh_superlu_bytes(mesh, 1, unknowns, entries, components=count))]
    fields = count + 2
    return MemoryEstimate.from_items([(f'species element fields ({fields} x float32)',
                                       fields * FLOAT32_BYTES * elements)], host_items=host_items)


def _time_estimate(settings_values, mesh, context):
    """Per Newton iteration a residual, a Jacobian, a factorisation and a solve; a linear problem keeps its factor
    unless a coupling or a time-dependent surface rate changes the operator."""
    unknowns, entries = _system_size(settings_values, mesh)
    count, edges = settings_values['n_species'], int(mesh.n_edges)
    transient, nonlinear = context.time_dependent, _nonlinear(context)
    solves, kind, limit = (1.0, 'exact', None) if transient else context.static_solves()
    iterations, iteration_kind = solves, kind
    if nonlinear:
        iterations, iteration_kind = solves * _NEWTON_ITERATIONS_GUESS, 'guess'
        limit = (limit or solves) * settings_values['max_iterations']
    changing = transient and (coupling_target(context) or time_following_values(context.physics_spec,
                                                                                (SURFACE_REACTION_FEATURE,)) > 0)
    every_solve = nonlinear or changing or not transient
    factors, factor_kind = (iterations, iteration_kind) if every_solve else (1.0, 'exact')
    if changing and not nonlinear:
        factor_kind = 'bounded'
    residual = (te.HostStream(_RESIDUAL_EDGE_BYTES * count * edges + _NODE_BYTES * unknowns),
                numpy_calls(_NUMPY_CALLS))
    jacobian = (te.HostStream(_EDGE_BLOCK_BYTES * count * edges + 24.0 * entries), numpy_calls(_NUMPY_CALLS))
    items = (te.TimeItem('species balance', 'iteration', iterations, iteration_kind, residual, limit=limit,
                         per_step=transient),
             te.TimeItem('species Jacobian', 'assembly', factors, factor_kind, jacobian,
                         limit=limit if every_solve else None, per_step=transient and every_solve))
    host = {} if linear_solver_cudss(context.solvers) else {'backend': 'cpu'}
    linear = context.solver_work(
        'linear', solves=iterations, solves_kind=iteration_kind, per_step=transient, factorizations=factors,
        factorizations_kind=factor_kind, factorizations_per_step=transient and every_solve, unknowns=float(unknowns),
        nnz=float(entries), value_bytes=FLOAT64_BYTES, dimensions=2, plan_reused=True, factor_scale=FEM_FILL_FACTOR,
        solve_scale=FEM_FILL_FACTOR, **host)
    return te.combine((te.TimeEstimate(items, dt_limit=settings_values['time_step'] if transient else math.inf),
                       linear))


# ---- type ----
def _create(ctx, physics_spec, values):
    if ctx.domain.grid_kind not in _GRIDS:
        raise ValueError(f"{TYPE_NAME} '{physics_spec.name}' needs a triangles mesh")
    transient = ctx.study_type == TIME_DEPENDENT_STUDY
    return SpeciesPhysics(ctx.domain, values['n_species'], transient=transient,
                          time_step=values['time_step'] if transient else math.inf, temperature=values['temperature'],
                          axisymmetric=is_axisymmetric(values), tolerance=values['tolerance'],
                          max_iterations=values['max_iterations'],
                          linear_solver=ctx.solvers(physics_spec.name)['linear'])


_DESCRIPTION = (
    f'Up to {MAX_SPECIES} dilute species in a liquid, gas or gel on linear triangles (planar, axisymmetric): d c/dt + '
    'div(-D grad c - z (D / V_T) c grad phi + u c) = R, V_T = R T / F, c in mol/m^3. Conservative box scheme with '
    'exponentially fitted (Scharfetter-Gummel) edge fluxes: the amount is conserved exactly, no over- or undershoot at '
    'any cell Peclet number on meshes without obtuse boundary angles; at a large one (scalar largest_cell_peclet) the '
    'scheme adds diffusion of up to |u| h / 2, on irregular triangles also across the flow: give walls with a thin '
    'depleted layer under a flow boundary layers in the mesh (rows of flat elements), which have none across it. The '
    'velocity is corrected to conserve volume in every node box. Implicit Euler in time. The solution is dilute: the '
    'species change neither the flow nor the density, diffusivities do not depend on concentration, and their charge '
    'does not change the potential (no Poisson-Nernst-Planck, no electroneutrality condition). No partition between '
    'materials, no moving mesh; triangles only.')

SPECIES_TRANSPORT = PhysicsType(
    name=TYPE_NAME,
    label='Dissolved species',
    default_instance_name='species',
    description=_DESCRIPTION,
    summary='Molecules and ions dissolved in a liquid or gas: how they spread, are carried by a flow, drift in an '
            'electric potential, react and bind to surfaces. For biosensors, electrochemical cells and gas '
            'sensors. Works on triangle meshes.',
    group='fluid',
    settings=_SETTINGS,
    features=_FEATURES,
    state_fields=tuple(ALL_FIELD_INFOS.values()),
    output_fields=tuple(ALL_FIELD_INFOS.values()),
    source_slots={VELOCITY_SLOT: ('m/s', 'One array (velocity per axis, then 1 on the flowing elements): each '
                                         'transfer replaces the velocity features.'),
                  POTENTIAL_SLOT: ('V', 'Electric potential per mesh node: each transfer replaces the '
                                        'electric_potential features.'),
                  CURRENT_SLOT: ('A/m^2', 'Current density into the solution per mesh edge of the electrode '
                                          'reactions, read by coupled electrode_flux features.')},
    supported_studies=(STATIONARY_STUDY, TIME_DEPENDENT_STUDY),
    default_study={'type': TIME_DEPENDENT_STUDY, 'settings': {'duration': 100.0}},
    create=_create,
    validate=_validate,
    memory_estimate=_memory_estimate,
    time_estimate=_time_estimate,
    steps_in_time=lambda settings_values: True,
    scalar_outputs=_scalar_outputs,
    scalar_outputs_help='amount_k: dissolved amount of species k (mol/m; axisymmetric mol of the whole ring); '
                        'smallest_concentration (mol/m^3); largest_cell_peclet: largest |u . edge| / D (1); '
                        'velocity_correction: share of the volume flow changed to conserve volume (1); '
                        '<feature>_bound: amount held by a binding surface (same units), <feature>_occupancy: occupied '
                        'share of its sites; <feature>_inflow_k: amount of species k entering through a boundary '
                        'feature per time over the last step (mol/(m s); axisymmetric mol/s).',
    dimensions=(2,),
    spaces_2d=('planar', 'axisymmetric'),
    space_settings=AXISYMMETRIC_SPACE_SETTINGS,
    solver_roles={'linear': _LINEAR_ROLE},
    backends=('gpu', 'cpu'),   # host assembly and factor; the element fields on the Domain's backend
    grids=_GRIDS,
)


def _selftest_cases():
    from .selftests import SPECIES_CASES
    return SPECIES_CASES


def register(registry):
    """The species_transport type and its selftest loader."""
    registry.register_physics(SPECIES_TRANSPORT)
    registry.register_selftests(_selftest_cases)
