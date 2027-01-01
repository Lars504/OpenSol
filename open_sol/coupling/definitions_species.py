"""Coupling types into species_transport: fluid_species_velocity (the flow carries the species),
potential_species_drift (the potential of electrostatics / electric_currents moves the ions) and
currents_species_electrode (the current of electrode reactions makes or uses up species); discovered and registered by
definitions.register.

One-way: the species change neither the flow, the potential nor the current. The potential and the electrode current
are handed over node by node and edge by edge, so both physics run on one triangle mesh; the velocity is interpolated
between meshes."""
import numpy as np

from ..core.constants import FACES
from ..model.definition_helpers import is_axisymmetric
from ..model.geometry import expand_entities
from ..model.schema import TIME_DEPENDENT_STUDY, CouplingType, Issue
from .coupling_term import CouplingTerm
from .definitions import CURRENTS_TYPE_NAME, one_mesh_issues
from .definitions_fluid import FLUID_TYPE_NAME
from .definitions_heat_fluid import FluidVelocity
from .definitions_space_charge import ELECTROSTATICS_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

SPECIES_TYPE_NAME = 'species_transport'           # = physics.species.definition's names (not imported)
VELOCITY_COUPLING, DRIFT_COUPLING = 'fluid_species_velocity', 'potential_species_drift'
ELECTRODE_COUPLING = 'currents_species_electrode'
_VELOCITY_SLOT, _POTENTIAL_SLOT, _CURRENT_SLOT = 'velocity', 'potential', 'electrode_current'
_REACTION_FEATURE = 'electrode_reaction'          # = physics.potential.definition_electrode_reactions
_FLUX_FEATURE = 'electrode_flux'


# ---- transforms (CouplingTerm: source value, source solver, target solver) ----
def _node_potential(_, source, species):
    """V [V] at the mesh nodes, host float64 (n_points,); an order-2 potential by its vertex values."""
    dofs, values = source.nodal_field()
    if dofs.copy_origin is not None:
        raise ValueError(f"'{source.name}' has a jump of the potential across a thin layer (contact resistance or "
                         'film): its nodes there have two potentials, which the drift of the species cannot take')
    points = species.mesh.n_points
    vertices = dofs.global_ids < points
    potential = np.full(points, np.nan)
    potential[dofs.global_ids[vertices]] = values[vertices]
    needed = species.ids.max(axis=0) >= 0
    if not np.isfinite(potential[needed]).all():
        raise ValueError(f"'{source.name}' has no potential at some nodes of the species domain")
    return np.where(np.isfinite(potential), potential, 0.0)


def _electrode_current(_, currents, species):
    """Current density [A/m^2] into the electrolyte per mesh edge, NaN beside the electrode reactions."""
    reactions = () if currents.electrode_newton is None else currents.electrode_newton.reactions
    density = np.full(species.mesh.n_edges, np.nan)
    for reaction in reactions:
        density[reaction.kept] = currents.electrode_profile(reaction.name)[1]
    return density


# ---- create (worker thread, run backend) ----
def _create_velocity(ctx, coupling_spec, values, every):
    return CouplingTerm(coupling_spec.source, 'u_x', coupling_spec.target, _VELOCITY_SLOT,
                        FluidVelocity(coupling_spec.name, 2), every=every, name=coupling_spec.name,
                        also_reads=((coupling_spec.source, 'u_y'),), initial_transfer=True)


def _create_solved(slot, transform):
    """CouplingType.create of a slot read from a solved potential; in time_dependent runs also before the first step."""
    def create(ctx, coupling_spec, values, every):
        return CouplingTerm(coupling_spec.source, 'V', coupling_spec.target, slot, transform, every=every,
                            name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every),
                            initial_transfer=ctx.study_type == TIME_DEPENDENT_STUDY)
    return create


# ---- validation (CPU) ----
def _validate_velocity(vctx, coupling_spec, values):
    """Error for axisymmetric species: the flow is planar (no r-weighted continuity)."""
    species_spec, species_type = physics_and_type(vctx, coupling_spec.target)
    if species_type is None:   # reported by the endpoint checks
        return []
    settings = vctx.values(species_type.settings, species_spec.settings)
    if settings is None or not is_axisymmetric(settings):
        return []
    return [Issue('error', ('coupling', coupling_spec.name),
                  f"'{species_spec.name}' is axisymmetric, but the flow is planar: the copied velocity would be a "
                  "channel's in a pipe; prescribe the pipe flow with a velocity feature instead")]


def _validate_solved(vctx, coupling_spec, values):
    return one_mesh_issues(vctx, coupling_spec, ('coupling', coupling_spec.name)) or []


def _surfaces(vctx, physics_name, feature_type, **params) -> set:
    """Outer faces and objects the enabled features of a type (with these params) select."""
    physics_spec, _ = physics_and_type(vctx, physics_name)
    found = set()
    for feature in physics_spec.features:
        if feature.enabled and feature.type == feature_type and all(feature.params.get(name) == value
                                                                    for name, value in params.items()):
            try:
                found.update(expand_entities(vctx.spec, feature.selection))
            except (ValueError, KeyError, TypeError):   # reported at the feature
                continue
    return found


def _validate_electrode(vctx, coupling_spec, values):
    """The one-mesh rules; no electrode reaction to read, a coupled flux on an outer face without one (objects: the
    solver compares the mesh edges at the first transfer), a current that no flux feature takes."""
    path = ('coupling', coupling_spec.name)
    issues = one_mesh_issues(vctx, coupling_spec, path)
    if issues is None:
        return []
    reactions = _surfaces(vctx, coupling_spec.source, _REACTION_FEATURE)
    fluxes = _surfaces(vctx, coupling_spec.target, _FLUX_FEATURE, current_source='coupled')
    if not reactions:
        issues.append(Issue('error', path, f"'{coupling_spec.source}' has no electrode_reaction: there is no electrode "
                                           'current to read'))
    elif not fluxes:
        issues.append(Issue('warning', path, f"no electrode_flux of '{coupling_spec.target}' takes its current density "
                                             'from an electric currents physics: the coupling has no effect'))
    elif reactions <= set(FACES) and (fluxes & set(FACES)) - reactions:
        faces = sorted((fluxes & set(FACES)) - reactions)
        issues.append(Issue('error', path, f"electrode_flux on {', '.join(faces)}, where "
                                           f"'{coupling_spec.source}' has no electrode_reaction: select the same "
                                           'surfaces'))
    return issues


# ---- types ----
VELOCITY_TYPE = CouplingType(
    VELOCITY_COUPLING, 'Flow velocity into dissolved species (flow -> species)', FLUID_TYPE_NAME, (SPECIES_TYPE_NAME,),
    summary='Lets the computed flow carry the dissolved species along.',
    description=f"Copies the flow's cell velocity into the {_VELOCITY_SLOT} slot of {SPECIES_TYPE_NAME} at each "
                'transfer, replacing what velocity features set; elements whose material has no viscosity stand still. '
                'The flow runs on a rectangular-cell mesh, the species on triangles: the velocity is interpolated '
                'linearly between the cell centres (constant in the half cell beside a wall, so the flow cells must be '
                'well below the thickness of the depleted layer there), then corrected to conserve volume in every '
                'node box of the species. Give the inlet a held concentration and the outlet an outflow. The species '
                'do not change the flow. Stationary: flow, then species. In a time_dependent study the flow is marched '
                'with its own, very short steps: for a steady flow prescribe the velocity instead. Not into an '
                'axisymmetric species physics.',
    create=_create_velocity,
    validate=_validate_velocity,
    writes=lambda vctx, coupling_spec: {_VELOCITY_SLOT: ''},
    mesh_transfer='field', partner_materials=True)

DRIFT_TYPE = CouplingType(
    DRIFT_COUPLING, 'Drift of ions (electric potential -> species)', (ELECTROSTATICS_TYPE_NAME, CURRENTS_TYPE_NAME),
    (SPECIES_TYPE_NAME,),
    summary='Moves charged species with the electric potential computed by an electrostatics or electric currents '
            'physics.',
    description=f'Each transfer writes V at the mesh nodes into the {_POTENTIAL_SLOT} slot of {SPECIES_TYPE_NAME} '
                '(drift -z D / V_T c grad V), replacing electric_potential features; also once before the first step. '
                'One triangle mesh for both physics; an order-2 potential is read at the element corners. No potential '
                'jumps (contact layers). One-way: the charge of the species does not change V (no '
                'Poisson-Nernst-Planck). The salt that sets V is described there: an electrolyte (Debye screening, at '
                'equilibrium) in electrostatics or a conductivity in electric currents; the species here are traces '
                'beside it.',
    create=_create_solved(_POTENTIAL_SLOT, _node_potential),
    validate=_validate_solved,
    writes=lambda vctx, coupling_spec: {_POTENTIAL_SLOT: ''},
    mesh_transfer=None)

ELECTRODE_TYPE = CouplingType(
    ELECTRODE_COUPLING, 'Electrode current into dissolved species (electric currents -> species)', CURRENTS_TYPE_NAME,
    (SPECIES_TYPE_NAME,),
    summary='Makes or uses up species at electrodes with the current density of the electrode reactions of an electric '
            'currents physics.',
    description=f'Each transfer writes the mean current density per mesh edge of every {_REACTION_FEATURE} into the '
                f"{_CURRENT_SLOT} slot of {SPECIES_TYPE_NAME}, read by its {_FLUX_FEATURE} features with "
                "current_source 'coupled' on the same surfaces: N = s i / (n F). Also once before the first step. One "
                'triangle mesh for both physics; list the electric currents first. One-way: the concentration '
                'at the electrode does not act on the reaction; its limiting_current_density is the way to state a '
                'transport limit there.',
    create=_create_solved(_CURRENT_SLOT, _electrode_current),
    validate=_validate_electrode,
    writes=lambda vctx, coupling_spec: {_CURRENT_SLOT: ''},
    mesh_transfer=None)


def _selftest_cases():
    """The species coupling SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_species import SPECIES_COUPLING_CASES
    return SPECIES_COUPLING_CASES


def register(registry, physics):
    """Each coupling whose endpoints are registered, then the selftest loader (which needs the potentials)."""
    names = set(physics.names)
    if SPECIES_TYPE_NAME not in names:
        return
    if FLUID_TYPE_NAME in names:
        registry.register_coupling(VELOCITY_TYPE)
    if {ELECTROSTATICS_TYPE_NAME, CURRENTS_TYPE_NAME} <= names:
        registry.register_coupling(DRIFT_TYPE)
    if CURRENTS_TYPE_NAME in names:
        registry.register_coupling(ELECTRODE_TYPE)
    if {ELECTROSTATICS_TYPE_NAME, CURRENTS_TYPE_NAME} <= names:
        registry.register_selftests(_selftest_cases)
