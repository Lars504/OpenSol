"""Coupling type particles_electrostatics_space_charge: the space charge of traced particle currents back into the
electrostatics that accelerates them (steady beams, the gun iteration); discovered and registered by
definitions.register.

One iteration of the stationary study's coupling loop: V solve -> trace (current and start energy of the
space-charge-limited emitters from this V) -> space_charge [C/m^3] per element = sum of current x residence time /
volume, exact per element crossed (physics/particles/residence.py) -> the electrostatics slot charge_density, a load
int rho v on an unchanged matrix (its factor is kept). The slot is a loop-back: the study relaxes or Anderson-mixes it
and judges convergence on V and space_charge. Emission law and mesh correction: physics/particles/emission.py."""
from ..model.definition_helpers import mesh_kind_of
from ..model.schema import STATIONARY_STUDY, CouplingType, Issue
from .coupling_term import CouplingTerm
from .index_terms import after_source_step, physics_and_type

PARTICLES_TYPE_NAME = 'charged_particle_tracing'   # = physics.particles / physics.potential's names (not imported)
ELECTROSTATICS_TYPE_NAME = 'electrostatics'
SPACE_CHARGE_COUPLING = 'particles_electrostatics_space_charge'   # = physics.particles.solver
CHARGE_SLOT = 'charge_density'


def _space_charge(density, particles, electrostatics):
    """CouplingTerm transform (space_charge, particles, electrostatics) -> the deposit of the trace in the latest V (its
    state array may stem from the V before)."""
    particles.traced(required=True)
    return particles.fields['space_charge']


def _create_space_charge(ctx, coupling_spec, values, every):
    """Contributor to charge_density that also reads V: applied once both physics have solved, whatever their order."""
    ctx.sim.physics[coupling_spec.source].enable_space_charge_feedback()
    return CouplingTerm(coupling_spec.source, 'space_charge', coupling_spec.target, CHARGE_SLOT, _space_charge,
                        every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every), contribution='sum',
                        also_reads=((coupling_spec.target, 'V'),))


def _writes_space_charge(vctx, coupling_spec):
    return {CHARGE_SLOT: 'sum'}


def _validate_space_charge(vctx, coupling_spec, values):
    """Errors: the particles fly in another electric field, two meshes, a study without the coupling loop, one species
    coupled twice; warnings: nothing carries a current, an undamped loop with an emitter."""
    path = ('coupling', coupling_spec.name)
    source, source_type = physics_and_type(vctx, coupling_spec.source)
    target, target_type = physics_and_type(vctx, coupling_spec.target)
    if source_type is None or target_type is None:   # reported by the endpoint checks
        return []
    issues = []
    settings = vctx.values(source_type.settings, source.settings)
    if settings and settings.get('electric_field_physics') != target.name:
        issues.append(Issue('error', path, f"'{source.name}' takes its electric field from "
                                           f"{settings.get('electric_field_physics')!r}, not from '{target.name}': the "
                                           'space charge must act on the field that moves the particles (set '
                                           'electric_field_physics)'))
    if mesh_kind_of(vctx, source) != mesh_kind_of(vctx, target):
        issues.append(Issue('error', path, 'the space charge is handed over element by element: give both physics the '
                                           'same mesh'))
    if vctx.spec.study.type != STATIONARY_STUDY:
        issues.append(Issue('error', path, 'the space charge of a steady beam needs the stationary study, which '
                                           'repeats field and trace until they agree'))
    if any(other.enabled and other is not coupling_spec and other.type == coupling_spec.type
           and other.source == source.name for other in vctx.spec.couplings):
        issues.append(Issue('error', path, f"another enabled coupling already returns the space charge of "
                                           f"'{source.name}': it would count twice"))
    enabled = [feature for feature in source.features if feature.enabled]
    emitters = [feature.name for feature in enabled if feature.type == 'space_charge_limited_emitter']
    carrying = [feature for feature in enabled if feature.type in ('point_release', 'boundary_release')
                and feature.params.get('current', 0.0) != 0.0]
    if not emitters and not carrying:
        issues.append(Issue('warning', path, f"no release of '{source.name}' carries a current: there is no space "
                                             'charge'))
    study = vctx.spec.study.settings or {}
    if emitters and study.get('relaxation', 1.0) == 1.0 and not study.get('anderson_depth', 0):
        issues.append(Issue('warning', path, f"the current of '{emitters[0]}' reacts strongly to the field: without "
                                             'damping the iteration swings and often does not converge; set the '
                                             "study's relaxation to 0.3 to 0.5 (less for a virtual distance far below "
                                             'the electrode gap) or its anderson_depth to 3 to 5'))
    return issues


SPACE_CHARGE_TYPE = CouplingType(
    SPACE_CHARGE_COUPLING, 'Beam space charge (particles -> electrostatics)', PARTICLES_TYPE_NAME,
    ELECTROSTATICS_TYPE_NAME,
    summary='Lets the charge of a steady electron or ion beam act back on the electric field that accelerates it. '
            'Needed for electron guns, ion sources and any beam whose own charge pushes it apart or limits its '
            'current.',
    description='The stationary study repeats V solve -> particle trace -> space_charge -> charge_density of the '
                'electrostatics until V and space_charge change by less than its tolerance (tolerance, max_iterations, '
                'relaxation, anderson_depth of the study; relaxation 0.3 to 0.5 with a space_charge_limited_emitter). '
                'The deposit is the current of each path x its residence time in every element crossed, so the charge '
                'in the beam is exactly the sum of current x flight time (scalar beam_charge). The electrostatics '
                'must be the electric_field_physics of the particles, on the same triangle mesh (planar: currents per '
                'metre of depth; axisymmetric: whole rings) or tetrahedron mesh; its matrix factor is kept over the '
                'iterations. Several species: one particle physics and one coupling each; their charges add. A '
                'prescribed current above the space-charge limit has no steady solution (a virtual cathode turns '
                'particles back): the run warns with the returned share. Not modelled: transient beams '
                '(particle-in-cell), the magnetic field of the beam itself (it weakens the sideways push by v^2 / c^2; '
                'warned above 0.1), collisions and ionisation.',
    create=_create_space_charge,
    validate=_validate_space_charge,
    writes=_writes_space_charge,
    mesh_transfer=None,
    reads_target=True)


def _selftest_cases():
    """The space-charge SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_space_charge import SPACE_CHARGE_CASES
    return SPACE_CHARGE_CASES


def register(registry, physics):
    """particles_electrostatics_space_charge, then its selftest loader, when both physics are registered."""
    if PARTICLES_TYPE_NAME not in physics.names or ELECTROSTATICS_TYPE_NAME not in physics.names:
        return
    registry.register_coupling(SPACE_CHARGE_TYPE)
    registry.register_selftests(_selftest_cases)
