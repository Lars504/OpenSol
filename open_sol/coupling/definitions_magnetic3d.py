"""3D magnetic coupling types: magnetic_solid_lorentz_force_3d (magnetostatics_3d / magnetic_fields_ac_3d /
magnetic_fields_transient_3d -> solid_mechanics_3d, 'sum' into body_force_x / _y / _z; transforms
physics/magnetic/couplings3d.py through the LorentzForceSolver hook); discovered and registered by
definitions.register."""
from ..model.schema import CouplingType
from ..physics.magnetic.couplings3d import FORCE_SLOTS_3D, make_lorentz_force_3d_transforms
from .coupling_term import CouplingGroup, CouplingTerm
from .index_terms import after_source_step

# = the physics.magnetic / physics.mechanics type names (not imported here)
MAGNETIC_3D_TYPE_NAMES = ('magnetostatics_3d', 'magnetic_fields_ac_3d', 'magnetic_fields_transient_3d')
SOLID_3D_TYPE_NAME = 'solid_mechanics_3d'
LORENTZ_3D_COUPLING_NAME = 'magnetic_solid_lorentz_force_3d'


# ---- create callbacks (worker thread, GPU) ----
def _create_lorentz_3d(ctx, coupling_spec, values, every):
    """CouplingGroup of the three 'sum' body-force terms sharing one LorentzForceDensity3D."""
    transforms = make_lorentz_force_3d_transforms()
    terms = [CouplingTerm(coupling_spec.source, 'B_abs', coupling_spec.target, slot, transform, every=1,
                          name=f'{coupling_spec.name}.{slot}', contribution='sum', initial_transfer=True)
             for slot, transform in zip(FORCE_SLOTS_3D, transforms)]
    return CouplingGroup(terms, every=every, name=coupling_spec.name,
                         after_source_step=after_source_step(ctx, coupling_spec, every))


def _writes_lorentz_3d(vctx, coupling_spec):
    return {slot: 'sum' for slot in FORCE_SLOTS_3D}


# ---- types ----
MAGNETIC_SOLID_LORENTZ_FORCE_3D = CouplingType(
    LORENTZ_3D_COUPLING_NAME, 'Lorentz force 3D (magnetic fields -> solid mechanics 3D)', MAGNETIC_3D_TYPE_NAMES,
    SOLID_3D_TYPE_NAME,
    summary='Applies the magnetic force on current-carrying conductors of a 3D magnetic physics to the 3D solid '
            'mechanics.',
    description='f = J x B [N/m^3] of the magnetic physics\' last solve (its lorentz_force_density): magnetostatics_3d '
                'the coil current J = curl T with B (tensor mesh: per cell from the cell-centre J and B; tetrahedra: '
                'per element J x mean B, exact as J is constant per element); magnetic_fields_transient_3d the '
                'instantaneous element mean of J x B with J = coil + eddy + solid-conductor current at the latest '
                'step; magnetic_fields_ac_3d the time average Re(J B*) / 2 (the 2 omega part is dropped). Handed per '
                'cell / element to body_force_x / _y / _z, additive (sums with other force couplings); void solid '
                'cells (youngs_modulus 0) drop it, so a winding modelled as air carries no load. Different meshes: '
                'the density moves by value (mesh_transfer). The magnetisation force (permeable or magnetised '
                'material) is in magnetic_solid_maxwell_force_3d (total force, not beside this coupling), '
                'magnetostriction in magnetic_solid_magnetostriction. Transfers after each magnetic solve (a '
                'transient: every step, or every N with the coupling\'s every). The force and torque totals per coil '
                '/ conductor are scalars of the magnetic physics (<feature>_force_x .. _torque_z).',
    create=_create_lorentz_3d,
    writes=_writes_lorentz_3d,
    mesh_transfer='value')


def _lorentz_3d_selftest_cases():
    """The 3D Lorentz-force SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from ..physics.magnetic.selftests_lorentz3d import LORENTZ_3D_CASES
    return LORENTZ_3D_CASES


def register(registry, physics):
    """magnetic_solid_lorentz_force_3d (+ its selftest loader) when solid_mechanics_3d and a 3D magnetic type are
    registered (physics: definitions.RegisteredPhysics)."""
    names = physics.names
    if SOLID_3D_TYPE_NAME in names and set(MAGNETIC_3D_TYPE_NAMES) & names:
        registry.register_coupling(MAGNETIC_SOLID_LORENTZ_FORCE_3D)
        registry.register_selftests(_lorentz_3d_selftest_cases)
