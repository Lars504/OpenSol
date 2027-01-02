"""Magnetic coupling types: magnetic_heat_induction (magnetic_fields_ac -> heat, E13 'sum' into volumetric_power, with
the thin-layer / impedance-boundary loss and the coils' winding loss; the include_winding_loss param and its checks,
shared with definitions_acdc) and magnetic_solid_lorentz_force (magnetostatics / magnetic_fields_ac ->
solid_mechanics, 'sum' into body_force_x / _y; transforms physics/magnetic/couplings.py); discovered and registered by
definitions.register."""
from ..model.definition_helpers import is_axisymmetric
from ..model.schema import CouplingType, Issue, Param
from ..physics.magnetic.couplings import FORCE_SLOTS, HEAT_SLOT, InductionHeatSource, make_lorentz_force_transforms
from .coupling_term import CouplingGroup, CouplingTerm
from .definitions import HEAT_SOURCE_SUM_TEXT, HEAT_TYPE_NAME, writes_heat_source
from .index_terms import after_source_step, physics_and_type

# = the physics.magnetic selftests / selftests_ac / selftests_coupled constants (not imported here)
MAGNETOSTATICS_TYPE_NAME = 'magnetostatics'
MAGNETIC_AC_TYPE_NAME = 'magnetic_fields_ac'
INDUCTION_COUPLING_NAME = 'magnetic_heat_induction'
LORENTZ_COUPLING_NAME = 'magnetic_solid_lorentz_force'
SOLID_TYPE_NAME = 'solid_mechanics'
WINDING_PARAM = 'include_winding_loss'
_HARMONIC_LOSSES, _HEAT_SOURCE = 'harmonic_losses', 'heat_source'   # feature types (magnetic_fields_ac, heat)

# the magnetic -> heat loss couplings of the types with stranded coils
WINDING_LOSS_PARAM = Param(
    WINDING_PARAM, 'bool', True, label='Include the winding loss',
    help='Also hand over the resistive loss of the stranded coils (the scalar winding_loss of the magnetic physics: '
         "R_dc I^2 from the sigma_dc of the coil's own cells, a litz winding with its skin effect), spread over the "
         "coil's cells as its current: J^2 / sigma_dc. Off: only the loss of the field (eddy currents, magnetic loss, "
         'litz proximity loss), e.g. when a heat_source already puts the coil loss in, which would count twice.',
    tip='Coils also warm up by the resistance of their own wire. Switch this off only if you add that heat yourself.')
WINDING_LOSS_TEXT = (
    f'{WINDING_PARAM} (default on): plus the resistive loss of the stranded coils, which carry no eddy current: its '
    "integral over the whole model is the magnetic physics' scalar winding_loss (on the heat side: a derived value, "
    'the integral of the field Q of the heat over the coils; the part of a coil outside the heated bodies is not '
    'heat); coil cells with sigma_dc 0 give none. ')


# ---- create callbacks (worker thread, GPU) ----
def _create_induction(ctx, coupling_spec, values, every):
    """'sum' contributor of q_eddy + q_magnetic (+ the winding loss) into heat volumetric_power, right after each
    magnetic solve."""
    return CouplingTerm(coupling_spec.source, 'q_eddy', coupling_spec.target, HEAT_SLOT,
                        InductionHeatSource(values[WINDING_PARAM]), every=every, name=coupling_spec.name,
                        contribution='sum', after_source_step=after_source_step(ctx, coupling_spec, every))


def _create_lorentz(ctx, coupling_spec, values, every):
    """CouplingGroup of the two 'sum' body-force terms sharing one LorentzForceDensity."""
    force_x, force_y = make_lorentz_force_transforms()
    terms = [CouplingTerm(coupling_spec.source, 'B_abs', coupling_spec.target, slot, transform, every=1,
                          name=f'{coupling_spec.name}.{slot}', contribution='sum', initial_transfer=True)
             for slot, transform in zip(FORCE_SLOTS, (force_x, force_y))]
    return CouplingGroup(terms, every=every, name=coupling_spec.name,
                         after_source_step=after_source_step(ctx, coupling_spec, every))


def _writes_lorentz(vctx, coupling_spec):
    return {slot: 'sum' for slot in FORCE_SLOTS}


# ---- validation (CPU only) ----
def winding_loss_issues(vctx, coupling_spec, values):
    """Warnings of include_winding_loss: a heat_source on the very objects of a stranded coil (its loss may be in there:
    counted twice), and off beside harmonic_losses, whose eddy loss holds the winding loss anyway."""
    source_spec, source_type = physics_and_type(vctx, coupling_spec.source)
    target_spec, target_type = physics_and_type(vctx, coupling_spec.target)
    if source_type is None or target_type is None:
        return []
    path = ('coupling', coupling_spec.name)
    harmonic = any(feature.enabled and feature.type == _HARMONIC_LOSSES for feature in source_spec.features)
    if not values[WINDING_PARAM]:
        return [Issue('warning', path, f'{WINDING_PARAM} off changes nothing beside {_HARMONIC_LOSSES}: the eddy loss '
                      f"of '{source_spec.name}' then holds the resistive loss of its coils")] if harmonic else []
    coils = {name: feature.name for feature in source_spec.features for name in feature.selection
             if feature.enabled and feature.type == 'coil' and feature.params.get('conductor', 'stranded') != 'solid'}
    return [Issue('warning', path,
                  f"heat_source '{feature.name}' of '{target_spec.name}' acts on '{name}', the coil '{coils[name]}', "
                  f'whose resistive loss this coupling already hands over: if the heat_source holds that loss, it '
                  f'counts twice (remove it, or set {WINDING_PARAM} off)')
            for feature in target_spec.features if feature.enabled and feature.type == _HEAT_SOURCE
            for name in feature.selection if name in coils][:1]


def _validate_lorentz(vctx, coupling_spec, values):
    """Error for an axisymmetric magnetic source (solid_mechanics is plane strain)."""
    source_spec, source_type = physics_and_type(vctx, coupling_spec.source)
    if source_type is None:
        return []
    settings = vctx.values(source_type.settings, source_spec.settings) or {}
    if not is_axisymmetric(settings):
        return []
    return [Issue('error', ('coupling', coupling_spec.name),
                  f"magnetic physics '{source_spec.name}' is axisymmetric, but {SOLID_TYPE_NAME} is plane strain: the "
                  'Lorentz force of a ring current (radial hoop load) has no planar image; use geometry planar')]


# ---- types ----
MAGNETIC_HEAT_INDUCTION = CouplingType(
    INDUCTION_COUPLING_NAME, 'Induction heating (magnetic fields AC -> heat)', MAGNETIC_AC_TYPE_NAME, HEAT_TYPE_NAME,
    summary='Turns the eddy-current and magnetic losses of the alternating magnetic field, and those of its thin '
            'layers and impedance boundaries, into a heat source of the heat physics, together with the heat of the '
            'coil wires. It adds up with the other heating couplings of that heat physics.',
    description='q_eddy + q_magnetic [W/m^3] of the last magnetic_fields_ac solve (period averages) plus, on '
                'triangles, the loss of its thin_layer / impedance_boundary edges become the heat source; an edge '
                'loss goes into the elements beside the edge as a volume density: an interior sheet half into each '
                'side, an outer face into the element beside it, an impedance conductor object into its own '
                '(unsolved) elements along the outline, its skin. ' + HEAT_SOURCE_SUM_TEXT + ' Its window integral '
                'is eddy_loss plus the integral of q_magnetic plus the <feature>_loss of those features (not in '
                'eddy_loss; W/m planar, W axisymmetric: use the same geometry for both physics, else a validation '
                'warning). ' + WINDING_LOSS_TEXT + 'With the harmonic_losses feature its period means over all orders, '
                'stranded windings always included, take the place of the loss of one frequency. '
                'Transfers after each magnetic solve, which repeats only when a material or source changed, e.g. a '
                'sigma_dc expression of heat_T (each change may cost a host refactorisation). Stationary study: one '
                'Picard fixed point; time-dependent: heat steps with the loss of the latest solve.',
    params=(WINDING_LOSS_PARAM,),
    create=_create_induction,
    validate=winding_loss_issues,
    writes=writes_heat_source,
    mesh_transfer='value')

MAGNETIC_SOLID_LORENTZ_FORCE = CouplingType(
    LORENTZ_COUPLING_NAME, 'Lorentz force (magnetic fields -> solid mechanics)',
    (MAGNETOSTATICS_TYPE_NAME, MAGNETIC_AC_TYPE_NAME), SOLID_TYPE_NAME,
    summary='Applies the magnetic force on current-carrying conductors to the solid mechanics. Planar models only.',
    description='f = J x B [N/m^3] of a planar magnetic physics: f_x = -J_z B_y, f_y = J_z B_x; magnetostatics J = '
                'J_coupled + J_applied, magnetic_fields_ac the time average Re(J_total B*) / 2 (the 2 omega part is '
                'dropped). Handed per cell to body_force_x / _y, additive (sums with em_solid_optical_force, one '
                'every; no field_transfer into those slots beside it); void solid cells (youngs_modulus 0) drop it, '
                'so a winding modelled as air carries no load. Axisymmetric magnetic physics: validation error. The '
                'magnetisation force (permeable or magnetised material) is in magnetic_solid_maxwell_force (total '
                'force, not beside this coupling), magnetostriction in magnetic_solid_magnetostriction. Transfers '
                'after each magnetic solve.',
    create=_create_lorentz,
    validate=_validate_lorentz,
    writes=_writes_lorentz,
    mesh_transfer='value')


def _induction_selftest_cases():
    """The induction-heating SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from ..physics.magnetic.selftests_coupled import INDUCTION_CASES
    return INDUCTION_CASES


def _lorentz_selftest_cases():
    """The Lorentz-force SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from ..physics.magnetic.selftests_coupled import LORENTZ_CASES
    return LORENTZ_CASES


def register(registry, physics):
    """magnetic_heat_induction (+ its selftest loader) when magnetic_fields_ac and heat are registered;
    magnetic_solid_lorentz_force (+ its selftest loader) when a magnetic type and solid_mechanics are (physics:
    definitions.RegisteredPhysics)."""
    physics_type_names = physics.names
    if {MAGNETIC_AC_TYPE_NAME, HEAT_TYPE_NAME} <= physics_type_names:
        registry.register_coupling(MAGNETIC_HEAT_INDUCTION)
        registry.register_selftests(_induction_selftest_cases)
    if SOLID_TYPE_NAME in physics_type_names and (
            {MAGNETOSTATICS_TYPE_NAME, MAGNETIC_AC_TYPE_NAME} & physics_type_names):
        registry.register_coupling(MAGNETIC_SOLID_LORENTZ_FORCE)
        registry.register_selftests(_lorentz_selftest_cases)
