"""AC/DC loss -> heat coupling types, each an E13 'sum' contributor into heat volumetric_power right after its source
solves or steps: currents_ac_heat_joule (electric_currents_ac q_joule), currents_transient_heat_joule
(electric_currents_transient Joule loss averaged over the transfer window), magnetic_3d_heat_induction
(magnetic_fields_ac_3d q_eddy + q_magnetic + its surface-term loss) and magnetic_transient_heat_loss
(magnetic_fields_transient eddy + hysteresis loss averaged over the transfer window), magnetic_transient_3d_heat_loss
(these three with the coils' winding loss: definitions_magnetic.WINDING_LOSS_PARAM),
magnetic_h_transient_heat_loss / magnetic_h_transient_3d_heat_loss (the E . J loss of the H-formulation types plus the
Jiles-Atherton hysteresis loss, averaged over the transfer window), magnetic_h_ac_heat_loss / magnetic_h_ac_3d_heat_loss
(the period-averaged q_loss of magnetic_fields_h_ac / _h_ac_3d), magnetic_heat_core_loss
(q_core of the core_loss features of magnetic_fields_ac / _ac_3d / _transient / _transient_3d); transforms
physics/magnetic/loss_couplings.py; discovered and registered by definitions.register."""
from ..model.definition_helpers import is_axisymmetric
from ..model.schema import CouplingType, Issue, effective_coupling_every, valid_every
from ..physics.magnetic.loss_couplings import StateLossHeatSource, TransientLossHeatSource
from .coupling_term import CouplingTerm
from .definitions import HEAT_SOURCE_SUM_TEXT, HEAT_TYPE_NAME, writes_heat_source
from .definitions_magnetic import WINDING_LOSS_PARAM, WINDING_LOSS_TEXT, WINDING_PARAM, winding_loss_issues
from .index_terms import after_source_step, physics_and_type

# = physics.potential.definition_ac / physics.magnetic.definition_ac3d / definition_transient type names (not imported)
CURRENTS_AC_TYPE_NAME = 'electric_currents_ac'
CURRENTS_TRANSIENT_TYPE_NAME = 'electric_currents_transient'
MAGNETIC_AC_3D_TYPE_NAME = 'magnetic_fields_ac_3d'
MAGNETIC_AC_TYPE_NAME = 'magnetic_fields_ac'
MAGNETIC_TRANSIENT_TYPE_NAME = 'magnetic_fields_transient'
CURRENTS_AC_JOULE_NAME = 'currents_ac_heat_joule'      # = selftests_acdc_heat.CURRENTS_AC_JOULE (not imported)
# = selftests_acdc_heat.CURRENTS_TRANSIENT_JOULE and physics.potential.definition_transient.HEAT_JOULE_COUPLING
CURRENTS_TRANSIENT_JOULE_NAME = 'currents_transient_heat_joule'
MAGNETIC_3D_INDUCTION_NAME = 'magnetic_3d_heat_induction'
TRANSIENT_LOSS_NAME = 'magnetic_transient_heat_loss'   # = selftests_acdc_heat.TRANSIENT_LOSS (not imported)
CORE_LOSS_NAME = 'magnetic_heat_core_loss'
CORE_LOSS_FEATURE = 'core_loss'   # = physics.magnetic.definition_core_loss.CORE_LOSS_FEATURE (not imported)
_HEAT_SLOT = 'volumetric_power'
_GEOMETRY_SETTING = 'geometry'
# magnetic_transient_3d_heat_loss: the 3D transient's ohmic loss window (= physics.magnetic.definition_transient3d /
# selftests_acdc_heat names, not imported)
MAGNETIC_TRANSIENT_3D_TYPE_NAME = 'magnetic_fields_transient_3d'
CORE_LOSS_SOURCE_TYPES = (MAGNETIC_AC_TYPE_NAME, MAGNETIC_AC_3D_TYPE_NAME, MAGNETIC_TRANSIENT_TYPE_NAME,
                          MAGNETIC_TRANSIENT_3D_TYPE_NAME)
TRANSIENT_3D_LOSS_NAME = 'magnetic_transient_3d_heat_loss'
# the H-formulation types' E . J loss windows (= physics.magnetic.definition_h / definition_h3d and selftests_acdc_heat
# names, not imported)
MAGNETIC_H_TYPE_NAME = 'magnetic_fields_h_transient'
MAGNETIC_H_3D_TYPE_NAME = 'magnetic_fields_h_transient_3d'
H_LOSS_NAME = 'magnetic_h_transient_heat_loss'
H_3D_LOSS_NAME = 'magnetic_h_transient_3d_heat_loss'
MAGNETIC_H_AC_TYPE_NAME = 'magnetic_fields_h_ac'   # = physics.magnetic.definition_h_ac (not imported)
H_AC_LOSS_NAME = 'magnetic_h_ac_heat_loss'
MAGNETIC_H_AC_3D_TYPE_NAME = 'magnetic_fields_h_ac_3d'   # = physics.magnetic.definition_h_ac3d (not imported)
H_AC_3D_LOSS_NAME = 'magnetic_h_ac_3d_heat_loss'


# ---- create callbacks (worker thread, GPU) ----
def _term(ctx, coupling_spec, every, source_field, transform=None):
    """'sum' contributor of source_field (through transform) into heat volumetric_power, right after the source
    solves / steps when it does so every `every` ticks."""
    return CouplingTerm(coupling_spec.source, source_field, coupling_spec.target, _HEAT_SLOT, transform, every=every,
                        name=coupling_spec.name, contribution='sum',
                        after_source_step=after_source_step(ctx, coupling_spec, every))


def _create_currents_ac_joule(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'q_joule')


def _create_currents_transient_joule(ctx, coupling_spec, values, every):
    """The window-averaged Joule loss of electric_currents_transient (its take_loss_power port, enabled here: the
    solver accumulates the window only for a reader)."""
    ctx.sim.physics[coupling_spec.source].enable_loss_window()
    return _term(ctx, coupling_spec, every, 'q_joule', TransientLossHeatSource())


def _create_magnetic_3d_induction(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'q_eddy', StateLossHeatSource(
        ('q_magnetic',), surface_losses=True, windings=values[WINDING_PARAM]))


def _transient_loss_source(ctx, coupling_spec, windings=None):
    """TransientLossHeatSource that also watches the temperature of superconductors whose law ignores it."""
    from ..physics.magnetic.definition_superconductor import TemperatureWatch
    return TransientLossHeatSource(TemperatureWatch(ctx, coupling_spec.source, coupling_spec.target), windings)


def _create_transient_loss(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'q_eddy', _transient_loss_source(ctx, coupling_spec, values[WINDING_PARAM]))


def _create_h_loss(ctx, coupling_spec, values, every):
    """The window-averaged E . J loss of an H-formulation type (its take_loss_power port; q_loss gives the shape)."""
    return _term(ctx, coupling_spec, every, 'q_loss', _transient_loss_source(ctx, coupling_spec))


def _create_h_ac_loss(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'q_loss')


def _create_core_loss(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'q_core')


# ---- validation (CPU only) ----
def _geometry_issues(vctx, coupling_spec, values):
    """Warning when exactly one of source and heat is axisymmetric (a W/m^3 density means a ring in one and a slab in
    the other)."""
    flags = []
    for name in (coupling_spec.source, coupling_spec.target):
        physics_spec, physics_type = physics_and_type(vctx, name)
        if physics_type is None:
            return []
        if not any(param.name == _GEOMETRY_SETTING for param in physics_type.settings):
            flags.append(False)
            continue
        settings = vctx.values(physics_type.settings, physics_spec.settings)
        if settings is None:   # reported at that physics
            return []
        flags.append(is_axisymmetric(settings))
    if flags[0] == flags[1]:
        return []
    axisymmetric, planar = (coupling_spec.source, coupling_spec.target) if flags[0] else \
        (coupling_spec.target, coupling_spec.source)
    return [Issue('warning', ('coupling', coupling_spec.name),
                  f"'{axisymmetric}' is axisymmetric but '{planar}' is planar: the loss density is applied per element "
                  'as if both had the same geometry; give both physics the same geometry')]


def _transient_loss_issues(vctx, coupling_spec, values):
    """Warning for transfers rarer than the steps of a transient heat (the loss of an interval is known at its end: heat
    gets it one interval late). Error for a second enabled coupling of this type (magnetic_transient_heat_loss,
    _3d_heat_loss, magnetic_h_transient_heat_loss, _3d_heat_loss or currents_transient_heat_joule) reading the same
    source (each transfer restarts the source's loss window, so a second reader would see only what the first left),
    plus the geometry check."""
    readers = [coupling.name for coupling in vctx.spec.couplings
               if coupling.enabled and coupling.type == coupling_spec.type and coupling.source == coupling_spec.source]
    issues = []
    if len(readers) > 1 and readers[0] != coupling_spec.name:
        issues.append(Issue('error', ('coupling', coupling_spec.name),
                            f"'{readers[0]}' already reads the loss of '{coupling_spec.source}': each transfer "
                            f'restarts its loss window, so one {coupling_spec.type} per source physics'))
    source, _ = physics_and_type(vctx, coupling_spec.source)
    heat, heat_type = physics_and_type(vctx, coupling_spec.target)
    every = effective_coupling_every(coupling_spec, source, heat) if source is not None and heat is not None else None
    settings = vctx.values(heat_type.settings, heat.settings) if every is not None and valid_every(heat.every) else None
    if settings is not None and settings.get('time_mode') == 'transient' and every > heat.every:
        issues.append(Issue('warning', ('coupling', coupling_spec.name),
                            f"'{heat.name}' steps {every // heat.every} times per transfer of the mean loss of "
                            f"'{source.name}' (every = {every} against {heat.every}): the loss of each interval heats "
                            'the next one, the first interval gets none and the loss of the last one is missing at the '
                            f"end; give '{heat.name}' every = {every}"))
    return issues + _geometry_issues(vctx, coupling_spec, values)


def _transient_winding_issues(vctx, coupling_spec, values):
    """_transient_loss_issues and the checks of include_winding_loss."""
    return _transient_loss_issues(vctx, coupling_spec, values) + winding_loss_issues(vctx, coupling_spec, values)


def _core_loss_issues(vctx, coupling_spec, values):
    """Warning when the source has no enabled core_loss feature (q_core stays 0), plus the geometry check."""
    physics_spec, physics_type = physics_and_type(vctx, coupling_spec.source)
    issues = []
    if physics_type is not None and not any(feature.enabled and feature.type == CORE_LOSS_FEATURE
                                            for feature in physics_spec.features):
        issues.append(Issue('warning', ('coupling', coupling_spec.name),
                            f"'{coupling_spec.source}' has no enabled core_loss feature: q_core is 0 and this "
                            'coupling adds nothing'))
    return issues + _geometry_issues(vctx, coupling_spec, values)


# ---- types ----
MAGNETIC_TRANSIENT_3D_HEAT_LOSS = CouplingType(
    TRANSIENT_3D_LOSS_NAME, 'Eddy-current loss (magnetic fields transient 3D -> heat)', MAGNETIC_TRANSIENT_3D_TYPE_NAME,
    HEAT_TYPE_NAME,
    summary='Turns the eddy-current, solid-conductor, hysteresis and coil losses of the 3D transient magnetic field, '
            'averaged over the time since the previous transfer, into a heat source of the heat physics.',
    description='Per tetrahedron the mean of sigma |E|^2 (eddy currents and solid conductors, the q_eddy of each step) '
                'plus the hysteretic work rate (the trapezoid int H . dB of each step on Jiles-Atherton elements: the '
                'loop loss over whole cycles, the reversible part averaging out) over the steps since the previous '
                'transfer (take_loss_power) becomes the heat source; '
                + HEAT_SOURCE_SUM_TEXT + ' Its window integral is the eddy_energy plus hysteresis_energy gained over '
                'the window / its length. Each transfer restarts the window: one such coupling per magnetic physics '
                '(validation '
                'error). No step since the last transfer: the heat keeps its last source. ' + WINDING_LOSS_TEXT
                + 'Its time sum is winding_energy.',
    params=(WINDING_LOSS_PARAM,),
    create=_create_transient_loss,
    validate=_transient_winding_issues,
    writes=writes_heat_source,
    mesh_transfer='value')

CURRENTS_AC_HEAT_JOULE = CouplingType(
    CURRENTS_AC_JOULE_NAME, 'Joule heating (AC electric currents -> heat)', CURRENTS_AC_TYPE_NAME, HEAT_TYPE_NAME,
    summary='Turns the resistive and dielectric heating of the AC (or DC, at 0 Hz) currents into a heat source of the '
            'heat physics. '
            'It adds up with the other heating couplings of that heat physics.',
    description='q_joule [W/m^3] of the last electric_currents_ac solve (per element: the period average Re(Y) '
                '|E|^2 / 2 of the peak phasors, the conduction loss Re sigma(omega) plus the dielectric loss omega '
                'eps0 (-Im eps(omega)) of eps_dc_loss / relaxations / poles: microwave heating; at frequency 0 the DC '
                'value '
                'sigma_dc E^2) becomes the heat source. '
                + HEAT_SOURCE_SUM_TEXT + ' Its window integral (2D planar times the thickness setting, '
                'axisymmetric over the rings) is joule_loss (less the share of an infinite-element layer, the '
                'exterior): the time-averaged loss G |dV|^2 / 2 of a contact_layer film and that of a current_shell '
                'are in q_joule, half in each element beside a film facet / interior shell facet. Transfers right '
                'after each currents solve, which repeats only when a material or drive changed (a sigma_dc or '
                'relaxation_tau expression of heat_T closes the electro-thermal loop).',
    create=_create_currents_ac_joule,
    validate=_geometry_issues,
    writes=writes_heat_source,
    mesh_transfer='value')

CURRENTS_TRANSIENT_HEAT_JOULE = CouplingType(
    CURRENTS_TRANSIENT_JOULE_NAME, 'Joule heating (transient electric currents -> heat)', CURRENTS_TRANSIENT_TYPE_NAME,
    HEAT_TYPE_NAME,
    summary='Turns the resistive heating of the time-dependent currents, averaged over the time since the previous '
            'transfer, into a heat source of the heat physics. It adds up with the other heating couplings of that '
            'heat physics.',
    description='Per element the mean of sigma_dc |E|^2 plus the dielectric dispersion\'s losses (relaxation / '
                'pole and Drude-carrier losses, as the AC q_joule: element means of the instantaneous loss of each '
                'accepted step, dt-weighted over the steps and sub-steps since the previous transfer: '
                'take_loss_power) becomes the heat source; ' + HEAT_SOURCE_SUM_TEXT + ' Its window integral (2D '
                'planar times the thickness setting, axisymmetric over the rings) is the gain of dissipated_energy '
                'over the window / its length, less the share of an infinite-element layer (the exterior, not heat in '
                'the drawn region); the losses of contact_layer films (G dV^2) and current_shells are in it, half in '
                'each element beside a film facet / interior shell facet. The eps_inf displacement current '
                'dissipates nothing; with dielectric dispersion the polarisation losses (dielectric_loss) are heat '
                'too. Transient heat: each heat step gets the mean '
                'loss of its window (every 1: the previous currents step). Steady heat (time_mode stationary): each '
                'heat solve follows the mean loss of its window, a quasi-static temperature: choose the every (here, '
                'or through the heat every) so a window spans whole periods of a periodic drive (e.g. every = the '
                'study steps: the mean over the whole run). Each transfer restarts the window: one such coupling per '
                'currents physics (validation error). No step since the last transfer: the heat keeps its last '
                'source. A sigma_dc expression of heat_T closes the electro-thermal loop (each change rebuilds and '
                'refactorises the currents operators).',
    create=_create_currents_transient_joule,
    validate=_transient_loss_issues,
    writes=writes_heat_source,
    mesh_transfer='value')

MAGNETIC_3D_HEAT_INDUCTION = CouplingType(
    MAGNETIC_3D_INDUCTION_NAME, 'Induction heating (magnetic fields AC 3D -> heat)', MAGNETIC_AC_3D_TYPE_NAME,
    HEAT_TYPE_NAME,
    summary='Turns the eddy-current and magnetic losses of the 3D alternating magnetic field, and those of its '
            'impedance boundaries and thin layers, into a heat source of the heat physics, together with the heat of '
            'the coil wires. It adds up with the other heating couplings of that heat physics.',
    description='q_eddy + q_magnetic [W/m^3] of the last magnetic_fields_ac_3d solve (period averages per tetrahedron) '
                'plus the loss of its impedance_boundary / thin_layer faces become the heat source; a face loss goes '
                'into the element beside the face as a volume density: an impedance conductor object into its own '
                '(unsolved) element across the face, its skin, an outer face into the solved element beside it, an '
                'interior thin-layer face half into each element beside it. '
                + HEAT_SOURCE_SUM_TEXT + ' Its integral over the drawn window is eddy_loss + magnetic_loss + the '
                '<feature>_loss of those faces (those scalars count the mirror images too; the face losses are not '
                'in eddy_loss). Solid conductors are part of q_eddy. ' + WINDING_LOSS_TEXT + 'Transfers right '
                'after each magnetic solve, which repeats only when a material or source changed.',
    params=(WINDING_LOSS_PARAM,),
    create=_create_magnetic_3d_induction,
    validate=winding_loss_issues,
    writes=writes_heat_source,
    mesh_transfer='value')

MAGNETIC_TRANSIENT_HEAT_LOSS = CouplingType(
    TRANSIENT_LOSS_NAME, 'Eddy and hysteresis loss (magnetic fields transient -> heat)', MAGNETIC_TRANSIENT_TYPE_NAME,
    HEAT_TYPE_NAME,
    summary='Turns the eddy-current, hysteresis and coil losses of the transient magnetic field, averaged over the '
            'time since the previous transfer, into a heat source of the heat physics.',
    description='Per element the mean of sigma (dA/dt)^2 (exact P1 element integral) plus, on Jiles-Atherton '
                'elements, the step work int H . dB, over the steps since the previous transfer (take_loss_power), '
                'becomes the heat source; ' + HEAT_SOURCE_SUM_TEXT + ' Choose the every (here, or through the heat '
                'every) so a window spans whole periods of the drive: the step work is the hysteresis loss only over '
                'whole periods, other windows also carry the change of stored magnetic energy (either sign). Each '
                'transfer restarts the window: one such coupling per magnetic physics (validation error). No step '
                'since the last transfer: the heat keeps its last source. ' + WINDING_LOSS_TEXT + 'Its time sum is '
                'winding_energy. A moving band (air) has no loss, rotor losses stay on the '
                'rotor elements as meshed (rotor frame).',
    params=(WINDING_LOSS_PARAM,),
    create=_create_transient_loss,
    validate=_transient_winding_issues,
    writes=writes_heat_source,
    mesh_transfer='value')


_H_LOSS_TEXT = (
    'Per element the mean of E . J over the steps since the previous transfer (take_loss_power: the element density '
    'q_loss of every accepted sub-step, dt-weighted) becomes the heat source: rho |J|^2 of the normal conductors (1 '
    '/ sigma_dc), the E-J power-law loss of the superconductors and the air_resistivity loss rho_air |J|^2 of every '
    'other element (air, iron, insulators). The air share is kept, so the heat is exactly the dissipation loss_energy '
    'counts (at a sound air_resistivity it is small: check q_loss there); an infinite-element layer and the elements '
    'beyond it give 0 (the exterior, not heat in the drawn region). Saturable materials (saturation_polarization, '
    'bh_curve) have no hysteresis and add no loss. ')
_H_WINDOW_TEXT = (
    ' Choose the every (here, or through the heat every) so a window spans whole periods of a periodic drive (AC loss '
    'per cycle) or the stretch of interest. Each transfer restarts the window: one such coupling per magnetic physics '
    '(validation error). No step since the last transfer: the heat keeps its last source. Two-way: a sigma_dc (or '
    'mu_dc) expression of heat_T is re-read when the temperature changes, and each change rebuilds the H operators and '
    "refactorises (not priced by the run-time estimate). A superconductor quenches when its critical_current_density "
    '(or its table temperature) is an expression of heat_T and it has a normal_resistivity; with a law that ignores '
    'the temperature it stays superconducting however hot it gets (a warning says so at a rise of 1 K).')

MAGNETIC_H_TRANSIENT_HEAT_LOSS = CouplingType(
    H_LOSS_NAME, 'Conductor and superconductor loss (magnetic fields H formulation -> heat)', MAGNETIC_H_TYPE_NAME,
    HEAT_TYPE_NAME,
    summary='Turns the resistive, superconductor and hysteresis losses of the H-formulation field, averaged over the '
            'time since the previous transfer, into a heat source of the heat physics. It adds up with the other '
            'heating couplings of that heat physics.',
    description=_H_LOSS_TEXT + HEAT_SOURCE_SUM_TEXT + ' Its integral over the drawn window (planar times the thickness '
                'setting, axisymmetric over the rings) is the gain of loss_energy + hysteresis_energy (the hysteresis '
                'loss of materials with ja_ms, not in q_loss) over the window / its length / the window mirror '
                'factor (the energies count the mirror images, 2 per model mirror plane, and the periodic copies; '
                'the heat source only the drawn part), less the share of an infinite-element layer. '
                'A DC transport current I through a conductor of resistance R per thickness gives I^2 R once the '
                'field has settled.' + _H_WINDOW_TEXT,
    create=_create_h_loss,
    validate=_transient_loss_issues,
    writes=writes_heat_source,
    mesh_transfer='value')

MAGNETIC_H_TRANSIENT_3D_HEAT_LOSS = CouplingType(
    H_3D_LOSS_NAME, 'Conductor and superconductor loss (magnetic fields H formulation 3D -> heat)',
    MAGNETIC_H_3D_TYPE_NAME, HEAT_TYPE_NAME,
    summary='Turns the resistive, superconductor and hysteresis losses of the 3D H-formulation field, averaged over '
            'the time since the previous transfer, into a heat source of the heat physics. It adds up with the other '
            'heating couplings of that heat physics.',
    description=_H_LOSS_TEXT.replace('Per element', 'Per tetrahedron', 1) + HEAT_SOURCE_SUM_TEXT
                + ' Its integral over the drawn window is the gain of loss_energy + hysteresis_energy (the hysteresis '
                'loss of materials with ja_ms, not in q_loss) over the window / its length / the window mirror factor '
                '(the energies count the mirror images and the periodic copies; the heat source only the drawn part), '
                'less the share of an infinite-element layer. A DC transport current through a '
                'crossing conductor heats it with I^2 R once the field has settled (the air beside it carries a '
                'parallel share of the current, about (rho_conductor / rho_air) x (air area / conductor area)).'
                + _H_WINDOW_TEXT,
    create=_create_h_loss,
    validate=_transient_loss_issues,
    writes=writes_heat_source,
    mesh_transfer='value')


MAGNETIC_H_AC_HEAT_LOSS = CouplingType(
    H_AC_LOSS_NAME, 'Conductor loss (magnetic fields H formulation AC -> heat)', MAGNETIC_H_AC_TYPE_NAME,
    HEAT_TYPE_NAME,
    summary='Turns the resistive loss of the alternating H-formulation field into a heat source of the heat physics. '
            'It adds up with the other heating couplings of that heat physics.',
    description='q_loss [W/m^3] of the last magnetic_fields_h_ac solve (per element the period average rho |J|^2 / 2 '
                'of the peak phasors: the conductors and the air_resistivity loss of every other element, small at a '
                'sound air_resistivity: scalar air_loss_power; 0 in an infinite-element layer and beyond it) becomes '
                'the heat source. ' + HEAT_SOURCE_SUM_TEXT + ' Its integral over the drawn window (planar times the '
                'thickness setting, axisymmetric over the rings) is loss_power / the window mirror factor (2 per model '
                'mirror plane) / the periodic copies, less the share of an infinite-element layer. Transfers right '
                'after each magnetic solve, which repeats only when a material changed: a sigma_dc expression of '
                'heat_T closes the loop (each change rebuilds the operator). Stationary study: one fixed point; '
                'time-dependent: heat steps with the loss of the latest solve.',
    create=_create_h_ac_loss,
    validate=_geometry_issues,
    writes=writes_heat_source,
    mesh_transfer='value')


MAGNETIC_H_AC_3D_HEAT_LOSS = CouplingType(
    H_AC_3D_LOSS_NAME, 'Conductor loss (magnetic fields H formulation AC, 3D -> heat)', MAGNETIC_H_AC_3D_TYPE_NAME,
    HEAT_TYPE_NAME,
    summary='Turns the resistive loss of the alternating 3D H-formulation field into a heat source of the heat '
            'physics. It adds up with the other heating couplings of that heat physics.',
    description='q_loss [W/m^3] of the last magnetic_fields_h_ac_3d solve (per element the period average rho |J|^2 / '
                '2 of the peak phasors: the conductors and the air_resistivity loss of every other element, small at a '
                'sound air_resistivity: scalar air_loss_power; 0 in an infinite-element layer and beyond it) becomes '
                'the heat source, on the same tetrahedron mesh. ' + HEAT_SOURCE_SUM_TEXT + ' Its integral over the '
                'drawn window is loss_power / the window mirror factor (2 per model mirror plane) / the periodic '
                'copies, less the share of an infinite-element layer. Transfers right after each magnetic solve, '
                'which repeats only when a material changed: a sigma_dc expression of heat_T closes the loop (each '
                'change rebuilds the operator). Stationary study: one fixed point; time-dependent: heat steps with '
                'the loss of the latest solve.',
    create=_create_h_ac_loss,
    validate=_geometry_issues,
    writes=writes_heat_source,
    mesh_transfer='value')


MAGNETIC_HEAT_CORE_LOSS = CouplingType(
    CORE_LOSS_NAME, 'Core (iron) loss (magnetic fields -> heat)', CORE_LOSS_SOURCE_TYPES, HEAT_TYPE_NAME,
    summary='Turns the iron loss of the core_loss features (Steinmetz, iGSE or Bertotti) into a heat source of the '
            'heat physics. It adds up with the other heating couplings of that heat physics.',
    description='q_core [W/m^3] of the source becomes the heat source: magnetic_fields_ac / _ac_3d the period average '
                'from the peak B of the last solve, magnetic_fields_transient / _transient_3d the mean over the latest '
                'closed window of the B(t) waveform (0 before the first window closes). ' + HEAT_SOURCE_SUM_TEXT
                + ' Its integral is the sum of the <feature>_loss scalars. Transfers right after each source solve or '
                'step. The core-loss model replaces the resolved iron loss it describes: with '
                'magnetic_transient_heat_loss / _3d_heat_loss or an eddy / '
                'induction coupling on the same source, a core_loss region that also has sigma_dc or Jiles-Atherton '
                'hysteresis counts that loss twice (give the core sigma_dc 0 and no hysteresis).',
    create=_create_core_loss,
    validate=_core_loss_issues,
    writes=writes_heat_source,
    mesh_transfer='value')


def _currents_selftest_cases():
    """The currents_ac_heat_joule SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_acdc_heat import CURRENTS_AC_HEAT_CASES
    return CURRENTS_AC_HEAT_CASES


def _transient_selftest_cases():
    """The magnetic_transient_heat_loss SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_acdc_heat import TRANSIENT_HEAT_CASES
    return TRANSIENT_HEAT_CASES


def _currents_transient_selftest_cases():
    """The currents_transient_heat_joule SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_acdc_heat import CURRENTS_TRANSIENT_HEAT_CASES
    return CURRENTS_TRANSIENT_HEAT_CASES


def _magnetic_3d_induction_selftest_cases():
    """The magnetic_3d_heat_induction SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_acdc_heat import MAGNETIC_3D_INDUCTION_CASES
    return MAGNETIC_3D_INDUCTION_CASES


def _transient_3d_selftest_cases():
    """The magnetic_transient_3d_heat_loss SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_acdc_heat import TRANSIENT_3D_HEAT_CASES
    return TRANSIENT_3D_HEAT_CASES


def _h_selftest_cases():
    """The magnetic_h_transient_heat_loss SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_acdc_heat import H_HEAT_CASES
    return H_HEAT_CASES


def _h_3d_selftest_cases():
    """The magnetic_h_transient_3d_heat_loss SelfTestCases (imported on the first registry.selftests())."""
    from .selftests_acdc_heat import H_3D_HEAT_CASES
    return H_3D_HEAT_CASES


def register(registry, physics):
    """Each coupling (+ its selftest loader; magnetic_h_ac_heat_loss / _h_ac_3d_heat_loss and magnetic_heat_core_loss
    have none) when heat and its source type are registered (physics: definitions.RegisteredPhysics)."""
    names = physics.names
    if HEAT_TYPE_NAME not in names:
        return
    if CURRENTS_AC_TYPE_NAME in names:
        registry.register_coupling(CURRENTS_AC_HEAT_JOULE)
        registry.register_selftests(_currents_selftest_cases)
    if CURRENTS_TRANSIENT_TYPE_NAME in names:
        registry.register_coupling(CURRENTS_TRANSIENT_HEAT_JOULE)
        registry.register_selftests(_currents_transient_selftest_cases)
    if MAGNETIC_AC_3D_TYPE_NAME in names:
        registry.register_coupling(MAGNETIC_3D_HEAT_INDUCTION)
        registry.register_selftests(_magnetic_3d_induction_selftest_cases)
    if MAGNETIC_TRANSIENT_3D_TYPE_NAME in names:
        registry.register_coupling(MAGNETIC_TRANSIENT_3D_HEAT_LOSS)
        registry.register_selftests(_transient_3d_selftest_cases)
    if MAGNETIC_TRANSIENT_TYPE_NAME in names:
        registry.register_coupling(MAGNETIC_TRANSIENT_HEAT_LOSS)
        registry.register_selftests(_transient_selftest_cases)
    if MAGNETIC_H_TYPE_NAME in names:
        registry.register_coupling(MAGNETIC_H_TRANSIENT_HEAT_LOSS)
        registry.register_selftests(_h_selftest_cases)
    if MAGNETIC_H_3D_TYPE_NAME in names:
        registry.register_coupling(MAGNETIC_H_TRANSIENT_3D_HEAT_LOSS)
        registry.register_selftests(_h_3d_selftest_cases)
    if MAGNETIC_H_AC_TYPE_NAME in names:
        registry.register_coupling(MAGNETIC_H_AC_HEAT_LOSS)
    if MAGNETIC_H_AC_3D_TYPE_NAME in names:
        registry.register_coupling(MAGNETIC_H_AC_3D_HEAT_LOSS)
    if any(name in names for name in CORE_LOSS_SOURCE_TYPES):
        registry.register_coupling(MAGNETIC_HEAT_CORE_LOSS)
