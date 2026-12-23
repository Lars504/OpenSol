"""Coupling types of drift_diffusion: with the EM types em_semiconductor_generation (absorbed optical power ->
photogeneration) and semiconductor_em_plasma_dispersion (free carriers -> EM index, an E13 'index' contributor); with
heat the self-heating pair semiconductor_heat_dissipation (Joule + recombination heat, a 'sum' contributor) and
heat_semiconductor_temperature (local lattice temperature); discovered and registered by definitions.register."""
from ..model.definition_helpers import evaluates_to, merged_materials
from ..model.schema import (TIME_DEPENDENT_STUDY, CouplingType, Issue, Param, effective_coupling_every,
                            valid_every)
from ..physics.em.library_nonlinear import with_library_chi3
from ..physics.semiconductor.couplings import (PLASMA_ELECTRON_COEFFICIENT, PLASMA_HOLE_COEFFICIENT,
                                               PLASMA_HOLE_EXPONENT, make_generation_transform, make_plasma_transform)
from ..physics.semiconductor.solver import DEFAULT_MAXIMUM_TEMPERATURE, LATTICE_TEMPERATURE_SLOT
from .coupling_term import CouplingTerm
from .definitions import (HEAT_SOURCE_SUM_TEXT, HEAT_TYPE_NAME, INDEX_SUM_TEXT, absorbed_power_reader_issues,
                          dispersive_background_issues, source_steps_in_time, writes_heat_source)
from .index_terms import (after_source_step, index_contributor, index_slots, physics_and_type, target_type,
                          writes_index_slots)

DRIFT_DIFFUSION_TYPE_NAME = 'drift_diffusion'   # = physics.semiconductor.definition.DRIFT_DIFFUSION_TYPE_NAME
GENERATION_TYPE_NAME = 'em_semiconductor_generation'
PLASMA_TYPE_NAME = 'semiconductor_em_plasma_dispersion'
TWO_PHOTON_TYPE_NAME = 'em_semiconductor_two_photon_generation'   # definitions_two_photon
NONLINEAR_OPTICS_TYPE_NAME = 'em_fdfd_nonlinear'   # = physics.nlfd.definition.TYPE_NAME (not imported here)
DISSIPATION_TYPE_NAME = 'semiconductor_heat_dissipation'
TEMPERATURE_TYPE_NAME = 'heat_semiconductor_temperature'
_EM_HEAT_TYPE_NAME = 'em_heat_joule'          # = definitions' coupling type name
_GENERATION_SLOT = 'generation'


# ---- create callbacks (worker thread, the run backend) ----
def _create_generation(ctx, coupling_spec, values, every):
    """Overwriting CouplingTerm q_accum -> generation (q_accum only makes the runner enable FDTD loss accounting)."""
    source = ctx.sim.physics[coupling_spec.source]
    if ctx.spec.physics_by_name(coupling_spec.source).type == NONLINEAR_OPTICS_TYPE_NAME:
        from ..physics.nlfd.absorption import makes_pairs
        if source.free_carriers is not None or makes_pairs(source):
            raise ValueError(f"coupling '{coupling_spec.name}': {_ONE_PAIR_PER_PHOTON.format(source.name)}")
    transform = make_generation_transform(values['photon_wavelength'], values['quantum_efficiency'],
                                          ctx.domain.materials.shape, ctx.xp)   # (nx, ny), or (n_elements,)
    return CouplingTerm(coupling_spec.source, 'q_accum', coupling_spec.target, _GENERATION_SLOT, transform,
                        every=every, name=coupling_spec.name)


def _create_plasma(ctx, coupling_spec, values, every):
    """One 'index' contributor per index slot of the target (the same isotropic dn), a CouplingGroup when several."""
    transform = make_plasma_transform(values['electron_coefficient'], values['hole_coefficient'],
                                      values['hole_exponent'], ctx.domain.materials.shape, ctx.xp)
    return index_contributor(ctx, coupling_spec, every, 'N', lambda slot: transform)


def _create_dissipation(ctx, coupling_spec, values, every):
    """'sum' contributor into volumetric_power: DriftDiffusionPhysics.heat_density of the last solve ('V' is any field
    of it: the term transfers after each solve); a transient source gives the mean heat since the last transfer."""
    escape, peltier = float(values['radiative_escape']), bool(values['peltier_heat'])
    ctx.sim.physics[coupling_spec.source].enable_heat_source(peltier, escape)
    return CouplingTerm(coupling_spec.source, 'V', coupling_spec.target, 'volumetric_power',
                        lambda potential, source, target: source.heat_density(escape, peltier), every=every,
                        name=coupling_spec.name, contribution='sum')


def _create_temperature(ctx, coupling_spec, values, every):
    """Overwriting CouplingTerm heat T -> lattice_temperature, also before the first step of a time-dependent run."""
    ctx.sim.physics[coupling_spec.target].maximum_temperature = float(values['maximum_temperature'])
    return CouplingTerm(coupling_spec.source, 'T', coupling_spec.target, LATTICE_TEMPERATURE_SLOT, every=every,
                        name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every),
                        initial_transfer=True)


# ---- validation (CPU only) ----
_ONE_PAIR_PER_PHOTON = (
    "the absorbed power of '{0}' holds two-photon and free-carrier absorption, but this coupling counts one pair per "
    'absorbed photon (two photons make one pair, free-carrier absorption none): use ' + TWO_PHOTON_TYPE_NAME)


def two_photon_media(vctx, physics_spec, physics_type):
    """(absorbing, own_carriers): names of the enabled chi3_medium features of an em_fdfd_nonlinear physics that absorb
    two photons (Im chi_xxxx != 0: every tensor form scales its loss with it; library data filled in) and of those with
    fixed-lifetime free carriers; a feature whose values or library data do not resolve is reported there and
    skipped."""
    params = next((feature.params for feature in physics_type.features if feature.name == 'chi3_medium'), ())
    absorbing, own_carriers = [], []
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type == 'chi3_medium'):
            continue
        values = vctx.values(params, feature.params)
        if values is None:
            continue
        try:
            values = with_library_chi3(vctx.spec, feature.selection, values)
        except ValueError:
            continue
        if values['tpa_beta' if values['strength'] == 'n2_beta' else 'chi3_imag'] != 0.0:
            absorbing.append(feature.name)
        if values['free_carriers'] and values['carrier_lifetime'] > 0.0:
            own_carriers.append(feature.name)
    return absorbing, own_carriers


def _nonlinear_source_issues(vctx, coupling_spec, source_spec, photon_wavelength):
    """em_semiconductor_generation from em_fdfd_nonlinear. Errors: two-photon or free-carrier absorption in its
    absorbed power, no photon_wavelength (the channels have several); warning: several channels, one photon energy."""
    path = ('coupling', coupling_spec.name)
    source_type = physics_and_type(vctx, coupling_spec.source)[1]
    settings = vctx.values(source_type.settings, source_spec.settings) or {}
    issues = []
    if settings.get('coupling_mode') == 'pump_depleted' and any(two_photon_media(vctx, source_spec, source_type)):
        issues.append(Issue('error', path, _ONE_PAIR_PER_PHOTON.format(source_spec.name)))
    if settings.get('coupling_mode') == 'pump_depleted' and any(
            feature.enabled and feature.type == 'chi3_medium' and feature.params.get('raman', 'off') != 'off'
            for feature in source_spec.features):
        issues.append(Issue('error', path, f"the absorbed power of '{source_spec.name}' holds the heat of Raman "
                                           'scattering, which makes no electron-hole pairs, but this coupling counts '
                                           "one pair per photon energy: set raman 'off' there"))
    if photon_wavelength is None:
        issues.append(Issue('error', path, f"'{source_spec.name}' has a frequency per channel: set photon_wavelength "
                                           '(the vacuum wavelength of the channel that is absorbed)'))
    elif _channel_count(source_spec) > 1:
        issues.append(Issue('warning', path, f"every channel of '{source_spec.name}' counts with the photon energy of "
                                             'photon_wavelength: right only when one channel is absorbed'))
    return issues


def _channel_count(physics_spec):
    return sum(1 for feature in physics_spec.features if feature.enabled and feature.type == 'harmonic_channel')


def _partner_missing(vctx, coupling_spec, partner_type) -> bool:
    """True without an enabled partner_type coupling the other way between the two physics."""
    return not any(other.enabled and other.type == partner_type and other.source == coupling_spec.target
                   and other.target == coupling_spec.source for other in vctx.spec.couplings)


def _validate_dissipation(vctx, coupling_spec, values):
    """Errors: carriers integrated in time whose heat a second coupling takes or a transfer more frequent than the heat
    steps replaces, Peltier heat without N_c, N_v; warning: light turned into carriers whose absorbed
    power no em_heat_joule brings into the same heat physics; info: the way back (heat_semiconductor_temperature) is
    missing."""
    path = ('coupling', coupling_spec.name)
    source_spec, _ = physics_and_type(vctx, coupling_spec.source)
    if source_spec is None:
        return []
    issues = []
    if vctx.study_type == TIME_DEPENDENT_STUDY and source_steps_in_time(vctx, source_spec):
        issues.extend(_transient_heat_issues(vctx, coupling_spec, source_spec))
    if values['peltier_heat']:
        for material, properties, _ in merged_materials(vctx):
            if properties is None or not evaluates_to(properties.get('n_intrinsic'), vctx.parameters,
                                                      lambda value: value > 0.0):
                continue
            missing = [name for name in ('dos_conduction', 'dos_valence') if properties.get(name) is None]
            if missing:
                issues.append(Issue('error', ('material', material.name),
                                    f"material '{material.name}' is a semiconductor but sets no {', '.join(missing)}: "
                                    f"the Peltier heat of '{coupling_spec.name}' reads them; set them or turn "
                                    'peltier_heat off'))
    for other in vctx.spec.couplings:
        if (other.enabled and other.type in (GENERATION_TYPE_NAME, TWO_PHOTON_TYPE_NAME)
                and other.target == coupling_spec.source
                and not any(joule.enabled and joule.type == _EM_HEAT_TYPE_NAME and joule.source == other.source
                            and joule.target == coupling_spec.target for joule in vctx.spec.couplings)):
            issues.append(Issue('warning', path,
                                f"'{other.name}' turns light into carriers, but its absorbed power does not reach "
                                f"'{coupling_spec.target}': this coupling holds the electrical power only; add an "
                                f"{_EM_HEAT_TYPE_NAME} coupling from '{other.source}'"))
    if _partner_missing(vctx, coupling_spec, TEMPERATURE_TYPE_NAME):
        issues.append(Issue('info', path, f"one way: '{coupling_spec.source}' does not see the temperature of "
                                          f"'{coupling_spec.target}'; add a {TEMPERATURE_TYPE_NAME} coupling back for "
                                          'self-heating'))
    return issues


def _transient_heat_issues(vctx, coupling_spec, source_spec) -> list:
    """Errors of the heat of a transient (time_stepping), which each transfer takes as the mean since the last one: a
    second reader, or transfers more frequent than the heat steps (only the last one before a step would count)."""
    path = ('coupling', coupling_spec.name)
    issues = []
    if any(other.enabled and other.name != coupling_spec.name and other.type == DISSIPATION_TYPE_NAME
           and other.source == coupling_spec.source for other in vctx.spec.couplings):
        issues.append(Issue('error', path, f"'{source_spec.name}' has time_stepping 'transient' and sends its heat "
                                           'through several couplings: each transfer takes the energy since the last '
                                           'one, so only one can read it'))
    target_spec, _ = physics_and_type(vctx, coupling_spec.target)
    every = None if target_spec is None else effective_coupling_every(coupling_spec, source_spec, target_spec)
    if every is not None and valid_every(target_spec.every) and every < target_spec.every:
        issues.append(Issue('error', path, f"every = {every} is below the every = {target_spec.every} of "
                                           f"'{target_spec.name}': the heat of the transfers between two of its steps "
                                           f'would be lost; leave every empty or set it to {target_spec.every}'))
    return issues


def _validate_temperature(vctx, coupling_spec, values):
    """Info when no dissipation coupling returns the heat; the rules of the slot are drift_diffusion's validation."""
    if not _partner_missing(vctx, coupling_spec, DISSIPATION_TYPE_NAME):
        return []
    return [Issue('info', ('coupling', coupling_spec.name),
                  f"one way: the heat of '{coupling_spec.target}' does not reach '{coupling_spec.source}'; add a "
                  f'{DISSIPATION_TYPE_NAME} coupling back for self-heating')]


def _validate_generation(vctx, coupling_spec, values):
    """Errors: a time-stepped (FDTD) source without photon_wavelength, or whose absorbed power another coupling also
    takes (definitions.absorbed_power_reader_issues), or nonlinear optics (_nonlinear_source_issues). The writer rule
    is model.validate's (`writes`)."""
    try:
        source_spec = vctx.spec.physics_by_name(coupling_spec.source)
    except KeyError:
        return []
    issues = []
    if values['photon_wavelength'] is None and source_steps_in_time(vctx, source_spec):
        issues.append(Issue('error', ('coupling', coupling_spec.name),
                            f"source '{source_spec.name}' steps in time and has no single solve frequency: set "
                            'photon_wavelength (the vacuum wavelength of the light)'))
    if source_spec.type == NONLINEAR_OPTICS_TYPE_NAME:
        issues.extend(_nonlinear_source_issues(vctx, coupling_spec, source_spec, values['photon_wavelength']))
    return issues + absorbed_power_reader_issues(vctx, coupling_spec)


def _validate_plasma(vctx, coupling_spec, values):
    """Error when the target type has no index slot (the writer rule is model.validate's, through `writes`); warnings
    for dispersive semiconductors and for the channels of a nonlinear target at several wavelengths."""
    path = ('coupling', coupling_spec.name)
    physics_type = target_type(vctx, coupling_spec)
    if physics_type is None:
        return []
    if index_slots(physics_type):
        issues = dispersive_background_issues(
            vctx, path, 'the plasma-dispersion transfer shifts',
            'an index change too small by about n(omega) / n0: scale electron_coefficient and hole_coefficient by '
            'that ratio at the wavelength of interest', ('n_intrinsic',), target_type=physics_type)
        target_spec = vctx.spec.physics_by_name(coupling_spec.target)
        if physics_type.name == NONLINEAR_OPTICS_TYPE_NAME and _channel_count(target_spec) > 1:
            issues.append(Issue('warning', path,
                                f"every channel of '{target_spec.name}' gets the same dn, although free carriers act "
                                'as the wavelength squared: right only for channels near the wavelength of the '
                                'coefficients; with a chi3 medium in pump_depleted, semiconductor_em_free_carriers '
                                'scales dn and the absorption per channel'))
        return issues
    return [Issue('error', path,
                  f"target physics '{coupling_spec.target}' ({physics_type.name}) has no permittivity slot; its source "
                  f"slots: {', '.join(physics_type.source_slots) or 'none'}")]


def _writes_generation(vctx, coupling_spec):
    return {_GENERATION_SLOT: ''}


def _writes_temperature(vctx, coupling_spec):
    return {LATTICE_TEMPERATURE_SLOT: ''}


# ---- types ----
def _generation_type(absorbing_em_types):
    return CouplingType(
        GENERATION_TYPE_NAME, 'Photogeneration (electromagnetic waves -> semiconductor)', absorbing_em_types,
        DRIFT_DIFFUSION_TYPE_NAME,
        params=(
            Param('photon_wavelength', 'float', None, label='Photon wavelength', unit='m', min=0.0,
                  min_exclusive=True, optional=True,
                  help='Vacuum wavelength of the absorbed light: hbar omega = 2 pi hbar c / wavelength; null = the '
                       'em_fdfd solve wavelength. Required for an em_fdtd source (validation error).',
                  tip='Wavelength of the light in vacuum, which sets the energy of each photon. Leave empty to use '
                      "the wavelength of the frequency-domain wave physics."),
            Param('quantum_efficiency', 'float', 1.0, label='Quantum efficiency', unit='1', min=0.0, max=1.0,
                  help='Electron-hole pairs per absorbed photon; 1 for band-to-band absorption. Free-carrier or metal '
                       'absorption creates no pairs: keep such cells non-semiconductor (ignored) or lower it.',
                  tip='Fraction of the absorbed photons that create an electron and a hole; 1 for normal '
                      'band-to-band absorption.')),
        summary='Turns the light absorbed by a wave physics into electron-hole pairs in the semiconductor, as in a '
                "photodetector. With a frequency-domain wave physics, use a 'Stationary' study.",
        description='G = quantum_efficiency * q_abs / (hbar omega) [1/(m^3 s)], q_abs the absorbed power density via '
                    'take_absorbed_power (em_fdfd: the time average of the last solve; em_fdtd: the mean since the '
                    'last transfer, which a second reader of the same source would reset: validation error). '
                    "Overwrites the drift_diffusion slot 'generation' (one writer; generation features add "
                    'separately), only on free semiconductor cells (n_intrinsic > 0, not held by an ohmic contact). '
                    'Every absorbing cell counts: give the semiconductor its band-to-band loss (sigma_e / Im eps) at '
                    'the wavelength (library germanium and in53_ga47_as hold theirs at 1.55 um; library silicon is '
                    'lossless). Two-photon absorption makes one pair per two photons: not from em_fdfd_nonlinear with '
                    'two-photon or free-carrier absorption (validation error; use ' + TWO_PHOTON_TYPE_NAME + '). '
                    'Use a stationary study (with a plasma-dispersion coupling back it iterates to the '
                    'fixed point); frequency_domain is a validation error.',
        create=_create_generation, validate=_validate_generation, writes=_writes_generation,
        mesh_transfer='value', reads_absorbed_power=True)


def _plasma_type(em_types):
    return CouplingType(
        PLASMA_TYPE_NAME, 'Free-carrier plasma dispersion (semiconductor -> electromagnetic waves)',
        DRIFT_DIFFUSION_TYPE_NAME, em_types,
        params=(
            Param('electron_coefficient', 'float', PLASMA_ELECTRON_COEFFICIENT, label='Electron index coefficient',
                  unit='m^3', min=0.0,
                  help='a in dn = -(a N + b P^c), N [1/m^3]; default = Soref-Bennett silicon at 1.55 um (8.8e-22 '
                       'cm^3); 6.2e-28 at 1.31 um.',
                  tip='Index decrease per free electron density. The default is silicon at 1550 nm.'),
            Param('hole_coefficient', 'float', PLASMA_HOLE_COEFFICIENT, label='Hole index coefficient',
                  unit='m^2.4', min=0.0,
                  help='b, P [1/m^3]; default 8.5e-18 * (1e-6)^0.8 = Soref-Bennett silicon at 1.55 um (8.5e-18 with P '
                       'in cm^-3); 6.0e-18 * (1e-6)^0.8 = 9.51e-23 at 1.31 um.',
                  tip='Index decrease per free hole density (raised to the hole exponent). The default is silicon '
                      'at 1550 nm.'),
            Param('hole_exponent', 'float', PLASMA_HOLE_EXPONENT, label='Hole exponent', unit='1', min=0.0,
                  help='c; 0.8 for silicon. Changing it changes the unit of hole_coefficient.',
                  tip='Exponent of the hole density in the index change; 0.8 for silicon.')),
        summary='Lowers the refractive index of a wave physics where the semiconductor holds free electrons and '
                'holes, as in a silicon modulator. The defaults are silicon at 1550 nm.',
        description='dn = -(electron_coefficient N + hole_coefficient P^hole_exponent) from the electron / hole '
                    'densities of the last drift_diffusion solve (0 outside the semiconductor; edge-extended into '
                    'the PML ring), the same for every permittivity component (E_z: eps_r_update; H_z: eps_xx_update '
                    '/ eps_yy_update; em_modes: all three; em_fdfd_nonlinear: one dn for every channel, see '
                    'semiconductor_em_free_carriers for one per wavelength with its loss). ' + INDEX_SUM_TEXT
                    + ' Densities are absolute (dn relative to carrier-free material; library silicon is undoped). '
                    'Free-carrier absorption (Soref-Bennett dalpha = 8.5e-18 N + 6.0e-18 P [1/cm], N, P in 1/cm^3) is '
                    'not included (no loss slot): give the material a state-dependent sigma_e = n eps0 c0 dalpha, for '
                    'silicon at 1.55 um '
                    'sigma_e = 7.85e-24 * semiconductor_N + 5.54e-24 * semiconductor_P [S/m] (N, P in 1/m^3; plus any '
                    'background loss). Stationary study: one fixed-point iteration behind; mode_analysis / '
                    'frequency_domain: once after the background solve.',
        create=_create_plasma, validate=_validate_plasma, writes=writes_index_slots,
        mesh_transfer='field')   # N and the P it reads interpolated onto the EM mesh


SEMICONDUCTOR_HEAT_DISSIPATION = CouplingType(
    DISSIPATION_TYPE_NAME, 'Self-heating (semiconductor -> heat)', DRIFT_DIFFUSION_TYPE_NAME, HEAT_TYPE_NAME,
    params=(
        Param('peltier_heat', 'bool', True, label='Peltier heat',
              help='Add -div(Pi_n J_n + Pi_p J_p), Pi_n,p = -+(k T / q)(5/2 - eta_n,p) with eta = (E_F - E_c) / kT and '
                   '(E_v - E_F) / kT: it only moves heat (integral 0; cools a pn junction where carriers climb the '
                   'barrier, heats where they recombine). Needs dos_conduction and dos_valence.',
              tip='Include the heat that carriers take up and release where the bands bend, e.g. at a junction. It '
                  'moves heat inside the device; the total stays the same.'),
        Param('radiative_escape', 'float', 0.0, label='Escaping light fraction', unit='1', min=0.0, max=1.0,
              help='Fraction of the net radiative recombination (setting radiative_coefficient) that leaves as light: '
                   'its free energy q (phi_p - phi_n) per pair is not heated (the photon energy may be slightly '
                   'larger). 0: every pair ends as heat (reabsorption). Not in the cells of a light_emission feature: '
                   'the light of its own balance leaves there (extraction_efficiency, mode).',
              tip='Share of the light made by recombining carriers that leaves the device instead of heating it; 0 '
                  'turns all of it into heat.')),
    summary='Sends the heat of a semiconductor (current flow and recombination) to the heat physics. Together with '
            "'Lattice temperature (heat -> semiconductor)' it gives self-heating.",
    description='H = J_n . grad E_Fn / q + J_p . grad E_Fp / q + (R - G)(E_Fn - E_Fp) [W/m^3] of the last solve, E_F = '
                '-q phi, formed from the discrete fluxes: its integral is sum(I V) of the contacts exactly (scalars '
                'dissipated_power, terminal_power; a run warning when they differ), minus the light a light_emission '
                'feature sends out (photon energy per photon). Light absorbed as generation: '
                'this holds the electrical part only, em_heat_joule adds the absorbed optical power. Gate and '
                "displacement currents carry none. time_stepping 'transient': the mean H of the steps since the last "
                'transfer (their energy reaches heat whole); sum(H) = sum(I V) - the power the carriers and the field '
                'store, with peltier_heat also the reversible -k T (3/2 - eta) dn/dt of carriers that accumulate '
                '(without their heat capacity 3/2 k n dT/dt, ~1e-4 of the lattice at 1e25 1/m^3). An every > 1 of a '
                'transient heat physics (its step of many carrier steps) gives it the power of the same window; every '
                '1 the power of the step before. ' + HEAT_SOURCE_SUM_TEXT
                + ' Self-heating = this + heat_semiconductor_temperature in a stationary study (lower relaxation when '
                'the loop oscillates); drift_diffusion needs temperature_laws and every semiconductor material '
                'band_gap, varshni_a, varshni_b, mobility_n_exponent, mobility_p_exponent, dos_conduction, '
                'dos_valence. Every material in the heat domain needs k.',
    create=_create_dissipation, validate=_validate_dissipation, writes=writes_heat_source, mesh_transfer='value')

HEAT_SEMICONDUCTOR_TEMPERATURE = CouplingType(
    TEMPERATURE_TYPE_NAME, 'Lattice temperature (heat -> semiconductor)', HEAT_TYPE_NAME, DRIFT_DIFFUSION_TYPE_NAME,
    params=(
        Param('maximum_temperature', 'float', DEFAULT_MAXIMUM_TEMPERATURE, label='Maximum temperature', unit='K',
              min=300.0,
              help='A semiconductor cell above it stops the run with an error: thermal runaway (the heat grows faster '
                   'with T than the cooling), where no steady state exists. Silicon melts at 1687 K.',
              tip='The run stops with an error when the semiconductor gets hotter than this. It catches a device that '
                  'heats itself up without limit.'),),
    summary='Lets a semiconductor follow the computed temperature: band gap, carrier densities, mobilities and the '
            'currents driven by temperature differences.',
    description="heat T [absolute K] overwrites the slot 'lattice_temperature' of drift_diffusion (the setting "
                'temperature then only sets the scaling and the start). Needs temperature_laws (validation error). '
                'Local V_T, n_i, gap, N_c, N_v and mobilities, and the thermal-diffusion currents (Seebeck effect): '
                'J_n = mu_n n (grad E_Fn + k (5/2 - eta_n) grad T), J_p = mu_p p (grad E_Fp - k (5/2 - eta_p) grad T). '
                'Not with nonlocal_band_to_band_tunneling or a quantum correction. Time-dependent heat: quasi_static '
                "re-solves the steady carriers at each new T; 'transient' moves T linearly from the last value that "
                'arrived to the new one over the next coupling interval (one interval of lag, first order in it; the '
                'carrier history is kept). frequency_response: isothermal small signal at the background temperature.',
    create=_create_temperature, validate=_validate_temperature, writes=_writes_temperature, mesh_transfer='field')


def register(registry, physics):
    """When drift_diffusion is registered: the self-heating pair (needs heat), the plasma-dispersion type (needs an EM
    type) and the generation type (needs an absorbing EM type); physics: definitions.RegisteredPhysics."""
    if DRIFT_DIFFUSION_TYPE_NAME not in physics.names:
        return
    if HEAT_TYPE_NAME in physics.names:
        registry.register_coupling(SEMICONDUCTOR_HEAT_DISSIPATION)
        registry.register_coupling(HEAT_SEMICONDUCTOR_TEMPERATURE)
    if physics.em_types:
        registry.register_coupling(_plasma_type(physics.em_types))
    if physics.absorbing_em_types:
        registry.register_coupling(_generation_type(physics.absorbing_em_types))
