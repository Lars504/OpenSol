"""Couplings between two-photon carriers and drift_diffusion: em_semiconductor_two_photon_generation (the pair rate of
the two-photon absorption of em_fdfd_nonlinear -> generation) and semiconductor_em_free_carriers (N, P -> index change
and absorption of every channel at its own wavelength). Together, in the feedback rounds of a
nonlinear_frequency_domain study, diffusion, recombination and junction sweep-out replace the fixed carrier lifetime of
chi3_medium. Discovered and registered by definitions.register."""
import math

from ..core.constants import C0, DTYPE
from ..model.definition_helpers import merged_materials
from ..model.expressions import ExpressionError, compile_expression
from ..model.schema import CouplingType, Issue, Param
from ..model.varied_values import stays_idle
from ..physics.semiconductor.couplings import (PLASMA_ELECTRON_COEFFICIENT, PLASMA_HOLE_COEFFICIENT,
                                               PLASMA_HOLE_EXPONENT)
from .coupling_term import CouplingTerm
from .definitions_semiconductor import (DRIFT_DIFFUSION_TYPE_NAME, NONLINEAR_OPTICS_TYPE_NAME, PLASMA_TYPE_NAME,
                                        TWO_PHOTON_TYPE_NAME, two_photon_media)
from .index_terms import after_source_step, physics_and_type

CARRIER_RESPONSE_TYPE_NAME = 'semiconductor_em_free_carriers'
_GENERATION_SLOT = 'generation'
_CARRIER_RESPONSE_SLOT = 'free_carrier_response'   # pseudo slot: the transform calls CoupledCarriers.update
# Soref and Bennett (IEEE J. Quantum Electron. 23, 123, 1987), silicon at 1.55 um: dalpha = 8.5e-18 N + 6.0e-18 P
# [1/cm], N, P in 1/cm^3 (the partners of semiconductor.couplings.PLASMA_*)
ELECTRON_ABSORPTION = 8.5e-22   # m^2
HOLE_ABSORPTION = 6.0e-22       # m^2
_PERMITTIVITY_PROPERTIES = ('sigma_e', 'eps_r', 'eps_xx', 'eps_yy')


# ---- create callbacks (worker thread, the run backend) ----
def _create_two_photon(ctx, coupling_spec, values, every):
    """Overwriting CouplingTerm -> generation: absorption.pair_generation_density of the last nonlinear solve (q_abs
    only names a field of the source; nothing before its first solve)."""
    from ..physics.nlfd.absorption import pair_generation_density
    nonlinear = ctx.sim.physics[coupling_spec.source]
    if nonlinear.coupling_mode != 'pump_depleted':
        raise ValueError(f"coupling '{coupling_spec.name}': {nonlinear.name} has no two-photon absorption in "
                         f"coupling_mode '{nonlinear.coupling_mode}': use 'pump_depleted'")
    buffer = ctx.xp.zeros(ctx.domain.materials.shape, dtype=DTYPE)

    def transform(q_abs, source, target):
        return None if source.cascade is None else pair_generation_density(source, buffer)

    return CouplingTerm(coupling_spec.source, 'q_abs', coupling_spec.target, _GENERATION_SLOT, transform, every=every,
                        name=coupling_spec.name)


def _create_carrier_response(ctx, coupling_spec, values, every):
    """CouplingTerm whose transform writes -dn and alpha of N and P into the target's CoupledCarriers and returns None
    (nothing reaches inject_source)."""
    from ..physics.nlfd.coupled_carriers import CoupledCarriers
    reference_omega = 2.0 * math.pi * C0 / values['reference_wavelength']
    response = CoupledCarriers(ctx.sim.physics[coupling_spec.target], coupling_spec.name,
                               ctx.domain.materials.n_intrinsic > 0.0, reference_omega)
    xp = ctx.xp

    def transform(electrons, semiconductor, nonlinear):
        n, p = (xp.maximum(density[response.box], 0.0).astype(xp.float64)
                for density in (electrons, semiconductor.state()['P']))
        response.update(values['electron_coefficient'] * n + values['hole_coefficient'] * p ** values['hole_exponent'],
                        values['electron_absorption'] * n + values['hole_absorption'] * p)

    return CouplingTerm(coupling_spec.source, 'N', coupling_spec.target, _CARRIER_RESPONSE_SLOT, transform,
                        every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every))


# ---- validation (CPU only) ----
def _pump_depleted_issues(vctx, coupling_spec, physics_spec, physics_type, reason):
    settings = vctx.values(physics_type.settings, physics_spec.settings)
    if settings is None or settings['coupling_mode'] == 'pump_depleted':
        return []
    return [Issue('error', ('coupling', coupling_spec.name),
                  f"'{physics_spec.name}' has coupling_mode '{settings['coupling_mode']}', {reason}: set coupling_mode "
                  "'pump_depleted'")]


def _others(vctx, coupling_spec, type_name, source, target):
    """Names of the enabled couplings type_name from source to target."""
    return [other.name for other in vctx.spec.couplings
            if other.enabled and other.name != coupling_spec.name and other.type == type_name
            and other.source == source and other.target == target]


def _validate_two_photon(vctx, coupling_spec, values):
    """Errors: undepleted optics; warnings: no two-photon absorption, or optics that keep their own fixed-lifetime
    carriers. The writer rule of the generation slot is model.validate's (`writes`)."""
    path = ('coupling', coupling_spec.name)
    source_spec, source_type = physics_and_type(vctx, coupling_spec.source)
    if source_spec is None:
        return []
    issues = _pump_depleted_issues(vctx, coupling_spec, source_spec, source_type,
                                   'which computes no two-photon absorption')
    absorbing, own_carriers = two_photon_media(vctx, source_spec, source_type)
    if not absorbing and all(stays_idle(vctx, feature.params, ('tpa_beta', 'chi3_imag'))
                             for feature in source_spec.features if feature.enabled):
        issues.append(Issue('warning', path, f"no chi3_medium of '{source_spec.name}' absorbs two photons (tpa_beta > "
                                             '0 or chi3_imag < 0): the generation is 0'))
    if own_carriers:
        issues.append(Issue('warning', path, f"the light of '{source_spec.name}' still sees the "
                                             f"fixed-lifetime carriers of {', '.join(own_carriers)}, not "
                                             f"those of '{coupling_spec.target}': "
                                             f'turn free_carriers off and add a {CARRIER_RESPONSE_TYPE_NAME} coupling '
                                             'back to use the computed ones'))
    return issues


def _carrier_material_issues(vctx, coupling_spec):
    """Error per material whose permittivity or conductivity already follows N or P of the source: the same carriers
    twice (the state-dependent sigma_e of the plasma-dispersion description)."""
    names = {f'{coupling_spec.source}_N', f'{coupling_spec.source}_P'}
    issues = []
    for material, properties, _ in merged_materials(vctx):
        for name in _PERMITTIVITY_PROPERTIES if material.selection else ():
            value = (properties or {}).get(name)
            if not isinstance(value, str):
                continue
            try:
                read = sorted(names.intersection(compile_expression(value).names))
            except ExpressionError:   # reported at the material
                continue
            if read:
                issues.append(Issue('error', ('material', material.name),
                                    f"{name} of '{material.name}' reads {', '.join(read)} and '{coupling_spec.name}' "
                                    'adds the same free carriers: they would be counted twice; remove one'))
    return issues


def _validate_carrier_response(vctx, coupling_spec, values):
    """Errors: undepleted optics, no chi3_medium, carriers counted twice (the medium's own, a plasma-dispersion
    coupling, a material following N / P); warning: two-photon absorption whose pairs never reach the source."""
    path = ('coupling', coupling_spec.name)
    target_spec, target_type = physics_and_type(vctx, coupling_spec.target)
    if target_spec is None:
        return []
    issues = _pump_depleted_issues(vctx, coupling_spec, target_spec, target_type, 'which ignores free carriers')
    absorbing, own_carriers = two_photon_media(vctx, target_spec, target_type)
    if not any(feature.enabled and feature.type == 'chi3_medium' for feature in target_spec.features):
        issues.append(Issue('error', path, f"'{target_spec.name}' has no enabled chi3_medium: its free-carrier terms "
                                           'belong to the self-consistent chi3 solve; use '
                                           f'{PLASMA_TYPE_NAME} without one'))
    if own_carriers:
        issues.append(Issue('error', path, f"{', '.join(own_carriers)} of '{target_spec.name}' also model(s) free "
                                           'carriers with a fixed lifetime: they would be counted twice; turn '
                                           'free_carriers off there'))
    for other in vctx.spec.couplings:
        if other.enabled and other.type == PLASMA_TYPE_NAME and other.target == coupling_spec.target:
            issues.append(Issue('error', path, f"'{other.name}' already changes the index of '{target_spec.name}' with "
                                               'the free carriers: they would be counted twice; remove one'))
    issues.extend(_carrier_material_issues(vctx, coupling_spec))
    if absorbing and not _others(vctx, coupling_spec, TWO_PHOTON_TYPE_NAME, coupling_spec.target,
                                 coupling_spec.source):
        issues.append(Issue('warning', path, f"{', '.join(absorbing)} of '{target_spec.name}' absorb(s) two photons, "
                                             f"but no {TWO_PHOTON_TYPE_NAME} coupling makes carriers of them in "
                                             f"'{coupling_spec.source}'"))
    return issues


def _writes_generation(vctx, coupling_spec):
    return {_GENERATION_SLOT: ''}


def _writes_carrier_response(vctx, coupling_spec):
    return {_CARRIER_RESPONSE_SLOT: ''}


# ---- types ----
_LOOP_TEXT = (
    'The loop light -> pairs -> N, P -> index and loss -> light runs in the feedback rounds of a '
    'nonlinear_frequency_domain study (feedback_rounds, tolerance; drift_diffusion is the background physics). ')

TWO_PHOTON_GENERATION = CouplingType(
    TWO_PHOTON_TYPE_NAME, 'Two-photon generation (nonlinear optics -> semiconductor)', NONLINEAR_OPTICS_TYPE_NAME,
    DRIFT_DIFFUSION_TYPE_NAME,
    summary='Turns the light absorbed two photons at a time into electron-hole pairs in the semiconductor, one '
            'pair per two photons. Diffusion, recombination and the field of a junction then set how long the '
            'carriers stay in the light.',
    description='G = sum over channels q_k / (2 hbar omega_k) [1/(m^3 s)] with q_k the power density that '
                'the photon-pair terms (SPM, XPM, FWM) of the bulk chi3 media take from channel k: beta I^2 / (2 hbar '
                'omega) for one wavelength, one pair per hbar omega_a + hbar omega_b absorbed when the photons '
                'come from two channels. Linear absorption, free-carrier absorption, chi2, third-harmonic and '
                'nonlinear-sheet terms make no pairs (a power_sweep feature feeds no other '
                'physics: error). The 2D light travels in the plane the carriers move in, both per metre of depth: G '
                'needs no thickness or mode factor (a waveguide seen from above or from the side; a '
                "cross-section with the light along z is no em_fdfd_nonlinear model); a mirror plane needs no "
                "factor either (G is a density). Overwrites the drift_diffusion slot 'generation' "
                '(one writer: not beside em_semiconductor_generation; generation features add). '
                'pump_depleted only. Across meshes G is moved conservatively. ' + _LOOP_TEXT + 'Way back: '
                + CARRIER_RESPONSE_TYPE_NAME + '. '
                'Heat: em_heat_joule brings the whole absorbed power (linear, two-photon, free-carrier), '
                'semiconductor_heat_dissipation the electrical power sum(I V): use both, nothing counts twice. '
                'Carriers without the light seeing them back (this coupling alone): one more background solve.',
    create=_create_two_photon, validate=_validate_two_photon, writes=_writes_generation, mesh_transfer='value')

FREE_CARRIER_RESPONSE = CouplingType(
    CARRIER_RESPONSE_TYPE_NAME, 'Free carriers at every wavelength (semiconductor -> nonlinear optics)',
    DRIFT_DIFFUSION_TYPE_NAME, NONLINEAR_OPTICS_TYPE_NAME,
    params=(
        Param('electron_coefficient', 'float', PLASMA_ELECTRON_COEFFICIENT, label='Electron index coefficient',
              unit='m^3', min=0.0,
              help='a in dn = -(a N + b P^c) at reference_wavelength, N, P [1/m^3]; default = Soref-Bennett silicon at '
                   '1.55 um.',
              tip='Index decrease per free electron density. The default is silicon at 1550 nm.'),
        Param('hole_coefficient', 'float', PLASMA_HOLE_COEFFICIENT, label='Hole index coefficient', unit='m^2.4',
              min=0.0,
              help='b of dn; default 8.5e-18 * (1e-6)^0.8 = Soref-Bennett silicon at 1.55 um.',
              tip='Index decrease per free hole density (raised to the hole exponent). The default is silicon at '
                  '1550 nm.'),
        Param('hole_exponent', 'float', PLASMA_HOLE_EXPONENT, label='Hole exponent', unit='1', min=0.0,
              min_exclusive=True,
              help='c of dn; 0.8 for silicon. Changing it changes the unit of hole_coefficient.',
              tip='Exponent of the hole density in the index change; 0.8 for silicon.'),
        Param('electron_absorption', 'float', ELECTRON_ABSORPTION, label='Electron absorption cross-section',
              unit='m^2', min=0.0,
              help='alpha = electron_absorption N + hole_absorption P [1/m] at reference_wavelength; default 8.5e-22 = '
                   'Soref-Bennett silicon at 1.55 um (8.5e-18 cm^2).',
              tip='Absorption per free electron density. The default is silicon at 1550 nm.'),
        Param('hole_absorption', 'float', HOLE_ABSORPTION, label='Hole absorption cross-section', unit='m^2', min=0.0,
              help='Hole part of alpha; default 6.0e-22 = Soref-Bennett silicon at 1.55 um (6.0e-18 cm^2).',
              tip='Absorption per free hole density. The default is silicon at 1550 nm.'),
        Param('reference_wavelength', 'float', 1.55e-6, label='Reference wavelength', unit='m', min=0.0,
              min_exclusive=True,
              help='Vacuum wavelength the coefficients hold at; channel k sees dn and alpha x (lambda_k / '
                   'reference_wavelength)^2 (Drude).',
              tip='Wavelength at which the coefficients above are given. Every channel gets the change scaled to its '
                  'own wavelength.')),
    summary='Lets every wavelength of a nonlinear optics model see the free electrons and holes of the semiconductor, '
            'as a lower index and an absorption. The defaults are silicon at 1550 nm.',
    description='dn = -(electron_coefficient N + hole_coefficient P^hole_exponent), alpha = electron_absorption N + '
                'hole_absorption P from the electron / hole densities of the last drift_diffusion solve, on the '
                'semiconductor cells (n_intrinsic > 0) of the light; channel k gets delta eps = 2 n0 dn_k - j n0 c '
                'alpha_k / omega_k with both x (lambda_k / reference_wavelength)^2, n0 = Re sqrt(eps_r) at '
                'reference_wavelength as built. Unlike ' + PLASMA_TYPE_NAME + ' (one dn on the shared permittivity of '
                'every channel, no loss) it is part of the pump_depleted solve: needs an enabled chi3_medium. '
                'Densities are absolute (doping counts: relative to carrier-free material). Replaces free_carriers of '
                'chi3_medium; validation errors where carriers would be counted twice (that switch, a ' +
                PLASMA_TYPE_NAME + ' coupling, a material following N or P). The loss joins '
                '<optics>_free_carrier_absorption and the heat of em_heat_joule; <optics>.carrier_density and '
                'peak_carrier_density stay 0 (read N and P of the semiconductor). ' + _LOOP_TEXT + 'Way there: ' +
                TWO_PHOTON_TYPE_NAME + '. optimization study: the gradient holds the carriers fixed.',
    create=_create_carrier_response, validate=_validate_carrier_response, writes=_writes_carrier_response,
    mesh_transfer='field', partner_materials=True,   # n_intrinsic marks the semiconductor cells on the optics' mesh
    kept_material_arrays=('n_intrinsic', 'eps_r', 'eps_xx'))   # the cell mask and n0 of the build


def _selftest_cases():
    from .selftests_two_photon import TWO_PHOTON_SELFTESTS
    return TWO_PHOTON_SELFTESTS


def register(registry, physics):
    """Both types and their selftest loader, when drift_diffusion and em_fdfd_nonlinear are registered (physics:
    definitions.RegisteredPhysics)."""
    if not {DRIFT_DIFFUSION_TYPE_NAME, NONLINEAR_OPTICS_TYPE_NAME} <= set(physics.names):
        return
    registry.register_coupling(TWO_PHOTON_GENERATION)
    registry.register_coupling(FREE_CARRIER_RESPONSE)
    registry.register_selftests(_selftest_cases)
