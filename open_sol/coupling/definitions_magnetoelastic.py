"""Magneto-elastic coupling types (transforms physics/magnetic/magnetoelastic.py): magnetic_solid_maxwell_force /
_3d (the total magnetic force density, divergence of the Maxwell stress, 'sum' into the solid's body_force_*),
magnetic_solid_magnetostriction (magnetostrictive strain as the FEM solid's initial stress) and
solid_magnetic_stress_permeability (inverse magnetostriction: the solid's stress changes mu_dc); discovered and
registered by definitions.register."""
from ..model.definition_helpers import is_axisymmetric
from ..model.schema import CouplingType, Issue, Param
from ..model.varied_values import stays_idle
from ..physics.magnetic.magnetoelastic import (MagnetostrictionStress, VillariPermeability,
                                               make_maxwell_force_transforms)
from ..physics.magnetic.materials import SATURATION_ARRAY
from ..physics.mechanics.materials import PRESTRESS_ARRAYS, PRESTRESS_ARRAYS_3D
from .coupling_term import CouplingGroup, CouplingTerm
from .index_terms import after_source_step, physics_and_type

# = the physics.magnetic / physics.mechanics type names and the Lorentz coupling names (not imported here)
MAGNETIC_2D_TYPE_NAMES = ('magnetostatics', 'magnetic_fields_ac', 'magnetic_fields_transient')
MAGNETIC_3D_TYPE_NAMES = ('magnetostatics_3d', 'magnetic_fields_ac_3d', 'magnetic_fields_transient_3d')
SOLID_TYPE_NAME = 'solid_mechanics'
SOLID_3D_TYPE_NAME = 'solid_mechanics_3d'
LORENTZ_NAMES = {'magnetic_solid_lorentz_force', 'magnetic_solid_lorentz_force_3d'}
MAXWELL_COUPLING_NAME = 'magnetic_solid_maxwell_force'
MAXWELL_3D_COUPLING_NAME = 'magnetic_solid_maxwell_force_3d'
MAGNETOSTRICTION_COUPLING_NAME = 'magnetic_solid_magnetostriction'
VILLARI_COUPLING_NAME = 'solid_magnetic_stress_permeability'
FORCE_SLOTS = ('body_force_x', 'body_force_y', 'body_force_z')


# ---- create callbacks (worker thread, GPU) ----
def _create_maxwell(dims):
    def create(ctx, coupling_spec, values, every):
        """CouplingGroup of the 'sum' body-force terms sharing one MaxwellForceDensity."""
        transforms = make_maxwell_force_transforms(dims)
        terms = [CouplingTerm(coupling_spec.source, 'B_abs', coupling_spec.target, slot, transform, every=1,
                              name=f'{coupling_spec.name}.{slot}', contribution='sum',
                              initial_transfer=True)
                 for slot, transform in zip(FORCE_SLOTS[:dims], transforms)]
        return CouplingGroup(terms, every=every, name=coupling_spec.name,
                             after_source_step=after_source_step(ctx, coupling_spec, every))
    return create


def _writes_maxwell(dims):
    return lambda vctx, coupling_spec: {slot: 'sum' for slot in FORCE_SLOTS[:dims]}


def _physics_dims(ctx, name) -> int:
    physics_type = next(physics.type for physics in ctx.spec.physics if physics.name == name)
    return 3 if physics_type in (*MAGNETIC_3D_TYPE_NAMES, SOLID_3D_TYPE_NAME) else 2


def _writer_arguments(ctx, coupling_spec, values, every, solid):
    """(name, materials, mask, source, target, lambda_s, J_s, dims, every, after_source_step) of a material writer;
    ValueError on a tensor mesh (no initial stress there; one rule for both writers)."""
    if getattr(ctx.domain, 'mesh', None) is None:
        raise ValueError(f"coupling '{coupling_spec.name}' needs a triangle or tetrahedron mesh (the rectangular-cell "
                         'solid has no initial stress)')
    mask = ctx.domain_mask(list(values.get('entities') or ()) or ['all'])
    return (coupling_spec.name, ctx.domain.materials, mask, coupling_spec.source, coupling_spec.target,
            values['magnetostriction'], values['saturation_polarization'], _physics_dims(ctx, solid), every,
            after_source_step(ctx, coupling_spec, every))


def _create_magnetostriction(ctx, coupling_spec, values, every):
    return MagnetostrictionStress(*_writer_arguments(ctx, coupling_spec, values, every, coupling_spec.target))


def _create_villari(ctx, coupling_spec, values, every):
    return VillariPermeability(*_writer_arguments(ctx, coupling_spec, values, every, coupling_spec.source))


# ---- validation (CPU only) ----
def _endpoints(vctx, coupling_spec):
    source_spec, source_type = physics_and_type(vctx, coupling_spec.source)
    target_spec, target_type = physics_and_type(vctx, coupling_spec.target)
    return source_spec, source_type, target_spec, target_type


def _geometry_issues(vctx, coupling_spec, magnetic, solid):
    """Error when a 2D magnetic and solid physics differ in geometry (planar / axisymmetric) or in dimension."""
    magnetic_spec, magnetic_type = physics_and_type(vctx, magnetic)
    solid_spec, solid_type = physics_and_type(vctx, solid)
    if magnetic_type is None or solid_type is None:
        return []
    path = ('coupling', coupling_spec.name)
    three_d = (magnetic_type.name in MAGNETIC_3D_TYPE_NAMES, solid_type.name == SOLID_3D_TYPE_NAME)
    if three_d[0] != three_d[1]:
        return [Issue('error', path, f"'{magnetic_spec.name}' and '{solid_spec.name}' must both be 2D or both 3D")]
    if three_d[0]:
        return []
    axisymmetric = [is_axisymmetric(vctx.values(physics_type.settings, physics_spec.settings) or {})
                    for physics_spec, physics_type in ((magnetic_spec, magnetic_type), (solid_spec, solid_type))]
    if axisymmetric[0] != axisymmetric[1]:
        return [Issue('error', path, f"'{magnetic_spec.name}' and '{solid_spec.name}' must both be planar or both "
                                     'axisymmetric (setting geometry)')]
    return []


def _validate_maxwell(vctx, coupling_spec, values):
    """Geometry match; error beside a Lorentz coupling of the same pair (the Maxwell force already holds J x B)."""
    issues = _geometry_issues(vctx, coupling_spec, coupling_spec.source, coupling_spec.target)
    for other in vctx.spec.couplings:
        if (other.enabled and other.type in LORENTZ_NAMES and other.source == coupling_spec.source
                and other.target == coupling_spec.target):
            issues.append(Issue('error', ('coupling', coupling_spec.name),
                                f"'{other.name}' ({other.type}) adds J x B to the same solid, which this coupling "
                                'already contains: disable one of them'))
    return issues


def _validate_writer(vctx, coupling_spec, values, magnetic, solid):
    issues = _geometry_issues(vctx, coupling_spec, magnetic, solid)
    path = ('coupling', coupling_spec.name)
    if not values.get('magnetostriction') and stays_idle(vctx, coupling_spec.params, ('magnetostriction',)):
        issues.append(Issue('warning', path, 'magnetostriction is 0: the coupling changes nothing'))
    for other in vctx.spec.couplings:
        if (other is not coupling_spec and other.enabled and other.type == coupling_spec.type
                and other.target == coupling_spec.target and not (values.get('entities') or ())):
            issues.append(Issue('error', path, f"'{other.name}' writes the same material arrays of "
                                               f"'{coupling_spec.target}' and this coupling covers every domain: "
                                               'give each coupling its own entities'))
    return issues


def _validate_magnetostriction(vctx, coupling_spec, values):
    return _validate_writer(vctx, coupling_spec, values, coupling_spec.source, coupling_spec.target)


def _validate_villari(vctx, coupling_spec, values):
    return _validate_writer(vctx, coupling_spec, values, coupling_spec.target, coupling_spec.source)


# ---- params ----
_LAMBDA_TEXT = ('Saturation magnetostriction lambda_s: the strain along the magnetisation at saturation, measured from '
                'the demagnetised state (isotropic quadratic law). Typical: iron about -7e-6 (polycrystal), nickel '
                '-33e-6, cobalt-ferrite -2e-4, Galfenol 2e-4, Terfenol-D 1e-3.')
_WRITER_PARAMS = (
    Param('entities', 'names', (), label='Domains', ref_kind='geometry',
          help='Domain objects the coupling writes; empty = every element (non-magnetic material has M = 0 there and '
               'void solid material no stiffness, so both stay untouched). Two couplings of this type on one physics '
               'need their own entities (one material each).',
          tip='The parts made of the magnetostrictive material; empty means everywhere.'),
    Param('magnetostriction', 'float', 0.0, label='Saturation magnetostriction', unit='1', help=_LAMBDA_TEXT,
          tip='Relative length change of the material along the field when fully magnetised, for example -33e-6 '
              'for nickel.'),
    Param('saturation_polarization', 'float', 1.0, label='Saturation polarisation', unit='T', min=0.0,
          min_exclusive=True,
          help='J_s = mu0 Ms of the magnetostrictive material [T]: the strain follows (M / Ms)^2 (clamped at 1). '
               'Typical: iron 2.15, nickel 0.6, Terfenol-D 1.0.',
          tip='Magnetisation of the material when fully saturated, in tesla.'),
)


# ---- types ----
_MAXWELL_TEXT = (
    'The total magnetic force density of the magnetic physics\' last solve, as the divergence of the Maxwell stress '
    'T = H B - 1/2 (H . B) I per cell / element: the Lorentz force J x B in conductors and the magnetisation force on '
    'permeable and magnetised material (iron pulled into a gap, a magnet attracting a plate) in one. Each item gets '
    'the sum of T . n dA over its faces divided by its volume, the face value taken from the more vacuum-like side '
    '(|B - mu0 H| / |B| smaller; equal: the mean), so the force summed over a body surrounded by air equals the '
    'vacuum Maxwell stress over its outer faces: the total force is exact for the discrete field, while the interface '
    'force lands in the first layer of cells / elements of the body (resolve that layer for local stress). On a '
    'thin_gap each of the two touching parts gets the stress in the gap, so the pull across it presses them '
    'together. '
    'B and H are the solver\'s own element / cell values of its last solve or step (H from its constitutive law: '
    'saturation curves, Jiles-Atherton hysteresis, remanence; magnetic_fields_ac / _ac_3d the complex H = nu B with '
    'mu_dc_loss, effective_curve or the small-signal tensor, and the time average 1/2 Re, the 2 omega part dropped; '
    'the transient types the instantaneous force of the latest step). Handed to the body_force slots, additive '
    '(sums with other force couplings); void solid cells '
    '(youngs_modulus 0) drop it, so the force on air is lost: a body\'s load needs it meshed as solid. Not beside '
    'the Lorentz coupling of the same pair (it would count J x B twice: validation error). Transfers after each '
    'magnetic solve (a transient: every step, or every N with the coupling\'s every). Magnetostriction: '
    f'{MAGNETOSTRICTION_COUPLING_NAME}.')
MAGNETIC_SOLID_MAXWELL_FORCE = CouplingType(
    MAXWELL_COUPLING_NAME, 'Magnetic force (Maxwell stress; magnetic fields -> solid mechanics)',
    MAGNETIC_2D_TYPE_NAMES, SOLID_TYPE_NAME,
    summary='Applies the full magnetic force (on currents, iron and magnets) to the solid mechanics, from the Maxwell '
            'stress of the field.',
    description=_MAXWELL_TEXT + ' 2D: planar (f_x, f_y) or axisymmetric (f_r, f_z: ring faces and the hoop term 1/2 '
                'H . B / r; both physics axisymmetric).',
    create=_create_maxwell(2),
    validate=_validate_maxwell,
    writes=_writes_maxwell(2),
    mesh_transfer='value')

MAGNETIC_SOLID_MAXWELL_FORCE_3D = CouplingType(
    MAXWELL_3D_COUPLING_NAME, 'Magnetic force 3D (Maxwell stress; magnetic fields -> solid mechanics 3D)',
    MAGNETIC_3D_TYPE_NAMES, SOLID_3D_TYPE_NAME,
    summary='Applies the full magnetic force (on currents, iron and magnets) of a 3D magnetic physics to the 3D solid '
            'mechanics, from the Maxwell stress of the field.',
    description=_MAXWELL_TEXT + ' magnetostatics_3d reads B / H of its fields; magnetic_fields_ac_3d and '
                'magnetic_fields_transient_3d hand them through magnetic_stress_fields().',
    create=_create_maxwell(3),
    validate=_validate_maxwell,
    writes=_writes_maxwell(3),
    mesh_transfer='value')

MAGNETIC_SOLID_MAGNETOSTRICTION = CouplingType(
    MAGNETOSTRICTION_COUPLING_NAME, 'Magnetostriction (magnetic fields -> solid mechanics)',
    (*MAGNETIC_2D_TYPE_NAMES, *MAGNETIC_3D_TYPE_NAMES), (SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME),
    params=_WRITER_PARAMS,
    summary='Makes a magnetostrictive material change shape with its magnetisation: the strain becomes a built-in '
            'stress of the solid.',
    description='Isotropic quadratic magnetostriction eps = 3/2 lambda_s (M M - |M|^2 / 3 I) / Ms^2 with M = B / mu0 - '
                'H of the magnetic physics\' last solve or step (its own constitutive H), |M| clamped to Ms = J_s / '
                'mu0 (volume-preserving strain along '
                'the magnetisation; 2D: no out-of-plane / hoop magnetisation, so eps_zz = -lambda_s (M / Ms)^2 / 2); '
                'magnetic_fields_ac / _ac_3d: the time average 1/2 Re(M M*) (the static part; the 2 omega vibration '
                'is not represented). Written as the initial stress -C eps of the solid under entities (isotropic '
                'youngs_modulus / poisson_ratio; plane stress with the reduced in-plane stiffness; a c_ij material, '
                'generalized plane strain or a tensor mesh raise), added to the initial stress the material sets '
                '(read once). Both physics on one triangle / tetrahedron mesh, both planar or both axisymmetric. A '
                'static solve then relaxes it into the magnetostrictive deformation; stress_stiffening sees it. '
                'Transfers after each magnetic solve or step (the solid re-assembles its load; a quasi-static solid '
                'beside a transient magnetic physics re-solves at its next step and in the final flush). The '
                'magnetic force: '
                f'{MAXWELL_COUPLING_NAME}; the inverse effect: {VILLARI_COUPLING_NAME} (same lambda_s and J_s: one '
                'magneto-elastic energy).',
    create=_create_magnetostriction,
    validate=_validate_magnetostriction,
    target_material_arrays=tuple(dict.fromkeys((*PRESTRESS_ARRAYS, *PRESTRESS_ARRAYS_3D))),
    kept_material_arrays=(*PRESTRESS_ARRAYS, *PRESTRESS_ARRAYS_3D))   # _MaterialWriter.base

SOLID_MAGNETIC_STRESS_PERMEABILITY = CouplingType(
    VILLARI_COUPLING_NAME, 'Stress-dependent permeability (solid mechanics -> magnetic fields)',
    (SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME), (*MAGNETIC_2D_TYPE_NAMES, *MAGNETIC_3D_TYPE_NAMES),
    params=_WRITER_PARAMS,
    summary='Makes the permeability of a magnetostrictive material follow its mechanical stress (inverse '
            'magnetostriction, Villari effect), as in a magneto-elastic force or torque sensor.',
    description='Linear magnetic material: the stress adds the effective field H_sigma,i = 3 lambda_s sigma\'_ii M_i / '
                '(mu0 Ms^2) (sigma\' the deviatoric stress of the solid\'s last solve), the derivative of the energy '
                f'of {MAGNETOSTRICTION_COUPLING_NAME}, so chi_ii = chi0_ii / (1 - 3 chi0_ii lambda_s sigma\'_ii mu0 / '
                'J_s^2) per axis of the diagonal mu_dc (chi0 = the material\'s mu_dc - 1, read once; positive '
                'lambda_s: tension raises the permeability along it). Shear stress has no image in the diagonal '
                'permeability and is not represented (exact for stress along the axes). Refused where the '
                "denominator drops below 0.05 (the material would saturate; model_check 'warning' runs it down to 0, "
                'with a mu_dc far too large) and raises for saturating or hysteretic material under entities '
                '(saturation_polarization, ja_*; a bh_curve table is not detected: keep it out). Both physics on one '
                'triangle / tetrahedron mesh. Rewrites mu_dc after each solid solve; with '
                f'{MAGNETOSTRICTION_COUPLING_NAME} the pair is a loop-back the stationary study iterates.',
    create=_create_villari,
    validate=_validate_villari,
    kept_material_arrays=('mu_dc_xx', 'mu_dc_yy', 'mu_dc_zz', SATURATION_ARRAY, 'ja_ms'))   # its base, build check


def _selftest_cases():
    """The magneto-elastic SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from ..physics.magnetic.selftests_body_force import BODY_FORCE_COUPLING_SELFTEST_CASES
    from ..physics.magnetic.selftests_magnetoelastic import MAGNETOELASTIC_CASES
    return MAGNETOELASTIC_CASES + BODY_FORCE_COUPLING_SELFTEST_CASES


def register(registry, physics):
    """The Maxwell-force couplings when a magnetic type and the solid of its dimension are registered; the two
    material writers when any magnetic type and a solid are (physics: definitions.RegisteredPhysics); the selftest
    loader when every listed magnetic type and both solids are (its cases run each of them)."""
    names = physics.names
    if SOLID_TYPE_NAME in names and set(MAGNETIC_2D_TYPE_NAMES) & names:
        registry.register_coupling(MAGNETIC_SOLID_MAXWELL_FORCE)
    if SOLID_3D_TYPE_NAME in names and set(MAGNETIC_3D_TYPE_NAMES) & names:
        registry.register_coupling(MAGNETIC_SOLID_MAXWELL_FORCE_3D)
    if {SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME} & names and set(MAGNETIC_2D_TYPE_NAMES + MAGNETIC_3D_TYPE_NAMES) & names:
        registry.register_coupling(MAGNETIC_SOLID_MAGNETOSTRICTION)
        registry.register_coupling(SOLID_MAGNETIC_STRESS_PERMEABILITY)
    if {SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME, *MAGNETIC_2D_TYPE_NAMES, *MAGNETIC_3D_TYPE_NAMES} <= names:
        registry.register_selftests(_selftest_cases)
