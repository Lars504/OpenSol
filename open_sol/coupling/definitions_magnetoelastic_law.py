"""Two-way magneto-elastic coupling types of one energy (law: physics/magnetic/magnetoelastic_law.py, writers:
physics/magnetic/magnetoelastic_writers.py): magnetic_solid_magnetoelastic (the law's magnetostrictive stress as the
solid's initial stress) and solid_magnetic_magnetoelastic (the law's field at the solid's strain as the magnetic
permeability and remanence); a pair on the same physics and entities is the stationary loop-back that solves both
directions of one energy; discovered and registered by definitions.register."""
from ..model.definition_helpers import build_refusal_issues, is_axisymmetric
from ..model.schema import CouplingType, Issue, Param, refusal_issue
from ..model.varied_values import stays_idle
from ..physics.magnetic.magnetoelastic_writers import (CUBIC, ISOTROPIC, SYMMETRIES, MagnetoelasticPermeability,
                                                       MagnetoelasticStress)
from ..physics.magnetic.materials import REMANENCE_3D_ARRAYS, SATURATION_ARRAY
from ..physics.mechanics.materials import PRESTRESS_ARRAYS, PRESTRESS_ARRAYS_3D, STIFFNESS_ARRAYS
from .index_terms import after_source_step, physics_and_type

# = the physics.magnetic / physics.mechanics type names and the older writer couplings (not imported here)
MAGNETOSTATIC_TYPE_NAMES = ('magnetostatics', 'magnetostatics_3d')
MAGNETOSTATIC_3D_TYPE_NAME = 'magnetostatics_3d'
SOLID_TYPE_NAMES = ('solid_mechanics', 'solid_mechanics_3d')
SOLID_3D_TYPE_NAME = 'solid_mechanics_3d'
FORWARD_NAME = 'magnetic_solid_magnetoelastic'
BACKWARD_NAME = 'solid_magnetic_magnetoelastic'
OLD_WRITERS = {'magnetic_solid_magnetostriction': 'solid', 'solid_magnetic_stress_permeability': 'magnetic'}
LAW_PARAM_NAMES = ('symmetry', 'magnetostriction', 'lambda_100', 'lambda_111', 'euler_phi', 'euler_theta', 'euler_psi',
                   'saturation_polarization', 'relative_permeability', 'magnetization_curve')

_CUBIC_ONLY = (('symmetry', (CUBIC,)),)
_ISOTROPIC_ONLY = (('symmetry', (ISOTROPIC,)),)
_EULER_HELP = ('Crystal orientation as z-x-z Euler angles [deg]: R = Rz(phi) Rx(theta) Rz(psi) maps crystal axes to '
               'model axes (the transpose of Bunge\'s g with phi1, Phi, phi2 = phi, theta, psi); all 0 = crystal axes '
               'along x, y, z. 2D models: the crystal is cut by the model plane (the free strain uses all six '
               'components, the in-plane problem keeps its plane).')
LAW_PARAMS = (
    Param('entities', 'names', (), label='Domains', ref_kind='geometry',
          help='Domain objects of the magnetostrictive material; empty = every element. Every element under it takes '
               'the law (one uniform stiffness: void under it raises, other solid material is refused), so '
               'name the magnetostrictive parts. A forward / backward pair on the same physics needs the same '
               "entities and law values (one energy; other values are refused unless solver_defaults.model_check is "
               "'warning').",
          tip='The parts made of the magnetostrictive material; empty means everywhere.'),
    Param('symmetry', 'choice', ISOTROPIC, label='Magnetostriction symmetry', choices=SYMMETRIES,
          choice_labels=((ISOTROPIC, 'Isotropic (polycrystal)'), (CUBIC, 'Cubic crystal')),
          help='isotropic: eps_m = 3/2 lambda_s (m m - |m|^2 / 3 I); cubic: crystal-axes eps_ii = 3/2 lambda_100 (m_i^2 '
               '- |m|^2 / 3), engineering shear eps_ij = 3 lambda_111 m_i m_j, rotated by the Euler angles. '
               "Axisymmetric models: isotropic (cubic is refused unless solver_defaults.model_check is 'warning': the "
               'crystal axes then follow r, z and phi around the ring).',
          tip='Whether the material behaves the same along every direction (a polycrystal) or is a single cubic '
              'crystal with its own axes.'),
    Param('magnetostriction', 'float', 0.0, label='Saturation magnetostriction', unit='1', visible_if=_ISOTROPIC_ONLY,
          help='lambda_s: strain along the magnetisation at saturation from the demagnetised state. Typical: nickel '
               '-33e-6, iron -7e-6, cobalt ferrite -2e-4, Galfenol 2e-4, Terfenol-D 1e-3.',
          tip='Relative length change along the field when fully magnetised, for example -33e-6 for nickel.'),
    Param('lambda_100', 'float', 0.0, label='Magnetostriction along <100>', unit='1', visible_if=_CUBIC_ONLY,
          help='lambda_100 of the cubic law (Galfenol Fe81Ga19 about 2e-4, iron 21e-6, nickel -46e-6).',
          tip='Length change along a cube edge of the crystal when magnetised along it.'),
    Param('lambda_111', 'float', 0.0, label='Magnetostriction along <111>', unit='1', visible_if=_CUBIC_ONLY,
          help='lambda_111 of the cubic law (Galfenol about -2e-5, iron -21e-6, nickel -24e-6, Terfenol-D 1.6e-3).',
          tip='Length change along a cube diagonal of the crystal when magnetised along it.'),
    Param('euler_phi', 'float', 0.0, label='Crystal angle phi', unit='deg', visible_if=_CUBIC_ONLY, help=_EULER_HELP,
          tip='First rotation of the crystal axes, about z.'),
    Param('euler_theta', 'float', 0.0, label='Crystal angle theta', unit='deg', visible_if=_CUBIC_ONLY,
          help=_EULER_HELP, tip='Second rotation of the crystal axes, about the turned x axis.'),
    Param('euler_psi', 'float', 0.0, label='Crystal angle psi', unit='deg', visible_if=_CUBIC_ONLY, help=_EULER_HELP,
          tip='Third rotation of the crystal axes, about the turned z axis.'),
    Param('saturation_polarization', 'float', 1.0, label='Saturation polarisation', unit='T', min=0.0,
          min_exclusive=True,
          help='J_s = mu0 Ms [T] of the magnetisation curve m = M / Ms (the law\'s own saturation: no '
               'saturation_polarization / bh_curve / Jiles-Atherton material under the solid -> magnetic coupling). '
               'Typical: iron 2.15, nickel 0.6, Galfenol 1.6, Terfenol-D 1.0.',
          tip='Magnetisation of the material when fully saturated, in tesla.'),
    Param('relative_permeability', 'float', 100.0, label='Initial relative permeability', unit='1', min=1.0,
          help='mu_r of the curve\'s initial slope: H = B / (mu0 mu_r) for small fields of the unstressed material, '
               'a = (mu_r - 1) / (mu_r J_s). The magnetic material\'s mu_dc under the coupling only starts the first '
               'solve (the backward coupling rewrites it).',
          tip='Permeability of the unstressed material at low field.'),
    Param('magnetization_curve', 'choice', 'tanh', label='Magnetisation curve', choices=('tanh', 'linear'),
          choice_labels=(('tanh', 'Saturating (tanh)'), ('linear', 'Linear, no saturation')),
          help='tanh: m = tanh(a |B|) B / |B| (smooth, saturating, invertible); linear: m = a B (no saturation: the '
               'quadratic law of magnetic_solid_magnetostriction while |m| < 1).',
          tip='Whether the magnetisation saturates at high field.'),
)

_LAW_TEXT = ('One magneto-elastic energy psi(eps, B) = 1/2 (eps - eps_m(B)) . C (eps - eps_m(B)) + |B|^2 / (2 mu0) - '
             'Ms int f, with m = f(a |B|) B / |B| (tanh or linear), eps_m quadratic in m (isotropic lambda_s or cubic '
             'lambda_100 / lambda_111 in the rotated crystal, shear included) and C the solid\'s stiffness under '
             'entities (isotropic youngs_modulus / poisson_ratio; 3D also c_ij; uniform: one material per coupling). '
             'Static only: magnetostatics on triangles or magnetostatics_3d on tetrahedra with solid_mechanics / '
             'solid_mechanics_3d on the same mesh, both 2D (plane strain, plane stress or axisymmetric; '
             "axisymmetric needs the isotropic law; a cubic one runs with model_check 'warning' as a texture whose "
             'axes follow r, z and phi) or both 3D. ')
MAGNETIC_SOLID_MAGNETOELASTIC = CouplingType(
    FORWARD_NAME, 'Magneto-elastic law: magnetostriction (magnetostatics -> solid mechanics)',
    MAGNETOSTATIC_TYPE_NAMES, SOLID_TYPE_NAMES,
    params=LAW_PARAMS,
    summary='Makes a magnetostrictive material change shape with its magnetisation, from one magneto-elastic energy '
            'that also gives the stress effect on the magnetic material (use it with the reverse coupling).',
    description=_LAW_TEXT + 'This direction writes sigma(0, B) = -C eps_m(B) of the magnetic physics\' last element B '
                'as the solid\'s initial stress (2D: plane strain / axisymmetric the (xx, yy, xy, zz) rows, plane '
                'stress condensed over sigma_zz = sigma_yz = sigma_xz = 0), added to the material\'s own initial '
                f'stress (read once). With {BACKWARD_NAME} on the same pair the stationary study iterates both to '
                'the fixed point of the one energy (relaxation / Anderson act on the written arrays). Not beside '
                'magnetic_solid_magnetostriction on the same solid.',
    create=lambda ctx, spec, values, every: MagnetoelasticStress(*_arguments(ctx, spec, values, every,
                                                                            spec.source, spec.target)),
    validate=lambda vctx, spec, values: _validate(vctx, spec, values, spec.source, spec.target),
    target_material_arrays=tuple(dict.fromkeys((*PRESTRESS_ARRAYS, *PRESTRESS_ARRAYS_3D))),
    kept_material_arrays=(*PRESTRESS_ARRAYS, *PRESTRESS_ARRAYS_3D, *STIFFNESS_ARRAYS))   # its base, the law's C

SOLID_MAGNETIC_MAGNETOELASTIC = CouplingType(
    BACKWARD_NAME, 'Magneto-elastic law: stress effect on the magnetic field (solid mechanics -> magnetostatics)',
    SOLID_TYPE_NAMES, MAGNETOSTATIC_TYPE_NAMES,
    params=LAW_PARAMS,
    reads_target=True,
    summary='Makes the magnetic response of a magnetostrictive material follow its strain and stress (Villari '
            'effect) and its own saturation, from the same energy as the forward magneto-elastic coupling.',
    description=_LAW_TEXT + 'This direction gives the magnetic physics the law\'s field H = dpsi/dB at the solid\'s '
                'elastic strain (2D plane stress: eps_zz, eps_yz, eps_xz from sigma_o = 0) and the magnetic '
                'physics\' own last B, as a chord step: mu_dc per axis from the diagonal of dH/dB (raised where its '
                'off-diagonal part is large, so the step contracts) and a remanence B_r = B - H / nu, so the next '
                'solve reproduces H = dpsi/dB wherever B stops changing (a flux-held field after one sweep). '
                'Overwrites mu_dc and remanence under entities (allocated by the coupling); a saturating or '
                'hysteretic material there raises (a bh_curve table is not detected: keep it out). Refused '
                "where the stress makes dH/dB indefinite (model_check 'warning' runs on while its diagonal is "
                'positive). Not beside solid_magnetic_stress_permeability on the same '
                'magnetic physics.',
    create=lambda ctx, spec, values, every: MagnetoelasticPermeability(*_arguments(ctx, spec, values, every,
                                                                                  spec.target, spec.source)),
    validate=lambda vctx, spec, values: _validate(vctx, spec, values, spec.target, spec.source),
    target_material_arrays=REMANENCE_3D_ARRAYS,
    kept_material_arrays=(*STIFFNESS_ARRAYS, SATURATION_ARRAY, 'ja_ms'))   # the law's C, the build check


# ---- create (worker thread) ----
def _arguments(ctx, coupling_spec, values, every, magnetic, solid):
    """(name, materials, mask, source, target, values, dims, every, after_source_step) of a writer; ValueError on a
    tensor mesh."""
    if getattr(ctx.domain, 'mesh', None) is None:
        raise ValueError(f"coupling '{coupling_spec.name}' needs a triangle or tetrahedron mesh (the rectangular-cell "
                         'solid has no initial stress)')
    mask = ctx.domain_mask(list(values.get('entities') or ()) or ['all'])
    solid_type = next(physics.type for physics in ctx.spec.physics if physics.name == solid)
    dims = 3 if solid_type == SOLID_3D_TYPE_NAME else 2
    law_values = {name: values[name] for name in LAW_PARAM_NAMES}
    return (coupling_spec.name, ctx.domain.materials, mask, coupling_spec.source, coupling_spec.target, law_values,
            dims, every, after_source_step(ctx, coupling_spec, every))


# ---- validation (CPU) ----
def _validate(vctx, coupling_spec, values, magnetic, solid):
    path = ('coupling', coupling_spec.name)
    magnetic_spec, magnetic_type = physics_and_type(vctx, magnetic)
    solid_spec, solid_type = physics_and_type(vctx, solid)
    if magnetic_type is None or solid_type is None:
        return []
    issues = []
    three_d = (magnetic_type.name == MAGNETOSTATIC_3D_TYPE_NAME, solid_type.name == SOLID_3D_TYPE_NAME)
    if three_d[0] != three_d[1]:
        issues.append(Issue('error', path, f"'{magnetic}' and '{solid}' must both be 2D or both 3D"))
    elif not three_d[0]:
        axisymmetric = [is_axisymmetric(vctx.values(physics_type.settings, physics_spec.settings) or {})
                        for physics_spec, physics_type in ((magnetic_spec, magnetic_type), (solid_spec, solid_type))]
        if axisymmetric[0] != axisymmetric[1]:
            issues.append(Issue('error', path, f"'{magnetic}' and '{solid}' must both be planar or both axisymmetric "
                                               '(setting geometry)'))
        elif axisymmetric[0] and values.get('symmetry') == CUBIC:
            issues.extend(build_refusal_issues(   # overridden: the writers report it (_LawWriter.check_geometry)
                vctx.spec, path, 'an axisymmetric model needs symmetry isotropic (a cubic crystal is not symmetric '
                                 'about the axis)'))
    strains = ('magnetostriction',) if values.get('symmetry') == ISOTROPIC else ('lambda_100', 'lambda_111')
    if not any(values.get(name) for name in strains) and stays_idle(vctx, coupling_spec.params, strains):
        issues.append(Issue('warning', path, 'the magnetostriction is 0: the law adds only its own saturation'))
    entities = tuple(values.get('entities') or ())
    for other in vctx.spec.couplings:
        if other is coupling_spec or not other.enabled:
            continue
        if other.type == coupling_spec.type and other.target == coupling_spec.target and not entities:
            issues.append(Issue('error', path, f"'{other.name}' writes the same material arrays of "
                                               f"'{coupling_spec.target}' and this coupling covers every domain: give "
                                               'each coupling its own entities'))
        if OLD_WRITERS.get(other.type) and other.target == coupling_spec.target and (
                (other.type == 'magnetic_solid_magnetostriction') == (coupling_spec.type == FORWARD_NAME)):
            issues.append(Issue('error', path, f"'{other.name}' ({other.type}) writes the same material arrays of "
                                               f"'{coupling_spec.target}': use one of them"))
        partner = BACKWARD_NAME if coupling_spec.type == FORWARD_NAME else FORWARD_NAME
        if (other.type == partner and {other.source, other.target} == {magnetic, solid}
                and tuple(other.params.get('entities') or ()) == entities):
            other_values = _resolved(vctx, other)
            differing = [name for name in LAW_PARAM_NAMES
                         if other_values is not None and other_values.get(name) != values.get(name)]
            if differing:
                issues.append(refusal_issue(
                    vctx.spec, path, f"'{other.name}' couples the same material with other law values "
                                     f"({', '.join(differing)}): the two directions are one energy, give them the "
                                     'same values',
                    'each direction uses its own values, so the pair is no longer derived from one energy: the '
                    'work exchanged between the fields does not balance and the iteration may not converge'))
    return issues


def _resolved(vctx, coupling_spec):
    """Parameter values of another coupling spec (defaults filled), None when they do not resolve."""
    try:
        return vctx.values(LAW_PARAMS, coupling_spec.params)
    except (KeyError, TypeError, ValueError):
        return None


def _selftest_cases():
    from ..physics.magnetic.selftests_magnetoelastic_law import MAGNETOELASTIC_LAW_CASES
    return MAGNETOELASTIC_LAW_CASES


def register(registry, physics):
    """Both law couplings (+ the selftest loader) when a magnetostatic type and a solid type are registered (physics:
    definitions.RegisteredPhysics)."""
    names = physics.names
    if set(SOLID_TYPE_NAMES) & names and set(MAGNETOSTATIC_TYPE_NAMES) & names:
        registry.register_coupling(MAGNETIC_SOLID_MAGNETOELASTIC)
        registry.register_coupling(SOLID_MAGNETIC_MAGNETOELASTIC)
        registry.register_selftests(_selftest_cases)
