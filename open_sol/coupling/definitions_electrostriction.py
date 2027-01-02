"""Coupling type electrostatics_solid_electrostriction: the strain quadratic in the electric field (and, on request, the
Maxwell stress inside the dielectric) of a FEM solid as its initial stress; law, signs and what a measured coefficient
contains in physics/potential/electrostriction.py; discovered and registered by definitions.register."""
from ..core.constants import TENSOR_MESH
from ..model.definition_helpers import is_axisymmetric, mesh_kind_of
from ..model.schema import FREQUENCY_RESPONSE_STUDY, OPTIMIZATION_STUDY, CouplingType, Issue, Param
from ..model.varied_values import stays_idle
from ..physics.mechanics.materials import PRESTRESS_ARRAYS, PRESTRESS_ARRAYS_3D
from ..physics.potential.electrostriction import (COEFFICIENT_MEANINGS, FREE_SAMPLE, WITHOUT_MAXWELL,
                                                  ElectrostrictionStress)
from .index_terms import after_source_step, physics_and_type

ELECTROSTRICTION_COUPLING = 'electrostatics_solid_electrostriction'
ELECTROSTATICS_TYPE_NAME = 'electrostatics'   # = the physics type and coupling names (not imported)
SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME = 'solid_mechanics', 'solid_mechanics_3d'
_GENERALIZED_PLANE_STRAIN = 'generalized_plane_strain'   # = physics.mechanics.solver.GENERALIZED_PLANE_STRAIN
_FORCE_COUPLING = 'electrostatic_solid_force'
# other couplings writing the solid's initial_stress_* (each keeps the material's values it read first)
_INITIAL_STRESS_WRITERS = ('magnetic_solid_magnetostriction', 'magnetic_solid_magnetoelastic')


def _create_electrostriction(ctx, coupling_spec, values, every):
    """The material writer; ValueError on a rectangular-cell mesh (no initial stress there) and where another coupling
    writes the initial stress of the same elements (differently named domains may overlap)."""
    if getattr(ctx.domain, 'mesh', None) is None:
        raise ValueError(f"coupling '{coupling_spec.name}' needs a triangle or tetrahedron mesh (the rectangular-cell "
                         'solid has no initial stress)')
    mask = ctx.domain_mask(list(values.get('entities') or ()) or ['all'])
    for other in ctx.spec.couplings:
        if (other is not coupling_spec and other.name != coupling_spec.name and other.enabled
                and other.target == coupling_spec.target
                and other.type in (ELECTROSTRICTION_COUPLING, *_INITIAL_STRESS_WRITERS)
                and bool((mask & ctx.domain_mask(list(other.params.get('entities') or ()) or ['all'])).any())):
            raise ValueError(f"couplings '{coupling_spec.name}' and '{other.name}' write the initial stress of the "
                             f"same elements of '{coupling_spec.target}': give them domains that do not overlap")
    solid_type = next(physics.type for physics in ctx.spec.physics if physics.name == coupling_spec.target)
    m11, m12, m44 = values['m11'], values['m12'], values['m44']
    return ElectrostrictionStress(
        coupling_spec.name, ctx.domain.materials, mask,
        coupling_spec.source, coupling_spec.target, (m11, m12, m11 - m12 if m44 is None else m44),
        values['coefficient'], 3 if solid_type == SOLID_3D_TYPE_NAME else 2, every,
        after_source_step(ctx, coupling_spec, every))


# ---- validation (CPU only) ----
def _solid_issues(vctx, path, spec, settings):
    issues = []
    if settings.get('piezoelectric'):
        issues.append(Issue('error', path, f"'{spec.name}' is piezoelectric and solves its own potential: the "
                                           "electrostriction of another physics' field is not added to it (use a "
                                           'plain solid)'))
    if settings.get('out_of_plane') == _GENERALIZED_PLANE_STRAIN and not is_axisymmetric(settings):
        issues.append(Issue('error', path, 'generalized plane strain takes no initial stress: use plane_strain, '
                                           'plane_stress or axisymmetric'))
    return issues


def _study_issues(vctx, path, solid):
    study = vctx.spec.study
    if study.type == OPTIMIZATION_STUDY:
        return [Issue('error', path, 'the electrostriction coupling has no adjoint: not in an optimization study')]
    if study.type == FREQUENCY_RESPONSE_STUDY and study.solves(solid):
        return [Issue('warning', path, 'frequency_response: the electrostriction of the static field only prestresses '
                                       'the solid (with stress_stiffening); it does not drive the vibration. A small '
                                       'ac field on a dc bias E drives it like a piezoelectric with d33 = 2 m11 E, '
                                       'd31 = 2 m12 E, d15 = 2 m44 E: use a piezoelectric solid with those '
                                       'coefficients')]
    return []


def _validate_electrostriction(vctx, coupling_spec, values):
    """Errors: rectangular cells, 2D with 3D, planar with axisymmetric, a piezoelectric or generalized plane strain
    solid, an optimization study, a second writer of the same initial stress; warnings: no effect, a frequency
    response."""
    path = ('coupling', coupling_spec.name)
    electric_spec, electric_type = physics_and_type(vctx, coupling_spec.source)
    solid_spec, solid_type = physics_and_type(vctx, coupling_spec.target)
    if electric_type is None or solid_type is None:   # reported by the endpoint checks
        return []
    issues = [Issue('error', path, f"'{spec.name}' runs on a rectangular-cell mesh: electrostriction needs one "
                                   'triangle or tetrahedron mesh for both physics')
              for spec in (electric_spec, solid_spec) if mesh_kind_of(vctx, spec) == TENSOR_MESH]
    if vctx.spec.is_3d != (solid_type.name == SOLID_3D_TYPE_NAME):
        issues.append(Issue('error', path, f"'{electric_spec.name}' and '{solid_spec.name}' must both be 2D or both "
                                           '3D'))
    electric_settings = vctx.values(electric_type.settings, electric_spec.settings)
    solid_settings = vctx.values(solid_type.settings, solid_spec.settings)
    if electric_settings is None or solid_settings is None:   # reported at that physics
        return issues
    if not vctx.spec.is_3d and is_axisymmetric(electric_settings) != is_axisymmetric(solid_settings):
        issues.append(Issue('error', path, f"'{electric_spec.name}' and '{solid_spec.name}' must both be planar or "
                                           'both axisymmetric (setting geometry)'))
    issues += _solid_issues(vctx, path, solid_spec, solid_settings) + _study_issues(vctx, path, solid_spec.name)
    names = ('m11', 'm12', 'm44')
    if (values['coefficient'] == FREE_SAMPLE and not any(values[name] for name in names)
            and stays_idle(vctx, coupling_spec.params, names)):
        issues.append(Issue('warning', path, 'every electrostriction coefficient is 0: the coupling changes nothing'))
    entities = set(values.get('entities') or ())
    for other in vctx.spec.couplings:
        if (other is coupling_spec or not other.enabled or other.target != coupling_spec.target
                or other.type not in (coupling_spec.type, *_INITIAL_STRESS_WRITERS)):
            continue
        shared = entities & set(other.params.get('entities') or ())
        if not entities or not other.params.get('entities') or shared:
            issues.append(Issue('error', path, f"'{other.name}' ({other.type}) writes the initial stress of the same "
                                               f"domains of '{coupling_spec.target}': give each coupling its own "
                                               'entities'))
    return issues


# ---- type ----
_LAW_HELP = ('S_ii = m11 E_i^2 + m12 (E_j^2 + E_k^2), tensor shear strain S_ij = m44 E_i E_j, on the model axes (a '
             'cubic crystal needs its axes along them). From a polarisation coefficient Q [m^4/C^2] of a linear '
             'dielectric: M = Q (eps0 (eps_r - 1))^2. ')
ELECTROSTRICTION_TYPE = CouplingType(
    ELECTROSTRICTION_COUPLING, 'Electrostriction (electrostatics -> solid mechanics)', ELECTROSTATICS_TYPE_NAME,
    (SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME),
    params=(
        Param('entities', 'names', (), label='Domains', ref_kind='geometry',
              help='Domain objects of the electrostrictive material; empty = every element (void solid elements stay '
                   'untouched). One coupling per material, each with its own entities.',
              tip='The parts made of the electrostrictive material; empty means everywhere.'),
        Param('m11', 'float', 0.0, label='Longitudinal coefficient M11', unit='m^2/V^2',
              help=_LAW_HELP + 'Typical (free sample): PMN-PT ceramic about 1e-16 to 1e-15 at low field, polyurethane '
                               '-1e-18 to -1e-16, glasses about 1e-22 to 1e-21.',
              tip='Relative length change along the electric field, divided by the field squared. Positive means the '
                  'material stretches along the field.'),
        Param('m12', 'float', 0.0, label='Transverse coefficient M12', unit='m^2/V^2',
              help=_LAW_HELP + 'Usually of the opposite sign to m11 (volume nearly kept: m12 near -m11 / 2).',
              tip='Relative length change across the electric field, divided by the field squared. Usually the '
                  'opposite sign of the longitudinal one.'),
        Param('m44', 'float', None, label='Shear coefficient M44', unit='m^2/V^2', optional=True,
              help=_LAW_HELP + 'Empty: isotropic, m11 - m12. Tables giving the engineering shear strain S_4 = M44 E_2 '
                               'E_3 have twice this value.',
              tip='Shear strain when the field points between two axes. Leave empty for a material that behaves the '
                  'same in every direction (ceramics, polymers, glasses).'),
        Param('coefficient', 'choice', FREE_SAMPLE, label='The coefficients are', choices=COEFFICIENT_MEANINGS,
              choice_labels=((FREE_SAMPLE, 'Measured on a free sample'),
                             (WITHOUT_MAXWELL, 'Material effect alone (add the Maxwell stress)')),
              help='free_sample: the strain a free sample between electrodes shows per E^2, which already contains the '
                   'squeeze by the attraction of its electrodes (the Maxwell stress T = eps (E E - E^2 I / 2) inside '
                   'the dielectric, strain -C^-1 T): nothing is added. without_maxwell_stress: the coefficients leave '
                   'that squeeze out, so T is added to the stress; with every coefficient 0 this alone models a '
                   'dielectric elastomer actuator (thickness strain -eps E^2 (1 + 2 nu) / (2 Y)). It needs an '
                   'isotropic permittivity.',
              tip='Coefficients from a strain measurement already include the electrodes pulling on each other and '
                  'squeezing the sample. Choose the second option only if yours do not, or to model a soft '
                  'dielectric actuator with coefficients of zero.')),
    summary='Makes a dielectric change shape with the square of the electric field (electrostrictive ceramics and '
            'polymers, dielectric elastomer actuators).',
    description='Each electrostatics solve writes the initial stress -C : S (plus the Maxwell stress T with '
                'coefficient without_maxwell_stress) of the solid under entities, on top of the initial stress its '
                'material sets (read once); C from youngs_modulus / poisson_ratio, in 3D also the c_ij entries (2D '
                'with c_ij and shear_modulus / bulk_modulus input raise). S follows the sign of the coefficients, '
                'not of the field. '
                'E is the element-centroid field. Plane strain, plane stress (sigma_zz = 0), axisymmetric (zz the hoop '
                'component) and 3D; both physics on one triangle / tetrahedron mesh; not on a piezoelectric or '
                'generalized plane strain solid. A static solve relaxes it into the deformation; stress_stiffening '
                f'sees it as prestress. With {_FORCE_COUPLING}: allowed with either choice and nothing counts twice. '
                'That coupling loads the surface with the Maxwell stress of the field outside the solid, this one '
                'describes the inside; stress outputs are the total stress (material + Maxwell inside the '
                'dielectric). Do not add the electrode pressure eps E^2 as a boundary load: it is contained here. A '
                'permanent (pyroelectric) polarisation is not part of T. Time-dependent: the solid follows the '
                'instantaneous E(t)^2, so an ac voltage without bias moves it at twice the frequency, and with a bias '
                'E0 the response at the frequency itself is 2 M E0 e(t). There is no harmonic version: '
                'electric_currents_ac is not a source, and a frequency_response solid only sees the static prestress '
                '(use a piezoelectric solid with d = 2 M E0). One-way: the inverse effect (a permittivity that changes '
                'with strain) is not modelled.',
    create=_create_electrostriction,
    validate=_validate_electrostriction,
    target_material_arrays=tuple(dict.fromkeys((*PRESTRESS_ARRAYS, *PRESTRESS_ARRAYS_3D))),
    kept_material_arrays=tuple(dict.fromkeys((*PRESTRESS_ARRAYS, *PRESTRESS_ARRAYS_3D))))   # _MaterialWriter.base


def _selftest_cases():
    """The electrostriction SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_electrostriction import ELECTROSTRICTION_CASES
    return ELECTROSTRICTION_CASES


def register(registry, physics):
    """electrostatics_solid_electrostriction and its selftest loader, when electrostatics and both solids are
    registered (physics: definitions.RegisteredPhysics)."""
    if not {ELECTROSTATICS_TYPE_NAME, SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME} <= set(physics.names):
        return
    registry.register_coupling(ELECTROSTRICTION_TYPE)
    registry.register_selftests(_selftest_cases)
