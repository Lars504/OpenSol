"""Piezoresistive coupling type solid_currents_piezoresistive (solid mechanics -> electric_currents,
electric_currents_ac or electric_currents_transient on one triangle / tetrahedron mesh; law and transform:
physics/potential/piezoresistive.py); discovered and registered by definitions.register.

One-way: the solid's stress / strain of its last solve changes the conductivity tensor of electric_currents, the
currents load nothing back (no electrical force, no Joule strain). Small strain: the currents solve on the undeformed
mesh (shape changes are not represented; an effective gauge_factor folds them in). The resistance change of a terminal
follows from its current scalar (R = V / I) at fixed voltage; nothing else is added. electric_currents_ac takes the
strain as static (the small-signal conductivity of a strained device: the solid of the stationary study, not the AC
stress); electric_currents_transient re-assembles and refactorises its operators at each transfer (a quasi-static
solid: when it re-solves; refused in Drude conductors)."""
from ..core.constants import TENSOR_MESH, TETRAHEDRON_MESH
from ..core.mirror import mirror_faces
from ..model.definition_helpers import (build_refusal_issues, is_axisymmetric, merged_materials, mesh_kind_of,
                                        plain_number)
from ..model.schema import OPTIMIZATION_STUDY, CouplingType, Issue, Param
from ..physics.potential.piezoresistive import (GAUGE_FACTOR_ARRAY, ISOTROPIC_PI_TOLERANCE, PI_ARRAYS,
                                                PIEZORESISTIVE_ARRAYS, PIEZORESISTIVE_COUPLING,
                                                RESISTIVITY_CHANGE_SLOT, STRAIN_FIELDS, STRESS_FIELDS,
                                                PiezoresistiveChange, axis_aligned, crystal_rotation)
from .coupling_term import CouplingTerm
from .definitions import CURRENTS_TYPE_NAME
from .index_terms import after_source_step, physics_and_type

# = the physics.mechanics type names (not imported here)
SOLID_TYPE_NAMES = ('solid_mechanics', 'solid_mechanics_3d')
# = physics.potential.definition_ac / definition_transient type names (registered with electric_currents, one package)
CURRENTS_TARGET_NAMES = (CURRENTS_TYPE_NAME, 'electric_currents_ac', 'electric_currents_transient')
_GEOMETRY_SETTING = 'geometry'
_EULER_PARAMS = ('euler_phi', 'euler_theta', 'euler_psi')


def _rotation(values):
    return crystal_rotation(*(values[name] for name in _EULER_PARAMS))


# ---- create (worker thread, run backend) ----
def _create(ctx, coupling_spec, values, every):
    """Overwriting term of electric_currents' resistivity_change slot, right after the solid solves."""
    dims = 3 if ctx.domain.grid_kind == TETRAHEDRON_MESH else 2
    read = [name for name in (*STRESS_FIELDS[dims], *STRAIN_FIELDS[dims]) if name not in (None, 'stress_xx')]
    return CouplingTerm(coupling_spec.source, 'stress_xx', coupling_spec.target, RESISTIVITY_CHANGE_SLOT,
                        PiezoresistiveChange(coupling_spec.name, _rotation(values)), every=every,
                        name=coupling_spec.name, after_source_step=after_source_step(ctx, coupling_spec, every),
                        also_reads=tuple((coupling_spec.source, name) for name in read), initial_transfer=True)


def _writes(vctx, coupling_spec):
    return {RESISTIVITY_CHANGE_SLOT: ''}


# ---- validation (CPU) ----
def _endpoint_issues(vctx, coupling_spec, path):
    """(issues, axisymmetric or None): tensor meshes, a planar / axisymmetric mismatch, an optimization study."""
    issues, flags = [], []
    for name in (coupling_spec.source, coupling_spec.target):
        physics_spec, physics_type = physics_and_type(vctx, name)
        if physics_type is None:   # reported by the endpoint checks
            return [], None
        if mesh_kind_of(vctx, physics_spec) == TENSOR_MESH:
            issues.append(Issue('error', path, f"'{name}' runs on a tensor mesh: the piezoresistive coupling needs "
                                               'triangle or tetrahedron meshes (per-element stress and conductivity '
                                               'tensors); give both physics one element mesh'))
        has_geometry = any(param.name == _GEOMETRY_SETTING for param in physics_type.settings)
        settings = vctx.values(physics_type.settings, physics_spec.settings) if has_geometry else {}
        if settings is None:   # reported at that physics
            return issues, None
        flags.append(is_axisymmetric(settings))
    if flags[0] != flags[1]:
        issues.append(Issue('error', path, f"exactly one of '{coupling_spec.source}' and '{coupling_spec.target}' is "
                                           'axisymmetric: give both physics the same geometry'))
    if vctx.spec.study.type == OPTIMIZATION_STUDY:
        issues.append(Issue('error', path, 'the piezoresistive coupling has no adjoint: not in an optimization study'))
    return issues, flags[1]


def _material_issues(vctx, path, axisymmetric):
    """Per merged material: error for both laws set (plain numbers), refusal (model_check; overridden the transform
    reports it) for an anisotropic pi on an axisymmetric pair; one warning when no material sets a coefficient (the
    coupling then changes nothing)."""
    issues, any_set = [], False
    parameters = vctx.parameters
    for material, properties, _ in merged_materials(vctx):
        if properties is None:   # reported at the material: may set them
            any_set = True
            continue
        numbers = {name: plain_number(properties.get(name), parameters) for name in PIEZORESISTIVE_ARRAYS}
        set_names = [name for name in PIEZORESISTIVE_ARRAYS if properties.get(name) is not None
                     and numbers[name] != 0.0]
        any_set = any_set or bool(set_names)
        crystal = [name for name in PI_ARRAYS if numbers[name]]
        if crystal and numbers[GAUGE_FACTOR_ARRAY]:
            issues.append(Issue('error', path, f"material '{material.name}' sets both {', '.join(crystal)} and "
                                               f'{GAUGE_FACTOR_ARRAY}: keep one piezoresistive law per material'))
        # unset = 0; a field-dependent value is left to the transform's check
        pis = [0.0 if properties.get(name) is None else numbers[name] for name in PI_ARRAYS]
        if axisymmetric and crystal and None not in pis:
            pi_11, pi_12, pi_44 = pis
            if abs(pi_44 - (pi_11 - pi_12)) > ISOTROPIC_PI_TOLERANCE * max(abs(pi_11), abs(pi_12), abs(pi_44)):
                issues.extend(build_refusal_issues(
                    vctx.spec, path, f"material '{material.name}' sets a cubic piezoresistive tensor (pi_44 != pi_11 - "
                                     'pi_12), which is not axisymmetric: use a planar or 3D model, or the isotropic '
                                     'gauge_factor'))
    if not any_set:
        issues.append(Issue('warning', path, 'no material sets pi_11 / pi_12 / pi_44 or gauge_factor: the coupling '
                                             'changes nothing (e.g. library silicon_p_doped)'))
    return issues


def _validate(vctx, coupling_spec, values):
    """Endpoint / material checks; error for a non-axis-aligned crystal rotation beside model mirror planes (the
    rotated conductivity breaks the mirror symmetry)."""
    path = ('coupling', coupling_spec.name)
    issues, axisymmetric = _endpoint_issues(vctx, coupling_spec, path)
    issues.extend(_material_issues(vctx, path, bool(axisymmetric)))
    try:
        rotation = _rotation(values)
    except (TypeError, ValueError):   # reported at the params
        return issues
    if mirror_faces(vctx.spec) and not axis_aligned(rotation):
        issues.append(Issue('error', path, 'the crystal rotation does not keep the cube axes on the model axes, so the '
                                           'conductivity is not symmetric about the model mirror planes: model the '
                                           'whole structure (remove the symmetry features) or use angles in steps of '
                                           '90 degrees'))
    return issues


# ---- type ----
_ANGLE_HELP = ('Euler angle {name} [deg] of the crystal in model axes, the crystal-entry (SAW) convention: rows of a = '
               'Rz(psi) Rx(theta) Rz(phi) (passive) are the model x, y, z in crystal axes. (0, 0, 0): cube axes along '
               'x, y, z; (45, 0, 0): x along [110], y along [-110] (a (001) wafer, resistor along [110]). Only the '
               'pi_11 / pi_12 / pi_44 law turns; gauge_factor is isotropic.')
_PARAMS = tuple(
    Param(name, 'float', 0.0, label=label, unit='deg', help=_ANGLE_HELP.format(name=name.split('_')[1]), tip=tip)
    for name, label, tip in (
        ('euler_phi', 'Crystal angle phi',
         'First turn of the crystal about z. 45 degrees puts the x axis along the [110] direction of a (001) wafer.'),
        ('euler_theta', 'Crystal angle theta',
         'Tilt of the crystal about the turned x axis; 0 for the usual (001) wafer.'),
        ('euler_psi', 'Crystal angle psi', 'Last turn of the crystal about its new z axis; usually 0.')))

PIEZORESISTIVE_TYPE = CouplingType(
    PIEZORESISTIVE_COUPLING, 'Piezoresistivity (solid mechanics -> electric currents)', SOLID_TYPE_NAMES,
    CURRENTS_TARGET_NAMES,
    params=_PARAMS,
    summary='Makes the electrical resistance of a material follow its mechanical stress, as in silicon pressure '
            'sensors and strain gauges: the conductivity becomes direction dependent under load.',
    description='After each solid solve the stress (pi_11 / pi_12 / pi_44 of a cubic crystal in its cube axes, '
                'turned into model axes by the Euler angles) or the strain (isotropic gauge_factor) of every element '
                "gives Delta rho_ij / rho0 = pi_ijkl sigma_kl + GF eps_ij (the material properties of electric_currents, "
                'allocated by this coupling; Smith\'s convention: [100] bar pi_11 longitudinal, pi_12 transverse; [110] '
                'bar (pi_11 + pi_12 + pi_44) / 2), written into the resistivity_change slot; electric_currents then '
                'assembles sigma = sigma_dc (I + Delta)^-1 per element (a full anisotropic tensor; sigma_dc must be '
                'isotropic where a coefficient is set) and re-factorises. A uniformly stressed bar with the current '
                'along x gives R / R0 = 1 + Delta_xx exactly (the terminal current at fixed voltage). One-way (the '
                'currents load nothing back), small strain: the currents solve on the undeformed mesh. Both physics on '
                'one triangle / tetrahedron mesh (not tensor meshes, not across meshes), planar, axisymmetric (the '
                'isotropic laws, gauge_factor or pi_44 = pi_11 - pi_12; a cubic one is refused unless model_check is '
                "'warning': its axes then follow r, z and phi) or 3D; planar 2D takes the in-plane "
                'block of the 3 x 3 inverse (E_z = 0). The solid\'s stress_* / strain_* outputs (2D: no anti-plane '
                'shear; geometric_nonlinearity: second Piola-Kirchhoff stress, Green-Lagrange strain). Raises for a '
                'material with both laws and a non-isotropic sigma_dc under a coefficient; |Delta| >= 0.5 is refused unless '
                "model_check is 'warning'. Not in "
                'optimization studies. Targets electric_currents, electric_currents_ac (the static strain of the '
                'stationary solid sets the small-signal conductivity: the tensor joins the admittivity, Drude '
                'carriers scale it by their sigma(omega) / sigma_dc) and electric_currents_transient (each transfer '
                'rebuilds and refactorises its operators; a quasi-static solid transfers when it re-solves; refused '
                'in Drude conductors, whose conduction is a relaxation term).',
    create=_create,
    validate=_validate,
    writes=_writes,
    mesh_transfer=None,
    target_material_arrays=PIEZORESISTIVE_ARRAYS)


def _selftest_cases():
    """The piezoresistive SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_piezoresistive import PIEZORESISTIVE_CASES
    return PIEZORESISTIVE_CASES


def register(registry, physics):
    """solid_currents_piezoresistive when electric_currents and a solid mechanics type are registered (physics:
    definitions.RegisteredPhysics); its selftest loader when both solid types are (its runs use each)."""
    names = physics.names
    if CURRENTS_TYPE_NAME not in names or not set(SOLID_TYPE_NAMES) & names:
        return
    registry.register_coupling(PIEZORESISTIVE_TYPE)
    if set(SOLID_TYPE_NAMES) <= names:
        registry.register_selftests(_selftest_cases)
