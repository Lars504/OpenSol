"""Coupling types of the moving mesh (physics/ale): solid_moving_mesh (solid_mechanics -> moving_mesh: the solid
displacement drives the mesh), moving_mesh_deformation (moving_mesh -> coefficient_form_pde: the PDE assembles on the
deformed mesh) and pde_solid_electrostatic_force (coefficient_form_pde -> solid_mechanics: the Maxwell stress of an
electric potential loads the solid's surface). Together they close the MEMS electrostatic actuation loop (the
stationary study's fixed point). Each term calls a hook of its target (physics.ale.coupling) instead of writing a
source slot; writes() names a pseudo slot per hook so the one-writer rule still holds. Discovered and registered by
definitions.register."""
from ..core.constants import TRIANGLE_MESH
from ..model.definition_helpers import is_axisymmetric
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue, Param
from ..physics.ale.coupling import MaxwellStressTraction, MeshDeformationTransfer, SolidDisplacementTransfer
from .coupling_term import CouplingTerm
from .index_terms import after_source_step, physics_and_type

SOLID_TYPE_NAME = 'solid_mechanics'          # = physics.mechanics SOLID_TYPE_NAME (not imported)
MESH_TYPE_NAME = 'moving_mesh'               # = physics.ale.definition.TYPE_NAME (not imported)
PDE_TYPE_NAME = 'coefficient_form_pde'       # = physics.pde.definition.TYPE_NAME (not imported)
SOLID_MESH_COUPLING = 'solid_moving_mesh'
DEFORMATION_COUPLING = 'moving_mesh_deformation'
FORCE_COUPLING = 'pde_solid_electrostatic_force'
_HOOK_SLOTS = {SOLID_MESH_COUPLING: 'coupled_displacement', DEFORMATION_COUPLING: 'mesh_displacement',
               FORCE_COUPLING: 'coupled_traction'}   # pseudo slots of the writer rule (hook inputs, not source slots)
_PDE_VARIABLES = ('u', 'v', 'w')                     # = physics.pde.coefficients.VARIABLE_NAMES
_QUASI_STATIC_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY)


def _term(ctx, coupling_spec, every, source_field, transform):
    return CouplingTerm(coupling_spec.source, source_field, coupling_spec.target, _HOOK_SLOTS[coupling_spec.type],
                        transform, every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every))


def _create_solid_mesh(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'u_x', SolidDisplacementTransfer(coupling_spec.name))


def _create_deformation(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'mesh_displacement', MeshDeformationTransfer(coupling_spec.name))


def _create_force(ctx, coupling_spec, values, every):
    variable = _PDE_VARIABLES.index(values['variable'])
    return _term(ctx, coupling_spec, every, values['variable'],
                 MaxwellStressTraction(coupling_spec.name, values['relative_permittivity'], variable))


def _writes(vctx, coupling_spec):
    return {_HOOK_SLOTS[coupling_spec.type]: ''}


# ---- validation (CPU only) ----
def _mesh_issues(vctx, path, physics_specs):
    """Errors for a partner off a triangle mesh."""
    issues = []
    for physics_spec in physics_specs:
        mesh_spec = vctx.spec.find_mesh(physics_spec)
        if mesh_spec is not None and mesh_spec.kind != TRIANGLE_MESH:
            issues.append(Issue('error', path, f"physics '{physics_spec.name}' must run on a triangle mesh (the moving "
                                               f"mesh couplings are 2D triangles only), not a {mesh_spec.kind} mesh"))
    return issues


def _study_issues(vctx, path):
    if vctx.study_type in _QUASI_STATIC_STUDIES:
        return []
    return [Issue('error', path, f'the moving-mesh couplings need a stationary or time_dependent study (quasi-static '
                                 f'mesh motion), not {vctx.study_type}')]


def _partners(vctx, coupling_spec):
    source, _ = physics_and_type(vctx, coupling_spec.source)
    target, _ = physics_and_type(vctx, coupling_spec.target)
    return [spec for spec in (source, target) if spec is not None]


def _validate_solid_mesh(vctx, coupling_spec, values):
    """Triangle meshes, quasi-static study; a warning when no moving_mesh constraint reads coupled_x / coupled_y."""
    path = ('coupling', coupling_spec.name)
    issues = _mesh_issues(vctx, path, _partners(vctx, coupling_spec)) + _study_issues(vctx, path)
    mesh_spec, _ = physics_and_type(vctx, coupling_spec.target)
    if mesh_spec is not None:
        reads = any(feature.enabled and feature.type == 'prescribed_deformation'
                    and any(name in str(feature.params.get(key, 'coupled_x' if key == 'dx' else 'coupled_y'))
                            for key in ('dx', 'dy') for name in ('coupled_x', 'coupled_y'))
                    for feature in mesh_spec.features)
        if not reads:
            issues.append(Issue('warning', path, f"no enabled prescribed_deformation of '{mesh_spec.name}' uses "
                                                 'coupled_x / coupled_y: the solid displacement moves nothing (add one '
                                                 'on the solid domains)'))
    return issues


def _validate_deformation(vctx, coupling_spec, values):
    path = ('coupling', coupling_spec.name)
    return _mesh_issues(vctx, path, _partners(vctx, coupling_spec)) + _study_issues(vctx, path)


def _validate_force(vctx, coupling_spec, values):
    """Triangle meshes, quasi-static study, the variable within the PDE's n_variables."""
    path = ('coupling', coupling_spec.name)
    issues = _mesh_issues(vctx, path, _partners(vctx, coupling_spec)) + _study_issues(vctx, path)
    pde_spec, pde_type = physics_and_type(vctx, coupling_spec.source)
    if pde_spec is not None:
        settings = vctx.values(pde_type.settings, pde_spec.settings) or {}
        n_variables = settings.get('n_variables', 1)
        if _PDE_VARIABLES.index(values['variable']) >= n_variables:
            issues.append(Issue('error', path, f"variable '{values['variable']}' but '{pde_spec.name}' has "
                                               f'n_variables = {n_variables}'))
    solid_spec, solid_type = physics_and_type(vctx, coupling_spec.target)
    if solid_spec is not None and is_axisymmetric(vctx.values(solid_type.settings, solid_spec.settings) or {}):
        issues.append(Issue('error', path, f"solid '{solid_spec.name}' is axisymmetric: the planar PDE's force is per "
                                           'unit depth (use a planar solid)'))
    return issues


# ---- types ----
SOLID_MOVING_MESH = CouplingType(
    SOLID_MESH_COUPLING, 'Structure drives mesh (solid mechanics -> moving mesh)', SOLID_TYPE_NAME, MESH_TYPE_NAME,
    summary='Moves the mesh with a deforming solid: the solid displacement becomes coupled_x / coupled_y of the moving '
            'mesh, followed by its prescribed_deformation domains (their default).',
    description='Each transfer writes the solid nodal displacement u_x / u_y (0 off the solid) at every mesh node as '
                'coupled_x / coupled_y of the moving mesh (expressions of its prescribed_deformation and '
                'prescribed_mesh_displacement features; warning when none reads them). Both physics share one triangle '
                'mesh; stationary (fixed point) or time_dependent (quasi-static) studies.',
    create=_create_solid_mesh, validate=_validate_solid_mesh, writes=_writes)

MOVING_MESH_DEFORMATION = CouplingType(
    DEFORMATION_COUPLING, 'Deformed geometry (moving mesh -> coefficient form PDE)', MESH_TYPE_NAME, PDE_TYPE_NAME,
    summary='Solves a coefficient form PDE on the deformed mesh of a moving mesh physics.',
    description='Each transfer hands the moving mesh displacement to the PDE (set_mesh_displacement): its next solve '
                'assembles on the displaced nodes (P2 edge nodes at the mean of their ends), Dirichlet values and '
                'coefficients see the deformed x, y. The time derivatives are taken at fixed mesh nodes (no ALE '
                'mesh-velocity term). Both physics share one triangle mesh.',
    create=_create_deformation, validate=_validate_deformation, writes=_writes)

PDE_SOLID_ELECTROSTATIC_FORCE = CouplingType(
    FORCE_COUPLING, 'Electrostatic force (coefficient form PDE -> solid mechanics)', PDE_TYPE_NAME, SOLID_TYPE_NAME,
    params=(Param('relative_permittivity', 'float', 1.0, label='Relative permittivity', unit='1', min=0.0,
                  min_exclusive=True,
                  help='eps_r of the medium the PDE solves (the gap): T = eps0 eps_r (E E - |E|^2 I / 2).',
                  tip='Relative permittivity of the gas or liquid in the gap.'),
            Param('variable', 'choice', 'u', label='Potential variable', choices=_PDE_VARIABLES,
                  help='Dependent variable of the PDE that is the electric potential [V].',
                  tip='Which unknown of the PDE is the electric potential.')),
    summary='Pulls a solid with the electrostatic force of the potential a coefficient form PDE solves around it '
            '(MEMS actuation).',
    description='With the PDE variable the electric potential V [V] in a medium of relative_permittivity, every '
                'interface edge between the elements the PDE solves and the others (the solid) gets the Maxwell stress '
                'traction t = eps0 eps_r (E (E . n) - |E|^2 n / 2), E = -grad V on the deformed geometry, n out of the '
                'solid; each edge carries its exact total force as a uniform traction on its reference length '
                '(solid.set_coupled_traction, added to the static load). Use with solid_moving_mesh and '
                'moving_mesh_deformation for the two-way coupled problem (stationary: Picard fixed point of the three '
                'physics, which has no solution past pull-in: the gap closes and the mesh inverts, an error). The PDE '
                'must not cover the solid; edges facing void elements load nothing.',
    create=_create_force, validate=_validate_force, writes=_writes)


def _selftest_cases():
    """The moving-mesh SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_ale import ALE_CASES
    return ALE_CASES


def register(registry, physics):
    """The three couplings among those of moving_mesh, coefficient_form_pde and solid_mechanics that are registered,
    and the selftest loader when all three types are."""
    names = physics.names
    if {SOLID_TYPE_NAME, MESH_TYPE_NAME} <= names:
        registry.register_coupling(SOLID_MOVING_MESH)
    if {MESH_TYPE_NAME, PDE_TYPE_NAME} <= names:
        registry.register_coupling(MOVING_MESH_DEFORMATION)
    if {PDE_TYPE_NAME, SOLID_TYPE_NAME} <= names:
        registry.register_coupling(PDE_SOLID_ELECTROSTATIC_FORCE)
    if {SOLID_TYPE_NAME, MESH_TYPE_NAME, PDE_TYPE_NAME} <= names:
        registry.register_selftests(_selftest_cases)
