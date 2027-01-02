"""Coupling types of the moving mesh (physics/ale): solid_moving_mesh (solid_mechanics, nonlinear_solid and
their 3D types -> moving_mesh: the solid displacement drives the mesh), moving_mesh_deformation (moving_mesh ->
coefficient_form_pde, general_form_pde, weak_form_pde, electrostatics, electric_currents, electric_currents_ac,
electric_currents_transient or heat: the target assembles on the deformed mesh), pde_solid_electrostatic_force
(coefficient_form_pde -> solid_mechanics: the Maxwell stress of an electric potential loads the solid's surface) and
electrostatic_solid_force (electrostatics -> solid_mechanics / solid_mechanics_3d: the same with the electrostatics
physics and its permittivity). Together they close the MEMS electrostatic actuation loop (the stationary study's
fixed point). Each term calls a hook of its target (physics.ale.coupling) instead of writing a source slot; writes()
names a pseudo slot per hook so the one-writer rule still holds. Discovered and registered by definitions.register."""
import re

from ..core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ..model.definition_helpers import is_axisymmetric, merged_materials
from ..model.schema import STATIONARY_STUDY, TIME_DEPENDENT_STUDY, CouplingType, Issue, Param
from ..physics.ale.coupling import (ElectrostaticForceTraction, MaxwellStressTraction, MeshDeformationTransfer,
                                    SolidDisplacementTransfer)
from .coupling_term import CouplingTerm
from .index_terms import after_source_step, physics_and_type

SOLID_TYPE_NAME = 'solid_mechanics'          # = physics.mechanics SOLID_TYPE_NAME (not imported)
SOLID_3D_TYPE_NAME = 'solid_mechanics_3d'    # = physics.mechanics SOLID_3D_TYPE_NAME (not imported)
MESH_TYPE_NAME = 'moving_mesh'               # = physics.ale.definition.TYPE_NAME (not imported)
PDE_TYPE_NAME = 'coefficient_form_pde'       # = physics.pde.definition.TYPE_NAME (not imported)
ELECTROSTATICS_TYPE_NAME = 'electrostatics'  # = physics.potential.definition.ELECTROSTATICS_TYPE_NAME
CURRENTS_TYPE_NAME = 'electric_currents'     # = physics.potential.definition.CURRENTS_TYPE_NAME
CURRENTS_AC_TYPE_NAME = 'electric_currents_ac'                 # = physics.potential.definition_ac
CURRENTS_TRANSIENT_TYPE_NAME = 'electric_currents_transient'   # = physics.potential.definition_transient
HEAT_TYPE_NAME = 'heat'                      # = physics.heat.definition.PHYSICS_TYPE_NAME
GENERAL_PDE_TYPE_NAME = 'general_form_pde'   # = physics.pde.definition_forms.GENERAL_TYPE_NAME
WEAK_PDE_TYPE_NAME = 'weak_form_pde'         # = physics.pde.definition_forms.WEAK_TYPE_NAME
NONLINEAR_SOLID_TYPE_NAME = 'nonlinear_solid'        # = physics.mechanics.definition_nonlinear_solid (not imported)
NONLINEAR_SOLID_3D_TYPE_NAME = 'nonlinear_solid_3d'  # = physics.mechanics.definition_nonlinear_solid3d (not imported)
PLANE_SOLID_TYPES = (SOLID_TYPE_NAME, NONLINEAR_SOLID_TYPE_NAME)
SOLID_TYPES = (SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME, NONLINEAR_SOLID_TYPE_NAME, NONLINEAR_SOLID_3D_TYPE_NAME)
_LARGE_TEXT = ('A nonlinear solid moves the mesh by its whole displacement (u at the material point), right at any '
               'size while the mesh does not fold.')
_NOMINAL_TEXT = ('The force is that of the deformed facet, handed over per undeformed length / area, so it is right at '
                 'large displacements too (nonlinear solids; within a time step it grows to its new value, one step '
                 'behind the field).')
DEFORMED_TYPES = (PDE_TYPE_NAME, GENERAL_PDE_TYPE_NAME, WEAK_PDE_TYPE_NAME, ELECTROSTATICS_TYPE_NAME,
                  CURRENTS_TYPE_NAME, CURRENTS_AC_TYPE_NAME, CURRENTS_TRANSIENT_TYPE_NAME,
                  HEAT_TYPE_NAME)   # set_mesh_displacement
# material properties of electric_currents_transient whose elements may move but not deform (= the refusals of
# PotentialTransientFEMPhysics._check_deformed_materials; its field-dependent eps_dc is judged there only)
_RIGID_PROPERTIES = ('relaxation_delta_eps', 'debye_poles', 'lorentz_poles', 'eps_dc_loss', 'drude_tau', 'ferro_ps',
                     'pyroelectric_x', 'pyroelectric_y', 'pyroelectric_z', 'seebeck', 'photovoltaic_x',
                     'photovoltaic_y', 'photovoltaic_z')
_JOULE_COUPLINGS = ('currents_ac_heat_joule', 'currents_transient_heat_joule')   # = definitions_acdc
_WEAK_BOUNDARY_FEATURE = 'weak_boundary'     # = physics.pde.definition_forms._BOUNDARY_FEATURE
_RATE_NAME = re.compile(r'\b[uvw]t\b')       # first rates ut, vt, wt (= physics.pde time_derivative_names)
SOLID_MESH_COUPLING = 'solid_moving_mesh'
DEFORMATION_COUPLING = 'moving_mesh_deformation'
FORCE_COUPLING = 'pde_solid_electrostatic_force'
ELECTROSTATIC_FORCE_COUPLING = 'electrostatic_solid_force'
_HOOK_SLOTS = {SOLID_MESH_COUPLING: 'coupled_displacement', DEFORMATION_COUPLING: 'mesh_displacement',
               FORCE_COUPLING: 'coupled_traction',
               ELECTROSTATIC_FORCE_COUPLING: 'coupled_traction'}   # pseudo slots of the writer rule (hook inputs)
_PDE_VARIABLES = ('u', 'v', 'w')                     # = physics.pde.coefficients.VARIABLE_NAMES
_QUASI_STATIC_STUDIES = (STATIONARY_STUDY, TIME_DEPENDENT_STUDY)
_ELEMENT_MESHES = (TRIANGLE_MESH, TETRAHEDRON_MESH)


def _term(ctx, coupling_spec, every, source_field, transform, initial_transfer=False):
    return CouplingTerm(coupling_spec.source, source_field, coupling_spec.target, _HOOK_SLOTS[coupling_spec.type],
                        transform, every=every, name=coupling_spec.name,
                        after_source_step=after_source_step(ctx, coupling_spec, every),
                        initial_transfer=initial_transfer)


def _create_solid_mesh(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'u_x', SolidDisplacementTransfer(coupling_spec.name))


def _create_deformation(ctx, coupling_spec, values, every):
    """The deformation term; into electric_currents_transient also before the first step of a run (initial_transfer), so
    it starts charged on the mesh of the start time and the first mesh motion is not one from the drawn geometry."""
    transient = ctx.spec.physics_by_name(coupling_spec.target).type == CURRENTS_TRANSIENT_TYPE_NAME
    return _term(ctx, coupling_spec, every, 'mesh_displacement', MeshDeformationTransfer(coupling_spec.name),
                 initial_transfer=transient)


def _create_force(ctx, coupling_spec, values, every):
    variable = _PDE_VARIABLES.index(values['variable'])
    return _term(ctx, coupling_spec, every, values['variable'],
                 MaxwellStressTraction(coupling_spec.name, values['relative_permittivity'], variable),
                 initial_transfer=True)


def _create_electrostatic_force(ctx, coupling_spec, values, every):
    return _term(ctx, coupling_spec, every, 'V', ElectrostaticForceTraction(coupling_spec.name), initial_transfer=True)


def _writes(vctx, coupling_spec):
    return {_HOOK_SLOTS[coupling_spec.type]: ''}


# ---- validation (CPU only) ----
def _mesh_issues(vctx, path, physics_specs, kinds=_ELEMENT_MESHES):
    """Errors for a partner off the mesh kinds (default: triangles or tetrahedra) or on another mesh kind than the
    first partner."""
    issues = []
    seen = None
    text = ' or '.join(f'{kind}' for kind in kinds)
    for physics_spec in physics_specs:
        mesh_spec = vctx.spec.find_mesh(physics_spec)
        if mesh_spec is None:
            continue
        if mesh_spec.kind not in kinds:
            issues.append(Issue('error', path, f"physics '{physics_spec.name}' must run on a {text} mesh for this "
                                               f'moving-mesh coupling, not a {mesh_spec.kind} mesh'))
        elif seen is not None and mesh_spec.kind != seen:
            issues.append(Issue('error', path, f"physics '{physics_spec.name}' is on a {mesh_spec.kind} mesh, its "
                                               f'partner on a {seen} mesh: the moving-mesh couplings share one mesh'))
        seen = seen or mesh_spec.kind
    return issues


def _study_issues(vctx, path):
    if vctx.study_type in _QUASI_STATIC_STUDIES:
        return []
    return [Issue('error', path, f'the moving-mesh couplings need a stationary or time_dependent study (quasi-static '
                                 f'mesh motion), not {vctx.study_type}. Vibrations and pull-in of a solid under a '
                                 "bias voltage: remove these couplings and give the solid an electrostatic_transducer "
                                 'feature, which moves the field with it in the eigenfrequency, frequency_response and '
                                 'electrostatic_pull_in studies')]


def _partners(vctx, coupling_spec):
    source, _ = physics_and_type(vctx, coupling_spec.source)
    target, _ = physics_and_type(vctx, coupling_spec.target)
    return [spec for spec in (source, target) if spec is not None]


def _validate_solid_mesh(vctx, coupling_spec, values):
    """Triangle / tetrahedron mesh, quasi-static study; a warning when no moving_mesh constraint reads the coupled
    displacement."""
    path = ('coupling', coupling_spec.name)
    issues = _mesh_issues(vctx, path, _partners(vctx, coupling_spec)) + _study_issues(vctx, path)
    mesh_spec, _ = physics_and_type(vctx, coupling_spec.target)
    if mesh_spec is not None:
        defaults = {'dx': 'coupled_x', 'dy': 'coupled_y', 'dz': 'coupled_z'}
        names = ('coupled_x', 'coupled_y', 'coupled_z')
        reads = any(feature.enabled and feature.type in ('prescribed_deformation', 'prescribed_mesh_displacement')
                    and any(name in str(feature.params.get(key, defaults[key] if feature.type ==
                                                           'prescribed_deformation' else '0'))
                            for key in defaults for name in names)
                    for feature in mesh_spec.features)
        if not reads:
            issues.append(Issue('warning', path, f"no enabled prescribed_deformation of '{mesh_spec.name}' uses "
                                                 'coupled_x / coupled_y / coupled_z: the solid displacement moves '
                                                 'nothing (add one on the solid domains)'))
    return issues


def _set(value) -> bool:
    return value is not None and value != 0 and value != []


def _moving_currents_issues(vctx, path, target, target_type):
    """Warnings of an electric_currents_ac / _transient target: Joule heat into a heat physics on the drawn geometry;
    transient: materials whose elements must not deform (the solver refuses them once they do), adaptive steps."""
    issues = []
    couplings = [coupling for coupling in vctx.spec.couplings if coupling.enabled]
    deformed = {coupling.target for coupling in couplings if coupling.type == DEFORMATION_COUPLING}
    heated = [coupling for coupling in couplings if coupling.type in _JOULE_COUPLINGS
              and coupling.source == target.name and coupling.target not in deformed]
    if heated:
        issues.append(Issue('warning', path, f"coupling '{heated[0].name}' heats '{heated[0].target}' on the drawn "
                                             'geometry with the loss per volume of the deformed elements: its total '
                                             'heat is wrong by their change of volume'))
    if target.type != CURRENTS_TRANSIENT_TYPE_NAME:
        return issues
    for material, properties, _ in merged_materials(vctx):
        names = [name for name in _RIGID_PROPERTIES
                 if material.selection and properties is not None and _set(properties.get(name))]
        if names:
            issues.append(Issue('warning', path, f"material '{material.name}' sets {', '.join(names)}: in "
                                                 f"'{target.name}' its elements may move but not deform (the run "
                                                 'stops once they do)'))
    settings = vctx.values(target_type.settings, target.settings) or {}
    if settings.get('adaptive_time_step'):
        issues.append(Issue('warning', path, f"'{target.name}' has adaptive steps: the mesh moves once per study step, "
                                             'so the whole motional current of a study step flows in its first '
                                             'sub-step (a spike; the charge is right). Use fixed steps, or read the '
                                             'charge'))
    return issues


def _validate_deformation(vctx, coupling_spec, values):
    """Shared triangle / tetrahedron mesh, quasi-static study; an electrostatics / electric_currents / heat target
    is on its FEM solver there (tensor meshes have no set_mesh_displacement); _moving_currents_issues."""
    path = ('coupling', coupling_spec.name)
    issues = _mesh_issues(vctx, path, _partners(vctx, coupling_spec)) + _study_issues(vctx, path)
    target, target_type = physics_and_type(vctx, coupling_spec.target)
    if target is not None and target.type in (CURRENTS_AC_TYPE_NAME, CURRENTS_TRANSIENT_TYPE_NAME):
        issues += _moving_currents_issues(vctx, path, target, target_type)
    if target is not None and target.type == HEAT_TYPE_NAME and vctx.study_type == TIME_DEPENDENT_STUDY:
        issues.append(Issue('warning', path, f"transient heat '{target.name}' has no mesh-velocity (ALE) term: a "
                                             'mesh that moves after its first step stops the run (use '
                                             'coefficient_form_pde with d_a = rho cp, c = k for a transient field on '
                                             'a moving mesh)'))
    if target is not None and target.type == WEAK_PDE_TYPE_NAME and vctx.study_type == TIME_DEPENDENT_STUDY:
        readers = [feature.name for feature in target.features
                   if feature.enabled and feature.type == _WEAK_BOUNDARY_FEATURE
                   and _RATE_NAME.search(str(feature.params.get('weak', '')))]
        if readers:
            issues.append(Issue('warning', path, f"weak_boundary '{readers[0]}' of '{target.name}' reads a time "
                                                 'derivative, which has no mesh-velocity (ALE) term on a boundary: if '
                                                 'that boundary moves after the first step, the run stops (move the '
                                                 'rate term into a weak_contribution)'))
    return issues


def _validate_force(vctx, coupling_spec, values):
    """Triangle meshes, quasi-static study, the variable within the PDE's n_variables."""
    path = ('coupling', coupling_spec.name)
    issues = (_mesh_issues(vctx, path, _partners(vctx, coupling_spec), (TRIANGLE_MESH,))
              + _study_issues(vctx, path))
    pde_spec, pde_type = physics_and_type(vctx, coupling_spec.source)
    if pde_spec is not None:
        settings = vctx.values(pde_type.settings, pde_spec.settings) or {}
        n_variables = settings.get('n_variables', 1)
        if _PDE_VARIABLES.index(values['variable']) >= n_variables:
            issues.append(Issue('error', path, f"variable '{values['variable']}' but '{pde_spec.name}' has "
                                               f'n_variables = {n_variables}'))
    solid_spec, solid_type = physics_and_type(vctx, coupling_spec.target)
    if solid_spec is not None and solid_spec.type not in PLANE_SOLID_TYPES:
        issues.append(Issue('error', path, f"target '{solid_spec.name}' must be a {' or '.join(PLANE_SOLID_TYPES)} "
                                           '(triangles)'))
    elif solid_spec is not None and is_axisymmetric(vctx.values(solid_type.settings, solid_spec.settings) or {}):
        issues.append(Issue('error', path, f"solid '{solid_spec.name}' is axisymmetric: the planar PDE's force is per "
                                           'unit depth (use a planar solid)'))
    return issues


def _validate_electrostatic_force(vctx, coupling_spec, values):
    """Shared triangle / tetrahedron mesh, quasi-static study, planar partners, and the solid listed before the
    electrostatics (its solid element mask exists once it assembled: the solid steps first in each sweep)."""
    path = ('coupling', coupling_spec.name)
    issues = _mesh_issues(vctx, path, _partners(vctx, coupling_spec)) + _study_issues(vctx, path)
    source, source_type = physics_and_type(vctx, coupling_spec.source)
    target, target_type = physics_and_type(vctx, coupling_spec.target)
    for spec, physics_type in ((source, source_type), (target, target_type)):
        if spec is not None and is_axisymmetric(vctx.values(physics_type.settings, spec.settings) or {}):
            issues.append(Issue('error', path, f"physics '{spec.name}' is axisymmetric: the electrostatic force "
                                               'coupling is planar (2D per unit depth) or 3D'))
    if source is not None and target is not None:
        names = [physics.name for physics in vctx.spec.physics]
        if names.index(target.name) > names.index(source.name):
            issues.append(Issue('error', path, f"list solid '{target.name}' before electrostatics '{source.name}' "
                                               '(the force needs the solid element set, known once the solid has '
                                               'assembled: the physics step in list order)'))
    return issues


# ---- types ----
SOLID_MOVING_MESH = CouplingType(
    SOLID_MESH_COUPLING, 'Structure drives mesh (solid mechanics -> moving mesh)', SOLID_TYPES, MESH_TYPE_NAME,
    summary='Moves the mesh with a deforming solid: the solid displacement becomes coupled_x / coupled_y (/ coupled_z) '
            'of the moving mesh, followed by its prescribed_deformation domains (their default).',
    description='Each transfer writes the solid nodal displacement u_x / u_y (/ u_z) (0 off the solid) at every mesh '
                'node as coupled_x / coupled_y (/ coupled_z) of the moving mesh (expressions of its '
                'prescribed_deformation and prescribed_mesh_displacement features; warning when none reads them). '
                'solid_mechanics and nonlinear_solid on triangles, their 3D types on tetrahedra; both physics share '
                'one mesh; stationary (fixed point) or time_dependent (quasi-static) studies. ' + _LARGE_TEXT,
    create=_create_solid_mesh, validate=_validate_solid_mesh, writes=_writes)

MOVING_MESH_DEFORMATION = CouplingType(
    DEFORMATION_COUPLING, 'Deformed geometry (moving mesh -> PDE, electrostatics, currents, heat)', MESH_TYPE_NAME,
    DEFORMED_TYPES,
    summary='Solves a coefficient / general / weak form PDE, electrostatics, electric currents (also AC and transient) '
            'or heat on the deformed mesh of a moving mesh physics.',
    description='Each transfer hands the moving mesh displacement to the target (set_mesh_displacement): its next '
                'solve assembles on the displaced nodes (P2 edge nodes at the mean of their ends); fields stay on the '
                'reference mesh numbering (nodal values move with the nodes). coefficient_form_pde: Dirichlet values '
                'and coefficients see the deformed x, y (z); a transient d_a equation takes the ALE convection '
                '-d_a w . grad u with w the backward-difference mesh velocity of its last two steps (first order in '
                'time, the geometry lags by one coupling step); e_a equations refuse a moving mesh. general_form_pde / '
                'weak_form_pde: likewise, every ut read by a domain term is the rate at a fixed point ut - w . grad u '
                '(utt terms refuse a moving mesh, weak_boundary terms reading a rate a boundary that moves). '
                'electrostatics / '
                'electric_currents / heat (FEM on triangles or tetrahedra): quasi-static re-assembly; transient heat '
                'refuses mesh motion after its first step. electric_currents_ac: the small signal on the deformed '
                'geometry, at rest over a period (no motional current V dC/dt at the mechanical frequency). '
                'electric_currents_transient: d/dt (C(x) V) + G(x) V = I with the charge moving with the mesh nodes '
                '(solids and insulating gas; not a conducting fluid flowing through its mesh): an isolated electrode '
                'keeps its charge, a held one draws V dC/dt, exactly the change of its charge per step. The run '
                'starts on the mesh of its start time; each step then uses one geometry, that of the last transfer '
                '(one coupling step behind). Materials with dielectric dispersion, hysteresis, pyroelectric or '
                'seebeck coefficients, an eps_dc of |E| and contact layers with a capacitance may move there but not '
                'deform. Both currents types: prescribed current densities and the values per area of contact layers '
                'and shells hold on the deformed area; the infinite-element layer, mirror planes (across), the axis '
                'and the faces of a periodic sector must stay in place. Both physics share one mesh.',
    create=_create_deformation, validate=_validate_deformation, writes=_writes)

PDE_SOLID_ELECTROSTATIC_FORCE = CouplingType(
    FORCE_COUPLING, 'Electrostatic force (coefficient form PDE -> solid mechanics)', PDE_TYPE_NAME,
    PLANE_SOLID_TYPES,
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
                'must not cover the solid; edges facing void elements load nothing. ' + _NOMINAL_TEXT + ' Triangles '
                'only (3D: electrostatic_solid_force).',
    create=_create_force, validate=_validate_force, writes=_writes)

ELECTROSTATIC_SOLID_FORCE = CouplingType(
    ELECTROSTATIC_FORCE_COUPLING, 'Electrostatic force (electrostatics -> solid mechanics)', ELECTROSTATICS_TYPE_NAME,
    SOLID_TYPES,
    summary='Pulls a solid with the electrostatic (Maxwell stress) force of the electrostatics field around it (MEMS '
            'actuation), in 2D or 3D.',
    description='Every edge (triangles) or face (tetrahedra) between a solid element (stiffness in the last solid '
                'assembly, window only) and an element the electrostatics solves outside the solid gets the Maxwell '
                'stress traction t = E (D . n) - (E . D) n / 2, D = eps0 eps_dc E, E = -grad V from the field-side '
                'element on the current (deformed) geometry, n out of the solid; each facet carries its exact total '
                'force as a uniform traction on its reference length / area (solid.set_coupled_traction, added to the '
                'static load). The permittivity is the electrostatics material (eps_dc) of the field-side element; '
                'the medium around the solid must be solved (eps_dc > 0) and stiffness-free. With solid_moving_mesh '
                'and moving_mesh_deformation (target: the electrostatics) it closes the MEMS loop; stationary: Picard '
                'fixed point, which has no solution past pull-in (the gap closes and the mesh inverts, an error). '
                'List the solid before the electrostatics. ' + _NOMINAL_TEXT + ' Planar or 3D (no axisymmetric '
                'partner).',
    create=_create_electrostatic_force, validate=_validate_electrostatic_force, writes=_writes)


def _selftest_cases():
    """The moving-mesh SelfTestCases (imported on the first registry.selftests(), not by get_registry)."""
    from .selftests_ale import ALE_CASES
    return ALE_CASES


def _currents_selftest_cases():
    """The SelfTestCases of AC and transient currents on a moving mesh (imported on the first registry.selftests())."""
    from ..physics.potential.selftests_moving_currents import MOVING_CURRENTS_CASES
    return MOVING_CURRENTS_CASES


def register(registry, physics):
    """The couplings among those of moving_mesh, the deformed-mesh consumers and the solids that are registered, and
    the selftest loaders: when moving_mesh, coefficient_form_pde, solid_mechanics, solid_mechanics_3d and
    electrostatics all are; when moving_mesh, electric_currents_ac and electric_currents_transient are."""
    names = physics.names
    if MESH_TYPE_NAME in names and names & set(SOLID_TYPES):
        registry.register_coupling(SOLID_MOVING_MESH)
    if MESH_TYPE_NAME in names and names & set(DEFORMED_TYPES):
        registry.register_coupling(MOVING_MESH_DEFORMATION)
    if {PDE_TYPE_NAME, SOLID_TYPE_NAME} <= names:
        registry.register_coupling(PDE_SOLID_ELECTROSTATIC_FORCE)
    if ELECTROSTATICS_TYPE_NAME in names and names & set(SOLID_TYPES):
        registry.register_coupling(ELECTROSTATIC_SOLID_FORCE)
    if {SOLID_TYPE_NAME, SOLID_3D_TYPE_NAME, MESH_TYPE_NAME, PDE_TYPE_NAME, ELECTROSTATICS_TYPE_NAME} <= names:
        registry.register_selftests(_selftest_cases)
    if {MESH_TYPE_NAME, CURRENTS_AC_TYPE_NAME, CURRENTS_TRANSIENT_TYPE_NAME} <= names:
        registry.register_selftests(_currents_selftest_cases)
