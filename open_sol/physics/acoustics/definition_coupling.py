"""Model-layer definition of the pressure_acoustics feature structure_coupling (two-way acoustic-structure interaction
with a solid_mechanics physics in the frequency_response study): param, validation, apply and the bounded memory /
run-time items; joined to the pressure_acoustics features by definition_harmonic. Runtime: structure_coupling.py
(imported by the apply only: the definitions never load the mechanics solver)."""
from ...core.memory_estimate import COMPLEX128_CSR_ENTRY_BYTES, MemoryEstimate, solver_item
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.model_check import reported_elsewhere
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import azimuthal_order_of, is_axisymmetric
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path, refusal_issue
from ...core.memory_estimate import superlu_host_bytes
from ...solvers.direct_estimates import joined_entries, mesh_factor_entries
from .definition_ports import joined, joined_size, joined_sweep_items

FEATURE = 'structure_coupling'
_SOLID_TYPE = 'solid_mechanics'   # = mechanics.definition.SOLID_TYPE_NAME (the triangles solid)
_SOLID_3D_TYPE = 'solid_mechanics_3d'   # = mechanics.definition3d.SOLID_3D_TYPE_NAME (the tetrahedra solid)
_PIEZOELECTRIC = 'piezoelectric'        # the solid_mechanics_3d setting refused with a coupling
_PLANE_STRAIN = 'plane_strain'    # = mechanics.solver.PLANE_STRAIN
_PLANE_STRESS = 'plane_stress'    # = mechanics.solver.PLANE_STRESS
_MIXED = 'mixed'                  # = mechanics.viscoelastic.MIXED
# an overridden plane-stress solid (core.model_check), for the validation and the build (structure_coupling)
PLANE_STRESS_CONSEQUENCE = (
    'the solid is a thin plate free to thicken out of the plane, loaded by a fluid that is uniform in depth: its '
    'stiffness, wave speeds and coupled resonances are those of plane stress, lower than those of a body as deep as '
    'the fluid')
# bounded unknowns of the monolithic system per scalar full-mesh dof: the pressure + two (3D: three) displacement
# components (the solid and the fluid each cover a part of the mesh; both whole: the bound), and its stored entries per
# scalar entry (fluid 1, solid c x c components, the interface blocks inside)
_UNKNOWNS_PER_DOF = {2: 3, 3: 4}
_ENTRIES_PER_ENTRY = {2: 5, 3: 10}
# host CSR copies: the parts of joined_solve.JoinedPencil (K, M, the losses, the interface), the values of a frequency
# and the equilibrated copy of factorize_host
_MONOLITHIC_COPIES = 6
_JOINED_COPIES = 1   # more with sound ports: the values put into the order of the bordered matrix
_FACTOR_ITEM = 'structure coupling: monolithic fluid-solid factor (complex SuperLU, counted fill, bounded)'
_COPIES_ITEM = 'structure coupling: matrices of the monolithic system (bounded)'

_PARAMS = (
    Param('solid_physics', 'ref', '', label='Solid physics', ref_kind='physics',
          help='The solid_mechanics physics (triangles; tetrahedra: solid_mechanics_3d; the same mesh) whose solid '
               'domains this feature selects: the '
               'fluid pressure loads the solid and the solid normal acceleration drives the fluid on their shared '
               'edges, in one monolithic system (complex per frequency; in time: one Newmark system).',
          tip='The structure physics that vibrates with the sound.'),
)
SOLID_PHYSICS_PARAMS = _PARAMS   # shared with the transient structure_coupling (definition_transient)


def coupled_size(mesh, order) -> tuple:
    """(unknowns, stored entries) bound of the monolithic system on a Triangle- / TetrahedronMeshEstimate at element
    order `order`."""
    dimensions = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    dofs = int(mesh.n_nodes) + (int(mesh.n_edges) if int(order) == 2 else 0)
    entries = lagrange_entries_per_dof(mesh, order) * dofs
    return float(_UNKNOWNS_PER_DOF[dimensions] * dofs), float(_ENTRIES_PER_ENTRY[dimensions] * entries)


def coupled_factor(values, mesh, context, complex_values=False) -> tuple:
    """(unknowns, stored entries, SuperLU bytes) of the monolithic system of a structure_coupling, quadratic: the solid
    on its own elements, the pressure on all of the mesh (bounded), the interface blocks as if at every solid dof; with
    the border of the fluid's sound ports and the closed axes of a periodic cell."""
    from ..mechanics.definition_common import solid_part, solid_scalar_dofs
    dimensions = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    dofs = int(mesh.n_nodes) + int(mesh.n_edges)
    solid = _physics_named(context.spec, values['solid_physics'])
    settings = {**((solid.settings if solid is not None else None) or {}), 'discretization': 'quadratic'}
    solid_dofs = solid_scalar_dofs(context.spec, mesh, settings)
    unknowns = dofs + dimensions * solid_dofs
    entries = lagrange_entries_per_dof(mesh, 2) * (dofs + dimensions * (dimensions + 2) * solid_dofs)
    physics_spec = getattr(context, 'physics_spec', None)
    fluid_settings = (physics_spec.settings if physics_spec is not None else None) or {}
    size = (joined_size(fluid_settings, mesh, context, unknowns, entries) if joined(fluid_settings, context)
            else {'rows': unknowns, 'entries': entries, 'border_factor': 0, 'periodic': ()})
    fill = size['border_factor'] + joined_entries(
        mesh_factor_entries(mesh, 2, dofs, periodic=size['periodic']),
        mesh_factor_entries(mesh, 2, dimensions * solid_dofs, dimensions, periodic=size['periodic'],
                            part=solid_part(context.spec, mesh, settings)))
    unknowns, entries = size['rows'], size['entries']
    return unknowns, entries, superlu_host_bytes(fill, unknowns, entries, complex_values)


def validate_impedance(vctx, physics_spec, feature_spec, values):
    """The 'impedance' wall of both pressure acoustics: 0 is an error (< 0: the param's soft range)."""
    if (values or {}).get('impedance') == 0.0:
        return [Issue('error', feature_path(physics_spec, feature_spec),
                      'impedance 0 is a wall without pressure (p = 0): use sound_soft')]
    return []


def coupled(context) -> bool:
    """True when the estimated physics holds an enabled structure_coupling."""
    physics_spec = getattr(context, 'physics_spec', None)
    return physics_spec is not None and any(feature.enabled and feature.type == FEATURE
                                            for feature in physics_spec.features)


def _apply(ctx, solver, feature_spec, values, selection):
    from ...core.backend import to_host   # lazy: definitions never load the backend at import
    if ctx.domain.grid_kind == TETRAHEDRON_MESH:   # the solid_mechanics_3d interface (faces)
        from .structure_coupling3d import StructureCoupling3D as coupling_class
    else:
        from .structure_coupling import StructureCoupling as coupling_class
    coupling = coupling_class(feature_spec.name, values['solid_physics'],
                              to_host(ctx.domain_mask(selection.entities)), ctx.sim.physics)
    coupling.model_check = reported_elsewhere()   # validate_coupling judged it
    solver.add_structure_coupling(coupling)
    return coupling


def _physics_named(spec, name):
    try:
        return spec.physics_by_name(name)
    except KeyError:
        return None


def _settings(vctx, physics):
    try:
        physics_type = vctx.registry.physics_type(physics.type)
    except KeyError:
        return None
    return vctx.values(physics_type.settings, physics.settings)


def _validate(vctx, physics_spec, feature_spec, values):
    """validate_coupling of the frequency_response study."""
    return validate_coupling(vctx, physics_spec, feature_spec, values, FREQUENCY_RESPONSE_STUDY)


def validate_coupling(vctx, physics_spec, feature_spec, values, study_type):
    """One coupling per physics and per solid; the named physics a planar plane-strain or axisymmetric m = 0
    solid_mechanics in the displacement formulation with the fluid's geometry (3D: a solid_mechanics_3d, not
    piezoelectric, in the displacement formulation); the study `study_type` (a warning otherwise: the domains stay
    rigid obstacles); frequency_response: no modal sweep."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    own = [feature for feature in physics_spec.features if feature.enabled and feature.type == FEATURE]
    if len(own) > 1 and own[-1] is feature_spec:
        issues.append(Issue('error', path, f'{len(own)} structure_coupling features: one per physics (several solid '
                                           'domains: select them all in one, in one solid physics)'))
    if vctx.study_type != study_type:
        issues.append(Issue('warning', path, f'structure_coupling acts in the {study_type} study only (this one '
                                             f'is {vctx.study_type}): the selected domains stay rigid obstacles'))
    elif study_type == FREQUENCY_RESPONSE_STUDY:
        settings = vctx.spec.study.settings if isinstance(vctx.spec.study.settings, dict) else {}
        method = settings.get('sweep_method', 'direct')
        if method == 'modal':
            issues.append(Issue('error', path, "sweep_method 'modal' needs the modes of one physics alone, but the "
                                               "coupling solves fluid and solid together: use sweep_method 'adaptive' "
                                               "or 'direct'"))
    name = values['solid_physics']
    solid = _physics_named(vctx.spec, name) if name else None
    if solid is None:   # empty or unknown: the generic ref checks report it
        return issues
    three_d = bool(vctx.spec.is_3d)
    wanted = _SOLID_3D_TYPE if three_d else _SOLID_TYPE
    if solid.type != wanted:
        issues.append(Issue('error', path, f"solid_physics '{name}' is a {solid.type}: a structure coupling needs a "
                                           f"{wanted} physics on the same {'tetrahedron' if three_d else 'triangle'} "
                                           'mesh'))
        return issues
    solid_mesh, fluid_mesh = vctx.spec.find_mesh(solid), vctx.spec.find_mesh(physics_spec)
    if solid_mesh is not None and fluid_mesh is not None and solid_mesh is not fluid_mesh:
        issues.append(Issue('error', path, f"the solid '{name}' runs on another mesh than '{physics_spec.name}': a "
                                           'structure coupling needs both on one mesh'))
    for other in vctx.spec.physics:
        if other is physics_spec:
            continue
        if any(feature.enabled and feature.type == FEATURE and isinstance(feature.params, dict)
               and feature.params.get('solid_physics') == name for feature in other.features):
            issues.append(Issue('error', path, f"'{name}' is coupled by '{other.name}' too: one structure_coupling "
                                               'per solid'))
    solid_settings, fluid_settings = _settings(vctx, solid), _settings(vctx, physics_spec)
    if not solid_settings or not fluid_settings:
        return issues
    axes = [[axis for axis in 'xyz' if values_of.get(f'periodic_{axis}')]
            for values_of in (solid_settings, fluid_settings)]
    if three_d and (axes[0] or axes[1]):
        issues.append(Issue('error', path, 'periodic axes are not available with a structure coupling in 3D: turn '
                                           'periodic_* off in both physics'))
    elif axes[0] != axes[1]:
        issues.append(Issue('error', path, f"the solid '{name}' is periodic along {', '.join(axes[0]) or 'no axis'}, "
                                           f"the fluid '{physics_spec.name}' along {', '.join(axes[1]) or 'no axis'}: "
                                           'set the same periodic axes in both'))
    elif any(solid_settings.get(f'bloch_k{axis}') for axis in axes[0]):
        issues.append(Issue('warning', path, f"bloch_k of '{name}' is not read: the coupled solve takes the Bloch wave "
                                             f"vector of '{physics_spec.name}' for both"))
    if three_d:
        if solid_settings.get(_PIEZOELECTRIC):
            issues.append(Issue('error', path, f"the solid '{name}' is piezoelectric: not with a structure coupling "
                                               '(set piezoelectric off)'))
        if solid_settings.get('formulation') == _MIXED:
            issues.append(Issue('error', path, f"the solid '{name}' uses the mixed formulation: set formulation "
                                               'displacement for a structure coupling'))
        return issues
    if is_axisymmetric(solid_settings) != is_axisymmetric(fluid_settings):
        issues.append(Issue('error', path, f"the solid '{name}' and '{physics_spec.name}' need the same geometry "
                                           '(both planar or both axisymmetric)'))
    if azimuthal_order_of(solid_settings):
        issues.append(Issue('error', path, f"the solid '{name}' has azimuthal_order "
                                           f'{azimuthal_order_of(solid_settings)}: the fluid is m = 0 (set 0)'))
    out_of_plane = solid_settings.get('out_of_plane', _PLANE_STRAIN)
    if not is_axisymmetric(solid_settings) and out_of_plane != _PLANE_STRAIN:
        text = (f"the solid '{name}' needs out_of_plane plane_strain (the fluid is per metre of depth), got "
                f'{out_of_plane}')
        issues.append(refusal_issue(vctx.spec, path, text, PLANE_STRESS_CONSEQUENCE) if out_of_plane == _PLANE_STRESS
                      else Issue('error', path, text))
    if solid_settings.get('formulation') == _MIXED:
        issues.append(Issue('error', path, f"the solid '{name}' uses the mixed formulation: set formulation "
                                           'displacement for a structure coupling'))
    return issues


def _memory_estimate(values, n_selected_cells, mesh, context):
    """Bounded (coupled_factor): the host complex SuperLU factor of the monolithic
    system (on a cuDSS / MUMPS / PARDISO back end it is that back end's factor: booked as the host bound), its
    matrices and what one reduced model of it holds (uncalibrated; the basis: both physics book their own rows)."""
    if mesh is None or mesh.kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
        return MemoryEstimate()
    unknowns, entries, factor = coupled_factor(values, mesh, context, complex_values=True)
    physics_spec = getattr(context, 'physics_spec', None)
    settings = (physics_spec.settings if physics_spec is not None else None) or {}
    copies = _MONOLITHIC_COPIES + (_JOINED_COPIES if joined(settings, context) else 0)
    return MemoryEstimate.from_items(host_items=(
        (solver_item('linear', _FACTOR_ITEM), factor),
        (_COPIES_ITEM, int(copies * COMPLEX128_CSR_ENTRY_BYTES * entries)),
        *joined_sweep_items(settings, mesh, context, unknowns, entries)))


STRUCTURE_COUPLING_FEATURES = (
    FeatureType(FEATURE, 'Structure coupling', 'domain_condition', 'domain', params=_PARAMS, apply=_apply,
                validate=_validate, memory_estimate=_memory_estimate, memory_estimate_context=True,
                grids=(TRIANGLE_MESH, TETRAHEDRON_MESH),
                summary='Lets the sound and a vibrating solid act on each other: the selected solid domains of a '
                        'solid mechanics physics feel the sound pressure, and their motion makes sound.',
                description='Two-way acoustic-structure interaction in the frequency_response study (exp(+j omega '
                            't)): the selected domains (elements of the named solid_mechanics physics on the same '
                            'triangle mesh; tetrahedra: a solid_mechanics_3d, structure_coupling3d) leave the fluid; on '
                            'their edges (faces) with the fluid the solid takes the '
                            'traction -p n and the fluid the normal acceleration -omega^2 u . n. Each frequency is one '
                            'complex symmetric factorisation of [[A_s, omega w S], [omega w S^T, w A_f]] '
                            'for (u, p / omega) (S = int N n phi ds, w = 2 pi axisymmetric) by this physics\' '
                            'linear role, row-equilibrated; the solid '
                            "records, shows and reports reactions as in its own solve (the fluid traction an external "
                            'load), a background field loads the solid with its p_b. Planar plane-strain (plane '
                            'stress only with model_check overridden) or axisymmetric m = 0 solids (3D: '
                            'solid_mechanics_3d, not piezoelectric) in the displacement '
                            "formulation; one coupling per physics and per solid. sweep_method 'adaptive': one reduced "
                            'model of fluid and solid together, for many frequencies (not with frequency-dependent '
                            'moduli or thermoviscous losses; no modal sweep). A '
                            'periodic cell (2D: the same periodic axes in both physics) carries one Bloch wave vector, '
                            'set by the sound_port that sends or bloch_k of the fluid; sound_port goes with either '
                            '(selftests pressure_acoustics_structure_coupling(_3d): a piston-driven elastic layer '
                            'radiating into a fluid).'),
)
