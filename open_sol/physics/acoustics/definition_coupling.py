"""Model-layer definition of the pressure_acoustics feature structure_coupling (two-way acoustic-structure interaction
with a solid_mechanics physics in the frequency_response study): param, validation, apply and the bounded memory /
run-time items; joined to the pressure_acoustics features by definition_harmonic. Runtime: structure_coupling.py
(imported by the apply only: the definitions never load the mechanics solver)."""
from ...core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES, INT32_BYTES,
                                     MemoryEstimate, host_lu_bytes, solver_item)
from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...fem.diffusion import FEM_FILL_FACTOR, lagrange_entries_per_dof
from ...fem.diffusion3d import FEM_FILL_FACTOR_3D
from ...model.definition_helpers import (azimuthal_order_of, cudss_external, host_direct_back_end, is_axisymmetric,
                                         resolved_back_end)
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import CUDSS_SOLVE_PHASE, device_pencil_bytes, solve_buffer_bytes, solve_peak_bytes
from ...solvers.host_direct import factor_label, host_direct_precision, solver_host_bytes, superlu_bytes_scale
from ...solvers.sparse_direct import CUDSS_BACK_ENDS

FEATURE = 'structure_coupling'
_SOLID_TYPE = 'solid_mechanics'   # = mechanics.definition.SOLID_TYPE_NAME (the triangles solid)
_SOLID_3D_TYPE = 'solid_mechanics_3d'   # = mechanics.definition3d.SOLID_3D_TYPE_NAME (the tetrahedra solid)
_PIEZOELECTRIC = 'piezoelectric'        # the solid_mechanics_3d setting refused with a coupling
_PLANE_STRAIN = 'plane_strain'    # = mechanics.solver.PLANE_STRAIN
_MIXED = 'mixed'                  # = mechanics.viscoelastic.MIXED
# bounded unknowns of the monolithic system per scalar full-mesh dof: the pressure + two (3D: three) displacement
# components (the solid and the fluid each cover a part of the mesh; both whole: the bound), and its stored entries per
# scalar entry (fluid 1, solid c x c components, the interface blocks inside)
_UNKNOWNS_PER_DOF = {2: 3, 3: 4}
_ENTRIES_PER_ENTRY = {2: 5, 3: 10}
# host CSR copies of a frequency on host SuperLU: the solid's summed free block, the fluid block, bmat's result and the
# equilibrated copy of factorize_host
_MONOLITHIC_COPIES = 4
# value bytes of coupled_pencil.CoupledPencil's terms (constant part, solid mass, fluid stiffness, fluid damping),
# bounded: the first three complex as with losses and PMLs (float64 without)
COUPLED_TERM_VALUE_BYTES = (COMPLEX128_BYTES, COMPLEX128_BYTES, COMPLEX128_BYTES, FLOAT64_BYTES)
_BUILD_INDEX_BYTES = INT32_BYTES + 2 * 8   # its host pattern and int64 rows, one int64 entry position while built
_FACTOR_ITEM = 'structure coupling: monolithic fluid-solid factor (complex SuperLU FEM heuristic, bounded)'
_COPIES_ITEM = 'structure coupling: monolithic system copies per frequency (bounded)'
_BUILD_ITEM = 'structure coupling: host pattern and term values of the coupled pencil (bounded)'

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
    """The frequency_response coupling: validate_coupling with a direct frequency sweep."""
    return validate_coupling(vctx, physics_spec, feature_spec, values, FREQUENCY_RESPONSE_STUDY)


def validate_coupling(vctx, physics_spec, feature_spec, values, study_type):
    """One coupling per physics and per solid; the named physics a planar plane-strain or axisymmetric m = 0
    solid_mechanics in the displacement formulation with the fluid's geometry (3D: a solid_mechanics_3d, not
    piezoelectric, in the displacement formulation); the study `study_type` (a warning otherwise: the domains stay
    rigid obstacles); frequency_response: a direct sweep."""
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
        if method != 'direct':
            issues.append(Issue('error', path, f"sweep_method '{method}' reduces each physics alone, but the coupling "
                                               "solves fluid and solid together: use sweep_method 'direct'"))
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
    if not is_axisymmetric(solid_settings) and solid_settings.get('out_of_plane', _PLANE_STRAIN) != _PLANE_STRAIN:
        issues.append(Issue('error', path, f"the solid '{name}' needs out_of_plane plane_strain (the fluid is per "
                                           'metre of depth)'))
    if solid_settings.get('formulation') == _MIXED:
        issues.append(Issue('error', path, f"the solid '{name}' uses the mixed formulation: set formulation "
                                           'displacement for a structure coupling'))
    return issues


def _memory_estimate(values, n_selected_cells, mesh, context):
    """Bounded (the whole mesh as both fluid and solid, quadratic, complex values): the factor of the monolithic system
    on its back end and what the route of structure_coupling keeps beside it. cuDSS: the coupled pencil's device terms,
    solve buffers and vectors, the factor outside the pool; MUMPS / PARDISO: the scaled host factor, its solver copies
    and the host pencil terms; both the host pattern and terms of the pencil's build. SuperLU: the host factor and the
    per-frequency CSR copies (uncalibrated)."""
    if mesh is None or mesh.kind not in (TRIANGLE_MESH, TETRAHEDRON_MESH):
        return MemoryEstimate()
    dimensions = 3 if mesh.kind == TETRAHEDRON_MESH else 2
    unknowns, entries = (int(round(count)) for count in coupled_size(mesh, 2))
    term_bytes = sum(COUPLED_TERM_VALUE_BYTES)
    build_item = (_BUILD_ITEM, (term_bytes + _BUILD_INDEX_BYTES) * entries)
    back_end = resolved_back_end(context.solvers)
    if back_end in CUDSS_BACK_ENDS:
        mixed = back_end == 'cudss_mixed'
        return MemoryEstimate.from_items(
            host_items=(build_item,),
            run_items=((solver_item('linear', 'structure coupling: device pencil terms, index maps and per-frequency '
                                              'transients (bounded)'),
                        device_pencil_bytes(entries, COUPLED_TERM_VALUE_BYTES, symmetric=True)),
                       (solver_item('linear', 'structure coupling: cuDSS rhs buffer and row scale (bounded)'),
                        solve_buffer_bytes(unknowns, COMPLEX128_BYTES, mixed))),
            transient_items=((CUDSS_SOLVE_PHASE,
                              solver_item('linear', 'structure coupling: cuDSS solve vectors (bounded)'),
                              solve_peak_bytes(unknowns, COMPLEX128_BYTES, mixed)),),
            **cudss_external(((solver_item('linear', 'structure coupling: monolithic cuDSS factor (bounded)'), unknowns,
                               entries, COMPLEX128_BYTES, dimensions, mixed),)))
    fill = FEM_FILL_FACTOR_3D[2] if dimensions == 3 else FEM_FILL_FACTOR
    factor = int(fill * host_lu_bytes(unknowns, dimensions=dimensions))
    host_direct = host_direct_back_end(context.solvers)
    if host_direct is None:
        return MemoryEstimate.from_items(host_items=(
            (solver_item('linear', _FACTOR_ITEM), factor),
            (_COPIES_ITEM, _MONOLITHIC_COPIES * COMPLEX128_CSR_ENTRY_BYTES * entries)))
    label = factor_label(host_direct)
    return MemoryEstimate.from_items(host_items=(
        (solver_item('linear', f'structure coupling: monolithic {label} LDL^T factor (SuperLU FEM heuristic scaled, '
                               'bounded)'),
         int(factor * superlu_bytes_scale(host_direct, symmetric=True, complex_values=True))),
        (solver_item('linear', f'structure coupling: {label} solver copies (bounded)'),
         solver_host_bytes(unknowns, entries, complex_values=True, symmetric=True,
                           mixed=host_direct_precision(host_direct) == 'mixed')),
        build_item))   # the HostPencil keeps the build's term arrays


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
                            'complex symmetric factorisation of [[A_s, w S], [w S^T, (w / omega^2) A_f]] (S = int N n '
                            'phi ds, w = 2 pi axisymmetric) by this physics\' linear role, row-equilibrated; the solid '
                            "records, shows and reports reactions as in its own solve (the fluid traction an external "
                            'load), a background field loads the solid with its p_b. Planar plane-strain or '
                            'axisymmetric m = 0 solids (3D: solid_mechanics_3d, not piezoelectric) in the displacement '
                            "formulation; one coupling per physics and per solid; sweep_method 'direct' only "
                            '(selftests pressure_acoustics_structure_coupling(_3d): a piston-driven elastic layer '
                            'radiating into a fluid).'),
)
