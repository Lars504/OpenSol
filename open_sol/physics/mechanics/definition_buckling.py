"""The linear_buckling study on the FEM solids (solid_mechanics on triangles, solid_mechanics_3d on tetrahedra):
validation rules, the buckling_table feature and the memory / time estimate additions (FEMSolidCommon.solve_buckling,
buckling.py)."""
from dataclasses import replace

from ...core import time_estimate as te
from ...core.memory_estimate import (FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES, MemoryEstimate, combine, host_real_lu_bytes,
                                     solver_item)
from ...fem.diffusion import lagrange_entries_per_dof
from ...model.definition_helpers import element_order
from ...model.schema import LINEAR_BUCKLING_STUDY, FeatureType, Issue, feature_path
from .buckling import BUCKLING_TABLE_COLUMNS, BucklingTable, buckling_table_result
from .definition_common import background_context, initial_stress_materials, solid_scalar_dofs
from .definition_constant_loads import (CONSTANT_COUPLED, CONSTANT_INITIAL_STRESS, constant_load_issues,
                                        has_constant_part, without_displacement)
from .definition_methods import buckling_method
from .viscoelastic import MIXED

# the 'eigen' role's studies beside the modal ones (definition / definition3d solver_roles)
BUCKLING_STUDIES = (LINEAR_BUCKLING_STUDY,)
_CONSTANT_SETTINGS = (CONSTANT_INITIAL_STRESS, CONSTANT_COUPLED)   # of the solids
# host passes of the K_sigma assembly and the free-dof restrictions of K and K_sigma (bytes per stored entry, guess)
_GEOMETRIC_BYTES_PER_ENTRY = 6 * FLOAT64_CSR_ENTRY_BYTES
# ARPACK basis of the buckling solve: 2 n + 1 Lanczos vectors (scipy's default ncv, at least 20)
_MIN_BASIS = 20
# memory / run-time item labels of the buckling additions, named by the steps of definition_methods.buckling_method
GEOMETRIC_ITEM = 'linear buckling: K_sigma and the free-dof K, K_sigma (host CSR)'
FACTOR_ITEM = solver_item('eigen', 'K factor (host estimate)')
BASIS_ITEM = solver_item('eigen', 'ARPACK basis')
GEOMETRIC_WORK_ITEM = 'linear buckling: K_sigma assembly and free-dof restrictions'


def buckling_issues(vctx, physics_spec, settings_values, path, fem_mesh, mesh_text):
    """Errors in a linear_buckling study for a mesh without the FEM solid (fem_mesh False; mesh_text names the one it
    needs), geometric nonlinearity, the mixed formulation, generalized plane strain, an azimuthal order and a
    piezoelectric solid; info that stress_stiffening is not read (K_sigma is always formed); in every study the rules of
    the constant loads."""
    constant = _solid_constant_issues(background_context(vctx, physics_spec), physics_spec, settings_values)
    return constant + _solid_study_issues(vctx, physics_spec, settings_values, path, fem_mesh, mesh_text)


def _solid_constant_issues(vctx, physics_spec, settings_values) -> list:
    """constant_load_issues of a solid: a support without displacement is no load; an initial stress and the pressure in
    a crack are loads without a switch of their own."""
    scaled = (any(feature.enabled and feature.type == 'crack' for feature in physics_spec.features)
              or (not settings_values.get(CONSTANT_INITIAL_STRESS) and bool(initial_stress_materials(vctx))))
    return constant_load_issues(vctx, physics_spec, settings_values, scaled_elsewhere=scaled,
                                no_load=without_displacement(('displacement', 'prescribed_displacement_domain'),
                                                             ('u_x', 'u_y', 'u_z'), vctx.parameters),
                                constant_settings=_CONSTANT_SETTINGS)


def _solid_study_issues(vctx, physics_spec, settings_values, path, fem_mesh, mesh_text) -> list:
    if vctx.study_type != LINEAR_BUCKLING_STUDY:
        return []
    refused = []
    if not fem_mesh:
        refused.append(f'a tensor mesh (use a {mesh_text} mesh)')
    if settings_values.get('geometric_nonlinearity'):
        refused.append('geometric_nonlinearity (linear buckling is about the undeformed state; a load-stepped '
                       'geometrically nonlinear stationary study follows the post-buckling path)')
    if settings_values.get('formulation') == MIXED:
        refused.append('formulation mixed')
    axisymmetric = settings_values.get('geometry') == 'axisymmetric'
    if not axisymmetric and settings_values.get('out_of_plane') == 'generalized_plane_strain':
        refused.append('out_of_plane generalized_plane_strain')
    if settings_values.get('azimuthal_order'):
        refused.append(f"azimuthal order {settings_values.get('azimuthal_order')}")
    if settings_values.get('piezoelectric'):
        refused.append('a piezoelectric solid')
    issues = [Issue('error', path, f'the {LINEAR_BUCKLING_STUDY} study of {physics_spec.name} is not available with '
                                   f'{text}') for text in refused]
    if settings_values.get('stress_stiffening'):
        issues.append(Issue('info', path, f'stress_stiffening is not read by the {LINEAR_BUCKLING_STUDY} study: '
                                          'K_sigma of the static state is always formed, K is the elastic stiffness'))
    return issues


# ---- buckling_table feature ----
def _apply_buckling_table(ctx, solver, feature_spec, values, selection):
    return BucklingTable()


def _buckling_table_result(session, solver, table, feature_spec, options):
    return buckling_table_result(solver)


def _validate_buckling_table(vctx, physics_spec, feature_spec, values):
    """Warning outside a linear_buckling study: the table has no solve to show."""
    if vctx.study_type == LINEAR_BUCKLING_STUDY:
        return []
    return [Issue('warning', feature_path(physics_spec, feature_spec),
                  f'buckling_table is filled only by a {LINEAR_BUCKLING_STUDY} study (this model runs '
                  f'{vctx.study_type}): its result will be missing')]


def buckling_table_feature(grids):
    """The buckling_table FeatureType on `grids` (the FEM meshes of the type)."""
    return FeatureType(
        'buckling_table', 'Buckling table', 'monitor', None, result_kind='table', grids=tuple(grids),
        description=('Critical load factors of the last linear_buckling solve, smallest positive first. With constant '
                     'loads (constant_load) the factor multiplies the other loads only, on top of the constant ones '
                     '(extra constant_loads True). Result '
                     f"'table', one row per mode: {', '.join(BUCKLING_TABLE_COLUMNS)} (1-based rank; the applied "
                     'loads x load_factor buckle). Extras selected_mode, n_requested. Load factor versus a '
                     "parameter: a derived value with source '<physics>.<this feature>', expression load_factor, "
                     'operation at, at = 0 (the first mode).'),
        summary="Lists the critical load factors found by a 'Linear buckling' study.",
        apply=_apply_buckling_table, result=_buckling_table_result, validate=_validate_buckling_table)


# ---- estimates ----
def _counts(settings_values, mesh, dimensions, spec):
    """(vector unknowns, stored entries of K) of the FEM solid from the mesh estimate counts (the solid's
    share: solid_scalar_dofs)."""
    order = element_order(settings_values)
    unknowns = dimensions * solid_scalar_dofs(spec, mesh, settings_values)
    return unknowns, int(round(dimensions * lagrange_entries_per_dof(mesh, order) * unknowns))


def _is_buckling(context):
    return context.spec.study.solves(context.physics_spec.name) and context.spec.study.type == LINEAR_BUCKLING_STUDY


def with_buckling_memory(estimate, fem_kind, dimensions):
    """memory_estimate of a solid type: `estimate` (which prices the static solve of a linear_buckling study as a
    stationary one) + on a fem_kind mesh in that study the buckling items: K_sigma and the free-dof copies of K and
    K_sigma (host CSR), the eigen runtime's K factor (host heuristic; cuDSS keeps it outside the pool instead) and the
    ARPACK basis; its solve method (definition_methods.buckling_method) replaces the static one of `estimate`, whose
    steps it reuses."""
    def memory_estimate(settings_values, mesh, context):
        base = estimate(settings_values, mesh, context)
        if mesh.kind != fem_kind or not _is_buckling(context):
            return base
        if len(base.methods) != 1:
            raise ValueError(f'linear buckling: the wrapped estimate carries {len(base.methods)} solve methods, '
                             'expected the static one')
        unknowns, entries = _counts(settings_values, mesh, dimensions, context.spec)
        n_modes = int(context.spec.study.settings.get('n_modes', 3) or 3)
        basis = max(2 * n_modes + 1, _MIN_BASIS)
        split = has_constant_part(context.physics_spec, settings_values, LINEAR_BUCKLING_STUDY, _CONSTANT_SETTINGS)
        extra = MemoryEstimate.from_items(host_items=(   # constant loads: their K_sigma, the scaled one, K + the first
            (GEOMETRIC_ITEM, (6 if split else 3) * FLOAT64_CSR_ENTRY_BYTES * entries),
            (FACTOR_ITEM, host_real_lu_bytes(unknowns, dimensions)),
            (BASIS_ITEM, basis * FLOAT64_BYTES * unknowns)))
        method = buckling_method(base.methods[0], context, unknowns=unknowns, n_modes=n_modes,
                                 n_basis=min(basis, unknowns), stiffened=(GEOMETRIC_ITEM,),
                                 stiffened_work=(GEOMETRIC_WORK_ITEM,), factor=(FACTOR_ITEM,), basis=(BASIS_ITEM,),
                                 ring=0 if settings_values.get('geometry') == 'axisymmetric' else -1, constant=split)
        return replace(combine((base, extra)), methods=()).with_methods(
            (method,), given=(GEOMETRIC_ITEM, FACTOR_ITEM, BASIS_ITEM) + base.methods[0].labels())
    return memory_estimate


def with_buckling_time(estimate, fem_kind, dimensions):
    """time_estimate of a solid type: `estimate` (the static solve priced as stationary) + on a fem_kind mesh in a
    linear_buckling study the K_sigma assembly and restrictions and the 'eigen' role's one factorisation and ARPACK
    solve."""
    def time_estimate(settings_values, mesh, context):
        base = estimate(settings_values, mesh, context)
        context = background_context(context, context.physics_spec)
        if mesh.kind != fem_kind or context.study.type != LINEAR_BUCKLING_STUDY:
            return base
        unknowns, entries = _counts(settings_values, mesh, dimensions, context.spec)
        eigenpairs = float(context.count('buckling_modes', 3) or 3)
        # constant loads: a second static state on the same factor (its solve is small) and its K_sigma
        split = has_constant_part(context.physics_spec, settings_values, LINEAR_BUCKLING_STUDY, _CONSTANT_SETTINGS)
        items = (te.TimeItem(GEOMETRIC_WORK_ITEM, 'assembly', 2.0 if split else 1.0, 'guess',
                             (te.HostStream(_GEOMETRIC_BYTES_PER_ENTRY * entries),)),)
        return te.combine((base, te.TimeEstimate(items),
                           context.solver_work('eigen', unknowns=float(unknowns), nnz=float(entries),
                                               value_bytes=FLOAT64_BYTES, dimensions=dimensions,
                                               eigenpairs=eigenpairs, solves=1.0, factorizations=1.0)))
    return time_estimate
