"""Shared model-layer estimates of the physics that factorise a complex symmetric host system through the 'linear'
sparse_direct role and magnetic.circuit.RecycledFactor (magnetic_fields_ac, magnetic_fields_ac_3d,
magnetic_fields_transient, electric_currents_ac): the cuDSS LDL^T memory groups, the host factor items and the
SolveMethod of a harmonic re-solve. Each caller passes the material property names its operator follows. Imports no
cupy and no physics package."""
from dataclasses import replace

from ..core.memory_estimate import (COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES, host_counted_lu_bytes,
                                    solver_item, solver_items)
from ..core.solve_method import HeldObject, MethodStep, SolveMethod
from ..fem.diffusion import cudss_back_end
from ..model.definition_helpers import linear_host_direct_at, linear_solver_cudss, material_follows_state
from ..solvers.host_direct import factor_label, solver_host_bytes, superlu_bytes_scale
from ..solvers.solve_steps import direct_solve_steps

# run-time item labels of a harmonic re-solve's time estimate (the solve method names them)
HOST_BUILD_ITEM = 'window assembly and host build'
FIELD_UPDATE_ITEM = 'source and field update'
REBUILD_ITEM = 'operator rebuild'
RECYCLED_ITEM = 'recycled-factor GMRES iterations'


def _value_label(value_bytes) -> str:
    """'complex128' (16 B, the harmonic default) or 'float64' (8 B: a real symmetric system, RecycledFactor(real=True))."""
    if value_bytes == COMPLEX128_BYTES:
        return 'complex128'
    if value_bytes == FLOAT64_BYTES:
        return 'float64'
    raise ValueError(f'harmonic_direct: value_bytes must be {COMPLEX128_BYTES} or {FLOAT64_BYTES}, got {value_bytes}')


def cudss_ldlt_items(context, n_unknowns, entries, operator_properties, value_bytes=COMPLEX128_BYTES, dimensions=2,
                     symmetric=True) -> dict:
    """from_items groups of the 'linear' cuDSS LDL^T of the complex symmetric host system (value_bytes 8: a real one;
    dimensions 3: the 3D fill law of direct_estimates.factor_device_bytes, tetrahedra; symmetric False: a general LU,
    RecycledFactor(symmetric=False), the whole pattern copied and CUDSS_LU_OVER_LDLT of the factor;
    RecycledFactor: factorize_host at the first solve, so run items; refactorised on its plan when a material of operator_properties
    follows a state: index maps kept, refresh peak transient), its solve vectors (transient) and the factor outside
    the pool, with the labels of its solve-method steps ('factor', 'solve'); empty groups on another back end."""
    from ..solvers.direct_estimates import (CUDSS_REFACTOR_PHASE, CUDSS_SOLVE_PHASE, factor_device_bytes,
                                            index_map_bytes, operator_copy_bytes, refresh_peak_bytes,
                                            solve_buffer_bytes, solve_peak_bytes)
    back_end = cudss_back_end(context.solvers)
    if back_end is None:
        return {'run_items': [], 'transient_items': [], 'external_items': [], 'external_extra': 0, 'factor': [],
                'solve': []}
    mixed = back_end == 'cudss_mixed'
    kind = _value_label(value_bytes)
    run_items = [(f"cuDSS {'lower-triangle ' if symmetric else ''}CSR copies ({kind})",
                  operator_copy_bytes(n_unknowns, entries, value_bytes, symmetric=symmetric, mixed=mixed)),
                 ('cuDSS rhs buffer and row scale', solve_buffer_bytes(n_unknowns, value_bytes, mixed))]
    solve_items = [(CUDSS_SOLVE_PHASE, f'cuDSS solve vectors ({kind}; mixed: the GMRES basis)',
                    solve_peak_bytes(n_unknowns, value_bytes, mixed))]
    refactor_items = []
    if material_follows_state(context, tuple(operator_properties)):   # refactorize on the plan: the device route
        run_items.append(('cuDSS index maps of the refactorisations',
                          index_map_bytes(n_unknowns, entries, symmetric=symmetric)))
        refactor_items.append((CUDSS_REFACTOR_PHASE, 'cuDSS refactorisation (uploaded values, refresh or probe peak)',
                               refresh_peak_bytes(entries, value_bytes, symmetry_check=True,
                                                  n_unknowns=n_unknowns, mixed=mixed)))
    permanent, extra = factor_device_bytes(n_unknowns, entries, value_bytes, dimensions, mixed, symmetric=symmetric)
    run_items, solve_items, refactor_items = (solver_items('linear', group)
                                              for group in (run_items, solve_items, refactor_items))
    external_items = [(solver_item('linear', f"cuDSS {'LDL^T' if symmetric else 'LU'} factor ({kind}, "
                                             f"{'mixed' if mixed else 'double'})"),
                       permanent)]
    return {'run_items': run_items, 'transient_items': solve_items + refactor_items, 'external_items': external_items,
            'external_extra': extra,
            'factor': ([label for label, _ in run_items + external_items]
                       + [HeldObject(label, until='factorise') for _, label, _ in refactor_items]),
            'solve': [HeldObject(label, until='solve') for _, label, _ in solve_items]}


def cudss_ldlt_estimate_items(context, n_unknowns, entries, operator_properties, value_bytes=COMPLEX128_BYTES,
                              dimensions=2, symmetric=True) -> dict:
    """cudss_ldlt_items without the solve-method labels: the keyword groups of MemoryEstimate.from_items."""
    items = cudss_ldlt_items(context, n_unknowns, entries, operator_properties, value_bytes, dimensions, symmetric)
    items.pop('factor')
    items.pop('solve')
    return items


def host_ldlt_factor_items(context, superlu_label, superlu_bytes, n_unknowns, entries,
                           value_bytes=COMPLEX128_BYTES, symmetric=True, fill=None) -> tuple:
    """Host items of the 'linear' factor: SuperLU at its heuristic; a MUMPS / PARDISO back end (double only, the role)
    that heuristic x host_direct.superlu_bytes_scale (complex symmetric LDL^T: RecycledFactor asks symmetric=True;
    symmetric False: its LU) + its own copies (host_direct.solver_host_bytes); none on cuDSS
    (cudss_ldlt_items). fill: the counted entries of one factor triangle (direct_estimates.mesh_factor_entries) in
    place of the heuristic."""
    if linear_solver_cudss(context.solvers):
        return ()
    back_end = linear_host_direct_at(context, n_unknowns)
    complex_values = _value_label(value_bytes) == 'complex128'
    if fill is not None:
        superlu_label = superlu_label.replace('heuristic, uncalibrated', 'counted fill')
        superlu_bytes = host_counted_lu_bytes(fill, n_unknowns) * (value_bytes + 4) / COMPLEX128_CSR_ENTRY_BYTES
    if back_end is None:
        return ((superlu_label, int(superlu_bytes)),)
    label = factor_label(back_end)
    counted = 'fill of the SuperLU heuristic' if fill is None else 'counted fill'
    kind = 'LDL^T' if symmetric else 'LU'
    return ((f'{label} {kind} factor ({_value_label(value_bytes)}, {counted})',
             int(superlu_bytes * superlu_bytes_scale(back_end, symmetric=symmetric, complex_values=complex_values))),
            (f'{label} solver copies (equilibrated operator, row scale)',
             solver_host_bytes(n_unknowns, entries, complex_values=complex_values, symmetric=symmetric,
                               library=back_end)))


def harmonic_direct_method(settings_values, context, sites, rows, labels, triangles, operator_properties,
                           teaching=None, before=(), symmetric=True) -> SolveMethod:
    """SolveMethod of a harmonic re-solve mirroring RecycledFactor: one complex factor, re-solves on it; an operator
    following a state (operator_properties) rebuilds the system and solves by GMRES on the old factor (cuDSS:
    refactorises on its plan). sites = (count, where the unknowns sit), rows: circuit rows, labels: the memory labels
    per step ('assembled', 'factor', 'solve', 'fields'); triangles True: an element system built by finalize (no
    assemble step; triangles False: the finite-volume tensor window). settings_values['frequency'] names the
    frequency. teaching: the caller's teaching fields {'method': SolveMethod kwargs, 'assemble' / 'fields': MethodStep
    kwargs} (equation, symbols, diagram); None: none. before: the physics' own MethodSteps between the assembly and the
    factorisation (what the build computes for the system besides the matrix, e.g. solid-conductor potentials).
    symmetric False: a general (LU) factor, e.g. with a motion term."""
    count, where = sites
    frequency = float(settings_values['frequency'])
    from ..model.schema import solver_backend
    from ..solvers.sparse_direct import expected_back_end
    linear = context.solvers.get('linear')   # 'auto' as the runtime resolves it (run backend, size)
    back_end = ('scipy_splu' if linear is None else
                expected_back_end(linear.values.get('back_end', 'auto'), solver_backend(context.spec),
                                  n_unknowns=int(count) + int(rows)))
    rebuilds = material_follows_state(context, tuple(operator_properties))
    on_cudss = linear_solver_cudss(context.solvers)
    circuit = f' plus {rows} circuit row(s) for the solid conductors' if rows else ''
    built = (f"Ampere's law with the eddy currents at {frequency:.6g} Hz links each of the {int(count):,} unknowns to "
             f'its neighbours: one complex matrix{circuit}.')
    factorise, solved = direct_solve_steps(
        'linear', back_end, symmetric=symmetric,
        factorised='whenever a material changes' if rebuilds and on_cudss else 'once',
        solution='One solve gives the vector potential with its phase everywhere; a new source only needs another '
                 'solve.',
        factor=(() if not triangles else tuple(labels['assembled'])) + tuple(labels['factor']),
        solve=labels['solve'])
    teaching = teaching or {}
    steps = [] if triangles else [MethodStep('assemble', 'Balance each cell with its neighbours (finite volumes)',
                                             built, creates=tuple(labels['assembled']), work=(HOST_BUILD_ITEM,),
                                             terms=('finite_volume_balance',), **teaching.get('assemble', {}))]
    steps += [*before, factorise, solved]
    if rebuilds and not on_cudss:
        steps.append(MethodStep(
            'recycle', 'Re-solve after a material change (GMRES on the old factors)',
            'When a material follows another physics, the matrix is rebuilt and solved by a few iterations that use '
            'the old factors as a guide; only when those fail is it factorised again.',
            role='linear', terms=('gmres',), work=() if triangles else (REBUILD_ITEM, RECYCLED_ITEM),
            equation=(r"\left( \mathbf{L} \mathbf{U} \right)^{-1} \mathbf{K}' \mathbf{a} = \left( \mathbf{L} "
                      r'\mathbf{U} \right)^{-1} \mathbf{b}'),
            symbols=((r"\mathbf{K}'", 'the rebuilt matrix with the new material values'),
                     (r'\mathbf{L} \mathbf{U}', 'the factors of the old matrix: close to the new one, so the '
                                                'iterations need only a few rounds'),
                     (r'\mathbf{a}', 'the complex potential of every unknown')),
            diagram='iteration'))
    elif rebuilds and not triangles:
        steps[0] = replace(steps[0], also_work=(REBUILD_ITEM,))
    steps.append(MethodStep('fields', 'Write the fields back to the mesh',
                            'B, H, the eddy currents and the losses become the fields on the mesh; the coil currents, '
                            'voltages and impedances are summed.',
                            creates=tuple(labels['fields']), work=() if triangles else (FIELD_UPDATE_ITEM,),
                            also_work=(FIELD_UPDATE_ITEM,) if triangles else (),   # priced on triangles only
                            **teaching.get('fields', {})))
    if triangles:
        set_up = (f'The vector potential is one complex unknown on each of the {int(count):,} {where}{circuit}. '
                  f'The build already turns the equations at {frequency:.6g} Hz into one complex matrix; it is '
                  'factorised at the first solve.')
    else:
        set_up = (f'The vector potential is one complex unknown in each of the {int(count):,} {where}. The build '
                  'checks the permeabilities and the held cells on a real copy of the equations; the complex matrix '
                  'is built in the study.')
    return SolveMethod(tuple(steps), set_up=set_up, **teaching.get('method', {}))
