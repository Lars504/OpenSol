"""Profile the driven em_fdfd_3d on a 'tetrahedra' mesh (frequency_domain, quadratic Nedelec elements, gpu, cuDSS):
the operator of every wavelength summed by the element kernel on the device (em3d fem_device3d) and refactorised in
place. Runs (a current box in a vacuum window with a glass block, builtin mesher, PML shell of 3 cells on every face, 6
wavelengths 1.00-1.05 um; elements / dofs about): 'sweep_small' (1.3e4 / 8e4) and 'sweep_medium' (4.1e4 / 2.5e5).
About 40 s by estimate; --runs picks one, --warmup runs the small model first (kernel compiles, cuDSS load), --host
runs the same models on the host assembly it replaces (its own report: the comparison of the whole run).
--kernels instead sweeps box models (PML, dispersive, anisotropic and magnetic media, a PEC block, an impedance
surface) of 1.0e4 and 4.1e4 elements over 6 frequencies on both routes (same cuDSS back end) and prints per frequency
ms of the assembly, the factorisation and the solve, their ratios, factorisations, the whole sweep, and the largest
relative differences of matrix, row scale and fields; with --large also 1.0e5 elements (6.5e5 dofs: a factor of many
GB). The device route should pay from a few thousand elements on (estimate). Run from any folder:
python profiler_solver_em_fdfd_3d_assembly.py [--warmup] [--host] [--runs NAME ...] [--no-cprofile]
python profiler_solver_em_fdfd_3d_assembly.py --kernels [--large]"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_em_bor_fdtd_common import methods, take_flag  # noqa: E402
from profiler_harness import SOLVER_ROLE_PARTS, STUDY_PARTS, main  # noqa: E402

WINDOW = 1.2e-6                              # m, side of the vacuum window
CELLS = {'sweep_small': 7, 'sweep_medium': 13}   # window cells per side (odd: the current box is the centre cell)
PML_CELLS = 3
MOMENT = 1e-12                               # A m
WAVELENGTHS = tuple(1e-6 * (1.0 + 0.01 * index) for index in range(6))   # m
# --kernels: (label, window cells per side); 6 (cells + 2)^3 elements (2 PML cells on the three hi faces)
BOX_MODELS = (('1.0e4 elements', 10), ('4.1e4 elements', 17))
LARGE_BOX_MODEL = ('1.0e5 elements', 24)
N_FREQUENCIES, FREQUENCY_STEP = 6, 0.01      # the first one compiles, builds the pattern and plans: reported apart


def _sweep_spec(cells):
    """em_fdfd_3d frequency_domain over WAVELENGTHS on cells^3 window cells (module docstring)."""
    from open_sol.core.constants import TETRAHEDRON_MESH
    from open_sol.model.schema import FREQUENCY_DOMAIN_STUDY
    from open_sol.model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                                     PhysicsSpec, SolverDefaultsSpec, StudySpec)
    dx = WINDOW / cells
    low, high = 0.5 * WINDOW - 0.5 * dx, 0.5 * WINDOW + 0.5 * dx
    source = {f'{axis}{side}': value for axis in 'xyz' for side, value in ((0, low), (1, high))}
    block = {'x0': 0.0, 'y0': 0.0, 'z0': 0.0, 'x1': WINDOW, 'y1': WINDOW, 'z1': 2.0 * dx}
    settings = {f'bc_{axis}_{side}': 'cpml' for axis in 'xyz' for side in ('lo', 'hi')}
    settings.update(pml_cells=PML_CELLS, wavelength=WAVELENGTHS[0], discretization='quadratic')
    current = {'current_density_x': 0.0, 'current_density_y': 0.0, 'current_density_z': MOMENT / dx ** 3}
    return ModelSpec(
        title=f'Profiler: driven em_fdfd_3d on tetrahedra, {cells} window cells per side',
        domain=DomainSpec(size_x=WINDOW, size_y=WINDOW, size_z=WINDOW),
        geometry=[GeometrySpec('jbox', 'box', source), GeometrySpec('block', 'box', block)],
        materials=[MaterialSpec('vacuum', properties={'eps_r': 1.0}, selection=['all']),
                   MaterialSpec('glass', properties={'eps_r': 2.25}, selection=['block'])],
        physics=[PhysicsSpec('em', 'em_fdfd_3d', settings=settings,
                             features=[FeatureSpec('src', 'volume_current', selection=['jbox'], params=current)])],
        mesh=MeshSpec(kind=TETRAHEDRON_MESH, mode='uniform', dx=dx, mesher='builtin'),
        solver_defaults=SolverDefaultsSpec(backend='gpu'),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': list(WAVELENGTHS)}))


def _specs():
    return {run: _sweep_spec(cells) for run, cells in CELLS.items()}


def _warmup_specs():
    """{run: ModelSpec} of --warmup: the small sweep (cuDSS load, kernels)."""
    return {'sweep_small': _sweep_spec(CELLS['sweep_small'])}


EM3D = 'open_sol.physics.em3d'
PARTS = STUDY_PARTS + SOLVER_ROLE_PARTS + methods(f'{EM3D}.fem_solver3d:FEMResonancePhysics3D', 'physics', (
    'finalize', 'solve_harmonic', '_element_materials', '_note_absorption')
) + methods(f'{EM3D}.fem3d:FEMPhysics3D', 'fem physics', (
    'solve_driven', 'driven_system', '_assemble', '_pinned', '_factorize')
) + (
    (f'{EM3D}.fem_driven3d:DrivenChannel3D.solve_free', 'driven: solve_free (solve, residual check)'),
    (f'{EM3D}.fem_driven3d:DrivenChannel3D.sources_balance', 'driven: sources_balance'),
    (f'{EM3D}.fem_device3d:DeviceDrivenAssembly3D.begin', 'device assembly: begin (materials, free dofs)'),
    (f'{EM3D}.fem_device3d:DeviceDrivenAssembly3D.assemble', 'device assembly: assemble'),
    (f'{EM3D}.fem_device3d:_DevicePattern.__init__', 'device assembly: pattern, slots, uploads (once)'),
    (f'{EM3D}.fem_device3d:_DevicePattern.sum_elements', 'device assembly: sum_elements (element kernels)'),
    (f'{EM3D}.fem_device3d:DeviceDrivenOperator3D.factorize', 'device assembly: factorize (pencil refresh)'),
    ('open_sol.fem.assembly3d:assemble_nedelec_parts_3d', 'fem: assemble_nedelec_parts_3d (host blocks)'),
    ('open_sol.fem.dofs3d:nedelec_dofs_3d', 'fem: nedelec_dofs_3d'),
    ('open_sol.model.tetrahedral_meshing:tetrahedralize', 'mesh: tetrahedralize'),
)


# ---- --kernels: the device assembly against the host assembly on identical models ----
def _sweep(cells, on_device):
    """(fem, omegas, [seconds per phase and frequency], [solutions]) of one route of the box model."""
    import cupy as cp
    from open_sol.physics.em3d.selftests_fem_device3d import _BOX_FACES, _OMEGA, _box
    fem = _box((cells,) * 3, _BOX_FACES, 2, film=True)
    fem._device_assembly_allowed = on_device
    omegas = [_OMEGA * (1.0 + FREQUENCY_STEP * index) for index in range(N_FREQUENCIES)]
    records, solutions = [], []
    for omega in omegas:
        cp.cuda.Device().synchronize()
        start = time.perf_counter()
        solve = fem.solve_driven(omega)   # every phase ends in a host read of its device results
        cp.cuda.Device().synchronize()
        record = {name: solve.info[f'{name}_seconds'] for name in ('assembly', 'factor', 'solve')}
        records.append({**record, 'total': time.perf_counter() - start})
        solutions.append(solve.solutions[:, 0].copy())
    if (fem.work_counters()['device_assemblies'] > 0) != on_device:
        raise RuntimeError(f'the sweep did not run on the {"device" if on_device else "host"} assembly '
                           f'(back end {fem.linear_solver.back_end})')
    return fem, omegas, records, solutions


def _compare_model(label, cells):
    """Print one box model's phase times on both routes and the differences on identical input."""
    import cupy as cp
    import numpy as np
    from open_sol.physics.em3d.fem_driven3d import prepare_driven_3d
    from open_sol.physics.em3d.selftests_fem_device3d import operator_differences
    host, omegas, host_records, host_solutions = _sweep(cells, False)
    host_channel = prepare_driven_3d(host, omegas[-1])
    host_factorizations = host.linear_solver.work_counters()['factorizations']
    host.release()   # one factor on the device at a time
    cp.get_default_memory_pool().free_all_blocks()
    device, _, device_records, device_solutions = _sweep(cells, True)
    device_channel = prepare_driven_3d(device, omegas[-1], device=device._device_driven())
    print(f'\n{label}: {device.mesh.n_elements} elements, {device_channel.unknowns} dofs, {len(omegas)} frequencies; '
          f'factorisations: host {host_factorizations}, device '
          f"{device.linear_solver.work_counters()['factorizations']}\n"
          f"  {'ms per frequency (median after the first)':<44}{'host':>12}{'device':>12}{'ratio':>10}")
    for name, text in (('assembly', 'assembly (terms, loads included)'), ('factor', 'factorisation'),
                       ('solve', 'solve, residual check, outputs'), ('total', 'one frequency')):
        _print_row(text, *(statistics.median(record[name] for record in records[1:])
                           for records in (host_records, device_records)))
    _print_row('first frequency (pattern, plan, compiles)', host_records[0]['total'], device_records[0]['total'])
    _print_row('whole sweep', *(sum(record['total'] for record in records)
                                for records in (host_records, device_records)))
    fields = max(np.linalg.norm(b - a) / np.linalg.norm(a) for a, b in zip(host_solutions, device_solutions))
    differences = operator_differences(host_channel, device_channel)
    print(f"  largest relative differences: matrix {differences['matrix']:.1e}, row scale "
          f"{differences['row_scale']:.1e}, fields {fields:.1e}", flush=True)
    del device_channel
    device.release()
    cp.get_default_memory_pool().free_all_blocks()


def _print_row(name, host, device):
    print(f'  {name:<44}{1e3 * host:>12.1f}{1e3 * device:>12.1f}{host / device:>9.1f}x', flush=True)


def compare_kernels(large):
    """--kernels: every box model on both routes."""
    for model in BOX_MODELS + ((LARGE_BOX_MODEL,) if large else ()):
        _compare_model(*model)


def _run():
    if '--kernels' in sys.argv[1:] and not profiler_harness.CHECK_ONLY:
        compare_kernels('--large' in sys.argv[1:])
        return
    host = take_flag('--host')
    if host and not profiler_harness.CHECK_ONLY:   # a process-wide switch: never in the shared check process
        from open_sol.physics.em3d.fem3d import FEMPhysics3D
        FEMPhysics3D._device_assembly_allowed = False
    main('em_fdfd_3d_assembly' + '_host' * host, PARTS, __doc__, specs=_specs, warmup_specs=_warmup_specs)


if __name__ == '__main__':
    _run()
