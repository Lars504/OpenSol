"""Profile the transient step of heat on element meshes at a fixed step and operator (FEMHeatPhysics[3D] on
fem.diffusion_device) on the gpu: a slab with a held face, a convective face, a heat source ramped in time and two
probes, whole models through api.run, 100 implicit-Euler steps (a tenth of them with --large). Runs per mesh and
order, each with the Automatic solver (cuDSS where nvmath-python is installed, else host SuperLU, which keeps the host
step) and with a double pcg (tolerance 1e-10):
  'triangles_P1' (~3.4e4 unknowns, 6.8e4 elements)     --large ~5.7e5
  'triangles_P2' (~3.4e4 unknowns, 1.7e4 elements)     --large ~5.7e5
  'tetrahedra_P1' (~3.0e4 unknowns, 1.6e5 elements)    --large ~4.9e5
  'tetrahedra_P2' (~3.0e4 unknowns, 2.0e4 elements)    --large ~4.9e5
Parts: device step, its binding and transfers, the host solve and load assembly, linear solver, factorisation,
publish, probes. --warmup runs coarse meshes first. Estimated (not measured) below a minute; --large several minutes (the
tetrahedra cuDSS factors take GBs). --previous: the same runs on the host-vector step (own output folder), the whole-run
comparison.
--kernels: no profile; the previous step (host vectors, FEMDiffusionSystem[3D].solve) against the device step from one
initial state over the same STEPS steps on structured meshes of these sizes: time per step, the part inside the linear
solver, CG iterations, factorisations, largest relative difference of the final field and of the probe series.
Expected (an estimate, to be checked here): the device step pays from ~1e4 unknowns with cuDSS; with pcg the gain per
step is about the same time, so a small share of a step of many CG iterations. Run from any folder:
python profiler_solver_heat_fem_step.py [--kernels] [--large] [--previous] [--warmup] [--repeat N] [--no-cprofile]
[--runs NAME ...]"""
import functools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_diffusion_parts import methods  # noqa: E402
from profiler_solver_heat_fem import PARTS as HEAT_FEM_PARTS  # noqa: E402

PARTS = (HEAT_FEM_PARTS
         + methods('open_sol.physics.heat.solver_fem:FEMHeatPhysics', ('_record_probes', '_source'), 'heat triangles')
         + methods('open_sol.physics.heat.solver_fem3d:FEMHeatPhysics3D', ('_record_probes', '_source'),
                   'heat tetrahedra'))

SIZE = 1e-3                    # m, side of the square / cube
CONDUCTIVITY, DENSITY, CAPACITY = 1.0, 1000.0, 1000.0   # W/(m K), kg/m^3, J/(kg K)
T0, T_AIR = 293.15, 283.15     # K
TRANSFER = 1000.0              # W/(m^2 K) on x_hi
SOURCE = 1e8                   # W/m^3, doubled over the run
FOURIER = 10.0                 # D dt / h^2, h = one division: fixes the step, so the CG iterations, at any size
STEPS = 100
LARGE_STEPS = 10
WARMUP_STEPS = 3               # --kernels, untimed: the host solve of the assembly, the binding, one compiled step
WARMUP_DIVISIONS = 8           # --warmup: the coarse whole models
CG_TOLERANCE = 1e-10
# (mesh kind, order) -> divisions per side (default, --large)
DIVISIONS = {('triangles', 1): (172, 706), ('triangles', 2): (86, 353),
             ('tetrahedra', 1): (30, 78), ('tetrahedra', 2): (15, 39)}


def time_step(divisions):
    """dt [s] of FOURIER."""
    return FOURIER * (SIZE / divisions) ** 2 * DENSITY * CAPACITY / CONDUCTIVITY


# ---- whole models ----
def slab_spec(kind, order, divisions, steps, solver):
    """The slab on a builtin mesh of `divisions` elements per side; solver: 'automatic' or 'pcg'."""
    from open_sol.model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                                     PhysicsSpec, SolverSpec, StudySpec)
    solid = kind == 'tetrahedra'
    depth, z = ({'size_z': SIZE}, {'z': 0.5 * SIZE}) if solid else ({}, {})
    dt = time_step(divisions)
    features = [FeatureSpec('wall', 'temperature', ['x_lo'], {'temperature': T0}),
                FeatureSpec('air', 'convection', ['x_hi'], {'h': TRANSFER, 'T_ext': T_AIR}),
                FeatureSpec('source', 'heat_source', ['all'], {'Q': f'{SOURCE!r} * (1 + t / {steps * dt!r})'}),
                FeatureSpec('middle_probe', 'temperature_probe', ['middle']),
                FeatureSpec('outlet_probe', 'temperature_probe', ['outlet'])]
    spec = ModelSpec(
        title=f'Profile: transient slab, {kind} P{order}, {divisions} divisions',
        domain=DomainSpec(size_x=SIZE, size_y=SIZE, **depth),
        geometry=[GeometrySpec('middle', 'point', {'x': 0.5 * SIZE, 'y': 0.5 * SIZE, **z}),
                  GeometrySpec('outlet', 'point', {'x': 0.9 * SIZE, 'y': 0.3 * SIZE, **z})],
        materials=[MaterialSpec('solid', properties={'k': CONDUCTIVITY, 'rho': DENSITY, 'cp': CAPACITY},
                                selection=['all'])],
        physics=[PhysicsSpec('heat', 'heat', settings={
            'T0': T0, 'time_mode': 'transient', 'time_step': dt,
            'discretization': 'linear' if order == 1 else 'quadratic'}, features=features)],
        meshes=[MeshSpec(name='mesh', kind=kind, mode='uniform', dx=SIZE / divisions, mesher='builtin')],
        study=StudySpec(type='time_dependent', settings={'duration': steps * dt}))
    if solver == 'pcg':
        spec.solvers.append(SolverSpec('cg', 'pcg', {'precision': 'double', 'tolerance': CG_TOLERANCE}))
        spec.physics_by_name('heat').solvers['linear'] = 'cg'
    return spec


def slab_specs(large):
    """{run name: spec} of every mesh, order and solver."""
    steps = LARGE_STEPS if large else STEPS
    return {f'{kind}_P{order}_{solver}': slab_spec(kind, order, divisions[large], steps, solver)
            for (kind, order), divisions in DIVISIONS.items() for solver in ('automatic', 'pcg')}


def warmup_slab_specs():
    """{run name: spec} of --warmup: every run's mesh kind, order and solver on WARMUP_DIVISIONS (compiles, cuDSS load)."""
    return {f'{kind}_P{order}_{solver}': slab_spec(kind, order, WARMUP_DIVISIONS, WARMUP_STEPS, solver)
            for kind, order in DIVISIONS for solver in ('automatic', 'pcg')}


def use_host_step():
    """Private seam of --previous: no heat system of this process asks for the device step."""
    from open_sol.physics.heat.solver_fem import FEMHeatMixin
    prepare = FEMHeatMixin.prepare

    @functools.wraps(prepare)
    def host_prepare(self, domain):
        prepare(self, domain)
        self.system.device_steps = False
    FEMHeatMixin.prepare = host_prepare


# ---- --kernels: the previous step against the device step ----
def build_mesh(kind, divisions):
    """Structured mesh of the square (two triangles per cell) / cube (six Kuhn tetrahedra per cell)."""
    import numpy as np

    from open_sol.fem.mesh3d import structured_box_mesh
    from open_sol.fem.selftests_harmonic import _rectangle_mesh
    edges = np.linspace(0.0, SIZE, divisions + 1)
    return structured_box_mesh(edges, edges, edges) if kind == 'tetrahedra' else _rectangle_mesh(edges, edges)


def build_solver(mesh, order, divisions, solver, on_device):
    """(heat physics, its probes) of the slab on `mesh` without a model; on_device False: the previous step."""
    import numpy as np

    from open_sol.core.fv_diffusion import BCSide
    from open_sol.fem.domain import TriangleDomain
    from open_sol.fem.domain3d import TetrahedronDomain
    from open_sol.physics.heat.solver_fem import FEMHeatPhysics
    from open_sol.physics.heat.solver_fem3d import FEMHeatPhysics3D
    from open_sol.solvers.pcg import PCGSolver
    from open_sol.solvers.sparse_direct import SparseDirectSolver
    linear_solver = (PCGSolver(precision='double', tolerance=CG_TOLERANCE, backend='gpu') if solver == 'pcg'
                     else SparseDirectSolver('cudss', backend='gpu'))
    solid = mesh.points.shape[1] == 3
    domain = (TetrahedronDomain if solid else TriangleDomain)(mesh, backend='gpu')
    heat = (FEMHeatPhysics3D if solid else FEMHeatPhysics)(
        domain, T0=T0, order=order, time_mode='transient', time_step=time_step(divisions), linear_solver=linear_solver)
    heat.system.device_steps = on_device   # before the first probe sample
    axes = ('k_xx', 'k_yy', 'k_zz') if solid else ('k_xx', 'k_yy')
    for name, value in (*((axis, CONDUCTIVITY) for axis in axes), ('rho', DENSITY), ('cp', CAPACITY)):
        getattr(domain.materials, name)[...] = value
    heat.set_face_bc('x_lo', BCSide('dirichlet', value=T0))
    heat.set_face_bc('x_hi', BCSide('robin', h=TRANSFER, external=T_AIR))
    probes = []
    for fractions in ((0.5, 0.5, 0.5), (0.9, 0.3, 0.5)):
        point = SIZE * np.array(fractions[:mesh.points.shape[1]])
        probes.append(heat.add_probe_at(point) if solid
                      else heat.add_probe_node(int(np.argmin(((mesh.points - point) ** 2).sum(axis=1)))))
    return heat, probes


def timed_steps(heat, divisions, steps) -> dict:
    """Seconds per step (all, inside linear_solver.solve), CG iterations per step and the seconds of the untimed second
    step (the binding on the device route) of `steps` steps after WARMUP_STEPS."""
    from open_sol.core.backend import synchronize
    dt, solver = time_step(divisions), heat.system.linear_solver
    inside, solve = [0.0], solver.solve

    def timed_solve(*args, **kwargs):
        synchronize('gpu')
        start = time.perf_counter()
        try:
            return solve(*args, **kwargs)
        finally:
            synchronize('gpu')
            inside[0] += time.perf_counter() - start
    solver.solve = timed_solve

    def advance(step):
        heat.Q_ext[...] = SOURCE * (1.0 + step / (WARMUP_STEPS + steps))
        heat.step(step * dt, dt)

    untimed = []
    for step in range(WARMUP_STEPS):
        synchronize('gpu')
        start = time.perf_counter()
        advance(step)
        synchronize('gpu')
        untimed.append(time.perf_counter() - start)
    inside[0], iterations = 0.0, solver.work_counters().get('cg_iterations', 0)
    synchronize('gpu')
    start = time.perf_counter()
    for step in range(WARMUP_STEPS, WARMUP_STEPS + steps):
        advance(step)
    synchronize('gpu')
    seconds = time.perf_counter() - start
    counters = solver.work_counters()
    return {'step': seconds / steps, 'solve': inside[0] / steps, 'second': untimed[1],
            'iterations': (counters.get('cg_iterations', 0) - iterations) / steps,
            'factorizations': counters['factorizations']}


def compare_steps(large):
    """Print the previous step against the device step for every mesh, order and solver."""
    import numpy as np

    from open_sol.core.backend import cp, gpu_available
    from open_sol.solvers.cudss_factor import cudss_available
    if not gpu_available():
        raise SystemExit('--kernels compares gpu steps: no usable GPU')
    solvers = ('cudss', 'pcg') if cudss_available() else ('pcg',)
    if len(solvers) == 1:
        print('nvmath-python (cuDSS) is not installed: pcg only')
    steps = LARGE_STEPS if large else STEPS
    for (kind, order), sizes in DIVISIONS.items():
        divisions = sizes[large]
        mesh = build_mesh(kind, divisions)
        for solver in solvers:
            timings, fields, series = {}, {}, {}
            for route in ('host', 'device'):   # one after the other: one factor on the device at a time
                heat, probes = build_solver(mesh, order, divisions, solver, route == 'device')
                timings[route] = timed_steps(heat, divisions, steps)
                taken = heat.system.n_device_steps
                if taken != (WARMUP_STEPS + steps - 1 if route == 'device' else 0):
                    raise RuntimeError(f'the {route} route took {taken} device steps')
                fields[route] = heat.system.host_values.copy()
                series[route] = np.array([probe.get_data()[1] for probe in probes], dtype=np.float64)
                unknowns = heat.system.free_ids().size
                release = getattr(heat.system.linear_solver, 'release_factor', None)
                if release is not None:
                    release()   # cuDSS memory lies outside the cupy pool
                del heat, probes
                cp.get_default_memory_pool().free_all_blocks()
            rise = float(np.abs(fields['host']).max())
            print(f'\n{kind} P{order}, {solver}: {unknowns} unknowns, {mesh.n_elements} elements, {steps} steps after '
                  f'{WARMUP_STEPS} untimed', flush=True)
            for route, timing in timings.items():
                step, solve = 1e3 * timing['step'], 1e3 * timing['solve']
                print(f'  {route:7s}{step:10.3f} ms per step, {solve:10.3f} ms of it in the linear solver, '
                      f'{step - solve:9.3f} ms beside it; {timing["iterations"]:.1f} CG iterations per step, '
                      f'{timing["factorizations"]} factorisation(s); second step {1e3 * timing["second"]:.1f} ms')
            host, device = timings['host'], timings['device']
            beside = [timing['step'] - timing['solve'] for timing in (host, device)]
            print(f'  host / device: {host["step"] / device["step"]:.2f} per step, '
                  f'{beside[0] / beside[1]:.2f} beside the linear solver; '
                  f'largest difference / rise: field {np.abs(fields["device"] - fields["host"]).max() / rise:.2e}, '
                  f'probes {np.abs(series["device"] - series["host"]).max() / rise:.2e} (float32 T)', flush=True)


def _main():
    flags = {}
    for name in ('kernels', 'large', 'previous'):
        flags[name] = f'--{name}' in sys.argv
        if flags[name]:
            sys.argv.remove(f'--{name}')
    if flags['kernels'] and not profiler_harness.CHECK_ONLY:
        return compare_steps(flags['large'])
    if flags['previous'] and not profiler_harness.CHECK_ONLY:
        use_host_step()
    name = 'heat_fem_step' + ('_large' if flags['large'] else '') + ('_previous' if flags['previous'] else '')
    return profiler_harness.main(name, PARTS, __doc__, specs=lambda: slab_specs(flags['large']),
                                 warmup_specs=warmup_slab_specs,
                                 note='host-vector steps' if flags['previous'] else 'device steps')


if __name__ == '__main__':
    _main()
