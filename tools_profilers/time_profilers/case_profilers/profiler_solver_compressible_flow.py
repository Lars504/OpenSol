"""Profile compressible_flow (finite volume, MUSCL-HLLC, SSP-RK2) on the gpu: whole models, and the fused kernels
against the array formulation they replace.

Models (cells = state cells; about the given number of finite-volume steps): 'box_256' a periodic Euler box of 256^2
with a probe (the SI fields every step), 200 steps; 'box_1024' the same box of 1024^2 without one, 200 steps;
'chamber_1024' 1024^2 with viscosity, gravity, isothermal walls and a solid block, 150 steps; 'box_3d' a periodic
Euler box of 160^3, 60 steps. First estimate ~1 min in all (builds and output included); --scale F multiplies the
cells per axis (2: 2048^2 and 320^3, ~5 GB of device memory, minutes). The parts are synchronised at their edges; the
finite-volume steps, the step limit with its host read and the field output are parts of their own.

--kernels: no model run; one flow after the other on identical random states, the three launches per stage of the fused
kernels against the reference (the host twins run on device arrays: the array formulation, one HLLC kernel, plus the
copies into the flux scratch). Prints ms per finite-volume step, step limit and field output (synchronised, first call
discarded), their ratios and the largest difference after one step, relative to each component's largest value.
Run from any folder: python profiler_solver_compressible_flow.py [--warmup] [--scale F] [--no-cprofile]
python profiler_solver_compressible_flow.py --kernels [--scale F]"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profiler_diffusion_parts import STUDY_LOOP_PARTS, pop_option  # noqa: E402
from profiler_harness import STUDY_PARTS, main  # noqa: E402

FLOW = 'open_sol.physics.fluid.compressible'
PARTS = STUDY_PARTS + STUDY_LOOP_PARTS + tuple((f'{FLOW}:CompressibleFlow.{method}', f'gas: {label}')
                                               for method, label in (
    ('prepare', 'prepare (allocation)'),
    ('finalize', 'finalize'),
    ('_refresh_gas', '_refresh_gas (gas and face tables)'),
    ('_start_from_initial_state', '_start_from_initial_state'),
    ('step', 'step (rest of a runner step)'),
    ('_rk2', '_rk2 (one finite-volume step: 6 launches)'),
    ('_stable_dt', '_stable_dt (step limit, 1 launch + host read)'),
    ('_publish', '_publish (SI fields, 1 launch)'),
    ('_record_probes', '_record_probes'),
)) + ((f'{FLOW}:GasRenderer.device_field', 'renderer: GasRenderer.device_field'),)
CFL = 0.4
WAVE_RATE = 3.5            # m/s, about the largest sum over the axes of |u_a| + c of the start states (2D)
WARMUP_CELLS = 24
# --kernels: (label, configuration of selftests_compressible.KERNEL_FLOWS, cells)
KERNEL_RUNS = (
    ('2D Euler', '2d_euler', (256, 256)),
    ('2D Euler', '2d_euler', (1024, 1024)),
    ('2D viscous, gravity', '2d_viscous_gravity', (1024, 1024)),
    ('3D Euler', '3d_euler', (112, 112, 112)),
    ('3D viscous, gravity', '3d_viscous_gravity', (112, 112, 112)),
)
KERNEL_REPEATS = 20


def _model(title, cells, n_axes, steps, probe=False, chamber=False):
    """ModelSpec of a 1 m square / cube of `cells` per axis stepped about `steps` finite-volume steps."""
    from open_sol.model.schema import TIME_DEPENDENT_STUDY
    from open_sol.model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                                     PhysicsSpec, SolverDefaultsSpec, StudySpec)
    cell = 1.0 / cells
    geometry, settings, gas = [], {'cfl': CFL}, {'heat_capacity_ratio': 1.4, 'gas_constant': 1.0}
    features = [FeatureSpec('start', 'initial_state', ['all'], {
        'density': '1.0 + 0.2 * sin(2 * pi * x) * cos(2 * pi * y)', 'velocity_x': '0.3 * cos(2 * pi * y)',
        'velocity_y': '0.2 * sin(2 * pi * x)', 'velocity_z': 0.0, 'pressure': '1.0 + 0.3 * cos(2 * pi * (x + y))'})]
    if probe:
        geometry.append(GeometrySpec('probe_point', 'point', {'x': 0.3, 'y': 0.4}))
        features.append(FeatureSpec('probe', 'gas_probe', ['probe_point'], {'component': 'pressure'}))
    materials = []
    if chamber:   # the viscosity keeps the acoustic step the shorter one at 1024 cells
        gas['viscosity'] = 1e-4
        settings['gravity_y'] = -0.5
        geometry.append(GeometrySpec('block', 'rectangle', {'x0': 0.4, 'y0': 0.3, 'x1': 0.6, 'y1': 0.5}))
        materials.append(MaterialSpec('block_wall', properties={'heat_capacity_ratio': 0.0, 'gas_constant': 0.0},
                                      selection=['block']))
        features.append(FeatureSpec('plates', 'isothermal_wall', ['y_lo', 'y_hi'], {
            'temperature': 1.0, 'velocity_x': 0.0, 'velocity_y': 0.0, 'velocity_z': 0.0}))
    else:
        features += [FeatureSpec(f'periodic_{axis}', 'periodic', [f'{axis}_lo', f'{axis}_hi'])
                     for axis in 'xyz'[:n_axes]]
    return ModelSpec(
        title=title,
        domain=DomainSpec(size_x=1.0, size_y=1.0, size_z=1.0 if n_axes == 3 else None),
        solver_defaults=SolverDefaultsSpec(backend='gpu'),
        geometry=geometry,
        materials=[MaterialSpec('gas', properties=gas, selection=['all'])] + materials,
        physics=[PhysicsSpec('gas', 'compressible_flow', settings=settings, features=features)],
        mesh=MeshSpec(mode='uniform', dx=cell),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': steps * CFL * cell / WAVE_RATE}))


def _specs(scale):
    """{run: ModelSpec} of the profiled models, `scale` x the cells per axis."""
    def cells(count):
        return max(8, round(count * scale))
    return {'box_256': _model('Periodic box, probe', cells(256), 2, 200, probe=True),
            'box_1024': _model('Periodic box', cells(1024), 2, 200),
            'chamber_1024': _model('Viscous chamber with a block, gravity', cells(1024), 2, 150, chamber=True),
            'box_3d': _model('Periodic 3D box', cells(160), 3, 60)}


def _warmup_specs():
    """Small runs of the same kernel variants."""
    return {'box': _model('Warm-up box', WARMUP_CELLS, 2, 3, probe=True),
            'chamber': _model('Warm-up chamber', WARMUP_CELLS, 2, 3, chamber=True),
            'box_3d': _model('Warm-up 3D box', WARMUP_CELLS, 3, 3)}


def _use_reference(flow):
    """Run the flow's array formulation (the host twins) on its device arrays from now on."""
    from open_sol.core.backend import to_host

    def on_device(kernel):
        return lambda grid, block, args: kernel.cpu(*args)
    flow._params, flow._face_kind = to_host(flow._params), to_host(flow._face_kind)   # the twins read host scalars
    flow._kernels = type(flow._kernels)(*(on_device(kernel) for kernel in flow._kernels))


def _milliseconds(call, repeats=KERNEL_REPEATS):
    """ms per call between device synchronisations; the first call (compiles, memory pool) is discarded."""
    from open_sol.core.backend import synchronize
    call()
    synchronize('gpu')
    start = time.perf_counter()
    for _ in range(repeats):
        call()
    synchronize('gpu')
    return 1e3 * (time.perf_counter() - start) / repeats


def _measured(name, cells, reference):
    """((state, SI fields) after one step, ms of the three phases) of one KERNEL_FLOWS flow on `cells`."""
    import numpy as np
    from open_sol.core.backend import to_host
    from open_sol.physics.fluid.selftests_compressible import KERNEL_FLOWS, random_flow
    flow = random_flow('gpu', cells, *KERNEL_FLOWS[name][1:])
    if reference:
        _use_reference(flow)
    h = 0.5 * flow.dt_limit()
    flow._rk2(h)
    flow._publish()
    outputs = to_host(flow._state), np.stack([to_host(values) for values in flow.state().values()])
    step = (lambda: flow._rk2(h)), flow._stable_dt, flow._publish
    return outputs, tuple(_milliseconds(call) for call in step)


def compare_kernels(scale):
    """Print the fused kernels' times next to the reference's and the largest difference after one identical step."""
    from open_sol.core.backend import gpu_available
    from open_sol.physics.fluid.selftests_compressible import component_errors
    if not gpu_available():
        raise SystemExit('--kernels compares gpu kernels: no usable GPU')
    phases = ('fv step', 'step limit', 'fields')
    print(f'{"flow":22s} {"cells":>15s}' + ''.join(f' {phase + " ms: ref":>20s} {"kernels":>8s} {"ratio":>6s}'
                                                    for phase in phases) + f' {"largest difference":>19s}')
    for label, name, base_cells in KERNEL_RUNS:
        cells = tuple(max(8, round(count * scale)) for count in base_cells)
        expected, reference_ms = _measured(name, cells, reference=True)
        fused, kernel_ms = _measured(name, cells, reference=False)
        difference = max(component_errors(values, reference) for values, reference in zip(fused, expected))
        print(f'{label:22s} {" x ".join(map(str, cells)):>15s}'
              + ''.join(f' {before:20.3f} {after:8.3f} {before / after if after > 0.0 else math.inf:6.1f}'
                        for before, after in zip(reference_ms, kernel_ms)) + f' {difference:19.2e}', flush=True)


if __name__ == '__main__':
    cells_scale = pop_option('scale', 1.0)
    if '--kernels' in sys.argv:
        compare_kernels(cells_scale)
    else:
        main('compressible_flow' if cells_scale == 1.0 else f'compressible_flow_x{cells_scale:g}', PARTS, __doc__,
             specs=lambda: _specs(cells_scale), warmup_specs=_warmup_specs)
