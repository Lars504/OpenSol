"""Profile the dispersive poles of em_fdtd_3d on the gpu: a metal box in a 3D Yee grid (pec x / y faces, cpml on z, one
z dipole above the box), box volume about 5, 25 and 60 % of the grid, one pole (Drude) or three (Drude + two Lorentz),
with and without absorbed power. Whole models: 'box_5', 'box_25', 'box_60' (Drude), 'box_25_three', 'box_60_three' and
'box_60_three_absorbed' on 80^3 = 5.1e5 cells (layers included), 1500 steps each, and 'small' (32^3, 300 steps); first
estimate below a minute in all. --large: 200^3 = 8e6 cells and 300 steps (estimate: ~30 B per grid cell and up to ~75 B
per box cell with three poles, so below ~1.5 GB of device memory with the build).
The pole launches run inside the engine's step graph, where no timer may synchronise: the parts split the build, the
time loop, the material index, the loss deposit and the output; the share of the poles comes from --kernels. Run from
any folder: python profiler_solver_em_fdtd_3d_poles.py [--large] [--separate] [--warmup] [--runs NAME ...]
--separate: the same models on the reference route (engine3d.FUSED_POLES = False: every pole launches its drive, work
and correction on its own), a profile of its own to compare with.

--kernels: no model run; per box volume, pole count and absorption setting two engines step identical random fields, one
with separate launches per pole, one with the fused launch per region, and an engine without poles gives the pole share.
Prints ms per step of both, the time the poles take, the ratio, and the largest difference of E and of the absorbed
energy relative to their peaks (warm-up steps, which compile and capture the graphs, are discarded; the device is
synchronised around each measurement). By the launch and byte counts (an estimate) the fused launch pays at every box
size: least with one pole on a large box without absorption, most with absorption or on small boxes.
python profiler_solver_em_fdtd_3d_poles.py --kernels [--large] [--steps N]"""
import argparse
import gc
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_em_bor_fdtd_common import COMMON_PARTS, methods, take_flag  # noqa: E402
from profiler_harness import main  # noqa: E402

CELL = 5e-9                        # m
PML_CELLS = 8                      # on z_lo and z_hi
TINY, SMALL, LARGE = 32, 80, 200   # grid cells per axis, layers included
TINY_STEPS, SMALL_STEPS, LARGE_STEPS = 300, 1500, 300
STEP_SECONDS = 0.99 * CELL / (2.998e8 * 3.0 ** 0.5)   # the Courant step of the uniform grid
FRACTIONS = (0.05, 0.25, 0.60)     # box volume over the grid's, layers included
WAVELENGTH = 600e-9                # m
DRUDE = {'omega_p': 1.37e16, 'gamma': 1.0e14, 'eps_inf': 4.0}       # rad/s, 1/s
LORENTZ = ({'delta_eps': 1.0, 'omega_0': 4.0e15, 'gamma': 5.0e14},
           {'delta_eps': 0.5, 'omega_0': 6.0e15, 'gamma': 8.0e14})
# whole models: name -> (box fraction, poles, track_absorption)
MODELS = {'box_5': (0.05, 1, False), 'box_25': (0.25, 1, False), 'box_60': (0.60, 1, False),
          'box_25_three': (0.25, 3, False), 'box_60_three': (0.60, 3, False),
          'box_60_three_absorbed': (0.60, 3, True)}
KERNEL_STEPS = {SMALL: 300, LARGE: 100}   # timed steps of --kernels
WARMUP_STEPS = 8                   # compiles, the eager step and the capture of both work states of the graph


def box_cells(cells, fraction):
    """((start, stop) x, y, z) of the metal box in grid cells: centred in x / y, two cells above the lower layer; its
    height is a cube's edge, at most 0.72 of the grid (room for the dipole)."""
    height = min(round(fraction ** (1.0 / 3.0) * cells), int(0.72 * cells))
    width = min(round((fraction * cells ** 3 / height) ** 0.5), cells - 4)
    start = (cells - width) // 2
    return (start, start + width), (start, start + width), (PML_CELLS + 2, PML_CELLS + 2 + height)


# ---- whole models ----
def _model(name, cells, fraction, n_poles, absorbed, n_steps):
    from open_sol.model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                                     PhysicsSpec, SolverDefaultsSpec, StudySpec)
    size, height = cells * CELL, (cells - 2 * PML_CELLS) * CELL
    corners = {}
    for axis, (start, stop) in zip('xyz', box_cells(cells, fraction)):
        padding = PML_CELLS if axis == 'z' else 0   # model coordinates start behind the layer
        corners[f'{axis}0'], corners[f'{axis}1'] = (start - padding) * CELL, (stop - padding) * CELL
    dispersion = [{'model': 'drude', **DRUDE}, *({'model': 'lorentz', **values} for values in LORENTZ)][:n_poles]
    return ModelSpec(
        title=f'em_fdtd_3d poles profile: {name}',
        domain=DomainSpec(size_x=size, size_y=size, size_z=height),
        geometry=[GeometrySpec('box', 'box', corners),
                  GeometrySpec('dipole_point', 'point', {'x': 0.5 * size, 'y': 0.5 * size, 'z': height - 2.5 * CELL})],
        materials=[MaterialSpec('metal', properties={}, selection=['box'], dispersion=dispersion)],
        physics=[PhysicsSpec('em', 'em_fdtd_3d', settings={
            **{f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}, 'bc_z_lo': 'cpml', 'bc_z_hi': 'cpml',
            'pml_cells': PML_CELLS, 'track_absorption': absorbed}, features=[
                FeatureSpec('dipole', 'dipole_source', ['dipole_point'],
                            {'dipole_axis': 'z', 'waveform': 'gaussian', 'wavelength': WAVELENGTH, 'bandwidth': 0.5,
                             'current_moment': 1e-12})])],
        mesh=MeshSpec(mode='uniform', dx=CELL),
        study=StudySpec(type='time_dependent', settings={'duration': n_steps * STEP_SECONDS}),
        solver_defaults=SolverDefaultsSpec(backend='gpu'))


def _specs(large, separate):
    """{run: ModelSpec}; separate switches the pole route of every engine built from here on in this process."""
    if separate:
        from open_sol.physics.em3d import engine3d
        engine3d.FUSED_POLES = False
    cells, n_steps = (LARGE, LARGE_STEPS) if large else (SMALL, SMALL_STEPS)
    specs = {name: _model(name, cells, *choice, n_steps) for name, choice in MODELS.items()}
    if not large:
        specs['small'] = _model('small', TINY, *MODELS['box_25'], TINY_STEPS)
    return specs


# ---- --kernels: engine level, identical inputs for both routes ----
def _engine(cells, fraction, n_poles, absorbed, fused):
    """(FDTDEngine3D, its box window) of the models' grid without a source, random E of a fixed seed; n_poles 0: the
    same grid and materials without poles."""
    from open_sol.core.backend import cp
    from open_sol.core.domain3d import Domain3D
    from open_sol.physics.em.materials import DrudePole, LorentzPole
    from open_sol.physics.em3d.boundaries3d import BoundaryConfig3D
    from open_sol.physics.em3d.engine3d import FDTDEngine3D
    config = BoundaryConfig3D({'x_lo': 'pec', 'x_hi': 'pec', 'y_lo': 'pec', 'y_hi': 'pec', 'z_lo': 'cpml',
                               'z_hi': 'cpml'}, npml=PML_CELLS)
    domain = Domain3D.uniform(cells * CELL, cells * CELL, (cells - 2 * PML_CELLS) * CELL, CELL, courant=0.99,
                              boundary_config=config)
    domain.use_backend('gpu')
    domain.materials.add_properties({'eps_r': 1.0, 'sigma_e': 0.0, 'mu_r': 1.0})
    window = tuple(slice(start, stop) for start, stop in box_cells(cells, fraction))
    domain.materials.eps_r[window] = DRUDE['eps_inf']
    engine = FDTDEngine3D(domain, config)
    engine.fused_poles = fused
    mask = cp.ones(tuple(part.stop - part.start for part in window), dtype=bool)
    for pole in [DrudePole(**DRUDE), *(LorentzPole(**values) for values in LORENTZ)][:n_poles]:
        engine.add_pole(pole, window, mask)
    engine.enable_q_accum = absorbed
    engine.rebuild_materials()
    random = cp.random.RandomState(20261227)
    for name in ('ex', 'ey', 'ez'):
        getattr(engine.fields, name)[...] = random.standard_normal(engine.shape, dtype=cp.float32)
    return engine, window


def _timed_route(cells, fraction, n_poles, absorbed, fused, n_steps, keep):
    """(ms per step after the warm-up steps, {name: host array}): E and, with absorption, the absorbed energy density of
    the box over all steps (keep False: no arrays)."""
    from open_sol.core.backend import cp, to_host
    engine, window = _engine(cells, fraction, n_poles, absorbed, fused)
    for _ in range(WARMUP_STEPS):
        engine.advance((), ())
    device = cp.cuda.Device()
    device.synchronize()
    start = time.perf_counter()
    for _ in range(n_steps):
        engine.advance((), ())
    device.synchronize()
    milliseconds = (time.perf_counter() - start) / n_steps * 1e3
    if n_poles and bool(engine._poles().fused) != fused:
        raise RuntimeError(f'the engine took {engine._poles()} instead of the fused = {fused} pole route')
    outputs = {}
    if keep:
        outputs['E'] = [to_host(getattr(engine.fields, name)) for name in ('ex', 'ey', 'ez')]
        if absorbed:
            duration = float(engine.q_accum_time)
            outputs['absorbed energy'] = [to_host(engine.take_absorbed_power()[window]) * duration]
    del engine
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()
    return milliseconds, outputs


def _largest_difference(values, references):
    """max |value - reference| over the arrays relative to the references' peak."""
    import numpy as np
    peak = max(float(np.abs(reference).max()) for reference in references)
    return max(float(np.abs(value - reference).max()) for value, reference in zip(values, references)) / peak


def _compare_kernels(cells, n_steps):
    print(f'{cells}^3 = {cells ** 3:.3g} grid cells, {n_steps} steps after {WARMUP_STEPS} untimed ones; pole time = '
          'step - step of the engine without poles')
    print(f"{'box':>5} {'poles':>5} {'absorbed':>8} {'separate':>12} {'fused':>12} {'poles: separate':>16} "
          f"{'fused':>16} {'step ratio':>10}  largest relative difference")
    for fraction in FRACTIONS:
        extents = [stop - start for start, stop in box_cells(cells, fraction)]
        share = extents[0] * extents[1] * extents[2] / cells ** 3
        for absorbed in (False, True):
            bare, _ = _timed_route(cells, fraction, 0, absorbed, True, n_steps, False)
            for n_poles in (1, 3):
                separate, references = _timed_route(cells, fraction, n_poles, absorbed, False, n_steps, True)
                fused, values = _timed_route(cells, fraction, n_poles, absorbed, True, n_steps, True)
                pole_columns = ' '.join(f'{total - bare:7.3f} ({(total - bare) / total:4.0%})'.rjust(16)
                                        for total in (separate, fused))
                differences = ', '.join(f'{name} {_largest_difference(values[name], references[name]):.1e}'
                                        for name in references)
                print(f"{share:5.0%} {n_poles:>5} {'yes' if absorbed else 'no':>8} {separate:9.3f} ms {fused:9.3f} ms "
                      f'{pole_columns} {separate / fused:8.2f} x  {differences}', flush=True)


def _kernels_main(arguments, cells):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=KERNEL_STEPS[cells], help='timed steps per engine')
    options = parser.parse_args(arguments)
    if options.steps < 1:
        parser.error('--steps must be >= 1')
    _compare_kernels(cells, options.steps)


# no part at or below engine3d advance: a synchronising timer per step would hide the overlap of host and device, and
# the launches run inside a graph capture
_EM3D = 'open_sol.physics.em3d'
PARTS = COMMON_PARTS + methods(f'{_EM3D}.physics3d:EMPhysics3D', 'em3d physics', (
    'finalize', 'state', '_refresh_materials', 'take_absorbed_power',
)) + methods(f'{_EM3D}.engine3d:FDTDEngine3D', 'engine', (
    '__init__', 'add_pole', 'rebuild_materials', 'stability_issue', 'deposit_pole_work', 'reset_q_accum',
)) + (
    (f'{_EM3D}.renderer3d:YeeRenderer3D.device_field', 'renderer: YeeRenderer3D.device_field'),
)

if __name__ == '__main__':
    USE_LARGE = take_flag('--large')
    SEPARATE = take_flag('--separate')
    KERNELS = take_flag('--kernels')
    if KERNELS and not profiler_harness.CHECK_ONLY:   # a CHECK_ONLY batch must reach main()
        _kernels_main(sys.argv[1:], LARGE if USE_LARGE else SMALL)
    else:
        main('em_fdtd_3d_poles' + ('_large' if USE_LARGE else '') + ('_separate' if SEPARATE else ''), PARTS, __doc__,
             specs=lambda: _specs(USE_LARGE, SEPARATE),
             warmup_specs=lambda: {'small': _specs(False, SEPARATE)['small']},
             note='steps: duration over the Courant step of 5 nm cells; --separate: one launch per pole and stage')
