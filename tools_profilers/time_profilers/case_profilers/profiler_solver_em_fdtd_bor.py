"""Profile em_fdtd_bor (body-of-revolution FDTD, m = 1) on the gpu: a dielectric disk under an off-axis ring current,
cpml on every face, as three models: 'plain' (one field probe), 'spectra' (+ two flux lines and a far-field box, 50
wavelengths each) and 'pole' (+ a Drude layer under the disk), ~2.2e4 cells and ~1e4 steps; --large: ~5.1e5 cells and
~5e3 steps instead (its host eigen-solve of the time step and the operator build take most of the start). The parts
split the host build (assembly, time step limit, coefficients, kernel tables) from the stepping (_advance_block: one
launch per block of up to 32 steps), the output and the transfers. Run from any folder:
python profiler_solver_em_fdtd_bor.py [--large] [--warmup] [--runs NAME ...] [--no-cprofile]
python profiler_solver_em_fdtd_bor.py --kernels [--large] [--steps N]
--kernels: no model; one engine per case (plain, spectra: a full-layout DFT at one frequency, pole) steps the same N
steps through the CSR products and the stencil kernels, each launch by launch and as step graphs: seconds, us per step,
ratio to the launch-by-launch CSR products, largest relative difference of its E, H and DFT arrays from theirs."""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_em_bor_fdtd_common import BOR_OPERATOR_PARTS, COMMON_PARTS, methods, take_flag  # noqa: E402
from profiler_harness import main  # noqa: E402

CELL = 20e-9                       # m
PML_CELLS = 15
SMALL, LARGE = (120, 130), (690, 690)   # window cells (r, z): 135 x 160 and 705 x 720 with the layers
SMALL_STEPS, LARGE_STEPS = 10000, 5000
STEP_SECONDS = 0.7 * CELL / (2.998e8 * 2.0 ** 0.5)   # ~ the time step at m = 1 (the run solves for the exact one)
ORDER = 1
WAVELENGTH = 1.0e-6                # m
CURRENT = 1e-3                     # A
DISK_EPS = 4.0
DRUDE = {'omega_p': 1.0e16, 'gamma': 1.0e14, 'eps_inf': 4.0}   # rad/s, 1/s
CASES = ('plain', 'spectra', 'pole')
KERNEL_STEPS = 1600                # timed steps of --kernels (whole 32-step blocks)
WARMUP_BLOCKS = 4                  # untimed 32-step blocks first: compiles, eager run and capture of the graph


def _regions(window):
    """{'disk' | 'metal': (r cells, z cells (start, stop))} in window cells: the disk above the metal layer."""
    n_r, n_z = window
    return {'disk': (n_r // 2, (n_z // 2 - 12, n_z // 2)), 'metal': (n_r // 2, (n_z // 2 - 20, n_z // 2 - 12))}


def _specs(window, n_steps):
    """{case: time_dependent ModelSpec} of one window size."""
    from open_sol.model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                                     PhysicsSpec, SolverDefaultsSpec, StudySpec)
    size_r, size_z = (count * CELL for count in window)
    band = {'wavelength_start': 0.8e-6, 'wavelength_stop': 1.25e-6, 'n_wavelengths': 50}

    def cells(count):   # the centre of a cell
        return (count + 0.5) * CELL

    def rectangle(name):
        width, (start, stop) = _regions(window)[name]
        return GeometrySpec(name, 'rectangle', {'x0': 0.0, 'y0': start * CELL, 'x1': width * CELL, 'y1': stop * CELL})

    def spec(case):
        top, bottom, edge = window[1] - 10, 10, window[0] - 10   # monitor box in cells
        geometry = [rectangle('disk'),
                    GeometrySpec('source_point', 'point', {'x': cells(window[0] // 4), 'y': cells(window[1] // 2 + 8)}),
                    GeometrySpec('probe_point', 'point', {'x': cells(window[0] // 3), 'y': cells(window[1] // 2 + 20)})]
        materials = [MaterialSpec('dielectric', properties={'eps_r': DISK_EPS}, selection=['disk'])]
        features = [FeatureSpec('source', 'point_source', ['source_point'],
                                {'waveform': 'gaussian', 'wavelength': WAVELENGTH, 'bandwidth': 0.5,
                                 'component': 'phi', 'current': CURRENT}),
                    FeatureSpec('probe', 'field_probe', ['probe_point'], {'component': 'ephi'})]
        if case == 'spectra':
            for name, row in (('top', top), ('bottom', bottom)):
                geometry.append(GeometrySpec(f'{name}_line', 'line', {'x0': 0.0, 'y0': cells(row), 'x1': edge * CELL,
                                                                      'y1': cells(row)}))
                features.append(FeatureSpec(name, 'flux_monitor', [f'{name}_line'], dict(band)))
            geometry.append(GeometrySpec('far_box', 'rectangle', {'x0': 0.0, 'y0': bottom * CELL, 'x1': edge * CELL,
                                                                  'y1': top * CELL}))
            features.append(FeatureSpec('far', 'far_field', ['far_box'], {**band, 'n_angles': 180}))
        elif case == 'pole':
            geometry.append(rectangle('metal'))
            materials.append(MaterialSpec('metal', properties={}, selection=['metal'],
                                          dispersion=[{'model': 'drude', **DRUDE}]))
        settings = {'bc_x_hi': 'cpml', 'bc_y_lo': 'cpml', 'bc_y_hi': 'cpml', 'pml_cells': PML_CELLS,
                    'azimuthal_order': ORDER}
        return ModelSpec(
            title=f'em_fdtd_bor profile: {case}',
            domain=DomainSpec(size_x=size_r, size_y=size_z),
            geometry=geometry, materials=materials,
            physics=[PhysicsSpec('em', 'em_fdtd_bor', settings=settings, features=features)],
            mesh=MeshSpec(mode='uniform', dx=CELL),
            study=StudySpec(type='time_dependent', settings={'duration': n_steps * STEP_SECONDS}),
            solver_defaults=SolverDefaultsSpec(backend='gpu'))
    return {case: spec(case) for case in CASES}


# ---- --kernels: engine level, one input per case for every form of the step ----
FORMS = (('csr products', False, False), ('stencil', True, False), ('csr products, graphs', False, True),
         ('stencil, graphs', True, True))   # (label, STENCIL_KERNELS, STEP_GRAPHS): the first is the reference


def _engine_inputs(case, window):
    """(cell widths, BoundaryConfig, BORMaterials, poles) of one case with the layers around the window."""
    import numpy as np
    from open_sol.physics.em.body_of_revolution import BORMaterials
    from open_sol.physics.em.boundaries import BoundaryConfig
    from open_sol.physics.em.materials import DrudePole
    shape = (window[0] + PML_CELLS, window[1] + 2 * PML_CELLS)
    config = BoundaryConfig(x_lo='pmc', x_hi='cpml', y_lo='cpml', y_hi='cpml')
    config.cpml_npml = PML_CELLS

    def cells(name):
        width, (start, stop) = _regions(window)[name]
        return slice(0, width), slice(start + PML_CELLS, stop + PML_CELLS)
    eps = np.ones(shape, dtype=np.complex128)
    eps[cells('disk')] = DISK_EPS
    poles = ()
    if case == 'pole':
        share = np.zeros(shape)
        share[cells('metal')] = 1.0
        eps[cells('metal')] = DRUDE['eps_inf']
        poles = ((DrudePole(**DRUDE), share),)
    materials = BORMaterials(eps=eps, mu=np.ones(shape, dtype=np.complex128), pec=np.zeros(shape, dtype=bool))
    return tuple(np.full(count, CELL) for count in shape), config, materials, poles


def _timed_form(case, window, inputs, form, n_steps, time_step):
    """(seconds of n_steps steps after the warm-up blocks, {name: host array}, dt [s]) of one form of the step."""
    from open_sol.core.backend import cp, to_host
    from open_sol.core.constants import C0
    from open_sol.core.sources import GaussianPulse
    from open_sol.physics.em import fdtd_bor
    widths, config, materials, poles = inputs
    _, stencil, graphs = form
    saved = fdtd_bor.STENCIL_KERNELS, fdtd_bor.STEP_GRAPHS
    fdtd_bor.STENCIL_KERNELS, fdtd_bor.STEP_GRAPHS = stencil, graphs
    try:   # the engine reads both when it is built
        engine = fdtd_bor.BORTimeStepper(widths, config, CELL, materials, ORDER, xp=cp, poles=poles,
                                         time_step=time_step)
    finally:
        fdtd_bor.STENCIL_KERNELS, fdtd_bor.STEP_GRAPHS = saved
    engine.add_current(window[0] // 4, window[1] // 2 + 8 + PML_CELLS, 'phi', CURRENT,
                       GaussianPulse(C0 / WAVELENGTH, 0.5))
    spectra = engine.add_spectra([C0 / WAVELENGTH]) if case == 'spectra' else None
    engine.advance_steps(WARMUP_BLOCKS * fdtd_bor.STEP_BLOCK_STEPS)
    device = cp.cuda.Device()
    device.synchronize()
    start = time.perf_counter()
    engine.advance_steps(n_steps)
    device.synchronize()
    seconds = time.perf_counter() - start
    if graphs and not engine.lockstep_batch.n_block_steps:
        raise RuntimeError(f'{case}: no step ran inside a multi-step graph')
    outputs = {'E': to_host(engine.x), 'H': to_host(engine.h)}
    if spectra is not None:
        outputs.update({'E dft': to_host(spectra.e_spectra), 'H dft': to_host(spectra.a_spectra)})
    return seconds, outputs, engine.dt


def _compare_kernels(window, n_steps):
    """Print per case the time of every form of the step and its difference from the reference form."""
    import numpy as np
    from open_sol.core.backend import cp
    for case in CASES:
        inputs = _engine_inputs(case, window)
        n_cells = inputs[0][0].size * inputs[0][1].size
        print(f'\n{case}: {n_cells:.3g} cells, m = {ORDER}, {n_steps} steps', flush=True)
        reference, time_step = None, None   # the first form solves for the time step, the others take it
        for form in FORMS:
            seconds, outputs, time_step = _timed_form(case, window, inputs, form, n_steps, time_step)
            cp.get_default_memory_pool().free_all_blocks()
            if reference is None:
                reference = seconds, outputs
            differences = {name: float(np.max(np.abs(outputs[name] - expected)) / np.max(np.abs(expected)))
                           for name, expected in reference[1].items()}
            worst = max(differences, key=lambda name: np.nan_to_num(differences[name], nan=np.inf))
            print(f'  {form[0]:<22} {seconds:9.3f} s {seconds / n_steps * 1e6:9.1f} us/step '
                  f'{reference[0] / seconds:7.2f} x faster  largest difference {differences[worst]:.2e} ({worst})',
                  flush=True)


def _kernels_main(arguments, window):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=KERNEL_STEPS, help='timed steps (rounded up to 32-step blocks)')
    options = parser.parse_args(arguments)
    if options.steps < 1:
        parser.error('--steps must be >= 1')
    _compare_kernels(window, -(-options.steps // 32) * 32)


# no part below _advance_block: its launches run inside a graph capture, where a timer may not synchronise
_BOR = 'open_sol.physics.em.fdtd_bor'
PARTS = COMMON_PARTS + methods('open_sol.physics.em.solvers.fdtd_bor:BORFDTDPhysics', 'bor fdtd physics', (
    'finalize', 'advance_ticks', 'step', 'state', '_refresh', '_host_materials', '_host_poles',
)) + methods(f'{_BOR}:BORTimeStepper', 'engine build', (
    '__init__', 'refresh_coefficients', 'add_spectra', 'field_energy',
)) + methods(f'{_BOR}:_LockstepBatch', 'engine', (
    '__init__', 'upload', 'injections_changed', '_advance_block',
)) + methods(_BOR, 'engine build', ('stretched_assembly', 'stable_time_step', '_side_steps')) + (
    ('open_sol.physics.em.fdtd_bor_stencil:coefficient_tables', 'engine build: coefficient_tables (CSR -> 1D tables)'),
    ('open_sol.physics.em.renderer_fdtd_bor:BORFDTDRenderer.device_field', 'renderer: BORFDTDRenderer.device_field'),
) + methods('open_sol.physics.em.solvers.fdtd_bor', 'results', (
    'BORFluxSpectrum.powers', 'BORFarFieldSpectrum.term_samples', 'fdtd_bor_far_field_result',
)) + BOR_OPERATOR_PARTS

if __name__ == '__main__':
    USE_LARGE = take_flag('--large')
    KERNELS = take_flag('--kernels')
    if KERNELS and not profiler_harness.CHECK_ONLY:   # a CHECK_ONLY batch must reach main()
        _kernels_main(sys.argv[1:], LARGE if USE_LARGE else SMALL)
    else:
        main('em_fdtd_bor_large' if USE_LARGE else 'em_fdtd_bor', PARTS, __doc__,
             specs=lambda: _specs(*((LARGE, LARGE_STEPS) if USE_LARGE else (SMALL, SMALL_STEPS))),
             warmup_specs=lambda: {'plain': _specs(SMALL, 200)['plain']},
             note='steps are set by the duration (~0.7 x the 2D Courant step at m = 1); --large: 5e5 cells')
