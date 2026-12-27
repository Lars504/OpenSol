"""Profile drift_diffusion on the gpu: the coupled Newton (assembly, cuDSS factorisation, solve, state update; the
kernels of physics/semiconductor/device_newton.py) of DriftDiffusionCore. Kinds: 'junction' (default) a 2D pn diode (p
well in an n background) ramped to 0.4 V on 300 x 300 cells of 4 nm (90 000 cells, 270 000 unknowns); 'fermi' the same
with Fermi-Dirac statistics on 200 x 200 cells (120 000 unknowns); 'transient' examples/semiconductor/
pn_diode_turn_off_transient on 750 x 18 cells (40 500 unknowns, >= 70 BDF2 steps); 'small' the diode on 40 x 40 cells
(4 800 unknowns: launches and transfers weigh most). --cells N: N x N cells of the diode kinds (600: 1.08e6 unknowns,
several GB of factor). --host: the same run with the host assembly (the comparison of the whole run: phases and wall).

--kernels: no model run, the two assemblies on identical inputs (Boltzmann, Fermi-Dirac with incomplete ionisation,
field-dependent mobility, a transient step) on 40 x 40 and 300 x 300 cells (--cells N: that size only): median seconds
and time ratio of the full assembly (row-equilibrated CSR values and right-hand side), the residual-only one and the state
update, and the largest relative differences of residual, CSR values and new state. Run from any folder:
python profiler_solver_semiconductor.py [--kind junction|fermi|transient|small] [--cells N] [--host] [--no-cprofile]
python profiler_solver_semiconductor.py --kernels [--cells N]"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profiler_harness  # noqa: E402
from profiler_diffusion_parts import COMMON_PARTS, functions, main, methods, pop_option  # noqa: E402

EXAMPLE = profiler_harness.REPOSITORY / 'examples' / 'semiconductor' / 'pn_diode_turn_off_transient.json'
CELL = 4e-9   # m
CELLS = {'junction': 300, 'fermi': 200, 'small': 40}
KINDS = (*CELLS, 'transient')
TRANSIENT_ROWS = 18   # the probe point at Ly / 4 stays on a cell centre
KERNEL_CELLS = (40, 300)
KERNEL_REPEATS = 7   # the first call of each variant (kernel compile, first touch) is dropped

CORE = 'open_sol.physics.semiconductor.drift_diffusion:DriftDiffusionCore'
WORK = ('assemble', 'solve', 'chord_solve', 'update', 'result')
PARTS = COMMON_PARTS + methods(CORE, (
    'solve', '_equilibrium_state', '_poisson_system', '_newton', '_pattern', '_coupled_system', '_linear_solve',
    '_equilibrated_solve', '_factor_solve', 'contact_currents',
), 'core') + methods('open_sol.physics.semiconductor.device_newton:DeviceNewtonWork', WORK, 'device Newton') + methods(
    'open_sol.physics.semiconductor.device_newton:DeviceAssembly', ('refresh', 'load', 'read_status'),
    'device assembly') + methods(
    'open_sol.physics.semiconductor.drift_diffusion:_HostNewtonWork', WORK, 'host Newton') + methods(
    'open_sol.physics.semiconductor.drift_diffusion:DriftDiffusionSystem', ('set_inputs',), 'system') + methods(
    'open_sol.physics.semiconductor.transient:TransientIntegrator', ('advance', '_stage', '_reactions', '_error'),
    'transient') + methods('open_sol.physics.semiconductor.solver:DriftDiffusionPhysics', ('_solve', '_write_outputs'),
                           'physics') + functions('open_sol.physics.semiconductor.device_newton', (
                               'device_newton_refusal',), 'device_newton')


def _diode_spec(cells, fermi):
    """2D diode on cells x cells of CELL: p well (upper left) in an n background, contacts on the left and right edge."""
    from open_sol.model.spec import FeatureSpec, GeometrySpec
    from open_sol.physics.semiconductor import selftests
    size, contact = cells * CELL, 2 * CELL
    well_x, well_y = round(0.4 * cells) * CELL, round(0.5 * cells) * CELL

    def rectangle(name, x0, y0, x1, y1):
        return GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1})

    spec = selftests._strip_model(
        f'Profile: 2D pn diode, {cells} x {cells} cells', (size, size), CELL,
        [rectangle('well', 0.0, well_y, well_x, size), rectangle('anode', 0.0, well_y, contact, size),
         rectangle('cathode', size - contact, 0.0, size, size)],
        [FeatureSpec('background', 'doping', ['all'], {'donors': 5e22}),
         FeatureSpec('p_well', 'doping', ['well'], {'acceptors': 3e23}),
         FeatureSpec('anode', 'ohmic_contact', ['anode'], {'voltage': 0.4}),
         FeatureSpec('cathode', 'ohmic_contact', ['cathode'], {'voltage': 0.0})],
        extra_settings={'statistics': 'fermi_dirac'} if fermi else None)
    if fermi:
        spec.materials[0].properties.update(dos_conduction=2.86e25, dos_valence=3.10e25)
    return spec


def _transient_spec():
    """The turn-off example with TRANSIENT_ROWS cell rows (a 1D problem on more unknowns)."""
    from open_sol import api
    spec = api.load(EXAMPLE)
    next(parameter for parameter in spec.parameters if parameter.name == 'Ly').expression = f'{TRANSIENT_ROWS}*dx_cell'
    return spec


def _kernel_system(cells, models, mobility):
    """cells x cells tensor system of _kernel_cases: n+ | p, a contact column, Auger, SRH, radiative; inputs set."""
    import numpy as np
    from open_sol.physics.semiconductor import selftests_statistics as cases
    from open_sol.physics.semiconductor.drift_diffusion import DriftDiffusionSystem
    from open_sol.solvers.sparse_direct import SparseDirectSolver
    total, widths = cells * cells, np.full(cells, CELL)
    system = DriftDiffusionSystem(widths, widths, label=lambda: 'profiler', linear_solver=SparseDirectSolver(
        back_end='scipy_splu', backend='cpu'))   # never factorised: the assembly only
    system.set_carrier_models(models)
    everywhere, column = np.ones(total, dtype=bool), np.arange(total) // cells
    if mobility:
        system.set_field_mobility(everywhere, 1.07e5, 8.37e4, 1.109, 1.213)
    left = column < cells // 2
    system.add_doping(np.where(left, 3e25, 0.0), np.where(left, 0.0, 2e24))
    system.set_auger(everywhere, 2.8e-43, 9.9e-44)
    system.add_contact('left', column == 0, 0.0)
    values = {'eps_dc_xx': 11.7, 'eps_dc_yy': 11.7, 'mobility_n': 0.135, 'mobility_p': 0.048, 'lifetime_n': 1e-8,
              'lifetime_p': 2e-8, 'radiative_recombination': 1.1e-20, **cases._SILICON}
    system.set_inputs({name: np.full(total, value) for name, value in values.items()}, np.full(total, 1e26), cases._VT)
    return system


def _kernel_cases():
    """(name, carrier models, field-dependent mobility, transient coefficient or None) of --kernels."""
    from open_sol.physics.semiconductor.carrier_models import (BOLTZMANN, FERMI_DIRAC, INTRINSIC_DENSITY,
                                                               CarrierModels)
    plain = CarrierModels(BOLTZMANN, False, INTRINSIC_DENSITY)
    return (('boltzmann', plain, False, None),
            ('fermi_dirac_ionization', CarrierModels(FERMI_DIRAC, True, INTRINSIC_DENSITY), False, None),
            ('field_mobility', plain, True, None), ('transient', plain, False, 1e12))


def _median_seconds(call):
    """Median wall seconds of `call` (device idle before and after each clock read), the first call dropped."""
    from open_sol.core.backend import synchronize
    seconds = []
    for _ in range(KERNEL_REPEATS):
        synchronize('gpu')
        start = time.perf_counter()
        call()
        synchronize('gpu')
        seconds.append(time.perf_counter() - start)
    return statistics.median(seconds[1:])


def compare_kernels(sizes):
    """Print device against host seconds and differences of every _kernel_cases entry on sizes[i]^2 cells."""
    import cupy as cp
    import numpy as np
    from open_sol.core.backend import gpu_available
    from open_sol.physics.semiconductor import selftests_statistics as cases
    from open_sol.physics.semiconductor.device_newton import DeviceNewtonWork
    from open_sol.physics.semiconductor.drift_diffusion import _HostNewtonWork
    if not gpu_available():
        raise SystemExit('--kernels compares device kernels with the host assembly: no CUDA device answers')
    for cells in sizes:
        for name, models, mobility, coefficient in _kernel_cases():
            system = _kernel_system(cells, models, mobility)
            state, generation = cases._test_state(system), system.generation / system.scale
            if coefficient is not None:
                stored, _ = system.carrier_storage(state[:, 1], state[:, 2],
                                                   system._carrier_terms(state[:, 1], state[:, 2]))
                system.time_term = (coefficient, -1.01 * coefficient * stored)
            pattern = system._pattern(system.newton_layout, 3, system.pinned.ravel())
            host = _HostNewtonWork(system, state, state, generation)
            device = DeviceNewtonWork(system, state, state, generation)
            solution = 0.1 * state.ravel()
            on_device = cp.asarray(solution)

            def host_full():
                """What the device assembly returns: system, CSR values, row norms, scaled values and rhs."""
                host.assemble(True)
                data = pattern.csr_values(host._values)
                norm = np.add.reduceat(np.abs(data), pattern.indptr[:-1])
                norm = np.where(norm > 0.0, norm, 1.0)
                data /= norm[pattern.slot_rows]
                return data, -host._residual.ravel() / norm

            timings = (('assembly', host_full, lambda: device.assemble(True)),
                       ('residual', lambda: host.assemble(False), lambda: device.assemble(False)),
                       ('update', lambda: host.update(solution.copy()), lambda: device.update(on_device)))
            print(f'{name}, {cells} x {cells} cells, {pattern.nnz} CSR entries', flush=True)
            for label, host_call, device_call in timings:
                before, after = _median_seconds(host_call), _median_seconds(device_call)
                print(f'  {label:<9} host {1e3 * before:9.3f} ms   device {1e3 * after:9.3f} ms   '
                      f'host / device {before / after:7.1f}', flush=True)
            transfers = _median_seconds(lambda: DeviceNewtonWork(system, state, state, generation).result())
            print(f'  transfers (one Newton call: state and generation up, state down) {1e3 * transfers:.3f} ms')
            errors = cases._device_errors(system, state, generation)
            print('  largest relative differences: '
                  + ', '.join(f'{quantity} {error:.2e}' for quantity, error in errors.items()), flush=True)


def _run():
    kind = pop_option('kind', 'junction', str)
    if kind not in KINDS:
        raise SystemExit(f"--kind must be one of {', '.join(KINDS)}, got {kind!r}")
    cells = pop_option('cells', None, int)
    kernels, host = ('--kernels' in sys.argv), ('--host' in sys.argv)
    for flag in ('--kernels', '--host'):
        if flag in sys.argv:
            sys.argv.remove(flag)
    if kernels and not profiler_harness.CHECK_ONLY:
        compare_kernels(KERNEL_CELLS if cells is None else (cells,))
        return
    if host and not profiler_harness.CHECK_ONLY:   # a process-wide switch: never in the shared check process
        from open_sol.physics.semiconductor.drift_diffusion import DriftDiffusionCore
        DriftDiffusionCore.host_newton = True
    if kind == 'transient':
        if cells is not None:
            raise SystemExit('--cells applies to the diode kinds and --kernels')
        main('semiconductor_transient' + '_host' * host, PARTS, __doc__, specs=lambda: {'turn_off': _transient_spec()})
        return
    size = CELLS[kind] if cells is None else cells
    main(f'semiconductor_{kind}' + '_host' * host, PARTS, __doc__,
         specs=lambda: {kind: _diode_spec(size, kind == 'fermi')}, note=f'{size} x {size} cells')


if __name__ == '__main__':
    _run()
