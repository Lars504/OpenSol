"""Gpu self-tests of the body-of-revolution FDTD: multi-step graphs against per-step stepping (bit for bit), the stencil
kernels against the CSR products, and the em_fdtd_bor model cases of selftests_fdtd_bor_media / _orders on the gpu
backend; physics imports inside the checks only."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import SelfTestCase
from .selftests_fdtd_bor_media import FDTD_BOR_MEDIA_SELFTEST_CASES
from .selftests_fdtd_bor_orders import FDTD_BOR_ORDER_SELFTEST_CASES

# ---- small engines covering every per-step launch: (faces, orders, extras) on 30 x 40 cells of 25 nm (r x z), gaussian
# pulses at 1 um. 'open': cpml everywhere, loss on E and H, a PEC ring; 'poles': m = 1 (axis slaving), a Drude and a
# Lorentz pole, PEC on the axis, an H and an E field injection, cpml on r_hi and z_hi; 'walls': no cpml, graded widths,
# eps and mu varying from cell to cell; 'sum': the order sum 0, 1, 3 (both source families) in one lockstep batch
_CELL = 25e-9
_CELLS = (30, 40)
_PML = 8
_CURRENT = 1e-3               # A
_WAVELENGTH = 1.0e-6
_INJECTED = 1e14 * (1.0 + 0.5j)   # field-injection phasor: H ~ the 1e4 A/m the currents drive (gain dt / mu0 ~ 4e-11)
_FACES = {'open': ('cpml', 'cpml', 'cpml'), 'poles': ('cpml', 'pec', 'cpml'), 'walls': ('pec', 'pmc', 'pec'),
          'sum': ('cpml', 'cpml', 'cpml')}   # x_hi, y_lo, y_hi
_ORDERS = {'open': (0,), 'poles': (1,), 'walls': (2,), 'sum': (0, 1, 3)}
_PROBES = (('ez', (4, 21)), ('ephi', (9, 16)), ('hphi', (6, 18)))
_GRAPH_STEPS = (200, 45)      # steps before / after the coefficient refresh and the restored state
_STENCIL_STEPS, _SNAPSHOT_STEPS = 400, 50
_STENCIL_TOLERANCE = 1e-4
_PEC_BLOCKS = {'open': (slice(15, 18), slice(24, 28)), 'poles': (slice(0, 3), slice(30, 33))}

_MODEL_CASES = tuple(case for case in FDTD_BOR_MEDIA_SELFTEST_CASES + FDTD_BOR_ORDER_SELFTEST_CASES
                     if case.name in ('em_fdtd_bor_dispersive_model', 'em_fdtd_bor_pipe_ports',
                                      'em_fdtd_bor_offaxis_dipole_model'))
_SEPARATOR = '__'


def _materials(name):
    """(cell widths, BORMaterials, sigma_e, sigma_m, poles) of one small engine."""
    from .body_of_revolution import BORMaterials
    from .materials import DrudePole, LorentzPole
    widths = tuple(np.full(count, _CELL) for count in _CELLS)
    eps, mu = np.ones(_CELLS), np.ones(_CELLS)
    eps[12:20, 5:30] = 4.0
    pec = np.zeros(_CELLS, dtype=bool)
    if name in _PEC_BLOCKS:
        pec[_PEC_BLOCKS[name]] = True
    sigma_e = sigma_m = None
    poles = ()
    if name == 'open':
        sigma_e, sigma_m = np.zeros(_CELLS), np.zeros(_CELLS)
        sigma_e[5:12, 5:15] = 2e4      # S/m
        sigma_m[2:9, 25:35] = 1e8      # Ohm/m
    elif name == 'poles':
        shares = np.zeros((2,) + _CELLS)
        shares[0, 5:12, 8:20], shares[1, 0:14, 15:26] = 1.0, 1.0
        poles = ((DrudePole(omega_p=2.0e15, gamma=1.0e14, eps_inf=4.0), shares[0]),
                 (LorentzPole(delta_eps=1.5, omega_0=2.5e15, gamma=2.0e14), shares[1]))
        eps[5:12, 8:20] = 4.0
        eps[0:14, 15:26] = np.maximum(eps[0:14, 15:26], 2.25)
    elif name == 'walls':
        r_index, z_index = np.indices(_CELLS)
        eps = 1.0 + (3 * r_index + 5 * z_index) % 7
        mu = 1.0 + 0.25 * ((2 * r_index + z_index) % 5)
        widths = tuple(values * (1.0 + 0.5 * np.arange(values.size) / values.size) for values in widths)
    return widths, BORMaterials(eps=eps.astype(np.complex128), mu=mu.astype(np.complex128), pec=pec), sigma_e, \
        sigma_m, poles


def _engine(name, xp):
    """(engine with its sources and field injections, refresh() rewriting its coefficients with a lossier material)."""
    from ...core.sources import GaussianPulse
    from .boundaries import BoundaryConfig
    from .fdtd_bor import BOROrderSum, BORTimeStepper, point_index
    x_hi, y_lo, y_hi = _FACES[name]
    config = BoundaryConfig(x_lo='pmc', x_hi=x_hi, y_lo=y_lo, y_hi=y_hi)
    config.cpml_npml = _PML
    widths, materials, sigma_e, sigma_m, poles = _materials(name)
    options = dict(sigma_e=sigma_e, sigma_m=sigma_m, xp=xp, poles=poles)
    orders = _ORDERS[name]
    if len(orders) > 1:
        engine = BOROrderSum(widths, config, _CELL, materials, orders, ('z', 'phi'), **options)
    else:
        engine = BORTimeStepper(widths, config, _CELL, materials, orders[0], **options)
    pulse = GaussianPulse(C0 / _WAVELENGTH, 0.5)
    engine.add_current(4, 20, 'z', _CURRENT, pulse)
    engine.add_current(9, 17, 'phi', _CURRENT, GaussianPulse(1.1 * C0 / _WAVELENGTH, 0.4))
    if name == 'poles':
        engine.add_current(0, 12, 'r', _CURRENT, pulse)   # the |m| = 1 transfer to u of cell 0
        _, h_index = point_index(engine.shape, {'hphi': (slice(3, 7), 22)})
        e_index, _ = point_index(engine.shape, {'er': (slice(3, 7), 22)})
        engine.add_field_injection('h', h_index, np.full(h_index.size, _INJECTED), pulse)
        engine.add_field_injection('e', e_index, np.full(e_index.size, _INJECTED), pulse)

    def refresh():
        lossy = np.zeros(_CELLS)
        lossy[2:10, 10:20] = 1e4
        engine.refresh_coefficients(materials, lossy, sigma_m)
    return engine, refresh


def _graph_run(name, blocks):
    """({output: host array}, graph counters) of one small engine on cupy: per step without graphs and with
    engine.probe_value samples, or (blocks) through advance_steps with the probe rows; a coefficient refresh and a
    restored state in between."""
    from ...core.backend import cp, to_host
    from ...core.monitors import FieldProbe
    from . import fdtd_bor
    saved = fdtd_bor.STEP_GRAPHS
    fdtd_bor.STEP_GRAPHS = blocks
    try:
        engine, refresh = _engine(name, cp)
    finally:
        fdtd_bor.STEP_GRAPHS = saved
    batch = engine.lockstep_batch
    probes = [FieldProbe(*cell, component) for component, cell in _PROBES]
    rows = None
    if blocks:
        rows = fdtd_bor.BORProbeRows(engine)
        for probe in probes:
            rows.add(probe)
    engine.add_spectra(C0 / _WAVELENGTH * np.array([0.9, 1.1]))

    def advance(n_steps):
        if blocks:
            engine.advance_steps(n_steps, rows)
            return
        for _ in range(n_steps):
            engine.step()
            for probe in probes:
                probe.record_value(engine.probe_value(probe.field_component, (probe.ix, probe.iy)), engine.time)
    before, after = _GRAPH_STEPS
    advance(before)
    state = batch.solution_state()
    advance(after)
    refresh()
    batch.restore_solution(state)
    advance(after)
    outputs = {'x': to_host(batch.x), 'h': to_host(batch.h), 'n_step': np.array(engine.n_step)}
    for number, group in enumerate(batch._spectra):
        outputs.update({f'spectra {number} {side}': to_host(stack)
                        for side, (stack, *_) in zip(('x', 'h'), group._sides)})
    for (component, _), probe in zip(_PROBES, probes):
        outputs[f'probe {component} t'], outputs[f'probe {component}'] = probe.get_data()
    return outputs, {'block_steps': batch.n_block_steps, 'graphs': batch.n_step_graphs}


def _check_step_blocks(_results_by_name):
    """Per small engine: per-step launches vs multi-step graphs, every output bit-equal and graphs used."""
    different, unused, details = [], 0, {}
    for name in _FACES:
        per_step, _ = _graph_run(name, False)
        blocked, counters = _graph_run(name, True)
        found = [key for key, values in per_step.items() if not np.array_equal(values, blocked[key])]
        if not (np.all(np.isfinite(per_step['x'])) and np.any(per_step['x'])):
            found.append('x is zero or not finite')
        different += [f'{name}: {key}' for key in found]
        unused += int(not (counters['block_steps'] and counters['graphs']))
        details[name] = {'different': found, **counters}
    error = float(len(different) + unused)
    return {'measured': error, 'expected': 0.0, 'error': error, 'tolerance': 0.5, 'details': details}


def _stencil_run(name, xp, stencil):
    """({'x' | 'h': host (snapshots, members, points)} of one small engine every _SNAPSHOT_STEPS steps, name of its half
    step class), stepped launch by launch: the stencil kernels or the CSR products (cupy), the CSR products (numpy); a
    coefficient refresh half way."""
    from ...core.backend import to_host
    from . import fdtd_bor
    saved = fdtd_bor.STENCIL_KERNELS, fdtd_bor.STEP_GRAPHS
    fdtd_bor.STENCIL_KERNELS, fdtd_bor.STEP_GRAPHS = stencil, False
    try:
        engine, refresh = _engine(name, xp)
    finally:
        fdtd_bor.STENCIL_KERNELS, fdtd_bor.STEP_GRAPHS = saved
    batch = engine.lockstep_batch
    snapshots = {'x': [], 'h': []}
    for number in range(1, _STENCIL_STEPS + 1):
        batch.step()
        if number % _SNAPSHOT_STEPS == 0:
            snapshots['x'].append(np.array(to_host(batch.x)))   # copies: the numpy arrays go on changing
            snapshots['h'].append(np.array(to_host(batch.h)))
        if number == _STENCIL_STEPS // 2:
            refresh()
    return {field: np.stack(states) for field, states in snapshots.items()}, type(batch._h_side).__name__


def _check_stencil(_results_by_name):
    """Per small engine: x and h of the stencil kernels vs the CSR products on the gpu and on the cpu; error = the
    largest difference of any snapshot over the member's largest field of the run (NaN fails)."""
    from ...core.backend import cp
    errors, details = [], {}
    for name in _FACES:
        stencil, kind = _stencil_run(name, cp, True)
        if kind != 'StencilSide':
            raise RuntimeError(f'em_fdtd_bor_stencil: the engine {name!r} stepped through {kind}')
        for label, xp in (('gpu csr', cp), ('cpu csr', np)):
            reference, _ = _stencil_run(name, xp, False)
            for field, expected in reference.items():
                scale = np.max(np.abs(expected), axis=(0, 2))   # per member
                if not np.all(scale > 0.0):
                    raise RuntimeError(f'em_fdtd_bor_stencil: a member of {name!r} carries no field')
                deviation = float(np.max(np.max(np.abs(stencil[field] - expected), axis=(0, 2)) / scale))
                details[f'{name} {field} vs {label}'] = deviation
                errors.append(deviation)
    error = float(np.max(errors))   # np.max keeps a NaN
    return {'measured': error, 'expected': 0.0, 'error': error, 'tolerance': _STENCIL_TOLERANCE, 'details': details}


def _model_specs():
    """The specs of _MODEL_CASES on the gpu backend."""
    runs = {}
    for case in _MODEL_CASES:
        for run, spec in case.specs().items():
            spec.solver_defaults.backend = 'gpu'
            runs[f'{case.name}{_SEPARATOR}{run}'] = spec
    return runs


def _check_models(results_by_name):
    """Each wrapped case's own check on its gpu run; error = the worst error / tolerance."""
    errors, details = {}, {}
    for case in _MODEL_CASES:
        runs = {name.split(_SEPARATOR, 1)[1]: results for name, results in results_by_name.items()
                if name.startswith(case.name + _SEPARATOR)}
        outcome = case.check(runs)
        errors[case.name] = float(outcome['error']) / float(outcome['tolerance'])
        details[case.name] = outcome['details']
    finite = all(math.isfinite(value) for value in errors.values())   # max() alone would drop a NaN
    error = max(errors.values()) if finite else math.nan
    return {'measured': error, 'expected': 0.0, 'error': error, 'tolerance': 1.0,
            'details': {'normalised_errors': errors, 'cases': details}}


FDTD_BOR_GPU_SELFTEST_CASES = (
    SelfTestCase(
        name='em_fdtd_bor_step_blocks',
        label='EM body-of-revolution FDTD: multi-step graphs vs per-step launches',
        description=(
            f'Four {_CELLS[0]} x {_CELLS[1]}-cell engines on the gpu (cpml faces with E and H loss and a PEC ring at m '
            '= 0; Drude and Lorentz poles, PEC on the axis, the axis slaving and field injections at m = 1; pec / pmc '
            'walls on a graded grid at m = 2; the order sum 0, 1, 3) with two waveforms, full-layout DFT spectra and '
            'three probes, stepped once launch by launch (no step graphs, engine.probe_value samples) and once by '
            f'advance_steps with the probe rows, {_GRAPH_STEPS[0]} + 2 x {_GRAPH_STEPS[1]} steps with a coefficient '
            'refresh and a restored state in between. Fields, spectra, probe times and values and the step count must '
            'be bit-equal (the same launches in the same order), and the second run must have used multi-step graphs. '
            'error = differing outputs + engines without graphs, tolerance 0.5.'),
        specs=lambda: {}, check=_check_step_blocks, backends=('gpu',), max_wall_time=300.0),
    SelfTestCase(
        name='em_fdtd_bor_stencil',
        label='EM body-of-revolution FDTD: stencil kernels vs CSR products',
        description=(
            f'The four engines of em_fdtd_bor_step_blocks, {_STENCIL_STEPS} steps with a coefficient refresh: the '
            'fused half-step kernels (fdtd_bor_stencil: 1D coefficient tables read off the CSR curl, z CPML, the '
            'cylindrical r_hi layer with its radius integrals, loss) against the CSR products of the same operator on '
            'the gpu and on the cpu. Both are the same float32 scheme with the sums in another order, so they differ '
            f'by accumulated rounding (~1e-7 per step, a random walk to ~1e-5): tolerance {_STENCIL_TOLERANCE:g} of '
            'the largest E or H value of each member over the run (compared every '
            f'{_SNAPSHOT_STEPS} steps), where a dropped or misplaced term gives far more.'),
        specs=lambda: {}, check=_check_stencil, backends=('gpu',), max_wall_time=300.0),
    SelfTestCase(
        name='em_fdtd_bor_gpu_models',
        label='EM body-of-revolution FDTD: model cases on the GPU',
        description=(
            f"The model cases {', '.join(case.name for case in _MODEL_CASES)} on solver_defaults.backend gpu, each "
            'graded by its own check: the dispersive cavity trace vs the numpy stepper of the same cells (a gpu / cpu '
            'comparison to 1e-5 of the trace maximum), the pipe TE11 ports and the off-axis dipole pair vs their '
            'closed forms. Pins the gpu model path: the runner hand-off (advance_ticks: runs of steps as one graph), '
            'the probe rows, the tabled source and port waveforms, the lockstep order sum. error = the worst check '
            'error / its tolerance, tolerance 1.'),
        specs=_model_specs, check=_check_models, backends=('gpu',), heavy=True, max_wall_time=1800.0),
)
