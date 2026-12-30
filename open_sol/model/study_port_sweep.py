"""The 'port_sweep' StudyType: background physics to a stationary fixed point, then one pulse per port and mode of the
swept physics (em_fdtd_3d, em_fdtd_ez / _hz with an 'sparameters' feature) on one build, so that one study measures
every column of the S matrix. The 2D FDFD types need no such study: their ports are right-hand sides of a
frequency_domain one."""
import math
import time
from typing import Protocol, runtime_checkable

from ..core import run_times
from ..core.iteration_log import IterationStream, record as iteration_record
from ..core.monitors import park_probe_rows
from .schema import PORT_SWEEP_STUDY, STATIONARY_STUDY, Param, StudyType
from .study import (Cancelled, LogEvent, Progress, _background_fixed_point_params, _background_stage, _fraction_share,
                    _next_chunk_ticks, _physics_text, _selected_physics, _solver_roles, _SolverWarnings, run_clock)

STUDY_NAME = PORT_SWEEP_STUDY
_SWEEP_STAGE = 'Port excitations'


@runtime_checkable
class PortSweepSolver(Protocol):
    """port_sweep: begin_port_sweep() -> (port names, source end [s]) on zero fields; per port
    start_port_excitation(index) (zero fields and records, that port's source alone), stepping, port_field_energy()
    (device scalar [J], 2D [J/m]) as the stop measure, finish_port_excitation(index, record) (its column; record = the
    pulse's statistics); end_port_sweep() -> warning texts on the matrix of the ports finished."""
    def begin_port_sweep(self): ...
    def start_port_excitation(self, index): ...
    def port_field_energy(self): ...
    def finish_port_excitation(self, index, record): ...
    def end_port_sweep(self): ...


def _run_port_sweep(session, values, emit, control, service):
    """Background fixed point, then the pulses port after port; the columns finished before a cancel stay."""
    runner = session.runner
    solved, background = _solver_roles(runner.physics, PortSweepSolver, 'port_sweep',
                                       "add an em_fdtd_3d, em_fdtd_ez or em_fdtd_hz physics with an 'sparameters' "
                                       'feature (em_fdfd_ez / _hz give the matrix in a frequency_domain study)',
                                       selected=_selected_physics(session))
    if len(solved) != 1:
        raise ValueError(f"a port_sweep study excites the ports of one physics, but {', '.join(solved)} all have "
                         'ports; keep one (one model per device)')
    stage = _background_stage(
        session, background, solved, values, emit, control, service,
        ('port_sweep', 'a port sweep feeds no field back into other physics (its pulses are probes of the linear '
                       'device)'),
        f"Port sweep study of {solved[0]}: one pulse per port; background physics {', '.join(background) or 'none'}",
        [_SWEEP_STAGE])
    status, records = stage.status, []
    if status == 'completed':
        status, records = _excite_ports(session, solved[0], values, stage.live, stage.stages.stage_emit(_SWEEP_STAGE),
                                        control, service)
        if status == 'completed':
            stage.recorder.record(final=True, label=f"after the pulse of port {records[-1]['port']}")
    stage.live.update(final=True)
    return {'status': status, 'ticks': sum(record['steps'] for record in records), 'tick_unit': 'step',
            't_end': runner.t, 'fixed_point': stage.fixed_point}


def _excite_ports(session, name, values, live, emit, control, service):
    """(status, [record of each finished pulse]) of the pulses of physics `name`, one per port."""
    solver = session.runner.physics[name]
    solver_warnings = _SolverWarnings({name: solver}, emit)
    with run_times.work(name, 'port modes'):
        ports, source_end = solver.begin_port_sweep()   # solves the port modes
    solver_warnings.check()
    dt = session.runner.dt_sync
    if session.runner.strides[name] != 1:
        raise RuntimeError(f"port sweep: physics '{name}' is the only one that steps, but its stride is "
                           f'{session.runner.strides[name]}')
    emit(LogEvent('info', f"{len(ports)} port(s) of {name} ({', '.join(ports)}), one pulse each: steps of {dt:.4g} s "
                          f"until the field energy falls below {values['auto_shutoff']:.3g} of its peak after the "
                          f"source ends ({source_end:.4g} s), at most {values['max_duration']:.4g} s per pulse"))
    records, status = [], 'completed'
    for index, port in enumerate(ports):
        with run_times.work(name, 'prepare the pulse'):
            solver.start_port_excitation(index)
        record = _run_pulse(session, name, solver, port, source_end, values, live, solver_warnings,
                            _fraction_share(emit, index / len(ports), 1.0 / len(ports),
                                            f'Port {port} ({index + 1}/{len(ports)})'), control, service)
        if record['stop_reason'] == 'cancelled':
            status = 'cancelled'
            break
        with run_times.work(name, 'harmonic fields'):
            solver.finish_port_excitation(index, record)
        records.append(record)
    for message in solver.end_port_sweep():
        emit(LogEvent('warning', message))
    solver_warnings.check()
    if status == 'cancelled':
        emit(LogEvent('warning', f'port sweep cancelled after {len(records)} of {len(ports)} excitations: the S matrix '
                                 'keeps those columns only (no Touchstone file)'))
    return status, records


def _run_pulse(session, name, solver, port, source_end, values, live, solver_warnings, emit, control, service):
    """One pulse from zero fields until the window field energy fell below auto_shutoff x its peak after the source
    ended, or max_duration (warning) -> {port, steps, simulated_time, stop_reason 'decayed' | 'max_duration' |
    'cancelled', final_energy_ratio} (the end criterion of the frequency_domain study's harmonic FDTD pulse)."""
    runner = session.runner
    dt = runner.dt_sync
    auto_shutoff, max_duration = values['auto_shutoff'], values['max_duration']
    t_start, tick_start = runner.t, runner.tick
    stream = IterationStream(
        'study/port_sweep', name, 'running one pulse per port until it has left the model',
        'FDTD time stepping with the port waves Fourier transformed on the way',
        'field energy in the window / its peak (each pulse stops below the dashed level once its source ended)',
        tolerance=auto_shutoff, x_kind='time', solve_label='port')
    peak_energy, energy_ratio, chunk_ticks, stop = 0.0, 0.0, 1, None
    wall_start = run_clock()
    try:
        while stop is None:
            control.checkpoint(service)
            chunk_start = time.perf_counter()
            n_ticks = max(1, min(chunk_ticks, math.ceil((t_start + max_duration - runner.t) / dt)))
            runner.advance_uncoupled((solver,), n_ticks, dt)
            with run_times.work(name, 'energy check'):
                energy = float(solver.port_field_energy())   # the one host sync per chunk
            park_probe_rows()
            if not math.isfinite(energy):
                raise RuntimeError(f"port sweep: the field energy of port '{port}' became non-finite after "
                                   f'{runner.t - t_start:.4g} s (unstable time step or material data)')
            chunk_ticks = _next_chunk_ticks(chunk_ticks, n_ticks, time.perf_counter() - chunk_start)
            peak_energy = max(peak_energy, energy)
            energy_ratio = energy / peak_energy if peak_energy > 0.0 else 0.0
            elapsed = runner.t - t_start
            iteration_record(stream, elapsed, energy_ratio)
            if elapsed >= source_end and energy_ratio <= auto_shutoff:
                stop = 'decayed'
            elif elapsed >= max_duration * (1.0 - 1e-9):
                stop = 'max_duration'
            time.sleep(0)   # hand the GIL to the GUI thread
            wall, ticks = run_clock() - wall_start, runner.tick - tick_start
            emit(Progress(min(elapsed / max_duration, 1.0), runner.t, t_start + max_duration, runner.tick, wall,
                          ticks / wall if wall > 0.0 else 0.0,
                          f'pulse of {_physics_text(session, name)}, t = {elapsed * 1e15:.1f} fs, field energy '
                          f'{energy_ratio:.1e} of its peak'))
            live.update()
            solver_warnings.check()
    except Cancelled:
        stop = 'cancelled'
    record = {'port': port, 'steps': runner.tick - tick_start, 'simulated_time': runner.t - t_start,
              'stop_reason': stop, 'final_energy_ratio': energy_ratio}
    text = (f"Port {port}: {record['steps']} steps, {record['simulated_time']:.4g} s, field energy "
            f'{energy_ratio:.2e} of its peak')
    if stop == 'max_duration':
        emit(LogEvent('warning', f'{text}; max_duration {max_duration:.4g} s ended the pulse before the energy fell '
                                 f'below auto_shutoff {auto_shutoff:.3g}, so this column misses the rest of the '
                                 'ring-down (raise max_duration)'))
    elif stop == 'decayed':
        emit(LogEvent('info', text))
    return record


def _time_counts(values):
    """Run-time estimate counts (StudyType.time_counts): the pulse limit per port, the background iteration limit."""
    return {'max_duration': float(values['max_duration']), 'fixed_point_limit': int(values['max_iterations'])}


_PORT_SWEEP_PARAMS = (
    Param('auto_shutoff', 'float', 1e-4, label='Pulse shutoff level', unit='1', min=0.0, min_exclusive=True, max=1.0,
          tip='Each pulse stops once the field energy has fallen to this fraction of its peak after the source '
              'ended.\n\nSmaller is more accurate and takes longer; 1e-4 is typical, 1e-6 for precise comparisons.',
          help='A pulse ends once its source has ended and the EM energy over the window (checked ~10 times per wall '
               'second) is at most auto_shutoff times its running peak, or at max_duration. The truncated ring-down '
               'errs the S matrix by roughly sqrt(auto_shutoff) times the ring-down share (more for slowly decaying '
               'resonances).'),
    Param('max_duration', 'float', 2e-12, label='Maximum pulse duration', unit='s', min=0.0, min_exclusive=True,
          tip='The longest simulated time of one pulse; a warning is logged when it, not the shutoff level, ends a '
              'pulse.',
          help='Upper bound of the simulated time of EACH excitation; ending before auto_shutoff logs a warning '
               '(high-Q resonances: raise it). Typical 1e-12 to 1e-11 s.'),
    *_background_fixed_point_params('the ports are excited'),
)
_DESCRIPTION = (
    "Complete S matrix in one study: every port of the physics' one 'sparameters' feature (em_fdtd_3d; em_fdtd_ez / "
    '_hz with no source_port) is excited in turn by its own mode pulse on one build (materials and port modes are set '
    'up once; only the fields and records start over), each until the field energy has decayed (auto_shutoff, '
    'max_duration as in the harmonic FDTD pulse of '
    'frequency_domain), so the run time grows with the number of ports and modes. Background physics (heat, potential, '
    'mechanics) iterate to a stationary fixed point first and set the materials once; couplings or material properties '
    'reading the swept physics: error. Result: the sparameters feature (matrix, checks, Touchstone .s<n>p file). Other '
    'monitors and the one final snapshot hold the LAST excitation. A cancelled run keeps the finished columns. ticks = '
    'time steps over all pulses. em_fdfd_ez / _hz: use frequency_domain, which solves every port on one factorisation '
    'per wavelength.')


def register(registry):
    """Register the 'port_sweep' StudyType (background study 'stationary')."""
    registry.register_study(StudyType(
        STUDY_NAME, 'Port sweep',
        summary='Excites every port and mode of a light simulation in time one after the other and gives the complete '
                'S-parameter matrix. Heat or current physics are first solved to a steady state.',
        description=_DESCRIPTION,
        params=_PORT_SWEEP_PARAMS, background_study=STATIONARY_STUDY, run=_run_port_sweep,
        supports_solved_physics=True, time_counts=_time_counts, solver_protocols=(PortSweepSolver,)))
