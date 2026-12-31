"""Self-test of the threshold switch: a fuse that melts at a moment inside a time step, a relay of an external circuit
that opens at the end of one, and the counted delay of a coupling loop. Two light runs on the CPU."""
import math
from types import SimpleNamespace

from .schema import SelfTestCase
from .selftest_helpers import SubChecks
from .spec import ModelSpec

# fuse: adiabatic copper strip, constant sigma: T rises by J^2 / (sigma rho cp) per second. The rise per step is the
# same whatever its length, so implicit Euler and the interpolated moment are exact up to float32 storage of T
_J0, _SIGMA, _RHO, _CP, _T0, _MELT = 2e9, 5.8e7, 8960.0, 385.0, 293.15, 600.0
_MELTING_TIME = (_MELT - _T0) * _SIGMA * _RHO * _CP / _J0 ** 2
_FUSE_TOLERANCE = 1e-5
# relay: 1 V charges 1 uF through 1 kohm and the switch; once open it discharges through the 9 kohm device
_RELAY_STEP = 1e-4              # s
_DECAY_TIME = 9e3 * 1e-6        # s
_RELAY_TOLERANCE = 1e-3         # BDF2 after a backward-Euler restart, 90 steps per decay time


def _switch(name, **params):
    return {'name': name, 'type': 'threshold_switch', 'params': {'latching': True, **params}}


def _fuse():
    return ModelSpec.from_dict({
        'title': 'Self-test: fuse', 'version': 1, 'domain': {'size_x': 0.01, 'size_y': 0.001},
        'materials': [{'name': 'copper', 'selection': ['all'],
                       'properties': {'k': 400.0, 'rho': _RHO, 'cp': _CP, 'sigma_dc': _SIGMA}}],
        'physics': [
            {'name': 'currents', 'type': 'electric_currents', 'settings': {}, 'features': [
                {'name': 'ground', 'type': 'voltage', 'selection': ['x_lo'], 'params': {'voltage': 0.0}},
                {'name': 'feed', 'type': 'voltage', 'selection': ['x_hi'],
                 'params': {'drive': 'current', 'current': f'{_J0 * 0.001!r}*wire'}},
                _switch('wire', watch='T_max', off_level=_MELT)]},
            {'name': 'heat', 'type': 'heat', 'features': [],
             'settings': {'time_mode': 'transient', 'time_step': 0.13 * _MELTING_TIME, 'T0': _T0}}],
        'couplings': [{'name': 'joule', 'type': 'currents_heat_joule', 'source': 'currents', 'target': 'heat',
                       'params': {}}],
        'mesh': {'mode': 'uniform', 'dx': 0.0005}, 'solver_defaults': {'backend': 'cpu'},
        'study': {'type': 'time_dependent', 'settings': {'duration': 1.3 * _MELTING_TIME}},
        'derived_values': [{'name': 'T_max', 'expression': 'heat_T', 'operation': 'max', 'selection': ['all']}]})


def _relay():
    netlist = ('V1 in 0 DC 1\nS1 in b contact CONTROL(relay)\nR1 b a 1k\nC1 a 0 1u\nX1 a 0 coil\n'
               '.model contact SW(RON=1u ROFF=1g)')
    return ModelSpec.from_dict({
        'title': 'Self-test: relay', 'version': 1, 'domain': {'size_x': 0.01, 'size_y': 0.01},
        'materials': [{'name': 'device', 'selection': ['all'],
                       'properties': {'sigma_dc': 1.0 / 9e3, 'eps_dc': 1.0}}],
        'physics': [{'name': 'currents', 'type': 'electric_currents_transient',
                     'settings': {'time_step': _RELAY_STEP, 'time_scheme': 'bdf2', 'initial': 'rest'}, 'features': [
                         {'name': 'ground', 'type': 'ground', 'selection': ['x_lo'], 'params': {}},
                         {'name': 'coil', 'type': 'terminal', 'selection': ['x_hi'], 'params': {'drive': 'circuit'}},
                         _switch('relay', watch='V_coil', off_level=0.5),
                         {'name': 'voltage', 'type': 'circuit_probe', 'params': {'quantity': 'V(a)'}},
                         {'name': 'circuit', 'type': 'external_circuit', 'params': {'netlist': netlist}}]}],
        'mesh': {'kind': 'triangles', 'mode': 'uniform', 'dx': 0.005}, 'solver_defaults': {'backend': 'cpu'},
        'study': {'type': 'time_dependent', 'settings': {'duration': 3e-3}},
        'derived_values': [{'name': 'V_coil', 'expression': 'currents_V', 'operation': 'max', 'selection': ['all']}]})


def _check_loop(checks):
    """Two physics that both transfer after their steps hear of themselves two steps later; a chain has no loop."""
    from ..coupling.loop_delays import loop_delays
    forth, back = (SimpleNamespace(source_fields=((source, 'x'),), target=target, every=1)
                   for source, target in (('a', 'b'), ('b', 'a')))

    def delays(couplings):
        order = [(True, 'a'), (True, 'b'), *((False, coupling) for coupling in couplings)]
        return [(delay.path, delay.ticks, delay.level) for delay in
                loop_delays({'a': None, 'b': None}, {'a': 1, 'b': 1}, couplings, lambda tick: order)]

    loop = delays([forth, back])
    checks.add('loop_two_steps', loop == [(('a', 'b', 'a'), 2, 'info')], str(loop))
    checks.add('chain_no_loop', delays([forth]) == [], str(delays([forth])))


def _check(results):
    checks = SubChecks()
    fuse = results['fuse'].result('currents', 'wire')
    checks.add('fuse_acts_once', fuse['switching_states'] == [0], fuse['switching_states'])
    checks.add_relative('fuse_melting_time', fuse['first_switching'], _MELTING_TIME, _FUSE_TOLERANCE)
    checks.add('fuse_moment_found', fuse['latest_by'] == 0.0, fuse['latest_by'])
    checks.add_relative('fuse_stays_open', results['fuse'].summary()['derived']['T_max'], _MELT, _FUSE_TOLERANCE)
    relay = results['relay'].result('currents', 'relay')
    checks.add('relay_acts_once', relay['switching_states'] == [0], relay['switching_states'])
    checks.add_relative('relay_late_by_a_step', relay['latest_by'], _RELAY_STEP, 1e-9)
    probe = results['relay'].result('currents', 'voltage')
    opened = min(range(len(probe['t'])), key=lambda index: abs(probe['t'][index] - relay['first_switching']))
    decay = math.exp(-(probe['t'][-1] - relay['first_switching']) / _DECAY_TIME)
    checks.add_relative('relay_decay', probe['values'][-1], probe['values'][opened] * decay, _RELAY_TOLERANCE)
    _check_loop(checks)
    return checks.result()


SWITCH_SELFTEST_CASES = (
    SelfTestCase(
        'threshold_switch_fuse_relay', 'Threshold switch: fuse and circuit relay',
        'An adiabatic copper strip heated by its current (electric_currents, currents_heat_joule, transient heat): the '
        'latching switch cuts the current at 600 K, inside a time step, at the closed-form melting time (T_melt - T0) '
        'sigma rho cp / J^2, and the strip keeps that temperature. A relay S ... CONTROL(relay) of an external circuit '
        '(electric_currents_transient) opens at 0.5 V, at the end of a step, and the capacitor discharges by exp(-t / '
        'R C) from there. The delay of a coupling loop counted from the order of the steps: two steps, none for a '
        'one-way chain. Tolerances: 1e-5 (float32 storage), 1e-3 (BDF2 at 90 steps per decay time).',
        specs=lambda: {'fuse': _fuse(), 'relay': _relay()}, check=_check),
)
