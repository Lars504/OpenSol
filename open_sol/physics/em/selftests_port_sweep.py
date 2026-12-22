"""Self-tests of the 2D port sweeps (sparameters feature without a source_port): em_fdfd_ez / _hz in a frequency_domain
or stationary study, em_fdtd_ez / _hz in the port_sweep study. Straight slab and dielectric interface against their
discrete / Fresnel matrices, a multi-mode junction for symmetry and power."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import FREQUENCY_DOMAIN_STUDY, PORT_SWEEP_STUDY, STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import (PERIODIC_Y, SubChecks, cpu_defaults, glass_half_space, horizontal_line,
                                       vertical_line)
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           StudySpec)

_PHYSICS_NAME = 'em'
_SMATRIX = 'smatrix'
_WAVELENGTH = 1.0e-6                  # m
_PULSE = {'wavelength': _WAVELENGTH, 'bandwidth': 0.3}
_PULSE_STUDY = {'auto_shutoff': 1e-6, 'max_duration': 4e-13}
_CORE_EPS = 6.0                       # core in vacuum
_CELL = 40e-9                         # m, ~10 cells per wavelength in the core

# ---- straight slab: 60 x 40 cells, core rows 17 ... 22, ports at the centres of columns 8 and 48 ----
# the port modes are eigenmodes of the discrete slab, so |S21| = 1 and the phase -beta_d d hold on a coarse mesh too
_SLAB_SIZE = (60 * _CELL, 40 * _CELL)
_SLAB_CORE = (17 * _CELL, 23 * _CELL)
_SLAB_COLUMNS = (8, 48)
_BAND = {'wavelength_start': 0.97e-6, 'wavelength_stop': 1.03e-6, 'n_wavelengths': 3}
# estimated, not calibrated: CPML reflection ~1e-3 in amplitude, ring-down left at auto_shutoff 1e-6 ~1e-3
_TRANSMISSION_TOLERANCE = 0.01        # ||S21| - 1|
_PHASE_TOLERANCE = 0.02               # rad of -beta_d d (~20 rad)
_REFLECTION_BOUND = 0.02              # |S11|, |S22|
_RECIPROCITY_TOLERANCE = 5e-3         # |S_ij - S_ji|

# ---- vacuum / glass interface at normal incidence: y-periodic strip, 100 x 5 cells ----
_FRESNEL_CELL = 20e-9                 # m
_FRESNEL_SIZE = (100 * _FRESNEL_CELL, 5 * _FRESNEL_CELL)
_FRESNEL_INTERFACE = 50 * _FRESNEL_CELL
_FRESNEL_COLUMNS = (20, 80)
_GLASS_EPS = 4.0
_FRESNEL_TOLERANCE = 0.02             # |S - Fresnel|: second order in k dx = 0.25 (glass), estimated

# ---- junction: 48 x 48 cells; a narrow guide from the left, a wide two-mode guide to the right, a branch upward ----
_JUNCTION_SIZE = (48 * _CELL, 48 * _CELL)
_JUNCTION_CORES = {'left': (0, 18, 24, 24), 'right': (24, 18, 48, 30), 'branch': (21, 24, 27, 48)}   # x0, y0, x1, y1
_JUNCTION_PORTS = 'left:negative, right_1:positive, right_2:positive, top:positive'
_LEAST_TRANSFER = 0.3                 # some |S_ij|, i != j, above this: the checks see a signal
# FDTD against FDFD: the time step shifts the FDTD frequency scale by (omega dt)^2 / 24 ~ 0.13 %, ~0.04 rad of phase
_METHOD_TOLERANCE = 0.1


# ---- specs ----
def _physics(physics_type, monitors, ports, spectral, settings=None):
    """The physics with one mode_monitor per (name, line, mode number) and the sparameters feature over `ports`; the
    FDTD monitors take `spectral`, the FDTD feature the pulse."""
    pulsed = physics_type.startswith('em_fdtd')
    features = [FeatureSpec(name, 'mode_monitor', [line], {'mode_number': number, **(spectral if pulsed else {})})
                for name, line, number in monitors]
    features.append(FeatureSpec(_SMATRIX, 'sparameters', [], {'ports': ports, **(_PULSE if pulsed else {})}))
    return PhysicsSpec(_PHYSICS_NAME, physics_type, settings=dict(settings or {}), features=features)


def slab_port_sweep_spec(physics_type):
    """Straight slab along x, ports 'input' and 'output', the wavelengths of _BAND."""
    size_x, size_y = _SLAB_SIZE
    lines = [vertical_line(f'{name}_line', (column + 0.5) * _CELL, 0.0, size_y)
             for name, column in zip(('input', 'output'), _SLAB_COLUMNS)]
    study = (StudySpec(type=PORT_SWEEP_STUDY, settings=dict(_PULSE_STUDY)) if physics_type.startswith('em_fdtd') else
             StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings=dict(_BAND)))
    return ModelSpec(
        title=f'Self-test: S matrix of a straight slab ({physics_type})',
        domain=DomainSpec(size_x=size_x, size_y=size_y),
        geometry=[GeometrySpec('core', 'rectangle', {'x0': 0.0, 'y0': _SLAB_CORE[0], 'x1': size_x,
                                                     'y1': _SLAB_CORE[1]}), *lines],
        materials=[MaterialSpec('core_material', properties={'eps_r': _CORE_EPS}, selection=['core'])],
        physics=[_physics(physics_type, [('input', 'input_line', 1), ('output', 'output_line', 1)],
                          'input:negative, output:positive', _BAND)],
        mesh=MeshSpec(mode='uniform', dx=_CELL), study=study, solver_defaults=cpu_defaults())


def _fresnel_spec(physics_type):
    """Vacuum | glass strip, ports 'vacuum' and 'glass' over the whole period (mode 1 = the uniform plane wave)."""
    size_x, size_y = _FRESNEL_SIZE
    half_space, glass = glass_half_space(_FRESNEL_INTERFACE, size_x, size_y, _GLASS_EPS)
    lines = [vertical_line(f'{name}_line', (column + 0.5) * _FRESNEL_CELL, 0.0, size_y)
             for name, column in zip(('vacuum', 'glass'), _FRESNEL_COLUMNS)]
    return ModelSpec(
        title=f'Self-test: S matrix of an interface ({physics_type})',
        domain=DomainSpec(size_x=size_x, size_y=size_y), geometry=[half_space, *lines], materials=[glass],
        physics=[_physics(physics_type, [('vacuum', 'vacuum_line', 1), ('glass', 'glass_line', 1)],
                          'vacuum:negative, glass:positive', {}, {**PERIODIC_Y, 'wavelength': _WAVELENGTH})],
        mesh=MeshSpec(mode='uniform', dx=_FRESNEL_CELL), study=StudySpec(type=STATIONARY_STUDY),
        solver_defaults=cpu_defaults())


def _junction_spec(physics_type):
    """Three guides, four ports (_JUNCTION_PORTS; the wide guide's two modes share one line) at _WAVELENGTH."""
    size_x, size_y = _JUNCTION_SIZE
    cores = [GeometrySpec(name, 'rectangle', {key: cells * _CELL for key, cells in zip(('x0', 'y0', 'x1', 'y1'), box)})
             for name, box in _JUNCTION_CORES.items()]
    lines = [vertical_line('left_line', 5.5 * _CELL, 0.0, size_y),
             vertical_line('right_line', 42.5 * _CELL, 0.0, size_y),
             horizontal_line('top_line', 42.5 * _CELL, 0.0, size_x)]
    monitors = [('left', 'left_line', 1), ('right_1', 'right_line', 1), ('right_2', 'right_line', 2),
                ('top', 'top_line', 1)]
    pulsed = physics_type.startswith('em_fdtd')
    study = (StudySpec(type=PORT_SWEEP_STUDY, settings=dict(_PULSE_STUDY)) if pulsed else
             StudySpec(type=STATIONARY_STUDY))
    return ModelSpec(
        title=f'Self-test: S matrix of a multi-mode junction ({physics_type})',
        domain=DomainSpec(size_x=size_x, size_y=size_y), geometry=[*cores, *lines],
        materials=[MaterialSpec('core_material', properties={'eps_r': _CORE_EPS}, selection=list(_JUNCTION_CORES))],
        physics=[_physics(physics_type, monitors, _JUNCTION_PORTS, {**_BAND, 'n_wavelengths': 1},
                          None if pulsed else {'wavelength': _WAVELENGTH})],
        mesh=MeshSpec(mode='uniform', dx=_CELL), study=study, solver_defaults=cpu_defaults())


# ---- checks ----
def _betas(results, monitor, frequency):
    """Discrete beta [1/m] of a port monitor's mode at the ascending `frequency`."""
    result = results.result(_PHYSICS_NAME, monitor)
    order = np.argsort(np.asarray(result['frequency']))
    return 2.0 * math.pi * frequency / C0 * np.asarray(result['n_eff'], dtype=np.float64)[order]


def _check_slab(results_by_name):
    checks = SubChecks()
    details = {}
    distance = (_SLAB_COLUMNS[1] - _SLAB_COLUMNS[0]) * _CELL
    for run, results in results_by_name.items():
        sp = results.sparameters(_PHYSICS_NAME, _SMATRIX)
        table = results.result(_PHYSICS_NAME, _SMATRIX)
        checks.add(f'{run}_complete', sp.complete and sp.ports == ('input', 'output') and sp.frequency.size == 3)
        expected = np.exp(-1j * _betas(results, 'input', sp.frequency) * distance)
        s11, s12, s21, s22 = sp.s[:, 0, 0], sp.s[:, 0, 1], sp.s[:, 1, 0], sp.s[:, 1, 1]
        checks.add_error(f'{run}_transmission', np.max(np.abs(np.abs(s21) - 1.0)), _TRANSMISSION_TOLERANCE)
        checks.add_error(f'{run}_phase', np.max(np.abs(np.angle(s21 / expected))), _PHASE_TOLERANCE)
        checks.add_error(f'{run}_reciprocity', np.max(np.abs(s12 - s21)), _RECIPROCITY_TOLERANCE)
        checks.add_bound(f'{run}_reflection', max(np.max(np.abs(s11)), np.max(np.abs(s22))), _REFLECTION_BOUND)
        checks.add(f'{run}_file', table.get('export_file') == f'{_SMATRIX}.s2p', table.get('export_file'))
        if run.startswith('em_fdtd'):
            checks.add(f'{run}_decayed', list(table['excitation_stop']) == ['decayed', 'decayed'],
                       list(table['excitation_steps']))
        details[run] = {'s21': np.abs(s21).tolist(), 'phase_error': np.angle(s21 / expected).tolist()}
    return checks.result(**details)


def _check_fresnel(results_by_name):
    """All four entries as complex numbers: the reflection signs show the transverse-E phase reference of both
    polarisations."""
    checks = SubChecks()
    index = math.sqrt(_GLASS_EPS)
    reflection, transmission = (1.0 - index) / (1.0 + index), 2.0 * math.sqrt(index) / (1.0 + index)
    lengths = [abs(_FRESNEL_INTERFACE - (column + 0.5) * _FRESNEL_CELL) for column in _FRESNEL_COLUMNS]
    for run, results in results_by_name.items():
        sp = results.sparameters(_PHYSICS_NAME, _SMATRIX)
        phases = [float(_betas(results, name, sp.frequency)[0]) * length
                  for name, length in zip(('vacuum', 'glass'), lengths)]
        reference = np.exp(-1j * np.add.outer(phases, phases)) * np.array([[reflection, transmission],
                                                                           [transmission, -reflection]])
        checks.add(f'{run}_shape', sp.s.shape == (1, 2, 2), list(sp.s.shape))
        checks.add_error(f'{run}_matrix', np.max(np.abs(sp.s[0] - reference)), _FRESNEL_TOLERANCE)
    return checks.result(reflection=reflection, transmission=transmission)


def _check_junction(results_by_name):
    checks = SubChecks()
    matrices = {}
    for run, results in results_by_name.items():
        sp = results.sparameters(_PHYSICS_NAME, _SMATRIX)
        matrix = matrices[run] = sp.s[0]
        checks.add(f'{run}_ports', sp.s.shape == (1, 4, 4) and tuple(sp.modes) == (1, 1, 2, 1), list(sp.ports))
        checks.add_error(f'{run}_reciprocity', np.max(np.abs(matrix - matrix.T)), _RECIPROCITY_TOLERANCE)
        checks.add_bound(f'{run}_column_power', np.max(np.sum(np.abs(matrix) ** 2, axis=0)),
                         1.0 + _TRANSMISSION_TOLERANCE)
        transfers = np.abs(matrix - np.diag(np.diag(matrix)))
        checks.add_bound(f'{run}_transfer', np.max(transfers), _LEAST_TRANSFER, at_least=True)
        # the narrow guide is off the wide guide's axis: it feeds both modes
        checks.add_bound(f'{run}_second_mode', transfers[2, 0], 0.05, at_least=True)
    checks.add_error('fdtd_fdfd', np.max(np.abs(matrices['em_fdtd_hz'] - matrices['em_fdfd_hz'])), _METHOD_TOLERANCE)
    return checks.result(**{run: np.abs(matrix).tolist() for run, matrix in matrices.items()})


_SLAB_TYPES = ('em_fdfd_ez', 'em_fdfd_hz', 'em_fdtd_ez', 'em_fdtd_hz')
_FRESNEL_TYPES = ('em_fdfd_ez', 'em_fdfd_hz')
_JUNCTION_TYPES = ('em_fdfd_ez', 'em_fdfd_hz', 'em_fdtd_hz')

PORT_SWEEP_SELFTEST_CASES = (
    SelfTestCase(
        name='em_port_sweep_slab',
        label='EM 2D: complete S matrix of a straight slab from one study',
        description='CPU, 60 x 40 cells, a 0.24 um eps 6 slab in vacuum, ports 1.6 um apart, 0.97-1.03 um: em_fdfd_ez '
                    '/ _hz in one frequency_domain study and em_fdtd_ez / _hz in one port_sweep study give the 2 x 2 '
                    'matrix against S21 = exp(-j beta_d d) with the discrete beta_d of the port solve (||S21| - 1| '
                    f'{_TRANSMISSION_TOLERANCE:g}, phase {_PHASE_TOLERANCE:g} rad), S12 = S21 as complex numbers '
                    f'({_RECIPROCITY_TOLERANCE:g}: a field or record left over from the first excitation breaks it), '
                    f'reflections below {_REFLECTION_BOUND:g}, the .s2p file and both FDTD pulses decayed. Tolerances '
                    'are estimates of the CPML reflection and the pulse end, not calibrated. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {name: slab_port_sweep_spec(name) for name in _SLAB_TYPES},
        check=_check_slab,
        max_wall_time=120.0),
    SelfTestCase(
        name='em_port_sweep_fresnel',
        label='EM 2D: S matrix of a vacuum / glass interface, signs included',
        description='CPU, y-periodic 100 x 5 cells, eps 1 | 4 at normal incidence, stationary study of em_fdfd_ez and '
                    'em_fdfd_hz: all four entries as complex numbers against Fresnel (S11 < 0, S22 > 0 at the '
                    'interface in both polarisations: phases refer to the transverse E), carried to the port lines '
                    f'with the discrete beta of each port, |difference| <= {_FRESNEL_TOLERANCE:g} (second order in the '
                    'cell size, estimated). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {name: _fresnel_spec(name) for name in _FRESNEL_TYPES},
        check=_check_fresnel,
        max_wall_time=60.0),
    SelfTestCase(
        name='em_port_sweep_junction',
        label='EM 2D: S matrix of a multi-mode junction with four ports',
        description='CPU, 48 x 48 cells, lossless: a narrow guide, a wide guide carrying two port modes on one line '
                    'and a branch along y, no symmetry. em_fdfd_ez, em_fdfd_hz (stationary) and em_fdtd_hz '
                    f'(port_sweep) at 1 um: |S_ij - S_ji| <= {_RECIPROCITY_TOLERANCE:g}, no column above unit power, '
                    'the off-axis feed excites the second mode, and the FDTD matrix equals the FDFD one to '
                    f'{_METHOD_TOLERANCE:g} as complex numbers (time-step dispersion; estimated). error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {name: _junction_spec(name) for name in _JUNCTION_TYPES},
        check=_check_junction,
        max_wall_time=120.0),
)
