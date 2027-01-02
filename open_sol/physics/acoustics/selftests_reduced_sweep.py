"""Self-tests of pressure_acoustics frequency sweeps with sweep_method adaptive: the plane-wave
duct of selftests_harmonic driven by a vibrating end ((j omega) loads: moment matching) and by a held pressure under a
background plane wave (non-polynomial load and held offsets: snapshots), and the reduced model of a joined system: a
resonant periodic panel between two sound ports at 45 degrees. Each against its direct sweep."""
import math

import numpy as np

from ...core.constants import TRIANGLE_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)
from .selftests_harmonic import (_AIR_DENSITY, _AIR_SPEED, _DUCT_ELEMENT, _DUCT_LENGTH, _DUCT_PRESSURE, _DUCT_PROBE_X,
                                 _DUCT_VELOCITY, _DUCT_WIDTH, PHYSICS, TYPE_NAME, _graded, _model, _probes)

_SWEEP_HZ = (300.0, 900.0, 61)
_SWEEP_ROM_TOLERANCE = 1e-10
_SWEEP_TOLERANCE = 1e-6            # relative to the peak |p| of the direct sweep
_SWEEP_MAX_FACTORIZATIONS = 41     # rom_max_points + the verification
_BACKGROUND_AMPLITUDE = 0.5        # Pa: a +x plane wave (the total field does not depend on it)
_DRIVES = ('velocity', 'background')
# joined system: one period of a 12.5 mm plasterboard with a steel bar on rubber, no losses
_PANEL_HZ = (200.0, 4000.0, 24)
_PANEL_LAYERS = (('panel', 0.0, 0.015, 0.030, 0.0275, 2.7e9, 0.3, 800.0),     # x0, y0, x1, y1 [m], E [Pa], nu, rho
                 ('rubber', 0.009, 0.0275, 0.021, 0.0305, 2.0e6, 0.45, 1100.0),
                 ('bar', 0.009, 0.0305, 0.021, 0.0365, 2.0e11, 0.3, 7800.0))
_PANEL_TOLERANCE = 1e-3            # dB (3e-7 reached); the loss runs from 4 to 60 dB over the resonance
_PANEL_RANGE = (10.0, 50.0)        # dB: the loss goes below and above, else no resonance was swept
_PANEL_MAX_FACTORIZATIONS = 7      # 5 reached, for 24 frequencies


def _sweep_spec(drive, method):
    middle = 0.5 * _DUCT_WIDTH
    geometry, probes = _probes([(x, middle) for x in _DUCT_PROBE_X])
    features = [FeatureSpec('end', 'impedance', ['x_hi'])]
    if drive == 'velocity':
        features.append(FeatureSpec('drive', 'vibrating_boundary', ['x_lo'], {'quantity': 'velocity',
                                                                              'velocity': _DUCT_VELOCITY}))
    else:
        features += [FeatureSpec('drive', 'prescribed_pressure', ['x_lo'], {'pressure': _DUCT_PRESSURE}),
                     FeatureSpec('incident', 'background_pressure_field', [], {
                         'wave': 'plane_wave', 'amplitude': _BACKGROUND_AMPLITUDE, 'direction': '+x',
                         'background_density': _AIR_DENSITY, 'background_sound_speed': _AIR_SPEED})]
    study = {'frequency_start': _SWEEP_HZ[0], 'frequency_stop': _SWEEP_HZ[1], 'n_frequencies': _SWEEP_HZ[2],
             'snapshots': 'none', 'sweep_method': method}
    if method == 'adaptive':
        study['rom_tolerance'] = _SWEEP_ROM_TOLERANCE
    mesh = MeshSpec(name='fluid', kind=TRIANGLE_MESH, mode='uniform', dx=_DUCT_ELEMENT)
    return _model(f'Self-test: plane-wave duct, {drive} drive, {method} frequency sweep',
                  DomainSpec(size_x=_DUCT_LENGTH, size_y=_DUCT_WIDTH), geometry, features + probes, mesh,
                  {'discretization': 'quadratic'}, study)


def _sweep_specs():
    return {f'{drive}_{method}': _sweep_spec(drive, method) for drive in _DRIVES for method in ('direct', 'adaptive')}


def _probe_series(results):
    """Complex (probes, frequencies) total pressure of every probe."""
    rows = []
    for index in range(len(_DUCT_PROBE_X)):
        series = results.result(PHYSICS, f'probe{index}')['series']
        rows.append(np.asarray(series['p_re'], dtype=np.float64) + 1j * np.asarray(series['p_im'], dtype=np.float64))
    return np.array(rows)


def _check_sweep(results_by_name):
    errors, tolerances, details = {}, {}, {}
    for drive in _DRIVES:
        direct = _probe_series(results_by_name[f'{drive}_direct'])
        adaptive_results = results_by_name[f'{drive}_adaptive']
        adaptive = _probe_series(adaptive_results)
        scale = float(np.max(np.abs(direct)))
        errors[f'{drive} points'], tolerances[f'{drive} points'] = abs(direct.shape[1] - _SWEEP_HZ[2]), 0.5
        errors[f'{drive} adaptive'] = (float(np.max(np.abs(adaptive - direct))) / scale if adaptive.shape == direct.shape
                                       else math.inf)
        tolerances[f'{drive} adaptive'] = _SWEEP_TOLERANCE
        record = ((adaptive_results.summary().get('frequency_sweep') or {}).get('physics') or {}).get(PHYSICS) or {}
        errors[f'{drive} factorizations'] = float(record.get('factorizations', math.inf))
        tolerances[f'{drive} factorizations'] = float(_SWEEP_MAX_FACTORIZATIONS)
        details[drive] = {'peak_p': scale, 'frequency_sweep': record}
    return _graded(errors, tolerances, details)


def _panel_spec(method):
    solids = [layer[0] for layer in _PANEL_LAYERS]
    geometry = [GeometrySpec('air', 'rectangle', {'x0': 0.0, 'y0': 0.0, 'x1': 0.030, 'y1': 0.050})]
    materials = [MaterialSpec('air', properties={'rho': _AIR_DENSITY, 'sound_speed': _AIR_SPEED}, selection=['air'])]
    for name, x0, y0, x1, y1, modulus, poisson, density in _PANEL_LAYERS:
        geometry.append(GeometrySpec(name, 'rectangle', {'x0': x0, 'y0': y0, 'x1': x1, 'y1': y1}))
        materials.append(MaterialSpec(name, properties={'youngs_modulus': modulus, 'poisson_ratio': poisson,
                                                        'rho': density}, selection=[name]))
    return ModelSpec(
        title=f'Self-test: resonant periodic panel, {method} frequency sweep', domain=DomainSpec(0.030, 0.050),
        geometry=geometry, materials=materials,
        physics=[PhysicsSpec(PHYSICS, TYPE_NAME, settings={'periodic_x': True}, features=[
                     FeatureSpec('source', 'sound_port', ['y_hi'], {'theta': 45.0}),
                     FeatureSpec('receiver', 'sound_port', ['y_lo'], {'role': 'receiving'}),
                     FeatureSpec('coupling', 'structure_coupling', solids, {'solid_physics': 'solid'})]),
                 PhysicsSpec('solid', 'solid_mechanics', settings={'discretization': 'quadratic',
                                                                   'periodic_x': True})],
        meshes=[MeshSpec(name='cell', kind=TRIANGLE_MESH, mode='uniform', dx=0.004)],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=FREQUENCY_RESPONSE_STUDY, settings={
            'frequency_start': _PANEL_HZ[0], 'frequency_stop': _PANEL_HZ[1], 'n_frequencies': _PANEL_HZ[2],
            'snapshots': 'none', 'sweep_method': method}))


def _panel_specs():
    return {method: _panel_spec(method) for method in ('direct', 'adaptive')}


def _check_panel(results_by_name):
    direct, adaptive = (np.asarray(results_by_name[method].result(PHYSICS, 'source')['series']['transmission_loss'],
                                   dtype=np.float64) for method in ('direct', 'adaptive'))
    sweep = results_by_name['adaptive'].summary().get('frequency_sweep') or {}
    record = (sweep.get('physics') or {}).get(PHYSICS) or {}
    same = direct.shape == adaptive.shape == (_PANEL_HZ[2],)
    swept = same and direct.min() < _PANEL_RANGE[0] and direct.max() > _PANEL_RANGE[1]
    errors = {'transmission loss': float(np.max(np.abs(adaptive - direct))) if same else math.inf,
              'resonance': 0.0 if swept else math.inf,
              'factorizations': float(record.get('factorizations', math.inf)),
              'frequencies left to a direct solve': float(len(record.get('direct_frequencies', _PANEL_HZ)))}
    tolerances = {'transmission loss': _PANEL_TOLERANCE, 'resonance': 1.0,
                  'factorizations': float(_PANEL_MAX_FACTORIZATIONS), 'frequencies left to a direct solve': 0.5}
    return _graded(errors, tolerances, {'transmission_loss': direct.tolist(), 'frequency_sweep': record})


REDUCED_SWEEP_CASES = (
    SelfTestCase(
        name='pressure_acoustics_joined_sweep',
        label='Pressure acoustics: adaptive frequency sweep of a coupled panel vs direct',
        description=(f'Transmission loss of a resonant periodic panel (steel bars on rubber) at 45 degrees between two '
                     f'sound ports, {_PANEL_HZ[0]:g} - {_PANEL_HZ[1]:g} Hz ({_PANEL_HZ[2]} frequencies): one reduced '
                     'model of fluid, solid, periodic faces and ports against the direct sweep within '
                     f'{_PANEL_TOLERANCE:g} dB at every frequency, with at most {_PANEL_MAX_FACTORIZATIONS} '
                     'factorisations. measured = error in tolerance units, tolerance 1.'),
        specs=_panel_specs, check=_check_panel),
    SelfTestCase(
        name='pressure_acoustics_reduced_sweep',
        label='Pressure acoustics: adaptive frequency sweeps of a duct vs direct',
        description=(f'The plane-wave duct of pressure_acoustics_duct (P2 triangles, impedance x_hi) over '
                     f'{_SWEEP_HZ[0]:g} - {_SWEEP_HZ[1]:g} Hz ({_SWEEP_HZ[2]} frequencies, snapshots none), driven by a '
                     'vibrating x_lo ((j omega) load: moment matching) and by a held x_lo pressure under a +x '
                     f'background plane wave of {_BACKGROUND_AMPLITUDE:g} Pa (non-polynomial load and held offsets: '
                     'snapshots only): the probe pressures of sweep_method adaptive (rom_tolerance '
                     f'{_SWEEP_ROM_TOLERANCE:g}) against the direct sweep within {_SWEEP_TOLERANCE:g} of the peak, at '
                     f'most {_SWEEP_MAX_FACTORIZATIONS} factorisations. measured = error in tolerance units, tolerance '
                     '1.'),
        specs=_sweep_specs, check=_check_sweep),
)
