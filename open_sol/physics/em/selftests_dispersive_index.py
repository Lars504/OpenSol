"""Self-tests of the undamped dispersive library entries in the frequency-domain solvers: under subpixel smoothing, and
under a thermo-optic coupling, silicon_dispersive in silica_dispersive must give at each wavelength what plain materials
of the same permittivity give; physics imports inside the checks only."""
import math

import numpy as np

from ...core.constants import C0
from ...model.schema import FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ...model.selftest_helpers import normalized_result, vertical_line
from ...model.spec import (CouplingSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)

_PHYSICS = 'em'
_DISPERSION = 'dispersion'
_MONITOR = 'monitor'
_CELL = 40e-9                      # m, uniform
# m, in one dispersive run: the index coupling records n0 at the first and must follow to the second
_WAVELENGTHS = (1.50e-6, 1.60e-6)
_DISPERSIVE_RUN = 'dispersive'
# Both descriptions reach the same complex128 permittivity up to the float32 storage of the plain eps_r (6e-8 relative)
# and the float32 dn; the staircase (no smoothing of the entry) or a background n0 is off by 1e-3 or more.
_INDEX_TOLERANCE = 1e-6            # relative, n_eff
_AMPLITUDE_TOLERANCE = 1e-5        # |difference| of amplitudes relative to the incident mode

# em_modes: 1.6 x 1.4 um cross-section, no core face on a cell edge (multiples of 40 nm)
_MODES_SIZE = (1.6e-6, 1.4e-6)
_CORE = {'x0': 0.593e-6, 'y0': 0.591e-6, 'x1': 1.007e-6, 'y1': 0.808e-6}
_HOT_TEMPERATURE = 333.15          # K on every face: 40 K above the default T0, dn(silicon) = 7e-3

# em_fdfd_hz: slab guide along x with a silica hole on its axis (curved interface, reflection), lines at cell centres
_FDFD_SIZE = (1.6e-6, 1.4e-6)
_SLAB_Y = (0.591e-6, 0.808e-6)
_HOLE = {'cx': 0.807e-6, 'cy': 0.703e-6, 'r': 0.071e-6}
_SOURCE_X, _MONITOR_X = 0.42e-6, 1.18e-6


def _plain_permittivity(library, wavelength):
    """eps(omega) of a dispersive library entry: its eps_r + the susceptibility of its (float32) poles."""
    from ...materials import effective_material_data
    from .materials import DrudePole, LorentzPole
    properties, poles = effective_material_data(library, {}, None)
    omega = 2.0 * math.pi * C0 / wavelength
    permittivity = complex(properties['eps_r'])
    for pole in poles:
        pole_class = {'drude': DrudePole, 'lorentz': LorentzPole}[pole['model']]
        permittivity += pole_class(**{name: value for name, value in pole.items() if name != 'model'}
                                   ).susceptibility(omega)
    if permittivity.imag != 0.0:
        raise ValueError(f'{library}: expected undamped poles, got eps {permittivity}')
    return permittivity.real


def _materials(wavelength, silicon_objects, silica_objects):
    """MaterialSpecs of the dispersive entries (wavelength None), or the plain ones with their eps at `wavelength`."""
    def material(name, library, selection):
        if wavelength is None:
            return MaterialSpec(name, library=f'{library}_dispersive', properties={'sigma_e': 0.0},
                                selection=selection)
        return MaterialSpec(name, library=library, selection=selection,
                            properties={'eps_r': _plain_permittivity(f'{library}_dispersive', wavelength),
                                        'sigma_e': 0.0})
    hole = [material('silica_hole', 'silica', silica_objects)] if silica_objects else []
    return [material('silica', 'silica', ['all']), material('silicon', 'silicon', silicon_objects), *hole]


def _model(title, size, geometry, materials, physics, wavelength, couplings=()):
    wavelengths = list(_WAVELENGTHS) if wavelength is None else [wavelength]
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1]), geometry=geometry, materials=materials,
        physics=physics, couplings=list(couplings), mesh=MeshSpec(mode='uniform', dx=_CELL),
        solver_defaults=SolverDefaultsSpec(backend='cpu', subpixel_smoothing=True),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': wavelengths}))


def _modes_spec(wavelength, heated):
    """em_modes of the silicon strip; heated: + heat at a uniform _HOT_TEMPERATURE and heat_em_thermo_optic."""
    physics = [PhysicsSpec(_PHYSICS, 'em_modes', settings={'wavelength': 1.55e-6, 'n_modes': 1}, features=[
        FeatureSpec(_DISPERSION, 'mode_dispersion', params={'mode_number': 1})])]
    couplings = []
    if heated:
        physics.insert(0, PhysicsSpec('heat', 'heat', features=[
            FeatureSpec('walls', 'temperature', ['x_lo', 'x_hi', 'y_lo', 'y_hi'],
                        {'temperature': _HOT_TEMPERATURE})]))
        couplings.append(CouplingSpec('thermo_optic', 'heat_em_thermo_optic', 'heat', _PHYSICS))
    return _model('em_modes: dispersive silicon strip as a plain one', _MODES_SIZE,
                  [GeometrySpec('core', 'rectangle', dict(_CORE))], _materials(wavelength, ['core'], []), physics,
                  wavelength, couplings)


def _fdfd_spec(wavelength):
    """em_fdfd_hz slab guide with a silica hole, mode source and downstream mode monitor."""
    size_x, size_y = _FDFD_SIZE
    geometry = [GeometrySpec('slab', 'rectangle', {'x0': 0.0, 'y0': _SLAB_Y[0], 'x1': size_x, 'y1': _SLAB_Y[1]}),
                GeometrySpec('hole', 'circle', dict(_HOLE)),
                vertical_line('source_line', _SOURCE_X, 0.0, size_y),
                vertical_line('monitor_line', _MONITOR_X, 0.0, size_y)]
    features = [FeatureSpec('source', 'mode_source', ['source_line'], {'mode_number': 1, 'direction': 'positive'}),
                FeatureSpec(_MONITOR, 'mode_monitor', ['monitor_line'], {'mode_number': 1})]
    return _model('em_fdfd_hz: dispersive silicon guide as a plain one', _FDFD_SIZE, geometry,
                  _materials(wavelength, ['slab'], ['hole']),
                  [PhysicsSpec(_PHYSICS, 'em_fdfd_hz', features=features)], wavelength)


def _runs(spec):
    """{'dispersive': both wavelengths in one run, 'plain_<i>': the plain materials of each}."""
    return {_DISPERSIVE_RUN: spec(None),
            **{f'plain_{index}': spec(wavelength) for index, wavelength in enumerate(_WAVELENGTHS)}}


def _compare(results_by_name, feature, quantities, tolerances):
    """Worst |dispersive - plain| of each quantity(result) array over the wavelengths, in tolerance units."""
    dispersive = results_by_name[_DISPERSIVE_RUN].result(_PHYSICS, feature)
    order = np.argsort(np.asarray(dispersive['wavelength'], dtype=np.float64))
    if order.size != len(_WAVELENGTHS):
        raise ValueError(f'expected {len(_WAVELENGTHS)} wavelengths, got {order.size}')
    errors, details = {}, {}
    for name, quantity in quantities.items():
        measured = np.asarray(quantity(dispersive))[order]
        expected = np.array([np.asarray(quantity(results_by_name[f'plain_{index}'].result(_PHYSICS, feature)))[0]
                             for index in range(len(_WAVELENGTHS))])
        errors[name] = float(np.max(np.abs(measured - expected)))
        details[name] = {'dispersive': [str(value) for value in measured], 'plain': [str(value) for value in expected]}
    return normalized_result({name: error / tolerances[name] for name, error in errors.items()}, details,
                             errors=errors)


def _check_modes(results_by_name):
    """n_eff of the followed mode at both wavelengths, dispersive against plain."""
    return _compare(results_by_name, _DISPERSION,
                    {'n_eff': lambda result: np.asarray(result['series']['n_eff'], dtype=np.float64)},
                    {'n_eff': _INDEX_TOLERANCE * 2.0})   # n_eff ~ 2


def _check_fdfd(results_by_name):
    """Port n_eff and the transmitted complex mode amplitude relative to the incident mode."""
    def transmitted(result):
        series = result['series']
        return (np.sqrt(np.asarray(series['fraction_positive'], dtype=np.float64))
                * np.exp(1j * np.asarray(series['phase_positive'], dtype=np.float64)))
    return _compare(results_by_name, _MONITOR,
                    {'n_eff': lambda result: np.asarray(result['n_eff'], dtype=np.float64),
                     'transmitted': transmitted},
                    {'n_eff': _INDEX_TOLERANCE * 2.0, 'transmitted': _AMPLITUDE_TOLERANCE})


_WAVELENGTH_TEXT = ' and '.join(f'{wavelength * 1e9:g}' for wavelength in _WAVELENGTHS)
DISPERSIVE_INDEX_SELFTEST_CASES = (
    SelfTestCase(
        name='em_modes_dispersive_as_plain',
        label='Cross-section modes: dispersive entries smoothed as plain materials',
        description=f'em_modes with subpixel smoothing of a silicon strip whose faces lie off the cell edges: the '
                    f'library entries silicon_dispersive / silica_dispersive at {_WAVELENGTH_TEXT} nm in one run '
                    'against plain silicon / silica with eps_r = eps(omega) of those entries, one run per wavelength. '
                    'The undamped poles count as permittivity in the averaging, so n_eff agrees to the float32 '
                    'storage of eps_r (tolerance 2e-6 absolute; without them the entry is staircased, ~1e-2 off).',
        specs=lambda: _runs(lambda wavelength: _modes_spec(wavelength, heated=False)),
        check=_check_modes, max_wall_time=60.0),
    SelfTestCase(
        name='em_modes_dispersive_thermo_optic',
        label='Cross-section modes: thermo-optic shift of dispersive entries',
        description=f'The strip of em_modes_dispersive_as_plain at a uniform {_HOT_TEMPERATURE:g} K '
                    f'(heat_em_thermo_optic, dT = 40 K) at {_WAVELENGTH_TEXT} nm: the index change takes n0 = '
                    'sqrt(eps(omega)) of each solved wavelength, so n_eff equals the heated plain materials to float32 '
                    'round-off (tolerance 2e-6 absolute; an n0 kept from the first wavelength is ~2e-5 off at the '
                    'second, one of the constant part of eps ~5e-3).',
        specs=lambda: _runs(lambda wavelength: _modes_spec(wavelength, heated=True)),
        check=_check_modes, max_wall_time=60.0),
    SelfTestCase(
        name='em_fdfd_hz_dispersive_as_plain',
        label='FDFD H_z: dispersive entries smoothed as plain materials',
        description=f'em_fdfd_hz with subpixel smoothing at {_WAVELENGTH_TEXT} nm: a silicon slab guide with a round '
                    'silica hole, faces off the cell edges, mode source and mode monitor; dispersive library entries '
                    'against plain materials of their eps(omega). n_eff of the port line (tolerance 2e-6) and the '
                    'complex transmitted amplitude relative to the incident mode (1e-5): the same averaged faces in '
                    'the operator and in the port.',
        specs=lambda: _runs(_fdfd_spec), check=_check_fdfd, max_wall_time=60.0),
)
