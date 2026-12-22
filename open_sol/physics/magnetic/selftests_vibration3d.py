"""Self-test of magnetostrictive_vibration_3d (solver_vibration3d.py): the rod of selftests_vibration along z, held by
rollers in a 1D state, at constant B (external field) and at constant H (applied face field), against the same bar
theory. No physics imports outside the checks."""
import numpy as np

from ...core.constants import TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_RESPONSE_STUDY, SelfTestCase
from ...model.selftest_helpers import cpu_defaults, relative_error, scaled_worst_result
from ...model.spec import DomainSpec, FeatureSpec, GeometrySpec, MeshSpec, ModelSpec, PhysicsSpec, StudySpec
from .selftests_vibration import (_B_BIAS, _B_DRIVE, _F1_NOMINAL, _H_BIAS, _H_DRIVE, _LENGTH, _LOSS, _PHYSICS,
                                  _material, _tip_theory)

_CELL = 2.5e-3          # m: one cell across, 8 along the rod (6 quadratic tetrahedra each)
_FACTORS = (0.3, 0.7)   # x _F1_NOMINAL
_TOLERANCE = 2e-3       # relative complex u_z(L): P2 dispersion (32 cells per wavelength at _F1_NOMINAL)
_RUNS = {'constant_b': ('constant_b', _B_BIAS, _B_DRIVE), 'constant_h': ('constant_h', _H_BIAS, _H_DRIVE)}


def _specs():
    """The law is isotropic, so the rod along z with B_z (constant_b) or the transverse H_x (constant_h) is the 2D
    test's rod along y. constant_h: H on all six faces, every face natural, A fixed by the gauge term alone."""
    drives = {'constant_b': FeatureSpec('drive', 'external_field', ['all'], {'B_z_bias': _B_BIAS, 'B_z': _B_DRIVE}),
              'constant_h': FeatureSpec('drive', 'magnetic_field', ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi'],
                                        {'H_x_bias': _H_BIAS, 'H_x': _H_DRIVE})}
    study = StudySpec(type=FREQUENCY_RESPONSE_STUDY,
                      settings={'frequencies': [factor * _F1_NOMINAL for factor in _FACTORS]})
    return {run: ModelSpec(
        title=f'Self-test: magnetostrictive rod on tetrahedra, {run}',
        domain=DomainSpec(size_x=_CELL, size_y=_CELL, size_z=_LENGTH),
        geometry=[GeometrySpec('tip', 'point', {'x': 0.5 * _CELL, 'y': 0.5 * _CELL, 'z': _LENGTH})],
        materials=[_material(_LOSS)],
        physics=[PhysicsSpec(_PHYSICS, 'magnetostrictive_vibration_3d', settings={'discretization': 'quadratic'},
                             features=[FeatureSpec('sides', 'roller', ['x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo']), drive,
                                       FeatureSpec('tip_u', 'vibration_probe', ['tip'], {'quantity': 'u_z'})])],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=_CELL, mesher='builtin')],
        solver_defaults=cpu_defaults(), study=study) for run, drive in drives.items()}


def _check(results_by_name):
    """Complex u_z(L) per run and frequency against selftests_vibration._tip_theory."""
    errors, tolerances, details = {}, {}, {}
    for run, (mode, bias, drive) in _RUNS.items():
        probe = results_by_name[run].result(_PHYSICS, 'tip_u')
        frequencies = np.asarray(probe['x'], dtype=np.float64)
        if frequencies.size != len(_FACTORS):
            raise ValueError(f'{run}: {frequencies.size} frequencies recorded, expected {len(_FACTORS)}')
        measured = np.asarray(probe['series']['u_z_re']) + 1j * np.asarray(probe['series']['u_z_im'])
        expected = [_tip_theory(mode, bias, drive, frequency, _LOSS) for frequency in frequencies]
        for factor, value, reference in zip(_FACTORS, measured, expected):
            errors[f'{run} {factor:g} f1'] = relative_error(complex(value), reference)
            tolerances[f'{run} {factor:g} f1'] = _TOLERANCE
        details[run] = {'measured': [str(value) for value in measured], 'expected': [str(value) for value in expected]}
    return scaled_worst_result(errors, tolerances, **details)


VIBRATION_3D_CASES = (
    SelfTestCase(
        name='magnetostrictive_rod_driven_3d',
        label='Magnetostrictive vibration 3D: driven rod at constant B and constant H vs bar theory',
        description=f'frequency_response of the magnetostrictive_rod_driven rod ({_LENGTH * 1e3:g} mm along z, '
                    f'{_CELL * 1e3:g} mm square, side faces and z_lo rollers, z_hi free: uniaxial strain, a 1D state) '
                    f'on {_CELL * 1e3:g} mm quadratic tetrahedra at '
                    f"{', '.join(f'{factor:g}' for factor in _FACTORS)} x "
                    f'the uncoupled first resonance. constant_b: external_field B_z = {_B_BIAS:g} T + {_B_DRIVE:g} T; '
                    f'constant_h: H_x = {_H_BIAS:g} + {_H_DRIVE:g} A/m applied on every face (A fixed by the gauge '
                    'term alone). The tip u_z phasor against u(L) = -s tan(kL) / (E k) with the law tangents at the '
                    f'bias (E^B, s = g B1; E^H = E^B - g^2 / N, s = g H1 / N): relative {_TOLERANCE:g}.',
        specs=_specs, check=_check),
)
