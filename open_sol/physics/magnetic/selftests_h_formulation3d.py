"""Self-test of magnetic_fields_h_transient_3d (h_formulation3d.py, builtin Kuhn tetrahedra), one case of two runs:
the eddy-current AC loss of a copper slab in a sine field tangential to its faces against the closed-form 1D skin-effect
loss (BDF2), and a constant oblique applied field over a window with a conducting block relaxing to the exact uniform
field (the magnetic energy (1/2) B0^2 / mu0 V, no final loss, no moment, the element B); the energy balance of both.
Registered by definition_h3d (H3D_SELFTEST_CASES)."""
import cmath
import math

import numpy as np

from ...core.constants import MU0, TETRAHEDRON_MESH
from ...model.schema import GLOBAL_DERIVED_OPERATION, TIME_DEPENDENT_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, SolverDefaultsSpec, StudySpec)
from .selftests_3d import _box

H3D_TYPE_NAME = 'magnetic_fields_h_transient_3d'   # = definition_h3d.MAGNETIC_H3D_TYPE_NAME (not imported)
_PHYSICS = 'magnetic'

# ---- run 'slab': copper slab z in [0, d] filling the window, H_x = H_m sin(2 pi f t) held on z_lo / z_hi ----
_SLAB_SIZE = (2e-4, 2e-4, 4e-3)        # m: 2 x 2 x 40 Kuhn cubes; d = 4 mm along z
_SLAB_CELL = 1e-4                      # m (about 21 cells per skin depth)
_SLAB_SIGMA = 5.8e7                    # S/m
_SLAB_FIELD = 1e3                      # A/m: H_m
_SLAB_FREQUENCY = 1e3                  # Hz: skin depth 2.09 mm, d / delta = 1.9
_SLAB_STEPS, _SLAB_PERIODS = 100, 3    # BDF2 steps per period; periods (the last measured; tau = 0.12 ms << 1 ms)
_SLAB_TOLERANCE = 1e-2                 # the cells (h / delta ~ 0.05) and BDF2 at omega dt = 0.063 (~0.3 %)
# ---- run 'uniform': a constant oblique field held on every face of a 4 cm cube with a conducting block inside ----
_CUBE = 0.04                           # m: the window edge (4 x 4 x 4 Kuhn cubes)
_CUBE_CELL = 0.01                      # m
_BLOCK = (0.01, 0.03)                  # m: the block's range along every axis
_BLOCK_SIGMA = 1e5                     # S/m: its slowest eddy mode decays in ~5 us << dt
_UNIFORM_FLUX = (1e-3, -2e-3, 1.5e-3)  # T: B0
_UNIFORM_STEP, _UNIFORM_STEPS = 1e-3, 6   # s, backward-Euler steps (the eddy modes die by >1e-12 over them)
_PROBE_POINT = (0.021, 0.019, 0.0205)  # m: inside the block
_ENERGY_TOLERANCE = 1e-7               # relative: the factor's round-off in the curl-free (mass-only) directions
_FLUX_TOLERANCE = 1e-5                 # relative to |B0|: the float32 element field
_ZERO_TOLERANCE = 1e-8                 # final loss_power x duration / magnetic energy, |moment| / (|H0| V)
_BALANCE_TOLERANCE = 1e-6              # |energy_balance_error| / loss_energy (slab), / input_energy (uniform)


def _value(name, scalar):
    return DerivedValueSpec(name, f'{_PHYSICS}_{scalar}', [], GLOBAL_DERIVED_OPERATION)


def _spec(title, size, cell, geometry, materials, features, settings, duration, derived):
    return ModelSpec(
        title=title, domain=DomainSpec(size_x=size[0], size_y=size[1], size_z=size[2]), geometry=list(geometry),
        materials=list(materials),
        physics=[PhysicsSpec(_PHYSICS, H3D_TYPE_NAME, settings=dict(settings), features=list(features))],
        meshes=[MeshSpec(name='tetrahedra', kind=TETRAHEDRON_MESH, mode='uniform', dx=cell, mesher='builtin')],
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=TIME_DEPENDENT_STUDY, settings={'duration': duration}),
        derived_values=list(derived))


def _slab_spec():
    """PMC on x_lo / x_hi (H normal to them), magnetic insulation on y_lo / y_hi (E = E_y normal to them), z faces
    holding the applied H_x: the 1D slab H_x(z, t), J_y, E_y."""
    features = [FeatureSpec('sides', 'perfect_magnetic_conductor', ['x_lo', 'x_hi']),
                FeatureSpec('walls', 'magnetic_insulation', ['y_lo', 'y_hi']),
                FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': MU0 * _SLAB_FIELD, 'B_y': 0.0, 'B_z': 0.0, 'waveform': 'sine',
                             'frequency': _SLAB_FREQUENCY, 'phase': 0.0})]
    return _spec('Copper slab in a sine field (3D H formulation, skin-effect loss)', _SLAB_SIZE, _SLAB_CELL,
                 [_box('slab', (0.0, 0.0, 0.0), _SLAB_SIZE)],
                 [MaterialSpec('copper', properties={'sigma_dc': _SLAB_SIGMA}, selection=['slab'])], features,
                 {'time_step': 1.0 / (_SLAB_FREQUENCY * _SLAB_STEPS), 'time_scheme': 'bdf2'},
                 _SLAB_PERIODS / _SLAB_FREQUENCY,
                 [_value('Q_cycle', 'cycle_loss'), _value('E_loss', 'loss_energy'),
                  _value('balance_error', 'energy_balance_error')])


def _slab_cycle_loss() -> float:
    """Eddy loss per cycle [J] of the slab with H_m on both faces: A H_m^2 Re(k tanh(k d / 2)) / (sigma f), k =
    (1 + j) / delta (both faces, the 1D sinusoidal steady state)."""
    delta = math.sqrt(2.0 / (2.0 * math.pi * _SLAB_FREQUENCY * MU0 * _SLAB_SIGMA))
    wave = (1.0 + 1.0j) / delta
    power = (_SLAB_SIZE[0] * _SLAB_SIZE[1] * _SLAB_FIELD ** 2
             * (wave * cmath.tanh(0.5 * wave * _SLAB_SIZE[2])).real / _SLAB_SIGMA)
    return power / _SLAB_FREQUENCY


def _uniform_spec():
    """Every face at the default (the applied field held), a sigma_dc block inside, a B_y probe in it."""
    features = [FeatureSpec('applied', 'external_field', ['all'],
                            {'B_x': _UNIFORM_FLUX[0], 'B_y': _UNIFORM_FLUX[1], 'B_z': _UNIFORM_FLUX[2],
                             'waveform': 'constant'}),
                FeatureSpec('centre_B', 'probe', ['centre_point'], {'component': 'B_y'})]
    low, high = _BLOCK
    geometry = [_box('block', (low, low, low), (high, high, high)),
                GeometrySpec('centre_point', 'point', dict(zip('xyz', _PROBE_POINT)))]
    return _spec('Conducting block in a constant oblique field (3D H formulation, uniform-field exactness)',
                 (_CUBE, _CUBE, _CUBE), _CUBE_CELL, geometry,
                 [MaterialSpec('metal', properties={'sigma_dc': _BLOCK_SIGMA}, selection=['block'])], features,
                 {'time_step': _UNIFORM_STEP, 'time_scheme': 'backward_euler'}, _UNIFORM_STEP * _UNIFORM_STEPS,
                 [_value('W_mag', 'magnetic_energy'), _value('P_loss', 'loss_power'),
                  _value('E_in', 'input_energy'), _value('balance_error', 'energy_balance_error'),
                  *(_value(f'm_{axis}', f'magnetic_moment_{axis}') for axis in 'xyz')])


def _check(results_by_name):
    """slab: the last period's cycle_loss against _slab_cycle_loss, the energy balance; uniform: the magnetic energy,
    the final loss power, the moment, the probed B_y and the energy balance."""
    checks = SubChecks()
    slab = results_by_name['slab'].summary()['derived']
    checks.add_relative('slab_cycle_loss', float(slab['Q_cycle']), _slab_cycle_loss(), _SLAB_TOLERANCE)
    checks.add_error('slab_energy_balance', abs(float(slab['balance_error'])) / abs(float(slab['E_loss'])),
                     _BALANCE_TOLERANCE)
    results = results_by_name['uniform']
    uniform = results.summary()['derived']
    flux = math.sqrt(sum(value * value for value in _UNIFORM_FLUX))
    volume = _CUBE ** 3
    energy = 0.5 * flux ** 2 / MU0 * volume
    checks.add_relative('uniform_magnetic_energy', float(uniform['W_mag']), energy, _ENERGY_TOLERANCE)
    duration = _UNIFORM_STEP * _UNIFORM_STEPS
    checks.add_error('uniform_final_loss', abs(float(uniform['P_loss'])) * duration / energy, _ZERO_TOLERANCE)
    moment = math.sqrt(sum(float(uniform[f'm_{axis}']) ** 2 for axis in 'xyz'))
    checks.add_error('uniform_moment', moment / (flux / MU0 * volume), _ZERO_TOLERANCE)
    probe = results.result(_PHYSICS, 'centre_B')
    values = np.asarray(probe['values'], dtype=np.float64)
    checks.add_error('uniform_probe_B_y', abs(float(values[-1]) - _UNIFORM_FLUX[1]) / flux, _FLUX_TOLERANCE)
    checks.add_error('uniform_energy_balance', abs(float(uniform['balance_error'])) / abs(float(uniform['E_in'])),
                     _BALANCE_TOLERANCE)
    return checks.result(slab_cycle_loss_expected_J=_slab_cycle_loss(), uniform_energy_expected_J=energy)


H3D_SELFTEST_CASES = (
    SelfTestCase(
        name='magnetic_h3d_slab_and_uniform_field',
        label='Magnetic fields, H formulation 3D: skin-effect loss of a copper slab and a uniform applied field',
        description=(
            f"magnetic_fields_h_transient_3d on builtin Kuhn tetrahedra, two runs. 'slab': copper (sigma "
            f'{_SLAB_SIGMA:g} S/m) filling a {_SLAB_SIZE[0] * 1e3:g} x {_SLAB_SIZE[1] * 1e3:g} x '
            f'{_SLAB_SIZE[2] * 1e3:g} mm window ({_SLAB_CELL * 1e3:g} mm cubes), perfect_magnetic_conductor on x_lo / '
            'x_hi, magnetic_insulation on y_lo / y_hi, an external_field B_x = mu0 H_m sin(2 pi f t) held on z_lo / '
            f'z_hi (H_m {_SLAB_FIELD:g} A/m, f {_SLAB_FREQUENCY:g} Hz), {_SLAB_PERIODS} periods of {_SLAB_STEPS} BDF2 '
            "steps: the last period's cycle_loss against the 1D skin-effect loss A H_m^2 Re(k tanh(k d / 2)) / "
            f'(sigma f), k = (1 + j) / delta (tolerance {_SLAB_TOLERANCE:g}), |energy_balance_error| / loss_energy '
            f"<= {_BALANCE_TOLERANCE:g}. 'uniform': a {_CUBE * 1e2:g} cm cube ({_CUBE_CELL * 1e2:g} cm cubes) with a "
            f'conducting block (sigma {_BLOCK_SIGMA:g} S/m) in its middle, a constant external_field B0 = '
            f'{_UNIFORM_FLUX} T held on every face, {_UNIFORM_STEPS} backward-Euler steps of {_UNIFORM_STEP:g} s (the '
            'eddy modes die, the discrete div(mu H) stays 0): magnetic_energy = (1/2) |B0|^2 / mu0 V (relative '
            f'{_ENERGY_TOLERANCE:g}: the Whitney mass), the final loss_power x duration / that and |magnetic_moment| / (|H0| '
            f'V) <= '
            f'{_ZERO_TOLERANCE:g}, the probed element B_y = B0_y (relative to |B0| {_FLUX_TOLERANCE:g}: float32), '
            f'|energy_balance_error| / input_energy <= {_BALANCE_TOLERANCE:g}. Superconductors are not exercised.'),
        specs=lambda: {'slab': _slab_spec(), 'uniform': _uniform_spec()}, check=_check),
)
