"""Electrostatics on 3D rectangular cells (PotentialPhysics3D): layered anisotropic plate capacitors along each axis and
a chain with a charged plate against their closed forms (charges, capacitance matrix, stored energy, mirror plane)."""
import numpy as np

from ...core.constants import EPS0
from ...model.schema import STATIONARY_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks, cpu_defaults, max_relative_error, with_exact_cg
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           PhysicsSpec, StudySpec)
from .selftests import _derived_value, _held_flux
from .selftests_fem3d import (ELECTROSTATICS_TYPE_NAME, LAYER_PERMITTIVITIES, LAYER_Z, PLATE_CELL, PLATE_SIZE,
                              PLATE_VOLTAGE, UM, _layer_boxes, _plates_expected_capacitance, plates_spec)

_PHYSICS = 'electrostatics'
_ENERGY = 'stored_energy'
# piecewise linear V between cell centres: exact in finite volumes, up to the float64 CG (1e-12) and the float32
# coefficients eps0 eps_dc (~6e-8)
_TOLERANCE = 1e-6

# ---- chain along x: terminals left (1 V), middle (a plate with a given charge), right (0 V), gaps a and b ----
_CHAIN_CELL = 0.1 * UM
_CHAIN_SIZE = (1.0 * UM, 0.2 * UM, 0.2 * UM)
_CHAIN_BLOCKS = {'left': (0.0, 0.1), 'middle': (0.4, 0.6), 'right': (0.9, 1.0)}   # um
_CHAIN_GAP = 0.3 * UM
_CHAIN_EPS = (2.0, 6.0)      # eps_dc of the halves x < 0.5 um, x > 0.5 um (float32-exact)
_CHAIN_VOLTAGE = 1.0
_CHAIN_CHARGE = 2e-18        # C on the middle plate (link capacitances ~2.4e-18 and 7.1e-18 F)
_CHAIN_RUNS = {'chain': (), 'chain_mirror': ('y_lo',)}   # run -> symmetry faces (the unfolded device: x 2)


def _energy_value():
    return DerivedValueSpec(_ENERGY, f'{_PHYSICS}_{_ENERGY}', [], 'mean')


def _box_grid_plates(axis):
    """The layered capacitor of selftests_fem3d.plates_spec on rectangular cells, with a capacitance matrix."""
    size_x, size_y, size_z = PLATE_SIZE
    return with_exact_cg(ModelSpec(
        title=f'Self-test: layered anisotropic plate capacitor on 3D cells ({axis})',
        domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=size_z),
        geometry=_layer_boxes(PLATE_SIZE),
        materials=[MaterialSpec(f'{name}_crystal', properties=dict(values), selection=[name])
                   for name, values in LAYER_PERMITTIVITIES.items()],
        physics=[PhysicsSpec(_PHYSICS, ELECTROSTATICS_TYPE_NAME, features=[
            FeatureSpec('plate_lo', 'voltage', [f'{axis}_lo'], {'voltage': PLATE_VOLTAGE}),
            FeatureSpec('plate_hi', 'voltage', [f'{axis}_hi'], {'voltage': 0.0}),
            FeatureSpec('C', 'capacitance_matrix', [], {})])],
        mesh=MeshSpec(mode='uniform', dx=PLATE_CELL),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[_energy_value()]))


def _chain_spec(mirrors):
    size_x, size_y, size_z = _CHAIN_SIZE

    def box(name, x0, x1):
        return GeometrySpec(name, 'box', {'x0': x0, 'y0': 0.0, 'z0': 0.0, 'x1': x1, 'y1': size_y, 'z1': size_z})

    features = [FeatureSpec('left', 'terminal', ['left'], {'voltage': _CHAIN_VOLTAGE}),
                FeatureSpec('middle', 'terminal', ['middle'], {'drive': 'charge', 'charge': _CHAIN_CHARGE}),
                FeatureSpec('right', 'terminal', ['right'], {'voltage': 0.0})]
    if mirrors:
        features.append(FeatureSpec('mirror', 'symmetry', list(mirrors), {}))
    return with_exact_cg(ModelSpec(
        title='Self-test: charged plate between two electrodes on 3D cells',
        domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=size_z),
        geometry=[*(box(name, x0 * UM, x1 * UM) for name, (x0, x1) in _CHAIN_BLOCKS.items()),
                  box('half_a', 0.0, 0.5 * size_x), box('half_b', 0.5 * size_x, size_x)],
        materials=[MaterialSpec(f'material_{half}', properties={'eps_dc': eps}, selection=[f'half_{half}'])
                   for half, eps in zip('ab', _CHAIN_EPS)],
        physics=[PhysicsSpec(_PHYSICS, ELECTROSTATICS_TYPE_NAME, features=features)],
        mesh=MeshSpec(mode='uniform', dx=_CHAIN_CELL),
        solver_defaults=cpu_defaults(),
        study=StudySpec(type=STATIONARY_STUDY),
        derived_values=[_energy_value()]))


def _specs():
    """The box-grid plates along x, y, z, the z plates on tetrahedra (its stored energy) and the two chains."""
    specs = {f'plates_{axis}': _box_grid_plates(axis) for axis in 'xyz'}
    specs['tetrahedra'] = plates_spec('z', 'linear')
    specs['tetrahedra'].derived_values = [_energy_value()]
    specs.update({run: _chain_spec(mirrors) for run, mirrors in _CHAIN_RUNS.items()})
    return specs


def _check_plate_run(checks, run, results, axis):
    capacitance = _plates_expected_capacitance(axis)
    charges = [_held_flux(results, _PHYSICS, name, 'charge') for name in ('plate_lo', 'plate_hi')]
    checks.add_relative(f'{run}_charge', charges[0], capacitance * PLATE_VOLTAGE, _TOLERANCE)
    checks.add_error(f'{run}_balance', abs(sum(charges)) / abs(charges[0]), _TOLERANCE)
    checks.add_relative(f'{run}_energy', _derived_value(results, _ENERGY), 0.5 * capacitance * PLATE_VOLTAGE ** 2,
                        _TOLERANCE)
    return capacitance


def _check_chain_run(checks, run, results, copies):
    """The chain against its two links in series with the charge between them; link capacitances x `copies` (the mirror
    images), the given charge being that of the unfolded plate."""
    area = _CHAIN_SIZE[1] * _CHAIN_SIZE[2]
    link_a, link_b = (copies * EPS0 * eps * area / _CHAIN_GAP for eps in _CHAIN_EPS)
    middle_charge = _held_flux(results, _PHYSICS, 'middle', 'charge')
    voltage = (middle_charge + link_a * _CHAIN_VOLTAGE) / (link_a + link_b)
    checks.add_relative(f'{run}_middle_charge', middle_charge, _CHAIN_CHARGE, _TOLERANCE)
    checks.add_relative(f'{run}_middle_voltage', results.result(_PHYSICS, 'middle')['voltage'], voltage, _TOLERANCE)
    checks.add_relative(f'{run}_left_charge', _held_flux(results, _PHYSICS, 'left', 'charge'),
                        link_a * (_CHAIN_VOLTAGE - voltage), _TOLERANCE)
    checks.add_relative(f'{run}_right_charge', _held_flux(results, _PHYSICS, 'right', 'charge'), -link_b * voltage,
                        _TOLERANCE)
    energy = 0.5 * (link_a * (_CHAIN_VOLTAGE - voltage) ** 2 + link_b * voltage ** 2)
    checks.add_relative(f'{run}_energy', _derived_value(results, _ENERGY), energy, _TOLERANCE)


def _check_box_grid(results_by_name):
    checks = SubChecks()
    for axis in 'xyz':
        run = f'plates_{axis}'
        results = results_by_name[run]
        capacitance = _check_plate_run(checks, run, results, axis)
        table = results.result(_PHYSICS, 'C')
        checks.add(f'{run}_matrix_unit', table['units'][2] == 'F', value=table['units'])
        checks.add_error(f'{run}_matrix', max_relative_error(
            np.asarray(table['capacitance'], dtype=np.float64),
            capacitance * np.array([[1.0, -1.0], [-1.0, 1.0]]), capacitance), _TOLERANCE)
    _check_plate_run(checks, 'tetrahedra', results_by_name['tetrahedra'], 'z')
    for run, mirrors in _CHAIN_RUNS.items():
        _check_chain_run(checks, run, results_by_name[run], 2 ** len(mirrors))
    return checks.result()


TENSOR_3D_SELFTEST_CASES = (
    SelfTestCase(
        name='electrostatics_3d_box_capacitors',
        label='Electrostatics on 3D rectangular cells: layered capacitors and a charged plate',
        description=(
            f'Electrostatics on 3D rectangular cells (cpu, double pcg). (1) The {PLATE_SIZE[0] / UM:g} x '
            f'{PLATE_SIZE[1] / UM:g} x {PLATE_SIZE[2] / UM:g} um capacitor of two layers (z below / above '
            f'{LAYER_Z / UM:g} um) with diagonal eps_dc (xx, yy, zz) = (3, 5, 7) and (2, 4, 9) on 4 x 3 x 4 cells, '
            f'{PLATE_VOLTAGE:g} V between the faces of the x, y and z axis in turn: charge against eps0 A / sum(d / '
            'eps_zz) (layers in series) or eps0 sum(eps_aa d) w / L (in parallel), charge balance, the capacitance '
            'matrix [[C, -C], [-C, C]] in F, and the stored_energy scalar C V^2 / 2; the z plates also on linear '
            'tetrahedra (charge, energy). (2) A chain of 10 x 2 x 2 cells: electrodes at 1 V and 0 V, between them a '
            f'conductor carrying {_CHAIN_CHARGE:g} C, gaps of {_CHAIN_GAP / UM:g} um with eps_dc 2 and 6: potential of '
            'the plate (q + C_a V) / (C_a + C_b), the electrode charges and the energy; once more with a symmetry '
            'feature on y_lo (capacitances and energy of the unfolded device, x 2). V is piecewise linear, so finite '
            f'volumes are exact: every relative error <= {_TOLERANCE:g} (float32 eps0 eps_dc).'),
        specs=_specs, check=_check_box_grid),
)
