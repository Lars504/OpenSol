"""Self-test of the terminal-network algebra (physics.potential.terminal_network) on a 3-terminal lumped capacitor
network with a closed form: no model run, pure numpy."""
import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error, no_runs

# terminal_network_algebra: terminals a, b, c with capacitances to the reference (diagonal) and between each other
# (off-diagonal) in the mutual convention [F]; conductances of the same topology for the complex (AC) admittance
_MUTUAL = 1e-12 * np.array([[2.0, 3.0, 0.25],
                            [3.0, 1.0, 1.5],
                            [0.25, 1.5, 0.5]])
_CONDUCTANCE_MUTUAL = 1e-3 * np.array([[1.0, 0.5, 0.0],
                                       [0.5, 2.0, 0.25],
                                       [0.0, 0.25, 4.0]])
_NAMES = ('a', 'b', 'c')
_OMEGA = 2.0 * np.pi * 1e6       # rad/s of the admittance table
_CHARGE = 2e-12                  # C, charge target of the charge-driven step
_BASE_CHARGE = -0.5e-12          # C, flux of terminal b with every basis at 0 (a fixed space charge)
_ROUND_OFF = 1e-12               # relative, every comparison (dense 3 x 3 algebra in float64)


def _maxwell(mutual):
    """Maxwell matrix written out: C_ii = c_i0 + sum_j c_ij, C_ij = -c_ij."""
    n = len(mutual)
    return np.array([[mutual[i, i] + sum(mutual[i, k] for k in range(n) if k != i) if i == j else -mutual[i, j]
                      for j in range(n)] for i in range(n)])


def _check_terminal_network(results):
    from .terminal_network import (UnitSolve, matrix_table, maxwell_from_hybrid, maxwell_from_mutual, mirror_drawn,
                                   mutual_from_maxwell, principal_pivot, solve_units)
    checks = SubChecks()
    maxwell = _maxwell(_MUTUAL)
    checks.add_error('maxwell_from_mutual', max_relative_error(maxwell_from_mutual(_MUTUAL), maxwell), _ROUND_OFF)
    checks.add_error('mutual_from_maxwell', max_relative_error(mutual_from_maxwell(maxwell), _MUTUAL), _ROUND_OFF)

    # hybrid of b, c charge-driven: (v_a, q_b, q_c) -> (q_a, v_b, v_c) for any state q = C v
    flip = np.array([False, True, True])
    hybrid = principal_pivot(maxwell, flip)
    potentials = np.array([0.7, -0.2, 1.3])
    charges = maxwell @ potentials
    mixed_in = np.where(flip, charges, potentials)
    mixed_out = np.where(flip, potentials, charges)
    checks.add_error('pivot_maps_hybrid', max_relative_error(hybrid @ mixed_in, mixed_out), _ROUND_OFF)
    checks.add_error('pivot_round_trip', max_relative_error(principal_pivot(hybrid, flip), maxwell), _ROUND_OFF)
    checks.add_error('maxwell_from_hybrid_mirror',
                     max_relative_error(maxwell_from_hybrid(hybrid, flip, [2.0, 2.0, 2.0]), 2.0 * maxwell), _ROUND_OFF)
    checks.add_error('mirror_drawn', max_relative_error(mirror_drawn([2.0, 4.0, 3.0], [2.0, 2.0, 1.0]),
                                                        np.array([1.0, 2.0, 3.0])), _ROUND_OFF)
    admittance = _maxwell(_CONDUCTANCE_MUTUAL) + 1j * _OMEGA * maxwell
    checks.add_error('complex_pivot_round_trip',
                     max_relative_error(principal_pivot(principal_pivot(admittance, flip), flip), admittance),
                     _ROUND_OFF)

    # a at 1 V, c grounded (0 V), b floating with charge target (0, then _CHARGE) above a base charge _BASE_CHARGE:
    # v_b = (q_b - q_base + c_ab) / C_bb; bases ordered known (a, c) then free (b), response row = terminal b
    response = maxwell[[1], :][:, [0, 2, 1]]
    targets = np.array([[0.0, _CHARGE]])
    units = solve_units(response, np.array([_BASE_CHARGE]), targets, np.array([1.0, 0.0]))
    expected_b = (targets[0] - _BASE_CHARGE + _MUTUAL[0, 1]) / maxwell[1, 1]
    checks.add_error('floating_potential', max_relative_error(units[2], expected_b), _ROUND_OFF,
                     value=units[2].tolist(), expected=expected_b.tolist())
    checks.add_error('known_units_kept', max_relative_error(units[:2], np.array([[1.0, 1.0], [0.0, 0.0]])),
                     _ROUND_OFF)
    floating_hybrid = principal_pivot(maxwell, np.array([False, True, False]))
    checks.add_error('floating_from_hybrid', max_relative_error(floating_hybrid[1, 0], _MUTUAL[0, 1] / maxwell[1, 1]),
                     _ROUND_OFF)

    isolated = maxwell.copy()
    isolated[2, :] = isolated[:, 2] = 0.0
    checks.add_raises('singular_pivot_raises', lambda: principal_pivot(isolated, np.array([False, False, True])))
    checks.add_raises('singular_units_raise', lambda: UnitSolve(np.zeros((1, 3))))

    table = matrix_table(_NAMES, maxwell, 'capacitance', 'F')
    checks.add('real_table', len(table['rows']) == 9 and table['columns'][-1] == 'capacitance'
               and table['units'] == ['', '', 'F'] and table['rows'][1][:2] == ['a', 'b']
               and np.array_equal(np.array(table['matrix']), maxwell))
    split = matrix_table(_NAMES, admittance, 'conductance', 'S', complex_split=('capacitance', 'F', 1.0 / _OMEGA))
    checks.add_error('complex_table_split',
                     max(max_relative_error(np.array(split['capacitance']), maxwell),
                         max_relative_error(np.array(split['conductance']), _maxwell(_CONDUCTANCE_MUTUAL))),
                     _ROUND_OFF, columns=split['columns'])
    checks.add_raises('complex_table_needs_split', lambda: matrix_table(_NAMES, admittance, 'admittance', 'S'))
    return checks.result()


TERMINAL_NETWORK_SELFTEST_CASES = (
    SelfTestCase(
        name='terminal_network_algebra', label='Terminal networks: pivot, mutual convention, floating potentials',
        description=('No run: physics.potential.terminal_network on a 3-terminal capacitor network (to the reference '
                     '2, 1, 0.5 pF; a-b 3, a-c 0.25, b-c 1.5 pF) and an admittance of the same topology (conductances '
                     '1, 2, 4 mS, a-b 0.5, b-c 0.25 mS, omega 2 pi 1 MHz). Checks: Maxwell <-> mutual convention vs '
                     'the written-out matrix; the principal pivot on b, c maps (v_a, q_b, q_c) to (q_a, v_b, v_c) of a '
                     'state q = C v, is an involution (real and complex), maxwell_from_hybrid scales rows by mirror '
                     'factors 2; a floating b between a at 1 V and a grounded c with a -0.5 pC base charge reaches v_b '
                     '= (q_b - q_base + c_ab) / C_bb for q_b = 0 and 2 pC (one call, a trailing step axis), the hybrid '
                     'entry gives c_ab / C_bb; a singular pivot block and a zero free response raise; the result table '
                     'has 9 (i, j) rows, a complex matrix splits into conductance and capacitance = Im / omega and '
                     'refuses no split. Relative tolerance 1e-12 (float64 round-off). error = number of failed '
                     'sub-checks, tolerance 0.'),
        specs=no_runs, check=_check_terminal_network),
)
