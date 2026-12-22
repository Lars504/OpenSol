"""Self-tests of the planar inductance_matrix of magnetostatics on triangles (MagneticFEMPhysics.inductance_matrix,
definition_homogenization): two windings in a flux-tight slot (the 1D layout of selftests: A = 0 on both x faces,
symmetry y faces) with a permeable band between them, linear (the kept factor) and saturating (the frozen secant
operator at the solved B), against the closed form of the layered 1D slot; the exported subcircuit read back by
core.circuit_netlist.parse_netlist (per-metre matrix x the feature's length); and the reciprocity refusal of the
method on hand-made compliance matrices (no run). Registered by definition_magnetostatics."""
import math

import numpy as np

from ...core.constants import MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import DerivedValueSpec, FeatureSpec, GeometrySpec, MaterialSpec
from .selftests import (_BAND, _IRON_PERMEABILITY, _IRON_SATURATION, _LENGTH, _MAGNETIC, _WIDTH, _Y_MIRROR_FACTOR,
                        _band_rectangle, _curve_field, _curve_flux_density, _derived_value, _energy_value, _iron,
                        _mirror_y, _scalar_value)
from .selftests_fem import _FEM_NONLINEAR, _fem_model

# Two windings across the full height of the 1 x 0.1 mm slot (both reach both y mirror planes: every total x 4), the
# band [0.4, 0.6] mm between them: linear mu_dc _LINEAR_PERMEABILITY, or the saturating test iron of selftests.
_COILS = {'a': (0.2e-3, 0.3e-3, 10), 'b': (0.7e-3, 0.8e-3, 6)}   # x0, x1 [m], turns
_CURRENTS = {'linear': {'a': 0.1, 'b': -0.05},                     # A
             # 'a' alone at 8 A: the slot holds the iron's flux (A = 0 on both x faces), so the band sits at H ~ 4e4
             # A/m, |B| ~ 1.05 T: secant mu_r ~ 20, differential ~ 1 (the tangent would give a different matrix)
             'saturating': {'a': 8.0, 'b': 0.0}}
_LINEAR_PERMEABILITY = 4.0
_SUBCKT_LENGTH = 0.25              # m, the feature's length: the subcircuit is the per-metre matrix x this
_MATRIX = 'lmatrix'
_EXACT = 1e-8                      # P2 holds the piecewise-quadratic A exactly: float64 solves and sums only
_SYMMETRY = 1e-10                  # one direct factor: round-off
# float32 B at the band centre: d ln mu_s / d ln B = 1 - mu_s / mu_d ~ -20 here, so mu_s carries ~1e-6
_SATURATING = 1e-5
_DISCRIMINATION = 100.0            # the tangent operator's matrix must miss by this x _SATURATING at least
_SUBCKT = 1e-10                    # %.12g numbers of the export
_RECIPROCITY_CASES = ('direct_below', 'direct_above', 'iterative_below', 'iterative_above', 'single_below',
                      'single_above')


def _matrix_spec(run):
    """The slot with both windings, the band (linear or saturating iron), the inductance_matrix feature (length
    _SUBCKT_LENGTH), derived W, the coils' flux linkages and B_y / H_y at the band centre."""
    currents = _CURRENTS[run]
    features = [_mirror_y()]
    features += [FeatureSpec(name, 'coil', [name], {'current': currents[name], 'turns': turns})
                 for name, (_, _, turns) in _COILS.items()]
    features.append(FeatureSpec(_MATRIX, 'inductance_matrix', [], {'length': _SUBCKT_LENGTH}))
    centre = 0.5 * (_BAND[0] + _BAND[1])
    geometry = [_band_rectangle(name, x0, x1) for name, (x0, x1, _) in _COILS.items()]
    geometry += [_band_rectangle('band', *_BAND), GeometrySpec('centre', 'point', {'x': centre, 'y': 0.5 * _WIDTH})]
    material = (MaterialSpec('core', properties={'mu_dc': _LINEAR_PERMEABILITY}, selection=['band'])
                if run == 'linear' else _iron(['band']))
    derived = [_energy_value(), *(_scalar_value(f'linkage_{name}', f'{_MAGNETIC}_{name}_flux_linkage')
                                  for name in _COILS),
               DerivedValueSpec('B_iron', 'B_y', [], 'at', point='centre'),
               DerivedValueSpec('H_iron', 'H_y', [], 'at', point='centre')]
    return _fem_model(f'Self-test: inductance matrix of two windings in a flux-tight slot ({run}, magnetostatics)',
                      features, materials=[material], geometry=geometry, derived_values=derived,
                      settings=_FEM_NONLINEAR if run == 'saturating' else None)


def _slot_matrix(band_permeability):
    """Closed-form L [H/m] (coil order of _COILS) of the slot with the band at relative permeability
    band_permeability: with the permeance coordinate R(x) = int_0^x mu, Rt = R(L), the 1D Green's function of
    -(nu A')' = J between A = 0 faces is R(x<) (Rt - R(x>)) / Rt; over windings of width d, centre c (air: R linear in
    them), N turns, height W: L_ij = m N_i N_j / W R(c_i) (Rt - R(c_j)) / Rt (c_i < c_j), L_ii = m N_i^2 / W
    (R(c_i) (Rt - R(c_i)) / Rt - mu0 d_i / 6), m = the y mirror factor."""
    lower, upper = _BAND

    def permeance(x):
        return MU0 * (x + (band_permeability - 1.0) * min(max(x - lower, 0.0), upper - lower))

    total = permeance(_LENGTH)
    coils = [(0.5 * (x0 + x1), x1 - x0, turns) for x0, x1, turns in _COILS.values()]
    matrix = np.empty((len(coils), len(coils)))
    for i, (c_i, d_i, n_i) in enumerate(coils):
        for j, (c_j, _, n_j) in enumerate(coils):
            left, right = min(c_i, c_j), max(c_i, c_j)
            kernel = permeance(left) * (total - permeance(right)) / total
            if i == j:
                kernel -= MU0 * d_i / 6.0
            matrix[i, j] = _Y_MIRROR_FACTOR * n_i * n_j / _WIDTH * kernel
    return matrix


def _curve_slope(field):
    """dB/dH [H/m] of the Frohlich-Kennelly test iron at H >= 0 (selftests._curve_flux_density)."""
    slope = MU0 * (_IRON_PERMEABILITY - 1.0) / _IRON_SATURATION
    return MU0 + _IRON_SATURATION * slope / (1.0 + slope * field) ** 2


def _subckt_values(text):
    """(inductor values {element: H}, couplings {(inductor, inductor): k}) of the exported subcircuit, flattened by
    core.circuit_netlist.parse_netlist through one instance X1 on distinct nodes."""
    from ...core.circuit_netlist import parse_netlist
    heads = [line.split() for line in text.splitlines() if line.split()[:1] == ['.subckt']]
    if len(heads) != 1 or len(heads[0]) < 3:
        raise ValueError(f'inductance subckt: expected one .subckt line with pins, got {heads}')
    name, pins = heads[0][1], heads[0][2:]
    netlist = parse_netlist(text + 'X1 ' + ' '.join(f'n{k}' for k in range(len(pins))) + f' {name}\n',
                            'inductance subckt')
    inductors = {element.name: element.value for element in netlist.elements if element.kind == 'L'}
    couplings = {tuple(element.controller): element.value for element in netlist.couplings}
    return inductors, couplings


def _check_linear_extras(checks, results, matrix):
    """Coil linkages = L I, W = I^T L I / 2 (both with the solve's currents), and the subcircuit read back: L_k =
    L_kk x length, k = L_ab / sqrt(L_aa L_bb), the length comment line."""
    names = list(_COILS)
    currents = np.array([_CURRENTS['linear'][name] for name in names])
    linkages = matrix @ currents
    for index, name in enumerate(names):
        checks.add_relative(f'linear_linkage_{name}', _derived_value(results, f'linkage_{name}'), linkages[index],
                            _EXACT)
    checks.add_relative('linear_energy', _derived_value(results, 'W'), 0.5 * currents @ matrix @ currents, _EXACT)
    table = results.result(_MAGNETIC, _MATRIX)
    text = table.get('export_text')
    if table.get('export_file') != f'{_MATRIX}.sub' or not text:
        checks.add('linear_subckt_export', False, value=table.get('export_note', 'no export_file / export_text'))
        return
    inductors, couplings = _subckt_values(str(text))
    expected = {f'X1.L{index + 1}': matrix[index, index] * _SUBCKT_LENGTH for index in range(len(names))}
    if set(inductors) != set(expected) or list(couplings) != [('X1.L1', 'X1.L2')]:
        checks.add('linear_subckt_elements', False, value=[sorted(inductors), [list(key) for key in couplings]])
        return
    for element, value in expected.items():
        checks.add_relative(f'linear_subckt_{element}', inductors[element], value, _SUBCKT)
    checks.add_relative('linear_subckt_coupling', couplings[('X1.L1', 'X1.L2')],
                        matrix[0, 1] / math.sqrt(matrix[0, 0] * matrix[1, 1]), _SUBCKT)
    checks.add('linear_subckt_length_line', f'* length {_SUBCKT_LENGTH:.12g} m' in str(text),
               value=_SUBCKT_LENGTH)


def _check_matrix(results_by_name):
    """Per run: names in coil order, L symmetric (and the result's asymmetry key), L against _slot_matrix (linear: the
    band's mu_dc; saturating: the secant mu_s = |B| / H(|B|) at the band's solved |B|, H by bisection on the curve, and
    the differential mu_d's matrix must miss by > _DISCRIMINATION x the tolerance); linear also _check_linear_extras."""
    checks = SubChecks()
    details = {}
    for run in _CURRENTS:
        results = results_by_name[run]
        table = results.result(_MAGNETIC, _MATRIX)
        names = list(table['names'])
        checks.add(f'{run}_names', names == list(_COILS), value=names)
        if names != list(_COILS):
            continue
        matrix = np.asarray(table['matrix'], dtype=np.float64)
        scale = float(np.abs(matrix).max())
        checks.add_error(f'{run}_symmetry', float(np.abs(matrix - matrix.T).max()) / scale, _SYMMETRY)
        checks.add_error(f'{run}_asymmetry_key', float(table['asymmetry']), _SYMMETRY)
        if run == 'linear':
            reference = _slot_matrix(_LINEAR_PERMEABILITY)
            tolerance = _EXACT
        else:
            flux = abs(_derived_value(results, 'B_iron'))
            field = _curve_field(flux)
            secant, tangent = flux / (MU0 * field), _curve_slope(field) / MU0
            reference = _slot_matrix(secant)
            tolerance = _SATURATING
            wrong = _slot_matrix(tangent)
            miss = float(np.abs(wrong - reference).max() / np.abs(reference).max())
            checks.add_bound(f'{run}_tangent_discriminated', miss, _DISCRIMINATION * tolerance, at_least=True)
            details[run] = {'B_iron': flux, 'H_curve': field, 'H_iron_field': _derived_value(results, 'H_iron'),
                            'B_curve_check': float(_curve_flux_density(field)), 'secant_mu_r': secant,
                            'differential_mu_r': tangent}
        checks.add_error(f'{run}_matrix', float(np.abs(matrix - reference).max() / np.abs(reference).max()),
                         tolerance, measured=matrix.tolist(), expected=reference.tolist())
        if run == 'linear':
            _check_linear_extras(checks, results, matrix)
    return checks.result(**details)


def _fake_physics(compliance, precision='double', tolerance=0.0, report=None):
    """A stand-in carrying the members MagneticFEMPhysics.inductance_matrix / _reciprocity_limit read: a solved
    system returning the given compliance, its linear solver (precision, tolerance), two planar coils of mirror
    factors 2 and 1, its domain's ModelCheck reporting to report(text)."""
    from types import SimpleNamespace
    from ...core.model_check import ModelCheck
    from .solver_fem import MagneticFEMPhysics
    system = SimpleNamespace(n_solves=1, operator_dirty=False,
                             linear_solver=SimpleNamespace(precision=precision, tolerance=tolerance),
                             compliance_matrix=lambda densities: np.array(compliance, dtype=np.float64))
    coils = [SimpleNamespace(name='a', elements=np.array([True, False]), turns=1.0, area=1.0, mirror_factor=2.0),
             SimpleNamespace(name='b', elements=np.array([False, True]), turns=1.0, area=1.0, mirror_factor=1.0)]
    domain = SimpleNamespace(model_check=ModelCheck(report=report))
    physics = SimpleNamespace(system=system, coils=coils, domain=domain, _materials_dirty=False, _source_dirty=False,
                              _axisymmetric=False, ring_angle=2.0 * math.pi, inductance_asymmetry=None,
                              _label=lambda: 'reciprocity self-test')
    physics._reciprocity_limit = lambda: MagneticFEMPhysics._reciprocity_limit(physics)
    return physics, MagneticFEMPhysics.inductance_matrix


def _check_reciprocity(results_by_name):
    """MagneticFEMPhysics.inductance_matrix on a stand-in (no run): G = [[2, 1], [1 + s, 3]] with the relative
    asymmetry s / 3 at half and twice the limit of a direct double solve (RECIPROCITY_ROUNDOFF), an iterative one
    (100 x its tolerance 1e-4: 1e-2) and a single-precision one (RECIPROCITY_SINGLE): it returns (names, the rows
    scaled by the mirror factors) and keeps inductance_asymmetry, without a warning below the limit, with one above."""
    from .solver_fem import RECIPROCITY_ROUNDOFF, RECIPROCITY_SINGLE
    solvers = {'direct': ('double', 0.0, RECIPROCITY_ROUNDOFF), 'iterative': ('double', 1e-4, 1e-2),
               'single': ('single', 0.0, RECIPROCITY_SINGLE)}
    checks = SubChecks()
    for case in _RECIPROCITY_CASES:
        solver, side = case.rsplit('_', 1)
        precision, tolerance, limit = solvers[solver]
        asymmetry = (0.5 if side == 'below' else 2.0) * limit
        compliance = [[2.0, 1.0], [1.0 + 3.0 * asymmetry, 3.0]]
        reports = []
        physics, method = _fake_physics(compliance, precision, tolerance, reports.append)
        names, matrix = method(physics)
        warned = len(reports) == 1 and 'breaks reciprocity' in reports[0]
        expected = np.array([2.0, 1.0])[:, None] * np.array(compliance)
        error = float(np.abs(matrix - expected).max() / np.abs(expected).max())
        # the asymmetry is a difference of 1 and 1 + 3 s: relative round-off eps / 3 s ~ 1e-10 at the direct limit
        asymmetry_error = abs(physics.inductance_asymmetry - asymmetry) / asymmetry
        checks.add(case, list(names) == ['a', 'b'] and error <= 1e-12 and asymmetry_error <= 1e-9
                   and (warned if side == 'above' else not reports), value=error,
                   asymmetry_error=asymmetry_error, names=list(names), warnings=reports)
    return checks.result()


INDUCTANCE_MATRIX_CASES = (
    SelfTestCase(
        name='magnet_fem_inductance_matrix_slot',
        label='Magnetostatics on triangles: planar inductance matrix of two windings in a flux-tight slot',
        description=(
            f'Planar magnetostatics on P2 triangles (a {_LENGTH * 1e3:g} x {_WIDTH * 1e3:g} mm slot, A = 0 on the '
            f'x faces, symmetry y faces: x {_Y_MIRROR_FACTOR:g} mirror images), windings a {_COILS["a"]} and b '
            f'{_COILS["b"]} ((x0, x1) [m], turns) across the height, a band {_BAND} m between them, the '
            f'inductance_matrix feature (length {_SUBCKT_LENGTH:g} m). Runs: linear (band mu_dc '
            f'{_LINEAR_PERMEABILITY:g}, currents {_CURRENTS["linear"]}: the kept factor) and saturating (the test '
            f'iron mu_dc {_IRON_PERMEABILITY:g}, J_s {_IRON_SATURATION:g} T in the band, currents '
            f'{_CURRENTS["saturating"]}, Newton: the frozen operator). Closed form of the layered 1D slot with the '
            'permeance coordinate R(x) = int_0^x mu: L_ab = m N_a N_b / W R(c_a) (Rt - R(c_b)) / Rt, L_aa = m N_a^2 / W '
            '(R(c_a) (Rt - R(c_a)) / Rt - mu0 d_a / 6) (c centre, d width, W height). Linear: L against it '
            f'(relative {_EXACT:g}: P2 is exact), the coil flux linkages = L I and W = I^T L I / 2 ({_EXACT:g}), and '
            'the exported subcircuit flattened by parse_netlist: L1, L2 = L_aa, L_bb x length and K = L_ab / '
            f'sqrt(L_aa L_bb) (relative {_SUBCKT:g}) with its length comment. Saturating: L against the closed form '
            'at the SECANT permeability |B| / H(|B|) of the band\'s solved B (B_y at its centre, H by bisection on the '
            f'curve; relative {_SATURATING:g}: the float32 B), and the differential permeability\'s matrix must miss '
            f'it by >= {_DISCRIMINATION * _SATURATING:g}. Both: L symmetric and the asymmetry key <= {_SYMMETRY:g}.'),
        specs=lambda: {run: _matrix_spec(run) for run in _CURRENTS}, check=_check_matrix),
    SelfTestCase(
        name='magnet_fem_inductance_reciprocity',
        label='Magnetostatics on triangles: inductance matrix reciprocity warning (no run)',
        description=(
            'MagneticFEMPhysics.inductance_matrix called on a stand-in (a solved system returning a hand-made '
            'compliance G = [[2, 1], [1 + s, 3]], two planar coils of mirror factors 2 and 1): at half and twice the '
            'limit of a direct double solve (RECIPROCITY_ROUNDOFF), of an iterative one at tolerance 1e-4 (100 x: '
            '1e-2) and of a single-precision one (RECIPROCITY_SINGLE) it returns the names and the rows of G scaled '
            'by the '
            'mirror factors (round-off 1e-12) and keeps inductance_asymmetry = s / 3 (1e-9: a difference of 1 and 1 + '
            's); '
            'at half each limit without a warning, at twice with one. error = failed sub-checks, tolerance 0.'),
        specs=lambda: {}, check=_check_reciprocity),
)
