"""Model-run self-test of the eigenfrequency study on em_fdfd_ez / em_fdfd_hz (PEC rectangular cavity: discrete
closed-form resonances, lossless and with a uniform sigma_e, resonance field shape; also on a line_block linear node)
and the 'disk_resonator_eigenmodes' template; no physics imports."""
import cmath
import math

import numpy as np

from ...core.constants import C0, EPS0
from ...model.schema import EIGENFREQUENCY_STUDY, SelfTestCase
from ...model.selftest_helpers import (SubChecks, float_list, solver_role, sorted_relative_error,
                                       tolerance_units_result)
from ...model.spec import (DerivedValueSpec, DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec,
                           ParameterSpec, PhysicsSpec, SolverSpec, StudySpec, SweepSpec)
from .selftests_fdfd import cpu_specs

_PHYSICS = 'em'
_TABLE = 'resonances'
_STUDY = EIGENFREQUENCY_STUDY
_OMEGA_COLUMNS = (2, 3)     # frequency, frequency_imag [Hz] in the resonance_table rows
_Q_COLUMN = 4

# ---- PEC rectangular cavity (vacuum), uniform 40 nm cells (the closed form is exact for any h; 20 nm before, and the
# line-block twin passed the same 1e-8 omega tolerance on 40 nm), no PML. em_fdfd_ez pec: E_z = 0 in the outermost cells, so
# the Dirichlet planes are the centres of cells 0 and n-1, L = (n - 1) h, orders m >= 1; em_fdfd_hz pec: no flux through
# the inner face of each outermost cell, so the Neumann planes are faces 0 and n-2, L = (n - 2) h, orders m >= 0 (not
# both 0). Either way the 5-point operator has the exact eigenvalues k^2 = K_x(m)^2 + K_y(n)^2, K(m) = (2 / h) sin(m pi h
# / (2 L)) (sin / cos eigenvectors), here L = 2.0 x 1.2 um. Target 1.55 um: the nearest resonances are (2, 1) at
# ~1.5366 um, then ez (1, 1) and (3, 1), hz (3, 0) and (1, 1). With a uniform sigma_e the frozen permittivity eps_t =
# 1 - j sigma_e / (omega_t eps0) gives omega = C0 K / sqrt(eps_t) exactly (Q ~ omega_t eps0 / sigma_e ~ 1080), which pins
# the sign of Im omega and the Q formula.
_CELL = 20e-9                                  # m, the disk_resonator_eigenmodes template
_CAVITY_CELL = 40e-9                           # m
_TARGET_WAVELENGTH = 1.55e-6                   # m, the wavelength setting
_N_RESONANCES = 3
_SIGMA_E = 10.0                                # S/m, lossy run
_RUNS = {'ez': ('ez', (51, 31), 0.0), 'hz': ('hz', (52, 32), 0.0), 'ez_lossy': ('ez', (51, 31), _SIGMA_E)}
_MAX_ORDER = 8                                 # orders searched for the expected nearest resonances
_OMEGA_TOLERANCE = 1e-8                        # relative complex omega
_Q_TOLERANCE = 1e-6                            # relative Q (lossy run)
_FIELD_TOLERANCE = 1e-5                        # max |E_z - closed form| of resonance 1 (peak 1, float32 output)
# em_fdfd_eigenfrequency_line_block: the same runs with a line_block 'linear' node, whose
# factor of the operator at the target is the shift-invert factor; (omega, Q) tolerances per precision (mixed: complex64
# block factors refined against the complex128 operator to 1e-9 per Arnoldi step)
_LINE_BLOCK_TOLERANCES = {'double': (_OMEGA_TOLERANCE, _Q_TOLERANCE), 'mixed': (1e-7, 1e-4)}
# the same 2.0 x 1.2 um cavities on 80 nm cells (the closed form is exact for any h; the block sweep is launch-bound,
# so its time goes with the block count), mixed only on the lossy, non-Hermitian run and no hz run (the line-block
# factor and its refinement are operator-agnostic; the hz walls are pinned by em_fdfd_eigenfrequency_pec_cavity):
# ~59 s with 20 nm cells and every run in both precisions, ~11 s on 40 nm cells with hz double
_LINE_BLOCK_CELL = 80e-9
_LINE_BLOCK_RUN_CELLS = {'ez': (26, 16), 'ez_lossy': (26, 16)}
_LINE_BLOCK_RUNS = {'double': ('ez', 'ez_lossy'), 'mixed': ('ez_lossy',)}

# 'disk_resonator_eigenmodes' template: the disk of the FDTD 'disk_resonator' template (silicon eps_r 12.11, r = 1 um,
# 4 x 4 um CPML box, 20 nm mesh: (200 + 30)^2 = 52,900 unknowns), solved for its whispering-gallery modes near 1.55 um
# (azimuthal order ~12, free spectral range ~0.1 um); each mode comes as a cos / sin pair split by the staircase.
DISK_EIGENMODES_LABEL = 'Disk resonator eigenmodes'
DISK_EIGENMODES_DESCRIPTION = (
    'EM FDFD (E_z), eigenfrequency study: the whispering-gallery resonances of a silicon disk (eps_r 12.11, radius '
    'r_disk = 1 um) in air nearest 1.55 um (6 resonances; each mode is a near-degenerate pair on the staircase disk), '
    'with wavelength, Q and field shape per resonance; derived lambda_1 and Q_1 of the nearest one. The same modes as '
    'the FDTD disk_resonator template (ring-down), without a source or a long run.')
DISK_EIGENMODES_SUMMARY = ('Finds the resonances of a silicon disk in air near 1550 nm directly, without a light pulse: '
                           'wavelength, quality factor and field pattern of each mode circling along the rim.')
_DISK_RADIUS = 1e-6                            # m
_DISK_DOMAIN = 4e-6                            # m, square
_DISK_EPS_R = 12.11


def disk_resonator_eigenmodes_spec():
    """Template 'disk_resonator_eigenmodes': silicon disk in a CPML box, em_fdfd_ez eigenfrequency study near 1.55 um
    with a resonance table and the nearest resonance's wavelength / Q as derived values."""
    centre = 0.5 * _DISK_DOMAIN
    return ModelSpec(
        title=DISK_EIGENMODES_LABEL,
        parameters=[ParameterSpec('r_disk', _DISK_RADIUS, 'disk radius [m]')],
        domain=DomainSpec(size_x=_DISK_DOMAIN, size_y=_DISK_DOMAIN),
        geometry=[GeometrySpec('disk', 'circle', {'cx': centre, 'cy': centre, 'r': 'r_disk'})],
        materials=[MaterialSpec('silicon_disk', properties={'eps_r': _DISK_EPS_R, 'sigma_e': 0.0}, selection=['disk'])],
        physics=[PhysicsSpec(_PHYSICS, 'em_fdfd_ez', settings={'wavelength': _TARGET_WAVELENGTH},
                             features=[FeatureSpec(_TABLE, 'resonance_table')])],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        study=StudySpec(type=_STUDY, settings={'n_resonances': 6}),
        derived_values=[DerivedValueSpec('lambda_1', 'wavelength', operation='at', source=f'{_PHYSICS}.{_TABLE}', at=0),
                        DerivedValueSpec('Q_1', 'q_factor', operation='at', source=f'{_PHYSICS}.{_TABLE}', at=0)])


def _cavity_spec(polarization, cells, sigma_e, cell=_CAVITY_CELL):
    """em_fdfd_<polarization> in a PEC box of `cells` cells of size `cell` (vacuum, or uniform sigma_e) with a
    resonance table."""
    settings = {f'bc_{face}': 'pec' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi')}
    settings['wavelength'] = _TARGET_WAVELENGTH
    materials = ([MaterialSpec('lossy_vacuum', properties={'eps_r': 1.0, 'sigma_e': sigma_e}, selection=['all'])]
                 if sigma_e else [])
    return ModelSpec(
        title=f'em_fdfd_{polarization} PEC cavity eigenfrequencies' + (' (lossy)' if sigma_e else ''),
        domain=DomainSpec(size_x=cells[0] * cell, size_y=cells[1] * cell),
        materials=materials,
        physics=[PhysicsSpec(_PHYSICS, f'em_fdfd_{polarization}', settings=settings,
                             features=[FeatureSpec(_TABLE, 'resonance_table')])],
        mesh=MeshSpec(mode='uniform', dx=cell),
        study=StudySpec(type=_STUDY, settings={'n_resonances': _N_RESONANCES}))


def _cavity_specs():
    return {run: _cavity_spec(*arguments) for run, arguments in _RUNS.items()}


def _wall_layout(polarization, cells, cell):
    """((L_x, L_y) between the wall planes [m], lowest order) of the documented ez / hz pec planes."""
    offset, lowest = (1, 1) if polarization == 'ez' else (2, 0)
    return tuple((count - offset) * cell for count in cells), lowest


def _expected_resonances(polarization, cells, sigma_e, cell=_CAVITY_CELL):
    """[(complex omega, (m, n))] of the _N_RESONANCES discrete resonances nearest the target omega."""
    omega_target = 2.0 * math.pi * C0 / _TARGET_WAVELENGTH
    lengths, lowest = _wall_layout(polarization, cells, cell)
    frozen_eps = 1.0 - 1j * sigma_e / (omega_target * EPS0)
    candidates = []
    for m in range(lowest, _MAX_ORDER + 1):
        for n in range(lowest, _MAX_ORDER + 1):
            if m == 0 and n == 0:
                continue
            wavenumber = math.sqrt(sum((2.0 / cell * math.sin(order * math.pi * cell / (2.0 * length))) ** 2
                                       for order, length in zip((m, n), lengths)))
            candidates.append((C0 * wavenumber / cmath.sqrt(frozen_eps), (m, n)))
    candidates.sort(key=lambda candidate: abs(candidate[0] - omega_target))
    return candidates[:_N_RESONANCES]


def _field_error(results, cells, cell):
    """max |E_z - closed form| of resonance 1 (the live field: (2, 1) of the ez cavity) up to a global sign, plus the
    largest |Im E_z|; both relative to the peak 1. The solver scales a resonance to 1 at its largest cell, so the
    closed form is scaled to 1 at its own largest cell too (on 51 x 31 cells the (2, 1) peak i = 12.5 lies between two
    cells, where sin is 0.998: a peak-1 closed form would be 2e-3 off there)."""
    real_part = np.asarray(results.field(f'{_PHYSICS}.ez_re').values, dtype=np.float64)
    imaginary_part = np.asarray(results.field(f'{_PHYSICS}.ez_im').values, dtype=np.float64)
    m, n = _expected_resonances('ez', cells, 0.0, cell)[0][1]
    i_index, j_index = np.arange(cells[0])[:, None], np.arange(cells[1])[None, :]
    closed_form = np.sin(m * math.pi * i_index / (cells[0] - 1)) * np.sin(n * math.pi * j_index / (cells[1] - 1))
    closed_form /= np.max(np.abs(closed_form))
    if real_part.shape != closed_form.shape:
        raise ValueError(f'ez_re window shape {real_part.shape} differs from the {cells} cavity cells')
    shape_error = min(float(np.max(np.abs(real_part - closed_form))), float(np.max(np.abs(real_part + closed_form))))
    return max(shape_error, float(np.max(np.abs(imaginary_part))))


def _cavity_errors(results_by_run, omega_tolerance, q_tolerance, cell=_CAVITY_CELL, run_cells=None):
    """(errors, tolerances, details) of the _RUNS in results_by_run (_RUNS key -> Results; run_cells: cells per run
    when not the _RUNS ones): complex omega of resonances 1..3 vs the closed form, Q of the lossy run, snapshot count
    and the resonance-1 field of the lossless ez run (when present)."""
    errors, tolerances, details = {}, {}, {}
    run_cells = run_cells or {run: cells for run, (_, cells, _) in _RUNS.items()}
    for run, results in results_by_run.items():
        polarization, _, sigma_e = _RUNS[run]
        cells = run_cells[run]
        rows = results.result(_PHYSICS, _TABLE)['rows']
        if len(rows) < _N_RESONANCES:
            raise ValueError(f'{run}: expected {_N_RESONANCES} resonances in the table, got {len(rows)}')
        expected = _expected_resonances(polarization, cells, sigma_e, cell)
        measured = [2.0 * math.pi * complex(float(row[_OMEGA_COLUMNS[0]]), float(row[_OMEGA_COLUMNS[1]]))
                    for row in rows[:_N_RESONANCES]]
        errors[f'{run} omega'] = max(abs(value / reference - 1.0) for value, (reference, _) in zip(measured, expected))
        tolerances[f'{run} omega'] = omega_tolerance
        if sigma_e:
            q_expected = [reference.real / (2.0 * reference.imag) for reference, _ in expected]
            q_measured = [float(row[_Q_COLUMN]) for row in rows[:_N_RESONANCES]]
            errors[f'{run} Q'] = max(abs(value / reference - 1.0) for value, reference in zip(q_measured, q_expected))
            tolerances[f'{run} Q'] = q_tolerance
            details[f'{run} Q'] = {'measured': q_measured, 'expected': q_expected}
        labels = results.summary().get('snapshot_labels') or []
        errors[f'{run} snapshots'] = abs(len(labels) - _N_RESONANCES)
        tolerances[f'{run} snapshots'] = 0.5
        details[run] = {'orders': [list(orders) for _, orders in expected],
                        'wavelength_expected': [2.0 * math.pi * C0 / reference.real for reference, _ in expected],
                        'wavelength_measured': float_list([float(row[1]) for row in rows[:_N_RESONANCES]]),
                        'snapshot_labels': list(labels)}
    if 'ez' in results_by_run:
        errors['ez field'] = _field_error(results_by_run['ez'], run_cells['ez'], cell)
        tolerances['ez field'] = _FIELD_TOLERANCE
    return errors, tolerances, details


def _check_cavity(results_by_name):
    """_cavity_errors of the Automatic runs; measured = error = the worst deviation in tolerance units."""
    return tolerance_units_result(*_cavity_errors(results_by_name, _OMEGA_TOLERANCE, _Q_TOLERANCE))


def _line_block_cavity_specs():
    """'<run>_<precision>': the _LINE_BLOCK_RUNS cavities on _LINE_BLOCK_CELL cells with a line_block node of that
    precision as the 'linear' solver (so also the shift-invert factor)."""
    specs = {}
    for precision, runs in _LINE_BLOCK_RUNS.items():
        for run in runs:
            polarization, _, sigma_e = _RUNS[run]
            spec = _cavity_spec(polarization, _LINE_BLOCK_RUN_CELLS[run], sigma_e, _LINE_BLOCK_CELL)
            node = f'line_block_{precision}'
            spec.solvers.append(SolverSpec(node, 'line_block', {'precision': precision}))
            spec.physics_by_name(_PHYSICS).solvers['linear'] = node
            specs[f'{run}_{precision}'] = spec
    return specs


def _check_line_block_cavity(results_by_name):
    """Per precision _cavity_errors with its tolerances, plus the summary record of the linear role: type line_block,
    every ARPACK step through the kept factor (factor_solves > 0), rejected_factor_solves 0."""
    errors, tolerances, details = {}, {}, {}
    for precision, (omega_tolerance, q_tolerance) in _LINE_BLOCK_TOLERANCES.items():
        runs = {run: results_by_name[f'{run}_{precision}'] for run in _LINE_BLOCK_RUNS[precision]}
        part_errors, part_tolerances, part_details = _cavity_errors(runs, omega_tolerance, q_tolerance,
                                                                    _LINE_BLOCK_CELL, _LINE_BLOCK_RUN_CELLS)
        errors.update({f'{precision} {item}': value for item, value in part_errors.items()})
        tolerances.update({f'{precision} {item}': value for item, value in part_tolerances.items()})
        details[precision] = part_details
        for run, results in runs.items():
            linear = solver_role(results, _PHYSICS)
            counters = linear.get('counters') or {}
            used = (linear.get('type') == 'line_block' and float(counters.get('factor_solves', 0)) > 0
                    and float(counters.get('rejected_factor_solves', math.inf)) == 0.0)
            errors[f'{precision} {run} line_block record'] = 0.0 if used else math.inf
            tolerances[f'{precision} {run} line_block record'] = 1.0
            details[f'{precision} {run} counters'] = dict(counters)
    return tolerance_units_result(errors, tolerances, details)


# ---- em_eigenfrequency_band_follow: every resonance of a band from several shifts, and one resonance followed through
# a sweep of the cavity length in which others cross it; both against the closed form
_BAND_WAVELENGTHS = (2.3e-6, 0.9e-6)           # m
_FOLLOW_CELLS_X, _FOLLOW_CELLS_Y = (24, 27, 30, 33, 36), 20
_FOLLOWED_ORDERS = (1, 2)                      # third nearest the target in the shortest cavity, crossed by (3, 1)
_LEAST_FOLLOWED_SHARE = 0.95


def _closed_form(cells, orders, cell=_CAVITY_CELL):
    """[Hz] of the lossless ez cavity resonance of `orders`."""
    return C0 / (2.0 * math.pi) * math.hypot(*(2.0 / cell * math.sin(order * math.pi / (2.0 * (count - 1)))
                                               for order, count in zip(orders, cells)))


def _band_follow_specs():
    band = _cavity_spec('ez', (51, 31), 0.0)
    band.study.settings.update(search='band', frequency_min=C0 / _BAND_WAVELENGTHS[0],
                               frequency_max=C0 / _BAND_WAVELENGTHS[1])
    follow = _cavity_spec('ez', (_FOLLOW_CELLS_X[0], _FOLLOW_CELLS_Y), 0.0)
    follow.parameters = [ParameterSpec('cells_x', _FOLLOW_CELLS_X[0])]
    follow.domain.size_x = f'cells_x * {_CAVITY_CELL}'
    follow.study.sweep = SweepSpec('cells_x', list(_FOLLOW_CELLS_X))
    follow.study.settings.update(n_resonances=4, follow_resonance=3)
    follow.derived_values = [
        DerivedValueSpec(column, column, operation='at', source=f'{_PHYSICS}.{_TABLE}', at='followed_row')
        for column in ('frequency', 'followed_share', 'resonance_number')]
    return {'band': band, 'follow': follow}


def _check_band_follow(results_by_name):
    checks = SubChecks()
    low, high = (C0 / wavelength for wavelength in _BAND_WAVELENGTHS)
    expected = sorted(frequency for m in range(1, _MAX_ORDER + 1) for n in range(1, _MAX_ORDER + 1)
                      if low <= (frequency := _closed_form((51, 31), (m, n))) <= high)
    table = results_by_name['band'].result(_PHYSICS, _TABLE)
    found = [float(row[_OMEGA_COLUMNS[0]]) for row in table['rows']]
    checks.add_error('band', sorted_relative_error(found, expected), _OMEGA_TOLERANCE, found=len(found))
    checks.add('band_covered', not table['warnings'] and not table['unsearched'], table['warnings'])
    derived = results_by_name['follow'].summary()['sweep']['derived']
    expected = [_closed_form((count, _FOLLOW_CELLS_Y), _FOLLOWED_ORDERS) for count in _FOLLOW_CELLS_X]
    checks.add_error('followed', max(abs(value / reference - 1.0)
                                     for value, reference in zip(derived['frequency'], expected)), _OMEGA_TOLERANCE)
    checks.add('crossed', len(set(derived['resonance_number'])) > 1, derived['resonance_number'])
    checks.add_bound('followed_share', min(derived['followed_share']), _LEAST_FOLLOWED_SHARE, at_least=True)
    return checks.result()


# ---- em_q_floor: the lossy ez cavity on _LINE_BLOCK_CELL cells, whose Q = |eps_t| omega_t eps0 / sigma_e has a closed
# form at any height (eps_t: _expected_resonances); an azimuthal mixture on synthetic circles
_FLOOR_CELLS = (26, 16)
_FLOOR_SIGMAS = {'lossless': 0.0, 'resolved': 1e-6, 'unresolved': 1e-13}   # S/m: Q inf, ~1e10, ~1e17
_MIXTURE = {5: 1.0, -5: 1.0, 3: 1.0}   # amplitude of exp(1j m phi): m = 5 (standing) holds 2/3 of |f|^2


def _floor_specs():
    return cpu_specs({run: _cavity_spec('ez', _FLOOR_CELLS, sigma_e, _LINE_BLOCK_CELL)
                      for run, sigma_e in _FLOOR_SIGMAS.items()})


def _check_floor(results_by_name):
    """error = number of failed sub-checks."""
    from .resonance_extras import azimuthal_content
    checks = SubChecks()
    for run, sigma_e in _FLOOR_SIGMAS.items():
        table = results_by_name[run].result(_PHYSICS, _TABLE)
        found = [row[_Q_COLUMN] for row in table['rows']]
        expected = [omega.real / (2.0 * omega.imag) if sigma_e else math.inf for omega, _ in
                    _expected_resonances('ez', _FLOOR_CELLS, sigma_e, _LINE_BLOCK_CELL)]
        bounds = table.get('lower_bounds', {}).get('q_factor', [])
        checks.add(f'{run} bounds', bounds == (list(range(_N_RESONANCES)) if run == 'unresolved' else []), bounds)
        checks.add(f'{run} q_limit column', (table['columns'][-1] == 'q_limit') == (run == 'unresolved'),
                   table['columns'][-1])
        if run == 'lossless':
            passed = found == expected
        elif run == 'resolved':   # the error of Q is below the floor, which stays under 1e-3 of the decay
            passed = np.allclose(found, expected, rtol=1e-3, atol=0.0)
        else:                     # true bounds, and no pointless ones
            passed = all(1e12 < value < true for value, true in zip(found, expected))
        checks.add(f'{run} q_factor', len(found) == _N_RESONANCES and passed, float_list(found))
    radii, angles = (np.arange(64) + 0.5) / 64, 2.0 * math.pi * np.arange(64) / 64
    around = sum(amplitude * np.exp(1j * m * angles) for m, amplitude in _MIXTURE.items())
    order, share, radial = azimuthal_content(np.outer(np.sin(2.0 * math.pi * radii), around), radii)
    checks.add('azimuthal content', order == 5 and abs(share - 2.0 / 3.0) < 1e-12 and radial == 2.0,
               [order, share, radial])
    return checks.result()


# ---- em_resonance_filter_device_storage: eigenfrequency._ResonanceFilter / _PencilMass device storage against the host
# (solvers.device_matrices: float64 real values, symmetric lower triangles); a random FEM-like pattern of _STORAGE_N
# unknowns, _STORAGE_COLUMNS Ritz columns (not a multiple of the device column blocks), round-off tolerance
_STORAGE_N = 600
_STORAGE_COLUMNS = 9
_STORAGE_COUPLINGS = 6            # random symmetric off-diagonal couplings per row (+ the diagonal)
_STORAGE_TOLERANCE = 1e-12        # relative to each measure's largest |value| (float64 products in another order)
_STORAGE_SEED = 11


def _storage_pencil(complex_values, random):
    """(A, M, W) host scipy CSR of one symmetric pattern: A complex symmetric (complex_values) or real symmetric, M the
    same (a mass: diagonally dominant), W a real symmetric energy matrix."""
    import scipy.sparse
    n = _STORAGE_N
    rows = np.repeat(np.arange(n), _STORAGE_COUPLINGS)
    columns = random.integers(0, n, rows.size)

    def symmetric(diagonal, scale, imaginary):
        values = scale * random.standard_normal(rows.size)
        if imaginary:
            values = values + 1j * scale * random.standard_normal(rows.size)
        off = scipy.sparse.coo_matrix((values, (rows, columns)), shape=(n, n)).tocsr()
        matrix = (off + off.T + scipy.sparse.diags(diagonal)).tocsr()
        matrix.sum_duplicates()
        return matrix
    operator = symmetric(4.0 + random.random(n) + (0.3j * random.random(n) if complex_values else 0.0), 1.0,
                         complex_values)
    mass = symmetric(20.0 + random.random(n) + (0.2j * random.random(n) if complex_values else 0.0), 0.5,
                     complex_values)
    weights = symmetric(20.0 + random.random(n), 0.5, False)
    return operator, mass, weights


def _check_filter_device_storage(_):
    """Device _ResonanceFilter measures (symmetric and full storage, real and complex pencils, the solves' shared B copy)
    against the host filter; _PencilMass keeps a real B float64 and its host / device products equal the complex ones;
    a symmetric search refuses an unsymmetric B."""
    import cupy as cp
    import scipy.sparse

    from .eigenfrequency import _PencilMass, _ResonanceFilter
    checks = SubChecks()
    random = np.random.default_rng(_STORAGE_SEED)
    n = _STORAGE_N
    vectors = random.standard_normal((n, _STORAGE_COLUMNS)) + 1j * random.standard_normal((n, _STORAGE_COLUMNS))
    window = random.random(n) > 0.3
    region = random.random(n) > 0.6
    row_scale = 1.0 + random.random(n) + 0.1j * random.random(n)
    for label, complex_values in (('real', False), ('complex', True)):
        operator, mass, weights = _storage_pencil(complex_values, random)
        b_mass = _PencilMass.of_mass(mass.astype(np.complex128))   # a complex dtype without imaginary part: real
        checks.add(f'{label} B dtype', np.iscomplexobj(b_mass.matrix.data) == complex_values,
                   value=str(b_mass.matrix.dtype))
        reference = -(mass.astype(np.complex128) @ vectors)
        checks.add_error(f'{label} host B v', float(np.max(np.abs(b_mass.times(vectors) - reference))
                                                    / np.max(np.abs(reference))), _STORAGE_TOLERANCE)
        host = _ResonanceFilter(operator, b_mass, weights, window, region, row_scale, on_gpu=False).measures(vectors)
        for symmetric in (True, False):
            device_mass = b_mass.device_matrix(symmetric=symmetric)
            device_b = b_mass.device_times(device_mass)
            product = cp.asnumpy(device_b(cp.asarray(vectors[:, 0])))
            checks.add_error(f'{label} symmetric={symmetric} device B v', float(
                np.max(np.abs(product - reference[:, 0])) / np.max(np.abs(reference[:, 0]))), _STORAGE_TOLERANCE)
            for shared in (device_mass, None):
                device = _ResonanceFilter(operator, b_mass, weights, window, region, row_scale, on_gpu=True,
                                          device_mass=shared, symmetric=symmetric).measures(vectors)
                for name, values in host.items():
                    scale = float(np.max(np.abs(values))) or 1.0
                    checks.add_error(f"{label} symmetric={symmetric}{' shared B' if shared is not None else ''} "
                                     f'{name}', float(np.max(np.abs(device[name] - values))) / scale,
                                     _STORAGE_TOLERANCE)
            del device_mass, device_b
    unsymmetric = _PencilMass.of_mass((mass + scipy.sparse.random(n, n, density=0.01, random_state=_STORAGE_SEED,
                                                                  format='csr')).tocsr())
    checks.add_raises('unsymmetric B refused by a symmetric search', lambda: unsymmetric.device_matrix(symmetric=True))
    return checks.result(unknowns=n, columns=_STORAGE_COLUMNS)


EIGENFREQUENCY_SELFTEST_CASES = (
    SelfTestCase(
        name='em_fdfd_eigenfrequency_pec_cavity',
        label='EM FDFD: eigenfrequencies of a PEC cavity',
        description=f'eigenfrequency study (target {_TARGET_WAVELENGTH * 1e6:g} um, n_resonances {_N_RESONANCES}) of a '
                    f'vacuum rectangle with pec on all four faces, uniform {_CAVITY_CELL * 1e9:g} nm cells, no PML. '
                    'Runs ez (em_fdfd_ez, 51 x 31 cells: E_z = 0 in the outermost cells, so the walls are their '
                    'centres, 2.0 x 1.2 um, orders >= 1), hz (em_fdfd_hz, 52 x 32 cells: no flux through the inner face of '
                    'the outermost cells, 2.0 x 1.2 um, orders >= 0) and ez_lossy (the ez cavity filled with sigma_e '
                    f'{_SIGMA_E:g} S/m). The three resonances nearest the target must equal the discrete closed form '
                    'omega = C0 K / sqrt(eps_t), K^2 = K_x(m)^2 + K_y(n)^2, K(m) = (2 / h) sin(m pi h / (2 L)), '
                    'eps_t = 1 - j sigma_e / (omega_t eps0) frozen at the target (exact for this discretisation), '
                    'in that order (ranked by |omega - omega_target|): relative complex omega error '
                    f'{_OMEGA_TOLERANCE:g}, the lossy Q = Re omega / (2 Im omega) (~1080, decaying: Im omega > 0) to '
                    f'{_Q_TOLERANCE:g}; each run stores {_N_RESONANCES} snapshots; the live field of the ez run '
                    '(resonance 1 = the (2, 1) mode) equals sin(2 pi i / 50) sin(pi j / 30) (scaled to 1 at its own '
                    'largest cell) up to the sign within '
                    f'{_FIELD_TOLERANCE:g} (peak 1, Im 0). measured = error = the worst deviation in tolerance units, '
                    'tolerance 1: this pins both wall planes, the shift-invert eigenvalue map, the ranking, the Q '
                    'sign convention and the peak normalisation. cpu backend (host ARPACK on both) and 40 nm cells '
                    '(the omega item used 0.61 of its tolerance at 20 nm, an ARPACK floor).',
        specs=lambda: cpu_specs(_cavity_specs()),
        check=_check_cavity),
    SelfTestCase(
        name='em_fdfd_eigenfrequency_line_block',
        label='EM FDFD: line-block shift-invert eigenfrequencies',
        description='The em_fdfd_eigenfrequency_pec_cavity cavities ez and ez_lossy on '
                    f'{_LINE_BLOCK_CELL * 1e9:g} nm cells (26 x 16; the hz walls are pinned by the SuperLU case, the '
                    'line-block factor is operator-agnostic) with a line_block solver node assigned '
                    "as the 'linear' solver, precision double (both) and mixed (ez_lossy; 3 runs): the "
                    'shift-invert factor of the eigen-solve is then the line-block factor of the operator at the '
                    'target (every ARPACK step one block sweep plus refinement) instead of host SuperLU. The same '
                    'closed-form checks as em_fdfd_eigenfrequency_pec_cavity with relative omega / Q tolerances '
                    f"double {_LINE_BLOCK_TOLERANCES['double'][0]:g} / {_LINE_BLOCK_TOLERANCES['double'][1]:g}, "
                    f"mixed {_LINE_BLOCK_TOLERANCES['mixed'][0]:g} / {_LINE_BLOCK_TOLERANCES['mixed'][1]:g}, the field "
                    f'shape to {_FIELD_TOLERANCE:g}; and the run summary must record the linear role as line_block with '
                    'factor_solves > 0 and rejected_factor_solves 0 (a rejection redoes the eigen-solve on SuperLU and '
                    'would hide the line-block result). measured = error = the worst item in tolerance units, '
                    'tolerance 1.',
        specs=_line_block_cavity_specs,
        check=_check_line_block_cavity),
    SelfTestCase(
        name='em_eigenfrequency_band_follow',
        label='EM FDFD: resonances of a band and one followed through a sweep',
        description='The lossless ez cavity of em_fdfd_eigenfrequency_pec_cavity, 2 runs. band: search band from 2.3 '
                    f'to 0.9 um with {_N_RESONANCES} resonances per shift returns every closed-form resonance once '
                    f'(relative {_OMEGA_TOLERANCE:g}) without a warning. follow: the length swept over '
                    f'{_FOLLOW_CELLS_X} cells at a height of {_FOLLOW_CELLS_Y}, follow_resonance 3 = the (1, 2) mode, '
                    'which others cross: at every value the row followed_row has its closed-form frequency (relative '
                    f'{_OMEGA_TOLERANCE:g}) and at least {_LEAST_FOLLOWED_SHARE:g} of the field followed before, and '
                    'its number changes. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: cpu_specs(_band_follow_specs()),
        check=_check_band_follow),
    SelfTestCase(
        name='em_q_floor',
        label='EM FDFD: quality factor beyond the accuracy of the solve',
        description='The ez cavity of em_fdfd_eigenfrequency_pec_cavity on 26 x 16 cells (3 runs) without loss, with '
                    'sigma_e 1e-6 S/m (Q ~ 1e10) and 1e-13 S/m (Q ~ 1e17). Without loss every q_factor is inf; the '
                    'first loss gives the closed-form Q to 1e-3 and no bound; the second lies beyond float64: every '
                    'row is a lower bound (lower_bounds, last column q_limit) between 1e12 and the closed-form Q. '
                    'resonance_extras.azimuthal_content of sin(2 pi r) (2 cos 5 phi + exp(3j phi)) gives m = 5, share '
                    '2/3, 2 radial maxima. error = number of failed sub-checks, tolerance 0.',
        specs=_floor_specs,
        check=_check_floor),
    SelfTestCase(
        name='em_resonance_filter_device_storage',
        label='Eigen layer: device storage of the resonance filter and the sparse mass',
        description=f'GPU (eigenfrequency directly, no model run): a random symmetric {_STORAGE_N}-unknown pencil of '
                    'one FEM-like pattern, real (A, M real symmetric) and complex (complex symmetric), with a real '
                    f'symmetric energy matrix W, {_STORAGE_COLUMNS} random complex Ritz columns, window / region rows '
                    'and a complex row scale. The device _ResonanceFilter (solvers.device_matrices: real values '
                    'float64, symmetric storage lower triangle + diagonal measured by bilinear products, and full '
                    'storage; B uploaded by the filter and the solves\' shared copy) must give every measure (v^H B v, '
                    'v^H A v, v^T D A v, v^T D B v, energy, window and region sums) of the host filter to '
                    f'{_STORAGE_TOLERANCE:g} relative to its largest value; _PencilMass keeps a real mass float64 '
                    '(given as complex128 without imaginary part) and its host and device B v equal the complex128 '
                    'product to the same tolerance; a symmetric search refuses an unsymmetric B (ValueError). error = '
                    'number of failed sub-checks, tolerance 0. Written, not run.',
        specs=lambda: {},
        check=_check_filter_device_storage,
        max_wall_time=60.0,
        backends=('gpu',)),
)
