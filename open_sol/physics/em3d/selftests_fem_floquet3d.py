"""Self-tests of the periodic (Floquet) ports of the driven tetrahedral Nedelec solve (fem_floquet_ports3d): the
zero-order S matrix of an interface at oblique incidence and of a slab at normal incidence against the transfer-matrix
(Fresnel) reference for s and p, the build refusals, a lossless binary grating (energy balance for s, p and a Jones
incidence, the propagating order set and the grating equation), and em_fdfd_3d 'periodic_port' features in a
frequency_domain study on a slab."""
import math

import numpy as np

from ...core.constants import C0, EPS0, MU0, TETRAHEDRON_MESH
from ...model.schema import FREQUENCY_DOMAIN_STUDY, SelfTestCase
from ...model.selftest_helpers import failed_count_result
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

_WAVELENGTH = 1e-6
_OMEGA = 2.0 * math.pi * C0 / _WAVELENGTH
_CELL_FACES = {'x_lo': 'periodic', 'x_hi': 'periodic', 'y_lo': 'periodic', 'y_hi': 'periodic', 'z_lo': 'pmc',
               'z_hi': 'pmc'}

# ---- em3d_fem_floquet_fresnel (script level, CPU) ----
_FRESNEL_PERIOD = 0.4e-6          # x / y period [m]: only the (0, 0) order propagates in n = 1 and n = 1.5
_FRESNEL_CELLS_XY = 4
_FRESNEL_DZ = 0.0625e-6           # z step [m] (lambda / 10.7 in the glass)
_FRESNEL_LAYERS = ((1.0, 0.5e-6), (2.25, 0.5e-6))           # (eps_r, thickness) from z_lo: vacuum | glass
_FRESNEL_ANGLES = (30.0, 20.0)    # (theta, phi) [deg] of the incidence from z_lo (in vacuum)
_SLAB_LAYERS = ((1.0, 0.375e-6), (4.0, 0.25e-6), (1.0, 0.375e-6))   # from z_hi (the incident side) downward
_S_ATOL = 3e-2                    # max |S - S_reference| over the 4 x 4 zero-order matrix (degree 2)
_BALANCE_ATOL = 1e-8              # |sum |b|^2 - 1| per column (lossless interior: exact to round-off)
_SMALL_LOSS_RTOL = 5e-2           # absorption of the slightly lossy cell: first order in the loss, 0.1 um P2 cells
_RECORD_ATOL = 1e-12              # recorded (0, 0) amplitudes vs the S columns (the same projection)


def _cell_physics(periods, cells_xy, z_edges, eps_of, faces=None):
    """FEMPhysics3D (degree 2, host SuperLU) of a Kuhn cell periods (Lx, Ly) [m] with cells_xy (nx, ny) cells and the z
    edge coordinates z_edges [m]; eps_of(centroids) -> eps_r (n_elements,) complex isotropic, mu_r 1; faces default
    x / y periodic, z pmc (the port faces)."""
    from ...fem.mesh3d import structured_box_mesh
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D

    mesh = structured_box_mesh(np.linspace(0.0, periods[0], cells_xy[0] + 1),
                               np.linspace(0.0, periods[1], cells_xy[1] + 1), np.asarray(z_edges, dtype=np.float64))
    eps_values = np.asarray(eps_of(mesh.centroids()), dtype=np.complex128)

    def materials(omega):
        count = mesh.n_elements
        return (np.repeat(eps_values[:, None], 3, axis=1), np.ones(count, dtype=np.complex128),
                np.zeros(count, dtype=bool))

    config = BoundaryConfig3D(dict(faces or _CELL_FACES))
    return FEMPhysics3D(mesh, config, materials=materials, element_order=2, wavelength=_WAVELENGTH)


def _layered_eps(layers, top_down=False):
    """eps_of(centroids) of a z stack [(eps_r, thickness)] starting at z = 0 (top_down: the list runs from the top)."""
    ordered = list(reversed(layers)) if top_down else list(layers)
    bounds = np.cumsum([0.0] + [thickness for _, thickness in ordered])
    values = np.array([eps for eps, _ in ordered], dtype=np.complex128)

    def eps_of(centroids):
        index = np.clip(np.searchsorted(bounds, centroids[:, 2], side='right') - 1, 0, len(values) - 1)
        return values[index]
    return eps_of


def _z_edges(total, step):
    return np.linspace(0.0, total, int(round(total / step)) + 1)


def stack_s_matrix(layers, transverse_k, omega, polarization) -> np.ndarray:
    """2 x 2 power-wave S [port 1, port 2] of a stack of isotropic layers [(eps_r, thickness [m])] from port 1 (at the
    start of the first layer) to port 2 (end of the last), plane waves of transverse wavenumber transverse_k [rad/m]
    in polarisation 's' / 'p', exp(+j omega t): transmission-line ABCD of every layer on the transverse E / H with the
    admittances Y_s = kz / (omega mu0), Y_p = omega eps0 eps_r / kz (fem_floquet_ports3d header), the end layers
    giving the (real: propagating) port impedances. One interface: S11 = (Y1 - Y2) / (Y1 + Y2) e^{-2 j kz1 d1}
    (Fresnel, transverse E)."""
    abcd = np.eye(2, dtype=np.complex128)
    admittances = []
    for eps_r, thickness in layers:
        k = omega / C0 * math.sqrt(eps_r)
        kz = np.sqrt(complex(k ** 2 - transverse_k ** 2))
        kz = kz if kz.imag <= 0.0 else -kz
        y = kz / (omega * MU0) if polarization == 's' else omega * EPS0 * eps_r / kz
        admittances.append(y)
        phase = kz * thickness
        abcd = abcd @ np.array([[np.cos(phase), 1j * np.sin(phase) / y], [1j * y * np.sin(phase), np.cos(phase)]])
    z1, z2 = 1.0 / admittances[0], 1.0 / admittances[-1]
    a, b, c, d = abcd.ravel()
    delta = a * z2 + b + c * z1 * z2 + d * z1
    s21 = 2.0 * np.sqrt(z1 * z2) / delta   # reciprocal stack: AD - BC = 1
    return np.array([[(a * z2 + b - c * z1 * z2 - d * z1) / delta, s21],
                     [s21, (-a * z2 + b - c * z1 * z2 + d * z1) / delta]])


def _reference_s(layers, transverse_k, omega) -> np.ndarray:
    """4 x 4 zero-order S over (port 1 s, port 1 p, port 2 s, port 2 p) of stack_s_matrix (no polarisation coupling)."""
    result = np.zeros((4, 4), dtype=np.complex128)
    for polarization, name in enumerate(('s', 'p')):
        block = stack_s_matrix(layers, transverse_k, omega, name)
        for row in range(2):
            for column in range(2):
                result[2 * row + polarization, 2 * column + polarization] = block[row, column]
    return result


def _column_totals(ports, solve, weights_by_column) -> np.ndarray:
    """(n,) sum of |b|^2 over every port's propagating orders for each incidence [(label, weight)] combination."""
    totals = np.zeros(len(weights_by_column))
    for port in ports:
        record = port.records[float(solve.omega)]
        alive = record.orders.propagating
        for index, weights in enumerate(weights_by_column):
            amplitude = sum(weight * record.amplitudes[record.labels.index(label)] for label, weight in weights)
            totals[index] += float(np.sum(np.abs(amplitude[alive]) ** 2))
    return totals


def _record_all(physics, ports, solve) -> None:
    for port in ports:
        port.record(physics, solve)


def _power_balance(ports, solve) -> float:
    """max over the excitation columns of |sum over every port's propagating orders of |b|^2 - 1|."""
    columns = [[(label, 1.0)] for port in ports for label in port.excitation_labels()]
    return float(np.max(np.abs(_column_totals(ports, solve, columns) - 1.0)))


def _record_mismatch(ports, solve) -> float:
    """max |recorded (0, 0) amplitude - S entry| over every port and excitation column."""
    s = np.asarray(solve.scattering.s)
    labels = list(solve.scattering.labels)
    worst = 0.0
    for port in ports:
        record = port.records[float(solve.omega)]
        for polarization, row_label in enumerate(port.excitation_labels()):
            row = labels.index(row_label)
            for column, column_label in enumerate(labels):
                recorded = record.amplitudes[record.labels.index(column_label), record.orders.zero, polarization]
                worst = max(worst, abs(recorded - s[row, column]))
    return worst


def _fresnel_run():
    """(S error, balance error, record mismatch, S, reference) of the oblique vacuum | glass interface, incidence from
    z_lo at _FRESNEL_ANGLES."""
    from .fem_floquet_ports3d import FloquetPort3D

    total = sum(thickness for _, thickness in _FRESNEL_LAYERS)
    physics = _cell_physics((_FRESNEL_PERIOD,) * 2, (_FRESNEL_CELLS_XY,) * 2, _z_edges(total, _FRESNEL_DZ),
                            _layered_eps(_FRESNEL_LAYERS))
    ports = [FloquetPort3D('bottom', 'z_lo', incident=True, angles=_FRESNEL_ANGLES), FloquetPort3D('top', 'z_hi')]
    for port in ports:
        physics.add_boundary_term(port)
    solve = physics.solve_driven(_OMEGA)
    _record_all(physics, ports, solve)
    transverse = _OMEGA / C0 * math.sqrt(_FRESNEL_LAYERS[0][0]) * math.sin(math.radians(_FRESNEL_ANGLES[0]))
    reference = _reference_s(_FRESNEL_LAYERS, transverse, _OMEGA)
    s = np.asarray(solve.scattering.s)
    return (float(np.max(np.abs(s - reference))), _power_balance(ports, solve), _record_mismatch(ports, solve), s,
            reference)


def _slab_run():
    """(S error, balance error, S, reference) of a vacuum | eps 4 | vacuum slab at normal incidence from z_hi, the
    incident port without angles (the fixed Bloch wave vector 0 of the boundary config: model role
    incident_fixed_k)."""
    from .fem_floquet_ports3d import FloquetPort3D

    total = sum(thickness for _, thickness in _SLAB_LAYERS)
    physics = _cell_physics((_FRESNEL_PERIOD,) * 2, (_FRESNEL_CELLS_XY,) * 2, _z_edges(total, _FRESNEL_DZ),
                            _layered_eps(_SLAB_LAYERS, top_down=True))
    ports = [FloquetPort3D('top', 'z_hi', incident=True), FloquetPort3D('bottom', 'z_lo')]
    for port in ports:
        physics.add_boundary_term(port)
    solve = physics.solve_driven(_OMEGA)
    _record_all(physics, ports, solve)
    reference = _reference_s(_SLAB_LAYERS, 0.0, _OMEGA)
    s = np.asarray(solve.scattering.s)
    return float(np.max(np.abs(s - reference))), _power_balance(ports, solve), s, reference


def _refused(build) -> float:
    """0 when building the physics and solving raises ValueError, else 1."""
    try:
        build().solve_driven(_OMEGA)
    except ValueError:
        return 0.0
    return 1.0


def _refusal_checks() -> dict:
    """Small cells: x faces not periodic, a pec port face, a port face over two media, a lossy port medium, two
    incident ports asking for different Bloch wave vectors."""
    from .fem_floquet_ports3d import FloquetPort3D

    edges = _z_edges(0.4e-6, 0.1e-6)
    period = (_FRESNEL_PERIOD,) * 2

    def build(faces=None, eps_of=None, ports=(('p', 'z_lo', (10.0, 0.0)),)):
        physics = _cell_physics(period, (2, 2), edges, eps_of or (lambda centroids: np.ones(len(centroids))),
                                faces=faces)
        for label, face, angles in ports:
            physics.add_boundary_term(FloquetPort3D(label, face, incident=angles is not None, angles=angles))
        return physics

    def split(centroids):
        return np.where(centroids[:, 0] < 0.5 * _FRESNEL_PERIOD, 1.0, 2.0)

    def lossy(centroids):
        return np.full(len(centroids), 2.0 - 0.1j)

    return {
        'refuse_x_not_periodic': (_refused(lambda: build(faces=dict(_CELL_FACES, x_lo='pec', x_hi='pec'))), 0.5),
        'refuse_pec_port_face': (_refused(lambda: build(faces=dict(_CELL_FACES, z_lo='pec'))), 0.5),
        'refuse_mixed_port_medium': (_refused(lambda: build(eps_of=split)), 0.5),
        'refuse_lossy_port_medium': (_refused(lambda: build(eps_of=lossy)), 0.5),
        'refuse_two_incidences': (_refused(lambda: build(ports=(('a', 'z_lo', (10.0, 0.0)),
                                                                ('b', 'z_hi', (20.0, 0.0))))), 0.5)}


def _small_loss_checks() -> dict:
    """A cell filled with eps 2 - 1e-3 j (below SMALL_LOSS) between one port and a pmc end, theta 10 deg in it: the port
    warns once and takes eps_r 2; 1 - |b|^2 for s = the first-order absorption of the standing wave, 4 alpha L (1 +
    sin(2 kz L) / (2 kz L)) with alpha = k0^2 Im / (2 kz)."""
    from .fem_floquet_ports3d import FloquetPort3D

    length, eps_real, eps_loss, theta = 0.4e-6, 2.0, 1e-3, 10.0
    physics = _cell_physics((_FRESNEL_PERIOD,) * 2, (2, 2), _z_edges(length, 0.1e-6),
                            lambda centroids: np.full(len(centroids), eps_real - 1j * eps_loss))
    port = FloquetPort3D('p', 'z_lo', incident=True, angles=(theta, 0.0))
    physics.add_boundary_term(port)
    solve = physics.solve_driven(_OMEGA)
    column = np.asarray(solve.scattering.s)[:, list(solve.scattering.labels).index('p:s')]
    k0 = _OMEGA / C0
    kz = k0 * math.sqrt(eps_real) * math.cos(math.radians(theta))
    phase = 2.0 * kz * length
    absorbed = 4.0 * k0 ** 2 * eps_loss / (2.0 * kz) * length * (1.0 + math.sin(phase) / phase)
    return {'small_loss_absorption': (abs((1.0 - float(np.sum(np.abs(column) ** 2))) / absorbed - 1.0),
                                      _SMALL_LOSS_RTOL),
            'small_loss_warns_once': (abs(len(port.warnings) - 1), 0.5),
            'small_loss_real_medium': (abs(port.orders.eps_r - eps_real), 1e-12)}


def _override_checks() -> dict:
    """The refused lossy port medium eps 2 - 0.1 j with physics.model_check 'warning': the port takes the real part 2:
    kx = k0 sqrt(2) sin(theta) of its incidence, and reports once, however often it reads its medium."""
    from ...core.model_check import WARNING, ModelCheck
    from .fem_floquet_ports3d import FloquetPort3D

    physics = _cell_physics((_FRESNEL_PERIOD,) * 2, (2, 2), _z_edges(0.4e-6, 0.1e-6),
                            lambda centroids: np.full(len(centroids), 2.0 - 0.1j))
    reports = []
    physics.model_check = ModelCheck(WARNING, report=reports.append)
    port = FloquetPort3D('p', 'z_lo', incident=True, angles=(10.0, 0.0))
    physics.add_boundary_term(port)
    expected = _OMEGA / C0 * math.sqrt(2.0) * math.sin(math.radians(10.0))
    kx = [port.bloch_k(physics, _OMEGA)[0] for _ in range(2)]
    return {'override_real_medium': (max(abs(value / expected - 1.0) for value in kx), 1e-12),
            'override_reports_once': (abs(len(reports) - 1), 0.5)}


def _check_fresnel(_):
    """Interface and slab S against stack_s_matrix (_S_ATOL), power balance (_BALANCE_ATOL), records vs S
    (_RECORD_ATOL), the refusals and an overridden one, the slightly lossy port medium."""
    interface_error, interface_balance, mismatch, s, reference = _fresnel_run()
    slab_error, slab_balance, slab_s, slab_reference = _slab_run()
    checks = {'interface_s': (interface_error, _S_ATOL), 'interface_balance': (interface_balance, _BALANCE_ATOL),
              'records_match_s': (mismatch, _RECORD_ATOL), 'slab_s': (slab_error, _S_ATOL),
              'slab_balance': (slab_balance, _BALANCE_ATOL)}
    checks.update(_refusal_checks())
    checks.update(_override_checks())
    checks.update(_small_loss_checks())
    return failed_count_result(checks, {
        'interface_s': [[str(value) for value in row] for row in s],
        'interface_reference': [[str(value) for value in row] for row in reference],
        'slab_s': [[str(value) for value in row] for row in slab_s],
        'slab_reference': [[str(value) for value in row] for row in slab_reference]})


# ---- em3d_fem_floquet_grating (script level, CPU) ----
_GRATING_PERIODS = (1.6e-6, 0.4e-6)   # (Lx, Ly) [m]: orders m -1..1 propagate in the cover, -2..2 in the substrate
_GRATING_DX = 0.1e-6
_GRATING_HEIGHT = 1.2e-6              # the omitted evanescent orders reflect losslessly: no check needs more room
_SUBSTRATE = (2.25, 0.4e-6)           # eps_r, top z [m] (z_lo port in it)
_RIDGE = (2.25, 0.4e-6, 1.2e-6, 0.4e-6, 0.7e-6)   # eps_r, x0, x1, z0, z1 [m] of the binary grating ridge
_LOSSY_EPS = (2.25 - 0.2j, 0.1e-6, 0.3e-6)        # eps_r, z0, z1 [m] of the lossy layer inside a small vacuum cell
_GRATING_ANGLES = (10.0, 30.0)        # (theta, phi) [deg] incidence from z_hi (vacuum cover)
_JONES = (1.0, 1.0, 90.0)             # circular: |a_s| = |a_p|, p phase 90 deg
_DIRECTION_ATOL = 1e-9                # grating equation: |n_out sin(theta) (cos phi, sin phi) - expected| [1]
_ORDER_FLOOR = 1e-3                   # transmitted (+-1, 0) efficiencies above this (a working grating)


def _grating_eps(centroids):
    eps_s, top = _SUBSTRATE
    ridge_eps, x0, x1, z0, z1 = _RIDGE
    x, z = centroids[:, 0], centroids[:, 2]
    values = np.where(z < top, eps_s, 1.0)
    return np.where((x > x0) & (x < x1) & (z > z0) & (z < z1), ridge_eps, values)


def _grating_solve():
    """(ports [top incident, bottom], solve) of the binary grating at _OMEGA, records made."""
    from .fem_floquet_ports3d import FloquetPort3D

    cells = tuple(int(round(period / _GRATING_DX)) for period in _GRATING_PERIODS)
    physics = _cell_physics(_GRATING_PERIODS, cells, _z_edges(_GRATING_HEIGHT, _GRATING_DX), _grating_eps)
    ports = [FloquetPort3D('top', 'z_hi', incident=True, angles=_GRATING_ANGLES), FloquetPort3D('bottom', 'z_lo')]
    for port in ports:
        physics.add_boundary_term(port)
    solve = physics.solve_driven(_OMEGA)
    _record_all(physics, ports, solve)
    return ports, solve


def _lossy_loss() -> float:
    """1 - sum of |b|^2 over both ports for s incidence on a small vacuum cell (the refusal cell) holding the
    _LOSSY_EPS layer: the energy accounting sees interior absorption (only (0, 0) propagates; the solve is tiny)."""
    from .fem_floquet_ports3d import FloquetPort3D

    eps, z0, z1 = _LOSSY_EPS

    def eps_of(centroids):
        z = centroids[:, 2]
        return np.where((z > z0) & (z < z1), eps, 1.0 + 0.0j)

    physics = _cell_physics((_FRESNEL_PERIOD,) * 2, (2, 2), _z_edges(0.4e-6, 0.1e-6), eps_of)
    ports = [FloquetPort3D('bottom', 'z_lo', incident=True, angles=_GRATING_ANGLES), FloquetPort3D('top', 'z_hi')]
    for port in ports:
        physics.add_boundary_term(port)
    solve = physics.solve_driven(_OMEGA)
    _record_all(physics, ports, solve)
    return 1.0 - float(_column_totals(ports, solve, [[(ports[0].excitation_labels()[0], 1.0)]])[0])


def _expected_orders(n_medium) -> set:
    """Propagating (m, n) in a medium of index n_medium from the grating equation (independent of the port code)."""
    theta, phi = (math.radians(value) for value in _GRATING_ANGLES)
    base = (math.sin(theta) * math.cos(phi), math.sin(theta) * math.sin(phi))   # cover index 1
    result = set()
    for m in range(-10, 11):
        for n in range(-10, 11):
            sx = base[0] + m * _WAVELENGTH / _GRATING_PERIODS[0]
            sy = base[1] + n * _WAVELENGTH / _GRATING_PERIODS[1]
            if math.hypot(sx, sy) < n_medium:
                result.add((m, n))
    return result


def _direction_error(record) -> float:
    """max |n sin(theta_out) (cos phi_out, sin phi_out) - (sin theta cos phi + m lambda / Lx, sin theta sin phi + n
    lambda / Ly)| over the propagating orders of a record (n the port medium index)."""
    theta_out, phi_out = record.orders.directions()
    n_medium = math.sqrt(record.orders.eps_r * record.orders.mu_r)
    theta, phi = (math.radians(value) for value in _GRATING_ANGLES)
    worst = 0.0
    for row in np.flatnonzero(record.orders.propagating):
        m, n = int(record.orders.m[row]), int(record.orders.n[row])
        polar, azimuth = math.radians(theta_out[row]), math.radians(phi_out[row])
        measured = n_medium * math.sin(polar) * np.array([math.cos(azimuth), math.sin(azimuth)])
        expected = np.array([math.sin(theta) * math.cos(phi) + m * _WAVELENGTH / _GRATING_PERIODS[0],
                             math.sin(theta) * math.sin(phi) + n * _WAVELENGTH / _GRATING_PERIODS[1]])
        worst = max(worst, float(np.max(np.abs(measured - expected))))
    return worst


def _check_grating(_):
    """Lossless grating: total |b|^2 = 1 for s, p and the circular Jones incidence; propagating order sets and
    directions from the grating equation; transmitted (+-1, 0) efficiencies above _ORDER_FLOOR for s; a lossy layer
    (small vacuum cell): loss 1 - total above _ORDER_FLOOR."""
    from .fem_floquet_ports3d import jones_amplitudes

    ports, solve = _grating_solve()
    label_s, label_p = ports[0].excitation_labels()
    a_s, a_p = jones_amplitudes(*_JONES)
    incidences = {'s': [(label_s, 1.0)], 'p': [(label_p, 1.0)], 'jones': [(label_s, a_s), (label_p, a_p)]}
    totals = _column_totals(ports, solve, list(incidences.values()))
    top, bottom = (port.records[float(solve.omega)] for port in ports)
    sets = {name: {(int(m), int(n)) for m, n, alive in zip(record.orders.m, record.orders.n,
                                                            record.orders.propagating) if alive}
            for name, record in (('top', top), ('bottom', bottom))}
    expected = {'top': _expected_orders(1.0), 'bottom': _expected_orders(math.sqrt(_SUBSTRATE[0]))}
    column = bottom.labels.index(label_s)
    first_orders = [float(np.sum(np.abs(bottom.amplitudes[column, bottom.orders.index(m, 0)]) ** 2))
                    if bottom.orders.index(m, 0) >= 0 else 0.0 for m in (-1, 1)]
    loss = _lossy_loss()
    checks = {f'balance_{name}': (abs(float(total) - 1.0), _BALANCE_ATOL)
              for name, total in zip(incidences, totals)}
    checks.update({
        'cover_orders': (0.0 if sets['top'] == expected['top'] else 1.0, 0.5),
        'substrate_orders': (0.0 if sets['bottom'] == expected['bottom'] else 1.0, 0.5),
        'cover_directions': (_direction_error(top), _DIRECTION_ATOL),
        'substrate_directions': (_direction_error(bottom), _DIRECTION_ATOL),
        'first_orders_diffract': (0.0 if min(first_orders) > _ORDER_FLOOR else 1.0, 0.5),
        'lossy_absorbs': (0.0 if loss > _ORDER_FLOOR else 1.0, 0.5)})
    return failed_count_result(checks, {
        'orders': {name: sorted(values) for name, values in sets.items()},
        'expected_orders': {name: sorted(values) for name, values in expected.items()},
        'totals': totals.tolist(), 'transmitted_first_orders_s': first_orders, 'lossy_loss_s': loss,
        'unknowns': solve.info['unknowns']})


# ---- em3d_fem_floquet_model (model layer, CPU) ----
_MODEL_PERIOD = 0.4e-6
_MODEL_HEIGHT = 0.6e-6                       # a uniform slab couples no higher order: 0.2 um vacuum per side is enough
_MODEL_DX = 0.05e-6
_MODEL_SLAB = (4.0, 0.2e-6, 0.4e-6)          # eps_r, z0, z1 [m]
_MODEL_ANGLES = (25.0, 40.0)                 # (theta, phi) [deg] from z_hi (vacuum)
_MODEL_WAVELENGTHS = (0.95e-6, 1.05e-6)      # two: the sweep (per-wavelength refresh, series order) is exercised
_EFFICIENCY_ATOL = 2e-2                      # |eff - |S_reference|^2| (degree 2 at lambda_slab / 10)
_LOSS_ATOL = 1e-8


def _model_specs():
    """em_fdfd_3d frequency_domain on a builtin tetrahedra cell (x / y periodic, 0.4 um, dx 50 nm): an eps 4 slab between
    an incident periodic_port on z_hi (theta 25, phi 40, Jones report) and a receiving one on z_lo; cpu backend."""
    eps, z0, z1 = _MODEL_SLAB
    settings = {'bc_x_lo': 'periodic', 'bc_x_hi': 'periodic', 'bc_y_lo': 'periodic', 'bc_y_hi': 'periodic',
                'bc_z_lo': 'pmc', 'bc_z_hi': 'pmc', 'wavelength': _WAVELENGTH, 'discretization': 'quadratic'}
    theta, phi = _MODEL_ANGLES
    features = [FeatureSpec('top', 'periodic_port', params={'face': 'z_hi', 'role': 'incident', 'theta': theta,
                                                            'phi': phi, 'polarization': 'jones', 'jones_s': 1.0,
                                                            'jones_p': 1.0, 'jones_phase': 90.0}),
                FeatureSpec('bottom', 'periodic_port', params={'face': 'z_lo', 'role': 'receiving'})]
    return {'run': ModelSpec(
        title='Self-test: em_fdfd_3d periodic ports on a slab at oblique incidence (tetrahedra)',
        domain=DomainSpec(size_x=_MODEL_PERIOD, size_y=_MODEL_PERIOD, size_z=_MODEL_HEIGHT),
        geometry=[GeometrySpec('slab', 'box', {'x0': 0.0, 'y0': 0.0, 'z0': z0, 'x1': _MODEL_PERIOD,
                                               'y1': _MODEL_PERIOD, 'z1': z1})],
        materials=[MaterialSpec('vacuum', properties={'eps_r': 1.0}, selection=['all']),
                   MaterialSpec('film', properties={'eps_r': eps}, selection=['slab'])],
        physics=[PhysicsSpec('em', 'em_fdfd_3d', settings=settings, features=features)],
        mesh=MeshSpec(kind=TETRAHEDRON_MESH, mode='uniform', dx=_MODEL_DX, mesher='builtin'),
        solver_defaults=SolverDefaultsSpec(backend='cpu'),
        study=StudySpec(type=FREQUENCY_DOMAIN_STUDY, settings={'wavelengths': list(_MODEL_WAVELENGTHS)}))}


def _check_model(results_by_name):
    """Per wavelength and polarisation s / p: reflected (top) and transmitted (bottom) eff_<P>_x0_y0 vs |S11|^2 /
    |S21|^2 of stack_s_matrix (_EFFICIENCY_ATOL); loss_s / loss_p / loss_jones within _LOSS_ATOL of 0; the transmitted
    (0, 0) order leaves at theta 25 deg (vacuum on both sides)."""
    eps, z0, z1 = _MODEL_SLAB
    layers = ((1.0, _MODEL_HEIGHT - z1), (eps, z1 - z0), (1.0, z0))
    run = results_by_name['run']
    top, bottom = (run.result('em', name) for name in ('top', 'bottom'))
    wavelengths = np.asarray(top['wavelength'], dtype=np.float64)
    if wavelengths.shape != (len(_MODEL_WAVELENGTHS),) or not np.allclose(wavelengths, _MODEL_WAVELENGTHS):
        return failed_count_result({'wavelengths': (1.0, 0.5)}, {'wavelengths': wavelengths.tolist()})
    errors, losses = [], []
    for index, wavelength in enumerate(_MODEL_WAVELENGTHS):
        omega = 2.0 * math.pi * C0 / wavelength
        transverse = omega / C0 * math.sin(math.radians(_MODEL_ANGLES[0]))
        for name in ('s', 'p'):
            reference = np.abs(stack_s_matrix(layers, transverse, omega, name)) ** 2
            errors.append(abs(float(top['series'][f'eff_{name}_x0_y0'][index]) - reference[0, 0]))
            errors.append(abs(float(bottom['series'][f'eff_{name}_x0_y0'][index]) - reference[1, 0]))
        for name in ('s', 'p', 'jones'):
            losses.append(abs(float(top['series'][f'loss_{name}'][index])))
    angle = float(np.max(np.abs(np.asarray(bottom['series']['theta_x0_y0']) - _MODEL_ANGLES[0])))
    finite = all(math.isfinite(value) for value in errors + losses + [angle])
    return failed_count_result(
        {'efficiencies': (max(errors) if finite else math.inf, _EFFICIENCY_ATOL),
         'loss': (max(losses) if finite else math.inf, _LOSS_ATOL),
         'transmitted_angle': (angle if finite else math.inf, _DIRECTION_ATOL)},
        {'efficiency_errors': errors, 'losses': losses, 'orders_top': top['orders'], 'warnings': top['warnings']})


FEM_FLOQUET_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_floquet_fresnel',
        label='em3d FEM: periodic ports vs Fresnel (interface, slab)',
        description='CPU (script level, FEMPhysics3D.solve_driven with two FloquetPort3D on a 0.4 um x / y periodic '
                    'Kuhn cell, degree 2, host SuperLU general LU): vacuum | glass (eps 2.25) interface, 0.5 um each '
                    'side, incidence from z_lo at theta 30, phi 20 deg (only the (0, 0) order propagates): the 4 x 4 '
                    'zero-order S (s, p of both ports) within 3e-2 of the transmission-line (Fresnel) reference '
                    'with the port-plane phases, sum of |b|^2 over both ports = 1 within 1e-8 per '
                    'column (lossless: exact to round-off), the recorded orders equal to the S columns (1e-12); '
                    'vacuum | eps 4 (0.25 um) | vacuum slab at normal incidence from z_hi with a fixed Bloch k = 0 '
                    '(no angles): S within 3e-2 of the reference, balance 1e-8; refusals (ValueError) of non-periodic '
                    'x faces, a pec port face, a port face over two media, a lossy port medium and two incident ports '
                    'with different angles; the lossy port medium overridden (model_check warning): real part taken, '
                    'one report; a cell of eps 2 - 1e-3 j before a pmc end: one warning, port waves of '
                    'eps 2 and the absorbed share of the standing wave within 5 %. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_fresnel,
        max_wall_time=300.0),
    SelfTestCase(
        name='em3d_fem_floquet_grating',
        label='em3d FEM: periodic ports on a binary grating (orders, energy)',
        description='CPU (script level, degree 2, host SuperLU): a 1.6 x 0.4 x 1.2 um cell (dx 0.1 um), glass substrate '
                    '(z_lo port) and a 0.3 um glass ridge (duty 0.5) under vacuum (z_hi port, incidence theta 10, '
                    'phi 30 deg) at 1 um: sum of |b|^2 over every propagating order of both ports = 1 within 1e-8 for '
                    's, p and a circular Jones incidence (lossless: exact to round-off); the propagating order sets '
                    '(cover m -1..1, substrate m -2..2, n 0) and every direction n sin(theta) (cos phi, sin phi) from '
                    'the grating equation (1e-9); the transmitted (+-1, 0) orders above 1e-3 (s); a 0.4 um x / y '
                    'periodic vacuum cell (2 x 2 x 4 cells) holding a 0.2 um eps 2.25 - 0.2j layer, s incidence from '
                    'z_lo at the same angles: the loss 1 - total exceeds 1e-3. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_grating,
        heavy=True,   # one ~30k-unknown factorisation (estimate)
        max_wall_time=600.0),
    SelfTestCase(
        name='em3d_fem_floquet_model',
        label='em3d FEM: periodic_port features on a slab (model layer)',
        description="CPU (model layer: em_fdfd_3d frequency_domain on a builtin tetrahedra cell, 'periodic_port' "
                    'features, quadratic): a 0.4 um x / y periodic cell 0.6 um tall (dx 50 nm) with a 0.2 um eps 4 '
                    'slab between an incident port on z_hi (theta 25, phi 40 deg, polarization jones circular) and a '
                    'receiving one on z_lo at 0.95 / 1.05 um: reflected and transmitted eff_s_x0_y0 / '
                    'eff_p_x0_y0 within 2e-2 of the transmission-line reference, loss_s / loss_p / '
                    'loss_jones within 1e-8 of 0 and the transmitted (0, 0) order at theta 25 deg (1e-9). error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=_model_specs,
        check=_check_model,
        heavy=True,   # two ~30k-unknown factorisations (estimate)
        max_wall_time=900.0),
)
