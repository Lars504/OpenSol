"""Self-tests of the RF surface terms of the tetrahedral Nedelec path (fem_surface_terms3d; CPU, specs() empty,
check({}) on structured Kuhn meshes): lumped ports on a TEM parallel-plate line against the transmission-line S matrix (a
half-wave line shows the load reflection), a resistive sheet across the line against the thin-sheet formula with the
power balance, conductor walls of a rectangular waveguide (TE10 attenuation against alpha_c), the Q of a lossy-walled
cavity (eigen path, impedance frozen at the target) against Q_c of TE101, and the Touchstone writer / reader round
trip with the S -> Z -> S conversions."""
import cmath
import math

import numpy as np

from ...core.constants import C0, ETA0, LUMPED_PORT_SHEET, RESISTIVE_SHEET
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks

_ORDER = 2
# TEM parallel-plate line along x: plates z_lo / z_hi pec, sides y pmc, lumped ports on the x faces (pmc)
_LINE = (0.01, 0.002, 0.002)      # length, width (y), plate gap (z) [m]: Z_c = eta0 gap / width = eta0
_LINE_CELLS = (16, 2, 2)
_HALF_WAVE_K = math.pi / _LINE[0]  # beta l = pi: Z_in = Z_L
_GENERAL_K = 0.6 * math.pi / _LINE[0]
_S_TOLERANCE = 2e-2               # lumped-port S vs the transmission-line formula (dispersion, estimate)
_EXACT_TOLERANCE = 1e-8           # reciprocity, losslessness, power balance (linear-algebra identities)
_SHEET_RESISTANCE = 0.5 * ETA0    # full-section resistive sheet: |S11| = |S21| = 1/2, loss 1/2
# waveguide with lossy conductor walls (conductor region around a 20 x 10 mm guide, wall thickness 5 mm)
_GUIDE = (0.02, 0.01, 0.03)       # a (y), b (z), length (x) [m]
_WALL = 0.005
_GUIDE_CELL = 0.0025
_GUIDE_K = 2.0 * math.pi * 10e9 / C0
_GUIDE_SIGMA = 1e3                # S/m: alpha l ~ 0.12 (measurable from |S21|), R_s / eta0 ~ 1.7 %
_ALPHA_TOLERANCE = 5e-2           # relative, perturbation formula vs Leontovich FEM (estimate)
# cavity a x b x d with impedance walls on every (pmc) face
_CAVITY = (0.02, 0.01, 0.02)
_CAVITY_CELLS = (4, 2, 4)
_CAVITY_SIGMA = 1e5               # S/m: Q_c ~ 320
_Q_TOLERANCE = 5e-2               # relative (estimate)
_FREQUENCY_TOLERANCE = 2e-2
_TOUCHSTONE_TOLERANCE = 1e-10


# ---- builders ----
def _box_mesh(lengths, cells=None, edges=None):
    from ...fem.mesh3d import structured_box_mesh
    if edges is None:
        edges = [np.linspace(0.0, length, count + 1) for length, count in zip(lengths, cells)]
    return structured_box_mesh(*edges)


def _fem(mesh, faces, pec=None):
    """FEMPhysics3D (degree 2, vacuum) with BoundaryConfig3D faces and PEC elements where pec (bool per element)."""
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    count = mesh.n_elements
    eps = np.ones((count, 3), dtype=np.complex128)
    inverse_mu = np.ones(count, dtype=np.complex128)
    pec = np.zeros(count, dtype=bool) if pec is None else np.asarray(pec, dtype=bool)

    def materials(omega):
        return eps, inverse_mu, pec

    return FEMPhysics3D(mesh, BoundaryConfig3D(faces), materials=materials, element_order=_ORDER)


def _with_sheets(mesh, sheets):
    from dataclasses import replace

    from ...fem.sheets3d import sheet_faces
    return replace(mesh, sheets=sheet_faces(mesh, sheets))


def _line_fem(impedances, resistive=None):
    """(fem, ports) of the TEM line with lumped ports of impedances (Z1, Z2) on x_lo / x_hi (direction +z) and an
    optional resistive sheet (its Z_s) across the middle."""
    from ...fem.sheets3d import Sheet
    from .fem_surface_terms3d import LumpedPort3D, SurfaceImpedance3D
    length, width, gap = _LINE
    section = ((0.0, 0.0), (width, 0.0), (width, gap), (0.0, gap))   # (y, z): the plane axes of an x normal
    sheets = [Sheet('p1', LUMPED_PORT_SHEET, 0, 0.0, section), Sheet('p2', LUMPED_PORT_SHEET, 0, length, section)]
    if resistive is not None:
        sheets.append(Sheet('film', RESISTIVE_SHEET, 0, 0.5 * length, section))
    mesh = _with_sheets(_box_mesh(_LINE, _LINE_CELLS), sheets)
    fem = _fem(mesh, {'x_lo': 'pmc', 'x_hi': 'pmc', 'y_lo': 'pmc', 'y_hi': 'pmc', 'z_lo': 'pec', 'z_hi': 'pec'})
    ports = [fem.add_boundary_term(LumpedPort3D(label, label, 2, 1, impedance))
             for label, impedance in zip(('p1', 'p2'), impedances)]
    film = None
    if resistive is not None:
        film = fem.add_boundary_term(SurfaceImpedance3D('film', sheet='film', surface_impedance=resistive))
    return fem, ports, film


def _line_s(theta, characteristic, first, second) -> np.ndarray:
    """Power-wave S (real references first, second) of a lossless line of electrical length theta and impedance
    characteristic (ABCD -> S)."""
    a = d = math.cos(theta)
    b = 1j * characteristic * math.sin(theta)
    c = 1j * math.sin(theta) / characteristic
    delta = a * second + b + c * first * second + d * first
    root = math.sqrt(first * second)
    return np.array([[(a * second + b - c * first * second - d * first) / delta, 2.0 * (a * d - b * c) * root / delta],
                     [2.0 * root / delta, (-a * second + b - c * first * second + d * first) / delta]])


def _real_parts(matrix) -> dict:
    """JSON-able {'re': [[...]], 'im': [[...]]} of a complex matrix (case details hold real numbers only)."""
    matrix = np.asarray(matrix, dtype=np.complex128)
    return {'re': matrix.real.tolist(), 'im': matrix.imag.tolist()}


def _unitarity(s) -> float:
    return float(np.max(np.abs(s.conj().T @ s - np.eye(s.shape[0]))))


# ---- checks ----
def _check_lumped_line(_):
    """Half-wave line: S11 = (Z_L - Z0) / (Z_L + Z0); a 0.6 pi line: the full S against the transmission-line
    matrix; reciprocity, losslessness, Z_in from the recorded V / I."""
    from .fem_surface_terms3d import input_impedance
    checks = SubChecks()
    add = checks.add_bound
    characteristic = ETA0 * _LINE[2] / _LINE[1]
    source, load = 100.0, 300.0
    fem, ports, _ = _line_fem((source, load))
    solve = fem.solve_driven(_HALF_WAVE_K * C0)
    s = np.asarray(solve.scattering.s)
    add('half_wave_load_reflection', abs(s[0, 0] - (load - source) / (load + source)), _S_TOLERANCE)
    add('half_wave_reciprocity', abs(s[0, 1] - s[1, 0]), _EXACT_TOLERANCE)
    add('half_wave_lossless', _unitarity(s), _EXACT_TOLERANCE)
    impedances = solve.scattering.impedances
    add('reference_impedances', 0.0 if impedances is not None and np.allclose(impedances, [source, load]) else 1.0,
        0.0)
    ports[0].record(fem, solve)
    own = ports[0].excitation_labels()[0]
    omega = float(solve.omega)
    z_recorded = ports[0].voltages[omega][own] / ports[0].currents[omega][own]
    add('input_impedance_identity', abs(z_recorded / input_impedance(s[0, 0], source) - 1.0), 1e-9)
    first, second = 50.0, ETA0
    fem, _, _ = _line_fem((first, second))
    general = np.asarray(fem.solve_driven(_GENERAL_K * C0).scattering.s)
    expected = _line_s(_GENERAL_K * _LINE[0], characteristic, first, second)
    add('general_line_s', float(np.max(np.abs(general - expected))), _S_TOLERANCE)
    add('general_reciprocity', abs(general[0, 1] - general[1, 0]), _EXACT_TOLERANCE)
    return checks.result(half_wave_s=_real_parts(s), general_s=_real_parts(general),
                         expected_s=_real_parts(expected))


def _check_resistive_sheet(_):
    """Full-section sheet of Z_s = eta0 / 2 between matched lumped ports: S11 = -1/2 e^{-j k l}, S21 = 1/2 e^{-j k l},
    loss 1/2 W of the 1 W column, power balance to round-off."""
    checks = SubChecks()
    add = checks.add_bound
    characteristic = ETA0 * _LINE[2] / _LINE[1]
    k0 = _GENERAL_K
    fem, ports, film = _line_fem((characteristic, characteristic), resistive=_SHEET_RESISTANCE)
    solve = fem.solve_driven(k0 * C0)
    s = np.asarray(solve.scattering.s)
    phase = cmath.exp(-1j * k0 * _LINE[0])
    reflection = -ETA0 / (2.0 * _SHEET_RESISTANCE + ETA0)
    transmission = 2.0 * _SHEET_RESISTANCE / (2.0 * _SHEET_RESISTANCE + ETA0)
    add('reflection', abs(s[0, 0] - reflection * phase), _S_TOLERANCE)
    add('transmission', abs(s[1, 0] - transmission * phase), _S_TOLERANCE)
    film.record(fem, solve)
    loss = film.losses[float(solve.omega)][ports[0].excitation_labels()[0]]
    add('power_balance', abs(abs(s[0, 0]) ** 2 + abs(s[1, 0]) ** 2 + loss - 1.0), _EXACT_TOLERANCE)
    add('absorbed_half', abs(loss - (1.0 - reflection ** 2 - transmission ** 2)), _S_TOLERANCE)
    return checks.result(s=_real_parts(s), loss=loss)


def _check_waveguide_walls(_):
    """TE10 guide inside a conductor region (sigma = 1e3 S/m) between wave ports: alpha = -ln|S21| / l and alpha
    from the wall loss (1 W in: loss / (2 l) at small alpha l, here the exact 1 - |S21|^2 - |S11|^2 form) against
    the perturbation formula alpha_c = R_s (2 b pi^2 + a^3 k^2) / (a^3 b beta k eta0); power balance to round-off."""
    from .fem_ports3d import WavePort3D
    from .fem_surface_terms3d import SurfaceImpedance3D, conductor_surface_impedance
    checks = SubChecks()
    add = checks.add_bound
    a, b, length = _GUIDE
    edges = [np.arange(0.0, length + 0.5 * _GUIDE_CELL, _GUIDE_CELL),
             np.arange(0.0, a + 2.0 * _WALL + 0.5 * _GUIDE_CELL, _GUIDE_CELL),
             np.arange(0.0, b + 2.0 * _WALL + 0.5 * _GUIDE_CELL, _GUIDE_CELL)]
    mesh = _box_mesh(None, edges=edges)
    centroids = mesh.centroids()
    wall = ((centroids[:, 1] < _WALL) | (centroids[:, 1] > _WALL + a)
            | (centroids[:, 2] < _WALL) | (centroids[:, 2] > _WALL + b))
    fem = _fem(mesh, {'x_lo': 'pmc', 'x_hi': 'pmc', 'y_lo': 'pec', 'y_hi': 'pec', 'z_lo': 'pec', 'z_hi': 'pec'},
               pec=wall)
    line = ((_WALL + 0.5 * a, _WALL), (_WALL + 0.5 * a, _WALL + b))
    for label, face in (('port1', 'x_lo'), ('port2', 'x_hi')):
        fem.add_boundary_term(WavePort3D(label, face, impedance='power_voltage', line=line))
    walls = fem.add_boundary_term(SurfaceImpedance3D('walls', member=wall, conductivity=_GUIDE_SIGMA))
    omega = _GUIDE_K * C0
    solve = fem.solve_driven(omega)
    s = np.asarray(solve.scattering.s)
    walls.record(fem, solve)
    loss = walls.losses[float(solve.omega)][solve.scattering.labels[0]]
    resistance = conductor_surface_impedance(omega, _GUIDE_SIGMA).real
    beta = math.sqrt(_GUIDE_K ** 2 - (math.pi / a) ** 2)
    alpha = resistance * (2.0 * b * math.pi ** 2 + a ** 3 * _GUIDE_K ** 2) / (a ** 3 * b * beta * _GUIDE_K * ETA0)
    measured = -math.log(abs(s[1, 0])) / length
    from_loss = -math.log(1.0 - loss) / (2.0 * length)   # loss of 1 W through a matched guide: 1 - e^{-2 alpha l}
    add('alpha_from_s21', abs(measured / alpha - 1.0), _ALPHA_TOLERANCE)
    add('alpha_from_loss', abs(from_loss / alpha - 1.0), _ALPHA_TOLERANCE)
    add('power_balance', abs(abs(s[0, 0]) ** 2 + abs(s[1, 0]) ** 2 + loss - 1.0), 1e-6)
    return checks.result(alpha=alpha, alpha_s21=measured, alpha_loss=from_loss, s=_real_parts(s))


def _check_cavity_q(_):
    """TE101 of an a x b x d cavity with impedance walls (sigma = 1e5 S/m) on all six pmc faces, eigen path: Q vs
    Q_c = (k a d)^3 b eta0 / (2 pi^2 R_s) / (2 a^3 b + 2 b d^3 + a^3 d + a d^3), frequency vs f101."""
    from .fem_surface_terms3d import SurfaceImpedance3D, conductor_surface_impedance
    checks = SubChecks()
    add = checks.add_bound
    a, b, d = _CAVITY
    k = math.pi * math.sqrt(1.0 / a ** 2 + 1.0 / d ** 2)
    mesh = _box_mesh(_CAVITY, _CAVITY_CELLS)
    faces = {face: 'pmc' for face in ('x_lo', 'x_hi', 'y_lo', 'y_hi', 'z_lo', 'z_hi')}
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    fem = FEMPhysics3D(mesh, BoundaryConfig3D(faces), element_order=_ORDER, wavelength=2.0 * math.pi / (0.99 * k))
    fem.add_boundary_term(SurfaceImpedance3D('walls', outer_faces=tuple(faces), conductivity=_CAVITY_SIGMA))
    solve = fem.solve_eigenfrequencies(1)
    resonance = solve.resonances[0]
    resistance = conductor_surface_impedance(k * C0, _CAVITY_SIGMA).real
    expected_q = ((k * a * d) ** 3 * b * ETA0 / (2.0 * math.pi ** 2 * resistance)
                  / (2.0 * a ** 3 * b + 2.0 * b * d ** 3 + a ** 3 * d + a * d ** 3))
    frequency = complex(resonance.omega).real / (2.0 * math.pi)
    add('q_factor', abs(resonance.q_factor / expected_q - 1.0), _Q_TOLERANCE)
    add('frequency', abs(frequency / (k * C0 / (2.0 * math.pi)) - 1.0), _FREQUENCY_TOLERANCE)
    return checks.result(q=float(resonance.q_factor), expected_q=expected_q, frequency=frequency)


def _check_touchstone(_):
    """Touchstone 2.0 (3 ports, differing references; RI / MA / DB) and 1.0 (2 ports) written and parsed back; S ->
    Z -> S and a renormalisation round trip; refusals (1.0 with differing references, complex references)."""
    import tempfile
    from pathlib import Path

    from ...core.touchstone import (parse_touchstone, read_touchstone, renormalize, s_to_y, s_to_z, touchstone_text,
                                    write_touchstone, z_to_s)
    from ...model.selftest_helpers import raises
    checks = SubChecks()
    add = checks.add_bound
    rng = np.random.default_rng(5)
    frequencies = np.array([1e9, 1.5e9, 2.25e9])
    s3 = 0.4 * (rng.normal(size=(3, 3, 3)) + 1j * rng.normal(size=(3, 3, 3)))
    references = np.array([50.0, 75.0, 25.0])
    for data_format in ('RI', 'MA', 'DB'):
        parsed = parse_touchstone(touchstone_text(frequencies, s3, references, version='2.0', data_format=data_format,
                                                  frequency_unit='MHz', comments=['round trip']))
        add(f's3p_{data_format}', float(np.max(np.abs(parsed.s - s3))) + float(np.max(np.abs(parsed.references
                                                                                          - references))),
            _TOUCHSTONE_TOLERANCE)
        add(f's3p_{data_format}_frequency', float(np.max(np.abs(parsed.frequencies / frequencies - 1.0))),
            _TOUCHSTONE_TOLERANCE)
    s2 = s3[:, :2, :2]
    with tempfile.TemporaryDirectory(prefix='open_sol_touchstone_') as folder:
        path = write_touchstone(Path(folder) / 'line.s2p', frequencies, s2, 50.0, version='1.0')
        back = read_touchstone(path)
    add('s2p_v1', float(np.max(np.abs(back.s - s2))), _TOUCHSTONE_TOLERANCE)
    z = s_to_z(s3, references)
    add('z_round_trip', float(np.max(np.abs(z_to_s(z, references) - s3))), 1e-10)
    add('y_inverse', float(np.max(np.abs(np.einsum('fij,fjk->fik', s_to_y(s3, references), z) - np.eye(3)))), 1e-9)
    add('renormalize_round_trip', float(np.max(np.abs(renormalize(renormalize(s3, references, 50.0), 50.0, references)
                                                      - s3))), 1e-10)
    refused = raises(lambda: touchstone_text(frequencies, s3, references, version='1.0'))
    refused &= raises(lambda: touchstone_text(frequencies, s2, [50.0, 50.0 + 1.0j]))
    add('refusals', 0.0 if refused else 1.0, 0.0)
    return checks.result()


FEM_SURFACE_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_lumped_ports_line',
        label='em3d FEM: lumped ports on a parallel-plate line',
        description='CPU: TEM parallel-plate line (10 x 2 x 2 mm, plates pec, sides pmc, 16 x 2 x 2 Kuhn cells) with '
                    'lumped ports filling the x faces: at beta l = pi S11 = (Z_L - Z0) / (Z_L + Z0) (Z0 100, Z_L 300 '
                    f'ohm) within {_S_TOLERANCE:g}; at beta l = 0.6 pi the S matrix (50 ohm / eta0) equals the '
                    f'transmission-line ABCD -> S within {_S_TOLERANCE:g}; reciprocity and losslessness '
                    f'{_EXACT_TOLERANCE:g}; ScatteringResult3D.impedances = Z0; Z_in = V / I of the recorded port. '
                    'Tolerances are estimates, not yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_lumped_line,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_resistive_sheet',
        label='em3d FEM: resistive sheet across a parallel-plate line',
        description='CPU: the TEM line between matched lumped ports with a full-section resistive sheet Z_s = eta0 / '
                    '2 (sheet_kind resistive) in the middle: S11 = -1/2 e^{-j k l}, S21 = 1/2 e^{-j k l} within '
                    f'{_S_TOLERANCE:g}, |S11|^2 + |S21|^2 + loss = 1 within {_EXACT_TOLERANCE:g}, loss = 1/2 W. '
                    'Tolerances are estimates, not yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_resistive_sheet,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_conductor_walls',
        label='em3d FEM: TE10 attenuation of lossy waveguide walls',
        description='CPU: a 20 x 10 mm guide (30 mm long, 2.5 mm Kuhn cells) inside a 5 mm conductor region of sigma '
                    '1e3 S/m (surface impedance on its claimed surface dofs) between power-voltage wave ports at 10 '
                    'GHz: alpha from -ln|S21| / l and from the wall loss against alpha_c = R_s (2 b pi^2 + a^3 k^2) / '
                    f'(a^3 b beta k eta0) within {_ALPHA_TOLERANCE:g}; power balance 1e-6. Tolerances are estimates, '
                    'not yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_waveguide_walls,
        max_wall_time=300.0),
    SelfTestCase(
        name='em3d_fem_cavity_q',
        label='em3d FEM: Q of a cavity with lossy walls (eigen path)',
        description='CPU: TE101 of a 20 x 10 x 20 mm cavity (4 x 2 x 4 Kuhn cells, degree 2), every face pmc with a '
                    'surface impedance of sigma 1e5 S/m frozen at the target: Q against Q_c = (k a d)^3 b eta0 / (2 '
                    f'pi^2 R_s) / (2 a^3 b + 2 b d^3 + a^3 d + a d^3) within {_Q_TOLERANCE:g}, the frequency within '
                    f'{_FREQUENCY_TOLERANCE:g} of f101. Tolerances are estimates, not yet run. error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_cavity_q,
        max_wall_time=120.0),
    SelfTestCase(
        name='core_touchstone_round_trip',
        label='Touchstone files and network conversions',
        description='CPU: random 3-port S at three frequencies written as Touchstone 2.0 (references 50 / 75 / 25 '
                    'ohm, MHz) in RI, MA and DB and parsed back, a 2-port 1.0 file written and read, within '
                    f'{_TOUCHSTONE_TOLERANCE:g}; S -> Z -> S, Y Z = I and a renormalisation round trip to 1e-10 / '
                    '1e-9; 1.0 with differing references and complex references refused. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_touchstone,
        max_wall_time=30.0),
)
