"""Self-tests of the tetrahedral wave ports (fem_ports3d.WavePort3D in FEMPhysics3D.solve_driven; CPU, specs() empty,
check({}) on structured Kuhn meshes of a PEC rectangular waveguide): TE10 / TE20 n_eff, two-port transmission with
power balance and reciprocity, impedance and reference shift, shorted guides from either side, a dielectric-loaded
section against the transmission-line cascade, an asymmetric (lossy) discontinuity, S renormalisation and refusals,
an interior PEC-backed port against the outer-face port, and mode tracking (assignment, phase continuity, degenerate
warnings)."""
import cmath
import math

import numpy as np

from ...core.constants import C0, MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error

_A = 0.02                       # broad side [m] (along y)
_B = 0.01                       # narrow side [m] (along z)
_LENGTH = 0.03                  # guide length [m] (along x, ~0.84 guide wavelengths at _K0_TE10)
_K0_TE10 = 1.5 * math.pi / _A   # TE10 only (cutoffs pi / a, then 2 pi / a)
_CELLS = (8, 4, 2)              # Kuhn cells along x, y, z
_ORDER = 2
_POWER_TOLERANCE = 1e-8         # |sum |S_ij|^2 - 1| per column of a lossless model (exact for real N = 2 modes)
_RECIPROCITY_TOLERANCE = 1e-8   # |S - S^T| (complex symmetric system, equal mode norms)
_NEFF_TOLERANCE = 3e-3          # 2D quadratic modes vs the closed form (estimate)
_PHASE_TOLERANCE = 3e-2         # [rad] transmission / reflection phase vs the closed-form beta (estimate)
_MATCH_TOLERANCE = 2e-2         # |S11| of an empty guide (2D mode vs 3D guide dispersion mismatch, estimate)
_IMPEDANCE_TOLERANCE = 2e-2     # Z_pv vs 2 (b / a) omega mu0 / beta (estimate)
_SHIFT_TOLERANCE = 1e-10        # shifted reference planes vs the explicit phase factors
_CASCADE_TOLERANCE = 3e-2       # dielectric section S vs the transmission-line cascade (estimate)
_SLAB = (0.01, 0.02, 2.25)      # x0, x1 [m] and eps_r of the dielectric section
_SLAB_CELLS_X = 16              # finer x cells for the slab test (guide wavelength in the slab ~ a)
_ASYMMETRIC_BLOCK = (0.01, 0.015, 0.0, 0.01, 4.0 - 0.4j)   # x0, x1, y0, y1, eps of the off-centre block
_MODES_B = 0.4 * _A             # narrow side of the two-mode guide (TE01 cutoff 2.5 pi / a)
_K0_TWO_MODES = 2.3 * math.pi / _A
_RENORMALIZE_TOLERANCE = 1e-12
_INTERIOR_CELLS = 3             # PEC block cells in front of the interior port (x cells of _LENGTH / _CELLS[0])
_INTERIOR_TOLERANCE = 1e-8      # interior-port S vs the outer-face port S of the same active mesh (round-off)
_TRACK_STEP = 1.02              # relative k0 step of the tracking check
_SEED = 3


# ---- builders ----
def _guide_mesh(cells=_CELLS, length=_LENGTH, b=_B, x_edges=None):
    from ...fem.mesh3d import structured_box_mesh
    x = np.linspace(0.0, length, cells[0] + 1) if x_edges is None else np.asarray(x_edges, dtype=np.float64)
    return structured_box_mesh(x, np.linspace(0.0, _A, cells[1] + 1), np.linspace(0.0, b, cells[2] + 1))


def _fem(mesh, faces, eps_of=None, pec_of=None):
    """FEMPhysics3D of a PEC-walled guide: y / z faces pec, `faces` overrides (port faces pmc), eps per element from
    eps_of(centroids) (vacuum without), PEC elements where pec_of(centroids)."""
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    walls = {'x_lo': 'pec', 'x_hi': 'pec', 'y_lo': 'pec', 'y_hi': 'pec', 'z_lo': 'pec', 'z_hi': 'pec', **faces}
    count = mesh.n_elements
    eps = np.ones((count, 3), dtype=np.complex128)
    if eps_of is not None:
        eps *= np.asarray(eps_of(mesh.centroids()), dtype=np.complex128)[:, None]

    pec = (np.zeros(count, dtype=bool) if pec_of is None
           else np.asarray(pec_of(mesh.centroids()), dtype=bool))

    def materials(omega):
        return eps, np.ones(count, dtype=np.complex128), pec

    return FEMPhysics3D(mesh, BoundaryConfig3D(walls), materials=materials, element_order=_ORDER)


def _port(label, face, **options):
    from .fem_ports3d import WavePort3D
    return WavePort3D(label, face, **options)


def _omega(k0):
    return k0 * C0


def _beta(k0, eps=1.0, cutoff=math.pi / _A):
    return cmath.sqrt(eps * k0 ** 2 - cutoff ** 2)


def _phase_error(value, expected):
    """|angle(value / expected)| [rad] (wrapped)."""
    return abs(cmath.phase(complex(value) / complex(expected)))


def _power_errors(s):
    """Largest |sum_i |S_ij|^2 - 1| over the columns."""
    return float(np.max(np.abs(np.sum(np.abs(s) ** 2, axis=0) - 1.0)))


def _two_port(mesh, eps_of=None, k0=_K0_TE10, **options):
    """(fem, S) of x_lo / x_hi ports on a guide."""
    fem = _fem(mesh, {'x_lo': 'pmc', 'x_hi': 'pmc'}, eps_of)
    first = fem.add_boundary_term(_port('port1', 'x_lo', **options.get('first', {})))
    second = fem.add_boundary_term(_port('port2', 'x_hi', **options.get('second', {})))
    solve = fem.solve_driven(_omega(k0))
    return fem, (first, second), np.asarray(solve.scattering.s)


# ---- checks ----
def _check_guide(_):
    """Empty TE10 guide: n_eff, power balance, |S11|, transmission phase, reciprocity, impedance, reference shift,
    renormalisation, refusals."""
    from .fem_ports3d import renormalize_scattering
    checks = SubChecks()
    add = checks.add_bound
    mesh = _guide_mesh()
    k0 = _K0_TE10
    beta = _beta(k0)
    line = ((0.5 * _A, 0.0), (0.5 * _A, _B))   # (u, v) = (y, z) on x faces: across the broad-side centre
    options = {'impedance': 'power_voltage', 'line': line}
    _, ports, s = _two_port(mesh, first=options, second=options)
    n_eff = [complex(port.result(_omega(k0))['n_eff'][0]) for port in ports]
    add('n_eff_te10', max(abs(value / (beta / k0) - 1.0) for value in n_eff), _NEFF_TOLERANCE)
    add('power_balance', _power_errors(s), _POWER_TOLERANCE)
    add('reflection', float(abs(s[0, 0])), _MATCH_TOLERANCE)
    add('transmission_phase', _phase_error(s[1, 0], cmath.exp(-1j * beta * _LENGTH)), _PHASE_TOLERANCE)
    add('reciprocity', float(abs(s[0, 1] - s[1, 0])), _RECIPROCITY_TOLERANCE)
    expected_impedance = 2.0 * (_B / _A) * _omega(k0) * MU0 / beta.real
    impedance = [float(port.result(_omega(k0))['impedance'][0]) for port in ports]
    add('impedance_power_voltage', max(abs(value / expected_impedance - 1.0) for value in impedance),
        _IMPEDANCE_TOLERANCE)
    voltage = [complex(port.result(_omega(k0))['line_integral'][0]) for port in ports]
    add('voltage_real_positive', max(abs(value.imag) / abs(value) + (0.0 if value.real > 0.0 else 1.0)
                                     for value in voltage), 1e-12)
    shifts = (0.004, -0.003)
    _, shifted_ports, shifted = _two_port(mesh, first={**options, 'reference_shift': shifts[0]},
                                          second={**options, 'reference_shift': shifts[1]})
    betas = [port.modes[0].beta for port in shifted_ports]
    factors = np.array([cmath.exp(1j * b * d) for b, d in zip(betas, shifts)])
    add('reference_shift', max_relative_error(shifted, s * factors[:, None] * factors[None, :]), _SHIFT_TOLERANCE)
    # renormalisation: there and back, and a matched one-port at the old impedance
    rng = np.random.default_rng(_SEED)
    random = 0.3 * (rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2)))
    there = renormalize_scattering(random, impedance, 50.0)
    add('renormalize_round_trip', max_relative_error(renormalize_scattering(there, [50.0, 50.0], impedance), random),
        _RENORMALIZE_TOLERANCE)
    matched = renormalize_scattering(np.zeros((1, 1)), [impedance[0]], 50.0)[0, 0]
    add('renormalize_matched_load', abs(matched - (impedance[0] - 50.0) / (impedance[0] + 50.0)),
        _RENORMALIZE_TOLERANCE)

    def pec_port_face():
        fem = _fem(mesh, {'x_hi': 'pmc'})   # x_lo stays pec
        fem.add_boundary_term(_port('port1', 'x_lo'))
        fem.add_boundary_term(_port('port2', 'x_hi'))
        fem.solve_driven(_omega(k0))
    checks.add_raises('pec_port_face_refused', pec_port_face)
    return checks.result(elements=mesh.n_elements, s=[[str(value) for value in row] for row in s])


def _check_short(_):
    """One port, the other end pec, from either side: |S11| = 1 and S11 = -e^{-2 j beta L}."""
    checks = SubChecks()
    add = checks.add_bound
    mesh = _guide_mesh()
    k0 = _K0_TE10
    expected = -cmath.exp(-2j * _beta(k0) * _LENGTH)
    details = {}
    for face, other in (('x_lo', 'x_hi'), ('x_hi', 'x_lo')):
        fem = _fem(mesh, {face: 'pmc'})
        fem.add_boundary_term(_port('port', face))
        s11 = complex(fem.solve_driven(_omega(k0)).scattering.s[0, 0])
        details[face] = str(s11)
        add(f'unit_reflection_{face}', abs(abs(s11) - 1.0), _POWER_TOLERANCE)
        add(f'reflection_phase_{face}', _phase_error(s11, expected), 2.0 * _PHASE_TOLERANCE)
    return checks.result(**details)


def _cascade(k0, sections):
    """(S11, S21) of TE10 transmission-line sections [(eps, length)] between empty-guide ports (voltage waves of the
    empty-guide wave impedance; ABCD of each section with Z = omega mu0 / beta)."""
    omega = _omega(k0)
    reference = omega * MU0 / _beta(k0)
    total = np.eye(2, dtype=np.complex128)
    for eps, length in sections:
        beta = _beta(k0, eps)
        impedance = omega * MU0 / beta
        total = total @ np.array([[cmath.cos(beta * length), 1j * impedance * cmath.sin(beta * length)],
                                  [1j * cmath.sin(beta * length) / impedance, cmath.cos(beta * length)]])
    (a, b), (c, d) = total
    denominator = a + b / reference + c * reference + d
    return (a + b / reference - c * reference - d) / denominator, 2.0 / denominator


def _check_dielectric(_):
    """Full-height dielectric section: S11 and S21 against the transmission-line cascade (voltage lines fix both mode
    orientations along +z)."""
    checks = SubChecks()
    add = checks.add_bound
    x0, x1, eps = _SLAB
    x_edges = np.linspace(0.0, _LENGTH, _SLAB_CELLS_X + 1)   # x0, x1 on grid lines
    mesh = _guide_mesh(x_edges=x_edges)

    def eps_of(centroids):
        return np.where((centroids[:, 0] > x0) & (centroids[:, 0] < x1), eps, 1.0)

    line = ((0.5 * _A, 0.0), (0.5 * _A, _B))
    options = {'impedance': 'power_voltage', 'line': line}
    _, _, s = _two_port(mesh, eps_of, first=options, second=options)
    s11, s21 = _cascade(_K0_TE10, [(1.0, x0), (eps, x1 - x0), (1.0, _LENGTH - x1)])
    add('power_balance', _power_errors(s), _POWER_TOLERANCE)
    add('cascade_s11', abs(s[0, 0] - s11), _CASCADE_TOLERANCE)
    add('cascade_s21', abs(s[1, 0] - s21), _CASCADE_TOLERANCE)
    add('reciprocity', float(abs(s[0, 1] - s[1, 0])), _RECIPROCITY_TOLERANCE)
    return checks.result(s=[[str(value) for value in row] for row in s], cascade=[str(s11), str(s21)])


def _check_modes(_):
    """TE10 / TE20 guide (TE01 evanescent): both n_eff against the closed form, a two-mode two-port: power balance,
    S = S^T, little mode conversion."""
    checks = SubChecks()
    add = checks.add_bound
    k0 = _K0_TWO_MODES
    mesh = _guide_mesh(cells=(4, 8, 2), length=0.5 * _LENGTH, b=_MODES_B)
    _, ports, s = _two_port(mesh, k0=k0, first={'n_modes': 2}, second={'n_modes': 2})
    for index, cutoff in enumerate((math.pi / _A, 2.0 * math.pi / _A)):
        expected = _beta(k0, cutoff=cutoff) / k0
        add(f'n_eff_te{index + 1}0', max(abs(complex(port.result(_omega(k0))['n_eff'][index]) / expected - 1.0)
                                         for port in ports), _NEFF_TOLERANCE)
    add('power_balance', _power_errors(s), _POWER_TOLERANCE)
    add('reciprocity', float(np.max(np.abs(s - s.T))), _RECIPROCITY_TOLERANCE)
    # rows / columns: port1 TE10, port1 TE20, port2 TE10, port2 TE20; conversion TE10 -> TE20 (either port)
    add('mode_conversion', float(max(abs(s[1, 0]), abs(s[3, 0]), abs(s[0, 1]), abs(s[2, 1]))), 5e-2)
    return checks.result(s=[[str(value) for value in row] for row in s])


def _check_asymmetric(_):
    """Off-centre lossy block: S12 = S21, sum |S|^2 < 1 per column, S11 != S22; the lossless block conserves power."""
    checks = SubChecks()
    add = checks.add_bound
    x0, x1, y0, y1, eps = _ASYMMETRIC_BLOCK
    mesh = _guide_mesh(cells=(12, 4, 2))   # block faces on grid lines (x 2.5 mm, y 5 mm cells)
    details = {}
    for name, value in (('lossy', eps), ('lossless', eps.real)):
        def eps_of(centroids, value=value):
            inside = ((centroids[:, 0] > x0) & (centroids[:, 0] < x1) & (centroids[:, 1] > y0)
                      & (centroids[:, 1] < y1))
            return np.where(inside, value, 1.0)
        _, _, s = _two_port(mesh, eps_of)
        details[name] = [[str(entry) for entry in row] for row in s]
        add(f'reciprocity_{name}', float(abs(s[0, 1] - s[1, 0])), _RECIPROCITY_TOLERANCE)
        add(f'asymmetric_{name}', float(abs(s[0, 0] - s[1, 1])), 1e-3, at_least=True)
        if name == 'lossy':
            add('passive_lossy', float(np.max(np.sum(np.abs(s) ** 2, axis=0))), 1.0 - 1e-3)
        else:
            add('power_balance_lossless', _power_errors(s), _POWER_TOLERANCE)
    return checks.result(**details)


def _check_interior(_):
    """An interior port at x = x_p in front of a PEC block (x < x_p) equals the outer-face port of the same active
    mesh (translated: the Kuhn split and node order repeat), S to round-off; an interior port without the block is
    refused."""
    from .fem_ports3d import WavePort3D
    checks = SubChecks()
    add = checks.add_bound
    cells = _CELLS[0]
    step = _LENGTH / cells
    block = _INTERIOR_CELLS * step
    k0 = _K0_TE10
    outer_mesh = _guide_mesh()
    _, _, outer = _two_port(outer_mesh)
    long_mesh = _guide_mesh(x_edges=np.linspace(0.0, _LENGTH + block, cells + _INTERIOR_CELLS + 1))
    fem = _fem(long_mesh, {'x_hi': 'pmc'}, pec_of=lambda centroids: centroids[:, 0] < block)
    first = fem.add_boundary_term(WavePort3D('port1', axis=0, position=block, inside=1))
    fem.add_boundary_term(_port('port2', 'x_hi'))
    interior = np.asarray(fem.solve_driven(_omega(k0)).scattering.s)
    add('interior_equals_outer', max_relative_error(interior, outer), _INTERIOR_TOLERANCE)
    add('interior_power_balance', _power_errors(interior), _POWER_TOLERANCE)
    claimed = first.claimed_dofs(fem)
    add('interior_claims_plane_dofs', float(claimed.size), 1.0, at_least=True)

    def open_back():
        bare = _fem(long_mesh, {'x_hi': 'pmc'})
        bare.add_boundary_term(WavePort3D('port1', axis=0, position=block, inside=1))
        bare.add_boundary_term(_port('port2', 'x_hi'))
        bare.solve_driven(_omega(k0))
    checks.add_raises('interior_without_block_refused', open_back)
    return checks.result(interior=[[str(value) for value in row] for row in interior],
                         outer=[[str(value) for value in row] for row in outer])


def _check_tracking(_):
    """Two-mode port: the assignment follows a reversed previous order and restores a flipped sign; a small frequency
    step keeps order and phase (overlaps ~1, no warnings); a square guide (degenerate TE10 / TE01) warns."""
    checks = SubChecks()
    add = checks.add_bound
    k0 = _K0_TWO_MODES
    mesh = _guide_mesh(cells=(2, 8, 2), length=0.25 * _LENGTH, b=_MODES_B)
    fem = _fem(mesh, {'x_lo': 'pmc'})
    port = fem.add_boundary_term(_port('port', 'x_lo', n_modes=2))
    port.prepare(fem, _omega(k0))
    first, second = port.modes
    from .fem_ports3d import _rephased
    order, matched = port._track([second, _rephased(first, -1.0)], [first, second], _omega(k0))
    add('assignment_reversed', float(order != [1, 0]), 0.0)
    add('sign_restored', max_relative_error(matched[order[1]].field, -first.field), 1e-12)
    previous = port.modes
    port.prepare(fem, _omega(k0 * _TRACK_STEP))
    for index, (old, new) in enumerate(zip(previous, port.modes)):
        overlap = np.sum(np.einsum('kqc,kqc->kq', new.field, np.conj(old.field)) * port._weights)
        norm = math.sqrt(np.sum(np.abs(new.field) ** 2 * port._weights) * np.sum(np.abs(old.field) ** 2
                                                                                 * port._weights))
        add(f'continuity_mode_{index + 1}', abs(overlap / norm - 1.0), 2e-2)
    add('no_warnings', float(len(port.warnings)), 0.0)
    square = _guide_mesh(cells=(2, 4, 4), length=0.25 * _LENGTH, b=_A)
    square_fem = _fem(square, {'x_lo': 'pmc'})
    degenerate = square_fem.add_boundary_term(_port('port', 'x_lo', n_modes=2))
    degenerate.prepare(square_fem, _omega(_K0_TE10 * 1.6))
    degenerate.prepare(square_fem, _omega(_K0_TE10 * 1.6 * _TRACK_STEP))
    add('degenerate_warned', float(len(degenerate.warnings)), 1.0, at_least=True)
    return checks.result(warnings=list(port.warnings) + list(degenerate.warnings))


FEM_PORT_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_wave_port_guide',
        label='em3d FEM: wave ports on an empty rectangular waveguide',
        description='CPU: FEMPhysics3D (quadratic Nedelec, 8 x 4 x 2 Kuhn cells, host SuperLU) of a 20 x 10 mm PEC '
                    'guide 30 mm long with wave ports on x_lo / x_hi (pmc faces) at k0 = 1.5 pi / a: TE10 n_eff vs '
                    'sqrt(1 - (pi / (a k0))^2) (3e-3), sum |S_ij|^2 = 1 per column (1e-8: exact for real modes), '
                    '|S11| < 2e-2, phase(S21) = -beta L (3e-2 rad), S12 = S21 (1e-8), power-voltage impedance along '
                    'the broad-side centre line vs 2 (b / a) omega mu0 / beta (2e-2) with a real positive voltage, '
                    'reference shifts of +4 / -3 mm = the phase factors e^{j beta (d_i + d_j)} (1e-10); '
                    'renormalize_scattering there and back (1e-12) and on a matched load ((Z - 50) / (Z + 50)); a '
                    'port on a pec face is refused. Tolerances are estimates, not yet run. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_guide,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_wave_port_short',
        label='em3d FEM: wave port on a shorted waveguide, either side',
        description='CPU: the TE10 guide with one wave port and the far face pec, port on x_lo and on x_hi (the mode '
                    'travelling -x): |S11| = 1 (1e-8) and S11 = -e^{-2 j beta L} (6e-2 rad) on both sides. Tolerances '
                    'are estimates, not yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_short,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_wave_port_dielectric',
        label='em3d FEM: dielectric-loaded waveguide section vs transmission lines',
        description='CPU: the TE10 guide (16 x 4 x 2 cells) with eps_r 2.25 filling x in [10, 20] mm: S11 and S21 '
                    'against the cascade of TE10 transmission lines (Z = omega mu0 / beta, voltage waves of the empty '
                    'guide; voltage lines fix both mode orientations) within 3e-2, power balance (1e-8) and S12 = S21 '
                    '(1e-8). Tolerances are estimates, not yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_dielectric,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_wave_port_modes',
        label='em3d FEM: two-mode wave ports (TE10, TE20)',
        description='CPU: a 20 x 8 mm guide (4 x 8 x 2 cells, 15 mm) at k0 = 2.3 pi / a with two modes per port: '
                    'TE10 / TE20 n_eff vs the closed form (3e-3), the 4 x 4 S: power balance per column (1e-8), S = '
                    'S^T (1e-8), TE10 -> TE20 conversion below 5e-2. Tolerances are estimates, not yet run. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_modes,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_wave_port_reciprocity',
        label='em3d FEM: wave ports on an asymmetric discontinuity',
        description='CPU: the TE10 guide (12 x 4 x 2 cells) with an off-centre block (x 10-15 mm, y 0-10 mm) of eps '
                    '4 - 0.4j and of eps 4: S12 = S21 (1e-8) for both, S11 != S22 (> 1e-3), the lossy block absorbs '
                    '(sum |S|^2 < 1 - 1e-3), the lossless one conserves power (1e-8). Tolerances are estimates, not '
                    'yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_asymmetric,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_wave_port_interior',
        label='em3d FEM: interior wave port backed by a PEC block',
        description='CPU: the TE10 guide extended by 3 cells of PEC elements at x_lo with port 1 on the interior plane '
                    'in front of them (inside +x, claimed plane dofs) and port 2 on x_hi: S equals the outer-face '
                    'two-port of the same (translated) active mesh to 1e-8, power balance 1e-8; the same interior port '
                    'without the PEC block is refused. Tolerances are estimates, not yet run. error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_interior,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_wave_port_tracking',
        label='em3d FEM: wave-port mode tracking across frequencies',
        description='CPU: two-mode ports (WavePort3D.prepare only): the overlap assignment follows a reversed previous '
                    'order and restores a flipped sign (1e-12); a 2 % frequency step keeps both modes with normalised '
                    'overlap 1 within 2e-2 and no warnings; a square guide (degenerate TE10 / TE01) warns. Tolerances '
                    'are estimates, not yet run. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_tracking,
        max_wall_time=60.0),
)
