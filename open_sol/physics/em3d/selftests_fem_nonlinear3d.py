"""Self-tests of undepleted harmonic generation on tetrahedra (fem_nonlinear3d through
FEMResonancePhysics3D._solve_generation; CPU, specs() empty, check({}) on Kuhn meshes mirrored about y = a / 2 of a PEC
rectangular waveguide along x, a x b = 20 x 5 mm, TE10 pump through wave port 1): SHG of a chi2_zzz medium and THG of an
isotropic chi3 medium against the coupled-mode closed form, the discrete power identity (generated = sum of the
port powers), beam envelope against full field, the polarisation quadrature and the refusals."""
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import C0, EPS0, MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks

_A = 0.02                        # broad side [m] (y)
_B = 0.25 * _A                   # narrow side [m] (z): TE01 cutoff 4 pi / a, above 3 k0 (THG) and 2 k0 (SHG)
_K0 = 1.25 * math.pi / _A        # pump: TE10 only (TE20 cutoff 2 pi / a)
_D33 = 2.5e-11                   # [m/V] chi2_zzz = 2 d33 (only coefficient: TE_m0 fields have E_z only)
_CHI3 = 2.0e-19                  # [m^2/V^2] isotropic chi_xxxx
_N_MODES = 3                     # port modes (THG: TE10, TE20, TE30 propagate at 3 omega)
_ENVELOPE_CELLS = (12, 4, 2)     # x cells over three SHG coherence lengths (~8 per harmonic beat)
_FULL_CELLS = (36, 4, 2)         # full field at 2 omega: ~8 cells per harmonic guide wavelength
_THG_CELLS = (12, 6, 2)          # THG: finer y for sin^3 and TE30
_SHG_TOLERANCE = 5e-2            # forward TE10 power at 2 omega vs the closed form
_THG_TOLERANCE = 8e-2            # forward TE10 / TE30 powers at 3 omega vs the closed form
_BALANCE_TOLERANCE = 1e-8        # generated power vs the sum of the port powers (lossless: discrete identity)
_AGREEMENT_TOLERANCE = 5e-2      # beam envelope vs full field (forward SHG power)
_QUADRATURE_TOLERANCE = 1e-10    # polarisation moments of a constant field: exact rule (the L2 projection solve)


def _beta(k0, m=1):
    return math.sqrt(k0 ** 2 - (m * math.pi / _A) ** 2)


def _mode_amplitude_squared(omega, beta):
    """|E0|^2 of a TE_m0 mode carrying 1 W: P = |E0|^2 a b / (4 Z_TE), Z_TE = omega mu0 / beta."""
    return 4.0 * (omega * MU0 / beta) / (_A * _B)


def _coherence_length(harmonic=2):
    return math.pi / abs(harmonic * _beta(_K0) - _beta(harmonic * _K0))


def _mismatch_factor(delta, length):
    """|int_0^L e^{-j delta x} dx|^2."""
    return (2.0 * math.sin(0.5 * delta * length) / delta) ** 2 if delta else length ** 2


def shg_power(length):
    """Forward TE10 power at 2 omega [W] of a 1 W TE10 pump through d33 (module docstring; coupled modes):
    P = (1/16) |int E_2^- . J dV|^2, J = j 2 omega eps0 d33 E_z^2, int sin^3 dy = 4 a / (3 pi)."""
    omega = _K0 * C0
    beta_1, beta_2 = _beta(_K0), _beta(2.0 * _K0)
    pump = _mode_amplitude_squared(omega, beta_1)
    harmonic = _mode_amplitude_squared(2.0 * omega, beta_2)
    overlap = (2.0 * omega * EPS0 * _D33) ** 2 * harmonic * pump ** 2 * (4.0 * _A * _B / (3.0 * math.pi)) ** 2
    return overlap * _mismatch_factor(2.0 * beta_1 - beta_2, length) / 16.0


def thg_powers(length):
    """Forward TE10 and TE30 powers at 3 omega [W] (chi_zzzz = chi3: P_z = eps0 chi3 E_z^3 / 4; int sin sin^3 dy = 3 a
    / 8, int sin(3u) sin^3(u) dy = -a / 8; TE30 at 3 omega is phase matched with the TE10 pump)."""
    omega = _K0 * C0
    beta_1 = _beta(_K0)
    pump = _mode_amplitude_squared(omega, beta_1)
    powers = []
    for m, overlap in ((1, 3.0 * _A / 8.0), (3, _A / 8.0)):
        beta = _beta(3.0 * _K0, m)
        harmonic = _mode_amplitude_squared(3.0 * omega, beta)
        source = (3.0 * omega * EPS0 * _CHI3 / 4.0) ** 2 * harmonic * pump ** 3 * (_B * overlap) ** 2
        powers.append(source * _mismatch_factor(3.0 * beta_1 - beta, length) / 16.0)
    return powers


def _mesh(cells, length):
    """Kuhn mesh of the guide mirrored about y = a / 2 (the plain Kuhn split is not: its skewed tetrahedra couple an
    x-varying field into TE20 at O((k h)^2), which would mask the symmetry check); cells[1] even."""
    from ...fem.mesh3d import build_tetrahedron_mesh, structured_box_mesh
    if cells[1] % 2:
        raise ValueError(f'_mesh needs an even number of y cells, got {cells[1]}')
    half = structured_box_mesh(np.linspace(0.0, length, cells[0] + 1), np.linspace(0.0, 0.5 * _A, cells[1] // 2 + 1),
                               np.linspace(0.0, _B, cells[2] + 1))
    on_mid_plane = half.points[:, 1] == half.points[:, 1].max()
    mirror_index = np.arange(half.n_points)
    mirror_index[~on_mid_plane] = half.n_points + np.arange(int(np.count_nonzero(~on_mid_plane)))
    mirrored_points = half.points[~on_mid_plane] * np.array([1.0, -1.0, 1.0]) + np.array([0.0, _A, 0.0])
    return build_tetrahedron_mesh(np.vstack([half.points, mirrored_points]),
                                  np.vstack([half.tets, mirror_index[half.tets]]), window=(0.0, 0.0, 0.0, length, _A, _B))


def _physics(mesh, envelope):
    """FEMPhysics3D of the PEC guide (vacuum) with two-sided wave ports of _N_MODES modes; envelope from port1."""
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    from .fem_envelope3d import BeamEnvelope3D
    from .fem_ports3d import WavePort3D
    walls = {'x_lo': 'pmc', 'x_hi': 'pmc', 'y_lo': 'pec', 'y_hi': 'pec', 'z_lo': 'pec', 'z_hi': 'pec'}
    count = mesh.n_elements
    eps, inverse_mu, pec = (np.ones((count, 3), dtype=np.complex128), np.ones(count, dtype=np.complex128),
                            np.zeros(count, dtype=bool))
    fem = FEMPhysics3D(mesh, BoundaryConfig3D(walls), materials=lambda omega: (eps, inverse_mu, pec), element_order=2)
    fem.add_boundary_term(WavePort3D('port1', 'x_lo', n_modes=_N_MODES))
    fem.add_boundary_term(WavePort3D('port2', 'x_hi', n_modes=_N_MODES))
    if envelope:
        fem.set_envelope(BeamEnvelope3D('port', port='port1'))
    return fem


def _medium(mesh, harmonic):
    from .fem_nonlinear3d import NonlinearMedium3D
    tensor = np.zeros((3,) * (harmonic + 1))
    if harmonic == 2:
        tensor[2, 2, 2] = 2.0 * _D33
        return NonlinearMedium3D('chi2', 2, tensor, np.ones(mesh.n_elements, dtype=bool))
    from ..nlfd.tensors import chi3_isotropic
    return NonlinearMedium3D('chi3', 3, chi3_isotropic(_CHI3), np.ones(mesh.n_elements, dtype=bool))


def _generate(fem, media, harmonic):
    """(pump DrivenSolve3D, generated record) of the 'port1:1' pump through FEMResonancePhysics3D._solve_generation
    on a stand-in for the solver (the fem, the media, the info dict)."""
    from .fem_nonlinear3d import HarmonicGeneration3D
    from .fem_solver3d import FEMResonancePhysics3D
    solve = fem.solve_driven(_K0 * C0)
    holder = SimpleNamespace(fem=fem, nonlinear_media=list(media), last_generated_info={})
    generation = HarmonicGeneration3D('harmonic', harmonic, pump='port1:1')
    record, _ = FEMResonancePhysics3D._solve_generation(holder, generation, solve)
    return solve, record


def _mode_power(record, port, rank):
    """Power [W] of the propagating mode of `port` with the rank-th largest Re n_eff (0: TE10)."""
    n_eff = np.real(np.asarray(record['term_results'][port]['n_eff']))
    return float(record['port_powers'][port][np.argsort(-n_eff)[rank]])


def _balance(record):
    total = sum(float(np.sum(powers)) for powers in record['port_powers'].values())
    return abs(total / record['generated_power'] - 1.0)


# ---- checks ----
def _check_shg(_):
    """SHG over three coherence lengths: envelope (12 cells) and full field (36 cells) vs the closed form, the power
    identity of both, their agreement."""
    checks = SubChecks()
    length = 3.0 * _coherence_length(2)
    expected = shg_power(length)
    details = {'expected': expected}
    forward = {}
    for name, cells, envelope in (('envelope', _ENVELOPE_CELLS, True), ('full', _FULL_CELLS, False)):
        mesh = _mesh(cells, length)
        fem = _physics(mesh, envelope)
        solve, record = _generate(fem, [_medium(mesh, 2)], 2)
        forward[name] = _mode_power(record, 'port2', 0)
        details[name] = {'forward': forward[name], 'backward': _mode_power(record, 'port1', 0),
                         'generated': record['generated_power'], 'wave_vector': record['wave_vector']}
        checks.add_relative(f'{name}_forward_power', forward[name], expected, _SHG_TOLERANCE)
        checks.add_bound(f'{name}_power_identity', _balance(record), _BALANCE_TOLERANCE)
        checks.add_bound(f'{name}_te20_not_generated', _mode_power(record, 'port2', 1) / forward[name], 1e-6)
        if envelope:
            pump_k = solve.info['wave_vector'][0]
            checks.add_bound('harmonic_wave_vector', abs(record['wave_vector'][0] / (2.0 * pump_k) - 1.0), 1e-12)
    checks.add_relative('envelope_vs_full', forward['envelope'], forward['full'], _AGREEMENT_TOLERANCE)
    return checks.result(**details)


def _check_thg(_):
    """THG of an isotropic chi3 (beam envelope): TE10 (mismatched) and TE30 (phase matched) vs the closed form, the
    power identity."""
    checks = SubChecks()
    length = 3.0 * _coherence_length(3)   # TE10: sin^2(delta L / 2) = 1
    expected = thg_powers(length)
    mesh = _mesh(_THG_CELLS, length)
    fem = _physics(mesh, True)
    _, record = _generate(fem, [_medium(mesh, 3)], 3)
    te10, te30 = _mode_power(record, 'port2', 0), _mode_power(record, 'port2', 2)
    checks.add_relative('te10_forward_power', te10, expected[0], _THG_TOLERANCE)
    checks.add_relative('te30_forward_power', te30, expected[1], _THG_TOLERANCE)
    checks.add_bound('power_identity', _balance(record), _BALANCE_TOLERANCE)
    return checks.result(expected=expected, te10=te10, te30=te30, generated=record['generated_power'])


def _check_quadrature(_):
    """polarization_moments of a constant E_z on a coarse mesh: int W_i . P dV equals int W_i dV . P0 (the moments of
    a uniform current, VolumeCurrent3D), both harmonics; a chi2 medium with harmonic 3 and an all-PEC medium refused."""
    from .fem_driven3d import VolumeCurrent3D
    from .fem_nonlinear3d import NonlinearMedium3D, polarization_moments
    checks = SubChecks()
    mesh = _mesh((2, 2, 1), 0.01)
    fem = _physics(mesh, False)
    uniform = 3.0 + 1.0j   # E_z [V/m]: coefficients of the interpolant (exact for a constant)
    coefficients = _interpolated_constant(fem, (0.0, 0.0, uniform))
    reference = VolumeCurrent3D(np.ones(mesh.n_elements, dtype=bool), (0.0, 0.0, 1.0)).current_moments(fem)
    for harmonic in (2, 3):
        medium = _medium(mesh, harmonic)
        moments = polarization_moments(fem, coefficients, [medium], harmonic)
        polarization = EPS0 * 2.0 ** (1 - harmonic) * medium.tensor.reshape(3, -1)[2, -1] * uniform ** harmonic
        error = float(np.max(np.abs(moments - polarization * reference)) / np.max(np.abs(polarization * reference)))
        checks.add_bound(f'constant_field_harmonic_{harmonic}', error, _QUADRATURE_TOLERANCE)
    checks.add_raises('order_mismatch_refused',
                      lambda: polarization_moments(fem, coefficients, [_medium(mesh, 2)], 3))
    checks.add_raises('bad_tensor_refused',
                      lambda: NonlinearMedium3D('bad', 2, np.zeros((3, 3)), np.ones(mesh.n_elements, dtype=bool)))
    return checks.result()


def _interpolated_constant(fem, vector):
    """Full-numbering Nedelec coefficients of a constant field (its L2 projection: exact, a constant is in the
    space)."""
    import scipy.sparse.linalg
    from ...fem.assembly3d import element_blocks_csr, nedelec_blocks_3d
    from .fem_driven3d import VolumeCurrent3D
    dofs = fem.dofs
    elements, _, mass = nedelec_blocks_3d(dofs, np.ones(fem.mesh.n_elements), np.ones((fem.mesh.n_elements, 3)),
                                          degree=2 * dofs.order)
    matrix = element_blocks_csr(dofs.n_dofs, dofs.element_dofs[elements], ([mass],))[0]
    load = VolumeCurrent3D(np.ones(fem.mesh.n_elements, dtype=bool), vector).current_moments(fem)
    return scipy.sparse.linalg.spsolve(matrix.tocsc().astype(np.complex128), load)


FEM_NONLINEAR_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_shg_guide',
        label='em3d FEM: second-harmonic generation in a waveguide (beam envelope and full field)',
        description='CPU: PEC guide 20 x 5 mm along x, three SHG coherence lengths long, chi2_zzz = 2 d33 everywhere, '
                    "TE10 pump at k0 = 1.25 pi / a through 'port1:1' (three-mode ports): the forward TE10 power at 2 "
                    'omega in port2 vs the coupled-mode closed form (1/16) |int E_2 . J|^2 with the phase mismatch 2 '
                    'beta_1 - beta_2 (5e-2), beam envelope on 12 x-cells (k_2 = 2 k_1, 1e-12) and full field on 36; '
                    'generated power = sum of the port powers (1e-8) for both; no TE20 (symmetry, 1e-6; the mesh is '
                    'mirrored about y = a / 2, a plain Kuhn split gave 1.1e-5 in the full field); envelope vs full '
                    'field (5e-2). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_shg,
        max_wall_time=180.0),
    SelfTestCase(
        name='em3d_fem_thg_guide',
        label='em3d FEM: third-harmonic generation in a waveguide (beam envelope)',
        description='CPU: the guide three THG (TE10) coherence lengths long, isotropic chi3, beam envelope (12 x 6 x '
                    '2 cells): forward TE10 (mismatched) and TE30 (phase matched with the TE10 pump) powers at 3 omega vs the closed '
                    'form (8e-2); generated power = sum of the port powers (1e-8). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_thg,
        max_wall_time=180.0),
    SelfTestCase(
        name='em3d_fem_polarization_quadrature',
        label='em3d FEM: nonlinear polarisation moments',
        description='CPU: a constant E_z on a 2 x 2 x 1 cell mesh: the chi2 / chi3 polarisation moments equal the '
                    'uniform-current moments times P0 (1e-10: the rule is exact); a chi2 medium at harmonic 3 and a '
                    'wrong tensor shape refused. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_quadrature,
        max_wall_time=60.0),
)
