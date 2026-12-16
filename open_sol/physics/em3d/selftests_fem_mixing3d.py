"""Self-tests of the coupled nonlinear mixing on tetrahedra (fem_mixing3d through FEMPhysics3D.solve_driven(keep_channel)
and NonlinearMixing3D.solve; CPU, specs() empty, check({}) on the mirrored Kuhn meshes of the PEC rectangular guide of
selftests_fem_nonlinear3d, a x b = 20 x 5 mm, beam envelope from port1): depleted SHG against the tanh law, SFG / DFG
Manley-Rowe and the low-power closed form, Kerr self- and cross-phase, two-photon absorption, the exact tangent and
the refusals."""
import math

import numpy as np

from ...core.constants import C0, EPS0, MU0
from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks
from .selftests_fem_nonlinear3d import _A, _B, _K0, _beta, _mesh, _mode_amplitude_squared, _physics

_D33 = 2.5e-11                   # [m/V] chi_zzz = 2 d33
_CHI3 = 2.0e-19                  # [m^2/V^2] isotropic chi_xxxx (Kerr / TPA)
_TOLERANCE = 1e-10               # iteration tolerance of the checks (channel-solve residual floor 1e-10)
_SHG_LENGTH = 0.4                # [m] depleted SHG guide
# one z cell everywhere: TE_m0 fields are z-invariant
_SHG_CELLS = (20, 8, 1)          # 8 y cells: TE20 at 2 omega resolved (phase matching 2 beta_1 = beta_20 exact)
_SHG_STRENGTH = 1.2              # kappa sqrt(P0) L: P_SH = P0 tanh^2(1.2) = 0.69 P0
_KERR_LENGTH = 1.0               # [m] Kerr / TPA guide: the closed forms are first order in the nonlinear dbeta / beta
_KERR_CELLS = (16, 4, 1)         # (= phase / (beta L) = 0.85 % at 1 rad): measured 1.2 % low (0.25 m: 4.5 %)
_MIX_CELLS = (12, 4, 1)         # SFG / DFG over three coherence lengths (as the undepleted SHG test)
_ANALYTIC_TOLERANCE = 3e-2       # tanh law, Kerr / XPM phase, TPA transmission and phase
_LOW_POWER_TOLERANCE = 5e-2      # SFG at low power vs the coupled-mode closed form (mesh)
_BALANCE_TOLERANCE = 1e-8        # per channel: outgoing - incident = exchanged power (discrete identity)
_MANLEY_ROWE_TOLERANCE = 1e-9    # W_c / omega_c equal (photon flux) for a real Kleinman tensor
_METHOD_TOLERANCE = 1e-6         # picard vs newton
_UNDEPLETED_TOLERANCE = 1e-5     # low-power depleted SHG vs the undepleted harmonic solve
_TANGENT_TOLERANCE = 1e-6        # central difference of mixing_moments vs the product-rule tangent


def _impedance(k0, m=1):
    """Z_TE = omega mu0 / beta of TE_m0 at free-space k0."""
    return k0 * C0 * MU0 / _beta(k0, m)


def _uniform_medium(mesh, order, chi=None, factor=None):
    from .fem_nonlinear3d import NonlinearMedium3D
    if order == 2:
        tensor = np.zeros((3, 3, 3))
        tensor[2, 2, 2] = 2.0 * _D33
        return NonlinearMedium3D('chi2', 2, tensor, np.ones(mesh.n_elements, dtype=bool), factor)
    from ..nlfd.tensors import chi3_isotropic
    return NonlinearMedium3D('chi3', 3, chi3_isotropic(_CHI3 if chi is None else chi),
                             np.ones(mesh.n_elements, dtype=bool))


def _poling(mesh):
    """sign(a / 2 - y) per element centroid (the mirrored mesh has a node plane at y = a / 2)."""
    centroids = mesh.points[mesh.tets].mean(axis=1)
    return np.where(centroids[:, 1] < 0.5 * _A, 1.0, -1.0)


def _run(fem, omega, mixings, media):
    """(pump DrivenSolve3D, [record per mixing]) of one pump frequency: the solve_driven(keep_channel) pump channel
    shared by every mixing, then released."""
    solve = fem.solve_driven(omega, keep_channel=True)
    try:
        records = [mixing.solve(fem, solve, fem.driven_channel, media)[0] for mixing in mixings]
    finally:
        fem.release_channel()
    return solve, records


def _mode(point, channel, port, rank):
    """Index of the mode of `port` in `channel` with the rank-th largest Re n_eff (0: TE10)."""
    n_eff = np.real(np.asarray(point['term_results'][channel][port]['n_eff']))
    return int(np.argsort(-n_eff)[rank])


def _power(point, channel, port, rank=0):
    return float(point['port_powers'][channel][port][_mode(point, channel, port, rank)])


def _phase(point, channel, port, rank=0):
    return float(point['nonlinear_phase'][channel][port][_mode(point, channel, port, rank)])


def _outgoing(point, channel):
    return sum(float(np.sum(powers)) for powers in point['port_powers'][channel].values())


def _balance(checks, name, point, inputs):
    """Per channel |outgoing - incident - W_c| / max(incident, |W_c|) (inputs: {channel: incident power})."""
    for channel, exchanged in point['exchanged_power'].items():
        incident = inputs.get(channel, 0.0)
        scale = max(incident, abs(exchanged))
        checks.add_bound(f'{name}_balance_{channel}', abs(_outgoing(point, channel) - incident - exchanged) / scale,
                         _BALANCE_TOLERANCE)


def _manley_rowe(checks, name, point, channels):
    """W_c / omega_c of every channel equal up to the sign of its photon flux (signs: +1 gains with the generated
    channel, -1 loses), relative to the generated channel's."""
    fluxes = {channel: sign * point['exchanged_power'][channel] / omega for channel, (omega, sign) in channels.items()}
    reference = max(abs(value) for value in fluxes.values())
    for channel, value in fluxes.items():
        checks.add_bound(f'{name}_manley_rowe_{channel}', abs(value - max(fluxes.values())) / reference,
                         _MANLEY_ROWE_TOLERANCE)


# ---- depleted SHG ----
def shg_kappa():
    """kappa [1/(sqrt(W) m)] of TE10(omega) -> TE20(2 omega) through chi_zzz = 2 d33 poled sign(a/2 - y): dA_2/dx =
    -j kappa A_1^2, dA_1/dx = -j kappa A_2 A_1^*, overlap int sign sin^2(u) sin(2u) dy dz = a b / pi."""
    omega = _K0 * C0
    pump = _mode_amplitude_squared(omega, _beta(_K0))
    harmonic = _mode_amplitude_squared(2.0 * omega, _beta(2.0 * _K0, 2))
    return 2.0 * omega * EPS0 * _D33 * math.sqrt(harmonic) * pump * (_A * _B / math.pi) / 4.0


def _check_shg_depleted(_):
    """Depleted SHG tanh law (picard power sweep low -> P0, newton at P0), port balance, the low-power limit vs the
    undepleted harmonic solve."""
    from .fem_mixing3d import NonlinearMixing3D
    from .fem_nonlinear3d import HarmonicGeneration3D
    from .fem_solver3d import FEMResonancePhysics3D
    from types import SimpleNamespace
    checks = SubChecks()
    power = (_SHG_STRENGTH / (shg_kappa() * _SHG_LENGTH)) ** 2
    low = 1e-6 * power
    mesh = _mesh(_SHG_CELLS, _SHG_LENGTH)
    fem = _physics(mesh, True)
    media = [_uniform_medium(mesh, 2, factor=_poling(mesh))]
    picard = NonlinearMixing3D('picard', 'shg', pump='port1:1', power_sweep=(low, power), tolerance=_TOLERANCE,
                               max_iterations=300)
    newton = NonlinearMixing3D('newton', 'shg', pump='port1:1', pump_power=power, method='newton',
                               tolerance=_TOLERANCE, max_iterations=40)
    omega = _K0 * C0
    _, (picard_record, newton_record) = _run(fem, omega, (picard, newton), media)
    low_point, point = picard_record['points']
    expected_sh = power * math.tanh(_SHG_STRENGTH) ** 2
    expected_pump = power / math.cosh(_SHG_STRENGTH) ** 2
    sh, pump = _power(point, 'sh', 'port2', 1), _power(point, 'pump', 'port2', 0)   # TE20 at 2 omega, TE10 at omega
    checks.add_relative('sh_forward_tanh', sh, expected_sh, _ANALYTIC_TOLERANCE)
    checks.add_relative('pump_forward_sech', pump, expected_pump, _ANALYTIC_TOLERANCE)
    checks.add_bound('sh_te10_not_generated', _power(point, 'sh', 'port2', 0) / sh, 1e-6)
    _balance(checks, 'picard', point, {'pump': power})
    checks.add_bound('kleinman_sum', abs(sum(point['exchanged_power'].values())) / point['exchanged_power']['sh'],
                     _MANLEY_ROWE_TOLERANCE)
    newton_point = newton_record['points'][0]
    checks.add_relative('newton_vs_picard', _power(newton_point, 'sh', 'port2', 1), sh, _METHOD_TOLERANCE)
    _balance(checks, 'newton', newton_point, {'pump': power})
    # the undepleted harmonic of a 1 W pump (fem_nonlinear3d through FEMResonancePhysics3D._solve_generation)
    solve = fem.solve_driven(omega)
    holder = SimpleNamespace(fem=fem, nonlinear_media=media, last_generated_info={})
    record, _ = FEMResonancePhysics3D._solve_generation(holder, HarmonicGeneration3D('h', 2, pump='port1:1'), solve)
    n_eff = np.real(np.asarray(record['term_results']['port2']['n_eff']))
    undepleted = float(record['port_powers']['port2'][np.argsort(-n_eff)[1]])
    checks.add_relative('low_power_vs_undepleted', _power(low_point, 'sh', 'port2', 1) / low ** 2, undepleted,
                        _UNDEPLETED_TOLERANCE)
    fem.release()
    return checks.result(power=power, sh=sh, expected_sh=expected_sh, pump=pump, expected_pump=expected_pump,
                         picard_sweeps=point['sweeps'], newton_steps=newton_point['sweeps'],
                         newton_products=newton_point['jacobian_products'])


# ---- SFG / DFG ----
def sfg_constant(k1, k2, length):
    """C [1/W] of the forward TE10 sum-frequency power P_3 = C P_1 P_2 (uniform chi_zzz = 2 d33, P_3 = 2 eps0 d33
    E_1 E_2: (1/16) (2 omega_3 eps0 d33)^2 E_3^2 E_1^2 E_2^2 (4 a b / (3 pi))^2 |int e^{-j delta x} dx|^2)."""
    k3 = k1 + k2
    beta1, beta2, beta3 = _beta(k1), _beta(k2), _beta(k3)
    squares = [_mode_amplitude_squared(k * C0, beta) for k, beta in ((k1, beta1), (k2, beta2), (k3, beta3))]
    delta = beta1 + beta2 - beta3
    mismatch = (2.0 * math.sin(0.5 * delta * length) / delta) ** 2
    return ((2.0 * k3 * C0 * EPS0 * _D33) ** 2 * math.prod(squares) * (4.0 * _A * _B / (3.0 * math.pi)) ** 2
            * mismatch / 16.0)


def _check_sfg_dfg(_):
    """SFG at low power vs the closed form; SFG and DFG at ~20 % conversion: Manley-Rowe and the port balance."""
    from .fem_mixing3d import NonlinearMixing3D
    checks = SubChecks()
    k1, k2 = _K0, 1.5 * math.pi / _A
    k3 = k1 + k2
    length = 3.0 * math.pi / abs(_beta(k1) + _beta(k2) - _beta(k3))
    constant = sfg_constant(k1, k2, length)
    high, low = 0.2 / constant, 1e-4 * 0.2 / constant
    mesh = _mesh(_MIX_CELLS, length)
    fem = _physics(mesh, True)
    media = [_uniform_medium(mesh, 2)]
    second = 2.0 * math.pi / k2
    mixings = [NonlinearMixing3D(label, 'sfg', pump='port1:1', pump_power=power, second_pump='port1:1',
                                 second_wavelength=second, second_power=power, tolerance=_TOLERANCE,
                                 max_iterations=200) for label, power in (('low', low), ('high', high))]
    _, (low_record, high_record) = _run(fem, k1 * C0, mixings, media)
    low_point, point = low_record['points'][0], high_record['points'][0]
    checks.add_relative('sfg_low_power', _power(low_point, 'sum', 'port2', 0), constant * low * low,
                        _LOW_POWER_TOLERANCE)
    omegas = {'pump': (k1 * C0, -1.0), 'second': (k2 * C0, -1.0), 'sum': (k3 * C0, 1.0)}
    _manley_rowe(checks, 'sfg', point, omegas)
    _balance(checks, 'sfg', point, {'pump': high, 'second': high})
    sfg_conversion = _power(point, 'sum', 'port2', 0) / high
    # DFG: pump at omega_3, signal at omega_1 -> idler at omega_2
    dfg = NonlinearMixing3D('dfg', 'dfg', pump='port1:1', pump_power=high, second_pump='port1:1',
                            second_wavelength=2.0 * math.pi / k1, second_power=high, tolerance=_TOLERANCE,
                            max_iterations=200)
    _, (dfg_record,) = _run(fem, k3 * C0, (dfg,), media)
    dfg_point = dfg_record['points'][0]
    _manley_rowe(checks, 'dfg', dfg_point, {'pump': (k3 * C0, -1.0), 'second': (k1 * C0, 1.0),
                                            'idler': (k2 * C0, 1.0)})
    _balance(checks, 'dfg', dfg_point, {'pump': high, 'second': high})
    checks.add_bound('signal_amplified', dfg_point['exchanged_power']['second'], 0.0, at_least=True)
    fem.release()
    return checks.result(constant=constant, sfg_conversion=sfg_conversion, sfg_sweeps=point['sweeps'],
                         dfg_sweeps=dfg_point['sweeps'], exchanged=point['exchanged_power'],
                         dfg_exchanged=dfg_point['exchanged_power'])


# ---- Kerr and TPA ----
def kerr_gamma(k0, chi3):
    """gamma [1/(W m)] of TE10 self-phase modulation through isotropic chi3: (9/8) omega eps0 chi3 Z^2 / (a b)."""
    return 9.0 / 8.0 * k0 * C0 * EPS0 * chi3 * _impedance(k0) ** 2 / (_A * _B)


def xpm_gamma(k_probe, k_pump, chi3):
    """gamma_x of a weak TE10 probe under a TE10 pump: (9/4) omega_s eps0 chi3 Z_s Z_p / (a b)."""
    return 9.0 / 4.0 * k_probe * C0 * EPS0 * chi3 * _impedance(k_probe) * _impedance(k_pump) / (_A * _B)


def _check_kerr(_):
    """SPM phase gamma P L = 1 rad and XPM of a weak probe at k2 = 1.5 pi / a; lossless: outgoing = incident."""
    from .fem_mixing3d import NonlinearMixing3D
    checks = SubChecks()
    gamma = kerr_gamma(_K0, _CHI3)
    power = 1.0 / (gamma * _KERR_LENGTH)
    probe_k = 1.5 * math.pi / _A
    probe = 1e-6 * power
    mesh = _mesh(_KERR_CELLS, _KERR_LENGTH)
    fem = _physics(mesh, True)
    mixing = NonlinearMixing3D('kerr', 'kerr', pump='port1:1', pump_power=power, second_pump='port1:1',
                               second_wavelength=2.0 * math.pi / probe_k, second_power=probe, tolerance=_TOLERANCE,
                               max_iterations=200)
    _, (record,) = _run(fem, _K0 * C0, (mixing,), [_uniform_medium(mesh, 3)])
    point = record['points'][0]
    spm = abs(_phase(point, 'pump', 'port2'))
    xpm = abs(_phase(point, 'second', 'port2'))
    expected_xpm = xpm_gamma(probe_k, _K0, _CHI3) * power * _KERR_LENGTH
    checks.add_relative('spm_phase', spm, 1.0, _ANALYTIC_TOLERANCE)
    checks.add_relative('xpm_phase', xpm, expected_xpm, _ANALYTIC_TOLERANCE)
    _balance(checks, 'kerr', point, {'pump': power, 'second': probe})
    checks.add_bound('lossless', abs(point['nonlinear_absorbed_power']) / power, _BALANCE_TOLERANCE)
    fem.release()
    return checks.result(power=power, spm=spm, xpm=xpm, expected_xpm=expected_xpm, sweeps=point['sweeps'])


def _check_tpa(_):
    """Complex chi3 with Re gamma = 2 |Im gamma|, 2 |Im gamma| P0 L = 1: T = 1 / 2, phase ln 2, absorbed = incident -
    outgoing = -sum W."""
    from .fem_mixing3d import NonlinearMixing3D
    checks = SubChecks()
    chi3 = _CHI3 * (1.0 - 0.5j)   # Im chi3 < 0: loss
    gamma = kerr_gamma(_K0, 1.0) * chi3
    power = 1.0 / (2.0 * abs(gamma.imag) * _KERR_LENGTH)
    mesh = _mesh(_KERR_CELLS, _KERR_LENGTH)
    fem = _physics(mesh, True)
    mixing = NonlinearMixing3D('tpa', 'kerr', pump='port1:1', pump_power=power, tolerance=_TOLERANCE,
                               max_iterations=200)
    _, (record,) = _run(fem, _K0 * C0, (mixing,), [_uniform_medium(mesh, 3, chi=chi3)])
    point = record['points'][0]
    transmission = _power(point, 'pump', 'port2') / power
    phase = abs(_phase(point, 'pump', 'port2'))
    checks.add_relative('transmission', transmission, 0.5, _ANALYTIC_TOLERANCE)
    checks.add_relative('phase', phase, math.log(2.0), _ANALYTIC_TOLERANCE)
    absorbed = point['nonlinear_absorbed_power']
    checks.add_relative('absorbed_balance', power - _outgoing(point, 'pump'), absorbed, _BALANCE_TOLERANCE)
    fem.release()
    return checks.result(power=power, transmission=transmission, phase=phase, absorbed=absorbed,
                         sweeps=point['sweeps'])


# ---- tangent and refusals ----
def _check_tangent(_):
    """mixing_moments' product-rule tangent vs a central difference (real step) for every target of an SFG table of a
    chi2 and a complex chi3 medium (conjugated slots: DFG back-action, SPM / XPM), random fields."""
    from ..nlfd.mixing import build_mixing_table
    from .fem_mixing3d import media_tensors, mixing_channels, mixing_moments
    from .fem_nonlinear3d import medium_elements
    checks = SubChecks()
    mesh = _mesh((2, 2, 1), 0.01)
    fem = _physics(mesh, False)
    media = [_uniform_medium(mesh, 2), _uniform_medium(mesh, 3, chi=_CHI3 * (1.0 - 0.3j))]
    channels, _ = mixing_channels('sfg', 2.0 * math.pi / _K0, 2.0 * math.pi / (1.5 * math.pi / _A))
    table = build_mixing_table(channels, media_tensors(media))
    by_name = {medium.label: (medium, medium_elements(fem, medium)) for medium in media}
    generator = np.random.default_rng(7)
    n_dofs = fem.dofs.n_dofs

    def random_fields():
        return {index: 1e6 * (generator.standard_normal(n_dofs) + 1j * generator.standard_normal(n_dofs))
                for index in range(len(channels))}

    fields, tangent = random_fields(), random_fields()
    step = 1e-4
    for target in range(len(channels)):
        terms = table.terms_for(target)
        if not terms:
            continue
        exact = mixing_moments(fem, fields, terms, by_name, tangent=tangent)
        plus = mixing_moments(fem, {index: fields[index] + step * tangent[index] for index in fields}, terms, by_name)
        minus = mixing_moments(fem, {index: fields[index] - step * tangent[index] for index in fields}, terms, by_name)
        difference = (plus - minus) / (2.0 * step)
        error = float(np.max(np.abs(difference - exact)) / np.max(np.abs(exact)))
        checks.add_bound(f'tangent_{channels[target].name}', error, _TANGENT_TOLERANCE,
                         processes=sorted({term.process for term in terms}))
    return checks.result()


def _check_refusals(_):
    """Mirror faces and Bloch k != 0 refused (harmonic_generation and nonlinear_mixing share the rule), nedelec_krylov
    refused, the process / input combinations and a DFG input above the pump refused, an inexact term found."""
    from ...solvers.nedelec_krylov import NedelecKrylovSolver
    from ..nlfd.mixing import build_mixing_table
    from .boundaries3d import BoundaryConfig3D
    from .fem3d import FEMPhysics3D
    from .fem_mixing3d import NonlinearMixing3D, inexact_terms, media_tensors, mixing_channels
    from .fem_nonlinear3d import boundary_config_issue
    checks = SubChecks()
    walls = {'x_lo': 'pmc', 'x_hi': 'pmc', 'y_lo': 'pec', 'y_hi': 'pec', 'z_lo': 'pec', 'z_hi': 'pec'}
    checks.add('plain_walls_accepted', boundary_config_issue(BoundaryConfig3D(walls)) is None)
    checks.add('mirror_refused', boundary_config_issue(BoundaryConfig3D({**walls, 'y_lo': 'symmetric'})) is not None)
    periodic = {**walls, 'x_lo': 'periodic', 'x_hi': 'periodic'}
    checks.add('bloch_refused', boundary_config_issue(BoundaryConfig3D(periodic, bloch_k=(10.0, 0.0, 0.0)))
               is not None)
    checks.add('bloch_zero_accepted', boundary_config_issue(BoundaryConfig3D(periodic)) is None)
    mesh = _mesh((2, 2, 1), 0.01)
    count = mesh.n_elements
    eps, inverse_mu, pec = (np.ones((count, 3), dtype=np.complex128), np.ones(count, dtype=np.complex128),
                            np.zeros(count, dtype=bool))
    krylov = FEMPhysics3D(mesh, BoundaryConfig3D(walls), materials=lambda omega: (eps, inverse_mu, pec),
                          element_order=2, linear_solver=NedelecKrylovSolver())
    checks.add('krylov_issue', krylov.mixing_solver_issue() is not None)
    checks.add_raises('krylov_refused', lambda: krylov.prepare_mixing_channel(_K0 * C0, [], None, ('mixing', 'x', 'y')))
    checks.add_raises('sfg_needs_second', lambda: NonlinearMixing3D('m', 'sfg'))
    checks.add_raises('shg_refuses_second', lambda: NonlinearMixing3D('m', 'shg', second_pump='port1',
                                                                      second_wavelength=1e-6))
    checks.add_raises('unknown_show', lambda: NonlinearMixing3D('m', 'shg', show='idler'))
    checks.add_raises('dfg_second_above_pump', lambda: mixing_channels('dfg', 1.0e-6, 0.8e-6))
    channels, _ = mixing_channels('kerr', 3.0e-6, 1.0e-6)   # THG of the pump lands on the second input by frequency
    table = build_mixing_table(channels, media_tensors([_uniform_medium(mesh, 3)]))
    checks.add('inexact_term_found', bool(inexact_terms(table)), inexact_terms(table))
    return checks.result()


FEM_MIXING_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_shg_depleted',
        label='em3d FEM: depleted second-harmonic generation (tanh law)',
        description='CPU: PEC guide 20 x 5 mm, 0.4 m along x (20 x 8 x 1 cells, beam envelope), chi_zzz = 2 d33 '
                    'poled sign(a/2 - y), TE10 at k0 = 1.25 pi / a exactly phase matched to TE20 at 2 omega: at '
                    'kappa sqrt(P0) L = 1.2 the forward SH (TE20) power P0 tanh^2(1.2) and pump P0 sech^2(1.2) '
                    '(3e-2), no TE10 at 2 omega (1e-6), per channel outgoing - incident = exchanged power (1e-8), sum '
                    'of the exchanged powers 0 (1e-9), newton vs picard (1e-6), the low-power point (1e-6 P0) vs the '
                    'undepleted harmonic solve (1e-5). error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_shg_depleted,
        max_wall_time=600.0),
    SelfTestCase(
        name='em3d_fem_sfg_dfg',
        label='em3d FEM: sum- and difference-frequency generation (Manley-Rowe)',
        description='CPU: the guide three SFG coherence lengths long (k1 = 1.25 pi / a, k2 = 1.5 pi / a, uniform '
                    'chi_zzz, beam envelope): low-power sum power vs the coupled-mode closed form (5e-2); at ~20 % '
                    'conversion SFG and DFG (pump omega_3, signal omega_1): W_c / omega_c equal in magnitude (1e-9), '
                    'per channel port balance (1e-8), the DFG signal amplified. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_sfg_dfg,
        max_wall_time=600.0),
    SelfTestCase(
        name='em3d_fem_kerr_phase',
        label='em3d FEM: Kerr self- and cross-phase modulation in a waveguide',
        description='CPU: isotropic real chi3 in the guide (1 m, 16 x 4 x 1 cells, beam envelope), TE10 pump with '
                    'gamma P L = 1 rad, gamma = (9/8) omega eps0 chi3 Z^2 / (a b): the nonlinear transmission phase '
                    '(3e-2); a weak probe at k2 = 1.5 pi / a: XPM phase (9/4) omega_s eps0 chi3 Z_s Z_p P L / (a b) '
                    '(3e-2); lossless port balance (1e-8). Both phases are first-order perturbation results: the '
                    'self-consistent solve lies ~1.4 dbeta / beta below them (dbeta / beta = 0.85 % here: the field '
                    'per watt drops with Z = omega mu0 / beta and the dispersion is concave). error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_kerr,
        max_wall_time=600.0),
    SelfTestCase(
        name='em3d_fem_two_photon_absorption',
        label='em3d FEM: two-photon absorption in a waveguide',
        description='CPU: the Kerr guide (1 m), complex chi3 with Re gamma = 2 |Im gamma| and 2 |Im gamma| P0 L = 1: '
                    'transmission 1 / 2 '
                    'and nonlinear phase ln 2 (3e-2), absorbed power -sum W = incident - outgoing (1e-8). error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_tpa,
        max_wall_time=600.0),
    SelfTestCase(
        name='em3d_fem_mixing_tangent',
        label='em3d FEM: nonlinear mixing Jacobian (product rule)',
        description='CPU: mixing_moments tangent of every SFG channel (chi2 SFG / DFG back-action, complex chi3 SPM / '
                    'XPM) vs a central difference with a real step on random fields (1e-6). error = number of failed '
                    'sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_tangent,
        max_wall_time=60.0),
    SelfTestCase(
        name='em3d_fem_mixing_refusals',
        label='em3d FEM: nonlinear mixing refusals',
        description='CPU: mirror faces and Bloch k != 0 refused (harmonic_generation and nonlinear_mixing), Bloch k = '
                    '0 accepted, the nedelec_krylov solver, an SFG without second input, an SHG with one, an unknown '
                    'shown channel and a DFG second input above the pump frequency refused; a term landing by '
                    'frequency only found (refused under the beam envelope). error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_refusals,
        max_wall_time=60.0),
)
