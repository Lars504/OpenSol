"""Self-tests of the beam-envelope driven solve (fem_envelope3d / fem.envelope3d in FEMPhysics3D.solve_driven; CPU,
specs() empty, check({}) on structured Kuhn meshes of the PEC rectangular waveguide of selftests_fem_ports3d): a guide
ten guide wavelengths long on one element per wavelength against the closed-form TE10 transmission and field, the
vanishing-k limit against the full field on every column (ports and a point dipole), the port-derived and the
direction wave vector agreeing, and the refusals."""
import cmath
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import SubChecks, max_relative_error
from .selftests_fem_ports3d import (_A, _B, _K0_TE10, _beta, _fem, _guide_mesh, _omega, _phase_error, _port,
                                    _power_errors)

_LONG_WAVELENGTHS = 10          # guide length in TE10 guide wavelengths at _K0_TE10
_LONG_CELLS = (10, 4, 2)        # one Kuhn cell per guide wavelength along x
_POWER_TOLERANCE = 1e-8         # lossless: sum |S_ij|^2 = 1 per column (the full-field identity holds unchanged)
_LONG_PHASE_TOLERANCE = 1e-1    # [rad] phase(S21) vs -beta L (~63 rad: ten guide wavelengths, closed-form beta)
_LONG_MATCH_TOLERANCE = 3e-2    # |S11| of the long empty guide
_FIELD_TOLERANCE = 8e-2         # E_z(x2) / E_z(x1) vs e^{-j beta (x2 - x1)} (the reflected wave adds 2 |S11|)
_LIMIT_INDEX = 1e-9             # phase index of the vanishing-k envelope
_LIMIT_TOLERANCE = 1e-6         # envelope (k -> 0) vs full field: S, outgoing waves, source power
_SOURCE_TOLERANCE = 1e-10       # 'port' vs 'direction' with the same k


def _long_guide():
    length = _LONG_WAVELENGTHS * 2.0 * math.pi / _beta(_K0_TE10).real
    return _guide_mesh(cells=_LONG_CELLS, length=length), length


def _ported(mesh, envelope=None, dipole=None, n_modes=1):
    """FEMPhysics3D with x_lo / x_hi ports, an optional BeamEnvelope3D and point dipole (along z, guide centre)."""
    from .fem_driven3d import PointDipole3D
    fem = _fem(mesh, {'x_lo': 'pmc', 'x_hi': 'pmc'})
    fem.add_boundary_term(_port('port1', 'x_lo', n_modes=n_modes))
    fem.add_boundary_term(_port('port2', 'x_hi', n_modes=n_modes))
    if dipole is not None:
        fem.add_source(PointDipole3D(dipole, (0.0, 0.0, 1.0), 1e-3, label='dipole'))
    fem.set_envelope(envelope)
    return fem


# ---- checks ----
def _check_long_guide(_):
    """Ten guide wavelengths on ten cells: power balance, |S11|, phase(S21) = -beta L, physical field phase."""
    from .fem_envelope3d import BeamEnvelope3D
    checks = SubChecks()
    add = checks.add_bound
    mesh, length = _long_guide()
    k0 = _K0_TE10
    beta = _beta(k0)
    fem = _ported(mesh, BeamEnvelope3D('port', port='port1'))
    solve = fem.solve_driven(_omega(k0))
    s = np.asarray(solve.scattering.s)
    add('power_balance', _power_errors(s), _POWER_TOLERANCE)
    add('reflection', float(abs(s[0, 0])), _LONG_MATCH_TOLERANCE)
    add('transmission_phase', _phase_error(s[1, 0], cmath.exp(-1j * beta * length)), _LONG_PHASE_TOLERANCE)
    # reciprocity of the envelope operator (L_k^T = L_-k, fem.envelope3d header): S(k)^T = S(-k), not S(k) = S(k)^T
    # (the port2 column of S(k) is a backward wave, its envelope e^{2 j beta x} unresolved on one cell per wavelength)
    reversed_s = np.asarray(_ported(mesh, BeamEnvelope3D('port', port='port2')).solve_driven(_omega(k0)).scattering.s)
    add('reciprocity', float(np.max(np.abs(s.T - reversed_s))), 1e-8)
    wave_vector = solve.info['wave_vector']
    add('wave_vector_along_x', abs(wave_vector[0] / fem.boundary_terms[0].modes[0].beta.real - 1.0)
        + abs(wave_vector[1]) + abs(wave_vector[2]), 1e-12)
    # the shown field is physical: E_z at the broad-side centre advances by e^{-j beta dx} (column port1)
    x = np.array([0.31, 0.47, 0.73]) * length
    points = np.stack([x, np.full(3, 0.5 * _A), np.full(3, 0.5 * _B)], axis=1)
    fem.show_driven_column('port1')
    e_z = fem.fields_at(points)['e'][:, 2]
    ratios = [e_z[index] / e_z[0] / cmath.exp(-1j * beta * (x[index] - x[0])) for index in (1, 2)]
    add('field_phase', max(abs(ratio - 1.0) for ratio in ratios), _FIELD_TOLERANCE)
    return checks.result(elements=mesh.n_elements, s=[[str(value) for value in row] for row in s],
                         field_ratios=[str(ratio) for ratio in ratios])


def _check_vanishing_k(_):
    """k -> 0 (direction x, phase index 1e-9): every column, outgoing wave and source power equal the full field."""
    from .fem_envelope3d import BeamEnvelope3D
    checks = SubChecks()
    add = checks.add_bound
    mesh = _guide_mesh()
    omega = _omega(_K0_TE10)
    dipole = (0.37 * 0.03, 0.43 * _A, 0.5 * _B)
    full = _ported(mesh, dipole=dipole, n_modes=2).solve_driven(omega)
    envelope = _ported(mesh, BeamEnvelope3D('direction', direction=(1.0, 0.0, 0.0), phase_index=_LIMIT_INDEX),
                       dipole=dipole, n_modes=2).solve_driven(omega)
    add('general_factor', float(envelope.info['symmetric']), 0.0)   # the envelope operator is not complex symmetric
    add('scattering', max_relative_error(np.asarray(envelope.scattering.s), np.asarray(full.scattering.s)),
        _LIMIT_TOLERANCE)
    add('solutions', max_relative_error(envelope.solutions, full.solutions), _LIMIT_TOLERANCE)
    add('outgoing', max(max_relative_error(envelope.outgoing[label], full.outgoing[label]) for label in full.outgoing),
        _LIMIT_TOLERANCE)
    add('source_power', abs(envelope.source_powers['dipole'] / full.source_powers['dipole'] - 1.0), _LIMIT_TOLERANCE)
    return checks.result(source_power=[full.source_powers['dipole'], envelope.source_powers['dipole']])


def _check_sources(_):
    """The port-derived wave vector and a direction with phase index Re(beta) / k0: the same system, the same S."""
    from .fem_envelope3d import BeamEnvelope3D
    checks = SubChecks()
    mesh, _ = _long_guide()
    omega = _omega(_K0_TE10)
    by_port = _ported(mesh, BeamEnvelope3D('port', port='port2')).solve_driven(omega)
    k = by_port.info['wave_vector']
    checks.add_bound('port2_points_inward', k[0], 0.0)   # x_hi: the inward normal is -x
    index = -k[0] / _K0_TE10
    by_direction = _ported(mesh, BeamEnvelope3D('direction', direction=(-1.0, 0.0, 0.0),
                                                phase_index=index)).solve_driven(omega)
    checks.add_bound('same_scattering', max_relative_error(np.asarray(by_direction.scattering.s),
                                                           np.asarray(by_port.scattering.s)), _SOURCE_TOLERANCE)
    reversed_k = _ported(mesh, BeamEnvelope3D('port', port='port1')).solve_driven(omega)
    checks.add_bound('direction_reversal_power', _power_errors(np.asarray(reversed_k.scattering.s)), _POWER_TOLERANCE)
    return checks.result(wave_vector=list(k))


def _check_refusals(_):
    """Envelope refusals: a port across k, a volume current, an unknown or evanescent port mode, the eigen path, a
    non-envelope object."""
    from .fem_driven3d import VolumeCurrent3D
    from .fem_envelope3d import BeamEnvelope3D
    checks = SubChecks()
    mesh = _guide_mesh()
    omega = _omega(_K0_TE10)

    def port_across_k():
        _ported(mesh, BeamEnvelope3D('direction', direction=(0.0, 1.0, 0.0))).solve_driven(omega)

    def volume_current():
        fem = _ported(mesh, BeamEnvelope3D('port', port='port1'))
        fem.add_source(VolumeCurrent3D(np.ones(mesh.n_elements, dtype=bool), (0.0, 0.0, 1.0)))
        fem.solve_driven(omega)

    def unknown_port():
        _ported(mesh, BeamEnvelope3D('port', port='nowhere')).solve_driven(omega)

    def evanescent_mode():   # TE20 is below cutoff at 1.5 pi / a
        _ported(mesh, BeamEnvelope3D('port', port='port1', mode=1), n_modes=2).solve_driven(omega)

    def eigen_assembly():
        _ported(mesh)._assemble(omega, eigen=True, wave_vector=(1.0, 0.0, 0.0))

    def not_an_envelope():
        _ported(mesh).set_envelope((1.0, 0.0, 0.0))

    def bad_settings():
        BeamEnvelope3D('direction', direction=(0.0, 0.0, 0.0))

    for name, function in (('port_across_k', port_across_k), ('volume_current', volume_current),
                           ('unknown_port', unknown_port), ('evanescent_mode', evanescent_mode),
                           ('eigen_assembly', eigen_assembly), ('bad_settings', bad_settings)):
        checks.add_raises(f'{name}_refused', function)
    checks.add_raises('not_an_envelope_refused', not_an_envelope, TypeError)
    return checks.result()


FEM_ENVELOPE_3D_CASES = (
    SelfTestCase(
        name='em3d_fem_envelope_long_guide',
        label='em3d FEM: beam envelope over ten guide wavelengths',
        description='CPU: the 20 x 10 mm PEC guide, ten TE10 guide wavelengths long at k0 = 1.5 pi / a, on 10 x 4 x 2 '
                    'Kuhn cells (one cell per guide wavelength along x: hopeless for the full field), quadratic '
                    'Nedelec, wave ports on x_lo / x_hi, beam envelope k = Re(beta) of port1: sum |S_ij|^2 = 1 '
                    '(1e-8), |S11| < 3e-2, phase(S21) = -beta L (1e-1 rad of ~63), reciprocity S(k)^T = S(-k) against '
                    'the envelope from port2 (1e-8), k = beta_port x, '
                    'the physical E_z at the broad-side centre advancing by e^{-j beta dx} (8e-2). error = number '
                    'of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_long_guide,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_envelope_vanishing_k',
        label='em3d FEM: beam envelope in the k -> 0 limit equals the full field',
        description='CPU: the 30 mm TE10 guide (8 x 4 x 2 cells), two-mode ports and a z dipole: with k = 1e-9 k0 '
                    'along x every column solution, the S matrix, the outgoing waves and the dipole power equal the '
                    'full-field solve (1e-6), solved by the general factor. error = number of failed sub-checks, '
                    'tolerance 0.',
        specs=lambda: {},
        check=_check_vanishing_k,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_envelope_sources',
        label='em3d FEM: beam-envelope wave vector from a port or a direction',
        description='CPU: the long guide: k from port2 points along -x, and a direction -x with phase index Re(beta) '
                    '/ k0 gives the same S (1e-10); k reversed (port1) still conserves power (1e-8). error = number of '
                    'failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_sources,
        max_wall_time=120.0),
    SelfTestCase(
        name='em3d_fem_envelope_refusals',
        label='em3d FEM: beam-envelope refusals',
        description='CPU: ValueError for a port face across k (direction y), a volume current, an unknown or '
                    'evanescent wave-vector port mode, an eigen assembly with a wave vector and a zero direction; '
                    'TypeError for a non-BeamEnvelope3D. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_refusals,
        max_wall_time=60.0),
)
