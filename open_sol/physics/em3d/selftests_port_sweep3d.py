"""Self-tests of the em_fdtd_3d port sweep (port_sweep study, sparameters feature): the matrix assembly and the port
geometry on synthetic data, and the complete 2 x 2 matrix of a straight guide from one study."""
import math
from types import SimpleNamespace

import numpy as np

from ...core.constants import C0
from ...model.schema import PORT_SWEEP_STUDY, SelfTestCase
from ...model.selftest_helpers import SubChecks
from ...model.spec import (DomainSpec, FeatureSpec, GeometrySpec, MaterialSpec, MeshSpec, ModelSpec, PhysicsSpec,
                           SolverDefaultsSpec, StudySpec)

_PHYSICS_NAME = 'em'
_PHYSICS_TYPE = 'em_fdtd_3d'          # literal (selftests never import the definition)

# ---- straight guide, two ports ----
# the port modes are eigenmodes of the discrete guide (mode_ports3d header), so |S21| = 1 and the phase -beta_d d hold
# on a coarse mesh too: ~6 cells per wavelength in the core
_CELL = 50e-9                         # m
_SIZE = (1.4e-6, 1.3e-6, 1.2e-6)      # m window (28 x 26 x 24 cells) + _PML_CELLS per face
_PML_CELLS = 8
_CORE = (0.3e-6, 0.2e-6)              # m width (x), height (y)
_CORE_EPS = 12.0                      # n_eff of mode 1 above ~2: decays as exp(-11 / um) or faster in vacuum
_INPUT_Z, _OUTPUT_Z = 6 * _CELL, 18 * _CELL
# the output port on a cut plane, 0.45 um beside the core: the mode keeps < 1 % of its peak at the cut sides
_OUTPUT_RANGE = {'range_x': [0.1e-6, 1.3e-6], 'range_y': [0.1e-6, 1.2e-6]}
_BAND = {'wavelength_start': 0.97e-6, 'wavelength_stop': 1.03e-6, 'n_wavelengths': 3}
# estimated, not calibrated: a cut tail of 1 % in amplitude changes the overlaps by ~1e-4, the CPML returns ~1e-3 of the
# amplitude, the ring-down left at auto_shutoff 1e-6 is ~1e-3
_TRANSMISSION_TOLERANCE = 0.01        # ||S21| - 1|
_PHASE_TOLERANCE = 0.02               # rad of -beta_d d (~9 rad)
_REFLECTION_BOUND = 0.02              # |S11|, |S22|
_RECIPROCITY_TOLERANCE = 5e-3         # |S12 - S21|


def strip_port_sweep_spec():
    """Straight rectangular core along z in vacuum, ports 'input' (whole plane) and 'output' (cut plane)."""
    size_x, size_y, size_z = _SIZE
    width, height = _CORE
    core = {'x0': 0.5 * (size_x - width), 'x1': 0.5 * (size_x + width), 'y0': 0.5 * (size_y - height),
            'y1': 0.5 * (size_y + height), 'z0': 0.0, 'z1': size_z}
    return ModelSpec(
        title='Self-test: S matrix of a straight guide',
        domain=DomainSpec(size_x=size_x, size_y=size_y, size_z=size_z),
        geometry=[GeometrySpec('core', 'box', core)],
        materials=[MaterialSpec('core_material', properties={'eps_r': _CORE_EPS}, selection=['core'])],
        physics=[PhysicsSpec(_PHYSICS_NAME, _PHYSICS_TYPE, settings={'pml_cells': _PML_CELLS}, features=[
            FeatureSpec('smatrix', 'sparameters', [], {'ports': 'input:negative, output:positive',
                                                       'wavelength': 1.0e-6, 'bandwidth': 0.3}),
            FeatureSpec('input', 'mode_monitor', [], {'normal': 'z', 'position': _INPUT_Z, 'mode_number': 1, **_BAND}),
            FeatureSpec('output', 'mode_monitor', [], {'normal': 'z', 'position': _OUTPUT_Z, 'mode_number': 1,
                                                       **_OUTPUT_RANGE, **_BAND})])],
        mesh=MeshSpec(mode='uniform', dx=_CELL),
        study=StudySpec(type=PORT_SWEEP_STUDY, settings={'auto_shutoff': 1e-6, 'max_duration': 2e-13}),
        solver_defaults=SolverDefaultsSpec(backend='cpu'))


def _check_strip(results_by_name):
    """|S21|, its phase against the solver's discrete beta, S12 = S21, reflections, and the .s2p text read back."""
    from ...core.sparameters import from_touchstone
    from ...core.touchstone import parse_touchstone
    results = results_by_name['run']
    checks = SubChecks()
    sp = results.sparameters(_PHYSICS_NAME, 'smatrix')
    checks.add('complete', sp.complete and sp.ports == ('input', 'output') and sp.frequency.size == 3)
    table = results.result(_PHYSICS_NAME, 'smatrix')
    monitor = results.result(_PHYSICS_NAME, 'input')
    order = np.argsort(np.asarray(monitor['frequency']))
    beta = 2.0 * math.pi * sp.frequency / C0 * np.asarray(monitor['n_eff'])[order]
    expected = np.exp(-1j * beta * (_OUTPUT_Z - _INPUT_Z))
    s11, s12, s21, s22 = sp.s[:, 0, 0], sp.s[:, 0, 1], sp.s[:, 1, 0], sp.s[:, 1, 1]
    checks.add_error('transmission', np.max(np.abs(np.abs(s21) - 1.0)), _TRANSMISSION_TOLERANCE)
    checks.add_error('phase', np.max(np.abs(np.angle(s21 / expected))), _PHASE_TOLERANCE)
    checks.add_error('reciprocity', np.max(np.abs(s12 - s21)), _RECIPROCITY_TOLERANCE)
    checks.add_bound('reflection', max(np.max(np.abs(s11)), np.max(np.abs(s22))), _REFLECTION_BOUND)
    checks.add_error('power_sum', np.max(np.abs(np.asarray(table['power_sum']) - 1.0)), 2.5 * _TRANSMISSION_TOLERANCE)
    checks.add('decayed', list(table['excitation_stop']) == ['decayed', 'decayed'], list(table['excitation_steps']))
    checks.add('file_name', table.get('export_file') == 'smatrix.s2p', table.get('export_file'))
    back = from_touchstone(parse_touchstone(table['export_text'], 2))
    checks.add_error('file_round_trip', np.max(np.abs(back.s - sp.s)), 1e-10)
    checks.add('file_ports', back.ports == sp.ports and back.normalization == 'power')
    return checks.result(s21=[abs(value) for value in s21], phase_error=np.angle(s21 / expected).tolist())


# ---- assembly on synthetic waves (no run) ----
def _synthetic_waves():
    """(frequency (descending), S, A, B, valid) of 3 ports (two modes of one guide, one of another) with a wave entering
    at the idle ports too; the last frequency carries no signal in run 1."""
    rng = np.random.default_rng(7)
    count, n_f = 3, 5
    s = rng.normal(size=(n_f, count, count)) + 1j * rng.normal(size=(n_f, count, count))
    s = 0.2 * (s + np.swapaxes(s, 1, 2))
    amplitudes = np.eye(count) * (1.5 + 0.5j) + 0.1 * (rng.normal(size=(n_f, count, count))
                                                       + 1j * rng.normal(size=(n_f, count, count)))
    valid = np.ones((n_f, count), dtype=bool)
    valid[-1, 1] = False
    return np.linspace(3.1e14, 2.9e14, n_f), s, amplitudes, s @ amplitudes, valid


def _check_assembly(_results):
    from ...core.sparameters import from_touchstone, sparameter_result, sparameters_from_waves
    from ...core.touchstone import parse_touchstone
    from .mode_ports3d import port_span
    from .port_sweep3d import mode_signs, source_cell
    checks = SubChecks()
    frequency, s, a, b, valid = _synthetic_waves()
    ports, modes, planes = ('a1', 'a2', 'b1'), (1, 2, 1), ('z = 0', 'z = 0', 'z = 1')
    sp, diagnostics = sparameters_from_waves(frequency, a, b, valid, ports, modes, planes)
    checks.add_error('matrix', np.max(np.abs(sp.s - s[:-1][::-1])), 1e-12)
    checks.add_error('frequencies', np.max(np.abs(sp.frequency / frequency[:-1][::-1] - 1.0)), 1e-15)
    checks.add_error('dropped', abs(float(diagnostics['dropped'].sum()) / frequency[-1] - 1.0), 1e-15)
    checks.add_error('reciprocity_residual', np.max(diagnostics['reciprocity_residual']), 1e-12)
    ratio = np.abs(a[:-1] / np.einsum('fjj->fj', a[:-1])[:, None, :]) * (1.0 - np.eye(3))
    checks.add_error('termination_residual', np.max(np.abs(diagnostics['termination_residual'][::-1]
                                                           - ratio.max(axis=(1, 2)))), 1e-12)
    checks.add_error('power_sum', np.max(np.abs(diagnostics['power_sum']
                                                - np.sum(np.abs(sp.s) ** 2, axis=1))), 1e-12)
    text = sparameter_result(sp, 'device')
    back = from_touchstone(parse_touchstone(text['export_text'], 3))
    checks.add('file', text['export_file'] == 'device.s3p' and back.modes == modes and back.ports == ports)
    checks.add_error('file_matrix', np.max(np.abs(back.s - sp.s)), 1e-10)
    # one run missing (cancelled): the measured columns b_ij / a_jj, no file
    a_part, b_part = a.copy(), b.copy()
    a_part[:, :, 2] = b_part[:, :, 2] = np.nan
    part, _ = sparameters_from_waves(frequency, a_part, b_part, valid, ports, modes, planes, (True, True, False))
    column = (b[:-1, :, 0] / a[:-1, 0, 0][:, None])[::-1]
    checks.add_error('partial_column', np.max(np.abs(part.s[:, :, 0] - column)), 1e-12)
    checks.add('partial_no_file', 'export_note' in sparameter_result(part, 'device') and not part.complete)
    checks.add_raises('no_signal', lambda: sparameters_from_waves(frequency, a, b, np.zeros_like(valid), ports, modes,
                                                                  planes))
    checks.add_raises('same_mode_twice', lambda: sparameters_from_waves(frequency, np.ones_like(a), b, valid, ports,
                                                                        modes, planes))
    # source planes on window edges 8 ... 32: 3 cells out, fewer near the edge, none without room
    cells = [source_cell(edge, outward, (8, 32)) for edge, outward in
             ((14, 'negative'), (10, 'negative'), (9, 'negative'), (26, 'positive'), (30, 'positive'),
              (31, 'positive'))]
    checks.add('source_cells', cells == [11, 9, None, 28, 30, None], cells)
    # port normal to z on a 48 x 48 grid, window edges 8 ... 40: x cut on both sides, y from the window edge up to 30
    window = ((8, 40), (8, 40), (8, 32))
    span = port_span({0: (12, 36), 1: (8, 30)}, 2, (48, 48, 40), window)
    checks.add('span', span == ((11, 37, True, True), (0, 31, False, True)), repr(span))
    checks.add('span_whole', port_span({0: (8, 40)}, 2, (48, 48, 40), window) is None)
    # an odd mode returned with flipped signs is followed from the middle frequency
    profile = np.outer(np.sin(np.linspace(-3.0, 3.0, 8)), np.ones(6)) + 0j
    flips = np.array([1.0, -1.0, 1.0, 1.0, -1.0])
    monitor = SimpleNamespace(
        frequencies=np.linspace(3.1e14, 2.9e14, 5), span=None, normal_axis=2,
        physics=SimpleNamespace(engine=SimpleNamespace(widths=(np.ones(8), np.ones(6), np.ones(4)))),
        modes=[SimpleNamespace(ex=flip * profile, ey=0.0 * profile) for flip in flips])
    checks.add('mode_signs', bool(np.array_equal(mode_signs(monitor), flips)), mode_signs(monitor).tolist())
    return checks.result()


PORT_SWEEP_3D_CASES = (
    SelfTestCase(
        name='em3d_port_sweep_assembly',
        label='EM 3D: S matrix assembly of a port sweep, port planes',
        description='CPU, no run: core.sparameters.sparameters_from_waves on synthetic waves of 3 ports (two modes of '
                    'one guide, one of another; B = S A with a wave of ~10 % entering at the idle ports) recovers a '
                    'random symmetric S (1e-12), drops the frequency without signal in one run from every column, '
                    'reports termination and reciprocity residuals and power sums (1e-12), writes and reads the .s3p '
                    'text (1e-10); a missing run leaves b_ij / a_jj columns and no file; no signal and dependent '
                    'excitations raise. Source planes 3 cells outside their monitor (fewer, or none, near the window '
                    'edge), the cell range of a cut port plane, the sign of a mode followed over frequency. error = '
                    'number of failed sub-checks, tolerance 0.',
        specs=lambda: {},
        check=_check_assembly,
        max_wall_time=10.0),
    SelfTestCase(
        name='em3d_port_sweep_strip',
        label='EM 3D: complete S matrix of a straight guide from one study',
        description='One port_sweep study (cpu backend) of a 0.3 x 0.2 um eps 12 core in vacuum, 50 nm cells, ports '
                    '0.6 um apart, the second on a cut plane (range_x, range_y), 0.97-1.03 um: the 2 x 2 matrix '
                    'against S21 = exp(-j beta_d d) with the discrete beta_d of the port solve (||S21| - 1| '
                    f'{_TRANSMISSION_TOLERANCE:g}, phase {_PHASE_TOLERANCE:g} rad), S12 = S21 as complex numbers '
                    f'({_RECIPROCITY_TOLERANCE:g}: a record or field left over from the first excitation breaks it), '
                    f'|S11|, |S22| below {_REFLECTION_BOUND:g}, power sums, both pulses decayed, the .s2p text '
                    'read back (1e-10). The port modes are eigenmodes of the discrete guide, so the coarse mesh '
                    'does not enter; the tolerances are estimates of the CPML reflection, the cut mode tail and the '
                    'pulse end, not calibrated. error = number of failed sub-checks, tolerance 0.',
        specs=lambda: {'run': strip_port_sweep_spec()},
        check=_check_strip,
        max_wall_time=180.0),
)
