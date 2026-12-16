"""Model-layer pieces of the drift_diffusion small-signal (AC) analysis in the frequency_response study: the
small_signal_admittance monitor feature, its validation, the memory / run-time items of the complex solves and their
solve-method steps; imported by definition.py."""
import math
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES
from ...core.solve_method import HeldObject, MethodStep
from ...model.definition_helpers import (evaluates_to, frequency_response_values, frequency_sweep_counts,
                                         linear_solver_cudss)
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import factor_device_bytes, time_item_labels
from ...solvers.solve_steps import direct_solve_steps, sweep_frequency_count
from ...solvers.sparse_direct import expected_back_end

SMALL_SIGNAL_FEATURE = 'small_signal_admittance'
ADMITTANCE_SERIES = ('G', 'C', 'Y_abs', 'Y_phase', 'Y_re', 'Y_im')
_PHASE_DEGREES = 180.0 / math.pi
# host bytes per CSR entry of the small-signal analysis beside the factor: the real Jacobian (8), the unpinned
# reaction values (8) and their row / column indices (2 x 8), the complex equilibrated copy per frequency (16) and the
# unpinned pattern's slot map while it is built (8); uncalibrated
_HOST_BYTES_PER_ENTRY = 56
_ASSEMBLY_BYTES_PER_ENTRY = 64   # host bytes moved per CSR entry and frequency (complex copy, jwM, equilibration)
SMALL_SIGNAL_PART = 'small-signal'


# ---- feature ----
def _apply_admittance(ctx, solver, feature_spec, values, selection):
    """The reported terminal name ('' = the driven one) as the monitor object."""
    return str(values['terminal'])


def _admittance_result(session, solver, terminal, feature_spec, options):
    frequencies, admittance, name, drive, residual = solver.small_signal_admittance(terminal)
    omega = 2.0 * math.pi * frequencies
    per_depth = solver.current_unit[1:]   # '/m' per unit z length; '' whole ring (axisymmetric) or 3D
    series = {'G': admittance.real, 'C': admittance.imag / omega, 'Y_abs': np.abs(admittance),
              'Y_phase': np.angle(admittance) * _PHASE_DEGREES, 'Y_re': admittance.real, 'Y_im': admittance.imag}
    units = {'G': f'S{per_depth}', 'C': f'F{per_depth}', 'Y_abs': f'S{per_depth}', 'Y_phase': 'deg',
             'Y_re': f'S{per_depth}', 'Y_im': f'S{per_depth}'}
    return {'kind': 'xy', 'x': frequencies, 'x_label': 'Frequency', 'x_unit': 'Hz', 'y_label': 'Admittance',
            'series': series, 'series_units': units, 'terminal': name, 'drive': drive,
            'G_last': float(admittance[-1].real), 'C_last': float(admittance[-1].imag / omega[-1]),
            'current_sum': residual}


def _validate_admittance(vctx, physics_spec, feature_spec, values):
    """Warning outside a frequency_response study that solves the physics; error for a terminal that is no enabled
    ohmic_contact / gate."""
    path = feature_path(physics_spec, feature_spec)
    issues = []
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY or not vctx.spec.study.solves(physics_spec.name):
        issues.append(Issue('warning', path, f'{SMALL_SIGNAL_FEATURE} is filled only by a {FREQUENCY_RESPONSE_STUDY} '
                                             f'study that solves {physics_spec.name}: its result will be missing'))
    terminal = values.get('terminal') or ''
    terminals = {feature.name for feature in physics_spec.features
                 if feature.enabled and feature.type in ('ohmic_contact', 'gate', 'schottky_contact')}
    if terminal and terminal not in terminals:
        issues.append(Issue('error', path, f"terminal '{terminal}' is no enabled ohmic_contact or gate of "
                                           f"{physics_spec.name}; terminals: {', '.join(sorted(terminals)) or 'none'}"))
    return issues


ADMITTANCE_FEATURE = FeatureType(
    SMALL_SIGNAL_FEATURE, 'Small-signal admittance', 'monitor', None, result_kind='xy',
    params=(Param('terminal', 'str', '', label='Terminal',
                  help='ohmic_contact or gate whose AC current is reported; empty = the driven terminal (the '
                       'self-admittance). Exactly one contact / gate may have ac_voltage != 0.',
                  tip='Contact or gate whose current is reported; empty uses the driven one.'),),
    summary='Small-signal admittance Y = G + j omega C of a terminal versus frequency (capacitance-voltage and '
            'conductance curves). Needs a frequency response study.',
    description="frequency_response study. Result 'xy' versus frequency [Hz] of Y = I / V_ac: I the AC current into "
                'the device through `terminal` (conduction + displacement), V_ac the ac_voltage of the one driven '
                f"ohmic_contact / gate (exp(+j omega t)): series {', '.join(ADMITTANCE_SERIES)} (G = Re Y [S/m], C = "
                'Im Y / omega [F/m], |Y|, phase [deg], Re / Im Y; S and F of the whole ring when axisymmetric and '
                'of the device in 3D; x 2 per '
                'model mirror plane the terminal reaches, as the DC results). A transadmittance (terminal != the '
                'driven one) is the current into the device at that terminal: -Y of the self-admittance for a '
                'two-terminal device. Extras: terminal, drive, G_last / C_last (the highest frequency), current_sum '
                '(max |sum of every terminal current| / max |current|: Kirchhoff, ~1e-12). Low frequency: C = dQ / dV '
                'of the DC solution (depletion and diffusion capacitance).',
    apply=_apply_admittance, result=_admittance_result, validate=_validate_admittance,
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))


def small_signal_issues(vctx, physics_spec, path, held_features):
    """Error when the frequency_response study solves the physics and no enabled ohmic_contact / gate has an
    ac_voltage != 0 (held_features: the contact and gate feature type names)."""
    if vctx.study_type != FREQUENCY_RESPONSE_STUDY or not vctx.spec.study.solves(physics_spec.name):
        return []
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type in held_features):
            continue
        value = (feature.params or {}).get('ac_voltage', 0.0) if isinstance(feature.params, dict) else 0.0
        if evaluates_to(value, vctx.parameters, lambda number: number != 0.0):
            return []   # driven (an expression that does not evaluate: reported at the feature)
    return [Issue('error', path, f'the {FREQUENCY_RESPONSE_STUDY} study solves {physics_spec.name} as a small-signal '
                                 'analysis, but no ohmic_contact or gate has an ac_voltage != 0: set the drive, or '
                                 'leave the physics out of the study setting solved_physics (a stationary background '
                                 'physics)')]


# ---- estimates ----
def small_signal_memory_items(context, unknowns, csr_entries, superlu_bytes, newton_factor_bytes):
    """{'host_items', 'external_items', 'external_extra'} of the frequency_response small-signal analysis (empty in
    other studies): the host arrays and the complex LU (host SuperLU: superlu_bytes; cuDSS: on the device) beyond the
    Newton factor (newton_factor_bytes, its own item) that is freed before it. 'linearise' / 'assemble' / 'factor':
    the labels small_signal_steps' steps create."""
    if context.spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return {'host_items': [], 'external_items': [], 'external_extra': 0, 'linearise': [], 'assemble': [],
                'factor': []}
    host = [('small-signal Jacobian, reaction rows and complex copy', _HOST_BYTES_PER_ENTRY * csr_entries)]
    if linear_solver_cudss(context.solvers):
        permanent, extra = factor_device_bytes(unknowns, csr_entries, COMPLEX128_BYTES,
                                               3 if context.spec.is_3d else 2, False, symmetric=False)
        csr = ('small-signal host CSR (complex128)', COMPLEX128_CSR_ENTRY_BYTES * csr_entries)
        factor = ('cuDSS small-signal complex LU beyond the Newton LU freed before it (outside the cupy pool)',
                  max(int(permanent - newton_factor_bytes), 0))
        return {'host_items': host + [csr], 'external_items': [factor], 'external_extra': extra,
                'linearise': [host[0][0]], 'assemble': [csr[0]], 'factor': [factor[0]]}
    factor = ('small-signal complex LU beyond the Newton LU freed before it (SuperLU heuristic)',
              max(int(superlu_bytes - newton_factor_bytes), 0))
    return {'host_items': host + [factor], 'external_items': [], 'external_extra': 0,
            'linearise': [host[0][0]], 'assemble': [], 'factor': [factor[0]]}


def small_signal_time(context, unknowns, csr_entries, fill_scale=1.0, plan_share=1.0):
    """TimeEstimate (labelled SMALL_SIGNAL_PART) of the frequency_response small-signal solves: one complex
    factorisation and solve of the 'linear' role per frequency plus the host assembly; empty in other studies."""
    if context.study.type != FREQUENCY_RESPONSE_STUDY:
        return te.TimeEstimate(())
    points = frequency_sweep_counts(context)['points']
    cudss = linear_solver_cudss(context.solvers)
    linear = context.solver_work('linear', unknowns=float(unknowns), nnz=float(csr_entries),
                                 value_bytes=COMPLEX128_BYTES, rhs=1.0, dimensions=3 if context.spec.is_3d else 2,
                                 solves=points,
                                 solves_kind='exact', factorizations=points, factorizations_kind='exact',
                                 factor_scale=fill_scale, solve_scale=fill_scale,
                                 **({'device_values': True} if cudss else {'backend': 'cpu'}))
    # the role's counters add up the Newton factors too: no measured count of the (exact) frequency points, plan_share
    # of the plans
    linear = replace(linear, items=tuple(
        replace(item, counter_scale=plan_share) if item.unit == 'plan' else replace(item, counter=())
        for item in linear.items))
    assembly = te.TimeItem('complex assembly', 'frequency', points, 'exact',
                           (te.HostStream(_ASSEMBLY_BYTES_PER_ENTRY * csr_entries),
                            te.HostStream(FLOAT64_BYTES * 8 * unknowns)))
    return te.combine((te.TimeEstimate((assembly,)), linear)).labelled(SMALL_SIGNAL_PART)


def small_signal_back_end(context, unknowns, newton_back_end) -> str:
    """The 'linear' back end small_signal_time prices: the Newton one on cuDSS, else the host one of the cpu rule."""
    if linear_solver_cudss(context.solvers):
        return newton_back_end
    linear = context.solvers.get('linear')
    return ('scipy_splu' if linear is None else
            expected_back_end(linear.values.get('back_end', 'auto'), 'cpu', n_unknowns=int(unknowns)))


def small_signal_steps(context, unknowns, back_end, labels, priced) -> tuple:
    """MethodSteps of SmallSignalAnalysis after the DC solve (frequency_response; () in other studies): linearise the
    converged state, then per frequency the complex assembly, factorisation and solve on the 'linear' job (back_end:
    small_signal_back_end) and the terminal admittance. labels: small_signal_memory_items' step labels; priced: the
    run-time items of small_signal_time are named."""
    if context.spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return ()
    values = frequency_response_values(context.spec, context.registry, context.parameters) or {}
    points = sweep_frequency_count(values)
    time_labels = time_item_labels(back_end)

    def work(*names):
        return tuple(f'{SMALL_SIGNAL_PART}: {name}' for name in names) if priced else ()

    factorise, solved = direct_solve_steps(
        'linear', back_end, symmetric=False, factorised='at every frequency', keys=('ac_factorise', 'ac_solve'),
        solution=('Each solve gives the complex amplitudes of the potential and both carrier densities at that '
                  'frequency; each factorisation replaces the one before.'),
        factor=tuple(labels['factor']), factor_work=work(time_labels['factorisations']),
        solve_work=work(time_labels['solves']))
    factorise = replace(factorise, also_work=work(*time_labels['factor_extras']))
    return (
        MethodStep('linearise', 'Linearise the device at its operating point (small-signal)',
                   f'The real Newton factors are freed. The converged DC state gives the Jacobian of the '
                   f'{int(unknowns):,} unknowns and the carrier storage of the electron and hole rows (the Poisson '
                   'rows store no charge: the field follows the carriers at once). The AC voltages of the driven '
                   'contact or gate become the right-hand side on its held unknowns.',
                   creates=tuple(HeldObject(label) for label in labels['linearise']),
                   equation=(r'\mathbf{x}(t) &= \mathbf{x}_{0} + \mathrm{Re}\left( \delta \mathbf{x} \, '
                             r'\mathrm{e}^{j \omega t} \right) \\ \left( \mathcal{J} + j \omega \mathbf{M} \right) '
                             r'\delta \mathbf{x} &= \mathbf{b}'),
                   symbols=((r'\mathbf{x}_{0}', 'the converged DC state: potential, electron and hole densities'),
                            (r'\delta \mathbf{x}', 'their complex amplitudes at the drive frequency'),
                            (r'\omega', 'angular frequency, 2 pi times the frequency'), ('j', 'the imaginary unit'),
                            (r'\mathcal{J}', 'the Newton Jacobian of the DC state'),
                            (r'\mathbf{M}', 'the carrier storage: cell volume times (1 - change of the ionised dopants '
                                            'with the carrier density) on the free electron and hole rows, zero on '
                                            'the Poisson rows'),
                            (r'\mathbf{b}', 'the AC contact or gate voltage over the thermal voltage on the held '
                                            'potentials, zero elsewhere'),
                            ('t', 'time'))),
        MethodStep('ac_assemble', 'Build the complex matrix at each frequency',
                   f'At each of the {points} frequencies j omega M is added to the diagonal of the Jacobian and every '
                   'row is divided by its size, so that the factorisation sees rows of one scale.',
                   creates=tuple(HeldObject(label) for label in labels['assemble']),
                   work=work('complex assembly'),
                   equation=(r'\mathbf{A}(\omega) = \mathbf{R}^{-1} \left( \mathcal{J} + j \omega \mathbf{M} '
                             r'\right), \quad R_{ii} = \sum_{k} \left| \mathcal{J}_{ik} + j \omega M_{ik} \right|'),
                   symbols=((r'\mathbf{A}(\omega)', 'the complex matrix factorised at this frequency'),
                            (r'\mathbf{R}, R_{ii}', 'diagonal row scaling: the sum of the magnitudes of row i'),
                            (r'\mathcal{J}, \mathbf{M}', 'Jacobian and carrier storage of the linearisation'),
                            (r'\mathcal{J}_{ik}, M_{ik}', 'their entries in row i, column k'),
                            (r'j \omega', 'the imaginary unit times the angular frequency')),
                   diagram='frequency_sweep'),
        factorise, solved,
        MethodStep('admittance', 'Sum the terminal currents (admittance)',
                   'The rows of the held contact and gate sites give the AC current of each terminal: conduction '
                   'plus j omega times the charge it holds (displacement). Their sum is checked against zero '
                   '(Kirchhoff); the fields on the mesh stay the DC ones.',
                   equation=(r'Y = \frac{I_{c}}{V_{\text{ac}}} = G + j \omega C'),
                   symbols=(('Y', 'admittance of the reported terminal'),
                            ('I_{c}', 'its complex AC current, conduction plus displacement'),
                            (r'V_{\text{ac}}', 'the AC voltage of the driven contact or gate'),
                            ('G', 'conductance, the real part of Y'),
                            ('C', 'capacitance, the imaginary part of Y over omega'),
                            (r'j \omega', 'the imaginary unit times the angular frequency'))))
