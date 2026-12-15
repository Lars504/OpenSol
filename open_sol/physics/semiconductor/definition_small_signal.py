"""Model-layer pieces of the drift_diffusion small-signal (AC) analysis in the frequency_response study: the
small_signal_admittance monitor feature, its validation and the memory / run-time items of the complex solves;
imported by definition.py."""
import math
from dataclasses import replace

import numpy as np

from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH, TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.memory_estimate import COMPLEX128_BYTES, COMPLEX128_CSR_ENTRY_BYTES, FLOAT64_BYTES
from ...model.definition_helpers import evaluates_to, frequency_sweep_counts, linear_solver_cudss
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import factor_device_bytes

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
    Newton factor (newton_factor_bytes, its own item) that is freed before it."""
    if context.spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return {'host_items': [], 'external_items': [], 'external_extra': 0}
    host = [('small-signal Jacobian, reaction rows and complex copy', _HOST_BYTES_PER_ENTRY * csr_entries)]
    if linear_solver_cudss(context.solvers):
        permanent, extra = factor_device_bytes(unknowns, csr_entries, COMPLEX128_BYTES,
                                               3 if context.spec.is_3d else 2, False, symmetric=False)
        return {'host_items': host + [('small-signal host CSR (complex128)', COMPLEX128_CSR_ENTRY_BYTES * csr_entries)],
                'external_items': [('cuDSS small-signal complex LU beyond the Newton LU freed before it (outside the '
                                    'cupy pool)', max(int(permanent - newton_factor_bytes), 0))],
                'external_extra': extra}
    return {'host_items': host + [('small-signal complex LU beyond the Newton LU freed before it (SuperLU heuristic)',
                                   max(int(superlu_bytes - newton_factor_bytes), 0))],
            'external_items': [], 'external_extra': 0}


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
