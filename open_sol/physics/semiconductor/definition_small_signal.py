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
from ...core.circuit import circuit_quantity
from ...model.definition_helpers import (evaluates_to, frequency_response_values, frequency_sweep_counts,
                                         linear_solver_cudss)
from ...model.schema import FREQUENCY_RESPONSE_STUDY, FeatureType, Issue, Param, feature_path
from ...solvers.direct_estimates import factor_device_bytes, time_item_labels
from ...solvers.solve_steps import direct_solve_steps, sweep_frequency_count
from ...solvers.sparse_direct import expected_back_end
from .definition_circuit import _netlist, circuit_ac_source, driven_terminals, generation_modulated, has_circuit
from .definition_light_emission import light_output_name
from .definition_noise import noise_memory_items, noise_method_step, noise_terminals
from .noise import SITE_ARRAYS
from .small_signal import bandwidth_3db

SMALL_SIGNAL_FEATURE = 'small_signal_admittance'
SMALL_SIGNAL_RESPONSE = 'small_signal_response'
RESPONSE_SERIES = ('abs', 'phase', 'relative_dB', 're', 'im')
_TERMINAL_FEATURES = ('ohmic_contact', 'gate', 'schottky_contact')
ADMITTANCE_SERIES = ('G', 'C', 'Y_abs', 'Y_phase', 'Y_re', 'Y_im')
_PHASE_DEGREES = 180.0 / math.pi
# host bytes per CSR entry of the small-signal analysis beside the factor: the real Jacobian (8), the unpinned
# reaction values (8) and their row / column indices (2 x 8), the complex equilibrated copy per frequency (16) and the
# unpinned pattern's slot map while it is built (8); the face derivatives of the contact currents (8 arrays per face,
# at least 10 entries per face: 7); uncalibrated
_HOST_BYTES_PER_ENTRY = 63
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


def _study_issues(vctx, physics_spec, path, feature_type) -> list:
    """Warning of a small-signal monitor outside a frequency_response study that solves the physics."""
    if vctx.study_type == FREQUENCY_RESPONSE_STUDY and vctx.spec.study.solves(physics_spec.name):
        return []
    return [Issue('warning', path, f'{feature_type} is filled only by a {FREQUENCY_RESPONSE_STUDY} '
                                   f'study that solves {physics_spec.name}: its result will be missing')]


def _terminal_names(physics_spec) -> set:
    return {feature.name for feature in physics_spec.features
            if feature.enabled and feature.type in _TERMINAL_FEATURES}


def _validate_admittance(vctx, physics_spec, feature_spec, values):
    """Warning outside a frequency_response study that solves the physics; error for a terminal that is no enabled
    ohmic_contact / gate."""
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, physics_spec, path, SMALL_SIGNAL_FEATURE)
    if has_circuit(physics_spec) or generation_modulated(vctx, physics_spec):
        issues.append(Issue('error', path, 'an admittance is the current per volt of one ac_voltage; with an '
                                           'external_circuit or a modulated generation (ac_factor, '
                                           f'ac_generation_factor) use {SMALL_SIGNAL_RESPONSE}'))
    terminal = values.get('terminal') or ''
    terminals = _terminal_names(physics_spec)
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
                '(the largest over the frequencies of max(|sum of every terminal current|, estimated error of a contact '
                'current) / max |current|; above 0.01 a run warning). Low frequency: C = dQ / dV '
                'of the DC solution (depletion and diffusion capacitance), G = dI / dV, which needs no sweep of the '
                'voltage: a diode at current I, a few V_T = k T / q above 0, has the ideality factor n = I / (V_T G); a '
                'transistor with the gate driven and terminal = the drain gives the transconductance g_m = G and the '
                'subthreshold swing ln(10) I_drain / g_m [V per decade], each at this one bias.',
    apply=_apply_admittance, result=_admittance_result, validate=_validate_admittance,
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))


def _apply_response(ctx, solver, feature_spec, values, selection):
    return str(values['quantity']).strip()


def _response_result(session, solver, quantity, feature_spec, options):
    frequencies, values, unit, label = solver.small_signal_response(quantity)
    magnitude = np.abs(values)
    reference = float(magnitude[0])
    with np.errstate(divide='ignore', invalid='ignore'):
        relative = 20.0 * np.log10(magnitude / reference) if reference > 0.0 else np.full(magnitude.size, np.nan)
    series = {'abs': magnitude, 'phase': np.angle(values) * _PHASE_DEGREES, 'relative_dB': relative,
              're': values.real, 'im': values.imag}
    units = {'abs': unit, 'phase': 'deg', 'relative_dB': 'dB', 're': unit, 'im': unit}
    return {'kind': 'xy', 'x': frequencies, 'x_label': 'Frequency', 'x_unit': 'Hz', 'y_label': label,
            'series': series, 'series_units': units, 'quantity': label,
            'bandwidth_3db': bandwidth_3db(frequencies, values), 'low_frequency_value': reference}


def _validate_response(vctx, physics_spec, feature_spec, values):
    """The quantity is an enabled contact / gate, a laser or LED, or a node voltage / element current of the external
    circuit."""
    path = feature_path(physics_spec, feature_spec)
    issues = _study_issues(vctx, physics_spec, path, SMALL_SIGNAL_RESPONSE)
    quantity = str(values.get('quantity') or '').strip()
    terminals = _terminal_names(physics_spec)
    light = light_output_name(physics_spec)
    if quantity in terminals or (light is not None and quantity == light):
        return issues
    if not has_circuit(physics_spec):
        return issues + [Issue('error', path, f'{quantity!r} is no enabled contact, gate, laser or LED of '
                                              f"{physics_spec.name} (contacts and gates: "
                                              f"{', '.join(sorted(terminals)) or 'none'}) and there is no "
                                              'external_circuit whose V(node) or I(element) it could be')]
    netlist = _netlist(physics_spec, vctx.parameters)
    if netlist is not None:
        try:
            circuit_quantity(netlist, quantity, f"{SMALL_SIGNAL_RESPONSE} '{feature_spec.name}'")
        except ValueError as exc:
            issues.append(Issue('error', path, f"{exc}; or a contact / gate: {', '.join(sorted(terminals)) or 'none'}"))
    return issues


RESPONSE_FEATURE = FeatureType(
    SMALL_SIGNAL_RESPONSE, 'Small-signal response', 'monitor', None, result_kind='xy',
    params=(Param('quantity', 'str', 'V(out)', label='Quantity',
                  help='V(node), V(node1, node2) [V] or I(element) [A, from n+ through the element] of the '
                       'external_circuit netlist, or the name of a contact / gate: its current into the device [A/m; A '
                       'when axisymmetric or 3D], or of a light_emission laser or LED: its light output [W].',
                  tip='What to report: a voltage or current of the external circuit, e.g. V(out) or I(Rload), or the '
                      'name of a contact for its current, or of a laser or LED for its light.'),),
    summary='Frequency response of a circuit voltage or a contact current to modulated light or an AC source, with its '
            '3 dB bandwidth: photodiode with its load, modulator with its driver. Needs a frequency response study.',
    description="frequency_response study. Result 'xy' versus frequency [Hz] of the complex amplitude H (exp(+j omega "
                't)) of `quantity` caused by every AC drive together: ac_factor of the generation features, '
                'ac_generation_factor, the ac_voltage of voltage-driven contacts / gates and the AC values of the '
                f"netlist's sources; series {', '.join(RESPONSE_SERIES)} (|H|, phase [deg], 20 log10(|H| / |H| at the "
                'lowest frequency), Re H, Im H). Extras (derived values read them as names, with operation '
                "'last'): bandwidth_3db [Hz], the first frequency where |H| falls to 1 / sqrt(2) of its value at the "
                'LOWEST solved frequency (start the sweep on the flat part; linear in log |H| over log f between '
                'samples; nan when the sweep ends before it), and low_frequency_value. At the bandwidth of an optical '
                'signal the electrical power is 3 dB lower. H is linear in the drives: an amplitude of 1 is not '
                'limited to small numbers.',
    apply=_apply_response, result=_response_result, validate=_validate_response,
    grids=(TENSOR_MESH, TRIANGLE_MESH, TETRAHEDRON_MESH))


def _driven(context, physics_spec) -> bool:
    """Whether the physics has an AC drive: an enabled contact / gate with an ac_voltage != 0, a modulated generation or
    an AC source of the external circuit (an expression that does not evaluate counts: reported at the feature)."""
    for feature in physics_spec.features:
        if not (feature.enabled and feature.type in _TERMINAL_FEATURES):
            continue
        value = (feature.params or {}).get('ac_voltage', 0.0) if isinstance(feature.params, dict) else 0.0
        if evaluates_to(value, context.parameters, lambda number: number != 0.0):
            return True
    return generation_modulated(context, physics_spec) or circuit_ac_source(physics_spec, context.parameters)


def small_signal_issues(vctx, physics_spec, path):
    """Error when the frequency_response study solves the physics without an AC drive (noise needs none)."""
    if (vctx.study_type != FREQUENCY_RESPONSE_STUDY or not vctx.spec.study.solves(physics_spec.name)
            or _driven(vctx, physics_spec) or noise_terminals(physics_spec)):
        return []
    return [Issue('error', path, f'the {FREQUENCY_RESPONSE_STUDY} study solves {physics_spec.name} as a small-signal '
                                 'analysis, but no ohmic_contact or gate has an ac_voltage != 0, no generation has an '
                                 'ac_factor (or the physics an ac_generation_factor) and no source of an '
                                 'external_circuit has an AC value: set a drive, add a device_noise feature, or '
                                 'leave the physics out of the study setting solved_physics (a stationary background '
                                 'physics)')]


# ---- estimates ----
def small_signal_factors(context) -> int:
    """Complex factors a frequency needs: with noise on cuDSS, which solves no transposed unsymmetric system, one of the
    transposed matrix beside the one of an AC drive (alone without a drive); else 1."""
    return (2 if noise_terminals(context.physics_spec) and linear_solver_cudss(context.solvers)
            and _driven(context, context.physics_spec) else 1)


def small_signal_memory_items(context, unknowns, csr_entries, superlu_bytes, newton_factor_bytes):
    """{'host_items', 'external_items', 'external_extra'} of the frequency_response small-signal analysis (empty in
    other studies): the host arrays and the complex LU (host SuperLU: superlu_bytes; cuDSS: on the device) beyond the
    Newton factor (newton_factor_bytes, its own item) that is freed before it. 'linearise' / 'assemble' / 'factor' /
    'noise': the labels small_signal_steps' steps create."""
    if context.spec.study.type != FREQUENCY_RESPONSE_STUDY:
        return {'host_items': [], 'external_items': [], 'external_extra': 0, 'linearise': [], 'assemble': [],
                'factor': [], 'noise': []}
    host = [('small-signal Jacobian, reaction rows and complex copy', _HOST_BYTES_PER_ENTRY * csr_entries)]
    noise = noise_memory_items(context.physics_spec, unknowns)
    if linear_solver_cudss(context.solvers):
        permanent, extra = factor_device_bytes(unknowns, csr_entries, COMPLEX128_BYTES,
                                               3 if context.spec.is_3d else 2, False, symmetric=False)
        csr = ('small-signal host CSR (complex128)', COMPLEX128_CSR_ENTRY_BYTES * csr_entries)
        factor = ('cuDSS small-signal complex LU beyond the Newton LU freed before it (outside the cupy pool)',
                  max(int(small_signal_factors(context) * permanent - newton_factor_bytes), 0))
        if noise:   # the index arrays of the transposed matrix and its values
            csr = (csr[0], csr[1] + (COMPLEX128_CSR_ENTRY_BYTES + 12) * csr_entries)
        return {'host_items': host + noise + [csr], 'external_items': [factor], 'external_extra': extra,
                'linearise': [host[0][0]], 'assemble': [csr[0]], 'factor': [factor[0]],
                'noise': [label for label, _ in noise]}
    factor = ('small-signal complex LU beyond the Newton LU freed before it (SuperLU)',
              max(int(superlu_bytes - newton_factor_bytes), 0))
    return {'host_items': host + noise + [factor], 'external_items': [], 'external_extra': 0,
            'linearise': [host[0][0]], 'assemble': [], 'factor': [factor[0]], 'noise': [label for label, _ in noise]}


def small_signal_time(context, unknowns, csr_entries, fill_scale=1.0, plan_share=1.0):
    """TimeEstimate (labelled SMALL_SIGNAL_PART) of the frequency_response small-signal solves: one complex
    factorisation and solve of the 'linear' role per frequency plus the host assembly; empty in other studies."""
    if context.study.type != FREQUENCY_RESPONSE_STUDY:
        return te.TimeEstimate(())
    points = frequency_sweep_counts(context)['points']
    cudss = linear_solver_cudss(context.solvers)
    noise = noise_terminals(context.physics_spec)
    factors = small_signal_factors(context)
    solves = (1.0 + driven_terminals(context.physics_spec) if _driven(context, context.physics_spec) else 0.0) + noise
    linear = context.solver_work('linear', unknowns=float(unknowns), nnz=float(csr_entries),
                                 value_bytes=COMPLEX128_BYTES, rhs=solves / factors,
                                 dimensions=3 if context.spec.is_3d else 2,
                                 solves=factors * points,
                                 solves_kind='exact', factorizations=factors * points, factorizations_kind='exact',
                                 plans=factors,
                                 factor_scale=fill_scale, solve_scale=fill_scale,
                                 **({'device_values': True} if cudss else {'backend': 'cpu'}))
    # the role's counters add up the Newton factors too: no measured count of the (exact) frequency points, plan_share
    # of the plans per system
    linear = replace(linear, items=tuple(
        replace(item, counter_scale=factors * plan_share) if item.unit == 'plan' else replace(item, counter=())
        for item in linear.items))
    assembly = te.TimeItem('complex assembly', 'frequency', points, 'exact',
                           (te.HostStream(_ASSEMBLY_BYTES_PER_ENTRY * csr_entries),
                            te.HostStream(FLOAT64_BYTES * 8 * unknowns),
                            te.HostStream(noise * (FLOAT64_BYTES * SITE_ARRAYS * unknowns + 24.0 * csr_entries))))
    return te.combine((te.TimeEstimate((assembly,)), linear)).labelled(SMALL_SIGNAL_PART)


def small_signal_back_end(context, unknowns, newton_back_end) -> str:
    """The 'linear' back end small_signal_time prices: the Newton one on cuDSS, else the host one of the cpu rule."""
    if linear_solver_cudss(context.solvers):
        return newton_back_end
    linear = context.solvers.get('linear')
    return ('scipy_splu' if linear is None else
            expected_back_end(linear.values, 'cpu', n_unknowns=int(unknowns)))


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
                   'contact or gate become the right-hand side on its held unknowns, a modulated generation one on '
                   'the carrier rows.' + (' With the external circuit each of its '
                                          f'{driven_terminals(context.physics_spec)} terminal(s) adds a '
                                          'right-hand side of 1 V.' if driven_terminals(context.physics_spec) else ''),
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
                                            'potentials, cell volume times the modulated generation on the free '
                                            'carrier rows, zero elsewhere'),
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
                   '(Kirchhoff); the fields on the mesh stay the DC ones.'
                   + (' The netlist, linearised at its operating point, is then solved with the device as the '
                      'admittance matrix of its driven terminals: the voltages and currents of small_signal_response.'
                      if driven_terminals(context.physics_spec) else ''),
                   equation=(r'Y = \frac{I_{c}}{V_{\text{ac}}} = G + j \omega C'),
                   symbols=(('Y', 'admittance of the reported terminal'),
                            ('I_{c}', 'its complex AC current, conduction plus displacement'),
                            (r'V_{\text{ac}}', 'the AC voltage of the driven contact or gate'),
                            ('G', 'conductance, the real part of Y'),
                            ('C', 'capacitance, the imaginary part of Y over omega'),
                            (r'j \omega', 'the imaginary unit times the angular frequency'))),
        *((noise_method_step(context.physics_spec, points, labels['noise']),)
          if noise_terminals(context.physics_spec) else ()))
