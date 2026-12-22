"""breakdown_integral of electric_currents_ac and electric_currents_transient (triangles, tetrahedra): the criterion of
breakdown.LineCriterion on fields that change in time. AC (ACBreakdown): the field at phase p is Re(E exp(j p)); a
field that swings in phase everywhere is evaluated once at its amplitude, a turning one at a scan of phases over half a
period (K of E and -E are equal) refined to the phase with the smallest margin; evaluated on read. Transient
(TransientBreakdown): a step recorder evaluating every every_n_steps-th step, the worst over the run with its time.
The two FeatureTypes, their scalar names, help texts and estimates."""
# Rules: the gas is where eps_dc <= gas_permittivity_max and sigma_dc <= gas_conductivity_max (electrodes drawn as
# conductors carry their conductivity here); an electrode that is an outer face of the window has no body, its lines
# start on a segment. A field at one instant is a real nodal potential, whatever the phase: -grad Re(V exp(j p)).
# The inception voltage needs a field proportional to the sources: NaN (one warning) with a field-dependent sigma_dc or
# a nonlinear circuit at 0 Hz; none in the transient, whose field also depends on its history.
import hashlib
import math
from dataclasses import replace

import numpy as np

from ...core.constants import TETRAHEDRON_MESH, TRIANGLE_MESH
from ...core.field_lines import trace_bytes
from ...core.memory_estimate import MemoryEstimate, combine
from ...core.model_check import model_check_of
from ...fem.field_samplers import LagrangeGradientSampler
from ...model.definition_force import EVERY_PARAM
from ...model.definition_helpers import plain_number
from ...model.schema import FeatureType, Param
from .breakdown import (BREAKDOWN_FEATURE, BREAKDOWN_PARAMS, LineCriterion, breakdown_memory_estimate,
                        evaluation_time_item, line_arrays, line_count, line_start_args, report_table,
                        validate_breakdown, with_breakdown_scalars, with_breakdown_time)
from .fields_ac import CONDUCTIVITY_ARRAYS
from .solver_ac_fem import window_materials

GAS_CONDUCTIVITY_MAX = 1e-6         # S/m, default gas_conductivity_max: far above any gas before breakdown, below
#                                     metals, semiconductors and ground water
ELECTRON_MOBILITY_PRESSURE = 6.0e3  # m^2 Pa / (V s): mu_e p of air, 0.45e6 cm^2 Torr / (V s) (Raizer, Gas Discharge
#                                     Physics); the transit check only
_LIMIT_RTOL = 1e-6                  # float32 material arrays: a value equal to a limit still counts as gas
_TRANSIT_FRACTION = 0.25            # of a quarter period: an avalanche slower than this sees the field change
_GROWTH_FRACTION = 1e-2             # x the largest net ionisation: where the avalanche grows (transit time)
_STANDING = 3e-3                    # out-of-phase part / amplitude below which a field counts as swinging in phase:
#                                     its peak differs by the square of this, its direction by this angle [rad]
_PHASE_TOLERANCE = math.radians(0.5)   # refinement stops here: the field is within 1 - cos(0.5 deg) = 4e-5 of its peak
_FLAT = 1e-6                        # rise of log(margin) over one spacing below which there is nothing to refine
_REFINEMENTS = 4                    # evaluations per refined minimum at most
_SAME_PATTERN = 1e-9                # relative deviation of a nodal potential from a multiple of the last traced one
_NO_FIELD = 1e-9                    # x the largest potential difference so far: no field, K = 0 without tracing
AC_SUFFIXES = ('k_max', 'inception_voltage', 'margin', 'phase')
TRANSIENT_SUFFIXES = ('k_max', 'margin', 'worst_time', 'k_latest', 'margin_latest')
_GRIDS = (TRIANGLE_MESH, TETRAHEDRON_MESH)


class _CurrentsCriterion(LineCriterion):
    """LineCriterion of a currents solver: lines end in conductors as well as in solids and liquids."""

    def _solids_text(self) -> str:
        return (f'{super()._solids_text()} or sigma_dc > gas_conductivity_max = '
                f"{float(self.values['gas_conductivity_max']):g} S/m")

    def gas_stop(self, solver) -> np.ndarray:
        """Host bool per element where lines end: self.stop and the materials that are no gas, as they are now."""
        if getattr(solver, 'mesh_displacement', None) is not None:
            raise ValueError(f'{self.label}: the physics lives on a moving mesh; field lines follow the reference mesh')
        if solver._field_laws is not None:
            solver.fem_field(CONDUCTIVITY_ARRAYS[0])   # the transient solver writes its solved values on a field read
        conductivity, permittivity = window_materials(solver)
        limits = (1.0 + _LIMIT_RTOL) * np.array([float(self.values['gas_conductivity_max']),
                                                 float(self.values['gas_permittivity_max'])])
        return self.stop | (conductivity > limits[0]).any(axis=1) | (permittivity > limits[1]).any(axis=1)


def _worse(report, other) -> bool:
    """The smaller margin; without inception on either (inf), the larger K."""
    return (report.margin, -report.k_max) < (other.margin, -other.k_max)


# ---- AC ----
def standing_phase(field, weakest):
    """Phase p [rad] at which Re(field exp(j p)) is the amplitude of a complex field (n, d) that swings in phase
    everywhere (up to _STANDING of the local amplitude where |field| >= weakest), None for one that turns. E exp(j p)
    is then real, so 2 p = -arg(sum E . E)."""
    size = np.linalg.norm(field, axis=1)
    strong = size >= weakest
    field, size = field[strong], size[strong]
    square = complex(np.sum(field * field))
    if square == 0.0:
        return None
    phase = -0.5 * math.atan2(square.imag, square.real)
    out_of_phase = np.linalg.norm((field * np.exp(1j * phase)).imag, axis=1)
    return None if np.any(out_of_phase > _STANDING * size) else phase


def electron_transit_time(report, model, pressure) -> float:
    """Drift time [s] of an electron avalanche along the inception path at the inception field (the path of the largest
    K at the present field without an inception), over the part where the net ionisation is at least _GROWTH_FRACTION
    of its largest value: int ds / (mu_e |E|), mu_e = ELECTRON_MOBILITY_PRESSURE / p."""
    found = 0.0 < report.margin < math.inf
    path, scale = (report.inception_path, report.margin) if found else (report.k_max_path, 1.0)
    lines = report.lines
    field, length = [], []
    for line in np.flatnonzero(report.path_of_line == path):
        nodes = slice(int(lines.start[line]), int(lines.start[line + 1]))
        magnitude = scale * lines.field[nodes]
        field.append(0.5 * (magnitude[1:] + magnitude[:-1]))
        length.append(lines.step[nodes][1:])
    field, length = np.concatenate(field), np.concatenate(length)
    if not field.size:
        return 0.0
    alpha, eta = model.coefficients(field)
    growth = alpha - eta
    grows = (growth > 0.0) & (growth >= _GROWTH_FRACTION * growth.max()) & (field > 0.0)
    return float(np.sum(length[grows] / field[grows])) * pressure / ELECTRON_MOBILITY_PRESSURE


class PhaseReport:
    """The BreakdownReport at the worst phase, that phase [deg] in [0, 180), the evaluated phases as rows (phase [deg],
    K, margin) in ascending phase, and the electron transit time [s]."""

    def __init__(self, report, phase, rows, transit_time):
        self.report = report
        self.phase = float(phase)
        self.rows = np.array(sorted(rows), dtype=np.float64)
        self.transit_time = float(transit_time)


class ACBreakdown(_CurrentsCriterion):
    """Runtime object of the electric_currents_ac feature (solver_hooks.ScalarFeature); the report of the latest
    solution is kept by a digest of its nodal phasors and the stop mask."""

    def __init__(self, *args):
        super().__init__(*args)
        self._digest = None
        self._report = None

    def report(self, solver) -> PhaseReport:
        """The evaluation of the latest solution (traced again only when it changed)."""
        stop = self.gas_stop(solver)
        digest = hashlib.blake2b(digest_size=16)
        for array in (solver.values, stop):
            digest.update(np.ascontiguousarray(array).tobytes())
        key = (digest.digest(), float(solver.frequency))
        if key != self._digest:
            self._report = self._evaluate(solver, stop)
            self._digest = key
        return self._report

    def _evaluate(self, solver, stop) -> PhaseReport:
        reference_voltage = self._reference_voltage(solver)
        values = solver.values.real if solver.stationary else solver.values

        def sampler_at(phase):
            return LagrangeGradientSampler(self.domain, solver.dofs, (values * np.exp(1j * phase)).real, -1.0, stop)
        element_field = None
        if not solver.stationary:
            gas = ~stop
            element_field = np.stack([solver._element_values[f'E_{axis}_re'][gas]
                                      + 1j * solver._element_values[f'E_{axis}_im'][gas]
                                      for axis in 'xyz'[:solver.dimensions]], axis=1)
        result = self.worst_phase(sampler_at, element_field, reference_voltage)
        self._check_transit(result, float(solver.frequency))
        return result

    def worst_phase(self, sampler_at, element_field, reference_voltage) -> PhaseReport:
        """The phase of the smallest margin. sampler_at(p) -> FieldSampler of Re(E exp(j p)); element_field: complex
        (n, d) samples of E over the gas, which decide whether the field swings in phase (one evaluation at its
        amplitude), None at 0 Hz (phase 0). The start points are chosen once, by the largest |E(p)| over the period
        (the major semi-axis a of the ellipse E traces: 2 a^2 = |E|^2 + |E . E|)."""
        real, valid = sampler_at(0.0)(self.candidates)
        imaginary, _ = sampler_at(-0.5 * math.pi)(self.candidates)   # Re(-j E) = Im E
        phasor = real + 1j * imaginary
        largest = np.sqrt(0.5 * (np.sum(np.abs(phasor) ** 2, axis=1) + np.abs(np.sum(phasor * phasor, axis=1))))
        chosen, floor = self.start_points(largest, valid)
        phasor = phasor[chosen]
        rows, worst = [], [None, 0.0]

        def evaluate(phase) -> float:
            """log margin at the phase [rad] (within the range the inception search covers)."""
            report = self.traced_report(sampler_at(phase), chosen, (phasor * np.exp(1j * phase)).real, floor,
                                        reference_voltage)
            degrees = math.degrees(phase % math.pi)
            rows.append((degrees, report.k_max, report.margin))
            if worst[0] is None or _worse(report, worst[0]):
                worst[:] = report, degrees
            return math.log(min(max(report.margin, 1e-7), 1e7))
        phase = 0.0 if element_field is None else standing_phase(element_field, floor)
        if phase is not None:
            evaluate(phase)
        else:
            _search_half_period(evaluate, int(self.values['n_phases']))
        report, degrees = worst
        return PhaseReport(report, degrees, rows,
                           electron_transit_time(report, self.model, float(self.values['pressure'])))

    def _reference_voltage(self, solver) -> float:
        """reference_voltage, or (0) the largest peak voltage between two electrodes whose potential is set by a source
        (voltage, current and circuit terminals, grounds; not floating ones); one electrode: its |V|. NaN (one warning)
        where the field is not proportional to the sources."""
        circuit = solver.circuit
        nonlinear = () if circuit is None else tuple(element.name for element in circuit.netlist.nonlinear_elements)
        if solver._field_laws is not None or nonlinear:
            cause = (f"the external circuit has the nonlinear elements {', '.join(nonlinear)}" if nonlinear
                     else 'a material conducts by a field-dependent sigma_dc')
            model_check_of(self.domain).warn(
                f'{self.label}: {cause}, so the field does not grow in proportion to the applied voltage',
                'the inception voltage is not given (NaN). K holds at the present voltage, and the margin is the '
                'factor on the present field as it is; raise the voltage until K reaches k_critical to find inception',
                key=(self.label, 'nonlinear'))
            return math.nan
        given = float(self.values['reference_voltage'])
        if given > 0.0:
            return given
        voltages = [complex(terminal.voltage) for terminal in solver.terminals if terminal.drive != 'floating']
        voltages = np.array(voltages + [0j] * len(solver.grounds), dtype=np.complex128)
        spread = (float(np.abs(voltages[:, None] - voltages[None, :]).max()) if voltages.size > 1
                  else float(np.abs(voltages).sum()))
        if not spread > 0.0:
            raise ValueError(f'{self.label}: no voltage difference between the driven and grounded electrodes; set '
                             'reference_voltage to the peak voltage the inception scale multiplies')
        return spread

    def _check_transit(self, result, frequency) -> None:
        """Warn (once) when the electrons need more than _TRANSIT_FRACTION of a quarter period for the avalanche."""
        if 4.0 * frequency * result.transit_time > _TRANSIT_FRACTION:
            model_check_of(self.domain).warn(
                f'{self.label}: electrons need about {result.transit_time:.2g} s to cross the ionising part of the '
                f'line, a quarter period at {frequency:.4g} Hz is {0.25 / frequency:.2g} s',
                'the field changes while the avalanche grows, and near and above a quarter period the electrons stay '
                'in the gap and breakdown sets in at another, mostly lower voltage: the criterion of a constant '
                f'field does not hold (roughly up to {0.25 * _TRANSIT_FRACTION / result.transit_time:.2g} Hz here)',
                key=(self.label, 'transit time'))

    def feature_scalars(self, solver) -> dict:
        """{<feature>_k_max, _inception_voltage, _margin, _phase [deg]}; {} before the first solve."""
        if int(solver.n_solves) == 0:
            return {}
        result = self.report(solver)
        report = result.report
        return {f'{self.name}_k_max': report.k_max, f'{self.name}_inception_voltage': report.inception_voltage,
                f'{self.name}_margin': report.margin, f'{self.name}_phase': result.phase}


def _search_half_period(evaluate, count) -> None:
    """evaluate(phase [rad]) at `count` phases over half a period, then a refinement of every minimum that may be the
    lowest: a scan point lies within half a spacing of its own minimum, where the field is up to 1 - cos(spacing / 2)
    smaller."""
    spacing = math.pi / count
    levels = [evaluate(index * spacing) for index in range(count)]
    limit = min(levels) - 1.5 * math.log(math.cos(0.5 * spacing))
    for index, middle in enumerate(levels):
        left, right = levels[index - 1], levels[(index + 1) % count]
        if middle <= left and middle < right and middle <= limit:   # of two equal neighbours the second
            _refine(evaluate, index * spacing, spacing, left, middle, right)


def _refine(evaluate, phase, spacing, left, middle, right) -> None:
    """Successive parabolas through (phase - spacing, left), (phase, middle), (phase + spacing, right), middle the
    lowest: the vertex replaces the middle or an end, until it lies within _PHASE_TOLERANCE of the middle."""
    if max(left, right) - middle < _FLAT:   # a rotating field of constant size
        return
    low, high = phase - spacing, phase + spacing
    for _ in range(_REFINEMENTS):
        below, above = phase - low, high - phase
        slope_left, slope_right = (left - middle) / below, (right - middle) / above   # both >= 0
        curvature = (slope_left + slope_right) / (below + above)
        if not curvature > 0.0:
            return
        offset = 0.5 * (curvature * above - slope_right) / curvature   # within [-below / 2, above / 2]
        if abs(offset) < _PHASE_TOLERANCE:
            return
        level = evaluate(phase + offset)
        if level < middle:
            if offset > 0.0:
                low, left = phase, middle
            else:
                high, right = phase, middle
            phase, middle = phase + offset, level
        elif offset > 0.0:
            high, right = phase + offset, level
        else:
            low, left = phase + offset, level


def _ac_result(session, solver, runtime, feature_spec, options):
    """breakdown.report_table at the worst phase, plus phase [deg], transit_time [s] and the evaluated phases
    (scan_phase [deg], scan_k_max, scan_margin)."""
    result = runtime.report(solver)
    return {**report_table(result.report, runtime.values['k_critical']), 'phase': result.phase,
            'transit_time': result.transit_time, 'scan_phase': result.rows[:, 0], 'scan_k_max': result.rows[:, 1],
            'scan_margin': result.rows[:, 2]}


def _apply_ac(ctx, solver, feature_spec, values, selection):
    return ACBreakdown(*line_start_args(ctx, solver, feature_spec, values, selection))


# ---- transient ----
class TransientBreakdown(_CurrentsCriterion):
    """Runtime object of the electric_currents_transient feature: a step recorder (record(solver) after every step,
    clear() on reset_records) and solver_hooks.ScalarFeature. Every `every`-th step gives a row (t, K, margin); the
    worst row (_worse) keeps its report. A potential that is a multiple of the last traced one has the same lines:
    only the integrals are formed again. recorder_state / restore_recorder: the rows and the worst, part of the
    solver's solution_state."""

    def __init__(self, *args):
        super().__init__(*args)
        self.every = int(self.values[EVERY_PARAM])
        self.clear()

    def clear(self) -> None:
        """No records (back to rest)."""
        self._steps = 0
        self._rows = []             # (t [s], K, margin)
        self._worst = None          # (t, K, margin, BreakdownReport or None: no field)
        self._largest_span = 0.0    # largest potential difference of an evaluated field [V]
        self._traced = None         # (nodal potential, stop mask, BreakdownReport) of the last traced field

    def _evaluate(self, solver):
        """BreakdownReport of the present field, None without a field."""
        values = np.asarray(solver.values, dtype=np.float64)
        span = float(values.max() - values.min())
        if not math.isfinite(span):
            raise ValueError(f'{self.label}: the potential at t = {float(solver.time):.6g} s is not finite')
        if span <= _NO_FIELD * self._largest_span:
            return None
        self._largest_span = max(span, self._largest_span)
        stop = self.gas_stop(solver)
        if self._traced is not None:
            pattern, pattern_stop, report = self._traced
            factor = float(pattern @ values) / float(pattern @ pattern)
            if (np.array_equal(stop, pattern_stop) and np.abs(values - factor * pattern).max()
                    <= _SAME_PATTERN * abs(factor) * np.abs(pattern).max()):
                lines = replace(report.lines, field=abs(factor) * report.lines.field)
                return self.line_report(lines, report.path_of_line, report.seeds, math.nan)
        sampler = LagrangeGradientSampler(self.domain, solver.dofs, values, -1.0, stop)
        field, valid = sampler(self.candidates)
        chosen, floor = self.start_points(np.sqrt(np.einsum('nd,nd->n', field, field)), valid)
        report = self.traced_report(sampler, chosen, field[chosen], floor, math.nan)
        self._traced = (values.copy(), stop, report)
        return report

    def _present(self, solver) -> tuple:
        """(t, K, margin, report or None) of the present field."""
        report = self._evaluate(solver)
        return (float(solver.time), 0.0, math.inf, None) if report is None else (
            float(solver.time), report.k_max, report.margin, report)

    def record(self, solver) -> None:
        """One evaluation at the solver's latest step when it is an every-th one."""
        self._steps += 1
        if self._steps % self.every:
            return
        if self._rows and not float(solver.time) > self._rows[-1][0]:
            raise RuntimeError(f'{self.label}: the step to t = {float(solver.time):.9g} s follows a record at '
                               f'{self._rows[-1][0]:.9g} s: the run went back without restoring its records')
        entry = self._present(solver)
        self._rows.append(entry[:3])
        if self._worst is None or (entry[2], -entry[1]) < (self._worst[2], -self._worst[1]):
            self._worst = entry

    def recorder_state(self) -> dict:
        """The records for the solver's solution_state (the worst report is never written to again: shared)."""
        return {'steps': self._steps, 'rows': list(self._rows), 'worst': self._worst,
                'largest_span': self._largest_span}

    def restore_recorder(self, state) -> None:
        """Back to recorder_state(); None (a state saved without this feature): no records from here on."""
        self.clear()
        if state is not None:
            self._steps, self._rows, self._worst = state['steps'], list(state['rows']), state['worst']
            self._largest_span = state['largest_span']

    def feature_scalars(self, solver) -> dict:
        """{<feature>_<TRANSIENT_SUFFIXES>}: the worst row and the latest one (before the first row: the present
        field, not recorded); {} before the first solve."""
        if int(solver.n_solves) == 0:
            return {}
        if self._rows:
            worst, latest = self._worst, self._rows[-1]
        else:
            worst = latest = self._present(solver)
        numbers = (worst[1], worst[2], worst[0], latest[1], latest[2])
        return {f'{self.name}_{suffix}': value for suffix, value in zip(TRANSIENT_SUFFIXES, numbers)}

    def result(self) -> dict:
        """'xy' over the evaluated steps: K and the field as a fraction of the inception field (1 / margin); the worst
        step: worst_time, worst_k_max, worst_margin, its lines (breakdown.report_table's names) and the rows of its
        largest K and first inception."""
        rows = np.array(self._rows, dtype=np.float64).reshape(-1, 3)
        with np.errstate(divide='ignore'):
            fraction = 1.0 / rows[:, 2]
        result = {'kind': 'xy', 'x': rows[:, 0].tolist(), 'x_label': 'Time', 'x_unit': 's',
                  'y_label': 'Ionisation integral / field fraction',
                  'series': {'k_max': rows[:, 1].tolist(), 'inception_fraction': fraction.tolist()},
                  'series_units': {'k_max': '1', 'inception_fraction': '1'},
                  'k_critical': float(self.values['k_critical'])}
        if self._worst is not None:
            time, k_max, margin, report = self._worst
            result.update(worst_time=time, worst_k_max=k_max, worst_margin=margin)
            if report is not None:
                result.update(k_max_line=report.k_max_path, inception_line=report.inception_path, line_k=report.k,
                              line_margin=report.scales, **line_arrays(report))
        return result


def _transient_result(session, solver, runtime, feature_spec, options):
    return runtime.result()


def _apply_transient(ctx, solver, feature_spec, values, selection):
    return solver.add_step_recorder(TransientBreakdown(*line_start_args(ctx, solver, feature_spec, values, selection)))


# ---- scalars, memory and time (CPU) ----
def with_ac_breakdown_scalars(scalar_outputs):
    """breakdown.with_breakdown_scalars with the AC names."""
    return with_breakdown_scalars(scalar_outputs, AC_SUFFIXES)


def with_transient_breakdown_scalars(scalar_outputs):
    """breakdown.with_breakdown_scalars with the transient names."""
    return with_breakdown_scalars(scalar_outputs, TRANSIENT_SUFFIXES)


def _ac_evaluations(values, context) -> float:
    """Evaluations per solution: 1 for a field that swings in phase (0 Hz; every source at one phase modulo 180 deg: a
    guess, lossy solids shift the phase too), else the scan and two refinements."""
    parameters = context.parameters
    if plain_number(context.physics_spec.settings.get('frequency', 1.0), parameters) == 0.0:
        return 1.0
    phases = {round((plain_number(feature.params.get('phase', 0.0), parameters) or 0.0) % 180.0, 3)
              for feature in context.physics_spec.features if feature.enabled and isinstance(feature.params, dict)
              and feature.type != BREAKDOWN_FEATURE and 'phase' in feature.params}
    driven_plain = any(feature.enabled and feature.type == 'terminal' and 'phase' not in feature.params
                       for feature in context.physics_spec.features)
    return 1.0 if len(phases | ({0.0} if driven_plain else set())) < 2 else float(values['n_phases']) + 2.0


def with_ac_breakdown_time(time_estimate):
    """PhysicsType.time_estimate plus the evaluations of the solution of every enabled breakdown_integral."""
    return with_breakdown_time(time_estimate, AC_PARAMS, lambda name, values, mesh, context: evaluation_time_item(
        name, values, mesh, _ac_evaluations(values, context)))


def with_transient_breakdown_time(time_estimate):
    """PhysicsType.time_estimate plus 1 / every_n_steps evaluations per step and enabled breakdown_integral (an upper
    guess: a field that only changes in size is traced once)."""
    return with_breakdown_time(time_estimate, TRANSIENT_PARAMS, lambda name, values, mesh, context:
                               evaluation_time_item(name, values, mesh, 1.0 / int(values[EVERY_PARAM]), per_step=True))


def _transient_memory_estimate(values, n_selected_cells, mesh):
    """One evaluation plus the kept lines of the worst and of the last traced field (each half of trace_bytes, whose
    nodes count twice)."""
    dims = 3 if getattr(mesh, 'kind', None) == TETRAHEDRON_MESH else 2
    kept = trace_bytes(line_count(values), values['max_steps'], dims)
    return combine((breakdown_memory_estimate(values, n_selected_cells, mesh), MemoryEstimate.from_items(
        host_items=((f'{BREAKDOWN_FEATURE} kept field lines (host)', kept),))))


# ---- feature types ----
_CONDUCTIVITY_PARAM = Param(
    'gas_conductivity_max', 'float', GAS_CONDUCTIVITY_MAX, min=0.0, label='Largest conductivity of the gas',
    unit='S/m',
    help='Elements with sigma_dc (any diagonal component) above this are conductors or lossy solids: field lines end '
         'on their surface and no line starts inside them (as gas_permittivity_max does for solids and liquids by '
         'eps_dc). Raise it for a gas that is given a larger conductivity on purpose.',
    tip='Materials that conduct better than this are treated as solid conductors, on which the discharge ends; gases '
        'hardly conduct before they break down.')

_AC_REFERENCE = {
    'help': 'Peak voltage the inception scale multiplies (inception_voltage = margin x reference_voltage, a peak '
            'value: divide by sqrt(2) for rms); 0 = the largest peak voltage |V_i - V_j| between two electrodes with a '
            'set potential (voltage, current and circuit terminals at their solved voltages, grounds; not floating '
            'ones; a single one: its |V|). Not used with a field-dependent sigma_dc or nonlinear circuit elements at '
            '0 Hz, which leave the inception voltage undefined (NaN).',
    'tip': 'Peak voltage whose value at discharge onset is reported; zero uses the largest voltage between two '
           'electrodes.'}

_N_PHASES_PARAM = Param(
    'n_phases', 'int', 12, min=4, max=360, label='Phases over half a period', unit='1',
    help='Phases at which a turning field (sources at different phases, lossy solids) is evaluated, evenly over half a '
         'period (the other half has the reversed field and the same K); the phase with the smallest margin is then '
         'refined to about 0.5 deg. Each evaluation traces the lines again. A field that swings in phase everywhere '
         '(out-of-phase part below 3e-3 of the amplitude) is evaluated once, at its amplitude.',
    tip='How many moments of the cycle are looked at when the field turns its direction; a field that only swings back '
        'and forth needs one.')

_EVERY_PARAM = Param(
    EVERY_PARAM, 'int', 1, min=1, label='Every n steps', unit='1',
    help='Evaluate at every n-th time step (not at the sub-steps of an adaptive scheme inside it, nor at the initial '
         'state). Every evaluation follows all field lines, which can take longer than the time step itself on small '
         'meshes; a field that only changes in size against the last traced one keeps its lines and costs little. A '
         'peak between two evaluated steps is missed.',
    tip='Skip steps to save time: 1 checks every step. Choose it so that no voltage peak falls between two checks.')


def _params(replacements, extra) -> tuple:
    """BREAKDOWN_PARAMS with gas_conductivity_max after gas_permittivity_max, the texts of `replacements` ({name:
    {field: text}, None: left out}) and `extra` at the end."""
    params = []
    for param in BREAKDOWN_PARAMS:
        texts = replacements.get(param.name, {})
        if texts is not None:
            params.append(replace(param, **texts) if texts else param)
        if param.name == 'gas_permittivity_max':
            params.append(_CONDUCTIVITY_PARAM)
    return (*params, *extra)


AC_PARAMS = _params({'reference_voltage': _AC_REFERENCE}, (_N_PHASES_PARAM,))
TRANSIENT_PARAMS = _params({'reference_voltage': None}, (_EVERY_PARAM,))

_LINES_TEXT = (
    'Lines start on the surface of the selected body (traced away from it) or along a segment (traced both ways; the '
    'choice for electrodes that are outer faces of the window, which have no body), are followed by an adaptive '
    'Dormand-Prince 5(4) integration in arc length on the host (the finite-element gradient, all lines at once), and '
    'end at the window edge (also at a mirror plane or a periodic cut), a conductor (sigma_dc > '
    'gas_conductivity_max), a solid or liquid (eps_dc > gas_permittivity_max), a weak field or an infinite-element '
    'layer; a contact_layer film is no obstacle to them (draw a barrier, or start the lines on both sides). Along each '
    'line K = int (alpha(E) - eta(E))^+ ds. Space charge of the discharge itself is neglected, as in electrostatics. '
    'Cartesian 2D (planar or axisymmetric (r, z)) and 3D tetrahedra. ')

_AC_DESCRIPTION = (
    'Streamer inception estimate along field lines of the AC field at the worst moment of the period. ' + _LINES_TEXT
    + 'The field at phase p is Re(E exp(j p)) of the peak phasors; K depends on |E| only and is the same for E and '
    '-E, so half a period is searched (n_phases, then refined), and a field that swings in phase is evaluated once at '
    'its amplitude (0 Hz: the DC values). The start points are chosen once by the largest |E| over the period. '
    'margin = the factor on the field at which the first line reaches k_critical, inception_voltage = margin x '
    'reference_voltage (a peak voltage; exact for a field proportional to the sources with the materials as they are '
    'now, e.g. at the present temperature; NaN with a warning for a field-dependent sigma_dc). Valid while an '
    'avalanche crosses the gap in a constant field: a warning when the electrons (drift mobility of air, 6e3 m^2 Pa / '
    '(V s) / pressure) need more than 1/16 of a period, e.g. above ~1 MHz for 10 mm at 1 atm. Already from the '
    'frequency at which the positive ions no longer leave the gap within half a period (~20 kHz for 10 mm of air at '
    '1 atm, inversely with the length) their space charge lowers the measured breakdown voltage by some 10 to 20 %: '
    'not modelled, no warning. Result: a table per line (k_max_line, inception_line) with the traced polylines at the '
    'worst phase, phase [deg], transit_time and the evaluated phases (scan_phase, scan_k_max, scan_margin); scalars '
    '<feature>_k_max / _inception_voltage / _margin / _phase; evaluated on read from the latest solution.')

_TRANSIENT_DESCRIPTION = (
    'Streamer inception estimate along field lines, evaluated during the run, with the worst step kept. ' + _LINES_TEXT
    + 'At every every_n_steps-th step K is formed in the field of that instant and margin = the factor on that field '
    'at which the first line reaches k_critical: < 1 means inception, 1.5 that the field would have to be 1.5 times as '
    'strong with the same shape. There is no inception voltage: the field follows the present voltages and the charge '
    'collected since the start, so it need not grow with the voltage; scale the drives and run again. The '
    'worst step is that of the smallest margin (without any inception the largest K). The criterion is that of a '
    'constant field and gives the earliest possible breakdown: the statistical time lag (waiting for a first electron) '
    'and the formative time lag (growth of avalanche and streamer, ~10 to 100 ns and more in mm to cm gaps) are not '
    'modelled, so pulses that exceed the inception field for a time not much longer than this hold a higher field '
    '(volt-time curve, equal-area rule); electrons and ions left from an earlier discharge are not followed either. '
    "Result 'xy': over the evaluated times K (k_max) and the field as a fraction of the inception field "
    '(inception_fraction = 1 / margin), with worst_time, worst_k_max, worst_margin and the lines of that step; scalars '
    '<feature>_k_max / _margin / _worst_time (over the run so far) and _k_latest / _margin_latest (the last evaluated '
    'step). The records are part of the saved solution state.')

AC_BREAKDOWN_SCALARS_HELP = (
    ' Per enabled breakdown_integral, at the worst phase of the period: <feature>_k_max [1] (the largest ionisation '
    'integral over its field lines), <feature>_margin [1] (the factor on the field at which the first line reaches '
    'k_critical: < 1 means streamer inception; inf when not within 1e6 x), <feature>_inception_voltage [V] (margin x '
    'reference_voltage, a peak voltage; NaN with a field-dependent sigma_dc) and <feature>_phase [deg] (0 to 180: the '
    'worst field is Re(E exp(j phase)), and its reverse half a period later).')

TRANSIENT_BREAKDOWN_SCALARS_HELP = (
    ' Per enabled breakdown_integral, over the evaluated steps of the run so far: <feature>_k_max [1] and '
    '<feature>_margin [1] (the largest ionisation integral over the field lines and the factor on the instantaneous '
    'field at which the first line reaches k_critical, < 1 means streamer inception, inf when not within 1e6 x) of the '
    'worst step, <feature>_worst_time [s], and <feature>_k_latest, <feature>_margin_latest [1] of the last evaluated '
    'step.')

AC_BREAKDOWN_FEATURE = FeatureType(
    BREAKDOWN_FEATURE, 'Breakdown (ionisation integral)', 'monitor', 'domain', params=AC_PARAMS, min_entities=0,
    result_kind='table',
    summary='Estimates where and at which peak voltage the gas around an electrode starts to discharge at the worst '
            'moment of the AC cycle, by following electric field lines and adding up the gas ionisation along them.',
    description=_AC_DESCRIPTION, apply=_apply_ac, result=_ac_result, validate=validate_breakdown,
    memory_estimate=breakdown_memory_estimate, grids=_GRIDS)

TRANSIENT_BREAKDOWN_FEATURE = FeatureType(
    BREAKDOWN_FEATURE, 'Breakdown (ionisation integral)', 'monitor', 'domain', params=TRANSIENT_PARAMS, min_entities=0,
    result_kind='xy',
    summary='Checks during the run how close the gas around an electrode comes to a discharge, by following electric '
            'field lines and adding up the gas ionisation along them, and keeps the worst moment.',
    description=_TRANSIENT_DESCRIPTION, apply=_apply_transient, result=_transient_result, validate=validate_breakdown,
    memory_estimate=_transient_memory_estimate, grids=_GRIDS)
