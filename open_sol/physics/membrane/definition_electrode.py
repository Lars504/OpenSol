"""Electrodes and static loads of the membrane in the model layer: the electrode and static_pressure features, their results
and validation, the estimates of the rest shape (runtime: electrode.py, rest_shape.py, biased_film.py)."""
import math

import numpy as np

from ...core import time_estimate as te
from ...core.constants import TENSOR_MESH, TRIANGLE_MESH
from ...core.memory_estimate import FLOAT64_BYTES, FLOAT64_CSR_ENTRY_BYTES
from ...model.definition_helpers import evaluates_to, selected_material_data
from ...model.schema import (EIGENFREQUENCY_STUDY, ELECTROSTATIC_PULL_IN_STUDY, FREQUENCY_RESPONSE_STUDY,
                             NONLINEAR_VIBRATION_STUDY, STATIONARY_STUDY, TIME_DEPENDENT_STUDY, FeatureType, Issue, Param,
                             feature_path)
from .definition_transient import TIME_FUNCTION_PARAM, time_function
from .electrode import admittance_table
from .materials import BETA_ARRAY, SHEET_MODULUS_ARRAY

ELECTRODE_FEATURE = 'electrode'
STATIC_PRESSURE_FEATURE = 'static_pressure'
REST_FEATURES = (ELECTRODE_FEATURE, STATIC_PRESSURE_FEATURE)
_GRIDS = (TENSOR_MESH, TRIANGLE_MESH)
_NEWTON_STEPS = 6          # per equilibrium (guess; 4 to 8 measured)
_MOST_POINTS = 10          # equilibria on the way to a bias near pull-in, at most

_ELECTRODE_PARAMS = (
    Param('gap', 'float', 1e-6, label='Gap', unit='m', min=0.0, min_exclusive=True,
          help='Vacuum gap between the flat film (w = 0) and the electrode, or the dielectric that covers it. The film '
               'touching ends a solve with an error.',
          tip='Distance from the flat membrane to the electrode, or to the insulating layer on top of it.\n\n'
              'Typical values: 50 nm to 5 um.'),
    Param('side', 'choice', 'below', label='Side', choices=('below', 'above'),
          choice_labels=(('below', 'Below the membrane'), ('above', 'Above the membrane')),
          help='below: it pulls the film along -w; above: along +w. Electrodes on both sides of the same film may overlap, '
               'electrodes on one side not.',
          tip='On which side of the membrane the electrode lies. The voltage always pulls the membrane towards it.'),
    Param('bias_voltage', 'float', 0.0, label='Bias voltage', unit='V',
          help='Constant voltage V between the electrode and the film (the film is at 0 V; the sign matters for the phase of '
               'the drive only). It deflects the film, lowers its frequencies and sets the strength of the drive. '
               'electrostatic_pull_in: several electrodes keep the ratio of their bias voltages; all 0: one common voltage.',
          tip='Constant voltage that pulls the membrane and tunes its frequency.'),
    Param('ac_voltage', 'float', 0.0, label='Alternating voltage', unit='V',
          help='frequency_response, nonlinear_vibration: amplitude v of the voltage beside the bias; drives the film with '
               'eps0 V v / g^2 (nothing without a bias; what v does beyond that is estimated in nonlinear_vibration). '
               'time_dependent: V(t) = bias_voltage + ac_voltage x time_function(t), of any size (its start makes the '
               'film ring: see time_domain_port where a small wave matters).',
          tip='Size of the small alternating voltage that shakes the membrane.'),
    Param('ac_phase', 'float', 0.0, label='Phase of the alternating voltage', unit='deg',
          help='exp(+j omega t); a row of electrodes with a phase step each drives a travelling wave. Frequency domain '
               'only (a time_dependent study puts it in time_function).',
          tip='Phase shift of the alternating voltage in degrees.'),
    Param('dielectric_thickness', 'float', 0.0, label='Dielectric thickness', unit='m', min=0.0,
          help='Dielectric between the two conductors besides the vacuum gap: on the electrode, or the film itself when its '
               'metal coat lies on the far side. It counts as thickness / dielectric_permittivity of gap.',
          tip='Thickness of an insulating layer between the electrode and the metal of the membrane. 0: none.'),
    Param('dielectric_permittivity', 'float', 1.0, label='Relative permittivity of the dielectric', unit='1', min=1.0,
          help='Of that dielectric (SiO2 3.9, SiN 7.5, Al2O3 9).',
          tip='Relative permittivity of that insulating layer.\n\nTypical values: 3.9 (SiO2), 7.5 (silicon nitride).'),
    TIME_FUNCTION_PARAM,
)
_ELECTRODE_DESCRIPTION = (
    'An electrode under or over the selected part of a CONDUCTING film (metal, graphene, a metal coat; the film is at 0 V), '
    'as local parallel plates: pressure eps0 V^2 / (2 g^2) towards it, g = gap -+ w + dielectric_thickness / '
    'dielectric_permittivity. A dielectric film without a metal layer is not such a plate (the field passes through it; its '
    'force is much weaker and no charge flows): not available, use electrostatics with solid mechanics. Left out: the field '
    'beside the electrode (a warning when it is narrow: 2 gap / (pi width) > 3 %) and waves as short as the gap. '
    'eigenfrequency: modes about the film at rest under the bias (and static_pressure; with sheet_youngs_modulus stretched by '
    'its deflection, with the in-plane motion that follows), softened by eps0 V^2 / g^3; the resonance_table, Q factors, '
    'duffing_k3 (quadratic terms of the deflected film and of the field included) and clamp columns are those about it. An '
    'error above pull-in names the pull-in voltage. frequency_response: linear drive by ac_voltage about the same rest shape '
    'and the current j omega (C v + eta a). nonlinear_vibration: steady states about the rest shape, the film and the field to '
    'the third order in w with the shift and the motion at twice the frequency that their quadratic terms make: right to a '
    'few % up to about 0.25 of the gap, less near pull-in (extra higher_order_share of steady_states; warning). '
    'electrostatic_pull_in: voltage over deflection through pull-in. time_dependent: '
    'the pressure of every step is that of its own deflection and voltage; initial_state static_equilibrium starts from the '
    "rest shape. Result 'xy' by study: pull-in: voltage, charge, capacitance, force over deflection, extras "
    'pull_in_voltage, pull_in_deflection; eigenfrequency, over the mode frequency: transduction eta [N/V] (force per volt on '
    'the mode at 1 m peak, charge per metre), modal_mass, motional_capacitance eta^2 / k, motional_inductance, '
    'coupling_factor C_m / (C_0 + C_m); frequency_response: voltage, current, admittance, motional_admittance (_re, _im, '
    '_abs, _phase); nonlinear_vibration: motional_current over the drive level or frequency; '
    'time_dependent: deflection (largest in front of the electrode, towards it), voltage, charge, '
    'capacitance, force over t and source_work = int V dQ from the start (the work of the voltage source: that on the film, '
    'in work_done of the physics, and the change of 1/2 C V^2); the first three studies with extras voltage, deflection, capacitance at rest. Whole film (x 2 per '
    'mirror plane); 1D models per m along y, with ribbon_width of the ribbon. Drive of a resonator of open_sol.circuit: force '
    'eta x ac_voltage on modal_mass (drive_rate_from_force). Not with periodic axes, antisymmetry or '
    'parity_sectors.')

_STATIC_PRESSURE_PARAMS = (
    Param('pressure', 'float', 1.0, label='Static pressure', unit='Pa', field_dependent=True,
          help='Constant pressure along +w (negative: along -w).',
          tip='Constant pressure that bulges the membrane, for example a pressure difference between its two sides.'),
)


# ---- build ----
def _apply_electrode(ctx, solver, feature_spec, values, selection):
    import cmath
    study = ctx.spec.study
    timed = study.type == TIME_DEPENDENT_STUDY
    return solver.add_electrode(
        feature_spec.name, ctx.domain_mask(selection.entities), values['gap'], values['side'],
        dielectric=values['dielectric_thickness'] / values['dielectric_permittivity'], bias=values['bias_voltage'],
        ac=values['ac_voltage'] * cmath.exp(1j * math.radians(values['ac_phase'])),
        time_function=(time_function(ctx, values['time_function']) or (lambda t: 1.0)) if timed else None)


def _apply_static_pressure(ctx, solver, feature_spec, values, selection):
    mask = ctx.domain_mask(selection.entities)
    solver.add_static_pressure(mask, solver._host_array(ctx.eval_field(values['pressure'], mask))
                               if not np.isscalar(values['pressure']) else float(values['pressure']))


# ---- results ----
def _xy(x, x_label, x_unit, y_label, series, units, **extras):
    return {'kind': 'xy', 'x': np.asarray(x, dtype=np.float64), 'x_label': x_label, 'x_unit': x_unit,
            'y_label': y_label, 'series': {name: np.asarray(values) for name, values in series.items()},
            'series_units': units, **extras}


def _electrode_result(session, solver, electrode, feature_spec, options):
    """The 'xy' result of the study that ran (feature description)."""
    from ...core.harmonic_probe import phasor_series
    label = f"electrode '{electrode.name}'"
    study = session.spec.study.type if session.spec.study.solves(solver.name) else STATIONARY_STUDY
    per_length = '/m' if solver._dof_points().shape[1] == 1 and solver._widths is None else ''
    units = {'voltage': 'V', 'charge': f'C{per_length}', 'capacitance': f'F{per_length}', 'force': f'N{per_length}',
             'deflection': 'm', 'source_work': f'J{per_length}'}
    if study == ELECTROSTATIC_PULL_IN_STUDY:
        if solver.pull_in is None:
            raise ValueError(f'{label}: not solved yet')
        rest, curve = solver.pull_in
        table = solver.pull_in_table(electrode)
        deflection, found = table.pop('deflection'), curve.points.index(curve.fold) if curve.fold is not None else None
        return _xy(deflection, 'Deflection', 'm', 'Voltage', table, {name: units[name] for name in table},
                   pull_in_voltage=math.nan if found is None else abs(float(table['voltage'][found])),
                   pull_in_deflection=math.nan if found is None else float(deflection[found]),
                   electrical_gap=electrode.electrical_gap, warning='; '.join(curve.warnings))
    if study == TIME_DEPENDENT_STUDY:
        time, table = solver.electrode_series(electrode)
        return _xy(time, 't', 's', 'Deflection', table, {name: units[name] for name in table})
    if study == NONLINEAR_VIBRATION_STUDY:
        if solver.steady_states is None:
            raise ValueError(f'{label}: not solved yet')
        table = solver.steady_states.table()
        column = {name: [row[index] for row in table['rows']] for index, name in enumerate(table['columns'])}
        swept, x_label = ('drive_level', 'Drive level') if len(set(column['frequency'])) == 1 else ('frequency', 'Frequency')
        return _xy(column[swept], x_label, table['units'][table['columns'].index(swept)], 'Motional current',
                   {'motional_current': column[f'{electrode.name}_motional_current']}, {'motional_current': f'A{per_length}'},
                   **{key: value for key, value in solver.electrode_state(electrode).items()
                      if key in ('voltage', 'deflection', 'capacitance')})
    state = solver.electrode_state(electrode)
    extras = {name: state[name] for name in ('voltage', 'deflection', 'capacitance') if name in state}
    if study == EIGENFREQUENCY_STUDY:
        table = solver.electrode_modes(electrode)
        if table is None:
            raise ValueError(f'{label}: not solved yet')
        return _xy(table.pop('frequency'), 'Mode frequency', 'Hz', 'Transduction', table,
                   {'transduction': f'N/V{per_length}', 'modal_mass': f'kg{per_length}',
                    'motional_capacitance': units['capacitance'], 'motional_inductance': f'H{"*m" if per_length else ""}',
                    'coupling_factor': '1'}, **extras)
    if not electrode.records:
        raise ValueError(f'{label}: no solved frequency yet')
    table = admittance_table(electrode)
    frequency = table.pop('frequency')
    order = np.argsort(frequency, kind='stable')
    series, series_units = {}, {}
    for name, values in table.items():
        phasor_series(name, values[order], {'voltage': 'V', 'current': f'A{per_length}'}.get(name, f'S{per_length}'),
                      series, series_units)
    return _xy(frequency[order], 'Frequency', 'Hz', 'Current', series, series_units, **extras)


# ---- validation ----
def rest_features(physics_spec) -> list:
    """Enabled features under which the film rests deflected ([] without a physics_spec)."""
    return [feature for feature in getattr(physics_spec, 'features', ())
            if feature.enabled and feature.type in REST_FEATURES]


def _validate_rest_feature(vctx, physics_spec, feature_spec, values):
    path = feature_path(physics_spec, feature_spec)
    issues, study = [], vctx.study_type
    settings = vctx.values(vctx.registry.physics_type(physics_spec.type).settings, physics_spec.settings) or {}
    what = f"{'an electrode' if feature_spec.type == ELECTRODE_FEATURE else 'a static_pressure'}"
    if any(settings.get(f'periodic_{axis}') for axis in 'xy'):
        issues.append(Issue('error', path, f'{what} needs a film without periodic axes'))
    if any(feature.enabled and feature.type == 'antisymmetry' for feature in physics_spec.features):
        issues.append(Issue('error', path, f'{what} deflects the film evenly about a mirror plane, which antisymmetry '
                                           'forbids: draw the whole film'))
    study_settings = vctx.spec.study.settings if isinstance(vctx.spec.study.settings, dict) else {}
    if study_settings.get('parity_sectors'):
        issues.append(Issue('error', path, f'{what} with parity_sectors: the odd sector cannot hold the rest shape: switch it '
                                           'off and draw the whole film, or keep the symmetry features for the even modes'))
    first = rest_features(physics_spec)[0]
    if first.name != feature_spec.name:
        return issues + _electrode_issues(vctx, feature_spec, values, path)
    materials = [properties for _, properties, _ in selected_material_data(vctx.spec)]
    stretches = any(evaluates_to(properties.get(SHEET_MODULUS_ARRAY), vctx.parameters, lambda value: value != 0.0)
                    for properties in materials)
    if stretches and study in (EIGENFREQUENCY_STUDY, FREQUENCY_RESPONSE_STUDY, NONLINEAR_VIBRATION_STUDY) and any(
            evaluates_to(properties.get(BETA_ARRAY), vctx.parameters, lambda value: value != 0.0) for properties in materials):
        issues.append(Issue('warning', path, 'rayleigh_beta of a film that rests deflected and stretches is refused when it '
                                             'solves: use rayleigh_alpha, or loss_factor and stretching_loss_factor'))
    if not stretches:
        issues.append(Issue('info', path, 'no sheet_youngs_modulus: the film deflects without stretching, so its tension does '
                                          'not rise (small against the tension set while 1/2 E h (slope)^2 is); set it to '
                                          'include that'))
    return issues + _electrode_issues(vctx, feature_spec, values, path)


def _electrode_issues(vctx, feature_spec, values, path) -> list:
    if feature_spec.type != ELECTRODE_FEATURE:
        return []
    issues = []
    if values['dielectric_thickness'] > 0.0 and values['dielectric_permittivity'] == 1.0:
        issues.append(Issue('info', path, 'dielectric_permittivity is 1: the dielectric counts as vacuum'))
    if vctx.study_type == TIME_DEPENDENT_STUDY and values['ac_phase']:
        issues.append(Issue('error', path, 'ac_phase is a phase of the frequency domain: put it into time_function, e.g. '
                                           'sin(2 * pi * f * t + phase)'))
    if (vctx.study_type in (FREQUENCY_RESPONSE_STUDY, NONLINEAR_VIBRATION_STUDY) and values['ac_voltage']
            and not values['bias_voltage']):
        issues.append(Issue('warning', path, 'ac_voltage without bias_voltage drives nothing in first order (the force then '
                                             'has twice the frequency)'))
    return issues


def pull_in_issues(vctx, physics_spec, path) -> list:
    """Error of a membrane in an electrostatic_pull_in study without an electrode."""
    if vctx.study_type != ELECTROSTATIC_PULL_IN_STUDY or any(feature.type == ELECTRODE_FEATURE
                                                             for feature in rest_features(physics_spec)):
        return []
    return [Issue('error', path, f'the {ELECTROSTATIC_PULL_IN_STUDY} study needs an {ELECTRODE_FEATURE} feature on '
                                 f"'{physics_spec.name}' (or leave it out of the study's solved physics)")]


# ---- estimates ----
def electrode_memory(values, n_selected_cells, mesh):
    """Host items of an electrode: its evaluation matrix, twice, and the numbers per point."""
    from ...core.memory_estimate import MemoryEstimate
    points, nodes = (6, 6) if mesh.kind == TRIANGLE_MESH else (4, 4)      # of the rules; the most nodes per element
    rows = points * int(n_selected_cells)
    return MemoryEstimate.from_items(host_items=(
        ('electrode: film positions at the quadrature points (float64 CSR, 3 x)',
         3 * nodes * FLOAT64_CSR_ENTRY_BYTES * rows + 8 * FLOAT64_BYTES * rows),))


def starts_from_rest_shape(context) -> bool:
    """A time run whose static_equilibrium start takes Newton steps: with electrodes or a film that stretches."""
    physics_spec = getattr(context, 'physics_spec', None)
    settings = getattr(physics_spec, 'settings', None) or {}
    return settings.get('initial_state') == 'static_equilibrium' and bool(
        rest_features(physics_spec) or context.material_sets(SHEET_MODULUS_ARRAY))


def rest_shape_time(base, context, unknowns, factor_scale, solve_scale):
    """time_estimate `base` + the factorisations of the rest shape (real, host), and of the Duffing terms about it: one
    static, one per resonance at twice its frequency. base itself where the study solves no rest shape."""
    study = context.spec.study.type
    if not (starts_from_rest_shape(context) if study == TIME_DEPENDENT_STUDY
            else rest_features(getattr(context, 'physics_spec', None))):
        return base
    equilibria = float(context.count('equilibria', 12) or 12) if study == ELECTROSTATIC_PULL_IN_STUDY else 1.0

    def item(label, count, kind):
        return te.TimeItem(label, 'factorisation', count, kind,
                           (te.HostLU(unknowns, dimensions=2, scale=factor_scale),
                            te.HostSolve(unknowns, dimensions=2, scale=2.0 * solve_scale)),
                           limit=_MOST_POINTS * count if kind == 'guess' else None)
    items = [item('rest shape of the film: Newton steps', _NEWTON_STEPS * equilibria, 'guess')]
    if study == EIGENFREQUENCY_STUDY:
        items.append(item('Duffing coefficients about the rest shape: factorisations',
                          1.0 + float(context.count('resonances') or context.count('eigenpairs', 1) or 1), 'exact'))
    return te.combine((base, te.TimeEstimate(tuple(items))))


ELECTRODE_FEATURES = (
    FeatureType(ELECTRODE_FEATURE, 'Electrode', 'source', 'domain', params=_ELECTRODE_PARAMS, result_kind='xy', grids=_GRIDS,
                summary='Puts an electrode under or over a conducting membrane: a gate voltage that deflects and tunes it, '
                        'a capacitive drive, its electrical signal and the pull-in voltage.',
                description=_ELECTRODE_DESCRIPTION, apply=_apply_electrode, result=_electrode_result,
                validate=_validate_rest_feature, memory_estimate=electrode_memory),
    FeatureType(STATIC_PRESSURE_FEATURE, 'Static pressure', 'source', 'domain', params=_STATIC_PRESSURE_PARAMS, grids=_GRIDS,
                summary='Bulges the membrane with a constant pressure: vibrations are then those about the deflected, '
                        'stretched shape.',
                description='Constant pressure along +w on the selected domains: eigenfrequency and frequency_response studies '
                            'solve small motion about the static shape (with sheet_youngs_modulus stretched by the deflection, '
                            'as under an electrode), nonlinear_vibration large motion about it; '
                            'time_dependent: a constant load; electrostatic_pull_in: acts '
                            'throughout. pressure_load is a drive instead. Not with periodic axes or '
                            'antisymmetry.',
                apply=_apply_static_pressure, validate=_validate_rest_feature),
)
