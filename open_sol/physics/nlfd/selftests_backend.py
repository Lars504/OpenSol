"""CPU vs GPU backend case of em_fdfd_nonlinear: mixed-polarisation SHG (H_z pump with the C collocation, E_z SH),
pump-depleted Kerr SPM (picard: lagged operator term + Anderson; newton: tangents + real GMRES), a surface chi2 dipole
layer, the 2D-material line sheets, the cascade / pump-depleted adjoint gradients and the SHG optimisation run on
solver_defaults.backend 'cpu' against 'gpu', and their closed forms; no physics imports. Without a usable GPU
api.selftest skips the gpu runs and the cpu runs meet the closed forms."""
import math

import numpy as np

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import probe_phasor, relative_error, require_roles_on, single_value, worst_item
from .selftests import (KERR_SPM_TEXT, _PHYSICS, _check_mixed_polarization, _check_spm, _mixed_polarization_specs,
                        _solve_record, _spm_specs)
from .selftests_adjoint import (_check_optimization, _extension_specs, _gradient_specs, _optimization_specs)
from .selftests_sheets import SHEET_LINES_TEXT, _check_sheets, _check_surface, _sheet_specs, _surface_specs

_BACKENDS = ('cpu', 'gpu')
_TOLERANCE = 1e-5          # relative: complex128 assembly and the same host SuperLU on both; depleted fixed points 1e-8
_CHANNEL_FLOOR = 1e-12     # a channel's probe scale is at least this x the run's largest probe (all-zero channels)
_LIVE_FIELDS = ('e_abs', 'ez_re', 'ez_im', 'hz_re', 'hz_im')   # first input channel, re-selected after the study
# gradient runs of the adjoint self-tests (their finite differences are checked there): hz faces with a dipole and the
# objective in the block, hz pump -> ez SH; picard chi2 and newton chi3 + carriers fixed-point adjoints
_CASCADE_GRADIENTS = ('hz_overlap_gradient', 'mixed_gradient')
_DEPLETED_GRADIENTS = ('depleted_shg_gradient', 'carriers_gradient')
_CLOSED_FORMS = {'mixed': _check_mixed_polarization, 'kerr': _check_spm, 'surface': _check_surface,
                 'sheet': _check_sheets, 'optimization': _check_optimization}


def _groups():
    """{group: {key: spec}} of the models (the nlfd / sheet / adjoint self-test builders)."""
    gradients, extensions = _gradient_specs(), _extension_specs()
    return {
        'mixed': _mixed_polarization_specs(),
        'kerr': _spm_specs(),
        'surface': _surface_specs(),
        'sheet': _sheet_specs(),
        'adjoint': {key: gradients[key] for key in _CASCADE_GRADIENTS},
        'depleted_adjoint': {key: extensions[key] for key in _DEPLETED_GRADIENTS},
        'optimization': _optimization_specs(),
    }


def _run_name(group, key, backend):
    return f'{group}__{key}__{backend}'


def _backend_runs():
    """Every model of _groups() on the cpu and on the gpu (solver_defaults.backend set)."""
    runs = {}
    for backend in _BACKENDS:
        for group, specs in _groups().items():
            for key, spec in specs.items():
                spec.solver_defaults.backend = backend
                runs[_run_name(group, key, backend)] = spec
    return runs


def _features(spec, feature_type):
    """{feature name: channel name} of the enabled `feature_type` features of the model's nonlinear physics."""
    return {feature.name: feature.params.get('channel') for feature in spec.physics[0].features
            if feature.enabled and feature.type == feature_type}


def _scalar_errors(spec, cpu_results, gpu_results):
    """{item: relative difference} of the adjoint objective values, derived values and the optimization record."""
    errors = {}
    for name in _features(spec, 'adjoint_objective'):
        values = [single_value(results.result(_PHYSICS, name)['series']['value'], f'{name} objective')
                  for results in (cpu_results, gpu_results)]
        errors[f'objective {name}'] = relative_error(*values)
    cpu_summary, gpu_summary = cpu_results.summary(), gpu_results.summary()
    cpu_derived = cpu_summary.get('derived') or {}
    for name, gpu_value in (gpu_summary.get('derived') or {}).items():
        errors[f'derived {name}'] = relative_error(float(cpu_derived.get(name, math.nan)), float(gpu_value))
    cpu_record, gpu_record = cpu_summary.get('optimization'), gpu_summary.get('optimization')
    if gpu_record:
        for key in ('objective_initial', 'objective_final'):
            errors[f'optimization {key}'] = relative_error(float((cpu_record or {}).get(key, math.nan)),
                                                      float(gpu_record[key]))
        same = (cpu_record or {}).get('iterations') == gpu_record.get('iterations')
        errors['optimization iterations'] = 0.0 if same else math.inf
    return errors


def _pair_errors(spec, cpu_results, gpu_results):
    """{item: relative difference} of one model on both backends: every probe phasor relative to the largest probe of
    its channel (floored by _CHANNEL_FLOOR x the run's largest), the live window fields relative to their largest
    value, the objective / derived / optimization values, and convergence of the cpu run."""
    channels = _features(spec, 'field_probe')
    cpu = {name: probe_phasor(cpu_results, _PHYSICS, name) for name in channels}
    gpu = {name: probe_phasor(gpu_results, _PHYSICS, name) for name in channels}
    run_scale = max((abs(value) for value in gpu.values()), default=0.0)
    scales = {}
    for name, channel in channels.items():
        scales[channel] = max(scales.get(channel, 0.0), abs(gpu[name]))
    errors = {}
    for name, channel in channels.items():
        scale = max(scales[channel], _CHANNEL_FLOOR * run_scale)
        difference = abs(cpu[name] - gpu[name])
        errors[f'probe {name}'] = difference / scale if scale > 0.0 else difference
    fields = {name: (np.asarray(cpu_results.field(f'{_PHYSICS}.{name}').values, dtype=np.float64),
                     np.asarray(gpu_results.field(f'{_PHYSICS}.{name}').values, dtype=np.float64))
              for name in _LIVE_FIELDS}
    field_scale = max(float(np.max(np.abs(gpu_values))) for _, gpu_values in fields.values())
    for name, (cpu_values, gpu_values) in fields.items():
        if cpu_values.shape != gpu_values.shape:
            errors[f'field {name}'] = math.nan
            continue
        difference = float(np.max(np.abs(cpu_values - gpu_values))) if cpu_values.size else 0.0
        errors[f'field {name}'] = difference / field_scale if field_scale > 0.0 else difference
    errors.update(_scalar_errors(spec, cpu_results, gpu_results))
    record = _solve_record(cpu_results)
    errors['cpu not converged'] = 0.0 if record.get('converged', True) else math.inf
    return errors


def _closed_form_errors(results_by_name, groups, backend):
    """({group closed form: error in its own tolerance units}, details) of the _CLOSED_FORMS checks on the runs of
    `backend` (a zero tolerance counts failed checks: any is infinite)."""
    normalized, details = {}, {}
    for group, check in _CLOSED_FORMS.items():
        outcome = check({key: results_by_name[_run_name(group, key, backend)] for key in groups[group]})
        error, tolerance = float(outcome['error']), float(outcome['tolerance'])
        normalized[f'{group} closed form'] = (error / tolerance if tolerance > 0.0
                                              else 0.0 if error == 0.0 else math.inf)
        details[f'{group}_closed_form'] = outcome['details']
    return normalized, details


def _check_backends(results_by_name):
    """Closed forms of the gpu runs (cpu ones without a GPU) and, per model, the largest relative cpu - gpu difference
    (_pair_errors) in units of _TOLERANCE; raises unless every cpu role solver ran on the cpu."""
    groups = _groups()
    for group, specs in groups.items():
        for key in specs:
            name = _run_name(group, key, 'cpu')
            require_roles_on(results_by_name[name], 'cpu', f"run '{name}'", _PHYSICS)
    has_gpu = any(name.endswith('__gpu') for name in results_by_name)   # no usable GPU: the gpu runs were skipped
    normalized, details = _closed_form_errors(results_by_name, groups, 'gpu' if has_gpu else 'cpu')
    worst_items = {}
    if has_gpu:
        for group, specs in groups.items():
            for key, spec in specs.items():
                errors = _pair_errors(spec, results_by_name[_run_name(group, key, 'cpu')],
                                      results_by_name[_run_name(group, key, 'gpu')])
                item, error = worst_item(errors)
                normalized[f'{group} {key}'] = error / _TOLERANCE
                worst_items[f'{group} {key}'] = item
    else:
        details['gpu_runs'] = 'skipped (no usable GPU)'
    worst_name, worst = worst_item(normalized)
    return {'measured': worst, 'expected': 0.0, 'error': worst, 'tolerance': 1.0,
            'details': {'normalized_errors': normalized, 'worst_item_per_run': worst_items, 'worst_item': worst_name,
                        'tolerance': _TOLERANCE, **details}}


NLFD_BACKEND_SELFTESTS = (
    SelfTestCase(
        name='nlfd_cpu_gpu',
        label='Nonlinear FDFD: CPU backend vs GPU, Kerr SPM, sheets and optimization',
        description=('em_fdfd_nonlinear on solver_defaults.backend cpu (numpy channel store, sources, Anderson / GMRES '
                     'vectors, scipy assembly and host SuperLU per channel, sheet deposits by np.add.at) against the '
                     'same models on gpu. Models with a closed form, checked on the gpu runs (on the cpu ones without '
                     'a usable GPU): mixed = nlfd_mixed_polarization and surface = nlfd_surface_sheet (their checks); '
                     f'kerr = {KERR_SPM_TEXT}; sheet = {SHEET_LINES_TEXT}; optimization = the ez SHG strip of the '
                     'cascade adjoint with a design region in the chi2 slab, 2 L-BFGS-B iterations (at least one '
                     'accepted, the objective raised). Compared only: the gradient runs hz_overlap and mixed of '
                     'nlfd_cascade_adjoint_gradient, depleted_shg (picard) and carriers (newton, the fixed-point '
                     'adjoint GMRES) of nlfd_depleted_adjoint_gradient. Per model the largest difference of every '
                     f'field_probe phasor relative to the largest probe of its channel (floored at {_CHANNEL_FLOOR:g} '
                     'of the largest probe of the run), of the live window fields (e_abs, ez_re / _im, hz_re / _im of '
                     'the shown channel) relative to their largest value, and of the adjoint objective values, derived '
                     'values (the block eps_sensitivity integral) and initial / final optimization objective (equal '
                     f'iteration counts), in units of {_TOLERANCE:g}; an unconverged cpu run counts as infinite. '
                     'measured = error = the worst item in its tolerance units, tolerance 1. The check raises unless '
                     'every cpu role solver records backend cpu.'),
        specs=_backend_runs, check=_check_backends, heavy=True),
)
