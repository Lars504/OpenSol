"""cuDSS 'linear' back ends of drift_diffusion against host SuperLU: a forward-biased abrupt pn junction strip and the
silicon_pn_photodiode template (reverse bias + generation), each solved by a sparse_direct node pinned to scipy_splu (the
reference) and cuDSS: the strip per back end and by the Automatic solver (on the gpu with nvmath-python: the role's cuDSS
back end, B1a), the photodiode by cudss_mixed. Registered by definition.register; passes as skipped without nvmath-python. semiconductor_host_direct: the same
forward junction on the cpu with the MUMPS / PARDISO back ends against SuperLU (skipped without python-mumps / pydiso)."""
import math

from ...model.schema import SelfTestCase
from ...model.selftest_helpers import (available_host_direct, max_relative_error, skip_result, skip_without_host_direct,
                                       solver_role, with_direct_node, worst_item)
from . import selftests as semiconductor_selftests

_BACK_ENDS = ('cudss', 'cudss_mixed')
_REFERENCE = 'scipy_splu'           # pinned: the Automatic solver resolves to cuDSS on the gpu
_AUTOMATIC = 'automatic'            # run label of the Automatic sparse_direct (no node)
_NODE_PREFIX = 'sparse_direct_'
_FORWARD_BIAS = 0.4                 # V on the anode (p side): 4 continuation steps of the default max_bias_step 0.1
_PHOTODIODE_CELL = 2e-8             # m
_COMPARED_FIELDS = ('V', 'N', 'P')
_CONTACTS = ('anode', 'cathode')
# relative to max |SuperLU field| / |SuperLU current| (Newton converges to 1e-8 in max |du|, |dn| / n)
_TOLERANCE = 1e-6
_EQUILIBRIUM_AND_COUPLED_PLANS = 2  # one cuDSS analysis for the Poisson cold start, one for every coupled Newton step


def _forward_junction_spec():
    """The semiconductor_cpu_gpu pn junction with the anode at _FORWARD_BIAS."""
    features = semiconductor_selftests._junction_features()
    next(feature for feature in features if feature.name == 'anode').params['voltage'] = _FORWARD_BIAS
    return semiconductor_selftests._strip_model('Self-test: forward-biased abrupt pn junction (drift-diffusion)',
                                                semiconductor_selftests._JUNCTION_SIZE,
                                                semiconductor_selftests._JUNCTION_CELL,
                                                semiconductor_selftests._junction_geometry(), features)


def _photodiode_spec():
    """The silicon_pn_photodiode template on _PHOTODIODE_CELL cells (200 x 10; compared on one mesh only)."""
    spec = semiconductor_selftests.silicon_pn_photodiode_spec()
    spec.mesh.dx = _PHOTODIODE_CELL
    return spec


_MODELS = {'forward_junction': _forward_junction_spec, 'photodiode': _photodiode_spec}
# runs against SuperLU per model: the strip every back end, the 2D matrix with generation the single-precision factor
_COMPARED_RUNS = {'forward_junction': (*_BACK_ENDS, _AUTOMATIC), 'photodiode': ('cudss_mixed',)}


def _cudss_specs():
    """'<model>_scipy_splu' (reference) and '<model>_<run>' per _COMPARED_RUNS; {} without nvmath-python."""
    from ...solvers.cudss_factor import cudss_available
    if not cudss_available():
        return {}
    specs = {}
    for model, factory in _MODELS.items():
        for back_end in (_REFERENCE, *_COMPARED_RUNS[model]):
            specs[f'{model}_{back_end}'] = factory() if back_end == _AUTOMATIC else with_direct_node(
                factory(), back_end, physics_names=(semiconductor_selftests._PHYSICS,),
                node_name=_NODE_PREFIX + back_end)
    return specs


def _linear_counters(results):
    """Counters of the summary 'solvers' linear role record of the semiconductor physics ({} when missing)."""
    return solver_role(results, semiconductor_selftests._PHYSICS).get('counters') or {}


def _deviations(results, reference):
    """{name: relative deviation} of the V, N, P windows and the contact currents of results from reference."""
    deviations = {}
    for field in _COMPARED_FIELDS:
        values, _ = semiconductor_selftests._window(results, field)
        expected, _ = semiconductor_selftests._window(reference, field)
        deviations[field] = (max_relative_error(values, expected)
                             if values.shape == expected.shape else math.inf)
    for contact in _CONTACTS:
        current = semiconductor_selftests._table(results, contact)['current']
        expected = semiconductor_selftests._table(reference, contact)['current']
        deviations[f'I_{contact}'] = abs(current - expected) / abs(expected)
    return deviations


def _check_cudss(results_by_name):
    """Per model and cuDSS back end (and the Automatic run): field / current deviations from SuperLU in tolerance units;
    the linear record must show that back end (Automatic: a cuDSS one of an 'auto' runtime, auto_fallbacks 0) with more
    factorisations than plans and 2 plans (+ one per double fallback of cudss_mixed), every Newton iteration assembled on
    the device."""
    from ...solvers.sparse_direct import CUDSS_BACK_ENDS
    if not results_by_name:
        return skip_result('nvmath-python (cuDSS) is not installed')
    normalized_errors, details = {}, {}
    for model in _MODELS:
        reference = results_by_name[f'{model}_{_REFERENCE}']
        for back_end in _COMPARED_RUNS[model]:
            results = results_by_name[f'{model}_{back_end}']
            deviations = _deviations(results, reference)
            for name, deviation in deviations.items():
                normalized_errors[f'{model} {back_end} {name}'] = deviation / _TOLERANCE
            counters = _linear_counters(results)
            plans = _EQUILIBRIUM_AND_COUPLED_PLANS + int(counters.get('cudss_double_fallbacks') or 0)
            if back_end == _AUTOMATIC:
                back_end_ok = counters.get('back_end') in CUDSS_BACK_ENDS and counters.get('auto_fallbacks') == 0
            else:
                back_end_ok = counters.get('back_end') == back_end
            record_ok = (back_end_ok and counters.get('cudss_plans') == plans
                         and int(counters.get('factorizations') or 0) > plans)
            normalized_errors[f'{model} {back_end} record'] = 0.0 if record_ok else math.inf
            newton = ((results.summary().get('solvers') or {}).get(semiconductor_selftests._PHYSICS) or {}).get(
                'counters') or {}
            on_device = 0 < newton.get('newton_iterations', 0) == newton.get('device_newton_iterations')
            normalized_errors[f'{model} {back_end} device assembly'] = 0.0 if on_device else math.inf
            details[f'{model}_{back_end}'] = {'deviations': deviations, 'counters': dict(counters),
                                              'superlu_factor_seconds': _linear_counters(reference).get(
                                                  'factor_seconds')}
    item, worst = worst_item(normalized_errors)
    details.update(normalized_errors=normalized_errors, worst_item=item)
    return {'measured': worst, 'expected': 0.0, 'error': worst, 'tolerance': 1.0, 'details': details}


# semiconductor_host_direct: the installed ones of these host direct back ends (literals: the selftest rule) run the
# forward junction on the cpu against a scipy_splu node
_HOST_DIRECT_BACK_ENDS = ('pardiso', 'mumps', 'pardiso_mixed')
_HOST_MODEL = 'forward_junction'


def _host_direct_specs():
    """'scipy_splu' (reference) and one run per installed back end of _HOST_DIRECT_BACK_ENDS on the forward junction,
    all on the cpu; {} without python-mumps / pydiso."""
    back_ends = available_host_direct(_HOST_DIRECT_BACK_ENDS)
    if not back_ends:
        return {}
    specs = {}
    for back_end in (_REFERENCE, *back_ends):
        spec = _MODELS[_HOST_MODEL]()
        spec.solver_defaults.backend = 'cpu'
        specs[back_end] = with_direct_node(spec, back_end, physics_names=(semiconductor_selftests._PHYSICS,),
                                           node_name=_NODE_PREFIX + back_end)
    return specs


def _check_host_direct(results_by_name):
    """Per host direct back end: field / current deviations from SuperLU in tolerance units; the linear record must
    show that back end with at least the 2 analyses of the kept factors (equilibrium Poisson + coupled), reused
    analyses (refactorisations of the kept factor) and more factorisations than analyses."""
    if not results_by_name:
        return skip_without_host_direct(_HOST_DIRECT_BACK_ENDS)
    reference = results_by_name[_REFERENCE]
    normalized_errors, details = {}, {}
    for back_end, results in results_by_name.items():
        if back_end == _REFERENCE:
            continue
        deviations = _deviations(results, reference)
        for name, deviation in deviations.items():
            normalized_errors[f'{back_end} {name}'] = deviation / _TOLERANCE
        counters = _linear_counters(results)
        analyses = int(counters.get('host_direct_analyses') or 0)
        record_ok = (counters.get('back_end') == back_end and analyses >= _EQUILIBRIUM_AND_COUPLED_PLANS
                     and int(counters.get('host_direct_reused_analyses') or 0) > 0
                     and int(counters.get('factorizations') or 0) > analyses)
        normalized_errors[f'{back_end} record'] = 0.0 if record_ok else math.inf
        details[back_end] = {'deviations': deviations, 'counters': dict(counters),
                             'superlu_factor_seconds': _linear_counters(reference).get('factor_seconds')}
    item, worst = worst_item(normalized_errors)
    details.update(normalized_errors=normalized_errors, worst_item=item)
    return {'measured': worst, 'expected': 0.0, 'error': worst, 'tolerance': 1.0, 'details': details}


CUDSS_SELFTEST_CASES = (
    SelfTestCase(
        name='semiconductor_host_direct',
        label="Drift-diffusion MUMPS / PARDISO 'linear' back ends vs SuperLU",
        description=('drift_diffusion on the cpu: the forward-biased semiconductor_cpu_gpu pn junction strip '
                     f'({_FORWARD_BIAS:g} V, 1000 x 2 cells) solved by a sparse_direct node pinned to scipy_splu (the '
                     'reference) and by one node per installed back end of pardiso, mumps, pardiso_mixed. The host '
                     'direct back ends keep their real LU per system size (equilibrium Poisson, coupled) and '
                     'refactorise it on the kept analysis (drift_diffusion KEPT_FACTOR_BACK_ENDS). Per back end max '
                     '|host direct - SuperLU| / max |SuperLU| of V, N, P and the relative contact-current deviations '
                     f'must stay below {_TOLERANCE:g}, and the linear record must show that back end '
                     'with >= 2 analyses, reused analyses and more factorisations than analyses. measured = error = '
                     'the worst item in tolerance units, tolerance 1; passes as skipped without python-mumps / '
                     'pydiso.'),
        specs=_host_direct_specs, check=_check_host_direct),
    SelfTestCase(
        name='semiconductor_cudss',
        label="Drift-diffusion cuDSS 'linear' back ends vs SuperLU",
        description=('drift_diffusion solved by a sparse_direct node pinned to scipy_splu (host SuperLU, real LU: '
                     "the reference) and by cuDSS 'linear' solvers (gpu): the semiconductor_cpu_gpu pn junction strip "
                     f'forward-biased to {_FORWARD_BIAS:g} V (1000 x 2 cells) with back_end cudss, with cudss_mixed and '
                     "with the Automatic sparse_direct (on the gpu the role's cuDSS back end; its record must show a "
                     "cuDSS back end of an 'auto' runtime with auto_fallbacks 0), and the silicon_pn_photodiode "
                     'template on 200 x 10 cells (1 V reverse, generation) with cudss_mixed. '
                     'cuDSS factorises the L1-equilibrated Newton Jacobian as a real LU and refactorises the last '
                     'factor of the same size in place (plan reused). Per model and back end max |cuDSS - SuperLU| '
                     '/ max |SuperLU| of V, N, P and the relative contact-current deviations must stay below '
                     f'{_TOLERANCE:g}, and the linear record must show that back end with 2 cuDSS '
                     'plans (equilibrium Poisson + coupled; + 1 per cudss_mixed double fallback) and more '
                     'factorisations than plans, and every coupled Newton iteration must have been assembled by the '
                     'device kernels (device_newton_iterations). '
                     'measured = error = the worst item in tolerance units, tolerance 1; '
                     'passes as skipped without nvmath-python.'),
        specs=_cudss_specs, check=_check_cudss),
)
